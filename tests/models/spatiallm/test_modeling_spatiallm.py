# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Testing suite for the PyTorch SpatialLM model."""

import copy
import tempfile
import unittest

import numpy as np
from huggingface_hub import hf_hub_download

from transformers import CONFIG_MAPPING, AutoProcessor, SpatialLMConfig, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ..._helpers import floats_tensor, prepare_config_headdim
from ...multimodal_tester import MultiModalModelTest, MultiModalModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import AutoModelForMultimodalLM, SpatialLMForConditionalGeneration, SpatialLMModel
    from transformers.models.spatiallm.modeling_spatiallm import SpatialLMPointModel


class SpatialLMModelTester(MultiModalModelTester):
    config_class = SpatialLMConfig
    base_model_class = SpatialLMModel
    conditional_generation_class = SpatialLMForConditionalGeneration

    small_config_overrides = {
        "seq_length": 32,
        "point_token_id": 3,
        "num_points": 24,
        "grid_size": 4,
        "text_model_type": "qwen2",
        # The point clouds have at most 8 voxels after the downsampling between the two stages
        "point_num_channels": 6,
        "point_hidden_sizes": (12, 24),
        # One layer for each space-filling curve
        "point_depths": (4, 1),
        "point_num_attention_heads": (2, 4),
        "point_patch_sizes": (8, 8),
        "point_num_bins": 16,
        "point_drop_path_rate": 0.0,
    }

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.point_token_id}

    def _prepare_modality_inputs(self, input_ids, config, batch_size: int | None = None):
        """Point clouds with different numbers of points, and a single point per voxel."""
        batch_size = len(input_ids)
        point_values = floats_tensor([batch_size, self.num_points, self.point_num_channels])
        point_coordinates = torch.full((batch_size, self.num_points, 3), -1, device=torch_device)
        voxels = torch.cartesian_prod(*[torch.arange(self.grid_size, device=torch_device)] * 3)
        input_ids = input_ids.clone()
        for idx in range(batch_size):
            num_points = self.num_points - 4 * idx
            coordinates = voxels[torch.randperm(len(voxels), device=torch_device)[:num_points]]
            point_coordinates[idx, :num_points] = coordinates
            num_point_tokens = len(torch.unique(coordinates // config.point_config.downsampling_ratio, dim=0))
            input_ids[idx, 1 : 1 + num_point_tokens] = self.point_token_id
        return input_ids, {"point_values": point_values, "point_coordinates": point_coordinates}


@require_torch
class SpatialLMModelTest(MultiModalModelTest, UnittestCompatMixin):
    model_tester_class = SpatialLMModelTester
    all_model_classes = (SpatialLMModel, SpatialLMForConditionalGeneration) if is_torch_available() else ()
    pipeline_model_mapping = {}
    test_torch_exportable = False  # the numbers of voxels and of attention patches depend on the coordinates

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)
        if return_labels and model_class is SpatialLMForConditionalGeneration:
            inputs_dict["labels"] = torch.zeros_like(inputs_dict["input_ids"])
        return inputs_dict

    @staticmethod
    def _prepare_config_headdim(config, requested_dim):
        # The encoder does not have a single head dimension, and does not support flash attention
        config = copy.deepcopy(config)
        config.text_config = prepare_config_headdim(config.text_config, requested_dim)
        return config

    def test_reverse_loading_mapping(self):
        # The prefixes of the original checkpoints are only visible on the model with a head
        super().test_reverse_loading_mapping(skip_base_model=True)

    @unittest.skip(reason="The encoder is kept in fp32, incompatible with the flash-only kernels of SDPA")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def test_mismatching_num_point_tokens(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            model = model_class(copy.deepcopy(config)).to(torch_device).eval()
            model(**inputs_dict)

            inputs = {**inputs_dict, "input_ids": inputs_dict["input_ids"].clone()}
            inputs["input_ids"][0, 1] = self.model_tester.eos_token_id
            with self.assertRaisesRegex(ValueError, "Point features and point tokens do not match"):
                model(**inputs)

    def test_encoder_values(self):
        """Values of the original implementation, without its random shuffling, for the same weights and points."""

        def wave(shape, step):
            values = torch.arange(torch.Size(shape).numel(), dtype=torch.float64) * step
            return values.sin().view(shape).float()

        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = SpatialLMPointModel(config.point_config).eval()
        with torch.no_grad():
            for idx, parameter in enumerate(model.parameters(), start=1):
                parameter.copy_(wave(parameter.shape, step=idx))
        model.to(torch_device)
        point_coordinates = torch.cartesian_prod(*[torch.arange(5)] * 3)[::3].to(torch_device)
        point_values = wave((len(point_coordinates), 6), step=1).to(torch_device)

        # The features must not depend on the order in which the points are given
        order = torch.randperm(len(point_coordinates), device=torch_device)
        with torch.no_grad():
            features = model(point_values[None, order], point_coordinates[None, order]).last_hidden_state
        self.assertEqual(features.shape, (25, 24))
        EXPECTED_FEATURES = torch.tensor(
            [
                [-40.93134, -10.86617, 44.58537],
                [-38.66494, -12.52027, 42.71039],
                [-44.55455, -9.55690, 47.89878],
            ],
            device=torch_device,
        )
        torch.testing.assert_close(features[::9, :3], EXPECTED_FEATURES, rtol=1e-4, atol=1e-4)

    def test_encoder_hidden_states(self):
        """Each layer has one tensor for the whole batch, with the same values as for the point clouds on their own."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = SpatialLMPointModel(config.point_config).to(torch_device).eval()
        point_values, point_coordinates = inputs_dict["point_values"], inputs_dict["point_coordinates"]
        with torch.no_grad():
            hidden_states = model(point_values, point_coordinates, output_hidden_states=True).hidden_states
            last_hidden_state = model(point_values, point_coordinates, output_hidden_states=[-1]).hidden_states[-1]
            single_hidden_states = [
                model(values[None], coordinates[None], output_hidden_states=True).hidden_states
                for values, coordinates in zip(point_values, point_coordinates)
            ]
        torch.testing.assert_close(hidden_states, tuple(map(torch.cat, zip(*single_hidden_states))))
        torch.testing.assert_close(last_hidden_state, hidden_states[-1])

    def test_point_outputs_as_tuple(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            model = model_class(copy.deepcopy(config)).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**inputs_dict, return_dict=False)
            self.assertIsInstance(outputs[-1], tuple)

    def test_encoder_in_full_precision(self):
        """Like in the original implementation, the encoder stays in full precision when the model is loaded in half."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        with tempfile.TemporaryDirectory() as tmp_dir:
            SpatialLMForConditionalGeneration(config).save_pretrained(tmp_dir)
            model = SpatialLMForConditionalGeneration.from_pretrained(tmp_dir, dtype=torch.bfloat16)
            # The dtype of the language model is the one that is saved, and used to load the model again
            model.save_pretrained(tmp_dir)
            model = SpatialLMForConditionalGeneration.from_pretrained(tmp_dir)
        model.to(torch_device).eval()
        self.assertEqual({parameter.dtype for parameter in model.model.point_tower.parameters()}, {torch.float32})
        self.assertEqual({parameter.dtype for parameter in model.model.language_model.parameters()}, {torch.bfloat16})
        with torch.no_grad():
            self.assertEqual(model(**inputs_dict).logits.dtype, torch.bfloat16)

    def test_mixed_precision_training(self):
        """On a GPU, autocast runs the norms of the encoder in full precision, and its attention in half precision."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        inputs_dict = self._prepare_for_class(inputs_dict, SpatialLMForConditionalGeneration, return_labels=True)
        model = SpatialLMForConditionalGeneration(config).to(torch_device).train()
        with torch.autocast(torch_device, dtype=torch.bfloat16):
            model(**inputs_dict).loss.backward()


class SpatialLMConfigTest(unittest.TestCase):
    def test_original_config(self):
        """The configs of the original checkpoints are flat, and use other names for the encoder."""
        point_config = {
            "enc_channels": [12, 24],
            "enc_depths": [2, 1],
            "enc_num_head": [2, 4],
            "enc_patch_size": [8, 8],
        }
        original_config = {"hidden_size": 64, "rope_theta": 500000.0, "vocab_size": 99, "point_config": point_config}
        for model_type, text_model_type in (("spatiallm_qwen", "qwen2"), ("spatiallm_llama", "llama")):
            config = CONFIG_MAPPING[model_type].from_dict(original_config | {"model_type": model_type})
            config = SpatialLMConfig.from_dict(config.to_dict())
            self.assertEqual((config.model_type, config.text_config.model_type), ("spatiallm", text_model_type))
            self.assertEqual((config.text_config.hidden_size, config.text_config.vocab_size), (64, 99))
            self.assertEqual(config.text_config.rope_parameters["rope_theta"], 500000.0)
            self.assertEqual(config.point_config.hidden_sizes, [12, 24])
            self.assertEqual(config.point_config.depths, [2, 1])
            self.assertEqual(config.point_config.num_attention_heads, [2, 4])
            self.assertEqual(config.point_config.patch_sizes, [8, 8])

        with self.assertRaisesRegex(ValueError, "SpatialLM1.1"):
            SpatialLMConfig.from_dict(original_config | {"point_backbone": "scenescript"})


@slow
@require_torch
class SpatialLMIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    def check_generation(self, checkpoint, system_messages, expected_texts):
        """Detect the layouts of a room and of half of it in the same batch."""
        path = hf_hub_download("manycore-research/SpatialLM-Testset", "pcd/scene0000_00.ply", repo_type="dataset")
        with open(path, "rb") as file:
            header, data = file.read().split(b"end_header\n", maxsplit=1)
        num_points = int(header.split(b"element vertex ")[1].split()[0])
        points = np.frombuffer(data, dtype=[("position", "<f4", 3), ("color", "u1", 4)], count=num_points)
        room = np.concatenate([points["position"], points["color"][:, :3]], axis=1)
        half = room[room[:, 0] < np.median(room[:, 0])]

        prompt = (
            "<|point_start|><|point_pad|><|point_end|>Detect walls, doors, windows, boxes. The reference code is as "
            "followed: @dataclass\nclass Wall:\n    ax: int\n    ay: int\n    az: int\n    bx: int\n    by: int\n"
            "    bz: int\n    height: int\n    thickness: int\n\n@dataclass\nclass Door:\n    wall_id: str\n"
            "    position_x: int\n    position_y: int\n    position_z: int\n    width: int\n    height: int\n\n"
            "@dataclass\nclass Window:\n    wall_id: str\n    position_x: int\n    position_y: int\n"
            "    position_z: int\n    width: int\n    height: int\n\n@dataclass\nclass Bbox:\n    class: str\n"
            "    position_x: int\n    position_y: int\n    position_z: int\n    angle_z: int\n    scale_x: int\n"
            "    scale_y: int\n    scale_z: int"
        )
        processor = AutoProcessor.from_pretrained(checkpoint, padding_side="left")
        inputs = processor.apply_chat_template(
            [[*system_messages, {"role": "user", "content": prompt}]] * 2,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"point_clouds": [room, half]},
        ).to(torch_device)
        model = AutoModelForMultimodalLM.from_pretrained(checkpoint, dtype=torch.float32, device_map=torch_device)
        self.assertEqual((inputs["input_ids"] == model.config.point_token_id).sum(1).tolist(), [320, 253])

        output = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        texts = processor.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        for text, expected_text in zip(texts, expected_texts):
            self.assertTrue(text.startswith(expected_text), text)

    # The expected texts come from the original implementation, without its random shuffling of the curves
    def test_generate_qwen(self):
        EXPECTED_TEXTS = [
            "wall_0=Wall(2,4,2,132,4,2,133,0)\nwall_1=Wall(2,4,2,2,201,2,133,0)\nwall_2=Wall(132,4,2,132,150,2,133,0)\n",
            "wall_0=Wall(2,4,2,126,4,2,132,0)\nwall_1=Wall(2,4,2,2,201,2,132,0)\nwall_2=Wall(126,4,2,126,169,2,132,0)\n",
        ]
        system_message = {"role": "system", "content": "You are a helpful assistant."}
        self.check_generation("manycore-research/SpatialLM1.1-Qwen-0.5B", [system_message], EXPECTED_TEXTS)

    def test_generate_llama(self):
        EXPECTED_TEXTS = [
            "wall_0=Wall(0,3,3,132,3,3,131,0)\nwall_1=Wall(0,3,3,0,201,3,131,0)\nwall_2=Wall(132,3,3,132,201,3,131,0)\n",
            "wall_0=Wall(0,4,3,130,4,3,131,0)\nwall_1=Wall(0,4,3,0,201,3,131,0)\nwall_2=Wall(130,4,3,130,201,3,131,0)\n",
        ]
        self.check_generation("manycore-research/SpatialLM1.1-Llama-1B", [], EXPECTED_TEXTS)
