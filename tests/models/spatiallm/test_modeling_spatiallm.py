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

from transformers import (
    AutoTokenizer,
    SpatialLMConfig,
    SpatialLMFeatureExtractor,
    SpatialLMLlamaConfig,
    SpatialLMProcessor,
    SpatialLMQwenConfig,
    is_torch_available,
)
from transformers.testing_utils import Expectations, require_torch, slow, torch_device

from ..._helpers import floats_tensor, prepare_config_headdim
from ...multimodal_tester import MultiModalModelTest, MultiModalModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import AutoModelForMultimodalLM, SpatialLMForConditionalGeneration, SpatialLMModel
    from transformers.models.spatiallm.modeling_spatiallm import (
        SpatialLMPointModel,
        hilbert_encode,
        z_order_encode,
    )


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
        "point_patch_size": 8,
        "point_num_bins": 16,
        "point_drop_path_rate": 0.0,
    }

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.point_token_id}

    def create_point_clouds(self, batch_size: int, grid_sizes: tuple[int, ...] | None = None):
        """Point clouds with different numbers of points, and a single point per voxel."""
        point_values = floats_tensor([batch_size, self.num_points, self.point_num_channels])
        point_coordinates = []
        for grid_size in grid_sizes or [self.grid_size] * batch_size:
            voxels = torch.cartesian_prod(*[torch.arange(grid_size)] * 3)
            point_coordinates.append(voxels[torch.randperm(len(voxels))[: self.num_points]])
        point_coordinates = torch.stack(point_coordinates).to(torch_device)
        lengths = self.num_points - torch.arange(batch_size, device=torch_device) * 4
        point_attention_mask = (torch.arange(self.num_points, device=torch_device)[None] < lengths[:, None]).long()
        return point_values, point_coordinates, point_attention_mask

    def _prepare_modality_inputs(self, input_ids, config, batch_size: int | None = None):
        point_values, point_coordinates, point_attention_mask = self.create_point_clouds(len(input_ids))
        input_ids = input_ids.clone()
        ratio = config.point_config.downsampling_ratio
        for idx, (coordinates, mask) in enumerate(zip(point_coordinates, point_attention_mask)):
            num_point_tokens = len(torch.unique(coordinates[mask.bool()] // ratio, dim=0))
            input_ids[idx, 1 : 1 + num_point_tokens] = self.point_token_id
        return input_ids, {
            "point_values": point_values,
            "point_coordinates": point_coordinates,
            "point_attention_mask": point_attention_mask,
        }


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

    def test_batched_point_clouds(self):
        """
        Encoding padded point clouds together must give the same features as encoding them one by one. They have different
        sizes, because the Hilbert curve of each point cloud depends on its size.
        """
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.point_config.num_bins = 128
        # With the default value, the layers barely change the features, which would hide errors
        config.point_config.initializer_range = 0.3
        model = SpatialLMPointModel(config.point_config).to(torch_device).eval()
        point_values, point_coordinates, point_attention_mask = self.model_tester.create_point_clouds(
            3, grid_sizes=(10, 60, 10)
        )
        point_attention_mask[2, 5:] = 0  # fewer points than an attention patch

        with torch.no_grad():
            batched = model(point_values, point_coordinates, point_attention_mask).last_hidden_state
            single = [
                model(values[mask][None], coordinates[mask][None]).last_hidden_state
                for values, coordinates, mask in zip(point_values, point_coordinates, point_attention_mask.bool())
            ]
        torch.testing.assert_close(batched, torch.cat(single), rtol=1e-4, atol=1e-5)

    def test_space_filling_curves(self):
        """Values of the original implementation."""
        coordinates = torch.tensor([[0, 0, 0], [0, 0, 1], [1, 2, 3], [5, 0, 7], [7, 7, 7]], device=torch_device)
        self.assertEqual(z_order_encode(coordinates).tolist(), [0, 1, 29, 333, 511])
        for depth, expected in ((3, [0, 3, 48, 430, 365]), (5, [0, 7, 22, 154, 365])):
            depths = torch.full((5,), depth, device=torch_device)
            self.assertEqual(hilbert_encode(coordinates, depths).tolist(), expected)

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

        with torch.no_grad():
            features = model(point_values[None], point_coordinates[None]).last_hidden_state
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

    def test_point_outputs(self):
        """The outputs of the encoder must be available from the point features and from the whole model."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = SpatialLMForConditionalGeneration(config).to(torch_device).eval()
        point_inputs = {name: value for name, value in inputs_dict.items() if name.startswith("point_")}
        depths, hidden_sizes = config.point_config.depths, config.point_config.hidden_sizes

        with torch.no_grad():
            features = model.get_point_features(**point_inputs, output_hidden_states=True, output_attentions=True)
            outputs = model(**inputs_dict, output_hidden_states=True, output_attentions=True)
            tuple_outputs = model(**inputs_dict, return_dict=False)
        num_point_tokens = (inputs_dict["input_ids"] == config.point_token_id).sum()
        for point_outputs in (features, outputs.point_outputs):
            self.assertEqual(point_outputs.last_hidden_state.shape, (num_point_tokens, hidden_sizes[-1]))
            self.assertEqual(point_outputs.pooler_output.shape, (num_point_tokens, config.text_config.hidden_size))
            self.assertEqual(len(point_outputs.attentions), sum(depths))
            # The features of the last layer have the size of the last stage
            self.assertEqual(point_outputs.hidden_states[-1].shape, (num_point_tokens, hidden_sizes[-1]))
        self.assertIsInstance(tuple_outputs[-1], tuple)

    def test_point_order_invariance(self):
        """The features must not depend on the order in which the points are given."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.point_config.initializer_range = 0.3
        model = SpatialLMPointModel(config.point_config).to(torch_device).eval()
        point_values, point_coordinates, _ = self.model_tester.create_point_clouds(1)
        order = torch.randperm(point_values.shape[1], device=torch_device)

        with torch.no_grad():
            expected = model(point_values, point_coordinates).last_hidden_state
            features = model(point_values[:, order], point_coordinates[:, order]).last_hidden_state
        torch.testing.assert_close(features, expected, rtol=1e-4, atol=1e-5)

    def test_encoder_in_full_precision(self):
        """Like in the original implementation, the encoder stays in full precision when the model is loaded in half."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        with tempfile.TemporaryDirectory() as tmp_dir:
            SpatialLMForConditionalGeneration(config).save_pretrained(tmp_dir)
            model = SpatialLMForConditionalGeneration.from_pretrained(tmp_dir, dtype=torch.bfloat16)
        model.to(torch_device).eval()
        self.assertEqual({parameter.dtype for parameter in model.model.point_tower.parameters()}, {torch.float32})
        self.assertEqual({parameter.dtype for parameter in model.model.language_model.parameters()}, {torch.bfloat16})
        with torch.no_grad():
            self.assertEqual(model(**inputs_dict).logits.dtype, torch.bfloat16)


class SpatialLMConfigTest(unittest.TestCase):
    def get_original_config(self, model_type):
        return {
            "model_type": model_type,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_theta": 500000.0,
            "vocab_size": 99,
            "tie_word_embeddings": True,
            "point_backbone": "sonata",
            "point_config": {
                "enc_channels": [12, 24],
                "enc_depths": [2, 1],
                "enc_mode": True,
                "enc_num_head": [2, 4],
                "enc_patch_size": [8, 8],
                "in_channels": 6,
                "mask_token": True,
                "mlp_ratio": 4,
                "num_bins": 16,
                "order": ["z", "hilbert"],
                "stride": [2],
            },
            "point_token_id": 3,
            "projector": "mlp",
        }

    def test_original_config(self):
        """The configs of the original checkpoints are flat, and use other names for the encoder."""
        for config_class, text_model_type in ((SpatialLMQwenConfig, "qwen2"), (SpatialLMLlamaConfig, "llama")):
            original_config = self.get_original_config(config_class.model_type)
            # The generic class must also read the type of the language model
            for cls in (config_class, SpatialLMConfig):
                config = cls.from_dict(copy.deepcopy(original_config))
                config = cls.from_dict(config.to_dict())
                self.assertEqual(config.text_config.model_type, text_model_type)
                self.assertEqual(config.text_config.hidden_size, 64)
                self.assertEqual(config.text_config.vocab_size, 99)
                self.assertEqual(config.text_config.rope_parameters["rope_theta"], 500000.0)
                self.assertEqual(config.point_token_id, 3)
                self.assertEqual(config.point_config.hidden_sizes, [12, 24])
                self.assertEqual(config.point_config.depths, [2, 1])
                self.assertEqual(config.point_config.num_attention_heads, [2, 4])
                self.assertEqual(config.point_config.patch_size, 8)
                self.assertEqual(config.point_config.serialization_orders, ["z", "hilbert"])

    def test_unsupported_encoder(self):
        original_config = self.get_original_config("spatiallm_llama") | {"point_backbone": "scenescript"}
        with self.assertRaisesRegex(ValueError, "SpatialLM1.1"):
            SpatialLMLlamaConfig.from_dict(original_config)


@slow
@require_torch
class SpatialLMIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    qwen_checkpoint = "manycore-research/SpatialLM1.1-Qwen-0.5B"
    llama_checkpoint = "manycore-research/SpatialLM1.1-Llama-1B"
    system_message = {"role": "system", "content": "You are a helpful assistant."}

    def prepare_point_cloud(self):
        """Scan of a bedroom, as an array of shape `(num_points, 6)`."""
        path = hf_hub_download("manycore-research/SpatialLM-Testset", "pcd/scene0000_00.ply", repo_type="dataset")
        with open(path, "rb") as file:
            header, data = file.read().split(b"end_header\n", maxsplit=1)
        num_points = int(header.split(b"element vertex ")[1].split()[0])
        points = np.frombuffer(data, dtype=[("position", "<f4", 3), ("color", "u1", 4)], count=num_points)
        return np.concatenate([points["position"], points["color"][:, :3]], axis=1)

    def load(self, checkpoint):
        processor = SpatialLMProcessor(
            feature_extractor=SpatialLMFeatureExtractor(),
            tokenizer=AutoTokenizer.from_pretrained(checkpoint, padding_side="left"),
        )
        # The tokenizer of the Llama checkpoint does not have a padding token
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        model = AutoModelForMultimodalLM.from_pretrained(checkpoint, dtype=torch.float32, device_map=torch_device)
        return processor, model

    def generate(self, processor, model, system_messages, point_clouds, max_new_tokens=200):
        """Detect the layout of each point cloud, with greedy decoding. Returns the inputs, the
        numbers of point tokens and the generated texts."""
        code_template = (
            "@dataclass\nclass Wall:\n    ax: int\n    ay: int\n    az: int\n    bx: int\n    by: int\n    bz: int\n"
            "    height: int\n    thickness: int\n\n@dataclass\nclass Door:\n    wall_id: str\n    position_x: int\n"
            "    position_y: int\n    position_z: int\n    width: int\n    height: int\n\n@dataclass\nclass Window:\n"
            "    wall_id: str\n    position_x: int\n    position_y: int\n    position_z: int\n    width: int\n"
            "    height: int\n\n@dataclass\nclass Bbox:\n    class: str\n    position_x: int\n    position_y: int\n"
            "    position_z: int\n    angle_z: int\n    scale_x: int\n    scale_y: int\n    scale_z: int"
        )
        messages = [
            *system_messages,
            {
                "role": "user",
                "content": (
                    "<|point_start|><|point_pad|><|point_end|>Detect walls, doors, windows, boxes. "
                    f"The reference code is as followed: {code_template}"
                ),
            },
        ]
        inputs = processor.apply_chat_template(
            [messages] * len(point_clouds),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"point_clouds": point_clouds, "padding": True},
        ).to(torch_device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        texts = processor.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        num_point_tokens = (inputs["input_ids"] == model.config.point_token_id).sum(1).tolist()
        return inputs, num_point_tokens, texts

    def test_generate_qwen(self):
        inputs, num_point_tokens, (text,) = self.generate(
            *self.load(self.qwen_checkpoint), [self.system_message], [self.prepare_point_cloud()]
        )
        self.assertEqual(inputs["point_values"].shape, (1, 89769, 6))
        self.assertEqual(num_point_tokens, [320])

        # Generated with the original implementation, without its random shuffling of the serialization orders
        EXPECTED_TEXT = Expectations(
            {
                (None, None): "wall_0=Wall(2,4,2,132,4,2,133,0)\n"
                "wall_1=Wall(2,4,2,2,201,2,133,0)\n"
                "wall_2=Wall(132,4,2,132,150,2,133,0)\n"
                "wall_3=Wall(114,150,2,132,150,2,133,0)\n"
                "wall_4=Wall(114,150,2,114,170,2,133,0)\n"
                "wall_5=Wall(78,170,2,114,170,2,133,0)\n"
            }
        ).get_expectation()
        self.assertTrue(text.startswith(EXPECTED_TEXT), text)

    def test_generate_llama(self):
        processor, model = self.load(self.llama_checkpoint)
        inputs, num_point_tokens, (text,) = self.generate(
            processor, model, [], [self.prepare_point_cloud()], max_new_tokens=100
        )
        self.assertEqual((inputs["input_ids"] == processor.tokenizer.bos_token_id).sum(), 1)
        self.assertEqual(num_point_tokens, [320])

        # Generated with the original implementation, without its random shuffling of the serialization orders
        EXPECTED_TEXT = Expectations(
            {
                (None, None): "wall_0=Wall(0,3,3,132,3,3,131,0)\n"
                "wall_1=Wall(0,3,3,0,201,3,131,0)\n"
                "wall_2=Wall(132,3,3,132,201,3,131,0)\n"
                "wall_3=Wall(0,201,3,132,201,3,131,0)\n"
            }
        ).get_expectation()
        self.assertTrue(text.startswith(EXPECTED_TEXT), text)

    def test_generate_batched(self):
        """A smaller point cloud in the batch must not change the text of the other one."""
        point_cloud = self.prepare_point_cloud()
        half = point_cloud[point_cloud[:, 0] < np.median(point_cloud[:, 0])]
        processor, model = self.load(self.qwen_checkpoint)
        _, _, texts = self.generate(processor, model, [self.system_message], [point_cloud, half], max_new_tokens=60)
        for cloud, text in zip((point_cloud, half), texts):
            _, _, (expected,) = self.generate(processor, model, [self.system_message], [cloud], max_new_tokens=60)
            self.assertEqual(text, expected)
