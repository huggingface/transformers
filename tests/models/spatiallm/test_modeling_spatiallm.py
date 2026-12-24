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

from ..._helpers import floats_tensor, ids_tensor
from ...multimodal_tester import MultiModalModelTest, MultiModalModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import AutoModelForMultimodalLM, SpatialLMForConditionalGeneration, SpatialLMModel
    from transformers.models.spatiallm.modeling_spatiallm import hilbert_encode, z_order_encode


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

    def create_point_clouds(self, batch_size: int):
        """Point clouds with different numbers of points, and a single point per voxel."""
        point_values = floats_tensor([batch_size, self.num_points, self.point_num_channels])
        voxels = torch.cartesian_prod(*[torch.arange(self.grid_size)] * 3)
        point_coordinates = torch.stack(
            [voxels[torch.randperm(len(voxels))[: self.num_points]] for _ in range(batch_size)]
        ).to(torch_device)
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

    def test_reverse_loading_mapping(self):
        # The prefixes of the original checkpoints are only visible on the model with a head
        super().test_reverse_loading_mapping(skip_base_model=True)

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
        """Encoding padded point clouds together must give the same features as encoding them one by one."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = SpatialLMModel(config).to(torch_device).eval()
        point_values, point_coordinates, point_attention_mask = self.model_tester.create_point_clouds(3)

        with torch.no_grad():
            batched = model.get_point_features(point_values, point_coordinates, point_attention_mask).pooler_output
            single = [
                model.get_point_features(values[mask][None], coordinates[mask][None]).pooler_output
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

    def test_generate_from_inputs_embeds_and_point_clouds(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = SpatialLMForConditionalGeneration(config).to(torch_device).eval()
        inputs = {name: value for name, value in inputs_dict.items() if name != "input_ids"}
        generation_kwargs = {"max_new_tokens": 3, "min_new_tokens": 3, "do_sample": False}
        expected = model.generate(input_ids=inputs_dict["input_ids"], **inputs, **generation_kwargs)
        inputs_embeds = model.get_input_embeddings()(inputs_dict["input_ids"])
        output = model.generate(inputs_embeds=inputs_embeds, **inputs, **generation_kwargs)
        self.assertEqual(output.tolist(), expected[:, inputs_dict["input_ids"].shape[1] :].tolist())

    def test_point_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = SpatialLMForConditionalGeneration(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**inputs_dict, output_hidden_states=True, output_attentions=True)
            tuple_outputs = model(**inputs_dict, return_dict=False)
        num_layers = sum(config.point_config.depths)
        self.assertEqual(len(outputs.point_outputs.attentions), num_layers)
        self.assertGreaterEqual(len(outputs.point_outputs.hidden_states), num_layers)
        self.assertIsInstance(tuple_outputs[-1], tuple)

    def test_beam_search_with_different_point_clouds(self):
        """Each beam must see the point cloud of its own prompt."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = SpatialLMForConditionalGeneration(config).to(torch_device).eval()
        generation_kwargs = {"num_beams": 3, "num_return_sequences": 2, "max_new_tokens": 4, "min_new_tokens": 4}
        generation_kwargs |= {"do_sample": False, "pad_token_id": 0}
        batched = model.generate(**inputs_dict, **generation_kwargs)
        for idx in range(len(inputs_dict["input_ids"])):
            inputs = {name: value[idx : idx + 1] for name, value in inputs_dict.items()}
            single = model.generate(**inputs, **generation_kwargs)
            self.assertEqual(batched[2 * idx : 2 * idx + 2].tolist(), single.tolist())

    def test_batched_point_clouds_of_different_sizes(self):
        """The Hilbert curve depends on the size of the scan, so each point cloud of a batch must have its own."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.point_config.num_bins = 128
        model = SpatialLMModel(config).to(torch_device).eval()
        point_values, _, _ = self.model_tester.create_point_clouds(2)
        point_coordinates = [
            ids_tensor([self.model_tester.num_points, 3], size).unique(dim=0).to(torch_device) for size in (10, 60)
        ]
        num_points = min(len(coordinates) for coordinates in point_coordinates)
        point_values = point_values[:, :num_points]
        point_coordinates = torch.stack([coordinates[-num_points:] for coordinates in point_coordinates])

        with torch.no_grad():
            batched = model.get_point_features(point_values, point_coordinates).pooler_output
            single = [
                model.get_point_features(values[None], coordinates[None]).pooler_output
                for values, coordinates in zip(point_values, point_coordinates)
            ]
        torch.testing.assert_close(batched, torch.cat(single), rtol=1e-4, atol=1e-5)

    def test_point_order_invariance(self):
        """The features must not depend on the order in which the points are given."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = SpatialLMModel(config).to(torch_device).eval()
        point_values, point_coordinates, _ = self.model_tester.create_point_clouds(1)
        order = torch.randperm(point_values.shape[1], device=torch_device)

        with torch.no_grad():
            expected = model.get_point_features(point_values, point_coordinates).pooler_output
            features = model.get_point_features(point_values[:, order], point_coordinates[:, order]).pooler_output
        torch.testing.assert_close(features, expected, rtol=1e-4, atol=1e-5)

    def test_get_point_features_output(self):
        """The features must keep the outputs of the encoder, like `get_image_features` in the common tests."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = SpatialLMForConditionalGeneration(config).to(torch_device).eval()
        point_inputs = self.model_tester.create_point_clouds(2)
        depths, hidden_sizes = config.point_config.depths, config.point_config.hidden_sizes

        with torch.no_grad():
            outputs = model.get_point_features(*point_inputs, output_hidden_states=True, output_attentions=True)
        num_point_tokens = outputs.last_hidden_state.shape[0]
        self.assertEqual(outputs.last_hidden_state.shape, (num_point_tokens, hidden_sizes[-1]))
        self.assertEqual(outputs.pooler_output.shape, (num_point_tokens, config.text_config.hidden_size))
        self.assertEqual(len(outputs.attentions), sum(depths))
        # The features of the last layer have the size of the last stage
        self.assertEqual(outputs.hidden_states[-1].shape, (num_point_tokens, hidden_sizes[-1]))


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
