# Copyright 2026 Cohere and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch CohereCompass model."""

import unittest

import pytest

from transformers import (
    AutoProcessor,
    CohereCompassConfig,
    CohereCompassTextConfig,
    is_torch_available,
)
from transformers.testing_utils import Expectations, require_torch, require_torch_accelerator, slow, torch_device

from ..._helpers import floats_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch
    from torch import nn

    from transformers import (
        CohereCompassForCausalLM,
        CohereCompassForConditionalGeneration,
        CohereCompassModel,
        CohereCompassTextForSequenceClassification,
        CohereCompassTextModel,
    )
    from transformers.modeling_outputs import BaseModelOutputWithPast


class CohereCompassTextModelTester(CausalLMModelTester):
    base_model_class = CohereCompassTextModel
    config_class = CohereCompassTextConfig
    causal_lm_class = CohereCompassForCausalLM
    sequence_classification_class = CohereCompassTextForSequenceClassification

    small_config_overrides = {
        "batch_size": 2,
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "layer_types": ["full_attention", "sliding_attention"],
        "rope_parameters": {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 10_000,
                "mrope_section": [1, 1, 2],
            },  # RoPE layers
            "sliding_attention": None,  # NoPE layers
        },
    }


@require_torch
class CohereCompassTextModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = CohereCompassTextModelTester

    def test_text_config_is_causal(self):
        config = self.model_tester.get_config().to_dict()
        self.assertTrue(CohereCompassTextConfig(**{**config, "is_causal": True}).is_causal)
        self.assertFalse(CohereCompassTextConfig(**{**config, "is_causal": False}).is_causal)

    def test_rope_parameters_are_per_layer_type(self):
        config = self.model_tester.get_config().to_dict()
        config = CohereCompassTextConfig(
            **{
                **config,
                "layer_types": ["full_attention", "sliding_attention"],
                "rope_parameters": {
                    "full_attention": {"rope_type": "default", "rope_theta": 20_000, "mrope_section": [1, 1, 2]},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10_000, "mrope_section": [1, 1, 2]},
                },
            }
        )
        self.assertEqual(config.rope_parameters["full_attention"]["rope_theta"], 20_000)
        self.assertEqual(config.rope_parameters["sliding_attention"]["rope_theta"], 10_000)

        model = CohereCompassTextModel(config)
        self.assertFalse(
            torch.equal(
                model.rotary_emb.full_attention_inv_freq,
                model.rotary_emb.sliding_attention_inv_freq,
            )
        )

    def test_null_rope_parameters_disable_position_embeddings(self):
        config = self.model_tester.get_config().to_dict()
        config = CohereCompassTextConfig(
            **{
                **config,
                "layer_types": ["full_attention", "sliding_attention"],
                "sliding_window": 4,
                "rope_parameters": {
                    "full_attention": None,
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10_000, "mrope_section": [1, 1, 2]},
                },
            }
        )
        model = CohereCompassTextModel(config).to(torch_device)

        self.assertIsNone(config.rope_parameters["full_attention"])
        self.assertFalse(hasattr(model.rotary_emb, "full_attention_inv_freq"))
        self.assertTrue(hasattr(model.rotary_emb, "sliding_attention_inv_freq"))
        outputs = model(torch.randint(0, config.vocab_size, (2, 8), device=torch_device))
        self.assertEqual(outputs.last_hidden_state.shape, (2, 8, config.hidden_size))

    def test_sequence_classification_pooling(self):
        class StaticBackbone(nn.Module):
            def __init__(self, hidden_states):
                super().__init__()
                self.hidden_states = hidden_states

            def forward(self, *args, **kwargs):
                return BaseModelOutputWithPast(last_hidden_state=self.hidden_states)

        input_ids = torch.tensor([[1, 2, 0]], device=torch_device)
        attention_mask = torch.tensor([[1, 1, 0]], device=torch_device)
        hidden_states = torch.zeros(1, 3, self.model_tester.hidden_size, device=torch_device)
        hidden_states[0, :, 0] = torch.tensor([1.0, 2.0, 10.0], device=torch_device)

        for pooling, expected_score in {"bos": 1.0, "eos": 2.0, "mean": 1.5}.items():
            config = self.model_tester.get_config()
            config.num_labels = 1
            config.pooling = pooling
            model = CohereCompassTextForSequenceClassification(config).to(torch_device).eval()
            model.model = StaticBackbone(hidden_states)
            with torch.no_grad():
                model.score.weight.zero_()
                model.score.weight[0, 0] = 1
                output = model(input_ids=input_ids, attention_mask=attention_mask)
            torch.testing.assert_close(output.logits, torch.tensor([[expected_score]], device=torch_device))


class CohereCompassModelTester(VLMModelTester):
    base_model_class = CohereCompassModel
    config_class = CohereCompassConfig

    conditional_generation_class = CohereCompassForConditionalGeneration

    small_config_overrides = {
        "batch_size": 2,
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "image_token_id": 5,
        "vision_start_token_id": 6,
        "vision_end_token_id": 7,
        "video_token_id": 8,
        "image_size": 64,
        "patch_size": 16,
        "num_position_embeddings": 64,
        "num_image_tokens": 4,
        "hidden_act": "silu",
        "depth": 2,
        "num_heads": 4,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "deepstack_visual_indexes": [0],
        "layer_types": ["full_attention", "sliding_attention"],
        "rope_parameters": {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 10_000,
                "mrope_section": [1, 1, 2],
            },
            "sliding_attention": None,
        },
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values["out_hidden_size"] = values["hidden_size"]
        return values

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {
            self.video_token_id,
            self.vision_start_token_id,
            self.vision_end_token_id,
        }

    def create_pixel_values(self, batch_size: int | None = None):
        # Override to 5D for patch-based models
        batch_size = batch_size if batch_size is not None else self.batch_size
        patches_per_image = (self.image_size // self.patch_size) ** 2
        return floats_tensor(
            [
                batch_size * patches_per_image,
                self.num_channels * (self.patch_size**2) * self.temporal_patch_size,
            ]
        )

    def place_image_tokens(self, input_ids, config):
        input_ids = input_ids.clone()
        input_ids[:, 0] = config.vision_start_token_id
        input_ids[:, 1 : self.num_image_tokens + 1] = config.image_token_id
        return input_ids

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == self.image_token_id] = 1
        return {
            "image_grid_thw": torch.tensor([[1, 4, 4]] * batch_size, device=torch_device),
            "mm_token_type_ids": mm_token_type_ids,
        }

    def prepare_text_inputs(self):
        input_ids = torch.randint(3, self.vocab_size, (self.batch_size, self.seq_length), device=torch_device)
        attention_mask = torch.ones_like(input_ids)
        return input_ids, attention_mask

    def prepare_image_inputs(self, config):
        """A single-image, single-row batch with the correct number of image placeholder tokens."""
        vision_config = config.vision_config
        grid_t, grid_h, grid_w = 1, 2, 2
        num_patches = grid_t * grid_h * grid_w
        patch_dim = (
            vision_config.in_channels
            * vision_config.temporal_patch_size
            * vision_config.patch_size
            * vision_config.patch_size
        )
        num_image_tokens = num_patches // (vision_config.spatial_merge_size**2)
        image_grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], device=torch_device)
        pixel_values = torch.randn(num_patches, patch_dim, device=torch_device)
        ids = (
            [10, self.vision_start_token_id]
            + [self.image_token_id] * num_image_tokens
            + [self.vision_end_token_id, 11]
        )
        input_ids = torch.tensor([ids], device=torch_device)
        attention_mask = torch.ones_like(input_ids)
        mm_token_type_ids = (input_ids == self.image_token_id).int()
        return input_ids, attention_mask, pixel_values, image_grid_thw, mm_token_type_ids


@require_torch
class CohereCompassModelTest(VLMModelTest, UnittestCompatMixin):
    model_tester_class = CohereCompassModelTester

    @unittest.skip("CohereCompass does not support video modeling.")
    def test_get_video_features_attentions(self):
        pass

    @unittest.skip("CohereCompass does not support video modeling.")
    def test_get_video_features_hidden_states(self):
        pass

    def test_model_vl_text_input_forward(self):
        config = self.model_tester.get_config()
        model = CohereCompassModel(config).to(torch_device).eval()
        input_ids, attention_mask = self.model_tester.prepare_text_inputs()
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        self.assertEqual(
            out.last_hidden_state.shape,
            (self.model_tester.batch_size, self.model_tester.seq_length, config.text_config.hidden_size),
        )

    def test_conditional_generation_multiple_images(self):
        config = self.model_tester.get_config()
        model = CohereCompassForConditionalGeneration(config).to(torch_device).eval()
        input_ids, _, pixel_values, image_grid_thw, mm_token_type_ids = self.model_tester.prepare_image_inputs(config)
        input_ids = torch.cat([input_ids, input_ids[:, 1:]], dim=1)
        mm_token_type_ids = torch.cat([mm_token_type_ids, mm_token_type_ids[:, 1:]], dim=1)
        attention_mask = torch.ones_like(input_ids)
        pixel_values = torch.cat([pixel_values, pixel_values], dim=0)
        image_grid_thw = torch.cat([image_grid_thw, image_grid_thw], dim=0)
        with torch.no_grad():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
            )
        self.assertEqual(output.logits.shape[:2], input_ids.shape)

    @pytest.mark.torch_compile_test
    def test_vision_tower_no_repeat_interleave_graph_break(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = CohereCompassModel(config).to(torch_device).eval()
        with torch.no_grad():
            explanation = torch._dynamo.explain(model.visual)(
                inputs_dict["pixel_values"], grid_thw=inputs_dict["image_grid_thw"]
            )
        frames = [b.user_stack[-1].name for b in explanation.break_reasons]
        self.assertNotIn("get_vision_interpolation_indices_and_weights", frames)


@slow
@require_torch_accelerator
class CohereCompassIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "CohereLabs/North-Micro-Vision-Instruct"
    image_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "url": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen2_vl_demo_small.jpg",
                },
                {"type": "text", "text": "What kind of dog is this?"},
            ],
        }
    ]
    text_messages = [{"role": "user", "content": [{"type": "text", "text": "Write a haiku about the ocean."}]}]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Dropped again by the mixin's `tearDownClass`.
        cls.model = None

    @classmethod
    def get_model(cls):
        if cls.model is None:
            cls.model = CohereCompassForConditionalGeneration.from_pretrained(
                cls.model_id, dtype="auto", device_map="auto"
            )
        return cls.model

    def setUp(self):
        super().setUp()
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def test_small_model_integration_test(self):
        model = self.get_model()
        expected_texts = Expectations(
            {
                ("cuda", None): "The dog in the picture is a Labrador Retriever. Labradors are known for their friendly and outgoing nature, making them excellent family pets. They are",
                ("xpu", 5): "The dog in the picture is a Labrador Retriever. Labradors are known for their friendly and outgoing nature, making them excellent family pets. They are",
                ("tpu", None): "The dog in the picture is a Labrador Retriever. Labradors are known for their friendly and outgoing nature, making them excellent family pets. They are",
            }
        )  # fmt: skip

        inputs = self.processor.apply_chat_template(
            self.image_messages,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device, dtype=model.dtype)
        output = model.generate(**inputs, max_new_tokens=30, do_sample=False)

        self.assertEqual(
            self.processor.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True),
            expected_texts.get_expectation(),
        )

    def test_small_model_integration_test_batch(self):
        model = self.get_model()
        expected_texts = Expectations(
            {
                ("cuda", (8, 6)): [
                    "The dog in the picture is a Labrador Retriever. Labradors are known for their friendly and outgoing nature, making them excellent family pets. They are",
                    "Waves of blue embrace,\nWhispering secrets in the sea,\nNature's symphony.",
                ],
                ("xpu", 5): [
                    'The dog in the picture is a Labrador Retriever. Labradors are known for their friendly and outgoing nature, often described as "the joy of the',
                    "Waves of blue embrace,\nWhispering secrets in the sea,\nNature's symphony.",
                ],
                ("tpu", None): [
                    "The dog in the picture is a Labrador Retriever. Labradors are known for their friendly and outgoing nature, making them excellent family pets. They are",
                    "Waves of blue embrace,\nWhispering secrets in the sea,\nNature's symphony.",
                ],
            }
        )  # fmt: skip

        # Mixed image and text-only prompts, left-padded to the same length.
        inputs = self.processor.apply_chat_template(
            [self.image_messages, self.text_messages],
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            return_tensors="pt",
            processor_kwargs={"padding": True, "padding_side": "left"},
        ).to(model.device, dtype=model.dtype)
        output = model.generate(**inputs, max_new_tokens=30, do_sample=False)

        self.assertEqual(
            self.processor.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True),
            expected_texts.get_expectation(),
        )
