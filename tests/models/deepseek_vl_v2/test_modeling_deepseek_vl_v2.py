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
"""Testing suite for the PyTorch DeepSeek-VL2 model."""

import unittest

from transformers import AutoProcessor, DeepseekVLV2Config, is_torch_available, is_vision_available
from transformers.testing_utils import Expectations, require_torch, slow, torch_device

from ..._helpers import floats_tensor
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers import DeepseekVLV2ForConditionalGeneration, DeepseekVLV2Model

if is_vision_available():
    from transformers.image_utils import load_image


class DeepseekVLV2VisionText2TextModelTester(VLMModelTester):
    base_model_class = DeepseekVLV2Model
    config_class = DeepseekVLV2Config
    conditional_generation_class = DeepseekVLV2ForConditionalGeneration

    small_config_overrides = {
        # 8 px images, 2 px patches: 4x4 patches, merged 2x2 -> 2x2 tokens per view.
        # Global 2 rows x (2 + newline) + 1 separator + one local tile 2 x (2 + newline) = 13.
        "num_image_tokens": 13,
        "image_token_id": 1,
        "image_size": 8,
        "patch_size": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "pad_token_id": 4,
        # DeepSeek-V2 MoE with MLA, as in deepseek-vl2-small
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "first_k_dense_replace": 1,
        "q_lora_rank": None,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 32,
        "vision_hidden_act": "gelu_pytorch_tanh",
        "vision_use_head": False,
    }

    def get_additional_inputs(self, config, input_ids, modality_inputs, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        return {
            "pixel_values_local": floats_tensor([batch_size, self.num_channels, self.image_size, self.image_size]),
            "num_local_patches": torch.ones(batch_size, dtype=torch.long, device=torch_device),
            "image_spatial_crop": torch.ones((batch_size, 2), dtype=torch.long, device=torch_device),
        }


@require_torch
class DeepseekVLV2ModelTest(VLMModelTest, UnittestCompatMixin):
    model_tester_class = DeepseekVLV2VisionText2TextModelTester
    # The image features need the local tiles, their count and their grid alongside `pixel_values`.
    additional_model_inputs = ["pixel_values_local", "num_local_patches", "image_spatial_crop"]

    @unittest.skip(
        reason="DeepseekV2 computes RoPE in the complex domain; tests/models/deepseek_v2 overrides this check for it."
    )
    def test_model_rope_scaling_frequencies(self):
        pass

    @unittest.skip(
        reason="DeepseekV2Config's TP plan always lists self_attn.q_b_proj, which does not exist when q_lora_rank is "
        "None (deepseek-vl2-small and deepseek-vl2)."
    )
    def test_tp_plan_matches_params(self):
        pass

    @unittest.skip("New model: `cache` only, no `past_key_values` BC")
    def test_bc_cache_name_forward(self):
        pass


@slow
@require_torch
class DeepseekVLV2IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "deepseek-community/deepseek-vl2-tiny"
    # DeepSeek's own demo image from github.com/deepseek-ai/DeepSeek-VL2 (images/monday.jpg).
    image_url = url_to_local_path("https://raw.githubusercontent.com/deepseek-ai/DeepSeek-VL2/main/images/monday.jpg")
    cats_url = url_to_local_path(
        "https://huggingface.co/datasets/hf-internal-testing/fixtures-coco/resolve/main/val2017/000000039769.jpg"
    )

    def setUp(self):
        super().setUp()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = DeepseekVLV2ForConditionalGeneration.from_pretrained(
            self.model_id, dtype=torch.bfloat16, device_map=torch_device
        )
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "Describe this image in one sentence."}],
            }
        ]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def generate(self, prompts, images, **processor_kwargs):
        inputs = self.processor(
            text=prompts, images=images, add_special_tokens=False, return_tensors="pt", **processor_kwargs
        ).to(self.model.device, dtype=self.model.dtype)
        generated = self.model.generate(**inputs, max_new_tokens=24, do_sample=False)
        return self.processor.batch_decode(generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    def test_tiny_matches_the_original_implementation(self):
        text = self.generate(self.prompt, [load_image(self.image_url)])
        # Matches the greedy output of the original deepseek-ai/DeepSeek-VL2 code (bf16, CPU); identical on an sm86 GPU.
        expected = Expectations(
            {
                (None, None): ['A small dog is sleeping peacefully on a blue wooden floor with the text "MONDAY. JUST...MONDAY." above'],
            }
        ).get_expectation()  # fmt: skip
        self.assertEqual(text, expected)

    def test_batched_generation(self):
        self.processor.tokenizer.padding_side = "left"
        text = self.generate(
            [self.prompt, self.prompt], [load_image(self.image_url), load_image(self.cats_url)], padding=True
        )
        expected = Expectations(
            {
                (None, None): [
                    'A small dog is sleeping peacefully on a blue wooden floor with the text "MONDAY. JUST...MONDAY." above',
                    "Two cats are sleeping on a pink couch next to remote controls.",
                ],
            }
        ).get_expectation()  # fmt: skip
        self.assertEqual(text, expected)

    def test_generation_without_cropping(self):
        text = self.generate(self.prompt, [load_image(self.image_url)], crop_to_patches=False)
        expected = Expectations(
            {
                (None, None): ['A small dog is lying down on a blue wooden floor with the text "MONDAY. JUST...MONDAY." above'],
            }
        ).get_expectation()  # fmt: skip
        self.assertEqual(text, expected)
