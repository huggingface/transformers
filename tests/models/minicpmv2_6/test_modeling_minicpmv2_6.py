# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch MiniCPM-V 2.6 model."""

import unittest

from transformers import AutoProcessor, MiniCPMV2_6Config, is_torch_available
from transformers.testing_utils import (
    Expectations,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...vlm_tester import VLMModelTester
from ..minicpmv2_5 import test_modeling_minicpmv2_5


if is_torch_available():
    import torch

    from transformers import MiniCPMV2_6ForConditionalGeneration, MiniCPMV2_6Model


class MiniCPMV2_6VisionText2TextModelTester(VLMModelTester):
    base_model_class = MiniCPMV2_6Model
    config_class = MiniCPMV2_6Config
    conditional_generation_class = MiniCPMV2_6ForConditionalGeneration

    small_config_overrides = {
        "batch_size": 2,
        "image_size": 32,
        "patch_size": 8,  # each test image is one 4x4-patch slice
        "resampler_num_latents": 4,  # ... which the resampler turns into 4 tokens
        "resampler_num_heads": 4,
        "num_image_tokens": 4,
        "hidden_size": 128,
        "intermediate_size": 37,
        "num_attention_heads": 4,
        "hidden_act": "silu",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "vision_hidden_act": "gelu_pytorch_tanh",
        "vision_intermediate_size": 37,
    }

    # Same image inputs as MiniCPM-V 2.5
    create_pixel_values = test_modeling_minicpmv2_5.MiniCPMV2_5VisionText2TextModelTester.create_pixel_values
    get_additional_inputs = test_modeling_minicpmv2_5.MiniCPMV2_5VisionText2TextModelTester.get_additional_inputs


@require_torch
class MiniCPMV2_6ModelTest(test_modeling_minicpmv2_5.MiniCPMV2_5ModelTest):
    model_tester_class = MiniCPMV2_6VisionText2TextModelTester


@slow
@require_torch_accelerator
class MiniCPMV2_6IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    # `revision`: the Hub PR with the converted config and processor files (the weights are the original ones)
    def _describe_image(self, model_id, revision):
        processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        model = MiniCPMV2_6ForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map=torch_device
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path("http://images.cocodataset.org/val2017/000000039769.jpg"),
                    },
                    {"type": "text", "text": "What is in this image?"},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(torch_device)
        output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        return processor.post_process_image_text_to_text(output[:, inputs["input_ids"].shape[1] :])[0]

    def test_minicpm_v_4_vision_generation(self):
        decoded = self._describe_image("openbmb/MiniCPM-V-4", revision="refs/pr/6")
        expected_texts = Expectations(
            {
                ("cuda", None): (
                    "The image features two cats lying on a pink surface. There are also remote controls present in the "
                    "scene."
                ),
            }
        )
        self.assertEqual(decoded, expected_texts.get_expectation())

    def test_minicpm_v_2_6_vision_generation(self):
        decoded = self._describe_image("openbmb/MiniCPM-V-2_6", revision="refs/pr/60")
        expected_texts = Expectations(
            {
                ("cuda", None): (
                    "The image features two cats lying on a pink surface. One cat is on the left side, stretching "
                    "out with its paws up, while the other cat on the right is curled up, with its head resting on "
                    "its paw. There are also two remote controls in the image, one near the left cat and the other"
                ),
            }
        )
        self.assertEqual(decoded, expected_texts.get_expectation())
