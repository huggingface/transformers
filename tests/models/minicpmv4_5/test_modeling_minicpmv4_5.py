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
"""Testing suite for the PyTorch MiniCPM-V 4.5 model."""

import unittest

from transformers import AutoProcessor, MiniCPMV4_5Config, is_torch_available
from transformers.testing_utils import (
    Expectations,
    require_torch,
    require_torch_accelerator,
    require_torchcodec,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...vlm_tester import VLMModelTester
from ..minicpmv2_6 import test_modeling_minicpmv2_6


if is_torch_available():
    import torch

    from transformers import MiniCPMV4_5ForConditionalGeneration, MiniCPMV4_5Model


class MiniCPMV4_5VisionText2TextModelTester(VLMModelTester):
    base_model_class = MiniCPMV4_5Model
    config_class = MiniCPMV4_5Config
    conditional_generation_class = MiniCPMV4_5ForConditionalGeneration

    small_config_overrides = {
        "batch_size": 2,
        "video_token_id": 4,  # low id, so it survives tests that shrink the embedding table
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

    # Same image inputs as MiniCPM-V 2.6
    create_pixel_values = test_modeling_minicpmv2_6.MiniCPMV2_6VisionText2TextModelTester.create_pixel_values
    get_additional_inputs = test_modeling_minicpmv2_6.MiniCPMV2_6VisionText2TextModelTester.get_additional_inputs


@require_torch
class MiniCPMV4_5ModelTest(test_modeling_minicpmv2_6.MiniCPMV2_6ModelTest):
    model_tester_class = MiniCPMV4_5VisionText2TextModelTester

    def _video_features_prepare_config_and_inputs(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        patch_size = self.model_tester.patch_size
        side = self.model_tester.image_size // patch_size
        patch_position_ids = torch.cartesian_prod(torch.arange(side), torch.arange(side)).repeat(5, 1, 1)
        # Two groups of frames (2 and 3), one slice each, every frame a single row of side x side patches
        inputs_dict = {
            "pixel_values_videos": floats_tensor([5, 3, patch_size, side * side * patch_size]),
            "pixel_attention_mask_videos": torch.ones(5, side * side, dtype=torch.bool, device=torch_device),
            "patch_position_ids_videos": patch_position_ids.to(torch_device),
            "temporal_ids": torch.tensor([[0, 5, -1], [10, 15, 20]], device=torch_device),
        }
        return config, inputs_dict

    def test_video_frames_attended_per_group(self):
        config, inputs_dict = self._video_features_prepare_config_and_inputs()
        model = MiniCPMV4_5Model(config).to(torch_device).eval()
        # Shifting the second group's timestamps and the first group's padding changes only the second group's tokens
        shifted_ids = torch.tensor([[0, 5, -9], [13, 18, 23]], device=torch_device)
        with torch.no_grad():
            features = model.get_video_features(**inputs_dict).pooler_output
            shifted = model.get_video_features(**{**inputs_dict, "temporal_ids": shifted_ids}).pooler_output
        self.assertEqual(features.shape, (2, config.resampler_num_latents, config.text_config.hidden_size))
        torch.testing.assert_close(features[0], shifted[0])
        self.assertFalse(torch.allclose(features[1], shifted[1]))


@slow
@require_torch_accelerator
class MiniCPMV4_5IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "openbmb/MiniCPM-V-4_5"
    revision = "refs/pr/23"

    @require_torchcodec
    def test_small_model_video_generation(self):
        processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        model = MiniCPMV4_5ForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, dtype=torch.bfloat16, device_map=torch_device
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/fixtures_videos/resolve/main/sample_demo_1.mp4"
                        ),
                    },
                    {"type": "text", "text": "Describe the video."},
                ],
            }
        ]
        # A budget of 20 frames packs the 9.7 s clip 3 frames per group
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            processor_kwargs={"max_num_frames": 20},
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(torch_device)
        output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        decoded = processor.post_process_image_text_to_text(output[:, inputs["input_ids"].shape[1] :])[0]
        expected_texts = Expectations(
            {
                ("cuda", None): (
                    "The video begins with a little girl sitting on a bed, wearing glasses and a green shirt, reading"
                ),
            }
        )
        self.assertEqual(decoded, expected_texts.get_expectation())
