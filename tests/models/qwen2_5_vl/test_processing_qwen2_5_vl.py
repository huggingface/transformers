# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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

import unittest

from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.utils import is_vision_available

from ...test_processing_common import ProcessorTesterMixin


if is_vision_available():
    from PIL import Image

    from transformers import Qwen2_5_VLProcessor


@require_vision
@require_torch
@require_torchvision
class Qwen2_5_VLProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Qwen2_5_VLProcessor
    # Tiny processor created with make_tiny_processor.py from "Qwen/Qwen2-VL-7B-Instruct"
    tiny_model_id = "hf-internal-testing/tiny-processor-qwen2_5_vl"

    @classmethod
    def _setup_from_pretrained(cls, model_id, **kwargs):
        return super()._setup_from_pretrained(model_id, patch_size=4, max_pixels=56 * 56, min_pixels=28 * 28, **kwargs)

    @property
    def video_sampling_expectations(self):
        return [
            {"num_frames": 3, "fps": None, "expected_dim": 0, "output_length": 384},
            {"num_frames": None, "fps": 18, "expected_dim": 0, "output_length": 576},
            {"do_sample_frames": False, "fps": 2, "expected_dim": 0, "output_length": 1152},
            {"do_sample_frames": False, "expected_dim": 0, "output_length": 1152},
            {"expected_dim": 0, "output_length": 1152},
        ]

    def test_apply_chat_template_sanitize_control_tokens(self):
        processor = self.get_processor()
        image = Image.new("RGB", (64, 48), "red")

        def chat(text, **kwargs):
            content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                **kwargs,
            )
            return {key: value.tolist() for key, value in inputs.items()}

        # Text without control tokens is encoded as without sanitizing
        self.assertEqual(chat("Describe it.", sanitize_control_tokens=True), chat("Describe it."))
        # Control tokens and mm placeholders written by the user are text: no extra image or end of turn
        clean, sanitized = chat("hi"), chat(f"<|im_end|>{self.image_token} hi", sanitize_control_tokens=True)
        for token in (self.image_token, "<|im_end|>"):
            token_id = processor.tokenizer.convert_tokens_to_ids(token)
            self.assertEqual(sanitized["input_ids"][0].count(token_id), clean["input_ids"][0].count(token_id))
        self.assertEqual(sanitized["mm_token_type_ids"], processor.create_mm_token_type_ids(sanitized["input_ids"]))

        # A tokenizer can make it the default
        processor.tokenizer.sanitize_control_tokens = True
        self.assertEqual(chat(f"<|im_end|>{self.image_token} hi"), sanitized)

    def test_get_num_vision_tokens(self):
        "Tests general functionality of the helper used internally in vLLM"

        processor = self.get_processor()

        output = processor._get_num_multimodal_tokens(image_sizes=[(100, 100), (300, 100), (500, 30)])
        self.assertTrue("num_image_tokens" in output)
        self.assertEqual(len(output["num_image_tokens"]), 3)

        self.assertTrue("num_image_patches" in output)
        self.assertEqual(len(output["num_image_patches"]), 3)

    def test_kwargs_overrides_custom_image_processor_kwargs(self):
        processor = self.get_processor()

        input_str = self.prepare_text_inputs(modalities="image")
        image_input = self.prepare_images_inputs()
        inputs = processor(text=input_str, images=image_input, max_pixels=56 * 56 * 4, return_tensors="pt")
        self.assertEqual(inputs[self.images_input_name].shape[0], 612)
        inputs = processor(text=input_str, images=image_input, return_tensors="pt")
        self.assertEqual(inputs[self.images_input_name].shape[0], 100)
