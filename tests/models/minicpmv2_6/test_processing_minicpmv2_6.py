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

import unittest

import numpy as np

from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.utils import is_vision_available

from ...test_processing_common import ProcessorTesterMixin


if is_vision_available():
    from transformers import MiniCPMV2_5ImageProcessor, MiniCPMV2_6Processor, PreTrainedTokenizerFast


@require_vision
@require_torch
@require_torchvision
class MiniCPMV2_6ProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = MiniCPMV2_6Processor

    @staticmethod
    def prepare_processor_dict():
        # ChatML with the checkpoints' image placeholder
        chat_template = (
            "{%- for message in messages -%}"
            "{{- '<|im_start|>' + message['role'] + '\n' -}}"
            "{%- if message['content'] is string -%}{{- message['content'] -}}{%- else -%}"
            "{%- for item in message['content'] -%}"
            "{%- if item['type'] == 'image' -%}{{- '<unk>' -}}{%- else -%}{{- item['text'] -}}{%- endif -%}"
            "{%- endfor -%}{%- endif -%}{{- '<|im_end|>\n' -}}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"
        )
        return {"chat_template": chat_template, "num_image_tokens": 4}

    @classmethod
    def _setup_tokenizer(cls):
        return PreTrainedTokenizerFast.from_pretrained("openbmb/MiniCPM-V-4", pad_token="</s>")

    @classmethod
    def _setup_image_processor(cls):
        # One overview image and no slices keeps the tests fast.
        return MiniCPMV2_5ImageProcessor(scale_resolution=64, max_slice_nums=1)

    def test_sliced_image_placeholder(self):
        processor = self.get_processor()
        processor.image_processor.max_slice_nums = 6
        # 200 x 300 px is ~15x scale_resolution**2 -> 2 rows x 3 columns of slices
        image = np.random.randint(255, size=(3, 200, 300), dtype=np.uint8)
        inputs = processor(text=processor.image_token, images=[image], return_tensors="pt")

        self.assertEqual(inputs["pixel_values"].shape[0], 7)  # overview + 6 slices
        image_tokens = processor.image_token * 4
        one_slice = f"<slice>{image_tokens}</slice>"
        expected = processor.tokenizer(f"<image>{image_tokens}</image>{one_slice * 3}\n{one_slice * 3}")
        self.assertListEqual(inputs["input_ids"][0].tolist(), expected["input_ids"])

        num_tokens = processor._get_num_multimodal_tokens(image_sizes=[(200, 300)])
        self.assertListEqual(num_tokens["num_image_patches"], [7])
        self.assertListEqual(num_tokens["num_image_tokens"], [28])
