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

from transformers import AutoTokenizer, BagelImageProcessor, BagelProcessor
from transformers.testing_utils import require_torch, require_vision

from ...test_processing_common import ProcessorTesterMixin


@require_vision
@require_torch
class BagelProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = BagelProcessor

    @classmethod
    def _setup_tokenizer(cls):
        # BAGEL uses the Qwen2 tokenizer; this tiny copy has the same vision special tokens.
        return AutoTokenizer.from_pretrained("hf-internal-testing/tiny-processor-qwen2_vl")

    @staticmethod
    def prepare_processor_dict():
        # The chat template of the BAGEL checkpoint (https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/discussions/29)
        return {
            "chat_template": (
                "{%- for message in messages -%}{%- if message['content'] is string -%}<|im_start|>{{ message['content'] }}"
                "<|im_end|>{%- else -%}{%- for content in message['content'] -%}{%- if content['type'] == 'image' or "
                "'image' in content or 'image_url' in content -%}<|vision_start|><|image_pad|><|vision_end|>{%- elif "
                "content['type'] == 'text' -%}<|im_start|>{{ content['text'] }}<|im_end|>{%- endif -%}{%- endfor -%}"
                "{%- endif -%}{%- endfor -%}{%- if add_generation_prompt -%}<|im_start|>{%- endif -%}"
            )
        }

    @classmethod
    def _setup_image_processor(cls):
        # Small images keep the number of image tokens below the test max lengths.
        return BagelImageProcessor(size={"shortest_edge": 28, "longest_edge": 56})

    def test_chat_template(self):
        processor = self.get_processor()
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]},
        ]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        self.assertEqual(
            text, "<|vision_start|><|image_pad|><|vision_end|><|im_start|>What is this?<|im_end|><|im_start|>"
        )

    def test_mm_token_type_ids(self):
        # Only the image tokens are marked; the model finds `<|vision_start|>` and `<|vision_end|>` next to them
        processor = self.get_processor()
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        image = self.prepare_images_inputs()
        inputs = processor(text=text, images=image, return_tensors="pt")
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.assertListEqual(inputs.mm_token_type_ids.tolist(), (inputs.input_ids == image_token_id).int().tolist())
