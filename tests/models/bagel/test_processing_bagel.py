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
