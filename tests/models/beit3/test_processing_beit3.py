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
"""Testing suite for the BEiT-3 processor."""

import unittest

from transformers import XLMRobertaTokenizer
from transformers.testing_utils import require_tokenizers, require_vision
from transformers.utils import is_vision_available

from ...test_processing_common import ProcessorTesterMixin


if is_vision_available():
    from transformers import Beit3Processor, ViTImageProcessor


@require_vision
@require_tokenizers
class Beit3ProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Beit3Processor

    @classmethod
    def _setup_image_processor(cls):
        # `Resize((size, size), bicubic)` + `Normalize(0.5, 0.5)` as in the original evaluation transform
        return ViTImageProcessor(
            size={"height": 30, "width": 30}, resample=3, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
        )

    @classmethod
    def _setup_tokenizer(cls):
        specials = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)]
        pieces = ["▁", "▁a", "▁photo", "▁of", "▁cat", "▁dog", "▁the", "s", "e", "a", "t", "o", "c", "d", "g", "p", "h"]
        vocab = specials + [(piece, -float(i + 1)) for i, piece in enumerate(pieces)] + [("<mask>", 0.0)]
        return XLMRobertaTokenizer(vocab=vocab)
