# Copyright 2026 the HuggingFace Team. All rights reserved.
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

from transformers import is_torch_available
from transformers.testing_utils import require_torch


if is_torch_available():
    from transformers.models.cohere_asr.processing_cohere_asr import CohereAsrProcessor


@require_torch
class CohereAsrProcessorTest(unittest.TestCase):
    def test_reassemble_chunk_texts_empty_chunks(self):
        # https://github.com/huggingface/transformers/issues/47273: all chunks of a sample decoding to empty used to
        # raise an IndexError, and a single decoded `str` was split into characters
        reassemble = CohereAsrProcessor._reassemble_chunk_texts
        self.assertEqual(reassemble(["", ""], [(0, 0), (0, 1)]), [""])
        self.assertEqual(reassemble(["", "b", "", "c"], [(0, 0), (0, 1), (1, 0), (1, 1)]), ["b", "c"])
        self.assertEqual(reassemble("hello world", [(0, None)]), ["hello world"])
