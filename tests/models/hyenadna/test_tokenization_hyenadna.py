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

from transformers import HyenaDNATokenizer
from transformers.testing_utils import require_torch

from ...test_tokenization_common import TokenizerTesterMixin


class HyenaDNATokenizationTest(TokenizerTesterMixin, unittest.TestCase):
    from_pretrained_id = "LongSafari/hyenadna-tiny-1k-seqlen-hf"
    tokenizer_class = HyenaDNATokenizer
    test_tokenizer_from_extractor = False
    test_seq2seq = False

    # Expected values computed with the original HyenaDNA tokenizer on the Hub, with transformers 4.46.1:
    # nucleotides, `N`, lowercase and whitespace (both `[UNK]`), and a special token
    integration_test_input_string = "ACGTN acgtn\nGATTACA[MASK]NNTT"
    integration_expected_tokens = ['A', 'C', 'G', 'T', 'N', ' ', 'a', 'c', 'g', 't', 'n', '\n', 'G', 'A', 'T', 'T', 'A', 'C', 'A', '[MASK]', 'N', 'N', 'T', 'T']  # fmt: skip
    integration_expected_token_ids = [7, 8, 9, 10, 11, 6, 6, 6, 6, 6, 6, 6, 9, 7, 10, 10, 7, 8, 7, 3, 11, 11, 10, 10]  # fmt: skip
    integration_expected_decoded_text = "ACGTN[UNK][UNK][UNK][UNK][UNK][UNK][UNK]GATTACA[MASK]NNTT"

    def test_special_tokens_appended(self):
        tokenizer = self.get_tokenizer()
        # Only `[SEP]` is added, at the end of each sequence
        self.assertEqual(tokenizer("GATTACA")["input_ids"], [9, 7, 10, 10, 7, 8, 7, 1])
        self.assertEqual(tokenizer("GA", "TC")["input_ids"], [9, 7, 1, 10, 8, 1])

    @require_torch
    def test_left_padding(self):
        tokenizer = self.get_tokenizer()
        self.assertEqual(tokenizer.padding_side, "left")
        batch = tokenizer(["ACGT", "AC"], padding=True, return_tensors="pt")
        self.assertEqual(batch["input_ids"].tolist(), [[7, 8, 9, 10, 1], [4, 4, 7, 8, 1]])
        self.assertEqual(list(batch.keys()), ["input_ids"])

    @unittest.skip(reason="Whitespace is not in the nucleotide vocabulary, so text with spaces does not round-trip")
    def test_internal_consistency(self):
        pass

    @unittest.skip(reason="Words are joined with spaces, which are not in the nucleotide vocabulary")
    def test_pretokenized_inputs(self):
        pass

    @unittest.skip(reason="The checkpoint's `model_max_length` (1026) is not a multiple of 8")
    def test_padding_to_multiple_of(self):
        pass
