# Copyright 2020 The HuggingFace Team. All rights reserved.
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

from transformers.models.bert.tokenization_bert import (
    BertTokenizer,
)
from transformers.testing_utils import require_tokenizers

from ...test_tokenization_common import TokenizerTesterMixin


@require_tokenizers
class BertTokenizationTest(TokenizerTesterMixin, unittest.TestCase):
    from_pretrained_id = ["google-bert/bert-base-uncased"]
    tokenizer_class = BertTokenizer

    integration_expected_tokens = ['this', 'is', 'a', 'test', '[UNK]', 'i', 'was', 'born', 'in', '92', '##00', '##0', ',', 'and', 'this', 'is', 'false', '.', '生', '[UNK]', '的', '真', '[UNK]', '[UNK]', 'hi', 'hello', 'hi', 'hello', 'hello', '<', 's', '>', 'hi', '<', 's', '>', 'there', 'the', 'following', 'string', 'should', 'be', 'properly', 'encoded', ':', 'hello', '.', 'but', 'ir', '##d', 'and', '[UNK]', 'ir', '##d', '[UNK]', 'hey', 'how', 'are', 'you', 'doing']  # fmt: skip
    integration_expected_token_ids = [2023, 2003, 1037, 3231, 100, 1045, 2001, 2141, 1999, 6227, 8889, 2692, 1010, 1998, 2023, 2003, 6270, 1012, 1910, 100, 1916, 1921, 100, 100, 7632, 7592, 7632, 7592, 7592, 1026, 1055, 1028, 7632, 1026, 1055, 1028, 2045, 1996, 2206, 5164, 2323, 2022, 7919, 12359, 1024, 7592, 1012, 2021, 20868, 2094, 1998, 100, 20868, 2094, 100, 4931, 2129, 2024, 2017, 2725]  # fmt: skip
    expected_tokens_from_ids = ['this', 'is', 'a', 'test', '[UNK]', 'i', 'was', 'born', 'in', '92', '##00', '##0', ',', 'and', 'this', 'is', 'false', '.', '生', '[UNK]', '的', '真', '[UNK]', '[UNK]', 'hi', 'hello', 'hi', 'hello', 'hello', '<', 's', '>', 'hi', '<', 's', '>', 'there', 'the', 'following', 'string', 'should', 'be', 'properly', 'encoded', ':', 'hello', '.', 'but', 'ir', '##d', 'and', '[UNK]', 'ir', '##d', '[UNK]', 'hey', 'how', 'are', 'you', 'doing']  # fmt: skip
    integration_expected_decoded_text = "this is a test [UNK] i was born in 92000, and this is false. 生 [UNK] 的 真 [UNK] [UNK] hi hello hi hello hello < s > hi < s > there the following string should be properly encoded : hello. but ird and [UNK] ird [UNK] hey how are you doing"

    def test_decode_batch_uses_tokenizer_cleanup_setting(self):
        tokenizer = self.get_tokenizer(clean_up_tokenization_spaces=True)
        token_ids = tokenizer.encode("hello , world !", add_special_tokens=False)
        tokenizer.backend_tokenizer.decoder.cleanup = False

        self.assertEqual(tokenizer.decode(token_ids), "hello, world!")
        self.assertEqual(tokenizer.decode([token_ids]), ["hello, world!"])
        self.assertEqual(
            tokenizer.decode([token_ids], clean_up_tokenization_spaces=False),
            ["hello , world !"],
        )


@require_tokenizers
class BertTokenizerVocabWhitespaceTest(unittest.TestCase):
    def test_vocab_txt_preserves_whitespace_tokens(self):
        import json
        import os
        import tempfile

        from transformers import AutoTokenizer

        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "हो", "गया", "छ", "हो\u00a0", "छ\u202f"]
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "vocab.txt"), "w", encoding="utf-8") as fout:
                fout.write("\n".join(vocab) + "\n")
            with open(os.path.join(tmpdir, "tokenizer_config.json"), "w", encoding="utf-8") as fout:
                json.dump(
                    {"tokenizer_class": "BertTokenizer", "do_lower_case": False, "strip_accents": False},
                    fout,
                )

            tokenizer = AutoTokenizer.from_pretrained(tmpdir)
            ids = tokenizer(["गया", "हो", "छ"], is_split_into_words=True, add_special_tokens=False)["input_ids"]
            self.assertEqual(len(tokenizer), len(vocab))
            self.assertEqual(ids, [6, 5, 7])
