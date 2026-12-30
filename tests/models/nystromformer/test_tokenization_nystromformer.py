# Copyright 2026 HuggingFace Inc. team.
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

import os
import shutil
import tempfile
import unittest

from transformers import AlbertTokenizer, AutoTokenizer, NystromformerConfig
from transformers.testing_utils import get_tests_dir, require_sentencepiece, require_tokenizers


SAMPLE_VOCAB = get_tests_dir("fixtures/spiece.model")


@require_sentencepiece
@require_tokenizers
class NystromformerTokenizationTest(unittest.TestCase):
    def test_pair_returns_token_type_ids(self):
        with tempfile.TemporaryDirectory() as tmpdirname:
            shutil.copy(SAMPLE_VOCAB, os.path.join(tmpdirname, "spiece.model"))
            AlbertTokenizer.from_pretrained(tmpdirname).save_pretrained(tmpdirname)
            NystromformerConfig().save_pretrained(tmpdirname)
            tokenizer = AutoTokenizer.from_pretrained(tmpdirname)
        self.assertIsInstance(tokenizer, AlbertTokenizer)
        self.assertEqual(tokenizer("Test this method.", "With these inputs.")["token_type_ids"], [0] * 6 + [1] * 6)
