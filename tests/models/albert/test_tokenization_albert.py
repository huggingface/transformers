# Copyright 2019 Hugging Face inc.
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

import json
import os
import random
import shutil
import tempfile
import unittest

from transformers import AlbertTokenizer, AutoTokenizer
from transformers.testing_utils import get_tests_dir, require_sentencepiece, require_tokenizers
from transformers.tokenization_utils_sentencepiece import SentencePieceExtractor

from ...test_tokenization_common import TokenizerTesterMixin


SAMPLE_VOCAB = get_tests_dir("fixtures/spiece.model")


@require_sentencepiece
@require_tokenizers
class AlbertTokenizationTest(TokenizerTesterMixin, unittest.TestCase):
    from_pretrained_id = "albert/albert-base-v1"
    tokenizer_class = AlbertTokenizer

    # Integration test data - expected outputs for the default input string
    integration_expected_tokens = ['▁this', '▁is', '▁a', '▁test', '▁', '😊', '▁i', '▁was', '▁born', '▁in', '▁9', '2000', ',', '▁and', '▁this', '▁is', '▁false', '.', '▁', '生活的真谛是', '▁hi', '▁hello', '▁hi', '▁hello', '▁hello', '▁', '<', 's', '>', '▁hi', '<', 's', '>', 'there', '▁the', '▁following', '▁string', '▁should', '▁be', '▁properly', '▁encoded', ':', '▁hello', '.', '▁but', '▁i', 'rd', '▁and', '▁', 'ป', '▁i', 'rd', '▁', 'ด', '▁hey', '▁how', '▁are', '▁you', '▁doing']  # fmt: skip
    integration_expected_token_ids = [48, 25, 21, 1289, 13, 1, 31, 23, 386, 19, 561, 3050, 15, 17, 48, 25, 4997, 9, 13, 1, 4148, 10975, 4148, 10975, 10975, 13, 1, 18, 1, 4148, 1, 18, 1, 1887, 14, 249, 3724, 378, 44, 7428, 13665, 45, 10975, 9, 47, 31, 897, 17, 13, 1, 31, 897, 13, 1, 8409, 184, 50, 42, 845]  # fmt: skip
    integration_expected_decoded_text = "this is a test <unk> i was born in 92000, and this is false. <unk> hi hello hi hello hello <unk>s<unk> hi<unk>s<unk>there the following string should be properly encoded: hello. but ird and <unk> ird <unk> hey how are you doing"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        from_pretrained_id = "albert/albert-base-v1"

        tokenizer = AlbertTokenizer.from_pretrained(from_pretrained_id)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.save_pretrained(cls.tmpdirname)

        # Build backend for slow tokenizer from the fast tokenizer's SentencePiece model
        vocab_file = getattr(tokenizer, "vocab_file", None)

        extractor = SentencePieceExtractor(vocab_file)
        vocab_ids, vocab_scores, merges = extractor.extract()
        tokenizer_from_vocab = AlbertTokenizer(vocab=vocab_scores, merges=merges)
        tokenizer_from_vocab.pad_token = tokenizer_from_vocab.eos_token

        cls.tokenizers = [tokenizer, tokenizer_from_vocab]

    def test_pair_returns_token_type_ids(self):
        # ALBERT has trained segment embeddings, so a pair has to come back with its segment ids by default
        tokenizer = self.get_tokenizer()
        encoding = tokenizer("On May 13, he joined the cast.", "He joined the cast on May 13th.")
        first_sep = encoding["input_ids"].index(tokenizer.sep_token_id)
        num_second_segment = len(encoding["input_ids"]) - first_sep - 1
        self.assertEqual(encoding["token_type_ids"], [0] * (first_sep + 1) + [1] * num_second_segment)

    def test_number_comma_split_without_tokenizer_json(self):
        # Checkpoints that only have a spiece.model are converted on the fly, and the conversion has to keep
        # the original tokenizer's rule of splitting the comma off a number, even when "2010," is a piece
        with tempfile.TemporaryDirectory() as tmpdirname:
            shutil.copy(SAMPLE_VOCAB, os.path.join(tmpdirname, "spiece.model"))
            tokenizer = AlbertTokenizer.from_pretrained(tmpdirname)
        self.assertEqual(tokenizer.tokenize("In 2010, he left."), ["▁in", "▁2010", ",", "▁he", "▁left", "."])


@require_sentencepiece
@require_tokenizers
class AlbertSentencePieceModelTypeTest(unittest.TestCase):
    @staticmethod
    def _train_spm_checkpoint(path: str, model_type: str):
        import sentencepiece as spm

        rng = random.Random(0)
        syllables = [
            "kib",
            "butz",
            "grund",
            "arna",
            "ska",
            "ll",
            "vik",
            "tig",
            "aste",
            "le",
            "den",
            "ett",
            "av",
            "de",
            "hus",
            "ning",
            "het",
            "lig",
        ]
        lines = [
            " ".join("".join(rng.choice(syllables) for _ in range(rng.randint(1, 4))) for _ in range(10))
            for _ in range(500)
        ]
        corpus_path = os.path.join(path, "corpus.txt")
        with open(corpus_path, "w", encoding="utf-8") as fout:
            fout.write("\n".join(lines))

        spm.SentencePieceTrainer.train(
            input=corpus_path,
            model_prefix=os.path.join(path, "spiece"),
            vocab_size=200,
            model_type=model_type,
            minloglevel=2,
            character_coverage=1.0,
            pad_id=0,
            unk_id=1,
            bos_id=-1,
            eos_id=-1,
            control_symbols=["[CLS]", "[SEP]", "[MASK]"],
        )
        with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as fout:
            json.dump({"model_type": "albert"}, fout)
        with open(os.path.join(path, "tokenizer_config.json"), "w", encoding="utf-8") as fout:
            json.dump({"tokenizer_class": "AlbertTokenizer", "do_lower_case": False, "keep_accents": True}, fout)
        return lines

    def test_albert_loads_bpe_sentencepiece_model_and_roundtrips(self):
        import sentencepiece as spm

        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as save_dir:
            lines = self._train_spm_checkpoint(src_dir, model_type="bpe")
            processor = spm.SentencePieceProcessor(model_file=os.path.join(src_dir, "spiece.model"))

            tokenizer = AutoTokenizer.from_pretrained(src_dir)
            self.assertIsInstance(tokenizer, AlbertTokenizer)
            model_type = json.loads(tokenizer.backend_tokenizer.to_str())["model"]["type"]
            self.assertEqual(model_type, "BPE")

            for line in lines[:100]:
                self.assertEqual(tokenizer.tokenize(line), processor.encode(line, out_type=str))

            tokenizer.save_pretrained(save_dir)
            reloaded = AlbertTokenizer.from_pretrained(save_dir)
            reloaded_model_type = json.loads(reloaded.backend_tokenizer.to_str())["model"]["type"]
            self.assertEqual(reloaded_model_type, "BPE")
            for line in lines[:50]:
                self.assertEqual(reloaded.tokenize(line), processor.encode(line, out_type=str))

    def test_albert_loads_unigram_sentencepiece_model_and_roundtrips(self):
        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as save_dir:
            lines = self._train_spm_checkpoint(src_dir, model_type="unigram")

            tokenizer = AutoTokenizer.from_pretrained(src_dir)
            self.assertIsInstance(tokenizer, AlbertTokenizer)
            model_type = json.loads(tokenizer.backend_tokenizer.to_str())["model"]["type"]
            self.assertEqual(model_type, "Unigram")

            sample_tokens = [tokenizer.tokenize(line) for line in lines[:20]]
            tokenizer.save_pretrained(save_dir)
            reloaded = AlbertTokenizer.from_pretrained(save_dir)
            reloaded_model_type = json.loads(reloaded.backend_tokenizer.to_str())["model"]["type"]
            self.assertEqual(reloaded_model_type, "Unigram")
            self.assertEqual([reloaded.tokenize(line) for line in lines[:20]], sample_tokens)
