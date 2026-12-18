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


@require_sentencepiece
@require_tokenizers
class AlbertSentencePieceModelTypeTest(unittest.TestCase):
    @staticmethod
    def _train_albert_spm_dir(tmpdir: str, model_type: str) -> list[str]:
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
        corpus = [
            " ".join("".join(rng.choice(syllables) for _ in range(rng.randint(1, 4))) for _ in range(10))
            for _ in range(500)
        ]
        corpus_path = os.path.join(tmpdir, "corpus.txt")
        with open(corpus_path, "w", encoding="utf-8") as fout:
            fout.write("\n".join(corpus))

        spm.SentencePieceTrainer.train(
            input=corpus_path,
            model_prefix=os.path.join(tmpdir, "spiece"),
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
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as fout:
            json.dump({"model_type": "albert"}, fout)
        with open(os.path.join(tmpdir, "tokenizer_config.json"), "w", encoding="utf-8") as fout:
            json.dump(
                {"tokenizer_class": "AlbertTokenizer", "do_lower_case": False, "keep_accents": True},
                fout,
            )
        return corpus

    def test_sentencepiece_bpe_model_and_roundtrip(self):
        import sentencepiece as spm

        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as savedir:
            corpus = self._train_albert_spm_dir(tmpdir, "bpe")
            processor = spm.SentencePieceProcessor(model_file=os.path.join(tmpdir, "spiece.model"))

            tokenizer = AutoTokenizer.from_pretrained(tmpdir)
            self.assertIsInstance(tokenizer, AlbertTokenizer)
            self.assertEqual(json.loads(tokenizer.backend_tokenizer.to_str())["model"]["type"], "BPE")
            for line in corpus[:100]:
                self.assertEqual(tokenizer.tokenize(line), processor.encode(line, out_type=str))

            tokenizer.save_pretrained(savedir)
            reloaded = AlbertTokenizer.from_pretrained(savedir)
            self.assertEqual(json.loads(reloaded.backend_tokenizer.to_str())["model"]["type"], "BPE")
            for line in corpus[:100]:
                self.assertEqual(reloaded.tokenize(line), processor.encode(line, out_type=str))

    def test_sentencepiece_unigram_model_and_roundtrip(self):
        import sentencepiece as spm

        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as savedir:
            corpus = self._train_albert_spm_dir(tmpdir, "unigram")
            processor = spm.SentencePieceProcessor(model_file=os.path.join(tmpdir, "spiece.model"))

            tokenizer = AutoTokenizer.from_pretrained(tmpdir)
            self.assertIsInstance(tokenizer, AlbertTokenizer)
            self.assertEqual(json.loads(tokenizer.backend_tokenizer.to_str())["model"]["type"], "Unigram")
            for line in corpus[:100]:
                self.assertEqual(tokenizer.tokenize(line), processor.encode(line, out_type=str))

            tokenizer.save_pretrained(savedir)
            reloaded = AlbertTokenizer.from_pretrained(savedir)
            self.assertEqual(json.loads(reloaded.backend_tokenizer.to_str())["model"]["type"], "Unigram")
            for line in corpus[:100]:
                self.assertEqual(reloaded.tokenize(line), processor.encode(line, out_type=str))

    def test_direct_init_vocab_types(self):
        default_tok = AlbertTokenizer()
        self.assertEqual(json.loads(default_tok.backend_tokenizer.to_str())["model"]["type"], "Unigram")

        unigram_vocab = [
            ("<pad>", 0.0),
            ("<unk>", 0.0),
            ("[CLS]", 0.0),
            ("[SEP]", 0.0),
            ("[MASK]", 0.0),
            ("▁hi", -1.0),
        ]
        unigram_tok = AlbertTokenizer(vocab=unigram_vocab, merges=[])
        self.assertEqual(json.loads(unigram_tok.backend_tokenizer.to_str())["model"]["type"], "Unigram")

        bpe_vocab = {
            "<pad>": 0,
            "<unk>": 1,
            "[CLS]": 2,
            "[SEP]": 3,
            "[MASK]": 4,
            "▁": 5,
            "h": 6,
            "i": 7,
            "▁h": 8,
            "▁hi": 9,
        }
        bpe_tok = AlbertTokenizer(vocab=bpe_vocab, merges=[("▁", "h"), ("▁h", "i")])
        self.assertEqual(json.loads(bpe_tok.backend_tokenizer.to_str())["model"]["type"], "BPE")
        self.assertEqual(bpe_tok.tokenize("hi"), ["▁hi"])
