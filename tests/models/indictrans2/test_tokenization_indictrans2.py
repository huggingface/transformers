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

import json
import os
import pickle
import tempfile
import unittest
from shutil import copyfile

from transformers import DataCollatorForSeq2Seq, IndicTrans2Tokenizer
from transformers.testing_utils import get_tests_dir, require_sentencepiece, slow
from transformers.utils import is_sentencepiece_available

from ...test_tokenization_common import TokenizerTesterMixin


if is_sentencepiece_available():
    import sentencepiece as spm

    from transformers.models.indictrans2.tokenization_indictrans2 import VOCAB_FILES_NAMES


SAMPLE_SP = get_tests_dir("fixtures/test_sentencepiece_bpe.model")
TARGET_SP = get_tests_dir("fixtures/spiece.model")
SPECIAL_TOKENS = ["<s>", "<pad>", "</s>", "<unk>"]
LANGUAGE_TAGS = ["eng_Latn", "hin_Deva", "tam_Taml"]
# The target dictionary is a prefix of the source one, so pieces past it are unknown on the target side only.
TARGET_PIECES = 600

# TODO: drop this variable and load `ai4bharat/indictrans2-*` with `revision="refs/pr/N"` once Hub PRs add the converted
# tokenizer files; until then point it at the `convert_indictrans2_to_hf.py` outputs (`<dir>/ai4bharat/<name>`).
CHECKPOINT_DIR = os.environ.get("INDICTRANS2_CHECKPOINT_DIR", "")


@require_sentencepiece
class IndicTrans2TokenizationTest(TokenizerTesterMixin, unittest.TestCase):
    tokenizer_class = IndicTrans2Tokenizer
    test_rust_tokenizer = False
    test_sentencepiece = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        # Mimic the fairseq dictionaries: four special tokens, then the pieces, then the language tags (source only).
        sp = spm.SentencePieceProcessor(model_file=SAMPLE_SP)
        pieces = [sp.id_to_piece(i) for i in range(3, sp.get_piece_size())]
        source = {token: i for i, token in enumerate(SPECIAL_TOKENS + pieces + LANGUAGE_TAGS)}
        target = {token: i for i, token in enumerate(SPECIAL_TOKENS + pieces[:TARGET_PIECES])}
        for name, content in (("source_dict_file", source), ("target_dict_file", target)):
            with open(os.path.join(cls.tmpdirname, VOCAB_FILES_NAMES[name]), "w", encoding="utf-8") as f:
                json.dump(content, f, ensure_ascii=False)
        for name in ("vocab_file", "target_spm_file"):
            copyfile(SAMPLE_SP, os.path.join(cls.tmpdirname, VOCAB_FILES_NAMES[name]))

        tokenizer = IndicTrans2Tokenizer.from_pretrained(cls.tmpdirname, src_lang="eng_Latn", tgt_lang="hin_Deva")
        tokenizer.save_pretrained(cls.tmpdirname)
        cls.source_vocab = source

    def get_input_output_texts(self, tokenizer):
        return "This is a test", "This is a test"

    def test_full_tokenizer(self):
        tokenizer = self.get_tokenizer()
        tokens = tokenizer.tokenize("This is a test")
        self.assertListEqual(tokens, ["▁This", "▁is", "▁a", "▁t", "est"])
        ids = [self.source_vocab[token] for token in tokens]
        self.assertListEqual(tokenizer.convert_tokens_to_ids(tokens), ids)
        self.assertListEqual(tokenizer.convert_tokens_to_ids(["▁notapiece"]), [tokenizer.unk_token_id])

    def test_vocab_size(self):
        self.assertEqual(self.get_tokenizer().vocab_size, len(self.source_vocab))

    def test_language_tags_and_eos(self):
        tokenizer = self.get_tokenizer()
        tags = [self.source_vocab["eng_Latn"], self.source_vocab["hin_Deva"]]
        ids = [self.source_vocab[token] for token in tokenizer.tokenize("This is a test")]
        self.assertListEqual(tokenizer("This is a test").input_ids, tags + ids + [tokenizer.eos_token_id])

        tokenizer.tgt_lang = "tam_Taml"
        self.assertEqual(tokenizer("This is a test").input_ids[1], self.source_vocab["tam_Taml"])
        with self.assertRaises(ValueError):
            tokenizer.src_lang = "xyz_Abcd"
        with self.assertRaises(ValueError):
            tokenizer.tgt_lang = "xyz_Abcd"
        # A rejected language leaves the tokenizer unchanged.
        self.assertEqual((tokenizer.src_lang, tokenizer.tgt_lang), ("eng_Latn", "tam_Taml"))
        self.assertEqual(tokenizer("This is a test").input_ids[1], self.source_vocab["tam_Taml"])
        # The tags are ordinary source tokens, but truncation must still reserve room for them.
        self.assertEqual(tokenizer.num_special_tokens_to_add(), 3)

    def test_language_tags_are_not_special(self):
        # Tag ids collide with ordinary target ids (see `test_separate_source_and_target_models`).
        tokenizer = self.get_tokenizer()
        self.assertNotIn("eng_Latn", tokenizer.all_special_tokens)
        self.assertEqual(tokenizer.num_special_tokens_to_add(), 3)

    def test_target_side(self):
        tokenizer = self.get_tokenizer()
        text = "I was born in 92000, and this is falsé."
        # The sample model emits pieces such as "9" that it has no id for; the dictionaries map them to `<unk>` too.
        source_ids = [self.source_vocab.get(token, tokenizer.unk_token_id) for token in tokenizer.tokenize(text)]
        # Pieces outside the target dictionary become `<unk>` in labels only.
        target_ids = [i if i < len(SPECIAL_TOKENS) + TARGET_PIECES else tokenizer.unk_token_id for i in source_ids]
        self.assertIn(tokenizer.unk_token_id, target_ids)

        batch = tokenizer([text, "Hi"], text_target=[text, "Hi"], padding=True)
        self.assertListEqual(batch.labels[0], target_ids + [tokenizer.eos_token_id])
        self.assertEqual(batch.labels[1][-1], tokenizer.pad_token_id)
        self.assertEqual(batch.input_ids[0][2:], source_ids + [tokenizer.eos_token_id])
        self.assertEqual(batch.input_ids[1][-1], tokenizer.pad_token_id)
        # Ids past the target dictionary are unknown on decode even though the source dictionary has them.
        self.assertEqual(tokenizer.decode(batch.input_ids[0][:1]), "<unk>")

    def test_seq2seq_collator_pads_labels_on_the_right(self):
        # `DataCollatorForSeq2Seq` pads labels on `tokenizer.padding_side`; `shift_tokens_right` needs them on the right.
        tokenizer = self.get_tokenizer()
        features = [tokenizer("Hi", text_target=text) for text in ["This is a test", "Hi"]]
        batch = DataCollatorForSeq2Seq(tokenizer, return_tensors="np")(features)
        padding = [-100] * (len(features[0]["labels"]) - len(features[1]["labels"]))
        self.assertListEqual(batch["labels"][1].tolist(), features[1]["labels"] + padding)

    def test_language_setters_validate_before_assigning(self):
        tokenizer = self.get_tokenizer()
        expected = tokenizer("This is a test").input_ids
        for name in ("src_lang", "tgt_lang"):
            with self.assertRaises(ValueError):
                setattr(tokenizer, name, "xyz_Abcd")
        self.assertEqual((tokenizer.src_lang, tokenizer.tgt_lang), ("eng_Latn", "hin_Deva"))
        self.assertListEqual(tokenizer("This is a test").input_ids, expected)

    def test_separate_source_and_target_models(self):
        # Distinct SentencePiece models and a target dictionary larger than the source one, as in en-indic.
        source_sp = spm.SentencePieceProcessor(model_file=SAMPLE_SP)
        target_sp = spm.SentencePieceProcessor(model_file=TARGET_SP)
        source_pieces = [source_sp.id_to_piece(i) for i in range(3, source_sp.get_piece_size())]
        target_pieces = [target_sp.id_to_piece(i) for i in range(target_sp.get_piece_size())]
        target_pieces = [piece for piece in target_pieces if piece not in SPECIAL_TOKENS]
        source = {token: i for i, token in enumerate(SPECIAL_TOKENS + source_pieces + LANGUAGE_TAGS)}
        target = {token: i for i, token in enumerate(SPECIAL_TOKENS + target_pieces)}
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, content in (("source_dict_file", source), ("target_dict_file", target)):
                with open(os.path.join(tmpdir, VOCAB_FILES_NAMES[name]), "w", encoding="utf-8") as f:
                    json.dump(content, f, ensure_ascii=False)
            copyfile(SAMPLE_SP, os.path.join(tmpdir, VOCAB_FILES_NAMES["vocab_file"]))
            copyfile(TARGET_SP, os.path.join(tmpdir, VOCAB_FILES_NAMES["target_spm_file"]))
            tokenizer = IndicTrans2Tokenizer.from_pretrained(tmpdir, src_lang="eng_Latn", tgt_lang="hin_Deva")

        text = "hello world"
        target_tokens = target_sp.encode(text, out_type=str)
        self.assertNotEqual(target_tokens, tokenizer.tokenize(text))
        labels = tokenizer(text_target=text).input_ids
        self.assertListEqual(labels, [target[token] for token in target_tokens] + [tokenizer.eos_token_id])
        self.assertListEqual(tokenizer.convert_ids_to_tokens(labels[:-1]), target_tokens)
        self.assertEqual(tokenizer.decode(labels, skip_special_tokens=True), text)
        # Saving must keep the target model and dictionary apart from the source ones.
        with tempfile.TemporaryDirectory() as tmpdir:
            tokenizer.save_pretrained(tmpdir)
            reloaded = IndicTrans2Tokenizer.from_pretrained(tmpdir)
        self.assertListEqual(reloaded(text_target=text).input_ids, labels)
        self.assertEqual(reloaded.decode(labels, skip_special_tokens=True), text)
        self.assertListEqual(reloaded(text).input_ids, tokenizer(text).input_ids)
        # Tag ids are ordinary target ids here; decode must not drop them as special tokens.
        tag_id = source["eng_Latn"]
        self.assertEqual(tokenizer.decode([tag_id], skip_special_tokens=True), target_pieces[tag_id - 4].strip("▁"))
        # New ids would start inside the target dictionary, so adding tokens is refused; existing tokens still work.
        with self.assertRaises(ValueError):
            tokenizer.add_tokens(["<newtok>"])
        self.assertEqual(tokenizer.add_tokens(["<unk>"], special_tokens=True), 0)

    def test_decode_uses_target_dictionary(self):
        tokenizer = self.get_tokenizer()
        labels = tokenizer(text_target="This is a test").input_ids
        self.assertEqual(tokenizer.decode(labels), "This is a test</s>")
        self.assertEqual(tokenizer.decode(labels, skip_special_tokens=True), "This is a test")
        # Ids past the target dictionary are unknown on decode even though the source dictionary has them.
        self.assertEqual(tokenizer.decode([self.source_vocab["eng_Latn"]]), "<unk>")
        self.assertEqual(tokenizer.convert_ids_to_tokens(self.source_vocab["eng_Latn"]), "<unk>")
        self.assertEqual(tokenizer("This is a test").input_ids[0], self.source_vocab["eng_Latn"])

    def test_pickle_keeps_language_tags(self):
        tokenizer = self.get_tokenizer(tgt_lang="tam_Taml")
        restored = pickle.loads(pickle.dumps(tokenizer))
        self.assertListEqual(restored("This is a test").input_ids, tokenizer("This is a test").input_ids)

    def test_save_and_load_keeps_files(self):
        tokenizer = self.get_tokenizer()
        with tempfile.TemporaryDirectory() as tmpdir:
            tokenizer.save_pretrained(tmpdir)
            self.assertTrue(set(VOCAB_FILES_NAMES.values()) <= set(os.listdir(tmpdir)))
            reloaded = IndicTrans2Tokenizer.from_pretrained(tmpdir)
            self.assertListEqual(reloaded("This is a test").input_ids, tokenizer("This is a test").input_ids)

    @slow
    def test_conversion_reversible(self):
        # Tokens map to ids through the source dictionary, but ids map back through the target dictionary, because
        # generated ids are target ids. So each direction round-trips against its own dictionary.
        tokenizer = self.get_tokenizer()
        for word, ind in tokenizer.source_encoder.items():
            self.assertEqual(tokenizer.convert_tokens_to_ids(word), ind)
        for word, ind in tokenizer.target_encoder.items():
            self.assertEqual(tokenizer.convert_ids_to_tokens(ind), word)

    @slow
    @unittest.skipUnless(CHECKPOINT_DIR, "set INDICTRANS2_CHECKPOINT_DIR to the converted checkpoints")
    def test_tokenizer_integration(self):
        # Ids from the original remote-code tokenizer on IndicProcessor output (the tags are passed as languages).
        # The original padded sources on the left; this tokenizer pads on the right. The languages are the defaults the
        # conversion script saved.
        tokenizer = IndicTrans2Tokenizer.from_pretrained(
            os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-en-indic-dist-200M")
        )
        batch = tokenizer(
            ["Hello .", "When I was young , I used to go to the park every day ."],
            text_target=["नमस्कार ।", "जब मैं छोटा था , मैं हर दिन पार्क जाता था ।"],
            padding=True,
        )
        self.assertListEqual(
            batch.input_ids,
            [
                [4, 15, 7951, 5, 2] + [1] * 13,
                [4, 15, 414, 24, 33, 796, 7, 24, 210, 9, 197, 9, 6, 2805, 247, 131, 5, 2],
            ],
        )
        self.assertListEqual(batch.attention_mask[0], [1] * 5 + [0] * 13)
        target_ids = [
            [24630, 6, 2] + [1] * 10,
            [745, 137, 7814, 107, 5, 137, 439, 228, 4441, 657, 107, 6, 2],
        ]
        self.assertListEqual(batch.labels, target_ids)
        # The greedy generations of the original model, decoded as the original tokenizer does: its config also sets
        # `clean_up_tokenization_spaces=True`, which drops the space before ",".
        self.assertListEqual(
            tokenizer.batch_decode([[2] + ids for ids in target_ids], skip_special_tokens=True),
            ["नमस्कार ।", "जब मैं छोटा था, मैं हर दिन पार्क जाता था ।"],
        )

        # Indic to English with the languages the conversion script saved (`hin_Deva` to `eng_Latn`); here the source
        # side has the large vocabulary.
        tokenizer = IndicTrans2Tokenizer.from_pretrained(
            os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-indic-en-dist-200M")
        )
        batch = tokenizer(
            ["नमस्ते ।", "जब मैं छोटा था , तब मैं हर दिन पार्क जाया करता था ।"],
            text_target=["Hello .", "When I was young , I used to go to the park every day ."],
            padding=True,
        )
        self.assertListEqual(
            batch.input_ids,
            [
                [8, 4, 41881, 7, 2] + [1] * 12,
                [8, 4, 762, 152, 7838, 121, 6, 1932, 152, 456, 245, 4463, 11556, 423, 121, 7, 2],
            ],
        )
        target_ids = [
            [7926, 4, 2] + [1] * 13,
            [397, 18, 24, 779, 6, 18, 194, 8, 181, 8, 5, 2784, 230, 117, 4, 2],
        ]
        self.assertListEqual(batch.labels, target_ids)
        self.assertListEqual(
            tokenizer.batch_decode(target_ids, skip_special_tokens=True),
            ["Hello.", "When I was young, I used to go to the park every day."],
        )
