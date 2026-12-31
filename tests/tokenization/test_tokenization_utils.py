# Copyright 2018 HuggingFace Inc..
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
"""
ruff: isort: skip_file
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from parameterized import parameterized

from transformers import (
    AutoTokenizer,
    BatchEncoding,
    BertTokenizer,
    ByT5Tokenizer,
    LlamaTokenizer,
    PreTrainedTokenizerFast,
    ProphetNetTokenizer,
    PythonBackend,
    TensorType,
    TokenizersBackend,
    TokenSpan,
    is_tokenizers_available,
)
from transformers.models.gpt2.tokenization_gpt2 import GPT2Tokenizer
from transformers.testing_utils import (
    CaptureStderr,
    require_jinja,
    require_sentencepiece,
    require_tokenizers,
    require_torch,
    slow,
)


if is_tokenizers_available():
    import tokenizers
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordPiece


class TokenizerUtilsTest(unittest.TestCase):
    def check_tokenizer_from_pretrained(self, tokenizer_class):
        # max_model_input_sizes is a legacy attribute that may not exist on all tokenizers
        if not hasattr(tokenizer_class, "max_model_input_sizes"):
            return

        s3_models = list(tokenizer_class.max_model_input_sizes.keys())
        for model_name in s3_models[:1]:
            tokenizer = tokenizer_class.from_pretrained(model_name)
            self.assertIsNotNone(tokenizer)
            self.assertIsInstance(tokenizer, tokenizer_class)
            self.assertIsInstance(tokenizer, PythonBackend)

            for special_tok in tokenizer.all_special_tokens:
                self.assertIsInstance(special_tok, str)
                special_tok_id = tokenizer.convert_tokens_to_ids(special_tok)
                self.assertIsInstance(special_tok_id, int)

    @slow
    def test_pretrained_tokenizers(self):
        self.check_tokenizer_from_pretrained(GPT2Tokenizer)

    def test_tensor_type_from_str(self):
        self.assertEqual(TensorType("pt"), TensorType.PYTORCH)
        self.assertEqual(TensorType("np"), TensorType.NUMPY)

    @require_tokenizers
    def test_batch_encoding_word_to_tokens(self):
        tokenizer_r = BertTokenizer.from_pretrained("google-bert/bert-base-cased")
        encoded = tokenizer_r(["Test", "\xad", "test"], is_split_into_words=True)

        self.assertEqual(encoded.word_to_tokens(0), TokenSpan(start=1, end=2))
        self.assertEqual(encoded.word_to_tokens(1), None)
        self.assertEqual(encoded.word_to_tokens(2), TokenSpan(start=2, end=3))

    def test_batch_pretokenized_documents_of_two_words_are_not_pairs(self):
        tokenizer = ProphetNetTokenizer.from_pretrained("microsoft/prophetnet-large-uncased")

        encoded = tokenizer([["want", "hello"], ["want", "hello", "x"]], is_split_into_words=True)
        self.assertEqual(encoded["input_ids"][0], tokenizer(["want", "hello"], is_split_into_words=True)["input_ids"])
        self.assertEqual(
            encoded["input_ids"][1], tokenizer(["want", "hello", "x"], is_split_into_words=True)["input_ids"]
        )
        sep_token_id = tokenizer.convert_tokens_to_ids(tokenizer.sep_token)
        self.assertEqual(encoded["input_ids"][0].count(sep_token_id), 1)

    def test_batch_pretokenized_tuples_are_still_pairs(self):
        tokenizer = ProphetNetTokenizer.from_pretrained("microsoft/prophetnet-large-uncased")

        # Mirrors the batch shape fed by TokenizerUtilsCommonTest.test_pretokenized_inputs: tuples of word
        # lists are sequence pairs under is_split_into_words, while lists stay single pretokenized documents
        encoded = tokenizer([(("want", "hello"), ("x",)), ["want", "hello"]], is_split_into_words=True)
        self.assertEqual(encoded["input_ids"][0], tokenizer("want hello", "x")["input_ids"])
        self.assertEqual(encoded["input_ids"][1], tokenizer(["want", "hello"], is_split_into_words=True)["input_ids"])

    def test_batch_pair_detection_without_split_into_words(self):
        tokenizer = ProphetNetTokenizer.from_pretrained("microsoft/prophetnet-large-uncased")

        encoded = tokenizer([["hello", "world"], ["want", "x"]])
        self.assertEqual(encoded["input_ids"][0], tokenizer("hello", "world")["input_ids"])
        self.assertEqual(encoded["input_ids"][1], tokenizer("want", "x")["input_ids"])

    def test_batch_overflowing_tokens_when_only_some_sequences_overflow(self):
        tokenizer = ProphetNetTokenizer.from_pretrained("microsoft/prophetnet-large-uncased")
        kwargs = {"max_length": 4, "truncation": True, "stride": 1, "return_overflowing_tokens": True}
        encoded = tokenizer(["want hello want hello want hello", "want"], **kwargs)

        overflowing = tokenizer("want hello want hello want hello", **kwargs)
        self.assertEqual(encoded["input_ids"][0], overflowing["input_ids"])
        self.assertEqual(encoded["overflowing_tokens"][0], overflowing["overflowing_tokens"])
        self.assertEqual(encoded["num_truncated_tokens"][0], overflowing["num_truncated_tokens"])

        fitting = tokenizer("want", **kwargs)
        self.assertEqual(encoded["input_ids"][1], fitting["input_ids"])
        self.assertEqual(encoded["overflowing_tokens"][1], fitting["overflowing_tokens"])
        self.assertEqual(encoded["num_truncated_tokens"][1], fitting["num_truncated_tokens"])

    def test_batch_encoding_with_labels(self):
        batch = BatchEncoding({"inputs": [[1, 2, 3], [4, 5, 6]], "labels": [0, 1]})
        tensor_batch = batch.convert_to_tensors(tensor_type="np")
        self.assertEqual(tensor_batch["inputs"].shape, (2, 3))
        self.assertEqual(tensor_batch["labels"].shape, (2,))
        # test converting the converted
        with CaptureStderr() as cs:
            tensor_batch = batch.convert_to_tensors(tensor_type="np")
        self.assertFalse(len(cs.err), msg=f"should have no warning, but got {cs.err}")

        batch = BatchEncoding({"inputs": [1, 2, 3], "labels": 0})
        tensor_batch = batch.convert_to_tensors(tensor_type="np", prepend_batch_axis=True)
        self.assertEqual(tensor_batch["inputs"].shape, (1, 3))
        self.assertEqual(tensor_batch["labels"].shape, (1,))

    @require_torch
    def test_batch_encoding_with_labels_pt(self):
        batch = BatchEncoding({"inputs": [[1, 2, 3], [4, 5, 6]], "labels": [0, 1]})
        tensor_batch = batch.convert_to_tensors(tensor_type="pt")
        self.assertEqual(tensor_batch["inputs"].shape, (2, 3))
        self.assertEqual(tensor_batch["labels"].shape, (2,))
        # test converting the converted
        with CaptureStderr() as cs:
            tensor_batch = batch.convert_to_tensors(tensor_type="pt")
        self.assertFalse(len(cs.err), msg=f"should have no warning, but got {cs.err}")

        batch = BatchEncoding({"inputs": [1, 2, 3], "labels": 0})
        tensor_batch = batch.convert_to_tensors(tensor_type="pt", prepend_batch_axis=True)
        self.assertEqual(tensor_batch["inputs"].shape, (1, 3))
        self.assertEqual(tensor_batch["labels"].shape, (1,))

    @require_torch
    def test_batch_encoding_empty_values_default_to_int64(self):
        import torch

        for value in ([], [[]], [[], []], [[[]], [[]]]):
            batch = BatchEncoding({"input_ids": value})
            self.assertEqual(batch.convert_to_tensors(tensor_type="np")["input_ids"].dtype, np.int64)
            batch = BatchEncoding({"input_ids": value})
            self.assertEqual(batch.convert_to_tensors(tensor_type="pt")["input_ids"].dtype, torch.int64)

        batch = BatchEncoding({"input_ids": [[], [0.5]]})
        self.assertEqual(batch.convert_to_tensors(tensor_type="np")["input_ids"].dtype, object)
        batch = BatchEncoding({"values": [[0.5, 1.5]]})
        self.assertEqual(batch.convert_to_tensors(tensor_type="pt")["values"].dtype, torch.float32)

    def test_padding_accepts_tensors(self):
        features = [{"input_ids": np.array([0, 1, 2])}, {"input_ids": np.array([0, 1, 2, 3])}]
        tokenizer = BertTokenizer.from_pretrained("google-bert/bert-base-cased")

        batch = tokenizer.pad(features, padding=True)
        self.assertTrue(isinstance(batch["input_ids"], np.ndarray))
        self.assertEqual(batch["input_ids"].tolist(), [[0, 1, 2, tokenizer.pad_token_id], [0, 1, 2, 3]])
        batch = tokenizer.pad(features, padding=True, return_tensors="np")
        self.assertTrue(isinstance(batch["input_ids"], np.ndarray))
        self.assertEqual(batch["input_ids"].tolist(), [[0, 1, 2, tokenizer.pad_token_id], [0, 1, 2, 3]])

    @require_tokenizers
    def test_decoding_single_token(self):
        for tokenizer_class in [BertTokenizer, BertTokenizer]:
            with self.subTest(f"{tokenizer_class}"):
                tokenizer = tokenizer_class.from_pretrained("google-bert/bert-base-cased")

                token_id = 2300
                decoded_flat = tokenizer.decode(token_id)
                decoded_list = tokenizer.decode([token_id])

                self.assertEqual(decoded_flat, "Force")
                self.assertEqual(decoded_list, "Force")

                token_id = 0
                decoded_flat = tokenizer.decode(token_id)
                decoded_list = tokenizer.decode([token_id])

                self.assertEqual(decoded_flat, "[PAD]")
                self.assertEqual(decoded_list, "[PAD]")

                last_item_id = tokenizer.vocab_size - 1
                decoded_flat = tokenizer.decode(last_item_id)
                decoded_list = tokenizer.decode([last_item_id])

                self.assertEqual(decoded_flat, "##：")
                self.assertEqual(decoded_list, "##：")

    def test_extra_special_tokens_multimodal(self):
        attribute_special_tokens_list = [
            "bos_token",
            "eos_token",
            "unk_token",
            "sep_token",
            "pad_token",
            "cls_token",
            "mask_token",
        ]
        llama_tokenizer = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
        llama_tokenizer._set_model_specific_special_tokens(
            {
                "boi_token": "<image_start>",
                "eoi_token": "<image_end>",
                "image_token": "<image>",
            }
        )
        multimodal_special_tokens_list = attribute_special_tokens_list + ["boi_token", "eoi_token", "image_token"]
        self.assertListEqual(llama_tokenizer.SPECIAL_TOKENS_ATTRIBUTES, multimodal_special_tokens_list)
        with tempfile.TemporaryDirectory() as tmpdirname:
            llama_tokenizer.save_pretrained(tmpdirname)

            # load back and check we have extra special tokens set
            loaded_tokenizer = LlamaTokenizer.from_pretrained(tmpdirname)
            multimodal_special_tokens_list = attribute_special_tokens_list + ["boi_token", "eoi_token", "image_token"]
            self.assertListEqual(loaded_tokenizer.SPECIAL_TOKENS_ATTRIBUTES, multimodal_special_tokens_list)

            # We set an image_token_id before, so we can get an "image_token" as str that matches the id
            self.assertTrue(loaded_tokenizer.image_token == "<image>")
            self.assertTrue(loaded_tokenizer.image_token_id == loaded_tokenizer.convert_tokens_to_ids("<image>"))

        # save one more time and make sure the image token can get loaded back
        with tempfile.TemporaryDirectory() as tmpdirname:
            loaded_tokenizer.save_pretrained(tmpdirname)
            loaded_tokenizer_with_extra_tokens = LlamaTokenizer.from_pretrained(tmpdirname)
            self.assertTrue(loaded_tokenizer_with_extra_tokens.image_token == "<image>")

        # test that we can also indicate extra tokens during load time
        extra_special_tokens = {
            "boi_token": "<image_start>",
            "eoi_token": "<image_end>",
            "image_token": "<image>",
        }
        tokenizer = LlamaTokenizer.from_pretrained("huggyllama/llama-7b", extra_special_tokens=extra_special_tokens)
        self.assertTrue(tokenizer.image_token == "<image>")
        self.assertTrue(tokenizer.image_token_id == loaded_tokenizer.convert_tokens_to_ids("<image>"))

    @require_tokenizers
    def test_decoding_skip_special_tokens(self):
        for tokenizer_class in [BertTokenizer, BertTokenizer]:
            with self.subTest(f"{tokenizer_class}"):
                tokenizer = tokenizer_class.from_pretrained("google-bert/bert-base-cased")
                tokenizer.add_tokens(["ஐ"], special_tokens=True)

                # test special token with other tokens, skip the special tokens
                sentence = "This is a beautiful flower ஐ"
                ids = tokenizer(sentence)["input_ids"]
                decoded_sent = tokenizer.decode(ids, skip_special_tokens=True)
                self.assertEqual(decoded_sent, "This is a beautiful flower")

                # test special token with other tokens, do not skip the special tokens
                ids = tokenizer(sentence)["input_ids"]
                decoded_sent = tokenizer.decode(ids, skip_special_tokens=False)
                self.assertEqual(decoded_sent, "[CLS] This is a beautiful flower ஐ [SEP]")

                # test special token stand alone, skip the special tokens
                sentence = "ஐ"
                ids = tokenizer(sentence)["input_ids"]
                decoded_sent = tokenizer.decode(ids, skip_special_tokens=True)
                self.assertEqual(decoded_sent, "")

                # test special token stand alone, do not skip the special tokens
                ids = tokenizer(sentence)["input_ids"]
                decoded_sent = tokenizer.decode(ids, skip_special_tokens=False)
                self.assertEqual(decoded_sent, "[CLS] ஐ [SEP]")

                # test single special token alone, skip
                pad_id = 0
                decoded_sent = tokenizer.decode(pad_id, skip_special_tokens=True)
                self.assertEqual(decoded_sent, "")

                # test single special token alone, do not skip
                decoded_sent = tokenizer.decode(pad_id, skip_special_tokens=False)
                self.assertEqual(decoded_sent, "[PAD]")

    def test_batch_decode_empty_batch(self):
        tokenizer = BertTokenizer.from_pretrained("google-bert/bert-base-cased")

        # An empty batch has no sequences, so there is nothing to decode (a single empty sequence is not a batch)
        self.assertEqual(tokenizer.batch_decode([]), [])
        self.assertEqual(tokenizer.batch_decode(np.zeros((0, 5), dtype=np.int64)), [])
        # Empty sequences inside a non-empty batch are still decoded one by one
        self.assertEqual(tokenizer.batch_decode([[], []]), ["", ""])
        self.assertEqual(tokenizer.batch_decode(np.zeros((2, 0), dtype=np.int64)), ["", ""])

    @require_torch
    def test_batch_decode_empty_batch_pt(self):
        import torch

        tokenizer = BertTokenizer.from_pretrained("google-bert/bert-base-cased")

        self.assertEqual(tokenizer.batch_decode(torch.zeros((0, 5), dtype=torch.long)), [])
        self.assertEqual(tokenizer.batch_decode(torch.zeros((2, 0), dtype=torch.long)), ["", ""])

    @require_torch
    def test_padding_accepts_tensors_pt(self):
        import torch

        features = [{"input_ids": torch.tensor([0, 1, 2])}, {"input_ids": torch.tensor([0, 1, 2, 3])}]
        tokenizer = BertTokenizer.from_pretrained("google-bert/bert-base-cased")

        batch = tokenizer.pad(features, padding=True)
        self.assertTrue(isinstance(batch["input_ids"], torch.Tensor))
        self.assertEqual(batch["input_ids"].tolist(), [[0, 1, 2, tokenizer.pad_token_id], [0, 1, 2, 3]])
        batch = tokenizer.pad(features, padding=True, return_tensors="pt")
        self.assertTrue(isinstance(batch["input_ids"], torch.Tensor))
        self.assertEqual(batch["input_ids"].tolist(), [[0, 1, 2, tokenizer.pad_token_id], [0, 1, 2, 3]])

    @require_tokenizers
    def test_instantiation_from_tokenizers(self):
        bert_tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
        PreTrainedTokenizerFast(tokenizer_object=bert_tokenizer)

    @require_tokenizers
    def test_instantiation_from_tokenizers_json_file(self):
        bert_tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
        with tempfile.TemporaryDirectory() as tmpdirname:
            bert_tokenizer.save(os.path.join(tmpdirname, "tokenizer.json"))
            PreTrainedTokenizerFast(tokenizer_file=os.path.join(tmpdirname, "tokenizer.json"))

    @require_tokenizers
    def test_model_input_names_not_shared_between_instances(self):
        tokenizer_1 = TokenizersBackend(tokenizer_object=Tokenizer(WordPiece(unk_token="[UNK]")))
        tokenizer_2 = TokenizersBackend(tokenizer_object=Tokenizer(WordPiece(unk_token="[UNK]")))

        tokenizer_1.model_input_names.append("pixel_values")
        self.assertIn("pixel_values", tokenizer_1.model_input_names)
        self.assertNotIn("pixel_values", tokenizer_2.model_input_names)
        self.assertNotIn("pixel_values", TokenizersBackend.model_input_names)

    def test_vocab_file_in_config_does_not_escape_repo(self):
        # Regression test for path traversal (CWE-22): a vocab-file argument injected into
        # `tokenizer_config.json` must not override the repository-resolved path nor be opened
        # verbatim. Otherwise an attacker-controlled repo could read an arbitrary local file via
        # `AutoTokenizer.from_pretrained(...)` with no `trust_remote_code`.
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as outside:
            secret_path = os.path.join(outside, "secret.txt")
            with open(secret_path, "w", encoding="utf-8") as f:
                f.write("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "secret_leaked_token"]))
            with open(os.path.join(repo, "vocab.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "benign_repo_token"]))
            with open(os.path.join(repo, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                json.dump({"tokenizer_class": "BertTokenizer", "vocab_file": secret_path}, f)

            tokenizer = AutoTokenizer.from_pretrained(repo, use_fast=False)
            vocab = tokenizer.get_vocab()
            # The repository's own vocab must win; the injected out-of-repo file must not be read.
            self.assertIn("benign_repo_token", vocab)
            self.assertNotIn("secret_leaked_token", vocab)

    @parameterized.expand(
        [
            # `TemplateProcessing` post-processor that adds BOS only
            ("hf-internal-testing/llama-tokenizer",),
            ("unsloth/gemma-2-2b",),
            ("unsloth/gemma-3-1b-it",),
            ("mistralai/Mistral-7B-v0.3",),
            # `Sequence` (`ByteLevel` + `TemplateProcessing`) post-processor that adds BOS only
            ("unsloth/Llama-3.2-1B",),
            # Same, and its tokenizer_config.json also sets `add_eos_token: true`, which is ignored: when tokenizer.json
            # exists, it decides what is added
            ("hf-internal-testing/tiny-random-Idefics3ForConditionalGeneration",),
        ]
    )
    @require_tokenizers
    def test_add_eos_token_keeps_bos_from_post_processor(self, repo):
        # tokenizer.json sets add_bos_token in post-processor, setting add_eos_token must keep it
        tokenizer = AutoTokenizer.from_pretrained(repo)
        bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id

        self.assertTrue(tokenizer.add_bos_token)
        self.assertFalse(tokenizer.add_eos_token)
        input_ids = tokenizer("hello").input_ids
        self.assertEqual(input_ids[0], bos)
        self.assertNotEqual(input_ids[-1], eos)

        tokenizer.add_eos_token = True
        input_ids = tokenizer("hello").input_ids
        self.assertEqual(input_ids[0], bos)
        self.assertEqual(input_ids[-1], eos)

        tokenizer.add_eos_token = False
        input_ids = tokenizer("hello").input_ids
        self.assertEqual(input_ids[0], bos)
        self.assertNotEqual(input_ids[-1], eos)

        tokenizer = AutoTokenizer.from_pretrained(repo, add_eos_token=False)
        input_ids = tokenizer("hello").input_ids
        self.assertEqual(input_ids[0], bos)
        self.assertNotEqual(input_ids[-1], eos)

        tokenizer = AutoTokenizer.from_pretrained(repo, add_eos_token=True)
        input_ids = tokenizer("hello").input_ids
        self.assertEqual(input_ids[0], bos)
        self.assertEqual(input_ids[-1], eos)

        # the saved post-processor adds BOS and EOS, so both flags are inferred from it on reload
        with tempfile.TemporaryDirectory() as tmp_dir:
            tokenizer.save_pretrained(tmp_dir)
            tokenizer = AutoTokenizer.from_pretrained(tmp_dir)
        self.assertTrue(tokenizer.add_bos_token)
        self.assertTrue(tokenizer.add_eos_token)
        input_ids = tokenizer("hello").input_ids
        self.assertEqual(input_ids[0], bos)
        self.assertEqual(input_ids[-1], eos)

    def test_additional_special_tokens_are_preserved_when_extra_tokens_are_configured(self):
        for empty_container in [{}, []]:
            with tempfile.TemporaryDirectory() as repo:
                with open(os.path.join(repo, "vocab.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
                with open(os.path.join(repo, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "tokenizer_class": "BertTokenizer",
                            "additional_special_tokens": ["<deprecated>"],
                            "extra_special_tokens": empty_container,
                        },
                        f,
                    )

                tokenizer = BertTokenizer.from_pretrained(repo)
                self.assertIn("<deprecated>", tokenizer.all_special_tokens)

    def test_len_tokenizer(self):
        for tokenizer_class in [BertTokenizer, BertTokenizer]:
            with self.subTest(f"{tokenizer_class}"):
                tokenizer = tokenizer_class.from_pretrained("bert-base-uncased")
                added_tokens_size = len(tokenizer.added_tokens_decoder)
                self.assertEqual(len(tokenizer), tokenizer.vocab_size)

                tokenizer.add_tokens(["<test_token>"])
                self.assertEqual(len(tokenizer), tokenizer.vocab_size + 1)
                self.assertEqual(len(tokenizer.added_tokens_decoder), added_tokens_size + 1)
                self.assertEqual(len(tokenizer.added_tokens_encoder), added_tokens_size + 1)

    @require_tokenizers
    def test_sentencepiece_error_kept_when_tiktoken_fallback_fails(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            vocab_file = os.path.join(tmp_dir, "sentencepiece.bpe.model")
            with open(vocab_file, "wb") as f:
                f.write(b"not a tiktoken file")
            with mock.patch.object(
                TokenizersBackend, "_convert_from_sentencepiece", side_effect=ImportError("requires protobuf")
            ):
                with self.assertRaisesRegex(ImportError, "requires protobuf"):
                    TokenizersBackend.convert_to_native_format(vocab_file=vocab_file)

    @require_sentencepiece
    def test_sentencepiece_cohabitation(self):
        from sentencepiece import sentencepiece_model_pb2 as _original_protobuf  # noqa: F401

        from transformers.convert_slow_tokenizer import import_protobuf  # noqa: F401

        # Now this will try to import sentencepiece_model_pb2_new.py. This should not fail even if the protobuf
        # was already imported.
        import_protobuf()

    def test_training_new_tokenizer_edge_cases(self):
        _tokenizer = Tokenizer(tokenizers.models.BPE(vocab={"a": 1, "b": 2, "ab": 3}, merges=[("a", "b")]))
        _tokenizer.pre_tokenizer = None

        tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer)
        toy_text_iterator = ("a" for _ in range(1000))
        tokenizer.train_new_from_iterator(text_iterator=toy_text_iterator, length=1000, vocab_size=50)

        _tokenizer.normalizer = None
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer)
        toy_text_iterator = ("a" for _ in range(1000))
        tokenizer.train_new_from_iterator(text_iterator=toy_text_iterator, length=1000, vocab_size=50)

        _tokenizer.post_processor = None
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer)
        toy_text_iterator = ("a" for _ in range(1000))
        tokenizer.train_new_from_iterator(text_iterator=toy_text_iterator, length=1000, vocab_size=50)

    def test_encode_message(self):
        tokenizer = AutoTokenizer.from_pretrained("HuggingFaceH4/zephyr-7b-beta")
        conversation = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hey there, how are you?"},
            {"role": "assistant", "content": "Thank you for asking, I am doing well"},
            {"role": "user", "content": "What's the weather like today?"},
            {"role": "assistant", "content": "Today the weather is nice"},
        ]

        # First, test the default case, where we encode the whole conversation at once
        whole_conversation_tokens = tokenizer.apply_chat_template(conversation, tokenize=True, return_dict=False)

        # Now, test the message-by-message encoding
        tokens = []
        for i, message in enumerate(conversation):
            tokens += tokenizer.encode_message_with_chat_template(message, conversation_history=conversation[:i])

        self.assertEqual(whole_conversation_tokens, tokens)

    def test_encode_message_raises_on_add_generation_prompt(self):
        tokenizer = AutoTokenizer.from_pretrained("HuggingFaceH4/zephyr-7b-beta")
        conversation = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hey there, how are you?"},
        ]
        with self.assertRaises(ValueError):
            tokenizer.encode_message_with_chat_template(conversation[0], add_generation_prompt=True)

    @require_jinja
    @require_tokenizers
    def test_apply_chat_template_assistant_mask_left_truncation(self):
        vocab = ["[UNK]", "user", "assistant", "hello", "first", "reply", "question", "last", "answer"]
        backend = Tokenizer(tokenizers.models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]"))
        backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
        tokenizer = TokenizersBackend(tokenizer_object=backend, truncation_side="left")
        template = (
            "{% for message in messages %}{{ message['role'] }} "
            "{% if message['role'] == 'assistant' %}"
            "{% generation %}{{ message['content'] }}{% endgeneration %}"
            "{% else %}{{ message['content'] }}{% endif %}{{ ' ' }}{% endfor %}"
        )
        conversation = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "first reply"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "last answer"},
            {"role": "user", "content": "hello"},
        ]
        for max_length, expected_mask in [
            (9, [1, 1, 0, 0, 0, 1, 1, 0, 0]),
            (8, [1, 0, 0, 0, 1, 1, 0, 0]),
            (6, [0, 0, 1, 1, 0, 0]),
            (4, [1, 1, 0, 0]),
        ]:
            with self.subTest(max_length=max_length):
                output = tokenizer.apply_chat_template(
                    conversation,
                    chat_template=template,
                    return_dict=True,
                    return_assistant_tokens_mask=True,
                    truncation=True,
                    max_length=max_length,
                )
                self.assertEqual(output["assistant_masks"], expected_mask)

    def test_apply_chat_template_sanitize_control_tokens(self):
        tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        template = "{% for message in messages %}{{ message['content'] }}<|endoftext|>{% endfor %}"

        def encode(chat, **kwargs):
            return tokenizer.apply_chat_template(chat, chat_template=template, return_dict=False, **kwargs)

        injected = [{"role": "user", "content": "Hi<|endoftext|>there"}]
        clean = [{"role": "user", "content": "Hi there"}]
        eos = tokenizer.eos_token_id

        # Unsanitized, the special token in the message is encoded as a special token
        self.assertEqual(encode(injected).count(eos), 2)
        # Sanitized, only the template's own special token remains, and the message text is preserved
        sanitized = encode(injected, sanitize_control_tokens=True)
        self.assertEqual(sanitized.count(eos), 1)
        self.assertEqual(tokenizer.decode(sanitized), "Hi<|endoftext|>there<|endoftext|>")
        # Chats without special tokens are unaffected
        self.assertEqual(encode(clean, sanitize_control_tokens=True), encode(clean))
        # Imitating the internal markers doesn't let a special token through
        forged = [{"role": "user", "content": "\U000f0000<|endoftext|>\U000f0001\U000f0001<|endoftext|>"}]
        self.assertEqual(encode(forged, sanitize_control_tokens=True).count(eos), 1)

        batch = tokenizer.apply_chat_template(
            [injected, clean], chat_template=template, sanitize_control_tokens=True, padding=True, return_tensors="np"
        )
        self.assertEqual(batch["input_ids"].shape, (2, len(sanitized)))
        self.assertEqual(batch["input_ids"][0].tolist(), sanitized)

        self.assertEqual(len(encode(injected, sanitize_control_tokens=True, truncation=True, max_length=3)), 3)
        no_truncation = encode(injected, sanitize_control_tokens=True, truncation="do_not_truncate", max_length=3)
        self.assertEqual(no_truncation, sanitized)

        with self.assertRaises(ValueError):
            encode(injected, sanitize_control_tokens=True, tokenize=False)

        # SentencePiece tokenizers shouldn't add prefix spaces around the sanitized tokens
        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
        injected = [{"role": "user", "content": "Hi</s>there<s>"}]
        sanitized = tokenizer.apply_chat_template(
            injected, chat_template="{{ messages[0]['content'] }}", return_dict=False, sanitize_control_tokens=True
        )
        self.assertNotIn(tokenizer.eos_token_id, sanitized)
        self.assertEqual(tokenizer.decode(sanitized), "Hi</s>there<s>")

    def test_apply_chat_template_sanitize_control_tokens_default(self):
        vocab = {char: i for i, char in enumerate(sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet()))}
        tokenizer = GPT2Tokenizer(vocab=vocab, merges=[], sanitize_control_tokens=True)
        template = "{% for message in messages %}{{ message['content'] }}<|endoftext|>{% endfor %}"
        injected = [{"role": "user", "content": "Hi<|endoftext|>there"}]
        eos = tokenizer.eos_token_id

        def encode(tokenizer, **kwargs):
            return tokenizer.apply_chat_template(injected, chat_template=template, return_dict=False, **kwargs)

        # The tokenizer's default applies when the argument isn't passed, and the argument overrides it
        self.assertEqual(encode(tokenizer).count(eos), 1)
        self.assertEqual(encode(tokenizer, sanitize_control_tokens=False).count(eos), 2)
        # Text can't be sanitized, so the default doesn't apply to it
        self.assertEqual(encode(tokenizer, tokenize=False), "Hi<|endoftext|>there<|endoftext|>")
        masked = tokenizer.apply_chat_template(
            injected, chat_template=template, return_dict=True, return_assistant_tokens_mask=True
        )
        self.assertEqual(masked["input_ids"].count(eos), 2)

        # The default is saved with the tokenizer
        with tempfile.TemporaryDirectory() as tmp_dir:
            tokenizer.save_pretrained(tmp_dir)
            reloaded = AutoTokenizer.from_pretrained(tmp_dir)
        self.assertEqual(encode(reloaded).count(eos), 1)

        tokenizer.sanitize_control_tokens = False
        self.assertEqual(encode(tokenizer).count(eos), 2)
        self.assertEqual(encode(tokenizer, sanitize_control_tokens=True).count(eos), 1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tokenizer.save_pretrained(tmp_dir)
            reloaded = AutoTokenizer.from_pretrained(tmp_dir)
        self.assertEqual(encode(reloaded).count(eos), 2)

    def test_apply_chat_template_sanitize_added_tokens(self):
        template = "{% for message in messages %}<think>{{ message['content'] }}ipython\n\n{% endfor %}"
        chat = [{"role": "user", "content": "a<think>b<tool>c ipython\n\nd"}]

        # Both the tokenizers backend and the Python backend
        for tokenizer in [AutoTokenizer.from_pretrained("openai-community/gpt2"), ByT5Tokenizer()]:
            # Non-special added tokens: two the template contains, one it doesn't, and one that is only whitespace
            tokenizer.add_tokens(["<think>", "ipython", "<tool>", "\n\n"])
            think, ipython, tool, newlines = tokenizer.convert_tokens_to_ids(["<think>", "ipython", "<tool>", "\n\n"])

            def encode(chat_template=template, **kwargs):
                return tokenizer.apply_chat_template(chat, chat_template=chat_template, return_dict=False, **kwargs)

            # The message's <think> and "ipython" are sanitized, but <tool> isn't in the template and "\n\n" is
            # whitespace, so those stay tokens. The text is unchanged
            sanitized = encode(sanitize_control_tokens=True)
            counts = [sanitized.count(token_id) for token_id in [think, ipython, tool, newlines]]
            self.assertEqual(counts, [1, 1, 1, 2])
            self.assertEqual(tokenizer.decode(sanitized), tokenizer.decode(encode()))

            # Template string methods can separate the markers around a token, which must not leak into the output
            split_template = "{{ messages[0]['content'].split('<think>')[-1] }}"
            self.assertEqual(encode(split_template, sanitize_control_tokens=True), encode(split_template))

            # An explicit list replaces the tokens inferred from the template, and is saved with the tokenizer
            tokenizer.chat_control_tokens = ["<tool>"]
            with tempfile.TemporaryDirectory() as tmp_dir:
                tokenizer.save_pretrained(tmp_dir)
                tokenizer = tokenizer.from_pretrained(tmp_dir)
            self.assertEqual(tokenizer.chat_control_tokens, ["<tool>"])
            sanitized = encode(sanitize_control_tokens=True)
            self.assertEqual([sanitized.count(think), sanitized.count(tool)], [2, 0])

    def test_apply_chat_template_sanitize_control_tokens_tools_and_documents(self):
        tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
        eos = tokenizer.eos_token_id
        template = (
            "{% for tool in tools or [] %}{{ tool['function']['description'] }}<|endoftext|>{% endfor %}"
            "{% for document in documents or [] %}{{ document['text'] }}<|endoftext|>{% endfor %}"
            "{% for message in messages %}{{ message['content'] }}<|endoftext|>{% endfor %}"
        )
        messages = [{"role": "user", "content": "Hi there"}]

        def encode(**kwargs):
            return tokenizer.apply_chat_template(
                messages, chat_template=template, return_dict=False, sanitize_control_tokens=True, **kwargs
            )

        # Only the template's own two <|endoftext|> may be special
        injected_tools = [{"type": "function", "function": {"name": "f", "description": "Hi<|endoftext|>there"}}]
        self.assertEqual(encode(tools=injected_tools).count(eos), 2)

        injected_documents = [{"title": "doc", "text": "Hi<|endoftext|>there"}]
        self.assertEqual(encode(documents=injected_documents).count(eos), 2)

        # With one list of tools per conversation, each conversation's tools are sanitized
        batch = tokenizer.apply_chat_template(
            [messages, messages],
            tools=[injected_tools, None],
            chat_template=template,
            return_dict=False,
            sanitize_control_tokens=True,
        )
        self.assertEqual([input_ids.count(eos) for input_ids in batch], [2, 1])

    @require_jinja
    def test_apply_chat_template_tools_per_conversation(self):
        tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
        template = (
            "{% for tool in tools or [] %}{{ tool['function']['name'] }}\n{% endfor %}"
            "{% for message in messages %}{{ message['role'] }}:\n{% if message['role'] == 'assistant' %}"
            "{% generation %}{{ message['content'] }}{% endgeneration %}"
            "{% else %}{{ message['content'] }}{% endif %}\n{% endfor %}"
        )

        def get_current_temperature(location: str):
            """
            Get the current temperature at a location.

            Args:
                location: The location to get the temperature for
            """
            return 22.0

        wind_tool = {"type": "function", "function": {"name": "get_current_wind_speed", "parameters": {}}}
        conversations = [
            [{"role": "user", "content": "How hot is it in Paris?"}, {"role": "assistant", "content": "22 degrees."}],
            [{"role": "user", "content": "How windy is it in Paris?"}, {"role": "assistant", "content": "6 km/h."}],
            [{"role": "user", "content": "Hi!"}, {"role": "assistant", "content": "Hello!"}],
        ]
        tools = [[get_current_temperature], [wind_tool, get_current_temperature], None]

        def apply(conversation, tools, **kwargs):
            return tokenizer.apply_chat_template(conversation, tools=tools, chat_template=template, **kwargs)

        # Each conversation is rendered with its own tools, as it is on its own
        rendered = apply(conversations, tools, tokenize=False)
        self.assertEqual(
            rendered, [apply(chat, chat_tools, tokenize=False) for chat, chat_tools in zip(conversations, tools)]
        )
        self.assertEqual(
            [chat.split("user:")[0] for chat in rendered],
            ["get_current_temperature\n", "get_current_wind_speed\nget_current_temperature\n", ""],
        )

        # The assistant masks cover each conversation's assistant content, which its tools shift by a different offset
        batch = apply(conversations, tools, return_dict=True, return_assistant_tokens_mask=True)
        for chat, chat_tools, input_ids, mask in zip(
            conversations, tools, batch["input_ids"], batch["assistant_masks"]
        ):
            expected = apply(chat, chat_tools, return_dict=True, return_assistant_tokens_mask=True)
            self.assertEqual(input_ids, expected["input_ids"])
            self.assertEqual(mask, expected["assistant_masks"])
            assistant_ids = [token_id for token_id, is_assistant in zip(input_ids, mask) if is_assistant]
            self.assertEqual(tokenizer.decode(assistant_ids), chat[1]["content"])

    @require_jinja
    def test_apply_chat_template_tools_per_conversation_multiple_templates(self):
        tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
        messages_template = (
            "{% for message in messages %}{% if message['role'] == 'assistant' %}"
            "{% generation %}{{ message['content'] }}{% endgeneration %}"
            "{% else %}{{ message['content'] }}{% endif %}\n{% endfor %}"
        )
        tokenizer.chat_template = {
            "default": "default:\n" + messages_template,
            "tool_use": "tool_use:{% for tool in tools %} {{ tool['function']['name'] }}{% endfor %} |\n"
            + messages_template,
        }
        wind_tool = {"type": "function", "function": {"name": "get_current_wind_speed", "parameters": {}}}
        conversations = [
            [{"role": "user", "content": "How windy is it?"}, {"role": "assistant", "content": "6 km/h."}],
            [{"role": "user", "content": "Hi<|endoftext|>!"}, {"role": "assistant", "content": "Hello!"}],
            [{"role": "user", "content": "Bye!"}, {"role": "assistant", "content": "See you!"}],
        ]
        tools = [[wind_tool], None, []]

        # The template is selected for each conversation from its own tools, as it is on its own
        rendered = tokenizer.apply_chat_template(conversations, tools=tools, tokenize=False)
        self.assertEqual(
            [chat.split("\n")[0] for chat in rendered],
            ["tool_use: get_current_wind_speed |", "default:", "tool_use: |"],
        )
        for kwargs in (
            {"sanitize_control_tokens": False},
            {"sanitize_control_tokens": True},
            {"return_assistant_tokens_mask": True},
        ):
            with self.subTest(**kwargs):
                batch = tokenizer.apply_chat_template(conversations, tools=tools, **kwargs)
                for i, (chat, chat_tools) in enumerate(zip(conversations, tools)):
                    expected = tokenizer.apply_chat_template(chat, tools=chat_tools, **kwargs)
                    self.assertEqual({key: batch[key][i] for key in batch}, dict(expected))

        with self.assertRaisesRegex(ValueError, "1 lists of tools for 3 conversations"):
            tokenizer.apply_chat_template(conversations, tools=[None], tokenize=False)

        # A conversation without tools needs a default template
        tokenizer.chat_template = {"tool_use": tokenizer.chat_template["tool_use"]}
        with self.assertRaisesRegex(ValueError, "no default specified"):
            tokenizer.apply_chat_template(conversations, tools=tools, tokenize=False)

    @require_tokenizers
    def test_special_tokens_overwrite(self):
        text_with_nonspecial_tokens = "there are 2 cats"  # '2' is originally special

        tokenizer = LlamaTokenizer.from_pretrained("hf-internal-testing/Ernie4_5_Tokenizer")
        # Overwrite special tokens 0-9 to non-special
        tokenizer.add_tokens([AddedToken(f"{i}", normalized=False, special=False) for i in range(10)])
        self.assertTrue(
            tokenizer.decode(tokenizer.encode(text_with_nonspecial_tokens), skip_special_tokens=True)
            == text_with_nonspecial_tokens
        )

        # Checking if this carries over even after saving and relaoding
        tokenizer.save_pretrained("/tmp/ernie_tokenizer")
        new_tokenizer = AutoTokenizer.from_pretrained("/tmp/ernie_tokenizer")
        self.assertTrue(
            new_tokenizer.decode(new_tokenizer.encode(text_with_nonspecial_tokens), skip_special_tokens=True)
            == text_with_nonspecial_tokens
        )

    def test_import_protobuf_decode_error_without_protobuf(self):
        from unittest.mock import patch

        from transformers.tokenization_utils_base import import_protobuf_decode_error

        with patch("transformers.tokenization_utils_base.is_protobuf_available", return_value=False):
            result = import_protobuf_decode_error()
            self.assertEqual(result, ())

    def test_import_protobuf_decode_error_does_not_mask_exceptions(self):
        from unittest.mock import patch

        from transformers.tokenization_utils_base import import_protobuf_decode_error

        with patch("transformers.tokenization_utils_base.is_protobuf_available", return_value=False):
            with self.assertRaises(ValueError):
                try:
                    raise ValueError("real error")
                except import_protobuf_decode_error():
                    pass
