# Copyright 2019 HuggingFace Inc.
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

import base64
import concurrent.futures
import json
import os
import shutil
import tempfile
import unittest

from tokenizers import Tokenizer, decoders, pre_tokenizers, trainers
from tokenizers.models import BPE, WordLevel

from transformers import AutoTokenizer, LlamaTokenizer, PreTrainedTokenizerFast
from transformers.testing_utils import require_tiktoken, require_tokenizers


@require_tokenizers
class PreTrainedTokenizationFastTest(unittest.TestCase):
    rust_tokenizer_class = PreTrainedTokenizerFast
    from_pretrained_vocab_key = "tokenizer_file"

    @classmethod
    def setUpClass(cls):
        cls.tmpdirname = tempfile.mkdtemp()
        cls.model_paths = cls._create_test_tokenizers()
        cls.bytelevel_bpe_model_name = cls.model_paths[1]
        cls.tokenizers_list = [(cls.rust_tokenizer_class, path, {}) for path in cls.model_paths]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdirname, ignore_errors=True)

    @classmethod
    def _create_test_tokenizers(cls):
        paths = []

        wordlevel_dir = os.path.join(cls.tmpdirname, "wordlevel_tokenizer")
        os.makedirs(wordlevel_dir, exist_ok=True)
        wl_vocab = {"[UNK]": 0, "[PAD]": 1, "hello": 2, "world": 3, "test": 4}
        wordlevel_tokenizer = Tokenizer(WordLevel(wl_vocab, unk_token="[UNK]"))
        wordlevel_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        fast_wl = PreTrainedTokenizerFast(
            tokenizer_object=wordlevel_tokenizer,
            unk_token="[UNK]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            mask_token="[MASK]",
        )
        fast_wl.save_pretrained(wordlevel_dir)
        paths.append(wordlevel_dir)

        bpe_dir = os.path.join(cls.tmpdirname, "bytelevel_bpe_tokenizer")
        os.makedirs(bpe_dir, exist_ok=True)
        bpe_tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        trainer = trainers.BpeTrainer(
            special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
            vocab_size=100,
        )
        corpus = ["Hello world!", "Test the byte level BPE tokenizer.", "Tokenizer fast test."]
        bpe_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
        bpe_tokenizer.train_from_iterator(corpus, trainer=trainer)
        bpe_tokenizer.decoder = decoders.ByteLevel()
        fast_bpe = PreTrainedTokenizerFast(
            tokenizer_object=bpe_tokenizer,
            unk_token="[UNK]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            mask_token="[MASK]",
        )
        fast_bpe.save_pretrained(bpe_dir)
        paths.append(bpe_dir)

        return paths

    @unittest.skip(
        "We disable this test for PreTrainedTokenizerFast because it is the only tokenizer that is not linked to any model"
    )
    def test_encode_decode_with_spaces(self):
        pass

    @unittest.skip(
        "We disable this test for PreTrainedTokenizerFast because it is the only tokenizer that is not linked to any model"
    )
    def test_added_tokens_serialization(self):
        pass

    @unittest.skip(
        "We disable this test for PreTrainedTokenizerFast because it is the only tokenizer that is not linked to any model"
    )
    def test_additional_special_tokens_serialization(self):
        pass

    def test_training_new_tokenizer(self):
        tmpdirname_orig = self.tmpdirname
        # Here we want to test the 2 available tokenizers that use 2 different types of models: Unigram and WordLevel.
        for tokenizer, pretrained_name, kwargs in self.tokenizers_list:
            with self.subTest(f"{tokenizer.__class__.__name__} ({pretrained_name})"):
                try:
                    self.tmpdirname = tempfile.mkdtemp()
                    tokenizer = self.rust_tokenizer_class.from_pretrained(pretrained_name, **kwargs)

                    tokenizer.save_pretrained(self.tmpdirname)
                    reloaded = PreTrainedTokenizerFast.from_pretrained(self.tmpdirname)
                    self.assertEqual(reloaded.get_vocab(), tokenizer.get_vocab())
                finally:
                    # Even if the test fails, we must be sure that the folder is deleted and that the default tokenizer
                    # is restored
                    shutil.rmtree(self.tmpdirname)
                    self.tmpdirname = tmpdirname_orig

    def test_training_new_tokenizer_with_special_tokens_change(self):
        tmpdirname_orig = self.tmpdirname
        # Here we want to test the 2 available tokenizers that use 2 different types of models: Unigram and WordLevel.
        for tokenizer, pretrained_name, kwargs in self.tokenizers_list:
            with self.subTest(f"{tokenizer.__class__.__name__} ({pretrained_name})"):
                try:
                    self.tmpdirname = tempfile.mkdtemp()
                    tokenizer = self.rust_tokenizer_class.from_pretrained(pretrained_name, **kwargs)

                    tokenizer.add_special_tokens({"pad_token": "<pad>"})
                    tokenizer.save_pretrained(self.tmpdirname)
                    reloaded = PreTrainedTokenizerFast.from_pretrained(self.tmpdirname)
                    self.assertEqual(reloaded.pad_token, "<pad>")
                finally:
                    # Even if the test fails, we must be sure that the folder is deleted and that the default tokenizer
                    # is restored
                    shutil.rmtree(self.tmpdirname)
                    self.tmpdirname = tmpdirname_orig

    def test_training_new_tokenizer_with_bytelevel(self):
        tokenizer = self.rust_tokenizer_class.from_pretrained(self.bytelevel_bpe_model_name)

        toy_text_iterator = ("a" for _ in range(1000))
        new_tokenizer = tokenizer.train_new_from_iterator(text_iterator=toy_text_iterator, length=1000, vocab_size=50)

        encoding_ids = new_tokenizer.encode("a🤗")
        self.assertGreater(len(encoding_ids), 0)
        self.assertEqual(new_tokenizer.decode(encoding_ids), " a🤗")

    def test_init_from_tokenizers_model(self):
        from tokenizers import Tokenizer

        sentences = ["Hello, y'all!", "How are you 😁 ? There should not be any issue right?"]

        tokenizer = Tokenizer.from_pretrained("google-t5/t5-base")
        # Enable padding
        tokenizer.enable_padding(pad_id=0, pad_token="<pad>", length=512, pad_to_multiple_of=8)
        self.assertEqual(
            tokenizer.padding,
            {
                "length": 512,
                "pad_to_multiple_of": 8,
                "pad_id": 0,
                "pad_token": "<pad>",
                "pad_type_id": 0,
                "direction": "right",
            },
        )
        fast_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
        tmpdirname = tempfile.mkdtemp()
        fast_tokenizer.save_pretrained(tmpdirname)
        fast_from_saved = PreTrainedTokenizerFast.from_pretrained(tmpdirname)
        for tok in [fast_tokenizer, fast_from_saved]:
            self.assertEqual(tok.pad_token_id, 0)
            self.assertEqual(tok.padding_side, "right")
            self.assertEqual(tok.pad_token, "<pad>")
            self.assertEqual(tok.init_kwargs["max_length"], 512)
            self.assertEqual(tok.init_kwargs["pad_to_multiple_of"], 8)
            self.assertEqual(tok(sentences, padding = True, return_token_type_ids=True), {'input_ids': [[8774, 6, 3, 63, 31, 1748, 55, 1, 0, 0, 0, 0,0, 0, 0, 0],[ 571, 33, 25, 3, 2, 3, 58, 290, 225, 59, 36, 136, 962, 269, 58, 1]], 'token_type_ids': [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], 'attention_mask': [[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]})  # fmt: skip

        tokenizer.enable_truncation(8, stride=0, strategy="longest_first", direction="right")
        self.assertEqual(
            tokenizer.truncation, {"max_length": 8, "stride": 0, "strategy": "longest_first", "direction": "right"}
        )
        fast_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
        tmpdirname = tempfile.mkdtemp()
        fast_tokenizer.save_pretrained(tmpdirname)
        fast_from_saved = PreTrainedTokenizerFast.from_pretrained(tmpdirname)
        for tok in [fast_tokenizer, fast_from_saved]:
            self.assertEqual(tok.truncation_side, "right")
            self.assertEqual(tok.init_kwargs["truncation_strategy"], "longest_first")
            self.assertEqual(tok.init_kwargs["max_length"], 8)
            self.assertEqual(tok.init_kwargs["stride"], 0)
            # NOTE even if the model has a default max_length, it is not used...
            # thus tok(sentences, truncation = True) does nothing and does not warn either
            self.assertEqual(tok(sentences, truncation = True, max_length = 8, return_token_type_ids=True), {'input_ids': [[8774, 6, 3, 63, 31, 1748, 55, 1],[ 571, 33, 25, 3, 2, 3, 58, 1]], 'token_type_ids': [[0, 0, 0, 0, 0, 0, 0, 0],[0, 0, 0, 0, 0, 0, 0, 0]], 'attention_mask': [[1, 1, 1, 1, 1, 1, 1, 1],[1, 1, 1, 1, 1, 1, 1, 1]]})  # fmt: skip

    def test_class_after_save_and_reload(self):
        model_id = self.model_paths[0]

        with tempfile.TemporaryDirectory() as temp_dir:
            tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            self.assertIsInstance(tokenizer, PreTrainedTokenizerFast)

            tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
            self.assertIsInstance(tokenizer, PreTrainedTokenizerFast)

            tokenizer.save_pretrained(temp_dir)

            tokenizer = AutoTokenizer.from_pretrained(temp_dir, use_fast=False)
            self.assertIsInstance(tokenizer, PreTrainedTokenizerFast)

            tokenizer = AutoTokenizer.from_pretrained(temp_dir, use_fast=True)
            self.assertIsInstance(tokenizer, PreTrainedTokenizerFast)

    def test_bpe_tokenizer_skips_clean_up_tokenization_spaces(self):
        """BPE tokenizers should not apply clean_up_tokenization even when the flag is True.

        clean_up_tokenization strips spaces before punctuation (e.g. " ." -> "."),
        which was designed for WordPiece tokenizers. For BPE tokenizers, spaces are
        encoded as part of tokens and the cleanup is destructive.
        """
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.bytelevel_bpe_model_name)
        tokenizer.clean_up_tokenization_spaces = True

        # Text with space before punctuation — cleanup would strip it if applied.
        # Leading space accounts for ByteLevel BPE's add_prefix_space behavior.
        text = " Hello world ."
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids, clean_up_tokenization_spaces=True)

        # The space before "." must be preserved — BPE guard skips the cleanup
        self.assertEqual(decoded, text)

    def test_bpe_override_forces_cleanup(self):
        """The escape hatch flag forces cleanup even for BPE tokenizers."""
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.bytelevel_bpe_model_name)
        tokenizer.clean_up_tokenization_spaces = True
        tokenizer.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = True

        text = " Hello world ."
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids, clean_up_tokenization_spaces=True)

        # With the override, cleanup IS applied — spaces before punctuation are stripped
        self.assertEqual(decoded, " Hello world.")

    def test_bpe_override_irrelevant_when_cleanup_false(self):
        """Override flag has no effect when clean_up_tokenization_spaces is False."""
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.bytelevel_bpe_model_name)
        tokenizer.clean_up_tokenization_spaces = False
        tokenizer.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = True

        # Leading space accounts for ByteLevel BPE's add_prefix_space behavior
        text = " Hello world ."
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids)

        # cleanup=False takes precedence — text is preserved, override is irrelevant
        self.assertEqual(decoded, text)

    def test_non_bpe_tokenizer_still_cleans_up(self):
        """Non-BPE tokenizers should still apply cleanup normally."""
        # model_paths[0] is a WordLevel tokenizer (non-BPE)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.model_paths[0])
        tokenizer.clean_up_tokenization_spaces = True

        text = "hello world ."
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids, clean_up_tokenization_spaces=True)

        # Non-BPE: cleanup IS applied — space before "." is stripped
        self.assertNotIn(" .", decoded)


@require_tokenizers
@require_tiktoken
class TikTokenAddedTokensTest(unittest.TestCase):
    """Loading a tiktoken vocab must place `added_tokens_decoder` tokens on their declared ids.

    Repos such as `moonshotai/Kimi-K2.7-Code` ship a tiktoken vocab and declare their special tokens at sparse ids in a
    reserved range above it. If the ids are appended in a contiguous block, the tokenizer will silently produce a false
    mapping. The tests below mirror that shape at a small scale so the test needs no network.
    """

    BASE_TOKENS = list("abcdefghijklmnop")
    # Sparse and non-contiguous, like the reserved range of a real tiktoken checkpoint: a hole at 19
    # and a far tail pair, so declaration order and id order disagree.
    ADDED_TOKENS = {16: "[BOS]", 17: "[EOS]", 18: "<|im_end|>", 20: "<|start_header_id|>", 30: "[UNK]", 31: "[PAD]"}

    def _write_tiktoken_repo(self, directory, base_tokens, added_tokens):
        with open(os.path.join(directory, "tiktoken.model"), "w", encoding="utf-8") as vocab_file:
            vocab_file.writelines(
                f"{base64.b64encode(token.encode()).decode()} {rank}\n" for rank, token in enumerate(base_tokens)
            )
        config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "added_tokens_decoder": {
                str(token_id): {
                    "content": content,
                    "lstrip": False,
                    "normalized": False,
                    "rstrip": False,
                    "single_word": False,
                    "special": True,
                }
                for token_id, content in added_tokens.items()
            },
        }
        with open(os.path.join(directory, "tokenizer_config.json"), "w", encoding="utf-8") as config_file:
            json.dump(config, config_file)

    def test_added_tokens_keep_their_declared_ids(self):
        """Every declared added token resolves to the id its config declares."""
        with tempfile.TemporaryDirectory() as directory:
            self._write_tiktoken_repo(directory, self.BASE_TOKENS, self.ADDED_TOKENS)
            tokenizer = AutoTokenizer.from_pretrained(directory)

            misplaced = {
                content: (token_id, tokenizer.convert_tokens_to_ids(content))
                for token_id, content in self.ADDED_TOKENS.items()
                if tokenizer.convert_tokens_to_ids(content) != token_id
            }
            self.assertEqual(misplaced, {}, f"tokens landed on the wrong ids (declared, actual): {misplaced}")

    def test_gaps_between_added_tokens_are_padded(self):
        """Ids with no declared token are filled with reserved placeholders, not left to collapse."""
        with tempfile.TemporaryDirectory() as directory:
            self._write_tiktoken_repo(directory, self.BASE_TOKENS, self.ADDED_TOKENS)
            tokenizer = AutoTokenizer.from_pretrained(directory)

            # 19 is the hole between "<|im_end|>" (18) and "<|start_header_id|>" (20).
            self.assertEqual(tokenizer.convert_ids_to_tokens(19), "<|reserved_token_19|>")
            # The vocabulary runs to the highest declared id and no further.
            self.assertEqual(len(tokenizer), max(self.ADDED_TOKENS) + 1)


@require_tokenizers
class TokenizerJsonAddedTokensTest(unittest.TestCase):
    def test_added_tokens_only_in_tokenizer_json_survive_the_class_rebuild(self):
        """A class with a custom `__init__` rebuilds the backend from the vocab and merges of `tokenizer.json`, so it
        only gets added tokens through `added_tokens_decoder`. Tokens that `tokenizer.json` lists but the config does
        not must not be lost, e.g. `<|im_start|>` in `01-ai/Yi-1.5-9B-Chat`."""
        with tempfile.TemporaryDirectory() as directory:
            vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "▁": 3, "h": 4, "i": 5}
            source = LlamaTokenizer(vocab=vocab, merges=[])
            source.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
            im_start_id = source.convert_tokens_to_ids("<|im_start|>")
            source.save_pretrained(directory)

            # The config lists only the base special tokens, so `<|im_start|>` is only in `tokenizer.json`.
            base_tokens = {"0": "<unk>", "1": "<s>", "2": "</s>"}
            config = {
                "tokenizer_class": "LlamaTokenizer",
                "added_tokens_decoder": {
                    token_id: {
                        "content": content,
                        "lstrip": False,
                        "normalized": False,
                        "rstrip": False,
                        "single_word": False,
                        "special": True,
                    }
                    for token_id, content in base_tokens.items()
                },
            }
            # For an id that both files list, the config entry wins.
            config["added_tokens_decoder"]["2"]["rstrip"] = True
            with open(os.path.join(directory, "tokenizer_config.json"), "w", encoding="utf-8") as config_file:
                json.dump(config, config_file)

            tokenizer = LlamaTokenizer.from_pretrained(directory)

            self.assertEqual(tokenizer.convert_tokens_to_ids("<|im_start|>"), im_start_id)
            self.assertEqual(tokenizer.encode("<|im_start|>", add_special_tokens=False), [im_start_id])
            self.assertTrue(tokenizer.added_tokens_decoder[2].rstrip)


@require_tokenizers
class TokenizerVersioningTest(unittest.TestCase):
    def test_local_versioning(self):
        tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
        json_tokenizer = json.loads(tokenizer._tokenizer.to_str())
        json_tokenizer["model"]["vocab"]["huggingface"] = len(tokenizer)

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Hack to save this in the tokenizer_config.json
            tokenizer.init_kwargs["fast_tokenizer_files"] = ["tokenizer.4.0.0.json"]
            tokenizer.save_pretrained(tmp_dir)
            json.dump(json_tokenizer, open(os.path.join(tmp_dir, "tokenizer.4.0.0.json"), "w", encoding="utf-8"))

            # This should pick the new tokenizer file as the version of Transformers is > 4.0.0
            new_tokenizer = AutoTokenizer.from_pretrained(tmp_dir)
            self.assertEqual(len(new_tokenizer), len(tokenizer) + 1)
            json_tokenizer = json.loads(new_tokenizer._tokenizer.to_str())
            self.assertIn("huggingface", json_tokenizer["model"]["vocab"])

            # Will need to be adjusted if we reach v42 and this test is still here.
            # Should pick the old tokenizer file as the version of Transformers is < 4.0.0
            shutil.move(os.path.join(tmp_dir, "tokenizer.4.0.0.json"), os.path.join(tmp_dir, "tokenizer.42.0.0.json"))
            tokenizer.init_kwargs["fast_tokenizer_files"] = ["tokenizer.42.0.0.json"]
            tokenizer.save_pretrained(tmp_dir)
            new_tokenizer = AutoTokenizer.from_pretrained(tmp_dir)
            self.assertEqual(len(new_tokenizer), len(tokenizer))
            json_tokenizer = json.loads(new_tokenizer._tokenizer.to_str())
            self.assertNotIn("huggingface", json_tokenizer["model"]["vocab"])

    def test_repo_versioning(self):
        # This repo has two tokenizer files, one for v4.0.0 and above with an added token, one for versions lower.
        repo = "hf-internal-testing/test-two-tokenizers"

        # This should pick the new tokenizer file as the version of Transformers is > 4.0.0
        tokenizer = AutoTokenizer.from_pretrained(repo)
        self.assertEqual(len(tokenizer), 28997)
        json_tokenizer = json.loads(tokenizer._tokenizer.to_str())
        self.assertIn("huggingface", json_tokenizer["model"]["vocab"])

        # Testing an older version by monkey-patching the version in the module it's used.
        from unittest.mock import patch

        import transformers as old_transformers

        # Matt: The old test modified the module level version numbers
        # which was (I think) the cause of strange flaky tests depending on test ordering.
        # Using a context manager ensures the version mutation doesn't leak out of this test
        with patch.object(old_transformers.tokenization_utils_base, "__version__", "3.0.0"):
            old_tokenizer = old_transformers.models.auto.AutoTokenizer.from_pretrained(repo)
            self.assertEqual(len(old_tokenizer), 28996)
            json_tokenizer = json.loads(old_tokenizer._tokenizer.to_str())
            self.assertNotIn("huggingface", json_tokenizer["model"]["vocab"])


@require_tokenizers
class ReduceMutableBorrowTests(unittest.TestCase):
    def test_async_share_tokenizer(self):
        # See https://github.com/huggingface/transformers/pull/12550
        # and https://github.com/huggingface/tokenizers/issues/537
        tokenizer = PreTrainedTokenizerFast.from_pretrained("robot-test/dummy-tokenizer-wordlevel")
        text = "The Matrix is a 1999 science fiction action film."

        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = [executor.submit(self.fetch, tokenizer, text) for i in range(10)]
            return_value = [future.result() for future in futures]
            self.assertEqual(return_value, [[1, 10, 0, 8, 0, 18, 0, 0, 0, 2] for i in range(10)])

    def fetch(self, tokenizer, text):
        return tokenizer.encode(text, truncation="longest_first", padding="longest")


@require_tokenizers
class PatchMistralRegexHubCallTests(unittest.TestCase):
    """
    Regression tests for https://github.com/huggingface/transformers/issues/44749 /
    https://github.com/huggingface/transformers/issues/43502

    `_patch_mistral_regex` used to unconditionally call `huggingface_hub.model_info`
    for any tokenizer with vocab > 100k (e.g. Qwen3), causing a large slowdown
    and breaking offline / local-path loading.
    """

    def _dummy_backend_tokenizer(self):
        tok = Tokenizer(WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        return tok

    def test_local_files_only_skips_model_info(self):
        from unittest.mock import patch

        tok = self._dummy_backend_tokenizer()
        with patch(
            "huggingface_hub.model_info",
            side_effect=AssertionError("model_info must not be called when local_files_only=True"),
        ):
            result = PreTrainedTokenizerFast._patch_mistral_regex(
                tok,
                "some/non-mistral-repo-id",
                local_files_only=True,
            )
        self.assertIsNotNone(result)

    def test_hub_error_does_not_break_init(self):
        from unittest.mock import patch

        tok = self._dummy_backend_tokenizer()
        with patch("huggingface_hub.model_info", side_effect=RuntimeError("hub down")):
            # Must not raise — a Hub failure should be swallowed for non-Mistral models.
            result = PreTrainedTokenizerFast._patch_mistral_regex(
                tok,
                "not-a-real/hub-id",
            )
        self.assertIsNotNone(result)

    def test_missing_transformers_version_non_mistral_not_patched(self):
        # https://github.com/huggingface/transformers/issues/49623: old configs (e.g. deberta-v3) have no
        # `transformers_version` and were treated as Mistral.
        for transformers_version in [None, ""]:
            with self.subTest(transformers_version=transformers_version), tempfile.TemporaryDirectory() as tmp_dir:
                config = {"model_type": "deberta-v2"}
                if transformers_version is not None:
                    config["transformers_version"] = transformers_version
                with open(os.path.join(tmp_dir, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(config, f)

                tok = self._dummy_backend_tokenizer()
                result = PreTrainedTokenizerFast._patch_mistral_regex(
                    tok, tmp_dir, local_files_only=True, fix_mistral_regex=True
                )
                self.assertIsInstance(result.pre_tokenizer, pre_tokenizers.Whitespace)
