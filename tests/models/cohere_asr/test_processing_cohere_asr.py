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

import numpy as np

from transformers import PreTrainedTokenizerFast, is_torch_available
from transformers.models.cohere_asr.processing_cohere_asr import LANGUAGES
from transformers.testing_utils import require_tokenizers, require_torch


if is_torch_available():
    from transformers import CohereAsrFeatureExtractor, CohereAsrProcessor


def get_prompt(language: str, punctuation: bool = True) -> list[str]:
    return [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|emo:undefined|>",
        f"<|{language}|>",
        f"<|{language}|>",
        "<|pnc|>" if punctuation else "<|nopnc|>",
        "<|noitn|>",
        "<|notimestamp|>",
        "<|nodiarize|>",
    ]


def get_tokenizer() -> PreTrainedTokenizerFast:
    # tiny word-level tokenizer holding the prompt tokens, as the checkpoint repo is gated
    from tokenizers import Tokenizer, models, pre_tokenizers

    prompt = get_prompt("en") + [f"<|{language}|>" for language in LANGUAGES] + ["<|nopnc|>"]
    vocab = {token: i for i, token in enumerate(dict.fromkeys(prompt + ["<unk>", "<pad>", "hello", "world"]))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([token for token in vocab if token.startswith("<|")])
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>")


@require_tokenizers
@require_torch
class CohereAsrProcessorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # NOTE: dummy processor since model is gated
        cls.processor = CohereAsrProcessor(CohereAsrFeatureExtractor(), get_tokenizer())
        cls.audio = np.zeros(16000, dtype=np.float32)

    def tokens(self, ids):
        return self.processor.tokenizer.convert_ids_to_tokens(ids.tolist())

    def encode(self, text):
        return self.processor.tokenizer(text, add_special_tokens=False)["input_ids"]

    def test_decoder_prompt(self):
        for language, punctuation in (("en", True), ("es", True), ("en", False)):
            ids = self.processor.get_decoder_prompt_ids(language, punctuation=punctuation)
            self.assertEqual(self.processor.tokenizer.convert_ids_to_tokens(ids), get_prompt(language, punctuation))
        with self.assertRaisesRegex(ValueError, "Unsupported language"):
            self.processor.get_decoder_prompt_ids("xx")

    def test_call_adds_a_prompt_for_each_chunk(self):
        # a long recording is split into chunks, each of which gets the prompt; a short one is a single row
        audio = [np.zeros(40 * 16000, dtype=np.float32), self.audio]
        inputs = self.processor(audio, language="en", sampling_rate=16000)
        self.assertEqual(inputs["audio_chunk_index"], [(0, 0), (0, 1), (1, None)])
        self.assertEqual(len(inputs["input_features"]), 3)
        self.assertEqual(inputs["decoder_input_ids"].shape, (3, len(get_prompt("en"))))
        self.assertEqual(self.tokens(inputs["decoder_input_ids"][0]), get_prompt("en"))
        self.assertNotIn("labels", inputs)

    def test_text_gives_labels(self):
        inputs = self.processor(self.audio, language="en", text="hello world", sampling_rate=16000)
        self.assertNotIn("input_ids", inputs)
        self.assertEqual(inputs["labels"][0].tolist(), self.encode("hello world"))

    def test_decode_joins_long_audio_chunks(self):
        chunks = [self.encode("hello"), self.encode("world"), self.encode("hello")]
        index = [(0, 0), (0, 1), (1, None)]
        texts = self.processor.decode(chunks, audio_chunk_index=index, language="en", skip_special_tokens=True)
        self.assertEqual(texts, ["hello world", "hello"])
        # Chinese and Japanese are written without spaces
        texts = self.processor.decode(chunks, audio_chunk_index=index, language="ja", skip_special_tokens=True)
        self.assertEqual(texts, ["helloworld", "hello"])

    def test_reassemble_chunk_texts_empty_chunks(self):
        # https://github.com/huggingface/transformers/issues/47273: all chunks of a sample decoding to empty used to
        # raise an IndexError, and a single decoded `str` was split into characters
        reassemble = CohereAsrProcessor._reassemble_chunk_texts
        self.assertEqual(reassemble(["", ""], [(0, 0), (0, 1)]), [""])
        self.assertEqual(reassemble(["", "b", "", "c"], [(0, 0), (0, 1), (1, 0), (1, 1)]), ["b", "c"])
        self.assertEqual(reassemble("hello world", [(0, None)]), ["hello world"])
