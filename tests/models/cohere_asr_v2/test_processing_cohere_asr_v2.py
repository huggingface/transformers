# Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the Cohere ASR v2 processor."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from jinja2.exceptions import TemplateError
from parameterized import parameterized

from transformers import CohereAsrV2Processor, is_torch_available
from transformers.testing_utils import require_torchaudio

from ...test_processing_common import ProcessorTesterMixin


if is_torch_available():
    import torch

    from transformers import CohereAsrV2AlignmentLogits
    from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import _place_word_boundaries


def generated_ids(tokenizer, language, text):
    """Token IDs of a sequence as `generate` returns it: the decoder prompt in `language`, then `text`."""
    language_token = "<|unklang|>" if language is None else f"<|{language}|>"
    prompt = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", language_token]
    return tokenizer.convert_tokens_to_ids(prompt + tokenizer.tokenize(text))


class CohereAsrV2ProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = CohereAsrV2Processor
    model_id = "hf-internal-testing/tiny-processor-cohere-transcribe-2.0"
    # the processor returns the decoder prompt, not the input of an encoder
    text_input_name = "decoder_input_ids"
    # 8 spectrogram frames of 10 ms per frame of the word timestamp head
    frame_duration = 0.08

    def setUp(self):
        self.processor = self.get_processor()
        self.audio = np.zeros(16000, dtype=np.float32)
        self.blank_id = self.processor.alignment_tokenizer.convert_tokens_to_ids("▁")

    @parameterized.expand([(1, "np"), (1, "pt"), (2, "np"), (2, "pt")])
    def test_apply_chat_template_audio(self, batch_size: int, return_tensors: str):
        self.skipTest("The chat template needs the decoder prompt's `language` and `transcript_mode`.")

    def test_chat_template_audio_sampling_rate(self):
        self.skipTest("The chat template needs the decoder prompt's `language` and `transcript_mode`.")

    def test_apply_chat_template_assistant_mask(self):
        self.skipTest("The chat template needs the decoder prompt's `language` and `transcript_mode`.")

    def test_chat_template_jinja_kwargs(self):
        self.skipTest("The chat template needs the decoder prompt's `language` and `transcript_mode`.")

    def test_chat_template_message_objects(self):
        self.skipTest("The chat template needs the decoder prompt's `language` and `transcript_mode`.")

    def test_apply_chat_template_tool_calls_no_content(self):
        self.skipTest("The chat template has no tool calls.")

    def test_processor_single_text_same_as_batched(self):
        self.skipTest("The processor has a required `audio` argument; not compatible with a text-only call.")

    def _skip_audio_max_length(self, modality):
        if modality == "audio":
            self.skipTest("The decoder start token is added after the tokenizer's `max_length` padding.")

    def _test_modality_processor_defaults_preserved_by_modality_kwargs(self, modality):
        self._skip_audio_max_length(modality)
        super()._test_modality_processor_defaults_preserved_by_modality_kwargs(modality)

    def _test_kwargs_overrides_default_modality_processor_kwargs(self, modality):
        self._skip_audio_max_length(modality)
        super()._test_kwargs_overrides_default_modality_processor_kwargs(modality)

    def _test_unstructured_kwargs(self, modality):
        self._skip_audio_max_length(modality)
        super()._test_unstructured_kwargs(modality)

    def _test_structured_kwargs_nested_from_dict(self, modality):
        self._skip_audio_max_length(modality)
        super()._test_structured_kwargs_nested_from_dict(modality)

    def tokens(self, ids):
        return self.processor.tokenizer.convert_ids_to_tokens(ids.tolist())

    def conversation(self, transcript="hello world", audio=None, **prompt_options):
        """A training conversation: the audio and prompt options, then the transcript in the assistant turn."""
        audio = self.audio if audio is None else audio
        return [
            {"role": "user", "content": [{"type": "audio", "audio": audio}, {"type": "text", **prompt_options}]},
            {"role": "assistant", "content": transcript},
        ]

    def test_prompt(self):
        prefix = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>"]
        for prompt_options, expected in (
            ({"language": "en", "transcript_mode": "verbatim"}, ["<|verbatim|>", "<|en|>"]),
            ({"language": "fr", "transcript_mode": "clean"}, ["<|clean|>", "<|fr|>"]),
            # verbatim by default; None asks the model to detect the language
            ({"language": "en"}, ["<|verbatim|>", "<|en|>"]),
            ({"language": None}, ["<|verbatim|>", "<|unklang|>"]),
        ):
            inputs = self.processor.apply_transcription_request(self.audio, **prompt_options)
            self.assertEqual(self.tokens(inputs["decoder_input_ids"][0]), prefix + expected)

    def test_batch_length_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "counts must match"):
            self.processor.apply_transcription_request([self.audio, self.audio], language=["en"])

    def test_unsupported_prompt_options_raise(self):
        # the tokenizer would split an unknown language or transcript mode into ordinary text pieces, without an error
        for prompt_options, error in (
            ({"language": "xx"}, "Unsupported language: 'xx'"),
            ({"language": "en", "transcript_mode": "summary"}, "Unsupported transcript_mode: 'summary'"),
        ):
            with self.assertRaisesRegex(TemplateError, error):
                self.processor.apply_transcription_request(self.audio, **prompt_options)
        with self.assertRaisesRegex(TemplateError, "one user text block"):
            self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "audio", "audio": self.audio}]}], tokenize=False
            )

    def test_long_audio_gets_its_prompt_for_each_chunk(self):
        audio = [np.zeros(40 * 16000, dtype=np.float32), self.audio]
        inputs = self.processor.apply_transcription_request(audio, language=["en", "fr"])
        self.assertEqual(inputs["audio_chunk_index"], [(0, 0), (0, 1), (1, None)])
        self.assertEqual(len(inputs["input_features"]), 3)
        self.assertEqual([self.tokens(ids)[-1] for ids in inputs["decoder_input_ids"]], ["<|en|>", "<|en|>", "<|fr|>"])

    def test_output_labels(self):
        tokenizer = self.processor.tokenizer
        conversations = [
            self.conversation("hello world", language="en", transcript_mode="verbatim"),
            self.conversation("hello", language="fr", transcript_mode="clean"),
        ]
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, return_dict=True, processor_kwargs={"output_labels": True}
        )
        prefix = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>"]
        transcripts = [tokenizer.tokenize("hello world"), tokenizer.tokenize("hello")]
        prompts = [prefix + ["<|verbatim|>", "<|en|>"], prefix + ["<|clean|>", "<|fr|>"]]
        for decoder_input_ids, prompt, transcript in zip(inputs["decoder_input_ids"], prompts, transcripts):
            self.assertEqual(self.tokens(decoder_input_ids)[: len(prompt) + len(transcript)], prompt + transcript)
        # only the transcript and its <|endoftext|> are labelled, not the prompt or the padding
        num_masked = len(prefix) + 1
        for labels, transcript in zip(inputs["labels"].tolist(), transcripts):
            labelled = tokenizer.convert_tokens_to_ids(transcript + ["<|endoftext|>"])
            self.assertEqual(labels[:num_masked], [-100] * num_masked)
            self.assertEqual(labels[num_masked : num_masked + len(labelled)], labelled)
            self.assertTrue(all(label == -100 for label in labels[num_masked + len(labelled) :]))

        long_audio = np.zeros(40 * 16000, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, r"The audio at \[0\] is longer than one chunk"):
            self.processor.apply_chat_template(
                self.conversation(audio=long_audio, language="en", transcript_mode="verbatim"),
                tokenize=True,
                return_dict=True,
                processor_kwargs={"output_labels": True},
            )

    def test_decode_strips_the_prompt_space(self):
        tokenizer = self.processor.tokenizer
        ids = tokenizer.convert_tokens_to_ids(["▁", "<|en|>"] + tokenizer.tokenize("hello world"))
        self.assertEqual(self.processor.decode(ids, skip_special_tokens=True), "hello world")
        self.assertEqual(self.processor.decode([ids], skip_special_tokens=True), ["hello world"])

    def test_decode_joins_long_audio_chunks_in_the_language_of_their_prompt(self):
        tokenizer = self.processor.tokenizer
        chunks = [
            generated_ids(tokenizer, "en", "hello"),
            generated_ids(tokenizer, "en", "world"),
            generated_ids(tokenizer, "ja", "hello"),
            generated_ids(tokenizer, "ja", "world"),
            generated_ids(tokenizer, None, "你好"),
            generated_ids(tokenizer, None, "你"),
            generated_ids(tokenizer, None, ""),
            generated_ids(tokenizer, None, ""),
        ]
        texts = self.processor.decode(
            chunks,
            audio_chunk_index=[(audio, chunk) for audio in range(4) for chunk in range(2)],
            skip_special_tokens=True,
        )
        self.assertEqual(texts, ["hello world", "helloworld", "你好你", ""])

    @require_torchaudio
    def test_align_word_timestamps(self):
        # one label per frame, a blank frame between adjacent repeats (the "ll" of "hello") and around the words
        num_frames, frame_labels, spans = 20, [self.blank_id] * 2, []
        for word in ("hello", "world"):
            start = len(frame_labels)
            for label in self.processor.alignment_tokenizer(word, add_special_tokens=False)["input_ids"]:
                if frame_labels[-1] == label:
                    frame_labels.append(self.blank_id)
                frame_labels.append(label)
            spans.append((start, len(frame_labels)))
            frame_labels += [self.blank_id] * 2
        frame_labels += [self.blank_id] * (num_frames - len(frame_labels))
        logits = torch.full((1, num_frames, self.blank_id + 1), -10.0)
        logits[0, torch.arange(num_frames), frame_labels] = 20.0
        # 20 frames of the head = 160 spectrogram frames at 8 per frame
        attention_mask = torch.ones(1, 160, dtype=torch.long)

        alignment_logits = CohereAsrV2AlignmentLogits(word_timestamp_logits=logits)

        result = self.processor.align_word_timestamps(
            "Hello, world. —", alignment_logits, attention_mask, language="en"
        )

        self.assertIsNone(result["alignment_error"])
        self.assertEqual([chunk["text"] for chunk in result["chunks"]], ["Hello,", "world."])
        for chunk, (start, end) in zip(result["chunks"], spans):
            self.assertAlmostEqual(chunk["timestamp"][0], start * self.frame_duration, places=2)
            self.assertAlmostEqual(chunk["timestamp"][1], end * self.frame_duration, places=2)

    @require_torchaudio
    def test_align_word_timestamps_of_byte_fallback_characters(self):
        text = "野生児は捨てられた"
        # "捨" is outside the tokenizer's vocabulary: three byte pieces, none of which decodes alone
        pieces = self.processor.tokenizer.tokenize(text)
        self.assertEqual(pieces[5:8], ["<0xE6>", "<0x8D>", "<0xA8>"])
        words = ["野", "生", "児", "は", "捨", "て", "ら", "れた"]
        self.assertEqual([word for word in self.processor._split_words(text, True) if word], words)

        # one label per frame, a blank frame between the words
        frame_labels, spans = [self.blank_id], []
        for word in words:
            start = len(frame_labels)
            for label in self.processor.alignment_tokenizer(word, add_special_tokens=False)["input_ids"]:
                if label == self.blank_id:
                    continue
                if frame_labels[-1] == label:
                    frame_labels.append(self.blank_id)
                frame_labels.append(label)
            spans.append((start, len(frame_labels)))
            frame_labels.append(self.blank_id)
        num_frames = len(frame_labels)
        logits = torch.full((1, num_frames, self.blank_id + 1), -10.0)
        logits[0, torch.arange(num_frames), frame_labels] = 20.0
        attention_mask = torch.ones(1, num_frames * 8, dtype=torch.long)

        result = self.processor.align_word_timestamps(
            text, CohereAsrV2AlignmentLogits(word_timestamp_logits=logits), attention_mask, language="ja"
        )

        self.assertIsNone(result["alignment_error"])
        self.assertEqual([chunk["text"] for chunk in result["chunks"]], words)
        for chunk, (start, end) in zip(result["chunks"], spans):
            self.assertAlmostEqual(chunk["timestamp"][0], start * self.frame_duration, places=2)
            self.assertAlmostEqual(chunk["timestamp"][1], end * self.frame_duration, places=2)

    def test_place_word_boundaries(self):
        start_scores, end_scores = np.full(101, -10.0), np.full(101, -10.0)
        start_scores[[10, 40]] = 0.0
        end_scores[[30, 70]] = 0.0
        place = _place_word_boundaries
        # the boundaries move to the scores' peaks within the window
        self.assertEqual(
            place(start_scores, end_scores, [(12, 28), (38, 72)], window=6, penalty=0.0, min_duration=2),
            [(10, 30), (40, 70)],
        )
        # a peak outside the window is ignored
        [(start, _), _] = place(start_scores, end_scores, [(20, 28), (38, 72)], window=3, penalty=0.0, min_duration=2)
        self.assertIn(start, range(17, 24))
        # overlapping anchors still give words in order, of at least the minimum duration
        [(start_1, end_1), (start_2, end_2)] = place(
            np.zeros(101), np.zeros(101), [(50, 50), (50, 50)], window=10, penalty=0.1, min_duration=3
        )
        self.assertTrue(start_1 + 3 <= end_1 <= start_2 and start_2 + 3 <= end_2)
        # three words of at least 2 frames don't fit in 5 positions
        self.assertIsNone(place(np.zeros(5), np.zeros(5), [(0, 0)] * 3, window=1, penalty=0.0, min_duration=2))
        self.assertEqual(place(np.zeros(5), np.zeros(5), [], window=1, penalty=0.0, min_duration=2), [])

    @require_torchaudio
    def test_align_word_timestamps_with_the_word_boundary_head(self):
        # "hello" from CTC frame 2 and "world" from frame 10 of the word timestamp head, one label per frame
        num_frames, frame_labels = 20, [self.blank_id] * 20
        for word, start in (("hello", 2), ("world", 10)):
            frame = start
            for label in self.processor.alignment_tokenizer(word, add_special_tokens=False)["input_ids"]:
                frame += int(frame_labels[frame - 1] == label)
                frame_labels[frame] = label
                frame += 1
        logits = torch.full((1, num_frames, self.blank_id + 1), -10.0)
        logits[0, torch.arange(num_frames), frame_labels] = 20.0
        attention_mask = torch.ones(1, 160, dtype=torch.long)
        # the boundary head scores a start at spectrogram frame 14 and an end at frame 66, and nothing for "world."
        word_boundary_logits = torch.full((1, 160, 2), -10.0)
        word_boundary_logits[0, 14, 0] = word_boundary_logits[0, 66, 1] = 10.0
        alignment_logits = CohereAsrV2AlignmentLogits(
            word_timestamp_logits=logits, word_boundary_logits=word_boundary_logits
        )

        ctc = self.processor.align_word_timestamps(
            "Hello, world.",
            CohereAsrV2AlignmentLogits(word_timestamp_logits=logits),
            attention_mask,
            language="en",
        )
        boundary = self.processor.align_word_timestamps(
            "Hello, world.", alignment_logits, attention_mask, language="en"
        )

        self.assertIsNone(boundary["alignment_error"])
        # "Hello," moves to the boundary head's peaks (frames 14 and 66), "world." keeps the CTC head's times
        self.assertAlmostEqual(boundary["chunks"][0]["timestamp"][0], 14 * 0.01, places=2)
        self.assertAlmostEqual(boundary["chunks"][0]["timestamp"][1], 66 * 0.01, places=2)
        self.assertNotEqual(boundary["chunks"][0]["timestamp"], ctc["chunks"][0]["timestamp"])
        self.assertEqual(boundary["chunks"][1]["timestamp"], ctc["chunks"][1]["timestamp"])


class CohereAsrV2ProcessorImportTest(unittest.TestCase):
    def test_processor_imports_with_broken_or_missing_torchaudio(self):
        src_dir = str(Path(__file__).resolve().parents[3] / "src")
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_torchaudio = Path(tmpdir) / "torchaudio"
            fake_torchaudio.mkdir()
            (fake_torchaudio / "__init__.py").write_text(
                'raise OSError("libcudart.so.13: cannot open shared object file: No such file or directory")\n'
            )

            env = os.environ.copy()
            existing_pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = os.pathsep.join(
                [tmpdir, src_dir] + ([existing_pythonpath] if existing_pythonpath else [])
            )

            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import CohereAsrV2Processor\n"
                    "assert CohereAsrV2Processor is not None\n",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, msg=f"stderr:\n{result.stderr}")

            blocked_env = os.environ.copy()
            blocked_env["PYTHONPATH"] = os.pathsep.join(
                [src_dir] + ([existing_pythonpath] if existing_pythonpath else [])
            )
            blocked_result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys\n"
                    "sys.modules['torchaudio'] = None\n"
                    "from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import CohereAsrV2Processor\n"
                    "assert CohereAsrV2Processor is not None\n",
                ],
                env=blocked_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(blocked_result.returncode, 0, msg=f"stderr:\n{blocked_result.stderr}")
