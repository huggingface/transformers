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
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from huggingface_hub import hf_hub_download
from jinja2.exceptions import TemplateError

from transformers import (
    AutoConfig,
    AutoTokenizer,
    ZacFeatureExtractor,
    Zonos3MiniFeatureExtractor,
    Zonos3MiniProcessor,
)
from transformers.testing_utils import require_torch, require_torchaudio, require_zyphra_textnorm, slow
from transformers.utils import is_torch_available
from transformers.utils.import_utils import BACKENDS_MAPPING, ZYPHRA_TEXTNORM_IMPORT_ERROR

from ...test_processing_common import ProcessorTesterMixin
from ..zac.test_modeling_zac import ZacModelTester


if is_torch_available():
    import torch
    from safetensors.torch import load_file

    from transformers import ZacModel


FIXTURES_PATH = Path(__file__).parent.parent.parent / "fixtures/zonos3_mini/expected_results.json"

NUM_CODEBOOKS = 10
AUDIO_PAD, AUDIO_EOS, AUDIO_TOKEN, TEXT_PAD = 4097, 4096, 8196, 0
# the condition tokens follow the audio token: 10 + 1 for the loudness, 10 + 1 for fmax, 30 + 1 for the speaking rate
LOUDNESS, FMAX, SPEAKING_RATE = 8197, 8208, 8219
UNKNOWN_CONDITIONS = [LOUDNESS + 10, FMAX + 10, SPEAKING_RATE + 30]
CONDITION_TOKENS = "<|loudness_unknown|><|fmax_unknown|><|speaking_rate_unknown|>"
# the checkpoint's `config.silence_frame`
SILENCE_FRAME = [1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337]


def silence_frames(processor, num_frames: int = 3) -> "torch.Tensor":
    """The delayed frames of the silence prefill `generate` ends the prompt with."""
    return processor.build_delay_pattern(torch.tensor(SILENCE_FRAME).repeat(num_frames, 1), num_frames)


def prompt(text: str, voice: bool = False) -> str:
    """The chat template's prompt of `text`, with a voice placeholder if `voice`."""
    return ("<|audio|>" if voice else "") + CONDITION_TOKENS + f"<|zonos_bos|>{text}<|zonos_eos|>"


@require_torch
@require_torchaudio
class Zonos3MiniProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Zonos3MiniProcessor
    # a 1 s clip is 60 frames of the tiny ZAC-1 below, one audio token each: its prompt is 79 tokens
    audio_unstructured_max_length = 100

    # TODO: at release, "Zyphra/ZONOS3-Mini" without a revision, and no `audio_tokenizer=` (codec lines)
    checkpoint = "Zyphra/ZONOS3-Mini"
    revision = "refs/pr/7"
    codec_checkpoint = "Zyphra/ZAC-1"
    codec_revision = "refs/pr/1"

    @classmethod
    def _setup_tokenizer(cls):
        return AutoTokenizer.from_pretrained(cls.checkpoint, revision=cls.revision)

    @classmethod
    def _setup_feature_extractor(cls):
        return Zonos3MiniFeatureExtractor.from_pretrained(cls.checkpoint, revision=cls.revision)

    @classmethod
    def _setup_codec_feature_extractor(cls):
        # matches the tiny ZAC-1 below (22.08 kHz, 368-sample hop, 4-frame chunks)
        return ZacFeatureExtractor(sampling_rate=22080, chunk_length=4, chunk_stride=2, hop_length=368)

    @classmethod
    def prepare_processor_dict(cls):
        # the checkpoint's processor kwargs and chat template, with a tiny random ZAC-1 instead of the 6 GB codec,
        # saved so the processor's pointer to it resolves
        if not hasattr(cls, "_audio_tokenizer_dir"):
            cls._audio_tokenizer_dir = tempfile.mkdtemp()
            codec_config = ZacModelTester(None).get_config()
            # teacher feature rows per chunk of the feature extractor above (4 frames of 368 samples)
            codec_config.encoder_config.semantic_chunk_length = 2
            ZacModel(codec_config).save_pretrained(cls._audio_tokenizer_dir)
        with open(
            hf_hub_download(cls.checkpoint, "processor_config.json", revision=cls.revision),
            encoding="utf-8",
        ) as f:
            processor_dict = json.load(f)
        # the class and the feature extractors, not processor kwargs
        for key in ("processor_class", "feature_extractor", "codec_feature_extractor"):
            processor_dict.pop(key)
        # the silence prefill is built by `generate` from the model config: `from_pretrained` ignores these keys
        for key in ("silence_frame", "max_silence_prefill_frames"):
            processor_dict.pop(key, None)
        with open(
            hf_hub_download(cls.checkpoint, "chat_template.jinja", revision=cls.revision),
            encoding="utf-8",
        ) as f:
            processor_dict["chat_template"] = f.read()
        processor_dict["audio_tokenizer"] = ZacModel.from_pretrained(cls._audio_tokenizer_dir)
        return processor_dict

    def get_component(self, attribute, **kwargs):
        # codec feature extractor lives inside `processor_config.json`, no preprocessor config of its own
        if attribute == "codec_feature_extractor":
            return self.get_processor().codec_feature_extractor
        return super().get_component(attribute, **kwargs)

    def prepare_text_inputs(self, batch_size: int | None = None, modalities: str | list | None = None):
        # chat template prompts, with a voice placeholder per voice clip
        voice = modalities is not None and "audio" in modalities
        texts = super().prepare_text_inputs(batch_size=batch_size)
        if isinstance(texts, str):
            return prompt(texts, voice=voice)
        return [prompt(text, voice=voice) for text in texts]

    def prepare_audio_inputs(self, batch_size: int | None = None):
        # 1 s voice clips at 44.1 kHz (ZAC-1 rejects clips under 0.5 s)
        audio = [np.random.default_rng(0).standard_normal(22080).astype(np.float32) * 0.1]
        return audio if batch_size is None else audio * batch_size

    def setUp(self):
        super().setUp()
        # the common tests call the processor without a `language`: their text is used as is
        if not self._testMethodName.startswith("test_text_normalization"):
            self.enterContext(mock.patch.object(Zonos3MiniProcessor, "text_normalization", False))
        if self._testMethodName.startswith("test_apply_chat_template_audio_"):
            self.skipTest(reason="chat template takes one `user` turn: common conversation has several")
        if self._testMethodName == "test_processor_with_multiple_inputs":
            self.skipTest(reason="clip encoded into `audio_input_ids` frames: no feature tensor")
        if self._testMethodName == "test_chat_template_audio_sampling_rate":
            self.skipTest(
                reason="clips load at the codec feature extractor's rate, not `feature_extractor`'s (speaker)"
            )

    def test_processor_from_and_save_pretrained_as_nested_dict(self):
        """Overridden: codec feature extractor has no auto class, checked through the reloaded processor."""
        processor_first = self.get_processor()

        with tempfile.TemporaryDirectory() as tmpdirname:
            processor_first.save_pretrained(tmpdirname)
            processor_second = self.processor_class.from_pretrained(tmpdirname)
            feature_extractor = Zonos3MiniFeatureExtractor.from_pretrained(tmpdirname)

        self.assertEqual(processor_second.to_dict(), processor_first.to_dict())
        self.assertEqual(repr(feature_extractor), repr(processor_first.feature_extractor))
        self.assertEqual(repr(processor_second.codec_feature_extractor), repr(processor_first.codec_feature_extractor))

    def test_processor_to_json_string(self):
        """Overridden: audio tokenizer saved as a pointer to its checkpoint, not as values."""
        processor = self.get_processor()

        audio_tokenizer = json.loads(processor.to_json_string())["audio_tokenizer"]

        self.assertEqual(
            audio_tokenizer,
            {
                "audio_tokenizer_class": "ZacModel",
                "audio_tokenizer_name_or_path": processor.audio_tokenizer.name_or_path,
            },
        )

    def test_model_input_names(self):
        """Overridden: speaker entries returned only with a speaker embedding."""
        processor = self.get_processor()

        inputs = processor(text=prompt("hello world"), return_tensors="pt")

        self.assertSetEqual(set(inputs), {"input_ids", "attention_mask", "audio_input_ids", "audio_input_ids_mask"})
        self.assertLessEqual(set(inputs), set(processor.model_input_names))

    def _reference_codes(self, num_frames=5):
        return torch.arange(num_frames * NUM_CODEBOOKS).reshape(num_frames, NUM_CODEBOOKS) % 4096

    def test_reference_prompt_layout(self):
        """
        Reference codes -> delayed frames + one audio token each, then unknown conditions, then BOS text EOS.
        Common tests never pass reference codes.
        """
        processor = self.get_processor()
        codes = self._reference_codes()
        num_frames = len(codes) + NUM_CODEBOOKS - 1

        inputs = processor(
            text=prompt("hello world", voice=True), speaker_reference_codes=[codes], return_tensors="pt"
        )

        input_ids = inputs["input_ids"][0]
        self.assertTrue((input_ids[:num_frames] == AUDIO_TOKEN).all())
        self.assertEqual(input_ids[num_frames : num_frames + 3].tolist(), UNKNOWN_CONDITIONS)
        self.assertEqual(input_ids[num_frames + 3 :].tolist(), processor.tokenizer("hello world").input_ids)
        torch.testing.assert_close(inputs["audio_input_ids"][0], processor.build_delay_pattern(codes))
        self.assertTrue(inputs["audio_input_ids_mask"].all())

    def test_embedding_prompt_layout(self):
        """
        Speaker embedding -> one speaker token first (pad id), embedding passed through.
        Common tests never pass speaker embeddings.
        """
        processor = self.get_processor()
        embedding = torch.randn(1, 192)

        inputs = processor(text=prompt("hello", voice=True), speaker_embeddings=embedding, return_tensors="pt")

        self.assertEqual(inputs["speaker_token_mask"][0].nonzero().flatten().tolist(), [0])
        self.assertEqual(inputs["input_ids"][0, :4].tolist(), [TEXT_PAD, *UNKNOWN_CONDITIONS])
        torch.testing.assert_close(inputs["speaker_embeddings"], embedding)

    def test_condition_values_are_bucketed(self):
        """
        Condition values (list or dict) -> bucket tokens, missing -> unknown.
        Model-specific conditioning.
        """
        processor = self.get_processor()

        as_list = processor(text=prompt("hello"), condition_values=[-25.0, None, 20.0], return_tensors="pt")
        as_dict = processor(
            text=prompt("hello"), condition_values={"loudness": -25.0, "speaking_rate": 20.0}, return_tensors="pt"
        )

        # loudness -25.0 past 3 edges, fmax unknown, speaking rate 20.0 past 25 edges
        expected = [LOUDNESS + 3, FMAX + 10, SPEAKING_RATE + 25]
        self.assertEqual(as_list["input_ids"][0, :3].tolist(), expected)
        self.assertEqual(as_dict["input_ids"][0, :3].tolist(), expected)

    def test_left_padding(self):
        """
        Tokens and frames left-padded, one frame per audio token.
        Common tests never batch prompts with different voice lengths.
        """
        processor = self.get_processor()
        texts = ["hello", "hello world ! the weather"]
        short, long = (len(ids) for ids in processor.tokenizer(texts).input_ids)
        codes = self._reference_codes()

        plain = processor(text=[prompt(item) for item in texts], return_tensors="pt")
        voiced = processor(
            text=[prompt(item, voice=True) for item in texts],
            speaker_reference_codes=[codes, codes[:2]],
            return_tensors="pt",
        )

        self.assertEqual(plain["attention_mask"].sum(-1).tolist(), [3 + short, 3 + long])
        self.assertTrue((plain["input_ids"][0, : long - short] == TEXT_PAD).all())
        self.assertEqual(plain["audio_input_ids"].shape, (2, 0, NUM_CODEBOOKS))
        self.assertEqual(voiced["audio_input_ids_mask"].sum(-1).tolist(), [5 + 9, 2 + 9])
        self.assertEqual(
            (voiced["input_ids"] == AUDIO_TOKEN).sum(-1).tolist(), voiced["audio_input_ids_mask"].sum(-1).tolist()
        )
        self.assertFalse(voiced["audio_input_ids_mask"][1, :3].any())
        self.assertTrue((voiced["audio_input_ids"][1, :3] == AUDIO_PAD).all())

    def test_rejects_invalid_inputs(self):
        """
        ValueError: unknown condition, voices != voice placeholders, non-PyTorch tensors.
        Common tests pass valid inputs only.
        """
        processor = self.get_processor()
        codes = self._reference_codes()

        for kwargs in (
            {"text": prompt("hello"), "condition_values": {"pitch": 1.0}},
            {"text": prompt("hello", voice=True)},
            {"text": prompt("hello"), "speaker_reference_codes": [codes]},
            {"text": prompt("hello"), "return_tensors": "np"},
        ):
            with self.subTest(**{k: v for k, v in kwargs.items() if k != "speaker_reference_codes"}):
                with self.assertRaises(ValueError):
                    processor(**kwargs)

    def test_delay_pattern_round_trip(self):
        """
        Delayed frame i holds codebook j of frame i - j, padding elsewhere; revert undoes it.
        Model-specific delay pattern.
        """
        processor = self.get_processor()
        codes = self._reference_codes()

        delayed = processor.build_delay_pattern(codes)

        self.assertEqual(delayed.shape, (len(codes) + NUM_CODEBOOKS - 1, NUM_CODEBOOKS))
        for j in range(NUM_CODEBOOKS):
            torch.testing.assert_close(delayed[j : j + len(codes), j], codes[:, j])
            self.assertTrue((delayed[:j, j] == AUDIO_PAD).all() and (delayed[j + len(codes) :, j] == AUDIO_PAD).all())
        torch.testing.assert_close(processor.revert_delay_pattern(delayed), codes)
        torch.testing.assert_close(processor.revert_delay_pattern(delayed[None])[0], codes)

    def _generate_outputs(self, processor, frames):
        """`generate` output for codec `frames`, from the silence prefill on (3 silence frames, then delayed frames)."""
        return torch.cat([silence_frames(processor), processor.build_delay_pattern(frames)])[None]

    def test_decode_take(self):
        """
        `decode` keeps frames from the silence prefill up to end-of-audio (+ reference context, then dropped).
        Common `decode` test assumes text tokens.
        """
        processor = self.get_processor()
        hop_length = processor.audio_tokenizer.config.hop_length
        frames = torch.arange(6 * NUM_CODEBOOKS).reshape(6, NUM_CODEBOOKS)
        frames[-1] = AUDIO_EOS
        silence = silence_frames(processor)
        audio_sequences = self._generate_outputs(processor, frames)
        # with the prompt's frames before them, the tokens tell where the silence prefill starts
        voice_frames = processor.build_delay_pattern(self._reference_codes())[None]
        num_voice_frames, num_frames = voice_frames.shape[1], audio_sequences.shape[1]
        sequences = torch.tensor([[AUDIO_TOKEN] * num_voice_frames + [2, 6, 3] + [AUDIO_TOKEN] * num_frames])

        def decode(audio_codes, audio_codes_mask=None):
            return SimpleNamespace(audio_values=torch.zeros(1, audio_codes.shape[-1] * hop_length))

        with mock.patch.object(processor.audio_tokenizer, "decode", side_effect=decode) as codec_decode:
            audio = processor.decode(audio_sequences)[0]
            # one item's frames, without the batch dimension, give the waveform alone
            torch.testing.assert_close(processor.decode(audio_sequences[0]), audio)
            with_prompt = processor.decode(torch.cat([voice_frames, audio_sequences], dim=1), sequences)[0]
            torch.testing.assert_close(with_prompt, audio)
        # the 3 silence frames, then 5 frames before the end-of-audio frame
        audio_codes = codec_decode.call_args_list[0].args[0]
        self.assertEqual(audio_codes.shape, (1, NUM_CODEBOOKS, 3 + 5))
        torch.testing.assert_close(audio_codes[0, :, 3:].T, frames[:5])
        self.assertEqual(audio_codes[0, 0, :3].tolist(), silence[:, 0].tolist())
        self.assertEqual(audio.shape, (hop_length * (3 + 5),))

        # with the reference codes, their last `decode_context_frames` are decoded first, then dropped from the audio
        reference = self._reference_codes()
        with mock.patch.object(processor.audio_tokenizer, "decode", side_effect=decode) as codec_decode:
            audio = processor.decode(audio_sequences, speaker_reference_codes=[reference], decode_context_frames=2)[0]
        audio_codes = codec_decode.call_args_list[0].args[0]
        self.assertEqual(audio_codes.shape, (1, NUM_CODEBOOKS, 2 + 3 + 5))
        torch.testing.assert_close(audio_codes[0, :, :2].T, reference[-2:])
        self.assertEqual(audio.shape, (hop_length * (3 + 5),))

        # nothing before the end-of-audio: an empty waveform
        frames[0] = AUDIO_EOS
        self.assertEqual(processor.decode(self._generate_outputs(processor, frames))[0].numel(), 0)

    def test_apply_chat_template_text(self):
        """
        Text-only chat -> `prompt(text)`, same ids as the processor; several `user` turns rejected.
        Common chat template tests use multi-turn conversations (skipped).
        """
        processor = self.get_processor()
        conversation = [{"role": "user", "content": [{"type": "text", "text": "hello world"}]}]

        inputs = processor.apply_chat_template(conversation, tokenize=True, return_dict=True, return_tensors="pt")

        self.assertEqual(processor.apply_chat_template(conversation), prompt("hello world"))
        torch.testing.assert_close(inputs["input_ids"], processor(text=prompt("hello world"))["input_ids"])
        with self.assertRaisesRegex(TemplateError, "one `user` message"):
            processor.apply_chat_template(conversation * 2, tokenize=True)

    def test_apply_chat_template_voice(self):
        """
        `audio` item -> voice placeholder, filled by a clip or by `speaker_reference_codes`, as the processor does.
        Common audio chat tests are multi-turn (skipped).
        """
        processor = self.get_processor()
        codes = self._reference_codes()
        conversation = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "hello world"}]}]
        self.assertEqual(processor.apply_chat_template(conversation), prompt("hello world", voice=True))
        inputs = processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            processor_kwargs={"speaker_reference_codes": [codes]},
        )
        expected = processor(text=prompt("hello world", voice=True), speaker_reference_codes=[codes])
        for key in expected:
            torch.testing.assert_close(inputs[key], expected[key])

        clip = self.prepare_audio_inputs()[0]
        conversation[0]["content"][0]["audio"] = clip
        inputs = processor.apply_chat_template(conversation, tokenize=True, return_dict=True, sampling_rate=22080)
        expected = processor(text=prompt("hello world", voice=True), audio=clip, sampling_rate=22080)
        for key in expected:
            torch.testing.assert_close(inputs[key], expected[key])

    @require_zyphra_textnorm
    def test_text_normalization(self):
        """
        With a `language`, numbers, dates, currencies and units are written out as words; the special tokens and
        the markup are kept.
        """
        processor = self.get_processor()
        codes = self._reference_codes()
        inputs = processor(
            text=prompt("It costs $5 [laugh].", voice=True),
            speaker_reference_codes=[codes],
            condition_values={"loudness": -25.0},
            language="en",
        )
        expected = processor(
            text=prompt("It costs five dollars [laugh].", voice=True),
            speaker_reference_codes=[codes],
            condition_values={"loudness": -25.0},
            text_normalization=False,
        )
        for key in expected:
            torch.testing.assert_close(inputs[key], expected[key])

        conversation = [{"role": "user", "content": "It costs $5."}]
        inputs = processor.apply_chat_template(
            conversation, tokenize=True, return_dict=True, processor_kwargs={"language": "en"}
        )
        expected = processor(text=prompt("It costs five dollars."), text_normalization=False)
        torch.testing.assert_close(inputs["input_ids"], expected["input_ids"])

        with self.assertRaisesRegex(ValueError, "does not support the language 'en_us'"):
            processor(text=prompt("hello"), language="en_us")

    def test_text_normalization_needs_language_and_package(self):
        """Normalization is on by default: it needs a `language` and `zyphra_textnorm`, unless it is turned off."""
        processor = self.get_processor()
        with self.assertRaisesRegex(ValueError, "language"):
            processor(text=prompt("hello"))

        missing = {"zyphra_textnorm": (lambda: False, ZYPHRA_TEXTNORM_IMPORT_ERROR)}
        with mock.patch.dict(BACKENDS_MAPPING, missing):
            with self.assertRaisesRegex(ImportError, "pip install zyphra-textnorm"):
                processor(text=prompt("hello"), language="en")
            # turned off, the text is used as is
            inputs = processor(text=prompt("It costs $5."), text_normalization=False)
        self.assertEqual(inputs["input_ids"][0, 3:].tolist(), processor.tokenizer("It costs $5.").input_ids)

    @slow
    def test_token_layout_matches_model_config(self):
        """Checkpoint processor config token ids == model config ones."""
        processor = Zonos3MiniProcessor.from_pretrained(
            self.checkpoint,
            revision=self.revision,
            audio_tokenizer=ZacModel.from_pretrained(self.codec_checkpoint, revision=self.codec_revision),
        )
        config = AutoConfig.from_pretrained(self.checkpoint, revision=self.revision)
        for name in (
            "num_codebooks",
            "audio_stream_eos_id",
            "audio_stream_bos_id",
            "audio_token_id",
        ):
            self.assertEqual(getattr(processor, name), getattr(config, name), name)
        self.assertEqual(list(processor.condition_bucket_counts), list(config.condition_bucket_counts))
        self.assertEqual(processor.tokenizer.pad_token_id, config.pad_token_id)

    def _rows(self, processor, inputs):
        """The original's rows of the processor's `inputs` (one item)."""
        input_ids = inputs["input_ids"][0]
        is_audio = input_ids == processor.audio_token_id
        # the original pads the text column of the audio, speaker and condition rows with the audio token's id
        is_text = input_ids < AUDIO_TOKEN
        if "speaker_token_mask" in inputs:
            is_text &= ~inputs["speaker_token_mask"][0]
        rows = torch.full((len(input_ids), NUM_CODEBOOKS + 1), AUDIO_PAD)
        rows[:, -1] = torch.where(is_text, input_ids, AUDIO_TOKEN)
        rows[is_audio, :-1] = inputs["audio_input_ids"][0]
        # `generate` ends the prompt with the silence prefill
        silence_rows = torch.nn.functional.pad(silence_frames(processor), (0, 1), value=AUDIO_TOKEN)
        return torch.cat([rows, silence_rows]).tolist()

    @slow
    def test_prompt_rows_match_reference(self):
        """
        Prompt rows of the remote code of Zyphra/ZONOS3-Mini-hf@e39d30d (`build_prompt`), a released voice as reference
        codes and as speaker embedding. The original's rows hold `num_codebooks` audio columns and a text column, padded
        where a row has no audio or no text: `_rows` builds them from the tokens and the frames.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_prompt.py
        """
        with open(FIXTURES_PATH, encoding="utf-8") as f:
            expected = json.load(f)["prompt"]
        processor = Zonos3MiniProcessor.from_pretrained(
            self.checkpoint,
            revision=self.revision,
            audio_tokenizer=ZacModel.from_pretrained(self.codec_checkpoint, revision=self.codec_revision),
        )
        voice = load_file(
            hf_hub_download(self.checkpoint, f"voices/{expected['voice']}.safetensors", revision=self.revision)
        )

        reference = processor(
            text=prompt(expected["text"], voice=True),
            speaker_reference_codes=[voice["codes"]],
            return_tensors="pt",
        )
        embedding = processor(
            text=prompt(expected["text"], voice=True),
            speaker_embeddings=voice["embedding"][None],
            return_tensors="pt",
        )

        self.assertEqual(self._rows(processor, reference), expected["reference"]["input_ids"])
        self.assertEqual(self._rows(processor, embedding), expected["embedding"]["input_ids"])
        self.assertEqual(embedding["speaker_token_mask"][0].nonzero().flatten().tolist(), [0])
