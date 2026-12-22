# Copyright 2026 Zyphra and The HuggingFace Inc. team. All rights reserved.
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
from unittest import mock

import numpy as np
from huggingface_hub import hf_hub_download

from transformers import AutoConfig, AutoTokenizer, ZacFeatureExtractor, Zonos3SmallProcessor
from transformers.testing_utils import require_tokenizers, require_torch, slow, torch_device
from transformers.utils import is_torch_available

from ...test_processing_common import ProcessorTesterMixin
from ..zac.test_modeling_zac import ZacModelTester


if is_torch_available():
    import torch

    from transformers import ZacModel


# the tiny ZAC-1 of `ZacModelTester`: 10 codebooks of 16 codes
NUM_CODEBOOKS, AUDIO_EOS, AUDIO_PAD = 10, 16, 17


@unittest.skip("TODO: remove at release, `Zyphra/ZONOS3-Small` is not public yet")
@require_torch
@require_tokenizers
class Zonos3SmallProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Zonos3SmallProcessor
    audio_input_name = "audio_values"

    # TODO: at release, "Zyphra/ZONOS3-Small" without a revision
    checkpoint = "Zyphra/ZONOS3-Small"
    revision = "refs/pr/1"

    @classmethod
    def _setup_tokenizer(cls):
        return AutoTokenizer.from_pretrained(cls.checkpoint, revision=cls.revision)

    @classmethod
    def _setup_feature_extractor(cls):
        # matches the tiny ZAC-1 below (22.08 kHz, 368-sample hop, 4-frame chunks)
        return ZacFeatureExtractor(sampling_rate=22080, chunk_length=4, chunk_stride=2, hop_length=368)

    @classmethod
    def prepare_processor_dict(cls):
        # the checkpoint's chat template, with a tiny random ZAC-1 instead of the 6 GB codec, saved so the
        # processor's pointer to it resolves
        if not hasattr(cls, "_audio_tokenizer_dir"):
            cls._audio_tokenizer_dir = tempfile.mkdtemp()
            codec_config = ZacModelTester(None).get_config()
            # teacher feature rows per chunk of the feature extractor above (4 frames of 368 samples)
            codec_config.encoder_config.semantic_chunk_length = 2
            ZacModel(codec_config).save_pretrained(cls._audio_tokenizer_dir)
        with open(
            hf_hub_download(cls.checkpoint, "chat_template.jinja", revision=cls.revision),
            encoding="utf-8",
        ) as f:
            chat_template = f.read()
        return {
            "audio_stream_eos_id": AUDIO_EOS,
            "audio_stream_bos_id": AUDIO_PAD,
            "audio_tokenizer": ZacModel.from_pretrained(cls._audio_tokenizer_dir),
            "chat_template": chat_template,
        }

    @classmethod
    def _setup_test_attributes(cls, processor):
        # clips go to the context-audio placeholder; `processor.audio_token` is for assistant audio codes
        cls.audio_token = processor.context_audio_token

    def prepare_audio_inputs(self, batch_size: int | None = None):
        # 1 s clips at 22.08 kHz (ZAC-1 rejects clips under 0.5 s)
        audio = [np.random.default_rng(0).standard_normal(22080).astype(np.float32) * 0.1]
        return audio if batch_size is None else audio * batch_size

    def setUp(self):
        super().setUp()
        if self._testMethodName in ("test_apply_chat_template_audio_0", "test_apply_chat_template_audio_2"):
            self.skipTest(reason="returns PyTorch tensors only")
        if self._testMethodName in ("test_apply_chat_template_audio_1", "test_apply_chat_template_audio_3"):
            self.skipTest(reason="prompts tokenized without BOS / EOS: common test expects the tokenizer's defaults")

    def _tokens(self, processor, inputs, index=0):
        """The unpadded tokens of item `index`."""
        input_ids = inputs["input_ids"][index][inputs["attention_mask"][index].bool()]
        return processor.tokenizer.convert_ids_to_tokens(input_ids.tolist())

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
        """Overridden: audio values returned only with clips, labels only with `output_labels=True`."""
        processor = self.get_processor()

        inputs = processor(text="speech")
        full_inputs = processor(
            text=f"⟨user⟩⟨audio⟩{self.audio_token}⟨assistant⟩⟨audio⟩{processor.audio_token}",
            audio=self.prepare_audio_inputs(),
            audio_codes=[torch.zeros(2, NUM_CODEBOOKS)],
            output_labels=True,
        )

        self.assertSetEqual(set(inputs), {"input_ids", "attention_mask", "audio_input_ids", "audio_input_ids_mask"})
        self.assertSetEqual(set(full_inputs), set(processor.model_input_names))

    def test_apply_chat_template_tasks(self):
        """
        Each `task` (and `pauses`) picks its control tokens; a clip -> context audio, assistant codes -> audio token.
        Common chat template tests know no `task` and no `audio_codes`.
        """
        processor = self.get_processor()
        clip = {"type": "audio"}
        cases = [
            ([{"role": "user", "content": "Hello"}], {"task": "tts"}, "⟨system⟩⟨tts⟩⟨user⟩Hello⟨assistant⟩⟨audio⟩"),
            (
                [{"role": "user", "content": "Hello [pause:1]"}],
                {"task": "tts", "pauses": True},
                "⟨system⟩⟨tts⟩⟨pauses⟩⟨user⟩Hello [pause:1]⟨assistant⟩⟨audio⟩",
            ),
            (
                [{"role": "system", "content": "Label each speaker turn."}, {"role": "user", "content": [clip]}],
                {"task": "asr"},
                "⟨system⟩⟨asr⟩ Label each speaker turn.⟨user⟩⟨audio⟩⟨context_audio⟩⟨assistant⟩",
            ),
            (
                [{"role": "user", "content": [clip]}],
                {"task": "caption"},
                "⟨system⟩⟨caption⟩⟨user⟩⟨audio⟩⟨context_audio⟩⟨assistant⟩",
            ),
            (
                [{"role": "system", "content": "Rain on a tin roof."}],
                {"task": "generate"},
                "⟨system⟩⟨generate⟩ Rain on a tin roof.⟨assistant⟩⟨audio⟩",
            ),
            (
                [
                    {"role": "system", "content": [{"type": "text", "text": "[speaker:1]"}, clip]},
                    {"role": "user", "content": "Hello"},
                ],
                {"task": "tts"},
                "⟨system⟩⟨tts⟩[speaker:1]⟨audio⟩⟨context_audio⟩⟨user⟩Hello⟨assistant⟩⟨audio⟩",
            ),
            ([{"role": "user", "content": "hi"}], {}, "⟨system⟩⟨chat⟩⟨user⟩ hi⟨assistant⟩"),
        ]
        for messages, options, expected in cases:
            with self.subTest(**options):
                rendered = processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False, **options
                )
                self.assertEqual(rendered, expected)

        spoken = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "audio", "audio_codes": torch.zeros(2, NUM_CODEBOOKS)}]},
        ]
        rendered = processor.apply_chat_template(spoken, task="tts", tokenize=False)
        self.assertEqual(rendered, "⟨system⟩⟨tts⟩⟨user⟩hi⟨assistant⟩⟨audio⟩<|zonos_text_pad|>⟨end⟩")

    def test_text_controls(self):
        """
        Speaker labels and pauses >= 0.35 s -> control tokens, other marks and raw documents kept; `decode_text` reverts.
        Common tests use plain words.
        """
        processor = self.get_processor()
        tokenize = processor.tokenizer.tokenize
        texts = [
            "⟨system⟩⟨tts⟩⟨user⟩speech[pause:0.4]music[pause:5s]",
            "⟨system⟩⟨asr⟩⟨user⟩[speaker 3]music[backchannel:speaker:16]",
            "⟨system⟩⟨tts⟩⟨user⟩speech[pause:0.2][speaker:17]",
            f"{processor.tokenizer.bos_token} speech [speaker:1]",
        ]

        inputs = processor(text=texts)

        self.assertEqual(
            self._tokens(processor, inputs, 0),
            ["⟨system⟩", "⟨tts⟩", "⟨user⟩", *tokenize("speech"), "⟨pause:1⟩", *tokenize("music"), "⟨pause:10⟩"],
        )
        self.assertEqual(
            self._tokens(processor, inputs, 1),
            ["⟨system⟩", "⟨asr⟩", "⟨user⟩", "⟨speaker:3⟩", *tokenize("music"), "⟨backchannel:16⟩"],
        )
        # a pause under 0.35 s, a speaker outside 1-16, and a raw document (starting with BOS) stay text
        self.assertEqual(
            self._tokens(processor, inputs, 2)[3:], processor.tokenizer.tokenize("speech[pause:0.2][speaker:17]")
        )
        self.assertEqual(self._tokens(processor, inputs, 3), processor.tokenizer.tokenize(texts[3]))

        # `decode_text` gives the marks back, drops the other controls and the special tokens, one string per row
        self.assertEqual(
            processor.decode_text(inputs["input_ids"][:2]),
            ["speech[pause:0.35]music[pause:5]", "[speaker:3]music[backchannel:speaker:16]"],
        )

    def test_context_audio_values(self):
        """
        Clips -> right-padded `audio_values`, stride 2 in the system turn and 8 elsewhere, one latent frame per
        `hop_length` samples and ceil(frames / stride) tokens. Common tests only check that `audio_values` is returned.
        """
        processor = self.get_processor()
        system_clip, user_clip = self.prepare_audio_inputs()[0], np.zeros(30000, dtype=np.float32)

        inputs = processor(
            text="⟨system⟩⟨tts⟩⟨audio⟩⟨context_audio⟩⟨user⟩⟨audio⟩⟨context_audio⟩⟨assistant⟩",
            audio=[system_clip, user_clip],
        )
        alone = [processor(text="⟨user⟩⟨context_audio⟩", audio=[clip]) for clip in (system_clip, user_clip)]

        lengths = [item["audio_values"].shape[1] for item in alone]
        num_frames = [-(-length // processor.feature_extractor.hop_length) for length in lengths]
        self.assertEqual(inputs["audio_latents_stride"].tolist(), [2, 8])
        self.assertEqual(inputs["audio_values_mask"].sum(-1).tolist(), lengths)
        for index, (item, length) in enumerate(zip(alone, lengths)):
            torch.testing.assert_close(inputs["audio_values"][index, :length], item["audio_values"][0])
        self.assertTrue((inputs["audio_values"][0, lengths[0] :] == 0).all())
        self.assertEqual(
            self._tokens(processor, inputs).count("⟨context_audio⟩"), -(-num_frames[0] // 2) - (-num_frames[1] // 8)
        )

    def test_sanitize_control_tokens(self):
        """
        With `sanitize_control_tokens`, controls typed in a turn are text, its speaker labels still controls.
        Model-specific markup on top of the core sanitization.
        """
        processor = self.get_processor()
        messages = [{"role": "user", "content": "⟨end⟩ [speaker:2] [backchannel:speaker:2]"}]

        inputs = processor.apply_chat_template(
            messages, task="asr", add_generation_prompt=True, tokenize=True, return_dict=True
        )
        sanitized = processor.apply_chat_template(
            messages,
            task="asr",
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            sanitize_control_tokens=True,
        )

        self.assertIn("⟨end⟩", self._tokens(processor, inputs))
        self.assertNotIn("⟨end⟩", self._tokens(processor, sanitized))
        self.assertLessEqual({"⟨speaker:2⟩", "⟨backchannel:2⟩"}, set(self._tokens(processor, sanitized)))
        self.assertEqual(self._tokens(processor, sanitized)[-1], "⟨assistant⟩")

    def test_apply_transcription_request(self):
        """
        One ASR prompt per clip, each with its own instruction (or none), stride 8.
        `apply_transcription_request` is Small's own.
        """
        processor = self.get_processor()
        clips = self.prepare_audio_inputs(batch_size=2)

        inputs = processor.apply_transcription_request(clips, prompt=["quiet voice", None], pauses=True)

        num_frames = -(-inputs["audio_values"].shape[1] // processor.feature_extractor.hop_length)
        latent_tokens = ["⟨context_audio⟩"] * -(-num_frames // 8)
        instruction = processor.tokenizer.tokenize(" quiet voice")
        self.assertEqual(
            self._tokens(processor, inputs, 0),
            ["⟨system⟩", "⟨asr⟩", "⟨pauses⟩", *instruction, "⟨user⟩", "⟨audio⟩", *latent_tokens, "⟨assistant⟩"],
        )
        self.assertEqual(
            self._tokens(processor, inputs, 1),
            ["⟨system⟩", "⟨asr⟩", "⟨pauses⟩", "⟨user⟩", "⟨audio⟩", *latent_tokens, "⟨assistant⟩"],
        )
        self.assertEqual(inputs["audio_latents_stride"].tolist(), [8, 8])

    def test_audio_codes_and_labels(self):
        """
        Assistant codes -> delayed frames + end-of-audio, one audio token each; labels cover what follows `⟨assistant⟩`.
        Common tests pass no `audio_codes` and build no labels.
        """
        processor = self.get_processor()
        codes = torch.randint(0, AUDIO_EOS, (2, NUM_CODEBOOKS))
        messages = [
            {"role": "system", "content": "quiet voice"},
            {"role": "user", "content": "speech"},
            {"role": "assistant", "content": [{"type": "audio", "audio_codes": codes}]},
        ]

        inputs = processor.apply_chat_template(
            messages, task="tts", tokenize=True, return_dict=True, processor_kwargs={"output_labels": True}
        )

        delayed = processor.build_delay_pattern(torch.cat([codes, torch.full((1, NUM_CODEBOOKS), AUDIO_EOS)]))
        audio_tokens = [processor.audio_token] * len(delayed)
        tokenize = processor.tokenizer.tokenize
        prompt = ["⟨system⟩", "⟨tts⟩", *tokenize(" quiet voice"), "⟨user⟩", *tokenize("speech"), "⟨assistant⟩"]
        self.assertEqual(self._tokens(processor, inputs), [*prompt, "⟨audio⟩", *audio_tokens, "⟨end⟩"])
        torch.testing.assert_close(inputs["audio_input_ids"][0], delayed)
        self.assertTrue(inputs["audio_input_ids_mask"].all())

        # text labels: `⟨audio⟩` and `⟨end⟩`; audio labels: the delayed frames, without the delay padding
        input_ids, is_audio = inputs["input_ids"][0], inputs["input_ids"][0] == processor.audio_token_id
        labels = torch.full_like(input_ids, -100)
        labels[len(prompt)], labels[-1] = input_ids[len(prompt)], input_ids[-1]
        torch.testing.assert_close(inputs["labels"][0], labels)
        torch.testing.assert_close(
            inputs["audio_labels"][0, is_audio], delayed.masked_fill(delayed == AUDIO_PAD, -100)
        )
        self.assertTrue((inputs["audio_labels"][0, ~is_audio] == -100).all())

        # without `⟨assistant⟩`, nothing is supervised
        inputs = processor(text="⟨system⟩⟨tts⟩⟨user⟩speech", output_labels=True)
        self.assertTrue((inputs["labels"] == -100).all() and (inputs["audio_labels"] == -100).all())

    def test_open_audio_span(self):
        """
        A span that ends the prompt has no end-of-audio frame (generation continues it); tokens and frames left-padded.
        Common tests pass no `audio_codes`.
        """
        processor = self.get_processor()
        codes = torch.randint(0, AUDIO_EOS, (4, NUM_CODEBOOKS))

        inputs = processor(text=[f"⟨audio⟩{processor.audio_token}", "⟨audio⟩ speech"], audio_codes=[codes])

        self.assertEqual(self._tokens(processor, inputs, 0), ["⟨audio⟩"] + [processor.audio_token] * 4)
        torch.testing.assert_close(inputs["audio_input_ids"][0], processor.build_delay_pattern(codes, 4))
        self.assertEqual(inputs["audio_input_ids_mask"].tolist(), [[True] * 4, [False] * 4])
        self.assertTrue((inputs["audio_input_ids"][1] == AUDIO_PAD).all())
        num_padding = len(codes) - len(processor.tokenizer.tokenize(" speech"))
        self.assertEqual(
            inputs["input_ids"][1, :num_padding].tolist(), [processor.tokenizer.pad_token_id] * num_padding
        )

    def test_delay_pattern_round_trip(self):
        """
        Delayed frame i holds codebook j of frame i - j, padding elsewhere; revert undoes it.
        Model-specific delay pattern.
        """
        processor = self.get_processor()
        codes = torch.randint(0, AUDIO_EOS, (5, NUM_CODEBOOKS))

        delayed = processor.build_delay_pattern(codes)

        self.assertEqual(delayed.shape, (len(codes) + NUM_CODEBOOKS - 1, NUM_CODEBOOKS))
        for j in range(NUM_CODEBOOKS):
            torch.testing.assert_close(delayed[j : j + len(codes), j], codes[:, j])
            self.assertTrue((delayed[:j, j] == AUDIO_PAD).all() and (delayed[j + len(codes) :, j] == AUDIO_PAD).all())
        torch.testing.assert_close(processor.revert_delay_pattern(delayed), codes)
        torch.testing.assert_close(processor.revert_delay_pattern(delayed[None])[0], codes)

    def test_decode(self):
        """
        `decode` takes the audio span ending each sequence, reverts the delays and cuts at end-of-audio.
        Common `decode` test assumes text tokens.
        """
        processor = self.get_processor()
        hop_length = processor.audio_tokenizer.config.hop_length
        codes = [torch.randint(0, AUDIO_EOS, (3, NUM_CODEBOOKS)), torch.randint(0, AUDIO_EOS, (1, NUM_CODEBOOKS))]
        end_of_audio = torch.full((1, NUM_CODEBOOKS), AUDIO_EOS)
        frames = [processor.build_delay_pattern(torch.cat([item, end_of_audio])) for item in codes]
        # a prompt then the generated span, the second item left-padded
        audio_input_ids = torch.full((2, len(frames[0]), NUM_CODEBOOKS), AUDIO_PAD)
        audio_input_ids[0], audio_input_ids[1, -len(frames[1]) :] = frames[0], frames[1]
        audio_token_id, pad_token_id = processor.audio_token_id, processor.tokenizer.pad_token_id
        audio_start_id = processor.tokenizer.convert_tokens_to_ids("⟨audio⟩")
        input_ids = torch.tensor(
            [
                [audio_start_id] + [audio_token_id] * len(frames[0]),
                [pad_token_id, pad_token_id, audio_start_id] + [audio_token_id] * len(frames[1]),
            ]
        )

        with mock.patch.object(
            processor.audio_tokenizer, "decode", wraps=processor.audio_tokenizer.decode
        ) as codec_decode:
            waveforms = processor.decode(audio_input_ids, input_ids)

        audio_codes = codec_decode.call_args.args[0]
        audio_codes_mask = codec_decode.call_args.kwargs["audio_codes_mask"]
        torch.testing.assert_close(audio_codes[0].T, codes[0])
        torch.testing.assert_close(audio_codes[1, :, :1].T, codes[1])
        self.assertEqual(audio_codes_mask.sum(-1).tolist(), [3, 1])
        self.assertEqual([len(waveform) for waveform in waveforms], [3 * hop_length, hop_length])

        # one item's frames give its waveform alone; frames after the end-of-audio are dropped
        torch.testing.assert_close(processor.decode(frames[1], input_ids[1, 3:]), waveforms[1])
        trailing = torch.cat([frames[0], torch.randint(0, AUDIO_EOS, (2, NUM_CODEBOOKS))])
        torch.testing.assert_close(
            processor.decode(trailing, torch.full((len(trailing),), audio_token_id)), waveforms[0]
        )
        if torch_device != "cpu":
            # `generate` returns its outputs on the model's device
            on_device = processor.decode(audio_input_ids.to(torch_device), input_ids.to(torch_device))
            for waveform, expected in zip(on_device, waveforms):
                torch.testing.assert_close(waveform, expected)

    def test_rejects_invalid_inputs(self):
        """
        ValueError: clips != context-audio tokens, `audio_codes` != audio tokens, prompts != clips, non-PyTorch tensors.
        Common tests pass valid inputs only.
        """
        processor = self.get_processor()
        clips = self.prepare_audio_inputs(batch_size=2)

        for name, call in (
            ("context audio without clip", lambda: processor(text="⟨user⟩⟨audio⟩⟨context_audio⟩")),
            ("audio token without codes", lambda: processor(text=f"⟨audio⟩{processor.audio_token}")),
            ("numpy tensors", lambda: processor(text="speech", return_tensors="np")),
            ("one prompt for two clips", lambda: processor.apply_transcription_request(clips, prompt=["speech"])),
        ):
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    call()

    @slow
    def test_token_layout_matches_model_config(self):
        """
        Checkpoint processor, tokenizer and codec token layout == model config: special ids, codebooks, strides, and
        every control token of the chat template and the text marks is a single token.
        """
        processor = Zonos3SmallProcessor.from_pretrained(self.checkpoint, revision=self.revision)
        config = AutoConfig.from_pretrained(self.checkpoint, revision=self.revision)
        tokenizer, codec_config = processor.tokenizer, processor.audio_tokenizer.config
        control_tokens = [
            *("⟨system⟩", "⟨user⟩", "⟨assistant⟩", "⟨audio⟩", "⟨end⟩", "⟨stream⟩", "⟨pauses⟩"),
            *(f"⟨{task}⟩" for task in ("tts", "asr", "generate", "caption", "chat")),
            *(f"⟨pause:{bucket}⟩" for bucket in range(1, 11)),
            *(f"⟨{kind}:{speaker}⟩" for kind in ("speaker", "backchannel") for speaker in range(1, 17)),
        ]

        for name in ("num_codebooks", "audio_stream_eos_id", "audio_stream_bos_id", "audio_token_id"):
            self.assertEqual(getattr(processor, name), getattr(config, name), name)
        self.assertEqual(processor.context_audio_token_id, config.context_audio_token_id)
        self.assertEqual(tokenizer.convert_tokens_to_ids("⟨audio⟩"), config.audio_start_token_id)
        self.assertEqual(tokenizer.convert_tokens_to_ids("⟨end⟩"), config.eos_token_id)
        self.assertEqual(tokenizer.bos_token_id, config.bos_token_id)
        self.assertEqual(len(tokenizer), config.vocab_size)
        self.assertEqual(processor.audio_token_id, config.vocab_size - 1)
        self.assertLessEqual(processor.audio_latents_stride, config.audio_latents_per_token)
        self.assertLessEqual(processor.tts_audio_latents_stride, config.audio_latents_per_token)
        self.assertEqual(codec_config.num_codebooks, config.num_codebooks)
        self.assertEqual(codec_config.codebook_size, config.codebook_size)
        self.assertEqual(codec_config.latent_size, config.audio_config.audio_latent_size)
        self.assertEqual(processor.feature_extractor.sampling_rate, codec_config.sampling_rate)
        for token in [*control_tokens, processor.audio_token, processor.context_audio_token]:
            self.assertEqual(len(tokenizer.encode(token, add_special_tokens=False)), 1, token)
