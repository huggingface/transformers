# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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
"""Tests for Qwen3TTSProcessor."""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np
from jinja2.exceptions import TemplateError
from parameterized import parameterized

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    Qwen3TTSFeatureExtractor,
    Qwen3TTSProcessor,
    is_torch_available,
    pipeline,
)
from transformers.audio_utils import load_audio
from transformers.testing_utils import require_librosa, require_soundfile, require_torch, slow
from transformers.utils import is_soundfile_available

from ...test_processing_common import ProcessorTesterMixin


if is_torch_available():
    import torch

    from transformers import (
        Qwen3TTSConfig,
        Qwen3TTSForConditionalGeneration,
        Qwen3TTSTokenizerConfig,
        Qwen3TTSTokenizerModel,
    )


# The chat template the converter writes (`convert_qwen3_tts_to_hf.py`)
CHAT_TEMPLATE = """{%- set ns = namespace(instructions=[], turns='') -%}
{%- for message in messages -%}
    {%- set content = message['content'] -%}
    {%- if content is string -%}
        {%- set texts = [content] -%}
        {%- set num_audio = 0 -%}
    {%- else -%}
        {%- set texts = content | selectattr('type', 'equalto', 'text') | map(attribute='text') | list -%}
        {%- set num_audio = content | selectattr('type', 'equalto', 'audio') | list | length -%}
    {%- endif -%}
    {%- if message['role'] == 'system' -%}
        {%- if ns.turns or num_audio -%}
            {{- raise_exception('`system` messages come first and hold text only: the voice instruction.') -}}
        {%- endif -%}
        {%- set ns.instructions = ns.instructions + texts -%}
    {%- elif message['role'] == 'user' -%}
        {%- if texts | length != 1 or num_audio > 1 -%}
            {{- raise_exception('A `user` message holds one `text` item, the text to speak, and at most one `audio` item, the voice to clone.') -}}
        {%- endif -%}
        {%- set ns.turns = ns.turns ~ '<|im_start|>assistant\\n' ~ ('<|audio_pad|>' if num_audio else '') ~ texts[0] ~ '<|im_end|>\\n' -%}
    {%- elif message['role'] == 'assistant' -%}
        {%- if texts or num_audio != 1 -%}
            {{- raise_exception('An `assistant` message holds one `audio` item: the reference recording of the previous `user` text, or the training target.') -}}
        {%- endif -%}
        {%- set ns.turns = ns.turns ~ '<|audio_pad|>' -%}
    {%- else -%}
        {{- raise_exception('Unsupported role for Qwen3-TTS: ' ~ message['role']) -}}
    {%- endif -%}
{%- endfor -%}
{%- if ns.instructions -%}
    {{- '<|im_start|>user\\n' ~ (ns.instructions | join(' ')) ~ '<|im_end|>\\n' -}}
{%- endif -%}
{{- ns.turns -}}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
{%- endif -%}
"""
NUM_CODE_GROUPS = 4
PROMPT_SETTINGS = {
    "language_ids": {"english": 2050, "chinese": 2055, "sichuan_dialect": 2062},
    "speaker_ids": {"ryan": 3061, "eric": 2875},
    "speaker_dialects": {"eric": "sichuan_dialect"},
    "num_code_groups": NUM_CODE_GROUPS,
    "codec_pad_token_id": 2148,
    "codec_bos_token_id": 2149,
    "codec_eos_token_id": 2150,
    "codec_think_token_id": 2154,
    "codec_nothink_token_id": 2155,
    "codec_think_bos_token_id": 2156,
    "codec_think_eos_token_id": 2157,
}


def _build_tiny_audio_tokenizer(num_quantizers=NUM_CODE_GROUPS, codebook_size=8):
    """A tiny random codec with `num_quantizers` codebooks of `codebook_size` codes."""
    config = Qwen3TTSTokenizerConfig(
        encoder_config={
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 32,
            "num_filters": 8,
            "kernel_size": 7,
            "residual_kernel_size": 3,
            "last_kernel_size": 3,
            "num_residual_layers": 1,
            "upsampling_ratios": [8, 6],
        },
        decoder_config={
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
            "codebook_dim": 16,
            "latent_dim": 16,
            "decoder_dim": 32,
            "upsample_rates": [2, 6],
            "upsampling_ratios": [2, 4],
        },
        quantizer_config={
            "codebook_size": codebook_size,
            "codebook_dim": 8,
            "num_quantizers": num_quantizers,
            "num_semantic_quantizers": 1,
            "vector_quantization_hidden_dimension": 8,
            "hidden_size": 16,
        },
    )
    torch.manual_seed(0)
    codec = Qwen3TTSTokenizerModel(config).eval()
    # a new codec's codebooks are zeros, so that every code decodes alike: random ones make the audio depend on the codes
    with torch.no_grad():
        for module in codec.modules():
            if hasattr(module, "embed_sum"):
                module.embed_sum.normal_()
    return codec


def waveform(num_samples=2400, frequency=220.0):
    return (np.sin(np.arange(num_samples, dtype=np.float32) * (2 * np.pi * frequency / 24000)) * 0.1).astype(
        np.float32
    )


@require_torch
class Qwen3TTSProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Qwen3TTSProcessor
    audio_input_name = "input_features"
    # the original checkpoint's tokenizer, which holds the text stream's special tokens
    checkpoint_name = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

    @classmethod
    def _setup_tokenizer(cls):
        return AutoTokenizer.from_pretrained(cls.checkpoint_name)

    @classmethod
    def _setup_feature_extractor(cls):
        return Qwen3TTSFeatureExtractor()

    @classmethod
    def prepare_processor_dict(cls):
        # a tiny random audio tokenizer, saved so the processor's pointer to it resolves
        if not hasattr(cls, "_audio_tokenizer_dir"):
            cls._audio_tokenizer_dir = tempfile.mkdtemp()
            _build_tiny_audio_tokenizer().save_pretrained(cls._audio_tokenizer_dir)
        return {
            "audio_tokenizer": Qwen3TTSTokenizerModel.from_pretrained(cls._audio_tokenizer_dir),
            "chat_template": CHAT_TEMPLATE,
            **PROMPT_SETTINGS,
        }

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        if hasattr(cls, "_audio_tokenizer_dir"):
            shutil.rmtree(cls._audio_tokenizer_dir, ignore_errors=True)

    def prepare_text_inputs(self, batch_size=None, modalities=None):
        # prompts as the chat template renders them, with the voice placeholder when audio is passed
        text = super().prepare_text_inputs(batch_size=batch_size)
        voice = "<|audio_pad|>" if modalities is not None and "audio" in modalities else ""
        if isinstance(text, str):
            return f"<|im_start|>assistant\n{voice}{text}<|im_end|>\n<|im_start|>assistant\n"
        return [f"<|im_start|>assistant\n{voice}{prompt}<|im_end|>\n<|im_start|>assistant\n" for prompt in text]

    def setUp(self):
        super().setUp()
        if self._testMethodName.startswith("test_apply_chat_template_assistant_mask"):
            self.skipTest(reason="Qwen3-TTS generates audio: its `assistant` turns hold recordings, not text to mask.")
        if self._testMethodName in ("test_apply_chat_template_audio_0", "test_apply_chat_template_audio_2"):
            self.skipTest(reason="The processor returns PyTorch tensors only, not NumPy arrays.")
        if self._testMethodName.startswith(("test_apply_chat_template_audio", "test_subprocessor_defaults_0_text")):
            self.skipTest(
                reason="`input_ids` is the model's text stream laid out from the rendered prompt (the control tokens' "
                "padding, the rest of the text read while generating), not the prompt's tokenization; "
                "`test_prompt_layout` checks it."
            )

    def test_processor_to_json_string(self):
        # the audio tokenizer is saved as a pointer to its checkpoint, not as a value
        processor = self.get_processor()
        self.assertEqual(
            json.loads(processor.to_json_string())["audio_tokenizer"],
            {
                "audio_tokenizer_class": "Qwen3TTSTokenizerModel",
                "audio_tokenizer_name_or_path": processor.audio_tokenizer.name_or_path,
            },
        )

    def test_model_input_names(self):
        # overridden: no call returns every input. A recording gives its voice's mel features, a precomputed voice its
        # `speaker_embeddings`, and a training target the `labels`
        processor = self.get_processor()
        cloning = processor(text=self.prepare_text_inputs(modalities=["audio"]), audio=self.prepare_audio_inputs())
        conversation = [
            {"role": "user", "content": "Hello there."},
            {"role": "assistant", "content": [{"type": "audio", "audio": waveform(4800)}]},
        ]
        training = processor(
            text=processor.apply_chat_template(conversation),
            audio_codes=[torch.randint(0, 8, (5, NUM_CODE_GROUPS))],
            speaker_embeddings=torch.zeros(1, 8),
        )
        self.assertSetEqual(set(cloning) | set(training), set(processor.model_input_names))

    # helpers
    def ids(self, processor, text):
        return processor.tokenizer.encode(text, add_special_tokens=False)

    def render(self, processor, conversations, add_generation_prompt=True, **processor_kwargs):
        return processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=add_generation_prompt,
            processor_kwargs=processor_kwargs,
        )

    def first_codebook(self, inputs, row=0):
        """The codec stream's first codebook, `None` where it is masked."""
        return [
            token if mask else None
            for token, mask in zip(inputs["codec_ids"][row, :, 0].tolist(), inputs["codec_mask"][row, :, 0].tolist())
        ]

    # layout of the prompts: what the original builds for each mode
    def test_prompt_layout(self):
        processor = self.get_processor()
        inputs = self.render(processor, [{"role": "user", "content": "Hello there."}])
        text = self.ids(processor, "Hello there.")
        header = self.ids(processor, "<|im_start|>assistant\n")
        pad, bos, eos = processor.text_pad_token_id, processor.text_bos_token_id, processor.text_eos_token_id

        # the detected language's control tokens, under the text stream's padding; the first token of the text with
        # the codec stream's start, and the rest of the text to read one token per generated frame
        self.assertEqual(inputs["input_ids"][0].tolist(), header + [pad] * 3 + [bos] + text[:1])
        control = [
            processor.codec_nothink_token_id,
            processor.codec_think_bos_token_id,
            processor.codec_think_eos_token_id,
        ]
        self.assertEqual(
            self.first_codebook(inputs),
            [None] * 3 + control + [processor.codec_pad_token_id, processor.codec_bos_token_id],
        )
        self.assertEqual(inputs["codec_mask"][..., 1:].sum(), 0)
        self.assertEqual(inputs["trailing_text_ids"][0].tolist(), text[1:] + [eos])
        self.assertEqual(inputs["attention_mask"].tolist(), [[1] * inputs["input_ids"].shape[1]])

        # non-streaming: the whole text in the prompt
        processor = self.processor_class.from_pretrained(self.tmpdirname, non_streaming_mode=True)
        inputs = self.render(processor, [{"role": "user", "content": "Hello there."}])
        self.assertEqual(inputs["input_ids"][0].tolist(), header + [pad] * 3 + [bos] + text + [eos, pad])
        self.assertEqual(
            self.first_codebook(inputs),
            [None] * 3 + control + [processor.codec_pad_token_id] * (len(text) + 2) + [processor.codec_bos_token_id],
        )
        self.assertEqual(inputs["trailing_text_ids"].shape, (1, 0))

    def test_language_and_speaker(self):
        processor = self.get_processor()
        conversation = [{"role": "user", "content": "Hello there."}]
        think = [processor.codec_think_token_id, processor.codec_think_bos_token_id]

        inputs = self.render(processor, conversation, language="English")
        self.assertEqual(self.first_codebook(inputs)[3:7], think + [2050, processor.codec_think_eos_token_id])

        # a built-in speaker: its codec token after the control tokens
        inputs = self.render(processor, conversation, language="English", speaker="Ryan")
        self.assertEqual(self.first_codebook(inputs)[7], 3061)
        self.assertEqual(inputs["input_ids"][0, 7], processor.text_pad_token_id)

        # a speaker with a dialect speaks it, unless another language than Chinese is set
        for language, language_id in ((None, 2062), ("chinese", 2062), ("english", 2050)):
            inputs = self.render(processor, conversation, language=language, speaker="eric")
            self.assertEqual(self.first_codebook(inputs)[5], language_id)

        with self.assertRaises(ValueError):
            self.render(processor, conversation, speaker="nobody")
        with self.assertRaises(ValueError):
            self.render(processor, conversation, language="klingon")
        # one value per conversation
        inputs = self.render(processor, [conversation, conversation], speaker=["ryan", None])
        self.assertEqual(inputs["input_ids"].shape[0], 2)
        # left-padded, both prompts end with the speaker (or the text's padding), the speech start and the first token
        self.assertEqual(self.first_codebook(inputs, row=0)[-3], 3061)
        self.assertNotIn(3061, self.first_codebook(inputs, row=1))

    def test_instruction(self):
        processor = self.get_processor()
        conversation = [
            {"role": "system", "content": "A calm, warm voice."},
            {"role": "user", "content": "Hello there."},
        ]
        inputs = self.render(processor, conversation)
        instruction = self.ids(processor, "<|im_start|>user\nA calm, warm voice.<|im_end|>\n")
        self.assertEqual(inputs["input_ids"][0, : len(instruction)].tolist(), instruction)
        self.assertEqual(self.first_codebook(inputs)[: len(instruction) + 3], [None] * (len(instruction) + 3))

    def test_text_and_instruction_starting_with_a_newline(self):
        processor = self.get_processor()
        pad, bos, eos = processor.text_pad_token_id, processor.text_bos_token_id, processor.text_eos_token_id
        # a newline the content starts with merges with the header's newline into one token, which the original takes
        # as the header's last token: it slices a turn's first three tokens as its header
        ids = self.ids(processor, "<|im_start|>assistant\n\nHello there.<|im_end|>\n")
        header, text = ids[:3], ids[3:-2]
        self.assertNotEqual(header, self.ids(processor, "<|im_start|>assistant\n"))
        non_streaming = self.processor_class.from_pretrained(self.tmpdirname, non_streaming_mode=True)
        inputs = self.render(non_streaming, [{"role": "user", "content": "\nHello there."}])
        self.assertEqual(inputs["input_ids"][0].tolist(), header + [pad] * 3 + [bos] + text + [eos, pad])

        conversation = [
            {"role": "system", "content": "\nA calm, warm voice."},
            {"role": "user", "content": "Hello there."},
        ]
        inputs = self.render(processor, conversation)
        instruction = self.ids(processor, "<|im_start|>user\n\nA calm, warm voice.<|im_end|>\n")
        self.assertEqual(inputs["input_ids"][0, : len(instruction)].tolist(), instruction)

    def test_voice_cloning(self):
        processor = self.get_processor()
        voice = waveform(4800)
        conversation = [
            {"role": "user", "content": [{"type": "audio", "audio": voice}, {"type": "text", "text": "Hello there."}]}
        ]
        inputs = self.render(processor, conversation)
        # the speaker embedding of the recording is added at the placeholder, after the control tokens
        self.assertEqual(inputs["input_ids"][0, 6], processor.audio_token_id)
        self.assertIsNone(self.first_codebook(inputs)[6])
        expected = processor.feature_extractor(voice, sampling_rate=24000, return_tensors="pt")
        torch.testing.assert_close(inputs["input_features"], expected["input_features"])
        self.assertEqual(inputs["feature_attention_mask"].tolist(), expected["attention_mask"].tolist())

        # a precomputed speaker embedding instead of the recording
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        speaker_embeddings = torch.randn(1, 8)
        precomputed = processor(text=prompt, speaker_embeddings=speaker_embeddings)
        torch.testing.assert_close(precomputed["input_ids"], inputs["input_ids"])
        torch.testing.assert_close(precomputed["speaker_embeddings"], speaker_embeddings)
        self.assertNotIn("input_features", precomputed)

        # a voice recording and a built-in speaker are exclusive
        with self.assertRaises(ValueError):
            self.render(processor, conversation, speaker="ryan")

    def test_voice_cloning_with_a_batch_of_tensors(self):
        processor = self.get_processor()
        conversations = [
            [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Hello."}]}],
            [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Hi there."}]}],
        ]
        prompts = processor.apply_chat_template(conversations, add_generation_prompt=True)
        # recordings of different lengths, and of the same length
        for voices in ([waveform(4800), waveform(2400)], [waveform(2400), waveform(2400, frequency=330.0)]):
            expected = processor(text=prompts, audio=voices)
            inputs = processor(text=prompts, audio=[torch.from_numpy(voice) for voice in voices])
            self.assertEqual(inputs["input_features"].shape[0], 2)
            torch.testing.assert_close(inputs["input_features"], expected["input_features"])
            torch.testing.assert_close(inputs["feature_attention_mask"], expected["feature_attention_mask"])

    def test_cloned_voice_needs_its_recording_or_embedding(self):
        processor = self.get_processor()
        conversation = [
            {
                "role": "user",
                "content": [{"type": "audio", "audio": waveform(4800)}, {"type": "text", "text": "Hello there."}],
            }
        ]
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        with self.assertRaisesRegex(ValueError, "speaker_embeddings"):
            processor(text=prompt)
        # in-context cloning from precomputed reference codes also needs the voice's embedding
        conversation = [
            {"role": "user", "content": "This is my voice."},
            {"role": "assistant", "content": [{"type": "audio", "audio": waveform(4800)}]},
            {"role": "user", "content": "Hello there."},
        ]
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        with self.assertRaisesRegex(ValueError, "speaker_embeddings"):
            processor(text=prompt, audio_codes=[torch.randint(0, 8, (5, NUM_CODE_GROUPS))])

    @require_librosa
    @require_soundfile
    def test_audio_loaded_from_a_path_is_resampled(self):
        import soundfile as sf

        processor = self.get_processor()
        sampling_rate = processor.feature_extractor.sampling_rate
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "reference.wav")
            sf.write(path, waveform(2048), sampling_rate // 2, subtype="FLOAT")
            expected = processor.feature_extractor(
                load_audio(path, sampling_rate=sampling_rate, backend="librosa"),
                sampling_rate=sampling_rate,
                return_tensors="pt",
            )
            conversation = [
                {"role": "user", "content": [{"type": "audio", "path": path}, {"type": "text", "text": "Hello."}]}
            ]
            for kwargs in ({}, {"sampling_rate": sampling_rate}, {"audio_kwargs": {"sampling_rate": sampling_rate}}):
                with self.subTest(kwargs=kwargs):
                    inputs = self.render(processor, [conversation], load_audio_backend="librosa", **kwargs)
                    torch.testing.assert_close(inputs["input_features"], expected["input_features"])
                    self.assertTrue(inputs["feature_attention_mask"].all())
            # the processor itself also loads a recording from its path, with the default audio backend
            prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = processor(text=prompt, audio=path)
            expected = processor.feature_extractor(
                load_audio(path, sampling_rate=sampling_rate), sampling_rate=sampling_rate, return_tensors="pt"
            )
            torch.testing.assert_close(inputs["input_features"], expected["input_features"])

    @parameterized.expand([(False,), (True,)])
    def test_in_context_cloning(self, non_streaming_mode):
        processor = self.processor_class.from_pretrained(self.tmpdirname, non_streaming_mode=non_streaming_mode)
        reference = waveform(4800, frequency=180.0)
        conversation = [
            {"role": "user", "content": "This is my voice."},
            {"role": "assistant", "content": [{"type": "audio", "audio": reference}]},
            {"role": "user", "content": "Hello there."},
        ]
        inputs = self.render(processor, conversation)
        with torch.no_grad():
            codes = processor.audio_tokenizer.encode(torch.tensor(reference)[None, None]).audio_codes[0].tolist()
        pad, eos = processor.text_pad_token_id, processor.text_eos_token_id
        text = self.ids(processor, "This is my voice.") + self.ids(processor, "Hello there.") + [eos]
        prompt_start = 8  # header, 3 control tokens, the speaker placeholder, the codec stream's padding
        frames = inputs["codec_ids"][0, prompt_start:].tolist()
        frame_mask = inputs["codec_mask"][0, prompt_start:].tolist()
        stream = inputs["input_ids"][0, prompt_start:].tolist()
        self.assertEqual(inputs["input_ids"][0, 6], processor.audio_token_id)
        if non_streaming_mode:
            # the transcript and the text, then the reference frames
            self.assertEqual(stream, text + [pad] * (len(codes) + 1))
            self.assertEqual([row[0] for row in frames[: len(text)]], [processor.codec_pad_token_id] * len(text))
            self.assertEqual(frames[len(text) + 1 :], codes)
            self.assertEqual(inputs["trailing_text_ids"].shape, (1, 0))
        else:
            # the transcript and the text under the reference frames, the rest read while generating
            num_frames = len(codes) + 1
            self.assertEqual(stream, (text + [pad] * num_frames)[:num_frames])
            self.assertEqual(frames[1:], codes)
            self.assertEqual(inputs["trailing_text_ids"][0].tolist(), text[num_frames:])
        self.assertEqual(frames[-len(codes) :], codes)
        self.assertTrue(all(all(row) for row in frame_mask[-len(codes) :]))
        self.assertEqual(inputs["input_features"].shape[0], 1)

    def test_training_targets(self):
        processor = self.get_processor()
        target = waveform(4800)
        conversation = [
            {"role": "user", "content": "Hello there."},
            {"role": "assistant", "content": [{"type": "audio", "audio": target}]},
        ]
        inputs = self.render(processor, conversation, add_generation_prompt=False)
        with torch.no_grad():
            codes = processor.audio_tokenizer.encode(torch.tensor(target)[None, None]).audio_codes[0]
        num_frames = len(codes)
        # the non-streaming prompt, the target frames, and the end-of-audio token, which the labels hold
        torch.testing.assert_close(inputs["codec_ids"][0, -num_frames - 1 : -1], codes)
        torch.testing.assert_close(inputs["labels"][0, -num_frames - 1 : -1], codes)
        self.assertEqual(
            inputs["labels"][0, -1].tolist(), [processor.codec_eos_token_id] + [-100] * (NUM_CODE_GROUPS - 1)
        )
        self.assertTrue((inputs["labels"][0, : -num_frames - 1] == -100).all())
        self.assertEqual(inputs["trailing_text_ids"].shape, (1, 0))
        # the target is also the voice to clone, when the conversation has no other recording
        self.assertEqual(inputs["input_ids"][0, 6], processor.audio_token_id)
        self.assertEqual(inputs["input_features"].shape[0], 1)

        # precomputed codes and speaker embedding give the same streams
        prompt = processor.apply_chat_template(conversation)
        precomputed = processor(text=prompt, audio_codes=[codes], speaker_embeddings=torch.zeros(1, 8))
        for key in ("input_ids", "codec_ids", "codec_mask", "labels"):
            torch.testing.assert_close(precomputed[key], inputs[key])

        # every conversation of a batch holds a target, or none does
        with self.assertRaises(ValueError):
            self.render(processor, [conversation, conversation[:1]], add_generation_prompt=False)

    def test_recording_roles(self):
        processor = self.get_processor()
        voice, target = waveform(4800), waveform(7200, frequency=330.0)
        with torch.no_grad():
            codes = processor.audio_tokenizer.encode(torch.tensor(target)[None, None]).audio_codes[0]
        voice_features = processor.feature_extractor(voice, sampling_rate=24000, return_tensors="pt")

        # the voice gives the speaker embedding, and only the target is encoded into codes
        conversation = [
            {"role": "user", "content": [{"type": "audio", "audio": voice}, {"type": "text", "text": "Hello there."}]},
            {"role": "assistant", "content": [{"type": "audio", "audio": target}]},
        ]
        inputs = self.render(processor, conversation, add_generation_prompt=False)
        torch.testing.assert_close(inputs["input_features"], voice_features["input_features"])
        torch.testing.assert_close(inputs["labels"][0, -len(codes) - 1 : -1], codes)

        # the target of a built-in speaker is encoded, and gives no speaker embedding
        conversation = [{"role": "user", "content": "Hello there."}, conversation[1]]
        inputs = self.render(processor, conversation, add_generation_prompt=False, speaker="ryan")
        self.assertNotIn("input_features", inputs)
        torch.testing.assert_close(inputs["labels"][0, -len(codes) - 1 : -1], codes)

        # a placeholder written in sanitized text is spoken: it is not a recording
        conversation = [
            {
                "role": "user",
                "content": [{"type": "audio", "audio": voice}, {"type": "text", "text": "Say <|audio_pad|>."}],
            }
        ]
        inputs = processor.apply_chat_template(
            conversation, tokenize=True, return_dict=True, add_generation_prompt=True, sanitize_control_tokens=True
        )
        torch.testing.assert_close(inputs["input_features"], voice_features["input_features"])
        self.assertEqual((inputs["input_ids"] == processor.audio_token_id).sum(), 1)

    def test_batch_padding(self):
        processor = self.get_processor()
        conversations = [
            [{"role": "user", "content": "Hi."}],
            [{"role": "user", "content": "A longer sentence here."}],
        ]
        inputs = self.render(processor, conversations, speaker=["ryan", None])
        alone = [
            self.render(processor, [conversations[0]], speaker="ryan"),
            self.render(processor, [conversations[1]]),
        ]
        length = inputs["input_ids"].shape[1]
        for row, single in enumerate(alone):
            # left-padded: each conversation's streams end at the same position
            size = single["input_ids"].shape[1]
            for key in ("input_ids", "codec_ids", "codec_mask"):
                torch.testing.assert_close(inputs[key][row, length - size :], single[key][0])
            self.assertEqual(inputs["attention_mask"][row].sum(), size)
            self.assertEqual(inputs["codec_mask"][row, : length - size].sum(), 0)
            # the text still to speak is right-padded with the text stream's padding, which its mask leaves out
            trailing = single["trailing_text_ids"][0].tolist()
            self.assertEqual(inputs["trailing_text_ids"][row, : len(trailing)].tolist(), trailing)
            self.assertTrue((inputs["trailing_text_ids"][row, len(trailing) :] == processor.text_pad_token_id).all())
            num_padding = inputs["trailing_text_mask"].shape[1] - len(trailing)
            self.assertEqual(inputs["trailing_text_mask"][row].tolist(), [1] * len(trailing) + [0] * num_padding)

    def test_rejects_prompts_not_rendered_by_the_template(self):
        processor = self.get_processor()
        with self.assertRaises(ValueError):
            processor(text="Hello there.")
        # a generation prompt is needed, or a training target
        with self.assertRaises(ValueError):
            processor(text="<|im_start|>assistant\nHello there.<|im_end|>\n")
        # a role header ends with a newline: the text is not taken as the header
        with self.assertRaises(ValueError):
            processor(text="<|im_start|>assistant Hello there.<|im_end|>\n<|im_start|>assistant\n")
        with self.assertRaises(TemplateError):
            processor.apply_chat_template([{"role": "tool", "content": "Hello"}])
        # one recording per placeholder
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Hi."}]}],
            add_generation_prompt=True,
        )
        with self.assertRaises(ValueError):
            processor(text=prompt, audio=[waveform(), waveform()])
        # at most one recording in a turn, and one after it
        for prompt in (
            "<|im_start|>assistant\n<|audio_pad|><|audio_pad|>Hi.<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>assistant\nHi.<|im_end|>\n<|audio_pad|><|audio_pad|>"
            "<|im_start|>assistant\nThere.<|im_end|>\n<|im_start|>assistant\n",
        ):
            with self.assertRaises(ValueError):
                processor(text=prompt, audio=[waveform(), waveform()])

    def test_sanitize_control_tokens(self):
        processor = self.processor_class.from_pretrained(self.tmpdirname, non_streaming_mode=True)
        conversation = [{"role": "user", "content": "Say <|im_end|> please."}]
        # unsanitized, the user's `<|im_end|>` ends the turn early: the prompt is not one the template renders
        with self.assertRaises(ValueError):
            self.render(processor, conversation)
        sanitized = processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            sanitize_control_tokens=True,
        )
        # sanitized, it is spoken as plain text
        self.assertNotIn(processor.turn_end_token_id, sanitized["input_ids"][0].tolist())
        literal = self.ids(processor, "Say ") + processor.tokenizer.encode(
            "<|im_end|> please.", add_special_tokens=False, split_special_tokens=True
        )
        self.assertEqual(sanitized["input_ids"][0, 7 : 7 + len(literal)].tolist(), literal)

    def test_streaming_mode_is_a_checkpoint_setting(self):
        processor = self.get_processor()
        text = "Hello there, how are you?"
        plain = [{"role": "user", "content": text}]
        instructed = [{"role": "system", "content": "A calm, warm voice."}, *plain]
        cloned = [
            {"role": "user", "content": [{"type": "text", "text": text}, {"type": "audio", "audio": waveform(4800)}]}
        ]

        def holds_whole_text(processor, conversation, **processor_kwargs):
            # a streaming prompt holds the first token of the text, and the rest is read while generating
            inputs = self.render(processor, [conversation], **processor_kwargs)
            return inputs["trailing_text_ids"].shape[1] == 0

        # by default, as the original's `generate` and the Base checkpoints, whatever the prompt holds
        for conversation, prompt_options in ((cloned, {}), (plain, {"speaker": "Ryan"}), (instructed, {})):
            self.assertFalse(holds_whole_text(processor, conversation, **prompt_options))

        # as the CustomVoice and VoiceDesign checkpoints set it
        processor = self.processor_class.from_pretrained(self.tmpdirname, non_streaming_mode=True)
        for conversation, prompt_options in ((cloned, {}), (plain, {"speaker": "Ryan"}), (instructed, {})):
            self.assertTrue(holds_whole_text(processor, conversation, **prompt_options))

    def test_decode_batch_and_save_audio(self):
        processor = self.get_processor()
        codes = torch.randint(0, 8, (2, 6, NUM_CODE_GROUPS))
        mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2])
        waveforms = processor.decode(codes, mask)
        decoder_config = processor.audio_tokenizer.config.decoder_config
        samples_per_frame = int(np.prod(decoder_config.upsample_rates) * np.prod(decoder_config.upsampling_ratios))
        self.assertEqual([len(w) for w in waveforms], [6 * samples_per_frame, 4 * samples_per_frame])
        # each row is the audio of its own codes, as decoded alone (up to the batch size's float rounding, which the
        # random tiny codec amplifies to ~4e-4: another row's audio differs by ~1)
        torch.testing.assert_close(waveforms[1], processor.decode(codes[1:], mask[1:])[0], atol=1e-3, rtol=0)
        # the decoder is causal: what pads a sample's frames does not change its audio
        other_padding = codes.clone()
        other_padding[1, 4:] = (codes[1, 4:] + 1) % 8
        torch.testing.assert_close(processor.decode(other_padding, mask)[1], waveforms[1], atol=0, rtol=0)

        if not is_soundfile_available():
            return
        with tempfile.TemporaryDirectory() as directory:
            paths = [os.path.join(directory, "out_0.wav"), os.path.join(directory, "out_1.wav")]
            processor.save_audio(waveforms, paths)
            self.assertTrue(all(os.path.isfile(path) for path in paths))

    def test_decode_without_frames(self):
        processor = self.get_processor()
        # what `generate` returns when it stops before the first frame
        empty = processor.decode(torch.zeros(2, 0, NUM_CODE_GROUPS, dtype=torch.long), torch.zeros(2, 0))
        self.assertEqual([len(waveform) for waveform in empty], [0, 0])
        self.assertEqual(len(processor.decode(torch.zeros(0, NUM_CODE_GROUPS, dtype=torch.long))), 0)
        codes = torch.randint(0, 8, (2, 3, NUM_CODE_GROUPS))
        self.assertEqual(len(processor.decode(codes, torch.tensor([[1, 1, 1], [0, 0, 0]]))[1]), 0)

    def test_text_to_speech_pipeline(self):
        processor = self.get_processor()
        # a codec with as many codes per codebook as the checkpoints, so that any generated code decodes
        processor.audio_tokenizer = _build_tiny_audio_tokenizer(codebook_size=2048)
        config = Qwen3TTSConfig(
            text_config={
                "model_type": "qwen3",
                "vocab_size": 3072,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
            },
            code_predictor_config={
                "vocab_size": 2048,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
            },
            speaker_encoder_config=None,
            num_code_groups=NUM_CODE_GROUPS,
            text_vocab_size=len(processor.tokenizer),
            text_hidden_size=32,
            codec_eos_token_id=PROMPT_SETTINGS["codec_eos_token_id"],
            audio_pad_token_id=processor.text_pad_token_id,
            audio_token_id=processor.audio_token_id,
        )
        torch.manual_seed(0)
        model = Qwen3TTSForConditionalGeneration(config).eval()
        # text embeddings as large as the audio frames', so that the text still to speak steers what is generated
        for parameter in model.model.text_projection.parameters():
            parameter.data.normal_(std=0.05)
        model.model.text_embedding.weight.data.normal_(std=1.0)
        # the converted checkpoints' generation settings: the control tokens are never generated
        eos = PROMPT_SETTINGS["codec_eos_token_id"]
        model.generation_config = GenerationConfig(
            max_new_tokens=5,
            min_new_tokens=2,
            do_sample=False,
            subtalker_dosample=False,
            eos_token_id=eos,
            pad_token_id=eos,
            suppress_tokens=[token for token in range(2048, 3072) if token != eos],
            return_dict_in_generate=True,
        )
        conversation = [{"role": "user", "content": "Hello there."}]
        prompt_options = {"speaker": "Ryan", "language": "English"}

        inputs = self.render(processor, [conversation], **prompt_options)
        with torch.no_grad():
            output = model.generate(**inputs)
        expected = processor.decode(output.audio_codes, output.audio_codes_mask)[0].numpy()
        self.assertGreater(len(expected), 0)

        speech_pipeline = pipeline(
            "text-to-speech",
            model=model,
            processor=processor,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device="cpu",
        )
        result = speech_pipeline(conversation, processor_kwargs=prompt_options)
        np.testing.assert_array_equal(result["audio"], expected)
        self.assertEqual(result["sampling_rate"], processor.feature_extractor.sampling_rate)

        # batched by the pipeline's own padding, with the converted checkpoints' left-padding tokenizer: each
        # conversation's audio is the one it gets alone, whatever the length of its text still to speak
        processor.tokenizer.padding_side = "left"
        conversations = [conversation, [{"role": "user", "content": "A much longer sentence to say than the first."}]]
        # enough frames to read the text still to speak, which only steers the frames after the first
        options = {"processor_kwargs": prompt_options, "generate_kwargs": {"min_new_tokens": 6, "max_new_tokens": 6}}
        alone = [speech_pipeline(c, **options)["audio"] for c in conversations]
        batched = speech_pipeline(conversations, batch_size=2, **options)
        # compared exactly: each conversation's codes are decoded alone
        for result, audio in zip(batched, alone):
            np.testing.assert_array_equal(result["audio"], audio)

    def test_save_load_keeps_prompt_settings_and_audio_tokenizer_reference(self):
        processor = self.processor_class.from_pretrained(self.tmpdirname, non_streaming_mode=True)
        with tempfile.TemporaryDirectory() as directory:
            processor.save_pretrained(directory)
            with open(os.path.join(directory, "processor_config.json"), encoding="utf-8") as file:
                metadata = json.load(file)
            self.assertEqual(
                metadata["audio_tokenizer"],
                {
                    "audio_tokenizer_class": "Qwen3TTSTokenizerModel",
                    "audio_tokenizer_name_or_path": processor.audio_tokenizer.name_or_path,
                },
            )
            self.assertFalse(os.path.exists(os.path.join(directory, "model.safetensors")))
            restored = AutoProcessor.from_pretrained(directory)
        self.assertIsInstance(restored, Qwen3TTSProcessor)
        for name, value in PROMPT_SETTINGS.items():
            self.assertEqual(getattr(restored, name), value)
        self.assertTrue(restored.non_streaming_mode)
        codes = torch.randint(0, 8, (6, NUM_CODE_GROUPS))
        torch.testing.assert_close(restored.decode(codes), processor.decode(codes))

    @parameterized.expand(
        ["shahvandit/qwen3-tts-base-hf", "shahvandit/qwen3-tts-customvoice-hf", "shahvandit/qwen3-tts-voicedesign-hf"]
    )
    @slow
    def test_can_load_processor_from_pretrained(self, checkpoint):
        processor = AutoProcessor.from_pretrained(checkpoint)
        self.assertIsInstance(processor, Qwen3TTSProcessor)
        self.assertIsInstance(processor.audio_tokenizer, Qwen3TTSTokenizerModel)
        self.assertIn("english", processor.language_ids)
        if checkpoint.endswith("customvoice-hf"):
            self.assertIn("ryan", processor.speaker_ids)
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": "Hello there."}], tokenize=True, return_dict=True, add_generation_prompt=True
        )
        self.assertEqual(
            set(inputs),
            {"input_ids", "attention_mask", "codec_ids", "codec_mask", "trailing_text_ids", "trailing_text_mask"},
        )
