# Copyright 2026 HuggingFace Inc.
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

from transformers import TokenizersBackend
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin
from transformers.testing_utils import CaptureLogger, require_tokenizers
from transformers.utils import logging


class DummyProcessingKwargs(ProcessingKwargs, total=False):
    pass


class DummyProcessor(ProcessorMixin):
    pass


class DefaultsProcessingKwargs(ProcessingKwargs, total=False):
    _defaults = {
        "text_kwargs": {"max_length": 32},
        "common_kwargs": {"return_tensors": "pt", "padding": False},
    }


class DefaultsProcessor(ProcessorMixin):
    valid_processor_kwargs = DummyProcessingKwargs
    text_kwargs = {"max_length": 64}
    images_kwargs = {"do_resize": False}
    return_mm_token_type_ids = True


class ProcessorMixinTest(unittest.TestCase):
    def test_merge_kwargs_propagate_flat_kwargs(self):
        """Flat top level args are propagated"""
        processor = DummyProcessor()
        merged_kwargs = processor._merge_kwargs(max_length=32, do_resize=False, return_mm_token_type_ids=True)
        self.assertEqual(merged_kwargs["text_kwargs"]["max_length"], 32)
        self.assertEqual(merged_kwargs["images_kwargs"]["do_resize"], False)
        self.assertEqual(merged_kwargs["return_mm_token_type_ids"], True)
        # Mirrored into text_kwargs for BC. Remove in v5.29.0.
        self.assertEqual(merged_kwargs["text_kwargs"]["return_mm_token_type_ids"], True)

    def test_merge_kwargs_legacy_mirrored_text_kwargs_not_set_by_default(self):
        """Check that legacy flat kwargs are not set by default. Remove in v5.29.0."""
        processor = DummyProcessor()
        merged_kwargs = processor._merge_kwargs()
        self.assertNotIn("return_mm_token_type_ids", merged_kwargs["text_kwargs"])
        self.assertNotIn("return_text_replacement_offsets", merged_kwargs["text_kwargs"])

    def test_merge_kwargs_legacy_mirrored_flat_kwarg_overrides_defaults(self):
        """Check that legacy flat kwargs with defaults work correctly. Remove in v5.29.0."""

        class LegacyProcessingKwargs(ProcessingKwargs, total=False):
            _defaults = {"text_kwargs": {"return_mm_token_type_ids": True}}

        processor = DummyProcessor()
        merged_kwargs = processor._merge_kwargs(LegacyProcessingKwargs, return_mm_token_type_ids=False)
        self.assertEqual(merged_kwargs["return_mm_token_type_ids"], False)
        self.assertEqual(merged_kwargs["text_kwargs"]["return_mm_token_type_ids"], False)

        merged_kwargs = processor._merge_kwargs(LegacyProcessingKwargs)
        self.assertEqual(merged_kwargs["return_mm_token_type_ids"], True)
        self.assertEqual(merged_kwargs["text_kwargs"]["return_mm_token_type_ids"], True)

    def test_merge_kwargs_legacy_merged_kwargs_can_be_merged_again(self):
        """Some models call _merge_kwargs and pass result to super().__call__ which calls _merge_kwargs again. Remove in v5.29.0"""
        processor = DummyProcessor()
        merged_kwargs = processor._merge_kwargs(return_mm_token_type_ids=True)
        merged_again = processor._merge_kwargs(**merged_kwargs)
        self.assertEqual(merged_again["return_mm_token_type_ids"], True)
        self.assertEqual(merged_again["text_kwargs"]["return_mm_token_type_ids"], True)

    def test_merge_kwargs_flat_and_nested_raises(self):
        """Check that flat and nested kwargs with the same name raise if passed twice."""
        processor = DummyProcessor()
        with self.assertRaises(ValueError):
            processor._merge_kwargs(return_mm_token_type_ids=True, text_kwargs={"return_mm_token_type_ids": False})

    def test_merge_kwargs_flat_and_nested_error(self):
        """Check that flat and nested kwargs only defined on the subprocessor raise if passed twice"""
        processor = DummyProcessor()
        with self.assertRaises(ValueError):
            processor._merge_kwargs(max_length=32, text_kwargs={"max_length": 32})

    def test_merge_kwargs_common_kwargs(self):
        """Check that common kwargs are propagated to all modalities"""
        processor = DummyProcessor()
        merged_kwargs = processor._merge_kwargs(common_kwargs={"return_tensors": "pt"})
        self.assertEqual(merged_kwargs["text_kwargs"]["return_tensors"], "pt")
        self.assertEqual(merged_kwargs["images_kwargs"]["return_tensors"], "pt")

        # common_kwargs are not propagated to ProcessorKwargs
        merged_kwargs = processor._merge_kwargs(common_kwargs={"return_mm_token_type_ids": True})
        self.assertNotEqual("return_mm_token_type_ids", True)

        # common_kwargs have lower priority than modality kwargs
        merged_kwargs = processor._merge_kwargs(
            common_kwargs={"return_tensors": "pt"}, text_kwargs={"return_tensors": "np"}
        )
        self.assertEqual(merged_kwargs["text_kwargs"]["return_tensors"], "np")
        self.assertEqual(merged_kwargs["images_kwargs"]["return_tensors"], "pt")

    def test_merge_kwargs_with_typeddict_defaults(self):
        """Check that ProcessorKwargs._defaults are inserted"""
        processor = DummyProcessor()

        merged_kwargs = processor._merge_kwargs(DefaultsProcessingKwargs)
        self.assertEqual(merged_kwargs["text_kwargs"]["max_length"], 32)
        self.assertEqual(merged_kwargs["text_kwargs"]["return_tensors"], "pt")
        self.assertEqual(merged_kwargs["images_kwargs"]["return_tensors"], "pt")
        # common_kwargs are not propagated to ProcessorKwargs
        self.assertNotIn("return_tensors", merged_kwargs)

        # ProcessorKwargs._defaults have lower prio than explicit kwargs
        merged_kwargs = processor._merge_kwargs(
            DefaultsProcessingKwargs, text_kwargs={"max_length": 64}, return_tensors="np"
        )
        self.assertEqual(merged_kwargs["text_kwargs"]["max_length"], 64)
        self.assertEqual(merged_kwargs["text_kwargs"]["return_tensors"], "np")

    @require_tokenizers
    def test_merge_kwargs_with_tokenizer_defaults(self):
        """Check that tokenizer defaults are inserted"""
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        processor = DefaultsProcessor()
        processor.tokenizer = TokenizersBackend(
            tokenizer_object=Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")),
            padding_side="left",
            max_length=128,
        )
        processor.tokenizer.padding_side = "right"
        processor.tokenizer.padding = True

        # tokenizer init kwargs have higher prio than processor defaults
        merged_kwargs = processor._merge_kwargs(
            DefaultsProcessingKwargs, tokenizer_init_kwargs=processor.tokenizer.init_kwargs
        )
        self.assertEqual(merged_kwargs["text_kwargs"]["max_length"], 128)

        # tokenizer init kwargs are also set for other modalities :(
        self.assertEqual(merged_kwargs["audio_kwargs"]["max_length"], 128)

        # tokenizer attributes have higher prio than tokenizer init kwargs
        self.assertEqual(merged_kwargs["text_kwargs"]["padding_side"], "right")

        # ProcessingKwargs._defaults.common_kwargs have higher prio than tokenizer attributes
        self.assertEqual(merged_kwargs["text_kwargs"]["padding"], False)

        # user kwargs have higher prio than tokenizer attributes
        merged_kwargs = processor._merge_kwargs(
            DefaultsProcessingKwargs,
            tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
            padding_side="left",
            max_length=256,
        )
        self.assertEqual(merged_kwargs["text_kwargs"]["padding_side"], "left")
        self.assertEqual(merged_kwargs["text_kwargs"]["max_length"], 256)
        self.assertEqual(merged_kwargs["audio_kwargs"]["max_length"], 256)

    def test_merge_kwargs_with_default_processor_kwargs(self):
        """Check that processor class attribute defaults are inserted"""
        processor = DefaultsProcessor()

        merged_kwargs = processor._merge_kwargs()
        self.assertEqual(merged_kwargs["text_kwargs"]["max_length"], 64)
        self.assertEqual(merged_kwargs["images_kwargs"]["do_resize"], False)
        self.assertEqual(merged_kwargs["return_mm_token_type_ids"], True)

        # processor class attributes have lower prio than ProcessorKwargs._defaults
        merged_kwargs = processor._merge_kwargs(DefaultsProcessingKwargs)
        self.assertEqual(merged_kwargs["text_kwargs"]["max_length"], 32)
        self.assertEqual(merged_kwargs["text_kwargs"]["return_tensors"], "pt")
        self.assertEqual(merged_kwargs["images_kwargs"]["do_resize"], False)
        self.assertEqual(merged_kwargs["images_kwargs"]["return_tensors"], "pt")
        self.assertEqual(merged_kwargs["return_mm_token_type_ids"], True)

    def test_merge_kwargs_warn_on_unknown_flag_kwargs(self):
        """Checks that passing unknown flat kwargs to the processor logs a warning and doesn't raise an error"""
        processor = DefaultsProcessor()
        logger = logging.get_logger("transformers.processing_utils")
        with CaptureLogger(logger) as caplog:
            processor._merge_kwargs(unknown_kwarg=True)
        self.assertIn("Keyword argument `unknown_kwarg` is not a valid argument", caplog.out)

    def test_merge_kwargs_warn_on_unknown_nested_kwargs(self):
        """Checks that passing unknown nested kwargs to the processor doesn't warn or raise.

        We expect the subprocessor to handle this.
        """
        processor = DefaultsProcessor()
        logger = logging.get_logger("transformers.processing_utils")
        with CaptureLogger(logger) as caplog:
            processor._merge_kwargs(text_kwargs={"unknown_kwarg": True})
        self.assertEqual(caplog.out, "")

    def test_validate_inputs_max_audios_per_text(self):
        class UnlimitedAudioProcessor(ProcessorMixin):
            audio_token = "<audio>"

        class SingleAudioProcessor(ProcessorMixin):
            audio_token = "<audio>"
            max_audios_per_text = 1

        class DualAudioProcessor(ProcessorMixin):
            audio_token = "<audio>"
            max_audios_per_text = 2

        class NoTokenSingleAudioProcessor(ProcessorMixin):
            max_audios_per_text = 1

        self.assertIsNone(ProcessorMixin.max_audios_per_text)
        self.assertIsNone(UnlimitedAudioProcessor.max_audios_per_text)

        # Unlimited accepts multiple audios in one text
        UnlimitedAudioProcessor().validate_inputs(text=["<audio> <audio>"], audio=[1, 2])

        # max_audios_per_text = 1 accepts up to 1 audio per text
        single = SingleAudioProcessor()
        single.validate_inputs(text=["<audio> hi"], audio=[1])
        single.validate_inputs(text=["<audio> a", "<audio> b"], audio=[1, 2])
        single.validate_inputs(text=["plain", "<audio> b"], audio=[1])

        with self.assertRaisesRegex(ValueError, "accepts at most 1 audio"):
            single.validate_inputs(text=["<audio> <audio> hi"], audio=[1, 2])

        # Catches per-text overflow even when total audios equals total texts
        with self.assertRaisesRegex(ValueError, "accepts at most 1 audio"):
            single.validate_inputs(text=["plain", "<audio> <audio> b"], audio=[1, 2])

        # Works when bare string text is passed directly
        with self.assertRaisesRegex(ValueError, "accepts at most 1 audio"):
            single.validate_inputs(text="<audio> <audio>", audio=[1, 2])

        # max_audios_per_text = 2 accepts 2 and rejects 3
        dual = DualAudioProcessor()
        dual.validate_inputs(text=["<audio> <audio>"], audio=[1, 2])
        with self.assertRaisesRegex(ValueError, "accepts at most 2 audio"):
            dual.validate_inputs(text=["<audio> <audio> <audio>"], audio=[1, 2, 3])

        # Fallback when processor has no audio_token
        no_tok = NoTokenSingleAudioProcessor()
        no_tok.validate_inputs(text=["hi"], audio=[1])
        with self.assertRaisesRegex(ValueError, "accepts at most 1 audio"):
            no_tok.validate_inputs(text=["hi"], audio=[1, 2])

    def test_single_audio_processors_declare_max_audios_per_text(self):
        from transformers.models.audioflamingo3.processing_audioflamingo3 import AudioFlamingo3Processor
        from transformers.models.fun_asr_nano.processing_fun_asr_nano import FunAsrNanoProcessor
        from transformers.models.glmasr.processing_glmasr import GlmAsrProcessor
        from transformers.models.musicflamingo.processing_musicflamingo import MusicFlamingoProcessor
        from transformers.models.nemotron3_5_transcribe.processing_nemotron3_5_transcribe import (
            Nemotron3_5TranscribeProcessor,
        )
        from transformers.models.omniasr.processing_omniasr import OmniASRProcessor
        from transformers.models.qwen3_asr.processing_qwen3_asr import Qwen3ASRProcessor
        from transformers.models.vibevoice_asr.processing_vibevoice_asr import VibeVoiceAsrProcessor

        for processor_cls in (
            AudioFlamingo3Processor,
            FunAsrNanoProcessor,
            GlmAsrProcessor,
            MusicFlamingoProcessor,
            Nemotron3_5TranscribeProcessor,
            OmniASRProcessor,
            Qwen3ASRProcessor,
        ):
            self.assertEqual(processor_cls.max_audios_per_text, 1)

        self.assertIsNone(VibeVoiceAsrProcessor.max_audios_per_text)
