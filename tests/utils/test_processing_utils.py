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

import json
import os
import tempfile
import unittest
from unittest import mock

from transformers import TokenizersBackend, Wav2Vec2FeatureExtractor
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin
from transformers.testing_utils import CaptureLogger, require_tokenizers, require_torch
from transformers.utils import AUDIO_TOKENIZER_NAME, is_torch_available, logging


if is_torch_available():
    import torch

    from transformers import AutoModelForAudioTokenization, PreTrainedConfig
    from transformers.modeling_utils import PreTrainedAudioTokenizerBase
    from transformers.models.auto.modeling_auto import MODEL_FOR_AUDIO_TOKENIZATION_MAPPING

    class DummyAudioTokenizerConfig(PreTrainedConfig):
        model_type = "dummy_audio_tokenizer"

    class DummyAudioTokenizer(PreTrainedAudioTokenizerBase):
        config_class = DummyAudioTokenizerConfig

        def __init__(self, config):
            super().__init__(config)
            self.linear = torch.nn.Linear(2, 2)
            self.post_init()

        def encode(self, input_values):
            return self.linear(input_values)

        def decode(self, audio_codes):
            return self.linear(audio_codes)


class DummyProcessingKwargs(ProcessingKwargs, total=False):
    pass


class DummyProcessor(ProcessorMixin):
    pass


class TokenizerThenFeatureExtractorProcessor(ProcessorMixin):
    def __init__(self, tokenizer, feature_extractor):
        super().__init__(tokenizer, feature_extractor)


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

    @require_tokenizers
    def test_from_pretrained_default_revision_does_not_conflict_with_sub_processor_kwargs(self):
        """The `revision` filled in by `from_pretrained` is not a passed kwarg, even once resolved to a commit."""
        from huggingface_hub import ResolvedRevision
        from tokenizers import Tokenizer, models

        tokenizer = TokenizersBackend(tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
        with tempfile.TemporaryDirectory() as tmpdirname:
            TokenizerThenFeatureExtractorProcessor(tokenizer, Wav2Vec2FeatureExtractor()).save_pretrained(tmpdirname)
            # on a Hub repository, the default `"main"` comes back as a new `ResolvedRevision` object, equal to it
            resolved = ResolvedRevision("0" * 40, initial="main")
            with mock.patch("transformers.processing_utils.resolve_revision", return_value=resolved):
                processor = TokenizerThenFeatureExtractorProcessor.from_pretrained(
                    tmpdirname, feature_extractor_kwargs={"revision": "main", "sampling_rate": 8000}
                )

        self.assertEqual(processor.feature_extractor.sampling_rate, 8000)

    @require_tokenizers
    def test_from_pretrained_sub_processor_instance_does_not_reach_other_sub_processors(self):
        """A sub-processor instance is not forwarded to the sub-processors loaded before it."""
        from tokenizers import Tokenizer, models

        tokenizer = TokenizersBackend(tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
        with tempfile.TemporaryDirectory() as tmpdirname:
            TokenizerThenFeatureExtractorProcessor(tokenizer, Wav2Vec2FeatureExtractor()).save_pretrained(tmpdirname)
            feature_extractor = Wav2Vec2FeatureExtractor(sampling_rate=8000)
            processor = TokenizerThenFeatureExtractorProcessor.from_pretrained(
                tmpdirname, feature_extractor=feature_extractor
            )
            processor.save_pretrained(os.path.join(tmpdirname, "saved"))

        self.assertIs(processor.feature_extractor, feature_extractor)
        self.assertNotIn("feature_extractor", processor.tokenizer.init_kwargs)


class AudioTokenizerProcessor(ProcessorMixin):
    def __init__(self, tokenizer, audio_tokenizer=None):
        super().__init__(tokenizer, audio_tokenizer=audio_tokenizer)


@require_torch
@require_tokenizers
class ProcessorMixinAudioTokenizerTest(unittest.TestCase):
    """`ProcessorMixin` with an audio tokenizer: a model in another repository that `processor_config.json` points to."""

    def setUp(self):
        # the pointer names the class: a custom audio tokenizer is found once registered
        AutoModelForAudioTokenization.register(DummyAudioTokenizerConfig, DummyAudioTokenizer)
        self.addCleanup(MODEL_FOR_AUDIO_TOKENIZATION_MAPPING._extra_content.pop, DummyAudioTokenizerConfig, None)

    def get_tokenizer(self):
        from tokenizers import Tokenizer, models

        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
        return TokenizersBackend(tokenizer_object=tokenizer)

    def get_audio_tokenizer(self, directory):
        """
        A dummy audio tokenizer saved in, and loaded from, `directory`.
        """
        DummyAudioTokenizer(DummyAudioTokenizerConfig()).save_pretrained(directory)
        return DummyAudioTokenizer.from_pretrained(directory)

    def save_processor(self, directory, with_audio_tokenizer=True, subfolder=""):
        """
        Saves a processor in `directory` (in `subfolder` if given), with an audio tokenizer saved in `directory/codec`.
        Returns the pointer to the audio tokenizer.
        """
        audio_tokenizer = self.get_audio_tokenizer(os.path.join(directory, "codec"))
        processor = AudioTokenizerProcessor(
            self.get_tokenizer(), audio_tokenizer=audio_tokenizer if with_audio_tokenizer else None
        )
        processor.save_pretrained(os.path.join(directory, subfolder))
        return {
            "audio_tokenizer_class": "DummyAudioTokenizer",
            "audio_tokenizer_name_or_path": audio_tokenizer.name_or_path,
        }

    def test_audio_tokenizer_must_be_an_audio_tokenizer_model(self):
        """Any `PreTrainedAudioTokenizerBase` is accepted, anything else raises."""
        audio_tokenizer = DummyAudioTokenizer(DummyAudioTokenizerConfig())
        processor = AudioTokenizerProcessor(self.get_tokenizer(), audio_tokenizer=audio_tokenizer)
        self.assertIs(processor.audio_tokenizer, audio_tokenizer)

        with self.assertRaisesRegex(TypeError, "PreTrainedAudioTokenizerBase"):
            AudioTokenizerProcessor(self.get_tokenizer(), audio_tokenizer=torch.nn.Linear(2, 2))

    def test_audio_tokenizer_gets_hub_kwargs_and_audio_tokenizer_kwargs(self):
        """Shared Hub kwargs plus `audio_tokenizer_kwargs` reach the audio tokenizer, `subfolder` does not."""
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.save_processor(tmpdirname, subfolder="processor")
            processor = AudioTokenizerProcessor.from_pretrained(
                tmpdirname,
                subfolder="processor",
                device_map="cpu",
                audio_tokenizer_kwargs={"dtype": torch.float16, "output_hidden_states": True},
            )

        audio_tokenizer = processor.audio_tokenizer
        self.assertIsInstance(audio_tokenizer, DummyAudioTokenizer)
        self.assertEqual(audio_tokenizer.device, torch.device("cpu"))
        self.assertEqual(audio_tokenizer.dtype, torch.float16)
        self.assertTrue(audio_tokenizer.config.output_hidden_states)

    def test_audio_tokenizer_kwargs_conflicting_with_hub_kwargs_raise(self):
        """A key passed both shared and in `audio_tokenizer_kwargs` raises."""
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.save_processor(tmpdirname)
            with self.assertRaisesRegex(ValueError, "device_map"):
                AudioTokenizerProcessor.from_pretrained(
                    tmpdirname, device_map="cpu", audio_tokenizer_kwargs={"device_map": "auto"}
                )

    def test_audio_tokenizer_kwargs_only_conflict_with_kwargs_it_receives(self):
        """`from_pretrained` defaults and `revision` (not forwarded) do not conflict with `audio_tokenizer_kwargs`."""
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.save_processor(tmpdirname)
            with mock.patch.object(
                DummyAudioTokenizer, "from_pretrained", wraps=DummyAudioTokenizer.from_pretrained
            ) as from_pretrained:
                AudioTokenizerProcessor.from_pretrained(
                    tmpdirname,
                    revision="main",
                    audio_tokenizer_kwargs={"local_files_only": True, "revision": "main"},
                )

        self.assertTrue(from_pretrained.call_args.kwargs["local_files_only"])
        self.assertEqual(from_pretrained.call_args.kwargs["revision"], "main")

    def test_audio_tokenizer_instance_is_used_as_is(self):
        """A passed audio tokenizer is used as is, without loading the pointed one."""
        audio_tokenizer = DummyAudioTokenizer(DummyAudioTokenizerConfig())
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.save_processor(tmpdirname)
            with mock.patch.object(
                DummyAudioTokenizer, "from_pretrained", wraps=DummyAudioTokenizer.from_pretrained
            ) as from_pretrained:
                processor = AudioTokenizerProcessor.from_pretrained(tmpdirname, audio_tokenizer=audio_tokenizer)

        self.assertIs(processor.audio_tokenizer, audio_tokenizer)
        from_pretrained.assert_not_called()
        self.assertNotIn("audio_tokenizer", processor.tokenizer.init_kwargs)

    def test_audio_tokenizer_and_audio_tokenizer_kwargs_are_exclusive(self):
        """`audio_tokenizer` and `audio_tokenizer_kwargs` together raise."""
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.save_processor(tmpdirname)
            with self.assertRaisesRegex(ValueError, "not both"):
                AudioTokenizerProcessor.from_pretrained(
                    tmpdirname,
                    audio_tokenizer=DummyAudioTokenizer(DummyAudioTokenizerConfig()),
                    audio_tokenizer_kwargs={"output_hidden_states": True},
                )

    def test_audio_tokenizer_arguments_without_audio_tokenizer_raise(self):
        """Audio tokenizer arguments raise on a repository or processor class without one."""
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.save_processor(tmpdirname, with_audio_tokenizer=False)
            with self.assertRaisesRegex(ValueError, "has no audio tokenizer"):
                AudioTokenizerProcessor.from_pretrained(
                    tmpdirname, audio_tokenizer_kwargs={"output_hidden_states": True}
                )

        with tempfile.TemporaryDirectory() as tmpdirname:
            self.save_processor(tmpdirname)
            with self.assertRaisesRegex(ValueError, "takes none"):
                DummyProcessor.from_pretrained(
                    tmpdirname, audio_tokenizer=DummyAudioTokenizer(DummyAudioTokenizerConfig())
                )
            with self.assertRaisesRegex(ValueError, "takes none"):
                DummyProcessor.from_pretrained(tmpdirname, audio_tokenizer_kwargs={"output_hidden_states": True})

    def test_audio_tokenizer_loaded_once_by_from_pretrained_only(self):
        """`get_processor_dict` returns the pointer, `from_pretrained` loads it once."""
        with tempfile.TemporaryDirectory() as tmpdirname:
            pointer = self.save_processor(tmpdirname)
            with mock.patch.object(
                DummyAudioTokenizer, "from_pretrained", wraps=DummyAudioTokenizer.from_pretrained
            ) as from_pretrained:
                processor_dict, _ = AudioTokenizerProcessor.get_processor_dict(tmpdirname)
                self.assertEqual(processor_dict["audio_tokenizer"], pointer)
                from_pretrained.assert_not_called()

                AudioTokenizerProcessor.from_pretrained(tmpdirname)
                from_pretrained.assert_called_once()

    def test_legacy_audio_tokenizer_file_is_loaded(self):
        """A pointer in the legacy `audio_tokenizer_config.json` is loaded."""
        with tempfile.TemporaryDirectory() as tmpdirname:
            audio_tokenizer = self.get_audio_tokenizer(os.path.join(tmpdirname, "codec"))
            self.get_tokenizer().save_pretrained(tmpdirname)
            with open(os.path.join(tmpdirname, AUDIO_TOKENIZER_NAME), "w", encoding="utf-8") as f:
                pointer = {
                    "audio_tokenizer_class": "DummyAudioTokenizer",
                    "audio_tokenizer_name_or_path": audio_tokenizer.name_or_path,
                }
                json.dump(pointer, f)
            processor = AudioTokenizerProcessor.from_pretrained(tmpdirname)

        self.assertIsInstance(processor.audio_tokenizer, DummyAudioTokenizer)

    def test_save_pretrained_stores_only_audio_tokenizer_pointer(self):
        """Only the pointer is saved; `audio_tokenizer_kwargs` reach neither the config nor the tokenizer."""
        with tempfile.TemporaryDirectory() as tmpdirname:
            pointer = self.save_processor(tmpdirname)
            processor = AudioTokenizerProcessor.from_pretrained(
                tmpdirname, audio_tokenizer_kwargs={"output_hidden_states": True}
            )
            save_dir = os.path.join(tmpdirname, "saved")
            processor.save_pretrained(save_dir)
            with open(os.path.join(save_dir, "processor_config.json"), encoding="utf-8") as f:
                processor_config = json.load(f)

        self.assertEqual(processor_config["audio_tokenizer"], pointer)
        self.assertNotIn("audio_tokenizer_kwargs", processor_config)
        self.assertNotIn("output_hidden_states", processor.tokenizer.init_kwargs)
