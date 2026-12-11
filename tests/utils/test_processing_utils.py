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
import shutil
import tempfile
import unittest
from unittest import mock

from transformers import AutoTokenizer, TokenizersBackend
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin
from transformers.testing_utils import CaptureLogger, require_tokenizers, require_torch
from transformers.utils import AUDIO_TOKENIZER_NAME, is_torch_available, logging


if is_torch_available():
    import torch

    from transformers import DacConfig, DacModel, EncodecConfig, EncodecModel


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


class FakeAudioTokenizer:
    """Stands for a codec model in another repository: records its `from_pretrained` calls instead of loading weights."""

    calls = []
    name_or_path = "dummy/codec"
    _auto_class = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        cls.calls.append((pretrained_model_name_or_path, kwargs))
        return cls()

    def __deepcopy__(self, memo):
        raise AssertionError("the audio tokenizer, a model, must not be deep-copied")


class AudioTokenizerProcessor(ProcessorMixin):
    def __init__(self, tokenizer=None, audio_tokenizer=None, chat_template=None):
        # `ProcessorMixin.__init__` only accepts `PreTrainedAudioTokenizerBase` models
        self.tokenizer = tokenizer
        if audio_tokenizer is not None:  # `to_dict` would serialize `None` as a pointer
            self.audio_tokenizer = audio_tokenizer
        self.chat_template = chat_template


class TokenizerOnlyProcessor(ProcessorMixin):
    def __init__(self, tokenizer=None, chat_template=None):
        super().__init__(tokenizer, chat_template=chat_template)


def make_processor_repo(test_case, audio_tokenizer_pointer=None, subfolder=""):
    """
    A local processor repository: a tiny tokenizer, plus a `processor_config.json` with `audio_tokenizer_pointer` if given.
    """
    from tokenizers import Tokenizer, models

    repo = tempfile.mkdtemp()
    test_case.addCleanup(shutil.rmtree, repo)
    files_dir = os.path.join(repo, subfolder)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    TokenizersBackend(tokenizer_object=tokenizer).save_pretrained(files_dir)
    if audio_tokenizer_pointer is not None:
        with open(os.path.join(files_dir, "processor_config.json"), "w", encoding="utf-8") as f:
            json.dump({"audio_tokenizer": audio_tokenizer_pointer}, f)
    return repo


@require_tokenizers
class ProcessorMixinAudioTokenizerTest(unittest.TestCase):
    """
    `ProcessorMixin.from_pretrained` loading the audio tokenizer that `processor_config.json` points to.
    """

    pointer = {"audio_tokenizer_class": "FakeAudioTokenizer", "audio_tokenizer_name_or_path": "dummy/codec"}

    def setUp(self):
        FakeAudioTokenizer.calls = []
        # resolve `audio_tokenizer_class` to the fake instead of a registered class
        patcher = mock.patch.object(
            AudioTokenizerProcessor, "get_possibly_dynamic_module", return_value=FakeAudioTokenizer
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_processor_repo(self, with_audio_tokenizer=True, subfolder=""):
        return make_processor_repo(self, self.pointer if with_audio_tokenizer else None, subfolder=subfolder)

    def test_audio_tokenizer_gets_hub_kwargs_and_audio_tokenizer_kwargs(self):
        """
        The pointed audio tokenizer's `from_pretrained` gets the Hub access / placement kwargs passed to the processor plus `audio_tokenizer_kwargs`; the kwargs that locate files in the processor repository (`revision`, `subfolder`) are not forwarded.
        """
        cache_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, cache_dir)
        processor = AudioTokenizerProcessor.from_pretrained(
            self.make_processor_repo(subfolder="processor"),
            subfolder="processor",
            revision="main",
            cache_dir=cache_dir,
            device_map="cpu",
            audio_tokenizer_kwargs={"encoder_config": None},
        )

        self.assertIsInstance(processor.audio_tokenizer, FakeAudioTokenizer)
        expected_kwargs = {
            "cache_dir": cache_dir,
            "force_download": False,  # always forwarded, with its default
            "local_files_only": False,  # same
            "device_map": "cpu",
            "encoder_config": None,
        }
        self.assertEqual(FakeAudioTokenizer.calls, [("dummy/codec", expected_kwargs)])

    def test_audio_tokenizer_kwargs_conflicting_with_hub_kwargs_raise(self):
        """
        A Hub access / placement kwarg passed both to `from_pretrained` and in `audio_tokenizer_kwargs` raises a `ValueError` instead of one silently winning.
        """
        with self.assertRaisesRegex(ValueError, "device_map"):
            AudioTokenizerProcessor.from_pretrained(
                self.make_processor_repo(), device_map="cpu", audio_tokenizer_kwargs={"device_map": "auto"}
            )

    def test_audio_tokenizer_instance_is_used_as_is(self):
        """
        A loaded `audio_tokenizer` is used as is: the pointed audio tokenizer is not loaded, and the instance is not forwarded to the other sub-processors.
        """
        audio_tokenizer = FakeAudioTokenizer()
        processor = AudioTokenizerProcessor.from_pretrained(
            self.make_processor_repo(), audio_tokenizer=audio_tokenizer
        )

        self.assertIs(processor.audio_tokenizer, audio_tokenizer)
        self.assertEqual(FakeAudioTokenizer.calls, [])
        self.assertNotIn("audio_tokenizer", processor.tokenizer.init_kwargs)

    def test_audio_tokenizer_and_audio_tokenizer_kwargs_are_exclusive(self):
        """
        Passing both a loaded `audio_tokenizer` and `audio_tokenizer_kwargs` raises a `ValueError`.
        """
        with self.assertRaisesRegex(ValueError, "not both"):
            AudioTokenizerProcessor.from_pretrained(
                self.make_processor_repo(),
                audio_tokenizer=FakeAudioTokenizer(),
                audio_tokenizer_kwargs={"encoder_config": None},
            )

    def test_audio_tokenizer_arguments_without_audio_tokenizer_raise(self):
        """
        `audio_tokenizer_kwargs` on a processor repository that points to no audio tokenizer, or `audio_tokenizer` / `audio_tokenizer_kwargs` on a processor class that takes none, raise a `ValueError` instead of being silently ignored.
        """
        repo = self.make_processor_repo(with_audio_tokenizer=False)
        with self.assertRaisesRegex(ValueError, "has no audio tokenizer"):
            AudioTokenizerProcessor.from_pretrained(repo, audio_tokenizer_kwargs={"encoder_config": None})

        repo = self.make_processor_repo()
        with self.assertRaisesRegex(ValueError, "has no audio tokenizer"):
            TokenizerOnlyProcessor.from_pretrained(repo, audio_tokenizer=FakeAudioTokenizer())
        with self.assertRaisesRegex(ValueError, "has no audio tokenizer"):
            TokenizerOnlyProcessor.from_pretrained(repo, audio_tokenizer_kwargs={"encoder_config": None})

    def test_audio_tokenizer_loaded_once_by_from_pretrained_only(self):
        """
        The audio tokenizer is loaded exactly once per `from_pretrained`, and `get_processor_dict` (also called by `AutoProcessor` to find the processor class) returns the pointer without loading it.
        """
        repo = self.make_processor_repo()

        processor_dict, _ = AudioTokenizerProcessor.get_processor_dict(repo)
        self.assertEqual(processor_dict["audio_tokenizer"], self.pointer)
        self.assertEqual(FakeAudioTokenizer.calls, [])

        AudioTokenizerProcessor.from_pretrained(repo)
        self.assertEqual(len(FakeAudioTokenizer.calls), 1)

    def test_legacy_audio_tokenizer_file_is_loaded(self):
        """
        A pointer saved in the legacy `audio_tokenizer_config.json` file is loaded like one in `processor_config.json`.
        """
        repo = self.make_processor_repo(with_audio_tokenizer=False)
        with open(os.path.join(repo, AUDIO_TOKENIZER_NAME), "w", encoding="utf-8") as f:
            json.dump(self.pointer, f)

        processor = AudioTokenizerProcessor.from_pretrained(repo)
        self.assertIsInstance(processor.audio_tokenizer, FakeAudioTokenizer)
        self.assertEqual(len(FakeAudioTokenizer.calls), 1)

    def test_save_pretrained_stores_only_audio_tokenizer_pointer(self):
        """
        `save_pretrained` stores only the pointer to the audio tokenizer, not the `audio_tokenizer_kwargs` it was loaded with.
        """
        processor = AudioTokenizerProcessor.from_pretrained(
            self.make_processor_repo(), audio_tokenizer_kwargs={"encoder_config": None}
        )
        save_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, save_dir)
        processor.save_pretrained(save_dir)

        with open(os.path.join(save_dir, "processor_config.json"), encoding="utf-8") as f:
            processor_config = json.load(f)
        self.assertEqual(processor_config["audio_tokenizer"], self.pointer)
        self.assertNotIn("audio_tokenizer_kwargs", processor_config)

    def test_audio_tokenizer_kwargs_do_not_reach_other_sub_processors(self):
        """
        `audio_tokenizer_kwargs` are given to the audio tokenizer only, never to the other sub-processors (they do not end up in the tokenizer's `init_kwargs`).
        """
        processor = AudioTokenizerProcessor.from_pretrained(
            self.make_processor_repo(), audio_tokenizer_kwargs={"encoder_config": None}
        )

        self.assertNotIn("audio_tokenizer_kwargs", processor.tokenizer.init_kwargs)
        self.assertNotIn("encoder_config", processor.tokenizer.init_kwargs)


class AudioTokenizerCheckedProcessor(ProcessorMixin):
    def __init__(self, tokenizer=None, audio_tokenizer=None, chat_template=None):
        super().__init__(tokenizer, audio_tokenizer=audio_tokenizer, chat_template=chat_template)


@require_torch
@require_tokenizers
class ProcessorMixinAudioTokenizerRoundTripTest(unittest.TestCase):
    def test_audio_tokenizer_must_be_an_audio_tokenizer_model(self):
        """
        `ProcessorMixin.__init__` accepts any `PreTrainedAudioTokenizerBase` model as `audio_tokenizer` (not only a fixed list of classes), and raises a `TypeError` for anything else.
        """
        tokenizer = AutoTokenizer.from_pretrained(make_processor_repo(self))
        audio_tokenizer = EncodecModel(
            EncodecConfig(num_filters=2, hidden_size=4, upsampling_ratios=[2], codebook_size=4)
        )

        processor = AudioTokenizerCheckedProcessor(tokenizer, audio_tokenizer=audio_tokenizer)
        self.assertIs(processor.audio_tokenizer, audio_tokenizer)
        with self.assertRaisesRegex(TypeError, "PreTrainedAudioTokenizerBase"):
            AudioTokenizerCheckedProcessor(tokenizer, audio_tokenizer=torch.nn.Linear(2, 2))

    def test_audio_tokenizer_round_trip(self):
        """
        A processor saved with a real audio tokenizer reloads it from the saved pointer, with `audio_tokenizer_kwargs` applied.
        """
        audio_tokenizer_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, audio_tokenizer_dir)
        config = DacConfig(
            encoder_hidden_size=2,
            downsampling_ratios=[2],
            decoder_hidden_size=4,
            n_codebooks=2,
            codebook_size=4,
            codebook_dim=2,
        )
        DacModel(config).save_pretrained(audio_tokenizer_dir)
        audio_tokenizer = DacModel.from_pretrained(audio_tokenizer_dir)

        repo = make_processor_repo(self)
        processor = AudioTokenizerProcessor.from_pretrained(repo, audio_tokenizer=audio_tokenizer)
        processor.save_pretrained(repo)

        processor = AudioTokenizerProcessor.from_pretrained(repo, audio_tokenizer_kwargs={"dtype": torch.float16})
        self.assertIsInstance(processor.audio_tokenizer, DacModel)
        self.assertEqual(processor.audio_tokenizer.name_or_path, audio_tokenizer_dir)
        self.assertEqual(processor.audio_tokenizer.dtype, torch.float16)
