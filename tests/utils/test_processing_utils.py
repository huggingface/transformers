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

import copy
import unittest

from transformers import TokenizersBackend
from transformers.processing_utils import ProcessingKwargs, ProcessorMixin
from transformers.testing_utils import CaptureLogger, require_tokenizers, require_torch
from transformers.utils import is_torch_available, logging


if is_torch_available():
    import torch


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


class _RecordingProcessor(ProcessorMixin):
    def __init__(self, tokenizer, chat_template=None):
        self.last_merged_kwargs = None
        super().__init__(tokenizer=tokenizer, chat_template=chat_template or tokenizer.chat_template)

    def _merge_kwargs(self, *args, **kwargs):
        merged = super()._merge_kwargs(*args, **kwargs)
        self.last_merged_kwargs = merged
        return merged


@require_tokenizers
class ApplyChatTemplateKwargsTest(unittest.TestCase):
    CHAT_TEMPLATE = (
        "{{ bos_token }}"
        "{% for message in messages %}"
        "{% if message['role'] == 'assistant' %}"
        "<|assistant|> {% generation %}{{ message['content'] }}{% endgeneration %} <|end|> "
        "{% else %}"
        "<|{{ message['role'] }}|> {{ message['content'] }} <|end|> "
        "{% endif %}"
        "{% endfor %}"
    )

    def setUp(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        vocab = {
            "<unk>": 0,
            "<s>": 1,
            "</s>": 2,
            "<pad>": 3,
            "<|user|>": 4,
            "<|assistant|>": 5,
            "<|end|>": 6,
            "hello": 7,
            "hi": 8,
            "world": 9,
        }
        backend_tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        backend_tokenizer.pre_tokenizer = Whitespace()

        tokenizer = TokenizersBackend(
            tokenizer_object=backend_tokenizer,
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
            pad_token="<pad>",
            chat_template=self.CHAT_TEMPLATE,
        )
        self.processor = _RecordingProcessor(tokenizer=tokenizer)
        self.conversation = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi world"}]
        self.conversations = [self.conversation]

    def test_apply_chat_template_nested_add_special_tokens_and_padding(self):
        baseline = self.processor.apply_chat_template(
            self.conversation, tokenize=True, return_dict=True, processor_kwargs={"add_special_tokens": False}
        )
        expected_ids = baseline["input_ids"]
        self.assertEqual(expected_ids[0], self.processor.tokenizer.bos_token_id)

        for kwargs in (
            {"text_kwargs": {"add_special_tokens": False}},
            {"text_kwargs": {"add_special_tokens": True}},
            {"text_kwargs": {"padding": False}},
        ):
            out = self.processor.apply_chat_template(
                self.conversation, tokenize=True, return_dict=True, processor_kwargs=kwargs
            )
            self.assertEqual(out["input_ids"], expected_ids)

    @require_torch
    def test_apply_chat_template_nested_return_tensors(self):
        baseline = self.processor.apply_chat_template(
            self.conversation, tokenize=True, return_dict=True, return_tensors="pt"
        )
        for modality_key in ("text_kwargs", "images_kwargs"):
            out = self.processor.apply_chat_template(
                self.conversation,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={modality_key: {"return_tensors": "pt"}},
            )
            self.assertIsInstance(out["input_ids"], torch.Tensor)
            self.assertTrue(torch.equal(out["input_ids"], baseline["input_ids"]))

    def test_apply_chat_template_nested_offsets_and_assistant_mask(self):
        baseline = self.processor.apply_chat_template(
            self.conversations, tokenize=True, return_dict=True, return_assistant_tokens_mask=True
        )
        for kwargs in (
            {"text_kwargs": {"return_offsets_mapping": True}},
            {"text_kwargs": {"return_offsets_mapping": False}},
            {"text_kwargs": {"return_text_replacement_offsets": True}},
        ):
            out = self.processor.apply_chat_template(
                self.conversations,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                processor_kwargs=kwargs,
            )
            self.assertEqual(out["input_ids"], baseline["input_ids"])
            self.assertEqual(out["assistant_masks"], baseline["assistant_masks"])
            self.assertTrue(self.processor.last_merged_kwargs["text_kwargs"]["return_offsets_mapping"])
            self.assertEqual(sum(out["assistant_masks"][0]), 2)

        offset_out = self.processor.apply_chat_template(
            self.conversations,
            tokenize=True,
            return_dict=True,
            processor_kwargs={"text_kwargs": {"return_offsets_mapping": True}},
        )
        self.assertEqual(len(offset_out["offset_mapping"][0]), len(baseline["input_ids"][0]))

    @require_torch
    def test_apply_chat_template_nested_offsets_with_return_tensors_pt(self):
        out = self.processor.apply_chat_template(
            self.conversation,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            return_tensors="pt",
            processor_kwargs={
                "text_kwargs": {
                    "add_special_tokens": False,
                    "return_offsets_mapping": True,
                    "return_tensors": "pt",
                }
            },
        )
        self.assertIsInstance(out["input_ids"], torch.Tensor)
        self.assertIsInstance(out["assistant_masks"], torch.Tensor)
        self.assertEqual(out["assistant_masks"].shape, out["input_ids"].shape)
        self.assertEqual(int(out["assistant_masks"].sum().item()), 2)

    def test_apply_chat_template_does_not_mutate_caller_processor_kwargs(self):
        caller_kwargs = {
            "text_kwargs": {
                "padding": False,
                "add_special_tokens": True,
                "return_offsets_mapping": False,
            },
            "images_kwargs": {"return_tensors": "pt"},
        }
        snapshot = copy.deepcopy(caller_kwargs)

        self.processor.apply_chat_template(self.conversations, tokenize=False, processor_kwargs=caller_kwargs)
        self.assertEqual(caller_kwargs, snapshot)

        for _ in range(2):
            out = self.processor.apply_chat_template(
                self.conversations,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                processor_kwargs=caller_kwargs,
            )
            self.assertEqual(caller_kwargs, snapshot)
            self.assertEqual(sum(out["assistant_masks"][0]), 2)

        extra_cases = [
            ({"sanitize_control_tokens": True}, {"text_kwargs": {"padding": False, "sanitize_control_tokens": True}}),
            ({"return_assistant_tokens_mask": True}, {}),
        ]
        if is_torch_available():
            extra_cases.append(
                (
                    {"return_tensors": "pt"},
                    {"text_kwargs": {"return_tensors": "pt"}, "images_kwargs": {"return_tensors": "pt"}},
                )
            )
        for extra_call_kwargs, extra_processor_kwargs in extra_cases:
            expected = copy.deepcopy(extra_processor_kwargs)
            self.processor.apply_chat_template(
                self.conversations,
                tokenize=True,
                return_dict=True,
                processor_kwargs=extra_processor_kwargs,
                **extra_call_kwargs,
            )
            self.assertEqual(extra_processor_kwargs, expected)

    def test_apply_chat_template_nested_sanitize_and_videos_do_sample_frames(self):
        self.processor.apply_chat_template(
            self.conversation,
            tokenize=True,
            sanitize_control_tokens=True,
            processor_kwargs={
                "fps": 2,
                "text_kwargs": {"sanitize_control_tokens": True},
                "videos_kwargs": {"do_sample_frames": False},
            },
        )
        self.assertTrue(self.processor.last_merged_kwargs["text_kwargs"]["sanitize_control_tokens"])
        self.assertFalse(self.processor.last_merged_kwargs["videos_kwargs"]["do_sample_frames"])

    def test_apply_chat_template_preserves_user_duplicate_and_conflicting_kwarg_errors(self):
        cases = [
            (
                self.conversation,
                {},
                {"add_special_tokens": False, "text_kwargs": {"add_special_tokens": False}},
            ),
            (
                self.conversations,
                {"return_assistant_tokens_mask": True},
                {"return_offsets_mapping": True, "text_kwargs": {"return_offsets_mapping": True}},
            ),
            (
                self.conversation,
                {"return_tensors": "auto"},
                {"return_tensors": "np", "text_kwargs": {"return_tensors": "np"}},
            ),
        ]
        if is_torch_available():
            cases.extend(
                [
                    (self.conversation, {"return_tensors": "pt"}, {"text_kwargs": {"return_tensors": "np"}}),
                    (
                        self.conversation,
                        {"return_tensors": "pt"},
                        {"return_tensors": "pt", "text_kwargs": {"return_tensors": "pt"}},
                    ),
                ]
            )

        for conv, call_kwargs, proc_kwargs in cases:
            with self.subTest(call_kwargs=call_kwargs, proc_kwargs=proc_kwargs):
                with self.assertRaises(ValueError):
                    self.processor.apply_chat_template(
                        conv, tokenize=True, processor_kwargs=proc_kwargs, **call_kwargs
                    )
