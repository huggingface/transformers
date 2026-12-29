# Copyright 2019-present, the HuggingFace Inc. team.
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
import warnings
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pytest

from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutputWithPast, ModelOutput
from transformers.testing_utils import require_torch
from transformers.utils import (
    can_return_tuple,
    expand_dims,
    filter_out_non_signature_kwargs,
    flatten_dict,
    is_torch_available,
    reshape,
    squeeze,
    to_py_obj,
    transpose,
)
from transformers.utils.generic import retry, torch_float


if is_torch_available():
    import torch


class GenericTester(unittest.TestCase):
    def test_flatten_dict(self):
        input_dict = {
            "task_specific_params": {
                "summarization": {"length_penalty": 1.0, "max_length": 128, "min_length": 12, "num_beams": 4},
                "summarization_cnn": {"length_penalty": 2.0, "max_length": 142, "min_length": 56, "num_beams": 4},
                "summarization_xsum": {"length_penalty": 1.0, "max_length": 62, "min_length": 11, "num_beams": 6},
            }
        }
        expected_dict = {
            "task_specific_params.summarization.length_penalty": 1.0,
            "task_specific_params.summarization.max_length": 128,
            "task_specific_params.summarization.min_length": 12,
            "task_specific_params.summarization.num_beams": 4,
            "task_specific_params.summarization_cnn.length_penalty": 2.0,
            "task_specific_params.summarization_cnn.max_length": 142,
            "task_specific_params.summarization_cnn.min_length": 56,
            "task_specific_params.summarization_cnn.num_beams": 4,
            "task_specific_params.summarization_xsum.length_penalty": 1.0,
            "task_specific_params.summarization_xsum.max_length": 62,
            "task_specific_params.summarization_xsum.min_length": 11,
            "task_specific_params.summarization_xsum.num_beams": 6,
        }

        self.assertEqual(flatten_dict(input_dict), expected_dict)

    def test_torch_float(self):
        result = torch_float(9.797958971132712)
        self.assertIsInstance(result, float)
        self.assertEqual(result, 9.797958971132712)

    def test_transpose_numpy(self):
        x = np.random.randn(3, 4)
        self.assertTrue(np.allclose(transpose(x), x.transpose()))

        x = np.random.randn(3, 4, 5)
        self.assertTrue(np.allclose(transpose(x, axes=(1, 2, 0)), x.transpose((1, 2, 0))))

    @require_torch
    def test_transpose_torch(self):
        x = np.random.randn(3, 4)
        t = torch.tensor(x)
        self.assertTrue(np.allclose(transpose(x), transpose(t).numpy()))

        x = np.random.randn(3, 4, 5)
        t = torch.tensor(x)
        self.assertTrue(np.allclose(transpose(x, axes=(1, 2, 0)), transpose(t, axes=(1, 2, 0)).numpy()))

    @require_torch
    def test_reshape_torch(self):
        x = np.random.randn(3, 4)
        t = torch.tensor(x)
        self.assertTrue(np.allclose(reshape(x, (4, 3)), reshape(t, (4, 3)).numpy()))

        x = np.random.randn(3, 4, 5)
        t = torch.tensor(x)
        self.assertTrue(np.allclose(reshape(x, (12, 5)), reshape(t, (12, 5)).numpy()))

    @require_torch
    def test_squeeze_torch(self):
        x = np.random.randn(1, 3, 4)
        t = torch.tensor(x)
        self.assertTrue(np.allclose(squeeze(x), squeeze(t).numpy()))

        x = np.random.randn(1, 4, 1, 5)
        t = torch.tensor(x)
        self.assertTrue(np.allclose(squeeze(x, axis=2), squeeze(t, axis=2).numpy()))

    def test_expand_dims_numpy(self):
        x = np.random.randn(3, 4)
        self.assertTrue(np.allclose(expand_dims(x, axis=1), np.expand_dims(x, axis=1)))

    @require_torch
    def test_expand_dims_torch(self):
        x = np.random.randn(3, 4)
        t = torch.tensor(x)
        self.assertTrue(np.allclose(expand_dims(x, axis=1), expand_dims(t, axis=1).numpy()))

    def test_to_py_obj_native(self):
        self.assertTrue(to_py_obj(1) == 1)
        self.assertTrue(to_py_obj([1, 2, 3]) == [1, 2, 3])
        self.assertTrue(to_py_obj([((1.0, 1.1), 1.2), (2, 3)]) == [[[1.0, 1.1], 1.2], [2, 3]])

    def test_to_py_obj_numpy(self):
        x1 = [[1, 2, 3], [4, 5, 6]]
        t1 = np.array(x1)
        self.assertTrue(to_py_obj(t1) == x1)

        x2 = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        t2 = np.array(x2)
        self.assertTrue(to_py_obj(t2) == x2)

        self.assertTrue(to_py_obj([t1, t2]) == [x1, x2])

    @require_torch
    def test_to_py_obj_torch(self):
        x1 = [[1, 2, 3], [4, 5, 6]]
        t1 = torch.tensor(x1)
        self.assertTrue(to_py_obj(t1) == x1)

        x2 = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        t2 = torch.tensor(x2)
        self.assertTrue(to_py_obj(t2) == x2)

        self.assertTrue(to_py_obj([t1, t2]) == [x1, x2])

    def test_model_output_subclass(self):
        # testing with “dict-like init” case
        out = CausalLMOutputWithPast({"logits": torch.ones(2, 3, 4)})
        self.assertNotEqual(out["logits"], None)
        self.assertEqual(out.loss, None)
        self.assertEqual(len(out.to_tuple()), 1)

        # testing with dataclass init case
        out = CausalLMOutputWithPast(logits=torch.ones(2, 3, 4))
        self.assertNotEqual(out["logits"], None)
        self.assertEqual(out.loss, None)
        self.assertEqual(len(out.to_tuple()), 1)

        # testing with updating a previously-None key after init with attribute assignment
        out = CausalLMOutputWithPast(logits=torch.ones(2, 3, 4))
        out.loss = torch.tensor(0.5)
        self.assertEqual(out.loss, torch.tensor(0.5))
        self.assertEqual(len(out.to_tuple()), 2)

        # testing with updating a previously-None key after init with dictionary assignment
        out = CausalLMOutputWithPast(logits=torch.ones(2, 3, 4))
        out["loss"] = torch.tensor(0.5)
        self.assertEqual(out.loss, torch.tensor(0.5))
        self.assertEqual(len(out.to_tuple()), 2)

    @require_torch
    def test_register_model_output_pytree_node_skipped_during_compile(self):
        # Regression test: on AMD CI (PyTorch 2.8.0+rocm), `set.__contains__` is not
        # traceable by TorchDynamo. `_register_model_output_pytree_node` must return
        # early when called inside a compiled context, before touching the set.
        from transformers.utils.generic import _register_model_output_pytree_node

        @dataclass
        class DummyOutput(ModelOutput):
            last_hidden_state: "torch.Tensor" = None

        # Eager registration works normally
        _register_model_output_pytree_node(DummyOutput)

        # Simulate being inside torch.compile — must not raise
        with patch("torch.compiler.is_compiling", return_value=True):
            _register_model_output_pytree_node(DummyOutput)


class ValidationDecoratorTester(unittest.TestCase):
    def test_cases_no_warning(self):
        with warnings.catch_warnings(record=True) as raised_warnings:
            warnings.simplefilter("always")

            # basic test
            @filter_out_non_signature_kwargs()
            def func1(a):
                return a

            result = func1(1)
            self.assertEqual(result, 1)

            # include extra kwarg
            @filter_out_non_signature_kwargs(extra=["extra_arg"])
            def func2(a, **kwargs):
                return a, kwargs

            a, kwargs = func2(1)
            self.assertEqual(a, 1)
            self.assertEqual(kwargs, {})

            a, kwargs = func2(1, extra_arg=2)
            self.assertEqual(a, 1)
            self.assertEqual(kwargs, {"extra_arg": 2})

            # multiple extra kwargs
            @filter_out_non_signature_kwargs(extra=["extra_arg", "extra_arg2"])
            def func3(a, **kwargs):
                return a, kwargs

            a, kwargs = func3(2)
            self.assertEqual(a, 2)
            self.assertEqual(kwargs, {})

            a, kwargs = func3(3, extra_arg2=3)
            self.assertEqual(a, 3)
            self.assertEqual(kwargs, {"extra_arg2": 3})

            a, kwargs = func3(1, extra_arg=2, extra_arg2=3)
            self.assertEqual(a, 1)
            self.assertEqual(kwargs, {"extra_arg": 2, "extra_arg2": 3})

            # Check that no warnings were raised
            self.assertEqual(len(raised_warnings), 0, f"Warning raised: {[w.message for w in raised_warnings]}")

    def test_cases_with_warnings(self):
        @filter_out_non_signature_kwargs()
        def func1(a):
            return a

        with self.assertWarns(UserWarning):
            func1(1, extra_arg=2)

        @filter_out_non_signature_kwargs(extra=["extra_arg"])
        def func2(a, **kwargs):
            return kwargs

        with self.assertWarns(UserWarning):
            kwargs = func2(1, extra_arg=2, extra_arg2=3)
        self.assertEqual(kwargs, {"extra_arg": 2})

        @filter_out_non_signature_kwargs(extra=["extra_arg", "extra_arg2"])
        def func3(a, **kwargs):
            return kwargs

        with self.assertWarns(UserWarning):
            kwargs = func3(1, extra_arg=2, extra_arg2=3, extra_arg3=4)
        self.assertEqual(kwargs, {"extra_arg": 2, "extra_arg2": 3})


@require_torch
class CanReturnTupleDecoratorTester(unittest.TestCase):
    def _get_model(self, config, store_config=True, raise_in_forward=False):
        # Simple model class for testing can_return_tuple decorator.
        class SimpleTestModel(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                if store_config:
                    self.config = config

            @can_return_tuple
            def forward(self, x):
                if raise_in_forward:
                    raise ValueError("Test error")
                return BaseModelOutput(
                    last_hidden_state=x,
                    hidden_states=None,
                    attentions=None,
                )

        return SimpleTestModel(config)

    def test_decorator_eager(self):
        """Test that the can_return_tuple decorator works with eager mode."""

        # test nothing is set
        config = PreTrainedConfig()
        model = self._get_model(config)
        inputs = torch.tensor(10)
        output = model(inputs)
        self.assertIsInstance(
            output, BaseModelOutput, "output should be a BaseModelOutput when return_dict is not set"
        )

        # test all explicit cases
        for config_return_dict in [True, False, None]:
            for return_dict in [True, False, None]:
                config = PreTrainedConfig(return_dict=config_return_dict)
                model = self._get_model(config)
                output = model(torch.tensor(10), return_dict=return_dict)

                expected_type = (
                    tuple
                    if return_dict is False
                    else (tuple if config_return_dict is False and return_dict is None else BaseModelOutput)
                )
                if config_return_dict is None and return_dict is None:
                    expected_type = tuple
                message = f"output should be a {expected_type.__name__} when config.return_dict={config_return_dict} and return_dict={return_dict}"
                self.assertIsInstance(output, expected_type, message)

    @pytest.mark.torch_compile_test
    def test_decorator_compiled(self):
        """Test that the can_return_tuple decorator works with compiled mode."""
        config = PreTrainedConfig()

        # Output object
        model = self._get_model(config)
        compiled_model = torch.compile(model)
        output = compiled_model(torch.tensor(10))
        self.assertIsInstance(output, BaseModelOutput)

        # Tuple output
        model = self._get_model(config)
        compiled_model = torch.compile(model)
        output = compiled_model(torch.tensor(10), return_dict=False)
        self.assertIsInstance(output, tuple)

    @pytest.mark.torch_export_test
    def test_decorator_torch_export(self):
        """Test that the can_return_tuple decorator works with torch.export."""
        config = PreTrainedConfig()
        model = self._get_model(config)
        torch.export.export(model, args=(torch.tensor(10),))

    def test_attribute_cleanup(self):
        """Test that the `_is_top_level_module` attribute is removed after the forward call."""

        config = PreTrainedConfig(return_dict=False)
        inputs = torch.tensor(10)

        # working case
        model = self._get_model(config)
        output = model(inputs)

        self.assertIsInstance(output, tuple)
        for name, module in model.named_modules():
            self.assertFalse(
                hasattr(module, "_is_top_level_module"),
                f"Module `{name}` should not have `_is_top_level_module` attribute",
            )

        # model without config
        no_config_model = self._get_model(config, store_config=False)
        output = no_config_model(inputs)

        self.assertIsInstance(output, BaseModelOutput)
        for name, module in no_config_model.named_modules():
            self.assertFalse(
                hasattr(module, "_is_top_level_module"),
                f"Module `{name}` should not have `_is_top_level_module` attribute",
            )

        # model with raise in forward
        model_with_raise = self._get_model(config, raise_in_forward=True)
        with self.assertRaises(ValueError):
            model_with_raise(inputs)

        for name, module in model_with_raise.named_modules():
            self.assertFalse(
                hasattr(module, "_is_top_level_module"),
                f"Module `{name}` should not have `_is_top_level_module` attribute",
            )


class RetryTest(unittest.TestCase):
    def test_succeeds_on_first_attempt(self):
        """Test that retry returns immediately when the wrapped call succeeds."""

        @retry(max_retries=3, exceptions=(ValueError,))
        def succeed():
            return "ok"

        self.assertEqual(succeed(), "ok")

    @patch("transformers.utils.generic.time.sleep")
    def test_retries_then_succeeds(self, mock_sleep):
        """Test that retry sleeps and eventually returns after transient failures."""

        call_count = 0

        @retry(max_retries=3, initial_delay=1.0, jitter=False, exceptions=(ValueError,))
        def fail_twice():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient")
            return "recovered"

        self.assertEqual(fail_twice(), "recovered")
        self.assertEqual(call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("transformers.utils.generic.time.sleep")
    def test_raises_after_max_retries(self, mock_sleep):
        """Test that retry re-raises the configured exception after exhausting retries."""

        @retry(max_retries=2, initial_delay=0.1, jitter=False, exceptions=(RuntimeError,))
        def always_fail():
            raise RuntimeError("permanent")

        with self.assertRaises(RuntimeError, msg="permanent"):
            always_fail()
        self.assertEqual(mock_sleep.call_count, 1)

    @patch("transformers.utils.generic.time.sleep")
    def test_non_matching_exception_propagates_immediately(self, mock_sleep):
        """Test that retry does not intercept exceptions outside the configured set."""

        @retry(max_retries=5, exceptions=(ValueError,))
        def raise_type_error():
            raise TypeError("wrong type")

        with self.assertRaises(TypeError):
            raise_type_error()
        self.assertEqual(mock_sleep.call_count, 0)

    @patch("transformers.utils.generic.time.sleep")
    def test_exponential_backoff(self, mock_sleep):
        """Test that retry doubles the delay between attempts when jitter is disabled."""

        call_count = 0

        @retry(max_retries=4, initial_delay=1.0, max_delay=10.0, jitter=False, exceptions=(ValueError,))
        def fail_thrice():
            nonlocal call_count
            call_count += 1
            if call_count < 4:
                raise ValueError("retry")
            return "done"

        fail_thrice()
        delays = [call[0][0] for call in mock_sleep.call_args_list]
        self.assertEqual(delays, [1.0, 2.0, 4.0])

    @patch("transformers.utils.generic.time.sleep")
    def test_max_delay_cap(self, mock_sleep):
        """Test that retry caps exponential backoff at the configured maximum delay."""

        call_count = 0

        @retry(max_retries=5, initial_delay=8.0, max_delay=10.0, jitter=False, exceptions=(ValueError,))
        def fail_four():
            nonlocal call_count
            call_count += 1
            if call_count < 5:
                raise ValueError("retry")
            return "done"

        fail_four()
        delays = [call[0][0] for call in mock_sleep.call_args_list]
        # 8.0, then min(16, 10)=10, min(20, 10)=10, min(20, 10)=10
        self.assertEqual(delays, [8.0, 10.0, 10.0, 10.0])

    def test_preserves_function_metadata(self):
        """Test that retry preserves the wrapped function metadata."""

        @retry(exceptions=(ValueError,))
        def my_func():
            """My docstring."""
            pass

        self.assertEqual(my_func.__name__, "my_func")
        self.assertEqual(my_func.__doc__, "My docstring.")


@require_torch
class MergeWithConfigDefaultsTester(unittest.TestCase):
    def _make_dummy(self, use_cache_default=True, training=True, is_activation_checkpointing=False):
        from transformers.utils.generic import merge_with_config_defaults

        class DummyConfig:
            pass

        class DummyModel:
            def __init__(self):
                self.config = DummyConfig()
                if use_cache_default is not None:
                    self.config.use_cache = use_cache_default
                self.training = training
                self.is_activation_checkpointing = is_activation_checkpointing

            @merge_with_config_defaults
            def forward(self, x, use_cache=None):
                return use_cache

        return DummyModel()

    def test_eval_uses_config_default(self):
        model = self._make_dummy(use_cache_default=True, training=False)
        self.assertTrue(model.forward(0))

    def test_train_disables_config_default(self):
        model = self._make_dummy(use_cache_default=True, training=True)
        self.assertFalse(model.forward(0))

    def test_train_keeps_explicit_use_cache_kwarg(self):
        model = self._make_dummy(use_cache_default=True, training=True)
        self.assertTrue(model.forward(0, use_cache=True))

    def test_train_keeps_explicit_use_cache_positional(self):
        model = self._make_dummy(use_cache_default=True, training=True)
        self.assertTrue(model.forward(0, True))

    def test_train_missing_config_default_stays_none(self):
        model = self._make_dummy(use_cache_default=None, training=True)
        self.assertIsNone(model.forward(0))

    def test_train_activation_checkpointing_only_warns_when_explicit(self):
        from transformers.testing_utils import CaptureLogger
        from transformers.utils import logging

        logger = logging.get_logger("transformers.utils.generic")
        logger.warning_once.cache_clear()
        model = self._make_dummy(use_cache_default=True, training=True, is_activation_checkpointing=True)
        with CaptureLogger(logger) as cl:
            self.assertFalse(model.forward(0))
        self.assertEqual(cl.out, "")

        logger.warning_once.cache_clear()
        with CaptureLogger(logger) as cl:
            self.assertFalse(model.forward(0, use_cache=True))
        self.assertIn("`use_cache=True` is incompatible with gradient checkpointing", cl.out)
        logger.warning_once.cache_clear()
