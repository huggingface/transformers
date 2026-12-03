# Copyright 2025 The HuggingFace Team. All rights reserved.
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

# Run the test: CUDA_VISIBLE_DEVICES=0 RUN_SLOW=1 pytest -sv tests/kernels/test_kernels.py


import copy
import os
import sys
import tempfile
import types
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized

from tests.test_memory_cleanup_mixin import MemoryCleanupTestCase
from transformers import AutoModelForCausalLM, AutoTokenizer, KernelConfig
from transformers.integrations.hub_kernels import (
    _HUB_KERNEL_MAPPING,
    _KERNEL_MODULE_MAPPING,
    is_kernel,
    lazy_load_kernel,
    load_and_register_attn_kernel,
    use_kernel_func_from_hub_with_fallback,
)
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.monkey_patching import clear_patch_mapping, get_patch_mapping, register_patch_mapping
from transformers.testing_utils import (
    TestCasePlus,
    require_accelerate,
    require_kernels,
    require_rocm,
    require_torch_accelerator,
    slow,
    torch_device,
)
from transformers.utils.import_utils import get_device_type, is_kernels_available
from transformers.utils.kernel_config import add_to_mapping_local


if is_kernels_available():
    from kernels import LayerRepository, LocalLayerRepository, Mode, kernelize, use_kernel_mapping
    from kernels._internals.validate import DigestValidator

    import transformers.integrations.hub_kernels as hub_kernels_pkg


@slow
@require_torch_accelerator
@require_kernels
class TestHubKernels(MemoryCleanupTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model_id = "unsloth/Llama-3.2-1B-Instruct"
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model_id)
        cls.model_kernelized = AutoModelForCausalLM.from_pretrained(
            cls.model_id, use_kernels=True, device_map=torch_device
        )
        cls.model_not_kernelized = AutoModelForCausalLM.from_pretrained(
            cls.model_id, use_kernels=False, device_map=torch_device
        )
        cls.input = "Hello"

    @classmethod
    def tearDownClass(cls):
        # Clear any temporary kernel module cache entries populated by tests; the mixin drops the two models.
        keys_to_remove = [
            k for k, v in list(_KERNEL_MODULE_MAPPING.items()) if v is None or isinstance(v, types.ModuleType)
        ]
        for k in keys_to_remove:
            _KERNEL_MODULE_MAPPING.pop(k, None)
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        self._pre_test_patch_mapping = get_patch_mapping()

    def tearDown(self):
        # Restore monkey patch state to avoid leaking kernel patches across tests.
        clear_patch_mapping()
        if self._pre_test_patch_mapping:
            register_patch_mapping(self._pre_test_patch_mapping)
        super().tearDown()

    def test_forward(self):
        tokenized_input = self.tokenizer(self.input, return_tensors="pt").input_ids.to(self.model_kernelized.device)
        output_ = self.model_kernelized.generate(tokenized_input, max_new_tokens=10, do_sample=False)
        output = self.tokenizer.decode(output_[0], skip_special_tokens=True)

        self.EXPECTED_OUTPUT = set()
        self.EXPECTED_OUTPUT.add("Hello, I'm looking for a reliable and trustworthy online")
        self.EXPECTED_OUTPUT.add("Hello! I'm excited to be a part of this")

        self.assertTrue(output in self.EXPECTED_OUTPUT)

    @require_rocm
    def test_rocm_rotary_kernel_forward_matches_baseline(self):
        """
        Regression test for the ROCm `rotary_pos_emb` function kernel (`kernels-community/aiter-rope`).

        On ROCm, `use_kernels=True` dispatches `apply_rotary_pos_emb` to the `aiter-rope` shim. A stale shim
        (e.g. the dropped `position_ids` signature mismatch fixed in
        https://github.com/huggingface/transformers/pull/46810) only blows up at runtime here, so comparing the
        kernelized forward against the non-kernelized baseline catches such breakages.
        """
        tokenized_input = self.tokenizer(self.input, return_tensors="pt").input_ids.to(torch_device)
        with torch.no_grad():
            kernelized_out = self.model_kernelized(tokenized_input).logits
            baseline_out = self.model_not_kernelized(tokenized_input).logits

        torch.testing.assert_close(baseline_out, kernelized_out, atol=1e-3, rtol=1e-3)

    def test_getter_use_kernels(self):
        self.assertTrue(self.model_kernelized.use_kernels)
        self.assertFalse(self.model_not_kernelized.use_kernels)

    def assert_kernelized_forward_is_different(self, kernelized_model, not_kernelized_model):
        """
        Iterate over modules and check if the forward method is different between
        the kernelized and not kernelized models. Break on first difference, else continue.
        Finally, assert that at least one forward is different.
        """
        found_difference = False
        for (name1, module1), (name2, module2) in zip(
            kernelized_model.named_modules(), not_kernelized_model.named_modules()
        ):
            # Only compare modules with the same name
            if name1 != name2:
                continue
            # Check if both modules have a 'forward' attribute
            if hasattr(module1, "forward") and hasattr(module2, "forward"):
                # Compare the code objects of the forward methods
                code1 = getattr(module1.forward, "__code__", None)
                code2 = getattr(module2.forward, "__code__", None)
                if code1 is not None and code2 is not None:
                    if code1 is not code2:
                        found_difference = True
                        break
        self.assertTrue(
            found_difference,
            "No module's forward method was different between kernelized and not kernelized models.",
        )

    def assert_kernelized_forward_is_the_same(self, model_1, model_2):
        """
        Iterate over modules and check if the forward method is the same between
        the kernelized and not kernelized models. Break on first difference, else continue.
        Finally, assert that at least one forward is the same.
        """
        no_difference = True
        for (name1, module1), (name2, module2) in zip(model_1.named_modules(), model_2.named_modules()):
            # Only compare modules with the same name
            if name1 != name2:
                continue
            # Check if both modules have a 'forward' attribute
            if hasattr(module1, "forward") and hasattr(module2, "forward"):
                # Compare the code objects of the forward methods
                code1 = getattr(module1.forward, "__code__", None)
                code2 = getattr(module2.forward, "__code__", None)
                if code1 is not None and code2 is not None:
                    if code1 != code2:
                        no_difference = False
                        break
        self.assertTrue(
            no_difference,
            "All module's forward methods were the same between the two models",
        )

    def test_kernelize(self):
        model = copy.deepcopy(self.model_not_kernelized)
        kernelize(model, mode=Mode.INFERENCE, device=get_device_type(model.device))
        self.assert_kernelized_forward_is_different(model, self.model_not_kernelized)
        self.assert_kernelized_forward_is_the_same(model, self.model_kernelized)
        del model

    def test_setter_use_kernels(self):
        model = copy.deepcopy(self.model_not_kernelized)
        model.use_kernels = True
        self.assertTrue(model.use_kernels)
        self.assert_kernelized_forward_is_different(model, self.model_not_kernelized)
        self.assert_kernelized_forward_is_the_same(model, self.model_kernelized)
        del model

    def test_unkernelize(self):
        model = copy.deepcopy(self.model_kernelized)
        self.assertTrue(model.use_kernels)

        # Collect modules whose forwards can be replaced by kernels
        kernel_modules = [module for _, module in model.named_modules() if hasattr(type(module), "kernel_layer_name")]
        self.assertTrue(kernel_modules)
        self.assertTrue(any(module.forward.__func__ is not type(module).forward for module in kernel_modules))

        # Disable kernels == "unkernelize"
        model.use_kernels = False

        self.assertFalse(model.use_kernels)
        self.assertIsNone(model.kernels_mode)

        # We are back to the original fwds
        for module in kernel_modules:
            self.assertIs(module.forward.__func__, type(module).forward)

        del model

    def test_kernels_mapping(self):
        kernel_config = KernelConfig(kernel_mapping={"RMSNorm": "kernels-community/layer-norm:LlamaRMSNorm"})
        model = AutoModelForCausalLM.from_pretrained(
            "unsloth/Llama-3.2-1B-Instruct", use_kernels=True, device_map=torch_device, kernel_config=kernel_config
        )

        EXPECTED_OUTPUT = set()
        EXPECTED_OUTPUT.add("Hello, I'm looking for a reliable and trustworthy online")

        tokenized_input = self.tokenizer(self.input, return_tensors="pt").input_ids.to(model.device)
        output = model.generate(tokenized_input, max_new_tokens=10, do_sample=False)
        output = self.tokenizer.decode(output[0], skip_special_tokens=True)
        self.assertTrue(output in EXPECTED_OUTPUT)

        del model

    def test_kernels_mapping_explicit_version(self):
        kernel_config = KernelConfig(
            kernel_mapping={"RMSNorm": ("kernels-community/layer-norm:LlamaRMSNorm", {"version": 1})}
        )
        model = AutoModelForCausalLM.from_pretrained(
            "unsloth/Llama-3.2-1B-Instruct", use_kernels=True, device_map=torch_device, kernel_config=kernel_config
        )

        EXPECTED_OUTPUT = set()
        EXPECTED_OUTPUT.add("Hello, I'm looking for a reliable and trustworthy online")

        tokenized_input = self.tokenizer(self.input, return_tensors="pt").input_ids.to(model.device)
        output = model.generate(tokenized_input, max_new_tokens=10, do_sample=False)
        output = self.tokenizer.decode(output[0], skip_special_tokens=True)
        self.assertTrue(output in EXPECTED_OUTPUT)

        del model

    def test_kernels_mapping_functions_registration(self):
        kernel_config = KernelConfig(
            kernel_mapping={"rotary_pos_emb": ("kernels-community/rotary:apply_rotary_transformers", {"version": 2})}
        )

        # Functions would previously raise if not properly handled
        model = AutoModelForCausalLM.from_pretrained(
            "unsloth/Llama-3.2-1B-Instruct", use_kernels=True, device_map=torch_device, kernel_config=kernel_config
        )

        # Sanity checks making sure it is really been found / registered under the model
        self.assertIn("rotary_pos_emb", model.kernel_config.registered_layer_names.values())
        self.assertTrue(any(name.endswith(".rotary_pos_emb") for name in model.kernel_config.registered_layer_names))

        del model

    def test_kernels_mapping_no_inherit(self):
        kernel_config = KernelConfig(
            kernel_mapping={
                "RMSNorm": (
                    "kernels-community/layer-norm:LlamaRMSNorm",
                    {"version": 1},
                )
            },
            # Force to only inherit the mapping ^
            inherit_mapping=False,
        )

        model = AutoModelForCausalLM.from_pretrained(
            "unsloth/Llama-3.2-1B-Instruct", use_kernels=True, device_map=torch_device, kernel_config=kernel_config
        )
        first_rms_norm = model.model.layers[0].input_layernorm
        first_self_attn = model.model.layers[0].self_attn

        # RoPE should still be registered under attn
        self.assertIn("rotary_pos_emb", getattr(first_self_attn, "_kernel_funcs", {}))
        first_rope = first_self_attn._kernel_funcs["rotary_pos_emb"]

        # Check kernelization by fwd matching
        self.assertIsNot(first_rms_norm.forward.__func__, type(first_rms_norm).forward)  # exchanged
        self.assertIs(first_rope.forward.__func__, type(first_rope).forward)  # not exchanged

        del model

    def test_kernelize_without_compatible_build(self):
        model = AutoModelForCausalLM.from_pretrained(self.model_id, use_kernels=False, device_map=torch_device)
        # This repo only has torch 2.4 builds, so no build variant is compatible with this system
        repo = LayerRepository(repo_id="kernels-test/only-torch-2.4", layer_name="Silu", revision="main")
        with use_kernel_mapping({"SiLU": {model.device.type: repo}}, inherit_mapping=False):
            # Would previously raise a `FileNotFoundError` instead of keeping the original layer
            hub_kernels_pkg.kernelize(model, mode=Mode.INFERENCE)
        first_act_fn = model.model.layers[0].mlp.act_fn

        self.assertTrue(model.use_kernels)
        self.assertIs(first_act_fn.forward.__func__, type(first_act_fn).forward)  # not exchanged

        del model

    def test_kernel_fusion(self):
        model_id = "michaelbenayoun/qwen3-tiny-4kv-heads-4layers-random"
        kernel_config = KernelConfig(
            {
                (
                    ("RMSNorm", "model.layers.*.post_attention_layernorm"),
                    ("MLP", "model.layers.*.mlp"),
                ): (
                    "AntonV/dummy-rmsnorm-mlp-with-transformations-and-init:RMSNormMLP",
                    {"revision": "4a46a59cc7e02bf54a09f8c8a10e4ce209756029", "trust_remote_code": True},
                ),
            }
        )

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        inputs = tokenizer("Hello, how are you?", return_tensors="pt")

        baseline = AutoModelForCausalLM.from_pretrained(model_id, use_kernels=True, device_map=torch_device)
        baseline.eval()
        inputs = {k: v.to(torch_device) for k, v in inputs.items()}
        with torch.no_grad():
            baseline_out = baseline(**inputs).logits
        del baseline

        # It would mismatch in its digest validation but the kernel is not production ready anyways
        with patch.object(DigestValidator, "validate_kernel", return_value=None):
            fused = AutoModelForCausalLM.from_pretrained(
                model_id,
                use_kernels=True,
                kernel_config=kernel_config,
                device_map=torch_device,
            )

        with torch.no_grad():
            fused_out = fused(**inputs).logits

        torch.testing.assert_close(baseline_out, fused_out, atol=1e-4, rtol=1e-4)

        decoder_layers = [
            (name, m)
            for name, m in fused.named_modules()
            if hasattr(m, "post_attention_layernorm") and hasattr(m, "mlp")
        ]
        self.assertTrue(len(decoder_layers) > 0, "No decoder layers found")
        for name, layer in decoder_layers:
            self.assertIsInstance(
                layer.mlp,
                torch.nn.Identity,
                f"{name}.mlp should be nn.Identity after fusion",
            )
            self.assertTrue(
                hasattr(layer.post_attention_layernorm, "kernel_layer_name")
                or hasattr(type(layer.post_attention_layernorm), "kernel_layer_name"),
                f"{name}.post_attention_layernorm should carry kernel_layer_name after fusion",
            )

        del fused

    def test_kernel_replacement_with_layout(self):
        model_id = "michaelbenayoun/qwen3-tiny-4kv-heads-4layers-random"
        kernel_config = KernelConfig(
            {
                "RMSNorm": (
                    "AntonV/dummy-rmsnorm-kernel-with-init:CustomRMSNorm",
                    {"revision": "e5dcd4fe743b81fa2b065964ef9a108107496c4f", "trust_remote_code": True},
                )
            }
        )

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        inputs = tokenizer("Hello, how are you?", return_tensors="pt")

        baseline = AutoModelForCausalLM.from_pretrained(model_id, use_kernels=True, device_map=torch_device)
        baseline.eval()
        inputs = {k: v.to(torch_device) for k, v in inputs.items()}
        original_rmsnorm_cls = type(next(m for m in baseline.modules() if "RMSNorm" in type(m).__name__))
        with torch.no_grad():
            baseline_out = baseline(**inputs).logits
        del baseline

        model = AutoModelForCausalLM.from_pretrained(
            model_id, use_kernels=True, kernel_config=kernel_config, device_map=torch_device
        )
        model.eval()
        with torch.no_grad():
            model_out = model(**inputs).logits

        torch.testing.assert_close(baseline_out, model_out, atol=1e-4, rtol=1e-4)

        replaced = [m for m in model.modules() if hasattr(type(m), "kernel_layer_name")]
        self.assertTrue(len(replaced) > 0, "No replaced kernel layout modules found")
        for m in replaced:
            self.assertNotIsInstance(m, original_rmsnorm_cls)

        del model

    def test_faulty_fusion_incomplete_pattern(self):
        model_id = "michaelbenayoun/qwen3-tiny-4kv-heads-4layers-random"
        # "layers.*.post_attention_layernorm" is missing the leading "model." segment.
        # re.fullmatch("layers.\w+", "model.layers.0") returns None, so no module
        # is ever matched and the function raises ValueError.
        kernel_config = KernelConfig(
            {
                (
                    ("RMSNorm", "layers.*.post_attention_layernorm"),
                    ("MLP", "layers.*.mlp"),
                ): (
                    "AntonV/dummy-rmsnorm-mlp-with-transformations-and-init:RMSNormMLP",
                    {"revision": "4a46a59cc7e02bf54a09f8c8a10e4ce209756029", "trust_remote_code": True},
                ),
            }
        )
        with patch.object(DigestValidator, "validate_kernel", return_value=None), self.assertRaises(ValueError):
            _ = AutoModelForCausalLM.from_pretrained(
                model_id,
                use_kernels=True,
                kernel_config=kernel_config,
                device_map=torch_device,
            )

    def test_faulty_kernel_mapping_layer_name(self):
        kernel_config = KernelConfig(kernel_mapping={"RMSNorm1": "kernels-community/layer-norm:LlamaRMSNorm"})
        with self.assertRaises(ValueError):
            _ = AutoModelForCausalLM.from_pretrained(
                "unsloth/Llama-3.2-1B-Instruct", use_kernels=True, device_map=torch_device, kernel_config=kernel_config
            )

    def test_faulty_kernel_mapping_type(self):
        kernel_config = KernelConfig(kernel_mapping={"RMSNorm": 1})
        with self.assertRaises(ValueError):
            _ = AutoModelForCausalLM.from_pretrained(
                "unsloth/Llama-3.2-1B-Instruct", use_kernels=True, device_map=torch_device, kernel_config=kernel_config
            )


@require_kernels
class TestKernelsEnv(TestCasePlus):
    def test_disable_hub_kernels(self):
        import importlib

        original_state = hub_kernels_pkg.__dict__.copy()

        try:
            with patch.dict(os.environ, {"USE_HUB_KERNELS": "OFF"}):
                importlib.reload(hub_kernels_pkg)
                self.assertFalse(hub_kernels_pkg._kernels_enabled())
        finally:
            hub_kernels_pkg.__dict__.clear()
            hub_kernels_pkg.__dict__.update(original_state)

    def test_enable_hub_kernels(self):
        import importlib

        original_state = hub_kernels_pkg.__dict__.copy()

        try:
            with patch.dict(os.environ, {"USE_HUB_KERNELS": "ON"}):
                importlib.reload(hub_kernels_pkg)
                self.assertTrue(hub_kernels_pkg._kernels_enabled())
        finally:
            hub_kernels_pkg.__dict__.clear()
            hub_kernels_pkg.__dict__.update(original_state)


@require_kernels
class TestKernelUtilities(TestCasePlus):
    def test_is_kernel_regex(self):
        valid = [
            "org/model",
            "org/model@main",
            "org/model:my_func",
            "org/model@v1.2.3:my_func",
            "flash|org/model@rev:fn",
        ]
        invalid = [
            "org//model",
            "org/model:too:many",
            "org/model@rev:fn:extra",
            "/org/model",
            "org:model",
        ]
        for s in valid:
            self.assertTrue(is_kernel(s.split("|")[-1]))
        for s in invalid:
            self.assertFalse(is_kernel(s))

    @require_accelerate
    def test_kernelize_keeps_accelerate_hooks(self):
        from accelerate.hooks import ModelHook, add_hook_to_module

        class Model(torch.nn.Module):
            kernel_config = None
            device = torch.device("cpu")

            def __init__(self):
                super().__init__()
                self.norm = torch.nn.Identity()

        def kernel_forward(x):
            return x

        def fake_kernelize(model, **kwargs):
            model.norm.forward = kernel_forward

        model = Model()
        add_hook_to_module(model.norm, ModelHook())
        hooked_forward = model.norm.forward

        with patch.object(hub_kernels_pkg, "_kernels_kernelize", side_effect=fake_kernelize):
            hub_kernels_pkg.kernelize(model, mode=Mode.INFERENCE)

        self.assertIs(model.norm.forward, hooked_forward)
        self.assertIs(model.norm._old_forward, kernel_forward)

    def test_lazy_load_kernel_success_and_cache(self):
        sentinel = types.ModuleType("sentinel_kernel_module")

        def fake_get_kernel(repo_id, revision=None, version=None, allow_all_kernels=False):
            self.assertIn(repo_id, {"kernels-community/causal-conv1d"})
            self.assertFalse(allow_all_kernels)
            return sentinel

        patched_hub_mapping = copy.deepcopy(_HUB_KERNEL_MAPPING)
        patched_hub_mapping["causal-conv1d"] = {
            "repo_id": "kernels-community/causal-conv1d",
            "version": 1,
        }

        patched_module_mapping = copy.copy(_KERNEL_MODULE_MAPPING)
        patched_module_mapping.pop("causal-conv1d", None)

        with patch.dict(
            lazy_load_kernel.__globals__,
            {
                "_HUB_KERNEL_MAPPING": patched_hub_mapping,
                "_KERNEL_MODULE_MAPPING": patched_module_mapping,
                "get_kernel": fake_get_kernel,
                "ALLOW_ALL_KERNELS": False,
            },
        ):
            mod1 = lazy_load_kernel("causal-conv1d", mapping=patched_module_mapping)
            self.assertIs(mod1, sentinel)

            mod2 = lazy_load_kernel("causal-conv1d", mapping=patched_module_mapping)
            self.assertIs(mod2, sentinel)

    def test_lazy_load_kernel_unknown(self):
        name = "unknown-kernel-name"
        _KERNEL_MODULE_MAPPING.pop(name, None)
        mod = lazy_load_kernel(name)
        self.assertIsNone(mod)
        self.assertIn(name, _KERNEL_MODULE_MAPPING)
        # Cleanup cache entry to avoid growth across tests
        _KERNEL_MODULE_MAPPING.pop(name, None)

    def test_lazy_load_kernel_version(self):
        name = "causal-conv1d"
        version_spec = ">=0.0.4,<0.1.0"

        sentinel_mod = types.ModuleType("sentinel_kernel_module")
        call_count = {"n": 0}

        def fake_get_kernel(repo_id, revision=None, version=None, allow_all_kernels=False):
            call_count["n"] += 1
            self.assertEqual(repo_id, "kernels-community/causal-conv1d")
            self.assertIsNone(revision)
            self.assertEqual(version, version_spec)
            self.assertFalse(allow_all_kernels)
            return sentinel_mod

        patched_hub_mapping = copy.deepcopy(_HUB_KERNEL_MAPPING)
        patched_hub_mapping[name] = {
            "repo_id": "kernels-community/causal-conv1d",
            "version": version_spec,
        }

        patched_module_mapping = copy.copy(_KERNEL_MODULE_MAPPING)
        patched_module_mapping.pop(name, None)

        with patch.dict(
            lazy_load_kernel.__globals__,
            {
                "_HUB_KERNEL_MAPPING": patched_hub_mapping,
                "_KERNEL_MODULE_MAPPING": patched_module_mapping,
                "get_kernel": fake_get_kernel,
                "ALLOW_ALL_KERNELS": False,
            },
        ):
            mod1 = lazy_load_kernel(name, mapping=patched_module_mapping)
            mod2 = lazy_load_kernel(name, mapping=patched_module_mapping)

            self.assertIs(mod1, sentinel_mod)
            self.assertIs(mod2, sentinel_mod)
            self.assertEqual(call_count["n"], 1)

    def _make_fallback_func(self, torch_function):
        """Decorate `torch_function` with a fake original package installed, as if e.g. `fla` were available."""
        package_name = "fake_kernel_package"
        package = types.ModuleType(package_name)
        # Same name as the torch reference, but a different (recognisable) result and an extra kernel-only kwarg.
        package.fake_op = lambda hidden_states, weight, cu_seqlens=None: hidden_states * weight * 10

        with patch.dict(sys.modules, {package_name: package}):
            return use_kernel_func_from_hub_with_fallback("fake_op", package_name)(torch_function)

    def test_export_falls_back_to_torch_implementation(self):
        """Tests if a function decorated with use_kernel_func_from_hub_with_fallback is traced by `torch.export` as the
        original torch function and not the installed package's function, since the latter is generally not exportable.
        """

        def fake_op(hidden_states, weight, **kwargs):
            return hidden_states + weight

        decorated = self._make_fallback_func(fake_op)

        class Wrapper(torch.nn.Module):
            def forward(self, hidden_states, weight):
                return decorated(hidden_states, weight)

        inputs = (torch.ones(4), torch.full((4,), 3.0))
        package_result, torch_result = torch.full((4,), 30.0), torch.full((4,), 4.0)

        # Eager and `torch.compile` keep the package implementation ...
        self.assertTrue(torch.equal(decorated(*inputs), package_result))
        self.assertTrue(torch.equal(torch.compile(Wrapper(), fullgraph=True)(*inputs), package_result))
        # ... only `torch.export` swaps in the torch one.
        exported = torch.export.export(Wrapper(), inputs)
        self.assertTrue(torch.equal(exported.module()(*inputs), torch_result))

    def test_fallback_uses_torch_implementation_on_unsupported_devices(self):
        """Tests if inputs on a device the original package doesn't support, here CPU inputs with a CUDA-only
        `causal_conv1d` installed, use the original torch function instead of failing in the package."""

        def causal_conv1d_fn(hidden_states, weight, **kwargs):
            return hidden_states + weight

        def cuda_only_kernel(hidden_states, weight, **kwargs):
            if not hidden_states.is_cuda:
                raise RuntimeError("Expected x.is_cuda() to be true, but got false.")
            return hidden_states * weight

        package = types.ModuleType("causal_conv1d")
        package.causal_conv1d_fn = cuda_only_kernel
        with patch.dict(sys.modules, {"causal_conv1d": package}):
            decorated = use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")(causal_conv1d_fn)

        inputs = (torch.ones(4), torch.full((4,), 3.0))
        self.assertTrue(torch.equal(decorated(*inputs), torch.full((4,), 4.0)))
        with self.assertRaisesRegex(ValueError, "packed sequences"):
            decorated(*inputs, seq_idx=torch.zeros(1, 4, dtype=torch.int32))

    def test_fallback_resolves_function_from_package_root(self):
        """The package-root implementation takes precedence over the nested-module fallback."""
        package = types.ModuleType("optional_backend")
        optimized_function = MagicMock(return_value="optimized")
        package.optimized_function = optimized_function
        torch_function = MagicMock(return_value="torch")

        with (
            patch(
                "transformers.integrations.hub_kernels.use_kernel_forward_from_hub",
                return_value=lambda function: function,
            ),
            patch(
                "transformers.integrations.hub_kernels.importlib.import_module",
                return_value=package,
            ) as import_module,
        ):
            wrapped = use_kernel_func_from_hub_with_fallback(
                func_name="optimized_function",
                package="optional_backend",
                internal_path="ops.kernel",
            )(torch_function)

        self.assertEqual(wrapped(), "optimized")
        import_module.assert_called_once_with("optional_backend")

    @parameterized.expand(
        [
            (
                "explicit_path",
                "optimized_function",
                "optional_backend",
                "ops.kernel",
                "optional_backend.ops.kernel",
            ),
            (
                "mapped_path",
                "chunk_gated_delta_rule",
                "fla",
                None,
                "fla.ops.gated_delta_rule",
            ),
        ]
    )
    def test_fallback_imports_nested_module(
        self,
        case_name,
        func_name,
        package_name,
        internal_path,
        internal_module_name,
    ):
        """A nested implementation can be resolved from an explicit or registered module path."""
        package = types.ModuleType(package_name)
        internal_module = types.ModuleType(internal_module_name)
        optimized_function = MagicMock(return_value="optimized")
        setattr(internal_module, func_name, optimized_function)
        torch_function = MagicMock(return_value="torch")

        with (
            patch(
                "transformers.integrations.hub_kernels.use_kernel_forward_from_hub",
                return_value=lambda function: function,
            ),
            patch(
                "transformers.integrations.hub_kernels.importlib.import_module",
                side_effect=[package, internal_module],
            ) as import_module,
        ):
            wrapped = use_kernel_func_from_hub_with_fallback(
                func_name=func_name,
                package=package_name,
                internal_path=internal_path,
            )(torch_function)

        self.assertEqual(wrapped(), "optimized")
        self.assertEqual(
            [call.args[0] for call in import_module.call_args_list],
            [package_name, internal_module_name],
        )

    def test_fallback_uses_torch_when_nested_module_is_missing(self):
        """The reference implementation remains available when the nested module cannot be imported."""
        package = types.ModuleType("optional_backend")
        torch_function = MagicMock(return_value="torch")

        with (
            patch(
                "transformers.integrations.hub_kernels.use_kernel_forward_from_hub",
                return_value=lambda function: function,
            ),
            patch(
                "transformers.integrations.hub_kernels.importlib.import_module",
                side_effect=[package, ImportError],
            ),
        ):
            wrapped = use_kernel_func_from_hub_with_fallback(
                func_name="optimized_function",
                package="optional_backend",
                internal_path="ops.kernel",
            )(torch_function)

        self.assertEqual(wrapped(), "torch")

    def test_fallback_raises_on_packed_sequence_boundaries(self):
        """The reference implementation can't keep packed sequences apart, so it refuses their boundaries instead of
        silently dropping them. The package implementation takes them."""

        def fake_op(hidden_states, weight, **kwargs):
            return hidden_states * weight

        inputs = (torch.ones(4), torch.full((4,), 3.0))
        cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32)
        reference = use_kernel_func_from_hub_with_fallback("fake_op", "missing_kernel_package")(fake_op)

        self.assertTrue(torch.equal(reference(*inputs, cu_seqlens=None), torch.full((4,), 3.0)))
        with self.assertRaisesRegex(ValueError, "packed sequences"):
            reference(*inputs, cu_seqlens=cu_seqlens)
        with self.assertRaisesRegex(ValueError, "packed sequences"):
            reference(*inputs, seq_idx=torch.tensor([[0, 0, 1, 1]], dtype=torch.int32))
        self.assertTrue(
            torch.equal(self._make_fallback_func(fake_op)(*inputs, cu_seqlens=cu_seqlens), torch.full((4,), 30.0))
        )


@require_kernels
class TestAttentionKernelRegistration(TestCasePlus):
    def setUp(self):
        super().setUp()
        # Restore the global attention/mask mappings after each test so registered kernels don't leak into other tests
        for interface in (ALL_ATTENTION_FUNCTIONS, ALL_MASK_ATTENTION_FUNCTIONS):
            patcher = patch.dict(interface._global_mapping)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_trust_remote_code_for_attention_kernels(self):
        """
        Test that using an untrusted kernel (any repo outside `kernels-community`) as attention requires
        passing an expplicit `allow_all_kernels=True`
        """
        from transformers import LlamaConfig, LlamaModel
        from transformers.modeling_flash_attention_utils import FLASH_ATTN_KERNEL_FALLBACK

        config = LlamaConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64, vocab_size=100)
        model = LlamaModel(copy.deepcopy(config))
        untrusted_kernel = "untrusted/flash_attention_2"
        trusted_kernel = FLASH_ATTN_KERNEL_FALLBACK["flash_attention_2"]

        with tempfile.TemporaryDirectory() as tmpdirname:
            model.save_pretrained(tmpdirname)

            # Test that an untrusted kernel will raise an error without the flag
            with self.assertRaisesRegex(
                ValueError,
                "Kernel repository 'untrusted/flash_attention_2' could not verify publisher trust status. Set trust_remote_code=True or add the repository ID to the trust_remote_code allowlist to allow loading kernels from untrusted sources.",
            ):
                _ = LlamaModel.from_pretrained(tmpdirname, attn_implementation=untrusted_kernel)

            def dummy_lazy_import(*args, **kwargs):
                pass

            # Test that it works with the flag - though the repo does not exist, so patch the dispatch
            with patch("transformers.modeling_utils.lazy_import_flash_attention", dummy_lazy_import):
                model = LlamaModel.from_pretrained(
                    tmpdirname, attn_implementation=untrusted_kernel, allow_all_kernels=True
                )
                self.assertEqual(model.config._attn_implementation, untrusted_kernel)

            # Test that a trusted kernel does not need trust_remote_code
            model = LlamaModel.from_pretrained(tmpdirname, attn_implementation=trusted_kernel)
            self.assertEqual(model.config._attn_implementation, trusted_kernel)

    def test_load_and_register_flash_attn_like_kernel(self):
        kernel_obj = types.SimpleNamespace(flash_attn_varlen_func=lambda *a, **k: None)

        with (
            patch("transformers.integrations.hub_kernels.get_kernel", return_value=kernel_obj),
            patch("transformers.modeling_flash_attention_utils.lazy_import_flash_attention", return_value=None),
        ):
            attn_impl = "org/model"
            load_and_register_attn_kernel(attn_impl)
            self.assertIn(attn_impl, ALL_ATTENTION_FUNCTIONS.valid_keys())

    def test_load_and_register_named_function_kernel(self):
        def my_attention(*args, **kwargs):
            return None

        kernel_obj = types.SimpleNamespace(my_func=my_attention)
        with patch("transformers.integrations.hub_kernels.get_kernel", return_value=kernel_obj):
            attn_impl = "org/model:my_func"
            load_and_register_attn_kernel(attn_impl)
            self.assertIn(attn_impl, ALL_ATTENTION_FUNCTIONS.valid_keys())

    def test_lazy_import_flash_attention_retries_failed_kernel_load(self):
        import transformers.modeling_flash_attention_utils as fa_utils

        kernel_obj = types.SimpleNamespace(flash_attn_varlen_func=lambda *a, **k: None)
        attn_impl = "org/model"
        # The first load fails (e.g. a network error), the second one succeeds
        with (
            patch(
                "transformers.integrations.hub_kernels.get_kernel",
                side_effect=[RuntimeError("transient error"), kernel_obj],
            ),
            # Restore the loaded flash attention functions to avoid leaking them across tests
            patch.multiple(
                fa_utils,
                _loaded_implementation=fa_utils._loaded_implementation,
                _flash_fn=fa_utils._flash_fn,
                _flash_varlen_fn=fa_utils._flash_varlen_fn,
                _flash_with_kvcache_fn=fa_utils._flash_with_kvcache_fn,
                _pad_fn=fa_utils._pad_fn,
                _unpad_fn=fa_utils._unpad_fn,
                _process_flash_kwargs_fn=fa_utils._process_flash_kwargs_fn,
                _process_with_kvcache_kwargs_fn=fa_utils._process_with_kvcache_kwargs_fn,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "transient error"):
                fa_utils.lazy_import_flash_attention(attn_impl)
            self.assertNotIn(attn_impl, ALL_ATTENTION_FUNCTIONS.valid_keys())

            # The failed load is not cached: the kernel is loaded and registered on the next call
            fa_utils.lazy_import_flash_attention(attn_impl)
            self.assertIn(attn_impl, ALL_ATTENTION_FUNCTIONS.valid_keys())

    def test_add_to_mapping_local(self):
        repo_path = "/abs/path/kernel"
        compatible_mapping = {}
        add_to_mapping_local("RMSNorm", "cuda", f"{repo_path}:LlamaRMSNorm", Mode.INFERENCE, compatible_mapping)

        repo = compatible_mapping["RMSNorm"]["cuda"][Mode.INFERENCE]
        self.assertIsInstance(repo, LocalLayerRepository)
        self.assertEqual(repo.layer_name, "LlamaRMSNorm")

        with self.assertRaisesRegex(ValueError, "are supported, got: cpu"):
            add_to_mapping_local("RMSNorm", "cpu", f"{repo_path}:LlamaRMSNorm", Mode.INFERENCE, compatible_mapping)

    def test_add_to_mapping_local_then_load(self):
        class MockRMSNorm(torch.nn.Module):
            def forward(self, x):
                return x

        with TemporaryDirectory() as tmpdir:
            repo_path = Path(tmpdir)
            compatible_mapping = {}

            add_to_mapping_local("RMSNorm", "cuda", f"{repo_path}:LlamaRMSNorm", Mode.INFERENCE, compatible_mapping)

            repo = compatible_mapping["RMSNorm"]["cuda"][Mode.INFERENCE]
            self.assertIsInstance(repo, LocalLayerRepository)
            self.assertEqual(repo.layer_name, "LlamaRMSNorm")

            mock_kernel = SimpleNamespace(layers=SimpleNamespace(LlamaRMSNorm=MockRMSNorm))

            with patch("kernels._internals.layer.layer.get_local_kernel", return_value=mock_kernel) as mock_load:
                layer_cls = repo.load()

            mock_load.assert_called_once_with(repo_path, check_arch=True)
            self.assertIs(layer_cls, MockRMSNorm)
            self.assertTrue(issubclass(layer_cls, torch.nn.Module))


@slow
@require_kernels
class TestUseKernelsLifecycle(MemoryCleanupTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model_id = "unsloth/Llama-3.2-1B-Instruct"
        cls.model = AutoModelForCausalLM.from_pretrained(cls.model_id, use_kernels=False, device_map=torch_device)

    def setUp(self):
        super().setUp()

        # We mock kernelization so we force the state as patched state (i.e. same state across states regardless of order)
        state_patch = patch.multiple(
            self.model,
            _use_kernels=False,
            _kernels_mode=None,
            create=True,
        )
        state_patch.start()
        self.addCleanup(state_patch.stop)

    def test_setting_use_kernels_twice_does_not_rekernelize(self):
        with (
            patch.object(hub_kernels_pkg, "register_kernel_mapping_transformers") as mock_register,
            patch.object(hub_kernels_pkg, "_kernels_kernelize") as mock_kernelize,
        ):
            self.model.use_kernels = True

            self.assertTrue(self.model.use_kernels)
            # Check that both registraton and the underlying kernelize call happened
            mock_register.assert_called_once_with()
            self.assertEqual(mock_kernelize.call_count, 1)

            self.model.use_kernels = True

            mock_register.assert_called_once_with()
            self.assertEqual(mock_kernelize.call_count, 1)

    def test_train_eval_calls_kernelize_with_correct_mode(self):
        last_modes = []

        def spy_kernelize(model, device=None, mode=None, **kwargs):
            last_modes.append(mode)

        with patch.object(hub_kernels_pkg, "_kernels_kernelize", side_effect=spy_kernelize):
            self.model.use_kernels = True
            self.model.train(True)
            self.assertTrue(any(m == Mode.TRAINING for m in last_modes))
            self.model.eval()
            self.assertTrue(any(m == Mode.INFERENCE for m in last_modes))


@require_kernels
class TestKernelMappingDeviceFiltering(TestCasePlus):
    """Test that kernel mappings correctly filter by current device."""

    @parameterized.expand([("cuda",), ("rocm",)])
    def test_multi_device_mapping_filters_correctly(self, backend):
        """
        Test that when a kernel_mapping contains multiple devices (cuda, rocm),
        only the current device's kernel is registered.
        Regression test for issue where ROCm overwrote CUDA mapping.
        """
        kernel_mapping = {
            "RMSNorm": {
                "cuda": "kernels-community/layer-norm:LlamaRMSNorm",
                "rocm": "kernels-community/layer-norm:LlamaRMSNorm",
            }
        }

        kernel_config = KernelConfig(kernel_mapping)

        # Create a mock model on CUDA device
        mock_model = MagicMock()
        mock_model.training = False

        # Mock parameter with CUDA device
        mock_param = MagicMock()
        mock_param.device.type = "cuda"
        mock_model.parameters.return_value = iter([mock_param])

        # Mock named_modules with RMSNorm layer
        mock_layer = MagicMock()
        mock_layer.kernel_layer_name = "RMSNorm"
        mock_model.named_modules.return_value = [("layers.0", mock_layer)]

        # PyTorch reports both NVIDIA and AMD GPU tensors as CUDA.
        with patch("transformers.utils.import_utils.is_rocm_platform", return_value=backend == "rocm"):
            kernel_config.create_compatible_mapping(mock_model)

        # Verify results
        result_mapping = kernel_config.kernel_mapping

        self.assertIn("RMSNorm", result_mapping, "RMSNorm should be in mapping")
        self.assertEqual(list(result_mapping["RMSNorm"]), [backend])

    def test_single_device_mapping_still_works(self):
        """
        Test that single-device mappings continue to work as expected.
        """
        kernel_mapping = {"RMSNorm": "kernels-community/layer-norm:LlamaRMSNorm"}

        kernel_config = KernelConfig(kernel_mapping)

        # Create a mock model
        mock_model = MagicMock()
        mock_model.training = False

        mock_param = MagicMock()
        mock_param.device.type = "cuda"
        mock_model.parameters.return_value = iter([mock_param])

        mock_layer = MagicMock()
        mock_layer.kernel_layer_name = "RMSNorm"
        mock_model.named_modules.return_value = [("layers.0", mock_layer)]
        kernel_config.create_compatible_mapping(mock_model)

        result_mapping = kernel_config.kernel_mapping
        self.assertIn("RMSNorm", result_mapping, "RMSNorm should be in mapping")


@require_kernels
class TestDefaultKernelMappingTritonGating(TestCasePlus):
    """Test that default Triton-JIT kernel mappings are gated on Triton and C-compiler availability."""

    _TRITON_LAYERS = (
        "RMSNorm",
        "RMSNormGated",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
        "fused_recurrent_kda",
        "chunk_kda",
    )
    _NON_TRITON_LAYERS = ("SiLU", "rotary_pos_emb", "MultiScaleDeformableAttention", "causal_conv1d_fn")

    def setUp(self):
        super().setUp()
        self._prev_cache = hub_kernels_pkg._KERNEL_MAPPING_CACHE
        hub_kernels_pkg._KERNEL_MAPPING_CACHE = None

    def tearDown(self):
        hub_kernels_pkg._KERNEL_MAPPING_CACHE = self._prev_cache
        super().tearDown()

    def test_default_mapping_omits_triton_kernels_when_triton_unavailable(self):
        with (
            patch.object(hub_kernels_pkg, "is_triton_available", return_value=False),
            patch.object(hub_kernels_pkg, "_has_c_compiler", return_value=True),
        ):
            mapping = hub_kernels_pkg._build_kernel_mapping()

        for layer in self._TRITON_LAYERS:
            self.assertNotIn(layer, mapping)
        for layer in self._NON_TRITON_LAYERS:
            self.assertIn(layer, mapping)

    def test_default_mapping_omits_triton_kernels_without_c_compiler(self):
        fake_triton = types.ModuleType("triton")
        fake_triton.knobs = SimpleNamespace(build=SimpleNamespace(impl=None))
        with (
            patch.object(hub_kernels_pkg, "is_triton_available", return_value=True),
            patch.object(hub_kernels_pkg.shutil, "which", return_value=None),
            patch.dict(sys.modules, {"triton": fake_triton}),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("CC", None)
            mapping = hub_kernels_pkg._build_kernel_mapping()

        for layer in self._TRITON_LAYERS:
            self.assertNotIn(layer, mapping)
        for layer in self._NON_TRITON_LAYERS:
            self.assertIn(layer, mapping)

    def test_default_mapping_includes_triton_kernels_with_c_compiler_or_custom_build_impl(self):
        with (
            patch.object(hub_kernels_pkg, "is_triton_available", return_value=True),
            patch.object(
                hub_kernels_pkg.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}" if name == "gcc" else None
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("CC", None)
            mapping_with_gcc = hub_kernels_pkg._build_kernel_mapping()

        for layer in (*self._TRITON_LAYERS, *self._NON_TRITON_LAYERS):
            self.assertIn(layer, mapping_with_gcc)

        # Valid `CC` executable path (without extra flags) and `triton.knobs.build.impl` both enable Triton defaults.
        with (
            patch.object(hub_kernels_pkg, "is_triton_available", return_value=True),
            patch.object(
                hub_kernels_pkg.shutil,
                "which",
                side_effect=lambda name: "/opt/bin/custom-cc" if name == "/opt/bin/custom-cc" else None,
            ),
            patch.dict(os.environ, {"CC": "/opt/bin/custom-cc"}),
        ):
            mapping_with_cc_env = hub_kernels_pkg._build_kernel_mapping()

        self.assertIn("RMSNorm", mapping_with_cc_env)

        fake_triton = types.ModuleType("triton")
        fake_triton.knobs = SimpleNamespace(build=SimpleNamespace(impl=object()))
        with (
            patch.object(hub_kernels_pkg, "is_triton_available", return_value=True),
            patch.object(hub_kernels_pkg.shutil, "which", return_value=None),
            patch.dict(sys.modules, {"triton": fake_triton}),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("CC", None)
            mapping_with_impl = hub_kernels_pkg._build_kernel_mapping()

        self.assertIn("RMSNorm", mapping_with_impl)

    def test_default_mapping_omits_triton_kernels_when_cc_is_invalid_even_with_gcc_on_path(self):
        fake_triton = types.ModuleType("triton")
        fake_triton.knobs = SimpleNamespace(build=SimpleNamespace(impl=None))
        for invalid_cc in ("/not-present/compiler", "/usr/bin/gcc -O2", ""):
            with (
                patch.object(hub_kernels_pkg, "is_triton_available", return_value=True),
                patch.object(
                    hub_kernels_pkg.shutil,
                    "which",
                    side_effect=lambda name: "/usr/bin/gcc" if name == "gcc" else None,
                ),
                patch.dict(sys.modules, {"triton": fake_triton}),
                patch.dict(os.environ, {"CC": invalid_cc}),
            ):
                self.assertFalse(hub_kernels_pkg._has_c_compiler())
                mapping = hub_kernels_pkg._build_kernel_mapping()
            self.assertNotIn("RMSNorm", mapping)

    def test_has_c_compiler_checks_msvc_on_windows(self):
        with (
            patch.object(hub_kernels_pkg.sys, "platform", "win32"),
            patch.object(
                hub_kernels_pkg.shutil,
                "which",
                side_effect=lambda name: "C:\\MSVC\\cl.exe" if name == "cl" else None,
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("CC", None)
            self.assertTrue(hub_kernels_pkg._has_c_compiler())

    def test_kernelize_falls_back_to_torch_rmsnorm_when_triton_unavailable(self):
        from kernels import use_kernel_forward_from_hub

        @use_kernel_forward_from_hub("RMSNorm")
        class DummyRMSNorm(torch.nn.Module):
            def forward(self, hidden_states):
                return hidden_states + 1

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = DummyRMSNorm()
                self.kernels_mode = Mode.INFERENCE
                self.kernel_config = None
                self.device = torch.device("cpu")

            def forward(self, x):
                return self.norm(x)

        model = DummyModel()
        with (
            use_kernel_mapping({}, inherit_mapping=False),
            patch.object(hub_kernels_pkg, "is_triton_available", return_value=False),
            patch.object(hub_kernels_pkg, "get_device_type", return_value="cuda"),
            patch("kernels._internals.layer.layer._get_layer_memoize", side_effect=AssertionError("should not load")),
            self.assertNoLogs("kernels._internals.layer.layer", level="WARNING"),
        ):
            hub_kernels_pkg.register_kernel_mapping_transformers()
            hub_kernels_pkg.kernelize(model)

        self.assertTrue(torch.equal(model(torch.zeros(2, 2)), torch.ones(2, 2)))
