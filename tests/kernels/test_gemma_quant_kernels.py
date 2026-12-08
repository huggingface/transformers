# Copyright 2026 Google LLC and The HuggingFace Team. All rights reserved.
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
"""Integration tests for the `gemma-quant-kernels` Hub kernel bindings.

Three layers:

* `GemmaQuantKernelsLoaderTest` mocks the environment probes and `lazy_load_kernel` to drive
  `load_gemma_quant_kernels` with no GPU or Hub download — asserting it gates correctly (raises when
  a precondition is unmet, returns the bundle otherwise) and stays `torch.compile(fullgraph=True)` safe.
* `GemmaQuantKernelsForwardTest` mocks only the loaded kernel bundle and runs the real `QuantizedLinear`
  and `QuantizedGemma4TextExperts` marshalling / routing / fallback glue on CPU.
* `GemmaQuantKernelsCudaTest` (`@slow`, `@require_torch_gpu`, `@require_kernels`,
  `@require_triton()`) loads the real Hub kernel and verifies numerical equivalence against the eager
  PyTorch dequantization path (and `torch.compile(fullgraph=True)`) across INT2/INT4/INT8 GEMV, GEMM,
  and MoE grouped GEMM.
"""

import contextlib
import inspect
import os
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from parameterized import parameterized

import transformers.integrations.gemma_quant as gq
import transformers.integrations.hub_kernels as hk
from transformers.integrations.gemma_quant import (
    QuantizedGemma4TextExperts,
    QuantizedLinear,
    _unpack_int2,
    _unpack_int4,
)
from transformers.testing_utils import (
    require_kernels,
    require_torch,
    require_torch_gpu,
    require_triton,
    slow,
    torch_device,
)
from transformers.utils.import_utils import is_rocm_platform


def _pack_int4(int_w: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 weights in [-8, 7] into uint8 (2 values per byte, low nibble first)."""
    u = (int_w.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    if u.shape[-1] % 2 != 0:
        u = F.pad(u, (0, 1), value=8)
    return (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)


def _pack_int2(int_w: torch.Tensor) -> torch.Tensor:
    """Pack signed int2 weights in [-2, 1] into uint8 (4 values per byte, LSB first)."""
    u = (int_w.to(torch.int16) + 2).clamp(0, 3).to(torch.uint8)
    rem = u.shape[-1] % 4
    if rem != 0:
        u = F.pad(u, (0, 4 - rem), value=2)
    return (
        (u[..., 0::4] & 0x03)
        | ((u[..., 1::4] & 0x03) << 2)
        | ((u[..., 2::4] & 0x03) << 4)
        | ((u[..., 3::4] & 0x03) << 6)
    )


def _make_quantized_linear(
    in_features: int,
    out_features: int,
    num_bits: int,
    *,
    bias: bool = False,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
) -> QuantizedLinear:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    layer = QuantizedLinear(in_features, out_features, bias=bias, num_bits=num_bits)
    max_int = 127.0 if num_bits == 8 else (7.0 if num_bits == 4 else 2.0)
    scale = (torch.rand((out_features, 1), generator=gen, dtype=torch.float32) * 0.1 + 0.01) / max_int
    if num_bits == 4:
        int_w = torch.randint(-8, 8, (out_features, in_features), generator=gen, dtype=torch.int8)
        packed = _pack_int4(int_w)
    elif num_bits == 2:
        int_w = torch.randint(-2, 2, (out_features, in_features), generator=gen, dtype=torch.int8)
        packed = _pack_int2(int_w)
    else:
        packed = torch.randint(-128, 127, (out_features, in_features), generator=gen, dtype=torch.int8)
    layer.weight.data.copy_(packed)
    layer.weight_scale.data.copy_(scale)
    if bias and layer.bias is not None:
        layer.bias.data.copy_(torch.randn(out_features, generator=gen, dtype=torch.float32)).to(dtype)
        layer.bias = torch.nn.Parameter(layer.bias.data.to(dtype), requires_grad=False)
    return layer.to(device=device)


def _make_quantized_experts(
    num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    num_bits: int,
    *,
    device: str = "cpu",
    seed: int = 42,
) -> QuantizedGemma4TextExperts:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    experts = QuantizedGemma4TextExperts(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_bits=num_bits,
    )
    max_int = 127.0 if num_bits == 8 else (7.0 if num_bits == 4 else 2.0)
    gu_scale = (
        torch.rand((num_experts, 2 * intermediate_dim, 1), generator=gen, dtype=torch.float32) * 0.1 + 0.01
    ) / max_int
    d_scale = (torch.rand((num_experts, hidden_dim, 1), generator=gen, dtype=torch.float32) * 0.1 + 0.01) / max_int
    if num_bits == 4:
        gu_int = torch.randint(-8, 8, (num_experts, 2 * intermediate_dim, hidden_dim), generator=gen, dtype=torch.int8)
        d_int = torch.randint(-8, 8, (num_experts, hidden_dim, intermediate_dim), generator=gen, dtype=torch.int8)
        gu_packed, d_packed = _pack_int4(gu_int), _pack_int4(d_int)
    elif num_bits == 2:
        gu_int = torch.randint(-2, 2, (num_experts, 2 * intermediate_dim, hidden_dim), generator=gen, dtype=torch.int8)
        d_int = torch.randint(-2, 2, (num_experts, hidden_dim, intermediate_dim), generator=gen, dtype=torch.int8)
        gu_packed, d_packed = _pack_int2(gu_int), _pack_int2(d_int)
    else:
        gu_packed = torch.randint(
            -128, 127, (num_experts, 2 * intermediate_dim, hidden_dim), generator=gen, dtype=torch.int8
        )
        d_packed = torch.randint(
            -128, 127, (num_experts, hidden_dim, intermediate_dim), generator=gen, dtype=torch.int8
        )
    experts.gate_up_proj.data.copy_(gu_packed)
    experts.gate_up_scale.data.copy_(gu_scale)
    experts.down_proj.data.copy_(d_packed)
    experts.down_scale.data.copy_(d_scale)
    return experts.to(device=device)


def _add_one(x, *args, **kwargs):
    return x + 1


class _FakeGemmaQuantKernel:
    lowbit_gemm = staticmethod(_add_one)
    grouped_lowbit_gemm = staticmethod(_add_one)


class _GemmaQuantKernelMissingSymbol:
    lowbit_gemm = staticmethod(_add_one)  # missing grouped_lowbit_gemm


@require_torch
class GemmaQuantKernelsLoaderTest(unittest.TestCase):
    def setUp(self):
        gq._GEMMA_QUANT_KERNELS = None
        self.addCleanup(setattr, gq, "_GEMMA_QUANT_KERNELS", None)

    def _env(
        self,
        *,
        kernels_available=True,
        kernels_enabled=True,
        cuda_available=True,
        rocm=False,
        triton_available=True,
        kernel=_FakeGemmaQuantKernel,
    ):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(gq, "is_kernels_available", return_value=kernels_available))
        stack.enter_context(mock.patch.object(gq, "_kernels_enabled", return_value=kernels_enabled))
        stack.enter_context(mock.patch.object(gq, "is_rocm_platform", return_value=rocm))
        stack.enter_context(mock.patch.object(gq, "is_triton_available", return_value=triton_available))

        # Scope the fake CUDA availability to `is_gemma_quant_kernels_loadable` so `torch.compile` /
        # inductor still see the real host device.
        real_is_available = torch.cuda.is_available

        def _in_loader():
            return any(f.function == "is_gemma_quant_kernels_loadable" for f in inspect.stack())

        stack.enter_context(
            mock.patch.object(
                torch.cuda,
                "is_available",
                side_effect=lambda *a, **k: cuda_available if _in_loader() else real_is_available(),
            )
        )
        stack.enter_context(mock.patch.object(gq, "lazy_load_kernel", return_value=kernel))
        return stack

    def test_loads_when_environment_is_valid(self):
        with self._env():
            bundle = gq.load_gemma_quant_kernels()
        self.assertIsInstance(bundle, gq.GemmaQuantKernels)
        self.assertIs(bundle.lowbit_gemm, _add_one)
        self.assertIs(bundle.grouped_lowbit_gemm, _add_one)

    @parameterized.expand(
        [
            ("valid_env", {}, None),
            ("no_kernels", {"kernels_available": False}, "unavailable"),
            ("hub_kernels_disabled", {"kernels_enabled": False}, "USE_HUB_KERNELS"),
            ("no_cuda", {"cuda_available": False}, "requires CUDA"),
            ("rocm", {"rocm": True}, "NVIDIA GPU"),
            ("no_triton", {"triton_available": False}, "triton"),
        ]
    )
    def test_is_gemma_quant_kernels_loadable(self, _name, env_kwargs, pattern):
        with self._env(**env_kwargs):
            self.assertEqual(gq.is_gemma_quant_kernels_loadable(), pattern is None)
        if pattern is not None:
            with self._env(**env_kwargs), self.assertRaisesRegex(ImportError, pattern):
                gq.is_gemma_quant_kernels_loadable(raise_error=True)

    @parameterized.expand(
        [
            ("unloadable_env", {"cuda_available": False}, "requires CUDA"),
            ("kernel_load_fails", {"kernel": None}, "Failed to load the gemma-quant-kernels kernel"),
            ("missing_symbols", {"kernel": _GemmaQuantKernelMissingSymbol}, "missing required symbols"),
        ]
    )
    def test_loader_raises(self, _name, env_kwargs, pattern):
        with self._env(**env_kwargs), self.assertRaisesRegex(ImportError, pattern):
            gq.load_gemma_quant_kernels()

    def test_loader_is_compile_safe(self):
        with self._env():
            torch.compiler.reset()

            @torch.compile(fullgraph=True)
            def run(x):
                return gq.load_gemma_quant_kernels().lowbit_gemm(x)

            out = run(torch.zeros(3, device=torch_device))
        self.assertTrue(torch.equal(out, torch.ones(3, device=torch_device)))

    def test_loader_is_compile_safe_when_warm(self):
        with self._env():
            gq.load_gemma_quant_kernels()
            torch.compiler.reset()

            @torch.compile(fullgraph=True)
            def run(x):
                return gq.load_gemma_quant_kernels().lowbit_gemm(x)

            out = run(torch.zeros(3, device=torch_device))
        self.assertTrue(torch.equal(out, torch.ones(3, device=torch_device)))

    def test_is_gemma_quant_kernels_loadable_is_compile_safe(self):
        torch.compiler.reset()

        @torch.compile(fullgraph=True)
        def run(x):
            return x + 1 if gq.is_gemma_quant_kernels_loadable() else x - 1

        run(torch.zeros(3, device=torch_device))


@require_torch
class GemmaQuantKernelsForwardTest(unittest.TestCase):
    """Drives real `QuantizedLinear` and `QuantizedGemma4TextExperts` glue on CPU with mocked kernels."""

    def setUp(self):
        gq._GEMMA_QUANT_KERNELS = None
        self.addCleanup(setattr, gq, "_GEMMA_QUANT_KERNELS", None)

    @staticmethod
    def _reference_grouped_lowbit_gemm(permuted_x, packed_w, scales, offsets, num_bits=4):
        num_experts, out_features, _ = packed_w.shape
        in_features = permuted_x.shape[1]
        out = torch.zeros((permuted_x.shape[0], out_features), dtype=permuted_x.dtype, device=permuted_x.device)
        for e in range(num_experts):
            start = int(offsets[e].item())
            end = int(offsets[e + 1].item())
            if end <= start:
                continue
            if num_bits == 4:
                int_w = _unpack_int4(packed_w[e], in_features)
            elif num_bits == 2:
                int_w = _unpack_int2(packed_w[e], in_features)
            else:
                int_w = packed_w[e]
            w = int_w.to(permuted_x.dtype) * scales[e].to(permuted_x.dtype)
            out[start:end] = F.linear(permuted_x[start:end], w)
        return out

    @parameterized.expand([(2,), (4,), (8,)])
    def test_grouped_forward_matches_eager_and_handles_ep_sentinels(self, num_bits):
        experts = _make_quantized_experts(num_experts=4, hidden_dim=16, intermediate_dim=12, num_bits=num_bits)
        hidden_states = torch.randn(5, 16, dtype=torch.float32)
        # Include an empty expert (expert 1), duplicate experts, and EP sentinels (index == num_experts == 4).
        top_k_index = torch.tensor([[0, 2], [2, 4], [3, 0], [4, 4], [3, 2]], dtype=torch.long)
        top_k_weights = torch.tensor(
            [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2], [0.25, 0.75]], dtype=torch.float32
        )

        calls = []

        def fake_grouped(perm_x, packed_w, scales, offsets, num_bits=4):
            calls.append({"offsets": offsets.clone(), "num_bits": num_bits})
            return self._reference_grouped_lowbit_gemm(perm_x, packed_w, scales, offsets, num_bits=num_bits)

        grouped_out = experts._grouped_forward(hidden_states, top_k_index, top_k_weights, fake_grouped)
        eager_out = experts._eager_forward(hidden_states, top_k_index, top_k_weights)

        self.assertEqual(len(calls), 2)
        # Expert counts for valid IDs [0, 1, 2, 3]: [2, 0, 3, 2] -> cumulative offsets [0, 2, 2, 5, 7].
        expected_offsets = torch.tensor([0, 2, 2, 5, 7], dtype=torch.int32)
        for call in calls:
            self.assertEqual(call["num_bits"], num_bits)
            self.assertEqual(call["offsets"].dtype, torch.int32)
            self.assertTrue(torch.equal(call["offsets"], expected_offsets))
        torch.testing.assert_close(grouped_out, eager_out, rtol=1e-5, atol=1e-5)

    def test_grouped_forward_single_expert_and_3d_input(self):
        experts = _make_quantized_experts(num_experts=1, hidden_dim=12, intermediate_dim=8, num_bits=4)
        hidden_states = torch.randn(2, 3, 12, dtype=torch.float32)
        # Mix valid expert 0 and EP sentinel 1.
        top_k_index = torch.tensor([[[0], [1], [0]], [[1], [0], [1]]], dtype=torch.long)
        top_k_weights = torch.ones((2, 3, 1), dtype=torch.float32)

        grouped_out = experts._grouped_forward(
            hidden_states, top_k_index, top_k_weights, self._reference_grouped_lowbit_gemm
        )
        eager_out = experts._eager_forward(hidden_states, top_k_index, top_k_weights)

        self.assertEqual(grouped_out.shape, (2, 3, 12))
        torch.testing.assert_close(grouped_out, eager_out, rtol=1e-5, atol=1e-5)

    def test_quantized_linear_uses_eager_on_cpu(self):
        layer = _make_quantized_linear(16, 12, num_bits=4, bias=True, dtype=torch.float32)
        x = torch.randn(3, 16, dtype=torch.float32)
        with mock.patch.object(gq, "load_gemma_quant_kernels", side_effect=AssertionError("should not load on CPU")):
            out = layer(x)
        expected = F.linear(x, layer._dequantize_weights(x.dtype), layer.bias)
        torch.testing.assert_close(out, expected)


@slow
@require_torch_gpu
@require_kernels
@require_triton()
@unittest.skipIf(is_rocm_platform(), "gemma-quant-kernels requires NVIDIA CUDA")
class GemmaQuantKernelsCudaTest(unittest.TestCase):
    """End-to-end CUDA tests against the Hub `gemma-quant-kernels` build."""

    def setUp(self):
        gq._GEMMA_QUANT_KERNELS = None
        hk._KERNEL_MODULE_MAPPING.pop("gemma-quant-kernels", None)
        self.addCleanup(setattr, gq, "_GEMMA_QUANT_KERNELS", None)

    @parameterized.expand(
        [
            ("int2_gemv_no_bias", 2, 1, False),
            ("int4_gemv_bias", 4, 1, True),
            ("int8_gemv_bias", 8, 1, True),
            ("int2_gemm_bias", 2, 17, True),
            ("int4_gemm_no_bias", 4, 37, False),
            ("int8_gemm_bias", 8, 8, True),
        ]
    )
    def test_quantized_linear_matches_eager_cuda(self, _name, num_bits, batch_tokens, has_bias):
        layer = _make_quantized_linear(256, 192, num_bits=num_bits, bias=has_bias, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(batch_tokens, 256, device="cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            actual = layer(x)
            self.assertIsNotNone(gq._GEMMA_QUANT_KERNELS)
            with mock.patch.dict(os.environ, {"USE_HUB_KERNELS": "0"}):
                expected = layer(x)

        cos_sim = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
        self.assertGreater(cos_sim.item(), 0.9999)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)

    @parameterized.expand([(torch.bfloat16,), (torch.float16,), (torch.float32,)])
    def test_quantized_linear_unaligned_and_dtypes_cuda(self, dtype):
        layer = _make_quantized_linear(131, 93, num_bits=4, bias=False, device="cuda", dtype=dtype)
        x = torch.randn(2, 5, 131, device="cuda", dtype=dtype)

        with torch.no_grad():
            actual = layer(x)
            self.assertIsNotNone(gq._GEMMA_QUANT_KERNELS)
            with mock.patch.dict(os.environ, {"USE_HUB_KERNELS": "0"}):
                expected = layer(x)

        cos_sim = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
        self.assertGreater(cos_sim.item(), 0.9999)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)

    @parameterized.expand([(2,), (4,), (8,)])
    def test_quantized_experts_matches_eager_cuda(self, num_bits):
        experts = _make_quantized_experts(
            num_experts=4, hidden_dim=256, intermediate_dim=128, num_bits=num_bits, device="cuda"
        )
        hidden_states = torch.randn(12, 256, device="cuda", dtype=torch.bfloat16)
        # Include empty expert 1 and EP sentinels (index == 4).
        top_k_index = torch.tensor(
            [[0, 2], [2, 3], [0, 4], [3, 2], [2, 0], [4, 4], [3, 0], [2, 3], [0, 2], [3, 3], [2, 4], [0, 3]],
            device="cuda",
            dtype=torch.long,
        )
        top_k_weights = torch.softmax(torch.randn(12, 2, device="cuda", dtype=torch.float32), dim=-1).to(
            torch.bfloat16
        )

        with torch.no_grad():
            actual = experts(hidden_states, top_k_index, top_k_weights)
            self.assertIsNotNone(gq._GEMMA_QUANT_KERNELS)
            expected = experts._eager_forward(hidden_states, top_k_index, top_k_weights)

        cos_sim = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
        self.assertGreater(cos_sim.item(), 0.9999)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=3e-2)

    def test_quantized_linear_and_experts_torch_compile_cuda(self):
        layer = _make_quantized_linear(256, 192, num_bits=4, bias=True, device="cuda", dtype=torch.bfloat16)
        experts = _make_quantized_experts(
            num_experts=4, hidden_dim=256, intermediate_dim=128, num_bits=4, device="cuda"
        )

        x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        top_k_index = torch.randint(0, 4, (8, 2), device="cuda", dtype=torch.long)
        top_k_weights = torch.full((8, 2), 0.5, device="cuda", dtype=torch.bfloat16)

        torch.compiler.reset()

        @torch.compile(fullgraph=True)
        def run_linear(inp):
            return layer(inp)

        @torch.compile(fullgraph=True)
        def run_experts(inp, idx, weights):
            return experts(inp, idx, weights)

        with torch.no_grad():
            lin_compiled = run_linear(x)
            self.assertIsNotNone(gq._GEMMA_QUANT_KERNELS)
            lin_eager = layer(x)
            exp_compiled = run_experts(x, top_k_index, top_k_weights)
            exp_eager = experts(x, top_k_index, top_k_weights)

        torch.testing.assert_close(lin_compiled, lin_eager, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(exp_compiled, exp_eager, rtol=1e-2, atol=1e-2)

    def test_cuda_fallback_when_kernel_load_raises(self):
        layer = _make_quantized_linear(64, 32, num_bits=4, bias=True, device="cuda", dtype=torch.bfloat16)
        experts = _make_quantized_experts(num_experts=4, hidden_dim=64, intermediate_dim=32, num_bits=4, device="cuda")
        x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        top_k_index = torch.randint(0, 4, (4, 2), device="cuda", dtype=torch.long)
        top_k_weights = torch.full((4, 2), 0.5, device="cuda", dtype=torch.bfloat16)

        with torch.no_grad(), mock.patch.object(gq, "load_gemma_quant_kernels", side_effect=ImportError("no build")):
            lin_out = layer(x)
            exp_out = experts(x, top_k_index, top_k_weights)

        torch.testing.assert_close(lin_out, F.linear(x, layer._dequantize_weights(x.dtype), layer.bias))
        torch.testing.assert_close(exp_out, experts._eager_forward(x, top_k_index, top_k_weights))
