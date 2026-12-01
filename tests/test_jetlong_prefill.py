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

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from transformers import is_torch_available
from transformers.testing_utils import require_torch, require_torch_gpu, require_triton


if is_torch_available():
    import torch

    from transformers.integrations import jetlong_flash_attention as prefill
    from transformers.jetlong_context import prepare_jetlong_context


@require_torch
class JetLongPrefillPackingTest(unittest.TestCase):
    def _prepare_context(self, positions, mask=None):
        return prepare_jetlong_context(
            {"type": "jetlong", "native_context_length": 4, "local_window": 2},
            positions,
            batch_size=positions.shape[0],
            attention_mask=mask,
            cache=None,
            inv_freq=torch.tensor([1.0, 0.01]),
        )

    def test_packed_far_region_uses_each_sequence_boundary(self):
        positions = torch.tensor([[0, 1, 0, 1, 2, 3, 4, 5, 6, 7], [13, 14, 15, 16, 13, 14, 15, 16, 17, 18]])
        context = self._prepare_context(positions)
        self.assertTrue(context.is_packed)
        plan = prefill._build_packed_prefill(context)
        self.assertEqual(plan.near_metadata["cu_seqlens_k"].tolist(), [0, 2, 10, 14, 20])
        self.assertEqual(plan.far_metadata["cu_seqlens_k"].tolist(), [0, 5, 6, 9])
        self.assertEqual(plan.far_query_indices.tolist(), [5, 6, 7, 8, 9, 13, 17, 18, 19])
        self.assertEqual(plan.far_key_indices.tolist(), [2, 3, 4, 5, 6, 10, 14, 15, 16])

    def test_ragged_cached_plan_preserves_holes_and_empty_rows(self):
        positions = torch.arange(7).expand(3, -1)
        mask = torch.tensor([[True] * 7, [False, True, True, False, True, False, True], [False] * 7])
        context = self._prepare_context(positions, mask)
        context = replace(context, q_valid=context.q_valid[:, -3:])
        plan = prefill._build_packed_prefill(context)
        self.assertEqual(plan.query_indices.tolist(), [0, 1, 2, 3, 5])
        self.assertEqual(plan.near_metadata["cu_seqlens_q"].tolist(), [0, 3, 5])
        self.assertEqual(plan.far_queries.tolist(), [0, 1, 2, 4])
        self.assertEqual(plan.far_query_indices.tolist(), [0, 1, 2, 5])
        self.assertEqual(plan.far_key_indices.tolist(), [0, 1, 2, 3, 8])
        self.assertEqual(plan.far_metadata["cu_seqlens_k"].tolist(), [0, 4, 5])

    def test_blackwell_varlen_pads_the_packed_gqa_output_tile(self):
        prefill._prefill_backend.cache_clear()
        self.addCleanup(prefill._prefill_backend.cache_clear)
        provider = object()
        with patch.object(prefill, "_flash_attn_with_lse", return_value=provider) as get_backend:
            self.assertEqual(prefill._prefill_backend(10, 24, 24, True), (provider, 32, 32))
            get_backend.assert_called_once_with(10, 32, 32, varlen=True)

    def test_dense_flash_resolves_negative_views(self):
        states = torch._neg_view(torch.arange(8.0).reshape(1, 1, 4, 2))

        def flash(q, k, v, **kwargs):
            for tensor in (q, k, v):
                self.assertFalse(tensor.is_neg())
                torch.testing.assert_close(tensor, states.transpose(1, 2))
            return q, None

        result = prefill._two_pass(
            states,
            states,
            states,
            states,
            states,
            flash_provider=(flash, (None, None)),
            cuda_major=10,
            local_window=4,
            scaling=1.0,
            softcap=None,
        )
        torch.testing.assert_close(result, states)

    def test_packed_flash_materializes_misaligned_full_alias(self):
        aligned = torch.empty((1, 2, 4, 128), dtype=torch.float16)
        unaligned = torch.empty(aligned.numel() + 1, dtype=aligned.dtype)[1:].view(aligned.shape)
        odd_pitch = torch.arange(1 * 2 * 4 * 129, dtype=aligned.dtype).reshape(1, 2, 4, 129)[..., :128]
        self.assertTrue(prefill._flash_aligned(aligned))
        self.assertFalse(prefill._flash_aligned(unaligned))
        self.assertFalse(prefill._flash_aligned(odd_pitch))
        packed = prefill._pack_tokens(odd_pitch, torch.arange(4), padded_width=128)
        self.assertTrue(prefill._flash_aligned(packed))
        torch.testing.assert_close(packed, odd_pitch.transpose(1, 2).squeeze(0))

    @require_torch_gpu
    @require_triton()
    def test_misaligned_dense_flash_falls_back_to_the_cached_kernel(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
            self.skipTest("The cached fallback test targets Hopper and Blackwell CUDA arithmetic.")
        from transformers import modeling_jetlong
        from transformers.integrations import jetlong_cached_attention as cached

        length = 49
        positions = torch.arange(length, device="cuda")[None]
        query = torch.randn((1, 6, length, 129), device="cuda", dtype=torch.bfloat16)[..., 1:]
        key = torch.randn((1, 2, length, 129), device="cuda", dtype=query.dtype)[..., 1:]
        value = torch.randn((1, 2, length, 129), device="cuda", dtype=query.dtype)[..., 1:]
        context = prepare_jetlong_context(
            {"type": "jetlong", "native_context_length": 16, "local_window": 3},
            positions,
            batch_size=1,
            attention_mask=None,
            cache=None,
            inv_freq=torch.logspace(0, -4, 64, device="cuda"),
        )
        model = SimpleNamespace(config=SimpleNamespace(output_attentions=False), is_causal=True, training=False)

        def flash(*args, **kwargs):
            self.fail("A misaligned layout reached FlashAttention")

        args = (model, query, key, value, None)
        with torch.inference_mode():
            with (
                patch.object(prefill, "_prefill_backend", return_value=((flash, (None, None)), 128, 128)),
                patch.object(cached, "jetlong_cached_attention", wraps=cached.jetlong_cached_attention) as fused,
            ):
                actual, _ = modeling_jetlong.jetlong_attention_forward(*args, jetlong_context=context)
            fused.assert_called_once()
            with patch.object(modeling_jetlong, "_try_fast_attention", return_value=None):
                expected, _ = modeling_jetlong.jetlong_attention_forward(*args, jetlong_context=context)
        torch.testing.assert_close(actual, expected, atol=0.006, rtol=0.04)

    @require_torch_gpu
    @require_triton()
    def test_raw_rotary_accepts_wide_token_stride(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("The fused rotation test targets Hopper and Blackwell CUDA arithmetic.")
        from transformers.integrations.jetlong_rotary_triton import apply_rotary_coefficients

        stride = 2**30 + 16
        elements = 2 * stride + 8
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 2 * elements + 512 * 2**20:
            self.skipTest("This test needs a 4 GiB backing allocation for a wide-stride view.")
        backing = torch.empty(elements, dtype=torch.float16, device="cuda")
        states = backing.as_strided((1, 1, 3, 8), (0, 0, stride, 1))
        expected = torch.arange(24, dtype=states.dtype, device="cuda").reshape(states.shape)
        states.copy_(expected)
        cos = torch.ones((1, 3, 4), dtype=torch.float32, device="cuda")
        sin = torch.zeros_like(cos)
        actual = apply_rotary_coefficients(states, cos, sin, None, "half_split")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @require_torch_gpu
    @require_triton()
    def test_raw_rotary_and_gather_resolve_negative_views(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("The fused rotation test targets Hopper and Blackwell CUDA arithmetic.")
        from transformers.integrations import jetlong_rotary as rotary
        from transformers.integrations.jetlong_prefill_kernels import gather_jetlong_prefill, pack_jetlong_rotation

        tokens = torch.arange(33, device="cuda")
        positions = torch._neg_view(torch.stack((tokens, 2 * tokens, 3 * tokens))[:, None, :])
        frequencies = torch._neg_view(torch.logspace(0, -4, 32, device="cuda"))
        axes = torch._neg_view(-(torch.arange(32, device="cuda") % 3))
        groups = torch._neg_view(torch.full((1, 33), -3, device="cuda"))
        coefficients = rotary._rotation_coefficients(positions, positions, groups, frequencies, axis_assignment=axes)
        with patch.object(rotary, "_can_use_triton", return_value=False):
            expected = rotary._rotation_coefficients(positions, positions, groups, frequencies, axis_assignment=axes)
        for actual, reference in zip(coefficients[:2], expected[:2]):
            torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)

        states = torch._neg_view(torch.randn(1, 2, 33, 64, device="cuda", dtype=torch.float16))
        indices = torch._neg_view(torch.tensor([-1, -15, -31], device="cuda"))
        with patch.object(rotary, "_can_use_triton", return_value=False):
            expected_rotation = rotary._apply_rotation(states, coefficients, "half_split")
        actual_rotation = rotary._apply_rotation(states, coefficients, "half_split")
        torch.testing.assert_close(actual_rotation, expected_rotation, atol=0, rtol=0)
        expected_indices = indices.resolve_neg()
        packed = pack_jetlong_rotation(states, indices, coefficients, "half_split", 64)
        torch.testing.assert_close(packed, expected_rotation[0].transpose(0, 1)[expected_indices], atol=0, rtol=0)
        gathered = gather_jetlong_prefill(states, indices, 64)
        torch.testing.assert_close(gathered, states.resolve_neg()[0].transpose(0, 1)[expected_indices], atol=0, rtol=0)

    @require_torch_gpu
    @require_triton()
    def test_prefill_rotation_preserves_gather_rounding_with_padding(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("The fused rotation test targets Hopper and Blackwell CUDA arithmetic.")
        from transformers.integrations.jetlong_prefill_kernels import gather_jetlong_prefill, pack_jetlong_rotation
        from transformers.integrations.jetlong_rotary import _apply_rotation

        generator = torch.Generator(device="cuda").manual_seed(41)
        indices = torch.tensor([0, 2, 11, 33, 37, 47, 63], device="cuda")
        for layout, width, padded_width, pairs, dtype in (
            ("half_split", 128, 128, 64, torch.bfloat16),
            ("suffix_interleaved", 24, 32, 8, torch.float16),
        ):
            with self.subTest(layout=layout):
                states = torch.randn((2, 33, 3, width), dtype=dtype, generator=generator, device="cuda").transpose(
                    1, 2
                )
                phase = torch.randn((2, 33, pairs), generator=generator, device="cuda")
                gain = torch.rand((2, 33, 1), generator=generator, device="cuda") + 1
                coefficients = (phase.cos(), phase.sin(), gain)
                expected = _apply_rotation(states, coefficients, layout)
                expected = torch.nn.functional.pad(expected, (0, padded_width - width))
                gathered = pack_jetlong_rotation(states, indices, coefficients, layout, padded_width)
                torch.testing.assert_close(gathered, expected.transpose(1, 2).flatten(0, 1)[indices], rtol=0, atol=0)

                unrotated = gather_jetlong_prefill(states, indices, padded_width)
                expected_unrotated = torch.nn.functional.pad(states, (0, padded_width - width))
                torch.testing.assert_close(
                    unrotated, expected_unrotated.transpose(1, 2).flatten(0, 1)[indices], rtol=0, atol=0
                )

    @require_torch_gpu
    @require_triton()
    def test_fused_merge_preserves_legacy_cuda_rounding(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("The merge test targets Hopper and Blackwell CUDA arithmetic.")
        from transformers.integrations.jetlong_prefill_kernels import merge_jetlong_prefill

        generator = torch.Generator(device="cuda").manual_seed(122)
        indices = torch.arange(5, 97, 2, device="cuda")
        for dtype, gathered in ((torch.float32, None), (torch.bfloat16, indices)):
            with self.subTest(dtype=dtype):
                region = slice(5, None) if gathered is None else gathered
                near = torch.randn((1, 97, 3, 37), device="cuda", dtype=dtype, generator=generator)
                far = torch.randn(near[:, region].shape, device="cuda", dtype=dtype, generator=generator)
                near_lse = torch.randn((1, 3, 97), device="cuda", generator=generator) * 5 + 12
                far_lse = near_lse[:, :, region] + 4 * torch.randn(
                    near_lse[:, :, region].shape, device="cuda", generator=generator
                )
                normalizer = torch.logaddexp(near_lse[:, :, region], far_lse)
                wn = (near_lse[:, :, region] - normalizer).exp().transpose(1, 2).unsqueeze(-1)
                wf = (far_lse - normalizer).exp().transpose(1, 2).unsqueeze(-1)
                expected = near.clone()
                expected[:, region] = near[:, region].float().mul(wn).addcmul_(far.float(), wf).to(dtype)
                merge_jetlong_prefill(near, near_lse, far, far_lse, prefix=5, indices=gathered)
                torch.testing.assert_close(near, expected, atol=0, rtol=0)

    @require_torch_gpu
    def test_blackwell_ragged_gqa_with_head_width_24(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("The FA4 tail-predicate regression targets Blackwell.")
        backend = prefill._flash_attn_with_lse(10, 32, 32, varlen=True)
        if backend is None or backend[1] != (None, None):
            self.skipTest("The FA4 varlen provider is required.")
        from transformers.modeling_jetlong import jetlong_attention_forward

        generator = torch.Generator(device="cuda").manual_seed(110)
        positions = torch.arange(53, device="cuda").expand(2, -1)
        mask = positions >= torch.tensor([[0], [9]], device="cuda")
        context = prepare_jetlong_context(
            {"type": "jetlong", "native_context_length": 24, "local_window": 5},
            positions,
            batch_size=2,
            attention_mask=mask,
            cache=None,
            inv_freq=torch.linspace(0.01, 1.0, 12, device="cuda"),
        )
        kwargs = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
        query = torch.randn((2, 4, 53, 24), **kwargs)
        key, value = (torch.randn((2, 2, 53, 24), **kwargs) for _ in range(2))
        scale = 24**-0.5
        with torch.inference_mode():
            output = prefill.jetlong_prefill(query, key, value, context=context, scaling=scale)
            model = SimpleNamespace(config=SimpleNamespace(output_attentions=True), is_causal=True, training=False)
            expected, _ = jetlong_attention_forward(
                model, query, key, value, None, jetlong_context=context, scaling=scale
            )
        self.assertIsNotNone(output)
        torch.testing.assert_close(output.float(), expected.float(), atol=0.015, rtol=0.025)
