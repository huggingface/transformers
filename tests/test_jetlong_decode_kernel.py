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

import math
import unittest
from dataclasses import replace

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import require_torch_gpu, require_triton, torch_device


if is_torch_available():
    import torch

    from transformers.cache_utils import DynamicCache
    from transformers.jetlong_context import commit_jetlong_context, prepare_jetlong_context


def _grouped_rotation(states, positions, relative_positions, group, inv_freq, rotary_layout):
    width = inv_freq.numel() * 2
    prefix, rotary = states[..., :-width], states[..., -width:]
    interleaved = rotary_layout.endswith("interleaved")
    layout = (*rotary.shape[:-1], -1, 2) if interleaved else (*rotary.shape[:-1], 2, -1)
    components = rotary.float().reshape(layout)
    if not interleaved:
        components = components.transpose(-1, -2)
    vector = torch.view_as_complex(components.contiguous())
    phase = positions[:, None, :, None].float() * inv_freq
    grouped_phase = (relative_positions // group)[:, None, :, None].float() * inv_freq
    base = torch.polar(torch.ones_like(phase), phase)
    grouped = torch.polar(torch.ones_like(grouped_phase), grouped_phase)
    output = torch.view_as_real(vector * (grouped * base.conj()))
    if not interleaved:
        output = output.transpose(-1, -2)
    return torch.cat((prefix, output.flatten(-2).to(states.dtype)), dim=-1)


@require_torch_gpu
@require_triton()
class JetLongSingleDecodeKernelTest(unittest.TestCase):
    @parameterized.expand([("bfloat16", False, "suffix_half_split"), ("float16", True, "suffix_interleaved")])
    def test_ragged_asymmetric_attention_matches_reference(self, dtype_name, explicit_mask, rotary_layout):
        self._check_ragged_attention(dtype_name, explicit_mask, rotary_layout, (3, 15, 5, 1097, 79, 53), 768, 51)

    def test_short_attention_with_many_groups_matches_reference(self):
        self._check_ragged_attention("bfloat16", True, "suffix_half_split", (16, 24, 8, 193, 79, 53), 64, 17)

    def test_low_head_count_attention_matches_reference(self):
        self._check_ragged_attention("float16", True, "suffix_interleaved", (3, 16, 1, 4097, 96, 64), 1536, 511)

    def _check_ragged_attention(self, dtype_name, explicit_mask, rotary_layout, shape, native_length, local_window):
        if torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("The split-K decode provider targets Hopper and Blackwell CUDA devices.")
        from transformers.integrations.jetlong_decode import jetlong_decode

        torch.manual_seed(109)
        dtype = getattr(torch, dtype_name)
        batch, query_heads, kv_heads, length, qk_width, value_width = shape
        window = {"type": "jetlong", "native_context_length": native_length, "local_window": local_window}
        frequencies = torch.tensor([1.0, 0.13, 0.007, 0.001], device=torch_device)
        positions = torch.arange(length, device=torch_device).expand(batch, -1) - 33333
        validity = torch.ones(batch, length, dtype=torch.bool, device=torch_device)
        validity[0, 3:-1:19] = False
        validity[1, : -(length // 5)] = False
        validity[2, -1] = False

        def strided_states(heads, tokens, width):
            states = torch.randn(batch, tokens, heads, width * 2, dtype=dtype, device=torch_device)
            return states.transpose(1, 2)[..., ::2]

        query = strided_states(query_heads, 1, qk_width)
        key = strided_states(kv_heads, length, qk_width)
        value = strided_states(kv_heads, length, value_width)
        cache = DynamicCache()
        with torch.inference_mode():
            prefill = prepare_jetlong_context(
                window,
                positions[:, :-1],
                batch_size=batch,
                attention_mask=validity[:, :-1],
                cache=cache,
                inv_freq=frequencies,
                rotary_layout=rotary_layout,
            )
            cache.update(key[:, :, :-1], value[:, :, :-1], 0)
            commit_jetlong_context(cache, prefill)

            bias, sinks, softcap = None, None, None
            if explicit_mask:
                bias = torch.zeros(1, query_heads, 1, length, dtype=dtype, device=torch_device)
                bias[..., ::7] = -torch.inf
                bias[..., 1::11] = torch.finfo(dtype).min
                bias[..., 2::11] = 0.375
                bias[:, 0] = -torch.inf
                sinks = torch.linspace(0, 7, query_heads, device=torch_device)
                softcap = 1.3

            context = prepare_jetlong_context(
                window,
                positions[:, -1:],
                batch_size=batch,
                attention_mask=bias if explicit_mask else validity,
                padding_mask=validity if explicit_mask else None,
                cache=cache,
                inv_freq=frequencies,
                rotary_layout=rotary_layout,
            )
            scale = 1 / math.sqrt(qk_width)
            actual = jetlong_decode(
                query, key, value, jetlong_context=context, scaling=scale, softcap=softcap, sinks=sinks
            )
            if explicit_mask:
                singleton_bias = bias[..., 2:3]
                singleton_result = jetlong_decode(
                    query,
                    key,
                    value,
                    jetlong_context=replace(context, mask_override=singleton_bias),
                    scaling=scale,
                    softcap=softcap,
                    sinks=sinks,
                )
                expanded_result = jetlong_decode(
                    query,
                    key,
                    value,
                    jetlong_context=replace(context, mask_override=singleton_bias.expand_as(bias).contiguous()),
                    scaling=scale,
                    softcap=softcap,
                    sinks=sinks,
                )
                self.assertIsNotNone(singleton_result)
                torch.testing.assert_close(singleton_result, expanded_result, rtol=0, atol=0)

            far_query = _grouped_rotation(
                query,
                context.q_positions,
                context.q_relative_positions,
                context.group_size,
                frequencies,
                rotary_layout,
            )
            far_key = _grouped_rotation(
                key,
                context.k_positions,
                context.k_relative_positions,
                context.group_per_row,
                frequencies,
                rotary_layout,
            )
            heads_per_kv = query_heads // kv_heads
            near_scores = query.float() @ key.float().repeat_interleave(heads_per_kv, dim=1).transpose(-1, -2)
            far_scores = far_query.float() @ far_key.float().repeat_interleave(heads_per_kv, dim=1).transpose(-1, -2)
            distance = context.q_ordinals - context.k_ordinals
            use_far = (distance > context.near_window) & (context.group_size > 1)
            scores = torch.where(use_far[:, None, None], far_scores, near_scores) * scale
            visible = (validity & context.q_valid)[:, None, None]
            if explicit_mask:
                scores = softcap * torch.tanh(scores / softcap) + bias.float()
                visible = visible & ~torch.isneginf(bias) & (bias != torch.finfo(dtype).min)
            scores = scores.masked_fill(~visible, -torch.inf)
            if explicit_mask:
                scores = torch.cat((scores, sinks[None, :, None, None].expand(batch, -1, -1, -1)), dim=-1)
            probabilities = scores.softmax(-1)[..., :length].nan_to_num()
            expected = (probabilities @ value.float().repeat_interleave(heads_per_kv, dim=1)).transpose(1, 2)

        self.assertIsNotNone(actual)
        torch.testing.assert_close(actual.float(), expected, rtol=0.015, atol=0.003)
        torch.testing.assert_close(actual[2], torch.zeros_like(actual[2]), rtol=0, atol=0)
