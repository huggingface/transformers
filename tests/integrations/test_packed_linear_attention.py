# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""Tests for `integrations/packed_linear_attention`, which runs linear attention ops on packed sequences."""

import itertools
import unittest
from unittest.mock import patch

import torch
from parameterized import parameterized

from transformers.integrations.packed_linear_attention.conv1d import (
    conv1d_and_update_decode,
    packed_causal_conv1d_forward,
)
from transformers.integrations.packed_linear_attention.gated_delta_net import (
    gated_delta_rule_decode,
    gated_delta_rule_varlen,
)
from transformers.integrations.packed_linear_attention.utils import supports_packed_inference
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from transformers.testing_utils import require_torch


@require_torch
class PackedCausalConv1dTest(unittest.TestCase):
    @parameterized.expand([(2,), (4,)])
    def test_conv1d_and_update_decode(self, conv_kernel_size: int) -> None:
        """Checks that decoding one token per sequence gives the same output as a regular conv1d. Each sequence reads
        its state from the cache at its read index, and writes its updated state at its write index. The other slots of
        the cache should not change. The second sequence has no past, so it reads slot 0, which is all zeros."""
        torch.manual_seed(0)
        conv_dim, cache_size = 5, 6
        weight, bias = torch.randn(conv_dim, conv_kernel_size), torch.randn(conv_dim)
        # The cache is channels-last, and handed out as [cache_size, conv_dim, state_len] like the paged cache does
        state_len = conv_kernel_size - 1
        conv_state = torch.randn(cache_size, state_len, conv_dim).transpose(1, 2)
        conv_state[0] = 0  # the read trash
        old_conv_state = conv_state.clone()
        write_index = torch.tensor([4, 1, 3])
        read_index = torch.tensor([4, 0, 3])  # the second sequence has no past
        hidden_states = torch.randn(conv_dim, 3)

        out = conv1d_and_update_decode(hidden_states, weight, bias, conv_state, read_index, write_index, "silu")

        for i in range(3):
            window = torch.cat([old_conv_state[read_index[i]], hidden_states[:, i : i + 1]], dim=-1)
            expected = torch.nn.functional.conv1d(window[None], weight[:, None], bias, groups=conv_dim)[0, :, -1]
            torch.testing.assert_close(out[:, i], torch.nn.functional.silu(expected))
            torch.testing.assert_close(conv_state[write_index[i]], window[:, 1:])
        untouched = [j for j in range(cache_size) if j not in write_index.tolist()]
        torch.testing.assert_close(conv_state[untouched], old_conv_state[untouched])

    @parameterized.expand([("decode", [1, 1, 1]), ("varlen", [3, 1, 5])])
    def test_packed_causal_conv1d_forward(self, batch_kind: str, lengths: list[int]) -> None:
        """Checks that packed sequences without a cache give the same output as convolving each sequence on its own.
        Batches with one token per sequence should take the decode path, and the other batches the varlen path."""
        torch.manual_seed(0)
        conv_dim, conv_kernel_size = 5, 4
        conv1d = torch.nn.Conv1d(conv_dim, conv_dim, conv_kernel_size, groups=conv_dim, padding=conv_kernel_size - 1)
        hidden_states = torch.randn(1, conv_dim, sum(lengths))
        cu_seq_lens_q = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)

        decode_path = "transformers.integrations.packed_linear_attention.conv1d.conv1d_and_update_decode"
        with torch.no_grad(), patch(decode_path, wraps=conv1d_and_update_decode) as decode:
            out = packed_causal_conv1d_forward(
                conv1d, hidden_states, None, 0, "silu", cu_seq_lens_q=cu_seq_lens_q, max_length_q=max(lengths)
            )
            self.assertEqual(decode.called, batch_kind == "decode")

            bounds = cu_seq_lens_q.tolist()
            for start, end in zip(bounds[:-1], bounds[1:]):
                expected = conv1d(hidden_states[..., start:end])[..., : end - start]
                torch.testing.assert_close(out[..., start:end], torch.nn.functional.silu(expected))


@require_torch
class PackedGatedDeltaRuleTest(unittest.TestCase):
    def test_gated_delta_rule_varlen(self) -> None:
        """Checks that the gated delta rule over packed sequences gives the same outputs and final states as
        `torch_chunk_gated_delta_rule` run on each sequence alone. The sequences are not sorted by length, and some
        cross the 64-token chunk boundary. The tokens after the last sequence are padding, and should not change the
        other outputs. There are two value heads per key head. The inputs are on the CPU, so this checks the PyTorch
        implementation."""
        torch.manual_seed(0)
        num_k_heads, num_v_heads, k_head_dim, v_head_dim = 2, 4, 16, 8
        lengths = [70, 1, 130, 64, 3]
        num_tokens = sum(lengths) + 5  # 5 padding tokens
        query = torch.randn(1, num_tokens, num_k_heads, k_head_dim)
        key = torch.randn(1, num_tokens, num_k_heads, k_head_dim)
        value = torch.randn(1, num_tokens, num_v_heads, v_head_dim)
        # Decays in log space, small enough for the states to carry over several chunks
        g = -0.05 * torch.rand(1, num_tokens, num_v_heads)
        beta = torch.rand(1, num_tokens, num_v_heads)
        initial_state = torch.randn(len(lengths), num_v_heads, k_head_dim, v_head_dim)
        cu_seqlens = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)

        out, final_state = gated_delta_rule_varlen(
            query,
            key,
            value,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

        bounds = cu_seqlens.tolist()
        for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            expected_out, expected_state = torch_chunk_gated_delta_rule(
                *(x[:, start:end] for x in (query, key, value, g, beta)),
                initial_state=initial_state[i : i + 1],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            torch.testing.assert_close(out[:, start:end], expected_out, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(final_state[i : i + 1], expected_state, atol=1e-4, rtol=1e-4)

    def test_gated_delta_rule_decode(self) -> None:
        """Checks that decoding one token per sequence gives the same outputs and final states as one step of
        `torch_recurrent_gated_delta_rule`. There are two value heads per key head. The inputs are on the CPU, so this
        checks the PyTorch implementation."""
        torch.manual_seed(0)
        num_k_heads, num_v_heads, k_head_dim, v_head_dim = 2, 4, 16, 8
        query = torch.randn(3, 1, num_k_heads, k_head_dim)
        key = torch.randn(3, 1, num_k_heads, k_head_dim)
        value = torch.randn(3, 1, num_v_heads, v_head_dim)
        g = -torch.rand(3, 1, num_v_heads)  # decays in log space
        beta = torch.rand(3, 1, num_v_heads)
        initial_state = torch.randn(3, num_v_heads, k_head_dim, v_head_dim)
        inputs = {"g": g, "beta": beta, "initial_state": initial_state, "output_final_state": True}

        out, final_state = gated_delta_rule_decode(query, key, value, **inputs, use_qk_l2norm_in_kernel=True)

        # The reference takes the sequences as a batch of single-token sequences
        expected_out, expected_state = torch_recurrent_gated_delta_rule(
            query, key, value, **inputs, use_qk_l2norm_in_kernel=True
        )
        torch.testing.assert_close(out, expected_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(final_state, expected_state, atol=1e-5, rtol=1e-5)


@require_torch
class SupportsPackedEvalTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("no_cu_seq_lens", {}, torch.no_grad, "original"),
            ("cu_seq_lens_none", {"cu_seq_lens_q": None}, torch.no_grad, "original"),
            ("grad_enabled", {"cu_seq_lens_q": torch.tensor([0, 2])}, torch.enable_grad, "original"),
            ("no_grad", {"cu_seq_lens_q": torch.tensor([0, 2])}, torch.no_grad, "packed"),
            ("inference_mode", {"cu_seq_lens_q": torch.tensor([0, 2])}, torch.inference_mode, "packed"),
        ]
    )
    def test_routing(self, _: str, kwargs: dict, grad_mode: type, expected: str) -> None:
        """Checks that the decorator calls the packed version only when `cu_seq_lens_q` is passed and gradients are
        disabled. Otherwise, it calls the original function."""

        @supports_packed_inference(lambda *args, **kwargs: "packed")
        def func(*args, **kwargs) -> str:
            return "original"

        with grad_mode():
            self.assertEqual(func(**kwargs), expected)
