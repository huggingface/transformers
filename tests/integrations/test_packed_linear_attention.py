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
from functools import partial
from unittest.mock import Mock, patch

import torch
from parameterized import parameterized

from transformers.generation.continuous_batching import PagedAttentionCache
from transformers.generation.continuous_batching.cache_allocators import LinearAttentionCacheAllocator
from transformers.integrations.packed_linear_attention.conv1d import (
    conv1d_and_update_decode,
    packed_causal_conv1d_forward,
)
from transformers.integrations.packed_linear_attention.gated_delta_net import (
    gated_delta_rule_decode,
    load_fla_kernel,
    packed_gated_delta_rule_forward,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule
from transformers.testing_utils import require_torch, require_torch_accelerator, slow, torch_device


# Most models use a kernel of 4, LFM2 uses 3 and LFM3 uses 7
CONV_KERNEL_SIZES = [2, 3, 4, 7]


@require_torch
class PackedCausalConv1dTest(unittest.TestCase):
    @parameterized.expand([(conv_kernel_size,) for conv_kernel_size in CONV_KERNEL_SIZES])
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

    @parameterized.expand(
        [
            (batch_kind, lengths, conv_kernel_size)
            for batch_kind, lengths in [("decode", [1, 1, 1]), ("varlen", [3, 1, 5])]
            for conv_kernel_size in CONV_KERNEL_SIZES
        ]
    )
    def test_packed_causal_conv1d_forward(self, batch_kind: str, lengths: list[int], conv_kernel_size: int) -> None:
        """Checks that packed sequences without a cache give the same output as convolving each sequence on its own.
        Batches with one token per sequence should take the decode path, and the other batches the varlen path."""
        torch.manual_seed(0)
        conv_dim = 5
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


GATED_DELTA_RULE_BATCHES = [
    ("decode", [1, 1, 1], 0),
    ("varlen", [70, 1, 130], 0),
    ("varlen", [70, 1, 130, 0, 0], 7),
]


def make_gated_delta_rule_batch(
    lengths: list[int],
    num_padding_tokens: int,
    device: str | torch.device = "cpu",
    k_head_dim: int = 16,
    v_head_dim: int = 8,
) -> tuple[tuple, dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds random inputs for `packed_gated_delta_rule_forward`: sequences of the given lengths, then a few padding
    tokens, with a paged cache of recurrent states. Returns the positional and keyword arguments of the forward, the
    cache tensor, and the read and write indices of the sequences in it.

    Like in continuous batching, the read and write indices are lists with one tensor per allocator, and the cache
    picks the second one for this layer. The first sequence reads and writes the same slot. The second sequence has no
    past, so it reads slot 0, which is all zeros. Padding sequences, if any, read slot 0 and write slot 7."""
    torch.manual_seed(0)
    num_k_heads, num_v_heads, cache_size = 2, 4, 8
    num_sequences, num_tokens = len(lengths), sum(lengths) + num_padding_tokens
    query = torch.randn(1, num_tokens, num_k_heads, k_head_dim, device=device)
    key = torch.randn(1, num_tokens, num_k_heads, k_head_dim, device=device)
    value = torch.randn(1, num_tokens, num_v_heads, v_head_dim, device=device)
    g = -torch.rand(1, num_tokens, num_v_heads, device=device)
    beta = torch.rand(1, num_tokens, num_v_heads, device=device)
    cu_seq_lens_q = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device)

    recurrent_states = torch.randn(cache_size, num_v_heads, k_head_dim, v_head_dim, device=device)
    recurrent_states[0] = 0
    read_index = torch.tensor([3, 0, 5, 0, 0][:num_sequences], device=device)
    write_index = torch.tensor([3, 2, 5, 7, 7][:num_sequences], device=device)

    # The cache uses the real `get_recurrent_state` of the paged cache, which selects the indices of this layer
    allocator = Mock(spec=LinearAttentionCacheAllocator, index=1)
    allocator.get_recurrent_state.return_value = recurrent_states
    cache = Mock(spec=PagedAttentionCache, layer_to_allocator={0: allocator})
    cache.get_recurrent_state = partial(PagedAttentionCache.get_recurrent_state, cache)
    full_attention_index = torch.arange(num_tokens, device=device)

    args = (query, key, value, g, beta, cache, 0)
    kwargs = {
        "cu_seq_lens_q": cu_seq_lens_q,
        "max_length_q": max(lengths),
        "read_index": [full_attention_index, read_index],
        "write_index": [full_attention_index, write_index],
    }
    return args, kwargs, recurrent_states, read_index, write_index


@require_torch
class PackedGatedDeltaRuleTest(unittest.TestCase):
    @parameterized.expand(GATED_DELTA_RULE_BATCHES)
    def test_packed_gated_delta_rule_forward(
        self, batch_kind: str, lengths: list[int], num_padding_tokens: int
    ) -> None:
        """Checks that packed sequences give the same outputs and final states as running the gated delta rule on each
        sequence on its own. Each sequence reads its state from the cache at its read index, and writes its final state
        at its write index. The other slots of the cache should not change. In the last case, the batch ends with two
        empty padding sequences and a few padding tokens. Batches with one token per sequence should take the decode
        path, and the other batches the varlen path."""
        args, kwargs, recurrent_states, read_index, write_index = make_gated_delta_rule_batch(
            lengths, num_padding_tokens
        )
        query, key, value, g, beta = args[:5]
        old_recurrent_states = recurrent_states.clone()

        decode_path = "transformers.integrations.packed_linear_attention.gated_delta_net.gated_delta_rule_decode"
        with patch(decode_path, wraps=gated_delta_rule_decode) as decode:
            out = packed_gated_delta_rule_forward(*args, **kwargs)
            self.assertEqual(decode.called, batch_kind == "decode")

        bounds = kwargs["cu_seq_lens_q"].tolist()
        for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            if start == end:
                continue  # padding sequences have no output to check
            expected_out, expected_state = torch_recurrent_gated_delta_rule(
                query[:, start:end],
                key[:, start:end],
                value[:, start:end],
                g=g[:, start:end],
                beta=beta[:, start:end],
                initial_state=old_recurrent_states[read_index[i]][None],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            torch.testing.assert_close(out[:, start:end], expected_out, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(recurrent_states[write_index[i]], expected_state[0], atol=1e-4, rtol=1e-4)
        untouched = [j for j in range(recurrent_states.shape[0]) if j not in write_index.tolist()]
        torch.testing.assert_close(recurrent_states[untouched], old_recurrent_states[untouched])

    @parameterized.expand(GATED_DELTA_RULE_BATCHES)
    @slow
    @require_torch_accelerator
    def test_packed_gated_delta_rule_forward_with_fla_kernels(
        self, _batch_kind: str, lengths: list[int], num_padding_tokens: int
    ) -> None:
        """Checks that the `kernels-community/fla` kernels give the same outputs and cache as the PyTorch functions.
        The outputs of padding tokens are left out: they are undefined, and the kernels leave garbage there."""
        device = torch.device(torch_device)
        self.assertIsNotNone(load_fla_kernel(device), "The `fla` kernels did not load from the Hub")
        num_real_tokens = sum(lengths)

        # The reference runs the PyTorch functions, as if the kernels did not load
        args, kwargs, expected_states, _, _ = make_gated_delta_rule_batch(lengths, num_padding_tokens, device, 64, 32)
        load_path = "transformers.integrations.packed_linear_attention.gated_delta_net.load_fla_kernel"
        with patch(load_path, return_value=None):
            expected_out = packed_gated_delta_rule_forward(*args, **kwargs)

        args, kwargs, recurrent_states, _, _ = make_gated_delta_rule_batch(lengths, num_padding_tokens, device, 64, 32)
        out = packed_gated_delta_rule_forward(*args, **kwargs)

        torch.testing.assert_close(out[:, :num_real_tokens], expected_out[:, :num_real_tokens], atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(recurrent_states, expected_states, atol=1e-2, rtol=1e-2)
