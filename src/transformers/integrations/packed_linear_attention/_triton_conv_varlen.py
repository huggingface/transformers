# Copyright 2026 The HuggingFace Inc. team.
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
"""[scratch] Triton kernels for the varlen steps of the packed conv1d: the depthwise causal convolution of packed
sequences, each continuing from its conv state, then the next states written in place in the paged cache. They replace
the torch version, a dozen full-size kernels and the gathers of the states (the umbrella's kernels from 4eeb886079,
reading and writing the states in place)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _conv1d_varlen_kernel(
    X, W, Bias, State, ReadRows, CuSeqlens, Out, num_tokens, num_seqs, conv_dim,
    stride_x_t, stride_x_c, stride_w_c, stride_s_row, stride_s_c, stride_s_pos, stride_o_t, stride_o_c,
    KW: tl.constexpr, HAS_BIAS: tl.constexpr, SILU: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr,
    LOG_SEQS: tl.constexpr,
):  # fmt: skip
    """One program per (block of BT tokens, block of BC channels). Each token finds its sequence by a binary search of
    the cumulative lengths (padding past the last sequence counts in the last one), then sums its window: the inputs
    from its sequence's start on, the conv state of its sequence before."""
    o_t = tl.program_id(0) * BT + tl.arange(0, BT)
    o_c = tl.program_id(1) * BC + tl.arange(0, BC)
    t_mask = o_t < num_tokens
    c_mask = o_c < conv_dim
    # The sequence of a token is the last s with cu_seqlens[s] <= token, in [0, num_seqs - 1]
    lo = tl.zeros([BT], dtype=tl.int32)
    hi = tl.full([BT], num_seqs - 1, dtype=tl.int32)
    for _ in tl.static_range(LOG_SEQS):
        mid = (lo + hi + 1) // 2
        go_up = tl.load(CuSeqlens + mid) <= o_t
        lo = tl.where(go_up, mid, lo)
        hi = tl.where(go_up, hi, mid - 1)
    start = tl.load(CuSeqlens + lo)
    read_row = tl.load(ReadRows + lo).to(tl.int64)
    mask = t_mask[:, None] & c_mask[None, :]
    # Accumulate in fp32 from the last tap to the first, after the bias, as the torch version does
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(Bias + o_c, mask=c_mask, other=0.0).to(tl.float32)[None, :]
    for i in tl.static_range(KW):
        k = KW - 1 - i
        position = o_t - (KW - 1) + k
        from_inputs = position >= start
        x = tl.load(
            X + tl.maximum(position, 0)[:, None] * stride_x_t + o_c[None, :] * stride_x_c,
            mask=mask & from_inputs[:, None], other=0.0,
        )  # fmt: skip
        state_pos = tl.minimum(tl.maximum(position - start + (KW - 1), 0), KW - 2)
        s = tl.load(
            State + read_row[:, None] * stride_s_row + o_c[None, :] * stride_s_c + state_pos[:, None] * stride_s_pos,
            mask=mask & (~from_inputs)[:, None], other=0.0,
        )  # fmt: skip
        w = tl.load(W + o_c * stride_w_c + k, mask=c_mask, other=0.0).to(tl.float32)
        acc += (x.to(tl.float32) + s.to(tl.float32)) * w[None, :]
    if SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(Out + o_t[:, None] * stride_o_t + o_c[None, :] * stride_o_c, acc.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _conv1d_varlen_states_kernel(
    X, State, ReadRows, WriteRows, CuSeqlens, conv_dim,
    stride_x_t, stride_x_c, stride_s_row, stride_s_c, stride_s_pos,
    KW: tl.constexpr, BC: tl.constexpr,
):  # fmt: skip
    """One program per (sequence, block of BC channels). The next state is the last KW - 1 inputs of (state ++ new
    tokens). Read and write rows can be the same: position j is written after its value is read, and the state
    positions read later are past j."""
    i_n = tl.program_id(0)
    o_c = tl.program_id(1) * BC + tl.arange(0, BC)
    c_mask = o_c < conv_dim
    start = tl.load(CuSeqlens + i_n)
    end = tl.load(CuSeqlens + i_n + 1)
    read_base = State + tl.load(ReadRows + i_n).to(tl.int64) * stride_s_row + o_c * stride_s_c
    write_base = State + tl.load(WriteRows + i_n).to(tl.int64) * stride_s_row + o_c * stride_s_c
    for j in tl.static_range(KW - 1):
        position = end - (KW - 1) + j
        if position >= start:
            value = tl.load(X + position * stride_x_t + o_c * stride_x_c, mask=c_mask, other=0.0)
        else:
            value = tl.load(read_base + (position - start + (KW - 1)) * stride_s_pos, mask=c_mask, other=0.0)
        tl.store(write_base + j * stride_s_pos, value.to(State.dtype.element_ty), mask=c_mask)


# The states are a view of the cache's bytes in another dtype: an in-place write dynamo cannot functionalize, so the
# kernels run outside any compiled graph
@torch.compiler.disable
def conv1d_varlen_inplace(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    cu_seq_lens_q: torch.Tensor,
    read_index: torch.Tensor,
    write_index: torch.Tensor,
    activation: str | None = None,
) -> torch.Tensor:
    """Same signature as `conv1d_and_update_varlen`, with a cache and indices. `hidden_states` [conv_dim, num_tokens],
    `weight` [conv_dim, conv_kernel_size], `conv_state` [cache_size, conv_dim, conv_kernel_size - 1] updated in place.
    Returns the output [conv_dim, num_tokens] (token-major in memory, as the torch version), accumulated in fp32 and
    activated before the cast."""
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported activation for the varlen conv kernel: {activation}")
    conv_dim, num_tokens = hidden_states.shape
    num_seqs = cu_seq_lens_q.shape[0] - 1
    out = torch.empty(num_tokens, conv_dim, dtype=hidden_states.dtype, device=hidden_states.device).t()
    block_t, block_c = 32, 128
    _conv1d_varlen_kernel[(triton.cdiv(num_tokens, block_t), triton.cdiv(conv_dim, block_c))](
        hidden_states, weight, bias if bias is not None else weight, conv_state, read_index, cu_seq_lens_q, out,
        num_tokens, num_seqs, conv_dim, hidden_states.stride(1), hidden_states.stride(0), weight.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), out.stride(1), out.stride(0),
        KW=weight.shape[-1], HAS_BIAS=bias is not None, SILU=activation is not None, BT=block_t, BC=block_c,
        # A fixed search depth up to 1,024 sequences (extra steps are no-ops): a depth per batch size compiled a kernel
        # (~0.45 s) for each new one, inside the step of a request
        LOG_SEQS=max(10, (num_seqs - 1).bit_length()),
    )  # fmt: skip
    # Launched after the conv, which reads the old states
    _conv1d_varlen_states_kernel[(num_seqs, triton.cdiv(conv_dim, block_c))](
        hidden_states, conv_state, read_index, write_index, cu_seq_lens_q, conv_dim,
        hidden_states.stride(1), hidden_states.stride(0), conv_state.stride(0), conv_state.stride(1),
        conv_state.stride(2), KW=weight.shape[-1], BC=block_c,
    )  # fmt: skip
    return out
