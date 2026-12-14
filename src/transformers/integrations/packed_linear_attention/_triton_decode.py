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
"""[scratch] Triton kernels for the decode steps of packed linear attention: one token per sequence, the states read
and written in place in the paged cache, at each sequence's read and write index. They replace a gather, the update and
a scatter (conv: 31 -> 13.5 us a layer, gated delta rule: 98 -> 83 us a layer for 128 sequences of Qwen3-Next-80B-A3B on
a B300, the umbrella's kernels 4eeb886079 and 5d3874748b), or fla's GDN-2 recurrent kernel and its broadcast gates
(Mamba2: 17.6 -> 7.7 us for 8 sequences of Granite-4.0-H-Small on an H100, 225 -> 185 us for 128, bf16 states)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _conv1d_decode_kernel(
    X, W, Bias, State, ReadRows, WriteRows, Out,
    stride_x_c, stride_x_n, stride_w_c, stride_s_row, stride_s_c, stride_s_pos, stride_o_c, stride_o_n, conv_dim,
    KW: tl.constexpr, BC: tl.constexpr, HAS_BIAS: tl.constexpr, SILU: tl.constexpr,
):  # fmt: skip
    """One program per (block of BC channels, sequence). The window is the state of the sequence (its last KW - 1
    inputs) and its new token: the output is the dot product of the window with the weights, the new state the window
    shifted by one. Read and write rows can be the same: each state position is read before it is overwritten."""
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    o_c = i_c * BC + tl.arange(0, BC)
    mask = o_c < conv_dim
    read_row = tl.load(ReadRows + i_n).to(tl.int64)
    write_row = tl.load(WriteRows + i_n).to(tl.int64)
    x = tl.load(X + o_c * stride_x_c + i_n * stride_x_n, mask=mask, other=0.0)
    acc = tl.load(W + o_c * stride_w_c + (KW - 1), mask=mask, other=0.0).to(tl.float32) * x.to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(Bias + o_c, mask=mask, other=0.0).to(tl.float32)
    read_base = State + read_row * stride_s_row + o_c * stride_s_c
    write_base = State + write_row * stride_s_row + o_c * stride_s_c
    for j in tl.static_range(KW - 1):
        s = tl.load(read_base + j * stride_s_pos, mask=mask, other=0.0)
        acc += tl.load(W + o_c * stride_w_c + j, mask=mask, other=0.0).to(tl.float32) * s.to(tl.float32)
        if j > 0:
            tl.store(write_base + (j - 1) * stride_s_pos, s, mask=mask)
    tl.store(write_base + (KW - 2) * stride_s_pos, x.to(State.dtype.element_ty), mask=mask)
    if SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(Out + o_c * stride_o_c + i_n * stride_o_n, acc.to(Out.dtype.element_ty), mask=mask)


# The states are a view of the cache's bytes in another dtype: an in-place write dynamo cannot functionalize, so the
# kernels run outside the compiled graph (inside the step's CUDA graph all the same)
@torch.compiler.disable
def conv1d_decode_inplace(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    read_index: torch.Tensor,
    write_index: torch.Tensor,
    activation: str | None,
) -> torch.Tensor:
    """`hidden_states` [conv_dim, num_sequences], `weight` [conv_dim, conv_kernel_size], `conv_state` [cache_size,
    conv_dim, conv_kernel_size - 1] updated in place. Returns the output [conv_dim, num_sequences], accumulated in fp32
    and activated before the cast, as the varlen path does."""
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported activation for the conv decode kernel: {activation}")
    conv_dim, num_sequences = hidden_states.shape
    out = torch.empty_like(hidden_states)
    block_c = 256
    grid = (triton.cdiv(conv_dim, block_c), num_sequences)
    _conv1d_decode_kernel[grid](
        hidden_states, weight, bias if bias is not None else weight, conv_state, read_index, write_index, out,
        hidden_states.stride(0), hidden_states.stride(1), weight.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), out.stride(0), out.stride(1), conv_dim,
        KW=weight.shape[-1], BC=block_c, HAS_BIAS=bias is not None, SILU=activation is not None, num_warps=4,
    )  # fmt: skip
    return out


@triton.jit
def _gated_delta_rule_decode_kernel(
    Q, K_, V_, G, Beta, State, ReadRows, WriteRows, Out, scale,
    stride_q_n, stride_q_h, stride_k_n, stride_k_h, stride_v_n, stride_v_h, stride_g_n, stride_b_n, stride_slot,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):  # fmt: skip
    """One program per (block of BV value columns, value head, sequence). The state tile [K, BV] of the sequence's
    head is read at its read row, decayed, corrected by the delta rule and written at its write row. Queries and keys
    are L2-normalized in the kernel, as fla's `use_qk_l2norm_in_kernel`."""
    i_v = tl.program_id(0)
    i_hv = tl.program_id(1)
    i_n = tl.program_id(2)
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    read_row = tl.load(ReadRows + i_n).to(tl.int64)
    write_row = tl.load(WriteRows + i_n).to(tl.int64)
    tile = i_hv * K * V + o_k[:, None] * V + o_v[None, :]
    h = tl.load(State + read_row * stride_slot + tile, mask=mask_h, other=0.0).to(tl.float32)

    q = tl.load(Q + i_n * stride_q_n + i_h * stride_q_h + o_k, mask=mask_k, other=0.0).to(tl.float32)
    k = tl.load(K_ + i_n * stride_k_n + i_h * stride_k_h + o_k, mask=mask_k, other=0.0).to(tl.float32)
    v = tl.load(V_ + i_n * stride_v_n + i_hv * stride_v_h + o_v, mask=mask_v, other=0.0).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q) + 1e-6) * scale
    k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
    g = tl.load(G + i_n * stride_g_n + i_hv).to(tl.float32)
    beta = tl.load(Beta + i_n * stride_b_n + i_hv).to(tl.float32)

    h = h * tl.exp(g)
    v = (v - tl.sum(h * k[:, None], 0)) * beta
    h = h + k[:, None] * v[None, :]
    o = tl.sum(h * q[:, None], 0)
    tl.store(Out + (i_n * HV + i_hv) * V + o_v, o.to(Out.dtype.element_ty), mask=mask_v)
    tl.store(State + write_row * stride_slot + tile, h.to(State.dtype.element_ty), mask=mask_h)


@torch.compiler.disable
def gated_delta_rule_decode_inplace(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
    read_index: torch.Tensor,
    write_index: torch.Tensor,
) -> torch.Tensor:
    """`query` and `key` [num_sequences, num_k_heads, k_head_dim], `value` [num_sequences, num_v_heads, v_head_dim],
    `g` and `beta` [num_sequences, num_v_heads], `recurrent_state` [cache_size, num_v_heads, k_head_dim, v_head_dim]
    updated in place. Returns the output [num_sequences, num_v_heads, v_head_dim]."""
    num_sequences, num_k_heads, head_k = key.shape
    _, num_v_heads, head_v = value.shape
    if recurrent_state.stride()[1:] != (head_k * head_v, head_v, 1):
        raise ValueError(
            f"The recurrent states must be contiguous past their first dim, got {recurrent_state.stride()}"
        )
    if any(t.stride(-1) != 1 for t in (query, key, value, g, beta)):
        raise ValueError("The inputs of the gated delta rule decode kernel must be contiguous in their last dim")
    out = torch.empty(num_sequences, num_v_heads, head_v, dtype=value.dtype, device=value.device)
    # Bandwidth bound: 2.9 TB/s on an H100 for 128 sequences of Qwen3-Next-80B-A3B (fp32 states), 4% above 32 / 4 warps
    # Head dims below the block (16 on tiny test models) are masked
    block_v = min(64, triton.next_power_of_2(head_v))
    # Heads and sequences on their own grid axes: on one axis, 2,048 sequences of 32 heads overflow its 65,535 programs
    grid = (triton.cdiv(head_v, block_v), num_v_heads, num_sequences)
    _gated_delta_rule_decode_kernel[grid](
        query, key, value, g, beta, recurrent_state, read_index, write_index, out, head_k**-0.5,
        query.stride(0), query.stride(1), key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        g.stride(0), beta.stride(0), recurrent_state.stride(0),
        H=num_k_heads, HV=num_v_heads, K=head_k, V=head_v, BK=triton.next_power_of_2(head_k), BV=block_v, num_warps=2,
        num_stages=1,
    )  # fmt: skip
    return out


@triton.jit
def _ssd_decode_kernel(
    X, B, C, Dt, LogDecay, State, ReadRows, WriteRows, Out,
    stride_x_n, stride_x_h, stride_b_n, stride_b_g, stride_c_n, stride_c_g, stride_dt_n, stride_slot,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """One program per (block of BP rows of the head dim, head, sequence). The state tile [BP, N] of the sequence's
    head is read at its read row, decayed, added dt * x B^T and written at its write row; the output is the tile times
    C. The Mamba2 step, as fla's GDN-2 recurrent kernel runs it with no erase gate."""
    i_p = tl.program_id(0)
    i_h = tl.program_id(1)
    i_n = tl.program_id(2)
    i_g = i_h // (H // G)
    o_p = i_p * BP + tl.arange(0, BP)
    o_s = tl.arange(0, BN)
    mask_p = o_p < P
    mask_s = o_s < N
    mask_h = mask_p[:, None] & mask_s[None, :]

    read_row = tl.load(ReadRows + i_n).to(tl.int64)
    write_row = tl.load(WriteRows + i_n).to(tl.int64)
    tile = i_h * P * N + o_p[:, None] * N + o_s[None, :]
    h = tl.load(State + read_row * stride_slot + tile, mask=mask_h, other=0.0).to(tl.float32)

    x = tl.load(X + i_n * stride_x_n + i_h * stride_x_h + o_p, mask=mask_p, other=0.0).to(tl.float32)
    b = tl.load(B + i_n * stride_b_n + i_g * stride_b_g + o_s, mask=mask_s, other=0.0).to(tl.float32)
    c = tl.load(C + i_n * stride_c_n + i_g * stride_c_g + o_s, mask=mask_s, other=0.0).to(tl.float32)
    dt = tl.load(Dt + i_n * stride_dt_n + i_h).to(tl.float32)
    decay = tl.exp(tl.load(LogDecay + i_n * stride_dt_n + i_h).to(tl.float32))

    h = h * decay + (dt * x)[:, None] * b[None, :]
    y = tl.sum(h * c[None, :], 1)
    tl.store(Out + (i_n * H + i_h) * P + o_p, y.to(Out.dtype.element_ty), mask=mask_p)
    tl.store(State + write_row * stride_slot + tile, h.to(State.dtype.element_ty), mask=mask_h)


@torch.compiler.disable
def ssd_decode_inplace(
    x: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
    log_decay: torch.Tensor,
    recurrent_state: torch.Tensor,
    read_index: torch.Tensor,
    write_index: torch.Tensor,
) -> torch.Tensor:
    """`x` [num_sequences, num_heads, head_dim], `B` and `C` [num_sequences, n_groups, ssm_state_size], `dt` and
    `log_decay` [num_sequences, num_heads] (same strides), `recurrent_state` [cache_size, num_heads, head_dim,
    ssm_state_size] updated in place. Returns the output [num_sequences, num_heads, head_dim], without the D skip."""
    num_sequences, num_heads, head_dim = x.shape
    n_groups, state_size = B.shape[1:]
    if recurrent_state.stride()[1:] != (head_dim * state_size, state_size, 1):
        raise ValueError(
            f"The recurrent states must be contiguous past their first dim, got {recurrent_state.stride()}"
        )
    if any(t.stride(-1) != 1 for t in (x, B, C, dt, log_decay)) or dt.stride() != log_decay.stride():
        raise ValueError("The inputs of the SSD decode kernel must be contiguous in their last dim")
    out = torch.empty(num_sequences, num_heads, head_dim, dtype=x.dtype, device=x.device)
    block_p = min(16, triton.next_power_of_2(head_dim))
    # Heads and sequences on their own grid axes: on one axis, 512 sequences of Granite-4.0-H-Small's 128 heads overflow
    # its 65,535 programs
    grid = (triton.cdiv(head_dim, block_p), num_heads, num_sequences)
    _ssd_decode_kernel[grid](
        x, B, C, dt, log_decay, recurrent_state, read_index, write_index, out,
        x.stride(0), x.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), dt.stride(0),
        recurrent_state.stride(0), H=num_heads, G=n_groups, P=head_dim, N=state_size, BP=block_p,
        BN=triton.next_power_of_2(state_size), num_warps=2,
    )  # fmt: skip
    return out
