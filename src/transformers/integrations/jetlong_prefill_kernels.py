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

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["far_length", "prefix"])
def _merge_kernel(
    Near,
    Far,
    NearLSE,
    FarLSE,
    Indices,
    far_length,
    prefix,
    near_b,
    near_t,
    near_h,
    near_d: tl.constexpr,
    far_b,
    far_t,
    far_h,
    far_d: tl.constexpr,
    lse_near_b,
    lse_near_h,
    lse_near_t,
    lse_far_b,
    lse_far_h,
    lse_far_t,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    INDEXED: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    far_token = row // HEADS
    head = row % HEADS
    valid = far_token < far_length
    if INDEXED:
        near_token = tl.load(Indices + far_token, valid, other=0).to(tl.int64)
    else:
        near_token = far_token + prefix
    channel = tl.arange(0, BLOCK_WIDTH)
    live = valid[:, None] & (channel[None, :] < WIDTH)

    lse_near = tl.load(NearLSE + batch * lse_near_b + head * lse_near_h + near_token * lse_near_t, valid, other=0)
    lse_far = tl.load(FarLSE + batch * lse_far_b + head * lse_far_h + far_token * lse_far_t, valid, other=0)
    channel64 = channel[None, :].to(tl.int64)
    near_ptr = Near + (batch * near_b + near_token * near_t + head * near_h)[:, None] + channel64 * near_d
    far_ptr = Far + (batch * far_b + far_token * far_t + head * far_h)[:, None] + channel64 * far_d
    near = tl.load(near_ptr, live, other=0).to(tl.float32)
    far = tl.load(far_ptr, live, other=0).to(tl.float32)

    # Keep the operations in the same order as logaddexp, exp, mul, and
    # addcmul(value=1) so the fused launch preserves the legacy FP32 rounding.
    empty = (lse_near == -float("inf")) & (lse_far == -float("inf"))
    delta = tl.where(empty, 0.0, -tl.abs(lse_near - lse_far))
    normalizer = tl.maximum(lse_near, lse_far) + libdevice.log1p(libdevice.exp(delta))
    normalizer = tl.where(empty, 0.0, normalizer)
    near_weight = libdevice.exp(lse_near - normalizer)
    far_weight = libdevice.exp(lse_far - normalizer)
    out = near * near_weight[:, None] + far * far_weight[:, None]
    out = tl.where(empty[:, None], 0.0, out)
    tl.store(near_ptr, out, live)


def merge_jetlong_prefill(
    near: torch.Tensor,
    near_lse: torch.Tensor,
    far: torch.Tensor,
    far_lse: torch.Tensor,
    *,
    prefix: int = 0,
    indices: torch.Tensor | None = None,
) -> None:
    """Merge into a fresh FlashAttention result in BSHD, with optional insertion indices for packed output."""
    batch, _, heads, width = near.shape
    far_length = far.shape[1]
    if far_length == 0:
        return
    far, near_lse, far_lse = (tensor.resolve_neg() for tensor in (far, near_lse, far_lse))
    block_width = triton.next_power_of_2(width)
    rows = min(16, max(1, 2048 // block_width))
    _merge_kernel[(triton.cdiv(far_length * heads, rows), batch)](
        near,
        far,
        near_lse,
        far_lse,
        near if indices is None else indices.resolve_neg(),
        far_length,
        prefix,
        *near.stride(),
        *far.stride(),
        *near_lse.stride(),
        *far_lse.stride(),
        HEADS=heads,
        WIDTH=width,
        BLOCK_WIDTH=block_width,
        ROWS=rows,
        INDEXED=indices is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )


@triton.jit(do_not_specialize=["source_length", "tokens", "stride_b", "stride_h"])
def _pack_rotation_kernel(
    States,
    Indices,
    Cos,
    Sin,
    Gain,
    Output,
    source_length,
    tokens,
    stride_b,
    stride_h,
    stride_t: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    PAIRS: tl.constexpr,
    ROTARY_OFFSET: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    FULL_HALF_SPLIT: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    channel = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    head = tl.program_id(2).to(tl.int64)
    physical = tl.load(Indices + token, token < tokens, other=0).to(tl.int32)
    batch = (physical // source_length).to(tl.int64)
    time = (physical % source_length).to(tl.int64)
    offset = (token.to(tl.int64) * HEADS + head) * OUTPUT_WIDTH
    row = batch * stride_b + head * stride_h + time * stride_t
    live = token[:, None] < tokens
    if FULL_HALF_SPLIT:
        # Each pair uses the same two inputs and the same phase for both outputs.
        # Keep the two rounded products and the final sum in the original order.
        first_ptr = row[:, None] + channel[None, :]
        pair_ptr = physical.to(tl.int64)[:, None] * PAIRS + channel[None, :]
        first = tl.load(States + first_ptr, live, other=0).to(tl.float32)
        second = tl.load(States + first_ptr + PAIRS, live, other=0).to(tl.float32)
        cos = tl.load(Cos + pair_ptr, live, other=1)
        sin = tl.load(Sin + pair_ptr, live, other=0)
        first_out = first * cos + (-second) * sin
        second_out = second * cos + first * sin
        if HAS_GAIN:
            gain = tl.load(Gain + physical, token < tokens, other=1)
            first_out *= gain[:, None]
            second_out *= gain[:, None]
        out = Output + offset[:, None] + channel[None, :]
        tl.store(out, first_out, live)
        tl.store(out + PAIRS, second_out, live)
        return

    rotary_channel = channel - ROTARY_OFFSET
    rotary = (rotary_channel >= 0) & (rotary_channel < 2 * PAIRS)
    if INTERLEAVED:
        pair = rotary_channel // 2
        first = (rotary_channel % 2) == 0
        partner = (rotary_channel ^ 1) + ROTARY_OFFSET
    else:
        first = rotary_channel < PAIRS
        pair = tl.where(first, rotary_channel, rotary_channel - PAIRS)
        partner = tl.where(first, channel + PAIRS, channel - PAIRS)
    channel_mask = channel[None, :] < WIDTH
    rotation_mask = live & rotary[None, :]
    states = tl.load(States + row[:, None] + channel[None, :], live & channel_mask, other=0).to(tl.float32)
    paired = tl.load(States + row[:, None] + partner[None, :], rotation_mask, other=0).to(tl.float32)
    coeff = physical.to(tl.int64)[:, None] * PAIRS + pair[None, :]
    cos = tl.load(Cos + coeff, rotation_mask, other=1)
    sin = tl.load(Sin + coeff, rotation_mask, other=0)
    rotated = states * cos + tl.where(first[None, :], -paired, paired) * sin
    if HAS_GAIN:
        gain = tl.load(Gain + physical, token < tokens, other=1)
        rotated *= gain[:, None]
    data = tl.where(rotary[None, :], rotated, states)
    out = offset[:, None] + channel[None, :]
    tl.store(Output + out, data, live & (channel[None, :] < OUTPUT_WIDTH))


def pack_jetlong_rotation(states, indices, coefficients, layout, output_width):
    """Gather, rotate, and pad far-branch tokens in THD order."""
    states = states.resolve_neg()
    _, heads, source_length, width = states.shape
    cos, sin, gain = coefficients
    cos, sin = cos.resolve_neg(), sin.resolve_neg()
    if gain is not None:
        gain = gain.resolve_neg()
    pairs = cos.shape[-1]
    rotary_offset = width - 2 * pairs if layout.startswith("suffix_") else 0
    interleaved = layout.endswith("interleaved")
    tokens = indices.numel()
    output = states.new_empty((tokens, heads, output_width))
    # The regular half-split case benefits from sharing the phase and pair loads.
    pairwise = not interleaved and 2 * pairs == width == output_width and pairs in (16, 32, 64, 128)
    channels = pairs if pairwise else output_width
    block_d = min(128, triton.next_power_of_2(channels))
    block_t = min(32, (2048 if pairwise else 1024) // block_d)
    _pack_rotation_kernel[(triton.cdiv(tokens, block_t), triton.cdiv(channels, block_d), heads)](
        states,
        indices.resolve_neg(),
        cos,
        sin,
        cos if gain is None else gain,
        output,
        source_length,
        tokens,
        *states.stride()[:3],
        HEADS=heads,
        WIDTH=width,
        OUTPUT_WIDTH=output_width,
        PAIRS=pairs,
        ROTARY_OFFSET=rotary_offset,
        INTERLEAVED=interleaved,
        HAS_GAIN=gain is not None,
        FULL_HALF_SPLIT=pairwise,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["source_length", "tokens", "stride_b", "stride_h"])
def _gather_tokens_kernel(
    Input,
    Indices,
    Output,
    source_length,
    tokens,
    stride_b,
    stride_h,
    stride_t: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    column = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    physical = tl.load(Indices + token, token < tokens, other=0).to(tl.int32)
    row = (physical // source_length).to(tl.int64) * stride_b + (physical % source_length).to(tl.int64) * stride_t
    head, channel = column // OUTPUT_WIDTH, column % OUTPUT_WIDTH
    live = (token[:, None] < tokens) & (head[None, :] < HEADS)
    data = tl.load(
        Input + row[:, None] + head[None, :].to(tl.int64) * stride_h + channel[None, :],
        live & (channel[None, :] < WIDTH),
        other=0,
    )
    tl.store(Output + token.to(tl.int64)[:, None] * HEADS * OUTPUT_WIDTH + column[None, :], data, live)


def gather_jetlong_prefill(states, indices, width):
    """Gather and zero-pad packed Q, K, or V in one launch."""
    states = states.resolve_neg()
    _, heads, source_length, source_width = states.shape
    tokens = indices.numel()
    out = states.new_empty((tokens, heads, width))
    block_c = min(512, triton.next_power_of_2(heads * width))
    block_t = min(32, 2048 // block_c)
    _gather_tokens_kernel[(triton.cdiv(tokens, block_t), triton.cdiv(heads * width, block_c))](
        states,
        indices.resolve_neg(),
        out,
        source_length,
        tokens,
        *states.stride()[:3],
        HEADS=heads,
        WIDTH=source_width,
        OUTPUT_WIDTH=width,
        BLOCK_T=block_t,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out
