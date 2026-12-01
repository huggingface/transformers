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


@triton.jit(do_not_specialize=("length", "fixed_group", "position_b", "relative_b", "group_b"))
def _compose(
    Positions,
    Relative,
    Groups,
    Frequencies,
    Axes,
    Cos,
    Sin,
    length,
    fixed_group,
    position_b,
    relative_b,
    group_b,
    position_t: tl.constexpr,
    relative_t: tl.constexpr,
    group_t: tl.constexpr,
    frequency_stride: tl.constexpr,
    position_axis: tl.constexpr,
    relative_axis: tl.constexpr,
    axis_stride: tl.constexpr,
    HAS_AXES: tl.constexpr,
    HAS_GROUPS: tl.constexpr,
    ROTARY_PAIRS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    time = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    pair = tl.program_id(1).to(tl.int64) * BLOCK_F + tl.arange(0, BLOCK_F)
    valid_time = time < length
    valid_pair = pair < ROTARY_PAIRS
    if HAS_GROUPS:
        group = tl.load(Groups + batch * group_b + time * group_t, valid_time, other=1)
    else:
        group = tl.full((BLOCK_T,), fixed_group, tl.int64)
    frequency = tl.load(Frequencies + pair * frequency_stride, valid_pair, other=0).to(tl.float32)
    if HAS_AXES:
        axis = tl.load(Axes + pair * axis_stride, valid_pair, other=0).to(tl.int64)
        position = tl.load(
            Positions + batch * position_b + time[:, None] * position_t + axis[None, :] * position_axis,
            valid_time[:, None] & valid_pair[None, :],
            other=0,
        )
        relative = tl.load(
            Relative + batch * relative_b + time[:, None] * relative_t + axis[None, :] * relative_axis,
            valid_time[:, None] & valid_pair[None, :],
            other=0,
        )
    else:
        position = tl.load(Positions + batch * position_b + time * position_t, valid_time, other=0)[:, None]
        relative = tl.load(Relative + batch * relative_b + time * relative_t, valid_time, other=0)[:, None]
    quotient = relative // group[:, None]
    # Triton signed division truncates towards zero. RoPE uses floor for negative native offsets.
    quotient -= ((relative < 0) & (relative % group[:, None] != 0)).to(quotient.dtype)
    base = position.to(tl.float32) * frequency[None, :]
    grouped = quotient.to(tl.float32) * frequency[None, :]
    base_cos, base_sin = libdevice.cos(base), libdevice.sin(base)
    group_cos, group_sin = libdevice.cos(grouped), libdevice.sin(grouped)
    cos = group_cos * base_cos + group_sin * base_sin
    sin = group_sin * base_cos - group_cos * base_sin
    if HAS_GROUPS:
        cos = tl.where(group[:, None] == 1, 1.0, cos)
        sin = tl.where(group[:, None] == 1, 0.0, sin)
    offset = (batch * length + time[:, None]) * ROTARY_PAIRS + pair[None, :]
    tl.store(Cos + offset, cos, valid_time[:, None] & valid_pair[None, :])
    tl.store(Sin + offset, sin, valid_time[:, None] & valid_pair[None, :])


@triton.jit(do_not_specialize=("length", "stride_b", "stride_h"))
def _apply(
    Input,
    Cos,
    Sin,
    Gain,
    Output,
    length,
    stride_b,
    stride_h,
    heads: tl.constexpr,
    stride_t: tl.constexpr,
    stride_d: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_OFFSET: tl.constexpr,
    ROTARY_PAIRS: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch_head = tl.program_id(2)
    batch = (batch_head // heads).to(tl.int64)
    head = (batch_head % heads).to(tl.int64)
    time = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    channel = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    local = channel - ROTARY_OFFSET
    rotate = (local >= 0) & (local < 2 * ROTARY_PAIRS)
    if INTERLEAVED:
        pair = local // 2
        partner = (local ^ 1) + ROTARY_OFFSET
        first = (local % 2) == 0
    else:
        first = local < ROTARY_PAIRS
        pair = tl.where(first, local, local - ROTARY_PAIRS)
        partner = tl.where(first, channel + ROTARY_PAIRS, channel - ROTARY_PAIRS)
    valid_time = time < length
    row = batch * stride_b + head * stride_h + time[:, None] * stride_t
    current = tl.load(
        Input + row + channel[None, :] * stride_d, valid_time[:, None] & (channel < HEAD_DIM)[None, :], other=0
    )
    paired = tl.load(Input + row + partner[None, :] * stride_d, valid_time[:, None] & rotate[None, :], other=0)
    table = (batch * length + time[:, None]) * ROTARY_PAIRS + pair[None, :]
    cos = tl.load(Cos + table, valid_time[:, None] & rotate[None, :], other=1)
    sin = tl.load(Sin + table, valid_time[:, None] & rotate[None, :], other=0)
    rotated = (
        current.to(tl.float32) * cos + tl.where(first[None, :], -paired.to(tl.float32), paired.to(tl.float32)) * sin
    )
    if HAS_GAIN:
        gain = tl.load(Gain + batch * length + time, valid_time, other=1)
        rotated *= gain[:, None]
    result = tl.where(rotate[None, :], rotated, current.to(tl.float32))
    out_offset = ((batch * heads + head) * length + time[:, None]) * HEAD_DIM + channel[None, :]
    tl.store(Output + out_offset, result, valid_time[:, None] & (channel < HEAD_DIM)[None, :])


def compose_rotary_coefficients(positions, relative_positions, group, inv_freq, axis_assignment):
    positions, relative_positions, inv_freq = (
        tensor.resolve_neg() for tensor in (positions, relative_positions, inv_freq)
    )
    if isinstance(group, torch.Tensor):
        group = group.resolve_neg()
    if axis_assignment is not None:
        axis_assignment = axis_assignment.resolve_neg()
    batch, length = positions.shape[-2:]
    pairs = inv_freq.numel()
    cos = torch.empty((batch, length, pairs), dtype=torch.float32, device=positions.device)
    sin = torch.empty_like(cos)
    has_groups = isinstance(group, torch.Tensor)
    has_axes = axis_assignment is not None
    block_f = min(128, triton.next_power_of_2(pairs))
    block_t = min(triton.next_power_of_2(length), 32, 1024 // block_f)
    with torch.cuda.device(positions.device):
        _compose[(triton.cdiv(length, block_t), triton.cdiv(pairs, block_f), batch)](
            positions,
            relative_positions,
            group if has_groups else positions,
            inv_freq,
            axis_assignment if has_axes else positions,
            cos,
            sin,
            length,
            1 if has_groups else group,
            positions.stride(-2),
            relative_positions.stride(-2),
            group.stride(0) if has_groups else 0,
            positions.stride(-1),
            relative_positions.stride(-1),
            group.stride(-1) if has_groups and group.shape[-1] != 1 else 0,
            inv_freq.stride(0),
            positions.stride(0) if has_axes else 0,
            relative_positions.stride(0) if has_axes else 0,
            axis_assignment.stride(0) if has_axes else 0,
            HAS_AXES=has_axes,
            HAS_GROUPS=has_groups,
            ROTARY_PAIRS=pairs,
            BLOCK_T=block_t,
            BLOCK_F=block_f,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return cos, sin


def apply_rotary_coefficients(states, cos, sin, gain, layout):
    states, cos, sin = (tensor.resolve_neg() for tensor in (states, cos, sin))
    if gain is not None:
        gain = gain.resolve_neg()
    batch, heads, length, head_dim = states.shape
    pairs = cos.shape[-1]
    rotary_offset = head_dim - 2 * pairs if layout.startswith("suffix_") else 0
    out = torch.empty(states.shape, device=states.device, dtype=states.dtype)
    block_d = min(128, triton.next_power_of_2(head_dim))
    block_t = min(32, 1024 // block_d)
    with torch.cuda.device(states.device):
        _apply[(triton.cdiv(length, block_t), triton.cdiv(head_dim, block_d), batch * heads)](
            states,
            cos,
            sin,
            cos if gain is None else gain,
            out,
            length,
            *states.stride()[:2],
            heads,
            *states.stride()[2:],
            HEAD_DIM=head_dim,
            ROTARY_OFFSET=rotary_offset,
            ROTARY_PAIRS=pairs,
            INTERLEAVED=layout.endswith("interleaved"),
            HAS_GAIN=gain is not None,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
