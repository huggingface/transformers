# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Split-K Jet-Long single-token decode for dense CUDA KV caches."""

from functools import cache
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .jetlong_rotary import jetlong_key_coefficients, jetlong_query, jetlong_query_coefficients


if TYPE_CHECKING:
    from ..jetlong_context import JetLongContext


@triton.jit
def _far_key_tile(
    key,
    cosine,
    sine,
    gain,
    offsets,
    positions,
    visible,
    channels,
    stride_channel,
    width: tl.constexpr,
    tile_width: tl.constexpr,
    pairs: tl.constexpr,
    rotary_offset: tl.constexpr,
    interleaved: tl.constexpr,
    use_gain: tl.constexpr,
):
    key_dtype: tl.constexpr = key.dtype.element_ty
    if pairs * 2 == width and width == tile_width and not interleaved:
        # Load each rotary pair once on a full split-half head.
        pair = tl.arange(0, tile_width // 2).to(tl.int64)
        addr = offsets[:, None] + pair[None, :] * stride_channel
        low = tl.load(key + addr, visible[:, None], other=0).to(tl.float32)
        high = tl.load(
            key + offsets[:, None] + (pair[None, :] + pairs) * stride_channel, visible[:, None], other=0
        ).to(tl.float32)
        coeff_offset = positions[:, None] * pairs + pair[None, :]
        cos = tl.load(cosine + coeff_offset, visible[:, None], other=0)
        sin = tl.load(sine + coeff_offset, visible[:, None], other=0)
        lo = low * cos - high * sin
        hi = high * cos + low * sin
        if use_gain:
            factor = tl.load(gain + positions, visible, other=1)
            lo *= factor[:, None]
            hi *= factor[:, None]
        return tl.join(lo.to(key_dtype), hi.to(key_dtype)).permute(0, 2, 1).reshape((positions.shape[0], tile_width))

    rotary_channel = channels - rotary_offset
    has_rotation = (rotary_channel >= 0) & (rotary_channel < 2 * pairs)
    if interleaved:
        first = rotary_channel % 2 == 0
        pair = rotary_channel // 2
        partner = tl.where(first, channels + 1, channels - 1)
    else:
        first = rotary_channel < pairs
        pair = tl.where(first, rotary_channel, rotary_channel - pairs)
        partner = tl.where(first, channels + pairs, channels - pairs)

    own = tl.load(
        key + offsets[:, None] + channels[None, :] * stride_channel,
        visible[:, None] & (channels[None, :] < width),
        other=0,
    ).to(tl.float32)
    rotate = visible[:, None] & has_rotation[None, :]
    paired = tl.load(key + offsets[:, None] + partner[None, :] * stride_channel, rotate, other=0).to(tl.float32)
    coeff_offset = positions[:, None] * pairs + pair[None, :]
    cos = tl.load(cosine + coeff_offset, rotate, other=1)
    sin = tl.load(sine + coeff_offset, rotate, other=0)
    out = own * cos + tl.where(first[None, :], -paired, paired) * sin
    if use_gain:
        factor = tl.load(gain + positions, visible, other=1)
        out = tl.where(has_rotation[None, :], out * factor[:, None], out)
    return out.to(key_dtype)


@triton.jit
def _query_tile(
    query,
    qcos,
    qsin,
    offsets,
    channels,
    live,
    stride,
    far,
    width: tl.constexpr,
    block_k: tl.constexpr,
    pairs: tl.constexpr,
    rotary_offset: tl.constexpr,
    interleaved: tl.constexpr,
):
    if far:
        # All heads in this tile use the same current query coefficients.
        positions = tl.full((offsets.shape[0],), 0, tl.int64)
        tile = _far_key_tile(
            query,
            qcos,
            qsin,
            None,
            offsets,
            positions,
            live,
            channels,
            stride,
            width,
            block_k,
            pairs,
            rotary_offset,
            interleaved,
            False,
        )
    else:
        tile = tl.load(
            query + offsets[:, None] + channels[None, :] * stride,
            live[:, None] & (channels[None, :] < width),
            other=0,
        )
    return tile


@triton.jit(
    do_not_specialize=["length", "coeff_length", "near_window", "splits", "split_size", "scale", "softcap", "mask_min"]
)
def _decode_partials(
    query,
    far_query,
    qcos,
    qsin,
    key,
    value,
    cosine,
    sine,
    gain,
    validity,
    ranges,
    attention_mask,
    sinks,
    partial,
    output,
    length,
    coeff_length,
    near_window,
    splits,
    split_size,
    scale,
    softcap,
    mask_min,
    qb,
    qh,
    qd,
    fqb,
    fqh,
    fqd,
    kb,
    kh,
    kt,
    kd,
    vb,
    vh,
    vt,
    vd,
    mb,
    mt,
    ab,
    ah,
    at,
    heads: tl.constexpr,
    kv_heads: tl.constexpr,
    group_size: tl.constexpr,
    head_tiles: tl.constexpr,
    qk_width: tl.constexpr,
    value_width: tl.constexpr,
    value_tiles: tl.constexpr,
    partial_width: tl.constexpr,
    pairs: tl.constexpr,
    rotary_offset: tl.constexpr,
    interleaved: tl.constexpr,
    use_gain: tl.constexpr,
    full_rows: tl.constexpr,
    use_softcap: tl.constexpr,
    have_mask: tl.constexpr,
    bool_mask: tl.constexpr,
    inline_query: tl.constexpr,
    direct: tl.constexpr,
    have_sinks: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    block_v: tl.constexpr,
    loop_stages: tl.constexpr,
):
    head_block = tl.program_id(0)
    split = tl.program_id(1).to(tl.int64)
    value_block = tl.program_id(2)
    batch = (head_block // (kv_heads * head_tiles)).to(tl.int64)
    kv_head = (head_block // head_tiles % kv_heads).to(tl.int64)
    head_in_group = (head_block % head_tiles) * block_m + tl.arange(0, block_m)
    q_head = kv_head * group_size + head_in_group
    live_head = head_in_group < group_size
    if full_rows:
        start, boundary = 0, tl.maximum(0, length - near_window - 1)
    else:
        start = tl.load(ranges + 2 * batch)
        boundary = tl.load(ranges + 2 * batch + 1)

    if direct:
        far_tiles = tl.cdiv(boundary - start, block_n)
        # An invalid query has start == boundary == length and emits a zero row.
        iterations = far_tiles + tl.cdiv(length - boundary, block_n)
    else:
        far_splits = tl.cdiv(boundary - start, split_size)
        far = split < far_splits
        begin = tl.where(far, start + split * split_size, boundary + (split - far_splits) * split_size)
        end = tl.minimum(begin + split_size, tl.where(far, boundary, length))
        iterations = tl.cdiv(end - begin, block_n)
    value_channels = value_block * block_v + tl.arange(0, block_v).to(tl.int64)
    dims = tl.arange(0, block_k).to(tl.int64)
    max_score = tl.full((block_m,), float("-inf"), tl.float32)
    sum_exp = tl.full((block_m,), 0.0, tl.float32)
    numerator = tl.full((block_m, block_v), 0.0, tl.float32)
    qk_tiles: tl.constexpr = (qk_width + block_k - 1) // block_k
    unroll: tl.constexpr = qk_tiles if qk_tiles <= 4 else 1
    if inline_query:
        query_offsets = batch * qb + q_head * qh
        if direct:
            fixed_base_query = _query_tile(
                query,
                qcos,
                qsin,
                query_offsets,
                dims,
                live_head,
                qd,
                False,
                qk_width,
                block_k,
                pairs,
                rotary_offset,
                interleaved,
            )
        fixed_query = _query_tile(
            query,
            qcos + batch * pairs,
            qsin + batch * pairs,
            query_offsets,
            dims,
            live_head,
            qd,
            True if direct else far,
            qk_width,
            block_k,
            pairs,
            rotary_offset,
            interleaved,
        )

    for tile_index in tl.range(0, iterations, num_stages=loop_stages):
        if direct:
            far = tile_index < far_tiles
            tile = tl.where(far, start + tile_index * block_n, boundary + (tile_index - far_tiles) * block_n)
            end = tl.where(far, boundary, length)
        else:
            tile = begin + tile_index * block_n
        positions = tile.to(tl.int64) + tl.arange(0, block_n)
        visible = positions < end
        if not full_rows:
            visible &= tl.load(validity + batch * mb + positions * mt, visible, other=False)
        k_offset = batch * kb + kv_head * kh + positions * kt
        scores = tl.full((block_m, block_n), 0.0, tl.float32)
        for channel_block in tl.range(0, qk_tiles, loop_unroll_factor=unroll):
            channels = channel_block * block_k + dims
            query_mask = live_head[:, None] & (channels[None, :] < qk_width)
            if far:
                if inline_query:
                    query_tile = fixed_query
                else:
                    query_tile = tl.load(
                        far_query + batch * fqb + q_head[:, None] * fqh + channels[None, :] * fqd,
                        query_mask,
                        other=0,
                    )
                coeff_stride = batch * coeff_length * pairs
                if use_gain:
                    gain_ptr = gain + batch * coeff_length
                else:
                    gain_ptr = gain
                key_tile = _far_key_tile(
                    key,
                    cosine + coeff_stride,
                    sine + coeff_stride,
                    gain_ptr,
                    k_offset,
                    positions,
                    visible,
                    channels,
                    kd,
                    qk_width,
                    block_k,
                    pairs,
                    rotary_offset,
                    interleaved,
                    use_gain,
                )
            else:
                if inline_query:
                    query_tile = fixed_base_query if direct else fixed_query
                else:
                    query_tile = tl.load(
                        query + batch * qb + q_head[:, None] * qh + channels[None, :] * qd,
                        query_mask,
                        other=0,
                    )
                key_tile = tl.load(
                    key + k_offset[:, None] + channels[None, :] * kd,
                    visible[:, None] & (channels[None, :] < qk_width),
                    other=0,
                )
            scores = tl.dot(query_tile, tl.trans(key_tile), scores)
        scores *= scale
        if use_softcap:
            scores = libdevice.tanh(scores / softcap) * softcap
        score_visible = visible[None, :]
        if have_mask:
            mask = tl.load(
                attention_mask + batch * ab + q_head[:, None] * ah + positions[None, :] * at,
                live_head[:, None] & score_visible,
                other=0,
            )
            if bool_mask:
                score_visible = score_visible & mask
            else:
                bias = mask.to(tl.float32)
                score_visible = score_visible & (bias != mask_min) & (bias != float("-inf"))
                scores += bias
        scores = tl.where(score_visible, scores * 1.4426950408889634, float("-inf"))
        next_max = tl.maximum(max_score, tl.max(scores, axis=1))
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        keep = tl.exp2(max_score - safe_max)
        probability = tl.exp2(scores - safe_max[:, None])
        sum_exp = sum_exp * keep + tl.sum(probability, axis=1)

        v_offset = batch * vb + kv_head * vh + positions * vt
        v = tl.load(
            value + v_offset[:, None] + value_channels[None, :] * vd,
            visible[:, None] & (value_channels[None, :] < value_width),
            other=0,
        )
        numerator = tl.dot(probability.to(v.dtype), v, numerator * keep[:, None])
        max_score = next_max

    if direct:
        if have_sinks:
            sink_score = tl.load(sinks + q_head, live_head, other=0).to(tl.float32) * 1.4426950408889634
            next_max = tl.maximum(max_score, sink_score)
            safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
            keep = tl.exp2(max_score - safe_max)
            sum_exp = sum_exp * keep + tl.exp2(sink_score - safe_max)
            numerator *= keep[:, None]
        divisor = tl.where(sum_exp > 0, sum_exp, 1.0)
        row = (batch * heads + q_head) * value_width
        tl.store(
            output + row[:, None] + value_channels[None, :],
            numerator / divisor[:, None],
            live_head[:, None] & (value_channels[None, :] < value_width),
        )
    else:
        state = partial + (((batch * heads + q_head) * splits + split) * value_tiles + value_block) * partial_width
        channels = tl.arange(0, block_v)
        tl.store(state[:, None] + channels[None, :], numerator, live_head[:, None])
        tl.store(state + block_v, max_score, live_head)
        tl.store(state + block_v + 1, sum_exp, live_head)


@triton.jit(do_not_specialize=["splits"])
def _merge_decode(
    partial,
    sinks,
    output,
    splits,
    heads: tl.constexpr,
    value_width: tl.constexpr,
    value_tiles: tl.constexpr,
    partial_width: tl.constexpr,
    have_sinks: tl.constexpr,
    block_s: tl.constexpr,
    block_d: tl.constexpr,
    tile_v: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    value_block = tl.program_id(1)
    channels = tl.program_id(2) * block_d + tl.arange(0, block_d)
    state = partial + (row * splits * value_tiles + value_block) * partial_width
    if have_sinks:
        # The sink is a single tagged zero value shared by every split.
        max_score = tl.load(sinks + row % heads).to(tl.float32) * 1.4426950408889634
        sum_exp = tl.full((), 1.0, tl.float32)
    else:
        max_score = tl.full((), float("-inf"), tl.float32)
        sum_exp = tl.full((), 0.0, tl.float32)
    numerator = tl.full((block_d,), 0.0, tl.float32)
    for first_split in tl.range(0, splits, block_s):
        indices = first_split + tl.arange(0, block_s)
        live = indices < splits
        region = state + indices * value_tiles * partial_width
        tile_max = tl.load(region + tile_v, live, other=float("-inf"))
        tile_sum = tl.load(region + tile_v + 1, live, other=0)
        tile_output = tl.load(region[:, None] + channels[None, :], live[:, None], other=0)
        next_max = tl.maximum(max_score, tl.max(tile_max, axis=0))
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        keep = tl.exp2(max_score - safe_max)
        weight = tl.exp2(tile_max - safe_max)
        sum_exp = sum_exp * keep + tl.sum(weight * tile_sum, axis=0)
        numerator = numerator * keep + tl.sum(weight[:, None] * tile_output, axis=0)
        max_score = next_max
    divisor = tl.where(sum_exp > 0, sum_exp, 1.0)
    value_channels = value_block * tile_v + channels
    tl.store(output + row * value_width + value_channels, numerator / divisor, value_channels < value_width)


def _row_ranges(context: "JetLongContext", length: int) -> torch.Tensor:
    cache_key = ("single_decode_ranges", length)
    if cache_key not in context._phase_cache:
        # The physical cache may contain holes. Valid ordinals are monotonic,
        # so the near/far boundary can still be located without gathering K/V.
        wanted = (context.q_ordinals - context.near_window).clamp_min(0)
        first = context.k_valid.to(torch.int32).argmax(-1, keepdim=True)
        boundary = torch.searchsorted(context.k_ordinals.contiguous(), wanted)
        first = first.masked_fill(~context.q_valid, length)
        boundary = torch.maximum(first, torch.where(context.group_per_row > 1, boundary, first))
        context._phase_cache[cache_key] = torch.cat((first, boundary), dim=-1).to(torch.int32)
    return context._phase_cache[cache_key]


@cache
def _device_properties(device: torch.device) -> tuple[int, int]:
    properties = torch.cuda.get_device_properties(device)
    return properties.major, properties.multi_processor_count


def _decode_launch_config(arch, sms, length, programs, block_k, block_v):
    small_width = max(block_k, block_v) <= 128
    num_warps = 2 if arch == 10 and small_width else 4
    # Small caches with enough independent groups can avoid the partial-output round trip.
    direct = arch == 9 and length <= 256 and programs >= sms // 2 and small_width
    block_n = 64 if (arch == 10 or direct) and small_width else 32
    target_splits = max(1, 8 * sms // programs)
    min_split = 256 if arch == 9 else 512
    # Give low-head-count decoding more CTAs when the default grid would leave most SMs idle.
    if arch == 10 and small_width and length >= 1024 and programs * triton.cdiv(length, min_split) < sms // 4:
        min_split = 128
    split_size = max(min_split, triton.next_power_of_2(triton.cdiv(length, target_splits)))
    return block_n, num_warps, direct, split_size, True, 16


def jetlong_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    jetlong_context: "JetLongContext",
    scaling: float,
    softcap: float | None = None,
    sinks: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Attend from one causal query per batch row to dense base-rotated K/V in BHSD layout.

    The caller handles training, attention weights, and learned post-rotary norms.
    A declined launch returns None so the caller can use its regular Jet-Long path.
    """
    if (
        query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
        or query.shape[-2] != 1
        or query.device.type != "cuda"
        or torch.version.hip is not None
        or torch.compiler.is_compiling()
        or query.dtype not in (torch.float16, torch.bfloat16)
        or any(
            t.device != query.device or t.dtype != query.dtype or t.layout != torch.strided or t.is_neg()
            for t in (key, value)
        )
        or query.layout != torch.strided
        or query.is_neg()
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)))
        or jetlong_context.is_packed
        or not jetlong_context.active
        or jetlong_context.group_per_row is None
    ):
        return None

    batch, heads, _, qk_width = query.shape
    key_batch, kv_heads, length, key_width = key.shape
    value_width = value.shape[-1]
    pairs = jetlong_context.inv_freq.numel()
    coeff_length = length - jetlong_context.near_window - 1
    if (
        key.shape[:3] != value.shape[:3]
        or key_batch != batch
        or key_width != qk_width
        or length >= 2**31
        or not (batch and heads and kv_heads and value_width and 0 < pairs * 2 <= qk_width and coeff_length > 0)
        or heads % kv_heads
        or jetlong_context.k_valid.shape != (batch, length)
        or jetlong_context.q_valid.shape != (batch, 1)
        or (
            sinks is not None
            and (
                sinks.device != query.device
                or sinks.numel() != heads
                or sinks.is_neg()
                or (torch.is_grad_enabled() and sinks.requires_grad)
            )
        )
    ):
        return None

    arch, sms = _device_properties(query.device)
    if arch not in (9, 10):
        return None

    context = jetlong_context.to(query.device)
    mask = context.mask_override if context.mask_override is not None else attention_mask
    if mask is not None and (
        not isinstance(mask, torch.Tensor)
        or mask.ndim != 4
        or mask.shape[-2] != 1
        or mask.shape[-1] not in (1, length)
        or mask.shape[0] not in (1, batch)
        or mask.shape[1] not in (1, heads)
        or mask.dtype not in (torch.bool, torch.float16, torch.bfloat16, torch.float32)
        or mask.layout != torch.strided
        or mask.is_neg()
        or (torch.is_grad_enabled() and mask.requires_grad)
    ):
        return None
    if mask is None:
        mask_strides = (0, 0, 0)
        mask_min = 0.0
    else:
        mask = mask.to(query.device).expand(batch, heads, 1, length)
        mask_strides = (mask.stride(0), mask.stride(1), mask.stride(3))
        mask_min = 0.0 if mask.dtype == torch.bool else torch.finfo(mask.dtype).min
    group_size = heads // kv_heads
    block_m = 16 if group_size <= 16 else 32
    block_k = min(256, max(16, triton.next_power_of_2(qk_width)))
    block_v = min(256, max(16, triton.next_power_of_2(value_width)))
    head_tiles = triton.cdiv(group_size, block_m)
    value_tiles = triton.cdiv(value_width, block_v)
    head_blocks = batch * kv_heads * head_tiles
    # Target several waves of work while bounding how many partial outputs the
    # merge reads. High batch/head counts can tolerate longer individual splits.
    block_n, num_warps, direct, split_size, inline_query, merge_splits = _decode_launch_config(
        arch, sms, length, head_blocks * value_tiles, block_k, block_v
    )
    if direct:
        splits = 1
    elif context.is_unpadded:
        splits = triton.cdiv(coeff_length, split_size) + triton.cdiv(length - coeff_length, split_size)
    else:
        splits = triton.cdiv(length, split_size) + 1
    partial_width = block_v + 4
    merge_channels = 16 if splits > 128 else 32
    merge_channels = min(merge_channels, block_v)
    rotary_layout = context.rotary_layout
    rotary_offset = qk_width - 2 * pairs if rotary_layout.startswith("suffix_") else 0
    inline_query = inline_query and qk_width <= block_k

    with torch.cuda.device(query.device):
        if inline_query:
            qcos, qsin, _ = jetlong_query_coefficients(context)
            grouped_query = None
            grouped_strides = (0, 0, 0)
        else:
            qcos, qsin = None, None
            grouped_query = jetlong_query(query, context)
            grouped_strides = (grouped_query.stride(0), grouped_query.stride(1), grouped_query.stride(3))
        cos, sin, gain = jetlong_key_coefficients(context, end=coeff_length)
        loop_stages = (
            2
            if arch == 10
            and batch >= 2
            and length >= 60_000
            and group_size in (2, 4)
            and qk_width == value_width == 128
            and block_n == 64
            and pairs == 64
            and rotary_layout == "half_split"
            and context.axis_assignment is None
            and context.is_unpadded
            and gain is None
            and mask is None
            and sinks is None
            and not softcap
            else None
        )
        bounds = None if context.is_unpadded else _row_ranges(context, length)
        partial = (
            None
            if direct
            else torch.empty(
                (batch * heads, splits, value_tiles, partial_width), dtype=torch.float32, device=query.device
            )
        )
        output = torch.empty((batch, 1, heads, value_width), dtype=query.dtype, device=query.device)
        sink_values = sinks.contiguous() if sinks is not None else None

        _decode_partials[(head_blocks, splits, value_tiles)](
            query,
            grouped_query,
            qcos,
            qsin,
            key,
            value,
            cos,
            sin,
            gain,
            context.k_valid,
            bounds,
            mask,
            sink_values,
            partial,
            output,
            length,
            coeff_length,
            context.near_window,
            splits,
            split_size,
            scaling,
            softcap or 0.0,
            mask_min,
            query.stride(0),
            query.stride(1),
            query.stride(3),
            *grouped_strides,
            *key.stride(),
            *value.stride(),
            *context.k_valid.stride(),
            *mask_strides,
            heads,
            kv_heads,
            group_size,
            head_tiles,
            qk_width,
            value_width,
            value_tiles,
            partial_width,
            pairs,
            rotary_offset,
            rotary_layout.endswith("interleaved"),
            gain is not None,
            context.is_unpadded,
            bool(softcap),
            mask is not None,
            mask is not None and mask.dtype == torch.bool,
            inline_query,
            direct,
            sinks is not None,
            block_m,
            block_n,
            block_k,
            block_v,
            loop_stages,
            num_warps=4 if loop_stages is not None and (batch >= 3 or length >= 120_000) else num_warps,
            num_stages=1,
            enable_fp_fusion=False,
        )
        if not direct:
            _merge_decode[(batch * heads, value_tiles, block_v // merge_channels)](
                partial,
                sink_values,
                output,
                splits,
                heads,
                value_width,
                value_tiles,
                partial_width,
                sinks is not None,
                merge_splits,
                merge_channels,
                block_v,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return output
