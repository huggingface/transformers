# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .jetlong_rotary import jetlong_key_coefficients, jetlong_query, jetlong_query_coefficients


if TYPE_CHECKING:
    from ..jetlong_context import JetLongContext


_LOG2_E = tl.constexpr(math.log2(math.e))


@triton.jit
def _rotate_pairs(
    tile,
    cos_ptr,
    sin_ptr,
    gain_ptr,
    slots,
    live,
    COEFF_START,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    HAS_GAIN: tl.constexpr,
):
    if INTERLEAVED:
        low, high = tl.split(tl.reshape(tile, (ROWS, HALF, 2)))
    else:
        low, high = tl.split(tl.permute(tl.reshape(tile, (ROWS, 2, HALF)), (0, 2, 1)))
    coeff = COEFF_START + slots[:, None].to(tl.int64) * HALF + tl.arange(0, HALF)[None, :]
    cos = tl.load(cos_ptr + coeff, live[:, None], other=1.0)
    sin = tl.load(sin_ptr + coeff, live[:, None], other=0.0)
    low, high = low.to(tl.float32), high.to(tl.float32)
    first, second = low * cos - high * sin, high * cos + low * sin
    if HAS_GAIN:
        gain = tl.load(gain_ptr + COEFF_START // HALF + slots, live, other=1.0)
        first, second = first * gain[:, None], second * gain[:, None]
    pair = tl.join(first.to(tile.dtype), second.to(tile.dtype))
    if INTERLEAVED:
        return tl.reshape(pair, (ROWS, 2 * HALF))
    return tl.reshape(tl.permute(pair, (0, 2, 1)), (ROWS, 2 * HALF))


@triton.jit
def _rotate_tile(
    tile,
    ptr,
    cos_ptr,
    sin_ptr,
    gain_ptr,
    slots,
    live,
    channels,
    channel_stride,
    COEFF_START,
    HALF: tl.constexpr,
    ROTARY_START: tl.constexpr,
    CHANNELS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    HAS_GAIN: tl.constexpr,
):
    if HALF * 2 == CHANNELS and CHANNELS == BLOCK_DIM:
        return _rotate_pairs(
            tile, cos_ptr, sin_ptr, gain_ptr, slots, live, COEFF_START, HALF, ROWS, INTERLEAVED, HAS_GAIN
        )
    if HALF * 4 == CHANNELS and CHANNELS == BLOCK_DIM:
        # Each pair is already in the loaded tile for a half-width rotary prefix or suffix.
        first, second = tl.split(tl.permute(tl.reshape(tile, (ROWS, 2, 2 * HALF)), (0, 2, 1)))
        if ROTARY_START == 0:
            first = _rotate_pairs(
                first, cos_ptr, sin_ptr, gain_ptr, slots, live, COEFF_START, HALF, ROWS, INTERLEAVED, HAS_GAIN
            )
        else:
            second = _rotate_pairs(
                second, cos_ptr, sin_ptr, gain_ptr, slots, live, COEFF_START, HALF, ROWS, INTERLEAVED, HAS_GAIN
            )
        return tl.reshape(tl.permute(tl.join(first, second), (0, 2, 1)), (ROWS, BLOCK_DIM))

    rotary = channels - ROTARY_START
    affected = (rotary >= 0) & (rotary < 2 * HALF)
    if INTERLEAVED:
        partner = (rotary ^ 1) + ROTARY_START
        frequency = rotary // 2
        subtract = rotary % 2 == 0
    else:
        frequency = rotary % HALF
        subtract = rotary < HALF
        partner = tl.where(subtract, channels + HALF, channels - HALF)
    coeff = COEFF_START + slots[:, None].to(tl.int64) * HALF + frequency[None, :]
    active = live[:, None] & affected[None, :]
    cos = tl.load(cos_ptr + coeff, active, other=1.0)
    sin = tl.load(sin_ptr + coeff, active, other=0.0)
    other = tl.load(ptr + partner[None, :].to(tl.int64) * channel_stride, active, other=0).to(tl.float32)
    other = tl.where(subtract[None, :], -other, other)
    corrected = tile.to(tl.float32) * cos + other * sin
    if HAS_GAIN:
        gain = tl.load(gain_ptr + COEFF_START // HALF + slots, live, other=1.0)
        corrected = corrected * gain[:, None]
    return tl.where(affected[None, :], corrected.to(tile.dtype), tile)


@triton.jit
def _cached_qk(
    query,
    keys,
    query_ptr,
    key_ptr,
    cos,
    sin,
    gain,
    slots,
    query_live,
    key_live,
    query_stride,
    key_stride,
    coefficient_start,
    QK_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF: tl.constexpr,
    ROTARY_START: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    CORRECT: tl.constexpr,
):
    channels = tl.arange(0, BLOCK_D)
    if QK_DIM <= BLOCK_D:
        if CORRECT:
            keys = _rotate_tile(
                keys,
                key_ptr,
                cos,
                sin,
                gain,
                slots,
                key_live,
                channels,
                key_stride,
                coefficient_start,
                HALF,
                ROTARY_START,
                QK_DIM,
                BLOCK_N,
                BLOCK_D,
                INTERLEAVED,
                HAS_GAIN,
            )
        return tl.dot(query, tl.trans(keys))

    # A wide score is the sum of its channel tiles. Keep the channel
    # reduction before score scaling, softcap and the joint softmax.
    scores = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for start in range(0, QK_DIM, BLOCK_D):
        channel = start + channels
        q_tile = tl.load(
            query_ptr + channel[None, :].to(tl.int64) * query_stride,
            query_live[:, None] & (channel[None, :] < QK_DIM),
            other=0,
        )
        k_tile = tl.load(
            key_ptr + channel[None, :].to(tl.int64) * key_stride,
            key_live[:, None] & (channel[None, :] < QK_DIM),
            other=0,
        )
        if CORRECT:
            k_tile = _rotate_tile(
                k_tile,
                key_ptr,
                cos,
                sin,
                gain,
                slots,
                key_live,
                channel,
                key_stride,
                coefficient_start,
                HALF,
                ROTARY_START,
                QK_DIM,
                BLOCK_N,
                BLOCK_D,
                INTERLEAVED,
                HAS_GAIN,
            )
        scores = tl.dot(q_tile, tl.trans(k_tile), scores)
    return scores


@triton.jit(
    do_not_specialize=[
        "query_length",
        "key_length",
        "local_window",
        "split_length",
        "scale",
        "softcap",
        "group_filter",
    ]
)
def _cached_partials(
    Q,
    QFar,
    QCos,
    QSin,
    K,
    V,
    QOrdinal,
    KOrdinal,
    QValid,
    KValid,
    QSegment,
    KSegment,
    Group,
    QSegmentStart,
    QSegmentEnd,
    Cos,
    Sin,
    Gain,
    Mask,
    PositionBias,
    StaticCursor,
    Partial,
    Output,
    Sinks,
    query_length,
    key_length,
    local_window,
    split_length,
    scale,
    softcap,
    group_filter,
    sqb,
    sqh,
    sqt,
    sqd,
    sfqb,
    sfqh,
    sfqt,
    sfqd,
    skb,
    skh,
    skt,
    skd,
    svb,
    svh,
    svt,
    svd,
    smb,
    smh,
    smq,
    smk,
    sbb,
    sbh,
    sbq,
    sbk,
    mask_min,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    QK_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    HEAD_GROUP: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    QUERY_TILE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HALF: tl.constexpr,
    ROTARY_START: tl.constexpr,
    WIDTH: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    FILTERED: tl.constexpr,
    USE_FAR: tl.constexpr,
    INLINE_QUERY: tl.constexpr,
    SIMPLE_ORDINALS: tl.constexpr,
    PACKED: tl.constexpr,
    PACKED_SUFFIX: tl.constexpr,
    PAGED_BOUNDS: tl.constexpr,
    HAS_STATIC_CURSOR: tl.constexpr,
    CAUSAL: tl.constexpr,
    SOFTCAP: tl.constexpr,
    MASK_KIND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    DIRECT: tl.constexpr,
    HAS_SINK: tl.constexpr,
    FINALIZE_SINK: tl.constexpr,
    COMPENSATE_PV: tl.constexpr,
):
    query_tiles = tl.cdiv(query_length, QUERY_TILE)
    head_tiles: tl.constexpr = (HEAD_GROUP + HEAD_TILE - 1) // HEAD_TILE
    work = tl.program_id(0)
    query_tile = work % query_tiles
    head_tile = work // query_tiles % head_tiles
    kv_head = (work // (query_tiles * head_tiles) % KV_HEADS).to(tl.int64)
    batch = (work // (query_tiles * head_tiles * KV_HEADS)).to(tl.int64)

    row = tl.arange(0, BLOCK_M)
    query_index = query_tile * QUERY_TILE + row // HEAD_TILE
    group_head = head_tile * HEAD_TILE + row % HEAD_TILE
    head = kv_head * HEAD_GROUP + group_head
    q_meta = batch * query_length + query_index
    live = (row < QUERY_TILE * HEAD_TILE) & (query_index < query_length) & (group_head < HEAD_GROUP)
    if not SIMPLE_ORDINALS:
        live = live & tl.load(QValid + q_meta, live, other=False)
    groups = tl.load(Group + q_meta, live, other=1)
    if FILTERED:
        live = live & (groups == group_filter)
    if tl.sum(live.to(tl.int32), axis=0) > 0:
        if SIMPLE_ORDINALS:
            q_ord = key_length - query_length + query_index
        else:
            q_ord = tl.load(QOrdinal + q_meta, live, other=0).to(tl.int32)
        if PACKED:
            q_segment = tl.load(QSegment + q_meta, live, other=-1)
        q_low = tl.min(tl.where(live, q_ord, 2147483647), axis=0)
        q_high = tl.max(tl.where(live, q_ord, -1), axis=0)
        qk = tl.arange(0, BLOCK_D)
        dv = tl.arange(0, BLOCK_V)
        if V_DIM > BLOCK_V:
            dv += tl.program_id(2) * BLOCK_V
        index64 = query_index[:, None].to(tl.int64)
        base_ptr = Q + batch * sqb + head[:, None] * sqh + index64 * sqt
        if QK_DIM <= BLOCK_D:
            query = tl.load(base_ptr + qk[None, :].to(tl.int64) * sqd, live[:, None] & (qk[None, :] < QK_DIM), other=0)
        else:
            query = tl.full((1,), 0.0, Q.dtype.element_ty)
        if USE_FAR:
            far_ptr = QFar + batch * sfqb + head[:, None] * sfqh + index64 * sfqt
            if INLINE_QUERY:
                far_query = _rotate_tile(
                    query,
                    base_ptr,
                    QCos,
                    QSin,
                    QCos,
                    query_index,
                    live & (groups > 1),
                    qk,
                    sqd,
                    batch * query_length * HALF,
                    HALF,
                    ROTARY_START,
                    QK_DIM,
                    BLOCK_M,
                    BLOCK_D,
                    INTERLEAVED,
                    False,
                )
            elif QK_DIM <= BLOCK_D:
                far_query = tl.load(
                    far_ptr + qk[None, :].to(tl.int64) * sfqd, live[:, None] & (qk[None, :] < QK_DIM), other=0
                )
            else:
                far_query = query
            has_distant = tl.max(tl.where(live, groups, 1), axis=0) > 1

        if DIRECT and HAS_SINK and not FINALIZE_SINK:
            maximum = tl.load(Sinks + head, live, other=-float("inf")).to(tl.float32) * _LOG2_E
            weight = tl.where(maximum == -float("inf"), 0.0, 1.0)
        else:
            maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
            weight = tl.full((BLOCK_M,), 0.0, tl.float32)
        total = tl.full((BLOCK_M, BLOCK_V), 0.0, tl.float32)
        split = tl.program_id(1)
        begin = split.to(tl.int64) * split_length
        finish = tl.minimum(begin + split_length, key_length)
        if HAS_STATIC_CURSOR:
            finish = tl.minimum(finish, tl.load(StaticCursor).to(tl.int32))
        if PACKED:
            segment_start = tl.load(QSegmentStart + q_meta, live, other=2147483647)
            begin = tl.maximum(begin, tl.min(segment_start, axis=0))
            if not PAGED_BOUNDS or (CAUSAL and MASK_KIND == 0):
                segment_end = tl.load(QSegmentEnd + q_meta, live, other=0)
                finish = tl.minimum(finish, tl.max(segment_end, axis=0))
        if (SIMPLE_ORDINALS or PACKED_SUFFIX) and CAUSAL and MASK_KIND == 0:
            last_slot = tl.max(tl.where(live, key_length - query_length + query_index, -1), axis=0)
            finish = tl.minimum(finish, 1 + last_slot)
        for offset in range(begin, finish, BLOCK_N):
            slots = offset + tl.arange(0, BLOCK_N)
            k_meta = batch * key_length + slots
            key_live = slots < finish
            if SIMPLE_ORDINALS:
                k_ord = slots.to(tl.int32)
                k_low = offset.to(tl.int32)
                k_high = (tl.minimum(offset + BLOCK_N, finish) - 1).to(tl.int32)
            else:
                key_live = key_live & tl.load(KValid + k_meta, key_live, other=False)
                k_ord = tl.load(KOrdinal + k_meta, key_live, other=0).to(tl.int32)
                k_low = tl.min(tl.where(key_live, k_ord, 2147483647), axis=0)
                k_high = tl.max(tl.where(key_live, k_ord, -1), axis=0)
            if SIMPLE_ORDINALS or tl.sum(key_live.to(tl.int32), axis=0) > 0:
                distance = q_ord[:, None] - k_ord[None, :]
                kept = live[:, None] & key_live[None, :]
                if PACKED:
                    k_segment = tl.load(KSegment + k_meta, key_live, other=-2)
                    kept = kept & (q_segment[:, None] == k_segment[None, :])
                if CAUSAL and MASK_KIND == 0:
                    kept = kept & (distance >= 0)

                key_ptr = K + batch * skb + kv_head * skh + slots[:, None].to(tl.int64) * skt
                if QK_DIM <= BLOCK_D:
                    keys = tl.load(
                        key_ptr + qk[None, :].to(tl.int64) * skd, key_live[:, None] & (qk[None, :] < QK_DIM), other=0
                    )
                else:
                    keys = tl.full((1,), 0.0, K.dtype.element_ty)
                if USE_FAR:
                    entirely_near = k_low >= q_high - local_window
                    if not CAUSAL or MASK_KIND != 0:
                        entirely_near = entirely_near & (k_high <= q_low + local_window)
                    if not has_distant or entirely_near:
                        scores = _cached_qk(
                            query,
                            keys,
                            base_ptr,
                            key_ptr,
                            Cos,
                            Sin,
                            Gain,
                            slots,
                            live,
                            key_live,
                            sqd,
                            skd,
                            0,
                            QK_DIM,
                            BLOCK_M,
                            BLOCK_N,
                            BLOCK_D,
                            HALF,
                            ROTARY_START,
                            INTERLEAVED,
                            HAS_GAIN,
                            False,
                        )
                    else:
                        far_scores = _cached_qk(
                            far_query,
                            keys,
                            far_ptr,
                            key_ptr,
                            Cos,
                            Sin,
                            Gain,
                            slots,
                            live,
                            key_live,
                            sfqd,
                            skd,
                            batch * key_length * HALF,
                            QK_DIM,
                            BLOCK_M,
                            BLOCK_N,
                            BLOCK_D,
                            HALF,
                            ROTARY_START,
                            INTERLEAVED,
                            HAS_GAIN,
                            True,
                        )
                        entirely_far = k_high < q_low - local_window
                        if not CAUSAL or MASK_KIND != 0:
                            entirely_far = entirely_far | (k_low > q_high + local_window)
                        if PACKED and not FILTERED:
                            entirely_far = entirely_far & (tl.min(tl.where(live, groups, 2), axis=0) > 1)
                        if entirely_far:
                            scores = far_scores
                        else:
                            near_scores = _cached_qk(
                                query,
                                keys,
                                base_ptr,
                                key_ptr,
                                Cos,
                                Sin,
                                Gain,
                                slots,
                                live,
                                key_live,
                                sqd,
                                skd,
                                0,
                                QK_DIM,
                                BLOCK_M,
                                BLOCK_N,
                                BLOCK_D,
                                HALF,
                                ROTARY_START,
                                INTERLEAVED,
                                HAS_GAIN,
                                False,
                            )
                            use_far = (groups[:, None] > 1) & (tl.abs(distance) > local_window)
                            scores = tl.where(use_far, far_scores, near_scores)
                else:
                    scores = _cached_qk(
                        query,
                        keys,
                        base_ptr,
                        key_ptr,
                        Cos,
                        Sin,
                        Gain,
                        slots,
                        live,
                        key_live,
                        sqd,
                        skd,
                        0,
                        QK_DIM,
                        BLOCK_M,
                        BLOCK_N,
                        BLOCK_D,
                        HALF,
                        ROTARY_START,
                        INTERLEAVED,
                        HAS_GAIN,
                        False,
                    )
                scores = scores * scale
                if SOFTCAP:
                    scores = softcap * libdevice.tanh(scores / softcap)
                if MASK_KIND != 0:
                    ptr = Mask + batch * smb + head[:, None] * smh + index64 * smq
                    bias = tl.load(ptr + slots[None, :].to(tl.int64) * smk, kept, other=0)
                    if MASK_KIND == 1:
                        kept = kept & bias
                    else:
                        kept = kept & (bias != mask_min) & (bias != -float("inf"))
                        scores = scores + bias.to(tl.float32)
                if HAS_BIAS:
                    ptr = PositionBias + batch * sbb + head[:, None] * sbh + index64 * sbq
                    bias = tl.load(ptr + slots[None, :].to(tl.int64) * sbk, kept, other=0)
                    scores = scores + bias.to(tl.float32)

                scores = tl.where(kept, scores * _LOG2_E, -float("inf"))
                new_max = tl.maximum(maximum, tl.max(scores, axis=1))
                safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
                rescale = tl.exp2(maximum - safe_max)
                probability = tl.exp2(scores - safe_max[:, None])
                weight = weight * rescale + tl.sum(probability, axis=1)
                value_ptr = V + batch * svb + kv_head * svh + slots[:, None].to(tl.int64) * svt
                values = tl.load(
                    value_ptr + dv[None, :].to(tl.int64) * svd, key_live[:, None] & (dv[None, :] < V_DIM), other=0
                )
                if COMPENSATE_PV:
                    # Recover the probability bits lost when converting the tensor-core operand.
                    high = probability.to(values.dtype)
                    low = (probability - high.to(tl.float32)).to(values.dtype)
                    total = tl.dot(high, values, total * rescale[:, None])
                    total = tl.dot(low, values, total)
                else:
                    total = tl.dot(probability.to(values.dtype), values, total * rescale[:, None])
                maximum = new_max

        output_row = (batch * query_length + query_index) * HEADS + head
        if DIRECT:
            if FINALIZE_SINK:
                sink = tl.load(Sinks + head, live, other=-float("inf")).to(tl.float32) * _LOG2_E
                final_max = tl.maximum(maximum, sink)
                safe_max = tl.where(final_max == -float("inf"), 0.0, final_max)
                sink_weight = tl.exp2(sink - safe_max)
                partial_weight = tl.exp2(maximum - safe_max)
                weight = sink_weight + weight * partial_weight
                total = total * partial_weight[:, None]
            output = total / tl.where(weight == 0.0, 1.0, weight)[:, None]
            tl.store(Output + output_row[:, None] * V_DIM + dv[None, :], output, live[:, None] & (dv[None, :] < V_DIM))
        else:
            out = Partial + (output_row * tl.num_programs(1) + split) * WIDTH
            tl.store(out[:, None] + dv[None, :], total, live[:, None] & (dv[None, :] < V_DIM))
            if V_DIM <= BLOCK_V or tl.program_id(2) == 0:
                tl.store(out + V_DIM, maximum, live)
                tl.store(out + V_DIM + 1, weight, live)


@triton.jit(do_not_specialize=["splits"])
def _merge_cached_partials(
    Partial,
    Output,
    QValid,
    Sinks,
    splits,
    HEADS: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    query_live = tl.load(QValid + row // HEADS)
    if query_live:
        if HAS_SINK:
            maximum = tl.load(Sinks + row % HEADS).to(tl.float32) * _LOG2_E
            weight = tl.where(maximum == -float("inf"), 0.0, 1.0)
        else:
            maximum = tl.full((), -float("inf"), tl.float32)
            weight = tl.full((), 0.0, tl.float32)
        total = tl.full((BLOCK_D,), 0.0, tl.float32)
        for start in range(0, splits, BLOCK_SPLITS):
            slots = start + tl.arange(0, BLOCK_SPLITS)
            live = slots < splits
            part = Partial + (row * splits + slots) * WIDTH
            part_max = tl.load(part + VALUE_DIM, live, other=-float("inf"))
            part_weight = tl.load(part + VALUE_DIM + 1, live, other=0.0)
            part_total = tl.load(
                part[:, None] + channel[None, :], live[:, None] & (channel[None, :] < VALUE_DIM), other=0.0
            )
            new_max = tl.maximum(maximum, tl.max(part_max, axis=0))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            left = tl.exp2(maximum - safe_max)
            right = tl.exp2(part_max - safe_max)
            weight = weight * left + tl.sum(part_weight * right, axis=0)
            total = total * left + tl.sum(part_total * right[:, None], axis=0)
            maximum = new_max
        result = total / tl.where(weight == 0.0, 1.0, weight)
    else:
        result = tl.full((BLOCK_D,), 0.0, tl.float32)
    tl.store(Output + row * VALUE_DIM + channel, result, channel < VALUE_DIM)


def _compact_metadata(context):
    if "_cached_attention_metadata" not in context.__dict__:
        start = end = context.q_segments
        if context.paged_key_start is not None:
            start, end = context.paged_key_start, context.paged_key_end
        elif context.is_packed:
            segments = context.k_segments
            slots = torch.arange(segments.shape[-1], device=segments.device, dtype=torch.int32)
            change = segments[:, 1:] != segments[:, :-1]
            boundary = torch.ones_like(segments[:, :1], dtype=torch.bool)
            starts = torch.cat((boundary, change), dim=-1)
            ends = torch.cat((change, boundary), dim=-1)
            query_length = context.q_segments.shape[-1]
            start = torch.where(starts, slots, 0).cummax(dim=-1).values[:, -query_length:]
            end = (
                torch.where(ends, slots + 1, slots.numel()).flip(-1).cummin(dim=-1).values.flip(-1)[:, -query_length:]
            )
        context.__dict__["_cached_attention_metadata"] = tuple(
            tensor.resolve_neg().contiguous()
            for tensor in (
                context.q_ordinals,
                context.k_ordinals,
                context.q_valid,
                context.k_valid,
                context.q_segments,
                context.k_segments,
                context.group_size,
                start,
                end,
            )
        )
    return context.__dict__["_cached_attention_metadata"]


def _mask_arguments(mask, batch, heads, query_length, key_length, device, *, allow_neg=False):
    if mask is None:
        return 0, (0, 0, 0, 0), 0.0
    expected = (batch, heads, query_length, key_length)
    if (
        mask.ndim != 4
        or mask.device != device
        or mask.layout != torch.strided
        or (not allow_neg and mask.is_neg())
        or any(dim not in (1, size) for dim, size in zip(mask.shape, expected))
    ):
        return None
    strides = tuple(0 if dim == 1 else stride for dim, stride in zip(mask.shape, mask.stride()))
    if mask.dtype == torch.bool:
        return 1, strides, 0.0
    if mask.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return 2, strides, torch.finfo(mask.dtype).min
    return None


def _compatible_inputs(query, key, value, *, allow_neg=False):
    return (
        query.device.type == "cuda"
        and torch.version.hip is None
        and query.dtype in (torch.bfloat16, torch.float16)
        and all(
            tensor.ndim == 4
            and tensor.device == query.device
            and tensor.dtype == query.dtype
            and tensor.layout == torch.strided
            and (allow_neg or not tensor.is_neg())
            and not (torch.is_grad_enabled() and tensor.requires_grad)
            for tensor in (query, key, value)
        )
    )


def jetlong_cached_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    context: "JetLongContext",
    scaling: float,
    softcap: float | None = None,
    sinks: torch.Tensor | None = None,
    is_causal: bool = True,
    position_bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Stream fused Jet-Long attention for cached query blocks and prefill fallback.

    Input tensors are `[batch, heads, sequence, channels]`. The result is
    `[batch, queries, query_heads, value_channels]`, or `None` for the fallback.
    Callers dispatch here for inference without dropout, returned attention
    weights, or post-rotary normalization.
    Position bias adds to visible logits while preserving causal visibility.
    """
    if torch.compiler.is_compiling() or not _compatible_inputs(query, key, value):
        return None

    capability = torch.cuda.get_device_capability(query.device)
    if capability not in ((9, 0), (10, 0)):
        return None
    batch, heads, query_length, qk_dim = query.shape
    key_batch, kv_heads, key_length, key_channels = key.shape
    value_dim = value.shape[-1]
    if (
        not 0 < query_length <= key_length < 2**31
        or key_batch != batch
        or key_channels != qk_dim
        or value.shape != (batch, kv_heads, key_length, value_dim)
        or min(batch, heads, kv_heads) == 0
        or heads % kv_heads
        or value_dim <= 0
        or qk_dim <= 0
        or context.inv_freq.dtype == torch.float64
        or not 0 < context.inv_freq.numel() * 2 <= qk_dim
        or context.rotary_layout not in ("half_split", "interleaved", "suffix_half_split", "suffix_interleaved")
    ):
        return None
    mask = context.mask_override
    mask_args = _mask_arguments(mask, batch, heads, query_length, key_length, query.device)
    if mask_args is None:
        return None
    mask_kind, mask_strides, mask_min = mask_args
    bias_args = _mask_arguments(position_bias, batch, heads, query_length, key_length, query.device)
    if bias_args is None or (position_bias is not None and bias_args[0] != 2):
        return None
    _, bias_strides, _ = bias_args
    if sinks is not None and (
        sinks.device != query.device or sinks.numel() != heads or sinks.layout != torch.strided or sinks.is_neg()
    ):
        return None

    ratio = heads // kv_heads
    half = context.inv_freq.numel()
    rotary_start = qk_dim - 2 * half if context.rotary_layout.startswith("suffix_") else 0
    interleaved = context.rotary_layout.endswith("interleaved")
    block_dim = 256 if qk_dim > 512 else max(16, triton.next_power_of_2(qk_dim))
    block_v = 256 if value_dim > 512 else max(16, triton.next_power_of_2(value_dim))
    value_tiles = triton.cdiv(value_dim, block_v)
    block_m = 16 if max(block_dim, block_v) > 128 else 32
    block_n = 64 if capability[0] == 10 and max(block_dim, block_v) <= 128 else 32
    num_warps, num_stages = 4, 1
    static_cursor = context.static_cursor
    if static_cursor is not None:
        static_cursor = static_cursor.resolve_neg()
    simple_ordinals = context.is_unpadded and not context.is_packed and static_cursor is None
    if (
        capability[0] in (9, 10)
        and simple_ordinals
        and batch == 1
        and ratio == 2
        and qk_dim == value_dim == 128
        and 16 <= query_length <= 32
        and key_length >= 65_536
        and mask is None
        and sinks is None
        and position_bias is None
    ):
        # Overlap key loads for long blocks while keeping the original tile and split geometry.
        num_stages = 2
    if key_length >= 16_384 and query_length <= 8 and mask is None and sinks is None and position_bias is None:
        if max(block_dim, block_v) <= 128:
            if simple_ordinals:
                if capability[0] == 9:
                    # A 64-row tile enables Hopper's warp-group MMA.
                    block_m, block_n = 64, 64
                else:
                    num_stages = 2
            elif ratio <= 2 and not context.is_packed:
                block_m = 16
                if capability[0] == 9:
                    num_warps = 2
        elif simple_ordinals and qk_dim == value_dim == 256 and ratio >= 8:
            # A wider head tile shares a key read across more MQA rows.
            block_m = 64
    head_tile = min(triton.next_power_of_2(ratio), max(1, block_m // min(triton.next_power_of_2(query_length), 8)))
    query_tile = min(triton.next_power_of_2(query_length), block_m // head_tile)
    programs = batch * kv_heads * triton.cdiv(ratio, head_tile) * triton.cdiv(query_length, query_tile)
    device_sm_count = torch.cuda.get_device_properties(query.device).multi_processor_count
    desired_splits = max(1, triton.cdiv(device_sm_count * (6 if capability[0] == 10 else 4), programs * value_tiles))
    split_length = max(256, triton.cdiv(triton.cdiv(key_length, desired_splits), block_n) * block_n)
    splits = triton.cdiv(key_length, split_length)
    direct = splits == 1
    inline_query = query_length <= 8 and block_dim <= 128
    width = triton.cdiv(value_dim + 2, 4) * 4

    with torch.cuda.device(query.device):
        metadata = _compact_metadata(context)
        partial = (
            query
            if direct
            else torch.empty((batch, query_length, heads, splits, width), dtype=torch.float32, device=query.device)
        )
        allocate = torch.zeros if direct and not simple_ordinals else torch.empty
        output = allocate((batch, query_length, heads, value_dim), dtype=query.dtype, device=query.device)
        sink_values = sinks.contiguous() if sinks is not None else query
        if inline_query:
            qcos, qsin, _ = jetlong_query_coefficients(context, min_triton_length=1)
            far_query = query
        else:
            qcos = qsin = query
            far_query = jetlong_query(query, context)
        # Cacheless packed queries follow the physical key order. Gathered paged
        # queries use explicit per-query key bounds and can have separate groups.
        paged_bounds = context.paged_key_start is not None
        packed_suffix = context.is_packed and query_length == key_length and not paged_bounds
        groups = (None,) if packed_suffix else context.varying_group_ids or (None,)
        # Long blocks with a small configured window can contain many groups.
        # Limit retained tables to a small constant times the cache length.
        retain_coefficients = len(groups) <= 4
        for group in groups:
            use_far = group != 1
            if use_far:
                cos, sin, gain = jetlong_key_coefficients(context, group=group, retain=retain_coefficients)
            else:
                cos, sin, gain = query, query, None
            _cached_partials[(programs, splits, value_tiles)](
                query,
                far_query,
                qcos,
                qsin,
                key,
                value,
                *metadata,
                cos,
                sin,
                gain if gain is not None else query,
                mask if mask is not None else query,
                position_bias if position_bias is not None else query,
                static_cursor if static_cursor is not None else query,
                partial,
                output,
                sink_values,
                query_length,
                key_length,
                context.near_window,
                split_length,
                scaling,
                softcap or 0.0,
                group or 0,
                *query.stride(),
                *far_query.stride(),
                *key.stride(),
                *value.stride(),
                *mask_strides,
                *bias_strides,
                mask_min,
                heads,
                kv_heads,
                qk_dim,
                value_dim,
                ratio,
                head_tile,
                query_tile,
                block_m,
                block_n,
                block_dim,
                block_v,
                half,
                rotary_start,
                width,
                interleaved,
                gain is not None,
                group is not None,
                use_far,
                inline_query,
                simple_ordinals,
                context.is_packed,
                packed_suffix,
                paged_bounds,
                static_cursor is not None,
                is_causal,
                bool(softcap),
                mask_kind,
                position_bias is not None,
                direct,
                sinks is not None,
                direct and sinks is not None and query_length != key_length,
                query_length == key_length or sinks is not None,
                num_warps=num_warps,
                num_stages=num_stages,
                enable_fp_fusion=False,
            )
        if not direct:
            _merge_cached_partials[(batch * query_length * heads, triton.cdiv(value_dim, 64))](
                partial,
                output,
                metadata[2],
                sink_values,
                splits,
                heads,
                value_dim,
                width,
                64,
                16,
                sinks is not None,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return output


@torch.library.custom_op("transformers::jetlong_static_decode", mutates_args=(), device_types="cuda")
def _static_decode_op(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_ordinals: torch.Tensor,
    k_ordinals: torch.Tensor,
    q_valid: torch.Tensor,
    k_valid: torch.Tensor,
    groups: torch.Tensor,
    cursor: torch.Tensor,
    inv_freq: torch.Tensor,
    query_cos: torch.Tensor,
    query_sin: torch.Tensor,
    key_cos: torch.Tensor,
    key_sin: torch.Tensor,
    mask: torch.Tensor | None,
    position_bias: torch.Tensor | None,
    sinks: torch.Tensor | None,
    near_window: int,
    rotary_layout: str,
    scaling: float,
    softcap: float,
    is_causal: bool,
) -> torch.Tensor:
    from ..jetlong_context import JetLongContext

    # These phase tables are computed once per model forward. Absolute positions
    # and segment IDs are unused by the nonpacked kernel after phase composition.
    context = JetLongContext(
        active=True,
        near_window=near_window,
        q_positions=q_ordinals,
        k_positions=k_ordinals,
        q_relative_positions=q_ordinals,
        k_relative_positions=k_ordinals,
        q_ordinals=q_ordinals,
        k_ordinals=k_ordinals,
        q_segments=q_ordinals,
        k_segments=k_ordinals,
        q_valid=q_valid,
        k_valid=k_valid,
        group_size=groups,
        group_per_row=groups,
        varying_group_ids=(),
        is_unpadded=False,
        is_packed=False,
        inv_freq=inv_freq,
        rotary_layout=rotary_layout,
        mask_override=mask,
        axis_assignment=None,
        attention_scaling=1.0,
        _rotary_spans=(),
        static_capacity=key.shape[-2],
        static_cursor=cursor,
    )
    context._phase_cache["query"] = query_cos, query_sin, None
    context._phase_cache[None, key.shape[-2]] = key_cos, key_sin, None
    output = jetlong_cached_attention(
        query,
        key,
        value,
        context=context,
        scaling=scaling,
        softcap=softcap,
        sinks=sinks,
        is_causal=is_causal,
        position_bias=position_bias,
    )
    if output is None:
        raise RuntimeError("Jet-Long compiled static decode reached an unsupported CUDA input.")
    return output


@_static_decode_op.register_fake
def _static_decode_fake(query, key, value, *args, **kwargs):
    return query.new_empty((query.shape[0], query.shape[2], query.shape[1], value.shape[-1]))


@torch.compiler.assume_constant_result
def _has_static_decode_device(device):
    return torch.cuda.get_device_capability(device) in ((9, 0), (10, 0))


def jetlong_compiled_static_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    context: "JetLongContext",
    mask: torch.Tensor | None,
    scaling: float,
    softcap: float | None = None,
    sinks: torch.Tensor | None = None,
    is_causal: bool = True,
    position_bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run single-token compiled CUDA decode at fixed cache capacity."""
    cursor = context.static_cursor
    if (
        cursor is None
        or context.is_packed
        or context.group_per_row is None
        or not _compatible_inputs(query, key, value, allow_neg=True)
    ):
        return None
    batch, heads, query_length, qk_dim = query.shape
    key_batch, kv_heads, capacity, key_channels = key.shape
    value_dim = value.shape[-1]
    if (
        query_length != 1
        or capacity != context.static_capacity
        or capacity >= 2**31
        or key_batch != batch
        or key_channels != qk_dim
        or value.shape != (batch, kv_heads, capacity, value_dim)
        or min(batch, heads, kv_heads, capacity) == 0
        or heads % kv_heads
        or not 0 < value_dim <= 128
        or not 0 < qk_dim <= 128
        or context.inv_freq.dtype == torch.float64
        or not 0 < context.inv_freq.numel() * 2 <= qk_dim
        or context.rotary_layout not in ("half_split", "interleaved", "suffix_half_split", "suffix_interleaved")
        or not _has_static_decode_device(query.device)
    ):
        return None
    if _mask_arguments(mask, batch, heads, 1, capacity, query.device, allow_neg=True) is None:
        return None
    bias_args = _mask_arguments(position_bias, batch, heads, 1, capacity, query.device, allow_neg=True)
    if bias_args is None or (position_bias is not None and bias_args[0] != 2):
        return None
    if sinks is not None and (sinks.device != query.device or sinks.numel() != heads or sinks.layout != torch.strided):
        return None
    if torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in (mask, position_bias, sinks, context.inv_freq)
    ):
        return None
    query_cos, query_sin, _ = jetlong_query_coefficients(context)
    key_cos, key_sin, gain = jetlong_key_coefficients(context)
    if gain is not None:
        return None
    return _static_decode_op(
        query.resolve_neg(),
        key.resolve_neg(),
        value.resolve_neg(),
        context.q_ordinals,
        context.k_ordinals,
        context.q_valid,
        context.k_valid,
        context.group_per_row,
        cursor,
        context.inv_freq,
        query_cos,
        query_sin,
        key_cos,
        key_sin,
        mask.resolve_neg() if mask is not None else None,
        position_bias.resolve_neg() if position_bias is not None else None,
        sinks.resolve_neg() if sinks is not None else None,
        context.near_window,
        context.rotary_layout,
        scaling,
        softcap or 0.0,
        is_causal,
    )
