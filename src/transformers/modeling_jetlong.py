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

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .integrations.jetlong_rotary import _correct_rotation, _original_key_basis, jetlong_key, jetlong_query
from .utils.import_utils import is_triton_available


if TYPE_CHECKING:
    from .jetlong_context import JetLongContext


def select_jetlong_attention(
    attention: Callable, kwargs: dict, *, eligible: bool = True, rotary_layout: str | None = None
) -> Callable:
    context = kwargs.get("jetlong_context")
    if eligible and context is not None and context.active:
        if rotary_layout is not None and rotary_layout != context.rotary_layout:
            adjusted = replace(context, rotary_layout=rotary_layout)
            if not torch.compiler.is_compiling():
                adjusted.__dict__["_phase_cache"] = context._phase_cache
            kwargs["jetlong_context"] = adjusted
        return jetlong_attention_forward
    kwargs.pop("jetlong_context", None)
    return attention


def _score_tile(tensor, q_slice, k_slice):
    q_slice = slice(None) if tensor.shape[-2] == 1 else q_slice
    k_slice = slice(None) if tensor.shape[-1] == 1 else k_slice
    return tensor[..., q_slice, k_slice]


def _mask_tile(
    scores: torch.Tensor,
    context: "JetLongContext",
    q_slice: slice,
    k_slice: slice,
    distance: torch.Tensor,
    is_causal: bool,
    mask: torch.Tensor | None,
    position_bias: torch.Tensor | None,
) -> torch.Tensor:
    valid = context.q_valid[:, None, q_slice, None] & context.k_valid[:, None, None, k_slice]
    same_segment = context.q_segments[:, None, q_slice, None] == context.k_segments[:, None, None, k_slice]
    visible = valid & same_segment
    if mask is None:
        if is_causal:
            visible = visible & (distance >= 0)
    else:
        tile = _score_tile(mask, q_slice, k_slice)
        if tile.dtype == torch.bool:
            visible = visible & tile
        else:
            visible = visible & (tile != torch.finfo(tile.dtype).min) & ~torch.isneginf(tile)
            scores = scores + tile.to(scores.dtype)
    if position_bias is not None:
        scores = scores + _score_tile(position_bias, q_slice, k_slice).to(scores.dtype)
    return scores.masked_fill(~visible, -torch.inf)


def _dot(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    batch, heads, queries, head_dim = query.shape
    kv_heads = key.shape[1]
    # Keep a native GQA/MQA cache without repeating K for every query head.
    grouped = query.reshape(batch, kv_heads, heads // kv_heads, queries, head_dim)
    return (grouped @ key.unsqueeze(2).transpose(-1, -2)).flatten(1, 2)


def _weighted_value(weights: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    batch, heads, queries, keys = weights.shape
    kv_heads = value.shape[1]
    grouped = weights.reshape(batch, kv_heads, heads // kv_heads, queries, keys)
    return (grouped @ value.unsqueeze(2)).flatten(1, 2)


def _tiled_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    far_query: torch.Tensor,
    far_key: torch.Tensor | None,
    context: "JetLongContext",
    mask: torch.Tensor | None,
    *,
    scaling: float,
    is_causal: bool,
    softcap: float | None,
    sinks: torch.Tensor | None,
    dropout: float,
    output_attentions: bool,
    key_inv_freq: torch.Tensor | None,
    key_gain: torch.Tensor | None,
    pre_norm_key: torch.Tensor | None,
    post_rotary_key_norm: Callable | None,
    position_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    accumulator_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    output_chunks, weight_chunks = [], []
    query_tile = 1 if context.per_query_groups else 128
    key_tile_size = 1024
    for q_block in range((query.shape[-2] + query_tile - 1) // query_tile):
        q_start = q_block * query_tile
        q_slice = slice(q_start, q_start + query_tile)
        near_q = query[..., q_slice, :].to(accumulator_dtype)
        far_q = far_query[..., q_slice, :].to(accumulator_dtype)
        row_shape = (*near_q.shape[:-1], 1)
        if sinks is None:
            row_max = near_q.new_full(row_shape, -torch.inf)
            row_sum = near_q.new_zeros(row_shape)
        else:
            # Attention sinks consume probability mass once and have zero value.
            row_max = sinks.to(accumulator_dtype).reshape(1, -1, 1, 1).expand(row_shape)
            row_sum = torch.ones_like(row_max)
        numerator = near_q.new_zeros((*near_q.shape[:-1], value.shape[-1]))
        weight_tiles = []

        for k_block in range((key.shape[-2] + key_tile_size - 1) // key_tile_size):
            k_start = k_block * key_tile_size
            k_slice = slice(k_start, k_start + key_tile_size)
            key_tile = key[..., k_slice, :]
            distance = context.q_ordinals[:, None, q_slice, None] - context.k_ordinals[:, None, None, k_slice]
            groups = context.group_size[:, None, q_slice, None]
            use_far = (distance.abs() > context.near_window) & (groups > 1)
            scores = _dot(near_q, key_tile.to(accumulator_dtype))
            if far_key is not None:
                far_scores = _dot(far_q, far_key[..., k_slice, :].to(accumulator_dtype))
                scores = torch.where(use_far, far_scores, scores)
            else:
                rotary_key = key_tile if pre_norm_key is None else pre_norm_key[..., k_slice, :]
                tile_groups = (
                    (context.group_size[:, q_slice],) if context.per_query_groups else context.varying_group_ids
                )
                for group in tile_groups:
                    if isinstance(group, int) and group == 1:
                        continue
                    far_k = _correct_rotation(
                        rotary_key,
                        context.k_positions[..., k_slice],
                        context.k_relative_positions[..., k_slice],
                        group,
                        context.inv_freq,
                        context.rotary_layout,
                        key_inv_freq[k_slice] if key_inv_freq is not None else None,
                        key_gain[k_slice] if key_gain is not None else None,
                        context.axis_assignment,
                    )
                    if post_rotary_key_norm is not None:
                        far_k = post_rotary_key_norm(far_k)
                    use_group = use_far if context.per_query_groups else use_far & (groups == group)
                    scores = torch.where(use_group, _dot(far_q, far_k.to(accumulator_dtype)), scores)
            scores = scores * scaling
            if softcap:
                scores = torch.tanh(scores / softcap) * softcap
            scores = _mask_tile(scores, context, q_slice, k_slice, distance, is_causal, mask, position_bias)

            next_max = torch.maximum(row_max, scores.amax(dim=-1, keepdim=True))
            safe_max = next_max.masked_fill(torch.isneginf(next_max), 0)
            old_factor = (row_max - safe_max).exp()
            exp_scores = (scores - safe_max).exp()
            row_sum = row_sum * old_factor + exp_scores.sum(dim=-1, keepdim=True)
            weights = F.dropout(exp_scores, p=dropout) if dropout else exp_scores
            numerator = numerator * old_factor + _weighted_value(weights, value[..., k_slice, :].to(accumulator_dtype))
            row_max = next_max
            if output_attentions:
                weight_tiles.append((weights, safe_max))

        divisor = row_sum.masked_fill(row_sum == 0, 1)
        output_chunks.append((numerator / divisor).to(query.dtype))
        if output_attentions:
            # Normalize each saved tile against the same full row, including the sink if present.
            final_max = row_max.masked_fill(torch.isneginf(row_max), 0)
            weight_chunks.append(torch.cat([w * (m - final_max).exp() / divisor for w, m in weight_tiles], dim=-1))

    output = torch.cat(output_chunks, dim=2).transpose(1, 2).contiguous()
    weights = torch.cat(weight_chunks, dim=2).to(query.dtype) if output_attentions else None
    return output, weights


def _try_fast_attention(query, key, value, context, mask, *, scaling, softcap, sinks, is_causal, position_bias):
    query_length, key_length = query.shape[-2], key.shape[-2]
    triton_available = is_triton_available()
    if query_length == 1 and triton_available and is_causal and position_bias is None:
        from .integrations.jetlong_decode import jetlong_decode

        output = jetlong_decode(
            query,
            key,
            value,
            jetlong_context=context,
            scaling=scaling,
            softcap=softcap,
            sinks=sinks,
            attention_mask=mask,
        )
        if output is not None:
            return output

    use_prefill = (
        query_length > 1
        and is_causal
        and mask is None
        and sinks is None
        and position_bias is None
        and context.paged_key_start is None
    )
    if use_prefill and (query_length == key_length or query_length > 32):
        from .integrations.jetlong_flash_attention import jetlong_prefill

        output = jetlong_prefill(query, key, value, context=context, scaling=scaling, softcap=softcap)
        if output is not None:
            return output
    if triton_available:
        from .integrations.jetlong_cached_attention import jetlong_cached_attention

        if mask is not context.mask_override:
            adjusted = replace(context, mask_override=mask)
            adjusted.__dict__["_phase_cache"] = context._phase_cache
            context = adjusted
        output = jetlong_cached_attention(
            query,
            key,
            value,
            context=context,
            scaling=scaling,
            softcap=softcap,
            sinks=sinks,
            is_causal=is_causal,
            **({"position_bias": position_bias} if position_bias is not None else {}),
        )
        if output is not None:
            return output
    if use_prefill and query_length < key_length and query_length <= 32:
        from .integrations.jetlong_flash_attention import jetlong_prefill

        return jetlong_prefill(query, key, value, context=context, scaling=scaling, softcap=softcap)
    return None


def jetlong_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    jetlong_context: "JetLongContext",
    scaling: float | None = None,
    dropout: float = 0.0,
    softcap: float | None = None,
    soft_cap: float | None = None,
    s_aux: torch.Tensor | None = None,
    output_attentions: bool | None = None,
    is_causal: bool | None = None,
    post_rotary_query_norm: Callable | None = None,
    post_rotary_key_norm: Callable | None = None,
    position_bias: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply bifocal RoPE to base-rotated states, with per-branch normalization where required."""
    if attention_mask is jetlong_context.padding_input:
        attention_mask = None
    context = jetlong_context.to(query.device)
    batch_size = context.q_valid.shape[0]
    if not (query.shape[0] == key.shape[0] == value.shape[0] == batch_size):
        # Learned queries and shared KV can broadcast across the batch of positional metadata.
        query, key, value = (tensor.expand(batch_size, -1, -1, -1) for tensor in (query, key, value))
    scaling = query.shape[-1] ** -0.5 if scaling is None else scaling
    if context.static_capacity is not None:
        # Unwritten static slots are outside the logical sequence, even after crop and reuse.
        length = context.k_positions.shape[-1]
        key, value = key[..., :length, :], value[..., :length, :]
        if isinstance(attention_mask, torch.Tensor):
            attention_mask = attention_mask[..., :length]
        if position_bias is not None and position_bias.ndim:
            position_bias = position_bias[..., :length]
            width = position_bias.shape[-1]
            if context.static_cursor is not None and width not in (1, length):
                torch._assert_async(
                    context.static_cursor == width,
                    "The Jet-Long position bias must span the logical or static key length.",
                )
                position_bias = F.pad(position_bias, (0, length - width))
    if is_causal is None:
        is_causal = getattr(module.config, "is_causal", getattr(module, "is_causal", True))
    if output_attentions is None:
        output_attentions = module.config.output_attentions
    softcap = softcap if softcap is not None else soft_cap
    mask = context.mask_override if context.mask_override is not None else attention_mask
    if context.paged_key_start is not None:
        # The scheduler's cumulative spans already encode this per-request causal mask.
        is_causal, mask = True, None
    if mask is not None:
        if (
            isinstance(mask, torch.Tensor)
            and mask.ndim == 2
            and mask.shape[0] in (1, query.shape[0])
            and mask.shape[-1] == key.shape[-2]
            and not mask.requires_grad
            and not torch.compiler.is_compiling()
            and torch.equal(mask.to(device=query.device, dtype=torch.bool).expand_as(context.k_valid), context.k_valid)
        ):
            mask = None  # The same padding mask is already represented by the context.
        elif (
            isinstance(mask, torch.Tensor)
            and mask.ndim <= 4
            and (mask.dtype == torch.bool or mask.is_floating_point())
        ):
            mask = mask.to(device=query.device).reshape((1,) * (4 - mask.ndim) + mask.shape)
        else:
            raise ValueError(
                "Jet-Long expects a boolean or floating-point mask broadcastable to its attention scores."
            )
    if position_bias is not None:
        position_bias = position_bias.to(device=query.device)
        position_bias = position_bias.reshape((1,) * (4 - position_bias.ndim) + position_bias.shape)
    expected_shape = (query.shape[0], query.shape[1], query.shape[-2], key.shape[-2])
    for additive in (mask, position_bias):
        if additive is not None and torch.broadcast_shapes(additive.shape, expected_shape) != expected_shape:
            raise ValueError("Jet-Long's score mask or bias does not match the query and key dimensions.")

    if (
        query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16)
        and not module.training
        and not dropout
        and not output_attentions
        and post_rotary_query_norm is None
        and post_rotary_key_norm is None
        and (
            not torch.is_grad_enabled()
            or not any(
                tensor is not None and tensor.requires_grad
                for tensor in (query, key, value, mask, position_bias, s_aux, context.inv_freq)
            )
        )
    ):
        output = None
        if torch.compiler.is_compiling():
            if context.static_cursor is not None and query.shape[-2] == 1 and is_triton_available():
                from .integrations.jetlong_cached_attention import jetlong_compiled_static_decode

                output = jetlong_compiled_static_decode(
                    query,
                    key,
                    value,
                    context=context,
                    mask=mask,
                    scaling=scaling,
                    softcap=softcap,
                    sinks=s_aux,
                    is_causal=is_causal,
                    position_bias=position_bias,
                )
        else:
            output = _try_fast_attention(
                query,
                key,
                value,
                context,
                mask,
                scaling=scaling,
                softcap=softcap,
                sinks=s_aux,
                is_causal=is_causal,
                position_bias=position_bias,
            )
        if output is not None:
            return output, None

    far_query = jetlong_query(query, context)
    far_key = None
    key_inv_freq = key_gain = None
    if (
        context.group_per_row is not None
        or context.key_group_size is not None
        or (context.paged_key_start is None and context.is_packed and query.shape[-2] == key.shape[-2])
    ):
        far_key = jetlong_key(key, context)
    else:
        key_inv_freq, key_gain = _original_key_basis(context)

    if post_rotary_query_norm is not None:
        query = post_rotary_query_norm(query)
        far_query = post_rotary_query_norm(far_query)
    pre_norm_key = None
    if post_rotary_key_norm is not None:
        if far_key is None:
            pre_norm_key = key
        else:
            far_key = post_rotary_key_norm(far_key)
        key = post_rotary_key_norm(key)

    if (
        query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16)
        and not module.training
        and not context.is_packed
        and far_key is not None
        and is_causal
        and mask is None
        and position_bias is None
        and s_aux is None
        and not output_attentions
        and not torch.compiler.is_compiling()
    ):
        from .integrations.jetlong_flash_attention import jetlong_flash_attention

        output = jetlong_flash_attention(
            query,
            key,
            value,
            far_query,
            far_key,
            local_window=context.near_window,
            scaling=scaling,
            dropout=dropout,
            training=module.training,
            softcap=softcap,
            validity=None if context.is_unpadded else (context.q_valid, context.k_valid),
            valid_indices=context.valid_indices,
        )
        if output is not None:
            return output.transpose(1, 2).contiguous(), None

    return _tiled_attention(
        query,
        key,
        value,
        far_query,
        far_key,
        context,
        mask,
        scaling=scaling,
        is_causal=is_causal,
        softcap=softcap,
        sinks=s_aux,
        dropout=dropout,
        output_attentions=output_attentions,
        key_inv_freq=key_inv_freq,
        key_gain=key_gain,
        pre_norm_key=pre_norm_key,
        post_rotary_key_norm=post_rotary_key_norm,
        position_bias=position_bias,
    )
