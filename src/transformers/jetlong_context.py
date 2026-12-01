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
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from typing import TypeGuard

import torch

from .cache_utils import Cache, DynamicCache, JetLongRotarySpan, QuantizedCache, StaticCache, StaticLayer
from .generation.continuous_batching.cache import PagedAttentionCache


@dataclass(frozen=True)
class JetLongContext:
    """Per-forward metadata shared by the full-attention layers of a decoder.

    Positions hold native RoPE ids. Relative positions have the first valid position in each sequence subtracted
    before grouping. Ordinals count valid tokens for selecting the local window, independent of the RoPE ids and
    storage indices. Segment ids keep packed sequences isolated.
    """

    active: bool
    near_window: int
    q_positions: torch.Tensor
    k_positions: torch.Tensor
    q_relative_positions: torch.Tensor
    k_relative_positions: torch.Tensor
    q_ordinals: torch.Tensor
    k_ordinals: torch.Tensor
    q_segments: torch.Tensor
    k_segments: torch.Tensor
    q_valid: torch.Tensor
    k_valid: torch.Tensor
    group_size: torch.Tensor
    group_per_row: torch.Tensor | None
    varying_group_ids: tuple[int, ...]
    is_unpadded: bool
    is_packed: bool
    inv_freq: torch.Tensor
    rotary_layout: str
    mask_override: torch.Tensor | None
    axis_assignment: torch.Tensor | None
    attention_scaling: float
    _rotary_spans: tuple[JetLongRotarySpan, ...]
    static_capacity: int | None = None
    static_cursor: torch.Tensor | None = None
    per_query_groups: bool = False
    key_group_size: torch.Tensor | None = None
    paged_key_start: torch.Tensor | None = None
    paged_key_end: torch.Tensor | None = None
    paged_key_inv_freq: torch.Tensor | None = None
    paged_key_gain: torch.Tensor | None = None
    padding_input: torch.Tensor | None = None
    # Keep per-forward memoization local to this metadata and let Dynamo trace dictionary updates.
    _phase_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _device_copies: dict[torch.device, "JetLongContext"] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def key_rotary_spans(self) -> tuple[JetLongRotarySpan, ...]:
        """Rotary history is needed to correct keys only when the native basis changed."""
        return self._rotary_spans if len(self._rotary_spans) > 1 else ()

    @cached_property
    def valid_indices(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...] | None:
        """Physical indices of valid query and key tokens for each row of a padded batch."""
        if not self.active or self.is_unpadded or self.is_packed or self.mask_override is not None:
            return None
        return tuple(
            (query.nonzero(as_tuple=True)[0], key.nonzero(as_tuple=True)[0])
            for query, key in zip(self.q_valid, self.k_valid)
        )

    def query_suffix(self, length: int) -> "JetLongContext":
        """Keep the last query rows and their full key context for shared-KV layers."""
        selection = slice(-length, None)
        groups = self.group_size[..., selection]
        key_groups = self.key_group_size
        if key_groups is None and self.is_packed and self.q_positions.shape[-1] == self.k_positions.shape[-1]:
            key_groups = self.group_size
        mask = self.mask_override
        if mask is not None and mask.shape[-2] != 1:
            mask = mask[..., selection, :]
        return replace(
            self,
            q_positions=self.q_positions[..., selection],
            q_relative_positions=self.q_relative_positions[..., selection],
            q_ordinals=self.q_ordinals[..., selection],
            q_segments=self.q_segments[..., selection],
            q_valid=self.q_valid[..., selection],
            group_size=groups,
            group_per_row=groups if length == 1 else self.group_per_row,
            varying_group_ids=() if length == 1 else self.varying_group_ids,
            per_query_groups=self.per_query_groups and length != 1,
            key_group_size=key_groups,
            mask_override=mask,
        )

    def to(self, device: torch.device) -> "JetLongContext":
        """Place the shared metadata on the attention layer's device."""
        if (
            self.q_positions.device == device
            and self.inv_freq.device == device
            and (self.mask_override is None or self.mask_override.device == device)
            and (self.axis_assignment is None or self.axis_assignment.device == device)
        ):
            return self
        if device in self._device_copies:
            return self._device_copies[device]
        moved = replace(
            self,
            _rotary_spans=tuple(replace(span, inv_freq=span.inv_freq.to(device)) for span in self._rotary_spans),
            **{
                field.name: tensor.to(device)
                for field in fields(self)
                if isinstance(tensor := getattr(self, field.name), torch.Tensor)
            },
        )
        if (valid_indices := self.__dict__.get("valid_indices")) is not None:
            moved.__dict__["valid_indices"] = tuple((query.to(device), key.to(device)) for query, key in valid_indices)
        self._device_copies[device] = moved
        return moved


def jetlong_mrope_axis_assignment(rotary_emb: torch.nn.Module, *, rotary_layout: str = "half_split") -> torch.Tensor:
    """Read the native axis used by each rotary pair through the model's frequency recomposition."""
    frequency_count = rotary_emb.inv_freq.numel()
    markers = torch.arange(3, device="cpu").reshape(3, 1, 1, 1).expand(3, 1, 1, frequency_count).clone()
    pattern = rotary_emb.recomposition_frequencies(markers).reshape(-1)
    if pattern.numel() != 2 * frequency_count:
        raise ValueError("Jet-Long requires a multimodal RoPE layout with one axis per rotary pair.")
    if rotary_layout.removeprefix("suffix_") == "interleaved":
        left, right = pattern[::2], pattern[1::2]
    else:
        left, right = pattern.chunk(2)
    if not torch.equal(left, right):
        raise ValueError("Jet-Long requires the two channels in each rotary pair to use the same axis.")
    return left.contiguous()


def _rotary_history(
    cache: Cache | None,
    inv_freq: torch.Tensor,
    attention_scaling: float,
    rope_type: str,
    past_length: int,
    key_length: int,
) -> tuple[torch.Tensor, tuple[JetLongRotarySpan, ...]]:
    history = cache._jetlong_rotary_spans if cache is not None else ()
    changing_basis = rope_type == "longrope" or "dynamic" in rope_type
    if past_length and bool(history) != changing_basis:
        raise ValueError("Jet-Long cannot change the native RoPE type of a populated cache. Start with a fresh cache.")
    if not changing_basis:
        return inv_freq, ()

    if history:
        last = history[-1]
        if last.end != past_length or last.inv_freq.shape != inv_freq.shape:
            raise ValueError("The native RoPE history does not match the Jet-Long cache. Start with a fresh cache.")
        if last.inv_freq.device != inv_freq.device:
            history = tuple(replace(span, inv_freq=span.inv_freq.to(inv_freq.device)) for span in history)
            last = history[-1]
        if attention_scaling == last.attention_scaling and torch.equal(inv_freq, last.inv_freq):
            return last.inv_freq, (*history[:-1], replace(last, end=key_length))

    # LongRoPE updates its buffer in place. Keep the exact basis used to rotate the keys in this forward.
    inv_freq = inv_freq.detach().clone()
    return inv_freq, (*history, JetLongRotarySpan(key_length, inv_freq, attention_scaling))


@contextmanager
def jetlong_prefill_scope(cache: Cache | None, prefix_length: int, attention_mask: torch.Tensor | None):
    """Keep one Jet-Long group per original prompt during chunked or assisted prefill."""
    if cache is None:
        yield
        return
    lengths = None
    if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
        lengths = attention_mask[:, :prefix_length].to(torch.bool).sum(dim=-1, keepdim=True)
    previous = getattr(cache, "_jetlong_prefill_span", None)
    cache._jetlong_prefill_span = (prefix_length, lengths)
    try:
        yield
    finally:
        cache._jetlong_prefill_span = previous


def _pad_static_mask(mask, capacity, cursor):
    if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 4):
        return mask
    width = mask.shape[-1]
    if width == capacity or (mask.ndim == 4 and width == 1):
        return mask
    if width > capacity:
        raise ValueError("The Jet-Long attention mask exceeds the capacity of its static cache.")
    torch._assert_async(cursor == width, "The Jet-Long attention mask must span the logical or static key length.")
    return torch.nn.functional.pad(mask, (0, capacity - width))


def is_jetlong_static_cache(cache: Cache | None) -> TypeGuard[Cache]:
    if isinstance(cache, StaticCache):
        return True
    if isinstance(cache, (DynamicCache, QuantizedCache)):
        return False
    layers = getattr(cache, "layers", ()) if isinstance(cache, Cache) else ()
    return len(layers) > 0 and all(isinstance(layer, StaticLayer) and not layer.is_sliding for layer in layers)


def _prepare_compiled_static_context(
    policy,
    q_positions,
    cache,
    static_capacity,
    write_slots,
    cursor,
    mask_override,
    raw_valid,
    attention_mask,
    inv_freq,
    rotary_layout,
    axis_assignment,
    attention_scaling,
    padding_input,
):
    device = q_positions.device
    batch, query_length = q_positions.shape[-2:]
    slots = torch.arange(static_capacity, device=device)
    prefix = slots < cursor - query_length
    previous = cache._jetlong_metadata
    if previous is None:
        torch._assert_async(cursor == query_length, "Jet-Long cannot continue a cache without its original positions.")
        old_positions = q_positions.new_zeros((*q_positions.shape[:-1], static_capacity))
        old_valid = torch.zeros((batch, static_capacity), dtype=torch.bool, device=device)
    else:
        old_positions, old_valid = (tensor.to(device=device) for tensor in previous)
        if old_positions.shape != (*q_positions.shape[:-1], static_capacity):
            raise ValueError("The Jet-Long position metadata does not match its static cache.")
    if raw_valid is not None:
        torch._assert_async(
            ((raw_valid == old_valid) | ~prefix).all(),
            "The Jet-Long padding mask must retain the validity of previously cached tokens.",
        )
        q_valid = raw_valid.index_select(-1, write_slots)
    else:
        if attention_mask is None and not cache._jetlong_unpadded:
            torch._assert_async(
                (old_valid | ~prefix).all(), "Pass the full attention mask when continuing a padded Jet-Long cache."
            )
        q_valid = torch.ones((batch, query_length), dtype=torch.bool, device=device)
    k_positions = old_positions.index_copy(-1, write_slots, q_positions)
    k_valid = (old_valid & prefix).index_copy(-1, write_slots, q_valid)
    k_ordinals = (k_valid.cumsum(-1) - 1).clamp_min(0)
    q_ordinals = k_ordinals.index_select(-1, write_slots)
    first_valid = k_valid.to(dtype=torch.int32).argmax(-1, keepdim=True)
    k_relative = k_positions - k_positions.gather(-1, first_valid.expand_as(k_positions[..., :1]))

    native_length = policy["native_context_length"]
    max_length = static_capacity
    groups = q_ordinals // native_length + 1
    prefill_span = getattr(cache, "_jetlong_prefill_span", None)
    if prefill_span is not None:
        prefix_length, valid_lengths = prefill_span
        max_length = max(max_length, prefix_length)
        prompt_group = (prefix_length - 1) // native_length + 1
        if valid_lengths is not None:
            prompt_group = (valid_lengths.to(device).clamp_min(1) - 1) // native_length + 1
        groups = torch.where(write_slots < prefix_length, prompt_group, groups)
    elif query_length > 1:
        prompt_group = k_ordinals[:, -1:] // native_length + 1
        groups = torch.where(cursor == query_length, prompt_group, groups)
    groups = groups.masked_fill(~q_valid, 1)
    last_group = (max_length - 1) // native_length + 1
    return JetLongContext(
        active=last_group > 1,
        near_window=policy["local_window"],
        q_positions=q_positions,
        k_positions=k_positions,
        q_relative_positions=k_relative.index_select(-1, write_slots),
        k_relative_positions=k_relative,
        q_ordinals=q_ordinals,
        k_ordinals=k_ordinals,
        q_segments=torch.zeros_like(q_ordinals),
        k_segments=torch.zeros_like(k_ordinals),
        q_valid=q_valid,
        k_valid=k_valid,
        group_size=groups,
        group_per_row=groups if query_length == 1 else None,
        varying_group_ids=() if query_length == 1 else tuple(range(2, last_group + 1)),
        is_unpadded=attention_mask is None,
        is_packed=False,
        inv_freq=inv_freq,
        rotary_layout=rotary_layout,
        mask_override=mask_override,
        axis_assignment=axis_assignment,
        attention_scaling=attention_scaling,
        _rotary_spans=(),
        static_capacity=static_capacity,
        static_cursor=cursor,
        padding_input=padding_input,
    )


def _prepare_paged_jetlong_context(
    policy: dict,
    positions: torch.Tensor,
    cache: PagedAttentionCache,
    inv_freq: torch.Tensor,
    rotary_layout: str,
    rope_type: str,
    attention_scaling: float,
) -> JetLongContext | None:
    batch = cache._jetlong_batch
    axial = positions.ndim == 3
    if (
        batch is None
        or positions.ndim not in (2, 3)
        or positions.shape[-2] != 1
        or (axial and positions.shape[0] != 3)
    ):
        raise ValueError("Jet-Long paged attention requires the continuous batching sequence metadata.")
    changing_rope = rope_type == "longrope" or "dynamic" in rope_type
    if not batch.active and not changing_rope and not axial:
        return None

    cu_queries, cu_keys = batch.cu_queries, batch.cu_keys
    prompt_lengths, key_length, varying_groups = batch.prompt_lengths, batch.key_length, batch.varying_groups
    device = positions.device
    q_slots = torch.arange(positions.shape[-1], device=device, dtype=cu_queries.dtype)
    q_segments = torch.searchsorted(cu_queries[1:], q_slots, right=True).clamp_max(cu_queries.numel() - 2)
    q_valid = q_slots < cu_queries[-1]
    if axial:
        # Text-only M-RoPE puts the same ordinal on all three axes. Paged keys recover their native
        # positions from these ordinals, so validate the equivalence before writing to the cache.
        canonical = cu_keys[q_segments + 1] - cu_keys[q_segments] - (cu_queries[q_segments + 1] - q_slots)
        axes = positions[:1] if positions.stride(0) == 0 else positions
        torch._assert_async(
            ((axes == canonical) | ~q_valid).all(),
            "Jet-Long paged attention requires canonical text positions on all three rotary axes.",
        )
        positions = positions[0]
        if not batch.active and not changing_rope:
            return None
    k_slots = torch.arange(key_length, device=device, dtype=cu_keys.dtype)
    k_segments = torch.searchsorted(cu_keys[1:], k_slots, right=True).clamp_max(cu_keys.numel() - 2)
    k_valid = k_slots < cu_keys[-1]
    key_inv_freq = key_gain = None
    if changing_rope:
        key_inv_freq, key_gain = cache.record_jetlong_rotary_basis(inv_freq, attention_scaling, k_valid)
        if not batch.active:
            return None
    q_positions = positions.to(dtype=torch.long)
    q_ordinals = q_positions.masked_fill(~q_valid, 0)
    k_ordinals = (k_slots - cu_keys[k_segments]).masked_fill(~k_valid, 0).unsqueeze(0)
    q_prompts = prompt_lengths[q_segments]
    q_groups = (torch.maximum(q_ordinals + 1, q_prompts) - 1) // policy["native_context_length"] + 1
    q_groups = q_groups.masked_fill(~q_valid, 1)
    key_groups = None
    if not varying_groups:
        # The grouped basis is constant for all queries of each request in this batch.
        first_query = cu_queries[k_segments].clamp_max(q_slots.numel() - 1).long()
        key_groups = q_groups[:, first_query].masked_fill(~k_valid, 1)
    key_start = cu_keys[q_segments].unsqueeze(0)
    key_end = torch.minimum(cu_keys[q_segments + 1], key_start + q_ordinals + 1)

    return JetLongContext(
        active=True,
        near_window=policy["local_window"],
        q_positions=q_positions,
        k_positions=k_ordinals,
        q_relative_positions=q_ordinals,
        k_relative_positions=k_ordinals,
        q_ordinals=q_ordinals,
        k_ordinals=k_ordinals,
        q_segments=q_segments.unsqueeze(0),
        k_segments=k_segments.unsqueeze(0),
        q_valid=q_valid.unsqueeze(0),
        k_valid=k_valid.unsqueeze(0),
        group_size=q_groups,
        group_per_row=None,
        varying_group_ids=varying_groups,
        is_unpadded=False,
        is_packed=True,
        inv_freq=inv_freq,
        rotary_layout=rotary_layout,
        mask_override=None,
        axis_assignment=None,
        attention_scaling=attention_scaling,
        _rotary_spans=(),
        key_group_size=key_groups,
        paged_key_start=key_start,
        paged_key_end=key_end,
        paged_key_inv_freq=key_inv_freq,
        paged_key_gain=key_gain,
    )


def prepare_jetlong_context(
    policy: dict | None,
    position_ids: torch.Tensor,
    *,
    batch_size: int,
    attention_mask: torch.Tensor | None,
    cache: Cache | None,
    inv_freq: torch.Tensor,
    rotary_layout: str = "half_split",
    infer_packing: bool = True,
    packing_position_ids: torch.Tensor | None = None,
    flash_attention_kwargs: dict | None = None,
    padding_mask: torch.Tensor | None = None,
    rope_type: str = "default",
    attention_scaling: float = 1.0,
    axis_assignment: torch.Tensor | None = None,
) -> JetLongContext | None:
    """Build position and validity metadata without materializing a query-by-key mask.

    When the caller has already included padding in a 4D visibility mask, `padding_mask` supplies the original
    2D validity information needed for token ordinals. The original 4D mask is preserved for attention.
    Explicit FlashAttention sequence boundaries describe a packed self-attention prefill independently of RoPE positions.
    """
    if policy is None:
        return None

    if axis_assignment is None and position_ids.ndim != 2:
        raise ValueError("Jet-Long requires 2D position ids unless a native rotary axis assignment is provided.")
    if axis_assignment is not None and (
        position_ids.ndim != 3 or position_ids.shape[0] != 3 or axis_assignment.shape != inv_freq.shape
    ):
        raise ValueError("Jet-Long multimodal RoPE requires three position axes and one axis id per rotary pair.")
    if position_ids.shape[-2] not in (1, batch_size) or position_ids.shape[-1] == 0:
        raise ValueError("The Jet-Long position ids must match the input batch and query length.")
    if isinstance(cache, PagedAttentionCache):
        return _prepare_paged_jetlong_context(
            policy, position_ids, cache, inv_freq, rotary_layout, rope_type, attention_scaling
        )
    if cache is not None and not isinstance(cache, (DynamicCache, StaticCache, QuantizedCache)):
        if not isinstance(cache, Cache) or not hasattr(cache, "_jetlong_metadata"):
            raise ValueError("Jet-Long requires a self-attention cache with logical positions.")

    device = position_ids.device
    compiling = torch.compiler.is_compiling()
    if axis_assignment is not None:
        axis_assignment = axis_assignment.to(device=device, dtype=torch.long)
    q_positions = position_ids.to(dtype=torch.long).expand(*position_ids.shape[:-2], batch_size, -1)
    query_length = q_positions.shape[-1]
    past_length = cache.get_seq_length() if cache is not None else 0
    packed_offsets = None
    if (
        flash_attention_kwargs is not None
        and flash_attention_kwargs.get("cu_seq_lens_q") is not None
        and attention_mask is None
        and padding_mask is None
    ):
        query_offsets = flash_attention_kwargs.get("cu_seq_lens_q")
        key_offsets = flash_attention_kwargs.get("cu_seq_lens_k")
        if all(
            value is not None
            for value in (
                query_offsets,
                key_offsets,
                flash_attention_kwargs.get("max_length_q"),
                flash_attention_kwargs.get("max_length_k"),
            )
        ):
            if batch_size != 1 and cache is None:
                return None
            if query_offsets.ndim != 1 or query_offsets.numel() < 2 or query_offsets.shape != key_offsets.shape:
                raise ValueError("Jet-Long expects matching one-dimensional packed query and key boundaries.")
            query_boundaries = query_offsets.to(device=device, dtype=torch.long)
            key_boundaries = key_offsets.to(device=device, dtype=torch.long)
            if batch_size != 1 or (compiling and is_jetlong_static_cache(cache)) or past_length:
                # An ordinary cache appends one contiguous suffix to each batch row.
                if query_boundaries.numel() != batch_size + 1:
                    raise ValueError("Jet-Long requires one FlashAttention sequence per populated cache row.")
                row_offsets = torch.arange(batch_size + 1, device=device)
                torch._assert_async(
                    (query_boundaries == row_offsets * query_length).all()
                    & (key_boundaries == row_offsets * (past_length + query_length)).all(),
                    "Jet-Long FlashAttention boundaries must match the logical cache rows.",
                )
            else:
                packed_offsets = query_boundaries
                torch._assert_async(
                    (packed_offsets[0] == 0)
                    & (packed_offsets[-1] == query_length)
                    & (packed_offsets.diff() >= 0).all()
                    & (packed_offsets == key_boundaries).all(),
                    "Jet-Long packed query and key boundaries must agree and span the prefill tokens.",
                )
    padding_input = attention_mask if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 else None
    static_capacity = None
    static_cursor = write_slots = None
    if cache is not None and is_jetlong_static_cache(cache):
        static_capacity = cache.get_max_length()
        changing_basis = rope_type == "longrope" or "dynamic" in rope_type
        if compiling and not changing_basis:
            if cache._jetlong_rotary_spans:
                raise ValueError("Jet-Long cannot change the native RoPE type of a populated cache.")
            if cache._jetlong_static_length is not None:
                torch._assert_async(
                    past_length == cache._jetlong_static_length,
                    "The static cache cursor disagrees with the Jet-Long metadata.",
                )
            past_length = torch.as_tensor(past_length, device=device)
            static_cursor = past_length + query_length
            write_slots = torch.arange(query_length, device=device) + past_length
            torch._assert_async(
                static_cursor <= static_capacity, "The Jet-Long input exceeds its static cache capacity."
            )
            attention_mask = _pad_static_mask(attention_mask, static_capacity, static_cursor)
            padding_mask = _pad_static_mask(padding_mask, static_capacity, static_cursor)
        else:
            if cache._jetlong_static_length is not None:
                torch._assert_async(
                    past_length == cache._jetlong_static_length,
                    "The static cache cursor disagrees with the Jet-Long metadata.",
                )
            past_length = int(past_length)
    key_length = past_length + query_length if static_cursor is None else static_capacity
    mask_lengths = (key_length,) if static_capacity is None else (key_length, static_capacity)
    if static_capacity is not None and key_length > static_capacity:
        raise ValueError("The Jet-Long input exceeds the capacity of its static cache.")
    mask_override = None
    raw_valid = None
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim not in (2, 4):
            raise ValueError("Jet-Long requires a 2D padding mask or a 4D boolean or additive attention mask.")
        if attention_mask.shape[0] not in (1, batch_size):
            raise ValueError("The Jet-Long attention mask batch dimension must match the input batch size.")
        if attention_mask.ndim == 2 and attention_mask.shape[-1] in mask_lengths:
            raw_valid = attention_mask[..., :key_length].to(device=device, dtype=torch.bool).expand(batch_size, -1)
        elif (
            attention_mask.ndim == 4
            and attention_mask.shape[-2] in (1, query_length)
            and (attention_mask.shape[-1] == 1 or attention_mask.shape[-1] in mask_lengths)
            and (attention_mask.dtype == torch.bool or attention_mask.is_floating_point())
        ):
            mask_override = (
                attention_mask[..., :key_length] if attention_mask.shape[-1] > key_length else attention_mask
            )
        else:
            raise ValueError(
                "Jet-Long requires a 2D padding mask or a 4D boolean or additive attention mask over all keys."
            )
    if padding_mask is not None:
        if mask_override is None:
            raise ValueError(
                "Pass the Jet-Long padding mask as attention_mask when there is no 4D visibility override."
            )
        if (
            not isinstance(padding_mask, torch.Tensor)
            or padding_mask.ndim != 2
            or padding_mask.shape[0] not in (1, batch_size)
            or padding_mask.shape[-1] not in mask_lengths
        ):
            raise ValueError("The Jet-Long padding mask must be a 2D tensor spanning the batch and all keys.")
        raw_valid = padding_mask[..., :key_length].to(device=device, dtype=torch.bool).expand(batch_size, -1)

    if static_cursor is not None:
        return _prepare_compiled_static_context(
            policy,
            q_positions,
            cache,
            static_capacity,
            write_slots,
            static_cursor,
            mask_override,
            raw_valid,
            attention_mask,
            inv_freq,
            rotary_layout,
            axis_assignment,
            attention_scaling,
            padding_input,
        )

    if cache is not None and past_length:
        previous = cache._jetlong_metadata
        if (
            previous is None
            or previous[0].shape[:-1] != q_positions.shape[:-1]
            or previous[0].shape[-1] not in (past_length, static_capacity)
        ):
            raise ValueError(
                "Jet-Long cannot continue this cache without its original positions. Start with a fresh cache."
            )
        past_positions, past_valid = (tensor[..., :past_length].to(device=device) for tensor in previous)
        if raw_valid is not None:
            same_validity = (raw_valid[:, :past_length] == past_valid).all()
            message = "The Jet-Long padding mask must retain the validity of previously cached tokens."
            if compiling:
                torch._assert_async(same_validity, message)
            elif not same_validity:
                raise ValueError(message)
        if attention_mask is None and not getattr(cache, "_jetlong_unpadded", False):
            message = "Pass the full attention mask when continuing a padded Jet-Long cache."
            if compiling:
                torch._assert_async(past_valid.all(), message)
            elif not past_valid.all():
                raise ValueError(message)
        q_valid = raw_valid[:, past_length:] if raw_valid is not None else None
        k_positions = torch.cat((past_positions, q_positions), dim=-1)
    else:
        q_valid = raw_valid
        past_valid = None
        # The cache must own these tensors, even when callers reuse or mutate their input tensors after this forward.
        k_positions = q_positions.clone() if cache is not None else q_positions
    if q_valid is None:
        q_valid = torch.ones((batch_size, query_length), dtype=torch.bool, device=device)
    if past_valid is not None:
        k_valid = torch.cat((past_valid, q_valid), dim=-1)
    else:
        k_valid = q_valid.clone() if cache is not None and raw_valid is not None else q_valid

    native_length = policy["native_context_length"]
    is_packed = False
    known_dense = False
    if (
        (packed_offsets is not None or (infer_packing and cache is None))
        and attention_mask is None
        and (packed_offsets is not None or axis_assignment is None or packing_position_ids is not None)
    ):
        indices = torch.arange(query_length, device=device)
        first = torch.ones_like(q_valid[:, :1])
        if packed_offsets is not None:
            request = torch.searchsorted(packed_offsets[1:], indices, right=True)
            starts = (indices == packed_offsets[request]).unsqueeze(0)
        else:
            # Match the packed-text convention for uncached positions that restart per sequence.
            packing_positions = q_positions
            if packing_position_ids is not None:
                if (
                    packing_position_ids.ndim != 2
                    or packing_position_ids.shape[0] not in (1, batch_size)
                    or packing_position_ids.shape[1] != query_length
                ):
                    raise ValueError("Jet-Long packing positions must match the batch and query dimensions.")
                packing_positions = packing_position_ids.to(device=device).expand(batch_size, -1)
            starts = torch.cat((first, packing_positions.diff(dim=-1) != 1), dim=-1)
        ends = torch.cat((starts[:, 1:], first), dim=-1)
        start_index = torch.where(starts, indices, 0).cummax(dim=-1).values
        end_index = torch.where(ends, indices, query_length - 1).flip(-1).cummin(dim=-1).values.flip(-1)
        k_ordinals = indices - start_index
        k_segments = starts.cumsum(dim=-1) - 1
        k_relative_positions = k_positions - k_positions.gather(-1, start_index.expand_as(k_positions))
        group_size = (end_index - start_index) // native_length + 1
        # Treat packing as possible during graph capture and preserve the segment mask in the operator.
        is_packed = compiling or starts[:, 1:].any().item()
        is_unpadded = not is_packed
    elif attention_mask is None:
        # An existing prefix was already proven unpadded above. Sequence length and grouping are host-side
        # quantities in this case, so generating a token requires no validity or group reductions on the GPU.
        known_dense = is_unpadded = True
        k_ordinals = torch.arange(key_length, device=device).unsqueeze(0).expand(batch_size, -1)
        k_segments = torch.zeros_like(k_ordinals)
        k_relative_positions = k_positions - k_positions[..., :1]
        group_ordinals = k_ordinals[:, past_length:] if past_length else k_ordinals[:, -1:]
        group_size = (group_ordinals // native_length + 1).expand_as(q_valid)
    else:
        k_ordinals = (k_valid.cumsum(dim=-1) - 1).clamp_min(0)
        k_segments = torch.zeros_like(k_ordinals)
        first_valid = k_valid.to(dtype=torch.int).argmax(dim=-1, keepdim=True)
        k_relative_positions = k_positions - k_positions.gather(-1, first_valid.expand_as(k_positions[..., :1]))
        # Prefill uses one group size per sequence. During continuation each query sees only its causal prefix.
        group_ordinals = k_ordinals[:, past_length:] if past_length else k_ordinals[:, -1:]
        group_size = (group_ordinals // native_length + 1).expand_as(q_valid)
        is_unpadded = not compiling and mask_override is None and k_valid.all().item()

    prefill_span = getattr(cache, "_jetlong_prefill_span", None) if cache is not None else None
    if prefill_span is not None:
        prefix_length, valid_lengths = prefill_span
        prompt_group = (prefix_length - 1) // native_length + 1
        if valid_lengths is not None:
            prompt_group = (valid_lengths.to(device).clamp_min(1) - 1) // native_length + 1
        query_order = torch.arange(past_length, key_length, device=device)
        per_token_group = k_ordinals[:, past_length:] // native_length + 1
        group_size = torch.where(query_order < prefix_length, prompt_group, per_token_group)
        known_dense = False  # Prompt and verification rows can follow different schedules.

    varying_group_ids = ()
    per_query_groups = False
    if known_dense:
        active = key_length > native_length
        group_per_row = group_size[:, -1:]
        first_group = (past_length or key_length - 1) // native_length + 1
        last_group = (key_length - 1) // native_length + 1
        if first_group != last_group:
            varying_group_ids = tuple(range(first_group, last_group + 1))
            group_per_row = None
    elif compiling:
        group_size = group_size.masked_fill(~q_valid, 1)
        active = key_length > native_length or prefill_span is not None
        per_query_groups = (past_length > 0 and query_length > 1) or prefill_span is not None
        group_per_row = None if is_packed or per_query_groups else group_size.amax(dim=-1, keepdim=True)
    else:
        group_size = group_size.masked_fill(~q_valid, 1)
        active = (key_length > native_length or prefill_span is not None) and (group_size > 1).any().item()
        group_per_row = group_size.amax(dim=-1, keepdim=True)
        if active and query_length > 1 and ((group_size != group_per_row) & q_valid).any().item():
            varying_group_ids = tuple(group_size[q_valid].unique(sorted=True).tolist())
            group_per_row = None

    inv_freq, rotary_spans = _rotary_history(cache, inv_freq, attention_scaling, rope_type, past_length, key_length)
    return JetLongContext(
        active=active,
        near_window=policy["local_window"],
        q_positions=q_positions,
        k_positions=k_positions,
        q_relative_positions=k_relative_positions[..., past_length:],
        k_relative_positions=k_relative_positions,
        q_ordinals=k_ordinals[:, past_length:],
        k_ordinals=k_ordinals,
        q_segments=k_segments[:, past_length:],
        k_segments=k_segments,
        q_valid=q_valid,
        k_valid=k_valid,
        group_size=group_size,
        group_per_row=group_per_row,
        varying_group_ids=varying_group_ids,
        is_unpadded=is_unpadded,
        is_packed=is_packed,
        inv_freq=inv_freq,
        rotary_layout=rotary_layout,
        mask_override=mask_override,
        axis_assignment=axis_assignment,
        attention_scaling=attention_scaling,
        _rotary_spans=rotary_spans,
        static_capacity=static_capacity,
        per_query_groups=per_query_groups,
        padding_input=padding_input,
    )


def commit_jetlong_context(cache: Cache | None, context: JetLongContext | None) -> None:
    """Commit the positions after the decoder has successfully updated its native KV cache."""
    if cache is not None and context is not None and not isinstance(cache, PagedAttentionCache):
        length = cache.get_seq_length()
        expected = context.static_cursor if context.static_cursor is not None else context.k_positions.shape[-1]
        message = "The decoder did not append the Jet-Long positions to the corresponding KV cache."
        if torch.compiler.is_compiling() and isinstance(length, torch.Tensor):
            torch._assert_async(length == expected, message)
        elif length != expected:
            raise ValueError(message)
        if context.static_capacity is None:
            cache._jetlong_metadata = (context.k_positions, context.k_valid)
        else:
            previous = cache._jetlong_metadata
            if previous is None or previous[0].shape[-1] != context.static_capacity:
                padding = context.static_capacity - context.k_positions.shape[-1]
                cache._jetlong_metadata = (
                    torch.nn.functional.pad(context.k_positions, (0, padding)),
                    torch.nn.functional.pad(context.k_valid, (0, padding)),
                )
                cache._jetlong_static_length = torch.as_tensor(length).clone()
                if not torch.compiler.is_compiling():
                    for tensor in (*cache._jetlong_metadata, cache._jetlong_static_length):
                        torch._dynamo.mark_static_address(tensor)
            else:
                positions, valid = previous
                query_length = context.q_valid.shape[-1]
                if context.static_cursor is not None:
                    indices = (
                        torch.arange(query_length, device=positions.device)
                        + expected.to(positions.device)
                        - query_length
                    )
                    positions.index_copy_(-1, indices, context.q_positions.to(positions.device))
                    valid.index_copy_(-1, indices, context.q_valid.to(valid.device))
                else:
                    positions[..., expected - query_length : expected].copy_(context.q_positions)
                    valid[..., expected - query_length : expected].copy_(context.q_valid)
                cache._jetlong_static_length.copy_(length)
        cache._jetlong_rotary_spans = context._rotary_spans
        cache._jetlong_unpadded = context.is_unpadded
