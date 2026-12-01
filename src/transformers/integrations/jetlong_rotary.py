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

from typing import TYPE_CHECKING

import torch

from ..utils.import_utils import is_triton_available


if TYPE_CHECKING:
    from ..jetlong_context import JetLongContext


RotaryCoefficients = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]


def _can_use_triton(tensor: torch.Tensor) -> bool:
    return (
        tensor.device.type == "cuda"
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and tensor.requires_grad)
        and is_triton_available()
    )


def _rotation_coefficients(
    positions: torch.Tensor,
    relative_positions: torch.Tensor,
    group: int | torch.Tensor,
    inv_freq: torch.Tensor,
    original_inv_freq: torch.Tensor | None = None,
    gain: torch.Tensor | None = None,
    axis_assignment: torch.Tensor | None = None,
    *,
    min_triton_length: int = 16,
) -> RotaryCoefficients:
    phase_dtype = torch.float64 if inv_freq.dtype == torch.float64 else torch.float32
    if (
        phase_dtype == torch.float32
        and original_inv_freq is None
        and gain is None
        and _can_use_triton(inv_freq)
        and positions.shape[-1] >= min_triton_length
    ):
        from .jetlong_rotary_triton import compose_rotary_coefficients

        cos, sin = compose_rotary_coefficients(positions, relative_positions, group, inv_freq, axis_assignment)
        return cos, sin, None

    if axis_assignment is not None:
        axis_assignment = axis_assignment.resolve_neg()
        positions = positions.movedim(0, -1).index_select(-1, axis_assignment)
        relative_positions = relative_positions.movedim(0, -1).index_select(-1, axis_assignment)
    else:
        positions = positions[..., None]
        relative_positions = relative_positions[..., None]
    group = group[..., None] if isinstance(group, torch.Tensor) else group
    grouped_positions = relative_positions // group

    # Compose the two phases at their native precision to preserve the grouped phase at large position offsets.
    base_frequency = inv_freq if original_inv_freq is None else original_inv_freq
    base_phase = positions.to(phase_dtype) * base_frequency.to(phase_dtype)
    grouped_phase = grouped_positions.to(phase_dtype) * inv_freq.to(phase_dtype)
    base_cos, base_sin = base_phase.cos(), base_phase.sin()
    group_cos, group_sin = grouped_phase.cos(), grouped_phase.sin()
    cos = group_cos * base_cos + group_sin * base_sin
    sin = group_sin * base_cos - group_cos * base_sin
    if isinstance(group, torch.Tensor):
        cos = cos.masked_fill(group == 1, 1)
        sin = sin.masked_fill(group == 1, 0)
    if gain is not None:
        gain = gain[None, :, None]
        if isinstance(group, torch.Tensor):
            gain = torch.where(group == 1, 1, gain)
        gain = gain.expand(*cos.shape[:2], 1).contiguous()
    return cos.contiguous(), sin.contiguous(), gain


def _apply_rotation(states: torch.Tensor, coefficients: RotaryCoefficients, layout: str) -> torch.Tensor:
    cos, sin, gain = coefficients
    if (
        states.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and cos.dtype == torch.float32
        and _can_use_triton(states)
        and states.shape[-2] >= 16
        and states.shape[-1] >= 2 * cos.shape[-1]
        and not (
            torch.is_grad_enabled()
            and (cos.requires_grad or sin.requires_grad or (gain is not None and gain.requires_grad))
        )
    ):
        from .jetlong_rotary_triton import apply_rotary_coefficients

        return apply_rotary_coefficients(states, cos, sin, gain, layout)

    work_dtype = torch.float64 if states.dtype == torch.float64 else torch.float32
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    rotary_dim = 2 * cos.shape[-1]
    suffix = layout.startswith("suffix_")
    if suffix:
        bypass, rotary = states.split((states.shape[-1] - rotary_dim, rotary_dim), dim=-1)
    else:
        rotary, bypass = states.split((rotary_dim, states.shape[-1] - rotary_dim), dim=-1)
    if layout.removeprefix("suffix_") == "interleaved":
        even, odd = rotary.to(work_dtype).unflatten(-1, (-1, 2)).unbind(-1)
        rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)
    else:
        first, second = rotary.to(work_dtype).chunk(2, dim=-1)
        rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    if gain is not None:
        rotated = rotated * gain.unsqueeze(1)
    rotated = rotated.to(states.dtype)
    if rotary_dim == states.shape[-1]:
        return rotated
    return torch.cat((bypass, rotated) if suffix else (rotated, bypass), dim=-1)


def _correct_rotation(
    states: torch.Tensor,
    positions: torch.Tensor,
    relative_positions: torch.Tensor,
    group: int | torch.Tensor,
    inv_freq: torch.Tensor,
    layout: str,
    original_inv_freq: torch.Tensor | None = None,
    gain: torch.Tensor | None = None,
    axis_assignment: torch.Tensor | None = None,
) -> torch.Tensor:
    coefficients = _rotation_coefficients(
        positions, relative_positions, group, inv_freq, original_inv_freq, gain, axis_assignment
    )
    return _apply_rotation(states, coefficients, layout)


def _original_key_basis(context: "JetLongContext") -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if context.paged_key_inv_freq is not None:
        return context.paged_key_inv_freq, context.paged_key_gain
    spans = context.key_rotary_spans
    if not spans:
        return None, None
    ends = torch.tensor([span.end for span in spans], device=context.inv_freq.device)
    slots = torch.arange(context.k_positions.shape[-1], device=ends.device)
    span_index = torch.bucketize(slots, ends, right=True)
    inv_freq = torch.stack([span.inv_freq for span in spans])[span_index]
    gain = []
    for span in spans:
        if context.attention_scaling == span.attention_scaling:
            gain.append(1.0)
        elif span.attention_scaling == 0:
            raise ValueError(
                "Jet-Long cannot recover a nonzero rotary amplitude from keys cached with zero amplitude."
            )
        else:
            gain.append(context.attention_scaling / span.attention_scaling)
    gain_dtype = torch.float64 if inv_freq.dtype == torch.float64 else torch.float32
    return inv_freq, torch.tensor(gain, device=inv_freq.device, dtype=gain_dtype)[span_index]


def jetlong_query_coefficients(context: "JetLongContext", *, min_triton_length: int = 16) -> RotaryCoefficients:
    cache = context._phase_cache
    if "query" not in cache:
        cache["query"] = _rotation_coefficients(
            context.q_positions,
            context.q_relative_positions,
            context.group_size,
            context.inv_freq,
            axis_assignment=context.axis_assignment,
            min_triton_length=min_triton_length,
        )
    return cache["query"]


def jetlong_query(query: torch.Tensor, context: "JetLongContext") -> torch.Tensor:
    return _apply_rotation(query, jetlong_query_coefficients(context), context.rotary_layout)


def jetlong_key_coefficients(
    context: "JetLongContext", *, group: int | None = None, end: int | None = None, retain: bool = True
) -> RotaryCoefficients:
    """Share coefficient tables across layers for a forward, in [batch, keys, rotary pairs] order."""
    cache_end = end
    end = context.k_positions.shape[-1] if end is None else end
    cache = context._phase_cache
    # A symbolic sequence length in a dictionary key forces it to specialize during export.
    name = (group, cache_end if torch.compiler.is_compiling() else end)
    if name not in cache:
        groups = context.group_per_row if group is None else group
        per_key = context.is_packed and context.q_positions.shape[-1] == context.k_positions.shape[-1]
        if group is None and context.key_group_size is not None:
            groups = context.key_group_size[..., :end]
        elif groups is None and per_key:
            groups = context.group_size[..., :end]
        if groups is None:
            raise ValueError("Jet-Long requires a fixed group or a packed prefill with per-key groups.")
        if "key_basis" not in cache:
            cache["key_basis"] = _original_key_basis(context)
        original_inv_freq, gain = cache["key_basis"]
        table = _rotation_coefficients(
            context.k_positions[..., :end],
            context.k_relative_positions[..., :end],
            groups,
            context.inv_freq,
            original_inv_freq[:end] if original_inv_freq is not None else None,
            gain[:end] if gain is not None else None,
            context.axis_assignment,
        )
        if not retain:
            return table
        cache[name] = table
    return cache[name]


def jetlong_key(
    key: torch.Tensor, context: "JetLongContext", *, group: int | None = None, end: int | None = None
) -> torch.Tensor:
    return _apply_rotation(
        key[..., :end, :], jetlong_key_coefficients(context, group=group, end=end), context.rotary_layout
    )
