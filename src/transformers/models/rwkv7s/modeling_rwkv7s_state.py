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
"""Recurrent TimeMix, ChannelMix and ROSA state for the RWKV-7S model family."""

from __future__ import annotations

from typing import Self

import torch

from ...cache_utils import Cache, LinearAttentionLayer
from ...integrations.flash_rwkv2 import load_flash_rwkv2
from .configuration_rwkv7s import Rwkv7sConfig


class _Rwkv7sRosa:
    """Online ROSA (Rapid Online Suffix Automaton): longest-suffix most-recent match successor."""

    __slots__ = ("endpos", "last", "length", "link", "tokens", "transitions")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tokens: list[int] = []
        self.transitions: list[dict[int, int]] = [{}]
        self.link: list[int] = [-1]
        self.length: list[int] = [0]
        self.endpos: list[int] = [-1]
        self.last: int = 0

    def clone(self) -> Self:
        copied = _Rwkv7sRosa.__new__(_Rwkv7sRosa)
        copied.tokens, copied.link, copied.length, copied.endpos = (
            self.tokens.copy(),
            self.link.copy(),
            self.length.copy(),
            self.endpos.copy(),
        )
        copied.transitions = [t.copy() for t in self.transitions]
        copied.last = self.last
        return copied

    def step(self, token: int) -> int:
        pos = len(self.tokens)
        self.tokens.append(token)
        cur = len(self.transitions)
        self.transitions.append({})
        self.length.append(self.length[self.last] + 1)
        self.link.append(-1)
        self.endpos.append(-1)

        p = self.last
        while p != -1 and token not in self.transitions[p]:
            self.transitions[p][token] = cur
            p = self.link[p]
        if p == -1:
            self.link[cur] = 0
        else:
            q = self.transitions[p][token]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                clone = len(self.transitions)
                self.transitions.append(self.transitions[q].copy())
                self.length.append(self.length[p] + 1)
                self.link.append(self.link[q])
                self.endpos.append(self.endpos[q])
                while p != -1 and self.transitions[p].get(token) == q:
                    self.transitions[p][token] = clone
                    p = self.link[p]
                self.link[q] = self.link[cur] = clone

        self.last = cur
        link = self.link[cur]
        matched = self.tokens[self.endpos[link] + 1] if link > 0 else -1
        v = cur
        while v != -1 and self.endpos[v] < pos:
            self.endpos[v] = pos
            v = self.link[v]
        return matched

    def extend(self, tokens: list[int]) -> list[int]:
        return [self.step(token) for token in tokens]


def _compute_rosa_ids(input_ids: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
    """Compute token-level ROSA successor IDs (`-1` when unmatched) on the input device."""
    if input_ids.is_cuda:
        return load_flash_rwkv2().pretrain_cmix_rosa_forward(input_ids.contiguous(), cu_seqlens=cu_seqlens)
    rows = input_ids.tolist()
    if cu_seqlens is not None:
        bounds = cu_seqlens.detach().cpu().tolist()
        flat = rows[0] if input_ids.ndim == 2 else rows
        matched = [
            tok
            for start, end in zip(bounds[:-1], bounds[1:], strict=True)
            for tok in _Rwkv7sRosa().extend(flat[start:end])
        ]
        return torch.tensor(matched, dtype=torch.long, device=input_ids.device).view_as(input_ids)
    matched = _Rwkv7sRosa().extend(rows) if input_ids.ndim == 1 else [_Rwkv7sRosa().extend(row) for row in rows]
    return torch.tensor(matched, dtype=torch.long, device=input_ids.device)


def _recurrent_metadata(flash_rwkv2, batch_size: int, sequence_length: int, device: torch.device):
    cu_seqlens = torch.arange(0, (batch_size + 1) * sequence_length, sequence_length, dtype=torch.int32, device=device)
    state_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
    ticket = flash_rwkv2.prepare_tmix_wkv7_recurrent_metadata(
        cu_seqlens,
        state_indices,
        total_tokens=batch_size * sequence_length,
        state_pool_size=batch_size,
        max_seqlen=sequence_length,
    )
    return cu_seqlens, state_indices, sequence_length, ticket


def _recurrent_forward(
    flash_rwkv2,
    wkv_mode: str,
    recurrent_state,
    receptance: torch.Tensor | None,
    decay_logits: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    recurrent_a: torch.Tensor,
    recurrent_b: torch.Tensor,
    decay_bias: torch.Tensor,
    inference_metadata,
) -> torch.Tensor | None:
    cu_seqlens, state_indices, max_seqlen, ticket = inference_metadata
    return getattr(flash_rwkv2, f"infer_tmix_wkv7_recurrent_{wkv_mode}_forward_varlen")(
        receptance,
        decay_logits,
        key,
        value,
        recurrent_a,
        recurrent_b,
        state=recurrent_state,
        cu_seqlens=cu_seqlens,
        state_indices=state_indices,
        decay_bias=decay_bias,
        max_seqlen=max_seqlen,
        validated_metadata=ticket,
    )


def _materialize_recurrent_state(handle, pool: torch.Tensor) -> None:
    if pool.dtype == torch.float16 and handle.memory_layout["private_bytes_per_slot"]:
        slots = torch.arange(pool.shape[0], dtype=torch.int32, device=pool.device)
        handle.materialize_slots_(slots)


class _Rwkv7sCacheLayer(LinearAttentionLayer):
    def __init__(self, inference_recurrent_states):
        self._inference_recurrent_states = inference_recurrent_states
        super().__init__(number_of_states=2)

    def _release_recurrent_state(self):
        if self._inference_recurrent_states:
            pool = self._recurrent_states[0]
            if pool is not None:
                key = pool.data_ptr()
                handle = self._inference_recurrent_states.get(key)
                if handle is not None:
                    _materialize_recurrent_state(handle, pool)
                    del self._inference_recurrent_states[key]

    @property
    def recurrent_states(self):
        # The inherited cache API exposes a mutable dictionary of raw tensors.
        self._release_recurrent_state()
        return self._recurrent_states

    @recurrent_states.setter
    def recurrent_states(self, states):
        self._release_recurrent_state()
        self._recurrent_states = states


class Rwkv7sCache(Cache):
    """RWKV-7S recurrent cache with two token shifts and one WKV state per layer, FP32 by default."""

    def __init__(self, config: Rwkv7sConfig):
        self._inference_recurrent_states: dict[int, object] = {}
        super().__init__(
            layers=[_Rwkv7sCacheLayer(self._inference_recurrent_states) for _ in range(config.num_hidden_layers)]
        )
        self.config = config
        self._seen_tokens = 0
        self._rosa_seen_tokens = 0
        self._stream_lengths: torch.Tensor | None = None
        self._inference_metadata: dict[tuple, tuple[torch.Tensor, torch.Tensor, int, object]] = {}
        self._rosa_states: list[_Rwkv7sRosa] | None = None
        self._cuda_rosa_state = None

    def step_rosa(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.is_cuda:
            flash_rwkv2 = load_flash_rwkv2()
            batch_size, sequence_length = input_ids.shape
            required = self._rosa_seen_tokens + sequence_length
            if self._cuda_rosa_state is None:
                self._cuda_rosa_state = flash_rwkv2.prepare_cmix_rosa_state(
                    batch_size, max(self.config.context_length, required), device=input_ids.device
                )
            elif required > self._cuda_rosa_state.tokens.shape[1]:
                previous = self._cuda_rosa_state
                grown = flash_rwkv2.prepare_cmix_rosa_state(
                    batch_size, max(previous.tokens.shape[1] * 2, required), device=input_ids.device
                )
                grown.tokens[:, : previous.tokens.shape[1]].copy_(previous.tokens)
                grown.lengths.copy_(previous.lengths)
                self._cuda_rosa_state = grown
            self._rosa_seen_tokens = required
            cu, slots, length, ticket = self.recurrent_metadata(
                flash_rwkv2, batch_size, sequence_length, input_ids.device
            )
            return flash_rwkv2.infer_cmix_rosa_forward_varlen(
                input_ids.reshape(-1).contiguous(),
                state=self._cuda_rosa_state,
                cu_seqlens=cu,
                state_indices=slots,
                max_seqlen=length,
                validated_metadata=ticket,
            ).view_as(input_ids)
        if self._rosa_states is None:
            self._rosa_states = [_Rwkv7sRosa() for _ in range(input_ids.shape[0])]
        rows = input_ids.tolist()
        matched = [state.extend(row) for state, row in zip(self._rosa_states, rows, strict=True)]
        return torch.tensor(matched, dtype=torch.long, device=input_ids.device)

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def batch_size(self) -> int:
        if self._stream_lengths is not None:
            return self._stream_lengths.numel()
        for layer in self.layers:
            for state in (*layer.conv_states.values(), *layer._recurrent_states.values()):
                if state is not None:
                    return state.shape[0]
        return -1

    @property
    def stream_lengths(self) -> torch.Tensor | None:
        return None if self._stream_lengths is None else self._stream_lengths.clone()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen_tokens

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return query_length, self._seen_tokens

    def layer_states(
        self, layer_idx: int, hidden_states: torch.Tensor, *, training: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._layer_states(layer_idx, hidden_states, training=training, materialize=True)

    def _layer_states(
        self, layer_idx: int, hidden_states: torch.Tensor, *, training: bool, materialize: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.layers[layer_idx]
        batch_size = hidden_states.shape[0]
        wkv_shape = (
            batch_size,
            self.config.num_attention_heads,
            self.config.head_size,
            self.config.head_size,
        )
        state_dtype = torch.float16 if not training and self.config.wkv_mode == "fp16" else torch.float32

        if not layer.is_conv_states_initialized[0]:
            template = hidden_states[:, -1].unsqueeze(-1)
            layer.lazy_initialization(conv_states=template, state_idx=0, conv_kernel_size=1)
        if not layer.is_recurrent_states_initialized[0]:
            template = torch.empty(wkv_shape, dtype=state_dtype, device=hidden_states.device)
            layer.lazy_initialization(recurrent_states=template, state_idx=0)
        if not layer.is_conv_states_initialized[1]:
            template = hidden_states[:, -1].unsqueeze(-1)
            layer.lazy_initialization(conv_states=template, state_idx=1, conv_kernel_size=1)

        attention_shift = layer.conv_states[0]
        wkv_state = (layer.recurrent_states if materialize else layer._recurrent_states)[0]
        feed_forward_shift = layer.conv_states[1]
        return attention_shift.squeeze(-1), wkv_state, feed_forward_shift.squeeze(-1)

    def update_layer(
        self,
        layer_idx: int,
        attention_shift: torch.Tensor | None = None,
        wkv_state: torch.Tensor | None = None,
        feed_forward_shift: torch.Tensor | None = None,
        *,
        training: bool,
    ) -> None:
        layer = self.layers[layer_idx]
        updates = ((0, attention_shift), (1, feed_forward_shift))
        for state_idx, state in updates:
            if state is None:
                continue
            state = state.unsqueeze(-1)
            if training:
                layer.conv_states[state_idx] = state
            else:
                layer.conv_states[state_idx].copy_(state)
            layer.is_conv_states_initialized[state_idx] = True
            layer.has_previous_state[state_idx] = True
        if wkv_state is not None:
            if training:
                layer.recurrent_states[0] = wkv_state
            else:
                layer.recurrent_states[0].copy_(wkv_state)
            layer.is_recurrent_states_initialized[0] = True
            layer.has_previous_state[0] = True

    def mark_layer_updated(self, layer_idx: int) -> None:
        layer = self.layers[layer_idx]
        layer.has_previous_state[0] = True
        layer.has_previous_state[1] = True

    def advance(self, num_tokens: int, batch_size: int, device: torch.device) -> None:
        if self._stream_lengths is None:
            self._stream_lengths = torch.full((batch_size,), self._seen_tokens, dtype=torch.long, device=device)
        self._stream_lengths = self._stream_lengths + num_tokens
        self._seen_tokens += num_tokens

    def recurrent_metadata(
        self, flash_rwkv2, batch_size: int, sequence_length: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, int, object]:
        key = (device, batch_size, sequence_length, torch.cuda.current_stream(device).cuda_stream)
        if key not in self._inference_metadata:
            self._inference_metadata[key] = _recurrent_metadata(flash_rwkv2, batch_size, sequence_length, device)
        return self._inference_metadata[key]

    def recurrent_forward(
        self,
        flash_rwkv2,
        receptance: torch.Tensor,
        decay_logits: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        recurrent_a: torch.Tensor,
        recurrent_b: torch.Tensor,
        wkv_state: torch.Tensor,
        decay_bias: torch.Tensor,
        inference_metadata: tuple[torch.Tensor, torch.Tensor, int, object],
    ) -> torch.Tensor:
        recurrent_state = self._inference_recurrent_states.get(wkv_state.data_ptr())
        if recurrent_state is None:
            prepare_state = getattr(
                flash_rwkv2, f"prepare_tmix_wkv7_recurrent_{self.config.wkv_mode}_state_from_tensor"
            )
            recurrent_state = prepare_state(wkv_state)
            self._inference_recurrent_states[wkv_state.data_ptr()] = recurrent_state
        return _recurrent_forward(
            flash_rwkv2,
            self.config.wkv_mode,
            recurrent_state,
            receptance,
            decay_logits,
            key,
            value,
            recurrent_a,
            recurrent_b,
            decay_bias,
            inference_metadata,
        )

    def _select_rosa_slots(self, indices: torch.Tensor):
        source = self._cuda_rosa_state
        destination = load_flash_rwkv2().prepare_cmix_rosa_state(
            indices.numel(), source.tokens.shape[1], device=source.tokens.device
        )
        slots = torch.arange(indices.numel(), device=source.tokens.device, dtype=torch.int32)
        return destination.copy_slots_(source, indices.to(slots).contiguous(), slots)

    def _copy(self, *, detach: bool) -> Self:
        copied = type(self)(self.config)
        copied._seen_tokens = self._seen_tokens
        copied._rosa_seen_tokens = self._rosa_seen_tokens
        if self._stream_lengths is not None:
            stream_lengths = self._stream_lengths.detach() if detach else self._stream_lengths
            copied._stream_lengths = stream_lengths.clone()
        if self._rosa_states is not None:
            copied._rosa_states = [state.clone() for state in self._rosa_states]
        if self._cuda_rosa_state is not None:
            source = self._cuda_rosa_state
            copied._cuda_rosa_state = self._select_rosa_slots(
                torch.arange(source.lengths.numel(), device=source.lengths.device, dtype=torch.int32)
            )
        for source, target in zip(self.layers, copied.layers, strict=True):
            target.device = source.device
            target.dtype = source.dtype
            target.record_past = source.record_past
            for state_idx in range(source.number_of_states):
                for states_name in ("conv_states", "recurrent_states"):
                    state = getattr(source, states_name)[state_idx]
                    if state is not None:
                        state = state.detach() if detach else state
                        getattr(target, states_name)[state_idx] = state.clone()
                target.is_conv_states_initialized[state_idx] = source.is_conv_states_initialized[state_idx]
                target.is_recurrent_states_initialized[state_idx] = source.is_recurrent_states_initialized[state_idx]
                target.has_previous_state[state_idx] = source.has_previous_state[state_idx]
                target.conv_kernel_size[state_idx] = source.conv_kernel_size[state_idx]
        return copied

    def clone(self) -> Self:
        return self._copy(detach=False)

    def detach(self) -> Self:
        return self._copy(detach=True)

    def reset(self, batch_indices: torch.LongTensor | None = None) -> None:
        if batch_indices is None:
            for layer in self.layers:
                for state_idx in range(layer.number_of_states):
                    for states_name in ("conv_states", "recurrent_states"):
                        state = getattr(layer, states_name)[state_idx]
                        if state is not None:
                            if torch.is_grad_enabled() and state.requires_grad:
                                getattr(layer, states_name)[state_idx] = torch.zeros_like(state)
                            else:
                                state.zero_()
                    layer.has_previous_state[state_idx] = False
            if self._stream_lengths is not None:
                self._stream_lengths.zero_()
            if self._rosa_states is not None:
                for state in self._rosa_states:
                    state.reset()
            if self._cuda_rosa_state is not None:
                self._cuda_rosa_state.lengths.zero_()
            self._seen_tokens = 0
            self._rosa_seen_tokens = 0
        else:
            for layer in self.layers:
                for state_idx in range(layer.number_of_states):
                    for states_name in ("conv_states", "recurrent_states"):
                        state = getattr(layer, states_name)[state_idx]
                        if state is None:
                            continue
                        indices = batch_indices.to(state.device)
                        if torch.is_grad_enabled() and state.requires_grad:
                            getattr(layer, states_name)[state_idx] = state.index_fill(0, indices, 0)
                        else:
                            state.index_fill_(0, indices, 0)
            if self._stream_lengths is not None:
                self._stream_lengths.index_fill_(0, batch_indices.to(self._stream_lengths.device), 0)
                self._seen_tokens = int(self._stream_lengths.max().item())
            if self._rosa_states is not None:
                for idx in batch_indices.tolist():
                    self._rosa_states[idx].reset()
            if self._cuda_rosa_state is not None:
                self._cuda_rosa_state.reset_slots_(
                    batch_indices.to(device=self._cuda_rosa_state.tokens.device, dtype=torch.int32).contiguous()
                )
        self._inference_metadata.clear()

    def batch_repeat_interleave(self, repeats: int) -> None:
        for layer in self.layers:
            for state_idx in range(layer.number_of_states):
                for states_name in ("conv_states", "recurrent_states"):
                    state = getattr(layer, states_name)[state_idx]
                    if state is not None:
                        getattr(layer, states_name)[state_idx] = state.repeat_interleave(repeats, dim=0)
        if self._stream_lengths is not None:
            self._stream_lengths = self._stream_lengths.repeat_interleave(repeats, dim=0)
        if self._rosa_states is not None:
            self._rosa_states = [state.clone() for state in self._rosa_states for _ in range(repeats)]
        if self._cuda_rosa_state is not None:
            source = self._cuda_rosa_state
            slots = torch.arange(source.lengths.numel(), device=source.lengths.device, dtype=torch.int32)
            self._cuda_rosa_state = self._select_rosa_slots(slots.repeat_interleave(repeats))
        self._inference_metadata.clear()

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        for layer in self.layers:
            for state_idx in range(layer.number_of_states):
                for states_name in ("conv_states", "recurrent_states"):
                    state = getattr(layer, states_name)[state_idx]
                    if state is not None:
                        getattr(layer, states_name)[state_idx] = state.index_select(0, indices.to(state.device))
        if self._stream_lengths is not None:
            self._stream_lengths = self._stream_lengths.index_select(0, indices.to(self._stream_lengths.device))
            self._seen_tokens = int(self._stream_lengths.max().item())
        if self._rosa_states is not None:
            self._rosa_states = [self._rosa_states[idx].clone() for idx in indices.tolist()]
        if self._cuda_rosa_state is not None:
            self._cuda_rosa_state = self._select_rosa_slots(indices)
        self._inference_metadata.clear()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self.batch_select_indices(beam_idx)


class _Rwkv7sGraphState:
    def __init__(
        self,
        config: Rwkv7sConfig,
        batch_size: int,
        device: torch.device,
        flash_rwkv2,
        max_length: int,
    ) -> None:
        self.rosa_state = flash_rwkv2.prepare_cmix_rosa_state(batch_size, max_length, device=device)
        shift_shape = (config.num_hidden_layers, batch_size, config.hidden_size)
        self.wkv_mode = config.wkv_mode
        self.attention_shift = torch.zeros(shift_shape, dtype=torch.bfloat16, device=device)
        self.feed_forward_shift = torch.zeros_like(self.attention_shift)
        prepare_state = getattr(flash_rwkv2, f"prepare_tmix_wkv7_recurrent_{self.wkv_mode}_state_from_tensor")
        state_shape = (batch_size, config.num_attention_heads, config.head_size, config.head_size)
        state_dtype = torch.float16 if self.wkv_mode == "fp16" else torch.float32
        self._state_pools = [
            torch.zeros(state_shape, dtype=state_dtype, device=device) for _ in range(config.num_hidden_layers)
        ]
        self.recurrent_states = [prepare_state(pool) for pool in self._state_pools]
        self._inference_metadata: dict[tuple, tuple[torch.Tensor, torch.Tensor, int, object]] = {}

    def get_recurrent_state(self, layer_idx: int) -> torch.Tensor:
        pool = self._state_pools[layer_idx]
        _materialize_recurrent_state(self.recurrent_states[layer_idx], pool)
        return pool

    def layer_states(self, layer_idx: int, _hidden_states: torch.Tensor) -> tuple[torch.Tensor, object, torch.Tensor]:
        return self.attention_shift[layer_idx], self.recurrent_states[layer_idx], self.feed_forward_shift[layer_idx]

    def recurrent_metadata(
        self, flash_rwkv2, batch_size: int, sequence_length: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, int, object]:
        key = (device, batch_size, sequence_length, torch.cuda.current_stream(device).cuda_stream)
        if key not in self._inference_metadata:
            self._inference_metadata[key] = _recurrent_metadata(flash_rwkv2, batch_size, sequence_length, device)
        return self._inference_metadata[key]

    def recurrent_forward(
        self,
        flash_rwkv2,
        receptance: torch.Tensor,
        decay_logits: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        recurrent_a: torch.Tensor,
        recurrent_b: torch.Tensor,
        recurrent_state,
        decay_bias: torch.Tensor,
        inference_metadata,
    ) -> torch.Tensor:
        return _recurrent_forward(
            flash_rwkv2,
            self.wkv_mode,
            recurrent_state,
            receptance,
            decay_logits,
            key,
            value,
            recurrent_a,
            recurrent_b,
            decay_bias,
            inference_metadata,
        )

    def clone(self) -> tuple:
        return (
            self.attention_shift.clone(),
            self.feed_forward_shift.clone(),
            tuple(state.clone() for state in self.recurrent_states),
            self.rosa_state.lengths.clone(),
        )

    def copy_(self, snapshot: tuple) -> None:
        attention_shift, feed_forward_shift, saved_recurrent_states, rosa_lengths = snapshot
        self.rosa_state.lengths.copy_(rosa_lengths)
        self.attention_shift.copy_(attention_shift)
        self.feed_forward_shift.copy_(feed_forward_shift)
        for state, saved_state in zip(self.recurrent_states, saved_recurrent_states, strict=True):
            state.copy_(saved_state)

    def zero_(self) -> None:
        self.rosa_state.lengths.zero_()
        self.attention_shift.zero_()
        self.feed_forward_shift.zero_()
        for state in self.recurrent_states:
            state.zero_()
