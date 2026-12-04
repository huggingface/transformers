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
"""PyTorch RWKV-7 model backed exclusively by FlashRWKV2."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ... import initialization as init
from ...cache_utils import Cache, LinearAttentionLayer
from ...integrations.flash_rwkv2 import flash_rwkv2_linear_spec, load_flash_rwkv2
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.deprecation import deprecate_kwarg
from .configuration_rwkv import RwkvConfig
from .generation_rwkv import (
    RwkvGenerationMixin,
    _materialize_recurrent_state,
    _recurrent_forward,
    _recurrent_metadata,
    _RwkvGraphState,
)


class _RwkvCacheLayer(LinearAttentionLayer):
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


class RwkvCache(Cache):
    """RWKV-7 recurrent cache with two token shifts and one WKV state per layer, FP32 by default."""

    def __init__(self, config: RwkvConfig):
        self._inference_recurrent_states: dict[int, object] = {}
        super().__init__(
            layers=[_RwkvCacheLayer(self._inference_recurrent_states) for _ in range(config.num_hidden_layers)]
        )
        self.config = config
        self._seen_tokens = 0
        self._stream_lengths: torch.Tensor | None = None
        self._inference_metadata: dict[tuple, tuple[torch.Tensor, torch.Tensor, int, object]] = {}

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
        self, layer_idx: int, hidden_states: torch.Tensor, *, training: bool = True, materialize: bool = True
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
        return _recurrent_metadata(self._inference_metadata, flash_rwkv2, batch_size, sequence_length, device)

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
            decay_scale=self.config.decay_scale,
        )

    def _copy(self, *, detach: bool) -> "RwkvCache":
        copied = type(self)(self.config)
        copied._seen_tokens = self._seen_tokens
        if self._stream_lengths is not None:
            stream_lengths = self._stream_lengths.detach() if detach else self._stream_lengths
            copied._stream_lengths = stream_lengths.clone()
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

    def clone(self) -> "RwkvCache":
        return self._copy(detach=False)

    def detach(self) -> "RwkvCache":
        return self._copy(detach=True)

    def reset(self, batch_indices: torch.LongTensor | None = None) -> None:
        for layer in self.layers:
            for state_idx in range(layer.number_of_states):
                for states_name in ("conv_states", "recurrent_states"):
                    state = getattr(layer, states_name)[state_idx]
                    if state is None:
                        continue
                    out_of_place = torch.is_grad_enabled() and state.requires_grad
                    if batch_indices is None:
                        if out_of_place:
                            getattr(layer, states_name)[state_idx] = torch.zeros_like(state)
                        else:
                            state.zero_()
                    else:
                        indices = batch_indices.to(state.device)
                        if out_of_place:
                            getattr(layer, states_name)[state_idx] = state.index_fill(0, indices, 0)
                        else:
                            state.index_fill_(0, indices, 0)
                if batch_indices is None:
                    layer.has_previous_state[state_idx] = False
        if self._stream_lengths is not None:
            if batch_indices is None:
                self._stream_lengths.zero_()
            else:
                self._stream_lengths.index_fill_(0, batch_indices.to(self._stream_lengths.device), 0)
        self._seen_tokens = (
            0 if batch_indices is None or self._stream_lengths is None else int(self._stream_lengths.max().item())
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
        self._inference_metadata.clear()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self.batch_select_indices(beam_idx)


class RwkvAttention(nn.Module):
    """TimeMix, called `RWKV_Tmix_x070` in RWKV-LM and `RWKV7Attention` in FLA and hf_rwkv."""

    def __init__(self, config: RwkvConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.tmix_hidden_size = config.tmix_hidden_size
        self.head_size = config.head_size
        self.num_heads = config.num_attention_heads

        # Keep the 1D vectors used by existing checkpoints when the widths match.
        mix_shape = (self.hidden_size,)
        control_shape = (self.tmix_hidden_size,)
        if self.tmix_hidden_size != self.hidden_size:
            mix_shape = (1, 1, self.hidden_size)
            control_shape = (1, 1, self.tmix_hidden_size)
        self.x_r = nn.Parameter(torch.empty(mix_shape))
        self.x_w = nn.Parameter(torch.empty(mix_shape))
        self.x_k = nn.Parameter(torch.empty(mix_shape))
        self.x_v = nn.Parameter(torch.empty(mix_shape))
        self.x_a = nn.Parameter(torch.empty(mix_shape))
        self.x_g = nn.Parameter(torch.empty(mix_shape))

        self.w0 = nn.Parameter(torch.empty(control_shape))
        self.w1 = nn.Parameter(torch.empty(config.hidden_size, config.decay_low_rank_dim))
        self.w2 = nn.Parameter(torch.empty(config.decay_low_rank_dim, self.tmix_hidden_size))
        self.a0 = nn.Parameter(torch.empty(control_shape))
        self.a1 = nn.Parameter(torch.empty(config.hidden_size, config.a_low_rank_dim))
        self.a2 = nn.Parameter(torch.empty(config.a_low_rank_dim, self.tmix_hidden_size))
        if layer_idx != 0:
            self.v0 = nn.Parameter(torch.empty(control_shape))
            self.v1 = nn.Parameter(torch.empty(config.hidden_size, config.v_low_rank_dim))
            self.v2 = nn.Parameter(torch.empty(config.v_low_rank_dim, self.tmix_hidden_size))
        self.g1 = nn.Parameter(torch.empty(config.hidden_size, config.gate_low_rank_dim))
        self.g2 = nn.Parameter(torch.empty(config.gate_low_rank_dim, self.tmix_hidden_size))

        self.k_k = nn.Parameter(torch.empty(control_shape))
        self.k_a = nn.Parameter(torch.empty(control_shape))
        self.r_k = nn.Parameter(torch.empty(config.num_attention_heads, config.head_size))

        self.r_proj = nn.Linear(config.hidden_size, self.tmix_hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.tmix_hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.tmix_hidden_size, bias=False)
        self.o_proj = nn.Linear(self.tmix_hidden_size, config.hidden_size, bias=False)
        self.g_norm = nn.GroupNorm(
            config.num_attention_heads,
            self.tmix_hidden_size,
            eps=config.group_norm_epsilon,
            affine=True,
        )

    def _prepare_wkv(self, xr, xw, xk, xv, xa, xg, v_first):
        dtype = xr.dtype
        projection_dtype = self.w0.dtype
        receptance = self.r_proj(xr.to(projection_dtype)).to(dtype)
        key = self.k_proj(xk.to(projection_dtype)).to(dtype)
        value = self.v_proj(xv.to(projection_dtype)).to(dtype)
        decay_logits = (xw @ self.w1.to(dtype)).tanh() @ self.w2.to(dtype)
        rate = (self.a0.flatten().float() + (xa @ self.a1.to(dtype) @ self.a2.to(dtype)).float()).sigmoid().to(dtype)
        gate = (xg @ self.g1.to(dtype)).sigmoid() @ self.g2.to(dtype)
        if self.layer_idx == 0:
            v_first = value
        else:
            value_gate = (self.v0.flatten().float() + (xv @ self.v1.to(dtype) @ self.v2.to(dtype)).float()).sigmoid()
            value = (value.float() + (v_first.float() - value.float()) * value_gate).to(dtype)
        direction = F.normalize(
            (key.float() * self.k_k.flatten().float()).unflatten(-1, (self.num_heads, self.head_size)), dim=-1
        ).flatten(-2)
        negative_direction = (-direction).to(dtype)
        scaled_direction = (direction * rate.float()).to(dtype)
        key = (key.float() * (1.0 + (rate.float() - 1.0) * self.k_a.flatten().float())).to(dtype)
        return receptance, decay_logits, key, value, negative_direction, scaled_direction, gate, v_first

    def _training_forward(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attention_shift: torch.Tensor | None,
        wkv_state: torch.Tensor | None,
        use_unfused_projections: bool,
        cu_seqlens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        flash_rwkv2 = load_flash_rwkv2()
        hidden_states = hidden_states.contiguous()
        shifts = flash_rwkv2.pretrain_tmix_tokenshift_bf16(
            hidden_states.squeeze(0) if cu_seqlens is not None else hidden_states,
            self.x_r.flatten().to(hidden_states.dtype),
            self.x_w.flatten().to(hidden_states.dtype),
            self.x_k.flatten().to(hidden_states.dtype),
            self.x_v.flatten().to(hidden_states.dtype),
            self.x_a.flatten().to(hidden_states.dtype),
            self.x_g.flatten().to(hidden_states.dtype),
            initial_shift=attention_shift.contiguous() if attention_shift is not None else None,
            cu_seqlens=cu_seqlens,
            return_final_state=attention_shift is not None,
        )
        if cu_seqlens is not None:
            shifts = tuple(shift.unsqueeze(0) for shift in shifts)
        xr, xw, xk, xv, xa, xg = shifts[:6]
        next_attention_shift = shifts[6] if attention_shift is not None else None

        decay_bias = None
        # FlashRWKV2's fused WKV preparation expects square projections.
        if use_unfused_projections or self.tmix_hidden_size != self.hidden_size:
            receptance, decay_logits, key, value, negative_direction, scaled_direction, gate, v_first = (
                self._prepare_wkv(xr, xw, xk, xv, xa, xg, v_first)
            )
            if self.tmix_hidden_size == self.hidden_size:
                decay_logits = (decay_logits.float() + self.w0.float()).to(hidden_states.dtype)
            else:
                decay_bias = self.w0.flatten()
        else:
            r_weight, r_a, r_b, r_scale, r_nora = flash_rwkv2_linear_spec(self.r_proj)
            k_weight, k_a, k_b, k_scale, k_nora = flash_rwkv2_linear_spec(self.k_proj)
            v_weight, v_a, v_b, v_scale, v_nora = flash_rwkv2_linear_spec(self.v_proj)
            receptance, decay_logits, key, value, negative_direction, scaled_direction, gate, v_first = (
                flash_rwkv2.pretrain_tmix_wkv_prepare_bf16(
                    xr,
                    xw,
                    xk,
                    xv,
                    xa,
                    xg,
                    r_weight,
                    k_weight,
                    v_weight,
                    self.w0,
                    self.w1,
                    self.w2,
                    self.a0,
                    self.a1,
                    self.a2,
                    self.g1,
                    self.g2,
                    self.k_k,
                    self.k_a,
                    v_first=v_first if self.layer_idx != 0 else None,
                    v0=self.v0 if self.layer_idx != 0 else None,
                    v1=self.v1 if self.layer_idx != 0 else None,
                    v2=self.v2 if self.layer_idx != 0 else None,
                    receptance_lora_a=r_a,
                    receptance_lora_b=r_b,
                    receptance_lora_scale=r_scale,
                    key_lora_a=k_a,
                    key_lora_b=k_b,
                    key_lora_scale=k_scale,
                    value_lora_a=v_a,
                    value_lora_b=v_b,
                    value_lora_scale=v_scale,
                    receptance_use_nora=r_nora,
                    key_use_nora=k_nora,
                    value_use_nora=v_nora,
                    head_size=self.head_size,
                )
            )

        recurrent_inputs = (receptance, decay_logits, key, value, negative_direction, scaled_direction)
        if cu_seqlens is not None:
            recurrent_inputs = tuple(t.view(-1, self.num_heads, self.head_size) for t in recurrent_inputs)
        recurrent_output = flash_rwkv2.pretrain_tmix_wkv7_recurrent_bf16(
            *recurrent_inputs,
            head_size=self.head_size,
            initial_state=wkv_state,
            cu_seqlens=cu_seqlens,
            return_final_state=wkv_state is not None,
            decay_bias=decay_bias,
            decay_scale=self.config.decay_scale,
        )
        next_wkv_state = None
        if wkv_state is not None:
            recurrent_output, next_wkv_state = recurrent_output
        if cu_seqlens is not None:
            recurrent_output = recurrent_output.view_as(receptance)

        if use_unfused_projections:
            o_weight, o_a, o_b, o_scale, o_nora = None, None, None, 1.0, False
        else:
            o_weight, o_a, o_b, o_scale, o_nora = flash_rwkv2_linear_spec(self.o_proj)
        output = flash_rwkv2.pretrain_tmix_readout_bf16(
            recurrent_output.contiguous(),
            receptance,
            key,
            value,
            self.r_k.to(hidden_states.dtype),
            self.g_norm.weight.to(hidden_states.dtype),
            self.g_norm.bias.to(hidden_states.dtype),
            gate,
            head_size=self.head_size,
            output_weight=o_weight,
            output_lora_a=o_a,
            output_lora_b=o_b,
            output_lora_scale=o_scale,
            output_use_nora=o_nora,
        )
        if use_unfused_projections:
            output = self.o_proj(output.to(self.w0.dtype)).to(hidden_states.dtype)
        return output, v_first, next_attention_shift, next_wkv_state

    def _inference_forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        layer_norm: nn.LayerNorm,
        v_first: torch.Tensor | None,
        attention_shift: torch.Tensor,
        wkv_state: object,
        inference_metadata: tuple[torch.Tensor, torch.Tensor, int, object],
        cache: RwkvCache | _RwkvGraphState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flash_rwkv2 = load_flash_rwkv2()
        cu_seqlens, state_indices, max_seqlen, ticket = inference_metadata
        residual, xr, xw, xk, xv, xa, xg = flash_rwkv2.infer_tmix_postnorm_tokenshift_forward_varlen(
            hidden_states.contiguous(),
            residual.contiguous(),
            layer_norm.weight.contiguous(),
            layer_norm.bias.contiguous(),
            self.x_r.flatten(),
            self.x_w.flatten(),
            self.x_k.flatten(),
            self.x_v.flatten(),
            self.x_a.flatten(),
            self.x_g.flatten(),
            shift_state_pool=attention_shift,
            cu_seqlens=cu_seqlens,
            state_indices=state_indices,
            max_seqlen=max_seqlen,
            eps=self.config.layer_norm_epsilon,
            validated_metadata=ticket,
        )

        if self.tmix_hidden_size != self.hidden_size:
            receptance, decay_logits, key, value, recurrent_a, recurrent_b, gate, v_first = self._prepare_wkv(
                xr, xw, xk, xv, xa, xg, v_first
            )
        else:
            r_weight, r_lora_a, r_lora_b, r_lora_scale, r_nora = flash_rwkv2_linear_spec(self.r_proj)
            k_weight, k_lora_a, k_lora_b, k_lora_scale, k_nora = flash_rwkv2_linear_spec(self.k_proj)
            v_weight, v_lora_a, v_lora_b, v_lora_scale, v_nora = flash_rwkv2_linear_spec(self.v_proj)
            receptance, decay_logits, key, value, recurrent_a, recurrent_b, gate, v_first = (
                flash_rwkv2.infer_tmix_wkv_prepare_forward_varlen(
                    xr,
                    xw,
                    xk,
                    xv,
                    xa,
                    xg,
                    r_weight,
                    k_weight,
                    v_weight,
                    self.w1.t(),
                    self.a1.t(),
                    self.g1.t(),
                    self.v1.t() if self.layer_idx != 0 else None,
                    self.w2.t(),
                    self.a2.t(),
                    self.g2.t(),
                    self.v2.t() if self.layer_idx != 0 else None,
                    self.v0 if self.layer_idx != 0 else None,
                    self.k_k,
                    self.a0,
                    self.k_a,
                    v_first=v_first,
                    receptance_lora_a=r_lora_a,
                    receptance_lora_b=r_lora_b,
                    receptance_lora_scale=r_lora_scale,
                    receptance_use_nora=r_nora,
                    key_lora_a=k_lora_a,
                    key_lora_b=k_lora_b,
                    key_lora_scale=k_lora_scale,
                    key_use_nora=k_nora,
                    value_lora_a=v_lora_a,
                    value_lora_b=v_lora_b,
                    value_lora_scale=v_lora_scale,
                    value_use_nora=v_nora,
                    head_size=self.head_size,
                    batch_size=state_indices.numel(),
                    max_seqlen=max_seqlen,
                )
            )
        recurrent_output = cache.recurrent_forward(
            flash_rwkv2,
            receptance.view(-1, self.num_heads, self.head_size),
            decay_logits.view(-1, self.num_heads, self.head_size),
            key.view(-1, self.num_heads, self.head_size),
            value.view(-1, self.num_heads, self.head_size),
            recurrent_a.view(-1, self.num_heads, self.head_size),
            recurrent_b.view(-1, self.num_heads, self.head_size),
            wkv_state,
            self.w0.flatten(),
            inference_metadata,
        )
        o_weight, o_lora_a, o_lora_b, o_lora_scale, o_nora = flash_rwkv2_linear_spec(self.o_proj)
        output = flash_rwkv2.infer_tmix_readout_forward_varlen(
            recurrent_output.view_as(receptance),
            receptance,
            key,
            value,
            self.r_k.flatten().contiguous(),
            self.g_norm.weight,
            self.g_norm.bias,
            gate,
            o_weight,
            output_lora_a=o_lora_a,
            output_lora_b=o_lora_b,
            output_lora_scale=o_lora_scale,
            output_use_nora=o_nora,
            head_size=self.head_size,
            batch_size=state_indices.numel(),
            max_seqlen=max_seqlen,
        )
        return output, residual, v_first

    @deprecate_kwarg("cache_params", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None = None,
        attention_shift: torch.Tensor | None = None,
        wkv_state: object | None = None,
        residual: torch.Tensor | None = None,
        layer_norm: nn.LayerNorm | None = None,
        inference_metadata: tuple[torch.Tensor, torch.Tensor, int, object] | None = None,
        cache: RwkvCache | _RwkvGraphState | None = None,
        use_unfused_projections: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ):
        if hidden_states.ndim == 3:
            return self._training_forward(
                hidden_states,
                v_first,
                attention_shift,
                wkv_state,
                use_unfused_projections,
                cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
            )
        return self._inference_forward(
            hidden_states,
            residual,
            layer_norm,
            v_first,
            attention_shift,
            wkv_state,
            inference_metadata,
            cache,
        )


class RwkvFeedForward(nn.Module):
    """ChannelMix, called `RWKV_CMix_x070` in RWKV-LM and `RWKV7FeedForward` in FLA and hf_rwkv."""

    def __init__(self, config: RwkvConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.x_k = nn.Parameter(torch.empty(config.hidden_size))
        self.key = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.value = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def _training_forward(
        self,
        hidden_states: torch.Tensor,
        feed_forward_shift: torch.Tensor | None,
        use_unfused_projections: bool,
        cu_seqlens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if use_unfused_projections:
            previous = (
                F.pad(hidden_states[:, :-1], (0, 0, 1, 0))
                if feed_forward_shift is None
                else torch.cat((feed_forward_shift[:, None], hidden_states[:, :-1]), dim=1)
            )
            if cu_seqlens is not None:
                previous = previous.index_fill(1, cu_seqlens[:-1].long(), 0)
            x = hidden_states.float()
            mixed = (x + (previous.float() - x) * self.x_k.float()).to(hidden_states.dtype)
            features = self.key(mixed.to(self.x_k.dtype)).relu().square()
            output = self.value(features).to(hidden_states.dtype)
            return output, hidden_states[:, -1] if feed_forward_shift is not None else None

        flash_rwkv2 = load_flash_rwkv2()
        key_weight, key_a, key_b, key_scale, key_nora = flash_rwkv2_linear_spec(self.key)
        value_weight, value_a, value_b, value_scale, value_nora = flash_rwkv2_linear_spec(self.value)
        rows = hidden_states.squeeze(0) if cu_seqlens is not None else hidden_states
        output = flash_rwkv2.pretrain_cmix_bf16(
            rows.contiguous(),
            self.x_k,
            key_weight,
            value_weight,
            initial_shift=feed_forward_shift.contiguous() if feed_forward_shift is not None else None,
            cu_seqlens=cu_seqlens,
            return_final_state=feed_forward_shift is not None,
            key_lora_a=key_a,
            key_lora_b=key_b,
            key_lora_scale=key_scale,
            key_use_nora=key_nora,
            value_lora_a=value_a,
            value_lora_b=value_b,
            value_lora_scale=value_scale,
            value_use_nora=value_nora,
        )
        if cu_seqlens is not None:
            output = output.unsqueeze(0)
        return output if feed_forward_shift is not None else (output, None)

    def _inference_forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        layer_norm: nn.LayerNorm,
        feed_forward_shift: torch.Tensor,
        inference_metadata: tuple[torch.Tensor, torch.Tensor, int, object],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flash_rwkv2 = load_flash_rwkv2()
        key_weight, key_a, key_b, key_scale, key_nora = flash_rwkv2_linear_spec(self.key)
        value_weight, value_a, value_b, value_scale, value_nora = flash_rwkv2_linear_spec(self.value)
        cu_seqlens, state_indices, max_seqlen, ticket = inference_metadata
        hidden_states, residual = flash_rwkv2.infer_cmix_forward_varlen(
            hidden_states.contiguous(),
            residual.contiguous(),
            layer_norm.weight,
            layer_norm.bias,
            self.x_k,
            key_weight,
            value_weight.t(),
            shift_state_pool=feed_forward_shift,
            cu_seqlens=cu_seqlens,
            state_indices=state_indices,
            max_seqlen=max_seqlen,
            eps=self.config.layer_norm_epsilon,
            validated_metadata=ticket,
            key_lora_a=key_a,
            key_lora_b=key_b,
            key_lora_scale=key_scale,
            key_use_nora=key_nora,
            value_lora_a=value_a,
            value_lora_b=value_b,
            value_lora_scale=value_scale,
            value_use_nora=value_nora,
        )
        return hidden_states, residual

    def forward(
        self,
        hidden_states: torch.Tensor,
        feed_forward_shift: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        layer_norm: nn.LayerNorm | None = None,
        inference_metadata: tuple[torch.Tensor, torch.Tensor, int, object] | None = None,
        use_unfused_projections: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ):
        if hidden_states.ndim == 3:
            return self._training_forward(
                hidden_states,
                feed_forward_shift,
                use_unfused_projections,
                cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
            )
        return self._inference_forward(hidden_states, residual, layer_norm, feed_forward_shift, inference_metadata)


class RwkvDecoderLayer(GradientCheckpointingLayer):
    """RWKV-7 block, called `Block` in RWKV-LM and `RWKV7Block` in FLA and hf_rwkv."""

    def __init__(self, config: RwkvConfig, layer_idx: int):
        super().__init__()
        self.linear_attn = RwkvAttention(config, layer_idx)
        self.mlp = RwkvFeedForward(config, layer_idx)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    @deprecate_kwarg("cache_params", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        v_first: torch.Tensor | None,
        attention_shift: torch.Tensor | None,
        wkv_state: object | None,
        feed_forward_shift: torch.Tensor | None,
        inference_metadata: tuple[torch.Tensor, torch.Tensor, int, object] | None,
        cache: RwkvCache | _RwkvGraphState | None = None,
        use_unfused_projections: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ):
        if hidden_states.ndim == 3:
            flash_rwkv2 = load_flash_rwkv2()
            attention_output, v_first, next_attention_shift, next_wkv_state = self.linear_attn(
                flash_rwkv2.infer_embedding_ln0_forward_varlen(
                    hidden_states,
                    self.input_layernorm.weight.to(hidden_states.dtype),
                    self.input_layernorm.bias.to(hidden_states.dtype),
                    eps=self.input_layernorm.eps,
                ),
                v_first,
                attention_shift,
                wkv_state,
                use_unfused_projections=use_unfused_projections,
                **kwargs,
            )
            hidden_states = hidden_states + attention_output
            feed_forward_output, next_feed_forward_shift = self.mlp(
                flash_rwkv2.infer_embedding_ln0_forward_varlen(
                    hidden_states,
                    self.post_attention_layernorm.weight.to(hidden_states.dtype),
                    self.post_attention_layernorm.bias.to(hidden_states.dtype),
                    eps=self.post_attention_layernorm.eps,
                ),
                feed_forward_shift,
                use_unfused_projections=use_unfused_projections,
                **kwargs,
            )
            hidden_states = hidden_states + feed_forward_output
            return hidden_states, v_first, next_attention_shift, next_wkv_state, next_feed_forward_shift

        attention_output, layer_input, v_first = self.linear_attn(
            hidden_states,
            v_first,
            attention_shift,
            wkv_state,
            residual=residual,
            layer_norm=self.input_layernorm,
            inference_metadata=inference_metadata,
            cache=cache,
        )
        hidden_states, residual = self.mlp(
            layer_input,
            feed_forward_shift,
            residual=attention_output,
            layer_norm=self.post_attention_layernorm,
            inference_metadata=inference_metadata,
        )
        return hidden_states, residual, v_first, None, None


class RwkvPreTrainedModel(PreTrainedModel):
    _keys_to_ignore_on_load_unexpected = [r"^mtp\."]
    config: RwkvConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["RwkvDecoderLayer"]
    _is_stateful = True
    _can_compile_fullgraph = False

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Embedding):
            init.uniform_(module.weight, -1e-4, 1e-4)
        elif hasattr(self, "lm_head") and module is self.lm_head:
            gain = (
                0.5 * math.sqrt(self.config.vocab_size / self.config.hidden_size)
                if self.config.vocab_size > self.config.hidden_size
                else 0.5
            )
            init.orthogonal_(module.weight, gain=gain)
        elif isinstance(module, RwkvAttention):
            ddd = torch.arange(module.hidden_size, device=module.x_r.device, dtype=torch.float32) / module.hidden_size
            channels = module.tmix_hidden_size
            position = torch.arange(channels, device=module.w0.device, dtype=torch.float32)
            linear = position / max(channels - 1, 1) - 0.5
            zigzag = (position.remainder(module.head_size) - (module.head_size - 1) / 2) / ((module.head_size - 1) / 2)
            zigzag = zigzag * zigzag.abs()
            ratio_0_to_1 = module.layer_idx / max(self.config.num_hidden_layers - 1, 1)
            ratio_1_to_almost0 = 1.0 - module.layer_idx / self.config.num_hidden_layers
            decay = -6 + 6 * (position / max(channels - 1, 1)).pow(1 + ratio_0_to_1**0.3)

            for parameter, exponent in (
                (module.x_r, 0.2),
                (module.x_w, 0.9),
                (module.x_k, 0.7),
                (module.x_v, 0.7),
                (module.x_a, 0.9),
                (module.x_g, 0.2),
            ):
                init.copy_(parameter, (1 - ddd.pow(exponent * ratio_1_to_almost0)).to(parameter.dtype))
            init.copy_(module.w0, (decay + 0.5 + zigzag * 2.5).to(module.w0.dtype))
            init.copy_(module.a0, (-0.19 + zigzag * 0.3 + linear * 0.4).to(module.a0.dtype))
            if module.layer_idx != 0:
                init.copy_(module.v0, (0.73 - linear * 0.4).to(module.v0.dtype))
            init.copy_(module.k_k, (0.71 - linear * 0.1).to(module.k_k.dtype))
            init.constant_(module.k_a, 1.02)
            init.constant_(module.r_k, -0.04)

            for parameter in (module.w1, module.a1, module.g1):
                init.zeros_(parameter)
            if module.layer_idx != 0:
                init.zeros_(module.v1)
            for parameter in (module.w2, module.a2, module.g2):
                init.orthogonal_(parameter, gain=0.1)
            if module.layer_idx != 0:
                init.orthogonal_(module.v2, gain=0.1)
            init.orthogonal_(module.r_proj.weight)
            init.orthogonal_(module.k_proj.weight, gain=0.1)
            init.orthogonal_(module.v_proj.weight)
            init.zeros_(module.o_proj.weight)
            init.constant_(
                module.g_norm.weight,
                ((module.layer_idx + 1) / self.config.num_hidden_layers) ** 0.7,
            )
            init.zeros_(module.g_norm.bias)
        elif isinstance(module, RwkvFeedForward):
            channels = self.config.hidden_size
            ddd = torch.arange(channels, device=module.x_k.device, dtype=torch.float32) / channels
            ratio = 1.0 - module.layer_idx / self.config.num_hidden_layers
            init.copy_(module.x_k, (1 - ddd.pow(ratio**4)).to(module.x_k.dtype))
            init.orthogonal_(module.key.weight)
            init.zeros_(module.value.weight)
        elif isinstance(module, nn.LayerNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)


class RwkvModel(RwkvPreTrainedModel):
    def __init__(self, config: RwkvConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embedding_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.layers = nn.ModuleList(
            [RwkvDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.gradient_checkpointing = False
        self.post_init()

    def _supports_fused_projections(self) -> bool:
        return all(
            flash_rwkv2_linear_spec(projection) is not None
            for layer in self.layers
            for projection in (
                layer.linear_attn.r_proj,
                layer.linear_attn.k_proj,
                layer.linear_attn.v_proj,
                layer.linear_attn.o_proj,
                layer.mlp.key,
                layer.mlp.value,
            )
        )

    def _forward_state_only(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.FloatTensor | None,
        cache: RwkvCache | _RwkvGraphState,
        output_hidden_states: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        batch_size, sequence_length = inputs_embeds.shape[:2]
        inputs_embeds = inputs_embeds.reshape(-1, self.config.hidden_size).contiguous()
        flash_rwkv2 = load_flash_rwkv2()
        hidden_states = flash_rwkv2.infer_embedding_ln0_forward_varlen(
            inputs_embeds,
            self.embedding_norm.weight,
            self.embedding_norm.bias,
            eps=self.config.layer_norm_epsilon,
        )
        residual = torch.zeros_like(hidden_states)
        inference_metadata = cache.recurrent_metadata(flash_rwkv2, batch_size, sequence_length, hidden_states.device)

        all_hidden_states = () if output_hidden_states else None
        if output_hidden_states:
            all_hidden_states += ((hidden_states + residual).view(batch_size, sequence_length, -1),)

        is_rwkv_cache = isinstance(cache, RwkvCache)
        v_first = None
        for layer_idx, decoder_layer in enumerate(self.layers):
            if is_rwkv_cache:
                attention_shift, wkv_state, feed_forward_shift = cache.layer_states(
                    layer_idx, hidden_states.view(batch_size, sequence_length, -1), training=False, materialize=False
                )
            else:
                attention_shift, wkv_state, feed_forward_shift = cache.layer_states(layer_idx)
            hidden_states, residual, v_first, _, _ = decoder_layer(
                hidden_states,
                residual,
                v_first,
                attention_shift,
                wkv_state,
                feed_forward_shift,
                inference_metadata,
                cache,
            )
            if is_rwkv_cache:
                cache.mark_layer_updated(layer_idx)

            if output_hidden_states:
                all_hidden_states += ((hidden_states + residual).view(batch_size, sequence_length, -1),)

        if is_rwkv_cache:
            cache.advance(sequence_length, batch_size, hidden_states.device)
        return hidden_states, residual, all_hidden_states

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache", raise_if_both_names=True)
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds.")
        cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
        if cu_seq_lens_q is not None:
            if cache is not None:
                raise ValueError("RWKV-7 packing cannot be used with cache.")
            use_cache = False
        inputs = input_ids if inputs_embeds is None else inputs_embeds
        if not inputs.is_cuda or not self.norm.weight.is_cuda:
            raise RuntimeError("RWKV-7 requires CUDA inputs and model weights.")
        use_unfused_projections = kwargs.pop("_use_unfused_projections", None)
        if use_unfused_projections is None:
            use_unfused_projections = not self._supports_fused_projections()
        kbit_training = use_unfused_projections and getattr(self.config, "quantization_config", None) is not None
        if not kbit_training and (
            self.norm.weight.dtype != torch.bfloat16
            or (inputs_embeds is not None and inputs_embeds.dtype != torch.bfloat16)
        ):
            raise TypeError("RWKV-7 requires bfloat16 model weights and input embeddings.")
        training_path = self.training or torch.is_grad_enabled()
        if use_cache is None:
            use_cache = cache is not None or (not training_path and self.config.use_cache)
        training_path = training_path or use_unfused_projections or cu_seq_lens_q is not None
        output_hidden_states = (
            self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        )
        _ = position_ids

        batch_size, sequence_length = inputs.shape[:2]
        if (
            not training_path
            and attention_mask is not None
            and (
                attention_mask.ndim != 2
                or attention_mask.shape[0] != batch_size
                or attention_mask.shape[1] < sequence_length
                or not torch.all(attention_mask != 0)
            )
        ):
            raise ValueError("RWKV-7 inference requires an unpadded batch.")

        if cache is not None:
            if not isinstance(cache, RwkvCache):
                raise TypeError(f"RWKV-7 accepts only RwkvCache, got {type(cache).__name__}.")
            cache_batch_size = cache.batch_size
            if cache_batch_size not in (-1, batch_size):
                raise ValueError(f"RWKV-7 cache batch size is {cache_batch_size}, but the input has {batch_size}.")
            state_dtype = torch.float16 if not training_path and self.config.wkv_mode == "fp16" else torch.float32
            if any(
                (state := layer._recurrent_states[0]) is not None and state.dtype != state_dtype
                for layer in cache.layers
            ):
                raise ValueError(f"RWKV-7 requires a WKV cache with dtype {state_dtype} for this forward.")
        # FlashRWKV2 inference is recurrent even when the caller does not want the
        # state returned, so use a temporary cache for that call.
        if cache is None and (use_cache or not training_path):
            cache = RwkvCache(self.config)

        flash_rwkv2 = load_flash_rwkv2()
        if training_path:
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            hidden_states = flash_rwkv2.infer_embedding_ln0_forward_varlen(
                inputs_embeds.to(torch.bfloat16),
                self.embedding_norm.weight.to(torch.bfloat16),
                self.embedding_norm.bias.to(torch.bfloat16),
                eps=self.config.layer_norm_epsilon,
            )
            all_hidden_states = () if output_hidden_states else None
            if output_hidden_states:
                all_hidden_states += (hidden_states.view(batch_size, sequence_length, -1),)

            v_first = None
            for layer_idx, decoder_layer in enumerate(self.layers):
                attention_shift = wkv_state = feed_forward_shift = None
                if cache is not None:
                    attention_shift, wkv_state, feed_forward_shift = cache.layer_states(layer_idx, hidden_states)

                hidden_states, v_first, next_attention_shift, next_wkv_state, next_feed_forward_shift = decoder_layer(
                    hidden_states,
                    None,
                    v_first,
                    attention_shift,
                    wkv_state,
                    feed_forward_shift,
                    None,
                    use_unfused_projections=use_unfused_projections,
                    cu_seq_lens_q=cu_seq_lens_q,
                )
                if cache is not None:
                    cache.update_layer(
                        layer_idx,
                        next_attention_shift,
                        next_wkv_state,
                        next_feed_forward_shift,
                        training=True,
                    )

                if output_hidden_states:
                    all_hidden_states += (hidden_states.view(batch_size, sequence_length, -1),)

            if cache is not None:
                cache.advance(sequence_length, batch_size, hidden_states.device)
            hidden_states = flash_rwkv2.infer_embedding_ln0_forward_varlen(
                hidden_states,
                self.norm.weight.to(hidden_states.dtype),
                self.norm.bias.to(hidden_states.dtype),
                eps=self.config.layer_norm_epsilon,
            )
        else:
            hidden_states, residual, all_hidden_states = self._forward_state_only(
                input_ids, inputs_embeds, cache, output_hidden_states
            )
            hidden_states = flash_rwkv2.infer_post_norm_output_forward_varlen(
                hidden_states,
                residual,
                self.norm.weight,
                self.norm.bias,
                eps=self.config.layer_norm_epsilon,
            ).view(batch_size, sequence_length, -1)
        if output_hidden_states:
            all_hidden_states = all_hidden_states[:-1] + (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache if use_cache else None,
            hidden_states=all_hidden_states,
        )


@auto_docstring
class RwkvForCausalLM(RwkvPreTrainedModel, RwkvGenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: RwkvConfig):
        super().__init__(config)
        self.generation_config.presence_penalty = 0.0
        self.generation_config.frequency_penalty = 0.0
        self.generation_config.penalty_decay = 0.996
        self.model = RwkvModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _project_lm_head(self, hidden_states: torch.Tensor, head_spec) -> torch.Tensor:
        if head_spec is None:
            hidden_states = hidden_states.to(self.model.norm.weight.dtype)
            return self.lm_head(hidden_states)
        weight, lora_a, lora_b, scale, use_nora = head_spec
        return load_flash_rwkv2().pretrain_head_linear_bf16(
            hidden_states.to(weight.dtype).contiguous(),
            weight,
            lora_a=lora_a,
            lora_b=lora_b,
            lora_scale=scale,
            use_nora=use_nora,
        )

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache", raise_if_both_names=True)
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        head_spec = flash_rwkv2_linear_spec(self.lm_head)
        if head_spec is not None and not self.model._supports_fused_projections():
            head_spec = None
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            _use_unfused_projections=head_spec is None,
            **kwargs,
        )
        selected = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        if selected.ndim == 2 and isinstance(logits_to_keep, torch.Tensor) and logits_to_keep.ndim == 0:
            selected = selected.unsqueeze(1)
        logits = self._project_lm_head(selected, head_spec)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
        )


__all__ = [
    "RwkvAttention",
    "RwkvCache",
    "RwkvDecoderLayer",
    "RwkvFeedForward",
    "RwkvForCausalLM",
    "RwkvModel",
    "RwkvPreTrainedModel",
]
