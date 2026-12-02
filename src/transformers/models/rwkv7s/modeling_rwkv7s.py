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
"""PyTorch RWKV-7S model backed exclusively by FlashRWKV2."""

import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache
from ...integrations import use_experts_implementation
from ...integrations.flash_rwkv2 import flash_rwkv2_fp8_linear_spec, flash_rwkv2_linear_spec, load_flash_rwkv2
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.deprecation import deprecate_kwarg
from .configuration_rwkv7s import Rwkv7sConfig
from .generation_rwkv7s import Rwkv7sGenerationMixin, compute_rwkv7s_rosa_ids
from .modeling_rwkv7s_state import Rwkv7sCache, _Rwkv7sGraphState


class Rwkv7sAttention(nn.Module):
    """TimeMix, called `RWKV_Tmix_x070` in RWKV-LM and `RWKV7Attention` in FLA and hf_rwkv."""

    def __init__(self, config: Rwkv7sConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_size = config.head_size
        self.num_heads = config.num_attention_heads

        self.x_r = nn.Parameter(torch.empty(config.hidden_size))
        self.x_w = nn.Parameter(torch.empty(config.hidden_size))
        self.x_k = nn.Parameter(torch.empty(config.hidden_size))
        self.x_v = nn.Parameter(torch.empty(config.hidden_size))
        self.x_a = nn.Parameter(torch.empty(config.hidden_size))
        self.x_g = nn.Parameter(torch.empty(config.hidden_size))

        self.w0 = nn.Parameter(torch.empty(config.hidden_size))
        self.w1 = nn.Parameter(torch.empty(config.hidden_size, config.decay_low_rank_dim))
        self.w2 = nn.Parameter(torch.empty(config.decay_low_rank_dim, config.hidden_size))
        self.a0 = nn.Parameter(torch.empty(config.hidden_size))
        self.a1 = nn.Parameter(torch.empty(config.hidden_size, config.a_low_rank_dim))
        self.a2 = nn.Parameter(torch.empty(config.a_low_rank_dim, config.hidden_size))
        if layer_idx != 0:
            self.v0 = nn.Parameter(torch.empty(config.hidden_size))
            self.v1 = nn.Parameter(torch.empty(config.hidden_size, config.v_low_rank_dim))
            self.v2 = nn.Parameter(torch.empty(config.v_low_rank_dim, config.hidden_size))
        self.g1 = nn.Parameter(torch.empty(config.hidden_size, config.gate_low_rank_dim))
        self.g2 = nn.Parameter(torch.empty(config.gate_low_rank_dim, config.hidden_size))

        self.k_k = nn.Parameter(torch.empty(config.hidden_size))
        self.k_a = nn.Parameter(torch.empty(config.hidden_size))
        self.r_k = nn.Parameter(torch.empty(config.num_attention_heads, config.head_size))

        self.r_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.g_norm = nn.GroupNorm(
            config.num_attention_heads,
            config.hidden_size,
            eps=config.group_norm_epsilon,
            affine=True,
        )

    def _init_weights(self, num_hidden_layers: int):
        channels = self.hidden_size
        position = torch.arange(channels, device=self.x_r.device, dtype=torch.float32)
        ddd = position / channels
        linear = position / max(channels - 1, 1) - 0.5
        zigzag = (position.remainder(self.head_size) - (self.head_size - 1) / 2) / ((self.head_size - 1) / 2)
        zigzag = zigzag * zigzag.abs()
        ratio_0_to_1 = self.layer_idx / max(num_hidden_layers - 1, 1)
        ratio_1_to_almost0 = 1.0 - self.layer_idx / num_hidden_layers
        decay = -6 + 6 * (position / max(channels - 1, 1)).pow(1 + ratio_0_to_1**0.3)

        for parameter, exponent in (
            (self.x_r, 0.2),
            (self.x_w, 0.9),
            (self.x_k, 0.7),
            (self.x_v, 0.7),
            (self.x_a, 0.9),
            (self.x_g, 0.2),
        ):
            init.copy_(parameter, (1 - ddd.pow(exponent * ratio_1_to_almost0)).to(parameter.dtype))
        init.copy_(self.w0, (decay + 0.5 + zigzag * 2.5).to(self.w0.dtype))
        init.copy_(self.a0, (-0.19 + zigzag * 0.3 + linear * 0.4).to(self.a0.dtype))
        if self.layer_idx != 0:
            init.copy_(self.v0, (0.73 - linear * 0.4).to(self.v0.dtype))
        init.copy_(self.k_k, (0.71 - linear * 0.1).to(self.k_k.dtype))
        init.constant_(self.k_a, 1.02)
        init.constant_(self.r_k, -0.04)

        for parameter in (self.w1, self.a1, self.g1):
            init.zeros_(parameter)
        if self.layer_idx != 0:
            init.zeros_(self.v1)
        for parameter in (self.w2, self.a2, self.g2):
            init.orthogonal_(parameter, gain=0.1)
        if self.layer_idx != 0:
            init.orthogonal_(self.v2, gain=0.1)
        init.orthogonal_(self.r_proj.weight)
        init.orthogonal_(self.k_proj.weight, gain=0.1)
        init.orthogonal_(self.v_proj.weight)
        init.zeros_(self.o_proj.weight)
        init.constant_(
            self.g_norm.weight,
            ((self.layer_idx + 1) / num_hidden_layers) ** 0.7,
        )
        init.zeros_(self.g_norm.bias)

    def _training_forward(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attention_shift: torch.Tensor | None,
        wkv_state: torch.Tensor | None,
        use_unfused_projections: bool,
        cu_seqlens: torch.Tensor | None,
        wkv_boundaries: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        flash_rwkv2 = load_flash_rwkv2()
        hidden_states = hidden_states.contiguous()
        shifts = flash_rwkv2.pretrain_tmix_tokenshift_bf16(
            hidden_states.squeeze(0) if cu_seqlens is not None else hidden_states,
            self.x_r.to(hidden_states.dtype),
            self.x_w.to(hidden_states.dtype),
            self.x_k.to(hidden_states.dtype),
            self.x_v.to(hidden_states.dtype),
            self.x_a.to(hidden_states.dtype),
            self.x_g.to(hidden_states.dtype),
            initial_shift=attention_shift.contiguous() if attention_shift is not None else None,
            cu_seqlens=cu_seqlens,
            return_final_state=attention_shift is not None,
        )
        if cu_seqlens is not None:
            shifts = tuple(shift.unsqueeze(0) for shift in shifts)
        xr, xw, xk, xv, xa, xg = shifts[:6]
        next_attention_shift = shifts[6] if attention_shift is not None else None

        if use_unfused_projections:
            dtype = hidden_states.dtype
            projection_dtype = self.w0.dtype
            receptance = self.r_proj(xr.to(projection_dtype)).to(dtype).contiguous()
            key = self.k_proj(xk.to(projection_dtype)).to(dtype).contiguous()
            value = self.v_proj(xv.to(projection_dtype)).to(dtype).contiguous()
            decay_logits, key, value, negative_direction, scaled_direction, gate, v_first = (
                flash_rwkv2.pretrain_tmix_wkv_prepare_from_kv_bf16(
                    key,
                    value,
                    xw.contiguous(),
                    xa.contiguous(),
                    xg.contiguous(),
                    self.w0.to(dtype).contiguous(),
                    self.w1.to(dtype),
                    self.w2.to(dtype),
                    self.a0.to(dtype).contiguous(),
                    self.a1.to(dtype),
                    self.a2.to(dtype),
                    self.g1.to(dtype),
                    self.g2.to(dtype),
                    self.k_k.to(dtype).contiguous(),
                    self.k_a.to(dtype).contiguous(),
                    x_v=xv.contiguous() if self.layer_idx != 0 else None,
                    v_first=v_first.contiguous() if self.layer_idx != 0 else None,
                    v0=self.v0.to(dtype).contiguous() if self.layer_idx != 0 else None,
                    v1=self.v1.to(dtype) if self.layer_idx != 0 else None,
                    v2=self.v2.to(dtype) if self.layer_idx != 0 else None,
                    head_size=self.head_size,
                )
            )
            o_weight, o_a, o_b, o_scale, o_nora = None, None, None, 1.0, False
        else:
            r_weight, r_a, r_b, r_scale, r_nora = flash_rwkv2_linear_spec(self.r_proj)
            k_weight, k_a, k_b, k_scale, k_nora = flash_rwkv2_linear_spec(self.k_proj)
            v_weight, v_a, v_b, v_scale, v_nora = flash_rwkv2_linear_spec(self.v_proj)
            o_weight, o_a, o_b, o_scale, o_nora = flash_rwkv2_linear_spec(self.o_proj)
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
        if wkv_boundaries is not None:
            with torch.no_grad():
                state = key.new_zeros(
                    (cu_seqlens.numel() - 1, self.num_heads, self.head_size, self.head_size), dtype=torch.float32
                )
                slots = torch.arange(state.shape[0], device=state.device, dtype=torch.int32)
                _, boundaries = flash_rwkv2.infer_tmix_wkv7_recurrent_fp32io16_forward_varlen(
                    None,
                    *recurrent_inputs[1:],
                    state=flash_rwkv2.prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor(state),
                    cu_seqlens=cu_seqlens,
                    state_indices=slots,
                    save=True,
                    checkpoint_interval=1,
                )
                wkv_boundaries.append(boundaries)
        recurrent_output = flash_rwkv2.pretrain_tmix_wkv7_recurrent_bf16(
            *recurrent_inputs,
            head_size=self.head_size,
            initial_state=wkv_state,
            cu_seqlens=cu_seqlens,
            return_final_state=wkv_state is not None,
        )
        next_wkv_state = None
        if wkv_state is not None:
            recurrent_output, next_wkv_state = recurrent_output
        if cu_seqlens is not None:
            recurrent_output = recurrent_output.view_as(hidden_states)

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
        cache,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flash_rwkv2 = load_flash_rwkv2()
        cu_seqlens, state_indices, max_seqlen, ticket = inference_metadata
        residual, xr, xw, xk, xv, xa, xg = flash_rwkv2.infer_tmix_postnorm_tokenshift_forward_varlen(
            hidden_states.contiguous(),
            residual.contiguous(),
            layer_norm.weight.contiguous(),
            layer_norm.bias.contiguous(),
            self.x_r,
            self.x_w,
            self.x_k,
            self.x_v,
            self.x_a,
            self.x_g,
            shift_state_pool=attention_shift,
            cu_seqlens=cu_seqlens,
            state_indices=state_indices,
            max_seqlen=max_seqlen,
            eps=self.config.layer_norm_epsilon,
            validated_metadata=ticket,
        )

        fp8_mode = "wfp8e4m3_abf16" if xr.shape[0] <= 32 else "wfp8e4m3_afp8e4m3"
        r_spec = flash_rwkv2_linear_spec(self.r_proj)
        if r_spec is not None:
            (r_w, r_a, r_b, r_s, r_n), (k_w, k_a, k_b, k_s, k_n), (v_w, v_a, v_b, v_s, v_n) = (
                r_spec,
                flash_rwkv2_linear_spec(self.k_proj),
                flash_rwkv2_linear_spec(self.v_proj),
            )
            prepare_fn, scale_kwargs = flash_rwkv2.infer_tmix_wkv_prepare_forward_varlen, {}
        else:
            (r_w, r_ws, r_a, r_b, r_s, r_n), (k_w, k_ws, k_a, k_b, k_s, k_n), (v_w, v_ws, v_a, v_b, v_s, v_n) = (
                flash_rwkv2_fp8_linear_spec(proj) for proj in (self.r_proj, self.k_proj, self.v_proj)
            )
            prepare_fn = getattr(flash_rwkv2, f"infer_tmix_wkv_prepare_{fp8_mode}_forward_varlen")
            scale_kwargs = {"receptance_weight_scale": r_ws, "key_weight_scale": k_ws, "value_weight_scale": v_ws}
        receptance, decay_logits, key, value, recurrent_a, recurrent_b, gate, v_first = prepare_fn(
            xr,
            xw,
            xk,
            xv,
            xa,
            xg,
            r_w,
            k_w,
            v_w,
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
            **scale_kwargs,
            v_first=v_first,
            receptance_lora_a=r_a,
            receptance_lora_b=r_b,
            receptance_lora_scale=r_s,
            receptance_use_nora=r_n,
            key_lora_a=k_a,
            key_lora_b=k_b,
            key_lora_scale=k_s,
            key_use_nora=k_n,
            value_lora_a=v_a,
            value_lora_b=v_b,
            value_lora_scale=v_s,
            value_use_nora=v_n,
            head_size=self.head_size,
            batch_size=state_indices.numel(),
            max_seqlen=max_seqlen,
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
            self.w0,
            inference_metadata,
        )
        o_spec = flash_rwkv2_linear_spec(self.o_proj)
        if o_spec is not None:
            o_weight, o_a, o_b, o_s, o_n = o_spec
            readout_fn, o_args = flash_rwkv2.infer_tmix_readout_forward_varlen, (o_weight,)
        else:
            o_weight, o_ws, o_a, o_b, o_s, o_n = flash_rwkv2_fp8_linear_spec(self.o_proj)
            readout_fn = getattr(flash_rwkv2, f"infer_tmix_readout_{fp8_mode}_forward_varlen")
            o_args = (o_weight, o_ws)
        output = readout_fn(
            recurrent_output.view(-1, self.hidden_size),
            receptance,
            key,
            value,
            self.r_k.flatten().contiguous(),
            self.g_norm.weight,
            self.g_norm.bias,
            gate,
            *o_args,
            output_lora_a=o_a,
            output_lora_b=o_b,
            output_lora_scale=o_s,
            output_use_nora=o_n,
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
        cache=None,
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


class Rwkv7sMLP(nn.Module):
    """Squared-ReLU shared expert MLP (`NemotronHMLP`)."""

    def __init__(self, config: Rwkv7sConfig):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.shared_expert_intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.shared_expert_intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN["relu2"]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.up_proj(hidden_states)))


class Rwkv7sTopkRouter(nn.Module):
    """Aux-loss-free sigmoid top-k router (`DeepseekV3TopkRouter` / `NemotronHTopkRouter`)."""

    def __init__(self, config: Rwkv7sConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states.float(), self.weight.float())
        scores = router_logits.sigmoid()
        topk_indices = torch.topk(scores + self.e_score_correction_bias.float(), k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


@use_experts_implementation(has_gate=False)
class Rwkv7sExperts(nn.Module):
    """Non-gated squared-ReLU (`relu2`) MoE experts stored as 3D tensors (`NemotronHExperts`)."""

    def __init__(self, config: Rwkv7sConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.up_proj = nn.Parameter(torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN["relu2"]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            current_hidden_states = F.linear(current_state, self.up_proj[expert_idx])
            current_hidden_states = self.act_fn(current_hidden_states)
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states.to(hidden_states.dtype)


class Rwkv7sFeedForward(nn.Module):
    """Token-shifted squared-ReLU MoE ChannelMix with `rwkv7a` DeepEmbed and per-layer token-level ROSA."""

    def __init__(self, config: Rwkv7sConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.x_k = nn.Parameter(torch.empty(config.hidden_size))
        self.gate = Rwkv7sTopkRouter(config)
        self.experts = Rwkv7sExperts(config)
        self.shared_experts = Rwkv7sMLP(config)
        rank = config.deep_embed_dim
        self.s_emb = nn.Embedding(config.vocab_size, rank * rank)
        self.s1 = nn.Parameter(torch.empty(config.hidden_size, rank))
        self.s2 = nn.Parameter(torch.empty(rank, config.hidden_size))
        self.s0 = nn.Parameter(torch.ones(config.hidden_size))
        self.rosa_emb = nn.Embedding(config.vocab_size, config.rosa_dim)
        self.rosa_proj = nn.Linear(config.rosa_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        feed_forward_shift: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        layer_norm: nn.LayerNorm | None = None,
        inference_metadata: tuple[torch.Tensor, torch.Tensor, int, object] | None = None,
        input_ids: torch.LongTensor | None = None,
        rosa_tokens: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        flash_rwkv2 = load_flash_rwkv2()
        if hidden_states.ndim == 3:
            cu_seqlens = kwargs.pop("cu_seq_lens_q", None)
            normed = hidden_states.contiguous()
            shifted = flash_rwkv2.pretrain_cmix_tokenshift_bf16(
                normed.squeeze(0) if cu_seqlens is not None else normed,
                self.x_k.to(normed.dtype).contiguous(),
                initial_shift=feed_forward_shift.contiguous() if feed_forward_shift is not None else None,
                cu_seqlens=cu_seqlens,
                return_final_state=feed_forward_shift is not None,
            )
            mixed, state_out = shifted if feed_forward_shift is not None else (shifted, None)
            normed_flat = normed.view(-1, normed.shape[-1])
            flat = mixed.reshape(-1, normed.shape[-1])
            _, topk_weights, topk_indices = self.gate(flat)
            epilogue_fn = flash_rwkv2.pretrain_cmix_deepembed_rosa_bf16
            epilogue_residual = None if residual is None else residual.contiguous().view(-1, normed.shape[-1])
        else:
            cu_seqlens, state_indices, max_seqlen, ticket = inference_metadata
            state_out, normed_flat, flat, topk_weights, topk_indices, _, _ = (
                flash_rwkv2.infer_cmix_postnorm_tokenshift_forward_varlen(
                    hidden_states.contiguous(),
                    residual.contiguous(),
                    layer_norm.weight.contiguous(),
                    layer_norm.bias.contiguous(),
                    self.x_k.contiguous(),
                    self.gate.weight.contiguous(),
                    self.gate.top_k,
                    shift_state_pool=feed_forward_shift,
                    cu_seqlens=cu_seqlens,
                    state_indices=state_indices,
                    e_score_correction_bias=self.gate.e_score_correction_bias.float().contiguous(),
                    routed_scaling_factor=self.gate.routed_scaling_factor,
                    norm_topk_prob=self.gate.norm_topk_prob,
                    max_seqlen=max_seqlen,
                    eps=self.config.layer_norm_epsilon,
                    validated_metadata=ticket,
                )
            )
            epilogue_fn = flash_rwkv2.infer_cmix_deepembed_rosa_forward_varlen
            epilogue_residual = None

        dtype = normed_flat.dtype
        routed_out = self.experts(flat, topk_indices, topk_weights).to(dtype).contiguous()
        shared_out = self.shared_experts(flat.to(self.x_k.dtype)).to(dtype).contiguous()
        epilogue_kwargs = {"residual": epilogue_residual}
        if input_ids is not None:
            epilogue_kwargs.update(
                normed=normed_flat,
                input_ids=input_ids.reshape(-1).contiguous(),
                s_emb=self.s_emb.weight.to(dtype).contiguous(),
                s1=self.s1.to(dtype).contiguous(),
                s2=self.s2.to(dtype).contiguous(),
                s0=self.s0.to(dtype).contiguous(),
            )
        if rosa_tokens is not None:
            epilogue_kwargs.update(
                rosa_tokens=rosa_tokens.contiguous(),
                rosa_emb=self.rosa_emb.weight.to(dtype).contiguous(),
                rosa_proj=self.rosa_proj.weight.to(dtype).contiguous(),
            )
        output = epilogue_fn(routed_out, shared_out, **epilogue_kwargs)
        return output.view_as(hidden_states), state_out


class Rwkv7sDecoderLayer(GradientCheckpointingLayer):
    """RWKV-7S block, called `Block` in RWKV-LM and `RWKV7Block` in FLA and hf_rwkv."""

    def __init__(self, config: Rwkv7sConfig, layer_idx: int):
        super().__init__()
        self.linear_attn = Rwkv7sAttention(config, layer_idx)
        self.mlp = Rwkv7sFeedForward(config, layer_idx)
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
        cache: Rwkv7sCache | _Rwkv7sGraphState | None = None,
        use_unfused_projections: bool = False,
        input_ids: torch.LongTensor | None = None,
        rosa_tokens: torch.LongTensor | None = None,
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
            hidden_states, next_feed_forward_shift = self.mlp(
                flash_rwkv2.infer_embedding_ln0_forward_varlen(
                    hidden_states,
                    self.post_attention_layernorm.weight.to(hidden_states.dtype),
                    self.post_attention_layernorm.bias.to(hidden_states.dtype),
                    eps=self.post_attention_layernorm.eps,
                ),
                feed_forward_shift,
                residual=hidden_states,
                input_ids=input_ids,
                rosa_tokens=rosa_tokens,
                **kwargs,
            )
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
            input_ids=input_ids,
            rosa_tokens=rosa_tokens,
        )
        return hidden_states, residual, v_first, None, None


@auto_docstring
@dataclass
class Rwkv7sModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    autodeco_hidden_state (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
        Normalized hidden states from the second-to-last decoder layer (or final layer if fewer than two layers).
    aux_hidden_states (`tuple[torch.Tensor, ...]`, *optional*):
        Unnormalized residual states of shape `(batch_size, sequence_length, hidden_size)` for the requested layers.
    """

    autodeco_hidden_state: torch.Tensor | None = None
    aux_hidden_states: tuple[torch.Tensor, ...] | None = None


@auto_docstring
@dataclass
class Rwkv7sCausalLMOutputWithPast(CausalLMOutputWithPast):
    r"""
    temp_logits (`torch.Tensor` of shape `(batch_size, sequence_length, 1)`, *optional*):
        Per-token AutoDeco temperature predictions in `(0, 2)`.
    top_p_logits (`torch.Tensor` of shape `(batch_size, sequence_length, 1)`, *optional*):
        Per-token AutoDeco top-p predictions in `(0, 1)`.
    aux_hidden_states (`tuple[torch.Tensor, ...]`, *optional*):
        Unnormalized residual states of shape `(batch_size, sequence_length, hidden_size)` for the requested layers.
    """

    temp_logits: torch.Tensor | None = None
    top_p_logits: torch.Tensor | None = None
    aux_hidden_states: tuple[torch.Tensor, ...] | None = None


class Rwkv7sAutoDeco(nn.Module):
    """AutoDeco dynamic temperature and top-p heads (`TempHead` + `TopPHead` in RWKV-AUTODECO)."""

    def __init__(self, hidden_size: int, intermediate_size: int = 64):
        super().__init__()
        self.temp_fc1 = nn.Linear(hidden_size, intermediate_size)
        self.temp_fc2 = nn.Linear(intermediate_size, 1)
        self.top_p_fc1 = nn.Linear(hidden_size + 5, intermediate_size)
        self.top_p_fc2 = nn.Linear(intermediate_size, 1)

    def forward(self, hidden_states: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = hidden_states.detach()
        temp_in = hidden.to(self.temp_fc1.weight.dtype)
        temp = torch.sigmoid(self.temp_fc2(F.relu(self.temp_fc1(temp_in)))) * 2

        probs = torch.softmax(logits.detach().float() / (temp.detach().float() + 1e-8), dim=-1)
        top_p_dtype = self.top_p_fc1.weight.dtype
        stats = torch.cat(
            (
                probs.max(dim=-1, keepdim=True).values,
                -(probs * torch.log(probs + 1e-8)).sum(dim=-1, keepdim=True),
                probs.var(dim=-1, keepdim=True),
                probs.topk(min(5, probs.size(-1)), dim=-1).values.sum(dim=-1, keepdim=True),
            ),
            dim=-1,
        ).to(top_p_dtype)
        top_p_in = torch.cat((hidden.to(top_p_dtype), temp.detach().to(top_p_dtype), stats), dim=-1)
        top_p = torch.sigmoid(self.top_p_fc2(F.relu(self.top_p_fc1(top_p_in))))
        return temp, top_p


@auto_docstring
class Rwkv7sPreTrainedModel(PreTrainedModel):
    _keys_to_ignore_on_load_unexpected = [r"^mtp\."]
    config: Rwkv7sConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Rwkv7sDecoderLayer"]
    _is_stateful = True
    _can_compile_fullgraph = False
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "mlp.gate.weight", "loop_gate"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Embedding):
            init.uniform_(module.weight, -1e-4, 1e-4)
            if module.padding_idx is not None:
                init.zeros_(module.weight[module.padding_idx])
        elif hasattr(self, "lm_head") and module is self.lm_head:
            gain = (
                0.5 * math.sqrt(self.config.vocab_size / self.config.hidden_size)
                if self.config.vocab_size > self.config.hidden_size
                else 0.5
            )
            init.orthogonal_(module.weight, gain=gain)
        elif isinstance(module, Rwkv7sAttention):
            module._init_weights(self.config.num_hidden_layers)
        elif isinstance(module, Rwkv7sFeedForward):
            channels = self.config.hidden_size
            ddd = torch.arange(channels, device=module.x_k.device, dtype=torch.float32) / channels
            ratio = 1.0 - module.layer_idx / self.config.num_hidden_layers
            init.copy_(module.x_k, (1 - ddd.pow(ratio**4)).to(module.x_k.dtype))
            init.orthogonal_(module.shared_experts.up_proj.weight)
            init.zeros_(module.shared_experts.down_proj.weight)
            init.normal_(module.s_emb.weight, mean=0.0, std=0.02)
            init.normal_(module.s1, mean=0.0, std=0.02)
            init.zeros_(module.s2)
            init.ones_(module.s0)
            init.normal_(module.rosa_emb.weight, mean=0.0, std=0.02)
            init.zeros_(module.rosa_proj.weight)
        elif isinstance(module, Rwkv7sTopkRouter):
            init.normal_(module.weight, mean=0.0, std=0.02)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, Rwkv7sExperts):
            init.normal_(module.up_proj, mean=0.0, std=0.02)
            init.normal_(module.down_proj, mean=0.0, std=0.02)
        elif isinstance(module, Rwkv7sModel):
            init.zeros_(module.loop_gate)
        elif isinstance(module, nn.LayerNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)


@auto_docstring
class Rwkv7sModel(Rwkv7sPreTrainedModel):
    def __init__(self, config: Rwkv7sConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embedding_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.loop_gate = nn.Parameter(torch.zeros(config.hidden_size, dtype=torch.float32))
        self.layers = nn.ModuleList(
            [Rwkv7sDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.gradient_checkpointing = False
        self.post_init()

    def _supports_fused_projections(self, *, training: bool = True) -> bool:
        spec_fns = (flash_rwkv2_linear_spec,) if training else (flash_rwkv2_linear_spec, flash_rwkv2_fp8_linear_spec)
        return all(
            any(
                all(
                    fn(p) is not None
                    for p in (layer.linear_attn.r_proj, layer.linear_attn.k_proj, layer.linear_attn.v_proj)
                )
                for fn in spec_fns
            )
            and any(fn(layer.linear_attn.o_proj) is not None for fn in spec_fns)
            for layer in self.layers
        )

    def _forward_state_only(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.FloatTensor | None,
        cache: Rwkv7sCache | _Rwkv7sGraphState,
        output_hidden_states: bool,
        return_autodeco_hidden: bool = False,
        rosa_ids: torch.LongTensor | None = None,
        aux_hidden_states: dict[int, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        if inputs_embeds is None:
            batch_size, sequence_length = input_ids.shape
        else:
            batch_size, sequence_length = inputs_embeds.shape[:2]

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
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
        if isinstance(cache, _Rwkv7sGraphState) and input_ids is not None:
            cu, slots, length, ticket = inference_metadata
            rosa_ids = flash_rwkv2.infer_cmix_rosa_forward_varlen(
                input_ids.reshape(-1),
                state=cache.rosa_state,
                cu_seqlens=cu,
                state_indices=slots,
                max_seqlen=length,
                validated_metadata=ticket,
            )
        rosa_tokens = None if rosa_ids is None else rosa_ids.reshape(-1)

        all_hidden_states = () if output_hidden_states else None
        if output_hidden_states:
            all_hidden_states += ((hidden_states + residual).view(batch_size, sequence_length, -1),)

        second_last_idx = len(self.layers) - 2
        autodeco_hidden = None
        v_first = None
        loop_start, loop_end = self.config.loop_layer_index_start, self.config.loop_layer_index_end
        loop_mid = (loop_start + loop_end) // 2
        for layer_idx, decoder_layer in enumerate(self.layers):
            state_reference = hidden_states.view(batch_size, sequence_length, -1)
            if isinstance(cache, Rwkv7sCache):
                attention_shift, wkv_state, feed_forward_shift = cache._layer_states(
                    layer_idx, state_reference, training=False, materialize=False
                )
            else:
                attention_shift, wkv_state, feed_forward_shift = cache.layer_states(layer_idx, state_reference)
            hidden_states, residual, v_first, _, _ = decoder_layer(
                hidden_states,
                residual,
                v_first,
                attention_shift,
                wkv_state,
                feed_forward_shift,
                inference_metadata,
                cache,
                input_ids=input_ids,
                rosa_tokens=rosa_tokens,
            )
            if isinstance(cache, Rwkv7sCache):
                cache.mark_layer_updated(layer_idx)
            if return_autodeco_hidden and layer_idx == second_last_idx:
                autodeco_hidden = flash_rwkv2.infer_post_norm_output_forward_varlen(
                    hidden_states,
                    residual,
                    self.norm.weight,
                    self.norm.bias,
                    eps=self.config.layer_norm_epsilon,
                )

            if output_hidden_states:
                all_hidden_states += ((hidden_states + residual).view(batch_size, sequence_length, -1),)

            if aux_hidden_states is not None and layer_idx in aux_hidden_states:
                aux_hidden_states[layer_idx] = (hidden_states + residual).view(batch_size, sequence_length, -1)

            if layer_idx == loop_start - 1:
                prelude_hidden, prelude_residual = hidden_states, residual
            elif layer_idx == loop_mid - 1:
                delta = (hidden_states.float() + residual.float()) - (
                    prelude_hidden.float() + prelude_residual.float()
                )
                hidden_states = prelude_hidden + (delta * self.loop_gate.float()).to(prelude_hidden.dtype)
                residual = prelude_residual

        if isinstance(cache, Rwkv7sCache):
            cache.advance(sequence_length, batch_size, hidden_states.device)
        return hidden_states, residual, all_hidden_states, autodeco_hidden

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
        rosa_ids: torch.LongTensor | None = None,
        aux_hidden_state_layer_ids: Sequence[int] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Rwkv7sModelOutputWithPast:
        r"""
        rosa_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Precomputed token-level ROSA successor IDs (`-1` when unmatched), e.g. produced asynchronously by CPU
            DataLoader workers via `compute_rwkv7s_rosa_ids`. Computed automatically from `input_ids` when omitted.
        aux_hidden_state_layer_ids (`Sequence[int]`, *optional*):
            Zero-indexed layers whose unnormalized block outputs are returned in the requested order.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds.")
        cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
        if cu_seq_lens_q is not None:
            if cache is not None:
                raise ValueError("RWKV-7S packing cannot be used with cache.")
            use_cache = False
        inputs = input_ids if inputs_embeds is None else inputs_embeds
        if not inputs.is_cuda or not self.norm.weight.is_cuda:
            raise RuntimeError("RWKV-7S requires CUDA inputs and model weights.")
        training_path = self.training or torch.is_grad_enabled()
        use_unfused_projections = kwargs.pop("_use_unfused_projections", None)
        if use_unfused_projections is None:
            use_unfused_projections = not self._supports_fused_projections(training=training_path)
        kbit_training = use_unfused_projections and getattr(self.config, "quantization_config", None) is not None
        if not kbit_training and (
            self.norm.weight.dtype != torch.bfloat16
            or (inputs_embeds is not None and inputs_embeds.dtype != torch.bfloat16)
        ):
            raise TypeError("RWKV-7S requires bfloat16 model weights and input embeddings.")
        if use_cache is None:
            use_cache = cache is not None or (not training_path and self.config.use_cache)
        training_path = training_path or use_unfused_projections or cu_seq_lens_q is not None
        output_hidden_states = kwargs.pop("output_hidden_states", None)
        output_hidden_states = (
            self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        )

        aux_hidden_states = None
        if aux_hidden_state_layer_ids is not None:
            if any(not 0 <= idx < len(self.layers) for idx in aux_hidden_state_layer_ids):
                raise ValueError("Auxiliary hidden state layer IDs must be within the decoder layer range.")
            aux_hidden_states = dict.fromkeys(aux_hidden_state_layer_ids)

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
            raise ValueError("RWKV-7S inference requires an unpadded batch.")

        if cache is not None:
            if not isinstance(cache, Rwkv7sCache):
                raise TypeError(f"RWKV-7S accepts only Rwkv7sCache, got {type(cache).__name__}.")
            cache_batch_size = cache.batch_size
            if cache_batch_size not in (-1, batch_size):
                raise ValueError(f"RWKV-7S cache batch size is {cache_batch_size}, but the input has {batch_size}.")
            state_dtype = torch.float16 if not training_path and self.config.wkv_mode == "fp16" else torch.float32
            if any(
                (state := layer._recurrent_states[0]) is not None and state.dtype != state_dtype
                for layer in cache.layers
            ):
                raise ValueError(f"RWKV-7S requires a WKV cache with dtype {state_dtype} for this forward.")
        # FlashRWKV2 inference is recurrent even when the caller does not want the
        # state returned, so use a temporary cache for that call.
        if cache is None and (use_cache or not training_path):
            cache = Rwkv7sCache(self.config)

        if rosa_ids is not None:
            if cache is not None and input_ids is not None:
                cache.step_rosa(input_ids)
            rosa_ids = rosa_ids.to(device=inputs.device)
        elif input_ids is not None:
            rosa_ids = (
                cache.step_rosa(input_ids)
                if cache is not None
                else compute_rwkv7s_rosa_ids(input_ids, cu_seqlens=cu_seq_lens_q)
            )

        flash_rwkv2 = load_flash_rwkv2()
        autodeco_hidden = None
        if training_path:
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            hidden_states = flash_rwkv2.infer_embedding_ln0_forward_varlen(
                inputs_embeds.to(torch.bfloat16),
                self.embedding_norm.weight.to(torch.bfloat16),
                self.embedding_norm.bias.to(torch.bfloat16),
                eps=self.config.layer_norm_epsilon,
            )
            rosa_tokens = None if rosa_ids is None else rosa_ids.reshape(-1)
            all_hidden_states = () if output_hidden_states else None
            if output_hidden_states:
                all_hidden_states += (hidden_states.view(batch_size, sequence_length, -1),)

            second_last_idx = len(self.layers) - 2
            prev_hidden_states = None
            v_first = None
            loop_start, loop_end = self.config.loop_layer_index_start, self.config.loop_layer_index_end
            loop_mid = (loop_start + loop_end) // 2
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
                    input_ids=input_ids,
                    rosa_tokens=rosa_tokens,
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
                if layer_idx == second_last_idx:
                    prev_hidden_states = hidden_states

                if output_hidden_states:
                    all_hidden_states += (hidden_states.view(batch_size, sequence_length, -1),)

                if aux_hidden_states is not None and layer_idx in aux_hidden_states:
                    aux_hidden_states[layer_idx] = hidden_states.view(batch_size, sequence_length, -1)

                if layer_idx == loop_start - 1:
                    prelude_hidden = hidden_states
                elif layer_idx == loop_mid - 1:
                    delta = hidden_states.float() - prelude_hidden.float()
                    hidden_states = prelude_hidden + (delta * self.loop_gate.float()).to(prelude_hidden.dtype)

            if cache is not None:
                cache.advance(sequence_length, batch_size, hidden_states.device)
            hidden_states = flash_rwkv2.infer_embedding_ln0_forward_varlen(
                hidden_states,
                self.norm.weight.to(hidden_states.dtype),
                self.norm.bias.to(hidden_states.dtype),
                eps=self.config.layer_norm_epsilon,
            )
            if prev_hidden_states is not None:
                autodeco_hidden = flash_rwkv2.infer_embedding_ln0_forward_varlen(
                    prev_hidden_states,
                    self.norm.weight.to(prev_hidden_states.dtype),
                    self.norm.bias.to(prev_hidden_states.dtype),
                    eps=self.config.layer_norm_epsilon,
                )
            else:
                autodeco_hidden = hidden_states
        else:
            hidden_states, residual, all_hidden_states, autodeco_hidden = self._forward_state_only(
                input_ids,
                inputs_embeds,
                cache,
                output_hidden_states,
                return_autodeco_hidden=True,
                rosa_ids=rosa_ids,
                aux_hidden_states=aux_hidden_states,
            )
            hidden_states = flash_rwkv2.infer_post_norm_output_forward_varlen(
                hidden_states,
                residual,
                self.norm.weight,
                self.norm.bias,
                eps=self.config.layer_norm_epsilon,
            ).view(batch_size, sequence_length, -1)
            autodeco_hidden = (
                autodeco_hidden.view(batch_size, sequence_length, -1) if autodeco_hidden is not None else hidden_states
            )
        if output_hidden_states:
            all_hidden_states = all_hidden_states[:-1] + (hidden_states,)

        return Rwkv7sModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache if use_cache else None,
            hidden_states=all_hidden_states,
            autodeco_hidden_state=autodeco_hidden,
            aux_hidden_states=(
                None
                if aux_hidden_states is None
                else tuple(aux_hidden_states[idx] for idx in aux_hidden_state_layer_ids)
            ),
        )


@auto_docstring
class Rwkv7sForCausalLM(Rwkv7sPreTrainedModel, Rwkv7sGenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: Rwkv7sConfig):
        super().__init__(config)
        self.generation_config.presence_penalty = 0.0
        self.generation_config.frequency_penalty = 0.0
        self.generation_config.penalty_decay = 0.996
        self.generation_config.use_autodeco = True
        self.model = Rwkv7sModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.autodeco = Rwkv7sAutoDeco(config.hidden_size)
        self.post_init()

    def _project_lm_head(self, hidden_states: torch.Tensor, head_spec, use_unfused_projections: bool) -> torch.Tensor:
        if use_unfused_projections:
            return self.lm_head(hidden_states.to(self.model.norm.weight.dtype))
        weight, lora_a, lora_b, scale, use_nora = head_spec
        return load_flash_rwkv2().pretrain_head_linear_bf16(
            hidden_states.contiguous(), weight, lora_a=lora_a, lora_b=lora_b, lora_scale=scale, use_nora=use_nora
        )

    def _autodeco_loss(
        self,
        logits: torch.Tensor,
        temp_logits: torch.Tensor,
        top_p_logits: torch.Tensor,
        labels: torch.Tensor,
        shift_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        targets = shift_labels if shift_labels is not None else F.pad(labels, (0, 1), value=-100)[..., 1:]
        targets = targets.to(logits.device)
        unscaled = logits.detach().float()
        temp = temp_logits.float().clamp_min(1e-2)
        top_p = top_p_logits.float()

        valid = targets != -100
        with torch.no_grad():
            base_probs = torch.softmax(unscaled, dim=-1)
            if self.training:
                correct = base_probs.argmax(dim=-1) == targets.clamp_min(0)
                valid = valid & ~((torch.rand_like(targets, dtype=torch.float32) < 0.6) & correct)
        if not valid.any():
            return temp.sum() * 0.0 + top_p.sum() * 0.0

        scaled = (unscaled / temp)[valid]
        top_p_v = top_p[valid]
        y = targets[valid]
        weights = base_probs[valid].gather(1, y.unsqueeze(-1)).squeeze(-1)

        temp_loss = (F.cross_entropy(scaled, y, reduction="none") * weights).mean()
        probs = torch.softmax(scaled, dim=-1)
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        cum_probs = sorted_probs.cumsum(dim=-1)

        decay = torch.exp(-30.0 * F.relu(cum_probs - top_p_v))
        masked = probs * torch.zeros_like(probs).scatter_(-1, sorted_idx, decay)
        log_probs = torch.log(masked / (masked.sum(dim=-1, keepdim=True) + 1e-9) + 1e-9)
        top_p_soft = (F.nll_loss(log_probs, y, reduction="none") * weights).mean()

        rank = (sorted_idx == y.unsqueeze(-1)).float().argmax(dim=-1)
        err = top_p_v.squeeze(-1) - cum_probs.gather(-1, rank.unsqueeze(-1)).squeeze(-1).detach()
        top_p_mse = torch.where(err < 0, 2.0 * err.pow(2), err.pow(2)).mean()
        return temp_loss + top_p_soft + top_p_mse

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
        train_autodeco: bool | None = None,
        rosa_ids: torch.LongTensor | None = None,
        aux_hidden_state_layer_ids: Sequence[int] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Rwkv7sCausalLMOutputWithPast:
        r"""
        train_autodeco (`bool`, *optional*):
            When `True`, runs the backbone and LM head without gradients and computes the AutoDeco loss when `labels`
            are provided. Defaults to `config.train_autodeco`.
        rosa_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Precomputed token-level ROSA successor IDs (`-1` when unmatched). Computed automatically when omitted.
        aux_hidden_state_layer_ids (`Sequence[int]`, *optional*):
            Zero-indexed layers whose unnormalized block outputs are returned in the requested order.
        """
        if train_autodeco is None:
            train_autodeco = self.config.train_autodeco
        head_spec = flash_rwkv2_linear_spec(self.lm_head)
        for_training = self.training or torch.is_grad_enabled()
        use_unfused_projections = head_spec is None or not self.model._supports_fused_projections(
            training=for_training
        )
        with torch.no_grad() if train_autodeco else nullcontext():
            outputs: Rwkv7sModelOutputWithPast = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                rosa_ids=rosa_ids,
                aux_hidden_state_layer_ids=aux_hidden_state_layer_ids,
                _use_unfused_projections=use_unfused_projections,
                **kwargs,
            )
            selected = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
            unsqueeze_scalar = (
                selected.ndim == 2 and isinstance(logits_to_keep, torch.Tensor) and logits_to_keep.ndim == 0
            )
            if unsqueeze_scalar:
                selected = selected.unsqueeze(1)
            logits = self._project_lm_head(selected, head_spec, use_unfused_projections)

        autodeco_hidden = slice_logits_to_keep(outputs.autodeco_hidden_state, logits_to_keep)
        if unsqueeze_scalar:
            autodeco_hidden = autodeco_hidden.unsqueeze(1)
        temp_logits, top_p_logits = self.autodeco(autodeco_hidden, logits)

        loss = None
        if labels is not None:
            if train_autodeco:
                loss = self._autodeco_loss(logits, temp_logits, top_p_logits, labels, kwargs.get("shift_labels"))
            else:
                loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return Rwkv7sCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            temp_logits=temp_logits,
            top_p_logits=top_p_logits,
            aux_hidden_states=outputs.aux_hidden_states,
        )


__all__ = [
    "Rwkv7sAttention",
    "Rwkv7sAutoDeco",
    "Rwkv7sCache",
    "Rwkv7sCausalLMOutputWithPast",
    "Rwkv7sDecoderLayer",
    "Rwkv7sExperts",
    "Rwkv7sFeedForward",
    "Rwkv7sForCausalLM",
    "Rwkv7sMLP",
    "Rwkv7sModel",
    "Rwkv7sModelOutputWithPast",
    "Rwkv7sPreTrainedModel",
    "Rwkv7sTopkRouter",
    "compute_rwkv7s_rosa_ids",
]
