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
"""FlashRWKV2-backed RWKV-7S EAGLE-3 draft model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from ... import initialization as init
from ...integrations.flash_rwkv2 import flash_rwkv2_linear_spec, load_flash_rwkv2
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, can_return_tuple
from ..rwkv7s.modeling_rwkv7s import Rwkv7sAttention
from ..rwkv7s.modeling_rwkv7s_state import Rwkv7sCache, _compute_rosa_ids
from .configuration_rwkv7s_eagle3 import Rwkv7sEagle3Config


@auto_docstring
@dataclass
class Eagle3Rwkv7sModelOutputWithPast(BaseModelOutputWithPast):
    """
    feedback_hidden_state (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
        Unnormalized residual states to feed into the next draft step.
    """

    feedback_hidden_state: torch.Tensor | None = None


@auto_docstring
@dataclass
class Eagle3Rwkv7sCausalLMOutputWithPast(CausalLMOutputWithPast):
    """
    feedback_hidden_state (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
        Unnormalized residual states to feed into the next draft step.
    """

    feedback_hidden_state: torch.Tensor | None = None


@auto_docstring
@dataclass
class Eagle3DistillOutput(ModelOutput):
    """
    loss (`torch.Tensor`):
        Weighted forward KL loss over supervised draft steps.
    step_losses (`tuple[torch.Tensor, ...]`):
        Forward KL for each draft step with target positions.
    step_accuracies (`tuple[torch.Tensor, ...]`):
        Top-1 agreement with the teacher distribution at each supervised draft step.
    """

    loss: torch.Tensor | None = None
    step_losses: tuple[torch.Tensor, ...] | None = None
    step_accuracies: tuple[torch.Tensor, ...] | None = None


class Rwkv7sEagle3Attention(Rwkv7sAttention):
    pass


class Rwkv7sEagle3Cache(Rwkv7sCache):
    pass


class Rwkv7sEagle3FeedForward(nn.Module):
    def __init__(self, config: Rwkv7sEagle3Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.x_k = nn.Parameter(torch.empty(config.hidden_size))
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        rank = config.deep_embed_dim
        self.s_emb = nn.Embedding(config.vocab_size, rank * rank)
        self.s1 = nn.Parameter(torch.empty(config.hidden_size, rank))
        self.s2 = nn.Parameter(torch.zeros(rank, config.hidden_size))
        self.s0 = nn.Parameter(torch.ones(config.hidden_size))
        self.rosa_emb = nn.Embedding(config.vocab_size, config.rosa_dim)
        self.rosa_proj = nn.Linear(config.rosa_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        layer_norm: nn.LayerNorm,
        input_ids: torch.Tensor,
        rosa_ids: torch.Tensor,
        shift: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        inference_metadata=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flash_rwkv2 = load_flash_rwkv2()
        up_spec = flash_rwkv2_linear_spec(self.up_proj)
        down_spec = flash_rwkv2_linear_spec(self.down_proj)
        if up_spec is not None and down_spec is not None:
            up, up_a, up_b, up_scale, up_nora = up_spec
            down, down_a, down_b, down_scale, down_nora = down_spec
            projection_kwargs = {
                "key_lora_a": up_a,
                "key_lora_b": up_b,
                "key_lora_scale": up_scale,
                "key_use_nora": up_nora,
                "value_lora_a": down_a,
                "value_lora_b": down_b,
                "value_lora_scale": down_scale,
                "value_use_nora": down_nora,
            }

        if inference_metadata is None:
            residual = hidden_states + residual
            normed = flash_rwkv2.infer_embedding_ln0_forward_varlen(
                residual, layer_norm.weight, layer_norm.bias, eps=layer_norm.eps
            )
            if up_spec is not None and down_spec is not None:
                cmix = flash_rwkv2.pretrain_cmix_bf16(
                    normed, self.x_k, up, down.t(), initial_shift=shift, cu_seqlens=cu_seqlens, **projection_kwargs
                )
            else:
                mixed = flash_rwkv2.pretrain_cmix_tokenshift_bf16(
                    normed, self.x_k, initial_shift=shift, cu_seqlens=cu_seqlens
                )
                cmix = self.down_proj(self.up_proj(mixed).relu().square()).to(normed.dtype)
            epilogue = flash_rwkv2.pretrain_cmix_deepembed_rosa_bf16
        else:
            _, slots, max_seqlen, ticket = inference_metadata
            normed = torch.empty_like(hidden_states)
            residual, cmix = flash_rwkv2.infer_cmix_forward_varlen(
                hidden_states,
                residual,
                layer_norm.weight,
                layer_norm.bias,
                self.x_k,
                up,
                down,
                shift_state_pool=shift,
                cu_seqlens=cu_seqlens,
                state_indices=slots,
                max_seqlen=max_seqlen,
                eps=layer_norm.eps,
                validated_metadata=ticket,
                save_normalized=normed,
                **projection_kwargs,
            )
            epilogue = flash_rwkv2.infer_cmix_deepembed_rosa_forward_varlen
        return epilogue(
            cmix.contiguous(),
            normed=normed,
            input_ids=input_ids,
            s_emb=self.s_emb.weight,
            s1=self.s1,
            s2=self.s2,
            s0=self.s0,
            rosa_tokens=rosa_ids,
            rosa_emb=self.rosa_emb.weight,
            rosa_proj=self.rosa_proj.weight,
            residual=residual,
        ), normed


class Rwkv7sEagle3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Rwkv7sEagle3Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.linear_attn = Rwkv7sEagle3Attention(config, layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = Rwkv7sEagle3FeedForward(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        input_ids: torch.Tensor,
        rosa_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        states=(None, None, None),
        wkv_boundaries: list[torch.Tensor] | None = None,
        cache: Rwkv7sEagle3Cache | None = None,
        inference_metadata=None,
    ):
        tmix_shift, wkv_state, cmix_shift = states
        if inference_metadata is None:
            flash_rwkv2 = load_flash_rwkv2()
            ln = self.input_layernorm
            normed = flash_rwkv2.infer_embedding_ln0_forward_varlen(hidden_states, ln.weight, ln.bias, eps=ln.eps)
            attention = self.linear_attn
            use_unfused = any(
                flash_rwkv2_linear_spec(proj) is None
                for proj in (attention.r_proj, attention.k_proj, attention.v_proj, attention.o_proj)
            )
            output, v_first, _, next_wkv_state = attention._training_forward(
                normed.unsqueeze(0), v_first, tmix_shift, wkv_state, use_unfused, cu_seqlens, wkv_boundaries
            )
            residual, output = hidden_states, output.squeeze(0)
        else:
            output, residual, v_first = self.linear_attn(
                hidden_states,
                v_first,
                tmix_shift,
                wkv_state,
                residual=torch.zeros_like(hidden_states),
                layer_norm=self.input_layernorm,
                inference_metadata=inference_metadata,
                cache=cache,
            )
        hidden_states, cmix_normed = self.mlp(
            output,
            residual,
            self.post_attention_layernorm,
            input_ids,
            rosa_ids,
            cmix_shift,
            cu_seqlens,
            inference_metadata,
        )
        if inference_metadata is not None:
            return hidden_states, v_first, None
        return hidden_states, v_first, (normed, next_wkv_state, cmix_normed)


@auto_docstring
class Eagle3Rwkv7sPreTrainedModel(PreTrainedModel):
    config: Rwkv7sEagle3Config
    _no_split_modules = ["Rwkv7sEagle3DecoderLayer"]
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _is_stateful = True
    _can_compile_fullgraph = False

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Rwkv7sEagle3Attention):
            module._init_weights(self.config.num_hidden_layers)
        elif isinstance(module, Rwkv7sEagle3FeedForward):
            channels = self.config.hidden_size
            ddd = torch.arange(channels, device=module.x_k.device, dtype=torch.float32) / channels
            ratio = 1.0 - module.layer_idx / self.config.num_hidden_layers
            init.copy_(module.x_k, (1 - ddd.pow(ratio**4)).to(module.x_k.dtype))
            init.orthogonal_(module.up_proj.weight)
            init.zeros_(module.down_proj.weight)
            init.normal_(module.s_emb.weight, mean=0.0, std=0.02)
            init.normal_(module.s1, mean=0.0, std=0.02)
            init.zeros_(module.s2)
            init.ones_(module.s0)
            init.normal_(module.rosa_emb.weight, mean=0.0, std=0.02)
            init.zeros_(module.rosa_proj.weight)
        elif isinstance(module, Eagle3Rwkv7sForCausalLM):
            init.zeros_(module.d2t)
            init.copy_(
                module.t2d,
                torch.arange(self.config.vocab_size, device=module.t2d.device) < self.config.draft_vocab_size,
            )


@auto_docstring
class Eagle3Rwkv7sModel(Eagle3Rwkv7sPreTrainedModel):
    """RWKV-7S draft backbone conditioned on target features or previous draft feedback."""

    def __init__(self, config: Rwkv7sEagle3Config):
        super().__init__(config)
        hidden_size = config.hidden_size
        eps = config.layer_norm_epsilon
        n_aux = len(config.eagle_aux_hidden_state_layer_ids)
        self.embed_tokens = nn.Embedding(config.vocab_size, hidden_size)
        self.embedding_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.fc_norm = nn.ModuleList(nn.LayerNorm(config.target_hidden_size, eps=eps) for _ in range(n_aux))
        self.fc = nn.Linear(n_aux * config.target_hidden_size, hidden_size, bias=False)
        self.norm_e = nn.LayerNorm(hidden_size, eps=eps)
        self.norm_h = nn.LayerNorm(hidden_size, eps=eps)
        self.eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.layers = nn.ModuleList(Rwkv7sEagle3DecoderLayer(config, idx) for idx in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(hidden_size, eps=eps)
        self.post_init()

    def combine_hidden_states(self, aux_hidden_states: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """Normalize each target layer independently and project their concatenation."""
        if isinstance(aux_hidden_states, torch.Tensor):
            aux_hidden_states = aux_hidden_states.split(self.config.target_hidden_size, dim=-1)
        projected = [
            norm(hidden.to(norm.weight.dtype)) for norm, hidden in zip(self.fc_norm, aux_hidden_states, strict=True)
        ]
        return self.fc(torch.cat(projected, dim=-1))

    def _forward_layers(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        token_embeds: torch.Tensor,
        rosa_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        states=None,
        wkv_boundaries: list[torch.Tensor] | None = None,
        cache: Rwkv7sEagle3Cache | None = None,
        inference_metadata=None,
    ):
        hidden_states = hidden_states + self.eh_proj(
            torch.cat((self.norm_e(token_embeds), self.norm_h(hidden_states)), dim=-1)
        )
        v_first = None
        next_states = []
        for idx, layer in enumerate(self.layers):
            layer_states = (None, None, None) if states is None else states[idx]
            hidden_states, v_first, layer_state = layer(
                hidden_states,
                v_first,
                input_ids,
                rosa_ids,
                cu_seqlens,
                layer_states,
                wkv_boundaries,
                cache,
                inference_metadata,
            )
            next_states.append(layer_state)
        return hidden_states, next_states

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        cache: Rwkv7sEagle3Cache | None = None,
        use_cache: bool | None = None,
        rosa_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Eagle3Rwkv7sModelOutputWithPast:
        """
        hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
            Projected target features or the previous draft step's feedback.
        cache (`Cache`, *optional*):
            Token shifts, recurrent WKV state, and ROSA history from earlier tokens.
        rosa_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Precomputed ROSA successor IDs, with `-1` denoting no match.
        """
        batch_size, seq_len = input_ids.shape
        if use_cache is None:
            use_cache = cache is not None or self.config.use_cache
        training_path = (
            torch.is_grad_enabled()
            or self.training
            or any(
                flash_rwkv2_linear_spec(proj) is None
                for layer in self.layers
                for proj in (
                    layer.linear_attn.r_proj,
                    layer.linear_attn.k_proj,
                    layer.linear_attn.v_proj,
                    layer.linear_attn.o_proj,
                    layer.mlp.up_proj,
                    layer.mlp.down_proj,
                )
            )
        )
        if cache is None and (use_cache or not training_path):
            cache = Rwkv7sEagle3Cache(self.config)
        flash_rwkv2 = load_flash_rwkv2()
        if cache is not None:
            computed_rosa = cache.step_rosa(input_ids)
            if rosa_ids is None:
                rosa_ids = computed_rosa
        elif rosa_ids is None:
            rosa_ids = _compute_rosa_ids(input_ids)

        token_embeds = flash_rwkv2.infer_embedding_ln0_forward_varlen(
            self.embed_tokens(input_ids.reshape(-1)),
            self.embedding_norm.weight,
            self.embedding_norm.bias,
            eps=self.embedding_norm.eps,
        )
        cu = torch.arange(batch_size + 1, device=input_ids.device, dtype=torch.int32) * seq_len
        inference_metadata = None
        states = None
        if cache is not None:
            states = [
                cache._layer_states(idx, hidden_states, training=training_path, materialize=training_path)
                for idx in range(len(self.layers))
            ]
            if not training_path:
                inference_metadata = cache.recurrent_metadata(flash_rwkv2, batch_size, seq_len, input_ids.device)
                cu = inference_metadata[0]
        feedback, next_states = self._forward_layers(
            input_ids.reshape(-1),
            hidden_states.reshape(-1, self.config.hidden_size),
            token_embeds,
            rosa_ids.reshape(-1),
            cu,
            states,
            cache=cache,
            inference_metadata=inference_metadata,
        )
        if cache is not None:
            for idx, state in enumerate(next_states):
                if training_path:
                    tmix, wkv, cmix = state
                    cache.update_layer(
                        idx, tmix[seq_len - 1 :: seq_len], wkv, cmix[seq_len - 1 :: seq_len], training=True
                    )
                else:
                    cache.mark_layer_updated(idx)
            cache.advance(seq_len, batch_size, input_ids.device)
        feedback = feedback.view(batch_size, seq_len, -1)
        return Eagle3Rwkv7sModelOutputWithPast(
            last_hidden_state=self.norm(feedback), feedback_hidden_state=feedback, cache=cache if use_cache else None
        )


@auto_docstring
class Eagle3Rwkv7sForCausalLM(Eagle3Rwkv7sPreTrainedModel):
    """RWKV-7S draft LM with a target-vocabulary offset mapping."""

    _keys_to_ignore_on_load_missing = [r"^model\.embed_tokens\.weight$", r"^model\.embedding_norm\.(weight|bias)$"]

    def __init__(self, config: Rwkv7sEagle3Config):
        super().__init__(config)
        self.model = Eagle3Rwkv7sModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.draft_vocab_size, bias=False)
        self.d2t = nn.Buffer(torch.zeros(config.draft_vocab_size, dtype=torch.long))
        self.t2d = nn.Buffer(torch.arange(config.vocab_size) < config.draft_vocab_size)
        self.post_init()

    def set_draft_vocab(self, target_ids: torch.Tensor) -> None:  # trf-ignore: TRF033
        """Set the sorted target token IDs represented by the draft LM head."""
        if (
            target_ids.dtype != torch.int64
            or target_ids.shape != self.d2t.shape
            or target_ids[0] < 0
            or target_ids[-1] >= self.config.vocab_size
            or (target_ids[1:] <= target_ids[:-1]).any()
        ):
            raise ValueError("Expected sorted, unique int64 target IDs in range with length draft_vocab_size.")
        target_ids = target_ids.to(self.d2t.device)
        self.d2t.copy_(target_ids - torch.arange(self.d2t.numel(), device=self.d2t.device))
        self.t2d.zero_()
        self.t2d[target_ids] = True

    def target_vocab_ids(self) -> torch.Tensor:
        return torch.arange(self.d2t.numel(), device=self.d2t.device) + self.d2t

    def bind_target_embeddings(self, target_model: nn.Module) -> None:
        """Share the target token embedding and embedding norm by reference, freezing both."""
        self.model.embed_tokens = target_model.model.embed_tokens.requires_grad_(False)
        self.model.embedding_norm = target_model.model.embedding_norm.requires_grad_(False)

    def save_draft_pretrained(self, save_directory, **kwargs) -> None:
        """Save a draft checkpoint with the frozen target embedding modules omitted."""
        state_dict = self.state_dict()
        for name in ("model.embed_tokens.weight", "model.embedding_norm.weight", "model.embedding_norm.bias"):
            del state_dict[name]
        self.save_pretrained(save_directory, state_dict=state_dict, **kwargs)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        cache: Rwkv7sEagle3Cache | None = None,
        use_cache: bool | None = None,
        rosa_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Eagle3Rwkv7sCausalLMOutputWithPast:
        """
        hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
            Projected target features or the previous draft step's feedback.
        cache (`Cache`, *optional*):
            Token shifts, recurrent WKV state, and ROSA history from earlier tokens.
        rosa_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Precomputed ROSA successor IDs, with `-1` denoting no match.
        """
        outputs = self.model(
            input_ids, hidden_states, cache=cache, use_cache=use_cache, rosa_ids=rosa_ids, return_dict=True, **kwargs
        )
        return Eagle3Rwkv7sCausalLMOutputWithPast(
            logits=self.lm_head(outputs.last_hidden_state),
            feedback_hidden_state=outputs.feedback_hidden_state,
            cache=outputs.cache,
        )

    def forward_distill(
        self,
        input_ids: torch.LongTensor,
        aux_hidden_states: Sequence[torch.Tensor] | torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
        teacher_topk_logits: torch.Tensor | None = None,
        teacher_topk_indices: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        num_steps: int | None = None,
        temperature: float = 1.0,
        embedding_noise_std: float = 0.0,
        step_weights: Sequence[float] | None = None,
        cu_seq_lens_q: torch.Tensor | None = None,
    ) -> Eagle3DistillOutput:
        """Train on shifted teacher distributions using parallel one-token recurrent steps."""
        num_steps = self.config.num_speculative_tokens if num_steps is None else num_steps
        step_weights = tuple(0.8**step for step in range(num_steps)) if step_weights is None else step_weights
        if (
            num_steps < 1
            or len(step_weights) != num_steps
            or temperature <= 0
            or step_weights[0] <= 0
            or any(weight < 0 for weight in step_weights)
        ):
            raise ValueError(
                "Expected positive num_steps and temperature, a positive first step weight, and one nonnegative weight per remaining step."
            )
        has_topk = teacher_topk_logits is not None and teacher_topk_indices is not None
        if (teacher_logits is None) == (not has_topk) or (teacher_topk_logits is None) != (
            teacher_topk_indices is None
        ):
            raise ValueError("Provide teacher_logits or both teacher_topk_logits and teacher_topk_indices.")
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        if cu_seq_lens_q is None:
            cu = torch.arange(batch_size + 1, dtype=torch.int32, device=device) * seq_len
        else:
            cu = cu_seq_lens_q
        token_rows = torch.arange(input_ids.numel(), device=device)
        seq = torch.searchsorted(cu[1:], token_rows, right=True)
        token_rows = token_rows[token_rows > cu[seq]]
        if token_rows.numel() == 0:
            return Eagle3DistillOutput(
                loss=self.lm_head.weight.flatten()[0].float() * 0, step_losses=(), step_accuracies=()
            )

        packed_lengths = cu.diff() - 1
        packed_cu = nn.functional.pad(packed_lengths[packed_lengths > 0].cumsum(0, dtype=torch.int32), (1, 0))
        draft_ids = input_ids.reshape(-1)[token_rows]
        rosa_ids = _compute_rosa_ids(draft_ids, packed_cu)
        flash_rwkv2 = load_flash_rwkv2()
        token_embeds = flash_rwkv2.infer_embedding_ln0_forward_varlen(
            self.model.embed_tokens(draft_ids),
            self.model.embedding_norm.weight,
            self.model.embedding_norm.bias,
            eps=self.model.embedding_norm.eps,
        )
        if self.training and embedding_noise_std:
            token_embeds = token_embeds + torch.randn_like(token_embeds) * embedding_noise_std
        if isinstance(aux_hidden_states, torch.Tensor):
            aux_hidden_states = (aux_hidden_states,)
        aux = [hidden.detach().flatten(0, 1)[token_rows - 1] for hidden in aux_hidden_states]
        hidden = self.model.combine_hidden_states(aux if len(aux) > 1 else aux[0])

        positions = torch.arange(draft_ids.numel(), device=device)
        seq = torch.searchsorted(packed_cu[1:], positions, right=True)
        remaining = packed_cu[seq + 1] - positions - 1
        boundaries = [] if num_steps > 1 and (remaining > 1).any() else None
        feedback, layer_states = self.model._forward_layers(
            draft_ids, hidden, token_embeds, rosa_ids, packed_cu, wkv_boundaries=boundaries
        )

        target_ids = self.target_vocab_ids()
        if teacher_logits is not None:
            teacher_logits = teacher_logits.detach().flatten(0, 1)
        else:
            teacher_topk_logits = teacher_topk_logits.detach().flatten(0, 1)
            teacher_topk_indices = teacher_topk_indices.flatten(0, 1)
            target_to_draft_idx = target_ids.new_full((self.config.vocab_size,), -1)
            target_to_draft_idx[target_ids] = torch.arange(target_ids.numel(), device=device)
        mask = None if loss_mask is None else loss_mask.reshape(-1)
        step_losses, step_accuracies = [], []
        for step in range(num_steps):
            eligible = remaining > step
            if not eligible.any():
                break
            teacher_rows = token_rows[positions[eligible] + step]
            log_q = torch.log_softmax(self.lm_head(self.model.norm(feedback[eligible])).float() / temperature, dim=-1)
            weights = torch.ones_like(log_q[:, 0]) if mask is None else mask[teacher_rows + 1].float()
            if teacher_logits is not None:
                log_p = torch.log_softmax(
                    teacher_logits[teacher_rows[:, None], target_ids].float() / temperature, dim=-1
                )
                kl = (log_p.exp() * (log_p - log_q).masked_fill(log_p.isneginf(), 0)).sum(dim=-1)
                teacher_top1 = log_p.argmax(dim=-1)
            else:
                mapped = target_to_draft_idx[teacher_topk_indices[teacher_rows]]
                in_vocab = mapped >= 0
                topk = (teacher_topk_logits[teacher_rows].float() / temperature).masked_fill(~in_vocab, -torch.inf)
                valid = (in_vocab & topk.isfinite()).any(dim=-1)
                log_p = torch.log_softmax(topk.masked_fill(~valid[:, None], 0), dim=-1)
                gathered_q = log_q.gather(-1, mapped.clamp_min(0))
                kl = (
                    log_p.exp().masked_fill(~in_vocab, 0)
                    * (log_p - gathered_q).masked_fill(~in_vocab | log_p.isneginf(), 0)
                ).sum(-1)
                teacher_top1 = mapped.gather(-1, log_p.argmax(dim=-1, keepdim=True)).squeeze(-1)
                weights = weights * valid
            denominator = weights.sum().clamp_min(1)
            step_losses.append((kl * weights).sum() / denominator)
            step_accuracies.append(((log_q.argmax(dim=-1) == teacher_top1) * weights).sum() / denominator)

            if step + 1 == num_steps:
                break
            extend = remaining > step + 1
            if not extend.any():
                break
            if step == 0:
                state_rows = positions[extend] + seq[positions[extend]] + 1
                states = [
                    (tmix[extend], boundary[state_rows], cmix[extend])
                    for (tmix, _, cmix), boundary in zip(layer_states, boundaries, strict=True)
                ]
                del boundaries
            else:
                states = [(tmix[extend], wkv[extend], cmix[extend]) for tmix, wkv, cmix in layer_states]
            positions, remaining = positions[extend], remaining[extend]
            rows = positions + step + 1
            one_token_cu = torch.arange(rows.numel() + 1, dtype=torch.int32, device=device)
            feedback, layer_states = self.model._forward_layers(
                draft_ids[rows], feedback[extend], token_embeds[rows], rosa_ids[rows], one_token_cu, states
            )

        loss = self.lm_head.weight.flatten()[0].float() * 0
        if step_losses:
            weights = step_weights[: len(step_losses)]
            loss = sum(weight * step_loss for weight, step_loss in zip(weights, step_losses, strict=True)) / sum(
                weights
            )
        return Eagle3DistillOutput(loss=loss, step_losses=tuple(step_losses), step_accuracies=tuple(step_accuracies))


__all__ = [
    "Eagle3Rwkv7sForCausalLM",
    "Eagle3Rwkv7sModel",
    "Eagle3Rwkv7sPreTrainedModel",
]
