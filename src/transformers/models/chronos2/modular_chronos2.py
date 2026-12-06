# Copyright 2026 The HuggingFace Inc. team.
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Amazon's chronos-forecasting Chronos-2 implementation.

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ... import initialization as init
from ...activations import ACT2FN
from ...modeling_utils import PreTrainedModel
from ...utils import ModelOutput, auto_docstring, can_return_tuple
from ...utils.generic import maybe_autocast
from ..llama.modeling_llama import rotate_half
from ..t5.modeling_t5 import T5LayerNorm
from .configuration_chronos2 import Chronos2Config


@dataclass
class Chronos2Output(ModelOutput):
    """
    loss (`torch.FloatTensor`, *optional*):
        Quantile loss when future targets are provided.
    quantile_preds (`torch.FloatTensor` of shape `(batch_size, num_quantiles, forecast_length)`):
        Forecasts on the original scale, ordered by the configured quantile levels.
    enc_time_self_attn_weights (`tuple[torch.FloatTensor]`, *optional*):
        Temporal attention weights with shape `(batch_size, num_heads, num_patches, num_patches)` per layer.
    enc_group_self_attn_weights (`tuple[torch.FloatTensor]`, *optional*):
        Group attention weights with shape `(num_patches, num_heads, batch_size, batch_size)` per layer.
    """

    loss: torch.FloatTensor | None = None
    quantile_preds: torch.FloatTensor | None = None
    enc_time_self_attn_weights: tuple[torch.FloatTensor, ...] | None = None
    enc_group_self_attn_weights: tuple[torch.FloatTensor, ...] | None = None


class Chronos2LayerNorm(T5LayerNorm):
    pass


class Chronos2RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rope_type = "default"
        inv_freq, _ = self.compute_default_rope_parameters(config)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(config, device=None):
        indices = torch.arange(0, config.d_kv, 2, dtype=torch.float32, device=device)
        return config.rope_theta ** (-indices / config.d_kv), 1.0

    @torch.no_grad()
    def forward(self, hidden_states):
        positions = torch.arange(hidden_states.shape[1], device=hidden_states.device, dtype=torch.float32)
        with maybe_autocast(device_type=hidden_states.device.type, enabled=False):
            frequencies = positions[:, None] * self.inv_freq.float()
            embedding = torch.cat((frequencies, frequencies), dim=-1)
        return embedding.cos().to(hidden_states.dtype), embedding.sin().to(hidden_states.dtype)


class Chronos2Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dropout = config.dropout_rate
        inner_dim = config.num_heads * config.d_kv
        self.q = nn.Linear(config.d_model, inner_dim, bias=False)
        self.k = nn.Linear(config.d_model, inner_dim, bias=False)
        self.v = nn.Linear(config.d_model, inner_dim, bias=False)
        self.o = nn.Linear(inner_dim, config.d_model, bias=False)

    def forward(self, hidden_states, attention_mask, position_embeddings, output_attentions):
        shape = (*hidden_states.shape[:-1], self.config.num_heads, self.config.d_kv)
        query = self.q(hidden_states).view(shape).transpose(1, 2)
        key = self.k(hidden_states).view(shape).transpose(1, 2)
        value = self.v(hidden_states).view(shape).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = (embedding.to(query.dtype) for embedding in position_embeddings)
            query = query * cos + rotate_half(query) * sin
            key = key * cos + rotate_half(key) * sin

        dropout = self.dropout if self.training else 0.0
        weights = None
        # Chronos-2 uses unscaled dot-product attention, as in T5.
        if self.config._attn_implementation == "sdpa" and not output_attentions:
            output = F.scaled_dot_product_attention(query, key, value, attention_mask, dropout, scale=1.0)
        else:
            scores = (query @ key.transpose(-1, -2)).masked_fill(~attention_mask, torch.finfo(query.dtype).min)
            weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype).masked_fill(~attention_mask, 0.0)
            weights = F.dropout(weights, p=dropout, training=self.training)
            output = weights @ value

        output = self.o(output.transpose(1, 2).flatten(-2))
        return output, weights if output_attentions else None


class Chronos2SelfAttention(nn.Module):
    def __init__(self, config, across_series=False):
        super().__init__()
        self.across_series = across_series
        self.self_attention = Chronos2Attention(config)
        self.layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states, attention_mask, position_embeddings, output_attentions):
        if self.across_series:
            hidden_states = hidden_states.transpose(0, 1)
        output, weights = self.self_attention(
            self.layer_norm(hidden_states), attention_mask, position_embeddings, output_attentions
        )
        hidden_states = hidden_states + self.dropout(output)
        if self.across_series:
            hidden_states = hidden_states.transpose(0, 1)
        return hidden_states, weights


class Chronos2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.wi = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.wo = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.act = ACT2FN[config.feed_forward_proj]
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states):
        return self.wo(self.dropout(self.act(self.wi(hidden_states))))


class Chronos2FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp = Chronos2MLP(config)
        self.layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states):
        return hidden_states + self.dropout(self.mlp(self.layer_norm(hidden_states)))


class Chronos2EncoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList(
            [
                Chronos2SelfAttention(config),
                Chronos2SelfAttention(config, across_series=True),
                Chronos2FeedForward(config),
            ]
        )

    def forward(self, hidden_states, time_mask, group_mask, position_embeddings, output_attentions):
        hidden_states, time_weights = self.layer[0](hidden_states, time_mask, position_embeddings, output_attentions)
        hidden_states, group_weights = self.layer[1](hidden_states, group_mask, None, output_attentions)
        return self.layer[2](hidden_states), time_weights, group_weights


class Chronos2Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.block = nn.ModuleList(Chronos2EncoderBlock(config) for _ in range(config.num_layers))
        self.final_layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.rotary_emb = Chronos2RotaryEmbedding(config)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, inputs_embeds, attention_mask, group_ids, output_attentions):
        time_mask = attention_mask[:, None, None, :]
        same_group = group_ids[:, None] == group_ids[None, :]
        group_mask = same_group[None, None, :, :] & attention_mask.T[:, None, None, :]
        position_embeddings = self.rotary_emb(inputs_embeds)
        hidden_states = self.dropout(inputs_embeds)
        time_attentions = group_attentions = None
        if output_attentions:
            time_attentions, group_attentions = [], []
        for block in self.block:
            hidden_states, time_weights, group_weights = block(
                hidden_states, time_mask, group_mask, position_embeddings, output_attentions
            )
            if output_attentions:
                time_attentions.append(time_weights)
                group_attentions.append(group_weights)
        hidden_states = self.dropout(self.final_layer_norm(hidden_states))
        if output_attentions:
            return hidden_states, tuple(time_attentions), tuple(group_attentions)
        return hidden_states, None, None


class Chronos2ResidualBlock(nn.Module):
    def __init__(self, config, input_dim, output_dim):
        super().__init__()
        self.hidden_layer = nn.Linear(input_dim, config.d_ff)
        self.output_layer = nn.Linear(config.d_ff, output_dim)
        self.residual_layer = nn.Linear(input_dim, output_dim)
        self.act = ACT2FN[config.feed_forward_proj]
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, values):
        return self.dropout(self.output_layer(self.act(self.hidden_layer(values)))) + self.residual_layer(values)


@auto_docstring(checkpoint="amazon/chronos-2")
class Chronos2PreTrainedModel(PreTrainedModel):
    config: Chronos2Config
    main_input_name = "context"
    _supports_sdpa = True

    def _init_weights(self, module):
        super()._init_weights(module)
        factor = self.config.initializer_factor
        if isinstance(module, Chronos2LayerNorm):
            init.constant_(module.weight, factor)
        elif isinstance(module, Chronos2MLP):
            init.normal_(module.wi.weight, std=factor * self.config.d_model**-0.5)
            init.normal_(module.wo.weight, std=factor * self.config.d_ff**-0.5)
        elif isinstance(module, Chronos2Attention):
            init.normal_(module.q.weight, std=factor * (self.config.d_model * self.config.d_kv) ** -0.5)
            init.normal_(module.k.weight, std=factor * self.config.d_model**-0.5)
            init.normal_(module.v.weight, std=factor * self.config.d_model**-0.5)
            init.normal_(module.o.weight, std=factor * (self.config.num_heads * self.config.d_kv) ** -0.5)
        elif isinstance(module, Chronos2ResidualBlock):
            for linear in (module.hidden_layer, module.output_layer, module.residual_layer):
                init.normal_(linear.weight, std=factor * linear.in_features**-0.5)
        elif isinstance(module, Chronos2Model):
            init.copy_(module.quantiles, torch.tensor(self.config.quantiles, device=module.quantiles.device))


@auto_docstring(checkpoint="amazon/chronos-2")
class Chronos2Model(Chronos2PreTrainedModel):
    def __init__(self, config: Chronos2Config):
        super().__init__(config)
        self.shared = nn.Embedding(config.vocab_size, config.d_model)
        self.input_patch_embedding = Chronos2ResidualBlock(config, config.input_patch_size * 3, config.d_model)
        self.encoder = Chronos2Encoder(config)
        self.output_patch_embedding = Chronos2ResidualBlock(
            config, config.d_model, len(config.quantiles) * config.output_patch_size
        )
        self.register_buffer("quantiles", torch.tensor(config.quantiles), persistent=False)
        self.post_init()

    def _scale(self, values, loc, scale):
        normalized = (values.float() - loc) / scale
        return normalized.arcsinh() if self.config.use_arcsinh else normalized

    def _prepare_context(self, context, context_mask):
        context = context[:, -self.config.context_length :].float()
        observed = ~context.isnan()
        if context_mask is not None:
            observed = observed & context_mask[:, -self.config.context_length :].bool()
        context = context.masked_fill(~observed, torch.nan)
        loc = context.nanmean(dim=-1, keepdim=True).nan_to_num(nan=0.0)
        scale = (context - loc).square().nanmean(dim=-1, keepdim=True).sqrt().nan_to_num(nan=1.0)
        scale = torch.where(scale == 0, 1e-5, scale)
        context = self._scale(context.masked_fill(~observed, 0.0), loc, scale).masked_fill(~observed, 0.0)

        size, stride = self.config.input_patch_size, self.config.input_patch_stride
        padding = max(size - context.shape[-1], 0) + (-max(context.shape[-1] - size, 0)) % stride
        values = F.pad(context, (padding, 0)).unfold(-1, size, stride)
        mask = F.pad(observed, (padding, 0)).unfold(-1, size, stride)
        positions = torch.arange(
            -values.shape[1] * stride - size + stride, 0, device=context.device, dtype=torch.float32
        )
        positions = positions.unfold(-1, size, stride) / self.config.time_encoding_scale
        return self._embed_patches(values, mask, positions), mask.any(dim=-1), loc, scale

    def _embed_patches(self, values, mask, positions):
        positions = positions.expand_as(values)
        patches = torch.cat((positions, values, mask), dim=-1).to(self.input_patch_embedding.hidden_layer.weight.dtype)
        return self.input_patch_embedding(patches)

    def _prepare_future(self, context, future_covariates, future_covariates_mask, loc, scale, horizon):
        if future_covariates is None:
            values = loc.new_zeros((context.shape[0], horizon))
            mask = torch.zeros_like(values, dtype=torch.bool)
        else:
            mask = ~future_covariates.isnan()
            if future_covariates_mask is not None:
                mask = mask & future_covariates_mask.bool()
            values = self._scale(future_covariates.masked_fill(~mask, 0.0), loc, scale).masked_fill(~mask, 0.0)
            padding = horizon - values.shape[-1]
            values = F.pad(values, (0, padding))
            mask = F.pad(mask, (0, padding))
        size = self.config.output_patch_size
        positions = torch.arange(horizon, device=context.device, dtype=torch.float32) / self.config.time_encoding_scale
        embeddings = self._embed_patches(
            values.unflatten(-1, (-1, size)), mask.unflatten(-1, (-1, size)), positions.view(-1, size)
        )
        return embeddings, mask

    def _quantile_loss(self, predictions, future_target, future_target_mask, known_future, loc, scale):
        observed = ~future_target.isnan()
        if future_target_mask is not None:
            observed = observed & future_target_mask.bool()
        targets = self._scale(future_target.masked_fill(~observed, 0.0), loc, scale)
        padding = predictions.shape[-1] - targets.shape[-1]
        targets = F.pad(targets, (0, padding))[:, None, :]
        valid = F.pad(observed, (0, padding)) & ~known_future
        errors = targets - predictions.float()
        quantiles = self.quantiles.float()[None, :, None]
        loss = 2 * torch.maximum(quantiles * errors, (quantiles - 1) * errors)
        return loss.masked_fill(~valid[:, None, :], 0.0).mean(dim=-1).sum(dim=-1).mean()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        group_ids: torch.LongTensor | None = None,
        future_covariates: torch.Tensor | None = None,
        future_covariates_mask: torch.Tensor | None = None,
        num_output_patches: int = 1,
        future_target: torch.Tensor | None = None,
        future_target_mask: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        **kwargs,
    ) -> Chronos2Output:
        r"""
        context (`torch.FloatTensor` of shape `(batch_size, context_length)`):
            Historical values. Each row is a target or covariate series. NaNs represent missing values.
        context_mask (`torch.Tensor`, *optional*):
            Boolean or binary mask of the same shape as `context`. True marks observed values.
        group_ids (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Assign the same ID to related series and their covariates. Defaults to one group per row.
        future_covariates (`torch.FloatTensor` of shape `(batch_size, future_length)`, *optional*):
            Known future values. Use NaNs for unavailable values, including rows for forecast targets and past-only covariates.
        future_covariates_mask (`torch.Tensor`, *optional*):
            Boolean or binary mask of the same shape as `future_covariates`. True marks known future values.
        num_output_patches (`int`, *optional*, defaults to 1):
            Number of forecast patches. The forecast contains this many patches of `config.output_patch_size` steps.
        future_target (`torch.FloatTensor` of shape `(batch_size, target_length)`, *optional*):
            Future targets used to compute quantile loss. Known future covariates and missing targets are excluded.
        future_target_mask (`torch.Tensor`, *optional*):
            Boolean or binary mask of the same shape as `future_target`. True marks observed targets.
        """
        if context.ndim != 2 or min(context.shape) == 0:
            raise ValueError("context must have shape (batch_size, context_length) with both dimensions positive.")
        if not 1 <= num_output_patches <= self.config.max_output_patches:
            raise ValueError(f"num_output_patches must be between 1 and {self.config.max_output_patches}.")
        horizon = num_output_patches * self.config.output_patch_size
        batch_size = context.shape[0]
        if context_mask is not None and context_mask.shape != context.shape:
            raise ValueError("context_mask must have the same shape as context.")
        if group_ids is None:
            group_ids = torch.arange(batch_size, device=context.device)
        elif group_ids.shape != (batch_size,):
            raise ValueError("group_ids must have shape (batch_size,).")
        for name, values, mask in (
            ("future_covariates", future_covariates, future_covariates_mask),
            ("future_target", future_target, future_target_mask),
        ):
            if values is not None and (values.ndim != 2 or values.shape[0] != batch_size or values.shape[1] > horizon):
                raise ValueError(
                    f"{name} must have shape (batch_size, future_length) with future_length <= {horizon}."
                )
            if mask is not None and (values is None or mask.shape != values.shape):
                raise ValueError(f"{name}_mask requires {name} and must have the same shape.")

        history, history_mask, loc, scale = self._prepare_context(context, context_mask)
        future, known_future = self._prepare_future(
            context, future_covariates, future_covariates_mask, loc, scale, horizon
        )
        if self.config.use_reg_token:
            token_ids = torch.full((batch_size, 1), self.config.reg_token_id, device=context.device)
            history = torch.cat((history, self.shared(token_ids)), dim=1)
        inputs_embeds = torch.cat((history, future), dim=1)
        attention_mask = F.pad(history_mask, (0, num_output_patches + int(self.config.use_reg_token)), value=True)
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        hidden_states, time_weights, group_weights = self.encoder(
            inputs_embeds, attention_mask, group_ids, output_attentions
        )

        predictions = self.output_patch_embedding(hidden_states[:, -num_output_patches:])
        predictions = predictions.unflatten(-1, (len(self.config.quantiles), self.config.output_patch_size))
        predictions = predictions.transpose(1, 2).flatten(2)
        loss = None
        if future_target is not None:
            loss = self._quantile_loss(predictions, future_target, future_target_mask, known_future, loc, scale)

        predictions = predictions.float()
        if self.config.use_arcsinh:
            predictions = predictions.sinh()
        predictions = predictions * scale[:, None, :] + loc[:, None, :]
        return Chronos2Output(
            loss=loss,
            quantile_preds=predictions,
            enc_time_self_attn_weights=time_weights,
            enc_group_self_attn_weights=group_weights,
        )


__all__ = ["Chronos2Model", "Chronos2PreTrainedModel"]
