# Copyright 2026 H2O.ai, Inc. and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch TimeH2O model."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...configuration_utils import PreTrainedConfig
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutput
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, torch_compilable_check
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..llama.modeling_llama import (
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from ..timesfm.modeling_timesfm import TimesFmOutput


@auto_docstring(checkpoint="h2oai/timeh2o-v1")
@strict
class TimeH2OConfig(PreTrainedConfig):
    r"""
    patch_length (`int`, *optional*, defaults to 16):
        The number of time steps in one patch (token).
    context_length (`int`, *optional*, defaults to 16384):
        The maximum number of past time steps the model reads. Longer inputs are truncated from the left.
    horizon_length (`int`, *optional*, defaults to 1024):
        The number of future time steps decoded in a single forward pass. Must be a multiple of `patch_length`.
    quantiles (`list[float]`, *optional*, defaults to `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`):
        The quantile levels predicted for every future time step.
    lookahead_patches (`int`, *optional*, defaults to 6):
        How many future patches of a known future covariate each token can see.
    variate_attention (`bool`, *optional*, defaults to `True`):
        Whether decoder layers attend across the series (targets and covariates) that share a group id.
    variate_attention_every (`int`, *optional*, defaults to 1):
        Only every `variate_attention_every`-th decoder layer carries a cross-variate attention block.
    future_covariate_embed (`bool`, *optional*, defaults to `True`):
        Whether to add a learned role embedding marking rows that are known future covariates.
    variable_patch_sizes (`bool`, *optional*, defaults to `False`):
        Whether the model was trained to also read and emit patches of `patch_length / 2`, `patch_length / 4`, ...
        down to 2 steps. When set, the forecast defaults to the average over every patch size whose context window
        holds the history (`patch_ensemble=True`).
    min_scale (`float`, *optional*, defaults to 1e-06):
        Lower bound of the per-patch scale used to standardize the inputs.
    clamp_scales (`float`, *optional*, defaults to 10000.0):
        Forecasts are clamped to the context range widened by `clamp_scales` times the scale.
    scaler_min_observations (`int`, *optional*, defaults to 8):
        Number of observations needed before the causal scaler stops back-filling the statistics.

    Example:

    ```python
    >>> from transformers import TimeH2OConfig, TimeH2OModelForPrediction

    >>> configuration = TimeH2OConfig()
    >>> model = TimeH2OModelForPrediction(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "timeh2o"
    # Names used by the original `h2ofm` checkpoints, so that they load as-is.
    attribute_map = {
        "d_model": "hidden_size",
        "d_ff": "intermediate_size",
        "num_layers": "num_hidden_layers",
        "num_heads": "num_attention_heads",
        "patch_size": "patch_length",
        "max_horizon": "horizon_length",
    }

    patch_length: int = 16
    context_length: int = 16384
    horizon_length: int = 1024
    hidden_size: int = 768
    intermediate_size: int = 1536
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    quantiles: list[float] | tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    lookahead_patches: int = 6
    variate_attention: bool = True
    variate_attention_every: int = 1
    future_covariate_embed: bool = True
    variable_patch_sizes: bool = False
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 16384
    rope_parameters: RopeParameters | dict | None = None
    min_scale: float = 1e-6
    clamp_scales: float = 1e4
    scaler_min_observations: int = 8
    attention_dropout: float | int = 0.0
    initializer_range: float = 0.02

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.hidden_size % (4 * self.num_attention_heads) != 0 or self.intermediate_size % 2 != 0:
            raise ValueError(
                "`hidden_size` must be divisible by `4 * num_attention_heads` and `intermediate_size` must be even."
            )
        if self.horizon_length % self.patch_length != 0 or self.horizon_length < self.patch_length:
            raise ValueError("`horizon_length` must be a positive multiple of `patch_length`.")
        if not self.variate_attention and (self.lookahead_patches or self.future_covariate_embed):
            raise ValueError("`lookahead_patches` and `future_covariate_embed` require `variate_attention=True`.")
        if not 1 <= self.variate_attention_every <= self.num_hidden_layers:
            raise ValueError("`variate_attention_every` must be between 1 and `num_hidden_layers`.")
        if len(self.quantiles) % 2 == 0 or self.quantiles[len(self.quantiles) // 2] != 0.5:
            raise ValueError("`quantiles` must have the median (0.5) in the middle.")
        if self.variable_patch_sizes and (self.patch_length < 4 or self.patch_length & (self.patch_length - 1)):
            raise ValueError("`variable_patch_sizes` needs a power-of-two `patch_length` of at least 4.")

    @property
    def patch_sizes(self) -> list[int]:
        """The trained patch sizes, ascending: `patch_length` halved down to 2 under `variable_patch_sizes`."""
        if not self.variable_patch_sizes:
            return [self.patch_length]
        return [2 << i for i in range(self.patch_length.bit_length() - 1)]

    @property
    def context_tokens(self) -> int:
        """The context window in tokens, the same at every patch size."""
        return self.context_length // self.patch_length


@auto_docstring
@dataclass
class TimeH2OOutput(TimesFmOutput):
    r"""
    loc (`torch.Tensor` of shape `(batch_size, num_patches)`):
        The causal per-patch location used to standardize the input.
    scale (`torch.Tensor` of shape `(batch_size, num_patches)`):
        The causal per-patch scale used to standardize the input.
    """


@auto_docstring
@dataclass
class TimeH2OOutputForPrediction(BaseModelOutput):
    r"""
    loss (`torch.Tensor` of shape `(1,)`, *optional*, returned when `future_values` is provided):
        The mean quantile (pinball) loss.
    quantile_predictions (`torch.Tensor` of shape `(batch_size, num_quantiles, horizon_length)`):
        The forecast for every quantile in `config.quantiles`, in the scale of the input.
    mean_predictions (`torch.Tensor` of shape `(batch_size, horizon_length)`):
        The median forecast.
    """

    loss: torch.Tensor | None = None
    quantile_predictions: torch.Tensor | None = None
    mean_predictions: torch.Tensor | None = None


def _seen(visible: torch.Tensor) -> torch.Tensor:
    """Mark steps at or after the first visible observation."""
    return visible.cumsum(dim=-1) > 0


def _forward_fill(values: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """Forward-fill visible values, using zero before the first observation."""
    steps = torch.arange(values.shape[-1], device=values.device)
    index = torch.where(visible, steps, 0).cummax(dim=-1).values
    filled = torch.where(visible, values, 0.0).gather(-1, index)
    return torch.where(_seen(visible), filled, 0.0)


def _merge_moments(count_a, mean_a, var_a, count_b, mean_b, var_b):
    """Numerically stable merge of two sets of population moments."""
    total = count_a + count_b
    denominator = total.clamp(min=torch.finfo(total.dtype).tiny)
    fraction_a, fraction_b = count_a / denominator, count_b / denominator
    delta = torch.where((count_a > 0) & (count_b > 0), mean_b - mean_a, 0.0)
    mean = torch.where((count_a > 0) & (count_a >= count_b), mean_a + delta * fraction_b, mean_b - delta * fraction_a)
    var = fraction_a * var_a + fraction_b * var_b + delta.square() * fraction_a * fraction_b
    return total, mean, var


def _prefix_patch_moments(values: torch.Tensor, visible: torch.Tensor, patch_length: int):
    """Expanding (causal) per-patch moments, computed with a parallel prefix merge in float64."""
    batch_size, length = values.shape
    num_patches = length // patch_length
    x = torch.where(visible, values, 0.0).double().view(batch_size, num_patches, patch_length)
    valid = visible.view(batch_size, num_patches, patch_length)
    count = valid.sum(-1).double()
    mean = x.sum(-1) / count.clamp(min=1)
    var = torch.where(valid, (x - mean[..., None]).square(), 0.0).sum(-1) / count.clamp(min=1)
    offset = 1
    while offset < num_patches:
        left = count[:, :-offset]
        merged = _merge_moments(
            left, mean[:, :-offset], var[:, :-offset], count[:, offset:], mean[:, offset:], var[:, offset:]
        )
        merged_var = torch.where(left > 0, merged[2], var[:, offset:])
        count = torch.cat((count[:, :offset], merged[0]), -1)
        mean = torch.cat((mean[:, :offset], merged[1]), -1)
        var = torch.cat((var[:, :offset], merged_var), -1)
        offset *= 2
    return mean, var, count


def causal_patch_frames(values: torch.Tensor, visible: torch.Tensor, config: TimeH2OConfig, patch_length: int):
    """Causal per-patch location and scale. Patches seen before `scaler_min_observations` steps borrow the
    statistics of the first patch that has enough of them."""
    batch_size, length = values.shape
    num_patches = length // patch_length
    mean, var, count = _prefix_patch_moments(values, visible, patch_length)
    enough = count >= config.scaler_min_observations
    patch_index = torch.arange(num_patches, device=values.device).expand(batch_size, num_patches)
    donor = torch.where(enough.any(-1, keepdim=True), enough.int().argmax(-1, keepdim=True), num_patches - 1)
    take = torch.maximum(patch_index, donor)
    mean, var, count = mean.gather(-1, take), var.gather(-1, take), count.gather(-1, take)
    loc = torch.where(count > 0, mean, 0.0)
    scale = torch.where(count > 0, var.sqrt().clamp(min=config.min_scale), 1.0)
    return loc.float(), scale.float()


def scale_input(values, visible, loc, scale, patch_length: int) -> torch.Tensor:
    """Standardize and `asinh`-transform the forward-filled values, zeroing outside the observed range."""
    filled = _forward_fill(torch.where(visible, values, 0.0), visible)
    live = _seen(visible) & _seen(visible.flip(-1)).flip(-1)
    loc_steps = loc.repeat_interleave(patch_length, -1)
    scale_steps = scale.repeat_interleave(patch_length, -1)
    z = torch.asinh((filled - loc_steps) / scale_steps)
    wide = torch.asinh((filled.double() - loc_steps.double()) / scale_steps.double())
    x = torch.where(z.isfinite(), z, wide.to(z.dtype))
    return torch.where(live, x, 0.0)


def unscale_values(values, loc, scale) -> torch.Tensor:
    """Invert `scale_input`, in float64."""
    return (values.double().sinh() * scale.double() + loc.double()).float()


@torch.no_grad()
def refine_forecast_frames(median, visible, loc, scale, config: TimeH2OConfig, patch_length: int):
    """Refine the horizon's location and scale sequentially, feeding back the median forecast of each patch."""
    batch_size, num_patches = loc.shape
    float32_max = torch.finfo(torch.float32).max
    horizon = median.shape[-1] // patch_length
    counts = visible.view(batch_size, num_patches, patch_length).sum(-1).double()
    observed = counts.cumsum(-1)[:, -horizon:]
    active = ((counts == 0) & _seen(counts > 0))[:, -horizon:]
    base_mu, base_sigma = loc[:, -horizon:].double(), scale[:, -horizon:].double()
    radius = config.clamp_scales * base_sigma
    low = (base_mu - radius).clamp(-float32_max, float32_max)
    high = (base_mu + radius).clamp(-float32_max, float32_max)
    decoded = median.view(batch_size, horizon, patch_length).double().clamp(-80, 80).sinh()
    out_mu, out_sigma = base_mu.clone(), base_sigma.clone()
    carry = None
    for i in range(horizon):
        count, mu, var = observed[:, i], base_mu[:, i], base_sigma[:, i].square()
        if carry is not None:
            continuing = active[:, i] & active[:, i - 1]
            count, mu, var = (torch.where(continuing, new, old) for new, old in zip(carry, (count, mu, var)))
            out_mu[:, i] = mu
            out_sigma[:, i] = torch.where(
                continuing, var.sqrt().clamp(config.min_scale, float32_max), base_sigma[:, i]
            )
        if i + 1 == horizon:
            break
        sigma = var.sqrt().clamp(config.min_scale, float32_max)
        estimate = (decoded[:, i] * sigma[:, None] + mu[:, None]).clamp(low[:, i, None], high[:, i, None])
        patch_mu = estimate.mean(-1)
        patch_var = (estimate - patch_mu[:, None]).square().mean(-1)
        carry = _merge_moments(count, mu, var, torch.full_like(count, patch_length), patch_mu, patch_var)
    return out_mu.float(), out_sigma.float()


class TimeH2OParityLinear(nn.Module):
    """
    TimeH2O is flip-equivariant: negating the series negates the forecast. To get there, the first half of the hidden
    channels is even (unchanged when the series is negated) and the second half is odd (negated with it). This layer
    projects the two halves separately, so they never mix.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.even = nn.Linear(in_features // 2, out_features // 2, bias=False)
        self.odd = nn.Linear(in_features // 2, out_features // 2, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        even, odd = hidden_states.chunk(2, dim=-1)
        return torch.cat((self.even(even), self.odd(odd)), dim=-1)


class TimeH2OParityMLP(nn.Module):
    """SwiGLU whose gate only reads sign-invariant features, so the output keeps the parity of the values."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = TimeH2OParityLinear(hidden_size, intermediate_size)
        self.down_proj = TimeH2OParityLinear(intermediate_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        even, odd = hidden_states.chunk(2, dim=-1)
        gate = F.silu(self.gate_proj(torch.cat((even, odd.square()), dim=-1)))
        return self.down_proj(gate * self.up_proj(hidden_states))


class TimeH2OParityPatchProjection(nn.Module):
    """Projects patch values into the odd channels, and flags and squared values into the even channels."""

    def __init__(self, patch_length: int, num_patches: int, hidden_size: int, bias: bool = True):
        super().__init__()
        self.patch_length, self.num_patches = patch_length, num_patches
        self.even = nn.Linear(2 * patch_length * num_patches, hidden_size // 2, bias=bias)
        self.odd = nn.Linear(patch_length * num_patches, hidden_size // 2, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Every patch holds its values followed by its flags
        features = features.unflatten(-1, (self.num_patches, 2, self.patch_length))
        values, flags = (part.flatten(-2) for part in features.unbind(-2))
        return torch.cat((self.even(torch.cat((flags, values.square()), dim=-1)), self.odd(values)), dim=-1)


class TimeH2OParityQuantileHead(nn.Module):
    """Predicts the median, and an odd center and an even, positive width for every pair of opposite quantiles."""

    def __init__(self, hidden_size: int, patch_length: int, num_quantiles: int):
        super().__init__()
        self.patch_length = patch_length
        self.num_pairs = num_quantiles // 2
        self.center = nn.Linear(hidden_size // 2, (self.num_pairs + 1) * patch_length, bias=False)
        self.width = nn.Linear(hidden_size // 2, self.num_pairs * patch_length)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Returns `(batch_size, num_patches, num_quantiles, patch_length)`."""
        even, odd = hidden_states.chunk(2, dim=-1)
        center = self.center(odd).unflatten(-1, (-1, self.patch_length))
        width = F.softplus(self.width(even)).unflatten(-1, (-1, self.patch_length))
        center, median = center.split((self.num_pairs, 1), dim=-2)
        return torch.cat((center - width, median, (center + width).flip(-2)), dim=-2)


def split_heads(hidden_states: torch.Tensor, num_heads: int) -> torch.Tensor:
    """`(..., hidden_size)` -> `(..., num_heads, head_dim)`, with an even and an odd half in every head."""
    return hidden_states.unflatten(-1, (2, num_heads, -1)).transpose(-3, -2).flatten(-2)


def merge_heads(hidden_states: torch.Tensor) -> torch.Tensor:
    """Inverse of `split_heads`."""
    return hidden_states.unflatten(-1, (2, -1)).transpose(-3, -2).flatten(-3)


class TimeH2ORMSNorm(LlamaRMSNorm):
    pass


class TimeH2ORotaryEmbedding(LlamaRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config: TimeH2OConfig, **kwargs) -> tuple[torch.Tensor, float]:
        # The even and odd halves of a head are rotated separately, so the embedding spans half a head
        dim = config.hidden_size // config.num_attention_heads // 2
        inv_freq = config.rope_parameters["rope_theta"] ** (-torch.arange(0, dim, 2, dtype=torch.float) / dim)
        return inv_freq, 1.0


class TimeH2OAttention(nn.Module):
    """Multi-head attention with a learned per-dimension query scale. Used both along time (`is_variate=False`) and
    across the series of a group (`is_variate=True`, no rotary embedding)."""

    def __init__(self, config: TimeH2OConfig, layer_idx: int, is_variate: bool = False):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_variate = is_variate
        self.is_causal = False
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = 1
        self.attention_dropout = config.attention_dropout
        self.scaling = 1.0 / self.head_dim

        self.q_proj = TimeH2OParityLinear(config.hidden_size, config.hidden_size)
        self.k_proj = TimeH2OParityLinear(config.hidden_size, config.hidden_size)
        self.v_proj = TimeH2OParityLinear(config.hidden_size, config.hidden_size)
        self.o_proj = TimeH2OParityLinear(config.hidden_size, config.hidden_size)
        self.per_dim_scale = nn.Parameter(torch.ones(self.head_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.is_variate:
            # Attend across rows (series) for every patch: (batch, patches, d) -> (patches, heads, batch, head_dim)
            hidden_states = hidden_states.transpose(0, 1)
        query, key, value = (
            split_heads(proj(hidden_states), self.num_heads).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query, key = query.unflatten(-1, (2, -1)), key.unflatten(-1, (2, -1))
            query, key = apply_rotary_pos_emb(query, key, cos.unsqueeze(-2), sin.unsqueeze(-2))
            query, key = query.flatten(-2), key.flatten(-2)
        query = query * self.per_dim_scale.to(query.dtype)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query,
            key,
            value,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = self.o_proj(merge_heads(attn_output))
        if self.is_variate:
            attn_output = attn_output.transpose(0, 1)
        return attn_output, attn_weights


class TimeH2ODecoderLayer(GradientCheckpointingLayer):
    """Pre-norm residual block: causal time attention, optional cross-variate attention, then a SwiGLU MLP. Every
    residual branch is scaled by `(3 * num_hidden_layers) ** -0.5`."""

    def __init__(self, config: TimeH2OConfig, layer_idx: int):
        super().__init__()
        self.residual_scale = (3 * config.num_hidden_layers) ** -0.5
        self.input_layernorm = TimeH2ORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = TimeH2OAttention(config, layer_idx)
        self.has_variate_attn = config.variate_attention and (layer_idx + 1) % config.variate_attention_every == 0
        if self.has_variate_attn:
            self.variate_layernorm = TimeH2ORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.variate_attn = TimeH2OAttention(config, layer_idx, is_variate=True)
        self.post_attention_layernorm = TimeH2ORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = TimeH2OParityMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        variate_mask: torch.Tensor | None = None,
        is_multivariate: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        attn_output, _ = self.self_attn(
            self.input_layernorm(hidden_states), attention_mask, position_embeddings=position_embeddings, **kwargs
        )
        hidden_states = hidden_states + self.residual_scale * attn_output
        if variate_mask is not None and self.has_variate_attn:
            variate_output, _ = self.variate_attn(self.variate_layernorm(hidden_states), variate_mask, **kwargs)
            hidden_states = hidden_states + self.residual_scale * variate_output * is_multivariate
        return hidden_states + self.residual_scale * self.mlp(self.post_attention_layernorm(hidden_states))


class TimeH2OPatchEmbedding(nn.Module):
    """Embeds every patch of `[values | visibility flags]`, plus the next `lookahead_patches` patches of known future
    covariates."""

    def __init__(self, config: TimeH2OConfig):
        super().__init__()
        self.patch_length = config.patch_length
        self.lookahead_patches = config.lookahead_patches
        self.proj = TimeH2OParityPatchProjection(config.patch_length, 1, config.hidden_size)
        self.residual = TimeH2OParityMLP(config.hidden_size, config.hidden_size)
        # CODEPATH: timeh2o-v1 looks 6 patches ahead, timeh2o-v1-tiny takes no covariates
        if config.lookahead_patches:
            self.lookahead = TimeH2OParityPatchProjection(
                config.patch_length, config.lookahead_patches, config.hidden_size, bias=False
            )

    def forward(self, values: torch.Tensor, flags: torch.Tensor, future_covariate_mask: torch.Tensor) -> torch.Tensor:
        values, flags = (x.unflatten(-1, (-1, self.patch_length)) for x in (values, flags))
        features = torch.cat((values, flags), dim=-1)
        embeddings = self.proj(features)
        if self.lookahead_patches:
            # `(batch_size, num_patches, lookahead_patches, 2 * patch_length)`, zeros after the last patch
            ahead = F.pad(features[:, 1:], (0, 0, 0, self.lookahead_patches)).unfold(1, self.lookahead_patches, 1)
            ahead = ahead.transpose(-1, -2) * future_covariate_mask[:, None, None, None]
            fully_observed = flags.amin(-1, keepdim=True)
            embeddings = embeddings + self.lookahead(ahead.flatten(-2)) * fully_observed
        return embeddings + self.residual(embeddings)


@auto_docstring
class TimeH2OPreTrainedModel(PreTrainedModel):
    config: TimeH2OConfig
    base_model_prefix = "model"
    main_input_name = "past_values"
    input_modalities = ("time",)
    _no_split_modules = ["TimeH2ODecoderLayer"]
    _supports_sdpa = True
    _supports_flash_attn = False
    _supports_flex_attn = False
    _can_record_outputs = {
        "hidden_states": TimeH2ODecoderLayer,
        "attentions": OutputRecorder(TimeH2OAttention, index=1, layer_name="self_attn"),
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, TimeH2OAttention):
            init.ones_(module.per_dim_scale)
        elif isinstance(module, TimeH2OModel):
            init.ones_(module.skip_weights)


@auto_docstring
class TimeH2OModel(TimeH2OPreTrainedModel):
    def __init__(self, config: TimeH2OConfig):
        super().__init__(config)
        self.embed_patches = TimeH2OPatchEmbedding(config)
        self.layers = nn.ModuleList(
            [TimeH2ODecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        # U-Net style skips: the outputs of the first half of the layers are added back into the second half.
        self.num_skips = config.num_hidden_layers // 2
        self.skip_weights = nn.Parameter(torch.ones(self.num_skips))
        # CODEPATH: timeh2o-v1 has the role embedding, timeh2o-v1-tiny takes no covariates
        if config.future_covariate_embed:
            # Spans the even channels only: a role does not change sign with the series
            self.future_covariate_embedding = nn.Embedding(2, config.hidden_size // 2)
        self.rotary_emb = TimeH2ORotaryEmbedding(config)
        self.norm = TimeH2ORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        past_values: torch.Tensor,
        past_observed_mask: torch.Tensor | None = None,
        group_ids: torch.LongTensor | None = None,
        future_covariate_mask: torch.Tensor | None = None,
        patch_length: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> TimeH2OOutput:
        r"""
        past_values (`torch.Tensor` of shape `(batch_size, sequence_length)`):
            The series, with `sequence_length` a multiple of `patch_length`. Missing steps may hold any value (including
            `NaN`) as long as `past_observed_mask` marks them.
        past_observed_mask (`torch.BoolTensor` of shape `(batch_size, sequence_length)`, *optional*):
            `True` for observed steps. Defaults to the finite entries of `past_values`.
        group_ids (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Rows sharing a group id (a target and its covariates) attend to each other in the cross-variate
            attention layers. Defaults to every row in its own group.
        future_covariate_mask (`torch.BoolTensor` of shape `(batch_size,)`, *optional*):
            `True` for rows that are known future covariates.
        patch_length (`int`, *optional*):
            One of `config.patch_sizes`. Defaults to `config.patch_length`.
        """
        patch_length = patch_length or self.config.patch_length
        if patch_length not in self.config.patch_sizes:
            raise ValueError(f"patch_length {patch_length} is not one of {self.config.patch_sizes}")
        batch_size, device = past_values.shape[0], past_values.device
        if past_observed_mask is None:
            past_observed_mask = past_values.isfinite()
        past_observed_mask = past_observed_mask.bool()
        if future_covariate_mask is None:
            future_covariate_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)

        loc, scale = causal_patch_frames(past_values, past_observed_mask, self.config, patch_length)
        scaled_values = scale_input(past_values, past_observed_mask, loc, scale, patch_length)
        # Shorter patches are stretched to `config.patch_length` steps by repeating every step
        repeats = self.config.patch_length // patch_length
        hidden_states = self.embed_patches(
            scaled_values.to(self.dtype).repeat_interleave(repeats, dim=-1),
            past_observed_mask.to(self.dtype).repeat_interleave(repeats, dim=-1),
            future_covariate_mask,
        )
        dtype, min_value = hidden_states.dtype, torch.finfo(hidden_states.dtype).min

        # Positions count from the first patch holding an observation
        has_observation = past_observed_mask.unflatten(-1, (-1, patch_length)).any(-1)
        num_patches = has_observation.shape[-1]
        first_observed = has_observation.int().argmax(-1, keepdim=True)
        position_ids = (torch.arange(num_patches, device=device) - first_observed).clamp_min(0)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # `create_causal_mask` would also stop patches without observations, such as the horizon, from attending to
        # themselves, which changes the forecast
        causal = torch.ones(num_patches, num_patches, dtype=torch.bool, device=device).tril()
        itself = torch.eye(num_patches, dtype=torch.bool, device=device)
        allowed = (causal & has_observation[:, None, None, :]) | itself
        attention_mask = torch.zeros_like(allowed, dtype=dtype).masked_fill(~allowed, min_value)

        variate_mask = is_multivariate = None
        # CODEPATH: timeh2o-v1 attends across variates, timeh2o-v1-tiny is univariate
        if self.config.variate_attention and group_ids is not None:
            same_group = group_ids[:, None] == group_ids[None, :]
            variate_mask = torch.zeros_like(same_group, dtype=dtype).masked_fill(~same_group, min_value)[None, None]
            # Rows alone in their group skip the cross-variate layers
            is_multivariate = (same_group.sum(-1) > 1).view(batch_size, 1, 1).to(dtype)
            # CODEPATH: timeh2o-v1 has the role embedding, timeh2o-v1-tiny does not
            if self.config.future_covariate_embed:
                role = self.future_covariate_embedding(future_covariate_mask.long())
                role = F.pad(role, (0, role.shape[-1]))  # zeros in the odd channels
                hidden_states = hidden_states + role.unsqueeze(1) * is_multivariate

        skips = []
        first_pop = len(self.layers) - self.num_skips
        for layer_idx, layer in enumerate(self.layers):
            if layer_idx >= first_pop:
                # The two layers can sit on different devices when the model is split
                skip = skips.pop().to(hidden_states.device)
                skip_weight = self.skip_weights[layer_idx - first_pop].to(hidden_states.device)
                hidden_states = hidden_states + skip_weight * skip
            hidden_states = layer(
                hidden_states,
                attention_mask,
                position_embeddings,
                variate_mask=variate_mask,
                is_multivariate=is_multivariate,
                **kwargs,
            )
            if layer_idx < self.num_skips:
                skips.append(hidden_states)
        hidden_states = self.norm(hidden_states)
        return TimeH2OOutput(last_hidden_state=hidden_states, loc=loc, scale=scale)


@auto_docstring(
    custom_intro="""
    TimeH2O with its quantile head. By default the forecast averages one pass per trained patch size whose context
    window holds the history (`patch_ensemble`), as the original implementation does.
    """
)
class TimeH2OModelForPrediction(TimeH2OPreTrainedModel):
    def __init__(self, config: TimeH2OConfig):
        super().__init__(config)
        self.model = TimeH2OModel(config)
        self.quantile_head = TimeH2OParityQuantileHead(config.hidden_size, config.patch_length, len(config.quantiles))
        self.post_init()

    @staticmethod
    def _quantile_loss(predictions: torch.Tensor, targets: torch.Tensor, quantiles) -> torch.Tensor:
        levels = torch.tensor(quantiles, dtype=predictions.dtype, device=predictions.device)[None, :, None]
        errors = targets[:, None, :] - predictions
        loss = torch.maximum(levels * errors, (levels - 1) * errors)
        return loss[torch.isfinite(loss)].mean()

    def _forecast(
        self,
        past_values: torch.Tensor,
        group_ids: torch.LongTensor | None,
        future_covariate_mask: torch.Tensor | None,
        future_covariate_values: torch.Tensor | None,
        future_values: torch.Tensor | None,
        horizon_length: int,
        patch_length: int,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None, TimeH2OOutput]:
        """One pass at `patch_length`: returns the forecast `(batch, quantiles, horizon_length)`, the loss and the
        decoder outputs."""
        config = self.config
        horizon_steps = -(-horizon_length // patch_length) * patch_length

        # The context window is `config.context_tokens` tokens at every patch size. The scaler needs float32 (and
        # float64 internally) even when the weights are in half precision; the scaled inputs are cast to the model
        # dtype before the embedding.
        context = past_values[..., -config.context_tokens * patch_length :].float()
        pad = (-context.shape[-1]) % patch_length
        sequence = F.pad(context, (pad, horizon_steps), value=float("nan"))
        if future_covariate_values is not None:
            future = future_covariate_values[..., :horizon_steps].float()
            future = F.pad(future, (0, horizon_steps - future.shape[-1]), value=float("nan"))
            sequence[..., -horizon_steps:] = torch.where(future.isfinite(), future, sequence[..., -horizon_steps:])
        observed = sequence.isfinite()

        outputs: TimeH2OOutput = self.model(
            past_values=sequence,
            past_observed_mask=observed,
            group_ids=group_ids,
            future_covariate_mask=future_covariate_mask,
            patch_length=patch_length,
            **kwargs,
        )
        # `(batch_size, num_patches, num_quantiles, config.patch_length)`. Shorter patches average the repeated steps
        predictions = self.quantile_head(outputs.last_hidden_state).to(sequence.device)
        predictions = predictions.unflatten(-1, (patch_length, -1)).mean(-1)
        predictions = predictions.transpose(1, 2).flatten(-2)[..., -horizon_steps:].sort(dim=1).values
        median = predictions[:, len(config.quantiles) // 2]

        # The refined frames are treated as constants (as in the original implementation): gradients reach the
        # network through the scaled predictions, not through the median feedback.
        loc, scale = refine_forecast_frames(median, observed, outputs.loc, outputs.scale, config, patch_length)
        loc_steps = loc.repeat_interleave(patch_length, -1).unsqueeze(1)
        scale_steps = scale.repeat_interleave(patch_length, -1).unsqueeze(1)
        forecast = unscale_values(predictions.float(), loc_steps, scale_steps)
        context_min = torch.where(observed, sequence, torch.inf).amin(-1, keepdim=True)
        context_max = torch.where(observed, sequence, -torch.inf).amax(-1, keepdim=True)
        span = config.clamp_scales * scale_steps.double()
        forecast = forecast.clamp(
            (context_min.double().unsqueeze(1) - span).to(forecast.dtype),
            (context_max.double().unsqueeze(1) + span).to(forecast.dtype),
        ).nan_to_num()
        forecast = torch.where(observed.any(-1, keepdim=True).unsqueeze(1), forecast, torch.nan)
        forecast = forecast[..., :horizon_length]

        loss = None
        if future_values is not None:
            # Scale-free loss: compare in the model's standardized `asinh` space, so every series weighs the same.
            targets = future_values[..., :horizon_steps].float()
            targets = F.pad(targets, (0, horizon_steps - targets.shape[-1]), value=float("nan"))
            scaled_targets = torch.asinh((targets[:, None] - loc_steps) / scale_steps)[:, 0]
            loss = self._quantile_loss(
                predictions[..., :horizon_length], scaled_targets[..., :horizon_length], config.quantiles
            )
        return forecast, loss, outputs

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        past_values: torch.Tensor,
        group_ids: torch.LongTensor | None = None,
        future_covariate_mask: torch.Tensor | None = None,
        future_covariate_values: torch.Tensor | None = None,
        future_values: torch.Tensor | None = None,
        horizon_length: int | None = None,
        patch_ensemble: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> TimeH2OOutputForPrediction:
        r"""
        past_values (`torch.Tensor` of shape `(batch_size, sequence_length)`):
            Past values of the series. Missing values are marked with `NaN`. Only the last `config.context_length`
            steps are read.
        group_ids (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Rows sharing a group id (a target and its covariates) attend to each other across variates.
        future_covariate_mask (`torch.BoolTensor` of shape `(batch_size,)`, *optional*):
            `True` for rows that are known future covariates. Required with `future_covariate_values`.
        future_covariate_values (`torch.Tensor` of shape `(batch_size, horizon_length)`, *optional*):
            Known future values of the covariate rows; `NaN` elsewhere.
        future_values (`torch.Tensor` of shape `(batch_size, horizon_length)`, *optional*):
            Ground truth used to compute the quantile (pinball) loss, in the model's standardized space. `NaN`
            entries are ignored.
        horizon_length (`int`, *optional*):
            Number of steps to forecast, at most `config.horizon_length`, which is also the default.
        patch_ensemble (`bool`, *optional*):
            Average one pass per trained patch size (`config.patch_sizes`) whose context window of
            `config.context_tokens` tokens holds the `sequence_length` steps of history. Defaults to
            `config.variable_patch_sizes`. Otherwise, forecast with a single pass at `config.patch_length`.
        """
        config = self.config
        if future_covariate_mask is not None and (
            future_covariate_mask.shape != past_values.shape[:1] or future_covariate_mask.dtype != torch.bool
        ):
            raise ValueError(f"future_covariate_mask must be bool with shape {tuple(past_values.shape[:1])}")
        if future_covariate_values is not None:
            if future_covariate_mask is None:
                raise ValueError("future_covariate_values requires an explicit future_covariate_mask")
            torch_compilable_check(
                ~(future_covariate_values.isfinite() & ~future_covariate_mask[:, None]).any(),
                "future_covariate_values must be NaN in the rows that future_covariate_mask does not mark",
            )
        horizon_length = horizon_length or config.horizon_length
        if horizon_length > config.horizon_length:
            raise ValueError(f"horizon_length must be at most {config.horizon_length}, got {horizon_length}")

        if patch_ensemble is None:
            patch_ensemble = config.variable_patch_sizes
        patch_lengths = [config.patch_length]
        if patch_ensemble:
            history = min(past_values.shape[-1], config.patch_length * config.context_tokens)
            patch_lengths = [size for size in config.patch_sizes if history <= size * config.context_tokens]

        # Ascending patch sizes: `outputs` ends up being the pass at `config.patch_length`
        forecasts, losses = [], []
        for patch_length in patch_lengths:
            forecast, loss, outputs = self._forecast(
                past_values,
                group_ids,
                future_covariate_mask,
                future_covariate_values,
                future_values,
                horizon_length,
                patch_length,
                **kwargs,
            )
            forecasts.append(forecast)
            losses.append(loss)
        forecast = torch.stack(forecasts).mean(0)
        loss = torch.stack(losses).mean() if future_values is not None else None

        return TimeH2OOutputForPrediction(
            loss=loss,
            quantile_predictions=forecast,
            mean_predictions=forecast[:, len(config.quantiles) // 2],
            last_hidden_state=outputs.last_hidden_state,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = ["TimeH2OConfig", "TimeH2OModel", "TimeH2OModelForPrediction", "TimeH2OPreTrainedModel"]
