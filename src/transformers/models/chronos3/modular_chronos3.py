# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...activations import ACT2FN
from ...configuration_utils import PreTrainedConfig
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutput
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import (
    ModelOutput,
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    is_torch_flex_attn_available,
    logging,
)
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..llama.modeling_llama import (
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)


if is_torch_flex_attn_available():
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask
else:
    BlockMask = None
    create_block_mask = None


logger = logging.get_logger(__name__)

# Windows of the context (as fractions of its observed length) whose spread the frame token reads.
CHRONOS3_SCALE_FRACTIONS = (1.0, 0.5, 0.25, 0.125)
CHRONOS3_NUM_SCALE_FEATURES = 2 * len(CHRONOS3_SCALE_FRACTIONS) - 1
CHRONOS3_NUM_FRAME_FEATURES = 4
CHRONOS3_SCALE_HINT_TARGET_DISTANCE = 3.0
CHRONOS3_AGGREGATIONS = ("sum", "max", "min")

DEFAULT_CHRONOS3_QUANTILES = (
    0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
    0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22,
    0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.3, 0.31, 0.32, 0.33, 0.34,
    0.35, 0.36, 0.37, 0.38, 0.39, 0.4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46,
    0.47, 0.48, 0.49, 0.5, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58,
    0.59, 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.69, 0.7,
    0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.8, 0.81, 0.82,
    0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94,
    0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999,
)  # fmt: skip


@auto_docstring(checkpoint="amazon/chronos-3-base")
@strict
class Chronos3Config(PreTrainedConfig):
    r"""
    logn_ref_time (`float`, *optional*, defaults to 129.0):
        Number of keys at which the length-scaled time attention leaves its logits unscaled.
    logn_ref_group (`float`, *optional*, defaults to 16.0):
        Number of keys at which the length-scaled group attention leaves its logits unscaled.
    use_aggregation_head (`bool`, *optional*, defaults to `False`):
        Whether the model includes the aggregation head (quantiles of sum, max, and min over masks of forecast steps).
    aggregation_head_num_layers (`int`, *optional*, defaults to 2):
        Number of attention and feed-forward layer pairs in the aggregation head.
    context_length (`int`, *optional*, defaults to 32768):
        Maximum length of the input time series context.
    patch_size (`int`, *optional*, defaults to 16):
        Size of each input/output patch and patch stride (equal in Chronos-3).
    quantiles (`tuple[float, ...]`, *optional*):
        Sorted quantile levels in `(0, 1)` containing `0.5`.
    use_reg_token (`bool`, *optional*, defaults to `True`):
        Whether to insert a learned `[REG]` token between context patches and future patches.
    use_arcsinh (`bool`, *optional*, defaults to `True`):
        Whether to apply `arcsinh` after standardization in instance normalization.
    max_output_patches (`int`, *optional*, defaults to 64):
        Default maximum number of output patches supported for forecasting.
    time_encoding_scale (`int`, *optional*, defaults to 8192):
        Denominator used to normalize step indices for the patch time encoding.
    text_embed_dim (`int`, *optional*):
        Width of precomputed external text embeddings when the checkpoint supports text conditioning; `None` disables
        text prefix layers.
    scale_hint_distance (`float`, *optional*):
        If set, rows whose farthest scale hint lies more than this many scales from their level are rescaled.
    num_row_tags (`int`, *optional*):
        Number of learned statement-type tags for position rows; `None` disables row tag embeddings.
    anchor_skips_unobserved_rows (`bool`, *optional*, defaults to `True`):
        Whether rows with no observed context patch are ignored when anchoring text token positions within a group.

    Example:

    ```python
    >>> from transformers import Chronos3Config, Chronos3ModelForPrediction

    >>> configuration = Chronos3Config()
    >>> model = Chronos3ModelForPrediction(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "chronos3"
    is_encoder_decoder = False

    hidden_size: int = 1024
    head_dim: int = 64
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    hidden_act: str = "silu"
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    hidden_dropout: float | int = 0.0
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    max_position_embeddings: int = 32768
    rope_parameters: RopeParameters | dict | None = None
    logn_ref_time: float | int = 129.0
    logn_ref_group: float | int = 16.0
    use_aggregation_head: bool = False
    aggregation_head_num_layers: int = 2
    context_length: int = 32768
    patch_size: int = 16
    quantiles: list[float] | tuple[float, ...] = DEFAULT_CHRONOS3_QUANTILES
    use_reg_token: bool = True
    use_arcsinh: bool = True
    max_output_patches: int = 64
    time_encoding_scale: int | None = 8192
    text_embed_dim: int | None = None
    scale_hint_distance: float | None = None
    num_row_tags: int | None = None
    anchor_skips_unobserved_rows: bool = True

    def __post_init__(self, **kwargs):
        if self.head_dim % 2:
            raise ValueError(f"head_dim {self.head_dim} must be even")
        for ref in (self.logn_ref_time, self.logn_ref_group):
            if ref <= 1:
                raise ValueError(f"logn_ref ({ref}) must be > 1")
        levels = list(self.quantiles)
        if 0.5 not in levels or not levels[0] > 0 or not levels[-1] < 1 or levels != sorted(set(levels)):
            raise ValueError(f"quantiles must increase within (0, 1) and contain 0.5, found {levels}")
        self.quantiles = tuple(levels)
        if self.time_encoding_scale is None:
            self.time_encoding_scale = self.context_length
        if self.scale_hint_distance is not None and not self.scale_hint_distance > 0:
            raise ValueError(f"scale_hint_distance must be positive, found {self.scale_hint_distance}")
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)


@auto_docstring
@dataclass
class Chronos3Output(BaseModelOutput):
    r"""
    loc (`torch.Tensor` of shape `(batch_size, 1)`, *optional*):
        Location statistic computed during instance normalization.
    scale (`torch.Tensor` of shape `(batch_size, 1)`, *optional*):
        Scale statistic computed during instance normalization.
    """

    loc: torch.Tensor | None = None
    scale: torch.Tensor | None = None


@auto_docstring
@dataclass
class Chronos3OutputForPrediction(ModelOutput):
    r"""
    loss (`torch.Tensor` of shape `()`, *optional*, returned when `future_values` is provided):
        Quantile loss (plus aggregation loss when `aggregation_mask` is provided).
    quantile_preds (`torch.Tensor` of shape `(batch_size, num_quantiles, horizon)`, *optional*):
        Denormalized non-crossing quantile forecasts.
    aggregate_preds (`torch.Tensor` of shape `(batch_size, num_masks, 3, num_quantiles)`, *optional*):
        Quantiles of the sum, max, and min over each mask in `aggregation_mask`.
    loc (`torch.Tensor` of shape `(batch_size, 1)`, *optional*):
        Location statistic computed during instance normalization.
    scale (`torch.Tensor` of shape `(batch_size, 1)`, *optional*):
        Scale statistic computed during instance normalization.
    """

    loss: torch.Tensor | None = None
    quantile_preds: torch.Tensor | None = None
    aggregate_preds: torch.Tensor | None = None
    loc: torch.Tensor | None = None
    scale: torch.Tensor | None = None


def _chronos3_pair_speeds(head_dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))


def _unless_skipped(
    skip: torch.Tensor | None, fn: Callable[[torch.Tensor], torch.Tensor], tensor: torch.Tensor
) -> torch.Tensor:
    if skip is None:
        return fn(tensor)
    return torch.where(skip.view(-1, *([1] * (tensor.ndim - 1))), tensor, fn(tensor))


def _compute_query_logn(
    group_ids: torch.Tensor, attention_mask: torch.Tensor, uncounted: int, time_ref: float, group_ref: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute length-scaled softmax factors `(time_logn, group_logn)` of shape `(batch_size, seq_len)`."""
    keep = (attention_mask > 0).float()

    def scale_fn(count: torch.Tensor, ref: float) -> torch.Tensor:
        return 1.0 + torch.log(count.clamp(min=1.0) / ref) / math.log(ref)

    device_type = keep.device.type if keep.device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        time_count = keep[:, : keep.shape[-1] - uncounted].sum(-1, keepdim=True)
        time_logn = scale_fn(time_count, time_ref).expand_as(keep)
        same_group = (group_ids[:, None] == group_ids[None, :]).float()
        group_logn = scale_fn(same_group @ keep, group_ref)
    return time_logn, group_logn


def _first_observed_position(
    patched_context_mask: torch.Tensor,
    position_ids: torch.Tensor,
    group_ids: torch.Tensor,
    skip_unobserved: bool = False,
) -> torch.Tensor:
    """Return per-row earliest observed context patch position within the row's group."""
    first = patched_context_mask.to(torch.uint8).argmax(dim=-1, keepdim=True)
    position = position_ids.gather(1, first).squeeze(1)
    sentinel = torch.iinfo(position.dtype).max
    position = torch.where(
        patched_context_mask.any(dim=-1), position, sentinel if skip_unobserved else position_ids[:, 0]
    )
    inverse = (group_ids[:, None] == group_ids[None, :]).to(torch.uint8).argmax(dim=-1)
    per_group = torch.full_like(position, sentinel)
    per_group = per_group.scatter_reduce(0, inverse, position, reduce="amin", include_self=True)[inverse]
    if not skip_unobserved:
        return per_group
    return torch.where(per_group == sentinel, position_ids[:, patched_context_mask.shape[1] - 1], per_group)


def _visible_text_mask(mask: torch.Tensor) -> torch.Tensor:
    visible = mask.clone().to(torch.bool)
    visible[~visible.any(dim=1), 0] = True
    return visible


def _context_scale_features(context: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Compute log std and IQR ratios over trailing windows of `context` relative to `scale`."""
    values = context.float()
    batch_size, length = values.shape
    finite = torch.isfinite(values)
    first = torch.where(
        finite.any(-1), finite.int().argmax(-1), torch.full((batch_size,), length, device=values.device)
    )
    observed_span = (length - first).float()
    denom = scale.float().view(batch_size, 1).clamp_min(1e-12)
    features = []
    for fraction in CHRONOS3_SCALE_FRACTIONS:
        window_count = torch.floor(observed_span * fraction).long()
        width = min(length, math.ceil(fraction * length))
        window_vals = values[:, length - width :]
        window_finite = finite[:, length - width :]
        from_end = torch.arange(width - 1, -1, -1, device=values.device)
        in_window = (from_end.unsqueeze(0) < window_count.unsqueeze(1)) & window_finite
        count = in_window.sum(-1)
        safe_count = count.clamp_min(1).to(values.dtype)
        mean = torch.where(in_window, window_vals, 0.0).sum(-1) / safe_count
        variance = torch.where(in_window, window_vals - mean.unsqueeze(1), 0.0).square().sum(-1) / safe_count
        has_two = count >= 2
        std = torch.where(has_two, variance.sqrt(), 0.0)
        ordered = torch.sort(torch.where(in_window, window_vals, torch.inf), dim=-1).values
        last = (count - 1).clamp_min(0)

        def _linear_quantile(prob: float) -> torch.Tensor:
            pos = prob * last.to(values.dtype)
            lower_idx = pos.floor().long()
            upper_idx = torch.minimum(lower_idx + 1, last)
            lower_val = ordered.gather(1, lower_idx.unsqueeze(1)).squeeze(1)
            upper_val = ordered.gather(1, upper_idx.unsqueeze(1)).squeeze(1)
            return lower_val + (upper_val - lower_val) * (pos - lower_idx.to(values.dtype))

        iqr = torch.where(has_two, _linear_quantile(0.75) - _linear_quantile(0.25), 0.0)
        if fraction < 1.0:
            features.append(std)
        features.append(iqr)
    ratios = torch.stack(features, dim=-1) / denom
    return torch.log(ratios.clamp_min(1e-3))


def _masked_aggregates(values: torch.Tensor, mask: torch.Tensor, use_arcsinh: bool) -> torch.Tensor:
    """Compute mean, max, and min over each mask in `mask` `(B, K, H)` on normalized `values` `(B, C, H)`."""
    values = torch.nan_to_num(values)[:, None]
    active = mask[:, :, None] > 0
    has_any = active.any(-1)
    linear_values = torch.sinh(values.clamp(-80, 80)) if use_arcsinh else values
    mean = torch.where(active, linear_values, 0.0).sum(-1) / active.sum(-1).clamp_min(1)
    mean = torch.arcsinh(mean) if use_arcsinh else mean
    largest = torch.where(has_any, torch.where(active, values, -torch.inf).amax(-1), 0.0)
    smallest = torch.where(has_any, torch.where(active, values, torch.inf).amin(-1), 0.0)
    return torch.stack([mean, largest, smallest], dim=-2)


@torch.compiler.disable
def _build_flex_time_mask(keep_mask: torch.Tensor, num_queries: int) -> "BlockMask":
    batch_size, key_len = keep_mask.shape

    def mask_mod(batch_idx, head_idx, q_idx, kv_idx):
        return keep_mask[batch_idx, kv_idx]

    return create_block_mask(
        mask_mod, B=batch_size, H=None, Q_LEN=num_queries, KV_LEN=key_len, device=keep_mask.device
    )


@torch.compiler.disable
def _build_flex_group_mask(
    group_ids: torch.Tensor, keep_mask: torch.Tensor, num_time_steps: int, start_time: int = 0
) -> "BlockMask":
    batch_size = group_ids.shape[0]

    def group_mask_mod(t_idx, head_idx, q_idx, kv_idx):
        return (group_ids[q_idx] == group_ids[kv_idx]) & keep_mask[kv_idx, start_time + t_idx]

    return create_block_mask(
        group_mask_mod, B=num_time_steps, H=None, Q_LEN=batch_size, KV_LEN=batch_size, device=keep_mask.device
    )


def _aggregate_loss(
    preds: torch.Tensor, targets: torch.Tensor, num_steps: torch.Tensor, quantiles: torch.Tensor
) -> torch.Tensor:
    loss = 2.0 * torch.abs((targets - preds) * ((targets <= preds).float() - quantiles.to(preds)))
    loss = loss.sum(-1).mean(-1)
    aggregated = num_steps > 0
    return torch.where(aggregated, loss, 0.0).sum() / aggregated.sum().clamp_min(1)


class Chronos3Patch(nn.Module):
    def __init__(self, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        remainder = hidden_states.shape[-1] % self.patch_size
        if remainder:
            padding = hidden_states.new_full((*hidden_states.shape[:-1], self.patch_size - remainder), torch.nan)
            hidden_states = torch.cat((padding, hidden_states), dim=-1)
        return hidden_states.unfold(dimension=-1, size=self.patch_size, step=self.patch_size)


class Chronos3InstanceNorm(nn.Module):
    """Standardization along the last dimension followed by optional `arcsinh`."""

    def __init__(self, eps: float = 1e-5, use_arcsinh: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.use_arcsinh = use_arcsinh

    def forward(
        self,
        hidden_states: torch.Tensor,
        loc_scale: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        scale_hints: torch.Tensor | None = None,
        scale_hint_distance: float | None = None,
        skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        orig_dtype = hidden_states.dtype
        values = hidden_states.to(torch.float32)
        if loc_scale is None:
            loc = torch.nan_to_num(torch.nanmean(values, dim=-1, keepdim=True), nan=0.0)
            scale = torch.nan_to_num((values - loc).square().nanmean(dim=-1, keepdim=True).sqrt(), nan=1.0)
            observed = ~torch.isnan(values)
            hi = torch.where(observed, values, -torch.inf).amax(dim=-1, keepdim=True)
            constant = hi == torch.where(observed, values, torch.inf).amin(dim=-1, keepdim=True)
            loc = torch.where(constant, hi, loc)
            scale = torch.where(constant | (scale == 0), self.eps, scale)
            if scale_hints is not None and scale_hint_distance is not None:
                far = torch.nan_to_num((scale_hints.float().to(loc.device) - loc).abs(), nan=0.0).amax(
                    dim=-1, keepdim=True
                )
                scale = torch.where(
                    far > scale_hint_distance * scale, far / CHRONOS3_SCALE_HINT_TARGET_DISTANCE, scale
                )
            skip_mask = skip.to(device=values.device, dtype=torch.bool).view(-1, 1) if skip is not None else None
            if skip_mask is not None:
                loc = torch.where(skip_mask, 0.0, loc)
                scale = torch.where(skip_mask, 1.0, scale)
            loc_scale = (loc, scale, skip_mask)
        loc, scale, skip_mask = loc_scale
        scaled = (values - loc) / scale
        if self.use_arcsinh:
            scaled = _unless_skipped(skip_mask, torch.arcsinh, scaled)
        return scaled.to(orig_dtype), loc_scale

    def inverse(
        self, hidden_states: torch.Tensor, loc_scale: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
    ) -> torch.Tensor:
        loc, scale, skip_mask = loc_scale
        values = hidden_states.to(torch.float32)
        if self.use_arcsinh:
            values = _unless_skipped(skip_mask, torch.sinh, values)
        return values * scale + loc


class Chronos3RMSNorm(LlamaRMSNorm):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Key difference from LlamaRMSNorm: cast normalized states to self.weight.dtype so fp16 weights with an fp32
        # residual stream output fp16 (matching official Chronos-3).
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(self.weight.dtype)


class Chronos3MLP(nn.Module):
    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.fc2(hidden_states)
        return hidden_states


class Chronos3ResidualBlock(nn.Module):
    """Residual SiLU block with optional dropout matching Chronos-3 patch/head projections."""

    def __init__(
        self,
        config: Chronos3Config,
        input_dims: int,
        hidden_dims: int,
        output_dims: int,
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.input_dims = input_dims
        self.hidden_dims = hidden_dims
        self.output_dims = output_dims
        self.input_layer = nn.Linear(input_dims, hidden_dims, bias=True)
        self.activation = nn.SiLU()
        self.output_layer = nn.Linear(hidden_dims, output_dims, bias=True)
        self.residual_layer = nn.Linear(input_dims, output_dims, bias=True)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (target_dtype := self.input_layer.weight.dtype).is_floating_point:
            hidden_states = hidden_states.to(target_dtype)
        hidden = self.activation(self.input_layer(hidden_states))
        return self.dropout(self.output_layer(hidden)) + self.residual_layer(hidden_states)


class Chronos3RotaryEmbedding(LlamaRotaryEmbedding):
    """Rotary position embedding on even dim pairs only (odd pairs are reserved for series phase)."""

    @staticmethod
    def compute_default_rope_parameters(
        config: Chronos3Config | None = None,
        device: torch.device | None = None,
        seq_len: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        base = (config.rope_parameters or {}).get("rope_theta", 10000.0)
        dim = config.head_dim
        # Key difference from LlamaRotaryEmbedding: zero out odd dim pairs (reserved for SeriesPhase).
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        inv_freq[1::2] = 0.0
        return inv_freq.to(device=device), 1.0

    def initial_buffers(self) -> dict[str, torch.Tensor]:
        inv_freq, _ = self.compute_default_rope_parameters(self.config)
        return {"inv_freq": inv_freq}


class Chronos3SeriesPhase(nn.Module):
    """Per-series, per-head angle rotation on odd dim pairs for group attention."""

    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.signal = nn.Parameter(torch.zeros(config.num_attention_heads, config.hidden_size))
        self.variance_epsilon = config.rms_norm_eps
        self.head_dim = config.head_dim
        self.rope_theta = (config.rope_parameters or {}).get("rope_theta", 10000.0)
        buffers = self.initial_buffers()
        self.speeds = nn.Buffer(buffers["speeds"], persistent=False)
        self.turned = nn.Buffer(buffers["turned"], persistent=False)

    def initial_buffers(self) -> dict[str, torch.Tensor]:
        turned = torch.ones(self.head_dim // 2, dtype=torch.bool)
        turned[0::2] = False
        return {"speeds": _chronos3_pair_speeds(self.head_dim, self.rope_theta), "turned": turned}

    def forward(
        self, hidden_states: torch.Tensor, context_mask: torch.Tensor, offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_context_patches = context_mask.shape[1]
        mask = context_mask[..., None].float()
        count = mask.sum(1).clamp_min(1)[..., None]
        device_type = hidden_states.device.type if hidden_states.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            values = hidden_states[:, offset : offset + num_context_patches].float()
            readout = (values @ self.signal.float().T) * torch.rsqrt(
                values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
            )
            readout = readout * mask
            speeds = self.speeds.float()
            clock = (torch.arange(num_context_patches, device=values.device) - num_context_patches).float()[:, None]
            clock = clock * speeds
            sums = readout.transpose(1, 2) @ torch.cat((clock.cos(), clock.sin()), dim=-1)
            half = speeds.shape[0]
            real = 1.0 + sums[..., :half] / count
            imag = -sums[..., half:] / count
            radius_sq = real * real + imag * imag
            inv_radius = torch.rsqrt(radius_sq.clamp_min(torch.finfo(radius_sq.dtype).tiny))
            cos = torch.where(radius_sq > 0, real * inv_radius, 1.0)
            sin = imag * inv_radius
            cos = torch.where(self.turned, cos, 1.0)
            sin = torch.where(self.turned, sin, 0.0)
            return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


class Chronos3Attention(nn.Module):
    """Multi-head attention with QK-RMSNorm, unit scale, and optional LogN query scaling."""

    def __init__(self, config: Chronos3Config, layer_idx: int | None = None, use_logn: bool = True):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        self.scaling = 1.0

        inner_dim = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, inner_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, inner_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, inner_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(inner_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Chronos3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Chronos3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.logn_gain = nn.Parameter(torch.ones(self.num_heads)) if use_logn else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        query_logn: torch.Tensor | None = None,
        rotation: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        num_queries: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        query_input = hidden_states if num_queries is None else hidden_states[:, -num_queries:]
        seq_len_out = query_input.shape[1]
        batch_size = hidden_states.shape[0]
        seq_len_in = hidden_states.shape[1]

        query_states = self.q_proj(query_input).view(batch_size, seq_len_out, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(batch_size, seq_len_in, self.num_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(batch_size, seq_len_in, self.num_heads, self.head_dim)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        # Length-scaled softmax factor applied directly to normalized queries.
        if self.logn_gain is not None and query_logn is not None:
            query_logn_slice = query_logn if num_queries is None else query_logn[:, -num_queries:]
            factor = query_logn_slice[..., None] * self.logn_gain
            query_states = query_states * factor[..., None].to(query_states.dtype)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q_cos = cos if num_queries is None else cos[:, -num_queries:]
            q_sin = sin if num_queries is None else sin[:, -num_queries:]
            query_states = query_states * q_cos.unsqueeze(1).to(query_states.dtype) + rotate_half(
                query_states
            ) * q_sin.unsqueeze(1).to(query_states.dtype)
            key_states = key_states * cos.unsqueeze(1).to(key_states.dtype) + rotate_half(key_states) * sin.unsqueeze(
                1
            ).to(key_states.dtype)

        if rotation is not None:
            cos, sin, unturned = rotation
            # rotation cos/sin have shape (batch_size_dim, num_heads, head_dim); transpose to match (L, heads, S, D).
            cos_t = cos.transpose(0, 1).unsqueeze(0).to(value_states.dtype)
            sin_t = sin.transpose(0, 1).unsqueeze(0).to(value_states.dtype)
            turned_q = query_states * cos_t + rotate_half(query_states) * sin_t
            turned_k = key_states * cos_t + rotate_half(key_states) * sin_t
            if unturned:
                is_turned = (torch.arange(batch_size, device=key_states.device) >= unturned)[:, None, None, None]
                turned_q = torch.where(is_turned, turned_q, query_states)
                turned_k = torch.where(is_turned, turned_k, key_states)
            query_states, key_states = turned_q, turned_k

        is_block_mask = BlockMask is not None and isinstance(attention_mask, BlockMask)
        if not is_block_mask:
            if attention_mask is not None and num_queries is not None and attention_mask.shape[-2] > 1:
                attention_mask = attention_mask[..., -num_queries:, :]
            if attention_mask is not None and attention_mask.dtype != query_states.dtype:
                attention_mask = (
                    attention_mask.float().clamp_min(torch.finfo(query_states.dtype).min).to(query_states.dtype)
                )

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        # scaling=1.0 because QK-norm and optional logn_gain are already applied above.
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=1.0,
            **kwargs,
        )
        attn_output = attn_output.reshape(batch_size, seq_len_out, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class Chronos3GroupSelfAttention(nn.Module):
    """Self-attention across series of the same group (along the batch axis) at each time position."""

    def __init__(self, config: Chronos3Config, layer_idx: int | None = None):
        super().__init__()
        self.self_attention = Chronos3Attention(config, layer_idx=layer_idx, use_logn=True)
        self.layer_norm = Chronos3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)
        self.series_rope = Chronos3SeriesPhase(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        query_logn: torch.Tensor | None,
        series_angles: tuple[torch.Tensor, torch.Tensor] | None,
        unturned_positions: int = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if attention_mask is None:
            attn = self.self_attention
            return hidden_states + self.dropout(attn.o_proj(attn.v_proj(self.layer_norm(hidden_states))))
        hidden_states = hidden_states.transpose(0, 1)
        attn_output, _ = self.self_attention(
            self.layer_norm(hidden_states),
            attention_mask=attention_mask,
            query_logn=query_logn.transpose(0, 1) if query_logn is not None else None,
            rotation=(*series_angles, unturned_positions) if series_angles is not None else None,
            **kwargs,
        )
        hidden_states = hidden_states + self.dropout(attn_output)
        return hidden_states.transpose(0, 1)


class Chronos3EncoderLayer(GradientCheckpointingLayer):
    """Chronos-3 encoder block: time attention, group attention, and feed-forward network."""

    def __init__(self, config: Chronos3Config, layer_idx: int):
        super().__init__()
        self.time_norm = Chronos3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.time_attn = Chronos3Attention(config, layer_idx=layer_idx, use_logn=True)
        self.time_dropout = nn.Dropout(config.hidden_dropout)

        self.group_attn = Chronos3GroupSelfAttention(config, layer_idx=layer_idx)

        self.ffn_norm = Chronos3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Chronos3MLP(config)
        self.ffn_dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        group_time_mask: torch.Tensor | None,
        time_query_logn: torch.Tensor,
        group_query_logn: torch.Tensor | None,
        context_mask: torch.Tensor,
        offset: int = 0,
        num_output_positions: int | None = None,
        angles_from_input: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        block_input = hidden_states
        # Time self-attention
        time_out, _ = self.time_attn(
            self.time_norm(hidden_states),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            query_logn=time_query_logn,
            num_queries=num_output_positions,
            **kwargs,
        )
        residual = hidden_states if num_output_positions is None else hidden_states[:, -num_output_positions:]
        hidden_states = residual + self.time_dropout(time_out)

        # Group self-attention
        angles = None
        if group_time_mask is not None:
            source = block_input if angles_from_input or num_output_positions is not None else hidden_states
            angles = self.group_attn.series_rope(source, context_mask, offset)
            if num_output_positions is not None:
                if BlockMask is None or not isinstance(group_time_mask, BlockMask):
                    group_time_mask = group_time_mask[-num_output_positions:]
                group_query_logn = (
                    group_query_logn[:, -num_output_positions:] if group_query_logn is not None else None
                )
        hidden_states = self.group_attn(
            hidden_states,
            attention_mask=group_time_mask,
            query_logn=group_query_logn,
            series_angles=angles,
            unturned_positions=0 if num_output_positions is not None else offset,
            **kwargs,
        )

        # Feed-forward
        hidden_states = hidden_states + self.ffn_dropout(self.mlp(self.ffn_norm(hidden_states)))
        return hidden_states


class Chronos3TextPrefix(nn.Module):
    """Projects precomputed text embeddings into prefix tokens; empty slots use a learned sentinel token."""

    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.embed_dim = config.text_embed_dim
        self.projector = Chronos3ResidualBlock(
            config, config.text_embed_dim, config.intermediate_size, config.hidden_size, config.hidden_dropout
        )
        self.sentinel = nn.Embedding(1, config.hidden_size)
        self.tags = nn.Embedding(config.num_row_tags, config.text_embed_dim) if config.num_row_tags else None

    def forward(
        self,
        embeds: torch.Tensor | None,
        mask: torch.Tensor | None,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        row_tags: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if row_tags is not None and self.tags is not None:
            tagged = row_tags.to(device) >= 0
            tag = self.tags(row_tags.to(device).clamp(min=0)).unsqueeze(1)
            if embeds is None:
                embeds, mask = tag, tagged.unsqueeze(1)
            else:
                if mask is None:
                    mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=device)
                embeds = torch.cat([embeds, tag.to(embeds.dtype)], dim=1)
                mask = torch.cat([mask.to(device), tagged.unsqueeze(1)], dim=1)
        if embeds is None:
            embeds = torch.zeros(batch_size, 1, self.embed_dim, dtype=dtype, device=device)
            mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        elif mask is None:
            mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=device)
        projected = self.projector(embeds.to(dtype))
        sentinel = self.sentinel.weight.to(projected.dtype).view(1, 1, -1)
        return torch.where(mask.unsqueeze(-1), projected, sentinel.expand_as(projected)), _visible_text_mask(mask)


class Chronos3FrameToken(nn.Module):
    """Encodes per-row `(loc, scale)` and trailing spread features into a single prefix token."""

    def __init__(self, config: Chronos3Config):
        super().__init__()
        self.mlp = Chronos3ResidualBlock(
            config,
            CHRONOS3_NUM_FRAME_FEATURES + CHRONOS3_NUM_SCALE_FEATURES,
            config.intermediate_size,
            config.hidden_size,
            config.hidden_dropout,
        )

    def forward(
        self,
        loc_scale: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        context: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        loc, raw_scale, skip = loc_scale
        batch_size = loc.shape[0]
        loc = loc.float().view(batch_size, 1)
        raw_scale = raw_scale.float().view(batch_size, 1)
        degenerate = (raw_scale < 1e-3).to(raw_scale.dtype)
        scale = torch.clamp(raw_scale, min=1e-3)
        features = torch.cat(
            [
                torch.asinh(loc / scale),
                torch.sign(loc) * torch.log1p(loc.abs()),
                torch.log(scale),
                degenerate,
                _context_scale_features(context, scale),
            ],
            dim=-1,
        ).to(dtype)
        frame = self.mlp(features)
        if skip is not None:
            frame = frame * (~skip).view(-1, 1).to(frame.dtype)
        return frame.unsqueeze(1)


class Chronos3AggregationLayer(GradientCheckpointingLayer):
    def __init__(self, config: Chronos3Config, layer_idx: int):
        super().__init__()
        self.time_norm = Chronos3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.time_attn = Chronos3Attention(config, layer_idx=layer_idx, use_logn=False)
        self.time_dropout = nn.Dropout(config.hidden_dropout)
        self.ffn_norm = Chronos3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Chronos3MLP(config)
        self.ffn_dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        attn_out, _ = self.time_attn(
            self.time_norm(hidden_states),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.time_dropout(attn_out)
        hidden_states = hidden_states + self.ffn_dropout(self.mlp(self.ffn_norm(hidden_states)))
        return hidden_states


class Chronos3AggregationHead(nn.Module):
    """Predicts quantiles of the sum, max, and min of the target over masks of forecast steps."""

    def __init__(self, config: Chronos3Config, num_quantiles: int) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        self.token_block = Chronos3ResidualBlock(
            config, hidden_size + config.patch_size + 1, intermediate_size, hidden_size
        )
        self.queries = nn.ParameterList([nn.Parameter(torch.zeros(hidden_size)) for _ in CHRONOS3_AGGREGATIONS])
        self.layers = nn.ModuleList(
            [Chronos3AggregationLayer(config, layer_idx=i) for i in range(config.aggregation_head_num_layers)]
        )
        self.rotary_emb = Chronos3RotaryEmbedding(config)
        self.final_layer_norm = Chronos3RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.output_block = Chronos3ResidualBlock(config, hidden_size, intermediate_size, num_quantiles)

    def forward(
        self,
        forecast_embeds: torch.Tensor,
        mask: torch.Tensor,
        per_step_aggregates: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_patches, hidden_size = forecast_embeds.shape
        num_masks = mask.shape[1]
        patched_mask = mask.reshape(batch_size, num_masks, num_patches, self.patch_size).to(forecast_embeds.dtype)
        log_steps = torch.log1p(patched_mask.sum(dim=(-2, -1)))[:, :, None, None].expand(
            batch_size, num_masks, num_patches, 1
        )
        embeds = forecast_embeds[:, None].expand(batch_size, num_masks, num_patches, hidden_size)
        tokens = self.token_block(torch.cat([embeds, patched_mask, log_steps], dim=-1))

        num_queries = len(self.queries)
        queries = torch.stack(list(self.queries)).to(tokens.dtype)
        queries = queries[None, None].expand(batch_size, num_masks, num_queries, hidden_size)
        hidden = torch.cat([queries, tokens], dim=-2).reshape(batch_size * num_masks, num_queries + num_patches, -1)

        keep = torch.cat([patched_mask.new_ones(batch_size, num_masks, num_queries), patched_mask.sum(-1)], dim=-1) > 0
        attention_mask = torch.where(
            keep.reshape(batch_size * num_masks, 1, 1, -1), 0.0, torch.finfo(hidden.dtype).min
        )
        position_ids = torch.arange(1 - num_queries, num_patches + 1, device=hidden.device).clamp_min(0)
        position_ids = position_ids.expand(hidden.shape[0], -1)
        position_embeddings = self.rotary_emb(hidden, position_ids)

        for layer in self.layers:
            hidden = layer(
                hidden,
                attention_mask=attention_mask.to(hidden.dtype),
                position_embeddings=position_embeddings,
            )
        correction = self.output_block(self.final_layer_norm(hidden[:, :num_queries]))
        correction = correction.reshape(batch_size, num_masks, num_queries, -1).float()

        gate = (1.0 - 1.0 / mask.sum(-1).clamp_min(1))[..., None]
        mean, largest, smallest = per_step_aggregates.unbind(-2)
        return torch.stack(
            [
                mean + gate * correction[..., 0, :],
                largest + gate * F.softplus(correction[..., 1, :]),
                smallest - gate * F.softplus(correction[..., 2, :]),
            ],
            dim=-2,
        )


@auto_docstring
class Chronos3PreTrainedModel(PreTrainedModel):
    config: Chronos3Config
    base_model_prefix = "model"
    main_input_name = "past_values"
    _no_split_modules = ["Chronos3EncoderLayer"]
    _supports_sdpa = True
    _supports_flex_attn = True
    _keep_in_fp32_modules = ["shared", "input_patch_embedding", "final_layer_norm"]
    _can_record_outputs = {
        "hidden_states": Chronos3EncoderLayer,
        "attentions": Chronos3Attention,
    }

    def _init_weights(self, module: nn.Module):
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            init.normal_(module.weight, 0.0, std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, 0.0, std)
        elif isinstance(module, Chronos3RMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, Chronos3SeriesPhase):
            init.zeros_(module.signal)
        elif isinstance(module, Chronos3Attention) and module.logn_gain is not None:
            init.ones_(module.logn_gain)
        elif isinstance(module, Chronos3AggregationHead):
            for query in module.queries:
                init.zeros_(query)
        # Re-populate non-persistent buffers after meta-device loading.
        if isinstance(module, (Chronos3RotaryEmbedding, Chronos3SeriesPhase, Chronos3ModelForPrediction)):
            for name, value in module.initial_buffers().items():
                buf = getattr(module, name)
                init.copy_(buf, value.to(device=buf.device, dtype=buf.dtype))


@auto_docstring
class Chronos3Model(Chronos3PreTrainedModel):
    """Chronos-3 encoder backbone returning hidden states and instance normalization statistics."""

    def __init__(self, config: Chronos3Config):
        super().__init__(config)
        self.config = config
        self.shared = nn.Embedding(2 if config.use_reg_token else 1, config.hidden_size)
        self.input_patch_embedding = Chronos3ResidualBlock(
            config,
            input_dims=3 * config.patch_size,
            hidden_dims=config.intermediate_size,
            output_dims=config.hidden_size,
            dropout_rate=config.hidden_dropout,
        )
        self.patch = Chronos3Patch(config.patch_size)
        self.instance_norm = Chronos3InstanceNorm(use_arcsinh=config.use_arcsinh)
        self.rotary_emb = Chronos3RotaryEmbedding(config)
        self.layers = nn.ModuleList(
            [Chronos3EncoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.final_layer_norm = Chronos3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

        self.text = Chronos3TextPrefix(config) if config.text_embed_dim is not None else None
        self.frame = Chronos3FrameToken(config) if config.text_embed_dim is not None else None
        self.post_init()

    def _time_encoding(
        self, start: int, length: int, batch_size: int, patch_size: int, device: torch.device
    ) -> torch.Tensor:
        steps = torch.arange(start, start + length, device=device, dtype=torch.float32)
        num_patches = length // patch_size
        steps = steps.reshape(1, num_patches, patch_size).expand(batch_size, -1, -1)
        return steps.div(self.config.time_encoding_scale).to(self.dtype)

    def _prepare_patched_context(
        self,
        past_values: torch.Tensor,
        past_observed_mask: torch.Tensor | None,
        scale_hints: torch.Tensor | None = None,
        norm_skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        if past_observed_mask is not None:
            past_values = torch.where(past_observed_mask > 0, past_values, torch.nan)
        observed_mask = (
            past_observed_mask.to(past_values.dtype)
            if past_observed_mask is not None
            else (~torch.isnan(past_values)).to(past_values.dtype)
        )
        length = self.config.context_length
        past_values, observed_mask = past_values[..., -length:], observed_mask[..., -length:]
        normed_context, loc_scale = self.instance_norm(
            past_values,
            scale_hints=scale_hints,
            scale_hint_distance=self.config.scale_hint_distance,
            skip=norm_skip,
        )
        normed_context, observed_mask = normed_context.to(self.dtype), observed_mask.to(self.dtype)

        patched_context = self.patch(normed_context)
        patched_mask = torch.nan_to_num(self.patch(observed_mask), nan=0.0)
        patched_context = torch.where(patched_mask > 0.0, patched_context, 0.0)
        patch_attention_mask = patched_mask.sum(dim=-1) > 0
        batch_size, num_patches = patch_attention_mask.shape
        patch_size = self.config.patch_size
        time_enc = self._time_encoding(
            -num_patches * patch_size, num_patches * patch_size, batch_size, patch_size, past_values.device
        )
        return torch.cat([time_enc, patched_context, patched_mask], dim=-1), patch_attention_mask, loc_scale

    def _prepare_patched_future(
        self,
        future_covariates: torch.Tensor | None,
        future_covariates_mask: torch.Tensor | None,
        loc_scale: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        num_output_patches: int,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        patch_size = self.config.patch_size
        horizon = num_output_patches * patch_size
        if future_covariates is not None:
            future_covariates, _ = self.instance_norm(future_covariates, loc_scale=loc_scale)
            future_covariates = future_covariates.to(self.dtype)
            check_nans = future_covariates_mask is not None
            if future_covariates_mask is None:
                future_covariates_mask = (~torch.isnan(future_covariates)).to(future_covariates.dtype)
            future_covariates = torch.where(future_covariates_mask > 0.0, future_covariates, 0.0)
            if check_nans and torch.isnan(future_covariates).any():
                raise ValueError("future_covariates contains NaNs that future_covariates_mask does not mask")
            pad = horizon - future_covariates.shape[-1]
            future_covariates = F.pad(future_covariates, (0, pad))
            future_covariates_mask = F.pad(future_covariates_mask.to(future_covariates.dtype), (0, pad))
            covariates = future_covariates.reshape(batch_size, num_output_patches, patch_size)
            covariates_mask = future_covariates_mask.reshape(batch_size, num_output_patches, patch_size)
        else:
            covariates = torch.zeros(batch_size, num_output_patches, patch_size, device=device, dtype=self.dtype)
            covariates_mask = torch.zeros_like(covariates)
        time_enc = self._time_encoding(0, horizon, batch_size, patch_size, device)
        return torch.cat([time_enc, covariates, covariates_mask], dim=-1), covariates_mask

    def _encode_inputs(
        self,
        past_values: torch.Tensor,
        past_observed_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        future_covariates_mask: torch.Tensor | None = None,
        num_output_patches: int = 1,
        text_embeds: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        scale_hints: torch.Tensor | None = None,
        row_tags: torch.Tensor | None = None,
        num_output_positions: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        torch.Tensor,
    ]:
        past_values = past_values if past_values.is_floating_point() else past_values.float()
        if future_covariates is not None and not future_covariates.is_floating_point():
            future_covariates = future_covariates.float()

        input_device = past_values.device
        batch_size = past_values.shape[0]
        singleton_groups = group_ids is None and not self.training
        if group_ids is None:
            group_ids = torch.arange(batch_size, dtype=torch.long, device=input_device)

        norm_skip = row_tags.to(input_device) >= 0 if row_tags is not None else None
        patched_context, patched_context_mask, loc_scale = self._prepare_patched_context(
            past_values, past_observed_mask, scale_hints=scale_hints, norm_skip=norm_skip
        )
        inputs_embeds = self.input_patch_embedding(patched_context)
        attention_mask = patched_context_mask.to(self.dtype)

        if self.config.use_reg_token:
            reg_ids = torch.ones((batch_size, 1), dtype=torch.long, device=inputs_embeds.device)
            inputs_embeds = torch.cat([inputs_embeds, self.shared(reg_ids).to(inputs_embeds.dtype)], dim=-2)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(batch_size, 1)], dim=-1)

        patched_future, covariates_mask = self._prepare_patched_future(
            future_covariates, future_covariates_mask, loc_scale, num_output_patches, batch_size, input_device
        )
        inputs_embeds = torch.cat([inputs_embeds, self.input_patch_embedding(patched_future)], dim=-2)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones(batch_size, num_output_patches)], dim=-1)
        position_ids = torch.arange(inputs_embeds.shape[1], device=input_device).expand(batch_size, -1)

        num_text_tokens = 0
        if self.text is not None and self.frame is not None:
            context_for_frame = (
                torch.where(past_observed_mask.bool(), past_values, torch.nan)
                if past_observed_mask is not None
                else past_values
            )
            frame = self.frame(loc_scale, context_for_frame[..., -self.config.context_length :], self.dtype)
            parts = [
                self.text(None, None, batch_size, self.dtype, input_device),
                self.text(text_embeds, text_mask, batch_size, self.dtype, input_device, row_tags=row_tags),
                (frame, torch.ones(batch_size, 1, dtype=torch.bool, device=input_device)),
            ]

            text_tokens = torch.cat([tokens for tokens, _ in parts], dim=1)
            text_attn_mask = torch.cat([mask for _, mask in parts], dim=1).to(self.dtype)
            num_text_tokens = text_tokens.shape[1]

            inputs_embeds = torch.cat([text_tokens, inputs_embeds], dim=-2)
            attention_mask = torch.cat([text_attn_mask, attention_mask], dim=-1)

            anchor = (
                _first_observed_position(
                    patched_context_mask, position_ids, group_ids, self.config.anchor_skips_unobserved_rows
                )
                - 1
            )
            position_ids = torch.cat([anchor.unsqueeze(1).expand(batch_size, num_text_tokens), position_ids], dim=-1)

        dtype = inputs_embeds.dtype
        seq_len = attention_mask.shape[1]
        use_flex = (
            self.config._attn_implementation == "flex_attention"
            and create_block_mask is not None  # trf-ignore: TRF051
        )
        if use_flex:
            keep_mask = attention_mask > 0
            time_mask = _build_flex_time_mask(keep_mask, seq_len)
            last_time_mask = (
                _build_flex_time_mask(keep_mask, num_output_positions)
                if num_output_positions is not None and num_output_positions < seq_len
                else time_mask
            )
            group_time_mask = None
            last_group_time_mask = None
            if not singleton_groups:
                group_time_mask = _build_flex_group_mask(group_ids, keep_mask, seq_len)
                last_group_time_mask = (
                    _build_flex_group_mask(group_ids, keep_mask, num_output_positions, seq_len - num_output_positions)
                    if num_output_positions is not None and num_output_positions < seq_len
                    else group_time_mask
                )
        else:
            time_mask = ((1.0 - attention_mask.to(dtype)) * torch.finfo(dtype).min)[:, None, None, :]
            last_time_mask = time_mask
            group_time_mask = None
            if not singleton_groups:
                same_group = (group_ids[:, None] == group_ids[None, :]).to(attention_mask.dtype)
                group_time_mask = torch.einsum("qb,bt->tqb", same_group, attention_mask).contiguous()[:, None]
                mask_dtype = group_time_mask.dtype if torch.is_floating_point(group_time_mask) else dtype
                group_time_mask = (1.0 - group_time_mask) * torch.finfo(mask_dtype).min
            last_group_time_mask = group_time_mask
        time_logn, group_logn = _compute_query_logn(
            group_ids, attention_mask, num_output_patches, self.config.logn_ref_time, self.config.logn_ref_group
        )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        hidden_states = self.dropout(inputs_embeds)

        for i, layer in enumerate(self.layers):
            is_last = i == len(self.layers) - 1
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=last_time_mask if is_last else time_mask,
                group_time_mask=last_group_time_mask if is_last else group_time_mask,
                time_query_logn=time_logn,
                group_query_logn=group_logn,
                context_mask=patched_context_mask,
                offset=num_text_tokens,
                num_output_positions=num_output_positions if is_last else None,
                angles_from_input=is_last,
                **kwargs,
            )

        hidden_states = self.dropout(self.final_layer_norm(hidden_states))
        return hidden_states, loc_scale, covariates_mask

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        past_values: torch.Tensor,
        past_observed_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        future_covariates_mask: torch.Tensor | None = None,
        num_output_patches: int = 1,
        text_embeds: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        scale_hints: torch.Tensor | None = None,
        row_tags: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Chronos3Output:
        r"""
        past_values (`torch.Tensor` of shape `(batch_size, context_length)`):
            Historical time series values (`NaN` where missing).
        past_observed_mask (`torch.Tensor` of shape `(batch_size, context_length)`, *optional*):
            Mask indicating observed steps (`1` = observed, `0` = missing). Defaults to `~torch.isnan(past_values)`.
        group_ids (`torch.Tensor` of shape `(batch_size,)`, *optional*):
            Rows sharing an ID belong to the same multivariate group and attend to each other via group attention.
        future_covariates (`torch.Tensor` of shape `(batch_size, future_length)`, *optional*):
            Known future covariate values (`NaN` where unknown).
        future_covariates_mask (`torch.Tensor` of shape `(batch_size, future_length)`, *optional*):
            Mask for `future_covariates` (`1` = known, `0` = unknown).
        num_output_patches (`int`, *optional*, defaults to 1):
            Number of forecast output patches.
        text_embeds (`torch.Tensor` of shape `(batch_size, num_slots, text_embed_dim)`, *optional*):
            Precomputed text embeddings (e.g. from `Qwen/Qwen3-Embedding-0.6B`).
        text_mask (`torch.Tensor` of shape `(batch_size, num_slots)`, *optional*):
            Boolean mask indicating populated slots in `text_embeds`.
        scale_hints (`torch.Tensor` of shape `(batch_size, num_hints)`, *optional*):
            Raw values mentioned in text used to rescale far-away series.
        row_tags (`torch.Tensor` of shape `(batch_size,)`, *optional*):
            Integer statement-type tags for position rows (`-1` for regular series).
        """
        hidden_states, loc_scale, _ = self._encode_inputs(
            past_values=past_values,
            past_observed_mask=past_observed_mask,
            group_ids=group_ids,
            future_covariates=future_covariates,
            future_covariates_mask=future_covariates_mask,
            num_output_patches=num_output_patches,
            text_embeds=text_embeds,
            text_mask=text_mask,
            scale_hints=scale_hints,
            row_tags=row_tags,
            **kwargs,
        )
        return Chronos3Output(last_hidden_state=hidden_states, loc=loc_scale[0], scale=loc_scale[1])


@auto_docstring
class Chronos3ModelForPrediction(Chronos3PreTrainedModel):
    """Chronos-3 forecasting model with monotone quantile head and optional aggregation head."""

    _keep_in_fp32_modules = ["shared", "input_patch_embedding", "output_patch_embedding", "final_layer_norm"]

    def __init__(self, config: Chronos3Config):
        super().__init__(config)
        self.model = Chronos3Model(config)
        self.num_quantiles = len(config.quantiles)
        self.median_index = list(config.quantiles).index(0.5)
        buffers = self.initial_buffers()
        self.quantiles = nn.Buffer(buffers["quantiles"], persistent=False)
        self.quantile_increment_scale = nn.Buffer(buffers["quantile_increment_scale"], persistent=False)
        self.output_patch_embedding = Chronos3ResidualBlock(
            config,
            input_dims=config.hidden_size,
            hidden_dims=config.intermediate_size,
            output_dims=self.num_quantiles * config.patch_size,
            dropout_rate=config.hidden_dropout,
        )
        self.aggregation_head = (
            Chronos3AggregationHead(config, self.num_quantiles) if config.use_aggregation_head else None
        )
        self.post_init()

    def initial_buffers(self) -> dict[str, torch.Tensor]:
        quantiles = list(self.config.quantiles)
        gaps = torch.special.ndtri(torch.tensor(quantiles, dtype=torch.float64)).diff() / math.log(2.0)
        median_idx = self.median_index
        increment_scale = torch.cat([gaps[:median_idx], gaps.new_zeros(1), gaps[median_idx:]]).to(torch.float32)
        return {
            "quantiles": torch.tensor(quantiles, dtype=torch.float32),
            "quantile_increment_scale": increment_scale,
        }

    @torch.compiler.disable
    def _monotone_quantiles(self, head_output: torch.Tensor) -> torch.Tensor:
        median_idx = self.median_index
        head_output = head_output.float()
        median = head_output[:, median_idx : median_idx + 1]
        increments = F.softplus(head_output) * self.quantile_increment_scale.float()[:, None]
        upper = median + increments[:, median_idx + 1 :].cumsum(dim=1)
        lower = median - increments[:, :median_idx].flip(1).cumsum(dim=1).flip(1)
        return torch.cat([lower, median, upper], dim=1)

    def _quantile_loss(
        self,
        quantile_preds: torch.Tensor,
        future_values: torch.Tensor,
        future_observed_mask: torch.Tensor | None,
        loc_scale: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        covariates_mask: torch.Tensor,
    ) -> torch.Tensor:
        target, _ = self.model.instance_norm(future_values, loc_scale=loc_scale)
        target = target.unsqueeze(1).to(self.device)
        target_mask = (
            future_observed_mask.unsqueeze(1).to(self.device)
            if future_observed_mask is not None
            else ~torch.isnan(target)
        ).float()
        target = torch.where(target_mask > 0.0, target, 0.0)
        pad = quantile_preds.shape[-1] - target.shape[-1]
        target = F.pad(target, (0, pad))
        target_mask = F.pad(target_mask, (0, pad))
        quantiles = self.quantiles.view(1, -1, 1)
        loss = 2.0 * torch.abs((target - quantile_preds) * ((target <= quantile_preds).float() - quantiles))
        loss_mask = target_mask * (1.0 - covariates_mask.reshape(covariates_mask.shape[0], 1, -1))
        return (loss * loss_mask).mean(dim=-1).sum(dim=-1).mean()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        past_values: torch.Tensor,
        past_observed_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        future_covariates_mask: torch.Tensor | None = None,
        num_output_patches: int = 1,
        future_values: torch.Tensor | None = None,
        future_observed_mask: torch.Tensor | None = None,
        aggregation_mask: torch.Tensor | None = None,
        text_embeds: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        scale_hints: torch.Tensor | None = None,
        row_tags: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Chronos3OutputForPrediction:
        r"""
        past_values (`torch.Tensor` of shape `(batch_size, context_length)`):
            Historical time series values (`NaN` where missing).
        past_observed_mask (`torch.Tensor` of shape `(batch_size, context_length)`, *optional*):
            Mask indicating observed steps (`1` = observed, `0` = missing). Defaults to `~torch.isnan(past_values)`.
        group_ids (`torch.Tensor` of shape `(batch_size,)`, *optional*):
            Rows sharing an ID belong to the same multivariate group and attend to each other via group attention.
        future_covariates (`torch.Tensor` of shape `(batch_size, future_length)`, *optional*):
            Known future covariate values (`NaN` where unknown).
        future_covariates_mask (`torch.Tensor` of shape `(batch_size, future_length)`, *optional*):
            Mask for `future_covariates` (`1` = known, `0` = unknown).
        num_output_patches (`int`, *optional*, defaults to 1):
            Number of forecast output patches.
        future_values (`torch.Tensor` of shape `(batch_size, future_length)`, *optional*):
            Target future values for computing the training loss.
        future_observed_mask (`torch.Tensor` of shape `(batch_size, future_length)`, *optional*):
            Mask for `future_values` (`1` = observed, `0` = missing).
        aggregation_mask (`torch.Tensor` of shape `(batch_size, num_masks, future_length)`, *optional*):
            Masks over forecast steps for predicting sum, max, and min quantiles (requires `use_aggregation_head=True`).
        text_embeds (`torch.Tensor` of shape `(batch_size, num_slots, text_embed_dim)`, *optional*):
            Precomputed text embeddings (e.g. from `Qwen/Qwen3-Embedding-0.6B`).
        text_mask (`torch.Tensor` of shape `(batch_size, num_slots)`, *optional*):
            Boolean mask indicating populated slots in `text_embeds`.
        scale_hints (`torch.Tensor` of shape `(batch_size, num_hints)`, *optional*):
            Raw values mentioned in text used to rescale far-away series.
        row_tags (`torch.Tensor` of shape `(batch_size,)`, *optional*):
            Integer statement-type tags for position rows (`-1` for regular series).
        """
        if num_output_patches < 1:
            raise ValueError(f"num_output_patches must be >= 1, found {num_output_patches}")
        if future_values is not None and not future_values.is_floating_point():
            future_values = future_values.float()

        hidden_states, loc_scale, covariates_mask = self.model._encode_inputs(
            past_values=past_values,
            past_observed_mask=past_observed_mask,
            group_ids=group_ids,
            future_covariates=future_covariates,
            future_covariates_mask=future_covariates_mask,
            num_output_patches=num_output_patches,
            text_embeds=text_embeds,
            text_mask=text_mask,
            scale_hints=scale_hints,
            row_tags=row_tags,
            num_output_positions=num_output_patches,
            **kwargs,
        )
        batch_size = hidden_states.shape[0]
        forecast_embeds = hidden_states[:, -num_output_patches:]
        raw_quantiles = self.output_patch_embedding(forecast_embeds)
        raw_quantiles = raw_quantiles.reshape(
            batch_size, num_output_patches, self.num_quantiles, self.config.patch_size
        )
        raw_quantiles = raw_quantiles.permute(0, 2, 1, 3).reshape(batch_size, self.num_quantiles, -1)
        quantile_preds = self._monotone_quantiles(raw_quantiles)

        loss = None
        if future_values is not None:
            loss = self._quantile_loss(quantile_preds, future_values, future_observed_mask, loc_scale, covariates_mask)
            quantile_preds = quantile_preds.detach()

        aggregate_preds = None
        if aggregation_mask is not None:
            if self.aggregation_head is None:
                raise ValueError("aggregation_mask requires use_aggregation_head=True")

            horizon = quantile_preds.shape[-1]
            mask = F.pad((aggregation_mask > 0).float(), (0, horizon - aggregation_mask.shape[-1]))
            mask = mask * (1.0 - covariates_mask.reshape(batch_size, 1, -1).float())

            target = None
            if future_values is not None:
                target = future_values.to(device=self.device, dtype=torch.float32)
                target = F.pad(target, (0, horizon - target.shape[-1]), value=torch.nan)
                if future_observed_mask is not None:
                    obs_mask = F.pad(
                        future_observed_mask.to(self.device) > 0, (0, horizon - future_observed_mask.shape[-1])
                    )
                    target = torch.where(obs_mask, target, torch.nan)
                mask = mask * ~torch.isnan(target)[:, None]

            num_steps = mask.sum(-1)
            per_step = _masked_aggregates(quantile_preds.detach(), mask, self.config.use_arcsinh)
            agg_norm = self.aggregation_head(forecast_embeds, mask, per_step_aggregates=per_step)

            if target is not None:
                norm_target, _ = self.model.instance_norm(target, loc_scale=loc_scale)
                agg_targets = _masked_aggregates(norm_target[:, None], mask, self.config.use_arcsinh)
                agg_loss = _aggregate_loss(agg_norm, agg_targets, num_steps, self.quantiles)
                loss = agg_loss if loss is None else loss + agg_loss
                agg_norm = agg_norm.detach()

            if not self.training:
                mean_agg, largest_agg, smallest_agg = agg_norm.unbind(-2)
                agg_norm = torch.stack(
                    [torch.minimum(torch.maximum(mean_agg, smallest_agg), largest_agg), largest_agg, smallest_agg],
                    dim=-2,
                )

            unscaled_agg = self.model.instance_norm.inverse(agg_norm.flatten(1), loc_scale).view_as(agg_norm)
            aggregate_preds = torch.cat(
                [unscaled_agg[:, :, :1] * num_steps[..., None, None], unscaled_agg[:, :, 1:]], dim=2
            )
            if not self.training:
                aggregate_preds = aggregate_preds.cummax(dim=-1).values

        quantile_preds = self.model.instance_norm.inverse(quantile_preds.flatten(1), loc_scale)
        quantile_preds = quantile_preds.view(batch_size, self.num_quantiles, -1)
        if not self.training:
            quantile_preds = quantile_preds.cummax(dim=1).values

        return Chronos3OutputForPrediction(
            loss=loss,
            quantile_preds=quantile_preds,
            aggregate_preds=aggregate_preds,
            loc=loc_scale[0],
            scale=loc_scale[1],
        )


__all__ = [
    "Chronos3Config",
    "Chronos3Model",
    "Chronos3ModelForPrediction",
    "Chronos3Output",
    "Chronos3OutputForPrediction",
    "Chronos3PreTrainedModel",
]
