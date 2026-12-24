# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# The point cloud encoder is adapted from Sonata (https://github.com/facebookresearch/sonata), which is
# Copyright (c) Meta Platforms, Inc. and affiliates, and is licensed under the Apache License, Version 2.0.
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

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...generation import GenerationMixin
from ...masking_utils import create_bidirectional_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, torch_compilable_check
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..auto import CONFIG_MAPPING, AutoConfig, AutoModel
from ..swin.modeling_swin import SwinDropPath
from ..vit.modeling_vit import eager_attention_forward


# Voxel coordinates are packed in a single int64 key, with this many bits per axis.
COORDINATE_BITS = 17

# Language model of SpatialLM1.1-Qwen-0.5B
QWEN_TEXT_CONFIG = {
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "max_window_layers": 21,
    "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "tie_word_embeddings": True,
    "use_cache": False,
}

# Language model of SpatialLM1.1-Llama-1B
LLAMA_TEXT_CONFIG = {
    "vocab_size": 128256,
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 16,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {
        "rope_type": "llama3",
        "rope_theta": 500000.0,
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
    },
    "bos_token_id": 128000,
    "eos_token_id": [128001, 128008, 128009],
    "tie_word_embeddings": True,
    "use_cache": False,
}


@auto_docstring(checkpoint="manycore-research/SpatialLM1.1-Qwen-0.5B")
@strict
class SpatialLMPointConfig(PreTrainedConfig):
    r"""
    num_channels (`int`, *optional*, defaults to 6):
        Number of features per point: the `xyz` position followed by the `rgb` color.
    hidden_sizes (`list[int]`, *optional*, defaults to `[48, 96, 192, 384, 512]`):
        Dimensionality of each stage. The voxel grid is downsampled by 2 between two stages.
    depths (`list[int]`, *optional*, defaults to `[3, 3, 3, 12, 3]`):
        Number of layers in each stage.
    num_attention_heads (`list[int]`, *optional*, defaults to `[3, 6, 12, 24, 32]`):
        Number of attention heads in each stage.
    patch_size (`int`, *optional*, defaults to 1024):
        Number of consecutive points, along a space-filling curve, that attend to each other.
    serialization_orders (`list[str]`, *optional*, defaults to `["z", "z-trans", "hilbert", "hilbert-trans"]`):
        Space-filling curves used to order the points. Successive layers of a stage cycle through them.
    num_bins (`int`, *optional*, defaults to 1280):
        Number of voxels along each axis of the input grid.
    """

    model_type = "spatiallm_point"
    base_config_key = "point_config"
    attribute_map = {
        "in_channels": "num_channels",
        "enc_channels": "hidden_sizes",
        "enc_depths": "depths",
        "enc_num_head": "num_attention_heads",
        "order": "serialization_orders",
    }

    num_channels: int = 6
    hidden_sizes: list[int] | tuple[int, ...] = (48, 96, 192, 384, 512)
    depths: list[int] | tuple[int, ...] = (3, 3, 3, 12, 3)
    num_attention_heads: list[int] | tuple[int, ...] = (3, 6, 12, 24, 32)
    patch_size: int = 1024
    mlp_ratio: int | float = 4
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    attention_probs_dropout_prob: float | int = 0.0
    drop_path_rate: float | int = 0.3
    serialization_orders: list[str] | tuple[str, ...] = ("z", "z-trans", "hilbert", "hilbert-trans")
    num_bins: int = 1280
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        # The original configs have one patch size and one stride per stage, always the same
        patch_sizes, strides = kwargs.pop("enc_patch_size", None), kwargs.pop("stride", None)
        if len(set(patch_sizes or [])) > 1 or set(strides or [2]) != {2}:
            raise ValueError("The stages of the encoder must have the same patch size, and be downsampled by 2.")
        if patch_sizes is not None:
            self.patch_size = patch_sizes[0]
        for key in ("enc_mode", "mask_token"):
            kwargs.pop(key, None)
        super().__post_init__(**kwargs)

    @property
    def hidden_size(self):
        return self.hidden_sizes[-1]

    @property
    def num_hidden_layers(self):
        return sum(self.depths)

    @property
    def downsampling_ratio(self):
        return 2 ** (len(self.depths) - 1)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if not len(self.hidden_sizes) == len(self.depths) == len(self.num_attention_heads):
            raise ValueError("`hidden_sizes`, `depths` and `num_attention_heads` must have one value per stage.")
        if any(size % heads for size, heads in zip(self.hidden_sizes, self.num_attention_heads)):
            raise ValueError("`hidden_sizes` must be multiples of `num_attention_heads`.")
        unknown_orders = set(self.serialization_orders) - {"z", "z-trans", "hilbert", "hilbert-trans"}
        if unknown_orders:
            raise ValueError(f"Unknown `serialization_orders`: {sorted(unknown_orders)}.")


def pop_original_params(config: PreTrainedConfig, text_model_type: str, kwargs: dict):
    """
    Read the parameters of the original checkpoints from `kwargs`: their configs are flat, so the parameters of the language
    model are not in a `text_config`.
    """
    # SpatialLM1.0 has the same `model_type`s but another encoder
    if (point_backbone := kwargs.pop("point_backbone", "sonata")) != "sonata":
        raise ValueError(f"Only the `sonata` encoder of SpatialLM1.1 is supported, got `{point_backbone}`.")
    if (projector := kwargs.pop("projector", "mlp")) != "mlp":
        raise ValueError(f"Only the `mlp` projector is supported, got `{projector}`.")
    for key in ("point_start_token_id", "point_end_token_id"):
        kwargs.pop(key, None)

    if config.text_config is None and "vocab_size" in kwargs:
        text_config_class = CONFIG_MAPPING[text_model_type]
        text_params = [*inspect.signature(text_config_class.__init__).parameters, "rope_scaling", "rope_theta"]
        text_kwargs = {key: kwargs.pop(key) for key in text_params if key in kwargs}
        config.text_config = text_config_class(**text_kwargs, tie_word_embeddings=config.tie_word_embeddings)


@auto_docstring(checkpoint="manycore-research/SpatialLM1.1-Qwen-0.5B")
@strict
class SpatialLMConfig(PreTrainedConfig):
    r"""
    point_config (`Union[dict, SpatialLMPointConfig]`, *optional*):
        The config object or dictionary of the point cloud encoder.
    point_token_id (`int`, *optional*, defaults to 151654):
        The token index marking the positions of the point cloud features in the prompt.

    Example:

    ```python
    >>> from transformers import SpatialLMConfig, SpatialLMForConditionalGeneration

    >>> # Initializing a SpatialLM1.1-Qwen-0.5B style configuration
    >>> configuration = SpatialLMConfig()

    >>> # Initializing a model (with random weights) from that configuration
    >>> model = SpatialLMForConditionalGeneration(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "spatiallm"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=AutoConfig, model_type="qwen2", init_kwargs=QWEN_TEXT_CONFIG),
        "point_config": SpatialLMPointConfig,
    }

    text_config: dict | PreTrainedConfig | None = None
    point_config: dict | PreTrainedConfig | None = None
    point_token_id: int = 151654
    projector_hidden_act: str = "gelu"
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        # The model type of the original checkpoints gives the language model, also when they are loaded with this class
        is_llama = kwargs.get("model_type") == "spatiallm_llama"
        pop_original_params(self, "llama" if is_llama else "qwen2", kwargs)
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="manycore-research/SpatialLM1.1-Qwen-0.5B")
@strict
class SpatialLMQwenConfig(PreTrainedConfig):
    r"""
    point_config (`Union[dict, SpatialLMPointConfig]`, *optional*):
        The config object or dictionary of the point cloud encoder.
    point_token_id (`int`, *optional*, defaults to 151654):
        The token index marking the positions of the point cloud features in the prompt.
    """

    model_type = "spatiallm_qwen"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=AutoConfig, model_type="qwen2", init_kwargs=QWEN_TEXT_CONFIG),
        "point_config": SpatialLMPointConfig,
    }

    text_config: dict | PreTrainedConfig | None = None
    point_config: dict | PreTrainedConfig | None = None
    point_token_id: int = 151654
    projector_hidden_act: str = "gelu"
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        pop_original_params(self, "qwen2", kwargs)
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="manycore-research/SpatialLM1.1-Llama-1B")
@strict
class SpatialLMLlamaConfig(PreTrainedConfig):
    r"""
    point_config (`Union[dict, SpatialLMPointConfig]`, *optional*):
        The config object or dictionary of the point cloud encoder.
    point_token_id (`int`, *optional*, defaults to 128013):
        The token index marking the positions of the point cloud features in the prompt.
    """

    model_type = "spatiallm_llama"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=AutoConfig, model_type="llama", init_kwargs=LLAMA_TEXT_CONFIG),
        "point_config": SpatialLMPointConfig,
    }

    text_config: dict | PreTrainedConfig | None = None
    point_config: dict | PreTrainedConfig | None = None
    point_token_id: int = 128013
    projector_hidden_act: str = "gelu"
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        pop_original_params(self, "llama", kwargs)
        super().__post_init__(**kwargs)


def pack_coordinates(coordinates: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
    """Pack `(batch, x, y, z)` in one integer, whose order is the lexicographic order of the tuples."""
    x, y, z = coordinates.unbind(-1)
    keys = (batch_index << COORDINATE_BITS) | x
    keys = (keys << COORDINATE_BITS) | y
    return (keys << COORDINATE_BITS) | z


def unpack_coordinates(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of `pack_coordinates`."""
    mask = (1 << COORDINATE_BITS) - 1
    coordinates = torch.stack(
        [(keys >> (2 * COORDINATE_BITS)) & mask, (keys >> COORDINATE_BITS) & mask, keys & mask], dim=-1
    )
    return coordinates, keys >> (3 * COORDINATE_BITS)


def z_order_encode(coordinates: torch.Tensor) -> torch.Tensor:
    """Position of each voxel on the Z-order curve: the bits of `x`, `y` and `z` are interleaved."""
    x, y, z = coordinates.unbind(-1)
    code = torch.zeros_like(x)
    for bit in range(COORDINATE_BITS):
        mask = 1 << bit
        code |= ((x & mask) << (2 * bit + 2)) | ((y & mask) << (2 * bit + 1)) | ((z & mask) << (2 * bit))
    return code


def hilbert_encode(coordinates: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """
    Position of each voxel on the Hilbert curve filling a cube of side `2**depth`, from "Programming the Hilbert curve"
    (Skilling, 2004). Each voxel has its own `depth`.
    """
    axes = list(coordinates.unbind(-1))
    for bit in reversed(range(COORDINATE_BITS)):
        # Without lower bits, the bits above the depth leave the axes unchanged
        lower_bits = torch.where(bit < depth, (1 << bit) - 1, 0)
        for i in range(3):
            is_set = ((axes[i] >> bit) & 1).bool()
            # Invert the lower bits of the first axis where the bit is set, exchange them with the current axis elsewhere
            exchanged = (axes[0] ^ axes[i]) & lower_bits
            first_axis = torch.where(is_set, axes[0] ^ lower_bits, axes[0] ^ exchanged)
            if i > 0:
                axes[i] = torch.where(is_set, axes[i], axes[i] ^ exchanged)
            axes[0] = first_axis
    code = z_order_encode(torch.stack(axes, dim=-1))
    # Gray code to binary
    for shift in (32, 16, 8, 4, 2, 1):
        code = code ^ (code >> shift)
    return code


@dataclass
class SpatialLMPointGrid:
    """
    Structure of a batch of voxelized point clouds, shared by all the layers of a stage. The points of the whole batch are
    concatenated along the first dimension.

    Args:
        orders (`list[torch.LongTensor]`):
            For each serialization order, the permutation sorting the points along the curve.
        patch_index (`torch.LongTensor` of shape `(num_patches, patch_size)`):
            Serialized points in each attention patch.
        is_first_occurrence (`torch.BoolTensor` of shape `(num_patches, patch_size)`):
            Entries of `patch_index` to read the output of each point from, since a point can be in two patches.
        attention_mask (`torch.Tensor`, *optional*):
            Mask of the padding in `patch_index`, in the format expected by the attention implementation.
        neighbor_index (`torch.LongTensor` of shape `(27, num_points)`):
            Point in each of the 3x3x3 neighboring voxels, or `num_points` if the voxel is empty.
    """

    orders: list[torch.LongTensor]
    patch_index: torch.LongTensor
    is_first_occurrence: torch.BoolTensor
    attention_mask: torch.Tensor | None
    neighbor_index: torch.LongTensor


class SpatialLMSparseConv3d(nn.Module):
    """
    3x3x3 convolution evaluated only at the occupied voxels, where empty voxels count as zeros (a "submanifold sparse
    convolution").
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size, 3, 3, 3, hidden_size))
        self.bias = nn.Parameter(torch.empty(hidden_size))

    def forward(self, hidden_states: torch.Tensor, neighbor_index: torch.LongTensor) -> torch.Tensor:
        # Empty voxels read the additional row of zeros
        hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, 1))
        output = self.bias
        # One neighbor at a time, as gathering all of them takes 27 times the memory of the hidden states
        for weight, index in zip(self.weight.flatten(1, 3).unbind(1), neighbor_index):
            output = output + nn.functional.linear(hidden_states[index], weight)
        return output


class SpatialLMPointEmbeddings(nn.Module):
    def __init__(self, config: SpatialLMPointConfig):
        super().__init__()
        self.projection = nn.Linear(config.num_channels, config.hidden_sizes[0])
        self.norm = nn.LayerNorm(config.hidden_sizes[0], eps=config.layer_norm_eps)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, point_values: torch.Tensor) -> torch.Tensor:
        return self.activation_fn(self.norm(self.projection(point_values)))


class SpatialLMPointPositionalEncoding(nn.Module):
    """Convolution over the neighboring voxels, which makes the hidden states aware of the local geometry."""

    def __init__(self, config: SpatialLMPointConfig, stage_idx: int):
        super().__init__()
        hidden_size = config.hidden_sizes[stage_idx]
        self.conv = SpatialLMSparseConv3d(hidden_size)
        self.projection = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor, neighbor_index: torch.LongTensor) -> torch.Tensor:
        return self.norm(self.projection(self.conv(hidden_states, neighbor_index)))


class SpatialLMPointAttention(nn.Module):
    """Attention within patches of points that are consecutive along a space-filling curve."""

    def __init__(self, config: SpatialLMPointConfig, stage_idx: int, order_idx: int):
        super().__init__()
        self.config = config
        self.order_idx = order_idx
        hidden_size = config.hidden_sizes[stage_idx]
        self.num_attention_heads = config.num_attention_heads[stage_idx]
        self.head_dim = hidden_size // self.num_attention_heads
        self.attention_dropout = config.attention_probs_dropout_prob
        self.scaling = self.head_dim**-0.5
        self.is_causal = False

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self, hidden_states: torch.Tensor, grid: SpatialLMPointGrid, **kwargs: Unpack[TransformersKwargs]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        order = grid.orders[self.order_idx]
        patches = hidden_states[order[grid.patch_index]]
        input_shape = patches.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(patches).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(patches).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(patches).view(hidden_shape).transpose(1, 2)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        patches, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            grid.attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        patches = self.o_proj(patches.reshape(*input_shape, -1).contiguous())
        hidden_states = torch.empty_like(hidden_states).index_copy(0, order, patches[grid.is_first_occurrence])
        return hidden_states, attn_weights


class SpatialLMPointMLP(nn.Module):
    def __init__(self, config: SpatialLMPointConfig, stage_idx: int):
        super().__init__()
        hidden_size = config.hidden_sizes[stage_idx]
        intermediate_size = int(hidden_size * config.mlp_ratio)
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class SpatialLMDropPath(SwinDropPath):
    pass


class SpatialLMPointLayer(GradientCheckpointingLayer):
    def __init__(self, config: SpatialLMPointConfig, stage_idx: int, layer_idx: int, drop_path_rate: float):
        super().__init__()
        hidden_size = config.hidden_sizes[stage_idx]
        self.positional_encoding = SpatialLMPointPositionalEncoding(config, stage_idx)
        self.layernorm_before = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)
        self.attention = SpatialLMPointAttention(
            config, stage_idx, order_idx=layer_idx % len(config.serialization_orders)
        )
        self.layernorm_after = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)
        self.mlp = SpatialLMPointMLP(config, stage_idx)
        self.drop_path = SpatialLMDropPath(drop_path_rate)

    def forward(
        self, hidden_states: torch.Tensor, grid: SpatialLMPointGrid, **kwargs: Unpack[TransformersKwargs]
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.positional_encoding(hidden_states, grid.neighbor_index)

        residual = hidden_states
        hidden_states, _ = self.attention(self.layernorm_before(hidden_states), grid, **kwargs)
        hidden_states = residual + self.drop_path(hidden_states)

        residual = hidden_states
        hidden_states = self.mlp(self.layernorm_after(hidden_states))
        return residual + self.drop_path(hidden_states)


class SpatialLMPointDownsample(nn.Module):
    """Merge the points of each 2x2x2 block of voxels, keeping the maximum of their features."""

    def __init__(self, config: SpatialLMPointConfig, stage_idx: int):
        super().__init__()
        hidden_size = config.hidden_sizes[stage_idx]
        self.projection = nn.Linear(config.hidden_sizes[stage_idx - 1], hidden_size)
        self.norm = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(
        self, hidden_states: torch.Tensor, coordinates: torch.LongTensor, batch_index: torch.LongTensor
    ) -> tuple[torch.Tensor, torch.LongTensor, torch.LongTensor]:
        keys, cluster = torch.unique(pack_coordinates(coordinates // 2, batch_index), return_inverse=True)
        coordinates, batch_index = unpack_coordinates(keys)

        hidden_states = self.projection(hidden_states)
        pooled = hidden_states.new_zeros(keys.shape[0], hidden_states.shape[-1])
        pooled = pooled.scatter_reduce(
            0, cluster[:, None].expand_as(hidden_states), hidden_states, reduce="amax", include_self=False
        )
        return self.activation_fn(self.norm(pooled)), coordinates, batch_index


class SpatialLMPointStage(nn.Module):
    def __init__(self, config: SpatialLMPointConfig, stage_idx: int):
        super().__init__()
        self.config = config
        self.downsample = SpatialLMPointDownsample(config, stage_idx) if stage_idx > 0 else None
        first_layer = sum(config.depths[:stage_idx])
        max_layer = max(sum(config.depths) - 1, 1)
        self.layers = nn.ModuleList(
            [
                SpatialLMPointLayer(
                    config,
                    stage_idx,
                    layer_idx,
                    drop_path_rate=config.drop_path_rate * (first_layer + layer_idx) / max_layer,
                )
                for layer_idx in range(config.depths[stage_idx])
            ]
        )

    def get_orders(self, coordinates: torch.LongTensor, batch_index: torch.LongTensor) -> list[torch.LongTensor]:
        """Sort the points of each point cloud along the space-filling curves."""
        orders = list(self.config.serialization_orders)
        if self.training:
            orders = [orders[i] for i in torch.randperm(len(orders))]

        # The Hilbert curve depends on the size of the cube it fills, which has to be the one of each point cloud: the
        # outputs would otherwise depend on the other point clouds in the batch.
        sizes = torch.zeros_like(batch_index).scatter_reduce(0, batch_index, coordinates.amax(-1) + 1, reduce="amax")
        bits = torch.arange(COORDINATE_BITS, device=coordinates.device)
        depth = ((sizes[:, None] >> bits) > 0).sum(-1)[batch_index]

        permutations = []
        for order in orders[: len(self.layers)]:
            axes = coordinates[:, [1, 0, 2]] if order.endswith("-trans") else coordinates
            code = z_order_encode(axes) if order.startswith("z") else hilbert_encode(axes, depth)
            permutations.append(((batch_index << (3 * COORDINATE_BITS)) | code).argsort())
        return permutations

    def get_patches(self, counts: torch.LongTensor):
        """
        Split the serialized points of each point cloud in patches. When the last patch is not full, it is completed with
        the end of the previous one. Point clouds smaller than a patch are padded instead.
        """
        patch_size = min(self.config.patch_size, int(counts.max()))
        num_patches = (counts + patch_size - 1) // patch_size
        sample_index = torch.arange(counts.shape[0], device=counts.device).repeat_interleave(num_patches)
        patch_in_sample = torch.arange(sample_index.shape[0], device=counts.device)
        patch_in_sample = patch_in_sample - (num_patches.cumsum(0) - num_patches)[sample_index]

        index = patch_in_sample[:, None] * patch_size + torch.arange(patch_size, device=counts.device)
        num_points = counts[sample_index][:, None]
        is_first_occurrence = index < num_points
        is_borrowed = ~is_first_occurrence & (num_points > patch_size)
        index = torch.where(is_borrowed, index - patch_size, index)
        is_valid = is_first_occurrence | is_borrowed
        starts = (counts.cumsum(0) - counts)[sample_index][:, None]
        return torch.where(is_valid, index, 0) + starts, is_first_occurrence, is_valid

    def get_neighbors(self, coordinates: torch.LongTensor, batch_index: torch.LongTensor) -> torch.LongTensor:
        """Find the point in each of the 3x3x3 neighboring voxels."""
        # Shift the coordinates so that the ones of the neighbors are never negative
        keys, order = pack_coordinates(coordinates + 1, batch_index).sort()
        offsets = torch.arange(-1, 2, device=coordinates.device)
        neighbors = coordinates + 1 + torch.cartesian_prod(offsets, offsets, offsets)[:, None]
        neighbor_keys = pack_coordinates(neighbors, batch_index)
        position = torch.searchsorted(keys, neighbor_keys).clamp(max=keys.shape[0] - 1)
        return torch.where(keys[position] == neighbor_keys, order[position], keys.shape[0])

    def forward(
        self,
        hidden_states: torch.Tensor,
        coordinates: torch.LongTensor,
        batch_index: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.LongTensor, torch.LongTensor]:
        if self.downsample is not None:
            hidden_states, coordinates, batch_index = self.downsample(hidden_states, coordinates, batch_index)

        counts = torch.unique_consecutive(batch_index, return_counts=True)[1]
        patch_index, is_first_occurrence, is_valid = self.get_patches(counts)
        grid = SpatialLMPointGrid(
            orders=self.get_orders(coordinates, batch_index),
            patch_index=patch_index,
            is_first_occurrence=is_first_occurrence,
            attention_mask=create_bidirectional_mask(
                config=self.config,
                inputs_embeds=hidden_states.new_empty((*patch_index.shape, 0)),
                attention_mask=is_valid,
            ),
            neighbor_index=self.get_neighbors(coordinates, batch_index),
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, grid, **kwargs)
        return hidden_states, coordinates, batch_index


class SpatialLMPointFourierEmbeddings(nn.Module):
    """Add the position of the output voxels to their features."""

    def __init__(self, config: SpatialLMPointConfig):
        super().__init__()
        self.num_bands = 10
        self.max_frequency = 30.0
        self.grid_size = config.num_bins // config.downsampling_ratio
        position_size = 3 * (2 * self.num_bands + 1)
        self.projection = nn.Linear(config.hidden_size + position_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor, coordinates: torch.LongTensor) -> torch.Tensor:
        positions = coordinates.to(hidden_states.dtype) / (self.grid_size - 1)
        frequencies = math.pi * torch.linspace(
            1, self.max_frequency, self.num_bands, device=positions.device, dtype=positions.dtype
        )
        angles = frequencies[None, :, None] * positions[:, None, :]
        fourier_features = torch.stack([angles.sin(), angles.cos()], dim=2).flatten(1)
        return self.projection(torch.cat([hidden_states, positions, fourier_features], dim=-1))


@auto_docstring
class SpatialLMPreTrainedModel(PreTrainedModel):
    config: SpatialLMConfig
    base_model_prefix = "model"
    input_modalities = ("text",)
    supports_gradient_checkpointing = True
    _no_split_modules = ["SpatialLMPointLayer"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_attention_backend = True
    # The encoder runs in full precision, whatever the dtype of the language model
    _keep_in_fp32_modules_strict = ["point_tower"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, SpatialLMSparseConv3d):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.bias)


@auto_docstring(
    custom_intro="""
    The point cloud encoder of SpatialLM: a Sonata encoder, which is a self-supervised Point Transformer V3.
    """
)
class SpatialLMPointModel(SpatialLMPreTrainedModel):
    config: SpatialLMPointConfig
    main_input_name = "point_values"
    base_model_prefix = "point_tower"
    # The encoder runs in full precision, which the kernels of flash attention do not take
    _supports_flash_attn = False
    _can_record_outputs = {
        "hidden_states": SpatialLMPointLayer,
        "attentions": SpatialLMPointAttention,
    }

    def __init__(self, config: SpatialLMPointConfig):
        super().__init__(config)
        self.embeddings = SpatialLMPointEmbeddings(config)
        self.stages = nn.ModuleList([SpatialLMPointStage(config, idx) for idx in range(len(config.depths))])
        self.fourier_embeddings = SpatialLMPointFourierEmbeddings(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        point_values: torch.FloatTensor,
        point_coordinates: torch.LongTensor,
        point_attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        point_values (`torch.FloatTensor` of shape `(batch_size, num_points, num_channels)`):
            Position and color of each point.
        point_coordinates (`torch.LongTensor` of shape `(batch_size, num_points, 3)`):
            Voxel of each point. There must be at most one point per voxel.
        point_attention_mask (`torch.Tensor` of shape `(batch_size, num_points)`, *optional*):
            Mask to avoid encoding padding points, with 1 for points that are **not masked** and 0 for points that are
            **masked**.
        """
        if point_attention_mask is None:
            point_attention_mask = torch.ones(point_values.shape[:2], device=point_values.device)
        point_attention_mask = point_attention_mask.bool()

        batch_index = point_attention_mask.nonzero()[:, 0]
        coordinates = point_coordinates[point_attention_mask].long()
        hidden_states = self.embeddings(point_values[point_attention_mask].to(self.dtype))
        for stage in self.stages:
            hidden_states, coordinates, batch_index = stage(hidden_states, coordinates, batch_index, **kwargs)
        hidden_states = self.fourier_embeddings(hidden_states, coordinates)

        # The number of output voxels depends on the point cloud: the ones of the whole batch are concatenated
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states)


class SpatialLMMultiModalProjector(nn.Module):
    def __init__(self, config: SpatialLMConfig):
        super().__init__()
        hidden_size = config.point_config.hidden_size
        self.linear_1 = nn.Linear(hidden_size, hidden_size)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(hidden_size, config.text_config.hidden_size)

    def forward(self, point_features: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(point_features)))


@auto_docstring
@dataclass
class SpatialLMModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    r"""
    point_outputs (`BaseModelOutputWithPooling`, *optional*):
        Output of the point cloud encoder. Its `pooler_output` has the features of the point clouds of the whole batch,
        after projection to the hidden size of the language model.
    """

    point_outputs: BaseModelOutputWithPooling | None = None


@auto_docstring
@dataclass
class SpatialLMCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    r"""
    point_outputs (`BaseModelOutputWithPooling`, *optional*):
        Output of the point cloud encoder. Its `pooler_output` has the features of the point clouds of the whole batch,
        after projection to the hidden size of the language model.
    """

    point_outputs: BaseModelOutputWithPooling | None = None


@auto_docstring(
    custom_intro="""
    The SpatialLM model, which consists of a point cloud encoder and a language model, without a language modeling head.
    """
)
class SpatialLMModel(SpatialLMPreTrainedModel):
    def __init__(self, config: SpatialLMConfig):
        super().__init__(config)
        self.point_tower = AutoModel.from_config(config.point_config, dtype=torch.float32)
        self.multi_modal_projector = SpatialLMMultiModalProjector(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    @can_return_tuple
    @auto_docstring(
        custom_intro="Encodes the point clouds and projects them to the hidden size of the language model."
    )
    def get_point_features(
        self,
        point_values: torch.FloatTensor,
        point_coordinates: torch.LongTensor,
        point_attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        point_values (`torch.FloatTensor` of shape `(batch_size, num_points, num_channels)`):
            Position and color of each point.
        point_coordinates (`torch.LongTensor` of shape `(batch_size, num_points, 3)`):
            Voxel of each point. There must be at most one point per voxel.
        point_attention_mask (`torch.Tensor` of shape `(batch_size, num_points)`, *optional*):
            Mask to avoid encoding padding points.
        """
        point_outputs = self.point_tower(
            point_values, point_coordinates, point_attention_mask, return_dict=True, **kwargs
        )
        point_features = point_outputs.last_hidden_state.to(self.multi_modal_projector.linear_1.weight.dtype)
        point_outputs.pooler_output = self.multi_modal_projector(point_features)
        return point_outputs

    def get_placeholder_mask(
        self, input_ids: torch.LongTensor | None, inputs_embeds: torch.Tensor, point_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Obtains the point token mask from `input_ids` or `inputs_embeds`, and checks that the number of point tokens is
        equal to the number of point features.
        """
        if input_ids is None:
            point_embedding = self.get_input_embeddings()(
                torch.full((), self.config.point_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            point_mask = (inputs_embeds == point_embedding).all(-1)
        else:
            point_mask = input_ids == self.config.point_token_id

        num_point_tokens = point_mask.sum()
        torch_compilable_check(
            num_point_tokens == point_features.shape[0],
            f"Point features and point tokens do not match, tokens: {num_point_tokens}, features: {point_features.shape[0]}",
        )
        return point_mask.unsqueeze(-1).to(inputs_embeds.device)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        point_values: torch.FloatTensor | None = None,
        point_coordinates: torch.LongTensor | None = None,
        point_attention_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | SpatialLMModelOutputWithPast:
        r"""
        point_values (`torch.FloatTensor` of shape `(batch_size, num_points, num_channels)`, *optional*):
            Position and color of each point.
        point_coordinates (`torch.LongTensor` of shape `(batch_size, num_points, 3)`, *optional*):
            Voxel of each point. There must be at most one point per voxel.
        point_attention_mask (`torch.Tensor` of shape `(batch_size, num_points)`, *optional*):
            Mask to avoid encoding padding points.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        point_outputs = None
        if point_values is not None:
            point_outputs = self.get_point_features(
                point_values, point_coordinates, point_attention_mask, return_dict=True, **kwargs
            )
            point_features = point_outputs.pooler_output.to(inputs_embeds.device, inputs_embeds.dtype)
            point_mask = self.get_placeholder_mask(input_ids, inputs_embeds, point_features)
            inputs_embeds = inputs_embeds.masked_scatter(point_mask, point_features)

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        return SpatialLMModelOutputWithPast(**outputs, point_outputs=point_outputs)


@auto_docstring(
    custom_intro="""
    The SpatialLM model, which consists of a point cloud encoder and a language model.
    """
)
class SpatialLMForConditionalGeneration(SpatialLMPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}

    def __init__(self, config: SpatialLMConfig):
        super().__init__(config)
        self.model = SpatialLMModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    @auto_docstring
    def get_point_features(
        self,
        point_values: torch.FloatTensor,
        point_coordinates: torch.LongTensor,
        point_attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        point_values (`torch.FloatTensor` of shape `(batch_size, num_points, num_channels)`):
            Position and color of each point.
        point_coordinates (`torch.LongTensor` of shape `(batch_size, num_points, 3)`):
            Voxel of each point. There must be at most one point per voxel.
        point_attention_mask (`torch.Tensor` of shape `(batch_size, num_points)`, *optional*):
            Mask to avoid encoding padding points.
        """
        return self.model.get_point_features(point_values, point_coordinates, point_attention_mask, **kwargs)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        point_values: torch.FloatTensor | None = None,
        point_coordinates: torch.LongTensor | None = None,
        point_attention_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | SpatialLMCausalLMOutputWithPast:
        r"""
        point_values (`torch.FloatTensor` of shape `(batch_size, num_points, num_channels)`, *optional*):
            Position and color of each point.
        point_coordinates (`torch.LongTensor` of shape `(batch_size, num_points, 3)`, *optional*):
            Voxel of each point. There must be at most one point per voxel.
        point_attention_mask (`torch.Tensor` of shape `(batch_size, num_points)`, *optional*):
            Mask to avoid encoding padding points.
        """
        outputs = self.model(
            input_ids=input_ids,
            point_values=point_values,
            point_coordinates=point_coordinates,
            point_attention_mask=point_attention_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )

        return SpatialLMCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            point_outputs=outputs.point_outputs,
        )

    def prepare_inputs_for_generation(self, input_ids, inputs_embeds=None, is_first_iteration=False, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids, inputs_embeds=inputs_embeds, is_first_iteration=is_first_iteration, **kwargs
        )
        # The point clouds are only needed to encode the prompt
        if not is_first_iteration and kwargs.get("use_cache", True):
            for name in ("point_values", "point_coordinates", "point_attention_mask"):
                model_inputs.pop(name, None)
        return model_inputs


__all__ = [
    "SpatialLMConfig",
    "SpatialLMLlamaConfig",
    "SpatialLMQwenConfig",
    "SpatialLMPointConfig",
    "SpatialLMForConditionalGeneration",
    "SpatialLMModel",
    "SpatialLMPointModel",
    "SpatialLMPreTrainedModel",
]
