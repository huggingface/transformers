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

import math
from dataclasses import dataclass

import torch
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache
from ...generation import GenerationMixin
from ...modeling_layers import ActivationCheckpointingLayer
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, torch_compilable_check
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..auto import AutoModel
from ..swin.modeling_swin import SwinDropPath, SwinMLP
from ..vit.modeling_vit import ViTAttention
from .configuration_spatiallm import SpatialLMConfig, SpatialLMPointConfig


POINT_CLOUD_ARGS = r"""
point_values (`torch.FloatTensor` of shape `(batch_size, num_points, num_channels)`):
    Position and color of each point.
point_coordinates (`torch.LongTensor` of shape `(batch_size, num_points, 3)`):
    Voxel of each point, with at most one point per voxel. Padding points are indicated by `(-1, -1, -1)`.
"""


def pack_coordinates(coordinates: torch.Tensor) -> torch.Tensor:
    """
    One integer per voxel, in the lexicographic order of the coordinates. It is linear: the integer of a neighbor is
    the integer of the voxel plus the one of the offset.
    """
    return (coordinates * torch.tensor([1 << 32, 1 << 16, 1], device=coordinates.device)).sum(-1)


def z_order_encode(coordinates: torch.Tensor, depth: int) -> torch.Tensor:
    """Position of each voxel on the Z-order curve: the lowest `depth` bits of `x`, `y` and `z` are interleaved."""
    code = torch.zeros_like(coordinates[..., 0])
    for bit in reversed(range(depth)):
        x, y, z = ((coordinates >> bit) & 1).unbind(-1)
        code = (code << 3) | (x << 2) | (y << 1) | z
    return code


def hilbert_encode(coordinates: torch.Tensor, depth: int) -> torch.Tensor:
    """
    Position of each voxel on the Hilbert curve filling a cube of side `2**depth`, from "Programming the Hilbert curve"
    (Skilling, 2004).
    """
    axes = list(coordinates.unbind(-1))
    for bit in reversed(range(depth)):
        lower_bits = (1 << bit) - 1
        for i in range(3):
            # Where the bit is set, invert the lower bits of the first axis. Elsewhere, exchange them with this axis
            is_set = ((axes[i] >> bit) & 1).bool()
            exchanged = torch.where(is_set, 0, (axes[0] ^ axes[i]) & lower_bits)
            axes[i] = axes[i] ^ exchanged
            axes[0] = torch.where(is_set, axes[0] ^ lower_bits, axes[0] ^ exchanged)
    code = z_order_encode(torch.stack(axes, dim=-1), depth)
    # Gray code to binary
    for shift in (32, 16, 8, 4, 2, 1):
        code = code ^ (code >> shift)
    return code


class SpatialLMPointSparseConv3d(nn.Module):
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
        self.norm = nn.LayerNorm(config.hidden_sizes[0])
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, point_values: torch.Tensor) -> torch.Tensor:
        # Not the dtype of the projection, which can be quantized
        return self.activation_fn(self.norm(self.projection(point_values.to(self.norm.weight.dtype))))


class SpatialLMPointPositionalEncoding(nn.Module):
    """Convolution over the neighboring voxels, which makes the hidden states aware of the local geometry."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.conv = SpatialLMPointSparseConv3d(hidden_size)
        self.projection = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states: torch.Tensor, neighbor_index: torch.LongTensor) -> torch.Tensor:
        return self.norm(self.projection(self.conv(hidden_states, neighbor_index)))


class SpatialLMPointAttention(ViTAttention):
    def __init__(self, config: SpatialLMPointConfig, stage_idx: int):
        super().__init__(config)
        self.num_attention_heads = config.num_attention_heads[stage_idx]
        self.head_dim = config.hidden_sizes[stage_idx] // self.num_attention_heads
        self.q_proj = nn.Linear(config.hidden_sizes[stage_idx], config.hidden_sizes[stage_idx])
        self.k_proj = nn.Linear(config.hidden_sizes[stage_idx], config.hidden_sizes[stage_idx])
        self.v_proj = nn.Linear(config.hidden_sizes[stage_idx], config.hidden_sizes[stage_idx])
        self.o_proj = nn.Linear(config.hidden_sizes[stage_idx], config.hidden_sizes[stage_idx])


class SpatialLMPointMLP(SwinMLP):
    pass


class SpatialLMPointDropPath(SwinDropPath):
    pass


class SpatialLMPointLayer(ActivationCheckpointingLayer):
    def __init__(self, config: SpatialLMPointConfig, stage_idx: int, layer_idx: int):
        super().__init__()
        hidden_size = config.hidden_sizes[stage_idx]
        self.positional_encoding = SpatialLMPointPositionalEncoding(hidden_size)
        self.layernorm_before = nn.LayerNorm(hidden_size)
        self.attention = SpatialLMPointAttention(config, stage_idx)
        self.layernorm_after = nn.LayerNorm(hidden_size)
        self.mlp = SpatialLMPointMLP(config, hidden_size)
        self.drop_path = SpatialLMPointDropPath(
            config.drop_path_rate * layer_idx / max(config.num_hidden_layers - 1, 1)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        patch_index: torch.LongTensor,
        neighbor_index: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.positional_encoding(hidden_states, neighbor_index)

        residual = hidden_states
        hidden_states, _ = self.attention(self.layernorm_before(hidden_states)[patch_index], **kwargs)
        # Back to the order of the points, without the ones that complete the last patch: they are after all the others
        order, hidden_states = patch_index.flatten()[: len(residual)], hidden_states.flatten(0, 1)[: len(residual)]
        hidden_states = torch.empty_like(hidden_states).index_copy(0, order, hidden_states)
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
        self.norm = nn.LayerNorm(hidden_size)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(
        self, hidden_states: torch.Tensor, coordinates: torch.LongTensor
    ) -> tuple[torch.Tensor, torch.LongTensor]:
        coordinates = coordinates // 2
        voxels, cluster = torch.unique(pack_coordinates(coordinates), return_inverse=True)
        coordinates = coordinates.new_empty(len(voxels), 3).index_copy(0, cluster, coordinates)

        hidden_states = self.projection(hidden_states)
        pooled = hidden_states.new_zeros(len(voxels), hidden_states.shape[-1])
        pooled = pooled.scatter_reduce(
            0, cluster[:, None].expand_as(hidden_states), hidden_states, reduce="amax", include_self=False
        )
        return self.activation_fn(self.norm(pooled)), coordinates


class SpatialLMPointStage(nn.Module):
    def __init__(self, config: SpatialLMPointConfig, stage_idx: int):
        super().__init__()
        self.patch_size = config.patch_sizes[stage_idx]
        self.downsample = SpatialLMPointDownsample(config, stage_idx) if stage_idx > 0 else None
        first_layer = sum(config.depths[:stage_idx])
        self.layers = nn.ModuleList(
            [SpatialLMPointLayer(config, stage_idx, first_layer + idx) for idx in range(config.depths[stage_idx])]
        )

    def get_patches(self, coordinates: torch.LongTensor) -> torch.LongTensor:
        """
        Sort the points along four space-filling curves, and split them into patches of consecutive points. The indices
        have the shape `(4, num_patches, patch_size)`.
        """
        depth = int(coordinates.max() + 1).bit_length()
        # The Z-order and the Hilbert curves, each of them also with the `x` and `y` axes swapped
        coordinates = torch.stack([coordinates, coordinates[:, [1, 0, 2]]])
        orders = torch.cat([z_order_encode(coordinates, depth), hilbert_encode(coordinates, depth)]).argsort()
        if self.training:
            orders = orders[torch.randperm(len(orders))]

        # The last patch is completed with the end of the previous one
        num_points = orders.shape[1]
        patch_size = min(self.patch_size, num_points)
        orders = torch.cat([orders, orders[:, -patch_size:][:, : -num_points % patch_size]], dim=1)
        return orders.view(len(orders), -1, patch_size)

    def get_neighbors(self, coordinates: torch.LongTensor) -> torch.LongTensor:
        """Index of the point in each of the 3x3x3 neighboring voxels, or `num_points` for the empty ones."""
        offsets = torch.cartesian_prod(*[torch.arange(-1, 2, device=coordinates.device)] * 3)
        neighbors = pack_coordinates(coordinates) + pack_coordinates(offsets)[:, None]
        voxels, order = pack_coordinates(coordinates).sort()
        position = torch.searchsorted(voxels, neighbors).clamp(max=len(voxels) - 1)
        return torch.where(voxels[position] == neighbors, order[position], len(voxels))

    def forward(
        self, hidden_states: torch.Tensor, coordinates: torch.LongTensor, **kwargs: Unpack[TransformersKwargs]
    ) -> tuple[torch.Tensor, torch.LongTensor]:
        if self.downsample is not None:
            hidden_states, coordinates = self.downsample(hidden_states, coordinates)

        patches = self.get_patches(coordinates)
        neighbor_index = self.get_neighbors(coordinates)
        for idx, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, patches[idx % len(patches)], neighbor_index, **kwargs)
        return hidden_states, coordinates


class SpatialLMPointFourierEmbeddings(nn.Module):
    """Add the position of the output voxels to their features."""

    def __init__(self, config: SpatialLMPointConfig):
        super().__init__()
        self.max_position = config.num_bins // config.downsampling_ratio - 1
        # Each of the 3 axes has the position, and its sine and cosine for 10 frequencies
        self.projection = nn.Linear(config.hidden_size + 3 * (1 + 2 * 10), config.hidden_size)

    def forward(self, hidden_states: torch.Tensor, coordinates: torch.LongTensor) -> torch.Tensor:
        positions = coordinates.to(hidden_states.dtype) / self.max_position
        frequencies = math.pi * torch.linspace(1, 30, 10, device=positions.device, dtype=positions.dtype)
        angles = frequencies[:, None] * positions[:, None]
        fourier_features = torch.stack([angles.sin(), angles.cos()], dim=2).flatten(1)
        return self.projection(torch.cat([hidden_states, positions, fourier_features], dim=-1))


@auto_docstring
class SpatialLMPreTrainedModel(PreTrainedModel):
    config: SpatialLMConfig
    base_model_prefix = "model"
    input_modalities = ("text",)
    supports_activation_checkpointing = True
    _no_split_modules = ["SpatialLMPointLayer"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_attention_backend = True
    # The encoder runs in full precision, whatever the dtype of the language model
    _keep_in_fp32_modules_strict = ["point_tower"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, SpatialLMPointSparseConv3d):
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
    # Without the attention maps, as the patches that they belong to are not returned
    _can_record_outputs = {"hidden_states": SpatialLMPointLayer}

    def __init__(self, config: SpatialLMPointConfig):
        super().__init__(config)
        self.embeddings = SpatialLMPointEmbeddings(config)
        self.stages = nn.ModuleList([SpatialLMPointStage(config, idx) for idx in range(len(config.depths))])
        self.fourier_embeddings = SpatialLMPointFourierEmbeddings(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def encode(
        self, point_values: torch.FloatTensor, coordinates: torch.LongTensor, **kwargs: Unpack[TransformersKwargs]
    ) -> BaseModelOutputWithPooling:
        """Encode a single point cloud."""
        is_point = coordinates[:, 0] >= 0
        hidden_states, coordinates = self.embeddings(point_values[is_point]), coordinates[is_point]
        for stage in self.stages:
            hidden_states, coordinates = stage(hidden_states, coordinates, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=self.fourier_embeddings(hidden_states, coordinates))

    @can_return_tuple
    @auto_docstring(custom_args=POINT_CLOUD_ARGS)
    def forward(
        self,
        point_values: torch.FloatTensor,
        point_coordinates: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        # Like in the original implementation, the point clouds are encoded one at a time
        outputs = [self.encode(*cloud, return_dict=True, **kwargs) for cloud in zip(point_values, point_coordinates)]
        # The number of voxels depends on the point cloud: the ones of the whole batch are concatenated
        hidden_states = tuple(
            None if states[0] is None else torch.cat(states)
            for states in zip(*(output.hidden_states or () for output in outputs))
        )
        return BaseModelOutputWithPooling(
            last_hidden_state=torch.cat([output.last_hidden_state for output in outputs]),
            hidden_states=hidden_states or None,
        )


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
        Output of the point cloud encoder, whose `pooler_output` is in the hidden size of the language model.
    """

    point_outputs: BaseModelOutputWithPooling | None = None


@auto_docstring
@dataclass
class SpatialLMCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    r"""
    point_outputs (`BaseModelOutputWithPooling`, *optional*):
        Output of the point cloud encoder, whose `pooler_output` is in the hidden size of the language model.
    """

    point_outputs: BaseModelOutputWithPooling | None = None


@auto_docstring(
    custom_intro="""
    The SpatialLM model, which consists of a point cloud encoder and a language model, without a language modeling
    head.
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
        custom_intro="Encodes the point clouds and projects them to the hidden size of the language model.",
        custom_args=POINT_CLOUD_ARGS,
    )
    def get_point_features(
        self,
        point_values: torch.FloatTensor,
        point_coordinates: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        point_outputs = self.point_tower(point_values, point_coordinates, return_dict=True, **kwargs)
        # The encoder runs in full precision. The projector can be in half precision, or quantized except for its bias
        point_features = point_outputs.last_hidden_state.to(self.multi_modal_projector.linear_1.bias.dtype)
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
            point_token = torch.full((), self.config.point_token_id, dtype=torch.long, device=inputs_embeds.device)
            point_mask = (inputs_embeds == self.get_input_embeddings()(point_token)).all(-1)
        else:
            point_mask = input_ids == self.config.point_token_id

        num_tokens, num_features = point_mask.sum(), len(point_features)
        torch_compilable_check(
            num_tokens == num_features,
            f"Point features and point tokens do not match, tokens: {num_tokens}, features: {num_features}",
        )
        return point_mask.unsqueeze(-1).to(inputs_embeds.device)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    @auto_docstring(custom_args=POINT_CLOUD_ARGS)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        point_values: torch.FloatTensor | None = None,
        point_coordinates: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | SpatialLMModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        point_outputs = None
        if point_values is not None:
            point_outputs = self.get_point_features(point_values, point_coordinates, return_dict=True, **kwargs)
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

    def get_point_features(self, *args, **kwargs):
        return self.model.get_point_features(*args, **kwargs)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    @auto_docstring(custom_args=POINT_CLOUD_ARGS)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        point_values: torch.FloatTensor | None = None,
        point_coordinates: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | SpatialLMCausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            point_values=point_values,
            point_coordinates=point_coordinates,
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


__all__ = [
    "SpatialLMForConditionalGeneration",
    "SpatialLMModel",
    "SpatialLMPointModel",
    "SpatialLMPreTrainedModel",
]
