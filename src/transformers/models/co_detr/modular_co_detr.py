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
"""PyTorch Co-DETR model (inference path of the query head: ViT-L backbone, simple feature pyramid, two-stage
DINO-style deformable transformer)."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ... import initialization as init
from ...modeling_outputs import BaseModelOutput
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.generic import can_return_tuple, merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..convnext.modeling_convnext import ConvNextLayerNorm
from ..deformable_detr.image_processing_deformable_detr import DeformableDetrImageProcessor
from ..deformable_detr.modeling_deformable_detr import (
    DeformableDetrDecoderLayer,
    DeformableDetrDecoderOutput,
    DeformableDetrEncoder,
    DeformableDetrEncoderLayer,
    DeformableDetrMLPPredictionHead,
    DeformableDetrModelOutput,
    DeformableDetrMultiscaleDeformableAttention,
    DeformableDetrObjectDetectionOutput,
    DeformableDetrSelfAttention,
    eager_attention_forward,
    inverse_sigmoid,
)
from ..vitdet.modeling_vitdet import window_partition, window_unpartition
from .configuration_co_detr import CoDetrConfig, CoDetrViTConfig


@auto_docstring
class CoDetrImageProcessor(DeformableDetrImageProcessor):
    r"""
    Same pipeline as the original MMDetection test pipeline of Co-DETR: the image is resized keeping its aspect ratio
    so that it fits in `(shortest_edge=1280, longest_edge=2048)`, normalized with the ImageNet statistics, and padded
    (bottom/right) to a size divisible by 32. Padded pixels are masked out by the returned `pixel_mask`.

    The padded size is always rounded up to a multiple of `size_divisor` (the backbone and the feature pyramid need it),
    including an explicitly passed `pad_size`.
    """

    size = {"shortest_edge": 1280, "longest_edge": 2048}
    size_divisor = 32

    def __init__(self, **kwargs):
        # the parent falls back to the Deformable DETR default size (800, 1333) when `size` is not given
        kwargs.setdefault("size", {"shortest_edge": 1280, "longest_edge": 2048})
        super().__init__(**kwargs)

    def pad(
        self,
        image: torch.Tensor,
        padded_size: tuple[int, int],
        annotation: dict[str, Any] | list[dict[str, Any]] | None = None,
        update_bboxes: bool = True,
        fill: int = 0,
    ):
        divisor = self.size_divisor
        padded_size = tuple(-(-side // divisor) * divisor for side in padded_size)
        return super().pad(image, padded_size, annotation=annotation, update_bboxes=update_bboxes, fill=fill)


# --------------------------------------------------------------------------------------------------------------------
# Backbone: EVA-02 style ViT (separate q/k/v with q/v bias only, 2D rotary embeddings, SwiGLU, window attention)
# --------------------------------------------------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def build_rotary_embedding(
    height: int, width: int, head_dim: int, pretrain_seq_len: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    2D rotary embedding: half of the head dimension rotates with the row index, the other half with the column index.
    Positions are rescaled to the `pretrain_seq_len x pretrain_seq_len` grid the model was pretrained on.

    Returns `cos` and `sin` of shape `(height * width, head_dim)`.
    """
    dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    pos_h = torch.arange(height, dtype=torch.float32) / height * pretrain_seq_len
    pos_w = torch.arange(width, dtype=torch.float32) / width * pretrain_seq_len
    freqs_h = torch.outer(pos_h, inv_freq).repeat_interleave(2, dim=-1)
    freqs_w = torch.outer(pos_w, inv_freq).repeat_interleave(2, dim=-1)
    freqs = torch.cat(
        (freqs_h[:, None, :].expand(height, width, dim), freqs_w[None, :, :].expand(height, width, dim)), dim=-1
    ).reshape(height * width, head_dim)
    return freqs.cos().to(device), freqs.sin().to(device)


class CoDetrViTEmbeddings(nn.Module):
    """Patch embedding + absolute position embeddings (resized to the input resolution)."""

    def __init__(self, config: CoDetrViTConfig):
        super().__init__()
        patch_size = config.patch_size
        patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else tuple(patch_size)
        self.projection = nn.Conv2d(config.num_channels, config.hidden_size, kernel_size=patch_size, stride=patch_size)
        num_positions = (config.pretrain_image_size // patch_size[0]) ** 2 + 1  # + cls token position (unused)
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_positions, config.hidden_size))

    def get_absolute_positions(self, height: int, width: int) -> torch.Tensor:
        position_embeddings = self.position_embeddings[:, 1:]
        size = int(math.sqrt(position_embeddings.shape[1]))
        if size != height or size != width:
            position_embeddings = nn.functional.interpolate(
                position_embeddings.reshape(1, size, size, -1).permute(0, 3, 1, 2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).permute(0, 2, 3, 1)
            return position_embeddings
        return position_embeddings.reshape(1, height, width, -1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.projection(pixel_values).permute(0, 2, 3, 1)  # (batch, height, width, hidden)
        return embeddings + self.get_absolute_positions(embeddings.shape[1], embeddings.shape[2])


class CoDetrViTAttention(nn.Module):
    def __init__(self, config: CoDetrViTConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        # the original checkpoint has no bias on the keys
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> torch.Tensor:
        batch_size, height, width, channels = hidden_states.shape
        sequence = hidden_states.reshape(batch_size, height * width, channels)
        hidden_shape = (batch_size, height * width, self.num_heads, self.head_dim)

        query = self.q_proj(sequence).view(hidden_shape).transpose(1, 2)
        key = self.k_proj(sequence).view(hidden_shape).transpose(1, 2)
        value = self.v_proj(sequence).view(hidden_shape).transpose(1, 2)

        cos, sin = build_rotary_embedding(
            height,
            width,
            self.head_dim,
            self.config.rope_pretrain_seq_len,
            self.config.rope_theta,
            hidden_states.device,
        )
        cos, sin = cos.to(query.dtype), sin.to(query.dtype)
        query = query * cos + rotate_half(query) * sin
        key = key * cos + rotate_half(key) * sin

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, _ = attention_interface(
            self, query, key, value, None, scaling=self.scaling, dropout=0.0, **kwargs
        )
        attn_output = attn_output.reshape(batch_size, height * width, channels).contiguous()
        return self.o_proj(attn_output).view(batch_size, height, width, channels)


class CoDetrViTSwiGLU(nn.Module):
    def __init__(self, config: CoDetrViTConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.act_fn = nn.SiLU()
        self.ffn_layernorm = nn.LayerNorm(config.intermediate_size, eps=config.layer_norm_eps)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        return self.down_proj(self.ffn_layernorm(hidden_states))


class CoDetrViTLayer(nn.Module):
    def __init__(self, config: CoDetrViTConfig, window_size: int):
        super().__init__()
        self.window_size = window_size
        self.layernorm_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = CoDetrViTAttention(config)
        self.layernorm_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = CoDetrViTSwiGLU(config)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layernorm_before(hidden_states)
        if self.window_size > 0:
            height, width = hidden_states.shape[1], hidden_states.shape[2]
            hidden_states, padding = window_partition(hidden_states, self.window_size)
        hidden_states = self.attention(hidden_states, **kwargs)
        if self.window_size > 0:
            hidden_states = window_unpartition(hidden_states, self.window_size, padding, (height, width))
        hidden_states = residual + hidden_states
        return hidden_states + self.mlp(self.layernorm_after(hidden_states))


@auto_docstring
class CoDetrPreTrainedModel(PreTrainedModel):
    config: CoDetrConfig
    base_model_prefix = "model"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _no_split_modules = [r"CoDetrViTLayer", r"CoDetrEncoderLayer", r"CoDetrDecoderLayer"]
    _supports_sdpa = True
    _supports_attention_backend = True

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, CoDetrViTEmbeddings):
            init.trunc_normal_(module.position_embeddings, std=0.02)
        elif isinstance(module, CoDetrMultiscaleDeformableAttention):
            init.constant_(module.sampling_offsets.weight, 0.0)
            default_dtype = torch.get_default_dtype()
            thetas = torch.arange(module.n_heads, dtype=torch.int64).to(default_dtype) * (
                2.0 * math.pi / module.n_heads
            )
            grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
            grid_init = (
                (grid_init / grid_init.abs().max(-1, keepdim=True)[0])
                .view(module.n_heads, 1, 1, 2)
                .repeat(1, module.n_levels, module.n_points, 1)
            )
            for i in range(module.n_points):
                grid_init[:, :, i, :] *= i + 1
            init.copy_(module.sampling_offsets.bias, grid_init.view(-1))
            init.constant_(module.attention_weights.weight, 0.0)
            init.constant_(module.attention_weights.bias, 0.0)
            init.xavier_uniform_(module.value_proj.weight)
            init.constant_(module.value_proj.bias, 0.0)
            init.xavier_uniform_(module.output_proj.weight)
            init.constant_(module.output_proj.bias, 0.0)
        elif isinstance(module, CoDetrModel):
            init.normal_(module.level_embed)
            init.normal_(module.query_embeddings.weight)


@auto_docstring(
    custom_intro="""
    EVA-02 style ViT backbone returning a single stride-16 feature map of shape `(batch, hidden, height/16, width/16)`.
    """
)
class CoDetrViTModel(CoDetrPreTrainedModel):
    config: CoDetrViTConfig

    def __init__(self, config: CoDetrViTConfig):
        super().__init__(config)
        self.embeddings = CoDetrViTEmbeddings(config)
        window_blocks = set(config.window_block_indices)
        self.layers = nn.ModuleList(
            CoDetrViTLayer(config, config.window_size if i in window_blocks else 0)
            for i in range(config.num_hidden_layers)
        )
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.out_layer_norm_eps)
        self.post_init()

    @auto_docstring
    def forward(self, pixel_values: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> BaseModelOutput:
        hidden_states = self.embeddings(pixel_values)
        for layer in self.layers:
            hidden_states = layer(hidden_states, **kwargs)
        feature_map = self.layernorm(hidden_states).permute(0, 3, 1, 2).contiguous()
        return BaseModelOutput(last_hidden_state=feature_map)


# --------------------------------------------------------------------------------------------------------------------
# Neck: simple feature pyramid (strides 4, 8, 16, 32, 64) from the single stride-16 ViT map
# --------------------------------------------------------------------------------------------------------------------
class CoDetrLayerNorm(ConvNextLayerNorm):
    pass


class CoDetrConvNormLayer(nn.Module):
    """Bias-free convolution followed by a channels-first layer norm and an optional GELU."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int, eps: float, activation: bool
    ):
        super().__init__()
        self.convolution = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False
        )
        self.normalization = CoDetrLayerNorm(out_channels, eps=eps, data_format="channels_first")
        self.activation = nn.GELU() if activation else nn.Identity()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.activation(self.normalization(self.convolution(hidden_states)))


class CoDetrSimpleFeaturePyramidStage(nn.Module):
    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class CoDetrSimpleFeaturePyramid(nn.Module):
    """Builds the 5 feature levels (strides 4, 8, 16, 32, 64) from the single stride-16 output of the ViT."""

    def __init__(self, config: CoDetrConfig):
        super().__init__()
        channels = config.backbone_config.hidden_size
        out = config.hidden_size
        eps = config.neck_layer_norm_eps

        def conv(in_channels, out_channels, kernel_size, stride=1, activation=True):
            return CoDetrConvNormLayer(in_channels, out_channels, kernel_size, stride, eps, activation)

        def upsample():
            return nn.Upsample(scale_factor=2)

        def pool():
            return nn.MaxPool2d(3, 2, 1)

        self.stages = nn.ModuleList(
            [
                CoDetrSimpleFeaturePyramidStage(  # stride 4
                    [
                        upsample(),
                        conv(channels, channels // 2, 3),
                        upsample(),
                        conv(channels // 2, channels // 4, 3),
                        conv(channels // 4, out, 1),
                        conv(out, out, 3, activation=False),
                    ]
                ),
                CoDetrSimpleFeaturePyramidStage(  # stride 8
                    [
                        upsample(),
                        conv(channels, channels // 2, 3),
                        conv(channels // 2, out, 1),
                        conv(out, out, 3, activation=False),
                    ]
                ),
                CoDetrSimpleFeaturePyramidStage(  # stride 16
                    [conv(channels, out, 1), conv(out, out, 3, activation=False)]
                ),
                CoDetrSimpleFeaturePyramidStage(  # stride 32
                    [pool(), conv(channels, out, 1), conv(out, out, 3, activation=False)]
                ),
                CoDetrSimpleFeaturePyramidStage(  # stride 64
                    [
                        pool(),
                        conv(channels, channels, 3, stride=2),
                        conv(channels, out, 1),
                        conv(out, out, 3, activation=False),
                    ]
                ),
            ]
        )

    def forward(self, feature_map: torch.Tensor) -> list[torch.Tensor]:
        return [stage(feature_map) for stage in self.stages]


class CoDetrSinePositionEmbedding(nn.Module):
    """Normalized 2D sine embedding of the valid (non padded) region, `cat(y, x)` ordering, no 0.5 offset."""

    def __init__(self, num_position_features: int = 128, temperature: int = 20, scale: float = 2 * math.pi):
        super().__init__()
        self.num_position_features = num_position_features
        self.temperature = temperature
        self.scale = scale

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        """`mask` has shape `(batch, height, width)` with `True` on valid pixels."""
        y_embed = mask.cumsum(1, dtype=torch.float32)
        x_embed = mask.cumsum(2, dtype=torch.float32)
        eps = 1e-6
        y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
        x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_position_features, dtype=torch.float32, device=mask.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_position_features)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)


# --------------------------------------------------------------------------------------------------------------------
# Transformer
# --------------------------------------------------------------------------------------------------------------------
class CoDetrMultiscaleDeformableAttention(DeformableDetrMultiscaleDeformableAttention):
    pass


class CoDetrSelfAttention(DeformableDetrSelfAttention):
    pass


class CoDetrEncoderLayer(DeformableDetrEncoderLayer):
    pass


class CoDetrDecoderLayer(DeformableDetrDecoderLayer):
    pass


class CoDetrEncoder(DeformableDetrEncoder):
    pass


class CoDetrMLPPredictionHead(DeformableDetrMLPPredictionHead):
    pass


def gen_sine_embed_for_position(position: torch.Tensor, num_pos_feats: int) -> torch.Tensor:
    """Sine embedding of 4D boxes `(cx, cy, w, h)` in `[0, 1]`, concatenated as `(y, x, w, h)`."""
    scale = 2 * math.pi
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=position.device)
    dim_t = 10000 ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / num_pos_feats)
    embeddings = []
    for index in (1, 0, 2, 3):
        embed = position[..., index] * scale
        pos = embed[..., None] / dim_t
        embeddings.append(torch.stack((pos[..., 0::2].sin(), pos[..., 1::2].cos()), dim=-1).flatten(-2))
    return torch.cat(embeddings, dim=-1).to(position.dtype)


@auto_docstring
@dataclass
class CoDetrDecoderOutput(DeformableDetrDecoderOutput):
    pass


@auto_docstring
@dataclass
class CoDetrModelOutput(DeformableDetrModelOutput):
    pass


@auto_docstring
@dataclass
class CoDetrObjectDetectionOutput(DeformableDetrObjectDetectionOutput):
    pass


class CoDetrDecoder(CoDetrPreTrainedModel):
    """
    DINO-style decoder: each layer gets a query position embedding computed from its (box) reference points, and the
    reference points are refined after every layer by the box heads.
    """

    _can_record_outputs = {
        "hidden_states": CoDetrDecoderLayer,
        "attentions": OutputRecorder(CoDetrSelfAttention, layer_name="self_attn", index=1),
        "cross_attentions": OutputRecorder(CoDetrMultiscaleDeformableAttention, layer_name="encoder_attn", index=1),
    }

    def __init__(self, config: CoDetrConfig):
        super().__init__(config)
        self.layers = nn.ModuleList([CoDetrDecoderLayer(config) for _ in range(config.decoder_layers)])
        self.ref_point_head = CoDetrMLPPredictionHead(
            2 * config.hidden_size, config.hidden_size, config.hidden_size, 2
        )
        self.layernorm = nn.LayerNorm(config.hidden_size)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        spatial_shapes_list: list[tuple[int, int]],
        level_start_index: torch.Tensor,
        valid_ratios: torch.Tensor,
        bbox_embed: nn.ModuleList,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CoDetrDecoderOutput:
        r"""
        inputs_embeds (`torch.Tensor` of shape `(batch_size, num_queries, hidden_size)`):
            Content queries.
        encoder_hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
            Flattened output of the encoder (multi-scale feature maps).
        encoder_attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`):
            Mask of the valid (non padded) positions of `encoder_hidden_states`.
        reference_points (`torch.Tensor` of shape `(batch_size, num_queries, 4)`):
            Initial reference boxes `(center_x, center_y, width, height)` in `[0, 1]`.
        spatial_shapes (`torch.LongTensor` of shape `(num_feature_levels, 2)`):
            Spatial shapes of each feature level.
        spatial_shapes_list (`list[tuple[int, int]]`):
            Same as `spatial_shapes` as a python list.
        level_start_index (`torch.LongTensor` of shape `(num_feature_levels,)`):
            Index of the first position of each feature level in the flattened sequence.
        valid_ratios (`torch.Tensor` of shape `(batch_size, num_feature_levels, 2)`):
            Ratio of valid (non padded) width and height of each feature level.
        bbox_embed (`nn.ModuleList`):
            Box heads used to iteratively refine the reference boxes after each decoder layer.
        """
        hidden_states = inputs_embeds
        intermediate_hidden_states = []
        intermediate_reference_points = []
        for index, decoder_layer in enumerate(self.layers):
            intermediate_reference_points.append(reference_points)
            reference_points_input = (
                reference_points[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[:, None]
            )
            query_sine_embed = gen_sine_embed_for_position(
                reference_points_input[:, :, 0, :], self.config.hidden_size // 2
            )
            query_position_embeddings = self.ref_point_head(query_sine_embed)

            hidden_states = decoder_layer(
                hidden_states,
                object_queries_position_embeddings=query_position_embeddings,
                reference_points=reference_points_input,
                spatial_shapes=spatial_shapes,
                spatial_shapes_list=spatial_shapes_list,
                level_start_index=level_start_index,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                **kwargs,
            )

            # iterative box refinement
            delta = bbox_embed[index](hidden_states)
            reference_points = (delta + inverse_sigmoid(reference_points, eps=1e-3)).sigmoid().detach()
            intermediate_hidden_states.append(self.layernorm(hidden_states))

        return CoDetrDecoderOutput(
            last_hidden_state=intermediate_hidden_states[-1],
            intermediate_hidden_states=torch.stack(intermediate_hidden_states, dim=1),
            intermediate_reference_points=torch.stack(intermediate_reference_points, dim=1),
        )


@auto_docstring(
    custom_intro="""
    The bare Co-DETR model (ViT backbone, simple feature pyramid, two-stage deformable encoder-decoder) outputting raw
    hidden-states without any head on top.
    """
)
class CoDetrModel(CoDetrPreTrainedModel):
    def __init__(self, config: CoDetrConfig):
        super().__init__(config)
        self.backbone = CoDetrViTModel(config.backbone_config)
        self.neck = CoDetrSimpleFeaturePyramid(config)
        self.position_embedding = CoDetrSinePositionEmbedding(
            config.hidden_size // 2, config.positional_encoding_temperature
        )
        self.level_embed = nn.Parameter(torch.zeros(config.num_feature_levels, config.hidden_size))
        self.encoder = CoDetrEncoder(config)
        self.enc_output = nn.Linear(config.hidden_size, config.hidden_size)
        self.enc_output_norm = nn.LayerNorm(config.hidden_size)
        self.query_embeddings = nn.Embedding(config.num_queries, config.hidden_size)
        self.decoder = CoDetrDecoder(config)
        # one head per decoder layer + one extra head used on the encoder output for the two-stage proposals
        self.class_embed = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.num_labels) for _ in range(config.decoder_layers + 1)]
        )
        self.bbox_embed = nn.ModuleList(
            [
                CoDetrMLPPredictionHead(config.hidden_size, config.hidden_size, 4, 3)
                for _ in range(config.decoder_layers + 1)
            ]
        )
        self.post_init()

    @staticmethod
    def get_valid_ratio(mask: torch.Tensor) -> torch.Tensor:
        _, height, width = mask.shape
        valid_height = mask[:, :, 0].sum(1)
        valid_width = mask[:, 0, :].sum(1)
        return torch.stack([valid_width.float() / width, valid_height.float() / height], -1)

    def gen_encoder_output_proposals(
        self, memory: torch.Tensor, valid_mask: torch.Tensor, spatial_shapes_list: list[tuple[int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = memory.shape[0]
        padding_mask = ~valid_mask
        proposals = []
        start = 0
        for level, (height, width) in enumerate(spatial_shapes_list):
            level_mask = valid_mask[:, start : start + height * width].view(batch_size, height, width)
            valid_height = level_mask[:, :, 0].sum(1)
            valid_width = level_mask[:, 0, :].sum(1)
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(0, height - 1, height, dtype=torch.float32, device=memory.device),
                torch.linspace(0, width - 1, width, dtype=torch.float32, device=memory.device),
                indexing="ij",
            )
            grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)
            scale = torch.cat([valid_width.unsqueeze(-1), valid_height.unsqueeze(-1)], 1).view(batch_size, 1, 1, 2)
            grid = (grid.unsqueeze(0).expand(batch_size, -1, -1, -1) + 0.5) / scale
            width_height = torch.ones_like(grid) * 0.05 * (2.0**level)
            proposals.append(torch.cat((grid, width_height), -1).view(batch_size, -1, 4))
            start += height * width
        output_proposals = torch.cat(proposals, 1)
        proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        output_proposals = output_proposals.masked_fill(padding_mask.unsqueeze(-1), float("inf"))
        output_proposals = output_proposals.masked_fill(~proposals_valid, float("inf"))

        object_query = memory.masked_fill(padding_mask.unsqueeze(-1), 0.0).masked_fill(~proposals_valid, 0.0)
        object_query = self.enc_output_norm(self.enc_output(object_query))
        return object_query, output_proposals.to(memory.dtype)

    @auto_docstring
    @can_return_tuple
    def forward(
        self,
        pixel_values: torch.FloatTensor,
        pixel_mask: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CoDetrModelOutput:
        r"""
        pixel_mask (`torch.LongTensor` of shape `(batch_size, height, width)`, *optional*):
            Mask to avoid performing attention on padding pixel values. Mask values selected in `[0, 1]`: 1 for real
            pixels, 0 for padding.
        """
        batch_size, _, height, width = pixel_values.shape
        if pixel_mask is None:
            pixel_mask = torch.ones((batch_size, height, width), dtype=torch.long, device=pixel_values.device)

        feature_map = self.backbone(pixel_values).last_hidden_state
        feature_maps = self.neck(feature_map)

        sources, masks, position_embeddings = [], [], []
        spatial_shapes_list = []
        for level, level_feature in enumerate(feature_maps):
            level_mask = nn.functional.interpolate(pixel_mask[None].float(), size=level_feature.shape[-2:])[0]
            level_mask = level_mask.to(torch.bool)
            level_position = self.position_embedding(level_mask).to(level_feature.dtype)
            spatial_shapes_list.append(tuple(level_feature.shape[-2:]))
            sources.append(level_feature.flatten(2).transpose(1, 2))
            masks.append(level_mask)
            position_embeddings.append(
                level_position.flatten(2).transpose(1, 2) + self.level_embed[level].view(1, 1, -1)
            )
        valid_ratios = torch.stack([self.get_valid_ratio(mask) for mask in masks], 1).to(sources[0].dtype)
        source_flatten = torch.cat(sources, 1)
        mask_flatten = torch.cat([mask.flatten(1) for mask in masks], 1)
        position_flatten = torch.cat(position_embeddings, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes_list, dtype=torch.long, device=source_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        encoder_outputs = self.encoder(
            inputs_embeds=source_flatten,
            attention_mask=mask_flatten,
            spatial_position_embeddings=position_flatten,
            spatial_shapes=spatial_shapes,
            spatial_shapes_list=spatial_shapes_list,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            **kwargs,
        )
        memory = encoder_outputs.last_hidden_state

        # two-stage: select the top queries (reference boxes) from the encoder output
        object_query, output_proposals = self.gen_encoder_output_proposals(memory, mask_flatten, spatial_shapes_list)
        enc_outputs_class = self.class_embed[-1](object_query)
        enc_outputs_coord_logits = self.bbox_embed[-1](object_query) + output_proposals
        topk_indices = torch.topk(enc_outputs_class.max(-1)[0], self.config.num_queries, dim=1)[1]
        topk_class = torch.gather(
            enc_outputs_class, 1, topk_indices.unsqueeze(-1).repeat(1, 1, enc_outputs_class.shape[-1])
        )
        topk_coords_logits = torch.gather(enc_outputs_coord_logits, 1, topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        reference_points = topk_coords_logits.detach().sigmoid()

        # mixed query selection: content queries are learned, positions come from the selected proposals
        queries = self.query_embeddings.weight[None].expand(batch_size, -1, -1)
        decoder_outputs = self.decoder(
            inputs_embeds=queries,
            encoder_hidden_states=memory,
            encoder_attention_mask=mask_flatten,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            spatial_shapes_list=spatial_shapes_list,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            bbox_embed=self.bbox_embed,
            **kwargs,
        )

        return CoDetrModelOutput(
            init_reference_points=reference_points,
            last_hidden_state=decoder_outputs.last_hidden_state,
            intermediate_hidden_states=decoder_outputs.intermediate_hidden_states,
            intermediate_reference_points=decoder_outputs.intermediate_reference_points,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=memory,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
            enc_outputs_class=topk_class,
            enc_outputs_coord_logits=topk_coords_logits,
        )


@auto_docstring(
    custom_intro="""
    Co-DETR model with an object detection head on top, for tasks such as COCO detection. Only the query head (the
    one used at inference) is implemented: the auxiliary collaborative heads of the original training recipe
    (RPN / ROI / ATSS) are not part of this model.
    """
)
class CoDetrForObjectDetection(CoDetrPreTrainedModel):
    def __init__(self, config: CoDetrConfig):
        super().__init__(config)
        self.model = CoDetrModel(config)
        self.post_init()

    @auto_docstring
    @can_return_tuple
    def forward(
        self,
        pixel_values: torch.FloatTensor,
        pixel_mask: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CoDetrObjectDetectionOutput:
        r"""
        pixel_mask (`torch.LongTensor` of shape `(batch_size, height, width)`, *optional*):
            Mask to avoid performing attention on padding pixel values. Mask values selected in `[0, 1]`: 1 for real
            pixels, 0 for padding.
        """
        outputs = self.model(pixel_values, pixel_mask=pixel_mask, **kwargs)
        last_index = self.config.decoder_layers - 1
        hidden_states = outputs.intermediate_hidden_states[:, -1]
        reference = inverse_sigmoid(outputs.intermediate_reference_points[:, -1], eps=1e-3)
        logits = self.model.class_embed[last_index](hidden_states)
        pred_boxes = (self.model.bbox_embed[last_index](hidden_states) + reference).sigmoid()

        return CoDetrObjectDetectionOutput(
            logits=logits,
            pred_boxes=pred_boxes,
            last_hidden_state=outputs.last_hidden_state,
            decoder_hidden_states=outputs.decoder_hidden_states,
            decoder_attentions=outputs.decoder_attentions,
            cross_attentions=outputs.cross_attentions,
            encoder_last_hidden_state=outputs.encoder_last_hidden_state,
            encoder_hidden_states=outputs.encoder_hidden_states,
            encoder_attentions=outputs.encoder_attentions,
            init_reference_points=outputs.init_reference_points,
            intermediate_hidden_states=outputs.intermediate_hidden_states,
            intermediate_reference_points=outputs.intermediate_reference_points,
            enc_outputs_class=outputs.enc_outputs_class,
            enc_outputs_coord_logits=outputs.enc_outputs_coord_logits,
        )


__all__ = [
    "CoDetrForObjectDetection",
    "CoDetrImageProcessor",
    "CoDetrModel",
    "CoDetrPreTrainedModel",
    "CoDetrViTModel",
]
