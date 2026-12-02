# Copyright 2026 SHI-Labs and The HuggingFace Team. All rights reserved.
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
"""PyTorch Compact Convolutional Transformer model."""

import math
from typing import cast

import torch
from torch import nn

from ... import initialization as init
from ...masking_utils import create_bidirectional_mask
from ...modeling_outputs import BaseModelOutputWithPooling, ImageClassifierOutput
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.generic import can_return_tuple, merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..dinov2.modeling_dinov2 import Dinov2DropPath
from ..vit.modeling_vit import ViTAttention, ViTLayer, ViTMLP
from .configuration_cct import CctConfig


class CctConvLayer(nn.Module):
    def __init__(self, config: CctConfig, in_channels: int, out_channels: int):
        super().__init__()
        self.convolution = nn.Conv2d(
            in_channels,
            out_channels,
            config.conv_kernel_size,
            stride=config.conv_stride,
            padding=config.conv_padding,
            bias=False,
        )
        self.activation = nn.ReLU()
        self.pooling = nn.MaxPool2d(
            config.pooling_kernel_size,
            stride=config.pooling_stride,
            padding=config.pooling_padding,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.convolution(hidden_states)
        hidden_states = self.activation(hidden_states)
        return self.pooling(hidden_states)


class CctPatchEmbeddings(nn.Module):
    """Convolutional tokenizer, retaining its spatial grid for position interpolation."""

    def __init__(self, config: CctConfig):
        super().__init__()
        self.num_channels = config.num_channels
        self.image_size = (
            (config.image_size, config.image_size) if isinstance(config.image_size, int) else tuple(config.image_size)
        )
        channels = (
            [config.num_channels] + [config.conv_hidden_size] * (config.num_conv_layers - 1) + [config.hidden_size]
        )
        self.conv_layers = nn.ModuleList(
            [CctConvLayer(config, channels[i], channels[i + 1]) for i in range(config.num_conv_layers)]
        )
        grid_size = list(self.image_size)
        for _ in range(config.num_conv_layers):
            grid_size = [
                (
                    (size + 2 * config.conv_padding - config.conv_kernel_size) // config.conv_stride
                    + 1
                    + 2 * config.pooling_padding
                    - config.pooling_kernel_size
                )
                // config.pooling_stride
                + 1
                for size in grid_size
            ]
        if min(grid_size) < 1:
            raise ValueError(
                "The tokenizer produces an empty spatial grid. Check image_size and convolution settings."
            )
        self.grid_size = tuple(grid_size)
        self.num_patches = math.prod(grid_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.shape[1] != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} input channels, got {pixel_values.shape[1]}.")
        first_layer = cast(CctConvLayer, self.conv_layers[0])
        hidden_states = pixel_values.to(first_layer.convolution.weight.dtype)
        for layer in self.conv_layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class CctEmbeddings(nn.Module):
    def __init__(self, config: CctConfig):
        super().__init__()
        self.patch_embeddings = CctPatchEmbeddings(config)
        self.position_embeddings = None
        if config.positional_embedding != "none":
            self.position_embeddings = nn.Parameter(
                torch.zeros(1, self.patch_embeddings.num_patches, config.hidden_size),
                requires_grad=config.positional_embedding == "learnable",
            )
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.config = config

    def forward(self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        features = self.patch_embeddings(pixel_values)
        hidden_states = features.flatten(2).transpose(1, 2)
        if self.position_embeddings is not None:
            position_embeddings = self.position_embeddings
            if interpolate_pos_encoding:
                height, width = self.patch_embeddings.grid_size
                position_embeddings = position_embeddings.reshape(1, height, width, self.config.hidden_size).permute(
                    0, 3, 1, 2
                )
                position_embeddings = (
                    nn.functional.interpolate(
                        position_embeddings.float(),
                        size=features.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    .to(hidden_states.dtype)
                    .flatten(2)
                    .transpose(1, 2)
                )
            elif pixel_values.shape[-2:] != self.patch_embeddings.image_size:
                raise ValueError(
                    "Input image size differs from image_size. Set interpolate_pos_encoding=True to resize position embeddings."
                )
            hidden_states = hidden_states + position_embeddings
        return self.dropout(hidden_states)


class CctAttention(ViTAttention):
    def __init__(self, config: CctConfig):
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads.")
        super().__init__(config)


class CctMLP(ViTMLP):
    def __init__(self, config: CctConfig):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return self.fc2(hidden_states)


class CctDropPath(Dinov2DropPath):
    pass


class CctLayer(ViTLayer):
    def __init__(self, config: CctConfig, drop_path_rate: float = 0.0):
        super().__init__(config)
        self.drop_path = CctDropPath(drop_path_rate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layernorm_before(hidden_states)
        hidden_states, _ = self.attention(hidden_states, attention_mask, **kwargs)
        hidden_states = residual + self.drop_path(self.dropout(hidden_states))
        # CCT normalizes the residual stream itself before the feed-forward residual.
        hidden_states = self.layernorm_after(hidden_states)
        return hidden_states + self.drop_path(self.dropout(self.mlp(hidden_states)))


class CctSequencePooler(nn.Module):
    def __init__(self, config: CctConfig):
        super().__init__()
        self.attention_pool = nn.Linear(config.hidden_size, 1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weights = self.attention_pool(hidden_states).softmax(dim=1)
        return torch.matmul(weights.transpose(1, 2), hidden_states).squeeze(1)


@auto_docstring
class CctPreTrainedModel(PreTrainedModel):
    config: CctConfig
    base_model_prefix = "cct"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    supports_gradient_checkpointing = True
    _no_split_modules = ["CctEmbeddings", "CctLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": CctLayer, "attentions": CctAttention}
    _input_embed_layer = "patch_embeddings"

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Conv2d):
            init.kaiming_normal_(module.weight)
        elif isinstance(module, CctEmbeddings) and module.position_embeddings is not None:
            if self.config.positional_embedding == "learnable":
                init.trunc_normal_(module.position_embeddings, std=0.2)
            else:
                length, dim = module.position_embeddings.shape[1:]
                positions = torch.arange(length, dtype=torch.float32, device=module.position_embeddings.device)[
                    :, None
                ]
                frequencies = 10000 ** (2 * (torch.arange(dim, device=positions.device) // 2) / dim)
                embeddings = positions / frequencies
                embeddings[:, 0::2] = embeddings[:, 0::2].sin()
                embeddings[:, 1::2] = embeddings[:, 1::2].cos()
                init.copy_(module.position_embeddings, embeddings.unsqueeze(0))


@auto_docstring
class CctModel(CctPreTrainedModel):
    def __init__(self, config: CctConfig, add_pooling_layer: bool = True):
        r"""
        add_pooling_layer (`bool`, *optional*, defaults to `True`):
            Whether to apply learned attention pooling to the final sequence.
        """
        super().__init__(config)
        self.embeddings = CctEmbeddings(config)
        drop_path_rates = [
            config.drop_path_rate * i / max(config.num_hidden_layers - 1, 1) for i in range(config.num_hidden_layers)
        ]
        self.layers = nn.ModuleList([CctLayer(config, rate) for rate in drop_path_rates])
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pooler = CctSequencePooler(config) if add_pooling_layer else None
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring
    def forward(
        self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False, **kwargs: Unpack[TransformersKwargs]
    ) -> BaseModelOutputWithPooling:
        r"""
        Examples:

        ```python
        >>> import torch
        >>> from transformers import CctConfig, CctModel

        >>> model = CctModel(CctConfig()).eval()
        >>> with torch.no_grad():
        ...     outputs = model(torch.zeros(1, 3, 224, 224))
        >>> outputs.last_hidden_state.shape
        torch.Size([1, 196, 384])
        ```
        """
        hidden_states = self.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        attention_mask = create_bidirectional_mask(
            config=self.config, inputs_embeds=hidden_states, attention_mask=None
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, **kwargs)
        hidden_states = self.layernorm(hidden_states)
        pooled_output = self.pooler(hidden_states) if self.pooler is not None else None
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states, pooler_output=pooled_output)


@auto_docstring(
    custom_intro="Compact Convolutional Transformer with an image classification head on the sequence-pooled output."
)
class CctForImageClassification(CctPreTrainedModel):
    def __init__(self, config: CctConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.cct = CctModel(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels) if config.num_labels > 0 else nn.Identity()
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> ImageClassifierOutput:
        r"""
        Examples:

        ```python
        >>> import torch
        >>> from transformers import CctConfig, CctForImageClassification

        >>> model = CctForImageClassification(CctConfig()).eval()
        >>> pixel_values = torch.zeros(1, 3, 224, 224)
        >>> with torch.no_grad():
        ...     logits = model(pixel_values).logits
        ```
        """
        outputs = self.cct(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, **kwargs)
        logits = self.classifier(outputs.pooler_output)
        loss = self.loss_function(labels, logits, self.config, **kwargs) if labels is not None else None
        return ImageClassifierOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


__all__ = ["CctModel", "CctPreTrainedModel", "CctForImageClassification"]
