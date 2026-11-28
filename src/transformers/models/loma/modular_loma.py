# Copyright 2026 the HuggingFace Team. All rights reserved.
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
from dataclasses import dataclass

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torch.nn import functional as F

from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...masking_utils import create_bidirectional_mask
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.output_capturing import capture_outputs
from ..auto import AutoBackbone, AutoConfig
from ..auto.modeling_auto import AutoModelForKeypointDetection
from ..lightglue.configuration_lightglue import LightGlueConfig
from ..lightglue.image_processing_lightglue import LightGlueImageProcessor, LightGlueImageProcessorKwargs
from ..lightglue.modeling_lightglue import (
    LightGlueAttention,
    LightGlueMatchAssignmentLayer,
    LightGlueMLP,
    LightGluePositionalEncoder,
    LightGluePreTrainedModel,
    LightGlueTransformerLayer,
)


@auto_docstring
@strict
class LoMaVgg19EncoderConfig(PreTrainedConfig):
    r"""
    in_channels (`int`, *optional*, defaults to 3):
        Number of input image channels.
    hidden_sizes (`list[int]` or `tuple[int, ...]`, *optional*, defaults to `(64, 128, 256, 512)`):
        Number of channels in the four VGG encoder stages.
    num_hidden_layers (`list[int]` or `tuple[int, ...]`, *optional*, defaults to `(2, 2, 4, 4)`):
        Number of convolution blocks in each VGG encoder stage.
    conv_kernel_size (`int`, *optional*, defaults to 3):
        Kernel size used by the convolution blocks.
    """

    in_channels: int = 3
    hidden_sizes: list[int] | tuple[int, ...] = (64, 128, 256, 512)
    num_hidden_layers: list[int] | tuple[int, ...] = (2, 2, 4, 4)
    conv_kernel_size: int = 3

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if len(self.hidden_sizes) != len(self.num_hidden_layers):
            raise ValueError("hidden_sizes and num_hidden_layers must have the same length")
        if any(num_hidden_layers < 1 for num_hidden_layers in self.num_hidden_layers):
            raise ValueError("num_hidden_layers must contain only positive values")


@auto_docstring
@strict
class LoMaDescriptorDecoderConfig(PreTrainedConfig):
    r"""
    scales (`list[str]`, *optional*, defaults to `["14", "8", "4", "2", "1"]`):
        Names of the decoder stages, ordered from the auxiliary backbone resolution to the image resolution.
    hidden_sizes (`list[int]`, *optional*, defaults to `[768, 512, 256, 64, 32]`):
        Number of channels in the intermediate convolution of each decoder stage.
    context_channels (`list[int]`, *optional*, defaults to `[512, 256, 128, 32, 1]`):
        Number of context channels produced by each decoder stage.
    """

    scales: list[str] | tuple[str, ...] = ("14", "8", "4", "2", "1")
    hidden_sizes: list[int] | tuple[int, ...] = (768, 512, 256, 64, 32)
    context_channels: list[int] | tuple[int, ...] = (512, 256, 128, 32, 1)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if len(self.scales) != len(self.hidden_sizes) or len(self.scales) != len(self.context_channels):
            raise ValueError("scales, hidden_sizes, and context_channels must have the same length")


@auto_docstring(checkpoint="Falcon7211/loma-b")
@strict
class LoMaConfig(LightGlueConfig):
    r"""
    keypoint_detector_config (`Union[AutoConfig, dict]`, *optional*, defaults to `SuperPointConfig`):
        Configuration of the keypoint detector. The initial LoMa integration supports SuperPoint.
    input_descriptor_dim (`int`, *optional*, defaults to 256):
        Dimension of the local descriptors supplied by the descriptor network.
    descriptor_dim (`int`, *optional*, defaults to 256):
        Dimension of the descriptors used by the matching transformer.
    num_hidden_layers (`int`, *optional*, defaults to 9):
        Number of self- and cross-attention layers in the matching transformer.
    filter_threshold (`float`, *optional*, defaults to 0.1):
        Confidence threshold used to retain mutual matches.
    descriptor_hidden_blocks (`int`, *optional*, defaults to 5):
        Number of depthwise refinement blocks at each decoder scale in the local descriptor network.
    encoder_config (`LoMaVgg19EncoderConfig`, *optional*):
        Configuration for LoMa's VGG-19-style local encoder.
    decoder_config (`LoMaDescriptorDecoderConfig`, *optional*):
        Configuration for LoMa's multi-scale local descriptor decoder.
    backbone_config (`Union[AutoConfig, dict]`, *optional*):
        Configuration for the auxiliary backbone encoder (DINOv2 by default) used in the descriptor network.

    Examples:
        ```python
        >>> from transformers import LoMaConfig

        >>> config = LoMaConfig()
        >>> config.num_attention_heads
        4
        ```
    """

    model_type = "loma"
    sub_configs_defaults = {
        "keypoint_detector_config": SubConfigSpec(config_class=AutoConfig, model_type="superpoint"),
        "encoder_config": SubConfigSpec(config_class=LoMaVgg19EncoderConfig),
        "decoder_config": SubConfigSpec(config_class=LoMaDescriptorDecoderConfig),
        "backbone_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="dinov2",
            init_kwargs={
                "hidden_size": 1024,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "patch_size": 14,
                "image_size": 518,
                "out_features": ["stage24"],
                "reshape_hidden_states": True,
            },
        ),
    }

    input_descriptor_dim: int = 256
    descriptor_dim: int = 256
    num_hidden_layers: int = 9
    filter_threshold: float = 0.1
    descriptor_hidden_blocks: int = 5
    hidden_act: str = "gelu"
    encoder_config: dict | LoMaVgg19EncoderConfig | None = None
    decoder_config: dict | LoMaDescriptorDecoderConfig | None = None
    backbone_config: dict | PreTrainedConfig | None = None

    # Fields inherited from LightGlueConfig but not used by LoMa's matching architecture.
    depth_confidence = AttributeError()
    width_confidence = AttributeError()


class LoMaConvBlock(nn.Module):
    """A single convolution block: Conv2d → BatchNorm2d → ReLU → Conv2d (1x1)."""

    def __init__(self, in_channels: int, out_channels: int, depthwise: bool, kernel_size: int) -> None:
        super().__init__()
        if depthwise and out_channels % in_channels != 0:
            raise ValueError("The output channels of a depthwise block must be divisible by its input channels")
        groups = in_channels if depthwise else 1
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=groups
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(out_channels, out_channels, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv(hidden_states)
        hidden_states = self.norm(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.pointwise(hidden_states)
        return hidden_states


class LoMaConvRefiner(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        hidden_blocks: int,
    ) -> None:
        super().__init__()
        self.block1 = LoMaConvBlock(in_channels, hidden_channels, depthwise=False, kernel_size=1)
        self.hidden_blocks = nn.ModuleList(
            [
                LoMaConvBlock(hidden_channels, hidden_channels, depthwise=True, kernel_size=5)
                for _ in range(hidden_blocks)
            ]
        )
        self.out_conv = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        initial_features = self.block1(feature_map)
        refined_features = initial_features
        for block in self.hidden_blocks:
            refined_features = block(refined_features)
        return self.out_conv((refined_features + initial_features) / 1.4)


class LoMaVgg19Block(nn.Module):
    """A VGG convolution block with batch normalization and ReLU activation."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv(hidden_states)
        hidden_states = self.norm(hidden_states)
        return self.activation(hidden_states)


class LoMaVgg19Stage(nn.Module):
    """A sequence of VGG convolution blocks followed by spatial downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        kernel_size: int,
        pool_kernel_size: int = 2,
        pool_stride: int = 2,
    ) -> None:
        super().__init__()
        blocks = []
        for _ in range(num_blocks):
            blocks.append(LoMaVgg19Block(in_channels, out_channels, kernel_size))
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.MaxPool2d(kernel_size=pool_kernel_size, stride=pool_stride)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        feature_map = hidden_states
        return self.pool(feature_map), feature_map


class LoMaVgg19Encoder(nn.Module):
    """VGG-19 with batch normalization that returns feature maps before each pooling operation."""

    def __init__(self, config: LoMaVgg19EncoderConfig) -> None:
        super().__init__()
        in_channels = config.in_channels
        self.layers = nn.ModuleList()
        for out_channels, num_blocks in zip(config.hidden_sizes, config.num_hidden_layers):
            self.layers.append(LoMaVgg19Stage(in_channels, out_channels, num_blocks, config.conv_kernel_size))
            in_channels = out_channels

    def forward(self, pixel_values: torch.Tensor) -> list[torch.Tensor]:
        feature_maps = []
        for layer in self.layers:
            pixel_values, feature_map = layer(pixel_values)
            feature_maps.append(feature_map)
        return feature_maps


class LoMaDescriptorDecoder(nn.Module):
    def __init__(self, config: "LoMaConfig") -> None:
        super().__init__()
        if not isinstance(config.backbone_config, PreTrainedConfig):
            raise TypeError("`config.backbone_config` must be a `PreTrainedConfig` instance.")
        if not isinstance(config.encoder_config, LoMaVgg19EncoderConfig):
            raise TypeError("`config.encoder_config` must be a `LoMaVgg19EncoderConfig` instance.")
        if not isinstance(config.decoder_config, LoMaDescriptorDecoderConfig):
            raise TypeError("`config.decoder_config` must be a `LoMaDescriptorDecoderConfig` instance.")
        descriptor_dim = config.input_descriptor_dim
        hidden_blocks = config.descriptor_hidden_blocks
        backbone_hidden_size = config.backbone_config.hidden_size
        self.descriptor_dim = descriptor_dim
        self.scales = config.decoder_config.scales
        feature_channels = [backbone_hidden_size, *reversed(config.encoder_config.hidden_sizes)]
        if len(feature_channels) != len(self.scales):
            raise ValueError("decoder_config.scales must have one more entry than encoder_config.hidden_sizes")

        layers = {}
        previous_context_channels = 0
        for scale, num_feature_channels, hidden_size, context_channels in zip(
            self.scales,
            feature_channels,
            config.decoder_config.hidden_sizes,
            config.decoder_config.context_channels,
        ):
            layers[scale] = LoMaConvRefiner(
                num_feature_channels + previous_context_channels,
                hidden_size,
                context_channels + descriptor_dim,
                hidden_blocks,
            )
            previous_context_channels = context_channels
        self.layers = nn.ModuleDict(layers)

    def forward(
        self, feature_map: torch.Tensor, scale: str, context: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if context is not None:
            feature_map = torch.cat((feature_map, context), dim=1)
        output = self.layers[scale](feature_map)
        return output[:, : self.descriptor_dim], output[:, self.descriptor_dim :]


class LoMaDescriptorNetwork(nn.Module):
    """LoMa's DeDoDe-style descriptor network.

    The network produces a dense descriptor grid from an RGB image. `describe_keypoints` bilinearly samples that grid
    at normalized keypoint coordinates in the `[-1, 1]` range used by `torch.nn.functional.grid_sample`.
    """

    def __init__(self, config: "LoMaConfig") -> None:
        super().__init__()
        self.encoder = LoMaVgg19Encoder(config.encoder_config)
        self.auxiliary_backbone = AutoBackbone.from_config(config.backbone_config)
        self.decoder = LoMaDescriptorDecoder(config)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feature_maps = self.encoder(pixel_values)
        feature_maps.append(self.auxiliary_backbone(pixel_values).feature_maps[-1])

        descriptor_grid = pixel_values.new_zeros(
            pixel_values.shape[0], self.decoder.descriptor_dim, *feature_maps[-1].shape[-2:]
        )
        context = None

        for index, (feature_map, scale) in enumerate(zip(reversed(feature_maps), self.decoder.scales)):
            descriptor_update, context = self.decoder(feature_map, scale=scale, context=context)
            descriptor_grid = descriptor_grid + descriptor_update
            if index < len(self.decoder.scales) - 1:
                descriptor_grid = F.interpolate(
                    descriptor_grid, size=feature_maps[-(index + 2)].shape[-2:], mode="bilinear", align_corners=False
                )
                context = F.interpolate(
                    context, size=feature_maps[-(index + 2)].shape[-2:], mode="bilinear", align_corners=False
                )

        return descriptor_grid

    def describe_keypoints(self, pixel_values: torch.Tensor, keypoints: torch.Tensor) -> torch.Tensor:
        descriptor_grid = self(pixel_values)
        return F.grid_sample(
            descriptor_grid.float(), keypoints[:, None].float(), mode="bilinear", align_corners=False
        )[:, :, 0].mT.to(descriptor_grid.dtype)


@auto_docstring(
    custom_intro="""
    Base class for outputs of LoMa keypoint matching models. The number of keypoints can vary between image pairs, so
    `mask` identifies valid keypoints in the batched output.
    """
)
@dataclass
class LoMaKeypointMatchingOutput(ModelOutput):
    r"""
    matches (`torch.LongTensor` of shape `(batch_size, 2, num_keypoints)`):
        Index of keypoint matched in the other image, or -1 for unmatched points.
    matching_scores (`torch.FloatTensor` of shape `(batch_size, 2, num_keypoints)`):
        Confidence scores of predicted matches.
    keypoints (`torch.FloatTensor` of shape `(batch_size, 2, num_keypoints, 2)`):
        Normalized `(x, y)` coordinates of predicted keypoints.
    mask (`torch.BoolTensor` of shape `(batch_size, 2, num_keypoints)`):
        Mask indicating valid keypoints.
    hidden_states (`tuple(torch.FloatTensor)`, *optional*):
        Tuple of `torch.FloatTensor` (one for the input of the first layer and one for each layer)
        of shape `(batch_size * 2, num_keypoints, descriptor_dim)`.
    """

    matches: torch.LongTensor | None = None
    matching_scores: torch.FloatTensor | None = None
    keypoints: torch.FloatTensor | None = None
    mask: torch.BoolTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None


class LoMaPositionalEncoder(LightGluePositionalEncoder):
    pass


class LoMaAttention(LightGlueAttention):
    def __init__(self, config: "LoMaConfig", layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.is_causal = False


class LoMaMLP(LightGlueMLP):
    pass


class LoMaTransformerLayer(LightGlueTransformerLayer):
    pass


class LoMaMatchAssignmentLayer(LightGlueMatchAssignmentLayer):
    def __init__(self, config: "LoMaConfig") -> None:
        super().__init__(config)
        del self.matchability

    def forward(
        self,
        descriptors: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, num_keypoints, descriptor_dim = descriptors.shape
        m_descriptors = self.final_projection(descriptors) / self.descriptor_dim**0.25
        m_descriptors = m_descriptors.reshape(batch_size // 2, 2, num_keypoints, descriptor_dim)
        descriptors_0, descriptors_1 = m_descriptors[:, 0], m_descriptors[:, 1]

        similarity = descriptors_0 @ descriptors_1.transpose(-1, -2)
        if mask is not None:
            mask = mask.reshape(batch_size // 2, 2, num_keypoints)
            mask_0, mask_1 = mask[:, 0], mask[:, 1]
            valid_pairs = mask_0.unsqueeze(-1).bool() & mask_1.unsqueeze(-2).bool()
            similarity = similarity.masked_fill(~valid_pairs, torch.finfo(similarity.dtype).min)
            return (F.softmax(similarity, dim=2) * F.softmax(similarity, dim=1)).masked_fill(~valid_pairs, 0.0)

        return F.softmax(similarity, dim=2) * F.softmax(similarity, dim=1)

    def get_matchability(self, descriptors: torch.Tensor) -> torch.Tensor:
        raise AttributeError("Not needed in LoMa")


class LoMaPreTrainedModel(LightGluePreTrainedModel):
    config: LoMaConfig
    base_model_prefix = "model"
    _keys_to_ignore_on_load_unexpected = [
        r"^(log_assignment\.\d+|match_assignment|matcher\.match_assignment)\.matchability\."
    ]


@auto_docstring(
    custom_intro="""
    LoMa transformer matcher that refines local descriptors with alternating self- and cross-attention and predicts
    mutual keypoint matches via dual-softmax assignment.
    """
)
class LoMaMatcherDecoder(LoMaPreTrainedModel):
    _can_record_outputs = {
        "hidden_states": LoMaTransformerLayer,
    }

    def __init__(self, config: LoMaConfig):
        super().__init__(config)
        # CODEPATH: loma-b has input_descriptor_dim == descriptor_dim (no projection); loma-l / loma-g project 256 -> 512 / 1024
        if config.input_descriptor_dim == config.descriptor_dim:
            self.input_projection = nn.Identity()
        else:
            self.input_projection = nn.Linear(config.input_descriptor_dim, config.descriptor_dim, bias=True)
        self.positional_encoder = LoMaPositionalEncoder(config)
        self.layers = nn.ModuleList(
            [LoMaTransformerLayer(config, layer_idx=layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.match_assignment = LoMaMatchAssignmentLayer(config)
        self.filter_threshold = config.filter_threshold
        self.post_init()

    @capture_outputs
    @auto_docstring
    def forward(
        self,
        keypoints: torch.FloatTensor,
        descriptors: torch.FloatTensor,
        mask: torch.BoolTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> LoMaKeypointMatchingOutput:
        r"""
        keypoints (`torch.FloatTensor` of shape `(batch_size * 2, num_keypoints, 2)`):
            Normalized `(x, y)` coordinates in the `[-1, 1]` range used by the rotary positional encoding.
        descriptors (`torch.FloatTensor` of shape `(batch_size, 2, num_keypoints, input_descriptor_dim)`):
            Local descriptors extracted for each keypoint in the image pair.
        mask (`torch.BoolTensor` of shape `(batch_size, 2, num_keypoints)`):
            Boolean mask indicating valid keypoints.
        """
        batch_size, _, num_keypoints, input_descriptor_dim = descriptors.shape
        if num_keypoints == 0:
            shape = (batch_size, 2, 0)
            return LoMaKeypointMatchingOutput(
                matches=torch.full(shape, -1, dtype=torch.long, device=descriptors.device),
                matching_scores=descriptors.new_zeros(shape),
                mask=mask.reshape(shape),
            )

        # Interleave image pairs into (batch*2, num_keypoints, dim) for LightGlue-compatible layers
        descriptors = self.input_projection(descriptors.reshape(batch_size * 2, num_keypoints, input_descriptor_dim))
        keypoints_flat = keypoints.reshape(batch_size * 2, num_keypoints, 2)
        position_embeddings = self.positional_encoder(keypoints_flat)
        position_embeddings = position_embeddings[0]  # (cos, sin) tuple

        mask_flat = mask.reshape(batch_size * 2, num_keypoints)
        attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=descriptors[:, 0:1, :],
            attention_mask=mask_flat,
            allow_is_bidirectional_skip=False,
        )

        for layer in self.layers:
            descriptors, _, _ = layer(descriptors, position_embeddings, attention_mask)

        scores = self.match_assignment(descriptors, mask_flat)

        # Extract mutual matches from the score matrix
        maximum_scores_0, maximum_scores_1 = scores.max(dim=2), scores.max(dim=1)
        matches_0, matches_1 = maximum_scores_0.indices, maximum_scores_1.indices
        indices = torch.arange(num_keypoints, device=scores.device)[None]
        mutual_0 = indices == matches_1.gather(1, matches_0)
        mutual_1 = indices == matches_0.gather(1, matches_1)

        mask_paired = mask.reshape(batch_size, 2, num_keypoints)
        mask_0, mask_1 = mask_paired[:, 0].bool(), mask_paired[:, 1].bool()
        valid_0 = mutual_0 & (maximum_scores_0.values > self.filter_threshold) & mask_0 & mask_1.gather(1, matches_0)
        valid_1 = mutual_1 & valid_0.gather(1, matches_1) & mask_1
        matching_scores_0 = torch.where(valid_0, maximum_scores_0.values, torch.zeros_like(maximum_scores_0.values))
        matching_scores_1 = torch.where(valid_1, maximum_scores_1.values, torch.zeros_like(maximum_scores_1.values))
        matches_0 = torch.where(valid_0, matches_0, torch.full_like(matches_0, -1))
        matches_1 = torch.where(valid_1, matches_1, torch.full_like(matches_1, -1))
        matches = torch.stack((matches_0, matches_1), dim=1)
        matching_scores = torch.stack((matching_scores_0, matching_scores_1), dim=1)

        return LoMaKeypointMatchingOutput(
            matches=matches,
            matching_scores=matching_scores,
            mask=mask_paired,
        )


@auto_docstring(
    custom_intro="""
    LoMa model taking image pairs as inputs and returning keypoint correspondences. Note that LoMa is an inference-only
    model and does not support training.
    """
)
class LoMaForKeypointMatching(LoMaPreTrainedModel):
    def __init__(self, config: LoMaConfig):
        super().__init__(config)
        self.keypoint_detector = AutoModelForKeypointDetection.from_config(config.keypoint_detector_config)
        self.descriptor_network = LoMaDescriptorNetwork(config)
        self.matcher = LoMaMatcherDecoder(config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.FloatTensor,
        keypoints: torch.FloatTensor | None = None,
        mask: torch.BoolTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | LoMaKeypointMatchingOutput:
        """
        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, 2, num_channels, height, width)`):
                A batch of image pairs. Each image has 3 RGB channels (or `num_channels` configured on the auxiliary
                backbone), and the two images in each pair must have the same spatial dimensions.
            keypoints (`torch.FloatTensor` of shape `(batch_size, 2, num_keypoints, 2)`, *optional*):
                Normalized `(x, y)` coordinates in the `[0, 1]` range. When omitted, SuperPoint detects keypoints
                for each image in the pair.
            mask (`torch.BoolTensor` of shape `(batch_size, 2, num_keypoints)`, *optional*):
                Mask indicating valid pre-computed keypoints. If omitted with `keypoints`, every supplied keypoint is
                considered valid.
        """
        batch_size, _, num_channels, height, width = pixel_values.shape
        pixel_values_flat = pixel_values.reshape(batch_size * 2, num_channels, height, width)

        if keypoints is None:
            if num_channels == 3:
                grayscale_pixel_values = (
                    0.2989 * pixel_values_flat[:, 0:1]
                    + 0.5870 * pixel_values_flat[:, 1:2]
                    + 0.1140 * pixel_values_flat[:, 2:3]
                )
            else:
                grayscale_pixel_values = pixel_values_flat
            keypoint_detections = self.keypoint_detector(grayscale_pixel_values, return_dict=True)
            detected_keypoints = keypoint_detections.keypoints
            detected_mask = keypoint_detections.mask
            if detected_keypoints is None or detected_mask is None:
                raise ValueError("`keypoint_detector` did not return `keypoints` and `mask`.")
            keypoints_tensor = detected_keypoints.reshape(batch_size, 2, -1, 2).to(pixel_values)
            mask_tensor = detected_mask.reshape(batch_size, 2, -1).bool()
        else:
            keypoints_tensor = keypoints.to(pixel_values)
            if mask is None:
                mask_tensor = torch.ones(keypoints_tensor.shape[:-1], dtype=torch.bool, device=keypoints_tensor.device)
            else:
                mask_tensor = mask.to(device=keypoints_tensor.device, dtype=torch.bool)

        descriptor_keypoints = keypoints_tensor.reshape(batch_size * 2, -1, 2) * 2 - 1
        descriptors = self.descriptor_network.describe_keypoints(pixel_values_flat, descriptor_keypoints)
        descriptors = descriptors.reshape(batch_size, 2, -1, self.config.input_descriptor_dim).to(pixel_values)

        # Reuse the already-normalized [-1, 1] descriptor keypoints for the matcher's positional encoding.
        # This normalizes each axis independently (x and y both span [-1, 1]) which is required for the
        # rotary positional encoding.
        keypoints_flat = descriptor_keypoints
        matching_outputs = self.matcher(keypoints_flat, descriptors, mask_tensor, return_dict=True, **kwargs)

        return LoMaKeypointMatchingOutput(
            matches=matching_outputs.matches,
            matching_scores=matching_outputs.matching_scores,
            keypoints=keypoints_tensor,
            mask=mask_tensor,
            hidden_states=matching_outputs.hidden_states,
        )


class LoMaImageProcessorKwargs(LightGlueImageProcessorKwargs):
    pass


class LoMaImageProcessor(LightGlueImageProcessor):
    size = {"height": 784, "width": 784}
    do_grayscale = False


__all__ = [
    "LoMaConfig",
    "LoMaPreTrainedModel",
    "LoMaForKeypointMatching",
    "LoMaImageProcessor",
]
