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
from dataclasses import dataclass

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torch.nn import functional as F

from ...configuration_utils import PreTrainedConfig
from ...modeling_utils import PreTrainedModel
from ...utils import ModelOutput, is_torchvision_available
from ...utils.import_utils import requires


if is_torchvision_available():
    from torchvision.models import resnet50
    from torchvision.ops import deform_conv2d


@strict
class DyHeadConfig(PreTrainedConfig):
    """ResNet-50 FPN with a stack of Dynamic Head blocks and ATSS predictions."""

    model_type = "dyhead"
    hidden_size: int = 256
    num_hidden_layers: int = 6

    def __post_init__(self, **kwargs):
        if self.hidden_size < 16 or self.hidden_size % 16:
            raise ValueError("hidden_size must be a positive multiple of 16")
        if self.num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be positive")
        if self.id2label is None:
            kwargs.setdefault("num_labels", 80)
        super().__post_init__(**kwargs)


@dataclass
class DyHeadObjectDetectionOutput(ModelOutput):
    """ATSS class logits, centerness logits and decoded xyxy boxes in input pixel coordinates."""

    logits: torch.FloatTensor | None = None
    centerness: torch.FloatTensor | None = None
    pred_boxes: torch.FloatTensor | None = None


class DyHeadSpatialConv(nn.Module):
    def __init__(self, channels, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.norm = nn.GroupNorm(16, channels)

    def forward(self, feature, offset, mask):
        return self.norm(
            deform_conv2d(feature, offset, self.conv.weight, stride=self.conv.stride, padding=(1, 1), mask=mask)
        )


class DyHeadBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial_conv_low = DyHeadSpatialConv(channels, stride=2)
        self.spatial_conv_mid = DyHeadSpatialConv(channels)
        self.spatial_conv_high = DyHeadSpatialConv(channels)
        self.spatial_conv_offset = nn.Conv2d(channels, 27, 3, padding=1)
        self.scale_attn_module = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, 1, 1), nn.ReLU(), nn.Hardsigmoid()
        )
        self.task_attn_module = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels * 4, 1),
            nn.Hardsigmoid(),
        )

    def weigh(self, x):
        return x * self.scale_attn_module(x)

    def forward(self, features):
        result = []
        for level, current in enumerate(features):
            offset, mask = self.spatial_conv_offset(current).split([18, 9], dim=1)
            mask = mask.sigmoid()
            neighbors = [self.weigh(self.spatial_conv_mid(current, offset, mask))]
            if level:
                neighbors.append(self.weigh(self.spatial_conv_low(features[level - 1], offset, mask)))
            if level + 1 < len(features):
                coarse = features[level + 1]
                h, w = coarse.shape[-2:]
                # MMCV reads the shared offset and mask buffers with the output resolution
                # of the coarser convolution, separately for each batch item.
                high_offset = offset.flatten(1)[:, : 18 * h * w].reshape(-1, 18, h, w)
                high_mask = mask.flatten(1)[:, : 9 * h * w].reshape(-1, 9, h, w)
                high = self.spatial_conv_high(coarse, high_offset, high_mask)
                neighbors.append(
                    self.weigh(F.interpolate(high, size=current.shape[-2:], mode="bilinear", align_corners=True))
                )
            fused = sum(neighbors) / len(neighbors)
            a, b, c, d = (self.task_attn_module(fused) - 0.5).chunk(4, dim=1)
            result.append(torch.maximum((2 * a + 1) * fused + b, 2 * c * fused + d))
        return result


class DyHeadPreTrainedModel(PreTrainedModel):
    config: DyHeadConfig
    base_model_prefix = "dyhead"
    main_input_name = "pixel_values"


@requires(backends=("torch", "torchvision"))
class DyHeadModel(DyHeadPreTrainedModel):
    """A Caffe-style ResNet-50 and feature pyramid refined by Dynamic Head attention."""

    def __init__(self, config):
        super().__init__(config)
        self.backbone = resnet50(weights=None)
        del self.backbone.fc
        # Caffe ResNet places downsampling in the first 1x1 convolution.
        for stage in (self.backbone.layer2, self.backbone.layer3, self.backbone.layer4):
            stage[0].conv1.stride = (2, 2)
            stage[0].conv2.stride = (1, 1)
        channels = config.hidden_size
        self.lateral_convs = nn.ModuleList(nn.Conv2d(c, channels, 1) for c in (512, 1024, 2048))
        self.fpn_convs = nn.ModuleList(
            nn.Conv2d(channels, channels, 3, padding=1, stride=1 if i < 3 else 2) for i in range(5)
        )
        self.dyhead_blocks = nn.Sequential(*(DyHeadBlock(channels) for _ in range(config.num_hidden_layers)))
        self.post_init()

    def forward(self, pixel_values: torch.FloatTensor) -> tuple[torch.Tensor, ...]:
        """Return five feature maps with strides 8 through 128."""
        backbone = self.backbone
        x = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(pixel_values))))
        x = backbone.layer1(x)
        features = []
        for stage, lateral in zip((backbone.layer2, backbone.layer3, backbone.layer4), self.lateral_convs):
            x = stage(x)
            features.append(lateral(x))
        for i in (1, 0):
            features[i] = features[i] + F.interpolate(features[i + 1], size=features[i].shape[-2:], mode="nearest")
        pyramid = [self.fpn_convs[i](f) for i, f in enumerate(features)]
        for conv in self.fpn_convs[3:]:
            pyramid.append(conv(pyramid[-1]))
        return tuple(self.dyhead_blocks(pyramid))


@requires(backends=("torch", "torchvision"))
class DyHeadForObjectDetection(DyHeadPreTrainedModel):
    """ATSS inference with one square anchor per pyramid location."""

    def __init__(self, config):
        super().__init__(config)
        self.dyhead = DyHeadModel(config)
        self.atss_cls = nn.Conv2d(config.hidden_size, config.num_labels, 1)
        self.atss_reg = nn.Conv2d(config.hidden_size, 4, 1)
        self.atss_centerness = nn.Conv2d(config.hidden_size, 1, 1)
        self.scales = nn.Parameter(torch.ones(5))
        self.post_init()

    def forward(self, pixel_values: torch.FloatTensor) -> DyHeadObjectDetectionOutput:
        """Decode anchor deltas for a batch of normalized, padded BGR images."""
        logits, centerness, boxes = [], [], []
        for index, feature in enumerate(self.dyhead(pixel_values)):
            stride = 8 << index
            logits.append(self.atss_cls(feature).flatten(2).transpose(1, 2))
            centerness.append(self.atss_centerness(feature).flatten(1))
            delta = self.atss_reg(feature).flatten(2).transpose(1, 2) * self.scales[index]
            y, x = torch.meshgrid(
                torch.arange(feature.shape[-2], device=feature.device),
                torch.arange(feature.shape[-1], device=feature.device),
                indexing="ij",
            )
            centers = (torch.stack([x, y], dim=-1).reshape(-1, 2) + 0.5) * stride + delta[..., :2] * 0.1 * (8 * stride)
            half = (delta[..., 2:] * 0.2).clamp(-4.135, 4.135).exp() * (4 * stride)
            boxes.append(torch.cat([centers - half, centers + half], dim=-1))
        return DyHeadObjectDetectionOutput(
            logits=torch.cat(logits, 1), centerness=torch.cat(centerness, 1), pred_boxes=torch.cat(boxes, 1)
        )


__all__ = ["DyHeadConfig", "DyHeadModel", "DyHeadPreTrainedModel", "DyHeadForObjectDetection"]
