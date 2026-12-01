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
"""PyTorch MASA (Matching Anything by Segmenting Anything) model."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ... import initialization as init
from ...backbone_utils import load_backbone
from ...modeling_outputs import ModelOutput
from ...modeling_utils import PreTrainedModel
from ...utils import auto_docstring, is_torchvision_available, requires_backends
from .configuration_masa import MasaConfig


if is_torchvision_available():
    from torchvision.ops import deform_conv2d, roi_align


@dataclass
@auto_docstring(
    custom_intro="""
    Output of [`MasaForObjectTracking`].
    """
)
class MasaObjectTrackingOutput(ModelOutput):
    r"""
    embeddings (`list[torch.FloatTensor]`):
        List with one tensor of shape `(num_boxes, embed_dim)` per image, holding the instance embeddings of the
        boxes given to the model.
    feature_maps (`tuple[torch.FloatTensor]`):
        Multi-level feature maps of shape `(batch_size, fpn_out_channels, height / stride, width / stride)` produced
        by the MASA adapter.
    """

    embeddings: list[torch.FloatTensor] | None = None
    feature_maps: tuple[torch.FloatTensor, ...] | None = None


class MasaConvNorm(nn.Module):
    """Convolution followed by a normalization layer (and an optional activation)."""

    def __init__(self, in_channels, out_channels, kernel_size, norm, padding=0, activation=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.norm = norm
        self.activation = nn.ReLU() if activation else nn.Identity()

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.activation(self.norm(self.conv(hidden_states)))


class MasaFeaturePyramid(nn.Module):
    """Feature pyramid network turning the four backbone feature maps into `num_fpn_outputs` levels."""

    def __init__(self, config: MasaConfig, in_channels: list[int]):
        super().__init__()
        out_channels = config.fpn_out_channels
        self.num_outputs = config.num_fpn_outputs
        self.lateral_convs = nn.ModuleList(
            [MasaConvNorm(channels, out_channels, 1, nn.BatchNorm2d(out_channels)) for channels in in_channels]
        )
        self.fpn_convs = nn.ModuleList(
            [MasaConvNorm(out_channels, out_channels, 3, nn.BatchNorm2d(out_channels), padding=1) for _ in in_channels]
        )

    def forward(self, features: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        laterals = [lateral(feature) for lateral, feature in zip(self.lateral_convs, features)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(laterals[i], size=laterals[i - 1].shape[2:])
        outputs = [fpn_conv(lateral) for fpn_conv, lateral in zip(self.fpn_convs, laterals)]
        for _ in range(self.num_outputs - len(outputs)):
            outputs.append(F.max_pool2d(outputs[-1], 1, stride=2))
        return tuple(outputs)


class MasaModulatedDeformConv(nn.Module):
    """3x3 modulated deformable convolution (DCNv2) followed by a group normalization."""

    def __init__(self, in_channels, out_channels, num_groups, stride=1):
        super().__init__()
        self.stride = stride
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.empty(out_channels, in_channels, 3, 3))
        self.norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, hidden_states: Tensor, offset: Tensor, mask: Tensor) -> Tensor:
        requires_backends(self, ["torchvision"])
        height = (hidden_states.shape[-2] + 2 - 3) // self.stride + 1
        width = (hidden_states.shape[-1] + 2 - 3) // self.stride + 1
        if offset.shape[-2:] != (height, width):
            # The original implementation (mmcv) does not check that the offsets have the spatial size of the output
            # and indexes their memory as if they had. The released checkpoints were trained like this, so the same
            # (flat) reinterpretation is reproduced here, independently for every sample of the batch (the original
            # model only supports a batch size of 1). It can be avoided with `config.fix_upsample=True`.
            batch_size = offset.shape[0]
            offset = offset.reshape(batch_size, -1)[:, : offset.shape[1] * height * width]
            offset = offset.reshape(batch_size, -1, height, width)
            mask = mask.reshape(batch_size, -1)[:, : mask.shape[1] * height * width]
            mask = mask.reshape(batch_size, -1, height, width)
        hidden_states = deform_conv2d(
            hidden_states.contiguous(), offset, self.conv.weight, stride=self.stride, padding=1, mask=mask
        )
        return self.norm(hidden_states)


class MasaDeformFusionBlock(nn.Module):
    """
    Modified DyHead block fusing a feature map with its neighbouring levels using modulated deformable convolutions.
    The scale-aware and task-aware attentions of DyHead are removed.
    """

    def __init__(self, config: MasaConfig):
        super().__init__()
        channels = config.fpn_out_channels
        groups = config.deform_fusion_num_groups
        self.fix_upsample = config.fix_upsample
        # (offset_y, offset_x, mask) for each of the 3x3 sampling points and each of the 3 input levels
        self.offset_dim = 3 * 2 * 3 * 3
        self.spatial_conv_offset = nn.Conv2d(channels, 3 * 3 * 3 * 3, 3, padding=1)
        self.spatial_conv_high = MasaModulatedDeformConv(channels, channels, groups)
        self.spatial_conv_mid = MasaModulatedDeformConv(channels, channels, groups)
        self.spatial_conv_low = MasaModulatedDeformConv(channels, channels, groups, stride=2)

    def forward(self, features: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        outputs = []
        for level, feature in enumerate(features):
            offset_and_mask = self.spatial_conv_offset(feature)
            offsets = offset_and_mask[:, : self.offset_dim].chunk(3, dim=1)
            masks = offset_and_mask[:, self.offset_dim :].sigmoid().chunk(3, dim=1)

            summed = self.spatial_conv_mid(feature, offsets[0], masks[0])
            num_levels = 1
            if level > 0:
                summed = summed + self.spatial_conv_low(features[level - 1], offsets[1], masks[1])
                num_levels += 1
            if level < len(features) - 1:
                if self.fix_upsample:
                    upsampled = F.interpolate(
                        features[level + 1], size=feature.shape[-2:], mode="bilinear", align_corners=True
                    )
                    summed = summed + self.spatial_conv_high(upsampled, offsets[2], masks[2])
                else:
                    # same order as the original implementation (which the checkpoints were trained with):
                    # convolve first, then upsample
                    high = self.spatial_conv_high(features[level + 1], offsets[2], masks[2])
                    summed = summed + F.interpolate(high, size=feature.shape[-2:], mode="bilinear", align_corners=True)
                num_levels += 1
            outputs.append(summed / num_levels)
        return tuple(outputs)


class MasaDeformFusion(nn.Module):
    def __init__(self, config: MasaConfig):
        super().__init__()
        self.dyhead_blocks = nn.ModuleList(
            [MasaDeformFusionBlock(config) for _ in range(config.num_deform_fusion_blocks)]
        )

    def forward(self, features: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        for block in self.dyhead_blocks:
            features = block(features)
        return features


class MasaAdapter(nn.Module):
    """The MASA adapter: a feature pyramid followed by deformable fusion blocks."""

    def __init__(self, config: MasaConfig, in_channels: list[int]):
        super().__init__()
        self.fpn = MasaFeaturePyramid(config, in_channels)
        self.deform_fusion = MasaDeformFusion(config)

    def forward(self, features: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        return self.deform_fusion(self.fpn(features))


class MasaTrackHead(nn.Module):
    """Quasi-dense embedding head: RoI features -> convs -> fully connected layers -> instance embedding."""

    def __init__(self, config: MasaConfig):
        super().__init__()
        channels = config.fpn_out_channels
        self.config = config
        self.convs = nn.ModuleList(
            [
                MasaConvNorm(
                    channels, channels, 3, nn.GroupNorm(config.embed_num_groups, channels), padding=1, activation=True
                )
                for _ in range(config.embed_num_convs)
            ]
        )
        self.fc = nn.Linear(channels * config.roi_output_size**2, config.embed_fc_hidden_size)
        self.fc_embed = nn.Linear(config.embed_fc_hidden_size, config.embed_dim)

    def extract_roi_features(self, feature_maps: tuple[Tensor, ...], boxes: list[Tensor]) -> Tensor:
        """RoIAlign every box on the pyramid level matching its scale."""
        requires_backends(self, ["torchvision"])
        strides = self.config.roi_feature_strides
        feature_maps = feature_maps[: len(strides)]
        rois = torch.cat(
            [
                torch.cat([boxes_per_image.new_full((len(boxes_per_image), 1), i), boxes_per_image], dim=1)
                for i, boxes_per_image in enumerate(boxes)
            ]
        ).to(feature_maps[0].dtype)
        scale = torch.sqrt((rois[:, 3] - rois[:, 1]) * (rois[:, 4] - rois[:, 2]))
        levels = torch.floor(torch.log2(scale / self.config.roi_finest_scale + 1e-6))
        levels = levels.clamp(min=0, max=len(feature_maps) - 1).long()

        size = self.config.roi_output_size
        roi_features = feature_maps[0].new_zeros(len(rois), feature_maps[0].shape[1], size, size)
        for level, (feature_map, stride) in enumerate(zip(feature_maps, strides)):
            indices = (levels == level).nonzero(as_tuple=True)[0]
            if len(indices) > 0:
                roi_features[indices] = roi_align(
                    feature_map,
                    rois[indices],
                    (size, size),
                    spatial_scale=1.0 / stride,
                    sampling_ratio=0,
                    aligned=True,
                )
        return roi_features

    def forward(self, feature_maps: tuple[Tensor, ...], boxes: list[Tensor]) -> list[Tensor]:
        hidden_states = self.extract_roi_features(feature_maps, boxes)
        for conv in self.convs:
            hidden_states = conv(hidden_states)
        hidden_states = F.relu(self.fc(hidden_states.flatten(1)))
        embeddings = self.fc_embed(hidden_states)
        return list(embeddings.split([len(boxes_per_image) for boxes_per_image in boxes]))


@auto_docstring
class MasaPreTrainedModel(PreTrainedModel):
    config: MasaConfig
    base_model_prefix = "masa"
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, MasaModulatedDeformConv):
            init.kaiming_uniform_(module.conv.weight, a=math.sqrt(5))
        elif isinstance(module, MasaDeformFusionBlock):
            # the offsets start at zero so that the deformable convolutions start as regular convolutions
            init.zeros_(module.spatial_conv_offset.weight)
            init.zeros_(module.spatial_conv_offset.bias)


@auto_docstring(
    custom_intro="""
    MASA model: a backbone and the MASA adapter, producing multi-level appearance feature maps.
    """
)
class MasaModel(MasaPreTrainedModel):
    def __init__(self, config: MasaConfig):
        super().__init__(config)
        self.backbone = load_backbone(config)
        self.adapter = MasaAdapter(config, self.backbone.channels)
        self.post_init()

    @auto_docstring
    def forward(self, pixel_values: Tensor, **kwargs) -> tuple[Tensor, ...]:
        r"""
        Returns the tuple of `num_fpn_outputs` feature maps produced by the adapter.
        """
        features = self.backbone(pixel_values).feature_maps
        return self.adapter(features)


@auto_docstring(
    custom_intro="""
    MASA model computing instance embeddings for given boxes. Embeddings of the same object in different frames are
    close to each other, which allows to track objects with the [`MasaTracker`].
    """
)
class MasaForObjectTracking(MasaPreTrainedModel):
    def __init__(self, config: MasaConfig):
        super().__init__(config)
        self.masa = MasaModel(config)
        self.track_head = MasaTrackHead(config)
        self.post_init()

    @auto_docstring
    def forward(self, pixel_values: Tensor, boxes: list[Tensor], **kwargs) -> MasaObjectTrackingOutput:
        r"""
        boxes (`list[torch.FloatTensor]`):
            List with one tensor of shape `(num_boxes, 4)` per image, with boxes in `(x0, y0, x1, y1)` format and in
            the pixel coordinates of `pixel_values` (i.e. after resizing).

        Examples:

        ```python
        >>> import torch
        >>> from transformers import MasaForObjectTracking

        >>> model = MasaForObjectTracking.from_pretrained("dereksiyuanli/masa")
        >>> pixel_values = torch.randn(1, 3, 640, 640)
        >>> boxes = [torch.tensor([[10.0, 20.0, 200.0, 300.0]])]
        >>> outputs = model(pixel_values=pixel_values, boxes=boxes)
        >>> outputs.embeddings[0].shape
        torch.Size([1, 256])
        ```
        """
        feature_maps = self.masa(pixel_values)
        embeddings = self.track_head(feature_maps, boxes)
        return MasaObjectTrackingOutput(embeddings=embeddings, feature_maps=feature_maps)


def _box_iou(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-6) -> Tensor:
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    top_left = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    overlap = wh[..., 0] * wh[..., 1]
    union = (area1[:, None] + area2[None, :] - overlap).clamp(min=eps)
    return overlap / union


class MasaTracker:
    """
    Online multi-object tracker associating the [`MasaForObjectTracking`] embeddings of the boxes of each frame with
    the ones of the tracklets seen in previous frames (bi-directional softmax and cosine similarity, plus an optional
    soft spatial gating). Follows the `MasaTaoTracker` of the official implementation.

    Args:
        init_score_thr (`float`, *optional*, defaults to 0.1):
            Minimum detection score to start a new tracklet.
        obj_score_thr (`float`, *optional*, defaults to 0.01):
            Minimum detection score to continue an existing tracklet.
        match_score_thr (`float`, *optional*, defaults to 0.5):
            Minimum matching score to associate a box with a tracklet.
        memo_tracklet_frames (`int`, *optional*, defaults to 10):
            Number of frames a tracklet is kept in memory without being matched.
        memo_momentum (`float`, *optional*, defaults to 0.8):
            Weight of the new embedding when updating the embedding of a tracklet.
        distractor_score_thr (`float`, *optional*, defaults to 0.5):
            Boxes with a lower score are discarded if they overlap with a higher scoring box.
        distractor_nms_thr (`float`, *optional*, defaults to 0.3):
            IoU above which a low scoring box is considered a duplicate of a higher scoring one.
        max_distance (`float`, *optional*, defaults to 100):
            Maximum distance (in pixels) between box centers for a full-weight match. `-1` disables the gating.
        fps (`int`, *optional*, defaults to 30):
            Frame rate of the video, used to scale the spatial gating over time.
    """

    def __init__(
        self,
        init_score_thr: float = 0.1,
        obj_score_thr: float = 0.01,
        match_score_thr: float = 0.5,
        memo_tracklet_frames: int = 10,
        memo_momentum: float = 0.8,
        distractor_score_thr: float = 0.5,
        distractor_nms_thr: float = 0.3,
        max_distance: float = 100,
        fps: int = 30,
    ):
        self.init_score_thr = init_score_thr
        self.obj_score_thr = obj_score_thr
        self.match_score_thr = match_score_thr
        self.memo_tracklet_frames = memo_tracklet_frames
        self.memo_momentum = memo_momentum
        self.distractor_score_thr = distractor_score_thr
        self.distractor_nms_thr = distractor_nms_thr
        self.max_distance = max_distance
        self.fps = fps
        self.growth_factor = fps / 6
        self.distance_smoothing_factor = 100 / fps
        self.reset()

    def reset(self):
        """Forget all tracklets."""
        self.num_tracks = 0
        self.tracks = {}
        self.frame_id = 0

    def _compute_distance_mask(self, boxes, memo_boxes, frame_id, memo_frame_ids):
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2.0
        memo_centers = (memo_boxes[:, :2] + memo_boxes[:, 2:]) / 2.0
        distances = torch.cdist(centers, memo_centers)
        frame_diff = (frame_id - memo_frame_ids)[None, :].abs().float()
        max_distance = self.max_distance * torch.exp(frame_diff / self.growth_factor)
        return torch.where(
            distances <= max_distance,
            torch.ones_like(distances),
            torch.exp(-(distances - max_distance) / self.distance_smoothing_factor),
        )

    def _distractor_mask(self, boxes, scores):
        valid = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
        low = torch.nonzero(scores < self.distractor_score_thr).squeeze(1)
        ious = _box_iou(boxes[low], boxes)
        for i, index in enumerate(low):
            if (ious[i, :index] > self.distractor_nms_thr).any():
                valid[index] = False
        return valid

    @torch.no_grad()
    def update(self, boxes: Tensor, scores: Tensor, embeddings: Tensor, frame_id: int | None = None) -> dict:
        """
        Associates the boxes of a new frame with the existing tracklets.

        Args:
            boxes (`torch.FloatTensor` of shape `(num_boxes, 4)`):
                Boxes in `(x0, y0, x1, y1)` format.
            scores (`torch.FloatTensor` of shape `(num_boxes,)`):
                Detection scores of the boxes.
            embeddings (`torch.FloatTensor` of shape `(num_boxes, embed_dim)`):
                Embeddings of the boxes, as returned by [`MasaForObjectTracking`].
            frame_id (`int`, *optional*):
                Index of the frame. Defaults to a counter incremented at every call.

        Returns:
            `dict` with the `track_ids`, `boxes`, `scores` and `indices` (positions in the input) of the boxes that
            belong to a tracklet in this frame.
        """
        if frame_id is None:
            frame_id = self.frame_id
        self.frame_id = frame_id + 1
        device = boxes.device

        if boxes.shape[0] == 0:
            return {
                "track_ids": torch.zeros(0, dtype=torch.long, device=device),
                "boxes": boxes,
                "scores": scores,
                "indices": torch.zeros(0, dtype=torch.long, device=device),
            }

        indices = scores.argsort(descending=True)
        boxes, scores, embeddings = boxes[indices], scores[indices], embeddings[indices]
        valid = self._distractor_mask(boxes, scores)
        boxes, scores, embeddings, indices = boxes[valid], scores[valid], embeddings[valid], indices[valid]

        track_ids = torch.full((len(boxes),), -1, dtype=torch.long, device=device)
        if len(boxes) > 0 and self.tracks:
            memo_boxes = torch.stack([t["box"] for t in self.tracks.values()])
            memo_embeds = torch.stack([t["embed"] for t in self.tracks.values()])
            memo_ids = torch.tensor(list(self.tracks.keys()), dtype=torch.long, device=device)
            memo_frames = torch.tensor([t["last_frame"] for t in self.tracks.values()], device=device)

            similarity = embeddings @ memo_embeds.t()
            bisoftmax = (similarity.softmax(dim=1) + similarity.softmax(dim=0)) / 2
            cosine = F.normalize(embeddings, dim=1) @ F.normalize(memo_embeds, dim=1).t()
            match_scores = (bisoftmax + cosine) / 2
            if self.max_distance != -1:
                match_scores = match_scores * self._compute_distance_mask(boxes, memo_boxes, frame_id, memo_frames)

            for i in range(len(boxes)):
                confidence, memo_index = torch.max(match_scores[i], dim=0)
                if confidence > self.match_score_thr and memo_ids[memo_index] > -1 and scores[i] > self.obj_score_thr:
                    track_ids[i] = memo_ids[memo_index]
                    match_scores[:i, memo_index] = 0
                    match_scores[i + 1 :, memo_index] = 0

        new = (track_ids == -1) & (scores > self.init_score_thr)
        num_new = int(new.sum())
        track_ids[new] = torch.arange(self.num_tracks, self.num_tracks + num_new, device=device)
        self.num_tracks += num_new

        self._update_memory(track_ids, boxes, embeddings, frame_id)
        keep = track_ids > -1
        return {
            "track_ids": track_ids[keep],
            "boxes": boxes[keep],
            "scores": scores[keep],
            "indices": indices[keep],
        }

    def _update_memory(self, track_ids, boxes, embeddings, frame_id):
        for track_id, box, embed in zip(track_ids, boxes, embeddings):
            track_id = int(track_id)
            if track_id < 0:
                continue
            if track_id in self.tracks:
                track = self.tracks[track_id]
                track["embed"] = (1 - self.memo_momentum) * track["embed"] + self.memo_momentum * embed
                track.update(box=box, last_frame=frame_id)
            else:
                self.tracks[track_id] = {"box": box, "embed": embed, "last_frame": frame_id}
        for track_id in [k for k, v in self.tracks.items() if frame_id - v["last_frame"] >= self.memo_tracklet_frames]:
            self.tracks.pop(track_id)


__all__ = ["MasaForObjectTracking", "MasaModel", "MasaPreTrainedModel", "MasaTracker"]
