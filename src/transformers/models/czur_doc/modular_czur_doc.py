# Copyright 2026 The CZUR contributors.
# Includes Apache-2.0 code and AGPL-3.0-only detector code.
# The YOLO detector sections retain their AGPL-3.0-only license.
# See LICENSE and LICENSES/README.md for provenance and terms.
# The following notice applies only to the Apache-licensed portions.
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

import ast
import copy
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from huggingface_hub.dataclasses import strict
from PIL import Image, ImageOps
from safetensors.torch import load_file
from timm.layers import DropPath
from timm.layers.grn import GlobalResponseNorm
from torchvision.ops import nms

from ... import initialization as init
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...feature_extraction_utils import BatchFeature
from ...image_processing_backends import PilBackend
from ...image_utils import ChannelDimension
from ...modeling_utils import PreTrainedModel
from ...processing_utils import ImagesKwargs
from ...utils import ModelOutput, auto_docstring, can_return_tuple
from ...utils.import_utils import requires


@auto_docstring(checkpoint="CZUR-Research/czur_doc_small_hf")
@strict
class CZURDocUVConfig(PreTrainedConfig):
    r"""
    input_size (`int`, *optional*, defaults to 512):
        Spatial size of the image passed to the UV network.
    uv_size (`int`, *optional*, defaults to 128):
        Spatial size of the predicted inverse UV grid.
    backbone_name (`str`, *optional*, defaults to `"convnextv2_tiny"`):
        Name of the timm backbone used by the UV encoder.
    unet_channels (`list[int]` or `tuple[int, ...]`, *optional*, defaults to `(96, 192, 384, 384)`):
        Channel dimensions of the UV U-Net stages.
    encoder_token_dim (`int`, *optional*, defaults to 768):
        Token dimension emitted by the encoder.
    decoder_embed_dim (`int`, *optional*, defaults to 512):
        Embedding dimension used by the UV decoder.
    decoder_depth (`int`, *optional*, defaults to 4):
        Number of decoder blocks.
    decoder_num_heads (`int`, *optional*, defaults to 16):
        Number of attention heads in each decoder block.
    patch_size (`int`, *optional*, defaults to 16):
        Patch size used by the decoder.
    normalize_input (`bool`, *optional*, defaults to `True`):
        Whether to normalize the UV network input.
    backbone_depths (`list[int]` or `tuple[int, ...]`, *optional*):
        Optional depths to use when constructing the backbone.
    backbone_dims (`list[int]` or `tuple[int, ...]`, *optional*):
        Optional channel dimensions to use when constructing the backbone.
    decoder_local_kernel (`int`, *optional*, defaults to 0):
        Kernel size for the decoder's local attention branch.
    decoder_document_token (`bool`, *optional*, defaults to `True`):
        Whether to add a document token to the decoder input.
    """

    model_type = "czur_doc_uv"

    input_size: int = 512
    uv_size: int = 128
    backbone_name: str = "convnextv2_tiny"
    unet_channels: list[int] | tuple[int, ...] = (96, 192, 384, 384)
    encoder_token_dim: int = 768
    decoder_embed_dim: int = 512
    decoder_depth: int = 4
    decoder_num_heads: int = 16
    patch_size: int = 16
    normalize_input: bool = True
    backbone_depths: list[int] | tuple[int, ...] | None = None
    backbone_dims: list[int] | tuple[int, ...] | None = None
    decoder_local_kernel: int = 0
    decoder_document_token: bool = True

    def __post_init__(self, **kwargs):
        self.unet_channels = tuple(self.unet_channels)
        if self.backbone_depths is not None:
            self.backbone_depths = tuple(self.backbone_depths)
        if self.backbone_dims is not None:
            self.backbone_dims = tuple(self.backbone_dims)
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="CZUR-Research/czur_doc_small_hf")
@strict
class CZURDocCropConfig(PreTrainedConfig):
    r"""
    graph (`dict`, *optional*):
        Serialized detector graph used to construct the corner detector.
    strides (`list[float]` or `tuple[float, ...]`, *optional*, defaults to `(8.0, 16.0, 32.0)`):
        Feature-map strides used by the detector heads.
    batch_norm_eps (`float`, *optional*, defaults to 0.001):
        Epsilon used by detector batch-normalization layers.
    inference_head (`str`, *optional*):
        Name of the detector head used during inference.
    fused (`bool`, *optional*, defaults to `False`):
        Whether the detector graph is already fused.
    input_size (`int`, *optional*):
        Input size expected by the corner detector.
    """

    model_type = "czur_doc_crop"

    graph: dict | None = None
    strides: list[float] | tuple[float, ...] = (8.0, 16.0, 32.0)
    batch_norm_eps: float = 0.001
    inference_head: str | None = None
    fused: bool = False
    input_size: int | None = None

    def __post_init__(self, **kwargs):
        # Schema-3 bundles and the original Hub config can include this
        # conversion hint, which is not a Transformers runtime setting.
        kwargs.pop("fuse_for_inference", None)
        self.strides = tuple(self.strides)
        super().__post_init__(**kwargs)


def _default_crop_config():
    # Architecture metadata from CZUR-Research/czur_doc_small_hf.
    return CZURDocCropConfig(
        inference_head="one2one_only",
        graph={
            "backbone": [
                [-1, 1, "Conv", [64, 3, 2]],
                [-1, 1, "Conv", [128, 3, 2]],
                [-1, 3, "C2f", [128, True]],
                [-1, 1, "Conv", [256, 3, 2]],
                [-1, 6, "C2f", [256, True]],
                [-1, 1, "SCDown", [512, 3, 2]],
                [-1, 6, "C2f", [512, True]],
                [-1, 1, "SCDown", [1024, 3, 2]],
                [-1, 3, "C2fCIB", [1024, True, True]],
                [-1, 1, "SPPF", [1024, 5]],
                [-1, 1, "PSA", [1024]],
            ],
            "head": [
                [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],
                [[-1, 6], 1, "Concat", [1]],
                [-1, 3, "C2f", [512]],
                [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],
                [[-1, 4], 1, "Concat", [1]],
                [-1, 3, "C2f", [256]],
                [-1, 1, "Conv", [256, 3, 2]],
                [[-1, 13], 1, "Concat", [1]],
                [-1, 3, "C2f", [512]],
                [-1, 1, "SCDown", [512, 3, 2]],
                [[-1, 10], 1, "Concat", [1]],
                [-1, 3, "C2fCIB", [1024, True, True]],
                [[16, 19, 22], 1, "v10Pose", ["nc", "kpt_shape"]],
            ],
            "kpt_shape": [4, 3],
            "nc": 1,
            "scale": "s",
            "scales": {"s": [0.33, 0.5, 1024]},
        },
    )


@auto_docstring(checkpoint="CZUR-Research/czur_doc_small_hf")
@strict
class CZURDocConfig(PreTrainedConfig):
    r"""
    crop_config (`CZURDocCropConfig` or `dict`, *optional*):
        Configuration for the document-corner detector. If omitted in the constructor, use the detector from the
        default checkpoint. Pass `None` for a geometry-only model.
    uv_config (`CZURDocUVConfig` or `dict`, *optional*):
        Configuration for the inverse-UV geometry network. If omitted, use the values from the default checkpoint.
    blur_uv (`bool`, *optional*, defaults to `True`):
        Whether to blur the predicted UV grid during rectification.
    """

    model_type = "czur_doc"
    sub_configs_defaults = {
        "crop_config": SubConfigSpec(CZURDocCropConfig, optional=True),
        "uv_config": SubConfigSpec(
            CZURDocUVConfig,
            init_kwargs={
                "backbone_depths": (3, 3, 9, 3),
                "backbone_dims": (68, 136, 272, 544),
                "decoder_depth": 2,
                "decoder_local_kernel": 3,
                "decoder_document_token": False,
            },
        ),
    }

    crop_config: CZURDocCropConfig | dict | None = field(default_factory=_default_crop_config)
    uv_config: CZURDocUVConfig | dict | None = None
    blur_uv: bool = True

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        """Load serialized settings without changing the defaults of existing checkpoints."""
        config_dict = dict(config_dict)
        if "crop_config" not in config_dict:
            config_dict["crop_config"] = kwargs.pop("crop_config", None)
        if config_dict.get("uv_config") is None:
            config_dict["uv_config"] = {}
        return super().from_dict(config_dict, **kwargs)

    @classmethod
    def from_json_file(cls, json_file):
        """Read a configuration JSON, including legacy files without detector settings."""
        return cls.from_dict(cls._dict_from_json_file(json_file))


# Processor provenance carried over from image_processing_czur_doc.py:
# Integrated from sampling.py and crop_geometry.py.
# Original processor also cites yolo_blocks.py (Ultralytics YOLO, AGPL-3.0).
# The attribution is retained pending a provenance audit.
def _read_rgb_image(processor, image):
    """Use the PIL backend's standard channel conversion, preserving Exif orientation."""
    if isinstance(image, Image.Image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        layout = ChannelDimension.LAST
    else:
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu()
        if getattr(image, "ndim", None) != 3:
            raise ValueError("Expected an RGB PIL image, HWC array or CHW tensor")
        # Preserve the legacy precedence for arrays with ambiguous 3-pixel dimensions.
        layout = ChannelDimension.FIRST if image.shape[0] == 3 else ChannelDimension.LAST
    channels_first = processor.process_image(image, input_data_format=layout)
    if channels_first.shape[0] != 3 or channels_first.dtype != np.uint8:
        raise ValueError("Array/tensor inputs must be uint8 RGB in [0,255]")
    image = np.ascontiguousarray(channels_first.transpose(1, 2, 0))
    return image if image.flags.writeable else image.copy()


def _order_corners(corners):
    center = (corners.amin(dim=0) + corners.amax(dim=0)) * 0.5
    offsets = corners - center
    angles = torch.atan2(offsets[:, 1].double(), offsets[:, 0].double()).float()
    return corners[torch.argsort(angles, stable=True)]


def _crop_size(corners):
    top, right, bottom, left = ((corners - corners.roll(-1, 0)).square().sum(-1).sqrt()).unbind()
    row_ratio = min(top, bottom) / min(left, right)
    if not torch.isfinite(row_ratio) or row_ratio <= 0:
        raise ValueError("Degenerate page corners")
    if abs(top - bottom) > abs(left - right):
        width = int(max(top, bottom))
        height = int(float(width / row_ratio) + 0.5)
    else:
        height = int(max(left, right))
        width = int(float(height * row_ratio) + 0.5)
    width = (width + 3) // 4 * 4
    height = (height + 3) // 4 * 4
    if width / max(top, bottom) > 2.5 or height / max(left, right) > 2.5:
        width, height = int((top + bottom) * 0.5), int((left + right) * 0.5)
    if min(width, height) < 2:
        raise ValueError(f"Degenerate output dimensions {(height, width)}")
    return height, width


def _crop_inverse_homographies(corners, sizes):
    """Solve all four-point correspondences together in float64."""
    source = torch.stack(corners).double()
    height_width = torch.tensor(sizes, dtype=torch.float64)
    height, width = height_width.unbind(dim=1)
    zero = torch.zeros_like(width)
    x = torch.stack((zero, width, width, zero), -1)
    y = torch.stack((zero, zero, height, height), -1)
    target = torch.stack((x, y, torch.ones_like(x)), -1)
    target_x, target_y = source.unbind(dim=-1)
    zeros = torch.zeros_like(target)
    coordinates_x = torch.cat((target, zeros, -target_x[..., None] * target[..., :2]), -1)
    coordinates_y = torch.cat((zeros, target, -target_y[..., None] * target[..., :2]), -1)
    matrix = torch.stack((coordinates_x, coordinates_y), dim=2).flatten(1, 2)
    rhs = source.flatten(1)
    solution, info = torch.linalg.solve_ex(matrix, rhs)
    if (info != 0).any() or not torch.isfinite(solution).all():
        raise ValueError("Cannot solve crop homography")
    return torch.cat((solution, torch.ones_like(solution[:, :1])), dim=-1).reshape(-1, 3, 3)


def _area_axis_weights(source_size, target_size):
    """Sparse per-pixel area overlaps in source order."""
    scale = 1 / (target_size / source_size)
    source_indices, target_indices, weights = [], [], []
    for target in range(target_size):
        left = target * scale
        right = left + scale
        length = min(scale, source_size - left)
        last = min(math.floor(right), source_size - 1)
        first = min(math.ceil(left), last)
        if first - left > 1e-3:
            source_indices.append(first - 1)
            target_indices.append(target)
            weights.append((first - left) / length)
        for source in range(first, last):
            source_indices.append(source)
            target_indices.append(target)
            weights.append(1 / length)
        if right - last > 1e-3:
            source_indices.append(last)
            target_indices.append(target)
            weights.append(min(right - last, 1, length) / length)
    return torch.tensor(source_indices), torch.tensor(target_indices), torch.tensor(weights, dtype=torch.float32)


def _resize_area_axis(image, size, axis):
    image = image.movedim(axis, 0)
    source, target, weights = _area_axis_weights(image.shape[0], size)
    result = torch.zeros((size, *image.shape[1:]), dtype=torch.float32)
    # Avoid both a dense source-by-target weight matrix and a full float32 copy
    # of the input. Accumulate overlap contributions in source order.
    chunk_size = max(1, 1_000_000 // (image.shape[1] * image.shape[2]))
    for start in range(0, len(source), chunk_size):
        stop = start + chunk_size
        samples = image.index_select(0, source[start:stop]).float()
        result.index_add_(0, target[start:stop], samples.mul_(weights[start:stop, None, None]))
    return result.movedim(0, axis)


def _area_enlargement_taps(source_size, target_size):
    scale = target_size / source_size
    destination = torch.arange(target_size, dtype=torch.float64)
    first = (destination * (1 / scale)).floor().long()
    fraction = ((destination + 1) - (first + 1).double() * scale).float()
    fraction = fraction.clamp_min(0).frac()
    second = (first + 1).clamp_max(source_size - 1)
    # Fixed-point two-tap weights used by the RGB uint8 reference.
    return first, second, ((1 - fraction) * 2048).round().int(), (fraction * 2048).round().int()


def _resize_area_with_enlargement(image, height, width):
    # If either axis grows, the reference uses two taps on BOTH axes, even
    # on the shrinking axis of a mixed resize. These are not half-pixel taps.
    left, right, left_weight, right_weight = _area_enlargement_taps(image.shape[1], width)
    top, bottom, top_weight, bottom_weight = _area_enlargement_taps(image.shape[0], height)

    def horizontal(rows):
        return (
            image[rows[:, None], left[None, :]].int() * left_weight[None, :, None]
            + image[rows[:, None], right[None, :]].int() * right_weight[None, :, None]
        )

    top_value = (top_weight[:, None, None] * (horizontal(top) >> 4)) >> 16
    bottom_value = (bottom_weight[:, None, None] * (horizontal(bottom) >> 4)) >> 16
    return ((top_value + bottom_value + 2) >> 2).to(torch.uint8)


def _area_resize(image, size):
    """Resize an RGB uint8 tensor with the legacy area sampling geometry."""
    height, width = size.height, size.width
    source_height, source_width = image.shape[:2]
    if (source_height, source_width) == (height, width):
        return image
    if height > source_height or width > source_width:
        return _resize_area_with_enlargement(image, height, width)
    if source_height % height == 0 and source_width % width == 0:
        block = (source_height // height, source_width // width)
        pixels = image.permute(2, 0, 1).float().unsqueeze(0)
        sums = F.avg_pool2d(pixels, block, stride=block, divisor_override=1)[0].permute(1, 2, 0)
        if block == (2, 2):
            return ((sums + 2) * 0.25).floor().to(torch.uint8)
        values = sums * (1 / (block[0] * block[1]))
    else:
        values = _resize_area_axis(_resize_area_axis(image, width, 1), height, 0)
    return values.round().clamp_(0, 255).to(torch.uint8)


def _reflect_pixel_indices(indices, size):
    if size == 1:
        return torch.zeros_like(indices)
    period = 2 * (size - 1)
    indices = indices.remainder(period)
    return torch.minimum(indices, period - indices)


def _sample_quantized_bilinear(image, source_x, source_y, border):
    """1/32-pixel remap in pixel space, including OpenCV REFLECT_101."""
    height, width = image.shape[:2]
    quantized_x = (source_x.double() * 32).round().to(torch.int64)
    quantized_y = (source_y.double() * 32).round().to(torch.int64)
    left, top = quantized_x >> 5, quantized_y >> 5
    fraction_x = ((quantized_x & 31).float() / 32)[..., None]
    fraction_y = ((quantized_y & 31).float() / 32)[..., None]

    def get_pixel(x, y):
        if border == "reflect101":
            return image[_reflect_pixel_indices(y, height), _reflect_pixel_indices(x, width)].float()
        value = image[y.clamp(0, height - 1), x.clamp(0, width - 1)].float()
        if border == "constant":
            valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            value = value * valid[..., None]
        return value

    return (
        get_pixel(left, top) * ((1 - fraction_x) * (1 - fraction_y))
        + get_pixel(left + 1, top) * (fraction_x * (1 - fraction_y))
        + get_pixel(left, top + 1) * ((1 - fraction_x) * fraction_y)
        + get_pixel(left + 1, top + 1) * (fraction_x * fraction_y)
    )


def _project_pixels(x, y, inverse):
    denominator = inverse[2, 0] * x + inverse[2, 1] * y + inverse[2, 2]
    if not torch.isfinite(denominator).all() or (denominator.abs() < 1e-8).any():
        raise ValueError("Degenerate projective UV sampling coordinates")
    source_x = (inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]) / denominator
    source_y = (inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]) / denominator
    if not (torch.isfinite(source_x).all() and torch.isfinite(source_y).all()):
        raise ValueError("Invalid source sampling coordinates")
    if (source_x.abs() > 1e7).any() or (source_y.abs() > 1e7).any():
        raise ValueError("Extreme source sampling coordinates")
    return source_x, source_y


def _crop_page(image, inverse, size):
    height, width = size
    source_height, source_width = image.shape[:2]
    # Cap the full-image float64 copy. The tiled integer gather also supports
    # extremely long images without allocating a dense coordinate grid.
    source = None
    if source_height * source_width <= 8_000_000 and max(source_height, source_width) < 32767:
        source = image.permute(2, 0, 1).unsqueeze(0).to(torch.float64)
    output = torch.empty((height, width, 3), dtype=torch.uint8)

    def normalized_reflection(coordinates, source_size):
        # Quantize before reflecting about the edge pixel centers; Torch's
        # built-in reflection with align_corners=False reflects about the edges.
        coordinates = (coordinates * 32).round() / 32
        if source_size == 1:
            return torch.zeros_like(coordinates)
        period = 2 * (source_size - 1)
        coordinates = coordinates.remainder(period)
        reflected = torch.minimum(coordinates, period - coordinates)
        return (reflected + 0.5) * 2 / source_size - 1

    for row in range(0, height, 128):
        bottom = min(row + 128, height)
        sample_y = torch.arange(row, bottom, dtype=torch.float64)[:, None]
        for column in range(0, width, 2048):
            right = min(column + 2048, width)
            sample_x = torch.arange(column, right, dtype=torch.float64)[None, :]
            source_x, source_y = _project_pixels(sample_x, sample_y, inverse)
            if source is None:
                samples = _sample_quantized_bilinear(image, source_x, source_y, "reflect101")
            else:
                grid = torch.stack(
                    (normalized_reflection(source_x, source_width), normalized_reflection(source_y, source_height)),
                    dim=-1,
                ).unsqueeze(0)
                samples = F.grid_sample(source, grid, padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
            # Remove normalization roundoff at exact .5 ties. The underlying
            # quantized bilinear interpolation has a step of at least 1/1024.
            output[row:bottom, column:right] = (samples + 0.5000001).floor().clamp(0, 255).to(torch.uint8)
    return output


def _identity_uv(size, dtype=torch.float32):
    height, width = size
    y, x = torch.meshgrid(
        (torch.arange(height, dtype=dtype) + 0.5) * 2 / height - 1,
        (torch.arange(width, dtype=dtype) + 0.5) * 2 / width - 1,
        indexing="ij",
    )
    return torch.stack((x, y), -1)


def _expand_uv(prediction, size, blur):
    """Upsample displacement with the existing half-pixel identity convention."""
    if prediction.ndim != 4 or prediction.shape[-1] != 2 or not torch.isfinite(prediction).all():
        raise ValueError("Expected finite BxHxWx2 UV")
    displacement = (prediction - _identity_uv(prediction.shape[1:3])).permute(0, 3, 1, 2)
    if blur:
        taps = torch.tensor([1.0, 2.0, 1.0], dtype=displacement.dtype)
        kernel = (taps[:, None] * taps[None, :]) / 16
        displacement = F.conv2d(
            F.pad(displacement, (1, 1, 1, 1), mode="replicate"), kernel[None, None].expand(2, 1, 3, 3), groups=2
        )
    expanded = F.interpolate(displacement, size, mode="bilinear", align_corners=False)
    return _identity_uv(size) + expanded.permute(0, 2, 3, 1)


def _limited_size(size, max_side):
    if max_side is None or max_side == 0:
        return tuple(size)
    scale = min(1.0, max_side / max(size))
    return tuple(max(1, round(value * scale)) for value in size)


def _sample_rectified_page(image, grid, crop_size, inverse, fill):
    source = torch.from_numpy(image).float() / 255
    inverse = torch.as_tensor(inverse, dtype=torch.float64)
    source_height, source_width = source.shape[:2]
    crop_height, crop_width = crop_size
    height, width = grid.shape[:2]
    output = torch.empty((height, width, 3), dtype=torch.uint8)
    tolerance = max(source_height, source_width) * 2e-7
    border = "replicate" if fill == "replicate" else "constant"
    for row in range(0, height, 128):
        bottom = min(row + 128, height)
        for column in range(0, width, 2048):
            right = min(column + 2048, width)
            tile = grid[row:bottom, column:right].double()
            x = (tile[..., 0] + 1) * crop_width / 2 - 0.5
            y = (tile[..., 1] + 1) * crop_height / 2 - 0.5
            source_x, source_y = _project_pixels(x, y, inverse)
            source_x, source_y = source_x.float(), source_y.float()
            samples = _sample_quantized_bilinear(source, source_x, source_y, border)
            if fill != "replicate":
                outside = (
                    (source_x < -tolerance)
                    | (source_x > source_width - 1 + tolerance)
                    | (source_y < -tolerance)
                    | (source_y > source_height - 1 + tolerance)
                )
                samples = torch.where(outside[..., None], float(fill == "white"), samples)
            output[row:bottom, column:right] = (samples.clamp(0, 1) * 255).round().to(torch.uint8)
    return output.numpy()


class CZURDocImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    blur_uv (`bool`, *optional*, defaults to `True`):
        Whether to smooth the UV displacement before rectification.
    """

    blur_uv: bool


@requires(backends=("torch",))
@auto_docstring
class CZURDocImageProcessor(PilBackend):
    """Crop images using caller-supplied corner coordinates and rectify their original pixels."""

    valid_kwargs = CZURDocImageProcessorKwargs
    size = {"height": 512, "width": 512}
    blur_uv = True
    model_input_names = ["pixel_values"]

    def prepare_rgb_image(self, image):
        return _read_rgb_image(self, image)

    @torch.inference_mode()
    @auto_docstring
    def preprocess(
        self,
        images,
        document_corners=None,
        crop=True,
        on_no_document="keep",
        return_tensors="pt",
        **kwargs,
    ):
        r"""
        document_corners (`list`, *optional*):
            Source-space coordinates of the four corners for each image. A `None` item marks a missing detection.
        crop (`bool`, *optional*, defaults to `True`):
            Apply perspective cropping using the supplied corners. Disable this for already cropped inputs.
        on_no_document (`str`, *optional*, defaults to `"keep"`):
            Keep the full image or raise an exception when corners are missing for an image.
        """
        if on_no_document not in ("keep", "error"):
            raise ValueError("on_no_document must be keep or error")
        if crop and document_corners is None:
            raise ValueError("Cropping requires document_corners; use crop=False to skip")
        images = self._prepare_images_structure(images)
        if not images:
            raise ValueError("Expected at least one image")
        if document_corners is not None and len(document_corners) != len(images):
            raise ValueError("Expected one corner array per image")

        originals = [self.prepare_rgb_image(image) for image in images]
        inverses = list(torch.eye(3, dtype=torch.float64).repeat(len(images), 1, 1).unbind())
        crop_sizes = [image.shape[:2] for image in originals]
        ordered_corners = [None] * len(images)
        statuses = ["skipped"] * len(images)
        crop_indices = []
        if crop:
            for index, corners in enumerate(document_corners):
                if corners is None:
                    if on_no_document == "error":
                        raise ValueError("No reliable document corners")
                    statuses[index] = "no_detection_full_image"
                    continue
                corners = torch.as_tensor(corners, dtype=torch.float32, device="cpu")
                if corners.shape != (4, 2) or not torch.isfinite(corners).all():
                    raise ValueError("Expected finite (4,2) document corners")
                ordered_corners[index] = _order_corners(corners)
                crop_sizes[index] = _crop_size(ordered_corners[index])
                statuses[index] = "detected"
                crop_indices.append(index)
        if crop_indices:
            transforms = _crop_inverse_homographies(
                [ordered_corners[index] for index in crop_indices], [crop_sizes[index] for index in crop_indices]
            )
            for index, inverse in zip(crop_indices, transforms):
                inverses[index] = inverse

        metadata, resized_images = [], []
        for source, corners, inverse, crop_size, status in zip(
            originals, ordered_corners, inverses, crop_sizes, statuses
        ):
            source = torch.from_numpy(source)
            cropped = _crop_page(source, inverse, crop_size) if corners is not None else source
            resized_images.append(_area_resize(cropped, self.size))
            metadata.append(
                {
                    "crop_hw": crop_size,
                    "inverse": inverse.numpy(),
                    "corners": None if corners is None else corners.numpy(),
                    "confidence": None,
                    "crop_status": status,
                }
            )
        pixel_values = torch.stack(resized_images).permute(0, 3, 1, 2).contiguous().float().div_(255)
        return BatchFeature(
            {"pixel_values": pixel_values, "original_images": originals, "crop_metadata": metadata},
            tensor_type=return_tensors,
            skip_tensor_conversion=["original_images", "crop_metadata"],
        )

    @torch.inference_mode()
    def post_process_document_rectification(
        self, prediction, original_images, crop_metadata, max_side=None, fill="white", dewarp=True
    ):
        """Return RGB uint8 HWC images; no deshadowing or enhancement is applied."""
        if fill not in ("white", "black", "replicate"):
            raise ValueError("fill must be white, black or replicate")
        if len(prediction) != len(original_images) or len(prediction) != len(crop_metadata):
            raise ValueError("Predictions, originals and crop metadata must have equal lengths")
        grouped_indices = defaultdict(list)
        for index, metadata in enumerate(crop_metadata):
            grouped_indices[_limited_size(metadata["crop_hw"], max_side)].append(index)
        results = [None] * len(crop_metadata)
        for size, indices in grouped_indices.items():
            # UV expansion can batch on equal outputs, but full-resolution grids
            # would otherwise grow linearly in the number of high-resolution pages.
            batch_size = max(1, 1_000_000 // (size[0] * size[1]))
            identity_grid = None if dewarp else _identity_uv(size, dtype=torch.float64)
            for offset in range(0, len(indices), batch_size):
                chunk_indices = indices[offset : offset + batch_size]
                grids = (
                    _expand_uv(
                        torch.stack([prediction[index].detach().float().cpu() for index in chunk_indices]),
                        size,
                        self.blur_uv,
                    )
                    if dewarp
                    else [identity_grid] * len(chunk_indices)
                )
                for index, grid in zip(chunk_indices, grids):
                    metadata = crop_metadata[index]
                    image = _sample_rectified_page(
                        original_images[index], grid, metadata["crop_hw"], metadata["inverse"], fill
                    )
                    results[index] = {"images": image, "crop_metadata": metadata}
        return results


TORCH_1_10 = True


def fuse_conv_and_bn(conv, bn):
    """Fuse Conv2d() and BatchNorm2d() layers https://tehnokv.com/posts/fusing-batchnorm-and-conv/."""
    fusedconv = (
        nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        )
        .requires_grad_(False)
        .to(conv.weight.device)
    )

    # Prepare filters
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fusedconv.weight.copy_(torch.mm(w_bn, w_conv).view(fusedconv.weight.shape))

    # Prepare spatial bias
    b_conv = torch.zeros(conv.weight.shape[0], device=conv.weight.device) if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fusedconv.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)

    return fusedconv


def make_anchors(feats, strides, grid_cell_offset=0.5):
    """Generate anchors from features."""
    anchor_points, stride_tensor = [], []
    assert feats is not None
    dtype, device = feats[0].dtype, feats[0].device
    for i, stride in enumerate(strides):
        _, _, h, w = feats[i].shape
        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset  # shift x
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset  # shift y
        sy, sx = torch.meshgrid(sy, sx, indexing="ij") if TORCH_1_10 else torch.meshgrid(sy, sx)
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
    """Transform distance(ltrb) to box(xywh or xyxy)."""
    assert distance.shape[dim] == 4
    lt, rb = distance.split([2, 2], dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim)  # xywh bbox
    return torch.cat((x1y1, x2y2), dim)  # xyxy bbox


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class Concat(nn.Module):
    """Concatenate a list of tensors along dimension."""

    def __init__(self, dimension=1):
        """Concatenates a list of tensors along a specified dimension."""
        super().__init__()
        self.d = dimension

    def forward(self, x):
        """Forward pass for the YOLOv8 mask Proto module."""
        return torch.cat(x, self.d)


class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class RepVGGDW(torch.nn.Module):
    def __init__(self, ed) -> None:
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1


class CIB(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, e=0.5, lk=False):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            Conv(2 * c_, 2 * c_, 3, g=2 * c_) if not lk else RepVGGDW(2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, lk=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSA(nn.Module):
    def __init__(self, c1, c2, e=0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=self.c // 64)
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class SCDown(nn.Module):
    def __init__(self, c1, c2, k, s):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class Detect(nn.Module):
    """YOLOv8 Detect head for detection models."""

    dynamic = False  # force grid reconstruction
    export = False  # export mode
    shape = None
    anchors = torch.empty(0)  # init
    strides = torch.empty(0)  # init

    def __init__(self, nc=80, ch=()):
        """Initializes the YOLOv8 detection layer with specified number of classes and channels."""
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels (ch[0] // 16 to scale 4/8/12/16/20 for n/s/m/l/x)
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        self.stride = torch.zeros(self.nl)  # strides computed during build
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))  # channels
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        self.cv3 = nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch)
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def inference(self, x):
        # Inference path
        shape = x[0].shape  # BCHW
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        if self.export and self.format in (
            "saved_model",
            "pb",
            "tflite",
            "edgetpu",
            "tfjs",
        ):  # avoid TF FlexSplitV ops
            box = x_cat[:, : self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4 :]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)

        if self.export and self.format in ("tflite", "edgetpu"):
            # Precompute normalization factor to increase numerical stability
            # See https://github.com/ultralytics/ultralytics/issues/7371
            grid_h = shape[2]
            grid_w = shape[3]
            grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            dbox = self.decode_bboxes(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2])
        else:
            dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides

        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def forward_feat(self, x, cv2, cv3):
        y = []
        for i in range(self.nl):
            y.append(torch.cat((cv2[i](x[i]), cv3[i](x[i])), 1))
        return y

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        y = self.forward_feat(x, self.cv2, self.cv3)

        if self.training:
            return y

        return self.inference(y)

    def bias_init(self, imgsz=640):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.cv2, m.cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (imgsz / s) ** 2)  # cls prior scales with train imgsz

    def decode_bboxes(self, bboxes, anchors):
        """Decode bounding boxes."""
        if self.export:
            return dist2bbox(bboxes, anchors, xywh=False, dim=1)
        return dist2bbox(bboxes, anchors, xywh=True, dim=1)


class v10Detect(Detect):
    max_det = 300

    def __init__(self, nc=80, ch=()):
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))  # channels
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(Conv(x, x, 3, g=x), Conv(x, c3, 1)),
                nn.Sequential(Conv(c3, c3, 3, g=c3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for i, x in enumerate(ch)
        )

        self.one2one_cv2 = copy.deepcopy(self.cv2)
        self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward(self, x):
        one2one = self.forward_feat([xi.detach() for xi in x], self.one2one_cv2, self.one2one_cv3)
        if not self.export:
            one2many = super().forward(x)

        if not self.training:
            one2one = self.inference(one2one)
            if not self.export:
                return {"one2many": one2many, "one2one": one2one}
            else:
                assert self.max_det != -1
                boxes, scores, labels = ops.v10postprocess(one2one.permute(0, 2, 1), self.max_det, self.nc)
                return torch.cat([boxes, scores.unsqueeze(-1), labels.unsqueeze(-1).to(boxes.dtype)], dim=-1)
        else:
            return {"one2many": one2many, "one2one": one2one}

    def bias_init(self, imgsz=640):
        super().bias_init(imgsz=imgsz)
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.one2one_cv2, m.one2one_cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (imgsz / s) ** 2)  # cls prior scales with train imgsz


class v10Pose(v10Detect):
    """YOLOv10 head with dual branches (one2many / one2one) and keypoint outputs."""

    def __init__(self, nc=80, kpt_shape=(17, 3), ch=()):
        super().__init__(nc, ch)
        self.kpt_shape = kpt_shape
        self.nk = kpt_shape[0] * kpt_shape[1]
        c4 = max(ch[0] // 4, self.nk)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1)) for x in ch)
        self.one2one_cv4 = copy.deepcopy(self.cv4)

    def _forward_kpts(self, x, cv4, detach_inputs=False):
        """Run keypoint branch; return (B, nk, sum(H*W))."""
        bs = x[0].shape[0]
        feats = [xi.detach() for xi in x] if detach_inputs else x
        return torch.cat([cv4[i](feats[i]).view(bs, self.nk, -1) for i in range(self.nl)], -1)

    def kpts_decode(self, bs, kpts):
        """Decode keypoints (same as Pose)."""
        ndim = self.kpt_shape[1]
        if self.export:
            y = kpts.view(bs, *self.kpt_shape, -1)
            a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        y = kpts.clone()
        if ndim == 3:
            y[:, 2::3] = y[:, 2::3].sigmoid()
        y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
        y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
        return y

    def forward(self, x):
        bs = x[0].shape[0]
        kpt_many = self._forward_kpts(x, self.cv4)
        kpt_one = self._forward_kpts(x, self.one2one_cv4, detach_inputs=True)
        one2one = self.forward_feat([xi.detach() for xi in x], self.one2one_cv2, self.one2one_cv3)

        if not self.export:
            one2many = Detect.forward(self, x)

        if self.training:
            return {"one2many": (one2many, kpt_many), "one2one": (one2one, kpt_one)}

        one2one_inf = self.inference(one2one)
        pred_kpt_one = self.kpts_decode(bs, kpt_one)
        pred_kpt_many = self.kpts_decode(bs, kpt_many)

        if self.export:
            assert self.max_det != -1
            one2one_det = one2one_inf[0] if isinstance(one2one_inf, tuple) else one2one_inf
            one2one_out = torch.cat([one2one_det, pred_kpt_one], dim=1)
            boxes, scores, labels, kpts = ops.v10postprocess(
                one2one_out.permute(0, 2, 1), self.max_det, self.nc, nk=self.nk
            )
            return torch.cat([boxes, scores.unsqueeze(-1), labels.unsqueeze(-1).to(boxes.dtype), kpts], dim=-1)

        return {
            "one2many": self._pack_pose_eval(one2many, kpt_many, pred_kpt_many),
            "one2one": self._pack_pose_eval(one2one_inf, kpt_one, pred_kpt_one),
        }

    @staticmethod
    def _pack_pose_eval(det_out, kpt_raw, kpt_dec):
        """
        Align with v10Detect eval layout: (decoded, raw).
        decoded: (B, 4+nc+nk, A) — box + cls + keypoints after decode.
        raw: (det_feat_list, kpt_raw) — det (B,144,H,W)*3 + kpt (B,nk,A) before decode.
        """
        if isinstance(det_out, tuple):
            det_dec, det_raw = det_out
        else:
            det_dec, det_raw = det_out, None
        decoded = torch.cat([det_dec, kpt_dec], dim=1)
        return decoded, (det_raw, kpt_raw)


def v10postprocess(preds, max_det, nc=80, nk=0):
    """YOLOv10 end-to-end postprocess. Optional nk appends keypoint channels after class scores."""
    assert 4 + nc + nk == preds.shape[-1], f"expected {4 + nc + nk} channels, got {preds.shape[-1]}"
    if nk:
        boxes, scores, kpts = preds.split([4, nc, nk], dim=-1)
    else:
        boxes, scores = preds.split([4, nc], dim=-1)
        kpts = None
    max_scores = scores.amax(dim=-1)
    max_scores, index = torch.topk(max_scores, max_det, dim=-1)
    index = index.unsqueeze(-1)
    boxes = torch.gather(boxes, dim=1, index=index.repeat(1, 1, boxes.shape[-1]))
    scores = torch.gather(scores, dim=1, index=index.repeat(1, 1, scores.shape[-1]))
    if kpts is not None:
        kpts = torch.gather(kpts, dim=1, index=index.repeat(1, 1, nk))

    scores, index = torch.topk(scores.flatten(1), max_det, dim=-1)
    labels = index % nc
    index = index // nc
    boxes = boxes.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, boxes.shape[-1]))
    if kpts is not None:
        kpts = kpts.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, nk))
        return boxes, scores, labels, kpts
    return boxes, scores, labels


# Export-only head paths reuse the same postprocessor without importing Ultralytics.


ops = SimpleNamespace(v10postprocess=v10postprocess)


# Integrated from crop.py.
# SPDX-License-Identifier: AGPL-3.0-only
"""Four-corner detection from a JSON graph and Safetensors."""


class InferencePose(v10Pose):
    """One-to-one detection and keypoint inference."""

    def __init__(self, nc=1, kpt_shape=(4, 3), ch=()):
        super().__init__(nc, kpt_shape, ch)
        del self.cv2, self.cv3, self.cv4

    def forward(self, x):
        if self.training or self.export:
            raise RuntimeError("This head supports inference only")
        bs = x[0].shape[0]
        kpt = self._forward_kpts(x, self.one2one_cv4, detach_inputs=True)
        detection = self.forward_feat([xi.detach() for xi in x], self.one2one_cv2, self.one2one_cv3)
        decoded = self.inference(detection)
        return {"one2one": self._pack_pose_eval(decoded, kpt, self.kpts_decode(bs, kpt))}


class CropModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.graph
        if d is None:
            raise ValueError("The detector crop config must define its graph")
        depth, width, max_channels = d["scales"][d["scale"]]
        allowed = {
            "Conv": Conv,
            "C2f": C2f,
            "SCDown": SCDown,
            "C2fCIB": C2fCIB,
            "SPPF": SPPF,
            "PSA": PSA,
            "Concat": Concat,
            "v10Pose": v10Pose,
            "nn.Upsample": nn.Upsample,
        }
        if config.inference_head == "one2one_only":
            allowed["v10Pose"] = InferencePose
        channels = [3]
        layers = []
        for i, (source, repeat, name, raw_args) in enumerate(d["backbone"] + d["head"]):
            if name not in allowed:
                raise ValueError(f"Unsupported crop graph block: {name}")
            cls = allowed[name]
            args = []
            for arg in raw_args:
                if isinstance(arg, str):
                    if arg in ("nc", "kpt_shape"):
                        arg = d[arg]
                    else:
                        try:
                            arg = ast.literal_eval(arg)
                        except (ValueError, SyntaxError):
                            pass
                args.append(arg)
            repeats = max(round(repeat * depth), 1) if repeat > 1 else repeat
            if name in ("Conv", "C2f", "SCDown", "C2fCIB", "SPPF", "PSA"):
                c2 = math.ceil(min(args[0], max_channels) * width / 8) * 8
                args = [channels[source], c2, *args[1:]]
                if name in ("C2f", "C2fCIB"):
                    args.insert(2, repeats)
                    repeats = 1
            elif name == "Concat":
                c2 = sum(channels[j] for j in source)
            elif name == "v10Pose":
                args.append([channels[j] for j in source])
            else:
                c2 = channels[source]
            layer = nn.Sequential(*(cls(*args) for _ in range(repeats))) if repeats > 1 else cls(*args)
            layer.i, layer.f = i, source
            layers.append(layer)
            if i == 0:
                channels = []
            channels.append(c2)
        self.model = nn.Sequential(*layers)
        head = self.model[-1]
        head.stride = torch.tensor(config.strides, dtype=torch.float32)
        head.inplace = True
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps = config.batch_norm_eps
            if isinstance(module, (nn.SiLU, nn.ReLU, nn.ReLU6, nn.Hardswish, nn.LeakyReLU)):
                module.inplace = True
        self.eval()
        if config.fused:
            self.fuse()

    def fuse(self):
        for module in self.model.modules():
            if isinstance(module, Conv) and hasattr(module, "bn"):
                module.conv = fuse_conv_and_bn(module.conv, module.bn)
                delattr(module, "bn")
                module.forward = module.forward_fuse
            if isinstance(module, RepVGGDW):
                module.fuse()
                module.forward = module.forward_fuse
        return self

    def _apply(self, fn):
        super()._apply(fn)
        head = self.model[-1]
        head.stride = fn(head.stride)
        head.anchors = fn(head.anchors)
        head.strides = fn(head.strides)
        return self

    def forward(self, x):
        saved = []
        for layer in self.model:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if i == -1 else saved[i] for i in layer.f]
            x = layer(x)
            saved.append(x)
        return x["one2one"][0]

    @torch.inference_mode()
    def predict(self, source, imgsz=960, rect=True, conf=0.25, iou=0.7, max_det=300, device="cpu", verbose=False):
        import cv2

        # Single-image rectangular letterbox.
        h, w = source.shape[:2]
        gain = min(imgsz / h, imgsz / w)
        nw, nh = round(w * gain), round(h * gain)
        dw, dh = (imgsz - nw) % 32 / 2, (imgsz - nh) % 32 / 2
        resized = cv2.resize(source, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else source
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        image = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = torch.from_numpy(np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)))[None]
        x = x.to(next(self.parameters()).device).float() / 255
        pred = self(x).transpose(-1, -2)
        boxes, scores, labels, kpts = v10postprocess(pred, max_det, 1, nk=12)
        boxes, scores, kpts = boxes[0], scores[0], kpts[0]
        # xywh -> xyxy for IoU-NMS; keypoints deliberately remain unclipped.
        half = boxes[:, 2:] / 2
        boxes = torch.cat((boxes[:, :2] - half, boxes[:, :2] + half), -1)
        valid = scores > conf
        boxes, scores, kpts = boxes[valid], scores[valid], kpts[valid]
        keep = nms(boxes, scores, iou)[:max_det]
        scores, kpts = scores[keep], kpts[keep].reshape(-1, 4, 3)
        # scale_coords derives the ratio from final padded shape.
        ih, iw = image.shape[:2]
        gain = min(ih / h, iw / w)
        pad_x, pad_y = (iw - w * gain) / 2, (ih - h * gain) / 2
        kpts[..., 0] = (kpts[..., 0] - pad_x) / gain
        kpts[..., 1] = (kpts[..., 1] - pad_y) / gain
        kpts[..., 2] = 1  # preserve out-of-image corner coordinates
        result = SimpleNamespace(boxes=Boxes(scores), keypoints=SimpleNamespace(data=kpts))
        return [result]


class Boxes:
    def __init__(self, scores):
        self.conf = scores

    def __len__(self):
        return len(self.conf)


# Integrated from attention.py.


def _get_1d_sincos_pos_embed(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim must be even, got {embed_dim}")
    omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device)
    omega = 1.0 / (10000 ** (omega / (embed_dim / 2.0)))
    out = torch.einsum("m,d->md", pos.reshape(-1), omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def build_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int, device=None) -> torch.Tensor:
    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_h, dtype=torch.float32, device=device),
        torch.arange(grid_w, dtype=torch.float32, device=device),
        indexing="ij",
    )
    emb_h = _get_1d_sincos_pos_embed(embed_dim // 2, grid_y.reshape(-1))
    emb_w = _get_1d_sincos_pos_embed(embed_dim // 2, grid_x.reshape(-1))
    return torch.cat([emb_h, emb_w], dim=1).unsqueeze(0)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int | None = None, out_features: int | None = None):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CZURDocUVAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, num_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(bsz, num_tokens, 3, self.num_heads, channels // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(bsz, num_tokens, channels)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = CZURDocUVAttention(dim=dim, num_heads=num_heads)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# Integrated from uv.py.
"""ConvNeXt-V2, U-Net and spatial Transformer UV inference."""


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for an NCHW tensor."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class LightConvNeXtBlock(nn.Module):
    """A small depthwise ConvNeXt-style refinement block."""

    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        hidden = channels * expansion
        self.dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.norm = LayerNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, hidden, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return residual + x


class UpFuseBlock(nn.Module):
    """U-Net upsample, concatenate a skip, project, and refine."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        # Keep the numbered parameter names in existing checkpoints.
        self.project = nn.ModuleList(
            [
                nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False),
                LayerNorm2d(out_channels),
                nn.GELU(),
            ]
        )
        self.refine = LightConvNeXtBlock(out_channels, expansion=2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        for layer in self.project:
            x = layer(x)
        return self.refine(x)


class SpatialDecoderBlock(nn.Module):
    """Global token block followed by a local residual on the image tokens.

    An optional prefix token participates in attention but is not convolved.
    """

    def __init__(self, dim: int, num_heads: int, grid_size: int, kernel_size: int, document_token: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = CZURDocUVAttention(dim=dim, num_heads=num_heads)
        self.drop_path = nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4, dim)
        self.grid_size = grid_size
        self.prefix_tokens = int(document_token)
        self.local_norm = nn.LayerNorm(dim, eps=1e-6)
        self.local_conv = nn.Conv2d(
            dim,
            dim,
            kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.reset_local_branch()

    def reset_local_branch(self) -> None:
        nn.init.zeros_(self.local_conv.weight)
        nn.init.zeros_(self.local_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if x.shape[1] != self.prefix_tokens + self.grid_size**2:
            raise ValueError("Spatial decoder token count does not match its image grid and prefix")
        image_tokens = x[:, self.prefix_tokens :, :]
        local = (
            self.local_norm(image_tokens)
            .transpose(1, 2)
            .reshape(
                x.shape[0],
                x.shape[2],
                self.grid_size,
                self.grid_size,
            )
        )
        local = self.local_conv(local).flatten(2).transpose(1, 2)
        if self.prefix_tokens:
            return torch.cat([x[:, : self.prefix_tokens, :], image_tokens + local], dim=1)
        return image_tokens + local


class ConvNeXtV2TinyUNetDewarpModel(nn.Module):
    """Published ConvNeXtV2 -> U-Net -> spatial Transformer inverse-UV model.

    Layer counts, channel widths and document-token policy come from config.json.
    """

    def __init__(
        self,
        input_size: int = 512,
        uv_size: int = 128,
        backbone_name: str = "convnextv2_tiny",
        unet_channels: Sequence[int] = (96, 192, 384, 384),
        encoder_token_dim: int = 768,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 4,
        decoder_num_heads: int = 16,
        patch_size: int = 16,
        normalize_input: bool = True,
        backbone_depths: Sequence[int] | None = None,
        backbone_dims: Sequence[int] | None = None,
        decoder_local_kernel: int = 0,
        decoder_document_token: bool = True,
    ) -> None:
        super().__init__()
        if input_size % 32 != 0:
            raise ValueError(f"input_size must be divisible by 32, got {input_size}")
        if input_size % patch_size != 0 or patch_size % 4 != 0:
            raise ValueError(
                f"patch_size must divide input_size and be divisible by 4, got "
                f"input_size={input_size} patch_size={patch_size}"
            )
        if len(unet_channels) != 4:
            raise ValueError(f"expected four U-Net channel values, got {tuple(unet_channels)}")
        if (
            not isinstance(decoder_local_kernel, int)
            or decoder_local_kernel < 0
            or (decoder_local_kernel and decoder_local_kernel % 2 == 0)
        ):
            raise ValueError("decoder_local_kernel must be zero or a positive odd integer")

        self.input_size = input_size
        self.uv_size = uv_size
        self.backbone_name = backbone_name
        self.patch_size = patch_size
        self.grid_size = input_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_dim = patch_size * patch_size * 2
        self.decoder_depth = decoder_depth
        self.decoder_local_kernel = decoder_local_kernel
        self.decoder_document_token = decoder_document_token
        self.normalize_input = normalize_input

        backbone_kwargs = {}
        for name, values in (("depths", backbone_depths), ("dims", backbone_dims)):
            if values is not None:
                if len(values) != 4 or any(int(v) != v or v <= 0 for v in values):
                    raise ValueError(f"backbone {name} must contain four positive integers")
                backbone_kwargs[name] = tuple(int(v) for v in values)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            **backbone_kwargs,
        )
        backbone_channels = tuple(self.backbone.feature_info.channels())
        backbone_strides = tuple(self.backbone.feature_info.reduction())
        if backbone_strides != (4, 8, 16, 32):
            raise RuntimeError(f"expected ConvNeXt pyramid strides (4, 8, 16, 32), got {backbone_strides}")

        c1, c2, c3, c4 = (int(x) for x in unet_channels)
        b1, b2, b3, b4 = backbone_channels
        # Keep the numbered parameter names in existing checkpoints.
        self.deep_project = nn.ModuleList(
            [
                nn.Conv2d(b4, c4, 1, bias=False),
                LayerNorm2d(c4),
                nn.GELU(),
                LightConvNeXtBlock(c4, expansion=2),
            ]
        )
        self.up3 = UpFuseBlock(c4, b3, c3)
        self.up2 = UpFuseBlock(c3, b2, c2)
        self.up1 = UpFuseBlock(c2, b1, c1)

        token_stride = patch_size // 4
        self.unet_to_tokens = nn.Conv2d(
            c1,
            encoder_token_dim,
            kernel_size=token_stride,
            stride=token_stride,
        )
        self.decoder_embed = nn.Linear(encoder_token_dim, decoder_embed_dim)
        decoder_image_pos = build_2d_sincos_pos_embed(decoder_embed_dim, self.grid_size, self.grid_size)
        self.decoder_pos_embed = nn.Parameter(
            (
                torch.cat([torch.zeros(1, 1, decoder_embed_dim), decoder_image_pos], dim=1)
                if decoder_document_token
                else decoder_image_pos
            ),
            requires_grad=False,
        )
        self.decoder_blocks = nn.ModuleList(
            [
                (
                    SpatialDecoderBlock(
                        decoder_embed_dim,
                        decoder_num_heads,
                        self.grid_size,
                        decoder_local_kernel,
                        decoder_document_token,
                    )
                    if decoder_local_kernel
                    else Block(decoder_embed_dim, decoder_num_heads, mlp_ratio=4.0)
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_dim)

        identity_y, identity_x = torch.meshgrid(
            torch.arange(uv_size, dtype=torch.float32),
            torch.arange(uv_size, dtype=torch.float32),
            indexing="ij",
        )
        self.identity_pix_128 = nn.Buffer(
            torch.stack([identity_x, identity_y], dim=-1).unsqueeze(0),
            persistent=False,
        )
        self.input_mean = nn.Buffer(
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.input_std = nn.Buffer(
            torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self._init_new_layers()
        # The common initializer initializes all convolutions; restore the
        # identity residual afterward.
        for block in self.decoder_blocks:
            if isinstance(block, SpatialDecoderBlock):
                block.reset_local_branch()

    def _init_new_layers(self) -> None:
        modules = [
            self.deep_project,
            self.up3,
            self.up2,
            self.up1,
            self.unet_to_tokens,
            self.decoder_embed,
            self.decoder_blocks,
            self.decoder_norm,
            self.decoder_pred,
        ]
        for root in modules:
            for module in root.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected input [B,3,H,W], got {tuple(x.shape)}")
        if x.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(f"expected input size {(self.input_size, self.input_size)}, got {tuple(x.shape[-2:])}")

        backbone_input = x
        if self.normalize_input:
            backbone_input = (x - self.input_mean.to(x.dtype)) / self.input_std.to(x.dtype)
        features = self.backbone(backbone_input)

        unet = features[3]
        for layer in self.deep_project:
            unet = layer(unet)
        unet = self.up3(unet, features[2])
        unet = self.up2(unet, features[1])
        unet = self.up1(unet, features[0])

        token_map = self.unet_to_tokens(unet)
        if token_map.shape[-2:] != (self.grid_size, self.grid_size):
            raise RuntimeError(
                f"token grid mismatch: expected {(self.grid_size, self.grid_size)}, got {tuple(token_map.shape[-2:])}"
            )
        tokens = token_map.flatten(2).permute(0, 2, 1).contiguous()
        # The optional prefix summarizes the image tokens.
        encoder_tokens = (
            torch.cat([tokens.mean(dim=1, keepdim=True), tokens], dim=1) if self.decoder_document_token else tokens
        )
        decoder_tokens = self.decoder_embed(encoder_tokens)
        decoded = decoder_tokens + self.decoder_pos_embed.to(device=x.device, dtype=decoder_tokens.dtype)
        for block in self.decoder_blocks:
            decoded = block(decoded)
        decoded = self.decoder_norm(decoded)
        patches = self.decoder_pred(decoded)
        if self.decoder_document_token:
            patches = patches[:, 1:, :]

        patches = patches.reshape(
            x.shape[0],
            self.grid_size,
            self.grid_size,
            self.patch_size,
            self.patch_size,
            2,
        )
        pred_flow_512 = torch.einsum("nhwpqc->nchpwq", patches).reshape(
            x.shape[0], 2, self.input_size, self.input_size
        )
        # Convert input-space displacement to sampling-grid pixels.
        # Zero displacement preserves the identity sampling grid.
        delta_pix_128 = (
            F.interpolate(
                pred_flow_512,
                size=(self.uv_size, self.uv_size),
                mode="bilinear",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        # Encoder/decoder compute may use BF16, but sampling coordinates must
        # remain FP32. Explicitly casting here also protects deployment paths
        # that convert the complete model to BF16 instead of using autocast.
        delta_pix_128 = (delta_pix_128 * (float(self.uv_size) / float(self.input_size))).float()
        identity_pix_128 = self.identity_pix_128.to(device=x.device, dtype=torch.float32)
        grid_pix_128 = identity_pix_128 + delta_pix_128
        grid_small = (grid_pix_128 + 0.5) * (2.0 / float(self.uv_size)) - 1.0
        identity_uv = identity_pix_128 / float(max(self.uv_size - 1, 1))
        delta_uv_dense = delta_pix_128 / float(max(self.uv_size - 1, 1))
        uv_dense = identity_uv + delta_uv_dense
        return {
            "grid_small": grid_small,
            "grid_pix_128": grid_pix_128,
            "identity_pix_128": identity_pix_128,
            "delta_pix_128": delta_pix_128,
            "uv_dense": uv_dense,
            "delta_uv_dense": delta_uv_dense,
            "pred_flow_512": pred_flow_512,
            "features": features,
            "unet_feature": unet,
            "tokens": tokens,
            "encoder_tokens": encoder_tokens,
            "decoder_tokens": decoder_tokens,
        }


# Integrated from image_processing_czur_doc.py.


@auto_docstring
@dataclass
@requires(backends=("timm", "torchvision", "vision"))
class CZURDocOutput(ModelOutput):
    r"""
    last_hidden_state (`torch.Tensor`, *optional*):
        Inverse UV grid of shape `(batch_size, height, width, 2)`, in normalized pixel-center coordinates.
    images (`list`, *optional*):
        Rectified RGB images and their crop metadata, when requested through `predict`.
    document_corners (`list`, *optional*):
        Per-image corner coordinates in the original image, if available.
    detection_scores (`list`, *optional*):
        Corner detector scores for images on which detection was run.
    crop_metadata (`list`, *optional*):
        Crop dimensions and inverse geometric transforms for each image.
    """

    last_hidden_state: torch.Tensor | None = None
    images: list | None = None
    document_corners: list | None = None
    detection_scores: list | None = None
    crop_metadata: list | None = None


@requires(backends=("timm", "torchvision", "vision"))
@auto_docstring(checkpoint="CZUR-Research/czur_doc_small_hf")
class CZURDocModel(PreTrainedModel):
    """CZUR corner detector and Stage1 geometry only; no restoration heads."""

    config: CZURDocConfig
    base_model_prefix = "czur_doc"
    main_input_name = "pixel_values"

    def __init__(self, config: CZURDocConfig):
        super().__init__(config)
        self.detector = CropModel(config.crop_config) if config.crop_config is not None else None
        if self.detector is not None:
            # These detector tensors are derived from the architecture and are
            # intentionally not checkpoint parameters. Initialize them here so
            # AutoModel reloads can run predict() without manual repair.
            head = self.detector.model[-1]
            head.stride = torch.tensor(self.detector.config.strides, dtype=torch.float32, device="cpu")
            head.anchors = torch.empty(0, device="cpu")
            head.strides = torch.empty(0, device="cpu")
        uv_config = config.uv_config
        self.geometry = ConvNeXtV2TinyUNetDewarpModel(
            input_size=uv_config.input_size,
            uv_size=uv_config.uv_size,
            backbone_name=uv_config.backbone_name,
            unet_channels=uv_config.unet_channels,
            encoder_token_dim=uv_config.encoder_token_dim,
            decoder_embed_dim=uv_config.decoder_embed_dim,
            decoder_depth=uv_config.decoder_depth,
            decoder_num_heads=uv_config.decoder_num_heads,
            patch_size=uv_config.patch_size,
            normalize_input=uv_config.normalize_input,
            backbone_depths=uv_config.backbone_depths,
            backbone_dims=uv_config.backbone_dims,
            decoder_local_kernel=uv_config.decoder_local_kernel,
            decoder_document_token=uv_config.decoder_document_token,
        )
        # Include deterministic sampling/normalization buffers in converted
        # checkpoints so loading under the meta device preserves their values.
        self.geometry._non_persistent_buffers_set.clear()
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GlobalResponseNorm):
            init.zeros_(module.weight)
            init.zeros_(module.bias)
        if isinstance(module, ConvNeXtV2TinyUNetDewarpModel):
            position = module.decoder_pos_embed
            embedding = build_2d_sincos_pos_embed(
                position.shape[-1], module.grid_size, module.grid_size, device=position.device
            )
            if module.decoder_document_token:
                embedding = torch.cat((embedding.new_zeros(1, 1, position.shape[-1]), embedding), dim=1)
            init.copy_(position, embedding.to(dtype=position.dtype))
            identity = module.identity_pix_128
            axis = torch.arange(module.uv_size, device=identity.device, dtype=identity.dtype)
            y, x = torch.meshgrid(axis, axis, indexing="ij")
            init.copy_(identity, torch.stack((x, y), dim=-1).unsqueeze(0))
            for name, values in (
                ("input_mean", (0.485, 0.456, 0.406)),
                ("input_std", (0.229, 0.224, 0.225)),
            ):
                buf = getattr(module, name)
                init.copy_(buf, torch.tensor(values, device=buf.device, dtype=buf.dtype).view(1, 3, 1, 1))

    @can_return_tuple
    @auto_docstring
    def forward(self, pixel_values: torch.Tensor, **kwargs) -> CZURDocOutput:
        r"""
        pixel_values (`torch.Tensor`):
            Already cropped and normalized RGB pixels, shaped `(batch_size, 3, height, width)`.
        """
        prediction = self.geometry(pixel_values.float())
        return CZURDocOutput(last_hidden_state=prediction["grid_small"])

    @staticmethod
    @requires(backends=("cv2",))
    @torch.inference_mode()
    def _detect_quad(detector, source):
        import cv2

        result = detector.predict(source=source[..., ::-1].copy())[0]
        h, w = source.shape[:2]
        candidates = []
        if result.boxes is not None and result.keypoints is not None:
            for points, score in zip(result.keypoints.data.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                corners = points[:4, :2].astype(np.float32)
                if corners.shape != (4, 2) or not np.isfinite(corners).all() or score < 0.5:
                    continue
                if not cv2.isContourConvex(corners) or cv2.contourArea(corners) < w * h * 0.02:
                    continue
                if (
                    corners[:, 0].min() < -0.25 * w
                    or corners[:, 0].max() > 1.25 * w
                    or corners[:, 1].min() < -0.25 * h
                    or corners[:, 1].max() > 1.25 * h
                ):
                    continue
                candidates.append((float(score), corners))
        return max(candidates, key=lambda item: item[0]) if candidates else (None, None)

    @torch.inference_mode()
    def predict(
        self,
        images,
        *,
        document_corners=None,
        crop=True,
        on_no_document="keep",
        dewarp=True,
        max_side=None,
        fill="white",
        return_images=True,
    ):
        """Run detection, document cropping, geometry inference, and rectification.

        ``forward`` remains the low-level Tensor API for preprocessed crops. This method
        is the end-to-end API and owns the optional detector stage.
        """
        if crop and document_corners is None and self.detector is None:
            raise ValueError("This model has no detector; pass document_corners or set crop=False")
        processor = CZURDocImageProcessor(blur_uv=self.config.blur_uv)
        if not isinstance(images, (list, tuple)):
            images = [images]
        detection_scores = [None] * len(images)
        if crop and document_corners is None:
            detected_corners = []
            for image in images:
                source = processor.prepare_rgb_image(image)
                confidence, corners = self._detect_quad(self.detector, source)
                detection_scores[len(detected_corners)] = confidence
                detected_corners.append(corners)
            document_corners = detected_corners
        inputs = processor.preprocess(
            images,
            document_corners=document_corners,
            crop=crop,
            on_no_document=on_no_document,
            return_tensors="pt",
        )
        for metadata, confidence in zip(inputs["crop_metadata"], detection_scores):
            if confidence is not None:
                metadata["confidence"] = confidence
        geometry_outputs = self.forward(inputs["pixel_values"].to(self.device), return_dict=True)
        metadata = inputs["crop_metadata"]
        images_out = None
        if return_images:
            images_out = processor.post_process_document_rectification(
                geometry_outputs.last_hidden_state,
                inputs["original_images"],
                metadata,
                max_side=max_side,
                fill=fill,
                dewarp=dewarp,
            )
        return CZURDocOutput(
            last_hidden_state=geometry_outputs.last_hidden_state,
            images=images_out,
            document_corners=[item["corners"] for item in metadata],
            detection_scores=[item["confidence"] for item in metadata],
            crop_metadata=metadata,
        )

    @classmethod
    def from_czur_pretrained(
        cls,
        model_directory,
        device="cpu",
        crop=True,
        *,
        revision=None,
        cache_dir=None,
        force_download=False,
        local_files_only=False,
        token=None,
    ):
        """Load an original schema-3 bundle from a Hub model ID or local directory.

        For example, model_directory="CZUR-Research/czur_doc_small" downloads
        the config and crop/stage1 weights to the Hugging Face cache. Stage2
        is not downloaded. Set crop=False to also omit detector weights.

        The result can subsequently be saved with save_pretrained and loaded
        with the normal Transformers from_pretrained method.
        """
        root = Path(model_directory).expanduser()
        if not root.is_dir():
            patterns = ["config.json", "weights/stage1.safetensors"]
            if crop:
                patterns.append("weights/crop.safetensors")
            root = Path(
                snapshot_download(
                    repo_id=str(model_directory),
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    local_files_only=local_files_only,
                    token=token,
                    allow_patterns=patterns,
                )
            )
        root = root.absolute()
        manifest = json.loads((root / "config.json").read_text())
        if manifest.get("schema") != 3 or manifest.get("weight_format") != "safetensors":
            raise ValueError("Expected CZUR schema-3 Safetensors bundle")
        config = CZURDocConfig(
            crop_config=manifest["models"]["crop"] if crop else None,
            uv_config=manifest["models"]["stage1"]["uv_config"],
            blur_uv=manifest.get("blur_uv", True),
        )
        model = cls(config)

        def load(name):
            entry = manifest["weights"][name]
            relative = Path(entry["path"])
            if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".safetensors":
                raise ValueError("Expected a relative Safetensors path inside the bundle")
            path = root / relative
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"Weight fingerprint changed: {name}")
            return load_file(str(path), device="cpu")

        state = load("stage1")
        geometry = {
            key.removeprefix("geometry."): value for key, value in state.items() if key.startswith("geometry.")
        }
        for name in ("identity_pix_128", "input_mean", "input_std"):
            if name in dict(model.geometry.named_buffers()):
                geometry[name] = dict(model.geometry.named_buffers())[name]
        model.geometry.load_state_dict(geometry, strict=True)
        if crop:
            model.detector.load_state_dict(load("crop"), strict=True)
        return model.eval().to(device)


__all__ = [
    "CZURDocConfig",
    "CZURDocCropConfig",
    "CZURDocUVConfig",
    "CZURDocImageProcessor",
    "CZURDocModel",
    "CZURDocOutput",
]
