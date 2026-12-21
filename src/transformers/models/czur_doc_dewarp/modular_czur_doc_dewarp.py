# Copyright 2026 The CZUR contributors.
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

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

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

from ... import initialization as init
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...feature_extraction_utils import BatchFeature
from ...image_processing_backends import PilBackend
from ...image_utils import ChannelDimension
from ...modeling_utils import PreTrainedModel
from ...processing_utils import ImagesKwargs
from ...utils import ModelOutput, auto_docstring, can_return_tuple
from ...utils.import_utils import requires


@auto_docstring(checkpoint="CZUR-Research/czur_doc_dewarp")
@strict
class CZURDocDewarpUVConfig(PreTrainedConfig):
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

    model_type = "czur_doc_dewarp_uv"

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


@auto_docstring(checkpoint="CZUR-Research/czur_doc_dewarp")
@strict
class CZURDocDewarpConfig(PreTrainedConfig):
    r"""
    uv_config (`CZURDocDewarpUVConfig` or `dict`, *optional*):
        Configuration for the inverse-UV geometry network. If omitted, use the values from the default checkpoint.
    blur_uv (`bool`, *optional*, defaults to `True`):
        Whether to blur the predicted UV grid during rectification.
    """

    model_type = "czur_doc_dewarp"
    sub_configs_defaults = {
        "uv_config": SubConfigSpec(
            CZURDocDewarpUVConfig,
            init_kwargs={
                "backbone_depths": (3, 3, 9, 3),
                "backbone_dims": (68, 136, 272, 544),
                "decoder_depth": 2,
                "decoder_local_kernel": 3,
                "decoder_document_token": False,
            },
        ),
    }

    uv_config: CZURDocDewarpUVConfig | dict | None = None
    blur_uv: bool = True

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        """Load serialized settings without changing the defaults of existing checkpoints."""
        config_dict = dict(config_dict)
        # Older combined checkpoints serialized a detector that is no longer part of the model.
        config_dict.pop("crop_config", None)
        if config_dict.get("uv_config") is None:
            config_dict["uv_config"] = {}
        return super().from_dict(config_dict, **kwargs)

    @classmethod
    def from_json_file(cls, json_file):
        """Read a configuration JSON, including legacy UV defaults."""
        return cls.from_dict(cls._dict_from_json_file(json_file))


# RGB conversion and UV resampling adapted from the CZUR geometry pipeline
# (czur_doc/geometry.py and czur_doc/sampling.py).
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


def _sample_quantized_bilinear(image, source_x, source_y, border):
    """1/32-pixel remap in pixel space, with constant or replicate borders."""
    height, width = image.shape[:2]
    quantized_x = (source_x.double() * 32).round().to(torch.int64)
    quantized_y = (source_y.double() * 32).round().to(torch.int64)
    left, top = quantized_x >> 5, quantized_y >> 5
    fraction_x = ((quantized_x & 31).float() / 32)[..., None]
    fraction_y = ((quantized_y & 31).float() / 32)[..., None]

    def get_pixel(x, y):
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


def _sample_rectified_page(image, grid, fill):
    source = torch.from_numpy(image).float() / 255
    source_height, source_width = source.shape[:2]
    height, width = grid.shape[:2]
    output = torch.empty((height, width, 3), dtype=torch.uint8)
    tolerance = max(source_height, source_width) * 2e-7
    border = "replicate" if fill == "replicate" else "constant"
    for row in range(0, height, 128):
        bottom = min(row + 128, height)
        for column in range(0, width, 2048):
            right = min(column + 2048, width)
            tile = grid[row:bottom, column:right].double()
            source_x = (tile[..., 0] + 1) * source_width / 2 - 0.5
            source_y = (tile[..., 1] + 1) * source_height / 2 - 0.5
            if not (source_x.abs() <= 1e7).all() or not (source_y.abs() <= 1e7).all():
                raise ValueError("Invalid or extreme source sampling coordinates")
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


class CZURDocDewarpImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    blur_uv (`bool`, *optional*, defaults to `True`):
        Whether to smooth the UV displacement before rectification.
    """

    blur_uv: bool


@requires(backends=("torch",))
@auto_docstring
class CZURDocDewarpImageProcessor(PilBackend):
    """Preprocess already-cropped pages and dewarp them using a predicted inverse UV grid."""

    valid_kwargs = CZURDocDewarpImageProcessorKwargs
    size = {"height": 512, "width": 512}
    blur_uv = True
    model_input_names = ["pixel_values"]

    @torch.inference_mode()
    @auto_docstring
    def preprocess(self, images, return_tensors="pt", **kwargs):
        if kwargs:
            raise ValueError(f"Unsupported preprocess arguments: {', '.join(sorted(kwargs))}")
        images = self._prepare_images_structure(images)
        if not images:
            raise ValueError("Expected at least one image")
        originals = [_read_rgb_image(self, image) for image in images]
        resized = [_area_resize(torch.from_numpy(image), self.size) for image in originals]
        pixel_values = torch.stack(resized).permute(0, 3, 1, 2).contiguous().float().div_(255)
        return BatchFeature(
            {"pixel_values": pixel_values, "original_images": originals},
            tensor_type=return_tensors,
            skip_tensor_conversion=["original_images"],
        )

    @torch.inference_mode()
    def post_process_document_rectification(self, prediction, original_images, max_side=None, fill="white"):
        """Apply inverse UV grids to the input pages and return RGB uint8 HWC arrays in input order."""
        if fill not in ("white", "black", "replicate"):
            raise ValueError("fill must be white, black or replicate")
        if len(prediction) != len(original_images):
            raise ValueError("Predictions and input images must have equal lengths")
        if max_side is not None and max_side < 0:
            raise ValueError("max_side must be nonnegative")
        grouped_indices = defaultdict(list)
        for index, image in enumerate(original_images):
            grouped_indices[_limited_size(image.shape[:2], max_side)].append(index)
        results = [None] * len(original_images)
        for size, indices in grouped_indices.items():
            # Bound the number of equal-size dense grids allocated at once.
            batch_size = max(1, 1_000_000 // (size[0] * size[1]))
            for offset in range(0, len(indices), batch_size):
                chunk_indices = indices[offset : offset + batch_size]
                grids = _expand_uv(
                    torch.stack([prediction[index].detach().float().cpu() for index in chunk_indices]),
                    size,
                    self.blur_uv,
                )
                for index, grid in zip(chunk_indices, grids):
                    results[index] = _sample_rectified_page(original_images[index], grid, fill)
        return results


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


class CZURDocDewarpUVAttention(nn.Module):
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
        self.attn = CZURDocDewarpUVAttention(dim=dim, num_heads=num_heads)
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
        self.attn = CZURDocDewarpUVAttention(dim=dim, num_heads=num_heads)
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


@auto_docstring
@dataclass
@requires(backends=("timm", "torchvision", "vision"))
class CZURDocDewarpOutput(ModelOutput):
    r"""
    last_hidden_state (`torch.Tensor`, *optional*):
        Inverse UV grid of shape `(batch_size, height, width, 2)`, in normalized pixel-center coordinates.
    images (`list`, *optional*):
        Dewarped RGB uint8 HWC NumPy arrays, when requested through `predict`.
    """

    last_hidden_state: torch.Tensor | None = None
    images: list[np.ndarray] | None = None


@requires(backends=("timm", "torchvision", "vision"))
@auto_docstring(checkpoint="CZUR-Research/czur_doc_dewarp")
class CZURDocDewarpModel(PreTrainedModel):
    """CZUR Doc Dewarp UV geometry network for dewarping already-cropped pages."""

    config: CZURDocDewarpConfig
    base_model_prefix = "czur_doc_dewarp"
    main_input_name = "pixel_values"
    # Combined legacy checkpoints may include an unused detector state.
    _keys_to_ignore_on_load_unexpected = [r"^detector\."]

    def __init__(self, config: CZURDocDewarpConfig):
        super().__init__(config)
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
    def forward(self, pixel_values: torch.Tensor, **kwargs) -> CZURDocDewarpOutput:
        r"""
        pixel_values (`torch.Tensor`):
            Cropped and resized RGB floats in `[0, 1]`, shaped `(batch_size, 3, height, width)`.
            Do not apply ImageNet normalization; the UV network handles it when configured.
        """
        prediction = self.geometry(pixel_values.float())
        return CZURDocDewarpOutput(last_hidden_state=prediction["grid_small"])

    @torch.inference_mode()
    def predict(self, images, *, max_side=None, fill="white", return_images=True):
        """Dewarp pre-cropped pages without detecting corners or applying another perspective transform."""
        size = self.config.uv_config.input_size
        processor = CZURDocDewarpImageProcessor(size={"height": size, "width": size}, blur_uv=self.config.blur_uv)
        inputs = processor.preprocess(images, return_tensors="pt")
        outputs = self.forward(inputs.pixel_values.to(self.device), return_dict=True)
        images_out = None
        if return_images:
            images_out = processor.post_process_document_rectification(
                outputs.last_hidden_state, inputs.original_images, max_side=max_side, fill=fill
            )
        return CZURDocDewarpOutput(last_hidden_state=outputs.last_hidden_state, images=images_out)

    @classmethod
    def from_czur_pretrained(
        cls,
        model_directory,
        device="cpu",
        *,
        revision=None,
        cache_dir=None,
        force_download=False,
        local_files_only=False,
        token=None,
    ):
        """Import only the geometry weights from an original CZUR schema-3 bundle.

        Downloads the manifest and Stage 1 weights only. The imported model
        can be saved with `save_pretrained` as a dewarp-only checkpoint.
        """
        root = Path(model_directory).expanduser()
        if not root.is_dir():
            root = Path(
                snapshot_download(
                    repo_id=str(model_directory),
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    local_files_only=local_files_only,
                    token=token,
                    allow_patterns=["config.json", "weights/stage1.safetensors"],
                )
            )
        root = root.absolute()
        manifest = json.loads((root / "config.json").read_text())
        if manifest.get("schema") != 3 or manifest.get("weight_format") != "safetensors":
            raise ValueError("Expected CZUR schema-3 Safetensors bundle")
        config = CZURDocDewarpConfig(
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
        return model.eval().to(device)


__all__ = [
    "CZURDocDewarpConfig",
    "CZURDocDewarpUVConfig",
    "CZURDocDewarpImageProcessor",
    "CZURDocDewarpModel",
    "CZURDocDewarpOutput",
]
