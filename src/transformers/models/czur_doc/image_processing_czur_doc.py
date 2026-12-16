# Copyright 2026 The CZUR contributors.
# Includes Apache-2.0 code and AGPL-3.0-only detector code.
# The YOLO detector sections retain their AGPL-3.0-only license.
# See LICENSE and LICENSES/README.md for provenance and terms.
from __future__ import annotations

import ast
import copy
import math
from collections.abc import Sequence
from types import SimpleNamespace

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from timm.layers import DropPath
from torchvision.ops import nms

from ...feature_extraction_utils import BatchFeature
from ...image_processing_utils import BaseImageProcessor


# Integrated from sampling.py.
"""Bilinear remapping with a bounded-memory fallback for very long images."""


def remap(image, x, y, border):
    if max(*image.shape[:2], *x.shape) < 32767:
        return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=border, borderValue=0)
    return _remap_large(image, x, y, border)


def _remap_large(image, x, y, border):
    if border not in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT_101):
        raise ValueError("Unsupported border mode")
    h, w = image.shape[:2]
    oh, ow = x.shape
    out = np.empty((oh, ow, *image.shape[2:]), dtype=image.dtype)

    def read(ix, iy):
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        if border == cv2.BORDER_REFLECT_101:

            def reflect(v, size):
                period = max(1, 2 * size - 2)
                v = v % period
                return np.minimum(v, period - v) if size > 1 else np.zeros_like(v)

            ix, iy = reflect(ix, w), reflect(iy, h)
        else:
            ix, iy = np.clip(ix, 0, w - 1), np.clip(iy, 0, h - 1)
        value = image[iy, ix].astype(np.float32)
        if border == cv2.BORDER_CONSTANT:
            value = value * (valid[..., None] if image.ndim == 3 else valid)
        return value

    for top in range(0, oh, 128):
        bottom = min(oh, top + 128)
        for left in range(0, ow, 2048):
            right = min(ow, left + 2048)
            area = np.s_[top:bottom, left:right]
            # Match OpenCV's 1/32-pixel interpolation grid.
            qx = np.rint(x[area].astype(np.float64) * 32).astype(np.int64)
            qy = np.rint(y[area].astype(np.float64) * 32).astype(np.int64)
            ix, iy = qx >> 5, qy >> 5
            fx, fy = (qx & 31).astype(np.float32) / 32, (qy & 31).astype(np.float32) / 32
            if image.ndim == 3:
                fx, fy = fx[..., None], fy[..., None]
            value = (
                read(ix, iy) * ((1 - fx) * (1 - fy))
                + read(ix + 1, iy) * (fx * (1 - fy))
                + read(ix, iy + 1) * ((1 - fx) * fy)
                + read(ix + 1, iy + 1) * (fx * fy)
            )
            if np.issubdtype(image.dtype, np.integer):
                bounds = np.iinfo(image.dtype)
                value = np.clip(np.floor(value + 0.5), bounds.min, bounds.max)
            out[area] = value.astype(image.dtype)
    return out


# Integrated from crop_geometry.py.


def order_quad(points):
    # reSortPointsClockWise @0xa324c: bounding-box midpoint (float32),
    # atan2f(y-cy,x-cx) ascending. Native four-element libc++ insertion
    # sorting preserves equal-angle order. No min(x+y) rotation is applied.
    q = np.asarray(points, np.float32).reshape(4, 2)
    center = ((q.min(0) + q.max(0)) * np.float32(0.5)).astype(np.float32)
    delta = (q - center).astype(np.float32)
    angles = [np.float32(math.atan2(float(y), float(x))) for x, y in delta]
    return q[sorted(range(4), key=lambda i: float(angles[i]))]


def crop_size(corners, average_sides=False, upscale=False):
    """Recovered getWidthHeight and getTargetPointsForPerspectiveTransform."""
    q = np.asarray(corners, np.float32).reshape(4, 2)
    d = np.sqrt(np.sum((q - np.roll(q, -1, axis=0)) ** 2, axis=1, dtype=np.float32))
    top, right, bottom, left = d
    ratio = np.float32(min(top, bottom) / min(left, right))
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Degenerate page corners")
    if abs(top - bottom) > abs(left - right):
        width = int(max(top, bottom))
        height = int(float(np.float32(width) / ratio) + 0.5)
    else:
        height = int(max(left, right))
        width = int(float(np.float32(height) * ratio) + 0.5)
    width = (width + 3) // 4 * 4
    height = (height + 3) // 4 * 4
    if average_sides or width / max(top, bottom) > 2.5 or height / max(left, right) > 2.5:
        width = int(np.float32(top + bottom) * np.float32(0.5))
        height = int(np.float32(left + right) * np.float32(0.5))
    if upscale and max(width, height) < 3000:
        if width > height:
            height = int(height / width * 3000)
            width = 3000
        else:
            width = int(width / height * 3000)
            height = 3000
    if min(width, height) < 2:
        raise ValueError("Degenerate output dimensions " + str((width, height)))
    return width, height


def perspective_sample(image, matrix, size):
    """Same FP64 inverse map and 1/32-pixel grid, with OpenCV's C++ sampler.

    Fixed maps retain the recovered rounding and REFLECT_101 border behavior;
    small row blocks bound temporary memory even for large source pages.
    """
    w, h = size
    sh, sw = image.shape[:2]
    inverse = np.linalg.inv(matrix)
    out = np.empty((h, w, 3), np.uint8)
    xx = np.arange(w, dtype=np.float64)[None, :]
    for start in range(0, h, 128):
        end = min(h, start + 128)
        yy = np.arange(start, end, dtype=np.float64)[:, None]
        denominator = inverse[2, 0] * xx + inverse[2, 1] * yy + inverse[2, 2]
        factor = np.divide(32.0, denominator, out=np.zeros_like(denominator), where=denominator != 0)
        ix = np.rint((inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]) * factor).astype(np.int64)
        iy = np.rint((inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]) * factor).astype(np.int64)
        if max(sh, sw, h, w) >= 32767:
            out[start:end] = remap(
                image, ix.astype(np.float32) / 32, iy.astype(np.float32) / 32, cv2.BORDER_REFLECT_101
            )
            continue
        coordinates = np.empty((end - start, w, 2), np.int16)
        # Fold whole reflection periods before int16 conversion. Fractional
        # bits stay unchanged, including for out-of-image sampling positions.
        coordinates[:, :, 0] = (ix >> 5) % max(1, 2 * sw - 2)
        coordinates[:, :, 1] = (iy >> 5) % max(1, 2 * sh - 2)
        fractions = (((iy & 31) << 5) + (ix & 31)).astype(np.uint16)
        cv2.remap(
            image, coordinates, fractions, cv2.INTER_LINEAR, dst=out[start:end], borderMode=cv2.BORDER_REFLECT_101
        )
    return out


# Integrated from geometry.py.


def limited_hw(hw, max_side=None):
    if max_side is None or max_side == 0:
        return tuple(hw)
    scale = min(1.0, max_side / max(hw))
    return tuple(max(1, round(v * scale)) for v in hw)


def expanded_uv(uv, size, blur=True):
    """Upsample displacement, retaining pixel-center identity and extrapolation."""
    uv = torch.as_tensor(uv, dtype=torch.float32)
    if uv.ndim != 3 or uv.shape[-1] != 2 or not torch.isfinite(uv).all():
        raise ValueError("Expected finite HxWx2 UV")

    def base(hw):
        h, w = hw
        y, x = torch.meshgrid((torch.arange(h) + 0.5) * 2 / h - 1, (torch.arange(w) + 0.5) * 2 / w - 1, indexing="ij")
        return torch.stack((x, y), -1)

    delta = (uv - base(uv.shape[:2])).permute(2, 0, 1)[None]
    if blur:
        k = torch.tensor([1.0, 2.0, 1.0])
        k = (k[:, None] * k[None, :]) / 16
        delta = F.conv2d(F.pad(delta, (1, 1, 1, 1), mode="replicate"), k[None, None].expand(2, 1, 3, 3), groups=2)
    return (base(size) + F.interpolate(delta, size, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)).numpy()


def project_grid(grid, crop_hw, inverse):
    """Map an already expanded UV field to original pixels (never clamp crop UV)."""
    h, w = crop_hw
    x = (grid[..., 0].astype(np.float64) + 1) * w / 2 - 0.5
    y = (grid[..., 1].astype(np.float64) + 1) * h / 2 - 0.5
    inverse = np.asarray(inverse, np.float64)
    z = inverse[2, 0] * x + inverse[2, 1] * y + inverse[2, 2]
    if not np.isfinite(z).all() or (np.abs(z) < 1e-8).any():
        raise ValueError("Degenerate projective UV sampling coordinates")
    xy = np.stack([(inverse[i, 0] * x + inverse[i, 1] * y + inverse[i, 2]) / z for i in (0, 1)], -1)
    if not np.isfinite(xy).all() or (np.abs(xy) > 1e7).any():
        raise ValueError("Invalid or extreme source sampling coordinates")
    return xy.astype(np.float32)


def source_outside(xy, hw):
    h, w = hw
    tolerance = max(h, w) * 2e-7
    return (
        (xy[..., 0] < -tolerance)
        | (xy[..., 0] > w - 1 + tolerance)
        | (xy[..., 1] < -tolerance)
        | (xy[..., 1] > h - 1 + tolerance)
    )


# Integrated from yolo_blocks.py.
# Ultralytics YOLO, AGPL-3.0 license.
# See LICENSES/AGPL-3.0.txt.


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
        d = config["graph"]
        depth, width, max_channels = d["scales"][d["scale"]]
        allowed = {
            name: globals()[name] for name in ("Conv", "C2f", "SCDown", "C2fCIB", "SPPF", "PSA", "Concat", "v10Pose")
        }
        allowed["nn.Upsample"] = nn.Upsample
        if config.get("inference_head") == "one2one_only":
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
        head.stride = torch.tensor(config["strides"], dtype=torch.float32)
        head.inplace = True
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps = config["batch_norm_eps"]
            if isinstance(module, (nn.SiLU, nn.ReLU, nn.ReLU6, nn.Hardswish, nn.LeakyReLU)):
                module.inplace = True
        self.eval()
        if config.get("fused"):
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


def build_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int) -> torch.Tensor:
    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_h, dtype=torch.float32),
        torch.arange(grid_w, dtype=torch.float32),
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
        self.project = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False),
            LayerNorm2d(out_channels),
            nn.GELU(),
        )
        self.refine = LightConvNeXtBlock(out_channels, expansion=2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.project(torch.cat([x, skip], dim=1)))


class SpatialDecoderBlock(Block):
    """Global token block followed by a local residual on the image tokens.

    An optional prefix token participates in attention but is not convolved.
    """

    def __init__(self, dim: int, num_heads: int, grid_size: int, kernel_size: int, document_token: bool = True):
        super().__init__(dim, num_heads, mlp_ratio=4.0)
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
        x = super().forward(x)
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
        self.deep_project = nn.Sequential(
            nn.Conv2d(b4, c4, 1, bias=False),
            LayerNorm2d(c4),
            nn.GELU(),
            LightConvNeXtBlock(c4, expansion=2),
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
        self.register_buffer(
            "identity_pix_128",
            torch.stack([identity_x, identity_y], dim=-1).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "input_mean",
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "input_std",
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

        unet = self.deep_project(features[3])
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


class CZURDocImageProcessor(BaseImageProcessor):
    """RGB input -> detected perspective crop -> 512x512 RGB float model input.

    Pass ``detector=model.detector`` to perform automatic cropping, or supply
    ``document_corners`` in source pixels, one (4,2) array per image.
    Postprocessing samples original RGB images directly using the predicted UV.
    """

    model_input_names = ["pixel_values"]

    def __init__(self, size=None, blur_uv=True, **kwargs):
        super().__init__(**kwargs)
        self.size = size or {"height": 512, "width": 512}
        self.blur_uv = blur_uv

    @staticmethod
    def _rgb_array(image):
        if isinstance(image, Image.Image):
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        image = np.asarray(image)
        if image.ndim == 3 and image.shape[0] == 3:
            image = image.transpose(1, 2, 0)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected RGB PIL image, HWC array, or CHW tensor")
        if image.dtype != np.uint8:
            raise ValueError("Array/tensor inputs must be uint8 RGB in [0,255]")
        return np.ascontiguousarray(image)

    @staticmethod
    def detect_quad(detector, source):
        result = detector.predict(source=source[..., ::-1].copy())[0]
        h, w = source.shape[:2]
        candidates = []
        if result.boxes is not None and result.keypoints is not None:
            for points, score in zip(result.keypoints.data.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                q = points[:4, :2].astype(np.float32)
                if q.shape != (4, 2) or not np.isfinite(q).all() or score < 0.5:
                    continue
                if not cv2.isContourConvex(q) or cv2.contourArea(q) < w * h * 0.02:
                    continue
                if (
                    q[:, 0].min() < -0.25 * w
                    or q[:, 0].max() > 1.25 * w
                    or q[:, 1].min() < -0.25 * h
                    or q[:, 1].max() > 1.25 * h
                ):
                    continue
                candidates.append((float(score), q))
        return max(candidates, key=lambda item: item[0]) if candidates else (None, None)

    @torch.inference_mode()
    def preprocess(
        self,
        images,
        detector=None,
        document_corners=None,
        crop=True,
        on_no_document="keep",
        return_tensors="pt",
        **kwargs,
    ):
        if on_no_document not in ("keep", "error"):
            raise ValueError("on_no_document must be keep or error")
        if crop and detector is None and document_corners is None:
            raise ValueError("Cropping requires detector or document_corners; use crop=False to skip")
        if not isinstance(images, (list, tuple)):
            images = [images]
        if document_corners is not None and len(document_corners) != len(images):
            raise ValueError("Expected one corner array per image")
        values, originals, metadata = [], [], []
        for i, image in enumerate(images):
            source = self._rgb_array(image)
            cropped, matrix, corners, confidence = source, np.eye(3), None, None
            status = "skipped"
            if crop:
                if document_corners is None:
                    confidence, corners = self.detect_quad(detector, source)
                else:
                    corners = np.asarray(document_corners[i], np.float32)
                if corners is None:
                    if on_no_document == "error":
                        raise ValueError("No reliable document corners")
                    status = "no_detection_full_image"
                else:
                    if corners.shape != (4, 2) or not np.isfinite(corners).all():
                        raise ValueError("Expected finite (4,2) document corners")
                    corners = order_quad(corners)
                    w, h = crop_size(corners, upscale=False)
                    target = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
                    matrix, _ = cv2.findHomography(corners, target, 0)
                    if matrix is None:
                        raise ValueError("Cannot solve crop homography")
                    cropped = perspective_sample(source, matrix, (w, h))
                    status = "detected"
            small = cv2.resize(cropped, (self.size["width"], self.size["height"]), interpolation=cv2.INTER_AREA)
            values.append(torch.from_numpy(small.copy()).permute(2, 0, 1).float() / 255)
            originals.append(source)
            metadata.append(
                {
                    "crop_hw": cropped.shape[:2],
                    "inverse": np.linalg.inv(matrix),
                    "corners": corners,
                    "confidence": confidence,
                    "crop_status": status,
                }
            )
        return BatchFeature(
            {"pixel_values": torch.stack(values), "original_images": originals, "crop_metadata": metadata},
            tensor_type=return_tensors,
            skip_tensor_conversion=["original_images", "crop_metadata"],
        )

    def post_process_document_rectification(
        self, prediction, original_images, crop_metadata, max_side=None, fill="white", dewarp=True
    ):
        """Return RGB uint8 HWC images; no deshadowing or enhancement is applied."""
        if fill not in ("white", "black", "replicate"):
            raise ValueError("fill must be white, black or replicate")
        if len(prediction) != len(original_images) or len(prediction) != len(crop_metadata):
            raise ValueError("Predictions, originals and crop metadata must have equal lengths")
        results = []
        for uv, source, metadata in zip(prediction, original_images, crop_metadata):
            size = limited_hw(metadata["crop_hw"], max_side)
            if dewarp:
                grid = expanded_uv(uv.detach().float().cpu().numpy(), size, self.blur_uv)
            else:
                h, w = size
                y, x = np.mgrid[:h, :w]
                grid = np.stack(((x + 0.5) * 2 / w - 1, (y + 0.5) * 2 / h - 1), -1)
            xy = project_grid(grid, metadata["crop_hw"], metadata["inverse"])
            outside = source_outside(xy, source.shape[:2])
            rgb = source.astype(np.float32) / 255
            border = cv2.BORDER_REPLICATE if fill == "replicate" else cv2.BORDER_CONSTANT
            image = remap(rgb, xy[..., 0], xy[..., 1], border)
            if fill != "replicate":
                image = np.where(outside[..., None], float(fill == "white"), image)
            image = np.rint(image.clip(0, 1) * 255).astype(np.uint8)
            results.append({"images": image, "crop_metadata": metadata})
        return results


__all__ = ["CZURDocImageProcessor"]
