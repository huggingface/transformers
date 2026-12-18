# Copyright 2026 The CZUR contributors.
# Includes Apache-2.0 code and AGPL-3.0-only detector code.
# The YOLO detector sections retain their AGPL-3.0-only license.
# See LICENSE and LICENSES/README.md for provenance and terms.
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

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


class CZURDocImageProcessor(BaseImageProcessor):
    """RGB input -> perspective crop -> 512x512 RGB float model input.

    Supply ``document_corners`` in source pixels, one (4,2) array per image.
    Automatic corner detection is orchestrated by :meth:`CZURDocModel.predict`.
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

    @torch.inference_mode()
    def preprocess(
        self,
        images,
        document_corners=None,
        crop=True,
        on_no_document="keep",
        return_tensors="pt",
        **kwargs,
    ):
        if on_no_document not in ("keep", "error"):
            raise ValueError("on_no_document must be keep or error")
        if crop and document_corners is None:
            raise ValueError("Cropping requires document_corners; use crop=False to skip")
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
                corners = document_corners[i]
                if corners is None:
                    if on_no_document == "error":
                        raise ValueError("No reliable document corners")
                    status = "no_detection_full_image"
                else:
                    corners = np.asarray(corners, np.float32)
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
