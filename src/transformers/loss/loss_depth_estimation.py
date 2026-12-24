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

import torch
from torch import nn


def ForDepthEstimationLoss(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    min_depth: float = 0.0,
    max_depth: float | None = None,
    silog_lambda: float = 0.5,
    eps: float = 1e-8,
    **kwargs,
) -> torch.Tensor:
    r"""
    Square root of the scale-invariant log (SiLog) loss from [Eigen et al., 2014](https://huggingface.co/papers/1406.2283):

    $$L = \sqrt{\frac{1}{n} \sum_{i} d_{i}^{2} - \frac{\lambda}{n^{2}} \left(\sum_{i} d_{i}\right)^{2}}$$

    where $d_{i} = \log y_{i} - \log y_{i}^{*}$ is the log difference between the predicted depth $y_{i}$ and the
    ground truth depth $y_{i}^{*}$ of the $i$-th of the $n$ valid pixels.

    Args:
        predictions (`torch.Tensor` of shape `(batch_size, height, width)`):
            Predicted depth.
        labels (`torch.Tensor` of shape `(batch_size, label_height, label_width)`):
            Ground truth depth. Only pixels with a finite positive depth in `[min_depth, max_depth]` contribute to the
            loss. The loss is zero if there are no such pixels.
        min_depth (`float`, *optional*, defaults to 0.0):
            Minimum valid ground truth depth.
        max_depth (`float`, *optional*):
            Maximum valid ground truth depth.
        silog_lambda (`float`, *optional*, defaults to 0.5):
            The weight $\lambda$ of the subtracted squared mean of the log differences. `1.0` makes the loss fully
            scale-invariant, `0.0` reduces it to the RMSE of the log depths.
        eps (`float`, *optional*, defaults to 1e-8):
            Lower bound for the predicted depth before taking the log, so that zero predictions keep the loss finite.

    Returns:
        `torch.Tensor`: Scalar loss.
    """
    # loss is always in fp32
    predictions = predictions.float()
    labels = labels.to(device=predictions.device, dtype=torch.float32)

    predictions = nn.functional.interpolate(
        predictions[:, None], size=labels.shape[-2:], mode="bilinear", align_corners=True
    )[:, 0]

    valid_mask = torch.isfinite(labels) & (labels > 0) & (labels >= min_depth)
    if max_depth is not None:
        valid_mask &= labels <= max_depth

    diff_log = torch.log(labels.where(valid_mask, 1.0)) - torch.log(predictions.clamp(min=eps).where(valid_mask, 1.0))
    num_valid = valid_mask.sum().clamp(min=1)
    mean = diff_log.sum() / num_valid
    variance = (diff_log - mean).square().where(valid_mask, 0.0).sum() / num_valid
    loss = variance + (1 - silog_lambda) * mean.square()

    # guard against the infinite gradient of sqrt at zero, e.g. for an empty valid mask
    is_zero = loss == 0
    return loss.masked_fill(is_zero, 1.0).sqrt().masked_fill(is_zero, 0.0)


def normalize_affine(
    values: torch.Tensor, valid_mask: torch.Tensor, num_valid: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Normalize each flattened depth map to zero median and unit mean absolute deviation over valid pixels."""
    has_valid = num_valid > 0

    # guard empty rows before sorting so invalid inf values are never gathered
    masked_values = values.where(valid_mask, float("inf")).where(has_valid[:, None], 0.0)
    sorted_values = masked_values.sort(dim=-1).values
    median_indices = ((num_valid - 1) // 2).clamp(min=0)
    translation = sorted_values.gather(dim=-1, index=median_indices[:, None]).where(has_valid[:, None], 0.0)

    abs_diff = (values - translation).abs().where(valid_mask, 0.0)
    scale = abs_diff.sum(dim=-1, keepdim=True) / num_valid.clamp(min=1)[:, None]
    scale = scale.where(scale > eps, 1.0)

    return (values - translation) / scale


def trimmed_mae_loss(
    residual: torch.Tensor, valid_mask: torch.Tensor, num_valid: torch.Tensor, trim_fraction: float = 0.1
) -> torch.Tensor:
    """Compute per-image trimmed MAE over valid pixels, excluding the largest `trim_fraction` of errors."""
    has_valid = num_valid > 0
    errors = residual.abs().where(valid_mask, float("inf")).where(has_valid[:, None], 0.0)
    sorted_errors = errors.sort(dim=-1).values
    keep_counts = ((1.0 - trim_fraction) * num_valid).long().clamp(min=1)
    ranks = torch.arange(sorted_errors.shape[-1], device=residual.device)
    keep_mask = (ranks[None, :] < keep_counts[:, None]) & has_valid[:, None]
    return sorted_errors.where(keep_mask, 0.0).sum(dim=-1) / keep_counts


def gradient_matching_loss(residual: torch.Tensor, valid_mask: torch.Tensor, num_scales: int = 4) -> torch.Tensor:
    """Compute per-image multi-scale L1 spatial gradient matching loss over valid pixels."""
    loss = residual.new_zeros(residual.shape[0])
    for scale_idx in range(num_scales):
        step = 2**scale_idx
        scaled_residual = residual[:, ::step, ::step]
        scaled_mask = valid_mask[:, ::step, ::step]
        num_valid = scaled_mask.sum(dim=(-2, -1))

        mask_x = scaled_mask[:, :, 1:] & scaled_mask[:, :, :-1]
        grad_x = (scaled_residual[:, :, 1:] - scaled_residual[:, :, :-1]).abs().where(mask_x, 0.0)

        mask_y = scaled_mask[:, 1:, :] & scaled_mask[:, :-1, :]
        grad_y = (scaled_residual[:, 1:, :] - scaled_residual[:, :-1, :]).abs().where(mask_y, 0.0)

        scale_loss = (grad_x.sum(dim=(-2, -1)) + grad_y.sum(dim=(-2, -1))) / num_valid.clamp(min=1)
        loss = loss + scale_loss.where(num_valid > 0, 0.0)
    return loss


def ForRelativeDepthEstimationLoss(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    gradient_matching_weight: float = 0.5,
    gradient_matching_scales: int = 4,
    trim_fraction: float = 0.1,
    eps: float = 1e-8,
    **kwargs,
) -> torch.Tensor:
    r"""
    Scale- and shift-invariant loss (SSI) with multi-scale gradient matching (GM) from
    [MiDaS](https://huggingface.co/papers/1907.01341) and
    [Depth Anything V2](https://huggingface.co/papers/2406.09414):

    $$L = L_{\text{ssi}} + \alpha L_{\text{gm}}$$

    Each predicted and target disparity map is first normalized per image to zero median and unit mean absolute
    deviation over valid pixels:

    $$\hat{d}_{i} = \frac{d_{i} - t(d)}{s(d)}, \quad t(d) = \operatorname{median}(d), \quad s(d) = \frac{1}{n} \sum_{i} |d_{i} - t(d)|$$

    $L_{\text{ssi}}$ is the trimmed mean absolute error of the aligned residual $R = \hat{d} - \hat{d}^{*}$ after
    dropping the largest `trim_fraction` of pixel errors per image, and $L_{\text{gm}}$ sums the L1 spatial gradient
    differences of $R$ across `gradient_matching_scales` dyadic scales.

    Args:
        predictions (`torch.Tensor` of shape `(batch_size, height, width)`):
            Predicted relative inverse depth (disparity).
        labels (`torch.Tensor` of shape `(batch_size, label_height, label_width)`):
            Ground truth relative inverse depth (disparity). Only finite positive pixels contribute to the loss. The
            loss is zero if there are no such pixels.
        gradient_matching_weight (`float`, *optional*, defaults to 0.5):
            The weight $\alpha$ of the multi-scale gradient matching loss $L_{\text{gm}}$.
        gradient_matching_scales (`int`, *optional*, defaults to 4):
            Number of dyadic scales ($1, 2, 4, \dots$) at which to compute $L_{\text{gm}}$.
        trim_fraction (`float`, *optional*, defaults to 0.1):
            Fraction of valid pixels with the largest absolute errors to exclude per image in $L_{\text{ssi}}$.
            This helps when training on noisy labels.
        eps (`float`, *optional*, defaults to 1e-8):
            Minimum mean absolute deviation scale below which scaling is skipped to avoid division by zero.

    Returns:
        `torch.Tensor`: Scalar loss.
    """
    # loss is always in fp32
    predictions = predictions.float()
    labels = labels.to(device=predictions.device, dtype=torch.float32)

    predictions = nn.functional.interpolate(
        predictions[:, None], size=labels.shape[-2:], mode="bilinear", align_corners=True
    )[:, 0]

    valid_mask = (labels > 0) & torch.isfinite(labels)
    labels = labels.where(valid_mask, 0.0)

    batch_size, height, width = labels.shape
    flat_valid = valid_mask.reshape(batch_size, -1)
    num_valid = flat_valid.sum(dim=-1)
    has_valid = num_valid > 0

    # Scale- and shift-invariant normalization
    norm_predictions = normalize_affine(
        predictions.reshape(batch_size, -1), valid_mask=flat_valid, num_valid=num_valid, eps=eps
    )
    norm_labels = normalize_affine(labels.reshape(batch_size, -1), valid_mask=flat_valid, num_valid=num_valid, eps=eps)
    residual_flat = norm_predictions - norm_labels

    # Scale- and shift-invariant loss
    loss = trimmed_mae_loss(residual_flat, valid_mask=flat_valid, num_valid=num_valid, trim_fraction=trim_fraction)

    # Multi-scale gradient matching loss
    if gradient_matching_weight > 0 and gradient_matching_scales > 0:
        residual = residual_flat.reshape(batch_size, height, width)
        loss = loss + gradient_matching_weight * gradient_matching_loss(
            residual, valid_mask=valid_mask, num_scales=gradient_matching_scales
        )

    num_valid_images = has_valid.sum()
    return loss.where(has_valid, 0.0).sum() / num_valid_images.clamp(min=1)
