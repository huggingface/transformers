# Copyright 2025 The HuggingFace Team. All rights reserved.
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
import torch.nn as nn
import torch.nn.functional as F

from ..utils import is_vision_available
from .loss_for_object_detection import box_iou
from .loss_rt_detr import RTDetrLoss, _predicted_box_corners, _set_aux_loss


if is_vision_available():
    from transformers.image_transforms import center_to_corners_format


def _build_auxiliary_outputs_with_corners(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    predicted_corners: torch.Tensor,
    reference_points: torch.Tensor,
    teacher_corners: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
) -> list[dict[str, torch.Tensor | None]]:
    # The initial box prediction precedes the decoder layers and has no corner distribution.
    first_layer = 1 if logits.shape[0] == predicted_corners.shape[0] + 1 else 0
    auxiliary_outputs = [
        {
            "logits": layer_logits,
            "pred_boxes": layer_boxes,
            "pred_corners": layer_corners,
            "ref_points": layer_reference_points,
            "teacher_corners": teacher_corners,
            "teacher_logits": teacher_logits,
        }
        for layer_logits, layer_boxes, layer_corners, layer_reference_points in zip(
            logits[first_layer:], boxes[first_layer:], predicted_corners, reference_points, strict=True
        )
    ]
    auxiliary_outputs.extend(_set_aux_loss(logits[:first_layer], boxes[:first_layer]))
    return auxiliary_outputs


def _build_auxiliary_loss_inputs(
    logits, boxes, predicted_corners, reference_points, encoder_logits, encoder_boxes, denoising_meta_values
):
    inputs = {}
    if denoising_meta_values is not None:
        split_sizes = denoising_meta_values["dn_num_split"]
        denoising_logits, logits = logits.split(split_sizes, dim=2)
        denoising_boxes, boxes = boxes.split(split_sizes, dim=2)
        denoising_corners, predicted_corners = predicted_corners.split(split_sizes, dim=2)
        denoising_references, reference_points = reference_points.split(split_sizes, dim=2)
        inputs["denoising_auxiliary_outputs"] = _build_auxiliary_outputs_with_corners(
            denoising_logits.transpose(0, 1),
            denoising_boxes.transpose(0, 1),
            denoising_corners.transpose(0, 1),
            denoising_references.transpose(0, 1),
            denoising_corners[:, -1],
            denoising_logits[:, -1],
        )
        inputs["denoising_meta_values"] = denoising_meta_values

    # The final normal prediction already contributes to the main loss.
    auxiliary_outputs = _build_auxiliary_outputs_with_corners(
        logits[:, :-1].transpose(0, 1),
        boxes[:, :-1].transpose(0, 1),
        predicted_corners[:, :-1].transpose(0, 1),
        reference_points[:, :-1].transpose(0, 1),
        predicted_corners[:, -1],
        logits[:, -1],
    )
    auxiliary_outputs.append({"logits": encoder_logits, "pred_boxes": encoder_boxes})
    inputs["auxiliary_outputs"] = auxiliary_outputs
    return inputs


def weighting_function(max_num_bins: int, up: torch.Tensor, reg_scale: int) -> torch.Tensor:
    """
    Generates the non-uniform Weighting Function W(n) for bounding box regression.

    Args:
        max_num_bins (int): Max number of the discrete bins.
        up (Tensor): Controls upper bounds of the sequence,
                     where maximum offset is ±up * H / W.
        reg_scale (float): Controls the curvature of the Weighting Function.
                           Larger values result in flatter weights near the central axis W(max_num_bins/2)=0
                           and steeper weights at both ends.
    Returns:
        Tensor: Sequence of Weighting Function.
    """
    upper_bound1 = abs(up[0]) * abs(reg_scale)
    upper_bound2 = abs(up[0]) * abs(reg_scale) * 2
    step = (upper_bound1 + 1) ** (2 / (max_num_bins - 2))
    left_values = [-((step) ** i) + 1 for i in range(max_num_bins // 2 - 1, 0, -1)]
    right_values = [(step) ** i - 1 for i in range(1, max_num_bins // 2)]
    values = [-upper_bound2] + left_values + [torch.zeros_like(up[0][None])] + right_values + [upper_bound2]
    values = [v if v.dim() > 0 else v.unsqueeze(0) for v in values]
    values = torch.cat(values, 0)
    return values


def translate_gt(gt: torch.Tensor, max_num_bins: int, reg_scale: int, up: torch.Tensor):
    """
    Decodes bounding box ground truth (GT) values into distribution-based GT representations.

    This function maps continuous GT values into discrete distribution bins, which can be used
    for regression tasks in object detection models. It calculates the indices of the closest
    bins to each GT value and assigns interpolation weights to these bins based on their proximity
    to the GT value.

    Args:
        gt (Tensor): Ground truth bounding box values, shape (N, ).
        max_num_bins (int): Maximum number of discrete bins for the distribution.
        reg_scale (float): Controls the curvature of the Weighting Function.
        up (Tensor): Controls the upper bounds of the Weighting Function.

    Returns:
        tuple[Tensor, Tensor, Tensor]:
            - indices (Tensor): Index of the left bin closest to each GT value, shape (N, ).
            - weight_right (Tensor): Weight assigned to the right bin, shape (N, ).
            - weight_left (Tensor): Weight assigned to the left bin, shape (N, ).
    """
    gt = gt.reshape(-1)
    function_values = weighting_function(max_num_bins, up, reg_scale)

    # Find the closest left-side indices for each value
    diffs = function_values.unsqueeze(0) - gt.unsqueeze(1)
    mask = diffs <= 0
    closest_left_indices = torch.sum(mask, dim=1) - 1

    # Calculate the weights for the interpolation
    indices = closest_left_indices.float()

    weight_right = torch.zeros_like(indices)
    weight_left = torch.zeros_like(indices)

    valid_idx_mask = (indices >= 0) & (indices < max_num_bins)
    valid_indices = indices[valid_idx_mask].long()

    # Obtain distances
    left_values = function_values[valid_indices]
    right_values = function_values[valid_indices + 1]

    left_diffs = torch.abs(gt[valid_idx_mask] - left_values)
    right_diffs = torch.abs(right_values - gt[valid_idx_mask])

    # Valid weights
    weight_right[valid_idx_mask] = left_diffs / (left_diffs + right_diffs)
    weight_left[valid_idx_mask] = 1.0 - weight_right[valid_idx_mask]

    # Invalid weights (out of range)
    invalid_idx_mask_neg = indices < 0
    weight_right[invalid_idx_mask_neg] = 0.0
    weight_left[invalid_idx_mask_neg] = 1.0
    indices[invalid_idx_mask_neg] = 0.0

    invalid_idx_mask_pos = indices >= max_num_bins
    weight_right[invalid_idx_mask_pos] = 1.0
    weight_left[invalid_idx_mask_pos] = 0.0
    indices[invalid_idx_mask_pos] = max_num_bins - 0.1

    return indices, weight_right, weight_left


def bbox2distance(points, bbox, max_num_bins, reg_scale, up, eps=0.1):
    """
    Converts bounding box coordinates to distances from a reference point.

    Args:
        points (Tensor): (n, 4) [x, y, w, h], where (x, y) is the center.
        bbox (Tensor): (n, 4) bounding boxes in "xyxy" format.
        max_num_bins (float): Maximum bin value.
        reg_scale (float): Controlling curvature of W(n).
        up (Tensor): Controlling upper bounds of W(n).
        eps (float): Small value to ensure target < max_num_bins.

    Returns:
        Tensor: Decoded distances.
    """

    reg_scale = abs(reg_scale)
    left = (points[:, 0] - bbox[:, 0]) / (points[..., 2] / reg_scale + 1e-16) - 0.5 * reg_scale
    top = (points[:, 1] - bbox[:, 1]) / (points[..., 3] / reg_scale + 1e-16) - 0.5 * reg_scale
    right = (bbox[:, 2] - points[:, 0]) / (points[..., 2] / reg_scale + 1e-16) - 0.5 * reg_scale
    bottom = (bbox[:, 3] - points[:, 1]) / (points[..., 3] / reg_scale + 1e-16) - 0.5 * reg_scale
    four_lens = torch.stack([left, top, right, bottom], -1)
    four_lens, weight_right, weight_left = translate_gt(four_lens, max_num_bins, reg_scale, up)
    if max_num_bins is not None:
        four_lens = four_lens.clamp(min=0, max=max_num_bins - eps)
    return four_lens.reshape(-1).detach(), weight_right.detach(), weight_left.detach()


class DFineLoss(RTDetrLoss):
    """
    This class computes the losses for D-FINE. The process happens in two steps: 1) we compute hungarian assignment
    between ground truth boxes and the outputs of the model 2) we supervise each pair of matched ground-truth /
    prediction (supervise class and box).

    Args:
        config (`DFineConfig`):
            Configuration object holding the matcher settings, loss weights and class counts.
    """

    def __init__(self, config):
        super().__init__(config)

        self.max_num_bins = config.max_num_bins
        self.weight_dict["loss_fgl"] = config.weight_loss_fgl
        self.weight_dict["loss_ddf"] = config.weight_loss_ddf
        self.losses.append("local")
        self.use_dense_one_to_one = True
        self.share_distillation_weights = True
        self.reg_scale = config.reg_scale
        self.up = nn.Parameter(torch.tensor([config.up]), requires_grad=False)

    def unimodal_distribution_focal_loss(
        self, pred, label, weight_right, weight_left, weight=None, reduction="sum", avg_factor=None
    ):
        dis_left = label.long()
        dis_right = dis_left + 1

        loss = F.cross_entropy(pred, dis_left, reduction="none") * weight_left.reshape(-1) + F.cross_entropy(
            pred, dis_right, reduction="none"
        ) * weight_right.reshape(-1)

        if weight is not None:
            weight = weight.float()
            loss = loss * weight

        if avg_factor is not None:
            loss = loss.sum() / avg_factor
        elif reduction == "mean":
            loss = loss.mean()
        elif reduction == "sum":
            loss = loss.sum()

        return loss

    def loss_local(self, outputs, targets, indices, num_boxes, T=5, distillation_weights=None):
        """Compute Fine-Grained Localization (FGL) Loss
        and Decoupled Distillation Focal (DDF) Loss."""

        losses = {}
        if "pred_corners" in outputs:
            idx = self._get_source_permutation_idx(indices)
            target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

            pred_corners = outputs["pred_corners"][idx].reshape(-1, (self.max_num_bins + 1))
            ref_points = outputs["ref_points"][idx].detach()
            with torch.no_grad():
                target_corners, weight_right, weight_left = bbox2distance(
                    ref_points,
                    center_to_corners_format(target_boxes),
                    self.max_num_bins,
                    self.reg_scale,
                    self.up,
                )

            ious = torch.diag(
                box_iou(_predicted_box_corners(outputs["pred_boxes"][idx]), center_to_corners_format(target_boxes))[0]
            )
            weight_targets = ious.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach()

            losses["loss_fgl"] = self.unimodal_distribution_focal_loss(
                pred_corners,
                target_corners,
                weight_right,
                weight_left,
                weight_targets,
                avg_factor=num_boxes,
            )

            if outputs.get("teacher_corners") is None:
                return losses

            pred_corners = outputs["pred_corners"].reshape(-1, (self.max_num_bins + 1))
            target_corners = outputs["teacher_corners"].reshape(-1, (self.max_num_bins + 1))
            if torch.equal(pred_corners, target_corners):
                losses["loss_ddf"] = pred_corners.sum(dtype=torch.float32) * 0
            else:
                weight_targets_local = outputs["teacher_logits"].sigmoid().max(dim=-1)[0]
                mask = torch.zeros_like(weight_targets_local, dtype=torch.bool)
                mask[idx] = True
                mask = mask.unsqueeze(-1).repeat(1, 1, 4).reshape(-1)

                weight_targets_local[idx] = ious.reshape_as(weight_targets_local[idx]).to(weight_targets_local.dtype)
                weight_targets_local = weight_targets_local.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach()

                loss_match_local = (
                    weight_targets_local
                    * (T**2)
                    * (
                        nn.KLDivLoss(reduction="none")(
                            F.log_softmax(pred_corners / T, dim=1),
                            F.softmax(target_corners.detach() / T, dim=1),
                        )
                    ).sum(-1)
                )

                if distillation_weights is None:
                    batch_scale = 1 / outputs["pred_boxes"].shape[0]
                    positive_weight = (mask.sum() * batch_scale).sqrt()
                    negative_weight = ((~mask).sum() * batch_scale).sqrt()
                else:
                    positive_weight, negative_weight = distillation_weights

                positive_loss = loss_match_local[mask].mean() if mask.any() else 0
                negative_loss = loss_match_local[~mask].mean() if (~mask).any() else 0
                losses["loss_ddf"] = (positive_loss * positive_weight + negative_loss * negative_weight) / (
                    positive_weight + negative_weight
                )

        return losses

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        if loss == "local":
            return self.loss_local(outputs, targets, indices, num_boxes, **kwargs)
        return super().get_loss(loss, outputs, targets, indices, num_boxes)

    @staticmethod
    def _get_dense_o2o_indices(layer_indices):
        """For each query matched in any layer, keep its most frequently matched target."""
        results = []
        for image_indices in zip(*layer_indices):
            pairs = torch.cat([torch.stack(indices, dim=1) for indices in image_indices])
            unique_pairs, counts = torch.unique(pairs, return_counts=True, dim=0)
            targets_by_query = {}
            for query, target in unique_pairs[counts.argsort(descending=True, stable=True)].tolist():
                targets_by_query.setdefault(query, target)
            results.append(
                (pairs.new_tensor(list(targets_by_query)), pairs.new_tensor(list(targets_by_query.values())))
            )
        return results

    def forward(self, outputs, targets):
        if not self.use_dense_one_to_one:
            return super().forward(outputs, targets)

        layers = [outputs, *outputs.get("auxiliary_outputs", [])]
        layer_indices = [self.matcher(layer, targets) for layer in layers]
        localization_indices = self._get_dense_o2o_indices(layer_indices)
        num_matches = sum(len(queries) for queries, _ in localization_indices)
        num_boxes = max(sum(len(target["class_labels"]) for target in targets), 1)

        distillation_weights = None
        if self.share_distillation_weights:
            # Denoising uses the positive/negative balance of the normal queries.
            batch_size, num_queries = outputs["logits"].shape[:2]
            distillation_weights = (num_matches**0.5, (batch_size * num_queries - num_matches) ** 0.5)

        losses = {}
        for i, (layer, indices) in enumerate(zip(layers, layer_indices)):
            suffix = f"_aux_{i - 1}" if i else ""
            for loss in self.losses:
                use_union = loss in ("boxes", "local")
                layer_losses = self.get_loss(
                    loss,
                    layer,
                    targets,
                    localization_indices if use_union else indices,
                    max(num_matches, 1) if use_union else num_boxes,
                    distillation_weights=distillation_weights,
                )
                losses.update(
                    {
                        key + suffix: value * self.weight_dict[key]
                        for key, value in layer_losses.items()
                        if key in self.weight_dict
                    }
                )

        denoising_outputs = outputs.get("denoising_auxiliary_outputs", outputs.get("dn_auxiliary_outputs"))
        if denoising_outputs is not None:
            if "denoising_meta_values" not in outputs:
                raise ValueError("Denoising outputs require denoising_meta_values.")
            denoising_meta_values = outputs["denoising_meta_values"]
            denoising_indices = self.get_cdn_matched_indices(denoising_meta_values, targets)
            denoising_num_boxes = num_boxes * denoising_meta_values["dn_num_group"]
            for i, layer in enumerate(denoising_outputs):
                for loss in self.losses:
                    layer_losses = self.get_loss(
                        loss,
                        layer,
                        targets,
                        denoising_indices,
                        denoising_num_boxes,
                        distillation_weights=distillation_weights,
                    )
                    losses.update(
                        {
                            f"{key}_dn_{i}": value * self.weight_dict[key]
                            for key, value in layer_losses.items()
                            if key in self.weight_dict
                        }
                    )
        return losses


def DFineForObjectDetectionLoss(
    logits,
    labels,
    device,
    pred_boxes,
    config,
    outputs_class=None,
    outputs_coord=None,
    enc_topk_logits=None,
    enc_topk_bboxes=None,
    denoising_meta_values=None,
    predicted_corners=None,
    initial_reference_points=None,
    **kwargs,
):
    criterion = DFineLoss(config)
    criterion.to(device)
    num_denoising = denoising_meta_values["dn_num_split"][0] if denoising_meta_values is not None else 0
    outputs_loss = {
        "logits": logits[:, num_denoising:],
        "pred_boxes": pred_boxes[:, num_denoising:],
        "pred_corners": predicted_corners[:, -1, num_denoising:],
        "ref_points": initial_reference_points[:, -1, num_denoising:],
    }
    if config.auxiliary_loss:
        outputs_loss.update(
            _build_auxiliary_loss_inputs(
                outputs_class,
                outputs_coord,
                predicted_corners,
                initial_reference_points,
                enc_topk_logits,
                enc_topk_bboxes,
                denoising_meta_values,
            )
        )

    loss_dict = criterion(outputs_loss, labels)

    loss = sum(loss_dict.values())
    return loss, loss_dict, outputs_loss.get("auxiliary_outputs")
