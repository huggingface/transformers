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

import torch
import torch.nn.functional as F


def quantile_pinball_loss(preds: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
    """Elementwise scaled pinball loss: `2 * |target - preds| * |1[target <= preds] - quantiles|`."""
    return 2.0 * torch.abs((target - preds) * ((target <= preds).float() - quantiles.to(preds)))


def masked_aggregates(values: torch.Tensor, mask: torch.Tensor, use_arcsinh: bool) -> torch.Tensor:
    """Compute mean, max, and min over each mask in `mask` `(B, K, H)` on normalized `values` `(B, C, H)`."""
    values = torch.nan_to_num(values)[:, None]
    active = mask[:, :, None] > 0
    has_any = active.any(-1)

    linear_values = torch.sinh(values.clamp(-80, 80)) if use_arcsinh else values
    mean = torch.where(active, linear_values, 0.0).sum(-1) / active.sum(-1).clamp_min(1)
    mean = torch.arcsinh(mean) if use_arcsinh else mean

    largest = torch.where(has_any, torch.where(active, values, -torch.inf).amax(-1), 0.0)
    smallest = torch.where(has_any, torch.where(active, values, torch.inf).amin(-1), 0.0)
    return torch.stack([mean, largest, smallest], dim=-2)


def Chronos3ForPredictionLoss(
    quantile_preds: torch.Tensor,
    future_values: torch.Tensor,
    quantiles: torch.Tensor,
    covariates_mask: torch.Tensor,
    instance_norm: torch.nn.Module,
    loc_scale: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    future_observed_mask: torch.Tensor | None = None,
    agg_preds: torch.Tensor | None = None,
    agg_mask: torch.Tensor | None = None,
    use_arcsinh: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Chronos-3 normalized quantile (pinball) loss plus optional aggregation head loss."""
    device = quantile_preds.device
    target, _ = instance_norm(future_values, loc_scale=loc_scale)
    target = target.unsqueeze(1).to(device)
    target_mask = (
        future_observed_mask.unsqueeze(1).to(device) if future_observed_mask is not None else ~torch.isnan(target)
    ).float()
    target = torch.where(target_mask > 0.0, target, 0.0)

    horizon = quantile_preds.shape[-1]
    pad = horizon - target.shape[-1]
    target = F.pad(target, (0, pad))
    target_mask = F.pad(target_mask, (0, pad))

    q_loss = quantile_pinball_loss(quantile_preds, target, quantiles.view(1, -1, 1))
    loss_mask = target_mask * (1.0 - covariates_mask.reshape(covariates_mask.shape[0], 1, -1))
    loss = (q_loss * loss_mask).mean(dim=-1).sum(dim=-1).mean()

    if agg_preds is not None and agg_mask is not None:
        raw_target = future_values.to(device=device, dtype=torch.float32)
        raw_target = F.pad(raw_target, (0, horizon - raw_target.shape[-1]), value=torch.nan)
        if future_observed_mask is not None:
            obs_mask = F.pad(future_observed_mask.to(device) > 0, (0, horizon - future_observed_mask.shape[-1]))
            raw_target = torch.where(obs_mask, raw_target, torch.nan)
        agg_mask = agg_mask * ~torch.isnan(raw_target)[:, None]
        num_steps = agg_mask.sum(-1)
        norm_target, _ = instance_norm(raw_target, loc_scale=loc_scale)
        agg_targets = masked_aggregates(norm_target[:, None], agg_mask, use_arcsinh)
        agg_q_loss = quantile_pinball_loss(agg_preds, agg_targets, quantiles).sum(-1).mean(-1)
        aggregated = num_steps > 0
        agg_loss = torch.where(aggregated, agg_q_loss, 0.0).sum() / aggregated.sum().clamp_min(1)
        loss = loss + agg_loss

    return loss
