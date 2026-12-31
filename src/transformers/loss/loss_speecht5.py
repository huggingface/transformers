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

"""SpeechT5 spectrogram and guided attention losses."""

import torch
from torch import nn
from torch.nn import functional as F


def count_speecht5_labels(labels, config, attention_mask=None, input_ids=None, **kwargs):
    """Count mel values, stop tokens and attention pairs separately, as each loss has its own mean."""
    valid = labels.ne(-100)
    frames = valid[:, :, 0]
    counts = [valid.sum(), frames.sum()]
    if config.use_guided_attention_loss:
        steps = frames[:, config.reduction_factor - 1 :: config.reduction_factor].sum(-1)
        lengths = attention_mask.eq(1).sum(-1) if attention_mask is not None else input_ids.shape[1]
        counts.append((steps * lengths).sum())
    return torch.stack(counts)


class SpeechT5GuidedMultiheadAttentionLoss(nn.Module):
    """
    Guided attention loss from the paper [Efficiently Trainable Text-to-Speech System Based on Deep Convolutional
    Networks with Guided Attention](https://huggingface.co/papers/1710.08969), adapted for multi-head attention.
    """

    def __init__(self, config):
        super().__init__()
        self.sigma = config.guided_attention_loss_sigma
        self.scale = config.guided_attention_loss_scale

    def forward(
        self, attentions: torch.Tensor, input_masks: torch.BoolTensor, output_masks: torch.BoolTensor, num_pairs=None
    ) -> torch.Tensor:
        """
        Compute the attention loss.

        Args:
            attentions (`torch.Tensor` of shape `(batch_size, layers * heads, output_sequence_length, input_sequence_length)`):
                Batch of multi-head attention weights
            input_masks (`torch.BoolTensor` of shape `(batch_size, input_sequence_length)`):
                Input attention mask as booleans.
            output_masks (`torch.BoolTensor` of shape `(batch_size, output_sequence_length)`):
                Target attention mask as booleans.

        Returns:
            `torch.Tensor` with the loss value
        """
        guided_attn_masks = self._make_guided_attention_masks(input_masks, output_masks, attentions.device)
        masks = output_masks.unsqueeze(-1) & input_masks.unsqueeze(-2)
        masks = masks.to(attentions.device).unsqueeze(1)

        losses = guided_attn_masks * attentions
        values = losses.masked_select(masks)
        loss = values.mean() if num_pairs is None else values.float().sum() / (num_pairs * attentions.shape[1])
        return self.scale * loss

    def _make_guided_attention_masks(self, input_masks, output_masks, device):
        input_lengths = input_masks.sum(-1)
        output_lengths = output_masks.sum(-1)

        guided_attn_masks = torch.zeros((len(input_masks), output_masks.shape[1], input_masks.shape[1]), device=device)

        for idx, (ilen, olen) in enumerate(zip(input_lengths, output_lengths)):
            guided_attn_masks[idx, :olen, :ilen] = self._make_guided_attention_mask(ilen, olen, self.sigma, device)

        return guided_attn_masks.unsqueeze(1)

    @staticmethod
    def _make_guided_attention_mask(input_length, output_length, sigma, device):
        grid_y, grid_x = torch.meshgrid(
            torch.arange(input_length, device=device),
            torch.arange(output_length, device=device),
            indexing="xy",
        )
        grid_x = grid_x.float() / output_length
        grid_y = grid_y.float() / input_length
        return 1.0 - torch.exp(-((grid_y - grid_x) ** 2) / (2 * (sigma**2)))


def SpeechT5ForTextToSpeechLoss(
    attention_mask,
    outputs_before_postnet,
    outputs_after_postnet,
    logits,
    labels,
    cross_attentions,
    config,
    num_items_in_batch=None,
    **kwargs,
):
    valid = labels.ne(-100)
    frames = valid[:, :, 0]
    labels = labels.masked_select(valid)
    before = outputs_before_postnet.masked_select(valid)
    after = outputs_after_postnet.masked_select(valid)
    logits = logits.masked_select(frames)
    stop_labels = F.pad(~frames[:, 1:], (0, 1), value=True).masked_select(frames).float()

    reduction = "mean" if num_items_in_batch is None else "sum"
    if num_items_in_batch is not None:
        counts = torch.as_tensor(num_items_in_batch, device=logits.device).reshape(-1)
        if counts.numel() != (3 if config.use_guided_attention_loss else 2):
            raise ValueError(
                "SpeechT5 needs separate counts for mel values, stop tokens and, when enabled, guided attention pairs. "
                "Use count_speecht5_labels to compute num_items_in_batch."
            )
        before, after, logits = before.float(), after.float(), logits.float()
    l1 = F.l1_loss(after, labels, reduction=reduction) + F.l1_loss(before, labels, reduction=reduction)
    bce = F.binary_cross_entropy_with_logits(
        logits, stop_labels, pos_weight=logits.new_tensor(5.0), reduction=reduction
    )
    if num_items_in_batch is not None:
        l1 = l1 / counts[0]
        bce = bce / counts[1]
    loss = l1 + bce

    if config.use_guided_attention_loss:
        attentions = torch.cat([x[:, : config.guided_attention_loss_num_heads] for x in cross_attentions], dim=1)
        output_mask = frames[:, config.reduction_factor - 1 :: config.reduction_factor]
        num_pairs = counts[2] if num_items_in_batch is not None else None
        loss += SpeechT5GuidedMultiheadAttentionLoss(config)(attentions, attention_mask.eq(1), output_mask, num_pairs)
    return loss
