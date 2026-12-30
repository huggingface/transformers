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


def router_z_loss_func(router_logits: torch.Tensor) -> float:
    r"""
    Compute the router z-loss implemented in PyTorch.

    The router z-loss was introduced in [Designing Effective Sparse Expert Models](https://huggingface.co/papers/2202.08906).
    It encourages router logits to remain small in an effort to improve stability.

    Args:
        router_logits (`float`):
            Input logits of shape [batch_size, sequence_length, num_experts]

    Returns:
        Scalar router z-loss.
    """
    num_groups, tokens_per_group, _ = router_logits.shape
    log_z = torch.logsumexp(router_logits, dim=-1)
    z_loss = log_z**2
    return torch.sum(z_loss) / (num_groups * tokens_per_group)


def switch_load_balancing_loss_func(router_probs: torch.Tensor, expert_indices: torch.Tensor) -> float:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.

    Args:
        router_probs (`torch.Tensor`):
            Probability assigned to each expert per token. Shape: [batch_size, sequence_length, num_experts].
        expert_indices (`torch.Tensor`):
            Indices tensor of shape [batch_size, sequence_length] identifying the selected expert for a given token.

    Returns:
        The auxiliary loss.
    """
    num_experts = router_probs.shape[-1]

    # cast the expert indices to int64, otherwise one-hot encoding will fail
    if expert_indices.dtype != torch.int64:
        expert_indices = expert_indices.to(torch.int64)

    if len(expert_indices.shape) == 2:
        expert_indices = expert_indices.unsqueeze(2)

    expert_mask = torch.nn.functional.one_hot(expert_indices, num_experts)

    # For a given token, determine if it was routed to a given expert.
    expert_mask = torch.max(expert_mask, axis=-2).values

    # cast to float32 otherwise mean will fail
    expert_mask = expert_mask.to(torch.float32)
    tokens_per_group_and_expert = torch.mean(expert_mask, axis=-2)

    router_prob_per_group_and_expert = torch.mean(router_probs, axis=-2)
    return torch.mean(tokens_per_group_and_expert * router_prob_per_group_and_expert) * (num_experts**2)


def SwitchTransformersForConditionalGenerationLoss(
    logits,
    labels,
    vocab_size,
    encoder_router_logits=None,
    decoder_router_logits=None,
    encoder_sparse_step=0,
    decoder_sparse_step=0,
    router_z_loss_coef=1.0,
    router_aux_loss_coef=1.0,
    num_items_in_batch=None,
    ignore_index=-100,
    **kwargs,
):
    # Import here because loss_utils also registers the model-specific losses.
    from .loss_utils import fixed_cross_entropy, loss_share

    encoder_z_loss = None
    encoder_aux_loss = None
    decoder_z_loss = None
    decoder_aux_loss = None
    aux_loss = None
    if encoder_router_logits is not None or decoder_router_logits is not None:
        if encoder_sparse_step > 1:
            encoder_logits = torch.cat(encoder_router_logits, dim=1)
            encoder_z_loss = router_z_loss_func(encoder_logits)
            encoder_aux_loss = switch_load_balancing_loss_func(
                F.softmax(encoder_logits, dim=-1), encoder_logits.argmax(dim=-1)
            )
        else:
            encoder_z_loss = 0
            encoder_aux_loss = 0
        if decoder_sparse_step > 1:
            decoder_logits = torch.cat(decoder_router_logits, dim=1)
            decoder_z_loss = router_z_loss_func(decoder_logits)
            decoder_aux_loss = switch_load_balancing_loss_func(
                F.softmax(decoder_logits, dim=-1), decoder_logits.argmax(dim=-1)
            )
        else:
            decoder_z_loss = 0
            decoder_aux_loss = 0
        aux_loss = router_z_loss_coef * (encoder_z_loss + decoder_z_loss)
        aux_loss = aux_loss + router_aux_loss_coef * (encoder_aux_loss + decoder_aux_loss)
    loss = None
    if labels is not None:
        # Preserve the model's original cross-entropy dtype.
        loss = fixed_cross_entropy(
            logits.view(-1, vocab_size),
            labels.to(logits.device).view(-1),
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            **kwargs,
        )
        if aux_loss is not None:
            loss = loss + loss_share(
                torch.as_tensor(aux_loss, device=loss.device), labels, num_items_in_batch, ignore_index
            )
    return loss, encoder_z_loss, encoder_aux_loss, decoder_z_loss, decoder_aux_loss
