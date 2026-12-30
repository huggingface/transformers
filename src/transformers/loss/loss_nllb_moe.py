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


def NllbMoeForConditionalGenerationLoss(
    logits,
    labels,
    vocab_size,
    encoder_router_logits=None,
    decoder_router_logits=None,
    num_experts=None,
    attention_mask=None,
    decoder_attention_mask=None,
    router_aux_loss_coef=1.0,
    num_items_in_batch=None,
    ignore_index=-100,
    **kwargs,
):
    # Import here because loss_utils also registers the model-specific losses.
    from .loss_utils import fixed_cross_entropy, load_balancing_loss_func, loss_share

    encoder_aux_loss = None
    decoder_aux_loss = None
    aux_loss = None
    if labels is not None and (encoder_router_logits is not None or decoder_router_logits is not None):
        encoder_aux_loss = load_balancing_loss_func(
            encoder_router_logits, num_experts, top_k=2, attention_mask=attention_mask
        )
        decoder_aux_loss = load_balancing_loss_func(
            decoder_router_logits, num_experts, top_k=2, attention_mask=decoder_attention_mask
        )
        aux_loss = encoder_aux_loss + decoder_aux_loss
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
            loss = loss + router_aux_loss_coef * loss_share(
                torch.as_tensor(aux_loss, device=loss.device), labels, num_items_in_batch, ignore_index
            )
    return loss, encoder_aux_loss, decoder_aux_loss
