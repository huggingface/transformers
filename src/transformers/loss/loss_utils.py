# Copyright 2024 The HuggingFace Team. All rights reserved.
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

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .loss_ctc import ForCTCLoss
from .loss_d_fine import DFineForObjectDetectionLoss
from .loss_deformable_detr import DeformableDetrForObjectDetectionLoss, DeformableDetrForSegmentationLoss
from .loss_deimv2 import Deimv2ForObjectDetectionLoss
from .loss_doge import DogeForCausalLMLoss
from .loss_for_object_detection import ForObjectDetectionLoss, ForSegmentationLoss
from .loss_grounding_dino import GroundingDinoForObjectDetectionLoss
from .loss_jev import JevForDecisionLoss
from .loss_lsd import PocketTTSForConditionalGenerationLoss
from .loss_lw_detr import LwDetrForObjectDetectionLoss
from .loss_musicgen import MusicgenForCausalLMLoss, count_musicgen_labels
from .loss_nllb_moe import NllbMoeForConditionalGenerationLoss
from .loss_prophetnet import ProphetNetForCausalLMLoss
from .loss_rf_detr import RfDetrForSegmentationLoss
from .loss_rnnt import ParakeetForRNNTLoss, count_rnnt_labels
from .loss_rt_detr import RTDetrForObjectDetectionLoss
from .loss_speecht5 import SpeechT5ForTextToSpeechLoss, count_speecht5_labels
from .loss_switch_transformers import SwitchTransformersForConditionalGenerationLoss
from .loss_tdt import ParakeetForTDTLoss, count_tdt_labels
from .loss_weathernext2 import WeatherNext2ForWeatherForecastingLoss


def loss_share(
    loss: torch.Tensor,
    target: torch.Tensor,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Returns this batch's share of `loss`, a loss averaged over this batch alone such as the MoE router load balancing
    loss.

    Without `num_items_in_batch`, `loss` is returned as is.
    """
    if num_items_in_batch is None:
        return loss
    if torch.is_tensor(num_items_in_batch):
        num_items_in_batch = num_items_in_batch.to(loss.device)
    return loss * (target != ignore_index).sum().to(loss.device) / num_items_in_batch


def load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k=2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.

    Args:
        gate_logits:
            Logits from the `gate`, should be a tuple of model.config.num_hidden_layers tensors of
            shape [batch_size X sequence_length, num_experts].
        num_experts:
            Number of experts
        top_k:
            The number of experts to route per-token, can be also interpreted as the `top-k` routing
            parameter.
        attention_mask (`torch.Tensor`, *optional*):
            The attention_mask used in forward function
            shape [batch_size X sequence_length] if not None.

    Returns:
        The auxiliary loss.
    """
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    # Accumulate assignment counts and probability sums layer by layer, normalizing at the end,
    # so peak memory stays O(seq_len * num_experts) regardless of the number of layers.
    compute_device = gate_logits[0].device
    # Use histc to avoid bincount's device-to-host sync.
    # GPU requires integers for determinism; CPU and MPS require floats for support and determinism.
    histc_dtype = torch.float32 if compute_device.type in ("cpu", "mps") else torch.int32
    tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    total_rows = 0.0

    if attention_mask is not None:
        # The same flat mask applies to every layer's [batch_size * sequence_length] rows.
        flat_mask = attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)

    for layer_gate in gate_logits:
        routing_weights = torch.nn.functional.softmax(layer_gate.to(compute_device), dim=-1)
        _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        if attention_mask is None:
            # Count top-k assignments with fixed bounds to avoid a device-to-host sync.
            tokens_per_expert_sum = tokens_per_expert_sum + torch.histc(
                selected_experts.reshape(-1).to(histc_dtype), bins=num_experts, min=0, max=num_experts
            )
            # Sum of routing probabilities per expert
            router_prob_sum = router_prob_sum + routing_weights.float().sum(dim=0)
            total_rows = total_rows + routing_weights.shape[0]
        else:
            # Same reductions, weighted by the attention mask to exclude padding tokens
            tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros(
                num_experts, dtype=torch.float32, device=compute_device
            ).scatter_add_(0, selected_experts.reshape(-1), flat_mask.repeat_interleave(top_k))
            router_prob_sum = router_prob_sum + (routing_weights.float() * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


def fixed_cross_entropy(
    source: torch.Tensor,
    target: torch.Tensor,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    **kwargs,
) -> torch.Tensor:
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = nn.functional.cross_entropy(source, target, ignore_index=ignore_index, reduction=reduction)
    if reduction == "sum":
        # just in case users pass an int for num_items_in_batch, which could be the case for custom trainer
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss


def ForCausalLMLoss(
    logits,
    labels,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    shift_labels: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    # Upcast to float if we need to compute the loss to avoid potential precision issues
    logits = logits.float()

    if shift_labels is None:
        # Shift so that tokens < n predict n
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    # Flatten the tokens
    logits = logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1)
    shift_labels = shift_labels.to(logits.device)
    loss = fixed_cross_entropy(logits, shift_labels, num_items_in_batch, ignore_index, **kwargs)

    return loss


def count_labels(labels: torch.Tensor, ignore_index: int = -100, **kwargs) -> torch.Tensor:
    """Number of labels a loss sums over: those not set to `ignore_index`."""
    return labels.ne(ignore_index).sum()


def count_causal_lm_labels(
    labels: torch.Tensor, shift_labels: torch.Tensor | None = None, ignore_index: int = -100, **kwargs
) -> torch.Tensor:
    """The first token of each row is never predicted unless the collator provides its own targets."""
    if shift_labels is None:
        shift_labels = labels[..., 1:]
    return count_labels(shift_labels, ignore_index=ignore_index)


def count_seq2seq_lm_labels(
    labels: torch.Tensor, shift_labels: torch.Tensor | None = None, ignore_index: int = -100, **kwargs
) -> torch.Tensor:
    """Decoder inputs are shifted right, so every label is a prediction target."""
    return count_labels(shift_labels if shift_labels is not None else labels, ignore_index=ignore_index)


def ForMaskedLMLoss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    **kwargs,
):
    # Upcast to float if we need to compute the loss to avoid potential precision issues
    logits = logits.float()

    # Flatten the tokens
    logits = logits.view(-1, vocab_size)
    labels = labels.view(-1)

    labels = labels.to(logits.device)
    loss = fixed_cross_entropy(logits, labels, num_items_in_batch, ignore_index, **kwargs)

    return loss


def ForSeq2SeqLMLoss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    shift_labels: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    if shift_labels is not None:
        labels = shift_labels
    # Keep the original mean in the logits' dtype. The sum can overflow in half precision before division.
    if num_items_in_batch is not None:
        logits = logits.float()
    logits = logits.reshape(-1, vocab_size)
    labels = labels.reshape(-1).to(logits.device)
    return fixed_cross_entropy(logits, labels, num_items_in_batch, ignore_index, **kwargs)


def _moe_causal_lm_loss(
    logits,
    labels,
    vocab_size,
    aux_loss,
    aux_loss_coef=1.0,
    num_items_in_batch=None,
    ignore_index=-100,
    shift_labels=None,
    **kwargs,
):
    loss = None
    if labels is not None:
        if shift_labels is None:
            shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
        loss = ForCausalLMLoss(
            logits,
            labels,
            vocab_size,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            shift_labels=shift_labels,
            **kwargs,
        )
        if aux_loss is not None:
            aux_loss_share = loss_share(
                torch.as_tensor(aux_loss, device=loss.device), shift_labels, num_items_in_batch, ignore_index
            )
            loss = loss + aux_loss_coef * aux_loss_share
    return loss


def ForMoeCausalLMLoss(
    logits: torch.Tensor,
    labels: torch.Tensor | None,
    vocab_size: int,
    router_logits: tuple[torch.Tensor] | None = None,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: torch.Tensor | None = None,
    aux_loss_coef: float = 1.0,
    **kwargs,
) -> tuple[torch.Tensor | None, torch.Tensor | int | None]:
    """Return the token loss with its auxiliary share, and the unscaled router loss for callers such as TRL."""
    aux_loss = None
    if router_logits is not None:
        aux_loss = load_balancing_loss_func(router_logits, num_experts, top_k, attention_mask)
    loss = _moe_causal_lm_loss(logits, labels, vocab_size, aux_loss, aux_loss_coef=aux_loss_coef, **kwargs)
    return loss, aux_loss


def ForSequenceClassificationLoss(
    labels: torch.Tensor, pooled_logits: torch.Tensor, config, num_items_in_batch=None, **kwargs
) -> torch.Tensor:
    num_labels = config.num_labels
    if config.problem_type is None:
        if num_labels == 1:
            config.problem_type = "regression"
        elif num_labels > 1 and (labels.dtype in (torch.long, torch.int)):
            config.problem_type = "single_label_classification"
        else:
            config.problem_type = "multi_label_classification"

    labels = labels.to(pooled_logits.device)
    if config.problem_type == "single_label_classification":
        return fixed_cross_entropy(
            pooled_logits.view(-1, num_labels), labels.view(-1), num_items_in_batch=num_items_in_batch, **kwargs
        )

    reduction = "mean" if num_items_in_batch is None else "sum"
    if config.problem_type == "regression":
        if num_labels == 1:
            pooled_logits, labels = pooled_logits.squeeze(), labels.squeeze()
        loss = F.mse_loss(pooled_logits, labels, reduction=reduction)
    elif config.problem_type == "multi_label_classification":
        loss = F.binary_cross_entropy_with_logits(pooled_logits, labels, reduction=reduction)
    else:
        raise RuntimeError(f"Invalid problem type: {config.problem_type}")

    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss


def count_classification_labels(labels, config, **kwargs):
    # Regression and multi-label classification reduce over every element, including values equal to -100.
    if (
        config.problem_type in ("regression", "multi_label_classification")
        or config.num_labels == 1
        or labels.is_floating_point()
    ):
        return labels.new_tensor(labels.numel(), dtype=torch.long)
    return count_labels(labels)


def ForEncoderDecoderClassificationLoss(logits, labels, config, num_items_in_batch=None, **kwargs):
    if num_items_in_batch is not None:
        logits = logits.float()
    return ForSequenceClassificationLoss(labels, logits, config, num_items_in_batch=num_items_in_batch, **kwargs)


def count_qa_positions(start_positions, end_positions, **kwargs):
    # The decoder defaults to the shifted input when no explicit decoder inputs are supplied.
    for key in ("decoder_input_ids", "decoder_inputs_embeds", "input_ids"):
        if kwargs.get(key) is not None:
            length = kwargs[key].shape[1]
            return torch.stack([start_positions.lt(length).sum(), end_positions.lt(length).sum()])
    raise ValueError("Question answering requires decoder inputs or input_ids to count valid positions.")


def ForEncoderDecoderQuestionAnsweringLoss(
    start_logits, end_logits, start_positions, end_positions, num_items_in_batch=None, **kwargs
):
    if num_items_in_batch is not None:
        start_logits, end_logits = start_logits.float(), end_logits.float()
    return ForQuestionAnsweringLoss(
        start_logits, end_logits, start_positions, end_positions, num_items_in_batch=num_items_in_batch, **kwargs
    )


def ForQuestionAnsweringLoss(
    start_logits, end_logits, start_positions, end_positions, num_items_in_batch=None, **kwargs
):
    if start_positions is None or end_positions is None:
        return None

    # Start and end positions outside the sequence are ignored independently.
    length = start_logits.size(1)
    start_positions = start_positions.reshape(-1).to(start_logits.device).clamp(0, length)
    end_positions = end_positions.reshape(-1).to(end_logits.device).clamp(0, length)
    start_count = end_count = num_items_in_batch
    if torch.is_tensor(num_items_in_batch) and num_items_in_batch.numel() == 2:
        start_count, end_count = num_items_in_batch.reshape(-1).unbind()
    start_loss = fixed_cross_entropy(start_logits, start_positions, start_count, ignore_index=length, **kwargs)
    end_loss = fixed_cross_entropy(end_logits, end_positions, end_count, ignore_index=length, **kwargs)
    return (start_loss + end_loss) / 2


def ForTokenClassification(logits: torch.Tensor, labels, config, **kwargs):
    # Upcast to float if we need to compute the loss to avoid potential precision issues
    logits = logits.view(-1, config.num_labels)
    labels = labels.view(-1).to(logits.device)
    logits = logits.float()
    # Flatten the tokens
    return fixed_cross_entropy(logits, labels, **kwargs)


def ForSemanticSegmentationLoss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = 255,
    num_items_in_batch: torch.Tensor | None = None,
    auxiliary_logits: torch.Tensor | None = None,
    auxiliary_loss_weight: float = 0.4,
    **kwargs,
) -> torch.Tensor:
    upsampled_logits = nn.functional.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
    loss = fixed_cross_entropy(
        upsampled_logits, labels, num_items_in_batch=num_items_in_batch, ignore_index=ignore_index
    )
    if auxiliary_logits is not None:
        upsampled_auxiliary_logits = nn.functional.interpolate(
            auxiliary_logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
        )
        loss = loss + auxiliary_loss_weight * fixed_cross_entropy(
            upsampled_auxiliary_logits, labels, num_items_in_batch=num_items_in_batch, ignore_index=ignore_index
        )
    return loss


GENERIC_LOSS_MAPPING = {
    "ForSemanticSegmentation": ForSemanticSegmentationLoss,
    "ForCausalLM": ForCausalLMLoss,
    "ForMaskedLM": ForMaskedLMLoss,
    "ForQuestionAnswering": ForQuestionAnsweringLoss,
    "ForSequenceClassification": ForSequenceClassificationLoss,
    "ForImageClassification": ForSequenceClassificationLoss,
    "ForVideoClassification": ForSequenceClassificationLoss,
    "ForAudioClassification": ForSequenceClassificationLoss,
    "ForTokenClassification": ForTokenClassification,
    "ForSegmentation": ForSegmentationLoss,
    "ForObjectDetection": ForObjectDetectionLoss,
    "ForCTC": ForCTCLoss,
    "ForConditionalGeneration": ForCausalLMLoss,
}


MOE_CAUSAL_LM_MODELS = [
    "DbrxForCausalLM",
    "DeepseekV4ForCausalLM",
    "Ernie4_5_MoeForCausalLM",
    "Ernie4_5_VLMoeForConditionalGeneration",
    "FlexOlmoForCausalLM",
    "FlintForCausalLM",
    "Glm4vMoeForConditionalGeneration",
    "Glm5NextForConditionalGeneration",
    "GptOssForCausalLM",
    "GraniteMoeForCausalLM",
    "GraniteMoeHybridForCausalLM",
    "GraniteMoeSWAForCausalLM",
    "GraniteMoeSharedForCausalLM",
    "JambaForCausalLM",
    "JetMoeForCausalLM",
    "LagunaForCausalLM",
    "LaraMiniForCausalLM",
    "MellumForCausalLM",
    "MiniCPMV4_7ForConditionalGeneration",
    "MiniMaxForCausalLM",
    "MiniMaxM2ForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniMaxM3VLForCausalLM",
    "MixtralForCausalLM",
    "OlmoeForCausalLM",
    "PhimoeForCausalLM",
    "Qwen2MoeForCausalLM",
    "Qwen3MoeForCausalLM",
    "Qwen3NextForCausalLM",
    "Qwen3OmniMoeTalkerForConditionalGeneration",
    "Qwen3OmniMoeThinkerForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
]


# Losses of one model: `XxxForTaskLoss` is the loss of the `XxxForTask` class
MODEL_LOSSES = [
    DeformableDetrForObjectDetectionLoss,
    Deimv2ForObjectDetectionLoss,
    DFineForObjectDetectionLoss,
    DogeForCausalLMLoss,
    GroundingDinoForObjectDetectionLoss,
    JevForDecisionLoss,
    LwDetrForObjectDetectionLoss,
    MusicgenForCausalLMLoss,
    NllbMoeForConditionalGenerationLoss,
    ParakeetForRNNTLoss,
    ParakeetForTDTLoss,
    PocketTTSForConditionalGenerationLoss,
    ProphetNetForCausalLMLoss,
    RTDetrForObjectDetectionLoss,
    SpeechT5ForTextToSpeechLoss,
    SwitchTransformersForConditionalGenerationLoss,
    WeatherNext2ForWeatherForecastingLoss,
]


LOSS_MAPPING = {
    **GENERIC_LOSS_MAPPING,
    **dict.fromkeys(MOE_CAUSAL_LM_MODELS, ForMoeCausalLMLoss),
    **{loss.__name__.removesuffix("Loss"): loss for loss in MODEL_LOSSES},
    # Causal LM heads whose name does not say so
    **dict.fromkeys(
        [
            "BertGenerationDecoder",
            "BertLMHeadModel",
            "CTRLLMHeadModel",
            "GPT2LMHeadModel",
            "OpenAIGPTLMHeadModel",
            "ReformerModelWithLMHead",
        ],
        ForCausalLMLoss,
    ),
    # Causal LM heads that do not shift the labels
    **dict.fromkeys(
        ["CpmAntForCausalLM", "WhisperForCausalLM", "XLMWithLMHeadModel", "XLNetLMHeadModel"], ForMaskedLMLoss
    ),
    # Encoder-decoder heads shift the decoder inputs right and predict every label
    **dict.fromkeys(
        [
            "BartForConditionalGeneration",
            "BigBirdPegasusForConditionalGeneration",
            "BlenderbotForConditionalGeneration",
            "BlenderbotSmallForConditionalGeneration",
            "CanaryForConditionalGeneration",
            "CohereAsrForConditionalGeneration",
            "CohereAsrV2ForConditionalGeneration",
            "EncoderDecoderModel",
            "FSMTForConditionalGeneration",
            "Florence2ForConditionalGeneration",
            "LEDForConditionalGeneration",
            "LongT5ForConditionalGeneration",
            "M2M100ForConditionalGeneration",
            "MBartForConditionalGeneration",
            "MT5ForConditionalGeneration",
            "MarianMTModel",
            "MoonshineForConditionalGeneration",
            "MoonshineStreamingForConditionalGeneration",
            "MvpForConditionalGeneration",
            "NemotronParseForConditionalGeneration",
            "PLBartForConditionalGeneration",
            "PPFormulaNetForConditionalGeneration",
            "PegasusForConditionalGeneration",
            "PegasusXForConditionalGeneration",
            "Pix2StructForConditionalGeneration",
            "Pix2StructTextModel",
            "Pop2PianoForConditionalGeneration",
            "SeamlessM4TForSpeechToSpeech",
            "SeamlessM4TForSpeechToText",
            "SeamlessM4TForTextToSpeech",
            "SeamlessM4TForTextToText",
            "SeamlessM4TModel",
            "SeamlessM4TTextToUnitForConditionalGeneration",
            "SeamlessM4Tv2ForSpeechToSpeech",
            "SeamlessM4Tv2ForSpeechToText",
            "SeamlessM4Tv2ForTextToSpeech",
            "SeamlessM4Tv2ForTextToText",
            "SeamlessM4Tv2Model",
            "SeamlessM4Tv2TextToUnitForConditionalGeneration",
            "Speech2TextForConditionalGeneration",
            "SpeechEncoderDecoderModel",
            "SpeechT5ForSpeechToText",
            "T5ForConditionalGeneration",
            "UMT5ForConditionalGeneration",
            "UdopForConditionalGeneration",
            "VisionEncoderDecoderModel",
            "WhisperForConditionalGeneration",
        ],
        ForSeq2SeqLMLoss,
    ),
    # These heads predict one class per target with unshifted cross-entropy.
    **dict.fromkeys(
        [
            "MT5ForTokenClassification",
            "T5ForTokenClassification",
            "UMT5ForTokenClassification",
            "WhisperForAudioClassification",
        ],
        ForSeq2SeqLMLoss,
    ),
    **dict.fromkeys(["T5GemmaForTokenClassification", "T5Gemma2ForTokenClassification"], ForMaskedLMLoss),
    **dict.fromkeys(
        [
            "BartForSequenceClassification",
            "BigBirdPegasusForSequenceClassification",
            "MBartForSequenceClassification",
            "MT5ForSequenceClassification",
            "MvpForSequenceClassification",
            "PLBartForSequenceClassification",
            "T5ForSequenceClassification",
            "T5GemmaForSequenceClassification",
            "T5Gemma2ForSequenceClassification",
            "UMT5ForSequenceClassification",
        ],
        ForEncoderDecoderClassificationLoss,
    ),
    **dict.fromkeys(
        [
            "BartForQuestionAnswering",
            "BigBirdPegasusForQuestionAnswering",
            "LEDForQuestionAnswering",
            "MBartForQuestionAnswering",
            "MT5ForQuestionAnswering",
            "MvpForQuestionAnswering",
            "T5ForQuestionAnswering",
            "UMT5ForQuestionAnswering",
        ],
        ForEncoderDecoderQuestionAnsweringLoss,
    ),
    # Models that use the loss of another model
    "ConditionalDetrForObjectDetection": DeformableDetrForObjectDetectionLoss,
    "ConditionalDetrForSegmentation": DeformableDetrForSegmentationLoss,
    "CsmForConditionalGeneration": ForCausalLMLoss,
    "DabDetrForObjectDetection": DeformableDetrForObjectDetectionLoss,
    "GradiumPhononTTSForConditionalGeneration": PocketTTSForConditionalGenerationLoss,
    "MMGroundingDinoForObjectDetection": GroundingDinoForObjectDetectionLoss,
    "MusicgenForConditionalGeneration": MusicgenForCausalLMLoss,
    "MusicgenMelodyForCausalLM": MusicgenForCausalLMLoss,
    "MusicgenMelodyForConditionalGeneration": MusicgenForCausalLMLoss,
    "NemotronAsrStreamingForRNNT": ParakeetForRNNTLoss,
    "Nemotron3_5AsrForRNNT": ParakeetForRNNTLoss,
    "ProphetNetForConditionalGeneration": ProphetNetForCausalLMLoss,
    "RfDetrForInstanceSegmentation": RfDetrForSegmentationLoss,
    "RfDetrForObjectDetection": LwDetrForObjectDetectionLoss,
    "RTDetrV2ForObjectDetection": RTDetrForObjectDetectionLoss,
}

# The losses that divide by `num_items_in_batch`, and how to count the labels they sum over. The Trainer gives no
# `num_items_in_batch` to the other losses, and divides them by the number of gradient accumulation steps instead.
LOSS_ITEM_COUNTS = {
    ForCausalLMLoss: count_causal_lm_labels,
    ForMoeCausalLMLoss: count_causal_lm_labels,
    DogeForCausalLMLoss: count_causal_lm_labels,
    ForMaskedLMLoss: count_labels,
    ForSeq2SeqLMLoss: count_seq2seq_lm_labels,
    ForEncoderDecoderClassificationLoss: count_classification_labels,
    ForEncoderDecoderQuestionAnsweringLoss: count_qa_positions,
    NllbMoeForConditionalGenerationLoss: count_labels,
    SpeechT5ForTextToSpeechLoss: count_speecht5_labels,
    SwitchTransformersForConditionalGenerationLoss: count_labels,
    ParakeetForRNNTLoss: count_rnnt_labels,
    ParakeetForTDTLoss: count_tdt_labels,
    ProphetNetForCausalLMLoss: count_labels,
    WeatherNext2ForWeatherForecastingLoss: count_labels,
    MusicgenForCausalLMLoss: count_musicgen_labels,
}


def get_num_items_count(
    model: nn.Module, batch: dict | None = None, default: Callable | None = None
) -> Callable | None:
    """
    Returns the function counting the labels the loss of `model` divides by (`num_items_in_batch`), or `default` when
    its loss has none. Returns `None` for batches without tensor targets, including the lists used in object detection.
    Losses that average several terms independently return a tensor with one count per term.
    """
    loss_function = getattr(model, "_loss_function", None) or LOSS_MAPPING.get(getattr(model, "loss_type", None))
    count = LOSS_ITEM_COUNTS.get(loss_function, default)
    if count is None:
        return None
    if batch is not None:
        targets = ("start_positions", "end_positions") if count is count_qa_positions else ("labels",)
        if not all(torch.is_tensor(batch.get(key)) for key in targets):
            return None
    config = getattr(model, "config", None)

    def count_batch(batch: dict) -> torch.Tensor:
        return count(**batch, config=config)

    return count_batch
