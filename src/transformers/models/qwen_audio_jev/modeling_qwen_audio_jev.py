# Adapted from QwenAudio/Qwen-Audio-Jev (02cac32); see LICENSE-Jev.txt.
"""HF-native frozen Qwen-Audio-3.1-Jev and Qwen-Audio-3.1-Jev-Tiny models."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from transformers import PreTrainedModel
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel
from transformers.utils import ModelOutput

from .audio_jev import JevAudioAdaptor, JevAudioEncoder, JevTinyAudioEncoder
from .configuration_qwen_audio_jev import QwenAudioJevConfig


class JevGatedRMSNorm(nn.Module):
    """FP32 norm/scale/gate before the final cast, matching the source GDN."""

    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x, gate):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return (value * self.weight.float() * F.silu(gate.float())).to(x.dtype)


class JevDecisionHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.choice = nn.Linear(config.hidden_size, config.max_choice_options)
        self.noul = nn.Linear(config.hidden_size, 1)
        self.score = nn.Linear(config.hidden_size, config.max_score_levels)


@dataclass
class JevModelOutput(ModelOutput):
    choice_logits: torch.Tensor | None = None
    noul_logits: torch.Tensor | None = None
    score_logits: torch.Tensor | None = None
    decision_state: torch.Tensor | None = None


class QwenAudioJevForAudioDecision(PreTrainedModel):
    config_class = QwenAudioJevConfig
    base_model_prefix = "language_model"
    _no_split_modules = [
        "Qwen3_5MoeDecoderLayer",
        "Qwen3_5DecoderLayer",
        "Qwen3DecoderLayer",
        "AudioEncoderLayer",
        "AudioAdaptorLayer",
    ]
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        if config.variant == "tiny":
            self.language_model = Qwen3_5TextModel(config.text_config)
            self.audio_encoder = JevTinyAudioEncoder(config.audio_config)
        else:
            # Preserve the MoE checkpoint key prefix without constructing an AR head.
            self.language_model = nn.Module()
            self.language_model.model = Qwen3_5MoeTextModel(config.text_config)
            self.audio_encoder = JevAudioEncoder(config.audio_config)
        for layer in self._decoder.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.norm = JevGatedRMSNorm(
                    config.text_config.linear_value_head_dim, config.text_config.rms_norm_eps
                )
        self.audio_adaptor = JevAudioAdaptor(config.audio_config, config.hidden_size)
        self.jev_decision_head = JevDecisionHeads(config)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        wants_info = kwargs.pop("output_loading_info", False)
        # Match the reference runtime without fetching optional Hub kernels.
        kwargs.setdefault("use_kernels", False)
        # The reference MoE routes tokens per expert, including uneven or empty groups.
        kwargs.setdefault("experts_implementation", "eager")
        mapping = kwargs.get("device_map")
        if mapping is not None:
            devices = set(mapping.values()) if isinstance(mapping, dict) else {mapping}
            if len(devices) != 1 or any(str(d) not in {"cpu", "cuda", "cuda:0", "0"} for d in devices):
                raise ValueError("Jev supports CPU inspection or one GPU; use CUDA_VISIBLE_DEVICES and cuda:0")
            if devices != {"cpu"} and torch.cuda.device_count() != 1:
                raise ValueError("Jev requires exactly one visible GPU")
        model, info = super().from_pretrained(*args, output_loading_info=True, **kwargs)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Incomplete or incompatible HF Jev weights: " + str(info))
        model.eval().requires_grad_(False)
        return (model, info) if wants_info else model

    def get_input_embeddings(self):
        return self._decoder.embed_tokens

    @property
    def _decoder(self):
        return self.language_model if self.config.variant == "tiny" else self.language_model.model

    def encode_audio(self, speech):
        config = self.config.audio_config
        if not speech or any(
            value.ndim != 2 or value.shape[1] != config["input_size"] or not len(value) for value in speech
        ):
            raise ValueError("Expected audio features [frames, mel bins]")
        chunks = [
            (i, start, value[start : start + config["window_size"]])
            for i, value in enumerate(speech)
            for start in range(0, len(value), config["window_size"])
        ]
        chunks.sort(key=lambda item: len(item[2]))
        bins, current = [], []
        for chunk in chunks:
            if current and (
                len(current) >= config["max_windows_per_batch"]
                or len(chunk[2]) > len(current[-1][2]) + config["bin_threshold"]
            ):
                bins.append(current)
                current = []
            current.append(chunk)
        bins.append(current)
        outputs = {}
        parameter = self.audio_encoder.conv1.conv.weight
        for group in bins:
            features = nn.utils.rnn.pad_sequence(
                [item[2].to(parameter.device, parameter.dtype) for item in group], batch_first=True
            )
            lengths = torch.tensor([len(item[2]) for item in group], device=parameter.device)
            encoded, lengths = self.audio_encoder(features, lengths)
            adapted, lengths = self.audio_adaptor(encoded, lengths)
            for item, value, length in zip(group, adapted, lengths.tolist()):
                outputs[(item[0], item[1])] = value[:length]
        return [
            torch.cat([outputs[key] for key in sorted(outputs) if key[0] == index]) for index in range(len(speech))
        ]

    def forward(
        self,
        input_ids,
        speech,
        feature_beg,
        fake_token_len,
        decision_position=None,
        attention_mask=None,
        position_ids=None,
        decision_positions=None,
        **kwargs,
    ):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Jev inference requires eval() and disabled gradients")
        if kwargs or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Jev accepts one inference question, without target labels")
        if (decision_position is None) == (decision_positions is None):
            raise ValueError("Provide one decision_position or streaming decision_positions")
        positions = [int(decision_position)] if decision_positions is None else [int(p) for p in decision_positions]
        if not positions or any(not 0 <= p < input_ids.shape[1] for p in positions):
            raise ValueError("Decision position is outside the prefix")
        if decision_positions is not None and (self.config.variant != "tiny" or positions != sorted(set(positions))):
            raise ValueError("Streaming requires Qwen-Audio-3.1-Jev-Tiny and strictly increasing decision positions")
        mask_token = input_ids == -60
        embeds = self.get_input_embeddings()(input_ids.clamp(min=0)).masked_fill(mask_token[..., None], 0)
        acoustic = self.encode_audio(speech)
        if not len(acoustic) == len(feature_beg) == len(fake_token_len):
            raise ValueError("Audio spans do not match the attachments")
        for value, begin, count in zip(acoustic, feature_beg, fake_token_len):
            begin, count = int(begin), int(count)
            if len(value) != count or begin < 0 or begin + count > input_ids.shape[1]:
                raise ValueError("Audio embedding length does not match the token placeholders")
            embeds[0, begin : begin + count] = value
        hidden = self._decoder(
            inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
        ).last_hidden_state
        state = hidden[:, positions] if decision_positions is not None else hidden[:, positions[0]]
        heads = self.jev_decision_head
        return JevModelOutput(
            choice_logits=heads.choice(state),
            noul_logits=heads.noul(state).squeeze(-1),
            score_logits=heads.score(state),
            decision_state=state,
        )


__all__ = ["QwenAudioJevForAudioDecision"]
