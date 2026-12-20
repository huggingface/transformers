# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
#
# Decision-model portions adapted from QwenAudio/Qwen-Audio-Jev (MIT); see LICENSE-Jev.txt.
"""HF-native frozen Qwen-Audio-3.1-Jev and Qwen-Audio-3.1-Jev-Tiny models."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ...decision import Question
from ...decision.modeling_utils import DecisionMixin
from ...modeling_utils import PreTrainedModel
from ...utils import ModelOutput, auto_docstring, can_return_tuple, torch_compilable_check
from ..auto.modeling_auto import AutoModel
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


def _jev_chunk_delta(query, key, value, decay, beta):
    """Inference-only torch fallback from Qwen3.5 in Transformers 5.3.0, used by the Jev checkpoints."""
    chunk = 64
    dtype = query.dtype
    batch, length, heads, value_dim = value.shape
    repeat = heads // key.shape[2]
    if repeat > 1:
        query = query.repeat_interleave(repeat, dim=2)
        key = key.repeat_interleave(repeat, dim=2)

    # The released model normalizes in projection dtype before the FP32 state updates.
    def l2norm(x):
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)

    query, key, value, decay, beta = (
        x.transpose(1, 2).contiguous().float() for x in (l2norm(query), l2norm(key), value, decay, beta)
    )
    pad = (-length) % chunk
    query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
    decay, beta = (F.pad(x, (0, pad)) for x in (decay, beta))
    query = query * (key.shape[-1] ** -0.5)
    key_beta, value_beta = key * beta.unsqueeze(-1), value * beta.unsqueeze(-1)
    query, key, value_beta, key_beta = (
        x.reshape(batch, heads, -1, chunk, x.shape[-1]) for x in (query, key, value_beta, key_beta)
    )
    decay = decay.reshape(batch, heads, -1, chunk).cumsum(-1)
    pairwise = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().tril()
    upper = torch.ones(chunk, chunk, device=query.device, dtype=torch.bool).triu()
    transform = -((key_beta @ key.transpose(-1, -2)) * pairwise).masked_fill(upper, 0)
    # Explicit row substitution preserves the reference reduction order at BF16 rounding boundaries.
    for i in range(1, chunk):
        row = transform[..., i, :i].clone()
        transform[..., i, :i] = row + (row.unsqueeze(-1) * transform[..., :i, :i]).sum(-2)
    transform = transform + torch.eye(chunk, dtype=query.dtype, device=query.device)
    values = transform @ value_beta
    keys = transform @ (key_beta * decay.exp().unsqueeze(-1))
    state = key.new_zeros(batch, heads, key.shape[-1], value_dim)
    outputs = []
    future = upper.triu(1)
    for i in range(query.size(2)):
        q, k, g = query[:, :, i], key[:, :, i], decay[:, :, i]
        attn = (q @ k.transpose(-1, -2) * pairwise[:, :, i]).masked_fill(future, 0)
        update = values[:, :, i] - keys[:, :, i] @ state
        outputs.append((q * g.exp().unsqueeze(-1)) @ state + attn @ update)
        state = (
            state * g[..., -1, None, None].exp()
            + (k * (g[..., -1:] - g).exp().unsqueeze(-1)).transpose(-1, -2) @ update
        )
    return torch.cat(outputs, dim=2)[:, :, :length].transpose(1, 2).contiguous().to(dtype)


class JevGatedDeltaNet(nn.Module):
    """Jev consumes whole decision prefixes, including for its streaming markers; it never uses a decoder cache."""

    def __init__(self, block, eps):
        super().__init__()
        self.head_k_dim, self.head_v_dim = block.head_k_dim, block.head_v_dim
        self.key_dim, self.value_dim = block.key_dim, block.value_dim
        self.in_proj_qkv, self.in_proj_z = block.in_proj_qkv, block.in_proj_z
        self.in_proj_a, self.in_proj_b = block.in_proj_a, block.in_proj_b
        self.conv1d, self.out_proj = block.conv1d, block.out_proj
        self.A_log, self.dt_bias = block.A_log, block.dt_bias
        self.norm = JevGatedRMSNorm(self.head_v_dim, eps)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if cache is not None:
            raise ValueError("Jev decision inference does not use a decoder cache")
        x = (
            hidden_states
            if attention_mask is None
            else (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)
        )
        batch, length, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        qkv = F.silu(self.conv1d(qkv)[:, :, :length]).transpose(1, 2)
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q, k = (t.reshape(batch, length, -1, self.head_k_dim) for t in (q, k))
        v = v.reshape(batch, length, -1, self.head_v_dim)
        decay = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        out = _jev_chunk_delta(q, k, v, decay, self.in_proj_b(x).sigmoid())
        out = self.norm(out.reshape(-1, self.head_v_dim), self.in_proj_z(x).reshape(-1, self.head_v_dim))
        return self.out_proj(out.reshape(batch, length, -1))


class JevTopKRouter(nn.Module):
    def __init__(self, router):
        super().__init__()
        self.top_k, self.hidden_dim, self.weight = router.top_k, router.hidden_dim, router.weight

    def forward(self, hidden_states):
        logits = F.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        weights, indices = probs.topk(self.top_k, dim=-1)
        return probs, weights / weights.sum(dim=-1, keepdim=True), indices


class JevRoutedExperts(nn.Module):
    """Group the released experts by token and accumulate in FP32 in the original top-k order."""

    def __init__(self, experts):
        super().__init__()
        self.gate_up_proj = experts.gate_up_proj
        self.down_proj = experts.down_proj
        self.act_fn = experts.act_fn

    def forward(self, hidden_states, indices, weights):
        num_tokens, top_k = indices.shape
        ids, order = indices.flatten().sort()
        offsets = ids.bincount(minlength=self.down_proj.size(0)).cumsum(0, dtype=torch.int32)
        grouped = hidden_states[order // top_k]
        # The reference fallback supports uneven (and empty) groups on pre-SM90 GPUs.
        grouped_mm = torch.ops.transformers.grouped_mm_fallback
        gate, up = grouped_mm(grouped, self.gate_up_proj.transpose(1, 2), offsets).chunk(2, dim=-1)
        out = grouped_mm(self.act_fn(gate) * up, self.down_proj.transpose(1, 2), offsets)
        weighted = out * weights.flatten()[order, None]
        return weighted[order.argsort()].view(num_tokens, top_k, -1).sum(1).to(hidden_states.dtype)


class JevDecisionHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.choice = nn.Linear(config.hidden_size, config.max_choice_options)
        self.noul = nn.Linear(config.hidden_size, 1)
        self.score = nn.Linear(config.hidden_size, config.max_score_levels)


@auto_docstring(custom_intro="Raw decisions at the requested positions in the audio prefix.")
@dataclass
class JevModelOutput(ModelOutput):
    r"""
    logits (`torch.FloatTensor`, *optional*):
        Active option scores in question order when called by `decide`.
    choice_logits (`torch.FloatTensor`):
        Unnormalized scores over choice options.
    noul_logits (`torch.FloatTensor`):
        Binary proposition logits before sigmoid.
    score_logits (`torch.FloatTensor`):
        Unnormalized scores over ordered levels.
    decision_state (`torch.FloatTensor`):
        Decoder hidden states used by all three decision heads.
    """

    choice_logits: torch.Tensor | None = None
    noul_logits: torch.Tensor | None = None
    score_logits: torch.Tensor | None = None
    decision_state: torch.Tensor | None = None
    logits: torch.Tensor | None = None


@auto_docstring(custom_intro="Frozen Jev audio decision model with choice, binary and ordinal heads.")
class QwenAudioJevForAudioDecision(DecisionMixin, PreTrainedModel):
    config: QwenAudioJevConfig
    base_model_prefix = "language_model"
    _no_split_modules = ["JevGatedDeltaNet", "JevRoutedExperts"]
    _supports_sdpa = True

    def __init__(self, config: QwenAudioJevConfig):
        super().__init__(config)
        if config.variant == "tiny":
            self.language_model = AutoModel.from_config(config.text_config)
            self.audio_encoder = JevTinyAudioEncoder(config.audio_config)
        else:
            # Preserve the MoE checkpoint key prefix without constructing an AR head.
            self.language_model = nn.Module()
            self.language_model.model = AutoModel.from_config(config.text_config)
            self.audio_encoder = JevAudioEncoder(config.audio_config)
        for layer in self._decoder.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn = JevGatedDeltaNet(layer.linear_attn, config.text_config.rms_norm_eps)
            if config.variant == "base":
                layer.mlp.gate = JevTopKRouter(layer.mlp.gate)
                layer.mlp.experts = JevRoutedExperts(layer.mlp.experts)
        self.audio_adaptor = JevAudioAdaptor(config.audio_config, config.hidden_size)
        self.jev_decision_head = JevDecisionHeads(config)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        wants_info = kwargs.pop("output_loading_info", False)
        # Match the reference runtime without fetching optional Hub kernels.
        kwargs.setdefault("use_kernels", False)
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

    @can_return_tuple
    @auto_docstring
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
        marks=None,
        num_options=None,
        question_type_ids=None,
        **kwargs,
    ) -> JevModelOutput:
        r"""
        speech (`list[torch.Tensor]`):
            One tensor of shape `(frames, mel_bins)` per packed audio attachment.
        feature_beg (`list[int]`):
            Starting token index of each audio span.
        fake_token_len (`list[int]`):
            Number of audio placeholder tokens in each span.
        decision_position (`int`, *optional*):
            Token index of a single offline decision.
        decision_positions (`list[int]`, *optional*):
            Increasing decision marker indices for Tiny streaming, instead of `decision_position`.
        marks (`torch.LongTensor` of shape `(1, 1)`, *optional*):
            Position immediately after the decision token when using the decision pipeline.
        num_options (`torch.LongTensor` of shape `(1, 1)`, *optional*):
            Number of active options for the question.
        question_type_ids (`torch.LongTensor` of shape `(1, 1)`, *optional*):
            Index of the decision head in the shared question type order.
        """
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Jev inference requires eval() and disabled gradients")
        if kwargs or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Jev accepts one inference question, without target labels")
        if marks is not None or num_options is not None or question_type_ids is not None:
            if decision_position is not None or decision_positions is not None:
                raise ValueError("Use marks or decision positions, not both.")
            if not all(t is not None and t.shape == (1, 1) for t in (marks, num_options, question_type_ids)):
                raise ValueError("Qwen-Audio-Jev expects one mark, option count and question type per prompt.")
            torch_compilable_check((marks > 0) & (marks <= input_ids.shape[1]), "Decision mark is outside the prefix")
        else:
            if (decision_position is None) == (decision_positions is None):
                raise ValueError("Provide one decision_position or streaming decision_positions")
            positions = (
                [int(decision_position)] if decision_positions is None else [int(p) for p in decision_positions]
            )
            if not positions or any(not 0 <= p < input_ids.shape[1] for p in positions):
                raise ValueError("Decision position is outside the prefix")
            if decision_positions is not None and (
                self.config.variant != "tiny" or positions != sorted(set(positions))
            ):
                raise ValueError(
                    "Streaming requires Qwen-Audio-3.1-Jev-Tiny and strictly increasing decision positions"
                )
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
        if marks is not None:
            state = hidden.index_select(1, marks[0] - 1).squeeze(1)
        else:
            state = hidden[:, positions] if decision_positions is not None else hidden[:, positions[0]]
        heads = self.jev_decision_head
        output = JevModelOutput(
            choice_logits=heads.choice(state),
            noul_logits=heads.noul(state).squeeze(-1),
            score_logits=heads.score(state),
            decision_state=state,
        )
        if marks is not None:
            # Softmax over [logit, 0] preserves the binary head's sigmoid probability for true.
            by_type = {
                "noul": F.pad(output.noul_logits, (0, 1)),
                "choice": output.choice_logits[0],
                "score": output.score_logits[0],
            }
            # As in JevForDecision, select the active rows in the shared question type order.
            groups = [by_type[kind] for kind in Question.questions_types]
            logits = torch.cat(groups)
            sizes = torch.tensor([group.numel() for group in groups], device=logits.device)
            kind, count = question_type_ids[0], num_options[0]
            torch_compilable_check((kind >= 0) & (kind < len(groups)), "Unknown decision question type.")
            torch_compilable_check((count >= 2) & (count <= sizes[kind]), "Invalid number of decision options.")
            start = (sizes.cumsum(0) - sizes)[kind]
            rows = torch.arange(logits.numel(), device=logits.device)
            output["logits"] = logits[(rows >= start) & (rows < start + count)]
        return output


__all__ = ["QwenAudioJevForAudioDecision"]
