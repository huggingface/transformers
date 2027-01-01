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
"""PyTorch HyenaDNA model."""

import math

import torch
from torch import nn

from ... import initialization as init
from ...generation import GenerationMixin
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithNoAttention, CausalLMOutput, SequenceClassifierOutput
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.output_capturing import capture_outputs
from ..phi.modeling_phi import PhiMLP
from .configuration_hyenadna import HyenaDNAConfig


def fft_long_conv(hidden_states: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Causal long convolution of `hidden_states` (batch, channels, seq_len) with a per-channel `kernel`
    (channels, seq_len), computed in the Fourier domain, plus a per-channel skip term scaled by `bias`.
    """
    seq_len = hidden_states.shape[-1]
    fft_size = 2 * seq_len
    kernel_f = torch.fft.rfft(kernel.to(torch.float32), n=fft_size) / fft_size
    hidden_f = torch.fft.rfft(hidden_states.to(torch.float32), n=fft_size)
    output = torch.fft.irfft(hidden_f * kernel_f, n=fft_size, norm="forward")[..., :seq_len]
    output = output + hidden_states * bias.unsqueeze(-1)
    return output.to(hidden_states.dtype)


class HyenaDNASin(nn.Module):
    """Sine activation with a learned frequency per channel, used inside the filter MLP."""

    def __init__(self, config: HyenaDNAConfig):
        super().__init__()
        self.freq = nn.Parameter(torch.empty(1, config.filter_order))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.freq * hidden_states)


class HyenaDNAFilter(nn.Module):
    """
    Implicit long convolution filter: an MLP with sine activations maps a positional encoding of each position to
    one filter value per channel, and an exponential decay window is applied to the result.
    """

    # Decay window: the fastest channel decays to `target` at 30% of the sequence, the slowest at 150%
    fast_decay_pct = 0.3
    slow_decay_pct = 1.5
    target = 1e-2
    shift = 0.05

    def __init__(self, config: HyenaDNAConfig):
        super().__init__()
        self.input_proj = nn.Linear(config.filter_emb_dim, config.filter_order)
        self.hidden_proj = nn.ModuleList(
            [nn.Linear(config.filter_order, config.filter_order) for _ in range(config.filter_num_inner_layers)]
        )
        self.output_proj = nn.Linear(config.filter_order, config.hidden_size, bias=False)
        # One sine activation, with its frequencies, is shared by every layer of the MLP
        self.activation = HyenaDNASin(config)
        self.bias = nn.Parameter(torch.empty(config.hidden_size))

        positions, time, decay_rates = self.compute_buffers(config)
        self.positions = nn.Buffer(positions, persistent=False)
        self.time = nn.Buffer(time, persistent=False)
        self.decay_rates = nn.Buffer(decay_rates, persistent=False)

    @classmethod
    def compute_buffers(cls, config: HyenaDNAConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = config.max_position_embeddings
        # Time normalized to [0, 1], followed by the sine and cosine bands
        time = torch.linspace(0, 1, seq_len)[None, :, None]
        bands = (config.filter_emb_dim - 1) // 2
        angles = 2 * math.pi * torch.linspace(0, seq_len - 1, seq_len)[None, :, None] / seq_len
        freqs = torch.linspace(1e-4, bands - 1, bands)[None, None]
        positions = torch.cat([time, torch.cos(-freqs * angles), torch.sin(-freqs * angles)], dim=-1)

        max_decay = math.log(cls.target) / cls.fast_decay_pct
        min_decay = math.log(cls.target) / cls.slow_decay_pct
        decay_rates = torch.linspace(min_decay, max_decay, config.hidden_size)[None, None]
        return positions, time, decay_rates

    def forward(self, seq_len: int) -> torch.Tensor:
        """Returns the filter for the first `seq_len` positions, of shape (hidden_size, seq_len)."""
        hidden_states = self.activation(self.input_proj(self.positions[:, :seq_len].to(self.input_proj.weight.dtype)))
        for layer in self.hidden_proj:
            hidden_states = self.activation(layer(hidden_states))
        kernel = self.output_proj(hidden_states)
        decay = torch.exp(-self.time[:, :seq_len] * self.decay_rates.abs())
        kernel = kernel * (decay + self.shift)
        return kernel[0].transpose(0, 1)


class HyenaDNAOperator(nn.Module):
    """
    Hyena operator (https://huggingface.co/papers/2302.10866) of order 2: the input is projected to three branches
    mixed by a short causal convolution, and the value branch is gated, convolved with the long implicit filter and
    gated again.
    """

    def __init__(self, config: HyenaDNAConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.in_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.short_filter = nn.Conv1d(
            3 * config.hidden_size,
            3 * config.hidden_size,
            kernel_size=config.short_filter_order,
            padding=config.short_filter_order - 1,
            groups=3 * config.hidden_size,
        )
        self.filter_fn = HyenaDNAFilter(config)
        self.dropout = nn.Dropout(config.hyena_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        projected = self.in_proj(hidden_states).transpose(1, 2)
        # The padding is on both sides: keeping the first `seq_len` outputs makes the convolution causal
        projected = self.short_filter(projected)[..., :seq_len]
        output_gate, input_gate, value = projected.split(self.hidden_size, dim=1)

        value = self.dropout(value * input_gate)
        value = fft_long_conv(value, self.filter_fn(seq_len), self.filter_fn.bias)
        hidden_states = (value * output_gate).transpose(1, 2)
        return self.out_proj(hidden_states)


class HyenaDNAMLP(PhiMLP):
    pass


class HyenaDNABlock(GradientCheckpointingLayer):
    def __init__(self, config: HyenaDNAConfig):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mixer = HyenaDNAOperator(config)
        self.post_mixer_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = HyenaDNAMLP(config)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.mixer(self.input_layernorm(hidden_states))
        residual = hidden_states + residual
        hidden_states = self.mlp(self.post_mixer_layernorm(residual))
        return hidden_states + residual


@auto_docstring
class HyenaDNAPreTrainedModel(PreTrainedModel):
    config: HyenaDNAConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["HyenaDNABlock"]
    _can_record_outputs = {"hidden_states": HyenaDNABlock}
    # The positional encoding and decay rates of the filters are recomputed from the config
    _keys_to_ignore_on_load_unexpected = [r"filter_fn\.pos_emb\.(t|z)$", r"filter_fn\.modulation\.deltas$"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HyenaDNASin):
            init.constant_(module.freq, self.config.activation_freq)
        elif isinstance(module, HyenaDNAFilter):
            init.normal_(module.bias, mean=0.0, std=1.0)
            positions, time, decay_rates = module.compute_buffers(self.config)
            init.copy_(module.positions, positions)
            init.copy_(module.time, time)
            init.copy_(module.decay_rates, decay_rates)


@auto_docstring
class HyenaDNAModel(HyenaDNAPreTrainedModel):
    def __init__(self, config: HyenaDNAConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.embed_dropout)
        self.layers = nn.ModuleList([HyenaDNABlock(config) for _ in range(config.num_hidden_layers)])
        self.norm_f = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithNoAttention:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.shape[1] > self.config.max_position_embeddings:
            raise ValueError(
                f"Input length {inputs_embeds.shape[1]} is longer than the {self.config.max_position_embeddings} "
                "positions the filters of this checkpoint were built for."
            )

        hidden_states = self.dropout(inputs_embeds)
        for layer in self.layers:
            hidden_states = layer(hidden_states, **kwargs)

        hidden_states = self.norm_f(hidden_states)
        return BaseModelOutputWithNoAttention(last_hidden_state=hidden_states)


@auto_docstring
class HyenaDNAForCausalLM(HyenaDNAPreTrainedModel, GenerationMixin):
    def __init__(self, config: HyenaDNAConfig):
        super().__init__(config)
        self.model = HyenaDNAModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutput:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the next-nucleotide prediction loss. Indices should be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> import torch
        >>> from transformers import AutoTokenizer, HyenaDNAForCausalLM

        >>> tokenizer = AutoTokenizer.from_pretrained("LongSafari/hyenadna-tiny-1k-seqlen-hf")
        >>> model = HyenaDNAForCausalLM.from_pretrained("LongSafari/hyenadna-tiny-1k-seqlen-hf")

        >>> inputs = tokenizer("ACTGACTGACTG", return_tensors="pt")
        >>> with torch.no_grad():
        ...     logits = model(**inputs).logits
        >>> next_nucleotide = tokenizer.decode(logits[0, -1].argmax())
        ```"""
        outputs: BaseModelOutputWithNoAttention = self.model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, **kwargs
        )

        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutput(loss=loss, logits=logits, hidden_states=outputs.hidden_states)


@auto_docstring(
    custom_intro="""
    The HyenaDNA model with a linear classification head on the hidden state of the last non-padding token.
    """
)
class HyenaDNAForSequenceClassification(HyenaDNAPreTrainedModel):
    def __init__(self, config: HyenaDNAConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = HyenaDNAModel(config)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> SequenceClassifierOutput:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        outputs: BaseModelOutputWithNoAttention = self.model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, **kwargs
        )
        logits = self.score(outputs.last_hidden_state)

        batch_size = logits.shape[0]
        if input_ids is not None and self.config.pad_token_id is not None:
            # The rightmost token that is not padding, which handles both left and right padding
            non_pad_mask = (input_ids != self.config.pad_token_id).to(logits.device, torch.int32)
            token_indices = torch.arange(input_ids.shape[-1], device=logits.device, dtype=torch.int32)
            last_non_pad_token = (token_indices * non_pad_mask).argmax(-1)
        else:
            last_non_pad_token = -1
        pooled_logits = logits[torch.arange(batch_size, device=logits.device), last_non_pad_token]

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, pooled_logits=pooled_logits, config=self.config)

        return SequenceClassifierOutput(loss=loss, logits=pooled_logits, hidden_states=outputs.hidden_states)


__all__ = ["HyenaDNAPreTrainedModel", "HyenaDNAModel", "HyenaDNAForCausalLM", "HyenaDNAForSequenceClassification"]
