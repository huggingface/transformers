# Copyright 2021 The Fairseq Authors and The HuggingFace Inc. team. All rights reserved.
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
"""BART-LS uses local encoder attention augmented by pooled context in the top layers."""

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torch.nn import functional as F

from ...cache_utils import Cache
from ...modeling_outputs import BaseModelOutput, Seq2SeqModelOutput
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, logging, torch_compilable_check
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..bart.configuration_bart import BartConfig
from ..bart.modeling_bart import (
    BartDecoder,
    BartEncoder,
    BartEncoderLayer,
    BartForConditionalGeneration,
    BartLearnedPositionalEmbedding,
    BartModel,
    BartPreTrainedModel,
    eager_attention_forward,
)


logger = logging.get_logger(__name__)


@auto_docstring(
    checkpoint="joshuaxia/bart-ls",
    custom_intro=(
        "Configuration for [`BartLSModel`]. Defaults match the "
        "[pretrained BART-LS checkpoint](https://huggingface.co/joshuaxia/bart-ls)."
    ),
)
@strict
class BartLSConfig(BartConfig):
    r"""
    max_decoder_position_embeddings (`int`, *optional*, defaults to 1024):
        Maximum length of the decoder sequence. The encoder uses `max_position_embeddings`.
    block_size (`int`, *optional*, defaults to 1024):
        Number of tokens in a non-overlapping encoder self-attention block.
    pooling_layers (`int`, *optional*, defaults to 4):
        Number of final encoder layers that also attend to pooled keys and values across blocks.
    """

    model_type = "bart_ls"
    classifier_dropout = AttributeError()
    is_decoder = AttributeError()
    vocab_size: int = 50606
    max_position_embeddings: int = 16384
    max_decoder_position_embeddings: int = 1024
    block_size: int = 1024
    pooling_layers: int = 4
    attention_dropout: float = 0.1

    def __post_init__(self, **kwargs):
        raise AttributeError()

    def validate_architecture(self):
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        if not 0 <= self.pooling_layers <= self.encoder_layers:
            raise ValueError("pooling_layers must be between 0 and encoder_layers")


class BartLSAttentionPool(nn.Module):
    """Attend to overlapping averages of the projected local attention outputs."""

    def __init__(self, config: BartLSConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.encoder_attention_heads
        self.head_dim = config.d_model // self.num_heads
        self.dropout = config.attention_dropout
        self.is_causal = False
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Unpack[TransformersKwargs]
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        head_shape = (batch_size, -1, self.num_heads, self.head_dim)
        query = self.q_proj(hidden_states).view(head_shape).transpose(1, 2)
        # Fairseq projects before pooling. Padding contributes zeros to the fixed divisor of 18.
        key = self.k_proj(hidden_states).masked_fill(~attention_mask.unsqueeze(-1), 0)
        value = self.v_proj(hidden_states).masked_fill(~attention_mask.unsqueeze(-1), 0)
        # Fairseq pads to a block boundary. Only the next window can still overlap real tokens.
        padding = min(-seq_len % self.config.block_size, 11)
        key = F.pad(key, (0, 0, 0, padding))
        value = F.pad(value, (0, 0, 0, padding))
        attention_mask = F.pad(attention_mask, (0, padding))
        key = F.avg_pool1d(key.transpose(1, 2), 18, stride=12, padding=9).transpose(1, 2)
        value = F.avg_pool1d(value.transpose(1, 2), 18, stride=12, padding=9).transpose(1, 2)
        key = key.reshape(head_shape).transpose(1, 2)
        value = value.reshape(head_shape).transpose(1, 2)

        # A window is visible if it contains at least one non-padding token.
        valid = F.max_pool1d(attention_mask[:, None].float(), 18, stride=12, padding=9)
        pool_mask = (1 - valid[:, :, None].to(query.dtype)) * torch.finfo(query.dtype).min
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        output, _ = attention_interface(
            self,
            query,
            key,
            value,
            pool_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out_proj(output.reshape(batch_size, seq_len, -1))


class BartLSEncoderLayer(BartEncoderLayer):
    def __init__(self, config: BartLSConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.block_size = config.block_size
        self.pool_attn = (
            BartLSAttentionPool(config) if layer_idx >= config.encoder_layers - config.pooling_layers else None
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Unpack[TransformersKwargs]
    ) -> torch.Tensor:
        residual = hidden_states
        batch_size, seq_len, dim = hidden_states.shape
        # Fold the block index into the batch to avoid allocating a full source-by-source mask.
        block_size = min(seq_len, self.block_size)
        padding = -seq_len % block_size
        blocked = F.pad(hidden_states, (0, 0, 0, padding)).reshape(-1, block_size, dim)
        mask = F.pad(attention_mask, (0, padding)).reshape(-1, block_size)
        block_mask = (~mask[:, None, None, :]).to(hidden_states.dtype) * torch.finfo(hidden_states.dtype).min
        local, _ = self.self_attn(blocked, attention_mask=block_mask, **kwargs)
        hidden_states = local.reshape(batch_size, -1, dim)[:, :seq_len]
        if self.pool_attn is not None:
            hidden_states = hidden_states + self.pool_attn(hidden_states, attention_mask, **kwargs)
        hidden_states = self.self_attn_layer_norm(
            residual + F.dropout(hidden_states, p=self.dropout, training=self.training)
        )

        residual = hidden_states
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = F.dropout(hidden_states, p=self.activation_dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        return self.final_layer_norm(residual + F.dropout(hidden_states, p=self.dropout, training=self.training))


@auto_docstring
class BartLSPreTrainedModel(BartPreTrainedModel):
    _supports_flash_attn = False
    _supports_flex_attn = False


class BartLSEncoder(BartEncoder):
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutput:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if attention_mask is None:
            attention_mask = torch.ones(inputs_embeds.shape[:2], device=inputs_embeds.device, dtype=torch.bool)
        attention_mask = attention_mask.bool()
        # Fairseq numbers non-padding tokens from position 2, including for left-padded inputs.
        position_ids = attention_mask.long().cumsum(dim=1) + self.embed_positions.offset - 1
        positions = F.embedding(position_ids, self.embed_positions.weight)
        hidden_states = self.layernorm_embedding(inputs_embeds + positions)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = hidden_states.masked_fill(~attention_mask.unsqueeze(-1), 0)

        for encoder_layer in self.layers:
            if self.training and self.layerdrop > 0 and torch.rand([]) < self.layerdrop:
                continue
            hidden_states = encoder_layer(hidden_states, attention_mask, **kwargs)
        return BaseModelOutput(last_hidden_state=hidden_states)


class BartLSLearnedPositionalEmbedding(BartLearnedPositionalEmbedding):
    pass


class BartLSDecoder(BartDecoder):
    def __init__(self, config: BartLSConfig):
        super().__init__(config)
        self.max_target_positions = config.max_decoder_position_embeddings
        self.embed_positions = BartLSLearnedPositionalEmbedding(config.max_decoder_position_embeddings, config.d_model)


@auto_docstring
class BartLSModel(BartModel):
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        decoder_input_ids: torch.LongTensor | None = None,
        decoder_attention_mask: torch.LongTensor | None = None,
        encoder_outputs: list[torch.Tensor] | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        decoder_inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Seq2SeqModelOutput:
        r"""
        decoder_input_ids (`torch.LongTensor` of shape `(batch_size, target_sequence_length)`, *optional*):
            Decoder tokens. For long documents, pass a target sequence within the decoder position limit.
            If omitted, the input sequence is shifted to the right.
        """
        decoder_inputs = decoder_inputs_embeds if decoder_inputs_embeds is not None else decoder_input_ids
        if decoder_inputs is None:
            decoder_inputs = input_ids
        if decoder_inputs is not None:
            cache_length = cache.get_seq_length() if cache is not None else 0
            decoder_length = cache_length + decoder_inputs.shape[1]
            limit = self.config.max_decoder_position_embeddings
            torch_compilable_check(
                decoder_length <= limit,
                lambda: (
                    f"BART-LS supports at most {limit} decoder tokens including cached tokens, but got {decoder_length}. "
                    "For long documents, pass shorter `decoder_input_ids` or use `model.get_encoder()` for feature extraction."
                ),
            )
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=encoder_outputs,
            cache=cache,
            inputs_embeds=inputs_embeds,
            decoder_inputs_embeds=decoder_inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )


@auto_docstring
class BartLSForConditionalGeneration(BartForConditionalGeneration):
    def forward(self, **super_kwargs):
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, target_sequence_length)`, *optional*):
            Target token IDs. Positions set to -100 are ignored when computing the loss. If no decoder
            inputs are provided, the labels are shifted to the right to create them.
        """
        return super().forward(**super_kwargs)


__all__ = ["BartLSConfig", "BartLSPreTrainedModel", "BartLSModel", "BartLSForConditionalGeneration"]
