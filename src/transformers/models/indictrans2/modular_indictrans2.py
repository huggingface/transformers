# Copyright 2026 AI4Bharat and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch IndicTrans2 model."""

import math

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache, EncoderDecoderCache
from ...masking_utils import create_bidirectional_mask, create_causal_mask
from ...modeling_outputs import BaseModelOutput, BaseModelOutputWithPastAndCrossAttentions, Seq2SeqLMOutput
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..m2m_100.configuration_m2m_100 import M2M100Config
from ..m2m_100.modeling_m2m_100 import (
    M2M100Attention,
    M2M100Decoder,
    M2M100DecoderLayer,
    M2M100Encoder,
    M2M100EncoderLayer,
    M2M100ForConditionalGeneration,
    M2M100Model,
    M2M100PreTrainedModel,
    M2M100ScaledWordEmbedding,
    M2M100SinusoidalPositionalEmbedding,
)


@auto_docstring(checkpoint="ai4bharat/indictrans2-en-indic-dist-200M")
@strict
class IndicTrans2Config(M2M100Config):
    r"""
    encoder_vocab_size (`int`, *optional*, defaults to 32322):
        Vocabulary size of the source (encoder) side. `vocab_size` is the target (decoder) vocabulary size, which is
        also the size of the language modeling head.
    layernorm_embedding (`bool`, *optional*, defaults to `True`):
        Whether to apply a layer norm to the token plus position embeddings in the encoder and the decoder.

    Example:

    ```python
    >>> from transformers import IndicTrans2Config, IndicTrans2Model

    >>> # Initializing an IndicTrans2 ai4bharat/indictrans2-en-indic-dist-200M style configuration
    >>> configuration = IndicTrans2Config()

    >>> # Initializing a model (with random weights) from the ai4bharat/indictrans2-en-indic-dist-200M style configuration
    >>> model = IndicTrans2Model(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "indictrans2"
    # Differs from M2M100: `hidden_size` is a real field, so it is no longer an alias of `d_model`.
    attribute_map = {
        "num_attention_heads": "encoder_attention_heads",
        "num_hidden_layers": "encoder_layers",
    }

    vocab_size: int = 122672
    encoder_vocab_size: int = 32322
    hidden_size: int = 512
    max_position_embeddings: int = 256
    encoder_layers: int = 18
    encoder_ffn_dim: int = 2048
    encoder_attention_heads: int = 8
    decoder_layers: int = 18
    decoder_ffn_dim: int = 2048
    decoder_attention_heads: int = 8
    encoder_layerdrop: float | int = 0.0
    decoder_layerdrop: float | int = 0.0
    activation_function: str = "gelu"
    dropout: float | int = 0.2
    attention_dropout: float | int = 0.0
    layernorm_embedding: bool = True
    # This removes the inherited `d_model` field rather than declaring one (same as PP-DocLayoutV4).
    d_model = AttributeError()  # trf-ignore: TRF023
    # Every released checkpoint scales the embeddings by sqrt(hidden_size), so the switch is removed.
    scale_embedding = AttributeError()


class IndicTrans2ScaledWordEmbedding(M2M100ScaledWordEmbedding):
    pass


class IndicTrans2SinusoidalPositionalEmbedding(M2M100SinusoidalPositionalEmbedding):
    pass


class IndicTrans2Attention(M2M100Attention):
    pass


class IndicTrans2EncoderLayer(M2M100EncoderLayer):
    # Differs from M2M100 only by reading `config.hidden_size` instead of `config.d_model`.
    def __init__(self, config: IndicTrans2Config):
        nn.Module.__init__(self)
        self.embed_dim = config.hidden_size

        self.self_attn = IndicTrans2Attention(
            embed_dim=self.embed_dim,
            num_heads=config.encoder_attention_heads,
            dropout=config.attention_dropout,
            config=config,
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)


class IndicTrans2DecoderLayer(M2M100DecoderLayer):
    # Differs from M2M100 only by reading `config.hidden_size` instead of `config.d_model`.
    def __init__(self, config: IndicTrans2Config, layer_idx: int | None = None):
        nn.Module.__init__(self)
        self.embed_dim = config.hidden_size

        self.self_attn = IndicTrans2Attention(
            embed_dim=self.embed_dim,
            num_heads=config.decoder_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            is_causal=True,
            config=config,
            layer_idx=layer_idx,
        )
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout

        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.encoder_attn = IndicTrans2Attention(
            self.embed_dim,
            config.decoder_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            config=config,
            layer_idx=layer_idx,
        )
        self.encoder_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.fc1 = nn.Linear(self.embed_dim, config.decoder_ffn_dim)
        self.fc2 = nn.Linear(config.decoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)


class IndicTrans2PreTrainedModel(M2M100PreTrainedModel):
    # Differs from M2M100: one shared vocabulary there, two separate ones here (same refusal as I-BERT).
    def resize_token_embeddings(self, *args, **kwargs):
        raise NotImplementedError(
            "`resize_token_embeddings` is not supported for IndicTrans2: the source and target vocabularies are "
            "separate, so one size cannot resize both."
        )


class IndicTrans2Encoder(M2M100Encoder):
    # Differs from M2M100: own source embedding table of `encoder_vocab_size` and an optional `layernorm_embedding`.
    def __init__(self, config: IndicTrans2Config):
        IndicTrans2PreTrainedModel.__init__(self, config)

        self.dropout = config.dropout
        self.layerdrop = config.encoder_layerdrop

        embed_dim = config.hidden_size
        self.padding_idx = config.pad_token_id
        self.max_source_positions = config.max_position_embeddings
        self.embed_tokens = IndicTrans2ScaledWordEmbedding(
            config.encoder_vocab_size, embed_dim, self.padding_idx, embed_scale=math.sqrt(embed_dim)
        )

        self.embed_positions = IndicTrans2SinusoidalPositionalEmbedding(
            config.max_position_embeddings,
            embed_dim,
            self.padding_idx,
        )
        # CODEPATH: the distilled checkpoints (dist-200M) normalize the embeddings, the 1B ones do not.
        self.layernorm_embedding = nn.LayerNorm(embed_dim) if config.layernorm_embedding else None
        self.layers = nn.ModuleList([IndicTrans2EncoderLayer(config) for _ in range(config.encoder_layers)])
        self.layer_norm = nn.LayerNorm(embed_dim)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    # Differs from M2M100 only by applying `layernorm_embedding` after the position embeddings.
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutput:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        embed_pos = self.embed_positions(input_ids, inputs_embeds)
        embed_pos = embed_pos.to(inputs_embeds.device)

        hidden_states = inputs_embeds + embed_pos
        if self.layernorm_embedding is not None:
            hidden_states = self.layernorm_embedding(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )

        for idx, encoder_layer in enumerate(self.layers):
            # add LayerDrop (see https://huggingface.co/papers/1909.11556 for description)
            to_drop = False
            if self.training and self.layerdrop > 0.0:
                dropout_probability = torch.rand([])
                if dropout_probability < self.layerdrop:
                    to_drop = True

            if not to_drop:
                hidden_states = encoder_layer(
                    hidden_states,
                    attention_mask,
                    **kwargs,
                )

        hidden_states = self.layer_norm(hidden_states)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
        )


class IndicTrans2Decoder(M2M100Decoder):
    # Differs from M2M100: own target embedding table and an optional `layernorm_embedding`.
    def __init__(self, config: IndicTrans2Config):
        IndicTrans2PreTrainedModel.__init__(self, config)
        self.dropout = config.dropout
        self.layerdrop = config.decoder_layerdrop
        self.padding_idx = config.pad_token_id
        self.max_target_positions = config.max_position_embeddings
        self.embed_tokens = IndicTrans2ScaledWordEmbedding(
            config.vocab_size, config.hidden_size, self.padding_idx, embed_scale=math.sqrt(config.hidden_size)
        )

        self.embed_positions = IndicTrans2SinusoidalPositionalEmbedding(
            config.max_position_embeddings,
            config.hidden_size,
            self.padding_idx,
        )
        # CODEPATH: the distilled checkpoints (dist-200M) normalize the embeddings, the 1B ones do not.
        self.layernorm_embedding = nn.LayerNorm(config.hidden_size) if config.layernorm_embedding else None
        self.layers = nn.ModuleList(
            [IndicTrans2DecoderLayer(config, layer_idx=i) for i in range(config.decoder_layers)]
        )
        self.layer_norm = nn.LayerNorm(config.hidden_size)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    # Differs from M2M100 only by applying `layernorm_embedding` after the position embeddings.
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPastAndCrossAttentions:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache(config=self.config))

        cache_length = cache.get_seq_length() if cache is not None else 0
        self_attn_cache = cache.self_attention_cache if isinstance(cache, EncoderDecoderCache) else cache

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=self_attn_cache,
        )
        encoder_attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=encoder_attention_mask,
            encoder_hidden_states=encoder_hidden_states,
        )

        positions = self.embed_positions(input_ids, inputs_embeds, cache_length)
        positions = positions.to(inputs_embeds.device)

        hidden_states = inputs_embeds + positions
        if self.layernorm_embedding is not None:
            hidden_states = self.layernorm_embedding(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        for idx, decoder_layer in enumerate(self.layers):
            # add LayerDrop (see https://huggingface.co/papers/1909.11556 for description)
            if self.training and self.layerdrop > 0.0:
                dropout_probability = torch.rand([])
                if dropout_probability < self.layerdrop:
                    continue

            hidden_states = decoder_layer(
                hidden_states,
                attention_mask,
                encoder_hidden_states,  # as a positional argument for gradient checkpointing
                encoder_attention_mask=encoder_attention_mask,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.layer_norm(hidden_states)

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            cache=cache,
        )


@auto_docstring
class IndicTrans2Model(M2M100Model):
    # Differs from M2M100: no `shared` embedding, the encoder and decoder each own their table.
    _tied_weights_keys = None

    def __init__(self, config: IndicTrans2Config):
        IndicTrans2PreTrainedModel.__init__(self, config)

        self.encoder = IndicTrans2Encoder(config)
        self.decoder = IndicTrans2Decoder(config)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.encoder.embed_tokens

    def set_input_embeddings(self, value):
        self.encoder.embed_tokens = value


@auto_docstring(
    custom_intro="""
    The IndicTrans2 Model with a language modeling head. Can be used for translation.
    """
)
class IndicTrans2ForConditionalGeneration(M2M100ForConditionalGeneration):
    # Differs from M2M100: the head ties to the decoder table (target vocabulary), and only when
    # `tie_word_embeddings` is set (the 1B checkpoints have an untied head).
    _tied_weights_keys = {"lm_head.weight": "model.decoder.embed_tokens.weight"}

    def __init__(self, config: IndicTrans2Config):
        IndicTrans2PreTrainedModel.__init__(self, config)
        self.model = IndicTrans2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    # Differs from M2M100 only in the docstring example.
    def forward(
        self,
        **super_kwargs,
    ) -> tuple[torch.Tensor] | Seq2SeqLMOutput:
        r"""
        decoder_input_ids (`torch.LongTensor` of shape `(batch_size, target_sequence_length)`, *optional*):
            Indices of decoder input sequence tokens in the target vocabulary.

            [What are decoder input IDs?](../glossary#decoder-input-ids)

            IndicTrans2 uses the `eos_token_id` as the starting token for `decoder_input_ids` generation. If
            `cache` is used, optionally only the last `decoder_input_ids` have to be input (see
            `cache`).
        decoder_attention_mask (`torch.LongTensor` of shape `(batch_size, target_sequence_length)`, *optional*):
            Default behavior: generate a tensor that ignores pad tokens in `decoder_input_ids`. Causal mask will also
            be used by default.

        Example Translation:

        ```python
        >>> from transformers import AutoTokenizer, IndicTrans2ForConditionalGeneration

        >>> tokenizer = AutoTokenizer.from_pretrained(
        ...     "ai4bharat/indictrans2-en-indic-dist-200M", src_lang="eng_Latn", tgt_lang="hin_Deva"
        ... )
        >>> model = IndicTrans2ForConditionalGeneration.from_pretrained("ai4bharat/indictrans2-en-indic-dist-200M")

        >>> # "Hello." after `IndicProcessor.preprocess_batch(..., is_target=True)` from IndicTransToolkit
        >>> inputs = tokenizer(["Hello ."], return_tensors="pt")
        >>> generated_ids = model.generate(**inputs, num_beams=5, max_length=256)
        >>> tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        ['नमस्कार ।']
        ```"""
        return super().forward(**super_kwargs)


__all__ = [
    "IndicTrans2Config",
    "IndicTrans2ForConditionalGeneration",
    "IndicTrans2Model",
    "IndicTrans2PreTrainedModel",
]
