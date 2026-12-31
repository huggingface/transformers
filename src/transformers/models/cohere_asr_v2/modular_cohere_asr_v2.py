# Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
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

import math
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch.nn as nn
from huggingface_hub.dataclasses import strict
from tokenizers import pre_tokenizers

from ... import initialization as init
from ...activations import ACT2FN
from ...audio_utils import AudioInput, make_audio_chat_template_content, make_list_of_audio_chat_template
from ...cache_utils import Cache, EncoderDecoderCache
from ...configuration_utils import PreTrainedConfig
from ...feature_extraction_utils import BatchFeature
from ...generation import GenerateEncoderDecoderOutput
from ...masking_utils import create_bidirectional_mask
from ...modeling_outputs import Seq2SeqModelOutput
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack, prepare_prompt_input
from ...tokenization_utils_base import PreTokenizedInput, TextInput
from ...utils import (
    ModelOutput,
    TransformersKwargs,
    auto_docstring,
    is_torch_available,
    is_torchaudio_available,
    logging,
)
from ...utils.generic import merge_with_config_defaults, no_inherit_decorator
from ...utils.import_utils import requires
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..canary.configuration_canary import CanaryConfig
from ..canary.modeling_canary import CanaryModel
from ..cohere_asr.modeling_cohere_asr import (
    CohereAsrCrossAttention,
    CohereAsrDecoderLayer,
    CohereAsrForConditionalGeneration,
)
from ..cohere_asr.processing_cohere_asr import (
    _NO_SPACE_LANGS,
    LANGUAGES,
    CohereAsrProcessor,
)
from ..lasr.modeling_lasr import LasrEncoder
from ..llama.configuration_llama import LlamaConfig
from ..llama.modeling_llama import LlamaMLP, LlamaRMSNorm
from ..moonshine.modeling_moonshine import MoonshineDecoder
from ..parakeet.configuration_parakeet import ParakeetEncoderConfig
from ..parakeet.modeling_parakeet import (
    ParakeetEncoderBlock,
    ParakeetEncoderCTCHead,
    ParakeetEncoderModelOutput,
    ParakeetEncoderSubsamplingConv2D,
    ParakeetPreTrainedModel,
)
from ..pe_audio_video.modeling_pe_audio_video import PeAudioVideoMaskedGroupNorm
from ..qwen2_audio.modeling_qwen2_audio import Qwen2AudioMultiModalProjector
from ..qwen3.modeling_qwen3 import Qwen3Attention, apply_rotary_pos_emb, eager_attention_forward


logger = logging.get_logger(__name__)

if is_torch_available():
    import torch

if is_torchaudio_available():
    from torchaudio.functional import forced_align, merge_tokens


@auto_docstring(checkpoint="CohereLabs/cohere-transcribe-2.0")
@strict
class CohereAsrV2EncoderConfig(ParakeetEncoderConfig):
    r"""
    convolution_bias (`bool`, *optional*, defaults to `True`):
        Whether to use bias in convolutions of the conformer's convolution module.
    conv_kernel_size (`int`, *optional*, defaults to 9):
        The kernel size of the depthwise convolution in the Conformer block.
    subsampling_factor (`int`, *optional*, defaults to 8):
        The factor by which the input sequence is subsampled.
    subsampling_conv_channels (`int`, *optional*, defaults to 256):
        The number of channels in the subsampling convolution layers.
    subsampling_conv_kernel_size (`int`, *optional*, defaults to 3):
        The kernel size of the subsampling convolution layers.
    subsampling_conv_stride (`int`, *optional*, defaults to 2):
        The stride of the subsampling convolution layers.
    subsampler_hidden_act (`str`, *optional*, defaults to `"silu"`):
        Activation function of the subsampling convolution layers.
    num_mel_bins (`int`, *optional*, defaults to 128):
        Number of mel features.

    Example:
    ```python
    >>> from transformers import CohereAsrV2Encoder, CohereAsrV2EncoderConfig

    >>> configuration = CohereAsrV2EncoderConfig()
    >>> model = CohereAsrV2Encoder(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "cohere_asr_v2_encoder"

    hidden_size: int = 1280
    num_hidden_layers: int = 48
    intermediate_size: int = 3840
    head_dim: int | None = None
    attention_bias: bool = False
    mlp_bias: bool = True
    rms_norm_eps: float = 2.44140625e-10
    rope_parameters: RopeParameters | dict | None = None
    subsampler_hidden_act: str = "silu"
    num_mel_bins: int = 128
    attention_dropout: float | int = 0.0
    dropout = AttributeError()
    dropout_positions = AttributeError()
    layerdrop = AttributeError()
    activation_dropout = AttributeError()
    scale_input = AttributeError()

    def __post_init__(self, **kwargs):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="CohereLabs/cohere-transcribe-2.0")
@strict
class CohereAsrV2DecoderConfig(LlamaConfig):
    r"""
    Example:

    ```python
    >>> from transformers import CohereAsrV2DecoderConfig
    >>> from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2Decoder

    >>> configuration = CohereAsrV2DecoderConfig()
    >>> model = CohereAsrV2Decoder(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "cohere_asr_v2_decoder"

    vocab_size: int = 16384
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 128
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 2.44140625e-10
    pad_token_id: int | None = 2
    bos_token_id: int | None = 4
    eos_token_id: int | None = 3
    is_encoder_decoder: bool = True

    pretraining_tp = AttributeError()
    tie_word_embeddings = AttributeError()
    base_model_tp_plan = AttributeError()
    base_model_pp_plan = AttributeError()


@auto_docstring(checkpoint="CohereLabs/cohere-transcribe-2.0")
@strict
class CohereAsrV2AlignmentHeadConfig(PreTrainedConfig):
    r"""
    word_timestamp_layer (`int`, *optional*, defaults to 8):
        Encoder block (counted from 0) whose output, before the encoder's final norm, the word timestamp (CTC) head
        reads.
    vocab_size (`int`, *optional*, defaults to 14965):
        Number of classes of the word timestamp head: those of the processor's `alignment_tokenizer`, which
        [`~CohereAsrV2Processor.align_word_timestamps`] uses, then the blank.
    word_boundary_layer (`int`, *optional*, defaults to 24):
        Encoder block (counted from 0) whose output, before the encoder's final norm, the word boundary head reads to
        refine the word times of the word timestamp head to the spectrogram frames.
    hidden_size (`int`, *optional*, defaults to 256):
        Width of the word boundary head.
    kernel_size (`int`, *optional*, defaults to 5):
        Kernel size of the dilated convolutions of the word boundary head.
    word_boundary_dilations (`list[int]`, *optional*, defaults to `(1, 2, 4, 8)`):
        Dilations of the word boundary head's residual blocks, one block each.
    hidden_act (`str`, *optional*, defaults to `"gelu"`):
        Activation of the word boundary head's residual blocks.
    """

    model_type = "cohere_asr_v2_alignment_head"

    word_timestamp_layer: int = 8
    vocab_size: int = 14965
    word_boundary_layer: int = 24
    hidden_size: int = 256
    kernel_size: int = 5
    word_boundary_dilations: list[int] | tuple[int, ...] = (1, 2, 4, 8)
    hidden_act: str = "gelu"

    def validate_architecture(self):
        if self.kernel_size % 2 == 0:
            raise ValueError(
                f"`kernel_size` ({self.kernel_size}) must be odd: the word boundary "
                "head's convolutions keep the number of frames only with an odd kernel."
            )


@auto_docstring(checkpoint="CohereLabs/cohere-transcribe-2.0")
@strict
class CohereAsrV2Config(CanaryConfig):
    r"""
    encoder_config (`Union[dict, CohereAsrV2EncoderConfig]`, *optional*):
        The config object or dictionary of the Conformer encoder ([`CohereAsrV2EncoderConfig`]).
    decoder_config (`Union[dict, CohereAsrV2DecoderConfig]`, *optional*):
        The config object or dictionary of the Transformer decoder ([`CohereAsrV2DecoderConfig`]).
    alignment_head_config (`Union[dict, CohereAsrV2AlignmentHeadConfig]`, *optional*):
        The config object or dictionary of the word timestamp and word boundary heads
        ([`CohereAsrV2AlignmentHeadConfig`]).

    Example:

    ```python
    >>> from transformers import CohereAsrV2Config

    >>> configuration = CohereAsrV2Config()
    >>> configuration.encoder_config.hidden_size
    1280
    >>> configuration.decoder_config.hidden_size
    1024
    ```"""

    model_type = "cohere_asr_v2"
    sub_configs_defaults = {
        "encoder_config": CohereAsrV2EncoderConfig,
        "decoder_config": CohereAsrV2DecoderConfig,
        "alignment_head_config": CohereAsrV2AlignmentHeadConfig,
    }

    encoder_config: dict | CohereAsrV2EncoderConfig | None = None
    decoder_config: dict | CohereAsrV2DecoderConfig | None = None
    alignment_head_config: dict | CohereAsrV2AlignmentHeadConfig | None = None
    decoder_start_token_id: int | None = 13764

    def validate_architecture(self):
        if self.decoder_config.vocab_size != self.vocab_size:
            raise ValueError(
                f"The decoder config vocabulary size ({self.decoder_config.vocab_size}) does not match the config "
                f"vocabulary size ({self.vocab_size})."
            )
        if not 0 <= self.alignment_head_config.word_timestamp_layer < self.encoder_config.num_hidden_layers:
            raise ValueError(
                f"`alignment_head_config.word_timestamp_layer` ({self.alignment_head_config.word_timestamp_layer}) "
                "must be an encoder block, from 0 to "
                f"{self.encoder_config.num_hidden_layers - 1}."
            )
        if not 0 <= self.alignment_head_config.word_boundary_layer < self.encoder_config.num_hidden_layers:
            raise ValueError(
                f"`alignment_head_config.word_boundary_layer` ({self.alignment_head_config.word_boundary_layer}) "
                "must be an encoder block, from 0 to "
                f"{self.encoder_config.num_hidden_layers - 1}."
            )


class CohereAsrV2EncoderModelOutput(ParakeetEncoderModelOutput):
    pass


class CohereAsrV2RMSNorm(LlamaRMSNorm):
    pass


class CohereAsrV2EncoderFeedForward(LlamaMLP):
    pass


class CohereAsrV2EncoderAttention(Qwen3Attention):
    """Bidirectional self-attention with per-head QK RMSNorm (applied before RoPE)."""

    def __init__(self, config: CohereAsrV2EncoderConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.layer_type
        del self.sliding_window
        self.is_causal = False
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=True)

    @no_inherit_decorator
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class CohereAsrV2EncoderSubsamplingConv2D(ParakeetEncoderSubsamplingConv2D):
    def forward(self, input_features: torch.Tensor, attention_mask: torch.Tensor = None):
        # NeMo masks the padded mel frames before the first convolution
        if attention_mask is not None:
            input_features = input_features * attention_mask[:, :, None].to(input_features.dtype)
        return super().forward(input_features, attention_mask)


class CohereAsrV2EncoderBlock(ParakeetEncoderBlock):
    """Macaron Conformer block, pre-RMSNorm, without a per-block output norm."""

    def __init__(self, config: CohereAsrV2EncoderConfig, layer_idx: int | None = None):
        super().__init__(config, layer_idx)
        self.norm_feed_forward1 = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_self_att = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_feed_forward2 = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        del self.norm_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm_feed_forward1(hidden_states)
        hidden_states = self.feed_forward1(hidden_states)
        hidden_states = residual + 0.5 * hidden_states  # the conformer architecture uses a factor of 0.5

        residual = hidden_states
        hidden_states = self.norm_self_att(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.norm_conv(hidden_states)
        hidden_states = self.conv(hidden_states, attention_mask=conv_mask)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.norm_feed_forward2(hidden_states)
        hidden_states = self.feed_forward2(hidden_states)
        hidden_states = residual + 0.5 * hidden_states
        return hidden_states


@auto_docstring
class CohereAsrV2PreTrainedModel(ParakeetPreTrainedModel):
    config: CohereAsrV2Config
    _no_split_modules = ["CohereAsrV2EncoderBlock", "CohereAsrV2DecoderLayer"]
    _supports_flash_attn = True
    _keys_to_ignore_on_load_unexpected = [r"preprocessor\.featurizer\..*"]

    @torch.no_grad()
    def _init_weights(self, module):
        # Parakeet's version initializes its relative-position attention, which this model does not have
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, CohereAsrV2AlignmentHeadProjector):
            init.zeros_(module.subframe_embeddings)


@auto_docstring(
    custom_intro="""
    The Cohere ASR v2 Conformer encoder: rotary position embeddings with per-head QK normalization, SwiGLU
    feed-forward modules and RMSNorm, followed by a final RMSNorm. `hidden_states` (when requested) are the block
    outputs before the final norm, which is where the timestamp (CTC) head reads the encoder.
    """
)
class CohereAsrV2Encoder(LasrEncoder):
    _can_record_outputs = {
        "hidden_states": CohereAsrV2EncoderBlock,
        "attentions": CohereAsrV2EncoderAttention,
    }

    def __init__(self, config: CohereAsrV2EncoderConfig):
        super().__init__(config)
        self.subsampler = CohereAsrV2EncoderSubsamplingConv2D(config)
        self.out_norm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        del self.dropout
        del self.dropout_positions
        del self.layerdrop

    @auto_docstring
    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attention_mask: bool = True,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CohereAsrV2EncoderModelOutput:
        r"""
        output_attention_mask (`bool`, *optional*, defaults to `True`):
            Whether to return the output attention mask. Only effective when `attention_mask` is provided.
        """
        # `LasrEncoder.forward` without dropout, with additional masking
        hidden_states = self.subsampler(input_features, attention_mask)

        position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None]
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        output_mask = None
        conv_mask = None
        if attention_mask is not None:
            output_mask = self._get_output_attention_mask(attention_mask, target_length=hidden_states.shape[1])
            # (batch, 1, 1, frames): the convolution module zeroes the frames that are False along dim 2
            conv_mask = output_mask[:, None, None, :]
        attention_mask_attn = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=output_mask,
        )

        for encoder_layer in self.layers:
            hidden_states = encoder_layer(
                hidden_states,
                attention_mask=attention_mask_attn,
                conv_mask=conv_mask,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.out_norm(hidden_states)
        return CohereAsrV2EncoderModelOutput(
            last_hidden_state=hidden_states,
            attention_mask=output_mask.int() if output_mask is not None and output_attention_mask else None,
        )


class CohereAsrV2DecoderMLP(LlamaMLP):
    pass


class CohereAsrV2Attention(Qwen3Attention):
    """Causal grouped-query self-attention with per-head QK RMSNorm (applied before RoPE)."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # the decoder layer passes the whole `EncoderDecoderCache`, as to `CohereAsrSelfAttention`
        cache = cache.self_attention_cache if cache is not None else None
        return super().forward(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)


class CohereAsrV2CrossAttention(CohereAsrCrossAttention):
    """Cross-attention over the encoder output with per-head QK RMSNorm and no rotary embedding."""

    def __init__(self, config: CohereAsrV2DecoderConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.num_key_value_groups = 1
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.q_norm = CohereAsrV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = CohereAsrV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        # determine input shapes
        bsz, tgt_len = hidden_states.shape[:-1]
        src_len = encoder_hidden_states.shape[1]

        q_input_shape = (bsz, tgt_len, -1, self.head_dim)
        kv_input_shape = (bsz, src_len, -1, self.head_dim)

        # get query proj, with the additional QK norm
        query_states = self.q_norm(self.q_proj(hidden_states).view(*q_input_shape)).transpose(1, 2)

        is_updated = cache.is_updated.get(self.layer_idx) if cache is not None else False
        if cache is not None and is_updated:
            # reuse k,v, cross_attentions
            key_states = cache.cross_attention_cache.layers[self.layer_idx].keys
            value_states = cache.cross_attention_cache.layers[self.layer_idx].values
        else:
            # additional QK norm on the keys
            key_states = self.k_norm(self.k_proj(encoder_hidden_states).view(*kv_input_shape)).transpose(1, 2)
            value_states = self.v_proj(encoder_hidden_states).view(*kv_input_shape).transpose(1, 2)

            if cache is not None:
                # save all states to the cache
                key_states, value_states = cache.cross_attention_cache.update(key_states, value_states, self.layer_idx)
                # set flag that curr layer for cross-attn is already updated so we can re-use in subsequent calls
                cache.is_updated[self.layer_idx] = True

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(bsz, tgt_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class CohereAsrV2DecoderLayer(CohereAsrDecoderLayer):
    """Pre-RMSNorm decoder layer: self-attention, cross-attention over the encoder output, then a SwiGLU feed-forward."""

    def __init__(self, config: CohereAsrV2DecoderConfig, layer_idx: int | None = None):
        super().__init__(config, layer_idx)
        self.self_attn = CohereAsrV2Attention(config, layer_idx)
        self.input_layernorm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.final_layernorm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class CohereAsrV2Decoder(MoonshineDecoder):
    _can_record_outputs = {
        "attentions": OutputRecorder(CohereAsrV2Attention, index=1, layer_name="self_attn"),
        "hidden_states": CohereAsrV2DecoderLayer,
        "cross_attentions": OutputRecorder(CohereAsrV2CrossAttention, index=1, layer_name="encoder_attn"),
    }
    config: CohereAsrV2DecoderConfig

    def __init__(self, config: CohereAsrV2DecoderConfig):
        super().__init__(config)
        self.norm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class CohereAsrV2MultiModalProjector(Qwen2AudioMultiModalProjector):
    """Projects the encoder output to the decoder's width, for its cross-attention."""

    def __init__(self, config: CohereAsrV2Config):
        super().__init__(config)
        self.linear = nn.Linear(config.encoder_config.hidden_size, config.decoder_config.hidden_size, bias=False)


class CohereAsrV2Model(CanaryModel):
    def __init__(self, config: CohereAsrV2Config):
        super().__init__(config)
        self.multi_modal_projector = CohereAsrV2MultiModalProjector(config)

    def forward(
        self,
        input_features: torch.Tensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        decoder_input_ids: torch.LongTensor | None = None,
        decoder_attention_mask: torch.LongTensor | None = None,
        encoder_outputs: tuple[tuple[torch.Tensor]] | None = None,
        cache: EncoderDecoderCache | None = None,
        decoder_inputs_embeds: torch.Tensor | None = None,
        decoder_position_ids: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Seq2SeqModelOutput:
        # `CanaryModel.forward`, with the encoder output projected to the decoder's width for its cross-attention
        if encoder_outputs is None:
            encoder_outputs = self.encoder(input_features, attention_mask=attention_mask, **kwargs)
        elif not isinstance(encoder_outputs, CohereAsrV2EncoderModelOutput):
            # a tuple has no mask of the encoder frames: it is rebuilt from `attention_mask`, as in Speech2Text
            encoder_mask = None
            if attention_mask is not None:
                encoder_mask = self.encoder._get_output_attention_mask(attention_mask, encoder_outputs[0].shape[1])
            encoder_outputs = CohereAsrV2EncoderModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
                attention_mask=encoder_mask.int() if encoder_mask is not None else None,
            )

        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=self.multi_modal_projector(encoder_outputs.last_hidden_state),
            encoder_attention_mask=encoder_outputs.attention_mask,
            cache=cache,
            inputs_embeds=decoder_inputs_embeds,
            position_ids=decoder_position_ids,
            use_cache=use_cache,
            **kwargs,
        )

        return Seq2SeqModelOutput(
            last_hidden_state=decoder_outputs.last_hidden_state,
            cache=decoder_outputs.cache,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )


class CohereAsrV2EncoderCTCHead(ParakeetEncoderCTCHead):
    pass


@auto_docstring(
    custom_intro="""
    Logits of the word timestamp head and of the word boundary head, from the same encoder pass, which
    [`~CohereAsrV2Processor.align_word_timestamps`] turns into word times.
    """
)
@dataclass
class CohereAsrV2AlignmentLogits(ModelOutput):
    r"""
    word_timestamp_logits (`torch.Tensor` of shape `(batch_size, num_frames, vocab_size)`):
        Logits of the word timestamp (CTC) head per encoder frame, over the CTC vocabulary and the blank (the
        processor applies the log-softmax). They give the words' order and approximate times (80 ms).
    word_boundary_logits (`torch.Tensor` of shape `(batch_size, feature_sequence_length, 2)`):
        Word-start and word-end logits of the word boundary head per spectrogram frame (the processor applies the
        log-sigmoid), with which the word times are refined to the spectrogram frames (10 ms). Padding frames are 0.
    """

    word_timestamp_logits: torch.Tensor | None = None
    word_boundary_logits: torch.Tensor | None = None


@dataclass
class CohereAsrV2GenerateOutput(GenerateEncoderDecoderOutput):  # trf-ignore: TRF057
    """
    Outputs of [`CohereAsrV2ForConditionalGeneration.generate`] with `return_alignment_logits=True` or
    `return_word_timestamp_logits=True`: those of [`~generation.GenerateEncoderDecoderOutput`], plus the logits of the
    alignment heads.

    Args:
        alignment_logits ([`CohereAsrV2AlignmentLogits`]):
            Logits of the word timestamp head and of the word boundary head (only those of the word timestamp head
            with `return_word_timestamp_logits=True`), computed in the same encoder pass as the transcripts, for
            [`~CohereAsrV2Processor.align_word_timestamps`].
    """

    alignment_logits: CohereAsrV2AlignmentLogits | None = None


class CohereAsrV2MaskedGroupNorm(PeAudioVideoMaskedGroupNorm):
    pass


class CohereAsrV2WordBoundaryHeadBlock(nn.Module):
    def __init__(self, config: CohereAsrV2AlignmentHeadConfig, layer_idx: int):
        super().__init__()
        hidden_size = config.hidden_size
        kernel_size = config.kernel_size
        dilation = config.word_boundary_dilations[layer_idx]
        self.norm = CohereAsrV2MaskedGroupNorm(num_groups=1, num_channels=hidden_size)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=dilation * (kernel_size // 2),
        )
        self.activation = ACT2FN[config.hidden_act]
        self.pointwise_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm(hidden_states, padding_mask=padding_mask)
        hidden_states = self.conv(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.pointwise_conv(hidden_states)
        return residual + hidden_states


class CohereAsrV2AlignmentHeadProjector(nn.Module):
    """
    Projects the states of one encoder block and the log-mel features to the width of the word boundary head,
    per spectrogram frame.
    """

    def __init__(self, config: CohereAsrV2Config):
        super().__init__()
        self.encoder_projection = nn.Linear(
            config.encoder_config.hidden_size, config.alignment_head_config.hidden_size
        )
        self.subframe_embeddings = nn.Parameter(
            torch.zeros(config.encoder_config.subsampling_factor, config.alignment_head_config.hidden_size)
        )
        self.mel_projection = nn.Conv1d(
            config.encoder_config.num_mel_bins,
            config.alignment_head_config.hidden_size,
            kernel_size=5,
            padding=2,
        )

    def forward(self, hidden_states: torch.Tensor, input_features: torch.Tensor) -> torch.Tensor:
        num_spectrogram_frames = input_features.shape[1]
        hidden_states = self.encoder_projection(hidden_states)[:, :, None] + self.subframe_embeddings
        hidden_states = hidden_states.flatten(start_dim=1, end_dim=2)
        if hidden_states.shape[1] < num_spectrogram_frames:
            hidden_states = nn.functional.pad(
                hidden_states, (0, 0, 0, num_spectrogram_frames - hidden_states.shape[1])
            )
        hidden_states = hidden_states[:, :num_spectrogram_frames].transpose(1, 2)
        return hidden_states + self.mel_projection(input_features.transpose(1, 2))


class CohereAsrV2WordBoundaryHead(nn.Module):
    def __init__(self, config: CohereAsrV2AlignmentHeadConfig):
        super().__init__()
        self.blocks = nn.ModuleList(
            CohereAsrV2WordBoundaryHeadBlock(config, layer_idx)
            for layer_idx in range(len(config.word_boundary_dilations))
        )
        self.classifier = nn.Conv1d(config.hidden_size, out_channels=2, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Returns the word-start and word-end logits of each spectrogram frame. `padding_mask` (batch, frames) keeps the
        padding frames out of the GroupNorms' statistics, which normalize over time.
        """
        if padding_mask is not None:
            padding_mask = padding_mask[:, None, :].expand_as(hidden_states)
        for block in self.blocks:
            hidden_states = block(hidden_states, padding_mask=padding_mask)
        return self.classifier(hidden_states).transpose(1, 2)


class CohereAsrV2AlignmentHead(nn.Module):
    """
    The word timestamp (CTC) head and the word boundary head, which read two blocks of the encoder (before its final
    norm) and give the logits that [`~CohereAsrV2Processor.align_word_timestamps`] turns into word times.
    """

    def __init__(self, config: CohereAsrV2Config):
        super().__init__()
        self.config = config.alignment_head_config
        # Keyed by encoder layer so that the weight names map to and from the original checkpoints'
        # `aux_ctc.heads.<layer>`
        self.word_timestamp_head = nn.ModuleDict(
            {
                str(self.config.word_timestamp_layer): CohereAsrV2EncoderCTCHead(
                    config.encoder_config.hidden_size,
                    self.config.vocab_size,
                    kernel_size=1,
                )
            }
        )
        self.projector = CohereAsrV2AlignmentHeadProjector(config)
        self.word_boundary_head = CohereAsrV2WordBoundaryHead(self.config)

    def get_word_timestamp_logits(self, encoder_hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        timestamp_head = self.word_timestamp_head[str(self.config.word_timestamp_layer)]
        hidden_states = encoder_hidden_states[self.config.word_timestamp_layer + 1]
        return timestamp_head(hidden_states.to(timestamp_head.weight.dtype))

    def forward(
        self,
        encoder_hidden_states: tuple[torch.Tensor, ...],
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> CohereAsrV2AlignmentLogits:
        word_timestamp_logits = self.get_word_timestamp_logits(encoder_hidden_states)

        hidden_states = encoder_hidden_states[self.config.word_boundary_layer + 1]
        dtype = self.word_boundary_head.classifier.weight.dtype
        projected = self.projector(hidden_states.to(dtype), input_features.to(dtype))
        word_boundary_logits = self.word_boundary_head(projected, padding_mask=attention_mask)
        if attention_mask is not None:
            word_boundary_logits = word_boundary_logits * attention_mask[..., None]
        return CohereAsrV2AlignmentLogits(
            word_timestamp_logits=word_timestamp_logits, word_boundary_logits=word_boundary_logits
        )


class CohereAsrV2ForConditionalGeneration(CohereAsrForConditionalGeneration):
    _keep_in_fp32_modules_strict = ["alignment_head"]

    def __init__(self, config: CohereAsrV2Config):
        super().__init__(config)
        self.proj_out = nn.Linear(config.decoder_config.hidden_size, config.decoder_config.vocab_size, bias=False)
        self.alignment_head = CohereAsrV2AlignmentHead(config)

    def resize_token_embeddings(self, *args, **kwargs) -> nn.Embedding:
        embeddings = super().resize_token_embeddings(*args, **kwargs)
        # only the decoder config's vocabulary size is resized, but the config checks that its own copy (which the loss
        # reads) is the same
        self.config.vocab_size = self.config.decoder_config.vocab_size
        return embeddings

    @auto_docstring(
        custom_intro="""
        Logits of the word timestamp (CTC) head alone, from the encoder's outputs, without the word boundary head: what
        a CTC-only runtime (e.g. vLLM) computes. They are returned as [`CohereAsrV2AlignmentLogits`] without boundary
        logits, which [`~CohereAsrV2Processor.align_word_timestamps`] turns into word times.
        [`~CohereAsrV2ForConditionalGeneration.get_alignment_logits`] also returns those of the word boundary head.
        """
    )
    def get_word_timestamp_logits(self, encoder_outputs: CohereAsrV2EncoderModelOutput) -> CohereAsrV2AlignmentLogits:
        r"""
        encoder_outputs (`CohereAsrV2EncoderModelOutput`):
            Outputs of the encoder with `output_hidden_states=True`, or with `output_hidden_states` the index of the
            hidden state the head reads, `config.alignment_head_config.word_timestamp_layer + 1`, to keep only that
            one.

        Returns:
            [`CohereAsrV2AlignmentLogits`] with only `word_timestamp_logits` set, of shape
            `(batch_size, num_frames, vocab_size)`: raw logits per encoder frame over the CTC
            vocabulary and the blank (the processor applies the log-softmax). `word_boundary_logits` is `None`.
        """
        word_timestamp_logits = self.alignment_head.get_word_timestamp_logits(encoder_outputs.hidden_states)
        return CohereAsrV2AlignmentLogits(word_timestamp_logits=word_timestamp_logits)

    @auto_docstring(
        custom_intro="""
        Logits of the word timestamp (CTC) head and of the word boundary head, which
        [`~CohereAsrV2Processor.align_word_timestamps`] turns into word times, from the encoder's outputs and the
        log-mel features. `generate(..., return_alignment_logits=True)` returns them along with the transcription, from
        the same encoder pass.
        """
    )
    def get_alignment_logits(
        self,
        encoder_outputs: CohereAsrV2EncoderModelOutput,
        input_features: torch.Tensor,
        attention_mask: torch.LongTensor | None = None,
    ) -> CohereAsrV2AlignmentLogits:
        r"""
        encoder_outputs (`CohereAsrV2EncoderModelOutput`):
            Outputs of the encoder with `output_hidden_states=True`, or with `output_hidden_states` the indices of the
            two hidden states the heads read (`[word_timestamp_layer + 1, word_boundary_layer + 1]` of
            `config.alignment_head_config`), to keep only those. The word timestamp head reads the block
            `config.alignment_head_config.word_timestamp_layer` and the word boundary head the block
            `config.alignment_head_config.word_boundary_layer`, on each audio's own frames.
        """
        return self.alignment_head(encoder_outputs.hidden_states, input_features, attention_mask)

    @torch.no_grad()
    def generate(self, input_features=None, attention_mask=None, **kwargs):
        r"""
        return_alignment_logits (`bool`, *optional*, defaults to `False`):
            Whether to also return the logits of the word timestamp (CTC) head, which times the words, and of the word
            boundary head, which refines their start and end, as [`CohereAsrV2AlignmentLogits`] for
            [`~CohereAsrV2Processor.align_word_timestamps`], in a [`CohereAsrV2GenerateOutput`]. The encoder runs once.
            Greedy or sampled decoding, one sequence per input.
        return_word_timestamp_logits (`bool`, *optional*, defaults to `False`):
            Like `return_alignment_logits`, but only the logits of the word timestamp (CTC) head, as a
            [`CohereAsrV2AlignmentLogits`] without `word_boundary_logits`, which skips the word boundary head: for
            [`~CohereAsrV2Processor.align_word_timestamps`]. `return_alignment_logits` takes precedence if both are
            passed.
        """
        if kwargs.get("decoder_input_ids") is None and kwargs.get("decoder_inputs_embeds") is None:
            raise ValueError(
                "`generate` got no `decoder_input_ids`: the model needs the decoder prompt with the language and "
                "transcript mode. Build the inputs with `CohereAsrV2Processor.apply_transcription_request`, which "
                "adds the prompt."
            )
        return_alignment_logits = kwargs.pop("return_alignment_logits", False)
        return_word_timestamp_logits = kwargs.pop("return_word_timestamp_logits", False)
        if not (return_alignment_logits or return_word_timestamp_logits):
            return super().generate(input_features=input_features, attention_mask=attention_mask, **kwargs)

        flag = "return_alignment_logits" if return_alignment_logits else "return_word_timestamp_logits"
        generation_config = kwargs.get("generation_config", self.generation_config)
        if kwargs.get("num_beams", generation_config.num_beams) not in (None, 1) or kwargs.get(
            "num_return_sequences", generation_config.num_return_sequences
        ) not in (None, 1):
            raise ValueError(f"`{flag}=True` needs greedy or sampled decoding, one sequence per input.")

        # only the hidden states the heads read are kept (the others are `None`): the blocks of the word timestamp head
        # and, with `return_alignment_logits`, of the word boundary head
        head_config = self.config.alignment_head_config
        layers = [head_config.word_timestamp_layer + 1]
        if return_alignment_logits:
            layers.append(head_config.word_boundary_layer + 1)
        encoder_outputs = self.model.encoder(
            input_features, attention_mask=attention_mask, output_hidden_states=layers
        )
        if return_alignment_logits:
            alignment_logits = self.get_alignment_logits(encoder_outputs, input_features, attention_mask)
        else:
            alignment_logits = self.get_word_timestamp_logits(encoder_outputs)
        # Decoding keeps `encoder_outputs` until the end: drop the hidden states of every layer
        encoder_outputs = CohereAsrV2EncoderModelOutput(
            last_hidden_state=encoder_outputs.last_hidden_state, attention_mask=encoder_outputs.attention_mask
        )
        outputs = super().generate(
            attention_mask=attention_mask, encoder_outputs=encoder_outputs, return_dict_in_generate=True, **kwargs
        )
        return CohereAsrV2GenerateOutput(**outputs, alignment_logits=alignment_logits)


def _place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float,
    penalty: float,
    min_duration: int,
) -> list[tuple[int, int]] | None:
    """
    Dynamic program which places the start and end of every word, `start_1 < end_1 <= start_2 < end_2 <= ...` with each
    word at least `min_duration` frames long, each boundary within `window` frames of its anchor, maximizing the sum of
    the boundary scores minus `penalty` per frame away from the anchors. Returns the frame indices, or `None` if no
    placement satisfies the constraints.
    """
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[low : high + 1] - penalty * np.abs(
            positions - anchor
        )
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            # an end comes at least `min_duration` frames after its start, a start no earlier than the previous end
            gap = min_duration if boundary % 2 == 1 else 0
            latest = np.minimum(positions - gap, previous_start + len(previous_values) - 1) - previous_start
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append((previous_start, np.where(reachable, previous_best_index[latest], 0)))
        if values.max() < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        # among equal running maxima, the latest position
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(np.where(values >= previous_best, indices, 0))

    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        start, index = backpointers[boundary]
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * word], path[2 * word + 1]) for word in range(len(anchors))]


def _is_chinese_or_japanese_char(char: str) -> bool:
    """
    Similar to Qwen3 ASR's `_is_cjk_char`, and including Japanese kana: hiragana, katakana, and its phonetic
    extensions, halfwidth katakana.
    """
    codepoint = ord(char)
    return (
        (0x4E00 <= codepoint <= 0x9FFF)
        or (0x3400 <= codepoint <= 0x4DBF)
        or (0x20000 <= codepoint <= 0x2A6DF)
        or (0x2A700 <= codepoint <= 0x2B73F)
        or (0x2B740 <= codepoint <= 0x2B81F)
        or (0x2B820 <= codepoint <= 0x2CEAF)
        or (0xF900 <= codepoint <= 0xFAFF)
        or (0x2F800 <= codepoint <= 0x2FA1F)
        or (0x3040 <= codepoint <= 0x30FF)
        or (0x31F0 <= codepoint <= 0x31FF)
        or (0xFF66 <= codepoint <= 0xFF9F)
    )


def _is_chinese_or_japanese_script(text: str) -> bool:
    """
    Whether most letters of `text` are Chinese characters or kana: a naive guess of Chinese and Japanese, which are
    written without spaces, for `language=None`, under which the model doesn't output the language it detected.
    """
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    return 2 * sum(_is_chinese_or_japanese_char(char) for char in letters) > len(letters)


def _unaligned_words(words: list[tuple[str, list[int]]], first: int = 0) -> list[dict]:
    """The words with CTC labels from the `first` of them on, as the output's unaligned words, by position among them."""
    timeable = [word for word, word_labels in words if word_labels]
    return [{"text": word, "index": index} for index, word in enumerate(timeable) if index >= first]


def _rows_by_audio(audio_chunk_index: list[tuple[int, int | None]]) -> dict[int, list[int]]:
    """
    The batch rows of each audio, in the order of its chunks.
    """
    audios = {}
    for row, (sample, chunk) in enumerate(audio_chunk_index):
        audios.setdefault(sample, []).append((chunk if chunk is not None else 0, row))
    return {sample: [row for _, row in sorted(rows)] for sample, rows in sorted(audios.items())}


@auto_docstring
@requires(backends=("torch",))
class CohereAsrV2Processor(CohereAsrProcessor):
    audio_kwargs = {
        "sampling_rate": 16000,
        "return_attention_mask": True,
        "return_tensors": "pt",
    }

    def __init__(
        self,
        feature_extractor,
        tokenizer,
        alignment_tokenizer,
        chat_template=None,
        subsampling_factor: int = 8,
        word_start_token: str = "▁",
        word_boundary_window_frames: int = 48,
        word_boundary_penalty: float = 0.05,
        word_boundary_min_duration_frames: int = 6,
    ):
        r"""
        alignment_tokenizer (`PreTrainedTokenizerFast`):
            The vocabulary of the word timestamp (CTC) head, saved in the `alignment_tokenizer/` subfolder: the head's
            classes as ids, the word-start marker alone being the blank. Its normalizer drops what the head doesn't
            label (control characters, punctuation and symbols, except a decimal point between digits).
            [`~CohereAsrV2Processor.align_word_timestamps`] encodes each word with it after NFKC and case folding.
        subsampling_factor (`int`, *optional*, defaults to 8):
            Number of spectrogram frames per encoder frame, mirroring `CohereAsrV2EncoderConfig.subsampling_factor`.
            [`~CohereAsrV2Processor.align_word_timestamps`] uses it to time the frames of the word timestamp head.
        word_start_token (`str`, *optional*, defaults to `"▁"`):
            SentencePiece's word-start marker, which is also the decoder start token: `align_word_timestamps` splits
            the tokenizer's normalized text into words at it, and the decoder prompt starts with it.
        word_boundary_window_frames (`int`, *optional*, defaults to 48):
            How far, in spectrogram frames, the word boundary head may move a word's start or end from where the word
            timestamp head puts it. A gap wider than twice this window within a word also triggers a check of its CTC
            alignment, even without the word boundary head. Set to zero to disable both.
        word_boundary_penalty (`float`, *optional*, defaults to 0.05):
            Score subtracted per spectrogram frame that a start or end is moved, which keeps the boundaries near the
            word timestamp head's unless the word boundary head clearly disagrees.
        word_boundary_min_duration_frames (`int`, *optional*, defaults to 6):
            Shortest word, in spectrogram frames, when the word boundary head places the boundaries.
        """
        self.subsampling_factor = subsampling_factor
        self.word_start_token = word_start_token
        self.decoder_start_token_id = tokenizer.convert_tokens_to_ids(word_start_token)
        self.word_boundary_window_frames = word_boundary_window_frames
        self.word_boundary_penalty = word_boundary_penalty
        self.word_boundary_min_duration_frames = word_boundary_min_duration_frames
        ProcessorMixin.__init__(self, feature_extractor, tokenizer, alignment_tokenizer, chat_template=chat_template)

    def get_decoder_prompt_ids(self):
        raise AttributeError("Not needed for CohereAsrV2")

    @property
    def model_input_names(self):
        return self.feature_extractor.model_input_names + ["audio_chunk_index", "decoder_input_ids"]

    @auto_docstring
    def __call__(
        self,
        audio: AudioInput,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        output_labels: bool | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature:
        r"""
        text (`str`, `list[str]`, *optional*):
            One decoder prompt per audio, as rendered by the chat template; prefer
            [`~CohereAsrV2Processor.apply_transcription_request`]. It is tokenized into `decoder_input_ids` after the
            decoder start token `▁`, which no text tokenizes to on its own, and repeated for each chunk of long audio.
        output_labels (`bool`, *optional*):
            Whether to return `labels` for training (`False` if not set), from prompts that end with the transcript (the chat template's
            assistant turn). Only the transcript and its `<|endoftext|>` are labelled, as in the original training.
        """
        if "return_tensors" in kwargs and kwargs["return_tensors"] != "pt":
            raise ValueError(f"{self.__class__.__name__} only supports `return_tensors='pt'`.")

        model_inputs = ProcessorMixin.__call__(self, audio=audio, text=text, **kwargs)
        if text is None:
            return model_inputs

        input_ids = model_inputs.pop("input_ids")
        decoder_start = torch.full_like(input_ids[:, :1], self.decoder_start_token_id)
        input_ids = torch.cat([decoder_start, input_ids], dim=-1)
        audio_chunk_index = model_inputs["audio_chunk_index"]
        num_audios = len({sample for sample, _ in audio_chunk_index})
        if len(input_ids) != num_audios:
            raise ValueError(f"Got {len(input_ids)} prompts for {num_audios} audio; pass one prompt per audio.")
        if not output_labels:
            model_inputs["decoder_input_ids"] = input_ids[[sample for sample, _ in audio_chunk_index]]
            return model_inputs

        chunked = sorted({sample for sample, chunk in audio_chunk_index if chunk is not None})
        if chunked:
            raise ValueError(
                f"The audio at {chunked} is longer than one chunk (`max_audio_clip_s` of the feature extractor) and "
                "was split into chunks, which a transcript can't be: `output_labels=True` needs shorter audio."
            )
        model_inputs["decoder_input_ids"] = input_ids[:, :-1]
        labels = input_ids[:, 1:].clone()
        # the prompt's tokens and the padding are special tokens; the transcript ends with `<|endoftext|>`
        special = torch.isin(labels, torch.tensor(self.tokenizer.all_special_ids))
        labels[special & (labels != self.tokenizer.eos_token_id)] = -100
        model_inputs["labels"] = labels
        return model_inputs

    def apply_transcription_request(
        self,
        audio: AudioInput | list[AudioInput],
        language: str | list[str | None] | None,
        transcript_mode: str | list[str] = "verbatim",
        tokenize: bool = True,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature | list[str]:
        r"""
        Prepare inputs for transcription without writing the chat template's conversations.

        Args:
            audio (`AudioInput` or `list[AudioInput]`):
                Audio to transcribe: a URL string, a local path, a numpy array sampled at 16 kHz, or a list of these.
            language (`str`, `list[str | None]` or `None`):
                Language code of the speech (e.g. `"en"`, `"ja"`), or `None` to let the model detect the language: one
                for all audio, or one per audio.
            transcript_mode (`str` or `list[str]`, *optional*, defaults to `"verbatim"`):
                Transcript style, one for all audio or one per audio: `"verbatim"` keeps disfluencies such
                as fillers and repetitions, `"clean"` removes them.
            tokenize (`bool`, *optional*, defaults to `True`):
                Whether to tokenize the prompts and process the audio. If `False`, the audio is not loaded and the
                prompts are returned as strings. Passing them with the audio to the processor,
                `processor(audio=audio, text=prompts)`, gives the same outputs as `tokenize=True`.
            **kwargs:
                Additional keyword arguments forwarded to [`~ProcessorMixin.apply_chat_template`].

        Returns:
            [`BatchFeature`] or `list[str]`: One prompt per audio when `tokenize=False`, otherwise the inputs of
            [`CohereAsrV2ForConditionalGeneration.generate`], with one row per chunk of long audio.
        """
        audio_items = make_list_of_audio_chat_template(audio)
        if len(audio_items) == 0:
            raise ValueError("`audio` must contain at least one sample.")
        languages = prepare_prompt_input(language, len(audio_items), input_name="language")
        transcript_modes = prepare_prompt_input(transcript_mode, len(audio_items), input_name="transcript_mode")
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        make_audio_chat_template_content(audio_item),
                        {"type": "text", "language": lang, "transcript_mode": mode},
                    ],
                }
            ]
            for audio_item, lang, mode in zip(audio_items, languages, transcript_modes)
        ]
        return self.apply_chat_template(
            conversations, tokenize=tokenize, add_generation_prompt=True, return_dict=True, **kwargs
        )

    def decode(self, token_ids, *args, audio_chunk_index=None, **kwargs):
        """
        Decode token IDs to text, without the space that the prompt's leading `▁` decodes to. With
        `audio_chunk_index`, the chunks of long audio are joined into one text per audio, in the language of its
        decoder prompt, which opens every sequence that `generate` returns: without a space for Chinese and Japanese,
        with one otherwise. An audio transcribed with `language=None` is joined without a space if its text is
        mostly in Chinese characters or kana.
        """
        texts = self.tokenizer.decode(token_ids, *args, **kwargs)
        texts = texts.strip() if isinstance(texts, str) else [text.strip() for text in texts]
        if audio_chunk_index is None:
            return texts
        texts = [texts] if isinstance(texts, str) else texts
        languages = dict(zip((sample for sample, _ in audio_chunk_index), self._prompt_languages(token_ids)))
        spaced = self._reassemble_chunk_texts(texts, audio_chunk_index, " ")
        unspaced = self._reassemble_chunk_texts(texts, audio_chunk_index, "")
        return [
            joined
            if languages[sample] in _NO_SPACE_LANGS
            or (languages[sample] is None and _is_chinese_or_japanese_script(joined))
            else text
            for sample, (text, joined) in enumerate(zip(spaced, unspaced))
        ]

    def _prompt_languages(self, token_ids) -> list[str | None]:
        """The language of each sequence's decoder prompt: its first language token, `None` for `<|unklang|>`."""
        language_tokens = {f"<|{language}|>": language for language in LANGUAGES} | {"<|unklang|>": None}
        rows = token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids
        rows = [rows] if rows and isinstance(rows[0], int) else rows
        languages = []
        for row, ids in enumerate(rows):
            tokens = self.tokenizer.convert_ids_to_tokens(ids)
            token = next((token for token in tokens if token in language_tokens), None)
            if token is None:
                raise ValueError(
                    f"Sequence {row} has no language token: `decode` joins the chunks of long audio in the language of "
                    "their decoder prompt, so pass the sequences as `generate` returns them, prompt included."
                )
            languages.append(language_tokens[token])
        return languages

    @requires(backends=("torchaudio",))
    def align_word_timestamps(
        self,
        transcriptions: str | list[str],
        alignment_logits: CohereAsrV2AlignmentLogits,
        attention_mask: "torch.Tensor",
        language: str | list[str | None] | None,
        audio_chunk_index: list[tuple[int, int | None]] | None = None,
    ) -> dict | list[dict]:
        r"""
        Times each word of transcripts by force-aligning (`torchaudio.functional.forced_align`) its CTC labels on the
        word timestamp head's frames (80 ms). With the word boundary head's logits, it then refines each word's start and
        end to the spectrogram frames (10 ms). Works on generated transcripts and on given (reference) texts alike.
        Requires torchaudio.

        Args:
            transcriptions (`str` or `list[str]`):
                One text per row of the alignment logits (per chunk of long audio), such as the generated
                transcripts decoded with `skip_special_tokens=True`. With `audio_chunk_index`, one text per audio
                instead, such as a reference transcript, is aligned across the chunks of its audio.
            alignment_logits ([`CohereAsrV2AlignmentLogits`]):
                Logits of the word timestamp head and, to refine the times to the spectrogram frames, of the word
                boundary head: `alignment_logits` of `generate(..., return_alignment_logits=True)` or of
                `get_alignment_logits`. Without `word_boundary_logits`, as from `return_word_timestamp_logits=True`
                or `get_word_timestamp_logits`, the words get the word timestamp head's times.
            attention_mask (`torch.Tensor` of shape `(batch_size, feature_sequence_length)`):
                Mask of the valid spectrogram frames, as returned by the processor.
            language (`str`, `list[str | None]` or `None`):
                Language of the transcripts, one for all or one per transcript, as passed to
                [`~CohereAsrV2Processor.apply_transcription_request`]. Chinese and Japanese are timed token by token,
                and so is a transcript mostly in Chinese characters or kana with `None`; other languages word by
                word.
            audio_chunk_index (`list[tuple[int, int | None]]`, *optional*):
                As returned by the processor for long audio. With one text per row, the chunks of each audio are
                joined as in [`~CohereAsrV2Processor.decode`], in `language`, and their word times shifted by the
                start of their chunk. With one text per audio, the text is aligned over the frames of all the
                audio's chunks, at any length.

        Returns:
            `dict` or `list[dict]`: a `dict` for a single `str`, else a `list` of them. For each audio, its
            `"text"`, its `"chunks"` (`{"text", "timestamp"}` per word, `timestamp` = `(start, end)` in seconds, with
            ends capped at the end of the audio (of its chunk for long audio); words without a CTC label, such as
            punctuation only, are left out), its `"unaligned_words"` (`{"text", "index"}` per word that couldn't be
            timed, such as the end of a text aligned across chunks that runs past the audio, `index` being its
            position among the words of `"chunks"` and `"unaligned_words"` together; empty when every word is timed)
            and `"alignment_error"`: `None`, or what went wrong (why words are unaligned, or that no placement of the
            word boundaries keeps the words in order, so that they keep the word timestamp head's times).

        Example:

        ```python
        >>> inputs = processor.apply_transcription_request(audio, language="en").to(model.device, dtype=model.dtype)
        >>> outputs = model.generate(**inputs, return_alignment_logits=True)
        >>> transcriptions = processor.decode(outputs.sequences, skip_special_tokens=True)
        >>> timestamps = processor.align_word_timestamps(
        ...     transcriptions, outputs.alignment_logits, inputs["attention_mask"], language="en"
        ... )
        >>> timestamps[0]["chunks"][0]  # {'text': ..., 'timestamp': (..., ...)}
        ```
        """

        is_single = isinstance(transcriptions, str)
        transcriptions = [transcriptions] if is_single else list(transcriptions)
        languages = language if isinstance(language, list) else [language] * len(transcriptions)
        # with `audio_chunk_index`, a number of texts other than the number of rows is one text per audio
        text_per_audio = audio_chunk_index is not None and len(transcriptions) != len(attention_mask)
        num_rows = len(alignment_logits.word_timestamp_logits)
        num_texts = len({sample for sample, _ in audio_chunk_index}) if text_per_audio else num_rows
        if not len(transcriptions) == len(languages) == num_texts:
            raise ValueError(
                f"Got {len(transcriptions)} transcriptions and {len(languages)} languages for {num_rows} rows of "
                "logits: pass one text per row (per chunk of long audio), or with `audio_chunk_index` one per "
                "audio."
            )

        if text_per_audio:
            # one text for the whole of long audio split into chunks: aligned over all its chunks as one sequence
            audios = _rows_by_audio(audio_chunk_index)
            aligned = [
                self._align_text_across_chunks(text, text_language, audios[sample], alignment_logits, attention_mask)
                for sample, text, text_language in zip(sorted(audios), transcriptions, languages)
            ]
            audio_chunk_index = None
        else:
            aligned = [
                self._align_row(text, row_language, row, alignment_logits, attention_mask)
                for row, (text, row_language) in enumerate(zip(transcriptions, languages))
            ]
        outputs = self._audio_outputs(transcriptions, languages, aligned, attention_mask, audio_chunk_index)
        return outputs[0] if is_single else outputs

    def _audio_outputs(
        self,
        transcriptions: list[str],
        languages: list[str | None],
        aligned: list[tuple[list[tuple[str, float, float]], list[dict], str | None]],
        attention_mask: "torch.Tensor",
        audio_chunk_index: list[tuple[int, int | None]] | None,
    ) -> list[dict]:
        """
        The output of each audio, from the alignment of each of its rows (timed words, unaligned words and error).
        The word times of a chunk are shifted by its start, and the texts of the chunks are joined as in `decode`.
        Without `audio_chunk_index`, every row is an audio.
        """
        if audio_chunk_index is None:
            audio_chunk_index = [(row, None) for row in range(len(aligned))]
        hop_duration = self.feature_extractor.hop_length / self.feature_extractor.sampling_rate
        durations = (attention_mask.sum(-1) * hop_duration).tolist()
        outputs = []
        for rows in _rows_by_audio(audio_chunk_index).values():
            chunks, unaligned, errors, offset = [], [], [], 0.0
            for row in rows:
                timed, row_unaligned, error = aligned[row]
                # a chunk's unaligned words are indexed after the words before it
                position = len(chunks) + len(unaligned)
                # times are whole 10 ms frames: rounding only removes float noise
                chunks += [
                    {"text": word, "timestamp": (round(offset + start, 2), round(offset + end, 2))}
                    for word, start, end in timed
                ]
                unaligned += [{"text": word["text"], "index": position + word["index"]} for word in row_unaligned]
                if error is not None:
                    errors.append(error)
                offset += durations[row]
            texts = [transcriptions[row].strip() for row in rows if transcriptions[row].strip()]
            language = languages[rows[0]]
            no_space = language in _NO_SPACE_LANGS or (
                language is None and _is_chinese_or_japanese_script("".join(texts))
            )
            outputs.append(
                {
                    "text": ("" if no_space else " ").join(texts),
                    "chunks": chunks,
                    "unaligned_words": unaligned,
                    "alignment_error": " ".join(errors) or None,
                }
            )
        return outputs

    def _align_row(
        self,
        text: str,
        language: str | None,
        row: int,
        alignment_logits: CohereAsrV2AlignmentLogits,
        attention_mask: "torch.Tensor",
    ) -> tuple[list[tuple[str, float, float]], list[dict], str | None]:
        """
        One text timed on the frames of row `row`: each word with its start and end in seconds, the words that can't be
        timed (`{"text", "index"}`, by position among the words with CTC labels), and what went wrong (`None` if
        nothing did).
        """
        blank_id = self.alignment_tokenizer.convert_tokens_to_ids(self.word_start_token)  # after the classes
        num_frames = -(-int(attention_mask[row].sum()) // self.subsampling_factor)
        words, labels, repeats = self._alignment_targets(text, language)
        if not labels:
            return [], [], None
        # a frame per label, and one between repeated labels; for faster speech, each frame is split in two
        split = next((parts for parts in (1, 2) if num_frames * parts >= len(labels) + repeats), None)
        if split is None:
            error = (
                f"{num_frames} frames are too few for {len(labels)} CTC labels with {repeats} adjacent repeats, even "
                "with each frame split in two."
            )
            return [], _unaligned_words(words), error
        log_probs = alignment_logits.word_timestamp_logits[row, :num_frames].detach().float().log_softmax(-1).cpu()
        if split > 1:
            log_probs = log_probs.repeat_interleave(split, dim=0)
        frame_labels, frame_scores = forced_align(log_probs[None], torch.tensor([labels]), blank=blank_id)
        # one span per label, on the spectrogram frames
        step = self.subsampling_factor // split
        label_spans = [
            (span.start * step, span.end * step)
            for span in merge_tokens(frame_labels[0], frame_scores[0], blank=blank_id)
        ]
        timed, error = self._time_words(words, label_spans, [row], alignment_logits, attention_mask, split=split)
        return timed, [], error

    def _align_text_across_chunks(
        self,
        text: str,
        language: str | None,
        rows: list[int],
        alignment_logits: CohereAsrV2AlignmentLogits,
        attention_mask: "torch.Tensor",
    ) -> tuple[list[tuple[str, float, float]], list[dict], str | None]:
        """
        One text timed over the chunks `rows` of one audio, as if their frames were one sequence, each frame timed
        from its own chunk's start: its words, its unaligned words and what went wrong, as `_align_row` returns them.
        An audio in one chunk is aligned as with one text per row.
        """
        if len(rows) == 1:
            return self._align_row(text, language, rows[0], alignment_logits, attention_mask)
        lengths = attention_mask[rows].sum(-1).tolist()
        num_frames = [-(-length // self.subsampling_factor) for length in lengths]
        words, labels, _ = self._alignment_targets(text, language)

        spans = self._align_labels_across_chunks(labels, rows, num_frames, alignment_logits)

        # words with all their labels kept are timed; the rest run past the audio and are unaligned
        kept_words, kept_labels = [], 0
        for word, word_labels in words:
            if kept_labels + len(word_labels) > len(spans):
                break
            kept_words.append((word, word_labels))
            kept_labels += len(word_labels)
        unaligned = _unaligned_words(words, first=sum(1 for _, word_labels in kept_words if word_labels))

        label_spans = self._spectrogram_spans(spans[:kept_labels], lengths, num_frames)
        timed, error = self._time_words(kept_words, label_spans, rows, alignment_logits, attention_mask)
        if unaligned:
            leftover = f"The last {len(unaligned)} words of the text could not be aligned; it may not match the audio."
            error = leftover if error is None else f"{leftover} {error}"
        return timed, unaligned, error

    def _align_labels_across_chunks(
        self,
        labels: list[int],
        rows: list[int],
        num_frames: list[int],
        alignment_logits: CohereAsrV2AlignmentLogits,
    ) -> list[tuple[int, int]]:
        """
        The frames of the labels, over the frames of the head of all `rows`: each label's `(start, end)` frame, for
        as many labels as the audio holds. torchaudio aligns what is left of the labels over the chunks not aligned yet
        and the next two. Where that alignment is on a blank on both sides of its first cut, it is kept up to it;
        otherwise the next alignment starts from the same chunk.
        """
        blank_id = self.alignment_tokenizer.convert_tokens_to_ids(self.word_start_token)  # after the classes
        word_timestamp_logits = alignment_logits.word_timestamp_logits
        # log-probabilities of the chunks being aligned, from `first_chunk`, the first not aligned yet
        spans, window_log_probs, first_chunk, first_label = [], [], 0, 0
        for cut in range(1, len(rows) + 1):
            if first_label == len(labels):
                break
            chunks = range(first_chunk, min(cut + 2, len(rows)))
            reaches_end = chunks.stop == len(rows)
            # at most one label per frame, or all those left at the end of the audio
            end_label = len(labels) if reaches_end else first_label + sum(num_frames[chunk] for chunk in chunks)
            window_log_probs += [
                word_timestamp_logits[rows[chunk], : num_frames[chunk]].detach().float().log_softmax(-1).cpu()
                for chunk in chunks[len(window_log_probs) :]
            ]
            piece_labels = labels[first_label:end_label]
            piece_repeats = sum(label == next_label for label, next_label in zip(piece_labels, piece_labels[1:]))
            # only the classes of these labels, and the blank (last), to keep the frames added below small
            classes, targets = torch.tensor(piece_labels + [blank_id]).unique(return_inverse=True)
            log_probs = torch.cat([chunk_log_probs[:, classes] for chunk_log_probs in window_log_probs])
            if not reaches_end or len(log_probs) < len(piece_labels) + piece_repeats:
                # free frames (every class at probability 1) let the text end anywhere: labels past the end of the
                # audio land on them and are dropped below
                free_frames = log_probs.new_zeros(len(piece_labels) + piece_repeats, len(classes))
                log_probs = torch.cat([log_probs, free_frames])
            frame_labels, frame_scores = forced_align(log_probs[None], targets[None, :-1], blank=len(classes) - 1)
            frame_labels = classes[frame_labels[0]]
            # kept up to the cut, if the alignment is on a blank on both sides of it
            end = sum(num_frames[first_chunk:cut])
            if cut < len(rows) and not frame_labels[end - 1] == frame_labels[end] == blank_id:
                continue
            offset = sum(num_frames[:first_chunk])
            kept = merge_tokens(frame_labels[:end], frame_scores[0, :end], blank=blank_id)
            spans += [(span.start + offset, span.end + offset) for span in kept]
            window_log_probs = window_log_probs[cut - first_chunk :]
            first_chunk, first_label = cut, first_label + len(kept)
        return spans

    def _spectrogram_spans(
        self, spans: list[tuple[int, int]], lengths: list[int], num_frames: list[int]
    ) -> list[tuple[int, int]]:
        """
        Spans of frames of the head, over the chunks taken as one sequence, on the spectrogram frames of the whole
        audio, each frame from its own chunk's start. A chunk's last frame can pass the chunk's end, so a label
        ending on it ends with the chunk.
        """
        chunk_starts = np.cumsum([0] + lengths)
        frame_starts = np.concatenate(
            [start + self.subsampling_factor * np.arange(count) for start, count in zip(chunk_starts, num_frames)]
        ).tolist()
        chunk_ends = np.repeat(chunk_starts[1:], num_frames).tolist()
        return [
            (frame_starts[start], min(frame_starts[end - 1] + self.subsampling_factor, chunk_ends[end - 1]))
            for start, end in spans
        ]

    def _alignment_targets(
        self, text: str, language: str | None
    ) -> tuple[list[tuple[str, list[int]]], list[int], int]:
        """
        The words of `text` with their CTC labels, all the labels in order, and how many of them repeat the one before,
        each of which needs a frame more.
        """
        # with `language=None`, a transcript mostly in Chinese characters or kana is timed token by token
        no_space = language in _NO_SPACE_LANGS or (language is None and _is_chinese_or_japanese_script(text))
        words = self._map_to_ctc_labels(text, no_space)
        labels = [label for _, word_labels in words for label in word_labels]
        repeats = sum(label == next_label for label, next_label in zip(labels, labels[1:]))
        return words, labels, repeats

    def _realign_word(
        self,
        labels: list[int],
        spans: list[tuple[int, int]],
        logits: "torch.Tensor",
        rows: list[int],
        lengths: list[int],
    ) -> tuple[int, int]:
        """Try the whole word on either side of a gap too wide for the boundary head to bridge."""
        start, end = spans[0][0], spans[-1][1]
        window = self.word_boundary_window_frames
        gaps = [(a, b) for (_, a), (b, _) in zip(spans, spans[1:]) if b - a > 2 * window]
        if len(gaps) != 1:
            return start, end

        # Omitted speech can attract the first or last labels. Only the word's classes and blank are needed.
        blank_id = self.alignment_tokenizer.convert_tokens_to_ids(self.word_start_token)
        classes, targets = torch.tensor(labels + [blank_id]).unique(return_inverse=True)
        blank = len(classes) - 1
        required = len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))
        step = self.subsampling_factor
        offsets = np.cumsum([0] + lengths, dtype=int).tolist()
        left, right = gaps[0]
        candidates, scores, supported = [], [], []
        for low, high in ((start, left + window), (right - window, end)):
            # A chunk's final frame may be shorter than a full step. Exclude padding between chunks.
            frames = [
                (row, (t - offset) // step, t, min(t + step, limit))
                for row, offset, limit in zip(rows, offsets, offsets[1:])
                if offset < high and limit > low
                for t in range(offset, limit, step)
                if low <= t and min(t + step, limit) <= high
            ]
            if len(frames) < required:
                return start, end
            batch, frame, starts, ends = zip(*frames)
            emissions = logits[torch.tensor(batch)[:, None], torch.tensor(frame)[:, None], classes]
            emissions = emissions.detach().float().cpu()
            path, values = forced_align(emissions.log_softmax(-1)[None], targets[None, :-1], blank=blank)
            # Compare against blank on the same frames. Subtract before normalization to preserve ties.
            gain = emissions[torch.arange(len(frames)), path[0]].double() - emissions[:, blank]
            score = gain.sum().item()
            tokens = merge_tokens(path[0], values[0], blank=blank)
            if len(tokens) != len(labels) or not math.isfinite(score):
                return start, end
            if any(starts[b.start] - ends[a.end - 1] > 2 * window for a, b in zip(tokens, tokens[1:])):
                return start, end
            candidates.append((starts[tokens[0].start], ends[tokens[-1].end - 1]))
            scores.append(score)
            supported.append(sum((gain[t.start : t.end] > 0).any().item() for t in tokens))

        if candidates[1][0] - candidates[0][1] <= 2 * window or scores[0] == scores[1]:
            return start, end
        best, other = (0, 1) if scores[0] > scores[1] else (1, 0)
        # A pause can split a name or number. Require more supported labels and, if both paths beat blank, all of them.
        if supported[best] <= supported[other] or (scores[other] > 0 and supported[best] < len(labels)):
            return start, end
        return candidates[best]

    def _time_words(
        self,
        words: list[tuple[str, list[int]]],
        label_spans: list[tuple[int, int]],
        rows: list[int],
        alignment_logits: CohereAsrV2AlignmentLogits,
        attention_mask: "torch.Tensor",
        split: int = 1,
    ) -> tuple[list[tuple[str, float, float]], str | None]:
        """
        Each word's start and end in seconds, from the spans of its labels on the spectrogram frames of `rows`, taken as
        one sequence. Check for labels aligned to omitted speech before refining the word's boundaries with the
        optional word boundary head. Also returns what went wrong (`None` if nothing did).
        """
        hop_duration = self.feature_extractor.hop_length / self.feature_extractor.sampling_rate
        lengths = attention_mask[rows].sum(-1).tolist()
        label_spans = iter(label_spans)
        word_spans = []  # each word's first spectrogram frame and its end
        for word, word_labels in words:
            spans = [next(label_spans) for _ in word_labels]
            if len(spans) > 1 and split == 1 and self.word_boundary_window_frames > 0:
                span = self._realign_word(word_labels, spans, alignment_logits.word_timestamp_logits, rows, lengths)
                word_spans.append((word, *span))
            elif spans:
                word_spans.append((word, spans[0][0], spans[-1][1]))
        # the head's last frame can pass the end of the audio
        ctc_timed = [
            (word, start * hop_duration, min(end, sum(lengths)) * hop_duration) for word, start, end in word_spans
        ]
        if alignment_logits.word_boundary_logits is None:
            return ctc_timed, None
        # log-sigmoid scores of a word starting and ending at each spectrogram frame, plus a repeated last position
        # where the last word can end
        scores = torch.cat([alignment_logits.word_boundary_logits[row, :length] for row, length in zip(rows, lengths)])
        scores = torch.nn.functional.logsigmoid(scores.detach().float()).cpu().numpy().astype(np.float64)
        scores = np.concatenate([scores, scores[-1:]])
        boundaries = _place_word_boundaries(
            scores[:, 0],
            scores[:, 1],
            [(start, end) for _, start, end in word_spans],
            window=self.word_boundary_window_frames,
            penalty=self.word_boundary_penalty,
            min_duration=self.word_boundary_min_duration_frames,
        )
        if boundaries is None:
            # no placement keeps every word long enough within its window (as in very fast speech): keep the CTC times
            return ctc_timed, (
                f"Infeasible word boundary placement: {len(word_spans)} words in {sum(lengths)} spectrogram frames "
                f"with `word_boundary_min_duration_frames={self.word_boundary_min_duration_frames}` and "
                f"`word_boundary_window_frames={self.word_boundary_window_frames}`; the words keep the word "
                "timestamp head's times."
            )
        timed = [
            (word, start * hop_duration, end * hop_duration)
            for (word, _, _), (start, end) in zip(word_spans, boundaries, strict=True)
        ]
        return timed, None

    def _split_words(self, text: str, no_space: bool) -> list[str]:
        """
        The words of `text` to time: split at the word-start marker by a `Metaspace` pre-tokenizer on the tokenizer's
        normalized text, or for text without spaces (Chinese and Japanese), where tokens are timed, the tokenizer's
        pieces, with byte fallback pieces joined back into their characters.
        """
        if no_space:
            # a character outside the vocabulary is several byte fallback pieces ("<0xE6>", "<0x8D>", "<0xA8>"), which
            # only decode together: a run of them gives its characters, each one a word
            words, byte_pieces = [], []
            for piece in self.tokenizer.tokenize(text):
                word = self.tokenizer.convert_tokens_to_string([piece])
                if word == "\ufffd":
                    byte_pieces.append(piece)
                else:
                    words.extend(self.tokenizer.convert_tokens_to_string(byte_pieces))
                    words.append(word)
                    byte_pieces = []
            words.extend(self.tokenizer.convert_tokens_to_string(byte_pieces))
            return words
        splitter = pre_tokenizers.Metaspace(replacement=self.word_start_token, prepend_scheme="never", split=True)
        normalized = self.tokenizer.backend_tokenizer.normalizer.normalize_str(text)
        return [self.tokenizer.convert_tokens_to_string([word]) for word, _ in splitter.pre_tokenize_str(normalized)]

    def _map_to_ctc_labels(self, text: str, no_space: bool) -> list[tuple[str, list[int]]]:
        """Each word of `text` with its CTC labels (none for punctuation only)."""
        blank_id = self.alignment_tokenizer.convert_tokens_to_ids(self.word_start_token)
        words = []
        for word in self._split_words(text, no_space):
            # NFKC and casefold, as in the head's training (tokenizers' `Lowercase` keeps "ß")
            labels = self.alignment_tokenizer.encode(
                unicodedata.normalize("NFKC", word).casefold(), add_special_tokens=False
            )
            words.append((word, [label for label in labels if label != blank_id]))
        return words


__all__ = [
    "CohereAsrV2EncoderConfig",
    "CohereAsrV2DecoderConfig",
    "CohereAsrV2AlignmentHeadConfig",
    "CohereAsrV2Config",
    "CohereAsrV2PreTrainedModel",
    "CohereAsrV2Encoder",
    "CohereAsrV2Model",
    "CohereAsrV2ForConditionalGeneration",
    "CohereAsrV2AlignmentLogits",
    "CohereAsrV2Processor",
]
