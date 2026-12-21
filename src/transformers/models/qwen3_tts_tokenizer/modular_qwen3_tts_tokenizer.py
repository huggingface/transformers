# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Qwen3-TTS audio tokenizer (codec) model."""

import math
from dataclasses import dataclass

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...configuration_utils import PreTrainedConfig
from ...integrations import use_kernel_forward_from_hub
from ...modeling_utils import PreTrainedAudioTokenizerBase
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.type_validators import positive_int_field
from ..auto import AutoModel
from ..dac.modeling_dac import DacDecoderOutput
from ..mimi.configuration_mimi import MimiConfig
from ..mimi.modeling_mimi import (
    MimiEncoderModel,
    MimiEuclideanCodebook,
    MimiPreTrainedModel,
    MimiResidualVectorQuantizer,
    MimiSplitResidualVectorQuantizer,
    MimiVectorQuantization,
)
from ..qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniSnakeBeta
from ..qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
from ..qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeCausalConvNet,
    Qwen3OmniMoeCode2WavAttention,
    Qwen3OmniMoeCode2WavDecoderResidualUnit,
    Qwen3OmniMoeCode2WavLayerScale,
    Qwen3OmniMoeCode2WavTransformerLayer,
    Qwen3OmniMoeCode2WavTransformerModel,
    Qwen3OmniMoeConvNeXtBlock,
    rotate_half,
)
from ..vibevoice_acoustic_tokenizer.modeling_vibevoice_acoustic_tokenizer import (
    VibeVoiceAcousticTokenizerCausalConvTranspose1d,
)


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="Qwen/Qwen3-TTS-Tokenizer-12Hz")
@strict
class Qwen3TTSTokenizerQuantizerConfig(PreTrainedConfig):
    r"""
    num_quantizers (`int`, *optional*, defaults to 16):
        Total number of codebooks, semantic and acoustic.
    num_semantic_quantizers (`int`, *optional*, defaults to 1):
        Number of semantic codebooks, applied before the acoustic ones.
    vector_quantization_hidden_dimension (`int`, *optional*, defaults to 256):
        Dimension used within the vector quantizers.
    """

    model_type = "qwen3_tts_tokenizer_quantizer"
    base_config_key = "quantizer_config"

    codebook_size: int = 2048
    codebook_dim: int = 256
    num_quantizers: int = positive_int_field(default=16)
    num_semantic_quantizers: int = positive_int_field(default=1)
    vector_quantization_hidden_dimension: int = 256
    hidden_size: int = 512

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.num_semantic_quantizers > self.num_quantizers:
            raise ValueError(
                f"`num_semantic_quantizers` ({self.num_semantic_quantizers}) cannot exceed `num_quantizers` "
                f"({self.num_quantizers})."
            )


@auto_docstring(checkpoint="Qwen/Qwen3-TTS-Tokenizer-12Hz")
@strict
class Qwen3TTSTokenizerEncoderConfig(MimiConfig):
    r"""
    audio_channels (`int`, *optional*, defaults to 1):
        Number of channels in the audio data. Either 1 for mono or 2 for stereo.
    num_filters (`int`, *optional*, defaults to 64):
        Number of convolution kernels of first `Qwen3TTSTokenizerConv1d` down sampling layer.
    num_residual_layers (`int`,  *optional*, defaults to 1):
        Number of residual layers.
    upsampling_ratios (`Sequence[int]`, *optional*):
        Kernel size and stride ratios. The encoder uses downsampling ratios instead of upsampling ratios, hence it
        will use the ratios in the reverse order to the ones specified here. If not specified, will defaults to
        `[8, 6, 5, 4]`.
    last_kernel_size (`int`, *optional*, defaults to 3):
        Kernel size for the last convolution layer.
    residual_kernel_size (`int`, *optional*, defaults to 3):
        Kernel size for the residual layers.
    dilation_growth_rate (`int`, *optional*, defaults to 2):
        How much to increase the dilation with each layer.
    use_causal_conv (`bool`, *optional*, defaults to `True`):
        Whether to use fully causal convolution.
    pad_mode (`str`, *optional*, defaults to `"constant"`):
        Padding mode for the convolutions.
    compress (`int`, *optional*, defaults to 2):
        Reduced dimensionality in residual branches.
    use_conv_shortcut (`bool`, *optional*, defaults to `False`):
        Whether to use a convolutional layer as the 'skip' connection in the `Qwen3TTSTokenizerResnetBlock` block. If
        False, an identity function will be used, giving a generic residual connection.
    use_streaming (`bool`, *optional*, defaults to `False`):
        Whether the encoder streams by default: it then returns the padding cache and key-value cache to pass to the
        next call.
    """

    model_type = "qwen3_tts_tokenizer_encoder"
    base_config_key = "encoder_config"

    upsampling_ratios: list[int] | tuple[int, ...] | None = None

    codebook_size = AttributeError()
    codebook_dim = AttributeError()
    num_quantizers = AttributeError()
    num_semantic_quantizers = AttributeError()
    vector_quantization_hidden_dimension = AttributeError()
    trim_right_ratio = AttributeError()
    upsample_groups = AttributeError()
    use_cache = AttributeError()
    tie_word_embeddings = AttributeError()
    # a half has no halves, as for `MimiEncoderConfig`
    encoder_config = None
    decoder_config = None

    def __post_init__(self, **kwargs):
        self.upsampling_ratios = self.upsampling_ratios if self.upsampling_ratios else [8, 6, 5, 4]
        self.head_dim = self.head_dim or self.hidden_size // self.num_attention_heads
        PreTrainedConfig.__post_init__(self, **kwargs)

    @property
    def frame_rate(self) -> float:
        return self.sampling_rate / self.frame_size

    def validate_architecture(self):
        raise AttributeError("Not needed for Qwen3TTSTokenizer")

    def num_codebooks(self):
        raise AttributeError("Not needed for Qwen3TTSTokenizer")

    def to_dict(self):
        raise AttributeError("Use PreTrainedConfig serialization")


@auto_docstring(checkpoint="Qwen/Qwen3-TTS-Tokenizer-12Hz")
@strict
class Qwen3TTSTokenizerDecoderConfig(Qwen3OmniMoeCode2WavConfig):
    r"""
    upsample_rates (`Tuple[int]`, *optional*, defaults to `(8, 5, 4, 3)`):
        Rate at which features are upsampled in the final waveform synthesis stage.
    upsampling_ratios (`Tuple[int]`, *optional*, defaults to `(2, 2)`):
        Ratios used in transposed convolutional layers to progressively upsample feature maps to waveform.
    decoder_dim (`int`, *optional*, defaults to 1536):
        Final dimensionality of the decoder's output before waveform generation.
    codebook_dim (`int`, *optional*, defaults to 512):
        Width of the continuous representation passed to the decoder, not the quantizer's codebook embedding dimension.
    latent_dim (`int`, *optional*, defaults to 1024):
        Latent dimension used between pre-conv and transformer.
    decoder_chunk_size (`int`, *optional*, defaults to 300):
        Number of frames the decoder processes per chunk.
    decoder_left_context_size (`int`, *optional*, defaults to 25):
        Number of preceding frames prepended to each decoder chunk as context and dropped from its output.
    """

    model_type = "qwen3_tts_tokenizer_decoder"
    base_config_key = "decoder_config"

    hidden_size: int = 512
    intermediate_size: int = 1024
    head_dim: int = 64
    codebook_dim: int = 512
    latent_dim: int = 1024
    decoder_chunk_size: int = 300
    decoder_left_context_size: int = 25

    codebook_size = AttributeError()
    num_quantizers = AttributeError()

    @property
    def frame_size(self) -> int:
        """Number of audio samples per code frame."""
        return math.prod(self.upsample_rates) * math.prod(self.upsampling_ratios)


@auto_docstring(checkpoint="Qwen/Qwen3-TTS-Tokenizer-12Hz")
@strict
class Qwen3TTSTokenizerConfig(PreTrainedConfig):
    r"""
    encoder_config (`dict` or `Qwen3TTSTokenizerEncoderConfig`, *optional*):
        Configuration of the encoder (SEANet encoder, encoder transformer and downsampling).
    decoder_config (`dict` or `Qwen3TTSTokenizerDecoderConfig`, *optional*):
        Configuration of the decoder (pre-transformer, upsampling and waveform synthesis).
    quantizer_config (`dict` or `Qwen3TTSTokenizerQuantizerConfig`, *optional*):
        Configuration of the split residual vector quantizer (semantic codebooks first, then acoustic ones). When not
        given, it is read from the original checkpoint's layout, which keeps the quantizer settings in
        `decoder_config`.
    """

    model_type = "qwen3_tts_tokenizer_12hz"
    sub_configs_defaults = {
        "encoder_config": Qwen3TTSTokenizerEncoderConfig,
        "decoder_config": Qwen3TTSTokenizerDecoderConfig,
        "quantizer_config": Qwen3TTSTokenizerQuantizerConfig,
    }

    encoder_config: dict | PreTrainedConfig | None = None
    decoder_config: dict | PreTrainedConfig | None = None
    quantizer_config: dict | PreTrainedConfig | None = None

    def __post_init__(self, **kwargs):
        # The original checkpoint has no `quantizer_config`: the quantizer's settings sit in `decoder_config`, along
        # with `encoder_valid_num_quantizers` and the settings of the encoder's own copy of the quantizer, which is not
        # loaded. Move them to `quantizer_config`, so that the settings are read from the checkpoint and saved once.
        encoder_valid_num_quantizers = kwargs.pop("encoder_valid_num_quantizers", None)
        if isinstance(self.encoder_config, dict):
            encoder_quantizer_keys = (
                "codebook_size",
                "codebook_dim",
                "num_quantizers",
                "num_semantic_quantizers",
                "vector_quantization_hidden_dimension",
            )
            self.encoder_config = {
                key: value for key, value in self.encoder_config.items() if key not in encoder_quantizer_keys
            }
        if isinstance(self.decoder_config, dict) and "num_quantizers" in self.decoder_config:
            decoder_config = dict(self.decoder_config)
            # the original builds its quantizer from these, and ignores the last two
            codebook_size = decoder_config.pop("codebook_size", None)
            num_quantizers = decoder_config.pop("num_quantizers")
            num_semantic_quantizers = decoder_config.pop("num_semantic_quantizers", None)
            decoder_config.pop("semantic_codebook_size", None)
            decoder_config.pop("vector_quantization_hidden_dimension", None)
            if self.quantizer_config is None:
                # the quantizer projects to and from the decoder's input width, with codebooks of half that width
                input_width = decoder_config.get("codebook_dim", Qwen3TTSTokenizerDecoderConfig.codebook_dim)
                quantizer_config = {
                    "num_quantizers": num_quantizers,
                    "codebook_dim": input_width // 2,
                    "vector_quantization_hidden_dimension": input_width // 2,
                    "hidden_size": input_width,
                }
                if codebook_size is not None:
                    quantizer_config["codebook_size"] = codebook_size
                if num_semantic_quantizers is not None:
                    quantizer_config["num_semantic_quantizers"] = num_semantic_quantizers
                self.quantizer_config = quantizer_config
            self.decoder_config = decoder_config

        super().__post_init__(**kwargs)

        if (
            encoder_valid_num_quantizers is not None
            and encoder_valid_num_quantizers != self.quantizer_config.num_quantizers
        ):
            raise ValueError(
                f"`encoder_valid_num_quantizers` ({encoder_valid_num_quantizers}) must equal the decoder's "
                f"`num_quantizers` ({self.quantizer_config.num_quantizers}): the codec encodes and decodes with one "
                "quantizer."
            )

    @property
    def frame_size(self) -> int:
        """Number of audio samples per code frame."""
        return self.decoder_config.frame_size


class Qwen3TTSTokenizerCausalConvNet(Qwen3OmniMoeCausalConvNet):
    pass


class Qwen3TTSTokenizerCausalConvTranspose1d(VibeVoiceAcousticTokenizerCausalConvTranspose1d):
    pass


class Qwen3TTSTokenizerConvNeXtBlock(Qwen3OmniMoeConvNeXtBlock):
    pass


@auto_docstring
@dataclass
class Qwen3TTSTokenizerEncoderOutput(ModelOutput):
    r"""
    audio_codes (`torch.LongTensor` of shape `(batch_size, codes_length, num_quantizers)`):
        Discrete code indices computed using `model.encode`.
    audio_codes_mask (`torch.Tensor` of shape `(batch_size, codes_length)`, *optional*):
        Downsampled `padding_mask` indicating the valid frames in `audio_codes`.
    hidden_states (`tuple(torch.Tensor)`, *optional*, returned when `output_hidden_states=True`):
        Hidden states of the encoder transformer at the output of each layer plus its input, at the SEANet frame rate.
    attentions (`tuple(torch.Tensor)`, *optional*, returned when `output_attentions=True`):
        Attention weights of each encoder transformer layer.
    """

    audio_codes: torch.LongTensor | None = None
    audio_codes_mask: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class Qwen3TTSTokenizerDecoderOutput(DacDecoderOutput):
    pass


@auto_docstring
@dataclass
class Qwen3TTSTokenizerOutput(ModelOutput):
    r"""
    audio_values (`torch.FloatTensor` of shape `(batch_size, sequence_length)`):
        Decoded audio waveform, truncated to the input length.
    audio_codes (`torch.LongTensor` of shape `(batch_size, codes_length, num_quantizers)`):
        Discrete code indices computed using `model.encode`.
    audio_codes_mask (`torch.Tensor` of shape `(batch_size, codes_length)`, *optional*):
        Downsampled `padding_mask` indicating the valid frames in `audio_codes`.
    hidden_states (`tuple(torch.Tensor)`, *optional*, returned when `output_hidden_states=True`):
        Hidden states of the encoder transformer at the output of each layer plus its input.
    attentions (`tuple(torch.Tensor)`, *optional*, returned when `output_attentions=True`):
        Attention weights of each encoder transformer layer.
    """

    audio_values: torch.FloatTensor | None = None
    audio_codes: torch.LongTensor | None = None
    audio_codes_mask: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class Qwen3TTSTokenizerPreTrainedModel(MimiPreTrainedModel):
    base_model_prefix = "model"
    _can_compile_fullgraph = False

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen3TTSTokenizerSnakeBeta):
            init.zeros_(module.alpha)
            init.zeros_(module.beta)
        elif isinstance(module, Qwen3TTSTokenizerConvNeXtBlock):
            init.constant_(module.gamma, 1e-6)
        elif isinstance(module, Qwen3TTSTokenizerCode2WavLayerScale):
            init.constant_(module.scale, self.config.layer_scale_initial_scale)


class Qwen3TTSTokenizerSnakeBeta(Qwen2_5OmniSnakeBeta):
    pass


class Qwen3TTSTokenizerDecoderResidualUnit(Qwen3OmniMoeCode2WavDecoderResidualUnit):
    pass


class Qwen3TTSTokenizerEuclideanCodebook(MimiEuclideanCodebook):
    def __init__(self, config, epsilon: float = 1e-5):
        super().__init__(config, epsilon)
        # Not stored in the original checkpoint; `_init_weights` sets it.
        self.initialized = nn.Buffer(torch.tensor([True], dtype=torch.float32), persistent=False)


class Qwen3TTSTokenizerVectorQuantization(MimiVectorQuantization):
    def __init__(self, config: Qwen3TTSTokenizerQuantizerConfig):
        super().__init__(config)


class Qwen3TTSTokenizerResidualVectorQuantizer(MimiResidualVectorQuantizer):
    def __init__(self, config, num_quantizers: int | None = None):
        super().__init__(config, num_quantizers)
        del self.frame_rate


class Qwen3TTSTokenizerSplitResidualVectorQuantizer(MimiSplitResidualVectorQuantizer):
    def __init__(self, config):
        super().__init__(config)
        del self.frame_rate


# Mimi's encoder and the Qwen3-Omni decoder attention share this function, but only the latter's copy is
# kernel-decorated, which `use_kernelized_func` on the decoder attention requires.
@use_kernel_forward_from_hub("rotary_pos_emb")
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3TTSTokenizerCode2WavLayerScale(Qwen3OmniMoeCode2WavLayerScale):
    pass


class Qwen3TTSTokenizerCode2WavAttention(Qwen3OmniMoeCode2WavAttention):
    def __init__(self, config: Qwen3TTSTokenizerDecoderConfig, layer_idx):
        super().__init__(config, layer_idx)


class Qwen3TTSTokenizerCode2WavTransformerLayer(Qwen3OmniMoeCode2WavTransformerLayer):
    def __init__(self, config: Qwen3TTSTokenizerDecoderConfig, layer_idx):
        super().__init__(config, layer_idx)


class Qwen3TTSTokenizerDecoderTransformerModel(Qwen3OmniMoeCode2WavTransformerModel):
    config: Qwen3TTSTokenizerDecoderConfig

    def __init__(self, config: Qwen3TTSTokenizerDecoderConfig):
        super().__init__(config)


class Qwen3TTSTokenizerDecoderUpsampleLayer(nn.Module):
    """Upsampling stage of the decoder: a causal transposed convolution followed by a ConvNeXt block."""

    def __init__(self, config: Qwen3TTSTokenizerDecoderConfig, stage_idx: int):
        super().__init__()
        factor = config.upsampling_ratios[stage_idx]
        self.convtr = Qwen3TTSTokenizerCausalConvTranspose1d(
            config.latent_dim, config.latent_dim, factor, cache_key=f"decoder_upsample_{stage_idx}", stride=factor
        )
        self.convnext = Qwen3TTSTokenizerConvNeXtBlock(config.latent_dim)

    def forward(self, hidden_states):
        hidden_states = self.convtr(hidden_states)
        return self.convnext(hidden_states)


class Qwen3TTSTokenizerDecoderStem(nn.Module):
    """Maps the quantized latents to the waveform decoder's width: projection, transformer, and upsampling stages."""

    def __init__(self, config: Qwen3TTSTokenizerDecoderConfig):
        super().__init__()
        self.conv = Qwen3TTSTokenizerCausalConvNet(config.codebook_dim, config.latent_dim, kernel_size=3)
        self.input_proj = nn.Linear(config.latent_dim, config.hidden_size)
        self.transformer = Qwen3TTSTokenizerDecoderTransformerModel(config)
        self.output_proj = nn.Linear(config.hidden_size, config.latent_dim)
        self.upsample_layers = nn.ModuleList(
            [Qwen3TTSTokenizerDecoderUpsampleLayer(config, idx) for idx in range(len(config.upsampling_ratios))]
        )
        self.out_conv = Qwen3TTSTokenizerCausalConvNet(config.latent_dim, config.decoder_dim, kernel_size=7)

    def forward(self, hidden_states):
        hidden_states = self.conv(hidden_states).transpose(1, 2)
        hidden_states = self.input_proj(hidden_states)
        hidden_states = self.transformer(inputs_embeds=hidden_states).last_hidden_state
        hidden_states = self.output_proj(hidden_states).transpose(1, 2)
        for layer in self.upsample_layers:
            hidden_states = layer(hidden_states)
        return self.out_conv(hidden_states)


class Qwen3TTSTokenizerDecoderLayer(nn.Module):
    """Waveform decoder layer: activation, upsampling transposed convolution and dilated residual units."""

    def __init__(self, config: Qwen3TTSTokenizerDecoderConfig, layer_idx: int):
        super().__init__()
        in_dim = config.decoder_dim // 2**layer_idx
        out_dim = config.decoder_dim // 2 ** (layer_idx + 1)
        upsample_rate = config.upsample_rates[layer_idx]
        self.activation = Qwen3TTSTokenizerSnakeBeta(in_dim)
        self.convtr = Qwen3TTSTokenizerCausalConvTranspose1d(
            in_dim, out_dim, 2 * upsample_rate, cache_key=f"decoder_layer_{layer_idx}", stride=upsample_rate
        )
        self.residual_units = nn.ModuleList(
            [Qwen3TTSTokenizerDecoderResidualUnit(out_dim, dilation) for dilation in (1, 3, 9)]
        )

    def forward(self, hidden_states):
        hidden_states = self.convtr(self.activation(hidden_states))
        for unit in self.residual_units:
            hidden_states = unit(hidden_states)
        return hidden_states


class Qwen3TTSTokenizerDecoderHead(nn.Module):
    """Final activation and convolution to a mono waveform, clamped to [-1, 1]."""

    def __init__(self, config: Qwen3TTSTokenizerDecoderConfig):
        super().__init__()
        output_dim = config.decoder_dim // 2 ** len(config.upsample_rates)
        self.activation = Qwen3TTSTokenizerSnakeBeta(output_dim)
        self.conv = Qwen3TTSTokenizerCausalConvNet(output_dim, 1, kernel_size=7)

    def forward(self, hidden_states):
        return self.conv(self.activation(hidden_states)).clamp(min=-1, max=1)


@auto_docstring
class Qwen3TTSTokenizerDecoderModel(Qwen3TTSTokenizerPreTrainedModel):
    config: Qwen3TTSTokenizerDecoderConfig
    base_model_prefix = "decoder"
    _no_split_modules = ["Qwen3TTSTokenizerCode2WavTransformerLayer", "Qwen3TTSTokenizerDecoderLayer"]
    # The full checkpoint stores the quantizer under `decoder.`, as in the original.
    _keys_to_ignore_on_load_unexpected = [r"^encoder\.", r"^decoder\.quantizer\."]

    def __init__(self, config: Qwen3TTSTokenizerDecoderConfig):
        super().__init__(config)
        self.stem = Qwen3TTSTokenizerDecoderStem(config)
        self.conv_layers = nn.ModuleList(
            [Qwen3TTSTokenizerDecoderLayer(config, idx) for idx in range(len(config.upsample_rates))]
        )
        self.head = Qwen3TTSTokenizerDecoderHead(config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(self, latents) -> tuple | Qwen3TTSTokenizerDecoderOutput:
        r"""
        latents (`torch.FloatTensor` of shape `(batch_size, codebook_dim, sequence_length)`):
            Quantized continuous representation to decode into waveform values.
        """
        hidden_states = self.stem(latents)
        for layer in self.conv_layers:
            hidden_states = layer(hidden_states)
        return Qwen3TTSTokenizerDecoderOutput(audio_values=self.head(hidden_states).squeeze(1))


@auto_docstring(
    custom_intro="""
    The Qwen3TTSTokenizer encoder: Mimi's convolutional encoder, encoder transformer, and downsampling layer.
    """
)
class Qwen3TTSTokenizerEncoderModel(MimiEncoderModel):
    _keys_to_ignore_on_load_unexpected = [r"^decoder\.", r"^encoder\.quantizer\."]


@auto_docstring
class Qwen3TTSTokenizerModel(Qwen3TTSTokenizerPreTrainedModel, PreTrainedAudioTokenizerBase):
    config: Qwen3TTSTokenizerConfig
    _no_split_modules = ["Qwen3TTSTokenizerSplitResidualVectorQuantizer", "Qwen3TTSTokenizerTransformerLayer"]
    # The original checkpoint also stores the encoder's own copy of the quantizer, identical to `quantizer`.
    _keys_to_ignore_on_load_unexpected = [r"^encoder\.quantizer\."]

    def __init__(self, config: Qwen3TTSTokenizerConfig):
        super().__init__(config)
        self.encoder = AutoModel.from_config(config.encoder_config)
        self.decoder = AutoModel.from_config(config.decoder_config)
        self.quantizer = Qwen3TTSTokenizerSplitResidualVectorQuantizer(config.quantizer_config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def encode(
        self,
        input_values: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen3TTSTokenizerEncoderOutput:
        r"""
        input_values (`torch.Tensor` of shape `(batch_size, 1, sequence_length)`):
            Input audio waveform.
        padding_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Padding mask used to pad `input_values`.
        """
        encoder_outputs = self.encoder(input_values, return_dict=True, **kwargs)
        audio_codes = self.quantizer.encode(encoder_outputs.latents).permute(1, 2, 0)

        audio_codes_mask = None
        if padding_mask is not None:
            codes_length = self.encoder.get_encoded_length(padding_mask.sum(dim=-1)).to(padding_mask.device)
            frame_index = torch.arange(audio_codes.shape[1], device=padding_mask.device)
            audio_codes_mask = (frame_index < codes_length[:, None]).to(padding_mask.dtype)

        return Qwen3TTSTokenizerEncoderOutput(
            audio_codes=audio_codes,
            audio_codes_mask=audio_codes_mask,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    @can_return_tuple
    @auto_docstring
    def decode(
        self,
        audio_codes: torch.Tensor | None = None,
        latents: torch.Tensor | None = None,
    ) -> tuple | Qwen3TTSTokenizerDecoderOutput:
        r"""
        audio_codes (`torch.LongTensor` of shape `(batch_size, codes_length, num_quantizers)`, *optional*):
            Discrete code indices computed using `model.encode`. Takes precedence over `latents` if both are provided.
        latents (`torch.Tensor` of shape `(batch_size, codebook_dim, codes_length)`, *optional*):
            Quantized continuous representation, using the decoder's input width. Bypasses the quantizer when
            `audio_codes` is not provided.
        """
        if latents is None and audio_codes is None:
            raise ValueError("Either `latents` or `audio_codes` must be provided.")

        if audio_codes is not None:
            latents = self.quantizer.decode(audio_codes.transpose(1, 2))
        chunk_size = self.decoder.config.decoder_chunk_size
        left_context_size = self.decoder.config.decoder_left_context_size
        wavs = []
        start_index = 0
        while start_index < latents.shape[-1]:
            end_index = min(start_index + chunk_size, latents.shape[-1])
            context_size = left_context_size if start_index - left_context_size > 0 else start_index
            wav_chunk = self.decoder(latents[..., start_index - context_size : end_index]).audio_values
            wavs.append(wav_chunk[..., context_size * self.config.frame_size :])
            start_index = end_index
        audio_values = torch.cat(wavs, dim=-1)

        return Qwen3TTSTokenizerDecoderOutput(audio_values=audio_values)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_values: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen3TTSTokenizerOutput:
        r"""
        input_values (`torch.Tensor` of shape `(batch_size, 1, sequence_length)`):
            Input audio waveform.
        padding_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Padding mask used to pad `input_values`.
        """
        length = input_values.shape[-1]
        # the recorded hidden states and attentions are the encoder's, as for an encoder-decoder model's encoder outputs
        encoder_outputs = self.encode(input_values, padding_mask=padding_mask, return_dict=True, **kwargs)
        audio_values = self.decode(encoder_outputs.audio_codes, return_dict=True).audio_values[..., :length]

        return Qwen3TTSTokenizerOutput(
            audio_values=audio_values,
            audio_codes=encoder_outputs.audio_codes,
            audio_codes_mask=encoder_outputs.audio_codes_mask,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


__all__ = [
    "Qwen3TTSTokenizerConfig",
    "Qwen3TTSTokenizerEncoderConfig",
    "Qwen3TTSTokenizerDecoderConfig",
    "Qwen3TTSTokenizerQuantizerConfig",
    "Qwen3TTSTokenizerModel",
    "Qwen3TTSTokenizerEncoderModel",
    "Qwen3TTSTokenizerDecoderModel",
    "Qwen3TTSTokenizerPreTrainedModel",
]
