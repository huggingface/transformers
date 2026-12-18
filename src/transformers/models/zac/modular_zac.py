# Copyright 2026 Zyphra and The HuggingFace Inc. team. All rights reserved.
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
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torchaudio
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...activations import ACT2FN
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...masking_utils import create_causal_mask, sliding_window_overlay
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import PreTrainedAudioTokenizerBase, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import maybe_autocast, merge_with_config_defaults
from ...utils.import_utils import requires
from ...utils.output_capturing import capture_outputs
from ...utils.type_validators import interval, positive_int_field
from ..auto import AutoConfig, AutoModel
from ..dac.modeling_dac import (
    DacEncoderBlock,
    DacResidualUnit,
    DacResidualVectorQuantizer,
    DacVectorQuantize,
    Snake1d,
)
from ..liquid_codec.modeling_liquid_codec import (
    LiquidCodecEncoderOutput,
    LiquidCodecISTFTHead,
    LiquidCodecOutput,
)
from ..mimi.modeling_mimi import (
    MimiAttention,
    MimiLayerScale,
    MimiMLP,
    MimiPreTrainedModel,
    MimiRotaryEmbedding,
    MimiTransformerLayer,
)


@auto_docstring(checkpoint="Zyphra/ZAC-1")
@strict
class ZacEncoderConfig(PreTrainedConfig):
    r"""
    semantic_model_config (`Union[dict, Wav2Vec2BertConfig]`, *optional*):
        Configuration of the frozen Wav2Vec2-BERT 2.0 teacher (its first 16 layers), whose features feed the semantic
        codebook.
    subsampling_conv_channels (`int`, *optional*, defaults to 64):
        Channels of the first causal convolution of the subsampler; they double at each convolutional block.
    downsampling_ratios (`list[int]`, *optional*, defaults to `[2, 4]`):
        Strides of the convolutional blocks of the subsampler.
    patch_sizes (`list[int]`, *optional*, defaults to `[23, 2, 2, 2, 2]`):
        Downsampling of each transformer stage: it merges `patch_size` consecutive frames into one.
    hidden_sizes (`list[int]`, *optional*, defaults to `[768, 768, 768, 768, 1280]`):
        Hidden width of each transformer stage. A stage narrows its output to the width the next one merges
        (`hidden_sizes[i + 1] // patch_sizes[i + 1]`), the last one to `latent_size`.
    depths (`list[int]`, *optional*, defaults to `[12, 12, 12, 12, 32]`):
        Number of layers of each transformer stage.
    sliding_windows (`list[int]`, *optional*, defaults to `[480, 480, 480, 300, 150]`):
        Causal attention window (in frames of the stage) of each transformer stage.
    latent_size (`int`, *optional*, defaults to 1024):
        Width of the acoustic latents the encoder returns.
    mlp_ratio (`int`, *optional*, defaults to 4):
        Ratio of the MLP hidden size to the hidden width of a transformer stage.
    semantic_hidden_size (`int`, *optional*, defaults to 768):
        Width of the semantic adapter, and of the semantic latents it returns.
    semantic_adapter_intermediate_size (`int`, *optional*, defaults to 2048):
        Hidden size of the ConvNeXt blocks of the semantic adapter.
    semantic_adapter_num_layers (`int`, *optional*, defaults to 4):
        Number of ConvNeXt blocks of the semantic adapter.
    chunk_length (`int`, *optional*, defaults to 300):
        The encoder runs on chunks of `chunk_length` code frames (20 s), one every `chunk_stride` frames. The first
        `chunk_length - chunk_stride` frames of every chunk after the first repeat the end of the previous chunk: they
        are left context and their codes are dropped.
    chunk_stride (`int`, *optional*, defaults to 150):
        Number of code frames between the starts of two consecutive chunks (10 s).
    semantic_chunk_length (`int`, *optional*, defaults to 999):
        Number of teacher feature frames per chunk (rows of `input_features` per chunk, from [`ZacFeatureExtractor`]).
    frame_rate (`int`, *optional*, defaults to 15):
        Number of code frames per second. With the downsampling, it sets the rate the encoder runs at internally
        (`internal_sampling_rate`): the input audio, at `sampling_rate`, is resampled to it.
    """

    model_type = "zac_encoder"
    base_config_key = "encoder_config"
    sub_configs_defaults = {
        "semantic_model_config": SubConfigSpec(
            config_class=AutoConfig, model_type="wav2vec2-bert", init_kwargs={"num_hidden_layers": 16}
        ),
    }

    semantic_model_config: dict | PreTrainedConfig | None = None
    subsampling_conv_channels: int = positive_int_field(default=64)
    downsampling_ratios: list[int] | tuple[int, ...] = (2, 4)
    patch_sizes: list[int] | tuple[int, ...] = (23, 2, 2, 2, 2)
    hidden_sizes: list[int] | tuple[int, ...] = (768, 768, 768, 768, 1280)
    depths: list[int] | tuple[int, ...] = (12, 12, 12, 12, 32)
    sliding_windows: list[int] | tuple[int, ...] = (480, 480, 480, 300, 150)
    latent_size: int = positive_int_field(default=1024)
    head_dim: int = positive_int_field(default=64)
    mlp_ratio: int = positive_int_field(default=4)
    max_position_embeddings: int = positive_int_field(default=8192)
    rope_parameters: RopeParameters | dict | None = None
    hidden_act: str = "gelu"
    norm_eps: float = interval(min=0.0)(default=1e-5)
    layer_scale_initial_scale: float = 0.01
    attention_dropout: float | int = interval(min=0.0, max=1.0)(default=0.0)
    attention_bias: bool = False
    semantic_hidden_size: int = positive_int_field(default=768)
    semantic_adapter_intermediate_size: int = positive_int_field(default=2048)
    semantic_adapter_num_layers: int = positive_int_field(default=4)
    chunk_length: int = positive_int_field(default=300)
    chunk_stride: int = positive_int_field(default=150)
    semantic_chunk_length: int = positive_int_field(default=999)
    sampling_rate: int = positive_int_field(default=44100)
    frame_rate: int = positive_int_field(default=15)
    initializer_range: float = interval(min=0.0, max=1.0)(default=0.02)

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        num_stages = len(self.hidden_sizes)
        if not len(self.patch_sizes) == len(self.depths) == len(self.sliding_windows) == num_stages:
            raise ValueError(
                "`patch_sizes`, `hidden_sizes`, `depths` and `sliding_windows` need one value per transformer stage."
            )
        if any(size % patch_size for size, patch_size in zip(self.hidden_sizes[1:], self.patch_sizes[1:])):
            raise ValueError(
                f"A stage merges `patch_size` frames of the previous one into its hidden width: `hidden_sizes` "
                f"{self.hidden_sizes} must divide by `patch_sizes` {self.patch_sizes} from the second stage on."
            )
        if self.chunk_stride > self.chunk_length:
            raise ValueError(
                f"`chunk_stride` ({self.chunk_stride}) can't exceed `chunk_length` ({self.chunk_length}): the chunks "
                "would leave gaps."
            )

    @property
    def output_sizes(self) -> list[int]:
        """Output width of each transformer stage: the width the next stage merges, then the latents."""
        merged = [size // patch_size for size, patch_size in zip(self.hidden_sizes[1:], self.patch_sizes[1:])]
        return [*merged, self.latent_size]

    @property
    def input_sizes(self) -> list[int]:
        """
        Width of the frames each transformer stage merges, after merging: the subsampler's channels, then the
        output of the previous stage, times the patch size.
        """
        channels = [self.subsampling_conv_channels * 2 ** len(self.downsampling_ratios), *self.output_sizes[:-1]]
        return [size * patch_size for size, patch_size in zip(channels, self.patch_sizes)]

    @property
    def hop_length(self) -> int:
        """Number of `internal_sampling_rate` samples per code frame."""
        return math.prod(self.downsampling_ratios) * math.prod(self.patch_sizes)

    @property
    def internal_sampling_rate(self) -> int:
        """Sampling rate the encoder runs at, after the input audio is resampled from `sampling_rate`."""
        return self.frame_rate * self.hop_length


@auto_docstring(checkpoint="Zyphra/ZAC-1")
@strict
class ZacDecoderConfig(PreTrainedConfig):
    r"""
    latent_size (`int`, *optional*, defaults to 1024):
        Width of the latents the decoder takes.
    upsampling_ratios (`list[int]`, *optional*, defaults to `[2, 2, 2, 2]`):
        Upsampling at the end of each transformer stage but the last: it splits each frame into `upsampling_ratio`
        frames.
    hidden_sizes (`list[int]`, *optional*, defaults to `[1280, 768, 768, 768, 768]`):
        Hidden width of each transformer stage.
    depths (`list[int]`, *optional*, defaults to `[2, 2, 2, 2, 2]`):
        Number of layers of each transformer stage (`[2, 2, 2, 2, 2]` for the `keep2_plain` decoder,
        `[32, 12, 12, 12, 12]` for `full_mr`).
    sliding_windows (`list[int]`, *optional*, defaults to `[150, 300, 480, 480, 480]`):
        Causal attention window (in frames of the stage) of each transformer stage.
    mlp_ratio (`int`, *optional*, defaults to 4):
        Ratio of the MLP hidden size to the hidden width of a transformer stage.
    head_num_layers (`int`, *optional*, defaults to 8):
        Number of ConvNeXt blocks of the iSTFT head.
    head_intermediate_size (`int`, *optional*, defaults to 2048):
        Hidden size of the ConvNeXt blocks of the iSTFT head.
    istft_hop_length (`int`, *optional*, defaults to 184):
        Hop length of the iSTFT branches of the head, in `internal_sampling_rate` samples.
    istft_n_ffts (`list[int]`, *optional*, defaults to `[736, 2208]`):
        FFT size of each iSTFT branch of the head.
    frame_rate (`int`, *optional*, defaults to 15):
        Number of code frames per second. With the upsampling, it sets the rate the decoder runs at internally
        (`internal_sampling_rate`), resampled to `sampling_rate` at the output.
    """

    model_type = "zac_decoder"
    base_config_key = "decoder_config"

    latent_size: int = positive_int_field(default=1024)
    upsampling_ratios: list[int] | tuple[int, ...] = (2, 2, 2, 2)
    hidden_sizes: list[int] | tuple[int, ...] = (1280, 768, 768, 768, 768)
    depths: list[int] | tuple[int, ...] = (2, 2, 2, 2, 2)
    sliding_windows: list[int] | tuple[int, ...] = (150, 300, 480, 480, 480)
    head_dim: int = positive_int_field(default=64)
    mlp_ratio: int = positive_int_field(default=4)
    max_position_embeddings: int = positive_int_field(default=8192)
    rope_parameters: RopeParameters | dict | None = None
    hidden_act: str = "gelu"
    norm_eps: float = interval(min=0.0)(default=1e-5)
    layer_scale_initial_scale: float = 0.01
    attention_dropout: float | int = interval(min=0.0, max=1.0)(default=0.0)
    attention_bias: bool = False
    head_num_layers: int = positive_int_field(default=8)
    head_intermediate_size: int = positive_int_field(default=2048)
    istft_hop_length: int = positive_int_field(default=184)
    istft_n_ffts: list[int] | tuple[int, ...] = (736, 2208)
    sampling_rate: int = positive_int_field(default=44100)
    frame_rate: int = positive_int_field(default=15)
    initializer_range: float = interval(min=0.0, max=1.0)(default=0.02)

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        # the sliding window of each layer's stage, read by `DynamicCache(config=...)`; always derived from
        # `sliding_windows`, so a saved copy never overrides it
        layer_windows = [window for window, depth in zip(self.sliding_windows, self.depths) for _ in range(depth)]
        kwargs["per_layer_config"] = {
            layer_idx: {"sliding_window": window} for layer_idx, window in enumerate(layer_windows)
        }
        super().__post_init__(**kwargs)

    @property
    def num_hidden_layers(self) -> int:
        """Number of transformer layers over all the stages."""
        return sum(self.depths)

    @property
    def layer_types(self) -> list[str]:
        return ["sliding_attention"] * self.num_hidden_layers

    def validate_architecture(self):
        num_stages = len(self.hidden_sizes)
        if not len(self.depths) == len(self.sliding_windows) == num_stages:
            raise ValueError("`hidden_sizes`, `depths` and `sliding_windows` need one value per transformer stage.")
        if len(self.upsampling_ratios) != num_stages - 1:
            raise ValueError(
                f"`upsampling_ratios` needs one value per transformer stage but the last ({num_stages - 1}), got "
                f"{self.upsampling_ratios}."
            )
        if any(size % ratio for size, ratio in zip(self.hidden_sizes, self.upsampling_ratios)):
            raise ValueError(
                f"A stage splits its frames along its hidden width: `hidden_sizes` {self.hidden_sizes} must divide by "
                f"`upsampling_ratios` {self.upsampling_ratios}."
            )

    @property
    def input_sizes(self) -> list[int]:
        """Input width of each transformer stage: the latents, then the upsampled output of the previous stage."""
        return [self.latent_size, *(size // ratio for size, ratio in zip(self.hidden_sizes, self.upsampling_ratios))]

    @property
    def hop_length(self) -> int:
        """Number of `internal_sampling_rate` samples per code frame."""
        return math.prod(self.upsampling_ratios) * self.istft_hop_length

    @property
    def internal_sampling_rate(self) -> int:
        """Sampling rate the decoder runs at, before its output is resampled to `sampling_rate`."""
        return self.frame_rate * self.hop_length


@auto_docstring(checkpoint="Zyphra/ZAC-1")
@strict
class ZacConfig(PreTrainedConfig):
    r"""
    encoder_config (`dict` or [`ZacEncoderConfig`], *optional*):
        Encoder config. `None`: no encoder (`from_pretrained(..., encoder_config=None)` loads the decoder only).
    decoder_config (`dict` or [`ZacDecoderConfig`], *optional*):
        Decoder config. `None`: no decoder (`from_pretrained(..., decoder_config=None)` loads the encoder only).
    frame_rate (`int`, *optional*, defaults to 15):
        Number of code frames per second.
    num_codebooks (`int`, *optional*, defaults to 10):
        Number of codebooks: one semantic codebook followed by `num_codebooks - 1` acoustic residual codebooks.
    latent_size (`int`, *optional*, defaults to 1024):
        Width of the acoustic latents: the output of the encoder, the acoustic codebooks and the input of the decoder.
    semantic_hidden_size (`int`, *optional*, defaults to 768):
        Width of the semantic latents, of the semantic codebook and of the semantic head.
    semantic_head_intermediate_size (`int`, *optional*, defaults to 2048):
        Hidden size of the ConvNeXt blocks of the semantic head.
    semantic_head_num_layers (`int`, *optional*, defaults to 4):
        Number of ConvNeXt blocks of the semantic head.

    Example:

    ```python
    >>> from transformers import ZacConfig, ZacModel

    >>> # Initializing a ZAC-1 configuration
    >>> configuration = ZacConfig()

    >>> # Initializing a model (with random weights) from the configuration
    >>> model = ZacModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```
    """

    model_type = "zac"
    sub_configs_defaults = {
        "encoder_config": SubConfigSpec(config_class=ZacEncoderConfig, optional=True),
        "decoder_config": SubConfigSpec(config_class=ZacDecoderConfig, optional=True),
    }

    encoder_config: dict | PreTrainedConfig | None = field(default_factory=dict)
    decoder_config: dict | PreTrainedConfig | None = field(default_factory=dict)
    sampling_rate: int = positive_int_field(default=44100)
    frame_rate: int = positive_int_field(default=15)
    num_codebooks: int = positive_int_field(default=10)
    codebook_size: int = positive_int_field(default=4096)
    codebook_dim: int = positive_int_field(default=8)
    latent_size: int = positive_int_field(default=1024)
    semantic_hidden_size: int = positive_int_field(default=768)
    semantic_head_intermediate_size: int = positive_int_field(default=2048)
    semantic_head_num_layers: int = positive_int_field(default=4)
    initializer_range: float = interval(min=0.0, max=1.0)(default=0.02)

    @property
    def hop_length(self) -> int:
        """Number of `sampling_rate` samples per code frame."""
        return self.sampling_rate // self.frame_rate

    def validate_architecture(self):
        encoder_config, decoder_config = self.encoder_config, self.decoder_config
        if encoder_config is None and decoder_config is None:
            raise ValueError("The codec needs at least one of `encoder_config` and `decoder_config`.")
        if self.sampling_rate % self.frame_rate:
            raise ValueError(
                f"A code frame must be a whole number of samples: `sampling_rate={self.sampling_rate}` must divide by "
                f"`frame_rate={self.frame_rate}`."
            )
        if isinstance(encoder_config, PreTrainedConfig) and (
            encoder_config.sampling_rate,
            encoder_config.frame_rate,
        ) != (self.sampling_rate, self.frame_rate):
            raise ValueError(
                f"The encoder must take `frame_rate={self.frame_rate}` frames per second at `sampling_rate="
                f"{self.sampling_rate}`, got `frame_rate={encoder_config.frame_rate}` and `sampling_rate="
                f"{encoder_config.sampling_rate}`."
            )
        if isinstance(encoder_config, PreTrainedConfig) and (
            encoder_config.latent_size,
            encoder_config.semantic_hidden_size,
        ) != (self.latent_size, self.semantic_hidden_size):
            raise ValueError(
                f"The encoder must return latents of `latent_size={self.latent_size}` and semantic latents of "
                f"`semantic_hidden_size={self.semantic_hidden_size}`, got `latent_size={encoder_config.latent_size}` "
                f"and `semantic_hidden_size={encoder_config.semantic_hidden_size}`."
            )
        if isinstance(decoder_config, PreTrainedConfig):
            if decoder_config.latent_size != self.latent_size:
                raise ValueError(
                    f"The decoder must take latents of `latent_size={self.latent_size}`, got `latent_size="
                    f"{decoder_config.latent_size}`."
                )
            if (decoder_config.sampling_rate, decoder_config.frame_rate) != (self.sampling_rate, self.frame_rate):
                raise ValueError(
                    f"The decoder must return `frame_rate={self.frame_rate}` frames per second at `sampling_rate="
                    f"{self.sampling_rate}`, got `frame_rate={decoder_config.frame_rate}` and `sampling_rate="
                    f"{decoder_config.sampling_rate}`."
                )
        if (
            isinstance(encoder_config, PreTrainedConfig)
            and isinstance(decoder_config, PreTrainedConfig)
            and encoder_config.hop_length != decoder_config.hop_length
        ):
            raise ValueError(
                f"The encoder and the decoder must have the same number of samples per frame, got "
                f"{encoder_config.hop_length} and {decoder_config.hop_length}."
            )


@auto_docstring
@dataclass
class ZacOutput(LiquidCodecOutput):
    r"""
    audio_values (`torch.FloatTensor` of shape `(batch_size, num_frames * hop_length)`):
        Reconstructed audio.
    audio_values_mask (`torch.BoolTensor` of shape `(batch_size, num_frames * hop_length)`, *optional*, returned
    with an `audio_codes_mask`):
        Samples decoded from the valid frames of each clip.
    audio_codes (`torch.LongTensor` of shape `(batch_size, num_codebooks, num_frames)`):
        Codes: codebook 0 is semantic, codebooks 1+ are acoustic.
    audio_codes_mask (`torch.LongTensor` of shape `(batch_size, num_frames)`, *optional*):
        Valid frames of each clip, as given.
    hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True`):
        Hidden states of the encoder's transformer stages, one per chunk, at the output of each layer plus its input.
    attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True`):
        Attention weights of each attention layer of the encoder's transformer stages, one per chunk.
    """


@auto_docstring
@dataclass
class ZacEncoderModelOutput(ModelOutput):
    r"""
    acoustic_latents (`torch.FloatTensor` of shape `(batch_size, latent_size, num_frames)`):
        Acoustic latents, one per code frame.
    semantic_latents (`torch.FloatTensor` of shape `(batch_size, semantic_hidden_size, num_frames)`):
        Semantic latents: the teacher features averaged onto the code frames, through the semantic adapter.
    hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True`):
        Hidden states of the transformer stages at the output of each layer plus its input.
    attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True`):
        Attention weights of each attention layer of the transformer stages.
    """

    acoustic_latents: torch.FloatTensor | None = None
    semantic_latents: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None


@auto_docstring
@dataclass
class ZacEncoderOutput(LiquidCodecEncoderOutput):
    r"""
    audio_codes (`torch.LongTensor` of shape `(batch_size, num_codebooks, num_frames)`):
        Codes: codebook 0 is semantic, codebooks 1+ are acoustic. Padded frames are 0.
    audio_codes_mask (`torch.LongTensor` of shape `(batch_size, num_frames)`, *optional*):
        Valid frames of each clip, as given.
    hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True`):
        Hidden states of the encoder's transformer stages, one per chunk, at the output of each layer plus its input.
    attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True`):
        Attention weights of each attention layer of the encoder's transformer stages, one per chunk.
    """


@auto_docstring
@dataclass
class ZacDecoderOutput(ModelOutput):
    r"""
    audio_values (`torch.FloatTensor` of shape `(batch_size, num_frames * hop_length)`):
        Decoded audio, float32, at the codec's `sampling_rate`.
    audio_values_mask (`torch.BoolTensor` of shape `(batch_size, num_frames * hop_length)`, *optional*, returned
    with an `audio_codes_mask`):
        Samples decoded from the valid frames of each clip.
    hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True`):
        Hidden states of the decoder's transformer stages at the output of each layer plus its input.
    attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True`):
        Attention weights of each attention layer of the decoder's transformer stages.
    """

    audio_values: torch.FloatTensor | None = None
    audio_values_mask: torch.BoolTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None


class ZacCausalConv1d(nn.Module):
    """Conv1d with causal padding: left only, so the output never sees later samples."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, dilation=dilation, groups=groups)
        self.left_pad = (kernel_size - 1) * dilation - (stride - 1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.conv(nn.functional.pad(hidden_states, (self.left_pad, 0)))


# Differs from the parent: causal first convolution (left-only padding), so the output keeps the input length
class ZacResidualUnit(DacResidualUnit):
    def __init__(self, dimension: int, dilation: int):
        super().__init__(dimension, dilation)
        del pad  # noqa: F821
        self.conv1 = ZacCausalConv1d(dimension, dimension, kernel_size=7, dilation=dilation)


# Differs from the parent: causal downsampling convolution, width from `subsampling_conv_channels`
class ZacEncoderBlock(DacEncoderBlock):
    def __init__(self, config: ZacEncoderConfig, stride: int = 1, stride_index: int = 1):
        super().__init__(config, stride, stride_index)
        dimension = config.subsampling_conv_channels * 2**stride_index
        self.conv1 = ZacCausalConv1d(dimension // 2, dimension, kernel_size=2 * stride, stride=stride)


class ZacConvNeXtBlock(nn.Module):
    """Causal ConvNeXt block: a depthwise causal convolution, then a layer norm and an MLP over the channels."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.dwconv = ZacCausalConv1d(hidden_size, hidden_size, kernel_size=7, groups=hidden_size)
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.pwconv1 = nn.Linear(hidden_size, intermediate_size)
        self.act_fn = ACT2FN["gelu"]
        self.pwconv2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.dwconv(hidden_states).transpose(1, 2)
        hidden_states = self.norm(hidden_states)
        hidden_states = self.pwconv1(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.pwconv2(hidden_states)
        return residual + hidden_states.transpose(1, 2)


class ZacRotaryEmbedding(MimiRotaryEmbedding):
    pass


# Differs from the parent: hidden size, head count and sliding window are per stage
class ZacAttention(MimiAttention):
    """Causal sliding-window attention of one encoder or decoder transformer stage."""

    def __init__(self, config: ZacEncoderConfig | ZacDecoderConfig, stage_idx: int, layer_idx: int):
        super().__init__(config, layer_idx)
        self.hidden_size = config.hidden_sizes[stage_idx]
        self.num_heads = self.hidden_size // config.head_dim
        self.num_key_value_heads = self.num_heads
        self.sliding_window = config.sliding_windows[stage_idx]


# Differs from the parent: per-stage width, intermediate size `mlp_ratio * hidden_size`
class ZacMLP(MimiMLP):
    def __init__(self, config: ZacEncoderConfig | ZacDecoderConfig, stage_idx: int):
        super().__init__(config)
        self.fc1 = nn.Linear(
            config.hidden_sizes[stage_idx], config.hidden_sizes[stage_idx] * config.mlp_ratio, bias=False
        )
        self.fc2 = nn.Linear(
            config.hidden_sizes[stage_idx] * config.mlp_ratio, config.hidden_sizes[stage_idx], bias=False
        )


# Differs from the parent: per-stage width, initial scale kept on the module for `_init_weights`
class ZacLayerScale(MimiLayerScale):
    def __init__(self, config: ZacEncoderConfig | ZacDecoderConfig, stage_idx: int):
        super().__init__(config)
        del channels  # noqa: F821
        del initial_scale  # noqa: F821
        self.scale = nn.Parameter(torch.full((config.hidden_sizes[stage_idx],), config.layer_scale_initial_scale))
        self.initial_scale = config.layer_scale_initial_scale


# Differs from the parent: per-stage width
class ZacTransformerLayer(MimiTransformerLayer):
    def __init__(self, config: ZacEncoderConfig | ZacDecoderConfig, stage_idx: int, layer_idx: int):
        super().__init__(config, layer_idx)
        self.hidden_size = config.hidden_sizes[stage_idx]
        self.self_attn = ZacAttention(config, stage_idx, layer_idx)
        self.mlp = ZacMLP(config, stage_idx)
        self.input_layernorm = nn.LayerNorm(self.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(self.hidden_size, eps=config.norm_eps)
        self.self_attn_layer_scale = ZacLayerScale(config, stage_idx)
        self.mlp_layer_scale = ZacLayerScale(config, stage_idx)


class ZacEncoderStage(nn.Module):
    """
    An encoder stage: `patch_size` consecutive frames merged into one, then an input projection, causal
    sliding-window transformer layers and an output projection.
    """

    def __init__(self, config: ZacEncoderConfig, stage_idx: int):
        super().__init__()
        self.config = config
        self.sliding_window = config.sliding_windows[stage_idx]
        self.patch_size = config.patch_sizes[stage_idx]

        self.input_proj = nn.Linear(config.input_sizes[stage_idx], config.hidden_sizes[stage_idx], bias=False)

        first_layer_idx = sum(config.depths[:stage_idx])
        self.layers = nn.ModuleList(
            [
                ZacTransformerLayer(config, stage_idx, first_layer_idx + layer_idx)
                for layer_idx in range(config.depths[stage_idx])
            ]
        )

        self.output_proj = nn.Linear(config.hidden_sizes[stage_idx], config.output_sizes[stage_idx], bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        # `patch_size` consecutive frames into one
        # TODO: @eustlb, this is basically just a conv, but we'd need a LinearToConv1d weight converter
        hidden_states = hidden_states.unflatten(1, (-1, self.patch_size)).flatten(2)
        hidden_states = self.input_proj(hidden_states)

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=None,
            cache=None,
            and_mask_function=sliding_window_overlay(self.sliding_window),
        )

        position_embeddings = tuple(embedding[:, : hidden_states.shape[1]] for embedding in position_embeddings)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, attention_mask=attention_mask, position_embeddings=position_embeddings, **kwargs
            )

        return self.output_proj(hidden_states)


class ZacDecoderStage(nn.Module):
    """
    A decoder stage: an input projection, causal sliding-window transformer layers, then an output projection and
    each frame split into `upsampling_ratio` frames (all the stages but the last).
    """

    def __init__(self, config: ZacDecoderConfig, stage_idx: int):
        super().__init__()
        self.config = config
        self.sliding_window = config.sliding_windows[stage_idx]

        self.input_proj = nn.Linear(config.input_sizes[stage_idx], config.hidden_sizes[stage_idx], bias=False)

        self.first_layer_idx = sum(config.depths[:stage_idx])
        self.layers = nn.ModuleList(
            [
                ZacTransformerLayer(config, stage_idx, self.first_layer_idx + layer_idx)
                for layer_idx in range(config.depths[stage_idx])
            ]
        )

        self.output_proj = None
        if stage_idx < len(config.upsampling_ratios):
            self.upsampling_ratio = config.upsampling_ratios[stage_idx]
            self.output_proj = nn.Linear(config.hidden_sizes[stage_idx], config.hidden_sizes[stage_idx], bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        hidden_states = self.input_proj(hidden_states)

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=None,
            cache=None,
            and_mask_function=sliding_window_overlay(self.sliding_window),
            layer_idx=self.first_layer_idx,
        )

        # in the dtype of the stage: under autocast, the latents (and so the positions) stay float32
        position_embeddings = tuple(
            embedding[:, : hidden_states.shape[1]].to(hidden_states.dtype) for embedding in position_embeddings
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, attention_mask=attention_mask, position_embeddings=position_embeddings, **kwargs
            )

        if self.output_proj is not None:
            # each frame into `upsampling_ratio` frames
            # TODO: @eustlb, this is basically just a transposed conv, but we'd need a LinearToConv1d weight converter
            hidden_states = self.output_proj(hidden_states)
            hidden_states = hidden_states.unflatten(2, (self.upsampling_ratio, -1)).flatten(1, 2)

        return hidden_states


# Differs from the parent: per-codebook stream width; `encode` / `decode` instead of the training forward
class ZacVectorQuantize(DacVectorQuantize):
    """
    One codebook (cosine lookup, as in DAC) at the width of the stream it quantizes: the acoustic latents
    (`config.latent_size`) unless `hidden_size` is given.
    """

    def __init__(self, config: ZacConfig, hidden_size: int | None = None):
        hidden_size = hidden_size if hidden_size is not None else config.latent_size
        super().__init__(config)
        self.in_proj = nn.Conv1d(hidden_size, config.codebook_dim, kernel_size=1)
        self.out_proj = nn.Conv1d(config.codebook_dim, hidden_size, kernel_size=1)

    def forward(self, **super_kwargs):
        raise AttributeError("Not needed for Zac: no training losses, `encode` gives the codes")

    def encode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """`(batch_size, hidden_size, num_frames)` -> codes `(batch_size, num_frames)`"""
        return self.decode_latents(self.in_proj(hidden_states))[1]

    def decode(self, audio_codes: torch.Tensor) -> torch.Tensor:
        """Codes `(batch_size, num_frames)` -> `(batch_size, hidden_size, num_frames)`"""
        return self.out_proj(self.codebook(audio_codes).transpose(1, 2))


class ZacAcousticResidualVectorQuantizer(DacResidualVectorQuantizer):
    """Residual VQ of what the semantic code does not predict of the acoustic latents."""

    def __init__(self, config: ZacConfig):
        super().__init__(config)
        n_codebooks = config.num_codebooks - 1
        del quantizer_dropout  # noqa: F821
        self.quantizers = nn.ModuleList([ZacVectorQuantize(config) for _ in range(n_codebooks)])
        del self.quantizer_dropout

    def forward(self, **super_kwargs):
        raise AttributeError("Not needed for Zac: no training losses, `encode` gives the codes")

    def from_latents(self, **super_kwargs):
        raise AttributeError("Not needed for Zac: `decode` starts from the codes")

    def encode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """`(batch_size, latent_size, num_frames)` -> codes `(batch_size, n_codebooks, num_frames)`"""
        audio_codes = []
        for quantizer in self.quantizers:
            codes = quantizer.encode(hidden_states)
            hidden_states = hidden_states - quantizer.decode(codes)
            audio_codes.append(codes)
        return torch.stack(audio_codes, dim=1)

    def decode(self, audio_codes: torch.Tensor) -> torch.Tensor:
        """Codes `(batch_size, n_codebooks, num_frames)` -> `(batch_size, latent_size, num_frames)`"""
        return self.from_codes(audio_codes)[0]


# Differs from the parent: one head per `n_fft`, frames centred as `torch.istft(center=True)`, magnitudes clamped
class ZacIstftHead(LiquidCodecISTFTHead):
    """iSTFT head of one resolution: hidden states -> spectrogram (log-magnitude and phase) -> inverse STFT -> audio."""

    def __init__(self, config: ZacDecoderConfig, n_fft: int):
        super().__init__(config)
        del window  # noqa: F821
        self.n_fft = n_fft
        self.hop_length = config.istft_hop_length
        self.window = nn.Buffer(torch.hann_window(n_fft, dtype=torch.float32), persistent=False)
        # float32 also when built from `__init__` / `from_config` (`_keep_in_fp32_modules_strict` acts at load only)
        self.linear = nn.Linear(config.hidden_sizes[-1], 2 * (n_fft // 2 + 1), dtype=torch.float32)

    def forward(
        self, hidden_states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # float32: polar/irfft don't support ComplexHalf. Magnitudes clamped to 1e2
        log_magnitude, phase = self.linear(hidden_states).float().chunk(2, dim=-1)
        spectrogram = torch.polar(log_magnitude.clamp(max=math.log(1e2)).exp(), phase)

        # per clip: own frames, own window envelope, as alone
        audio = self._istft(spectrogram, mask=mask)
        if mask is None:
            return audio, None

        # a frame owns the `hop_length` samples at the center of its window
        samples_mask = mask.bool().repeat_interleave(self.hop_length, dim=-1)
        return audio * samples_mask, samples_mask

    def _istft(self, spectrogram: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Inverse STFT of `spectrogram` (`(batch_size, num_frames, n_fft // 2 + 1)`), `num_frames * hop_length` long.
        With `mask`, masked frames are left out: each signal as if alone.
        """
        time_frames = torch.fft.irfft(spectrogram, self.n_fft, dim=-1, norm="backward") * self.window
        window_envelope = self.window.square().expand_as(time_frames)
        if mask is not None:
            mask = mask[..., None].to(time_frames.dtype)
            time_frames = time_frames * mask
            window_envelope = window_envelope * mask

        frames = torch.cat([time_frames, window_envelope]).transpose(1, 2)
        output_size = (spectrogram.shape[1] - 1) * self.hop_length + self.n_fft
        overlap_added = nn.functional.fold(
            frames, output_size=(1, output_size), kernel_size=(1, self.n_fft), stride=(1, self.hop_length)
        )[:, 0, 0]
        # as `torch.istft(center=True)`: frame `i` is centred on sample `i * hop_length`
        num_samples = spectrogram.shape[1] * self.hop_length
        overlap_added = overlap_added[:, self.n_fft // 2 : self.n_fft // 2 + num_samples]
        audio, window_envelope = overlap_added.chunk(2)

        # Clamp as in Vocos: https://github.com/gemelo-ai/vocos/blob/c859e3b7b534f3776a357983029d34170ddd6fc3/vocos/spectral_ops.py#L78
        return audio / window_envelope.clamp(min=1e-11)


class ZacMixer(nn.Conv1d):
    """Linear FIR filter (centred) that mixes the audio of the iSTFT heads, one channel each, into one signal."""

    def __init__(self, config: ZacDecoderConfig):
        # float32 also when built from `__init__` / `from_config`, as for the iSTFT heads
        super().__init__(len(config.istft_n_ffts), 1, kernel_size=127, padding=63, bias=False, dtype=torch.float32)

    def forward(self, audio: list[torch.Tensor]) -> torch.Tensor:
        return super().forward(torch.stack(audio, dim=1))[:, 0]


class ZacResampler(torchaudio.transforms.Resample):
    """
    `torchaudio`'s sinc resampler, as ZAC-1 uses it between `sampling_rate` and `internal_sampling_rate`: a centred
    convolution, each block of `orig_freq // gcd` samples in becoming one sample per output channel.
    """

    def __init__(self, orig_freq: int, new_freq: int):
        # `torchaudio` computes the kernel on creation: on the CPU (`from_pretrained` builds on the meta device) and in
        # float32 whatever the model's dtype, as ZAC-1 resamples
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            with torch.device("cpu"):
                super().__init__(orig_freq, new_freq, lowpass_filter_width=16, rolloff=0.99)
        finally:
            torch.set_default_dtype(default_dtype)
        # not learned: not saved
        self.kernel = nn.Buffer(self.kernel, persistent=False)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        `(batch_size, num_samples)` -> `(batch_size, ceil(num_samples * new_freq / orig_freq))`. The output length is
        computed with integers: `torchaudio` rounds it in float32, which is off by one sample on long audio.
        """
        orig_freq, new_freq = self.orig_freq // self.gcd, self.new_freq // self.gcd
        num_samples = -(-waveform.shape[-1] * new_freq // orig_freq)
        with maybe_autocast(device_type=waveform.device.type, enabled=False):
            padded = nn.functional.pad(waveform.to(self.kernel.dtype), (self.width, self.width + orig_freq))
            resampled = nn.functional.conv1d(padded[:, None], self.kernel, stride=orig_freq)
        return resampled.transpose(1, 2).flatten(1)[:, :num_samples].to(waveform.dtype)


class ZacMultiResolutionIstftHead(nn.Module):
    """Causal ConvNeXt layers, then one [`ZacIstftHead`] per FFT size, mixed into one signal by [`ZacMixer`]."""

    def __init__(self, config: ZacDecoderConfig):
        super().__init__()
        hidden_size = config.hidden_sizes[-1]
        self.layers = nn.ModuleList(
            [
                ZacConvNeXtBlock(hidden_size, config.head_intermediate_size)
                for layer_idx in range(config.head_num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)

        self.branches = nn.ModuleList([ZacIstftHead(config, n_fft) for n_fft in config.istft_n_ffts])
        self.mixer = ZacMixer(config)

    def forward(self, hidden_states: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Audio `(batch_size, num_frames * hop_length)` of the features `(batch_size, hidden_size, num_frames)`. With
        `mask` (`(batch_size, num_frames)`, right-padded), each clip is synthesized as if alone: zero past its frames.
        """
        # full precision under autocast, as ZAC-1; the iSTFT heads and the mixer in float32 whatever the model's dtype
        # (`_keep_in_fp32_modules_strict`)
        with maybe_autocast(device_type=hidden_states.device.type, enabled=False):
            hidden_states = hidden_states.to(self.norm.weight.dtype)
            for layer in self.layers:
                hidden_states = layer(hidden_states)
            hidden_states = self.norm(hidden_states.transpose(1, 2)).to(self.mixer.weight.dtype)
            outputs = [branch(hidden_states, mask=mask) for branch in self.branches]
            # same hop for every head: one samples mask
            audio, (samples_mask, *_) = zip(*outputs)
            audio = self.mixer(audio)

        if samples_mask is not None:
            # a clip decoded alone ends with its last frame: zero past it
            audio = audio * samples_mask
        return audio


class ZacEncoderSubsampler(nn.Module):
    """Causal convolutional front end of the acoustic encoder: a convolution, then DAC encoder blocks (strided)."""

    def __init__(self, config: ZacEncoderConfig):
        super().__init__()
        self.conv_in = ZacCausalConv1d(1, config.subsampling_conv_channels, kernel_size=7)
        self.blocks = nn.ModuleList(
            [
                ZacEncoderBlock(config, stride, stride_index + 1)
                for stride_index, stride in enumerate(config.downsampling_ratios)
            ]
        )

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """`(batch_size, num_samples)` -> `(batch_size, channels, num_samples // prod(downsampling_ratios))`"""
        hidden_states = self.conv_in(input_values[:, None])
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class ZacAcousticEncoder(nn.Module):
    """
    Acoustic encoder: the convolutional subsampler, then the transformer stages, each downsampling by its patch
    size, down to one latent per code frame.
    """

    def __init__(self, config: ZacEncoderConfig):
        super().__init__()
        self.config = config
        self.subsampler = ZacEncoderSubsampler(config)
        self.rotary_emb = ZacRotaryEmbedding(config)
        self.stages = nn.ModuleList([ZacEncoderStage(config, stage_idx) for stage_idx in range(len(config.depths))])

    def forward(self, input_values: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> torch.Tensor:
        """`(batch_size, num_samples)` -> `(batch_size, latent_size, num_frames)`"""
        hidden_states = self.subsampler(input_values).transpose(1, 2)

        # positions of the first stage, the longest: each stage takes as many as it has frames
        num_frames = hidden_states.shape[1] // self.config.patch_sizes[0]
        position_ids = torch.arange(num_frames, device=hidden_states.device)[None]
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for stage in self.stages:
            hidden_states = stage(hidden_states, position_embeddings=position_embeddings, **kwargs)

        return hidden_states.transpose(1, 2)


class ZacSemanticAdapter(nn.Module):
    """Teacher frames onto the code frames (overlapping box averages), then a projection and causal ConvNeXt blocks."""

    def __init__(self, config: ZacEncoderConfig):
        super().__init__()
        self.num_frames = config.chunk_length
        self.num_teacher_frames = config.semantic_chunk_length
        # float32, as ZAC-1, and never loaded
        self.frame_weights = nn.Buffer(self.compute_frame_weights(), persistent=False)
        self.in_proj = nn.Conv1d(config.semantic_model_config.hidden_size, config.semantic_hidden_size, 1)
        self.layers = nn.ModuleList(
            [
                ZacConvNeXtBlock(
                    config.semantic_hidden_size,
                    config.semantic_adapter_intermediate_size,
                )
                for layer_idx in range(config.semantic_adapter_num_layers)
            ]
        )

    def compute_frame_weights(self) -> torch.Tensor:
        """
        `(num_frames, num_teacher_frames)`: each code frame averages the teacher frames over a window two code frames
        wide, centered on it and clipped at the edges; a teacher frame counts by its overlap with the window.
        """
        ratio = self.num_teacher_frames / self.num_frames
        centers = (torch.arange(self.num_frames, dtype=torch.float32) + 0.5) * ratio
        left, right = (centers - ratio).clamp(min=0), (centers + ratio).clamp(max=self.num_teacher_frames)
        positions = torch.arange(self.num_teacher_frames, dtype=torch.float32)
        overlaps = (torch.minimum(positions + 1, right[:, None]) - torch.maximum(positions, left[:, None])).relu()
        return overlaps / (right - left)[:, None]

    def forward(self, teacher_features: torch.Tensor) -> torch.Tensor:
        """`(batch_size, num_teacher_frames, teacher_hidden_size)` -> `(batch_size, semantic_hidden_size, num_frames)`"""
        with maybe_autocast(device_type=teacher_features.device.type, enabled=False):
            hidden_states = self.frame_weights @ teacher_features.to(
                self.frame_weights.device, self.frame_weights.dtype
            )
        hidden_states = self.in_proj(hidden_states.transpose(1, 2).to(self.in_proj.weight.dtype))
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class ZacSemanticHead(nn.Module):
    """Predicts the acoustic latents from the quantized semantic latents: causal ConvNeXt blocks and a projection."""

    def __init__(self, config: ZacConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ZacConvNeXtBlock(
                    config.semantic_hidden_size,
                    config.semantic_head_intermediate_size,
                )
                for layer_idx in range(config.semantic_head_num_layers)
            ]
        )
        self.out_proj = nn.Conv1d(config.semantic_hidden_size, config.latent_size, 1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return self.out_proj(hidden_states)


class ZacResidualVectorQuantizer(nn.Module):
    """
    DualCodec-style quantizer of the acoustic latents:

        codes[:, 0]   semantic code: quantizes the semantic latents
        prediction    = semantic_head(semantic codebook vectors): what the semantic code predicts of the acoustic latents
        codes[:, 1:]  acoustic codes: residual VQ of `acoustic_latents - prediction`

    Decoding returns `prediction + residual`. The prediction depends on the semantic code only, so encoding and
    decoding compute the same one (`predict_acoustic_latents`).
    """

    def __init__(self, config: ZacConfig):
        super().__init__()
        self.semantic_quantizer = ZacVectorQuantize(config, hidden_size=config.semantic_hidden_size)
        self.semantic_head = ZacSemanticHead(config)
        self.acoustic_quantizer = ZacAcousticResidualVectorQuantizer(config)

    def predict_acoustic_latents(self, semantic_codes: torch.Tensor) -> torch.Tensor:
        """`(batch_size, num_frames)` -> `(batch_size, latent_size, num_frames)`, causal (24 frames of context)."""
        return self.semantic_head(self.semantic_quantizer.decode(semantic_codes))

    def encode(self, acoustic_latents: torch.Tensor, semantic_latents: torch.Tensor) -> torch.Tensor:
        """Codes `(batch_size, num_codebooks, num_frames)`: codebook 0 is semantic, codebooks 1+ are acoustic."""
        # the quantizers in full precision under autocast, as ZAC-1; the semantic head follows the caller's autocast
        device_type, dtype = semantic_latents.device.type, self.semantic_head.out_proj.weight.dtype
        with maybe_autocast(device_type=device_type, enabled=False):
            semantic_codes = self.semantic_quantizer.encode(semantic_latents.to(dtype))
            semantic_vectors = self.semantic_quantizer.decode(semantic_codes)
        prediction = self.semantic_head(semantic_vectors)
        with maybe_autocast(device_type=device_type, enabled=False):
            # the acoustic encoder may sit on another device than the quantizer under `device_map`
            residual = acoustic_latents.to(prediction.device, dtype) - prediction.to(dtype)
            acoustic_codes = self.acoustic_quantizer.encode(residual)
        return torch.cat([semantic_codes[:, None], acoustic_codes], dim=1)

    def decode(self, audio_codes: torch.Tensor) -> torch.Tensor:
        """Acoustic latents `(batch_size, latent_size, num_frames)` of codes `(batch_size, num_codebooks, num_frames)`."""
        # in full precision under autocast, the semantic head included, as ZAC-1
        with maybe_autocast(device_type=audio_codes.device.type, enabled=False):
            prediction = self.predict_acoustic_latents(audio_codes[:, 0])
            return prediction + self.acoustic_quantizer.decode(audio_codes[:, 1:])


@requires(backends=("torchaudio",))
@auto_docstring
class ZacPreTrainedModel(MimiPreTrainedModel):
    config: ZacConfig
    base_model_prefix = "zac"
    input_modalities = ("audio",)
    # the Wav2Vec2-BERT teacher adds a relative position bias to its attention scores, and the stages pass their
    # sliding window as a mask overlay: Flash Attention takes neither
    _supports_flash_attn = False
    # residual blocks add their input to their output; the quantizers are called through `encode` / `decode`, which
    # the device-map hooks do not wrap
    _no_split_modules = ["ZacTransformerLayer", "ZacResidualUnit", "ZacConvNeXtBlock", "ZacResidualVectorQuantizer"]

    # differs from the parent: default init of the convolutions, layer scale from the module (per-stage configs)
    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, Snake1d):
            init.ones_(module.alpha)
        elif isinstance(module, ZacIstftHead):
            init.copy_(module.window, torch.hann_window(module.n_fft, periodic=True))
        elif isinstance(module, ZacResampler):
            init.copy_(module.kernel, ZacResampler(module.orig_freq, module.new_freq).kernel)
        elif isinstance(module, ZacLayerScale):
            init.constant_(module.scale, module.initial_scale)
        elif isinstance(module, ZacSemanticAdapter):
            init.copy_(module.frame_weights, module.compute_frame_weights())


@requires(backends=("torchaudio",))
@auto_docstring(
    custom_intro="""
    The encoder half of ZAC-1: the input resampler, the acoustic encoder, from audio to the acoustic latents, and the
    semantic encoder (the Wav2Vec2-BERT teacher and the semantic adapter), from log-mel features to the semantic latents.
    `ZacModel.encode` resamples the audio, then runs the encoder on each chunk.
    """
)
class ZacEncoderModel(ZacPreTrainedModel):
    config: ZacEncoderConfig

    def __init__(self, config: ZacEncoderConfig):
        super().__init__(config)
        self.resampler = ZacResampler(config.sampling_rate, config.internal_sampling_rate)
        self.acoustic_encoder = ZacAcousticEncoder(config)
        self.semantic_model = AutoModel.from_config(config.semantic_model_config)
        self.semantic_adapter = ZacSemanticAdapter(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_values: torch.Tensor,
        input_features: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | ZacEncoderModelOutput:
        r"""
        input_values (`torch.FloatTensor` of shape `(batch_size, chunk_samples)`):
            One chunk of audio at the internal sampling rate per batch row (`ZacModel.encode` cuts them).
        input_features (`torch.FloatTensor` of shape `(batch_size, num_frames, 160)`):
            Stacked log-mel features of each chunk for the Wav2Vec2-BERT teacher (see [`ZacFeatureExtractor`]).
        """
        acoustic_latents = self.acoustic_encoder(input_values, **kwargs)
        device_type = input_features.device.type
        if torch.is_autocast_enabled(device_type):
            # under autocast, the teacher reads its features in the autocast dtype, as ZAC-1 on GPU
            input_features = input_features.to(torch.get_autocast_dtype(device_type))
        # the teacher is frozen: ZAC-1 never trains through it
        with torch.no_grad():
            teacher_features = self.semantic_model(input_features).last_hidden_state
        semantic_latents = self.semantic_adapter(teacher_features)
        return ZacEncoderModelOutput(acoustic_latents=acoustic_latents, semantic_latents=semantic_latents)


@requires(backends=("torchaudio",))
@auto_docstring(
    custom_intro="""
    The decoder half of ZAC-1: transformer stages, each upsampling by 2 but the last, the multi-resolution iSTFT head
    and the output resampler, from latents to audio.
    """
)
class ZacDecoderModel(ZacPreTrainedModel):
    config: ZacDecoderConfig
    main_input_name = "latents"
    # iSTFT and FIR mixing run in float32, as in ZAC-1 (the resampler kernel is built in float32)
    _keep_in_fp32_modules_strict = ["branches", "mixer"]

    def __init__(self, config: ZacDecoderConfig):
        super().__init__(config)
        self.rotary_emb = ZacRotaryEmbedding(config)
        self.stages = nn.ModuleList([ZacDecoderStage(config, stage_idx) for stage_idx in range(len(config.depths))])
        self.head = ZacMultiResolutionIstftHead(config)
        self.resampler = ZacResampler(config.internal_sampling_rate, config.sampling_rate)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        latents: torch.Tensor,
        latents_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> ZacDecoderOutput:
        r"""
        latents (`torch.FloatTensor` of shape `(batch_size, latent_size, num_frames)`):
            Latents to decode, one per code frame.
        latents_mask (`torch.Tensor` of shape `(batch_size, num_frames)`, *optional*):
            Valid frames of each clip (right-padded): each clip decoded as alone; returns `audio_values_mask`.
        """
        # Padding needs no attention mask: every layer is causal and the padding comes after the valid frames
        hidden_states = latents.transpose(1, 2)

        # positions of the last stage, the longest: each stage takes as many as it has frames
        num_frames = hidden_states.shape[1] * math.prod(self.config.upsampling_ratios)
        position_ids = torch.arange(num_frames, device=hidden_states.device)[None]
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for stage in self.stages:
            hidden_states = stage(hidden_states, position_embeddings=position_embeddings, **kwargs)
        hidden_states = hidden_states.transpose(1, 2)

        frames_mask = None
        if latents_mask is not None:
            frames_mask = latents_mask.to(hidden_states.device).repeat_interleave(
                math.prod(self.config.upsampling_ratios), dim=-1
            )
        audio_values = self.head(hidden_states, mask=frames_mask)
        audio_values = self.resampler(audio_values)

        audio_values_mask = None
        if latents_mask is not None:
            num_samples = latents_mask.sum(-1, keepdim=True) * (self.config.sampling_rate // self.config.frame_rate)
            audio_values_mask = torch.arange(audio_values.shape[-1], device=audio_values.device) < num_samples.to(
                audio_values.device
            )
            audio_values = audio_values * audio_values_mask

        return ZacDecoderOutput(audio_values=audio_values, audio_values_mask=audio_values_mask)


@requires(backends=("torchaudio",))
@auto_docstring(custom_intro="ZAC-1 (Zyphra Audio Codec 1), the 44.1 kHz speech codec of ZONOS3.")
class ZacModel(ZacPreTrainedModel, PreTrainedAudioTokenizerBase):
    # full checkpoint loads with a half dropped (`encoder_config=None` / `decoder_config=None`)
    _keys_to_ignore_on_load_unexpected = [r"^encoder\.", r"^decoder\."]

    def __init__(self, config: ZacConfig):
        super().__init__(config)
        self.encoder = AutoModel.from_config(config.encoder_config) if config.encoder_config is not None else None
        self.quantizer = ZacResidualVectorQuantizer(config)
        self.decoder = AutoModel.from_config(config.decoder_config) if config.decoder_config is not None else None
        self.post_init()

    def _split_into_chunks(
        self, input_values: torch.Tensor, input_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Cuts the audio, at `internal_sampling_rate`, into `(batch_size, num_chunks, chunk_samples)` overlapping
        chunks and the teacher features into `(batch_size, num_chunks, num_frames, 160)`, one row of features per
        chunk.
        """
        config = self.config.encoder_config
        chunk_length, chunk_stride = config.chunk_length * config.hop_length, config.chunk_stride * config.hop_length
        chunks = input_values.unfold(-1, chunk_length, chunk_stride)
        return chunks, input_features.unflatten(1, (chunks.shape[1], config.semantic_chunk_length))

    def _merge_chunks(self, chunk_codes: torch.Tensor) -> torch.Tensor:
        """
        Stitches `(batch_size, num_chunks, num_codebooks, chunk_length)` chunk codes into `(batch_size, num_codebooks,
        num_frames)`: the first chunk gives all its frames, every other chunk the frames after its left context.

        The codes are stitched, not the latents: the quantizer's semantic head is causal (24 frames), so the codes just
        after a chunk boundary depend on the chunk's own context latents.
        """
        context = self.config.encoder_config.chunk_length - self.config.encoder_config.chunk_stride
        return torch.cat(
            [chunk_codes[:, 0, :, :context], chunk_codes[..., context:].transpose(1, 2).flatten(2)], dim=-1
        )

    @can_return_tuple
    @auto_docstring
    def encode(
        self,
        input_values: torch.Tensor,
        input_features: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | ZacEncoderOutput:
        r"""
        input_values (`torch.FloatTensor` of shape `(batch_size, num_samples)`):
            Audio at `config.sampling_rate`, zero-padded to the end of its last chunk (see [`ZacFeatureExtractor`]).
        input_features (`torch.FloatTensor` of shape `(batch_size, num_chunks * num_frames, 160)`):
            Stacked log-mel features of each chunk for the Wav2Vec2-BERT teacher, one chunk after the other (see
            [`ZacFeatureExtractor`]).
        padding_mask (`torch.LongTensor` of shape `(batch_size, num_samples)`, *optional*):
            Samples of each clip (see [`ZacFeatureExtractor`]): returns `audio_codes_mask`, which marks each clip's
            frames, and zero codes past them. The codes keep the padded length either way.
        """
        if self.encoder is None:
            raise ValueError(
                "Audio encoding was requested, but the model was initialized without an encoder (`encoder_config=None`)."
            )

        config = self.config.encoder_config
        chunk_length, chunk_stride = (
            config.chunk_length * self.config.hop_length,
            config.chunk_stride * self.config.hop_length,
        )
        num_samples = input_values.shape[-1]
        if num_samples < chunk_length or (num_samples - chunk_length) % chunk_stride:
            raise ValueError(
                f"`input_values` must hold whole chunks of {chunk_length} samples, one every {chunk_stride} samples "
                f"(got {num_samples} samples): use `ZacFeatureExtractor`."
            )

        # To `internal_sampling_rate`. ZAC-1 resamples each clip alone: zero what the padding leaks past its last sample
        resampler = self.encoder.resampler
        input_values = resampler(input_values)
        if padding_mask is not None:
            padding_mask = padding_mask.to(input_values.device)
            internal_lengths = -(-padding_mask.sum(-1) * resampler.new_freq // resampler.orig_freq)
            input_values = input_values * (
                torch.arange(input_values.shape[-1], device=input_values.device) < internal_lengths[:, None]
            )

        chunks, chunk_features = self._split_into_chunks(input_values, input_features)
        encoder_outputs = self.encoder(chunks.flatten(0, 1), chunk_features.flatten(0, 1), return_dict=True, **kwargs)
        chunk_codes = self.quantizer.encode(encoder_outputs.acoustic_latents, encoder_outputs.semantic_latents)
        audio_codes = self._merge_chunks(chunk_codes.unflatten(0, chunks.shape[:2]))

        audio_codes_mask = None
        if padding_mask is not None:
            codes_lengths = -(-padding_mask.to(audio_codes.device).sum(-1) // self.config.hop_length)
            audio_codes_mask = torch.arange(audio_codes.shape[-1], device=audio_codes.device) < codes_lengths[:, None]
            audio_codes = audio_codes * audio_codes_mask[:, None]
            audio_codes_mask = audio_codes_mask.long()

        return ZacEncoderOutput(
            audio_codes=audio_codes,
            audio_codes_mask=audio_codes_mask,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    @can_return_tuple
    @auto_docstring
    def decode(
        self,
        audio_codes: torch.Tensor,
        audio_codes_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | ZacDecoderOutput:
        r"""
        audio_codes (`torch.LongTensor` of shape `(batch_size, num_codebooks, codes_length)`):
            Discrete codes computed with `model.encode`, in `[0, config.codebook_size)`.
        audio_codes_mask (`torch.LongTensor` of shape `(batch_size, codes_length)`, *optional*):
            Valid frames of each clip (right-padded): each clip decoded as alone; returns `audio_values_mask`.
        """
        if self.decoder is None:
            raise ValueError(
                "Audio decoding was requested, but the model was initialized without a decoder (`decoder_config=None`)."
            )

        latents = self.quantizer.decode(audio_codes)
        return self.decoder(latents, latents_mask=audio_codes_mask, return_dict=True, **kwargs)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_values: torch.Tensor,
        input_features: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | ZacOutput:
        r"""
        input_values (`torch.FloatTensor` of shape `(batch_size, num_samples)`):
            Audio at `config.sampling_rate`, zero-padded to the end of its last chunk (see [`ZacFeatureExtractor`]).
        input_features (`torch.FloatTensor` of shape `(batch_size, num_chunks * num_frames, 160)`):
            Stacked log-mel features of each chunk for the Wav2Vec2-BERT teacher, one chunk after the other (see
            [`ZacFeatureExtractor`]).
        padding_mask (`torch.LongTensor` of shape `(batch_size, num_samples)`, *optional*):
            Samples of each clip (see [`ZacFeatureExtractor`]): each clip encoded and decoded as alone; returns
            `audio_codes_mask` and `audio_values_mask`. Without it, every frame is encoded and decoded.

        Examples:

        ```python
        >>> from datasets import Audio, load_dataset
        >>> from transformers import AutoFeatureExtractor, AutoModel

        >>> model_id, revision = "Zyphra/ZAC-1", "refs/pr/1"  # TODO: no revision at release
        >>> model = AutoModel.from_pretrained(model_id, revision=revision)
        >>> feature_extractor = AutoFeatureExtractor.from_pretrained(model_id, revision=revision)

        >>> dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
        >>> dataset = dataset.cast_column("audio", Audio(sampling_rate=feature_extractor.sampling_rate))
        >>> audio = dataset[0]["audio"]["array"]

        >>> inputs = feature_extractor(audio, sampling_rate=feature_extractor.sampling_rate, return_tensors="pt")
        >>> outputs = model(**inputs)
        >>> audio_codes = outputs.audio_codes
        >>> audio_values = outputs.audio_values
        ```
        """
        encoded = self.encode(input_values, input_features, padding_mask=padding_mask, **kwargs)
        decoded = self.decode(encoded.audio_codes, encoded.audio_codes_mask, return_dict=True)

        return ZacOutput(
            audio_values=decoded.audio_values,
            audio_values_mask=decoded.audio_values_mask,
            audio_codes=encoded.audio_codes,
            audio_codes_mask=encoded.audio_codes_mask,
            hidden_states=encoded.hidden_states,
            attentions=encoded.attentions,
        )


__all__ = [
    "ZacConfig",
    "ZacDecoderConfig",
    "ZacDecoderModel",
    "ZacEncoderConfig",
    "ZacEncoderModel",
    "ZacModel",
    "ZacPreTrainedModel",
]
