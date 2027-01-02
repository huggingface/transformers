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
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...integrations import use_experts_implementation
from ...masking_utils import create_causal_mask, create_recurrent_attention_mask
from ...modeling_layers import ActivationCheckpointingLayer
from ...modeling_outputs import ModelOutput, MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import (
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    is_tracing,
    logging,
    torch_compilable_check,
)
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ...utils.type_validators import interval, positive_int_field
from ..auto import AutoModel
from ..deepseek_v4.modeling_deepseek_v4 import DeepseekV4UnweightedRMSNorm
from ..higgs_audio_v2.modeling_higgs_audio_v2 import HiggsAudioV2Embeddings
from ..llama.modeling_llama import LlamaRMSNorm, apply_rotary_pos_emb, eager_attention_forward
from ..olmo_hybrid.modeling_olmo_hybrid import OlmoHybridRotaryEmbedding
from ..qwen2_moe.modeling_qwen2_moe import Qwen2MoeExperts, Qwen2MoeMLP
from ..qwen3.modeling_qwen3 import Qwen3Attention
from ..qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
from ..qwen3_next.modeling_qwen3_next import Qwen3NextPreTrainedModel
from ..resnet.modeling_resnet import ResNetShortCut
from ..wav2vec2.modeling_wav2vec2 import Wav2Vec2Attention, Wav2Vec2EncoderLayer, Wav2Vec2FeedForward
from .generation_zonos3_mini import Zonos3MiniGenerationMixin


logger = logging.get_logger(__name__)


# The MECT-B2 stages of the release: per block `[num_res_blocks, out_channels, freq_stride, time_stride, expansion]`
SPEAKER_ENCODER_STAGES = [
    [[3, 32, 1, 1, 4], [3, 32, 1, 1, 4]],
    [[3, 64, 2, 1, 2], [3, 64, 1, 2, 2], [3, 64, 1, 2, 2], [3, 64, 1, 2, 2]],
    [[3, 128, 2, 1, 2], [3, 128, 1, 2, 2], [3, 128, 1, 2, 2], [3, 128, 1, 2, 2], [3, 128, 1, 2, 2]],
    [[3, 256, 2, 1, 1], [2, 256, 1, 2, 1], [2, 256, 1, 2, 1]],
]


@auto_docstring(checkpoint="Zyphra/ZONOS3-Mini")
@strict
class Zonos3MiniSpeakerEncoderConfig(PreTrainedConfig):
    r"""
    num_mel_bins (`int`, *optional*, defaults to 80):
        Number of Kaldi mel filterbank bins of the input features.
    in_channels (`int`, *optional*, defaults to 32):
        Number of channels of the convolutional stem.
    num_experts (`int`, *optional*, defaults to 4):
        Number of experts of the soft mixture-of-experts feed-forward of each transformer layer.
    bottleneck_size (`int`, *optional*, defaults to 128):
        Hidden size of the attentive statistics pooling.
    embedding_size (`int`, *optional*, defaults to 192):
        Size of the speaker embedding.
    num_conv_pos_embeddings (`int`, *optional*, defaults to 113):
        Kernel size of the depthwise convolutional positional embedding of each block.
    channel_norm_eps (`float`, *optional*, defaults to 1e-06):
        Epsilon of the channel layer norm of each block.
    batch_norm_eps (`float`, *optional*, defaults to 1e-05):
        Epsilon of the batch norms.
    stage_block_specs (`list[list[list[int]]]`, *optional*):
        The blocks of each stage, as `[num_res_blocks, out_channels, freq_stride, time_stride, expansion]`. Defaults
        to the release's MECT-B2 stages.

    Example:

    ```python
    >>> from transformers import Zonos3MiniSpeakerEncoderConfig, Zonos3MiniSpeakerEncoderModel

    >>> configuration = Zonos3MiniSpeakerEncoderConfig()
    >>> model = Zonos3MiniSpeakerEncoderModel(configuration)
    ```
    """

    model_type = "zonos3_mini_speaker_encoder"
    base_config_key = "speaker_encoder_config"

    num_mel_bins: int = positive_int_field(default=80)
    in_channels: int = positive_int_field(default=32)
    hidden_size: int = positive_int_field(default=64)
    num_attention_heads: int = positive_int_field(default=4)
    num_experts: int = positive_int_field(default=4)
    bottleneck_size: int = positive_int_field(default=128)
    embedding_size: int = positive_int_field(default=192)
    num_conv_pos_embeddings: int = positive_int_field(default=113)
    layer_norm_eps: float = interval(min=0.0)(default=1e-6)
    channel_norm_eps: float = interval(min=0.0)(default=1e-6)
    batch_norm_eps: float = interval(min=0.0)(default=1e-5)
    hidden_act: str = "gelu_new"
    attention_dropout: float | int = interval(min=0.0, max=1.0)(default=0.0)
    activation_dropout: float | int = interval(min=0.0, max=1.0)(default=0.0)
    hidden_dropout: float | int = interval(min=0.0, max=1.0)(default=0.0)
    stage_block_specs: list | None = None
    initializer_range: float = interval(min=0.0, max=1.0)(default=0.02)

    def __post_init__(self, **kwargs):
        if self.stage_block_specs is None:
            self.stage_block_specs = [[list(block) for block in stage] for stage in SPEAKER_ENCODER_STAGES]
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        # every block keeps `channels * frequency bins` equal to `in_channels * num_mel_bins` (the stage outputs are
        # stacked), so a block's output channels are its input channels times its frequency stride
        channels = self.in_channels
        for stage in self.stage_block_specs:
            for _, out_channels, freq_stride, _, _ in stage:
                if out_channels != channels * freq_stride:
                    raise ValueError(
                        f"Each block's out_channels must be its input channels times its freq_stride: got "
                        f"{out_channels} for {channels} input channels and freq_stride {freq_stride}."
                    )
                channels = out_channels


@auto_docstring(checkpoint="Zyphra/ZONOS3-Mini")
@strict
class Zonos3MiniConfig(PreTrainedConfig):
    r"""
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the causal convolution of the gated DeltaNet layers.
    linear_key_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each key head of the gated DeltaNet layers.
    linear_value_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each value head of the gated DeltaNet layers.
    linear_num_key_heads (`int`, *optional*, defaults to 4):
        Number of key heads of the gated DeltaNet layers.
    linear_num_value_heads (`int`, *optional*, defaults to 4):
        Number of value heads of the gated DeltaNet layers.
    qk_norm_eps (`float`, *optional*, defaults to 1e-06):
        Epsilon of the (unweighted) query and key norms of the attention layers.
    moe_latent_size (`int`, *optional*, defaults to 256):
        Size of the latent space the routed experts operate in: tokens are projected down to it before the experts
        and back up after.
    mlp_layer_types (`list[str]`, *optional*):
        The feed-forward of each layer: `"dense"` or `"sparse"`. Defaults to a dense first layer and sparse others.
    num_codebooks (`int`, *optional*, defaults to 10):
        Number of audio codebooks of each audio frame.
    codebook_size (`int`, *optional*, defaults to 4096):
        Number of codes of each codebook. The audio vocabulary adds the end-of-audio and padding ids.
    audio_stream_eos_id (`int`, *optional*, defaults to 4096):
        The end-of-audio id of the audio codebooks.
    audio_stream_bos_id (`int`, *optional*, defaults to 4097):
        The id of the audio codebooks that fills the delay pattern before the first code of a codebook; also their
        padding id.
    condition_bucket_counts (`list[int]`, *optional*, defaults to `[10, 10, 30]`):
        Number of buckets of each condition (loudness, fmax, speaking rate). The condition tokens are the last ids of
        the vocabulary: for each condition, one per bucket, then one for unknown.
    silence_frame (`list[int]`, *optional*):
        The codes of a frame of silence, one per codebook. `generate` ends the prompt with
        `generation_config.silence_prefill_frames` of them, which the speech continues.
    final_logit_softcapping (`float`, *optional*, defaults to 15.0):
        Softcap of the logits: `cap * tanh(logits / cap)`.
    speaker_encoder_config (`Union[dict, Zonos3MiniSpeakerEncoderConfig]`, *optional*):
        Configuration of the speaker encoder.
    audio_token_id (`int`, *optional*, defaults to 8196):
        The id of the audio token of `input_ids`, the id past the tokenizer's vocabulary: each one stands for a frame
        of `audio_input_ids`.
    speaker_token_id (`int`, *optional*, defaults to 8197):
        The id of the speaker token of `input_ids`: each one stands for a speaker embedding.

    Example:

    ```python
    >>> from transformers import Zonos3MiniConfig, Zonos3MiniForConditionalGeneration

    >>> configuration = Zonos3MiniConfig()
    >>> model = Zonos3MiniForConditionalGeneration(configuration)
    ```
    """

    model_type = "zonos3_mini"
    sub_configs_defaults = {"speaker_encoder_config": SubConfigSpec(config_class=Zonos3MiniSpeakerEncoderConfig)}

    vocab_size: int = 8251
    hidden_size: int = 1024
    intermediate_size: int = 2048
    num_hidden_layers: int = 11
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    head_dim: int = 32
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 4
    linear_num_value_heads: int = 4
    moe_intermediate_size: int = 1536
    num_experts_per_tok: int = 2
    num_experts: int = 64
    layer_types: list[str] | None = None
    pad_token_id: int | None = 0
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = 3
    qk_norm_eps: float = interval(min=0.0)(default=1e-6)
    moe_latent_size: int = positive_int_field(default=256)
    mlp_layer_types: list[str] | None = None
    num_codebooks: int = positive_int_field(default=10)
    codebook_size: int = positive_int_field(default=4096)
    audio_stream_eos_id: int = interval(min=0)(default=4096)
    audio_stream_bos_id: int = interval(min=0)(default=4097)
    condition_bucket_counts: list[int] | tuple[int, ...] = (10, 10, 30)
    silence_frame: list[int] | None = None
    final_logit_softcapping: float = interval(min=0.0, exclude_min=True)(default=15.0)
    speaker_encoder_config: dict | PreTrainedConfig | None = None
    audio_token_id: int = interval(min=0)(default=8196)
    speaker_token_id: int = interval(min=0)(default=8197)

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        if self.layer_types is None:
            self.layer_types = [
                "linear_attention" if (i + 1) % 4 else "full_attention" for i in range(self.num_hidden_layers)
            ]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense"] + ["sparse"] * (self.num_hidden_layers - 1)
        super().__post_init__(**kwargs)

    @property
    def audio_vocab_size(self) -> int:
        """Size of each audio codebook's vocabulary: the codes, end-of-audio and padding."""
        return self.codebook_size + 2


@auto_docstring
@dataclass
class Zonos3MiniSpeakerEncoderOutput(ModelOutput):
    r"""
    speaker_embeddings (`torch.FloatTensor` of shape `(batch_size, embedding_size)`):
        The (unnormalized) speaker embeddings, in float32.
    """

    speaker_embeddings: torch.FloatTensor | None = None


@auto_docstring
@dataclass
class Zonos3MiniOutputWithPast(MoeCausalLMOutputWithPast):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
        Next-frame cross-entropy of the audio codebooks.
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, num_codebooks, codebook_size + 2)`):
        Softcapped logits of each audio codebook.
    """


class Zonos3MiniSpeakerEncoderAttention(Wav2Vec2Attention):
    # the eager attention of this file is the language model's grouped-query one
    num_key_value_groups = 1


class Zonos3MiniSpeakerEncoderSoftMoeBlock(nn.Module):
    """Soft mixture of experts: every token goes through every expert, and a softmax gate mixes their outputs."""

    def __init__(self, config: Zonos3MiniSpeakerEncoderConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        # the experts' projections, fused
        self.experts = nn.Linear(config.hidden_size, config.num_experts * config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routing_weights = F.softmax(self.gate(hidden_states), dim=-1)
        expert_states = self.act_fn(self.experts(hidden_states))
        expert_states = expert_states.unflatten(-1, (self.num_experts, -1))
        return (routing_weights[..., None] * expert_states).sum(dim=-2)


class Zonos3MiniSpeakerEncoderFeedForward(Wav2Vec2FeedForward):
    def __init__(self, config: Zonos3MiniSpeakerEncoderConfig):
        super().__init__(config)
        # the experts apply the activation too: it is applied twice, as in the original
        self.intermediate_dense = Zonos3MiniSpeakerEncoderSoftMoeBlock(config)
        self.output_dense = nn.Linear(config.hidden_size, config.hidden_size)


class Zonos3MiniSpeakerEncoderLayer(Wav2Vec2EncoderLayer):
    pass


class Zonos3MiniSpeakerEncoderShortCut(ResNetShortCut):
    """1x1 projection of the residual, with the configured batch norm epsilon."""

    def __init__(self, config: Zonos3MiniSpeakerEncoderConfig, in_channels: int, out_channels: int, stride: tuple):
        super().__init__(in_channels, out_channels, stride)
        self.normalization = nn.BatchNorm2d(out_channels, eps=config.batch_norm_eps)


class Zonos3MiniSpeakerEncoderResidualBlock(nn.Module):
    """Residual block of two depthwise-separable 3x3 convolutions."""

    def __init__(self, config: Zonos3MiniSpeakerEncoderConfig, in_channels: int, out_channels: int, stride: tuple):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False
        )
        self.pointwise_conv1 = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.norm1 = nn.BatchNorm2d(out_channels, eps=config.batch_norm_eps)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        self.pointwise_conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.norm2 = nn.BatchNorm2d(out_channels, eps=config.batch_norm_eps)
        self.activation = nn.ReLU()

        if stride != (1, 1) or in_channels != out_channels:
            self.shortcut = Zonos3MiniSpeakerEncoderShortCut(config, in_channels, out_channels, stride)
        else:
            self.shortcut = nn.Identity()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(hidden_states)

        hidden_states = self.pointwise_conv1(self.conv1(hidden_states))
        hidden_states = self.activation(self.norm1(hidden_states))
        hidden_states = self.pointwise_conv2(self.conv2(hidden_states))
        hidden_states = self.activation(self.norm2(hidden_states))

        return hidden_states + residual


class Zonos3MiniSpeakerEncoderPositionalConvEmbedding(nn.Module):
    def __init__(self, config: Zonos3MiniSpeakerEncoderConfig):
        super().__init__()
        self.conv = nn.Conv1d(
            config.hidden_size,
            config.hidden_size,
            kernel_size=config.num_conv_pos_embeddings,
            padding=config.num_conv_pos_embeddings // 2,
            groups=config.hidden_size,
        )
        self.norm = nn.BatchNorm1d(config.hidden_size, eps=config.batch_norm_eps)
        self.activation = nn.GELU()
        self.proj = nn.Conv1d(config.hidden_size, config.hidden_size, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = self.activation(self.norm(self.conv(hidden_states)))
        hidden_states = self.proj(hidden_states)
        return hidden_states.transpose(1, 2)


class Zonos3MiniSpeakerEncoderMectBlock(nn.Module):
    """
    MECT block: residual convolution blocks on the `(channels, frequency bins, frames)` maps, then a transformer layer
    on the frames, whose features are the frequency bins and channels flattened together. Every block keeps that
    flattened size, `config.in_channels * config.num_mel_bins`.
    """

    def __init__(
        self,
        config: Zonos3MiniSpeakerEncoderConfig,
        in_channels: int,
        out_channels: int,
        num_res_blocks: int,
        stride: tuple[int, int],
        expansion: int,
    ):
        super().__init__()
        self.time_stride = stride[1]
        hidden_channels = out_channels * expansion
        self.res_blocks = nn.ModuleList(
            [
                Zonos3MiniSpeakerEncoderResidualBlock(
                    config,
                    in_channels if block_idx == 0 else hidden_channels,
                    hidden_channels,
                    stride if block_idx == 0 else (1, 1),
                )
                for block_idx in range(num_res_blocks)
            ]
        )
        if expansion > 1:
            self.reduce_conv = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)
            self.reduce_norm = nn.BatchNorm2d(out_channels, eps=config.batch_norm_eps)
        else:
            self.reduce_conv = self.reduce_norm = None

        feature_size = config.in_channels * config.num_mel_bins
        self.reduce_proj = nn.Conv1d(feature_size, config.hidden_size, kernel_size=1)
        self.reduce_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.channel_norm_eps)
        self.pos_conv = Zonos3MiniSpeakerEncoderPositionalConvEmbedding(config)
        self.layer = Zonos3MiniSpeakerEncoderLayer(config)
        self.expansion_proj = nn.Conv1d(config.hidden_size, feature_size, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """`(batch_size, in_channels, freq_bins, num_frames)` -> `(batch_size, out_channels, freq_bins // freq_stride, num_frames)`"""
        num_frames = hidden_states.shape[-1]
        residual = hidden_states.transpose(1, 2).flatten(1, 2)

        for res_block in self.res_blocks:
            hidden_states = res_block(hidden_states)
        if self.reduce_conv is not None:
            hidden_states = self.reduce_norm(self.reduce_conv(hidden_states))

        # `(batch_size, num_freq_bins * channels, num_frames // time_stride)`
        _, channels, num_freq_bins, _ = hidden_states.shape
        features = hidden_states.transpose(1, 2).flatten(1, 2)

        hidden_states = self.reduce_proj(features).transpose(1, 2)
        hidden_states = self.reduce_layer_norm(hidden_states)
        hidden_states = hidden_states + self.pos_conv(hidden_states)
        hidden_states = self.layer(hidden_states)
        hidden_states = features + self.expansion_proj(hidden_states.transpose(1, 2))

        # a time-strided block runs its transformer at a lower frame rate: its frames are repeated back
        hidden_states = hidden_states.repeat_interleave(self.time_stride, dim=-1)[..., :num_frames]
        hidden_states = hidden_states + residual
        return hidden_states.unflatten(1, (num_freq_bins, channels)).transpose(1, 2)


class Zonos3MiniSpeakerEncoderAttentiveStatisticsPooling(nn.Module):
    """Attentive statistics pooling: attention-weighted mean and standard deviation over the frames."""

    def __init__(self, config: Zonos3MiniSpeakerEncoderConfig):
        super().__init__()
        feature_size = config.in_channels * config.num_mel_bins
        self.conv1 = nn.Conv1d(feature_size, config.bottleneck_size, kernel_size=1)
        self.activation = nn.Tanh()
        self.conv2 = nn.Conv1d(config.bottleneck_size, feature_size, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """`(batch_size, feature_size, num_frames)` -> `(batch_size, 2 * feature_size)`"""
        attention_weights = self.conv2(self.activation(self.conv1(hidden_states))).softmax(dim=-1)
        mean = (attention_weights * hidden_states).sum(dim=-1)
        variance = (attention_weights * hidden_states**2).sum(dim=-1) - mean**2
        # rounding can leave the variance of a constant feature slightly negative
        standard_deviation = variance.clamp(min=1e-7).sqrt()
        return torch.cat([mean, standard_deviation], dim=1)


class Zonos3MiniRMSNorm(LlamaRMSNorm):
    pass


class Zonos3MiniUnweightedRMSNorm(DeepseekV4UnweightedRMSNorm):
    pass


class Zonos3MiniRotaryEmbedding(OlmoHybridRotaryEmbedding):
    pass


class Zonos3MiniGatedDeltaNet(Qwen3_5GatedDeltaNet):
    pass


class Zonos3MiniAttention(Qwen3Attention):
    """Gated attention with unweighted query/key norms and a learned per-head temperature."""

    def __init__(self, config: Zonos3MiniConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.sliding_window
        del self.layer_type
        self.q_norm = Zonos3MiniUnweightedRMSNorm(config.qk_norm_eps)
        self.k_norm = Zonos3MiniUnweightedRMSNorm(config.qk_norm_eps)
        self.g_proj = nn.Linear(config.hidden_size, config.num_attention_heads, bias=False)
        self.temperature = nn.Parameter(torch.ones(config.num_attention_heads))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        query_states = query_states * self.temperature.abs().view(1, -1, 1, 1)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # float32 cos/sin: the rotation runs in float32, as the original does
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        query_states, key_states = query_states.to(value_states.dtype), key_states.to(value_states.dtype)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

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
        attn_output = attn_output * torch.sigmoid(self.g_proj(hidden_states)).unsqueeze(-1)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Zonos3MiniMLP(Qwen2MoeMLP):
    pass


@use_experts_implementation
class Zonos3MiniExperts(Qwen2MoeExperts):
    def __init__(self, config: Zonos3MiniConfig):
        nn.Module.__init__(self)
        self.num_experts = config.num_experts
        self.hidden_dim = config.moe_latent_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]


class Zonos3MiniTopKRouter(nn.Module):
    """Top-k softmax router on RMS-normalized tokens, with expert-balancing biases used for the selection only."""

    def __init__(self, config: Zonos3MiniConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.norm = Zonos3MiniRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.weight = nn.Parameter(torch.zeros(config.num_experts, config.hidden_size))
        self.balancing_biases = nn.Buffer(torch.zeros(config.num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        router_logits = F.linear(self.norm(hidden_states), self.weight)
        top_k_index = torch.topk(router_logits.float() - self.balancing_biases.float(), self.top_k, dim=-1).indices
        top_k_weights = router_logits.float().gather(-1, top_k_index).softmax(-1)
        return router_logits, top_k_weights, top_k_index


class Zonos3MiniSparseMoeBlock(nn.Module):
    """NemotronH latent MoE without shared experts: the routed experts run in a lower-dimensional latent space."""

    def __init__(self, config: Zonos3MiniConfig):
        super().__init__()
        self.gate = Zonos3MiniTopKRouter(config)
        self.fc1_latent_proj = nn.Linear(config.hidden_size, config.moe_latent_size, bias=False)
        self.experts = Zonos3MiniExperts(config)
        self.fc2_latent_proj = nn.Linear(config.moe_latent_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        _, top_k_weights, top_k_index = self.gate(hidden_states)
        hidden_states = self.fc1_latent_proj(hidden_states)
        hidden_states = self.experts(hidden_states, top_k_index, top_k_weights)
        hidden_states = self.fc2_latent_proj(hidden_states)
        return hidden_states.view(batch_size, sequence_length, hidden_size)


class Zonos3MiniAttentionResidual(nn.Module):
    """
    Attention residual (AttnRes, the original's `block_attnres`): instead of adding each sublayer output to a running
    residual, the input of a sublayer is a softmax-weighted sum over depth of the embeddings and all earlier sublayer
    outputs. Each source is RMS-normalized and scored against a learned query (one per sublayer, owned by the model).
    Same technique as [`Inkling2BlockAttentionResidual`], which mixes the normalized sources, scales the scores by
    `hidden_size**-0.5` and owns its query; here the raw sources are mixed and the scores are not scaled.
    """

    def __init__(self, config: Zonos3MiniConfig):
        super().__init__()
        self.norm = Zonos3MiniUnweightedRMSNorm(config.rms_norm_eps)

    def forward(self, sources: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """`sources` `[num_sources, batch, seq, hidden]`, `query` `[hidden]` -> `[batch, seq, hidden]`."""
        scores = (self.norm(sources) * query).sum(-1, dtype=torch.float32)
        weights = scores.softmax(0).to(sources.dtype)
        return (sources * weights.unsqueeze(-1)).sum(0)


class Zonos3MiniDecoderLayer(ActivationCheckpointingLayer):
    def __init__(self, config: Zonos3MiniConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.input_layernorm = Zonos3MiniRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Zonos3MiniRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # CODEPATH: the released checkpoint uses full attention on layers 3 and 7, gated DeltaNet on the others
        if self.layer_type == "linear_attention":
            self.linear_attn = Zonos3MiniGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Zonos3MiniAttention(config, layer_idx)
        # CODEPATH: the released checkpoint uses `"dense"` on layer 0 and `"sparse"` on layers 1-10
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.mlp = Zonos3MiniSparseMoeBlock(config)
        else:
            self.mlp = Zonos3MiniMLP(config)
        self.attention_residual = Zonos3MiniAttentionResidual(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        sources: torch.Tensor,
        mlp_query: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
            The token mixer's input, mixed over depth from `sources` by the attention residual.
        sources (`torch.Tensor` of shape `(num_sources, batch_size, sequence_length, hidden_size)`):
            The embeddings and the outputs of every earlier sublayer.
        mlp_query (`torch.Tensor` of shape `(hidden_size,)`):
            The attention residual query of the feed-forward's input.

        Returns the outputs of the token mixer and of the feed-forward.
        """
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            mixer_output = self.linear_attn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        else:
            mixer_output, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        mlp_input = self.attention_residual(torch.cat([sources, mixer_output[None]]), mlp_query)
        mlp_output = self.mlp(self.post_attention_layernorm(mlp_input))
        return mixer_output, mlp_output


# Differs from the parent: codebook size from `audio_vocab_size`
class Zonos3MiniEmbeddings(HiggsAudioV2Embeddings):
    def __init__(self, config: Zonos3MiniConfig):
        super().__init__(config)
        self.embed_audio_tokens = nn.Embedding(config.num_codebooks * config.audio_vocab_size, config.hidden_size)
        self.audio_tokens_offsets = nn.Buffer(
            torch.arange(config.num_codebooks) * config.audio_vocab_size, persistent=False
        )


@auto_docstring
class Zonos3MiniPreTrainedModel(Qwen3NextPreTrainedModel):
    # as the original: the speaker encoder runs in float32 (its batch norm statistics), and so do the routers'
    # balancing biases (they break ties between experts)
    _keep_in_fp32_modules_strict = ["speaker_encoder", "balancing_biases"]
    _no_split_modules = ["Zonos3MiniDecoderLayer", "Zonos3MiniSpeakerEncoderModel"]
    _keys_to_ignore_on_load_missing = [r"num_batches_tracked"]
    _keys_to_ignore_on_load_unexpected = AttributeError()
    _supports_flex_attn = True
    _can_record_outputs = {
        "hidden_states": OutputRecorder(Zonos3MiniDecoderLayer, index=1),
        "attentions": Zonos3MiniAttention,
        "router_logits": OutputRecorder(Zonos3MiniTopKRouter, index=0),
    }

    def _init_weights(self, module):
        # Qwen3Next's chain without its (1 + weight) RMSNorm init: this RMSNorm is weight-centered (Llama)
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, Zonos3MiniGatedDeltaNet):
            init.ones_(module.dt_bias)
            # Lower bound kept away from 0 so log(A) never becomes -inf
            init.copy_(
                module.A_log,
                torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16).log_(),
            )
        elif isinstance(module, Zonos3MiniRMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, Zonos3MiniExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Zonos3MiniSparseMoeBlock):
            init.normal_(module.gate.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Zonos3MiniAttention):
            init.ones_(module.temperature)
        elif isinstance(module, Zonos3MiniTopKRouter):
            init.zeros_(module.balancing_biases)
        elif isinstance(module, Zonos3MiniEmbeddings):
            init.copy_(
                module.audio_tokens_offsets,
                torch.arange(self.config.num_codebooks) * self.config.audio_vocab_size,
            )
        elif isinstance(module, Zonos3MiniModel):
            init.zeros_(module.attention_residual_queries)


@auto_docstring
class Zonos3MiniSpeakerEncoderPreTrainedModel(PreTrainedModel):
    config: Zonos3MiniSpeakerEncoderConfig
    base_model_prefix = "speaker_encoder"
    main_input_name = "input_features"
    input_modalities = ("audio",)
    supports_activation_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    # its stage outputs are mixed at the end, so the encoder stays on one device
    _no_split_modules = ["Zonos3MiniSpeakerEncoderModel"]
    _keys_to_ignore_on_load_missing = [r"num_batches_tracked"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Zonos3MiniSpeakerEncoderModel):
            init.zeros_(module.stage_weights)


@auto_docstring(
    custom_intro="""
    The ZONOS3-Mini speaker encoder (MECT-B2 backbone with attentive statistics pooling): Kaldi filterbank features of
    a voice clip to a 192-dimensional speaker embedding.
    """
)
class Zonos3MiniSpeakerEncoderModel(Zonos3MiniSpeakerEncoderPreTrainedModel):
    def __init__(self, config: Zonos3MiniSpeakerEncoderConfig):
        super().__init__(config)
        self.stem_conv = nn.Conv2d(1, config.in_channels, kernel_size=3, padding=1)
        self.stem_norm = nn.BatchNorm2d(config.in_channels, eps=config.batch_norm_eps)

        self.stages = nn.ModuleList()
        in_channels = config.in_channels
        for block_specs in config.stage_block_specs:
            stage = nn.ModuleList()
            for num_res_blocks, out_channels, freq_stride, time_stride, expansion in block_specs:
                stage.append(
                    Zonos3MiniSpeakerEncoderMectBlock(
                        config, in_channels, out_channels, num_res_blocks, (freq_stride, time_stride), expansion
                    )
                )
                in_channels = out_channels
            self.stages.append(stage)

        feature_size = config.in_channels * config.num_mel_bins
        self.stage_weights = nn.Parameter(torch.zeros(1, len(self.stages), feature_size, 1))
        self.pooling = Zonos3MiniSpeakerEncoderAttentiveStatisticsPooling(config)
        self.norm = nn.BatchNorm1d(2 * feature_size, eps=config.batch_norm_eps)
        self.proj = nn.Linear(2 * feature_size, config.embedding_size, bias=False)

        self.post_init()

    def _pool(self, input_features: torch.Tensor) -> torch.Tensor:
        """`(batch_size, num_frames, num_mel_bins)` -> `(batch_size, 2 * feature_size)`"""
        hidden_states = self.stem_norm(self.stem_conv(input_features.transpose(1, 2)[:, None]))

        stage_outputs = []
        for stage in self.stages:
            for block in stage:
                hidden_states = block(hidden_states)
            stage_outputs.append(hidden_states.transpose(1, 2).flatten(1, 2))

        # the stage outputs, `(batch_size, feature_size, num_frames)` each, mixed with learned per-feature weights
        stage_weights = self.stage_weights.softmax(dim=1)
        hidden_states = (stage_weights * torch.stack(stage_outputs, dim=1)).sum(dim=1)

        return self.pooling(hidden_states)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_features: torch.FloatTensor,
        input_features_mask: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Zonos3MiniSpeakerEncoderOutput:
        r"""
        input_features (`torch.FloatTensor` of shape `(batch_size, num_frames, num_mel_bins)`):
            Mean-normalized Kaldi filterbank features of the voice clips (see [`Zonos3MiniFeatureExtractor`]).
        input_features_mask (`torch.LongTensor` of shape `(batch_size, num_frames)`, *optional*):
            Mask of the valid frames of `input_features`.
        """
        if input_features_mask is None:
            pooled_output = self._pool(input_features)
            return Zonos3MiniSpeakerEncoderOutput(speaker_embeddings=self.proj(self.norm(pooled_output)))

        # The backbone has no padding mask and its time-strided blocks repeat frames back to the input length, so a
        # padded batch would not be exact: each clip runs alone on its valid frames.
        pooled_outputs = []
        # host-side lengths: each clip is sliced to its own number of frames
        for features, length in zip(input_features, input_features_mask.sum(-1).tolist()):  # trf-ignore: TRF056
            # bounds for `torch.export`, which sees `length` as an unknown integer
            torch._check(length > 2)
            torch._check(length <= features.shape[0])
            pooled_outputs.append(self._pool(features[None, :length]))

        # the batch norm runs once on the whole batch, it rejects a single row in training mode
        pooled_output = torch.cat(pooled_outputs)
        return Zonos3MiniSpeakerEncoderOutput(speaker_embeddings=self.proj(self.norm(pooled_output)))


@auto_docstring
class Zonos3MiniModel(Zonos3MiniPreTrainedModel):
    def __init__(self, config: Zonos3MiniConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_audio_tokens = Zonos3MiniEmbeddings(config)
        self.speaker_proj = nn.Linear(config.speaker_encoder_config.embedding_size, config.hidden_size)
        self.embed_norm = Zonos3MiniUnweightedRMSNorm(config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [Zonos3MiniDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Zonos3MiniRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Zonos3MiniRotaryEmbedding(config=config)
        self.attention_residual = Zonos3MiniAttentionResidual(config)
        self.attention_residual_queries = nn.Parameter(
            torch.zeros(2 * config.num_hidden_layers + 1, config.hidden_size)
        )
        # float32 whatever the default dtype is (`from_pretrained` keeps it so through `_keep_in_fp32_modules_strict`)
        self.speaker_encoder = AutoModel.from_config(config.speaker_encoder_config, dtype=torch.float32)
        self.post_init()

    @can_return_tuple
    @auto_docstring(custom_intro="Embeds voice clips with the speaker encoder.")
    def get_speaker_embeddings(
        self,
        speaker_input_features: torch.FloatTensor,
        speaker_input_features_mask: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Zonos3MiniSpeakerEncoderOutput:
        r"""
        speaker_input_features (`torch.FloatTensor` of shape `(batch_size, num_frames, num_mel_bins)`):
            Filterbank features of the voice clips (see [`Zonos3MiniFeatureExtractor`]).
        speaker_input_features_mask (`torch.LongTensor` of shape `(batch_size, num_frames)`, *optional*):
            Mask of the valid frames of `speaker_input_features`.
        """
        # the speaker encoder stays in float32 whatever the dtype of the language model (and of inputs cast to it)
        return self.speaker_encoder(
            speaker_input_features.to(self.speaker_encoder.dtype),
            input_features_mask=speaker_input_features_mask,
            return_dict=True,
            **kwargs,
        )

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.FloatTensor,
        audio_embeds: torch.FloatTensor | None = None,
        speaker_embeddings: torch.FloatTensor | None = None,
    ) -> tuple[torch.BoolTensor, torch.BoolTensor]:
        """
        Masks of the audio tokens and of the speaker tokens, from `input_ids` or `inputs_embeds`, checked to count as
        many as `audio_embeds` has frames and as there are `speaker_embeddings`.
        """
        if input_ids is None:
            audio_token_mask = inputs_embeds == self.embed_tokens(
                torch.full((), self.config.audio_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            audio_token_mask = audio_token_mask.all(-1)
            speaker_token_mask = inputs_embeds == self.embed_tokens(
                torch.full((), self.config.speaker_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            speaker_token_mask = speaker_token_mask.all(-1)
        else:
            audio_token_mask = input_ids == self.config.audio_token_id
            speaker_token_mask = input_ids == self.config.speaker_token_id

        if audio_embeds is not None and not is_tracing():
            num_audio_tokens = audio_token_mask.sum()
            num_audio_frames = audio_embeds.numel() // audio_embeds.shape[-1]
            torch_compilable_check(
                num_audio_tokens == num_audio_frames,
                f"Audio tokens and audio frames do not match, tokens: {num_audio_tokens}, frames: {num_audio_frames}",
            )
        if speaker_embeddings is not None and not is_tracing():
            num_speaker_tokens = speaker_token_mask.sum()
            torch_compilable_check(
                num_speaker_tokens == speaker_embeddings.shape[0],
                f"Speaker tokens and speaker embeddings do not match, tokens: {num_speaker_tokens}, embeddings: "
                f"{speaker_embeddings.shape[0]}",
            )
        audio_token_mask = audio_token_mask[..., None].to(inputs_embeds.device)
        speaker_token_mask = speaker_token_mask[..., None].to(inputs_embeds.device)
        return audio_token_mask, speaker_token_mask

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        audio_input_ids: torch.LongTensor | None = None,
        audio_input_ids_mask: torch.BoolTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = None,
        speaker_embeddings: torch.FloatTensor | None = None,
        speaker_input_features: torch.FloatTensor | None = None,
        speaker_input_features_mask: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        r"""
        audio_input_ids (`torch.LongTensor` of shape `(batch_size, num_audio_frames, num_codebooks)`, *optional*):
            The delayed codec codes of the audio frames (see [`Zonos3MiniProcessor`]): the frames of each item replace
            its audio tokens (`config.audio_token_id`), in order.
        audio_input_ids_mask (`torch.BoolTensor` of shape `(batch_size, num_audio_frames)`, *optional*):
            Mask of the valid frames of `audio_input_ids` (they are left-padded). All frames are valid if not given.
        speaker_embeddings (`torch.FloatTensor` of shape `(batch_size, speaker_encoder_config.embedding_size)`, *optional*):
            Precomputed speaker embeddings, one per speaker token (`config.speaker_token_id`), in order: each is
            projected into its token.
        speaker_input_features (`torch.FloatTensor` of shape `(batch_size, num_frames, num_mel_bins)`, *optional*):
            Filterbank features of voice clips, embedded by the speaker encoder. Mutually exclusive with
            `speaker_embeddings`.
        speaker_input_features_mask (`torch.LongTensor` of shape `(batch_size, num_frames)`, *optional*):
            Mask of the valid frames of `speaker_input_features`.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if speaker_embeddings is not None and speaker_input_features is not None:
            raise ValueError("Pass either `speaker_embeddings` or `speaker_input_features`, not both.")

        if speaker_input_features is not None:
            speaker_embeddings = self.get_speaker_embeddings(
                speaker_input_features, speaker_input_features_mask, return_dict=True
            ).speaker_embeddings

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if audio_input_ids is not None:
            audio_embeds = self.embed_audio_tokens(audio_input_ids)
            if audio_input_ids_mask is not None:
                audio_embeds = audio_embeds[audio_input_ids_mask.to(audio_embeds.device)]
            audio_token_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds, audio_embeds=audio_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(audio_token_mask, audio_embeds.to(inputs_embeds.device))

        if speaker_embeddings is not None:
            # the speaker encoder runs in float32 (and released voices store float32 embeddings): they join the
            # sequence in the dtype of the language model
            speaker_embeddings = self.speaker_proj(speaker_embeddings.to(self.speaker_proj.weight.dtype))
            _, speaker_token_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds, speaker_embeddings=speaker_embeddings
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                speaker_token_mask, speaker_embeddings.to(inputs_embeds.device)
            )

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        sources = self.embed_norm(inputs_embeds)[None]
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = self.attention_residual(sources, self.attention_residual_queries[2 * layer_idx])
            mixer_output, mlp_output = decoder_layer(
                hidden_states,
                sources,
                self.attention_residual_queries[2 * layer_idx + 1],
                attention_mask=causal_mask_mapping[self.config.layer_types[layer_idx]],
                position_embeddings=position_embeddings,
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
            # with a device map the layer outputs can sit on another device than the earlier sources
            sources = torch.cat([sources, mixer_output[None].to(sources.device), mlp_output[None].to(sources.device)])

        hidden_states = self.norm(self.attention_residual(sources, self.attention_residual_queries[-1]))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


@auto_docstring(
    custom_intro="""
    ZONOS3-Mini with one softcapped head per audio codebook: a hybrid gated DeltaNet / attention MoE language model
    over text tokens and audio frames of 10 delayed ZAC-1 codebooks, with a speaker encoder for voice cloning from a
    speaker embedding.
    """
)
class Zonos3MiniForConditionalGeneration(Zonos3MiniPreTrainedModel, Zonos3MiniGenerationMixin):
    output_modalities = ("audio",)

    def __init__(self, config: Zonos3MiniConfig):
        super().__init__(config)
        self.model = Zonos3MiniModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.num_codebooks * config.audio_vocab_size, bias=False)
        self.post_init()

    def get_speaker_embeddings(self, speaker_input_features, speaker_input_features_mask=None, **kwargs):
        return self.model.get_speaker_embeddings(speaker_input_features, speaker_input_features_mask, **kwargs)

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        audio_input_ids: torch.LongTensor | None = None,
        audio_input_ids_mask: torch.BoolTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        speaker_embeddings: torch.FloatTensor | None = None,
        speaker_input_features: torch.FloatTensor | None = None,
        speaker_input_features_mask: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Zonos3MiniOutputWithPast:
        r"""
        audio_input_ids (`torch.LongTensor` of shape `(batch_size, num_audio_frames, num_codebooks)`, *optional*):
            The delayed codec codes of the audio frames (see [`Zonos3MiniProcessor`]): the frames of each item replace
            its audio tokens (`config.audio_token_id`), in order.
        audio_input_ids_mask (`torch.BoolTensor` of shape `(batch_size, num_audio_frames)`, *optional*):
            Mask of the valid frames of `audio_input_ids` (they are left-padded). All frames are valid if not given.
        speaker_embeddings (`torch.FloatTensor` of shape `(batch_size, speaker_encoder_config.embedding_size)`, *optional*):
            Precomputed speaker embeddings, one per speaker token (`config.speaker_token_id`), in order: each is
            projected into its token.
        speaker_input_features (`torch.FloatTensor` of shape `(batch_size, num_frames, num_mel_bins)`, *optional*):
            Filterbank features of voice clips, embedded by the speaker encoder. Mutually exclusive with
            `speaker_embeddings`.
        speaker_input_features_mask (`torch.LongTensor` of shape `(batch_size, num_frames)`, *optional*):
            Mask of the valid frames of `speaker_input_features`.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length, num_codebooks)`, *optional*):
            The delayed codec codes of the audio frame at each position (each position predicts the frame of the next
            one); `-100` entries are ignored.

        Example:

        ```python
        >>> from transformers import AutoProcessor, Zonos3MiniForConditionalGeneration

        >>> model_id, revision = "Zyphra/ZONOS3-Mini", "refs/pr/7"  # TODO: no revision at release
        >>> processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        >>> model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision)

        >>> conversation = [{"role": "user", "content": "Hello from ZONOS3-Mini."}]
        >>> inputs = processor.apply_chat_template(
        ...     conversation, tokenize=True, return_dict=True
        ... )
        >>> outputs = model(**inputs)
        >>> logits = outputs.logits  # (batch_size, sequence_length, num_codebooks, codebook_size + 2)
        ```
        """
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            audio_input_ids=audio_input_ids,
            audio_input_ids_mask=audio_input_ids_mask,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            speaker_embeddings=speaker_embeddings,
            speaker_input_features=speaker_input_features,
            speaker_input_features_mask=speaker_input_features_mask,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        logits = logits.view(*logits.shape[:2], self.config.num_codebooks, self.config.audio_vocab_size)
        softcap = self.config.final_logit_softcapping
        logits = softcap * torch.tanh(logits / softcap)

        loss = None
        if labels is not None:
            # position `t` predicts the audio frame of position `t + 1`
            loss = self.loss_function(
                logits=logits[:, :-1].contiguous(),
                labels=None,
                vocab_size=self.config.audio_vocab_size,
                shift_labels=labels[:, 1:].contiguous(),
                **kwargs,
            )

        return Zonos3MiniOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "Zonos3MiniConfig",
    "Zonos3MiniSpeakerEncoderConfig",
    "Zonos3MiniPreTrainedModel",
    "Zonos3MiniSpeakerEncoderPreTrainedModel",
    "Zonos3MiniSpeakerEncoderModel",
    "Zonos3MiniModel",
    "Zonos3MiniForConditionalGeneration",
]
