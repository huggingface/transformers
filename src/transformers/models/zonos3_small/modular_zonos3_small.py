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
from collections.abc import Callable
from dataclasses import dataclass

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...masking_utils import create_bidirectional_mask, create_causal_mask, create_recurrent_attention_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPooling,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
)
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, is_tracing, torch_compilable_check
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ...utils.type_validators import interval, positive_int_field
from ..auto import AutoModel
from ..lara_mini.modeling_lara_mini import LaraMiniRMSNormGated
from ..llama.modeling_llama import apply_rotary_pos_emb, eager_attention_forward
from ..pixtral.modeling_pixtral import PixtralAttentionLayer
from ..zac.modeling_zac import ZacResampler
from ..zonos3_mini.configuration_zonos3_mini import Zonos3MiniConfig
from ..zonos3_mini.modeling_zonos3_mini import (
    Zonos3MiniAttention,
    Zonos3MiniAttentionResidual,
    Zonos3MiniDecoderLayer,
    Zonos3MiniEmbeddings,
    Zonos3MiniExperts,
    Zonos3MiniGatedDeltaNet,
    Zonos3MiniMLP,
    Zonos3MiniPreTrainedModel,
    Zonos3MiniRotaryEmbedding,
    Zonos3MiniSparseMoeBlock,
    Zonos3MiniTopKRouter,
    Zonos3MiniUnweightedRMSNorm,
)
from .generation_zonos3_small import Zonos3SmallGenerationMixin


@auto_docstring(checkpoint="Zyphra/ZONOS3-Small")
@strict
class Zonos3SmallAudioEncoderConfig(PreTrainedConfig):
    r"""
    audio_latent_size (`int`, *optional*, defaults to 1024):
        Size of the latent frames of the context audio (the wave encoder's `latent_size`).
    qk_norm_eps (`float`, *optional*, defaults to 1e-06):
        Epsilon of the (unweighted) query and key norms of the attention layers.

    Example:

    ```python
    >>> from transformers import Zonos3SmallAudioEncoder, Zonos3SmallAudioEncoderConfig

    >>> configuration = Zonos3SmallAudioEncoderConfig()
    >>> model = Zonos3SmallAudioEncoder(configuration)
    ```
    """

    model_type = "zonos3_small_audio_encoder"
    base_config_key = "audio_config"

    audio_latent_size: int = positive_int_field(default=1024)
    hidden_size: int = positive_int_field(default=1024)
    intermediate_size: int = positive_int_field(default=2816)
    num_hidden_layers: int = positive_int_field(default=16)
    num_attention_heads: int = positive_int_field(default=8)
    hidden_act: str = "silu"
    max_position_embeddings: int = 16384
    rms_norm_eps: float = 1e-5
    qk_norm_eps: float = interval(min=0.0)(default=1e-6)
    rope_parameters: RopeParameters | dict | None = None
    attention_dropout: float | int = 0.0
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"`hidden_size` ({self.hidden_size}) must be a multiple of `num_attention_heads` "
                f"({self.num_attention_heads})."
            )


@auto_docstring(checkpoint="Zyphra/ZONOS3-Small")
@strict
class Zonos3SmallWaveEncoderConfig(PreTrainedConfig):
    r"""
    sampling_rate (`int`, *optional*, defaults to 44100):
        Sampling rate of the audio the encoder reads.
    internal_sampling_rate (`int`, *optional*, defaults to 44160):
        Sampling rate the audio is resampled to before the first stage.
    patch_sizes (`list[int]`, *optional*, defaults to `[92, 2, 2, 2, 2, 2]`):
        Number of consecutive inputs each stage merges into one token: samples for the first stage, tokens of the
        previous stage for the others.
    hidden_sizes (`list[int]`, *optional*, defaults to `[512, 768, 768, 768, 768, 1280]`):
        Width of the transformer layers of each stage.
    depths (`list[int]`, *optional*, defaults to `[2, 2, 2, 2, 2, 2]`):
        Number of transformer layers of each stage.
    sliding_windows (`list[int]`, *optional*, defaults to `[480, 480, 480, 480, 300, 150]`):
        Number of tokens each token of a stage attends to, itself and the ones before it.
    lookahead (`int`, *optional*, defaults to 4):
        Number of tokens after it each token also attends to.
    latent_size (`int`, *optional*, defaults to 1024):
        Size of the latent frames the encoder returns, the audio encoder's `audio_latent_size`.
    head_dim (`int`, *optional*, defaults to 64):
        Size of each attention head.
    mlp_ratio (`int`, *optional*, defaults to 4):
        Ratio of the feed-forward size of a layer to its width.
    norm_eps (`float`, *optional*, defaults to 1e-05):
        Epsilon of the layer norms.
    layer_scale_initial_scale (`float`, *optional*, defaults to 0.01):
        Initial value of the scales of the residual branches.
    """

    model_type = "zonos3_small_wave_encoder"
    base_config_key = "wave_encoder_config"

    sampling_rate: int = positive_int_field(default=44100)
    internal_sampling_rate: int = positive_int_field(default=44160)
    patch_sizes: list[int] | tuple[int, ...] = (92, 2, 2, 2, 2, 2)
    hidden_sizes: list[int] | tuple[int, ...] = (512, 768, 768, 768, 768, 1280)
    depths: list[int] | tuple[int, ...] = (2, 2, 2, 2, 2, 2)
    sliding_windows: list[int] | tuple[int, ...] = (480, 480, 480, 480, 300, 150)
    lookahead: int = interval(min=0)(default=4)
    latent_size: int = positive_int_field(default=1024)
    head_dim: int = positive_int_field(default=64)
    mlp_ratio: int = positive_int_field(default=4)
    hidden_act: str = "gelu"
    norm_eps: float = interval(min=0.0)(default=1e-5)
    layer_scale_initial_scale: float = 0.01
    max_position_embeddings: int = 16384
    rope_parameters: RopeParameters | dict | None = None
    attention_dropout: float | int = 0.0
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if not len(self.patch_sizes) == len(self.depths) == len(self.sliding_windows) == len(self.hidden_sizes):
            raise ValueError("`patch_sizes`, `hidden_sizes`, `depths` and `sliding_windows` need one value per stage.")
        if any(hidden_size % self.head_dim for hidden_size in self.hidden_sizes):
            raise ValueError(f"`hidden_sizes` must be multiples of `head_dim` ({self.head_dim}).")
        if any(size % patch for size, patch in zip(self.hidden_sizes[1:], self.patch_sizes[1:])):
            raise ValueError("The width of a stage must be a multiple of its patch size.")

    @property
    def output_sizes(self) -> list[int]:
        """Output size of each stage: the next stage merges `patch_size` of them into one token of its width."""
        sizes = [size // patch for size, patch in zip(self.hidden_sizes[1:], self.patch_sizes[1:])]
        return [*sizes, self.latent_size]

    @property
    def input_sizes(self) -> list[int]:
        """Input size of each stage: `patch_size` samples, or outputs of the previous stage."""
        return [self.patch_sizes[0], *self.hidden_sizes[1:]]

    @property
    def hop_length(self) -> int:
        """Number of samples, at `sampling_rate`, of one latent frame."""
        return math.prod(self.patch_sizes) * self.sampling_rate // self.internal_sampling_rate


@auto_docstring(checkpoint="Zyphra/ZONOS3-Small")
@strict
class Zonos3SmallConfig(Zonos3MiniConfig):
    r"""
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the causal convolution of the gated DeltaNet layers.
    linear_key_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each key head of the gated DeltaNet layers.
    linear_value_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each value head of the gated DeltaNet layers.
    linear_num_key_heads (`int`, *optional*, defaults to 12):
        Number of key heads of the gated DeltaNet layers.
    linear_num_value_heads (`int`, *optional*, defaults to 24):
        Number of value heads of the gated DeltaNet layers.
    qk_norm_eps (`float`, *optional*, defaults to 1e-06):
        Epsilon of the (unweighted) query and key norms of the attention layers.
    moe_latent_size (`int`, *optional*, defaults to 640):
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
    silence_frame (`list[int]`, *optional*):
        The codes of a frame of silence, one per codebook: `generate` ends an audio prompt with
        `generation_config.silence_prefill_frames` of them. The release has none.
    final_logit_softcapping (`float`, *optional*, defaults to 15.0):
        Softcap of the audio and text logits: `cap * tanh(logits / cap)`.
    audio_token_id (`int`, *optional*, defaults to 41088):
        The id of the audio token of `input_ids`, the last id of the vocabulary: each one stands for a frame of
        `audio_input_ids`. The text head predicts every other id.
    audio_start_token_id (`int`, *optional*, defaults to 40968):
        The id of the `⟨audio⟩` control token that opens every audio span.
    context_audio_token_id (`int`, *optional*, defaults to 41087):
        The id of the context-audio tokens of `input_ids`: each one takes one embedding of the audio the model listens
        to (see `audio_values`).
    context_codebooks (`int`, *optional*, defaults to 2):
        Number of codebooks of a frame that are embedded as input; all `num_codebooks` are predicted.
    attention_residual_block_size (`int`, *optional*, defaults to 8):
        Number of sublayer outputs (two per layer) summed into one source of the attention residuals.
    audio_latents_per_token (`int`, *optional*, defaults to 8):
        Most latent frames one context-audio token holds: the stride of a clip (`audio_latents_stride`) is at most this.
    audio_config (`Union[dict, Zonos3SmallAudioEncoderConfig]`, *optional*):
        The configuration of the audio encoder, which encodes the latent frames of the context audio.
    wave_encoder_config (`Union[dict, Zonos3SmallWaveEncoderConfig]`, *optional*):
        The configuration of the wave encoder, which turns the waveform of the context audio into latent frames.
    text_loss_weight (`float`, *optional*, defaults to 12.0):
        Weight of each text target in the training loss, relative to an audio code.
    semantic_codebook_loss_weight (`float`, *optional*, defaults to 3.0):
        Weight of each target of the first (semantic) codebook in the training loss, relative to the other codebooks.

    Example:

    ```python
    >>> from transformers import Zonos3SmallConfig, Zonos3SmallForConditionalGeneration

    >>> configuration = Zonos3SmallConfig()
    >>> model = Zonos3SmallForConditionalGeneration(configuration)
    ```
    """

    # config-defaults-check: skip(gated) Checkpoint not public

    model_type = "zonos3_small"
    sub_configs_defaults = {
        "audio_config": SubConfigSpec(config_class=Zonos3SmallAudioEncoderConfig),
        "wave_encoder_config": SubConfigSpec(config_class=Zonos3SmallWaveEncoderConfig),
    }

    vocab_size: int = 41089
    hidden_size: int = 2560
    intermediate_size: int = 5120
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    head_dim: int = 128
    max_position_embeddings: int = 16384
    linear_num_key_heads: int = 12
    linear_num_value_heads: int = 24
    moe_intermediate_size: int = 2560
    moe_latent_size: int = positive_int_field(default=640)
    num_experts: int = 256
    num_experts_per_tok: int = 8
    pad_token_id: int | None = None
    bos_token_id: int | None = 2
    eos_token_id: int | list[int] | None = 40967
    audio_token_id: int = interval(min=0)(default=41088)
    audio_start_token_id: int = interval(min=0)(default=40968)
    context_audio_token_id: int = interval(min=0)(default=41087)
    context_codebooks: int = positive_int_field(default=2)
    attention_residual_block_size: int = positive_int_field(default=8)
    audio_latents_per_token: int = positive_int_field(default=8)
    audio_config: dict | PreTrainedConfig | None = None
    wave_encoder_config: dict | PreTrainedConfig | None = None
    text_loss_weight: float = interval(min=0.0)(default=12.0)
    semantic_codebook_loss_weight: float = interval(min=0.0)(default=3.0)

    condition_bucket_counts = AttributeError()
    speaker_encoder_config = AttributeError()
    speaker_token_id = AttributeError()

    def validate_architecture(self):
        # the text head predicts every id but the audio token, the last one
        if self.audio_token_id != self.vocab_size - 1:
            raise ValueError(
                f"`audio_token_id` must be the last id, {self.vocab_size - 1}, got {self.audio_token_id}."
            )
        audio_head_dim = self.audio_config.hidden_size // self.audio_config.num_attention_heads
        if audio_head_dim != self.head_dim:
            raise ValueError(
                f"The audio encoder's heads must have the decoder's head size, `head_dim` ({self.head_dim}): got "
                f"{audio_head_dim}."
            )
        if self.wave_encoder_config.latent_size != self.audio_config.audio_latent_size:
            raise ValueError(
                f"The wave encoder's `latent_size` ({self.wave_encoder_config.latent_size}) must be the audio "
                f"encoder's `audio_latent_size` ({self.audio_config.audio_latent_size})."
            )


@auto_docstring
@dataclass
class Zonos3SmallOutputWithPast(MoeCausalLMOutputWithPast):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` or `audio_labels` is provided):
        Next-token cross-entropy of the text and the audio codebooks, a weighted mean over the supervised targets
        (weights `config.text_loss_weight` and `config.semantic_codebook_loss_weight`, as the original's training).
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, vocab_size - 1)`):
        Softcapped logits of the text head (every id but the audio token).
    audio_logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, num_codebooks, codebook_size + 2)`):
        Softcapped logits of each audio codebook.
    """

    audio_logits: torch.FloatTensor | None = None


class Zonos3SmallRMSNorm(nn.RMSNorm):
    """
    `torch.nn.RMSNorm`, as the original: one rounding in bfloat16, where `LlamaRMSNorm` rounds twice (enough to flip
    router top-k picks).
    """


class Zonos3SmallUnweightedRMSNorm(Zonos3MiniUnweightedRMSNorm):
    """RMS norm without weight, in float32 and rounded once to the input dtype, as [`Zonos3SmallRMSNorm`]."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return hidden_states.to(input_dtype)


class Zonos3SmallRMSNormGated(LaraMiniRMSNormGated):
    """
    Gated RMS norm of the DeltaNet output, in float32 up to the gated output as the original (Qwen3.5's rounds the
    normalized output to the input dtype before the weight).
    """


class Zonos3SmallRotaryEmbedding(Zonos3MiniRotaryEmbedding):
    pass


class Zonos3SmallGatedDeltaNet(Zonos3MiniGatedDeltaNet):
    def __init__(self, config: Zonos3SmallConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        # as the original: the decays are float32 (`_keep_in_fp32_modules_strict`), whatever the default dtype
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads, dtype=torch.float32))
        A = torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))


class Zonos3SmallAttention(Zonos3MiniAttention):
    pass


class Zonos3SmallMLP(Zonos3MiniMLP):
    pass


class Zonos3SmallExperts(Zonos3MiniExperts):
    pass


class Zonos3SmallTopKRouter(Zonos3MiniTopKRouter):
    pass


class Zonos3SmallSparseMoeBlock(Zonos3MiniSparseMoeBlock):
    pass


class Zonos3SmallAttentionResidual(Zonos3MiniAttentionResidual):
    """
    Block attention residual, as [`Inkling2BlockAttentionResidual`]: a softmax-weighted sum over the sources, each a
    sum of `config.attention_residual_block_size` sublayer outputs (the normalized embeddings come first). Unlike it,
    the raw sources are mixed and the scores are not scaled.
    """


class Zonos3SmallAudioEncoderAttention(nn.Module):
    """
    Bidirectional attention of the audio encoder: unweighted query / key norms and a learned per-head temperature on
    the queries, as [`Zonos3SmallAttention`], without its output gate.
    """

    def __init__(self, config: Zonos3SmallAudioEncoderConfig):
        super().__init__()
        self.config = config
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = 1
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.q_norm = Zonos3SmallUnweightedRMSNorm(config.qk_norm_eps)
        self.k_norm = Zonos3SmallUnweightedRMSNorm(config.qk_norm_eps)
        # the released checkpoint's shape (the decoder's attention holds `(num_heads,)`)
        self.temperature = nn.Parameter(torch.ones(1, config.num_attention_heads, 1))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        query_states = query_states * self.temperature.abs().unsqueeze(-1)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # float32 cos/sin: the rotation runs in float32, as the original does
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        query_states, key_states = query_states.to(value_states.dtype), key_states.to(value_states.dtype)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Zonos3SmallAudioEncoderLayer(PixtralAttentionLayer):
    def __init__(self, config: Zonos3SmallAudioEncoderConfig):
        super().__init__(config)
        self.attention_norm = Zonos3SmallRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention = Zonos3SmallAudioEncoderAttention(config)
        self.ffn_norm = Zonos3SmallRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Zonos3SmallResampler(ZacResampler):
    """
    `torchaudio`'s sinc resampler, between the `sampling_rate` and the `internal_sampling_rate` of the wave encoder: a
    centred convolution, each block of `orig_freq // gcd` samples in becoming one sample per output channel.
    """


class Zonos3SmallWaveEncoderAttention(nn.Module):
    def __init__(self, config: Zonos3SmallConfig, stage_idx: int):
        super().__init__()
        # the model's config: it holds the attention implementation
        self.config = config
        hidden_size = config.wave_encoder_config.hidden_sizes[stage_idx]
        self.head_dim = config.wave_encoder_config.head_dim
        self.num_key_value_groups = 1
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.wave_encoder_config.attention_dropout
        self.is_causal = False
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # float32 cos/sin: the rotation runs in float32, as the original does
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        query_states, key_states = query_states.to(value_states.dtype), key_states.to(value_states.dtype)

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


class Zonos3SmallWaveEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Zonos3SmallConfig, stage_idx: int):
        super().__init__()
        self.attn = Zonos3SmallWaveEncoderAttention(config, stage_idx)
        config = config.wave_encoder_config
        hidden_size = config.hidden_sizes[stage_idx]
        self.input_layernorm = nn.LayerNorm(hidden_size, eps=config.norm_eps)
        self.attn_layer_scale = nn.Parameter(torch.full((hidden_size,), config.layer_scale_initial_scale))
        self.post_attention_layernorm = nn.LayerNorm(hidden_size, eps=config.norm_eps)
        self.fc1 = nn.Linear(hidden_size, config.mlp_ratio * hidden_size, bias=False)
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc2 = nn.Linear(config.mlp_ratio * hidden_size, hidden_size, bias=False)
        self.mlp_layer_scale = nn.Parameter(torch.full((hidden_size,), config.layer_scale_initial_scale))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states, _ = self.attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + self.attn_layer_scale * hidden_states

        residual = hidden_states
        hidden_states = self.fc2(self.activation_fn(self.fc1(self.post_attention_layernorm(hidden_states))))
        return residual + self.mlp_layer_scale * hidden_states


class Zonos3SmallWaveEncoderStage(nn.Module):
    """
    A stage of the wave encoder, as [`ZacEncoderStage`]: `patch_size` consecutive inputs merged into one token, then an
    input projection, transformer layers and an output projection. Each token attends to the `sliding_window` tokens
    up to itself and to the `config.lookahead` tokens after it.
    """

    def __init__(self, config: Zonos3SmallConfig, stage_idx: int):
        super().__init__()
        self.config = config
        wave_config = config.wave_encoder_config
        self.patch_size = wave_config.patch_sizes[stage_idx]
        self.sliding_window = wave_config.sliding_windows[stage_idx]
        self.lookahead = wave_config.lookahead
        hidden_size = wave_config.hidden_sizes[stage_idx]
        self.input_proj = nn.Linear(wave_config.input_sizes[stage_idx], hidden_size, bias=False)
        self.layers = nn.ModuleList(
            [Zonos3SmallWaveEncoderLayer(config, stage_idx) for _ in range(wave_config.depths[stage_idx])]
        )
        self.output_proj = nn.Linear(hidden_size, wave_config.output_sizes[stage_idx], bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        padding_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        hidden_states = hidden_states.unflatten(1, (-1, self.patch_size)).flatten(2)
        hidden_states = self.input_proj(hidden_states)

        sliding_window, lookahead = self.sliding_window, self.lookahead
        attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=padding_mask,
            and_mask_function=lambda batch_idx, head_idx, q_idx, kv_idx: (
                (kv_idx > q_idx - sliding_window) & (kv_idx <= q_idx + lookahead)
            ),
        )

        position_embeddings = tuple(embedding[:, : hidden_states.shape[1]] for embedding in position_embeddings)
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, position_embeddings, **kwargs)
        return self.output_proj(hidden_states)


class Zonos3SmallWaveEncoder(nn.Module):
    """
    The wave encoder: a waveform to the latent frames the audio encoder reads. The audio is resampled, cut into
    patches of samples and passed through transformer stages, each merging consecutive tokens of the previous one,
    down to one latent per frame of `config.hop_length` samples.
    """

    def __init__(self, config: Zonos3SmallConfig):
        super().__init__()
        self.config = config.wave_encoder_config
        self.resampler = Zonos3SmallResampler(self.config.sampling_rate, self.config.internal_sampling_rate)
        self.rotary_emb = Zonos3SmallRotaryEmbedding(self.config)
        self.stages = nn.ModuleList(
            [Zonos3SmallWaveEncoderStage(config, stage_idx) for stage_idx in range(len(self.config.depths))]
        )

    def forward(
        self,
        audio_values: torch.Tensor,
        audio_values_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        `(num_clips, num_samples)` -> the latents `(num_clips, num_frames, latent_size)` and the mask of the frames of
        each clip, `(num_clips, num_frames)`.
        """
        hop_length, internal_hop_length = self.config.hop_length, math.prod(self.config.patch_sizes)
        if audio_values_mask is None:
            audio_values_mask = torch.ones_like(audio_values, dtype=torch.bool)
        audio_values = audio_values * audio_values_mask
        num_frames = -(-audio_values_mask.sum(-1) // hop_length)
        max_frames = int(num_frames.max())
        latents_mask = torch.arange(max_frames, device=audio_values.device) < num_frames[:, None]

        # resampled with one frame of silence before the clip and two after
        num_samples = (max_frames + 3) * hop_length
        audio_values = nn.functional.pad(audio_values, (hop_length, 0))[:, :num_samples]
        audio_values = nn.functional.pad(audio_values, (0, num_samples - audio_values.shape[-1]))
        hidden_states = self.resampler(audio_values.float())
        hidden_states = hidden_states[:, internal_hop_length : (max_frames + 1) * internal_hop_length, None]
        hidden_states = hidden_states.to(self.stages[0].input_proj.weight.dtype)

        # positions of the first stage, the longest: each stage takes as many as it has tokens
        num_tokens = hidden_states.shape[1] // self.config.patch_sizes[0]
        position_ids = torch.arange(num_tokens, device=hidden_states.device)[None]
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        tokens_per_frame = internal_hop_length
        for stage in self.stages:
            tokens_per_frame = tokens_per_frame // stage.patch_size
            padding_mask = latents_mask.repeat_interleave(tokens_per_frame, dim=1)
            hidden_states = stage(hidden_states, padding_mask, position_embeddings, **kwargs)
        return hidden_states, latents_mask


class Zonos3SmallAudioProjector(nn.Module):
    """
    Maps each group of `stride` consecutive frames of a clip to one context-audio token: an MLP of the stacked
    encoded frames (as [`VoxtralMultiModalProjector`]) plus a linear map of the stacked raw latents. A group has
    `config.audio_latents_per_token` slots; the slots past the clip's stride or its last frame are zero.
    """

    def __init__(self, config: Zonos3SmallConfig):
        super().__init__()
        self.latents_per_token = config.audio_latents_per_token
        self.linear_1 = nn.Linear(
            config.audio_latents_per_token * config.audio_config.hidden_size, config.hidden_size, bias=False
        )
        self.linear_2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.act = ACT2FN["gelu"]
        self.latents_proj = nn.Linear(
            config.audio_latents_per_token * config.audio_config.audio_latent_size, config.hidden_size
        )

    def _group_frames(self, frames: torch.Tensor, lengths: torch.Tensor, stride: torch.Tensor) -> torch.Tensor:
        """`[num_clips, num_frames, dim]` -> `[num_tokens, latents_per_token * dim]`, the tokens of each clip in order."""
        num_clips, num_frames, _ = frames.shape
        token_idx = torch.arange(num_frames, device=frames.device)
        slot_idx = torch.arange(self.latents_per_token, device=frames.device)
        frame_idx = token_idx[None, :, None] * stride[:, None, None] + slot_idx  # [num_clips, num_frames, slots]
        valid = (slot_idx < stride[:, None, None]) & (frame_idx < lengths[:, None, None])
        clip_idx = torch.arange(num_clips, device=frames.device)[:, None, None]
        grouped = frames[clip_idx, frame_idx.clamp(max=num_frames - 1)] * valid[..., None]
        # a clip of `length` frames gives ceil(length / stride) tokens
        token_mask = token_idx[None] * stride[:, None] < lengths[:, None]
        return grouped.flatten(-2)[token_mask]

    def forward(
        self,
        encoded: torch.Tensor,
        audio_latents: torch.Tensor,
        audio_latents_mask: torch.Tensor,
        audio_latents_stride: torch.Tensor,
    ) -> torch.Tensor:
        lengths = audio_latents_mask.sum(-1)
        encoded = self._group_frames(encoded, lengths, audio_latents_stride)
        audio_latents = self._group_frames(audio_latents, lengths, audio_latents_stride)
        hidden_states = self.linear_2(self.act(self.linear_1(encoded)))
        return hidden_states + self.latents_proj(audio_latents)


# Differs from the parent: `context_codebooks` codebooks are embedded, not `num_codebooks`
class Zonos3SmallEmbeddings(Zonos3MiniEmbeddings):
    def __init__(self, config: Zonos3SmallConfig):
        super().__init__(config)
        self.embed_audio_tokens = nn.Embedding(config.context_codebooks * config.audio_vocab_size, config.hidden_size)
        self.audio_tokens_offsets = nn.Buffer(
            torch.arange(config.context_codebooks) * config.audio_vocab_size, persistent=False
        )


class Zonos3SmallDecoderLayer(Zonos3MiniDecoderLayer):
    """
    [`Zonos3MiniDecoderLayer`] with block attention residuals: the layer carries the closed blocks and the partial sum
    of the current one, as [`Inkling2SlidingDecoderLayer`]; a new block starts every `attention_residual_block_size // 2`
    layers (two sublayer outputs per layer).

    The released checkpoint uses full attention on every fourth layer (3, 7, ..., 47) and gated DeltaNet on the others,
    a dense MLP on layer 0 and the sparse mixture of experts on layers 1-47.
    """

    def __init__(self, config: Zonos3SmallConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.starts_new_block = layer_idx % (config.attention_residual_block_size // 2) == 0

    def forward(
        self,
        partial: torch.Tensor,
        completed: torch.Tensor | None,
        queries: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache: Cache | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        partial (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
            The sum of the sublayer outputs of the current block (the normalized embeddings before the first block).
        completed (`torch.Tensor` of shape `(num_blocks, batch_size, sequence_length, hidden_size)`, *optional*):
            The closed blocks: the normalized embeddings, then one sum per block.
        queries (`torch.Tensor` of shape `(2, hidden_size)`):
            The attention residual queries of the token mixer's and of the feed-forward's input.

        Returns the updated `partial` and `completed`.
        """
        sources = partial[None] if completed is None else torch.cat((completed, partial[None]))
        hidden_states = self.input_layernorm(self.attention_residual(sources, queries[0]))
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
        if self.starts_new_block:
            completed, partial = sources, mixer_output
        else:
            partial = partial + mixer_output
        hidden_states = self.attention_residual(torch.cat((completed, partial[None])), queries[1])
        return partial + self.mlp(self.post_attention_layernorm(hidden_states)), completed


@auto_docstring
class Zonos3SmallPreTrainedModel(Zonos3MiniPreTrainedModel):
    config: Zonos3SmallConfig
    _no_split_modules = ["Zonos3SmallDecoderLayer", "Zonos3SmallAudioEncoderLayer", "Zonos3SmallWaveEncoder"]
    # as the original: the routers' balancing biases and the DeltaNet decays stay in float32
    _keep_in_fp32_modules_strict = ["balancing_biases", "A_log", "dt_bias"]
    _keys_to_ignore_on_load_missing = AttributeError()
    _can_record_outputs = {
        "hidden_states": Zonos3SmallDecoderLayer,
        "attentions": Zonos3SmallAttention,
        "router_logits": OutputRecorder(Zonos3SmallTopKRouter, index=0),
    }

    @torch.no_grad()
    def _init_weights(self, module):
        # not Mini's chain: its embeddings hold `num_codebooks` offsets, these `context_codebooks`
        PreTrainedModel._init_weights(self, module)
        std = self.config.initializer_range
        if isinstance(module, Zonos3SmallGatedDeltaNet):
            init.ones_(module.dt_bias)
            init.copy_(module.A_log, torch.empty_like(module.A_log).uniform_(0.01, 16).log_())
        elif isinstance(module, Zonos3SmallAttention):
            init.ones_(module.temperature)
        elif isinstance(module, Zonos3SmallTopKRouter):
            init.normal_(module.weight, mean=0.0, std=std)
            init.zeros_(module.balancing_biases)
        elif isinstance(module, Zonos3SmallExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Zonos3SmallEmbeddings):
            init.copy_(
                module.audio_tokens_offsets, torch.arange(self.config.context_codebooks) * self.config.audio_vocab_size
            )
        elif isinstance(module, Zonos3SmallModel):
            init.zeros_(module.attention_residual_queries)
        elif isinstance(module, Zonos3SmallWaveEncoderLayer):
            init.constant_(module.attn_layer_scale, self.config.wave_encoder_config.layer_scale_initial_scale)
            init.constant_(module.mlp_layer_scale, self.config.wave_encoder_config.layer_scale_initial_scale)


@auto_docstring
class Zonos3SmallAudioEncoderPreTrainedModel(PreTrainedModel):
    config: Zonos3SmallAudioEncoderConfig
    base_model_prefix = "audio_tower"
    main_input_name = "audio_latents"
    input_modalities = ("audio",)
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _no_split_modules = ["Zonos3SmallAudioEncoderLayer"]
    _can_record_outputs = {
        "hidden_states": Zonos3SmallAudioEncoderLayer,
        "attentions": Zonos3SmallAudioEncoderAttention,
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Zonos3SmallAudioEncoderAttention):
            init.ones_(module.temperature)


@auto_docstring(
    custom_intro="""
    The ZONOS3-Small audio encoder: a bidirectional transformer over the latent frames of each context-audio clip
    (the role of [`Qwen2AudioEncoder`], on the wave encoder's latents instead of mel features).
    """
)
class Zonos3SmallAudioEncoder(Zonos3SmallAudioEncoderPreTrainedModel):
    def __init__(self, config: Zonos3SmallAudioEncoderConfig):
        super().__init__(config)
        self.input_norm = Zonos3SmallRMSNorm(config.audio_latent_size, eps=config.rms_norm_eps)
        self.input_proj = nn.Linear(config.audio_latent_size, config.hidden_size, bias=False)
        self.rotary_emb = Zonos3SmallRotaryEmbedding(config)
        self.layers = nn.ModuleList([Zonos3SmallAudioEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = Zonos3SmallRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        audio_latents: torch.FloatTensor,
        audio_latents_mask: torch.BoolTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutput:
        r"""
        audio_latents (`torch.FloatTensor` of shape `(num_clips, num_frames, audio_latent_size)`):
            Latent frames of the context-audio clips, as the wave encoder of [`Zonos3SmallModel`] gives them.
        audio_latents_mask (`torch.BoolTensor` of shape `(num_clips, num_frames)`, *optional*):
            Mask of the valid frames of `audio_latents`: the padded frames of the output hold no meaningful values.
        """
        hidden_states = self.input_proj(self.input_norm(audio_latents))
        position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None]
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        attention_mask = create_bidirectional_mask(
            config=self.config, inputs_embeds=hidden_states, attention_mask=audio_latents_mask
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, position_embeddings, **kwargs)
        return BaseModelOutput(last_hidden_state=self.norm(hidden_states))


@auto_docstring
class Zonos3SmallModel(Zonos3SmallPreTrainedModel):
    def __init__(self, config: Zonos3SmallConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_audio_tokens = Zonos3SmallEmbeddings(config)
        self.embed_norm = Zonos3SmallUnweightedRMSNorm(config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [Zonos3SmallDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Zonos3SmallRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Zonos3SmallRotaryEmbedding(config=config)
        self.attention_residual = Zonos3SmallAttentionResidual(config)
        self.attention_residual_queries = nn.Parameter(
            torch.zeros(2 * config.num_hidden_layers + 1, config.hidden_size)
        )
        self.audio_tower = AutoModel.from_config(config.audio_config)
        self.audio_projector = Zonos3SmallAudioProjector(config)
        self.wave_encoder = Zonos3SmallWaveEncoder(config)
        self.post_init()

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.FloatTensor,
        audio_embeds: torch.FloatTensor | None = None,
        audio_features: torch.FloatTensor | None = None,
    ) -> tuple[torch.BoolTensor, torch.BoolTensor]:
        """
        Masks of the audio tokens and of the context-audio tokens, from `input_ids` or `inputs_embeds`, checked to
        count as many as `audio_embeds` has frames and `audio_features` has embeddings.
        """
        if input_ids is None:
            token_ids = torch.tensor(
                [self.config.audio_token_id, self.config.context_audio_token_id], device=inputs_embeds.device
            )
            audio_token_embeds, context_audio_token_embeds = self.embed_tokens(token_ids)
            audio_token_mask = (inputs_embeds == audio_token_embeds).all(-1)
            context_audio_mask = (inputs_embeds == context_audio_token_embeds).all(-1)
        else:
            audio_token_mask = input_ids == self.config.audio_token_id
            context_audio_mask = input_ids == self.config.context_audio_token_id

        if not is_tracing():
            if audio_embeds is not None:
                num_audio_tokens = audio_token_mask.sum()
                num_audio_frames = audio_embeds.numel() // audio_embeds.shape[-1]
                torch_compilable_check(
                    num_audio_tokens == num_audio_frames,
                    f"Audio tokens and audio frames do not match, tokens: {num_audio_tokens}, frames: {num_audio_frames}",
                )
            if audio_features is not None:
                num_context_tokens = context_audio_mask.sum()
                torch_compilable_check(
                    num_context_tokens == audio_features.shape[0],
                    f"Context-audio tokens and audio embeddings do not match, tokens: {num_context_tokens}, "
                    f"embeddings: {audio_features.shape[0]}",
                )
        return audio_token_mask[..., None].to(inputs_embeds.device), context_audio_mask[..., None].to(
            inputs_embeds.device
        )

    @can_return_tuple
    @auto_docstring(custom_intro="Embeds the context audio: one embedding per context-audio token.")
    def get_audio_features(
        self,
        audio_values: torch.FloatTensor,
        audio_values_mask: torch.BoolTensor | None,
        audio_latents_stride: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        audio_values (`torch.FloatTensor` of shape `(num_clips, num_samples)`):
            Waveforms of the context audio clips, right-padded (see [`Zonos3SmallProcessor`]).
        audio_values_mask (`torch.BoolTensor` of shape `(num_clips, num_samples)`):
            Mask of the valid samples of `audio_values`.
        audio_latents_stride (`torch.LongTensor` of shape `(num_clips,)`):
            Number of latent frames per context-audio token of each clip (2 for a voice reference, 4 for listened
            audio).
        """
        audio_latents, audio_latents_mask = self.wave_encoder(audio_values, audio_values_mask)
        # with a device map the wave encoder can sit on another device than the audio encoder
        audio_latents = audio_latents.to(self.audio_projector.latents_proj.weight.device)
        audio_latents_mask = audio_latents_mask.to(audio_latents.device)
        encoded = self.audio_tower(audio_latents, audio_latents_mask, return_dict=True).last_hidden_state
        audio_embeds = self.audio_projector(encoded, audio_latents, audio_latents_mask, audio_latents_stride)
        return BaseModelOutputWithPooling(last_hidden_state=encoded, pooler_output=audio_embeds)

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    # the common `test_bc_cache_name_forward` requires the `past_key_values` alias
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        audio_input_ids: torch.LongTensor | None = None,
        audio_input_ids_mask: torch.BoolTensor | None = None,
        audio_values: torch.FloatTensor | None = None,
        audio_values_mask: torch.BoolTensor | None = None,
        audio_latents_stride: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        r"""
        audio_input_ids (`torch.LongTensor` of shape `(batch_size, num_audio_frames, num_codebooks)`, *optional*):
            The delayed codec codes of the audio frames (see [`Zonos3SmallProcessor`]): the frames of each item take
            its audio tokens (`config.audio_token_id`) of `input_ids`, in order. Only the first
            `config.context_codebooks` codebooks are embedded.
        audio_input_ids_mask (`torch.BoolTensor` of shape `(batch_size, num_audio_frames)`, *optional*):
            Mask of the valid frames of `audio_input_ids` (they are left-padded). All frames are valid if not given.
        audio_values (`torch.FloatTensor` of shape `(num_clips, num_samples)`, *optional*):
            Waveforms of the audio the model listens to, right-padded: their embeddings (see
            [`~Zonos3SmallModel.get_audio_features`]) take the context-audio tokens (`config.context_audio_token_id`)
            of `input_ids`, in order.
        audio_values_mask (`torch.BoolTensor` of shape `(num_clips, num_samples)`, *optional*):
            Mask of the valid samples of `audio_values`.
        audio_latents_stride (`torch.LongTensor` of shape `(num_clips,)`, *optional*):
            Number of latent frames per context-audio token of each clip.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        audio_embeds = None
        # a prompt without frames (text, or before the first generated frame) only holds padding frames
        if audio_input_ids is not None and audio_input_ids.shape[1] > 0:
            audio_embeds = self.embed_audio_tokens(audio_input_ids[..., : self.config.context_codebooks])
            if audio_input_ids_mask is not None:
                audio_embeds = audio_embeds[audio_input_ids_mask.to(audio_embeds.device)]

        audio_features = None
        if audio_values is not None:
            audio_features = self.get_audio_features(
                audio_values, audio_values_mask, audio_latents_stride, return_dict=True
            ).pooler_output

        audio_token_mask, context_audio_mask = self.get_placeholder_mask(
            input_ids, inputs_embeds, audio_embeds, audio_features
        )
        # every position adds the embeddings of a frame: its own on the audio tokens, the (trained) padding frame on
        # the others
        padding_frames = torch.full(
            (*inputs_embeds.shape[:-1], self.config.context_codebooks),
            self.config.audio_stream_bos_id,
            device=inputs_embeds.device,
        )
        frame_embeds = self.embed_audio_tokens(padding_frames)
        if audio_embeds is not None:
            frame_embeds = frame_embeds.masked_scatter(audio_token_mask, audio_embeds.to(frame_embeds.device))
        inputs_embeds = inputs_embeds + frame_embeds

        if audio_features is not None:
            inputs_embeds = inputs_embeds.masked_scatter(
                context_audio_mask, audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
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
        queries = self.attention_residual_queries
        partial, completed = self.embed_norm(inputs_embeds), None
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            partial, completed = decoder_layer(
                partial,
                completed,
                queries[2 * layer_idx : 2 * layer_idx + 2],
                attention_mask=causal_mask_mapping[self.config.layer_types[layer_idx]],
                position_embeddings=position_embeddings,
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )

        # with a device map the last layer can sit on another device than the queries
        sources = torch.cat((completed, partial[None])).to(queries.device)
        hidden_states = self.norm(self.attention_residual(sources, queries[-1]))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


@auto_docstring(
    custom_intro="""
    ZONOS3-Small with a text head and one head per audio codebook.
    """
)
class Zonos3SmallForConditionalGeneration(Zonos3SmallPreTrainedModel, Zonos3SmallGenerationMixin):
    output_modalities = ("audio", "text")
    # the loss is a weighted mean over the targets of its own batch: `Trainer` divides it by the accumulation steps
    accepts_loss_kwargs = False

    def __init__(self, config: Zonos3SmallConfig):
        super().__init__(config)
        self.model = Zonos3SmallModel(config)
        # every id but the audio token, the last one
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size - 1, bias=False)
        self.audio_lm_head = nn.Linear(config.hidden_size, config.num_codebooks * config.audio_vocab_size, bias=False)
        self.post_init()

    @auto_docstring
    def get_audio_features(
        self,
        audio_values: torch.FloatTensor,
        audio_values_mask: torch.BoolTensor | None,
        audio_latents_stride: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        audio_values (`torch.FloatTensor` of shape `(num_clips, num_samples)`):
            Waveforms of the context audio clips, right-padded (see [`Zonos3SmallProcessor`]).
        audio_values_mask (`torch.BoolTensor` of shape `(num_clips, num_samples)`):
            Mask of the valid samples of `audio_values`.
        audio_latents_stride (`torch.LongTensor` of shape `(num_clips,)`):
            Number of latent frames per context-audio token of each clip (2 for a voice reference, 4 for listened
            audio).
        """
        return self.model.get_audio_features(audio_values, audio_values_mask, audio_latents_stride, **kwargs)

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        audio_input_ids: torch.LongTensor | None = None,
        audio_input_ids_mask: torch.BoolTensor | None = None,
        audio_values: torch.FloatTensor | None = None,
        audio_values_mask: torch.BoolTensor | None = None,
        audio_latents_stride: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        audio_labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Zonos3SmallOutputWithPast:
        r"""
        audio_input_ids (`torch.LongTensor` of shape `(batch_size, num_audio_frames, num_codebooks)`, *optional*):
            The delayed codec codes of the audio frames (see [`Zonos3SmallProcessor`]): the frames of each item take
            its audio tokens (`config.audio_token_id`) of `input_ids`, in order. Only the first
            `config.context_codebooks` codebooks are embedded.
        audio_input_ids_mask (`torch.BoolTensor` of shape `(batch_size, num_audio_frames)`, *optional*):
            Mask of the valid frames of `audio_input_ids` (they are left-padded). All frames are valid if not given.
        audio_values (`torch.FloatTensor` of shape `(num_clips, num_samples)`, *optional*):
            Waveforms of the audio the model listens to, right-padded: their embeddings (see
            [`~Zonos3SmallModel.get_audio_features`]) take the context-audio tokens (`config.context_audio_token_id`)
            of `input_ids`, in order.
        audio_values_mask (`torch.BoolTensor` of shape `(num_clips, num_samples)`, *optional*):
            Mask of the valid samples of `audio_values`.
        audio_latents_stride (`torch.LongTensor` of shape `(num_clips,)`, *optional*):
            Number of latent frames per context-audio token of each clip.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            The text token at each position (each position predicts the token of the next one); `-100` entries are
            ignored.
        audio_labels (`torch.LongTensor` of shape `(batch_size, sequence_length, num_codebooks)`, *optional*):
            The delayed codec codes of the audio frame at each position (each position predicts the frame of the next
            one); `-100` entries are ignored.
        """
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            audio_input_ids=audio_input_ids,
            audio_input_ids_mask=audio_input_ids_mask,
            audio_values=audio_values,
            audio_values_mask=audio_values_mask,
            audio_latents_stride=audio_latents_stride,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden_states = hidden_states[:, slice_indices, :]
        softcap = self.config.final_logit_softcapping
        logits = softcap * torch.tanh(self.lm_head(hidden_states) / softcap)

        audio_logits = self.audio_lm_head(hidden_states)
        audio_logits = audio_logits.view(*audio_logits.shape[:2], self.config.num_codebooks, -1)
        audio_logits = softcap * torch.tanh(audio_logits / softcap)

        loss = None
        if labels is not None or audio_labels is not None:
            # position `t` predicts position `t + 1`: a weighted mean over the supervised targets, so every term is
            # divided by the total weight (`num_items_in_batch`) and the terms are summed
            config = self.config
            num_items = 0
            if labels is not None:
                text_targets = labels[:, 1:].contiguous()
                num_items = config.text_loss_weight * (text_targets != -100).sum()
            if audio_labels is not None:
                audio_targets = audio_labels[:, 1:].contiguous()
                supervised = (audio_targets != -100).sum((0, 1))
                num_items = num_items + config.semantic_codebook_loss_weight * supervised[0] + supervised[1:].sum()
            loss = 0.0
            if labels is not None:
                loss = config.text_loss_weight * self.loss_function(
                    logits[:, :-1].contiguous(),
                    None,
                    logits.shape[-1],
                    shift_labels=text_targets,
                    num_items_in_batch=num_items,
                )
            if audio_labels is not None:
                # the classes are the codes and end-of-audio (the id right after them); padding is never a target
                num_classes = config.codebook_size + 1
                scores = audio_logits[:, :-1, :, :num_classes]
                for codebooks, weight in ((slice(0, 1), config.semantic_codebook_loss_weight), (slice(1, None), 1.0)):
                    loss = loss + weight * self.loss_function(
                        scores[:, :, codebooks].contiguous(),
                        None,
                        num_classes,
                        shift_labels=audio_targets[:, :, codebooks].contiguous(),
                        num_items_in_batch=num_items,
                    )

        return Zonos3SmallOutputWithPast(
            loss=loss,
            logits=logits,
            audio_logits=audio_logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "Zonos3SmallAudioEncoderConfig",
    "Zonos3SmallWaveEncoderConfig",
    "Zonos3SmallConfig",
    "Zonos3SmallAudioEncoderPreTrainedModel",
    "Zonos3SmallAudioEncoder",
    "Zonos3SmallPreTrainedModel",
    "Zonos3SmallModel",
    "Zonos3SmallForConditionalGeneration",
]
