# Copyright 2026 Runway and The HuggingFace Inc. team. All rights reserved.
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
from typing import cast

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...masking_utils import create_bidirectional_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..aria.modeling_aria import AriaExperts
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3DecoderLayer,
    DeepseekV3MLP,
    DeepseekV3MoE,
    DeepseekV3PreTrainedModel,
    DeepseekV3TopkRouter,
)
from ..gemma.modeling_gemma import GemmaRMSNorm
from ..gemma4.modeling_gemma4 import apply_rotary_pos_emb
from ..llama.modeling_llama import (
    LlamaMLP,
    LlamaRotaryEmbedding,
    eager_attention_forward,
)
from ..nanochat.modeling_nanochat import NanoChatAttention


@auto_docstring(checkpoint="runwayml/praxis-1-droid-lerobot")
@strict
class PraxisVideoConfig(PreTrainedConfig):
    r"""
    first_k_dense_replace (`int`, *optional*, defaults to 2):
        Number of first layers with a dense feed-forward. The other layers have a mixture of experts.
    latent_channels (`int`, *optional*, defaults to 48):
        Number of channels of the video latents.
    patch_size (`int`, *optional*, defaults to 2):
        Side of the square latent patches of the encoder tower.
    num_registers (`int`, *optional*, defaults to 4):
        Number of learned register tokens.
    timestep_embedding_size (`int`, *optional*, defaults to 128):
        Number of Fourier features of the flow time.
    row_position_stride (`int`, *optional*, defaults to 360):
        Rotary position step between two latent rows.
    frame_position_stride (`int`, *optional*, defaults to 129600):
        Rotary position step between two latent frames.
    text_hidden_size (`int`, *optional*, defaults to 2048):
        Size of the text encoder hidden states. Only the encoder tower reads text.
    tap_layers (`list[int]`, *optional*):
        Layers whose outputs the cross-attention layers of the action expert read, in order. Only used by the
        encoder tower.
    """

    model_type = "praxis_video"
    base_config_key = "encoder_config"
    default_theta = 26_000_000.0

    hidden_size: int = 3072
    intermediate_size: int = 11520
    moe_intermediate_size: int = 1280
    num_hidden_layers: int = 14
    first_k_dense_replace: int = 2
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_local_experts: int = 128
    num_experts_per_tok: int = 8
    n_shared_experts: int = 1
    routed_scaling_factor: float = 2.5
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    rope_parameters: RopeParameters | dict | None = None
    max_position_embeddings: int = 90_000_000
    attention_bias: bool = False
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    latent_channels: int = 48
    patch_size: int = 2
    num_registers: int = 4
    timestep_embedding_size: int = 128
    row_position_stride: int = 360
    frame_position_stride: int = 129_600
    text_hidden_size: int = 2048
    tap_layers: list[int] | None = None

    def __post_init__(self, **kwargs):
        if self.tap_layers is None:
            self.tap_layers = [0, 2, 4, 6, 7, 9, 11, 13]
        kwargs.setdefault("partial_rotary_factor", 0.5)
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="runwayml/praxis-1-droid-lerobot")
@strict
class PraxisActionExpertConfig(PreTrainedConfig):
    r"""
    frequency_embedding_size (`int`, *optional*, defaults to 256):
        Size of the sinusoidal features of the flow time.
    max_period (`float`, *optional*, defaults to 10000.0):
        Longest period of the sinusoidal features of the flow time.
    action_size (`int`, *optional*, defaults to 40):
        Size of one action token: the actions of one latent frame, flattened.
    proprio_size (`int`, *optional*, defaults to 10):
        Size of the robot state of one chunk.
    num_future_tokens (`int`, *optional*, defaults to 8):
        Number of learned tokens per chunk between the robot state and the actions.
    max_chunks (`int`, *optional*, defaults to 16):
        Number of rows of the per-chunk embedding of the future tokens.
    encoder_hidden_size (`int`, *optional*, defaults to 3072):
        Hidden size of the encoder tower that the cross-attention layers read.
    """

    model_type = "praxis_action_expert"
    base_config_key = "action_expert_config"
    default_theta = 26_000_000.0

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 16
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 64
    hidden_act: str = "gelu_pytorch_tanh"
    mlp_bias: bool = True
    attention_bias: bool = False
    attention_dropout: float = 0.0
    rms_norm_eps: float = 1e-4
    layer_norm_eps: float = 1e-6
    rope_parameters: RopeParameters | dict | None = None
    max_position_embeddings: int = 90_000_000
    frequency_embedding_size: int = 256
    max_period: float = 10_000.0
    action_size: int = 40
    proprio_size: int = 10
    num_future_tokens: int = 8
    max_chunks: int = 16
    encoder_hidden_size: int = 3072
    initializer_range: float = 0.02


@auto_docstring(checkpoint="runwayml/praxis-1-droid-lerobot")
@strict
class PraxisConfig(PreTrainedConfig):
    r"""
    encoder_config (`PraxisVideoConfig`, *optional*):
        Configuration of the encoder tower, which reads the patched latents and the text.
    decoder_config (`PraxisVideoConfig`, *optional*):
        Configuration of the decoder tower, which predicts the video velocity at full latent resolution.
    action_expert_config (`PraxisActionExpertConfig`, *optional*):
        Configuration of the action expert.
    latents_per_chunk (`int`, *optional*, defaults to 6):
        Number of latent frames of one chunk.
    num_inference_steps (`int`, *optional*, defaults to 2):
        Number of Euler steps of `sample_actions`.
    timestep_shift (`float`, *optional*, defaults to 12.5):
        Shift of the time grid of `sample_actions`. Larger values spend more steps at high noise.
    video_guidance_scale (`float`, *optional*, defaults to 4.0):
        Classifier-free guidance scale of the video velocity in `sample_actions`.
    action_guidance_scale (`float`, *optional*, defaults to 1.0):
        Classifier-free guidance scale of the action velocity in `sample_actions`.

    Example:

    ```python
    >>> from transformers import PraxisConfig, PraxisForConditionalGeneration

    >>> configuration = PraxisConfig()
    >>> model = PraxisForConditionalGeneration(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "praxis"
    attribute_map = {
        "num_steps": "num_inference_steps",
        "t_shift": "timestep_shift",
        "cfg_video_scale": "video_guidance_scale",
        "cfg_scale": "action_guidance_scale",
    }
    sub_configs_defaults = {
        "encoder_config": PraxisVideoConfig,
        "decoder_config": SubConfigSpec(
            config_class=PraxisVideoConfig,
            init_kwargs={"num_hidden_layers": 6, "first_k_dense_replace": 1, "tap_layers": []},
        ),
        "action_expert_config": PraxisActionExpertConfig,
    }

    encoder_config: dict | PreTrainedConfig | None = None
    decoder_config: dict | PreTrainedConfig | None = None
    action_expert_config: dict | PreTrainedConfig | None = None
    latents_per_chunk: int = 6
    num_inference_steps: int = 2
    timestep_shift: float = 12.5
    video_guidance_scale: float = 4.0
    action_guidance_scale: float = 1.0
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        lerobot_model_config = kwargs.pop("model_config", None)
        if lerobot_model_config is not None and self.action_expert_config is None:
            heads = lerobot_model_config["action_expert"]
            names = {"action_size": "action_patch_dim", "proprio_size": "proprio_patch_dim"}
            self.action_expert_config = {name: heads[key] for name, key in names.items() if key in heads}
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        super().validate_architecture()
        encoder = cast(PraxisVideoConfig, self.encoder_config)
        expert = cast(PraxisActionExpertConfig, self.action_expert_config)
        num_cross_attention_layers = (expert.num_hidden_layers + 1) // 2
        if self.num_inference_steps < 1 or self.timestep_shift <= 0 or self.latents_per_chunk < 1:
            raise ValueError("`num_inference_steps`, `timestep_shift` and `latents_per_chunk` must be positive.")
        taps = encoder.tap_layers or []
        if taps != sorted(set(taps)) or any(i < 0 or i >= encoder.num_hidden_layers for i in taps):
            raise ValueError("`encoder_config.tap_layers` must contain increasing, distinct encoder layer indices.")
        if len(taps) != num_cross_attention_layers:
            raise ValueError(
                f"`encoder_config.tap_layers` has {len(taps)} layers, but the action expert has "
                f"{num_cross_attention_layers} cross-attention layers."
            )
        for name in ("hidden_size", "latent_channels", "patch_size"):
            if getattr(encoder, name) != getattr(self.decoder_config, name):
                raise ValueError(f"The encoder and decoder must have the same `{name}`.")
        if expert.encoder_hidden_size != encoder.hidden_size:
            raise ValueError(
                f"`action_expert_config.encoder_hidden_size` is {expert.encoder_hidden_size}, but "
                f"the encoder hidden size is {encoder.hidden_size}."
            )


def create_chunk_causal_mask(
    config: PreTrainedConfig,
    inputs_embeds: torch.Tensor,
    query_chunk_ids: torch.Tensor,
    query_noised_mask: torch.Tensor,
    backbone_outputs: "PraxisModelOutput | None" = None,
):
    """Global tokens have chunk index -1. Only cross-attention takes keys from the backbone."""
    key_chunk_ids = query_chunk_ids if backbone_outputs is None else backbone_outputs.chunk_ids
    key_noised_mask = query_noised_mask if backbone_outputs is None else backbone_outputs.noised_token_mask

    def inner_mask(batch_idx: int, head_idx: int, q_idx: int, kv_idx: int) -> bool:
        query_chunk, key_chunk = query_chunk_ids[q_idx], key_chunk_ids[kv_idx]
        query_noised, key_noised = query_noised_mask[q_idx], key_noised_mask[kv_idx]
        sees_context = ~key_noised & torch.where(query_noised, key_chunk < query_chunk, key_chunk <= query_chunk)
        sees_noised = key_noised & query_noised & (key_chunk == query_chunk)
        return sees_context | sees_noised

    return create_bidirectional_mask(
        config=config,
        inputs_embeds=inputs_embeds,
        attention_mask=None,
        encoder_hidden_states=None if backbone_outputs is None else backbone_outputs.tap_hidden_states[0],
        and_mask_function=inner_mask,
    )


def video_position_ids(
    config: PraxisVideoConfig, num_frames: int, height: int, width: int, start: int, device: torch.device
) -> torch.Tensor:
    """Rotary positions of the tokens of `num_frames` latent frames, frame-major."""
    frames = torch.arange(num_frames, device=device)[:, None, None] * config.frame_position_stride
    rows = torch.arange(height, device=device)[None, :, None] * config.row_position_stride
    columns = torch.arange(width, device=device)
    return (start + 1 + frames + rows + columns).flatten()


def patchify(latents: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Turns `(batch, channels, frames, height, width)` latents into a sequence of square patches."""
    patches = latents.unflatten(-2, (-1, patch_size)).unflatten(-1, (-1, patch_size))
    return patches.permute(0, 2, 3, 5, 1, 4, 6).reshape(latents.shape[0], -1, latents.shape[1] * patch_size**2)


def modulate(hidden_states: torch.Tensor, modulation: torch.Tensor) -> torch.Tensor:
    """Apply one shift and scale per chunk, or one per token in the decoder layers."""
    shift, scale = modulation.chunk(2, dim=-1)
    chunks = hidden_states.unflatten(1, (shift.shape[1], -1))
    output = chunks.float() * (1 + scale).float().unsqueeze(2) + shift.float().unsqueeze(2)
    return output.flatten(1, 2).to(hidden_states.dtype)


class PraxisRMSNorm(GemmaRMSNorm):
    pass


class PraxisProjectionRMSNorm(GemmaRMSNorm):
    def forward(self, x):
        # The text and output projections add the offset in the weight dtype.
        return F.rms_norm(x, self.weight.shape, 1 + self.weight, self.eps)


class PraxisActionRMSNorm(nn.Module):
    def __init__(self, eps: float, hidden_size: int | None = None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size)) if hidden_size is not None else None

    def forward(self, x):
        # The action expert squares in the activation dtype before the float32 reduction.
        mean_square = x.square().mean(dim=-1, keepdim=True, dtype=torch.float32)
        x = (x.float() * torch.rsqrt(mean_square + self.eps)).to(x.dtype)
        return x if self.weight is None else x * self.weight


class PraxisRotaryEmbedding(LlamaRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config: PreTrainedConfig, **kwargs) -> tuple[torch.Tensor, float]:
        """Computes the inverse frequencies, with a zero frequency for the channels past the rotary dimension."""
        base = config.rope_parameters["rope_theta"]
        rotary_dim = int(config.head_dim * config.rope_parameters.get("partial_rotary_factor", 1.0))
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        return F.pad(inv_freq, (0, (config.head_dim - rotary_dim) // 2)), 1.0

    @torch.no_grad()
    def forward(self, x, position_ids):
        # Frame positions reach millions. Rounding the angles to float32 changes the rotation.
        freqs = position_ids[..., None].double() * self.inv_freq.double()
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().float(), emb.sin().float()


class PraxisAttention(NanoChatAttention):
    def __init__(self, config: PraxisVideoConfig | PraxisActionExpertConfig, layer_idx: int):
        is_video = isinstance(config, PraxisVideoConfig)
        super().__init__(config, layer_idx)
        self.is_causal = False
        self.q_norm = (
            PraxisRMSNorm(self.head_dim, config.rms_norm_eps) if is_video else PraxisActionRMSNorm(config.rms_norm_eps)
        )
        self.k_norm = (
            PraxisRMSNorm(self.head_dim, config.rms_norm_eps) if is_video else PraxisActionRMSNorm(config.rms_norm_eps)
        )
        self.gate_proj = nn.Linear(config.hidden_size, config.num_attention_heads, bias=False) if is_video else None
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=is_video)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        key_value_states: torch.Tensor | None = None,
        key_position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if key_value_states is None:
            key_value_states, key_position_embeddings = hidden_states, position_embeddings

        input_shape = hidden_states.shape[:-1]
        key_value_shape = (*key_value_states.shape[:-1], -1, self.head_dim)
        query_states = self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(key_value_states).view(key_value_shape).transpose(1, 2)
        value_states = self.v_proj(key_value_states).view(key_value_shape).transpose(1, 2)

        # Cross-attention rotates action queries and video keys at different positions.
        query_states = apply_rotary_pos_emb(query_states, *position_embeddings)
        key_states = apply_rotary_pos_emb(key_states, *key_position_embeddings)
        query_states = self.q_norm(query_states.to(value_states.dtype))
        key_states = self.k_norm(key_states.to(value_states.dtype))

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

        if self.gate_proj is not None:
            attn_output = attn_output * self.gate_proj(hidden_states).sigmoid()[..., None]
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class PraxisMLP(DeepseekV3MLP):
    pass


class PraxisTopkRouter(DeepseekV3TopkRouter):
    def __init__(self, config: PraxisVideoConfig):
        super().__init__(config)
        del self.num_group
        del self.topk_group
        del self.norm_topk_prob

    def forward(self, hidden_states: torch.Tensor):
        logits = F.linear(hidden_states.view(-1, self.hidden_dim).float(), self.weight.float())
        scores = logits.sigmoid()
        indices = (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        # Runway rounds normalized weights to the activation dtype before applying the routing scale.
        weights = (weights / weights.sum(dim=-1, keepdim=True)).to(hidden_states.dtype)
        return logits, weights.float() * self.routed_scaling_factor, indices


class PraxisExperts(AriaExperts):
    def __init__(self, config: PraxisVideoConfig):
        super().__init__(config)
        self.num_experts = config.num_local_experts
        self.intermediate_dim = config.moe_intermediate_size


class PraxisMoE(DeepseekV3MoE):
    pass


class PraxisVideoLayer(DeepseekV3DecoderLayer):
    def __init__(self, config: PraxisVideoConfig, layer_idx: int, use_modulation: bool = False):
        super().__init__(config, layer_idx)
        self.layer_idx = layer_idx
        self.modulation = nn.Linear(config.hidden_size, 2 * config.hidden_size) if use_modulation else None
        self.branch_input_scale = nn.Buffer(torch.tensor(1 / (layer_idx + 1) ** 0.5))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        modulation_states: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if self.modulation is not None:
            hidden_states = modulate(hidden_states, self.modulation(modulation_states))

        attention_output, _ = self.self_attn(
            self.input_layernorm(hidden_states) * self.branch_input_scale,
            position_embeddings,
            attention_mask,
            **kwargs,
        )
        hidden_states = hidden_states + attention_output
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states) * self.branch_input_scale)


class PraxisFourierTimestepEmbedding(nn.Module):
    def __init__(self, config: PraxisVideoConfig):
        super().__init__()
        self.frequencies = nn.Buffer(torch.linspace(0, 1, config.timestep_embedding_size)[None])
        self.phases = nn.Buffer(torch.zeros(1, config.timestep_embedding_size))

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        embeddings = timesteps[..., None].float() * self.frequencies.float() + self.phases.float()
        return (embeddings.to(timesteps.dtype) * 2 * torch.pi).cos() * 0.5


class PraxisTextProjection(nn.Module):
    def __init__(self, config: PraxisVideoConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.text_hidden_size, 4 * config.hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.fc2 = nn.Linear(4 * config.hidden_size, config.hidden_size)
        self.norm = PraxisProjectionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, text_embeds: torch.Tensor) -> torch.Tensor:
        return self.norm(self.fc2(self.act_fn(self.fc1(text_embeds))))


@auto_docstring(custom_intro="Outputs of one denoising step of the Praxis video backbone.")
@dataclass
class PraxisModelOutput(ModelOutput):
    r"""
    video_velocity (`torch.FloatTensor` of shape `(batch_size, latent_channels, num_frames, height, width)`):
        Predicted flow velocity of the noised video latents. `None` when the decoder does not run.
    last_hidden_state (`torch.FloatTensor` of shape `(batch_size, num_noised_tokens, hidden_size)`):
        Encoder output over the noised tokens, which conditions the decoder.
    tap_hidden_states (`tuple(torch.FloatTensor)`):
        Outputs of the encoder layers in `config.tap_layers`, each of shape `(batch_size, sequence_length, hidden_size)`.
    global_embeds (`torch.FloatTensor` of shape `(batch_size, num_global_tokens, hidden_size)`):
        Register, anchor and text embeddings before the encoder layers.
    position_ids (`torch.LongTensor` of shape `(1, sequence_length)`):
        Rotary positions of the encoder tokens.
    chunk_ids (`torch.LongTensor` of shape `(sequence_length,)`):
        Chunk index of each encoder token, -1 for the register, anchor and text tokens.
    noised_token_mask (`torch.BoolTensor` of shape `(sequence_length,)`):
        Whether each encoder token is a noised latent token.
    frame_position_ids (`torch.LongTensor` of shape `(num_frames,)`):
        Rotary position of the first token of each noised frame.
    """

    video_velocity: torch.FloatTensor | None = None
    last_hidden_state: torch.FloatTensor | None = None
    tap_hidden_states: tuple[torch.FloatTensor, ...] | None = None
    global_embeds: torch.FloatTensor | None = None
    position_ids: torch.LongTensor | None = None
    chunk_ids: torch.LongTensor | None = None
    noised_token_mask: torch.BoolTensor | None = None
    frame_position_ids: torch.LongTensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    router_logits: tuple[torch.Tensor, ...] | None = None


class PraxisActionTimestepEmbedding(nn.Module):
    def __init__(self, config: PraxisActionExpertConfig):
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(config.frequency_embedding_size, config.hidden_size)
        self.act_fn = ACT2FN["silu"]
        self.fc2 = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_size = self.config.frequency_embedding_size // 2
        frequencies = torch.exp(
            -math.log(self.config.max_period)
            * torch.arange(half_size, dtype=torch.float32, device=timesteps.device)
            / half_size
        )
        angles = timesteps[..., None] * frequencies.to(timesteps.dtype)
        features = torch.cat([angles.cos(), angles.sin()], dim=-1).to(self.fc1.weight.dtype)
        return self.fc2(self.act_fn(self.fc1(features)))


class PraxisActionEmbedding(nn.Module):
    def __init__(self, config: PraxisActionExpertConfig):
        super().__init__()
        self.action_in_proj = nn.Linear(config.action_size, config.hidden_size)
        self.timestep_embedding = PraxisActionTimestepEmbedding(config)
        self.fc1 = nn.Linear(2 * config.hidden_size, config.hidden_size)
        self.act_fn = ACT2FN["silu"]
        self.fc2 = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        action_embeds = self.action_in_proj(actions)
        timestep_embeds = self.timestep_embedding(timesteps).to(action_embeds.dtype)
        return self.fc2(self.act_fn(self.fc1(torch.cat([action_embeds, timestep_embeds], dim=-1))))


class PraxisAdaptiveRMSNorm(nn.Module):
    def __init__(self, config: PraxisActionExpertConfig):
        super().__init__()
        self.linear = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm = PraxisActionRMSNorm(eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        scale = self.linear(F.silu(conditioning))
        return ((1 + scale.float()) * self.norm(hidden_states)).to(hidden_states.dtype)


class PraxisActionExpertMLP(LlamaMLP):
    pass


class PraxisActionExpertLayer(GradientCheckpointingLayer):
    def __init__(self, config: PraxisActionExpertConfig, layer_idx: int):
        super().__init__()
        self.is_cross_attention = layer_idx % 2 == 0
        self.attention_norm = PraxisAdaptiveRMSNorm(config)
        self.attention = PraxisAttention(config, layer_idx)
        self.mlp_norm = PraxisAdaptiveRMSNorm(config)
        self.mlp = PraxisActionExpertMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        key_value_states: torch.Tensor | None = None,
        key_position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        attention_states = self.attention_norm(hidden_states, conditioning)
        attention_output, _ = self.attention(
            attention_states, position_embeddings, attention_mask, key_value_states, key_position_embeddings, **kwargs
        )
        hidden_states = hidden_states + attention_output
        return hidden_states + self.mlp(self.mlp_norm(hidden_states, conditioning))


@auto_docstring
class PraxisPreTrainedModel(DeepseekV3PreTrainedModel):
    _supports_flash_attn = AttributeError()
    _can_compile_fullgraph = AttributeError()
    _can_record_outputs = AttributeError()
    _keys_to_ignore_on_load_unexpected = AttributeError()
    main_input_name = "text_embeds"
    input_modalities = ("video", "text")
    _no_split_modules = ["PraxisVideoLayer", "PraxisActionExpertLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, (PraxisRMSNorm, PraxisProjectionRMSNorm)):
            init.zeros_(module.weight)
        elif isinstance(module, PraxisVideoLayer):
            init.constant_(module.branch_input_scale, 1 / (module.layer_idx + 1) ** 0.5)
        elif isinstance(module, PraxisFourierTimestepEmbedding):
            init.copy_(module.frequencies, torch.linspace(0, 1, module.frequencies.shape[-1])[None])
            init.zeros_(module.phases)
        elif isinstance(module, (PraxisVideoEncoder, PraxisVideoDecoder)):
            init.zeros_(module.registers)
        elif isinstance(module, PraxisAdaptiveRMSNorm):
            init.zeros_(module.linear.weight)
            init.zeros_(module.linear.bias)
        elif isinstance(module, PraxisActionExpertModel):
            init.normal_(module.future_tokens, mean=0.0, std=std)
            init.normal_(module.proprio_token, mean=0.0, std=std)
            init.normal_(module.action_out_proj.weight, mean=0.0, std=1e-3)


PRAXIS_INPUTS_DOCSTRING = r"""
text_embeds (`torch.FloatTensor` of shape `(batch_size, text_length, text_hidden_size)`):
    Hidden states of the text encoder for the instruction.
anchor_latents (`torch.FloatTensor` of shape `(batch_size, latent_channels, 1, height, width)`):
    Video latent of the current observation.
noised_latents (`torch.FloatTensor` of shape `(batch_size, latent_channels, num_frames, height, width)`):
    Noised video latents of all the chunks of the window.
timesteps (`torch.FloatTensor` of shape `(batch_size, num_chunks)`):
    Flow time of each chunk, in the model dtype.
clean_latents (`torch.FloatTensor` of shape `(batch_size, latent_channels, num_context_frames, height, width)`, *optional*):
    Clean video latents of all the chunks but the last one.
noised_actions (`torch.FloatTensor` of shape `(batch_size, num_frames, action_size)`):
    Noised action tokens, one per noised latent frame.
action_timesteps (`torch.FloatTensor` of shape `(batch_size, num_chunks)`):
    Flow time of the actions of each chunk.
proprio (`torch.FloatTensor` of shape `(batch_size, num_chunks, proprio_size)`):
    Robot state at the start of each chunk.
decode (`bool`, *optional*, defaults to `True`):
    Whether to run the decoder tower and return the video velocity.
position_offsets (`tuple[int, ...]`, *optional*):
    Rotary offsets for the anchor, text and video tokens, followed by the decoder offset when decoding.
position_offset (`int`, *optional*, defaults to 0):
    Rotary position offset of the video tokens.
video_targets (`torch.FloatTensor` of shape `(batch_size, latent_channels, num_frames, height, width)`, *optional*):
    Target flow velocity of the video latents, used with `action_targets` to compute the loss.
action_targets (`torch.FloatTensor` of shape `(batch_size, num_frames, action_size)`, *optional*):
    Target flow velocity of the actions, used with `video_targets` to compute the loss.
backbone_outputs ([`PraxisModelOutput`]):
    Outputs of the video backbone for the same window.
"""


@auto_docstring(custom_intro="The Praxis encoder tower, over the patched video latents and the text.")
class PraxisVideoEncoder(PraxisPreTrainedModel):
    config: PraxisVideoConfig
    _can_record_outputs = {
        "hidden_states": PraxisVideoLayer,
        "attentions": PraxisAttention,
        "router_logits": OutputRecorder(PraxisTopkRouter, index=0),
    }

    def __init__(self, config: PraxisVideoConfig):
        super().__init__(config)
        self.registers = nn.Parameter(torch.zeros(1, config.num_registers, config.hidden_size))
        self.timestep_embedding = PraxisFourierTimestepEmbedding(config)
        self.timestep_projection = nn.Linear(config.timestep_embedding_size, 2 * config.hidden_size)
        self.text_projection = PraxisTextProjection(config)
        self.latent_projection = nn.Linear(config.latent_channels * config.patch_size**2, config.hidden_size)
        self.layers = nn.ModuleList(
            [PraxisVideoLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.rotary_emb = PraxisRotaryEmbedding(config)
        self.output_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.post_init()

    @auto_docstring(custom_args=PRAXIS_INPUTS_DOCSTRING)
    def forward(
        self,
        text_embeds: torch.Tensor,
        anchor_latents: torch.Tensor,
        noised_latents: torch.Tensor,
        timesteps: torch.Tensor,
        clean_latents: torch.Tensor | None = None,
        position_offsets: tuple[int, int, int] = (0, 0, 0),
        **kwargs: Unpack[TransformersKwargs],
    ) -> PraxisModelOutput:
        batch_size, _, num_frames, height, width = noised_latents.shape
        device = noised_latents.device
        patch_size = self.config.patch_size
        frame_stride = self.config.frame_position_stride
        anchor_offset, text_offset, video_offset = position_offsets
        patch_height, patch_width = height // patch_size, width // patch_size
        tokens_per_frame = patch_height * patch_width
        chunk_size = num_frames // timesteps.shape[1]
        tokens_per_chunk = chunk_size * tokens_per_frame

        noised_embeds = modulate(
            self.latent_projection(patchify(noised_latents, patch_size)),
            self.timestep_projection(self.timestep_embedding(timesteps)),
        )
        anchor_embeds = self.latent_projection(patchify(anchor_latents, patch_size))
        text_embeds = self.text_projection(text_embeds)
        embeds = [self.registers.expand(batch_size, -1, -1), anchor_embeds, text_embeds, noised_embeds]
        if clean_latents is not None:
            clean_embeds = self.latent_projection(patchify(clean_latents, patch_size))
            clean_time = self.timestep_embedding(torch.zeros_like(timesteps[:, :1]))
            embeds.append(modulate(clean_embeds, self.timestep_projection(clean_time)))
        inputs_embeds = torch.cat(embeds, dim=1)

        num_global_tokens = self.config.num_registers + anchor_embeds.shape[1] + text_embeds.shape[1]
        num_noised_tokens = noised_embeds.shape[1]
        num_clean_tokens = inputs_embeds.shape[1] - num_global_tokens - num_noised_tokens
        anchor_position_ids = video_position_ids(self.config, 1, patch_height, patch_width, anchor_offset, device)
        text_position_ids = torch.arange(1, text_embeds.shape[1] + 1, device=device) + frame_stride + text_offset
        noised_position_ids = video_position_ids(
            self.config, num_frames, patch_height, patch_width, 2 * frame_stride + video_offset, device
        )
        position_ids = torch.cat(
            [anchor_position_ids, text_position_ids, noised_position_ids, noised_position_ids[:num_clean_tokens]]
        )
        position_ids = F.pad(position_ids, (self.config.num_registers, 0))[None]
        frame_chunk_ids = torch.arange(num_noised_tokens, device=device) // tokens_per_chunk
        chunk_ids = torch.cat(
            [F.pad(frame_chunk_ids, (num_global_tokens, 0), value=-1), frame_chunk_ids[:num_clean_tokens]]
        )
        noised_token_mask = F.pad(
            torch.ones_like(frame_chunk_ids, dtype=torch.bool), (num_global_tokens, num_clean_tokens)
        )

        attention_mask = create_chunk_causal_mask(self.config, inputs_embeds, chunk_ids, noised_token_mask)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        tap_hidden_states = ()
        for layer_idx, encoder_layer in enumerate(self.layers):
            hidden_states = encoder_layer(hidden_states, position_embeddings, attention_mask, **kwargs)
            if layer_idx in self.config.tap_layers:
                tap_hidden_states += (hidden_states,)

        noised_hidden_states = hidden_states[:, num_global_tokens : num_global_tokens + num_noised_tokens]
        return PraxisModelOutput(
            last_hidden_state=self.output_projection(noised_hidden_states),
            tap_hidden_states=tap_hidden_states,
            global_embeds=inputs_embeds[:, :num_global_tokens],
            position_ids=position_ids,
            chunk_ids=chunk_ids,
            noised_token_mask=noised_token_mask,
            frame_position_ids=noised_position_ids[::tokens_per_frame],
        )


@auto_docstring(custom_intro="The Praxis decoder tower, which predicts the video velocity at full latent resolution.")
class PraxisVideoDecoder(PraxisPreTrainedModel):
    config: PraxisVideoConfig
    main_input_name = "noised_latents"
    _can_record_outputs = {"router_logits": OutputRecorder(PraxisTopkRouter, index=0)}

    def __init__(self, config: PraxisVideoConfig):
        super().__init__(config)
        self.registers = nn.Parameter(torch.zeros(1, config.num_registers, config.hidden_size))
        self.timestep_embedding = PraxisFourierTimestepEmbedding(config)
        self.timestep_projection = nn.Linear(config.timestep_embedding_size, 2 * config.hidden_size)
        self.latent_projection = nn.Linear(config.latent_channels, config.hidden_size)
        self.layers = nn.ModuleList(
            [PraxisVideoLayer(config, layer_idx, use_modulation=True) for layer_idx in range(config.num_hidden_layers)]
        )
        self.rotary_emb = PraxisRotaryEmbedding(config)
        self.norm = PraxisProjectionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.output_projection = nn.Linear(config.hidden_size, config.latent_channels)
        self.post_init()

    @auto_docstring(custom_args=PRAXIS_INPUTS_DOCSTRING)
    def forward(
        self,
        noised_latents: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timesteps: torch.Tensor,
        position_offset: int = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        batch_size, latent_channels, num_frames, height, width = noised_latents.shape
        device = noised_latents.device
        patch_size = self.config.patch_size
        num_registers = self.config.num_registers
        tokens_per_chunk = num_frames // timesteps.shape[1] * height * width

        hidden_states = modulate(
            self.latent_projection(noised_latents.flatten(2).transpose(1, 2).contiguous()),
            self.timestep_projection(self.timestep_embedding(timesteps)),
        )
        hidden_states = torch.cat([self.registers.expand(batch_size, -1, -1), hidden_states], dim=1)

        modulation_states = encoder_hidden_states.view(
            batch_size, num_frames, height // patch_size, 1, width // patch_size, 1, -1
        )
        modulation_states = modulation_states.expand(-1, -1, -1, patch_size, -1, patch_size, -1)
        modulation_states = F.pad(
            modulation_states.reshape(batch_size, num_frames * height * width, -1), (0, 0, num_registers, 0)
        )

        position_ids = video_position_ids(self.config, num_frames, height, width, position_offset, device)
        position_ids = F.pad(position_ids, (num_registers, 0))[None]
        chunk_ids = F.pad(
            torch.arange(num_frames * height * width, device=device) // tokens_per_chunk, (num_registers, 0), value=-1
        )
        noised_token_mask = chunk_ids >= 0

        attention_mask = create_chunk_causal_mask(self.config, hidden_states, chunk_ids, noised_token_mask)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states, position_embeddings, attention_mask, modulation_states, **kwargs
            )

        hidden_states = self.output_projection(self.norm(hidden_states[:, num_registers:]))
        return hidden_states.transpose(1, 2).reshape(batch_size, latent_channels, num_frames, height, width)


@auto_docstring(
    custom_intro="The Praxis video backbone: an encoder tower over patched latents and text, and a decoder tower."
)
class PraxisModel(PraxisPreTrainedModel):
    _can_record_outputs = PraxisVideoEncoder._can_record_outputs

    def __init__(self, config: PraxisConfig):
        super().__init__(config)
        self.encoder = PraxisVideoEncoder(config.encoder_config)
        self.decoder = PraxisVideoDecoder(config.decoder_config)
        self.post_init()

    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring(custom_args=PRAXIS_INPUTS_DOCSTRING)
    def forward(
        self,
        text_embeds: torch.Tensor,
        anchor_latents: torch.Tensor,
        noised_latents: torch.Tensor,
        timesteps: torch.Tensor,
        clean_latents: torch.Tensor | None = None,
        decode: bool = True,
        position_offsets: tuple[int, int, int, int] = (0, 0, 0, 0),
        **kwargs: Unpack[TransformersKwargs],
    ) -> PraxisModelOutput:
        encoder_outputs = self.encoder(
            text_embeds, anchor_latents, noised_latents, timesteps, clean_latents, position_offsets[:3], **kwargs
        )
        video_velocity = None
        if decode:
            video_velocity = self.decoder(
                noised_latents, encoder_outputs.last_hidden_state, timesteps, position_offsets[3], **kwargs
            )
        return PraxisModelOutput(video_velocity=video_velocity, **encoder_outputs)


@auto_docstring(
    custom_intro="The Praxis action expert, which reads the encoder taps and predicts the action velocity."
)
class PraxisActionExpertModel(PraxisPreTrainedModel):
    config: PraxisActionExpertConfig
    main_input_name = "noised_actions"

    def __init__(self, config: PraxisActionExpertConfig):
        super().__init__(config)
        self.action_embedding = PraxisActionEmbedding(config)
        self.timestep_embedding = PraxisActionTimestepEmbedding(config)
        self.future_tokens = nn.Parameter(torch.zeros(config.num_future_tokens, config.hidden_size))
        self.future_chunk_embed = nn.Embedding(config.max_chunks, config.hidden_size)
        self.proprio_token = nn.Parameter(torch.zeros(1, config.hidden_size))
        self.embed_proprio = nn.Linear(config.proprio_size, config.hidden_size)
        self.tap_norm = PraxisActionRMSNorm(config.rms_norm_eps, config.encoder_hidden_size)
        self.tap_proj = nn.Linear(config.encoder_hidden_size, config.hidden_size, bias=False)
        self.global_proj = nn.Linear(config.encoder_hidden_size, config.hidden_size, bias=False)
        self.layers = nn.ModuleList(
            [PraxisActionExpertLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, elementwise_affine=False)
        self.action_out_proj = nn.Linear(config.hidden_size, config.action_size)
        self.rotary_emb = PraxisRotaryEmbedding(config)
        self.post_init()

    @auto_docstring(custom_args=PRAXIS_INPUTS_DOCSTRING)
    def forward(
        self,
        noised_actions: torch.Tensor,
        action_timesteps: torch.Tensor,
        proprio: torch.Tensor,
        backbone_outputs: PraxisModelOutput,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        batch_size, num_actions, _ = noised_actions.shape
        num_chunks = action_timesteps.shape[1]
        chunk_size = num_actions // num_chunks
        device = noised_actions.device

        chunk_indices = torch.arange(num_chunks, device=device)
        action_indices = torch.arange(num_actions, device=device)
        future_chunk_ids = chunk_indices.repeat_interleave(self.config.num_future_tokens)
        prefix_chunks = torch.cat([chunk_indices, future_chunk_ids])
        query_chunk_ids = torch.cat([prefix_chunks, action_indices // chunk_size])
        query_frame_ids = torch.cat([prefix_chunks * chunk_size, action_indices])
        query_noised_mask = torch.ones_like(query_chunk_ids, dtype=torch.bool)

        proprio_embeds = self.proprio_token + self.embed_proprio(proprio.to(self.dtype))
        future_embeds = (self.future_tokens + self.future_chunk_embed(chunk_indices)[:, None]).flatten(0, 1)
        action_embeds = self.action_embedding(
            noised_actions.to(self.dtype), action_timesteps.repeat_interleave(chunk_size, dim=1)
        )
        hidden_states = torch.cat(
            [proprio_embeds, future_embeds[None].expand(batch_size, -1, -1), action_embeds], dim=1
        )
        conditioning = self.timestep_embedding(action_timesteps[:, query_chunk_ids])

        query_position_ids = backbone_outputs.frame_position_ids[query_frame_ids][None]
        position_embeddings = self.rotary_emb(hidden_states, query_position_ids)
        key_position_embeddings = self.rotary_emb(hidden_states, backbone_outputs.position_ids)
        global_states = self.global_proj(backbone_outputs.global_embeds)

        cross_attention_mask = create_chunk_causal_mask(
            self.config, hidden_states, query_chunk_ids, query_noised_mask, backbone_outputs
        )
        self_attention_mask = create_chunk_causal_mask(self.config, hidden_states, query_chunk_ids, query_noised_mask)

        for layer_idx, expert_layer in enumerate(self.layers):
            if expert_layer.is_cross_attention:
                tap_states = backbone_outputs.tap_hidden_states[layer_idx // 2][:, global_states.shape[1] :]
                video_states = self.tap_proj(self.tap_norm(tap_states))
                hidden_states = expert_layer(
                    hidden_states,
                    conditioning,
                    position_embeddings,
                    cross_attention_mask,
                    torch.cat([global_states, video_states], dim=1),
                    key_position_embeddings,
                    **kwargs,
                )
            else:
                hidden_states = expert_layer(
                    hidden_states, conditioning, position_embeddings, self_attention_mask, **kwargs
                )
        return self.action_out_proj(self.norm(hidden_states[:, -num_actions:]))


@auto_docstring(custom_intro="Outputs of one denoising step of Praxis.")
@dataclass
class PraxisOutput(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*):
        Flow matching loss, the sum of the video and action mean squared errors.
    video_velocity (`torch.FloatTensor` of shape `(batch_size, latent_channels, num_frames, height, width)`):
        Predicted flow velocity of the noised video latents.
    action_velocity (`torch.FloatTensor` of shape `(batch_size, num_frames, action_size)`):
        Predicted flow velocity of the noised actions.
    """

    loss: torch.FloatTensor | None = None
    video_velocity: torch.FloatTensor | None = None
    action_velocity: torch.FloatTensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    router_logits: tuple[torch.Tensor, ...] | None = None


@auto_docstring(custom_intro="Actions and video latents sampled by Praxis for the next chunk.")
@dataclass
class PraxisSampleOutput(ModelOutput):
    r"""
    actions (`torch.FloatTensor` of shape `(batch_size, latents_per_chunk, action_size)`):
        Sampled action tokens of the next chunk.
    video_latents (`torch.FloatTensor` of shape `(batch_size, latent_channels, latents_per_chunk, height, width)`):
        Sampled video latents of the next chunk. `None` unless `return_video=True`.
    """

    actions: torch.FloatTensor | None = None
    video_latents: torch.FloatTensor | None = None


@auto_docstring(
    custom_intro="Praxis world model: the video backbone and the action expert, trained with flow matching."
)
class PraxisForConditionalGeneration(PraxisPreTrainedModel):
    def __init__(self, config: PraxisConfig):
        super().__init__(config)
        self.model = PraxisModel(config)
        self.action_expert = PraxisActionExpertModel(config.action_expert_config)
        self.post_init()

    @can_return_tuple
    @auto_docstring(custom_args=PRAXIS_INPUTS_DOCSTRING)
    def forward(
        self,
        text_embeds: torch.Tensor,
        anchor_latents: torch.Tensor,
        noised_latents: torch.Tensor,
        timesteps: torch.Tensor,
        noised_actions: torch.Tensor,
        action_timesteps: torch.Tensor,
        proprio: torch.Tensor,
        clean_latents: torch.Tensor | None = None,
        video_targets: torch.Tensor | None = None,
        action_targets: torch.Tensor | None = None,
        position_offsets: tuple[int, int, int, int] = (0, 0, 0, 0),
        **kwargs: Unpack[TransformersKwargs],
    ) -> PraxisOutput:
        outputs = self.model(
            text_embeds,
            anchor_latents,
            noised_latents,
            timesteps,
            clean_latents,
            position_offsets=position_offsets,
            return_dict=True,
            **kwargs,
        )
        action_velocity = self.action_expert(noised_actions, action_timesteps, proprio, outputs, **kwargs)

        loss = None
        if video_targets is not None and action_targets is not None:
            video_loss = F.mse_loss(outputs.video_velocity.float(), video_targets.float())
            action_loss = F.mse_loss(action_velocity.float(), action_targets.float())
            loss = video_loss + action_loss
        elif video_targets is not None or action_targets is not None:
            raise ValueError("Flow matching requires both `video_targets` and `action_targets`.")

        return PraxisOutput(
            loss=loss,
            video_velocity=outputs.video_velocity,
            action_velocity=action_velocity,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    @torch.no_grad()
    def sample_actions(
        self,
        text_embeds: torch.Tensor,
        anchor_latents: torch.Tensor,
        proprio: torch.Tensor,
        clean_latents: torch.Tensor | None = None,
        negative_text_embeds: torch.Tensor | None = None,
        video_noise: torch.Tensor | None = None,
        action_noise: torch.Tensor | None = None,
        return_video: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> PraxisSampleOutput:
        """Sample the last chunk of normalized actions, optionally returning its video latents.

        Pass a blank instruction as `negative_text_embeds` to enable classifier-free guidance. For reproducible
        samples, supply `video_noise` and `action_noise` covering the entire window, including context chunks.
        """
        batch_size, latent_channels, _, height, width = anchor_latents.shape
        chunk_size = self.config.latents_per_chunk
        num_chunks = proprio.shape[1]
        context_frames = 0 if clean_latents is None else clean_latents.shape[2]
        if context_frames != (num_chunks - 1) * chunk_size:
            raise ValueError("Provide one proprioceptive state per context chunk and one for the new chunk.")
        device = anchor_latents.device
        if video_noise is None:
            video_noise = torch.randn(
                batch_size, latent_channels, num_chunks * chunk_size, height, width, device=device
            )
        if action_noise is None:
            action_noise = torch.randn(
                batch_size, num_chunks * chunk_size, self.action_expert.config.action_size, device=device
            )
        video, actions = video_noise.float(), action_noise.float()

        num_steps = self.config.num_inference_steps
        shift = self.config.timestep_shift
        video_guidance_scale = self.config.video_guidance_scale
        action_guidance_scale = self.config.action_guidance_scale
        times = [step / num_steps for step in range(num_steps, -1, -1)]
        times = [shift * t / (1 + (shift - 1) * t) for t in times]
        guide_actions = negative_text_embeds is not None and action_guidance_scale != 1.0
        for time, next_time in zip(times[:-1], times[1:]):
            decode = return_video or next_time > 0
            guide_video = negative_text_embeds is not None and decode and video_guidance_scale != 1.0
            action_timesteps = torch.full((batch_size, num_chunks), time, device=device, dtype=torch.float32)
            model_inputs = {
                "anchor_latents": anchor_latents,
                "noised_latents": video.to(self.dtype),
                "timesteps": action_timesteps.to(self.dtype),
                "clean_latents": clean_latents,
                "return_dict": True,
            }
            outputs = self.model(text_embeds, decode=decode, **model_inputs, **kwargs)
            action_velocity = self.action_expert(actions, action_timesteps, proprio, outputs, **kwargs).float()
            if guide_video or guide_actions:
                negative_outputs = self.model(negative_text_embeds, decode=guide_video, **model_inputs, **kwargs)
                if guide_actions:
                    negative_action_velocity = self.action_expert(
                        actions, action_timesteps, proprio, negative_outputs, **kwargs
                    ).float()
                    action_velocity = negative_action_velocity + action_guidance_scale * (
                        action_velocity - negative_action_velocity
                    )

            step_size = next_time - time
            if decode:
                video_velocity = outputs.video_velocity.float()
                if guide_video:
                    negative_video_velocity = negative_outputs.video_velocity.float()
                    video_velocity = negative_video_velocity + video_guidance_scale * (
                        video_velocity - negative_video_velocity
                    )
                video = video + step_size * video_velocity
            actions = actions + step_size * action_velocity

        return PraxisSampleOutput(
            actions=actions[:, -chunk_size:], video_latents=video[:, :, -chunk_size:] if return_video else None
        )


__all__ = [
    "PraxisActionExpertConfig",
    "PraxisConfig",
    "PraxisVideoConfig",
    "PraxisPreTrainedModel",
    "PraxisModel",
    "PraxisActionExpertModel",
    "PraxisForConditionalGeneration",
]
