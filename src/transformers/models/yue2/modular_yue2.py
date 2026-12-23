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

import math
from dataclasses import dataclass

import torch
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import create_bidirectional_mask
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ..qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3PreTrainedModel,
)
from ..vibevoice.modeling_vibevoice import VibeVoiceDiffusionHeadSinusoidalEmbedding
from ..voxtral.modeling_voxtral import VoxtralModel
from .configuration_yue2 import YuE2Config, YuE2HeadConfig
from .generation_yue2 import YuE2GenerationMixin


@auto_docstring(custom_intro="""Outputs of `YuE2ForConditionalGeneration`.""")
@dataclass
class YuE2OutputWithPast(CausalLMOutputWithPast):
    r"""
    loss (`torch.FloatTensor` of shape `()`, *optional*, returned when `labels` is passed):
        Language modeling loss of the autoregressive tokens.
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, vocab_size)`, *optional*):
        Prediction scores of the language modeling head, when the inputs are tokens.
    velocity (`torch.FloatTensor` of shape `(batch_size, num_frames, latent_dim)`, *optional*):
        Flow-matching velocity predicted for each acoustic latent frame, when the inputs are `audio_latents`.
    """

    velocity: torch.FloatTensor | None = None


class YuE2LatentAttention(Qwen3Attention):
    """The attention of the acoustic latents: they attend to each other in both directions."""

    def __init__(self, config: PreTrainedConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.is_causal = False


class YuE2LatentDecoderLayer(Qwen3DecoderLayer):
    """A decoder layer of the acoustic latents: their attention is bidirectional."""

    def __init__(self, config: PreTrainedConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = YuE2LatentAttention(config=config, layer_idx=layer_idx)


class YuE2TimestepSinusoidalEmbedding(VibeVoiceDiffusionHeadSinusoidalEmbedding):
    @staticmethod
    def compute_default_freq(config: YuE2HeadConfig) -> torch.Tensor:
        dim = config.frequency_embedding_size // 2
        return torch.exp(-math.log(config.max_period) * torch.arange(dim, dtype=torch.float32) / dim)


class YuE2TimestepEmbedding(nn.Module):
    """Sinusoidal embedding of the flow-matching time followed by a two-layer MLP."""

    def __init__(self, config: YuE2HeadConfig):
        super().__init__()
        self.sinusoidal_embedding = YuE2TimestepSinusoidalEmbedding(config)
        self.fc1 = nn.Linear(config.frequency_embedding_size, config.hidden_size)
        self.act_fn = ACT2FN[config.hidden_act]
        self.fc2 = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        embedding = self.sinusoidal_embedding(timesteps.reshape(-1)).to(self.fc1.weight.dtype)
        embedding = self.fc2(self.act_fn(self.fc1(embedding)))
        return embedding.reshape(*timesteps.shape, -1)


class YuE2LatentPositionEmbedding(nn.Module):
    """
    Fixed sinusoidal embedding of the position of an acoustic latent frame (interleaved sines and cosines). The released
    checkpoint stores the table, whose values differ from `compute_default_embedding` by a bfloat16 rounding for 0.1% of
    them, so it is loaded rather than computed.
    """

    def __init__(self, config: YuE2HeadConfig):
        super().__init__()
        self.embedding = nn.Buffer(self.compute_default_embedding(config))

    @staticmethod
    def compute_default_embedding(config: YuE2HeadConfig) -> torch.Tensor:
        positions = torch.arange(config.max_latent_frames, dtype=torch.float32)[:, None]
        div_term = torch.exp(
            torch.arange(0, config.hidden_size, 2, dtype=torch.float32)
            * (-math.log(config.max_period) / config.hidden_size)
        )
        embedding = torch.zeros(config.max_latent_frames, config.hidden_size)
        embedding[:, 0::2] = torch.sin(positions * div_term)
        embedding[:, 1::2] = torch.cos(positions * div_term)
        return embedding

    def forward(self, position_ids: torch.LongTensor) -> torch.Tensor:
        return self.embedding[position_ids]


@auto_docstring
class YuE2PreTrainedModel(Qwen3PreTrainedModel):
    input_modalities = ("text", "audio")
    _no_split_modules = ["YuE2LatentDecoderLayer"]
    _can_record_outputs = AttributeError()

    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, YuE2TimestepSinusoidalEmbedding):
            init.copy_(module.freq, module.compute_default_freq(self.config.head_config))
        elif isinstance(module, YuE2LatentPositionEmbedding):
            init.copy_(module.embedding, module.compute_default_embedding(self.config.head_config))


@auto_docstring(
    custom_intro="""
    The YuE2 backbone: a mixture-of-transformers decoder over the prompt, the symbolic score and the semantic tokens
    (autoregressive), and over the acoustic latents of the song (flow matching), returning the normalized hidden states.
    """
)
class YuE2Model(VoxtralModel):
    def __init__(self, config: YuE2Config):
        super().__init__(config)
        del self.audio_tower
        self.multi_modal_projector = nn.Linear(config.head_config.latent_dim, config.head_config.hidden_size)
        self.latent_layers = nn.ModuleList(
            [
                YuE2LatentDecoderLayer(config.text_config, layer_idx)
                for layer_idx in range(config.text_config.num_hidden_layers)
            ]
        )
        self.timestep_embedding = YuE2TimestepEmbedding(config.head_config)
        self.latent_position_embedding = YuE2LatentPositionEmbedding(config.head_config)

    def get_audio_features(self):
        raise AttributeError("YuE2 takes no audio as input.")

    def get_placeholder_mask(self):
        raise AttributeError("YuE2 takes no audio as input.")

    def embed_audio_latents(self, audio_latents: torch.FloatTensor, timesteps: torch.Tensor) -> torch.FloatTensor:
        """
        Embeds noisy acoustic latents at flow-matching time `timesteps`. The latent positions open and close with a frame
        of zeros (the original's latent start and end positions), so `num_frames` latents fill `num_frames + 2`
        positions.
        """
        latents = nn.functional.pad(audio_latents, (0, 0, 1, 1)).to(self.multi_modal_projector.weight.dtype)
        hidden_states = self.multi_modal_projector(latents)
        # embedded at every position, as the original: one row per position in its MLP's matmuls, whose rounding in
        # half precision depends on the number of rows
        timesteps = timesteps[:, None].expand(-1, latents.shape[1])
        hidden_states = hidden_states + self.timestep_embedding(timesteps)
        position_ids = torch.arange(latents.shape[1], device=latents.device)
        return hidden_states + self.latent_position_embedding(position_ids)[None].to(hidden_states.dtype)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @merge_with_config_defaults
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        audio_latents: torch.FloatTensor | None = None,
        timesteps: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        audio_latents (`torch.FloatTensor` of shape `(batch_size, num_frames, latent_dim)`, *optional*):
            Noisy acoustic latents, in place of `input_ids`: the `latent_layers` then run, with the latents
            attending to `cache` (the cache of the tokens that condition them) and to each other in both
            directions. Two positions of zeros frame the latents, so the outputs hold `num_frames + 2` positions.
        timesteps (`torch.Tensor` of shape `(batch_size,)`, *optional*):
            Flow-matching time of `audio_latents`, from 1 (noise) to 0 (data), after the shift of the time schedule.
        """
        if audio_latents is not None:
            if input_ids is not None or inputs_embeds is not None:
                raise ValueError("Pass either `audio_latents` or the tokens (`input_ids` or `inputs_embeds`).")
            if timesteps is None:
                raise ValueError("`audio_latents` need their flow-matching `timesteps`.")
            inputs_embeds = self.embed_audio_latents(audio_latents, timesteps)

        if position_ids is None and attention_mask is not None and attention_mask.ndim == 2:
            # positions skip the left padding, as `generate` derives them
            num_positions = (input_ids if input_ids is not None else inputs_embeds).shape[1]
            position_ids = attention_mask.long().cumsum(-1)[:, -num_positions:] - 1

        if audio_latents is None:
            return self.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = inputs_embeds
        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        # the latents see the whole cached prefix and each other
        attention_mask = create_bidirectional_mask(
            config=self.config.text_config, inputs_embeds=hidden_states, attention_mask=attention_mask, cache=cache
        )
        position_embeddings = self.language_model.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.latent_layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )
        return BaseModelOutputWithPast(
            last_hidden_state=self.language_model.norm(hidden_states), cache=cache if use_cache else None
        )


@auto_docstring(
    custom_intro="""
    The YuE2 song generation model: from lyrics and a style prompt, it writes a symbolic score (ABC notation) and the
    semantic tokens of the song autoregressively, then generates the acoustic latents of each semantic token by flow
    matching. The processor decodes the latents into 48 kHz stereo audio with the acoustic tokenizer.
    """
)
class YuE2ForConditionalGeneration(Qwen3ForCausalLM, YuE2GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config: YuE2Config):
        super().__init__(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.velocity_head = nn.Linear(config.text_config.hidden_size, config.head_config.latent_dim)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        audio_latents: torch.FloatTensor | None = None,
        timesteps: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> YuE2OutputWithPast:
        r"""
        audio_latents (`torch.FloatTensor` of shape `(batch_size, num_frames, latent_dim)`, *optional*):
            Noisy acoustic latents, in place of `input_ids`: the model then predicts their flow-matching `velocity`,
            conditioned on the tokens cached in `cache`. Each `audio_latents` call appends its positions to the
            cache; crop it back to the tokens before the next call.
        timesteps (`torch.Tensor` of shape `(batch_size,)`, *optional*):
            Flow-matching time of `audio_latents`, from 1 (noise) to 0 (data), after the shift of the time schedule.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels of the autoregressive tokens for the language modeling loss. Indices should either be in
            `[0, ..., config.text_config.vocab_size]` or -100 (masked).
        """
        if labels is not None and audio_latents is not None:
            raise ValueError("`labels` are token labels: the loss is only computed on the autoregressive tokens.")

        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            audio_latents=audio_latents,
            timesteps=timesteps,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        logits = velocity = loss = None
        if audio_latents is not None:
            # the first and last positions frame the latents
            velocity = self.velocity_head(hidden_states[:, 1:-1])
        else:
            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(hidden_states[:, slice_indices, :])
            if labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
                )

        return YuE2OutputWithPast(
            loss=loss,
            logits=logits,
            velocity=velocity,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_audio_latent_velocity(
        self,
        audio_latents: torch.FloatTensor,
        timesteps: torch.Tensor,
        cache: Cache,
        attention_mask: torch.LongTensor | None = None,
    ) -> torch.FloatTensor:
        """
        Flow-matching velocity of `audio_latents` conditioned on the cached tokens, leaving the cache as it was.

        Args:
            audio_latents (`torch.FloatTensor` of shape `(batch_size, num_frames, latent_dim)`):
                Noisy acoustic latents.
            timesteps (`torch.Tensor` of shape `(batch_size,)`):
                Their flow-matching time, after the shift of the time schedule.
            cache (`Cache`):
                The cache of the tokens that condition the latents.
            attention_mask (`torch.LongTensor` of shape `(batch_size, num_cached_tokens + num_frames + 2)`, *optional*):
                The mask of the cached tokens followed by that of the latent positions (the two framing positions
                included), for batches padded on either side.
        """
        num_cached_tokens = cache.get_seq_length()
        velocity = self(
            audio_latents=audio_latents, timesteps=timesteps, attention_mask=attention_mask, cache=cache
        ).velocity
        # drop the latent positions this call appended
        cache.crop(num_cached_tokens - cache.get_seq_length())
        return velocity


__all__ = ["YuE2PreTrainedModel", "YuE2Model", "YuE2ForConditionalGeneration"]
