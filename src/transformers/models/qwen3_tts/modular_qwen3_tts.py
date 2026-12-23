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
"""PyTorch Qwen3TTS model."""

from dataclasses import dataclass

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...generation import GenerationMixin
from ...masking_utils import create_causal_mask, create_sliding_window_causal_mask
from ...modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from ...modeling_utils import slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging, torch_compilable_check
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..auto import AutoConfig, AutoModel
from ..qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniDiTConfig
from ..qwen2_5_omni.modeling_qwen2_5_omni import ECAPA_TimeDelayNet
from ..qwen3.configuration_qwen3 import Qwen3Config
from ..qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3MLP,
    Qwen3Model,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)
from ..voxtral.modeling_voxtral import VoxtralMultiModalProjector
from .generation_qwen3_tts import Qwen3TTSGenerationMixin


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
@strict
class Qwen3TTSSpeakerEncoderConfig(Qwen2_5OmniDiTConfig):
    r"""
    mel_dim (`int`, *optional*, defaults to 128):
        The dimension of the input mel-spectrogram.
    enc_dim (`int`, *optional*, defaults to 1024):
        The dimension of the final speaker embedding.
    enc_channels (`list[int]`, *optional*, defaults to `[512, 512, 512, 512, 1536]`):
        A list of output channels for each TDNN/SERes2Net layer in the encoder.
    enc_kernel_sizes (`list[int]`, *optional*, defaults to `[5, 3, 3, 3, 1]`):
        A list of kernel sizes for each layer in the encoder, corresponding to `enc_channels`.
    enc_dilations (`list[int]`, *optional*, defaults to `[1, 2, 3, 4, 1]`):
        A list of dilations for each layer in the encoder, corresponding to `enc_channels`.
    enc_attention_channels (`int`, *optional*, defaults to 128):
        The number of attention channels in the `AttentiveStatisticsPooling` layer.
    enc_res2net_scale (`int`, *optional*, defaults to 8):
        The scale of the `Res2NetBlock` in the encoder.
    enc_se_channels (`int`, *optional*, defaults to 128):
        The number of channels in the squeeze part of the `SqueezeExcitationBlock`.
    """

    model_type = "qwen3_tts_speaker_encoder"
    base_config_key = "speaker_encoder_config"

    mel_dim: int = 128
    enc_dim: int = 1024
    enc_channels: list[int] | tuple[int, ...] = (512, 512, 512, 512, 1536)
    enc_kernel_sizes: list[int] | tuple[int, ...] = (5, 3, 3, 3, 1)
    enc_dilations: list[int] | tuple[int, ...] = (1, 2, 3, 4, 1)
    enc_attention_channels: int = 128
    enc_res2net_scale: int = 8
    enc_se_channels: int = 128

    hidden_size = AttributeError()
    num_hidden_layers = AttributeError()
    num_attention_heads = AttributeError()
    ff_mult = AttributeError()
    emb_dim = AttributeError()
    head_dim = AttributeError()
    rope_parameters = AttributeError()
    max_position_embeddings = AttributeError()
    block_size = AttributeError()
    look_ahead_layers = AttributeError()
    look_backward_layers = AttributeError()
    repeats = AttributeError()
    num_embeds = AttributeError()
    dropout = AttributeError()
    enc_emb_dim = AttributeError()


@auto_docstring(checkpoint="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
@strict
class Qwen3TTSCodePredictorConfig(Qwen3Config):
    r"""
    num_code_groups (`int`, *optional*, defaults to 16):
        Number of codebooks per audio frame; the code predictor generates all but the first.
    input_hidden_size (`int`, *optional*, defaults to 1024):
        Hidden size of the language-model states and codec embeddings the code predictor consumes. Set from
        `text_config.hidden_size` by [`Qwen3TTSConfig`].
    """

    model_type = "qwen3_tts_code_predictor"
    base_config_key = "code_predictor_config"
    default_theta = 1000000.0

    vocab_size: int = 2048
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int | None = 8
    max_position_embeddings: int = 65536
    num_code_groups: int = 16
    input_hidden_size: int = 1024

    bos_token_id = AttributeError()
    eos_token_id = AttributeError()


@auto_docstring(checkpoint="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
@strict
class Qwen3TTSConfig(PreTrainedConfig):
    r"""
    text_config (`Union[AutoConfig, dict]`, *optional*):
        Configuration of the language model that generates the first codebook of each audio frame. Defaults to
        [`Qwen3Config`].
    code_predictor_config (`Union[Qwen3TTSCodePredictorConfig, dict]`, *optional*):
        Configuration of the code predictor that generates the remaining codebooks of each audio frame.
    speaker_encoder_config (`Union[Qwen3TTSSpeakerEncoderConfig, dict]`, *optional*):
        Configuration for the speaker encoder sub-model (extracts speaker embeddings).
    num_code_groups (`int`, *optional*, defaults to 16):
        Number of codebooks per audio frame: the first from the language model, the rest from the code predictor.
    text_vocab_size (`int`, *optional*, defaults to 151936):
        Vocabulary size of the text tokenizer.
    text_hidden_size (`int`, *optional*, defaults to 2048):
        Dimension of the text embeddings before they are projected to the language model's hidden size.
    audio_pad_token_id (`int`, *optional*, defaults to 151671):
        Text token of the text stream where there is no text: at the speaker position, and at every generated frame
        once the text to speak is used up.
    audio_token_id (`int`, *optional*, defaults to 151675):
        Text token marking the position where the speaker embedding of a reference recording is added to the prompt.
    code_predictor_loss_weight (`float`, *optional*, defaults to 0.3):
        Weight of the residual-codebook loss in the combined training objective.
    """

    model_type = "qwen3_tts"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="qwen3",
            init_kwargs={
                "vocab_size": 3072,
                "hidden_size": 1024,
                "intermediate_size": 3072,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "rope_theta": 1000000.0,
            },
        ),
        "code_predictor_config": Qwen3TTSCodePredictorConfig,
        # Only voice-cloning ("base") checkpoints ship a speaker encoder.
        "speaker_encoder_config": SubConfigSpec(config_class=Qwen3TTSSpeakerEncoderConfig, optional=True),
    }

    text_config: dict | PreTrainedConfig | None = None
    code_predictor_config: dict | PreTrainedConfig | None = None
    speaker_encoder_config: dict | PreTrainedConfig | None = None
    num_code_groups: int = 16
    text_vocab_size: int = 151936
    text_hidden_size: int = 2048
    audio_pad_token_id: int = 151671
    audio_token_id: int = 151675
    code_predictor_loss_weight: float = 0.3

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        # The code predictor's residual-codebook embeddings are the base model's (`_tied_weights_keys`)
        self.tie_word_embeddings = True
        # The code predictor reads the language model's states and predicts the remaining codebooks of each frame.
        self.code_predictor_config.input_hidden_size = self.text_config.hidden_size
        self.code_predictor_config.num_code_groups = self.num_code_groups


class Qwen3TTSRMSNorm(Qwen3RMSNorm):
    pass


class Qwen3TTSMLP(Qwen3MLP):
    pass


class Qwen3TTSRotaryEmbedding(Qwen3RotaryEmbedding):
    pass


class Qwen3TTSAttention(Qwen3Attention):
    pass


class Qwen3TTSDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config: Qwen3TTSCodePredictorConfig, layer_idx: int):
        super().__init__(config, layer_idx)


class Qwen3TTSSpeakerEncoder(ECAPA_TimeDelayNet):
    def __init__(self, config: Qwen3TTSSpeakerEncoderConfig):
        super().__init__(config)


class Qwen3TTSTextProjection(VoxtralMultiModalProjector):
    def __init__(self, config: Qwen3TTSConfig):
        super().__init__()
        self.linear_1 = nn.Linear(config.text_hidden_size, config.text_hidden_size, bias=True)
        self.linear_2 = nn.Linear(config.text_hidden_size, config.text_config.hidden_size, bias=True)
        self.act = ACT2FN[config.text_config.hidden_act]


@auto_docstring
@dataclass
class Qwen3TTSCodePredictorOutputWithPast(CausalLMOutputWithPast):
    r"""
    generation_steps (`int`, *optional*):
        Index of the next residual codebook to predict during generation.
    """

    generation_steps: int | None = None


@auto_docstring
@dataclass
class Qwen3TTSCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    r"""
    talker_loss (`torch.FloatTensor`, *optional*):
        First-codebook loss over the labelled audio frames and the end-of-audio token.
    code_predictor_loss (`torch.FloatTensor`, *optional*):
        Teacher-forced loss of the remaining codebooks of the labelled audio frames.
    last_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
        Last hidden states of the language model. The code predictor generates the remaining codebooks of each frame
        from the state that predicted its first codebook.
    """

    talker_loss: torch.FloatTensor | None = None
    code_predictor_loss: torch.FloatTensor | None = None
    last_hidden_state: torch.FloatTensor | None = None


@auto_docstring
class Qwen3TTSPreTrainedModel(Qwen3PreTrainedModel):
    config: Qwen3TTSConfig
    _no_split_modules = ["Qwen3TTSDecoderLayer"]
    # The language model and code predictor record their own outputs; the composite models only pass them on.
    _can_record_outputs = {}
    input_modalities = ("text", "audio")


class Qwen3TTSCodePredictorModel(Qwen3Model):
    """Code predictor backbone, with one `codec_embedding` per residual codebook instead of `embed_tokens`."""

    config: Qwen3TTSCodePredictorConfig
    _input_embed_layer = "codec_embedding"
    _can_record_outputs = {
        "hidden_states": Qwen3TTSDecoderLayer,
        "attentions": Qwen3TTSAttention,
    }

    def __init__(self, config: Qwen3TTSCodePredictorConfig):
        super().__init__(config)
        # Per-codebook input embeddings; `Qwen3TTSForConditionalGeneration` sums these externally and feeds
        # `inputs_embeds`, so there is no single `embed_tokens`.
        del self.embed_tokens
        self.codec_embedding = nn.ModuleList(
            [nn.Embedding(config.vocab_size, config.input_hidden_size) for _ in range(config.num_code_groups - 1)]
        )

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
            Embeddings of the inputs, required: each residual codebook has its own embedding (see
            [`Qwen3TTSCodePredictorForConditionalGeneration`]), so the backbone cannot embed `input_ids` on its own.
        """
        if input_ids is not None:
            raise ValueError(
                "`Qwen3TTSCodePredictorModel` takes `inputs_embeds`: each residual codebook has its own embedding (see "
                "`Qwen3TTSCodePredictorForConditionalGeneration`)."
            )

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache if use_cache else None,
        )


@auto_docstring
class Qwen3TTSCodePredictorForConditionalGeneration(Qwen3TTSPreTrainedModel, GenerationMixin):
    """Wrapper for CodePredictorModel with generation capabilities."""

    config: Qwen3TTSCodePredictorConfig
    _input_embed_layer = "codec_embedding"

    def __init__(self, config: Qwen3TTSCodePredictorConfig):
        super().__init__(config)
        self.model = Qwen3TTSCodePredictorModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, (config.num_code_groups - 1) * config.vocab_size, bias=False)

        # CODEPATH: the 1.7B checkpoints carry this projection; on the 0.6B ones the two sizes already match
        if config.hidden_size != config.input_hidden_size:
            self.small_to_mtp_projection = nn.Linear(config.input_hidden_size, config.hidden_size, bias=True)
        else:
            self.small_to_mtp_projection = nn.Identity()

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        generation_steps: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        generation_steps (`int`, *optional*):
            Residual codebook index for cached decoding. When omitted, `inputs_embeds` contains the language-model
            conditioning state followed by ground-truth codebook embeddings, and each position uses its matching head.
        labels (`torch.LongTensor` of shape `(batch_size, num_residual_codebooks)`, *optional*):
            Residual codebook targets aligned with the returned logits. Values of `-100` are ignored.
        """
        if inputs_embeds is None:
            if generation_steps is None:
                raise ValueError("`generation_steps` is required when providing code predictor `input_ids`.")
            inputs_embeds = self.model.get_input_embeddings()[generation_steps - 1](input_ids)

        inputs_embeds = self.small_to_mtp_projection(inputs_embeds)

        outputs: BaseModelOutputWithPast = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        if generation_steps is None:
            num_predictions = hidden_states.shape[1] - 1
            if not 1 <= num_predictions <= self.config.num_code_groups - 1:
                raise ValueError("Code predictor inputs must contain a conditioning state and at least one codebook.")
            logits = torch.stack(
                [
                    nn.functional.linear(
                        hidden_states[:, index + 1],
                        self.lm_head.weight[index * self.vocab_size : (index + 1) * self.vocab_size],
                    )
                    for index in range(num_predictions)
                ],
                dim=1,
            )
            next_generation_step = num_predictions
        else:
            logits = nn.functional.linear(
                hidden_states,
                self.lm_head.weight[generation_steps * self.vocab_size : (generation_steps + 1) * self.vocab_size],
            )
            next_generation_step = generation_steps + 1

        loss = None
        if labels is not None:
            if labels.shape != logits.shape[:-1]:
                raise ValueError("Code predictor labels must match the batch and codebook dimensions of the logits.")
            loss = self.loss_function(
                logits=logits,
                labels=None,
                shift_labels=labels.contiguous(),
                vocab_size=self.vocab_size,
                num_items_in_batch=(labels != -100).sum().clamp_min(1),
            )

        return Qwen3TTSCodePredictorOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            generation_steps=next_generation_step,
        )

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1):
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder, num_new_tokens
        )
        model_kwargs["generation_steps"] = outputs.generation_steps
        return model_kwargs


@auto_docstring
class Qwen3TTSModel(Qwen3TTSPreTrainedModel):
    def __init__(self, config: Qwen3TTSConfig):
        super().__init__(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.text_embedding = nn.Embedding(config.text_vocab_size, config.text_hidden_size)
        self.text_projection = Qwen3TTSTextProjection(config)
        # The embeddings of the codec stream's residual codebooks (the first codebook's is the language model's input
        # embedding). The code predictor reads them too: `Qwen3TTSForConditionalGeneration` ties its copy to these.
        self.codec_embedding = nn.ModuleList(
            [
                nn.Embedding(config.code_predictor_config.vocab_size, config.text_config.hidden_size)
                for _ in range(config.num_code_groups - 1)
            ]
        )
        # CODEPATH: base checkpoints only; CustomVoice and VoiceDesign ship no speaker encoder
        if config.speaker_encoder_config is not None:
            self.speaker_encoder = Qwen3TTSSpeakerEncoder(config.speaker_encoder_config)
        else:
            self.speaker_encoder = None

        # Initialize weights and apply final processing
        self.post_init()

    def embed_text(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Embed text-vocabulary IDs and project them to the language model's hidden size."""
        return self.text_projection(self.text_embedding(input_ids))

    def embed_audio_frames(
        self, audio_codes: torch.LongTensor, audio_codes_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Sums the embeddings of the codebooks of audio frames: the first codebook's from the language model, the others'
        from `codec_embedding`.

        Args:
            audio_codes (`torch.LongTensor` of shape `(..., num_code_groups)`):
                Codes of audio frames.
            audio_codes_mask (`torch.Tensor` of shape `(..., num_code_groups)`, *optional*):
                Mask of the codes to embed; the others are left out of the sum.
        """
        embeddings = [self.get_input_embeddings()(audio_codes[..., 0])]
        for index, embedding in enumerate(self.codec_embedding):
            embeddings.append(embedding(audio_codes[..., index + 1]))
        embeddings = torch.stack(embeddings, dim=-2)
        if audio_codes_mask is not None:
            embeddings = embeddings.masked_fill(~audio_codes_mask.bool()[..., None], 0.0)
        return embeddings.sum(-2)

    @can_return_tuple
    @auto_docstring(
        custom_intro="Computes the speaker embeddings of the reference recordings (as `pooler_output`), which replace the "
        "speaker placeholders of the prompts."
    )
    def get_audio_features(
        self,
        input_features: torch.FloatTensor,
        feature_attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        input_features (`torch.FloatTensor` of shape `(num_speakers, feature_length, mel_dim)`):
            Mel features of the reference recordings, one per speaker placeholder.
        feature_attention_mask (`torch.Tensor` of shape `(num_speakers, feature_length)`, *optional*):
            Mask of the valid mel frames of `input_features`.
        """
        if self.speaker_encoder is None:
            raise ValueError("`input_features` requires a checkpoint with a speaker encoder.")
        if input_features.ndim != 3 or input_features.shape[-1] != self.config.speaker_encoder_config.mel_dim:
            raise ValueError("`input_features` must have shape (batch_size, feature_length, mel_dim).")
        if feature_attention_mask is None:
            feature_attention_mask = torch.ones(
                input_features.shape[:2], dtype=torch.bool, device=input_features.device
            )
        elif feature_attention_mask.shape != input_features.shape[:2]:
            raise ValueError("`feature_attention_mask` must match the first two dimensions of `input_features`.")
        if not feature_attention_mask.bool().any(dim=-1).all():
            raise ValueError("Each reference must contain at least one valid mel frame.")
        encoder_weight = next(self.speaker_encoder.parameters())
        input_features = input_features.to(device=encoder_weight.device, dtype=encoder_weight.dtype)
        feature_attention_mask = feature_attention_mask.to(device=encoder_weight.device, dtype=torch.bool)
        # The speaker encoder is frozen, as in the original. Each reference is encoded on its own frames: its pooling
        # has no mask, so it must never see padded mel frames.
        with torch.no_grad():
            speaker_embeddings = torch.cat(
                [
                    self.speaker_encoder(features[mask].unsqueeze(0))
                    for features, mask in zip(input_features, feature_attention_mask)
                ],
                dim=0,
            )
        return BaseModelOutputWithPooling(pooler_output=speaker_embeddings)

    def get_placeholder_mask(self, input_ids: torch.LongTensor, speaker_embeddings: torch.Tensor) -> torch.BoolTensor:
        """Positions of the speaker placeholders, checked against the number of speaker embeddings."""
        speaker_mask = input_ids == self.config.audio_token_id
        torch_compilable_check(
            speaker_mask.sum() == speaker_embeddings.shape[0],
            "The prompts must hold one speaker placeholder (`audio_token_id`) per speaker embedding.",
        )
        return speaker_mask

    def get_inputs_embeds(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        codec_ids: torch.LongTensor | None = None,
        codec_mask: torch.Tensor | None = None,
        speaker_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Embeds the two aligned streams of a [`Qwen3TTSProcessor`] prompt and sums them position by position: the text
        stream (`input_ids`) and the codec stream (`codec_ids`, where `codec_mask` is set). The speaker embeddings are
        added at the speaker placeholders, whose text is `audio_pad_token_id`, and padded positions are zero.
        """
        speaker_mask = None
        if speaker_embeddings is not None:
            speaker_mask = self.get_placeholder_mask(input_ids, speaker_embeddings)
            input_ids = input_ids.masked_fill(speaker_mask, self.config.audio_pad_token_id)
        else:
            torch_compilable_check(
                (input_ids != self.config.audio_token_id).all(),
                "The prompts hold speaker placeholders (`audio_token_id`): pass the reference recordings' "
                "`input_features` or their `speaker_embeddings`.",
            )
        inputs_embeds = self.embed_text(input_ids)
        if codec_ids is not None:
            inputs_embeds = inputs_embeds + self.embed_audio_frames(codec_ids, codec_mask)
        if speaker_mask is not None:
            speaker_embeds = torch.zeros_like(inputs_embeds).masked_scatter(
                speaker_mask[..., None].expand_as(inputs_embeds), speaker_embeddings.to(inputs_embeds.dtype)
            )
            inputs_embeds = inputs_embeds + speaker_embeds
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, -inputs_embeds.shape[1] :]
            inputs_embeds = inputs_embeds.masked_fill(~attention_mask.bool()[..., None], 0.0)
        return inputs_embeds

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        codec_ids: torch.LongTensor | None = None,
        codec_mask: torch.Tensor | None = None,
        input_features: torch.FloatTensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        speaker_embeddings: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MultimodalBaseModelOutputWithPast:
        r"""
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Text stream of the prompt, as prepared by [`Qwen3TTSProcessor`].
        codec_ids (`torch.LongTensor` of shape `(batch_size, sequence_length, num_code_groups)`, *optional*):
            Codec stream of the prompt, aligned with `input_ids`: control tokens in the first codebook, and the codes of
            the reference or target audio frames in all codebooks.
        codec_mask (`torch.LongTensor` of shape `(batch_size, sequence_length, num_code_groups)`, *optional*):
            Mask of the codec stream: 1 for the codes to embed, 0 elsewhere.
        input_features (`torch.FloatTensor` of shape `(num_speakers, feature_length, mel_dim)`, *optional*):
            Mel features of the reference recordings, one per speaker placeholder, from which the frozen speaker encoder
            computes the speaker embeddings.
        feature_attention_mask (`torch.Tensor` of shape `(num_speakers, feature_length)`, *optional*):
            Mask of the valid mel frames of `input_features`.
        speaker_embeddings (`torch.FloatTensor` of shape `(num_speakers, hidden_size)`, *optional*):
            Precomputed speaker embeddings, instead of `input_features`.
        """
        if (input_features is not None) and (speaker_embeddings is not None):
            raise ValueError("Pass either `input_features` or `speaker_embeddings`, not both.")
        audio_outputs = None
        if inputs_embeds is None:
            if input_features is not None:
                audio_outputs = self.get_audio_features(input_features, feature_attention_mask, return_dict=True)
                speaker_embeddings = audio_outputs.pooler_output
            inputs_embeds = self.get_inputs_embeds(
                input_ids, attention_mask, codec_ids, codec_mask, speaker_embeddings
            )

        if position_ids is None and isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids[:, -inputs_embeds.shape[1] :]

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return MultimodalBaseModelOutputWithPast(audio_outputs=audio_outputs, **outputs)


@auto_docstring
class Qwen3TTSForConditionalGeneration(Qwen3TTSPreTrainedModel, Qwen3TTSGenerationMixin):
    """Main Qwen3-TTS model for text-to-acoustic generation."""

    # The code predictor reads the residual-codebook embeddings of the base model's codec stream
    _tied_weights_keys = {"code_predictor.model.codec_embedding": "model.codec_embedding"}
    accepts_loss_kwargs = False

    def __init__(self, config: Qwen3TTSConfig):
        super().__init__(config)
        text_config = config.text_config
        self.model = Qwen3TTSModel(config)
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)
        self.code_predictor = Qwen3TTSCodePredictorForConditionalGeneration(config.code_predictor_config)
        self.vocab_size = text_config.vocab_size

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        codec_ids: torch.LongTensor | None = None,
        codec_mask: torch.Tensor | None = None,
        input_features: torch.FloatTensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        speaker_embeddings: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Qwen3TTSCausalLMOutputWithPast:
        r"""
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Text stream of the prompt, as prepared by [`Qwen3TTSProcessor`].
        codec_ids (`torch.LongTensor` of shape `(batch_size, sequence_length, num_code_groups)`, *optional*):
            Codec stream of the prompt, aligned with `input_ids`: control tokens in the first codebook, and the codes of
            the reference or target audio frames in all codebooks.
        codec_mask (`torch.LongTensor` of shape `(batch_size, sequence_length, num_code_groups)`, *optional*):
            Mask of the codec stream: 1 for the codes to embed, 0 elsewhere.
        input_features (`torch.FloatTensor` of shape `(num_speakers, feature_length, mel_dim)`, *optional*):
            Mel features of the reference recordings, one per speaker placeholder, from which the frozen speaker encoder
            computes the speaker embeddings.
        feature_attention_mask (`torch.Tensor` of shape `(num_speakers, feature_length)`, *optional*):
            Mask of the valid mel frames of `input_features`.
        speaker_embeddings (`torch.FloatTensor` of shape `(num_speakers, hidden_size)`, *optional*):
            Precomputed speaker embeddings, instead of `input_features`.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length, num_code_groups)`, *optional*):
            Codes of the audio frames to predict, aligned with the inputs, and the end-of-audio token in the first
            codebook. `-100` for the positions and codebooks without a target. The first codebook trains the language
            model, the others the code predictor. Labels of shape `(batch_size, sequence_length)` train the first
            codebook only.
        """
        if labels is not None and labels.ndim == 3 and codec_ids is None:
            raise ValueError(
                "Labels of every codebook are aligned with the codec stream, whose frames the code predictor reads: "
                "pass the `codec_ids` prepared by `Qwen3TTSProcessor`."
            )

        outputs: MultimodalBaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            codec_ids=codec_ids,
            codec_mask=codec_mask,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            speaker_embeddings=speaker_embeddings,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # only the logits are sliced: the code predictor's loss reads the states of every position
        logits = self.lm_head(slice_logits_to_keep(hidden_states, logits_to_keep))

        loss = talker_loss = code_predictor_loss = None
        if labels is not None:
            primary_labels = labels if labels.ndim == 2 else labels[..., 0]
            talker_loss = self.loss_function(
                logits=logits,
                labels=primary_labels,
                vocab_size=self.vocab_size,
                num_items_in_batch=(primary_labels[:, 1:] != -100).sum().clamp_min(1),
            )
            loss = talker_loss

        if labels is not None and labels.ndim == 3:
            # Each labelled frame's remaining codebooks are predicted from the state that predicted its first codebook,
            # followed by the embeddings of its codes, teacher-forced.
            frame_mask = (labels[:, 1:, 1:] != -100).any(-1)
            # Keep one frame when none is labelled, so that the loss stays connected to the graph (as zero).
            frame_mask[0, 0] |= ~frame_mask.any()
            previous_hidden = hidden_states[:, :-1][frame_mask]
            frame_codes = codec_ids[:, 1:][frame_mask]
            predictor_inputs = [previous_hidden, self.get_input_embeddings()(frame_codes[:, 0])]
            for index in range(self.config.num_code_groups - 2):
                predictor_inputs.append(self.code_predictor.get_input_embeddings()[index](frame_codes[:, index + 1]))
            predictor_output = self.code_predictor(
                inputs_embeds=torch.stack(predictor_inputs, dim=1),
                labels=labels[:, 1:, 1:][frame_mask],
                use_cache=False,
            )
            code_predictor_loss = predictor_output.loss
            loss = talker_loss + self.config.code_predictor_loss_weight * code_predictor_loss

        return Qwen3TTSCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            audio_outputs=outputs.audio_outputs,
            talker_loss=talker_loss,
            code_predictor_loss=code_predictor_loss,
            last_hidden_state=hidden_states,
        )


__all__ = [
    "Qwen3TTSConfig",
    "Qwen3TTSSpeakerEncoderConfig",
    "Qwen3TTSCodePredictorConfig",
    "Qwen3TTSPreTrainedModel",
    "Qwen3TTSCodePredictorModel",
    "Qwen3TTSCodePredictorForConditionalGeneration",
    "Qwen3TTSModel",
    "Qwen3TTSForConditionalGeneration",
]
