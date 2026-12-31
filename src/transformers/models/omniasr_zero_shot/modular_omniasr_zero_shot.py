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

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ...configuration_utils import SubConfigSpec
from ...modeling_outputs import BaseModelOutputWithPooling
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ..auto import AutoConfig
from ..omniasr.configuration_omniasr import OmniASRConfig
from ..omniasr.modeling_omniasr import (
    OmniASRForConditionalGeneration,
    OmniASRModel,
    OmniASRPreTrainedModel,
)


@auto_docstring(checkpoint="facebook/omniASR-LLM-7B-ZS")
@strict
class OmniASRZeroShotConfig(OmniASRConfig):
    r"""
    encoder_stacking (`int`, *optional*, defaults to 3):
        Number of consecutive audio encoder frames concatenated into one embedding before the projector.
    num_context_examples (`int`, *optional*, defaults to 10):
        Number of (audio, transcription) context examples in the zero-shot prompt.
    context_start_token_id (`int`, *optional*, defaults to 9812):
        Id of the token that opens the context examples.
    context_end_token_id (`int`, *optional*, defaults to 9813):
        Id of the token that closes the context examples.
    context_example_start_token_id (`int`, *optional*, defaults to 9814):
        Id of the token that opens one context example.
    context_example_end_token_id (`int`, *optional*, defaults to 9815):
        Id of the token that closes one context example.
    context_bos_token_id (`int`, *optional*, defaults to 9816):
        Id of the token that starts the transcription of a context example.
    context_eos_token_id (`int`, *optional*, defaults to 9817):
        Id of the token that ends the transcription of a context example.
    """

    model_type = "omniasr_zero_shot"
    sub_configs_defaults = {
        "audio_config": SubConfigSpec(config_class=AutoConfig, model_type="omniasr_audio"),
        "text_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="llama",
            init_kwargs={
                "vocab_size": 9819,
                "hidden_size": 4096,
                "intermediate_size": 2816,
                "max_position_embeddings": 16384,
                "num_hidden_layers": 12,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "rms_norm_eps": 1e-05,
            },
        ),
    }

    audio_token_id: int = 9818
    encoder_stacking: int = 3
    num_context_examples: int = 10
    context_start_token_id: int = 9812
    context_end_token_id: int = 9813
    context_example_start_token_id: int = 9814
    context_example_end_token_id: int = 9815
    context_bos_token_id: int = 9816
    context_eos_token_id: int = 9817


class OmniASRZeroShotPreTrainedModel(OmniASRPreTrainedModel):
    config: OmniASRZeroShotConfig


class OmniASRZeroShotModel(OmniASRModel):
    config: OmniASRZeroShotConfig

    def __init__(self, config: OmniASRZeroShotConfig):
        super().__init__(config)
        self.multi_modal_projector = nn.Linear(
            config.audio_config.hidden_size * config.encoder_stacking, config.text_config.hidden_size
        )

    @can_return_tuple
    @auto_docstring(custom_intro="Encode audio into embeddings that can be used by the language model.")
    def get_audio_features(
        self,
        input_values: torch.FloatTensor,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        input_values (`torch.FloatTensor` of shape `(batch_size, 1, num_samples)`):
            Float values of the raw audio waveform, as produced by [`OmniASRFeatureExtractor`].
        padding_mask (`torch.Tensor` of shape `(batch_size, num_samples)`, *optional*):
            Mask to avoid running the speech encoder over padding samples of `input_values`. Values selected in
            `[0, 1]`: 1 for samples that are **not** padding, 0 for padding.
        """
        audio_output = self.audio_tower(input_values, padding_mask=padding_mask, **kwargs)
        hidden_states = audio_output.last_hidden_state
        frames_mask = audio_output.attention_mask
        if frames_mask is None:
            lengths = [hidden_states.shape[1]] * hidden_states.shape[0]
        else:
            lengths = frames_mask.sum(-1).tolist()

        # As in the original model, zero-pad each audio's frames to a multiple of `encoder_stacking` and
        # concatenate every `encoder_stacking` consecutive frames into one embedding.
        stacking = self.config.encoder_stacking
        stacked = []
        for states, length in zip(hidden_states, lengths):
            states = nn.functional.pad(states[:length], (0, 0, 0, -length % stacking))
            stacked.append(states.reshape(-1, states.shape[-1] * stacking))
        audio_output.pooler_output = self.multi_modal_projector(torch.cat(stacked))
        return audio_output


class OmniASRZeroShotForConditionalGeneration(OmniASRForConditionalGeneration):
    config: OmniASRZeroShotConfig


__all__ = [
    "OmniASRZeroShotConfig",
    "OmniASRZeroShotForConditionalGeneration",
    "OmniASRZeroShotModel",
    "OmniASRZeroShotPreTrainedModel",
]
