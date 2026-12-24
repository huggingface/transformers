# SPDX-License-Identifier: Apache-2.0
from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ..cohere_asr_v2.configuration_cohere_asr_v2 import CohereAsrV2EncoderConfig
from ..qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig, Qwen3OmniMoeTalkerConfig
from ..qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig


@strict
class SherryOmniConfig(PreTrainedConfig):
    """Configuration for continuous audio input and independent speech generation."""

    model_type = "sherry_omni"
    sub_configs_defaults = {
        "thinker_config": Qwen4ExpTextConfig,
        "acoustic_config": CohereAsrV2EncoderConfig,
        "talker_config": Qwen3OmniMoeTalkerConfig,
        "code2wav_config": Qwen3OmniMoeCode2WavConfig,
    }
    thinker_config: dict | PreTrainedConfig | None = None
    acoustic_config: dict | PreTrainedConfig | None = None
    talker_config: dict | PreTrainedConfig | None = None
    code2wav_config: dict | PreTrainedConfig | None = None
    audio_token_id: int = 248076
    sherry_speaker: str = "dave"
    enable_audio_output: bool = True
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None
    chat_end_token_id: int = 248046
    speech_context_length: int = 8192
    speech_vocab_size: int = 152064
    projector_hidden_size: int = 1536
    projector_scale: float = 0.0115
    acoustic_adapter_rank: int = 8

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        # The Qwen4 backbone stops at endoftext. Chat also stops at im_end;
        # im_end_token_id on the outer speech config belongs to the Omni vocabulary.
        if self.eos_token_id is None:
            eos = self.thinker_config.eos_token_id
            stops = list(eos) if isinstance(eos, list) else ([] if eos is None else [eos])
            if self.chat_end_token_id < self.thinker_config.vocab_size and self.chat_end_token_id not in stops:
                stops.append(self.chat_end_token_id)
            self.eos_token_id = stops or None
        if self.pad_token_id is None:
            self.pad_token_id = self.thinker_config.pad_token_id
            if self.pad_token_id is None:
                self.pad_token_id = self.thinker_config.bos_token_id

    def get_text_config(self, decoder=False):
        return self.thinker_config


__all__ = ["SherryOmniConfig"]
