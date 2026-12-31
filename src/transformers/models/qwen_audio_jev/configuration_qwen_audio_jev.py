# Copyright 2026 The Qwen Team and the HuggingFace Inc. team. All rights reserved.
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
#
# Adapted from QwenAudio/Qwen-Audio-Jev (02cac32); see LICENSE-Jev.txt.
"""HF configuration for the complete audio encoder, backbone and decision heads."""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...utils import auto_docstring
from ..auto.configuration_auto import AutoConfig


TINY_TEXT_CONFIG = {
    "vocab_size": 248320,
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 262144,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "full_attention_interval": 4,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    },
}

TINY_AUDIO_CONFIG = {
    "encoder_dim": 1536,
    "conv_dim": 1280,
    "attention_heads": 16,
    "kv_heads": 8,
    "head_dim": 128,
    "num_blocks": 5,
    "intermediate_size": 4608,
    "block_causal_size": 4,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "adaptor_downsample_rate": 4,
    "adaptor_num_layers": 0,
}


@auto_docstring(checkpoint="FunAudioLLM/Qwen-Audio-3.1-Jev")
@strict
class QwenAudioJevConfig(PreTrainedConfig):
    r"""
    audio_config (`dict`, *optional*):
        Parameters of the acoustic encoder and audio-to-text adaptor.
    variant (`str`, *optional*, defaults to `"base"`):
        Selects the mixture-of-experts decoder (`"base"`) or the dense decoder (`"tiny"`).
    max_choice_options (`int`, *optional*, defaults to 64):
        Width of the choice head. Only the logits corresponding to the supplied options are used.
    max_score_levels (`int`, *optional*, defaults to 10):
        Width of the ordinal-score head.
    """

    model_type = "qwen_audio_jev"
    sub_configs_defaults = {"text_config": SubConfigSpec(AutoConfig, model_type="qwen3_5_moe_text")}

    text_config: PreTrainedConfig | dict | None = None
    audio_config: dict | None = None
    max_choice_options: int = 64
    max_score_levels: int = 10
    variant: str = "base"
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        text_config = self.text_config
        variant = {"qwen-audio-3.1-jev": "base", "qwen-audio-3.1-jev-tiny": "tiny"}.get(self.variant, self.variant)
        if variant not in ("base", "tiny"):
            raise ValueError("Unsupported Jev variant: " + str(variant))
        self.variant = variant
        model_type = "qwen3_5_moe_text" if variant == "base" else "qwen3_5_text"
        if isinstance(text_config, PreTrainedConfig):
            if text_config.model_type != model_type:
                raise ValueError(f"Incompatible language model configuration for Jev {variant}")
            self.text_config = text_config
        else:
            defaults = (
                TINY_TEXT_CONFIG
                if variant == "tiny"
                else {
                    "vocab_size": 248576,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.25,
                    },
                }
            )
            params = dict(defaults if text_config is None else text_config)
            if params.pop("model_type", model_type) != model_type:
                raise ValueError(f"Incompatible language model configuration for Jev {variant}")
            self.text_config = AutoConfig.for_model(model_type, **params)
        self.text_config.use_cache = False
        self.audio_config = {
            "input_size": 128,
            "encoder_dim": 1280,
            "attention_heads": 20,
            "num_blocks": 32,
            "kernel_size": 31,
            "rope_theta": 10000.0,
            "adaptor_downsample_rate": 2,
            "adaptor_num_layers": 2,
            "adaptor_ffn_dim": 2048,
            "adaptor_attention_heads": 8,
            "window_size": 6000,
            "bin_threshold": 200,
            "max_windows_per_batch": 48,
            **(TINY_AUDIO_CONFIG if variant == "tiny" else {}),
            **(self.audio_config or {}),
        }
        self.hidden_size = self.text_config.hidden_size
        if not 2 <= self.max_choice_options <= 64 or not 2 <= self.max_score_levels <= 10:
            raise ValueError("Unsupported Jev decision-head dimensions")
        super().__post_init__(**kwargs)


__all__ = ["QwenAudioJevConfig"]
