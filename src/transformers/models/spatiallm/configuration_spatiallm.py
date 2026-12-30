# Copyright 2026 The HuggingFace Team. All rights reserved.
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

from dataclasses import fields

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...utils import auto_docstring
from ..auto import CONFIG_MAPPING, AutoConfig


# Language model of SpatialLM1.1-Qwen-0.5B
QWEN_TEXT_CONFIG = {
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "max_window_layers": 21,
    "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "tie_word_embeddings": True,
    "use_cache": False,
}

# Language model of SpatialLM1.1-Llama-1B
LLAMA_TEXT_CONFIG = {
    "vocab_size": 128256,
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 16,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {
        "rope_type": "llama3",
        "rope_theta": 500000.0,
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
    },
    "bos_token_id": 128000,
    "eos_token_id": [128001, 128008, 128009],
    "tie_word_embeddings": True,
    "use_cache": False,
}


@auto_docstring(checkpoint="manycore-research/SpatialLM1.1-Qwen-0.5B")
@strict
class SpatialLMPointConfig(PreTrainedConfig):
    r"""
    num_channels (`int`, *optional*, defaults to 6):
        Number of features per point: the `xyz` position followed by the `rgb` color.
    hidden_sizes (`list[int]`, *optional*, defaults to `[48, 96, 192, 384, 512]`):
        Dimensionality of each stage. The voxel grid is downsampled by 2 between two stages.
    patch_sizes (`list[int]`, *optional*, defaults to `[1024, 1024, 1024, 1024, 1024]`):
        Number of consecutive points, along a space-filling curve, that attend to each other in each stage.
    num_bins (`int`, *optional*, defaults to 1280):
        Number of voxels along each axis of the input grid.
    """

    model_type = "spatiallm_point"
    base_config_key = "point_config"
    attribute_map = {
        "in_channels": "num_channels",
        "enc_channels": "hidden_sizes",
        "enc_depths": "depths",
        "enc_num_head": "num_attention_heads",
        "enc_patch_size": "patch_sizes",
    }

    num_channels: int = 6
    hidden_sizes: list[int] | tuple[int, ...] = (48, 96, 192, 384, 512)
    depths: list[int] | tuple[int, ...] = (3, 3, 3, 12, 3)
    num_attention_heads: list[int] | tuple[int, ...] = (3, 6, 12, 24, 32)
    patch_sizes: list[int] | tuple[int, ...] = (1024, 1024, 1024, 1024, 1024)
    mlp_ratio: int | float = 4
    hidden_act: str = "gelu"
    attention_probs_dropout_prob: float | int = 0.0
    drop_path_rate: float | int = 0.3
    num_bins: int = 1280
    initializer_range: float = 0.02

    @property
    def hidden_size(self):
        return self.hidden_sizes[-1]

    @property
    def num_hidden_layers(self):
        return sum(self.depths)

    @property
    def downsampling_ratio(self):
        return 2 ** (len(self.depths) - 1)


@auto_docstring(checkpoint="manycore-research/SpatialLM1.1-Qwen-0.5B")
@strict
class SpatialLMConfig(PreTrainedConfig):
    r"""
    point_config (`Union[dict, SpatialLMPointConfig]`, *optional*):
        The config object or dictionary of the point cloud encoder.
    point_token_id (`int`, *optional*, defaults to 151654):
        The token index marking the positions of the point cloud features in the prompt.

    Example:

    ```python
    >>> from transformers import SpatialLMConfig, SpatialLMForConditionalGeneration

    >>> # Initializing a SpatialLM1.1-Qwen-0.5B style configuration
    >>> configuration = SpatialLMConfig()

    >>> # Initializing a model (with random weights) from that configuration
    >>> model = SpatialLMForConditionalGeneration(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "spatiallm"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=AutoConfig, model_type="qwen2", init_kwargs=QWEN_TEXT_CONFIG),
        "point_config": SpatialLMPointConfig,
    }

    text_config: dict | PreTrainedConfig | None = None
    point_config: dict | PreTrainedConfig | None = None
    point_token_id: int = 151654
    projector_hidden_act: str = "gelu"
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        # The released checkpoints have a flat config, and their model type gives the one of the language model
        is_llama = "spatiallm_llama" in (kwargs.pop("model_type", None), self.model_type)
        text_model_type = "llama" if is_llama else "qwen2"
        # SpatialLM1.0 has the same model types but another encoder
        if kwargs.pop("point_backbone", "sonata") != "sonata":
            raise ValueError("Only the `sonata` encoder of SpatialLM1.1 is supported.")
        if self.text_config is None and "vocab_size" in kwargs:
            text_keys = [field.name for field in fields(CONFIG_MAPPING[text_model_type])]
            text_config = {key: kwargs.pop(key) for key in [*text_keys, "rope_scaling", "rope_theta"] if key in kwargs}
            self.text_config = {
                "model_type": text_model_type,
                "tie_word_embeddings": self.tie_word_embeddings,
                **text_config,
            }
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="manycore-research/SpatialLM1.1-Qwen-0.5B")
@strict
class SpatialLMQwenConfig(SpatialLMConfig):
    r"""
    point_config (`Union[dict, SpatialLMPointConfig]`, *optional*):
        The config object or dictionary of the point cloud encoder.
    point_token_id (`int`, *optional*, defaults to 151654):
        The token index marking the positions of the point cloud features in the prompt.
    """

    model_type = "spatiallm_qwen"


@auto_docstring(checkpoint="manycore-research/SpatialLM1.1-Llama-1B")
@strict
class SpatialLMLlamaConfig(SpatialLMConfig):
    r"""
    point_config (`Union[dict, SpatialLMPointConfig]`, *optional*):
        The config object or dictionary of the point cloud encoder.
    point_token_id (`int`, *optional*, defaults to 128013):
        The token index marking the positions of the point cloud features in the prompt.
    """

    model_type = "spatiallm_llama"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=AutoConfig, model_type="llama", init_kwargs=LLAMA_TEXT_CONFIG),
        "point_config": SpatialLMPointConfig,
    }

    point_token_id: int = 128013


__all__ = ["SpatialLMConfig", "SpatialLMLlamaConfig", "SpatialLMPointConfig", "SpatialLMQwenConfig"]
