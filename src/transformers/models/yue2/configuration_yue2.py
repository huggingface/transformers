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

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...utils import auto_docstring
from ...utils.type_validators import interval, positive_int_field
from ..auto import AutoConfig


@auto_docstring(checkpoint="bezzam/yue2-3b")
@strict
class YuE2HeadConfig(PreTrainedConfig):
    r"""
    latent_dim (`int`, *optional*, defaults to 64):
        Dimension of the acoustic latents the model generates with flow matching (the latent dimension of the acoustic
        tokenizer).
    hidden_size (`int`, *optional*, defaults to 2048):
        Hidden size of the embeddings of the acoustic latents, which must match that of the text config.
    hidden_act (`str`, *optional*, defaults to `"silu"`):
        Activation function of the embedding of the flow-matching time, which must match that of the text config.
    max_latent_frames (`int`, *optional*, defaults to 24576):
        Number of positions of the sinusoidal position embedding of the acoustic latents.
    frequency_embedding_size (`int`, *optional*, defaults to 256):
        Size of the sinusoidal embedding of the flow-matching time.
    max_period (`float`, *optional*, defaults to 10000.0):
        Maximum period of the sinusoidal embeddings of the flow-matching time and of the latent positions.
    timestep_shift (`float`, *optional*, defaults to 1.0):
        Shift of the flow-matching time schedule: a time `t` is mapped to `shift * t / (1 + (shift - 1) * t)`; 1 leaves
        it unchanged.
    """

    model_type = "yue2_head"

    latent_dim: int = positive_int_field(default=64)
    hidden_size: int = positive_int_field(default=2048)
    hidden_act: str = "silu"
    max_latent_frames: int = positive_int_field(default=24576)
    frequency_embedding_size: int = positive_int_field(default=256)
    max_period: float = interval(min=0.0)(default=10000.0)
    timestep_shift: float = interval(min=0.0)(default=1.0)


@auto_docstring(checkpoint="bezzam/yue2-3b")
@strict
class YuE2Config(PreTrainedConfig):
    r"""
    text_config (`Union[AutoConfig, dict]`, *optional*):
        The config object or dictionary of the backbone, a mixture-of-transformers decoder (a `Qwen3Config` with the
        sizes of YuE2-3B by default).
    head_config (`Union[YuE2HeadConfig, dict]`, *optional*):
        The config object or dictionary of the flow-matching head, which generates the acoustic latents.
    music_score_start_token_id (`int`, *optional*, defaults to 151847):
        Token id opening the symbolic score (ABC notation) of the song.
    music_score_end_token_id (`int`, *optional*, defaults to 151848):
        Token id closing the symbolic score; the end of generation of the score.
    semantic_start_token_id (`int`, *optional*, defaults to 151851):
        Token id opening the semantic (codec) tokens of the song.
    semantic_end_token_id (`int`, *optional*, defaults to 151852):
        Token id closing the semantic tokens; the end of generation of the song.
    semantic_token_offset (`int`, *optional*, defaults to 151853):
        Id of the first semantic token: semantic code `i` is token `semantic_token_offset + i`.
    semantic_vocab_size (`int`, *optional*, defaults to 32768):
        Number of semantic codes. Each semantic token stands for one acoustic latent frame.

    Example:

    ```python
    >>> from transformers import YuE2Config, YuE2ForConditionalGeneration

    >>> # Initializing a YuE2-3B style configuration
    >>> configuration = YuE2Config()

    >>> # Initializing a model (with random weights) from the configuration
    >>> model = YuE2ForConditionalGeneration(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```
    """

    model_type = "yue2"
    # the plan of the layers of the acoustic latents: the layers of the tokens follow that of the text config
    base_model_tp_plan = {
        "latent_layers.*.self_attn.q_proj": "colwise",
        "latent_layers.*.self_attn.k_proj": "colwise",
        "latent_layers.*.self_attn.v_proj": "colwise",
        "latent_layers.*.self_attn.q_norm": "replicated_with_grad_allreduce",
        "latent_layers.*.self_attn.k_norm": "replicated_with_grad_allreduce",
        "latent_layers.*.self_attn.o_proj": "rowwise",
        "latent_layers.*.mlp.gate_proj": "colwise",
        "latent_layers.*.mlp.up_proj": "colwise",
        "latent_layers.*.mlp.down_proj": "rowwise",
    }
    sub_configs_defaults = {
        "text_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="qwen3",
            init_kwargs={
                "vocab_size": 184704,
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "max_position_embeddings": 24576,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
            },
        ),
        "head_config": YuE2HeadConfig,
    }

    text_config: dict | PreTrainedConfig | None = None
    head_config: dict | PreTrainedConfig | None = None
    music_score_start_token_id: int = 151847
    music_score_end_token_id: int = 151848
    semantic_start_token_id: int = 151851
    semantic_end_token_id: int = 151852
    semantic_token_offset: int = 151853
    semantic_vocab_size: int = positive_int_field(default=32768)
    pad_token_id: int | None = 151643
    bos_token_id: int | None = 151643
    eos_token_id: int | list[int] | None = 151852

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.vocab_size = self.text_config.vocab_size
        self.tie_word_embeddings = self.text_config.tie_word_embeddings

    def validate_architecture(self):
        if self.head_config.hidden_size != self.text_config.hidden_size:
            raise ValueError(
                f"`head_config.hidden_size` ({self.head_config.hidden_size}) must match `text_config.hidden_size` "
                f"({self.text_config.hidden_size})."
            )
        if self.head_config.hidden_act != self.text_config.hidden_act:
            raise ValueError(
                f"`head_config.hidden_act` ({self.head_config.hidden_act}) must match `text_config.hidden_act` "
                f"({self.text_config.hidden_act})."
            )
        if self.semantic_token_offset + self.semantic_vocab_size > self.text_config.vocab_size:
            raise ValueError(
                f"The semantic tokens (`semantic_token_offset` {self.semantic_token_offset} + `semantic_vocab_size` "
                f"{self.semantic_vocab_size}) must fit in the vocabulary (`text_config.vocab_size` "
                f"{self.text_config.vocab_size})."
            )


__all__ = ["YuE2Config", "YuE2HeadConfig"]
