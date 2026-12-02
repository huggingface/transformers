# Copyright 2026 The HuggingFace Inc. team.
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
"""Configuration for the RWKV-7S EAGLE-3 draft model."""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


@auto_docstring
@strict
class Rwkv7sEagle3Config(PreTrainedConfig):
    """
    draft_vocab_size (`int`, *optional*, defaults to 16384):
        Size of the draft vocabulary. Defaults to the target vocabulary size when set to `None`.
    context_length (`int`, *optional*, defaults to 65536):
        Maximum number of tokens stored per sequence in the ROSA cache.
    target_hidden_size (`int`, *optional*):
        Width of each auxiliary target state. Defaults to `hidden_size`.
    head_size (`int`, *optional*, defaults to 64):
        Size of one RWKV recurrent head.
    layer_norm_epsilon (`float`, *optional*, defaults to 1e-5):
        Epsilon for layer normalization.
    group_norm_epsilon (`float`, *optional*, defaults to 64e-5):
        Epsilon for TimeMix group normalization.
    wkv_mode (`str`, *optional*, defaults to `"fp32io16"`):
        Recurrent state precision during inference, either `"fp32io16"` or `"fp16"`.
    decay_low_rank_dim (`int`, *optional*):
        Rank of the TimeMix decay projection.
    a_low_rank_dim (`int`, *optional*):
        Rank of the TimeMix in-context learning rate projection.
    v_low_rank_dim (`int`, *optional*):
        Rank of the TimeMix value mixing projection.
    gate_low_rank_dim (`int`, *optional*):
        Rank of the TimeMix output gate projection.
    deep_embed_dim (`int`, *optional*, defaults to 16):
        Rank of the token-dependent DeepEmbed projection.
    rosa_dim (`int`, *optional*, defaults to 128):
        Width of the ROSA embeddings.
    target_num_hidden_layers (`int`, *optional*, defaults to 32):
        Number of layers in the target model.
    eagle_aux_hidden_state_layer_ids (`list[int]`, *optional*):
        Zero-indexed target layers used by the draft model, in concatenation order.
    num_speculative_tokens (`int`, *optional*, defaults to 3):
        Number of draft steps used by default for distillation.
    """

    model_type = "rwkv7s_eagle3"
    attribute_map = {"max_position_embeddings": "context_length"}

    vocab_size: int = 65536
    draft_vocab_size: int | None = 16384
    context_length: int = 65536
    hidden_size: int = 4096
    target_hidden_size: int | None = None
    num_hidden_layers: int = 1
    intermediate_size: int | None = None
    head_size: int = 64
    num_attention_heads: int | None = None
    layer_norm_epsilon: float = 1e-5
    group_norm_epsilon: float = 64e-5
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 65531
    pad_token_id: int | None = 0
    tie_word_embeddings: bool = False
    use_cache: bool = True
    wkv_mode: str = "fp32io16"
    decay_low_rank_dim: int | None = None
    a_low_rank_dim: int | None = None
    v_low_rank_dim: int | None = None
    gate_low_rank_dim: int | None = None
    deep_embed_dim: int = 16
    rosa_dim: int = 128
    target_num_hidden_layers: int = 32
    eagle_aux_hidden_state_layer_ids: list[int] | None = None
    num_speculative_tokens: int = 3

    def __post_init__(self, **kwargs):
        if self.draft_vocab_size is None:
            self.draft_vocab_size = self.vocab_size
        if not 1 <= self.draft_vocab_size <= self.vocab_size:
            raise ValueError("`draft_vocab_size` must be between 1 and `vocab_size`.")
        if self.target_hidden_size is None:
            self.target_hidden_size = self.hidden_size
        if self.intermediate_size is None:
            self.intermediate_size = max(64, self.hidden_size // 2)
        if self.head_size not in (64, 128, 256) or self.hidden_size % self.head_size:
            raise ValueError("`head_size` must be 64, 128, or 256 and divide `hidden_size`.")
        self.num_attention_heads = self.hidden_size // self.head_size
        if self.wkv_mode not in ("fp32io16", "fp16"):
            raise ValueError('`wkv_mode` must be "fp32io16" or "fp16".')

        decay_rank = max(32, int(round((2.5 * self.hidden_size**0.5) / 32) * 32))
        value_rank = max(32, int(round((1.7 * self.hidden_size**0.5) / 32) * 32))
        gate_rank = max(32, int(round((5.0 * self.hidden_size**0.5) / 32) * 32))
        if self.decay_low_rank_dim is None:
            self.decay_low_rank_dim = decay_rank
        if self.a_low_rank_dim is None:
            self.a_low_rank_dim = decay_rank
        if self.v_low_rank_dim is None:
            self.v_low_rank_dim = value_rank
        if self.gate_low_rank_dim is None:
            self.gate_low_rank_dim = gate_rank

        layers = self.target_num_hidden_layers
        if self.eagle_aux_hidden_state_layer_ids is None:
            self.eagle_aux_hidden_state_layer_ids = (
                [layers // 3, (2 * layers) // 3, layers - 1]
                if layers >= 6
                else list(dict.fromkeys((0, layers // 2, max(layers - 1, 0))))
            )
        if not self.eagle_aux_hidden_state_layer_ids or any(
            not 0 <= idx < layers for idx in self.eagle_aux_hidden_state_layer_ids
        ):
            raise ValueError("EAGLE-3 auxiliary layer IDs must be within the target decoder layer range.")
        super().__post_init__(**kwargs)


__all__ = ["Rwkv7sEagle3Config"]
