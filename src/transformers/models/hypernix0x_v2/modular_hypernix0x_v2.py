# Copyright 2026 The HyperNix Authors and The HuggingFace Inc. team. All rights reserved.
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
"""HyperNix0xV2: a GQA decoder whose odd layers attend to a sliding window, as Ministral."""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import RopeParameters
from ...utils import auto_docstring
from ..ministral.modeling_ministral import (
    MinistralAttention,
    MinistralDecoderLayer,
    MinistralForCausalLM,
    MinistralForQuestionAnswering,
    MinistralForSequenceClassification,
    MinistralForTokenClassification,
    MinistralMLP,
    MinistralModel,
    MinistralPreTrainedModel,
    MinistralRMSNorm,
    MinistralRotaryEmbedding,
)


@auto_docstring(checkpoint="hypernix/hypernix0x-v2-33m")
@strict
class HyperNix0xV2Config(PreTrainedConfig):
    r"""
    sliding_window (`int`, *optional*, defaults to 4096):
        How many tokens back a sliding-window layer sees, the token itself included. `None` makes every layer
        attend to the whole context.
    layer_types (`list[str]`, *optional*):
        `"full_attention"` or `"sliding_attention"` for each layer. Defaults to full attention on even layers and
        the sliding window on odd ones, as HyperNix0xV2 is trained.

    Example:

    ```python
    >>> from transformers import HyperNix0xV2Config, HyperNix0xV2Model

    >>> # A configuration with the defaults HyperNix's Brewer uses
    >>> configuration = HyperNix0xV2Config()

    >>> # A randomly initialised model from it
    >>> model = HyperNix0xV2Model(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "hypernix0x_v2"
    keys_to_ignore_at_inference = ["cache"]
    default_theta = 500_000.0
    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    vocab_size: int = 32000
    hidden_size: int = 1024
    intermediate_size: int = 2816
    num_hidden_layers: int = 9
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 20482
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = True
    rope_parameters: RopeParameters | dict | None = None
    sliding_window: int | None = 4096
    attention_dropout: float | int = 0.0
    layer_types: list[str] | None = None

    def __post_init__(self, **kwargs):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention" if self.sliding_window is not None and i % 2 == 1 else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        super().__post_init__(**kwargs)


class HyperNix0xV2MLP(MinistralMLP):
    pass


class HyperNix0xV2Attention(MinistralAttention):
    pass


class HyperNix0xV2RMSNorm(MinistralRMSNorm):
    pass


class HyperNix0xV2DecoderLayer(MinistralDecoderLayer):
    pass


class HyperNix0xV2PreTrainedModel(MinistralPreTrainedModel):
    pass


class HyperNix0xV2RotaryEmbedding(MinistralRotaryEmbedding):
    pass


class HyperNix0xV2Model(MinistralModel):
    pass


class HyperNix0xV2ForCausalLM(MinistralForCausalLM):
    pass


class HyperNix0xV2ForSequenceClassification(MinistralForSequenceClassification):
    pass


class HyperNix0xV2ForTokenClassification(MinistralForTokenClassification):
    pass


class HyperNix0xV2ForQuestionAnswering(MinistralForQuestionAnswering):
    pass


__all__ = [
    "HyperNix0xV2Config",
    "HyperNix0xV2PreTrainedModel",
    "HyperNix0xV2Model",
    "HyperNix0xV2ForCausalLM",
    "HyperNix0xV2ForSequenceClassification",
    "HyperNix0xV2ForTokenClassification",
    "HyperNix0xV2ForQuestionAnswering",
]
