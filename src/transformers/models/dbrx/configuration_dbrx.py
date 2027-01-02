# Copyright 2024 Databricks Mosaic Research and The HuggingFace Inc. team. All rights reserved.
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
"""DBRX model configuration"""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import RopeParameters
from ...utils import auto_docstring, logging


logger = logging.get_logger(__name__)


# Kept for BC because the model had subconfigs holding attn/ffn module params
_ATTN_FIELDS = ("attn_pdrop", "clip_qkv", "kv_n_heads", "rope_theta")
_FFN_FIELDS = (
    "ffn_act_fn",
    "ffn_hidden_size",
    "moe_num_experts",
    "moe_top_k",
    "moe_jitter_eps",
    "moe_loss_weight",
    "moe_normalize_expert_weights",
)


@strict
@auto_docstring(
    custom_intro="This config is used to instantiate attention layers.",
    checkpoint="transformers-community/dbrx-instruct",
)
class DbrxConfig(PreTrainedConfig):
    r"""
    max_seq_len (`int`, *optional*, defaults to 2048):
        The maximum sequence length of the model.
    attn_pdrop (`float`, *optional*, defaults to 0.0):
        The dropout probability for the attention layers.
    clip_qkv (`float`, *optional*):
        If set, clip the queries, keys, and values in the attention layer to this value.
    kv_n_heads (`int`, *optional*, defaults to 1):
        For grouped_query_attention only, allow user to specify number of kv heads.
    ffn_act_fn (`dict`, *optional*, defaults to `None`):
        A dict specifying activation function for the FFN.
        The dict should have a key 'name' with the value being the name of the activation function along with
        any additional keyword arguments. If `None`, then set to `{"name": "silu"}`.
    ffn_hidden_size (`int`, *optional*, defaults to 3584):
        The hidden size of the feedforward network.
    moe_num_experts (`int`, *optional*, defaults to 4):
        The number of experts in the mixture of experts layer.
    moe_top_k (`int`, *optional*, defaults to 1):
        The number of experts to use in the mixture of experts layer.
    moe_jitter_eps (`float`, *optional*, defaults to `None`):
        If not `None`, the jitter epsilon for the mixture of experts layer.
    moe_loss_weight (`float`, *optional*, defaults to 0.01):
        The loss weight for the mixture of experts layer.
    moe_normalize_expert_weights (`float`, *optional*, defaults to 1.0):
        The normalization factor for the expert weights.

    Example:
    ```python
    >>> from transformers import DbrxConfig, DbrxModel

    >>> # Initializing a Dbrx configuration
    >>> configuration = DbrxConfig(n_layers=2, d_model=256, n_heads=8, vocab_size=128)

    >>> # Initializing a model (with random weights) from the configuration
    >>> model = DbrxModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```
    """

    model_type = "dbrx"
    default_theta = 10000.0
    attribute_map = {
        "num_attention_heads": "n_heads",
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layers",
        "max_position_embeddings": "max_seq_len",
    }

    d_model: int | None = 2048
    n_heads: int | None = 16
    n_layers: int | None = 24
    max_seq_len: int | None = 2048
    vocab_size: int = 32000
    resid_pdrop: float | None = 0.0
    emb_pdrop: float | None = 0.0
    attn_pdrop: float | int = 0.0
    clip_qkv: int | float | None = None
    kv_n_heads: int = 1
    ffn_act_fn: dict | None = None
    ffn_hidden_size: int = 3584
    moe_num_experts: int = 4
    moe_top_k: int = 1
    moe_jitter_eps: float | int | None = None
    moe_loss_weight: float = 0.01
    moe_normalize_expert_weights: float | None = 1.0
    use_cache: bool = True
    initializer_range: float = 0.02
    output_router_logits: bool | None = False
    rope_parameters: RopeParameters | dict | None = None
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if self.ffn_act_fn is None:
            self.ffn_act_fn = {"name": "silu"}

        # Legacy nested configs in old checkpoints: flatten them. `rope_theta` used to live in
        # `attn_config`; hand it to the standard rope conversion in the base class via `kwargs`.
        self._flatten_subconfig(kwargs.pop("attn_config", None), _ATTN_FIELDS)
        self._flatten_subconfig(kwargs.pop("ffn_config", None), _FFN_FIELDS)

        # Attribute map can't be because some repo have mismatching `num_key_value_heads` saved
        self.num_key_value_heads = self.kv_n_heads
        super().__post_init__(**kwargs)

    def _flatten_subconfig(self, value, fields):
        if value is not None:
            value = dict(value.to_dict() if hasattr(value, "to_dict") else value)
            for key in fields:
                if key in value:
                    setattr(self, key, value[key])

    @property
    def attn_config(self):
        logger.warning_once(
            "`self.attn_config` is deprecated and will be removed in v5.30. Its fields are now flat attributes of `DbrxConfig`."
        )
        return PreTrainedConfig(**{key: getattr(self, key) for key in _ATTN_FIELDS})

    @attn_config.setter
    def attn_config(self, value):
        raise ValueError(
            "`self.attn_config` is deprecated and will be removed in v5.30. Set the value as flat attribute in `DbrxConfig`."
        )

    @property
    def ffn_config(self):
        logger.warning_once(
            "`self.ffn_config` is deprecated and will be removed in v5.30. Its fields are now flat attributes of `DbrxConfig`."
        )
        return PreTrainedConfig(**{key: getattr(self, key) for key in _FFN_FIELDS})

    @ffn_config.setter
    def ffn_config(self, value):
        raise ValueError(
            "`self.ffn_config` is deprecated and will be removed in v5.30. Set the value as flat attribute in `DbrxConfig`."
        )

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.tie_word_embeddings:
            raise ValueError("tie_word_embeddings is not supported for DBRX models.")


__all__ = ["DbrxConfig"]
