# Copyright 2026 the HuggingFace Team. All rights reserved.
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

from ...modeling_rope_utils import RotaryEmbeddingConfigMixin
from ...utils import auto_docstring
from ..glm4_moe.configuration_glm4_moe import Glm4MoeConfig


@auto_docstring(checkpoint="inclusionAI/Ling-mini-2.0")
@strict(accept_kwargs=True)
class BailingMoeConfig(Glm4MoeConfig):
    r"""
    n_group (`int`, *optional*, defaults to 8):
        Number of groups for routed experts.
    first_k_dense_replace (`int`, *optional*, defaults to 1):
        Number of dense layers in shallow layers(embed->dense->moe->moe...->lm_head).
                                                        \--k dense layers--/
    num_mtp_layers (`int`, *optional*, defaults to 0):
        Number of Multi-Token Prediction (MTP) modules available to append after the base transformer model. The
        MTP layers of the base checkpoints are not loaded.

    Example:

    ```python
    >>> from transformers import AutoModelForCausalLM, BailingMoeConfig

    >>> # Initializing a Ling-mini-2.0 style configuration
    >>> configuration = BailingMoeConfig()

    >>> # Initializing a model (which uses the GLM-4-MoE implementation) from that configuration
    >>> model = AutoModelForCausalLM.from_config(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "bailing_moe"
    attribute_map = {
        "num_local_experts": "n_routed_experts",
        "num_mtp_layers": "num_nextn_predict_layers",
        # Names used by the original `inclusionAI` configs
        "num_experts": "n_routed_experts",
        "num_shared_experts": "n_shared_experts",
        "use_qkv_bias": "attention_bias",
    }
    default_theta = 600_000.0

    vocab_size: int = 157184
    hidden_size: int = 2048
    intermediate_size: int = 5120
    num_hidden_layers: int = 20
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    moe_intermediate_size: int = 512
    n_routed_experts: int = 256
    routed_scaling_factor: float = 2.5
    n_group: int = 8
    topk_group: int = 4
    use_qk_norm: bool = True
    num_mtp_layers: int = 0
    pad_token_id: int | None = 156892
    eos_token_id: int | list[int] | None = 156895

    def convert_rope_params_to_dict(self, **kwargs):
        # The 1T checkpoints give the rotary width in channels instead of as a fraction of the head
        if (rotary_dim := kwargs.pop("rotary_dim", None)) is not None:
            kwargs["partial_rotary_factor"] = rotary_dim / self.head_dim
        return RotaryEmbeddingConfigMixin.convert_rope_params_to_dict(self, **kwargs)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if "BailingMoeForCausalLM" in (self.architectures or []):
            raise ValueError(
                "Ling 1.x (`BailingMoeForCausalLM`) checkpoints use softmax routing, which is not supported. "
                "Load them with `trust_remote_code=True`."
            )
        if hasattr(self, "moba_topk"):
            raise ValueError(
                "Checkpoints using MoBA sparse attention are not supported. Load them with `trust_remote_code=True`."
            )


__all__ = ["BailingMoeConfig"]
