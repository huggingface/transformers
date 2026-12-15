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

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import RopeParameters
from ...utils import auto_docstring


@auto_docstring(checkpoint="hazyresearch/based-360m")
@strict
class BasedConfig(PreTrainedConfig):
    r"""
    feature_dim (`int`, *optional*, defaults to 16):
        Per-head dimension of the queries and keys before the second-order Taylor expansion.
    conv_kernel_size (`int`, *optional*, defaults to 3):
        Width of the depthwise causal convolution.
    conv_hidden_size (`int`, *optional*):
        Number of convolution channels. Defaults to twice the hidden size.

    Example:

    ```python
    >>> from transformers import BasedConfig, BasedModel
    >>> config = BasedConfig()
    >>> model = BasedModel(config)
    ```
    """

    model_type = "based"

    vocab_size: int = 50257
    hidden_size: int = 1024
    intermediate_size: int = 2048
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 2048
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = 50256
    eos_token_id: int | list[int] | None = 50256
    tie_word_embeddings: bool = True
    rope_parameters: RopeParameters | dict | None = None
    attention_dropout: float = 0.0
    sliding_window: int = 65
    feature_dim: int = 16
    conv_kernel_size: int = 3
    conv_hidden_size: int | None = None
    layer_types: list[str] | None = None

    def __post_init__(self, **kwargs):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.conv_hidden_size is None:
            self.conv_hidden_size = 2 * self.hidden_size
        if self.layer_types is None:
            # The 360M checkpoint ends with two convolution layers.
            self.layer_types = ["conv"] * self.num_hidden_layers
            for idx in range(1, self.num_hidden_layers - 1, 5):
                self.layer_types[idx : idx + 2] = ["linear_attention", "sliding_attention"]
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if not set(self.layer_types) <= {"conv", "linear_attention", "sliding_attention"}:
            raise ValueError("BASED supports only conv, linear_attention and sliding_attention layers.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads.")


__all__ = ["BasedConfig"]
