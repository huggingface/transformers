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
"""Compact Convolutional Transformer configuration."""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


@auto_docstring(checkpoint="rishabbala/cct_14_7x2_224")
@strict
class CctConfig(PreTrainedConfig):
    r"""
    The linked checkpoint describes the CCT-14 architecture. Original and remote-code CCT checkpoints need weight
    conversion before loading with the native classes; see the conversion instructions in the CCT model documentation.

    num_conv_layers (`int`, *optional*, defaults to 2):
        Number of convolution, ReLU and max-pooling stages in the tokenizer.
    conv_hidden_size (`int`, *optional*, defaults to 64):
        Number of channels in intermediate tokenizer stages. The last stage outputs `hidden_size` channels.
    conv_kernel_size (`int`, *optional*, defaults to 7):
        Kernel size of each tokenizer convolution.
    conv_stride (`int`, *optional*, defaults to 2):
        Stride of each tokenizer convolution.
    conv_padding (`int`, *optional*, defaults to 3):
        Padding of each tokenizer convolution.
    pooling_kernel_size (`int`, *optional*, defaults to 3):
        Kernel size of each tokenizer max-pooling operation.
    pooling_stride (`int`, *optional*, defaults to 2):
        Stride of each tokenizer max-pooling operation.
    pooling_padding (`int`, *optional*, defaults to 1):
        Padding of each tokenizer max-pooling operation.
    positional_embedding (`str`, *optional*, defaults to `"learnable"`):
        Position embeddings to use: `"learnable"`, fixed `"sine"`, or `"none"`.

    Example:

    ```python
    >>> from transformers import CctConfig, CctModel

    >>> config = CctConfig()
    >>> model = CctModel(config)
    ```
    """

    model_type = "cct"

    image_size: int | list[int] | tuple[int, int] = 224
    num_channels: int = 3
    hidden_size: int = 384
    num_hidden_layers: int = 14
    num_attention_heads: int = 6
    intermediate_size: int = 1152
    hidden_act: str = "gelu"
    hidden_dropout_prob: float | int = 0.0
    attention_probs_dropout_prob: float | int = 0.1
    drop_path_rate: float = 0.1
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    qkv_bias: bool = False
    num_conv_layers: int = 2
    conv_hidden_size: int = 64
    conv_kernel_size: int = 7
    conv_stride: int = 2
    conv_padding: int = 3
    pooling_kernel_size: int = 3
    pooling_stride: int = 2
    pooling_padding: int = 1
    positional_embedding: str = "learnable"

    def __post_init__(self, **kwargs):
        if self.positional_embedding not in ("learnable", "sine", "none"):
            raise ValueError("positional_embedding must be 'learnable', 'sine', or 'none'.")
        if self.num_conv_layers < 1 or self.num_hidden_layers < 1:
            raise ValueError("num_conv_layers and num_hidden_layers must be positive.")
        if not 0 <= self.drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1).")
        super().__post_init__(**kwargs)


__all__ = ["CctConfig"]
