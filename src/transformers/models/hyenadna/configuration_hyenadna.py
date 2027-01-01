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
"""HyenaDNA model configuration"""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


@auto_docstring(checkpoint="LongSafari/hyenadna-tiny-1k-seqlen-hf")
@strict
class HyenaDNAConfig(PreTrainedConfig):
    r"""
    short_filter_order (`int`, *optional*, defaults to 3):
        Kernel size of the depthwise short convolution applied to the input projection.
    filter_order (`int`, *optional*, defaults to 64):
        Width of the MLP that generates the implicit long convolution filters.
    filter_emb_dim (`int`, *optional*, defaults to 5):
        Size of the positional encoding fed to the filter MLP: one time channel plus `(filter_emb_dim - 1) // 2`
        sine and cosine bands. Must be odd and at least 3.
    filter_num_inner_layers (`int`, *optional*, defaults to 2):
        Number of hidden `filter_order` x `filter_order` layers in the filter MLP.
    activation_freq (`float`, *optional*, defaults to 10.0):
        Initial frequency of the sine activations of the filter MLP.
    embed_dropout (`float`, *optional*, defaults to 0.1):
        Dropout probability applied to the token embeddings.
    hyena_dropout (`float`, *optional*, defaults to 0.0):
        Dropout probability applied to the gated inputs of each long convolution.
    pad_vocab_size_multiple (`int`, *optional*, defaults to 8):
        The vocabulary size is rounded up to a multiple of this value.

    Example:

    ```python
    >>> from transformers import HyenaDNAModel, HyenaDNAConfig

    >>> # Initializing a HyenaDNA tiny style configuration
    >>> configuration = HyenaDNAConfig()

    >>> # Initializing a model from the HyenaDNA tiny style configuration
    >>> model = HyenaDNAModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "hyenadna"
    # Names used by the configs of the released checkpoints
    attribute_map = {
        "d_model": "hidden_size",
        "d_inner": "intermediate_size",
        "n_layer": "num_hidden_layers",
        "max_seq_len": "max_position_embeddings",
        "emb_dim": "filter_emb_dim",
        "num_inner_mlps": "filter_num_inner_layers",
        "layer_norm_epsilon": "layer_norm_eps",
    }

    vocab_size: int = 12
    hidden_size: int = 128
    intermediate_size: int | None = None
    hidden_act: str = "gelu_pytorch_tanh"
    num_hidden_layers: int = 2
    max_position_embeddings: int = 1026
    short_filter_order: int = 3
    filter_order: int = 64
    filter_emb_dim: int = 5
    filter_num_inner_layers: int = 2
    activation_freq: int | float = 10.0
    embed_dropout: float = 0.1
    hyena_dropout: float = 0.0
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    pad_vocab_size_multiple: int = 8
    pad_token_id: int | None = 4
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size
        # The embedding and LM head are padded to a multiple of `pad_vocab_size_multiple` rows
        self.vocab_size = -(-self.vocab_size // self.pad_vocab_size_multiple) * self.pad_vocab_size_multiple
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.filter_emb_dim % 2 == 0 or self.filter_emb_dim < 3:
            raise ValueError(
                f"`filter_emb_dim` must be odd and at least 3 (time, sine and cosine), got {self.filter_emb_dim}."
            )


__all__ = ["HyenaDNAConfig"]
