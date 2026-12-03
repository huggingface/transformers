# Copyright 2026 Microsoft Research and The HuggingFace Inc. team. All rights reserved.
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
"""BEiT-3 model configuration"""

from huggingface_hub.dataclasses import strict

from ...backbone_utils import BackboneConfigMixin
from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


@auto_docstring(checkpoint="omkar334/beit3-base-patch16-224")
@strict
class Beit3Config(BackboneConfigMixin, PreTrainedConfig):
    r"""
    max_position_embeddings (`int`, *optional*, defaults to 1022):
        The maximum number of text tokens the model can be used with. The original checkpoints have 1024 text
        position embeddings of which the first two are never used (fairseq convention), they are dropped on conversion.
    mask_token_id (`int`, *optional*, defaults to 64001):
        Id of the `[MASK]` token, appended to the generated tokens to predict the next one when generating captions.
    reshape_hidden_states (`bool`, *optional*, defaults to `True`):
        Whether to reshape the patch tokens of the feature maps of [`Beit3Backbone`] to `(batch_size, hidden_size, height,
        width)`.
    use_final_layernorm (`bool`, *optional*, defaults to `True`):
        Whether to apply a final (multiway) layer norm on the encoder output. The pretrained and the
        retrieval / visual reasoning checkpoints use it, the image classification and VQA checkpoints do not.

    Example:

    ```python
    >>> from transformers import Beit3Config, Beit3Model

    >>> # Initializing a BEiT-3 base style configuration
    >>> configuration = Beit3Config()

    >>> # Initializing a model (with random weights) from the configuration
    >>> model = Beit3Model(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "beit3"

    vocab_size: int = 64010
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    hidden_dropout_prob: float | int = 0.0
    attention_dropout: float | int = 0.0
    image_size: int | list[int] | tuple[int, int] = 224
    patch_size: int | list[int] | tuple[int, int] = 16
    num_channels: int = 3
    max_position_embeddings: int = 1022
    use_final_layernorm: bool = True
    initializer_range: float = 0.02
    pad_token_id: int | None = 1
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 2
    mask_token_id: int | None = 64001
    reshape_hidden_states: bool = True
    _out_features: list[str] | None = None
    _out_indices: list[int] | None = None

    def __post_init__(self, **kwargs):
        # backbone attributes
        self.stage_names = ["stem"] + [f"stage{idx}" for idx in range(1, self.num_hidden_layers + 1)]
        self.set_output_features_output_indices(
            out_indices=kwargs.pop("out_indices", None), out_features=kwargs.pop("out_features", None)
        )
        super().__post_init__(**kwargs)


__all__ = ["Beit3Config"]
