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
"""Co-DETR model configuration"""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...utils import auto_docstring
from ..auto import AutoConfig


@auto_docstring(checkpoint="zongzhuofan/co-detr-vit-large-coco")
@strict
class CoDetrViTConfig(PreTrainedConfig):
    r"""
    intermediate_size (`int`, *optional*, defaults to 2730):
        Hidden dimension of the SwiGLU feed-forward network of each block.
    out_layer_norm_eps (`float`, *optional*, defaults to 1e-5):
        Epsilon of the layer norm applied to the output of the last block.
    pretrain_image_size (`int`, *optional*, defaults to 512):
        Resolution used to pretrain the absolute position embeddings. They are bicubically resized to the number of
        patches of the input image at run time.
    window_size (`int`, *optional*, defaults to 24):
        Size of the (non-overlapping) windows used by the window attention blocks.
    window_block_indices (`list[int]`, *optional*):
        Indices of the blocks that use window attention. All other blocks use global attention. Defaults to every
        block except `3, 7, 11, ...` (one global block out of four).
    rope_pretrain_seq_len (`int`, *optional*, defaults to 16):
        Side length (in patches) of the grid the rotary position embeddings were pretrained on. Positions are
        rescaled to this grid for other resolutions.
    rope_theta (`float`, *optional*, defaults to 10000.0):
        Base of the rotary position embeddings.

    Example:

    ```python
    >>> from transformers import CoDetrViTConfig

    >>> # Initializing a Co-DETR ViT-L (EVA-02 style) backbone configuration
    >>> configuration = CoDetrViTConfig()
    ```"""

    model_type = "co_detr_vit"

    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    intermediate_size: int = 2730
    layer_norm_eps: float = 1e-6
    out_layer_norm_eps: float = 1e-5
    patch_size: int | list[int] | tuple[int, int] = 16
    num_channels: int = 3
    pretrain_image_size: int = 512
    window_size: int = 24
    window_block_indices: list[int] | tuple[int, ...] | None = None
    rope_pretrain_seq_len: int = 16
    rope_theta: float = 10000.0
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        if self.window_block_indices is None:
            self.window_block_indices = [i for i in range(self.num_hidden_layers) if i % 4 != 3]
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="zongzhuofan/co-detr-vit-large-coco")
@strict
class CoDetrConfig(PreTrainedConfig):
    r"""
    hidden_size (`int`, *optional*, defaults to 256):
        Dimension of the transformer layers and of the feature pyramid.
    num_queries (`int`, *optional*, defaults to 1500):
        Number of object queries (selected from the encoder output, "two-stage" with mixed query selection).
    num_feature_levels (`int`, *optional*, defaults to 5):
        Number of feature pyramid levels (strides 4, 8, 16, 32, 64) fed to the transformer.
    encoder_n_points (`int`, *optional*, defaults to 4):
        Number of sampled keys per level and head in the deformable attention of the encoder.
    decoder_n_points (`int`, *optional*, defaults to 4):
        Number of sampled keys per level and head in the deformable attention of the decoder.
    positional_encoding_temperature (`int`, *optional*, defaults to 20):
        Temperature of the sine positional encoding added to the feature pyramid levels.
    neck_layer_norm_eps (`float`, *optional*, defaults to 1e-6):
        Epsilon of the channels-first layer norms of the simple feature pyramid.
    disable_custom_kernels (`bool`, *optional*, defaults to `True`):
        Disable the use of custom CUDA kernels for the multi-scale deformable attention.

    Example:

    ```python
    >>> from transformers import CoDetrConfig, CoDetrForObjectDetection

    >>> # Initializing a Co-DETR (ViT-L, COCO) style configuration
    >>> configuration = CoDetrConfig()

    >>> # Initializing a model (with random weights) from the configuration
    >>> model = CoDetrForObjectDetection(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "co_detr"
    sub_configs_defaults = {
        "backbone_config": SubConfigSpec(config_class=AutoConfig, model_type="co_detr_vit", init_kwargs={}),
    }
    attribute_map = {
        # the deformable attention / encoder / decoder layers shared with Deformable DETR read `config.d_model`
        "d_model": "hidden_size",
        "num_attention_heads": "encoder_attention_heads",
    }

    backbone_config: dict | PreTrainedConfig | None = None
    hidden_size: int = 256
    num_queries: int = 1500
    num_feature_levels: int = 5
    encoder_layers: int = 6
    encoder_ffn_dim: int = 2048
    encoder_attention_heads: int = 8
    encoder_n_points: int = 4
    decoder_layers: int = 6
    decoder_ffn_dim: int = 2048
    decoder_attention_heads: int = 8
    decoder_n_points: int = 4
    activation_function: str = "relu"
    dropout: float | int = 0.0
    attention_dropout: float | int = 0.0
    activation_dropout: float | int = 0.0
    positional_encoding_temperature: int = 20
    neck_layer_norm_eps: float = 1e-6
    init_std: float = 0.02
    disable_custom_kernels: bool = True
    is_encoder_decoder: bool = True


__all__ = ["CoDetrConfig", "CoDetrViTConfig"]
