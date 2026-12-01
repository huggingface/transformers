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
"""MASA model configuration"""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...utils import auto_docstring
from ..auto.configuration_auto import AutoConfig


@auto_docstring(checkpoint="dereksiyuanli/masa")
@strict
class MasaConfig(PreTrainedConfig):
    r"""
    backbone_config (`dict` or `PreTrainedConfig`, *optional*):
        Configuration of the backbone producing four feature maps. Defaults to a Caffe-style ResNet-50 (the stride
        of the downsampling bottlenecks sits on the first 1x1 convolution).
    fpn_out_channels (`int`, *optional*, defaults to 256):
        Number of channels of every feature map produced by the feature pyramid and the deformable fusion blocks.
    num_fpn_outputs (`int`, *optional*, defaults to 5):
        Number of feature pyramid levels. Levels beyond the number of backbone stages are obtained with a stride-2
        subsampling of the last level.
    num_deform_fusion_blocks (`int`, *optional*, defaults to 3):
        Number of modulated deformable fusion blocks stacked on top of the feature pyramid.
    deform_fusion_num_groups (`int`, *optional*, defaults to 16):
        Number of groups of the group normalization inside the deformable fusion blocks.
    fix_upsample (`bool`, *optional*, defaults to `False`):
        Whether the deformable fusion blocks upsample the lower resolution level *before* applying the deformable
        convolution. The original implementation (and hence the released checkpoints) does it after, which together
        with unchecked offset shapes in mmcv gives results that differ from this "fixed" order.
    roi_output_size (`int`, *optional*, defaults to 7):
        Spatial size of the RoI-aligned features fed to the tracking embedding head.
    roi_feature_strides (`list[int]`, *optional*, defaults to `[4, 8, 16, 32]`):
        Strides of the feature pyramid levels used for RoI feature extraction.
    roi_finest_scale (`int`, *optional*, defaults to 56):
        Box scale below which a box is assigned to the finest pyramid level.
    embed_num_convs (`int`, *optional*, defaults to 4):
        Number of convolutions of the embedding head.
    embed_num_groups (`int`, *optional*, defaults to 32):
        Number of groups of the group normalization inside the embedding head.
    embed_fc_hidden_size (`int`, *optional*, defaults to 1024):
        Hidden size of the fully connected layer of the embedding head.
    embed_dim (`int`, *optional*, defaults to 256):
        Dimension of the instance embeddings.

    Example:
    ```python
    >>> from transformers import MasaConfig, MasaForObjectTracking

    >>> configuration = MasaConfig()
    >>> model = MasaForObjectTracking(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "masa"
    sub_configs_defaults = {
        "backbone_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="resnet",
            init_kwargs={
                "out_features": ["stage1", "stage2", "stage3", "stage4"],
                "downsample_in_bottleneck": True,
            },
        ),
    }

    backbone_config: dict | PreTrainedConfig | None = None
    fpn_out_channels: int = 256
    num_fpn_outputs: int = 5
    num_deform_fusion_blocks: int = 3
    deform_fusion_num_groups: int = 16
    fix_upsample: bool = False
    roi_output_size: int = 7
    roi_feature_strides: list[int] | tuple[int, ...] = (4, 8, 16, 32)
    roi_finest_scale: int = 56
    embed_num_convs: int = 4
    embed_num_groups: int = 32
    embed_fc_hidden_size: int = 1024
    embed_dim: int = 256


__all__ = ["MasaConfig"]
