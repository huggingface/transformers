# Copyright 2026 Microsoft Research and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Magma model."""

import torch
from torch import nn

from ...activations import ACT2FN
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...modeling_outputs import BaseModelOutputWithPooling
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.deprecation import deprecate_kwarg  # noqa: F401 -- used by the inherited `forward`
from ...utils.generic import can_return_tuple, merge_with_config_defaults
from ...utils.output_capturing import select_hidden_states
from ..auto import AutoConfig
from ..llava_next.configuration_llava_next import LlavaNextConfig
from ..llava_next.modeling_llava_next import (
    LlavaNextForConditionalGeneration,
    LlavaNextModel,
    LlavaNextMultiModalProjector,
    LlavaNextPreTrainedModel,
)


class MagmaConfig(LlavaNextConfig):
    r"""
    This is the configuration class to store the configuration of a [`MagmaForConditionalGeneration`]. It is used to
    instantiate a Magma model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a configuration similar to that of the Magma-8B model, e.g.
    [microsoft/Magma-8B](https://huggingface.co/microsoft/Magma-8B).

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.

    Args:
        vision_config (`Union[AutoConfig, dict]`, *optional*, defaults to `ConvNextConfig`):
            The config object or dictionary of the vision backbone. Magma uses a ConvNeXt-XXLarge trunk taken from
            [laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg](https://huggingface.co/laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg).
        text_config (`Union[AutoConfig, dict]`, *optional*, defaults to `LlamaConfig`):
            The config object or dictionary of the text backbone.
        image_token_index (`int`, *optional*, defaults to 128257):
            The image token index to encode the image prompt.
        projector_hidden_act (`str`, *optional*, defaults to `"gelu"`):
            The activation function used by the multimodal projector.
        vision_feature_layer (`Union[int, list[int]]`, *optional*, defaults to -1):
            The index of the ConvNeXt stage whose feature map is fed to the projector. Magma uses the last stage,
            which the original implementation calls `clip_vis_dense`.
        vision_feature_select_strategy (`str`, *optional*, defaults to `"full"`):
            The feature selection strategy used to select the vision feature from the vision backbone. Magma's
            ConvNeXt trunk has no `CLS` token, so only `"full"` is meaningful here.
        multimodal_projector_bias (`bool`, *optional*, defaults to `True`):
            Whether to use bias in the multimodal projector.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether the model's input and output word embeddings should be tied.

    Example:

    ```python
    >>> from transformers import MagmaForConditionalGeneration, MagmaConfig

    >>> # Initializing a Magma style configuration
    >>> configuration = MagmaConfig()

    >>> # Initializing a model from the Magma-8B style configuration
    >>> model = MagmaForConditionalGeneration(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "magma"
    attribute_map = {"image_token_id": "image_token_index"}
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=AutoConfig, model_type="llama"),
        "vision_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="convnext",
            init_kwargs={
                "depths": [3, 4, 30, 3],
                "hidden_sizes": [384, 768, 1536, 3072],
                "image_size": 512,
            },
        ),
    }

    vision_config: dict | PreTrainedConfig | None = None
    text_config: dict | PreTrainedConfig | None = None
    image_token_index: int = 128257
    projector_hidden_act: str = "gelu"
    vision_feature_select_strategy: str = "full"
    vision_feature_layer: int | list[int] = -1
    multimodal_projector_bias: bool = True
    tie_word_embeddings: bool = False

    # Magma derives its crop grid from `max_num_crops` instead of a fixed list of resolutions, and the number of
    # image tokens depends on the grid chosen per image, so neither of llava_next's fields applies.
    image_grid_pinpoints = AttributeError()
    image_seq_length = AttributeError()

    def __post_init__(self, **kwargs):
        raise AttributeError("Magma needs no extra post-init step: it has no `image_grid_pinpoints` to default.")


class MagmaMultiModalProjector(LlavaNextMultiModalProjector):
    def __init__(self, config: MagmaConfig):
        nn.Module.__init__(self)
        num_feature_layers = 1 if isinstance(config.vision_feature_layer, int) else len(config.vision_feature_layer)
        # ConvNeXt reports its channel counts per stage, the last one being the trunk's output width.
        self.linear_1 = nn.Linear(
            config.vision_config.hidden_sizes[-1] * num_feature_layers,
            config.text_config.hidden_size,
            bias=config.multimodal_projector_bias,
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(
            config.text_config.hidden_size, config.text_config.hidden_size, bias=config.multimodal_projector_bias
        )


class MagmaPreTrainedModel(LlavaNextPreTrainedModel):
    pass


@auto_docstring(
    custom_intro="""
    The Magma model which consists of a ConvNeXt vision backbone and a language model without language modeling head.
    """
)
class MagmaModel(LlavaNextModel):
    def pack_image_features(self, image_features, image_sizes, vision_feature_select_strategy, image_newline=None):
        """
        Reassemble the per-crop feature maps of each image into a single feature grid and pack them into one tensor.

        Magma crops an image into a `(rows, cols)` grid, so the crops' feature maps tile back into one larger map.
        An `image_newline` vector is appended to the end of every row of that map, which tells the language model
        where each row ends once the grid is flattened.

        Args:
            image_features (`list[torch.Tensor]` of length num_images, each of shape `(num_crops, height, width, embed_dim)`):
                Projected feature map of every crop of every image.
            image_sizes (`torch.Tensor` of shape `(num_images, 2)`):
                The crop grid `(rows, cols)` each image was cut into.
            vision_feature_select_strategy (`str`):
                Unused: Magma's ConvNeXt trunk has no `CLS` token to drop.
            image_newline (`torch.Tensor` of shape `(embed_dim,)`, *optional*):
                The row separator vector, appended to the end of every row of the feature grid.
        Returns:
            image_features (`list[torch.Tensor]`), feature_lens (`torch.Tensor`)
        """
        new_image_features = []
        feature_lens = []
        for image_feature, image_size in zip(image_features, image_sizes):
            num_patch_height, num_patch_width = image_size.tolist() if torch.is_tensor(image_size) else image_size
            # (num_crops, height, width, embed_dim) -> (rows * height, cols * width, embed_dim)
            image_feature = image_feature.view(num_patch_height, num_patch_width, *image_feature.shape[1:])
            image_feature = image_feature.permute(0, 2, 1, 3, 4).flatten(2, 3).flatten(0, 1)
            if image_newline is not None:
                image_feature = torch.cat(
                    (
                        image_feature,
                        image_newline.to(image_feature.device, image_feature.dtype).expand(
                            image_feature.shape[0], 1, -1
                        ),
                    ),
                    dim=1,
                )
            feature_lens.append(image_feature.shape[0] * image_feature.shape[1])
            new_image_features.append(image_feature.flatten(0, 1))
        feature_lens = torch.tensor(feature_lens, dtype=torch.long, device=image_features[0].device)
        return new_image_features, feature_lens

    @merge_with_config_defaults
    @can_return_tuple
    @select_hidden_states("vision_feature_layer")
    @auto_docstring(
        custom_intro="Obtains image last hidden states from the vision tower and apply multimodal projection."
    )
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.Tensor,
        vision_feature_layer: int | list[int] | None = None,
        vision_feature_select_strategy: str | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.Tensor` of shape `(batch_size, num_crops, channels, height, width)`):
            The tensors corresponding to the input images.
        image_sizes (`torch.Tensor` of shape `(num_images, 2)`):
            The crop grid `(rows, cols)` each image was cut into.
        vision_feature_layer (`Union[int, list[int]]`, *optional*):
            The index of the ConvNeXt stage to take the feature map from. If multiple indices are provided, the
            feature maps of the corresponding stages are concatenated along the channel axis.
        vision_feature_select_strategy (`str`, *optional*):
            Unused: Magma's ConvNeXt trunk has no `CLS` token to drop.
        """
        image_num_patches = [
            int(num_patch_height * num_patch_width) for num_patch_height, num_patch_width in image_sizes.tolist()
        ]
        if pixel_values.dim() == 5:
            # stacked if input is (batch_size, num_crops, num_channels, height, width)
            _pixel_values_list = [pix_val[:num_patch] for pix_val, num_patch in zip(pixel_values, image_num_patches)]
            pixel_values = torch.cat(_pixel_values_list, dim=0)
        elif pixel_values.dim() != 4:
            # otherwise has to be stacked from list of (num_crops, num_channels, height, width)
            raise ValueError(f"pixel_values of shape {pixel_values.shape}, expect to be of 4 or 5 dimensions")

        image_outputs = self.vision_tower(pixel_values, return_dict=True, **kwargs)
        # ConvNeXt stages emit `(batch_size, channels, height, width)` feature maps, so the channel axis is moved
        # last before projecting, unlike the ViT towers the rest of the llava family uses.
        if isinstance(vision_feature_layer, int):
            selected_image_feature = image_outputs.hidden_states[vision_feature_layer].permute(0, 2, 3, 1)
        else:
            hs_pool = [
                image_outputs.hidden_states[layer_idx].permute(0, 2, 3, 1) for layer_idx in vision_feature_layer
            ]
            selected_image_feature = torch.cat(hs_pool, dim=-1)

        image_features = self.multi_modal_projector(selected_image_feature)
        image_features = torch.split(image_features, image_num_patches, dim=0)

        image_features, feature_lens = self.pack_image_features(
            image_features,
            image_sizes,
            vision_feature_select_strategy=vision_feature_select_strategy,
            image_newline=self.image_newline,
        )
        image_outputs.pooler_output = image_features

        return image_outputs


@auto_docstring(
    custom_intro="""
    The Magma model which consists of a ConvNeXt vision backbone and a language model.
    """
)
class MagmaForConditionalGeneration(LlavaNextForConditionalGeneration):
    def pack_image_features(self, image_features, image_sizes, vision_feature_select_strategy, image_newline=None):
        return self.model.pack_image_features(
            image_features=image_features,
            image_sizes=image_sizes,
            vision_feature_select_strategy=vision_feature_select_strategy,
            image_newline=image_newline,
        )


__all__ = [
    "MagmaConfig",
    "MagmaForConditionalGeneration",
    "MagmaModel",
    "MagmaPreTrainedModel",
]
