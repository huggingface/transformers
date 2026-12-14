# Copyright 2026 the MiniMax AI Team and HuggingFace Team. All rights reserved.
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

import numpy as np
import torch
from huggingface_hub.dataclasses import strict
from torchvision.transforms.v2 import functional as tvF

from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...image_processing_utils import BatchFeature
from ...image_transforms import group_images_by_shape, reorder_images
from ...image_utils import (
    ChannelDimension,
    PILImageResampling,
    SizeDict,
    get_image_size,
)
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
)
from ...modeling_utils import slice_logits_to_keep
from ...processing_utils import MultiModalData, ProcessorMixin, Unpack
from ...utils import TensorType, TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults, no_inherit_decorator
from ...utils.output_capturing import select_hidden_states
from ..auto import AutoConfig
from ..glm4_moe.modeling_glm4_moe import (
    Glm4MoeRotaryEmbedding,
    apply_rotary_pos_emb,  # noqa: F401
)
from ..llava_next.configuration_llava_next import LlavaNextConfig
from ..llava_next.image_processing_llava_next import LlavaNextImageProcessor, LlavaNextImageProcessorKwargs
from ..llava_next.image_processing_pil_llava_next import LlavaNextImageProcessorPil
from ..llava_next.modeling_llava_next import (
    LlavaNextForConditionalGeneration,
    LlavaNextModel,
    LlavaNextMultiModalProjector,
    LlavaNextPreTrainedModel,
    get_anyres_image_grid_shape,
    image_size_to_num_patches,
)
from ..llava_next.processing_llava_next import LlavaNextProcessor
from ..minimax.configuration_minimax import MiniMaxConfig
from ..minimax.modeling_minimax import (
    MiniMaxAttention,
    MiniMaxCache,
    MiniMaxLightningAttention,
    MiniMaxModel,
    MiniMaxPreTrainedModel,
)


MINIMAX_VL_01_TILE_SIZE = 336
MINIMAX_VL_01_MAX_TILES_PER_SIDE = 6
MINIMAX_VL_01_MAX_TILES = 18
MINIMAX_VL_01_IMAGE_GRID_PINPOINTS = [
    [MINIMAX_VL_01_TILE_SIZE * rows, MINIMAX_VL_01_TILE_SIZE * cols]
    for rows in range(1, MINIMAX_VL_01_MAX_TILES_PER_SIDE + 1)
    for cols in range(1, MINIMAX_VL_01_MAX_TILES_PER_SIDE + 1)
    if rows * cols <= MINIMAX_VL_01_MAX_TILES
]
MINIMAX_VL_01_NUM_HIDDEN_LAYERS = 80
MINIMAX_VL_01_RESIDUAL_ALPHA = (2 * MINIMAX_VL_01_NUM_HIDDEN_LAYERS) ** 0.25


@auto_docstring(checkpoint="MiniMaxAI/MiniMax-VL-01")
@strict
class MiniMaxVL01TextConfig(MiniMaxConfig):
    r"""
    block_size (`int`, *optional*, defaults to 256):
        The length of each attention block, determining how queries, keys, and values
        are grouped and processed for intra- and inter-block attention.
    full_attn_alpha_factor (`int` or `float`, *optional*, defaults to `(2 * 80) ** 0.25`):
        Weight for residual value in residual connection after normal attention.
    full_attn_beta_factor (`float`, *optional*, defaults to 1):
        Weight for hidden state value in residual connection after normal attention.
    linear_attn_alpha_factor (`int` or `float`, *optional*, defaults to `(2 * 80) ** 0.25`):
        Weight for residual value in residual connection after lightning attention.
    linear_attn_beta_factor (`float`, *optional*, defaults to 1):
        Weight for hidden state value in residual connection after lightning attention.
    mlp_alpha_factor (`int` or `float`, *optional*, defaults to `(2 * 80) ** 0.25`):
        Weight for residual value in residual connection after MLP.
    mlp_beta_factor (`float`, *optional*, defaults to 1):
        Weight for hidden state value in residual connection after MLP.

    ```python
    >>> from transformers import MiniMaxVL01TextModel, MiniMaxVL01TextConfig

    >>> # Initializing a MiniMaxVL01Text style configuration
    >>> configuration = MiniMaxVL01TextConfig()

    >>> # Initializing a model from the MiniMaxVL01Text style configuration
    >>> model = MiniMaxVL01TextModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "minimax_vl_01_text"
    base_config_key = "text_config"
    default_theta = 10_000_000.0
    # The released checkpoint uses the original MiniMax names for the residual scaling factors.
    attribute_map = {
        "num_experts": "num_local_experts",
        "layernorm_full_attention_alpha": "full_attn_alpha_factor",
        "layernorm_full_attention_beta": "full_attn_beta_factor",
        "layernorm_linear_attention_alpha": "linear_attn_alpha_factor",
        "layernorm_linear_attention_beta": "linear_attn_beta_factor",
        "layernorm_mlp_alpha": "mlp_alpha_factor",
        "layernorm_mlp_beta": "mlp_beta_factor",
    }
    vocab_size: int = 200064
    hidden_size: int = 6144
    intermediate_size: int = 9216
    num_hidden_layers: int = MINIMAX_VL_01_NUM_HIDDEN_LAYERS
    num_attention_heads: int = 64
    head_dim: int | None = 128
    max_position_embeddings: int = 8192
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    sliding_window: None = None
    num_local_experts: int = 32
    router_aux_loss_coef = AttributeError()
    full_attn_alpha_factor: int | float = MINIMAX_VL_01_RESIDUAL_ALPHA
    linear_attn_alpha_factor: int | float = MINIMAX_VL_01_RESIDUAL_ALPHA
    mlp_alpha_factor: int | float = MINIMAX_VL_01_RESIDUAL_ALPHA

    def __post_init__(self, **kwargs):
        kwargs.pop("model_type", None)
        attn_type_list = kwargs.pop("attn_type_list", None)
        if self.layer_types is None:
            if attn_type_list is not None:
                self.layer_types = [
                    "linear_attention" if attention_type == 0 else "full_attention"
                    for attention_type in attn_type_list
                ]
            else:
                self.layer_types = [
                    "full_attention" if (layer_idx + 1) % 8 == 0 else "linear_attention"
                    for layer_idx in range(self.num_hidden_layers)
                ]
        super().__post_init__(**kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        rotary_dim = kwargs.pop("rotary_dim", None)
        if rotary_dim is not None:
            head_dim = self.head_dim or self.hidden_size // self.num_attention_heads
            kwargs.setdefault("partial_rotary_factor", rotary_dim / head_dim)
        kwargs.setdefault("partial_rotary_factor", 0.5)
        return PreTrainedConfig.convert_rope_params_to_dict(self, **kwargs)


@auto_docstring(checkpoint="MiniMaxAI/MiniMax-VL-01")
@strict
class MiniMaxVL01Config(LlavaNextConfig):
    r"""
    image_grid_pinpoints (`list[list[int]]`, *optional*):
        Candidate `(height, width)` resolutions used by the any-resolution image processor. By default this uses the
        28 resolutions released with MiniMax-VL-01.
    """

    model_type = "minimax_vl_01"
    attribute_map = {"image_token_index": "image_token_id"}
    sub_configs_defaults = {
        "text_config": MiniMaxVL01TextConfig,
        "vision_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="clip_vision_model",
            init_kwargs={
                "hidden_act": "gelu",
                "hidden_size": 1024,
                "image_size": MINIMAX_VL_01_TILE_SIZE,
                "intermediate_size": 4096,
                "num_attention_heads": 16,
                "num_hidden_layers": 24,
                "patch_size": 14,
                "projection_dim": 6144,
            },
        ),
    }

    image_token_id: int = 200025
    image_token_index = AttributeError()
    vision_feature_layer: int | list[int] = -1
    vision_feature_select_strategy = AttributeError()
    image_seq_length = AttributeError()

    def __post_init__(self, **kwargs):
        self.image_grid_pinpoints = (
            self.image_grid_pinpoints
            if self.image_grid_pinpoints is not None
            else [pinpoint.copy() for pinpoint in MINIMAX_VL_01_IMAGE_GRID_PINPOINTS]
        )

        PreTrainedConfig.__post_init__(self, **kwargs)

    def validate_architecture(self):
        PreTrainedConfig.validate_architecture(self)
        if not isinstance(self.text_config, MiniMaxVL01TextConfig):
            raise TypeError("`text_config` must be a dictionary or a native MiniMax-VL-01 text configuration.")
        if (
            not isinstance(self.vision_config, PreTrainedConfig)
            or self.vision_config.model_type != "clip_vision_model"
        ):
            raise TypeError("`vision_config` must be a dictionary or a native CLIP vision configuration instance.")


class MiniMaxVL01TextCache(MiniMaxCache):
    def _get_attention_layer_idx(self, layer_idx: int) -> int:
        if layer_idx != 0 or DynamicCache.get_seq_length(self, layer_idx) > 0:
            return layer_idx

        # The released layout starts with recurrent layers, so layer 0 cannot provide the global sequence length.
        for attention_layer_idx in range(1, len(self.layers)):
            if DynamicCache.get_seq_length(self, attention_layer_idx) > 0:
                return attention_layer_idx
        return layer_idx

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return DynamicCache.get_seq_length(self, self._get_attention_layer_idx(layer_idx))

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return DynamicCache.get_mask_sizes(self, query_length, self._get_attention_layer_idx(layer_idx))

    def batch_repeat_interleave(self, repeats: int):
        for layer_idx in range(len(self)):
            if layer_idx < len(self.linear_cache) and isinstance(self.linear_cache[layer_idx], torch.Tensor):
                self.linear_cache[layer_idx] = self.linear_cache[layer_idx].repeat_interleave(repeats, dim=0)
            elif layer_idx < len(self.layers) and self.layers[layer_idx].is_initialized:
                self.layers[layer_idx].batch_repeat_interleave(repeats)

    def batch_select_indices(self, indices: torch.Tensor):
        for layer_idx in range(len(self)):
            if layer_idx < len(self.linear_cache) and isinstance(self.linear_cache[layer_idx], torch.Tensor):
                self.linear_cache[layer_idx] = self.linear_cache[layer_idx][indices, ...]
            elif layer_idx < len(self.layers) and self.layers[layer_idx].is_initialized:
                self.layers[layer_idx].batch_select_indices(indices)

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self.batch_select_indices(beam_idx)


class MiniMaxVL01TextLightningAttention(MiniMaxLightningAttention):
    pass


class MiniMaxVL01TextRotaryEmbedding(Glm4MoeRotaryEmbedding):
    pass


@no_inherit_decorator
class MiniMaxVL01TextAttention(MiniMaxAttention):
    pass


class MiniMaxVL01TextPreTrainedModel(MiniMaxPreTrainedModel):
    pass


class MiniMaxVL01TextModel(MiniMaxModel):
    pass


class MiniMaxVL01ImageProcessorKwargs(LlavaNextImageProcessorKwargs, total=False):
    r"""
    image_grid_pinpoints (`list[list[int]]`, *optional*):
        Candidate `(height, width)` resolutions for any-resolution image processing. Defaults to the 28 resolutions
        released with MiniMax-VL-01.
    patch_size (`int`, *optional*, defaults to `14`):
        Patch size of the CLIP vision encoder, used when expanding image placeholders.
    """

    patch_size: int


class MiniMaxVL01ImageProcessor(LlavaNextImageProcessor):
    valid_kwargs = MiniMaxVL01ImageProcessorKwargs
    size = {"height": MINIMAX_VL_01_TILE_SIZE, "width": MINIMAX_VL_01_TILE_SIZE}
    crop_size = None
    do_center_crop = AttributeError()
    do_pad = AttributeError()
    image_grid_pinpoints = MINIMAX_VL_01_IMAGE_GRID_PINPOINTS
    patch_size = 14

    def _pad_for_batching(self, pixel_values):
        raise NotImplementedError("Batch padding is not used by MiniMax-VL-01.")

    def _resize_for_patching(
        self,
        image: "torch.Tensor",
        target_resolution: tuple,
        resample: "PILImageResampling | int | None",
        input_data_format: ChannelDimension,
    ) -> "torch.Tensor":
        original_height, original_width = get_image_size(image, channel_dim=input_data_format)
        target_height, target_width = target_resolution
        if original_width / original_height > target_width / target_height:
            new_width = target_width
            new_height = int(target_width * original_height / original_width)
        else:
            new_height = target_height
            new_width = int(target_height * original_width / original_height)
        return self.resize(
            image=image,
            size=SizeDict(height=new_height, width=new_width),
            resample=resample,
        )

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        do_resize: bool,
        size: SizeDict,
        image_grid_pinpoints: list[list[int]],
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        do_center_crop: bool,
        crop_size: SizeDict,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        size_tuple = (size.height, size.width)
        image_sizes = [get_image_size(image, ChannelDimension.FIRST) for image in images]
        # Stacking different dtypes would change the rounding in the resize step.
        if len({image.dtype for image in images}) > 1:
            disable_grouping = True
        grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=disable_grouping)
        processed_groups = {}
        for shape, stacked_images in grouped_images.items():
            image_patches = self._get_image_patches(
                stacked_images,
                image_grid_pinpoints,
                size=size_tuple,
                patch_size=size.height,
                resample=resample,
            )
            if do_resize:
                image_patches = [
                    patch if patch.shape[-2:] == size_tuple else self.resize(patch, size=size, resample=resample)
                    for patch in image_patches
                ]
            stacked_patches = torch.stack(image_patches, dim=1)
            if do_center_crop:
                stacked_patches = self.center_crop(stacked_patches, crop_size)
            processed_groups[shape] = self.rescale_and_normalize(
                stacked_patches, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )

        processed_images = reorder_images(processed_groups, grouped_images_index)
        return BatchFeature(
            data={"pixel_values": torch.cat(processed_images, dim=0), "image_sizes": image_sizes},
            tensor_type=return_tensors,
        )


class MiniMaxVL01ImageProcessorPil(LlavaNextImageProcessorPil):
    valid_kwargs = MiniMaxVL01ImageProcessorKwargs
    size = {"height": MINIMAX_VL_01_TILE_SIZE, "width": MINIMAX_VL_01_TILE_SIZE}
    crop_size = None
    do_center_crop = AttributeError()
    do_pad = AttributeError()
    image_grid_pinpoints = MINIMAX_VL_01_IMAGE_GRID_PINPOINTS
    patch_size = 14

    def _pad_for_batching(self, pixel_values):
        raise NotImplementedError("Batch padding is not used by MiniMax-VL-01.")

    def _resize_for_patching(
        self,
        image: np.ndarray,
        target_resolution: tuple,
        resample: PILImageResampling,
    ) -> np.ndarray:
        original_height, original_width = image.shape[-2:]
        target_height, target_width = target_resolution
        if original_width / original_height > target_width / target_height:
            new_width = target_width
            new_height = int(target_width * original_height / original_width)
        else:
            new_height = target_height
            new_width = int(target_height * original_width / original_height)
        return self.resize(
            image=image,
            size=SizeDict(height=new_height, width=new_width),
            resample=resample,
        )

    def _preprocess(
        self,
        images: list[np.ndarray],
        do_resize: bool,
        size: SizeDict,
        image_grid_pinpoints: list[list[int]],
        resample: "PILImageResampling | None",
        do_center_crop: bool,
        crop_size: SizeDict,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        processed_images = []
        image_sizes = []
        size_tuple = (size.height, size.width)

        for image in images:
            image_patches = self.get_image_patches(
                image,
                image_grid_pinpoints,
                size=size_tuple,
                patch_size=size.height,
                resample=resample,
            )

            pixel_values = []
            for patch in image_patches:
                if do_resize:
                    patch = self.resize(image=patch, size=size, resample=resample)
                if do_center_crop:
                    patch = self.center_crop(image=patch, size=crop_size)
                if do_rescale:
                    patch = self.rescale(image=patch, scale=rescale_factor)
                if do_normalize:
                    patch = self.normalize(image=patch, mean=image_mean, std=image_std)
                pixel_values.append(patch)

            processed_images.append(np.array(pixel_values))
            image_sizes.append(image.shape[-2:])

        return BatchFeature(
            data={"pixel_values": np.concatenate(processed_images, axis=0), "image_sizes": image_sizes},
            tensor_type=return_tensors,
        )


class MiniMaxVL01Processor(LlavaNextProcessor):
    images_kwargs = AttributeError()

    def __init__(
        self,
        image_processor,
        tokenizer,
        chat_template=None,
        num_additional_image_tokens=1,
        **kwargs,
    ):
        r"""
        num_additional_image_tokens (`int`, *optional*, defaults to `1`):
            Number of non-spatial tokens emitted by CLIP before its CLS token is removed.
        """
        self.num_additional_image_tokens = num_additional_image_tokens
        # The released tokenizer has <image> in its vocabulary but does not name it in its config.
        self.image_token = getattr(tokenizer, "image_token", "<image>")
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        ProcessorMixin.__init__(self, image_processor, tokenizer, chat_template=chat_template)

    @property
    def patch_size(self):
        return self.image_processor.patch_size

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        image_size = image_inputs["image_sizes"][image_idx]
        if not isinstance(image_size, (list, tuple)):
            image_size = image_size.tolist()
        orig_height, orig_width = image_size
        height, width = image_inputs["pixel_values"][0][0].shape[-2:]
        num_image_tokens = self._get_number_of_features(orig_height, orig_width, height, width) - 1
        return self.image_token * num_image_tokens

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        vision_data = {}
        if image_sizes is not None:
            images_kwargs = self.image_processor._merge_and_standardize_kwargs(
                **self._merge_kwargs(**kwargs)["images_kwargs"]
            )
            size = images_kwargs["size"]

            batch_num_image_tokens = []
            num_image_patches = [1] * len(image_sizes)
            for image_size in image_sizes:
                orig_height, orig_width = image_size
                num_image_tokens = (
                    self._get_number_of_features(orig_height, orig_width, size["height"], size["width"]) - 1
                )
                batch_num_image_tokens.append(num_image_tokens)
            vision_data.update({"num_image_tokens": batch_num_image_tokens, "num_image_patches": num_image_patches})

        return MultiModalData(**vision_data)

    def _get_unpadded_features(self, height, width, patches_height, patches_width, scale_height, scale_width):
        current_height = patches_height * scale_height
        current_width = patches_width * scale_width

        original_aspect_ratio = width / height
        current_aspect_ratio = current_width / current_height
        if original_aspect_ratio > current_aspect_ratio:
            new_height = int(height * current_width) // width
            padding = (current_height - new_height) // 2
            current_height -= padding * 2
        else:
            new_width = int(width * current_height) // height
            padding = (current_width - new_width) // 2
            current_width -= padding * 2

        unpadded_features = current_height * current_width
        newline_features = current_height
        return unpadded_features, newline_features


def unpad_image(tensor, original_size):
    """Unpad spatial features using the floor rounding of the released MiniMax-VL-01 implementation."""
    if not isinstance(original_size, (list, tuple)):
        if not isinstance(original_size, (torch.Tensor, np.ndarray)):
            raise TypeError(
                f"image_size invalid type: {type(original_size)} not valid, should be a list, tuple, array, or tensor"
            )
        original_size = original_size.tolist()
    original_height, original_width = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height
    if original_aspect_ratio > current_aspect_ratio:
        new_height = int(original_height * current_width) // original_width
        padding = (current_height - new_height) // 2
        return tensor[:, padding : current_height - padding, :]

    new_width = int(original_width * current_height) // original_height
    padding = (current_width - new_width) // 2
    return tensor[:, :, padding : current_width - padding]


class MiniMaxVL01MultiModalProjector(LlavaNextMultiModalProjector):
    pass


class MiniMaxVL01PreTrainedModel(LlavaNextPreTrainedModel):
    _no_split_modules = ["MiniMaxVL01TextDecoderLayer"]
    _can_compile_fullgraph = False
    _keys_to_ignore_on_load_missing = [
        # MiniMax computes these buffers from the text config when initializing the attention layers.
        r"(?:model\.)?language_model\.layers\.\d+\.self_attn\.(slope_rate|query_decay|key_decay|diagonal_decay)$",
        # The checkpoint's CLIP omits the pooling LayerNorm. VL-01 consumes the encoder hidden states.
        r"(?:model\.)?vision_tower\.post_layernorm\.(weight|bias)",
    ]


@auto_docstring(
    custom_intro="The MiniMax-VL-01 model, consisting of a CLIP vision encoder and a MiniMax language backbone."
)
class MiniMaxVL01Model(LlavaNextModel):
    def pack_image_features(self, image_features, image_sizes, image_newline=None):
        """
        Reshape, unpad and then pack each image_feature into a single image_features tensor containing all visual vectors.

        Args:
            image_features (`list[torch.Tensor]` of length num_images, each of shape `(num_patches, image_length, embed_dim)`)
                List of image feature tensor, each contains all the visual feature of all patches.
            image_sizes (`torch.Tensor` of shape `(num_images, 2)`)
                Actual image size of each images (H, W).
            image_newline (`torch.Tensor` of shape `(embed_dim)`)
                New line embedding vector.
        Returns:
            image_features (`torch.Tensor` of shape `(all_feat_len, embed_dim)`)
            feature_lens (`list[int]`)
                token length of each image in image_features
        """
        new_image_features = []
        feature_lens = []
        for image_idx, image_feature in enumerate(image_features):
            if image_feature.shape[0] > 1:
                base_image_feature = image_feature[0]
                image_feature = image_feature[1:]
                height = width = self.config.vision_config.image_size // self.config.vision_config.patch_size

                num_patch_height, num_patch_width = get_anyres_image_grid_shape(
                    image_sizes[image_idx],
                    self.config.image_grid_pinpoints,
                    self.config.vision_config.image_size,
                )
                image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                image_feature = unpad_image(image_feature, image_sizes[image_idx])
                if image_newline is not None:
                    image_feature = torch.cat(
                        (
                            image_feature,
                            image_newline[:, None, None]
                            .expand(*image_feature.shape[:-1], 1)
                            .to(image_feature.device, image_feature.dtype),
                        ),
                        dim=-1,
                    )
                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                image_feature = torch.cat((base_image_feature, image_feature), dim=0)
            else:
                image_feature = image_feature[0]
                if image_newline is not None:
                    image_feature = torch.cat((image_feature, image_newline[None].to(image_feature)), dim=0)
            new_image_features.append(image_feature)
            feature_lens.append(image_feature.size(0))
        feature_lens = torch.tensor(feature_lens, dtype=torch.long, device=image_features[0].device)
        return new_image_features, feature_lens

    @merge_with_config_defaults
    @can_return_tuple
    @select_hidden_states("vision_feature_layer")
    @auto_docstring(
        custom_intro="Obtains image hidden states from the vision tower and applies multimodal projection."
    )
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_sizes: torch.Tensor,
        vision_feature_layer: int | list[int] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.FloatTensor`):
            A flat 4D patch tensor or a padded 5D patch tensor.
        image_sizes (`torch.Tensor` of shape `(num_images, 2)`):
            Original image sizes in `(height, width)` order.
        """
        image_num_patches = [
            image_size_to_num_patches(
                image_size=image_size,
                grid_pinpoints=self.config.image_grid_pinpoints,
                patch_size=self.config.vision_config.image_size,
            )
            for image_size in image_sizes
        ]
        if pixel_values.dim() == 5:
            pixel_values = torch.cat(
                [pixel_value[:num_patch] for pixel_value, num_patch in zip(pixel_values, image_num_patches)], dim=0
            )
        elif pixel_values.dim() != 4:
            raise ValueError(f"pixel_values of shape {pixel_values.shape}, expected 4 or 5 dimensions")

        image_outputs = self.vision_tower(pixel_values, return_dict=True, **kwargs)
        if isinstance(vision_feature_layer, int):
            selected_image_feature = image_outputs.hidden_states[vision_feature_layer]
        else:
            selected_image_feature = torch.cat(
                [image_outputs.hidden_states[layer_idx] for layer_idx in vision_feature_layer], dim=-1
            )

        selected_image_feature = selected_image_feature[:, 1:]

        image_features = self.multi_modal_projector(selected_image_feature)
        image_features = torch.split(image_features, image_num_patches, dim=0)
        image_features, _ = self.pack_image_features(
            image_features,
            image_sizes,
            image_newline=self.image_newline,
        )
        image_outputs.pooler_output = image_features
        return image_outputs

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_sizes: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        vision_feature_layer: int | list[int] | None = None,
        use_cache: bool | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MultimodalMoeBaseModelOutputWithPast:
        r"""
        pixel_values (`torch.FloatTensor`, *optional*):
            A flat tensor of shape `(total_crops, channels, height, width)` or a padded 5D crop tensor.
            Each image's thumbnail precedes its high-resolution crops.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`, *optional*):
            Original image sizes in `(height, width)` order.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values,
                image_sizes,
                vision_feature_layer=vision_feature_layer,
                return_dict=True,
                **kwargs,
            )

        if mm_encoder_outputs.get("image") is not None:
            image_features = torch.cat(mm_encoder_outputs["image"].pooler_output, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        # Extend the standard LLaVA-NeXT forward output with the text backbone's MoE router logits.
        return MultimodalMoeBaseModelOutputWithPast(**outputs, image_outputs=mm_encoder_outputs.get("image"))


@auto_docstring(
    custom_intro="MiniMax-VL-01 with a causal language modeling head for image-conditioned text generation."
)
class MiniMaxVL01ForConditionalGeneration(LlavaNextForConditionalGeneration):
    def pack_image_features(self, image_features, image_sizes, image_newline=None):
        return self.model.pack_image_features(
            image_features=image_features,
            image_sizes=image_sizes,
            image_newline=image_newline,
        )

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_sizes: torch.Tensor,
        vision_feature_layer: int | list[int] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.FloatTensor`):
            A flat 4D patch tensor or a padded 5D patch tensor.
        image_sizes (`torch.Tensor` of shape `(num_images, 2)`):
            Original image sizes in `(height, width)` order.
        """
        return self.model.get_image_features(
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=vision_feature_layer,
            **kwargs,
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_sizes: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        vision_feature_layer: int | list[int] | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MultimodalMoeCausalLMOutputWithPast:
        r"""
        pixel_values (`torch.FloatTensor`, *optional*):
            A flat tensor of shape `(total_crops, channels, height, width)` or a padded 5D crop tensor.
            Each image's thumbnail precedes its high-resolution crops.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`, *optional*):
            Original image sizes in `(height, width)` order.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for causal language modeling. Labels equal to `-100` are ignored.
        """
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=vision_feature_layer,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )

        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, 0 if labels is not None else logits_to_keep)
        logits = self.lm_head(hidden_states).float()

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )

        return MultimodalMoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "MiniMaxVL01Config",
    "MiniMaxVL01ImageProcessor",
    "MiniMaxVL01ImageProcessorPil",
    "MiniMaxVL01Processor",
    "MiniMaxVL01PreTrainedModel",
    "MiniMaxVL01Model",
    "MiniMaxVL01ForConditionalGeneration",
    "MiniMaxVL01TextConfig",
    "MiniMaxVL01TextModel",
    "MiniMaxVL01TextPreTrainedModel",
]
