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
import math
import re
from collections.abc import Callable
from dataclasses import dataclass

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import (
    Cache,
    DynamicCache,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    StaticLayer,
)
from ...configuration_utils import PreTrainedConfig
from ...feature_extraction_utils import BatchFeature
from ...generation import CompileConfig
from ...image_transforms import group_images_by_shape, reorder_images
from ...image_utils import PILImageResampling, SizeDict
from ...masking_utils import (
    BlockMask,
    and_masks,
    causal_mask_function,
    create_causal_mask,
    create_sliding_window_causal_mask,
    or_masks,
)
from ...modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling, MoeModelOutputWithPast
from ...modeling_utils import slice_logits_to_keep
from ...processing_utils import MultiModalData, ProcessorMixin, Unpack
from ...tokenization_utils_base import TextInput
from ...utils import (
    TensorType,
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    is_torchdynamo_compiling,
    logging,
    torch_int,
)
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import is_flash_attention_requested, merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..clip.configuration_clip import CLIPVisionConfig
from ..clip.modeling_clip import CLIPAttention, CLIPEncoderLayer, CLIPVisionEmbeddings, CLIPVisionModel
from ..deepseek_ocr2.configuration_deepseek_ocr2 import (
    DeepseekOcr2Config,
    DeepseekOcr2TextConfig,
    DeepseekOcr2VisionConfig,
)
from ..deepseek_ocr2.image_processing_deepseek_ocr2 import (
    DeepseekOcr2ImageProcessor,
    DeepseekOcr2ImageProcessorKwargs,
    get_optimal_tiled_canvas,
)
from ..deepseek_ocr2.modeling_deepseek_ocr2 import (
    DeepseekOcr2CausalLMOutputWithPast,
    DeepseekOcr2Model,
    DeepseekOcr2ModelOutputWithPast,
    DeepseekOcr2ModelOutputWithPooling,
    DeepseekOcr2PreTrainedModel,
    DeepseekOcr2SamVisionEncoder,
    DeepseekOcr2TextModel,
    DeepseekOcr2TextPreTrainedModel,
    DeepseekOcr2VisionModel,
)
from ..deepseek_ocr2.processing_deepseek_ocr2 import DeepseekOcr2Processor
from ..got_ocr2.configuration_got_ocr2 import GotOcr2VisionConfig
from .generation_unlimited_ocr import UnlimitedOcrGenerationMixin


logger = logging.get_logger(__name__)


class UnlimitedOcrImageProcessorKwargs(DeepseekOcr2ImageProcessorKwargs):
    r"""
    crop_to_patches (`bool`, *optional*, defaults to `True`):
        Whether to crop the image to patches. Can be overridden by the `crop_to_patches` parameter in the
        `preprocess` method.
    min_patches (`int`, *optional*, defaults to `2`):
        The minimum number of patches to be extracted from the image. Only has an effect if `crop_to_patches` is
        set to `True`. Can be overridden by the `min_patches` parameter in the `preprocess` method.
    max_patches (`int`, *optional*, defaults to `32`):
        The maximum number of patches to be extracted from the image. Only has an effect if `crop_to_patches` is
        set to `True`. Can be overridden by the `max_patches` parameter in the `preprocess` method.
    tile_size (`int`, *optional*, defaults to `640`):
        The size of each local tile. Must match the model's query embedding size.
    background_color (`list[int]`, *optional*, defaults to `[127, 127, 127]`):
        The background color for padding.
    maximum_pad_value (`int`, *optional*, defaults to `640`):
        If `crop_to_patches` is `False` and `max(size.height, size.width)` is smaller than or equal to this
        value, the image is resized directly to a square of `max(size.height, size.width)` without preserving
        the aspect ratio. Otherwise, the image is resized while preserving the aspect ratio and then padded to
        a square with `background_color`.
    """

    maximum_pad_value: int


class UnlimitedOcrImageProcessor(DeepseekOcr2ImageProcessor):
    tile_size = 640
    maximum_pad_value = 640
    max_patches = 32
    model_input_names = ["pixel_values", "num_local_patches", "patches_grid"]
    skip_tensor_conversion = ["num_local_patches", "patches_grid"]

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        size: SizeDict,
        crop_to_patches: bool,
        min_patches: int,
        max_patches: int,
        tile_size: int,
        maximum_pad_value: int,
        resample: "PILImageResampling | None",
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: "float | list[float] | None",
        image_std: "float | list[float] | None",
        disable_grouping: bool | None,
        return_tensors: "str | TensorType | None",
        **kwargs,
    ) -> BatchFeature:
        # --- Local patches (batched by shape group) ---
        local_patches_grouped = {}
        patches_grid_grouped = {}
        num_local_patches_grouped = {}

        grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=disable_grouping)
        for key, stacked_images in grouped_images.items():
            height, width = stacked_images.shape[-2:]
            num_images = stacked_images.shape[0]
            if crop_to_patches and max(height, width) > tile_size:
                num_columns, num_rows = get_optimal_tiled_canvas(
                    (height, width), (tile_size, tile_size), min_patches, max_patches
                )
                stacked_patches, num_patches = self.crop_image_to_patches(
                    stacked_images,
                    min_patches=min_patches,
                    max_patches=max_patches,
                    tile_size=tile_size,
                    resample=resample,
                )
                flat_patches = stacked_patches.reshape(-1, *stacked_patches.shape[2:])
                flat_patches = self.rescale_and_normalize(
                    flat_patches, do_rescale, rescale_factor, do_normalize, image_mean, image_std
                )
                local_patches_grouped[key] = flat_patches.reshape(stacked_patches.shape)
            else:
                num_columns, num_rows, num_patches = 1, 1, 0
                local_patches_grouped[key] = [None] * num_images
            patches_grid_grouped[key] = [[num_columns, num_rows]] * num_images
            num_local_patches_grouped[key] = [num_patches] * num_images

        ordered_local = reorder_images(local_patches_grouped, grouped_images_index)
        patches_grid = reorder_images(patches_grid_grouped, grouped_images_index)
        num_local_patches = reorder_images(num_local_patches_grouped, grouped_images_index)

        flat_local_list = [patch for item in ordered_local if item is not None for patch in item]

        # --- Global view (batched by shape group) ---
        # Different from DeepseekOcr2 which uses size.height or tile_size
        global_target_size = max(size.height, size.width)

        processed_global_grouped = {}
        for key, stacked in grouped_images.items():
            # Different from DeepseekOcr2 which crops and pads all images
            if not crop_to_patches and global_target_size <= maximum_pad_value:
                stacked = self.resize(
                    stacked, SizeDict(height=global_target_size, width=global_target_size), resample=resample
                )
            else:
                height, width = stacked.shape[-2:]
                scale = global_target_size / max(height, width)
                new_height = round(height * scale)
                new_width = round(width * scale)
                stacked = self.resize(stacked, SizeDict(height=new_height, width=new_width), resample=resample)
                stacked = self.pad_to_square(stacked, background_color=self.background_color)
            stacked = self.rescale_and_normalize(
                stacked, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            processed_global_grouped[key] = stacked
        all_pixel_values_global = reorder_images(processed_global_grouped, grouped_images_index)

        data = {"pixel_values": all_pixel_values_global}
        if flat_local_list:
            data["pixel_values_local"] = flat_local_list
        data["num_local_patches"] = num_local_patches
        data["patches_grid"] = patches_grid

        return BatchFeature(
            data=data,
            tensor_type=return_tensors,
            skip_tensor_conversion=self.skip_tensor_conversion,
        )


class UnlimitedOcrProcessor(DeepseekOcr2Processor):
    images_kwargs = AttributeError()
    skip_tensor_conversion = ["video_metadata", "text_replacement_offsets", "num_local_patches", "patches_grid"]

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        patch_size=16,
        downsample_ratio=4,
        **kwargs,
    ):
        super().__init__(
            image_processor,
            tokenizer,
            chat_template=chat_template,
            patch_size=patch_size,
            downsample_ratio=downsample_ratio,
            **kwargs,
        )
        self.detections_pattern = re.compile(
            r"<\|det\|>(\S+) \[(\d+), (\d+), (\d+), (\d+)\]<\|/det\|>(.*?)(?=<\|det\|>|<PAGE>|\Z)",
            flags=re.DOTALL,
        )

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> TextInput:
        patches_grid = (
            image_inputs["patches_grid"][image_idx] if image_inputs["num_local_patches"][image_idx] else None
        )
        return self.image_token * self._get_num_image_tokens(patches_grid, **kwargs)

    def _get_num_image_tokens(self, patches_grid, size=None, tile_size=None, **kwargs) -> int:
        image_size = size or self.image_processor.size
        tile_size = tile_size or self.image_processor.tile_size
        size = max(image_size["height"], image_size["width"])

        num_queries_global = math.ceil(size // self.patch_size / self.downsample_ratio)
        num_queries_local = math.ceil(tile_size // self.patch_size / self.downsample_ratio)

        num_tokens = num_queries_global * (num_queries_global + 1) + 1
        if patches_grid is not None:
            num_columns, num_rows = patches_grid
            num_tokens += (num_rows * num_queries_local) * (num_columns * num_queries_local + 1)
        return num_tokens

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        """
        Computes the number of placeholder tokens needed for multimodal inputs with the given sizes.

        Args:
            image_sizes (`list[list[int]]`, *optional*):
                The input sizes formatted as (height, width) per each image.

        Returns:
            `MultiModalData`: A `MultiModalData` object holding number of tokens per each of the provided
            input modalities, along with other useful data.
        """
        vision_data = {}
        if image_sizes is not None:
            images_kwargs = self.image_processor._merge_and_standardize_kwargs(
                **self._merge_kwargs(**kwargs)["images_kwargs"]
            )
            min_patches = images_kwargs["min_patches"]
            max_patches = images_kwargs["max_patches"]
            tile_size = images_kwargs["tile_size"]
            crop_to_patches = images_kwargs["crop_to_patches"]

            num_image_tokens = []
            for height, width in image_sizes:
                # Images larger than a tile are also cropped into a grid of local patches
                patches_grid = None
                if crop_to_patches and max(height, width) > tile_size:
                    patches_grid = get_optimal_tiled_canvas(
                        (height, width), (tile_size, tile_size), min_patches, max_patches
                    )
                num_image_tokens.append(self._get_num_image_tokens(patches_grid, **images_kwargs))
            num_image_patches = [1] * len(image_sizes)
            vision_data.update({"num_image_tokens": num_image_tokens, "num_image_patches": num_image_patches})
        return MultiModalData(**vision_data)

    def batch_decode(self, *args, return_detections: bool = False, **kwargs):
        """
        This method forwards all its arguments to PreTrainedTokenizer's [`~PreTrainedTokenizer.batch_decode`]. Please refer to
        the docstring of this method for more information.

        Args:
            return_detections (`bool`, *optional*, defaults to `False`):
                Whether or not to also return the layout detections parsed from the decoded text.

        Returns:
            `list[str]` or `tuple[list[str], list[list[dict]]]`: The decoded text. If `return_detections` is `True`,
            a tuple of the decoded text and the detections of every sequence, where every detection is a dictionary
            with the keys `region_type`, `box` and `text`. Boxes are in [x1, y1, x2, y2] format with coordinates
            normalized to [0, 999].
        """
        decoded = ProcessorMixin.batch_decode(self, *args, **kwargs)
        if return_detections:
            detections = [self._parse_detections(text) for text in decoded]
            return decoded, detections
        return decoded

    def decode(self, *args, return_detections: bool = False, **kwargs):
        """
        This method forwards all its arguments to PreTrainedTokenizer's [`~PreTrainedTokenizer.decode`]. Please refer to
        the docstring of this method for more information.

        Args:
            return_detections (`bool`, *optional*, defaults to `False`):
                Whether or not to also return the layout detections parsed from the decoded text.

        Returns:
            `str` or `tuple[str, list[dict]]`: The decoded text. If `return_detections` is `True`, a tuple of the
            decoded text and a list of detections, where every detection is a dictionary with the keys `region_type`,
            `box` and `text`. Boxes are in [x1, y1, x2, y2] format with coordinates normalized to [0, 999].
        """
        decoded = ProcessorMixin.decode(self, *args, **kwargs)
        if return_detections:
            detections = self._parse_detections(decoded)
            return decoded, detections
        return decoded

    def _parse_detections(self, decoded: str) -> list[dict]:
        matches = self.detections_pattern.findall(decoded)
        detections = []
        for region_type, x1, y1, x2, y2, text in matches:
            detections.append(
                {
                    "region_type": region_type,
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "text": text,
                }
            )
        return detections


@auto_docstring(checkpoint="baidu/Unlimited-OCR")
@strict
class UnlimitedOcrSamVisionConfig(GotOcr2VisionConfig):
    r"""
    output_channels (`int`, *optional*, defaults to 256):
        Dimensionality of the output channels in the Patch Encoder.
    use_abs_pos (`bool`, *optional*, defaults to `True`):
        Whether to use absolute position embedding.
    use_rel_pos (`bool`, *optional*, defaults to `True`):
        Whether to use relative position embedding.
    window_size (`int`, *optional*, defaults to 14):
        Window size for relative position.
    global_attn_indexes (`list[int]`, *optional*, defaults to `[2, 5, 8, 11]`):
        The indexes of the global attention layers.
    mlp_dim (`int`, *optional*, defaults to 3072):
        The dimensionality of the MLP layer in the Transformer encoder.
    downsample_channels (`list[int]`, *optional*, defaults to `(512, 1024)`):
        The channel dimensions for the multi-scale downsampling neck layers.
    """

    model_type = "unlimited_ocr_sam_vision_model"
    base_config_key = "sam_config"

    downsample_channels: list[int] | tuple[int, ...] = (512, 1024)


@auto_docstring(checkpoint="baidu/Unlimited-OCR")
@strict
class UnlimitedOcrVisionEncoderConfig(CLIPVisionConfig):
    r"""
    Example:

    ```python
    >>> from transformers import UnlimitedOcrVisionEncoderConfig, UnlimitedOcrVisionEncoder

    >>> configuration = UnlimitedOcrVisionEncoderConfig()
    >>> model = UnlimitedOcrVisionEncoder(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "unlimited_ocr_vision_encoder"
    base_config_key = "encoder_config"
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    patch_size: int | list[int] | tuple[int, int] | None = 14
    projection_dim = AttributeError()


@auto_docstring(checkpoint="baidu/Unlimited-OCR")
@strict
class UnlimitedOcrVisionConfig(DeepseekOcr2VisionConfig):
    r"""
    sam_config (`dict` or `UnlimitedOcrSamVisionConfig`, *optional*):
        Configuration for the SAM vision encoder. Defaults to `UnlimitedOcrSamVisionConfig()`.
    encoder_config (`dict` or `UnlimitedOcrVisionEncoderConfig`, *optional*):
        Configuration for the vision encoder. Defaults to `UnlimitedOcrVisionEncoderConfig()`.

    Example:

    ```python
    >>> from transformers import UnlimitedOcrVisionConfig, UnlimitedOcrVisionModel

    >>> configuration = UnlimitedOcrVisionConfig()
    >>> model = UnlimitedOcrVisionModel(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "unlimited_ocr_vision"
    base_config_key = "vision_config"
    sub_configs_defaults = {
        "sam_config": UnlimitedOcrSamVisionConfig,
        "encoder_config": UnlimitedOcrVisionEncoderConfig,
    }


@auto_docstring(checkpoint="baidu/Unlimited-OCR")
@strict
class UnlimitedOcrTextConfig(DeepseekOcr2TextConfig):
    r"""
    n_group (`int`, *optional*):
        Number of groups for grouped top-k expert routing.
    topk_method (`str`, *optional*, defaults to `"greedy"`):
        Method for selecting top-k experts in MoE layers.
    mlp_layer_types (`list[str]`, *optional*):
        MLP type (`"dense"` or `"sparse"`) for each decoder layer, e.g. `["dense", "sparse", "sparse", ...]`.
    layer_types (`list[str]`, *optional*):
        Attention type for each decoder layer. Defaults to `"reference_sliding_attention"` on every layer.
    sliding_window (`int`, *optional*, defaults to `128`):
        Sliding window size for reference sliding window attention. If set, every token attends to the last
        `sliding_window` and all image and prompt tokens.

    Example:

    ```python
    >>> from transformers import UnlimitedOcrTextConfig, UnlimitedOcrTextModel

    >>> configuration = UnlimitedOcrTextConfig()
    >>> model = UnlimitedOcrTextModel(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "unlimited_ocr_text"
    base_config_key = "text_config"
    vocab_size: int = 129280
    hidden_size: int = 1280
    intermediate_size: int = 6848
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int | None = 10
    max_position_embeddings: int = 32768
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1
    moe_intermediate_size: int = 896
    n_group: int | None = 1
    topk_group: int | None = 1
    num_experts_per_tok: int | None = 6
    layer_types: list[str] | None = None
    sliding_window: int | None = 128

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            self.layer_types = [
                "reference_sliding_attention" if self.sliding_window is not None else "full_attention"
            ] * self.num_hidden_layers
        if self.mlp_layer_types is None:
            # Some configs may use `first_k_dense_replace` instead of `layer_types`/`mlp_layer_types`
            first_k_dense_replace = kwargs.pop("first_k_dense_replace", 1)
            self.mlp_layer_types = [
                "sparse" if layer_idx >= first_k_dense_replace else "dense"
                for layer_idx in range(self.num_hidden_layers)
            ]
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        super().validate_architecture()
        if self.sliding_window is None:
            raise ValueError("`sliding_window` cannot be `None` for this model.")


@auto_docstring(checkpoint="baidu/Unlimited-OCR")
@strict
class UnlimitedOcrConfig(DeepseekOcr2Config):
    r"""
    vision_config (`dict` or `UnlimitedOcrVisionConfig`, *optional*):
        Configuration for the vision encoders. Defaults to `UnlimitedOcrVisionConfig()`.

    Example:

    ```python
    >>> from transformers import UnlimitedOcrConfig, UnlimitedOcrModel

    >>> configuration = UnlimitedOcrConfig()
    >>> model = UnlimitedOcrModel(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "unlimited_ocr"
    sub_configs_defaults = {
        "vision_config": UnlimitedOcrVisionConfig,
        "text_config": UnlimitedOcrTextConfig,
    }

    def __post_init__(self, **kwargs):
        if self.text_config is None:
            # For backward compatibility.
            # The original checkpoint stores the text config under `language_config`, and `sliding_window` only on the main config
            self.text_config = kwargs.pop("language_config", {})
            if "sliding_window" in kwargs:
                self.text_config["sliding_window"] = kwargs.pop("sliding_window")
        PreTrainedConfig.__post_init__(self, **kwargs)


class UnlimitedOcrModelOutputWithPooling(DeepseekOcr2ModelOutputWithPooling):
    pass


@auto_docstring(
    custom_intro="""
    Base class for UnlimitedOcr outputs, with hidden states and attentions.
    """
)
@dataclass
class UnlimitedOcrModelOutputWithPast(DeepseekOcr2ModelOutputWithPast):
    pass


class UnlimitedOcrCausalLMOutputWithPast(DeepseekOcr2CausalLMOutputWithPast):
    pass


class UnlimitedOcrPreTrainedModel(DeepseekOcr2PreTrainedModel):
    _no_split_modules = [
        "UnlimitedOcrEncoderLayer",
        "UnlimitedOcrSamVisionLayer",
        "UnlimitedOcrTextDecoderLayer",
    ]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, UnlimitedOcrModel):
            embed_std = 1 / math.sqrt(self.config.text_config.hidden_size)
            init.normal_(module.image_newline, mean=0.0, std=embed_std)
        elif isinstance(module, UnlimitedOcrVisionEmbeddings):
            factor = module.config.initializer_factor
            init.normal_(module.class_embedding, mean=0.0, std=module.embed_dim**-0.5 * factor)
            init.normal_(module.position_embedding.weight, std=module.config.initializer_range * factor)
            init.copy_(module.position_ids, torch.arange(module.num_positions).expand((1, -1)))


class UnlimitedOcrSamVisionEncoder(DeepseekOcr2SamVisionEncoder):
    pass


class UnlimitedOcrAttention(CLIPAttention):
    def __init__(self, config: UnlimitedOcrVisionEncoderConfig):
        super().__init__(config)
        # Required for GQA compatibility
        self.num_key_value_groups = 1


class UnlimitedOcrEncoderLayer(CLIPEncoderLayer):
    pass


class UnlimitedOcrVisionEmbeddings(CLIPVisionEmbeddings):
    def __init__(self, config: UnlimitedOcrVisionConfig):
        super().__init__(config)
        del self.patch_embedding

    def interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """
        This method allows to interpolate the pre-trained position encodings, to be able to use the model on higher resolution
        images. This method is also adapted to support torch.jit tracing.

        Adapted from:
        - https://github.com/facebookresearch/dino/blob/de9ee3df6cf39fac952ab558447af1fa1365362a/vision_transformer.py#L174-L194, and
        - https://github.com/facebookresearch/dinov2/blob/e1277af2ba9496fbadf7aec6eba56e8d882d1e35/dinov2/models/vision_transformer.py#L179-L211
        """
        num_patches = embeddings.shape[1] - 1
        position_embedding = self.position_embedding.weight.unsqueeze(0)
        num_positions = position_embedding.shape[1] - 1

        # always interpolate when tracing to ensure the exported model works for dynamic input shapes
        if not torch.jit.is_tracing() and num_patches == num_positions and height == width:
            return self.position_embedding(self.position_ids)

        class_pos_embed = position_embedding[:, :1]
        patch_pos_embed = position_embedding[:, 1:]

        dim = embeddings.shape[-1]

        new_height = height // self.patch_size
        new_width = width // self.patch_size

        sqrt_num_positions = torch_int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(1, sqrt_num_positions, sqrt_num_positions, dim)
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)

        target_dtype = patch_pos_embed.dtype
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.to(torch.float32),
            size=(new_height, new_width),
            mode="bicubic",
            antialias=True,  # different from CLIP
            align_corners=False,
        ).to(target_dtype)

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)

        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def forward(self, patch_embeds: torch.Tensor) -> torch.Tensor:
        r"""
        patch_embeds (`torch.Tensor` of shape `(batch_size, hidden_size, grid_height, grid_width)`):
            The SAM feature map, injected directly as patch embeddings.
        """
        batch_size, _, grid_height, grid_width = patch_embeds.shape
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)

        class_embeds = self.class_embedding.expand(batch_size, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        # always interpolate compared to clip where this can be optional
        embeddings = embeddings + self.interpolate_pos_encoding(
            embeddings, grid_height * self.patch_size, grid_width * self.patch_size
        )
        return embeddings


@auto_docstring(
    custom_intro="""
    The vision encoder from Unlimited OCR without any head or projection on top.
    """
)
class UnlimitedOcrVisionEncoder(CLIPVisionModel):
    main_input_name = "patch_embeds"
    config: UnlimitedOcrVisionEncoderConfig
    _input_embed_layer = AttributeError()
    _can_record_outputs = {
        "hidden_states": UnlimitedOcrEncoderLayer,
        "attentions": UnlimitedOcrAttention,
    }
    _keys_to_ignore_on_load_unexpected = {"patch_embedding"}  # unused

    def __init__(self, config: UnlimitedOcrVisionEncoderConfig):
        super().__init__(config)
        del self.post_layernorm

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(self, patch_embeds: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> BaseModelOutput:
        r"""
        patch_embeds (`torch.Tensor` of shape `(batch_size, hidden_size, grid_height, grid_width)`):
            Patch embeddings.
        """
        hidden_states = self.embeddings(patch_embeds)
        hidden_states = self.pre_layrnorm(hidden_states)
        encoder_outputs = self.encoder(inputs_embeds=hidden_states, **kwargs)
        return BaseModelOutput(last_hidden_state=encoder_outputs.last_hidden_state)


@auto_docstring(custom_intro="Vision model encoding images first with SAM followed by an additional (CLIP) model.")
class UnlimitedOcrVisionModel(DeepseekOcr2VisionModel):
    config: UnlimitedOcrVisionConfig

    def __init__(self, config: UnlimitedOcrVisionConfig):
        super().__init__(config)
        del self.query_768_resolution
        del self.query_1024_resolution

    def forward(self, pixel_values: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> BaseModelOutput:
        r"""
        Example:

        ```python
        >>> import torch
        >>> from transformers import AutoConfig, AutoImageProcessor, AutoModel
        >>> from transformers.image_utils import load_image

        >>> model_id = "baidu/Unlimited-OCR"
        >>> config = AutoConfig.from_pretrained(model_id)
        >>> model = AutoModel.from_pretrained(model_id, config=config.vision_config, device_map="auto")
        >>> image_processor = AutoImageProcessor.from_pretrained(model_id)

        >>> image = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/model_doc/ocr_suggestion_form.jpg")
        >>> inputs = image_processor(images=image, return_tensors="pt").to(model.device, model.dtype)

        >>> with torch.no_grad():
        ...     outputs = model(**inputs)

        >>> # Patch tokens without class tokens (batch_size, height * width, vision_hidden_size + sam_hidden_size)
        >>> patch_tokens = outputs.last_hidden_state
        ```"""

        sam_outputs = self.sam_encoder(pixel_values, **kwargs)
        residual = sam_outputs.last_hidden_state

        vision_encoder_outputs = self.vision_encoder(residual, **kwargs)
        hidden_states = vision_encoder_outputs.last_hidden_state

        residual = residual.flatten(2).transpose(1, 2)
        hidden_states = torch.cat([hidden_states[:, 1:], residual], dim=-1)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=vision_encoder_outputs.hidden_states,
            attentions=vision_encoder_outputs.attentions,
        )


class UnlimitedOcrTextPreTrainedModel(DeepseekOcr2TextPreTrainedModel):
    pass


class UnlimitedOcrDynamicReferenceSlidingWindowLayer(DynamicSlidingWindowLayer):
    """Reference sliding-window attention (R-SWA) cache layer that keeps all prefill tokens and applies a
    sliding window to all decoded tokens.

    Once ``sliding_window`` decode tokens have accumulated, the oldest decode tokens are evicted and
    replaced by the most recent ones. The prefill tokens always remain in the cache.

    The states of the first ``update`` are the prefill states, unless their length is declared upfront with
    ``set_prefill_length``, which is required when the prefill spans several ``update`` calls, e.g. for chunked
    prefill.
    """

    _layer_type = "reference_sliding_attention"

    def __init__(self, sliding_window: int | None = None, **kwargs):
        super().__init__(sliding_window=sliding_window, **kwargs)
        self.prefill_length: int | None = None
        self.prefill_cumulative_length: int = 0
        self.prefill_keys: torch.Tensor | None = None
        self.prefill_values: torch.Tensor | None = None

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Lazy initialization
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        # Prefill
        if self.prefill_length is None or self.prefill_cumulative_length < self.prefill_length:
            kv_length = key_states.shape[-2]

            if self.prefill_length is None:
                self.prefill_length = self.prefill_cumulative_length + kv_length

            prefill_kv_length = min(kv_length, self.prefill_length - self.prefill_cumulative_length)
            self.prefill_cumulative_length += prefill_kv_length

            self.prefill_keys = torch.cat([self.prefill_keys, key_states[..., :prefill_kv_length, :]], dim=-2)
            self.prefill_values = torch.cat([self.prefill_values, value_states[..., :prefill_kv_length, :]], dim=-2)

            if prefill_kv_length == kv_length:
                return self.prefill_keys, self.prefill_values

            # Old speculative methods can draft tokens before prefill is complete
            key_states = key_states[..., prefill_kv_length:, :]
            value_states = value_states[..., prefill_kv_length:, :]

        sliding_key_states, sliding_value_states = super().update(key_states=key_states, value_states=value_states)
        full_key_states = torch.cat([self.prefill_keys, sliding_key_states], dim=-2)
        full_value_states = torch.cat([self.prefill_values, sliding_value_states], dim=-2)
        return full_key_states, full_value_states

    def lazy_initialization(self, key_states, value_states):
        super().lazy_initialization(key_states, value_states)
        self.prefill_keys = torch.empty_like(self.keys)
        self.prefill_values = torch.empty_like(self.values)

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return the length and offset of the cache, used to generate the attention mask"""
        # Prefill
        if self.prefill_length is None or self.prefill_cumulative_length < self.prefill_length:
            kv_offset = 0
            kv_length = self.prefill_cumulative_length + query_length
        # Decode
        else:
            kv_length, kv_offset = super().get_mask_sizes(query_length)
            kv_length += self.prefill_length

        # Returned kv_offset is with respect to sliding window keys.
        # Remove kv_offset from kv_idx to retrieve the prefill indices.
        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        return self.prefill_cumulative_length + super().get_seq_length()

    def get_max_length(self) -> int:
        """Return the maximum cache shape of the cache"""
        if self.prefill_length is None:
            return -1
        return self.prefill_length + self.sliding_window

    def set_prefill_length(self, prefill_length: int) -> None:  # trf-ignore: TRF033
        """Declare how many leading tokens are prefill states, before they are cached."""
        if self.prefill_length is None:
            self.prefill_length = prefill_length

    def reset(self) -> None:
        super().reset()
        if self.is_initialized:
            self.prefill_keys.zero_()
            self.prefill_values.zero_()
        self.prefill_length = None
        self.prefill_cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorders this layer's cache for beam search."""
        # Sliding window
        if self.cumulative_length > 0:
            super().reorder_cache(beam_idx)

        # Prefill
        if self.prefill_cumulative_length > 0:
            self.prefill_keys = self.prefill_keys.index_select(0, beam_idx.to(self.prefill_keys.device))
            self.prefill_values = self.prefill_values.index_select(0, beam_idx.to(self.prefill_values.device))

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer. This will also restrict the size of the cached states back to their
        minimal working size, i.e. `sliding_window - 1` if they reached the sliding window length. This means that `crop(0)` will not
        necessarily always be a no-op, as it may still remove useless states (i.e. states that are not needed for the next `forward`).
        """
        if tokens_to_remove > 0:
            raise ValueError(
                f"Calling `crop` with a positive value (`{tokens_to_remove}`) is not supported. "
                "Please use a negative integer to remove that number of tokens from the cache instead."
            )

        tokens_to_remove = abs(tokens_to_remove)
        sliding_tokens_to_remove = min(tokens_to_remove, self.cumulative_length)
        prefill_tokens_to_remove = tokens_to_remove - sliding_tokens_to_remove

        # Only call `super().crop` if we already exceeded the sliding window length
        # as super checks `self.get_seq_length()` which includes the prefill tokens.
        if self.cumulative_length >= self.sliding_window:
            super().crop(-sliding_tokens_to_remove)
        elif sliding_tokens_to_remove > 0:
            DynamicLayer.crop(self, -sliding_tokens_to_remove)
            self.cumulative_length -= sliding_tokens_to_remove

        if prefill_tokens_to_remove > 0:
            new_prefill_length = max(self.prefill_cumulative_length - prefill_tokens_to_remove, 0)
            self.prefill_keys = self.prefill_keys[..., :new_prefill_length, :]
            self.prefill_values = self.prefill_values[..., :new_prefill_length, :]
            self.prefill_cumulative_length = new_prefill_length


class UnlimitedOcrStaticReferenceSlidingWindowLayer(StaticLayer):
    """
    A static cache layer that stores the key and value states as static tensors of shape
    `[batch_size, num_heads, min(max_cache_len, prefill_length + sliding_window), head_dim]`.
    It lazily allocates its full backing tensors, and then mutates them in-place.
    Built for `torch.compile` support.

    The backing buffer is split in two regions: slots ``[0, prefill_length)`` hold the prefill (reference) slots
    that are never eviced from the cache. Slots ``[prefill_length, prefill_length + sliding_window)`` hold the
    sliding window decode slots where the oldest entries are always replaced by the newest ones.

    The states of the first ``update`` are the prefill states, unless their length is declared upfront with
    ``set_prefill_length``, which is required when the prefill spans several ``update`` calls, e.g. for chunked
    prefill.

    Args:
        max_cache_len (`int`):
            Maximum number of tokens that can be stored, used for tensor preallocation.
        sliding_window (`int`):
            The size of the sliding window.
    """

    _layer_type = "reference_sliding_attention"
    is_sliding = True

    def __init__(self, max_cache_len: int, sliding_window: int, **kwargs):
        super().__init__(max_cache_len=min(max_cache_len, sliding_window))
        self.sliding_window = self.max_cache_len
        self.cumulative_length_int = 0
        self.prefill_max_cache_len = max_cache_len - self.sliding_window
        self.prefill_length: int | None = None
        self.prefill_cumulative_length: int = 0
        self.prefill_keys: torch.Tensor | None = None
        self.prefill_values: torch.Tensor | None = None

        # all_keys and all_values are contiguous buffers that hold the full cache to keep dynamo addresses static.
        # prefill_keys, prefill_values, keys, and values are views of the buffers:
        # all_keys = [prefill_keys, keys]
        # all_values = [prefill_values, values]
        self.all_keys: torch.Tensor | None = None
        self.all_values: torch.Tensor | None = None

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update the key and value caches in-place, and return the necessary keys and value states.

        Args:
            key_states (`torch.Tensor`): The new key states to cache.
            value_states (`torch.Tensor`): The new value states to cache.

        Returns:
            tuple[`torch.Tensor`, `torch.Tensor`]: The key and value states.
        """
        # Lazy initialization
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        # Prefill
        if self.prefill_length is None or self.prefill_cumulative_length < self.prefill_length:
            kv_length = key_states.shape[-2]

            if self.prefill_length is None:
                self.prefill_length = min(self.prefill_max_cache_len, self.prefill_cumulative_length + kv_length)

            # Resize buffer if necessary
            if self.prefill_keys.shape[-2] != self.prefill_length:
                self._allocate_key_value_buffers(self.prefill_length, copy_existing=True)

            prefill_kv_length = min(kv_length, self.prefill_length - self.prefill_cumulative_length)
            prefill_key_states = key_states[..., :prefill_kv_length, :]
            prefill_value_states = value_states[..., :prefill_kv_length, :]

            cache_position = torch.arange(prefill_kv_length, device=self.device) + self.prefill_cumulative_length
            try:
                self.prefill_keys.index_copy_(2, cache_position, prefill_key_states)
                self.prefill_values.index_copy_(2, cache_position, prefill_value_states)
            except NotImplementedError:
                # Fallback for devices like MPS where index_copy_ might not be supported.
                self.prefill_keys[:, :, cache_position] = prefill_key_states
                self.prefill_values[:, :, cache_position] = prefill_value_states

            self.prefill_cumulative_length += prefill_kv_length

            if prefill_kv_length == kv_length:
                return self.all_keys, self.all_values

            # Old speculative methods can draft tokens before prefill is complete
            key_states = key_states[..., prefill_kv_length:, :]
            value_states = value_states[..., prefill_kv_length:, :]

        # Decode
        sliding_keys, sliding_values = self._update_sliding_states(key_states, value_states)

        # The parent returned the original buffers
        if sliding_keys is self.keys:
            return self.all_keys, self.all_values

        # The parent returned concatenated full_key_states/full_value_states
        return (
            torch.cat((self.prefill_keys, sliding_keys), dim=-2),
            torch.cat((self.prefill_values, sliding_values), dim=-2),
        )

    def _update_sliding_states(self, key_states, value_states):
        # Reference slots and decode slots share a buffer. Keep decode states left-aligned so their
        # offset never shifts the permanent reference slots into negative (unwritten) mask positions.
        length = key_states.shape[-2]
        current_length = self.cumulative_length_int
        self.cumulative_length_int += length
        if current_length + length <= self.max_cache_len:
            positions = torch.arange(length, device=self.device) + self.cumulative_length
            self.keys[:, :, positions] = key_states
            self.values[:, :, positions] = value_states
            self.cumulative_length.add_(length)
            return self.keys, self.values

        if current_length >= self.max_cache_len and length == 1:
            # Tensor indexing prevents unsafe shift/copy fusion (pytorch/pytorch#159855).
            keys, values = self.keys.roll(-1, dims=-2), self.values.roll(-1, dims=-2)
            index = torch.tensor([-1], dtype=torch.long, device=self.device)
            keys[:, :, index] = key_states
            values[:, :, index] = value_states
            self.keys.copy_(keys)
            self.values.copy_(values)
            return self.keys, self.values

        start = 1 if current_length >= self.max_cache_len else 0
        end = min(current_length, self.max_cache_len)
        keys = torch.cat((self.keys[:, :, start:end, :], key_states), dim=-2)
        values = torch.cat((self.values[:, :, start:end, :], value_states), dim=-2)
        self.keys.copy_(keys[:, :, -self.max_cache_len :, :])
        self.values.copy_(values[:, :, -self.max_cache_len :, :])
        return keys, values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return the length and offset of the cache, used to generate the attention mask"""
        # Prefill
        if self.prefill_length is None or self.prefill_cumulative_length < self.prefill_length:
            kv_offset = 0
            prefill_length = (
                min(self.prefill_max_cache_len, self.prefill_cumulative_length + query_length)
                if self.prefill_length is None
                else self.prefill_length
            )
            kv_length = max(
                prefill_length + self.sliding_window,
                # Query exceeds prefill and maybe also sliding window
                self.prefill_cumulative_length + self.cumulative_length_int + query_length,
            )
        # Decode
        else:
            kv_offset = max(self.cumulative_length_int - self.sliding_window + 1, 0)
            if self.cumulative_length_int >= self.sliding_window:
                kv_length = self.sliding_window + query_length - 1
            else:
                kv_length = max(self.sliding_window, self.cumulative_length_int + query_length)
            kv_length += self.prefill_length

        # Returned kv_offset is with respect to sliding window keys.
        # Remove kv_offset from kv_idx to retrieve the prefill indices.
        return kv_length, kv_offset

    def get_max_length(self) -> int:
        """Return the maximum cache shape of the cache"""
        max_cache_len = self.prefill_max_cache_len + self.max_cache_len
        if self.prefill_length is None:
            return max_cache_len
        return min(max_cache_len, self.prefill_length + self.sliding_window)

    def get_seq_length(self) -> int:
        return self.prefill_cumulative_length + self.cumulative_length_int

    def set_prefill_length(self, prefill_length: int) -> None:  # trf-ignore: TRF033
        """Declare how many leading tokens are prefill states, before they are cached."""
        if self.prefill_length is None:
            self.prefill_length = min(prefill_length, self.prefill_max_cache_len)

    def restrict_compile_config(self, compile_config: CompileConfig, warnings: bool = True) -> CompileConfig:
        # The window is tracked with a python int, so a static graph would be re-compiled every forward
        if compile_config.dynamic is False:
            if warnings:
                logger.warning(
                    f"{self.__class__.__name__} will re-compile every forward with `dynamic=False`. We overrode the compile_config with "
                    "`dynamic=True`"
                )
            compile_config.dynamic = True
        return compile_config

    def reset(self) -> None:
        super().reset()
        self.cumulative_length_int = 0
        if self.is_initialized:
            # This also zeros the self.prefill_keys, self.keys, etc. views
            self.all_keys.zero_()
            self.all_values.zero_()
        self.prefill_length = None
        self.prefill_cumulative_length = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.batch_size, self.num_heads = key_states.shape[:2]
        self.v_head_dim = value_states.shape[-1]
        self.k_head_dim = key_states.shape[-1]

        self.cumulative_length = self.cumulative_length.to(self.device)
        if not is_torchdynamo_compiling():
            torch._dynamo.mark_static_address(self.cumulative_length)

        prefill_length = key_states.shape[-2] if self.prefill_length is None else self.prefill_length
        self._allocate_key_value_buffers(min(self.prefill_max_cache_len, prefill_length))

        self.is_initialized = True

    def _allocate_key_value_buffers(self, prefill_length: int, copy_existing: bool = False) -> None:
        """(Re)allocate static key value buffers."""
        total_length = prefill_length + self.sliding_window
        new_all_keys = torch.zeros(
            (self.batch_size, self.num_heads, total_length, self.k_head_dim), dtype=self.dtype, device=self.device
        )
        new_all_values = torch.zeros(
            (self.batch_size, self.num_heads, total_length, self.v_head_dim), dtype=self.dtype, device=self.device
        )
        if copy_existing:
            old_length = self.all_keys.shape[-2]
            new_all_keys[:, :, :old_length, :].copy_(self.all_keys)
            new_all_values[:, :, :old_length, :].copy_(self.all_values)
        self.all_keys = new_all_keys
        self.all_values = new_all_values

        # Views into all_keys/all_values
        self.prefill_keys = self.all_keys[:, :, :prefill_length, :]
        self.prefill_values = self.all_values[:, :, :prefill_length, :]
        self.keys = self.all_keys[:, :, prefill_length:, :]
        self.values = self.all_values[:, :, prefill_length:, :]

        if not is_torchdynamo_compiling():
            torch._dynamo.mark_static_address(self.all_keys)
            torch._dynamo.mark_static_address(self.all_values)
            torch._dynamo.mark_static_address(self.prefill_keys)
            torch._dynamo.mark_static_address(self.prefill_values)
            torch._dynamo.mark_static_address(self.keys)
            torch._dynamo.mark_static_address(self.values)

    @property
    def is_croppable(self) -> bool:
        """
        Whether `crop` can put this layer back as it was.
        """
        # We don't know yet, so let's be extra careful
        if self.prefill_length is None:
            return False
        return self.prefill_max_cache_len <= self.prefill_length


def create_reference_sliding_window_causal_mask(
    config: PreTrainedConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache: Cache | None,
    position_ids: torch.Tensor | None = None,
    or_mask_function: Callable | None = None,
    and_mask_function: Callable | None = None,
    block_sequence_ids: torch.Tensor | None = None,
    layer_idx: int | None = None,
    allow_is_causal_skip: bool = False,
) -> torch.Tensor | BlockMask | None:
    layer = None
    if cache is not None:
        layer = next((layer for layer in cache.layers if layer._layer_type == "reference_sliding_attention"), None)

    if layer is None:
        prefill_length = float("inf")
        kv_offset = 0
    else:
        # A layer that is still prefilling has no reference states yet, all its states are prefill states
        prefill_length = float("inf") if layer.prefill_length is None else layer.prefill_length
        _, kv_offset = layer.get_mask_sizes(query_length=inputs_embeds.shape[1])

    def prefill_overlay(batch_idx, head_idx, q_idx, kv_idx):
        # Remove kv_offset to retrieve the kv_index with respect to prefill
        return kv_idx - kv_offset < prefill_length

    prefill_mask_function = and_masks(causal_mask_function, prefill_overlay)

    # Workaround in case an or_mask_function is passed as prefill_mask_function
    # is also an or mask.
    if or_mask_function is not None:
        prefill_mask_function = or_masks(prefill_mask_function, or_mask_function)

    # Flash Attention attends to the whole cache (the prefill and the last window), which is right unless several
    # tokens follow the prefill in one forward: the overlay is kept then, so that Flash Attention raises
    prefill_cumulative_length = 0 if layer is None else layer.prefill_cumulative_length
    num_tokens_after_prefill = inputs_embeds.shape[1] - (prefill_length - prefill_cumulative_length)
    if is_flash_attention_requested(config) and num_tokens_after_prefill <= 1:
        prefill_mask_function = or_mask_function

    return create_sliding_window_causal_mask(
        config=config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        cache=cache,
        position_ids=position_ids,
        or_mask_function=prefill_mask_function,
        and_mask_function=and_mask_function,
        block_sequence_ids=block_sequence_ids,
        layer_idx=layer_idx,
        allow_is_causal_skip=allow_is_causal_skip,
    )


class UnlimitedOcrTextModel(DeepseekOcr2TextModel):
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        # It may already have been prepared by, e.g., `generate`
        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }

            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "reference_sliding_attention": create_reference_sliding_window_causal_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[layer_idx]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )


@auto_docstring(
    custom_intro="""
    The UnlimitedOcr model which consists of a vision backbone and a language model.
    """
)
class UnlimitedOcrModel(DeepseekOcr2Model):
    _keys_to_ignore_on_load_unexpected = {"lm_head"}  # unused and untied weight in original checkpoint

    def __init__(self, config: UnlimitedOcrConfig):
        super().__init__(config)
        self.multi_modal_projector = nn.Linear(
            # trf-ignore: TRF030
            config.vision_config.sam_config.downsample_channels[-1] + config.vision_config.encoder_config.hidden_size,
            config.text_config.hidden_size,
        )
        self.image_newline = nn.Parameter(torch.empty(config.text_config.hidden_size))

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        pixel_values_local: torch.Tensor | None = None,
        num_local_patches: list[int] | None = None,
        patches_grid: list[list[int]] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> "UnlimitedOcrModelOutputWithPooling":
        r"""
        pixel_values_local (`torch.Tensor` of shape `(total_patches, 3, height, width)`, *optional*):
            All local patches flattened across the batch, `None` or empty if no local views.
        num_local_patches (`list[int]`, *optional*):
            Number of local patches per image, e.g. `[6, 0, 4]`.
        patches_grid (`list[list[int]]`, *optional*):
            The patches grid `(num_columns, num_rows)` per image. Required if any image has local patches.
        """
        batch_size = pixel_values.shape[0]

        global_vision_outputs = self.vision_tower(pixel_values, **kwargs)
        global_features = self.multi_modal_projector(global_vision_outputs.last_hidden_state)

        local_outputs = {}
        if pixel_values_local is not None and pixel_values_local.shape[0] > 0:
            local_vision_outputs = self.vision_tower(pixel_values_local, **kwargs)
            all_local_features = self.multi_modal_projector(local_vision_outputs.last_hidden_state)
            per_image_local = torch.split(all_local_features, num_local_patches, dim=0)
            local_outputs = {
                "local_last_hidden_state": local_vision_outputs.last_hidden_state,
                "local_hidden_states": local_vision_outputs.hidden_states,
                "local_attentions": local_vision_outputs.attentions,
            }
        else:
            per_image_local = [None] * batch_size

        hidden_size = global_features.shape[-1]
        newline = self.image_newline[None, None, :].to(global_features.device)
        num_queries_global = int(global_features.shape[1] ** 0.5)

        # Different from DeepseekOcr2: each row of image patches gets a newline token appended.
        all_features = []
        view_separator = self.view_separator.to(global_features.device).unsqueeze(0)
        for idx in range(batch_size):
            global_grid = global_features[idx].reshape(num_queries_global, num_queries_global, hidden_size)
            global_grid = torch.cat([global_grid, newline.expand(num_queries_global, 1, hidden_size)], dim=1)
            global_flat = global_grid.reshape(-1, hidden_size)

            local_features = per_image_local[idx]
            if local_features is not None and local_features.shape[0] > 0:
                num_columns, num_rows = patches_grid[idx]
                num_queries_local = int(local_features.shape[1] ** 0.5)
                local_grid_shape = (num_rows * num_queries_local, -1, hidden_size)
                local_grid = local_features.reshape(
                    num_rows, num_columns, num_queries_local, num_queries_local, hidden_size
                )
                local_grid = local_grid.transpose(1, 2).reshape(local_grid_shape)
                local_grid = torch.cat([local_grid, newline.expand(local_grid_shape)], dim=1)
                local_flat = local_grid.reshape(-1, hidden_size)
                all_features.append(torch.cat([local_flat, global_flat, view_separator], dim=0))
            else:
                all_features.append(torch.cat([global_flat, view_separator], dim=0))

        return UnlimitedOcrModelOutputWithPooling(
            last_hidden_state=global_vision_outputs.last_hidden_state,
            pooler_output=all_features,
            hidden_states=global_vision_outputs.hidden_states,
            attentions=global_vision_outputs.attentions,
            **local_outputs,
        )

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_local: torch.Tensor | None = None,
        num_local_patches: list[int] | None = None,
        patches_grid: list[list[int]] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | UnlimitedOcrModelOutputWithPast:
        r"""
        pixel_values_local (`torch.Tensor`, *optional*):
            Local patch pixel values of shape `(total_patches, 3, H, W)`.
        num_local_patches (`list[int]`, *optional*):
            Number of local patches per image in the batch.
        patches_grid (`list[list[int]]`, *optional*):
            The patches grid `(num_columns, num_rows)` per image.
        """
        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values, pixel_values_local, num_local_patches, patches_grid, return_dict=True
            )

        if mm_encoder_outputs.get("image") is not None:
            image_features = mm_encoder_outputs["image"].pooler_output
            image_features = torch.cat(image_features, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            special_image_mask = self.get_placeholder_mask(input_ids, inputs_embeds, image_features)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        outputs = self.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )

        return UnlimitedOcrModelOutputWithPast(**outputs, image_outputs=mm_encoder_outputs.get("image"))


# Cannot inherit from XYZForConditionalGeneration as this results in MRO clashes between GenerationMixin
# and UnlimitedOcrGenerationMixin. Cannot change the inheritance order as this breaks modular generation.
@auto_docstring
class UnlimitedOcrForConditionalGeneration(UnlimitedOcrPreTrainedModel, UnlimitedOcrGenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}

    def __init__(self, config: UnlimitedOcrConfig):
        super().__init__(config)
        self.model = UnlimitedOcrModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        pixel_values_local: torch.Tensor | None = None,
        num_local_patches: list[int] | None = None,
        patches_grid: list[list[int]] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.Tensor` of shape `(batch_size, 3, height, width)`):
            The tensors corresponding to the global view input images.
        pixel_values_local (`torch.Tensor` of shape `(total_patches, 3, height, width)`, *optional*):
            All local patches flattened across the batch, `None` or empty if no local views.
        num_local_patches (`list[int]`, *optional*):
            Number of local patches per image, e.g. `[6, 0, 4]`.
        patches_grid (`list[list[int]]`, *optional*):
            The patches grid `(num_columns, num_rows)` per image. Required if any image has local patches.
        """
        return self.model.get_image_features(
            pixel_values=pixel_values,
            pixel_values_local=pixel_values_local,
            num_local_patches=num_local_patches,
            patches_grid=patches_grid,
            **kwargs,
        )

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_local: torch.Tensor | None = None,
        num_local_patches: list[int] | None = None,
        patches_grid: list[list[int]] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | UnlimitedOcrCausalLMOutputWithPast:
        r"""
        pixel_values_local (`torch.Tensor`, *optional*):
            Local patch pixel values of shape `(total_patches, 3, H, W)`.
        num_local_patches (`list[int]`, *optional*):
            Number of local patches per image in the batch.
        patches_grid (`list[list[int]]`, *optional*):
            The patches grid `(num_columns, num_rows)` per image.

        Example single-page OCR:

        ```python
        >>> from transformers import AutoProcessor, AutoModelForImageTextToText

        >>> model = AutoModelForImageTextToText.from_pretrained("baidu/Unlimited-OCR", device_map="auto")
        >>> processor = AutoProcessor.from_pretrained("baidu/Unlimited-OCR")

        >>> image = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/model_doc/ocr_suggestion_form.jpg"
        >>> messages = [
        ...     {
        ...         "role": "user",
        ...         "content": [{"type": "image", "url": image}, {"type": "text", "text": "document parsing."}],
        ...     }
        ... ]
        >>> inputs = processor.apply_chat_template(
        ...     messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ... ).to(model.device, model.dtype)

        >>> output = model.generate(**inputs)
        >>> processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        >>> # image [383, 87, 497, 171]\ntext [333, 201, 558, 230]R&D QUALITY IMPROVEMENT\nSUGGESTION/SOLUTION FORM...
        ```

        Example multi-page OCR:

        ```python
        >>> from transformers import AutoProcessor, AutoModelForImageTextToText

        >>> model = AutoModelForImageTextToText.from_pretrained("baidu/Unlimited-OCR", device_map="auto")
        >>> processor = AutoProcessor.from_pretrained("baidu/Unlimited-OCR")

        >>> page1 = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/model_doc/ocr_suggestion_form.jpg"
        >>> page2 = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/model_doc/ocr_receipt.jpeg"

        >>> messages = [
        ...     {
        ...         "role": "user",
        ...         "content": [{"type": "image", "url": page} for page in [page1, page2]]
        ...         + [{"type": "text", "text": "Multi page parsing."}],
        ...     }
        ... ]
        >>> inputs = processor.apply_chat_template(
        ...     messages,
        ...     add_generation_prompt=True,
        ...     tokenize=True,
        ...     return_dict=True,
        ...     return_tensors="pt",
        ...     processor_kwargs={"crop_to_patches": False},
        ... ).to(model.device, model.dtype)

        >>> output = model.generate(
        ...     **inputs,
        ...     no_repeat_ngram_window_size=1024,
        ... )
        >>> processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        >>> # <PAGE>image [382, 87, 489, 174]\ntitle [333, 201, 556, 230]R&D QUALITY IMPROVEMENT\nSUGGESTION/SCLUTION FORM...
        ```"""
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_local=pixel_values_local,
            num_local_patches=num_local_patches,
            patches_grid=patches_grid,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = outputs[0]
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )

        return UnlimitedOcrCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "UnlimitedOcrConfig",
    "UnlimitedOcrTextConfig",
    "UnlimitedOcrVisionConfig",
    "UnlimitedOcrVisionEncoderConfig",
    "UnlimitedOcrSamVisionConfig",
    "UnlimitedOcrForConditionalGeneration",
    "UnlimitedOcrImageProcessor",
    "UnlimitedOcrModel",
    "UnlimitedOcrPreTrainedModel",
    "UnlimitedOcrProcessor",
    "UnlimitedOcrTextModel",
    "UnlimitedOcrTextPreTrainedModel",
    "UnlimitedOcrVisionModel",
]
