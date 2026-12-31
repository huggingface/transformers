# Copyright 2026 Deepseek AI and The HuggingFace Team. All rights reserved.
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torchvision.transforms.v2 import functional as tvF

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...image_processing_backends import TorchvisionBackend
from ...image_processing_utils import BatchFeature, select_best_resolution
from ...image_transforms import divide_to_patches, group_images_by_shape, reorder_images
from ...image_utils import (
    IMAGENET_STANDARD_MEAN,
    IMAGENET_STANDARD_STD,
    ImageInput,
    PILImageResampling,
    SizeDict,
    make_flat_list_of_images,
)
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
)
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import ImagesKwargs, ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import PreTokenizedInput, TextInput
from ...utils import TensorType, TransformersKwargs, auto_docstring, can_return_tuple, logging
from ..auto import AutoConfig, AutoModel
from ..deepseek_ocr2.modeling_deepseek_ocr2 import DeepseekOcr2ForConditionalGeneration, DeepseekOcr2Model
from ..llava.modeling_llava import LlavaPreTrainedModel


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="deepseek-community/deepseek-vl2-small")
@strict
class DeepseekVLV2Config(PreTrainedConfig):
    r"""
    downsample_ratio (`int`, *optional*, defaults to 2):
        Side of the square of neighbouring vision patches that the projector concatenates into one token.

    Example:

    ```python
    >>> from transformers import DeepseekVLV2Config, DeepseekVLV2ForConditionalGeneration

    >>> configuration = DeepseekVLV2Config()
    >>> model = DeepseekVLV2ForConditionalGeneration(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "deepseek_vl_v2"
    sub_configs_defaults = {
        "vision_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="siglip_vision_model",
            # SigLIP so400m/14 at 384 px; DeepSeek-VL2 reads every patch token and never uses the pooling head.
            init_kwargs={
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "image_size": 384,
                "patch_size": 14,
                "vision_use_head": False,
            },
        ),
        "text_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="deepseek_v2",
            # deepseek-vl2-small: MLA without query compression over a 64-expert MoE, DeepSeek-V2 vocabulary.
            init_kwargs={
                "vocab_size": 102400,
                "hidden_size": 2048,
                "intermediate_size": 10944,
                "moe_intermediate_size": 1408,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "first_k_dense_replace": 1,
                "num_experts_per_tok": 6,
                "n_group": 1,
                "topk_group": 1,
                "q_lora_rank": None,
                "max_position_embeddings": 4096,
                "bos_token_id": 100000,
                "eos_token_id": 100001,
            },
        ),
    }

    vision_config: dict | PreTrainedConfig | None = None
    text_config: dict | PreTrainedConfig | None = None
    image_token_id: int = 100003
    downsample_ratio: int = 2
    projector_hidden_act: str = "gelu"
    tie_word_embeddings: bool = False


class DeepseekVLV2MultiModalProjector(nn.Module):
    """
    Merges each `downsample_ratio x downsample_ratio` block of vision patches into one token (zero-padding the grid
    when its side is odd), then maps it to the text hidden size with a two-layer MLP.
    """

    def __init__(self, config: DeepseekVLV2Config):
        super().__init__()
        self.downsample_ratio = config.downsample_ratio
        merged_size = config.vision_config.hidden_size * config.downsample_ratio**2
        self.linear_1 = nn.Linear(merged_size, config.text_config.hidden_size)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(config.text_config.hidden_size, config.text_config.hidden_size)

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        batch_size, num_patches, channels = vision_features.shape
        side = math.isqrt(num_patches)
        grid = vision_features.reshape(batch_size, side, side, channels)
        pad = -side % self.downsample_ratio
        if pad:
            grid = F.pad(grid, (0, 0, 0, pad, 0, pad))
        grid = grid.permute(0, 3, 1, 2)
        merged = F.unfold(grid, kernel_size=self.downsample_ratio, stride=self.downsample_ratio)
        merged = merged.transpose(1, 2)
        return self.linear_2(self.act(self.linear_1(merged)))


@auto_docstring
class DeepseekVLV2PreTrainedModel(LlavaPreTrainedModel):
    # The tile grid of each image sets its token count, so `get_image_features` reads it on the host.
    _can_compile_fullgraph = False

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, DeepseekVLV2Model):
            embed_std = 1 / math.sqrt(self.config.text_config.hidden_size)
            init.normal_(module.image_newline, mean=0.0, std=embed_std)
            init.normal_(module.view_separator, mean=0.0, std=embed_std)


@auto_docstring
class DeepseekVLV2Model(DeepseekOcr2Model):
    def __init__(self, config: DeepseekVLV2Config):
        super().__init__(config)
        self.vision_tower = AutoModel.from_config(config.vision_config)
        self.multi_modal_projector = DeepseekVLV2MultiModalProjector(config)
        # Appended after every row of image tokens, global and local, so the language model sees the 2D layout.
        self.image_newline = nn.Parameter(torch.empty(config.text_config.hidden_size))
        # Sits between the global view and the stitched local tiles.
        self.view_separator = nn.Parameter(torch.empty(config.text_config.hidden_size))
        self.language_model = AutoModel.from_config(config.text_config)

    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        pixel_values_local: torch.Tensor,
        num_local_patches: list[int] | torch.Tensor,
        image_spatial_crop: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.Tensor` of shape `(num_images, 3, image_size, image_size)`):
            The global (whole-image, padded) view of every image.
        pixel_values_local (`torch.Tensor` of shape `(total_tiles, 3, image_size, image_size)`):
            The local tiles of every image, row by row, concatenated across images.
        num_local_patches (`list[int]` or `torch.Tensor`):
            Number of local tiles per image, e.g. `[4, 1, 6]`.
        image_spatial_crop (`torch.Tensor` or `list[list[int]]` of shape `(num_images, 2)`):
            `[width_tiles, height_tiles]` of the local grid of each image.
        """
        # torch.split requires list[int], not Tensor, for per-image variable-length splitting
        if isinstance(num_local_patches, torch.Tensor):
            num_local_patches = num_local_patches.tolist()
        # The tile grid sets how many tokens each image gets, so the output shapes need it on the host.
        image_spatial_crop = image_spatial_crop.tolist()

        global_outputs = self.vision_tower(pixel_values, **kwargs)
        global_features = self.multi_modal_projector(global_outputs.last_hidden_state)
        local_outputs = self.vision_tower(pixel_values_local, **kwargs)
        local_features = self.multi_modal_projector(local_outputs.last_hidden_state)
        per_image_local = torch.split(local_features, num_local_patches, dim=0)

        _, tokens_per_view, hidden_size = global_features.shape
        tokens_per_side = math.isqrt(tokens_per_view)
        newline = self.image_newline.to(global_features.dtype).reshape(1, 1, -1)
        separator = self.view_separator.to(global_features.dtype)

        image_features = []
        for image_idx, (width_tiles, height_tiles) in enumerate(image_spatial_crop):
            global_grid = global_features[image_idx].reshape(tokens_per_side, tokens_per_side, hidden_size)

            # Stitch the row-major tiles of this image into one canvas of tokens.
            local_tiles = per_image_local[image_idx].reshape(
                height_tiles, width_tiles, tokens_per_side, tokens_per_side, hidden_size
            )
            local_tiles = local_tiles.transpose(1, 2)  # (height_tiles, tokens_per_side, width_tiles, ...)
            local_tiles = local_tiles.reshape(
                height_tiles * tokens_per_side, width_tiles * tokens_per_side, hidden_size
            )

            # Add a newline token at the end of every row and a separator between global and local features
            global_tokens = torch.cat([global_grid, newline.expand(tokens_per_side, 1, -1)], dim=1).flatten(0, 1)
            local_tokens = torch.cat([local_tiles, newline.expand(local_tiles.shape[0], 1, -1)], dim=1).flatten(0, 1)
            image_features.append(torch.cat([global_tokens, separator.unsqueeze(0), local_tokens]))

        return BaseModelOutputWithPooling(
            last_hidden_state=global_outputs.last_hidden_state,
            pooler_output=image_features,
            hidden_states=global_outputs.hidden_states,
            attentions=global_outputs.attentions,
        )

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_local: torch.Tensor | None = None,
        num_local_patches: list[int] | torch.Tensor | None = None,
        image_spatial_crop: torch.Tensor | list[list[int]] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MultimodalMoeBaseModelOutputWithPast:
        r"""
        pixel_values_local (`torch.Tensor` of shape `(total_tiles, 3, image_size, image_size)`, *optional*):
            The local tiles of every image, row by row, concatenated across images.
        num_local_patches (`list[int]` or `torch.Tensor`, *optional*):
            Number of local tiles per image, e.g. `[4, 1, 6]`.
        image_spatial_crop (`torch.Tensor` or `list[list[int]]` of shape `(num_images, 2)`, *optional*):
            `[width_tiles, height_tiles]` of the local grid of each image.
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
                pixel_values, pixel_values_local, num_local_patches, image_spatial_crop, return_dict=True
            )

        if mm_encoder_outputs.get("image") is not None:
            image_features = mm_encoder_outputs["image"].pooler_output
            image_features = torch.cat(image_features, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            special_image_mask = self.get_placeholder_mask(input_ids, inputs_embeds, image_features)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        return MultimodalMoeBaseModelOutputWithPast(**outputs, image_outputs=mm_encoder_outputs.get("image"))


@auto_docstring
class DeepseekVLV2ForConditionalGeneration(DeepseekOcr2ForConditionalGeneration):
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        pixel_values_local: torch.Tensor,
        num_local_patches: list[int] | torch.Tensor,
        image_spatial_crop: torch.Tensor | list[list[int]],
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.Tensor` of shape `(num_images, 3, image_size, image_size)`):
            The global (whole-image, padded) view of every image.
        pixel_values_local (`torch.Tensor` of shape `(total_tiles, 3, image_size, image_size)`):
            The local tiles of every image, row by row, concatenated across images.
        num_local_patches (`list[int]` or `torch.Tensor`):
            Number of local tiles per image, e.g. `[4, 1, 6]`.
        image_spatial_crop (`torch.Tensor` or `list[list[int]]` of shape `(num_images, 2)`):
            `[width_tiles, height_tiles]` of the local grid of each image.
        """
        return self.model.get_image_features(
            pixel_values, pixel_values_local, num_local_patches, image_spatial_crop, **kwargs
        )

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_local: torch.Tensor | None = None,
        num_local_patches: list[int] | torch.Tensor | None = None,
        image_spatial_crop: torch.Tensor | list[list[int]] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MultimodalMoeCausalLMOutputWithPast:
        r"""
        pixel_values_local (`torch.Tensor` of shape `(total_tiles, 3, image_size, image_size)`, *optional*):
            The local tiles of every image, row by row, concatenated across images.
        num_local_patches (`list[int]` or `torch.Tensor`, *optional*):
            Number of local tiles per image, e.g. `[4, 1, 6]`.
        image_spatial_crop (`torch.Tensor` or `list[list[int]]` of shape `(num_images, 2)`, *optional*):
            `[width_tiles, height_tiles]` of the local grid of each image.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the language modeling loss. Indices in `[0, ..., config.text_config.vocab_size]`
            or -100 (masked).
        """
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_local=pixel_values_local,
            num_local_patches=num_local_patches,
            image_spatial_crop=image_spatial_crop,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)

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


# The 23 tilings DeepSeek-VL2 was trained with, as [width, height] in pixels (from the checkpoints' processor config).
DEFAULT_CANDIDATE_RESOLUTIONS = [
    [384, 384], [384, 768], [768, 384], [384, 1152], [1152, 384], [384, 1536], [1536, 384], [768, 768],
    [384, 1920], [1920, 384], [384, 2304], [2304, 384], [768, 1152], [1152, 768], [384, 2688], [2688, 384],
    [384, 3072], [3072, 384], [768, 1536], [1536, 768], [384, 3456], [3456, 384], [1152, 1152],
]  # fmt: skip


class DeepseekVLV2ImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    candidate_resolutions (`list[list[int]]`, *optional*):
        Allowed `[width, height]` canvases for the local tiles; per image, the one that keeps the most of the image
        while wasting the least area is chosen.
    crop_to_patches (`bool` or `list[bool]`, *optional*, defaults to `True`):
        Whether to tile each image on its best canvas, for all images or per image. An image that is not tiled
        gets a single local tile, which is what DeepSeek-VL2 does in prompts with more than two images; the
        processor sets this per image from the prompts unless it is passed explicitly.
    background_color (`list[int]`, *optional*, defaults to `[127, 127, 127]`):
        The color used to pad the images, which normalises to zero with the default mean.
    """

    candidate_resolutions: list[list[int]]
    crop_to_patches: bool | list[bool]
    background_color: list[int]


@auto_docstring
class DeepseekVLV2ImageProcessor(TorchvisionBackend):
    resample = PILImageResampling.BICUBIC
    image_mean = IMAGENET_STANDARD_MEAN
    image_std = IMAGENET_STANDARD_STD
    size = {"height": 384, "width": 384}
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    crop_to_patches = True
    candidate_resolutions = DEFAULT_CANDIDATE_RESOLUTIONS
    background_color = [127, 127, 127]
    valid_kwargs = DeepseekVLV2ImageProcessorKwargs
    model_input_names = ["pixel_values", "pixel_values_local", "num_local_patches", "image_spatial_crop"]

    def resize_and_pad(
        self, images: "torch.Tensor", height: int, width: int, resample, background_color: list[int]
    ) -> "torch.Tensor":
        """
        Fit `images` inside `height x width` keeping their aspect ratio, then pad them centred with `background_color`.
        Sizes and offsets are rounded as in `PIL.ImageOps.pad`, which the original model was trained with; the
        floor-split `pad_to_square` moves some images by one pixel.
        """
        image_height, image_width = images.shape[-2:]
        if image_width / image_height > width / height:
            new_height, new_width = round(image_height / image_width * width), width
        else:
            new_height, new_width = height, round(image_width / image_height * height)
        images = self.resize(images, SizeDict(height=new_height, width=new_width), resample=resample)
        top, left = round((height - new_height) * 0.5), round((width - new_width) * 0.5)
        padding = [left, top, width - new_width - left, height - new_height - top]
        return tvF.pad(images, padding=padding, fill=background_color)

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        size: SizeDict,
        resample,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        candidate_resolutions: list[list[int]],
        background_color: list[int],
        crop_to_patches: bool | list[bool] = True,
        **kwargs,
    ) -> BatchFeature:
        # select_best_resolution works on (height, width); the checkpoints store [width, height].
        canvases = [(height, width) for width, height in candidate_resolutions]
        if isinstance(crop_to_patches, bool):
            crop_to_patches = [crop_to_patches] * len(images)
        if len(crop_to_patches) != len(images):
            raise ValueError(f"Got {len(crop_to_patches)} crop_to_patches values for {len(images)} images")
        grouped_images, grouped_crops, grouped_images_index = group_images_by_shape(
            images, crop_to_patches, disable_grouping=disable_grouping
        )
        global_views, local_tiles, spatial_crop = {}, {}, {}
        for shape, stacked_images in grouped_images.items():
            # Global view: the whole image fitted and padded into a single tile.
            global_view = self.resize_and_pad(stacked_images, size.height, size.width, resample, background_color)
            global_views[shape] = self.rescale_and_normalize(
                global_view, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )

            # Local view: every image is cropped into tiles of its best canvas when requested, so we iterate again over
            # same-shape images with the same crop setting and collect the results back in their original order.
            local_tiles[shape], spatial_crop[shape] = [None] * len(stacked_images), [None] * len(stacked_images)
            for crop in set(grouped_crops[shape]):
                crop_indices = [idx for idx, image_crop in enumerate(grouped_crops[shape]) if image_crop == crop]
                canvas_height, canvas_width = size.height, size.width
                if crop:
                    canvas_height, canvas_width = select_best_resolution(tuple(stacked_images.shape[-2:]), canvases)
                canvas = self.resize_and_pad(
                    stacked_images[crop_indices], canvas_height, canvas_width, resample, background_color
                )
                # (batch, num_tiles, channels, tile_height, tile_width), tiles in row-major order
                tiles = torch.stack(divide_to_patches(canvas, patch_size=size.height), dim=1)
                tiles = self.rescale_and_normalize(
                    tiles, do_rescale, rescale_factor, do_normalize, image_mean, image_std
                )
                for batch_idx, idx in enumerate(crop_indices):
                    local_tiles[shape][idx] = tiles[batch_idx]
                    spatial_crop[shape][idx] = [canvas_width // size.width, canvas_height // size.height]

        local_tiles = reorder_images(local_tiles, grouped_images_index)
        return BatchFeature(
            data={
                "pixel_values": reorder_images(global_views, grouped_images_index),
                "pixel_values_local": [image_tile for image_tiles in local_tiles for image_tile in image_tiles],
                "num_local_patches": [len(image_tiles) for image_tiles in local_tiles],
                "image_spatial_crop": reorder_images(spatial_crop, grouped_images_index),
            },
            tensor_type=return_tensors,
        )


@auto_docstring
class DeepseekVLV2Processor(ProcessorMixin):
    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, patch_size=14, downsample_ratio=2):
        r"""
        patch_size (`int`, *optional*, defaults to 14):
            Patch size of the SigLIP vision encoder.
        downsample_ratio (`int`, *optional*, defaults to 2):
            Side of the square of vision patches the projector merges into one image token.
        """
        self.image_token = tokenizer.image_token
        self.image_token_id = tokenizer.image_token_id
        self.patch_size = patch_size
        self.downsample_ratio = downsample_ratio
        super().__init__(image_processor, tokenizer, chat_template=chat_template)

    @auto_docstring
    def __call__(
        self,
        images: ImageInput | None = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature:
        r"""
        Unless `crop_to_patches` is passed, an image is tiled only when its prompt has at most two images, as in the
        original model.
        """
        explicit_crop = "crop_to_patches" in kwargs or "crop_to_patches" in kwargs.get("images_kwargs", {})
        if images is not None and text is not None and not explicit_crop:
            prompts = [text] if isinstance(text, str) else text
            image_counts = [prompt.count(self.image_token) for prompt in prompts]
            kwargs["crop_to_patches"] = [count <= 2 for count in image_counts for _ in range(count)]
        return super().__call__(images=images, text=text, **kwargs)

    def prepare_inputs_layout(self, images=None, text=None, videos=None, audio=None, **kwargs):
        images, text, videos, audio = super().prepare_inputs_layout(
            images=images, text=text, videos=videos, audio=audio, **kwargs
        )
        if images is not None:
            images = make_flat_list_of_images(images)
        return images, text, videos, audio

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> TextInput:
        tile_size = (kwargs.get("size") or self.image_processor.size)["height"]
        tokens_per_side = math.ceil((tile_size // self.patch_size) / self.downsample_ratio)
        width_tiles, height_tiles = image_inputs["image_spatial_crop"][image_idx]
        # Global rows each ending in a newline, one view separator, then the stitched local rows with newlines.
        num_tokens = tokens_per_side * (tokens_per_side + 1) + 1
        num_tokens += (height_tiles * tokens_per_side) * (width_tiles * tokens_per_side + 1)
        return self.image_token * num_tokens


__all__ = [
    "DeepseekVLV2Config",
    "DeepseekVLV2PreTrainedModel",
    "DeepseekVLV2Model",
    "DeepseekVLV2ForConditionalGeneration",
    "DeepseekVLV2ImageProcessor",
    "DeepseekVLV2Processor",
]
