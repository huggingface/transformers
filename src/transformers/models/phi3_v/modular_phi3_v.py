# Copyright 2026 Microsoft and the HuggingFace Inc. team. All rights reserved.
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
from dataclasses import fields

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torchvision.transforms.v2 import functional as tvF

from ... import initialization as init
from ...activations import ACT2FN
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...generation import GenerationMixin
from ...image_processing_backends import TorchvisionBackend
from ...image_processing_utils import BatchFeature
from ...image_transforms import group_images_by_shape, reorder_images
from ...image_utils import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, ImageInput, PILImageResampling, SizeDict
from ...modeling_outputs import BaseModelOutputWithPooling
from ...modeling_utils import PreTrainedModel
from ...processing_utils import ImagesKwargs, MultiModalData, ProcessorMixin, Unpack
from ...utils import TensorType, TransformersKwargs, auto_docstring
from ...utils.deprecation import deprecate_kwarg
from ..auto import CONFIG_MAPPING, AutoConfig, AutoModel
from ..llava_next.configuration_llava_next import LlavaNextConfig
from ..llava_next.modeling_llava_next import (
    LlavaNextForConditionalGeneration,
    LlavaNextModel,
    LlavaNextMultiModalProjector,
    LlavaNextPreTrainedModel,
)


# LongRoPE factors of Phi-3.5-vision-instruct, copied from its `config.json`
PHI3_5_VISION_SHORT_FACTOR = [
    1.08, 1.1, 1.1300000000000001, 1.2800000000000002, 1.3100000000000003, 1.4500000000000004, 1.4500000000000004,
    1.9500000000000008, 2.030000000000001, 2.4299999999999926, 2.5699999999999896, 2.9499999999999815,
    3.729999999999965, 3.869999999999962, 4.189999999999955, 4.43999999999995, 4.6399999999999455, 4.979999999999938,
    5.159999999999934, 5.279999999999932, 5.759999999999922, 5.889999999999919, 5.889999999999919, 5.969999999999917,
    6.089999999999915, 6.2799999999999105, 6.7699999999999, 6.8899999999998975, 7.109999999999893, 7.129999999999892,
    7.179999999999891, 7.289999999999889, 7.339999999999888, 7.559999999999883, 7.619999999999882, 7.69999999999988,
    7.879999999999876, 7.879999999999876, 7.879999999999876, 7.939999999999875, 7.949999999999875, 7.979999999999874,
    8.19999999999987, 8.439999999999864, 8.469999999999864, 8.589999999999861, 8.809999999999857, 8.999999999999853
]  # fmt: skip
PHI3_5_VISION_LONG_FACTOR = [
    1.0800000429153442, 1.1100000143051147, 1.1399999856948853, 1.340000033378601, 1.5899999141693115,
    1.600000023841858, 1.6200000047683716, 2.620000123977661, 3.2300000190734863, 3.2300000190734863,
    4.789999961853027, 7.400000095367432, 7.700000286102295, 9.09000015258789, 12.199999809265137, 17.670000076293945,
    24.46000099182129, 28.57000160217285, 30.420001983642578, 30.840002059936523, 32.590003967285156,
    32.93000411987305, 42.320003509521484, 44.96000289916992, 50.340003967285156, 50.45000457763672, 57.55000305175781,
    57.93000411987305, 58.21000289916992, 60.1400032043457, 62.61000442504883, 62.62000274658203, 62.71000289916992,
    63.1400032043457, 63.1400032043457, 63.77000427246094, 63.93000411987305, 63.96000289916992, 63.970001220703125,
    64.02999877929688, 64.06999969482422, 64.08000183105469, 64.12000274658203, 64.41000366210938, 64.4800033569336,
    64.51000213623047, 64.52999877929688, 64.83999633789062
]  # fmt: skip


@auto_docstring(checkpoint="microsoft/Phi-3.5-vision-instruct")
@strict
class Phi3VConfig(LlavaNextConfig):
    r"""
    Example:

    ```python
    >>> from transformers import Phi3VForConditionalGeneration, Phi3VConfig

    >>> # Initializing a Phi-3.5-vision style configuration
    >>> configuration = Phi3VConfig()

    >>> # Initializing a model from the configuration
    >>> model = Phi3VForConditionalGeneration(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "phi3_v"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="phi3",
            # Phi-3-mini with LongRoPE from 4k to 128k. Loading the checkpoint keeps its legacy `type` next to `rope_type`
            init_kwargs={
                "max_position_embeddings": 131072,
                "sliding_window": 262144,
                "eos_token_id": 2,
                "rope_parameters": {
                    "rope_type": "longrope",
                    "type": "su",
                    "rope_theta": 10000.0,
                    "original_max_position_embeddings": 4096,
                    "short_factor": PHI3_5_VISION_SHORT_FACTOR,
                    "long_factor": PHI3_5_VISION_LONG_FACTOR,
                },
            },
        ),
        "vision_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="clip_vision_model",
            init_kwargs={
                "intermediate_size": 4096,
                "hidden_size": 1024,
                "patch_size": 14,
                "image_size": 336,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "projection_dim": 768,
            },
        ),
    }

    image_token_index: int = 32044
    image_grid_pinpoints = AttributeError()
    image_seq_length = AttributeError()

    def __post_init__(self, **kwargs):
        # Hub configs are flat Phi-3 configs with the vision settings hardcoded in the remote code. They also force
        # `flash_attention_2`, which would override `attn_implementation`
        if self.text_config is None:
            for key in ("_attn_implementation", "embd_layer", "img_processor"):
                kwargs.pop(key, None)
            text_keys = {field.name for field in fields(CONFIG_MAPPING["phi3"])} | {"rope_scaling", "rope_theta"}
            self.text_config = {key: kwargs.pop(key) for key in list(kwargs) if key in text_keys} or None
        PreTrainedConfig.__post_init__(self, **kwargs)


class Phi3VMultiModalProjector(LlavaNextMultiModalProjector):
    def __init__(self, config: Phi3VConfig):
        nn.Module.__init__(self)
        # Projects 2x2 merged vision patches
        self.linear_1 = nn.Linear(
            4 * config.vision_config.hidden_size, config.text_config.hidden_size, bias=config.multimodal_projector_bias
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(
            config.text_config.hidden_size, config.text_config.hidden_size, bias=config.multimodal_projector_bias
        )
        # Learned row newline and separator before the global image, projected like the patches. Shaped like the Hub
        # checkpoints' `sub_GN` and `glb_GN`
        self.image_newline = nn.Parameter(torch.zeros(1, 1, 1, 4 * config.vision_config.hidden_size))
        self.image_separator = nn.Parameter(torch.zeros(1, 1, 4 * config.vision_config.hidden_size))


class Phi3VPreTrainedModel(LlavaNextPreTrainedModel):
    # VLM2Vec-Full also saved the remote image embedding's reference to the text embeddings (vision_embed_tokens.wte)
    _keys_to_ignore_on_load_unexpected = [r"vision_embed_tokens\.wte\."]

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, Phi3VMultiModalProjector):
            init.zeros_(module.image_newline)
            init.zeros_(module.image_separator)


@auto_docstring(
    custom_intro="""
    The Phi-3-vision model which consists of a vision backbone and a language model without language modeling head.
    """
)
class Phi3VModel(LlavaNextModel):
    def __init__(self, config: Phi3VConfig):
        PreTrainedModel.__init__(self, config)
        self.vision_tower = AutoModel.from_config(config.vision_config)
        self.multi_modal_projector = Phi3VMultiModalProjector(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    def pack_image_features(self, **super_kwargs):
        raise AttributeError("Not needed for Phi3V")

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.Tensor,
        vision_feature_layer: int | list[int] | None = None,
        vision_feature_select_strategy: str | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.Tensor` of shape `(total_crops, channels, height, width)`)
            For each image, its global image followed by its crops, concatenated over all images.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`)
            Number of rows and columns of crops of each image.
        vision_feature_layer (`int`, *optional*):
            The index of the layer to select the vision feature.
        vision_feature_select_strategy (`str`, *optional*):
            The feature selection strategy used to select the vision feature from the vision backbone.
            `"default"` removes the CLS token.
        """
        image_outputs = self.vision_tower(pixel_values, return_dict=True, **kwargs)
        image_features = image_outputs.hidden_states[vision_feature_layer]
        if vision_feature_select_strategy == "default":
            image_features = image_features[:, 1:]

        # Merge each 2x2 block of patches into one token and project: (crops, side, side, text hidden size)
        side = self.config.vision_config.image_size // self.config.vision_config.patch_size // 2
        image_features = image_features.view(-1, side, 2, side, 2, image_features.shape[-1])
        image_features = self.multi_modal_projector(image_features.transpose(2, 3).flatten(3))
        newline = self.multi_modal_projector(self.multi_modal_projector.image_newline[0])
        separator = self.multi_modal_projector(self.multi_modal_projector.image_separator[0])

        grids = image_sizes.tolist()
        num_crops = [rows * cols + 1 for rows, cols in grids]
        packed_features = []
        for features, (rows, cols) in zip(torch.split(image_features, num_crops), grids):
            sub_image = (
                features[1:].view(rows, cols, side, side, -1).transpose(1, 2).reshape(rows * side, cols * side, -1)
            )
            sub_image = torch.cat([sub_image, newline.expand(rows * side, -1, -1)], dim=1)
            global_image = torch.cat([features[0], newline.expand(side, -1, -1)], dim=1)
            packed_features.append(torch.cat([sub_image.flatten(0, 1), separator, global_image.flatten(0, 1)]))
        image_outputs.pooler_output = packed_features

        return image_outputs

    def forward(self, **super_kwargs):
        r"""
        pixel_values (`torch.Tensor` of shape `(total_crops, channels, height, width)`, *optional*):
            For each image, its global image followed by its crops, concatenated over all images.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`, *optional*):
            Number of rows and columns of crops of each image.
        vision_feature_select_strategy (`str`, *optional*, defaults to `"default"`):
            The feature selection strategy used to select the vision feature from the vision backbone.
            `"default"` removes the CLS token.
        """
        return super().forward(**super_kwargs)


@auto_docstring(
    custom_intro="""
    The Phi-3-vision model which consists of a vision backbone and a language model.
    """
)
class Phi3VForConditionalGeneration(LlavaNextForConditionalGeneration):
    def get_image_features(self, **super_kwargs):
        r"""
        pixel_values (`torch.Tensor` of shape `(total_crops, channels, height, width)`)
            For each image, its global image followed by its crops, concatenated over all images.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`)
            Number of rows and columns of crops of each image.
        vision_feature_layer (`int`, *optional*):
            The index of the layer to select the vision feature.
        vision_feature_select_strategy (`str`, *optional*):
            The feature selection strategy used to select the vision feature from the vision backbone.
            `"default"` removes the CLS token.
        """
        return super().get_image_features(**super_kwargs)

    def pack_image_features(self, **super_kwargs):
        raise AttributeError("Not needed for Phi3V")

    def forward(self, **super_kwargs):
        r"""
        pixel_values (`torch.Tensor` of shape `(total_crops, channels, height, width)`, *optional*):
            For each image, its global image followed by its crops, concatenated over all images.
        image_sizes (`torch.LongTensor` of shape `(num_images, 2)`, *optional*):
            Number of rows and columns of crops of each image.
        vision_feature_select_strategy (`str`, *optional*, defaults to `"default"`):
            The feature selection strategy used to select the vision feature from the vision backbone.
            `"default"` removes the CLS token.
        """
        return super().forward(**super_kwargs)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def prepare_inputs_for_generation(
        self, input_ids, cache=None, inputs_embeds=None, is_first_iteration=False, **kwargs
    ):
        # Overwritten -- as in `Phi3ForCausalLM`, the cache is recomputed with the long RoPE factors when the sequence
        # first exceeds `original_max_position_embeddings`, and here the images have to be passed again
        if cache and input_ids.shape[1] >= self.config.text_config.original_max_position_embeddings + 1:
            past_length = cache.get_seq_length()
            if past_length <= self.config.text_config.original_max_position_embeddings:
                cache = None
                # Else the forced first iteration feeds the prompt `inputs_embeds`, which lack the generated tokens
                inputs_embeds = inputs_embeds if is_first_iteration else None
                is_first_iteration = True
                kwargs["next_sequence_length"] = None
        return GenerationMixin.prepare_inputs_for_generation(
            self, input_ids, cache=cache, inputs_embeds=inputs_embeds, is_first_iteration=is_first_iteration, **kwargs
        )


class Phi3VImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    num_crops (`int`, *optional*, defaults to `self.num_crops`):
        Maximum number of crops per image. The image is resized to fit this many crops of `size` before cropping.
    """

    num_crops: int


@auto_docstring
class Phi3VImageProcessor(TorchvisionBackend):
    resample = PILImageResampling.BICUBIC
    size = {"height": 336, "width": 336}
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    num_crops = 16
    valid_kwargs = Phi3VImageProcessorKwargs
    model_input_names = ["pixel_values", "image_sizes"]

    def __init__(self, **kwargs: Unpack[Phi3VImageProcessorKwargs]):
        super().__init__(**kwargs)

    @auto_docstring(
        custom_intro="""
        Converts images to RGB, rescales by `1/255`, normalizes with `image_mean` and `image_std`, and returns
        `pixel_values` where each image is a 336x336 global view followed by its 336x336 crops, plus `image_sizes` with
        each image's crop grid.
        """
    )
    def preprocess(self, images: ImageInput, **kwargs: Unpack[Phi3VImageProcessorKwargs]) -> BatchFeature:
        return super().preprocess(images, **kwargs)

    def _validate_preprocess_kwargs(self, **kwargs):
        size = kwargs["size"]
        if not size.height or size.height != size.width:
            raise ValueError(
                f"Phi-3-vision crops are square, so `size` needs equal `height` and `width`, but got {dict(size)}."
            )
        super()._validate_preprocess_kwargs(**kwargs)

    def resize(
        self,
        images: "torch.Tensor",
        size: SizeDict,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        num_crops: int,
        **kwargs,
    ) -> "torch.Tensor":
        """Resize to the largest size with the same aspect ratio that fits `num_crops` crops of `size`."""
        height, width = self.get_resized_size(*images.shape[-2:], num_crops, size.height)
        return super().resize(images, SizeDict(height=height, width=width), resample, **kwargs)

    def pad(self, images: "torch.Tensor", crop_size: int, fill_value: float = 255) -> "torch.Tensor":
        """Pad height and width to multiples of `crop_size`, centered, with white as in the original processor."""
        pad_height, pad_width = -images.shape[-2] % crop_size, -images.shape[-1] % crop_size
        padding = [pad_width // 2, pad_height // 2, pad_width - pad_width // 2, pad_height - pad_height // 2]
        return tvF.pad(images, padding, fill=fill_value)

    def get_resized_size(self, height: int, width: int, num_crops: int, crop_size: int) -> tuple[int, int]:
        """Largest size with the same aspect ratio whose long side is a multiple of `crop_size` that fits `num_crops`."""
        long_side, short_side = max(height, width), min(height, width)
        ratio = long_side / short_side
        scale = 1
        while (scale + 1) * math.ceil((scale + 1) / ratio) <= num_crops:
            scale += 1
        new_long_side = scale * crop_size
        new_short_side = int(new_long_side / ratio)
        return (new_long_side, new_short_side) if height > width else (new_short_side, new_long_side)

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        size: SizeDict,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        num_crops: int,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        crop_size = size.height
        grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=disable_grouping)
        processed_images_grouped = {}
        image_sizes_grouped = {}
        for shape, stacked_images in grouped_images.items():
            # Bilinear as in the original processor. The global image below uses `resample` and the parent's plain
            # resize to `size`, not this crop-fitting override
            stacked_images = self.resize(
                stacked_images, size, resample=PILImageResampling.BILINEAR, num_crops=num_crops
            )
            # White in the images' current range: already rescaled images are padded with the rescaled white
            stacked_images = self.pad(
                stacked_images, crop_size, fill_value=255 if do_rescale else 255 * rescale_factor
            )
            rows, cols = stacked_images.shape[-2] // crop_size, stacked_images.shape[-1] // crop_size
            stacked_images = self.rescale_and_normalize(
                stacked_images, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )

            global_images = super().resize(stacked_images, size, resample=resample, antialias=False)
            crops = stacked_images.unflatten(-1, (cols, crop_size)).unflatten(-3, (rows, crop_size))
            crops = crops.permute(0, 2, 4, 1, 3, 5).flatten(1, 2)
            processed_images_grouped[shape] = torch.cat([global_images[:, None], crops], dim=1)
            image_sizes_grouped[shape] = torch.tensor([[rows, cols]] * len(stacked_images))

        processed_images = reorder_images(processed_images_grouped, grouped_images_index)
        image_sizes = reorder_images(image_sizes_grouped, grouped_images_index)
        return BatchFeature(
            data={"pixel_values": torch.cat(processed_images), "image_sizes": torch.stack(image_sizes)},
            tensor_type=return_tensors,
        )


@auto_docstring
class Phi3VProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer, chat_template=None, **kwargs):
        self.image_token = getattr(tokenizer, "image_token", "<|image|>")
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        super().__init__(image_processor, tokenizer, chat_template=chat_template, **kwargs)

    def _get_num_image_tokens(self, rows: int, cols: int, crop_size: int) -> int:
        side = crop_size // 28  # 14x14 patches, merged 2x2
        # Each row of crops and of the global image ends with a newline, and a separator precedes the global image
        return rows * side * (cols * side + 1) + 1 + side * (side + 1)

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        rows, cols = image_inputs["image_sizes"][image_idx].tolist()
        num_image_tokens = self._get_num_image_tokens(rows, cols, image_inputs["pixel_values"].shape[-1])
        # The original processor tokenized the text after each image separately, starting it with BOS
        return self.image_token * num_image_tokens + self.tokenizer.bos_token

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
            num_crops = images_kwargs["num_crops"]
            crop_size = images_kwargs["size"].height
            num_image_tokens, num_image_patches = [], []
            for image_size in image_sizes:
                height, width = self.image_processor.get_resized_size(*image_size, num_crops, crop_size)
                rows, cols = math.ceil(height / crop_size), math.ceil(width / crop_size)
                num_image_tokens.append(self._get_num_image_tokens(rows, cols, crop_size))
                num_image_patches.append(rows * cols + 1)
            vision_data.update({"num_image_tokens": num_image_tokens, "num_image_patches": num_image_patches})
        return MultiModalData(**vision_data)


__all__ = [
    "Phi3VConfig",
    "Phi3VPreTrainedModel",
    "Phi3VModel",
    "Phi3VForConditionalGeneration",
    "Phi3VImageProcessor",
    "Phi3VProcessor",
]
