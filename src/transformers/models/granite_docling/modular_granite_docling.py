# Copyright 2026 IBM and The HuggingFace Team. All rights reserved.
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
"""PyTorch GraniteDocling model."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

import numpy as np
import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...image_processing_utils import BatchFeature
from ...image_transforms import group_images_by_shape, reorder_images
from ...image_utils import (
    ImageInput,
    SizeDict,
    is_valid_image,
    make_flat_list_of_images,
    make_nested_list_of_images,
)
from ...masking_utils import create_causal_mask
from ...modeling_multimodal_utils import merge_mm_encoder_outputs
from ...modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    MultimodalEmbeddingOutputWithDeepstackFeatures,
)
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import MultiModalData, ProcessingKwargs, ProcessorMixin, Unpack
from ...utils import TensorType, TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.import_utils import torch_compilable_check
from ...utils.output_capturing import capture_outputs
from ..aria.modeling_aria import AriaCausalLMOutputWithPast, AriaModelOutputWithPast
from ..got_ocr2.image_processing_got_ocr2 import (
    GotOcr2ImageProcessor,
    GotOcr2ImageProcessorKwargs,
    get_optimal_tiled_canvas,
)
from ..got_ocr2.image_processing_pil_got_ocr2 import GotOcr2ImageProcessorPil
from ..granite.configuration_granite import GraniteConfig
from ..granite.modeling_granite import GraniteModel, GranitePreTrainedModel
from ..idefics3.configuration_idefics3 import Idefics3VisionConfig
from ..idefics3.modeling_idefics3 import (
    Idefics3Connector,
    Idefics3ForConditionalGeneration,
    Idefics3Model,
    Idefics3PreTrainedModel,
    Idefics3VisionAttention,
    Idefics3VisionTransformer,
)
from ..idefics3.processing_idefics3 import Idefics3Processor
from ..internvl.modeling_internvl import InternVLMultiModalProjector
from ..siglip.modeling_siglip import SiglipVisionEmbeddings
from ..vit_mae.modeling_vit_mae import build_2d_sinusoidal_position_embedding


logger = logging.get_logger(__name__)


@auto_docstring(
    custom_intro="""
    Configuration of the SigLIP-style vision encoder that embeds every 512x512 tile of a page, and of the connector
    that turns its outputs into image tokens.
    """,
    checkpoint="ibm-granite/granite-docling-v2-500m",
)
@strict
class GraniteDoclingVisionConfig(Idefics3VisionConfig):
    r"""
    out_hidden_size (`int`, *optional*, defaults to 1024):
        Hidden size of the text decoder that the connector projects to.
    scale_factor (`int`, *optional*, defaults to 4):
        Pixel shuffle factor of the connector. Each tile of `(image_size // patch_size) ** 2` vision tokens is
        reduced by `scale_factor ** 2`.
    deepstack_visual_indexes (`list[int]`, *optional*, defaults to `[3, 7, 10]`):
        Indices of the vision encoder layers whose output is projected by the DeepStack mergers. Index 0 is the
        output of the first layer.
    use_fine_route (`bool`, *optional*, defaults to `True`):
        Whether to build the fine connector path, which shuffles pixels by half of `scale_factor` and yields four
        times as many image tokens per tile. The 500M checkpoint has it, the 2B checkpoint does not.

    Example:

    ```python
    >>> from transformers import GraniteDoclingVisionConfig, GraniteDoclingVisionModel

    >>> # Initializing a GraniteDoclingVisionConfig with ibm-granite/granite-docling-v2-500m style configuration
    >>> configuration = GraniteDoclingVisionConfig()

    >>> # Initializing a GraniteDoclingVisionModel (with random weights) from the ibm-granite/granite-docling-v2-500m style configuration
    >>> model = GraniteDoclingVisionModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "granite_docling_vision"

    hidden_size: int = 768
    num_attention_heads: int = 12
    image_size: int | list[int] | tuple[int, int] = 512
    patch_size: int | list[int] | tuple[int, int] = 16
    out_hidden_size: int = 1024
    scale_factor: int = 4
    deepstack_visual_indexes: list[int] | None = None
    use_fine_route: bool = True

    def __post_init__(self, **kwargs):
        if self.deepstack_visual_indexes is None:
            self.deepstack_visual_indexes = [3, 7, 10]
        PreTrainedConfig.__post_init__(**kwargs)


@auto_docstring(checkpoint="ibm-granite/granite-docling-v2-500m")
@strict
class GraniteDoclingTextConfig(GraniteConfig):
    model_type = "granite_docling_text"
    base_config_key = "text_config"

    vocab_size: int = 133800
    hidden_size: int = 1024
    intermediate_size: int = 2048
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int | None = 4
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    pad_token_id: int | None = 100256
    bos_token_id: int | None = 100257
    eos_token_id: int | list[int] | None = 100257
    tie_word_embeddings: bool = True
    embedding_multiplier: float | int = 12.0
    logits_scaling: float | int = 4.0
    residual_multiplier: float | int = 0.263
    attention_multiplier: float | int = 0.015625


@auto_docstring(checkpoint="ibm-granite/granite-docling-v2-500m")
@strict
class GraniteDoclingConfig(PreTrainedConfig):
    r"""
    density_router_hidden_size (`int`, *optional*):
        Hidden size of the density router, which predicts from the vision encoder features whether a page needs the
        fine connector path. No router is built when `None`.
    density_router_threshold (`float`, *optional*, defaults to 0.4):
        Probability above which the density router selects the fine connector path.
    density_router_loss_weight (`float`, *optional*, defaults to 0.1):
        Weight of the density router loss when `router_labels` are given.
    """

    model_type = "granite_docling"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=GraniteDoclingTextConfig),
        "vision_config": SubConfigSpec(config_class=GraniteDoclingVisionConfig),
    }

    text_config: dict | PreTrainedConfig | None = None
    vision_config: dict | PreTrainedConfig | None = None
    image_token_id: int = 100337
    tie_word_embeddings: bool = True
    use_cache: bool = True
    pad_token_id: int | None = 100256
    density_router_hidden_size: int | None = None
    density_router_threshold: float = 0.4
    density_router_loss_weight: float = 0.1

    def validate_architecture(self):
        if self.vision_config.out_hidden_size != self.text_config.hidden_size:
            raise ValueError(
                f"vision_config.out_hidden_size ({self.vision_config.out_hidden_size}) must equal "
                f"text_config.hidden_size ({self.text_config.hidden_size})."
            )
        if self.density_router_hidden_size is not None and not self.vision_config.use_fine_route:
            raise ValueError(
                "The density router selects the fine connector path, it needs `vision_config.use_fine_route=True`."
            )


class GraniteDoclingImageProcessorKwargs(GotOcr2ImageProcessorKwargs):
    r"""
    crop_to_patches (`bool`, *optional*, defaults to `True`):
        Whether to split the page into 512x512 tiles laid out on the grid that best matches its aspect ratio (at
        most 16 tiles per side). Can be overridden by the `crop_to_patches` parameter in the `preprocess` method.
    min_patches (`int`, *optional*, defaults to 1):
        The minimum number of tiles per page. Only has an effect if `crop_to_patches` is set to `True`. Can be
        overridden by the `min_patches` parameter in the `preprocess` method.
    max_patches (`int`, *optional*, defaults to 32):
        The maximum number of tiles per page. Only has an effect if `crop_to_patches` is set to `True`. Can be
        overridden by the `max_patches` parameter in the `preprocess` method.
    dense_max_patches (`int`, *optional*, defaults to 0):
        The maximum number of tiles for the pages the spread rule selects (0 disables the rule). A page is tiled with
        up to `dense_max_patches` tiles instead of `max_patches` when the `max_patches` grid shrinks it below
        `dense_max_scale` and its width/height ratio is above `dense_min_aspect` (and at most `dense_max_aspect` when
        that is set). The checkpoint must have been trained with the same rule.
    dense_max_scale (`float`, *optional*, defaults to 0.0):
        Ratio of the tiled canvas width to the page width at `max_patches` below which a page counts as
        under-resolved. 0 skips this test.
    dense_min_aspect (`float`, *optional*, defaults to 0.0):
        Width/height ratio a page must exceed to get `dense_max_patches`. 0 skips this test.
    dense_max_aspect (`float`, *optional*, defaults to 0.0):
        Width/height ratio a page may not exceed to get `dense_max_patches`, which keeps strips such as single
        formula lines on `max_patches`. 0 means no upper bound.
    """

    dense_max_patches: int
    dense_max_scale: float
    dense_min_aspect: float
    dense_max_aspect: float


@lru_cache(maxsize=10)
def get_all_supported_aspect_ratios(min_image_tiles: int, max_image_tiles: int) -> list[tuple[int, int]]:
    """
    Tile grids allowed between `min_image_tiles` and `max_image_tiles`. Each side stops at 16: the tokenizer only
    has `<row_i_col_j>` markers up to 16x16.
    """
    max_side = min(max_image_tiles, 16)
    ratios = [
        (width, height)
        for width in range(1, max_side + 1)
        for height in range(1, max_side + 1)
        if min_image_tiles <= width * height <= max_image_tiles
    ]
    return sorted(ratios, key=lambda grid: grid[0] * grid[1])


def get_tile_budget(
    original_image_size: tuple[int, int],
    target_tile_size: tuple[int, int],
    min_image_tiles: int,
    max_image_tiles: int,
    dense_max_patches: int = 0,
    dense_max_scale: float = 0.0,
    dense_min_aspect: float = 0.0,
    dense_max_aspect: float = 0.0,
) -> int:
    """
    The maximum number of tiles of one page: `dense_max_patches` when the page is under-resolved at `max_image_tiles`
    (tiled canvas width / page width below `dense_max_scale`) and its width/height ratio lies in (`dense_min_aspect`,
    `dense_max_aspect`], otherwise `max_image_tiles`. Newspaper spreads and large landscape scans are the pages this
    selects.
    """
    if not dense_max_patches or (dense_max_scale <= 0 and dense_min_aspect <= 0):
        return max_image_tiles
    original_height, original_width = original_image_size
    if original_height <= 0 or original_width <= 0:
        return max_image_tiles
    aspect_ratio = original_width / original_height
    if dense_min_aspect > 0 and not aspect_ratio > dense_min_aspect:
        return max_image_tiles
    if dense_max_aspect > 0 and aspect_ratio > dense_max_aspect:
        return max_image_tiles
    if dense_max_scale > 0:
        num_columns, _ = get_optimal_tiled_canvas(
            original_image_size, target_tile_size, min_image_tiles, max_image_tiles
        )
        if not num_columns * target_tile_size[1] / original_width < dense_max_scale:
            return max_image_tiles
    return dense_max_patches


def get_page_max_patches(
    height: int,
    width: int,
    size: SizeDict | dict,
    crop_to_patches: bool,
    min_patches: int,
    max_patches: int,
    dense_max_patches: int = 0,
    dense_max_scale: float = 0.0,
    dense_min_aspect: float = 0.0,
    dense_max_aspect: float = 0.0,
) -> int:
    """
    The most tiles a page may be split into: 1 when pages are not split, `dense_max_patches` when the spread rule
    selects the page, otherwise `max_patches`.
    """
    if not crop_to_patches or max_patches <= 1:
        return 1
    return get_tile_budget(
        (height, width),
        (size["height"], size["width"]),
        min_patches,
        max_patches,
        dense_max_patches,
        dense_max_scale,
        dense_min_aspect,
        dense_max_aspect,
    )


def get_page_tile_grid(
    height: int,
    width: int,
    size: SizeDict | dict,
    crop_to_patches: bool,
    min_patches: int,
    max_patches: int,
    dense_max_patches: int = 0,
    dense_max_scale: float = 0.0,
    dense_min_aspect: float = 0.0,
    dense_max_aspect: float = 0.0,
) -> tuple[int, int]:
    """The `(num_rows, num_columns)` tile grid of a page. A page that is not split is a 1x1 grid."""
    max_patches = get_page_max_patches(
        height,
        width,
        size,
        crop_to_patches,
        min_patches,
        max_patches,
        dense_max_patches,
        dense_max_scale,
        dense_min_aspect,
        dense_max_aspect,
    )
    if max_patches <= 1:
        return 1, 1
    tile_size = (size["height"], size["width"])
    num_columns, num_rows = get_optimal_tiled_canvas((height, width), tile_size, min_patches, max_patches)
    return num_rows, num_columns


@auto_docstring(
    custom_intro="""
    Splits a page into 512x512 tiles on the grid that best matches its aspect ratio (`crop_to_patches`, at most
    `max_patches` tiles and 16 per side), adds a thumbnail of the whole page when there is more than one tile, and
    pads the samples of a batch to the same number of tiles. `pixel_attention_mask` marks the real tiles.
    """
)
class GraniteDoclingImageProcessor(GotOcr2ImageProcessor):
    valid_kwargs = GraniteDoclingImageProcessorKwargs
    size = {"height": 512, "width": 512}
    crop_to_patches = True
    max_patches = 32
    dense_max_patches = 0
    dense_max_scale = 0.0
    dense_min_aspect = 0.0
    dense_max_aspect = 0.0
    model_input_names = ["pixel_values", "pixel_attention_mask"]

    def _prepare_images_structure(self, images: ImageInput, expected_ndims: int = 3) -> ImageInput:
        images = self.fetch_images(images)
        return make_nested_list_of_images(images, expected_ndims=expected_ndims)

    def _preprocess(
        self,
        images: list[list["torch.Tensor"]],
        size: SizeDict,
        resample,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        crop_to_patches: bool = True,
        min_patches: int = 1,
        max_patches: int = 32,
        dense_max_patches: int = 0,
        dense_max_scale: float = 0.0,
        dense_min_aspect: float = 0.0,
        dense_max_aspect: float = 0.0,
        **kwargs,
    ) -> BatchFeature:
        grid_kwargs = {
            "crop_to_patches": crop_to_patches,
            "min_patches": min_patches,
            "max_patches": max_patches,
            "size": size,
            "dense_max_patches": dense_max_patches,
            "dense_max_scale": dense_max_scale,
            "dense_min_aspect": dense_min_aspect,
            "dense_max_aspect": dense_max_aspect,
        }
        # Pages of the same size get the same grid, so they are tiled together
        grouped_images, grouped_images_index = group_images_by_shape(
            images, disable_grouping=disable_grouping, is_nested=True
        )
        tiles_grouped, grids_grouped = {}, {}
        for shape, stacked_images in grouped_images.items():
            height, width = stacked_images.shape[-2:]
            num_rows, num_cols = self.get_tile_grid(height, width, grid_kwargs)
            # GotOcr2's crop selects the grid itself, from the same tile budget as `get_tile_grid`
            max_tiles = get_page_max_patches(height, width, **grid_kwargs)
            stacked_tiles = self.crop_image_to_patches(
                stacked_images, min(min_patches, max_tiles), max_tiles, patch_size=size, resample=resample
            )
            stacked_tiles = self.rescale_and_normalize(
                stacked_tiles, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            tiles_grouped[shape] = stacked_tiles
            grids_grouped[shape] = [(num_rows, num_cols)] * stacked_tiles.shape[0]
        tiles = reorder_images(tiles_grouped, grouped_images_index, is_nested=True)
        grids = reorder_images(grids_grouped, grouped_images_index, is_nested=True)

        # One row of tiles per sample. A text-only sample in a mixed batch (`images=[[], [image]]`) has none.
        reference = next(iter(tiles_grouped.values()), None)
        if reference is not None:
            empty = reference.new_zeros(0, *reference.shape[2:])
        else:
            empty = torch.zeros(0, 3, size.height, size.width)
        sample_tiles = [torch.cat(tiles_list) if tiles_list else empty for tiles_list in tiles]
        data = {
            "pixel_values": pad_sequence(sample_tiles, batch_first=True),
            "pixel_attention_mask": pad_sequence(
                [torch.ones(len(tiles), dtype=torch.bool) for tiles in sample_tiles], batch_first=True
            ),
        }
        # The tile grids are lists of different lengths, only the processor reads them to build the prompt
        data["rows"] = [[grid[0] for grid in sample] for sample in grids]
        data["cols"] = [[grid[1] for grid in sample] for sample in grids]
        return BatchFeature(data=data, tensor_type=return_tensors, skip_tensor_conversion=["rows", "cols"])

    def get_tile_grid(self, height: int, width: int, images_kwargs: dict | None = None) -> tuple[int, int]:
        """The `(num_rows, num_columns)` tile grid a page of this size is split into."""
        images_kwargs = images_kwargs or {}
        return get_page_tile_grid(
            height,
            width,
            images_kwargs.get("size", self.size),
            images_kwargs.get("crop_to_patches", self.crop_to_patches),
            images_kwargs.get("min_patches", self.min_patches),
            images_kwargs.get("max_patches", self.max_patches),
            images_kwargs.get("dense_max_patches", self.dense_max_patches),
            images_kwargs.get("dense_max_scale", self.dense_max_scale),
            images_kwargs.get("dense_min_aspect", self.dense_min_aspect),
            images_kwargs.get("dense_max_aspect", self.dense_max_aspect),
        )

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs: dict | None = None) -> int:
        """The number of tiles a page of this size yields, including the thumbnail when it is split."""
        num_rows, num_cols = self.get_tile_grid(height, width, images_kwargs)
        return num_rows * num_cols + 1 if num_rows * num_cols > 1 else 1


@auto_docstring(
    custom_intro="""
    PIL backend of [`GraniteDoclingImageProcessor`]: the same 512x512 tiling, thumbnail and tile padding.
    """
)
class GraniteDoclingImageProcessorPil(GotOcr2ImageProcessorPil):
    valid_kwargs = GraniteDoclingImageProcessorKwargs
    size = {"height": 512, "width": 512}
    crop_to_patches = True
    max_patches = 32
    dense_max_patches = 0
    dense_max_scale = 0.0
    dense_min_aspect = 0.0
    dense_max_aspect = 0.0
    model_input_names = ["pixel_values", "pixel_attention_mask"]

    def _prepare_images_structure(self, images: ImageInput, expected_ndims: int = 3) -> ImageInput:
        images = self.fetch_images(images)
        return make_nested_list_of_images(images, expected_ndims=expected_ndims)

    def _preprocess(
        self,
        images: list[list[np.ndarray]],
        size: SizeDict,
        resample,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        return_tensors: str | TensorType | None,
        crop_to_patches: bool = True,
        min_patches: int = 1,
        max_patches: int = 32,
        dense_max_patches: int = 0,
        dense_max_scale: float = 0.0,
        dense_min_aspect: float = 0.0,
        dense_max_aspect: float = 0.0,
        **kwargs,
    ) -> BatchFeature:
        grid_kwargs = {
            "crop_to_patches": crop_to_patches,
            "min_patches": min_patches,
            "max_patches": max_patches,
            "size": size,
            "dense_max_patches": dense_max_patches,
            "dense_max_scale": dense_max_scale,
            "dense_min_aspect": dense_min_aspect,
            "dense_max_aspect": dense_max_aspect,
        }
        # Pages are tiled one by one (grouping by shape is a torchvision-backend utility)
        tiles, rows, cols = [], [], []
        for sample in images:
            sample_tiles, sample_rows, sample_cols = [], [], []
            for image in sample:
                height, width = image.shape[-2:]
                num_rows, num_cols = self.get_tile_grid(height, width, grid_kwargs)
                # GotOcr2's crop selects the grid itself, from the same tile budget as `get_tile_grid`
                max_tiles = get_page_max_patches(height, width, **grid_kwargs)
                tiles_of_image = self.crop_image_to_patches(
                    image, min(min_patches, max_tiles), max_tiles, patch_size=size, resample=resample
                )
                for tile in tiles_of_image:
                    if do_rescale:
                        tile = self.rescale(tile, rescale_factor)
                    if do_normalize:
                        tile = self.normalize(tile, image_mean, image_std)
                    sample_tiles.append(tile)
                sample_rows.append(num_rows)
                sample_cols.append(num_cols)
            tiles.append(sample_tiles)
            rows.append(sample_rows)
            cols.append(sample_cols)

        pixel_values = self._pad_for_batching(tiles, size)
        pixel_attention_mask = np.zeros(pixel_values.shape[:2], dtype=bool)
        for index, sample_tiles in enumerate(tiles):
            pixel_attention_mask[index, : len(sample_tiles)] = True
        data = {"pixel_values": pixel_values, "pixel_attention_mask": pixel_attention_mask}
        # The tile grids are lists of different lengths, only the processor reads them to build the prompt
        data["rows"] = rows
        data["cols"] = cols
        return BatchFeature(data=data, tensor_type=return_tensors, skip_tensor_conversion=["rows", "cols"])

    def _pad_for_batching(self, images: list[list[np.ndarray]], size: SizeDict) -> np.ndarray:
        """Pads every sample with all-zero tiles up to the largest tile count in the batch."""
        max_num_tiles = max(len(sample_tiles) for sample_tiles in images)
        pixel_values = np.zeros((len(images), max_num_tiles, 3, size.height, size.width), dtype=np.float32)
        for index, sample_tiles in enumerate(images):
            if sample_tiles:
                pixel_values[index, : len(sample_tiles)] = np.stack(sample_tiles)
        return pixel_values

    def get_tile_grid(self, height: int, width: int, images_kwargs: dict | None = None) -> tuple[int, int]:
        """The `(num_rows, num_columns)` tile grid a page of this size is split into."""
        images_kwargs = images_kwargs or {}
        return get_page_tile_grid(
            height,
            width,
            images_kwargs.get("size", self.size),
            images_kwargs.get("crop_to_patches", self.crop_to_patches),
            images_kwargs.get("min_patches", self.min_patches),
            images_kwargs.get("max_patches", self.max_patches),
            images_kwargs.get("dense_max_patches", self.dense_max_patches),
            images_kwargs.get("dense_max_scale", self.dense_max_scale),
            images_kwargs.get("dense_min_aspect", self.dense_min_aspect),
            images_kwargs.get("dense_max_aspect", self.dense_max_aspect),
        )

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs: dict | None = None) -> int:
        """The number of tiles a page of this size yields, including the thumbnail when it is split."""
        num_rows, num_cols = self.get_tile_grid(height, width, images_kwargs)
        return num_rows * num_cols + 1 if num_rows * num_cols > 1 else 1


class GraniteDoclingProcessorKwargs(ProcessingKwargs, total=False):
    """
    fine_route (`bool`, *optional*, defaults to `False`):
        Whether to build the prompt of the fine connector path, which has four times as many image tokens per tile.
        Pass the same `fine_route` to the model.
    """

    fine_route: bool


@auto_docstring
class GraniteDoclingProcessor(Idefics3Processor):
    valid_processor_kwargs = GraniteDoclingProcessorKwargs
    images_kwargs = AttributeError()  # different image processor
    fine_route = False

    # rows/cols build the prompt. They are ragged across a batch, so they stay Python lists and are dropped
    # before the processor returns.
    skip_tensor_conversion = ["video_metadata", "text_replacement_offsets", "rows", "cols"]

    def __init__(
        self, image_processor, tokenizer=None, image_seq_len: int = 64, chat_template: str | None = None, **kwargs
    ):
        r"""
        image_seq_len (`int`, *optional*, defaults to 64):
            The number of `<image>` tokens per tile on the coarse path. It is computed as
            `image_seq_len = int(((image_size // patch_size) ** 2) / (scale_factor**2))`.
        """
        self.fake_image_token = "<fake_token_around_image>"
        self.image_token = tokenizer.image_token if hasattr(tokenizer, "image_token") else "<image>"
        self.global_image_tag = "<global-img>"
        self.image_seq_len = image_seq_len
        self.fake_image_token_id = tokenizer.convert_tokens_to_ids(self.fake_image_token)
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        ProcessorMixin.__init__(self, image_processor, tokenizer, chat_template=chat_template, **kwargs)

    def __call__(self, images=None, text=None, **kwargs: Unpack[GraniteDoclingProcessorKwargs]) -> BatchFeature:
        r"""
        Returns:
            [`BatchFeature`]: The tokenized prompts with `pixel_values` and `pixel_attention_mask`. The tile grids
            only build the prompt and are not returned.
        """
        # Diff: unlike Idefics we have to pass `fine_route` arg down to the image replacing method
        images, text, *_ = self.prepare_inputs_layout(images=images, text=text, **kwargs)
        self.validate_inputs(images=images, text=text, **kwargs)
        merged_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)

        image_inputs, images_replacements = {}, []
        if images is not None:
            image_inputs, images_replacements = self._process_images(
                images, fine_route=merged_kwargs["fine_route"], **merged_kwargs["images_kwargs"]
            )
            image_inputs.pop("rows", None)
            image_inputs.pop("cols", None)

        text_inputs = {}
        return_tensors = merged_kwargs["text_kwargs"].get("return_tensors", None)
        if text is not None:
            # text_kwargs has priority for backwards compatibility
            return_mm_token_type_ids = merged_kwargs["text_kwargs"].pop(
                "return_mm_token_type_ids", merged_kwargs["return_mm_token_type_ids"]
            )
            return_text_replacement_offsets = merged_kwargs["text_kwargs"].pop(
                "return_text_replacement_offsets", merged_kwargs["return_text_replacement_offsets"]
            )
            text, text_replacement_offsets = self.get_text_with_replacements(text, images_replacements)
            text_inputs = self.tokenizer(text, **merged_kwargs["text_kwargs"])
            self._check_special_mm_tokens(text, text_inputs, modalities=["image"])
            if return_text_replacement_offsets:
                text_inputs["text_replacement_offsets"] = text_replacement_offsets
            if return_mm_token_type_ids:
                text_inputs["mm_token_type_ids"] = self.create_mm_token_type_ids(text_inputs["input_ids"])

        return BatchFeature(
            {**text_inputs, **image_inputs},
            tensor_type=return_tensors,
            skip_tensor_conversion=self.skip_tensor_conversion,
        )

    def _process_images(self, images: ImageInput, fine_route: bool = False, **kwargs):
        processed_images = self.image_processor(images, **kwargs)
        num_images = len(make_flat_list_of_images(images))
        image_replacements = [
            self.replace_image_token(processed_images, image_idx=idx, fine_route=fine_route)
            for idx in range(num_images)
        ]
        return processed_images, image_replacements

    def prepare_inputs_layout(self, images=None, text=None, videos=None, audio=None, **kwargs):
        """Idefics3's layout: one list of images per prompt, matched to the `<image>` placeholders."""
        if text is not None:
            if isinstance(text, str):
                text = [text]
            text = list(text).copy()

        if images is not None:
            images = self.image_processor.fetch_images(images)
            if is_valid_image(images):
                images = [[images]]
            elif isinstance(images, (list, tuple)) and is_valid_image(images[0]):
                if text is not None:
                    # Reorganize the images to match the prompts
                    n_images_in_text = [sample.count(self.image_token) for sample in text]
                    cumsum_images_in_text = [0] + list(accumulate(n_images_in_text))
                    split_images = [
                        images[cumsum_images_in_text[i] : cumsum_images_in_text[i + 1]]
                        for i in range(len(n_images_in_text))
                    ]
                    # Append the rest if any, we will error out when validating if they don't match with text
                    if len(images) > cumsum_images_in_text[-1]:
                        images = split_images + [images[cumsum_images_in_text[-1] :]]
                    else:
                        images = split_images
                else:
                    images = [images]

        return images, text, videos, audio

    def replace_image_token(self, image_inputs: dict, image_idx: int, fine_route: bool = False, **kwargs) -> str:
        image_rows = [row for row_list in image_inputs["rows"] for row in row_list][image_idx]
        image_cols = [col for col_list in image_inputs["cols"] for col in col_list][image_idx]
        tokens_per_tile = self.image_seq_len * 4 if fine_route else self.image_seq_len
        image_tokens = self.image_token * tokens_per_tile
        text_split_images = ""
        for n_h in range(image_rows):
            for n_w in range(image_cols):
                text_split_images += f"{self.fake_image_token}<row_{n_h + 1}_col_{n_w + 1}>{image_tokens}"
            text_split_images += "\n"
        # The thumbnail is only added when the image is split into several tiles
        if image_rows * image_cols > 1:
            text_split_images += (
                f"\n{self.fake_image_token}{self.global_image_tag}{image_tokens}{self.fake_image_token}"
            )
        return text_split_images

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
            num_image_tokens = []
            num_image_patches = []
            merged_kwargs = self._merge_kwargs(**kwargs)
            images_kwargs = self.image_processor._merge_and_standardize_kwargs(**merged_kwargs["images_kwargs"])
            for height, width in image_sizes:
                num_rows, num_cols = self.image_processor.get_tile_grid(height, width, images_kwargs)
                image_inputs = {"rows": [[num_rows]], "cols": [[num_cols]]}
                image_prompt = self.replace_image_token(image_inputs, 0, fine_route=merged_kwargs["fine_route"])
                num_image_tokens.append(len(self.tokenizer(image_prompt, add_special_tokens=False)["input_ids"]))
                num_image_patches.append(
                    self.image_processor.get_number_of_image_patches(height, width, images_kwargs)
                )
            vision_data.update({"num_image_tokens": num_image_tokens, "num_image_patches": num_image_patches})
        return MultiModalData(**vision_data)

    def create_mm_token_type_ids(self, input_ids, batch_image_seq_lengths):
        raise AttributeError("Not needed for GraniteDocling, `ProcessorMixin.create_mm_token_type_ids` is used")


class GraniteDoclingBaseModelOutputWithPast(AriaModelOutputWithPast): ...


class GraniteDoclingCausalLMOutputWithPast(AriaCausalLMOutputWithPast): ...


@auto_docstring(
    custom_intro="""
    Base class for GraniteDocling image features.
    """
)
@dataclass
class GraniteDoclingImageFeaturesOutput(BaseModelOutputWithPooling):
    r"""
    pooler_output (`torch.FloatTensor` of shape `(num_image_tokens, hidden_size)`, *optional*):
        Image tokens of every tile, in tile order, projected to the text hidden size. A tile yields `image_seq_len`
        tokens on the coarse connector path and four times as many on the fine path.
    deepstack_features (`list[torch.FloatTensor]`, *optional*):
        One projected intermediate vision encoder hidden state per entry of `config.deepstack_visual_indexes`, with
        the same layout as `pooler_output`.
    router_logits (`torch.FloatTensor` of shape `(batch_size,)`, *optional*):
        Logits of the density router, one per sample. Returned when the model has a router.
    fine_route_mask (`torch.BoolTensor` of shape `(batch_size,)`, *optional*):
        The connector path of each sample, `True` for the fine path.
    """

    deepstack_features: list[torch.FloatTensor] | None = None
    router_logits: torch.FloatTensor | None = None
    fine_route_mask: torch.BoolTensor | None = None


@auto_docstring(
    custom_intro="""
    Output of `GraniteDoclingModel.get_image_embeds`.
    """
)
@dataclass
class GraniteDoclingImageEmbedsOutput(MultimodalEmbeddingOutputWithDeepstackFeatures):
    r"""
    deepstack_features (`list[torch.FloatTensor]`, *optional*):
        One projected intermediate vision encoder hidden state per entry of `config.deepstack_visual_indexes`, with
        the same rows as `embeds`.
    router_logits (`torch.FloatTensor` of shape `(batch_size,)`, *optional*):
        Logits of the density router, one per sample. Returned when the model has a router.
    fine_route_mask (`torch.BoolTensor` of shape `(batch_size,)`, *optional*):
        The connector path of each sample, `True` for the fine path.
    """

    router_logits: torch.FloatTensor | None = None
    fine_route_mask: torch.BoolTensor | None = None


class GraniteDoclingTextPreTrainedModel(GranitePreTrainedModel):
    pass


class GraniteDoclingTextModel(GraniteModel):
    def _deepstack_process(
        self, hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor, visual_embeds: torch.Tensor
    ):
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        hidden_states = hidden_states.clone()
        local_this = hidden_states[visual_pos_masks, :] + visual_embeds
        hidden_states[visual_pos_masks, :] = local_this
        return hidden_states

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        visual_pos_masks: torch.BoolTensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        visual_pos_masks (`torch.BoolTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Positions of the image tokens that receive the DeepStack features.
        deepstack_visual_embeds (`list[torch.Tensor]`, *optional*):
            DeepStack features, each of shape `(num_image_tokens, hidden_size)`. Entry `i` is added to the hidden
            states at `visual_pos_masks` after decoder layer `i`.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        inputs_embeds = inputs_embeds * self.embedding_multiplier

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )


class GraniteDoclingPositionEmbedding(nn.Module):
    """
    Fixed 2D sine-cosine position embedding of the `grid_size x grid_size` image tokens of a tile, in row-major order.
    """

    def __init__(self, embed_dim: int, grid_size: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        self.pos_embed = nn.Buffer(self.build(embed_dim, grid_size), persistent=False)

    @staticmethod
    def build(embed_dim: int, grid_size: int) -> torch.Tensor:
        # vit_mae's layout is [rows | columns]; the checkpoints were trained with [columns | rows]
        return build_2d_sinusoidal_position_embedding(grid_size, grid_size, embed_dim).roll(embed_dim // 2, -1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.pos_embed.to(hidden_states.dtype)


class GraniteDoclingDeepStackMerger(InternVLMultiModalProjector):
    def __init__(self, config: GraniteDoclingVisionConfig, scale_factor: int):
        nn.Module.__init__(self)
        merged_dim = config.hidden_size * (scale_factor**2)
        self.layer_norm = nn.LayerNorm(merged_dim)
        self.linear_1 = nn.Linear(merged_dim, config.out_hidden_size)
        self.act = ACT2FN["gelu"]
        self.linear_2 = nn.Linear(config.out_hidden_size, config.out_hidden_size)


class GraniteDoclingConnectorPath(Idefics3Connector):
    """Pixel shuffle, projection, fixed 2D position embedding and DeepStack mergers for one pixel-shuffle factor."""

    def __init__(self, config: GraniteDoclingVisionConfig, scale_factor: int):
        nn.Module.__init__(self)
        self.scale_factor = scale_factor
        tokens_per_side = config.image_size // config.patch_size
        self.projection = nn.Linear(config.hidden_size * (scale_factor**2), config.out_hidden_size, bias=False)
        self.pos_embed = GraniteDoclingPositionEmbedding(config.out_hidden_size, tokens_per_side // scale_factor)
        self.deepstack_mergers = nn.ModuleList(
            [GraniteDoclingDeepStackMerger(config, scale_factor) for _ in config.deepstack_visual_indexes]
        )

    def forward(
        self, image_hidden_states: torch.Tensor, deepstack_hidden_states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = self.pixel_shuffle(image_hidden_states, self.scale_factor)
        hidden_states = self.projection(hidden_states)
        hidden_states = self.pos_embed(hidden_states)
        deepstack_features = []
        for merger, deepstack_hidden in zip(self.deepstack_mergers, deepstack_hidden_states):
            deepstack_hidden = self.pixel_shuffle(deepstack_hidden.contiguous(), self.scale_factor)
            deepstack_features.append(merger(deepstack_hidden).flatten(0, 1))
        return hidden_states, deepstack_features


class GraniteDoclingConnector(nn.Module):
    """
    Turns the vision encoder output of each tile into image tokens, on the coarse path (`scale_factor`) or the fine
    path (half the factor, four times as many tokens). The layer norms and the output projection are shared.
    """

    def __init__(self, config: GraniteDoclingVisionConfig):
        super().__init__()
        self.ln_in = nn.LayerNorm(config.hidden_size)
        self.coarse = GraniteDoclingConnectorPath(config, config.scale_factor)
        self.fine = GraniteDoclingConnectorPath(config, config.scale_factor // 2) if config.use_fine_route else None
        self.ln_mid = nn.LayerNorm(config.out_hidden_size)
        self.mlp_fc2 = nn.Linear(config.out_hidden_size, config.out_hidden_size, bias=False)
        self.ln_out = nn.LayerNorm(config.out_hidden_size)

    def forward(
        self, image_hidden_states: torch.Tensor, deepstack_hidden_states: list[torch.Tensor], fine: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        path = self.fine if fine else self.coarse
        hidden_states, deepstack_features = path(self.ln_in(image_hidden_states), deepstack_hidden_states)
        hidden_states = nn.functional.gelu(self.ln_mid(hidden_states))
        image_features = self.ln_out(self.mlp_fc2(hidden_states))
        return image_features.flatten(0, 1), deepstack_features


class GraniteDoclingDensityRouter(nn.Module):
    """
    Predicts from the vision encoder features of a sample's tiles whether the sample needs the fine connector path.
    """

    def __init__(self, config: GraniteDoclingConfig):
        super().__init__()
        vision_hidden_size = config.vision_config.hidden_size
        self.att = nn.Linear(vision_hidden_size, 1)
        self.norm = nn.LayerNorm(vision_hidden_size)
        self.fc1 = nn.Linear(vision_hidden_size, config.density_router_hidden_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(config.density_router_hidden_size, 1)

    def forward(
        self, image_hidden_states: torch.Tensor, tile_sample_index: torch.Tensor, num_samples: int
    ) -> torch.Tensor:
        # Attention-pool the patches of every tile, then average the tiles of every sample
        weights = torch.softmax(self.att(image_hidden_states), dim=1)
        tile_features = (image_hidden_states * weights).sum(dim=1)
        sample_features = tile_features.new_zeros(num_samples, tile_features.shape[-1])
        sample_features = sample_features.index_add(0, tile_sample_index, tile_features)
        num_tiles = tile_features.new_zeros(num_samples).index_add(
            0, tile_sample_index, tile_features.new_ones(tile_features.shape[0])
        )
        sample_features = sample_features / num_tiles.clamp(min=1).unsqueeze(-1)
        hidden = self.norm(sample_features)
        hidden = self.fc1(hidden)
        hidden = self.act(hidden)
        return self.fc2(hidden).squeeze(-1)


class GraniteDoclingVisionEmbeddings(SiglipVisionEmbeddings):
    """
    Patch embeddings with learned position embeddings for square tiles of `config.image_size` pixels.
    Tiles are always that size, so the positions are an arange and no patch mask is required.
    """


class GraniteDoclingVisionAttention(Idefics3VisionAttention):
    def __init__(self, config):
        super().__init__(config)
        self.num_key_value_groups = 1  # needed for eager attention


class GraniteDoclingPreTrainedModel(Idefics3PreTrainedModel):
    _no_split_modules = ["GraniteDoclingEncoderLayer", "GraniteDoclingTextDecoderLayer"]
    # Some checkpoints carry extra prediction heads under `mtp.*` for serving engines; they are not part of this model.
    _keys_to_ignore_on_load_unexpected = [r"^mtp\."]

    def _init_weights(self, module):
        # Idefics3 has no `_init_weights` of its own, the chain starts at PreTrainedModel
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, GraniteDoclingVisionEmbeddings):
            init.copy_(module.position_ids, torch.arange(module.position_ids.shape[-1]).expand((1, -1)))
        if isinstance(module, GraniteDoclingPositionEmbedding):
            init.copy_(module.pos_embed, module.build(module.embed_dim, module.grid_size))


@auto_docstring(
    custom_intro="""
    The vision encoder of GraniteDocling with its connector on top: embeds the tiles of a page and returns the
    image tokens of every tile together with the projected DeepStack features.
    """
)
class GraniteDoclingVisionModel(Idefics3VisionTransformer):
    config: GraniteDoclingVisionConfig

    def __init__(self, config: GraniteDoclingVisionConfig):
        super().__init__(config)
        self.connector = GraniteDoclingConnector(config)
        self.post_init()

    def encode(self, pixel_values: torch.FloatTensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Vision tokens and DeepStack taps, before the connector. The route does not change this."""
        hidden_states = self.embeddings(pixel_values)
        deepstack_hidden_states = []
        for layer_idx, encoder_layer in enumerate(self.encoder.layers):
            hidden_states = encoder_layer(hidden_states, attention_mask=None)
            if layer_idx in self.config.deepstack_visual_indexes:
                deepstack_hidden_states.append(hidden_states)
        return self.post_layernorm(hidden_states), deepstack_hidden_states

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.FloatTensor,
        fine: bool | None = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | GraniteDoclingImageFeaturesOutput:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(num_tiles, num_channels, image_size, image_size)`):
            Tiles flattened across the batch, without padding tiles.
        fine (`bool`, *optional*, defaults to `False`):
            Whether the tiles take the fine connector path, which yields four times as many image tokens per tile.
            `None` skips the connector: `pooler_output` is then empty and `deepstack_features` holds the DeepStack
            taps of the encoder, for a caller that chooses the path of each tile from the encoder output.

        Returns:
            Image tokens of every tile in tile order (`pooler_output`) and one projected DeepStack feature per
            tapped vision layer (`deepstack_features`), with the same tile order.
        """
        last_hidden_state, deepstack_features = self.encode(pixel_values)
        image_features = None
        if fine is not None:
            image_features, deepstack_features = self.connector(last_hidden_state, deepstack_features, fine=fine)
        return GraniteDoclingImageFeaturesOutput(
            last_hidden_state=last_hidden_state,
            pooler_output=image_features,
            deepstack_features=deepstack_features,
        )


@auto_docstring(
    custom_intro="""
    GraniteDocling model consisting of a vision encoder, a connector and a text decoder, outputting raw hidden
    states without any specific head on top.
    """
)
class GraniteDoclingModel(Idefics3Model):
    # `pooler_output` of the deprecated `get_image_features` on `main`: a tuple of per-item tensors
    _image_features_layout = "tuple"

    def __init__(self, config: GraniteDoclingConfig):
        GraniteDoclingPreTrainedModel.__init__(self, config)
        self.padding_idx = self.config.text_config.pad_token_id
        self.vocab_size = self.config.text_config.vocab_size

        # The connector lives in the vision model, which returns image tokens and DeepStack features
        self.vision_model = GraniteDoclingVisionModel._from_config(config.vision_config)
        self.text_model = GraniteDoclingTextModel._from_config(config.text_config)
        self.density_router = None
        if config.density_router_hidden_size is not None:
            self.density_router = GraniteDoclingDensityRouter(config)

        self.image_seq_len = int(
            ((config.vision_config.image_size // config.vision_config.patch_size) ** 2)
            / (config.vision_config.scale_factor**2)
        )
        self.image_token_id = self.config.image_token_id

        self.post_init()

    def inputs_merger(self, **super_kwargs):
        raise AttributeError("Not needed for GraniteDocling")

    def get_placeholder_mask(
        self, input_ids: torch.LongTensor, inputs_embeds: torch.FloatTensor, image_features: torch.FloatTensor
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id

        n_image_tokens = special_image_mask.sum()
        n_image_features = image_features.numel() // image_features.shape[-1]
        torch_compilable_check(
            n_image_tokens == n_image_features,
            f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}",
        )
        return special_image_mask.to(inputs_embeds.device)

    @can_return_tuple
    @auto_docstring
    def get_image_embeds(
        self,
        pixel_values: torch.FloatTensor,
        pixel_attention_mask: torch.BoolTensor,
        fine_route: bool | str = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | GraniteDoclingImageEmbedsOutput:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_tiles, num_channels, image_size, image_size)`):
            The tensors corresponding to the input image tiles.
        pixel_attention_mask (`torch.BoolTensor` of shape `(batch_size, num_tiles)`):
            Real tiles, as returned by the processor. Padding tiles are false.
        fine_route (`bool` or `"auto"`, *optional*, defaults to `False`):
            The connector path: `True` for the fine path of the whole batch (the processor called with
            `fine_route=True`), `False` for the coarse path. With `"auto"` the density router chooses the path of
            each sample from the vision encoder output; `fine_route_mask` of the output holds the choice.
        """
        if fine_route not in (True, False, "auto"):
            raise ValueError(f'`fine_route` must be `True`, `False` or `"auto"`, got {fine_route!r}.')
        if fine_route == "auto" and self.density_router is None:
            raise ValueError(
                '`fine_route="auto"` needs a density router, set `density_router_hidden_size` in the config.'
            )
        batch_size = pixel_values.shape[0]
        tiles_per_sample = pixel_attention_mask.sum(-1)
        tile_sample_index = torch.arange(batch_size, device=pixel_values.device).repeat_interleave(tiles_per_sample)
        # One pass of the vision encoder; the connector path is chosen per sample from its output
        image_outputs = self.vision_model(
            pixel_values=pixel_values[pixel_attention_mask].to(self.dtype), fine=None, return_dict=True, **kwargs
        )
        last_hidden_state, deepstack_hidden_states = image_outputs.last_hidden_state, image_outputs.deepstack_features
        if self.density_router is not None:
            image_outputs.router_logits = self.density_router(last_hidden_state, tile_sample_index, batch_size)

        if fine_route == "auto":
            fine_route_mask = torch.sigmoid(image_outputs.router_logits) >= self.config.density_router_threshold
        else:
            # Every sample takes the same path
            fine_route_mask = torch.full((batch_size,), fine_route, dtype=torch.bool, device=pixel_values.device)

        # One device sync for the routing, outside the loop
        fine_route_mask_list = fine_route_mask.tolist()
        tiles_per_sample_list = tiles_per_sample.tolist()

        # Per-sample outputs, filled in by the path (coarse or fine) that handles the sample
        image_features = [None] * batch_size
        deepstack_features = [[None] * batch_size for _ in deepstack_hidden_states]
        for use_fine in (False, True):
            route_sample_ids = [idx for idx, is_fine in enumerate(fine_route_mask_list) if is_fine == use_fine]
            if not route_sample_ids:
                continue

            # Run the connector only on the tiles of this path's samples
            route_tile_mask = fine_route_mask[tile_sample_index] == use_fine
            route_image_features, route_deepstack_features = self.vision_model.connector(
                last_hidden_state[route_tile_mask],
                [hidden[route_tile_mask] for hidden in deepstack_hidden_states],
                fine=use_fine,
            )

            # The connector returns one flat tensor; split it back into one chunk per sample
            tokens_per_tile = self.image_seq_len * 4 if use_fine else self.image_seq_len
            split_sizes = [tiles_per_sample_list[idx] * tokens_per_tile for idx in route_sample_ids]
            for sample_idx, sample_features in zip(route_sample_ids, route_image_features.split(split_sizes)):
                image_features[sample_idx] = sample_features
            for per_sample_layer_features, route_layer_features in zip(deepstack_features, route_deepstack_features):
                for sample_idx, sample_features in zip(route_sample_ids, route_layer_features.split(split_sizes)):
                    per_sample_layer_features[sample_idx] = sample_features
        tokens_per_tile = torch.where(fine_route_mask, self.image_seq_len * 4, self.image_seq_len)
        return GraniteDoclingImageEmbedsOutput(
            last_hidden_state=last_hidden_state,
            embeds=torch.cat(image_features),
            hidden_states=image_outputs.hidden_states,
            attentions=image_outputs.attentions,
            num_tokens=tiles_per_sample * tokens_per_tile,
            deepstack_features=[torch.cat(layer_features) for layer_features in deepstack_features],
            router_logits=image_outputs.router_logits,
            fine_route_mask=fine_route_mask,
        )

    def predict_fine_route(
        self, pixel_values: torch.FloatTensor, pixel_attention_mask: torch.BoolTensor
    ) -> torch.BoolTensor:
        r"""
        Predicts with the density router which samples need the fine connector path. Route them by passing
        `fine_route=True` to the processor and the model, or pass `fine_route="auto"` to the model to let it route
        them from a single pass of the vision encoder.

        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, num_tiles, num_channels, image_size, image_size)`):
                The tensors corresponding to the input image tiles.
            pixel_attention_mask (`torch.BoolTensor` of shape `(batch_size, num_tiles)`):
                Real tiles, as returned by the processor.

        Returns:
            `torch.BoolTensor` of shape `(batch_size,)`: `True` for the samples that need the fine connector path.
        """
        if self.density_router is None:
            raise ValueError("This model has no density router, set `density_router_hidden_size` in the config.")
        batch_size = pixel_values.shape[0]
        last_hidden_state, _ = self.vision_model.encode(pixel_values[pixel_attention_mask].to(self.dtype))
        tile_sample_index = torch.arange(batch_size, device=pixel_values.device).repeat_interleave(
            pixel_attention_mask.sum(-1)
        )
        router_logits = self.density_router(last_hidden_state, tile_sample_index, batch_size)
        return torch.sigmoid(router_logits) >= self.config.density_router_threshold

    def _route_and_expand(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        pixel_attention_mask: torch.BoolTensor | None = None,
        mm_encoder_outputs: dict | None = None,
    ) -> tuple[torch.LongTensor, torch.Tensor, dict]:
        """
        `fine_route="auto"`: lets the density router choose the path of each sample, then gives the samples on the
        fine path the image tokens of that path. Takes the prompt of the coarse path (the processor called without
        `fine_route`) and returns the prompt the model reads, its attention mask and the image features.
        """
        mm_encoder_outputs = {} if mm_encoder_outputs is None else mm_encoder_outputs
        if mm_encoder_outputs.get("image") is None:
            mm_encoder_outputs["image"] = self.get_image_embeds(
                pixel_values, pixel_attention_mask, fine_route="auto", return_dict=True
            )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        is_image_token = input_ids == self.config.image_token_id
        fine_route_mask = mm_encoder_outputs["image"].fine_route_mask.to(input_ids.device)
        repeats = torch.where(is_image_token & fine_route_mask[:, None], 4, 1)
        lengths = repeats.sum(-1)
        max_length = int(lengths.max())

        # Keep the padding side of the prompts
        pad_left = bool((attention_mask[:, 0] == 0).any()) or not bool((attention_mask[:, -1] == 0).any())
        pad_token_id = self.config.text_config.pad_token_id
        expanded_ids = input_ids.new_full((input_ids.shape[0], max_length), pad_token_id or 0)
        expanded_mask = attention_mask.new_zeros((input_ids.shape[0], max_length))
        for sample_idx, sample_repeats in enumerate(repeats):
            length = int(lengths[sample_idx])
            positions = slice(max_length - length, max_length) if pad_left else slice(0, length)
            expanded_ids[sample_idx, positions] = input_ids[sample_idx].repeat_interleave(sample_repeats)
            expanded_mask[sample_idx, positions] = attention_mask[sample_idx].repeat_interleave(sample_repeats)

        return expanded_ids, expanded_mask, mm_encoder_outputs

    @can_return_tuple
    @auto_docstring(
        custom_intro="""
        Inputs fed to the model can have an arbitrary number of images. To account for this, pixel_values fed to
        the model have image padding -> (batch_size, max_num_tiles, 3, image_size, image_size) where max_num_tiles
        is the maximum number of tiles among the batch_size samples in the batch. Padding tiles are false in
        `pixel_attention_mask` and are discarded before the vision encoder.
        """
    )
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @merge_mm_encoder_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        pixel_attention_mask: torch.BoolTensor | None = None,
        fine_route: bool | str = False,
        mm_encoder_outputs: dict | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | GraniteDoclingBaseModelOutputWithPast:
        r"""
        pixel_attention_mask (`torch.BoolTensor` of shape `(batch_size, num_tiles)`, *optional*):
            Real tiles, as returned by the processor. Padding tiles are false. Required with `pixel_values`.
        fine_route (`bool` or `"auto"`, *optional*, defaults to `False`):
            `True` when the processor was called with `fine_route=True`: the batch takes the fine connector path,
            which yields four times as many image tokens per tile. With `"auto"`, pass the inputs of the processor
            called without `fine_route`: the density router chooses the path of each sample and the samples on the
            fine path get their image tokens, so the outputs cover the longer sequence. `"auto"` needs `input_ids`
            and an empty cache; `generate` supports it too.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")
        if mm_encoder_outputs is not None and not isinstance(mm_encoder_outputs, dict):
            raise ValueError("mm_encoder_outputs must be a dict of cached encoder outputs.")

        if fine_route == "auto":
            if cache is not None and cache.get_seq_length() > 0:
                raise ValueError('`fine_route="auto"` is only supported with an empty cache.')
            input_ids, attention_mask, mm_encoder_outputs = self._route_and_expand(
                input_ids, attention_mask, pixel_values, pixel_attention_mask, mm_encoder_outputs
            )
            pixel_values = None

        if inputs_embeds is None:
            inputs_embeds = self.text_model.get_input_embeddings()(input_ids).to(self.device)

        image_hidden_states = None
        deepstack_visual_embeds = None
        visual_pos_masks = None
        mm_encoder_outputs = {} if mm_encoder_outputs is None else mm_encoder_outputs
        if mm_encoder_outputs.get("image") is not None or pixel_values is not None:
            if mm_encoder_outputs.get("image") is None:
                mm_encoder_outputs["image"] = self.get_image_embeds(
                    pixel_values, pixel_attention_mask, fine_route=fine_route, return_dict=True
                )
            image_outputs = mm_encoder_outputs["image"]
            image_hidden_states = image_outputs.embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            deepstack_visual_embeds = image_outputs.deepstack_features
            if deepstack_visual_embeds is not None:
                deepstack_visual_embeds = [
                    features.to(inputs_embeds.device, inputs_embeds.dtype) for features in deepstack_visual_embeds
                ]
            special_image_mask = self.get_placeholder_mask(input_ids, inputs_embeds, image_hidden_states)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask.unsqueeze(-1), image_hidden_states)
            visual_pos_masks = special_image_mask

        outputs = self.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        return GraniteDoclingBaseModelOutputWithPast(
            **outputs,
            image_outputs=mm_encoder_outputs.get("image"),
        )


@auto_docstring(
    custom_intro="""
    The GraniteDocling Model with a language modeling head. It is made up of a vision encoder, a connector and a
    text decoder, with a language modeling head on top.
    """
)
class GraniteDoclingForConditionalGeneration(Idefics3ForConditionalGeneration):
    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        pixel_attention_mask: torch.BoolTensor | None = None,
        fine_route: bool | str = False,
        mm_encoder_outputs: dict | None = None,
        labels: torch.LongTensor | None = None,
        router_labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | GraniteDoclingCausalLMOutputWithPast:
        r"""
        pixel_attention_mask (`torch.BoolTensor` of shape `(batch_size, num_tiles)`, *optional*):
            Real tiles, as returned by the processor. Padding tiles are false. Required with `pixel_values`.
        fine_route (`bool` or `"auto"`, *optional*, defaults to `False`):
            `True` when the processor was called with `fine_route=True`: the batch takes the fine connector path,
            which yields four times as many image tokens per tile. With `"auto"`, pass the inputs of the processor
            called without `fine_route`: the density router chooses the path of each sample and the samples on the
            fine path get their image tokens, so the logits cover the longer sequence. `"auto"` needs `input_ids`
            and an empty cache; `generate` supports it too.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or `model.image_token_id` (where `model` is your instance of `GraniteDoclingForConditionalGeneration`).
            Tokens with indices set to `model.image_token_id` are ignored (masked), the loss is only
            computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        router_labels (`torch.Tensor` of shape `(batch_size,)`, *optional*):
            Targets of the density router, `1` (or `True`) for the samples that need the fine connector path and `0`
            otherwise. Given as float, bool or int; the router loss is a binary cross-entropy on the logits.

        Example:

        ```python
        >>> from transformers import AutoProcessor, AutoModelForImageTextToText
        >>> from transformers.image_utils import load_image

        >>> image = load_image("https://huggingface.co/ibm-granite/granite-docling-v2-500m/resolve/main/docling_technical_report_p1.png")

        >>> processor = AutoProcessor.from_pretrained("ibm-granite/granite-docling-v2-500m")
        >>> model = AutoModelForImageTextToText.from_pretrained("ibm-granite/granite-docling-v2-500m", device_map="auto")

        >>> messages = [
        ...     {
        ...         "role": "user",
        ...         "content": [
        ...             {"type": "image"},
        ...             {"type": "text", "text": "<doclang>"},
        ...         ],
        ...     }
        ... ]
        >>> prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        >>> inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)

        >>> generated_ids = model.generate(**inputs, max_new_tokens=4096)
        >>> print(processor.decode(generated_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False))
        ```"""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            fine_route=fine_route,
            mm_encoder_outputs=mm_encoder_outputs,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        router_logits = None
        if outputs.image_outputs is not None:
            router_logits = outputs.image_outputs.router_logits

        hidden_states = outputs[0]
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)
        logits = logits / self.config.text_config.logits_scaling

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )
        if router_labels is not None and router_logits is not None:
            router_labels = router_labels.to(router_logits.device, router_logits.dtype).reshape(-1)
            router_loss = self.config.density_router_loss_weight * nn.functional.binary_cross_entropy_with_logits(
                router_logits.reshape(-1), router_labels
            )
            loss = router_loss if loss is None else loss + router_loss

        return GraniteDoclingCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            router_logits=router_logits,  # for BC
        )

    def _prepare_model_inputs(self, inputs=None, bos_token_id=None, model_kwargs=None):
        inputs, input_name, model_kwargs = super()._prepare_model_inputs(inputs, bos_token_id, model_kwargs)
        # With `fine_route="auto"` the prompt grows once the router has chosen the paths, before generation starts
        if model_kwargs.get("fine_route") == "auto":
            if input_name != "input_ids":
                raise ValueError('`fine_route="auto"` needs `input_ids`, it can not expand `inputs_embeds`.')
            model_kwargs.pop("fine_route")
            inputs, model_kwargs["attention_mask"], model_kwargs["mm_encoder_outputs"] = self.model._route_and_expand(
                inputs,
                model_kwargs.get("attention_mask"),
                model_kwargs.pop("pixel_values", None),
                model_kwargs.pop("pixel_attention_mask", None),
                model_kwargs.get("mm_encoder_outputs"),
            )
        return inputs, input_name, model_kwargs


__all__ = [
    "GraniteDoclingConfig",
    "GraniteDoclingForConditionalGeneration",
    "GraniteDoclingImageProcessor",
    "GraniteDoclingImageProcessorPil",
    "GraniteDoclingModel",
    "GraniteDoclingPreTrainedModel",
    "GraniteDoclingProcessor",
    "GraniteDoclingTextConfig",
    "GraniteDoclingTextModel",
    "GraniteDoclingTextPreTrainedModel",
    "GraniteDoclingVisionConfig",
    "GraniteDoclingVisionModel",
]
