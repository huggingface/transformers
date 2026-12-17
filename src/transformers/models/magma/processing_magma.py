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
"""Processor class for Magma."""

from ...image_processing_utils import select_best_resolution
from ...processing_utils import MultiModalData, ProcessorMixin
from ...utils import auto_docstring, logging
from .image_processing_magma import get_magma_grid_pinpoints


logger = logging.get_logger(__name__)


@auto_docstring
class MagmaProcessor(ProcessorMixin):
    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        patch_size=32,
        chat_template=None,
        image_token="<image>",
        **kwargs,
    ):
        r"""
        patch_size (`int`, *optional*, defaults to 32):
            The total stride of the vision tower: a `base_img_size` crop turns into
            `(base_img_size // patch_size) ** 2` features. Magma's ConvNeXt trunk downsamples by 32.
        image_token (`str`, *optional*, defaults to `"<image>"`):
            Special token used to denote image location.
        """
        self.patch_size = patch_size
        self.image_token = tokenizer.image_token if hasattr(tokenizer, "image_token") else image_token
        self.image_token_id = (
            tokenizer.image_token_id
            if getattr(tokenizer, "image_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.image_token)
        )
        super().__init__(image_processor, tokenizer, chat_template=chat_template)

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        image_size = image_inputs["image_sizes"][image_idx]
        if not isinstance(image_size, (list, tuple)):
            image_size = image_size.tolist()
        num_patch_height, num_patch_width = image_size
        height, width = image_inputs["pixel_values"][0][0].shape[-2:]
        num_image_tokens = self._get_number_of_features(num_patch_height, num_patch_width, height, width)
        return self.image_token * num_image_tokens

    def _get_number_of_features(self, num_patch_height: int, num_patch_width: int, height: int, width: int) -> int:
        """
        Magma tiles the crops' feature maps back into one `(rows * crop_height, cols * crop_width)` grid and marks
        the end of every row of that grid with a separator, so each row carries one feature more than it has
        columns.
        """
        patches_height = height // self.patch_size
        patches_width = width // self.patch_size
        feature_rows = num_patch_height * patches_height
        feature_columns = num_patch_width * patches_width
        return feature_rows * (feature_columns + 1)

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        """
        Computes the number of placeholder tokens needed for multimodal inputs with the given sizes.

        Args:
            image_sizes (list[list[int]], *optional*):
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
            max_num_crops = images_kwargs["max_num_crops"]
            base_img_size = images_kwargs["base_img_size"]
            possible_resolutions = get_magma_grid_pinpoints(max_num_crops, base_img_size)

            batch_num_image_tokens = []
            num_image_patches = []
            for image_size in image_sizes:
                best_resolution = select_best_resolution(image_size, possible_resolutions)
                num_patch_height = best_resolution[0] // base_img_size
                num_patch_width = best_resolution[1] // base_img_size
                batch_num_image_tokens.append(
                    self._get_number_of_features(num_patch_height, num_patch_width, base_img_size, base_img_size)
                )
                num_image_patches.append(num_patch_height * num_patch_width)
            vision_data.update({"num_image_tokens": batch_num_image_tokens, "num_image_patches": num_image_patches})

        return MultiModalData(**vision_data)


__all__ = ["MagmaProcessor"]
