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
"""Image processor class for Magma."""

from typing import Union

import torch
from torchvision.transforms.v2 import functional as tvF

from ...image_processing_backends import TorchvisionBackend
from ...image_processing_utils import BatchFeature, select_best_resolution
from ...image_transforms import divide_to_patches, group_images_by_shape, reorder_images
from ...image_utils import (
    OPENAI_CLIP_MEAN,
    OPENAI_CLIP_STD,
    ChannelDimension,
    ImageInput,
    PILImageResampling,
    SizeDict,
    get_image_size,
)
from ...processing_utils import ImagesKwargs, Unpack
from ...utils import TensorType, auto_docstring


class MagmaImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    max_num_crops (`int`, *optional*):
        The largest number of crops an image may be cut into. The crops are laid out on a `(rows, cols)` grid
        holding at most `max_num_crops` crops, and the grid closest to the image's own aspect ratio is chosen.
    base_img_size (`int`, *optional*):
        The height and width of a single crop.
    """

    max_num_crops: int
    base_img_size: int


@auto_docstring
class MagmaImageProcessor(TorchvisionBackend):
    model_input_names = ["pixel_values", "image_sizes"]
    valid_kwargs = MagmaImageProcessorKwargs

    resample = PILImageResampling.BILINEAR
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    size = {"height": 512, "width": 512}
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    do_pad = True
    max_num_crops = 4
    base_img_size = 512

    def __init__(self, **kwargs: Unpack[MagmaImageProcessorKwargs]):
        super().__init__(**kwargs)

    @auto_docstring
    def preprocess(
        self, images: ImageInput | list[ImageInput], *args, **kwargs: Unpack[MagmaImageProcessorKwargs]
    ) -> BatchFeature:
        return super().preprocess(images, *args, **kwargs)

    @staticmethod
    def get_grid_pinpoints(max_num_crops: int, base_img_size: int) -> list[tuple[int, int]]:
        """
        Builds the resolutions an image may be resized to, as Magma's `process_anyres_image` does.

        Every resolution is a `(rows, cols)` grid of `base_img_size` crops holding at most `max_num_crops` crops.

        Args:
            max_num_crops (`int`):
                The largest number of crops a grid may hold.
            base_img_size (`int`):
                The height and width of a single crop.

        Returns:
            `list[tuple[int, int]]`: the candidate resolutions, as `(height, width)`.
        """
        grid_pinpoints = []
        for num_patch_height in range(1, max_num_crops + 1):
            for num_patch_width in range(1, max_num_crops // num_patch_height + 1):
                grid_pinpoints.append((num_patch_height * base_img_size, num_patch_width * base_img_size))
        return grid_pinpoints

    def _get_image_patches(
        self,
        image: "torch.Tensor",
        max_num_crops: int,
        base_img_size: int,
        resample: Union["PILImageResampling", "tvF.InterpolationMode", int] | None,
    ) -> tuple[list["torch.Tensor"], tuple[int, int]]:
        """
        Cuts an image into the crops of the grid that fits it best, and returns them with the shape of that grid.
        """
        possible_resolutions = self.get_grid_pinpoints(max_num_crops, base_img_size)
        image_size = get_image_size(image, channel_dim=ChannelDimension.FIRST)
        best_resolution = select_best_resolution(image_size, possible_resolutions)
        # Magma stretches the image onto the grid instead of padding it to keep the aspect ratio, and resizes with
        # `torch.nn.functional.interpolate(..., mode="bilinear")`, which does not antialias. Downscaling with the
        # backend's default (`antialias=True`) shifts pixels by up to ~0.3 in normalized units against the original.
        resized_image = self.resize(
            image=image,
            size=SizeDict(height=best_resolution[0], width=best_resolution[1]),
            resample=resample,
            antialias=False,
        )
        patches = divide_to_patches(resized_image, patch_size=base_img_size)
        grid_shape = (best_resolution[0] // base_img_size, best_resolution[1] // base_img_size)
        return patches, grid_shape

    def _pad_for_batching(self, pixel_values: list["torch.Tensor"]) -> list["torch.Tensor"]:
        """Pads images on the `num_of_crops` dimension with zeros to form a batch of same number of crops."""
        max_patch = max(len(x) for x in pixel_values)
        pixel_values = [
            torch.nn.functional.pad(image, pad=[0, 0, 0, 0, 0, 0, 0, max_patch - image.shape[0]])
            for image in pixel_values
        ]

        return pixel_values

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        do_resize: bool,
        size: SizeDict,
        max_num_crops: int,
        base_img_size: int,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        do_pad: bool | None,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        processed_images = []
        image_sizes = []

        for image in images:
            image_patches, grid_shape = self._get_image_patches(
                image,
                max_num_crops=max_num_crops,
                base_img_size=base_img_size,
                resample=resample,
            )

            # Group crops by size for batched processing
            processed_image_patches_grouped = {}
            grouped_image_patches, grouped_image_patches_index = group_images_by_shape(
                image_patches, disable_grouping=disable_grouping
            )
            for shape, stacked_image_patches in grouped_image_patches.items():
                if do_resize:
                    stacked_image_patches = self.resize(
                        image=stacked_image_patches,
                        size=size,
                        resample=resample,
                    )
                # Convert lists to tuples for lru_cache compatibility
                image_mean_tuple = tuple(image_mean) if isinstance(image_mean, list) else image_mean
                image_std_tuple = tuple(image_std) if isinstance(image_std, list) else image_std
                stacked_image_patches = self.rescale_and_normalize(
                    stacked_image_patches, do_rescale, rescale_factor, do_normalize, image_mean_tuple, image_std_tuple
                )
                processed_image_patches_grouped[shape] = stacked_image_patches
            processed_image_patches = reorder_images(processed_image_patches_grouped, grouped_image_patches_index)
            processed_image_patches = torch.stack(processed_image_patches, dim=0)
            processed_images.append(processed_image_patches)
            image_sizes.append(grid_shape)

        if do_pad:
            processed_images = self._pad_for_batching(processed_images)

        return BatchFeature(
            data={"pixel_values": processed_images, "image_sizes": image_sizes}, tensor_type=return_tensors
        )


__all__ = ["MagmaImageProcessor"]
