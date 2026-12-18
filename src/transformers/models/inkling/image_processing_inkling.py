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

import torch
from torchvision.transforms.v2 import functional as tvF

from ...image_processing_backends import TorchvisionBackend
from ...image_processing_utils import BatchFeature
from ...image_utils import ImageInput, PILImageResampling, SizeDict, validate_preprocess_arguments
from ...processing_utils import ImagesKwargs, Unpack
from ...utils import TensorType, auto_docstring
from ...utils.constants import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD


class InklingImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    rescale_image_frac (`float`, *optional*):
        Factor applied to the image's long edge before patch division, preserving aspect ratio. `None` disables
        the pre-scaling.
    rescale_image_max_upscaled_long_edge (`int`, *optional*):
        Cap, in pixels, on the upscaled long edge. Only limits growth: an image already above the cap is kept
        as is.
    """

    rescale_image_frac: float | None
    rescale_image_max_upscaled_long_edge: int | None


def get_patch_grid(height: int, width: int, patch_size: int) -> tuple[int, int]:
    """Returns the `(num_rows, num_cols)` patch grid `divide_to_patches` splits an image of the given size into."""
    return (height + patch_size - 1) // patch_size, width // patch_size + 1


def get_rescaled_size(
    height: int, width: int, rescale_image_frac: float | None, rescale_image_max_upscaled_long_edge: int | None
) -> tuple[int, int]:
    """Returns the `(height, width)` an image of the given size is rescaled to before being divided into patches."""
    if rescale_image_frac is None:
        return height, width
    long_edge = max(height, width)
    target_long_edge = long_edge * rescale_image_frac
    if rescale_image_max_upscaled_long_edge is not None:
        target_long_edge = min(target_long_edge, max(rescale_image_max_upscaled_long_edge, long_edge))
    ratio = target_long_edge / long_edge
    if ratio == 1.0:
        return height, width
    # half-up rounding to match reference
    return math.floor(height * ratio + 0.5), math.floor(width * ratio + 0.5)


# Slightly different from `image_transforms.divide_to_patches`
def divide_to_patches(image: "torch.Tensor", patch_size: int) -> list["torch.Tensor"]:
    height, width = image.shape[-2], image.shape[-1]
    num_rows, num_cols = get_patch_grid(height, width, patch_size)

    patches = []
    for i in range(num_rows):
        for j in range(num_cols):
            y_base = i * patch_size
            x_base = j * patch_size
            patch = image[..., y_base : y_base + patch_size, x_base : x_base + patch_size]
            patches.append(patch)
    return patches


@auto_docstring(custom_intro="Constructs a Inkling image processor.")
class InklingImageProcessor(TorchvisionBackend):
    resample = PILImageResampling.LANCZOS
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    default_to_square = False
    do_convert_rgb = True
    do_rescale = True
    do_normalize = True
    size = {"height": 40, "width": 40}
    rescale_image_frac = None
    rescale_image_max_upscaled_long_edge = 2048
    valid_kwargs = InklingImageProcessorKwargs

    def __init__(self, **kwargs: Unpack[InklingImageProcessorKwargs]):
        super().__init__(**kwargs)

    def _validate_preprocess_kwargs(
        self,
        do_rescale: bool | None = None,
        rescale_factor: float | None = None,
        do_normalize: bool | None = None,
        image_mean: float | tuple[float] | None = None,
        image_std: float | tuple[float] | None = None,
        do_resize: bool | None = None,
        size: SizeDict | None = None,
        do_center_crop: bool | None = None,
        crop_size: SizeDict | None = None,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None" = None,
        **kwargs,
    ):
        """
        Validate the kwargs for the preprocess method.
        """
        if do_resize is False:
            raise ValueError("`do_resize` cannot be set to `False` for this model!")

        if size.height != size.width:
            raise ValueError(f"Can resize only to square size but got {size}")

        validate_preprocess_arguments(
            do_rescale=do_rescale,
            rescale_factor=rescale_factor,
            do_normalize=do_normalize,
            image_mean=image_mean,
            image_std=image_std,
            do_center_crop=do_center_crop,
            crop_size=crop_size,
            do_resize=do_resize,
            size=size,
            resample=resample,
        )

    @auto_docstring(
        custom_intro="""
        Converts images to RGB, rescales pixel values by `1/255`, and normalizes them with the default image mean and
        standard deviation, returning a `BatchFeature` of the processed images.
        """
    )
    def preprocess(
        self,
        images: ImageInput,
        **kwargs: Unpack[ImagesKwargs],
    ) -> BatchFeature:
        return super().preprocess(images, **kwargs)

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        size: SizeDict,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        rescale_image_frac: float | None,
        rescale_image_max_upscaled_long_edge: int | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        per_image_patches: list[torch.Tensor] = []
        num_patches: list[int] = []
        for image in images:
            height, width = image.shape[-2:]
            new_height, new_width = get_rescaled_size(
                height, width, rescale_image_frac, rescale_image_max_upscaled_long_edge
            )
            if (new_height, new_width) != (height, width):
                image = self.resize(image, SizeDict(height=new_height, width=new_width), resample=resample)
            image_patches = divide_to_patches(image, size.height)
            image_patches = [im.float() for im in image_patches]  # so we can pad with -1.0
            image_patches = self.pad(
                image_patches, pad_size=SizeDict(height=size.height, width=size.width), fill_value=-1.0
            )
            image_patches = torch.stack(image_patches, dim=0)
            image_patches = self.rescale_and_normalize(
                image_patches, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            image_patches = image_patches[..., None].repeat(1, 1, 1, 1, 2)
            per_image_patches.append(image_patches)
            num_patches.append(image_patches.shape[0])

        pixel_values = torch.cat(per_image_patches, dim=0).permute(0, 4, 2, 3, 1)
        data = {
            "pixel_values": pixel_values,
            "num_patches": torch.tensor(num_patches),
        }
        return BatchFeature(data=data, tensor_type=return_tensors)

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs: dict | None = None) -> int:
        """
        A utility that returns number of image patches for a given image size.

        Args:
            height (`int`):
                Height of the input image.
            width (`int`):
                Width of the input image.
            images_kwargs (`dict`, *optional*)
                Any kwargs to override defaults of the image processor.
        Returns:
            `int`: Number of image patches per image.
        """
        images_kwargs = self._merge_and_standardize_kwargs(**(images_kwargs or {}))
        size = images_kwargs["size"]
        rescale_image_frac = images_kwargs["rescale_image_frac"]
        rescale_image_max_upscaled_long_edge = images_kwargs["rescale_image_max_upscaled_long_edge"]
        height, width = get_rescaled_size(height, width, rescale_image_frac, rescale_image_max_upscaled_long_edge)
        num_rows, num_cols = get_patch_grid(height, width, size["height"])
        return num_rows * num_cols


__all__ = ["InklingImageProcessor"]
