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
"""Image processor class for MASA."""

import torch
from torchvision.transforms.v2 import functional as tvF

from ...image_processing_backends import TorchvisionBackend
from ...image_processing_utils import BatchFeature
from ...image_transforms import group_images_by_shape, reorder_images
from ...image_utils import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, PILImageResampling, SizeDict
from ...processing_utils import ImagesKwargs, Unpack
from ...utils import TensorType, auto_docstring


class MasaImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    size_divisor (`int`, *optional*, defaults to 32):
        The height and width of the images are padded (bottom and right) to a multiple of this value.
    """

    size_divisor: int


@auto_docstring
class MasaImageProcessor(TorchvisionBackend):
    """
    Resizes the images so that their longest edge is `size["longest_edge"]` (keeping the aspect ratio), normalizes
    them and pads them (bottom and right) to a multiple of `size_divisor`. Boxes predicted in the original image must
    be multiplied by the ratio between the processed (unpadded) and the original size before being given to the model.
    """

    valid_kwargs = MasaImageProcessorKwargs
    resample = PILImageResampling.BILINEAR
    image_mean = IMAGENET_DEFAULT_MEAN
    image_std = IMAGENET_DEFAULT_STD
    size = {"longest_edge": 1024}
    do_resize = True
    do_rescale = True
    do_normalize = True
    size_divisor = 32

    def __init__(self, **kwargs: Unpack[MasaImageProcessorKwargs]):
        super().__init__(**kwargs)

    def resize(self, image: "torch.Tensor", size: SizeDict, resample=None, **kwargs) -> "torch.Tensor":
        if not size.longest_edge:
            raise ValueError(f"The `size` dictionary must contain the key `longest_edge`. Got {size.keys()}")
        height, width = image.shape[-2:]
        scale = size.longest_edge / max(height, width)
        new_size = SizeDict(height=int(height * scale + 0.5), width=int(width * scale + 0.5))
        return super().resize(image=image, size=new_size, resample=resample, **kwargs)

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        do_resize: bool,
        size: SizeDict,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        size_divisor: int = 32,
        **kwargs,
    ) -> BatchFeature:
        grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=disable_grouping)
        processed_grouped = {}
        for shape, stacked_images in grouped_images.items():
            if do_resize:
                stacked_images = self.resize(stacked_images, size=size, resample=resample)
            stacked_images = self.rescale_and_normalize(
                stacked_images, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            processed_grouped[shape] = stacked_images
        processed_images = reorder_images(processed_grouped, grouped_images_index)

        max_height = max(image.shape[-2] for image in processed_images)
        max_width = max(image.shape[-1] for image in processed_images)
        max_height = -(-max_height // size_divisor) * size_divisor
        max_width = -(-max_width // size_divisor) * size_divisor
        padded = [
            torch.nn.functional.pad(image, (0, max_width - image.shape[-1], 0, max_height - image.shape[-2]))
            for image in processed_images
        ]
        return BatchFeature(data={"pixel_values": torch.stack(padded)}, tensor_type=return_tensors)


__all__ = ["MasaImageProcessor"]
