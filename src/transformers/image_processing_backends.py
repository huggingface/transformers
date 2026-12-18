# Copyright 2025 The HuggingFace Inc. team.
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

from collections.abc import Iterable
from functools import lru_cache
from typing import Any, Optional, Union

import numpy as np

from .image_processing_base import BatchFeature
from .image_processing_utils import BaseImageProcessor
from .image_transforms import (
    center_crop as np_center_crop,
)
from .image_transforms import convert_to_rgb as convert_to_rgb_pil
from .image_transforms import (
    divide_to_patches,  # noqa: F401 - re-exported for backward compat with image_processing_utils_fast
    get_resize_output_image_size,
    get_size_with_aspect_ratio,
    group_images_by_shape,
    reorder_images,
)
from .image_transforms import (
    normalize as np_normalize,
)
from .image_transforms import (
    rescale as np_rescale,
)
from .image_transforms import (
    resize as np_resize,
)
from .image_utils import (
    ChannelDimension,
    ImageInput,
    ImageType,
    SizeDict,
    get_image_size,
    get_image_size_for_max_height_width,
    get_image_type,
    get_max_height_width,
    infer_channel_dimension_format,
    is_valid_image,
    load_image_as_tensor,
)
from .processing_utils import ImagesKwargs, Unpack
from .utils import (
    TensorType,
    is_torch_available,
    is_torchvision_available,
    is_vision_available,
    logging,
)
from .utils.import_utils import is_rocm_platform, is_torchdynamo_compiling, is_torchvision_greater_or_equal, requires


if is_vision_available():
    from .image_utils import PILImageResampling

if is_torch_available():
    import torch

if is_torchvision_available():
    from torchvision.transforms.v2 import functional as tvF

    from .image_utils import pil_torch_interpolation_mapping, torch_pil_interpolation_mapping
else:
    pil_torch_interpolation_mapping = None
    torch_pil_interpolation_mapping = None


logger = logging.get_logger(__name__)


@requires(backends=("torch", "torchvision"))
class TorchvisionBackend(BaseImageProcessor):
    """Torchvision backend for GPU-accelerated batched image processing."""

    def __init__(self, **kwargs: Unpack[ImagesKwargs]):
        super().__init__(**kwargs)
        self._set_attributes(**kwargs)

    @property
    def backend(self) -> str:
        """
        `str`: The backend used by this image processor.
        """
        return "torchvision"

    def fetch_images(self, image_url_or_urls: str | list[str] | list[list[str]]):
        """
        Convert a single or a list of URLs / paths into `torch.Tensor` objects.

        Already-valid image objects (tensors, numpy arrays, PIL Images) are passed through
        unchanged so that callers who pre-load images are unaffected.

        Args:
            image_url_or_urls (`str | list[str] | list[list[str]]`):
                A string representing a single URL or file path, or a list/tuple of such strings; if the input is
                already a valid image object like a tensor, numpy array, or PIL Image, it is returned as-is.

        Returns:
            `Union[torch.Tensor, List[torch.Tensor]]`: A single `torch.Tensor` if a single URL/path was provided, or a
            list of `torch.Tensor` objects if a list was provided.
        """
        if isinstance(image_url_or_urls, (list, tuple)):
            return [self.fetch_images(x) for x in image_url_or_urls]
        elif isinstance(image_url_or_urls, str):
            return load_image_as_tensor(image_url_or_urls)
        elif is_valid_image(image_url_or_urls):
            return image_url_or_urls
        else:
            raise TypeError(f"only a single or a list of entries is supported but got type={type(image_url_or_urls)}")

    def process_image(
        self,
        image: ImageInput,
        do_convert_rgb: bool | None = None,
        input_data_format: str | ChannelDimension | None = None,
        device: Optional["torch.device"] = None,
        **kwargs: Unpack[ImagesKwargs],
    ) -> "torch.Tensor":
        """Process a single image for torchvision backend.

        Args:
            image (`ImageInput`):
                The input image to process, which can be a PIL image, torch tensor, or numpy array.
            do_convert_rgb (`bool`, *optional*):
                Whether to convert the image to RGB format; if None, the default behavior is applied based on the image
                type.
            input_data_format (`str | ChannelDimension`, *optional*):
                The channel dimension format to use, either FIRST or LAST; if None, it is inferred from the image.
            device (`torch.device`, *optional*):
                Optional torch device to move the processed tensor to.

        Returns:
            `torch.Tensor`: A torch.Tensor containing the processed image in channel-first format.
        """
        image_type = get_image_type(image)
        if image_type not in [ImageType.PIL, ImageType.TORCH, ImageType.NUMPY]:
            raise ValueError(f"Unsupported input image type {image_type}")

        if image_type == ImageType.PIL:
            # when input is PIL apply PIL's conversion to not lose mode
            image = convert_to_rgb_pil(image, return_numpy=True) if do_convert_rgb else np.array(image)
            image = torch.from_numpy(image)
            input_data_format = ChannelDimension.LAST
        elif image_type == ImageType.NUMPY:
            image = torch.from_numpy(image)

        # Normalize to channel-first
        if image.ndim == 2:
            image = image.unsqueeze(0)
            input_data_format = ChannelDimension.FIRST

        if input_data_format is None:
            input_data_format = infer_channel_dimension_format(image, num_channels=(1, 3, 4))
        if input_data_format == ChannelDimension.LAST:
            image = image.permute(2, 0, 1)

        # Arrays/tensors: PIL mode is gone, so 1ch -> expand, 4ch -> RGBA
        if do_convert_rgb and image_type != ImageType.PIL:
            image = self.convert_to_rgb(image, input_data_format=ChannelDimension.FIRST)

        image = image.contiguous()
        if device is not None:
            image = image.to(device)
        return image

    def convert_to_rgb(
        self, image: "torch.Tensor", input_data_format: str | ChannelDimension | None = None
    ) -> "torch.Tensor":
        """Convert an image to RGB format.

        Args:
            image (`torch.Tensor`):
                A `torch.Tensor` representing the input image, which may be grayscale (2D), RGB (3-channel), or RGBA
                (4-channel).
            input_data_format (`str | ChannelDimension`, *optional*):
                An optional string or `ChannelDimension` value indicating whether the channel dimension is last or
                first; if not provided, it is inferred from the image shape.

        Returns:
            `torch.Tensor`: The converted image as a `torch.Tensor` in RGB format with three channels.
        """
        # no-op for 3/4-channel inputs and converts only if grayscale
        # NOTEL tvF cannot handle images with no channel dim so fix it before
        if image.ndim == 2:
            image = image[None]
        image = tvF.grayscale_to_rgb(image)

        if image.shape[0] == 4:
            if image.is_floating_point() and (image.min() < 0.0 or image.max() > 1.0):
                raise ValueError(
                    f"The image to be converted to RGB contains values outside the range [0, 1], got [{image.min().item()}, {image.max().item()}]."
                )
            if input_data_format is None:
                input_data_format = infer_channel_dimension_format(image, num_channels=(4,))

            channel_axis = -1 if input_data_format == ChannelDimension.LAST else -3
            image = image.movedim(channel_axis, -1)
            orig_dtype = image.dtype
            image = tvF.to_dtype(image, torch.float32, scale=True)
            image = image[..., :3] * image[..., 3:] + (1 - image[..., 3:])
            image = tvF.to_dtype(image, orig_dtype, scale=True)
            image = image.movedim(-1, channel_axis)

        return image

    def pad(
        self,
        images: list["torch.Tensor"],
        pad_size: SizeDict = None,
        fill_value: int | None = 0,
        padding_mode: str | None = "constant",
        return_mask: bool = False,
        disable_grouping: bool | None = False,
        is_nested: bool | None = False,
        **kwargs,
    ) -> Union[tuple["torch.Tensor", "torch.Tensor"], "torch.Tensor"]:
        """Pad images using Torchvision with batched operations.

        Args:
            images (`list[torch.Tensor]`):
                A list of `torch.Tensor` objects representing the images to be padded.
            pad_size (`SizeDict`, *optional*):
                A dictionary specifying the target height and width for padding, or `None` to automatically determine
                the maximum size from the input images.
            fill_value (`int | None`, *optional*, defaults to 0):
                The value used to fill the padded regions, defaulting to 0.
            padding_mode (`str | None`, *optional*, defaults to `"constant"`):
                The mode used for padding, defaulting to 'constant'.
            return_mask (`bool`, *optional*, defaults to `False`):
                If `True`, returns both the padded images and a corresponding mask tensor indicating the original image
                areas; otherwise, only returns the padded images.
            disable_grouping (`bool | None`, *optional*, defaults to `False`):
                If `True`, prevents grouping images by shape before processing, ensuring each image is padded
                individually.
            is_nested (`bool | None`, *optional*, defaults to `False`):
                Indicates whether the input structure is nested, affecting how images are reordered after processing.

        Returns:
            `Union[tuple[torch.Tensor, torch.Tensor], torch.Tensor]`: Returns either a single tensor containing the
            padded images or a tuple of tensors containing the padded images and their corresponding masks, depending
            on the `return_mask` argument.
        """
        if pad_size is not None:
            if not (pad_size.height and pad_size.width):
                raise ValueError(f"Pad size must contain 'height' and 'width' keys only. Got pad_size={pad_size}.")
            pad_size = (pad_size.height, pad_size.width)
        else:
            pad_size = get_max_height_width(images)

        grouped_images, grouped_images_index = group_images_by_shape(
            images, disable_grouping=disable_grouping, is_nested=is_nested
        )
        processed_images_grouped = {}
        processed_masks_grouped = {}
        for shape, stacked_images in grouped_images.items():
            image_size = stacked_images.shape[-2:]
            padding_height = pad_size[0] - image_size[0]
            padding_width = pad_size[1] - image_size[1]
            if padding_height < 0 or padding_width < 0:
                raise ValueError(
                    f"Padding dimensions are negative. Please make sure that the `pad_size` is larger than the "
                    f"image size. Got pad_size={pad_size}, image_size={image_size}."
                )
            if image_size != pad_size:
                padding = (0, 0, padding_width, padding_height)
                stacked_images = tvF.pad(stacked_images, padding, fill=fill_value, padding_mode=padding_mode)
            processed_images_grouped[shape] = stacked_images

            if return_mask:
                stacked_masks = torch.zeros_like(stacked_images, dtype=torch.int64)[..., 0, :, :]
                stacked_masks[..., : image_size[0], : image_size[1]] = 1
                processed_masks_grouped[shape] = stacked_masks

        processed_images = reorder_images(processed_images_grouped, grouped_images_index, is_nested=is_nested)
        if return_mask:
            processed_masks = reorder_images(processed_masks_grouped, grouped_images_index, is_nested=is_nested)
            return processed_images, processed_masks

        return processed_images

    def resize(
        self,
        image: "torch.Tensor",
        size: SizeDict,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None" = None,
        antialias: bool = True,
        **kwargs,
    ) -> "torch.Tensor":
        """Resize an image using Torchvision.

        Args:
            image (`torch.Tensor`):
                A torch.Tensor containing the image to resize.
            size (`SizeDict`):
                A SizeDict specifying the target dimensions, which can include height and width, max_height and
                max_width, or shortest_edge.
            resample (`PILImageResampling | tvF.InterpolationMode | int`, *optional*):
                Optional interpolation mode for resizing, which can be a PILImageResampling enum, torchvision
                InterpolationMode, or an integer; defaults to BILINEAR if not provided.
            antialias (`bool`, *optional*, defaults to `True`):
                Boolean flag indicating whether to apply antialiasing during resizing, defaults to True.

        Returns:
            `torch.Tensor`: A torch.Tensor containing the resized image.
        """
        # Convert PIL resample to torchvision interpolation if needed
        if resample is not None:
            if isinstance(resample, (PILImageResampling, int)):
                interpolation = pil_torch_interpolation_mapping[resample]
            else:
                interpolation = resample
        else:
            interpolation = tvF.InterpolationMode.BILINEAR
        if interpolation == tvF.InterpolationMode.LANCZOS and (
            not is_torchvision_greater_or_equal("0.27") or image.device.type != "cpu"
        ):
            logger.warning_once(
                "LANCZOS resample requires torchvision >= 0.27 and processing on CPU; it is not supported on CUDA or for "
                "torchvision < 0.27. Falling back to BICUBIC which approximates LANCZOS. To match the original model exactly"
                ", upgrade torchvision and move the tensors to CPU before resizing, or use a PIL backend image processor instead."
            )
            interpolation = tvF.InterpolationMode.BICUBIC

        if size.shortest_edge and size.longest_edge:
            new_size = get_size_with_aspect_ratio(
                image.size()[-2:],
                size.shortest_edge,
                size.longest_edge,
            )
        elif size.shortest_edge:
            new_size = get_resize_output_image_size(
                image,
                size=size.shortest_edge,
                default_to_square=False,
                input_data_format=ChannelDimension.FIRST,
            )
        elif size.max_height and size.max_width:
            new_size = get_image_size_for_max_height_width(image.size()[-2:], size.max_height, size.max_width)
        elif size.height and size.width:
            new_size = (size.height, size.width)
        else:
            raise ValueError(
                "Size must contain 'height' and 'width' keys, or 'max_height' and 'max_width', or 'shortest_edge' key. Got"
                f" {size}."
            )

        # Workaround for torch.compile issue with uint8 on AMD GPUs
        if is_torchdynamo_compiling() and is_rocm_platform():
            return self._compile_friendly_resize(image, new_size, interpolation, antialias)
        return tvF.resize(image, new_size, interpolation=interpolation, antialias=antialias)

    @staticmethod
    def _compile_friendly_resize(
        image: "torch.Tensor",
        new_size: tuple[int, int],
        interpolation: Optional["tvF.InterpolationMode"] = None,
        antialias: bool = True,
    ) -> "torch.Tensor":
        """A wrapper around tvF.resize for torch.compile compatibility with uint8 tensors."""
        if image.dtype == torch.uint8:
            image = image.float() / 256
            image = tvF.resize(image, new_size, interpolation=interpolation, antialias=antialias)
            image = image * 256
            image = torch.where(image > 255, 255, image)
            image = torch.where(image < 0, 0, image)
            image = image.round().to(torch.uint8)
        else:
            image = tvF.resize(image, new_size, interpolation=interpolation, antialias=antialias)
        return image

    def rescale(
        self,
        image: "torch.Tensor",
        scale: float,
        **kwargs,
    ) -> "torch.Tensor":
        """Rescale an image by a scale factor using Torchvision.

        Args:
            image (`torch.Tensor`):
                A `torch.Tensor` representing the input image to be rescaled.
            scale (`float`):
                A float value representing the multiplicative factor by which the image will be rescaled.

        Returns:
            `torch.Tensor`: The rescaled image as a `torch.Tensor` resulting from multiplying the input image by the
            scale factor.
        """
        return image * scale

    def normalize(
        self,
        image: "torch.Tensor",
        mean: float | Iterable[float],
        std: float | Iterable[float],
        inplace: bool = False,
        **kwargs,
    ) -> "torch.Tensor":
        """Normalize an image using Torchvision.

        Args:
            image (`torch.Tensor`):
                A `torch.Tensor` representing the input image to be normalized.
            mean (`float | Iterable[float]`):
                The mean value or iterable of mean values used for normalization.
            std (`float | Iterable[float]`):
                The standard deviation value or iterable of standard deviation values used for normalization.
            inplace (`bool`, *optional*, defaults to `False`):
                A boolean flag indicating whether to perform the operation in-place, defaulting to `False`.

        Returns:
            `torch.Tensor`: The normalized image as a `torch.Tensor`.
        """
        return tvF.normalize(image, mean, std, inplace=inplace)

    @lru_cache(maxsize=10)
    def _fuse_mean_std_and_rescale_factor(
        self,
        do_normalize: bool | None = None,
        image_mean: float | list[float] | None = None,
        image_std: float | list[float] | None = None,
        do_rescale: bool | None = None,
        rescale_factor: float | None = None,
        device: Optional["torch.device"] = None,
    ) -> tuple:
        if do_rescale and do_normalize:
            # Fused rescale and normalize
            image_mean = torch.tensor(image_mean, device=device) * (1.0 / rescale_factor)
            image_std = torch.tensor(image_std, device=device) * (1.0 / rescale_factor)
            do_rescale = False
        return image_mean, image_std, do_rescale

    def rescale_and_normalize(
        self,
        images: "torch.Tensor",
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float],
        image_std: float | list[float],
    ) -> "torch.Tensor":
        """Rescale and normalize images using Torchvision (fused for efficiency).

        Args:
            images (`torch.Tensor`):
                A `torch.Tensor` containing the input images to be processed.
            do_rescale (`bool`):
                A boolean flag indicating whether to apply a rescaling operation to the images.
            rescale_factor (`float`):
                A float value representing the factor by which to rescale the images if `do_rescale` is true.
            do_normalize (`bool`):
                A boolean flag indicating whether to apply normalization to the images.
            image_mean (`float | list[float]`):
                The mean values used for normalization, provided as either a single float or a list of floats matching
                the number of channels.
            image_std (`float | list[float]`):
                The standard deviation values used for normalization, provided as either a single float or a list of
                floats matching the number of channels.

        Returns:
            `torch.Tensor`: The processed `torch.Tensor` containing the rescaled and/or normalized images.
        """
        image_mean, image_std, do_rescale = self._fuse_mean_std_and_rescale_factor(
            do_normalize=do_normalize,
            image_mean=image_mean,
            image_std=image_std,
            do_rescale=do_rescale,
            rescale_factor=rescale_factor,
            device=images.device,
        )
        if do_normalize:
            # Mean and std dims must match image channels for in place conversion
            inplace_mean = torch.as_tensor(image_mean).numel() in (1, images.shape[-3])
            inplace_std = torch.as_tensor(image_std).numel() in (1, images.shape[-3])
            # Convert copied tensors inplace for speed
            inplace = images.dtype != torch.float32 and inplace_mean and inplace_std
            images = self.normalize(images.to(torch.float32), image_mean, image_std, inplace=inplace)
        elif do_rescale:
            images = self.rescale(images, rescale_factor)

        return images

    def center_crop(
        self,
        image: "torch.Tensor",
        size: SizeDict,
        **kwargs,
    ) -> "torch.Tensor":
        """Center crop an image using Torchvision.

        Args:
            image (`torch.Tensor`):
                A `torch.Tensor` representing the input image to be cropped.
            size (`SizeDict`):
                A dictionary containing 'height' and 'width' keys specifying the target dimensions for the cropped
                image.

        Returns:
            `torch.Tensor`: The center-cropped image as a `torch.Tensor`.
        """
        if size.height is None or size.width is None:
            raise ValueError(f"The size dictionary must have keys 'height' and 'width'. Got {size.keys()}")
        image_height, image_width = image.shape[-2:]
        crop_height, crop_width = size.height, size.width

        if crop_width > image_width or crop_height > image_height:
            padding_ltrb = [
                (crop_width - image_width) // 2 if crop_width > image_width else 0,
                (crop_height - image_height) // 2 if crop_height > image_height else 0,
                (crop_width - image_width + 1) // 2 if crop_width > image_width else 0,
                (crop_height - image_height + 1) // 2 if crop_height > image_height else 0,
            ]
            image = tvF.pad(image, padding_ltrb, fill=0)
            image_height, image_width = image.shape[-2:]
            if crop_width == image_width and crop_height == image_height:
                return image

        crop_top = int((image_height - crop_height) / 2.0)
        crop_left = int((image_width - crop_width) / 2.0)
        return tvF.crop(image, crop_top, crop_left, crop_height, crop_width)

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        do_resize: bool,
        size: SizeDict,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None",
        do_center_crop: bool,
        crop_size: SizeDict,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        do_pad: bool | None,
        pad_size: SizeDict | None,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        """Preprocess using Torchvision backend (fast, GPU-accelerated)."""
        # Group images by size for batched resizing
        grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=disable_grouping)
        resized_images_grouped = {}
        for shape, stacked_images in grouped_images.items():
            if do_resize:
                stacked_images = self.resize(image=stacked_images, size=size, resample=resample)
            resized_images_grouped[shape] = stacked_images
        resized_images = reorder_images(resized_images_grouped, grouped_images_index)

        # Group images by size for further processing
        grouped_images, grouped_images_index = group_images_by_shape(resized_images, disable_grouping=disable_grouping)
        processed_images_grouped = {}
        for shape, stacked_images in grouped_images.items():
            if do_center_crop:
                stacked_images = self.center_crop(stacked_images, crop_size)
            # Fused rescale and normalize
            stacked_images = self.rescale_and_normalize(
                stacked_images, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            processed_images_grouped[shape] = stacked_images
        processed_images = reorder_images(processed_images_grouped, grouped_images_index)

        if do_pad:
            processed_images = self.pad(processed_images, pad_size=pad_size, disable_grouping=disable_grouping)

        return BatchFeature(data={"pixel_values": processed_images}, tensor_type=return_tensors)


@requires(backends=("vision",))
class PilBackend(BaseImageProcessor):
    """PIL/NumPy backend for portable CPU-only image processing."""

    def __init__(self, **kwargs: Unpack[ImagesKwargs]):
        super().__init__(**kwargs)
        self._set_attributes(**kwargs)

    @property
    def backend(self) -> str:
        """
        `str`: The backend used by this image processor.
        """
        return "pil"

    def process_image(
        self,
        image: ImageInput,
        do_convert_rgb: bool | None = None,
        input_data_format: str | ChannelDimension | None = None,
        **kwargs: Unpack[ImagesKwargs],
    ) -> np.ndarray:
        """Process a single image for PIL backend.

        Args:
            image (`ImageInput`):
                The input image, which can be a PIL Image, a PyTorch tensor, or a NumPy array.
            do_convert_rgb (`bool`, *optional*):
                An optional boolean flag indicating whether to convert the image to RGB format before processing.
            input_data_format (`str | ChannelDimension`, *optional*):
                An optional string or ChannelDimension enum specifying the expected channel dimension format of the
                input image.

        Returns:
            `np.ndarray`: A NumPy array representing the processed image with channels in the first dimension.
        """
        image_type = get_image_type(image)
        if image_type not in [ImageType.PIL, ImageType.TORCH, ImageType.NUMPY]:
            raise ValueError(f"Unsupported input image type {image_type}")

        if image_type == ImageType.TORCH:
            image = image.numpy()

        # Apply conversion first to not lose PIL mode for PIL.Image.Image
        if do_convert_rgb:
            image = self.convert_to_rgb(image, input_data_format=input_data_format)
        elif image_type == ImageType.PIL:
            image = np.array(image)

        # Work out the channel-layout and normalize to channel-first
        if image.ndim == 2:
            image = image[None]
            input_data_format = ChannelDimension.FIRST
        elif image_type == ImageType.PIL:
            # we called `np.array(PIL)` which is always `(H, W, C)`
            image = np.moveaxis(image, -1, 0)
            input_data_format = ChannelDimension.FIRST
        elif input_data_format is None:
            input_data_format = infer_channel_dimension_format(image, num_channels=(1, 3, 4))

        if input_data_format == ChannelDimension.LAST:
            image = np.moveaxis(image, -1, 0)

        return image

    def convert_to_rgb(
        self,
        image: np.ndarray,
        input_data_format: str | ChannelDimension | None = None,
    ) -> np.ndarray:
        """Convert an image to RGB format.

        Args:
            image (`np.ndarray`):
                A NumPy array representing the input image.
            input_data_format (`str | ChannelDimension`, *optional*):
                An optional string or channel dimension indicator specifying the input data format.

        Returns:
            `np.ndarray`: A NumPy array containing the converted RGB image.
        """
        return convert_to_rgb_pil(image, input_data_format=input_data_format, return_numpy=True)

    def pad(
        self,
        images: list[np.ndarray],
        pad_size: SizeDict = None,
        fill_value: int | None = 0,
        padding_mode: str | None = "constant",
        return_mask: bool = False,
        **kwargs,
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | list[np.ndarray]:
        """Pad images to specified size using NumPy.

        Args:
            images (`list[np.ndarray]`):
                A list of input images represented as NumPy arrays.
            pad_size (`SizeDict`, *optional*):
                A dictionary specifying the target height and width for the padded images, or None to automatically
                determine the maximum dimensions from the input list.
            fill_value (`int | None`, *optional*, defaults to 0):
                The value used to fill the padded regions when the padding mode is 'constant', defaulting to 0.
            padding_mode (`str | None`, *optional*, defaults to `"constant"`):
                The method used for padding, such as 'constant' or other modes supported by NumPy's pad function,
                defaulting to 'constant'.
            return_mask (`bool`, *optional*, defaults to `False`):
                A boolean flag indicating whether to return an additional list of binary masks alongside the padded
                images.

        Returns:
            `tuple[list[np.ndarray], list[np.ndarray]] | list[np.ndarray]`: A tuple containing the list of padded
            images and a list of corresponding binary masks if `return_mask` is True, otherwise just the list of padded
            images.
        """
        if pad_size is not None:
            if not (pad_size.height and pad_size.width):
                raise ValueError(f"Pad size must contain 'height' and 'width' keys only. Got pad_size={pad_size}.")
            target_height, target_width = pad_size.height, pad_size.width
        else:
            target_height, target_width = get_max_height_width(images)

        processed_images = []
        processed_masks = []

        for image in images:
            height, width = get_image_size(image, channel_dim=ChannelDimension.FIRST)
            padding_height = target_height - height
            padding_width = target_width - width

            if padding_height < 0 or padding_width < 0:
                raise ValueError(
                    f"Padding dimensions are negative. Please make sure that the `pad_size` is larger than the "
                    f"image size. Got pad_size=({target_height}, {target_width}), image_size=({height}, {width})."
                )

            if height != target_height or width != target_width:
                # Pad format: ((before_1, after_1), (before_2, after_2), ...)
                # For CHW format: ((0, 0), (0, padding_height), (0, padding_width))
                pad_width = ((0, 0), (0, padding_height), (0, padding_width))
                if padding_mode == "constant":
                    image = np.pad(image, pad_width, mode="constant", constant_values=fill_value)
                else:
                    image = np.pad(image, pad_width, mode=padding_mode)

            processed_images.append(image)

            if return_mask:
                mask = np.zeros((target_height, target_width), dtype=np.int64)
                mask[:height, :width] = 1
                processed_masks.append(mask)

        if return_mask:
            return processed_images, processed_masks
        return processed_images

    def resize(
        self,
        image: np.ndarray,
        size: SizeDict,
        resample: "PILImageResampling | None" = None,
        reducing_gap: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Resize an image using PIL/NumPy.

        Args:
            image (`np.ndarray`):
                The input image as a NumPy array to be resized.
            size (`SizeDict`):
                A dictionary specifying the target dimensions, which can include 'height' and 'width', or
                'shortest_edge' and 'longest_edge', or 'max_height' and 'max_width'.
            resample (`PILImageResampling`, *optional*):
                An optional interpolation mode from `PILImageResampling` or an integer; if not provided, bilinear
                interpolation is used by default.
            reducing_gap (`int`, *optional*):
                An optional integer parameter passed to the underlying resizing function.

        Returns:
            `np.ndarray`: The resized image as a NumPy array.
        """
        # PIL backend only supports PILImageResampling
        if resample is not None and not isinstance(resample, (PILImageResampling, int)):
            if torch_pil_interpolation_mapping is not None and resample in torch_pil_interpolation_mapping:
                resample = torch_pil_interpolation_mapping[resample]
            else:
                resample = PILImageResampling.BILINEAR
        resample = resample if resample is not None else PILImageResampling.BILINEAR

        if size.shortest_edge and size.longest_edge:
            height, width = get_image_size(image, channel_dim=ChannelDimension.FIRST)
            new_size = get_size_with_aspect_ratio(
                (height, width),
                size.shortest_edge,
                size.longest_edge,
            )
        elif size.shortest_edge:
            new_size = get_resize_output_image_size(
                image,
                size=size.shortest_edge,
                default_to_square=False,
                input_data_format=ChannelDimension.FIRST,
            )
        elif size.max_height and size.max_width:
            height, width = get_image_size(image, channel_dim=ChannelDimension.FIRST)
            new_size = get_image_size_for_max_height_width((height, width), size.max_height, size.max_width)
        elif size.height and size.width:
            new_size = (size.height, size.width)
        else:
            raise ValueError(
                "Size must contain 'height' and 'width' keys, or 'max_height' and 'max_width', or 'shortest_edge' key. Got"
                f" {size}."
            )

        return np_resize(
            image,
            size=new_size,
            resample=resample,
            reducing_gap=reducing_gap,
            data_format=ChannelDimension.FIRST,
            input_data_format=ChannelDimension.FIRST,
        )

    def rescale(
        self,
        image: np.ndarray,
        scale: float,
        **kwargs,
    ) -> np.ndarray:
        """Rescale an image by a scale factor using NumPy.

        Args:
            image (`np.ndarray`):
                A NumPy array representing the input image to be rescaled.
            scale (`float`):
                A float value representing the factor by which the image dimensions should be multiplied.

        Returns:
            `np.ndarray`: A NumPy array containing the rescaled image.
        """
        return np_rescale(
            image,
            scale=scale,
            data_format=ChannelDimension.FIRST,
            input_data_format=ChannelDimension.FIRST,
        )

    def normalize(
        self,
        image: np.ndarray,
        mean: float | Iterable[float],
        std: float | Iterable[float],
        **kwargs,
    ) -> np.ndarray:
        """Normalize an image using NumPy.

        Args:
            image (`np.ndarray`):
                The input image as a NumPy array, which is expected to be in channel-first format.
            mean (`float | Iterable[float]`):
                A float or iterable of floats representing the mean value(s) to subtract from the image.
            std (`float | Iterable[float]`):
                A float or iterable of floats representing the standard deviation value(s) to divide the image by.

        Returns:
            `np.ndarray`: A normalized NumPy array with the same shape as the input image.
        """
        return np_normalize(
            image,
            mean=mean,
            std=std,
            data_format=ChannelDimension.FIRST,
            input_data_format=ChannelDimension.FIRST,
        )

    def center_crop(
        self,
        image: np.ndarray,
        size: SizeDict,
        **kwargs,
    ) -> np.ndarray:
        """Center crop an image using NumPy.

        Args:
            image (`np.ndarray`):
                A NumPy array representing the input image in channel-first format.
            size (`SizeDict`):
                A dictionary containing 'height' and 'width' keys that define the target dimensions for the cropped
                image.

        Returns:
            `np.ndarray`: A NumPy array containing the center-cropped image with the specified dimensions.
        """
        if size.height is None or size.width is None:
            raise ValueError(f"The size dictionary must have keys 'height' and 'width'. Got {size.keys()}")

        return np_center_crop(
            image,
            size=(size.height, size.width),
            data_format=ChannelDimension.FIRST,
            input_data_format=ChannelDimension.FIRST,
        )

    def _preprocess(
        self,
        images: list[np.ndarray],
        do_resize: bool,
        size: SizeDict,
        resample: "PILImageResampling | None",
        do_center_crop: bool,
        crop_size: SizeDict,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        do_pad: bool | None,
        pad_size: SizeDict | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        """Preprocess using PIL backend (portable, CPU-only)."""
        processed_images = []
        for image in images:
            if do_resize:
                image = self.resize(image=image, size=size, resample=resample)
            if do_center_crop:
                image = self.center_crop(image, crop_size)
            if do_rescale:
                image = self.rescale(image, rescale_factor)
            if do_normalize:
                image = self.normalize(image, image_mean, image_std)
            processed_images.append(image)

        if do_pad:
            processed_images = self.pad(processed_images, pad_size=pad_size)

        return BatchFeature(data={"pixel_values": processed_images}, tensor_type=return_tensors)

    def to_dict(self) -> dict[str, Any]:
        processor_dict = super().to_dict()
        # Remove the "Pil" suffix from the image processor type
        if processor_dict.get("image_processor_type", "").endswith("Pil"):
            processor_dict["image_processor_type"] = processor_dict["image_processor_type"][:-3]
        return processor_dict


# Backward-compatible alias: allow referring to TorchvisionBackend as BaseImageProcessorFast
BaseImageProcessorFast = TorchvisionBackend
