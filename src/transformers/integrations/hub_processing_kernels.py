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
import inspect
from collections.abc import Callable
from functools import wraps
from types import ModuleType

from ..feature_extraction_utils import BatchFeature
from ..utils.import_utils import get_device_type, is_torch_available, is_vision_available


if is_torch_available():
    import torch

    from .hub_kernels import lazy_load_kernel

if is_vision_available():
    from ..image_utils import PILImageResampling

    KERNEL_INTERPOLATIONS = {PILImageResampling.BILINEAR: "bilinear", PILImageResampling.BICUBIC: "bicubic"}


_CV_UTILS_FUNCTIONS = ("resize_normalize", "resize_normalize_patchify", "connected_component_areas", "upsample_argmax")

_CV_UTILS: ModuleType | None = None


def _load_cv_utils_kernel() -> None:
    """Load `kernels-community/cv-utils` once into the `_CV_UTILS` module global, like `_load_finegrained_fp8_kernel`."""
    global _CV_UTILS
    if _CV_UTILS is not None:
        return
    kernel = lazy_load_kernel("cv-utils")
    if kernel is None:
        return
    missing = [name for name in _CV_UTILS_FUNCTIONS if not hasattr(kernel, name)]
    if missing:
        raise ImportError(f"The cv-utils kernel is missing required symbols: {', '.join(missing)}.")
    _CV_UTILS = kernel


if is_torch_available():
    _load_cv_utils_kernel = torch._dynamo.allow_in_graph(_load_cv_utils_kernel)


def load_cv_utils_kernel(device) -> ModuleType | None:
    """The `kernels-community/cv-utils` kernel for tensors on `device`, or `None` to keep the default path."""
    if get_device_type(device) not in ("cuda", "rocm"):
        return None
    _load_cv_utils_kernel()
    return _CV_UTILS


def kernel_can_resize(images, resample):
    """Whether one launch of the resize kernels can resize `images` with `resample`: uint8, one device, one channel count."""
    return (
        resample in KERNEL_INTERPOLATIONS
        and bool(images)
        and all(
            image.dtype == torch.uint8 and image.device == images[0].device and image.shape[-3] == images[0].shape[-3]
            for image in images
        )
    )


def use_processing_kernel(run_with_kernel: Callable, condition: Callable | None = None):
    """
    Decorate a processor method so that `use_kernels=True` first runs `run_with_kernel`.

    `run_with_kernel` receives the processor and the named arguments of the method. It returns the kernel result, or
    `None` to run the method as usual. `condition` receives the processor and returns whether it can use the kernel.
    """

    def decorator(method: Callable) -> Callable:
        parameters = list(inspect.signature(method).parameters.values())[1:]
        parameter_names = tuple(
            parameter.name for parameter in parameters if parameter.kind is not parameter.VAR_KEYWORD
        )
        parameter_defaults = {
            parameter.name: parameter.default for parameter in parameters if parameter.default is not parameter.empty
        }

        @wraps(method)
        def wrapper(self, *args, **kwargs):
            if self.use_kernels and (condition is None or condition(self)):
                named_arguments = {**parameter_defaults, **dict(zip(parameter_names, args)), **kwargs}
                output = run_with_kernel(self, **named_arguments)
                if output is not None:
                    return output
            return method(self, *args, **kwargs)

        return wrapper

    return decorator


def resize_normalize_with_kernel(
    processor,
    images,
    do_resize,
    size,
    resample,
    do_center_crop,
    crop_size,
    do_rescale,
    rescale_factor,
    do_normalize,
    image_mean,
    image_std,
    do_pad,
    return_tensors,
    **kwargs,
):
    """`pixel_values` of the default torchvision pipeline from one kernel call, `None` to fall back."""
    if not (do_resize and do_rescale and do_normalize and not do_pad and kernel_can_resize(images, resample)):
        return None
    kernel = load_cv_utils_kernel(images[0].device)
    if kernel is None:
        return None
    sizes = [processor._resize_output_size(image, size) for image in images]
    crop = None
    if do_center_crop:
        crop = (crop_size.height, crop_size.width)
        if any(crop[0] > height or crop[1] > width for height, width in sizes):
            return None
    pixel_values = kernel.resize_normalize(
        images,
        sizes,
        image_mean=image_mean,
        image_std=image_std,
        rescale_factor=rescale_factor,
        resample=KERNEL_INTERPOLATIONS[resample],
        crop_size=crop,
    )
    return BatchFeature(data={"pixel_values": pixel_values}, tensor_type=return_tensors)


def resize_normalize_patchify_images_with_kernel(
    processor,
    images,
    do_resize,
    size,
    resample,
    do_rescale,
    rescale_factor,
    do_normalize,
    image_mean,
    image_std,
    patch_size,
    temporal_patch_size,
    merge_size,
    return_tensors,
    **kwargs,
):
    """`pixel_values` and `image_grid_thw` of the Qwen2-VL image pipeline, from one kernel call for the batch."""
    if not (do_resize and do_rescale and do_normalize and kernel_can_resize(images, resample)):
        return None
    kernel = load_cv_utils_kernel(images[0].device)
    if kernel is None:
        return None
    target_sizes = [
        processor._resized_size(
            height=image.shape[-2], width=image.shape[-1], size=size, factor=patch_size * merge_size
        )
        for image in images
    ]
    pixel_values, image_grid_thw = kernel.resize_normalize_patchify(
        [image[None] for image in images],
        target_sizes,
        image_mean=image_mean,
        image_std=image_std,
        rescale_factor=rescale_factor,
        resample=KERNEL_INTERPOLATIONS[resample],
        patch_size=patch_size,
        block_size=getattr(processor, "patch_block_size", merge_size),
        temporal_patch_size=temporal_patch_size,
    )
    if not getattr(processor, "flatten_patches", True):
        pixel_values = pixel_values.view(-1, images[0].shape[0] * temporal_patch_size, patch_size, patch_size)
    return BatchFeature(
        data={"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}, tensor_type=return_tensors
    )


def resize_normalize_patchify_videos_with_kernel(
    processor,
    videos,
    do_resize,
    size,
    resample,
    do_rescale,
    rescale_factor,
    do_normalize,
    image_mean,
    image_std,
    patch_size,
    temporal_patch_size,
    merge_size,
    cap_pixels_per_frame,
    max_video_tokens,
    return_tensors,
    **kwargs,
):
    """`pixel_values_videos` and `video_grid_thw` of the Qwen2-VL video pipeline, from one kernel call for all frames."""
    if not (do_resize and do_rescale and do_normalize and kernel_can_resize(videos, resample)):
        return None
    kernel = load_cv_utils_kernel(videos[0].device)
    if kernel is None:
        return None
    target_sizes = [
        processor._resized_size(
            height=video.shape[-2],
            width=video.shape[-1],
            num_frames=video.shape[0],
            size=size,
            factor=patch_size * merge_size,
            temporal_factor=temporal_patch_size,
            cap_pixels_per_frame=cap_pixels_per_frame,
            max_video_tokens=max_video_tokens,
        )
        for video in videos
    ]
    pixel_values_videos, video_grid_thw = kernel.resize_normalize_patchify(
        videos,
        target_sizes,
        image_mean=image_mean,
        image_std=image_std,
        rescale_factor=rescale_factor,
        resample=KERNEL_INTERPOLATIONS[resample],
        patch_size=patch_size,
        block_size=getattr(processor, "patch_block_size", merge_size),
        temporal_patch_size=temporal_patch_size,
    )
    return BatchFeature(
        data={"pixel_values_videos": pixel_values_videos, "video_grid_thw": video_grid_thw}, tensor_type=return_tensors
    )


def upsample_argmax_with_kernel(processor, outputs, target_sizes, return_segmentation_scores):
    """Class maps of `outputs.logits` upsampled to `target_sizes`, without storing the upsampled logits."""
    if return_segmentation_scores or target_sizes is None:
        return None
    kernel = load_cv_utils_kernel(outputs.logits.device)
    if kernel is None:
        return None
    return kernel.upsample_argmax(outputs.logits, target_sizes)
