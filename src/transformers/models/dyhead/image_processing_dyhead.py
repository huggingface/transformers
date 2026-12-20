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
import torch
from torchvision.ops import batched_nms, clip_boxes_to_image

from ...image_processing_backends import TorchvisionBackend
from ...image_utils import SizeDict


class DyHeadImageProcessor(TorchvisionBackend):
    """Prepare RGB images at native resolution for the Caffe ResNet-50 checkpoint."""

    do_resize = False
    do_convert_rgb = True
    do_rescale = True
    rescale_factor = 1.0
    do_normalize = True
    image_mean = [103.530, 116.280, 123.675]
    image_std = [1.0, 1.0, 1.0]
    do_pad = True
    model_input_names = ["pixel_values"]

    def _preprocess(self, images, **kwargs):
        return super()._preprocess([image.flip(0) for image in images], **kwargs)

    def pad(self, images, pad_size=None, **kwargs):
        if pad_size is None:
            height = max(image.shape[-2] for image in images)
            width = max(image.shape[-1] for image in images)
            pad_size = SizeDict(height=((height + 127) // 128) * 128, width=((width + 127) // 128) * 128)
        return super().pad(images, pad_size=pad_size, **kwargs)

    def post_process_object_detection(self, outputs, threshold=0.05, target_sizes=None, iou_threshold=0.6, top_k=100):
        """Filter in native image coordinates. Pass one unpadded (height, width) pair per image."""
        if target_sizes is None or len(target_sizes) != outputs.logits.shape[0]:
            raise ValueError("Supply one original (height, width) pair per image.")
        results = []
        for logits, centerness, boxes, size in zip(
            outputs.logits, outputs.centerness, outputs.pred_boxes, target_sizes
        ):
            scores = logits.sigmoid() * centerness.sigmoid()[:, None]
            indices, labels = torch.where(scores > threshold)
            scores = scores[indices, labels]
            boxes = clip_boxes_to_image(boxes[indices], tuple(size))
            valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
            keep = batched_nms(boxes, scores, labels, iou_threshold)[:top_k]
            results.append({"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]})
        return results


__all__ = ["DyHeadImageProcessor"]
