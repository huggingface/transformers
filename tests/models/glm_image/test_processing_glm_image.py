# Copyright 2025 The HuggingFace Team. All rights reserved.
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

import unittest

from parameterized import parameterized

from transformers.testing_utils import require_torch, require_vision
from transformers.utils import is_vision_available

from ...test_processing_common import ProcessorTesterMixin


if is_vision_available():
    from transformers import GlmImageProcessor


@require_vision
@require_torch
class GlmImageProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = GlmImageProcessor
    # Tiny processor created with make_tiny_processor.py from "zai-org/GLM-Image"
    tiny_model_id = "hf-internal-testing/tiny-processor-glm_image"

    def prepare_images_inputs(
        self,
        batch_size: int | None = None,
        min_resolution: int | None = None,
        max_resolution: int | None = None,
        num_channels: int = 3,
        size_divisor: int | None = None,
        numpify: bool = False,
        torchify: bool = False,
        size: list[int] | None = None,
        nested: bool = False,
    ):
        """Override to create images with valid aspect ratio (< 4) for GLM-Image."""
        # GLM-Image requires aspect ratio < 4, so use square images
        return super().prepare_images_inputs(
            batch_size=batch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            num_channels=num_channels,
            size_divisor=size_divisor,
            numpify=numpify,
            torchify=torchify,
            size=[256, 256],
            nested=nested,
        )

    def test_processor_text_has_no_visual(self):
        # GLM-Image generates images and requires homogeneous source-image counts within a batch.
        processor = self.get_processor()
        images = self.prepare_images_inputs(batch_size=2, nested=True)
        text = self.prepare_text_inputs(batch_size=2, modalities=["image"])
        processor(images=images, text=text, padding=True, return_tensors="pt")

        images[0] = []
        text[0] = "lower newer"
        with self.assertRaisesRegex(ValueError, "all samples must have the same number of source images"):
            processor(images=images, text=text, padding=True, return_tensors="pt")

    @unittest.skip("tiny model has too little tokens and collapses everything to UNK which is not defined")
    def test_replacement_offsets(self):
        pass

    @parameterized.expand(
        [
            ("text",),
            ("images",),
            ("videos",),
            ("audio",),
        ]
    )
    @unittest.skip("Model changes input content as it is used by diffusers and thus is special")
    def test_subprocessor_defaults(self, modality):
        pass
