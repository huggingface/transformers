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

from transformers.models.gemma3n import Gemma3nProcessor
from transformers.testing_utils import (
    require_sentencepiece,
    require_torch,
    require_torchaudio,
    require_vision,
)

from ...test_processing_common import ProcessorTesterMixin


# TODO: omni-modal processor can't run tests from `ProcessorTesterMixin`
@require_torch
@require_torchaudio
@require_vision
@require_sentencepiece
class Gemma3nProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Gemma3nProcessor
    # Tiny processor created with make_tiny_processor.py from "hf-internal-testing/namespace-google-repo_name-gemma-3n-E4B-it"
    tiny_model_id = "hf-internal-testing/tiny-processor-gemma3n"

    @staticmethod
    def prepare_processor_dict():
        """Override this method to provide custom kwargs for processor initialization."""
        return {"audio_seq_length": 7, "image_seq_length": 5}

    def prepare_images_inputs(
        self,
        batch_size: int | None = None,
        min_resolution: int = 30,
        max_resolution: int = 400,
        num_channels: int = 3,
        size_divisor: int | None = None,
        equal_resolution: bool = True,
        numpify: bool = False,
        torchify: bool = False,
        nested: bool = True,
    ):
        """Create small inputs aligned to patch_size * merge_size (32)."""
        return super().prepare_images_inputs(
            batch_size=batch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            num_channels=num_channels,
            size_divisor=size_divisor,
            equal_resolution=equal_resolution,
            numpify=numpify,
            torchify=torchify,
            nested=True,
        )
