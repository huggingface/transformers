# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

from transformers import LlavaOnevision2Processor
from transformers.testing_utils import require_torch, require_torchvision, require_vision

from ...test_processing_common import ProcessorTesterMixin


@require_torch
@require_torchvision
@require_vision
class LlavaOnevision2ProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = LlavaOnevision2Processor
    model_id = "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct"
    videos_text_kwargs_max_length = 256
    videos_unstructured_max_length = 256

    @property
    def video_sampling_expectations(self):
        patches_per_frame = 18 * 22
        return [
            {"num_frames": 3, "fps": None, "expected_dim": 0, "output_length": 3 * patches_per_frame},
            {"num_frames": None, "fps": 10, "expected_dim": 0, "output_length": 3 * patches_per_frame},
            {"do_sample_frames": False, "fps": 10, "expected_dim": 0, "output_length": 11 * patches_per_frame},
            {"do_sample_frames": False, "expected_dim": 0, "output_length": 11 * patches_per_frame},
            {"expected_dim": 0, "output_length": 8 * patches_per_frame},
        ]
