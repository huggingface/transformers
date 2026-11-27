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

from transformers.utils import is_torchvision_available, is_vision_available

from ..molmo2 import test_image_processing_molmo2


if is_vision_available() and is_torchvision_available():
    from transformers import Molmo3ImageProcessor


class Molmo3ImageProcessingTest(test_image_processing_molmo2.Molmo2ImageProcessingTest):
    image_processing_class = Molmo3ImageProcessor if (is_vision_available() and is_torchvision_available()) else None

    def _assert_patchified_output(self, outputs, expected_num_images):
        super()._assert_patchified_output(outputs, expected_num_images)
        self.assertEqual(outputs.image_position_ids.shape, (*outputs.pixel_values.shape[:2], 3))
        self.assertEqual(sum(len(sample_layouts) for sample_layouts in outputs.image_layouts), expected_num_images)
