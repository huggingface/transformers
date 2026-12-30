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

import unittest

import numpy as np

from transformers import SpatialLMFeatureExtractor, is_torch_available
from transformers.testing_utils import require_torch

from ...test_feature_extraction_common import FeatureExtractionSavingTestMixin


if is_torch_available():
    import torch


@require_torch
class SpatialLMFeatureExtractionTest(FeatureExtractionSavingTestMixin, unittest.TestCase):
    feature_extraction_class = SpatialLMFeatureExtractor
    feat_extract_dict = {"voxel_size": 0.5, "num_bins": 8}

    def setUp(self):
        self.feature_extractor = SpatialLMFeatureExtractor(**self.feat_extract_dict)

    def test_extraction(self):
        point_cloud = np.array(
            [
                [1.0, 2.0, 3.0, 0, 127.5, 255],
                [2.1, 2.0, 3.0, 255, 255, 255],
                [1.2, 2.3, 3.4, 255, 0, 0],  # same voxel as the first point
                [np.nan, 0.0, 0.0, 0, 0, 0],
            ]
        )
        features = self.feature_extractor(point_cloud)

        self.assertEqual(features["point_values"].dtype, torch.float32)
        np.testing.assert_array_equal(features["point_coordinates"], [[[0, 0, 0], [2, 0, 0]]])
        np.testing.assert_allclose(
            features["point_values"], [[[0, 0, 0, -1, 0, 1], [1.1, 0, 0, 1, 1, 1]]], rtol=1e-6, atol=1e-6
        )

    def test_points_outside_of_the_grid(self):
        point_cloud = np.zeros((3, 6))
        point_cloud[:, 0] = [0, 5, 100]
        with self.assertLogs("transformers.models.spatiallm.feature_extraction_spatiallm", level="WARNING"):
            features = self.feature_extractor(point_cloud)
        np.testing.assert_array_equal(features["point_coordinates"], [[[0, 0, 0], [7, 0, 0]]])

    def test_batch_is_padded(self):
        point_clouds = [np.random.rand(50, 6) * 4, torch.rand(10, 6) * 4]
        batched = self.feature_extractor(point_clouds)
        for idx, point_cloud in enumerate(point_clouds):
            single = self.feature_extractor(point_cloud)
            is_point = (batched["point_coordinates"][idx] != -1).all(axis=1)
            for name in self.feature_extractor.model_input_names:
                np.testing.assert_array_equal(batched[name][idx][is_point], single[name][0])

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "must have the shape"):
            self.feature_extractor(np.zeros((10, 3)))
        with self.assertRaisesRegex(ValueError, "does not have any point"):
            self.feature_extractor(np.full((10, 6), np.nan))
