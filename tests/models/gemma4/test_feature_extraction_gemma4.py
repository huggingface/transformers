# Copyright 2026 HuggingFace Inc.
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

from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor


class Gemma4AudioFeatureExtractionTest(unittest.TestCase):
    def test_call_unbatched(self):
        feature_extractor = Gemma4AudioFeatureExtractor()
        rng = np.random.default_rng(0)
        np_audio = rng.standard_normal(800, dtype=np.float32)
        list_audio = np_audio.tolist()

        expected = feature_extractor([np_audio], return_tensors="np")

        out_np = feature_extractor(np_audio, return_tensors="np")
        np.testing.assert_allclose(out_np.input_features, expected.input_features)
        np.testing.assert_array_equal(out_np.input_features_mask, expected.input_features_mask)

        out_list = feature_extractor(list_audio, return_tensors="np")
        np.testing.assert_allclose(out_list.input_features, expected.input_features)
        np.testing.assert_array_equal(out_list.input_features_mask, expected.input_features_mask)
