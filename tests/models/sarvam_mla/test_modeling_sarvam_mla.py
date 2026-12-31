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
"""Testing suite for the SarvamMLA configuration."""

import unittest

from transformers import AutoConfig, SarvamMLAConfig


class SarvamMLAConfigTest(unittest.TestCase):
    def test_default_config(self):
        config = SarvamMLAConfig()
        self.assertIsNotNone(config.rope_parameters)
        self.assertIsInstance(AutoConfig.for_model("sarvam_mla"), SarvamMLAConfig)

    def test_deepseek_yarn_rope_type_is_converted(self):
        config = SarvamMLAConfig(rope_parameters={"rope_type": "deepseek_yarn", "factor": 2.0, "rope_theta": 10000.0})
        self.assertEqual(config.rope_parameters["rope_type"], "yarn")
