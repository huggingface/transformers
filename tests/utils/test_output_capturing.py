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

from transformers.testing_utils import require_torch


@require_torch
class CanRecordRegistryTest(unittest.TestCase):
    def test_str_keys_are_kept(self):
        from transformers.utils.output_capturing import _CanRecordRegistry

        r = _CanRecordRegistry()
        r["<class 'pkg.A'>"] = {"x": 1}
        r["<class 'pkg.B'>"] = {"y": 2}
        self.assertEqual(list(r), ["<class 'pkg.A'>", "<class 'pkg.B'>"])
        self.assertEqual(r.get("<class 'pkg.A'>"), {"x": 1})

    def test_class_keys_are_stored_by_name(self):
        from transformers.utils.output_capturing import _CanRecordRegistry

        class A:
            pass

        r = _CanRecordRegistry()
        r[A()] = {"x": 1}
        self.assertEqual(r.get(A()), {"x": 1})
        self.assertEqual(r.get("missing"), {})
