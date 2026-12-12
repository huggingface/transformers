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
"""
`@unittest.skip*` marks (used by the `@require_*` decorators) must be honored on classes migrated to
`UnittestCompatMixin`, as on `unittest.TestCase` classes. Every test below is expected to be reported as skipped: a
failure means the mark was ignored and the test ran.
"""

import unittest

from ..unittest_compat import UnittestCompatMixin


@unittest.skip("skipped by a class-level decorator")
class ClassLevelSkipTest(UnittestCompatMixin):
    def test_skipped(self):
        self.fail("this test should have been skipped by the class-level decorator")


class SubclassOfClassLevelSkipTest(ClassLevelSkipTest):
    # Like `unittest.TestCase`: the class-level mark is inherited
    pass


class MethodLevelSkipTest(UnittestCompatMixin):
    @unittest.skip("skipped by a method-level decorator")
    def test_skipped(self):
        self.fail("this test should have been skipped by the method-level decorator")
