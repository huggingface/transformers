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
Classes migrated to `UnittestCompatMixin` must behave like `unittest.TestCase` classes for:
- `@unittest.skip*` marks (used by the `@require_*` decorators), on the class or on a test method;
- the hooks `setUpClass`, `setUp`, `tearDown` and `tearDownClass`, including `super()` chains.

The tests don't depend on the test order (the CI shuffles them within a module).
"""

import unittest

from ..unittest_compat import UnittestCompatMixin


# Skip marks: every test in this section is expected to be reported as skipped (a failure or an error means the
# mark was ignored)


@unittest.skip("skipped by a class-level decorator")
class ClassLevelSkipTest(UnittestCompatMixin):
    @classmethod
    def setUpClass(cls):
        raise RuntimeError("`setUpClass` should not run for a class skipped by a class-level decorator")

    @classmethod
    def tearDownClass(cls):
        raise RuntimeError("`tearDownClass` should not run for a class skipped by a class-level decorator")

    def setUp(self):
        raise RuntimeError("`setUp` should not run for a class skipped by a class-level decorator")

    def test_skipped(self):
        self.fail("this test should have been skipped by the class-level decorator")


class SubclassOfClassLevelSkipTest(ClassLevelSkipTest):
    # Like `unittest.TestCase`: the class-level mark is inherited
    pass


class MethodLevelSkipTest(UnittestCompatMixin):
    def setUp(self):
        raise RuntimeError("`setUp` should not run for a test skipped by a method-level decorator")

    @unittest.skip("skipped by a method-level decorator")
    def test_skipped(self):
        self.fail("this test should have been skipped by the method-level decorator")


# Hooks: `setUpClass` / `setUp` must have run before each test, and the previous `tearDown` / `tearDownClass` after
# the previous test / class. Counting "setup calls - teardown calls" checks both whatever the order: it must be 1
# while a test runs (it would be 2 for the second test run in a class if `tearDown` were not called).


class _BaseWithHooks(UnittestCompatMixin):
    # Intermediate base class: the `super().setUpClass()` / `super().setUp()` / `super().tearDown()` /
    # `super().tearDownClass()` calls of `HooksTest` go through its hooks, which call `super()` again and end at the
    # bridge's no-op hooks.

    # Only a base class: `UnittestCompatMixin` makes its subclasses collected by pytest, so opt out here. Otherwise,
    # a test added to this class would also run for this class alone (not only through `HooksTest`).
    __test__ = False

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.base_class_hooks_balance = getattr(cls, "base_class_hooks_balance", 0) + 1

    @classmethod
    def tearDownClass(cls):
        cls.base_class_hooks_balance -= 1
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        type(self).base_hooks_balance = getattr(type(self), "base_hooks_balance", 0) + 1

    def tearDown(self):
        type(self).base_hooks_balance -= 1
        super().tearDown()


class HooksTest(_BaseWithHooks):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.class_hooks_balance = getattr(cls, "class_hooks_balance", 0) + 1

    @classmethod
    def tearDownClass(cls):
        cls.class_hooks_balance -= 1
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        type(self).hooks_balance = getattr(type(self), "hooks_balance", 0) + 1

    def tearDown(self):
        type(self).hooks_balance -= 1
        super().tearDown()

    def _check_hooks(self):
        self.assertEqual(getattr(self, "class_hooks_balance", 0), 1, "`setUpClass` was not called")
        self.assertEqual(getattr(self, "base_class_hooks_balance", 0), 1, "`setUpClass` of the base was not called")
        self.assertEqual(getattr(self, "hooks_balance", 0), 1, "`setUp` was not called")
        self.assertEqual(getattr(self, "base_hooks_balance", 0), 1, "`setUp` of the base was not called")

    def test_hooks_1(self):
        self._check_hooks()

    def test_hooks_2(self):
        self._check_hooks()


class NoHooksTest(UnittestCompatMixin):
    # A migrated class without any hook: the bridge's no-op ones are used
    def test_no_hooks(self):
        pass
