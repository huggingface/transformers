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
Temporary bridge for test classes migrated from `unittest.TestCase` to plain pytest classes.

A migrated test class replaces `unittest.TestCase` with `UnittestCompatMixin` in its bases. The shared test code
(`ModelTesterMixin`, `GenerationTesterMixin`, testers, ...) keeps working unchanged for both migrated and not yet
migrated classes. Once no test class inherits from `unittest.TestCase` anymore, the shared code can be converted to
plain pytest (`assert`, `pytest.skip`, `setup_method`, ...) and this module removed.
"""

import unittest

import pytest


# Only used to provide the `unittest.TestCase` assertion methods (same failure messages, and still patched by
# `patch_testing_methods_to_collect_info` in `testing_utils.py`). It is never run as a test.
_test_case = unittest.TestCase()

_DELEGATED_PREFIXES = ("assert", "fail", "skipTest", "subTest")

# All the `unittest.TestCase` attribute names, to detect the ones not provided by `UnittestCompatMixin`
_UNITTEST_TESTCASE_ATTRS = frozenset(dir(unittest.TestCase))


class UnittestCompatMixin:
    # Like `unittest.TestCase`, the bridge calls the unittest hooks `setUpClass`, `setUp`, `tearDown` and
    # `tearDownClass` from pytest's hooks `setup_class`, `setup_method`, `teardown_method` and `teardown_class`.
    # Migrated classes must keep using the unittest hooks: a pytest hook defined in a migrated class would replace the
    # bridge's one (if really needed, call the bridge's one with `super()`).

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Collect the migrated classes even if their names don't match pytest's `python_classes` (default: `Test*`),
        # e.g. `LlamaModelTest`. pytest collects any class with `__test__ = True`. It is set on the subclasses only,
        # so that `UnittestCompatMixin` itself is not collected from the test files importing it.
        if "__test__" not in cls.__dict__:
            cls.__test__ = True

    @classmethod
    def setup_class(cls):
        # Like `unittest`, a class marked by `@unittest.skip*` (e.g. `@require_torch_accelerator` on the class, or on
        # one of its base classes: the mark is inherited) is skipped as a whole: all its tests are reported as skipped
        # and `setUpClass` doesn't run.
        if getattr(cls, "__unittest_skip__", False):
            pytest.skip(getattr(cls, "__unittest_skip_why__", ""))
        cls.setUpClass()

    @classmethod
    def teardown_class(cls):
        cls.tearDownClass()

    def setup_method(self, method):
        # Like `unittest.TestCase`, skip before running the test if it is marked by `@unittest.skip*` (e.g.
        # `@require_torch_accelerator`). pytest only does it for `unittest.TestCase` classes. Otherwise, a decorator
        # wrapping a skipped test (e.g. `@run_test_using_subprocess`) would still run it and report it as passed.
        # (A class-level mark is handled by `setup_class`, which pytest calls before.)
        if getattr(method, "__unittest_skip__", False):
            pytest.skip(getattr(method, "__unittest_skip_why__", ""))
        # `unittest.TestCase` attributes/hooks still used by the shared test code
        self._testMethodName = method.__name__
        self.setUp()

    def teardown_method(self, method):
        self.tearDown()

    # No-op defaults, like `unittest.TestCase`: called when a migrated class doesn't define them, and the end of
    # `super().setUp()` / `super().setUpClass()` / ... chains.
    @classmethod
    def setUpClass(cls):
        pass

    @classmethod
    def tearDownClass(cls):
        pass

    def setUp(self):
        pass

    def tearDown(self):
        pass

    def __getattr__(self, name):
        # Only called for attributes not found the usual way: `self.assertEqual`, `self.skipTest`, `self.subTest`, ...
        # (`unittest.SkipTest` raised by `skipTest` is reported as a skip by pytest)
        # Note: `subTest` stops at the first failing sub-case instead of running all of them and reporting each
        # failure, as `_test_case` is not run by a `unittest` runner (`_test_case._outcome` is `None`). For now, this
        # is the same as for `unittest.TestCase` classes, as we use pytest < 9 without the `pytest-subtests` plugin.
        # With pytest >= 9 (or the plugin), `unittest.TestCase` classes would report each failing sub-case, but this
        # bridge still won't. This is fine: like the other `unittest` APIs, `self.subTest` will be migrated to
        # pytest's `subtests` fixture, progressively along with the rest of the shared test code.
        if name.startswith(_DELEGATED_PREFIXES):
            return getattr(_test_case, name)
        if name in _UNITTEST_TESTCASE_ATTRS:
            raise AttributeError(
                f"{type(self).__name__}.{name}: unittest-only API not provided by `UnittestCompatMixin` (see "
                "`tests/unittest_compat.py`); migrate the caller to plain pytest or extend the bridge."
            )
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
