# Copyright 2021 The HuggingFace Inc. team.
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
Welcome to tests_fetcher V2.

This util is designed to fetch tests to run on a PR so that only the tests impacted by the modifications are run, and
when too many models are being impacted, only run the tests of a subset of core models. It works like this.

Stage 1: Identify the modified files. For jobs that run on the main branch, it's just the diff with the last commit.
On a PR, this takes all the files from the branching point to the current commit (so all modifications in a PR, not
just the last commit) but excludes modifications that are on docstrings or comments only.

Stage 2: Extract the tests to run. This is done by looking at the imports in each module and test file: if module A
imports module B, then changing module B impacts module A, so the tests using module A should be run. We thus get the
dependencies of each model and then recursively builds the 'reverse' map of dependencies to get all modules and tests
impacted by a given file. We then only keep the tests (and only the core models tests if there are too many modules).

Caveats:
  - This module only filters tests by files (not individual tests) so it's better to have tests for different things
    in different files.
  - This module assumes inits are just importing things, not really building objects, so it's better to structure
    them this way and move objects building in separate submodules.

Usage:

Base use to fetch the tests in a pull request

```bash
python utils/tests_fetcher.py
```

Base use to fetch the tests on a the main branch (with diff from the last commit):

```bash
python utils/tests_fetcher.py --diff_with_last_commit
```
"""

import argparse
import ast
import collections
import glob
import json
import os
import re
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from git import Repo

from transformers.models.auto.configuration_auto import CONFIG_MAPPING, model_type_to_module_name


# List here the models not to be filtered by `filter_tests`.


PATH_TO_REPO = Path(__file__).parent.parent.resolve()
PATH_TO_TRANSFORMERS = PATH_TO_REPO / "src/transformers"
PATH_TO_TESTS = PATH_TO_REPO / "tests"

# The value is just a heuristic to determine if we `guess` all models are impacted.
NUM_MODELS_TO_TRIGGER_FULL_CI = 15

# A list of very important files that should trigger all tests if modified (because they can have impact almost anywhere
# in the library)
CORE_FILES = (
    "setup.py",
    ".circleci/create_circleci_config.py",
    "src/transformers/modeling_utils.py",
    "src/transformers/core_model_loading.py",
    "src/transformers/cache_utils.py",
    "src/transformers/generation/utils.py",
    "src/transformers/utils/output_capturing.py",
)


@contextmanager
def checkout_commit(repo: Repo, commit_id: str):
    """
    Context manager that checks out a given commit when entered, but gets back to the reference it was at on exit.

    Args:
        repo (`git.Repo`): A git repository (for instance the Transformers repo).
        commit_id (`str`): The commit reference to checkout inside the context manager.
    """
    current_head = repo.head.commit if repo.head.is_detached else repo.head.ref

    try:
        repo.git.checkout(commit_id)
        yield

    finally:
        repo.git.checkout(current_head)


def clean_code(content: str) -> str:
    """
    Remove docstrings, empty line or comments from some code (used to detect if a diff is real or only concern
    comments or docstings).

    Args:
        content (`str`): The code to clean

    Returns:
        `str`: The cleaned code.
    """
    # We need to deactivate autoformatting here to write escaped triple quotes (we cannot use real triple quotes or
    # this would mess up the result if this function applied to this particular file).
    # fmt: off
    # Remove docstrings by splitting on triple " then triple ':
    splits = content.split('\"\"\"')
    content = "".join(splits[::2])
    splits = content.split("\'\'\'")
    # fmt: on
    content = "".join(splits[::2])

    # Remove empty lines and comments
    lines_to_keep = []
    for line in content.split("\n"):
        # remove anything that is after a # sign.
        line = re.sub("#.*$", "", line)
        # remove white lines
        if len(line) != 0 and not line.isspace():
            lines_to_keep.append(line)
    return "\n".join(lines_to_keep)


def keep_doc_examples_only(content: str) -> str:
    """
    Remove everything from the code content except the doc examples (used to determined if a diff should trigger doc
    tests or not).

    Args:
        content (`str`): The code to clean

    Returns:
        `str`: The cleaned code.
    """
    # Keep doc examples only by splitting on triple "`"
    splits = content.split("```")
    # Add leading and trailing "```" so the navigation is easier when compared to the original input `content`
    content = "```" + "```".join(splits[1::2]) + "```"

    # Remove empty lines and comments
    lines_to_keep = []
    for line in content.split("\n"):
        # remove anything that is after a # sign.
        line = re.sub("#.*$", "", line)
        # remove white lines
        if len(line) != 0 and not line.isspace():
            lines_to_keep.append(line)
    return "\n".join(lines_to_keep)


def get_all_tests() -> list[str]:
    """
    Walks the `tests` folder to return a list of files/subfolders. This is used to split the tests to run when using
    parallelism. The split is:

    - folders under `tests`: (`tokenization`, `pipelines`, etc) except the subfolder `models` is excluded.
    - folders under `tests/models`: `bert`, `gpt2`, etc.
    - test files under `tests`: `test_modeling_common.py`, `test_tokenization_common.py`, etc.
    """

    # test folders/files directly under `tests` folder
    tests = os.listdir(PATH_TO_TESTS)
    tests = [f"tests/{f}" for f in tests if "__pycache__" not in f]
    tests = sorted([f for f in tests if (PATH_TO_REPO / f).is_dir() or f.startswith("tests/test_")])

    # model specific test folders
    model_test_folders = os.listdir(PATH_TO_TESTS / "models")
    model_test_folders = [f"tests/models/{f}" for f in model_test_folders if "__pycache__" not in f]
    model_test_folders = sorted([f for f in model_test_folders if (PATH_TO_REPO / f).is_dir()])

    tests.remove("tests/models")
    # Sagemaker tests are not meant to be run on the CI.
    if "tests/sagemaker" in tests:
        tests.remove("tests/sagemaker")
    tests = model_test_folders + tests

    return tests


def diff_is_docstring_only(repo: Repo, branching_point: str, filename: str) -> bool:
    """
    Check if the diff is only in docstrings (or comments and whitespace) in a filename.

    Args:
        repo (`git.Repo`): A git repository (for instance the Transformers repo).
        branching_point (`str`): The commit reference of where to compare for the diff.
        filename (`str`): The filename where we want to know if the diff isonly in docstrings/comments.

    Returns:
        `bool`: Whether the diff is docstring/comments only or not.
    """
    folder = Path(repo.working_dir)
    with checkout_commit(repo, branching_point):
        with open(folder / filename, "r", encoding="utf-8") as f:
            old_content = f.read()

    with open(folder / filename, "r", encoding="utf-8") as f:
        new_content = f.read()

    old_content_clean = clean_code(old_content)
    new_content_clean = clean_code(new_content)

    return old_content_clean == new_content_clean


def diff_contains_doc_examples(repo: Repo, branching_point: str, filename: str) -> bool:
    """
    Check if the diff is only in code examples of the doc in a filename.

    Args:
        repo (`git.Repo`): A git repository (for instance the Transformers repo).
        branching_point (`str`): The commit reference of where to compare for the diff.
        filename (`str`): The filename where we want to know if the diff is only in codes examples.

    Returns:
        `bool`: Whether the diff is only in code examples of the doc or not.
    """
    folder = Path(repo.working_dir)
    with checkout_commit(repo, branching_point):
        with open(folder / filename, "r", encoding="utf-8") as f:
            old_content = f.read()

    with open(folder / filename, "r", encoding="utf-8") as f:
        new_content = f.read()

    old_content_clean = keep_doc_examples_only(old_content)
    new_content_clean = keep_doc_examples_only(new_content)

    return old_content_clean != new_content_clean


def get_impacted_files_from_tiny_model_summary(diff_with_last_commit: bool = False) -> list[str]:
    """
    Return a list of python modeling files that are impacted by the changes of `tiny_model_summary.json` in between:

    - the current head and the main branch if `diff_with_last_commit=False` (default)
    - the current head and its parent commit otherwise.

    Returns:
        `List[str]`: The list of Python modeling files that are impacted by the changes of `tiny_model_summary.json`.
    """
    repo = Repo(PATH_TO_REPO)

    folder = Path(repo.working_dir)

    if not diff_with_last_commit:
        print(f"main is at {repo.refs.main.commit}")
        print(f"Current head is at {repo.head.commit}")

        commits = repo.merge_base(repo.refs.main, repo.head)
        for commit in commits:
            print(f"Branching commit: {commit}")
    else:
        print(f"main is at {repo.head.commit}")
        commits = repo.head.commit.parents
        for commit in commits:
            print(f"Parent commit: {commit}")

    if not os.path.isfile(folder / "tests/utils/tiny_model_summary.json"):
        return []

    files = set()
    for commit in commits:
        with checkout_commit(repo, commit):
            with open(folder / "tests/utils/tiny_model_summary.json", "r", encoding="utf-8") as f:
                old_content = f.read()

        with open(folder / "tests/utils/tiny_model_summary.json", "r", encoding="utf-8") as f:
            new_content = f.read()

        # get the content as json object
        old_content = json.loads(old_content)
        new_content = json.loads(new_content)

        old_keys = set(old_content.keys())
        new_keys = set(new_content.keys())

        # get the difference
        keys_with_diff = old_keys.symmetric_difference(new_keys)
        common_keys = old_keys.intersection(new_keys)
        # if both have the same key, check its content
        for key in common_keys:
            if old_content[key] != new_content[key]:
                keys_with_diff.add(key)

        # get the model classes
        impacted_model_classes = []
        for key in keys_with_diff:
            if key in new_keys:
                impacted_model_classes.extend(new_content[key]["model_classes"])

        # Add imports via `define_import_structure` after the #35167 as we remove explicit import in `__init__.py`
        from transformers.utils.import_utils import define_import_structure

        reversed_structure = {}
        new_imported_modules_from_import_structure = define_import_structure("src/transformers/__init__.py")
        for mapping in new_imported_modules_from_import_structure.values():
            for _module, _imports in mapping.items():
                for _import in _imports:
                    reversed_structure[_import] = _module

        # Get the corresponding modeling file path
        for model_class in impacted_model_classes:
            module = reversed_structure[model_class]
            fn = f"modeling_{module.split('.')[-1]}.py"
            files.add(f"src.transformers.{module}.{fn}".replace(".", "/").replace("/py", ".py"))

    return sorted(files)


def get_diff(repo: Repo, base_commit: str, commits: list[str]) -> list[str]:
    """
    Get the diff between a base commit and one or several commits.

    Args:
        repo (`git.Repo`):
            A git repository (for instance the Transformers repo).
        base_commit (`str`):
            The commit reference of where to compare for the diff. This is the current commit, not the branching point!
        commits (`List[str]`):
            The list of commits with which to compare the repo at `base_commit` (so the branching point).

    Returns:
        `List[str]`: The list of Python files with a diff (files added, renamed or deleted are always returned, files
        modified are returned if the diff in the file is not only in docstrings or comments, see
        `diff_is_docstring_only`).
    """
    print("\n### DIFF ###\n")
    code_diff = []
    for commit in commits:
        for diff_obj in commit.diff(base_commit):
            # We always add new python files
            if diff_obj.change_type == "A" and diff_obj.b_path.endswith(".py"):
                code_diff.append(diff_obj.b_path)
            # We check that deleted python files won't break corresponding tests.
            elif diff_obj.change_type == "D" and diff_obj.a_path.endswith(".py"):
                code_diff.append(diff_obj.a_path)
            # Now for modified files
            elif diff_obj.change_type in ["M", "R"] and diff_obj.b_path.endswith(".py"):
                # In case of renames, we'll look at the tests using both the old and new name.
                if diff_obj.a_path != diff_obj.b_path:
                    code_diff.extend([diff_obj.a_path, diff_obj.b_path])
                elif not diff_is_docstring_only(repo, commit, diff_obj.a_path):
                    code_diff.append(diff_obj.a_path)

    return code_diff


def get_modified_python_files(diff_with_last_commit: bool = False) -> list[str]:
    """
    Return a list of python files that have been modified between:

    - the current head and the main branch if `diff_with_last_commit=False` (default)
    - the current head and its parent commit otherwise.

    Returns:
        `List[str]`: The list of Python files with a diff (files added, renamed or deleted are always returned, files
        modified are returned if the diff in the file is not only in docstrings or comments, see
        `diff_is_docstring_only`).
    """
    repo = Repo(PATH_TO_REPO)

    if not diff_with_last_commit:
        print(f"main is at {repo.refs.main.commit}")
        print(f"Current head is at {repo.head.commit}")

        branching_commits = repo.merge_base(repo.refs.main, repo.head)
        for commit in branching_commits:
            print(f"Branching commit: {commit}")
        return get_diff(repo, repo.head.commit, branching_commits)
    else:
        print(f"main is at {repo.head.commit}")
        parent_commits = repo.head.commit.parents
        for commit in parent_commits:
            print(f"Parent commit: {commit}")
        return get_diff(repo, repo.head.commit, parent_commits)


def get_diff_for_doctesting(repo: Repo, base_commit: str, commits: list[str]) -> list[str]:
    """
    Get the diff in doc examples between a base commit and one or several commits.

    Args:
        repo (`git.Repo`):
            A git repository (for instance the Transformers repo).
        base_commit (`str`):
            The commit reference of where to compare for the diff. This is the current commit, not the branching point!
        commits (`List[str]`):
            The list of commits with which to compare the repo at `base_commit` (so the branching point).

    Returns:
        `List[str]`: The list of Python and Markdown files with a diff (files added or renamed are always returned, files
        modified are returned if the diff in the file is only in doctest examples).
    """
    print("\n### DIFF ###\n")
    code_diff = []
    for commit in commits:
        for diff_obj in commit.diff(base_commit):
            # We only consider Python files and doc files.
            if not diff_obj.b_path.endswith(".py") and not diff_obj.b_path.endswith(".md"):
                continue
            # We always add new python/md files
            if diff_obj.change_type == "A":
                code_diff.append(diff_obj.b_path)
            # Now for modified files
            elif diff_obj.change_type in ["M", "R"]:
                # In case of renames, we'll look at the tests using both the old and new name.
                if diff_obj.a_path != diff_obj.b_path:
                    code_diff.extend([diff_obj.a_path, diff_obj.b_path])
                else:
                    # Otherwise, we check modifications contain some doc example(s).
                    if diff_contains_doc_examples(repo, commit, diff_obj.b_path):
                        code_diff.append(diff_obj.a_path)
                    else:
                        print(f"Ignoring diff in {diff_obj.b_path} as it doesn't contain any doc example.")

    return code_diff


def get_all_doctest_files() -> list[str]:
    """
    Return the complete list of python and Markdown files on which we run doctest.

    At this moment, we restrict this to only take files from `src/` or `docs/source/en/` that are not in `utils/not_doctested.txt`.

    Returns:
        `List[str]`: The complete list of Python and Markdown files on which we run doctest.
    """
    py_files = [x.relative_to(PATH_TO_REPO).as_posix() for x in PATH_TO_REPO.glob("**/*.py")]
    md_files = [x.relative_to(PATH_TO_REPO).as_posix() for x in PATH_TO_REPO.glob("**/*.md")]

    test_files_to_run = py_files + md_files
    # don't run doctest for files in `src/transformers/models/deprecated`
    test_files_to_run = [x for x in test_files_to_run if "models/deprecated" not in x]

    # only include files in `src` or `docs/source/en/`
    test_files_to_run = [x for x in test_files_to_run if x.startswith(("src/", "docs/source/en/"))]
    # not include init files
    test_files_to_run = [x for x in test_files_to_run if not x.endswith(("__init__.py",))]

    # These are files not doctested yet.
    with open("utils/not_doctested.txt", encoding="utf-8") as fp:
        not_doctested = {x.split(" ")[0] for x in fp.read().strip().split("\n")}

    # So far we don't have 100% coverage for doctest. This line will be removed once we achieve 100%.
    test_files_to_run = [x for x in test_files_to_run if x not in not_doctested]

    return sorted(test_files_to_run)


def get_new_doctest_files(repo, base_commit, branching_commit) -> list[str]:
    """
    Get the list of files that were removed from "utils/not_doctested.txt", between `base_commit` and
    `branching_commit`.

    Returns:
        `List[str]`: List of files that were removed from "utils/not_doctested.txt".
    """
    for diff_obj in branching_commit.diff(base_commit):
        # Ignores all but the "utils/not_doctested.txt" file.
        if diff_obj.a_path != "utils/not_doctested.txt":
            continue
        # Loads the two versions
        folder = Path(repo.working_dir)
        with checkout_commit(repo, branching_commit):
            with open(folder / "utils/not_doctested.txt", "r", encoding="utf-8") as f:
                old_content = f.read()
        with open(folder / "utils/not_doctested.txt", "r", encoding="utf-8") as f:
            new_content = f.read()
        # Compute the removed lines and return them
        removed_content = {x.split(" ")[0] for x in old_content.split("\n")} - {
            x.split(" ")[0] for x in new_content.split("\n")
        }
        return sorted(removed_content)
    return []


def get_doctest_files(diff_with_last_commit: bool = False) -> list[str]:
    """
    Return a list of python and Markdown files where doc example have been modified between:

    - the current head and the main branch if `diff_with_last_commit=False` (default)
    - the current head and its parent commit otherwise.

    Returns:
        `List[str]`: The list of Python and Markdown files with a diff (files added or renamed are always returned, files
        modified are returned if the diff in the file is only in doctest examples).
    """
    repo = Repo(PATH_TO_REPO)

    test_files_to_run = []  # noqa
    if not diff_with_last_commit:
        print(f"main is at {repo.refs.main.commit}")
        print(f"Current head is at {repo.head.commit}")

        branching_commits = repo.merge_base(repo.refs.main, repo.head)
        for commit in branching_commits:
            print(f"Branching commit: {commit}")
        test_files_to_run = get_diff_for_doctesting(repo, repo.head.commit, branching_commits)
    else:
        print(f"main is at {repo.head.commit}")
        parent_commits = repo.head.commit.parents
        for commit in parent_commits:
            print(f"Parent commit: {commit}")
        test_files_to_run = get_diff_for_doctesting(repo, repo.head.commit, parent_commits)

    all_test_files_to_run = get_all_doctest_files()

    # Add to the test files to run any removed entry from "utils/not_doctested.txt".
    new_test_files = get_new_doctest_files(repo, repo.head.commit, repo.refs.main.commit)
    test_files_to_run = list(set(test_files_to_run + new_test_files))

    # Do not run slow doctest tests on CircleCI
    with open("utils/slow_documentation_tests.txt", encoding="utf-8") as fp:
        slow_documentation_tests = set(fp.read().strip().split("\n"))
    test_files_to_run = [
        x for x in test_files_to_run if x in all_test_files_to_run and x not in slow_documentation_tests
    ]

    # Make sure we did not end up with a test file that was removed
    test_files_to_run = [f for f in test_files_to_run if (PATH_TO_REPO / f).exists()]

    return sorted(test_files_to_run)


# (:?^|\n) -> Non-catching group for the beginning of the doc or a new line.
# \s*from\s+(\.+\S+)\s+import\s+([^\n]+) -> Line only contains from .xxx import yyy and we catch .xxx and yyy
# (?=\n) -> Look-ahead to a new line. We can't just put \n here or using find_all on this re will only catch every
#           other import.
_re_single_line_relative_imports = re.compile(r"(?:^|\n)\s*from\s+(\.+\S+)\s+import\s+([^\n]+)(?=\n)")
# (:?^|\n) -> Non-catching group for the beginning of the doc or a new line.
# \s*from\s+(\.+\S+)\s+import\s+\(([^\)]+)\) -> Line continues with from .xxx import (yyy) and we catch .xxx and yyy
# yyy will take multiple lines otherwise there wouldn't be parenthesis.
_re_multi_line_relative_imports = re.compile(r"(?:^|\n)\s*from\s+(\.+\S+)\s+import\s+\(([^\)]+)\)")
# (:?^|\n) -> Non-catching group for the beginning of the doc or a new line.
# \s*from\s+transformers(\S*)\s+import\s+([^\n]+) -> Line only contains from transformers.xxx import yyy and we catch
#           .xxx and yyy
# (?=\n) -> Look-ahead to a new line. We can't just put \n here or using find_all on this re will only catch every
#           other import.
_re_single_line_direct_imports = re.compile(r"(?:^|\n)\s*from\s+transformers(\S*)\s+import\s+([^\n]+)(?=\n)")
# (:?^|\n) -> Non-catching group for the beginning of the doc or a new line.
# \s*from\s+transformers(\S*)\s+import\s+\(([^\)]+)\) -> Line continues with from transformers.xxx import (yyy) and we
# catch .xxx and yyy. yyy will take multiple lines otherwise there wouldn't be parenthesis.
_re_multi_line_direct_imports = re.compile(r"(?:^|\n)\s*from\s+transformers(\S*)\s+import\s+\(([^\)]+)\)")


def _iter_descendants(config, seen: set[str]):
    """Yield the model_type of every sub-config under `config`, at any depth, each once."""
    specs = getattr(config, "sub_configs_defaults", None) or {}
    for spec in specs.values():
        model_type = getattr(spec, "model_type", None)
        if not model_type or model_type in seen:
            continue
        seen.add(model_type)
        yield model_type
        yield from _iter_descendants(spec, seen)


@cache
def _get_backbone_map() -> dict[str, frozenset[str]]:
    """
    {composite_model_dir: {backbone_model_dir, ...}} built from `sub_configs_defaults[...].model_type`,
    following nesting at any depth (`a` -> `b` -> `c` gives `a: {b, c}`).
    Cached: the config imports are the expensive part, so do them at most once per process.
    """
    mapping = {}
    for model_type in CONFIG_MAPPING:
        parent = model_type_to_module_name(model_type)
        config_cls = CONFIG_MAPPING[model_type]  # imports only this config module
        children = {
            model_type_to_module_name(descendant) for descendant in _iter_descendants(config_cls, {model_type})
        }
        children.discard(parent)
        if children:
            mapping[parent] = frozenset(children)
    return mapping


def existing_backbone_files(model: str) -> list[str]:
    # processors aren't used as backbones
    paths = (PATH_TO_TRANSFORMERS / "models" / model / f"{kind}_{model}.py" for kind in ("configuration", "modeling"))
    return [path.as_posix() for path in paths if (PATH_TO_REPO / path).is_file()]


def create_backbone_edges() -> list[tuple[str, str]]:
    return [
        (dep, target)
        for parent, children in _get_backbone_map().items()
        for target in existing_backbone_files(parent)
        for child in children
        for dep in existing_backbone_files(child)
    ]


# Auto mapping table -> prefix of the test file to select. If model type `M` is mapped to class `C` in one of these
# tables, changing the file defining `C` selects `<prefix>_<M>.py` and `test_processing_<M>.py`.
# E.g. `("lfm3_vl", {"torchvision": "Qwen3VLVideoProcessor"})` in VIDEO_PROCESSOR_MAPPING_NAMES: changing
# `video_processing_qwen3_vl.py` selects `test_video_processing_lfm3_vl.py` and `test_processing_lfm3_vl.py`.
_AUTO_MAPPING_TEST_PREFIXES = {
    "IMAGE_PROCESSOR_MAPPING_NAMES": "test_image_processing",
    "VIDEO_PROCESSOR_MAPPING_NAMES": "test_video_processing",
    "FEATURE_EXTRACTOR_MAPPING_NAMES": "test_feature_extraction",
    "TOKENIZER_MAPPING_NAMES": "test_tokenization",
    "PROCESSOR_MAPPING_NAMES": "test_processing",
}
# Files scanned for `class X` definitions, to find the file defining each class named in the auto mapping tables.
_PREPROCESSOR_SOURCE_GLOBS = (
    "image_processing*.py",
    "video_processing*.py",
    "feature_extraction*.py",
    "audio_processing*.py",
    "tokenization*.py",
    "processing*.py",
)
_re_class_def = re.compile(r"^class (\w+)\b", flags=re.MULTILINE)


def get_auto_mapping_entries() -> list[tuple[str, str, str]]:
    """
    Read the auto mapping tables of `models/auto` statically. Each table (e.g. `VIDEO_PROCESSOR_MAPPING_NAMES`) has
    generated entries in `auto_mappings.py`, plus hand-written entries in a `MISSING_*` table (e.g.
    `MISSING_VIDEO_PROCESSOR_MAPPING_NAMES` in `video_processing_auto.py`) that is merged into it at import time. Both
    are read. Reading the source keeps the result independent of which optional backends (torchvision, tokenizers...)
    are installed.

    Each class name in a table entry gives one `(test_prefix, model_type, class_name)`. For example,
    `("lfm3_vl", {"torchvision": "Qwen3VLVideoProcessor"})` in `VIDEO_PROCESSOR_MAPPING_NAMES` gives
    `("test_video_processing", "lfm3_vl", "Qwen3VLVideoProcessor")`: model type `lfm3_vl` uses
    `Qwen3VLVideoProcessor`, and `test_video_processing` is the prefix of the test file of that table (see
    `_AUTO_MAPPING_TEST_PREFIXES`).

    Returns:
        `List[Tuple[str, str, str]]`: A list of `(test_prefix, model_type, class_name)`.
    """
    entries = []
    for auto_file in sorted((PATH_TO_TRANSFORMERS / "models" / "auto").glob("*.py")):
        tree = ast.parse(auto_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                continue
            table = node.targets[0].id.removeprefix("MISSING_")
            if table not in _AUTO_MAPPING_TEST_PREFIXES:
                continue
            for item in ast.walk(node.value):
                if not isinstance(item, ast.Tuple) or len(item.elts) != 2:
                    continue
                key, value = item.elts
                if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                    continue
                # values are a class name, a `{backend: class name}` dict or a `"Name" if is_xxx_available() else None`
                class_nodes = value.values if isinstance(value, ast.Dict) else [value]
                for class_node in class_nodes:
                    for sub in ast.walk(class_node):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            entries.append((_AUTO_MAPPING_TEST_PREFIXES[table], key.value, sub.value))
    return entries


def create_auto_mapping_preprocessor_edges() -> list[tuple[str, str]]:
    """
    A model type `M` can use the class `C` of another model only through the auto mapping tables, with no import the
    fetcher could follow. Create the edges `(file defining C, test file of M)` for these cases.

    For example, `("lfm3_vl", {"torchvision": "Qwen3VLVideoProcessor"})` in `VIDEO_PROCESSOR_MAPPING_NAMES` gives
    the edges:
    - `(src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py, tests/models/lfm3_vl/test_processing_lfm3_vl.py)`
    - `(src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py, tests/models/lfm3_vl/test_video_processing_lfm3_vl.py)`
      (only if that test file exists, which isn't the case for lfm3_vl)

    The file defining `C` is found by scanning the files matching `_PREPROCESSOR_SOURCE_GLOBS` for `class C`. If that
    file is in `M`'s own folder, no edge is added: the file-name rule in `create_reverse_dependency_map` already
    covers it.

    Returns:
        `List[Tuple[str, str]]`: A list of `(source_file, test_file)`.
    """
    class_to_files = collections.defaultdict(list)
    for model_dir in (PATH_TO_TRANSFORMERS / "models").iterdir():
        if not model_dir.is_dir():
            continue
        for glob_pattern in _PREPROCESSOR_SOURCE_GLOBS:
            for src_file in model_dir.glob(glob_pattern):
                for class_name in _re_class_def.findall(src_file.read_text(encoding="utf-8")):
                    class_to_files[class_name].append(src_file)

    edges = set()
    for test_prefix, model_type, class_name in get_auto_mapping_entries():
        model_name = model_type_to_module_name(model_type)
        test_model_dir = PATH_TO_TESTS / "models" / model_name
        # each table selects the test file of its component type, and the processor test file
        candidate_tests = {
            test_model_dir / f"{test_prefix}_{model_name}.py",
            test_model_dir / f"test_processing_{model_name}.py",
        }
        test_files = [t.relative_to(PATH_TO_REPO).as_posix() for t in candidate_tests if t.is_file()]
        for src_file in class_to_files.get(class_name, []):
            # files in the model's own folder are already wired by naming convention
            if src_file.parent.name == model_name:
                continue
            for test_file in test_files:
                edges.add((src_file.relative_to(PATH_TO_REPO).as_posix(), test_file))
    return sorted(edges)


def _file_exists_case_sensitive(path: Path) -> bool:
    """Return True only if *path* exists and the filename casing matches exactly.

    ``Path.is_file()`` on case-insensitive filesystems (Windows, macOS) returns
    ``True`` even when the requested name differs in case from the on-disk name.
    This matters for the fetcher's heuristic that distinguishes submodule files
    from plain symbols: ``from .pkg import UPPER_NAME`` should NOT be treated as
    a reference to ``pkg/upper_name.py`` just because the file happens to exist.

    ``os.listdir()`` always returns the actual on-disk filenames, so a membership
    check against it enforces case-sensitivity on every platform.
    """
    if not path.is_file():
        return False
    return path.name in os.listdir(path.parent)


def extract_imports(module_fname: str, cache: dict[str, list[str]] | None = None) -> list[str]:
    """
    Get the imports a given module makes.

    Args:
        module_fname (`str`):
            The name of the file of the module where we want to look at the imports (given relative to the root of
            the repo).
        cache (Dictionary `str` to `List[str]`, *optional*):
            To speed up this function if it was previously called on `module_fname`, the cache of all previously
            computed results.

    Returns:
        `List[str]`: The list of module filenames imported in the input `module_fname` (a submodule we import from that
        is a subfolder will give its init file).
    """
    if cache is not None and module_fname in cache:
        return cache[module_fname]

    with open(PATH_TO_REPO / module_fname, "r", encoding="utf-8") as f:
        content = f.read()

    # Filter out all docstrings to not get imports in code examples. As before we need to deactivate formatting to
    # keep this as escaped quotes and avoid this function failing on this file.
    splits = content.split('\"\"\"')  # fmt: skip
    content = "".join(splits[::2])

    module_parts = str(module_fname).split("/")
    imported_modules = []

    # Let's start with relative imports
    relative_imports = _re_single_line_relative_imports.findall(content)
    relative_imports = [
        (mod, imp) for mod, imp in relative_imports if "# tests_ignore" not in imp and imp.strip() != "("
    ]
    multiline_relative_imports = _re_multi_line_relative_imports.findall(content)
    relative_imports += [(mod, imp) for mod, imp in multiline_relative_imports if "# tests_ignore" not in imp]

    # We need to remove parts of the module name depending on the depth of the relative imports.
    for module, imports in relative_imports:
        level = 0
        while module.startswith("."):
            module = module[1:]
            level += 1

        if len(module) > 0:
            dep_parts = module_parts[: len(module_parts) - level] + module.split(".")
        else:
            dep_parts = module_parts[: len(module_parts) - level]
        imported_module = "/".join(dep_parts)
        imported_modules.append((imported_module, [imp.strip() for imp in imports.split(",")]))

    # Let's continue with direct imports
    direct_imports = _re_single_line_direct_imports.findall(content)
    direct_imports = [(mod, imp) for mod, imp in direct_imports if "# tests_ignore" not in imp and imp.strip() != "("]
    multiline_direct_imports = _re_multi_line_direct_imports.findall(content)
    direct_imports += [(mod, imp) for mod, imp in multiline_direct_imports if "# tests_ignore" not in imp]

    # We need to find the relative path of those imports.
    for module, imports in direct_imports:
        import_parts = module.split(".")[1:]  # ignore the name of the repo since we add it below.
        dep_parts = ["src", "transformers"] + import_parts
        imported_module = "/".join(dep_parts)
        imported_modules.append((imported_module, [imp.strip() for imp in imports.split(",")]))

    result = []
    # Double check we get proper modules (either a python file or a folder with an init).
    for module_file, imports in imported_modules:
        if _file_exists_case_sensitive(PATH_TO_REPO / f"{module_file}.py"):
            module_file = f"{module_file}.py"
        elif (PATH_TO_REPO / module_file).is_dir() and (PATH_TO_REPO / module_file / "__init__.py").is_file():
            module_file = f"{module_file}/__init__.py"
        else:
            # Some supported imports, such as deprecated module aliases, have no file on disk.
            continue
        imports = [imp.split(" as ")[0].strip() for imp in imports]
        imports = [imp for imp in imports if imp and re.match("^[A-Za-z0-9_]*$", imp)]
        if len(imports) > 0:
            result.append((module_file, imports))

    if cache is not None:
        cache[module_fname] = result

    return result


def get_module_dependencies(module_fname: str, cache: dict[str, list[str]] | None = None) -> list[str]:
    """
    Refines the result of `extract_imports` to remove subfolders and get a proper list of module filenames: if a file
    as an import `from utils import Foo, Bar`, with `utils` being a subfolder containing many files, this will traverse
    the `utils` init file to check where those dependencies come from: for instance the files utils/foo.py and utils/bar.py.

    Warning: This presupposes that all intermediate inits are properly built (with imports from the respective
    submodules) and work better if objects are defined in submodules and not the intermediate init (otherwise the
    intermediate init is added, and inits usually have a lot of dependencies).

    Args:
        module_fname (`str`):
            The name of the file of the module where we want to look at the imports (given relative to the root of
            the repo).
        cache (Dictionary `str` to `List[str]`, *optional*):
            To speed up this function if it was previously called on `module_fname`, the cache of all previously
            computed results.

    Returns:
        `List[str]`: The list of module filenames imported in the input `module_fname` (with submodule imports refined).
    """
    dependencies = []
    imported_modules = extract_imports(module_fname, cache=cache)
    # The while loop is to recursively traverse all inits we may encounter: we will add things as we go.
    while len(imported_modules) > 0:
        new_modules = []
        for module, imports in imported_modules:
            if "models" in module.split("/") and module.split("/")[-1].startswith("convert_"):
                continue
            # If we end up in an __init__ we are often not actually importing from this init (except in the case where
            # the object is fully defined in the __init__)
            if module.endswith("__init__.py"):
                # So we get the imports from that init then try to find where our objects come from.
                new_imported_modules = {}
                for _mod, _names in extract_imports(module, cache=cache):
                    if _mod not in new_imported_modules:
                        new_imported_modules[_mod] = list(_names)
                    else:
                        new_imported_modules[_mod].extend(n for n in _names if n not in new_imported_modules[_mod])

                # Add imports via `define_import_structure` after the #35167 as we remove explicit import in `__init__.py`
                from transformers.utils.import_utils import define_import_structure

                new_imported_modules_from_import_structure = define_import_structure(PATH_TO_REPO / module)

                for mapping in new_imported_modules_from_import_structure.values():
                    for _module, _imports in mapping.items():
                        # Import Structure returns _module keys as import paths rather than local paths
                        _module = _module.replace(".", "/")
                        _module = module.replace("__init__.py", f"{_module}.py")
                        if _module not in new_imported_modules:
                            new_imported_modules[_module] = list(_imports)
                        else:
                            original_imports = new_imported_modules[_module]
                            for potential_new_item in list(_imports):
                                if potential_new_item not in original_imports:
                                    new_imported_modules[_module].append(potential_new_item)

                for new_module, new_imports in new_imported_modules.items():
                    if any(i in new_imports for i in imports):
                        if new_module not in dependencies:
                            new_modules.append((new_module, [i for i in new_imports if i in imports]))
                        imports = [i for i in imports if i not in new_imports]

                if len(imports) > 0:
                    # If there are any objects lefts, they may be a submodule.
                    # Read the directory listing once; set-membership checks are O(1) and
                    # exact-case, so a single listdir() replaces two _file_exists_case_sensitive
                    # calls per import (which each called listdir internally).
                    path_to_module = PATH_TO_REPO / module.replace("__init__.py", "")
                    try:
                        disk_files = set(os.listdir(path_to_module))
                    except OSError:
                        disk_files = set()
                    submodule_names = {i for i in imports if f"{i}.py" in disk_files}
                    dependencies.extend(
                        f"{module.replace('__init__.py', '')}{i}.py" for i in imports if i in submodule_names
                    )
                    imports = [i for i in imports if i not in submodule_names]
                    if len(imports) > 0:
                        # Then if there are still objects left, they are fully defined in the init, so we keep it as a
                        # dependency.
                        dependencies.append(module)
            else:
                dependencies.append(module)

        imported_modules = new_modules

    return dependencies


def create_reverse_dependency_tree() -> list[tuple[str, str]]:
    """
    Create a list of all edges (a, b) which mean that modifying a impacts b with a going over all module and test files.
    """
    cache = {}
    all_modules = list(PATH_TO_TRANSFORMERS.glob("**/*.py"))
    all_modules = [x for x in all_modules if not ("models" in x.parts and x.parts[-1].startswith("convert_"))]
    all_modules += list(PATH_TO_TESTS.glob("**/*.py"))
    all_modules = [mod.relative_to(PATH_TO_REPO).as_posix() for mod in all_modules]
    edges = [(dep, mod) for mod in all_modules for dep in get_module_dependencies(mod, cache=cache)]
    edges += create_backbone_edges()
    return list(set(edges))


def get_tree_starting_at(module: str, edges: list[tuple[str, str]]) -> list[str | list[str]]:
    """
    Returns the tree starting at a given module following all edges.

    Args:
        module (`str`): The module that will be the root of the subtree we want.
        eges (`List[Tuple[str, str]]`): The list of all edges of the tree.

    Returns:
        `List[Union[str, List[str]]]`: The tree to print in the following format: [module, [list of edges
        starting at module], [list of edges starting at the preceding level], ...]
    """
    vertices_seen = [module]
    new_edges = [edge for edge in edges if edge[0] == module and edge[1] != module and "__init__.py" not in edge[1]]
    tree = [module]
    while len(new_edges) > 0:
        tree.append(new_edges)
        final_vertices = list({edge[1] for edge in new_edges})
        vertices_seen.extend(final_vertices)
        new_edges = [
            edge
            for edge in edges
            if edge[0] in final_vertices and edge[1] not in vertices_seen and "__init__.py" not in edge[1]
        ]

    return tree


def print_tree_deps_of(module, all_edges=None):
    """
    Prints the tree of modules depending on a given module.

    Args:
        module (`str`): The module that will be the root of the subtree we want.
        all_eges (`List[Tuple[str, str]]`, *optional*):
            The list of all edges of the tree. Will be set to `create_reverse_dependency_tree()` if not passed.
    """
    if all_edges is None:
        all_edges = create_reverse_dependency_tree()
    tree = get_tree_starting_at(module, all_edges)

    # The list of lines is a list of tuples (line_to_be_printed, module)
    # Keeping the modules lets us know where to insert each new lines in the list.
    lines = [(tree[0], tree[0])]
    for index in range(1, len(tree)):
        edges = tree[index]
        start_edges = {edge[0] for edge in edges}

        for start in start_edges:
            end_edges = {edge[1] for edge in edges if edge[0] == start}
            # We will insert all those edges just after the line showing start.
            pos = 0
            while lines[pos][1] != start:
                pos += 1
            lines = lines[: pos + 1] + [(" " * (2 * index) + end, end) for end in end_edges] + lines[pos + 1 :]

    for line in lines:
        # We don't print the refs that where just here to help build lines.
        print(line[0])


def create_reverse_dependency_map() -> dict[str, list[str]]:
    """
    Create the dependency map from module/test filename to the list of modules/tests that depend on it recursively.

    Returns:
        `Dict[str, List[str]]`: The reverse dependency map as a dictionary mapping filenames to all the filenames
        depending on it recursively. This way the tests impacted by a change in file A are the test files in the list
        corresponding to key A in this result.
    """

    cache = {}
    # Add all modules and all tests
    all_modules = list(PATH_TO_TRANSFORMERS.glob("**/*.py"))
    all_modules = [x for x in all_modules if not ("models" in x.parts and x.parts[-1].startswith("convert_"))]
    all_modules += list(PATH_TO_TESTS.glob("**/*.py"))
    all_modules = [mod.relative_to(PATH_TO_REPO).as_posix() for mod in all_modules]
    # Compute the direct dependencies of all modules.
    direct_deps = {m: get_module_dependencies(m, cache=cache) for m in all_modules}

    # This recurses the dependencies
    something_changed = True
    while something_changed:
        something_changed = False
        for m in all_modules:
            for d in direct_deps[m]:
                # We stop recursing at an init (cause we always end up in the main init and we don't want to add all
                # files which the main init imports)
                if d.endswith("__init__.py"):
                    continue
                if d not in direct_deps:
                    raise ValueError(f"KeyError:{d}. From {m}")
                new_deps = set(direct_deps[d]) - set(direct_deps[m])
                if len(new_deps) > 0:
                    direct_deps[m].extend(list(new_deps))
                    something_changed = True

    # Finally we can build the reverse map.
    reverse_map = collections.defaultdict(list)
    for m in all_modules:
        for d in direct_deps[m]:
            reverse_map[d].append(m)

    # For inits, we don't do the reverse deps but the direct deps: if modifying an init, we want to make sure we test
    # all the modules impacted by that init.
    for m in [f for f in all_modules if f.endswith("__init__.py")]:
        direct_deps = get_module_dependencies(m, cache=cache)
        deps = sum((reverse_map[d] for d in direct_deps if not d.endswith("__init__.py")), direct_deps)
        reverse_map[m] = list(set(deps) - {m})

    # Each key is a multimodal model name mapped to a set of its subconfigs (e.g. `llava: set(llama, clip)`)
    # We have to reverse the mapping so that a modification on `clip` triggers a test of `llava`
    for parent_model, children_models in _get_backbone_map().items():
        # processors aren't used as backbones
        for kind in ("configuration", "modeling"):
            for child_model in children_models:
                child_file = PATH_TO_TRANSFORMERS / "models" / child_model / f"{kind}_{child_model}.py"
                if (PATH_TO_REPO / child_file).is_file():
                    child_file_posix = child_file.relative_to(PATH_TO_REPO).as_posix()
                    for parent_file in existing_backbone_files(parent_model):
                        parent_file_posix = Path(parent_file).relative_to(PATH_TO_REPO).as_posix()
                        reverse_map.setdefault(child_file_posix, []).extend(reverse_map.get(parent_file_posix, []))

    # Preprocessor source files (image/video processors, feature extractors, tokenizers) are not
    # statically imported by their test files because class resolution happens dynamically (e.g.
    # via IMAGE_PROCESSOR_MAPPING_NAMES, TOKENIZER_MAPPING) or because processing_<model>.py
    # itself has no static import of those classes (e.g. CLIP's processing_clip.py only imports
    # ProcessorMixin). Wire them explicitly by naming convention: for each glob pattern we wire
    # matching source files to the pattern-specific test file (e.g. test_image_processing_<model>.py)
    # and to test_processing_<model>.py (the processor integration test).
    preprocessor_patterns = [
        ("image_processing*.py", "test_image_processing"),
        ("video_processing*.py", "test_video_processing"),
        ("feature_extraction*.py", "test_feature_extraction"),
        ("audio_processing*.py", "test_audio_processing"),
        ("tokenization*.py", "test_tokenization"),
    ]
    for model_dir in (PATH_TO_TRANSFORMERS / "models").iterdir():
        if not model_dir.is_dir():
            continue
        model_name = model_dir.name
        test_model_dir = PATH_TO_TESTS / "models" / model_name
        processing_test = test_model_dir / f"test_processing_{model_name}.py"
        for glob_pattern, test_prefix in preprocessor_patterns:
            src_files = list(model_dir.glob(glob_pattern))
            if not src_files:
                continue
            candidate_tests = [
                test_model_dir / f"{test_prefix}_{model_name}.py",
                processing_test,
            ]
            test_files = [t.relative_to(PATH_TO_REPO).as_posix() for t in candidate_tests if t.is_file()]
            if not test_files:
                continue
            for src_file in src_files:
                src_key = src_file.relative_to(PATH_TO_REPO).as_posix()
                existing = set(reverse_map.get(src_key, []))
                for test_file in test_files:
                    if test_file not in existing:
                        reverse_map.setdefault(src_key, []).append(test_file)

    # Add the edges for model types using another model's class only through the auto mapping tables (see
    # `create_auto_mapping_preprocessor_edges`).
    for src_key, test_file in create_auto_mapping_preprocessor_edges():
        if test_file not in reverse_map.get(src_key, []):
            reverse_map.setdefault(src_key, []).append(test_file)

    return reverse_map


def create_module_to_test_map(reverse_map: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """
    Extract the tests from the reverse_dependency_map and potentially filters the model tests.

    Args:
        reverse_map (`Dict[str, List[str]]`, *optional*):
            The reverse dependency map as created by `create_reverse_dependency_map`. Will default to the result of
            that function if not provided.

    Returns:
        `Dict[str, List[str]]`: A dictionary that maps each file to the tests to execute if that file was modified.
    """
    if reverse_map is None:
        reverse_map = create_reverse_dependency_map()

    # Build the test map
    test_map = {module: [f for f in deps if f.startswith("tests")] for module, deps in reverse_map.items()}

    return test_map


def get_repo_utils_tests() -> list[str]:
    """
    Return the list of repo utils tests.

    Returns:
        `List[str]`: The repo utils test files.
    """
    repo_utils_dir = PATH_TO_TESTS / "repo_utils"
    if not repo_utils_dir.is_dir():
        return []
    return sorted(path.relative_to(PATH_TO_REPO).as_posix() for path in repo_utils_dir.glob("test_*.py"))


def should_run_repo_utils_tests(modified_files: list[str]) -> bool:
    """
    Return whether repo utils tests should be scheduled based on the modified files.

    Args:
        modified_files (`List[str]`):
            The list of modified files relative to the repo root.

    Returns:
        `bool`: Whether repo utils tests should run.
    """
    return any(path.startswith("utils/") for path in modified_files)


def get_conftest_tests() -> list[str]:
    """
    Return the list of tests guarding the pytest ``conftest.py`` machinery itself.

    Returns:
        `List[str]`: The conftest test files.
    """
    conftest_dir = PATH_TO_TESTS / "conftest_tests"
    if not conftest_dir.is_dir():
        return []
    return sorted(path.relative_to(PATH_TO_REPO).as_posix() for path in conftest_dir.glob("test_*.py"))


def should_run_conftest_tests(modified_files: list[str]) -> bool:
    """
    Return whether the ``conftest.py`` tests should be scheduled based on the modified files.

    These tests exercise the test runner (the repo-root ``conftest.py``) rather than the
    library, so they only need to run when a ``conftest.py`` is touched.

    Args:
        modified_files (`List[str]`):
            The list of modified files relative to the repo root.

    Returns:
        `bool`: Whether the conftest tests should run.
    """
    return any(os.path.basename(path) == "conftest.py" for path in modified_files)


def _print_list(l) -> str:
    """
    Pretty print a list of elements with one line per element and a - starting each line.
    """
    return "\n".join([f"- {f}" for f in l])


def infer_tests_to_run(output_file: str, diff_with_last_commit: bool = False, test_all: bool = False):
    """
    The main function called by the test fetcher. Determines the tests to run from the diff.

    Args:
        output_file (`str`):
            The path where to store the summary of the test fetcher analysis. Other files will be stored in the same
            folder:

            - test_repo_utils.txt: Will indicate if the repo utils tests should be run or not.
            - doctest_list.txt: The list of doctests to run.

        diff_with_last_commit (`bool`, *optional*, defaults to `False`):
            Whether to analyze the diff with the last commit (for use on the main branch after a PR is merged) or with
            the branching point from main (for use on each PR).
    """
    if not test_all:
        modified_files = get_modified_python_files(diff_with_last_commit=diff_with_last_commit)
    else:
        modified_files = [
            k.relative_to(PATH_TO_REPO).as_posix()
            for k in PATH_TO_TESTS.glob("*/*")
            if k.suffix == ".py" and "test_" in k.name
        ]
        print("\n### test_all is TRUE, FETCHING ALL FILES###\n")
    print(f"\n### MODIFIED FILES ###\n{_print_list(modified_files)}")

    reverse_map = create_reverse_dependency_map()
    impacted_files = modified_files.copy()
    for f in modified_files:
        if f in reverse_map:
            impacted_files.extend(reverse_map[f])

    # Remove duplicates
    impacted_files = sorted(set(impacted_files))
    print(f"\n### IMPACTED FILES ###\n{_print_list(impacted_files)}")

    model_impacted = {"/".join(x.split("/")[:3]) for x in impacted_files if x.startswith("tests/models/")}
    # Grab the corresponding test files:
    if (
        any(file in CORE_FILES for file in modified_files)
        or len(model_impacted) >= NUM_MODELS_TO_TRIGGER_FULL_CI
        or commit_flags["test_all"]
    ):
        test_files_to_run = [Path(f).as_posix() for f in glob.glob("tests/**/test_**.py", recursive=True)]
        if len(model_impacted) >= NUM_MODELS_TO_TRIGGER_FULL_CI:
            print(
                f"More than {NUM_MODELS_TO_TRIGGER_FULL_CI - 1} models are impacted. CI is configured to test everything."
            )
    else:
        # All modified tests need to be run.
        test_files_to_run = [f for f in modified_files if f.startswith("tests") and "/test_" in f]
        impacted_files = get_impacted_files_from_tiny_model_summary(diff_with_last_commit=diff_with_last_commit)

        # Then we grab the corresponding test files.
        test_map = create_module_to_test_map(reverse_map=reverse_map)
        for f in modified_files + impacted_files:
            if f in test_map:
                test_files_to_run.extend(test_map[f])

    if should_run_repo_utils_tests(modified_files):
        test_files_to_run.extend(get_repo_utils_tests())

    if should_run_conftest_tests(modified_files):
        test_files_to_run.extend(get_conftest_tests())

    test_files_to_run = sorted(set(test_files_to_run))
    # Remove SageMaker tests
    test_files_to_run = [f for f in test_files_to_run if f.split("/")[1] != "sagemaker"]
    # Make sure we did not end up with a test file that was removed
    test_files_to_run = [f for f in test_files_to_run if (PATH_TO_REPO / f).exists()]

    print(f"\n### TEST TO RUN ###\n{_print_list(test_files_to_run)}")

    create_test_list_from_filter(test_files_to_run, out_path="test_preparation/")
    if len(test_files_to_run) < 20:
        doctest_list = get_doctest_files()
    else:
        doctest_list = []

    print(f"\n### DOCTEST TO RUN ###\n{_print_list(doctest_list)}")
    if doctest_list:
        doctest_file = Path(output_file).parent / "doctest_list.txt"
        with open(doctest_file, "w", encoding="utf-8") as f:
            f.write(" ".join(doctest_list))


def filter_tests(output_file: str, filters: list[str]):
    """
    Reads the content of the output file and filters out all the tests in a list of given folders.

    Args:
        output_file (`str` or `os.PathLike`): The path to the output file of the tests fetcher.
        filters (`List[str]`): A list of folders to filter.
    """
    if not os.path.isfile(output_file):
        print("No test file found.")
        return
    with open(output_file, "r", encoding="utf-8") as f:
        test_files = f.read().split(" ")

    if len(test_files) == 0 or test_files == [""]:
        print("No tests to filter.")
        return

    if test_files == ["tests"]:
        test_files = [f"tests/{f}" for f in os.listdir("tests") if f not in ["__init__.py"] + filters]
    else:
        test_files = [f for f in test_files if f.split("/")[1] not in filters]

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(" ".join(test_files))


def parse_commit_message(commit_message: str) -> dict[str, bool]:
    """
    Parses the commit message to detect if a command is there to skip, force all or part of the CI.

    Args:
        commit_message (`str`): The commit message of the current commit.

    Returns:
        `Dict[str, bool]`: A dictionary of strings to bools with keys the following keys: `"skip"`,
        `"test_all_models"` and `"test_all"`.
    """
    if commit_message is None:
        return {"skip": False, "no_filter": False, "test_all": False}

    command_search = re.search(r"\[([^\]]*)\]", commit_message)
    if command_search is not None:
        command = command_search.groups()[0]
        command = command.lower().replace("-", " ").replace("_", " ")
        skip = command in ["ci skip", "skip ci", "circleci skip", "skip circleci"]
        no_filter = set(command.split(" ")) == {"no", "filter"}
        test_all = set(command.split(" ")) == {"test", "all"}
        return {"skip": skip, "no_filter": no_filter, "test_all": test_all}
    else:
        return {"skip": False, "no_filter": False, "test_all": False}


JOB_TO_TEST_FILE = {
    "tests_torch": r"tests/models/.*/test_modeling_.*",
    "tests_generate": r"(tests/models/.*/test_modeling_.*|tests/generation/test_.*\.py)",
    "tests_tokenization": r"tests/(?:models/.*/test_tokenization.*|test_tokenization_mistral_common\.py)",
    "tests_processors": r"tests/models/.*/test_(?!(?:modeling_|tokenization_)).*",  # takes feature extractors, image processors, processors
    "tests_exotic_models": r"tests/models/.*(?=layoutlmv|nat|deta|udop|nougat).*",
    "tests_custom_tokenizers": r"tests/models/.*/test_tokenization_(?=bert_japanese|openai|clip).*",
    # conftest tests exercise the test runner (repo-root conftest.py); they share the
    # consistency image and run alongside the repo utils tests in the same CI job.
    "tests_repo_utils": r"tests/(?:repo_utils|conftest_tests)/test_.*\.py",
    "pipelines_torch": r"tests/models/.*/test_modeling_.*",
    # Exclude the suites that have a job of their own, or they run twice: peft_integration, and
    # the conftest + repo utils tests that the repo_utils job above already claims. That job runs
    # them in the consistency image they are written for; non_model would run them again in
    # torch-light.
    "tests_non_model": r"tests/(?!peft_integration/|conftest_tests/|repo_utils/)[^/]*?/test_.*\.py",
    "tests_training_ci": r"tests/models/.*/test_modeling_.*",
    "tests_tensor_parallel_ci": r"(tests/models/.*/test_modeling_.*|tests/tensor_parallel(?:/test_.*\.py)?)",
    "tests_expert_parallel_ci": r"(tests/models/.*/test_modeling_.*|tests/expert_parallel(?:/test_.*\.py)?)",
    "tests_sequence_parallel_ci": r"(tests/models/.*/test_modeling_.*|tests/sequence_parallel(?:/test_.*\.py)?)",
    "tests_fsdp_ci": r"(tests/models/.*/test_modeling_.*|tests/test_fsdp_mixin\.py)",
    "tests_peft_integration": r"tests/peft_integration/test_.*\.py",
}


def create_test_list_from_filter(full_test_list, out_path):
    os.makedirs(out_path, exist_ok=True)
    all_test_files = "\n".join(full_test_list)

    # Collect info: job_name, file_name and files_to_test, so we can process after the loop
    to_output = []
    for job_name, _filter in JOB_TO_TEST_FILE.items():
        file_name = Path(out_path) / f"{job_name}_test_list.txt"
        files_to_test = list(re.findall(_filter, all_test_files))

        print(job_name, file_name, len(files_to_test))

        if len(files_to_test) > 0:  # No tests -> no file with test list
            to_output.append((job_name, file_name, files_to_test))

    for _, file_name, files_to_test in to_output:
        with open(file_name, "w", encoding="utf-8") as f:
            f.write("\n".join(files_to_test))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_file", type=str, default="test_list.txt", help="Where to store the list of tests to run"
    )
    parser.add_argument(
        "--json_output_file",
        type=str,
        default="test_map.json",
        help="Where to store the tests to run in a dictionary format mapping test categories to test files",
    )
    parser.add_argument(
        "--diff_with_last_commit",
        action="store_true",
        help="To fetch the tests between the current commit and the last commit",
    )
    parser.add_argument(
        "--filter_tests",
        action="store_true",
        help="Will filter the pipeline/repo utils tests outside of the generated list of tests.",
    )
    parser.add_argument(
        "--print_dependencies_of",
        type=str,
        help="Will only print the tree of modules depending on the file passed.",
        default=None,
    )
    parser.add_argument(
        "--fetch_all",
        action="store_true",
        help="Will fetch all tests.",
        default=None,
    )
    args = parser.parse_args()
    if args.print_dependencies_of is not None:
        print_tree_deps_of(args.print_dependencies_of)
    elif args.filter_tests:
        filter_tests(args.output_file, ["pipelines", "repo_utils"])
    else:
        repo = Repo(PATH_TO_REPO)
        commit_message = repo.head.commit.message
        commit_flags = parse_commit_message(commit_message)
        if commit_flags["skip"]:
            print("Force-skipping the CI")
            quit()
        if commit_flags["no_filter"]:
            print("Running all tests fetched without filtering.")

        if args.fetch_all:
            commit_flags["test_all"] = True
        if commit_flags["test_all"]:
            print("Force-launching all tests")

        is_main_branch = not repo.head.is_detached and repo.head.ref == repo.refs.main
        diff_with_last_commit = args.diff_with_last_commit
        if not diff_with_last_commit and is_main_branch:
            print("main branch detected, fetching tests against last commit.")
            diff_with_last_commit = True

        infer_tests_to_run(
            args.output_file,
            diff_with_last_commit=diff_with_last_commit,
            test_all=commit_flags["test_all"],
        )
        filter_tests(args.output_file, ["repo_utils"])
