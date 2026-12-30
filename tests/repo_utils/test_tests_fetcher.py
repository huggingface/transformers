# Copyright 2022 The HuggingFace Team. All rights reserved.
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

import os
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from git import Repo

from transformers.testing_utils import CaptureStdout


REPO_PATH = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
sys.path.append(os.path.join(REPO_PATH, "utils"))

import tests_fetcher  # noqa: E402
from tests_fetcher import (  # noqa: E402
    _file_exists_case_sensitive,
    checkout_commit,
    clean_code,
    create_reverse_dependency_map,
    create_reverse_dependency_tree,
    create_test_list_from_filter,
    diff_is_docstring_only,
    extract_imports,
    get_all_tests,
    get_auto_mapping_entries,
    get_conftest_tests,
    get_diff,
    get_module_dependencies,
    get_repo_utils_tests,
    get_tree_starting_at,
    infer_tests_to_run,
    parse_commit_message,
    print_tree_deps_of,
    should_run_conftest_tests,
    should_run_repo_utils_tests,
)


BERT_MODELING_FILE = "src/transformers/models/bert/modeling_bert.py"
BERT_MODEL_FILE = """from ...modeling_utils import PreTrainedModel
from ...utils import is_torch_available
from .configuration_bert import BertConfig

class BertModel:
    '''
    This is the docstring.
    '''
    This is the code
"""

BERT_MODEL_FILE_NEW_DOCSTRING = """from ...modeling_utils import PreTrainedModel
from ...utils import is_torch_available
from .configuration_bert import BertConfig

class BertModel:
    '''
    This is the docstring. It has been updated.
    '''
    This is the code
"""

BERT_MODEL_FILE_NEW_CODE = """from ...modeling_utils import PreTrainedModel
from ...utils import is_torch_available
from .configuration_bert import BertConfig

class BertModel:
    '''
    This is the docstring.
    '''
    This is the code. It has been updated
"""


def create_tmp_repo(tmp_dir, models=None):
    """
    Creates a repository in a temporary directory mimicking the structure of Transformers. Uses the list of models
    provided (which defaults to just `["bert"]`).
    """
    tmp_dir = Path(tmp_dir)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(exist_ok=True)
    repo = Repo.init(tmp_dir)

    if models is None:
        models = ["bert"]
    class_names = [model[0].upper() + model[1:] for model in models]

    transformers_dir = tmp_dir / "src" / "transformers"
    transformers_dir.mkdir(parents=True, exist_ok=True)
    with open(transformers_dir / "__init__.py", "w", encoding="utf-8") as f:
        init_lines = ["from .utils import cached_file, is_torch_available"]
        init_lines.extend(
            [f"from .models.{model} import {cls}Config, {cls}Model" for model, cls in zip(models, class_names)]
        )
        f.write("\n".join(init_lines) + "\n")
    with open(transformers_dir / "configuration_utils.py", "w", encoding="utf-8") as f:
        f.write("from .utils import cached_file\n\ncode")
    with open(transformers_dir / "modeling_utils.py", "w", encoding="utf-8") as f:
        f.write("from .utils import cached_file\n\ncode")

    utils_dir = tmp_dir / "src" / "transformers" / "utils"
    utils_dir.mkdir(exist_ok=True)
    with open(utils_dir / "__init__.py", "w", encoding="utf-8") as f:
        f.write("from .hub import cached_file\nfrom .imports import is_torch_available\n")
    with open(utils_dir / "hub.py", "w", encoding="utf-8") as f:
        f.write("import huggingface_hub\n\ncode")
    with open(utils_dir / "imports.py", "w", encoding="utf-8") as f:
        f.write("code")

    model_dir = tmp_dir / "src" / "transformers" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "__init__.py", "w", encoding="utf-8") as f:
        f.write("\n".join([f"import {model}" for model in models]))

    for model, cls in zip(models, class_names):
        model_dir = tmp_dir / "src" / "transformers" / "models" / model
        model_dir.mkdir(parents=True, exist_ok=True)
        with open(model_dir / "__init__.py", "w", encoding="utf-8") as f:
            f.write(f"from .configuration_{model} import {cls}Config\nfrom .modeling_{model} import {cls}Model\n")
        with open(model_dir / f"configuration_{model}.py", "w", encoding="utf-8") as f:
            f.write("from ...configuration_utils import PreTrainedConfig\ncode")
        with open(model_dir / f"modeling_{model}.py", "w", encoding="utf-8") as f:
            modeling_code = BERT_MODEL_FILE.replace("bert", model).replace("Bert", cls)
            f.write(modeling_code)

    test_dir = tmp_dir / "tests"
    test_dir.mkdir(exist_ok=True)
    with open(test_dir / "test_modeling_common.py", "w", encoding="utf-8") as f:
        f.write("from transformers.modeling_utils import PreTrainedModel\ncode")

    for model, cls in zip(models, class_names):
        test_model_dir = test_dir / "models" / model
        test_model_dir.mkdir(parents=True, exist_ok=True)
        (test_model_dir / "__init__.py").touch()
        with open(test_model_dir / f"test_modeling_{model}.py", "w", encoding="utf-8") as f:
            f.write(
                f"from transformers import {cls}Config, {cls}Model\nfrom ...test_modeling_common import ModelTesterMixin\n\ncode"
            )

    repo.index.add(["src", "tests"])
    repo.index.commit("Initial commit")
    if "main" not in repo.heads:
        repo.create_head("main")
    repo.head.reference = repo.refs.main
    if "master" in repo.heads:
        repo.delete_head("master")
    return repo


@contextmanager
def patch_transformer_repo_path(new_folder):
    """
    Temporarily patches the variables defines in `tests_fetcher` to use a different location for the repo.
    """
    old_repo_path = tests_fetcher.PATH_TO_REPO
    tests_fetcher.PATH_TO_REPO = Path(new_folder).resolve()
    tests_fetcher.PATH_TO_TRANSFORMERS = tests_fetcher.PATH_TO_REPO / "src/transformers"
    tests_fetcher.PATH_TO_TESTS = tests_fetcher.PATH_TO_REPO / "tests"
    try:
        yield
    finally:
        tests_fetcher.PATH_TO_REPO = old_repo_path
        tests_fetcher.PATH_TO_TRANSFORMERS = tests_fetcher.PATH_TO_REPO / "src/transformers"
        tests_fetcher.PATH_TO_TESTS = tests_fetcher.PATH_TO_REPO / "tests"


def commit_changes(filenames, contents, repo, commit_message="Commit"):
    """
    Commit new `contents` to `filenames` inside a given `repo`.
    """
    if not isinstance(filenames, list):
        filenames = [filenames]
    if not isinstance(contents, list):
        contents = [contents]

    folder = Path(repo.working_dir)
    for filename, content in zip(filenames, contents):
        with open(folder / filename, "w", encoding="utf-8") as f:
            f.write(content)
    repo.index.add(filenames)
    commit = repo.index.commit(commit_message)
    return commit.hexsha


class TestFetcherTester(unittest.TestCase):
    def test_checkout_commit(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            repo = create_tmp_repo(tmp_folder)
            initial_sha = repo.head.commit.hexsha
            new_sha = commit_changes(BERT_MODELING_FILE, BERT_MODEL_FILE_NEW_DOCSTRING, repo)

            assert repo.head.commit.hexsha == new_sha
            with checkout_commit(repo, initial_sha):
                assert repo.head.commit.hexsha == initial_sha
                with open(tmp_folder / BERT_MODELING_FILE, encoding="utf-8") as f:
                    assert f.read() == BERT_MODEL_FILE

            assert repo.head.commit.hexsha == new_sha
            with open(tmp_folder / BERT_MODELING_FILE, encoding="utf-8") as f:
                assert f.read() == BERT_MODEL_FILE_NEW_DOCSTRING

    def test_clean_code(self):
        # Clean code removes all strings in triple quotes
        assert clean_code('"""\nDocstring\n"""\ncode\n"""Long string"""\ncode\n') == "code\ncode"
        assert clean_code("'''\nDocstring\n'''\ncode\n'''Long string'''\ncode\n'''") == "code\ncode"

        # Clean code removes all comments
        assert clean_code("code\n# Comment\ncode") == "code\ncode"
        assert clean_code("code  # inline comment\ncode") == "code  \ncode"

    def test_get_all_tests(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)
            with patch_transformer_repo_path(tmp_folder):
                assert get_all_tests() == ["tests/models/bert", "tests/test_modeling_common.py"]

    def test_get_all_tests_on_full_repo(self):
        all_tests = get_all_tests()
        assert "tests/models/albert" in all_tests
        assert "tests/models/bert" in all_tests
        assert "tests/repo_utils" in all_tests
        assert "tests/test_pipeline_mixin.py" in all_tests
        assert "tests/models" not in all_tests
        assert "tests/__pycache__" not in all_tests
        assert "tests/models/albert/test_modeling_albert.py" not in all_tests
        assert "tests/repo_utils/test_tests_fetcher.py" not in all_tests

    def test_get_repo_utils_tests_on_full_repo(self):
        repo_utils_tests = get_repo_utils_tests()
        assert "tests/repo_utils/test_tests_fetcher.py" in repo_utils_tests

    def test_should_run_repo_utils_tests(self):
        assert should_run_repo_utils_tests(["utils/check_modeling_structure.py"])
        assert not should_run_repo_utils_tests(["src/transformers/modeling_utils.py"])

    def test_get_conftest_tests_on_full_repo(self):
        conftest_tests = get_conftest_tests()
        assert "tests/conftest_tests/test_cache_fallback.py" in conftest_tests

    def test_should_run_conftest_tests(self):
        # Triggered by the repo-root conftest.py as well as any nested conftest.py.
        assert should_run_conftest_tests(["conftest.py"])
        assert should_run_conftest_tests(["tests/models/bert/conftest.py"])
        # But not by a change to conftest tooling that is not a conftest.py file.
        assert not should_run_conftest_tests(["utils/check_modeling_structure.py"])
        assert not should_run_conftest_tests(["src/transformers/modeling_utils.py"])

    def test_create_test_list_from_filter_routes_conftest_tests(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            create_test_list_from_filter(
                [
                    "tests/conftest_tests/test_cache_fallback.py",
                    "tests/trainer/test_trainer.py",
                ],
                out_path=tmp_folder,
            )

            with open(Path(tmp_folder) / "tests_repo_utils_test_list.txt", encoding="utf-8") as f:
                repo_utils_tests = f.read().splitlines()

            # Conftest tests ride along in the repo_utils job and must not leak into non_model.
            assert repo_utils_tests == ["tests/conftest_tests/test_cache_fallback.py"]
            assert not (Path(tmp_folder) / "tests_conftest_test_list.txt").exists()

            with open(Path(tmp_folder) / "tests_non_model_test_list.txt", encoding="utf-8") as f:
                non_model_tests = f.read().splitlines()
            assert "tests/conftest_tests/test_cache_fallback.py" not in non_model_tests

    def test_create_test_list_from_filter_routes_repo_utils_tests(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            create_test_list_from_filter(
                [
                    "tests/models/bert/test_modeling_bert.py",
                    "tests/repo_utils/test_tests_fetcher.py",
                ],
                out_path=tmp_folder,
            )

            with open(Path(tmp_folder) / "tests_repo_utils_test_list.txt", encoding="utf-8") as f:
                repo_utils_tests = f.read().splitlines()

            assert repo_utils_tests == [
                "tests/repo_utils/test_tests_fetcher.py",
            ]

    def test_create_test_list_from_filter_does_not_create_hub_job(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            create_test_list_from_filter(["tests/models/bert/test_modeling_bert.py"], out_path=tmp_folder)

            assert (Path(tmp_folder) / "tests_torch_test_list.txt").exists()
            assert not (Path(tmp_folder) / "tests_hub_test_list.txt").exists()

    def test_create_test_list_from_filter_routes_peft_integration_tests(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            create_test_list_from_filter(
                [
                    "tests/peft_integration/test_peft_integration.py",
                    "tests/trainer/test_trainer.py",
                ],
                out_path=tmp_folder,
            )

            with open(Path(tmp_folder) / "tests_peft_integration_test_list.txt", encoding="utf-8") as f:
                peft_tests = f.read().splitlines()
            with open(Path(tmp_folder) / "tests_non_model_test_list.txt", encoding="utf-8") as f:
                non_model_tests = f.read().splitlines()

            assert peft_tests == ["tests/peft_integration/test_peft_integration.py"]
            # PEFT tests used to be included in non_model_tests
            assert "tests/peft_integration/test_peft_integration.py" not in non_model_tests

    def test_infer_tests_to_run_adds_repo_utils_for_utils_changes(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(tests_fetcher, "commit_flags", {"test_all": False}, create=True))
            stack.enter_context(
                patch.object(
                    tests_fetcher, "get_modified_python_files", return_value=["utils/check_modeling_structure.py"]
                )
            )
            stack.enter_context(patch.object(tests_fetcher, "create_reverse_dependency_map", return_value={}))
            stack.enter_context(
                patch.object(tests_fetcher, "get_impacted_files_from_tiny_model_summary", return_value=[])
            )
            mock_create_test_list = stack.enter_context(patch.object(tests_fetcher, "create_test_list_from_filter"))
            stack.enter_context(patch.object(tests_fetcher, "get_doctest_files", return_value=[]))
            infer_tests_to_run("unused.txt", diff_with_last_commit=True)

        test_files_to_run = mock_create_test_list.call_args.args[0]
        assert "tests/repo_utils/test_tests_fetcher.py" in test_files_to_run

    def test_diff_is_docstring_only(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            repo = create_tmp_repo(tmp_folder)

            branching_point = repo.refs.main.commit
            bert_file = BERT_MODELING_FILE
            commit_changes(bert_file, BERT_MODEL_FILE_NEW_DOCSTRING, repo)
            assert diff_is_docstring_only(repo, branching_point, bert_file)

            commit_changes(bert_file, BERT_MODEL_FILE_NEW_CODE, repo)
            assert not diff_is_docstring_only(repo, branching_point, bert_file)

    def test_get_diff_ignores_docstring_only_changes(self):
        """Files whose diff is only in docstrings/comments should be excluded from get_diff results."""
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            repo = create_tmp_repo(tmp_folder)
            branching_commit = repo.head.commit

            # Docstring-only change: should NOT appear in diff
            commit_changes(BERT_MODELING_FILE, BERT_MODEL_FILE_NEW_DOCSTRING, repo)
            diff = get_diff(repo, repo.head.commit, [branching_commit])
            assert BERT_MODELING_FILE not in diff

            # Real code change: should appear in diff
            commit_changes(BERT_MODELING_FILE, BERT_MODEL_FILE_NEW_CODE, repo)
            diff = get_diff(repo, repo.head.commit, [branching_commit])
            assert BERT_MODELING_FILE in diff

    def test_extract_imports_relative(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)

            expected_bert_imports = [
                ("src/transformers/modeling_utils.py", ["PreTrainedModel"]),
                ("src/transformers/utils/__init__.py", ["is_torch_available"]),
                ("src/transformers/models/bert/configuration_bert.py", ["BertConfig"]),
            ]
            expected_utils_imports = [
                ("src/transformers/utils/hub.py", ["cached_file"]),
                ("src/transformers/utils/imports.py", ["is_torch_available"]),
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert extract_imports(BERT_MODELING_FILE) == expected_bert_imports
                assert extract_imports("src/transformers/utils/__init__.py") == expected_utils_imports

            with open(tmp_folder / BERT_MODELING_FILE, "w", encoding="utf-8") as f:
                f.write(
                    "from ...utils import cached_file, is_torch_available\nfrom .configuration_bert import BertConfig\n"
                )
            expected_bert_imports = [
                ("src/transformers/utils/__init__.py", ["cached_file", "is_torch_available"]),
                ("src/transformers/models/bert/configuration_bert.py", ["BertConfig"]),
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert extract_imports(BERT_MODELING_FILE) == expected_bert_imports

            # Test with multi-line imports
            with open(tmp_folder / BERT_MODELING_FILE, "w", encoding="utf-8") as f:
                f.write(
                    "from ...utils import (\n    cached_file,\n    is_torch_available\n)\nfrom .configuration_bert import BertConfig\n"
                )
            expected_bert_imports = [
                ("src/transformers/models/bert/configuration_bert.py", ["BertConfig"]),
                ("src/transformers/utils/__init__.py", ["cached_file", "is_torch_available"]),
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert extract_imports(BERT_MODELING_FILE) == expected_bert_imports

    def test_extract_imports_absolute(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)

            with open(tmp_folder / BERT_MODELING_FILE, "w", encoding="utf-8") as f:
                f.write(
                    "from transformers.utils import cached_file, is_torch_available\nfrom transformers.models.bert.configuration_bert import BertConfig\n"
                )
            expected_bert_imports = [
                ("src/transformers/utils/__init__.py", ["cached_file", "is_torch_available"]),
                ("src/transformers/models/bert/configuration_bert.py", ["BertConfig"]),
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert extract_imports(BERT_MODELING_FILE) == expected_bert_imports

            # Test with multi-line imports
            with open(tmp_folder / BERT_MODELING_FILE, "w", encoding="utf-8") as f:
                f.write(
                    "from transformers.utils import (\n    cached_file,\n    is_torch_available\n)\nfrom transformers.models.bert.configuration_bert import BertConfig\n"
                )
            expected_bert_imports = [
                ("src/transformers/models/bert/configuration_bert.py", ["BertConfig"]),
                ("src/transformers/utils/__init__.py", ["cached_file", "is_torch_available"]),
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert extract_imports(BERT_MODELING_FILE) == expected_bert_imports

            # Test with base imports
            with open(tmp_folder / BERT_MODELING_FILE, "w", encoding="utf-8") as f:
                f.write(
                    "from transformers.utils import (\n    cached_file,\n    is_torch_available\n)\nfrom transformers import BertConfig\n"
                )
            expected_bert_imports = [
                ("src/transformers/__init__.py", ["BertConfig"]),
                ("src/transformers/utils/__init__.py", ["cached_file", "is_torch_available"]),
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert extract_imports(BERT_MODELING_FILE) == expected_bert_imports

    def test_extract_imports_x_as_x(self):
        """extract_imports must not drop 'import X as X' or 'import X as Y' forms (regression for #39729)."""
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)

            # X as X form (PEP 484 / mypy public re-export convention): name must be preserved
            with open(tmp_folder / BERT_MODELING_FILE, "w", encoding="utf-8") as f:
                f.write(
                    "from ...modeling_utils import PreTrainedModel as PreTrainedModel\n"
                    "from ...utils import is_torch_available as is_torch_available\n"
                    "from .configuration_bert import BertConfig as BertConfig\n"
                )
            expected = [
                ("src/transformers/modeling_utils.py", ["PreTrainedModel"]),
                ("src/transformers/utils/__init__.py", ["is_torch_available"]),
                ("src/transformers/models/bert/configuration_bert.py", ["BertConfig"]),
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert extract_imports(BERT_MODELING_FILE) == expected

            # X as Y form: definition-side name (X) is recorded; alias (Y) is not tracked
            with open(tmp_folder / BERT_MODELING_FILE, "w", encoding="utf-8") as f:
                f.write("from ...modeling_utils import PreTrainedModel as BaseModel\n")
            with patch_transformer_repo_path(tmp_folder):
                result = extract_imports(BERT_MODELING_FILE)
            assert result == [("src/transformers/modeling_utils.py", ["PreTrainedModel"])]

    def test_extract_imports_skips_modules_without_files(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)
            with open(tmp_folder / BERT_MODELING_FILE, "a", encoding="utf-8") as f:
                f.write("from transformers.tokenization_utils_fast import PreTrainedTokenizerFast\n")

            with patch_transformer_repo_path(tmp_folder):
                assert (
                    "src/transformers/tokenization_utils_fast",
                    ["PreTrainedTokenizerFast"],
                ) not in extract_imports(BERT_MODELING_FILE)
                create_reverse_dependency_map()

    def test_get_module_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)

            expected_bert_dependencies = [
                "src/transformers/modeling_utils.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/utils/imports.py",
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert get_module_dependencies(BERT_MODELING_FILE) == expected_bert_dependencies

            expected_test_bert_dependencies = [
                "tests/test_modeling_common.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/models/bert/modeling_bert.py",
            ]

            with patch_transformer_repo_path(tmp_folder):
                assert (
                    get_module_dependencies("tests/models/bert/test_modeling_bert.py")
                    == expected_test_bert_dependencies
                )

            # Test with a submodule
            (tmp_folder / "src/transformers/utils/logging.py").touch()
            with open(tmp_folder / BERT_MODELING_FILE, "a", encoding="utf-8") as f:
                f.write("from ...utils import logging\n")

            expected_bert_dependencies = [
                "src/transformers/modeling_utils.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/utils/logging.py",
                "src/transformers/utils/imports.py",
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert get_module_dependencies(BERT_MODELING_FILE) == expected_bert_dependencies

            # Test with an object non-imported in the init
            create_tmp_repo(tmp_folder)
            with open(tmp_folder / BERT_MODELING_FILE, "a", encoding="utf-8") as f:
                f.write("from ...utils import CONSTANT\n")

            expected_bert_dependencies = [
                "src/transformers/modeling_utils.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/utils/__init__.py",
                "src/transformers/utils/imports.py",
            ]
            with patch_transformer_repo_path(tmp_folder):
                assert get_module_dependencies(BERT_MODELING_FILE) == expected_bert_dependencies

    def test_get_module_dependencies_same_module_multiple_single_line_imports(self):
        """Multiple single-line imports from the same module must all be collected (regression: dict() collapsed them)."""
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)

            # Replace the top-level __init__ with individual X as X lines, two targeting .utils
            init_file = tmp_folder / "src/transformers/__init__.py"
            with open(init_file, "w", encoding="utf-8") as f:
                f.write(
                    "from .utils import cached_file as cached_file\n"
                    "from .utils import is_torch_available as is_torch_available\n"
                    "from .models.bert import BertConfig as BertConfig\n"
                    "from .models.bert import BertModel as BertModel\n"
                )
            with patch_transformer_repo_path(tmp_folder):
                deps = get_module_dependencies("src/transformers/__init__.py")

            # Both .utils symbols must resolve to their source files; the old dict() bug dropped the first one
            assert "src/transformers/utils/hub.py" in deps, "cached_file (first .utils import) was dropped"
            assert "src/transformers/utils/imports.py" in deps, "is_torch_available (second .utils import) was dropped"

    def test_file_exists_case_sensitive(self):
        """_file_exists_case_sensitive must reject wrong-cased names on all platforms."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir) / "lower_name.py"
            p.touch()
            self.assertTrue(_file_exists_case_sensitive(p))
            # Simulate case-insensitive is_file() (Windows/macOS HFS+): is_file returns True
            # even for a wrong-cased name. The listdir() check must still reject it.
            with patch.object(Path, "is_file", return_value=True):
                self.assertFalse(_file_exists_case_sensitive(p.parent / "LOWER_NAME.py"))
            self.assertFalse(_file_exists_case_sensitive(p.parent / "nosuchfile.py"))

    def test_get_module_dependencies_constant_not_mistaken_for_submodule(self):
        """A constant named UPPER_CASE must not be treated as a submodule file lower_case.py.

        On case-insensitive filesystems (Windows, macOS), bare ``is_file()`` would match
        ``UPPER_CASE.py`` against ``lower_case.py``, wrongly recording an UPPER_CASE.py dep
        and silently dropping the ``__init__.py`` dep.  This test pins the correct behaviour
        on every platform by patching ``Path.is_file`` to simulate a case-insensitive
        filesystem, so the regression is caught in Linux CI as well.
        """
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)

            # Add a real submodule file lower_name.py under utils/
            (tmp_folder / "src/transformers/utils/lower_name.py").write_text("code", encoding="utf-8")
            # Update utils/__init__.py to export a constant LOWER_NAME (not a submodule import)
            with open(tmp_folder / "src/transformers/utils/__init__.py", "a", encoding="utf-8") as f:
                f.write("LOWER_NAME = 'constant'\n")
            # Import LOWER_NAME (all-caps constant) from ...utils in modeling_bert
            with open(tmp_folder / BERT_MODELING_FILE, "a", encoding="utf-8") as f:
                f.write("from ...utils import LOWER_NAME\n")

            # Patch is_file to simulate a case-insensitive filesystem: return True whenever a
            # file with the same name (ignoring case) exists in the directory.
            _original_is_file = Path.is_file

            def _case_insensitive_is_file(path):
                if _original_is_file(path):
                    return True
                try:
                    return path.name.lower() in {f.lower() for f in os.listdir(path.parent)}
                except OSError:
                    return False

            with patch_transformer_repo_path(tmp_folder), patch.object(Path, "is_file", _case_insensitive_is_file):
                deps = get_module_dependencies(BERT_MODELING_FILE)

            # The wrong-cased path must never appear
            self.assertNotIn("src/transformers/utils/LOWER_NAME.py", deps)
            # utils/__init__.py must still be a dep (LOWER_NAME is defined there, not in a submodule)
            self.assertIn("src/transformers/utils/__init__.py", deps)

    def test_create_reverse_dependency_tree(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)
            with patch_transformer_repo_path(tmp_folder):
                tree = create_reverse_dependency_tree()

            init_edges = [
                "src/transformers/utils/hub.py",
                "src/transformers/utils/imports.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/models/bert/modeling_bert.py",
            ]
            assert {f for f, g in tree if g == "src/transformers/__init__.py"} == set(init_edges)

            bert_edges = [
                "src/transformers/modeling_utils.py",
                "src/transformers/utils/imports.py",
                "src/transformers/models/bert/configuration_bert.py",
            ]
            assert {f for f, g in tree if g == "src/transformers/models/bert/modeling_bert.py"} == set(bert_edges)

            test_bert_edges = [
                "tests/test_modeling_common.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/models/bert/modeling_bert.py",
            ]
            assert {f for f, g in tree if g == "tests/models/bert/test_modeling_bert.py"} == set(test_bert_edges)

    def test_get_tree_starting_at(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)
            with patch_transformer_repo_path(tmp_folder):
                edges = create_reverse_dependency_tree()

                bert_tree = get_tree_starting_at("src/transformers/models/bert/modeling_bert.py", edges)
                config_utils_tree = get_tree_starting_at("src/transformers/configuration_utils.py", edges)

            expected_bert_tree = [
                "src/transformers/models/bert/modeling_bert.py",
                [("src/transformers/models/bert/modeling_bert.py", "tests/models/bert/test_modeling_bert.py")],
            ]
            assert bert_tree == expected_bert_tree

            expected_config_tree = [
                "src/transformers/configuration_utils.py",
                [("src/transformers/configuration_utils.py", "src/transformers/models/bert/configuration_bert.py")],
                [
                    ("src/transformers/models/bert/configuration_bert.py", "tests/models/bert/test_modeling_bert.py"),
                    (
                        "src/transformers/models/bert/configuration_bert.py",
                        "src/transformers/models/bert/modeling_bert.py",
                    ),
                ],
            ]
            # Order of the edges is random
            assert [set(v) for v in config_utils_tree] == [set(v) for v in expected_config_tree]

    def test_print_tree_deps_of(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)

            # There are two possible outputs since the order of the last two lines is non-deterministic.
            expected_std_out = """src/transformers/models/bert/modeling_bert.py
  tests/models/bert/test_modeling_bert.py
src/transformers/configuration_utils.py
  src/transformers/models/bert/configuration_bert.py
    src/transformers/models/bert/modeling_bert.py
    tests/models/bert/test_modeling_bert.py"""

            expected_std_out_2 = """src/transformers/models/bert/modeling_bert.py
  tests/models/bert/test_modeling_bert.py
src/transformers/configuration_utils.py
  src/transformers/models/bert/configuration_bert.py
    tests/models/bert/test_modeling_bert.py
    src/transformers/models/bert/modeling_bert.py"""

            with patch_transformer_repo_path(tmp_folder), CaptureStdout() as cs:
                print_tree_deps_of("src/transformers/models/bert/modeling_bert.py")
                print_tree_deps_of("src/transformers/configuration_utils.py")

            assert cs.out.strip() in [expected_std_out, expected_std_out_2]

    def test_create_reverse_dependency_map(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            create_tmp_repo(tmp_folder)
            with patch_transformer_repo_path(tmp_folder):
                reverse_map = create_reverse_dependency_map()

            # impact of BERT modeling file (note that we stop at the inits and don't go down further)
            expected_bert_deps = {
                "src/transformers/__init__.py",
                "src/transformers/models/bert/__init__.py",
                "tests/models/bert/test_modeling_bert.py",
            }
            assert set(reverse_map["src/transformers/models/bert/modeling_bert.py"]) == expected_bert_deps

            # init gets the direct deps (and their recursive deps)
            expected_init_deps = {
                "src/transformers/utils/__init__.py",
                "src/transformers/utils/hub.py",
                "src/transformers/utils/imports.py",
                "src/transformers/models/bert/__init__.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/models/bert/modeling_bert.py",
                "src/transformers/configuration_utils.py",
                "src/transformers/modeling_utils.py",
                "tests/test_modeling_common.py",
                "tests/models/bert/test_modeling_bert.py",
            }
            assert set(reverse_map["src/transformers/__init__.py"]) == expected_init_deps

            expected_init_deps = {
                "src/transformers/__init__.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/models/bert/modeling_bert.py",
                "tests/models/bert/test_modeling_bert.py",
            }
            assert set(reverse_map["src/transformers/models/bert/__init__.py"]) == expected_init_deps

            # Test that with more models init of bert only gets deps to bert.
            create_tmp_repo(tmp_folder, models=["bert", "gpt2"])
            with patch_transformer_repo_path(tmp_folder):
                reverse_map = create_reverse_dependency_map()

            # init gets the direct deps (and their recursive deps)
            expected_init_deps = {
                "src/transformers/__init__.py",
                "src/transformers/models/bert/configuration_bert.py",
                "src/transformers/models/bert/modeling_bert.py",
                "tests/models/bert/test_modeling_bert.py",
            }
            assert set(reverse_map["src/transformers/models/bert/__init__.py"]) == expected_init_deps

    def test_multimodal_in_create_reverse_dependency_map(self):
        """
        Tests that multimodal models' backbones can grab a parent MLLMs from
        reverse mapping. For example: `modified_file=CLIP` has to grab `LLaVA`
        as impacted file from reverse dependency
        """
        reverse_map = create_reverse_dependency_map()
        models_dir = "src/transformers/models"

        # impact of CLIP modeling file: changing clip must trigger tests for composite models that use it
        expected_tests_for_clip = {
            "tests/models/llava/test_modeling_llava.py",
            "tests/models/llava_next/test_modeling_llava_next.py",
            "tests/models/vipllava/test_modeling_vipllava.py",
            "tests/models/video_llava/test_modeling_video_llava.py",
        }
        assert expected_tests_for_clip.issubset(set(reverse_map[f"{models_dir}/clip/modeling_clip.py"]))
        assert expected_tests_for_clip.issubset(set(reverse_map[f"{models_dir}/clip/configuration_clip.py"]))

        # reverse backbone mapping works only if modeling or configuration files are modified
        # because multimodals re-use only config/model of its backbone
        assert expected_tests_for_clip.isdisjoint(set(reverse_map[f"{models_dir}/clip/image_processing_clip.py"]))

        # Also lets check with a random text backbone
        expected_tests_for_qwen2 = {
            "tests/models/qwen2_audio/test_modeling_qwen2_audio.py",
            "tests/models/got_ocr2/test_modeling_got_ocr2.py",
        }
        assert expected_tests_for_qwen2.issubset(set(reverse_map[f"{models_dir}/qwen2/modeling_qwen2.py"]))
        # PR #50253 fixed the "X as Y" import bug in extract_imports (imports like
        # `from .tokenization_qwen2 import PRETOKENIZE_REGEX as _QWEN2_SPLIT` were silently
        # dropped before the fix). After the fix, tokenization_qwen2.py is now correctly traced
        # as a dep of qwen2_audio/got_ocr2 tests through the following chain:
        #   tokenization_qwen2.py → gguf_tokenizer_mapping.py (PRETOKENIZE_REGEX as _QWEN2_SPLIT)
        #     → modeling_gguf_pytorch_utils.py ← configuration_utils.py (lazy import)
        #     ← all model configs ← all model tests (~1140 tests)
        # This large blast radius is undesired, but reducing it (e.g. restructuring the lazy
        # GGUF imports) is out of scope here and should be addressed in a separate PR as part
        # of a series of progressive fixes.
        # assert expected_tests_for_qwen2.isdisjoint(set(reverse_map[f"{models_dir}/qwen2/tokenization_qwen2.py"]))

    def test_preprocessor_files_trigger_their_tests_and_test_processing(self):
        """
        Preprocessor source files (image/video processors, feature extractors, tokenizers) are not
        statically imported by their test files — class resolution is dynamic (e.g. via
        IMAGE_PROCESSOR_MAPPING_NAMES, TOKENIZER_MAPPING) and processing_<model>.py often has no
        static import of these classes (e.g. CLIP's processing_clip.py only imports ProcessorMixin).
        This test ensures create_reverse_dependency_map explicitly wires all preprocessor source
        files to both their type-specific test file and test_processing_<model>.py by naming
        convention.
        """
        reverse_map = create_reverse_dependency_map()
        models_dir = "src/transformers/models"

        # --- image processors ---
        # CLIP: processing_clip.py has zero deps (only imports ProcessorMixin), so
        # test_processing_clip.py has no static path to image_processing_clip.py — both
        # test files must be wired explicitly.
        for img_proc_file in [
            f"{models_dir}/clip/image_processing_clip.py",
            f"{models_dir}/clip/image_processing_pil_clip.py",
        ]:
            triggered = set(reverse_map[img_proc_file])
            assert "tests/models/clip/test_image_processing_clip.py" in triggered, (
                f"{img_proc_file} must trigger test_image_processing_clip.py"
            )
            assert "tests/models/clip/test_processing_clip.py" in triggered, (
                f"{img_proc_file} must trigger test_processing_clip.py"
            )

        # Fuyu: second model to avoid false positives
        for img_proc_file in [
            f"{models_dir}/fuyu/image_processing_fuyu.py",
            f"{models_dir}/fuyu/image_processing_pil_fuyu.py",
        ]:
            triggered = set(reverse_map[img_proc_file])
            assert "tests/models/fuyu/test_image_processing_fuyu.py" in triggered, (
                f"{img_proc_file} must trigger test_image_processing_fuyu.py"
            )
            assert "tests/models/fuyu/test_processing_fuyu.py" in triggered, (
                f"{img_proc_file} must trigger test_processing_fuyu.py"
            )

        # --- video processors ---
        # qwen2_vl: processing_qwen2_vl.py only imports ProcessorMixin; no static path to
        # video_processing_qwen2_vl.py from the test side.
        video_proc_file = f"{models_dir}/qwen2_vl/video_processing_qwen2_vl.py"
        triggered = set(reverse_map[video_proc_file])
        assert "tests/models/qwen2_vl/test_video_processing_qwen2_vl.py" in triggered, (
            f"{video_proc_file} must trigger test_video_processing_qwen2_vl.py"
        )
        assert "tests/models/qwen2_vl/test_processing_qwen2_vl.py" in triggered, (
            f"{video_proc_file} must trigger test_processing_qwen2_vl.py"
        )

        # --- feature extractors ---
        # whisper: processing_whisper.py only imports ProcessorMixin; feature_extraction_whisper.py
        # is not statically reachable from test_processing_whisper.py.
        feat_ext_file = f"{models_dir}/whisper/feature_extraction_whisper.py"
        triggered = set(reverse_map[feat_ext_file])
        assert "tests/models/whisper/test_feature_extraction_whisper.py" in triggered, (
            f"{feat_ext_file} must trigger test_feature_extraction_whisper.py"
        )
        assert "tests/models/whisper/test_processing_whisper.py" in triggered, (
            f"{feat_ext_file} must trigger test_processing_whisper.py"
        )

        # --- tokenizers ---
        # CLIP: processing_clip.py has no static import of CLIPTokenizer, so
        # tokenization_clip.py is not reachable from test_processing_clip.py.
        tok_file = f"{models_dir}/clip/tokenization_clip.py"
        triggered = set(reverse_map[tok_file])
        assert "tests/models/clip/test_tokenization_clip.py" in triggered, (
            f"{tok_file} must trigger test_tokenization_clip.py"
        )
        assert "tests/models/clip/test_processing_clip.py" in triggered, (
            f"{tok_file} must trigger test_processing_clip.py"
        )

    def test_preprocessor_files_trigger_tests_of_models_using_them_via_auto_mappings(self):
        """
        Some model types use another model's preprocessor class only through the auto mappings, e.g.
        `("lfm3_vl", {"torchvision": "Qwen3VLVideoProcessor"})` in video_processing_auto.py: nothing in lfm3_vl
        imports it. Changing that class must still trigger the processor tests of these model types.
        """
        reverse_map = create_reverse_dependency_map()
        models_dir = "src/transformers/models"

        # VIDEO_PROCESSOR_MAPPING_NAMES
        triggered = set(reverse_map[f"{models_dir}/qwen3_vl/video_processing_qwen3_vl.py"])
        assert "tests/models/lfm3_vl/test_processing_lfm3_vl.py" in triggered
        # IMAGE_PROCESSOR_MAPPING_NAMES (torchvision and PIL backends)
        for img_proc_file in [
            f"{models_dir}/qwen2_vl/image_processing_qwen2_vl.py",
            f"{models_dir}/qwen2_vl/image_processing_pil_qwen2_vl.py",
        ]:
            triggered = set(reverse_map[img_proc_file])
            assert "tests/models/lfm3_vl/test_processing_lfm3_vl.py" in triggered
            assert "tests/models/qwen2_5_vl/test_processing_qwen2_5_vl.py" in triggered

        entries = get_auto_mapping_entries()
        # the `MISSING_*` tables merged at import time are read too
        assert ("test_video_processing", "lfm3_vl", "Qwen3VLVideoProcessor") in entries
        # only the class names of `{backend: class name}` values, not the backend keys
        assert ("test_video_processing", "lfm3_vl", "torchvision") not in entries
        # `"Name" if is_tokenizers_available() else None` values are read whatever the installed backends
        assert ("test_tokenization", "aimv2", "CLIPTokenizer") in entries

    @unittest.skip("Broken for now TODO @ArthurZucker")
    def test_infer_tests_to_run(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            models = ["bert", "gpt2"] + [f"bert{i}" for i in range(10)]
            repo = create_tmp_repo(tmp_folder, models=models)

            commit_changes("src/transformers/models/bert/modeling_bert.py", BERT_MODEL_FILE_NEW_CODE, repo)

            with patch_transformer_repo_path(tmp_folder):
                infer_tests_to_run(tmp_folder / "test-output.txt", diff_with_last_commit=True)
                with open(tmp_folder / "test-output.txt", encoding="utf-8") as f:
                    tests_to_run = f.read()

            assert tests_to_run == "tests/models/bert/test_modeling_bert.py"

            # Fake a new model addition
            repo = create_tmp_repo(tmp_folder, models=models)

            branch = repo.create_head("new_model")
            branch.checkout()

            with open(tmp_folder / "src/transformers/__init__.py", "a", encoding="utf-8") as f:
                f.write("from .models.t5 import T5Config, T5Model\n")

            model_dir = tmp_folder / "src/transformers/models/t5"
            model_dir.mkdir(exist_ok=True)

            with open(model_dir / "__init__.py", "w", encoding="utf-8") as f:
                f.write("from .configuration_t5 import T5Config\nfrom .modeling_t5 import T5Model\n")
            with open(model_dir / "configuration_t5.py", "w", encoding="utf-8") as f:
                f.write("from ...configuration_utils import PreTrainedConfig\ncode")
            with open(model_dir / "modeling_t5.py", "w", encoding="utf-8") as f:
                modeling_code = BERT_MODEL_FILE.replace("bert", "t5").replace("Bert", "T5")
                f.write(modeling_code)

            test_dir = tmp_folder / "tests/models/t5"
            test_dir.mkdir(exist_ok=True)
            (test_dir / "__init__.py").touch()
            with open(test_dir / "test_modeling_t5.py", "w", encoding="utf-8") as f:
                f.write(
                    "from transformers import T5Config, T5Model\nfrom ...test_modeling_common import ModelTesterMixin\n\ncode"
                )

            repo.index.add(["src", "tests"])
            repo.index.commit("Add T5 model")

            with patch_transformer_repo_path(tmp_folder):
                infer_tests_to_run(tmp_folder / "test-output.txt")
                with open(tmp_folder / "test-output.txt", encoding="utf-8") as f:
                    tests_to_run = f.read()

            expected_tests = {
                "tests/models/bert/test_modeling_bert.py",
                "tests/models/gpt2/test_modeling_gpt2.py",
                "tests/models/t5/test_modeling_t5.py",
                "tests/test_modeling_common.py",
            }
            assert set(tests_to_run.split(" ")) == expected_tests

            with patch_transformer_repo_path(tmp_folder):
                infer_tests_to_run(tmp_folder / "test-output.txt")
                with open(tmp_folder / "test-output.txt", encoding="utf-8") as f:
                    tests_to_run = f.read()

            expected_tests = [f"tests/models/{name}/test_modeling_{name}.py" for name in models + ["t5"]]
            expected_tests = set(expected_tests + ["tests/test_modeling_common.py"])
            assert set(tests_to_run.split(" ")) == expected_tests

    @unittest.skip("Broken for now TODO @ArthurZucker")
    def test_infer_tests_to_run_with_test_modifs(self):
        with tempfile.TemporaryDirectory() as tmp_folder:
            tmp_folder = Path(tmp_folder)
            models = ["bert", "gpt2"] + [f"bert{i}" for i in range(10)]
            repo = create_tmp_repo(tmp_folder, models=models)

            commit_changes(
                "tests/models/bert/test_modeling_bert.py",
                "from transformers import BertConfig, BertModel\nfrom ...test_modeling_common import ModelTesterMixin\n\ncode1",
                repo,
            )

            with patch_transformer_repo_path(tmp_folder):
                infer_tests_to_run(tmp_folder / "test-output.txt", diff_with_last_commit=True)
                with open(tmp_folder / "test-output.txt", encoding="utf-8") as f:
                    tests_to_run = f.read()

            assert tests_to_run == "tests/models/bert/test_modeling_bert.py"

    def test_parse_commit_message(self):
        assert parse_commit_message("Normal commit") == {"skip": False, "no_filter": False, "test_all": False}

        assert parse_commit_message("[skip ci] commit") == {"skip": True, "no_filter": False, "test_all": False}
        assert parse_commit_message("[ci skip] commit") == {"skip": True, "no_filter": False, "test_all": False}
        assert parse_commit_message("[skip-ci] commit") == {"skip": True, "no_filter": False, "test_all": False}
        assert parse_commit_message("[skip_ci] commit") == {"skip": True, "no_filter": False, "test_all": False}

        assert parse_commit_message("[no filter] commit") == {"skip": False, "no_filter": True, "test_all": False}
        assert parse_commit_message("[no-filter] commit") == {"skip": False, "no_filter": True, "test_all": False}
        assert parse_commit_message("[no_filter] commit") == {"skip": False, "no_filter": True, "test_all": False}
        assert parse_commit_message("[filter-no] commit") == {"skip": False, "no_filter": True, "test_all": False}

        assert parse_commit_message("[test all] commit") == {"skip": False, "no_filter": False, "test_all": True}
        assert parse_commit_message("[all test] commit") == {"skip": False, "no_filter": False, "test_all": True}
        assert parse_commit_message("[test-all] commit") == {"skip": False, "no_filter": False, "test_all": True}
        assert parse_commit_message("[all_test] commit") == {"skip": False, "no_filter": False, "test_all": True}

    def test_no_windows_path_patterns_in_fetcher(self):
        """
        Regression test: tests_fetcher.py must never use os.path.sep, os.path.join, or
        str(path.relative_to(...)) — all of which produce backslash-separated paths on Windows
        and break comparisons against the posix paths used everywhere else in the fetcher.
        Use '/' directly, f-strings, or path.relative_to(...).as_posix() instead.
        """
        import re

        fetcher_path = Path(REPO_PATH) / "utils" / "tests_fetcher.py"
        content = fetcher_path.read_text(encoding="utf-8")

        # Note: these checks can be fooled if the banned string appears in an inline comment
        # on a code line. Keep the code straightforward to avoid that edge case.
        self.assertNotIn("os.path.sep", content, "Use '/' directly instead of os.path.sep")
        # os.path.join produces OS-native separators (backslashes on Windows) for path strings
        # used as dict keys or CI config values. If you need os.path.join for a genuine filesystem
        # operation (subprocess args, temp files), remove this assertion and use code review instead.
        self.assertNotIn("os.path.join(", content, "Use f-strings or pathlib / operator instead of os.path.join")
        # Note: this check can be fooled if ".as_posix()" appears on the same line in a comment
        # rather than in the actual expression. Keep the code straightforward to avoid that edge case.
        bad_lines = [
            line
            for line in content.splitlines()
            if re.search(r"str\(.*relative_to\(", line) and ".as_posix()" not in line
        ]
        self.assertFalse(
            bad_lines,
            "Use path.relative_to(...).as_posix() instead of str(path.relative_to(...)):\n" + "\n".join(bad_lines),
        )
