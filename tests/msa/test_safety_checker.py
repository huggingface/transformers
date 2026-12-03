"""Tests for the MSA safety checker."""

import ast
import pytest

from transformers.msa.safety_checker import (
    _is_allowed_import,
    _collect_imported_names,
    _is_safe_inheritance,
    _scan_imports,
    _scan_classes,
    _scan_decorators,
    check_user_block_file,
    SafetyReport,
)


class TestImportAllowlist:
    def test_allowed_torch(self):
        ok, _ = _is_allowed_import("torch")
        assert ok

    def test_allowed_torch_nn(self):
        ok, _ = _is_allowed_import("torch.nn")
        assert ok

    def test_allowed_transformers_models(self):
        ok, _ = _is_allowed_import("transformers.models.llama.modeling_llama")
        assert ok

    def test_allowed_kernels(self):
        ok, _ = _is_allowed_import("kernels")
        assert ok

    def test_allowed_typing(self):
        ok, _ = _is_allowed_import("typing")
        assert ok

    def test_banned_os(self):
        ok, reason = _is_allowed_import("os")
        assert not ok
        assert "Banned" in reason

    def test_banned_subprocess(self):
        ok, reason = _is_allowed_import("subprocess")
        assert not ok

    def test_banned_sys(self):
        ok, _ = _is_allowed_import("sys")
        assert not ok

    def test_banned_socket(self):
        ok, _ = _is_allowed_import("socket")
        assert not ok

    def test_banned_requests(self):
        ok, _ = _is_allowed_import("requests")
        assert not ok

    def test_banned_ctypes(self):
        ok, _ = _is_allowed_import("ctypes")
        assert not ok

    def test_unknown_import_rejected(self):
        ok, reason = _is_allowed_import("my_secret_hack_module")
        assert not ok
        assert "Unknown" in reason


class TestInheritance:
    def test_safe_nn_module(self):
        ok, _ = _is_safe_inheritance(["nn.Module"], set(), set())
        assert ok

    def test_safe_local_class(self):
        ok, _ = _is_safe_inheritance(["MyBlock"], {"MyBlock"}, set())
        assert ok

    def test_safe_imported_name(self):
        ok, _ = _is_safe_inheritance(["LlamaAttention"], set(), {"LlamaAttention"})
        assert ok

    def test_safe_dotted_name(self):
        ok, _ = _is_safe_inheritance(["torch.nn.Module"], set(), set())
        assert ok

    def test_unsafe_non_imported_plain_name(self):
        ok, reason = _is_safe_inheritance(["HackClass"], set(), set())
        assert not ok
        assert "not defined" in reason


class TestASTCollection:
    def test_collect_imported_names(self):
        source = """
import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaAttention, apply_rotary_pos_emb
"""
        tree = ast.parse(source)
        names = _collect_imported_names(tree)
        assert "torch" in names
        assert "nn" in names
        assert "LlamaAttention" in names
        assert "apply_rotary_pos_emb" in names


class TestASTScan:
    def test_scan_clean_imports(self):
        source = "import torch\nfrom torch import nn\n"
        tree = ast.parse(source)
        report = _scan_imports(tree)
        assert report.passed

    def test_scan_banned_import(self):
        source = "import os\nfrom torch import nn\n"
        tree = ast.parse(source)
        report = _scan_imports(tree)
        assert not report.passed
        assert any("os" in e for e in report.errors)

    def test_scan_multiple_banned(self):
        source = "import os\nimport sys\nimport subprocess\n"
        tree = ast.parse(source)
        report = _scan_imports(tree)
        assert not report.passed
        assert len(report.errors) == 3


class TestFullSafetyCheck:
    def test_good_file_passes(self):
        from pathlib import Path

        good_file = (
            Path(__file__).resolve().parents[2]
            / "src/transformers/msa/examples/modeling_attention.py"
        )
        if not good_file.exists():
            pytest.skip("Example file not found")
        report = check_user_block_file(str(good_file))
        assert report.passed, f"Expected PASS but got: {report.errors}"

    def test_bad_file_rejected(self):
        from pathlib import Path

        bad_file = (
            Path(__file__).resolve().parents[2]
            / "src/transformers/msa/examples/modeling_bad.py"
        )
        if not bad_file.exists():
            pytest.skip("Example file not found")
        report = check_user_block_file(str(bad_file))
        assert not report.passed

    def test_syntax_error_rejected(self, tmp_path):
        f = tmp_path / "bad_syntax.py"
        f.write_text("this is not valid python @@@")
        report = check_user_block_file(str(f))
        assert not report.passed
        assert any("Syntax" in e for e in report.errors)
