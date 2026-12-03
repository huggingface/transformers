"""Tests for the three-tier trust policy."""

import pytest

from transformers.msa.safety_checker import (
    Tier,
    _is_allowed_import,
    check_user_block_file,
    tier_allowlist,
)
from transformers.msa.wiring import WiringSpec


class TestTierParsing:
    def test_default_is_permissive(self):
        assert Tier.parse(None) is Tier.PERMISSIVE

    @pytest.mark.parametrize("value", ["strict", "STRICT", "permissive", "custom"])
    def test_valid_values(self, value):
        assert Tier.parse(value) is Tier(value.lower())

    def test_unknown_rejected(self):
        with pytest.raises(ValueError, match="Unknown MSA tier"):
            Tier.parse("yolo")


class TestTierAllowlist:
    def test_strict_excludes_numpy(self):
        top, _ = tier_allowlist(Tier.STRICT)
        assert "numpy" not in top
        assert "torch" in top

    def test_permissive_includes_numpy(self):
        top, _ = tier_allowlist(Tier.PERMISSIVE)
        assert "numpy" in top
        assert "einops" in top
        assert "flash_attn" in top

    def test_strict_is_subset_of_permissive(self):
        strict, _ = tier_allowlist(Tier.STRICT)
        permissive, _ = tier_allowlist(Tier.PERMISSIVE)
        assert strict <= permissive

    def test_custom_extra_adds_top_level(self):
        top, _ = tier_allowlist(Tier.CUSTOM, extra=["mambapy", "xlstm.modules"])
        assert "mambapy" in top
        assert "xlstm" in top

    def test_no_dangerous_packages_in_permissive(self):
        """os/importlib/threading are process capabilities, not maths."""
        top, _ = tier_allowlist(Tier.PERMISSIVE)
        for dangerous in ("os", "importlib", "threading", "queue", "subprocess", "socket"):
            assert dangerous not in top


class TestImportChecks:
    def test_torch_allowed_everywhere(self):
        for tier in Tier:
            ok, _ = _is_allowed_import("torch", tier)
            assert ok, tier

    def test_numpy_strict_rejected(self):
        ok, reason = _is_allowed_import("numpy", Tier.STRICT)
        assert not ok
        assert "strict" in reason

    def test_numpy_permissive_allowed(self):
        ok, _ = _is_allowed_import("numpy", Tier.PERMISSIVE)
        assert ok

    def test_os_banned_everywhere(self):
        for tier in Tier:
            ok, _ = _is_allowed_import("os", tier)
            assert not ok, tier

    def test_subprocess_banned_everywhere(self):
        for tier in Tier:
            ok, _ = _is_allowed_import("subprocess", tier)
            assert not ok, tier

    def test_custom_package_allowed_at_custom_tier(self):
        ok, _ = _is_allowed_import("mambapy", Tier.CUSTOM, extra=["mambapy"])
        assert ok

    def test_custom_package_rejected_without_optin(self):
        ok, _ = _is_allowed_import("mambapy", Tier.CUSTOM)
        assert not ok

    def test_deny_list_wins_over_permissive_allow(self):
        """`transformers.` is an allowed prefix, but the hub helpers are not."""
        for tier in Tier:
            ok, _ = _is_allowed_import("transformers.utils.hub.hf_hub_download", tier)
            assert not ok, tier

    def test_torch_serialization_still_banned_at_permissive(self):
        ok, _ = _is_allowed_import("torch.serialization", Tier.PERMISSIVE)
        assert not ok


class TestCheckUserBlockFile:
    CODE = "import torch\nimport {mod}\n\nclass A(torch.nn.Module):\n    def forward(self, x, **kw):\n        return x, None\n"

    def _run(self, tmp_path, mod, **kwargs):
        f = tmp_path / "user_block.py"
        f.write_text(self.CODE.format(mod=mod), encoding="utf-8")
        return check_user_block_file(str(f), **kwargs)

    def test_strict_rejects_numpy(self, tmp_path):
        r = self._run(tmp_path, "numpy", tier="strict")
        assert not r.passed
        assert r.tier == "strict"

    def test_permissive_allows_numpy(self, tmp_path):
        r = self._run(tmp_path, "numpy", tier="permissive")
        assert r.passed

    def test_custom_allows_extra(self, tmp_path):
        r = self._run(tmp_path, "mambapy", tier="custom", allow=["mambapy"])
        assert r.passed

    def test_custom_without_allow_rejects(self, tmp_path):
        r = self._run(tmp_path, "mambapy", tier="custom")
        assert not r.passed


class TestWiringSpecTier:
    def test_default_permissive(self):
        spec = WiringSpec(model_type="t")
        assert spec.tier == "permissive"
        assert spec.allow == []

    def test_round_trip(self):
        spec = WiringSpec(model_type="t", tier="custom", allow=["mambapy"])
        spec["attention"] = "nn.Module"
        s2 = WiringSpec.from_json(spec.to_json())
        assert s2.tier == "custom"
        assert s2.allow == ["mambapy"]

    def test_validate_rejects_bad_tier(self):
        spec = WiringSpec(model_type="t", tier="yolo")
        errors = spec.validate()
        assert any("Unknown MSA tier" in e for e in errors)

    def test_validate_accepts_good_tier(self):
        spec = WiringSpec(model_type="t", tier="strict")
        assert spec.validate() == []
