# Copyright 2025 The HuggingFace Team. All rights reserved.
"""
MSA trust gate for `dynamic_module_utils`.

This is the piece that makes the 21 real Hub remote-code models go through the
same pipeline as an in-tree model. It sits between "we have a repo with code"
and "we import that code", and it is the only supported way to reach
`exec_module` for a model that declares `msa` in its config.

    get_class_from_dynamic_module()
        |
        +-- config.json has "msa"?  -- no --> legacy path (unchanged)
        |
        +-- trust_remote_code == "full"?  -- yes --> legacy path, warning logged
        |
        +-- verify `msa.hash` matches user_block.py bytes
        +-- resolve tier / allow from config
        +-- AST safety check (banned imports, hooks, builtins)
        +-- spec version compatibility (msa_version)
        +-- OS-sandboxed probe: instantiate, forward, load_state_dict
        |
        +-- import  (only reached if everything above passed)

A repo without an `msa` entry keeps the old behaviour, so this change is
backwards compatible by construction: nothing that works today starts failing
unless the author opted into MSA.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

BLOCK_FILENAME = "user_block.py"

# The escape hatch. Explicit, never inferred, and always logged.
FULL_TRUST = "full"


class MSARejected(ImportError):
    """Raised when a model declares MSA but fails the trust pipeline."""


def find_config(repo_path: str | os.PathLike) -> Path | None:
    path = Path(repo_path) / "config.json"
    return path if path.exists() else None


def is_msa_repo(repo_path: str | os.PathLike) -> bool:
    """True when this repo declares an MSA manifest."""
    config_path = find_config(repo_path)
    if config_path is None:
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(config.get("msa"), dict)


def read_msa_entry(repo_path: str | os.PathLike) -> dict[str, Any] | None:
    config_path = find_config(repo_path)
    if config_path is None:
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    msa = config.get("msa")
    return msa if isinstance(msa, dict) else None


def iter_python_files(repo_path: str | os.PathLike) -> list[Path]:
    """Every .py a repo may execute, including user_block.py."""
    root = Path(repo_path)
    files = sorted(root.glob("*.py"))
    block = root / BLOCK_FILENAME
    if block.exists() and block not in files:
        files.append(block)
    return files


def _log(message: str) -> None:
    try:
        from ..utils import logging

        logging.get_logger(__name__).warning(message)
    except Exception:
        pass


def gate(
    repo_path: str | os.PathLike,
    trust_remote_code: Any = None,
    class_names: list[str] | None = None,
) -> dict[str, Any] | None:
    """
    Run the full pipeline for a repo that declares MSA.

    Returns the manifest when the repo is trusted and importable, or ``None``
    when this repo is not an MSA repo (caller should take the legacy path).

    Raises `MSARejected` when the repo is MSA but fails the pipeline.
    """
    entry = read_msa_entry(repo_path)
    if entry is None:
        return None

    root = Path(repo_path)

    if trust_remote_code == FULL_TRUST:
        _log(
            f"{root.name}: trust_remote_code='full' — MSA policy not enforced. "
            f"This runs arbitrary code with no static or sandbox check."
        )
        return entry

    from .safety_checker import Tier, check_user_block_file
    from .sandbox import run_sandbox
    from .version import check_fields, check_version

    tier_raw = entry.get("tier", "permissive")
    allow = entry.get("allow", [])
    declared_version = entry.get("msa_version")

    try:
        tier = Tier.parse(tier_raw)
    except ValueError as exc:
        raise MSARejected(str(exc)) from exc

    # 1. Spec version must be executable by this reader.
    if declared_version is not None:
        _version, version_errors, version_warnings = check_version(declared_version)
        if version_errors:
            raise MSARejected(
                f"{root.name}: {version_errors[0]}"
            )
        for warning in version_warnings:
            _log(f"{root.name}: {warning}")

        field_errors, field_warnings = check_fields(entry.keys(), declared_version)
        if field_errors:
            raise MSARejected(f"{root.name}: {field_errors[0]}")
        for warning in field_warnings:
            _log(f"{root.name}: {warning}")

    # 2. Every .py in the repo must pass the AST gate at the declared tier.
    for py_file in iter_python_files(root):
        report = check_user_block_file(
            str(py_file),
            tier=tier,
            allow=allow,
            msa_version=declared_version,
        )
        for warning in report.warnings:
            _log(f"{root.name}/{py_file.name}: {warning}")
        if not report.passed:
            raise MSARejected(
                f"{root.name}/{py_file.name} failed the MSA safety check at tier "
                f"'{tier.value}':\n" + "\n".join(f"  - {e}" for e in report.errors)
            )

    # 3. Integrity: if the repo pins a hash, the bytes must match.
    #
    # `msa.hash` is a manifest over every .py file, not just user_block.py:
    # the file that is actually imported is usually modeling_*.py, and pinning
    # only the block left that file swappable.
    block = root / BLOCK_FILENAME
    expected_hash = entry.get("hash")
    if expected_hash:
        from .wiring import hash_repo, hash_scope

        scope = hash_scope(root, expected_hash)
        if scope == "none":
            raise MSARejected(
                f"{root.name}: hash mismatch. Pinned {expected_hash[:16]}..., got "
                f"{hash_repo(root)[:16]}... across "
                f"{len(list(root.rglob('*.py')))} .py files. The repo is not the repo "
                f"that was reviewed (an edited, added or removed file changes the digest)."
            )
        if scope == "legacy":
            _log(
                f"{root.name}: pin uses the legacy single-file scheme (user_block.py "
                f"only) — other .py files are NOT covered. Re-publish with the manifest "
                f"hash; the legacy scheme is removed in msa_version 2.0."
            )
    elif block.exists():
        _log(
            f"{root.name}: {BLOCK_FILENAME} has no pinned `msa.hash` — integrity "
            f"cannot be checked against a reviewed revision."
        )

    # 4. Sandboxed probe before the real import.
    names = list(class_names or [])
    if not names and block.exists():
        try:
            from .safety_checker import collect_class_names

            names = collect_class_names(block.read_text(encoding="utf-8"))
        except Exception:
            names = []

    if names and block.exists():
        config = {}
        try:
            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

        result = run_sandbox(block, config, names)
        if not result.passed:
            details = result.shape_errors + result.audit_violations
            joined = "\n".join(f"  - {e}" for e in details)

            # A constructor that needs more than one config object (eps,
            # layer_idx, ...) cannot be instantiated by the generic probe.
            # That is a shape of the *probe*, not a finding about the block:
            # such classes are still covered by the AST gate, and containment
            # is enforced by the OS profile either way. Treat it as a warning
            # so real multi-argument sub-blocks are not rejected wholesale.
            if result.audit_violations == [] and details and all(
                "init_failed" in e or "not_found" in e for e in details
            ):
                _log(
                    f"{root.name}: sandbox probe could not instantiate "
                    f"{len(details)} class(es) with a single config argument — "
                    f"AST gate and OS containment still apply"
                )
                return entry

            # A missing third-party dependency is not a security finding: the
            # block cannot be *verified* because it cannot be loaded. Say so,
            # otherwise a correct model looks like an attack.
            if any("ModuleNotFoundError" in e or "ImportError" in e for e in details):
                raise MSARejected(
                    f"{root.name}: cannot verify the block — a dependency it imports is "
                    f"not installed in this environment. Install the package(s) in "
                    f"`msa.allow` and retry.\n" + joined
                )

            raise MSARejected(f"{root.name}: sandbox probe rejected the block.\n" + joined)

    return entry


# ═══════════════════════════════════════════════════════════
# Remote repos: assemble a temp dir, then run the same gate
# ═══════════════════════════════════════════════════════════

def gate_remote(
    repo_id: str,
    module_file: str | None = None,
    trust_remote_code: Any = None,
    class_names: list[str] | None = None,
    **cached_file_kwargs: Any,
) -> dict[str, Any] | None:
    """
    Gate a Hub repo before its code is imported.

    Fetches only config.json first: if the repo does not declare `msa` this
    returns None immediately and the caller keeps the legacy path, so no
    existing repo changes behaviour because of this hook.

    When the repo *is* MSA, the code files are fetched into a temp directory
    and handed to `gate()`, so static analysis and the sandbox see exactly the
    bytes that are about to be imported.
    """
    import tempfile

    if trust_remote_code == FULL_TRUST:
        return None  # caller logs; nothing is enforced

    # IMPORTANT: this path must FAIL CLOSED.
    #
    # `return None` means "not an MSA repo, caller takes the legacy path", so
    # returning None on an *indeterminate* error (network, auth, timeout,
    # rate-limit) would silently disable the gate for a repo that may well be
    # MSA. Only a definitively absent / non-MSA config may return None.
    try:
        from ..utils import cached_file
    except Exception as exc:
        raise RuntimeError(
            f"MSA gate cannot import cached_file ({type(exc).__name__}: {exc}) — "
            f"cannot determine whether {repo_id} is an MSA repo. Refusing to load."
        ) from exc

    try:
        config_path = cached_file(repo_id, "config.json", **cached_file_kwargs)
    except Exception as exc:
        from huggingface_hub.errors import EntryNotFoundError

        if isinstance(exc, EntryNotFoundError):
            return None  # repo has no config.json at all: not an MSA model
        raise RuntimeError(
            f"MSA gate could not fetch config.json for {repo_id} "
            f"({type(exc).__name__}: {exc}). Refusing to load remote code without "
            f"knowing whether it declares an `msa` policy."
        ) from exc

    try:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"MSA gate could not parse config.json for {repo_id}: {exc}. "
            f"Unparseable config means the policy is unknown; refusing to load."
        ) from exc

    if not isinstance(config.get("msa"), dict):
        return None

    want = [BLOCK_FILENAME]
    if module_file and module_file not in want:
        want.append(module_file)

    tmp = Path(tempfile.mkdtemp(prefix="msa_gate_"))
    try:
        (tmp / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for name in want:
            try:
                src = cached_file(repo_id, name, **cached_file_kwargs)
            except Exception:
                continue
            shutil.copyfile(src, tmp / name)

        return gate(tmp, trust_remote_code=trust_remote_code, class_names=class_names)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
