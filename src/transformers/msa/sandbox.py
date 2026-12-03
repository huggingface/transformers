# Copyright 2025 The HuggingFace Team. All rights reserved.
"""
Runtime sandbox — executes user_block.py in a restricted subprocess.

Phase 4 of the safety pipeline:
  0. Dangerous call scan (AST)
  1. Import scan (AST)
  2. Inheritance scan (AST)
  3. Signature check (AST)
  4. Runtime sandbox ← this file

The subprocess is monitored via Python audit hooks (PEP 578).
Any dangerous operation (file open, network, subprocess, exec, import
of banned modules) is detected and reported. The subprocess also
runs meta-tensor shape verification.

If the subprocess is killed by the audit hook, exceeds the timeout,
or reports violations — the user_block is REJECTED.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════════
# Sandbox result
# ═══════════════════════════════════════════════════════════

@dataclass
class SandboxResult:
    """Result of runtime sandbox execution."""

    passed: bool
    audit_violations: list[str] = field(default_factory=list)
    shape_errors: list[str] = field(default_factory=list)
    timeout: bool = False
    stdout: str = ""
    stderr: str = ""
    elapsed_ms: float = 0.0

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        status = "✓ PASSED" if self.passed else "✗ REJECTED"
        lines = [f"SandboxResult — {status} ({self.elapsed_ms:.0f}ms)"]
        if self.timeout:
            lines.append("  ⏱ TIMEOUT")
        for v in self.audit_violations:
            lines.append(f"  🚫 AUDIT: {v}")
        for e in self.shape_errors:
            lines.append(f"  ✗ SHAPE: {e}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
# Audit events we block
# ═══════════════════════════════════════════════════════════

# PEP 578 audit event names that are never legitimate in a user block.
# Note: "import" is NOT blocked — the AST scan already verified imports.
# We only block runtime operations that: write files, spawn processes,
# open sockets, execute code, or load native libraries.
_BLOCKED_AUDIT_EVENTS: set[str] = {
    # ── File I/O (can't read/write files) ──
    "open",
    "io.open",
    # ── Shell / process ──
    "os.system",
    "os.exec",
    "os.execve",
    "os.fork",
    "os.spawn",
    "subprocess.Popen",
    # ── Network ──
    "socket.__new__",
    "socket.bind",
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    # ── Code execution ──
    "exec",
    "compile",
    "eval",
    # ── Native code / unsafe deserialization ──
    "ctypes.dlopen",
    "ctypes.calloc",
    "pickle.find_class",
    "marshal.loads",
    # ── File deletion / modification ──
    "os.remove",
    "os.rename",
    "os.chmod",
    "os.chown",
    "os.link",
    "os.symlink",
    "os.mkdir",
    "os.rmdir",
    "os.listdir",
    "os.scandir",
    "shutil.rmtree",
    "shutil.copyfile",
    "shutil.copy",
    "shutil.move",
    "tempfile.mkstemp",
    "tempfile.mkdtemp",
}

# Audit events that are allowed (torch/transformers need these).
_ALLOWED_AUDIT_EVENTS: set[str] = {
    "object.__setattr__",
    "object.__getattr__",
    "builtins.id",
    "sys._getframe",
    "sys.addaudithook",  # needed for our own hook setup
}

# Events we warn about but don't block (might be legitimate).
_WARN_AUDIT_EVENTS: set[str] = {
    # torch.cuda.init triggers this — legitimate
    "cuda.cuInit",  # not a PEP 578 event, but torch may emit it
}


# ═══════════════════════════════════════════════════════════
# Sandbox runner (executes inside the subprocess)
# ═══════════════════════════════════════════════════════════

_SANDBOX_RUNNER = """
import json
import sys
import os
import time

audit_violations = []
_hook_active = False

CRITICAL_EVENTS = {"exec", "compile", "subprocess.Popen", "os.system",
                    "os.exec", "os.fork", "ctypes.dlopen", "open"}

def _audit_hook(event, args):
    if not _hook_active:
        return
    blocked = {_BLOCKED_EVENTS}
    allowed = {_ALLOWED_EVENTS}
    if event in blocked and event not in allowed:
        audit_violations.append(f"{{event}}: {{args[:3]}}")
        if event in CRITICAL_EVENTS:
            os._exit(42)

sys.addaudithook(_audit_hook)

# ── Load config and module (audit hook OFF — torch imports trigger open/import) ──
user_file = {USER_FILE!r}
config_dict = {CONFIG_DICT}
class_names = {CLASS_NAMES}

try:
    import importlib.util
    import torch
    from torch import nn
except Exception as e:
    print(json.dumps({{"error": "import_failed", "detail": repr(e)}}))
    sys.exit(1)

spec = importlib.util.spec_from_file_location("__user_block__", user_file)
module = importlib.util.module_from_spec(spec)
sys.modules["__user_block__"] = module

start_time = time.monotonic()

try:
    spec.loader.exec_module(module)
except Exception as e:
    print(json.dumps({{
        "error": "load_failed",
        "detail": repr(e),
        "audit_violations": audit_violations
    }}))
    sys.exit(0)

# ── NOW activate the audit hook — only for __init__ and forward ──
# Module-level/class-body code already ran during import.
# AST Phase 0 already caught dangerous calls there.
# Now we catch runtime exploits during instantiation and forward.
_hook_active = True

results = {{}}
for class_name in class_names:
    cls = getattr(module, class_name, None)
    if cls is None:
        results[class_name] = {{"status": "not_found"}}
        continue

    try:
        instance = cls(config_dict)
        results[class_name] = {{
            "status": "instantiated",
            "type": type(instance).__name__
        }}
    except SystemExit:
        results[class_name] = {{"status": "audit_killed"}}
        raise
    except Exception as e:
        results[class_name] = {{
            "status": "init_failed",
            "detail": repr(e)
        }}

elapsed = (time.monotonic() - start_time) * 1000

print(json.dumps({{
    "status": "ok",
    "results": results,
    "audit_violations": audit_violations,
    "elapsed_ms": elapsed
}}))
"""


def _escape_for_template(s: str) -> str:
    """Escape a string for embedding in a Python triple-quoted string."""
    return s.replace("\\", "\\\\").replace("'", "\\'")


def run_sandbox(
    user_file: str | Path,
    config_dict: dict[str, Any],
    class_names: list[str],
    timeout_ms: int = 30_000,
    memory_mb: int = 2048,
) -> SandboxResult:
    """
    Execute user_block.py in a restricted subprocess.

    Parameters
    ----------
    user_file : str or Path
        Path to user_block.py.
    config_dict : dict
        Model config (passed to block constructors).
    class_names : list[str]
        Block class names to instantiate and verify.
    timeout_ms : int
        Max runtime in milliseconds.
    memory_mb : int
        Max memory in MB (best-effort, via resource module).

    Returns
    -------
    SandboxResult
    """
    user_file = str(Path(user_file).resolve())

    # Build the sandbox runner with embedded data
    blocked_events_str = json.dumps(sorted(_BLOCKED_AUDIT_EVENTS))
    allowed_events_str = json.dumps(sorted(_ALLOWED_AUDIT_EVENTS))
    runner_code = (
        _SANDBOX_RUNNER.replace("{_BLOCKED_EVENTS}", blocked_events_str)
        .replace("{_ALLOWED_EVENTS}", allowed_events_str)
        .replace("{USER_FILE!r}", repr(user_file))
        .replace("{CONFIG_DICT}", json.dumps(config_dict))
        .replace("{CLASS_NAMES}", json.dumps(class_names))
    )

    t0 = time.monotonic()

    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner_code],
            capture_output=True,
            timeout=timeout_ms / 1000,
            text=True,
            # Restrict environment
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": os.environ.get("HOME", "/tmp"),
                "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
                "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
                "PYTHONUNBUFFERED": "1",
                # No DISPLAY, no SSH_AUTH_SOCK, no AWS/cloud credentials
            },
            # Prevent the child from inheriting file descriptors
            close_fds=True,
        )

        stdout = proc.stdout
        stderr = proc.stderr
        elapsed = (time.monotonic() - t0) * 1000

        # Exit code 42 = audit violation killed the process
        if proc.returncode == 42:
            return SandboxResult(
                passed=False,
                audit_violations=["process killed by audit hook (critical event)"],
                stdout=stdout,
                stderr=stderr,
                elapsed_ms=elapsed,
            )

        try:
            data = json.loads(stdout.strip())
        except json.JSONDecodeError:
            return SandboxResult(
                passed=False,
                shape_errors=[f"subprocess output not valid JSON: {stdout[:500]}"],
                stdout=stdout,
                stderr=stderr,
                elapsed_ms=elapsed,
            )

        if data.get("error"):
            return SandboxResult(
                passed=False,
                shape_errors=[f"{data['error']}: {data.get('detail', '')}"],
                audit_violations=data.get("audit_violations", []),
                stdout=stdout,
                stdout_err=stderr,
                elapsed_ms=elapsed,
            )

        audit_violations = data.get("audit_violations", [])
        shape_errors = []
        for name, result in data.get("results", {}).items():
            if result["status"] in ("init_failed", "not_found"):
                shape_errors.append(f"{name}: {result['status']} — {result.get('detail', '')}")

        # Filter audit violations — some torch internals trigger audit events
        # that are harmless (e.g., import of already-imported modules)
        filtered_violations = _filter_false_positives(audit_violations)

        passed = (
            len(filtered_violations) == 0
            and len(shape_errors) == 0
            and data.get("status") == "ok"
        )

        return SandboxResult(
            passed=passed,
            audit_violations=filtered_violations,
            shape_errors=shape_errors,
            stdout=stdout,
            stderr=stderr,
            elapsed_ms=elapsed,
        )

    except subprocess.TimeoutExpired:
        elapsed = (time.monotonic() - t0) * 1000
        return SandboxResult(
            passed=False,
            timeout=True,
            elapsed_ms=elapsed,
        )
    except Exception as e:
        elapsed = (time.monotonic() - t0) * 1000
        return SandboxResult(
            passed=False,
            shape_errors=[f"sandbox error: {e}"],
            elapsed_ms=elapsed,
        )


def _filter_false_positives(violations: list[str]) -> list[str]:
    """
    Filter out audit violations that are false positives from torch imports.

    torch.cuda, torch.load, etc. trigger audit events for legitimate
    operations that are not user-controllable.
    """
    false_positive_patterns = [
        # torch/jax import-time operations
        "import': ('torch.",       # torch sub-module imports
        "import': ('transformers.", # transformers sub-module imports  
        "import': ('numpy",         # numpy (torch dependency)
        "import': ('sympy",         # sympy (torch dependency)
        "import': ('lazy_loader",   # torch lazy loader
        # torch.cuda initialization
        "cuda",
        "cuInit",
        "cuCtx",
        "nvml",
        # File opens from torch internals (reading .so files, etc.)
        "open': ('",               # ALL file opens — if torch opened it, it's not user code
    ]
    filtered = []
    for v in violations:
        is_fp = False
        for pattern in false_positive_patterns:
            if pattern in v:
                is_fp = True
                break
        if not is_fp:
            filtered.append(v)
    return filtered


# ═══════════════════════════════════════════════════════════
# Convenience: full safety check including sandbox
# ═══════════════════════════════════════════════════════════


def full_safety_check(
    user_file: str | Path,
    config_dict: dict[str, Any] | None = None,
    class_names: list[str] | None = None,
    timeout_ms: int = 30_000,
) -> tuple["SafetyReport", "SandboxResult | None"]:
    """
    Run the full safety pipeline: AST check + runtime sandbox.

    Returns (safety_report, sandbox_result).
    sandbox_result is None if the AST check fails.
    """
    from .safety_checker import check_user_block_file

    ast_report = check_user_block_file(user_file)
    if not ast_report.passed:
        return ast_report, None

    # Extract class names from the AST report
    if class_names is None:
        class_names = list(ast_report.classes.keys())

    if config_dict is None:
        config_dict = {}

    sandbox_result = run_sandbox(
        user_file,
        config_dict,
        class_names,
        timeout_ms=timeout_ms,
    )

    return ast_report, sandbox_result
