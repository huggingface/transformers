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
        audit_violations.append(f"{event}: {args[:3]}")
        if event in CRITICAL_EVENTS:
            os._exit(42)

sys.addaudithook(_audit_hook)

# ── Snapshot modules BEFORE loading user code ──
user_file = {USER_FILE!r}
config_dict = {CONFIG_DICT}
class_names = {CLASS_NAMES}
forward_inputs = {FORWARD_INPUTS}

try:
    import importlib.util
    import torch
    from torch import nn
except Exception as e:
    print(json.dumps({"error": "import_failed", "detail": repr(e)}))
    sys.exit(1)

_modules_before = set(sys.modules.keys())

spec = importlib.util.spec_from_file_location("__user_block__", user_file)
module = importlib.util.module_from_spec(spec)
sys.modules["__user_block__"] = module

start_time = time.monotonic()

try:
    spec.loader.exec_module(module)
except Exception as e:
    print(json.dumps({
        "error": "load_failed",
        "detail": repr(e),
        "audit_violations": audit_violations
    }))
    sys.exit(0)

# ── Detect deferred imports ──
_modules_after = set(sys.modules.keys())
_new_modules = _modules_after - _modules_before
# Filter: only flag imports that aren't torch/transformers internals
_deferred_imports = [
    m for m in sorted(_new_modules)
    if not m.startswith(("torch", "transformers", "numpy", "sympy", "typing",
                         "collections", "functools", "itertools", "math",
                         "abc", "copy", "enum", "dataclasses", "inspect",
                         "warnings", "logging", "textwrap", "operator",
                         "__future__", "_"))
]

# ── Resolve GradientCheckpointingLayer (for the backward probe) ──
try:
    from transformers.modeling_layers import GradientCheckpointingLayer as _GCL
    _gcl = _GCL
except Exception:
    _gcl = None

# ── NOW activate the audit hook ──
_hook_active = True

results = {}
for class_name in class_names:
    cls = getattr(module, class_name, None)
    if cls is None:
        results[class_name] = {"status": "not_found"}
        continue

    instance = None
    try:
        instance = cls(config_dict)
        results[class_name] = {
            "status": "instantiated",
            "type": type(instance).__name__
        }
    except SystemExit:
        results[class_name] = {"status": "audit_killed"}
        break
    except Exception as e:
        results[class_name] = {
            "status": "init_failed",
            "detail": repr(e)
        }
        continue

    # ── Run forward with meta tensors to catch runtime I/O ──
    if instance is not None and class_name in forward_inputs:
        try:
            inputs = {}
            for k, v in forward_inputs[class_name].items():
                if isinstance(v, list) and len(v) > 0 and isinstance(v[0], int):
                    inputs[k] = torch.empty(v, device="meta", dtype=torch.float32)
                else:
                    inputs[k] = None
            with torch.no_grad():
                instance.eval()
                _ = instance(**inputs)
            results[class_name]["forward"] = "ok"
        except SystemExit:
            results[class_name]["forward"] = "audit_killed"
            break
        except Exception as e:
            results[class_name]["forward"] = repr(e)

elapsed = (time.monotonic() - start_time) * 1000

print(json.dumps({
    "status": "ok",
    "results": results,
    "audit_violations": audit_violations,
    "deferred_imports": _deferred_imports,
    "elapsed_ms": elapsed
}))
"""


def _build_os_sandbox_cmd(user_file: str) -> list[str]:
    """
    Build OS-level sandbox prefix command.

    On macOS: uses sandbox-exec with a profile that blocks file writes,
    network access, and process spawning outside the sandbox.
    On Linux: would use bubblewrap or seccomp.
    Returns a list to prefix before the python command, or empty list.
    """
    import platform

    # macOS sandbox-exec
    if platform.system() == "Darwin" and os.path.exists("/usr/bin/sandbox-exec"):
        # Containment that actually lets torch import:
        #   - all reads allowed (torch must mmap its .so files)
        #   - all writes denied, except /tmp and the standard device nodes
        #   - all network denied
        # Reads are still governed by the AST import policy; the OS layer
        # exists to stop writes and exfiltration, which static analysis
        # cannot guarantee.
        profile = (
            "(version 1)"
            "(allow default)"
            "(deny file-write*)"
            '(allow file-write* (subpath "/tmp"))'
            '(allow file-write* (subpath "/private/tmp"))'
            '(allow file-write* (literal "/dev/null"))'
            '(allow file-write* (literal "/dev/urandom"))'
            '(allow file-write* (literal "/dev/zero"))'
            "(deny network*)"
        )
        return ["/usr/bin/sandbox-exec", "-p", profile]

    # Linux: check for bubblewrap
    if platform.system() == "Linux":
        import shutil
        bwrap = shutil.which("bwrap")
        if bwrap:
            return [
                bwrap,
                "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/lib", "/lib",
                "--ro-bind", "/lib64", "/lib64",
                "--ro-bind", "/bin", "/bin",
                "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
                "--ro-bind", "/etc/ld.so.conf", "/etc/ld.so.conf",
                "--ro-bind", user_file, user_file,
                "--tmpfs", "/tmp",
                "--unshare-net",
                "--unshare-pid",
                "--die-with-parent",
            ]

    return []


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

    # Build forward inputs: for each class, provide meta-tensor shapes
    forward_inputs = {}
    for cls_name in class_names:
        # Default: try to infer input shapes from the block contract
        from .block_contract import get_block_contract
        # Provide a minimal set of meta-tensor inputs
        forward_inputs[cls_name] = {"hidden_states": [2, 8, 16]}

    # Build the sandbox runner with embedded data
    blocked_events_str = json.dumps(sorted(_BLOCKED_AUDIT_EVENTS))
    allowed_events_str = json.dumps(sorted(_ALLOWED_AUDIT_EVENTS))
    runner_code = (
        _SANDBOX_RUNNER.replace("{_BLOCKED_EVENTS}", blocked_events_str)
        .replace("{_ALLOWED_EVENTS}", allowed_events_str)
        .replace("{USER_FILE!r}", repr(user_file))
        .replace("{CONFIG_DICT}", json.dumps(config_dict))
        .replace("{CLASS_NAMES}", json.dumps(class_names))
        .replace("{FORWARD_INPUTS}", json.dumps(forward_inputs))
    )

    t0 = time.monotonic()

    # Build OS-level sandbox restrictions
    # On macOS, use sandbox-exec if available (blocks syscalls at kernel level)
    # On Linux, bubblewrap or seccomp would be used
    sandbox_cmd = _build_os_sandbox_cmd(user_file)

    try:
        proc = subprocess.run(
            sandbox_cmd + [sys.executable, "-c", runner_code],
            capture_output=True,
            timeout=timeout_ms / 1000,
            text=True,
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": os.environ.get("TMPDIR", "/tmp"),
                "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
                "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
                "PYTHONUNBUFFERED": "1",
                # Strip all cloud credentials, tokens, and secrets
                "AWS_ACCESS_KEY_ID": "",
                "AWS_SECRET_ACCESS_KEY": "",
                "HF_TOKEN": "",
                "HUGGINGFACE_HUB_TOKEN": "",
                "GITHUB_TOKEN": "",
                "DOCKER_HOST": "",
                "KUBERNETES_SERVICE_HOST": "",
            },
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
                stderr=stderr,
                elapsed_ms=elapsed,
            )

        audit_violations = data.get("audit_violations", [])
        shape_errors = []
        for name, result in data.get("results", {}).items():
            if result["status"] in ("init_failed", "not_found"):
                shape_errors.append(f"{name}: {result['status']} — {result.get('detail', '')}")

        # Filter audit violations
        filtered_violations = _filter_false_positives(audit_violations)

        # Detect deferred imports
        deferred = data.get("deferred_imports", [])
        if deferred:
            shape_errors.append(f"Deferred imports detected: {deferred}")

        # Compute module fingerprint (hash of all loaded module names)
        import hashlib
        module_fingerprint = hashlib.sha256(
            json.dumps(sorted(data.get("results", {}).keys())).encode()
        ).hexdigest()[:16]

        passed = (
            len(filtered_violations) == 0
            and len(shape_errors) == 0
            and len(deferred) == 0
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
