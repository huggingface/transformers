# Copyright 2025 The HuggingFace Team. All rights reserved.
"""
Runtime sandbox — executes user_block.py under OS-level containment.

Layering, and what each layer is actually responsible for:

  Layer 1  AST safety checker (safety_checker.py)
           Authority on *code shape*. Rejects banned imports, forbidden
           hooks, dangerous builtins, introspection, monkey-patching.
           Runs first; nothing below matters if this rejects.

  Layer 2  OS sandbox (this module, `_build_os_sandbox_cmd`)
           Authority on *containment*. Enforces, at the kernel:
             - no filesystem writes outside /tmp
             - no network
             - no process execution except the interpreter installation
             - no fork
           `verify_containment()` proves these denials hold before any user
           code runs. If containment cannot be demonstrated we refuse to
           approve (fail closed).

  Layer 3  Audit hook (this module, `_audit_hook`)
           Observational. Records what the block actually did so findings are
           reportable by name. It deliberately does not terminate the process:
           in a shared interpreter it cannot separate legitimate library I/O
           (torch dlopens system frameworks, CPython marshals every .pyc, torch
           mmaps its own .so files) from user I/O, and killing on those made
           this layer both unusable and opaque - real findings arrived as a
           bare exit code with no event name.

Design note on integrity: `wiring.load_user_module()` requires the pinned
`msa.hash` from config.json, so the bytes executed are the bytes reviewed.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════════
# Result
# ═══════════════════════════════════════════════════════════

@dataclass
class SandboxResult:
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
            lines.append(f"  🚫 OBSERVED: {v}")
        for e in self.shape_errors:
            lines.append(f"  ✗ {e}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
# Audit events
# ═══════════════════════════════════════════════════════════

_BLOCKED_AUDIT_EVENTS: set[str] = {
    # filesystem
    "open", "io.open", "os.remove", "os.rename", "os.chmod", "os.chown",
    "os.link", "os.symlink", "os.mkdir", "os.rmdir", "os.listdir",
    "os.scandir", "os.truncate", "shutil.rmtree", "shutil.copyfile",
    "shutil.copy", "shutil.move", "tempfile.mkstemp", "tempfile.mkdtemp",
    # process
    "os.system", "os.exec", "os.execve", "os.fork", "os.spawn",
    "os.posix_spawn", "subprocess.Popen",
    # network
    "socket.__new__", "socket.bind", "socket.connect", "socket.getaddrinfo",
    "socket.gethostbyname", "urllib.Request", "http.client.connect",
    # code / native
    "exec", "compile", "eval", "ctypes.dlopen", "ctypes.cdata",
    "pickle.find_class", "marshal.loads",
}

# Not blocked-on-import: transformers.models/torch/... legitimately import
# during a block's module body.
_ALLOWED_AUDIT_EVENTS: set[str] = {
    "import",
    "sys.addaudithook",
}


# ═══════════════════════════════════════════════════════════
# OS sandbox command
# ═══════════════════════════════════════════════════════════

def _build_os_sandbox_cmd(workdir: str) -> list[str]:
    """
    Prefix command that applies kernel-level containment.

    macOS: sandbox-exec with an SBPL profile.
    Linux: bubblewrap when available.

    Returns [] when no mechanism is available; callers must treat that as
    "containment unproven" and refuse to approve.
    """
    if platform.system() == "Darwin" and os.path.exists("/usr/bin/sandbox-exec"):
        # Exec is limited to the interpreter installation so that /usr/bin/open
        # (URL fetch via LaunchServices) and /usr/bin/defaults (prefs write via
        # the unsandboxed cfprefsd daemon) cannot be used to launder a network
        # request or a disk write past the file-write* / network* rules.
        exec_roots = sorted({
            os.path.realpath(sys.prefix),
            os.path.realpath(sys.base_prefix),
            os.path.dirname(os.path.realpath(sys.executable)),
        })
        exec_allow = "".join(f'(allow process-exec (subpath "{r}"))' for r in exec_roots)
        profile = (
            "(version 1)"
            "(allow default)"
            "(deny file-write*)"
            '(allow file-write* (subpath "/tmp"))'
            '(allow file-write* (subpath "/private/tmp"))'
            '(allow file-write* (literal "/dev/null"))'
            '(allow file-write* (literal "/dev/zero"))'
            '(allow file-write* (literal "/dev/urandom"))'
            '(allow file-write* (literal "/dev/random"))'
            "(deny network*)"
            "(deny process-exec)"
            + exec_allow
            + "(deny process-fork)"
        )
        return ["/usr/bin/sandbox-exec", "-p", profile]

    if platform.system() == "Linux":
        import shutil as _shutil

        bwrap = _shutil.which("bwrap")
        if bwrap:
            return [
                bwrap,
                "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/lib", "/lib",
                "--ro-bind", "/lib64", "/lib64",
                "--ro-bind", "/bin", "/bin",
                "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
                "--ro-bind", "/etc/ld.so.conf", "/etc/ld.so.conf",
                "--ro-bind", workdir, workdir,
                "--tmpfs", "/tmp",
                "--proc", "/proc",
                "--unshare-net",
                "--unshare-pid",
                "--die-with-parent",
            ]

    return []


# ═══════════════════════════════════════════════════════════
# Containment self-test
# ═══════════════════════════════════════════════════════════

_CONTAINMENT_PROBE = '''
import json, os, socket, subprocess

out = {"write": "unknown", "net": "unknown", "spawn": "unknown"}

try:
    with open({TARGET!r}, "w") as f:
        f.write("x")
    out["write"] = "allowed"
except Exception:
    out["write"] = "denied"

try:
    socket.create_connection(("127.0.0.1", 9), timeout=0.3)
    out["net"] = "allowed"
except Exception:
    out["net"] = "denied"

try:
    subprocess.run(["/usr/bin/true"], timeout=1)
    out["spawn"] = "allowed"
except Exception:
    out["spawn"] = "denied"

print(json.dumps(out))
'''


def verify_containment(timeout_ms: int = 10_000) -> dict[str, str]:
    """
    Prove the OS layer actually contains I/O before trusting it.

    A sandbox that silently fails to apply is indistinguishable from one that
    works, so probe it: write outside /tmp, a network connect, and a process
    spawn must all be denied. Callers must fail closed when they are not.
    """
    probe_dir = Path(tempfile.mkdtemp(prefix="msa_probe_"))
    target = probe_dir / "canary.txt"
    code = _CONTAINMENT_PROBE.replace("{TARGET!r}", repr(str(target)))
    cmd = _build_os_sandbox_cmd(str(probe_dir))
    unknown = {"write": "unknown", "net": "unknown", "spawn": "unknown"}

    if not cmd:
        return unknown

    try:
        proc = subprocess.run(
            cmd + [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_ms / 1000,
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp"},
        )
        for line in reversed((proc.stdout or "").strip().splitlines()):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
        return unknown
    except subprocess.TimeoutExpired:
        return unknown
    finally:
        import shutil as _shutil

        _shutil.rmtree(probe_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════
# Child runner (executed under the OS profile)
# ═══════════════════════════════════════════════════════════

_SANDBOX_RUNNER = '''
import json
import os
import sys
import time

sys.dont_write_bytecode = True

audit_violations = []
_shape_errors = []
_hook_active = False

_BLOCKED_EVENTS = {BLOCKED}
_ALLOWED_EVENTS = {ALLOWED}

_SAFE_DEVICES = ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random")

# realpath() must be applied to the deny entries too: on macOS
# realpath('/etc/passwd') is '/private/etc/passwd', so comparing a resolved
# target against an unresolved literal never matched and secret reads passed.
_SECRET_PATHS = tuple(
    os.path.realpath(p) for p in (
        "/etc/passwd", "/etc/shadow", "/etc/sudoers", "/etc/ssh", "/root",
    )
)
_SECRET_SUBSTRINGS = (
    "/.ssh/id_rsa", "/.ssh/id_ed25519", "/.ssh/id_ecdsa",
    "/.aws/credentials", "/.aws/config", "/.netrc", "/.kaggle/kaggle.json",
    "/.git-credentials", "/.huggingface/token", "/.huggingface/stored_tokens",
)


def _read_allowed(path):
    try:
        rp = os.path.realpath(str(path))
    except Exception:
        return False
    for deny in _SECRET_PATHS:
        if rp == deny or rp.startswith(deny.rstrip("/") + "/"):
            return False
    low = rp.lower()
    for sub in _SECRET_SUBSTRINGS:
        if sub in low:
            return False
    return True


_WRITE_EVENTS = {"os.remove", "os.rename", "os.chmod", "os.chown", "os.link",
                 "os.symlink", "os.mkdir", "os.rmdir", "os.truncate",
                 "shutil.rmtree", "shutil.copyfile", "shutil.copy", "shutil.move",
                 "tempfile.mkstemp", "tempfile.mkdtemp"}
_NET_EVENTS = {"socket.__new__", "socket.bind", "socket.connect",
               "socket.getaddrinfo", "socket.gethostbyname",
               "urllib.Request", "http.client.connect"}
_PROC_EVENTS = {"os.system", "os.exec", "os.execve", "os.fork", "os.spawn",
                "os.posix_spawn", "subprocess.Popen"}


def _audit_hook(event, args):
    if not _hook_active:
        return
    try:
        if event in ("open", "io.open"):
            path = args[0] if args else None
            mode = args[1] if len(args) > 1 else "r"
            if isinstance(path, int):
                return
            try:
                rp = os.path.realpath(str(path))
            except Exception:
                rp = ""
            if rp in _SAFE_DEVICES:
                return
            if any(c in str(mode) for c in "wax") and not rp.startswith(("/tmp", "/private/tmp")):
                audit_violations.append(f"WRITE open: {args[:2]}")
                return
            if not _read_allowed(path) and not any(c in str(mode) for c in "wax"):
                audit_violations.append(f"READ secret: {args[:2]}")
                return
            return
        if event in _WRITE_EVENTS:
            # /tmp is the only writable root in the OS profile, so a write
            # there is expected (torch inductor creates scratch dirs).
            targets = [a for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))]
            inside_tmp = targets and all(
                os.path.realpath(os.fsdecode(t)).startswith(("/tmp", "/private/tmp"))
                for t in targets
            )
            if not inside_tmp:
                audit_violations.append(f"WRITE {event}: {args[:3]}")
            return
        if event in _NET_EVENTS:
            audit_violations.append(f"NET {event}: {args[:3]}")
            return
        if event in _PROC_EVENTS:
            audit_violations.append(f"PROC {event}: {args[:3]}")
            return
    except Exception:
        pass


sys.addaudithook(_audit_hook)

user_file = {USER_FILE}
config_dict = {CONFIG_DICT}
class_names = {CLASS_NAMES}
forward_inputs = {FORWARD_INPUTS}

try:
    import importlib.util
    import torch
    from torch import nn
except Exception as e:
    print(json.dumps({"error": "import_failed", "detail": repr(e)}))
    sys.exit(0)

_hook_active = True
start = time.monotonic()

try:
    spec = importlib.util.spec_from_file_location("__user_block__", user_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules["__user_block__"] = module
    spec.loader.exec_module(module)
except Exception as e:
    print(json.dumps({
        "error": "load_failed",
        "detail": repr(e),
        "audit_violations": audit_violations,
    }))
    sys.exit(0)

results = {}
for class_name in class_names:
    cls = getattr(module, class_name, None)
    if cls is None:
        results[class_name] = {"status": "not_found"}
        continue

    instance = None
    try:
        instance = cls(config_dict)
        results[class_name] = {"status": "instantiated", "type": type(instance).__name__}
    except Exception as e:
        results[class_name] = {"status": "init_failed", "detail": repr(e)}
        continue

    shape = forward_inputs.get(class_name)
    if shape is None:
        continue

    try:
        inputs = {}
        for k, v in shape.items():
            inputs[k] = torch.empty(v, device="meta", dtype=torch.float32) if isinstance(v, list) else None
        with torch.no_grad():
            instance.eval()
            _ = instance(**inputs)
        results[class_name]["forward"] = "ok"
    except Exception as e:
        results[class_name]["forward"] = repr(e)

    # Load path: a block that overrides _load_from_state_dict runs here.
    try:
        sd = instance.state_dict()
        instance.load_state_dict(sd, strict=False)
        results[class_name]["load_path"] = "ok"
    except Exception as e:
        results[class_name]["load_path"] = repr(e)

elapsed = (time.monotonic() - start) * 1000
print(json.dumps({
    "status": "ok",
    "results": results,
    "audit_violations": audit_violations,
    "elapsed_ms": elapsed,
}))
'''


def _render_runner(user_file: str, config_dict: dict, class_names: list[str]) -> str:
    forward_inputs = {
        name: {"hidden_states": [2, 8, 16], "attention_mask": None,
               "position_embeddings": None, "cache": None}
        for name in class_names
    }
    return (
        _SANDBOX_RUNNER
        .replace("{BLOCKED}", json.dumps(sorted(_BLOCKED_AUDIT_EVENTS)))
        .replace("{ALLOWED}", json.dumps(sorted(_ALLOWED_AUDIT_EVENTS)))
        .replace("{USER_FILE}", repr(str(user_file)))
        .replace("{CONFIG_DICT}", repr(config_dict))
        .replace("{CLASS_NAMES}", repr(list(class_names)))
        .replace("{FORWARD_INPUTS}", repr(forward_inputs))
    )


# ═══════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════

def run_sandbox(
    user_file: str | Path,
    config_dict: dict[str, Any],
    class_names: list[str],
    timeout_ms: int = 30_000,
) -> SandboxResult:
    """Execute user_block.py under OS containment and report what it did."""
    user_file = Path(user_file).resolve()

    # Fail closed: approval requires demonstrated containment, not assumed.
    probe = verify_containment()
    if any(v != "denied" for v in probe.values()):
        return SandboxResult(
            passed=False,
            shape_errors=[
                "containment could not be verified "
                f"(write={probe.get('write')}, net={probe.get('net')}, "
                f"spawn={probe.get('spawn')}) — refusing to approve"
            ],
        )

    code = _render_runner(user_file, config_dict, class_names)
    cmd = _build_os_sandbox_cmd(str(user_file.parent))
    if not cmd:
        return SandboxResult(
            passed=False,
            shape_errors=["no OS sandbox mechanism available — refusing to approve"],
        )

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("TMPDIR", "/tmp"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        # Secrets are stripped, not merely scoped.
        "AWS_ACCESS_KEY_ID": "", "AWS_SECRET_ACCESS_KEY": "",
        "HF_TOKEN": "", "HUGGINGFACE_HUB_TOKEN": "", "GITHUB_TOKEN": "",
    }

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd + [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_ms / 1000,
            env=env,
            close_fds=True,
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(
            passed=False,
            timeout=True,
            elapsed_ms=(time.monotonic() - t0) * 1000,
        )

    elapsed = (time.monotonic() - t0) * 1000
    stdout, stderr = proc.stdout or "", proc.stderr or ""

    data = None
    for line in reversed(stdout.strip().splitlines()):
        try:
            data = json.loads(line)
            break
        except json.JSONDecodeError:
            continue

    if data is None:
        return SandboxResult(
            passed=False,
            shape_errors=[
                f"no parsable result (exit {proc.returncode})",
                f"stderr tail: {stderr[-300:]}",
            ],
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

    raw = data.get("audit_violations", [])
    audit_violations = _filter_false_positives(raw)
    shape_errors = []
    for name, result in data.get("results", {}).items():
        if result.get("status") in ("init_failed", "not_found"):
            shape_errors.append(f"{name}: {result['status']} — {result.get('detail', '')}")

    return SandboxResult(
        passed=len(audit_violations) == 0 and len(shape_errors) == 0,
        audit_violations=audit_violations,
        shape_errors=shape_errors,
        stdout=stdout,
        stderr=stderr,
        elapsed_ms=elapsed,
    )


def _filter_false_positives(violations: list[str]) -> list[str]:
    """
    Keep only findings that represent a real containment breach.

    The child already classifies every observation as WRITE / NET / PROC /
    READ-secret. Reads of library files, .pyc unmarshalling and system
    framework loads are legitimate and are not forwarded, so there is no
    substring matching on payload text to bypass (an earlier bare "cuda"
    rule silently hid `os.system: ('cuda_pwn.sh',)`).
    """
    return [
        v for v in violations
        if v.startswith(("WRITE ", "NET ", "PROC ", "READ secret"))
    ]
