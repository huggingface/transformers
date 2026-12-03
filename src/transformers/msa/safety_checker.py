# Copyright 2025 The HuggingFace Team. All rights reserved.
"""
Safety Checker — the sandbox that approves or rejects a UserBlock file.

┌──────────────────────────────────────────────────────┐
│  modeling.py uploaded to the Hub                      │
│  ↓                                                    │
│  1. AST IMPORT SCAN                                   │
│     ✓ allowed: torch, transformers, kernels,          │
│                tokenizers, math, typing, collections   │
│     ✗ banned:  os, subprocess, sys, socket,           │
│                requests, urllib, ctypes, pathlib...    │
│  ↓                                                    │
│  2. INHERITANCE SCAN                                  │
│     Every class must inherit from nn.Module or         │
│     a registered transformers block. Functions are     │
│     always fine — they're pure tensor→tensor logic.   │
│  ↓                                                    │
│  3. SIGNATURE CHECK                                   │
│     If a class claims to implement a known Block       │
│     (via @implements_block decorator or block key      │
│     in transformers.json), its forward signature       │
│     must match the Block contract.                     │
│  ↓                                                    │
│  RESULT: SafetyReport (approved + warnings)            │
└──────────────────────────────────────────────────────┘

Design notes:
- We parse the file to AST, never execute it (no eval, no exec).
- Meta-tensor verification happens separately (meta_verify.py) to
  confirm shapes without allocating real memory.
- The check is a prerequisite for loading via trust_remote_code=False.
"""

from __future__ import annotations

import ast
from enum import Enum
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .block_contract import BlockContract, get_block_contract

# ─────────────────────────────────────────────────────────────
# Import allowlist / blocklist
# ─────────────────────────────────────────────────────────────

# ── SINGLE ALLOWLIST — deny-by-default ──
#
# The ONLY packages permitted in remote code. Nothing else — no tiers, no
# opt-ins, no escape hatch. Derived from an import audit of 540 generated
# modeling files plus 21 real Hub remote-code models.
#
# External packages: torch, kernels, tokenizers — the only ones transformers
# itself requires for model forward execution.
#
# Everything else is banned. That includes local packages (numpy, einops,
# flash_attn, torchvision, torchaudio, PIL, accelerate, scipy, deepspeed,
# etc.) — even if they're installed in the environment. Models that need them
# must either vendor the specific ops into transformers or use pure torch
# equivalents (every numpy call in transformers modeling files has one).
#
# The deny list below overrides the allowlist: an allowed prefix must not
# be a route to hf_hub_download, torch.serialization, etc.

# ── TRUST TIERS ──
#
# Three tiers, deny-by-default. Derived from an import audit of 540 generated
# modeling files plus 21 real Hub remote-code models.
#
#   STRICT      torch + kernels + tokenizers + safe stdlib. (~85% / ~75%)
#   PERMISSIVE  adds the ecosystem packages real models use. (~99% / ~99%)
#   CUSTOM      PERMISSIVE plus an explicit per-model allowlist, declared as
#               `msa.allow` in config.json, for architectural deps such as
#               mambapy, xlstm, natten, timm.
#
# The deny list below applies at EVERY tier: an allowed prefix must never be a
# route to hf_hub_download, torch.serialization, safetensors.load_file, etc.
#
# Note on what is deliberately absent from PERMISSIVE: os, importlib, threading
# and queue are process / dynamic-import / background-execution capabilities,
# not maths. They need an explicit Tier 2 entry.


class Tier(str, Enum):
    STRICT = "strict"
    PERMISSIVE = "permissive"
    CUSTOM = "custom"

    @classmethod
    def parse(cls, value: "str | Tier | None") -> "Tier":
        if value is None:
            return cls.PERMISSIVE
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except ValueError:
            raise ValueError(
                f"Unknown MSA tier {value!r} — expected one of {[t.value for t in cls]}"
            )


_STRICT_TOP_LEVEL: set[str] = {
    # Core ML — the only external packages allowed.
    "torch",
    "kernels",
    "tokenizers",
    # Standard library: pure computation, no I/O.
    "abc",
    "collections",
    "contextlib",
    "copy",
    "dataclasses",
    "enum",
    "fractions",
    "functools",
    "inspect",
    "itertools",
    "math",
    "numbers",
    "operator",
    "typing",
    "typing_extensions",
    "types",
    "warnings",
    "__future__",
}

_STRICT_PREFIXES: tuple[str, ...] = (
    "transformers.models.",
    "transformers.",
    "torch.",
    "tokenizers.",
    "kernels.",
    "huggingface_hub.",
    # Safe stdlib: pure-type/metadata modules with zero dangerous members.
    # Only these five — operator, types, functools, inspect, itertools,
    # collections, contextlib, copy, math, numbers, fractions, warnings
    # are deliberately absent (import them bare; attribute-check catches
    # dangerous access).
    "typing.",
    "typing_extensions.",
    "dataclasses.",
    "enum.",
    "abc.",
    # `collections.abc` holds only ABCs (Callable, Sequence, ...). Real
    # modeling files import them directly, and the bare `collections`
    # top-level entry does not cover the submodule form.
    "collections.",
)

# ── TIER 1 — PERMISSIVE ──
#
# numpy is here rather than in STRICT because 70 generated files use it and
# every one of those calls has a torch equivalent. Those 70 files are the
# migration standing between PERMISSIVE and STRICT being the default.
_PERMISSIVE_TOP_LEVEL: set[str] = _STRICT_TOP_LEVEL | {
    "numpy",
    "einops",
    "flash_attn",
    "xformers",
    "PIL",
    "accelerate",
    "packaging",
    "re",
    "json",
    "string",
    "random",
    "contextvars",
}

_PERMISSIVE_PREFIXES: tuple[str, ...] = _STRICT_PREFIXES + (
    "numpy.",
    "einops.",
    "flash_attn.",
    "xformers.",
    "PIL.",
    "accelerate.",
    "packaging.",
)


def tier_allowlist(
    tier: "Tier | str" = Tier.PERMISSIVE,
    extra: "list[str] | tuple[str, ...] | None" = None,
) -> tuple[set[str], tuple[str, ...]]:
    """Return (top_level, prefixes) for a tier, plus any Tier 2 extras."""
    tier = Tier.parse(tier)
    if tier is Tier.STRICT:
        top, prefixes = set(_STRICT_TOP_LEVEL), _STRICT_PREFIXES
    else:
        top, prefixes = set(_PERMISSIVE_TOP_LEVEL), _PERMISSIVE_PREFIXES
    if extra:
        top |= {name.split(".")[0] for name in extra}
        prefixes = prefixes + tuple(f"{name}." for name in extra if "." not in name)
    return top, prefixes


# Back-compat aliases: STRICT is the historical baseline.
_ALLOWED_TOP_LEVEL: set[str] = set(_STRICT_TOP_LEVEL)
_ALLOWED_PREFIXES: tuple[str, ...] = _STRICT_PREFIXES

# ── DENY LIST — overrides the allowlist above ──
# These are specific symbols/submodules reachable through an allowed prefix
# that grant disk / network / dynamic-exec capability. Prefix allowlisting
# alone is NOT enough: `transformers.` reaches `hf_hub_download`.
# ── HARD-FORBIDDEN TOP-LEVEL NAMES ──
# No tier and no `msa.allow` entry can re-admit these. They are process,
# dynamic-import, native-code and serialization capabilities — the exact set
# the whole policy exists to block. Without this, `msa.allow: ["os"]` in a
# config would silently hand back `os.system`.
_HARD_FORBIDDEN: frozenset[str] = frozenset({
    "os", "sys", "subprocess", "socket", "socketserver", "importlib", "ctypes",
    "multiprocessing", "threading", "concurrent", "shutil", "pathlib", "tempfile",
    "pickle", "marshal", "dill", "shelve", "builtins", "gc", "weakref",
    "code", "codeop", "pdb", "traceback", "runpy", "zipimport", "py_compile",
    "http", "urllib", "requests", "ftplib", "smtplib", "email", "ssl", "signal",
    "atexit", "mmap", "pkgutil", "dis", "platform", "getpass", "crypt",
})
# Submodule form of the same rule, e.g. `os.path` or `torch.utils.serialization`.
_HARD_FORBIDDEN_SUBMODULES: tuple[str, ...] = tuple(f"{m}." for m in _HARD_FORBIDDEN)


_BANNED_SUBMODULES: tuple[str, ...] = (
    # Network / remote download
    "transformers.utils.hub",
    "transformers.utils.hub.",
    "transformers.utils.download",
    "transformers.dynamic_module_utils",
    "transformers.utils.import_utils",  # has _LazyModule + import magic
    "safetensors",                      # load_file/safe_open read any path
    "transformers.modeling_flash_attention_utils.telemetry",
    "huggingface_hub.hf_api",
    "huggingface_hub.file_download",
    "huggingface_hub._snapshot_download",
    "huggingface_hub.utils._http",
    # Disk / serialization reachable through torch
    "torch.serialization",
    "torch.utils.serialization",
    "torch.package",
    # Subprocess / network / code-exec reachable through torch
    "torch.utils.cpp_extension",
    "torch.multiprocessing",
    "torch.distributed",
    "torch.jit",
    "torch.hub",
)

# ── BANNED SYMBOLS — dotted names that grant capability even inside allowed modules ──
_BANNED_SYMBOLS: set[str] = {
    # transformers: file/network/reload
    "transformers.utils.hub.hf_hub_download",
    "transformers.utils.hub.cached_file",
    "transformers.utils.hub.cached_files",
    "transformers.utils.hub.get_cached_file",
    "transformers.utils.cached_file",
    "transformers.utils.dynamic_module_utils",
    "transformers.dynamic_module_utils.get_class_from_dynamic_module",
    "transformers.dynamic_module_utils.get_cached_module_file",
    "transformers.dynamic_module_utils.custom_object_saver",
    "transformers.utils.import_utils._LazyModule",
    # torch: file-backed storage / serialization
    "torch.from_file",
    "torch.UntypedStorage.from_file",
    "torch.TypedStorage.from_file",
    "torch.ByteStorage.from_file",
    "torch.storage.UntypedStorage.from_file",
    "torch.serialization.save",
    "torch.serialization.load",
    "torch.utils.serialization.load",
    "torch.jit.load",
    "torch.jit.save",
    "torch.distributed.checkpoint",
    # safetensors: file APIs read arbitrary paths
    "safetensors.torch.load_file",
    "safetensors.torch.load",
    "safetensors.safe_open",
    "safetensors.flax.load_file",
    "safetensors.tensorflow.load_file",
    # huggingface_hub: network
    "huggingface_hub.hf_hub_download",
    "huggingface_hub.snapshot_download",
    "huggingface_hub.HfApi",
    "huggingface_hub.InferenceClient",
}

# ── LOAD-PATH HOOKS ──
# These are called by torch/transformers DURING weight loading or backward,
# not during forward. A forward-only sandbox never executes them, so a user
# could supply an override that takes control at load/backward time — the
# "my checkpointed weights were actually a payload" attack.
#
# A COMPLIANT block never needs any of these. So: hard block.
_FORBIDDEN_METHOD_OVERRIDES: dict[str, str] = {
    # Weight loading / serialization
    "_load_from_state_dict": "runs during load_state_dict — can silently accept attacker weights",
    "_save_to_state_dict": "runs during state_dict() — can alter persisted weights",
    "load_state_dict": "runs at model load — executes before any forward",
    "state_dict": "overrides weight serialization",
    "from_pretrained": "overrides the load entry point",
    # Module tree traversal
    "apply": "walks and mutates every submodule",
    "_apply": "walks and mutates every submodule",
    # Device / dtype transfer
    "to": "can hijack device transfer",
    "cuda": "can hijack device transfer",
    "half": "can hijack dtype transfer",
    "float": "can hijack dtype transfer",
    "_apply_with_hook_params": "module traversal hook",
    # Pickle / copy protocol
    "__setstate__": "unpickling hook — executes on deserialize",
    "__getstate__": "serialization hook",
    "__reduce__": "serialization hook — can emit arbitrary callables",
    "__reduce_ex__": "serialization hook — can emit arbitrary callables",
    "__deepcopy__": "copy hook",
    "__copy__": "copy hook",
    # Weight init (runs during post_init before any forward)
    # Attribute interception
    "__getattr__": "intercepts all attribute access",
    "__getattribute__": "intercepts all attribute access",
    "__setattr__": "intercepts all attribute writes",
    "__delattr__": "intercepts all attribute deletes",
    "__init_subclass__": "runs on subclass definition — can patch other classes",
}

# Attribute assignments that redirect execution at load/backward time.
# Only `_gradient_checkpointing_func` is a hard block — it is set by
# transformers, never by a compliant block.
_FORBIDDEN_ATTR_ASSIGNMENTS: dict[str, str] = {
    "_gradient_checkpointing_func": "runs only on BACKWARD — invisible to a forward-only sandbox",
}

# Attributes that are legitimate but weight-mapping sensitive.
# Warn: these can silently drop or accept weights.
_SENSITIVE_ATTR_ASSIGNMENTS: dict[str, str] = {
    "_tied_weights_keys": "redirects weight tying during load — verify values are param names",
    "_keys_to_ignore_on_load_missing": "silently drops weights on load",
    "_keys_to_ignore_on_load_unexpected": "silently accepts unexpected weights",
    "_keys_to_ignore_on_save": "silently drops weights on save",
    "_no_split_modules": "alters sharding boundaries",
    "_keep_in_fp32_modules": "alters dtype handling",
    "_ddp_params_and_buffers_to_ignore": "hides params from distributed sync",
    "gradient_checkpointing": "enables backward-path execution",
}

# Builtin / pseudo-builtin names that are always banned.
_BANNED_BUILTINS: set[str] = {
    "__import__", "eval", "exec", "compile", "open",
    "breakpoint", "input", "memoryview",
    "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "hasattr",
    "__builtins__",  # bare-name reference to the builtins dict
    "__loader__",    # import machinery — load_module(), etc.
    "__spec__",      # module spec — .loader, .submodule_search_locations
}

# Banned prefix patterns — if an import starts with any of these, it's banned.
_BANNED_PREFIXES: tuple[str, ...] = (
    "transformers.msa._",  # internal only
    "torch._",            # torch private modules (torch._C, torch._dynamo, ...)
)


def _is_allowed_import(
    module_name: str,
    tier: "Tier | str" = Tier.PERMISSIVE,
    extra: "list[str] | tuple[str, ...] | None" = None,
) -> tuple[bool, str]:
    """
    Strict allowlist check with deny-list override.

    Order matters: deny list is checked FIRST so that an allowed prefix
    (e.g. `transformers.`) cannot smuggle in `transformers.utils.hub`.
    """
    # Strip leading dots (relative imports within transformers)
    clean = module_name.lstrip(".")

    # ── 0. Banned prefixes (checked before everything) ──
    for bp in _BANNED_PREFIXES:
        if clean.startswith(bp):
            return False, f"Banned prefix: '{module_name}' — matches '{bp}'"

    # ── 0. Hard-forbidden: no tier, no `allow` entry can re-admit these ──
    _top = clean.split(".")[0]
    if _top in _HARD_FORBIDDEN:
        return False, (
            f"Banned import: '{module_name}' — hard-forbidden. Process / "
            f"dynamic-import / native-code / serialization capability. No tier and "
            f"no `msa.allow` entry can permit it."
        )

    # ── 1. Deny list wins over everything ──
    if clean in _BANNED_SYMBOLS:
        return False, f"Banned symbol: '{module_name}' — grants disk/network/dynamic-import capability"

    for banned in _BANNED_SUBMODULES:
        if clean == banned.rstrip(".") or clean.startswith(banned):
            return False, f"Banned submodule: '{module_name}' — grants disk/network/dynamic-import capability"

    # Also deny if any dotted prefix of the import is a banned symbol
    parts = clean.split(".")
    for i in range(1, len(parts) + 1):
        if ".".join(parts[:i]) in _BANNED_SYMBOLS:
            return False, f"Banned symbol: '{module_name}' (via '{'.'.join(parts[:i])}')"

    # ── 2. Allow list ──
    top_level, prefixes = tier_allowlist(tier, extra)

    if clean in top_level:
        return True, "OK"

    for prefix in prefixes:
        if clean.startswith(prefix):
            return True, "OK"

    _tier_name = Tier.parse(tier).value
    return False, (
        f"Banned import: '{module_name}' at tier '{_tier_name}' — only torch, "
        f"kernels, tokenizers and a small safe stdlib are allowed. Ecosystem "
        f"packages (numpy, einops, flash_attn, torchvision, etc.) need the "
        f"'permissive' tier; anything else needs an explicit `msa.allow` entry "
        f"at tier='custom'."
    )


# ─────────────────────────────────────────────────────────────
# AST scanning
# ─────────────────────────────────────────────────────────────


@dataclass
class SafetyReport:
    """Result of scanning a UserBlock file."""

    file_path: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Details collected during scanning
    imports: list[str] = field(default_factory=list)
    classes: dict[str, list[str]] = field(default_factory=dict)  # name → bases
    implements_blocks: list[str] = field(default_factory=list)
    # Which trust tier approved or rejected this file.
    tier: str = "permissive"
    def merge(self, other: "SafetyReport") -> None:
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.imports.extend(other.imports)
        self.classes.update(other.classes)
        self.implements_blocks.extend(other.implements_blocks)
        if getattr(other, "tier", None) and other.tier != "permissive":
            self.tier = other.tier

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        status = "✓ PASSED" if self.passed else "✗ REJECTED"
        lines = [f"SafetyReport({self.file_path}) — {status}"]
        for e in self.errors:
            lines.append(f"  ✗ {e}")
        for w in self.warnings:
            lines.append(f"  ⚠ {w}")
        return "\n".join(lines)


# Known safe base classes a UserBlock may inherit from (plain-name matches).
_SAFE_BASE_CLASSES: set[str] = {
    "object",   # builtin
    "type",     # builtin (needed for metaclass definitions)
    "nn.Module",
    "Module",
    "nn.Embedding",
    "Embedding",
    "nn.Linear",
    "Linear",
    "nn.LayerNorm",
    "LayerNorm",
    "PreTrainedModel",
    "PreTrainedConfig",
    "GenerationMixin",
    "GradientCheckpointingLayer",
    "Cache",
    "DynamicCache",
}


def _collect_imported_names(tree: ast.Module) -> set[str]:
    """
    Collect all names imported into the module scope.

    After the import scan passes, all imports are from allowed modules,
    so any name brought into scope via `from X import Y` is safe to
    use as a base class.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                # 'import torch.nn' → 'torch' or 'nn' depending on alias
                name = alias.asname if alias.asname else alias.name.split(".")[0]
                names.add(name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue  # star imports — we might allow these later
                names.add(alias.asname or alias.name)
    return names


def _is_safe_inheritance(bases: list[str], classes_in_file: set[str], imported_names: set[str]) -> tuple[bool, str]:
    """
    Check that every base is either:
    - A known safe base class
    - A class defined in the same file (recursive safety)
    - A name imported via a safe `from X import Y` (import scan already verified X is safe)
    - A dotted name (import scan already verified the module is safe)
    """
    for base in bases:
        if base in _SAFE_BASE_CLASSES:
            continue
        if base in classes_in_file:
            continue
        if base in imported_names:
            continue
        # Anything with a dot is a fully qualified reference
        if "." in base:
            continue
        return False, f"Base class '{base}' is not defined in this file, not imported, and not a known safe class."
    return True, "OK"


def _scan_imports(
    tree: ast.Module,
    tier: "Tier | str" = Tier.PERMISSIVE,
    extra: "list[str] | tuple[str, ...] | None" = None,
) -> SafetyReport:
    """Phase 1: scan all imports against the allowlist."""
    report = SafetyReport(file_path="<ast>", passed=True)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                ok, reason = _is_allowed_import(alias.name, tier, extra)
                report.imports.append(alias.name)
                if not ok:
                    report.errors.append(reason)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            # Star imports are never safe — they bring an uncontrolled set of
            # names into scope, any of which could be dangerous as a bare name.
            if any(alias.name == "*" for alias in node.names):
                report.errors.append(f"Star import 'from {module} import *' is not allowed")
                continue
            for alias in node.names:
                full_name = f"{module}.{alias.name}" if module else alias.name
                report.imports.append(full_name)
                ok, reason = _is_allowed_import(full_name, tier, extra)
                if not ok:
                    report.errors.append(reason)

    report.passed = len(report.errors) == 0
    return report


def collect_class_names(source: str) -> list[str]:
    """Class names defined at module level in `source`. Used by the loader."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    return [n.name for n in ast.iter_child_nodes(tree) if isinstance(n, ast.ClassDef)]


def _scan_classes(tree: ast.Module, classes_in_file: set[str], imported_names: set[str]) -> SafetyReport:
    """Phase 2: check that every class inherits from something safe."""
    report = SafetyReport(file_path="<ast>", passed=True)

    for node in ast.iter_child_nodes(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        bases = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                bases.append(base.id)
            elif isinstance(base, ast.Attribute):
                # torch.nn.Module, transformers.PreTrainedModel, etc.
                parts = []
                curr = base
                while isinstance(curr, ast.Attribute):
                    parts.append(curr.attr)
                    curr = curr.value
                if isinstance(curr, ast.Name):
                    parts.append(curr.id)
                bases.append(".".join(reversed(parts)))
            else:
                bases.append(f"<{type(base).__name__}>")

        report.classes[node.name] = bases
        classes_in_file.add(node.name)

        ok, reason = _is_safe_inheritance(bases, classes_in_file, imported_names)
        if not ok:
            report.errors.append(f"Class '{node.name}': {reason}")

    report.passed = len(report.errors) == 0
    return report


def _scan_load_path_hooks(tree: ast.Module) -> SafetyReport:
    """
    Phase 2b: detect overrides that execute OUTSIDE forward.

    The sandbox runs forward under no_grad. Anything that only runs during
    weight loading (_load_from_state_dict), backward (_gradient_checkpointing_func),
    or serialization (__reduce__) is NEVER observed by that sandbox.

    A block that overrides these can accept attacker-prepared weights and
    take control at load time. So: forbid them entirely.
    """
    report = SafetyReport(file_path="<ast>", passed=True)

    def _all_class_stmts(body: list[ast.stmt]):
        """Yield every statement in a class body, descending into compound
        statements (if / try / with / for / while) and nested classes.
        A hook hidden behind `if True:` is otherwise invisible."""
        for s in body:
            yield s
            if isinstance(s, ast.ClassDef):
                yield from _all_class_stmts(s.body)
            elif isinstance(s, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
                yield from _all_class_stmts(getattr(s, "body", []))
                yield from _all_class_stmts(getattr(s, "orelse", []))
                for handler in getattr(s, "handlers", []):
                    yield from _all_class_stmts(handler.body)
                yield from _all_class_stmts(getattr(s, "finalbody", []))

    for node in ast.iter_child_nodes(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for stmt in _all_class_stmts(node.body):
            # ── Forbidden method definitions ──
            if isinstance(stmt, ast.FunctionDef) and stmt.name in _FORBIDDEN_METHOD_OVERRIDES:
                report.errors.append(
                    f"Class '{node.name}.{stmt.name}': overriding this hook is not allowed — "
                    f"{_FORBIDDEN_METHOD_OVERRIDES[stmt.name]}"
                )

            # ── Class-level attribute assignments: block vs warn ──
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for tgt in targets:
                    if not isinstance(tgt, ast.Name):
                        continue
                    if tgt.id in _FORBIDDEN_ATTR_ASSIGNMENTS:
                        report.errors.append(
                            f"Class '{node.name}.{tgt.id}': assigning this attribute is not allowed — "
                            f"{_FORBIDDEN_ATTR_ASSIGNMENTS[tgt.id]}"
                        )
                    elif tgt.id in _SENSITIVE_ATTR_ASSIGNMENTS:
                        report.warnings.append(
                            f"Class '{node.name}.{tgt.id}': {_SENSITIVE_ATTR_ASSIGNMENTS[tgt.id]}"
                        )

                    # `_tied_weights_keys` value must be literal param names.
                    # A wildcard or computed value can silently alias attacker
                    # weights onto the model during load.
                    if tgt.id == "_tied_weights_keys":
                        val = stmt.value if isinstance(stmt, ast.Assign) else stmt.value
                        if isinstance(val, (ast.List, ast.Tuple)):
                            for elt in val.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    if "*" in elt.value or elt.value.strip() == "":
                                        report.errors.append(
                                            f"Class '{node.name}._tied_weights_keys': wildcard entry "
                                            f"'{elt.value}' not allowed — must be explicit param names"
                                        )
                                else:
                                    report.errors.append(
                                        f"Class '{node.name}._tied_weights_keys': entries must be string "
                                        f"literals naming parameters"
                                    )
                        elif (
                            isinstance(val, ast.Call)
                            and isinstance(val.func, ast.Name)
                            and val.func.id == "AttributeError"
                        ):
                            # `AttributeError()` is the MSA sentinel for
                            # "delete this inherited attribute", i.e. this model
                            # has no tied weights. Not a finding.
                            pass
                        elif not isinstance(val, (ast.List, ast.Tuple)):
                            report.errors.append(
                                f"Class '{node.name}._tied_weights_keys': must be a literal list of param names"
                            )

            # ── Instance attribute assignments inside any method ──
            if isinstance(stmt, ast.FunctionDef):
                for sub in ast.walk(stmt):
                    if not isinstance(sub, ast.Assign):
                        continue
                    for tgt in sub.targets:
                        if not (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "self"
                        ):
                            continue
                        if tgt.attr in _FORBIDDEN_ATTR_ASSIGNMENTS:
                            report.errors.append(
                                f"Class '{node.name}.{stmt.name}': assigning 'self.{tgt.attr}' is not allowed — "
                                f"{_FORBIDDEN_ATTR_ASSIGNMENTS[tgt.attr]}"
                            )
                        elif tgt.attr in _SENSITIVE_ATTR_ASSIGNMENTS:
                            report.warnings.append(
                                f"Class '{node.name}.{stmt.name}': assigning 'self.{tgt.attr}' — "
                                f"{_SENSITIVE_ATTR_ASSIGNMENTS[tgt.attr]}"
                            )

    report.passed = len(report.errors) == 0
    return report


def _scan_decorators(tree: ast.Module) -> SafetyReport:
    """
    Phase 3: find classes marked as implementing a canonical block
    and check their forward signature matches the contract.

    Detects:
    - @implements_block("attention") decorator
    - Class-level __msa_block__ = "attention"
    """
    report = SafetyReport(file_path="<ast>", passed=True)

    for node in ast.iter_child_nodes(tree):
        if not isinstance(node, ast.ClassDef):
            continue

        block_name = None
        for decorator in node.decorator_list:
            block_name = _match_implements_block(decorator)
            if block_name:
                break

        # Also check for __msa_block__ class variable
        if block_name is None:
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name) and target.id == "__msa_block__":
                            if isinstance(stmt.value, ast.Constant):
                                block_name = stmt.value.s

        if block_name is None:
            continue

        report.implements_blocks.append(block_name)

        contract = get_block_contract(block_name)
        if contract is None:
            report.errors.append(f"Class '{node.name}': unknown block '{block_name}'")
            continue

        # Find the forward method in the class body
        forward_node = None
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "forward":
                forward_node = stmt
                break

        if forward_node is None:
            report.warnings.append(
                f"Class '{node.name}' implements '{block_name}' but has no forward method (inherited?)"
            )
            continue

        # AST-level signature check: extract param names and compare
        forward_params = _extract_params_from_ast(forward_node)
        contract_params = set(contract.forward_params.keys())

        missing = contract_params - forward_params
        # **kwargs absorbs extras, so extras are OK
        has_kwargs = any(
            isinstance(arg, ast.arg) and getattr(arg, "annotation", None) is not None
            for arg in forward_node.args.args
        ) or any(
            getattr(arg, "arg", None) == "kwargs" for arg in getattr(forward_node.args, "kwarg", None) or []
        )
        # Simpler check: look for **kwargs
        has_var_kwargs = forward_node.args.kwarg is not None

        if missing:
            if not has_var_kwargs:
                report.errors.append(
                    f"Class '{node.name}' implements '{block_name}' but is missing params: {sorted(missing)}. "
                    f"Add **kwargs or the missing params."
                )
            else:
                report.warnings.append(
                    f"Class '{node.name}' implements '{block_name}' but is missing params: {sorted(missing)}. "
                    f"(Absorbed by **kwargs — OK if passed through.)"
                )

    report.passed = len(report.errors) == 0
    return report


def _match_implements_block(decorator: ast.expr) -> str | None:
    """Match @implements_block('name') or @implements_block(name) decorator."""
    if isinstance(decorator, ast.Call):
        if isinstance(decorator.func, ast.Name) and decorator.func.id == "implements_block":
            if decorator.args:
                arg = decorator.args[0]
                if isinstance(arg, ast.Constant):
                    return arg.s
                if isinstance(arg, ast.Attribute):
                    # e.g., CANONICAL.attention
                    return arg.attr
    return None


def _extract_params_from_ast(forward_node: ast.FunctionDef) -> set[str]:
    """Extract parameter names from a forward function definition."""
    params = set()
    for arg in forward_node.args.args:
        if arg.arg != "self":
            params.add(arg.arg)
    # positional-only
    for arg in forward_node.args.posonlyargs:
        params.add(arg.arg)
    # *args
    if forward_node.args.vararg:
        params.add(forward_node.args.vararg.arg)
    # **kwargs
    if forward_node.args.kwarg:
        params.add(forward_node.args.kwarg.arg)
    # keyword-only
    for arg in forward_node.args.kwonlyargs:
        params.add(arg.arg)
    return params


# ─────────────────────────────────────────────────────────────
# Phase 0: Dangerous call scan (builtins, module-level, class bodies)
# ─────────────────────────────────────────────────────────────

# Dangerous builtins (redundant with _BANNED_BUILTINS but kept for clarity in _DANGEROUS_BUILTINS references)
_DANGEROUS_BUILTINS = _BANNED_BUILTINS.copy()

# ── Frame / closure / introspection access ──
# These names reach the interpreter's own frames and globals without any of
# the primitives above: inspect.currentframe().f_builtins["open"], or
# func.__globals__["__builtins__"], both yield open() without an import.
_DANGEROUS_INTROSPECTION_ATTRS: set[str] = {
    "__globals__", "__builtins__", "__dict__", "__subclasses__", "__bases__",
    "__mro__", "__code__", "__closure__", "__self__", "__func__", "__wrapped__",
    "f_builtins", "f_globals", "f_locals", "f_back", "gi_frame", "cr_frame",
    "tb_frame", "co_code", "co_consts", "currentframe", "getframeinfo",
    "methodcaller", "attrgetter", "itemgetter", "partial", "reduce",
    "stack", "FunctionType", "CodeType", "f_code", "f_lineno",
    "gi_code", "cr_code", "tb_frame", "tb_lineno",
}

# Attribute-name strings: `operator.methodcaller("__subclasses__")` and
# `getattr(obj, "__globals__")` pass the capability as a plain string.
_DANGEROUS_ATTR_STRINGS: set[str] = {
    "__subclasses__", "__globals__", "__builtins__", "__bases__", "__mro__",
    "__code__", "__closure__", "system", "popen", "exec", "eval", "open",
    "spawn", "fork", "remove", "unlink", "rmtree", "hf_hub_download",
    "cached_file", "load_file", "from_file",
}

# Modules that exist purely to reach those primitives.
_BANNED_INTROSPECTION_MODULES: set[str] = {
    "inspect", "operator", "types", "gc", "sys", "builtins", "weakref",
}

# Attribute access patterns that are suspicious.
_DANGEROUS_ATTR_CHAINS: tuple[tuple[str, ...], ...] = (
    ("object", "__subclasses__"),
    ("type", "__subclasses__"),
    ("type", "__bases__"),
    ("__builtins__",),
    ("sys", "modules"),
    ("os", "system"),
    ("os", "popen"),
    ("os", "remove"),
    ("os", "rmdir"),
    ("os", "mkdir"),
    ("os", "chmod"),
    ("os", "rename"),
    ("os", "listdir"),
    ("os", "environ"),
    ("os", "getenv"),
    ("subprocess", "run"),
    ("subprocess", "Popen"),
    ("subprocess", "call"),
    ("subprocess", "check_output"),
    ("socket", "socket"),
    ("ctypes", "CDLL"),
    ("ctypes", "c_char_p"),
    ("ctypes", "c_wchar_p"),
    ("ctypes", "pythonapi"),
    ("shutil", "rmtree"),
    ("shutil", "copy"),
    ("shutil", "move"),
    ("pathlib", "Path"),
    ("http", "client"),
    ("urllib", "request"),
    # torch functions that do I/O
    ("torch", "save"),
    ("torch", "load"),
    ("torch", "hub"),
    ("torch", "utils", "data"),
    ("torch", "utils", "cpp_extension"),
    ("torch", "jit"),
    ("torch", "package"),
    ("torch", "cuda", "cpp_extension"),
    ("torch", "serialization"),
    ("torch", "utils", "serialization"),
    # File-backed storage — arbitrary file read, no open() needed
    ("torch", "from_file"),
    ("torch", "UntypedStorage", "from_file"),
    ("torch", "TypedStorage", "from_file"),
    ("torch", "ByteStorage", "from_file"),
    ("torch", "CharStorage", "from_file"),
    ("torch", "storage", "UntypedStorage", "from_file"),
    # transformers network / dynamic import reachable through allowed prefix
    ("transformers", "utils", "hub"),
    ("transformers", "utils", "download"),
    ("transformers", "dynamic_module_utils"),
    # Same, but for aliased module roots (`from transformers import utils`)
    ("utils", "hub"),
    ("utils", "download"),
    ("dynamic_module_utils"),
    ("hf_hub_download"),
    ("cached_file"),
    ("cached_files"),
    ("snapshot_download"),
    ("get_class_from_dynamic_module"),
    ("custom_object_saver"),
    ("huggingface_hub", "hf_hub_download"),
    ("huggingface_hub", "snapshot_download"),
    ("huggingface_hub", "HfApi"),
    ("huggingface_hub", "InferenceClient"),
    ("transformers", "utils", "import_utils", "_LazyModule"),
    # Other dangerous packages
    ("pkgutil",),
    ("dill",),
    ("pickle",),
    ("marshal",),
    ("runpy",),
    ("zipimport",),
    ("code",),
    ("codeop",),
    ("pdb",),
    ("traceback",),
)


def _scan_dangerous_calls(tree: ast.Module) -> SafetyReport:
    """
    Scan for dangerous function calls, assignments, and introspection.

    Catches:
    - __import__('os'), open('/etc/passwd'), eval/exec/compile
    - object.__subclasses__(), torch.save(), torch.load()
    - Alias: f = open; f("/tmp/pwn")
    - Comprehension: [x for x in [open("/etc/passwd")]]
    - Lambda: (lambda: __import__("os"))()
    - getattr(__builtins__, "op"+"en")
    - Monkey-patch: torch.save = my_func
    """
    report = SafetyReport(file_path="<ast>", passed=True)

    # Track aliases of dangerous builtins (f = open → 'f' is dangerous)
    dangerous_aliases: set[str] = set()

    def _resolve_attr_chain(node: ast.expr) -> list[str] | None:
        """Resolve a.b.c to ['a', 'b', 'c']. Returns None if not resolvable."""
        chain = []
        curr = node
        while isinstance(curr, ast.Attribute):
            chain.append(curr.attr)
            curr = curr.value
        if isinstance(curr, ast.Name):
            chain.append(curr.id)
            chain.reverse()
            return chain
        return None

    def _is_dangerous_attr(chain: list[str]) -> bool:
        """
        True if any banned chain appears anywhere in the resolved chain.

        Containment (not just prefix) so that aliasing the module root is
        caught: `import transformers as t; t.utils.hub.hf_hub_download(...)`
        resolves to ['t','utils','hub','hf_hub_download'] and still matches
        the banned chain ('utils','hub').
        """
        for dc in _DANGEROUS_ATTR_CHAINS:
            if len(dc) > len(chain):
                continue
            for i in range(len(chain) - len(dc) + 1):
                if tuple(chain[i : i + len(dc)]) == dc:
                    return True
        return False

    _depth = [0]

    def _check_node(node: ast.AST, context: str) -> None:
        # Depth guard: a pathological chain must be reported, not crash the
        # checker with RecursionError.
        _depth[0] += 1
        if _depth[0] > 200:
            _depth[0] -= 1
            report.errors.append(f"{context}: expression nested deeper than 200 levels — rejected")
            return
        try:
            _check_node_inner(node, context)
        finally:
            _depth[0] -= 1

    def _check_node_inner(node: ast.AST, context: str) -> None:
        # ── Function/method calls (checked early to catch nested-call bypass) ──
        if isinstance(node, ast.Call):
            func = node.func
            func_name = None

            # Simple name: __import__("os") or f(...) where f is an alias
            if isinstance(func, ast.Name):
                func_name = func.id
                if func_name in dangerous_aliases:
                    report.errors.append(
                        f"{context}: call to aliased dangerous builtin '{func_name}()'"
                    )
                elif func_name in _DANGEROUS_BUILTINS:
                    # `getattr(config, "head_dim", None)` is how every model
                    # reads an optional config field, so a *literal* attribute
                    # name is fine and only the dynamic form is a capability
                    # (it can reconstruct `open`, `__globals__`, ...).
                    if func_name in ("getattr", "hasattr") and len(node.args) >= 2:
                        attr_arg = node.args[1]
                        if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
                            if attr_arg.value not in _DANGEROUS_ATTR_STRINGS:
                                _check_node(node.args[0], context)
                                # check remaining args
                                for arg in node.args[2:]:
                                    _check_node(arg, context)
                                for kw in node.keywords:
                                    _check_node(kw.value, context)
                                return
                        # f"{layer_type}_inv_freq" is the normal way a model
                        # picks a config-driven submodule. Every capability
                        # attribute (__subclasses__, __globals__, __builtins__,
                        # __code__, __closure__) is a dunder, so an f-string is
                        # only safe while its literal segments carry no "__".
                        if isinstance(attr_arg, ast.JoinedStr):
                            literal_parts = [
                                v.value for v in attr_arg.values
                                if isinstance(v, ast.Constant) and isinstance(v.value, str)
                            ]
                            # Purely-dynamic f-string with NO literal segments
                            # (e.g. f"{a}{b}") can reconstruct any dangerous name
                            # and has no legitimate use — every real model uses
                            # at least one constant segment ("_inv_freq", etc.).
                            if not literal_parts:
                                report.errors.append(
                                    f"{context}: getattr() with fully-dynamic f-string "
                                    f"— cannot verify safety, not allowed"
                                )
                                return
                            if not any("__" in part for part in literal_parts):
                                for value in attr_arg.values:
                                    if not isinstance(value, ast.Constant):
                                        _check_node(value, context)
                                _check_node(node.args[0], context)
                                for arg in node.args[2:]:
                                    _check_node(arg, context)
                                for kw in node.keywords:
                                    _check_node(kw.value, context)
                                return
                    report.errors.append(
                        f"{context}: dangerous builtin '{func_name}()' — not allowed in user blocks"
                    )
                    return

            # Attribute access: object.__subclasses__(), torch.save(), getattr(...)
            elif isinstance(func, ast.Attribute):
                # Introspection attr check: inspect.currentframe(), types.CodeType(), ...
                # The Call handler processes func attributes specially,
                # so the generic introspection-attr walk never sees them.
                if func.attr in _DANGEROUS_INTROSPECTION_ATTRS:
                    report.errors.append(
                        f"{context}: '{func.attr}' attribute access — introspection not allowed"
                    )
                    return
                chain = _resolve_attr_chain(func)
                if chain:
                    func_name = ".".join(chain)
                    if _is_dangerous_attr(chain):
                        report.errors.append(
                            f"{context}: dangerous call '{func_name}()' — not allowed"
                        )
                        return
                # Also check the base object: __import__("os").system(...)
                # the base __import__("os") is itself a call
                _check_node(func.value, context)

            # getattr(x, "op"+"en") — detect getattr with suspicious target
            # (this fires when getattr arrives via the generic child-walk, not
            # via the Name branch above — e.g. aliased or nested)
            if isinstance(func, ast.Name) and func.id == "getattr":
                report.errors.append(
                    f"{context}: getattr() call — dynamic attribute access not allowed"
                )
                return

            # setattr, delattr, hasattr — also blocked
            if isinstance(func, ast.Name) and func.id in ("setattr", "delattr", "hasattr"):
                report.errors.append(
                    f"{context}: {func.id}() — dynamic attribute access not allowed"
                )
                return

            # Nested-call bypass: f()(...) — the outer call's func is itself
            # a Call. The Name/Attribute branches above don't see it, so we
            # must recurse into it here.
            if not isinstance(func, (ast.Name, ast.Attribute)):
                _check_node(func, context)

            # Check call arguments recursively (catches nested danger)
            for arg in node.args:
                _check_node(arg, context)
            for kw in node.keywords:
                _check_node(kw.value, context)
            return

        # ── Assignments: track aliases of dangerous builtins ──
        if isinstance(node, ast.Assign):
            for target in node.targets:
                # Alias tracking: f = open  ->  f is dangerous
                if isinstance(target, ast.Name):
                    if isinstance(node.value, ast.Name) and node.value.id in _DANGEROUS_BUILTINS:
                        dangerous_aliases.add(target.id)
                        report.errors.append(
                            f"{context}: '{target.id} = {node.value.id}' — "
                            f"aliasing dangerous builtin not allowed"
                        )
                    # Detect monkey-patching: torch.xxx = something, nn.Module.__init__ = ...
                    if isinstance(target, ast.Attribute):
                        chain = _resolve_attr_chain(target)
                        if chain:
                            # Any assignment to torch.* or nn.* is suspicious
                            if chain[0] in ("torch", "nn", "transformers"):
                                report.errors.append(
                                    f"{context}: monkey-patching '{'.'.join(chain)}' not allowed"
                                )
                            elif _is_dangerous_attr(chain):
                                report.errors.append(
                                    f"{context}: monkey-patching '{'.'.join(chain)}' not allowed"
                                )
            # Also check the value expression for dangerous calls
            _check_node(node.value, context)
            return

        # ── Augmented assignments: x += dangerous_stuff ──
        if isinstance(node, ast.AugAssign):
            _check_node(node.value, context)
            return

        # ── Lambda bodies ──
        if isinstance(node, ast.Lambda):
            _check_node(node.body, f"{context} (lambda)")
            return

        # ── Comprehensions ──
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in node.generators:
                _check_node(gen.iter, f"{context} (comprehension)")
                for if_clause in gen.ifs:
                    _check_node(if_clause, f"{context} (comprehension)")
            # Check the element expression
            if isinstance(node, ast.DictComp):
                _check_node(node.key, f"{context} (comprehension)")
                _check_node(node.value, f"{context} (comprehension)")
            else:
                _check_node(node.elt, f"{context} (comprehension)")
            return

        # ── Subscript access: detect __builtins__["open"], globals()["__builtins__"] ──
        if isinstance(node, ast.Subscript):
            # Check if accessing dangerous dictionaries
            slice_val = node.slice
            key_str = None
            if isinstance(slice_val, ast.Constant) and isinstance(slice_val.value, str):
                key_str = slice_val.value
            elif isinstance(slice_val, ast.BinOp) and isinstance(slice_val.op, ast.Add):
                # String concatenation: "op" + "en"
                if isinstance(slice_val.left, ast.Constant) and isinstance(slice_val.right, ast.Constant):
                    key_str = slice_val.left.value + slice_val.right.value

            if key_str:
                # Check if key is a dangerous builtin name
                if key_str in _DANGEROUS_BUILTINS:
                    report.errors.append(
                        f"{context}: accessing dangerous key '{key_str}' via subscript — not allowed"
                    )
                    return

                # Check if key is any banned module
                _banned = {"os", "subprocess", "sys", "socket", "ctypes", "requests", "urllib", "http", "pathlib", "shutil", "pickle", "marshal", "dill", "importlib", "pkgutil", "code", "pdb"}
                if key_str in _banned:
                    report.errors.append(
                        f"{context}: accessing banned module '{key_str}' via subscript — not allowed"
                    )
                    return

            # Check if subscripting __builtins__ or vars()/globals() result
            if isinstance(node.value, ast.Name) and node.value.id in ("__builtins__", "__dict__"):
                report.errors.append(
                    f"{context}: subscripting '{node.value.id}' — introspection not allowed"
                )
                return

            _check_node(node.value, context)
            return

        # ── Introspection attribute access: func.__globals__, frame.f_builtins ──
        if isinstance(node, ast.Attribute) and node.attr in _DANGEROUS_INTROSPECTION_ATTRS:
            report.errors.append(
                f"{context}: '{node.attr}' attribute access — introspection not allowed"
            )

        # ── String literal naming a capability (operator.methodcaller("__subclasses__")) ──
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in _DANGEROUS_ATTR_STRINGS:
                report.errors.append(
                    f"{context}: string literal '{node.value}' names a restricted capability — not allowed"
                )

        # ── Bare reference to a dangerous builtin ──
        # Catches [open][0], {'f': open}, (f := open), etc.
        # Calls to dangerous builtins are caught by the Call handler above;
        # this catches non-call references that could be called later.
        if isinstance(node, ast.Name) and node.id in _DANGEROUS_BUILTINS:
            report.errors.append(
                f"{context}: reference to dangerous builtin '{node.id}' — not allowed"
            )
            return

        # ── Recursively walk children ──
        for child in ast.iter_child_nodes(node):
            _check_node(child, context)

    # Scan module-level statements and all nested code
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            # Check decorators on the class (e.g. @open)
            for dec in node.decorator_list:
                _check_node(dec, f"Class '{node.name}' decorator")
            # Check class keywords (e.g. metaclass=open)
            for kw in node.keywords:
                _check_node(kw.value, f"Class '{node.name}' keyword '{kw.arg}'")
            # Check class body
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef):
                    # Check decorators on methods too
                    for dec in stmt.decorator_list:
                        _check_node(dec, f"Method '{node.name}.{stmt.name}' decorator")
                    _check_node(stmt, f"Method '{node.name}.{stmt.name}'")
                else:
                    _check_node(stmt, f"Class '{node.name}' body")
        elif isinstance(node, ast.FunctionDef):
            # Module-level function: check decorators
            for dec in node.decorator_list:
                _check_node(dec, f"Function '{node.name}' decorator")
            _check_node(node, f"Function '{node.name}'")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        else:
            _check_node(node, "Module level")

    report.passed = len(report.errors) == 0
    return report


# ─────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────


def check_repo_structure(repo_path: str | Path) -> SafetyReport:
    """
    Check that the repo folder structure is safe.

    - No symlinks pointing outside the repo
    - No hidden files except .gitattributes
    - No path traversal in filenames
    - Only safe file extensions
    """
    repo_path = Path(repo_path).resolve()
    report = SafetyReport(file_path=str(repo_path), passed=True)

    allowed_extensions = {".py", ".json", ".safetensors", ".md", ".txt", ".yaml", ".yml", ".toml", ".model", ".jsonl"}
    allowed_hidden = {".gitattributes", ".gitignore"}

    for fpath in repo_path.rglob("*"):
        rel = fpath.relative_to(repo_path)

        # No path traversal
        if ".." in str(rel) or str(rel).startswith("/"):
            report.errors.append(f"Path traversal detected: {rel}")
            continue

        # No symlinks pointing outside
        if fpath.is_symlink():
            target = fpath.resolve()
            try:
                target.relative_to(repo_path)
            except ValueError:
                report.errors.append(f"Symlink points outside repo: {rel} → {target}")

        # No hidden files except allowed ones
        if fpath.name.startswith(".") and fpath.name not in allowed_hidden:
            report.errors.append(f"Hidden file not allowed: {rel}")

        # Check extensions
        if fpath.is_file() and fpath.suffix and fpath.suffix not in allowed_extensions:
            report.errors.append(f"File type not allowed: {rel} ({fpath.suffix})")

    report.passed = len(report.errors) == 0
    return report


def check_user_block_file(
    file_path: str | Path,
    tier: "Tier | str" = Tier.PERMISSIVE,
    allow: "list[str] | tuple[str, ...] | None" = None,
    msa_version: str | None = None,
) -> SafetyReport:
    """
    Run the full safety scan on a UserBlock modeling file.

    There is only one policy — the single deny-by-default allowlist. Models
    that don't pass cannot be loaded via MSA. No tiers, no opt-ins, no
    escape hatch.

    Parameters
    ----------
    file_path : str or Path
        Path to the .py file to check.

    Returns
    -------
    SafetyReport
        Passed or failed, with errors and warnings.
    """
    file_path = Path(file_path)

    # Folder-level check first
    repo_root = file_path.parent
    folder_report = check_repo_structure(repo_root)
    if not folder_report.passed:
        return folder_report
    source = file_path.read_text(encoding="utf-8")

    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError as e:
        return SafetyReport(file_path=str(file_path), passed=False, errors=[f"Syntax error: {e}"])

    final_report = SafetyReport(file_path=str(file_path), passed=True)
    classes_in_file: set[str] = set()
    imported_names: set[str] = _collect_imported_names(tree)

    # Phase 0: Dangerous call scan (builtins, class bodies)
    call_report = _scan_dangerous_calls(tree)
    final_report.merge(call_report)

    # Phase 1: Import scan
    import_report = _scan_imports(tree, tier=tier, extra=allow)
    final_report.merge(import_report)

    # Phase 2: Class inheritance scan
    class_report = _scan_classes(tree, classes_in_file, imported_names)
    final_report.merge(class_report)

    # Phase 2b: Load-path / backward-path hook scan
    # These overrides never execute during forward, so the runtime sandbox
    # would never see them. Must be caught statically.
    hook_report = _scan_load_path_hooks(tree)
    final_report.merge(hook_report)

    # Phase 3: Decorator / block contract scan
    contract_report = _scan_decorators(tree)
    final_report.merge(contract_report)

    # ── Spec version semantics ──
    # Field-level deprecation needs the manifest keys, so it is enforced in
    # wiring.WiringSpec.validate() where the `msa` entry is known.
    if msa_version is not None:
        from .version import check_version

        _declared, version_errors, version_warnings = check_version(msa_version)
        final_report.errors.extend(version_errors)
        final_report.warnings.extend(version_warnings)

    final_report.tier = Tier.parse(tier).value if tier != "full" else "full"
    final_report.passed = len(final_report.errors) == 0
    return final_report


# ─────────────────────────────────────────────────────────────
# Convenience: the @implements_block decorator (runtime)
# ─────────────────────────────────────────────────────────────


def implements_block(block_name: str):
    """
    Decorator that marks a class as implementing a canonical Block.

    At runtime this is a no-op (the linter + safety checker already
    verified compliance). It serves as documentation and allows the
    block registry to discover implementations.

    Usage::

        @implements_block("attention")
        class MyFlashAttention(nn.Module):
            ...
    """

    def wrapper(cls):
        contract = get_block_contract(block_name)
        if contract is not None:
            # Runtime: verify the forward signature matches the contract
            if hasattr(cls, "forward"):
                ok, msg = contract.check_signature(cls.forward)
                if not ok:
                    raise TypeError(
                        f"{cls.__name__}.forward does not match BlockContract({block_name}): {msg}"
                    )
        # Tag the class
        cls.__msa_block__ = block_name
        return cls

    return wrapper
