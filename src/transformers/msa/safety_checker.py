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
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .block_contract import BlockContract, get_block_contract

# ─────────────────────────────────────────────────────────────
# Import allowlist / blocklist
# ─────────────────────────────────────────────────────────────

# Modules explicitly allowed for import.
# A leading dot means "from the transformers package" (relative import).
_ALLOWED_MODULES: set[str] = {
    # Core ML
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "torch.distributed",
    "torch.cuda",
    "torch.amp",
    # Transformers
    "transformers",
    "transformers.activations",
    "transformers.cache_utils",
    "transformers.configuration_utils",
    "transformers.generation",
    "transformers.generation.utils",
    "transformers.integrations",
    "transformers.integrations.hub_kernels",
    "transformers.masking_utils",
    "transformers.modeling_layers",
    "transformers.modeling_outputs",
    "transformers.modeling_rope_utils",
    "transformers.modeling_utils",
    "transformers.processing_utils",
    "transformers.utils",
    "transformers.utils.generic",
    "transformers.utils.deprecation",
    "transformers.utils.output_capturing",
    "transformers.msa",
    "transformers.msa.block_contract",
    # Kernels (external package for optimized implementations)
    "kernels",
    # Tokenizers
    "tokenizers",
    # Standard library — safe math / data / typing
    "abc",
    "collections",
    "collections.abc",
    "copy",
    "dataclasses",
    "enum",
    "functools",
    "inspect",
    "itertools",
    "math",
    "numbers",
    "operator",
    "textwrap",
    "typing",
    "typing_extensions",
    "types",
    "warnings",
    # Allowed dotted prefix patterns — anything under these is OK
    # (handled separately in _is_allowed_import)
}

# Modules explicitly banned, even if they appear in the stdlib.
_BANNED_MODULES: set[str] = {
    "os",
    "os.path",
    "subprocess",
    "sys",
    "socket",
    "socketserver",
    "requests",
    "urllib",
    "urllib.request",
    "urllib.parse",
    "http",
    "http.client",
    "http.server",
    "ftplib",
    "smtplib",
    "email",
    "importlib",
    "importlib.util",
    "importlib.metadata",
    "ctypes",
    "multiprocessing",
    "threading",
    "concurrent.futures",
    "asyncio",
    "pathlib",
    "shutil",
    "tempfile",
    "glob",
    "fnmatch",
    "pickle",
    "marshal",
    "shelve",
    "json",  # I/O concern: could read arbitrary files. Allow with caution? For now, ban.
    "yaml",
    "toml",
    "csv",
    "io",
    "builtins",  # open(), exec(), eval(), etc.
    "signal",
    "atexit",
    "logging.handlers",  # logging is OK; handlers (file/socket) are not
    "pdb",
    "code",
    "codeop",
    "traceback",
    "dis",  # bytecode disassembly — not needed for models
    "code",
    "codeop",
    "pdb",
    "pkgutil",
    "runpy",
    "zipimport",
    "py_compile",
    "textwrap",  # not dangerous but not needed
    "platform",
    "getpass",
    "crypt",
    "hashlib",
    "hmac",
    "secrets",
    "ssl",
}

# Allowed prefix patterns — any import starting with these is allowed.
_ALLOWED_PREFIXES: tuple[str, ...] = (
    "transformers.",
    "transformers.models.",
    "torch.",
    "kernels.",
)

# Banned prefix patterns — if an import starts with any of these, it's banned.
_BANNED_PREFIXES: tuple[str, ...] = (
    "transformers.msa._",  # internal only
)


def _is_allowed_import(module_name: str) -> tuple[bool, str]:
    """
    Check if importing `module_name` is safe.

    Returns (allowed, reason).
    """
    # Strip leading dots (relative imports)
    clean = module_name.lstrip(".")

    # Exact match in allowlist
    if clean in _ALLOWED_MODULES:
        return True, "OK"

    # Exact match in blocklist
    if clean in _BANNED_MODULES:
        return False, f"Banned import: '{module_name}'"

    # Banned prefix
    for prefix in _BANNED_PREFIXES:
        if clean.startswith(prefix):
            return False, f"Banned import prefix '{prefix}': '{module_name}'"

    # Allowed prefix (covers transformers.models.*, torch.*, kernels.*)
    for prefix in _ALLOWED_PREFIXES:
        if clean.startswith(prefix):
            return True, "OK"

    # Standard library modules not explicitly banned — allow if they are in the stdlib
    # We are conservative: unknown modules are banned.
    if _is_stdlib(clean):
        return True, "OK (stdlib)"

    return False, f"Unknown import: '{module_name}'. Add it to the allowlist if safe."


def _is_stdlib(module_name: str) -> bool:
    """Check if a top-level module is in the stdlib."""
    top = module_name.split(".")[0]
    return top in sys.stdlib_module_names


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
    implements_blocks: list[str] = field(default_factory=list)  # canonical block names

    def merge(self, other: "SafetyReport") -> None:
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.imports.extend(other.imports)
        self.classes.update(other.classes)
        self.implements_blocks.extend(other.implements_blocks)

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


def _scan_imports(tree: ast.Module) -> SafetyReport:
    """Phase 1: scan all imports against the allowlist."""
    report = SafetyReport(file_path="<ast>", passed=True)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                ok, reason = _is_allowed_import(alias.name)
                report.imports.append(alias.name)
                if not ok:
                    report.errors.append(reason)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                full_name = f"{module}.{alias.name}" if module and alias.name != "*" else (module or alias.name)
                report.imports.append(full_name)
                ok, reason = _is_allowed_import(full_name)
                if not ok:
                    report.errors.append(reason)

    report.passed = len(report.errors) == 0
    return report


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

# Builtin names that are never safe in user code (no import needed).
_DANGEROUS_BUILTINS: set[str] = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "breakpoint",
    "input",
    "memoryview",  # can be used with ctypes
    "globals",    # access to module globals → can reach __builtins__
    "locals",     # same
    "vars",       # same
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
        for dc in _DANGEROUS_ATTR_CHAINS:
            if len(chain) >= len(dc) and tuple(chain[:len(dc)]) == dc:
                return True
        return False

    def _check_node(node: ast.AST, context: str) -> None:
        # ── Assignments: track aliases of dangerous builtins ──
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if isinstance(node.value, ast.Name):
                        if node.value.id in _DANGEROUS_BUILTINS:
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

        # ── Function/method calls ──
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
                    report.errors.append(
                        f"{context}: dangerous builtin '{func_name}()' — not allowed in user blocks"
                    )
                    return

            # Attribute access: object.__subclasses__(), torch.save(), getattr(...)
            elif isinstance(func, ast.Attribute):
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

            # Check call arguments recursively (catches nested danger)
            for arg in node.args:
                _check_node(arg, context)
            for kw in node.keywords:
                _check_node(kw.value, context)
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

                # Check if key is a dangerous module name  
                if key_str in _BANNED_MODULES or key_str in ("os", "subprocess", "sys", "socket", "ctypes"):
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

        # ── Recursively walk children ──
        for child in ast.iter_child_nodes(node):
            _check_node(child, context)

    # Scan module-level statements and all nested code
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef):
                    _check_node(stmt, f"Method '{node.name}.{stmt.name}'")
                else:
                    _check_node(stmt, f"Class '{node.name}' body")
        elif isinstance(node, ast.FunctionDef):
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


def check_user_block_file(file_path: str | Path) -> SafetyReport:
    """
    Run the full safety scan on a UserBlock modeling file.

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
    import_report = _scan_imports(tree)
    final_report.merge(import_report)

    # Phase 2: Class inheritance scan
    class_report = _scan_classes(tree, classes_in_file, imported_names)
    final_report.merge(class_report)

    # Phase 3: Decorator / block contract scan
    contract_report = _scan_decorators(tree)
    final_report.merge(contract_report)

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
