#!/usr/bin/env python3
"""
Convert a modular_*.py file to an .msa file showing only what differs from base classes.

The MSA format is a declarative DSL that captures model architecture diffs — it shows
what a modular class adds, removes, or changes relative to its parent class, rather
than the full implementation.

Usage:
    python utils/msa_modular_converter.py src/transformers/models/ergo/modular_ergo.py
    python utils/msa_modular_converter.py src/transformers/models/ergo/modular_ergo.py -o ergo.msa
"""

import ast
import difflib
import importlib
import inspect
import os
import re
import sys
import textwrap
from collections import OrderedDict


# ═══════════════════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _dedent(source: str) -> str:
    return textwrap.dedent(source)


def _import_class(module_name: str, class_name: str):
    try:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        return cls, mod
    except (ImportError, AttributeError, ModuleNotFoundError):
        return None, None


def _get_method_source_lines(cls, method_name: str) -> tuple[list[str], int] | None:
    """Returns (lines, start_lineno) where start_lineno is 1-based in the file."""
    try:
        method = getattr(cls, method_name)
        lines, start_lineno = inspect.getsourcelines(method)
        return (lines, start_lineno)
    except (OSError, TypeError, AttributeError):
        return None


def _is_nn_module_base(base_name: str) -> bool:
    return base_name in ("nn.Module", "Module", "object", "", "nn.Linear", "nn.Embedding")


def _get_base_id(base: ast.expr) -> str:
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        return base.attr
    return ""


def _set_parents(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node


# ═══════════════════════════════════════════════════════════════════════════════
# source body extraction (skip signature + docstring)
# ═══════════════════════════════════════════════════════════════════════════════


def _find_method_body_start(lines: list[str]) -> int:
    """
    Given a method's source lines (including decorators + signature),
    return the index of the first real body line, skipping:
      - @decorator lines
      - def ... signature (may span multiple lines)
      - docstring
      - blank lines
    """
    if not lines:
        return 0
    i = 0
    # Skip @decorator lines
    while i < len(lines) and lines[i].strip().startswith("@"):
        i += 1
    # Skip signature: starts with 'def ' and may span until a line ending with ':'
    # that is not inside a string
    if i < len(lines) and lines[i].strip().startswith("def "):
        # Count parentheses to find the end of the signature
        depth = 0
        while i < len(lines):
            line = lines[i]
            depth += line.count("(") - line.count(")")
            i += 1
            if depth <= 0:
                break
    # Skip docstring
    if i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith('"""') or stripped.startswith("'''"):
            if (stripped.endswith('"""') and len(stripped) > 3) or (stripped.endswith("'''") and len(stripped) > 3):
                i += 1
            else:
                quote = stripped[:3]
                i += 1
                while i < len(lines) and quote not in lines[i]:
                    i += 1
                if i < len(lines):
                    i += 1
    # Skip blank lines
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    return i


def _normalize_for_diff_preserving(lines: list[str]) -> list[str]:
    """Normalize lines for diff comparison: strip trailing whitespace."""
    return [l.rstrip() for l in lines]


def _strip_leading_whitespace(lines: list[str]) -> list[str]:
    """Strip all leading whitespace from each line for comparison."""
    return [l.lstrip() for l in lines]


# ═══════════════════════════════════════════════════════════════════════════════
# forward diff with context grouping
# ═══════════════════════════════════════════════════════════════════════════════


def _normalize_quotes(line: str) -> str:
    """Normalize string quote styles for diff comparison.
    Replaces all double-quotes with single-quotes so that f"{x}" and f'{x}'
    compare as equal. Only for comparison; output uses original quotes.
    """
    return line.replace('"', "'")


def _diff_forward_clean(
    mod_forward_lines: list[str],
    base_forward_lines: list[str],
    base_forward_start_lineno: int,
) -> list[str]:
    """
    Compare forward method bodies. Uses SequenceMatcher with grouped opcodes
    to produce compact MSA diff blocks.

    base_forward_lines includes decorators + signature at the top.
    Returns MSA-formatted diff lines (including anchors).
    """
    mod_body_start = _find_method_body_start(mod_forward_lines)
    base_body_start = _find_method_body_start(base_forward_lines)

    mod_body = _normalize_for_diff_preserving(mod_forward_lines[mod_body_start:])
    base_body = _normalize_for_diff_preserving(base_forward_lines[base_body_start:])

    # If modular forward just calls super(), skip
    mod_clean = [l for l in mod_body if l.strip()]
    if len(mod_clean) == 1 and "super().forward" in mod_clean[0]:
        return []

    if not mod_body and not base_body:
        return []

    # If base body is empty (abstract method), show mod as additions
    base_clean = [l for l in base_body if l.strip()]
    if not base_clean and mod_body:
        anchor_line = base_forward_start_lineno + base_body_start
        result = [f"@L{anchor_line}"]
        for l in mod_body:
            if l.strip():
                result.append(f"  + {l}")
        return result

    # Normalize for comparison: strip leading whitespace AND normalize quotes
    base_stripped = _strip_leading_whitespace(base_body)
    mod_stripped = _strip_leading_whitespace(mod_body)
    base_norm = [_normalize_quotes(l) for l in base_stripped]
    mod_norm = [_normalize_quotes(l) for l in mod_stripped]

    sm = difflib.SequenceMatcher(None, base_norm, mod_norm)
    groups = sm.get_grouped_opcodes(n=2)

    result_blocks = []
    all_anchors = []

    for group in groups:
        anchors_in_group = []
        group_lines = []
        has_change = False

        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for k in range(i1, i2):
                    group_lines.append(f"  {base_body[k]}")
                continue

            has_change = True
            if tag in ("replace", "delete") and i2 > i1:
                anchor_line = base_forward_start_lineno + base_body_start + i1
                anchors_in_group.append(anchor_line)
            elif tag == "insert" and i1 > 0:
                anchor_line = base_forward_start_lineno + base_body_start + i1
                anchors_in_group.append(anchor_line)

            if tag == "replace":
                for k in range(i1, i2):
                    group_lines.append(f"  - {base_body[k]}")
                for k in range(j1, j2):
                    group_lines.append(f"  + {mod_body[k]}")
            elif tag == "delete":
                for k in range(i1, i2):
                    group_lines.append(f"  - {base_body[k]}")
            elif tag == "insert":
                for k in range(j1, j2):
                    group_lines.append(f"  + {mod_body[k]}")

        if has_change:
            if anchors_in_group:
                all_anchors.extend(anchors_in_group)
            result_blocks.append(group_lines)

    if not result_blocks:
        return []

    result = []
    for i, block in enumerate(result_blocks):
        if i > 0:
            result.append("")
        result.extend(block)

    anchor_str = ", ".join(f"@L{a}" for a in all_anchors)
    if anchor_str:
        result.insert(0, anchor_str)

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# init diff
# ═══════════════════════════════════════════════════════════════════════════════


def _detect_init_assignments(init_node: ast.FunctionDef | None) -> dict[str, str]:
    """Extract self.xxx = yyy assignments from an __init__ AST."""
    assignments = OrderedDict()
    if init_node is None:
        return assignments
    for stmt in init_node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    assignments[target.attr] = ast.unparse(stmt.value)
        elif isinstance(stmt, ast.AnnAssign):
            target = stmt.target
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                assignments[target.attr] = ast.unparse(stmt.value) if stmt.value else ""
    return assignments


def _parse_base_init_assignments(base_cls) -> dict[str, str]:
    """Parse self.xxx = yyy from base class __init__ using regex."""
    assignments = OrderedDict()
    try:
        src = inspect.getsource(base_cls.__init__)
    except (OSError, TypeError):
        return assignments
    for line in src.split("\n"):
        m = re.match(r"\s*self\.(\w+)\s*=\s*(.+?)\s*(?:#.*)?$", line)
        if m:
            assignments[m.group(1)] = m.group(2).rstrip()
    return assignments


def _diff_init(
    mod_init_node: ast.FunctionDef | None,
    base_init_assignments: dict[str, str],
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Returns (deleted_attr_names, added_name_val_pairs, override_name_newval_pairs).
    """
    mod_assignments = _detect_init_assignments(mod_init_node)

    # Only AttributeError() means explicit deletion. Everything else in base but not
    # in modular is INHERITED from super().__init__() — don't mention it.
    deleted = [name for name, val in mod_assignments.items() if 'AttributeError' in val]
    added = []
    for name, mod_val in mod_assignments.items():
        if 'AttributeError' in mod_val:
            continue  # handled as deletion above
        if name not in base_init_assignments:
            added.append((name, mod_val))

    overrides = []
    for name, mod_val in mod_assignments.items():
        if name in base_init_assignments:
            base_val = base_init_assignments[name]
            m = re.sub(r"\s+", "", mod_val)
            b = re.sub(r"\s+", "", base_val)
            if m != b:
                overrides.append((name, mod_val))

    return deleted, added, overrides


def _detect_submodule_swaps(
    mod_init_node: ast.FunctionDef | None,
    base_init_assignments: dict[str, str],
) -> list[tuple[str, str, str]]:
    """
    Detect submodule class replacements.
    Returns [(attr_name, old_class_name, new_expression), ...].
    """
    swaps = []
    if mod_init_node is None:
        return swaps
    mod_assignments = _detect_init_assignments(mod_init_node)
    for attr_name, mod_expr in mod_assignments.items():
        if attr_name in base_init_assignments:
            base_expr = base_init_assignments[attr_name]
            mod_cls_m = re.match(r"(\w+)\(.*\)", mod_expr.strip())
            base_cls_m = re.match(r"(\w+)\(.*\)", base_expr.strip())
            if mod_cls_m and base_cls_m:
                mod_cls = mod_cls_m.group(1)
                base_cls = base_cls_m.group(1)
                if mod_cls != base_cls:
                    swaps.append((attr_name, base_cls, mod_expr.strip()))
    return swaps


# ═══════════════════════════════════════════════════════════════════════════════
# class-level analysis
# ═══════════════════════════════════════════════════════════════════════════════

_SKIP_DECORATORS = {
    "auto_docstring",
    "auto_docstring()",
    "strict",
    "merge_with_config_defaults",
    "capture_outputs",
    "can_return_tuple",
}


def _detect_class_decorators(node: ast.ClassDef) -> list[str]:
    decorators = []
    for d in node.decorator_list:
        s = ast.unparse(d)
        base = s.split("(")[0].lstrip("@")
        if base in _SKIP_DECORATORS:
            continue
        if s.startswith("@deprecate_kwarg"):
            continue
        decorators.append(s)
    return decorators


def _msa_value(node: ast.expr | None) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Constant):
        if node.value is None:
            return "null"
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        if isinstance(node.value, str):
            return f'"{node.value}"'
        if isinstance(node.value, (int, float)):
            return str(node.value)
        return repr(node.value)
    if isinstance(node, ast.Name):
        if node.id == "AttributeError":
            return "AttributeError()"
        return node.id
    if isinstance(node, ast.Dict):
        items = [f"{_msa_value(k)}: {_msa_value(v)}" for k, v in zip(node.keys, node.values)]
        return "{" + ", ".join(items) + "}"
    if isinstance(node, ast.List):
        return "[" + ", ".join(_msa_value(el) for el in node.elts) + "]"
    if isinstance(node, ast.ListComp):
        return f"[{ast.unparse(node.elt)} for {ast.unparse(node.generators[0])}]"
    if isinstance(node, ast.Set):
        return "{" + ", ".join(_msa_value(el) for el in node.elts) + "}"
    if isinstance(node, ast.Tuple):
        return "(" + ", ".join(_msa_value(el) for el in node.elts) + ")"
    return ast.unparse(node)


def _msa_type_annotation(annotation: ast.expr | None) -> str:
    if annotation is None:
        return ""
    if isinstance(annotation, ast.Name):
        return annotation.id
    if isinstance(annotation, ast.Constant) and annotation.value is None:
        return "None"
    return ast.unparse(annotation)


def _detect_class_level_attrs(node: ast.ClassDef) -> list[dict]:
    """Detect class-level attribute assignments (not inside methods)."""
    attrs = []
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            attrs.append(
                {
                    "name": item.target.id,
                    "value": _msa_value(item.value) if item.value else "",
                    "annotation": _msa_type_annotation(item.annotation) if item.annotation else "",
                }
            )
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    val = _msa_value(item.value)
                    attrs.append(
                        {
                            "name": target.id,
                            "value": val,
                            "annotation": "",
                        }
                    )
    return attrs


# ═══════════════════════════════════════════════════════════════════════════════
# full definition for nn.Module-based classes
# ═══════════════════════════════════════════════════════════════════════════════


def _split_args(s: str) -> list[str]:
    """Split comma-separated args, respecting nested parens."""
    parts = []
    depth = 0
    current = []
    for ch in s:
        if ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            current.append(ch)
    if current:
        parts.append("".join(current).strip())
    return parts


def _simplify_init_assignment(name: str, expr: str, init_node: ast.FunctionDef) -> str:
    """Simplify self.xxx = expr into MSA field declaration."""
    e = expr.strip()

    # nn.Linear(...)
    m = re.match(r"nn\.Linear\((.+)\)$", e)
    if m:
        inner = m.group(1)
        parts = _split_args(inner)
        dims = parts[0] if parts else inner
        dims = parts[0]
        extras = []
        for p in parts[1:]:
            p = p.strip()
            if p == "bias=False" or p == "bias = False":
                extras.append("nobias")
            elif "dtype=" in p:
                extras.append(p)
        suffix = ", " + ", ".join(extras) if extras else ""
        return f"{name}: Linear = ({dims}){suffix}"

    # nn.Embedding(...)
    m = re.match(r"nn\.Embedding\((.+)\)$", e)
    if m:
        return f"{name} = nn.Embedding({m.group(1)})"

    # nn.Parameter(...)
    m = re.match(r"nn\.Parameter\((.+)\)$", e)
    if m:
        return f"{name}: param = {m.group(1)}"

    # nn.Buffer(...)
    m = re.match(r"nn\.Buffer\((.+?)\)$", e)
    if m:
        inner = m.group(1)
        # Strip persistent=... if present
        inner = re.sub(r",\s*persistent\s*=\s*\w+", "", inner)
        return f"{name}: buffer = {inner}"

    # Simple constructor: ClassName(config) or ClassName(config, arg)
    m = re.match(r"(\w+)\(config\)$", e)
    if m:
        return f"{name} = {e}"

    m = re.match(r"(\w+)\(config,\s*(.+)\)$", e)
    if m:
        return f"{name} = {e}"

    # Conditional: X(config) if cond else Y(config)
    m = re.match(r"(\w+)\(config\)\s+if\s+(.+?)\s+else\s+(\w+)\(config\)", e)
    if m:
        return f"{name} = {m.group(1)} | {m.group(3)} @ {m.group(2)}"

    # String/int/float literal
    if re.match(r"^(True|False|None|[0-9]+|'.*'|\".*\")$", e):
        return f"{name} = {e}"

    # Simple lookup: ACT2FN['...']
    if re.match(r"ACT2FN\[.+\]$", e):
        return f"{name} = {e}"

    # Expression with config.xxx
    if "config." in e:
        return f"{name} = {e}"

    return f"{name} = {e}"


def _format_forward_compact(forward_node: ast.FunctionDef) -> str:
    """Format a forward method compactly for MSA."""
    forward_src = _dedent(ast.unparse(forward_node))
    lines = forward_src.split("\n")
    body_start = _find_method_body_start(lines)
    body = lines[body_start:]
    # Keep non-blank lines with their original indentation
    clean = [l for l in body if l.strip()]

    if not clean:
        return ""

    if len(clean) == 1:
        return f'forward: "{clean[0].strip()}"'

    if len(clean) <= 12:
        out = ["forward:"]
        for l in clean:
            out.append(f"  {l}")
        return "\n".join(out)

    return f"forward: <{len(clean)} lines, see source>"


def _generate_nn_module_definition(class_node: ast.ClassDef) -> list[str]:
    """Generate full MSA definition for a class inheriting from nn.Module."""
    lines = []
    init_node = None
    forward_node = None
    for item in class_node.body:
        if isinstance(item, ast.FunctionDef):
            if item.name == "__init__":
                init_node = item
            elif item.name == "forward":
                forward_node = item

    if init_node:
        assignments = _detect_init_assignments(init_node)
        for name, expr in assignments.items():
            lines.append(_simplify_init_assignment(name, expr, init_node))

    if forward_node:
        fwd = _format_forward_compact(forward_node)
        if fwd:
            lines.append(fwd)

    return lines


# ═══════════════════════════════════════════════════════════════════════════════
# import resolution
# ═══════════════════════════════════════════════════════════════════════════════


def _build_import_map(tree: ast.Module) -> dict[str, tuple[str, str]]:
    import_map = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                parts = alias.name.split(".")
                import_map[alias.asname or parts[-1]] = (alias.name, parts[-1])
        elif isinstance(stmt, ast.ImportFrom):
            module = stmt.module or ""
            for alias in stmt.names:
                name = alias.asname or alias.name
                import_map[name] = (module, alias.name)
    return import_map


def _resolve_base_class(
    class_name: str,
    base_name: str,
    import_map: dict[str, tuple[str, str]],
    tree: ast.Module,
    modular_path: str,
) -> type | None:
    if _is_nn_module_base(base_name):
        return None

    # 1) import map lookup
    if base_name in import_map:
        mod_name, cls_name = import_map[base_name]
        cls, _ = _import_class(mod_name, cls_name)
        if cls:
            return cls

    # 2) scan all import-from statements
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module:
            cls, _ = _import_class(stmt.module, base_name)
            if cls:
                return cls

    # 3) try same package as modular file
    try:
        rel = os.path.relpath(modular_path)
        rel = rel.removeprefix("src/")
        pkg = rel.replace(".py", "").replace("/", ".").replace("\\", ".")
        cls, _ = _import_class(pkg, base_name)
        if cls:
            return cls
    except Exception:
        return None


def _determine_section_type(class_name: str, class_node: ast.ClassDef) -> str:
    name_lower = class_name.lower()
    if "config" in name_lower:
        return "config"
    if "layer" in name_lower:
        return "layer"
    for base in class_node.bases:
        base_id = _get_base_id(base)
        if base_id == "PreTrainedModel":
            return "model"
        if "Model" in base_id and "Pre" not in base_id:
            return "model"
        if "ForCausalLM" in base_id:
            return "model"
    return "module"


# ═══════════════════════════════════════════════════════════════════════════════
# section generator
# ═══════════════════════════════════════════════════════════════════════════════


def generate_msa_section(
    class_name: str,
    class_node: ast.ClassDef,
    base_cls: type | None,
    section_type: str,
) -> list[str]:
    lines = []

    # base name (use full expression like nn.Linear, not just Linear)
    base_name = ""
    for base in class_node.bases:
        if isinstance(base, ast.Attribute):
            base_name = ast.unparse(base)  # e.g. nn.Linear
        else:
            base_name = _get_base_id(base) or ast.unparse(base)
        break

    # header
    if base_name and not _is_nn_module_base(base_name):
        if section_type == "config":
            lines.append(f"[config {class_name}({base_name})]")
        else:
            lines.append(f"[{section_type} {class_name}({base_name})]")
    else:
        if section_type == "config":
            lines.append(f"[config {class_name}]")
        else:
            lines.append(f"[{section_type} {class_name}]")

    # decorators
    for d in _detect_class_decorators(class_node):
        lines.append(d)

    # class-level attrs (for configs, values come from config.json — strip defaults)
    for attr in _detect_class_level_attrs(class_node):
        parts = [attr["name"]]
        if attr["annotation"]:
            parts.append(f": {attr['annotation']}")
        if attr["value"] and section_type != "config":
            parts.append(f" = {attr['value']}")
        lines.append("".join(parts))

    # ── nn.Module base → full definition ──
    if base_cls is None or _is_nn_module_base(base_name):
        full_def = _generate_nn_module_definition(class_node)
        if full_def:
            lines.append("----------")
            lines.extend(full_def)
        return lines

    # ── meaningful base → diff ──
    mod_init_node = None
    mod_forward_node = None
    for item in class_node.body:
        if isinstance(item, ast.FunctionDef):
            if item.name == "__init__":
                mod_init_node = item
            elif item.name == "forward":
                mod_forward_node = item

    base_init_assignments = _parse_base_init_assignments(base_cls)
    deleted, added, overrides = _diff_init(mod_init_node, base_init_assignments)
    swaps = _detect_submodule_swaps(mod_init_node, base_init_assignments)

    has_init = bool(deleted or added or overrides or swaps)

    if has_init:
        if section_type in ("layer", "model"):
            lines.append("----------")

        if swaps:
            for attr_name, old_cls_name, new_expr in swaps:
                lines.append(f" ~ {old_cls_name}: {new_expr}")

        # Remaining init changes (non-swap attrs only)
        swap_attrs = {s[0] for s in swaps}
        remaining_deleted = [d for d in deleted if d not in swap_attrs]
        remaining_added = [(n, v) for n, v in added if n not in swap_attrs]
        remaining_overrides = [(n, v) for n, v in overrides if n not in swap_attrs]

        if remaining_deleted or remaining_added or remaining_overrides:
            if section_type not in ("layer", "model"):
                lines.append("init:")

            if remaining_deleted:
                lines.append(f"  -- [{', '.join(remaining_deleted)}] --")

            for name, expr in remaining_added:
                lines.append(f"  + self.{name} = {expr}")

            for name, expr in remaining_overrides:
                # Parameter override (no self., no constructor call)
                if "self." not in expr and not re.search(r"\w+\(", expr):
                    lines.append(f"  {name} = {expr}")
                else:
                    lines.append(f"  ~ self.{name} = {expr}")
        else:
            has_init = False  # only swaps, already shown

    # ── forward diff ──
    if mod_forward_node:
        base_fwd_info = _get_method_source_lines(base_cls, "forward")
        if base_fwd_info:
            base_fwd_lines, base_fwd_start = base_fwd_info

            # Modular forward source
            mod_fwd_src = _dedent(ast.unparse(mod_forward_node))
            mod_fwd_lines = mod_fwd_src.split("\n")

            fwd_diff_lines = _diff_forward_clean(mod_fwd_lines, base_fwd_lines, base_fwd_start)

            if fwd_diff_lines:
                if has_init:
                    lines.append("----------")
                # Format: "forward: @L..." on first line, then diff lines
                anchor = fwd_diff_lines[0]
                if anchor.startswith("@"):
                    lines.append(f"forward: {fwd_diff_lines[0]}")
                    lines.extend(fwd_diff_lines[1:])
                else:
                    lines.append("forward:")
                    lines.extend(fwd_diff_lines)

    return lines


# ═══════════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════════


def convert_modular_to_msa(modular_path: str) -> str:
    with open(modular_path, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source)
    _set_parents(tree)

    file_dir = os.path.dirname(os.path.abspath(modular_path))
    basename = os.path.basename(modular_path)

    transformers_root = os.path.abspath(os.path.join(file_dir, ".."))
    if transformers_root not in sys.path:
        sys.path.insert(0, transformers_root)

    import_map = _build_import_map(tree)

    msa_lines = []
    model_name = basename.replace("modular_", "").replace(".py", "")
    msa_lines.append(f"# {model_name}.msa — generated from {basename}")
    msa_lines.append("")

    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]

    for class_node in classes:
        class_name = class_node.name

        base_name = ""
        for base in class_node.bases:
            base_name = _get_base_id(base) or ast.unparse(base)
            break

        base_cls = _resolve_base_class(class_name, base_name, import_map, tree, modular_path)
        section_type = _determine_section_type(class_name, class_node)

        section = generate_msa_section(class_name, class_node, base_cls, section_type)
        msa_lines.extend(section)
        msa_lines.append("")

    return "\n".join(msa_lines)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert a modular_*.py file to an .msa file showing diffs from base classes."
    )
    parser.add_argument("input", help="Path to the modular_*.py file")
    parser.add_argument("-o", "--output", help="Output .msa file path (default: stdout)")
    parser.add_argument("--section", help="Only output a specific class section")
    args = parser.parse_args()

    msa_content = convert_modular_to_msa(args.input)

    if args.section:
        sections = msa_content.split("\n\n")
        matching = []
        for s in sections:
            if s.strip().startswith("[") and args.section in s.split("\n")[0]:
                matching.append(s)
        if matching:
            msa_content = "\n\n".join(matching)
        else:
            print(f"Section for '{args.section}' not found.", file=sys.stderr)
            sys.exit(1)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(msa_content)
        print(f"Wrote {args.output}")
    else:
        print(msa_content)


if __name__ == "__main__":
    main()
