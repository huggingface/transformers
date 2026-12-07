#!/usr/bin/env python3
"""
Convert a full modeling_*.py file (WITHOUT a modular source) into an .msa file.

Since there's no modular to tell us the base classes, we discover the best parent
for each class using pattern matching against a built-in canonical atlas of known
transformer module signatures.

Usage:
    python utils/msa_modeling_converter.py src/transformers/models/ergo/modeling_ergo.py
    python utils/msa_modeling_converter.py src/transformers/models/ergo/modeling_ergo.py -o ergo.msa
"""

import ast
import importlib
import inspect
import os
import re
import sys
import textwrap
from collections import OrderedDict

# ═══════════════════════════════════════════════════════════════════════════════
# helpers (shared with msa_modular_converter.py)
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
# source body extraction (from msa_modular_converter.py)
# ═══════════════════════════════════════════════════════════════════════════════


def _find_method_body_start(lines: list[str]) -> int:
    if not lines:
        return 0
    i = 0
    while i < len(lines) and lines[i].strip().startswith("@"):
        i += 1
    if i < len(lines) and lines[i].strip().startswith("def "):
        depth = 0
        while i < len(lines):
            line = lines[i]
            depth += line.count("(") - line.count(")")
            i += 1
            if depth <= 0:
                break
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
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    return i


def _normalize_for_diff_preserving(lines: list[str]) -> list[str]:
    return [l.rstrip() for l in lines]


def _strip_leading_whitespace(lines: list[str]) -> list[str]:
    return [l.lstrip() for l in lines]


# ═══════════════════════════════════════════════════════════════════════════════
# forward diff with context grouping (from msa_modular_converter.py)
# ═══════════════════════════════════════════════════════════════════════════════


def _normalize_quotes(line: str) -> str:
    return line.replace('"', "'")


def _diff_forward_clean(
    mod_forward_lines: list[str],
    base_forward_lines: list[str],
    base_forward_start_lineno: int,
) -> list[str]:
    import difflib

    mod_body_start = _find_method_body_start(mod_forward_lines)
    base_body_start = _find_method_body_start(base_forward_lines)

    mod_body = _normalize_for_diff_preserving(mod_forward_lines[mod_body_start:])
    base_body = _normalize_for_diff_preserving(base_forward_lines[base_body_start:])

    mod_clean = [l for l in mod_body if l.strip()]
    if len(mod_clean) == 1 and "super().forward" in mod_clean[0]:
        return []

    if not mod_body and not base_body:
        return []

    base_clean = [l for l in base_body if l.strip()]
    if not base_clean and mod_body:
        anchor_line = base_forward_start_lineno + base_body_start
        result = [f"@L{anchor_line}"]
        for l in mod_body:
            if l.strip():
                result.append(f"  + {l}")
        return result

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
# init diff (from msa_modular_converter.py)
# ═══════════════════════════════════════════════════════════════════════════════


def _detect_init_assignments(init_node: ast.FunctionDef | None) -> dict[str, str]:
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
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str, str]]]:
    mod_assignments = _detect_init_assignments(mod_init_node)

    deleted = [name for name in base_init_assignments if name not in mod_assignments]
    added = []
    for name, mod_val in mod_assignments.items():
        if name not in base_init_assignments:
            added.append((name, mod_val))

    overrides = []
    for name, mod_val in mod_assignments.items():
        if name in base_init_assignments:
            base_val = base_init_assignments[name]
            m = re.sub(r"\s+", "", mod_val)
            b = re.sub(r"\s+", "", base_val)
            if m != b:
                overrides.append((name, base_val, mod_val))

    return deleted, added, overrides


def _detect_submodule_swaps(
    mod_init_node: ast.FunctionDef | None,
    base_init_assignments: dict[str, str],
) -> list[tuple[str, str, str]]:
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
# MSA value / type helpers (from msa_modular_converter.py)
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
# init assignment simplification (from msa_modular_converter.py)
# ═══════════════════════════════════════════════════════════════════════════════


def _split_args(s: str) -> list[str]:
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
    e = expr.strip()

    m = re.match(r"nn\.Linear\((.+)\)$", e)
    if m:
        inner = m.group(1)
        parts = _split_args(inner)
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

    m = re.match(r"nn\.Embedding\((.+)\)$", e)
    if m:
        return f"{name} = nn.Embedding({m.group(1)})"

    m = re.match(r"nn\.Parameter\((.+)\)$", e)
    if m:
        return f"{name}: param = {m.group(1)}"

    m = re.match(r"nn\.Buffer\((.+?)\)$", e)
    if m:
        inner = m.group(1)
        inner = re.sub(r",\s*persistent\s*=\s*\w+", "", inner)
        return f"{name}: buffer = {inner}"

    m = re.match(r"(\w+)\(config\)$", e)
    if m:
        return f"{name} = {e}"

    m = re.match(r"(\w+)\(config,\s*(.+)\)$", e)
    if m:
        return f"{name} = {e}"

    m = re.match(r"(\w+)\(config\)\s+if\s+(.+?)\s+else\s+(\w+)\(config\)", e)
    if m:
        return f"{name} = {m.group(1)} | {m.group(3)} @ {m.group(2)}"

    if re.match(r"^(True|False|None|[0-9]+|'.*'|\".*\")$", e):
        return f"{name} = {e}"

    if re.match(r"ACT2FN\[.+\]$", e):
        return f"{name} = {e}"

    if "config." in e:
        return f"{name} = {e}"

    return f"{name} = {e}"


def _format_forward_compact(forward_node: ast.FunctionDef) -> str:
    forward_src = _dedent(ast.unparse(forward_node))
    lines = forward_src.split("\n")
    body_start = _find_method_body_start(lines)
    body = lines[body_start:]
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


# ── attribute categorisation for grouped diff output ──

# Order groups appear in output; uncategorised attrs go last under "other"
_ATTR_CATEGORY_ORDER = [
    "config",        # config, model_config, layer_idx, etc.
    "scalar",        # head_dim, scaling, num_heads, is_causal, etc.
    "linear",        # nn.Linear projections
    "norm",          # LayerNorm, RMSNorm
    "embedding",     # nn.Embedding
    "activation",    # act_fn
    "dropout",       # nn.Dropout
    "submodule",     # other nn.Module submodules (indexer, compressor, experts, etc.)
    "parameter",     # nn.Parameter
    "buffer",        # nn.Buffer
]


def _categorise_attr(name: str, expr: str) -> str:
    """Return the category label for an init assignment."""
    e = expr.strip()
    nl = name.lower()

    # config / layer_idx / model_config
    if name in ("config", "model_config", "layer_idx", "layer_id"):
        return "config"
    if re.match(r"^(config|model_config)\.", e):
        return "scalar"  # simple config reads are scalars

    # nn.Linear
    if re.match(r"nn\.Linear\(", e):
        return "linear"

    # norms
    if re.match(r"nn\.(LayerNorm|RMSNorm|GroupNorm|BatchNorm)\w*\(", e):
        return "norm"
    if "norm" in nl and ("RMS" in e or "Norm" in e or "norm" in e):
        return "norm"

    # embedding
    if re.match(r"nn\.Embedding\(", e):
        return "embedding"

    # activation
    if "act_fn" in nl or re.match(r"ACT2FN\[", e):
        return "activation"

    # dropout
    if re.match(r"nn\.Dropout\w*\(", e):
        return "dropout"

    # nn.Parameter
    if re.match(r"nn\.Parameter\(", e):
        return "parameter"

    # nn.Buffer
    if re.match(r"nn\.Buffer\(", e):
        return "buffer"

    # submodule constructors: ClassName(config, ...) — any call that's not a simple config read
    if re.match(r"\w+\(.*config.*\)", e) and not re.match(r"^(True|False|None|\d+|'.*'|\".*\"|config\.|self\.)", e):
        return "submodule"

    # nn.ModuleList, nn.Sequential
    if re.match(r"nn\.(ModuleList|Sequential)\(", e):
        return "submodule"

    # scalars: config.xxx reads, simple arithmetic, constants
    if re.match(r"^(True|False|None|\d+(?:\.\d+)?)$", e):
        return "scalar"
    if re.match(r"^config\.", e):
        return "scalar"
    if re.match(r"^self\.", e):
        return "scalar"
    # arithmetic expressions involving config or self attrs (no function calls)
    if re.search(r"(config|self)\.\w+", e) and not re.match(r"\w+\(", e):
        return "scalar"
    # parenthesised arithmetic: (x / y) ** z
    if re.match(r"^\(.+\)\s*\*\*", e):
        return "scalar"

    return "other"


def _emit_full_diff_init(class_node: ast.ClassDef) -> list[str]:
    """Emit ALL __init__ assignments with + prefix, grouped by category.

    This is used when no parent class was discovered — everything is an addition
    over the empty nn.Module base, but we still use diff notation for consistency.
    """
    lines = []
    init_node = None
    forward_node = None
    for item in class_node.body:
        if isinstance(item, ast.FunctionDef):
            if item.name == "__init__":
                init_node = item
            elif item.name == "forward":
                forward_node = item

    if not init_node:
        if forward_node:
            fwd = _format_forward_compact(forward_node)
            if fwd:
                lines.append(fwd)
        return lines

    assignments = _detect_init_assignments(init_node)
    if not assignments:
        if forward_node:
            fwd = _format_forward_compact(forward_node)
            if fwd:
                lines.append(fwd)
        return lines

    # Group by category
    grouped: dict[str, list[tuple[str, str]]] = {cat: [] for cat in _ATTR_CATEGORY_ORDER}
    grouped["other"] = []

    for name, expr in assignments.items():
        cat = _categorise_attr(name, expr)
        if cat not in grouped:
            cat = "other"
        simplified = _simplify_init_assignment(name, expr, init_node)
        grouped[cat].append((name, simplified))

    # Emit grouped additions — separator only between non-empty categories
    non_empty = [cat for cat in _ATTR_CATEGORY_ORDER if grouped.get(cat)]
    if grouped.get("other"):
        non_empty.append("other")
    for i, cat in enumerate(non_empty):
        items = grouped.get(cat, [])
        if not items:
            continue
        if i > 0:
            lines.append("  # --")
        for _name, simplified in items:
            lines.append(f"  + {simplified}")

    if forward_node:
        fwd = _format_forward_compact(forward_node)
        if fwd:
            lines.append(fwd)

    return lines


# ═══════════════════════════════════════════════════════════════════════════════
# class signature extraction
# ═══════════════════════════════════════════════════════════════════════════════


def _extract_class_signature(class_node: ast.ClassDef) -> dict:
    """
    Extract a structural signature from a class definition for pattern matching.

    Returns a dict with:
      - attr_names: set of attribute names assigned in __init__
      - attr_types: dict of attr_name -> type hint string (e.g. 'Linear', 'Parameter', 'Buffer')
      - decorators: set of decorator names (e.g. '@use_experts_implementation')
      - methods: set of method names (beyond __init__)
      - class_attrs: set of class-level attribute names
      - base_names: list of base class names
      - init_assignments: OrderedDict of attr_name -> expression
    """
    sig = {
        "attr_names": set(),
        "attr_types": {},
        "decorators": set(),
        "methods": set(),
        "class_attrs": set(),
        "base_names": [],
        "init_assignments": OrderedDict(),
    }

    for base in class_node.bases:
        sig["base_names"].append(_get_base_id(base))

    for d in class_node.decorator_list:
        s = ast.unparse(d)
        base = s.split("(")[0].lstrip("@")
        if base not in _SKIP_DECORATORS and not s.startswith("@deprecate_kwarg"):
            sig["decorators"].add(base)

    for item in class_node.body:
        if isinstance(item, ast.FunctionDef):
            sig["methods"].add(item.name)
            if item.name == "__init__":
                sig["init_assignments"] = _detect_init_assignments(item)
                for attr_name, expr in sig["init_assignments"].items():
                    sig["attr_names"].add(attr_name)
                    # Infer type from expression
                    sig["attr_types"][attr_name] = _infer_attr_type(expr, item)
        elif isinstance(item, (ast.AnnAssign, ast.Assign)):
            name = None
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                name = item.target.id
            elif isinstance(item, ast.Assign):
                for t in item.targets:
                    if isinstance(t, ast.Name):
                        name = t.id
                        break
            if name:
                sig["class_attrs"].add(name)

    return sig


def _infer_attr_type(expr: str, init_node: ast.FunctionDef) -> str:
    """Infer the type of an attribute from its init assignment expression."""
    e = expr.strip()

    if re.match(r"nn\.Linear\(.*\)", e):
        return "Linear"
    if re.match(r"nn\.Embedding\(.*\)", e):
        return "Embedding"
    if re.match(r"nn\.Parameter\(.*\)", e):
        return "Parameter"
    if re.match(r"nn\.Buffer\(.*\)", e):
        return "Buffer"
    if re.match(r"nn\.ModuleList\(.*\)", e):
        return "ModuleList"
    if re.match(r"nn\.Dropout\(.*\)", e):
        return "Dropout"
    if re.match(r"nn\.LayerNorm\(.*\)", e):
        return "LayerNorm"
    if re.match(r"ACT2FN\[.*\]", e):
        return "act_fn"
    if re.match(r"nn\.Sequential\(.*\)", e):
        return "Sequential"
    if re.match(r"nn\.Conv\d+d\(.*\)", e):
        return "Conv"
    if re.match(r"nn\.LayerNorm\(.*\)", e):
        return "LayerNorm"
    if "nn." in e:
        m = re.match(r"nn\.(\w+)\(.*\)", e)
        if m:
            return m.group(1)
    # Check for constructor calls: ClassName(config, ...)
    m = re.match(r"(\w+)\(.*\)", e)
    if m:
        return m.group(1)
    return "other"


# ═══════════════════════════════════════════════════════════════════════════════
# canonical atlas — known parent class signatures
# ═══════════════════════════════════════════════════════════════════════════════


def _build_canonical_atlas() -> dict[str, dict]:
    """
    Returns a dict of canonical parent class name -> signature dict.

    Each signature dict has:
      - required_attrs: set of attribute names that MUST be present
      - optional_attrs: set of attribute names that MAY be present (bonus if found)
      - forbidden_attrs: set of attribute names that MUST NOT be present (penalty)
      - required_decorators: set of decorator names that MUST be present
      - optional_decorators: set of decorator names that MAY be present
      - required_methods: set of method names that MUST be present
      - base_constraint: string constraint on base class (e.g. 'GradientCheckpointingLayer')
      - module_path: (module_name, class_name) for importing the canonical class
    """
    atlas = {}

    # ── Attention variants ──

    # Llama-style: q_proj, k_proj, v_proj, o_proj (separate Q/K/V)
    atlas["LlamaAttention"] = {
        "required_attrs": {"q_proj", "k_proj", "v_proj", "o_proj", "config", "layer_idx", "head_dim", "scaling"},
        "optional_attrs": {"num_key_value_groups", "attention_dropout", "is_causal", "qk_norm", "q_norm", "k_norm", "sliding_window"},
        "forbidden_attrs": {"qkv_proj"},
        "required_decorators": set(),
        "optional_decorators": {"use_kernelized_func"},
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.llama.modeling_llama", "LlamaAttention"),
    }

    # QKV-fused attention (single qkv_proj instead of q/k/v_proj)
    # Use Phi3 as the canonical QKV-fused attention — it has qkv_proj + o_proj with no q_norm/k_norm
    atlas["QKVAttention"] = {
        "required_attrs": {"qkv_proj", "o_proj", "config", "layer_idx", "head_dim", "scaling"},
        "optional_attrs": {"num_key_value_groups", "attention_dropout", "is_causal", "q_norm", "k_norm", "sliding_window", "qk_scale"},
        "forbidden_attrs": {"q_proj", "k_proj"},
        "required_decorators": set(),
        "optional_decorators": {"use_kernelized_func"},
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.phi3.modeling_phi3", "Phi3Attention"),
    }

    # Cohere-style: q_proj, k_proj, v_proj, o_proj + q_norm, k_norm
    atlas["CohereAttention"] = {
        "required_attrs": {"q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "config", "layer_idx"},
        "optional_attrs": {"num_key_value_groups", "head_dim", "scaling", "attention_dropout", "is_causal", "sliding_window"},
        "forbidden_attrs": {"qkv_proj"},
        "required_decorators": set(),
        "optional_decorators": {"use_kernelized_func"},
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.cohere.modeling_cohere", "CohereAttention"),
    }

    # ── MLP variants ──

    # Llama-style gated MLP: gate_proj, up_proj, down_proj
    atlas["LlamaMLP"] = {
        "required_attrs": {"gate_proj", "up_proj", "down_proj", "act_fn"},
        "optional_attrs": {"config", "hidden_size", "intermediate_size"},
        "forbidden_attrs": {"gate_up_proj"},
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.llama.modeling_llama", "LlamaMLP"),
    }

    # Simple MLP: up_proj, down_proj only (no gate). Canonical: ApertusMLP.
    atlas["SimpleMLP"] = {
        "required_attrs": {"up_proj", "down_proj", "act_fn"},
        "optional_attrs": {"config", "hidden_size", "intermediate_size"},
        "forbidden_attrs": {"gate_proj", "gate_up_proj"},
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.apertus.modeling_apertus", "ApertusMLP"),
    }

    # ── Expert variants ──

    # MoE expert with @use_experts_implementation
    atlas["MixtralExpert"] = {
        "required_attrs": {"up_proj", "down_proj", "act_fn"},
        "optional_attrs": {"config", "num_experts", "post_expert_norm"},
        "forbidden_attrs": {"gate_up_proj", "gate_proj"},
        "required_decorators": {"use_experts_implementation"},
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.mixtral.modeling_mixtral", "MixtralExperts"),
    }

    # MoE expert with fused gate_up_proj
    atlas["FusedMoEExpert"] = {
        "required_attrs": {"gate_up_proj", "down_proj", "act_fn"},
        "optional_attrs": {"config", "num_experts", "post_expert_norm"},
        "forbidden_attrs": {"gate_proj", "up_proj"},
        "required_decorators": {"use_experts_implementation"},
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.deepseek_v3.modeling_deepseek_v3", "DeepseekV3Experts"),
    }

    # ── Router variants ──

    # TopK router with e_score_correction_bias
    atlas["MixtralTopKRouter"] = {
        "required_attrs": {"e_score_correction_bias", "top_k"},
        "optional_attrs": {"config", "linear", "routed_scaling_factor", "top_k"},
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.mixtral.modeling_mixtral", "MixtralTopKRouter"),
    }

    # ── Norm variants ──

    # RMSNorm
    atlas["LlamaRMSNorm"] = {
        "required_attrs": {"weight", "eps"},
        "optional_attrs": set(),
        "forbidden_attrs": {"bias"},
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.llama.modeling_llama", "LlamaRMSNorm"),
    }

    # LayerNorm
    atlas["LayerNorm"] = {
        "required_attrs": {"weight", "bias", "eps"},
        "optional_attrs": set(),
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("torch.nn", "LayerNorm"),
    }

    # ── DecoderLayer variants ──

    # Standard decoder layer
    atlas["LlamaDecoderLayer"] = {
        "required_attrs": {"self_attn", "mlp", "input_layernorm", "post_attention_layernorm"},
        "optional_attrs": {"hidden_size", "pre_feedforward_layernorm", "post_feedforward_layernorm"},
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "GradientCheckpointingLayer",
        "module_path": ("transformers.models.llama.modeling_llama", "LlamaDecoderLayer"),
    }

    # Decoder layer with residual gates (Ergo-style)
    atlas["GatedDecoderLayer"] = {
        "required_attrs": {
            "self_attn", "mlp", "input_layernorm", "post_attention_layernorm",
            "pre_feedforward_layernorm", "post_feedforward_layernorm",
            "attention_residual_gate", "feedforward_residual_gate",
        },
        "optional_attrs": {"hidden_size"},
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "GradientCheckpointingLayer",
        "module_path": ("transformers.models.ergo.modeling_ergo", "ErgoDecoderLayer"),
    }

    # ── Model variants ──

    # Standard decoder model (auto_docstring is stripped, so it's optional here)
    atlas["LlamaModel"] = {
        "required_attrs": {"embed_tokens", "layers", "norm", "rotary_emb"},
        "optional_attrs": {"padding_idx", "vocab_size", "gradient_checkpointing"},
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": {"auto_docstring"},
        "required_methods": {"forward"},
        "base_constraint": "",  # accept any base — models often inherit custom PreTrainedModel
        "module_path": ("transformers.models.llama.modeling_llama", "LlamaModel"),
    }

    # ForCausalLM head (auto_docstring is stripped, so it's optional)
    atlas["LlamaForCausalLM"] = {
        "required_attrs": {"model", "lm_head", "vocab_size"},
        "optional_attrs": set(),
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": {"auto_docstring"},
        "required_methods": {"forward"},
        "base_constraint": "",  # accept any base
        "module_path": ("transformers.models.llama.modeling_llama", "LlamaForCausalLM"),
    }

    # PreTrainedModel
    atlas["PreTrainedModel"] = {
        "required_attrs": set(),
        "optional_attrs": set(),
        "forbidden_attrs": set(),
        "required_decorators": {"auto_docstring"},
        "optional_decorators": set(),
        "required_methods": {"_init_weights"},
        "base_constraint": "PreTrainedModel",
        "module_path": ("transformers.modeling_utils", "PreTrainedModel"),
    }

    # ── MLA (Multi-head Latent Attention) — DeepseekV3 style ──
    atlas["MLAAttention"] = {
        "required_attrs": {
            "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
            "v_head_dim", "q_a_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj",
        },
        "optional_attrs": {
            "q_proj", "q_b_proj", "q_a_layernorm", "kv_a_layernorm",
            "k_rope_only_layernorm", "scaling", "q_lora_scale", "kv_lora_scale",
            "config", "layer_idx", "hidden_size", "num_heads", "head_dim",
            "num_key_value_groups", "attention_dropout", "is_causal",
            "g_proj", "indexer", "compressor", "sliding_window",
        },
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.deepseek_v3.modeling_deepseek_v3", "DeepseekV3Attention"),
    }

    # ── Per-layer-config attention (Dots3Note style) ──
    # Key marker: config = config.per_layer_config[layer_idx] in __init__
    atlas["PerLayerConfigAttention"] = {
        "required_attrs": {
            "config", "model_config", "layer_idx",
            "q_proj", "k_proj", "v_proj", "o_proj",
        },
        "optional_attrs": {
            "head_dim", "num_heads", "num_key_value_heads", "num_key_value_groups",
            "scaling", "attention_dropout", "is_causal", "sliding_window",
            "q_norm", "k_norm", "qk_norm",
            "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
            "v_head_dim", "q_a_proj", "kv_a_proj_with_mqa",
            "indexer", "g_proj", "compressor",
        },
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.dots3_note.modeling_dots3_note", "Dots3NoteTextAttention"),
    }

    # ── Gated attention — attention with a gate_proj (g_proj) for gating ──
    atlas["GatedAttention"] = {
        "required_attrs": {"q_proj", "k_proj", "v_proj", "o_proj", "g_proj", "config", "layer_idx"},
        "optional_attrs": {
            "head_dim", "scaling", "num_key_value_groups", "attention_dropout",
            "is_causal", "sliding_window", "q_norm", "k_norm",
        },
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.dots3_note.modeling_dots3_note", "Dots3NoteTextAttention"),
    }

    # ── Indexed attention — attention with an indexer submodule ──
    atlas["IndexedAttention"] = {
        "required_attrs": {"q_proj", "k_proj", "v_proj", "o_proj", "indexer", "config", "layer_idx"},
        "optional_attrs": {
            "head_dim", "scaling", "num_key_value_groups", "attention_dropout",
            "is_causal", "sliding_window", "q_norm", "k_norm",
        },
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.dots3_note.modeling_dots3_note", "Dots3NoteTextAttention"),
    }

    # ── Compressed attention — attention with a compressor submodule ──
    atlas["CompressedAttention"] = {
        "required_attrs": {"q_proj", "k_proj", "v_proj", "o_proj", "compressor", "config", "layer_idx"},
        "optional_attrs": {
            "head_dim", "scaling", "num_key_value_groups", "attention_dropout",
            "is_causal", "sliding_window", "q_norm", "k_norm",
        },
        "forbidden_attrs": set(),
        "required_decorators": set(),
        "optional_decorators": set(),
        "required_methods": {"forward"},
        "base_constraint": "nn.Module",
        "module_path": ("transformers.models.dots3_note.modeling_dots3_note", "Dots3NoteTextAttention"),
    }

    return atlas


# ═══════════════════════════════════════════════════════════════════════════════
# scoring — match a class signature against canonical atlas entries
# ═══════════════════════════════════════════════════════════════════════════════


def _score_match(sig: dict, canonical_name: str, canonical_sig: dict) -> tuple[int, str]:
    """
    Score how well a class signature matches a canonical atlas entry.
    Returns (score, reason_string).
    """
    score = 0
    reasons = []

    # ── Required attributes (hard filter) ──
    missing_required = canonical_sig["required_attrs"] - sig["attr_names"]
    if missing_required:
        return (-1000, f"missing required attrs: {missing_required}")

    # ── Forbidden attributes (hard filter) ──
    forbidden_found = canonical_sig["forbidden_attrs"] & sig["attr_names"]
    if forbidden_found:
        return (-1000, f"found forbidden attrs: {forbidden_found}")

    # ── Required decorators (hard filter) ──
    missing_decorators = canonical_sig["required_decorators"] - sig["decorators"]
    if missing_decorators:
        # Special case: auto_docstring is often stripped from modeling files
        if missing_decorators != {"auto_docstring"}:
            return (-1000, f"missing required decorators: {missing_decorators}")

    # ── Required methods (hard filter) ──
    missing_methods = canonical_sig["required_methods"] - sig["methods"]
    if missing_methods:
        return (-1000, f"missing required methods: {missing_methods}")

    # ── Base constraint ──
    if canonical_sig["base_constraint"]:
        constraints = set(canonical_sig["base_constraint"].split(","))
        base_set = set(sig["base_names"])
        if not (constraints & base_set) and canonical_sig["base_constraint"] != "nn.Module":
            # nn.Module is the universal default, so skip the constraint check for it
            pass  # soft penalty, not hard filter
        elif constraints & base_set:
            score += 5  # bonus for matching base constraint

    # ── Attribute name matches ──
    matched_required = canonical_sig["required_attrs"] & sig["attr_names"]
    score += len(matched_required) * 1

    matched_optional = canonical_sig["optional_attrs"] & sig["attr_names"]
    score += len(matched_optional) * 1

    # ── Attribute type matches ──
    # Compare inferred types for shared attrs
    # We only check the key structural attrs for type matching
    key_attrs = canonical_sig["required_attrs"] | canonical_sig["optional_attrs"]
    for attr in key_attrs & sig["attr_names"]:
        sig_type = sig["attr_types"].get(attr, "unknown")
        # Expected types based on canonical name
        expected = _expected_attr_type(canonical_name, attr)
        if expected and sig_type == expected:
            score += 2
            reasons.append(f"type:{attr}={sig_type}")

    # ── Decorator matches ──
    matched_decorators = canonical_sig["optional_decorators"] & sig["decorators"]
    score += len(matched_decorators) * 5

    # ── Method matches ──
    matched_methods = canonical_sig["required_methods"] & sig["methods"]
    score += len(matched_methods) * 3

    return (score, "; ".join(reasons) if reasons else "basic match")


def _expected_attr_type(canonical_name: str, attr_name: str) -> str | None:
    """Return the expected type for a given attribute in a canonical class."""
    # Attention linear projections
    if attr_name in ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj"):
        return "Linear"
    # MLA projections
    if attr_name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "g_proj"):
        return "Linear"
    # MLP projections
    if attr_name in ("gate_proj", "up_proj", "down_proj", "gate_up_proj"):
        return "Linear"
    # Norm
    if attr_name == "weight":
        return "Parameter"
    if attr_name == "eps":
        return "other"
    # Embedding
    if attr_name == "embed_tokens":
        return "Embedding"
    # Layers
    if attr_name == "layers":
        return "ModuleList"
    # Activation
    if attr_name == "act_fn":
        return "act_fn"
    # Router
    if attr_name in ("e_score_correction_bias",):
        return "Buffer"
    if attr_name in ("linear",):
        return "Linear"
    # MLA-specific scalars
    if attr_name in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
                     "v_head_dim", "q_lora_scale", "kv_lora_scale", "qk_head_dim"):
        return "other"
    # Submodule attrs (norms, etc.)
    if attr_name in ("q_a_layernorm", "kv_a_layernorm", "k_rope_only_layernorm"):
        return None  # submodule, type varies
    # Indexer / compressor
    if attr_name in ("indexer", "compressor"):
        return None  # submodule, type varies
    # Scalars
    if attr_name in ("scaling", "head_dim", "num_key_value_groups", "attention_dropout",
                     "is_causal", "top_k", "routed_scaling_factor", "num_experts",
                     "vocab_size", "padding_idx", "hidden_size", "intermediate_size",
                     "max_seq_len_cached", "original_max_seq_len", "num_heads",
                     "num_key_value_heads", "sliding_window"):
        return "other"
    # Submodules
    if attr_name in ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm",
                     "pre_feedforward_layernorm", "post_feedforward_layernorm",
                     "attention_residual_gate", "feedforward_residual_gate",
                     "norm", "rotary_emb", "model", "lm_head", "experts", "gate",
                     "shared_experts", "post_expert_norm", "q_norm", "k_norm"):
        return None  # submodule, type varies
    if attr_name == "config":
        return None  # config type varies
    if attr_name == "model_config":
        return None  # config type varies
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# parent discovery — find the best canonical parent for a class
# ═══════════════════════════════════════════════════════════════════════════════


def _discover_parent(class_name: str, class_node: ast.ClassDef) -> tuple[type | None, str, int]:
    """
    Discover the best parent class for a given class definition.

    Returns (parent_class, parent_name, score).
    If no good match found, returns (None, "", 0).
    """
    sig = _extract_class_signature(class_node)
    atlas = _build_canonical_atlas()

    best_score = -1
    best_name = ""
    best_cls = None

    for canonical_name, canonical_sig in atlas.items():
        # Skip if the canonical class is the same as the one we're analyzing
        if canonical_name == class_name:
            continue
        score, reason = _score_match(sig, canonical_name, canonical_sig)
        if score > best_score:
            # Try importing the canonical class
            mod_path, cls_name = canonical_sig["module_path"]
            cls, _ = _import_class(mod_path, cls_name)
            if cls is not None and cls.__name__ != class_name:
                best_score = score
                best_name = canonical_name
                best_cls = cls

    return best_cls, best_name, best_score


# ═══════════════════════════════════════════════════════════════════════════════
# section type detection
# ═══════════════════════════════════════════════════════════════════════════════


def _determine_section_type(class_name: str, class_node: ast.ClassDef) -> str:
    name_lower = class_name.lower()
    if "config" in name_lower:
        return "config"
    if "layer" in name_lower:
        return "layer"
    if "norm" in name_lower or "rms" in name_lower:
        return "norm"
    if "attention" in name_lower or "attn" in name_lower:
        return "attention"
    if "mlp" in name_lower or "ffn" in name_lower or "feedforward" in name_lower:
        return "mlp"
    if "expert" in name_lower:
        return "expert"
    if "router" in name_lower or "gate" in name_lower:
        return "router"
    if "embed" in name_lower or "rotary" in name_lower:
        return "embedding"
    for base in class_node.bases:
        base_id = _get_base_id(base)
        if base_id == "PreTrainedModel":
            return "model"
        if "Model" in base_id and "Pre" not in base_id:
            return "model"
        if "ForCausalLM" in base_id or "ForSequence" in base_id or "ForQuestion" in base_id:
            return "model"
    return "module"


# ═══════════════════════════════════════════════════════════════════════════════
# section generator (adapted from msa_modular_converter.py)
# ═══════════════════════════════════════════════════════════════════════════════


def generate_msa_section(
    class_name: str,
    class_node: ast.ClassDef,
    base_cls: type | None,
    base_name: str,
    section_type: str,
) -> list[str]:
    lines = []

    # header — prefer discovered parent name over nn.Module base
    display_base = ""
    for base in class_node.bases:
        if isinstance(base, ast.Attribute):
            display_base = ast.unparse(base)
        else:
            display_base = _get_base_id(base) or ast.unparse(base)
        break

    effective_base = display_base
    if _is_nn_module_base(display_base) and base_name:
        effective_base = base_name

    if effective_base and not _is_nn_module_base(effective_base):
        if section_type == "config":
            lines.append(f"[config {class_name}({effective_base})]")
        else:
            lines.append(f"[{section_type} {class_name}({effective_base})]")
    else:
        if section_type == "config":
            lines.append(f"[config {class_name}]")
        else:
            lines.append(f"[{section_type} {class_name}]")

    # Add discovered parent annotation if different from declared base
    if base_name and base_name != display_base and not _is_nn_module_base(display_base):
        lines.append(f"# discovered parent: {base_name}")

    # decorators
    for d in _detect_class_decorators(class_node):
        lines.append(d)

    # class-level attrs (skip transformers boilerplate — auto-deduced by compiler)
    _skip_attrs = {'_no_split_modules', '_supports_flash_attn', '_supports_sdpa', '_supports_flex_attn',
                   '_can_compile_fullgraph', '_supports_attention_backend', 'supports_gradient_checkpointing',
                   '_can_record_outputs', '_keep_in_fp32_modules_strict', '_keep_in_fp32_modules',
                   '_tied_weights_keys', 'base_model_prefix', '_keys_to_ignore_on_load_unexpected',
                   '_tp_plan', '_pp_plan', '_ep_plan', '_fsdp_plan', 'attribute_map', 'base_model_tp_plan',
                   'base_model_pp_plan', 'base_model_ep_plan', 'base_model_fsdp_plan'}
    for attr in _detect_class_level_attrs(class_node):
        if attr['name'] in _skip_attrs:
            continue
        parts = [attr["name"]]
        if attr["annotation"]:
            parts.append(f": {attr['annotation']}")
        if attr["value"]:
            parts.append(f" = {attr['value']}")
        lines.append("".join(parts))

    # ── no discovered parent → emit everything as additions over nn.Module ──
    if base_cls is None:
        full_def = _emit_full_diff_init(class_node)
        if full_def:
            if section_type not in ("layer", "model"):
                lines.append("----------")
                lines.append("init:")
            else:
                lines.append("----------")
            lines.extend(full_def)
        return lines

    # If declared base is nn.Module but we discovered a parent, use the diff path
    if _is_nn_module_base(display_base) and base_cls is not None:
        pass  # fall through to diff logic below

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

        swap_attrs = {s[0] for s in swaps}
        remaining_deleted = [d for d in deleted if d not in swap_attrs]
        remaining_added = [(n, v) for n, v in added if n not in swap_attrs]
        remaining_overrides = [(n, b, m) for n, b, m in overrides if n not in swap_attrs]

        if remaining_deleted or remaining_added or remaining_overrides:
            if section_type not in ("layer", "model"):
                lines.append("init:")

            if remaining_deleted:
                lines.append(f"  -- [{', '.join(remaining_deleted)}] --")

            # Group additions by category
            added_grouped: dict[str, list[tuple[str, str]]] = {cat: [] for cat in _ATTR_CATEGORY_ORDER}
            added_grouped["other"] = []
            for name, expr in remaining_added:
                cat = _categorise_attr(name, expr)
                if cat not in added_grouped:
                    cat = "other"
                simplified = _simplify_init_assignment(name, expr, mod_init_node)
                added_grouped[cat].append((name, simplified))

            non_empty = [cat for cat in _ATTR_CATEGORY_ORDER if added_grouped.get(cat)]
            if added_grouped.get("other"):
                non_empty.append("other")
            for i, cat in enumerate(non_empty):
                items = added_grouped.get(cat, [])
                if not items:
                    continue
                if i > 0:
                    lines.append("  # --")
                for _name, simplified in items:
                    lines.append(f"  + {simplified}")

            # Overrides: emit - old / + new
            for name, base_val, mod_val in remaining_overrides:
                simplified_old = _simplify_init_assignment(name, base_val, mod_init_node)
                simplified_new = _simplify_init_assignment(name, mod_val, mod_init_node)
                lines.append(f"  - {simplified_old}")
                lines.append(f"  + {simplified_new}")
        else:
            has_init = False

    # ── forward diff ──
    if mod_forward_node:
        base_fwd_info = _get_method_source_lines(base_cls, "forward")
        if base_fwd_info:
            base_fwd_lines, base_fwd_start = base_fwd_info

            mod_fwd_src = _dedent(ast.unparse(mod_forward_node))
            mod_fwd_lines = mod_fwd_src.split("\n")

            fwd_diff_lines = _diff_forward_clean(mod_fwd_lines, base_fwd_lines, base_fwd_start)

            if fwd_diff_lines:
                if has_init:
                    lines.append("----------")
                anchor = fwd_diff_lines[0]
                if anchor.startswith("@"):
                    lines.append(f"forward: {fwd_diff_lines[0]}")
                    lines.extend(fwd_diff_lines[1:])
                else:
                    lines.append("forward:")
                    lines.extend(fwd_diff_lines)

    return lines


# ═══════════════════════════════════════════════════════════════════════════════
# main conversion
# ═══════════════════════════════════════════════════════════════════════════════


def convert_modeling_to_msa(modeling_path: str, verbose: bool = False) -> str:
    """
    Convert a full modeling_*.py file to an .msa file by discovering the best
    parent class for each class definition through pattern matching.
    """
    with open(modeling_path, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source)
    _set_parents(tree)

    file_dir = os.path.dirname(os.path.abspath(modeling_path))
    basename = os.path.basename(modeling_path)

    # Ensure transformers is importable
    transformers_root = os.path.abspath(os.path.join(file_dir, ".."))
    if transformers_root not in sys.path:
        sys.path.insert(0, transformers_root)

    msa_lines = []
    model_name = basename.replace("modeling_", "").replace(".py", "")
    msa_lines.append(f"# {model_name}.msa — generated from {basename}")
    msa_lines.append("")

    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]

    for class_node in classes:
        class_name = class_node.name

        # Skip private/internal classes
        if class_name.startswith("_"):
            continue

        # Discover the best parent via pattern matching
        base_cls, discovered_name, score = _discover_parent(class_name, class_node)
        section_type = _determine_section_type(class_name, class_node)

        if verbose:
            declared_base = ""
            for base in class_node.bases:
                declared_base = _get_base_id(base) or ast.unparse(base)
                break
            if discovered_name:
                print(f"  {class_name}: declared={declared_base}, discovered={discovered_name} (score={score})", file=sys.stderr)
            else:
                print(f"  {class_name}: declared={declared_base}, no parent discovered, using full definition", file=sys.stderr)

        section = generate_msa_section(class_name, class_node, base_cls, discovered_name, section_type)
        msa_lines.extend(section)
        msa_lines.append("")

    return "\n".join(msa_lines)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert a modeling_*.py file (without modular source) to an .msa file."
    )
    parser.add_argument("input", help="Path to the modeling_*.py file")
    parser.add_argument("-o", "--output", help="Output .msa file path (default: stdout)")
    parser.add_argument("--section", help="Only output a specific class section")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print parent discovery info to stderr")
    args = parser.parse_args()

    msa_content = convert_modeling_to_msa(args.input, verbose=args.verbose)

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
