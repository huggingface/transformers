# msa_diff_engine.py — AST-based semantic diff for Python forward methods.
#
# Instead of line-by-line difflib, parses both base and modular forward bodies
# into Python AST and compares at the statement level. This gives us:
#   1. Structural comparison (not textual — formatting doesn't matter)
#   2. Argument-level diffs for same-function calls
#   3. Docstrings and blank lines naturally excluded
#   4. Control flow (if/for/while) compared by recursing into bodies

import ast
import textwrap
from typing import Optional


def ast_diff_forward(
    base_source: str,
    mod_source: str,
    base_start_lineno: int = 1,
) -> list[str]:
    """
    Compare two forward method bodies using AST-level diffing.
    Returns MSA-formatted diff lines with @L anchors.

    Args:
        base_source: source code of the BASE forward method (with decorators/signature stripped)
        mod_source:  source code of the MODULAR forward method
        base_start_lineno: 1-based line number of the first line of base_source in the original file
    """
    # Strip common indent
    base_source = textwrap.dedent(base_source)
    mod_source = textwrap.dedent(mod_source)

    # Parse both into AST
    try:
        base_tree = ast.parse(base_source)
        mod_tree = ast.parse(mod_source)
    except SyntaxError:
        # Fall back to line-based diff
        return _fallback_line_diff(base_source, mod_source, base_start_lineno)

    base_stmts = _extract_body(base_tree)
    mod_stmts = _extract_body(mod_tree)

    if not base_stmts:
        # Base has no body (abstract method) — show all modular statements as additions
        return _all_additions(mod_source, base_start_lineno)

    # Diff the statement lists
    result = _diff_stmt_lists(base_stmts, mod_stmts, base_source, mod_source, base_start_lineno)
    return result


def _extract_body(tree: ast.Module) -> list[ast.stmt]:
    """Extract statement list from parsed module, skipping docstrings."""
    if not tree.body:
        return []
    stmts = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # skip docstring
        stmts.append(node)
    return stmts


def _all_additions(mod_source: str, base_start_lineno: int) -> list[str]:
    """Base has no body — all modular statements are additions."""
    lines = mod_source.strip().split('\n')
    result = [f"@L{base_start_lineno}"]
    for l in lines:
        if l.strip():
            result.append(f"  + {l}")
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Statement-level diffing
# ═══════════════════════════════════════════════════════════════════════════

def _diff_stmt_lists(
    base_stmts: list[ast.stmt],
    mod_stmts: list[ast.stmt],
    base_source: str,
    mod_source: str,
    base_start_lineno: int,
) -> list[str]:
    """Compare two lists of AST statements, producing MSA diff output."""
    # Use sequence matching on normalized statement text
    base_texts = [_stmt_key(s) for s in base_stmts]
    mod_texts = [_stmt_key(s) for s in mod_stmts]

    import difflib
    sm = difflib.SequenceMatcher(None, base_texts, mod_texts)
    groups = sm.get_grouped_opcodes(n=2)

    result = []
    all_anchors = []

    for group in groups:
        anchors = []
        block = []
        has_change = False

        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                # Emit unchanged statements without markers
                for k in range(i1, i2):
                    block.append(f"  {_unparse(base_stmts[k])}")
                continue

            has_change = True
            if tag in ("replace", "delete"):
                anchor = base_start_lineno + base_stmts[i1].lineno - 1
                anchors.append(anchor)
            elif tag == "insert" and i1 > 0:
                anchor = base_start_lineno + base_stmts[i1 - 1].end_lineno
                anchors.append(anchor)

            if tag == "replace":
                # Try semantic call diff first
                minus_stmts = base_stmts[i1:i2]
                plus_stmts = mod_stmts[j1:j2]
                call_diff = _try_semantic_call_diff(minus_stmts, plus_stmts)
                if call_diff:
                    block.extend(call_diff)
                else:
                    for k in range(i1, i2):
                        block.append(f"  - {_unparse(base_stmts[k])}")
                    for k in range(j1, j2):
                        block.append(f"  + {_unparse(mod_stmts[k])}")
            elif tag == "delete":
                for k in range(i1, i2):
                    block.append(f"  - {_unparse(base_stmts[k])}")
            elif tag == "insert":
                for k in range(j1, j2):
                    block.append(f"  + {_unparse(mod_stmts[k])}")

        if has_change:
            if anchors:
                anchor_str = ", ".join(f"@L{a}" for a in anchors[:4])
                block.insert(0, anchor_str)
            result.extend(block)
            all_anchors.extend(anchors)

    if not result and mod_stmts:
        return _all_additions(mod_source, base_start_lineno)

    return result


# ═══════════════════════════════════════════════════════════════════════════
# Statement key — normalized text for matching
# ═══════════════════════════════════════════════════════════════════════════

def _stmt_key(stmt: ast.stmt) -> str:
    """Generate a normalized key for statement comparison.
    Strips variable names that are just local aliases."""
    if isinstance(stmt, ast.Assign):
        # For assignments, compare the structure: target = value_shape
        targets = ' = '.join(_unparse(t) for t in stmt.targets)
        value = _unparse(stmt.value)
        # Normalize self.xxx references to just the attr name
        value = _normalize_expr(value)
        return f"assign: {targets} = {value}"
    if isinstance(stmt, ast.Expr):
        return f"expr: {_normalize_expr(_unparse(stmt.value))}"
    if isinstance(stmt, ast.If):
        test = _normalize_expr(_unparse(stmt.test))
        return f"if: {test}"
    if isinstance(stmt, ast.For):
        target = _unparse(stmt.target)
        iter_ = _normalize_expr(_unparse(stmt.iter))
        return f"for: {target} in {iter_}"
    if isinstance(stmt, ast.Return):
        return f"return: {_normalize_expr(_unparse(stmt.value))}" if stmt.value else "return"
    if isinstance(stmt, ast.AugAssign):
        return f"augassign: {_unparse(stmt.target)} {_unparse(stmt.op)} {_normalize_expr(_unparse(stmt.value))}"
    # Fallback: full unparsed text
    return _normalize_expr(_unparse(stmt))


def _normalize_expr(expr: str) -> str:
    """Normalize an expression for comparison: strip self. prefixes, normalize whitespace."""
    import re
    expr = re.sub(r'\s+', ' ', expr).strip()
    expr = re.sub(r'self\.', '', expr)
    return expr


# ═══════════════════════════════════════════════════════════════════════════
# Semantic call diff — argument-level comparison for same-function calls
# ═══════════════════════════════════════════════════════════════════════════

def _try_semantic_call_diff(
    minus_stmts: list[ast.stmt],
    plus_stmts: list[ast.stmt],
) -> Optional[list[str]]:
    """If both sides are calls to the same function, diff at argument level."""
    if len(minus_stmts) != 1 or len(plus_stmts) != 1:
        return None

    minus_stmt = minus_stmts[0]
    plus_stmt = plus_stmts[0]

    # Both must be expression statements with Call values
    if not isinstance(minus_stmt, ast.Expr) or not isinstance(plus_stmt, ast.Expr):
        return None
    if not isinstance(minus_stmt.value, ast.Call) or not isinstance(plus_stmt.value, ast.Call):
        return None

    minus_call = minus_stmt.value
    plus_call = plus_stmt.value

    # Same function?
    if _unparse(minus_call.func) != _unparse(plus_call.func):
        return None

    func_name = _unparse(minus_call.func)

    # Extract keyword arguments
    minus_kw = _extract_call_kwargs(minus_call)
    plus_kw = _extract_call_kwargs(plus_call)

    # If no keyword args on either side, fall back to line diff
    if not minus_kw and not plus_kw:
        return None

    result = [f"  ~ {func_name} call:"]
    all_keys = set(minus_kw) | set(plus_kw)
    for k in sorted(all_keys):
        if k in minus_kw and k in plus_kw:
            if minus_kw[k] != plus_kw[k]:
                result.append(f"  ~   {k}: {minus_kw[k]} -> {plus_kw[k]}")
        elif k in plus_kw:
            result.append(f"  +   {k}: {plus_kw[k]}")
        else:
            result.append(f"  -   {k}")

    return result if len(result) < 4 else None  # only if shorter than line diff


def _extract_call_kwargs(call: ast.Call) -> dict[str, str]:
    """Extract keyword arguments from an AST Call node."""
    kwargs = {}
    for kw in call.keywords:
        kwargs[kw.arg] = _unparse(kw.value)
    return kwargs


# ═══════════════════════════════════════════════════════════════════════════
# AST unparser — produces source code from AST nodes
# ═══════════════════════════════════════════════════════════════════════════

def _unparse(node: ast.AST) -> str:
    """Unparse an AST node back to source code."""
    try:
        return ast.unparse(node)
    except Exception:
        return str(node)


# ═══════════════════════════════════════════════════════════════════════════
# Fallback: line-based diff when AST parsing fails
# ═══════════════════════════════════════════════════════════════════════════

def _fallback_line_diff(
    base_source: str,
    mod_source: str,
    base_start_lineno: int,
) -> list[str]:
    """Simple line-based diff as fallback."""
    import difflib

    base_lines = [l for l in base_source.split('\n') if l.strip()]
    mod_lines = [l for l in mod_source.split('\n') if l.strip()]

    sm = difflib.SequenceMatcher(None, base_lines, mod_lines)
    groups = sm.get_grouped_opcodes(n=2)

    result = []
    for group in groups:
        block = []
        has_change = False
        anchor = None

        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for k in range(i1, i2):
                    block.append(f"  {base_lines[k]}")
                continue
            has_change = True
            if anchor is None and i1 > 0:
                anchor = base_start_lineno + i1
            if tag in ("replace", "delete"):
                for k in range(i1, i2):
                    block.append(f"  - {base_lines[k]}")
            if tag in ("replace", "insert"):
                for k in range(j1, j2):
                    block.append(f"  + {mod_lines[k]}")

        if has_change:
            if anchor:
                block.insert(0, f"@L{anchor}")
            result.extend(block)

    return result
