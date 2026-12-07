# msa_compiler.py — Parse .msa files and compile to runnable PyTorch models.
#
# Usage:
#   from msa_compiler import compile_msa
#   ErgoForCausalLM = compile_msa("ModelAdders/msa-ergo-2.0")
#   model = ErgoForCausalLM.from_pretrained("path/to/checkpoint")
#
# Or compile from a local .msa file:
#   ErgoForCausalLM = compile_msa("./ergo.msa")

import ast
import importlib
import inspect
import re
import textwrap
from typing import Any, Callable

import torch
from torch import nn


# ═══════════════════════════════════════════════════════════════════════════
# Parser
# ═══════════════════════════════════════════════════════════════════════════

class MSABlock:
    """A single [section Name(Base)] block from the .msa file."""
    def __init__(self, kind: str, name: str, base: str | None = None):
        self.kind = kind        # "config", "module", "layer", "model"
        self.name = name        # ErgoAttention
        self.base = base        # MuseGlimmerTextAttention
        self.fields: dict[str, str] = {}       # field_name -> value expression
        self.init_add: list[str] = []          # + lines for __init__
        self.init_del: list[str] = []          # attrs to delete after super().__init__
        self.init_fn: str | None = None        # init: expression(s)
        self.forward_diffs: list[dict] = []    # [{anchors: [L18,L32], minus: [...], plus: [...]}]
        self.forward_body: str | None = None   # full custom forward (no diffs)
        self.forward_expr: str | None = None   # one-liner forward: "expr"
        self.forward_sig: str | None = None    # forward(arg1, arg2):
        self.sub_swaps: dict[str, str] = {}    # old_attr -> new_expr (~)
        self.decorators: list[str] = []        # @decorator(...)
        self.class_attrs: dict[str, str] = {}  # _no_split_modules = [...]
        self.separator_seen: bool = False      # track ---------- separators

    def __repr__(self):
        return f"MSABlock({self.kind} {self.name}{'('+self.base+')' if self.base else ''})"


def parse_msa(text: str) -> dict[str, MSABlock]:
    """Parse .msa text into a dict of name -> MSABlock."""
    blocks: dict[str, MSABlock] = {}
    current: MSABlock | None = None
    in_forward = False
    current_diff: dict | None = None
    pending_value_key: str | None = None  # for multi-line values

    for raw_line in text.split('\n'):
        line = raw_line.rstrip()
        if not line.strip():
            pending_value_key = None
            continue

        # Section header: [kind Name(Base)] or [kind Name(Base)]:
        m = re.match(r'^\[(\w+)\s+(\w+)(?:\(([^)]*)\))?\]\s*:?\s*$', line)
        if m:
            kind, name, base = m.group(1), m.group(2), m.group(3) or None
            current = MSABlock(kind, name, base)
            blocks[name] = current
            in_forward = False
            current_diff = None
            pending_value_key = None
            continue

        if current is None:
            continue

        # Continuation of a multi-line value (indented)
        if pending_value_key and line.startswith(('          ', '        ', '    ', ' \t')):
            current.class_attrs[pending_value_key] += ' ' + line.strip()
            continue

        # Separator ----------
        if re.match(r'^-{5,}$', line.strip()):
            in_forward = False
            current_diff = None
            pending_value_key = None
            continue

        # init: expression(s)
        m = re.match(r'^init:\s*(.*)', line)
        if m and not in_forward:
            val = m.group(1).strip()
            if val:
                current.init_fn = (current.init_fn + '; ' + val) if current.init_fn else val
            in_forward = False
            current_diff = None
            pending_value_key = None
            continue

        # forward: @L anchors (with optional trailing paren)
        m = re.match(r'^forward:\s*(@L\d+(?:,\s*@L\d+)*)\)?\s*$', line)
        if m:
            anchors_str = m.group(1)
            anchors = [int(x.strip()[2:]) for x in anchors_str.split(',')]  # "@L18" -> 18
            current_diff = {'anchors': anchors, 'minus': [], 'plus': []}
            current.forward_diffs.append(current_diff)
            in_forward = True
            pending_value_key = None
            continue

        # forward: (without @L — raw diff block against base forward)
        m = re.match(r'^forward:\s*$', line)
        if m:
            current_diff = {'anchors': [], 'minus': [], 'plus': []}
            current.forward_diffs.append(current_diff)
            in_forward = True
            pending_value_key = None
            continue

        # forward: "one-liner"
        m = re.match(r'^forward:\s*"(.*)"\s*$', line)
        if m:
            current.forward_expr = m.group(1)
            in_forward = False
            current_diff = None
            pending_value_key = None
            continue

        # forward(arg1, arg2):
        m = re.match(r'^forward\((.*)\):\s*$', line)
        if m:
            current.forward_sig = m.group(1)
            current.forward_body = ''
            in_forward = True
            current_diff = None
            pending_value_key = None
            continue

        # _init_weights: (legacy)
        if re.match(r'^_init_weights:\s*$', line):
            in_forward = False
            current_diff = None
            pending_value_key = None
            continue

        # Deletion list: -- [a, b, c] --
        m = re.match(r'^\s*--\s*\[(.*?)\]\s*--\s*$', line)
        if m:
            current.init_del = [x.strip() for x in m.group(1).split(',')]
            pending_value_key = None
            continue

        # Submodule swap: OldAttr -> NewExpr  or  ~ OldAttr: NewExpr
        m = re.match(r'^\s*(~\s*)?(\w+)\s*->\s*(.+)$', line)
        if m:
            current.sub_swaps[m.group(2)] = m.group(3).strip()
            pending_value_key = None
            continue
        # Legacy ~ format
        m = re.match(r'^\s*~\s*(\w+)\s*:\s*(.+)$', line)
        if m:
            current.sub_swaps[m.group(1)] = m.group(2).strip()
            pending_value_key = None
            continue

        # @decorator
        m = re.match(r'^(@\w+)(\(.*\))?\s*$', line)
        if m:
            current.decorators.append(line.strip())
            pending_value_key = None
            continue

        # Diff lines in forward block
        if in_forward:
            stripped = line.strip()
            if current_diff is not None:
                if stripped.startswith('+ '):
                    current_diff['plus'].append(line)
                    continue
                if stripped.startswith('- '):
                    current_diff['minus'].append(line)
                    continue
            if current.forward_body is not None:
                current.forward_body += raw_line + '\n'
                continue

        # + lines in init (after init: has been set, or standalone additions)
        if line.strip().startswith('+ ') and not in_forward:
            current.init_add.append(line.strip()[2:])
            pending_value_key = None
            continue

        # Class attribute with = (single or multi-line start)
        m = re.match(r'^(\w+(?:\[\])?(?:_\w+)*)\s*=\s*(.+)$', line)
        if m and not in_forward:
            key, val = m.group(1), m.group(2).strip()
            # Check if multi-line (ends with , or { without matching })
            if (val.endswith(',') or (val.count('{') > val.count('}')) or
                (val.count('[') > val.count(']'))):
                current.class_attrs[key] = val
                pending_value_key = key
            else:
                current.class_attrs[key] = val
                pending_value_key = None
            continue

        # Field with type annotation: name: type = value  OR  name: type (no default, from config.json)
        m = re.match(r'^(\w+(?:\[\])?)\s*:\s*(.+?)\s*$', line)
        if m and not in_forward and m.group(1) not in ('forward', 'init', '_init_weights'):
            val = m.group(2).strip()
            # Check if there's a = value part
            eq = re.search(r'\s*=\s*(.+)$', val)
            if eq:
                current.fields[m.group(1)] = eq.group(1).strip()
            else:
                # No default — value comes from config.json
                current.fields[m.group(1)] = None  # None means "from config.json"
            pending_value_key = None
            continue

        # Fallback: field without explicit marker
        m = re.match(r'^(\w+)\s*=\s*(.+)$', line)
        if m and not in_forward:
            current.fields[m.group(1)] = m.group(2).strip()
            pending_value_key = None

    return blocks


# ═══════════════════════════════════════════════════════════════════════════
# Resolver — import base classes from transformers
# ═══════════════════════════════════════════════════════════════════════════

_BASE_IMPORTS = {
    "PreTrainedConfig": "transformers.configuration_utils",
    "PreTrainedModel": "transformers.modeling_utils",
    "GradientCheckpointingLayer": "transformers.modeling_layers",
    "nn.Module": "torch.nn",
    "nn.Linear": "torch.nn",
    "nn.Embedding": "torch.nn",
    "DeepseekV3Model": "transformers.models.deepseek_v3.modeling_deepseek_v3",
    "DeepseekV3ForCausalLM": "transformers.models.deepseek_v3.modeling_deepseek_v3",
    "DeepseekV3MoE": "transformers.models.deepseek_v3.modeling_deepseek_v3",
    "DeepseekV3PreTrainedModel": "transformers.models.deepseek_v3.modeling_deepseek_v3",
    "BeamRotaryEmbedding": "transformers.models.beam.modeling_beam",
    "MuseGlimmerTextAttention": "transformers.models.muse_glimmer.modeling_muse_glimmer",
    "Kolibri1TopKRouter": "transformers.models.kolibri1.modeling_kolibri1",
    "Qwen3MoeConfig": "transformers.models.qwen3_moe.configuration_qwen3_moe",
    "Phi3Attention": "transformers.models.phi3.modeling_phi3",
}


def resolve_base(name: str) -> type:
    """Import a class by name from transformers or torch."""
    if name in _BASE_IMPORTS:
        mod = importlib.import_module(_BASE_IMPORTS[name])
        return getattr(mod, name)
    # Try to find it in transformers
    for mod_name in [
        "transformers.models",
        "torch.nn",
    ]:
        try:
            mod = importlib.import_module(mod_name)
            return getattr(mod, name)
        except (ImportError, AttributeError):
            continue
    raise ImportError(f"Cannot resolve base class: {name}")


# ═══════════════════════════════════════════════════════════════════════════
# Diff engine — apply +/- blocks to base method source
# ═══════════════════════════════════════════════════════════════════════════

def apply_diff(base_source: str, diff: dict) -> str:
    """Apply a diff block (with `minus` and `plus` lists) to base source text.
    Matches `minus` lines against the base source, replaces with `plus` lines.
    """
    lines = base_source.split('\n')
    minus_lines = [l.strip() for l in diff['minus']]
    plus_lines = [l.strip() for l in diff['plus']]

    # Find the contiguous block of minus lines in the source
    if not minus_lines:
        # Pure insertion: find anchor by line numbers
        anchors = diff.get('anchors', [])
        if anchors:
            insert_at = anchors[0] - 1  # 0-indexed
            result = lines[:insert_at] + plus_lines + lines[insert_at:]
            return '\n'.join(result)
        return base_source

    # Find where the minus block starts
    for i in range(len(lines) - len(minus_lines) + 1):
        match = True
        for j, mline in enumerate(minus_lines):
            if lines[i + j].strip() != mline:
                match = False
                break
        if match:
            # Replace minus block with plus block
            result = lines[:i] + plus_lines + lines[i + len(minus_lines):]
            return '\n'.join(result)

    # Exact match failed — try fuzzy match by stripping whitespace
    stripped_source = [l.strip() for l in lines]
    for i in range(len(stripped_source) - len(minus_lines) + 1):
        if stripped_source[i:i+len(minus_lines)] == minus_lines:
            result = lines[:i] + plus_lines + lines[i + len(minus_lines):]
            return '\n'.join(result)

    raise ValueError(f"Cannot find diff block in base source:\n  minus: {minus_lines[:2]}...")


# ═══════════════════════════════════════════════════════════════════════════
# Compiler — generate Python classes from MSABlocks
# ═══════════════════════════════════════════════════════════════════════════

def _compile_field_init(fields: dict[str, str], init_add: list[str], init_del: list[str]) -> str:
    """Generate __init__ body lines (no leading indent)."""
    lines = []
    for name, expr in fields.items():
        if expr is None:
            continue  # value comes from config.json, no init needed
        if expr in ('true', 'True'):
            lines.append(f"self.{name} = True")
        elif expr in ('false', 'False'):
            lines.append(f"self.{name} = False")
        elif expr == 'null' or expr == 'None':
            lines.append(f"self.{name} = None")
        elif 'param' in expr or 'Linear' in expr or 'Embedding' in expr:
            lines.append(f"self.{name} = {expr}")
        elif expr.startswith('"') and expr.endswith('"'):
            lines.append(f"self.{name} = {expr[1:-1]}")
        else:
            lines.append(f"self.{name} = {expr}")
    for a in init_add:
        lines.append(a)
    if init_del:
        lines.append(f"for attr in {init_del!r}: delattr(self, attr)")
    return '\n'.join(lines)


def compile_module(block: MSABlock, base_class: type, config_defaults: dict | None = None) -> type:
    """Compile a single MSABlock into a Python class."""
    class_dict = {}
    class_dict['__module__'] = 'msa_compiled'

    # --- Build __init__ ---
    init_lines = []
    # Determine if base __init__ accepts layer_idx
    try:
        sig = inspect.signature(base_class.__init__)
        takes_layer_idx = 'layer_idx' in sig.parameters
    except Exception:
        takes_layer_idx = False
    
    init_lines.append(f"def __init__(self, config, layer_idx=None, **kwargs):")
    if takes_layer_idx:
        init_lines.append(f"    _base_.__init__(self, config, layer_idx=layer_idx, **kwargs)")
    else:
        init_lines.append(f"    _base_.__init__(self, config, **kwargs)")
    
    body = _compile_field_init(block.fields, block.init_add, block.init_del)
    for bline in body.split('\n'):
        if bline.strip():
            init_lines.append(f"    {bline}")
    for old, new in block.sub_swaps.items():
        init_lines.append(f"    self.{old} = {new}")
    init_body = '\n'.join(init_lines)

    # --- Build _init_weights ---
    init_w_lines = []
    if block.init_fn:
        init_w_lines.append("def _init_weights(self):")
        for expr in block.init_fn.split(';'):
            expr = expr.strip()
            if expr:
                init_w_lines.append(f"    {expr}")

    # --- Build forward ---
    forward_lines = []
    if block.forward_diffs:
        # Get base forward source
        try:
            base_forward_src = inspect.getsource(base_class.forward)
        except Exception:
            base_forward_src = None
        if base_forward_src:
            patched = textwrap.dedent(base_forward_src)
            for diff in block.forward_diffs:
                patched = apply_diff(patched, diff)
            forward_lines.append(patched)
    elif block.forward_expr:
        forward_lines.append(f"def forward(self, x):")
        forward_lines.append(f"    return {block.forward_expr}")
    elif block.forward_body:
        forward_lines.append(f"def forward(self, {block.forward_sig}):")
        for bline in block.forward_body.strip().split('\n'):
            forward_lines.append(f"    {bline}")

    # --- Class attrs ---
    for k, v in block.class_attrs.items():
        try:
            class_dict[k] = eval(v)
        except Exception:
            class_dict[k] = v

    # --- Execute generated code ---
    exec_code = '\n'.join([init_body] + init_w_lines + forward_lines)
    local_ns = {}
    exec_globals = {'torch': torch, 'nn': nn, 'F': torch.nn.functional, '_base_': base_class}
    try:
        exec(exec_code, exec_globals, local_ns)
    except Exception as e:
        print(f"Error compiling {block.name}:")
        print(exec_code[:800])
        raise
    for k, v in local_ns.items():
        if k not in ('__builtins__',):
            class_dict[k] = v

    # --- Decorators ---
    for dec in block.decorators:
        if 'use_experts_implementation' in dec:
            from transformers.integrations import use_experts_implementation
            # Parse args
            args = {}
            for m in re.finditer(r'(\w+)=(\w+)', dec):
                val = m.group(2)
                if val == 'true': val = True
                elif val == 'false': val = False
                args[m.group(1)] = val
            class_dict = use_experts_implementation(**args)(type(block.name, (base_class,), class_dict)).__dict__

    new_class = type(block.name, (base_class,), class_dict)
    return new_class


def compile_msa(source: str, checkpoint: str | None = None) -> dict[str, type]:
    """Compile a .msa source string into a dict of class name -> class.
    
    Args:
        source: repo ID like "ModelAdders/msa-ergo-2.0", file path, or raw .msa text.
        checkpoint: optional hub model ID to load config.json defaults from.
    """
    # Fetch if it's a hub repo
    if '/' in source and not source.endswith('.msa') and '\n' not in source:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(source, 'ergo.msa', repo_type='model')
        with open(path) as f:
            source = f.read()
        # Also try to load config.json from the same repo for defaults
        if checkpoint is None:
            try:
                config_path = hf_hub_download(source, 'config.json', repo_type='model')
                import json
                with open(config_path) as f:
                    checkpoint_config = json.load(f)
            except Exception:
                checkpoint_config = {}
        else:
            checkpoint_config = {}
    elif source.endswith('.msa'):
        with open(source) as f:
            source = f.read()
        checkpoint_config = {}
    else:
        checkpoint_config = {}
    
    # If a separate checkpoint is specified, load its config.json
    if checkpoint:
        from transformers import AutoConfig
        checkpoint_config = AutoConfig.from_pretrained(checkpoint).to_dict()

    blocks = parse_msa(source)

    # Phase 1: compile modules that have no inter-dependencies
    compiled: dict[str, type] = {}
    order = _topological_order(blocks)

    for name in order:
        block = blocks[name]
        if block.base is None:
            # Modules without a base: nn.Module by default
            base_class = nn.Module
        else:
            base_class = compiled.get(block.base) or resolve_base(block.base)
        compiled[name] = compile_module(block, base_class)

    return compiled


def _topological_order(blocks: dict[str, MSABlock]) -> list[str]:
    """Order blocks so that dependencies (base classes) come first."""
    order = []
    visited = set()

    def visit(name):
        if name in visited:
            return
        visited.add(name)
        block = blocks.get(name)
        if block and block.base and block.base in blocks:
            visit(block.base)
        order.append(name)

    for name in blocks:
        visit(name)
    return order


# ═══════════════════════════════════════════════════════════════════════════
# High-level API
# ═══════════════════════════════════════════════════════════════════════════

def compile_msa_model(source: str) -> type:
    """Compile a .msa file and return the top-level ForCausalLM class."""
    compiled = compile_msa(source)
    # Find the ForCausalLM class
    for cls in compiled.values():
        if hasattr(cls, 'lm_head') or 'ForCausalLM' in cls.__name__:
            return cls
    raise ValueError("No ForCausalLM class found in compiled MSA")


# ═══════════════════════════════════════════════════════════════════════════
# Quick test
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else 'ModelAdders/msa-ergo-2.0'
    print(f"Compiling MSA from {src}...")
    compiled = compile_msa(src)
    print(f"Compiled {len(compiled)} classes:")
    for name, cls in compiled.items():
        print(f"  {name}({cls.__bases__[0].__name__})")
