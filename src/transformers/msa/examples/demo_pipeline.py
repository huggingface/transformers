#!/usr/bin/env python3
"""
MSA Pipeline Demo — flat block manifest, canonical + new blocks.

Usage:
    cd transformers/
    PYTHONPATH=src python src/transformers/msa/examples/demo_pipeline.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

from transformers.msa.block_contract import (
    get_block_contract,
    list_canonical_blocks,
    list_sub_blocks,
)
from transformers.msa.safety_checker import check_user_block_file
from transformers.msa.wiring import WiringSpec


def hr(title: str) -> None:
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}")


# ── 1. Canonical contracts ──
hr("CANONICAL BLOCKS (+ sub-blocks)")
print(f"  {len(list_canonical_blocks())} canonical:")
for b in list_canonical_blocks():
    c = get_block_contract(b)
    params = ", ".join(c.forward_params.keys())
    print(f"    {c.canonical_name:35s}  ({params}) → {c.return_annotation}")
print(f"\n  {len(list_sub_blocks())} sub-blocks (slots within larger blocks):")
for b in list_sub_blocks():
    c = get_block_contract(b)
    params = ", ".join(c.forward_params.keys())
    print(f"    {c.canonical_name:35s}  ({params}) → {c.return_annotation}")


# ── 2. Safety check ──
hr("SAFETY CHECK: modeling_attention.py")
report = check_user_block_file(str(Path(__file__).parent / "modeling_attention.py"))
print(f"  {report}")


# ── 3. Simple override (llama_msa) ──
hr("SIMPLE CASE: llama_msa — one override")
spec = WiringSpec.from_file(Path(__file__).parent / "transformers.json")
print(f"  model_type: {spec.model_type}")
for name, entry in spec.items():
    extra = ""
    if entry.file:
        extra += f"  file={entry.file}"
    if entry.variants:
        extra += f"  variants={entry.variants}"
    print(f"    {name:25s} → {entry.class_name}{extra}")
print(f"  canonical blocks: {spec.canonical_blocks}")
print(f"  new blocks:       {spec.new_blocks}")
print(f"  valid: {not spec.validate()}")

# Round-trip
s2 = WiringSpec.from_json(spec.to_json())
assert s2.model_type == spec.model_type
print(f"  round-trip: ✓ ({len(spec.to_json())} bytes)")


# ── 4. ErGo — heterogeneous, with new blocks ──
hr("ERGO: 10 canonical + 3 new blocks")
ergo = WiringSpec.from_file(Path(__file__).parent / "transformers_ergo.json")
print(f"  model_type: {ergo.model_type}")
for name, entry in ergo.items():
    if entry.contract_ref:
        print(f"    {name:25s} → {entry.class_name}  [contract: {entry.contract_ref}]")
    elif entry.forward_params:
        params = ", ".join(entry.forward_params.keys())
        print(f"    {name:25s} → {entry.class_name}  [NEW: ({params})]")
    else:
        print(f"    {name:25s} → {entry.class_name}  [canonical]")
print(f"\n  canonical: {ergo.canonical_blocks}")
print(f"  new:       {ergo.new_blocks}")
errors = ergo.validate()
print(f"  valid: {not errors}" + (f" ({errors})" if errors else ""))

# Show contracts for new blocks
for name in ergo.new_blocks:
    entry = ergo[name]
    contract = entry.get_contract()
    if contract:
        print(f"\n  {name} contract:")
        print(f"    params:  {list(contract.forward_params.keys())}")
        print(f"    returns: {contract.return_annotation}")
        print(f"    check:   {contract.check_signature.__name__} available")


# ── 5. Summary ──
hr("SUMMARY")
print(f"""
  Flat manifest. Every key is a block. Two flavors:

  1. Canonical  →  "attention": "MyAttention"
     (contract already known — shorthand string)

  2. New block  →  "shared_expert": {{
                       "class": "MySharedExpert",
                       "contract": "moe_mlp.shared_expert"
                    }}
     (references a sub-block contract — e.g. the shared_expert
      slot within the moe_mlp parent)

  3. Novel       →  "residual_gate": {{
                       "class": "MyGate",
                       "forward": {{"x": "Tensor", "residual": "Tensor"}}
                    }}
     (declares the contract inline — safety checker verifies it)

  All contracts include **kwargs automatically.
  No "base" needed for heterogeneous models.
  No "user_blocks" ghetto — everything is a block.
""")
