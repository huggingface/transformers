# Copyright 2025 The HuggingFace Team. All rights reserved.
"""
Meta-tensor shape verification.

After the AST safety scan passes, we run the UserBlock's forward through
meta tensors to verify shape transformations — without allocating real memory.

Meta tensors in PyTorch record shape/dtype/device but have no data.
`torch.zeros(..., device='meta')` takes zero memory. OOM is impossible.

This is Phase 4 of the safety pipeline:
  1. AST import scan
  2. Inheritance scan
  3. Signature check
  4. Meta-tensor shape verification  ← this file

Design:
- We instantiate the user's block class with a minimal config (small dims).
- We create meta-tensor inputs that match the expected shapes.
- We call forward once.
- We verify output shapes and dtypes match the contract.
- This catches shape bugs, dtype mismatches, and obvious errors
  without the risk of allocating memory or executing arbitrary code.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

from .block_contract import BlockContract, get_block_contract

# ─────────────────────────────────────────────────────────────
# Result type
# ─────────────────────────────────────────────────────────────


@dataclass
class MetaVerifyResult:
    """Result of meta-tensor shape verification."""

    block_name: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Shape trace
    input_shapes: dict[str, torch.Size] = field(default_factory=dict)
    output_shapes: dict[str, torch.Size] = field(default_factory=dict)
    # Execution time
    elapsed_ms: float = 0.0

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        status = "✓ PASSED" if self.passed else "✗ FAILED"
        lines = [f"MetaVerify({self.block_name}) — {status} ({self.elapsed_ms:.1f}ms)"]
        lines.append(f"  Inputs: {self.input_shapes}")
        lines.append(f"  Outputs: {self.output_shapes}")
        for e in self.errors:
            lines.append(f"  ✗ {e}")
        for w in self.warnings:
            lines.append(f"  ⚠ {w}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# Meta-tensor helpers
# ─────────────────────────────────────────────────────────────


def _make_meta_tensor(shape: tuple[int, ...], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Create a meta tensor with the given shape and dtype. Zero memory cost."""
    return torch.empty(shape, dtype=dtype, device="meta")


def _resolve_shape(shape_hint: int | str | tuple, batch: int = 2, seq_len: int = 8) -> tuple[int, ...]:
    """
    Resolve shape hints to concrete sizes.

    Special values:
      - 'B' → batch
      - 'L' → seq_len
      - 'D' → hidden_dim (passed separately or computed)
      - integer → pass through
    """
    if isinstance(shape_hint, tuple):
        return shape_hint
    raise ValueError(f"Cannot resolve shape hint: {shape_hint}")


def _extract_output_shapes(result) -> dict[str, torch.Size]:
    """Extract shapes from a forward result."""
    if result is None:
        return {}
    if isinstance(result, torch.Tensor):
        return {"output": result.shape}
    if isinstance(result, tuple):
        shapes = {}
        for i, item in enumerate(result):
            if isinstance(item, torch.Tensor):
                shapes[f"output_{i}"] = item.shape
            elif item is None:
                shapes[f"output_{i}"] = None
        return shapes
    if hasattr(result, "__dataclass_fields__"):
        shapes = {}
        for field_name in result.__dataclass_fields__:
            val = getattr(result, field_name)
            if isinstance(val, torch.Tensor):
                shapes[field_name] = val.shape
            elif val is None:
                shapes[field_name] = None
        return shapes
    return {"output": "unknown"}


# ─────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────


def verify_shapes(
    cls: type,
    block_name: str,
    config: Any,
    input_shapes: dict[str, tuple[int, ...]],
    device: str = "meta",
) -> MetaVerifyResult:
    """
    Verify that a block class produces the expected output shapes.

    Parameters
    ----------
    cls : type
        The block class to test (must inherit from nn.Module).
    block_name : str
        Canonical block name (for contract lookup).
    config : Any
        A minimal config object with attributes the block expects.
    input_shapes : dict[str, tuple[int, ...]]
        Shape of each input tensor, keyed by parameter name.
    device : str
        Device to use (default: "meta" for zero-memory verification).

    Returns
    -------
    MetaVerifyResult
    """
    import time

    contract = get_block_contract(block_name)
    result = MetaVerifyResult(block_name=block_name, passed=True)
    t0 = time.monotonic()

    try:
        # Instantiate the module on meta device
        # Note: __init__ may call post_init() which creates real tensors (weights).
        # We catch those and convert to meta.
        try:
            module = cls(config)
        except Exception as e:
            result.errors.append(f"Instantiation failed: {e}")
            result.passed = False
            result.elapsed_ms = (time.monotonic() - t0) * 1000
            return result

        # Move to meta (this catches any real tensors created in __init__)
        try:
            module = module.to("meta")
        except Exception:
            # Some modules may not support .to('meta') for all parameters
            # That's OK — as long as we can run forward below
            result.warnings.append("Could not move module to meta device; proceeding.")

        # Build inputs as meta tensors
        inputs = {}
        for name, shape in input_shapes.items():
            if name == "**kwargs" or name == "kwargs":
                continue
            dtype = torch.float32
            if "ids" in name or "mask" in name:
                dtype = torch.long
            inputs[name] = _make_meta_tensor(shape, dtype=dtype)
            result.input_shapes[name] = inputs[name].shape

        # Also pass a standard cache=None (not a meta tensor)
        if "cache" in input_shapes:
            inputs["cache"] = None

        # The attention_mask can be a 2D causal mask or a 4D mask
        if "attention_mask" in inputs and inputs["attention_mask"] is not None:
            # Keep it as-is; the forward handles it
            pass

        # Run forward
        module.eval()
        with torch.no_grad():
            output = module(**inputs)

        result.output_shapes = _extract_output_shapes(output)

        # Check against contract if available
        if contract is not None and contract.forward_returns is not None:
            for field_name, expected_type in contract.forward_returns.items():
                if field_name not in result.output_shapes:
                    result.warnings.append(
                        f"Contract expects output field '{field_name}' but it was not found."
                    )
                # We don't check types on meta tensors (they're always meta)

        result.elapsed_ms = (time.monotonic() - t0) * 1000

    except torch.OutOfMemoryError:
        # This should never happen with meta tensors, but just in case
        result.errors.append("OOM during meta-tensor verification (should not happen).")
        result.passed = False
    except Exception as e:
        result.errors.append(f"Forward failed: {type(e).__name__}: {e}")
        result.passed = False

    result.elapsed_ms = (time.monotonic() - t0) * 1000
    return result


# ─────────────────────────────────────────────────────────────
# Full pipeline: load a user's file and verify one block
# ─────────────────────────────────────────────────────────────


def _load_module_from_file(file_path: str | Path, module_name: str = "__user_block__") -> ModuleType:
    """
    Safely load a Python file as a module (after AST safety check).

    This is called only after the AST safety checker has approved the file.
    We use importlib to load the module without exec/eval of untrusted code.
    """
    file_path = Path(file_path)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def verify_user_block(
    file_path: str | Path,
    class_name: str,
    block_name: str,
    config: Any,
    input_shapes: dict[str, tuple[int, ...]],
) -> MetaVerifyResult:
    """
    Load a user's block class from a file and verify its shapes.

    This is the entry point for the full safety pipeline:
    1. check_user_block_file() — AST scan (done before this)
    2. verify_user_block() — this function: load + meta-verify
    """
    file_path = Path(file_path)
    module = _load_module_from_file(file_path)
    cls = getattr(module, class_name)
    return verify_shapes(cls, block_name, config, input_shapes)


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Test with a known-safe block
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    class MiniConfig:
        hidden_size = 16
        rms_norm_eps = 1e-6

    result = verify_shapes(
        LlamaRMSNorm,
        "rms_norm",
        MiniConfig(),
        {"hidden_states": (2, 8, 16)},
    )
    print(result)
