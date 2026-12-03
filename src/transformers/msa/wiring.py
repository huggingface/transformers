# Copyright 2025 The HuggingFace Team. All rights reserved.
"""
Model Wiring — block manifest (config.json msa field).

Every block entry has two reserved keys: ``base`` and ``class``.
Everything else IS a sub-block override. No ``blocks`` wrapper.
The nesting IS the path.

┌──────────────────────────────────────────────────────────┐
│  {                                                       │
│    "model_type": "ergo",                                 │
│    "msa": {                                              │
│      "causal_lm": {                                      │
│        "base": "DeepseekV3ForCausalLM",                  │
│        "class": "ErgoForCausalLM",                       │
│        "model": {                                        │
│          "base": "DeepseekV3Model",                      │
│          "class": "ErgoModel",                           │
│          "embed_tokens": {                                │
│            "base": "nn.Embedding",                       │
│            "class": "ErgoTextScaledWordEmbedding"         │
│          },                                              │
│          "layers": {                                     │
│            "base": "GradientCheckpointingLayer",          │
│            "class": "ErgoDecoderLayer",                  │
│            "self_attn": {                                │
│              "base": "nn.Module",                        │
│              "class": "ErgoAttention"                    │
│            },                                            │
│            "moe_mlp": {                                  │
│              "base": "DeepseekV3MoE",                    │
│              "class": "ErgoMoE",                         │
│              "shared_expert": {                          │
│                "base": "nn.Module",                      │
│                "class": "ErgoSharedExpert"               │
│              }                                           │
│            }                                             │
│          }                                               │
│        }                                                 │
│      }                                                   │
│    }                                                     │
│  }                                                       │
└──────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from .block_contract import BlockContract, get_block_contract

# ── Reserved keys in a block entry ──
_RESERVED = {"base", "class", "file", "variants", "forward", "returns", "overrides"}

# ── Canonical class map (per model family) ──

CANONICAL_CLASS_MAP: dict[str, dict[str, str]] = {
    "llama": {
        "rms_norm": "LlamaRMSNorm", "rotary_embedding": "LlamaRotaryEmbedding",
        "mlp": "LlamaMLP", "attention": "LlamaAttention",
        "decoder_layer": "LlamaDecoderLayer", "decoder_model": "LlamaModel",
        "causal_lm": "LlamaForCausalLM", "token_embedding": "nn.Embedding",
        "lm_head": "nn.Linear",
    },
    "gemma": {
        "rms_norm": "GemmaRMSNorm", "rotary_embedding": "GemmaRotaryEmbedding",
        "mlp": "GemmaMLP", "attention": "GemmaAttention",
        "decoder_layer": "LlamaDecoderLayer", "decoder_model": "GemmaModel",
        "causal_lm": "GemmaForCausalLM", "token_embedding": "GemmaTextScaledWordEmbedding",
        "lm_head": "nn.Linear",
    },
    "gemma2": {
        "rms_norm": "Gemma2RMSNorm", "rotary_embedding": "Gemma2RotaryEmbedding",
        "mlp": "Gemma2MLP", "attention": "Gemma2Attention",
        "decoder_layer": "Gemma2DecoderLayer", "decoder_model": "Gemma2Model",
        "causal_lm": "Gemma2ForCausalLM", "token_embedding": "Gemma2TextScaledWordEmbedding",
        "lm_head": "nn.Linear",
    },
    "mistral": {
        "rms_norm": "MistralRMSNorm", "rotary_embedding": "MistralRotaryEmbedding",
        "mlp": "MistralMLP", "attention": "MistralAttention",
        "decoder_layer": "MistralDecoderLayer", "decoder_model": "MistralModel",
        "causal_lm": "MistralForCausalLM", "token_embedding": "nn.Embedding",
        "lm_head": "nn.Linear",
    },
    "qwen2": {
        "rms_norm": "Qwen2RMSNorm", "rotary_embedding": "Qwen2RotaryEmbedding",
        "mlp": "Qwen2MLP", "attention": "Qwen2Attention",
        "decoder_layer": "Qwen2DecoderLayer", "decoder_model": "Qwen2Model",
        "causal_lm": "Qwen2ForCausalLM", "token_embedding": "nn.Embedding",
        "lm_head": "nn.Linear",
    },
}

_BASE_MODULE: dict[str, str] = {
    "llama": "transformers.models.llama.modeling_llama",
    "gemma": "transformers.models.gemma.modeling_gemma",
    "gemma2": "transformers.models.gemma2.modeling_gemma2",
    "mistral": "transformers.models.mistral.modeling_mistral",
    "qwen2": "transformers.models.qwen2.modeling_qwen2",
}


# ─────────────────────────────────────────────────────────────
# BlockEntry
# ─────────────────────────────────────────────────────────────

@dataclass
class BlockEntry:
    """
    One block. ``base`` and ``class`` are metadata.
    Every other key IS a sub-block override.
    """
    base_class: str = "nn.Module"
    class_name: str | None = None
    file: str | None = None
    variants: list[str] = field(default_factory=list)
    forward_params: list[str] | None = None
    return_annotation: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)  # per-instance config overrides
    _sub_blocks: dict[str, "BlockEntry"] = field(default_factory=dict)

    @property
    def effective_class(self) -> str:
        return self.class_name or self.base_class

    @property
    def sub_blocks(self) -> dict[str, "BlockEntry"]:
        return self._sub_blocks

    def walk(self, prefix: str = "") -> list[tuple[str, "BlockEntry"]]:
        result = []
        for name, child in self._sub_blocks.items():
            child_path = f"{prefix}.{name}" if prefix else name
            result.append((child_path, child))
            result.extend(child.walk(child_path))
        return result

    def get_sub(self, path: str) -> "BlockEntry | None":
        parts = path.split(".")
        entry = self
        for part in parts:
            entry = entry._sub_blocks.get(part)
            if entry is None:
                return None
        return entry

    def to_dict(self) -> str | dict:
        if self.class_name is None and not self._sub_blocks and not self.forward_params and not self.overrides:
            return self.base_class

        d: dict[str, Any] = {}
        if self.base_class != "nn.Module" or self.class_name:
            d["base"] = self.base_class
        if self.class_name:
            d["class"] = self.class_name
        if self.file:
            d["file"] = self.file
        if self.variants:
            d["variants"] = self.variants
        if self.overrides:
            d["overrides"] = self.overrides
        if self.forward_params is not None:
            d["forward"] = self.forward_params
            if self.return_annotation:
                d["returns"] = self.return_annotation
        for name, child in self._sub_blocks.items():
            d[name] = child.to_dict()
        if d == {"base": "nn.Module"}:
            return self.base_class
        return d

    @staticmethod
    def parse(raw: str | dict, _depth: int = 0) -> "BlockEntry":
        if _depth > 100:
            raise ValueError("MSA block tree nested deeper than 100 levels — rejected")
        if isinstance(raw, str):
            return BlockEntry(base_class=raw)
        reserved = {"base", "class", "file", "variants", "forward", "returns", "overrides"}
        entry = BlockEntry(
            base_class=raw.get("base", "nn.Module"),
            class_name=raw.get("class"),
            file=raw.get("file"),
            variants=raw.get("variants", []),
            forward_params=raw.get("forward"),
            return_annotation=raw.get("returns"),
            overrides=raw.get("overrides", {}),
        )
        for key, value in raw.items():
            if key not in reserved:
                entry._sub_blocks[key] = BlockEntry.parse(value)
        return entry

    def get_contract(self, name: str = "") -> BlockContract | None:
        if self.forward_params is not None:
            parsed: dict[str, type | None] = {}
            for spec in self.forward_params:
                if ":" in spec:
                    nm, tn = spec.split(":", 1)
                    parsed[nm] = {"bool": bool, "int": int, "float": float, "str": str}.get(tn.strip(), None)
                else:
                    parsed[spec] = torch.Tensor
            return BlockContract(
                canonical_name=name or "__inline__",
                forward_params=parsed,
                return_annotation=self.return_annotation,
                inherits_from=(self.base_class,),
            )
        return None


# ─────────────────────────────────────────────────────────────
# WiringSpec — top-level block tree
# ─────────────────────────────────────────────────────────────

@dataclass
class WiringSpec:
    """Flat block manifest plus the trust policy for this model.

    ``msa_version``  spec revision the model was authored against.
    ``tier``         "strict" | "permissive" | "custom" (see safety_checker).
    ``allow``        extra importable packages, honoured at tier="custom".
    """
    model_type: str
    msa_version: str = "1.1"
    tier: str = "permissive"
    allow: list[str] = field(default_factory=list)
    spec_warnings: list[str] = field(default_factory=list)
    _blocks: dict[str, BlockEntry] = field(default_factory=dict)

    def __getitem__(self, name: str) -> BlockEntry | None:
        return self._blocks.get(name)

    def __setitem__(self, name: str, value: str | BlockEntry | dict):
        if isinstance(value, BlockEntry):
            self._blocks[name] = value
        elif isinstance(value, dict):
            self._blocks[name] = BlockEntry.parse(value)
        else:
            self._blocks[name] = BlockEntry(base_class=value)

    def __contains__(self, name: str) -> bool:
        return name in self._blocks

    def items(self):     return self._blocks.items()
    def keys(self):      return self._blocks.keys()
    def values(self):    return self._blocks.values()
    def __iter__(self):  return iter(self._blocks)

    def get_base(self, name: str) -> str | None:
        e = self._blocks.get(name)
        return e.base_class if e else None

    def get_class_name(self, name: str) -> str | None:
        e = self._blocks.get(name)
        return e.effective_class if e else None

    def get_sub(self, path: str) -> BlockEntry | None:
        parts = path.split(".")
        entry = self._blocks.get(parts[0])
        if entry is None:
            return None
        for part in parts[1:]:
            entry = entry._sub_blocks.get(part)
            if entry is None:
                return None
        return entry

    def walk(self) -> list[tuple[str, BlockEntry]]:
        result = []
        for name, entry in self._blocks.items():
            result.append((name, entry))
            result.extend(entry.walk(name))
        return result

    def validate(self) -> list[str]:
        """Structural + spec-version validation. Empty list means valid."""
        from .safety_checker import Tier
        from .version import check_fields, check_version

        errors: list[str] = []
        warnings: list[str] = []

        try:
            Tier.parse(self.tier)
        except ValueError as e:
            errors.append(str(e))

        if self.tier != "custom" and self.allow:
            errors.append(
                "`allow` is only honoured at tier='custom' — set tier='custom' "
                "or remove the entry"
            )

        _declared, version_errors, version_warnings = check_version(self.msa_version)
        errors.extend(version_errors)
        warnings.extend(version_warnings)

        used_fields: set[str] = {"base"}
        for _, entry in self.walk():
            if entry.forward_params is not None:
                used_fields.add("forward")
        field_errors, field_warnings = check_fields(used_fields, self.msa_version)
        errors.extend(field_errors)
        warnings.extend(field_warnings)
        self.spec_warnings = warnings

        for path, entry in self.walk():
            leaf = path.rsplit(".", 1)[-1]
            if entry.class_name:
                continue
            if get_block_contract(leaf) is not None or get_block_contract(path) is not None:
                continue
            if entry._sub_blocks or entry.forward_params is not None:
                continue
            if entry.base_class.startswith(("nn.", "torch.")) or "." in entry.base_class:
                continue
            errors.append(
                f"'{path}': unknown block '{entry.base_class}' — add 'forward' "
                f"or inherit from a registered block"
            )

        return errors

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "model_type": self.model_type,
            "msa_version": self.msa_version,
            "tier": self.tier,
        }
        if self.allow:
            d["allow"] = self.allow
        for name, entry in self._blocks.items():
            d[name] = entry.to_dict()
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "WiringSpec":
        reserved = {"model_type", "msa_version", "tier", "allow"}
        spec = cls(
            model_type=d["model_type"],
            msa_version=d.get("msa_version", "1.1"),
            tier=d.get("tier", "permissive"),
            allow=list(d.get("allow", [])),
        )
        for key, value in d.items():
            if key not in reserved:
                spec[key] = BlockEntry.parse(value)
        return spec

    @classmethod
    def from_json(cls, json_str: str) -> "WiringSpec":
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def from_file(cls, path: str | Path) -> "WiringSpec":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def to_file(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @property
    def blocks(self) -> dict[str, BlockEntry]:
        return dict(self._blocks)


# ─────────────────────────────────────────────────────────────
# Resolution
# ─────────────────────────────────────────────────────────────

def _validate_block_class(cls, class_name: str) -> type:
    """A block must be a class, and an nn.Module subclass."""
    import inspect as _inspect
    import torch.nn as _nn

    if not _inspect.isclass(cls):
        raise ValueError(
            f"Block '{class_name}' resolved to {type(cls).__name__}, not a class"
        )
    if not issubclass(cls, _nn.Module):
        raise ValueError(
            f"Block '{class_name}' is not an nn.Module subclass"
        )
    return cls


def resolve_block_class(canonical_name: str, spec: WiringSpec | None = None, user_module=None) -> type:
    if spec is not None:
        entry = spec._blocks.get(canonical_name)
        if entry and entry.class_name:
            class_name = entry.class_name
            if user_module is not None:
                cls = getattr(user_module, class_name, None)
                if cls is not None:
                    return _validate_block_class(cls, class_name)
            for module_path in _BASE_MODULE.values():
                import importlib
                try:
                    mod = importlib.import_module(module_path)
                    cls = getattr(mod, class_name, None)
                    if cls is not None:
                        return _validate_block_class(cls, class_name)
                except (ImportError, AttributeError):
                    continue
            raise ValueError(f"Cannot resolve class '{class_name}' for '{canonical_name}'")
    raise KeyError(f"Block '{canonical_name}' not found")


def load_spec_from_config(config_dict: dict) -> WiringSpec | None:
    msa = config_dict.get("msa")
    if msa is None:
        return None
    return WiringSpec.from_dict({"model_type": config_dict.get("model_type", "unknown"), **msa})


def hash_user_block(block_path: str | Path) -> str:
    """SHA256 of a single file. Retained for the legacy single-file pin."""
    import hashlib

    return hashlib.sha256(Path(block_path).read_bytes()).hexdigest()


def iter_repo_python(repo_path: str | Path) -> list[Path]:
    """Every executable .py in a repo, deterministically ordered."""
    root = Path(repo_path)
    return sorted(
        (p for p in root.rglob("*.py") if "__pycache__" not in p.parts),
        key=lambda p: p.relative_to(root).as_posix(),
    )


def hash_repo(repo_path: str | Path) -> str:
    """
    SHA256 manifest over **every** .py file in the repo.

    Hashing only `user_block.py` left the rest of the repo unpinned: a
    `modeling_*.py` — the file that is actually imported — could be swapped
    for different bytes that still passed the AST gate, and the pin would not
    notice. The manifest binds each relative path to its bytes, so any added,
    removed, renamed or edited file changes the digest.
    """
    import hashlib

    root = Path(repo_path)
    digest = hashlib.sha256()
    for path in iter_repo_python(root):
        rel = path.relative_to(root).as_posix().encode()
        digest.update(rel)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def verify_user_block_hash(
    repo_path: str | Path, expected_hash: str, allow_legacy: bool = True
) -> bool:
    """
    Verify the repo against the pin in config.json.

    ``msa.hash`` is a manifest hash over all .py files. Repos pinned under the
    old single-file scheme are still accepted — one deprecation cycle — but the
    caller is expected to warn. Removal is scheduled for msa_version 2.0.
    """
    root = Path(repo_path)
    if hash_repo(root) == expected_hash:
        return True

    if allow_legacy:
        block = root / "user_block.py"
        if block.exists() and hash_user_block(block) == expected_hash:
            return True  # legacy single-file pin

    return False


def hash_scope(repo_path: str | Path, expected_hash: str) -> str:
    """Which pin matched: 'manifest', 'legacy' or 'none'."""
    root = Path(repo_path)
    if hash_repo(root) == expected_hash:
        return "manifest"
    block = root / "user_block.py"
    if block.exists() and hash_user_block(block) == expected_hash:
        return "legacy"
    return "none"


def load_user_module(
    repo_path: str | Path,
    expected_hash: str,
):
    """
    Load a user_block.py from a repo after safety-checking it.

    There is only one policy — the single deny-by-default allowlist. No
    tiers, no opt-ins, no escape hatch. If the file doesn't pass, it
    doesn't load.
    """
    import importlib.util, sys
    repo_path = Path(repo_path)
    block_file = repo_path / "user_block.py"
    if not block_file.exists():
        return None

    # Integrity is mandatory: without the pinned hash there is no guarantee
    # that the bytes executed are the bytes that were reviewed.
    if not expected_hash:
        raise ImportError(
            "load_user_module() requires the pinned `msa.hash` from config.json — "
            "refusing to execute an unverified user_block.py"
        )
    if not verify_user_block_hash(repo_path, expected_hash):
        raise ImportError(
            f"user_block.py hash mismatch! Expected {expected_hash[:16]}..., "
            f"got {hash_user_block(block_file)[:16]}... "
            f"The file may have been tampered with."
        )

    from .safety_checker import check_user_block_file

    report = check_user_block_file(str(block_file))
    if not report.passed:
        raise ImportError(f"user_block.py failed safety check:\n" + "\n".join(f"  - {e}" for e in report.errors))
    module_name = f"_msa_user_block_{repo_path.name}"
    spec = importlib.util.spec_from_file_location(module_name, block_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {block_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def list_base_models() -> list[str]:
    return sorted(_BASE_MODULE.keys())
