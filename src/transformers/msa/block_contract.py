# Copyright 2025 The HuggingFace Team. All rights reserved.
"""
Block Contracts — the ISA of MSA.

Every canonical Block has a contract. Every contract includes **kwargs
for forward-compatibility. A new block can either match a canonical
contract or declare its own inline.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

# ─────────────────────────────────────────────────────────────
# Block contract definition
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BlockContract:
    """
    The interface spec for one Block.

    Every contract includes ``**kwargs`` — blocks must accept and
    forward unknown kwargs. This is how attention passes ``sliding_window``
    or ``softcap`` without changing the contract.
    """

    canonical_name: str
    forward_params: dict[str, type | None]
    forward_returns: dict[str, type | None] | None = None
    return_annotation: str | None = None
    inherits_from: tuple[str, ...] = ("nn.Module",)
    config_keys: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self):
        # All contracts include kwargs. Immutable, so we use object.__setattr__
        if "kwargs" not in self.forward_params:
            object.__setattr__(self, "forward_params", {**self.forward_params, "kwargs": None})

    def check_signature(self, func: Callable) -> tuple[bool, str]:
        sig = inspect.signature(func)
        params = dict(sig.parameters)
        params.pop("self", None)

        has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        missing = []
        for name in self.forward_params:
            if name == "kwargs":
                continue  # checked separately
            if name not in params:
                missing.append(name)

        if missing:
            if not has_kwargs:
                return False, f"Missing: {missing} (and no **kwargs)"
            return False, f"Missing: {missing} (absorbed by **kwargs — OK only if passed through)"

        if not has_kwargs:
            return False, "Missing **kwargs — all blocks must accept **kwargs for forward-compat"

        return True, "OK"

    def __repr__(self) -> str:
        return f"BlockContract({self.canonical_name})"


# ─────────────────────────────────────────────────────────────
# Canonical Block Contracts
# ─────────────────────────────────────────────────────────────
# kwargs is added automatically by __post_init__.
# ─────────────────────────────────────────────────────────────

CANONICAL_BLOCK_CONTRACTS: dict[str, BlockContract] = {
    "rms_norm": BlockContract(
        canonical_name="rms_norm",
        forward_params={"hidden_states": torch.Tensor},
        return_annotation="torch.Tensor",
        config_keys=("hidden_size", "rms_norm_eps"),
        description="RMS normalization. (B, L, D) → (B, L, D).",
    ),
    "layer_norm": BlockContract(
        canonical_name="layer_norm",
        forward_params={"hidden_states": torch.Tensor},
        return_annotation="torch.Tensor",
        config_keys=("hidden_size", "layer_norm_eps"),
        description="Layer normalization. (B, L, D) → (B, L, D).",
    ),
    "rotary_embedding": BlockContract(
        canonical_name="rotary_embedding",
        forward_params={"x": torch.Tensor, "position_ids": torch.Tensor},
        return_annotation="tuple[torch.Tensor, torch.Tensor]",
        config_keys=("max_position_embeddings", "head_dim", "rope_theta"),
        description="Rotary Position Embedding. Returns (cos, sin).",
    ),
    "token_embedding": BlockContract(
        canonical_name="token_embedding",
        forward_params={"input_ids": torch.Tensor},
        return_annotation="torch.Tensor",
        inherits_from=("nn.Embedding",),
        config_keys=("vocab_size", "hidden_size"),
        description="Token embedding lookup. (B, L) → (B, L, D).",
    ),
    "mlp": BlockContract(
        canonical_name="mlp",
        forward_params={"hidden_states": torch.Tensor},
        return_annotation="torch.Tensor",
        config_keys=("hidden_size", "intermediate_size", "hidden_act"),
        description="Standard MLP (gate + up + down). (B, L, D) → (B, L, D).",
    ),
    "moe_mlp": BlockContract(
        canonical_name="moe_mlp",
        forward_params={"hidden_states": torch.Tensor},
        return_annotation="torch.Tensor",
        config_keys=("hidden_size", "intermediate_size", "num_experts", "top_k"),
        description="Mixture-of-Experts MLP. (B, L, D) → (B, L, D). "
        "Sub-blocks: gate (router), experts, shared_expert.",
    ),
    "attention": BlockContract(
        canonical_name="attention",
        forward_params={
            "hidden_states": torch.Tensor,
            "position_embeddings": None,  # tuple or None (global attention has no RoPE)
            "attention_mask": None,
            "cache": None,
        },
        return_annotation="tuple[torch.Tensor, torch.Tensor]",
        config_keys=("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim"),
        description="Multi-head attention. Returns (attn_output, attn_weights).",
    ),
    "cross_attention": BlockContract(
        canonical_name="cross_attention",
        forward_params={
            "hidden_states": torch.Tensor,
            "encoder_hidden_states": None,
            "attention_mask": None,
            "cache": None,
        },
        return_annotation="tuple[torch.Tensor, torch.Tensor]",
        config_keys=("hidden_size", "num_attention_heads", "cross_attention_dim"),
        description="Cross-attention. Returns (attn_output, attn_weights).",
    ),
    "decoder_layer": BlockContract(
        canonical_name="decoder_layer",
        forward_params={
            "hidden_states": torch.Tensor,
            "attention_mask": None,
            "position_ids": None,
            "cache": None,
            "position_embeddings": None,
        },
        return_annotation="torch.Tensor",
        config_keys=("hidden_size",),
        description="Decoder layer: norm → attention → residual → norm → MLP → residual.",
    ),
    "encoder_layer": BlockContract(
        canonical_name="encoder_layer",
        forward_params={"hidden_states": torch.Tensor, "attention_mask": None},
        return_annotation="torch.Tensor",
        config_keys=("hidden_size",),
        description="Encoder layer: attention → residual → norm → MLP → residual.",
    ),
    "lm_head": BlockContract(
        canonical_name="lm_head",
        forward_params={"hidden_states": torch.Tensor},
        return_annotation="torch.Tensor",
        inherits_from=("nn.Linear", "nn.Module"),
        config_keys=("hidden_size", "vocab_size"),
        description="LM head: linear projection to vocab. (B, L, D) → (B, L, V).",
    ),
    "decoder_model": BlockContract(
        canonical_name="decoder_model",
        forward_params={
            "input_ids": None,
            "attention_mask": None,
            "position_ids": None,
            "cache": None,
        },
        return_annotation="BaseModelOutputWithPast",
        inherits_from=("PreTrainedModel",),
        config_keys=("vocab_size", "hidden_size", "num_hidden_layers"),
        description="Decoder backbone: embed → layers → norm.",
    ),
    "causal_lm": BlockContract(
        canonical_name="causal_lm",
        forward_params={
            "input_ids": None,
            "attention_mask": None,
            "position_ids": None,
            "cache": None,
        },
        forward_returns={"logits": torch.Tensor},
        return_annotation="CausalLMOutputWithPast",
        inherits_from=("PreTrainedModel", "GenerationMixin"),
        config_keys=("vocab_size", "hidden_size"),
        description="Causal LM: embed → backbone → lm_head → loss.",
    ),
    "cross_entropy_loss": BlockContract(
        canonical_name="cross_entropy_loss",
        forward_params={"logits": torch.Tensor, "labels": torch.Tensor},
        return_annotation="torch.Tensor",
        description="Cross-entropy loss. (B, L, V) + (B, L) → scalar.",
    ),
    "learned_positional_embedding": BlockContract(
        canonical_name="learned_positional_embedding",
        forward_params={"position_ids": torch.Tensor},
        return_annotation="torch.Tensor",
        inherits_from=("nn.Embedding",),
        config_keys=("max_position_embeddings", "hidden_size"),
        description="Learned absolute position embedding.",
    ),
}

# ── Sub-block contracts referenced from parent blocks ──
# These are slots within larger blocks. E.g. moe_mlp contains a
# shared_expert sub-block. A model can override just that slot
# by referencing "moe_mlp.shared_expert".

SUB_BLOCK_CONTRACTS: dict[str, BlockContract] = {
    "moe_mlp.shared_expert": BlockContract(
        canonical_name="moe_mlp.shared_expert",
        forward_params={"hidden_states": torch.Tensor},
        return_annotation="torch.Tensor",
        config_keys=("hidden_size", "shared_intermediate_size"),
        description="Shared expert in an MoE block — every token passes through it "
        "in addition to its routed experts. Returns normalized output.",
    ),
    "moe_mlp.gate": BlockContract(
        canonical_name="moe_mlp.gate",
        forward_params={"hidden_states": torch.Tensor},
        return_annotation="tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
        config_keys=("hidden_size", "num_experts", "num_experts_per_tok"),
        description="Router/gate in an MoE block. Returns (router_logits, topk_weights, topk_indices).",
    ),
    "moe_mlp.experts": BlockContract(
        canonical_name="moe_mlp.experts",
        forward_params={"hidden_states": torch.Tensor, "top_k_index": torch.Tensor, "top_k_weights": torch.Tensor},
        return_annotation="torch.Tensor",
        config_keys=("hidden_size", "moe_intermediate_size", "num_experts"),
        description="Routed experts in an MoE block. Dispatches tokens to top-k experts.",
    ),
    "attention.qk_norm": BlockContract(
        canonical_name="attention.qk_norm",
        forward_params={"hidden_states": torch.Tensor},
        return_annotation="torch.Tensor",
        config_keys=("head_dim", "rms_norm_eps"),
        description="Per-head Q/K normalization before attention (used in ErGo, Cohere).",
    ),
    # ── Image processor contracts (overrideable across 400+ models) ──
    "image_processor.resize": BlockContract(
        canonical_name="image_processor.resize",
        forward_params={"image": torch.Tensor, "size": None},
        return_annotation="torch.Tensor",
        inherits_from=("BaseImageProcessor",),
        description="Resize an image to target size. (C, H, W) → (C, H', W').",
    ),
    "image_processor.rescale": BlockContract(
        canonical_name="image_processor.rescale",
        forward_params={"image": torch.Tensor, "scale": None, "data_format": None},
        return_annotation="torch.Tensor",
        inherits_from=("BaseImageProcessor",),
        description="Rescale pixel values (e.g. divide by 255). Called before normalize.",
    ),
    "image_processor.normalize": BlockContract(
        canonical_name="image_processor.normalize",
        forward_params={"image": torch.Tensor, "mean": None, "std": None, "data_format": None},
        return_annotation="torch.Tensor",
        inherits_from=("BaseImageProcessor",),
        description="Normalize with mean and std. Called after rescale.",
    ),
    "image_processor.center_crop": BlockContract(
        canonical_name="image_processor.center_crop",
        forward_params={"image": torch.Tensor, "size": None, "data_format": None},
        return_annotation="torch.Tensor",
        inherits_from=("BaseImageProcessor",),
        description="Center-crop to target size.",
    ),
    "image_processor.pad": BlockContract(
        canonical_name="image_processor.pad",
        forward_params={"image": torch.Tensor},
        return_annotation="torch.Tensor",
        inherits_from=("BaseImageProcessor",),
        description="Pad images to the same size for batching.",
    ),
    # ── Feature extractor contracts (audio) ──
    "feature_extractor.extract": BlockContract(
        canonical_name="feature_extractor.extract",
        forward_params={"raw_speech": torch.Tensor},
        return_annotation="torch.Tensor",
        inherits_from=("FeatureExtractionMixin",),
        description="Extract features from raw audio waveform. (T,) → (F, L).",
    ),
}

# ─────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────

_USER_CONTRACTS: dict[str, BlockContract] = {}


def register_block_contract(contract: BlockContract) -> None:
    if contract.canonical_name in CANONICAL_BLOCK_CONTRACTS:
        raise ValueError(f"Canonical contract '{contract.canonical_name}' already exists.")
    _USER_CONTRACTS[contract.canonical_name] = contract


def get_block_contract(name: str) -> BlockContract | None:
    return CANONICAL_BLOCK_CONTRACTS.get(name) or SUB_BLOCK_CONTRACTS.get(name) or _USER_CONTRACTS.get(name)


def list_canonical_blocks() -> list[str]:
    return sorted(CANONICAL_BLOCK_CONTRACTS.keys())


def list_sub_blocks() -> list[str]:
    return sorted(SUB_BLOCK_CONTRACTS.keys())
