"""
User Block example: a custom Flash Attention that replaces LlamaAttention.

This file lives on the Hub at `arthurz/llama-flash-attention-msa/modeling_attention.py`.
It passes the MSA safety checker because:

1. ✓ Imports only from allowed modules (torch, transformers)
2. ✓ Inherits from `nn.Module` (safe base class)
3. ✓ `@implements_block("attention")` — forward signature matches the contract
4. ✓ No file I/O, no os/subprocess/sys, no network calls
5. ✓ Pure tensor→tensor transformation

The user writes this with the same modular approach they already know —
inherit from the existing LlamaAttention, override only what's different.
"""

import torch
from torch import nn

# Allowed import: transformers internals
from transformers.cache_utils import Cache
from transformers.integrations.hub_kernels import use_kernel_forward_from_hub
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

# Pull in the parent attention class from transformers
from transformers.models.llama.modeling_llama import (
    LlamaAttention,          # <— inherits from nn.Module
    apply_rotary_pos_emb,    # <— pure function, always safe
    eager_attention_forward, # <— pure function
    repeat_kv,               # <— pure function
)


@use_kernel_forward_from_hub("flash_attention")
@implements_block("attention")
class FlashLlamaAttention(LlamaAttention):
    """
    Custom attention that uses a flash-attention kernel from the hub.

    Inherits from LlamaAttention (which inherits from nn.Module).
    Only overrides the forward to dispatch via the registered kernel.

    The ``@implements_block("attention")`` decorator tells MSA:
    "this class satisfies the attention Block contract."
    The safety checker verifies the forward signature matches.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # ── Q, K, V projections ──
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # ── RoPE ──
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # ── KV cache ──
        if cache is not None:
            key_states, value_states = cache.update(
                key_states, value_states, self.layer_idx, kwargs=kwargs
            )

        # ── Dispatch to flash attention kernel ──
        # The kernel is loaded from the Hub (safe: it passed its own MSA check).
        # The fallback is eager_attention_forward.
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        # ── Output projection ──
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


# ─────────────────────────────────────────────────────────────
# What the MSA safety checker does with this file:
#
#  Phase 1 — Import scan:
#    torch ✓  torch.nn ✓  transformers.* ✓
#    No banned imports. PASS.
#
#  Phase 2 — Inheritance scan:
#    FlashLlamaAttention → LlamaAttention → nn.Module ✓
#    PASS.
#
#  Phase 3 — Signature check:
#    forward(hidden_states, position_embeddings, attention_mask, cache, **kwargs)
#    vs BlockContract("attention"):
#      hidden_states ✓  position_embeddings ✓  attention_mask ✓  cache ✓  **kwargs ✓
#    return annotation: tuple[torch.Tensor, torch.Tensor] ✓
#    PASS.
#
#  Phase 4 — Meta-tensor verification:
#    Instantiate with mini config (D=16, heads=2)
#    Forward with meta tensors (B=2, L=8, D=16)
#    Output shapes match contract ✓
#    PASS.
#
#  Result: ✓ APPROVED — User Block is safe to load without trust_remote_code.
# ─────────────────────────────────────────────────────────────
