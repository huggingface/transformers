# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Various helpers to handle MLA and DSA input preparation"""

import inspect
from functools import lru_cache, wraps

import torch
from torch import nn

from ..distributed.utils import to_local
from ..modeling_flash_attention_utils import lazy_import_flash_attention
from ..utils.generic import is_flash_attention_requested
from ..utils.import_utils import _make_compile_constant


def _latents_can_save_flops(
    query_length: int,
    key_length: int,
    max_length_q: int | None,
    max_length_k: int | None,
    kv_lora_rank: int,
    expanded_dim: int,
) -> bool:
    """Returns True if using latents would save FLOPs compared to expanding the latents. The cost of each option does
    not depend on the attention implementation, and is estimated like this:

    1. Expanding the latents costs `kv_lora_rank * expanded_dim` per key for the projection, and then the attention
        costs `expanded_dim` per query-key (QK) pair, for the scores and the values

    2. Using the latents directly means there is no projection cost, but the attention costs `2 * kv_lora_rank` per QK
        pair, for the scores and the values, AND there is a pre- and post-processing cost of
        `kv_lora_rank * expanded_dim` per query

    The number of QK pairs (whether using the batched or packed format) is at most `query_length * max_length_k` and
    `max_length_q * key_length`: we use the min of the two upper bounds (worst case for latents).
    We return True if the cost of (1) is greater than the cost of (2), i.e. not expanding latents would save FLOPs.
    """
    # Those values may be None, worst case scenario they are equal to the query and key lengths
    max_length_q = max_length_q or query_length
    max_length_k = max_length_k or key_length

    max_qk_pairs = min(query_length * max_length_k, max_length_q * key_length)
    extra_flops = max_qk_pairs * (2 * kv_lora_rank - expanded_dim)
    saved_flops = (key_length - query_length) * kv_lora_rank * expanded_dim
    return extra_flops < saved_flops


@lru_cache
@_make_compile_constant
def _attention_supports_latents(
    attn_implementation: str,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    num_heads: int,
) -> bool:
    """Returns True if the attention implementation supports latents on this hardware with these dims. Only static
    checks, so the result is cached."""

    # Check that attention on latents is supported for the current hardware, implementation and shapes
    major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    if is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=3):
        version_ok = major == 9
        shape_ok = qk_rope_head_dim <= 64 and 256 <= kv_lora_rank <= 512
    elif is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=4):
        version_ok = major in (10, 11)
        shape_ok = qk_rope_head_dim == 64 and kv_lora_rank == 512 and 128 % num_heads == 0
    else:
        return False

    # If the version and the shape are compatible, the final check is that the loaded kernel takes `qv` as an input
    if version_ok and shape_ok:
        flash_varlen_fn = lazy_import_flash_attention(attn_implementation)[0][1]
        return (flash_varlen_fn is not None) and ("qv" in inspect.signature(flash_varlen_fn).parameters)
    return False


def _weight_is_valid(weight: torch.Tensor) -> bool:
    """Returns True if the given weight is usable for latent attention."""
    # Strip DTensor wrapping if it's there. This is expensive if gradient is enabled, so the caller checks grad first.
    weight = to_local(weight)
    return (
        type(weight) in (torch.Tensor, torch.nn.Parameter)  # weight must not be a (quantized) tensor subclass
        and weight.dtype in (torch.float16, torch.bfloat16)  # weight must be in half precision
        and weight.device.type != "meta"  # weight must not be offloaded (on the meta device)
    )


def use_latents_for_attention(
    module: torch.nn.Module,
    query_length: int,
    key_length: int,
    max_length_q: int | None = None,
    max_length_k: int | None = None,
    **kwargs,
) -> bool:
    """
    Returns True if the given module should use latents (as in MLA) for flash attention instead of expanding them. The
    module should use latents if all these conditions are met:
        - it is an MLA layer that can attend to its latents (`is_mla`, False for DSA layers for now)
        - it costs fewer FLOPs to use latents than expanding the latents (e.g. few queries for a lot of keys)
        - a compatible attention implementation, with appropriate dims: FA3 takes rotary dims up to 64 and latent ones
          from 256 to 512, FA4 only 64 and 512, with a number of heads that divides 128 (it packs at most 128 query
          heads per key head, in tiles of 128)
        - no autograd, since the FA3 backward ignores `qv` and the FA4 one asserts
        - the weight of `kv_b_proj` itself: a plain linear layer in half precision, not offloaded (on the meta device)
    NOTE: This function is not cached because its args have a high variance, so the cache would have a low hit rate. The
    expensive checks are performed in `_attention_supports_latents`, which is cached.
    """
    # Special case: if the implementation is vLLM's MLA, we never expand the latent and leave the choice to vLLM
    if not getattr(module, "is_mla", False):
        return False

    attn_implementation = module.config._attn_implementation  # type: ignore
    expanded_dims = module.qk_nope_head_dim + module.v_head_dim
    return (
        _attention_supports_latents(
            attn_implementation, module.qk_rope_head_dim, module.kv_lora_rank, module.num_heads
        )
        and not torch.is_grad_enabled()  # no autograd: FA3 ignores it, FA4 crashes, dtensor "to_local" w/ grad is slow
        and isinstance(module.kv_b_proj, torch.nn.Linear)  # projection layer must be a linear layer
        and _weight_is_valid(module.kv_b_proj.weight)  # plain half-precision weight, not quantized nor offloaded
        and _latents_can_save_flops(
            query_length, key_length, max_length_q, max_length_k, module.kv_lora_rank, expanded_dims
        )
    )


def conditional_kv_expansion(func):
    """A decorator around KV expansion functions that chooses whether or not to expand the latents, based on the
    attention implementation, the state of torch and the module, and the shapes of the input."""

    @wraps(func)
    def wrapper(
        self: nn.Module, query_length: int, kv_nope: torch.Tensor, k_rot: torch.Tensor, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_latents = use_latents_for_attention(self, query_length, kv_nope.shape[-2], **kwargs)
        return (k_rot, kv_nope) if use_latents else func(self, kv_nope, k_rot)

    return wrapper


def per_head_matmul(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiplies each head of hidden, of shape [batch_size, seq_len, num_heads, in_dim], by its own matrix in weight,
    of shape [num_heads, in_dim, out_dim]. Returns a tensor of shape [batch_size, seq_len, num_heads, out_dim]."""
    batch_size, seq_len, num_heads, in_dim = hidden.shape
    hidden = hidden.permute(2, 0, 1, 3).reshape(num_heads, batch_size * seq_len, in_dim)
    output = torch.bmm(hidden, weight)
    output = output.view(num_heads, batch_size, seq_len, -1)
    return output.permute(1, 2, 0, 3)  # [batch_size, seq_len, num_heads, out_dim]


def precompute_mla_tensors(
    module: torch.nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """If the latents are not expanded, precomputes the tensors needed to perform the attention on the latent KV:
        - keep only the rotated part of the query
        - compute the `qv` tensor, which attends to the KV latents
        - extract the value half of the `kv_b_proj` weight, to expand the attention output
    If the latents are already expanded, returns the query as it is, with `qv` and the value weight set to None.
    """
    # Expanded keys have non-rotary dims on top of the rotary ones, so only the latents match these head dims
    is_expanded = key.shape[-1] != module.qk_rope_head_dim or value.shape[-1] != module.kv_lora_rank
    if is_expanded:
        return query, None, None

    # Retrieve the local weight of the `kv_b_proj` layer and reshape it
    kv_weight = to_local(module.kv_b_proj.weight)  # type: ignore
    kv_weight = kv_weight.view(query.shape[2], -1, value.shape[-1])  # [heads, qk_nope + v head dims, kv_lora_rank]

    # Split the weight in key and value parts, and the query in non-RoPE and RoPE parts
    key_weight, value_weight = kv_weight.split([module.qk_nope_head_dim, module.v_head_dim], dim=1)
    query_nope, query = query.split([module.qk_nope_head_dim, module.qk_rope_head_dim], dim=-1)
    qv = per_head_matmul(query_nope, key_weight)
    return query, qv, value_weight
