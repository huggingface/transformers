# Copyright 2026 The HuggingFace Inc. team.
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
"""Packed-sequence version of the gated delta rule used in gated delta net layers."""

import torch

from ...cache_utils import Cache
from ...generation.continuous_batching import PagedAttentionCache
from ...utils import is_flash_linear_attention_available


def packed_gated_delta_rule_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: Cache | PagedAttentionCache | None,
    layer_idx: int,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Packed-sequence version of `gated_delta_rule_forward`, with the same signature. The sequences are packed as a
    batch of one, of shape [1, num_tokens, num_heads, head_dim]. For caching, this function accepts either no cache, or
    a PagedAttentionCache with cache indices. Only the `flash-linear-attention` kernel is supported for now."""
    # 0.5.1 is the first version with the Gated DeltaNet 2 recurrent kernel used for decode batches
    if not is_flash_linear_attention_available(min_version="0.5.1"):
        raise ImportError(
            "The gated delta rule needs `flash-linear-attention>=0.5.1` for packed sequences: "
            "`pip install -U flash-linear-attention`"
        )
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    # Decode batches have a single token per sequence: their states are updated in place, without the chunk kernel,
    # which reads the sequence lengths on the host and thus cannot be captured in CUDA graphs
    if isinstance(cache, PagedAttentionCache) and kwargs.get("max_length_q") == 1:
        return paged_gated_delta_rule_decode(query, key, value, g, beta, cache, layer_idx, state_idx, **kwargs)

    recurrent_state = initial_state = None
    if cache is not None:
        recurrent_state = cache.get_recurrent_state(layer_idx, state_idx=state_idx, kwargs=kwargs)
        initial_state = recurrent_state[kwargs["read_index"]]

    core_attn_out, final_state = chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=cache is not None,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=kwargs["cu_seq_lens_q"],
    )
    if cache is not None:
        recurrent_state.index_copy_(0, kwargs["write_index"].long(), final_state.to(recurrent_state.dtype))
    return core_attn_out


def paged_gated_delta_rule_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: PagedAttentionCache,
    layer_idx: int,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Version of `packed_gated_delta_rule_forward` for decode batches, where each sequence has a single token. Each
    recurrent state is read and written in place in the paged cache, by one kernel ([scratch] Triton, in place of the
    recurrent kernel of fla's Gated DeltaNet 2 and the copies to fit its inputs)."""
    from ._triton_decode import gated_delta_rule_decode_inplace

    # The recurrent states of all blocks, and this allocator's read and write indices set in the kwargs
    recurrent_state = cache.get_recurrent_state(layer_idx, state_idx=state_idx, kwargs=kwargs)
    core_attn_out = gated_delta_rule_decode_inplace(
        query[0], key[0], value[0], g[0], beta[0], recurrent_state, kwargs["read_index"], kwargs["write_index"]
    )
    return core_attn_out[None]
