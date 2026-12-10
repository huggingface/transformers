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
"""Alternative functions used in linear attention models for when the sequences are packed together."""

from collections.abc import Callable

import torch

from ...cache_utils import Cache
from ...generation.continuous_batching import PagedAttentionCache
from ...utils import is_flash_linear_attention_available
from .utils import P, R, supports_packed_inference


def varlen_gated_delta_rule_forward(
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
    """Version of `gated_delta_rule_forward` for packed sequences, with the same signature. The sequences are packed as
    a batch of one, of shape [1, num_tokens, num_heads, head_dim]. For caching, this function accepts either no cache,
    or a PagedAttentionCache with a read index. Only the `flash-linear-attention` kernel is supported for now."""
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

    initial_state = recurrent_state = None
    if cache is not None:
        # Also selects this layer's read and write indices in kwargs
        recurrent_state = cache.get_recurrent_state(layer_idx, state_idx, kwargs)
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
    if recurrent_state is not None:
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
    """Version of `varlen_gated_delta_rule_forward` for decode batches, where each sequence has a single token. Each
    recurrent state is read and written in place in the paged cache, by the recurrent kernel of Gated DeltaNet 2. The
    gated delta rule is a special case of it, with the decay `g` and the gates `b` and `w` broadcast over the heads'
    key or value dimension, and `b = w = beta`."""
    from fla.ops.gdn2.fused_recurrent import fused_recurrent_gdn2_fwd

    # The packed batch of one becomes a batch of single-token sequences: [num_tokens, 1, num_heads, head_dim]
    query, key, value = (x.transpose(0, 1).contiguous() for x in (query, key, value))
    g, beta = (x.transpose(0, 1).unsqueeze(-1) for x in (g, beta))  # [num_tokens, 1, num_v_heads, 1]
    head_k_dim, head_v_dim = key.shape[-1], value.shape[-1]

    # Sequence i reads its state at state_idx[i, num_accepted_tokens - 1] and writes it at state_idx[i, t] after its
    # t-th token. With a single token per sequence, rows (write index, read index) and `num_accepted_tokens = 2`
    # make each sequence read its state at state_idx[i, 1] (its read index) and write at state_idx[i, 0] (write index)
    read_index, write_index = cache.get_linear_state_indices(layer_idx, **kwargs)
    state_indices = torch.stack([write_index, read_index], dim=1)
    # TODO: state_indices and num_accepted_tokens are the same for all layers but rebuilt in each one, and g, b and w
    # are materialized with expand().contiguous(): build the indices once per step and avoid the copies

    initial_state = cache.get_recurrent_state(layer_idx, state_idx, kwargs)

    core_attn_out, _ = fused_recurrent_gdn2_fwd(
        q=query,
        k=key,
        v=value,
        g=g.expand(-1, -1, -1, head_k_dim).contiguous(),
        b=beta.expand(-1, -1, -1, head_k_dim).contiguous(),
        w=beta.expand(-1, -1, -1, head_v_dim).contiguous(),
        initial_state=initial_state,
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        num_accepted_tokens=torch.full_like(write_index, 2),
        use_qk_l2norm_in_kernel=True,
    )
    return core_attn_out.transpose(0, 1)


def supports_packed_inference_gated_delta_rule(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `gated_delta_rule_forward`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is
    re-routed to `varlen_gated_delta_rule_forward`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(varlen_gated_delta_rule_forward)(func)
