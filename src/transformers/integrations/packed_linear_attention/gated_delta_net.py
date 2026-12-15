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
"""Packed-sequence version of the gated delta rule used in linear attention models."""

from collections.abc import Callable

import torch
from torch import nn

from ...generation.continuous_batching import PagedAttentionCache
from ..hub_kernels import use_kernel_func_from_hub_with_fallback
from .utils import P, R, supports_packed_inference


def packed_gated_delta_rule_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: PagedAttentionCache | None,
    layer_idx: int,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Packed-sequence version of `gated_delta_rule_forward`. The sequences are packed as a batch of one, of shape
    [1, num_tokens, num_heads, head_dim]. For caching, this function accepts either no cache, or a PagedAttentionCache
    with cache indices. The regular Cache is not supported because it does not plan for packed sequences. Without a
    cache, every sequence starts from a zeroed initial state and its next state is discarded.
    """
    max_length_q = kwargs.get("max_length_q", 0)
    cu_seq_lens_q, cu_seq_lens_q_cpu = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_q_cpu")
    read_index, write_index = kwargs.get("read_index"), kwargs.get("write_index")
    recurrent_state = (
        cache.get_recurrent_state(layer_idx, state_idx=state_idx, kwargs=kwargs) if cache is not None else None
    )

    if cu_seq_lens_q is None:
        raise ValueError("`cu_seq_lens_q` is required for the packed-sequence gated delta rule.")

    # If some prompts have more than one token, use the varlen path. It is not grapheable.
    if max_length_q != 1:

        # Since the varlen path is not grapheable, we can remove the padding sequences here
        cu_seq_lens_q_cpu = cu_seq_lens_q_cpu if cu_seq_lens_q_cpu is not None else cu_seq_lens_q.cpu()
        num_real_sequences = int((cu_seq_lens_q_cpu[:-1] < cu_seq_lens_q_cpu[-1]).sum())
        padding_detected = num_real_sequences < cu_seq_lens_q_cpu.shape[0] - 1
        if padding_detected:
            cu_seq_lens_q = cu_seq_lens_q[: num_real_sequences + 1]
            cu_seq_lens_q_cpu = cu_seq_lens_q_cpu[: num_real_sequences + 1]
            if recurrent_state is not None:
                read_index, write_index = read_index[:num_real_sequences], write_index[:num_real_sequences]

        out, final_state = gated_delta_rule_varlen(
            query,
            key,
            value,
            g=g,
            beta=beta,
            cu_seqlens=cu_seq_lens_q,
            cu_seqlens_cpu=cu_seq_lens_q_cpu,
            initial_state=recurrent_state[read_index] if recurrent_state is not None else None,
            output_final_state=recurrent_state is not None,
            use_qk_l2norm_in_kernel=True,
        )

    # Otherwise, use the decode path, which takes each token as a sequence of its own and is grapheable
    else:
        out, final_state = gated_delta_rule_decode(
            query.transpose(0, 1),
            key.transpose(0, 1),
            value.transpose(0, 1),
            g=g.transpose(0, 1),
            beta=beta.transpose(0, 1),
            initial_state=recurrent_state[read_index] if recurrent_state is not None else None,
            output_final_state=recurrent_state is not None,
            use_qk_l2norm_in_kernel=True,
        )
        out = out.transpose(0, 1)

    # If there is a cache, write the new states back into it
    if recurrent_state is not None:
        recurrent_state.index_copy_(0, write_index, final_state.to(recurrent_state.dtype))
    return out




@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
def gated_delta_rule_varlen(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gated delta rule over packed sequences, with one recurrent state per sequence. When the `fla` functions are
    available (through `kernels` or the package) this is replaced by `chunk_gated_delta_rule`. Their positions differ,
    so the arguments after `value` must be passed by name.
    The sequences are split in chunks, the intra-chunk quantities are computed for all chunks at once, then a scan
    carries the states from one of its chunks to the next. The scan's order and chunk layout are computed on the host,
    so this function cannot be captured in a CUDA graph, like its kernel counterpart.
    This function ignores padding tokens, but since the output is the same size as the input, the result for these
    tokens is undefined (zero here, garbage for the kernel counterpart).

    Args:
        query: Packed queries of shape [1, num_tokens, num_k_heads, k_head_dim]
        key: Packed keys of shape [1, num_tokens, num_k_heads, k_head_dim]
        value: Packed values of shape [1, num_tokens, num_v_heads, v_head_dim]
        g: Decay (in log space) of shape [1, num_tokens, num_v_heads]
        beta: Beta of shape [1, num_tokens, num_v_heads]
        cu_seqlens: Cumulative sequence lengths, shape [batch_size + 1].
        cu_seqlens_cpu: A copy of `cu_seqlens` on the CPU.
        chunk_size: Size of the chunks along the sequence dimension.
        initial_state: The state each sequence starts from, of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
            Can be left as `None` to start from zeroed states.
        output_final_state: Whether to return the state of each sequence after its last token.

    Returns:
        The output of shape [1, num_tokens, num_v_heads, v_head_dim], in the dtype of `query`, and the final states in
        fp32 if `output_final_state` is set, else `None`.
    """
    # Drop the batch dimension of the packed inputs
    query, key, value, g, beta = (x[0] for x in (query, key, value, g, beta))

    num_tokens, num_v_heads, v_head_dim = value.shape
    _, num_k_heads, k_head_dim = key.shape
    batch_size = cu_seqlens.shape[0] - 1
    dtype, device = query.dtype, query.device

    query, key, value, decay, beta = (x.float() for x in (query, key, value, g, beta))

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
