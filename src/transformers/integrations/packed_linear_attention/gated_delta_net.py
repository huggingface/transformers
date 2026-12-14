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
    """Packed-sequence version of `gated_delta_rule_forward`, with the same signature. The sequences are packed as a
    batch of one, of shape [1, num_tokens, num_heads, head_dim]. For caching, this function accepts either no cache, or
    a PagedAttentionCache with cache indices. The regular Cache is not supported because it does not plan for packed
    sequences. Without a cache, every sequence starts from a zeroed initial state and its next state is discarded.
    With a cache, each sequence starts from the state at its read index, and its next state is written at its write
    index.
    """
    max_length_q = kwargs.get("max_length_q", 0)
    cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
    if cu_seq_lens_q is None:
        raise ValueError("`cu_seq_lens_q` is required for the packed-sequence gated delta rule.")
    # Also selects this layer's read and write indices in kwargs
    recurrent_state = (
        cache.get_recurrent_state(layer_idx, state_idx=state_idx, kwargs=kwargs) if cache is not None else None
    )
    read_index, write_index = kwargs.get("read_index"), kwargs.get("write_index")

    # If some prompts have more than one token, use the varlen path
    if max_length_q != 1:
        cu_seq_lens_q_cpu = kwargs.get("cu_seq_lens_q_cpu")
        if cu_seq_lens_q_cpu is None:
            cu_seq_lens_q_cpu = cu_seq_lens_q.cpu()
        # The sequences that start where the tokens end have no tokens and only pad the batch. They are dropped, so
        # that their states are not read. Without them, the lengths are passed as is: `flash-linear-attention` caches
        # its chunk layout by tensor identity, so every layer then reuses the layout of the first one.
        num_sequences = int((cu_seq_lens_q_cpu[:-1] < cu_seq_lens_q_cpu[-1]).sum())
        if num_sequences < cu_seq_lens_q_cpu.shape[0] - 1:
            cu_seq_lens_q = cu_seq_lens_q[: num_sequences + 1]
            cu_seq_lens_q_cpu = cu_seq_lens_q_cpu[: num_sequences + 1]
            if recurrent_state is not None:
                read_index, write_index = read_index[:num_sequences], write_index[:num_sequences]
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
    # [scratch] Decode on CUDA with a cache: one Triton kernel reads and writes the states in place
    elif recurrent_state is not None and query.is_cuda:
        from ._triton_decode import gated_delta_rule_decode_inplace

        out = gated_delta_rule_decode_inplace(
            query[0], key[0], value[0], g[0], beta[0], recurrent_state, read_index, write_index
        )
        return out[None]
    # Otherwise, use the decode path, which takes each token as a sequence of its own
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

    # If there is a cache, write the new states
    if recurrent_state is not None:
        recurrent_state.index_copy_(0, write_index, final_state.to(recurrent_state.dtype))
    return out


def _normalize_queries_and_keys(query_key: torch.Tensor) -> torch.Tensor:
    """l2-normalizes queries and keys stacked in a fp32 tensor of shape [..., 2, head_dim], like the
    `flash-linear-attention` kernels, and scales the queries by head_dim**-0.5, like `torch_chunk_gated_delta_rule`."""
    head_dim = query_key.shape[-1]
    # The l2 normalization x / sqrt(sum(x^2) + eps) is an RMS normalization with eps / head_dim, then a division by
    # sqrt(head_dim)
    query_key = nn.functional.rms_norm(query_key, (head_dim,), eps=1e-6 / head_dim).mul_(head_dim**-0.5)
    query_key[..., 0, :].mul_(head_dim**-0.5)
    return query_key


def _to_chunks(
    x: torch.Tensor, token_chunks: torch.Tensor, token_positions: torch.Tensor, num_chunks: int, chunk_size: int
) -> torch.Tensor:
    """Writes packed tokens in chunks and returns the chunks, of shape [num_chunks, num_heads, chunk_size, ...]. Each
    token goes to the position `token_positions` of the chunk `token_chunks`, and the positions that no token goes to
    stay zeros."""
    chunks = x.new_zeros(num_chunks, x.shape[1], chunk_size, *x.shape[2:])
    chunks[token_chunks, :, token_positions] = x
    return chunks


def _invert_ut_systems(key: torch.Tensor, beta: torch.Tensor, pairwise_decay: torch.Tensor) -> torch.Tensor:
    """Builds the UT system of each chunk and returns its inverse, with its columns scaled by beta, of shape
    [num_chunks, num_v_heads, chunk_size, chunk_size]. It is a separate function so that the systems are freed as soon
    as they are solved."""
    num_chunks, num_k_heads, chunk_size, _ = key.shape
    grouped_shape = (num_chunks, num_k_heads, -1, chunk_size, chunk_size)
    ut_system = (key @ key.transpose(-1, -2))[:, :, None] * pairwise_decay.view(grouped_shape)
    ut_system = ut_system.view_as(pairwise_decay).mul_(beta[..., :, None])
    # Solving against diag(beta), in place, gives the inverse with its columns already scaled by beta
    ut_inverse = torch.diag_embed(beta)
    torch.linalg.solve_triangular(ut_system, ut_inverse, upper=False, unitriangular=True, out=ut_inverse)
    return ut_inverse


def _apply_ut_inverses(
    key: torch.Tensor, value: torch.Tensor, beta: torch.Tensor, cum_decay: torch.Tensor, pairwise_decay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies the inverse of the UT system of each chunk to the values scaled by beta, and to the keys scaled by beta
    and the decay. Returns the new values and the decayed keys, both with one head per value head. It is a separate
    function so that the inverses are freed as soon as they are applied."""
    num_chunks, num_k_heads, chunk_size, k_head_dim = key.shape
    ut_inverse = _invert_ut_systems(key, beta, pairwise_decay)
    new_values = ut_inverse @ value
    # The inverses of a group of value heads are stacked along their rows, to be applied to their shared keys at once
    ut_inverse = ut_inverse.mul_(cum_decay.exp()[..., None, :]).view(num_chunks, num_k_heads, -1, chunk_size)
    k_cumdecay = (ut_inverse @ key).view(num_chunks, -1, chunk_size, k_head_dim)
    return new_values, k_cumdecay


@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
def gated_delta_rule_varlen(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None = None,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gated delta rule over packed sequences, with one recurrent state per sequence. When the inputs are on a device
    that `flash-linear-attention` supports and the package is installed, its `chunk_gated_delta_rule` is called
    instead, with the same arguments. Their positions differ, so the arguments after `value` must be passed by name.

    Like `torch_chunk_gated_delta_rule`, the sequences are split in chunks, the intra-chunk quantities are computed for
    all chunks at once, then a scan carries the recurrent state of each sequence from one of its chunks to the next.
    Here, each sequence starts a new chunk, so a chunk never holds tokens of two sequences.

    At step i, the scan takes each sequence through its i-th chunk. Once the sequences are sorted by length, the ones
    that have an i-th chunk are the first ones. The chunks are laid out step after step, so each step reads a
    contiguous range of chunks and of states. This layout depends on the sequence lengths, which are read on the host.
    So, like the `flash-linear-attention` kernel, this function cannot be captured in a CUDA graph.

    The intra-chunk part differs from `torch_chunk_gated_delta_rule` in three ways. Beta and the decay scale the rows
    and columns of the (chunk_size, chunk_size) matrices rather than the keys and values. The UT system is inverted
    once rather than solved twice. The queries and keys keep one head per key head, so the products that only depend
    on them are computed once per key head, not once per value head.

    Args:
        query: Packed queries of shape [1, num_tokens, num_k_heads, k_head_dim]. Tokens past `cu_seqlens[-1]` are
            padding. This function gives them zeros, and `flash-linear-attention` leaves their output unset.
        key: Packed keys of shape [1, num_tokens, num_k_heads, k_head_dim].
        value: Packed values of shape [1, num_tokens, num_v_heads, v_head_dim].
        g: Decay (in log space) of shape [1, num_tokens, num_v_heads].
        beta: Beta of shape [1, num_tokens, num_v_heads].
        cu_seqlens: Cumulative sequence lengths, shape [batch_size + 1].
        cu_seqlens_cpu: A copy of `cu_seqlens` on the CPU. Without it, `cu_seqlens` is copied to the CPU, which waits
            for the device.
        chunk_size: Size of the chunks along the sequence dimension.
        initial_state: The state each sequence starts from, of shape [batch_size, num_v_heads, k_head_dim,
            v_head_dim]. `None` to start from zeroed states.
        output_final_state: Whether to return the state of each sequence after its last token.
        use_qk_l2norm_in_kernel: Whether to l2-normalize the queries and keys. Only `True` is supported.

    Returns:
        The output of shape [1, num_tokens, num_v_heads, v_head_dim], in the dtype of `query`, and the final states in
        fp32 if `output_final_state` is set, else `None`.
    """
    if not use_qk_l2norm_in_kernel:
        raise ValueError("The packed-sequence gated delta rule only supports `use_qk_l2norm_in_kernel=True`.")
    # Drop the batch dimension of the packed inputs
    query, key, value, g, beta = (x[0] for x in (query, key, value, g, beta))
    num_tokens, num_v_heads, v_head_dim = value.shape
    _, num_k_heads, k_head_dim = key.shape
    batch_size = cu_seqlens.shape[0] - 1
    dtype, device = query.dtype, query.device

    query, key = _normalize_queries_and_keys(torch.stack([query, key], dim=-2).float()).unbind(dim=-2)
    value, decay, beta = value.float(), g.float(), beta.float()

    # Count the chunks of each step on the host: step i goes through the sequences with more than i chunks
    if cu_seqlens_cpu is None:
        cu_seqlens_cpu = cu_seqlens.cpu()
    num_real_tokens = int(cu_seqlens_cpu[-1])
    seq_num_chunks = (cu_seqlens_cpu.diff() + chunk_size - 1) // chunk_size
    num_steps = int(seq_num_chunks.max())
    num_active = (seq_num_chunks > torch.arange(num_steps)[:, None]).sum(dim=1)
    num_chunks = int(num_active.sum())
    # The chunks of step i start after those of the previous steps: min(i, number of chunks) for each sequence. This
    # is computed on the device, as copying it from the host would wait for the device.
    seq_lengths = cu_seqlens.diff()
    step_ids = torch.arange(num_steps, device=device)[:, None]
    step_starts = torch.minimum(step_ids, (seq_lengths + chunk_size - 1) // chunk_size).sum(dim=1)

    # Sort the sequences by length, then lay out their chunks step after step. The token at position p of a sequence
    # goes to position p % chunk_size of a chunk of step p // chunk_size: the one at the rank of its sequence.
    seq_order = torch.argsort(seq_lengths, descending=True)
    seq_ranks = torch.argsort(seq_order)  # the rank of each sequence in that order
    token_seqs = torch.repeat_interleave(
        torch.arange(batch_size, device=device), seq_lengths, output_size=num_real_tokens
    )
    positions = torch.arange(num_real_tokens, device=device) - cu_seqlens[token_seqs]
    token_chunks = step_starts[positions // chunk_size] + seq_ranks[token_seqs]
    token_positions = positions % chunk_size

    # Write the tokens in chunks, without the padding tokens. Positions past the end of their sequence stay zeros: with
    # a zero beta and decay, they change neither the state nor the other outputs.
    query, key, value, decay, beta = (
        _to_chunks(x[:num_real_tokens], token_chunks, token_positions, num_chunks, chunk_size)
        for x in (query, key, value, decay, beta)
    )

    # First phase: compute the intra-chunk quantities of all chunks at once (see the docstring). The large
    # intermediate tensors are updated in place, or created in helpers that free them when they return.
    group_size = num_v_heads // num_k_heads
    grouped_shape = (num_chunks, num_k_heads, group_size, chunk_size)
    cum_decay = decay.cumsum(dim=-1)
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device).triu(1)
    pairwise_decay = cum_decay[..., :, None] - cum_decay[..., None, :]
    pairwise_decay = pairwise_decay.masked_fill_(strictly_upper_mask, float("-inf")).exp_()
    # Rebinding `value` to the new values frees the old ones
    value, k_cumdecay = _apply_ut_inverses(key, value, beta, cum_decay, pairwise_decay)
    pairwise_decay.view(*grouped_shape, chunk_size).mul_((query @ key.transpose(-1, -2))[:, :, None])
    intra_chunk_attn = pairwise_decay
    # Apply the decay once rather than in each step of the scan. This also gives one query and key per value head.
    query = (query[:, :, None] * cum_decay.exp().view(*grouped_shape, 1)).view_as(k_cumdecay)
    key = (key[:, :, None] * (cum_decay[..., -1:] - cum_decay).exp().view(*grouped_shape, 1)).view_as(k_cumdecay)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # Put the initial states in the order of the scan. The sequences with no tokens are sorted last and go through no
    # step, so their states do not change.
    states_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    states = initial_state[seq_order].float() if initial_state is not None else query.new_zeros(states_shape)

    # Second phase: the scan. The batched matmuls run over (sequence, head) pairs. The new values are corrected in
    # place, and the intra-chunk part of the output, which only depends on them, is added after the scan.
    core_attn_out = value.new_empty(num_chunks, num_v_heads, chunk_size, v_head_dim)
    # The inputs of each step are split before the scan, which saves host time when there are many steps
    step_sizes = (num_active * num_v_heads).tolist()
    all_states = states.view(-1, k_head_dim, v_head_dim)
    steps = zip(
        core_attn_out.view(-1, chunk_size, v_head_dim).split(step_sizes),
        query.view(-1, chunk_size, k_head_dim).split(step_sizes),
        k_cumdecay.view(-1, chunk_size, k_head_dim).split(step_sizes),
        value.view(-1, chunk_size, v_head_dim).split(step_sizes),
        chunk_decay.view(-1, 1, 1).split(step_sizes),
        key.view(-1, chunk_size, k_head_dim).transpose(1, 2).split(step_sizes),
    )
    for output, step_query, step_k_cumdecay, v_new, step_decay, step_key_t in steps:
        state = all_states[: output.shape[0]]
        torch.bmm(step_query, state, out=output)
        v_new.baddbmm_(step_k_cumdecay, state, alpha=-1)
        state.mul_(step_decay)
        state.baddbmm_(step_key_t, v_new)
    core_attn_out.view(-1, chunk_size, v_head_dim).baddbmm_(
        intra_chunk_attn.view(-1, chunk_size, chunk_size), value.view(-1, chunk_size, v_head_dim)
    )

    # Read the output of each token in its chunk. The padding tokens get zeros.
    output = torch.zeros(num_tokens, num_v_heads, v_head_dim, dtype=dtype, device=device)
    output[:num_real_tokens] = core_attn_out[token_chunks, :, token_positions]
    # Put the final states back in the order of the sequences
    return output[None], states[seq_ranks] if output_final_state else None


@use_kernel_func_from_hub_with_fallback("fused_recurrent_gated_delta_rule", "fla")
def gated_delta_rule_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gated delta rule over sequences of only one token, with one recurrent state per sequence. Each sequence goes
    through one step of `torch_recurrent_gated_delta_rule`. When the inputs are on a device that
    `flash-linear-attention` supports and the package is installed, its `fused_recurrent_gated_delta_rule` is called
    instead, with the same arguments. Their positions differ, so the arguments after `value` must be passed by name.

    Args:
        query: Queries of shape [num_sequences, 1, num_k_heads, k_head_dim], one token per sequence.
        key: Keys of shape [num_sequences, 1, num_k_heads, k_head_dim].
        value: Values of shape [num_sequences, 1, num_v_heads, v_head_dim].
        g: Decay (in log space) of shape [num_sequences, 1, num_v_heads].
        beta: Beta of shape [num_sequences, 1, num_v_heads].
        initial_state: The state each sequence starts from, of shape [num_sequences, num_v_heads, k_head_dim,
            v_head_dim]. `None` to start from zeroed states.
        output_final_state: Whether to return the state of each sequence after its token.
        use_qk_l2norm_in_kernel: Whether to l2-normalize the queries and keys. Only `True` is supported.

    Returns:
        The output of shape [num_sequences, 1, num_v_heads, v_head_dim], in the dtype of `query`, and the final states
        in fp32 if `output_final_state` is set, else `None`.
    """
    if not use_qk_l2norm_in_kernel:
        raise ValueError("The packed-sequence gated delta rule only supports `use_qk_l2norm_in_kernel=True`.")
    # Drop the sequence dimension, which holds one token
    query, key, value, g, beta = (x[:, 0] for x in (query, key, value, g, beta))
    num_sequences, num_v_heads, v_head_dim = value.shape
    _, num_k_heads, k_head_dim = key.shape
    dtype = query.dtype

    # Stack the queries and keys and repeat them, one per value head: the cast to fp32 writes the repeated tensor.
    # Small batches are bound by the number of kernels, so the value and beta are cast by the operations that use them.
    query_key = torch.stack([query, key], dim=2)[:, :, None]  # [num_sequences, num_k_heads, 1, 2, k_head_dim]
    query_key = query_key.expand(-1, -1, num_v_heads // num_k_heads, -1, -1).float()
    query_key = _normalize_queries_and_keys(query_key.reshape(num_sequences, num_v_heads, 2, k_head_dim))
    query, key = query_key.unbind(dim=-2)

    # Decay the initial states into a new fp32 tensor, which leaves them unchanged. The decay is in fp32, so the product
    # is too, without casting the states first.
    states_shape = (num_sequences, num_v_heads, k_head_dim, v_head_dim)
    decay = g.float().exp()[..., None, None]
    states = initial_state * decay if initial_state is not None else query_key.new_zeros(states_shape)

    # The new state is decayed state + key ⊗ delta, where delta corrects the value that the decayed state predicts for
    # the key. The prediction and the output are read from the decayed state, with the query and key at once.
    state_read = query_key @ states  # [num_sequences, num_v_heads, 2, v_head_dim]
    delta = torch.sub(value, state_read[..., 1, :]).mul_(beta[..., None])
    output = torch.addcmul(state_read[..., 0, :], (query * key).sum(dim=-1, keepdim=True), delta)

    if output_final_state:
        states.view(-1, k_head_dim, v_head_dim).baddbmm_(key.reshape(-1, k_head_dim, 1), delta.view(-1, 1, v_head_dim))
    return output[:, None].to(dtype), states if output_final_state else None


def supports_packed_inference_gated_delta_rule(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `gated_delta_rule_forward`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is
    re-routed to `packed_gated_delta_rule_forward`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_gated_delta_rule_forward)(func)
