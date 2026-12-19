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
from types import ModuleType

import torch
from torch import nn

from ...generation.continuous_batching import PagedAttentionCache
from ...generation.continuous_batching.compile_regions import _CacheHandle
from ...utils import is_torchdynamo_exporting, logging
from ..hub_kernels import lazy_load_kernel
from .utils import P, R, get_initial_states, supports_packed_inference, write_states


logger = logging.get_logger(__name__)

# The `fla` kernel, loaded once from the Hub by `_load_fla_kernel`. Loading is tried once and not retried afterwards.
_FLA_KERNEL: ModuleType | None = None
_FLA_KERNEL_LOAD_TRIED = False


@torch._dynamo.allow_in_graph
def _load_fla_kernel() -> None:
    """Loads the `fla` kernel once into the `_FLA_KERNEL` module global. If it does not load, or lacks one of the gated
    delta rule functions, `_FLA_KERNEL` stays None and the PyTorch functions of this file are used instead.

    Like other hub kernel loaders, this is marked `@allow_in_graph`, so that torch.compile treats the hub download as a
    single opaque node instead of tracing into it. Such a node must return None.
    """
    global _FLA_KERNEL, _FLA_KERNEL_LOAD_TRIED
    if _FLA_KERNEL_LOAD_TRIED:
        return
    _FLA_KERNEL_LOAD_TRIED = True

    kernel = lazy_load_kernel("fla")
    if kernel is None:
        logger.warning_once(
            "Failed to load the `fla` kernel: the PyTorch implementation of the gated delta rule will be used instead,"
            " which is slower."
        )
        return
    required_functions = ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")
    missing_functions = [name for name in required_functions if not hasattr(kernel, name)]
    if missing_functions:
        logger.warning_once(
            f"The `fla` kernel loaded, but lacks {missing_functions}: the PyTorch implementation of the gated delta "
            "rule will be used instead, which is slower."
        )
        return
    _FLA_KERNEL = kernel


def load_fla_kernel(device: torch.device) -> ModuleType | None:
    """Returns the `fla` kernel, loaded at the first call, or None if it does not support `device` or did not load.
    Like other hub kernels, it is used under torch.compile, but not under torch.export."""
    if device.type not in ("cuda", "xpu") or is_torchdynamo_exporting():
        return None
    _load_fla_kernel()
    return _FLA_KERNEL


def packed_gated_delta_rule_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: PagedAttentionCache | _CacheHandle | None,
    layer_idx: int,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Packed-sequence version of `gated_delta_rule_forward`. The sequences are packed as a batch of one, of shape
    [1, num_tokens, num_heads, head_dim]. For caching, this function accepts either no cache, or a PagedAttentionCache
    with cache indices. The regular Cache is not supported because it does not plan for packed sequences. Without a
    cache, every sequence starts from a zeroed initial state and its next state is discarded.
    """
    # In a compile region of continuous batching, the rule is computed by an op, which reads and writes the cache
    if isinstance(cache, _CacheHandle):
        return cache.gated_delta_rule(query, key, value, g, beta, kwargs)
    recurrent_state = (
        cache.get_recurrent_state(layer_idx, state_idx=state_idx, kwargs=kwargs) if cache is not None else None
    )
    cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
    if cu_seq_lens_q is None:
        raise ValueError("`cu_seq_lens_q` is required for the packed-sequence gated delta rule.")
    # For CB, the read and write indices are selected when `get_recurrent_state` is called, so they must be read after
    return packed_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        recurrent_state,
        cu_seq_lens_q,
        kwargs.get("cu_seq_lens_q_cpu"),
        kwargs.get("max_length_q", 0),
        kwargs.get("read_index"),
        kwargs.get("write_index"),
    )


def packed_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor | None,
    cu_seq_lens_q: torch.Tensor,
    cu_seq_lens_q_cpu: torch.Tensor | None,
    max_length_q: int,
    read_index: torch.Tensor | None,
    write_index: torch.Tensor | None,
) -> torch.Tensor:
    """Same as `packed_gated_delta_rule_forward`, with the recurrent states of the layer instead of the cache: a tensor
    of shape [cache_size, num_v_heads, k_head_dim, v_head_dim], updated in place, or `None` for no cache."""
    _, num_tokens, num_v_heads, v_head_dim = value.shape
    k_head_dim = key.shape[-1]

    update_cache = recurrent_state is not None and write_index is not None
    # Use the `fla` kernels if they load, otherwise the PyTorch functions of this file
    fla_kernel = load_fla_kernel(query.device)

    # If some prompts have more than one token, use the varlen path. It is not graphable.
    if max_length_q != 1:
        # Since the varlen path is not graphable, we can remove the padding sequences here
        cu_seq_lens_q_cpu = cu_seq_lens_q_cpu if cu_seq_lens_q_cpu is not None else cu_seq_lens_q.cpu()
        num_real_sequences = int((cu_seq_lens_q_cpu[:-1] < cu_seq_lens_q_cpu[-1]).sum())
        padding_detected = num_real_sequences < cu_seq_lens_q_cpu.shape[0] - 1
        if padding_detected:
            cu_seq_lens_q = cu_seq_lens_q[: num_real_sequences + 1]
            cu_seq_lens_q_cpu = cu_seq_lens_q_cpu[: num_real_sequences + 1]
            read_index = read_index[:num_real_sequences] if read_index is not None else None
            write_index = write_index[:num_real_sequences] if write_index is not None else None

        initial_states_shape = (num_real_sequences, num_v_heads, k_head_dim, v_head_dim)
        initial_state = get_initial_states(query, recurrent_state, initial_states_shape, read_index)

        varlen_function = gated_delta_rule_varlen if fla_kernel is None else fla_kernel.chunk_gated_delta_rule
        out, final_state = varlen_function(
            query,
            key,
            value,
            g=g,
            beta=beta,
            cu_seqlens=cu_seq_lens_q,
            cu_seqlens_cpu=cu_seq_lens_q_cpu,
            initial_state=initial_state,
            output_final_state=update_cache,
            use_qk_l2norm_in_kernel=True,  # used by the kernel, needed for parity
        )

    # Otherwise, use the decode path, which takes each token as a sequence of its own and is graphable
    else:
        initial_states_shape = (num_tokens, num_v_heads, k_head_dim, v_head_dim)
        initial_state = get_initial_states(query, recurrent_state, initial_states_shape, read_index)

        decode_function = (
            gated_delta_rule_decode if fla_kernel is None else fla_kernel.fused_recurrent_gated_delta_rule
        )
        out, final_state = decode_function(
            query.transpose(0, 1),
            key.transpose(0, 1),
            value.transpose(0, 1),
            g=g.transpose(0, 1),
            beta=beta.transpose(0, 1),
            initial_state=initial_state,
            output_final_state=update_cache,
            use_qk_l2norm_in_kernel=True,  # used by the kernel, needed for parity
        )
        out = out.transpose(0, 1)

    # If there is a cache and a write index, the final states were computed: write them back into the cache
    if update_cache:
        if final_state is None:
            raise ValueError("final_state was not returned by the GDN torch function or the kernel.")
        write_states(recurrent_state, write_index, final_state)  # type: ignore[arg-type]
    return out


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
    [num_chunks, num_v_heads, chunk_size, chunk_size].
    This is a standalone helper so that the (big) systems it creates are freed as soon as they are solved.
    """
    num_chunks, num_k_heads, chunk_size, _ = key.shape
    # Each key head serves a group of value heads, so its key products are computed once and broadcast to the group
    grouped_shape = (num_chunks, num_k_heads, -1, chunk_size, chunk_size)
    ut_system = (key @ key.transpose(-1, -2))[:, :, None] * pairwise_decay.view(grouped_shape)
    # Scaling row i by beta_i gives the system of `torch_chunk_gated_delta_rule`, which is built from k_beta @ key^T
    ut_system = ut_system.view_as(pairwise_decay).mul_(beta[..., :, None])
    # Solving against diag(beta), in place, gives the inverse with its columns already scaled by beta
    ut_inverse = torch.diag_embed(beta)
    torch.linalg.solve_triangular(ut_system, ut_inverse, upper=False, unitriangular=True, out=ut_inverse)
    return ut_inverse


def _apply_ut_inverses(
    key: torch.Tensor, value: torch.Tensor, beta: torch.Tensor, cum_decay: torch.Tensor, pairwise_decay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies the inverse of the UT system of each chunk to the values scaled by beta, and to the keys scaled by beta
    and the decay. Returns the new values and the decayed keys, both with one head per value head.
    This is a standalone helper so that the (big) inverses it creates are freed as soon as they are applied.
    """
    num_chunks, num_k_heads, chunk_size, k_head_dim = key.shape
    ut_inverse = _invert_ut_systems(key, beta, pairwise_decay)
    new_values = ut_inverse @ value
    # The decayed keys need the keys scaled by beta and the decay. Scaling the columns of the inverse by the decay as
    # well, in place, leaves the keys as they are, so that a group of value heads can share them.
    ut_inverse = ut_inverse.mul_(cum_decay.exp()[..., None, :])
    # The inverses of a group of value heads are stacked along their rows, to be applied to their shared keys at once
    stacked_inverses = ut_inverse.view(num_chunks, num_k_heads, -1, chunk_size)
    k_cumdecay = (stacked_inverses @ key).view(num_chunks, -1, chunk_size, k_head_dim)
    return new_values, k_cumdecay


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
    """Gated delta rule over packed sequences, with one recurrent state per sequence. When the `fla` kernels load from
    the Hub, `packed_gated_delta_rule_forward` calls their `chunk_gated_delta_rule` instead of this function. The order
    of their arguments differs, so the arguments after `value` must be passed by name.

    It works like `torch_chunk_gated_delta_rule`, except that each sequence is split in its own chunks. Hence, it's a
    bit more complex than `torch_chunk_gated_delta_rule`: to understand GDN, that function is a better starting point.

    This function works in two phases: the first phase computes what only depends on the tokens inside each chunk, for
    all chunks at once. Then the scan goes through the sequences together: at step i, it updates the state of each
    sequence that has more than i chunks with its i-th chunk. So that the chunks of a step are next to each other, the
    sequences are sorted by decreasing length and their chunks are laid out step after step. For instance, sequences A,
    B and C with 3, 1 and 2 chunks are laid out as A0 C0 B0, A1 C1, A2. The number of chunks in each step is read on
    the host, so this function cannot be captured in a CUDA graph, like its kernel counterpart.

    This function ignores padding tokens, but since the output is the same size as the input, the result for these
    tokens is undefined (zero here, garbage for the kernel counterpart).

    Args:
        query: Packed queries of shape [1, num_tokens, num_k_heads, k_head_dim].
        key: Packed keys of shape [1, num_tokens, num_k_heads, k_head_dim].
        value: Packed values of shape [1, num_tokens, num_v_heads, v_head_dim].
        g: Decay (in log space) of shape [1, num_tokens, num_v_heads].
        beta: Beta of shape [1, num_tokens, num_v_heads].
        cu_seqlens: Cumulative sequence lengths, of shape [batch_size + 1].
        cu_seqlens_cpu: A copy of `cu_seqlens` on the CPU.
        chunk_size: Size of the chunks along the sequence dimension.
        initial_state: The state each sequence starts from, of shape [batch_size, num_v_heads, k_head_dim, v_head_dim].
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

    # All compute is done in fp32, as in the kernel or the non-packed function
    query, key, value, decay, beta = (x.float() for x in (query, key, value, g, beta))
    # Queries and keys are l2-normalized, and the queries are also scaled by k_head_dim**-0.5
    query = nn.functional.rms_norm(query, (k_head_dim,), eps=1e-6 / k_head_dim).mul_(k_head_dim**-1)
    key = nn.functional.rms_norm(key, (k_head_dim,), eps=1e-6 / k_head_dim).mul_(k_head_dim**-0.5)

    # On the host, count the chunks of each sequence, and the sequences in each step of the scan (see the docstring)
    num_real_tokens = int(cu_seqlens_cpu[-1])
    num_chunks_per_seq_cpu = (cu_seqlens_cpu.diff() + chunk_size - 1) // chunk_size
    num_steps = int(num_chunks_per_seq_cpu.max())
    num_seqs_per_step = (num_chunks_per_seq_cpu > torch.arange(num_steps)[:, None]).sum(dim=1)
    num_chunks = int(num_seqs_per_step.sum())

    # On the device, sort the sequences by decreasing length: from here on, sequence i is the i-th longest. The
    # sequences in step i are then the first num_seqs_per_step[i] ones, so each step works on a slice of the chunks.
    # TODO: this could be guaranteed at scheduling time
    seq_lengths = cu_seqlens.diff()
    seq_order = torch.argsort(seq_lengths, descending=True)
    seq_lengths, packed_starts = seq_lengths[seq_order], cu_seqlens[seq_order]

    # Step i starts after min(i, number of chunks) chunks of each sequence
    num_chunks_per_seq = (seq_lengths + chunk_size - 1) // chunk_size
    step_ids = torch.arange(num_steps, device=device)[:, None]
    first_chunk_per_step = torch.minimum(step_ids, num_chunks_per_seq).sum(dim=1)

    # List the tokens one sequence after the other, in that order. The token at position p of sequence i goes to
    # position (p % chunk_size) of the i-th chunk of step (p // chunk_size).
    token_seqs = torch.repeat_interleave(
        torch.arange(batch_size, device=device), seq_lengths, output_size=num_real_tokens
    )
    sorted_starts = seq_lengths.cumsum(dim=0) - seq_lengths
    positions = torch.arange(num_real_tokens, device=device) - sorted_starts[token_seqs]
    token_ids = packed_starts[token_seqs] + positions  # where each token is in the packed inputs
    token_chunks = first_chunk_per_step[positions // chunk_size] + token_seqs
    token_positions = positions % chunk_size

    # Write the tokens in chunks, without the padding tokens. Positions past the end of their sequence stay zeros: with
    # a zero beta and decay, they change neither the state nor the other outputs.
    query, key, value, decay, beta = (
        _to_chunks(x[token_ids], token_chunks, token_positions, num_chunks, chunk_size)
        for x in (query, key, value, decay, beta)
    )

    # First phase: compute the intra-chunk quantities of all chunks at once.
    cum_decay = decay.cumsum(dim=-1)
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device).triu(1)
    # pairwise_decay[..., i, j] is the decay from position j to position i of a chunk, and zero when j comes after i
    pairwise_decay = cum_decay[..., :, None] - cum_decay[..., None, :]
    pairwise_decay = pairwise_decay.masked_fill_(strictly_upper_mask, float("-inf")).exp_()
    value, k_cumdecay = _apply_ut_inverses(key, value, beta, cum_decay, pairwise_decay)

    # Each query/key head serves a group of value heads. Viewing the tensors that have one entry per value head as
    # [num_chunks, num_k_heads, group_size, ...] lets the queries and keys broadcast to their group.
    grouped_shape = (num_chunks, num_k_heads, num_v_heads // num_k_heads, chunk_size)
    # Multiplying the pairwise decays by the query-key products, in place, gives the attention inside each chunk
    intra_chunk_attn = pairwise_decay.view(*grouped_shape, chunk_size)
    intra_chunk_attn.mul_((query @ key.transpose(-1, -2))[:, :, None])
    # Apply the decay once rather than in each step of the scan. This also gives one query and key per value head.
    decay_from_chunk_start = cum_decay.exp().view(*grouped_shape, 1)
    decay_to_chunk_end = (cum_decay[..., -1:] - cum_decay).exp().view(*grouped_shape, 1)
    query = (query[:, :, None] * decay_from_chunk_start).view_as(k_cumdecay)
    key = (key[:, :, None] * decay_to_chunk_end).view_as(k_cumdecay)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # Sort the initial states like the sequences. The sequences with no tokens are sorted last and go through no step,
    # so their states do not change.
    states_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    states = initial_state[seq_order].float() if initial_state is not None else query.new_zeros(states_shape)

    # Second phase: the scan, with in-place batched matmuls that run over (sequence, head) pairs
    core_attn_out = value.new_empty(num_chunks, num_v_heads, chunk_size, v_head_dim)
    # Each step works on a slice of the chunks, viewed as one matrix per (chunk, head) pair. The slices are cut before
    # the scan, which saves host time when there are many steps.
    step_sizes = (num_seqs_per_step * num_v_heads).tolist()
    all_states = states.view(-1, k_head_dim, v_head_dim)
    step_slices = zip(
        core_attn_out.view(-1, chunk_size, v_head_dim).split(step_sizes),
        query.view(-1, chunk_size, k_head_dim).split(step_sizes),
        k_cumdecay.view(-1, chunk_size, k_head_dim).split(step_sizes),
        value.view(-1, chunk_size, v_head_dim).split(step_sizes),
        chunk_decay.view(-1, 1, 1).split(step_sizes),
        key.view(-1, chunk_size, k_head_dim).transpose(1, 2).split(step_sizes),
    )
    for step_output, step_query, step_k_cumdecay, v_new, step_decay, step_key_t in step_slices:
        state = all_states[: step_output.shape[0]]  # the first states, which belong to this step's sequences
        # inter_chunk_attn = query @ state, and v_new = new_values - k_cumdecay @ state
        torch.bmm(step_query, state, out=step_output)
        v_new.baddbmm_(step_k_cumdecay, state, alpha=-1)
        # state = state * chunk_decay + key^T @ v_new
        state.mul_(step_decay)
        state.baddbmm_(step_key_t, v_new)
    # core_attn_out = inter_chunk_attn + intra_chunk_attn @ v_new. This part is added after the scan, because it only
    # needs the corrected values, which are now in `value`.
    core_attn_out.view(-1, chunk_size, v_head_dim).baddbmm_(
        intra_chunk_attn.view(-1, chunk_size, chunk_size), value.view(-1, chunk_size, v_head_dim)
    )

    # Read the output of each token in its chunk. The padding tokens get zeros.
    output = torch.zeros(num_tokens, num_v_heads, v_head_dim, dtype=dtype, device=device)
    output[token_ids] = core_attn_out[token_chunks, :, token_positions].to(dtype)

    if output_final_state:
        # Put the final states back in the order of the sequences
        final_states = torch.empty_like(states)
        final_states[seq_order] = states
    else:
        final_states = None

    return output[None], final_states


def gated_delta_rule_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gated delta rule over sequences of only one token, with one recurrent state per sequence. When the `fla` kernels
    load from the Hub, `packed_gated_delta_rule_forward` calls their `fused_recurrent_gated_delta_rule` instead of this
    function. The order of their arguments differs, so the arguments after `value` must be passed by name.

    Args:
        query: Queries of shape [num_sequences, 1, num_k_heads, k_head_dim], one token per sequence.
        key: Keys of shape [num_sequences, 1, num_k_heads, k_head_dim].
        value: Values of shape [num_sequences, 1, num_v_heads, v_head_dim].
        g: Decay (in log space) of shape [num_sequences, 1, num_v_heads].
        beta: Beta of shape [num_sequences, 1, num_v_heads].
        initial_state: The state each sequence starts from, of shape [num_sequences, num_v_heads, k_head_dim,
            v_head_dim]. `None` to start from zeroed states.
        output_final_state: Whether to return the state of each sequence after its token.

    Returns:
        The output of shape [num_sequences, 1, num_v_heads, v_head_dim], in the dtype of `query`, and the final states
        in fp32 if `output_final_state` is set, else `None`.
    """
    # Drop the sequence dimension, which holds one token
    query, key, value, g, beta = (x[:, 0] for x in (query, key, value, g, beta))

    num_sequences, num_v_heads, v_head_dim = value.shape
    _, num_k_heads, k_head_dim = key.shape
    dtype = query.dtype

    # Stack the queries and keys and repeat them, one per value head
    query_key = torch.stack([query, key], dim=2)[:, :, None]  # [num_sequences, num_k_heads, 1, 2, k_head_dim]
    query_key = query_key.expand(-1, -1, num_v_heads // num_k_heads, -1, -1).float()
    query_key = query_key.reshape(num_sequences, num_v_heads, 2, k_head_dim)

    # Queries and keys are l2-normalized, and the queries are also scaled by k_head_dim**-0.5
    query_key = nn.functional.rms_norm(query_key, (k_head_dim,), eps=1e-6 / k_head_dim).mul_(k_head_dim**-0.5)
    query_key[..., 0, :].mul_(k_head_dim**-0.5)
    query, key = query_key.unbind(dim=-2)

    # Decay the initial states into a new fp32 tensor, which leaves them unchanged.
    states_shape = (num_sequences, num_v_heads, k_head_dim, v_head_dim)
    decay = g.float().exp()[..., None, None]
    states = initial_state * decay if initial_state is not None else query_key.new_zeros(states_shape)

    # The new state is decayed state + key * delta, where delta corrects the value that the decayed state predicts for
    # the key. The prediction and the output are read from the decayed state, with the query and key at once.
    state_read = query_key @ states  # [num_sequences, num_v_heads, 2, v_head_dim]
    delta = torch.sub(value, state_read[..., 1, :]).mul_(beta[..., None])
    output = torch.addcmul(state_read[..., 0, :], (query * key).sum(dim=-1, keepdim=True), delta)
    output = output[:, None].to(dtype)

    if output_final_state:
        # Updates the states in place, without reshaping, because they are already in the correct shape
        states.view(-1, k_head_dim, v_head_dim).baddbmm_(key.reshape(-1, k_head_dim, 1), delta.view(-1, 1, v_head_dim))
    else:
        states = None

    return output, states


def supports_packed_inference_gated_delta_rule(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `gated_delta_rule_forward`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is
    re-routed to `packed_gated_delta_rule_forward`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_gated_delta_rule_forward)(func)
