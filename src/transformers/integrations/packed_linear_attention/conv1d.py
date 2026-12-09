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
"""Packed-sequence version of the depthwise causal conv1d used in linear attention models."""

import torch
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import Cache
from ...generation.continuous_batching import PagedAttentionCache


def packed_causal_conv1d_forward(
    conv1d: nn.Conv1d,
    hidden_states: torch.Tensor,
    cache: Cache | PagedAttentionCache | None,
    layer_idx: int,
    activation: str | None = None,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Packed-sequence version of `causal_conv1d_forward`, with the same signature. The sequences are packed as a batch
    of one, of shape [1, conv_dim, num_tokens]. For caching, this function accepts either no cache, or a
    PagedAttentionCache with cache indices. The regular Cache is not supported because it does not plan for packed
    sequences. Without read and write indices, every sequence starts from a blank state and its next state is discarded.
    """
    cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
    if cu_seq_lens_q is None:
        raise ValueError("`cu_seq_lens_q` is required for packed-sequence convolution.")
    conv_state = cache.get_conv_state(layer_idx, state_idx=state_idx, kwargs=kwargs) if cache is not None else None

    # If some prompts have more than one token, use the varlen path. On CUDA, it runs compiled on its own: the varlen
    # steps of linear attention models are usually not compiled (their chunked kernels read the sequence lengths on the
    # host), and eager, this conv is a dozen full-size kernels (2.8 ms vs 0.9 ms a layer for 8,192 tokens on an H100)
    if kwargs.get("max_length_q", 0) != 1:
        varlen_conv = compiled_conv1d_and_update_varlen if hidden_states.is_cuda else conv1d_and_update_varlen
        # [scratch] On CUDA with a paged cache, two Triton kernels convolve and update the states in place
        if hidden_states.is_cuda and conv_state is not None and kwargs.get("read_index") is not None:
            from ._triton_conv_varlen import conv1d_varlen_inplace

            varlen_conv = conv1d_varlen_inplace
        out = varlen_conv(
            hidden_states[0],
            conv1d.weight.squeeze(1),
            conv1d.bias,
            conv_state,
            cu_seq_lens_q,
            read_index=kwargs.get("read_index"),
            write_index=kwargs.get("write_index"),
            activation=activation,
        )
    # Otherwise, use the decode path
    else:
        out = conv1d_and_update_decode(
            hidden_states[0],
            conv1d.weight.squeeze(1),
            conv1d.bias,
            conv_state,
            read_index=kwargs.get("read_index"),
            write_index=kwargs.get("write_index"),
            activation=activation,
        )
    return out[None]


# TODO: add `kernels` mapping
def conv1d_and_update_varlen(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    cu_seq_lens_q: torch.Tensor,
    read_index: torch.Tensor | None,
    write_index: torch.Tensor | None,
    activation: str | None = None,
) -> torch.Tensor:
    """Depthwise causal conv1d over packed sequences, with per-sequence conv states that are updated in place.

    Args:
        hidden_states: Packed inputs of shape [conv_dim, num_tokens]. Tokens past `cu_seq_lens_q[-1]` are padding.
        weight: Conv weight of shape [conv_dim, conv_kernel_size].
        bias: Optional conv bias of shape [conv_dim].
        conv_state: Cache of shape [cache_size, conv_dim, state_len], updated in place. Since the conv only sees
            conv_kernel_size at a time, state_len = conv_kernel_size - 1. To avoid copies, this is expected to be the
            transpose of a [cache_size, state_len, conv_dim] tensor (channels-last). `None` for no cache: every sequence
            starts from a blank state and its next state is discarded.
        cu_seq_lens_q: Cumulative sequence lengths, shape [batch_size + 1].
        read_index: Index of the cached state each sequence starts from, shape [batch_size]. A sequence with no past
            reads a zero-filled state. Only used with a `conv_state`. If no read index is passed, we assume the conv
            states have already been read, so neither this nor write index will be used.
        write_index: Index at which the next state of each sequence is written, shape [batch_size]. Only used with
            a `conv_state`.
        activation: Name of the activation applied to the output or `None` for no activation.

    Returns:
        The output of shape [conv_dim, num_tokens], in the dtype of `hidden_states`.
    """
    conv_dim, num_tokens = hidden_states.shape
    conv_kernel_size = weight.shape[-1]
    state_len = conv_kernel_size - 1
    batch_size = cu_seq_lens_q.shape[0] - 1
    cu_seq_lens_q = cu_seq_lens_q.long()

    dtype, device = hidden_states.dtype, hidden_states.device

    # Check the inputs are coherent: if an index is passed, both must not be None and conv_state must not be None
    use_indices = read_index is not None or write_index is not None
    if use_indices:
        not_nones = (read_index is not None, write_index is not None, conv_state is not None)
        if not all(not_nones):
            raise ValueError(f"A read or write index was passed, so these should all be True: {not_nones = }")

    # Use the conv states channels-last: [..., state_len, conv_dim]
    conv_state = conv_state.transpose(1, 2) if conv_state is not None else None

    # If there are no conv states, start from blank ones
    if conv_state is None:
        old_states = hidden_states.new_zeros(batch_size, state_len, conv_dim)
    # If there are conv states and read and write indices, gather the old states
    elif read_index is not None and write_index is not None:
        read_index, write_index = read_index.long(), write_index.long()
        old_states = conv_state[read_index]  # [batch_size, state_len, conv_dim]
    # Otherwise, assume the states have already been gathered
    else:
        old_states = conv_state

    # Use token-major tensors, and fp32 weights (which means the conv will be accumulated in fp32).
    hidden_states = hidden_states.t()  # [num_tokens, conv_dim]
    weight = weight.t().float()  # [conv_kernel_size, conv_dim]
    bias = bias.float() if bias is not None else None

    # Convolve the whole packed stream as if it were one sequence. The output is right for tokens that have at least
    # state_len tokens in their sequence before them. The output has an extra sink row, where discarded rows go.
    sink_row = num_tokens
    output_with_sink = torch.empty((num_tokens + 1, conv_dim), dtype=torch.float32, device=device)
    output = output_with_sink[:num_tokens]

    # Initialize the output with the last (token * weight) product, plus bias if there is one
    if bias is not None:
        torch.addcmul(bias, hidden_states, weight[-1], out=output)
    else:
        torch.mul(hidden_states, weight[-1], out=output)
    # Add the remaining (token * weight) products one by one, from right to left
    for i in range(1, conv_kernel_size):
        output[i:].addcmul_(hidden_states[:-i], weight[-(i + 1)])

    # For the tokens with the wrong outputs (i.e. those with less than state_len tokens in their sequence before them),
    # recompute the output. For these tokens, the output depends on the old state, so we form a concatened tensor of
    # (old state ++ first state_len tokens) with shape [batch_size, 2 * state_len, conv_dim] to compute the output.
    seq_starts = cu_seq_lens_q[:-1, None]  # [batch_size, 1]
    seq_lens = cu_seq_lens_q[1:, None] - seq_starts  # [batch_size, 1]
    state_positions = torch.arange(state_len, device=device)  # [state_len]
    first_token_idx = (seq_starts + state_positions).clamp_(max=num_tokens - 1)  # [batch_size, state_len]
    window = torch.cat([old_states, hidden_states[first_token_idx].to(old_states.dtype)], dim=1)

    # Same as before, init the output with the last (token * weight), then add the rest one by one from right to left
    if bias is not None:
        first_tokens_outputs = torch.addcmul(bias, window[:, state_len:], weight[-1])
    else:
        first_tokens_outputs = window[:, state_len:] * weight[-1]
    for i in range(1, conv_kernel_size):
        first_tokens_outputs.addcmul_(window[:, state_len - i : -i], weight[-(i + 1)])

    # Sequences shorter than state_len send their wrong outputs to the sink row
    first_output_idx = torch.where(state_positions < seq_lens, first_token_idx, sink_row)
    output_with_sink.index_copy_(0, first_output_idx.flatten(), first_tokens_outputs.flatten(0, 1))

    # Apply the activation if needed
    output = ACT2FN[activation](output) if activation is not None else output

    # If there is a cache, write the new states: the last state_len inputs of (old state ++ new tokens)
    if conv_state is not None and write_index is not None:
        # Position of each new state row in its sequence, negative positions are in the old state. Both gathers clamp
        # their indices, the out-of-range rows are then discarded by the torch.where.
        new_state_positions = seq_lens - state_len + state_positions  # [batch_size, state_len]
        from_new_tokens = hidden_states[(seq_starts + new_state_positions).clamp_(min=0)]
        batch_idx = torch.arange(batch_size, device=device)[:, None]
        from_old_state = old_states[batch_idx, (state_len + new_state_positions).clamp_(max=state_len - 1)]
        is_new_token = (new_state_positions >= 0)[..., None]
        new_states = torch.where(is_new_token, from_new_tokens.to(old_states.dtype), from_old_state)
        conv_state.index_copy_(0, write_index, new_states.to(conv_state.dtype))

    return output.t().to(dtype)


compiled_conv1d_and_update_varlen = torch.compile(conv1d_and_update_varlen, dynamic=True)


# TODO: add `kernels` mapping
def conv1d_and_update_decode(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    read_index: torch.Tensor | None,
    write_index: torch.Tensor | None,
    activation: str | None = None,
) -> torch.Tensor:
    """Depthwise causal conv1d over packed sequences of only one token, with per-sequence conv states that are updated
    in place.

    Args:
        hidden_states: Inputs of shape [conv_dim, num_sequences], one token per sequence.
        weight: Conv weight of shape [conv_dim, conv_kernel_size].
        bias: Optional conv bias of shape [conv_dim].
        conv_state: Cache of shape [cache_size, conv_dim, state_len], updated in place. Since the conv only sees
            conv_kernel_size at a time, state_len = conv_kernel_size - 1. To avoid copies, this is expected to be the
            transpose of a [cache_size, state_len, conv_dim] tensor (channels-last). `None` for no cache: every sequence
            starts from a blank state and its next state is discarded.
        read_index: Index of the cached state each sequence starts from, shape [num_sequences]. A sequence with no
            past reads a zero-filled state. Only used with a `conv_state`. If no read index is passed, we assume the
            conv states have already been read, so neither this nor write index will be used.
        write_index: Index at which the next state of each sequence is written, shape [num_sequences]. Only used with
            a `conv_state`.
        activation: Name of the activation applied to the output or `None` for no activation.

    Returns:
        The output of shape [conv_dim, num_sequences], in the dtype of `hidden_states`.
    """
    conv_dim, num_sequences = hidden_states.shape
    state_len = weight.shape[-1] - 1

    # Check the inputs are coherent: if an index is passed, both must not be None and conv_state must not be None
    use_indices = read_index is not None or write_index is not None
    if use_indices:
        not_nones = (read_index is not None, write_index is not None, conv_state is not None)
        if not all(not_nones):
            raise ValueError(f"A read or write index was passed, so these should all be True: {not_nones = }")

    # [scratch] On CUDA, the states are read and written in place by one kernel
    if use_indices and hidden_states.is_cuda:
        from ._triton_decode import conv1d_decode_inplace

        return conv1d_decode_inplace(hidden_states, weight, bias, conv_state, read_index, write_index, activation)

    # If there are no conv states, start from blank ones. The states are channels-first, as the conv expects them:
    # [num_sequences, conv_dim, state_len]
    if conv_state is None:
        old_states = hidden_states.new_zeros(num_sequences, conv_dim, state_len)
    # If there are conv states and read and write indices, gather the old states
    elif read_index is not None and write_index is not None:
        read_index, write_index = read_index.long(), write_index.long()
        old_states = conv_state[read_index]
    # Otherwise, assume the states have already been gathered
    else:
        old_states = conv_state
    # Append the new token: [num_sequences, conv_dim, conv_kernel_size]
    all_states = torch.cat([old_states, hidden_states.t()[:, :, None].to(old_states.dtype)], dim=-1)

    # If needed, write the new states back to the cache
    if conv_state is not None and write_index is not None:
        conv_state.index_copy_(0, write_index, all_states[:, :, 1:])

    # Perform the convolution in the weight dtype (fp32 accumulation), then apply the activation if needed
    out = nn.functional.conv1d(all_states.to(weight.dtype), weight[:, None], bias, groups=conv_dim)[:, :, 0]
    out = ACT2FN[activation](out) if activation is not None else out

    return out.t().to(hidden_states.dtype)
