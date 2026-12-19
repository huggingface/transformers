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

from collections.abc import Callable

import torch
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import Cache
from ...generation.continuous_batching import PagedAttentionCache
from ...generation.continuous_batching.compile_regions import _CacheHandle
from .utils import (
    P,
    R,
    get_initial_states,
    insert_states_into_packed_sequence,
    supports_packed_inference,
    write_states,
)


def packed_causal_conv1d_forward(
    conv1d: nn.Conv1d,
    hidden_states: torch.Tensor,
    cache: Cache | PagedAttentionCache | _CacheHandle | None,
    layer_idx: int,
    activation: str | None = None,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Packed-sequence version of `causal_conv1d_forward`, with the same signature. The sequences are packed as a batch
    of one, of shape [1, conv_dim, num_tokens]. For caching, this function accepts either no cache, or a
    PagedAttentionCache with cache indices. The regular Cache is not supported because it does not plan for packed
    sequences. Without read and write indices, every sequence starts from a zeroed initial state and its next state is
    discarded.
    """
    # In a compile region of continuous batching, the conv is computed by an op, which reads and writes the cache
    if isinstance(cache, _CacheHandle):
        return cache.causal_conv1d(hidden_states, conv1d.weight, conv1d.bias, activation, kwargs)
    cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
    if cu_seq_lens_q is None:
        raise ValueError("`cu_seq_lens_q` is required for packed-sequence convolution.")
    # For CB, the read and write indices are selected when `get_conv_state` is called, so they must be read after
    conv_state = cache.get_conv_state(layer_idx, state_idx=state_idx, kwargs=kwargs) if cache is not None else None
    return packed_causal_conv1d(
        hidden_states,
        conv1d.weight,
        conv1d.bias,
        conv_state,
        activation,
        cu_seq_lens_q,
        kwargs.get("max_length_q", 0),
        kwargs.get("read_index"),
        kwargs.get("write_index"),
    )


def packed_causal_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    activation: str | None,
    cu_seq_lens_q: torch.Tensor,
    max_length_q: int,
    read_index: torch.Tensor | None,
    write_index: torch.Tensor | None,
) -> torch.Tensor:
    """Same as `packed_causal_conv1d_forward`, with the weight and bias of the conv instead of the conv module, and the
    conv states of the layer instead of the cache: a tensor of shape [cache_size, conv_dim, state_len], updated in
    place, or `None` for no cache."""
    # If some prompts have more than one token, use the varlen path
    if max_length_q != 1:
        out = conv1d_and_update_varlen(
            hidden_states[0],
            weight.squeeze(1),
            bias,
            conv_state,
            cu_seq_lens_q,
            read_index=read_index,
            write_index=write_index,
            activation=activation,
        )

    # Otherwise, use the decode path
    else:
        out = conv1d_and_update_decode(
            hidden_states[0],
            weight.squeeze(1),
            bias,
            conv_state,
            read_index=read_index,
            write_index=write_index,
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
        weight: Conv weight of shape [conv_dim, kernel_size].
        bias: Optional conv bias of shape [conv_dim].
        conv_state: Cache of shape [cache_size, conv_dim, state_len], updated in place. Since the conv only sees
            kernel_size tokens at a time, state_len = kernel_size - 1. `None` for no cache: every sequence
            starts from a zeroed initial state and its next state is discarded.
        cu_seq_lens_q: Cumulative sequence lengths, shape [batch_size + 1].
        read_index: Index of the cached state each sequence starts from, shape [batch_size]. A sequence with no past
            reads a zero-filled state. Only used with a `conv_state`. If no read index is passed, we assume the conv
            states have already been read.
        write_index: Index at which the next state of each sequence is written, shape [batch_size]. Only used with
            a `conv_state`.
        activation: Name of the activation applied to the output or `None` for no activation.

    Returns:
        The output of shape [conv_dim, num_tokens], in the dtype of `hidden_states`.
    """
    conv_dim = hidden_states.shape[0]
    kernel_size = weight.shape[-1]
    state_len = kernel_size - 1
    batch_size = cu_seq_lens_q.shape[0] - 1

    dtype, device = hidden_states.dtype, hidden_states.device

    # Retrieve the initial states to use
    old_states_shape = (batch_size, conv_dim, state_len)
    old_states = get_initial_states(hidden_states, conv_state, old_states_shape, read_index)

    # Insert the initial states before each sequence in a token-major packed stream, so that every token has a valid
    # convolution window: [num_rows, conv_dim]
    packed_states, token_idx, packed_cu_seq_lens = insert_states_into_packed_sequence(
        hidden_states.transpose(0, 1), old_states.transpose(1, 2), cu_seq_lens_q, state_len=state_len
    )

    # If there is a cache, write the new states: the last state_len rows of each sequence in the packed stream. They
    # are written in the layout of the cache, because otherwise torch.compile would copy the whole cache.
    if conv_state is not None and write_index is not None:
        state_positions = torch.arange(state_len, device=device)
        new_states = packed_states[packed_cu_seq_lens[1:, None] - state_len + state_positions]
        write_states(conv_state, write_index.long(), new_states.transpose(1, 2))

    # Convolve the whole packed stream in fp32. Row i of the output is the conv of the packed rows i to i + state_len.
    packed_states = packed_states.float()
    weight = weight.transpose(0, 1).float()  # [kernel_size, conv_dim]
    num_rows = packed_states.shape[0]

    # Initialize the output with the last (token * weight) product, plus bias if there is one
    if bias is not None:
        output = torch.addcmul(bias.float(), packed_states[state_len:], weight[-1])
    else:
        output = packed_states[state_len:] * weight[-1]

    # Add the remaining (token * weight) products one by one, from right to left
    for i in range(1, kernel_size):
        output.addcmul_(packed_states[state_len - i : num_rows - i], weight[-(i + 1)])

    # Only keep the outputs of the input tokens
    output = output[token_idx - state_len]
    # Apply the activation if needed
    output = ACT2FN[activation](output) if activation is not None else output

    return output.transpose(0, 1).to(dtype)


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
        weight: Conv weight of shape [conv_dim, kernel_size].
        bias: Optional conv bias of shape [conv_dim].
        conv_state: Cache of shape [cache_size, conv_dim, state_len], updated in place. Since the conv only sees
            kernel_size tokens at a time, state_len = kernel_size - 1. `None` for no cache: every sequence
            starts from a zeroed initial state and its next state is discarded.
        read_index: Index of the cached state each sequence starts from, shape [num_sequences]. A sequence with no
            past reads a zero-filled state. Only used with a `conv_state`. If no read index is passed, we assume the
            conv states have already been read.
        write_index: Index at which the next state of each sequence is written, shape [num_sequences]. Only used with
            a `conv_state`.
        activation: Name of the activation applied to the output or `None` for no activation.

    Returns:
        The output of shape [conv_dim, num_sequences], in the dtype of `hidden_states`.
    """
    conv_dim, num_sequences = hidden_states.shape
    state_len = weight.shape[-1] - 1

    # Retrieve the initial states to use
    old_states_shape = (num_sequences, conv_dim, state_len)
    old_states = get_initial_states(hidden_states, conv_state, old_states_shape, read_index)

    # Append the new token: [num_sequences, conv_dim, kernel_size]
    all_states = torch.cat([old_states, hidden_states.transpose(0, 1)[:, :, None].to(old_states.dtype)], dim=-1)

    # If needed, write the new states back to the cache
    if conv_state is not None and write_index is not None:
        write_states(conv_state, write_index.long(), all_states[:, :, 1:])

    # Perform the convolution in the weight dtype (fp32 accumulation), then apply the activation if needed
    out = nn.functional.conv1d(all_states.to(weight.dtype), weight[:, None], bias, groups=conv_dim)[:, :, 0]
    out = ACT2FN[activation](out) if activation is not None else out

    return out.transpose(0, 1).to(hidden_states.dtype)


def supports_packed_inference_conv1d(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `causal_conv1d_forward`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is re-routed
    to `packed_causal_conv1d_forward`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_causal_conv1d_forward)(func)
