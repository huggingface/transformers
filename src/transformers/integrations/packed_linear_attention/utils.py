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
"""Utils to write or use packed sequences version of linear attention functions."""

from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

import torch


# Type hint magic to pass the type hint through the decorator
P = ParamSpec("P")
R = TypeVar("R")


def supports_packed_inference(
    varlen_func: Callable[..., R], keyword: str = "cu_seq_lens_q"
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator to re-route an operation to a version that supports packed sequences for inference, if the `keyword`
    keyword argument is present in the kwargs. By default, the keyword is `cu_seq_lens_q`, which usually indicates
    packed sequences."""

    # To keep this function light, this does not check whether the cache is a PagedAttentionCache or a Cache, but a
    # Cache object will probably not work with whatever is behind this.
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            is_packed = kwargs.get(keyword) is not None
            is_eval = not torch.is_grad_enabled()
            return varlen_func(*args, **kwargs) if is_packed and is_eval else func(*args, **kwargs)

        return wrapper

    return decorator


def get_initial_states(
    hidden_states: torch.Tensor,
    initial_state: torch.Tensor | None,
    initial_state_shape: tuple[int, ...],
    read_index: torch.Tensor | None,
) -> torch.Tensor:
    """Returns the initial states to use for a state-based operation. It supports three use cases:

    1. There is an initial_state and a read_index: use the read index to retrieve a subset of the initial states and
        return it. Also checks that the shape of the retrieved initial states matches the expected shape.
    2. There are no initial states and no read index: return a new tensor with the same shape as the initial state
        with the same dtype and device as the hidden states.
    3. There is an initial state, but no read index: just return the initial state.
    """
    if read_index is not None:
        if initial_state is None:
            raise ValueError("An initial state is required when a read index is passed")
        # Gather the initial states using the read index and check the shape matches the expected one
        initial_states = initial_state[read_index]
        if initial_states.shape != initial_state_shape:
            raise ValueError(f"{initial_states.shape = } does not match the expected shape {initial_state_shape = }")
        return initial_states

    elif initial_state is None:
        return hidden_states.new_zeros(*initial_state_shape)

    else:
        return initial_state


@torch.compiler.disable  # like `PagedAttentionCache.update`, which writes the KV cache
def write_states(states: torch.Tensor, write_index: torch.Tensor, new_states: torch.Tensor) -> None:
    """Writes `new_states` into the `states` tensor, at the rows given by `write_index`. This runs outside of
    torch.compile because if `states` is a view into a larger tensor with a different dtype (as is the case in
    continuous batching) torch.compile will fail."""
    states.index_copy_(0, write_index, new_states.to(states.dtype))


def insert_states_into_packed_sequence(
    hidden_states: torch.Tensor,
    states: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    state_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inserts the states of each sequence before its tokens, in a stream of packed tokens.

    Args:
        hidden_states: Packed tokens of shape [num_tokens, ...]. Tokens past `cu_seq_lens[-1]` are padding: they end up
            after the last sequence.
        states: States of shape [batch_size, state_len, ...].
        cu_seq_lens: Cumulative sequence lengths, shape [batch_size + 1].
        state_len: Number of state rows inserted before each sequence.

    Returns:
        The packed stream of shape [num_tokens + batch_size * state_len, ...], the index of each token in it, and the
        cumulative sequence lengths in it, states included.
    """
    num_tokens = hidden_states.shape[0]
    batch_size = cu_seq_lens.shape[0] - 1
    device = hidden_states.device

    # Compute the cumulative sequence lengths after inserting the states
    packed_cu_seq_lens = cu_seq_lens.long() + torch.arange(batch_size + 1, device=device) * state_len
    state_positions = torch.arange(state_len, device=device)
    token_positions = torch.arange(num_tokens, device=device)

    # Compute the positions of the states and tokens in the packed stream. Each token is shifted by the states of the
    # sequences that start before it, its own included.
    state_idx = packed_cu_seq_lens[:-1, None] + state_positions
    token_idx = token_positions + torch.searchsorted(cu_seq_lens[:-1].long(), token_positions, right=True) * state_len

    # Gather the tokens in the packed stream, then insert the states in the rows left for them.
    packed_to_token = token_positions.new_zeros(num_tokens + batch_size * state_len)
    packed_to_token.index_copy_(0, token_idx, token_positions)

    packed_states = hidden_states[packed_to_token]  # gathering is much faster than scattering here
    packed_states.index_copy_(0, state_idx.flatten(), states.flatten(0, 1).to(hidden_states.dtype))

    return packed_states, token_idx, packed_cu_seq_lens
