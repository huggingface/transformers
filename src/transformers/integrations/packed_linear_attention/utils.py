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
    """Decorator to re-route an operation to a version that supports packed sequences for evaluation, if the `keyword`
    keyword argument is present in the kwargs. By default, the keyword is `cu_seq_lens_q`, which usually indicates
    packed sequences."""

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
    2. There are no initial states and no read index: return a new tensor of with the same shape as the initial state
        with the same dtype and device as the hidden states.
    3. There is an initial state, but no read index: just return the initial state.
    """
    if read_index is not None:
        if initial_state is None:
            raise ValueError("An initial state is required when a read index is passed")
        initial_states = initial_state[read_index]
        if initial_states.shape != initial_state_shape:
            raise ValueError(f"{initial_states.shape = } does not match the expected shape {initial_state_shape = }")
        return initial_states
    elif initial_state is None:
        return hidden_states.new_zeros(*initial_state_shape)
    else:
        return initial_state
