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
"""Packed-sequence version of the token history used by the n-gram embeddings of Qwen4-Exp."""

from collections.abc import Callable

import torch

from ...cache_utils import Cache
from ...generation.continuous_batching import PagedAttentionCache
from .utils import (
    P,
    R,
    get_initial_states,
    insert_states_into_packed_sequence,
    supports_packed_inference,
    write_states,
)


def packed_token_history_forward(
    input_ids: torch.Tensor,
    cache: Cache | PagedAttentionCache | None,
    layer_idx: int,
    context_len: int,
    fill_value: int,
    state_idx: int = 0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Packed-sequence version of `token_history_forward`, with the same signature. The sequences are packed as a batch
    of one, of shape [1, num_tokens]. Each sequence gets its previous tokens right before its own, so a token that looks
    at most `context_len` tokens back never sees another sequence, and the history needs no sequence index. For caching,
    this function accepts either no cache, or a PagedAttentionCache with cache indices. The cache holds the token ids
    plus one, so that the zeroed state of a new sequence reads as `fill_value`.
    """
    cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
    if cu_seq_lens_q is None:
        raise ValueError("`cu_seq_lens_q` is required for packed-sequence token history.")
    batch_size = cu_seq_lens_q.shape[0] - 1
    context_state = cache.get_conv_state(layer_idx, state_idx=state_idx, kwargs=kwargs) if cache is not None else None
    read_index, write_index = kwargs.get("read_index"), kwargs.get("write_index")

    # Retrieve the previous tokens of each sequence, `fill_value` where there are none
    previous_ids = get_initial_states(input_ids, context_state, (batch_size, context_len), read_index) - 1
    previous_ids = previous_ids.masked_fill(previous_ids < 0, fill_value)

    # Insert the previous tokens before each sequence: [num_tokens + batch_size * context_len]
    token_history, token_idx, packed_cu_seq_lens = insert_states_into_packed_sequence(
        input_ids[0], previous_ids, cu_seq_lens_q, state_len=context_len
    )

    # If there is a cache, write the last context_len tokens of each sequence, its previous tokens included
    if context_state is not None and write_index is not None:
        positions = packed_cu_seq_lens[1:, None] - context_len + torch.arange(context_len, device=input_ids.device)
        write_states(context_state, write_index.long(), token_history[positions] + 1)

    return token_history[None], None, token_idx


def supports_packed_inference_token_history(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `token_history_forward`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is re-routed
    to `packed_token_history_forward`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_token_history_forward)(func)
