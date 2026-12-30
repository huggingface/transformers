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
"""Packed-sequence version of the token selection of sparse attention indexers, like the ones of DeepSeek-V3.2 and,
for indexers that pool their keys into groups, Qwen4-Exp."""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from .packed_linear_attention.utils import P, R, supports_packed_inference


def packed_prepare_indexer_keys(keys: torch.Tensor, attention_mask: torch.Tensor, **kwargs) -> torch.Tensor:
    """Packed keys have no padding to compact, so they are kept as they are."""
    return keys


def packed_select_indexer_tokens(
    scores: torch.Tensor, attention_mask: torch.Tensor, budget: int, **kwargs
) -> torch.Tensor:
    """
    Selects the top-k tokens of each query among the keys of its own sequence, up to its own position.

    The sequences are packed and the keys of each sequence end with its queries, as under continuous batching where
    each sequence also reads its past keys from the cache. The selected indices are key positions, with -1 for
    unavailable selections.

    Example:
        Keys:          [A0, A1, A2, B0, B1]    cu_seq_lens_k: [0, 3, 5]
        Queries:       [A2, B0, B1]            cu_seq_lens_q: [0, 1, 3]
        Visible keys:  A2 -> [0, 1, 2], B0 -> [3], B1 -> [3, 4]
    """
    cu_seq_lens_q, cu_seq_lens_k = kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"]
    queries = torch.arange(scores.shape[-2], device=scores.device, dtype=cu_seq_lens_q.dtype)
    # Padding queries past the last sequence are counted in it
    sequences = torch.searchsorted(cu_seq_lens_q[1:-1], queries, right=True)
    first_key = cu_seq_lens_k[sequences, None]
    last_key = (queries + cu_seq_lens_k[sequences + 1] - cu_seq_lens_q[sequences + 1])[:, None]
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    scores = scores.masked_fill((candidates < first_key) | (candidates > last_key), float("-inf"))

    top_scores, indices = scores.topk(min(budget, scores.shape[-1]), dim=-1)
    indices = indices.masked_fill(top_scores == float("-inf"), -1)
    return F.pad(indices, (0, budget - indices.shape[-1]), value=-1).int()


def packed_prepare_compression_groups(
    states: torch.Tensor, attention_mask: torch.Tensor, group_size: int, tail: torch.Tensor | None = None, **kwargs
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Splits the keys of every packed sequence into its complete groups of `group_size` tokens.

    The keys of each sequence end with its queries. Under continuous batching, `tail` holds the states the cache keeps
    for every key, in the order of the keys, where the rows of the new tokens are not written yet: they are taken from
    `states`. Every complete group is rebuilt from those states at each step, so the unfinished group of a sequence
    needs no state of its own, and the new states are returned in place of the tail, for the cache to keep.

    Example with group_size=2:
        Keys:          [A0, A1, A2, B0, B1, B2, B3]    cu_seq_lens_k: [0, 3, 7]
        Queries:       [A2, B3]                        cu_seq_lens_q: [0, 1, 2]
        Groups:        [A0A1, B0B1, B2B3]

    Output shapes:
        - Groups `(1, num_keys // group_size, group_size, dim)`, where the groups past those of the last sequence are
          filled with arbitrary keys, and filtered out later on in `packed_select_compression_indices`
        - New states `(1, num_queries, dim)`
    """
    cu_seq_lens_q, cu_seq_lens_k = kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"]
    new_states = states[0]
    if tail is None:
        keys = new_states
    else:
        # Each new token is one of the last keys of its sequence. Padding keys past the last sequence are counted in it
        key_positions = torch.arange(tail.shape[0], device=states.device, dtype=cu_seq_lens_k.dtype)
        sequences = torch.searchsorted(cu_seq_lens_k[1:-1], key_positions, right=True)
        queries = key_positions - cu_seq_lens_k[sequences + 1] + cu_seq_lens_q[sequences + 1]
        is_new = (queries >= cu_seq_lens_q[sequences]) & (queries < new_states.shape[0])
        keys = torch.where(is_new[:, None], new_states[queries.clamp(0, new_states.shape[0] - 1)], tail)

    # The groups of each sequence follow those of the previous ones
    group_starts = F.pad((cu_seq_lens_k.diff() // group_size).cumsum(0), (1, 0))
    groups = torch.arange(keys.shape[0] // group_size, device=states.device, dtype=group_starts.dtype)
    sequences = torch.searchsorted(group_starts[1:-1], groups, right=True)
    first_keys = cu_seq_lens_k[sequences] + (groups - group_starts[sequences]) * group_size
    offsets = torch.arange(group_size, device=states.device)
    group_keys = (first_keys[:, None] + offsets).clamp_max(keys.shape[0] - 1)
    return keys[group_keys].unsqueeze(0), states


def packed_select_compression_indices(
    scores: torch.Tensor,
    attention_mask: torch.Tensor,
    budget: int,
    group_size: int,
    include_tail: bool = True,
    **kwargs,
) -> torch.Tensor:
    """
    Selects the top groups of each query among the complete groups of its own sequence, up to its own position, and
    expands them into key positions. With `include_tail=True`, the keys of the query's unfinished group follow,
    outside the budget.

    The groups are those of `packed_prepare_compression_groups`: the complete groups of each sequence, packed. The
    selected indices are key positions, with -1 for unavailable selections.

    Example with group_size=2, budget=2 and include_tail=True:
        Keys:          [A0, A1, A2, B0, B1, B2, B3]    cu_seq_lens_k: [0, 3, 7]
        Queries:       [A2, B3]                        cu_seq_lens_q: [0, 1, 2]
        Groups:        [A0A1, B0B1, B2B3]
        Visible:       A2 -> [A0A1] + tail [A2], B3 -> [B0B1, B2B3] + no tail
        Selection:     A2 -> [0, 1, 2], B3 -> [3, 4, -1] or [5, 6, -1], the best scoring group
    """
    cu_seq_lens_q, cu_seq_lens_k = kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"]
    queries = torch.arange(scores.shape[-2], device=scores.device, dtype=cu_seq_lens_q.dtype)
    # Padding queries past the last sequence are counted in it
    sequences = torch.searchsorted(cu_seq_lens_q[1:-1], queries, right=True)
    first_key = cu_seq_lens_k[sequences]
    position = queries + cu_seq_lens_k[sequences + 1] - cu_seq_lens_q[sequences + 1] - first_key
    group_starts = F.pad((cu_seq_lens_k.diff() // group_size).cumsum(0), (1, 0))
    first_group = group_starts[sequences]

    # Only the complete groups of the query's sequence are visible
    complete_groups = (position + 1) // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group[:, None]) | (candidates >= (first_group + complete_groups)[:, None])
    scores = scores.masked_fill(invalid, float("-inf"))

    top_scores, groups = scores.topk(min(budget // group_size, scores.shape[-1]), dim=-1)

    # Expand groups into key positions, with -1 for invalid selections
    offsets = torch.arange(group_size, device=scores.device)
    indices = (first_key[:, None] + (groups - first_group[:, None]) * group_size)[..., None] + offsets
    indices = indices.masked_fill((top_scores == float("-inf"))[..., None], -1).flatten(-2)
    indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)

    # Optionally append the unfinished group outside the budget
    if include_tail:
        tail = complete_groups[:, None] * group_size + offsets[:-1]
        tail = (first_key[:, None] + tail).masked_fill(tail > position[:, None], -1)
        indices = torch.cat((indices, tail.expand(*indices.shape[:-1], -1)), dim=-1)

    return indices.int()


def supports_packed_inference_indexer_keys(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `prepare_indexer_keys`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is re-routed
    to `packed_prepare_indexer_keys`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_prepare_indexer_keys)(func)


def supports_packed_inference_indexer_tokens(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `select_indexer_tokens`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is re-routed
    to `packed_select_indexer_tokens`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_select_indexer_tokens)(func)


def supports_packed_inference_compression_groups(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `prepare_compression_groups`. In eval mode, if `cu_seq_lens_k` is in the kwargs, the call is
    re-routed to `packed_prepare_compression_groups`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_prepare_compression_groups, keyword="cu_seq_lens_k")(func)


def supports_packed_inference_compression_indices(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `select_compression_indices`. In eval mode, if `cu_seq_lens_k` is in the kwargs, the call is
    re-routed to `packed_select_compression_indices`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_select_compression_indices, keyword="cu_seq_lens_k")(func)
