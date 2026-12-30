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
"""Packed-sequence version of the token selection of sparse attention indexers, like the one of DeepSeek-V3.2."""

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


def supports_packed_inference_indexer_keys(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `prepare_indexer_keys`. In eval mode, if `cu_seq_lens_k` is in the kwargs, the call is re-routed
    to `packed_prepare_indexer_keys`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_prepare_indexer_keys, keyword="cu_seq_lens_k")(func)


def supports_packed_inference_indexer_tokens(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `select_indexer_tokens`. In eval mode, if `cu_seq_lens_k` is in the kwargs, the call is re-routed
    to `packed_select_indexer_tokens`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_select_indexer_tokens, keyword="cu_seq_lens_k")(func)
