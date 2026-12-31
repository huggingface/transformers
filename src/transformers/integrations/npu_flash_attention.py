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

import math
import os
from itertools import pairwise

import torch

from ..utils.import_utils import is_torch_npu_available


if is_torch_npu_available():
    from torch_npu import npu_fusion_attention


# FlashAttention2 is supported on Ascend NPU with down-right aligned causal mask by default.
# Set environment variable `NPU_FA2_SPARSE_MODE` to 2 when using top-left aligned causal mask.
ALL_MASK_MODE = 1
TOP_LEFT_ALIGNED_CAUSAL_MASK_MODE = 2
DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE = 3
BAND_MODE = 4
MAX_TOKENS = 2**31 - 1

SPARSE_MODE = int(os.getenv("NPU_FA2_SPARSE_MODE", default=DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE))
if SPARSE_MODE not in [TOP_LEFT_ALIGNED_CAUSAL_MASK_MODE, DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE]:
    raise ValueError(
        "Environment variable `NPU_FA2_SPARSE_MODE` can only be set as 2 (top-left aligned causal mask) "
        "or 3 (down-right aligned causal mask)."
    )

ATTN_MASK_NPU_CACHE = {}


def get_attn_mask_npu(device):
    """Get or create attention mask for the specified device."""
    if device not in ATTN_MASK_NPU_CACHE:
        ATTN_MASK_NPU_CACHE[device] = torch.triu(torch.ones([2048, 2048], device=device), diagonal=1).bool()
    return ATTN_MASK_NPU_CACHE[device]


def is_npu_fa2_top_left_aligned_causal_mask():
    return SPARSE_MODE == TOP_LEFT_ALIGNED_CAUSAL_MASK_MODE if is_torch_npu_available() else False


def _npu_mask_kwargs(device, causal, window_size, q_ends, k_ends):
    if window_size is None or window_size == (-1, -1):
        return {"atten_mask": get_attn_mask_npu(device), "sparse_mode": SPARSE_MODE} if causal else {}

    left, right = window_size
    if causal:
        right = 0
        if SPARSE_MODE == TOP_LEFT_ALIGNED_CAUSAL_MASK_MODE and q_ends != k_ends:
            # CANN band mode aligns unequal sequences at the bottom right.
            max_q = max(end - start for start, end in pairwise((0, *q_ends)))
            max_k = max(end - start for start, end in pairwise((0, *k_ends)))
            q_idx = torch.arange(max_q, device=device)[:, None]
            k_idx = torch.arange(max_k, device=device)
            mask = k_idx > q_idx
            if left >= 0:
                mask |= k_idx < q_idx - left
            return {"atten_mask": mask, "sparse_mode": ALL_MASK_MODE}

    return {
        "atten_mask": get_attn_mask_npu(device),
        "sparse_mode": BAND_MODE,
        "pre_tockens": left if left >= 0 else MAX_TOKENS,
        "next_tockens": right if right >= 0 else MAX_TOKENS,
    }


def npu_flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    **kwargs,
):
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])

    return npu_fusion_attention(
        q,
        k,
        v,
        q.shape[2],
        "BSND",
        keep_prob=1.0 - dropout_p,
        scale=softmax_scale,
        **_npu_mask_kwargs(q.device, causal, window_size, (q.shape[1],), (k.shape[1],)),
    )[0]


def npu_flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q=None,  # defined for aligning params order with corresponding function in `flash-attn`
    max_seqlen_k=None,  # defined for aligning params order with corresponding function in `flash-attn`
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    **kwargs,
):
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])

    q_ends = tuple(cu_seqlens_q[1:].cpu().numpy().tolist())
    k_ends = tuple(cu_seqlens_k[1:].cpu().numpy().tolist())
    return npu_fusion_attention(
        q,
        k,
        v,
        q.shape[1],
        input_layout="TND",
        actual_seq_qlen=q_ends,
        actual_seq_kvlen=k_ends,
        keep_prob=1.0 - dropout_p,
        scale=softmax_scale,
        **_npu_mask_kwargs(q.device, causal, window_size, q_ends, k_ends),
    )[0]


# This function is not implemented but should never be called because block table is not used on NPU
def npu_flash_attn_with_kvcache():
    raise NotImplementedError("npu_flash_attn_with_kvcache is not implemented")
