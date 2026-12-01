# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

from dataclasses import dataclass
from functools import cache, partial
from inspect import signature
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..utils import is_flash_attn_4_available, is_triton_available
from ..utils.import_utils import is_flash_attn_greater_or_equal


if TYPE_CHECKING:
    from ..jetlong_context import JetLongContext


@cache
def _flash_attn_with_lse(cuda_major: int, head_dim: int, value_dim: int | None = None, *, varlen: bool = False):
    value_dim = head_dim if value_dim is None else value_dim
    fa4_head_dim_limit = {9: 256, 10: 128}.get(cuda_major, 0)
    standard_fa4 = 8 <= min(head_dim, value_dim) <= max(head_dim, value_dim) <= fa4_head_dim_limit
    deepseek_sm100 = cuda_major == 10 and (head_dim, value_dim) == (192, 128)
    if (standard_fa4 or deepseek_sm100) and head_dim % 8 == 0 and value_dim % 8 == 0 and is_flash_attn_4_available():
        try:
            from flash_attn import cute

            flash_attn_func = getattr(cute, "flash_attn_varlen_func" if varlen else "flash_attn_func")
            parameters = signature(flash_attn_func).parameters
            # The newer FA4 API supports DeepSeek's expanded (192, 128) width pair.
            if "return_lse" in parameters and (standard_fa4 or "qv" in parameters):
                return partial(flash_attn_func, return_lse=True), (None, None)
        except (AttributeError, ImportError, OSError, TypeError, ValueError):
            pass

    if cuda_major >= 8 and head_dim == value_dim and head_dim <= 256 and is_flash_attn_greater_or_equal("2.8.3"):
        try:
            import flash_attn

            flash_attn_func = getattr(flash_attn, "flash_attn_varlen_func" if varlen else "flash_attn_func")
        except (AttributeError, ImportError, OSError):
            return None
        # In the supported FlashAttention 2 releases, zero dropout requests
        # LSE without allocating the optional quadratic dropout mask.
        return partial(flash_attn_func, dropout_p=0.0, return_attn_probs=True), (-1, -1)
    return None


def _merge_attention(near, near_lse, far, far_lse, prefix=0, *, indices=None):
    if near.device.type == "cuda" and not near.is_neg() and is_triton_available():
        from .jetlong_prefill_kernels import merge_jetlong_prefill

        merge_jetlong_prefill(near, near_lse, far, far_lse, prefix=prefix, indices=indices)
        return near

    # Keep the temporary FP32 output bounded for very long prompts.
    chunk_size = max(1, 2**22 // (near.shape[0] * near.shape[2] * near.shape[3]))
    for start in range(0, far.shape[1], chunk_size):
        end = start + chunk_size
        target = slice(prefix + start, prefix + end) if indices is None else indices[start:end]
        near_log_mass = near_lse[:, :, target].float()
        far_log_mass = far_lse[:, :, start:end].float()
        normalizer = torch.logaddexp(near_log_mass, far_log_mass)
        near_weight = (near_log_mass - normalizer).exp().transpose(1, 2).unsqueeze(-1)
        far_weight = (far_log_mass - normalizer).exp().transpose(1, 2).unsqueeze(-1)
        merged = near[:, target].float().mul_(near_weight)
        merged.addcmul_(far[:, start:end].float(), far_weight)
        near[:, target] = merged.to(near.dtype)
    return near


def _flash_aligned(tensor):
    # Flash's vector loads and TMA descriptors require aligned pointers and outer strides.
    alignment = 16 // tensor.element_size()
    return (
        tensor.stride(-1) == 1
        and tensor.data_ptr() % 16 == 0
        and all(
            stride % alignment == 0 and (size == 1 or stride > 0)
            for size, stride in zip(tensor.shape[:-1], tensor.stride()[:-1])
        )
    )


def _two_pass(query, key, value, far_query, far_key, *, flash_provider, cuda_major, local_window, scaling, softcap):
    flash_attention, unrestricted_window = flash_provider
    query_length, key_length = query.shape[-2], key.shape[-2]
    query, key, value, far_query, far_key = (
        tensor.resolve_neg().transpose(1, 2) for tensor in (query, key, value, far_query, far_key)
    )
    kwargs = {"causal": True, "softmax_scale": scaling, "softcap": softcap or 0.0}
    near, near_lse, *_ = flash_attention(query, key, value, window_size=(local_window, 0), **kwargs)
    far_length = key_length - local_window - 1
    if far_length <= 0:
        return near.transpose(1, 2)

    # Removing local_window + 1 keys aligns the far causal boundary at
    # exactly one position before the near window. Skip empty far rows.
    prefix = max(query_length - far_length, 0)
    if cuda_major == 10 and unrestricted_window == (None, None) and query_length - prefix <= 256:
        kwargs["num_splits"] = 0  # Let FA4 select split-K for short Blackwell queries.
    far, far_lse, *_ = flash_attention(
        far_query[:, prefix:],
        far_key[:, :far_length],
        value[:, :far_length],
        window_size=unrestricted_window,
        **kwargs,
    )
    return _merge_attention(near, near_lse, far, far_lse, prefix).transpose(1, 2)


def _compact_row(states, row, indices):
    states = states[row : row + 1]
    return states if states.shape[-2] == indices.numel() else states.index_select(2, indices)


@dataclass(frozen=True)
class _PackedPrefill:
    query_indices: torch.Tensor
    key_indices: torch.Tensor
    far_queries: torch.Tensor
    far_query_indices: torch.Tensor
    far_key_indices: torch.Tensor
    near_metadata: dict
    far_metadata: dict


def _varlen_metadata(q_lengths, k_lengths, device):
    return {
        "cu_seqlens_q": torch.tensor(list(accumulate(q_lengths, initial=0)), dtype=torch.int32, device=device),
        "cu_seqlens_k": torch.tensor(list(accumulate(k_lengths, initial=0)), dtype=torch.int32, device=device),
        "max_seqlen_q": max(q_lengths, default=0),
        "max_seqlen_k": max(k_lengths, default=0),
    }


def _pack_indices(starts, lengths, device):
    if not lengths:
        return torch.empty(0, dtype=torch.long, device=device)
    # Adding the packed ordinal recovers the original address of each selected token.
    offsets = torch.tensor(
        [start - offset for start, offset in zip(starts, accumulate(lengths, initial=0))], device=device
    )
    return torch.repeat_interleave(
        offsets, torch.tensor(lengths, device=device), output_size=sum(lengths)
    ) + torch.arange(sum(lengths), device=device)


def _build_packed_prefill(context):
    """Map valid physical tokens to contiguous FA sequences, once per forward."""
    batch, key_length = context.k_valid.shape
    device = context.k_valid.device
    q_indices = context.q_valid.flatten().nonzero(as_tuple=True)[0]
    if context.is_packed:
        # Packing is inferred only for a cacheless prompt. The same segmentation
        # is applied to both queries and keys, independently for each batch row.
        row_offsets = torch.arange(batch, device=device)[:, None] * key_length
        segment_ids = (context.q_segments + row_offsets).flatten()[q_indices]
        _, counts = torch.unique_consecutive(segment_ids, return_counts=True)
        q_lengths = k_lengths = counts.cpu().tolist()
        k_indices = q_indices
    else:
        lengths = torch.stack((context.q_valid.sum(dim=1), context.k_valid.sum(dim=1)), dim=1).tolist()
        q_lengths = [q for q, _ in lengths if q]
        k_lengths = [k for q, k in lengths if q]
        k_indices = (context.k_valid & context.q_valid.any(dim=1, keepdim=True)).flatten().nonzero(as_tuple=True)[0]

    far_q_starts, far_q_lengths, far_k_starts, far_k_lengths = [], [], [], []
    q_offset = k_offset = 0
    for q_length, k_length in zip(q_lengths, k_lengths):
        far_k = k_length - context.near_window - 1
        if far_k > 0:
            far_q = min(q_length, far_k)
            far_q_starts.append(q_offset + q_length - far_q)
            far_q_lengths.append(far_q)
            far_k_starts.append(k_offset)
            far_k_lengths.append(far_k)
        q_offset += q_length
        k_offset += k_length
    far_queries = _pack_indices(far_q_starts, far_q_lengths, device)
    far_keys = _pack_indices(far_k_starts, far_k_lengths, device)
    return _PackedPrefill(
        q_indices,
        k_indices,
        far_queries,
        q_indices[far_queries],
        k_indices[far_keys],
        _varlen_metadata(q_lengths, k_lengths, device),
        _varlen_metadata(far_q_lengths, far_k_lengths, device),
    )


def _pack_tokens(states, indices, padded_width=None):
    batch, heads, length, width = states.shape
    padded_width = width if padded_width is None else padded_width
    if indices.numel() == batch * length:
        packed = _pad_head(states.resolve_neg().transpose(1, 2).reshape(batch * length, heads, width), padded_width)
        return packed if _flash_aligned(packed) else packed.clone(memory_format=torch.contiguous_format)
    if states.is_cuda and indices.numel() and is_triton_available():
        from .jetlong_prefill_kernels import gather_jetlong_prefill

        return gather_jetlong_prefill(states, indices, padded_width)
    return _pad_head(states.transpose(1, 2)[indices // length, indices % length], padded_width)


def _pack_rotated(states, indices, coefficients, layout, padded_width):
    if (
        states.is_cuda
        and coefficients[0].dtype == torch.float32
        and states.shape[-1] >= 2 * coefficients[0].shape[-1]
        and is_triton_available()
    ):
        from .jetlong_prefill_kernels import pack_jetlong_rotation

        return pack_jetlong_rotation(states, indices, coefficients, layout, padded_width)

    from .jetlong_rotary import _apply_rotation

    indices = indices.resolve_neg()
    packed = _pack_tokens(states, indices).transpose(0, 1).unsqueeze(0)
    coeff = tuple(table.flatten(0, 1)[indices].unsqueeze(0) if table is not None else None for table in coefficients)
    return _pad_head(_apply_rotation(packed, coeff, layout).squeeze(0).transpose(0, 1), padded_width)


def _pad_head(tensor, width):
    return tensor if tensor.shape[-1] == width else F.pad(tensor, (0, width - tensor.shape[-1]))


@cache
def _prefill_backend(cuda_major, qk_dim, value_dim, varlen):
    # Native FA4 accepts independent aligned Q/K and V widths. The second
    # candidate also makes asymmetric widths usable with FA2's equal-width ABI.
    # SM100 FA4's packed GQA output store can fail to compile its tail
    # predicate for a partially filled 16-channel tile (for example V=24).
    alignment = 16 if cuda_major == 10 and varlen else 8
    aligned_qk = (qk_dim + alignment - 1) // alignment * alignment
    aligned_v = (value_dim + alignment - 1) // alignment * alignment
    common = max(aligned_qk, aligned_v)
    for qk_width, v_width in ((aligned_qk, aligned_v), (common, common)):
        provider = _flash_attn_with_lse(cuda_major, qk_width, v_width, varlen=varlen)
        if provider is not None:
            return provider, qk_width, v_width
    return None


def _packed_attention(query, key, value, context, plan, flash_provider, qk_dim, value_dim, scaling, softcap):
    from .jetlong_rotary import jetlong_key_coefficients, jetlong_query_coefficients

    flash_attention, unrestricted_window = flash_provider
    batch, heads, query_length = query.shape[:3]
    original_v_width = value.shape[-1]
    if plan.query_indices.numel() == 0:
        return query.new_zeros((batch, query_length, heads, original_v_width))

    q = _pack_tokens(query, plan.query_indices, qk_dim)
    k = _pack_tokens(key, plan.key_indices, qk_dim)
    v = _pack_tokens(value, plan.key_indices, value_dim)
    kwargs = {"causal": True, "softmax_scale": scaling, "softcap": softcap or 0.0}
    near, near_lse, *_ = flash_attention(q, k, v, window_size=(context.near_window, 0), **kwargs, **plan.near_metadata)
    del q, k, v

    if plan.far_queries.numel():
        query_coefficients = jetlong_query_coefficients(context)
        key_coefficients = (
            query_coefficients
            if query_length == key.shape[-2] and not context.key_rotary_spans
            else jetlong_key_coefficients(context)
        )
        q = _pack_rotated(query, plan.far_query_indices, query_coefficients, context.rotary_layout, qk_dim)
        k = _pack_rotated(key, plan.far_key_indices, key_coefficients, context.rotary_layout, qk_dim)
        v = _pack_tokens(value, plan.far_key_indices, value_dim)
        far, far_lse, *_ = flash_attention(q, k, v, window_size=unrestricted_window, **kwargs, **plan.far_metadata)
        _merge_attention(
            near.unsqueeze(0), near_lse.unsqueeze(0), far.unsqueeze(0), far_lse.unsqueeze(0), indices=plan.far_queries
        )

    near = near[..., :original_v_width]
    if plan.query_indices.numel() == batch * query_length:
        return near.reshape(batch, query_length, heads, original_v_width).contiguous()
    output = query.new_zeros((batch * query_length, heads, original_v_width))
    output.index_copy_(0, plan.query_indices, near)
    return output.reshape(batch, query_length, heads, original_v_width)


def jetlong_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    context: "JetLongContext",
    scaling: float | None,
    softcap: float | None = None,
) -> torch.Tensor | None:
    """Run causal prefill without materializing a dense attention mask or probability tensor.

    Inputs are base-rotated BHSD Q/K/V. The caller establishes causal inference
    with no custom visibility or score transformations other than softcap.
    Within each sequence, queries form the suffix of keys and use one group.
    Returns BSHD or None when the fused path cannot serve the geometry.
    """
    if (
        query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
        or query.device.type != "cuda"
        or torch.version.hip is not None
        or query.dtype not in (torch.float16, torch.bfloat16)
        or torch.compiler.is_compiling()
        or not context.active
        or context.mask_override is not None
        or (context.group_per_row is None and not context.is_packed)
        or any(
            tensor.device != query.device
            or tensor.dtype != query.dtype
            or tensor.layout != torch.strided
            or tensor.stride(-1) != 1
            or (torch.is_grad_enabled() and tensor.requires_grad)
            for tensor in (query, key, value)
        )
    ):
        return None

    batch, heads, query_length, qk_dim = query.shape
    kv_heads, key_length = key.shape[1:3]
    value_dim = value.shape[-1]
    if (
        not (batch and heads and kv_heads and 1 < query_length <= key_length and qk_dim and value_dim)
        or heads % kv_heads != 0
        or key.shape[0] != batch
        or key.shape[-1] != qk_dim
        or value.shape[:3] != key.shape[:3]
        or (context.is_packed and query_length != key_length)
        or batch * key_length >= 2**31
    ):
        return None

    varlen = context.is_packed or not context.is_unpadded
    cuda_major, _ = torch.cuda.get_device_capability(query.device)
    selected = _prefill_backend(cuda_major, qk_dim, value_dim, varlen)
    if selected is None:
        return None
    provider, qk_width, v_width = selected
    if not varlen and any(
        tensor.shape[-1] == width and not _flash_aligned(tensor)
        for tensor, width in ((query, qk_width), (key, qk_width), (value, v_width))
    ):
        return None
    scaling = qk_dim**-0.5 if scaling is None else scaling
    with torch.cuda.device(query.device):
        if varlen:
            # The same context object is shared by attention layers within a model forward.
            plan = context.__dict__.get("_jetlong_packed_prefill")
            if plan is None:
                plan = _build_packed_prefill(context)
                context.__dict__["_jetlong_packed_prefill"] = plan
            return _packed_attention(query, key, value, context, plan, provider, qk_width, v_width, scaling, softcap)

        from .jetlong_rotary import jetlong_key, jetlong_query

        far_length = key_length - context.near_window - 1
        far_query = jetlong_query(query, context) if far_length > 0 else query
        far_key = jetlong_key(key, context, end=far_length) if far_length > 0 else key
        out = _two_pass(
            _pad_head(query, qk_width),
            _pad_head(key, qk_width),
            _pad_head(value, v_width),
            _pad_head(far_query, qk_width),
            _pad_head(far_key, qk_width),
            flash_provider=provider,
            cuda_major=cuda_major,
            local_window=context.near_window,
            scaling=scaling,
            softcap=softcap,
        )
        return out.transpose(1, 2)[..., :value_dim].contiguous()


def jetlong_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    far_query: torch.Tensor,
    far_key: torch.Tensor,
    *,
    local_window: int,
    scaling: float | None,
    dropout: float,
    training: bool,
    softcap: float | None = None,
    validity: tuple[torch.Tensor, torch.Tensor] | None = None,
    valid_indices: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
) -> torch.Tensor | None:
    """Compute dense Jet-Long attention for contiguous causal query suffixes.

    The caller must establish that the near/far split is determined solely by
    bottom-right positions, and that the far Q/K views use a single group size
    per batch row. The argument `local_window` counts backward distance, so the
    near region includes the query itself and `local_window` earlier tokens.
    If `validity` contains the query and key padding masks, their valid entries
    must describe a single sequence per batch row. Valid queries must be the
    bottom-right suffix of its valid keys. `valid_indices` optionally supplies
    precomputed indices for that compaction in each row. Tensors are in
    `[batch, heads, sequence, width]` layout. Returning `None` asks the caller
    to use its portable implementation.
    """
    if (
        training
        or dropout != 0.0
        or query.device.type != "cuda"
        or torch.version.hip is not None
        or query.dtype not in (torch.float16, torch.bfloat16)
        or torch.compiler.is_compiling()
        or query.ndim != 4
        or key.ndim != 4
        or key.shape != far_key.shape
        or query.shape != far_query.shape
        or query.shape[0] != key.shape[0]
        or query.shape[-1] != key.shape[-1]
        or value.shape != key.shape
        or local_window < 0
    ):
        return None

    batch, query_heads, query_length, head_dim = query.shape
    kv_heads, key_length = key.shape[1:3]
    if (
        not (batch and query_heads and kv_heads and 0 < query_length <= key_length and 0 < head_dim <= 256)
        or query_heads % kv_heads != 0
        or any(
            tensor.device != query.device
            or tensor.dtype != query.dtype
            or tensor.layout != torch.strided
            or tensor.stride(-1) != 1
            or not _flash_aligned(tensor)
            or (torch.is_grad_enabled() and tensor.requires_grad)
            for tensor in (query, key, value, far_query, far_key)
        )
    ):
        return None

    cuda_major, _ = torch.cuda.get_device_capability(query.device)
    flash_provider = _flash_attn_with_lse(cuda_major, head_dim)
    if flash_provider is None:
        return None
    kwargs = {
        "flash_provider": flash_provider,
        "cuda_major": cuda_major,
        "local_window": local_window,
        "scaling": scaling,
        "softcap": softcap,
    }

    with torch.cuda.device(query.device):
        if validity is None:
            return _two_pass(query, key, value, far_query, far_key, **kwargs)

        q_valid, k_valid = validity
        if (
            q_valid.shape != (batch, query_length)
            or k_valid.shape != (batch, key_length)
            or any(mask.dtype != torch.bool or mask.device != query.device for mask in validity)
        ):
            return None
        if valid_indices is None:
            valid_indices = tuple(
                (q.nonzero(as_tuple=True)[0], k.nonzero(as_tuple=True)[0]) for q, k in zip(*validity)
            )

        output = torch.zeros_like(query)
        for row, (q_indices, k_indices) in enumerate(valid_indices):
            if not q_indices.numel():
                continue
            row_output = _two_pass(
                _compact_row(query, row, q_indices),
                _compact_row(key, row, k_indices),
                _compact_row(value, row, k_indices),
                _compact_row(far_query, row, q_indices),
                _compact_row(far_key, row, k_indices),
                **kwargs,
            )
            output[row : row + 1].index_copy_(2, q_indices, row_output)
        return output
