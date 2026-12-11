# Copyright 2025 The Fairseq Authors and the HuggingFace Inc. team. All rights reserved.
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
import importlib
import importlib.util
import inspect
import os
from collections.abc import Callable
from functools import partial
from typing import TypedDict

import torch
import torch.nn.functional as F

from .utils import (
    is_flash_attn_2_available,
    is_flash_attn_3_available,
    is_flash_attn_4_available,
    is_rocm_platform,
    is_torch_cuda_available,
    is_torch_mlu_available,
    is_torch_musa_available,
    is_torch_npu_available,
    is_torch_xpu_available,
    logging,
)
from .utils.generic import is_flash_attention_requested
from .utils.import_utils import _package_distribution_mapping, is_tracing


logger = logging.get_logger(__name__)


# TODO Deprecate when all models have the attention interface
def flash_attn_supports_top_left_mask():
    if is_flash_attn_2_available() or is_flash_attn_3_available() or is_flash_attn_4_available():
        return False

    from .integrations.npu_flash_attention import is_npu_fa2_top_left_aligned_causal_mask

    return is_npu_fa2_top_left_aligned_causal_mask()


# TODO Deprecate when all models have the attention interface
def is_flash_attn_available(kernels_fallback_ok=False):
    return (
        is_flash_attn_4_available(kernels_fallback_ok=kernels_fallback_ok)
        or is_flash_attn_3_available(kernels_fallback_ok=kernels_fallback_ok)
        or is_flash_attn_2_available(kernels_fallback_ok=kernels_fallback_ok)
        or is_torch_npu_available()
        or is_torch_xpu_available()
    )


# Mapping from flash attention implementations to their kernel fallback repositories.

FLASH_ATTN_KERNEL_FALLBACK = {
    "flash_attention_2": (
        "kernels-community/aiter-flash-attn" if is_rocm_platform() else "kernels-community/flash-attn2"
    ),
    "flash_attention_3": (
        "kernels-community/aiter-flash-attn" if is_rocm_platform() else "kernels-community/vllm-flash-attn3"
    ),
    "flash_attention_4": "kernels-community/flash-attn4",
}

FLASH_ATTN_KERNEL_VERSIONS = {
    "kernels-community/flash-attn2": 4,
    "kernels-community/flash-attn3": 2,
    "kernels-community/vllm-flash-attn3": 1,
    "kernels-community/aiter-flash-attn": 2,
    "kernels-community/flash-attn4": 2,
    "kernels-community/metal-flash-sdpa": 2,
}

# Devices each hub flash kernel ships builds for, unlisted kernels are assumed to run everywhere
FLASH_ATTN_KERNEL_DEVICES = {
    "kernels-community/flash-attn2": ("cuda", "xpu"),
    "kernels-community/flash-attn3": ("cuda",),
    "kernels-community/vllm-flash-attn3": ("cuda",),
    "kernels-community/aiter-flash-attn": ("rocm",),
    "kernels-community/flash-attn4": ("cuda",),
    "kernels-community/metal-flash-sdpa": ("mps",),
}

# Meta information on each mainline FA compatibility:
#   1. The import structure and availability
#   2. Device support (with custom ones that use other workarounds, e.g. kernels)
#   3. Supported major cuda devices, e.g. Hopper, Blackwell. Mostly found in the newest FA versions
FLASH_ATTENTION_COMPATIBILITY_MATRIX = {
    2: {
        "flash_attn_version": 2,
        "general_availability_check": is_flash_attn_2_available,
        "pkg_availability_check": lambda *args, **kwargs: (
            importlib.util.find_spec("flash_attn") is not None
            and "flash-attn"
            in [pkg.replace("_", "-") for pkg in _package_distribution_mapping().get("flash_attn", [])]
        ),
        "supported_devices": (
            (is_torch_cuda_available, "cuda"),
            (is_torch_mlu_available, "mlu"),
            (is_torch_musa_available, "musa"),
            (is_torch_npu_available, "npu"),
            (is_torch_xpu_available, "xpu"),
        ),
        "custom_supported_devices": (
            (is_torch_npu_available, "Detect using FlashAttention2 on Ascend NPU."),
            (
                is_torch_xpu_available,
                f"Detect using FlashAttention2 (via kernel `{FLASH_ATTN_KERNEL_FALLBACK['flash_attention_2']}`) on XPU.",
            ),
        ),
    },
    3: {
        "flash_attn_version": 3,
        "general_availability_check": is_flash_attn_3_available,
        "pkg_availability_check": lambda *args, **kwargs: (
            importlib.util.find_spec("flash_attn_interface") is not None
            and "flash-attn-3"
            in [pkg.replace("_", "-") for pkg in _package_distribution_mapping().get("flash_attn_interface", [])]
        ),
        "supported_devices": ((is_torch_cuda_available, "cuda"),),
        "cuda_min_major_version": 8,  # Ampere
    },
    4: {
        "flash_attn_version": 4,
        "general_availability_check": is_flash_attn_4_available,
        "pkg_availability_check": lambda *args, **kwargs: (
            importlib.util.find_spec("flash_attn") is not None
            and "flash-attn-4"
            in [pkg.replace("_", "-") for pkg in _package_distribution_mapping().get("flash_attn", [])]
        ),
        "supported_devices": ((is_torch_cuda_available, "cuda"),),
        "cuda_min_major_version": 9,  # Hopper
    },
}


# `globals()` is not compatible with dynamo, hence we have do define them in global scope ourselves
_loaded_implementation = None
_flash_fn = None
_flash_varlen_fn = None
_flash_with_kvcache_fn = None
_pad_fn = None
_unpad_fn = None

# function that processes kwargs, generalized to handle any supported kwarg within the function
_process_flash_kwargs_fn = None
_process_with_kvcache_kwargs_fn = None
# exceptions where hf API doesn't match the original flash attention API
_hf_api_to_flash_mapping = {
    "dropout": "dropout_p",
    "sliding_window": "window_size",
}
# alternative names within the different flash attention APIs, e.g. for attention sinks
_flash_api_alternative_names = {"s_aux": "learnable_sink", "block_table": "page_table"}


def _lazy_imports(
    implementation: str | None, attention_wrapper: Callable | None = None, allow_all_kernels: bool = False
) -> tuple[Callable, Callable, Callable, Callable, Callable]:
    """
    Lazy loads the respective flash attention implementations.

    Return:
        flash_attn_func: The base flash attention function.
        flash_attn_varlen_func: The flash attention function supporting variable sequence lengths,
                                e.g. for padding-free training.
        flash_attn_with_kvcache: The flash attention function supporting block tables, for inference with paged cache
        pad_input: The function to pad inputs into one sequence and returning the respective kwargs.
        unpad_input: The function to unpad outputs based on the kwargs (from pad_input).
    """
    is_fa2 = is_flash_attn_2_available()
    is_fa3 = is_flash_attn_3_available()
    is_fa4 = is_flash_attn_4_available()
    fa_fallback_version = 0 if implementation is not None else max(2 * int(is_fa2), 3 * int(is_fa3), 4 * int(is_fa4))

    pad_input, unpad_input = _pad_input, _unpad_input

    # If we are on NPU, use the NPU-specific flash functions. No need to check other branches, is_fa is False on NPU
    if is_torch_npu_available():
        # Package `flash-attn` is unavailable on Ascend NPU, which will cause ImportError
        # Flash-Attention2 related apis for Ascend NPU must be imported from `.integrations.npu_flash_attention` module
        from .integrations.npu_flash_attention import npu_flash_attn_func as flash_attn_func
        from .integrations.npu_flash_attention import npu_flash_attn_varlen_func as flash_attn_varlen_func
        from .integrations.npu_flash_attention import npu_flash_attn_with_kvcache as flash_attn_with_kvcache

    # Then try the flash attention packages, with fallback if the user did not request a specific implementation
    elif (implementation == "flash_attention_2" and is_fa2) or fa_fallback_version == 2:
        from flash_attn import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache
        from flash_attn.bert_padding import pad_input, unpad_input

    elif implementation == "flash_attention_3" or fa_fallback_version == 3:
        from flash_attn_interface import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache

    elif implementation == "flash_attention_4" or fa_fallback_version == 4:
        from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

        flash_attn_with_kvcache = None  # not supported yet

    # Otherwise, use the `kernels` package as a fallback
    else:
        from .integrations.hub_kernels import load_and_register_attn_kernel

        # Map standard attention names to hub kernel repos
        kernel_repo = FLASH_ATTN_KERNEL_FALLBACK.get(implementation, implementation)
        kernel = load_and_register_attn_kernel(kernel_repo, attention_wrapper, allow_all_kernels)

        flash_attn_func = getattr(kernel, "flash_attn_func", None)
        flash_attn_varlen_func = getattr(kernel, "flash_attn_varlen_func", None)
        flash_attn_with_kvcache = getattr(kernel, "flash_attn_with_kvcache", None)
        # FA4 is a CuTe DSL kernel called from Python, which dynamo can't trace
        if kernel_repo == FLASH_ATTN_KERNEL_FALLBACK["flash_attention_4"]:
            flash_attn_func, flash_attn_varlen_func = (
                torch.compiler.disable(fn) if fn is not None else None for fn in (flash_attn_func, flash_attn_varlen_func)
            )
        # Some kernels, like the MSA kernel from minimax, ship their own attention entry point rather than a varlen
        # function, so no need to check if it is None
        if flash_attn_varlen_func is None and (
            hasattr(kernel, "sparse_atten_func") or hasattr(kernel, "flash_attn_forward")
        ):
            return flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache, pad_input, unpad_input
        if flash_attn_varlen_func is None:
            raise ValueError(
                f"Could not find the currently requested flash attention implementation at `{implementation}`."
                "Make sure that you request a valid kernel from the hub, e.g. `kernels-community/flash-attn2`."
            )
        if flash_attn_func is None:
            logger.warning(
                f"The loaded flash attention implementation at `{implementation}` only supports varlen, i.e. "
                "it can only be used with continuous batching and does not support the full functionality for "
                "the base transformers generation methods."
            )
        if flash_attn_with_kvcache is None:
            logger.warning(
                f"The loaded flash attention implementation at `{implementation}` does not support block tables, so"
                " the full performances of continuous batching will not be achieved, only the varlen path will be "
                "used."
            )

    return flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache, pad_input, unpad_input


def _lazy_define_process_function(flash_function):
    """
    Depending on the version and kernel some features are not supported. Due to limitations in
    `torch.compile`, we opt to statically type which (optional) kwarg parameters are supported
    within `_process_flash_attention_kwargs`.

    NOTE: While all supported kwargs are marked as `True`, everything else is marked as `False`.
          This might be confusing for kwargs that we use in any case, e.g. `is_causal`.
    """

    flash_parameters = inspect.signature(flash_function).parameters
    process_parameters = inspect.signature(_process_flash_attention_kwargs).parameters

    supports_mapping = {}
    for param in process_parameters:
        fa_param = _hf_api_to_flash_mapping.get(param, param)
        supports_mapping[fa_param] = fa_param in flash_parameters

        if (fa_alternative_name := _flash_api_alternative_names.get(param, param)) != fa_param:
            supports_mapping[fa_alternative_name] = fa_alternative_name in flash_parameters

    return partial(_process_flash_attention_kwargs, supports_mapping=supports_mapping)


def lazy_import_flash_attention(
    implementation: str | None, attention_wrapper: Callable | None = None, allow_all_kernels: bool = False
) -> tuple[tuple[Callable, Callable, Callable, Callable, Callable], tuple[Callable, Callable]]:
    """
    Lazily import flash attention and return the respective functions + flags.

    NOTE: For fullgraph, this needs to be called before compile, while no fullgraph can
    work without preloading. See `load_and_register_attn_kernel` in `integrations.hub_kernels`.
    """
    global _loaded_implementation
    if implementation is None and _loaded_implementation is None:
        raise ValueError("Could not find any flash attn implementation based on your environment.")

    global _flash_fn, _flash_varlen_fn, _flash_with_kvcache_fn, _pad_fn, _unpad_fn
    global _process_flash_kwargs_fn, _process_with_kvcache_kwargs_fn
    if implementation is not None and _loaded_implementation != implementation:
        _flash_fn, _flash_varlen_fn, _flash_with_kvcache_fn, _pad_fn, _unpad_fn = _lazy_imports(
            implementation, attention_wrapper, allow_all_kernels=allow_all_kernels
        )
        # Only mark the implementation as loaded once the import succeeded, so that a failed load is retried
        _loaded_implementation = implementation

        # Paged flash attention is not compatible with torch.compile, so we decorate it here (unless it doesnt exist)
        if _flash_with_kvcache_fn is not None:
            _flash_with_kvcache_fn = torch.compiler.disable(_flash_with_kvcache_fn)

        # Some kernels, like the MSA kernel from minimax, have no varlen function. In this case, the varlen path
        # can never be used, so no need to build a processing function for it, just return a dict builder.
        _process_flash_kwargs_fn = (
            _lazy_define_process_function(_flash_varlen_fn) if _flash_varlen_fn is not None else dict
        )
        # Similarly, some kernels don't have a kvcache function
        _process_with_kvcache_kwargs_fn = (
            _lazy_define_process_function(_flash_with_kvcache_fn) if _flash_with_kvcache_fn is not None else dict
        )

    return (
        (_flash_fn, _flash_varlen_fn, _flash_with_kvcache_fn, _pad_fn, _unpad_fn),
        (_process_flash_kwargs_fn, _process_with_kvcache_kwargs_fn),
    )


def _index_first_axis(tensor, indices):
    """
    A local implementation of the PyTorch indexing operation `tensor[indices]` on the first axis,
    after flattening the first two dimensions of the tensor. This is functionally equivalent to
    FA2's `index_first_axis` and replaces the need to import it.
    """
    # The input tensor is expected to be of shape (batch, seq_len, ...). We flatten the first
    # two dimensions to get (total_tokens, ...) before indexing.
    reshaped_tensor = tensor.reshape(-1, *tensor.shape[2:])
    return reshaped_tensor[indices]


def _unpad_input(hidden_states, attention_mask, unused_mask=None):
    """
    unpad_input function for flash attention variants that do not have them within their pkg themselves, e.g. fa3.

    Arguments:
        hidden_states: (batch, seqlen, ...)
        attention_mask: (batch, seqlen), bool / int, 1 means valid and 0 means not valid.
        unused_mask: (batch, seqlen), bool / int, 1 means the element is allocated but unused.

    Return:
        hidden_states: (total_nnz, ...), where total_nnz = number of tokens selected in attention_mask + unused_mask.
        indices: (total_nnz), the indices of masked tokens from the flattened input sequence.
        cu_seqlens: (batch + 1), the cumulative sequence lengths, used to index into hidden_states.
        max_seqlen_in_batch: int
        seqused: (batch), returns the number of tokens selected in attention_mask + unused_mask.
    """
    all_masks = (attention_mask + unused_mask) if unused_mask is not None else attention_mask
    seqlens_in_batch = all_masks.sum(dim=-1, dtype=torch.int32)
    used_seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(all_masks.flatten(), as_tuple=False).flatten()
    # using .item() here is required to prevent a performance regression (#46693)
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))

    return (
        _index_first_axis(hidden_states, indices),
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
        used_seqlens_in_batch,
    )


def _pad_input(hidden_states, indices, batch, seqlen):
    """
    pad_input function for flash attention variants that do not have them within their pkg themselves, e.g. fa3.

    Arguments:
        hidden_states: (total_nnz, ...), where total_nnz = number of tokens in selected in attention_mask.
        indices: (total_nnz), the indices that represent the non-masked tokens of the original padded input sequence.
        batch: int, batch size for the padded sequence.
        seqlen: int, maximum sequence length for the padded sequence.

    Return:
        hidden_states: (batch, seqlen, ...)
    """
    dim = hidden_states.shape[1:]
    output = torch.zeros((batch * seqlen), *dim, device=hidden_states.device, dtype=hidden_states.dtype)
    output[indices] = hidden_states
    return output.view(batch, seqlen, *dim)


def _get_unpad_data(attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Retrieves indexing data required to repad unpadded (ragged) tensors.

    Arguments:
        attention_mask (`torch.Tensor`):
            Boolean or int tensor of shape (batch_size, sequence_length), 1 means valid and 0 means not valid.

    Return:
        indices (`torch.Tensor`):
            The indices of non-masked tokens from the flattened input sequence.
        cu_seqlens (`torch.Tensor`):
            The cumulative sequence lengths, used to index into ragged (unpadded) tensors. `cu_seqlens` shape is (batch_size + 1,).
        max_seqlen_in_batch (`int`):
            Maximum sequence length in batch.
    """
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    # using .item() here is required to prevent a performance regression (#46693)
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


def _upad_input(
    query_layer: torch.Tensor,
    key_layer: torch.Tensor,
    value_layer: torch.Tensor,
    attention_mask: torch.Tensor,
    query_length: int,
    unpad_input_func,
    is_causal: bool = True,
):
    """
    Unpads query, key, and values tensors, using a single dimension for all tokens even though they belong to different batches.
    This function is used instead of `flash_attn.bert_padding.unpad_input` in order to avoid the recomputation of the same intermediary
    tensors for query, key, value tensors.

    Arguments:
        query_layer (`torch.Tensor`):
            Query state with padding. Shape: (batch_size, query_length, num_heads, head_dim).
        key_layer (`torch.Tensor`):
            Key state with padding. Shape: (batch_size, kv_seq_len, num_key_value_heads, head_dim).
        value_layer (`torch.Tensor`):
            Value state with padding. Shape: (batch_size, kv_seq_len, num_key_value_heads, head_dim).
        attention_mask (`torch.Tensor`):
            Boolean or int tensor of shape (batch_size, sequence_length), 1 means valid and 0 means not valid.
        query_length (`int`):
            Target length.
        unpad_input_func:
            The function to use for unpadding the input tensors.
        is_causal (`bool`, *optional*, defaults to `True`):
            Whether the attention is causal. For non-causal attention whose queries are not the last `query_length`
            positions of the keys (e.g. cross-attention over padded keys), every query is kept.

    Return:
        query_layer (`torch.Tensor`):
            Query state without padding. Shape: (total_target_length, num_heads, head_dim).
        key_layer (`torch.Tensor`):
            Key state with padding. Shape: (total_source_length, num_key_value_heads, head_dim).
        value_layer (`torch.Tensor`):
            Value state with padding. Shape: (total_source_length, num_key_value_heads, head_dim).
        indices_q (`torch.Tensor`):
            The indices of non-masked tokens from the flattened input target sequence.
        (cu_seqlens_q, cu_seqlens_k) (`tuple[int]`):
            The cumulative sequence lengths for the target (query) and source (key, value), used to index into ragged (unpadded) tensors. `cu_seqlens` shape is (batch_size + 1,).
        (max_seqlen_in_batch_q, max_seqlen_in_batch_k) (`tuple[int]`):
            Maximum sequence length in batch (`max_seqlen_in_batch_q` for the target sequence i.e. query, `max_seqlen_in_batch_k` for the source sequence i.e. key/value).
    """
    indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(attention_mask)

    # With static caches, the k/v states may be larger than the mask -> we need to slice them to avoid generating garbage
    # It's a bit of an anti-pattern, but otherwise we silently compute wrong attentions scores
    if key_layer.shape[1] > (seq_len := attention_mask.shape[-1]):
        key_layer, value_layer = key_layer[:, :seq_len, :, :], value_layer[:, :seq_len, :, :]

    batch_size, kv_seq_len, num_key_value_heads, head_dim = key_layer.shape

    key_layer = _index_first_axis(key_layer, indices_k)
    value_layer = _index_first_axis(value_layer, indices_k)
    if query_length == kv_seq_len:
        query_layer = _index_first_axis(query_layer, indices_k)
        cu_seqlens_q = cu_seqlens_k
        max_seqlen_in_batch_q = max_seqlen_in_batch_k
        indices_q = indices_k
    elif query_length == 1:
        max_seqlen_in_batch_q = 1
        cu_seqlens_q = torch.arange(
            batch_size + 1, dtype=torch.int32, device=query_layer.device
        )  # There is a memcpy here, that is very bad.
        indices_q = cu_seqlens_q[:-1]
        query_layer = query_layer.squeeze(1)
    elif not is_causal:  # encoder-decoder case
        # Mask does not tell how long queries actually are: so we keep them all
        query_layer = query_layer.reshape(batch_size * query_length, *query_layer.shape[2:])
        indices_q = torch.arange(batch_size * query_length, device=query_layer.device)
        cu_seqlens_q = torch.arange(
            0, (batch_size + 1) * query_length, query_length, dtype=torch.int32, device=query_layer.device
        )
        max_seqlen_in_batch_q = query_length
    else:
        # The -q_len: slice assumes left padding.
        attention_mask = attention_mask[:, -query_length:]
        query_layer, indices_q, cu_seqlens_q, max_seqlen_in_batch_q, *_ = unpad_input_func(query_layer, attention_mask)

    return (
        query_layer,
        key_layer,
        value_layer,
        indices_q,
        (cu_seqlens_q, cu_seqlens_k),
        (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
    )


def prepare_fa_kwargs_from_position_ids(position_ids):
    """
    This function returns all the necessary kwargs to call `flash_attn_varlen_func` extracted from position_ids.

    Arguments:
        position_ids (`torch.Tensor`):
            Boolean or int tensor of shape (batch_size, sequence_length), 1 means valid and 0 means not valid.

    Return:
        (cu_seqlens_q, cu_seqlens_k) (`tuple[int]`):
            The cumulative sequence lengths for the target (query) and source (key, value), used to index into
            ragged (unpadded) tensors. `cu_seqlens` shape is (batch_size + 1,).
        (max_seqlen_in_batch_q, max_seqlen_in_batch_k) (`tuple[int]`):
            Maximum sequence length in batch (`max_seqlen_in_batch_q` for the target sequence i.e. query,
            `max_seqlen_in_batch_k` for the source sequence i.e. key/value).
    """
    tensor_kwargs = {"dtype": torch.int32, "device": position_ids.device}

    position_ids = position_ids.reshape(-1)
    # Packed sequences all restart from the same first position id, but it is not always 0
    # (RoBERTa-like models start at padding_idx + 1)
    indices_q = (position_ids == position_ids.min()).nonzero().view(-1)

    cu_seq_lens_q = torch.cat(
        (
            indices_q.to(**tensor_kwargs),
            torch.tensor(position_ids.size(), **tensor_kwargs),
        )
    )
    cu_seq_lens_k = cu_seq_lens_q

    # https://github.com/Dao-AILab/flash-attention/blob/2dd8078adc1d9b74e315ee99718c0dea0de8eeb6/flash_attn/flash_attn_interface.py#L1423-L1424
    # We should use cu_seq_lens instead of position_ids to get the max length since position_ids is not always increasing
    # for some models (e.g. qwen2-vl).
    max_length_q = cu_seq_lens_q.diff().max()
    max_length_k = max_length_q

    return (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k)


def _prepare_from_posids(query, key, value, position_ids):
    """
    This function returns necessary arguments to call `flash_attn_varlen_func`.
    All three query, key, value states will be flattened.
    Cumulative lengths of each examples in the batch will be extracted from position_ids.
    NOTE: ideally cumulative lengths should be prepared at the data collator stage

    Arguments:
        query (`torch.Tensor`):
            Query state with padding. Shape: (batch_size, query_length, num_heads, head_dim).
        key (`torch.Tensor`):
            Key state with padding. Shape: (batch_size, kv_seq_len, num_key_value_heads, head_dim).
        value (`torch.Tensor`):
            Value state with padding. Shape: (batch_size, kv_seq_len, num_key_value_heads, head_dim).
        position_ids (`torch.Tensor`):
            Boolean or int tensor of shape (batch_size, sequence_length), 1 means valid and 0 means not valid.

    Return:
        query (`torch.Tensor`):
            Query state without padding. Shape: (total_target_length, num_heads, head_dim).
        key (`torch.Tensor`):
            Key state with padding. Shape: (total_source_length, num_key_value_heads, head_dim).
        value (`torch.Tensor`):
            Value state with padding. Shape: (total_source_length, num_key_value_heads, head_dim).
        (cu_seqlens_q, cu_seqlens_k) (`tuple[int]`):
            The cumulative sequence lengths for the target (query) and source (key, value), used to index into ragged (unpadded) tensors. `cu_seqlens` shape is (batch_size + 1,).
        (max_seqlen_in_batch_q, max_seqlen_in_batch_k) (`tuple[int]`):
            Maximum sequence length in batch (`max_seqlen_in_batch_q` for the target sequence i.e. query, `max_seqlen_in_batch_k` for the source sequence i.e. key/value).
    """
    query = query.contiguous().view(-1, query.size(-2), query.size(-1))
    key = key.contiguous().view(-1, key.size(-2), key.size(-1))
    value = value.contiguous().view(-1, value.size(-2), value.size(-1))

    (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(position_ids)

    return (query, key, value, (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k))


def _is_packed_sequence(position_ids, batch_size):
    """
    Check the position ids whether packed sequences are indicated or not
        1. Position ids exist
        2. Flattened sequences only are supported
        3. More than one position, as a single position (decode) is a single sequence
        4. Compile-friendly `not (torch.diff(position_ids, dim=-1) >= 0).all()`, i.e. we have multiple increasing sequences

    1. to 3. only look at shapes, while 4. reads the values and forces a device sync in every layer.
    """
    if position_ids is None or batch_size != 1 or position_ids.shape[-1] == 1:
        return False

    increasing_position_sequences = (
        torch.arange(position_ids.shape[1], device=position_ids.device) + position_ids.min()
    )
    return (increasing_position_sequences - position_ids).abs().sum().bool()


def fa_peft_integration_check(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    target_dtype: torch.dtype | None = None,
):
    """
    PEFT usually casts the layer norms in float32 for training stability reasons
    therefore the input hidden states gets silently casted in float32. Hence, we need
    cast them back in float16 / bfloat16 just to be sure everything works as expected.
    This might slowdown training & inference so it is recommended to not cast the LayerNorms!
    """
    if target_dtype and q.dtype == torch.float32:
        logger.warning_once(f"Casting fp32 inputs back to {target_dtype} for flash-attn compatibility.")
        q, k, v = q.to(target_dtype), k.to(target_dtype), v.to(target_dtype)
    return q, k, v


class FlashAttentionKwargs(TypedDict, total=False):
    """
    Keyword arguments for Flash Attention with Compile.

    Attributes:
        cu_seq_lens_q (`torch.LongTensor`, *optional*)
            Gets cumulative sequence length for query state.
        cu_seq_lens_k (`torch.LongTensor`, *optional*)
            Gets cumulative sequence length for key state.
        max_length_q (`int`, *optional*):
            Maximum sequence length for query state.
        max_length_k (`int`, *optional*):
            Maximum sequence length for key state.
    """

    cu_seq_lens_q: torch.LongTensor | None
    cu_seq_lens_k: torch.LongTensor | None
    max_length_q: int | None
    max_length_k: int | None


def _process_flash_attention_kwargs(
    query_length: int,
    key_length: int,
    is_causal: bool,
    dropout: float = 0.0,
    softmax_scale: float | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    use_top_left_mask: bool = False,
    softcap: float | None = None,
    deterministic: bool | None = None,
    s_aux: torch.Tensor | None = None,
    max_seqlen_q: int | torch.IntTensor | None = None,
    max_seqlen_k: int | torch.IntTensor | None = None,
    supports_mapping: dict[str, bool] | None = None,
    block_table: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    qv: torch.Tensor | None = None,
    **kwargs,
):
    """
    Returns a set of kwargs that are passed down to the according flash attention function based on
    requested features and whether it is supported - depends on the version and kernel implementation
    which is dynamically configured at `lazy_import_flash_attention`. The (un)supported features can be
    inspected in `supports_mapping`, see `_lazy_define_process_function` for more details.

    Args:
        query_length (`int`):
            Length of the query states
        key_length (`int`):
            Length of the key states
        is_causal (`bool`):
            Whether we perform causal (decoder) attention or full attention.
        dropout (`float`):
            Attention dropout.
        softmax_scale (`float`, *optional*):
            The scaling of QK^T before applying softmax. Default to `1 / sqrt(head_dim)`.
        sliding_window (`int` or `tuple[int, int]`, *optional*):
            The size of the sliding window, i.e. we look at a max of `sliding_window` tokens back. A tuple sets an
            asymmetric window as the inclusive `(left, right)` bounds of the flash attention API.
        use_top_left_mask (`bool`):
            Deprecated behavior of older versions of flash attention requiring different masking.
        softcap (`float`, *optional*):
            Softcap for the attention logits, used e.g. in gemma2.
        deterministic (`bool`, *optional*):
            Determines if the deterministic option introduced in flash_attn>=2.4.1 is enabled.
        s_aux (`torch.Tensor`, *optional*):
            Attention sink auxiliary that adds a `bias` to the attention calculation via an additional head.
        max_seqlen_q (`Union[int, torch.IntTensor]`, *optional*):
            The maximum sequence length in the query tensor during a varlen forward.
        max_seqlen_k (`Union[int, torch.IntTensor]`, *optional*):
            The maximum sequence length in the key/value tensor during a varlen forward.
        block_table (`torch.Tensor`, *optional*):
            The block table used by paged flash attention to know where to read and write the KV cache.
        cache_seqlens (`torch.Tensor`, *optional*):
            The number of cache tokens per sequence. Used by paged flash to know how much KV cache to read and write.
        qv (`torch.Tensor`, *optional*):
            Only used in MLA models when attention is computed on compressed KV latents: `qv` are extra query states
            with the head dimension of the values, scored against the values and added to the attention scores.
    Return:
        flash_kwargs (`dict`):
            A dict of kwargs that are requested and supported.
    """
    flash_kwargs = {
        "causal": is_causal and not (use_top_left_mask and query_length == 1),
        "softmax_scale": softmax_scale,
    }

    if supports_mapping["dropout_p"]:
        flash_kwargs["dropout_p"] = dropout

    if supports_mapping["window_size"]:
        if isinstance(sliding_window, tuple):
            # Asymmetric windows are passed as is, i.e. as the inclusive (left, right) bounds of the flash
            # attention API
            flash_kwargs["window_size"] = sliding_window
        elif sliding_window is not None and key_length > sliding_window:
            # The flash attention API sets inclusive boundaries, i.e. (4, 0) would take 4 tokens to the left
            # and the current token for a total size of 5. However, we usually define our window sizes by
            # their total window size (when causal). Encoder models as of now seldom use SWA and when they
            # do, they must align with this symmetric logic, i.e. for a total of `2*sliding_window + 1`.
            flash_kwargs["window_size"] = (sliding_window - 1, sliding_window - 1)

    if supports_mapping["deterministic"]:
        flash_kwargs["deterministic"] = (
            deterministic if deterministic is not None else os.getenv("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"
        )

    if softcap is not None:
        if supports_mapping["softcap"]:
            flash_kwargs["softcap"] = softcap
        else:
            raise ValueError(
                "This flash attention implementation does not support `softcap`. Try using `eager` or `flex_attention` instead."
            )

    if s_aux is not None:
        if supports_mapping["s_aux"]:
            flash_kwargs["s_aux"] = s_aux  # e.g. FA3 (vllm)
        elif supports_mapping["learnable_sink"]:
            flash_kwargs["learnable_sink"] = s_aux  # FA4

    if block_table is not None:
        if supports_mapping["block_table"]:
            flash_kwargs["block_table"] = block_table  # FA2, FA3, ...
        elif supports_mapping["page_table"]:
            flash_kwargs["page_table"] = block_table  # FA3 (vllm)

    if supports_mapping["cache_seqlens"] and cache_seqlens is not None:
        flash_kwargs["cache_seqlens"] = cache_seqlens

    if qv is not None:
        if not supports_mapping["qv"]:
            raise ValueError("This flash attn implementation does not support `qv`. Expand the MLA latents instead.")
        flash_kwargs["qv"] = qv

    # There is a limitation of the flash attention API, as the function `flash_attn_varlen_func`
    # may require `max_length_q`, `max_length_k` to be passed as `int` and not `torch.Tensor`.
    #
    # You can either set
    #   - Env: `TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1`
    #   - Before compiling: `torch._dynamo.config.capture_scalar_outputs = True`
    # to allow torch compile to handle scalar outputs in those cases.
    same_max_seqlen = max_seqlen_q is max_seqlen_k  # to avoid 2x device syncs
    if supports_mapping["max_seqlen_q"] and max_seqlen_q is not None:
        if not isinstance(max_seqlen_q, int) and is_tracing(max_seqlen_q):
            max_seqlen_q = max_seqlen_q.item()
        flash_kwargs["max_seqlen_q"] = max_seqlen_q

    if supports_mapping["max_seqlen_k"] and max_seqlen_k is not None:
        if same_max_seqlen and flash_kwargs["max_seqlen_q"] is not None:
            max_seqlen_k = flash_kwargs["max_seqlen_q"]
        elif not isinstance(max_seqlen_k, int) and is_tracing(max_seqlen_k):
            max_seqlen_k = max_seqlen_k.item()
        flash_kwargs["max_seqlen_k"] = max_seqlen_k

    return flash_kwargs


_PROTO_KV_WRITE = os.environ.get("PROTO_KV_WRITE", "1") == "1"
# [scratch] FA4 (Blackwell) decode-only steps through flashinfer's TRT-LLM decode kernel (vLLM's Blackwell backend):
# it splits the keys of a few long sequences and reuses prefix-shared pages better than FA4's varlen call
_PROTO_TRTLLM_DECODE = os.environ.get("PROTO_TRTLLM_DECODE", "1") == "1"
# [scratch] dev knobs: TRT-LLM decode for layers with attention sinks / sliding windows too (the kernel matches a torch
# reference on gpt-oss shapes with both, NHD pages: tonight/scripts/trtllm_sinks_check.py)
_PROTO_TRTLLM_SINKS = os.environ.get("PROTO_TRTLLM_SINKS", "0") == "1"
_PROTO_TRTLLM_SLIDING = os.environ.get("PROTO_TRTLLM_SLIDING", "0") == "1"
_TRTLLM_WORKSPACE: dict = {}


def proto_trtllm_decode_workspace(device: torch.device) -> None:
    """Allocates the zeroed workspace of the TRT-LLM decode kernel, before any CUDA graph capture."""
    if _PROTO_TRTLLM_DECODE and device not in _TRTLLM_WORKSPACE:
        _TRTLLM_WORKSPACE[device] = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)


@torch.compiler.disable
def _trtllm_decode(q, k_cache, v_cache, block_table, seqused, softmax_scale, window_left, sinks=None):
    import flashinfer

    # the kernel reads the queries as contiguous [tokens, heads, head_dim] (a head-major view came out as garbage)
    out = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
        q.contiguous(), (k_cache, v_cache), _TRTLLM_WORKSPACE[q.device], block_table, seqused,
        block_table.size(1) * k_cache.size(1), bmm1_scale=softmax_scale, bmm2_scale=1.0, window_left=window_left,
        sinks=None if sinks is None else sinks.float(), kv_layout="NHD",
    )  # fmt: skip
    return out
# [scratch] FA2 (Ampere, Ada, SM120) decode-only steps through vLLM's Triton unified attention when vLLM is installed:
# FA2's split-kv kernel reads each sequence's keys once per query head and does not skip the pages of a sliding window
# (gpt-oss-20b on an H100 with FA2: 205 us per full layer and 106 per sliding one at 128 sequences of ~800 tokens, for
# 61 and 10 us of reads). The Triton kernel takes the query heads of a KV head together, windows and sinks natively.
# For layers with sinks or a window only: on plain layers FA2 held up (Qwen3-8B rolling 7,395 FA2 vs 7,029 Triton).
_PROTO_TRITON_DECODE = os.environ.get("PROTO_TRITON_DECODE", "1") == "1" and importlib.util.find_spec("vllm") is not None


@torch.compiler.disable
def _triton_decode(q, k_cache, v_cache, block_table, seqused, softmax_scale, window, softcap, sinks):
    """Decode step on the paged cache through vLLM's Triton unified attention: `q` [sequences, heads, head_dim] (one
    token per sequence), `k_cache` / `v_cache` [pages, page_size, kv_heads, head_dim]. Returns [sequences, heads,
    head_dim]."""
    import triton
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    num_sequences, num_heads, head_dim = q.shape
    q = q.contiguous()
    out = torch.empty_like(q)
    segments, dim_padded = 16, triton.next_power_of_2(head_dim)
    segment_out = torch.empty(num_sequences, num_heads, segments, dim_padded, dtype=torch.float32, device=q.device)
    segment_max = torch.empty(num_sequences, num_heads, segments, dtype=torch.float32, device=q.device)
    segment_sum = torch.empty_like(segment_max)
    unified_attention(
        q=q, k=k_cache, v=v_cache, out=out,
        cu_seqlens_q=torch.arange(num_sequences + 1, dtype=torch.int32, device=q.device), max_seqlen_q=1,
        seqused_k=seqused, max_seqlen_k=block_table.size(1) * k_cache.size(1), softmax_scale=softmax_scale, causal=True,
        window_size=window, block_table=block_table, softcap=softcap, q_descale=None, k_descale=None, v_descale=None,
        seq_threshold_3D=max(1, 128 // k_cache.size(2)), num_par_softmax_segments=segments,
        softmax_segm_output=segment_out, softmax_segm_max=segment_max, softmax_segm_expsum=segment_sum,
        sinks=None if sinks is None else sinks.float(),
    )  # fmt: skip
    return out


_PROTO_TRITON_VARLEN = os.environ.get("PROTO_TRITON_VARLEN", "1") == "1"


@torch.compiler.disable
def _triton_varlen(q, k_cache, v_cache, block_table, seqused, cu_seqlens_q, max_seqlen_q, softmax_scale, window, softcap, sinks):
    """A step with prompts on the paged cache through vLLM's Triton unified attention: `q` [tokens, heads, head_dim]
    (padding tokens past `cu_seqlens_q[-1]` get no output). Returns [tokens, heads, head_dim]."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    q = q.contiguous()
    out = torch.empty_like(q)
    unified_attention(
        q=q, k=k_cache, v=v_cache, out=out, cu_seqlens_q=cu_seqlens_q.to(torch.int32), max_seqlen_q=max_seqlen_q,
        seqused_k=seqused, max_seqlen_k=block_table.size(1) * k_cache.size(1), softmax_scale=softmax_scale, causal=True,
        window_size=window, block_table=block_table, softcap=softcap, q_descale=None, k_descale=None, v_descale=None,
        sinks=None if sinks is None else sinks.float(),
    )  # fmt: skip
    return out


# [scratch] FA2 prompt steps on Blackwell (layers without sinks, window or softcap) through flashinfer's TRT-LLM context
# kernel, vLLM's Blackwell prefill: FA2 has no Blackwell kernels and FA4 no paged head_dim 256 (Qwen3-Next). An 8,192-token
# prompt + 40 decode tokens at Qwen3-Next's shapes (16 / 2 heads, head_dim 256, 256-token pages): 0.55 vs 1.81 ms (B300).
# The kernel loads whole pages and masks the slots past a sequence's end by multiplying them by zero: they must hold no
# NaN (`PagedAttentionCache.zero_foreign_sectors`). Qwen3-Next B300 long prompts 1,070 -> 1,148 tok/s
_PROTO_TRTLLM_CONTEXT = os.environ.get("PROTO_TRTLLM_CONTEXT", "1") == "1"


@torch.compiler.disable
def _trtllm_context(q, k_cache, v_cache, block_table, seqused, cu_seqlens_q, max_seqlen_q, softmax_scale):
    """A step with prompts on the paged cache (NHD pages): `q` [tokens, heads, head_dim], the rows past
    `cu_seqlens_q[-1]` get no output. Returns [tokens, heads, head_dim]."""
    import flashinfer

    if q.device not in _TRTLLM_WORKSPACE:  # zeroed once, outside any graph capture, shared with the decode kernel
        _TRTLLM_WORKSPACE[q.device] = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=q.device)
    return flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        q.contiguous(), (k_cache, v_cache), _TRTLLM_WORKSPACE[q.device], block_table, seqused, max_seqlen_q,
        block_table.size(1) * k_cache.size(1), softmax_scale, 1.0, block_table.size(0), cu_seqlens_q.to(torch.int32),
        F.pad(seqused.cumsum(0, dtype=torch.int32), (1, 0)), kv_layout="NHD", enable_pdl=False,
    )  # fmt: skip


# [scratch] debug: attention sinks through the log-sum-exp rescale on Hopper too (see `_flash_attention_forward`)
_PROTO_SINKS_BY_LSE = os.environ.get("PROTO_SINKS_BY_LSE") == "1"


def _flash_attention_forward(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    query_length: int,
    is_causal: bool,
    dropout: float = 0.0,
    position_ids: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    use_top_left_mask: bool = False,
    softcap: float | None = None,
    deterministic: bool | None = None,
    cu_seq_lens_q: torch.LongTensor | None = None,
    cu_seq_lens_k: torch.LongTensor | None = None,
    max_length_q: int | None = None,
    max_length_k: int | None = None,
    target_dtype: torch.dtype | None = None,
    attn_implementation: str | None = None,
    block_table: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    qv: torch.Tensor | None = None,
    **kwargs,
):
    """
    Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
    first unpad the input, then computes the attention scores and pad the final attention scores.

    (Optional) kwargs are described further in `_process_flash_attention_kwargs` and `FlashAttentionKwargs`.

    Args:
        query_states (`torch.Tensor`):
            Input query states to be passed to Flash Attention API
        key_states (`torch.Tensor`):
            Input key states to be passed to Flash Attention API
        value_states (`torch.Tensor`):
            Input value states to be passed to Flash Attention API
        attention_mask (`torch.Tensor`, *optional*):
            The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
            position of padding tokens and 1 for the position of non-padding tokens.
        attn_implementation (`str`, *optional*):
            The attention implementation to use. If None, will default to the one based on the environment.
        qv (`torch.Tensor`, *optional*):
            Only used in MLA models when attention is computed on compressed KV latents: `qv` are extra query states
            with the head dimension of the values, scored against the values and added to the attention scores. Not
            supported with a block table yet.
    """
    (
        (flash_fn, flash_varlen_fn, flash_kvcache_fn, pad_fn, unpad_fn),
        (process_flash_kwargs_fn, process_paged_kwargs_fn),
    ) = lazy_import_flash_attention(attn_implementation)
    batch_size = query_states.size(0)

    # PEFT possibly silently casts tensors to fp32, this potentially reconverts to correct dtype or is a no op
    query_states, key_states, value_states = fa_peft_integration_check(
        query_states, key_states, value_states, target_dtype
    )

    # We will use `flash_varlen_fn` to prevent cross-example attention and also allow padding free approach under two cases:
    # Case 1. If position ids is provided and the position ids indicate packed sequences, see `_is_packed_sequence`.
    # Case 2. Some models pass directly pre-computed `cu_seqlens` so we don't need to infer it from position ids. It is
    # safe to use `flash_varlen_fn` knowing we already have all necessary the kwargs.
    is_fa_with_varlen_kwargs = all(x is not None for x in (cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k))
    # We can also use `flash_kvcache_fn` to update the paged cache during the call if the kwargs are provided
    is_fa_with_paged_kwargs = all(x is not None for x in (block_table, cu_seq_lens_k, k_cache, v_cache))
    # [scratch] Attention sinks join FA2, and FA3 off Hopper, through the log-sum-exp of the varlen call: rows of equal
    # length without a mask (e.g. the forward that sizes the continuous batching cache) take it, one sequence per row
    if (
        kwargs.get("s_aux") is not None
        and attention_mask is None
        and not is_fa_with_varlen_kwargs
        and not is_fa_with_paged_kwargs
        and not _is_packed_sequence(position_ids, batch_size)
    ):
        max_length_q, max_length_k = query_states.size(1), key_states.size(1)
        cu_seq_lens_q, cu_seq_lens_k = (
            torch.arange(0, (batch_size + 1) * n, n, dtype=torch.int32, device=query_states.device)
            for n in (max_length_q, max_length_k)
        )
        is_fa_with_varlen_kwargs = True

    # Extract the flash attention kwargs that have been requested (and are supported by the implementation)
    flash_kwargs_fn = partial(
        process_paged_kwargs_fn if is_fa_with_paged_kwargs else process_flash_kwargs_fn,
        query_length=query_length,
        key_length=key_states.size(1),
        is_causal=is_causal,
        dropout=dropout,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        use_top_left_mask=use_top_left_mask,
        softcap=softcap,
        deterministic=deterministic,
        **kwargs,
    )

    # [scratch] FA2 takes attention sinks only in the continuous batching branches below (paged, varlen), through the
    # log-sum-exp
    if (
        kwargs.get("s_aux") is not None
        and is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=2)
        and not (is_fa_with_paged_kwargs and cache_seqlens is not None)
        and not (is_fa_with_varlen_kwargs and not is_fa_with_paged_kwargs and attention_mask is None)
    ):
        raise ValueError("Attention sinks with flash attention 2 are only supported by continuous batching.")

    # Varlen queries on the paged cache (FA3): each sequence appends its new K/V to its pages and attends over them. The
    # padded tail of the queries belongs to no sequence (cu_seq_lens_q plateaus) and max_length_q is the padded size
    if is_fa_with_paged_kwargs and cache_seqlens is not None:
        if qv is not None:
            raise ValueError("`qv` is not supported with a block table: MLA layers must expand their latents.")
        q, k, v = (x.reshape(-1, *x.shape[-2:]) for x in (query_states, key_states, value_states))
        # The keys span every page the block table addresses, so a sliding window layer gets its window
        flash_kwargs_fn = partial(
            flash_kwargs_fn.func, **{**flash_kwargs_fn.keywords, "key_length": block_table.size(1) * k_cache.size(1)}
        )
        # FA4 has no paged call: the new K/V are written to the pages, then its varlen call reads them through the table
        if is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=4):
            from .integrations._proto_paged_kv_write import paged_kv_write

            seqused = paged_kv_write(k, v, k_cache, v_cache, block_table, cache_seqlens, cu_seq_lens_q, max_length_q)
            keywords = flash_kwargs_fn.keywords
            # [scratch] decode-only steps (one query token per sequence) through TRT-LLM's decode kernel
            if (
                max_length_q == 1
                and q.device in _TRTLLM_WORKSPACE
                and (keywords.get("s_aux") is None or _PROTO_TRTLLM_SINKS)
                and keywords.get("softcap") is None
                and (keywords.get("sliding_window") is None or _PROTO_TRTLLM_SLIDING)  # gpt-oss came out wrong
            ):
                scale = keywords.get("softmax_scale") or q.size(-1) ** -0.5
                window = keywords.get("sliding_window")
                window = -1 if window is None else window - 1
                out = _trtllm_decode(q, k_cache, v_cache, block_table, seqused, scale, window, keywords.get("s_aux"))
                return out.view(batch_size, -1, *out.shape[-2:])
            flash_kwargs = partial(process_flash_kwargs_fn, **flash_kwargs_fn.keywords)(
                max_seqlen_q=max_length_q, max_seqlen_k=block_table.size(1) * k_cache.size(1), block_table=block_table
            )
            out = flash_varlen_fn(q, k_cache, v_cache, cu_seqlens_q=cu_seq_lens_q, seqused_k=seqused, **flash_kwargs)
            out = out[0] if isinstance(out, tuple) else out
            return out.view(batch_size, -1, *out.shape[-2:])
        # FA2's paged call takes one query token per sequence: the new K/V are written to the pages first, then decode
        # steps use the paged call and the others the varlen call, which reads the pages through the block table
        if is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=2):
            from .integrations._proto_paged_kv_write import paged_kv_write

            seqused = paged_kv_write(k, v, k_cache, v_cache, block_table, cache_seqlens, cu_seq_lens_q, max_length_q)
            # [scratch] FA2 takes no attention sinks: they join through the log-sum-exp, out * sigmoid(lse - sink)
            sinks = flash_kwargs_fn.keywords.get("s_aux")
            keywords = flash_kwargs_fn.keywords
            if max_length_q == 1 and _PROTO_TRITON_DECODE and (sinks is not None or keywords.get("sliding_window")):
                num_sequences = block_table.size(0)
                scale = keywords.get("softmax_scale") or q.size(-1) ** -0.5
                window = (-1, -1) if keywords.get("sliding_window") is None else (keywords["sliding_window"] - 1, 0)
                res = _triton_decode(
                    q[:num_sequences], k_cache, v_cache, block_table, seqused[:num_sequences], scale, window,
                    keywords.get("softcap") or 0.0, sinks,
                )  # fmt: skip
                out = torch.empty_like(q)
                out[:num_sequences] = res
            elif max_length_q == 1:
                num_sequences = block_table.size(0)
                flash_kwargs = flash_kwargs_fn(max_seqlen_q=1, block_table=block_table, cache_seqlens=seqused)
                if sinks is not None:
                    flash_kwargs["return_softmax_lse"] = True
                res = flash_kvcache_fn(q[:num_sequences, None], k_cache, v_cache, **flash_kwargs)
                if sinks is not None:  # out [sequences, 1, heads, dim], lse [sequences, heads, 1]
                    res = res[0] * torch.sigmoid(res[1].transpose(1, 2) - sinks.float())[..., None].to(res[0].dtype)
                out = torch.empty_like(q)
                out[:num_sequences] = res[:, 0]
            else:
                # [scratch] steps with prompts too, for layers with sinks or a window (PROTO_TRITON_VARLEN)
                if _PROTO_TRITON_VARLEN and _PROTO_TRITON_DECODE and (sinks is not None or keywords.get("sliding_window")):
                    scale = keywords.get("softmax_scale") or q.size(-1) ** -0.5
                    window = (-1, -1) if keywords.get("sliding_window") is None else (keywords["sliding_window"] - 1, 0)
                    out = _triton_varlen(
                        q, k_cache, v_cache, block_table, seqused, cu_seq_lens_q, max_length_q, scale, window,
                        keywords.get("softcap") or 0.0, sinks,
                    )  # fmt: skip
                    return out.view(batch_size, -1, *out.shape[-2:])
                if (
                    _PROTO_TRTLLM_CONTEXT
                    and sinks is None
                    and keywords.get("sliding_window") is None
                    and keywords.get("softcap") is None
                    and torch.cuda.get_device_capability(q.device)[0] == 10
                    and (q.device in _TRTLLM_WORKSPACE or not torch.cuda.is_current_stream_capturing())
                ):
                    scale = keywords.get("softmax_scale") or q.size(-1) ** -0.5
                    out = _trtllm_context(q, k_cache, v_cache, block_table, seqused, cu_seq_lens_q, max_length_q, scale)
                    return out.view(batch_size, -1, *out.shape[-2:])
                cu_seqlens_k = F.pad(seqused.cumsum(0, dtype=torch.int32), (1, 0))
                max_seqlen_k = block_table.size(1) * k_cache.size(1)
                flash_kwargs = partial(process_flash_kwargs_fn, **flash_kwargs_fn.keywords)(block_table=block_table)
                if sinks is not None:
                    flash_kwargs["return_attn_probs"] = True
                out = flash_varlen_fn(
                    q, k_cache, v_cache, cu_seq_lens_q, cu_seqlens_k, max_length_q, max_seqlen_k, **flash_kwargs
                )
                if sinks is not None:  # lse [heads, tokens]
                    out = out[0] * torch.sigmoid(out[1].transpose(0, 1) - sinks.float())[..., None].to(out[0].dtype)
            out = out[0] if isinstance(out, tuple) else out
            return out.view(batch_size, -1, *out.shape[-2:])
        if _PROTO_KV_WRITE:  # [scratch] write the new K/V first, then a plain paged call
            from .integrations._proto_paged_kv_write import paged_kv_write

            # FA3 takes attention sinks on Hopper only. Elsewhere the sink joins the softmax as one more key through the
            # log-sum-exp of the scores: out * exp(lse) / (exp(lse) + exp(sink)) = out * sigmoid(lse - sink)
            sinks = flash_kwargs_fn.keywords.get("s_aux")
            if sinks is not None and (_PROTO_SINKS_BY_LSE or torch.cuda.get_device_capability()[0] != 9):
                flash_kwargs_fn = partial(flash_kwargs_fn.func, **{**flash_kwargs_fn.keywords, "s_aux": None})
            else:
                sinks = None
            seqused = paged_kv_write(k, v, k_cache, v_cache, block_table, cache_seqlens, cu_seq_lens_q, max_length_q)
            flash_kwargs = flash_kwargs_fn(max_seqlen_q=max_length_q, block_table=block_table, cache_seqlens=seqused)
            out = flash_kvcache_fn(
                q, k_cache, v_cache, cu_seqlens_q=cu_seq_lens_q, pack_gqa=True, num_splits=1,
                return_softmax_lse=sinks is not None, **flash_kwargs,
            )  # fmt: skip
            if sinks is not None:  # lse is [heads, tokens]
                out, lse = out[0], out[1]
                out = out * torch.sigmoid(lse.transpose(0, 1) - sinks.float())[..., None].to(out.dtype)
        else:
            flash_kwargs = flash_kwargs_fn(
                max_seqlen_q=max_length_q, block_table=block_table, cache_seqlens=cache_seqlens
            )
            out = flash_kvcache_fn(
                q, k_cache, v_cache, k, v, cu_seqlens_q=cu_seq_lens_q, cu_seqlens_k_new=cu_seq_lens_q, pack_gqa=True,
                num_splits=1, **flash_kwargs,
            )  # fmt: skip
        out = out[0] if isinstance(out, tuple) else out
        return out.view(batch_size, -1, *out.shape[-2:])

    # There is a block table: we use the paged flash function to compute attention and update the cache
    if is_fa_with_paged_kwargs:
        if qv is not None:
            raise ValueError("`qv` is not supported with a block table: MLA layers must expand their latents.")
        # Flash paged happens in [seq_len, 1, num_heads, head_dim] format to match the cache
        q, k, v = (x.reshape(-1, 1, *x.shape[-2:]) for x in (query_states, key_states, value_states))
        # NOTE: here k.size(0) is the number of sequences because this is decode only (for now)
        cache_seqlens = cu_seq_lens_k[1 : k.size(0) + 1] - cu_seq_lens_k[: k.size(0)] - 1
        # The keys span every page the block table addresses, so a sliding window layer gets its window
        flash_kwargs = flash_kwargs_fn(
            key_length=block_table.size(1) * k_cache.size(1), max_seqlen_q=max_length_q, max_seqlen_k=max_length_k,
            block_table=block_table, cache_seqlens=cache_seqlens,
        )  # fmt: skip
        out = flash_kvcache_fn(q, k_cache, v_cache, k, v, **flash_kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return out.view(batch_size, -1, *out.shape[-2:])

    # Contains at least one padding token in the sequence: unpad compute cu_seqlen and max_length from attention mask
    if attention_mask is not None:
        q, k, v, indices_q, (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = _upad_input(
            query_states, key_states, value_states, attention_mask, query_length, unpad_fn, is_causal=is_causal
        )
        qv = _index_first_axis(qv, indices_q) if qv is not None else None
        flash_kwargs = flash_kwargs_fn(max_seqlen_q=max_length_q, max_seqlen_k=max_length_k, qv=qv)
        out = flash_varlen_fn(q, k, v, cu_seqlens_q=cu_seq_lens_q, cu_seqlens_k=cu_seq_lens_k, **flash_kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return pad_fn(out, indices_q, batch_size, query_length)

    # Padding free (i.e. sequences flattened into one total sequence) and cu_seqlen and max_length are provided
    if is_fa_with_varlen_kwargs:
        q, k, v = (x.reshape(-1, *x.shape[-2:]) for x in (query_states, key_states, value_states))
        qv = qv.reshape(-1, *qv.shape[-2:]) if qv is not None else None
        # [scratch] FA3 takes attention sinks on Hopper only, elsewhere they join through the log-sum-exp (its varlen
        # call returns it), as in the paged branch above
        sinks = flash_kwargs_fn.keywords.get("s_aux")
        fa2 = is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=2)
        sinks_by_lse = sinks is not None and (
            fa2
            or (
                is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=3)
                and (_PROTO_SINKS_BY_LSE or torch.cuda.get_device_capability()[0] != 9)
            )
        )
        if sinks_by_lse:
            flash_kwargs_fn = partial(flash_kwargs_fn.func, **{**flash_kwargs_fn.keywords, "s_aux": None})
        flash_kwargs = flash_kwargs_fn(max_seqlen_q=max_length_q, max_seqlen_k=max_length_k, qv=qv)
        if sinks_by_lse and fa2:  # FA2's varlen call returns the log-sum-exp with its attention probabilities
            flash_kwargs["return_attn_probs"] = True
        out = flash_varlen_fn(q, k, v, cu_seqlens_q=cu_seq_lens_q, cu_seqlens_k=cu_seq_lens_k, **flash_kwargs)
        if sinks_by_lse:  # lse is [heads, tokens]
            out = out[0] * torch.sigmoid(out[1].transpose(0, 1) - sinks.float())[..., None].to(out[0].dtype)
        out = out[0] if isinstance(out, tuple) else out
        return out.view(batch_size, -1, *out.shape[-2:])

    # Padding free, but cu_seqlens or max_seqlen are not provided: infer them from position_ids if sequence lengths vary
    if _is_packed_sequence(position_ids, batch_size):  # this check is expensive so not precomputed
        # NOTE: it's user's responsibility to take care of flattening `position_ids` if that's needed (cf. #39121)
        q, k, v, (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = _prepare_from_posids(
            query_states, key_states, value_states, position_ids
        )
        qv = qv.reshape(-1, *qv.shape[-2:]) if qv is not None else None
        flash_kwargs = flash_kwargs_fn(max_seqlen_q=max_length_q, max_seqlen_k=max_length_k, qv=qv)
        out = flash_varlen_fn(q, k, v, cu_seqlens_q=cu_seq_lens_q, cu_seqlens_k=cu_seq_lens_k, **flash_kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return out.view(batch_size, -1, *out.shape[-2:])

    # Padding free and same sequence lengths: we can run flash (no varlen)
    out = flash_fn(query_states, key_states, value_states, **flash_kwargs_fn(qv=qv))
    return out[0] if isinstance(out, tuple) else out
