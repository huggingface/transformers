# Copyright 2025 The HuggingFace Team. All rights reserved.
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
from __future__ import annotations

import sys
from collections.abc import Callable
from functools import lru_cache, wraps
from typing import Literal

from ..utils import logging
from ..utils.generic import GeneralInterface
from ..utils.import_utils import (
    get_device_type,
    is_cuda_stream_capturing,
    is_exporting,
    is_torch_available,
    is_torch_greater_or_equal,
    is_torch_less_or_equal,
    is_torchdynamo_compiling,
    is_training,
)
from .deepgemm import deepgemm_bf16_experts_forward
from .sonicmoe import sonicmoe_experts_forward


if is_torch_available():
    import torch


logger = logging.get_logger(__name__)


# Examples of experts class with its eager mm implementation
# class Experts(torch.nn.Module):
#     """Collection of expert weights stored as 3D tensors."""

#     def __init__(self, config):
#         super().__init__()
#         self.num_experts = config.n_routed_experts
#         self.hidden_dim = config.hidden_size
#         self.intermediate_dim = config.moe_intermediate_size
#         self.gate_up_proj = torch.nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
#         self.down_proj = torch.nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
#         self.act_fn = ACT2FN[config.hidden_act]

#     def forward(
#         self,
#         hidden_states: torch.Tensor,
#         top_k_index: torch.Tensor,
#         top_k_weights: torch.Tensor,
#     ) -> torch.Tensor:
#         final_hidden_states = torch.zeros_like(hidden_states)
#         with torch.no_grad():
#             expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
#             expert_mask = expert_mask.permute(2, 1, 0)
#             expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

#         for expert_idx in expert_hit:
#             expert_idx = expert_idx[0]
#             if expert_idx == self.num_experts:
#                 continue
#             top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
#             current_state = hidden_states[token_idx]
#             gate, up = torch.nn.functional.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
#             current_hidden_states = self.act_fn(gate) * up
#             current_hidden_states = torch.nn.functional.linear(current_hidden_states, self.down_proj[expert_idx])
#             current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
#             final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

#         return final_hidden_states


def _batched_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    is_transposed: bool = False,
) -> torch.Tensor:
    """Batched linear layer supporting optional bias and transposed weights.

    Args:
        input (`torch.Tensor`):
            Input tensor of shape (batch_size, input_dim).
        weight (`torch.Tensor`):
            Weight tensor of shape (batch_size, output_dim, input_dim) if transposed is `False`,
            else of shape (batch_size, input_dim, output_dim).
        bias (`torch.Tensor`, *optional*):
            Bias tensor of shape (batch_size, output_dim). Default is `None`.
        is_transposed (`bool`, *optional*, defaults to `False`):
            Whether the weight tensor is transposed.
    Returns:
        `torch.Tensor`: Output tensor of shape (batch_size, output_dim).
    """
    if is_transposed:
        # (batch_size, 1, input_dim) @ (batch_size, input_dim, output_dim) -> (batch_size, 1, output_dim) -> (batch_size, output_dim)
        out = torch.bmm(input.unsqueeze(1), weight).squeeze(1)
    else:
        # (batch_size, output_dim, input_dim) @ (batch_size, input_dim, 1) -> (batch_size, output_dim, 1) -> (batch_size, output_dim)
        out = torch.bmm(weight, input.unsqueeze(-1)).squeeze(-1)

    if bias is not None:
        out.add_(bias)

    return out


def _unsort(rows: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Undo the sort `perm` of `rows` along their first dimension. In eager inference a gather is faster, but its backward
    sorts and accumulates, while `index_copy_`'s is a gather, and compiled `index_copy_` is faster too."""
    if (torch.is_grad_enabled() and rows.requires_grad) or is_torchdynamo_compiling():
        return torch.empty_like(rows).index_copy_(0, perm, rows)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=perm.device)
    return rows[inv_perm]


def _weighted_sum(rows: torch.Tensor, weights: torch.Tensor, chunk_bytes: int = 2**28) -> torch.Tensor:
    """Sum each token's expert outputs weighted by their routing weights.

    The sum uses reshape + sum rather than `index_add_`, which is non-deterministic on CUDA (atomicAdd) and accumulates
    in the output's low-precision dtype; reshape + sum accumulates in float32. Routers often return float32 weights,
    which would promote the whole (num_tokens * num_top_k, hidden_dim) product to float32, and its gradients with it,
    so when gradients are needed the sum runs in chunks of tokens: the same float32 sums, with only one chunk of them
    alive at a time.

    Args:
        rows (`torch.Tensor`): Expert outputs of shape (num_tokens, num_top_k, hidden_dim), in token order.
        weights (`torch.Tensor`): Routing weights of shape (num_tokens, num_top_k).
        chunk_bytes (`int`, *optional*, defaults to 256 MiB): Size of the weighted rows of one chunk.
    Returns:
        `torch.Tensor`: Output of shape (num_tokens, hidden_dim), in the dtype of `rows`.
    """
    # Compiled, the product fuses into the sum: no float32 rows to bound
    if torch.is_grad_enabled() and (rows.requires_grad or weights.requires_grad) and not is_torchdynamo_compiling():
        chunk = max(1, chunk_bytes // (rows[0].numel() * torch.promote_types(rows.dtype, weights.dtype).itemsize))
        if rows.shape[0] > chunk:
            return torch.cat(
                [
                    (r * w.unsqueeze(-1)).sum(dim=1).to(rows.dtype)
                    for r, w in zip(rows.split(chunk), weights.split(chunk))
                ]
            )
    return (rows * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)


def _is_torchao_tensor(tensor: torch.Tensor) -> bool:
    if type(tensor) is torch.Tensor or type(tensor) is torch.nn.Parameter or "torchao" not in sys.modules:
        return False
    from torchao.utils import TorchAOBaseTensor

    return isinstance(tensor, TorchAOBaseTensor)


def _torchao_supports_op(tensor: torch.Tensor, op) -> bool:
    op_table = getattr(type(tensor), "_ATEN_OP_TABLE", {})
    return any(op in op_table.get(cls, ()) for cls in type(tensor).__mro__)


def _torchao_grouped_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    is_transposed: bool = False,
) -> torch.Tensor:
    """Grouped linear fallback for torchao tensor subclasses (e.g. `Int8Tensor`) lacking `grouped_mm`/`transpose`."""
    out_dim = weight.size(2) if is_transposed else weight.size(1)
    output = torch.zeros(input.size(0), out_dim, device=input.device, dtype=input.dtype)

    # Guard against torchao's `aten.select.int` indexing `scale[i]`/`zero_point[i]` when dim 0 is broadcast
    # (size 1), e.g. `PerTensor` granularity on a 3D expert weight tensor.
    scale = getattr(weight, "scale", None)
    zero_point = getattr(weight, "zero_point", None)
    can_select_experts = (
        _torchao_supports_op(weight, torch.ops.aten.select.int)
        and (scale is None or scale.ndim != weight.ndim or scale.size(0) == weight.size(0))
        and (zero_point is None or zero_point.ndim != weight.ndim or zero_point.size(0) == weight.size(0))
    )
    can_use_linear = (
        not is_transposed and can_select_experts and _torchao_supports_op(weight, torch.ops.aten.linear.default)
    )

    dequant_weight = None if can_select_experts else weight.dequantize().to(input.dtype)

    start = 0
    # single cpu<->gpu sync point here, avoids multiple syncs inside the loop
    for i, end in enumerate(offs.tolist()):
        if start == end:
            continue
        if can_use_linear:
            output[start:end] = torch.nn.functional.linear(input[start:end], weight[i])
        else:
            expert_weight = weight[i].dequantize().to(input.dtype) if can_select_experts else dequant_weight[i]
            if not is_transposed:
                expert_weight = expert_weight.t()
            output[start:end] = torch.mm(input[start:end], expert_weight)
        start = end

    return output


def batched_mm_experts_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    up_weight = self.gate_up_proj if self.has_gate else self.up_proj
    for weight in (up_weight, self.down_proj):
        if _is_torchao_tensor(weight) and not (
            _torchao_supports_op(weight, torch.ops.aten.bmm.default)
            and _torchao_supports_op(weight, torch.ops.aten.index.Tensor)
        ):
            logger.warning_once(
                f"`batched_mm` experts implementation is not supported for `{type(weight).__name__}` weights "
                f"(missing `bmm`/`index` dispatch); falling back to `grouped_mm`."
            )
            return grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)

    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)
    hidden_dim = hidden_states.size(-1)

    # S is the number of selected tokens-experts pairs (S = num_tokens * num_top_k)
    # Replicate each token num_top_k times to align with the flattened (S,) routing tensors.
    selected_hidden_states = hidden_states.repeat_interleave(num_top_k, dim=0)
    sample_weights = top_k_weights.reshape(-1)  # (S,)
    expert_ids = top_k_index.reshape(-1)  # (S,)

    sentinel_mask = None
    if self._is_expert_parallel:
        sentinel_mask = expert_ids >= self.num_experts
        # Clamp EP sentinels so `gate_up_proj[expert_ids]` stays in-bounds. Routing weights are already
        # zero at sentinel slots (the EP implementation masks them at dispatch), so the weighted mul drops
        # those contributions — we pay the wasted GEMM compute because batched_mm has no offset to skip.
        # Out-of-place to avoid mutating the caller's routing tensor (a contiguous `reshape(-1)` aliases it).
        expert_ids = expert_ids.clamp(0, self.num_experts - 1)

    # Select gate_up or just up projection weights and biases
    if self.has_gate:
        selected_weights = self.gate_up_proj[expert_ids]
        selected_biases = self.gate_up_proj_bias[expert_ids] if self.has_bias else None
    else:
        selected_weights = self.up_proj[expert_ids]
        selected_biases = self.up_proj_bias[expert_ids] if self.has_bias else None

    # --- Up projection per expert (batched) ---
    proj_out = _batched_linear(
        selected_hidden_states, selected_weights, bias=selected_biases, is_transposed=self.is_transposed
    )  # (S, 2 * intermediate_dim) or  (S, intermediate_dim) depending on whether we have gating

    # Apply gating or activation
    if self.has_gate:
        # for gated experts we apply the custom/default gating mechanism
        proj_out = self._apply_gate(proj_out)  # (S, intermediate_dim)
    else:
        # for non-gated experts we just apply the activation function
        proj_out = self.act_fn(proj_out)  # (S, intermediate_dim)

    # Select down projection weights and biases for selected samples
    selected_weights = self.down_proj[expert_ids]
    selected_biases = self.down_proj_bias[expert_ids] if self.has_bias else None

    # --- Down projection per expert (batched) ---
    proj_out = _batched_linear(
        proj_out, selected_weights, bias=selected_biases, is_transposed=self.is_transposed
    )  # (S, hidden_dim)

    # Apply optional post expert norm
    if self.has_post_expert_norm:
        proj_out = self._apply_post_expert_norm(proj_out, expert_ids)

    # Apply routing weights
    if sentinel_mask is not None:
        # Zero weights already drop these from the output; the mask keeps them out of the router gradient.
        sample_weights = sample_weights.masked_fill(sentinel_mask, 0.0)

    final_hidden_states = _weighted_sum(
        proj_out.view(num_tokens, num_top_k, hidden_dim), sample_weights.view(num_tokens, num_top_k)
    )

    return final_hidden_states.to(hidden_states.dtype)


# torch.compiler.disable does not work with fullgraph=True, so we implement a custom operator to opaque this function.
# This is not "free compilation compatibility" because now inductor won't be able to optimize matmuls inside the loop,
# but since the matmuls here have dynamic shapes, inductor wouldn't have been able to optimize them anyway.
def _grouped_mm_fallback(input: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """
    Fallback grouped matrix multiplication used when `torch.nn.functional.grouped_mm` and `torch._grouped_mm`
    are unavailable or incompatible with `torch.compile` (e.g. non-bfloat16 weights).

    Args:
        input (`torch.Tensor`): Input of shape (S, input_dim), sorted by expert id.
        weight (`torch.Tensor`): Expert weights of shape (num_experts, input_dim, output_dim).
        offs (`torch.Tensor`): Cumulative token counts per expert of shape (num_experts,).
    Returns:
        `torch.Tensor`: Output of shape (S, output_dim).
    """
    output = torch.zeros(input.size(0), weight.size(2), device=input.device, dtype=input.dtype)  # (S, output_dim)

    start = 0
    # single cpu<->gpu sync point here,
    # avoids multiple syncs inside the loop
    for i, end in enumerate(offs.tolist()):
        if start == end:
            continue
        torch.mm(input[start:end], weight[i], out=output[start:end])
        start = end

    return output


def _grouped_mm_fallback_fake(input: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Shape/dtype inference stub for `_grouped_mm_fallback` required by `torch.compile`."""
    assert input.dim() == 2, f"input must be 2D (S, input_dim), got shape {tuple(input.shape)}"
    assert weight.dim() == 3, (
        f"weight must be 3D (num_experts, input_dim, output_dim), got shape {tuple(weight.shape)}"
    )
    assert offs.dim() == 1, f"offs must be 1D (num_experts,), got shape {tuple(offs.shape)}"
    assert offs.size(0) == weight.size(0), f"offs length {offs.size(0)} must match number of experts {weight.size(0)}"
    assert input.size(1) == weight.size(1), (
        f"input_dim mismatch: input has {input.size(1)}, weight has {weight.size(1)}"
    )
    assert offs.dtype in (torch.int32, torch.int64), f"offs must be an integer tensor, got {offs.dtype}"
    return torch.empty(input.size(0), weight.size(2), device=input.device, dtype=input.dtype)


def _grouped_mm_fallback_setup_context(ctx, inputs, output):
    """Saves input and weight for backward; offs is stored directly as it is a non-differentiable integer tensor."""
    ctx.save_for_backward(inputs[0], inputs[1])
    ctx.offs = inputs[2]


def _grouped_mm_fallback_bwd(
    input: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward implementation for the grouped matmul fallback."""
    grad_input = torch.zeros_like(input)
    grad_weight = torch.zeros_like(weight)

    start = 0
    # single cpu<->gpu sync point here,
    # avoids multiple syncs inside the loop
    for i, end in enumerate(offs.tolist()):
        if start == end:
            continue
        torch.mm(grad_output[start:end], weight[i].T, out=grad_input[start:end])
        torch.mm(input[start:end].T, grad_output[start:end], out=grad_weight[i])
        start = end

    return grad_input, grad_weight


def _grouped_mm_fallback_backward_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shape/dtype inference for the backward custom operator."""
    return torch.empty_like(input), torch.empty_like(weight)


def _grouped_mm_fallback_backward(ctx, grad_output):
    """Backward pass for `_grouped_mm_fallback`."""
    input, weight = ctx.saved_tensors
    grad_input, grad_weight = torch.ops.transformers.grouped_mm_fallback_backward(input, weight, ctx.offs, grad_output)
    return grad_input, grad_weight, None


if is_torch_available():
    # pytorch's grouped_mm fallback, on GPUs without its native kernel, performs a gpu-cpu copy which crashes
    # during cuda graph capture
    # refs: https://github.com/pytorch/pytorch/issues/169970 and
    # https://github.com/pytorch/pytorch/blob/4ed92da2b06e56c792f27e5b31f389beffe0b7e1/aten/src/ATen/native/GroupedMMUtils.h#L188-L193
    _grouped_mm_fallback_kwargs = (
        {"tags": (torch.Tag.cudagraph_unsafe,)} if hasattr(torch.Tag, "cudagraph_unsafe") else {}
    )
    torch.library.custom_op(
        "transformers::grouped_mm_fallback",
        _grouped_mm_fallback,
        mutates_args=(),
        schema="(Tensor input, Tensor weight, Tensor offs) -> Tensor",
        **_grouped_mm_fallback_kwargs,
    )
    torch.library.register_fake("transformers::grouped_mm_fallback", _grouped_mm_fallback_fake)
    torch.library.register_autograd(
        "transformers::grouped_mm_fallback",
        _grouped_mm_fallback_backward,
        setup_context=_grouped_mm_fallback_setup_context,
    )
    # extra bwd registration to make autograd avoid looking into the experts loop
    torch.library.custom_op(
        "transformers::grouped_mm_fallback_backward",
        _grouped_mm_fallback_bwd,
        mutates_args=(),
        schema="(Tensor input, Tensor weight, Tensor offs, Tensor grad_output) -> (Tensor, Tensor)",
        **_grouped_mm_fallback_kwargs,
    )
    torch.library.register_fake(
        "transformers::grouped_mm_fallback_backward",
        _grouped_mm_fallback_backward_fake,
    )
    # torch's own grouped_mm syncs the same way on GPUs without its native kernel (bf16 on Hopper and Blackwell
    # datacenter only), tagged once CUDA is initialized
    if hasattr(torch.Tag, "cudagraph_unsafe") and hasattr(torch.ops.aten, "_grouped_mm"):

        def _tag_torch_grouped_mm():
            native = torch.version.hip is None and all(
                torch.cuda.get_device_capability(i)[0] in (9, 10) for i in range(torch.cuda.device_count())
            )
            tags = torch.ops.aten._grouped_mm.default.tags
            if not native and torch.Tag.cudagraph_unsafe not in tags:
                tags.append(torch.Tag.cudagraph_unsafe)

        torch.cuda._lazy_call(_tag_torch_grouped_mm)


def _can_use_grouped_mm(input: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> bool:
    """
    Check if torch.nn.functional.grouped_mm or torch._grouped_mm can be used based on availability and compatibility with torch.compile.

    Args:
        input (`torch.Tensor`):
            Input tensor of shape (S, input_dim).
        weight (`torch.Tensor`):
            Weight tensor of shape (num_experts, input_dim, output_dim).
        offs (`torch.Tensor`):
            Offsets tensor indicating the boundaries of each group in the input tensor.
    Returns:
        `bool`: True if grouped_mm can be used, False otherwise.
    """
    # On TPU, `grouped_mm` is lowered natively in eager and under torch.compile for every dtype, so none
    # of the inductor / CPU restrictions below apply.
    if weight.device.type == "tpu":
        return hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")

    # accept_dev=True is necessary for "+cpu"/"+xpu" etc.
    if (
        (is_torchdynamo_compiling() and weight.dtype != torch.bfloat16)
        or weight.device.type == "cpu"
        and is_torch_less_or_equal("2.10.0", accept_dev=True)
        and (weight.data_ptr() % 16 != 0 or input.data_ptr() % 16 != 0)
        or weight.device.type == "cpu"
        and is_torch_less_or_equal("2.8.0", accept_dev=True)
    ):
        # We cannot use torch.grouped_mm and have to fall back when:
        # 1. torch.grouped_mm is not supported in torch.compile / inductor with dtypes other than bf16
        # 2. on CPU with torch <= 2.10, the kernel requires 16 bytes alignment, which is not guaranteed for
        #    tensors loaded using memmap (e.g. safetensors lazy loading)
        # 3. on CPU with torch <= 2.8, torch._grouped_mm has no CPU kernel at all (raises NotImplementedError)
        #    issue: https://github.com/pytorch/pytorch/issues/172440
        return False

    # On CUDA, `grouped_mm` availability also depends on GPU compute capability:
    # `torch.nn.functional.grouped_mm` in torch>=2.10 and `torch._grouped_mm` in torch>=2.9 support SM80+
    # but older `torch._grouped_mm` in torch<=2.8 is Hopper-only (SM90, compute capability 9.x).
    if weight.device.type == "cuda":
        if hasattr(torch.nn.functional, "grouped_mm"):
            return torch.cuda.get_device_capability(weight.device) >= (8, 0)
        if hasattr(torch, "_grouped_mm"):
            if is_torch_greater_or_equal("2.9", accept_dev=True):
                return torch.cuda.get_device_capability(weight.device) >= (8, 0)
            else:
                return torch.cuda.get_device_capability(weight.device)[0] == 9

        return False

    return hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")


def _grouped_mm(
    input: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Grouped matrix multiplication dispatcher that uses torch.nn.functional.grouped_mm if available, else falls back to torch._grouped_mm.

    Args:
        input (`torch.Tensor`):
            Input tensor of shape (S, input_dim).
        weight (`torch.Tensor`):
            Weight tensor of shape (num_experts, input_dim, output_dim).
        offs (`torch.Tensor`):
            Offsets tensor indicating the boundaries of each group in the input tensor.
    Returns:
        `torch.Tensor`: Output tensor of shape (S, output_dim).
    """

    if _can_use_grouped_mm(input, weight, offs):
        # torch.nn.functional.grouped_mm and torch._grouped_mm are not autocast-enabled,
        # when autocast is enabled we can end up with intermediate tensors in fp32 (e.g. LayerNorm output) and weight tensors in bf16
        # In that case we need to cast the input to the weight dtype to avoid dtype mismatch errors.
        # See: https://github.com/pytorch/pytorch/issues/174763
        if hasattr(torch.nn.functional, "grouped_mm"):
            return torch.nn.functional.grouped_mm(input.to(weight.dtype), weight, offs=offs)
        elif hasattr(torch, "_grouped_mm"):
            return torch._grouped_mm(input.to(weight.dtype), weight, offs=offs)

    return torch.ops.transformers.grouped_mm_fallback(input.to(weight.dtype), weight, offs=offs)


def _grouped_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    bias: torch.Tensor | None = None,
    is_transposed: bool = False,
) -> torch.Tensor:
    """Grouped linear layer supporting optional bias and transposed weights.

    Args:
        input (`torch.Tensor`):
            Input tensor of shape (S, input_dim).
        weight (`torch.Tensor`):
            Weight tensor of shape (num_experts, input_dim, output_dim) if `is_transposed`,
            else of shape (num_experts, output_dim, input_dim).
        offs (`torch.Tensor`):
            Offsets tensor indicating the boundaries of each group in the input tensor.
        bias (`torch.Tensor`, *optional*):
            Bias tensor of shape (num_experts, output_dim). Default is `None`.
        is_transposed (`bool`, *optional*, defaults to `False`):
            Whether the weight tensor is transposed.
    Returns:
        `torch.Tensor`: Output tensor of shape (S, output_dim).
    """
    if _is_torchao_tensor(weight) and not (
        _torchao_supports_op(weight, torch.ops.aten._grouped_mm.default)
        and (is_transposed or _torchao_supports_op(weight, torch.ops.aten.transpose.int))
    ):
        out = _torchao_grouped_linear(input, weight, offs=offs, is_transposed=is_transposed)
    elif is_transposed:
        # (S, input_dim) @ grouped (num_experts, input_dim, output_dim) -> (S, output_dim)
        out = _grouped_mm(input, weight, offs=offs)
    else:
        # (S, input_dim) @ grouped (num_experts, output_dim, input_dim).T -> (S, output_dim)
        out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)

    if bias is not None:
        # We should be able to pass bias to the grouped_mm call, but it's not yet supported.
        out.add_(bias)

    return out


def grouped_mm_experts_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    device = hidden_states.device
    num_top_k = top_k_index.size(-1)
    num_tokens = hidden_states.size(0)
    hidden_dim = hidden_states.size(-1)

    # S is the number of selected tokens-experts pairs (S = num_tokens * num_top_k)
    sample_weights = top_k_weights.reshape(-1)  # (S,)
    expert_ids = top_k_index.reshape(-1)  # (S,)

    # Sort by expert for grouped processing
    expert_ids_g, perm = torch.sort(expert_ids)
    selected_hidden_states_g = hidden_states[perm // num_top_k]

    # Compute offsets for grouped_mm
    # using histc instead of bincount to avoid cuda graph issues
    # With deterministic algorithms, CPU only supports float input, CUDA only supports int input.
    # torch.histc() does not support integer dtypes on CPU and MPS.
    histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
    tokens_per_expert = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    # EP sentinel handling: leave `expert_ids` unclamped so the sort pushes sentinels to the tail,
    # `histc(max=num_experts-1)` drops them from `tokens_per_expert`, and grouped_mm skips rows
    # beyond `offsets[-1]` — sentinels cost no real GEMM compute. The kernel leaves sentinel-tail
    # rows of its output uninit (both fwd output and bwd `d_input`), but ONE pre-mask + ONE
    # post-mask covers the whole forward — no per-grouped_mm masking is needed, because
    # intermediate sentinel-row NaN is only ever consumed by the next grouped_mm, which itself
    # only reads rows `< offsets[-1]`:
    #   - fwd post-mask on `weighted_out`: kills `proj_out[sentinel] * 0 = NaN * 0 = NaN`
    #     before the per-token reduction sums it.
    #   - bwd pre-mask on `selected_hidden_states_g`: its `masked_fill_` backward zeros sentinel
    #     rows of `d_selected_hidden_states_g` after the up grouped_mm bwd writes them as
    #     uninit, and before the gather's scatter-add pushes them into `d_hidden_states`.
    # In-place clamp on `expert_ids_g` keeps the per-row bias gather in-bounds (bias added at
    # sentinel positions falls in rows the kernel skips, so harmless). Safe to mutate now —
    # nothing downstream needs the sentinel info from `expert_ids_g` itself.
    sentinel_mask = None
    if self._is_expert_parallel:
        sentinel_mask = (expert_ids_g >= self.num_experts).unsqueeze(-1)
        expert_ids_g.clamp_(max=self.num_experts - 1)

    # Select expert weights and biases
    # NOTE: We keep all experts here and rely on offsets to target the active ones.
    # I have already implemented a version that only passes the active experts, but
    # to do so I had to use torch.unique which breaks the graph capture (data-dependent).
    # Also there were no speedup gains from it in my experiments, even in eager mode.
    # NOTE: The grouped_mm kernel only targets the active experts / tokens via the offsets
    if self.has_gate:
        selected_weights = self.gate_up_proj
        selected_biases = self.gate_up_proj_bias[expert_ids_g] if self.has_bias else None
    else:
        selected_weights = self.up_proj
        selected_biases = self.up_proj_bias[expert_ids_g] if self.has_bias else None

    # Pre-mask (bwd path).
    if sentinel_mask is not None:
        selected_hidden_states_g.masked_fill_(sentinel_mask, 0.0)

    # --- Up projection per expert (grouped) ---
    proj_out = _grouped_linear(
        selected_hidden_states_g, selected_weights, offsets, bias=selected_biases, is_transposed=self.is_transposed
    )  # (S, 2 * intermediate_dim) or  (S, intermediate_dim) depending on whether we have gating

    # Zero the sentinel-tail rows the kernel left uninitialized (fwd output and bwd `d_input`).
    if sentinel_mask is not None:
        proj_out = proj_out.masked_fill(sentinel_mask, 0.0)

    # Apply gating or activation
    if self.has_gate:
        # for gated experts we apply the custom/default gating mechanism
        proj_out = self._apply_gate(proj_out)  # (S, intermediate_dim)
    else:
        # for non-gated experts we just apply the activation function
        proj_out = self.act_fn(proj_out)  # (S, intermediate_dim)

    # Select down projection weights and biases
    selected_weights = self.down_proj
    selected_biases = self.down_proj_bias[expert_ids_g] if self.has_bias else None

    # --- Down projection per expert (grouped) ---
    proj_out = _grouped_linear(
        proj_out, selected_weights, offsets, bias=selected_biases, is_transposed=self.is_transposed
    )  # (S, hidden_dim)

    # Same: zero the uninitialized sentinel-tail rows.
    if sentinel_mask is not None:
        proj_out = proj_out.masked_fill(sentinel_mask, 0.0)

    # Apply optional post expert norm
    if self.has_post_expert_norm:
        proj_out = self._apply_post_expert_norm(proj_out, expert_ids_g)

    # Restore original order
    proj_out = _unsort(proj_out, perm)  # (S, hidden_dim)

    final_hidden_states = _weighted_sum(
        proj_out.view(num_tokens, num_top_k, hidden_dim), sample_weights.view(num_tokens, num_top_k)
    )

    return final_hidden_states.to(hidden_states.dtype)


def auto_experts_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """`batched_mm` or `grouped_mm`, whichever is faster on these tokens (see `get_best_experts_implementation`)."""
    if get_best_experts_implementation(self, hidden_states, top_k_index) == "batched_mm":
        return batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    return grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)


class ExpertsInterface(GeneralInterface):
    """Interface for registering custom experts forward functions."""

    _global_mapping = {
        "auto": auto_experts_forward,
        "deepgemm": deepgemm_bf16_experts_forward,
        "batched_mm": batched_mm_experts_forward,
        "grouped_mm": grouped_mm_experts_forward,
        "sonicmoe": sonicmoe_experts_forward,
    }

    def get_interface(self, experts_implementation: str, default: Callable) -> Callable:
        """Return the requested `experts_implementation`. Also strictly check its validity, and raise if invalid."""
        if experts_implementation is None:
            logger.warning_once(
                "You tried to access the `ExpertsInterface` with a `config._experts_implementation` set to `None`. This "
                "is expected if you use an Expert Module as a standalone Module. If this is not the case, something went "
                "wrong with the dispatch of `config._experts_implementation`"
            )
        elif experts_implementation != "eager" and experts_implementation not in self:
            raise KeyError(
                f"`{experts_implementation}` is not a valid experts implementation registered in the `ExpertsInterface`"
            )
        return super().get(experts_implementation, default)


ALL_EXPERTS_FUNCTIONS = ExpertsInterface()


@lru_cache
def _cuda_strategy(device: torch.device) -> tuple[float, bool]:
    """
    NVIDIA GPUs: memory bandwidth (bytes/s) from the memory clock (kHz) at double data rate, and a native grouped
    matmul kernel on Hopper and Blackwell datacenter GPUs. Bandwidth is 0 on torch < 2.10, which doesn't report it.
    """
    properties = torch.cuda.get_device_properties(device)
    bandwidth = 2 * getattr(properties, "memory_clock_rate", 0) * 1e3 * getattr(properties, "memory_bus_width", 0) / 8
    return bandwidth, torch.cuda.get_device_capability(device)[0] in (9, 10)


@lru_cache
def _rocm_strategy(device: torch.device) -> tuple[float, bool]:
    """
    AMD GPUs: memory bandwidth (bytes/s) from the memory clock (kHz), which ROCm reports at half the data rate, at a
    quarter for HBM3 (MI300 and later, compute capability 9.4+) and at a sixteenth for GDDR6 (discrete Radeon, 10.0+).
    No native grouped matmul kernel by default.
    """
    properties = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    transfers_per_clock = 2
    if capability >= (10, 0) and not properties.is_integrated:
        transfers_per_clock = 16
    elif (9, 4) <= capability < (10, 0):
        transfers_per_clock = 4
    # 0 on torch < 2.10, which doesn't report them
    clock_rate = getattr(properties, "memory_clock_rate", 0)
    bus_width = getattr(properties, "memory_bus_width", 0)
    bandwidth = transfers_per_clock * clock_rate * 1e3 * bus_width / 8
    return bandwidth, False


@lru_cache
def _xpu_strategy(device: torch.device) -> tuple[float, bool]:
    """
    Intel GPUs: memory bandwidth (bytes/s) from the memory clock (MHz), 0 on torch < 2.11 which doesn't report it.
    No native grouped matmul kernel. The clock is already the data rate, but Level Zero reports the address bits (64)
    as the bus width (192 on the B60): the x2 offsets part of that, 304 against 456 GB/s.
    """
    properties = torch.xpu.get_device_properties(device)
    bandwidth = 2 * getattr(properties, "memory_clock_rate", 0) * 1e6 * getattr(properties, "memory_bus_width", 0) / 8
    return bandwidth, False


# Per device type: its memory bandwidth and whether `grouped_mm` runs a native kernel there (in bf16)
_DEVICE_STRATEGIES = {"cuda": _cuda_strategy, "rocm": _rocm_strategy, "xpu": _xpu_strategy}


def get_best_experts_implementation(
    experts: torch.nn.Module, hidden_states: torch.Tensor, top_k_index: torch.Tensor
) -> Literal["batched_mm", "grouped_mm"]:
    """
    The faster of `batched_mm` and `grouped_mm` on these tokens, by their estimated latency for a decoder layer:
    - `batched_mm` for few tokens and small experts, where its fewer kernel launches outweigh its expert copies
    - `grouped_mm` with gradients
    - `grouped_mm` when traced (`torch.export`, `torch.jit`, `torch.fx`)

    Both are bound by bytes and kernel launches:
    - `batched_mm` copies one expert per token and top-k slot and reads the copies back (~3 x tokens x top-k x expert
      bytes), but launches only 9 kernels and never syncs, so the host queues the next kernels while the GPU runs:
      a layer costs max(host, GPU).
    - `grouped_mm` reads each expert hit once and launches 20 kernels. Without a native kernel (only Hopper and
      Blackwell datacenter GPUs have one, in bf16, and ROCm doesn't by default) torch loops over the experts hit and
      syncs with the host, so host and GPU times add up. FP8 experts run a Triton kernel instead, which doesn't sync.

    The rest of the layer launches ~64 kernels. Latencies are estimated from the device's memory bandwidth and launch
    costs measured on several hosts and GPUs: a misestimate only moves the crossover, both implementations are exact.
    Before any estimate, a CUDA graph capture (which a sync breaks) forces `batched_mm` when `grouped_mm` syncs, and
    gradients, tracing or compilation (with no host work left to save) force `grouped_mm`.
    """
    weight = experts.gate_up_proj if experts.has_gate else experts.up_proj
    if _is_torchao_tensor(weight) or _is_torchao_tensor(experts.down_proj):
        return "grouped_mm"
    device_type = get_device_type(weight.device)
    if device_type not in _DEVICE_STRATEGIES:
        return "grouped_mm"

    bandwidth, native_grouped_mm = _DEVICE_STRATEGIES[device_type](weight.device)
    dtype = weight.dtype
    grouped_mm_syncs = dtype.itemsize > 1 and not (native_grouped_mm and dtype == torch.bfloat16)
    if grouped_mm_syncs and is_cuda_stream_capturing():
        return "batched_mm"
    # `batched_mm`'s backward would keep the copies, and traced it would copy them at prefill sizes too
    compiling = is_torchdynamo_compiling() and not grouped_mm_syncs
    if is_training(hidden_states, weight) or is_exporting(hidden_states) or compiling or bandwidth == 0:
        return "grouped_mm"

    num_tokens, top_k, num_experts = hidden_states.shape[0], top_k_index.shape[-1], weight.shape[0]
    # Biases and scales are negligible next to the projections
    expert_bytes = (weight.numel() + experts.down_proj.numel()) * dtype.itemsize / num_experts
    # Experts hit by tokens routed uniformly
    experts_hit = num_experts * (1 - (1 - top_k / num_experts) ** num_tokens)

    # ~12 us per kernel launched from Python, ~7 us per expert hit from torch's C++ loop (measured: 9-16 us). FP8 models
    # launch Triton kernels for their linears and experts, ~30 us each (measured: 26-35 us)
    launch_latency = 30e-6 if dtype.itemsize == 1 else 12e-6
    batched_latency = max((64 + 9) * launch_latency, 3 * num_tokens * top_k * expert_bytes / bandwidth)
    grouped_gpu_latency = experts_hit * expert_bytes / bandwidth
    if grouped_mm_syncs:
        grouped_latency = (64 + 18) * launch_latency + 2.5 * experts_hit * 7e-6 + grouped_gpu_latency
    else:
        grouped_latency = max((64 + 20) * launch_latency, grouped_gpu_latency)
    return "batched_mm" if batched_latency < grouped_latency else "grouped_mm"


def _default_apply_gate(self, gate_up_out: torch.Tensor) -> torch.Tensor:
    """
    Default gating mechanism: splits the gate_up_out into gate and up parts,
    applies the activation function to the gate part, and multiplies it with the up part.
    Args:
        gate_up_out (`torch.Tensor`):
            The output tensor from the gate and up projection of shape (S, 2 * intermediate_dim).
    Returns:
        `torch.Tensor`: The gated output tensor of shape (S, intermediate_dim).
    """
    gate, up = gate_up_out.chunk(2, dim=-1)  # (S, intermediate_dim)
    return self.act_fn(gate) * up  # (S, intermediate_dim)


def use_experts_implementation(
    experts_class: type[torch.nn.Module] | None = None,
    *,
    experts_interface: ExpertsInterface = ALL_EXPERTS_FUNCTIONS,
    is_concatenated: bool = True,
    is_transposed: bool = False,
    has_bias: bool = False,
    has_gate: bool = True,
    has_post_expert_norm: bool = False,
) -> type[torch.nn.Module]:
    """Decorator to modify experts class to support different experts implementations.

    Args:
        experts_class (`type[torch.nn.Module]`, *optional*):
            The experts class to modify. If not provided, returns a decorator that can be applied to the class.
        experts_interface (`ExpertsInterface`, *optional*, defaults to `ALL_EXPERTS_FUNCTIONS`):
            The experts interface to use for dispatching the forward method.
        is_concatenated (`bool`, *optional*, defaults to `True`):
            Whether the expert weights are stored in concatenated layout [gate;up]
            or interleaved layout [gate0, up0, gate1, up1, ...].
        is_transposed (`bool`, *optional*, defaults to `False`):
            Whether the expert weights are stored in transposed format.
        has_bias (`bool`, *optional*, defaults to `False`):
            Whether the expert layers include bias terms or not.
        has_gate (`bool`, *optional*, defaults to `True`):
            Whether the experts use a gating mechanism or not.
            Whether it has gate_up_proj weights or just up_proj weights.
        has_post_expert_norm (`bool`, *optional*, defaults to `False`):
            Whether a post norm is applied after each expert application (up (-> gate) -> down), with the
            class's `_apply_post_expert_norm(proj_out, expert_ids)`.

    Returns:
        `type[torch.nn.Module]`: The modified experts class.
    """

    def wrapper(experts_class: type[torch.nn.Module]) -> type[torch.nn.Module]:
        original_init = experts_class.__init__
        original_forward = experts_class.forward

        @wraps(original_init)
        def __init__(self, config, *args, **kwargs):
            original_init(self, config, *args, **kwargs)
            self.config = config
            self.has_gate = has_gate
            self.has_bias = has_bias
            self.has_post_expert_norm = has_post_expert_norm
            self.is_transposed = is_transposed
            self.is_concatenated = is_concatenated
            self._is_expert_parallel = False

        @wraps(original_forward)
        def forward(self, *args, **kwargs):
            experts_forward = experts_interface.get_interface(self.config._experts_implementation, original_forward)
            return experts_forward(self, *args, **kwargs)

        if not hasattr(experts_class, "_apply_gate"):
            experts_class._apply_gate = _default_apply_gate

        experts_class.__init__ = __init__
        experts_class.forward = forward
        return experts_class

    if experts_class is not None:
        return wrapper(experts_class)

    return wrapper
