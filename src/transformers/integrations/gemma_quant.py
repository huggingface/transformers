# Copyright 2026 Google LLC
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

"""Quantized layers for Gemma: INT2/4/8 packed-weight Linear, Embedding, and MoE Experts,
plus SRQ (Static Range Quantization) activation rounding and Hub kernel dispatch."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..activations import ACT2FN
from ..utils import logging
from ..utils.import_utils import (
    is_kernels_available,
    is_rocm_platform,
    is_torchdynamo_compiling,
    is_triton_available,
    maybe_import_error,
)
from .hub_kernels import _MISSING_KERNELS_MESSAGE, _kernels_enabled, lazy_load_kernel


logger = logging.get_logger(__name__)


@torch._dynamo.assume_constant_result
def is_gemma_quant_kernels_loadable(raise_error: bool = False) -> bool:
    """Whether `gemma-quant-kernels` can be loaded in this environment: `kernels` installed, Hub kernels
    enabled (`USE_HUB_KERNELS`), CUDA on an NVIDIA GPU, and `triton` available.

    With `raise_error=True` (used by the loader) it re-raises the specific `ImportError` instead of
    returning `False`.

    `@assume_constant_result` makes dynamo evaluate this once at trace time and inline the bool, so it
    stays compile-safe if called from a compiled region.
    """
    if not is_kernels_available():
        return maybe_import_error(
            f"gemma-quant-kernels unavailable: {_MISSING_KERNELS_MESSAGE}",
            raise_error=raise_error,
        )
    if not _kernels_enabled():
        return maybe_import_error(
            "gemma-quant-kernels is disabled because `USE_HUB_KERNELS` is disabled.",
            raise_error=raise_error,
        )
    if is_rocm_platform() or not torch.cuda.is_available():
        return maybe_import_error(
            "gemma-quant-kernels requires CUDA on an NVIDIA GPU.",
            raise_error=raise_error,
        )
    if not is_triton_available():
        return maybe_import_error(
            "gemma-quant-kernels requires `triton`.",
            raise_error=raise_error,
        )
    return True


@dataclass(frozen=True)
class GemmaQuantKernels:
    """Entry points exposed by the `gemma-quant-kernels` Hub kernel."""

    lowbit_gemm: Callable
    grouped_lowbit_gemm: Callable


# Cache the loaded kernel but not failures: re-checking each call is cheap and intended, since the env
# can change between attempts. A module global (not `@functools.cache`) avoids Dynamo warning about
# tracing a cache-wrapped function on every compile.
_GEMMA_QUANT_KERNELS: GemmaQuantKernels | None = None


@torch._dynamo.allow_in_graph
def _load_gemma_quant_kernels() -> None:
    """Load `gemma-quant-kernels` once into the `_GEMMA_QUANT_KERNELS` module global.

    `@allow_in_graph` makes `torch.compile` treat the untraceable hub download + dynamic import as a
    single opaque node instead of tracing into it; it returns `None` (proxyable) and populates the
    global, which `load_gemma_quant_kernels` then returns.

    Under NO circumstances may this function return a value: an `@allow_in_graph` fx node's return
    must be proxyable, and returning the bundle (e.g. from the warm-cache short-circuit) breaks
    `torch.compile` with `Unsupported: torch.* op returned non-Tensor`.

    Raises `ImportError` if CUDA/hardware requirements are not met, or if the kernel or required
    symbols are not found.
    """
    global _GEMMA_QUANT_KERNELS
    if _GEMMA_QUANT_KERNELS is not None:
        return
    is_gemma_quant_kernels_loadable(raise_error=True)
    kernel = lazy_load_kernel("gemma-quant-kernels")
    if kernel is None:
        raise ImportError(
            "Failed to load the gemma-quant-kernels kernel — check that `gemma-quant-kernels` "
            "has a build matching the current torch/CUDA."
        )

    lowbit_gemm = getattr(kernel, "lowbit_gemm", None)
    grouped_lowbit_gemm = getattr(kernel, "grouped_lowbit_gemm", None)

    missing = [
        name
        for name, attr in [
            ("lowbit_gemm", lowbit_gemm),
            ("grouped_lowbit_gemm", grouped_lowbit_gemm),
        ]
        if attr is None
    ]
    if missing:
        raise ImportError(
            f"gemma-quant-kernels is missing required symbols: {', '.join(missing)}. {_MISSING_KERNELS_MESSAGE}"
        )

    _GEMMA_QUANT_KERNELS = GemmaQuantKernels(
        lowbit_gemm=lowbit_gemm,
        grouped_lowbit_gemm=grouped_lowbit_gemm,
    )


def load_gemma_quant_kernels() -> GemmaQuantKernels:
    _load_gemma_quant_kernels()
    assert _GEMMA_QUANT_KERNELS is not None
    return _GEMMA_QUANT_KERNELS


def apply_srq(x: torch.Tensor, scale: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Apply Static Range Quantization rounding and clipping (in x's dtype).

    A `scale` of 0 means the layer is uncalibrated, in which case this is a no-op. The guard uses
    `torch.where` rather than `scale.item()` so it stays on-device and `torch.compile`-friendly (an
    `.item()` would force a host-device sync and break `fullgraph=True`).
    """
    scale = scale.to(x.dtype)
    max_value = 2 ** (bits - 1) - 1
    min_value = -max_value - 1
    calibrated = scale != 0
    safe_scale = torch.where(calibrated, scale, torch.ones_like(scale))
    x_q = torch.clamp(torch.round(x / safe_scale), float(min_value), float(max_value)) * safe_scale
    return torch.where(calibrated, x_q, x)


def _unpack_int4(packed: torch.Tensor, original_width: int) -> torch.Tensor:
    """Unpack int4 values from uint8 storage. Two values per byte.

    Each byte: low nibble = first value, high nibble = second value.
    Values are stored unsigned in [0, 15] and shifted to signed [-8, 7].
    Cast to uint8 first so the right shift is logical, not arithmetic.
    """
    packed = packed.to(torch.uint8)
    low = (packed & 0x0F).to(torch.int8) - 8
    high = (packed >> 4).to(torch.int8) - 8
    interleaved = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], -1)
    return interleaved[..., :original_width]


def _unpack_int2(packed: torch.Tensor, original_width: int) -> torch.Tensor:
    """Unpack int2 values from uint8 storage. Four values per byte.

    Bits [1:0]/[3:2]/[5:4]/[7:6] hold values 0..3 each, shifted to signed [-2, 1].
    """
    packed = packed.to(torch.uint8)
    v0 = (packed & 0x03).to(torch.int8) - 2
    v1 = ((packed >> 2) & 0x03).to(torch.int8) - 2
    v2 = ((packed >> 4) & 0x03).to(torch.int8) - 2
    v3 = (packed >> 6).to(torch.int8) - 2
    interleaved = torch.stack([v0, v1, v2, v3], dim=-1).reshape(*packed.shape[:-1], -1)
    return interleaved[..., :original_width]


class QuantizedLinear(nn.Linear):
    """Linear layer with INT2/4/8 packed weights and SRQ activation rounding."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        num_bits: int = 8,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.num_bits = num_bits

        # int2/int4 packed in uint8 (4 / 2 values per byte); int8 stored directly.
        # Replace the inherited fp32 weight with packed-int storage.
        if num_bits == 2:
            packed_in = (in_features + 3) // 4
            weight_storage = torch.empty(out_features, packed_in, dtype=torch.uint8)
        elif num_bits == 4:
            packed_in = (in_features + 1) // 2
            weight_storage = torch.empty(out_features, packed_in, dtype=torch.uint8)
        else:
            weight_storage = torch.empty(out_features, in_features, dtype=torch.int8)
        self.weight = nn.Parameter(weight_storage, requires_grad=False)
        self.weight_scale = nn.Parameter(torch.ones(out_features, 1, dtype=torch.float32))
        # SRQ activation scales — optional, loaded from checkpoint. 0 means uncalibrated, in which
        # case `apply_srq` is a no-op, so `forward` can apply it unconditionally.
        self.input_activation_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.output_activation_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def _dequantize_weights(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Dequantize weights (handles int2/int4/int8 storage). If `dtype` is given,
        the math runs in that dtype; otherwise int×fp32 promotion gives fp32."""
        if self.num_bits == 2:
            int_weights = _unpack_int2(self.weight, self.in_features)
        elif self.num_bits == 4:
            int_weights = _unpack_int4(self.weight, self.in_features)
        else:
            int_weights = self.weight
        if dtype is None:
            return int_weights * self.weight_scale
        return int_weights.to(dtype) * self.weight_scale.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = apply_srq(x, self.input_activation_scale)
        if x.is_cuda and self.weight.is_cuda and self.num_bits in (2, 4, 8) and is_gemma_quant_kernels_loadable():
            try:
                out = load_gemma_quant_kernels().lowbit_gemm(
                    x, self.weight, self.weight_scale, self.bias, num_bits=self.num_bits
                )
            except ImportError as e:
                if not is_torchdynamo_compiling():
                    logger.warning_once(
                        f"`gemma-quant-kernels` could not be loaded ({e}); falling back to eager PyTorch "
                        "dequantization. Set `USE_HUB_KERNELS=0` to skip loading the Hub kernel."
                    )
                out = F.linear(x, self._dequantize_weights(x.dtype), self.bias)
        else:
            out = F.linear(x, self._dequantize_weights(x.dtype), self.bias)
        return apply_srq(out, self.output_activation_scale)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, num_bits={self.num_bits}"
        )


class QuantizedEmbedding(nn.Module):
    """Embedding with INT2/4/8 packed table, per-row dequant scale, and architectural embed_scale.

    Does NOT subclass `nn.Embedding` because the packed-int storage isn't a usable
    embedding table on its own: indexing `.embedding_quantized[idx]` returns packed
    bytes, not a row of size `embedding_dim`. Callers expect `embed_tokens.weight[idx, :]`
    to return the *dequantized* row, so we expose `weight` as a property (below)
    that returns the dequantized table on demand.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        output_dtype: torch.dtype,
        embed_scale: float = 1.0,
        num_bits: int = 8,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.scalar_embed_scale = embed_scale
        self.num_bits = num_bits
        self.output_dtype = output_dtype

        # int2/int4 packed in uint8 (4 / 2 values per byte); int8 stored directly.
        if num_bits == 2:
            packed_dim = (embedding_dim + 3) // 4
            embed_storage = torch.empty(num_embeddings, packed_dim, dtype=torch.uint8)
        elif num_bits == 4:
            packed_dim = (embedding_dim + 1) // 2
            embed_storage = torch.empty(num_embeddings, packed_dim, dtype=torch.uint8)
        else:
            embed_storage = torch.empty(num_embeddings, embedding_dim, dtype=torch.int8)
        self.embedding_quantized = nn.Parameter(embed_storage, requires_grad=False)
        self.embedding_scale = nn.Parameter(torch.ones(num_embeddings, 1, dtype=torch.float32))

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized embedding table (no architectural `embed_scale` applied).

        Mirrors `nn.Embedding.weight` so callers can do `weight[idx, :]` and get
        the same unscaled row they'd get from a non-quantized embedding.
        """
        return self._dequantize_weights(self.embedding_quantized, self.embedding_scale)

    def _dequantize_weights(self, quant_rows: torch.Tensor, scale_rows: torch.Tensor) -> torch.Tensor:
        """Unpack int2/int4/int8 + apply per-row block-wise dequantization scale."""
        if self.num_bits == 4:
            int_rows = _unpack_int4(quant_rows, self.embedding_dim)
        elif self.num_bits == 2:
            int_rows = _unpack_int2(quant_rows, self.embedding_dim)
        else:
            int_rows = quant_rows

        block_size = self.embedding_dim // scale_rows.shape[-1]
        scale = scale_rows.repeat_interleave(block_size, dim=-1)
        return int_rows.to(self.output_dtype) * scale.to(self.output_dtype)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        result = self._dequantize_weights(self.embedding_quantized[input_ids], self.embedding_scale[input_ids])
        return (result * self.scalar_embed_scale).to(self.output_dtype)

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"num_bits={self.num_bits}, embed_scale={self.scalar_embed_scale}"
        )


class QuantizedGemma4TextExperts(nn.Module):
    """Quantized collection of expert weights stored as packed 3D integer tensors."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        hidden_activation: str = "gelu_pytorch_tanh",
        act_fn: Callable | None = None,
        num_bits: int = 4,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_bits = num_bits
        self.act_fn = act_fn if act_fn is not None else ACT2FN[hidden_activation]

        if num_bits == 4:
            packed_hidden = (hidden_dim + 1) // 2
            packed_inter = (intermediate_dim + 1) // 2
            dtype = torch.uint8
        elif num_bits == 2:
            packed_hidden = (hidden_dim + 3) // 4
            packed_inter = (intermediate_dim + 3) // 4
            dtype = torch.uint8
        elif num_bits == 8:
            packed_hidden = hidden_dim
            packed_inter = intermediate_dim
            dtype = torch.int8
        else:
            raise ValueError(f"Unsupported num_bits: {num_bits}")

        self.gate_up_proj = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_dim, packed_hidden, dtype=dtype),
            requires_grad=False,
        )
        self.gate_up_scale = nn.Parameter(
            torch.ones(num_experts, 2 * intermediate_dim, 1, dtype=torch.float32),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, hidden_dim, packed_inter, dtype=dtype),
            requires_grad=False,
        )
        self.down_scale = nn.Parameter(
            torch.ones(num_experts, hidden_dim, 1, dtype=torch.float32),
            requires_grad=False,
        )

    def _grouped_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        grouped_lowbit_gemm: Callable,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_flat = hidden_states.reshape(-1, self.hidden_dim)
        num_tokens = hidden_flat.shape[0]
        top_k = top_k_index.shape[-1]
        device = hidden_states.device

        flat_topk = top_k_index.reshape(-1)
        flat_weights = top_k_weights.reshape(-1)

        # Sort by expert for contiguous grouped processing; EP sentinels (`>= num_experts`) sort to the tail.
        sorted_expert, sort_perm = torch.sort(flat_topk)
        perm_x = hidden_flat[sort_perm // top_k]
        perm_weights = flat_weights[sort_perm]

        # `histc` avoids data-dependent output shapes from `bincount` (CUDA-graph / torch.compile safe)
        # and drops EP sentinels (`>= num_experts`) from the per-expert counts.
        if self.num_experts == 1:
            counts = (sorted_expert == 0).sum().unsqueeze(0)
        else:
            histc_input = sorted_expert.float() if device.type == "cpu" else sorted_expert.int()
            counts = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
        offsets = F.pad(torch.cumsum(counts, dim=0, dtype=torch.int32), (1, 0))

        sentinel_mask = (sorted_expert >= self.num_experts).unsqueeze(-1)

        # 1. Fused Grouped GEMM gate_up
        gu = grouped_lowbit_gemm(perm_x, self.gate_up_proj, self.gate_up_scale, offsets, num_bits=self.num_bits)
        gate, up = gu.chunk(2, dim=-1)
        mid = self.act_fn(gate) * up

        # 2. Fused Grouped GEMM down
        down = grouped_lowbit_gemm(mid, self.down_proj, self.down_scale, offsets, num_bits=self.num_bits)

        # 3. Apply routing weights, mask any EP sentinel tail rows, restore order, and sum per token.
        weighted_out = down * perm_weights.to(down.dtype).unsqueeze(-1)
        weighted_out = weighted_out.masked_fill(sentinel_mask, 0.0)

        inv_perm = torch.empty_like(sort_perm)
        inv_perm[sort_perm] = torch.arange(sort_perm.size(0), device=device, dtype=sort_perm.dtype)
        weighted_out = weighted_out[inv_perm]

        final_flat = weighted_out.view(num_tokens, top_k, self.hidden_dim).sum(dim=1)
        return final_flat.to(hidden_states.dtype).view(orig_shape)

    def _eager_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_flat = hidden_states.reshape(-1, self.hidden_dim)
        top_k = top_k_index.shape[-1]
        top_k_index_2d = top_k_index.reshape(-1, top_k)
        top_k_weights_2d = top_k_weights.reshape(-1, top_k)

        final_hidden_states = torch.zeros_like(hidden_flat)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index_2d, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_flat[token_idx]

            if self.num_bits == 4:
                gu_int = _unpack_int4(self.gate_up_proj[expert_idx], self.hidden_dim)
                d_int = _unpack_int4(self.down_proj[expert_idx], self.intermediate_dim)
            elif self.num_bits == 2:
                gu_int = _unpack_int2(self.gate_up_proj[expert_idx], self.hidden_dim)
                d_int = _unpack_int2(self.down_proj[expert_idx], self.intermediate_dim)
            else:
                gu_int = self.gate_up_proj[expert_idx]
                d_int = self.down_proj[expert_idx]
            gu_w = gu_int.to(current_state.dtype) * self.gate_up_scale[expert_idx].to(current_state.dtype)
            d_w = d_int.to(current_state.dtype) * self.down_scale[expert_idx].to(current_state.dtype)
            gate, up = F.linear(current_state, gu_w).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, d_w)

            current_hidden_states = current_hidden_states * top_k_weights_2d[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states.view(orig_shape)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and self.gate_up_proj.is_cuda
            and self.down_proj.is_cuda
            and self.num_bits in (2, 4, 8)
            and is_gemma_quant_kernels_loadable()
        ):
            try:
                kernels = load_gemma_quant_kernels()
            except ImportError as e:
                if not is_torchdynamo_compiling():
                    logger.warning_once(
                        f"`gemma-quant-kernels` could not be loaded ({e}); falling back to eager PyTorch "
                        "dequantization. Set `USE_HUB_KERNELS=0` to skip loading the Hub kernel."
                    )
                return self._eager_forward(hidden_states, top_k_index, top_k_weights)
            return self._grouped_forward(hidden_states, top_k_index, top_k_weights, kernels.grouped_lowbit_gemm)

        return self._eager_forward(hidden_states, top_k_index, top_k_weights)

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, hidden_dim={self.hidden_dim}, "
            f"intermediate_dim={self.intermediate_dim}, num_bits={self.num_bits}"
        )


def replace_with_quant_layers(
    model: nn.Module,
    quantization_config=None,
    modules_to_not_convert: list[str] | None = None,
) -> nn.Module:
    """Replace `nn.Linear` / `nn.Embedding` / `Gemma4TextExperts` modules with quantized counterparts.

    Per-module bit widths come from `quantization_config.module_quant_configs`.
    `nn.Embedding` modules are only replaced when `quantize_embeddings` is True.
    `Gemma4TextExperts` modules are only replaced when `quantize_experts` is True.
    Modules whose name matches an entry in `modules_to_not_convert` are skipped.
    """
    import re

    from ..quantizers.quantizers_utils import should_convert_module

    quantize_embeddings = getattr(quantization_config, "quantize_embeddings", False)
    quantize_experts = getattr(quantization_config, "quantize_experts", False)
    num_bits = getattr(quantization_config, "num_bits", 4)
    module_quant_configs = getattr(quantization_config, "module_quant_configs", None) or {}

    # Join all the per-module patterns into one regex, compiled once, so each module name needs a
    # single search instead of a loop over patterns. Each pattern is a named group `g0`, `g1`, ...;
    # whichever group matches identifies its override.
    overrides_by_group = {f"g{i}": override for i, override in enumerate(module_quant_configs.values())}
    matcher = (
        re.compile("|".join(f"(?P<g{i}>{pattern})" for i, pattern in enumerate(module_quant_configs)))
        if module_quant_configs
        else None
    )

    for name, module in list(model.named_modules()):
        if not should_convert_module(name, modules_to_not_convert):
            continue
        opts = {"num_bits": num_bits}
        if matcher is not None and (match := matcher.search(name)) is not None:
            override = next(overrides_by_group[g] for g, v in match.groupdict().items() if v is not None)
            opts = {"num_bits": num_bits, **override}
        if isinstance(module, nn.Embedding):
            if not quantize_embeddings:
                continue
            new_module = QuantizedEmbedding(
                num_embeddings=module.num_embeddings,
                embedding_dim=module.embedding_dim,
                embed_scale=getattr(module, "scalar_embed_scale", 1.0),
                output_dtype=module.weight.dtype,
                **opts,
            )
        elif isinstance(module, nn.Linear):
            new_module = QuantizedLinear(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None,
                **opts,
            )
        elif type(module).__name__ == "Gemma4TextExperts":
            if not quantize_experts:
                continue
            new_module = QuantizedGemma4TextExperts(
                num_experts=module.num_experts,
                hidden_dim=module.hidden_dim,
                intermediate_dim=module.intermediate_dim,
                act_fn=getattr(module, "act_fn", None),
                **opts,
            )
        else:
            continue
        new_module.requires_grad_(False)
        model.set_submodule(name, new_module)
    return model
