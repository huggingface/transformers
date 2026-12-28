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

"""
Metal affine quantization integration for transformers.

This module provides:
  - ``MetalLinear``: a drop-in replacement for ``nn.Linear`` that stores weights
    as affine-quantized uint32 packed tensors and uses the ``quantization-mlx``
    Metal kernels for the forward pass.
  - ``replace_with_metal_linear``: walks a model and swaps every eligible
    ``nn.Linear`` with ``MetalLinear``.
  - ``MetalQuantize`` / ``MetalDequantize``: weight conversion operations that
    participate in the new ``WeightConverter`` pipeline.
  - ``affine_quantize`` / ``affine_dequantize``: MLX's ``mx.quantize`` / ``mx.dequantize`` on MPS, and a torch
    reference (``_affine_quantize_tensor`` / ``_affine_dequantize_tensor``) elsewhere, as the GGUF integration does.

Weight layout (MLX's affine layout, transposed like ``nn.Linear``):
  - ``weight``: ``[N, K_packed]`` (``uint32``) -- K is the packed dimension.
  - ``scales``:  ``[N, K // group_size]`` (``float16 / bfloat16``)
  - ``qbiases``: ``[N, K // group_size]`` (same dtype as scales)

The kernel call is ``quantized_matmul(x, weight, scales, qbiases, transpose=True, group_size, bits)``
(MLX's ``mx.quantized_matmul``), which computes ``y = x @ dequant(weight).T``, identical to ``nn.Linear``.
"""

from collections.abc import Callable
from dataclasses import dataclass

from ..core_model_loading import ConversionOps, _IdentityOp
from ..quantizers.quantizers_utils import should_convert_module
from ..utils import is_torch_available, logging
from .hub_kernels import lazy_load_kernel


if is_torch_available():
    import torch
    import torch.nn as nn


logger = logging.get_logger(__name__)


@dataclass(frozen=True)
class MetalKernel:
    """Entry points exposed by the `kernels-community/mlx-quantization-metal-kernels` kernel."""

    quantized_matmul: Callable
    quantize: Callable
    dequantize: Callable


_METAL_KERNEL: MetalKernel | None = None


@torch._dynamo.allow_in_graph
def _load_metal_kernel() -> None:
    """
    Load the MLX quantization kernel once into the `_METAL_KERNEL` module global. It must not return anything, as an
    `@allow_in_graph` node's return must be proxyable: `load_metal_kernel` returns the global instead.
    """
    global _METAL_KERNEL
    if _METAL_KERNEL is not None:
        return
    kernel = lazy_load_kernel("mlx-quantization")
    if kernel is None:
        raise ImportError(
            "Failed to load the `kernels-community/mlx-quantization-metal-kernels` kernel from the Hub. It needs an "
            "Apple Silicon machine, Hub kernels enabled (`USE_HUB_KERNELS`) and a build for the installed torch."
        )
    _METAL_KERNEL = MetalKernel(
        quantized_matmul=kernel.quantized_matmul, quantize=kernel.quantize, dequantize=kernel.dequantize
    )


def load_metal_kernel() -> MetalKernel:
    _load_metal_kernel()
    return _METAL_KERNEL


# ---------------------------------------------------------------------------
# MetalLinear -- the quantized nn.Linear replacement
# ---------------------------------------------------------------------------


class MetalLinear(nn.Linear):
    """
    A quantized linear layer that stores weights in affine uint32 packed format
    and uses the ``quantization-mlx`` Metal kernels for the forward pass.

    Parameters match ``nn.Linear`` with additional quantization metadata.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype=torch.uint32,
        bits: int = 4,
        group_size: int = 128,
    ):
        nn.Module.__init__(self)

        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size

        elems_per_int = 32 // bits
        k_packed = in_features // elems_per_int
        n_groups = in_features // group_size

        if dtype == torch.uint32:
            self.weight = nn.Parameter(torch.zeros(out_features, k_packed, dtype=torch.uint32), requires_grad=False)
        else:
            self.weight = nn.Parameter(torch.zeros(out_features, in_features, dtype=dtype), requires_grad=False)

        scales_dtype = torch.float32 if dtype == torch.uint32 else None
        self.scales = nn.Parameter(torch.zeros(out_features, n_groups, dtype=scales_dtype), requires_grad=False)
        self.qbiases = nn.Parameter(torch.zeros(out_features, n_groups, dtype=scales_dtype), requires_grad=False)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.weight.dtype != torch.uint32:
            return nn.functional.linear(input, self.weight, self.bias)

        kernel = load_metal_kernel()

        output = kernel.quantized_matmul(
            input,
            self.weight,
            self.scales.to(input.dtype),
            self.qbiases.to(input.dtype),
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )

        if self.bias is not None:
            output = output + self.bias
        return output


def replace_with_metal_linear(
    model,
    modules_to_not_convert: list[str] | None = None,
    quantization_config=None,
    pre_quantized: bool = False,
):
    """
    Replace every eligible ``nn.Linear`` with ``MetalLinear``.

    Args:
        model: the ``PreTrainedModel`` (on the meta device at this point).
        modules_to_not_convert: module names to leave untouched.
        quantization_config: the ``MetalConfig`` instance.
        pre_quantized: ``True`` when loading from a quantized checkpoint.
    """
    if quantization_config.dequantize:
        return model

    bits = quantization_config.bits
    group_size = quantization_config.group_size

    has_been_replaced = False

    for module_name, module in model.named_modules():
        if not should_convert_module(module_name, modules_to_not_convert):
            continue

        if isinstance(module, nn.Linear):
            module_kwargs = {} if pre_quantized else {"dtype": None}
            new_module = MetalLinear(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None,
                bits=bits,
                group_size=group_size,
                **module_kwargs,
            )

            model.set_submodule(module_name, new_module)
            has_been_replaced = True

    if not has_been_replaced:
        logger.warning(
            "You are loading a model with Metal quantization but no nn.Linear modules were found. "
            "Please double check your model architecture."
        )

    return model


def affine_quantize(weight: torch.Tensor, group_size: int, bits: int):
    """``mx.quantize`` on MPS, the torch reference elsewhere. Scales and biases come back in ``weight``'s dtype."""
    if weight.device.type == "mps":
        return load_metal_kernel().quantize(weight.contiguous(), group_size=group_size, bits=bits)
    return _affine_quantize_tensor(weight, group_size, bits)


def affine_dequantize(w_packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group_size: int, bits: int):
    """``mx.dequantize`` on MPS, the torch reference elsewhere. Returns ``scales``' dtype."""
    if w_packed.device.type == "mps":
        try:
            kernel = load_metal_kernel()
        except ImportError:  # Hub kernels off, offline or no build: `dequantize=True` must not need the kernel
            pass
        else:
            return kernel.dequantize(w_packed, scales, biases, group_size=group_size, bits=bits)
    return _affine_dequantize_tensor(w_packed, scales, biases, group_size, bits)


def _affine_quantize_tensor(weight: torch.Tensor, group_size: int, bits: int):
    """
    Torch reference for ``mx.quantize``: quantize a 2-D float weight ``[N, K]`` into packed uint32 + scales + biases.

    Returns ``(w_packed, scales, biases)`` with:
      - ``w_packed``: ``[N, K // (32 // bits)]`` uint32
      - ``scales``:   ``[N, K // group_size]`` in ``weight``'s dtype, as ``mx.quantize`` returns them
      - ``biases``:   ``[N, K // group_size]`` in ``weight``'s dtype
    """
    N, K = weight.shape
    elems_per_int = 32 // bits
    max_val = (1 << bits) - 1
    n_groups = K // group_size

    # MLX's `affine_quantize` kernel, so a weight quantized here gets the codes `mx.quantize` gives it.
    # Metal's `round` is half away from zero, unlike `torch.round`.
    def round_half_away(t):
        return t.sign() * (t.abs() + 0.5).floor()

    w_grouped = weight.float().reshape(N, n_groups, group_size)
    w_min = w_grouped.amin(dim=-1)  # [N, n_groups]
    w_max = w_grouped.amax(dim=-1).clamp(min=0)  # upstream starts its running max at 0

    scales = ((w_max - w_min) / max_val).clamp(min=1e-7)
    # Snap the larger-magnitude edge onto the grid, so it is represented exactly.
    side = w_min.abs() > w_max.abs()
    scales = torch.where(side, scales, -scales)
    edge = torch.where(side, w_min, w_max)
    q0 = round_half_away(edge / scales)
    at_zero = q0 == 0
    scales = torch.where(at_zero, scales, edge / q0)
    biases = torch.where(at_zero, torch.zeros_like(edge), edge)

    w_int = (w_grouped - biases.unsqueeze(-1)) / scales.unsqueeze(-1)
    w_int = round_half_away(w_int).clamp(0, max_val).to(torch.int32).reshape(N, K)

    # Pack into uint32
    k_packed = K // elems_per_int
    w_packed = torch.zeros(N, k_packed, dtype=torch.int32, device=weight.device)
    for i in range(elems_per_int):
        w_packed |= w_int[:, i::elems_per_int] << (bits * i)

    return w_packed.to(torch.uint32), scales.to(weight.dtype), biases.to(weight.dtype)


def _affine_dequantize_tensor(
    w_packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group_size: int, bits: int
):
    """
    Torch reference for ``mx.dequantize``: dequantize a packed uint32 weight ``[N, K_packed]`` back to float.

    Returns a ``[N, K]`` tensor in ``scales``' dtype, as ``mx.dequantize`` does.
    """
    N = w_packed.shape[0]
    elems_per_int = 32 // bits
    max_val = (1 << bits) - 1
    K = w_packed.shape[1] * elems_per_int

    w_packed_i = w_packed.to(torch.int32)
    w_flat = torch.zeros(N, K, dtype=torch.float32, device=w_packed.device)
    for i in range(elems_per_int):
        w_flat[:, i::elems_per_int] = ((w_packed_i >> (bits * i)) & max_val).float()

    w_grouped = w_flat.reshape(N, -1, group_size)
    w_deq = w_grouped * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
    return w_deq.reshape(N, K).to(scales.dtype)


class MetalQuantize(ConversionOps):
    """
    Quantize a full-precision weight tensor into (weight, scales, qbiases).

    Used during quantize-on-the-fly.  The float ``weight`` is replaced in-place
    by the packed uint32 tensor.
    """

    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    def convert(self, input_dict: dict, **kwargs) -> dict:
        target_key, value = next(iter(input_dict.items()))
        value = value[0] if isinstance(value, list) else value

        bits = self.hf_quantizer.quantization_config.bits
        group_size = self.hf_quantizer.quantization_config.group_size

        w_packed, scales, biases = affine_quantize(value, group_size, bits)

        base = target_key.rsplit(".", 1)[0] if "." in target_key else ""
        scale_key = f"{base}.scales" if base else "scales"
        bias_key = f"{base}.qbiases" if base else "qbiases"

        return {target_key: w_packed, scale_key: scales, bias_key: biases}


class MetalDequantize(ConversionOps):
    """
    Dequantize (weight, scales, qbiases) back to a full-precision tensor.

    Used when ``dequantize=True`` is set in the config to fall back to a normal
    ``nn.Linear`` on devices without MPS.
    """

    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    def convert(self, input_dict: dict, full_layer_name: str | None = None, **kwargs) -> dict:
        bits = self.hf_quantizer.quantization_config.bits
        group_size = self.hf_quantizer.quantization_config.group_size

        # A model converter collects several weights (e.g. per expert): `*.weight` comes with `*.scales`, `*.qbiases`
        result = {}
        for key, weights in input_dict.items():
            prefix = key.removesuffix("weight")
            if key.endswith(("scales", "qbiases")):
                continue
            if prefix + "scales" not in input_dict:
                result[key] = weights
                continue
            scales, qbiases = input_dict[prefix + "scales"], input_dict[prefix + "qbiases"]
            result[key] = [affine_dequantize(w, s, b, group_size, bits) for w, s, b in zip(weights, scales, qbiases)]
        if "weight" in result:  # the general converter: one module
            return {full_layer_name: result["weight"][0]}
        return result

    @property
    def reverse_op(self) -> "ConversionOps":
        return _IdentityOp()
