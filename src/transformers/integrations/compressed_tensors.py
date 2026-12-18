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
"CompressedTensors integration file"

import torch
from torch import nn

from ..core_model_loading import ConversionOps, _IdentityOp
from ..utils import logging
from ..utils.import_utils import is_torch_greater_or_equal


logger = logging.get_logger(__name__)


def get_experts_scheme(quantization_config):
    """Resolve which config group quantizes the MoE experts. Mixed configs quantize
    different layers with different schemes (e.g. Kimi: FP8 attention + INT4 experts), so
    the experts' scheme cannot be assumed global: the experts' group is the one whose
    `re:` targets mention the expert modules.
    """
    groups = list(quantization_config.config_groups.values())
    for group in groups:
        if any(target.startswith("re:") and "experts" in target for target in group.targets):
            return group
    # Class-name targets (e.g. "Linear"): expert projections are Linear submodules in
    # the checkpoint layout, so the first such group covers them.
    for group in groups:
        if any(not target.startswith("re:") for target in group.targets):
            return group
    return groups[0]


def get_dense_scheme(quantization_config):
    """The config group quantizing the dense layers: in mixed configs, the one whose targets do not single out the
    experts (see `get_experts_scheme`)."""
    groups = list(quantization_config.config_groups.values())
    for group in groups:
        if not any(target.startswith("re:") and "experts" in target for target in group.targets):
            return group
    return groups[0]


class CompressedTensorsDequantize(ConversionOps):
    """
    Decompresses the checkpoint weights while loading: each dense module's serialized tensors (general converter),
    and the MoE experts, which are in the new fused layout and aren't `nn.Module`s anymore.

    Takes packed weights and scales from the loaded state dict, creates a dummy Module
    to take advantage of higher-lvl API `decompress_module` and dequantizes all weights.

    Requires MoE conversion to be defined on conversion mapping, so that decompressed weights
    are stacked/merged for all experts.
    """

    def __init__(self, hf_quantizer, scheme=None):
        self.hf_quantizer = hf_quantizer
        # The config group quantizing these experts; mixed configs (e.g. Kimi: FP8
        # attention + INT4 experts) quantize different layers with different schemes.
        self.scheme = scheme

    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        source_patterns: list[str],
        target_patterns: list[str],
        full_layer_name: str | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        from compressed_tensors.compressors import BaseCompressor

        ct_quantization_config = self.hf_quantizer.compressor.quantization_config
        dtype = kwargs["model"].get_parameter(full_layer_name).dtype

        if "weight" in input_dict or "weight_scale" in input_dict:
            # The quantizer's general converter: the keys are the serialized names of one dense module
            state_dict = {name: value[0] if isinstance(value, list) else value for name, value in input_dict.items()}
            if "weight_scale" in state_dict:
                scheme = self.scheme or get_dense_scheme(ct_quantization_config)
                compressor = BaseCompressor.get_value_from_registry(scheme.format or ct_quantization_config.format)
                state_dict = compressor.decompress(state_dict, scheme)
            return {full_layer_name: state_dict["weight"].to(dtype)}

        quantization_scheme = self.scheme or get_experts_scheme(ct_quantization_config)

        weights_args = quantization_scheme.weights
        if weights_args.type == "float" and weights_args.num_bits == 8:
            # FP8 experts are plain (fp8 weight, scale) pairs — nothing is packed. Fold the
            # scale into each per-expert weight so the downstream merge sees dense tensors.
            processed_out = {}
            for key, value in input_dict.items():
                if "weight_scale" in key:
                    continue
                scale_key = key.replace(".weight", ".weight_scale")
                if scale_key not in input_dict:
                    # Weights that ship no scale (e.g. norms) pass through untouched.
                    processed_out[key] = value
                    continue
                quantized = value if isinstance(value, list) else [value]
                scales = input_dict[scale_key]
                scales = scales if isinstance(scales, list) else [scales]
                output = None
                for i, (quant, scale) in enumerate(zip(quantized, scales)):
                    dense = (quant.to(torch.float32) * scale.to(torch.float32)).to(dtype)
                    if output is None:
                        # Pre-allocate the stacked buffer (see the packed path below).
                        output = torch.empty((len(quantized), *dense.shape), dtype=dense.dtype, device=dense.device)
                    output[i].copy_(dense)
                    del dense
                if output is not None:
                    processed_out[key] = output
            return processed_out

        format = quantization_scheme.format or ct_quantization_config.format
        compressor = BaseCompressor.get_value_from_registry(format)

        class DummyModule(nn.Module):
            def __init__(self, weight, scale, shape):
                super().__init__()
                self.weight_packed = nn.Parameter(weight, requires_grad=False)
                self.weight_scale = nn.Parameter(scale, requires_grad=False)
                self.weight_shape = nn.Parameter(shape, requires_grad=False)

        # `pack_factor` low-bit weights are packed per int32 along the packed dim.
        # Used only as a fallback for `weight_shape` (see below): rebuilding the
        # unpacked in-dim as `packed_cols * pack_factor` is exact only when
        # `num_bits` divides 32; for 3/5/6/7-bit dense packing it under-counts.
        pack_factor = 32 // quantization_scheme.weights.num_bits

        # Per-expert compressed projections of size (input-dim; output-dim)
        processed_out = {}
        for key, value in input_dict.items():
            if "weight_packed" not in key:
                continue
            quantized = value
            scales = input_dict[key.replace("weight_packed", "weight_scale")]
            shapes = input_dict.get(key.replace("weight_packed", "weight_shape"))

            # Pre-allocate the stacked output buffer to reduce cuda mem fragmentation
            # Without pre-allocation the loop accumulates N tensors per expert and next
            # `MergeModulelist` stacks the full list for MoE kernels compatibility, i.e. x2 memory
            output = None
            for i, (quant, scale) in enumerate(zip(quantized, scales)):
                # Prefer the checkpoint's stored per-expert `weight_shape`
                # (out-dim, in-dim); it is exact for any bit width. Fall back to
                # rebuilding from the packed tensor only when it is missing/empty,
                # e.g. left empty on most ranks under TP/EP sharding.
                stored_shape = None if shapes is None else shapes[i]
                if stored_shape is not None and stored_shape.numel():
                    shape = stored_shape
                else:
                    shape = torch.tensor([quant.shape[0], quant.shape[1] * pack_factor])
                module = DummyModule(quant, scale, shape)
                module.quantization_scheme = quantization_scheme
                compressor.decompress_module(module)

                if output is None:
                    # Use the first expert's decompressed shape/dtype to allocate full buffer.
                    output = torch.empty(
                        (len(quantized), *module.weight.shape),
                        dtype=module.weight.dtype,
                        device=module.weight.device,
                    )
                output[i].copy_(module.weight)
                # explicitly free intermediate tensors so it does not accumulate across iterations
                del module

            del quantized, scales
            if output is not None:
                # Return a single pre-stacked tensor instead of a list. `MergeModulelist`
                # passes it through without an extra `torch.stack` copy -> no x2 memory overhead
                processed_out[key] = output

        return processed_out

    @property
    def reverse_op(self) -> "ConversionOps":
        return _IdentityOp()


# BC, the name was not aligned with other quantizers.
DecompressExperts = CompressedTensorsDequantize


_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MIN = torch.finfo(_FP8_DTYPE).min
_FP8_MAX = torch.finfo(_FP8_DTYPE).max


def quantize_fp8_per_row(x: torch.Tensor):
    """Quantize a 2D tensor to FP8 per-row using pure PyTorch (torch.compile compatible).

    Args:
        x: Input tensor of shape (num_rows, hidden_dim).

    Returns:
        Tuple of (x_fp8, scales) where x_fp8 is the quantized tensor and
        scales is a 1D tensor of shape (num_rows,) with per-row scales.
    """
    x_float = x.to(torch.float32)
    row_max = x_float.abs().amax(dim=-1)  # (num_rows,)
    # Avoid division by zero for all-zero rows
    safe_max = torch.where(row_max > 0, row_max, torch.ones_like(row_max))
    scales = safe_max / _FP8_MAX  # float32
    x_fp8 = torch.clamp(x_float / scales.unsqueeze(-1), min=_FP8_MIN, max=_FP8_MAX).to(_FP8_DTYPE)
    return x_fp8, scales


def _scaled_mm_rowwise(
    input: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Row-wise scaled FP8 matmul dispatcher that uses the public `torch.nn.functional.scaled_mm`
    (torch >= 2.10) if available, else falls back to `torch._scaled_mm`.

    Args:
        input (`torch.Tensor`): FP8 input of shape (M, K), scaled per-row.
        weight (`torch.Tensor`): FP8 weight of shape (K, N), scaled per-column.
        scale_a (`torch.Tensor`): Input scales of shape (M, 1), float32.
        scale_b (`torch.Tensor`): Weight scales of shape (1, N), float32.
    Returns:
        `torch.Tensor`: Output tensor of shape (M, N) in `out_dtype`.
    """
    # `torch.nn.functional.scaled_mm` is the public API for scaled matmuls, added in torch 2.10.
    if is_torch_greater_or_equal("2.10", accept_dev=True):
        ScalingType = torch.nn.functional.ScalingType
        return torch.nn.functional.scaled_mm(
            input,
            weight,
            scale_a,
            ScalingType.RowWise,
            scale_b,
            ScalingType.RowWise,
            bias=bias,
            output_dtype=out_dtype,
        )
    return torch._scaled_mm(input, weight, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype, bias=bias)


class CompressedTensorsFP8Linear(nn.Linear):
    """Linear layer for compressed-tensors FP8 models.

    Stores weights in FP8 format and uses a row-wise scaled matmul (`_scaled_mm_rowwise`) for FP8 matmul.
    Activations are always dynamically quantized per-row via ``quantize_fp8_per_row``,
    which works for both ``dynamic`` and ``static`` checkpoints (the checkpoint's
    static input scale, if any, is simply not needed). The weight scale (per-channel
    or per-tensor) is stored as ``weight_scale``.
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__(in_features, out_features)

        self.has_bias = has_bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=_FP8_DTYPE))
        self.weight_scale = nn.Parameter(torch.zeros((1, out_features), dtype=torch.float32))

        if self.has_bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Save shape for restoring after squashing batch dims, then flatten once
        # (the kernel operates on a 2D tensor).
        output_shape = (*input.shape[:-1], -1)
        x = input.reshape(-1, input.shape[-1])

        x_quantized, x_scale = quantize_fp8_per_row(x)

        output = _scaled_mm_rowwise(
            x_quantized,
            self.weight.t(),
            scale_a=x_scale.unsqueeze(-1),
            scale_b=self.weight_scale,
            out_dtype=input.dtype,
            bias=self.bias,
        )
        return output.reshape(output_shape)


_FP8_BLOCK_SIZE = 128


def has_fp8_block_kernel() -> bool:
    """Whether `torch.nn.functional.scaled_mm` can run a block-wise (1x128 x 128x128) FP8 GEMM: Intel XPU, or
    CUDA SM90 (Hopper) with cuBLASLt >= 12.9."""
    if not is_torch_greater_or_equal("2.10", accept_dev=True):
        return False
    if torch.xpu.is_available():
        return True
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    return tuple(int(v) for v in torch.version.cuda.split(".")[:2]) >= (12, 9)


def quantize_fp8_per_block(x: torch.Tensor):
    """Quantize a 2D tensor to FP8 with one scale per 1x128 block, in pure PyTorch.

    Args:
        x: Input tensor of shape (num_rows, hidden_dim), `hidden_dim` divisible by 128.

    Returns:
        Tuple of (x_fp8, scales) where x_fp8 is the quantized tensor and scales is a float32
        tensor of shape (num_rows, hidden_dim // 128).
    """
    blocks = x.to(torch.float32).unflatten(-1, (-1, _FP8_BLOCK_SIZE))
    block_max = blocks.abs().amax(dim=-1)  # (num_rows, hidden_dim // 128)
    # Avoid division by zero for all-zero blocks
    safe_max = torch.where(block_max > 0, block_max, torch.ones_like(block_max))
    scales = safe_max / _FP8_MAX
    x_fp8 = torch.clamp(blocks / scales.unsqueeze(-1), min=_FP8_MIN, max=_FP8_MAX).flatten(-2).to(_FP8_DTYPE)
    return x_fp8, scales


class CompressedTensorsFP8BlockLinear(nn.Linear):
    """Linear layer for compressed-tensors FP8 models quantized with the block strategy (`block_structure=[128, 128]`,
    e.g. the `FP8_BLOCK` preset).

    Keeps the checkpoint layout: FP8 `weight` and a float32 `weight_scale` of shape
    `(out_features // 128, in_features // 128)`. Activations are dynamically quantized per 1x128 block via
    `quantize_fp8_per_block` and the matmul runs through `torch.nn.functional.scaled_mm` with
    1x128 (activations) x 128x128 (weights) block scaling.
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        if in_features % _FP8_BLOCK_SIZE != 0 or out_features % _FP8_BLOCK_SIZE != 0:
            raise ValueError(
                f"Block-wise FP8 needs in_features and out_features divisible by {_FP8_BLOCK_SIZE}, got "
                f"{in_features} and {out_features}. Load the model without `use_optimized_inference=True`."
            )
        super().__init__(in_features, out_features)

        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=_FP8_DTYPE))
        self.weight_scale = nn.Parameter(
            torch.zeros((out_features // _FP8_BLOCK_SIZE, in_features // _FP8_BLOCK_SIZE), dtype=torch.float32)
        )

        if has_bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output_shape = (*input.shape[:-1], -1)
        x_quantized, x_scale = quantize_fp8_per_block(input.reshape(-1, input.shape[-1]))

        weight_scale = self.weight_scale.to(torch.float32)
        if weight_scale.device.type == "cuda":
            # cuBLASLt reads 128x128 scales in groups of 4 along the contraction dim: zero-pad to a multiple of 4.
            weight_scale = nn.functional.pad(weight_scale, (0, -weight_scale.shape[1] % 4))

        ScalingType = torch.nn.functional.ScalingType
        output = torch.nn.functional.scaled_mm(
            x_quantized,
            self.weight.t(),
            # 1x128 scales must be outer-dim-major: (M, K // 128) with strides (1, M).
            x_scale.t().contiguous().t(),
            ScalingType.BlockWise1x128,
            # 128x128 scales of the (K, N) operand must be contraction-dim-major: (K // 128, N // 128)
            # with strides (1, K // 128), i.e. the transposed checkpoint layout.
            weight_scale.t(),
            ScalingType.BlockWise128x128,
            output_dtype=input.dtype,
        )
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(output_shape)


def replace_with_compressed_tensors_fp8_linear(
    model, targets=None, ignore=None, modules_to_not_convert=None, linear_cls=CompressedTensorsFP8Linear
):
    """Replace nn.Linear modules with CompressedTensorsFP8Linear for compressed-tensors FP8 loading.

    Quantization may only cover part of the model: `targets` / `ignore` are the
    compressed-tensors patterns (class names or `re:` regexes) from the config — only
    matching modules are replaced, everything else keeps its dense weights.
    `modules_to_not_convert` holds additional transformers-side exclusions
    (e.g. `_keep_in_fp32_modules`). `linear_cls` is the replacement class:
    `CompressedTensorsFP8Linear` (channel / tensor strategy), `CompressedTensorsFP8BlockLinear`
    (block strategy), `CompressedTensorsMXFP8Linear` (MXFP8) or `CompressedTensorsNVFP4Linear` (NVFP4).
    """
    from compressed_tensors.utils.match import match_named_modules

    # Imported here to avoid a circular import (quantizers/__init__ imports the
    # compressed-tensors quantizer, which imports this module).
    from ..quantizers.quantizers_utils import should_convert_module

    matched = None
    if targets is not None:
        matched = {name for name, _ in match_named_modules(model, targets, ignore=ignore)}

    replaced_names = []
    for module_name, module in model.named_modules():
        if matched is not None and module_name not in matched:
            continue
        if not should_convert_module(module_name, modules_to_not_convert):
            continue

        if isinstance(module, nn.Linear):
            # This method already runs under a `torch.device("meta")` context manager,
            # so the new module is created on meta automatically.
            new_module = linear_cls(
                in_features=module.in_features,
                out_features=module.out_features,
                has_bias=module.bias is not None,
            )
            model.set_submodule(module_name, new_module)
            replaced_names.append(module_name)

    if not replaced_names:
        logger.warning(
            "You are loading your model using compressed-tensors FP8 but no linear modules were found. "
            "Please double check your model architecture."
        )
    return replaced_names


# Midpoints between consecutive E2M1 magnitudes, used for round-to-nearest.
_E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_MX_BLOCK_SIZE = 32


def has_mxfp4_kernel() -> bool:
    """Whether `torch.nn.functional.scaled_mm` can run a native MXFP4 x MXFP4 GEMM with unswizzled E8M0 block scales.
    Only Intel XPU with native MXFP4 DPAS (Xe3P, GMD IP version >= 35) is supported."""
    if not (torch.xpu.is_available() and is_torch_greater_or_equal("2.15", accept_dev=True)):
        return False
    ip_version = torch.xpu.get_device_capability().get("version", "0")
    return int(ip_version.split(".")[0]) >= 35


def quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a 2D tensor to MXFP4 (OCP MX spec) in pure PyTorch.

    Returns:
        Tuple of (packed, scale): uint8 tensor of shape (M, K // 2) with two E2M1 values per
        byte (low nibble first) and uint8 E8M0 exponents of shape (M, K // 32).
    """
    blocks = x.to(torch.float32).unflatten(-1, (-1, _MX_BLOCK_SIZE))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # Shared exponent: floor(log2(amax)) - emax(E2M1)=2, clamped to the E8M0 range.
    exponent = torch.floor(torch.log2(torch.where(amax > 0, amax, torch.ones_like(amax)))) - 2
    exponent = exponent.clamp(-127, 127)
    scaled = blocks / torch.exp2(exponent)
    boundaries = torch.tensor(_E2M1_BOUNDARIES, dtype=torch.float32, device=x.device)
    codes = torch.bucketize(scaled.abs().clamp(max=6.0), boundaries).to(torch.uint8)
    codes = (codes | ((scaled < 0).to(torch.uint8) << 3)).flatten(-2)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    scale = (exponent.squeeze(-1) + 127).to(torch.uint8)
    return packed, scale


class CompressedTensorsMXFP4Linear(nn.Module):
    """Linear layer for compressed-tensors W4A4 MXFP4 (`mxfp4-pack-quantized`) models.

    Keeps the checkpoint layout: `weight_packed` (uint8, two E2M1 values per byte, low nibble first) and
    `weight_scale` (uint8 E8M0 exponents, one per block of 32 input features). Activations are dynamically
    quantized to MXFP4 via `quantize_mxfp4` and the matmul runs through `torch.nn.functional.scaled_mm`
    with 1x32 block scaling.
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__()
        if in_features % _MX_BLOCK_SIZE != 0:
            raise ValueError(f"MXFP4 needs in_features divisible by {_MX_BLOCK_SIZE}, got {in_features}.")
        self.in_features = in_features
        self.out_features = out_features
        self.weight_packed = nn.Parameter(
            torch.empty(out_features, in_features // 2, dtype=torch.uint8), requires_grad=False
        )
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, in_features // _MX_BLOCK_SIZE, dtype=torch.uint8), requires_grad=False
        )
        self.weight_shape = nn.Parameter(torch.tensor([out_features, in_features]), requires_grad=False)
        if has_bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output_shape = (*input.shape[:-1], -1)
        x_packed, x_scale = quantize_mxfp4(input.reshape(-1, input.shape[-1]))
        output = torch.nn.functional.scaled_mm(
            x_packed.view(torch.float4_e2m1fn_x2),
            self.weight_packed.view(torch.float4_e2m1fn_x2).t(),
            x_scale.view(torch.float8_e8m0fnu),
            torch.nn.functional.ScalingType.BlockWise1x32,
            self.weight_scale.view(torch.float8_e8m0fnu),
            torch.nn.functional.ScalingType.BlockWise1x32,
            output_dtype=input.dtype,
        )
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(output_shape)


def replace_with_compressed_tensors_mxfp4_linear(model, targets, ignore=None, modules_to_not_convert=None):
    """Replace the nn.Linear modules matching `targets` (minus `ignore`) with `CompressedTensorsMXFP4Linear`."""
    from compressed_tensors.utils.match import match_named_modules

    from ..quantizers.quantizers_utils import should_convert_module

    replaced_names = []
    for module_name, module in list(match_named_modules(model, targets, ignore=ignore)):
        if not isinstance(module, nn.Linear) or not should_convert_module(module_name, modules_to_not_convert):
            continue
        new_module = CompressedTensorsMXFP4Linear(
            in_features=module.in_features,
            out_features=module.out_features,
            has_bias=module.bias is not None,
        )
        model.set_submodule(module_name, new_module)
        replaced_names.append(module_name)

    if not replaced_names:
        logger.warning(
            "You are loading your model using compressed-tensors MXFP4 but no linear modules were found. "
            "Please double check your model architecture."
        )
    return replaced_names


def has_mxfp8_kernel() -> bool:
    """Whether `torch.nn.functional.scaled_mm` can run an MXFP8 x MXFP8 GEMM with unswizzled E8M0 block scales.
    Only Intel XPU is supported."""
    return torch.xpu.is_available() and is_torch_greater_or_equal("2.15", accept_dev=True)


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a 2D tensor to MXFP8 (OCP MX spec) in pure PyTorch.

    Returns:
        Tuple of (x_fp8, scale): float8_e4m3fn tensor of shape (M, K) and uint8 E8M0 exponents of shape (M, K // 32).
    """
    blocks = x.to(torch.float32).unflatten(-1, (-1, _MX_BLOCK_SIZE))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # Shared exponent: floor(log2(amax)) - emax(E4M3)=8, clamped to the E8M0 range.
    exponent = torch.floor(torch.log2(torch.where(amax > 0, amax, torch.ones_like(amax)))) - 8
    exponent = exponent.clamp(-127, 127)
    x_fp8 = torch.clamp(blocks / torch.exp2(exponent), min=_FP8_MIN, max=_FP8_MAX).flatten(-2).to(_FP8_DTYPE)
    scale = (exponent.squeeze(-1) + 127).to(torch.uint8)
    return x_fp8, scale


class CompressedTensorsMXFP8Linear(nn.Linear):
    """Linear layer for compressed-tensors W8A8 MXFP8 (`mxfp8-quantized`) models.

    Keeps the checkpoint layout: FP8 `weight` and `weight_scale` (uint8 E8M0 exponents, one per block of 32 input
    features). Activations are dynamically quantized to MXFP8 via `quantize_mxfp8` and the matmul runs through
    `torch.nn.functional.scaled_mm` with 1x32 block scaling.
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        if in_features % _MX_BLOCK_SIZE != 0:
            raise ValueError(f"MXFP8 needs in_features divisible by {_MX_BLOCK_SIZE}, got {in_features}.")
        super().__init__(in_features, out_features)

        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=_FP8_DTYPE))
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, in_features // _MX_BLOCK_SIZE, dtype=torch.uint8), requires_grad=False
        )

        if has_bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output_shape = (*input.shape[:-1], -1)
        x_quantized, x_scale = quantize_mxfp8(input.reshape(-1, input.shape[-1]))
        output = torch.nn.functional.scaled_mm(
            x_quantized,
            self.weight.t(),
            x_scale.view(torch.float8_e8m0fnu),
            torch.nn.functional.ScalingType.BlockWise1x32,
            self.weight_scale.view(torch.float8_e8m0fnu),
            torch.nn.functional.ScalingType.BlockWise1x32,
            output_dtype=input.dtype,
        )
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(output_shape)


_NVFP4_BLOCK_SIZE = 16


def has_nvfp4_kernel() -> bool:
    """Whether `torch.nn.functional.scaled_mm` can run a two-level-scaled NVFP4 x NVFP4 GEMM with unswizzled FP8
    block scales. Only Intel XPU with native FP4 support (see `has_mxfp4_kernel`) is supported."""
    return has_mxfp4_kernel()


def quantize_nvfp4(x: torch.Tensor, global_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a 2D tensor to NVFP4 in pure PyTorch, with the same two-level scaling as
    compressed-tensors: the value of an element is `e2m1 * block_scale / global_scale`.

    Args:
        x: Input tensor of shape (M, K), K divisible by 16.
        global_scale: The calibrated per-tensor scale that maps the block scales into the FP8 range.

    Returns:
        Tuple of (packed, scale): uint8 tensor of shape (M, K // 2) with two E2M1 values per
        byte (low nibble first) and float8_e4m3fn block scales of shape (M, K // 16).
    """
    global_scale = global_scale.to(torch.float32)
    blocks = x.to(torch.float32).unflatten(-1, (-1, _NVFP4_BLOCK_SIZE))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # Block scale: maps the block maximum to the E2M1 maximum (6), rounded to FP8.
    scale = (amax * (global_scale / 6.0)).clamp(max=_FP8_MAX).to(_FP8_DTYPE)
    decode_scale = scale.to(torch.float32) / global_scale
    scaled = torch.where(decode_scale > 0, blocks / decode_scale, torch.zeros_like(blocks))
    boundaries = torch.tensor(_E2M1_BOUNDARIES, dtype=torch.float32, device=x.device)
    codes = torch.bucketize(scaled.abs().clamp(max=6.0), boundaries).to(torch.uint8)
    codes = (codes | ((scaled < 0).to(torch.uint8) << 3)).flatten(-2)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed, scale.squeeze(-1)


class CompressedTensorsNVFP4Linear(nn.Module):
    """Linear layer for compressed-tensors W4A4 NVFP4 (`nvfp4-pack-quantized`) models.

    Keeps the checkpoint layout: `weight_packed` (uint8, two E2M1 values per byte, low nibble first),
    `weight_scale` (FP8, one per block of 16 input features) and the per-tensor `weight_global_scale` and
    `input_global_scale`. Activations are dynamically quantized to NVFP4 via `quantize_nvfp4`, using the
    calibrated `input_global_scale`, and the matmul runs through `torch.nn.functional.scaled_mm` with
    two-level (1x16 block + per-tensor) scaling.
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__()
        if in_features % _NVFP4_BLOCK_SIZE != 0:
            raise ValueError(f"NVFP4 needs in_features divisible by {_NVFP4_BLOCK_SIZE}, got {in_features}.")
        self.in_features = in_features
        self.out_features = out_features
        self.weight_packed = nn.Parameter(
            torch.empty(out_features, in_features // 2, dtype=torch.uint8), requires_grad=False
        )
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, in_features // _NVFP4_BLOCK_SIZE, dtype=_FP8_DTYPE), requires_grad=False
        )
        self.weight_global_scale = nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
        self.input_global_scale = nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
        if has_bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output_shape = (*input.shape[:-1], -1)
        x_packed, x_scale = quantize_nvfp4(input.reshape(-1, input.shape[-1]), self.input_global_scale)
        ScalingType = torch.nn.functional.ScalingType
        # compressed-tensors divides the block scales by the global scale; the kernel multiplies by it.
        output = torch.nn.functional.scaled_mm(
            x_packed.view(torch.float4_e2m1fn_x2),
            self.weight_packed.view(torch.float4_e2m1fn_x2).t(),
            [x_scale, self.input_global_scale.to(torch.float32).reciprocal()],
            [ScalingType.BlockWise1x16, ScalingType.TensorWise],
            [self.weight_scale, self.weight_global_scale.to(torch.float32).reciprocal()],
            [ScalingType.BlockWise1x16, ScalingType.TensorWise],
            output_dtype=input.dtype,
        )
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(output_shape)


def _get_fp8_linear(model, full_layer_name):
    """Return the `CompressedTensorsFP8Linear` owning `full_layer_name` (a `weight_scale` key),
    or None if the key belongs to another kind of module (e.g. a non-FP8 group of a mixed config)."""
    module = model.get_submodule(full_layer_name.rsplit(".", 1)[0])
    return module if isinstance(module, CompressedTensorsFP8Linear) else None


class ConvertFP8LinearScale(ConversionOps):
    """Reshape the checkpoint ``weight_scale`` into the row-wise kernel layout at load time.

    compressed-tensors checkpoints store the dequantization scale as ``(out_features, 1)``
    (channel strategy) or a single element (tensor strategy). The row-wise scaled matmul in
    :class:`CompressedTensorsFP8Linear` needs a contiguous float32 ``(1, out_features)`` scale;
    converting once at load time avoids a transpose + expand + copy on every forward call.
    Scales of modules that were not replaced with :class:`CompressedTensorsFP8Linear` pass
    through untouched.
    """

    def convert(self, input_dict, model=None, full_layer_name=None, **kwargs):
        key, scale = next(iter(input_dict.items()))
        scale = scale[0] if isinstance(scale, list) else scale
        module = _get_fp8_linear(model, full_layer_name)
        if module is None:
            return {key: scale}
        scale = scale.to(torch.float32).reshape(1, -1)
        if scale.shape[1] != module.out_features:
            # Tensor strategy: a single scale for all rows. The row-wise kernel cannot mix a
            # row-wise input scale with a tensor-wise weight scale, so expand it once here.
            scale = scale.expand(1, module.out_features).contiguous()
        return {key: scale}

    @property
    def reverse_op(self) -> ConversionOps:
        return RevertFP8LinearScale()


class RevertFP8LinearScale(ConversionOps):
    """Save-time inverse of :class:`ConvertFP8LinearScale`: restore the checkpoint layout,
    ``(out_features, 1)`` for the channel strategy and ``(1, 1)`` for the tensor strategy.
    The strategy is read from the config group targeting the module, so the saved checkpoint
    stays loadable by other compressed-tensors consumers (llm-compressor, vLLM)."""

    def convert(self, input_dict, model=None, full_layer_name=None, **kwargs):
        from compressed_tensors.utils.match import is_match

        key, scale = next(iter(input_dict.items()))
        scale = scale[0] if isinstance(scale, list) else scale
        module = _get_fp8_linear(model, full_layer_name)
        if module is None:
            return {key: scale}

        module_name = full_layer_name.rsplit(".", 1)[0]
        ct_config = model.config.quantization_config.quantization_config
        strategy = None
        for group in ct_config.config_groups.values():
            if group.weights is not None and is_match(module_name, module, group.targets, ct_config.ignore or ()):
                strategy = group.weights.strategy
                break
        if strategy == "tensor":
            # The scale was expanded from a single element at load time; collapse it back.
            return {key: scale[:, :1].clone()}
        return {key: scale.t().contiguous()}

    @property
    def reverse_op(self) -> ConversionOps:
        return ConvertFP8LinearScale()
