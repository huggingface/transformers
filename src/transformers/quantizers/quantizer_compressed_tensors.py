# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

from copy import deepcopy

from ..utils import is_compressed_tensors_available, is_torch_available, is_torch_greater_or_equal, logging
from ..utils.quantization_config import CompressedTensorsConfig
from .base import HfQuantizer


if is_torch_available():
    import torch

    from ..core_model_loading import WeightConverter
    from ..integrations.compressed_tensors import CompressedTensorsDequantize


logger = logging.get_logger(__name__)


def _is_fp8_scheme(scheme) -> bool:
    """Whether a scheme uses FP8 weights with tensor/channel scales supported by the row-wise kernel, or block
    scales supported by the block-wise kernel. The group strategy (including MXFP8) is excluded."""
    weights = scheme.weights
    return (
        weights is not None
        and weights.type == "float"
        and weights.num_bits == 8
        and weights.strategy in ("channel", "tensor", "block")
    )


def _is_fp8_block_scheme(scheme) -> bool:
    """Whether an FP8 scheme uses the block strategy, which the row-wise kernel cannot run."""
    return scheme.weights.strategy == "block"


def _has_fp8_block_kernel_scheme(scheme) -> bool:
    """Whether a block-wise FP8 scheme is W8A8 with 128x128 blocks (the only variant with a matmul kernel)."""
    activations = scheme.input_activations
    return (
        list(scheme.weights.block_structure) == [128, 128]
        and activations is not None
        and activations.type == "float"
        and activations.num_bits == 8
    )


def _is_mxfp8_scheme(scheme, default_format=None) -> bool:
    """Whether a compressed-tensors scheme is W8A8 MXFP8 (the only MXFP8 variant with a matmul kernel)."""
    activations = scheme.input_activations
    return (
        (scheme.format or default_format) == "mxfp8-quantized"
        and activations is not None
        and activations.type == "float"
        and activations.num_bits == 8
    )


def _is_mxfp4_scheme(scheme, default_format=None) -> bool:
    """Whether a compressed-tensors scheme is W4A4 MXFP4 (the only MXFP4 variant with a matmul kernel)."""
    activations = scheme.input_activations
    return (
        (scheme.format or default_format) == "mxfp4-pack-quantized"
        and activations is not None
        and activations.type == "float"
        and activations.num_bits == 4
    )


def _is_nvfp4_scheme(scheme, default_format=None) -> bool:
    """Whether a compressed-tensors scheme is W4A4 NVFP4 (the only NVFP4 variant with a matmul kernel)."""
    activations = scheme.input_activations
    return (
        (scheme.format or default_format) == "nvfp4-pack-quantized"
        and activations is not None
        and activations.type == "float"
        and activations.num_bits == 4
    )


class CompressedTensorsHfQuantizer(HfQuantizer):
    """
    Quantizer for the compressed_tensors package. Loads and restores models to
    quantized state with compressed_tensors.

    With `use_optimized_inference=True`, FP8 checkpoints are kept in FP8 and their matmuls run through
    row-wise FP8 kernels (`torch.nn.functional.scaled_mm`) via `CompressedTensorsFP8Linear`, when FP8 matmul
    hardware is available (CUDA SM89+, XPU, or MPS with torch >= 2.15). This is opt-in and inference only.
    FP8 layers quantized with the block strategy (`block_structure=[128, 128]`, W8A8) run through block-wise
    `scaled_mm` via `CompressedTensorsFP8BlockLinear` on CUDA SM90 (cuBLASLt >= 12.9) or XPU.
    Likewise, W4A4 MXFP4 layers run through block-scaled MXFP4 `scaled_mm` via `CompressedTensorsMXFP4Linear`
    on Intel XPU with native MXFP4 support (Xe3P+) and torch >= 2.15, W4A4 NVFP4 layers via
    `CompressedTensorsNVFP4Linear` on the same hardware, and W8A8 MXFP8 layers via
    `CompressedTensorsMXFP8Linear` on Intel XPU with torch >= 2.15.

    Otherwise the model goes through the regular compressed-tensors route: `dequantize=True`
    dequantizes the weights at load time, while `dequantize=False` leaves them compressed and lets
    compressed-tensors decompress them on the first forward pass.
    """

    requires_calibration = True
    quantization_config: CompressedTensorsConfig

    def __init__(self, quantization_config: CompressedTensorsConfig, **kwargs):
        super().__init__(quantization_config, **kwargs)

        # Call post_init here to ensure proper config setup when `dequantize` /
        # `use_optimized_inference` are provided directly via CompressedTensorsConfig, and to avoid
        # duplicate logging.

        quantization_config.post_init()
        from compressed_tensors.compressors import ModelCompressor

        self.compressor = ModelCompressor.from_compression_config(quantization_config)

    def validate_environment(self, *args, **kwargs):
        if not is_compressed_tensors_available():
            raise ImportError(
                "Using `compressed_tensors` quantized models requires compressed-tensors>=0.15.0: "
                "`pip install compressed-tensors>=0.15.0`"
            )

        # `use_optimized_inference` has been resolved against the checkpoint by
        # `CompressedTensorsConfig.post_init`; what is left to check is whether the hardware can run
        # the kernels. When it cannot, the model goes through the regular compressed-tensors route.
        self.use_fp8_kernel = (
            self.quantization_config.use_optimized_inference and self.quantization_config.has_fp8_modules
        )
        self.use_mxfp4_kernel = (
            self.quantization_config.use_optimized_inference and self.quantization_config.has_mxfp4_modules
        )
        # MPS has FP8 tensors and a `torch._scaled_mm_v2` kernel from torch 2.15 on.
        has_fp8_kernel = (
            torch.xpu.is_available()
            or (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9))
            or (torch.backends.mps.is_available() and is_torch_greater_or_equal("2.15", accept_dev=True))
        )
        if self.use_fp8_kernel and not has_fp8_kernel:
            logger.warning_once(
                "Ignoring `use_optimized_inference=True`: FP8 matmul kernels need a CUDA GPU with compute capability "
                ">= 8.9 (e.g. 4090/H100), an Intel XPU, or Apple silicon (MPS) with torch >= 2.15, and none was found."
            )
            self.use_fp8_kernel = False

        from ..integrations.compressed_tensors import has_mxfp4_kernel, has_mxfp8_kernel, has_nvfp4_kernel

        self.use_nvfp4_kernel = (
            self.quantization_config.use_optimized_inference and self.quantization_config.has_nvfp4_modules
        )
        if self.use_nvfp4_kernel and not has_nvfp4_kernel():
            logger.warning_once(
                "Ignoring `use_optimized_inference=True` for NVFP4 layers: the NVFP4 matmul kernel needs an Intel XPU "
                "with native FP4 support (Xe3P+) and torch >= 2.15, and none was found."
            )
            self.use_nvfp4_kernel = False

        self.use_mxfp8_kernel = (
            self.quantization_config.use_optimized_inference and self.quantization_config.has_mxfp8_modules
        )
        if self.use_mxfp8_kernel and not has_mxfp8_kernel():
            logger.warning_once(
                "Ignoring `use_optimized_inference=True` for MXFP8 layers: the MXFP8 matmul kernel needs an Intel XPU "
                "and torch >= 2.15, and none was found."
            )
            self.use_mxfp8_kernel = False

        if self.use_mxfp4_kernel and not has_mxfp4_kernel():
            logger.warning_once(
                "Ignoring `use_optimized_inference=True` for MXFP4 layers: the MXFP4 matmul kernel needs an Intel XPU "
                "with native MXFP4 support (Xe3P+) and torch >= 2.15, and none was found."
            )
            self.use_mxfp4_kernel = False

    def _process_model_before_weight_loading(self, model, **kwargs):
        if self.quantization_config.dequantize:
            # The model stays dense: the `dequantize` load operation runs on every checkpoint weight
            return
        from compressed_tensors.quantization import apply_quantization_config

        ct_config = deepcopy(self.compressor.quantization_config)
        if self.use_fp8_kernel:
            from ..integrations.compressed_tensors import (
                CompressedTensorsFP8BlockLinear,
                CompressedTensorsFP8Linear,
                has_fp8_block_kernel,
                replace_with_compressed_tensors_fp8_linear,
            )

            # Quantization may only target a subset of the layers: each config group scopes
            # its scheme with `targets` (class names or `re:` regexes) minus `ignore`.
            fp8_groups = {
                name: group for name, group in ct_config.config_groups.items() if _is_fp8_scheme(group)
            }
            block_groups = {name: group for name, group in fp8_groups.items() if _is_fp8_block_scheme(group)}
            if block_groups and not (
                has_fp8_block_kernel() and all(_has_fp8_block_kernel_scheme(group) for group in block_groups.values())
            ):
                # These groups stay in `ct_config` and go through the regular compressed-tensors route.
                logger.warning_once(
                    "Ignoring `use_optimized_inference=True` for block-wise FP8 layers: the block-wise FP8 matmul "
                    "kernel needs `block_structure=[128, 128]`, FP8 input activations, and a CUDA GPU with compute "
                    "capability 9.x (e.g. H100) and CUDA >= 12.9 or an Intel XPU, with torch >= 2.10."
                )
                fp8_groups = {name: group for name, group in fp8_groups.items() if name not in block_groups}
                block_groups = {}
            ct_config.config_groups = {
                name: group for name, group in ct_config.config_groups.items() if name not in fp8_groups
            }
            self.modules_to_not_convert = self.get_modules_to_not_convert(model, None, model._keep_in_fp32_modules)
            rowwise_groups = {name: group for name, group in fp8_groups.items() if name not in block_groups}
            for groups, linear_cls in (
                (rowwise_groups, CompressedTensorsFP8Linear),
                (block_groups, CompressedTensorsFP8BlockLinear),
            ):
                if groups:
                    replace_with_compressed_tensors_fp8_linear(
                        model,
                        targets=[target for group in groups.values() for target in group.targets],
                        ignore=ct_config.ignore,
                        modules_to_not_convert=self.modules_to_not_convert,
                        linear_cls=linear_cls,
                    )
        if self.use_mxfp8_kernel:
            from ..integrations.compressed_tensors import (
                CompressedTensorsMXFP8Linear,
                replace_with_compressed_tensors_fp8_linear,
            )

            mxfp8_groups = {
                name: group
                for name, group in ct_config.config_groups.items()
                if _is_mxfp8_scheme(group, ct_config.format)
            }
            ct_config.config_groups = {
                name: group for name, group in ct_config.config_groups.items() if name not in mxfp8_groups
            }
            self.modules_to_not_convert = self.get_modules_to_not_convert(model, None, model._keep_in_fp32_modules)
            replace_with_compressed_tensors_fp8_linear(
                model,
                targets=[target for group in mxfp8_groups.values() for target in group.targets],
                ignore=ct_config.ignore,
                modules_to_not_convert=self.modules_to_not_convert,
                linear_cls=CompressedTensorsMXFP8Linear,
            )
        if self.use_nvfp4_kernel:
            from ..integrations.compressed_tensors import (
                CompressedTensorsNVFP4Linear,
                replace_with_compressed_tensors_fp8_linear,
            )

            nvfp4_groups = {
                name: group
                for name, group in ct_config.config_groups.items()
                if _is_nvfp4_scheme(group, ct_config.format)
            }
            ct_config.config_groups = {
                name: group for name, group in ct_config.config_groups.items() if name not in nvfp4_groups
            }
            self.modules_to_not_convert = self.get_modules_to_not_convert(model, None, model._keep_in_fp32_modules)
            replace_with_compressed_tensors_fp8_linear(
                model,
                targets=[target for group in nvfp4_groups.values() for target in group.targets],
                ignore=ct_config.ignore,
                modules_to_not_convert=self.modules_to_not_convert,
                linear_cls=CompressedTensorsNVFP4Linear,
            )
        if self.use_mxfp4_kernel:
            from ..integrations.compressed_tensors import replace_with_compressed_tensors_mxfp4_linear

            mxfp4_groups = {
                name: group
                for name, group in ct_config.config_groups.items()
                if _is_mxfp4_scheme(group, ct_config.format)
            }
            ct_config.config_groups = {
                name: group for name, group in ct_config.config_groups.items() if name not in mxfp4_groups
            }
            self.modules_to_not_convert = self.get_modules_to_not_convert(model, None, model._keep_in_fp32_modules)
            replace_with_compressed_tensors_mxfp4_linear(
                model,
                targets=[target for group in mxfp4_groups.values() for target in group.targets],
                ignore=ct_config.ignore,
                modules_to_not_convert=self.modules_to_not_convert,
            )

        apply_quantization_config(model, ct_config, run_compressed=False)
        # Packed formats (e.g. int4 `weight_packed`) need the compressed module layout to
        # receive the checkpoint tensors.
        if self.quantization_config.is_quantization_compressed:
            weight_dtypes = {
                module: module.weight.dtype
                for module in model.modules()
                if hasattr(module, "quantization_scheme") and hasattr(module, "weight")
            }
            self.compressor.compress_model(model=model)

            # compressed-tensors decompresses the weights on the first forward pass, in the dtype of their scale.
            # MX formats store uint8 scales and always decompress to bfloat16: cast the weights back to their dtype.
            # Registered after the decompression hook of `compress_model`, so it runs right after it.
            def restore_weight_dtypes(model, args):
                for module, dtype in weight_dtypes.items():
                    module.weight.data = module.weight.data.to(dtype)
                handle.remove()

            handle = model.register_forward_pre_hook(restore_weight_dtypes)

    @property
    def is_trainable(self):
        # The FP8/MXFP8/MXFP4/NVFP4 kernel paths are inference-only; load with `dequantize=True` to fine-tune.
        return not (self.use_fp8_kernel or self.use_mxfp8_kernel or self.use_mxfp4_kernel or self.use_nvfp4_kernel)

    @property
    def is_compileable(self) -> bool:
        return True

    def is_qat_trainable(self) -> bool:
        """Loaded Models can carry out quantization aware training"""
        if self.use_fp8_kernel or self.use_mxfp8_kernel or self.use_mxfp4_kernel or self.use_nvfp4_kernel:
            return False
        # models need to be decompressed carry out qat
        return self.quantization_config.dequantize or not self.quantization_config.is_quantization_compressed

    def is_serializable(self) -> bool:
        """Models quantized using compressed tensors can be saved to disk"""
        return True

    def get_weight_conversions(self):
        """On the FP8 kernel path, a generic converter reshapes the checkpoint ``weight_scale``
        tensors into the row-wise kernel layout once at load time — see
        :class:`ConvertFP8LinearScale`."""
        if not self.use_fp8_kernel:
            return super().get_weight_conversions()

        from ..integrations.compressed_tensors import ConvertFP8LinearScale

        return [
            WeightConverter(
                source_patterns=["weight_scale"],
                target_patterns=["weight_scale"],
                operations=[ConvertFP8LinearScale()],
            )
        ]

    # Every name a compressed-tensors format stores for a weight; a checkpoint only has its own format's
    serialized_names = {
        "weight": [
            "weight",
            "weight_scale",
            "weight_zero_point",
            "weight_global_scale",
            "weight_packed",
            "weight_shape",
        ]
    }

    def get_load_operations(self):
        # No `deserialize`: the serialized tensors load as is into the params compressed-tensors creates
        return {"dequantize": CompressedTensorsDequantize}
