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
"""POC: int8 weight-only matmul on Apple Silicon (MPS) for `transformers serve`.

Swaps every eligible `nn.Linear` for an affine-quantized layer backed by the Hub
kernel `kernels-community/mlx-quantization-metal-kernels` (MLX affine int8, Metal).
Decode on MPS is memory-bandwidth bound on weight bytes, so halving them (fp16->int8)
~doubles single-stream throughput and roughly halves weight memory. Opt-in via the
`TRANSFORMERS_SERVE_MLX_INT8=1` env var; no effect on any other backend/device.
"""

from ...utils import logging


logger = logging.get_logger(__name__)

KERNEL_REPO = "kernels-community/mlx-quantization-metal-kernels"
KERNEL_VERSION = 2
# Group size must divide every Linear's in_features. 64 fits common hidden/FFN dims
# (e.g. Mellum 3072 and 8256) where 128 does not.
GROUP_SIZE = 64
BITS = 8

_KM = None


def _get_km():
    global _KM
    if _KM is None:
        from kernels import get_kernel

        _KM = get_kernel(KERNEL_REPO, version=KERNEL_VERSION)
    return _KM


def is_available() -> bool:
    """Whether the int8-on-Metal path can run (MPS present and the kernel importable)."""
    try:
        import torch

        if not torch.backends.mps.is_available():
            return False
        _get_km()
        return True
    except Exception as exc:  # pragma: no cover - environment probe
        logger.warning(f"MLX int8 kernel unavailable: {exc}")
        return False


class MlxQuantLinear:
    """An `nn.Linear` re-expressed as MLX affine-quantized weights + a Metal matmul.

    Defined as a factory returning a concrete `nn.Module` subclass instance so this
    file imports with no hard torch dependency at module load.
    """

    def __new__(cls, linear, group_size: int = GROUP_SIZE, bits: int = BITS):
        import torch.nn as nn

        km = _get_km()

        class _MlxQuantLinear(nn.Module):
            def __init__(self, linear, group_size, bits):
                super().__init__()
                weight = linear.weight.detach()
                self.out_features, self.in_features = weight.shape
                self.group_size = group_size
                self.bits = bits
                wq, scales, biases = km.quantize(weight, group_size, bits)
                self.register_buffer("wq", wq, persistent=False)
                self.register_buffer("scales", scales, persistent=False)
                self.register_buffer("biases", biases, persistent=False)
                bias = linear.bias.detach() if linear.bias is not None else None
                self.register_buffer("bias", bias, persistent=False)

            def forward(self, x):
                import torch

                orig = x.shape
                x2 = x.reshape(-1, self.in_features).to(torch.float16)
                y = km.quantized_matmul(
                    x2,
                    self.wq,
                    self.scales,
                    self.biases,
                    transpose=True,
                    group_size=self.group_size,
                    bits=self.bits,
                )
                y = y.reshape(*orig[:-1], self.out_features)
                if self.bias is not None:
                    y = y + self.bias
                return y.to(x.dtype)

        return _MlxQuantLinear(linear, group_size, bits)


def convert_to_mlx_int8(model, group_size: int = GROUP_SIZE, bits: int = BITS, skip=()):
    """Swap every eligible `nn.Linear` in `model` in place. Returns (n_converted, skipped_names)."""
    import gc

    import torch
    import torch.nn as nn

    converted = 0
    skipped_names = []
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    for name, lin in linears:
        if any(s in name for s in skip):
            skipped_names.append(name)
            continue
        if lin.in_features % group_size:  # group must divide K
            skipped_names.append(name)
            continue
        new = MlxQuantLinear(lin, group_size, bits)
        lin._parameters.pop("weight", None)  # free the fp16 weight before the swap
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, new)
        converted += 1
        if converted % 16 == 0:
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return converted, skipped_names
