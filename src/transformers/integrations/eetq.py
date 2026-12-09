# Copyright 2024 NetEase, Inc. and the HuggingFace Inc. team. All rights reserved.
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
from ..core_model_loading import QuantizationOp
from ..utils import is_torch_available, logging


if is_torch_available():
    import torch
    import torch.nn as nn


logger = logging.get_logger(__name__)


class EetqQuantize(QuantizationOp):
    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    def convert(
        self, input_dict: dict[str, list[torch.Tensor]], full_layer_name: str | None = None, **kwargs
    ) -> dict[str, torch.Tensor]:
        value = next(iter(input_dict.values()))
        value = value[0] if isinstance(value, list) else value

        value_device = value.device
        int8_weight = torch.t(value).contiguous().cpu()
        int8_weight, scales = eetq_kernels_hub.quant_weights(int8_weight, torch.int8, False)

        int8_weight = int8_weight.to(value_device)
        scales = scales.to(value_device)

        return {"weight": int8_weight, "weight_scales": scales}


eetq_kernels_hub = None


class EetqLinearMMFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scales, bias=None):
        # The forward pass can use ctx.
        ctx.save_for_backward(x, weight, scales, bias)
        output = eetq_kernels_hub.w8_a16_gemm(x, weight, scales)
        output = output + bias if bias is not None else output
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, scales, bias = ctx.saved_tensors
        identity = torch.eye(weight.shape[0]).to(weight.device).to(input.dtype)

        # Dequantize the weight
        weight = eetq_kernels_hub.w8_a16_gemm(identity, weight, scales)

        if ctx.needs_input_grad[0]:
            # 2D matrix multiplication, unsqueeze to 3D
            grad_input = grad_output.squeeze(0).matmul(weight.transpose(0, 1)).unsqueeze(0)

        return grad_input, None, None, None


class EetqLinear(nn.Module):
    def __init__(self, in_features, out_features, dtype=torch.int8, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((in_features, out_features), dtype=dtype), requires_grad=False)
        self.weight_scales = nn.Parameter(torch.empty((out_features), dtype=torch.float16))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features), dtype=torch.float16))
        else:
            self.bias = None

    def forward(self, input):
        output = EetqLinearMMFunction.apply(input, self.weight, self.weight_scales, self.bias)
        return output


@torch._dynamo.allow_in_graph
def _load_eetq_kernels() -> None:
    """
    Load the EETQ hub kernel once into the `eetq_kernels_hub` module global.

    `@allow_in_graph` makes `torch.compile` treat the untraceable hub download + dynamic import as a single opaque
    node instead of tracing into it. It may not return a value: an `@allow_in_graph` node's return must be proxyable,
    so it populates the global and `load_eetq_kernels` returns it.

    Raises `ImportError` if the `kernels` package is missing, or the kernel or its symbols cannot be found.
    """
    global eetq_kernels_hub
    if eetq_kernels_hub is not None:
        return

    from ..utils.import_utils import is_kernels_available
    from .hub_kernels import _MISSING_KERNELS_MESSAGE, get_kernel

    if not is_kernels_available():
        raise ImportError(f"eetq kernel unavailable: {_MISSING_KERNELS_MESSAGE}")

    kernel = get_kernel("kernels-community/quantization-eetq", version=1)
    if kernel is None:
        raise ImportError(
            "Failed to load the EETQ kernel — check that `kernels-community/quantization-eetq` "
            "has a build matching the current torch/CUDA."
        )

    missing = [name for name in ("quant_weights", "w8_a16_gemm") if getattr(kernel, name, None) is None]
    if missing:
        raise ImportError(f"EETQ kernel is missing required symbols: {', '.join(missing)}. {_MISSING_KERNELS_MESSAGE}")

    eetq_kernels_hub = kernel


def load_eetq_kernels():
    """Loads the EETQ hub kernels used by `EetqLinear` and `EetqQuantize`."""
    _load_eetq_kernels()
    return eetq_kernels_hub
