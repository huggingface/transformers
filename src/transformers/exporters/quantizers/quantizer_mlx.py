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
"""MLX quantization of an MLX export: the weights of its matmuls, embeddings and experts in MLX's own formats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...utils.import_utils import is_mlx_available
from ..configs import ExportFormat
from .base import ExportQuantizer, QuantizationConfigMixin


if is_mlx_available():
    import mlx.core as mx


@dataclass
class MLXQuantizationConfig(QuantizationConfigMixin):
    """
    Arguments of `mx.quantize`: each weight quantized along its rows in groups of `group_size` values to `bits` bits,
    in MLX's `mode` (`"affine"`, as `mlx_lm.convert` quantizes, or `"mxfp4"`, `"mxfp8"`, `"nvfp4"`). See
    [`mx.quantize`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html).
    """

    group_size: int = 64
    bits: int = 4
    mode: str = "affine"


class MLXQuantizer(ExportQuantizer):
    """
    Quantize an MLX export's weights in MLX's own formats, as `mlx_lm.convert` does: each weight rounded to its group's
    grid, no calibration. Its linear layers run as `mx.quantized_matmul`, its embeddings gather the rows they read and
    dequantize them, and its experts run as `mx.gather_qmm`. The graphs of one export share each quantized weight.

    Args:
        config ([`MLXQuantizationConfig`], *optional*):
            The format, `mx.quantize`'s arguments (4-bit affine in groups of 64 by default).
        modules_to_not_convert (`list[str]`, *optional*):
            Weights to keep as they are, by a part of their name in the model (`"lm_head"`).

    Example:

    ```python
    >>> from transformers.exporters import MLXConfig, MLXExporter, MLXQuantizationConfig, MLXQuantizer

    >>> quantizer = MLXQuantizer(MLXQuantizationConfig(bits=4, group_size=64))
    >>> exported = MLXExporter().export_for_generation(model, inputs, MLXConfig(quantizer=quantizer))
    ```
    """

    supported_formats = (ExportFormat.MLX,)
    required_packages = ("mlx",)

    def __init__(self, config: MLXQuantizationConfig | None = None, modules_to_not_convert: list[str] | None = None):
        super().__init__()
        self.config = config or MLXQuantizationConfig()
        self.modules_to_not_convert = modules_to_not_convert or []
        # Each weight's quantized parts, by the array: the graphs of one export (prefill and decode) share them
        self._quantized: dict[int, tuple] = {}

    def quantize(self, model: Any, sample_inputs: dict[str, Any], export_format: ExportFormat) -> Any:
        """`model`, an `MLXProgram`, with its weights quantized and the nodes reading them rewritten."""
        quantization = self.config.to_kwargs()
        graph, weights = model.graph, model.weights
        uses = _weight_uses(graph)
        candidates = {
            key
            for key, (name, *_) in graph["weights"].items()
            if uses.get(key)
            and not any(part in name for part in self.modules_to_not_convert)
            and all(
                _quantizable(node, position, weights[key], quantization["group_size"]) for node, position in uses[key]
            )
        }
        # A node reading several weights (the experts' gate|up and down) runs quantized with all of them or none
        changed = True
        while changed:
            changed = False
            for node in graph["nodes"]:
                keys = set(_weight_arguments(node))
                if keys & candidates and not keys <= candidates:
                    candidates -= keys
                    changed = True
        quantized = {}
        for key in candidates:
            weight = weights[key]
            parts = self._quantized.get(id(weight))
            if parts is None:
                # Computed now: left lazy, every call of the graph would quantize the weight again
                parts = self._quantized[id(weight)] = (weight, *mx.quantize(weight, **quantization))
                mx.eval(parts[1:])
            suffixes = ("", ".scales", ".biases")[: len(parts) - 1]
            weights.update({key + suffix: part for suffix, part in zip(suffixes, parts[1:])})
            quantized[key] = {**quantization, "parts": list(suffixes)}
        for node in graph["nodes"]:
            _rewrite(node, quantized)
        graph["quantized"] = {**graph.get("quantized", {}), **quantized}
        return model


# The ops whose weight a quantized one replaces, with the argument it is, and the quantized op running them
_QUANTIZED_OPS = {
    "aten.linear.default": ((1,), "transformers.exporters.mlx_ops.quantized_linear"),
    "aten.embedding.default": ((0,), "transformers.exporters.mlx_ops.quantized_embedding"),
    "transformers_mlx.moe_experts.default": ((3, 4), "transformers.exporters.mlx_kernels.quantized_moe_experts"),
}


def _reference(value) -> str | None:
    return value.get("__node__") if isinstance(value, dict) else None


def _weight_arguments(node: dict) -> list[str]:
    """The values `node` reads as the weights its quantized op would replace."""
    positions, _ = _QUANTIZED_OPS.get(node["target"], ((), None))
    return [_reference(node["args"][position]) for position in positions if position < len(node["args"])]


def _weight_uses(graph: dict) -> dict[str, list[tuple[dict, int]]]:
    """Each value's reads, as `(node, argument position)`: a position past the arguments for a keyword's."""
    uses = {}
    for node in graph["nodes"]:
        for position, arg in enumerate(node["args"]):
            if (name := _reference(arg)) is not None:
                uses.setdefault(name, []).append((node, position))
        for arg in node["kwargs"].values():
            if (name := _reference(arg)) is not None:
                uses.setdefault(name, []).append((node, -1))
    return uses


def _quantizable(node: dict, position: int, weight, group_size: int) -> bool:
    """Whether `weight`, read by `node` at `position`, can be quantized there: an op with a quantized version, reading it
    as its weight, whose rows split into groups."""
    positions, _ = _QUANTIZED_OPS.get(node["target"], ((), None))
    expected_ndim = 3 if node["target"].startswith("transformers_mlx") else 2
    return (
        position in positions
        and weight.ndim == expected_ndim
        and mx.issubdtype(weight.dtype, mx.floating)
        and weight.shape[-1] % group_size == 0
    )


def _rewrite(node: dict, quantized: dict[str, dict]) -> None:
    """`node` as its quantized op where the weights it reads are quantized: each weight argument becomes its parts, and
    the format the op's keyword arguments."""
    positions, target = _QUANTIZED_OPS.get(node["target"], ((), None))
    weights = _weight_arguments(node)
    if target is None or not weights or any(weight not in quantized for weight in weights):
        return
    args = []
    for position, arg in enumerate(node["args"]):
        if position in positions:
            key = _reference(arg)
            parts = quantized[key]["parts"]
            args += [{"__node__": key + suffix} if suffix in parts else None for suffix in ("", ".scales", ".biases")]
        else:
            args.append(arg)
    if node["target"] == "aten.linear.default" and len(args) == 4:
        # No bias
        args.append(None)
    quantization = quantized[weights[0]]
    node["target"] = target
    node["args"] = args
    node["kwargs"] = {name: quantization[name] for name in ("group_size", "bits", "mode")}
