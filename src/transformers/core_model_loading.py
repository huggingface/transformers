# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
"""Core helpers for loading model checkpoints."""

from __future__ import annotations

import math
import os
import re
import traceback
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from itertools import chain
from typing import TYPE_CHECKING, Any

import torch

from .distributed.sharding_utils import DtensorShardOperation, _dtensor_from_local_like
from .distributed.utils import is_dtensor
from .integrations.accelerate import get_device, offload_weight
from .utils import is_env_variable_true
from .utils.loading_report import LoadStateDictInfo, trace_loading
from .utils.logging import get_logger, tqdm


if TYPE_CHECKING:
    from .modeling_utils import LoadStateDictConfig, PreTrainedModel
    from .quantizers import HfQuantizer


logger = get_logger(__name__)


def build_glob_alternation(
    globs: list[WeightRenaming | WeightConverter | str],
) -> tuple[re.Pattern, dict[str, str], dict[str, str]]:
    """
    Build a single alternation regex with one named group per glob.
    """
    src_group_to_glob: dict[str, str] = {}
    tgt_group_to_glob: dict[str, str] = {}
    branches: list[str] = []
    i = 0
    for glob in globs:
        if isinstance(glob, (WeightRenaming, WeightConverter)):
            for src in glob.source_patterns:
                group_name = f"g{i}"
                src_group_to_glob[group_name] = src
                i += 1
                body = src.replace("*", r".*")
                branches.append(f"(?P<{group_name}>{body})")
                tgt_group_to_glob[group_name] = glob.target_patterns[0]  # we index with the first target
        else:
            group_name = f"g{i}"
            src_group_to_glob[group_name] = glob
            i += 1
            body = glob
            body = body.replace("*", r".*")
            branches.append(f"(?P<{group_name}>{body})")
            tgt_group_to_glob[group_name] = glob

    alternation = re.compile("|".join(branches))
    return alternation, src_group_to_glob, tgt_group_to_glob


class ConversionOps(ABC):
    """Base class for weight conversion operations."""

    # Set True on an op that maps several sources to several targets (e.g. Ernie VL experts).
    # Ops outside core can opt in without core importing them.
    supports_many_to_many = False

    def __repr__(self):
        if hasattr(self, "dim"):
            return f"{self.__class__.__name__}(dim={self.dim})"
        else:
            return f"{self.__class__.__name__}"

    @abstractmethod
    def convert(
        self, input_dict: dict[str, Any], source_patterns: list[str], target_patterns: list[str], **kwargs
    ) -> dict[str, list[torch.Tensor]]:
        raise NotImplementedError

    @property
    def reverse_op(self) -> ConversionOps:
        raise NotImplementedError


class QuantizationOp(ConversionOps):
    """Base class for quantization ops acting across components (`{component: {pattern: tensors}}`).

    `apply(...)` zips matching components per `(pattern, index)` and calls `convert(...)` on
    `{component: tensor}`, always writing back to `{component: {pattern: [tensor]}}`.
    Final parameter names are produced at emit time by re-applying `hf_quantizer.resolve_key`.
    """

    def __init__(self, hf_quantizer: Any = None):
        self.hf_quantizer: Any = hf_quantizer

    def convert(self, input_dict: dict[Any, Any], full_layer_name: str = "", **kwargs) -> dict[Any, torch.Tensor]:
        return {component: (value[0] if isinstance(value, list) else value) for component, value in input_dict.items()}

    def apply(
        self,
        collected: dict[Any, dict[str, Any]],
        prefix: str,
        suffix: str,
        layer_name: str,
        **common_kwargs,
    ) -> dict[Any, dict[str, list[torch.Tensor]]]:
        """Run `self.convert` across components for each `(pattern, index)` in `collected`."""
        patterns = list(dict.fromkeys(pattern for mapping in collected.values() for pattern in mapping))
        output: dict[Any, dict[str, list[torch.Tensor]]] = defaultdict(lambda: defaultdict(list))

        for pattern in patterns:
            per_component = {}
            for component, mapping in collected.items():
                if pattern in mapping:
                    value = mapping[pattern]
                    per_component[component] = value if isinstance(value, list) else [value]
            num_items = max((len(tensors) for tensors in per_component.values()), default=0)

            for index in range(num_items):
                component_slice = {
                    component: tensors[index] for component, tensors in per_component.items() if index < len(tensors)
                }
                full_layer_name = f"{prefix}{pattern.replace('*', str(index))}{suffix}"
                converted = self.convert(
                    input_dict=component_slice,
                    full_layer_name=full_layer_name,
                    target_layer_name=layer_name,
                    **common_kwargs,
                )
                for output_component, value in converted.items():
                    tensor = value[0] if isinstance(value, list) else value
                    output[output_component][pattern].append(tensor)
        return output


class _IdentityOp(ConversionOps):
    """Pass-through reverse op for dequantize operations.

    Dequantized weights are already in their target dtype and should be
    saved as-is without any conversion.
    """

    def convert(self, input_dict: dict[str, Any], **kwargs) -> dict[str, Any]:
        return input_dict

    @property
    def reverse_op(self) -> ConversionOps:
        return _IdentityOp()


class Chunk(ConversionOps):
    """Split a tensor along `dim` into equally sized chunks. Additionally, `num_shards_attribute` is a config field to read
    to know how many tensors to chunk into. Useful when concatenating an arbitrary number of tensors."""

    def __init__(self, dim: int = 0, num_shards_attribute: str | None = None):
        self.dim = dim
        self.num_shards_attribute = num_shards_attribute

    @torch.no_grad
    def convert(
        self, input_dict: dict[str, torch.Tensor], source_patterns: list[str], target_patterns: list[str], **kwargs
    ) -> dict[str, torch.Tensor]:
        if len(input_dict) > 1:
            raise ValueError("Undefined Operation encountered")
        tensors = next(iter(input_dict.values()))
        tensor = tensors[0] if isinstance(tensors, list) else tensors
        targets = self.get_target_patterns(target_patterns, **kwargs)
        num_shards = len(targets)
        chunks = tuple(chunk.contiguous() for chunk in torch.chunk(tensor, num_shards, dim=self.dim))
        return dict(zip(targets, chunks))

    def get_target_patterns(self, target_patterns: list[str], **kwargs) -> list[str]:
        if self.num_shards_attribute is None:
            return target_patterns
        # In this case we need to use the config to know how many chunks to create
        else:
            if len(target_patterns) > 1:
                raise ValueError("Undefined Operation encountered")
            subconfig = kwargs["config"].get_text_config()
            num_shards = getattr(subconfig, self.num_shards_attribute)
            target_patterns = [target_patterns[0].replace("*", str(i)) for i in range(num_shards)]
            return target_patterns

    @property
    def reverse_op(self) -> ConversionOps:
        return Concatenate(self.dim, self.num_shards_attribute)


class Split(ConversionOps):
    """Split a tensor along `dim` into one piece per target, sized like that target's model parameter.
    WARNING this op is not TP-safe, a sharded fused tensor needs each target's local slice, not the full parameter sizes."""

    def __init__(self, dim: int = 0):
        self.dim = dim

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        source_patterns: list[str],
        target_patterns: list[str],
        full_layer_name: str,
        model: PreTrainedModel,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if len(input_dict) > 1:
            raise ValueError("Undefined Operation encountered")
        tensors = next(iter(input_dict.values()))
        tensor = tensors[0] if isinstance(tensors, list) else tensors
        sizes = [
            model.get_parameter(full_layer_name.replace(target_patterns[0], target)).shape[self.dim]
            for target in target_patterns
        ]
        chunks = torch.split(tensor, sizes, dim=self.dim)
        return {target: chunk.contiguous() for target, chunk in zip(target_patterns, chunks)}

    @property
    def reverse_op(self) -> ConversionOps:
        return Concatenate(self.dim)


class Concatenate(ConversionOps):
    """Concatenate tensors along `dim`. Additionally, if concatenating an aribitrary number of tensors, `num_shards_attribute` is
    a config field to read to know how many tensors to recreate when using the opposite Ops."""

    def __init__(self, dim: int = 0, num_shards_attribute: str | None = None):
        self.dim = dim
        self.num_shards_attribute = num_shards_attribute

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        target_pattern = self.get_target_pattern(target_patterns)
        all_tensors = []

        for source_pattern in source_patterns:
            if source_pattern not in input_dict:
                continue
            # Immediately free the input_dict, so that we do not keep many copies simultaneously - otherwise we have to
            # wait for this function to return to be able to clean-up, which will not get garbage collected as fast as if
            # everything is freed right now
            tensors = input_dict.pop(source_pattern)
            if isinstance(tensors, list):
                all_tensors.extend(tensors)
            else:
                all_tensors.append(tensors)
        return {target_pattern: torch.cat(all_tensors, dim=self.dim)}

    def get_target_pattern(self, target_patterns: list[str]) -> str:
        # Here we always return the target pattern
        if len(target_patterns) > 1:
            raise ValueError("Undefined Operation encountered!")
        return target_patterns[0]

    @property
    def reverse_op(self) -> ConversionOps:
        return Chunk(self.dim, self.num_shards_attribute)


class Interleave(ConversionOps):
    """Deinterleaves a tensor along `dim` by splitting in two and transposing. Reshapes param back to its original size."""

    def __init__(self, dim: int = 0, inverse: bool = False):
        self.dim = dim
        self.inverse = inverse

    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor

        # Split into two in given dim and transpose to interleave along it
        shape = list(tensor.shape)
        if self.inverse:
            shape[self.dim : self.dim + 1] = [2, shape[self.dim] // 2]
        else:
            shape[self.dim : self.dim + 1] = [shape[self.dim] // 2, 2]

        tensor = tensor.reshape(shape).transpose(self.dim, self.dim + 1).reshape(tensor.shape).contiguous()
        return {target_patterns[0]: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        # can use the same dim and it will inverse it back
        return Interleave(self.dim, inverse=not self.inverse)


class MergeModulelist(ConversionOps):
    """
    Merge a list of tensors into a single tensor along the first dimension.
    We explicitly define this because for EP or TP you want to make sure you know what you are doing!

    """

    def __init__(self, dim: int = 0):
        self.dim = dim

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        single_mapping = len(source_patterns) == 1 and len(target_patterns) == 1
        merged: dict[str, torch.Tensor] = {}
        for source_pattern in list(input_dict.keys()):
            tensors = input_dict.pop(source_pattern)
            target_pattern = target_patterns[0] if single_mapping else source_pattern
            if isinstance(tensors, torch.Tensor):
                merged[target_pattern] = tensors
            else:
                merged[target_pattern] = torch.stack(tensors, dim=self.dim)
        return merged

    @property
    def reverse_op(self) -> ConversionOps:
        return SplitModulelist(self.dim)


class SplitModulelist(ConversionOps):
    """Inverse of `MergeModulelist` using explicit split sizes per group."""

    def __init__(self, dim: int = 0):
        self.dim = dim

    @torch.no_grad
    def convert(
        self, input_dict: dict[str, torch.Tensor], source_patterns: list[str], target_patterns: list[str], **kwargs
    ) -> dict[str, torch.Tensor]:
        single_mapping = len(source_patterns) == 1 and len(target_patterns) == 1
        all_tensors = {}
        for source_pattern, tensors in input_dict.items():
            tensor = tensors[0] if isinstance(tensors, list) else tensors
            sizes = tensor.size(self.dim)
            pattern = target_patterns[0] if single_mapping else source_pattern
            targets = [pattern.replace("*", f"{i}") for i in range(sizes)]
            chunks = torch.chunk(tensor, sizes, dim=self.dim)
            # Squeeze only the split dim, so a tensor keeps its own size-1 dims
            all_tensors.update({target: chunk.squeeze(self.dim) for target, chunk in zip(targets, chunks)})
        return all_tensors

    @property
    def reverse_op(self) -> ConversionOps:
        return MergeModulelist(self.dim)


class Transpose(ConversionOps):
    """
    Transposes the given tensor along dim0 and dim1.
    """

    def __init__(self, dim0: int = 0, dim1: int = 1, check_dims: bool = False):
        self.dim0 = dim0
        self.dim1 = dim1
        self.check_dims = check_dims

    @torch.no_grad
    def convert(
        self, input_dict: dict[str, torch.Tensor], source_patterns: list[str], target_patterns: list[str], **kwargs
    ) -> dict[str, torch.Tensor]:
        target_pattern = self.get_target_pattern(input_dict, source_patterns, target_patterns)
        tensors = next(iter(input_dict.values()))
        tensor = tensors[0] if isinstance(tensors, list) else tensors
        # In this case, always transpose
        if not self.check_dims:
            return {target_pattern: torch.transpose(tensor, dim0=self.dim0, dim1=self.dim1).contiguous()}
        # In this case, check the shapes before transposing
        else:
            # NOTE: this rely on the first param name, so cannot be used for many-to-one operation
            expected_shape = kwargs["model"].get_parameter(kwargs["full_layer_name"]).shape
            # The shapes are the same: do NOT transpose
            if tensor.shape == expected_shape:
                return {target_pattern: tensor}
            else:
                return {target_pattern: torch.transpose(tensor, dim0=self.dim0, dim1=self.dim1).contiguous()}

    def get_target_pattern(
        self, input_dict: dict[str, torch.Tensor], source_patterns: list[str], target_patterns: list[str]
    ) -> str:
        if len(input_dict) != 1:
            raise ValueError("Undefined Operation encountered!")
        # Here it's the first operation of a chain, so return the source
        if len(target_patterns) > 1:
            if len(source_patterns) == 1:
                return source_patterns[0]
            else:
                raise ValueError("Undefined Operation encountered!")
        # Here it's the only operation, or the last operation in a chain, so we return the target
        else:
            return target_patterns[0]

    @property
    def reverse_op(self) -> ConversionOps:
        return Transpose(dim0=self.dim1, dim1=self.dim0, check_dims=self.check_dims)


class Conv3dToLinear(ConversionOps):
    """Conv3d weights → flattened Linear layout."""

    def __init__(self, in_channels: int, kernel_size: tuple[int, int, int]):
        self.in_channels = in_channels
        self.kernel_size = kernel_size

    @staticmethod
    def _get_target_pattern(
        input_dict: dict[str, torch.Tensor], source_patterns: list[str], target_patterns: list[str]
    ) -> str:
        if len(input_dict) != 1:
            raise ValueError("Undefined Operation encountered!")
        if len(target_patterns) > 1:
            if len(source_patterns) == 1:
                return source_patterns[0]
            else:
                raise ValueError("Undefined Operation encountered!")
        return target_patterns[0]

    @torch.no_grad
    def convert(
        self, input_dict: dict[str, torch.Tensor], source_patterns: list[str], target_patterns: list[str], **kwargs
    ) -> dict[str, torch.Tensor]:
        target_pattern = self._get_target_pattern(input_dict, source_patterns, target_patterns)
        tensors = next(iter(input_dict.values()))
        tensor = tensors[0] if isinstance(tensors, list) else tensors

        if tensor.ndim == 5:
            tensor = tensor.reshape(tensor.shape[0], -1).contiguous()
        elif tensor.ndim != 2:
            raise ValueError(f"Conv3dToLinear expects a 5D or 2D tensor, got {tensor.ndim}D")

        return {target_pattern: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        return LinearToConv3d(in_channels=self.in_channels, kernel_size=self.kernel_size)


class LinearToConv3d(ConversionOps):
    """Flattened Linear weights → Conv3d layout."""

    def __init__(self, in_channels: int, kernel_size: tuple[int, int, int]):
        self.in_channels = in_channels
        self.kernel_size = kernel_size

    @torch.no_grad
    def convert(
        self, input_dict: dict[str, torch.Tensor], source_patterns: list[str], target_patterns: list[str], **kwargs
    ) -> dict[str, torch.Tensor]:
        target_pattern = Conv3dToLinear._get_target_pattern(input_dict, source_patterns, target_patterns)
        tensors = next(iter(input_dict.values()))
        tensor = tensors[0] if isinstance(tensors, list) else tensors

        target_shape = (tensor.shape[0], self.in_channels, *self.kernel_size)
        if tensor.numel() != math.prod(target_shape):
            raise ValueError(f"Cannot reshape tensor with shape {tensor.shape} into {target_shape}")

        return {target_pattern: tensor.reshape(target_shape).contiguous()}

    @property
    def reverse_op(self) -> ConversionOps:
        return Conv3dToLinear(in_channels=self.in_channels, kernel_size=self.kernel_size)


class PermuteForRope(ConversionOps):
    """
    Applies the permutation required to convert complex RoPE weights to the split sin/cos format.
    """

    def __init__(
        self, subconfig_key: str | None = None, permute_layer_names: list[str] | None = None, inverse: bool = False
    ):
        self.subconfig_key = subconfig_key
        self.inverse = inverse
        self.permute_layer_names = permute_layer_names

    def _permute_for_rope(self, tensor: torch.Tensor, config) -> torch.Tensor:
        dim0 = tensor.shape[0]
        if self.subconfig_key is not None:
            config = getattr(config, self.subconfig_key, config)
        n_heads = getattr(config, "num_attention_heads", 1)
        half_head = dim0 // n_heads // 2

        head_shape = (2, half_head) if self.inverse else (half_head, 2)
        if tensor.ndim == 2:
            tensor = tensor.view(n_heads, *head_shape, tensor.shape[1])
            tensor = tensor.transpose(1, 2).reshape(dim0, tensor.shape[-1])
        elif tensor.ndim == 1:
            tensor = tensor.view(n_heads, *head_shape)
            tensor = tensor.transpose(1, 2).reshape(dim0)
        return tensor

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor] | torch.Tensor],
        source_patterns: list[str],
        target_patterns: list[str],
        config,
        **kwargs,
    ) -> dict[str, list[torch.Tensor]]:
        output: dict[str, torch.Tensor] = {}
        for source_pattern, tensors in input_dict.items():
            target_pattern = self.get_target_pattern(source_pattern, source_patterns, target_patterns)
            # If set, we actually permute only if the target_pattern matches one of the pre-expected `permute_layer_names`
            if self.permute_layer_names is None or any(name in source_pattern for name in self.permute_layer_names):
                if isinstance(tensors, list) and len(tensors) > 1:
                    raise ValueError("PermuteForRope expects a single tensor per key.")
                tensors = tensors[0] if not isinstance(tensors, torch.Tensor) else tensors
                output_tensor = self._permute_for_rope(tensors, config)
            # Here we do not match one of the keys, so do not permute
            else:
                output_tensor = tensors

            output[target_pattern] = output_tensor
        return output

    def get_target_pattern(self, source_pattern: str, source_patterns: list[str], target_patterns: list[str]) -> str:
        # Here it's the last or first operation of a chain, so return the source
        if (len(target_patterns) > 1 and len(source_patterns) == 1) or (
            len(target_patterns) == 1 and len(source_patterns) > 1
        ):
            return source_pattern
        # Here it's the only operation, so return the target
        elif len(target_patterns) == 1 and len(source_patterns) == 1:
            return target_patterns[0]
        else:
            raise ValueError("Undefined Operation encountered!")

    @property
    def reverse_op(self) -> ConversionOps:
        return PermuteForRope(
            subconfig_key=self.subconfig_key, permute_layer_names=self.permute_layer_names, inverse=not self.inverse
        )


class VisionFuseAndPermuteForRope(ConversionOps):
    """
    Applies the permutation required to convert complex RoPE weights to the split sin/cos format on fused QKV.
    Same as calling `PermuteForRope() + Concatenate()` but lets us call `Permute` only on a subset of chunked tensors.

    NOTE: this conversion applies only to a vision backbone in multimodal models, because it checks `config.vision_config`
    """

    def __init__(self, dim: int = 0, permute_layer_names: list[str] | None = None, inverse: bool = True):
        logger.warning(
            "`VisionUnfuseAndPermuteForRope` is deprecated and will be removed in v5.20. Use `PermuteForRope()` and `Concatenate()` "
            "consecutively instead to permute back and fuse projections."
        )
        self.dim = dim
        self.permute_layer_names = permute_layer_names
        self.inverse = inverse
        self.concat_op = Concatenate(dim=dim)
        self.permute_op = PermuteForRope(
            subconfig_key="vision_config", permute_layer_names=permute_layer_names, inverse=inverse
        )

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        config,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        input_dict = self.permute_op.convert(
            input_dict=input_dict,
            source_patterns=source_patterns,
            target_patterns=target_patterns,
            config=config,
        )
        input_dict = self.concat_op.convert(
            input_dict=input_dict,
            source_patterns=source_patterns,
            target_patterns=target_patterns,
        )
        return input_dict

    def get_target_pattern(self, target_patterns: list[str]) -> str:
        # Here we always return the target pattern
        if len(target_patterns) > 1:
            raise ValueError("Undefined Operation encountered!")
        return target_patterns[0]

    @property
    def reverse_op(self) -> ConversionOps:
        return VisionUnfuseAndPermuteForRope(self.dim, self.permute_layer_names, inverse=not self.inverse)


class VisionUnfuseAndPermuteForRope(ConversionOps):
    """
    Applies the permutation required to convert complex RoPE weights to the split sin/cos format on fused QKV.
    Same as calling `Chunk() + PermuteForRope()` but lets us call `Permute` only on a subset of chunked tensors.

    NOTE: this conversion applies only to a vision backbone in multimodal models, because it checks `config.vision_config`
    """

    def __init__(self, dim: int = 0, permute_layer_names: list[str] | None = None, inverse: bool = False):
        logger.warning(
            "`VisionUnfuseAndPermuteForRope` is deprecated and will be removed in v5.20. Use `Chunk()` and `PermuteForRope()` "
            "consecutively instead to unfuse projections and permute for block-split RoPE"
        )
        self.dim = dim
        self.permute_layer_names = permute_layer_names
        self.inverse = inverse
        self.chunk_op = Chunk(dim=dim)
        self.permute_op = PermuteForRope(
            subconfig_key="vision_config", permute_layer_names=permute_layer_names, inverse=inverse
        )

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        config,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        input_dict = self.chunk_op.convert(
            input_dict=input_dict,
            source_patterns=source_patterns,
            target_patterns=target_patterns,
        )
        input_dict = self.permute_op.convert(
            input_dict=input_dict,
            source_patterns=source_patterns,
            target_patterns=target_patterns,
            config=config,
        )
        return input_dict

    def get_target_patterns(self, input_dict: dict, target_patterns: list[str]) -> list[str]:
        # Here we always return the target patterns
        if len(input_dict) > 1 or len(target_patterns) == 1:
            raise ValueError("Undefined Operation encountered!")
        return target_patterns

    @property
    def reverse_op(self) -> ConversionOps:
        return VisionFuseAndPermuteForRope(self.dim, self.permute_layer_names, inverse=not self.inverse)


class ErnieFuseAndSplitTextVisionExperts(ConversionOps):
    r"""
    Special operation that splits a module list over all keys and fuses over the number of original modules.

    Example with 2 original modules "Gate" and "Up" with 2 target keys "Text" and "Vision":

                 ModuleList 1            ModuleList 2
                [   Gate    ]            [   Up    ]
                |           |            |         |
          [Gate_Text] [Gate_Vision] [Up_Text]   [Up_Vision]
              \                  \  /                /
               \                 \ /                /
                \               /  \               /
                 \            /     \             /
                 [GateUp_Text]      [GateUp_Vision]

    The splits are equal and are defined by the amount of target keys.
    The final fusions are defined by the amount of original module lists.
    """

    supports_many_to_many = True

    def __init__(self, stack_dim: int = 0, concat_dim: int = 1):
        self.stack_dim = stack_dim
        self.concat_dim = concat_dim

    def split_list_into_chunks(self, tensor_list: list[torch.Tensor], chunks: int = 2):
        split_size = math.ceil(len(tensor_list) / chunks)  # best effort split size
        return [tensor_list[i * split_size : (i + 1) * split_size] for i in range(chunks)]

    @torch.no_grad()
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        config,
        **kwargs,
    ) -> dict[str, list[torch.Tensor]]:
        valid_keys = input_dict.keys()
        split_and_fused = defaultdict(list)
        for key in source_patterns:
            if key not in valid_keys:
                raise ValueError(
                    f"Expected pattern {key} in collected tensors but only found tensors for: {valid_keys}"
                )

            tensors = input_dict.get(key, [])
            split_tensor_lists = self.split_list_into_chunks(tensors, chunks=len(target_patterns))
            stacked_tensors = (torch.stack(tensor_group, dim=self.stack_dim) for tensor_group in split_tensor_lists)
            for idx, tensor_group in enumerate(stacked_tensors):
                split_and_fused[target_patterns[idx]].append(tensor_group)

        for k, v in split_and_fused.items():
            split_and_fused[k] = torch.cat(v, dim=self.concat_dim)

        return split_and_fused

    @property
    def reverse_op(self) -> ConversionOps:
        return ErnieSplitAndDecoupleTextVisionExperts(stack_dim=self.stack_dim, concat_dim=self.concat_dim)


class ErnieSplitAndDecoupleTextVisionExperts(ConversionOps):
    r"""
    Special operation that splits a fused module list over all original modules and
    then decouples them into a mixed module list each over all keys.

    Example with 2 original modules "Gate" and "Up" with 2 target keys "Text" and "Vision":

                    [GateUp_Text]     [GateUp_Vision]
                  /              \   /             \
                 /                \ /               \
                /                / \                 \
               /                /   \                 \
          [Gate_Text] [Gate_Vision] [Up_Text]   [Up_Vision]
                |           |            |         |
                [   Gate    ]            [   Up    ]
                 ModuleList 1            ModuleList 2

    The splits are equal and are defined by the amount of original module lists.
    The final decoupled module lists are defined by the amount of keys.
    """

    supports_many_to_many = True

    def __init__(self, stack_dim: int = 0, concat_dim: int = 1):
        self.stack_dim = stack_dim
        self.concat_dim = concat_dim

    @torch.no_grad()
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        config,
        **kwargs,
    ) -> dict[str, list[torch.Tensor]]:
        fused_modules = len(target_patterns)
        valid_keys = input_dict.keys()
        split_tensors = []
        for key in source_patterns:
            if key not in valid_keys:
                raise ValueError(
                    f"Expected pattern {key} in collected tensors but only found tensors for: {valid_keys}"
                )

            # Assuming that we get single sized lists here to index with 0
            split_tensors.append(input_dict[key][0].chunk(fused_modules, dim=self.concat_dim))

        decoupled = {}
        for idx, key in enumerate(target_patterns):
            tensor_groups = [
                list(torch.unbind(tensor_group[idx], dim=self.stack_dim)) for tensor_group in split_tensors
            ]
            tensor_list = list(chain.from_iterable(tensor_groups))
            targets = [key.replace("*", f"{i}") for i in range(len(tensor_list))]
            decoupled |= dict(zip(targets, tensor_list))

        return decoupled

    @property
    def reverse_op(self) -> ConversionOps:
        return ErnieFuseAndSplitTextVisionExperts(stack_dim=self.stack_dim, concat_dim=self.concat_dim)


class Inkling2LoopDequantizeExperts(ConversionOps):
    r"""
    Temporary op that dequantizes the NVFP4 and MXFP8 expert weights of the original Inkling2Loop checkpoints to the
    dtype of the model param, until these formats can be loaded quantized.
    """

    E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    EXPERTS_PER_CHUNK = 8

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, model=None, full_layer_name=None, **kwargs):
        tensors = {key: value[0] if isinstance(value, list) else value for key, value in input_dict.items()}
        if len(tensors) == 1:
            return {target_patterns[0]: next(iter(tensors.values()))}
        weight, scale, amax, denominator = (tensors.get(pattern) for pattern in source_patterns)

        try:
            dtype = model.get_parameter(full_layer_name).dtype
        except (AttributeError, TypeError):
            dtype = torch.bfloat16
        num_experts, rows = weight.shape[:2]
        columns = weight.shape[2] * 2 if amax is not None else weight.shape[2]
        output = torch.empty(num_experts, rows, columns, dtype=dtype, device=weight.device)
        if amax is not None:
            e2m1_values = torch.tensor(self.E2M1_VALUES, device=weight.device)
            byte = torch.arange(256, device=weight.device)
            byte_to_values = torch.stack((e2m1_values[byte & 0xF], e2m1_values[byte >> 4]), dim=-1)
            expert_factor = amax.float() / denominator.float()
        for start in range(0, num_experts, self.EXPERTS_PER_CHUNK):
            experts = slice(start, start + self.EXPERTS_PER_CHUNK)
            block_scale = scale[experts].float()
            if amax is None:
                values = weight[experts].float().view(*block_scale.shape, 32)
                values = values * torch.exp2(block_scale - 127)[..., None]
            else:
                codes = weight[experts].to(torch.uint8).long()
                values = byte_to_values[codes].view(*block_scale.shape, 16) * block_scale[..., None]
                values = values * expert_factor[experts, None, None, None]
            output[experts] = values.reshape(-1, rows, columns).to(dtype)
        return {target_patterns[0]: output}

    @property
    def reverse_op(self) -> ConversionOps:
        return self


class Inkling2LoopMergeMessageQueries(ConversionOps):
    r"""
    Merges the message queries of the original Inkling2Loop checkpoints into one `(num_loop_layers, 4, hidden_size)`
    tensor, or splits them back with `inverse=True`. The checkpoints store them as two
    `(2 * num_loop_layers, hidden_size)` tensors: the query and MLP queries of each loop layer, then its key and value
    queries. The merged tensor holds the query, key, value and MLP queries of each loop layer, in that order.
    """

    def __init__(self, inverse: bool = False):
        self.inverse = inverse

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if self.inverse:
            tensor = next(iter(input_dict.values()))
            tensor = tensor[0] if isinstance(tensor, list) else tensor
            queries = tensor[:, [0, 3]].flatten(0, 1)
            kv_queries = tensor[:, 1:3].flatten(0, 1)
            return {target_patterns[0]: queries.contiguous(), target_patterns[1]: kv_queries.contiguous()}

        queries, kv_queries = (input_dict[pattern] for pattern in source_patterns)
        queries = queries[0] if isinstance(queries, list) else queries
        kv_queries = kv_queries[0] if isinstance(kv_queries, list) else kv_queries
        # (num_loop_layers, 2, hidden_size): [query, mlp] and [key, value] of each loop layer
        queries = queries.unflatten(0, (-1, 2))
        kv_queries = kv_queries.unflatten(0, (-1, 2))
        return {target_patterns[0]: torch.cat([queries[:, :1], kv_queries, queries[:, 1:]], dim=1)}

    @property
    def reverse_op(self) -> ConversionOps:
        return Inkling2LoopMergeMessageQueries(inverse=not self.inverse)


class Inkling2UnpadVocab(ConversionOps):
    r"""
    Drops the padded rows of the Inkling2 unembedding, which checkpoints store padded to `vocab_size`, keeping the first
    `unpadded_vocab_size` rows. With `inverse=True`, appends zero rows to pad it back to `vocab_size`.
    """

    def __init__(self, inverse: bool = False):
        self.inverse = inverse

    @torch.no_grad
    def convert(
        self, input_dict, source_patterns, target_patterns, config=None, model=None, full_layer_name=None, **kwargs
    ):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor
        text_config = config.get_text_config()
        if self.inverse:
            padding = tensor.new_zeros(text_config.vocab_size - tensor.shape[0], *tensor.shape[1:])
            tensor = torch.cat([tensor, padding], dim=0)
        else:
            dtype = model.get_parameter(full_layer_name).dtype
            tensor = tensor[: text_config.unpadded_vocab_size].to(dtype).contiguous()
        return {target_patterns[0]: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        return Inkling2UnpadVocab(inverse=not self.inverse)


def process_target_pattern(pattern: str) -> tuple[str, str | None]:
    """
    Process a target pattern for reverse mapping (when targets become sources).

    This handles several edge cases in checkpoint conversion mappings:
    - Removes the `^` prefix (start of string anchor)
    - Removes negative lookahead/lookbehind assertions
    - Detects capturing groups and replaces them with `\\1` backreference

    Args:
        pattern: The target pattern to process for reverse mapping.

    Returns:
        A tuple of (processed_pattern, captured_group) where captured_group is
        the original capturing group found (e.g., "(encoder|decoder)") or None.
    """
    # Some mapping contains `^` to notify start of string when matching -> remove it during reverse mapping
    pattern = pattern.removeprefix("^")
    # Remove negative lookahead/behind if any. This is ugly but needed for reverse mapping of
    # Qwen2.5, Sam3, Ernie4.5 VL MoE! It needs to be non greedy in case there are several
    pattern = re.sub(r"\(\?.+?\)?\)", "", pattern)
    # Allow capturing groups in patterns, i.e. to add/remove a prefix to all keys (e.g. timm_wrapper, sam3)
    capturing_group_match = re.search(r"\(.+?\)", pattern)
    captured_group = None
    if capturing_group_match:
        captured_group = capturing_group_match.group(0)
        pattern = pattern.replace(captured_group, r"\1", 1)
    # Remove the backslash for literal dots outside the capturing group. We keep them inside the group to correctly match
    pattern = pattern.replace(r"\.", ".")
    return pattern, captured_group


def process_source_pattern(source_pattern: str, target_pattern: str) -> str:
    """
    Process a source pattern for reverse mapping (when sources become targets).
    This is useful because usually if the original source (so now the target in reverse mode) had a `^`
    to restrict to the start of string, we should do the same in reverse mode. This is why this method is conditioned
    on the target pattern, we want to do it only for pairs (source, target) when the original source (so the current target
    in reverse mode) had it.
    """
    if target_pattern.startswith("^"):
        source_pattern = f"^{source_pattern}" if not source_pattern.startswith("^") else source_pattern

    return source_pattern


class WeightTransform:
    # Restrict the attributes that can be attached
    __slots__ = (
        "source_patterns",
        "target_patterns",
        "compiled_sources",
        "collected_tensors",
        "_original_source_patterns",
        "_original_target_patterns",
        "_was_used",
        "scope_prefix",
        "base_model_prefix",
        "_trace",
    )

    def __init__(self, source_patterns: str | list[str], target_patterns: str | list[str]):
        self.source_patterns: list[str] = source_patterns
        self.target_patterns: list[str] = target_patterns
        # Those are needed to be able to reverse correctly the transform, as the patterns may be processed
        self._original_source_patterns = self.source_patterns.copy()
        self._original_target_patterns = self.target_patterns.copy()

        # 3-level container: component -> pattern -> list[Future | Tensor]
        self.collected_tensors: dict[Any, dict[str, list[Future]]] = defaultdict(lambda: defaultdict(list))
        self._trace: list[str] = []

        # Flag to notice if the Transform was used
        self._was_used = False

        # Optional scope_prefix/base_model_prefix. When used, the transform will only match and apply to keys containing
        # either `base_model_prefix.scope_prefix.` or `scope_prefix.` prefixes
        self.scope_prefix: str | None = None
        self.base_model_prefix: str | None = None

        # We need to process a few exceptions here when instantiating the reverse mapping (i.e. the targets become
        # sources, and sources become targets). The issues lie in the sources usually, so here we need to check the
        # targets for the reversed mapping

        # Process target_patterns: detect capturing groups and replace with \1
        # Store the original capturing group patterns for reverse mapping
        target_capturing_groups: list[str] = []
        for i, pattern in enumerate(self.target_patterns):
            self.target_patterns[i], captured_group = process_target_pattern(pattern)
            if captured_group is not None:
                target_capturing_groups.append(captured_group)

        # Validate that we only have one unique capturing group pattern across all targets
        # This ensures deterministic reverse mapping when sources have \1 backreferences
        unique_capturing_groups = set(target_capturing_groups)
        if len(unique_capturing_groups) > 1:
            raise ValueError(
                f"Multiple different capturing groups found in target_patterns: {unique_capturing_groups}. "
                f"All target patterns must use the same capturing group pattern."
            )
        unique_capturing_group = unique_capturing_groups.pop() if unique_capturing_groups else None

        # We also need to check capturing groups in the sources during reverse mapping (e.g. timm_wrapper, sam3)
        for i, pattern in enumerate(self.source_patterns):
            # Replace capturing groups
            if r"\1" in pattern:
                if unique_capturing_group is None:
                    raise ValueError(
                        f"Source pattern '{pattern}' contains \\1 backreference, but no capturing groups "
                        f"found in target_patterns."
                    )
                # Use the unique capturing group from target_patterns for all sources
                pattern = pattern.replace(r"\1", unique_capturing_group, 1)
            # Potentially process a bit more for consistency - only if they are consistent pairs, i.e. the length is the same
            if len(self.source_patterns) == len(self.target_patterns):
                pattern = process_source_pattern(pattern, self._original_target_patterns[i])
            self.source_patterns[i] = pattern

        # Construct the regex we will use to rename keys from the sources to the targets
        branches = []
        # Longest first: a key is matched by the first branch, so `weight.absmax` must come before `weight`
        for i, source_pattern in sorted(enumerate(self.source_patterns), key=lambda item: -len(item[1])):
            group_name = f"g{i}"
            pattern = source_pattern.replace("*.", r".*\.")
            # `gate` matches `*.gate`, not `*.gate_*`
            # `gate` in a WeightConverter matches `*.gate`, not `*.gate_*` nor `*.gate.weight`
            # `gate_up_proj.weight` matches `gate_up_proj.weight` but also `gate_up_proj.weight_scale_inv`
            # `gate_` matches `gate_*`
            if isinstance(self, WeightConverter) and re.fullmatch(r"\w+", pattern):
                pattern = rf"(?<![^.]){pattern}$"
            elif re.search(r"[a-zA-Z0-9]$", pattern):
                pattern += r"(?!\w)"
            branches.append(f"(?P<{group_name}>{pattern})")
        self.compiled_sources = re.compile("|".join(branches))

    def __repr__(self):
        return f"{self.__class__.__name__}(source_patterns={self.source_patterns}, target_patterns={self.target_patterns})"

    def __setattr__(self, name, value):
        if name in ("source_patterns", "target_patterns"):
            # We do not allow to re-set the patterns, as they are linked between each other and changing one
            # without the other can mess-up with the capturing groups/compiled sources
            if hasattr(self, name):
                raise ValueError(f"Cannot assign to field {name}, you should create a new instance")
            # Switch str to list
            elif isinstance(value, str):
                value = [value]
        object.__setattr__(self, name, value)

    def next_tensor_idx(self, pattern: str, component: str = "") -> int:
        return len(self.collected_tensors[component][pattern])

    @trace_loading
    def add_tensor(self, pattern: str, component: str, future: Future):
        self.collected_tensors[component][pattern].append(future)

    def _scoped_match(self, source_key: str) -> tuple[str | None, str, re.Match[str]] | None:
        """
        Strip `scope_prefix` (if any) from `source_key`, then match `compiled_sources` against the
        remaining suffix.

        Returns `(prefix_dot, key_to_match, match_object)` on match, else `None`. `prefix_dot` is
        the prefix consumed from `source_key`: either `f"{scope_prefix}."` or that same string with
        one `base_model_prefix` level stripped or prepended when the former didn't match.
        `None` when `scope_prefix` is unset.
        """
        key_to_match = source_key
        prefix = None
        if self.scope_prefix is not None:
            scope_prefix = f"{self.scope_prefix}." if self.scope_prefix != "" else ""
            base_model_prefix = f"{self.base_model_prefix}." if self.base_model_prefix != "" else ""
            # First, try to match the longest sequence, i.e. base_model_prefix + scope_prefix
            if source_key.startswith(base_model_prefix + scope_prefix):
                prefix = base_model_prefix + scope_prefix
            # Then, try to strip the base_model_prefix, in case we load a ForXXX model from BaseModel weights
            elif source_key.startswith(scope_prefix):
                prefix = scope_prefix
            # In this case, no match is ever possible
            else:
                return None
            key_to_match = source_key.removeprefix(prefix)

        match_object = self.compiled_sources.search(key_to_match)
        if match_object is None:
            return None
        return (prefix, key_to_match, match_object)

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        """
        Return a tuple (renamed_key, source_pattern_producing_the_match).
        Try renaming `source_key` according to the source and target patterns of the current WeightTransform.
        In case of a one-to-many transform, i.e. we have several target patterns, the matching source pattern
        will be replaced by the first of all the target patterns (they are then correctly expanded in the Operations).
        """
        matched = self._scoped_match(source_key)
        if matched is None:
            return source_key, None

        prefix_dot, key_to_match, match_object = matched

        # We have a match, so the Transform was used
        self._was_used = True

        # Find the source that produced the match (it's the first group that matched, as the search stops after first branch match)
        matching_group_name = next(name for name, val in match_object.groupdict().items() if val is not None)
        source_pattern_that_matched = self.source_patterns[int(matching_group_name[1:])]
        # If we matched, we always replace with the first target pattern, in case we have several (one to many transform)
        replacement = self.target_patterns[0]
        # Allow capturing groups in patterns, i.e. to add a prefix to all keys (e.g. timm_wrapper, sam3)
        if r"\1" in replacement:
            # The index of the internal group we need to replace is the index of the matched named group as it comes
            # inside that matched named group
            replaced_group_idx = self.compiled_sources.groupindex[matching_group_name] + 1
            replacement = replacement.replace(r"\1", match_object.group(replaced_group_idx))

        renamed_key = key_to_match.replace(match_object.group(0), replacement, 1)
        if prefix_dot is not None:
            renamed_key = prefix_dot + renamed_key
        return renamed_key, source_pattern_that_matched

    def reverse_transform(self) -> WeightTransform:
        """Reverse the current `WeightTransform` instance, to be able to save with the opposite weight transformations."""
        kwargs = {}
        if hasattr(self, "operations"):
            kwargs["operations"] = [op.reverse_op for op in self.operations[::-1]]
        return self.copy(self._original_target_patterns, self._original_source_patterns, **kwargs)

    def copy(self, source_patterns, target_patterns, **kwargs) -> WeightTransform:
        """A transform of the same type and scope, with new patterns and e.g. new `operations`."""
        copy = self.__class__(source_patterns=source_patterns, target_patterns=target_patterns, **kwargs)
        copy.scope_prefix, copy.base_model_prefix = self.scope_prefix, self.base_model_prefix
        return copy

    def materialize_tensors(self) -> dict[Any, dict[str, list[torch.Tensor]]]:
        """
        Materialize all tensors collected in `self.collected_tensors` (`component -> pattern -> list[Future | Callable | Tensor]`).
        Entries are popped from `self.collected_tensors` as they are materialized so references are freed early during
        conversion rather than held for the entire `convert` pass.

        Three input cases are handled:
        - async loading (default): entries are `Future` objects resolved via `.result()` (dropping `None` shards
          skipped by EP/TP `DtensorShardOperation`)
        - sync loading: entries are deferred callables invoked via `loader()` (dropping `None` shards)
        - saving (`revert_weight_conversion`): entries are already `torch.Tensor` instances from `model.state_dict()`
        """
        collected: dict[Any, dict[str, list[torch.Tensor]]] = {}
        for component in list(self.collected_tensors.keys()):
            pattern_tensors = self.collected_tensors.pop(component)
            materialized_patterns: dict[str, list[torch.Tensor]] = {}
            for pattern in list(pattern_tensors.keys()):
                tensors = pattern_tensors.pop(pattern)
                if not tensors:
                    continue
                if isinstance(tensors[0], Future):
                    tensors = [res for future in tensors if (res := future.result()) is not None]
                elif callable(tensors[0]):
                    tensors = [res for loader in tensors if (res := loader()) is not None]
                if tensors:
                    materialized_patterns[pattern] = tensors
            if materialized_patterns:
                collected[component] = materialized_patterns
        return collected

    def was_used(self) -> bool:
        """
        Return whether the current Transform matched any weights during loading/saving. This is needed as some
        weight renaming transforms are not bijective, i.e. if we drop/add full parts of a name with PrefixChange, we
        lose some information that we cannot get back if we don't know if the Transform was used before already (say we
        have a prefix to drop, we need to know whether the checkpoints we loaded before contained the said prefix or not
        before adding it back, or not, during saving).
        """
        return self._was_used


class WeightRenaming(WeightTransform):
    # Special case of WeightTransform that only renames keys without any conversion.

    # Needs to be empty, otherwise the class will not be slotted
    __slots__ = ()

    def convert(
        self,
        layer_name: str,
        model=None,
        config=None,
        loading_info: LoadStateDictInfo | None = None,
        rename_component: Callable[[str, str], str] | None = None,
    ):
        collected = self.materialize_tensors()
        pattern_tensors = next(iter(collected.values()))
        return {self.target_patterns[0]: pattern_tensors[self.source_patterns[0]][0]}


class GroupWeightRename(WeightRenaming):
    """
    Applies a list of paired WeightRenaming transforms, activated lazily by the first ("guard")
    source pattern.  Use this when two renames share an intermediate name (e.g. `norm0→norm1`
    and `norm1→norm2`) so that loading an already-converted checkpoint (which has `norm1`
    and `norm2` but no `norm0`) does not incorrectly re-apply the renames.

    NOTE: order `source_patterns` so that the one that is absent in an already-converted checkpoint
    comes first.  The state dict is iterated in sorted key order, so the guard pattern must be
    lexicographically smaller than the dependent patterns. Otherwise the dependents will be
    skipped on the first pass and never retried.
    """

    __slots__ = ("_active",)

    def __init__(self, source_patterns: list[str], target_patterns: list[str]):
        if len(source_patterns) != len(target_patterns):
            raise ValueError(
                "GroupWeightRename requires N:N length matching, but found "
                f"len(source_patterns)={len(source_patterns)} != len(target_patterns)={len(target_patterns)}"
            )
        super().__init__(source_patterns=source_patterns, target_patterns=target_patterns)
        self._active = None  # None = undecided; True = guard was seen

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        matched = self._scoped_match(source_key)
        if matched is None:
            return source_key, None

        prefix_dot, key_to_match, match_object = matched
        matching_group_name = next(name for name, val in match_object.groupdict().items() if val is not None)
        group_index = int(matching_group_name[1:])

        if group_index == 0:
            # Guard pattern matched — activate the group for subsequent keys
            self._active = True
        elif not self._active:
            # Dependent pattern matched before the guard was ever seen → skip
            return source_key, None

        self._was_used = True
        replacement = self.target_patterns[group_index]
        if re.search(r"\\\d", replacement):
            group_start = self.compiled_sources.groupindex[matching_group_name]
            replacement = re.sub(
                r"\\(\d+)",
                lambda m: match_object.group(group_start + int(m.group(1))),
                replacement,
            )
        renamed_key = key_to_match.replace(match_object.group(0), replacement, 1)
        if prefix_dot is not None:
            renamed_key = prefix_dot + renamed_key
        return renamed_key, self.source_patterns[group_index]

    def reverse_transform(self) -> GroupWeightRename:
        # Swap source↔target then sort pairs by (new) source pattern so the guard
        # (lex-smallest) stays first, preserving the ordering contract.
        pairs = sorted(zip(self._original_target_patterns, self._original_source_patterns))
        reversed_srcs = [p[0] for p in pairs]
        reversed_tgts = [p[1] for p in pairs]
        result = GroupWeightRename(source_patterns=reversed_srcs, target_patterns=reversed_tgts)
        result.scope_prefix = self.scope_prefix
        result.base_model_prefix = self.base_model_prefix
        return result


class Inkling2IndexOffsetWeightRename(WeightRenaming):
    """
    Special case of WeightRenaming that also shifts the captured index by `offset`. Use this when a checkpoint stores
    per-layer weights in a list that does not start at layer 0, e.g. `attn_queries.{i}` belonging to `layers.{i + 1}`.
    """

    __slots__ = ("offset",)

    def __init__(self, source_patterns: str | list[str], target_patterns: str | list[str], offset: int):
        self.offset = offset
        super().__init__(source_patterns=source_patterns, target_patterns=target_patterns)

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        matched = self._scoped_match(source_key)
        if matched is None:
            return source_key, None

        prefix_dot, key_to_match, match_object = matched
        self._was_used = True
        matching_group_name = next(name for name, val in match_object.groupdict().items() if val is not None)
        index = int(match_object.group(self.compiled_sources.groupindex[matching_group_name] + 1))
        replacement = self.target_patterns[0].replace(r"\1", str(index + self.offset))
        renamed_key = key_to_match.replace(match_object.group(0), replacement, 1)
        if prefix_dot is not None:
            renamed_key = prefix_dot + renamed_key
        return renamed_key, self.source_patterns[int(matching_group_name[1:])]

    def reverse_transform(self) -> Inkling2IndexOffsetWeightRename:
        return self.copy(self._original_target_patterns, self._original_source_patterns, offset=-self.offset)


class PrefixChange(WeightRenaming):
    """
    Special case of WeightRenaming, used to simplify adding/removing full parts of a weight name. The regexes
    that are needed for such operations are complex, so this is a much easier API for such cases.
    """

    __slots__ = (
        "prefix_to_add",
        "prefix_to_remove",
        "model_prefix",
    )

    def __init__(
        self, prefix_to_add: str | None = None, prefix_to_remove: str | None = None, model_prefix: str | None = None
    ):
        if (prefix_to_add is None) ^ (prefix_to_remove is not None):
            raise ValueError("You must provide only one of `prefix_to_add` and `prefix_to_remove`")

        self.prefix_to_add = prefix_to_add
        self.prefix_to_remove = prefix_to_remove
        self.model_prefix = "" if model_prefix is None else model_prefix
        prefix = rf"{self.model_prefix}\." if self.model_prefix != "" else ""

        if prefix_to_add is not None:
            super().__init__(
                # We use a lookbehind to avoid adding the prefix if we detect that it's already present
                source_patterns=rf"^{prefix}(?:(?!{prefix_to_add}\.))(.+)",
                target_patterns=rf"{prefix}{prefix_to_add}\.\1",
            )
        else:
            super().__init__(source_patterns=rf"^{prefix}{prefix_to_remove}\.(.+)", target_patterns=rf"{prefix}\1")

    def reverse_transform(self) -> WeightTransform:
        """Reverse the current `WeightTransform` instance, to be able to save with the opposite weight transformations."""
        # Only one of the 2 can ever be used, so 1 is always None
        result = PrefixChange(
            prefix_to_add=self.prefix_to_remove, prefix_to_remove=self.prefix_to_add, model_prefix=self.model_prefix
        )
        result.scope_prefix = self.scope_prefix
        result.base_model_prefix = self.base_model_prefix
        return result


class LayerPairCollapse(WeightRenaming):
    """
    Loads checkpoints storing each decoder layer as an attention block `layers.{2i}` and an mlp block `layers.{2i+1}`:

        layers.0.mixer.q_proj.weight -> layers.0.self_attn.q_proj.weight
        layers.1.mixer.up_proj.weight -> layers.0.mlp.up_proj.weight
        layers.1.mlp_alpha -> layers.0.lambda_2
    """

    __slots__ = ()
    pattern = re.compile(r"layers\.(\d+)\.(mixer|attn_alpha|mlp_alpha)(?=\.|$)")

    def __init__(self):
        super().__init__(source_patterns=r"layers\.(\d+)", target_patterns=r"layers.\1")

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        if (match := self.pattern.search(source_key)) is None:
            return source_key, None
        self._was_used = True
        index, name = int(match[1]), match[2]
        name = {"attn_alpha": "lambda_1", "mlp_alpha": "lambda_2"}.get(name, ("self_attn", "mlp")[index % 2])
        renamed = f"layers.{index // 2}.{name}"
        return source_key[: match.start()] + renamed + source_key[match.end() :], self.source_patterns[0]

    def reverse_transform(self) -> WeightTransform:
        # TODO: save back to the two-block layout. Our names never match `pattern`, so saving keeps our layout
        return self


class WeightConverter(WeightTransform):
    __slots__ = ("operations", "force_cpu")

    def __init__(
        self,
        source_patterns: str | list[str],
        target_patterns: str | list[str],
        operations: list[ConversionOps],
        force_cpu: bool = False,
    ):
        super().__init__(source_patterns, target_patterns)
        self.operations: list[ConversionOps] = operations
        self.force_cpu = force_cpu

        if bool(len(self.source_patterns) - 1) + bool(len(self.target_patterns) - 1) >= 2:
            if not any(op.supports_many_to_many for op in self.operations):
                raise ValueError(
                    f"source keys={self.source_patterns}, target_patterns={self.target_patterns} but you can only have one to many, one to one or many to one."
                )
        # if not self.operations:
        #     raise ValueError("WeightConverter requires at least one operation.")

    def copy(self, source_patterns, target_patterns, **kwargs) -> WeightConverter:
        # a quantizer copies a converter for its scales, which must convert on cpu too
        kwargs.setdefault("force_cpu", self.force_cpu)
        return super().copy(source_patterns, target_patterns, **kwargs)

    @trace_loading
    def _run_op(
        self,
        op: ConversionOps,
        collected: dict[Any, dict[str, Any]],
        prefix: str,
        suffix: str,
        layer_name: str,
        model=None,
        config=None,
        loading_info: LoadStateDictInfo | None = None,
    ) -> dict[Any, dict[str, Any]]:
        """Apply one op to `collected` (`component -> pattern -> tensors`).

        - `QuantizationOp`: acts across components for each `(pattern, index)` via `op.apply(...)`.
        - All other ops: run unchanged on each component's `{pattern: tensors}` dict.
        """
        common = {
            "source_patterns": self.source_patterns,
            "target_patterns": self.target_patterns,
            "model": model,
            "config": config,
            "missing_keys": loading_info.missing_keys if loading_info else None,
        }
        if isinstance(op, QuantizationOp):
            return op.apply(collected, prefix=prefix, suffix=suffix, layer_name=layer_name, **common)

        updated: dict[Any, dict[str, Any]] = {}
        for component, pattern_tensors in collected.items():
            updated[component] = op.convert(input_dict=pattern_tensors, full_layer_name=layer_name, **common)
        return updated

    def convert(
        self,
        layer_name: str,
        model=None,
        config=None,
        loading_info: LoadStateDictInfo | None = None,
        rename_component: Callable[[str, str], str] | None = None,
    ):
        """
        Materialize `self.collected_tensors`, run every op in `self.operations`, and emit `{full_param_name: tensor}`.

        - `(prefix, suffix)` are extracted once from `layer_name` against `self.target_patterns[0]`.
        - Structural ops run independently on each component's `{pattern: tensors}` dict.
        - `QuantizationOp` subclasses act across components per `(pattern, index)` via `op.apply(...)`.
        - Final emit reattaches `(prefix, suffix)` and calls `rename_component(output_name, component)` for any
          non-empty component (e.g. `hf_quantizer.resolve_key` turning `gate_up_proj` + `"scale"` into
          `gate_up_proj_scale_inv`).
        """
        collected = self.materialize_tensors()

        full_name = layer_name.replace("*.", "0.")
        first_target = self.target_patterns[0].replace("*.", "0.")
        if first_target in full_name:
            prefix, _, suffix = full_name.partition(first_target)
        else:
            prefix, suffix = "", ""

        for op in self.operations:
            with log_conversion_errors(layer_name, loading_info, (len(collected), layer_name), op, trace=self._trace):
                collected = self._run_op(
                    op, collected, prefix, suffix, layer_name, model=model, config=config, loading_info=loading_info
                )

        output: dict[str, torch.Tensor] = {}
        for component, pattern_tensors in collected.items():
            for pattern, value in pattern_tensors.items():
                tensor = value[0] if isinstance(value, list) else value
                if not self.operations and pattern in self.source_patterns and len(self.target_patterns) == 1:
                    pattern = self.target_patterns[0]
                if prefix and pattern.startswith(prefix):
                    output_name = pattern
                else:
                    output_name = f"{prefix}{pattern}{suffix}"
                if component:
                    if rename_component is None:
                        raise ValueError(
                            f"Cannot resolve non-empty component {component!r} for {output_name!r} without `rename_component`."
                        )
                    output_name = rename_component(output_name, component)
                output[output_name] = tensor
        return output


# For I/O bound operations (i.e. here reading files), it is better to have fewer threads, e.g. 4 is a good default.
# Having too many is actually harming performances quite a lot, i.e. using 16 can sometimes lead to taking TWICE
# as much time to load the same model
GLOBAL_WORKERS = min(4, os.cpu_count() or 4)


def _materialize_copy(tensor: torch.Tensor, device=None, dtype=None) -> torch.Tensor:
    # This slicing is what actually loads the tensor from the safetensors slice object
    tensor = tensor[...]
    if dtype is not None or device is not None:
        tensor = tensor.to(device=device, dtype=dtype)
    return tensor


def spawn_materialize(
    thread_pool: ThreadPoolExecutor | None,
    tensor: torch.Tensor,
    device=None,
    dtype=None,
    sharding_op: DtensorShardOperation | None = None,
    tensor_idx: int | None = None,
) -> Future | Callable:
    """Materialize (and optionally shard) a tensor, asynchronously if a thread pool is provided.

    When ``sharding_op`` is given the tensor is sharded according to its DTensor placements;
    otherwise it is simply copied to *device*/*dtype*. Without a thread pool a deferred callable
    is returned instead of a Future.
    """

    def _job():
        if sharding_op is not None:
            return sharding_op.shard_tensor(tensor, tensor_idx=tensor_idx, device=device, dtype=dtype)
        return _materialize_copy(tensor, device, dtype)

    if thread_pool is not None:
        return thread_pool.submit(_job)
    else:
        # Return the Callable here, not the Tensor itself, so we actually delay loading to avoid saturating cpu
        # memory during Conversion
        return _job


def dot_natural_key(s: str):
    """
    Sort key for state-dict names: split on `"."` and sort digits numerically and strings alphabetically. It emits a
    tuple at each point to sort ints first and strings second to avoid int-string comparison failures.
    """
    parts = []
    for part in s.split("."):
        if part.isdigit():
            parts.append((0, int(part)))
        else:
            # This will remove all trailing digit characters, as `rstrip` actually considers it as a set of chars
            text_part = part.rstrip("0123456789")
            trailing_digits = part[len(text_part) :]
            # Sort numeric suffixes numerically, so `shard_2` precedes `shard_11` for example
            if trailing_digits != "":
                parts.append((1, text_part, int(trailing_digits)))
            else:
                parts.append((1, text_part))
    return parts


@contextmanager
def log_conversion_errors(
    first_target_key: str,
    loading_info: LoadStateDictInfo | None,
    extras: Any = None,
    op: list[ConversionOps] | ConversionOps | None = None,
    trace: list[str] | None = None,
):
    """Catch all exceptions during `convert` calls, and log the errors for later. Re-raise a `SkipParameters` exception
    that will be caught later to skip the parameters that raised the original Exception."""
    try:
        yield
    except Exception as e:
        trace_block = "\nTrace:\n  " + "\n  ".join(trace) if trace else ""
        # During reverse mapping, we do not log and skip errors
        if loading_info is None:
            if trace_block:
                logger.error(f"Reverse conversion failed for {first_target_key}:{trace_block}")
            raise e

        def _format_op_name(curr_op: list[ConversionOps] | ConversionOps | None) -> str | None:
            if curr_op is None:
                return None
            if isinstance(curr_op, (list, tuple, set)):
                names = [o.__class__.__name__ for o in curr_op if o is not None]
                if not names:
                    return None
                return ", ".join(names)
            return curr_op.__class__.__name__

        op_name = _format_op_name(op)

        tb_str = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        if isinstance(extras, tuple) and len(extras) == 2:
            length, target_keys = extras
            descriptor = f"{op_name} " if op_name else ""
            loading_info.conversion_errors[first_target_key] = (
                f"{tb_str}{e}\nError: {descriptor}on tensors destined for {target_keys}. Ckpt contains: {length}{trace_block}"
            )
        elif isinstance(extras, str):
            suffix = f" via {op_name}" if op_name else ""
            loading_info.conversion_errors[first_target_key] = (
                f"{tb_str}{e}\nError{suffix} when processing parameter {extras}{trace_block}"
            )
        elif extras is None and op_name:
            loading_info.conversion_errors[first_target_key] = f"{op_name}: {e}{trace_block}"
        else:
            loading_info.conversion_errors[first_target_key] = f"{extras} |Error: {e}{trace_block}"

        # Raise a specific Exception that we can catch easily
        raise SkipParameters()


@torch.no_grad()
def set_param_for_module(
    model: PreTrainedModel,
    target_name: str,
    param_value: torch.Tensor,
    loading_info: LoadStateDictInfo,
    hf_quantizer: HfQuantizer,
):
    module_path, _, param_name = target_name.rpartition(".")
    module_obj = model.get_submodule(module_path) if module_path else model

    if param_name == torch.nn.modules.module._EXTRA_STATE_KEY_SUFFIX:
        module_obj.set_extra_state(param_value)
        loading_info.missing_keys.discard(target_name)
        return

    ref = getattr(module_obj, param_name)
    if ref is None:
        loading_info.unexpected_keys.add(target_name)
    else:
        if not isinstance(param_value, torch.nn.Parameter) and not is_dtensor(ref):
            if param_name not in module_obj._buffers:
                param_value = torch.nn.Parameter(param_value, requires_grad=param_value.is_floating_point())

        # Remove from missing keys (it's either mismatched, or all good)
        loading_info.missing_keys.discard(target_name)

        # For DTensor parameters, compare against the local shard loaded on this rank.
        expected_shape = ref._local_tensor.shape if is_dtensor(ref) else ref.shape

        # Shape errors result in mismatched key, except for quantized params
        if (
            ref is not None
            and param_value.shape != expected_shape
            and (hf_quantizer is None or not hf_quantizer.param_needs_quantization(model, target_name))
        ):
            loading_info.mismatched_keys.add((target_name, param_value.shape, expected_shape))
        else:
            if is_dtensor(ref):
                local_param = param_value.detach() if isinstance(param_value, torch.nn.Parameter) else param_value
                dtensor_param = _dtensor_from_local_like(local_param, ref)
                param_value = torch.nn.Parameter(
                    dtensor_param, requires_grad=ref.requires_grad and dtensor_param.is_floating_point()
                )
            # super important otherwise _init_weight will re-init the param
            param_value._is_hf_initialized = True
            setattr(module_obj, param_name, param_value)


def offload_and_maybe_resave_param(
    target_name: str,
    param: torch.Tensor,
    loading_info: LoadStateDictInfo,
    disk_offload_folder: str,
    disk_offload_index: dict,
    applied_ops: WeightConverter | WeightRenaming,
) -> dict:
    """Takes care of correctly offloading `param`. If it's not already present in the `disk_offload_index`, or if any
    WeightConverter operations have been applied, it will resave the new parameter. Otherwise, it will use the original
    `disk_offload_index` for this given param."""
    # We need to remove from missing keys
    loading_info.missing_keys.discard(target_name)
    # If not already offloaded, or if a converter actually has operations to apply, we need to re-save
    if target_name not in disk_offload_index or (isinstance(applied_ops, WeightConverter) and applied_ops.operations):
        disk_offload_index = offload_weight(param, target_name, disk_offload_folder, disk_offload_index)
    return disk_offload_index


class SkipParameters(Exception):
    """Control-flow sentinel: abort processing of the current parameters only (that were supposed to be created
    by a WeightConverter)."""

    pass


def apply_renamings(source_key: str, weight_renamings: list[WeightRenaming]) -> str:
    """Rename `source_key` by applying every transform in `weight_renamings` in turn."""
    renamed_key = source_key
    for renaming in weight_renamings:
        renamed_key, _ = renaming.rename_source_key(renamed_key)
    return renamed_key


def apply_converters(source_key: str, weight_converters: list[WeightConverter]) -> tuple[str, str | None]:
    """Rename `source_key` by applying at most 1 transform in `weight_converters`. If there is a match, then the pattern
    producing this match is also returned, else None."""
    renamed_key = source_key
    source_pattern = None
    for converter in weight_converters:
        renamed_key, source_pattern = converter.rename_source_key(renamed_key)
        # We allow only 1 Converter per source_key, so break here if we have a match
        if source_pattern is not None:
            break
    return renamed_key, source_pattern


def rename_source_key(
    source_key: str,
    weight_renamings: list[WeightRenaming],
    weight_converters: list[WeightConverter],
    base_model_prefix: str | None = None,
    meta_state_dict: dict | None = None,
    reverse: bool = False,
) -> tuple[str, str | None]:
    """
    Rename a checkpoint key by first applying all `WeightRenaming`s, then at most one `WeightConverter`.
    This means that the `WeightConverter` must specify the final name for the key, but some `WeightRenaming`s can act on other
    parts of that key beforehand. If `reverse` is True, i.e. when reverting all the `WeightTransform`s, the opposite is performed
    to be coherent and correctly respect the `scope_prefix` of all `WeightTransform`s: first try to match 1 `WeightConverter`, and only
    then try to apply all `WeightRenaming`s. Indeed, in reverse mode, all reverse transforms should be applied in the opposite order to
    be consistent.
    Note that we proceed in this way because there is no need for a Converter-then-Rename order because Converters act only on specific
    leaf patterns, so no subsequent Renamings should ever target their output.

    Args:
        source_key (`str`):
            The original checkpoint key to rename.
        weight_renamings (`list[WeightRenaming]`):
            Applied in order; every matching renaming fires (they may chain).
        weight_converters (`list[WeightConverter]`):
            Applied after all renamings; at most one may match. Subsequent converters are skipped.
        base_model_prefix (`str`, *optional*):
            Base-model prefix to add or strip when both `base_model_prefix` and `meta_state_dict` are given.
        meta_state_dict (`dict`, *optional*):
            Meta state dict used to decide whether `base_model_prefix` should be added or stripped.
        reverse (`bool`, *optional*):
            This specifies if we are reverting all the `WeightTransform`s (saving back original format).

    Returns:
        `tuple[str, str | None]`: The renamed key and the matched converter's source pattern
        (or `None` if no converter matched).
    """
    # If `reverse` is False: apply all renamings in turns (if multiple match, it's the responsibility of the mappings to make sure
    # they are coherent), then at most 1 converter
    if not reverse:
        renamed_key = apply_renamings(source_key, weight_renamings)
        renamed_key, converter_source_pattern = apply_converters(renamed_key, weight_converters)
    # In reverse mode, do the opposite: first at most 1 converter, then all renamings
    else:
        renamed_key, converter_source_pattern = apply_converters(source_key, weight_converters)
        renamed_key = apply_renamings(renamed_key, weight_renamings)

    # Check if we need to add or remove base_model_prefix if necessary (only during loading, not saving)
    if base_model_prefix is not None and meta_state_dict is not None:
        if (
            renamed_key.startswith(base_model_prefix)
            and meta_state_dict.get(re.sub(f"^{base_model_prefix}.", "", renamed_key, count=1)) is not None
        ):
            renamed_key = re.sub(f"^{base_model_prefix}.", "", renamed_key, count=1)
        elif meta_state_dict.get(f"{base_model_prefix}.{renamed_key}") is not None:
            renamed_key = f"{base_model_prefix}.{renamed_key}"

    return renamed_key, converter_source_pattern


def _add_unmatched_checkpoint_key(
    key: str,
    model: PreTrainedModel,
    loading_info: LoadStateDictInfo,
) -> None:
    """Classify a checkpoint key that does not match the current model state dict.

    During pipeline-parallel loading, each stage receives keys for the entire model even though its local state dict
    contains only that stage's parameters. A key owned by another stage is therefore recorded as intentionally skipped
    instead of unexpected. Without the key, it would be considered unexpected.
    """
    stage = getattr(model, "_pp_stage", None)
    if stage is None:
        loading_info.unexpected_keys.add(key)
        return

    base_model = getattr(model, model.base_model_prefix)
    owner_rank = stage.find_rank_for_key(key, len(base_model.layers), model.base_model_prefix)
    owned_by_another_stage = owner_rank is not None and owner_rank != stage.pp_rank

    if owned_by_another_stage:
        loading_info.skipped_pp_keys.add(key)
    else:
        loading_info.unexpected_keys.add(key)


def convert_and_load_state_dict_in_model(
    model: PreTrainedModel,
    state_dict: dict[str, Any],
    load_config: LoadStateDictConfig,
    disk_offload_index: dict | None = None,
):
    r"""
    Convert and load a checkpoint `state_dict` into `model` according to `load_config.weight_mapping` and
    `load_config.hf_quantizer`.

    ### Pre-computed lookup tables

    Before iterating over `state_dict` (sorted by `dot_natural_key` so `experts.2` precedes `experts.11`), we build:
    - `pattern_to_converter`: maps each converter's `source_patterns` entry to its template `WeightConverter`:
      ```python
      pattern_to_converter = {
          ".experts.*.w1.weight": WeightConverter([".experts.*.w1.weight", ".experts.*.w3.weight"], ".experts.gate_up_proj", ...),
          ".experts.*.w3.weight": WeightConverter([".experts.*.w1.weight", ".experts.*.w3.weight"], ".experts.gate_up_proj", ...),
          "qkv_proj":             WeightConverter(["qkv_proj"], ["q_proj", "k_proj", "v_proj"], [Chunk(dim=0)]),
      }
      ```
    - `dtype_policy_alt` / `dtype_policy_by_group_name` (when `dtype_plan` is set): built via `build_glob_alternation`:
      ```python
      # dtype_plan = {"*.router.*": torch.float32, "*.norm*": torch.float32}
      dtype_policy_alt           = re.compile(r"(?P<g0>.*\.router\..*)|(?P<g1>.*\.norm.*)")
      dtype_policy_by_group_name = {"g0": "*.router.*", "g1": "*.norm*"}
      ```
    - `param_name_to_load`: maps the canonical target key (`renamed_key`, always the first target pattern for 1-to-many
      converters, with full layer prefix/suffix) to a per-layer `WeightConverter` instance holding its 3-level
      `collected_tensors` (`component -> pattern -> list[Future | Tensor]`):
      ```python
      param_name_to_load = {
          # 1-to-many (qkv -> q, k, v): indexed under the first target key (`q_proj`)
          "model.layers.0.self_attn.q_proj.weight": WeightConverter(
              source_patterns=["qkv_proj"],
              target_patterns=["q_proj", "k_proj", "v_proj"],
              operations=[Chunk(dim=0)],
              collected_tensors={
                  0: {"qkv_proj": [Future]},
              },
          ),
          # Many-to-one quantized MoE (Mixtral FP8, keep quantized): one converter collects both weights (0) and scales (1)
          "model.layers.0.mlp.experts.gate_up_proj": WeightConverter(
              source_patterns=[".experts.*.w1.weight", ".experts.*.w3.weight"],
              target_patterns=[".experts.gate_up_proj"],
              operations=[MergeModulelist(dim=0), Concatenate(dim=1), Fp8Deserialize(hf_quantizer)],
              collected_tensors={
                  0: {
                      ".experts.*.w1.weight": [Future_e0, ..., Future_e7],
                      ".experts.*.w3.weight": [Future_e0, ..., Future_e7],
                  },
                  1: {
                      ".experts.*.w1.weight": [Future_s0, ..., Future_s7],
                      ".experts.*.w3.weight": [Future_s0, ..., Future_s7],
                  },
              },
          ),
      }
      ```

    ### Per-key ingestion (Steps 1–3)

    For each `(original_key, tensor)` in `state_dict`:

    1. **Quantizer rename (`hf_quantizer.rename_layer`)**:
       Peels serialized companion suffixes via the quantizer's pre-compiled `serialized_names` alternation (and
       `checkpoint_renames` such as `.scale -> .weight_scale_inv`), returning `(key, component)`:
       ```python
       # "model.layers.0.block_sparse_moe.experts.2.w1.weight"           -> ("...experts.2.w1.weight", 0)
       # "model.layers.0.block_sparse_moe.experts.2.w1.weight_scale_inv" -> ("...experts.2.w1.weight", 1)
       # "model.layers.0.self_attn.q_proj.activation_scale"              -> ("...q_proj.weight", 2)
       ```
       Without a quantizer (or for unquantized keys like `.bias`), `component = 0` and `key = original_key`.

    2. **Model renamings + converter match (`rename_source_key`)**:
       Applies all `WeightRenaming` transforms in order, then matches at most one `WeightConverter`, returning
       `(renamed_key, source_pattern)` (and adjusting `base_model_prefix` against `meta_model_state_dict`).
       For `component != 0`, `meta_key = hf_quantizer.resolve_key(renamed_key, component)` looks up the companion
       parameter in `meta_model_state_dict` (e.g. `experts.gate_up_proj_scale_inv` for `dequantize=False`), falling
       back to `renamed_key` when the model is dense (`dequantize=True`).

    3. **3-level collection + materialization (`param_name_to_load[renamed_key].add_tensor`)**:
       - On first hit for `renamed_key`, clones the matched converter (or creates an empty pass-through
         `WeightConverter(renamed_key, renamed_key, [])`) and lets `hf_quantizer.weight_converter(...)` attach its
         `QuantizationOp` (`dequantize` prepended; `deserialize` / on-the-fly `quantize` appended).
       - Resolves `_dtype` (`dtype_plan` -> `empty_param.dtype` unless on-the-fly quantizing -> `get_new_dtype`),
         `param_device`, and optional `DtensorShardOperation(empty_param)` using `tensor_idx = mapping.next_tensor_idx(pattern_key, component)`.
       - Submits async/lazy materialization via `spawn_materialize(...)` and appends the `Future`/callable into
         `mapping.collected_tensors[component][pattern_key]`.

    ### Execution & emission (`mapping.convert(...)`)

    Each converter materializes its `collected_tensors` (dropping `None` shards skipped by EP/TP) and runs
    `mapping.operations` sequentially:

    - **Structural ops** (`MergeModulelist`, `Concatenate`, `Chunk`, `Split`, `Transpose`, `PermuteForRope`, `Ernie*`)
      run independently on each component's `{pattern: tensors}` dict:
      ```python
      # Mixtral FP8 example:
      # Start:              {0: {".experts.*.w1.weight": [8x(o,i)], ".experts.*.w3.weight": [8x(o,i)]},
      #                      1: {".experts.*.w1.weight": [8x(o/B,i/B)], ".experts.*.w3.weight": [8x(o/B,i/B)]}}
      # After Merge(dim=0): {0: {".experts.*.w1.weight": (8,o,i), ".experts.*.w3.weight": (8,o,i)},
      #                      1: {".experts.*.w1.weight": (8,o/B,i/B), ".experts.*.w3.weight": (8,o/B,i/B)}}
      # After Cat(dim=1):   {0: {".experts.gate_up_proj": (8,2o,i)},
      #                      1: {".experts.gate_up_proj": (8,2o/B,i/B)}}
      ```
      Similarly for 1-to-many `Chunk(dim=0)`:
      ```python
      # Start:              {0: {"qkv_proj": [Tensor]}}
      # After Chunk(dim=0): {0: {"q_proj": Tensor_q, "k_proj": Tensor_k, "v_proj": Tensor_v}}
      ```
    - **`QuantizationOp` subclasses** act across components per `(pattern, index)` via `op.apply(...)`, always writing
      back to `{component: {pattern: [tensor]}}`:
      - `Fp8Dequantize` (prepended): `{0: q, 1: s} -> {0: dense}` (drops component `1` before structural ops).
      - `Fp8Quantize` (appended): `{0: dense} -> {0: q, 1: inv_scales}` (adds component `1` after structural ops).
      - `Fp8Deserialize` (appended): `{0: q, 1: s} -> {0: q_cast, 1: s_cast}` (preserves components `0` and `1`).
    - **Final emit**: restores `(prefix, suffix)` from `first_param_name` and, for any `component != 0`, re-applies
      `rename_component=hf_quantizer.resolve_key`:
      ```python
      realized_value = {
          "model.layers.0.mlp.experts.gate_up_proj":           Tensor_q,
          "model.layers.0.mlp.experts.gate_up_proj_scale_inv": Tensor_s,
      }
      ```

    `revert_weight_conversion` mirrors this exact pipeline in reverse: reversed structural ops (`Chunk`,
    `SplitModulelist`), `hf_quantizer.rename_layer(..., reverse=True)` on ingest, and `hf_quantizer.resolve_key` on
    emit.
    """
    base_model_prefix = model.base_model_prefix
    device_map = load_config.device_map or {"": "cpu"}
    hf_quantizer = load_config.hf_quantizer
    dtype = load_config.dtype
    disk_offload_folder = load_config.disk_offload_folder
    offload_buffers = load_config.offload_buffers
    dtype_plan = load_config.dtype_plan or {}
    weight_mapping = load_config.weight_mapping or []
    meta_model_state_dict = model.state_dict()
    model_buffers = {k for k, _ in model.named_buffers()}

    # We start from all missing keys, and we will remove/add them from the proper containers as loading advances
    loading_info = LoadStateDictInfo(
        missing_keys=set(meta_model_state_dict.keys()),
        unexpected_keys=set(),
        mismatched_keys=set(),
        conversion_errors={},
        error_msgs=[],
        skipped_pp_keys=set(),
    )

    if hasattr(hf_quantizer, "update_weight_conversions"):
        weight_mapping = hf_quantizer.update_weight_conversions(weight_mapping, model) or weight_mapping
    elif hasattr(hf_quantizer, "map_module_to_quantizer"):
        hf_quantizer.map_module_to_quantizer(model, weight_mapping)

    # We use threading by default, if not explicitly deactivated via env variable. If we have to offload,
    # we cannot use it either to control the memory as we are under memory constraints, so we need to be sequential.
    # When doing on-t-fly quantization, we also use sync loading to avoid worker threads loading full-precision
    # tensors to GPU faster than the main thread can quantize them, which would cause a large memory spike.
    has_on_the_fly_quantization = hf_quantizer is not None and not hf_quantizer.pre_quantized
    if (
        is_env_variable_true("HF_DEACTIVATE_ASYNC_LOAD")
        or "disk" in device_map.values()
        or has_on_the_fly_quantization
    ):
        thread_pool = None
    else:
        thread_pool = ThreadPoolExecutor(max_workers=GLOBAL_WORKERS)

    renamings = [entry for entry in weight_mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in weight_mapping if isinstance(entry, WeightConverter)]
    param_name_to_load: dict[str, WeightConverter] = {}

    if dtype_plan != {}:
        dtype_policy_alt, dtype_policy_by_group_name, _ = build_glob_alternation(list(dtype_plan.keys()))

    pattern_to_converter = {k: converter for converter in converters for k in converter.source_patterns}

    state_dict = sorted(state_dict.items(), key=lambda kv: dot_natural_key(kv[0]))
    has_component_quantizer = hf_quantizer is not None and hasattr(hf_quantizer, "rename_layer")
    for original_key, tensor in state_dict:
        # 1. Model renamings first so `hf_quantizer.rename_layer` always sees canonical model module names
        key = apply_renamings(original_key, renamings)
        was_renamed = key != original_key
        # 2. Quantizer rename -> canonical key + unique component name from `serialized_names`
        component = ""
        if has_component_quantizer:
            key, component = hf_quantizer.rename_layer(key)
        # Re-run renamings only if step 1 didn't match and peeling a companion suffix revealed a `.weight`-anchored rename
        pending_renamings = renamings if (not was_renamed and component) else []
        # 3. Match at most one WeightConverter + adjust `base_model_prefix`
        renamed_key, source_pattern = rename_source_key(
            key, pending_renamings, converters, base_model_prefix, meta_model_state_dict
        )

        # Resolve concrete serialized param before checking fallback (handles formats like MXFP4 whose model params
        # are `gate_up_proj_blocks`/`gate_up_proj_scales` rather than `gate_up_proj`).
        meta_key = renamed_key
        if component and has_component_quantizer:
            try:
                resolved = hf_quantizer.resolve_key(renamed_key, component)
            except KeyError:
                resolved = None
            if resolved is not None and resolved in meta_model_state_dict:
                meta_key = resolved

        if (
            renamed_key not in meta_model_state_dict
            and meta_key not in meta_model_state_dict
            and original_key in meta_model_state_dict
        ):
            renamed_key, source_pattern = rename_source_key(
                original_key, [], [], base_model_prefix=base_model_prefix, meta_state_dict=meta_model_state_dict
            )
            component = ""
            meta_key = renamed_key

        # 4. Collect into 3-level converter (`component -> pattern -> list`)
        if meta_key in meta_model_state_dict:
            empty_param = meta_model_state_dict.get(meta_key)
            if renamed_key not in param_name_to_load:
                if source_pattern is not None:
                    conv = deepcopy(pattern_to_converter[source_pattern])
                else:
                    conv = WeightConverter(renamed_key, renamed_key, [])
                if has_component_quantizer:
                    conv = hf_quantizer.weight_converter(conv, model, renamed_key)
                param_name_to_load[renamed_key] = conv
            mapping = param_name_to_load[renamed_key]
            pattern_key = source_pattern if source_pattern is not None else renamed_key

            # Handle dtype casting
            needs_quantization = has_on_the_fly_quantization and (
                any(isinstance(op, QuantizationOp) for op in mapping.operations)
                if has_component_quantizer
                else hf_quantizer.param_needs_quantization(model, renamed_key)
            )
            _dtype = dtype
            if dtype_plan and (matched := dtype_policy_alt.search(meta_key)):
                _dtype = dtype_plan[dtype_policy_by_group_name[matched.lastgroup]]
            elif empty_param is not None and empty_param.dtype != _dtype and not needs_quantization:
                _dtype = empty_param.dtype
            if hf_quantizer is not None and hf_quantizer.pre_quantized:
                _dtype = hf_quantizer.get_new_dtype(mapping, tensor, _dtype)

            tensor_idx = mapping.next_tensor_idx(pattern_key, component)
            param_device = get_device(device_map, meta_key, valid_torch_device=True)
            sharding_op = DtensorShardOperation(empty_param) if is_dtensor(empty_param) else None
            if sharding_op is None and mapping.force_cpu:
                param_device = "cpu"

            future_or_tensor = spawn_materialize(
                thread_pool, tensor, param_device, _dtype, sharding_op=sharding_op, tensor_idx=tensor_idx
            )
            mapping.add_tensor(pattern_key, component, future_or_tensor)
        elif source_pattern is not None:  # add all target keys as unexpected
            mapping = pattern_to_converter[source_pattern]
            for k in mapping.target_patterns:
                _add_unmatched_checkpoint_key(
                    renamed_key.replace(mapping.target_patterns[0], k),
                    model,
                    loading_info,
                )
        else:
            _add_unmatched_checkpoint_key(renamed_key, model, loading_info)

    rename_component = hf_quantizer.resolve_key if has_component_quantizer else None

    try:
        for first_param_name, mapping in tqdm(param_name_to_load.items(), desc="Loading weights"):
            try:
                realized_value = mapping.convert(
                    first_param_name,
                    model=model,
                    config=model.config,
                    loading_info=loading_info,
                    rename_component=rename_component,
                )
                # Legacy on-the-fly quantizers (pre-`QuantizationOp` migration in PR 2)
                if (
                    has_on_the_fly_quantization
                    and not has_component_quantizer
                    and hf_quantizer.param_needs_quantization(model, first_param_name)
                ):
                    legacy_op = hf_quantizer.get_quantize_ops()
                    with log_conversion_errors(
                        first_param_name, loading_info, (len(realized_value), first_param_name), legacy_op
                    ):
                        realized_value = legacy_op.convert(
                            realized_value,
                            source_patterns=mapping.source_patterns,
                            target_patterns=mapping.target_patterns,
                            full_layer_name=first_param_name,
                            model=model,
                            config=model.config,
                            missing_keys=loading_info.missing_keys,
                        )
                for target_name, param in realized_value.items():
                    param = param[0] if isinstance(param, list) else param
                    param_device = get_device(device_map, target_name)
                    if getattr(mapping, "force_cpu", False) and param_device != "disk":
                        param = param.to(param_device)
                    if param_device == "disk" and (target_name not in model_buffers or offload_buffers):
                        disk_offload_index = offload_and_maybe_resave_param(
                            target_name, param, loading_info, disk_offload_folder, disk_offload_index, mapping
                        )
                    else:
                        set_param_for_module(model, target_name, param, loading_info, hf_quantizer)

                del realized_value

            except SkipParameters:
                continue

    finally:
        if thread_pool is not None:
            thread_pool.shutdown(wait=False, cancel_futures=True)

    model_specific_conversions = [conversion for conversion in weight_mapping if conversion.was_used()]
    model._weight_conversions = model_specific_conversions

    return loading_info, disk_offload_index


def revert_weight_conversion(
    model: PreTrainedModel,
    state_dict: dict[str, torch.Tensor],
    hf_quantizer: HfQuantizer | None = None,
):
    """
    Revert the conversion mapping used to load `model` with `from_pretrained` (stored on `model._weight_conversions`),
    or fall back to the default `get_model_conversion_mapping(model, add_legacy=False)` if instantiated from scratch.

    Mirrors `convert_and_load_state_dict_in_model` in reverse:
    1. Peels quantized companion keys via `hf_quantizer.rename_layer(original_key, reverse=True)` -> `(key, component)`.
    2. Matches reversed converters (`Chunk`, `SplitModulelist`, ...) first and collects into 3-level
       `collected_tensors[component][pattern]`, letting `hf_quantizer.weight_converter(..., reverse=True)` attach any
       optional `serialize` op (or on-the-fly `quantize` op when saving a dense model with an explicit `hf_quantizer`).
    3. Runs `reversed_converter.convert(..., rename_component=hf_quantizer.resolve_key)` so every component (`0` weight,
       `1` scale_inv, ...) is split in lockstep and emitted under its serialized disk name, then applies reversed
       `WeightRenaming`s (e.g. `.mlp.` -> `.block_sparse_moe.`).
    """
    if hf_quantizer is None:
        hf_quantizer = getattr(model, "hf_quantizer", None)

    weight_conversions = getattr(model, "_weight_conversions", None)
    if weight_conversions is None:
        from .conversion_mapping import get_model_conversion_mapping

        weight_conversions = get_model_conversion_mapping(model, add_legacy=False)
        weight_conversions = [x for x in weight_conversions if not isinstance(x, PrefixChange)]
        weight_conversions = weight_conversions if len(weight_conversions) > 0 else None

    has_component_quantizer = hf_quantizer is not None and hasattr(hf_quantizer, "rename_layer")
    if weight_conversions is None and not has_component_quantizer:
        return state_dict

    weight_conversions = (weight_conversions or [])[::-1]
    reverse_weight_conversions = [conversion.reverse_transform() for conversion in weight_conversions]
    renamings = [entry for entry in reverse_weight_conversions if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in reverse_weight_conversions if isinstance(entry, WeightConverter)]
    pattern_to_converter = {k: converter for converter in converters for k in converter.source_patterns}

    conversion_mapping: dict[str, WeightRenaming | WeightConverter] = {}
    state_dict = sorted(state_dict.items(), key=lambda kv: dot_natural_key(kv[0]))
    for original_key, tensor in state_dict:
        key, component = original_key, ""
        if has_component_quantizer and getattr(model, "hf_quantizer", None) is not None:
            key, component = hf_quantizer.rename_layer(original_key, reverse=True)
        renamed_key, source_pattern = apply_converters(key, converters)
        if source_pattern is not None:
            if renamed_key not in conversion_mapping:
                conv = deepcopy(pattern_to_converter[source_pattern])
                if has_component_quantizer:
                    conv = hf_quantizer.weight_converter(conv, model, original_key, reverse=True)
                conversion_mapping[renamed_key] = conv
            conversion_mapping[renamed_key].add_tensor(source_pattern, component, tensor)
        elif has_component_quantizer:
            if key not in conversion_mapping:
                conv = hf_quantizer.weight_converter(WeightConverter(key, key, []), model, key, reverse=True)
                conversion_mapping[key] = conv
            conversion_mapping[key].add_tensor(key, component, tensor)
        else:
            renamed_key = apply_renamings(original_key, renamings)
            mapping = conversion_mapping.setdefault(renamed_key, WeightRenaming(original_key, renamed_key))
            mapping.add_tensor(original_key, "", tensor)

    rename_component = hf_quantizer.resolve_key if has_component_quantizer else None
    new_state_dict = {}
    for first_param_name, reversed_converter in conversion_mapping.items():
        realized_value = reversed_converter.convert(
            first_param_name, model=model, config=model.config, rename_component=rename_component
        )
        for target_name, param in realized_value.items():
            param = param[0] if isinstance(param, list) else param
            if isinstance(reversed_converter, WeightConverter):
                target_name = apply_renamings(target_name, renamings)
            new_state_dict[target_name] = param

    return new_state_dict
