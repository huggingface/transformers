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

import re
import types

import torch

from transformers.utils import logging
from transformers.utils.import_utils import get_current_accelerator, is_torch_available, is_torchao_available


if is_torch_available():
    from ..core_model_loading import ConversionOps
from ..quantizers.quantizers_utils import get_module_from_name


if is_torchao_available():
    from torchao.prototype.safetensors.safetensors_support import (
        unflatten_tensor_state_dict,
    )
    from torchao.prototype.safetensors.safetensors_utils import is_metadata_torchao

logger = logging.get_logger(__name__)


def _linear_extra_repr(self):
    from torchao.utils import TorchAOBaseTensor

    weight = self.weight.__class__.__name__ if isinstance(self.weight, TorchAOBaseTensor) else None
    if weight is None:
        return f"in_features={self.weight.shape[1]}, out_features={self.weight.shape[0]}, weight=None"
    else:
        return f"in_features={self.weight.shape[1]}, out_features={self.weight.shape[0]}, weight={weight}"


class TorchAoQuantize(ConversionOps):
    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    @staticmethod
    def _get_fqn_config(config, param_name):
        """Exact parameter and module names take precedence over the first matching regex."""
        module_name, _, _ = param_name.rpartition(".")
        rules = config.fqn_to_config
        if param_name in rules:
            return rules[param_name]
        if module_name in rules:
            return rules[module_name]
        for key, value in rules.items():
            if key.startswith("re:"):
                pattern = key.removeprefix("re:")
                if re.fullmatch(pattern, param_name) or re.fullmatch(pattern, module_name):
                    return value
        return rules.get("_default")

    @staticmethod
    def _move_to_device(module: torch.nn.Module, device, parameter_name: str | None):
        if parameter_name is None:
            module.to(device)
            return

        # Other expert projections may still be on meta or already quantized and offloaded.
        param = module.get_parameter(parameter_name)
        module._parameters[parameter_name] = torch.nn.Parameter(param.to(device), requires_grad=param.requires_grad)

    def _quantize(self, module: torch.nn.Module, config, *, parameter_name: str | None = None, filter_fn=None):
        """Pack a module or one named parameter, using the accelerator for CPU-offloaded weights."""
        from torchao.quantization import FqnToConfig, quantize_

        if parameter_name is None:
            param = module.weight
        else:
            param = module.get_parameter(parameter_name)
            config = FqnToConfig({parameter_name: config})

        offload = self.hf_quantizer.offload_to_cpu and param.device.type == "cpu"
        if offload:
            self._move_to_device(module, get_current_accelerator() or "cuda", parameter_name)
        quantize_(module, config, filter_fn=filter_fn)
        if offload:
            self._move_to_device(module, "cpu", parameter_name)

    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        model: torch.nn.Module | None = None,
        full_layer_name: str | None = None,
        missing_keys=None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Torchao replaces weights in place, so install the checkpoint tensor before quantizing it."""
        from torchao.quantization import FqnToConfig

        value = next(iter(input_dict.values()))
        if isinstance(value, list):
            value = value[0]

        module, tensor_name = get_module_from_name(model, full_layer_name)
        module._parameters[tensor_name] = torch.nn.Parameter(value, requires_grad=value.requires_grad)
        quantization_config = self.hf_quantizer.quantization_config
        untie_embeddings = quantization_config.untie_embedding_weights and module is model.get_input_embeddings()
        if untie_embeddings:
            model.config.get_text_config(decoder=True).tie_word_embeddings = False

        config = quantization_config.get_apply_tensor_subclass()
        explicit_fqn = isinstance(config, FqnToConfig)
        if explicit_fqn:
            config = self._get_fqn_config(config, full_layer_name)
            if config is None:
                return {full_layer_name: value}

        result = {}
        # A backend-selected router parameter can also be called "weight".
        is_module_weight = tensor_name == "weight" and (
            explicit_fqn or isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
        )
        if is_module_weight:
            if untie_embeddings:
                result["lm_head.weight"] = module.weight.clone()
            # An explicit match overrides torchao's default Linear filter.
            filter_fn = (lambda module, fqn: True) if explicit_fqn else None
            self._quantize(module, config, filter_fn=filter_fn)
            module._is_hf_initialized = True
            for param in module.parameters(recurse=False):
                param._is_hf_initialized = True
        else:
            self._quantize(module, config, parameter_name=tensor_name)
            # Missing siblings still need initialization after checkpoint loading.
            module.get_parameter(tensor_name)._is_hf_initialized = True

        # Torchao quantization requires local tensors for tensor parallelism.
        module._hf_quantized_needs_local_tp = True
        missing_keys.discard(full_layer_name)
        return result


class TorchAoDeserialize(ConversionOps):
    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        source_patterns: list[str] | None = None,
        model: torch.nn.Module | None = None,
        full_layer_name: str | None = None,
        missing_keys=None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """
        Consolidates tensor subclass components before reconstructing the object

        For example:
            input_dict: {
                "_weight_qdata": torch.Tensor,
                "_weight_scale": torch.Tensor,
            }
            full_layer_name: "model.layers.0.self_attn.k_proj.weight"

            Given this, we reconstruct a Float8Tensor instance using the qdata and scale
            and return it as a dictionary with the full_layer_name as the key and the recovered
            Float8Tensor instance as the value.
        """
        is_unsafe_serialization = list(input_dict.keys())[0] not in source_patterns
        module, _ = get_module_from_name(model, full_layer_name)
        # TP must use local tensors because this quantization path does not support DTensor inputs or weights.
        module._hf_quantized_needs_local_tp = True

        param_data = {}
        layer_name = ".".join(full_layer_name.split(".")[:-1])
        if is_unsafe_serialization:
            if isinstance(input_dict["weight"], list):
                weight = input_dict["weight"][0]
            else:
                weight = input_dict["weight"]
        else:
            for suffix in input_dict.keys():
                if len(input_dict[suffix]) != 1:
                    raise ValueError(
                        f"Expected a single tensor for {suffix} but got {len(input_dict[suffix])} tensors instead"
                    )
                param_data[f"{layer_name}.{suffix}"] = input_dict[suffix][0]

        # If it's unsafe-serialized (i.e. not safetensors), no need for anything
        if is_unsafe_serialization:
            return {full_layer_name: weight}
        elif not is_metadata_torchao(self.hf_quantizer.metadata):
            raise ValueError("Invalid torchao safetensors metadata")

        unflattened_state_dict, leftover_state_dict = unflatten_tensor_state_dict(
            param_data, self.hf_quantizer.metadata
        )
        assert not leftover_state_dict  # there should be no unprocessed tensors
        new_param = unflattened_state_dict[full_layer_name]

        # Add repr to the module
        if isinstance(module, torch.nn.Linear):
            module.extra_repr = types.MethodType(_linear_extra_repr, module)
        module._is_hf_initialized = True
        for param in module.parameters(recurse=False):
            param._is_hf_initialized = True

        return {full_layer_name: new_param}
