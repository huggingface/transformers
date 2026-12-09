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
from abc import ABC, abstractmethod
from collections import defaultdict
from functools import cached_property
from typing import TYPE_CHECKING, Any

from ..utils import is_torch_available, logging
from ..utils.quantization_config import QuantizationConfigMixin, QuantizationMethod
from .quantizers_utils import get_module_from_name, should_convert_module


if TYPE_CHECKING:
    from torch.nn import ModuleList

    from ..core_model_loading import ConversionOps, WeightTransform
    from ..modeling_utils import PreTrainedModel

if is_torch_available():
    import torch

    if not TYPE_CHECKING:
        from torch.nn import ModuleList

        from ..core_model_loading import ConversionOps
else:
    ModuleList = str
    ConversionOps = object


class QuantizationOp(ConversionOps):
    """Base class for quantization ops acting across components (`{component: {pattern: tensors}}`).

    `apply(...)` zips matching components per `(pattern, index)` and calls `convert(...)` on
    `{component: tensor}`, always writing back to `{component: {pattern: [tensor]}}`.
    Final parameter names are produced at emit time by re-applying `hf_quantizer.resolve_key`.
    """

    def __init__(self, hf_quantizer: Any = None):
        self.hf_quantizer: Any = hf_quantizer

    def convert(self, input_dict: dict[Any, Any], full_layer_name: str = "", **kwargs) -> dict[Any, "torch.Tensor"]:
        return {component: (value[0] if isinstance(value, list) else value) for component, value in input_dict.items()}

    def apply(
        self,
        collected: dict[Any, dict[str, Any]],
        prefix: str,
        suffix: str,
        layer_name: str,
        **common_kwargs,
    ) -> dict[Any, dict[str, list["torch.Tensor"]]]:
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


logger = logging.get_logger(__file__)


def get_keys_to_not_convert(model) -> list:
    r"""
    Function to automatically detect keys to not convert for usage like quantization. For example for CausalLM modules
    we may want to keep the lm_head in full precision for numerical stability reasons.
    """
    # remove tied weights
    tied_keys = set()
    if len(model.all_tied_weights_keys) > 0:
        tied_keys = set(model.all_tied_weights_keys.values()) | set(model.all_tied_weights_keys.keys())

    # remove last module
    last_module_key = {list(model.named_parameters())[-1][0]}

    # remove output emb
    output_emb_module = model.get_output_embeddings()
    output_emb_keys = {
        name
        for name, module in model.named_modules()
        if output_emb_module is not None and id(module) == id(output_emb_module)
    }
    modules_to_not_convert = tied_keys | last_module_key | output_emb_keys

    modules_to_not_convert = list({k.removesuffix(".weight") for k in modules_to_not_convert})

    return list(modules_to_not_convert)


def assign_is_quantized(model):
    from ..modeling_utils import PreTrainedModel

    for module in model.modules():
        if isinstance(module, PreTrainedModel):
            module.config._is_quantized = True


class HfQuantizer(ABC):
    """
    Abstract class of the HuggingFace quantizer. Supports for now quantizing HF transformers models for inference and/or quantization.
    This class is used only for transformers.PreTrainedModel.from_pretrained and cannot be easily used outside the scope of that method
    yet.

    Attributes
        quantization_config (`transformers.utils.quantization_config.QuantizationConfigMixin`):
            The quantization config that defines the quantization parameters of your model that you want to quantize.
        requires_calibration (`bool`):
            Whether the quantization method requires to calibrate the model before using it.
    """

    skip_cache_allocator = False
    requires_calibration = False
    # The exact module names of the quantization plan (e.g. `lm_head` in `{"lm_head": fp8, "*": fp8}`), set by the
    # plan: they override a format's default skips, `get_modules_to_not_convert` leaves them out
    plan_module_names: list[str] = []

    def __init__(self, quantization_config: QuantizationConfigMixin, **kwargs):
        self.quantization_config = quantization_config
        self.pre_quantized = kwargs.pop("pre_quantized", True)

        if not self.pre_quantized and self.requires_calibration:
            raise ValueError(
                f"The quantization method {quantization_config.quant_method} does require the model to be pre-quantized."
                f" You explicitly passed `pre_quantized=False` meaning your model weights are not quantized. Make sure to "
                f"pass `pre_quantized=True` while knowing what you are doing."
            )

    def update_dtype(self, dtype: "torch.dtype") -> "torch.dtype":
        """
        Some quantization methods require to explicitly set the dtype of the model to a
        target dtype. You need to override this method in case you want to make sure that behavior is
        preserved

        Args:
            dtype (`torch.dtype`):
                The input dtype that is passed in `from_pretrained`
        """
        return dtype

    def update_device_map(self, device_map: dict[str, Any] | None) -> dict[str, Any] | None:
        """
        Override this method if you want to pass a override the existing device map with a new
        one. E.g. for bitsandbytes, since `accelerate` is a hard requirement, if no device_map is
        passed, the device_map is set to `"auto"``

        Args:
            device_map (`Union[dict, str]`, *optional*):
                The device_map that is passed through the `from_pretrained` method.
        """
        return device_map

    @property
    def quantized_element_size(self) -> float | None:
        """Bytes per element of a quantized weight, `None` to use the param's own element size."""
        return None

    def param_element_size(self, model: "PreTrainedModel", param_name: str, param: "torch.Tensor") -> float:
        if self.quantized_element_size is not None and self.param_needs_quantization(model, param_name):
            return self.quantized_element_size
        return param.element_size()

    def get_new_dtype(self, converter, param, dtype: "torch.dtype | None") -> "torch.dtype | None":
        """
        This happens at materialization time, when the tensor is sent from disk to device.
        `dtype` to cast the pre-quantized checkpoint tensor `param` in.
        If that param is not quantized (float type) we use the input `dtype` that comes from the initialized `nn.Module`.

        If the quantization method has a `Deserializer` or `Dequantizer` (load function) we return None so it's handled by them.
        """
        is_float = (
            param.get_dtype().startswith(("F", "BF")) if hasattr(param, "get_dtype") else param.is_floating_point()
        )
        is_load_input = any(getattr(op, "hf_quantizer", None) for op in getattr(converter, "operations", ()))
        return dtype if is_float and not is_load_input else None

    def adjust_max_memory(self, max_memory: dict[str, int | str]) -> dict[str, int | str]:
        """adjust max_memory argument for infer_auto_device_map() if extra memory is needed for quantization"""
        return max_memory

    def param_needs_quantization(self, model: "PreTrainedModel", param_name: str, **kwargs) -> bool:
        """
        Check whether a given param needs to be quantized.
        """
        return False

    @property
    def all_quantizers(self) -> list["HfQuantizer"]:
        """The quantizers loading the model: this one, or the ones of a quantization plan"""
        return [self]

    def get_quantizer(self, name: str) -> "HfQuantizer | None":
        """
        The quantizer of the module or param `name`: this one unless `modules_to_not_convert` skips its module, or in
        a quantization plan the one of its pattern (the skips are folded into the plan, see its `replace_modules`)
        """
        module = name.rpartition(".")[0]
        return self if should_convert_module(module, getattr(self, "modules_to_not_convert", None)) else None

    def validate_environment(self, *args, **kwargs):
        """
        This method is used to potentially check for potential conflicts with arguments that are
        passed in `from_pretrained`. You need to define it for all future quantizers that are integrated with transformers.
        If no explicit check are needed, simply return nothing.
        """
        return

    def update_parallel_plan(self, model, parallel_plan: dict[str, str]):
        """
        Updates in place `model.tp_plan` or `model.ep_plan` (the full plans, merged from the config and all
        sub-configs) to take into account the quantizer's custom keys like 'inv_scale'"""
        from ..distributed.parallel_utils import replace_layer_number_by_wildcard

        params = {replace_layer_number_by_wildcard(name) for name, _ in model.named_parameters()}
        names = {name for serialized in self.serialized_names.values() for name in serialized.values()}
        # A param named after a planned one shards like it: `gate_up_proj_scale_inv`, `gate_up_proj_blocks`
        for key, style in list(parallel_plan.items()):
            module, _, planned = key.rpartition(".")
            for name in names:
                if name.startswith(planned) and f"{module}.{name}" in params - parallel_plan.keys():
                    parallel_plan[f"{module}.{name}"] = style

    def update_attn_implementation(self, config):
        """Sees the requested `attn_implementation` before the model is built, so a quantizer can default it."""
        return config

    def _process_model_before_weight_loading(self, model, **kwargs):
        return model

    def quantized_module(self, name: str, module: "torch.nn.Module") -> "torch.nn.Module | None":
        """
        The quantized module replacing `module` (named `name`) before loading, created on meta, or `None` to keep it.
        `replace_modules` swaps them in one pass over the model, shared by the quantizers of a quantization plan.
        """
        return None

    @property
    def replaces_modules(self) -> bool:
        """Whether this quantizer swaps its modules through `quantized_module`"""
        return type(self).quantized_module is not HfQuantizer.quantized_module

    def replace_modules(self, model):
        """
        Swaps the modules for their quantized ones, in one pass: like the dtype plan's, the pattern a module's params
        match picks its quantizer (this one, or in a quantization plan the one of its pattern).
        """
        replaced, swapped = set(), ()
        for name, module in list(model.named_modules()):
            if name.startswith(swapped):  # inside a module already swapped
                continue
            if not module._parameters:  # containers are never swapped
                continue

            quantizer = self.get_quantizer(f"{name}.")
            if quantizer is None or not quantizer.replaces_modules:
                continue
            with torch.device("meta"):
                new_module = quantizer.quantized_module(name, module)
            if new_module is None:
                continue

            model.set_submodule(name, new_module)
            replaced.add(quantizer)
            swapped += (f"{name}.",)

        for quantizer in self.all_quantizers:
            if quantizer.replaces_modules and quantizer not in replaced:
                logger.warning(
                    f"No module was quantized with {quantizer.quantization_config.quant_method}: please double check "
                    "the model architecture and `modules_to_not_convert`."
                )

    def preprocess_model(self, model: "PreTrainedModel", dtype=None, **kwargs):
        """
        Setting model attributes and/or converting model before weights loading. At this point
        the model should be initialized on the meta device so you can freely manipulate the skeleton
        of the model in order to replace modules in-place. Make sure to override the abstract method `_process_model_before_weight_loading`.

        Args:
            model (`~transformers.PreTrainedModel`):
                The model to quantize
            kwargs (`dict`, *optional*):
                The keyword arguments that are passed along `_process_model_before_weight_loading`.
        """
        # The model's own attributes, once: a plan mixes formats, so the last quantizer of the loop is not "the"
        # method (it is `"mix"`), and each quantizer only prepares the modules its own patterns name
        setattr(model, "is_quantized", True)
        setattr(model, "quantization_method", self.quantization_config.quant_method)
        for quantizer in self.all_quantizers:
            if quantizer.pre_quantized:
                quantizer._convert_model_for_quantization(model)
            quantizer._process_model_before_weight_loading(model, **kwargs)
        self.replace_modules(model)
        for quantizer in self.all_quantizers:
            quantizer.update_parallel_plan(model, model.tp_plan)
            quantizer.update_parallel_plan(model, model.ep_plan)

    def _process_model_after_weight_loading(self, model: "PreTrainedModel", **kwargs):
        return model

    def postprocess_model(self, model: "PreTrainedModel", **kwargs):
        """
        Post-process the model post weights loading.
        Make sure to override the abstract method `_process_model_after_weight_loading`.

        Args:
            model (`~transformers.PreTrainedModel`):
                The model to quantize
            kwargs (`dict`, *optional*):
                The keyword arguments that are passed along `_process_model_after_weight_loading`.
        """
        model.config.quantization_config = self.quantization_config

        if self.pre_quantized and getattr(self.quantization_config, "dequantize", False):
            self.remove_quantization_config(model)
        else:
            assign_is_quantized(model)

        return self._process_model_after_weight_loading(model, **kwargs)

    def remove_quantization_config(self, model):
        """
        Remove the quantization config from the model.
        """
        if hasattr(model, "hf_quantizer"):
            del model.hf_quantizer
        if hasattr(model.config, "quantization_config"):
            del model.config.quantization_config
        if hasattr(model, "quantization_method"):
            del model.quantization_method
        if hasattr(model, "_weight_conversions"):
            del model._weight_conversions
        model.is_quantized = False

    def dequantize(self, model, dtype=None):
        """
        Potentially dequantize the model to retrieve the original model, with some loss in accuracy / performance.
        Note not all quantization schemes support this.
        """
        if dtype is None:
            # using the same dtype we used to load the model. If we don't do that, we might have issues with modules we didn't quantize.
            # or we need to upcast everything to the same dtype
            dtype = model.config.dtype
        model = self._dequantize(model, dtype=dtype)
        self.remove_quantization_config(model)

        return model

    def _dequantize(self, model, dtype=None):
        raise NotImplementedError(
            f"{self.quantization_config.quant_method} has no implementation of `dequantize`, please raise an issue on GitHub."
        )

    def get_modules_to_not_convert(
        self,
        model: "PreTrainedModel",
        skip_modules: list[str] | None = None,
        keep_in_fp32_modules: list[str] | None = None,
        add_default_skips: bool = False,
    ):
        if skip_modules is None or add_default_skips:
            modules_to_not_convert = get_keys_to_not_convert(model)
        else:
            modules_to_not_convert = []

        if skip_modules is not None:
            modules_to_not_convert.extend(skip_modules)

        if keep_in_fp32_modules is not None:
            modules_to_not_convert.extend(keep_in_fp32_modules)

        return [name for name in set(modules_to_not_convert) if name not in self.plan_module_names]

    @property
    def is_qat_trainable(self) -> bool:
        """Flag indicating whether the quantized model can carry out quantization aware training"""
        return False

    @property
    def is_compileable(self) -> bool:
        """Flag indicating whether the quantized model can be compiled"""
        return False

    def get_state_dict_and_metadata(self, model):
        """Get state dict and metadata. Useful when we need to modify a bit the state dict due to quantization"""
        return None, {}

    @abstractmethod
    def is_serializable(self): ...

    @property
    @abstractmethod
    def is_trainable(self): ...

    def _convert_model_for_quantization(self, model):
        # TODO: this is the legacy way of replacing a module, patch a class before loading. It should move to
        # `quantized_module`, which builds the module and is the only way a plan can mix formats
        for name, module in model.named_modules():
            module_class_name = module.__class__.__name__
            if module_class_name in MODULES_TO_PATCH_FOR_QUANTIZATION and (
                self.quantization_config.quant_method
                in MODULES_TO_PATCH_FOR_QUANTIZATION[module_class_name]["quantization_methods"]
            ):
                with torch.device("meta"):
                    parent_module, name = get_module_from_name(model, name)
                    parent_module._modules[name] = MODULES_TO_PATCH_FOR_QUANTIZATION[module_class_name]["module_name"](
                        model.config.get_text_config()
                    )

    def get_quantize_ops(self):
        raise NotImplementedError(
            f"{self.quantization_config.quant_method} is not available yet and will be supported soon."
        )

    # Maps each canonical parameter leaf to `{component_key: serialized_name}` (required for formats with `QuantizationOp`).
    # E.g. `{"weight": {"weight": "weight", "scale": "weight_scale_inv"}}`.
    serialized_names: dict[str, dict[str, str]] = {}

    def get_load_operations(self) -> dict[str, type["QuantizationOp"]]:
        """
        Op classes loading the serialized tensors, e.g. `{"deserialize": Mxfp4Deserialize, "dequantize": Mxfp4Dequantize}`.
        A deserialization runs after the ops of a param's converter, a dequantization before them (e.g. before a
        per-expert merge).
        """
        return {}

    def get_load_operation(self, reverse: bool = False) -> "QuantizationOp | None":
        """The `QuantizationOp` instance for load (`reverse=False`) or save (`reverse=True`)."""
        dequantize = getattr(self.quantization_config, "dequantize", False)
        load_ops = self.get_load_operations()

        if reverse:
            if dequantize:
                return None
            if "serialize" in load_ops:
                return load_ops["serialize"](self)
            return None

        if not self.pre_quantized:
            return self.get_quantize_ops()
        op_cls = load_ops.get("dequantize" if dequantize else "deserialize")
        return op_cls(self) if op_cls is not None else None

    # Globs of a checkpoint's keys (the first one naming a key wins) to our name, on the format's layers, see
    # `rename_layer`. E.g. `{"scale": "weight_scale_inv"}` renames `*.scale`
    checkpoint_renames: dict[str, str] = {}

    @staticmethod
    def _compile_suffix_matcher(patterns: list[str]):
        """Build a pre-compiled suffix alternation regex anchored at `.` (or start of key)."""
        from ..core_model_loading import build_glob_alternation

        globs = []
        for pattern in patterns:
            escaped = pattern.replace(".", r"\.")
            globs.append(rf"{escaped}$" if pattern.startswith(".") else rf"(?:^|\.){escaped}$")
        regex, group_to_glob, _ = build_glob_alternation(globs)
        return regex, list(group_to_glob)

    def resolve_key(self, target_key: str, component: str) -> str:
        """
        Map `(target_key, component)` back to its serialized parameter name via `self.serialized_names`.

        Example (FP8):
            resolve_key("model.layers.0.mlp.experts.gate_up_proj", "weight") -> "model.layers.0.mlp.experts.gate_up_proj"
            resolve_key("model.layers.0.mlp.experts.gate_up_proj", "scale")  -> "model.layers.0.mlp.experts.gate_up_proj_scale_inv"
            resolve_key("model.layers.0.mlp.experts.2.w1.weight", "scale")   -> "model.layers.0.mlp.experts.2.w1.weight_scale_inv"
        """
        if not component:
            return target_key
        prefix, dot, leaf = target_key.rpartition(".")
        components = self.serialized_names.get(leaf) or self.serialized_names.get(f".{leaf}")
        if components is None or component not in components:
            raise KeyError(
                f"{self.__class__.__name__}.serialized_names has no component {component!r} for leaf {leaf!r} "
                f"(target_key={target_key!r})."
            )
        serialized = components[component]
        return f"{prefix}{serialized}" if serialized.startswith(".") else f"{prefix}{dot}{serialized}"

    @cached_property
    def _checkpoint_renamer(self):
        if not self.checkpoint_renames:
            return None
        items = sorted(self.checkpoint_renames.items(), key=lambda kv: -len(kv[0]))
        regex, groups = self._compile_suffix_matcher([pattern for pattern, _ in items])
        by_group = {group: (pattern.rsplit(".", 1)[-1], repl) for group, (pattern, repl) in zip(groups, items)}
        return regex, by_group

    @cached_property
    def _serialized_matcher(self):
        if not self.serialized_names:
            return None
        entries = sorted(
            (
                (name, base, component)
                for base, components in self.serialized_names.items()
                for component, name in components.items()
            ),
            key=lambda item: -len(item[0]),
        )
        regex, groups = self._compile_suffix_matcher([name for name, _, _ in entries])
        return regex, dict(zip(groups, entries))

    def rename_layer(self, key: str, reverse: bool = False) -> tuple[str, str]:
        """
        Peel a serialized companion suffix off `key` using the pre-compiled `build_glob_alternation` matchers,
        returning `(canonical_key, component_key)`.

        On load (`reverse=False`), `self.checkpoint_renames` runs first (e.g. `.scale` -> `.weight_scale_inv`),
        then `self.serialized_names` maps the leaf to its canonical base and component key:
            "model.layers.0.mlp.experts.2.w1.weight_scale_inv" -> ("model.layers.0.mlp.experts.2.w1.weight", "scale")
            "model.layers.0.mlp.experts.gate_up_proj_scale_inv" -> ("model.layers.0.mlp.experts.gate_up_proj", "scale")
            "model.layers.0.self_attn.q_proj.bias"             -> ("model.layers.0.self_attn.q_proj.bias", "")
        """
        if not self.serialized_names or (not reverse and not self.pre_quantized):
            return key, ""
        if reverse and getattr(self.quantization_config, "dequantize", False):
            return key, ""

        if not reverse and self._checkpoint_renamer is not None:
            regex, by_group = self._checkpoint_renamer
            if (match := regex.search(key)) is not None and match.lastgroup is not None:
                leaf, replacement = by_group[match.lastgroup]
                key = key[: -len(leaf)] + replacement

        if self._serialized_matcher is not None:
            regex, by_group = self._serialized_matcher
            if (match := regex.search(key)) is not None and match.lastgroup is not None:
                name, base, component = by_group[match.lastgroup]
                return key[: -len(name)] + base, component
        return key, ""

    def weight_converter(
        self,
        transform: "WeightTransform",
        model: "PreTrainedModel",
        param_name: str,
        reverse: bool = False,
    ) -> "WeightTransform":
        """
        Attach this format's `QuantizationOp` (from `get_load_operation(reverse=reverse)`) to `transform.operations`
        without mutating `source_patterns` or `target_patterns`:
        - load with `dequantize=True`: prepended before structural ops so scales fold into dense weights first;
        - load with `deserialize` or on-the-fly `quantize`: appended after structural ops;
        - save (`reverse=True`): appends `get_quantize_ops()` if `model` is dense (no `model.hf_quantizer`), or
          optional `serialize` op if `model` is already quantized.
        """
        from ..core_model_loading import WeightConverter

        if not isinstance(transform, WeightConverter):
            return transform

        if reverse and not self.pre_quantized and getattr(model, "hf_quantizer", None) is None:
            module_name, _, leaf = param_name.rpartition(".")
            modules_to_not_convert = getattr(self, "modules_to_not_convert", None) or []
            if (not self.serialized_names or leaf in self.serialized_names) and should_convert_module(
                module_name, modules_to_not_convert
            ):
                module = model.get_submodule(module_name) if module_name else model
                if self.quantized_module(module_name, module) is not None:
                    if (quant_op := self.get_quantize_ops()) is not None:
                        transform.operations = [*transform.operations, quant_op]
            return transform

        if self.pre_quantized and self.serialized_names:
            leaf = param_name.rpartition(".")[2]
            if leaf not in self.serialized_names and f".{leaf}" not in self.serialized_names:
                return transform
        if not reverse and not self.pre_quantized:
            if not any(
                self.param_needs_quantization(model, param_name.replace(transform.target_patterns[0], target, 1))
                for target in transform.target_patterns
            ):
                return transform

        op = self.get_load_operation(reverse=reverse)
        if op is None:
            return transform
        if not reverse and getattr(self.quantization_config, "dequantize", False):
            transform.operations = [op, *transform.operations]
        else:
            transform.operations = [*transform.operations, op]
        return transform


class SequentialLlama4TextExperts(ModuleList):
    """
    A module that implements a compressed version of a list of expert modules.
    This is specifically designed to work with Llama4TextExperts in MoE layers.
    """

    def __init__(self, config):
        from transformers.models.llama4.modeling_llama4 import Llama4TextMLP

        super().__init__([Llama4TextMLP(config) for _ in range(config.num_local_experts)])
        self.num_experts = config.num_local_experts

    def forward(
        self,
        hidden_states: "torch.Tensor",
    ) -> "torch.Tensor":
        hidden_states = hidden_states.reshape(self.num_experts, -1, hidden_states.shape[-1])
        routed_out = torch.zeros_like(hidden_states)
        for expert_idx in range(self.num_experts):
            routed_out[expert_idx] = self[expert_idx](hidden_states[expert_idx])
        return routed_out


# TODO: legacy, see `_convert_model_for_quantization`: each entry should become a `quantized_module`
class SequentialMiniCPM5MoeExperts(ModuleList):
    """Expose the individual expert linears for prequantized AWQ checkpoints."""

    def __init__(self, config):
        from ..models.minicpm5_moe.modeling_minicpm5_moe import MiniCPM5MoeMLP

        super().__init__(
            [MiniCPM5MoeMLP(config, config.moe_intermediate_size) for _ in range(config.num_local_experts)]
        )

    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        for expert_id in top_k_index.unique().tolist():
            tokens, slots = torch.where(top_k_index == expert_id)
            expert_output = self[expert_id](hidden_states[tokens])
            output.index_add_(0, tokens, expert_output * top_k_weights[tokens, slots, None])
        return output.to(hidden_states.dtype)


MODULES_TO_PATCH_FOR_QUANTIZATION = {
    "MiniCPM5MoeExperts": {
        "module_name": SequentialMiniCPM5MoeExperts,
        "quantization_methods": [QuantizationMethod.AWQ],
    },
    "Llama4TextExperts": {
        "module_name": SequentialLlama4TextExperts,
        "quantization_methods": [
            QuantizationMethod.COMPRESSED_TENSORS,
            QuantizationMethod.BITS_AND_BYTES,
        ],
    },
}
