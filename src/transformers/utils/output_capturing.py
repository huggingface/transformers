# Copyright 2026 The HuggingFace Team. All rights reserved.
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
Contains the logic for automatic additional output capture with our forward decorators.
This mostly describe the hooks used and the logic to make capture thread/context safe.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING

from .import_utils import is_torchdynamo_compiling, requires


if TYPE_CHECKING:
    import torch
    from torch import nn

    from ..modeling_utils import PreTrainedModel


class _CanRecordRegistry(dict):
    """
    The `_can_record_outputs` of each model class, keyed on the model. Classes are stored by name rather than by
    reference, for executorch support.
    """

    def __setitem__(self, model: PreTrainedModel, can_record_outputs: dict | None) -> None:
        super().__setitem__(str(model.__class__), can_record_outputs)

    def get(self, model: PreTrainedModel) -> dict:
        """The `_can_record_outputs` registered for `model`'s class, or `{}` if it has none."""
        return super().get(str(model.__class__)) or {}


_CAN_RECORD_REGISTRY = _CanRecordRegistry()


@dataclass
@requires(backends=("torch",))
class OutputRecorder:
    """
    Configuration for recording outputs from a model via hooks.

    Attributes:
        target_class (Type): The class (e.g., nn.Module) to which the hook will be attached.
        index (Optional[int]): If the output is a tuple/list, optionally record only at a specific index.
        layer_name (Optional[str]): Name of the submodule to target (if needed), e.g., "transformer.layer.3.attn".
        class_name (Optional[str]): Name of the class to which the hook will be attached. Could be the suffix of class name in some cases.
        capture_initial_hidden_state  (bool): Whether to prepend the first module's input as the initial hidden state.
        num_hidden_layers_key (str): The config attribute holding the number of layers captured, used to resolve negative
            `output_hidden_states` indices.
    """

    target_class: type[nn.Module]
    index: int = 0
    layer_name: str | None = None
    class_name: str | None = None
    capture_initial_hidden_state: bool = True
    num_hidden_layers_key: str = "num_hidden_layers"


class CompileableContextVar:
    """
    Convenience wrapper around a ContextVar for usage with `torch.compile`.
    This behaves exactly as a `ContextVar`, except when compilation is triggered in which case it behaves as a simple
    global variable. This is useful as `torch.compile` cannot trace the `get` method of `ContextVar`. This however means
    that the access to the underlying variable is not thread-safe when compilation is triggered.
    """

    def __init__(self, name):
        self.context_var = ContextVar(name, default=None)
        self.global_var = None
        self.compiling = False

    def get(self):
        # Set was called before and compilation was already detected
        if self.compiling:
            return self.global_var
        else:
            return self.context_var.get()

    def set(self, value):
        if is_torchdynamo_compiling():
            self.global_var = value
            self.compiling = True
            return None
        else:
            return self.context_var.set(value)

    def reset(self, token):
        if self.compiling or token is None:
            self.global_var = None
            self.compiling = False
        else:
            self.context_var.reset(token)


# Thread/context-safe global variable
_active_collector = CompileableContextVar("output_collector")


def install_output_capuring_hook(
    module: nn.Module, key: str, index: int, capture_initial_hidden_state: bool = True
) -> None:
    """Install the forward hook needed to capture the output described by `key` and `index` in `module`."""

    def append_hidden_state(collected_outputs: dict, hidden_state: torch.Tensor) -> None:
        """Append to the captured `hidden_states`, or append `None` if the requested indices do not select it."""
        hidden_states = collected_outputs["hidden_states"]
        selection = collected_outputs.get("_hidden_states_layers")
        hidden_states.append(hidden_state if selection is None or len(hidden_states) in selection else None)

    def output_capturing_hook(module, args, output):
        # Get the current thread-local collector
        collected_outputs = _active_collector.get()
        # If it's None or not a key we want to capture, simply return, the hook is inactive
        if collected_outputs is None or key not in collected_outputs.keys():
            return

        if key == "hidden_states":
            # Historically, the first hidden_states output is actually the input of layer 0 (or inputs_embeds), so the
            # hidden_states outputs have length `num_hidden_layers + 1`
            if capture_initial_hidden_state and len(collected_outputs[key]) == 0:
                append_hidden_state(collected_outputs, args[0])
            hidden_state = output if not isinstance(output, tuple) else output[index]
            if hidden_state is not None:
                append_hidden_state(collected_outputs, hidden_state)
            return

        if not isinstance(output, tuple):
            collected_outputs[key].append(output)
        elif output[index] is not None:
            collected_outputs[key].append(output[index])

    module.register_forward_hook(output_capturing_hook)


def recursively_install_hooks(
    parent_module: nn.Module, module_name: str, capture_tasks: list[tuple[str, OutputRecorder]]
) -> None:
    """
    Recursively install all output capturing hooks on all submodules of `parent_module`.
    Note that we need to use this recursive approach instead of simply iterating over all modules, because we want
    to respect the `capture_tasks` of all individual submodels (`PreTrainedModel` instances) in the graph. That is, once
    we reach a submodel in the graph, its children should use this submodel's `capture_tasks`, but other parts of the graph
    should not.
    """
    from ..modeling_utils import PreTrainedModel

    # First dispatch to children if needed
    for name, module in parent_module.named_children():
        # Keep dispatching the same `capture_tasks`
        if not isinstance(module, PreTrainedModel):
            recursively_install_hooks(module, f"{module_name}.{name}", capture_tasks)
        # New Submodel: we need to dispatch its own `capture_tasks`
        # Note that in some very rare cases a submodel may have installed hooks already while the main one does not have them - this is
        # why we need this additional check again to avoid installing twice. Since `maybe_install_capturing_hooks` is the only entry-point
        # and is under a lock, we cannot have race condition under this scenario, i.e. the submodel would have necesarily finished and set the flag
        elif not getattr(module, "_output_capturing_hooks_installed", False):
            install_all_output_capturing_hooks(module, prefix=f"{module_name}.{name}")

    # Potentially install the hook on current `parent_module`
    for key, specs in capture_tasks:
        # Check if the spec matches the target class
        match_target_class = specs.target_class is not None and isinstance(parent_module, specs.target_class)
        # This check is for multimodals where only backbone layer suffix is available
        match_class_name = specs.class_name is not None and module_name.endswith(specs.class_name)

        if match_target_class or match_class_name:
            # If the spec has a specified layer name, check it
            if specs.layer_name is not None:
                # Format the target layer name to have one dot on both sides
                target_layer_name = specs.layer_name.strip(".")
                target_layer_name = "." + target_layer_name + "."
                # Match it against the module name (with a trailing dot to match in case the target is trailing)
                matches = target_layer_name in module_name + "."
                if not matches:
                    continue

            install_output_capuring_hook(parent_module, key, specs.index, specs.capture_initial_hidden_state)


def install_all_output_capturing_hooks(model: PreTrainedModel, prefix: str | None = None) -> None:
    """
    Install the output recording hooks on all the modules in `model`. This will take care of correctly dispatching
    the `_can_record_outputs` property of each individual submodels in case of composite models.
    """
    capture_flags = _CAN_RECORD_REGISTRY.get(model)

    capture_tasks = []
    for key, layer_specs in capture_flags.items():
        if not isinstance(layer_specs, list):
            layer_specs = [layer_specs]
        for specs in layer_specs:
            if not isinstance(specs, OutputRecorder):
                index = 0 if "hidden_states" in key else 1
                class_name = None if not isinstance(specs, str) else specs
                target_class = specs if not isinstance(specs, str) else None
                specs = OutputRecorder(target_class=target_class, index=index, class_name=class_name)
            capture_tasks.append((key, specs))

    # Install the hooks
    prefix = prefix if prefix is not None else ""
    recursively_install_hooks(model, prefix, capture_tasks)
    # Mark the model as already hooked
    setattr(model, "_output_capturing_hooks_installed", True)


# We need this to make sure we don't have race conditions when installing hooks, resulting in them being installed
# several times
_hook_installation_lock = threading.Lock()


def maybe_install_capturing_hooks(model: PreTrainedModel) -> None:
    """
    Check if the model already has output capturing hooks installed, and install them if it is not already the
    case.
    Note that this is thread-safe, in case 2 (or more) threads want to install them concurrently.
    """
    # First check to avoid getting the lock at all if not needed
    if getattr(model, "_output_capturing_hooks_installed", False):
        return

    with _hook_installation_lock:
        # Second check, in case several threads entered this function concurrently and did not return on the
        # previous check
        if getattr(model, "_output_capturing_hooks_installed", False):
            return
        # This will install the hooks and mark the model as hooked
        install_all_output_capturing_hooks(model)


def selected_hidden_states(output_hidden_states: bool | int | list[int] | None) -> list[int] | None:
    """The hidden state indices `output_hidden_states` selects, or `None` if it is a flag."""
    if isinstance(output_hidden_states, bool) or output_hidden_states is None:
        return None
    if isinstance(output_hidden_states, int):
        return [output_hidden_states]
    return list(output_hidden_states)


def resolve_hidden_states_indices(
    model: PreTrainedModel, selected: list[int], num_hidden_states: int | None = None, subconfig: str | None = None
) -> set[int]:
    """
    Resolve the negative indices in `selected` using the number of hidden states `model` returns. Unless given as
    `num_hidden_states`, that is `config.num_hidden_layers` (or the recorder's `num_hidden_layers_key`), plus one if
    the initial hidden state is captured. Indices out of range are dropped, as they select nothing.
    """
    if num_hidden_states is None:
        specs = _CAN_RECORD_REGISTRY.get(model).get("hidden_states")
        num_hidden_layers_key = getattr(specs, "num_hidden_layers_key", "num_hidden_layers")
        config = getattr(model.config, subconfig) if subconfig is not None else model.config
        num_layers = getattr(config, num_hidden_layers_key, None)
        if num_layers is None:
            if any(i < 0 for i in selected):
                raise ValueError(
                    f"{model.__class__.__name__} cannot select hidden states with negative indices {selected} because "
                    f"its config does not define `{num_hidden_layers_key}`."
                )
            return set(selected)
        num_hidden_states = num_layers + int(getattr(specs, "capture_initial_hidden_state", True))
    return {i % num_hidden_states for i in selected if -num_hidden_states <= i < num_hidden_states}


def select_hidden_states(selection: str | Callable[[PreTrainedModel], int | list[int]], subconfig: str | None = None):
    """
    Decorator for methods which only use some hidden states, so that only those are captured by the `capture_outputs`
    of the submodels they forward their kwargs to. If the caller requests all hidden states, all are captured;
    if it selects some by index, those are captured along with the ones the method uses.

    Args:
        selection (`str` or `Callable`):
            The name of the argument of the decorated method holding the hidden state indices, or a function which
            returns them given the model.
    """

    def wrapped_fn(func):
        signature = inspect.signature(func)

        @wraps(func)
        def wrapper(self, *args, **kwargs):
            config = getattr(self.config, subconfig) if subconfig is not None else self.config
            requested = kwargs.get("output_hidden_states", config.output_hidden_states)
            if requested is not True:
                if isinstance(selection, str):
                    arguments = signature.bind(self, *args, **kwargs)
                    arguments.apply_defaults()
                    used = arguments.arguments[selection]
                else:
                    used = selection(self)
                # Indices the caller selects are captured too, but the ones the method uses must not be dropped
                if selected := selected_hidden_states(requested):
                    used = selected + (selected_hidden_states(used) or [])
                kwargs["output_hidden_states"] = used

            output = func(self, *args, **kwargs)

            if not requested:
                filtered_output_data = {k: v for k, v in output.items() if k != "hidden_states"}
                output = type(output)(**filtered_output_data)
            elif (selected := selected_hidden_states(requested)) is not None:
                # Only return the selected hidden states, as `capture_outputs` would. Unlike there, all of them already exist
                selected = resolve_hidden_states_indices(self, selected, subconfig=subconfig)
                output["hidden_states"] = [h if i in selected else None for i, h in enumerate(output["hidden_states"])]

            return output

        return wrapper

    return wrapped_fn


def capture_outputs(func=None, *, tie_last_hidden_states=True):
    """
    Decorator to intercept specific layer outputs through hooks. The hooks are installed only once and lazily,
    the first time output capture is requested with the `output_xxx` kwargs/config.
    The implementation is fully context/thread safe, except when using `torch.compile`, as dynamo is unable to trace
    through `ContextVar` methods.

    Args:
        tie_last_hidden_states (`bool`, *optional*, defaults to `True`):
            Whether to overwrite `out.hidden_states[-1]` with `out.last_hidden_state`. This can be disabled when the hidden
            state before the final normalization or mixing operation is needed (e.g. CLIP, SigLIP or HC-based MTP).
            This default can be overridden by `config.tie_last_hidden_states` or a forward kwarg of the same name, with
            the forward kwarg taking precedence.
    """

    def wrapped_fn(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            # Pop it so that internal modules always return a dict even if False is requested
            return_dict = kwargs.pop("return_dict", getattr(self.config, "return_dict", True))
            tie_last = kwargs.pop("tie_last_hidden_states", None)

            capturable_flags = _CAN_RECORD_REGISTRY.get(self)
            recordable_keys = {
                f"output_{k}": kwargs.get(f"output_{k}", getattr(self.config, f"output_{k}", False))
                for k in capturable_flags
            }
            # For BC as cross-attentions used to be captured with `output_attentions`
            if "cross_attentions" in capturable_flags:
                recordable_keys["output_cross_attentions"] = kwargs.get(
                    "output_attentions", getattr(self.config, "output_attentions", False)
                )
            # The sam model variants need this annoying exception as well...
            if "mask_decoder_attentions" in capturable_flags:
                recordable_keys["output_mask_decoder_attentions"] = kwargs.get(
                    "output_attentions", getattr(self.config, "output_attentions", False)
                )

            collected_outputs = {k.replace("output_", ""): [] for k, v in recordable_keys.items() if v}
            # `output_hidden_states` may select hidden states by index (or indices), in which case only those are kept. The
            # indices are the ones that would select them from all the hidden states, so they may be negative
            selected = selected_hidden_states(recordable_keys.get("output_hidden_states"))
            if selected is not None:
                collected_outputs["_hidden_states_layers"] = resolve_hidden_states_indices(self, selected)
            # Make sure hooks are installed if we need to collect outputs
            if len(collected_outputs) > 0:
                maybe_install_capturing_hooks(self)
            # Let's activate the output collector hooks if needed!
            output_token = _active_collector.set(collected_outputs)

            # Run the forward
            try:
                outputs = func(self, *args, **kwargs)
            # Reset the states
            finally:
                _active_collector.reset(output_token)

            collected_outputs.pop("_hidden_states_layers", None)
            # Inject collected outputs into model output (return everything as tuples for BC)
            for key in collected_outputs:
                if key == "hidden_states":
                    if tie_last is None:
                        tie_last = getattr(self.config, "tie_last_hidden_states", None)
                    tie_last = tie_last_hidden_states if tie_last is None else tie_last
                    if not tie_last or not collected_outputs[key] or collected_outputs[key][-1] is None:
                        pass
                    elif hasattr(outputs, "vision_hidden_states"):
                        collected_outputs[key] = collected_outputs[key][:-1]
                        collected_outputs[key].append(outputs.vision_hidden_states)
                    elif hasattr(outputs, "last_hidden_state"):
                        collected_outputs[key] = collected_outputs[key][:-1]
                        collected_outputs[key].append(outputs.last_hidden_state)

                outputs[key] = tuple(collected_outputs[key])

            if return_dict is False:
                outputs = outputs.to_tuple()

            return outputs

        return wrapper

    if func is not None:
        return wrapped_fn(func)
    return wrapped_fn
