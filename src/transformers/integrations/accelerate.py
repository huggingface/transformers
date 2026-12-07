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
"""
Some of the functions here are derived from the `accelerate` library, with some tweaks for better performances
and simplicity/ease of use.
"""

from __future__ import annotations

import copy
import functools
import inspect
import os
import re
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING

from safetensors import safe_open
from safetensors.torch import save_file

from ..distributed.fsdp import is_fsdp_enabled
from ..utils import (
    is_accelerate_available,
    is_torch_available,
    is_torch_xpu_available,
    logging,
)
from ..utils.quantization_config import QuantizationMethod
from .deepspeed import is_deepspeed_zero3_enabled


if is_torch_available():
    import torch
    import torch.nn as nn

if is_accelerate_available():
    from accelerate import dispatch_model
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    from accelerate.utils import get_max_memory as accelerate_max_memory
    from accelerate.utils.modeling import clean_device_map, get_max_layer_size

if TYPE_CHECKING:
    from ..modeling_utils import PreTrainedModel
    from ..quantizers import HfQuantizer


logger = logging.get_logger(__name__)


def get_module_size_with_ties(
    tied_params,
    module_size,
    module_sizes,
    modules_to_treat,
) -> tuple[int, list[str], list[nn.Module]]:
    """
    Calculate the total size of a module, including its tied parameters.

    Args:
        tied_params (`List[str]`): The list of tied parameters.
        module_size (`int`): The size of the module without tied parameters.
        module_sizes (`Dict[str, int]`): A dictionary mapping each layer name to its size.
        modules_to_treat (`List[Tuple[str, nn.Module]]`): The list of named modules to treat.

    Returns:
        `Tuple[int, List[str], List[nn.Module]]`: The total size of the module, the names of the tied modules, and the
        tied modules.
    """
    if len(tied_params) < 1:
        return module_size, [], []
    tied_module_names = []
    tied_modules = []

    module_size_with_ties = module_size
    for tied_param in tied_params:
        tied_module_index = [i for i, (n, _) in enumerate(modules_to_treat) if tied_param.startswith(n + ".")][0]
        tied_module_name = modules_to_treat[tied_module_index][0]
        if tied_module_name not in tied_module_names:
            tied_module_names.append(tied_module_name)
            tied_modules.append(modules_to_treat[tied_module_index][1])
            module_size_with_ties += module_sizes[tied_module_name]

    return module_size_with_ties, tied_module_names, tied_modules


def check_and_set_device_map(device_map: torch.device | int | str | dict | None) -> dict | str | None:
    from ..modeling_utils import get_torch_context_manager_or_global_device

    # Potentially detect context manager or global device, and use it (only if no device_map was provided)
    if device_map is None and not is_deepspeed_zero3_enabled():
        device_in_context = get_torch_context_manager_or_global_device()
        if device_in_context == torch.device("meta"):
            raise RuntimeError(
                "You are using `from_pretrained` with a meta device context manager or `torch.set_default_device('meta')`.\n"
                "This is an anti-pattern as `from_pretrained` wants to load existing weights.\nIf you want to initialize an "
                "empty model on the meta device, use the context manager or global device with `from_config`, or `ModelClass(config)`"
            )
        device_map = device_in_context

    # change device_map into a map if we passed an int, a str or a torch.device
    if isinstance(device_map, torch.device):
        device_map = {"": device_map}
    elif isinstance(device_map, str) and device_map not in ["auto", "balanced", "balanced_low_0", "sequential"]:
        try:
            if device_map == "cuda":
                # setting to the local rank
                local_rank = int(os.environ.get("LOCAL_RANK", 0))
                device_map = f"cuda:{local_rank}"
            device_map = {"": torch.device(device_map)}
        except RuntimeError:
            raise ValueError(
                "When passing device_map as a string, the value needs to be a device name (e.g. cpu, cuda:0) or "
                f"'auto', 'balanced', 'balanced_low_0', 'sequential' but found {device_map}."
            )
    elif isinstance(device_map, int):
        if device_map < 0:
            raise ValueError(
                "You can't pass device_map as a negative int. If you want to put the model on the cpu, pass device_map = 'cpu' "
            )
        else:
            device_map = {"": device_map}

    if device_map is not None:
        if is_deepspeed_zero3_enabled():
            raise ValueError("DeepSpeed Zero-3 is not compatible with passing a `device_map`.")
        if not is_accelerate_available():
            raise ValueError(
                "Using a `device_map`, `tp_plan`, `torch.device` context manager or setting `torch.set_default_device(device)` "
                "requires `accelerate`. You can install it with `pip install accelerate`"
            )
    return device_map


def compute_module_sizes(
    model: PreTrainedModel,
    hf_quantizer: HfQuantizer | None = None,
    buffers_only: bool = False,
    only_modules: bool = True,
) -> tuple[dict[str, int], dict[str, int]]:
    """
    Compute the size of each submodule of a given model (in bytes).
    Returns a tuple of 2 dicts, the first one containing a mapping of all the modules and the corresponding size
    in bytes, and the 2nd one containing a mapping from all leaf modules (modules containing parameters, the end of
    the model graph) and the corresponding sizes.
    If `only_modules` is set to False, the first mapping will not only contain the size of all modules, but also
    the size of all parameters and buffers.
    """
    all_module_sizes = defaultdict(int)
    leaves_module_sizes = defaultdict(int)

    if buffers_only:
        iterator = model.named_buffers()
    else:
        # We need parameters + buffers here, as state_dict does not count non-persistent buffers which are taking space
        def all_tensors():
            yield from model.named_parameters()
            yield from model.named_buffers()

        iterator = all_tensors()

    tied_keys = getattr(model, "all_tied_weights_keys", {}).keys()
    for name, param in iterator:
        # Do not count tied keys (the model is usually not tied yet here, so they will appear in the iterator)
        # If the model is already tied, then they simply do not appear in the iterator anyway (remove_duplicates=True by default)
        if name in tied_keys:
            continue
        if hf_quantizer is not None:
            dtype_size = hf_quantizer.param_element_size(model, name, param)
        else:
            dtype_size = param.element_size()
        size = param.numel() * dtype_size
        name_parts = name.split(".")
        for idx in range(len(name_parts)):
            all_module_sizes[".".join(name_parts[:idx])] += size
        if "." in name:
            leaves_module_sizes[name.rsplit(".", 1)[0]] += size
        # If we want to also have the full leaves in `all_module_sizes`
        if not only_modules:
            all_module_sizes[name] += size

    return all_module_sizes, leaves_module_sizes


def compute_module_total_buffer_size(model: nn.Module, hf_quantizer: HfQuantizer | None = None):
    """
    Compute the total size of buffers in each submodule of a given model.
    """
    module_sizes, _ = compute_module_sizes(model, hf_quantizer, buffers_only=True)
    return module_sizes.get("", 0)


def get_max_memory(max_memory: dict[int | str, int | str] | None = None):
    """
    Get the maximum memory available if nothing is passed, converts string to int otherwise.
    Note: we need to overwrite this as accelerate does not take into account torch allocated but unused device memory...
    """
    # Get the max memory (it only uses free gpu memory, not torch allocated but free memory...)
    final_max_memory = accelerate_max_memory(max_memory)

    # Adjust for allocated but free memory
    for device_name in final_max_memory:
        if isinstance(device_name, int):  # it's a GPU device
            try:
                # Only cuda and xpu use caching memory allocator
                if is_torch_xpu_available():
                    unused_memory = torch.xpu.memory_reserved(device_name) - torch.xpu.memory_allocated(device_name)
                elif torch.cuda.is_available():
                    unused_memory = torch.cuda.memory_reserved(device_name) - torch.cuda.memory_allocated(device_name)
                else:
                    unused_memory = 0
            except Exception:
                unused_memory = 0
            # Add the pre-allocated but unused device memory
            final_max_memory[device_name] += unused_memory
        # Still respect the `max_memory` passed by the user if any
        if max_memory is not None and device_name in max_memory:
            final_max_memory[device_name] = min(max_memory[device_name], final_max_memory[device_name])

    # If the user does not provide `max_memory`, accelerate sets the WHOLE cpu available memory as available.
    # This is unwanted, as we don't want to set extremely tight bound and pressure for cpu if we are memory-constrained,
    # especially if the model uses WeightConverter (because there will be some uncontrollable cpu memory spikes during
    # the conversions before we resave the weights). In those cases, it's better to offload to disk a bit more
    # if we were in-between, as otherwise we blow-up cpu memory
    if max_memory is None and "cpu" in final_max_memory:
        final_max_memory["cpu"] *= 0.90

    return final_max_memory


def get_balanced_memory(
    model: PreTrainedModel,
    max_memory: dict[int | str, int | str] | None = None,
    no_split_module_classes: set[str] | None = None,
    hf_quantizer: HfQuantizer | None = None,
    low_zero: bool = False,
):
    """
    Compute a `max_memory` dictionary for [`infer_auto_device_map`] that will balance the use of each available GPU.

    <Tip>

    All computation is done analyzing sizes and dtypes of the model parameters. As a result, the model can be on the
    meta device (as it would if initialized within the `init_empty_weights` context manager).

    </Tip>

    Args:
        model (`PreTrainedModel`):
            The model to analyze.
        max_memory (`Dict`, *optional*):
            A dictionary device identifier to maximum memory. Will default to the maximum memory available if unset.
            Example: `max_memory={0: "1GB"}`.
        no_split_module_classes (`set[str]`, *optional*):
            A set of layer class names that should never be split across device (for instance any layer that has a
            residual connection).
        hf_quantizer (`HfQuantizer`, *optional*):
            A quantizer for the model.
        low_zero (`bool`, *optional*):
            Minimizes the number of weights on GPU 0, which is convenient when it's used for other operations (like the
            Transformers generate function).
    """
    # Get default / clean up max_memory
    user_not_set_max_memory = max_memory is None
    max_memory = get_max_memory(max_memory)
    # Check the number of accelerators available
    accelerator_max_memory = copy.deepcopy(max_memory)
    _, _ = accelerator_max_memory.pop("cpu", None), accelerator_max_memory.pop("disk", None)
    num_devices = len([d for d in accelerator_max_memory if accelerator_max_memory[d] > 0])

    if num_devices == 0:
        return max_memory

    if num_devices == 1:
        # We cannot do low_zero on just one GPU, but we will still reserve some memory for the buffer
        low_zero = False
        # If user just asked us to handle memory usage, we should avoid OOM
        if user_not_set_max_memory:
            for key in max_memory.keys():
                if isinstance(key, int):
                    max_memory[key] *= 0.9  # 90% is a good compromise
                    logger.info(
                        f"We will use 90% of the memory on device {key} for storing the model, and 10% for the buffer to avoid OOM. "
                        "You can set `max_memory` in to a higher value to use more memory (at your own risk)."
                    )
                    break  # only one device

    module_sizes, leave_modules_sizes = compute_module_sizes(model, hf_quantizer)
    per_gpu = module_sizes[""] // (num_devices - 1 if low_zero else num_devices)

    # We can't just set the memory to model_size // num_devices as it will end being too small: each GPU will get
    # slightly less layers and some layers will end up offload at the end. So this function computes a buffer size to
    # add which is the biggest of:
    # - the size of the biggest no split block (if applicable)
    # - the biggest leaf param (e.g. usually the embedding is a huge param compared to others)
    if no_split_module_classes is None:
        no_split_module_classes = []
    elif not isinstance(no_split_module_classes, (list, tuple, set)):
        no_split_module_classes = [no_split_module_classes]

    # Identify the size of the biggest no_split_block modules. Note that a single _no_split_module class, i.e. XXXDecoderLayer,
    # may have different sizes depending on the layer idx, even if it's the same class (e.g. if we have either mlp or moe inside
    # the DecoderLayer depending on the layer idx). For this reason, we have to find ALL layers matching the _no_split_module class
    # and take the max, not just the first layer matching the class (as it may be smaller than future layers)
    biggest_no_split_module = 0
    if len(no_split_module_classes) > 0:
        all_no_split_modules = {k for k, v in model.named_modules() if v.__class__.__name__ in no_split_module_classes}
        biggest_no_split_module = max(module_sizes[k] for k in all_no_split_modules)

    biggest_leaf = max(leave_modules_sizes.values(), default=0)
    buffer = int(1.25 * max(biggest_no_split_module, biggest_leaf))
    per_gpu += buffer

    # Sorted list of GPUs id (we may have some gpu ids not included in the our max_memory list - let's ignore them)
    gpus_idx_list = sorted(
        device_id for device_id, device_mem in max_memory.items() if isinstance(device_id, int) and device_mem > 0
    )
    # The last device is left with max_memory just in case the buffer is not enough.
    for idx in gpus_idx_list[:-1]:
        max_memory[idx] = min(max_memory[0] if low_zero and idx == 0 else per_gpu, max_memory[idx])

    if low_zero:
        min_zero = max(0, module_sizes[""] - sum(max_memory[i] for i in range(1, num_devices)))
        max_memory[0] = min(min_zero, max_memory[0])

    return max_memory


def _get_device_map(
    model: PreTrainedModel,
    device_map: dict | str | None,
    max_memory: dict | None,
    hf_quantizer: HfQuantizer | None,
) -> dict:
    """Compute the final `device_map` to use if we passed a value in ['auto', 'balanced', 'balanced_low_0', 'sequential'].
    Otherwise, we check for any device inconsistencies in the device_map.
    """
    if isinstance(device_map, str):
        no_split_modules = model._no_split_modules
        no_placement_params = getattr(model, "_no_placement_params", None)

        if device_map != "sequential":
            inferred_max_memory = get_balanced_memory(
                model,
                max_memory=max_memory,
                no_split_module_classes=no_split_modules,
                hf_quantizer=hf_quantizer,
                low_zero=(device_map == "balanced_low_0"),
            )
        else:
            inferred_max_memory = get_max_memory(max_memory)

        if hf_quantizer is not None:
            inferred_max_memory = hf_quantizer.adjust_max_memory(inferred_max_memory)

        device_map = infer_auto_device_map(
            model,
            max_memory=inferred_max_memory,
            no_split_module_classes=no_split_modules,
            hf_quantizer=hf_quantizer,
            no_placement_params=no_placement_params,
        )

        if hf_quantizer is not None:
            hf_quantizer.validate_environment(device_map=device_map)

    return device_map


@contextmanager
def skip_device_map_check():
    """
    Context manager to skip the `check_device_map` util in case we use `no_placement_params` which deliberately skips
    some parameters from the device_map.
    """
    import accelerate.big_modeling

    def empty_func(*args, **kwargs):
        pass

    try:
        original_func = accelerate.big_modeling.check_device_map
        accelerate.big_modeling.check_device_map = empty_func
        yield
    finally:
        # Set back the original
        accelerate.big_modeling.check_device_map = original_func


def _find_escaped_no_split_modules(model: nn.Module, device_map: dict | None) -> dict[str, int | str | torch.device]:
    if (
        not getattr(model, "_no_placement_params", None)
        or not (no_split := getattr(model, "_no_split_modules", None))
        or not isinstance(device_map, dict)
        or "" in device_map
    ):
        return {}
    no_split_set = set(no_split)
    escaped: dict[str, int | str | torch.device] = {}
    for mod_name, mod in model.named_modules():
        if not mod_name or mod.__class__.__name__ not in no_split_set:
            continue
        parts = mod_name.split(".")
        if any(".".join(parts[:i]) in device_map for i in range(1, len(parts) + 1)):
            continue
        child_devs = {dev for k, dev in device_map.items() if k.startswith(f"{mod_name}.")}
        if len(child_devs) == 1:
            escaped[mod_name] = next(iter(child_devs))
    return escaped


def accelerate_dispatch(model, hf_quantizer, device_map, offload_folder, offload_index, offload_buffers):
    device_map_kwargs = {
        "device_map": device_map,
        "offload_dir": offload_folder,
        "offload_index": offload_index,
        "offload_buffers": offload_buffers,
    }
    dispatch_params = inspect.signature(dispatch_model).parameters
    if "skip_keys" in dispatch_params:
        device_map_kwargs["skip_keys"] = model._skip_keys_device_placement
    escaped_no_split_modules = _find_escaped_no_split_modules(model, device_map)
    # Force hooks on single-GPU maps when HQQ is used or when `_no_placement_params` omitted CPU-resident tensors
    # (otherwise `dispatch_model` falls back to `model.to(device)` and moves omitted huge tables onto GPU 0).
    if "force_hooks" in dispatch_params and (
        bool(escaped_no_split_modules)
        or (hf_quantizer is not None and hf_quantizer.quantization_config.quant_method == QuantizationMethod.HQQ)
    ):
        device_map_kwargs["force_hooks"] = True
    if (
        hf_quantizer is not None
        and hf_quantizer.quantization_config.quant_method == QuantizationMethod.FBGEMM_FP8
        and isinstance(device_map, dict)
        and ("cpu" in device_map.values() or "disk" in device_map.values())
    ):
        device_map_kwargs["offload_buffers"] = True

    if not is_fsdp_enabled() and not is_deepspeed_zero3_enabled():
        context_manager = (
            skip_device_map_check() if getattr(model, "_no_placement_params", None) is not None else nullcontext()
        )
        with context_manager:
            dispatch_model(model, **device_map_kwargs)
        if escaped_no_split_modules:

            class _InputOnlyAlignDevicesHook(AlignDevicesHook):
                def init_hook(self, mod):
                    return mod

            for mod_name, target_dev in escaped_no_split_modules.items():
                mod = model.get_submodule(mod_name)
                if target_dev not in ("cpu", "disk") and not hasattr(mod, "_hf_hook"):
                    hook = _InputOnlyAlignDevicesHook(
                        execution_device=target_dev, skip_keys=model._skip_keys_device_placement
                    )
                    add_hook_to_module(mod, hook)


def expand_device_map(device_map: dict | None, param_names: list[str]):
    """
    Expand a device map to return the correspondence parameter name to device.
    """
    if device_map is None:
        return dict.fromkeys(param_names, "cpu")

    # Here, we first sort by number of submodules, then length of the full string, to make sure to match correctly
    device_map_regex = re.compile(
        "|".join(rf"({k})" for k in sorted(device_map.keys(), key=lambda x: (x.count("."), len(x)), reverse=True))
    )
    new_device_map = {}
    for param in param_names:
        device_match = device_map_regex.match(param)
        new_device_map[param] = device_map[device_match.group()] if device_match else device_map.get("", "cpu")

    return new_device_map


def get_device(device_map: dict | None, param_name: str, valid_torch_device: bool = False) -> torch.device | str | int:
    """Return the device on which `param_name` should be according to the `device_map`. If `valid_torch_device` is `True`,
    then if the device is `"disk"`, `"cpu"` will be returned instead."""
    device = expand_device_map(device_map, [param_name])[param_name]
    if valid_torch_device and device == "disk":
        return "cpu"
    return device


def accelerate_disk_offload(
    model: PreTrainedModel,
    disk_offload_folder: str | None,
    checkpoint_files: list[str] | None,
    device_map: dict,
    sharded_metadata: dict | None,
    weight_mapping=None,
):
    """
    Prepare the `disk_offload_index` that will be used for reading offloaded parameters. If reading from a safetensors
    file, parameters which do not need any special WeightConverter operation during loading (i.e. they are used as-is, or only
    renamed) will be mapped to where they already reside on disk. Otherwise, the parameters will be resaved inside
    `disk_offload_folder` during loading.
    """
    from ..core_model_loading import WeightRenaming, rename_source_key

    if disk_offload_folder is not None:
        os.makedirs(disk_offload_folder, exist_ok=True)
    is_offloaded_safetensors = checkpoint_files is not None and checkpoint_files[0].endswith(".safetensors")

    renamings = []
    if weight_mapping is not None:
        renamings = [entry for entry in weight_mapping if isinstance(entry, WeightRenaming)]
    # In this case, the offload index is simply the existing safetensors (except if using custom weight loading
    # Operation, e.g. the MoE models, where we need to resave the weights that were changed at loading time)
    if is_offloaded_safetensors:
        meta_state_dict = model.state_dict()
        param_device_map = expand_device_map(device_map, meta_state_dict.keys())
        if sharded_metadata is None:
            weight_map = dict.fromkeys(safe_open(checkpoint_files[0], framework="pt").keys(), checkpoint_files[0])
        else:
            folder = os.path.sep.join(checkpoint_files[0].split(os.path.sep)[:-1])
            weight_map = {k: os.path.join(folder, v) for k, v in sharded_metadata["weight_map"].items()}

        # Update the weight names according to the `weight_mapping`
        weight_renaming_map = {
            rename_source_key(
                k, renamings, [], base_model_prefix=model.base_model_prefix, meta_state_dict=meta_state_dict
            )[0]: k
            for k in weight_map
        }

        # Prepare the index using existing safetensors files
        disk_offload_index = {
            target_name: {
                "safetensors_file": weight_map[source_name],
                "weight_name": source_name,
                "dtype": str(meta_state_dict[target_name].dtype).removeprefix("torch."),
            }
            for target_name, source_name in weight_renaming_map.items()
            # Need to check if it's in the mapping in case of unexpected keys that would result in KeyError (we skip them)
            if target_name in param_device_map and param_device_map[target_name] == "disk"
        }

        # Tie weights which are both disk offloaded
        all_tied_weights_keys = getattr(model, "all_tied_weights_keys", {})
        for target_param_name, source_param_name in all_tied_weights_keys.items():
            if source_param_name in disk_offload_index and target_param_name not in disk_offload_index:
                disk_offload_index[target_param_name] = disk_offload_index[source_param_name]

    # In this case we will resave every offloaded weight
    else:
        disk_offload_index = {}

    return disk_offload_index


def offload_weight(weight: torch.Tensor, weight_name: str, offload_folder: str | None, offload_index: dict) -> dict:
    """Write `weight` to disk inside `offload_folder`, and update `offload_index` accordingly. Everything is
    saved in `safetensors` format."""

    if offload_folder is None:
        raise ValueError(
            "The current `device_map` had weights offloaded to the disk, which needed to be re-saved. This is either "
            "because the weights are not in `safetensors` format, or because the model uses an internal weight format "
            "different than the one saved (i.e. most MoE models). Please provide an `offload_folder` for them in "
            "`from_pretrained`."
        )
    # Write the weight to disk
    safetensor_file = os.path.join(offload_folder, f"{weight_name}.safetensors")
    save_file({weight_name: weight}, safetensor_file)
    # Update the offloading index
    str_dtype = str(weight.dtype).replace("torch.", "")
    offload_index[weight_name] = {"safetensors_file": safetensor_file, "weight_name": weight_name, "dtype": str_dtype}
    return offload_index


def load_offloaded_parameter(model: PreTrainedModel, param_name: str) -> torch.Tensor:
    """Load `param_name` from disk, if it was offloaded due to the device_map, and thus lives as a meta parameter
    inside `model`.
    This is needed when resaving a model, when some parameters were offloaded (we need to load them from disk, to
    then resave them to disk in the correct shard...)."""
    # Start from the most inner module, and try to find the hook that was used for offloading the param
    module_parts = param_name.split(".")
    modules_to_check = [".".join(module_parts[:-idx]) for idx in range(1, len(module_parts))] + [""]
    for parent_name in modules_to_check:
        parent = model.get_submodule(parent_name)
        if hasattr(parent, "_hf_hook"):
            weights_map = parent._hf_hook.weights_map
            truncated_param_name = param_name.replace(f"{parent_name}." if parent_name != "" else parent_name, "")
            break
    # If we did not break the loop, something is wrong
    else:
        raise ValueError(
            f"{param_name} is on the meta device because it was offloaded, but we could not find "
            "the corresponding hook for it"
        )

    # This call loads it from disk
    tensor = weights_map[truncated_param_name]
    return tensor


def _init_infer_auto_device_map(
    model: nn.Module,
    max_memory: dict[int | str, int | str] | None = None,
    no_split_module_classes: set[str] | None = None,
    tied_parameters: list[list[str]] | None = None,
    hf_quantizer: HfQuantizer | None = None,
) -> tuple[
    list[int | str],
    dict[int | str, int | str],
    list[int | str],
    list[int],
    dict[str, int],
    list[list[str]],
    list[str],
    list[tuple[str, nn.Module]],
]:
    """
    Initialize variables required for computing the device map for model allocation.
    """
    max_memory = get_max_memory(max_memory)
    if no_split_module_classes is None:
        no_split_module_classes = []
    elif not isinstance(no_split_module_classes, (list, tuple, set)):
        no_split_module_classes = [no_split_module_classes]

    devices = list(max_memory.keys())
    if "disk" not in devices:
        devices.append("disk")
    gpus = [device for device in devices if device not in ["cpu", "disk"]]

    # Devices that need to keep space for a potential offloaded layer.
    if "mps" in gpus:
        main_devices = ["mps"]
    elif len(gpus) > 0:
        main_devices = [gpus[0], "cpu"]
    else:
        main_devices = ["cpu"]

    module_sizes, _ = compute_module_sizes(model, hf_quantizer, only_modules=False)

    if tied_parameters is None:
        if len(model.all_tied_weights_keys) > 0:
            # create a list of list of tied params based on unique tied groups
            groups = set(model.all_tied_weights_keys.values())
            tied_parameters = [
                sorted([k for k, v in model.all_tied_weights_keys.items() if v == target] + [target])
                for target in groups
            ]
        else:
            tied_parameters = [[]]

    # Direct submodules and parameters
    modules_to_treat = (
        list(model.named_parameters(recurse=False))
        + list(model.named_children())
        + list(model.named_buffers(recurse=False))
    )

    return (
        devices,
        max_memory,
        main_devices,
        gpus,
        module_sizes,
        tied_parameters,
        no_split_module_classes,
        modules_to_treat,
    )


def _compute_no_placement_module_sizes(
    model: nn.Module,
    module_sizes: dict[str, int],
    no_split_module_classes: list[str] | set[str] | tuple[str, ...],
    no_placement_params: set[str] | list[str] | None,
) -> tuple[dict[str, int], dict[str, int]]:
    if not no_placement_params or not no_split_module_classes:
        return module_sizes, {}

    no_placement_set, no_split_set = set(no_placement_params), set(no_split_module_classes)
    max_layer_module_sizes = defaultdict(int, module_sizes)
    excluded_module_sizes: dict[str, int] = {}

    for mod_name, mod in model.named_modules():
        if mod.__class__.__name__ not in no_split_set:
            continue
        excluded = sum(
            module_sizes.get(f"{mod_name}.{n}" if mod_name else n, 0)
            for n, _ in (*mod.named_parameters(), *mod.named_buffers())
            if n in no_placement_set
        )
        if excluded > 0:
            excluded_module_sizes[mod_name] = excluded
            parts = mod_name.split(".") if mod_name else []
            for idx in range(len(parts) + 1):
                prefix = ".".join(parts[:idx])
                if prefix in max_layer_module_sizes:
                    max_layer_module_sizes[prefix] = max(0, max_layer_module_sizes[prefix] - excluded)

    return max_layer_module_sizes, excluded_module_sizes


def infer_auto_device_map(
    model: nn.Module,
    max_memory: dict[int | str, int | str] | None = None,
    no_split_module_classes: set[str] | None = None,
    verbose: bool = False,
    clean_result: bool = True,
    offload_buffers: bool = False,
    tied_parameters: list[list[str]] | None = None,
    hf_quantizer: HfQuantizer | None = None,
    no_placement_params: set[str] | None = None,
):
    """
    Compute a device map for a given model giving priority to GPUs, then offload on CPU and finally offload to disk,
    such that:
    - we don't exceed the memory available of any of the GPU.
    - if offload to the CPU is needed, there is always room left on GPU 0 to put back the layer offloaded on CPU that
      has the largest size.
    - if offload to the CPU is needed,we don't exceed the RAM available on the CPU.
    - if offload to the disk is needed, there is always room left on the CPU to put back the layer offloaded on disk
      that has the largest size.

    <Tip>

    All computation is done analyzing sizes and dtypes of the model parameters. As a result, the model can be on the
    meta device (as it would if initialized within the `init_empty_weights` context manager).

    </Tip>

    Args:
        model (`torch.nn.Module`):
            The model to analyze.
        max_memory (`Dict`, *optional*):
            A dictionary device identifier to maximum memory. Will default to the maximum memory available if unset.
            Example: `max_memory={0: "1GB"}`.
        no_split_module_classes (`set[str]`, *optional*):
            A set of layer class names that should never be split across device (for instance any layer that has a
            residual connection).
        verbose (`bool`, *optional*, defaults to `False`):
            Whether or not to provide debugging statements as the function builds the device_map.
        clean_result (`bool`, *optional*, defaults to `True`):
            Clean the resulting device_map by grouping all submodules that go on the same device together.
        offload_buffers (`bool`, *optional*, defaults to `False`):
            In the layers that are offloaded on the CPU or the hard drive, whether or not to offload the buffers as
            well as the parameters.
    """

    # Initialize the variables
    (
        devices,
        max_memory,
        main_devices,
        gpus,
        module_sizes,
        tied_parameters,
        no_split_module_classes,
        modules_to_treat,
    ) = _init_infer_auto_device_map(model, max_memory, no_split_module_classes, tied_parameters, hf_quantizer)

    device_map = OrderedDict()
    current_device = 0
    device_memory_used = dict.fromkeys(devices, 0)
    device_buffer_sizes = {}
    device_minimum_assignment_memory = {}
    escaped_any = False

    max_layer_module_sizes, excluded_module_sizes = _compute_no_placement_module_sizes(
        model, module_sizes, no_split_module_classes, no_placement_params
    )

    # Initialize maximum largest layer, to know which space to keep in memory
    max_layer_size, max_layer_names = get_max_layer_size(
        modules_to_treat, max_layer_module_sizes, no_split_module_classes
    )

    # Ready ? This is going to be a bit messy.
    while len(modules_to_treat) > 0:
        name, module = modules_to_treat.pop(0)
        if verbose:
            print(f"\nTreating module {name}.")
        # Max size in the remaining layers may have changed since we took one, so we maybe update it.
        max_layer_names = [n for n in max_layer_names if n != name and not n.startswith(name + ".")]
        if len(max_layer_names) == 0:
            max_layer_size, max_layer_names = get_max_layer_size(
                [(n, m) for n, m in modules_to_treat if isinstance(m, torch.nn.Module)],
                max_layer_module_sizes,
                no_split_module_classes,
            )
        # Assess size needed
        module_size = module_sizes[name]

        # We keep relevant tied parameters only: one of the tied parameters in the group is inside the current module
        # and the other is not.
        # Note: If we are currently processing the name `compute.weight`, an other parameter named
        # e.g. `compute.weight_submodule.parameter`
        # needs to be considered outside the current module, hence the check with additional dots.
        tied_param_groups = [
            tied_group
            for tied_group in tied_parameters
            if any(name + "." in k + "." for k in tied_group) and not all(name + "." in k + "." for k in tied_group)
        ]

        if verbose and len(tied_param_groups) > 0:
            print(f"  Found the relevant tied param groups {tied_param_groups}")

        # Then we keep track of all the parameters that are tied to the current module, but not in the current module
        tied_params = sum(
            ([p for p in tied_group if name + "." not in p + "."] for tied_group in tied_param_groups), []
        )

        if verbose and len(tied_params) > 0:
            print(f"  So those parameters need to be taken into account {tied_params}")

        device = devices[current_device]
        current_max_size = max_memory[device] if device != "disk" else None
        current_memory_reserved = 0
        # Reduce max size available by the largest layer.
        if devices[current_device] in main_devices:
            current_max_size = current_max_size - max_layer_size
            current_memory_reserved = max_layer_size

        module_size_with_ties, tied_module_names, tied_modules = get_module_size_with_ties(
            tied_params, module_size, module_sizes, modules_to_treat
        )

        # Keep `_no_placement_params` on accelerators only when remaining accelerator capacity can fit both the
        # remaining compute backbone and `_no_placement_params`; otherwise escape them so compute layers stay on GPUs.
        module_excluded_size = module_sizes[name] - max_layer_module_sizes[name]
        remaining_compute_size = 0
        next_gpus_budget = 0
        can_keep_no_placement_on_current_gpu = True
        if module_excluded_size > 0 and device in gpus and current_max_size is not None:
            remaining_compute_size = max_layer_module_sizes[name] + sum(
                max_layer_module_sizes[n] for n, _ in modules_to_treat
            )
            next_gpus_budget = sum(
                max(0, max_memory[d] - device_memory_used[d]) for d in devices[current_device + 1 :] if d in gpus
            )
            remaining_gpu_budget = max(0, current_max_size - device_memory_used[device]) + next_gpus_budget
            can_keep_no_placement_on_current_gpu = (
                remaining_compute_size + module_excluded_size <= remaining_gpu_budget
            )

        # The module and its tied modules fit on the current device.
        if can_keep_no_placement_on_current_gpu and (
            current_max_size is None or device_memory_used[device] + module_size_with_ties <= current_max_size
        ):
            if verbose:
                output = f"Putting {name}"

                if tied_module_names:
                    output += f" and {tied_module_names}"
                else:
                    output += f" (size={module_size})"

                if current_max_size is not None:
                    output += f" (available={current_max_size - device_memory_used[device]})"

                output += f" on {device}."
                print(output)

            device_memory_used[device] += module_size_with_ties

            # Assign the primary module to the device.
            device_map[name] = device

            # Assign tied modules if any.
            for tied_module_name in tied_module_names:
                if tied_module_name in [m[0] for m in modules_to_treat]:
                    # Find the index of the tied module in the list
                    tied_module_index = next(i for i, (n, _) in enumerate(modules_to_treat) if n == tied_module_name)
                    # Remove the tied module from the list to prevent reprocessing
                    modules_to_treat.pop(tied_module_index)

                # Assign the tied module to the device
                device_map[tied_module_name] = device

            # Buffer Handling
            if not offload_buffers and isinstance(module, nn.Module):
                # Compute the total buffer size for the module
                current_buffer_size = compute_module_total_buffer_size(module, hf_quantizer)
                # Update the buffer size on the device
                device_buffer_sizes[device] = device_buffer_sizes.get(device, 0) + current_buffer_size

            continue

        # The current module without tied submodules fits, so we try to split further
        if (
            can_keep_no_placement_on_current_gpu
            and len(tied_params) > 0
            and device_memory_used[device] + module_size <= current_max_size
        ):
            # can we split one of the tied modules to make it smaller or do we need to go on the next device?
            if verbose:
                print(
                    f"Not enough space on {devices[current_device]} to put {name} and {tied_module_names} (space "
                    f"available {current_max_size - device_memory_used[device]}, needed size {module_size_with_ties})."
                )
            split_happened = False
            for tied_module_name, tied_module in zip(tied_module_names, tied_modules):
                tied_module_children = list(tied_module.named_children())
                if len(tied_module_children) == 0 or tied_module.__class__.__name__ in no_split_module_classes:
                    # can't break this one.
                    continue

                if verbose:
                    print(f"Splitting {tied_module_name}.")
                tied_module_children = list(tied_module.named_parameters(recurse=False)) + tied_module_children
                tied_module_children = [(f"{tied_module_name}.{n}", v) for n, v in tied_module_children]
                tied_module_index = [i for i, (n, _) in enumerate(modules_to_treat) if n == tied_module_name][0]

                modules_to_treat = (
                    [(name, module)]
                    + modules_to_treat[:tied_module_index]
                    + tied_module_children
                    + modules_to_treat[tied_module_index + 1 :]
                )
                # Update the max layer size.
                max_layer_size, max_layer_names = get_max_layer_size(
                    [(n, m) for n, m in modules_to_treat if isinstance(m, torch.nn.Module)],
                    max_layer_module_sizes,
                    no_split_module_classes,
                )
                split_happened = True
                break

            if split_happened:
                continue

        # Fallback: we try to split modules and treat children separately as last resort
        # Split or not split?
        modules_children = (
            []
            if isinstance(module, nn.Parameter) or isinstance(module, torch.Tensor)
            else list(module.named_children())
        )
        if verbose:
            print(
                f"Not enough space on {devices[current_device]} to put {name} (space available "
                f"{current_max_size - device_memory_used[device]}, module size {module_size})."
            )
        if len(modules_children) == 0 or module.__class__.__name__ in no_split_module_classes:
            # If we have a `no_placement_params` provided and we are one of the `no_split_module_classes`, try to escape completely
            # the `no_placement_params` and place only the other parameters on accelerator. We first check if it would fit on the next device
            # before doing it though, in case we have huge accelerators that could still fit the huge param without escaping
            next_device = devices[current_device + 1] if current_device + 1 < len(devices) else None
            next_max_size = (
                max_memory[next_device] if (next_device is not None and next_device != "disk") else float("inf")
            )
            fits_full_on_next_gpu = (
                next_device in gpus
                and device_memory_used[next_device] + module_size_with_ties <= next_max_size
                and (module_excluded_size == 0 or remaining_compute_size + module_excluded_size <= next_gpus_budget)
            )
            excluded_size = excluded_module_sizes.get(name, 0)
            escaped_size_with_ties = module_size_with_ties - excluded_size
            cpu_max_size = max_memory.get("cpu")
            fits_excluded_on_cpu = (
                cpu_max_size is None or device_memory_used.get("cpu", 0) + excluded_size <= cpu_max_size
            )
            # If no subsequent accelerator can fit the unescaped module (including on 1-GPU or the last GPU where
            # `next_device` is `"cpu"`), escape `no_placement_params` whenever the remaining tensors fit on `device`.
            if (
                excluded_size > 0
                and device in gpus
                and not fits_full_on_next_gpu
                and fits_excluded_on_cpu
                and (
                    current_max_size is None or device_memory_used[device] + escaped_size_with_ties <= current_max_size
                )
            ):
                if verbose:
                    print(
                        "This module cannot be split, but contains a `no_placement_params`. Trying to place all other params inside."
                    )
                escaped_any = True
                if "cpu" in device_memory_used:
                    device_memory_used["cpu"] += excluded_size
                no_placement_set = set(no_placement_params)
                modules_children = [
                    (f"{name}.{child_name}", child)
                    for child_name, child in (*module.named_parameters(), *module.named_buffers())
                    if child_name not in no_placement_set
                ]
                modules_to_treat = modules_children + modules_to_treat
                max_layer_size, max_layer_names = get_max_layer_size(
                    [(n, m) for n, m in modules_to_treat if isinstance(m, torch.nn.Module)],
                    max_layer_module_sizes,
                    no_split_module_classes,
                )
                continue
            # -> no split, we go to the next device
            else:
                if verbose:
                    print("This module cannot be split, going to the next device.")

        else:
            # -> split, we replace the module studied by its children + parameters
            if verbose:
                print(f"Splitting {name}.")
            modules_children = list(module.named_parameters(recurse=False)) + modules_children
            modules_to_treat = [(f"{name}.{n}", v) for n, v in modules_children] + modules_to_treat
            # Update the max layer size.
            max_layer_size, max_layer_names = get_max_layer_size(
                [(n, m) for n, m in modules_to_treat if isinstance(m, torch.nn.Module)],
                max_layer_module_sizes,
                no_split_module_classes,
            )
            continue

        if device_memory_used[device] == 0:
            device_minimum_assignment_memory[device] = module_size_with_ties + current_memory_reserved

        #  Neither the current module nor any tied modules can be split, so we move to the next device.
        device_memory_used[device] = device_memory_used[device] + current_memory_reserved
        current_device += 1
        modules_to_treat = [(name, module)] + modules_to_treat

    device_memory_used = {device: mem for device, mem in device_memory_used.items() if mem > 0}

    if clean_result and not escaped_any:
        device_map = clean_device_map(device_map)

    non_gpu_buffer_size = device_buffer_sizes.get("cpu", 0) + device_buffer_sizes.get("disk", 0)
    if non_gpu_buffer_size > 0 and not offload_buffers:
        is_buffer_fit_any_gpu = False
        for gpu_device, gpu_max_memory in max_memory.items():
            if gpu_device == "cpu" or gpu_device == "disk":
                continue

            if not is_buffer_fit_any_gpu:
                gpu_memory_used = device_memory_used.get(gpu_device, 0)

                if gpu_max_memory >= non_gpu_buffer_size + gpu_memory_used:
                    is_buffer_fit_any_gpu = True

        if len(gpus) > 0 and not is_buffer_fit_any_gpu:
            logger.warning(
                f"Current model requires {non_gpu_buffer_size} bytes of buffer for offloaded layers, which seems does "
                f"not fit any GPU's remaining memory. If you are experiencing a OOM later, please consider using "
                f"offload_buffers=True."
            )

    if device_minimum_assignment_memory:
        devices_info = "\n".join(
            f"  - {device}: {mem} bytes required" for device, mem in device_minimum_assignment_memory.items()
        )
        logger.info(
            f"Based on the current allocation process, no modules could be assigned to the following devices due to "
            f"insufficient memory:\n"
            f"{devices_info}\n"
            f"These minimum requirements are specific to this allocation attempt and may vary. Consider increasing "
            f"the available memory for these devices to at least the specified minimum, or adjusting the model config."
        )

    check_tied_parameters_on_same_device(tied_parameters, device_map)
    return device_map


def _get_param_device(param, device_map):
    if param in device_map:
        return device_map[param]
    parent_param = ".".join(param.split(".")[:-1])
    if parent_param == param:
        raise ValueError(f"The `device_map` does not contain the module {param}.")
    else:
        return _get_param_device(parent_param, device_map)


def check_tied_parameters_on_same_device(tied_params, device_map):
    """
    Check if tied parameters are on the same device

    Args:
        tied_params (`List[List[str]]`):
            A list of lists of parameter names being all tied together.

        device_map (`Dict[str, Union[int, str, torch.device]]`):
            A map that specifies where each submodule should go.

    """
    for tie_param in tied_params:
        tie_param_devices = {}
        for param in tie_param:
            tie_param_devices[param] = _get_param_device(param, device_map)
        if len(set(tie_param_devices.values())) > 1:
            logger.warning(
                f"Tied parameters are on different devices: {tie_param_devices}. "
                "Please modify your custom device map or set `device_map='auto'`. "
            )


def force_accelerate_hooks(child_module_names: str | list[str]) -> Callable:
    """
    Decorator to forcefully fire the accelerate hooks of `child_module_names`, before entering the forward of the parent itself.
    Indeed, the hooks of a child are only fired through the `forward` child's method, so if the child weights are used directly,
    as is the case inside `causal_conv1d_fn` and `causal_conv1d_update` for example, they will not be fired. This may cause device
    issues, especially in the case of offloading, that this decorator will correct.
    """

    if isinstance(child_module_names, str):
        child_module_names = [child_module_names]

    def decorator(forward_func: Callable) -> Callable:
        @functools.wraps(forward_func)
        def wrapped(self, *args, **kwargs):
            hooked_modules = []
            for child_module_name in child_module_names:
                hooked_module = getattr(self, child_module_name)
                hook = getattr(hooked_module, "_hf_hook", None)
                hooked_modules.append((hooked_module, hook))
                if hook is not None:
                    # Note that here we only call the hook with the module, not `*args` not `**kwargs`, as we assume the `forward`
                    # on which this decorator is applied is responsible to move the args and kwargs with its own hook if any. This makes
                    # sense as the module decorated with this should have all internal modules on the same device
                    hook.pre_forward(hooked_module)

            output = forward_func(self, *args, **kwargs)

            for hooked_module, hook in reversed(hooked_modules):
                if hook is not None:
                    # Note that here we only call the hook with the module, not `output`, as we assume the `forward` on which
                    # this decorator is applied is responsible to move the output with its own hook if any. This makes sense
                    # as the module decorated with this should have all internal modules on the same device
                    hook.post_forward(hooked_module, ())

            return output

        return wrapped

    return decorator


@contextmanager
def keep_accelerate_hooks(model: nn.Module):
    """
    Keep accelerate's hooks on the modules whose `forward` is replaced inside the context.

    With a `device_map`, a hook replaces `forward` to move the inputs to the device of the module, then calls
    `_old_forward`. The new `forward` becomes `_old_forward`, and the hook is put back.
    """
    hooked_forwards = {module: module.forward for module in model.modules() if hasattr(module, "_hf_hook")}
    try:
        yield
    finally:
        for module, hooked_forward in hooked_forwards.items():
            if module.forward is not hooked_forward:
                module._old_forward = module.forward
                module.forward = hooked_forward
