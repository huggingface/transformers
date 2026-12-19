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

import copy
from typing import TYPE_CHECKING

from ..utils import PushToHubMixin
from .import_utils import get_device_type


if TYPE_CHECKING:
    from kernels import Mode


KERNELS_SUPPORTED_DEVICE_TYPES = ["cuda", "rocm", "xpu", "npu", "neuron", "tpu", "mps"]


def infer_device(model):
    """
    Infers the device type from the model's first parameter or its `device` attribute.

    Args:
        model: The model instance.

    Returns:
        The device type.
    """
    device = None

    # Option 1: Infer from the model's parameters
    param = next(model.parameters(), None)
    if param is not None:
        device = param.device

    # Option 2: Infer from the model's device attribute
    if device is None:
        try:
            device = getattr(model, "device", None)
        except StopIteration:
            # PreTrainedModel.device iterates through params
            device = None

    if device is None:
        raise ValueError("Cannot determine model device. Set `model.device` for parameterless modules.")

    return get_device_type(device)


def add_to_mapping(
    layer_name, device, repo_name, mode, compatible_mapping, version=1, revision=None, trust_remote_code=False
):
    from kernels import LayerRepository

    if device not in KERNELS_SUPPORTED_DEVICE_TYPES:
        raise ValueError(f"Only devices in {KERNELS_SUPPORTED_DEVICE_TYPES} are supported, got: {device}")
    repo_layer_name = repo_name.split(":")[1]
    repo_id = repo_name.split(":")[0]
    compatible_mapping[layer_name] = {
        device: {
            mode: LayerRepository(
                repo_id=repo_id,
                layer_name=repo_layer_name,
                version=version,
                revision=revision,
                trust_remote_code=trust_remote_code,
            )
        }
    }


def add_to_mapping_local(layer_name, device, repo_name, mode, compatible_mapping):
    from pathlib import Path

    from kernels import LocalLayerRepository

    if device not in KERNELS_SUPPORTED_DEVICE_TYPES:
        raise ValueError(f"Only devices in {KERNELS_SUPPORTED_DEVICE_TYPES} are supported, got: {device}")
    repo_path, _, repo_layer_name = repo_name.rpartition(":")
    compatible_mapping[layer_name] = {
        device: {
            mode: LocalLayerRepository(
                repo_path=Path(repo_path),
                layer_name=repo_layer_name,
            )
        }
    }


class KernelConfig(PushToHubMixin):
    """
    Configures which Hub kernels replace a model's layers and functions.

    Pass it to `kernel_config` in [`~PreTrainedModel.from_pretrained`] or [`~PreTrainedModel.set_use_kernels`].

    Args:
        kernel_mapping (`dict`, *optional*):
            Maps a name registered by the model, such as `"RMSNorm"` or `"rotary_pos_emb"`, to a kernel. A kernel is
            either a `"org/repo:kernel_name"` string or a `("org/repo:kernel_name", metadata)` tuple, where `metadata`
            is a dict with exactly one of `version` or `revision`, and optionally `trust_remote_code`. A bare string
            loads version `1`. To choose kernels per device type, map the name to a dict with device keys (`"cuda"`,
            `"rocm"`, `"xpu"`, `"npu"`, `"neuron"`, `"tpu"`, or `"mps"`). To fuse modules, use a tuple of
            `(class_name, path_pattern)` pairs as the key.
        use_local_kernel (`bool`, *optional*, defaults to `False`):
            Whether the kernels are local paths in the form `"/abs/path:kernel_name"` instead of Hub repositories.
            Local kernels don't inherit the default Transformers mapping.
        inherit_mapping (`bool`, *optional*, defaults to `True`):
            Whether to start from the default Transformers kernel mapping and override it with `kernel_mapping`. If
            `False`, only the entries in `kernel_mapping` are applied and everything else uses PyTorch.

    Example:

    ```python
    from transformers import AutoModelForCausalLM, KernelConfig

    kernel_config = KernelConfig({"RMSNorm": ("kernels-community/liger-kernels:LigerRMSNorm", {"version": 4})})
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", kernel_config=kernel_config)
    ```
    """

    def __init__(self, kernel_mapping=None, use_local_kernel=False, inherit_mapping=True):
        self.kernel_mapping = kernel_mapping if kernel_mapping is not None else {}
        self.registered_layer_names = {}
        self.use_local_kernel = use_local_kernel
        self.inherit_mapping = inherit_mapping

    def update_kernel(
        self, repo_id, registered_name, layer_name, device, mode, revision=None, version=1, trust_remote_code=False
    ):
        from kernels import LayerRepository

        self.kernel_mapping[registered_name] = {
            device: {
                mode: LayerRepository(
                    repo_id=repo_id,
                    layer_name=layer_name,
                    revision=revision,
                    version=version,
                    trust_remote_code=trust_remote_code,
                )
            }
        }

    def store_registered_layer_names(self, model):
        for name, module in model.named_modules():
            # converted functions
            if getattr(module, "_kernel_funcs", None) is not None:
                for kernel_layer_name in module._kernel_funcs.keys():
                    self.registered_layer_names[name + f".{kernel_layer_name}"] = kernel_layer_name

            # converted modules
            if hasattr(module, "kernel_layer_name"):
                self.registered_layer_names[name] = module.kernel_layer_name

    def sanitize_kernel_mapping(self, model) -> "KernelConfig":
        """
        Validates the kernel_mapping to ensure that:
        1. Each layer_name in the mapping is registered in the model (i.e., the model contains a module with a matching kernel_layer_name).
        2. Each kernel value is
            - either a string of the form 'org/repo:layer_name' or a tuple with the same as string and a dict of {"revision"/"version/trust_remote_code": ...},
            - or a dict mapping supported device types to such values as above.
        3. Each device key in a dict is one of "cuda", "rocm", "xpu", "npu", "neuron", "tpu", or "mps".
        5. Each trust remote code key must be a bool.
        6. Each revision or version key must exist mutually exclusive if it has been passed explicitly.
        7. Each repo_name is a valid repository and layer name in the format 'org/repo:layer_name' (i.e., a string containing both a slash and a colon).
        8. If a local path is detected, it should be in the format '/abs/path:layer_name', where the absolute path points to the kernel repository, like "/home/user/layer_norm".

        Args:
            model: The model instance whose modules are checked for registered kernel_layer_name attributes.

        Returns:
            A new configuration with the validated mapping and the model's registered layer names.

        Raises:
            ValueError: If a layer_name is not registered in the model, if a device is not supported,
                        or if a repo_name is not a valid 'org/repo:layer_name' string.
        """
        MAPPING_FORMAT = """
        For single device form remote
        {
            "RMSNorm":
                "kernels-community/layer_norm:LlamaRMSNorm",
            ...
        },
        For multiple devices form remote
        {
            "RMSNorm": {
                "cuda":
                    "kernels-community/layer_norm:LlamaRMSNorm",
                "rocm":
                    "kernels-community/layer_norm:LlamaRMSNorm",
                ...
            },
            ...
        }
        You can also pass metadata along to inform about specific kernel information
        {
            "RMSNorm":
                ("kernels-community/layer_norm:LlamaRMSNorm", {"version": 1, "trust_remote_code": True}),
            ...
        },
        For single device form local
        {
            "RMSNorm":
                "/abs/path:LlamaRMSNorm",
            ...
        },
        For multiple devices form local
        {
            "RMSNorm": {
                "cuda":
                    "/abs/path:LlamaRMSNorm",
                "rocm":
                    "/abs/path:LlamaRMSNorm",
                ...
            },
            ...
        }
        """
        # Validate that the kernel mapping is a dict
        if not isinstance(self.kernel_mapping, dict):
            raise ValueError(
                f"Kernel mapping must be a dict of the following format: {MAPPING_FORMAT}, got: {type(self.kernel_mapping)}"
            )

        sanitized = KernelConfig(
            copy.deepcopy(self.kernel_mapping),
            use_local_kernel=self.use_local_kernel,
            inherit_mapping=self.inherit_mapping,
        )
        sanitized.store_registered_layer_names(model)
        for layer_name, kernel in sanitized.kernel_mapping.items():
            if layer_name not in sanitized.registered_layer_names.values():
                raise ValueError(
                    f"Layer {layer_name} is not registered in the model, please register it first using use_kernel_forward_from_hub"
                )

            skip_device_check = False
            if isinstance(kernel, (str, tuple)):
                kernel = {None: kernel}
                skip_device_check = True

            if isinstance(kernel, dict):
                for device, repo in kernel.items():
                    repo_name = repo
                    if not skip_device_check and device not in KERNELS_SUPPORTED_DEVICE_TYPES:
                        raise ValueError(
                            f"Only devices in {KERNELS_SUPPORTED_DEVICE_TYPES} are supported, got: {device}"
                        )

                    # Check case where metadata (revision/version/trust_remote_code) is explicitly passed
                    if isinstance(repo, tuple):
                        repo_name, metadata = repo

                        if not isinstance(metadata, dict):
                            raise ValueError(
                                "The passed metadata as second entry in a tuple needs to be a dict but found: "
                                f"{type(metadata) = } for {metadata}."
                            )

                        if (trust_remote_code := metadata.get("trust_remote_code", None)) is not None:
                            if not isinstance(trust_remote_code, bool):
                                raise ValueError(
                                    f"Expected a bool value for `trust_remote_code` but got {trust_remote_code}"
                                )

                        if (revision := metadata.get("revision", None)) is None and (
                            version := metadata.get("version", None)
                        ) is None:
                            raise ValueError(
                                "Expected valid combination for version/revision (mutually exclusive but one of them) "
                                f"to be passed when passed as tuple, but got {revision= } and {version= }"
                            )

                    if self.use_local_kernel and isinstance(repo_name, str):
                        repo_name = repo_name.replace("\\", "/")
                    if not isinstance(repo_name, str) or "/" not in repo_name or ":" not in repo_name:
                        raise ValueError(
                            f"Kernel mapping for '{layer_name}' must be a valid repo name with a layer name (e.g., 'org/repo:layer_name' or '/abs/path:layer_name'), got: {repo_name}"
                        )
            else:
                raise ValueError(f"Kernel mapping must follow the format: {MAPPING_FORMAT}, got: {kernel}")

        return sanitized

    def create_compatible_mapping(self, device: str, mode: "Mode") -> dict:
        """
        Transforms a simple kernel_mapping of the form:
            {
                "RMSNorm":
                    ("kernels-community/layer_norm:LlamaRMSNorm", {"version": 1, "trust_remote_code": True}),
                ...
            },

            or for local path:

            {
                "RMSNorm":
                    "/home/user/liger_kernels:LigerRMSNorm",
                ...
            },

        into a nested mapping:

            {
                "RMSNorm": {
                    "cuda": {
                        Mode.INFERENCE: LayerRepository(
                            repo_id="kernels-community/layer_norm",
                            layer_name="LlamaRMSNorm",
                            version=1,
                            trust_remote_code=True,
                        )
                    }
                }
            }

            or for local path:

            {
                "RMSNorm": {
                    "cuda": {
                        Mode.INFERENCE: LocalLayerRepository(
                            repo_path=Path("/home/user/liger_kernels"),
                            layer_name="LigerRMSNorm",
                        )
                    }
                }
            }

        that's compatible with the kernels library.

        Args:
            device: The device type to select kernels for, such as `"cuda"` or `"rocm"`.
            mode: The kernels `Mode` to use, including any compilation flags.

        Returns:
            A mapping for this device and mode. The original `kernel_mapping` is unchanged.
        """
        compatible_mapping = {}
        for layer_name, kernel in self.kernel_mapping.items():
            # Skip conversion if already compatible with the kernels library.
            if isinstance(kernel, dict) and all(not isinstance(repo, (str, tuple)) for repo in kernel.values()):
                compatible_mapping[layer_name] = kernel
                continue

            # Skip if there's no kernel repo for this device, or the device is not supported.
            repo = kernel.get(device) if isinstance(kernel, dict) else kernel
            if device not in KERNELS_SUPPORTED_DEVICE_TYPES or repo is None:
                continue

            # Extract version, revision and trust metadata if provided.
            repo_name, metadata = repo if isinstance(repo, tuple) else (repo, {"version": 1})
            if self.use_local_kernel:
                add_to_mapping_local(layer_name, device, repo_name, mode, compatible_mapping)
                continue

            add_to_mapping(
                layer_name,
                device=device,
                repo_name=repo_name,
                mode=mode,
                compatible_mapping=compatible_mapping,
                version=metadata.get("version"),
                revision=metadata.get("revision"),
                trust_remote_code=metadata.get("trust_remote_code", False),
            )

        return compatible_mapping
