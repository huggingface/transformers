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
import functools
import importlib
import inspect
import os
import re
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from ..utils import logging
from ..utils.generic import suppress_kernels_logging
from ..utils.import_utils import (
    KERNELS_MAX_VERSION,
    KERNELS_MIN_VERSION,
    get_device_type,
    is_env_variable_true,
    is_kernels_available,
    is_torch_available,
    is_torchdynamo_compiling,
    is_torchdynamo_exporting,
    resolve_internal_import,
)
from ..utils.kernel_config import KERNELS_SUPPORTED_DEVICE_TYPES, KernelConfig


if TYPE_CHECKING:
    from ..configuration_utils import PretrainedConfig
    from ..modeling_utils import PreTrainedModel

if is_torch_available():
    import torch
    import torch.nn as nn

    from ..conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping
    from ..modeling_flash_attention_utils import FLASH_ATTN_KERNEL_VERSIONS
    from ..monkey_patching import register_patch_mapping
    from .accelerate import keep_accelerate_hooks
    from .flash_attention import flash_attention_forward


logger = logging.get_logger(__name__)


_MISSING_KERNELS_MESSAGE = (
    "`kernels` is either not installed or uses an incompatible version. Please install a compatible version "
    f"({KERNELS_MIN_VERSION} <= version < {KERNELS_MAX_VERSION}), e.g. `pip install kernels=={KERNELS_MIN_VERSION}`"
)


def _kernels_enabled() -> bool:
    return is_env_variable_true("USE_HUB_KERNELS", default="YES")


def _ensure_kernels_enabled() -> None:
    if not _kernels_enabled():
        value = os.environ.get("USE_HUB_KERNELS", "YES")
        raise ValueError(
            "Hub kernels are disabled through the environment variable "
            f"`USE_HUB_KERNELS={value}`. Set `USE_HUB_KERNELS=YES` to enable them."
        )


# Maps from func name to the internal module path
_KERNELS_INTERNAL_PATH_MAPPINGS = {
    "chunk_kda": "ops.kda",
    "fused_recurrent_kda": "ops.kda",
    "chunk_gated_delta_rule": "ops.gated_delta_rule",
    "fused_recurrent_gated_delta_rule": "ops.gated_delta_rule",
    "mamba_split_conv1d_scan_combined": "ops.triton.ssd_combined",
    "selective_state_update": "ops.triton.selective_state_update",
    "mamba_chunk_scan_combined": "ops.triton.ssd_combined",
    "mamba_inner_fn": "ops.selective_scan_interface",
    "selective_scan_fn": "ops.selective_scan_interface",
}

# Maps from import name to the distribution that ships it, where the two differ
_PACKAGE_TO_DISTRIBUTION = {"fla": "flash-linear-attention"}

# Maps from import name to the device types the package's kernels run on (ROCm tensors report `cuda`). Inputs on other
# devices, e.g. CPU, use the torch implementation. Packages that aren't listed get inputs on every device.
_PACKAGE_SUPPORTED_DEVICES = {
    "causal_conv1d": ("cuda",),
    "fla": ("cuda", "xpu", "mlu", "npu"),
    "mamba_ssm": ("cuda",),
}

# Kwargs not supported by the original function but the hub kernels only
_PACKAGE_NOT_SUPPORTED_KWARGS = {
    # package: ((kwarg, default), ...)
    "causal_conv1d": (("dilation", 1),),
}


if is_kernels_available():
    from kernels import (
        CUDAProperties,
        Device,
        KernelizeFallback,
        LayerRepository,
        LocalLayerRepository,
        Mode,
        ROCMProperties,
        register_kernel_mapping,
        replace_kernel_forward_from_hub,
        use_kernel_forward_from_hub,
        use_kernel_mapping,
    )
    from kernels import get_kernel as get_kernel_hub
    from kernels import kernelize as _kernels_kernelize
    from kernels import use_kernelized_func as _kernels_use_kernelized_func

    def use_kernelized_func(module_names: list[Callable] | Callable):
        if not isinstance(module_names, Sequence):
            module_names = [module_names]
        return _kernels_use_kernelized_func(*module_names)

    # lazy build the mapping to avoid loading everything at once when kernels is not used
    _KERNEL_MAPPING_CACHE: dict | None = None

    def _build_kernel_mapping() -> dict:
        def build_kernels_community_layer(repo_id: str, **kwargs):
            return LayerRepository(repo_id=f"kernels-community/{repo_id}", **kwargs)

        def for_devices_and_modes(devices, modes, repo):
            return {device: dict.fromkeys(modes, repo) for device in devices}

        def add_kernels_community_layers(repo_id: str, version: int, entries):
            for name, layer_name, devices, modes in entries:
                _KERNEL_MAPPING[name] = for_devices_and_modes(
                    devices,
                    modes,
                    build_kernels_community_layer(repo_id, layer_name=layer_name, version=version),
                )

        # NOTE:   Every entry here has to be compatible with torch compile otherwise it is not added to the list
        # REASON: We cannot just swap kernels implementations during runtime (e.g. a simple forward)
        _KERNEL_MAPPING: dict[str, dict[Device | str, LayerRepository | dict[Mode, LayerRepository]]] = {
            # TODO: No raise on bwd attempts  # noqa: NC001, NC002
            # "EsmFold2TriangleMultiplication": {
            #    "cuda": {
            #        Mode.INFERENCE: LayerRepository(
            #            repo_id="biohub/esmfold2-trimul",
            #            layer_name="EsmFold2TriangleMultiplication",
            #            revision="ab10a577bf38f385871eb9fc7c916ceadf3089a5",
            #            trust_remote_code=True,
            #        ),
            #    },
            # },
            # GB10/SM121 GDN fast path
            "Qwen3_5GatedDeltaNet": {
                Device(
                    type="cuda",
                    properties=CUDAProperties(min_capability=121, max_capability=121),
                ): LayerRepository(
                    repo_id="Atlas-Inference/gdn",
                    layer_name="Qwen3_5GatedDeltaNet",
                    revision="7f064fcd95d78738918f1f52894699e6566249c3",
                    trust_remote_code=True,  # TODO: remove when publisher is trusted
                ),
                # AMD Strix Halo (gfx1151 / capability 11.5)
                Device(
                    type="rocm",
                    properties=ROCMProperties(min_capability=115, max_capability=115),
                ): LayerRepository(
                    repo_id="Atlas-Inference/gdn",
                    layer_name="Qwen3_5GatedDeltaNet",
                    revision="296e5199b15ea4f61458223ab3c38d85c5e68241",
                    trust_remote_code=True,  # TODO: remove when publisher is trusted
                ),
            },
        }

        # FLA: linear attn modules
        add_kernels_community_layers(
            "fla",
            version=3,
            entries=[
                (
                    "chunk_gated_delta_rule",
                    "chunk_gated_delta_rule",
                    ("cuda", "rocm", "xpu"),
                    (Mode.TRAINING, Mode.INFERENCE),
                ),
                (
                    "fused_recurrent_gated_delta_rule",
                    "recurrent_gated_delta_rule",
                    ("cuda", "rocm", "xpu"),
                    (Mode.INFERENCE,),
                ),
                ("fused_recurrent_kda", "recurrent_kimi_delta_attention", ("cuda", "rocm", "xpu"), (Mode.INFERENCE,)),
                ("RMSNormGated", "FusedRMSNormGated", ("cuda", "rocm", "xpu"), (Mode.TRAINING, Mode.INFERENCE)),
            ],
        )

        # XPU `chunk_kda` bwd relies on unsupported Intel 2D block-read intrinsics
        kda = build_kernels_community_layer("fla", layer_name="chunk_kimi_delta_attention", version=3)
        _KERNEL_MAPPING["chunk_kda"] = {
            **for_devices_and_modes(("cuda", "rocm"), (Mode.TRAINING, Mode.INFERENCE), kda),
            **for_devices_and_modes(("xpu",), (Mode.INFERENCE,), kda),
        }

        # Inkling 2: dynamic short conv, the update layer is decode-only
        add_kernels_community_layers(
            "dynamic-conv1d",
            version=2,
            entries=[
                (
                    "dynamic_causal_conv1d_fn",
                    "dynamic_causal_conv1d_fn",
                    ("cuda", "rocm", "xpu"),
                    (Mode.TRAINING, Mode.INFERENCE),
                ),
                (
                    "dynamic_causal_conv1d_update",
                    "dynamic_causal_conv1d_update",
                    ("cuda", "rocm", "xpu"),
                    (Mode.INFERENCE,),
                ),
            ],
        )

        # Mamba: linear attn mamba modules
        add_kernels_community_layers(
            "mamba-ssm",
            version=7,
            entries=[
                (name, name, ("cuda", "rocm", "xpu"), (Mode.TRAINING, Mode.INFERENCE))
                for name in (
                    "causal_conv1d_fn",
                    "causal_conv1d_update",
                    "mamba_chunk_scan_combined",
                    "mamba_split_conv1d_scan_combined",
                    "mamba_inner_fn",
                    "selective_scan_fn",
                    "selective_state_update",
                )
            ],
        )

        # RMS Norm
        add_kernels_community_layers(
            "liger-kernels",
            version=4,
            entries=[
                ("RMSNorm", "LigerRMSNorm", ("cuda", "rocm"), (Mode.TRAINING, Mode.INFERENCE)),
            ],
        )

        # MoE router
        add_kernels_community_layers(
            "triton-routers",
            version=1,
            entries=[
                ("SoftmaxTopKRouter", "SoftmaxTopKRouter", ("cuda",), (Mode.TRAINING, Mode.INFERENCE)),
            ],
        )

        # Activation functions
        add_kernels_community_layers(
            "activation",
            version=2,
            entries=[
                ("FastGELU", "FastGELU", ("cuda", "rocm", "xpu"), (Mode.TRAINING, Mode.INFERENCE)),
                ("QuickGELU", "QuickGELU", ("cuda", "rocm", "xpu"), (Mode.TRAINING, Mode.INFERENCE)),
                ("NewGELU", "NewGELU", ("cuda", "rocm", "xpu"), (Mode.TRAINING, Mode.INFERENCE)),
                ("SiLU", "Silu", ("cuda", "rocm", "xpu"), (Mode.TRAINING, Mode.INFERENCE)),
                ("GeLU", "Gelu", ("cuda", "rocm", "xpu"), (Mode.TRAINING, Mode.INFERENCE)),
                ("GeluTanh", "GeluTanh", ("cuda", "rocm", "xpu"), (Mode.TRAINING, Mode.INFERENCE)),
            ],
        )

        # RoPE
        rope = build_kernels_community_layer("rotary", layer_name="apply_rotary_transformers", version=2)
        aiter_rope = build_kernels_community_layer("aiter-rope", layer_name="apply_rotary_transformers", version=3)
        _KERNEL_MAPPING["rotary_pos_emb"] = {
            **for_devices_and_modes(("cuda", "xpu"), (Mode.TRAINING, Mode.INFERENCE), rope),
            **for_devices_and_modes(("rocm",), (Mode.TRAINING, Mode.INFERENCE), aiter_rope),
        }

        # Deformable Attention
        deformable_attn = build_kernels_community_layer(
            "deformable-detr", layer_name="MultiScaleDeformableAttention", version=2
        )
        _KERNEL_MAPPING["MultiScaleDeformableAttention"] = {"cuda": deformable_attn, "rocm": deformable_attn}

        add_kernels_community_layers(
            "weathernext2-banded-attention",
            version=4,
            entries=[
                (name, name, ("cuda", "rocm", "xpu"), (Mode.INFERENCE,))
                for name in (
                    "WeatherNext2Attention",
                    "WeatherNext2MeshEncoder",
                    "WeatherNext2ConditionedMlp",
                    "WeatherNext2GridToMesh",
                    "WeatherNext2MeshToGrid",
                    "WeatherNext2ForecastHead",
                )
            ],
        )

        # Update every kernel for compile compatibility
        for devices in _KERNEL_MAPPING.values():
            for device, kernels in devices.items():
                if isinstance(
                    kernels, dict
                ):  # some don't have any explicit kernels flags (e.g. `MultiScaleDeformableAttention`)
                    devices[device] = {mode | Mode.TORCH_COMPILE: repo for mode, repo in kernels.items()}

        return _KERNEL_MAPPING

    def get_kernel_mapping_transformers() -> dict:
        """Return the default transformers kernel mapping, building it lazily on first use."""
        global _KERNEL_MAPPING_CACHE
        if _KERNEL_MAPPING_CACHE is None:
            _KERNEL_MAPPING_CACHE = _build_kernel_mapping()
        return _KERNEL_MAPPING_CACHE

    def register_kernel_mapping_transformers(mapping=None):
        _ensure_kernels_enabled()
        if mapping is None:
            mapping = get_kernel_mapping_transformers()
        register_kernel_mapping(mapping)

else:
    # Stub to make decorators in transformers work when `kernels`
    # is not installed.
    def use_kernel_forward_from_hub(*args, **kwargs):
        def decorator(cls):
            return cls

        return decorator

    def use_kernelized_func(*args, **kwargs):
        def decorator(cls):
            return cls

        return decorator

    class LayerRepository:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("LayerRepository requires `kernels` to be installed. Run `pip install kernels`.")

        def load(self):
            raise NotImplementedError("LayerRepository requires `kernels` to be installed. Run `pip install kernels.")

    class LocalLayerRepository:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("LocalLayerRepository requires `kernels` to be installed. Run `pip install kernels`.")

        def load(self):
            raise NotImplementedError(
                "LocalLayerRepository requires `kernels` to be installed. Run `pip install kernels."
            )

    def replace_kernel_forward_from_hub(*args, **kwargs):
        raise RuntimeError(
            "replace_kernel_forward_from_hub requires `kernels` to be installed. Run `pip install kernels`."
        )

    def register_kernel_mapping(*args, **kwargs):
        raise RuntimeError("register_kernel_mapping requires `kernels` to be installed. Run `pip install kernels`.")

    def register_kernel_mapping_transformers(*args, **kwargs):
        raise RuntimeError(
            "register_kernel_mapping_transformers requires `kernels` to be installed. Run `pip install kernels`."
        )


_HUB_KERNEL_MAPPING: dict[str, dict[str, str]] = {
    "finegrained-fp8": {"repo_id": "kernels-community/finegrained-fp8", "version": 4},
    "deep-gemm": {"repo_id": "kernels-community/deep-gemm", "version": 2},
    "sonic-moe": {"repo_id": "kernels-community/sonic-moe", "version": 4},
    "nvfp4": {"repo_id": "kernels-community/nvfp4-gemm", "version": 1},
    "megablocks": {"repo_id": "kernels-community/megablocks", "version": 1},
    "mlx-quantization": {"repo_id": "kernels-community/mlx-quantization-metal-kernels", "version": 2},
}

_KERNEL_MODULE_MAPPING: dict[str, ModuleType | None] = {}


def is_kernel(attn_implementation: str | None) -> bool:
    """Check whether `attn_implementation` matches a kernel pattern from the hub."""
    return (
        attn_implementation is not None
        and re.search(r"^[^/:]+/[^/:]+(?:@[^/:]+)?(?::[^/:]+)?$", attn_implementation) is not None
    )


def get_attn_kernel_version(repo_id: str) -> int:
    """Return the major version of the hub kernel repo `repo_id` to load, e.g. `4` for `kernels-community/flash-attn2`."""
    return FLASH_ATTN_KERNEL_VERSIONS.get(repo_id, 1)


def load_and_register_attn_kernel(
    attn_implementation: str, attention_wrapper: Callable | None = None, allow_all_kernels: bool = False
) -> ModuleType | None:
    """
    Load and register the kernel associated to `attn_implementation`.

    Args:
        attn_implementation: A string, usually a kernel repo like "kernels-community/flash-mla".
        attention_wrapper: a callable for the wrapper around the attention implementation. In `transformers` we
            have a wrapper around the `flash_attn_var_len` call, and the same goes for `sdpa` and `eager`.
            They just prepare the arguments properly. This is mostly used for continuous batching, where we
            want the `paged` wrapper, which calls the paged cache.
        allow_all_kernels (`bool`, optional):
            Whether to load kernels from unverified hub repos, if it is a custom kernel outside of the `kernels-community`
            hub repository.
    """
    from ..masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from ..modeling_utils import ALL_ATTENTION_FUNCTIONS

    actual_attn_name = attn_implementation.split("|")[1] if "|" in attn_implementation else attn_implementation
    if not is_kernel(actual_attn_name):
        return None
    if not is_kernels_available():
        raise ImportError(_MISSING_KERNELS_MESSAGE)

    # Extract repo_id and kernel_name from the string
    if ":" in actual_attn_name:
        repo_id, kernel_name = actual_attn_name.split(":")
        kernel_name = kernel_name.strip()
    else:
        repo_id = actual_attn_name
        kernel_name = None
    repo_id = repo_id.strip()
    # extract the rev after the @ if it exists
    repo_id, _, rev = repo_id.partition("@")
    repo_id = repo_id.strip()

    # create revision xor version
    rev = rev.strip() if rev else None
    version = get_attn_kernel_version(repo_id) if rev is None else None

    # Load the kernel from hub
    try:
        kernel = get_kernel(repo_id, revision=rev, version=version, allow_all_kernels=allow_all_kernels)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"An error occurred while trying to load from '{repo_id}': {e}.") from e

    # correctly wrap the kernel
    mask_implementation = "flash_attention_2"
    if hasattr(kernel, "flash_attn_varlen_func"):
        if attention_wrapper is None:
            attention_wrapper = flash_attention_forward
        kernel_function = attention_wrapper
    elif hasattr(kernel, "sparse_atten_func"):
        # Block-sparse kernels (e.g. `kernels-community/msa`) expose `sparse_atten_func` instead of
        # `flash_attn_varlen_func`; their call contract differs from the attention interface, so we
        # bind the dedicated transformers-side wrapper that adapts the arguments and hides the
        # prefill-kernel / decode-fallback dispatch.
        from .msa_attention import msa_attention_forward

        kernel_function = attention_wrapper if attention_wrapper is not None else msa_attention_forward
        mask_implementation = "sdpa"
    elif hasattr(kernel, "flash_attn_forward") and hasattr(kernel, "supports_flash_attn"):
        kernel_function = attention_wrapper if attention_wrapper is not None else kernel.flash_attn_forward
        mask_implementation = "sdpa"
    elif kernel_name is not None:
        kernel_function = getattr(kernel, kernel_name)

    # Register the kernel as a valid attention
    ALL_ATTENTION_FUNCTIONS.register(attn_implementation, kernel_function)
    ALL_MASK_ATTENTION_FUNCTIONS.register(attn_implementation, ALL_MASK_ATTENTION_FUNCTIONS[mask_implementation])

    return kernel


def lazy_load_kernel(kernel_name: str, mapping: dict[str, ModuleType | None] = _KERNEL_MODULE_MAPPING):
    if kernel_name in mapping and isinstance(mapping[kernel_name], ModuleType):
        return mapping[kernel_name]
    if kernel_name not in _HUB_KERNEL_MAPPING:
        logger.warning_once(f"Kernel {kernel_name} not found in _HUB_KERNEL_MAPPING")
        mapping[kernel_name] = None
        return None
    if is_kernels_available() and _kernels_enabled():
        try:
            repo_id = _HUB_KERNEL_MAPPING[kernel_name]["repo_id"]
            revision = _HUB_KERNEL_MAPPING[kernel_name].get("revision", None)
            version = _HUB_KERNEL_MAPPING[kernel_name].get("version", None)
            # Default version as it's mandatory
            if version is None and revision is None:
                version = 1

            kernel = get_kernel(repo_id, revision=revision, version=version, allow_all_kernels=ALLOW_ALL_KERNELS)
            mapping[kernel_name] = kernel
        except FileNotFoundError as e:
            mapping[kernel_name] = None
            logger.warning_once(f"Failed to load kernel {kernel_name}: {e}")
        except AssertionError:
            # Happens when torch is built without an accelerator backend; fall back to slow path.
            mapping[kernel_name] = None

    else:
        # Try to import is_{kernel_name}_available from ..utils
        new_kernel_name = kernel_name.replace("-", "_")
        func_name = f"is_{new_kernel_name}_available"

        try:
            utils_mod = importlib.import_module("..utils.import_utils", __package__)
            is_kernel_available = getattr(utils_mod, func_name, None)
        except Exception:
            is_kernel_available = None

        if callable(is_kernel_available) and is_kernel_available():
            # Try to import the module "{kernel_name}" from parent package level
            try:
                module = importlib.import_module(f"{new_kernel_name}")
                mapping[kernel_name] = module
                return module
            except Exception:
                mapping[kernel_name] = None
        else:
            mapping[kernel_name] = None

    return mapping[kernel_name]


# NOTE: Add suppressed layers here if they are dynamically added like gguf kernel layers or handled by other engines like vLLM
@suppress_kernels_logging(
    layers={
        # gguf
        "RMSNormZeroCentered",
        "SoftmaxTopKRouter",
        "Qwen3_5GatedDeltaNet",
        # vLLM
        "causal_conv1d_forward",
        "mamba_scan_forward",
        "mamba2_scan_forward",
        "dynamic_causal_conv1d_forward",
        "inkling2_relative_distance",
        "inkling2_loop_relative_distance",
    }
)
def kernelize(
    model: "PreTrainedModel",
    mode: "Mode | None" = None,
    kernel_config: "KernelConfig | None" = None,
    device_map: dict | None = None,
):
    """Temporarily register hidden kernel wrappers so `kernelize` can discover and replace them."""
    if not is_kernels_available():
        raise ImportError(_MISSING_KERNELS_MESSAGE)
    _ensure_kernels_enabled()

    used_mode = model.kernels_mode if mode is None else mode
    used_kernel_config = model.kernel_config if kernel_config is None else kernel_config
    # Offloaded parameters may be on "meta", so infer the execution device from the device map.
    device = None
    device_map = device_map or getattr(model, "hf_device_map", None)
    if device_map is not None:
        device = torch.device(next(iter(set(device_map.values()) - {"cpu", "disk"}), "cpu"))
    used_device = get_device_type(device or model.device)

    with keep_accelerate_hooks(model):
        if used_kernel_config is not None:
            mapping = used_kernel_config.create_compatible_mapping(used_device, used_mode)
            inherit_mapping = not used_kernel_config.use_local_kernel and used_kernel_config.inherit_mapping
            with use_kernel_mapping(mapping, inherit_mapping=inherit_mapping):
                _kernels_kernelize(model, device=used_device, mode=used_mode, use_fallback=KernelizeFallback.ALL)
        else:
            _kernels_kernelize(model, device=used_device, mode=used_mode, use_fallback=KernelizeFallback.ALL)

    model._use_kernels = True


def get_kernel(
    kernel_name: str,
    revision: str | None = None,
    version: int | str | None = None,
    allow_all_kernels: bool = False,
) -> ModuleType:
    from .. import __version__

    if not is_kernels_available():
        raise ImportError(_MISSING_KERNELS_MESSAGE)

    user_agent = {"framework": "transformers", "version": __version__, "repo_id": kernel_name}
    return get_kernel_hub(
        kernel_name, revision=revision, version=version, user_agent=user_agent, trust_remote_code=allow_all_kernels
    )


def _norm_causal_conv1d_activation(activation: str | None) -> str | None:
    if activation is None:
        return None
    act = activation.lower()
    if act in ("silu", "swish"):
        return "silu"
    return act


def _resolve_fla_causal_conv1d_fallback(func_name: str) -> Callable | None:
    """Return a Triton-backed FLA adapter for `causal_conv1d_fn` / `causal_conv1d_update`.

    When the CUDA-only `causal-conv1d` package is unavailable (for example on ROCm),
    models decorated with `@use_kernel_func_from_hub_with_fallback(..., "causal_conv1d")`
    otherwise fall back to PyTorch `F.conv1d(..., groups=hidden_size)`. On ROCm/MIOpen,
    high-group depthwise `F.conv1d` can be >100x slower than FLA's Triton kernel.
    """
    if func_name not in ("causal_conv1d_fn", "causal_conv1d_update"):
        return None
    try:
        from fla.modules.causal_conv1d import causal_conv1d as _fla_causal_conv1d
    except Exception:
        return None

    if func_name == "causal_conv1d_fn":

        def _fla_causal_conv1d_fn(
            x: "torch.Tensor",
            weight: "torch.Tensor",
            bias: "torch.Tensor | None" = None,
            seq_idx: "torch.Tensor | None" = None,
            initial_states: "torch.Tensor | None" = None,
            return_final_states: bool = False,
            final_states_out: "torch.Tensor | None" = None,
            activation: str | None = None,
            cu_seqlens: "torch.Tensor | None" = None,
            **kwargs,
        ):
            act = _norm_causal_conv1d_activation(activation)
            # Zero-copy when `x` is a [B, T, D].transpose(1, 2) view (standard in GDN/SSM layers).
            x_btd = x.transpose(1, 2)
            if not x_btd.is_contiguous():
                x_btd = x_btd.contiguous()
            w = weight if weight.is_contiguous() else weight.contiguous()
            b = bias if (bias is None or bias.is_contiguous()) else bias.contiguous()
            in_dtype = x_btd.dtype
            if x_btd.dtype != w.dtype:
                x_btd = x_btd.to(w.dtype)
            want_final = bool(return_final_states or (final_states_out is not None))
            out_btd, final_state = _fla_causal_conv1d(
                x=x_btd,
                weight=w,
                bias=b,
                initial_state=initial_states,
                output_final_state=want_final,
                activation=act,
                backend="triton",
                cu_seqlens=cu_seqlens,
            )
            if out_btd.dtype != in_dtype:
                out_btd = out_btd.to(in_dtype)
            out = out_btd.transpose(1, 2)
            if final_states_out is not None and final_state is not None:
                final_states_out.copy_(final_state)
            if return_final_states:
                return out, final_state
            return out

        return _fla_causal_conv1d_fn

    def _fla_causal_conv1d_update(
        x: "torch.Tensor",
        conv_state: "torch.Tensor",
        weight: "torch.Tensor",
        bias: "torch.Tensor | None" = None,
        activation: str | None = None,
        **kwargs,
    ):
        act = _norm_causal_conv1d_activation(activation)
        is_2d = x.ndim == 2
        x_3d = x.unsqueeze(-1) if is_2d else x
        _, hidden_size, seq_len = x_3d.shape
        state_len = conv_state.shape[-1]
        x_new = torch.cat([conv_state, x_3d], dim=-1).to(weight.dtype)
        conv_state.copy_(x_new[:, :, -state_len:])
        width = weight.shape[-1]
        offset = state_len - width + 1
        acc = x_new[:, :, offset : offset + seq_len] * weight[:, 0].view(1, hidden_size, 1)
        for k in range(1, width):
            acc = acc + x_new[:, :, offset + k : offset + k + seq_len] * weight[:, k].view(1, hidden_size, 1)
        if bias is not None:
            acc = acc + bias.view(1, hidden_size, 1).to(acc.dtype)
        if act == "silu":
            acc = torch.nn.functional.silu(acc)
        out = acc.to(x.dtype)
        return out.squeeze(-1) if is_2d else out

    return _fla_causal_conv1d_update


def use_kernel_func_from_hub_with_fallback(func_name: str, package: str, internal_path: str | None = None):
    """
    The same as `use_kernel_forward_from_hub` but with the optional fallback to an original package if it exists, e.g.,
    FLA for Gated Delta Rule, mamba-ssm for mamba2, etc.

    This combines all options with kernels, enabling kernels on top of the original package if requested as well.
    The order of priority is
        1. Hf kernels (if requested)
        2. Original package (if it runs on the device of the inputs)
        3. Torch only path
    """
    kernel_wrapper_decorator = use_kernel_forward_from_hub(func_name)

    # Allow internal path prefix if given to resolve non __init__ imports
    internal_path = _KERNELS_INTERNAL_PATH_MAPPINGS.get(func_name, internal_path)  # defaults
    full_func_path = func_name if internal_path is None else f"{internal_path}.{func_name}"
    full_module_path = package if internal_path is None else f"{package}.{internal_path}"

    def get_input_device_type(args: tuple, kwargs: dict) -> str | None:
        """Device type of the first tensor in the arguments, `None` if there is none."""
        for arg in (*args, *kwargs.values()):
            if isinstance(arg, torch.Tensor):
                return arg.device.type
        return None

    def decorator(torch_function: Callable) -> Callable:
        implementation = None
        resolved_package = package
        try:
            module = importlib.import_module(package)
            implementation = resolve_internal_import(module, full_func_path)
            # Some packages, such as FLA, do not expose nested modules from their package root.
            if implementation is None and full_module_path != package:
                module = importlib.import_module(full_module_path)
                implementation = getattr(module, func_name, None)
        except Exception:
            if package == "causal_conv1d":
                fla_impl = _resolve_fla_causal_conv1d_fallback(func_name)
                if fla_impl is not None:
                    implementation = fla_impl
                    resolved_package = "fla"
        finally:
            implementation = torch_function if implementation is None else implementation

        # Make it "frozen" like to let dynamo not try to look into any ordering
        applicable_params = tuple(inspect.signature(implementation).parameters)
        # A boolean to track if the implementation is new, i.e. not the original torch function
        is_new_implementation = implementation is not torch_function
        supported_devices = _PACKAGE_SUPPORTED_DEVICES.get(resolved_package) if is_new_implementation else None
        if is_new_implementation and package == "causal_conv1d" and resolved_package == "fla":
            unsupported_kwargs = (("dilation", 1), ("seq_idx", None))
        else:
            unsupported_kwargs = _PACKAGE_NOT_SUPPORTED_KWARGS.get(resolved_package, ()) if is_new_implementation else ()

        @functools.wraps(torch_function)
        def wrapped(*args, **kwargs):
            # Some original packages are incompatible with torch.export, so we always use the torch path when exporting
            if is_new_implementation and is_torchdynamo_exporting():
                return torch_function(*args, **kwargs)

            # Original packages only run on some devices, so inputs on any other device (e.g. CPU) use the torch path
            device_type = get_input_device_type(args, kwargs) if supported_devices is not None else None
            unsupported_device = device_type is not None and device_type not in supported_devices
            # Fall back to the torch implementation if the original package does not support the requested arguments
            unsupported_args = any(kwargs.get(name, default) != default for name, default in unsupported_kwargs)
            unsupported_new_implementation = unsupported_device or unsupported_args

            if (not is_new_implementation or unsupported_new_implementation) and (
                kwargs.get("cu_seqlens") is not None or kwargs.get("seq_idx") is not None
            ):
                distribution = _PACKAGE_TO_DISTRIBUTION.get(package, package)
                raise ValueError(
                    f"`{func_name}` can't keep packed sequences apart without `{distribution}`, which is either not "
                    "installed or doesn't support the device or the arguments of the inputs."
                )

            if (not is_new_implementation or unsupported_new_implementation) and not is_torchdynamo_compiling():
                distribution = _PACKAGE_TO_DISTRIBUTION.get(package, package)
                logger.warning_once(
                    f"`{func_name}` is falling back to its reference PyTorch implementation because "
                    f"`{distribution}` is either not installed or doesn't support the device or the arguments of the "
                    "inputs. This is correct but much slower."
                )

            if unsupported_new_implementation:
                return torch_function(*args, **kwargs)

            kwargs = {k: v for k, v in kwargs.items() if k in applicable_params}
            return implementation(*args, **kwargs)

        return kernel_wrapper_decorator(wrapped)

    return decorator


# Whether to allow hub kernels coming from untrusted repos, i.e. repos outside `kernels-community`
ALLOW_ALL_KERNELS = False


@contextmanager
def allow_all_hub_kernels():
    """
    Context manager used to adjust the value of the global `ALLOW_HUB_KERNELS`. This is needed, as this argument
    cannot be forwarded directly to the `__init__` of the models, where we set the attention implementation.
    """
    global ALLOW_ALL_KERNELS

    try:
        ALLOW_ALL_KERNELS = True

        yield
    finally:
        # Set back the original
        ALLOW_ALL_KERNELS = False


def make_parent_class_for_kernel_fusion(
    parent_cls: type,
    child_names: list[str],
    kernel_cls: type,
) -> type:
    """
    Create a new class that inherits from `parent_cls` and fuses the child modules specified in `child_names
    with the provided `kernel_cls`.
    The first child in `child_names` will be replaced with the `kernel_cls`, and the rest will be replaced with
    `nn.Identity()` to keep the same interface.
    """
    original_init = parent_cls.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        children = [getattr(self, name) for name in child_names]
        kernel_instance = kernel_cls(*children)
        setattr(self, child_names[0], kernel_instance)
        for name in child_names[1:]:
            setattr(self, name, nn.Identity())

    patched_cls = type(f"Fused{parent_cls.__name__}", (parent_cls,), {"__init__": patched_init})
    patched_cls.__qualname__ = f"Fused{parent_cls.__qualname__}"
    return patched_cls


def register_kernel_replacements_and_fusions(
    cls: "type[PreTrainedModel]",
    config: "PretrainedConfig",
    kernel_config: KernelConfig,
    device_map: dict | str | None = None,
) -> KernelConfig:
    """Register kernel layouts and fusions and return the model's kernel configuration."""
    if not hasattr(cls, "config_class") or not hasattr(cls.config_class, "model_type"):
        raise ValueError(f"Model {cls.__name__} has no config_class or model_type.")
    model_type = cls.config_class.model_type

    patch_mapping: dict[str, type] = {}
    new_mapping: dict = {}

    # We might need to instantiate the model on meta device.
    # We do it lazily, only if we encounter a fused kernel.
    meta_model = None

    device = "cpu"
    if isinstance(device_map, dict):
        device = get_device_type(next(iter(set(device_map.values()) - {"cpu", "disk"}), "cpu"))
    elif isinstance(device_map, str) and torch.accelerator.is_available():
        # Automatic placement hasn't been resolved yet.
        device = get_device_type()

    for layer_name, hub_repo in kernel_config.kernel_mapping.items():
        # Preserve the trust setting for every backend, including later device changes.
        repos = hub_repo if isinstance(hub_repo, dict) else {None: hub_repo}
        normalized = {}
        for backend, entry in repos.items():
            if not isinstance(entry, (str, tuple)):
                raise ValueError(f"Invalid hub repo {entry!r} for layer {layer_name!r}")
            repo_str, metadata = entry if isinstance(entry, tuple) else (entry, {"version": 1})
            metadata = {
                "version": metadata.get("version"),
                "revision": metadata.get("revision"),
                "trust_remote_code": metadata.get("trust_remote_code", False) or ALLOW_ALL_KERNELS,
            }
            normalized[backend] = (repo_str, metadata)

        final_repo = normalized if isinstance(hub_repo, dict) else normalized[None]
        applicable_repo = normalized.get(device) if isinstance(hub_repo, dict) else final_repo

        # Keep the mapping in case the model moves to a supported device later, although fusions (tuple keys)
        # can only be applied during model construction.
        if device not in KERNELS_SUPPORTED_DEVICE_TYPES or applicable_repo is None:
            if isinstance(layer_name, str):
                new_mapping[layer_name] = final_repo
            continue

        repo_str, metadata = applicable_repo
        repo_id, _, layer_name_in_repo = repo_str.rpartition(":")
        if not repo_id or not layer_name_in_repo:
            raise ValueError(f"Invalid kernel repo string {repo_str!r} for layer {layer_name!r}")

        if kernel_config.use_local_kernel:
            repo = LocalLayerRepository(
                repo_path=Path(repo_id),
                layer_name=layer_name_in_repo,
            )
        else:
            repo = LayerRepository(
                repo_id=repo_id,
                layer_name=layer_name_in_repo,
                **metadata,
            )

        kernel_cls = repo.load()

        if kernel_cls is None:
            raise ValueError(f"Could not load kernel class from hub_repo={hub_repo!r}")

        kernel_mod = sys.modules.get(kernel_cls.__module__)
        layout_cls = getattr(kernel_mod, f"{kernel_cls.__name__}Layout", None) if kernel_mod else None

        if layout_cls is not None and "forward" not in layout_cls.__dict__:

            @functools.wraps(kernel_cls.forward)
            def _noop_forward(self, *args, **kwargs):
                pass

            layout_cls.forward = _noop_forward

        # Case 1: no fusion.
        if isinstance(layer_name, str):
            # No layout class: stateless kernel, leave for kernels.kernelize.
            if layout_cls is None:
                new_mapping[layer_name] = final_repo
                continue

            # Register the layout class as a monkey patch for the parent module containing the target layer.
            layout_cls.kernel_layer_name = kernel_cls.__name__
            patch_mapping[layer_name] = layout_cls

        # Case 2: fusion.
        elif isinstance(layer_name, tuple):
            if layout_cls is None:
                raise ValueError(
                    f"Fused kernel {kernel_cls.__name__!r} requires a companion layout class "
                    f"named '{kernel_cls.__name__}Layout' in the same module."
                )

            layout_cls.kernel_layer_name = kernel_cls.__name__

            glob_patterns = [item[1] for item in layer_name]
            parent_patterns = [p.rsplit(".", 1)[0] for p in glob_patterns]

            if len(set(parent_patterns)) != 1:
                raise ValueError(
                    f"All patterns for a fused kernel must share the same parent module, got {glob_patterns}"
                )

            parent_pattern = parent_patterns[0].replace("*", r"\w+")
            child_names = [p.rsplit(".", 1)[1] for p in glob_patterns]

            if meta_model is None:
                with torch.device("meta"):
                    meta_model = cls(config)

            matched_any = False
            for name, module in meta_model.named_modules():
                if not re.fullmatch(parent_pattern, name):
                    continue
                if not all(hasattr(module, child) for child in child_names):
                    raise ValueError(
                        f"Module {name!r} does not have the expected child modules {child_names} required for "
                        f"the fused kernel {kernel_cls.__name__!r}"
                    )
                matched_any = True
                module_cls = type(module)
                patch_mapping[module_cls.__name__] = make_parent_class_for_kernel_fusion(
                    module_cls, child_names, layout_cls
                )

            if not matched_any:
                raise ValueError(
                    f"No module matched pattern {parent_pattern!r} for fused kernel {kernel_cls.__name__!r}. "
                    f"Provide the full dotted path from the model root."
                )

        register_patch_mapping(patch_mapping, overwrite=True)

        if hasattr(layout_cls, "conversion_mapping"):
            existing = get_checkpoint_conversion_mapping(model_type)
            transforms = list(layout_cls.conversion_mapping)
            if existing is not None:
                transforms = existing + transforms
            register_checkpoint_conversion_mapping(model_type, transforms, overwrite=True)

        new_mapping[kernel_cls.__name__] = final_repo

    return KernelConfig(
        new_mapping, use_local_kernel=kernel_config.use_local_kernel, inherit_mapping=kernel_config.inherit_mapping
    )


__all__ = [
    "LayerRepository",
    "get_kernel",
    "kernelize",
    "lazy_load_kernel",
    "register_kernel_mapping",
    "register_kernel_mapping_transformers",
    "register_kernel_replacements_and_fusions",
    "replace_kernel_forward_from_hub",
    "use_kernel_forward_from_hub",
    "use_kernelized_func",
]  # type: ignore
