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

"""DeepEP integration: the expert-parallel token exchange of `kernels-community/deep-ep`.

Provides:
- `is_deepep_loadable` / `load_deepep_kernel`: whether DeepEP runs here, and the kernel's entry points.
- `deepep_dispatch` / `deepep_combine`: DeepEP's dispatch and combine in its expanded layout, differentiable. They call
  the kernel's `ep_*` Torch ops, which run eagerly, under CUDA graph capture and under `torch.compile`.

Requirements: CUDA, Hopper (SM90+), the NCCL PyTorch loads ≥ 2.32.3, and a CUDA toolkit ≥ 13.1 (`nvcc`) at runtime,
since DeepEP JIT-compiles its kernels.
"""

import ctypes
import functools
import os
from dataclasses import dataclass, fields
from types import ModuleType

import torch
import torch.distributed as dist

from ..distributed.utils import get_process_group
from ..utils import logging
from ..utils.import_utils import is_cuda_stream_capturing, is_kernels_available, maybe_import_error
from .deepgemm import _get_cuda_home, _get_nvcc_version
from .hub_kernels import _MISSING_KERNELS_MESSAGE, lazy_load_kernel


logger = logging.get_logger(__name__)


# ── Kernel loading ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DeepEPKernel:
    """Entry points of `kernels-community/deep-ep`, named as on the kernel module."""

    EPBuffer: type
    # `register` (a buffer's id) and the differentiable Torch ops `ep_dispatch` and `ep_combine`
    ep_ops: ModuleType


def _get_nccl_version() -> tuple[int, int, int] | None:
    """The version of the NCCL PyTorch loaded, which DeepEP runs on. `torch.cuda.nccl.version()` is the one PyTorch was
    built against."""
    try:
        code = ctypes.c_int()
        if ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(code)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return code.value // 10000, code.value % 10000 // 100, code.value % 100


@functools.lru_cache
def is_deepep_loadable(raise_error: bool = False) -> bool:
    """Whether DeepEP runs in this environment, decided once per process. It needs:

    - `kernels` installed.
    - A CUDA GPU of compute capability 9.0 or newer.
    - A CUDA toolkit ≥ 13.1 for DeepEP's JIT.
    - NCCL ≥ 2.32.3 loaded by PyTorch, which DeepEP runs on.
    - `kernels-community/deep-ep` loading from the Hub.

    With `raise_error=True` (used by `load_deepep_kernel`) it raises the `ImportError` naming what is missing instead
    of returning `False`.
    """
    if not is_kernels_available():
        return maybe_import_error(f"DeepEP kernel unavailable: {_MISSING_KERNELS_MESSAGE}", raise_error=raise_error)
    if not torch.cuda.is_available():
        return maybe_import_error("DeepEP requires CUDA, but CUDA is not available.", raise_error=raise_error)
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        return maybe_import_error(
            f"DeepEP requires a GPU of compute capability 9.0 (Hopper) or newer; the current device is SM{major}{minor}.",
            raise_error=raise_error,
        )

    # DeepEP JIT-compiles its kernels with nvcc, found the same way DeepGEMM's JIT finds it.
    cuda_home = _get_cuda_home()
    has_nvcc = cuda_home is not None and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc"))
    nvcc_version = _get_nvcc_version() if has_nvcc else None
    if nvcc_version is None or nvcc_version < (13, 1):
        found = ".".join(map(str, nvcc_version)) if nvcc_version else "none"
        return maybe_import_error(
            f"DeepEP compiles its kernels at runtime and needs a CUDA toolkit ≥ 13.1 with `nvcc`, found {found} "
            f'(`CUDA_HOME={cuda_home}`). Point `CUDA_HOME` at one, e.g. `pip install "nvidia-cuda-nvcc>=13.1"` and '
            "its `nvidia/cu13` directory.",
            raise_error=raise_error,
        )

    # DeepEP links no NCCL of its own: it runs on the one PyTorch loaded, which needs the device API of 2.32.3.
    nccl_version = _get_nccl_version()
    if nccl_version is None or nccl_version < (2, 32, 3):
        found = "an unknown version" if nccl_version is None else ".".join(map(str, nccl_version))
        return maybe_import_error(
            f"DeepEP requires NCCL ≥ 2.32.3, but PyTorch loaded {found}. Upgrade the NCCL PyTorch loads, e.g. "
            '`pip install "nvidia-nccl-cu13>=2.32.3"` for a CUDA 13 build of PyTorch.',
            raise_error=raise_error,
        )

    try:
        kernel = lazy_load_kernel("deep-ep")
    except Exception as error:  # a Hub or import failure: report it like the other unmet requirements
        return maybe_import_error(f"Failed to load `kernels-community/deep-ep`: {error}", raise_error=raise_error)
    names = [field.name for field in fields(DeepEPKernel)]
    missing = ["the module"] if kernel is None else [name for name in names if not hasattr(kernel, name)]
    if missing:
        return maybe_import_error(
            f"Failed to load `kernels-community/deep-ep` (missing {', '.join(missing)}): check that a build matches "
            "the current torch and CUDA.",
            raise_error=raise_error,
        )
    return True


@functools.cache
def load_deepep_kernel() -> DeepEPKernel:
    """The entry points of `kernels-community/deep-ep`, raising an `ImportError` that says what is missing when DeepEP
    cannot run here."""
    is_deepep_loadable(raise_error=True)
    kernel = lazy_load_kernel("deep-ep")
    return DeepEPKernel(**{field.name: getattr(kernel, field.name) for field in fields(DeepEPKernel)})


# ── Buffers ────────────────────────────────────────────────────────────────────

# EP group name -> (kernel, DeepEP buffer, its id for the ops, (tokens per rank, hidden size, top-k) it holds, SMs its
# ops use). Every layer of an EP group shares the group's buffer, since the layers run one after another.
_BUFFERS: dict[str, tuple] = {}


def _get_buffer(group_name: str, capacity: int, hidden_dim: int, num_top_k: int, num_experts: int):
    """The kernel, the id of the DeepEP buffer of the EP group `group_name` and the SMs its ops use, the buffer rebuilt
    larger (a collective) when it does not hold `capacity` tokens per rank of `hidden_dim` and `num_top_k`. Rebuilding
    breaks a `fullgraph=True` graph and a CUDA graph capture: warm up eagerly at the largest batch first."""
    kernel, buffer, buffer_id, size, num_sms = _BUFFERS.get(group_name, (None, None, None, (0, 0, 0), 0))
    if buffer is not None and capacity <= size[0] and hidden_dim <= size[1] and num_top_k <= size[2]:
        return kernel, buffer_id, num_sms
    return _build_buffer(group_name, capacity, hidden_dim, num_top_k, num_experts)


# `torch.compile` graph-breaks here, so `fullgraph=True` needs the buffer built by an eager forward first
@torch.compiler.disable
def _build_buffer(group_name: str, capacity: int, hidden_dim: int, num_top_k: int, num_experts: int):
    """Builds the buffer `_get_buffer` returns. Never under CUDA graph capture."""
    _, buffer, _, size, _ = _BUFFERS.get(group_name, (None, None, None, (0, 0, 0), 0))
    if is_cuda_stream_capturing():
        raise RuntimeError(
            f"The DeepEP buffer of this expert-parallel group does not hold {capacity} tokens per rank yet, and it "
            "cannot be allocated during CUDA graph capture: run the forward eagerly at this batch size before "
            "capturing it (the usual warm-up), so the buffer is allocated outside the capture."
        )
    size = (max(capacity, size[0]), max(hidden_dim, size[1]), max(num_top_k, size[2]))
    if buffer is not None:
        # every rank rebuilds here, since they agreed on the capacity; let the old buffer's kernels finish first
        torch.cuda.synchronize()
        buffer.destroy()
    group = get_process_group(group_name)
    # DeepEP builds on the group's NCCL communicator, which NCCL creates lazily on the group's first collective
    dist.all_reduce(torch.zeros(1, device=torch.cuda.current_device()), group=group)
    kernel = load_deepep_kernel()
    # nothing runs alongside the dispatch and combine, so they may take more SMs (1-2% faster from 4096 tokens per rank)
    buffer = kernel.EPBuffer(
        group,
        num_max_tokens_per_rank=size[0],
        hidden=size[1],
        num_topk=size[2],
        prefer_overlap_with_compute=False,
        explicitly_destroy=True,
    )
    # DeepEP's bandwidth model, run here since `torch.compile` cannot trace it
    num_sms = buffer.get_theoretical_num_sms(num_experts, size[2])
    buffer_id = kernel.ep_ops.register(buffer)
    _BUFFERS[group_name] = (kernel, buffer, buffer_id, size, num_sms)
    return kernel, buffer_id, num_sms


def destroy_deepep_buffers():
    """Free the DeepEP buffers of every EP group. A collective: every rank calls it, before the process groups are
    destroyed."""
    for _, buffer, *_ in _BUFFERS.values():
        buffer.destroy()
    _BUFFERS.clear()


# ── Dispatch and combine ───────────────────────────────────────────────────────
# The kernel's ops take the buffer by id and return DeepEP's layout as tensors, which the combine takes back. They are
# differentiable, and zero the rows past the received ones.


def deepep_dispatch(hidden_states, top_k_index, top_k_weights, group, num_experts, capacity, cpu_sync):
    """
    DeepEP's dispatch in its expanded layout: one row per (token, local expert), grouped by local expert, with that
    row's routing weight. `capacity` bounds every rank's tokens and is the same on all ranks of `group`.

    - With `cpu_sync`, the rows are exactly the received ones.
    - Without it (CUDA graph capture, `torch.compile`), the rows are sized for the worst case. The unused ones are zero
      and routed to the local expert id `num_local_experts`, which the experts skip.

    The rows travel in bfloat16, the only dtype DeepEP moves. Float32 reaches here from float32 models and from
    autocast, whose residual stream stays float32. `deepep_combine` returns the input's dtype.

    Returns the rows (bfloat16), their local expert ids, their routing weights and the handle `deepep_combine` takes.
    """
    if hidden_states.size(-1) % 256:
        # DeepEP's combine moves rows in chunks of 32 lanes x 8 bfloat16 values
        raise ValueError(f"DeepEP needs a hidden size that is a multiple of 256, got {hidden_states.size(-1)}.")
    top_k_index = top_k_index.to(torch.int64).contiguous()
    kernel, buffer_id, num_sms = _get_buffer(
        group.group_name, capacity, hidden_states.size(-1), top_k_index.size(-1), num_experts
    )
    recv_hidden_states, recv_weights, *handle_tensors = kernel.ep_ops.ep_dispatch(
        buffer_id,
        hidden_states.to(torch.bfloat16).contiguous(),
        top_k_index,
        top_k_weights.float().contiguous(),
        num_experts,
        capacity,
        num_sms,
        cpu_sync,
    )
    # inclusive prefix sum of the rows each local expert received: row -> local expert, `num_local_experts` past them
    psum_per_expert = handle_tensors[1]
    rows = torch.arange(recv_hidden_states.size(0), device=recv_hidden_states.device, dtype=psum_per_expert.dtype)
    expert_ids = torch.searchsorted(psum_per_expert, rows, right=True)
    handle = (top_k_index, handle_tensors, kernel, buffer_id, num_experts, capacity, num_sms, hidden_states.dtype)
    return recv_hidden_states, expert_ids, recv_weights, handle


def deepep_combine(expert_output, handle):
    """DeepEP's combine: sums the rows of each token, already weighted by the experts, back on the token's rank."""
    top_k_index, handle_tensors, kernel, buffer_id, num_experts, capacity, num_sms, dtype = handle
    combined, _ = kernel.ep_ops.ep_combine(
        buffer_id,
        expert_output.to(torch.bfloat16).contiguous(),
        top_k_index,
        handle_tensors,
        None,
        num_experts,
        capacity,
        num_sms,
    )
    return combined.to(dtype)
