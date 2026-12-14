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
"""Unified collective dispatch, MoE all-reduce coalescing, and fast-path kernel overrides."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..utils import is_torch_greater_or_equal
from ..utils.generic import GeneralInterface
from ..utils.import_utils import is_torch_available, is_torch_distributed_available


if TYPE_CHECKING:
    from torch import nn

    from .configuration_utils import DistributedConfig
    from .utils import TransformersDeviceMesh

if is_torch_available():
    import torch

if is_torch_distributed_available():
    import torch.distributed as dist
    from torch.distributed import _functional_collectives as funcol


# ---------------------------------------------------------------------------
# 1. Traceable autograd collectives (training + torch.compile fullgraph)
# ---------------------------------------------------------------------------

if is_torch_distributed_available():

    def _all_reduce_op(tensor: torch.Tensor, group) -> torch.Tensor:
        """Sum tensor across group, in place, accepting either a ProcessGroup or a group name."""
        if isinstance(group, str):
            return funcol.wait_tensor(funcol.all_reduce(tensor, "sum", group))
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        dist.all_reduce(tensor, group=group)
        return tensor

    class _AllReduceForward(torch.autograd.Function):
        """All-reduce sum in forward, identity in backward."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, group) -> torch.Tensor:
            return _all_reduce_op(tensor, group)

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad, None

    class _AllReduceBackward(torch.autograd.Function):
        """Identity in forward, all-reduce sum in backward."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, group) -> torch.Tensor:
            ctx.group = group
            return tensor

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return _all_reduce_op(grad, ctx.group), None

    class _WaitTensor(torch.autograd.Function):
        """Wait on an async functional collective while preserving autograd on PyTorch < 2.11."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
            return funcol.wait_tensor(tensor)

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad


# ---------------------------------------------------------------------------
# 2. CommsManager — one owner for dispatch, coalescing, and fast-path kernels
# ---------------------------------------------------------------------------


class CommsManager:
    """Single owner for distributed collectives across TP, EP, eager mode, CUDA graphs, and torch.compile.

    - Parallel styles declare *what* to communicate (all_reduce_forward, all_reduce_backward, all_to_all, all_gather).
    - configure() wires MoE sibling all-reduce coalescing and any kernel selected by tp_all_reduce_implementation.
    - register() plugs in optional fast-path kernels (e.g. SymmMemAllReduce); returning None falls through
      cleanly to the torch.distributed baseline (_c10d_functional for training/compile, in-place dist.* eager).
    """

    def __init__(self):
        self._fast_kernels: dict[str, list[Callable]] = defaultdict(list)
        self._teardowns: list[Callable[[], None]] = []
        self._deferred_groups: list[tuple] = []
        # torch.library.custom_op only accepts tensors and primitives (not ProcessGroup objects), and PyTorch
        # has no public name -> ProcessGroup lookup, so we record registered groups here for fast_all_reduce.
        self._process_groups_by_name: dict[str, object] = {}

    def register(self, op_name: str, fn: Callable, *, teardown: Callable[[], None] | None = None) -> None:
        """Register an optional fast kernel for op_name; returning None from it means "not eligible, so fall back
        to torch.distributed". teardown runs once from destroy() to release the kernel's resources."""
        self._fast_kernels[op_name].append(fn)
        group = getattr(fn, "group", None)
        if group is not None:
            self._process_groups_by_name[group.group_name] = group
        if teardown is not None and teardown not in self._teardowns:
            self._teardowns.append(teardown)

    def destroy(self) -> None:
        for teardown in self._teardowns:
            teardown()
        self._fast_kernels.clear()
        self._teardowns.clear()
        self._deferred_groups.clear()
        self._process_groups_by_name.clear()

    def configure(
        self,
        model: nn.Module,
        mesh_manager: TransformersDeviceMesh,
        distributed_config: DistributedConfig,
    ) -> None:
        """Install communication optimizations once after model distribution and before weight loading."""
        if not is_torch_distributed_available() or not dist.is_initialized():
            return

        if distributed_config.tp_size <= 1:
            return

        tp_group = mesh_manager.get_mesh("tp").get_group()
        # Under ep_implementation="auto", MegaMoE uses all_gather (full output), not all_reduce.
        experts_impls = (
            model.get_experts_implementation().values() if hasattr(model, "get_experts_implementation") else ()
        )
        ep_uses_all_reduce = (
            distributed_config.ep_size > 1
            and distributed_config.ep_implementation in ("auto", "all_reduce")
            and "deepgemm_megamoe" not in experts_impls
        )
        if ep_uses_all_reduce:
            ep_group = mesh_manager.get_mesh("ep").get_group()
            if dist.get_process_group_ranks(tp_group) == dist.get_process_group_ranks(ep_group):
                self._install_moe_coalescing(model, tp_group, ep_group)

        # Register an optional fast inference all-reduce kernel (e.g. SymmMem over NVLink); "nccl" uses the default path.
        tp_all_reduce_impl = distributed_config.tp_all_reduce_implementation
        if tp_all_reduce_impl == "nccl":
            return
        if tp_all_reduce_impl not in ALL_REDUCE_KERNELS:
            raise ValueError(f"Unknown tp_all_reduce_implementation {tp_all_reduce_impl!r}.")
        if torch.cuda.is_available():
            kernel = ALL_REDUCE_KERNELS[tp_all_reduce_impl](tp_group, model=model)
            self.register("all_reduce_forward", kernel, teardown=kernel.destroy)

    def _is_coalescable_moe(self, module: nn.Module) -> bool:
        """True when module linearly sums hooked EP experts and TP shared_experts with no outer hook."""
        children = module._modules
        experts = children.get("experts")
        shared = children.get("shared_experts") or children.get("shared_expert")
        down_proj = shared._modules.get("down_proj") if shared is not None else None

        # Strict allowlist of children known to be linear between routed and shared branches;
        # any extra child (e.g. post_mlp_layernorm) skips coalescing so outputs cannot silently corrupt.
        allowed_children = {"experts", "gate", "router", "shared_expert", "shared_experts", "shared_expert_gate"}
        is_linear_moe = experts is not None and down_proj is not None and children.keys() <= allowed_children
        # Both branches must return partial sums; replicated shared_experts would be scaled by world_size.
        is_both_sharded = all(getattr(m, "_is_hooked", False) for m in (experts, down_proj))
        has_no_outer_hook = not any(getattr(m, "_is_hooked", False) for m in (module, shared))
        return is_linear_moe and is_both_sharded and has_no_outer_hook

    def _install_moe_coalescing(self, model: nn.Module, tp_group, ep_group) -> None:
        """Coalesce sibling all-reduces in MoE blocks whose routed experts (EP) and shared MLP (TP) are both sharded.

        Under tp_size == ep_size > 1, addition is linear so two inner all-reduces collapse into one on block exit:

            Before (2 all-reduces):                      After (1 all-reduce):
              experts ──► AR(ep) ─┐                        experts ──────────┐
                                  ├──► (+) ──► out                           ├──► (+) ──► AR ──► out
              shared  ──► AR(tp) ─┘                        shared  ──────────┘

        Skipped when a non-linear op lives inside the block (e.g. AXK1MoE.post_mlp_layernorm):

              experts ──┐
                        ├──► (+) ──► RMSNorm ──► AR      WRONG: AR(RMSNorm(a + b)) != RMSNorm(AR(a + b))
              shared  ──┘
        """
        groups = (tp_group, ep_group)
        for module in model.modules():
            if self._is_coalescable_moe(module):

                def wrapped_forward(*args, original_forward=module.forward, **kwargs):
                    # Training keeps per-op collectives so autograd/recompute stay exact.
                    if torch.is_grad_enabled():
                        return original_forward(*args, **kwargs)
                    self._deferred_groups.append(groups)
                    try:
                        output = original_forward(*args, **kwargs)
                    finally:
                        self._deferred_groups.pop()
                    # Some MoE blocks return (hidden_states, router_logits): only hidden_states is partial; router_logits is replicated.
                    if isinstance(output, tuple):
                        return (self.all_reduce_forward(output[0], tp_group), *output[1:])
                    return self.all_reduce_forward(output, tp_group)

                module.forward = wrapped_forward

    def _try_fast_kernel(self, op_name: str, *args) -> torch.Tensor | None:
        """Run the first registered fast kernel that can handle this call; return None to fall back to torch.distributed.

        Each kernel returns None when it does not apply (e.g. training).
        """
        for fn in self._fast_kernels[op_name]:
            out = fn(*args)
            if out is not None:
                return out
        return None

    def all_reduce_forward(self, tensor: torch.Tensor, group) -> torch.Tensor:
        """Sum partial activations across group (identity backward in training; supports MoE coalescing and fast kernels at inference)."""
        if dist.get_world_size(group) <= 1 or any(group in g for g in self._deferred_groups):
            return tensor

        if torch.is_grad_enabled() and tensor.requires_grad:
            target = group.group_name if torch.compiler.is_compiling() else group
            return _AllReduceForward.apply(tensor, target)

        if self._fast_kernels["all_reduce_forward"]:
            if torch.compiler.is_compiling():
                # Route through one opaque custom op so any registered kernel compiles cleanly with dynamic shapes.
                return torch.ops.transformers.fast_all_reduce(tensor, group.group_name)
            out = self._try_fast_kernel("all_reduce_forward", tensor, group)
            if out is not None:
                return out

        target = group.group_name if torch.compiler.is_compiling() else group
        return _all_reduce_op(tensor, target)

    def all_reduce_backward(self, tensor: torch.Tensor, group) -> torch.Tensor:
        """No-op in forward and at inference; sums partial input gradients across group during backward."""
        if dist.get_world_size(group) <= 1 or not (torch.is_grad_enabled() and tensor.requires_grad):
            return tensor
        target = group.group_name if torch.compiler.is_compiling() else group
        return _AllReduceBackward.apply(tensor, target)

    def all_to_all(
        self,
        tensor: torch.Tensor,
        output_splits: list[int],
        input_splits: list[int],
        group,
    ) -> torch.Tensor:
        """Exchange variable-sized token splits across group, always returning a waited tensor safe for custom kernels."""
        if dist.get_world_size(group) <= 1:
            return tensor

        out = self._try_fast_kernel("all_to_all", tensor, output_splits, input_splits, group)
        if out is not None:
            return out

        # hand the experts the received rows, not the all-to-all's pending result (whose pointer is null until
        # waited on): https://github.com/huggingface/transformers/pull/49421
        if torch.is_grad_enabled() and tensor.requires_grad:
            out = funcol.all_to_all_single_autograd(tensor, output_splits, input_splits, group)
            return funcol.wait_tensor(out) if is_torch_greater_or_equal("2.11") else _WaitTensor.apply(out)
        if torch.compiler.is_compiling():
            return funcol.wait_tensor(funcol.all_to_all_single(tensor, output_splits, input_splits, group))

        out = tensor.new_empty(sum(output_splits), *tensor.shape[1:])
        dist.all_to_all_single(out, tensor.contiguous(), output_splits, input_splits, group=group)
        return out

    def all_gather(self, tensor: torch.Tensor, group) -> torch.Tensor:
        """Gather equal-sized slices from every rank in group along dim 0."""
        world_size = dist.get_world_size(group)
        if world_size <= 1:
            return tensor

        out = self._try_fast_kernel("all_gather", tensor, group)
        if out is not None:
            return out

        contiguous = tensor.contiguous()
        if torch.compiler.is_compiling():
            return funcol.wait_tensor(funcol.all_gather_tensor(contiguous, gather_dim=0, group=group))

        out = contiguous.new_empty(world_size * contiguous.shape[0], *contiguous.shape[1:])
        dist.all_gather_into_tensor(out, contiguous, group=group)
        return out


comms_manager = CommsManager()


if is_torch_available():

    @torch.library.custom_op("transformers::fast_all_reduce", mutates_args=())
    def _fast_all_reduce_op(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
        """Opaque torch.compile entry point for fast all-reduce kernels registered on comms_manager.

        Keeps dynamic size checks and in-place workspace mutations out of the FX graph, so one compiled
        graph handles both small decode tensors (fast kernel) and large prefills (torch.distributed fallback).
        """
        group = comms_manager._process_groups_by_name.get(group_name)
        if group is not None:
            out = comms_manager._try_fast_kernel("all_reduce_forward", tensor, group)
            if out is not None:
                return out
        return _all_reduce_op(tensor.clone(), group if group is not None else group_name)

    torch.library.register_fake("transformers::fast_all_reduce", lambda tensor, _group_name: torch.empty_like(tensor))


# ---------------------------------------------------------------------------
# 3. Fast-path inference all-reduce kernels & registry
# ---------------------------------------------------------------------------

_SYMM_MEM_DTYPES = (torch.bfloat16, torch.float16, torch.float32) if is_torch_available() else ()


class SymmMemAllReduce:
    """Fast-path inference all-reduce over NVLink (NVLS multicast when available, else two-shot P2P).

    Wired by CommsManager.configure when DistributedConfig.tp_all_reduce_implementation == "symm_mem".
    """

    def __init__(self, group, *, max_bytes: int | None = None, device: torch.device | None = None, **_kwargs):
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.group_name = group.group_name
        default_max_bytes = 512 * 1024 if dist.get_world_size(group) > 4 else 2 * 1024 * 1024
        self.max_bytes = max_bytes if max_bytes is not None else default_max_bytes
        device = device or torch.device("cuda", torch.cuda.current_device())

        if not is_torch_greater_or_equal("2.11") and hasattr(symm_mem, "enable_symm_mem_for_group"):
            symm_mem.enable_symm_mem_for_group(self.group_name)
        self._buffer = symm_mem.empty((self.max_bytes,), dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(self._buffer, self.group_name)
        self._op = (
            torch.ops.symm_mem.multimem_all_reduce_
            if handle.multicast_ptr
            else torch.ops.symm_mem.two_shot_all_reduce_
        )

    def __call__(self, tensor: torch.Tensor, group) -> torch.Tensor | None:
        if (
            self._buffer is None
            or torch.is_grad_enabled()
            or not tensor.is_cuda
            or tensor.dtype not in _SYMM_MEM_DTYPES
            # Workspace is bound to self.group_name, so it cannot serve a different group instance.
            or group is not self.group
            or not (0 < tensor.nbytes <= self.max_bytes)
        ):
            return None

        buf = self._buffer[: tensor.nbytes].view(tensor.dtype).view(tensor.shape)
        buf.copy_(tensor)
        self._op(buf, "sum", self.group_name)
        return buf.clone()

    def destroy(self) -> None:
        self._buffer = None


class AllReduceKernelInterface(GeneralInterface):
    """Registry of inference all-reduce kernels selected by DistributedConfig.tp_all_reduce_implementation.

    How a kernel plugs into CommsManager:

        DistributedConfig(tp_all_reduce_implementation="symm_mem")
            ──► CommsManager.configure() looks up ALL_REDUCE_KERNELS["symm_mem"](tp_group, model=model)
            ──► comms_manager.register("all_reduce_forward", kernel, teardown=kernel.destroy)
            ──► CommsManager.all_reduce_forward(tensor, group)
                    ├── kernel(tensor, group) -> Tensor   (fast path)
                    └── kernel(tensor, group) -> None     (falls back to torch.distributed)
    """

    _global_mapping = {
        "symm_mem": SymmMemAllReduce,
    }


ALL_REDUCE_KERNELS: AllReduceKernelInterface = AllReduceKernelInterface()
