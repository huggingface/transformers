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

import contextlib
import threading
import weakref
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..utils import is_torch_greater_or_equal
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

    def _all_reduce_op(tensor: torch.Tensor, process_group) -> torch.Tensor:
        """Sum tensor across process_group, in place, accepting either a ProcessGroup or a group name."""
        if isinstance(process_group, str):
            return funcol.wait_tensor(funcol.all_reduce(tensor, "sum", process_group))
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        dist.all_reduce(tensor, group=process_group)
        return tensor

    class _AllReduceForward(torch.autograd.Function):
        """All-reduce sum in forward, identity in backward."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, process_group) -> torch.Tensor:
            return _all_reduce_op(tensor, process_group)

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad, None

    class _AllReduceBackward(torch.autograd.Function):
        """Identity in forward, all-reduce sum in backward."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, process_group) -> torch.Tensor:
            ctx.process_group = process_group
            return tensor

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return _all_reduce_op(grad, ctx.process_group), None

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


_ALL_REDUCE_HUB_KERNELS = {
    "flashinfer": "kernels-community/flashinfer-mnnvl",
}


def _build_all_reduce_kernel(impl: str, process_group, *, model: nn.Module):
    """Build the fast TP all-reduce kernel for impl, or return None to keep the default torch.distributed path."""
    if impl == "nccl" or not torch.cuda.is_available():
        return None
    if impl == "symm_mem":
        return SymmMemAllReduce(process_group)

    impl = _ALL_REDUCE_HUB_KERNELS.get(impl, impl)

    from ..integrations.hub_kernels import get_kernel, is_kernel

    if not is_kernel(impl):
        raise ValueError(
            f"Unknown tp_all_reduce_implementation {impl!r}. Expected 'nccl', 'symm_mem', 'flashinfer', or a Hub "
            "kernel repo like 'kernels-community/<repo>[@rev][:AttrName]'."
        )
    repo_with_rev, _, attr = impl.partition(":")
    repo_id, _, rev = repo_with_rev.partition("@")
    rev = rev.strip() or None
    module = get_kernel(repo_id.strip(), revision=rev, version=None if rev else 1)
    return getattr(module, attr.strip() or "AllReduceKernel")(process_group, model=model)


class CommsManager:
    """Dispatches distributed collectives (TP, EP) across eager, CUDA graphs, and torch.compile.

    Handles MoE all-reduce coalescing and optional per-group fast kernels (with torch.distributed fallback).
    """

    def __init__(self):
        self._fast_kernels: dict[tuple[str, str | None], list[Callable]] = defaultdict(list)
        self._teardowns: list[Callable[[], None]] = []
        self._deferred_groups: list[tuple] = []
        # torch.library.custom_op only accepts tensors and primitives (not ProcessGroup objects), and PyTorch
        # has no public name -> ProcessGroup lookup, so we record registered groups here for fast_all_reduce.
        self._process_groups_by_name: dict[str, object] = {}
        self._thread_local = threading.local()

    def register(
        self,
        op_name: str,
        fn: Callable,
        *,
        process_group=None,
        teardown: Callable[[], None] | None = None,
    ) -> Callable[[], None]:
        """Register a fast kernel for op_name (scoped to process_group, or every group if None); returns a release callback."""
        group_name = process_group.group_name if process_group is not None else None
        key = (op_name, group_name)
        self._fast_kernels[key].append(fn)
        if process_group is not None:
            self._process_groups_by_name[group_name] = process_group

        def release() -> None:
            if release not in self._teardowns:
                return
            self._teardowns.remove(release)
            self._fast_kernels[key].remove(fn)
            if not self._fast_kernels[key]:
                del self._fast_kernels[key]
            if teardown is not None:
                teardown()

        self._teardowns.append(release)
        return release

    def destroy(self) -> None:
        for release in list(self._teardowns):
            release()
        self._fast_kernels.clear()
        self._teardowns.clear()
        self._deferred_groups.clear()
        self._process_groups_by_name.clear()

    @contextlib.contextmanager
    def disable_fast_kernels_on_thread(self):
        """Disable registered fast-path kernels on the calling thread only (falls back to torch.distributed)."""
        prev = getattr(self._thread_local, "fast_kernels_disabled", False)
        self._thread_local.fast_kernels_disabled = True
        try:
            yield
        finally:
            self._thread_local.fast_kernels_disabled = prev

    def _fast_kernels_enabled(self) -> bool:
        return not getattr(self._thread_local, "fast_kernels_disabled", False)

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

        # 1. MoE all-reduce coalescing: merge routed + shared all-reduces (also applies to default NCCL).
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

        # 2. Fast TP all-reduce kernel: still accelerates dense TP layers like o_proj / down_proj.
        kernel = _build_all_reduce_kernel(distributed_config.tp_all_reduce_implementation, tp_group, model=model)
        if kernel is not None:
            release = self.register(
                "all_reduce_forward", kernel, process_group=tp_group, teardown=getattr(kernel, "destroy", None)
            )
            weakref.finalize(model, release)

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

    def _get_fast_kernels(self, op_name: str, process_group) -> tuple[Callable, ...]:
        return (
            *self._fast_kernels.get((op_name, process_group.group_name), ()),
            *self._fast_kernels.get((op_name, None), ()),
        )

    def _try_fast_kernel(self, op_name: str, process_group, *args) -> torch.Tensor | None:
        """Run the first registered fast kernel for (op_name, process_group); return None to fall back to torch.distributed."""
        if not torch.compiler.is_compiling() and not self._fast_kernels_enabled():
            return None
        for fn in self._get_fast_kernels(op_name, process_group):
            out = fn(*args, process_group)
            if out is not None:
                return out
        return None

    def all_reduce_forward(self, tensor: torch.Tensor, process_group) -> torch.Tensor:
        """Sum partial activations across process_group (identity backward in training; supports MoE coalescing and fast kernels at inference)."""
        if dist.get_world_size(process_group) <= 1 or any(process_group in g for g in self._deferred_groups):
            return tensor

        if torch.is_grad_enabled() and tensor.requires_grad:
            target = process_group.group_name if torch.compiler.is_compiling() else process_group
            return _AllReduceForward.apply(tensor, target)

        if self._get_fast_kernels("all_reduce_forward", process_group):
            if torch.compiler.is_compiling():
                # Route through a custom op so torch.compile does not trace into kernel selection or buffer ops.
                return torch.ops.transformers.fast_all_reduce(tensor, process_group.group_name)
            out = self._try_fast_kernel("all_reduce_forward", process_group, tensor)
            if out is not None:
                return out

        target = process_group.group_name if torch.compiler.is_compiling() else process_group
        return _all_reduce_op(tensor, target)

    def all_reduce_backward(self, tensor: torch.Tensor, process_group) -> torch.Tensor:
        """No-op in forward and at inference; sums partial input gradients across process_group during backward."""
        if dist.get_world_size(process_group) <= 1 or not (torch.is_grad_enabled() and tensor.requires_grad):
            return tensor
        target = process_group.group_name if torch.compiler.is_compiling() else process_group
        return _AllReduceBackward.apply(tensor, target)

    def all_to_all(
        self,
        tensor: torch.Tensor,
        output_splits: list[int],
        input_splits: list[int],
        process_group,
    ) -> torch.Tensor:
        """Exchange variable-sized token splits across process_group, always returning a waited tensor safe for custom kernels."""
        if dist.get_world_size(process_group) <= 1:
            return tensor

        out = self._try_fast_kernel("all_to_all", process_group, tensor, output_splits, input_splits)
        if out is not None:
            return out

        # hand the experts the received rows, not the all-to-all's pending result (whose pointer is null until
        # waited on): https://github.com/huggingface/transformers/pull/49421
        if torch.is_grad_enabled() and tensor.requires_grad:
            out = funcol.all_to_all_single_autograd(tensor, output_splits, input_splits, process_group)
            return funcol.wait_tensor(out) if is_torch_greater_or_equal("2.11") else _WaitTensor.apply(out)
        if torch.compiler.is_compiling():
            return funcol.wait_tensor(funcol.all_to_all_single(tensor, output_splits, input_splits, process_group))

        out = tensor.new_empty(sum(output_splits), *tensor.shape[1:])
        dist.all_to_all_single(out, tensor.contiguous(), output_splits, input_splits, group=process_group)
        return out

    def all_gather(self, tensor: torch.Tensor, process_group) -> torch.Tensor:
        """Gather equal-sized slices from every rank in process_group along dim 0."""
        world_size = dist.get_world_size(process_group)
        if world_size <= 1:
            return tensor

        out = self._try_fast_kernel("all_gather", process_group, tensor)
        if out is not None:
            return out

        contiguous = tensor.contiguous()
        if torch.compiler.is_compiling():
            return funcol.wait_tensor(funcol.all_gather_tensor(contiguous, gather_dim=0, group=process_group))

        out = contiguous.new_empty(world_size * contiguous.shape[0], *contiguous.shape[1:])
        dist.all_gather_into_tensor(out, contiguous, group=process_group)
        return out


comms_manager = CommsManager()


if is_torch_available():

    @torch.library.custom_op("transformers::fast_all_reduce", mutates_args=())
    def _fast_all_reduce_op(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
        """Custom op for fast all-reduce kernels so `torch.compile` treats dispatch as a single graph node.

        Avoids tracing runtime kernel selection (e.g. size checks falling back to `torch.distributed`) and
        in-place buffer mutations into the compiled graph, so one graph covers both decode and prefill.
        """
        process_group = comms_manager._process_groups_by_name.get(group_name)
        if process_group is None and hasattr(dist.distributed_c10d, "_resolve_process_group"):
            process_group = dist.distributed_c10d._resolve_process_group(group_name)
        if process_group is not None:
            out = comms_manager._try_fast_kernel("all_reduce_forward", process_group, tensor)
            if out is not None:
                return out
        return _all_reduce_op(tensor.clone(), process_group if process_group is not None else group_name)

    torch.library.register_fake("transformers::fast_all_reduce", lambda tensor, _group_name: torch.empty_like(tensor))


_SYMM_MEM_DTYPES = (torch.bfloat16, torch.float32) if is_torch_available() else ()


class SymmMemAllReduce:
    """Fast-path inference all-reduce over NVLink (NVLS multicast when available, else two-shot P2P)."""

    def __init__(self, process_group, *, max_bytes: int | None = None, device: torch.device | None = None, **_kwargs):
        import torch.distributed._symmetric_memory as symm_mem

        self.group_name = process_group.group_name
        default_max_bytes = 512 * 1024 if dist.get_world_size(process_group) > 4 else 2 * 1024 * 1024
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

    def __call__(self, tensor: torch.Tensor, _process_group=None) -> torch.Tensor | None:
        nbytes = tensor.nbytes
        if (
            self._buffer is None
            or tensor.dtype not in _SYMM_MEM_DTYPES
            or tensor.device != self._buffer.device
            or not (0 < nbytes <= self.max_bytes)
            or nbytes % 4 != 0
        ):
            return None

        view = self._buffer[:nbytes].view(tensor.dtype).view(tensor.shape)
        view.copy_(tensor)
        self._op(view, "sum", self.group_name)
        return view.clone()

    def destroy(self) -> None:
        self._buffer = None
