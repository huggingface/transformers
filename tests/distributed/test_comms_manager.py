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
import contextlib
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from tests.distributed_testing_utils import run_distributed
from tests.models.deepseek_v2.test_modeling_deepseek_v2 import DeepseekV2ModelTester
from transformers import DeepseekV2ForCausalLM
from transformers.distributed import DistributedConfig
from transformers.distributed.comms import CommsManager, SymmMemAllReduce, comms_manager
from transformers.distributed.tensor_parallel import RowwiseParallel
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe
from transformers.testing_utils import TestCasePlus, require_torch_multi_gpu


@contextlib.contextmanager
def _count_all_reduces(mgr: CommsManager = comms_manager):
    calls = [0]

    def spy(_tensor, _group):
        calls[0] += 1
        return None

    mgr.destroy()
    mgr.register("all_reduce_forward", spy)
    try:
        yield calls
    finally:
        mgr.destroy()


# ---------------------------------------------------------------------------
# Distributed workers (top-level functions required by multiprocessing.spawn)
# ---------------------------------------------------------------------------


def _worker_compiled_collectives_autograd(rank):
    pg = dist.group.WORLD
    expected_sum = float(sum(range(1, dist.get_world_size() + 1)))
    mgr = CommsManager()

    # Forward + backward collectives trace cleanly under torch.compile(fullgraph=True).
    compiled = torch.compile(
        lambda x: mgr.all_reduce_forward(mgr.all_reduce_backward(x, pg) * float(rank + 1), pg),
        fullgraph=True,
    )
    x = torch.ones((2, 4), requires_grad=True)
    y = compiled(x)
    y.sum().backward()
    torch.testing.assert_close(y, torch.full_like(y, expected_sum))
    torch.testing.assert_close(x.grad, torch.full_like(x, expected_sum))


def _worker_moe_coalescing_bias_and_compile(rank):
    world_size, hidden = dist.get_world_size(), 16
    chunk = hidden // world_size
    tp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
    ep_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))

    torch.manual_seed(0)
    x = torch.randn(3, hidden)
    moe = nn.Module()
    moe.gate = nn.Linear(hidden, 1, bias=False)
    moe.experts = nn.Module()
    moe.experts._is_hooked = True
    moe.shared_experts = nn.Module()
    moe.shared_experts.down_proj = nn.Linear(hidden, hidden, bias=True)

    with torch.no_grad():
        # Reference output before sharding shared_experts.down_proj in place with RowwiseParallel (rank-0 bias).
        routed_sum = float(sum(range(1, world_size + 1)))
        ref_out = routed_sum + F.sigmoid(moe.gate(x)) * moe.shared_experts.down_proj(x)

        rowwise = RowwiseParallel()
        rowwise.shard_param(moe.shared_experts.down_proj, "weight", tp_mesh)
        rowwise.shard_param(moe.shared_experts.down_proj, "bias", tp_mesh)
        rowwise.install_forward(moe.shared_experts.down_proj, tp_mesh)
        moe.shared_experts.down_proj._is_hooked = True
        moe.forward = lambda h: (
            comms_manager.all_reduce_forward(torch.full_like(h, float(rank + 1)), ep_mesh.get_group())
            + F.sigmoid(moe.gate(h)) * moe.shared_experts.down_proj(h[:, rank * chunk : (rank + 1) * chunk])
        )
        comms_manager._install_moe_coalescing(moe, tp_mesh.get_group(), ep_mesh.get_group())

        # Coalesced MoE compiles to 1 all_reduce node while keeping exact 1x bias and sigmoid gating.
        ar_targets = (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)
        ar_node_counts = []
        compiled = torch.compile(
            moe,
            backend=lambda gm, _: (ar_node_counts.append(sum(n.target in ar_targets for n in gm.graph.nodes)), gm)[1],
            fullgraph=True,
        )
        torch.testing.assert_close(compiled(x), ref_out, atol=1e-5, rtol=1e-5)
        assert ar_node_counts == [1]


def _worker_fast_kernel_compile_fallback_and_scoping(rank):
    pg = dist.group.WORLD
    other_pg = dist.new_group([0, 1])
    expected_sum = float(sum(range(1, dist.get_world_size() + 1)))

    class FakeFastKernel:
        """Fast kernel that only handles tensors up to max_bytes, and only for the group it was built for."""

        max_bytes = 64

        def __init__(self, group):
            self.hits = 0
            self.destroyed = False

        def __call__(self, tensor, group):
            if tensor.nbytes > self.max_bytes:
                return None
            self.hits += 1
            out = tensor.clone()
            dist.all_reduce(out, group=group)
            return out

        def destroy(self):
            self.destroyed = True

    comms_manager.destroy()
    kernel = FakeFastKernel(pg)
    comms_manager.register("all_reduce_forward", kernel, process_group=pg, teardown=kernel.destroy)
    try:
        # 1. torch.compile(fullgraph=True) via transformers::fast_all_reduce: small -> kernel, large -> torch.distributed.
        compiled = torch.compile(lambda t: comms_manager.all_reduce_forward(t, pg), fullgraph=True)
        with torch.no_grad():
            small = torch.full((2, 4), float(rank + 1))  # 32 bytes -> fast kernel
            torch.testing.assert_close(compiled(small), torch.full_like(small, expected_sum))
            assert kernel.hits == 1
            large = torch.full((8, 4), float(rank + 1))  # 128 bytes -> fallback
            torch.testing.assert_close(compiled(large), torch.full_like(large, expected_sum))
            assert kernel.hits == 1

        # 2. The kernel is scoped to pg: another group falls back to torch.distributed and never hits it.
        x = torch.full((2, 4), float(rank + 1))
        with torch.no_grad():
            torch.testing.assert_close(
                comms_manager.all_reduce_forward(x.clone(), other_pg), torch.full_like(x, expected_sum)
            )
            assert kernel.hits == 1

            ar_targets = (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)
            graph_targets = []
            compiled_other = torch.compile(
                lambda t: comms_manager.all_reduce_forward(t, other_pg),
                backend=lambda gm, _: (
                    graph_targets.append([n.target for n in gm.graph.nodes if n.op == "call_function"]),
                    gm,
                )[1],
                fullgraph=True,
            )
            torch.testing.assert_close(compiled_other(x), torch.full_like(x, expected_sum))
            assert kernel.hits == 1
        targets = graph_targets[-1]
        assert any(target in ar_targets for target in targets)
        assert not any("transformers.fast_all_reduce" in str(target) for target in targets)

        # 3. Training tensors bypass the fast kernel so autograd stays exact.
        x_train = torch.full((2, 4), float(rank + 1), requires_grad=True)
        y_train = comms_manager.all_reduce_forward(x_train, pg)
        y_train.sum().backward()
        torch.testing.assert_close(y_train, torch.full_like(y_train, expected_sum))
        torch.testing.assert_close(x_train.grad, torch.ones_like(x_train))
        assert kernel.hits == 1

        # 4. destroy() runs the kernel teardown and clears the registry.
        comms_manager.destroy()
        assert kernel.destroyed is True
        assert not comms_manager._fast_kernels
    finally:
        comms_manager.destroy()


def _worker_symm_mem_kernel(rank):
    torch.cuda.set_device(rank)
    pg, dev = dist.group.WORLD, torch.device(f"cuda:{rank}")
    expected_sum = float(sum(range(1, dist.get_world_size() + 1)))

    def make_tensor(shape, **kwargs):
        return torch.full(shape, float(rank + 1), dtype=torch.bfloat16, device=dev, **kwargs)

    comms_manager.destroy()
    symm = SymmMemAllReduce(pg, max_bytes=64 * 1024, device=dev)
    comms_manager.register("all_reduce_forward", symm, process_group=pg, teardown=symm.destroy)
    try:
        # 1. torch.compile(fullgraph=True) via transformers::fast_all_reduce:
        #    small aligned -> SymmMem, > 64 KiB or unaligned 2-byte -> NCCL fallback.
        compiled = torch.compile(lambda t: comms_manager.all_reduce_forward(t, pg), fullgraph=True)
        with torch.no_grad():
            for shape in ((4, 1024), (64, 1024), (1,)):
                x = make_tensor(shape)
                torch.testing.assert_close(compiled(x), torch.full_like(x, expected_sum))

        # 2. Training tensors bypass SymmMem so autograd stays exact.
        x_train = make_tensor((4, 1024), requires_grad=True)
        y_train = comms_manager.all_reduce_forward(x_train, pg)
        y_train.sum().backward()
        torch.testing.assert_close(y_train, torch.full_like(y_train, expected_sum))
        torch.testing.assert_close(x_train.grad, torch.ones_like(x_train))

        # 3. SymmMem captures and replays cleanly inside a CUDA graph.
        static_in = make_tensor((4, 1024))
        static_out = torch.empty_like(static_in)
        with torch.no_grad():
            static_out.copy_(comms_manager.all_reduce_forward(static_in, pg))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out.copy_(comms_manager.all_reduce_forward(static_in, pg))
            static_in.fill_(float((rank + 1) * 3))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(static_out, torch.full_like(static_out, expected_sum * 3.0))
    finally:
        comms_manager.destroy()
    assert symm._buffer is None and not comms_manager._fast_kernels


def _worker_deepseek_v2_end_to_end(rank, model_dir):
    torch.cuda.set_device(rank)
    world_size, dev = dist.get_world_size(), torch.device(f"cuda:{rank}")
    input_ids = torch.arange(8, device=dev).unsqueeze(0)

    def load(dtype=torch.float32, **dist_kwargs):
        cfg = DistributedConfig(tp_size=world_size, ep_size=world_size, **dist_kwargs)
        return DeepseekV2ForCausalLM.from_pretrained(
            model_dir, distributed_config=cfg, dtype=dtype, attn_implementation="eager"
        )

    with torch.no_grad():
        ref_model = DeepseekV2ForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="eager"
        ).to(dev)
        ref_fp32 = ref_model(input_ids).logits
        ref_bf16 = ref_model.to(torch.bfloat16)(input_ids).logits

        # 1. Default TP=EP=2: MoE coalescing reduces 2 layers from 6 -> 4 all-reduces with exact logits.
        with _count_all_reduces() as calls:
            model = load()
            assert all(layer.mlp.forward.__name__ == "wrapped_forward" for layer in model.model.layers)
            torch.testing.assert_close(model(input_ids).logits, ref_fp32, atol=1e-4, rtol=1e-4)
            assert calls[0] == 4

        # 2. ep_implementation="all_to_all": routed output is already full, so coalescing is skipped.
        model = load(ep_implementation="all_to_all")
        assert all(layer.mlp.forward.__name__ != "wrapped_forward" for layer in model.model.layers)
        torch.testing.assert_close(model(input_ids).logits, ref_fp32, atol=1e-4, rtol=1e-4)

        # 3. tp_all_reduce_implementation="symm_mem": configure() wires SymmMemAllReduce automatically.
        comms_manager.destroy()
        try:
            model = load(dtype=torch.bfloat16, tp_all_reduce_implementation="symm_mem")
            assert any(isinstance(fn, SymmMemAllReduce) for fns in comms_manager._fast_kernels.values() for fn in fns)
            torch.testing.assert_close(model(input_ids).logits, ref_bf16, atol=5e-2, rtol=5e-2)
        finally:
            comms_manager.destroy()


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------


class TestCommsManager(TestCasePlus):
    def test_compiled_collectives_autograd(self):
        """Forward and backward collectives trace under torch.compile(fullgraph=True) with exact gradients."""
        run_distributed(world_size=2, backend="gloo")(_worker_compiled_collectives_autograd)()

    def test_moe_coalescing_guards(self):
        """Coalescing skips blocks with post-combine norms (e.g. post_mlp_layernorm) and deepgemm_megamoe."""
        mgr = CommsManager()
        tiny_cfg = DeepseekV2ModelTester(None).get_config()
        mesh_mgr = SimpleNamespace(get_mesh=lambda _name: SimpleNamespace(get_group=lambda: object()))

        moe = DeepseekV2Moe(tiny_cfg)
        moe.experts._is_hooked = moe.shared_experts.down_proj._is_hooked = True

        # Post-combine norm disqualifies an otherwise linear MoE block.
        moe.post_mlp_layernorm = nn.RMSNorm(tiny_cfg.hidden_size)
        self.assertFalse(mgr._is_coalescable_moe(moe))
        del moe.post_mlp_layernorm

        # MegaMoE runs all_gather (full output) under ep_implementation="auto", so configure() skips coalescing.
        moe.get_experts_implementation = lambda: {"": "deepgemm_megamoe"}
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
        ):
            mgr.configure(moe, mesh_mgr, DistributedConfig(tp_size=2, ep_size=2, ep_implementation="auto"))
        self.assertNotIn("forward", moe.__dict__)

    def test_moe_coalescing_bias_and_compile(self):
        """Coalescing compiles to 1 all_reduce node while keeping exact 1x rank-0 bias and sigmoid gating."""
        run_distributed(world_size=2, backend="gloo")(_worker_moe_coalescing_bias_and_compile)()

    def test_fast_kernel_compile_fallback_and_scoping(self):
        """Fast kernels compile with size fallback, are scoped per group, bypass training, and tear down on destroy."""
        run_distributed(world_size=2, backend="gloo")(_worker_fast_kernel_compile_fallback_and_scoping)()

    def test_configure_loads_hub_all_reduce_kernel(self):
        """configure() loads the Hub kernel named by tp_all_reduce_implementation and registers it per TP group."""
        mgr = CommsManager()
        tp_group = SimpleNamespace(group_name="tp_0")
        mesh_mgr = SimpleNamespace(get_mesh=lambda _name: SimpleNamespace(get_group=lambda: tp_group))
        model = nn.Linear(4, 4)

        class CustomAR:
            def __init__(self, group, *, model):
                self.group, self.model = group, model
                self.destroyed = False

            def destroy(self):
                self.destroyed = True

        fake_module = SimpleNamespace(AllReduceKernel=CustomAR, CustomAR=CustomAR)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("transformers.integrations.hub_kernels.get_kernel", return_value=fake_module) as get_kernel_mock,
        ):
            # Explicit revision and attribute name.
            mgr.configure(
                model,
                mesh_mgr,
                DistributedConfig(tp_size=2, tp_all_reduce_implementation="kernels-community/my-ar@v1:CustomAR"),
            )
            get_kernel_mock.assert_called_once_with("kernels-community/my-ar", revision="v1", version=None)
            kernels = mgr._fast_kernels[("all_reduce_forward", "tp_0")]
            assert len(kernels) == 1 and isinstance(kernels[0], CustomAR)
            assert kernels[0].group is tp_group and kernels[0].model is model
            mgr.destroy()
            assert kernels[0].destroyed is True

            # Default version and default AllReduceKernel attribute.
            get_kernel_mock.reset_mock()
            mgr.configure(
                model, mesh_mgr, DistributedConfig(tp_size=2, tp_all_reduce_implementation="kernels-community/my-ar")
            )
            get_kernel_mock.assert_called_once_with("kernels-community/my-ar", revision=None, version=1)
            assert isinstance(mgr._fast_kernels[("all_reduce_forward", "tp_0")][0], CustomAR)
            mgr.destroy()

            # Not "nccl" and not a Hub repo -> ValueError.
            with self.assertRaises(ValueError):
                mgr.configure(model, mesh_mgr, DistributedConfig(tp_size=2, tp_all_reduce_implementation="not-a-repo"))

    @require_torch_multi_gpu
    def test_symm_mem_kernel(self):
        """SymmMemAllReduce compiles with size/alignment fallback, bypasses training, captures CUDA graphs, and tears down."""
        run_distributed(world_size=2, backend="nccl")(_worker_symm_mem_kernel)()

    @require_torch_multi_gpu
    def test_deepseek_v2_end_to_end(self):
        """DeepseekV2ForCausalLM(TP=EP=2): coalescing (6 -> 4 ARs), all_to_all skip, and symm_mem wiring."""
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            DeepseekV2ForCausalLM(DeepseekV2ModelTester(None).get_config()).save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_worker_deepseek_v2_end_to_end)(tmpdir)
