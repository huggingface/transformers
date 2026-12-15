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
import gc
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
from transformers.distributed.tensor_parallel import AllReduceParallel, EmbeddingParallel, RowwiseParallel
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe
from transformers.testing_utils import TestCasePlus, require_torch_multi_gpu


# The functional collectives `all_reduce` traces to, in either schema (overload packet or default overload).
_FUNCOL_AR_TARGETS = (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)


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
        ar_node_counts = []
        compiled = torch.compile(
            moe,
            backend=lambda gm, _: (
                ar_node_counts.append(sum(n.target in _FUNCOL_AR_TARGETS for n in gm.graph.nodes)),
                gm,
            )[1],
            fullgraph=True,
        )
        torch.testing.assert_close(compiled(x), ref_out, atol=1e-5, rtol=1e-5)
        assert ar_node_counts == [1]


def _worker_compiled_collectives_and_fast_kernel(rank):
    pg, other_pg = dist.group.WORLD, dist.new_group([0, 1])
    expected = float(sum(range(1, dist.get_world_size() + 1)))

    # 1. Forward + backward collectives trace cleanly under torch.compile(fullgraph=True) with exact gradients.
    mgr = CommsManager()
    compiled_autograd = torch.compile(
        lambda x: mgr.all_reduce_forward(mgr.all_reduce_backward(x, pg) * float(rank + 1), pg),
        fullgraph=True,
    )
    x = torch.ones((2, 4), requires_grad=True)
    y = compiled_autograd(x)
    y.sum().backward()
    torch.testing.assert_close(y, torch.full_like(y, expected))
    torch.testing.assert_close(x.grad, torch.full_like(x, expected))

    hits, destroyed = 0, False

    def fake_kernel(tensor, process_group):
        nonlocal hits
        if tensor.nbytes > 64:
            return None
        hits += 1
        out = tensor.clone()
        dist.all_reduce(out, group=process_group)
        return out

    def teardown():
        nonlocal destroyed
        destroyed = True

    comms_manager.destroy()
    comms_manager.register("all_reduce_forward", fake_kernel, process_group=pg, teardown=teardown)
    try:
        # 2. Under torch.compile, small tensors hit the kernel and large ones fall back to torch.distributed.
        compiled = torch.compile(lambda t: comms_manager.all_reduce_forward(t, pg), fullgraph=True)
        with torch.no_grad():
            small = torch.full((2, 4), float(rank + 1))  # 32B -> fast kernel
            large = torch.full((8, 4), float(rank + 1))  # 128B -> fallback
            torch.testing.assert_close(compiled(small), torch.full_like(small, expected))
            assert hits == 1
            torch.testing.assert_close(compiled(large), torch.full_like(large, expected))
            assert hits == 1

        # 3. Another ProcessGroup skips the kernel and compiles to native functional all_reduce.
        seen_targets = []

        def record_graph(gm, _):
            seen_targets.extend(n.target for n in gm.graph.nodes if n.op == "call_function")
            return gm

        compiled_other = torch.compile(
            lambda t: comms_manager.all_reduce_forward(t, other_pg), backend=record_graph, fullgraph=True
        )
        with torch.no_grad():
            torch.testing.assert_close(
                comms_manager.all_reduce_forward(small.clone(), other_pg), torch.full_like(small, expected)
            )
            torch.testing.assert_close(compiled_other(small), torch.full_like(small, expected))
        assert hits == 1
        assert any(t in _FUNCOL_AR_TARGETS for t in seen_targets)
        assert torch.ops.transformers.fast_all_reduce.default not in seen_targets

        # 4. Training tensors bypass the fast kernel so autograd stays exact.
        x_train = small.clone().requires_grad_(True)
        y_train = comms_manager.all_reduce_forward(x_train, pg)
        y_train.sum().backward()
        torch.testing.assert_close(y_train, torch.full_like(y_train, expected))
        torch.testing.assert_close(x_train.grad, torch.ones_like(x_train))
        assert hits == 1

        # 5. AllReduceParallel routes plain tensors through comms_manager (eager + compiled), and global
        #    (process_group=None) fast kernels resolve cleanly under torch.compile.
        tp_mesh = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("tp",))
        style = AllReduceParallel()
        comms_manager.destroy()
        assert destroyed and not comms_manager._fast_kernels
        comms_manager.register("all_reduce_forward", fake_kernel)
        compiled_ar_style = torch.compile(
            lambda t: style.transform_output_post_forward(nn.Identity(), t, tp_mesh), fullgraph=True
        )
        with torch.no_grad():
            torch.testing.assert_close(
                style.transform_output_post_forward(nn.Identity(), small, tp_mesh),
                torch.full_like(small, expected),
            )
            torch.testing.assert_close(compiled_ar_style(small), torch.full_like(small, expected))
        assert hits == 3
    finally:
        comms_manager.destroy()
    assert not comms_manager._fast_kernels


def _worker_symm_mem_and_deepseek_v2_end_to_end(rank, model_dir):
    torch.cuda.set_device(rank)
    pg, dev = dist.group.WORLD, torch.device(f"cuda:{rank}")
    world_size = dist.get_world_size()
    expected_sum = float(sum(range(1, world_size + 1)))
    input_ids = torch.arange(8, device=dev).unsqueeze(0)

    def make_tensor(shape, **kwargs):
        return torch.full(shape, float(rank + 1), dtype=torch.bfloat16, device=dev, **kwargs)

    def load(dtype=torch.float32, **dist_kwargs):
        cfg = DistributedConfig(tp_size=world_size, ep_size=world_size, **dist_kwargs)
        return DeepseekV2ForCausalLM.from_pretrained(
            model_dir, distributed_config=cfg, dtype=dtype, attn_implementation="eager"
        )

    # 1. SymmMemAllReduce: torch.compile(fullgraph=True) via transformers::fast_all_reduce, where
    #    small aligned -> SymmMem, > 64 KiB or unaligned 2-byte -> NCCL fallback.
    comms_manager.destroy()
    symm = SymmMemAllReduce(pg, max_bytes=64 * 1024, device=dev)
    comms_manager.register("all_reduce_forward", symm, process_group=pg, teardown=symm.destroy)
    try:
        compiled = torch.compile(lambda t: comms_manager.all_reduce_forward(t, pg), fullgraph=True)
        with torch.no_grad():
            for shape in ((4, 1024), (64, 1024), (1,)):
                tensor = make_tensor(shape)
                torch.testing.assert_close(compiled(tensor), torch.full_like(tensor, expected_sum))

        # SymmMem captures and replays cleanly inside a CUDA graph.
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

    with torch.no_grad():
        ref_model = DeepseekV2ForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="eager"
        ).to(dev)
        ref_fp32 = ref_model(input_ids).logits
        ref_bf16 = ref_model.to(torch.bfloat16)(input_ids).logits

        # 2. Default TP=EP=2: MoE coalescing reduces 2 layers from 6 -> 4 all-reduces with exact logits.
        with _count_all_reduces() as calls:
            model = load()
            assert all(layer.mlp.forward.__name__ == "wrapped_forward" for layer in model.model.layers)
            torch.testing.assert_close(model(input_ids).logits, ref_fp32, atol=1e-4, rtol=1e-4)
            assert calls[0] == 4

        # 3. tp_all_reduce_implementation="symm_mem": configure() wires SymmMemAllReduce automatically.
        comms_manager.destroy()
        try:
            model = load(dtype=torch.bfloat16, tp_all_reduce_implementation="symm_mem")
            tp_group = model._mesh_manager.get_mesh("tp").get_group()
            assert any(
                isinstance(fn, SymmMemAllReduce)
                for fn in comms_manager._get_fast_kernels("all_reduce_forward", tp_group)
            )
            torch.testing.assert_close(model(input_ids).logits, ref_bf16, atol=5e-2, rtol=5e-2)
        finally:
            comms_manager.destroy()


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------


class TestCommsManager(TestCasePlus):
    def test_moe_coalescing_guards(self):
        """Coalescing skips post-combine norms (e.g. post_mlp_layernorm), deepgemm_megamoe, and "all_to_all" EP."""
        mgr = CommsManager()
        tiny_cfg = DeepseekV2ModelTester(None).get_config()
        mesh_mgr = SimpleNamespace(get_mesh=lambda _name: SimpleNamespace(get_group=lambda: object()))

        moe = DeepseekV2Moe(tiny_cfg)
        moe.experts._is_hooked = moe.shared_experts.down_proj._is_hooked = True

        # Post-combine norm disqualifies an otherwise linear MoE block.
        moe.post_mlp_layernorm = nn.RMSNorm(tiny_cfg.hidden_size)
        self.assertFalse(mgr._is_coalescable_moe(moe))
        del moe.post_mlp_layernorm

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
        ):
            # ep_implementation="all_to_all" returns the full routed output, so there is no all_reduce to coalesce.
            mgr.configure(moe, mesh_mgr, DistributedConfig(tp_size=2, ep_size=2, ep_implementation="all_to_all"))
            self.assertNotIn("forward", moe.__dict__)

            # MegaMoE runs all_gather (full output) under ep_implementation="auto", so configure() skips coalescing.
            moe.get_experts_implementation = lambda: {"": "deepgemm_megamoe"}
            mgr.configure(moe, mesh_mgr, DistributedConfig(tp_size=2, ep_size=2, ep_implementation="auto"))
            self.assertNotIn("forward", moe.__dict__)

    def test_moe_coalescing_bias_and_compile(self):
        """Coalescing compiles to 1 all_reduce node while keeping exact 1x rank-0 bias and sigmoid gating."""
        run_distributed(world_size=2, backend="gloo")(_worker_moe_coalescing_bias_and_compile)()

    def test_compiled_collectives_and_fast_kernel(self):
        """Collectives trace under torch.compile with exact grads; fast kernels fall back by size, scope per group,
        bypass training, and tear down on destroy."""
        run_distributed(world_size=2, backend="gloo")(_worker_compiled_collectives_and_fast_kernel)()

    def test_configure_loads_hub_all_reduce_kernel(self):
        """configure() resolves Hub repo specs, registers the kernel on the TP group, and tears it down."""
        mgr = CommsManager()
        tp_group = SimpleNamespace(group_name="tp_0")
        mesh_mgr = SimpleNamespace(get_mesh=lambda _name: SimpleNamespace(get_group=lambda: tp_group))
        model = nn.Linear(4, 4)

        class FakeKernel:
            def __init__(self, process_group, *, model):
                self.process_group, self.model, self.destroyed = process_group, model, False

            def destroy(self):
                self.destroyed = True

        fake_mod = SimpleNamespace(AllReduceKernel=FakeKernel, CustomAR=FakeKernel)

        def configure(impl: str):
            mgr.configure(model, mesh_mgr, DistributedConfig(tp_size=2, tp_all_reduce_implementation=impl))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("transformers.integrations.hub_kernels.get_kernel", return_value=fake_mod) as mock_get,
        ):
            # Explicit @rev and :AttrName
            configure("kernels-community/my-ar@v1:CustomAR")
            mock_get.assert_called_once_with("kernels-community/my-ar", revision="v1", version=None)
            (kernel,) = mgr._get_fast_kernels("all_reduce_forward", tp_group)
            assert isinstance(kernel, FakeKernel) and kernel.process_group is tp_group and kernel.model is model
            mgr.destroy()
            assert kernel.destroyed

            # Default version=1 and default AllReduceKernel attr
            mock_get.reset_mock()
            configure("kernels-community/my-ar")
            mock_get.assert_called_once_with("kernels-community/my-ar", revision=None, version=1)
            (kernel,) = mgr._get_fast_kernels("all_reduce_forward", tp_group)
            assert isinstance(kernel, FakeKernel)
            mgr.destroy()

            # Built-in Hub kernel alias ("flashinfer" -> "kernels-community/flashinfer-mnnvl")
            mock_get.reset_mock()
            configure("flashinfer")
            mock_get.assert_called_once_with("kernels-community/flashinfer-mnnvl", revision=None, version=1)
            (kernel,) = mgr._get_fast_kernels("all_reduce_forward", tp_group)
            assert isinstance(kernel, FakeKernel)
            mgr.destroy()

            # Invalid spec -> ValueError
            with self.assertRaises(ValueError):
                configure("not-a-repo")

    def test_embedding_parallel_install_forward_disables_compile(self):
        """EmbeddingParallel.install_forward accepts config/mesh_manager kwargs and guards forward from dynamo."""
        emb = nn.Embedding(8, 4)
        style = EmbeddingParallel(shard_dim=0)
        style.install_forward(emb, mesh=SimpleNamespace(), config=SimpleNamespace(), mesh_manager=SimpleNamespace())
        self.assertTrue(getattr(emb.forward, "_torchdynamo_disable", False))

    def test_register_release_and_model_gc_cleanup(self):
        """register() returns an idempotent release() handle, and configure() ties it to model GC."""
        mgr = CommsManager()
        pg = SimpleNamespace(group_name="tp_0")

        # 1. Explicit release() unregisters and tears down once; repeat release() / destroy() are no-ops.
        teardown_calls = [0]
        release = mgr.register(
            "all_reduce_forward",
            lambda t, _pg: t,
            process_group=pg,
            teardown=lambda: teardown_calls.__setitem__(0, teardown_calls[0] + 1),
        )
        self.assertEqual(len(mgr._get_fast_kernels("all_reduce_forward", pg)), 1)
        release()
        release()
        mgr.destroy()
        self.assertEqual(teardown_calls[0], 1)
        self.assertEqual(mgr._get_fast_kernels("all_reduce_forward", pg), ())

        # 2. configure() releases the kernel automatically when model is garbage-collected.
        teardown_calls = [0]

        class FakeKernel:
            def __init__(self, _pg, *, model):
                pass

            def destroy(self):
                teardown_calls[0] += 1

        mesh_mgr = SimpleNamespace(get_mesh=lambda _name: SimpleNamespace(get_group=lambda: pg))
        model = nn.Linear(4, 4)
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "transformers.integrations.hub_kernels.get_kernel",
                return_value=SimpleNamespace(AllReduceKernel=FakeKernel),
            ),
        ):
            mgr.configure(model, mesh_mgr, DistributedConfig(tp_size=2, tp_all_reduce_implementation="org/my-ar"))
        self.assertEqual(len(mgr._get_fast_kernels("all_reduce_forward", pg)), 1)
        del model
        gc.collect()
        self.assertEqual(teardown_calls[0], 1)
        self.assertEqual(mgr._get_fast_kernels("all_reduce_forward", pg), ())
        self.assertEqual(mgr._teardowns, [])

    @require_torch_multi_gpu
    def test_symm_mem_and_deepseek_v2_end_to_end(self):
        """SymmMemAllReduce compiles with size/alignment fallback, captures CUDA graphs, and tears down; then
        DeepseekV2ForCausalLM(TP=EP=2) coalesces 6 -> 4 all-reduces and auto-wires symm_mem."""
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            DeepseekV2ForCausalLM(DeepseekV2ModelTester(None).get_config()).save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_worker_symm_mem_and_deepseek_v2_end_to_end)(tmpdir)
