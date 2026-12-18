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
"""Tests for the built-in experts implementations in `integrations/moe.py`.

Expert parallelism leaves each rank only its own experts, and the router marks the slots it does not own
with a sentinel expert id and a zero routing weight. `batched_mm_experts_forward` clamps those slots into
a real expert to keep the weight gather in bounds, so they have to be kept out of the output and of the
gradient explicitly.
"""

import types
import unittest
from unittest.mock import patch

import torch

from transformers import Qwen3MoeConfig
from transformers.activations import ACT2FN
from transformers.integrations.moe import (
    _DEVICE_STRATEGIES,
    batched_mm_experts_forward,
    get_best_experts_implementation,
    grouped_mm_experts_forward,
)
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts
from transformers.testing_utils import require_torch, require_torch_bf16, require_torch_gpu, torch_device


def make_experts(num_experts, hidden, inter, is_expert_parallel):
    """The attributes `batched_mm_experts_forward` reads off an experts module, with real weights."""
    act_fn = ACT2FN["silu"]

    def apply_gate(gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return act_fn(gate) * up

    return types.SimpleNamespace(
        num_experts=num_experts,
        has_gate=True,
        has_bias=False,
        is_transposed=False,
        act_fn=act_fn,
        _apply_gate=apply_gate,
        gate_up_proj=torch.randn(num_experts, 2 * inter, hidden, device=torch_device),
        gate_up_proj_bias=None,
        down_proj=torch.randn(num_experts, hidden, inter, device=torch_device),
        down_proj_bias=None,
        _is_expert_parallel=is_expert_parallel,
        has_post_expert_norm=False,
    )


NUM_EXPERTS = 4
# Slots (0, 1) and (2, 0) are sentinels: expert id `NUM_EXPERTS`, routing weight 0.
TOP_K_INDEX = [[0, NUM_EXPERTS], [1, 2], [NUM_EXPERTS, 3]]
TOP_K_WEIGHTS = [[0.7, 0.0], [0.4, 0.6], [0.0, 0.9]]


@require_torch
class BatchedMmExpertsForwardTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        # The sentinel slots only exist under expert parallelism, which is also what gates the handling.
        self.experts = make_experts(num_experts=NUM_EXPERTS, hidden=8, inter=16, is_expert_parallel=True)
        self.hidden_states = torch.randn(3, 8, device=torch_device)
        self.top_k_index = torch.tensor(TOP_K_INDEX, device=torch_device)

    def _weights(self, requires_grad=False):
        return torch.tensor(TOP_K_WEIGHTS, device=torch_device, dtype=torch.float32, requires_grad=requires_grad)

    def test_sentinel_slots_get_no_routing_weight_gradient(self):
        top_k_weights = self._weights(requires_grad=True)
        out = batched_mm_experts_forward(self.experts, self.hidden_states, self.top_k_index, top_k_weights)
        out.sum().backward()

        # The clamp leaves a sentinel slot a real expert output, so only the zero weight keeps it out of the
        # forward, and multiplying by zero does not stop the gradient reaching the weight on the other side.
        sentinel = self.top_k_index >= NUM_EXPERTS
        self.assertTrue(torch.all(top_k_weights.grad[sentinel] == 0))
        # The routed slots must still get one, or the assert above would pass on an all-zero gradient.
        self.assertTrue(torch.all(top_k_weights.grad[~sentinel] != 0))

    def test_sentinel_slots_do_not_reach_the_output(self):
        out = batched_mm_experts_forward(self.experts, self.hidden_states, self.top_k_index, self._weights())

        # Which expert a sentinel slot is clamped into cannot matter, so moving it leaves the output alone.
        moved = self.top_k_index.masked_fill(self.top_k_index >= NUM_EXPERTS, NUM_EXPERTS + 1)
        out_moved = batched_mm_experts_forward(self.experts, self.hidden_states, moved, self._weights())
        torch.testing.assert_close(out, out_moved)


@require_torch
class GroupedMmFallbackCompileTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

        self.experts = make_experts(num_experts=NUM_EXPERTS, hidden=8, inter=16, is_expert_parallel=False)
        self.experts.gate_up_proj.requires_grad_(True)
        self.experts.down_proj.requires_grad_(True)

        self.hidden_states = torch.randn(3, 8, device=torch_device, requires_grad=True)
        # Leave experts 1 and 3 empty
        self.top_k_index = torch.tensor([[0, 2], [2, 0], [0, 2]], device=torch_device)
        self.top_k_weights = torch.tensor(
            [[0.7, 0.3], [0.4, 0.6], [0.2, 0.8]],
            device=torch_device,
        )

    def test_forward_backward_fullgraph(self):
        def forward():
            return grouped_mm_experts_forward(
                self.experts,
                self.hidden_states,
                self.top_k_index,
                self.top_k_weights,
            )

        def run(fn):
            self.hidden_states.grad = None
            self.experts.gate_up_proj.grad = None
            self.experts.down_proj.grad = None

            output = fn()
            output.square().sum().backward()  # arbitrary we only want the bwd to be triggered

            return (
                output.detach().clone(),
                self.hidden_states.grad.detach().clone(),
                self.experts.gate_up_proj.grad.detach().clone(),
                self.experts.down_proj.grad.detach().clone(),
            )

        # Force the fallback to be selected
        with patch(
            "transformers.integrations.moe._can_use_grouped_mm",
            new=lambda *args: False,
        ):
            eager_results = run(forward)
            compiled_results = run(torch.compile(forward, fullgraph=True))

        for eager, compiled in zip(eager_results, compiled_results):
            torch.testing.assert_close(compiled, eager, rtol=1e-4, atol=1e-4)

        # Unused experts should have zero gradients
        for grad in compiled_results[2:]:
            self.assertTrue(torch.all(grad[1::2] == 0))

    @require_torch_gpu
    def test_forward_backward_reduce_overhead(self):
        tensors = [self.hidden_states, self.experts.gate_up_proj, self.experts.down_proj]

        def run(fn, top_k_index):
            for tensor in tensors:
                tensor.grad = None
            output = fn(self.experts, self.hidden_states, top_k_index, self.top_k_weights)
            output.square().sum().backward()
            return [output.detach().clone()] + [tensor.grad.clone() for tensor in tensors]

        routings = [self.top_k_index, self.top_k_index.flip(-1), (self.top_k_index + 1) % NUM_EXPERTS]
        compiled = torch.compile(grouped_mm_experts_forward, mode="reduce-overhead")
        for top_k_index in routings * 2:
            expected = run(grouped_mm_experts_forward, top_k_index)
            torch.testing.assert_close(run(compiled, top_k_index), expected, rtol=1e-4, atol=1e-4)

    @require_torch_gpu
    @require_torch_bf16
    @unittest.skipUnless(hasattr(torch.Tag, "cudagraph_unsafe"), "needs torch.Tag.cudagraph_unsafe")
    def test_forward_backward_reduce_overhead_bf16(self):
        # In bf16, compiled `grouped_mm` calls torch's op, which syncs with the host on GPUs without a native kernel
        torch._dynamo.reset()
        experts = make_experts(num_experts=NUM_EXPERTS, hidden=8, inter=16, is_expert_parallel=False)
        experts.gate_up_proj = experts.gate_up_proj.to(torch.bfloat16).requires_grad_()
        experts.down_proj = experts.down_proj.to(torch.bfloat16).requires_grad_()
        hidden_states = self.hidden_states.detach().to(torch.bfloat16).requires_grad_()
        top_k_weights = self.top_k_weights.to(torch.bfloat16)
        tensors = [hidden_states, experts.gate_up_proj, experts.down_proj]

        def run(fn, top_k_index):
            for tensor in tensors:
                tensor.grad = None
            output = fn(experts, hidden_states, top_k_index, top_k_weights)
            output.float().square().sum().backward()
            return [output.detach().clone()] + [tensor.grad.clone() for tensor in tensors]

        routings = [self.top_k_index, self.top_k_index.flip(-1), (self.top_k_index + 1) % NUM_EXPERTS]
        # Compiled in bf16, the results differ from eager by rounding, but CUDA graphs must not change them
        compiled = torch.compile(grouped_mm_experts_forward)
        with_graphs = torch.compile(grouped_mm_experts_forward, mode="reduce-overhead")
        for top_k_index in routings * 2:
            expected = run(compiled, top_k_index)
            torch.testing.assert_close(run(with_graphs, top_k_index), expected)


@require_torch
class AutoExpertsTest(unittest.TestCase):
    """`experts_implementation="auto"` runs `batched_mm` only where its few kernel launches outweigh copying the
    selected experts' weights."""

    def setUp(self):
        # The strategies cache each device's properties, which some tests patch
        for strategy in _DEVICE_STRATEGIES.values():
            strategy.cache_clear()
            self.addCleanup(strategy.cache_clear)

    def best(self, device, num_tokens, hidden_size=16, intermediate_size=32, num_experts=8, dtype=torch.bfloat16):
        config = Qwen3MoeConfig(
            hidden_size=hidden_size,
            moe_intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_experts_per_tok=2,
        )
        with torch.device(device):
            experts = Qwen3MoeExperts(config).to(dtype)
            hidden_states = torch.zeros(num_tokens, hidden_size)
            top_k_index = torch.zeros(num_tokens, 2, dtype=torch.long)
        return get_best_experts_implementation(experts, hidden_states, top_k_index)

    def test_cpu_runs_grouped_mm(self):
        with torch.no_grad():
            self.assertEqual(self.best("cpu", num_tokens=1), "grouped_mm")

    @require_torch_gpu
    def test_gradients_run_grouped_mm(self):
        # `batched_mm`'s backward would keep the copied weights
        self.assertEqual(self.best("cuda", num_tokens=1), "grouped_mm")

    @require_torch_gpu
    def test_capture_runs_batched_mm_when_grouped_mm_syncs(self):
        # torch's grouped matmul syncs on float32 weights on every GPU, which a CUDA graph can't capture: even with
        # gradients, only `batched_mm` can run
        with patch("transformers.integrations.moe.is_cuda_stream_capturing", return_value=True):
            self.assertEqual(self.best("cuda", num_tokens=4, dtype=torch.float32), "batched_mm")

    def test_missing_memory_properties_runs_grouped_mm(self):
        # torch < 2.10 exposes neither the memory clock nor the bus width
        for device_type in ("cuda", "rocm"):
            with (
                self.subTest(device_type=device_type),
                patch("transformers.integrations.moe.get_device_type", return_value=device_type),
                patch("torch.cuda.get_device_properties", return_value=types.SimpleNamespace()),
                patch("torch.cuda.get_device_capability", return_value=(9, 0)),
                torch.no_grad(),
            ):
                self.assertEqual(self.best("meta", num_tokens=1), "grouped_mm")

    def test_xpu_decode_runs_batched_mm(self):
        # XPU reports its memory clock in MHz: read as kHz, the bandwidth would be 1000x too low to ever copy experts
        properties = types.SimpleNamespace(memory_clock_rate=2375, memory_bus_width=192)
        with (
            patch("transformers.integrations.moe.get_device_type", return_value="xpu"),
            patch("torch.xpu.get_device_properties", return_value=properties),
            torch.no_grad(),
        ):
            best = self.best("meta", num_tokens=1, hidden_size=1024, intermediate_size=512, num_experts=64)
        self.assertEqual(best, "batched_mm")

    @require_torch_gpu
    def test_large_experts_run_grouped_mm(self):
        # Mixtral-8x7B-sized experts (352 MB each in bf16): at 16 tokens, `batched_mm` would copy ~11 GB per layer
        with torch.no_grad():
            best = self.best("cuda", num_tokens=16, hidden_size=4096, intermediate_size=14336, num_experts=2)
        self.assertEqual(best, "grouped_mm")
