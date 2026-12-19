# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
import math
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from parameterized import parameterized

from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, LlamaModel
from transformers.distributed import DistributedConfig, tensor_parallel
from transformers.distributed.sharding_utils import DtensorShardOperation
from transformers.distributed.tensor_parallel import (
    ALL_PARALLEL_STYLES,
    ColwiseParallel,
    PackedColwiseParallel,
    PackedRowwiseParallel,
    RowwiseParallel,
    _resolve_module_config,
    apply_tensor_parallelism,
    get_kv_heads_per_rank,
)
from transformers.distributed.utils import TransformersDeviceMesh
from transformers.testing_utils import (
    TestCasePlus,
    is_tensor_parallel_test,
    require_kernels,
    require_torch_non_single_accelerator,
)

from ..distributed_testing_utils import run_distributed


def _tiny_llama_config(**kwargs):
    return LlamaConfig(
        vocab_size=99,
        hidden_size=32,
        intermediate_size=37,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        **kwargs,
    )


def _test_checkpoint_with_both_tied_keys_impl(_rank, model_path, equal):
    model_tp = LlamaForCausalLM.from_pretrained(
        model_path, distributed_config=DistributedConfig(tp_size=dist.get_world_size())
    )
    model = LlamaForCausalLM.from_pretrained(model_path).to(model_tp.device)
    assert ("lm_head.weight" in model_tp.all_tied_weights_keys) == equal
    assert model_tp.all_tied_weights_keys == model.all_tied_weights_keys

    input_ids = torch.arange(10, device=model_tp.device)[None]
    with torch.no_grad():
        torch.testing.assert_close(model_tp(input_ids).logits.cpu(), model(input_ids).logits.cpu())


def _test_tied_keys_sharded_differently_impl(_rank, model_path):
    distributed_config = DistributedConfig(tp_size=dist.get_world_size(), tp_plan={"lm_head": "replicate"})
    model_tp = LlamaForCausalLM.from_pretrained(model_path, distributed_config=distributed_config)
    model = LlamaForCausalLM.from_pretrained(model_path).to(model_tp.device)
    assert "lm_head.weight" in model.all_tied_weights_keys
    assert "lm_head.weight" not in model_tp.all_tied_weights_keys

    input_ids = torch.arange(10, device=model_tp.device)[None]
    with torch.no_grad():
        torch.testing.assert_close(model_tp(input_ids).logits.cpu(), model(input_ids).logits.cpu())


def _test_norm_grad_impl(_rank, model_id):
    distributed_config = DistributedConfig(tp_size=dist.get_world_size())
    input_ids = torch.arange(16)[None]

    model = AutoModelForCausalLM.from_pretrained(model_id, use_kernels=False, dtype=torch.float32)
    model.train()
    model(input_ids, labels=input_ids).loss.backward()
    grad = model.model.layers[0].self_attn.q_norm.weight.grad

    for use_kernels in (False, True):
        model_tp = AutoModelForCausalLM.from_pretrained(
            model_id, distributed_config=distributed_config, use_kernels=use_kernels, dtype=torch.float32
        )
        model_tp.train()
        model_tp(input_ids.to(model_tp.device), labels=input_ids.to(model_tp.device)).loss.backward()
        grad_tp = model_tp.model.layers[0].self_attn.q_norm.weight.grad

        torch.testing.assert_close(grad_tp.cpu(), grad, rtol=1e-4, atol=1e-6, msg=f"{use_kernels=}")


def _test_unit_gqa_static_cache_prefill_decode_impl(_rank, model_path):
    from transformers import StaticCache

    tp_plan = {
        "model.layers.*.self_attn.q_proj": "unit_colwise",
        "model.layers.*.self_attn.k_proj": "unit_colwise",
        "model.layers.*.self_attn.v_proj": "unit_colwise",
        "model.layers.*.self_attn.o_proj": "unit_rowwise",
    }
    model_tp = LlamaForCausalLM.from_pretrained(
        model_path,
        attn_implementation="sdpa",
        dtype=torch.float32,
        use_kernels=False,
        distributed_config=DistributedConfig(tp_size=dist.get_world_size(), tp_plan=tp_plan),
    )
    model_tp.eval()
    model_ref = LlamaForCausalLM.from_pretrained(
        model_path,
        attn_implementation="sdpa",
        dtype=torch.float32,
        use_kernels=False,
    ).to(model_tp.device)
    model_ref.eval()

    # StaticCache.early_initialization must allocate 1 KV head per rank (2 // gcd(2, 4) = 1).
    num_heads, head_dim = model_tp._get_static_cache_init_shape()
    assert num_heads == 1 and head_dim == model_tp.config.head_dim
    cache_tp = StaticCache(config=model_tp.config, max_cache_len=16)
    cache_tp.early_initialization(
        batch_size=1,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device=model_tp.device,
    )
    assert cache_tp.layers[0].keys.shape[1] == 1

    cache_ref = StaticCache(config=model_ref.config, max_cache_len=16)

    prompt = torch.tensor([[1, 5, 9, 13, 17]], device=model_tp.device)
    next_token = torch.tensor([[21]], device=model_tp.device)

    with torch.no_grad():
        # Prefill (q_len=5)
        out_tp_prefill = model_tp(prompt, past_key_values=cache_tp, use_cache=True)
        out_ref_prefill = model_ref(prompt, past_key_values=cache_ref, use_cache=True)
        torch.testing.assert_close(out_tp_prefill.logits.cpu(), out_ref_prefill.logits.cpu(), rtol=1e-4, atol=1e-5)

        # Decode (q_len=1)
        out_tp_decode = model_tp(next_token, past_key_values=cache_tp, use_cache=True)
        out_ref_decode = model_ref(next_token, past_key_values=cache_ref, use_cache=True)
        torch.testing.assert_close(out_tp_decode.logits.cpu(), out_ref_decode.logits.cpu(), rtol=1e-4, atol=1e-5)


@is_tensor_parallel_test
class TestTensorParallelProperties(TestCasePlus):
    def test_tp_plan_property_setter_getter(self):
        """Test that tp_plan property can be set and retrieved correctly."""
        model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")

        # Test setting empty plan
        model.tp_plan = {}
        self.assertEqual(model.tp_plan, {})

        # Test setting a valid plan
        valid_plan = {"model.layers.*.self_attn.q_proj": "colwise"}
        model.tp_plan = valid_plan
        self.assertEqual(model.tp_plan, valid_plan)

        # Test updating the plan
        model.tp_plan.update({"model.layers.*.self_attn.k_proj": "colwise"})
        expected_plan = {"model.layers.*.self_attn.q_proj": "colwise", "model.layers.*.self_attn.k_proj": "colwise"}
        self.assertEqual(model.tp_plan, expected_plan)

        # Test overriding existing entry
        model.tp_plan.update({"model.layers.*.self_attn.q_proj": "rowwise"})
        expected_plan = {
            "model.layers.*.self_attn.q_proj": "rowwise",
            "model.layers.*.self_attn.k_proj": "colwise",
        }
        self.assertEqual(model.tp_plan, expected_plan)

    def test_tp_plan_validation_invalid_style(self):
        """Test that invalid parallel styles are rejected."""
        model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")

        invalid_plan = {
            "layers.*.self_attn.q_proj": "invalid_style",
            "layers.*.self_attn.k_proj": "another_invalid_style",
        }
        with self.assertRaises(ValueError) as context:
            model.tp_plan = invalid_plan

        error_message = str(context.exception)
        for style in invalid_plan.values():
            self.assertIn(repr(style), error_message)
        self.assertIn("Supported styles are", error_message)

    def test_apply_tensor_parallelism_reports_all_invalid_styles(self):
        model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")
        tp_plan = {
            "first_layer": "invalid_style",
            "second_layer": "another_invalid_style",
        }

        with self.assertRaises(ValueError) as context:
            model._validate_parallel_plan(tp_plan, ALL_PARALLEL_STYLES, "tp_plan")

        error_message = str(context.exception)
        self.assertIn("'invalid_style'", error_message)
        self.assertIn("'another_invalid_style'", error_message)

    def test_tp_plan_validation_nonexistent_layer_warning(self):
        """Test that warnings are issued for non-existent layer patterns."""

        model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")

        with self.assertLogs("transformers.distributed.mixin", level="WARNING") as logs:
            model.tp_plan = {"nonexistent.*.layer": "colwise"}
        self.assertIn("`tp_plan` rules ['nonexistent.*.layer'] match nothing in LlamaForCausalLM", logs.output[0])

    def test_tp_plan_valid_layer_patterns(self):
        """Test that valid layer patterns are accepted without warnings."""
        model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")

        # Test valid layer patterns that should match the model structure
        valid_plans = [
            {"model.layers.*.self_attn.q_proj": "colwise"},
            {"model.layers.*.self_attn.k_proj": "rowwise"},
            {"model.layers.*.mlp.gate_proj": "colwise"},
        ]

        for plan in valid_plans:
            with self.assertNoLogs("transformers.distributed.mixin", level="WARNING"):
                model.tp_plan = plan

        # Verify the final plan was set correctly
        self.assertEqual(model.tp_plan, valid_plans[-1])

    def test_tp_plan_none_handling(self):
        """Test that None values are handled correctly."""
        model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")

        # Test setting None
        model.tp_plan = None
        self.assertEqual(model.tp_plan, {})

        # Test setting a plan after None
        model.tp_plan = {"model.layers.*.self_attn.q_proj": "colwise"}
        self.assertEqual(model.tp_plan, {"model.layers.*.self_attn.q_proj": "colwise"})

    def test_post_init_keeps_class_level_plans(self):
        """Class-level plans (e.g. `lm_head` on ForCausalLM classes) must survive post_init alongside the base model plan."""
        model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")

        self.assertIn("lm_head", model._tp_plan)
        self.assertIn("model.layers.*.self_attn.q_proj", model._tp_plan)
        self.assertIn("lm_head", model._pp_plan)
        # The merge must not have mutated the class attribute shared by all instances
        self.assertEqual(set(type(model)._tp_plan), {"lm_head"})

    def test_get_kv_heads_per_rank(self):
        """The KV heads are sharded only when the plan splits the (possibly fused) key projection by column."""
        experts = {"layers.*.mlp.experts.gate_up_proj": "packed_colwise"}
        for plan, expected in (
            ({}, 4),
            (experts, 4),
            ({"layers.*.self_attn.k_proj": "colwise_gather_output"}, 4),
            ({"layers.*.self_attn.qkv_proj": "colwise_gather_output"}, 4),
            ({"layers.*.self_attn.k_proj": "colwise", **experts}, 2),
            ({"layers.*.attention.query_key_value": "colwise"}, 2),
        ):
            self.assertEqual(get_kv_heads_per_rank(plan, 4, tp_size=2), expected, plan)

        sharded = {"layers.*.self_attn.k_proj": "colwise"}
        self.assertEqual(get_kv_heads_per_rank(sharded, [4, 8], tp_size=2), [2, 4])
        self.assertIsNone(get_kv_heads_per_rank(sharded, 3, tp_size=2))
        self.assertIsNone(get_kv_heads_per_rank(sharded, 2, tp_size=4))
        self.assertEqual(get_kv_heads_per_rank(sharded, 4, tp_size=4), 1)

        unit_sharded = {"layers.*.self_attn.k_proj": "unit_colwise"}
        for num_heads, tp_size, expected in (
            (2, 4, 1),
            (1, 4, 1),
            (4, 4, 1),
            (8, 4, 2),
            (6, 4, 3),
            ([2, 2, 2], 4, [1, 1, 1]),
            ([8, 1], 4, [2, 1]),
        ):
            self.assertEqual(get_kv_heads_per_rank(unit_sharded, num_heads, tp_size=tp_size), expected)


def _test_unit_gqa_static_cache_prefill_decode_impl(_rank, model_path):
    from transformers import StaticCache

    tp_plan = {
        "model.layers.*.self_attn.q_proj": "unit_colwise",
        "model.layers.*.self_attn.k_proj": "unit_colwise",
        "model.layers.*.self_attn.v_proj": "unit_colwise",
        "model.layers.*.self_attn.o_proj": "unit_rowwise",
    }
    model_tp = LlamaForCausalLM.from_pretrained(
        model_path,
        attn_implementation="sdpa",
        dtype=torch.float32,
        use_kernels=False,
        distributed_config=DistributedConfig(tp_size=dist.get_world_size(), tp_plan=tp_plan),
    )
    model_tp.eval()
    model_ref = LlamaForCausalLM.from_pretrained(
        model_path,
        attn_implementation="sdpa",
        dtype=torch.float32,
        use_kernels=False,
    ).to(model_tp.device)
    model_ref.eval()

    # StaticCache.early_initialization must allocate 1 KV head per rank (2 // gcd(2, 4) = 1).
    num_heads, head_dim = model_tp._get_static_cache_init_shape()
    assert num_heads == 1 and head_dim == model_tp.config.head_dim
    cache_tp = StaticCache(config=model_tp.config, max_cache_len=16)
    cache_tp.early_initialization(
        batch_size=1,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device=model_tp.device,
    )
    assert cache_tp.layers[0].keys.shape[1] == 1

    cache_ref = StaticCache(config=model_ref.config, max_cache_len=16)

    prompt = torch.tensor([[1, 5, 9, 13, 17]], device=model_tp.device)
    next_token = torch.tensor([[21]], device=model_tp.device)

    with torch.no_grad():
        # Prefill (q_len=5)
        out_tp_prefill = model_tp(prompt, past_key_values=cache_tp, use_cache=True)
        out_ref_prefill = model_ref(prompt, past_key_values=cache_ref, use_cache=True)
        torch.testing.assert_close(out_tp_prefill.logits.cpu(), out_ref_prefill.logits.cpu(), rtol=1e-4, atol=1e-5)

        # Decode (q_len=1)
        out_tp_decode = model_tp(next_token, past_key_values=cache_tp, use_cache=True)
        out_ref_decode = model_ref(next_token, past_key_values=cache_ref, use_cache=True)
        torch.testing.assert_close(out_tp_decode.logits.cpu(), out_ref_decode.logits.cpu(), rtol=1e-4, atol=1e-5)


@is_tensor_parallel_test
class TestTensorParallelLayer(TestCasePlus):
    class MockDeviceMesh:
        def __init__(self, world_size, rank):
            self.world_size = world_size
            self.rank = rank
            self.shape = (world_size,)
            self.ndim = 1

        def size(self):
            return self.world_size

        def get_local_rank(self):
            return self.rank

    def _get_parameter_placements(self, module, style, mesh=None):
        placements = {}
        mesh = object() if mesh is None else mesh
        with patch.object(
            tensor_parallel, "distribute_tensor", side_effect=lambda tensor, *args, **kwargs: tensor
        ) as distribute:
            for parameter_name in list(module._parameters):
                style.shard_param(module, parameter_name, mesh)
                placements[parameter_name] = distribute.call_args.args[2][0]

        return placements

    def _get_local_shape(self, global_shape, placement, world_size, rank):
        if placement.is_replicate():
            return tuple(global_shape)

        shard_dim = placement.dim
        local_size, _ = placement._local_shard_size_and_offset(global_shape[shard_dim], world_size, rank)
        local_shape = list(global_shape)
        local_shape[shard_dim] = local_size
        return tuple(local_shape)

    def _make_dtensor_shard_op(self, mesh, placement, param_shape, local_shape):
        op = object.__new__(DtensorShardOperation)
        op.device_mesh = mesh
        op.placements = (placement,)
        op.param_ndim = len(param_shape)
        op._axis0_offset = 0
        op._axis0_local_size = local_shape[0]
        op._axis0_size = param_shape[0]
        return op

    def test_colwise_uneven_local_shapes(self):
        module = torch.nn.Module()
        module.register_parameter("weight", torch.nn.Parameter(torch.empty(10, 32)))
        module.register_parameter("bias", torch.nn.Parameter(torch.empty(10)))
        placements = self._get_parameter_placements(module, ColwiseParallel())
        expected_local_sizes = (4, 4, 2)

        for rank, expected_size in enumerate(expected_local_sizes):
            weight_shape = self._get_local_shape((10, 32), placements["weight"], world_size=3, rank=rank)
            bias_shape = self._get_local_shape((10,), placements["bias"], world_size=3, rank=rank)

            self.assertEqual(weight_shape, (expected_size, 32))
            self.assertEqual(bias_shape, (expected_size,))

    def test_rowwise_uneven_local_shapes(self):
        module = torch.nn.Module()
        module.register_parameter("weight", torch.nn.Parameter(torch.empty(32, 10)))
        module.register_parameter("bias", torch.nn.Parameter(torch.empty(10)))
        placements = self._get_parameter_placements(module, RowwiseParallel())
        expected_local_sizes = (4, 4, 2)

        for rank, expected_size in enumerate(expected_local_sizes):
            weight_shape = self._get_local_shape((32, 10), placements["weight"], world_size=3, rank=rank)
            bias_shape = self._get_local_shape((10,), placements["bias"], world_size=3, rank=rank)

            self.assertEqual(weight_shape, (32, expected_size))
            self.assertEqual(bias_shape, (10,))

    def test_linear_styles_reject_embedding(self):
        for style in ("colwise", "rowwise"):
            with self.subTest(style=style):
                with self.assertRaises(ValueError) as context:
                    ALL_PARALLEL_STYLES[style].install_forward(torch.nn.Embedding(8, 16), mesh=None)
                self.assertIn("linear layers", str(context.exception))

    def test_embedding_uneven_local_shapes(self):
        rowwise = self._get_parameter_placements(torch.nn.Embedding(10, 10), ALL_PARALLEL_STYLES["embedding_rowwise"])
        colwise = self._get_parameter_placements(torch.nn.Embedding(10, 10), ALL_PARALLEL_STYLES["embedding_colwise"])

        expected_local_sizes = (4, 4, 2)
        for rank, expected_size in enumerate(expected_local_sizes):
            rowwise_shape = self._get_local_shape((10, 10), rowwise["weight"], world_size=3, rank=rank)
            colwise_shape = self._get_local_shape((10, 10), colwise["weight"], world_size=3, rank=rank)
            self.assertEqual(rowwise_shape, (expected_size, 10))
            self.assertEqual(colwise_shape, (10, expected_size))

    def test_shard_tensor_shape_consistency(self):
        world_size = 4
        cases = {
            "colwise": {
                "module": torch.nn.Linear(32, 16),
                "style": ColwiseParallel(),
                "expected_shapes": {"weight": (4, 32), "bias": (4,)},
            },
            "colwise_gather_output": {
                "module": torch.nn.Linear(32, 16),
                "style": ALL_PARALLEL_STYLES["colwise_gather_output"],
                "expected_shapes": {"weight": (4, 32), "bias": (4,)},
            },
            "rowwise": {
                "module": torch.nn.Linear(32, 16),
                "style": RowwiseParallel(),
                "expected_shapes": {"weight": (16, 8), "bias": (16,)},
            },
            "embedding_rowwise": {
                "module": torch.nn.Embedding(32, 16),
                "style": ALL_PARALLEL_STYLES["embedding_rowwise"],
                "expected_shapes": {"weight": (8, 16)},
            },
            "embedding_colwise": {
                "module": torch.nn.Embedding(32, 16),
                "style": ALL_PARALLEL_STYLES["embedding_colwise"],
                "expected_shapes": {"weight": (32, 4)},
            },
        }

        for case_name, case in cases.items():
            module = case["module"]
            placements = self._get_parameter_placements(module, case["style"])

            for parameter_name, expected_shape in case["expected_shapes"].items():
                global_shape = module._parameters[parameter_name].shape
                placement = placements[parameter_name]

                for rank in range(world_size):
                    with self.subTest(case=case_name, parameter=parameter_name, rank=rank):
                        local_shape = self._get_local_shape(global_shape, placement, world_size, rank)
                        self.assertEqual(local_shape, expected_shape)

    def test_packed_colwise_packed_and_unpacked_shapes(self):
        module = torch.nn.Module()
        module.register_parameter("weight", torch.nn.Parameter(torch.empty(2, 16, 64)))
        placement = self._get_parameter_placements(module, PackedColwiseParallel())["weight"]
        packed = torch.randn(2, 16, 64)
        unpacked_expert = torch.randn(16, 64)

        self.assertEqual(placement.dim, 1)
        self.assertEqual(placement.split_factor, 2)
        for rank in range(2):
            mesh = self.MockDeviceMesh(world_size=2, rank=rank)
            op = self._make_dtensor_shard_op(mesh, placement, param_shape=(2, 16, 64), local_shape=(2, 8, 64))

            self.assertEqual(op.shard_tensor(packed).shape, (2, 8, 64))
            self.assertEqual(op.shard_tensor(unpacked_expert, tensor_idx=0).shape, (8, 64))

    def test_packed_rowwise_packed_and_unpacked_shapes(self):
        module = torch.nn.Module()
        module.register_parameter("weight", torch.nn.Parameter(torch.empty(16, 64)))
        placement = self._get_parameter_placements(module, PackedRowwiseParallel())["weight"]
        packed = torch.randn(16, 64)
        unpacked = torch.randn(16, 32)

        self.assertEqual(placement.dim, -1)
        self.assertEqual(placement.split_factor, 2)
        for rank in range(2):
            mesh = self.MockDeviceMesh(world_size=2, rank=rank)
            op = self._make_dtensor_shard_op(mesh, placement, param_shape=(16, 64), local_shape=(16, 32))

            self.assertEqual(op.shard_tensor(packed).shape, (16, 32))
            self.assertEqual(op.shard_tensor(unpacked).shape, (16, 16))

    def test_sharding_does_not_create_unrelated_module_attributes(self):
        styles = (ColwiseParallel(), RowwiseParallel())

        for style in styles:
            with self.subTest(style=type(style).__name__):
                module = torch.nn.Module()
                module.random_attr = 123
                module.register_parameter("weight", torch.nn.Parameter(torch.empty(8, 16, 32)))

                self._get_parameter_placements(module, style, self.MockDeviceMesh(world_size=4, rank=0))

                self.assertEqual(module.random_attr, 123)
                self.assertFalse(hasattr(module, "num_experts"))

    @require_kernels
    @require_torch_non_single_accelerator
    def test_norm_grad_with_and_without_kernels(self):
        """A per-head norm only sees its rank's heads, so the ranks' gradients of its weight are summed. Kernels
        replace the norm's `forward` after the model is loaded: the sum must still happen."""
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        run_distributed(world_size=2)(_test_norm_grad_impl)(model_id)


def _test_unit_gqa_static_cache_prefill_decode_impl(_rank, model_path):
    from transformers import StaticCache

    tp_plan = {
        "model.layers.*.self_attn.q_proj": "unit_colwise",
        "model.layers.*.self_attn.k_proj": "unit_colwise",
        "model.layers.*.self_attn.v_proj": "unit_colwise",
        "model.layers.*.self_attn.o_proj": "unit_rowwise",
    }
    model_tp = LlamaForCausalLM.from_pretrained(
        model_path,
        attn_implementation="sdpa",
        dtype=torch.float32,
        use_kernels=False,
        distributed_config=DistributedConfig(tp_size=dist.get_world_size(), tp_plan=tp_plan),
    )
    model_tp.eval()
    model_ref = LlamaForCausalLM.from_pretrained(
        model_path,
        attn_implementation="sdpa",
        dtype=torch.float32,
        use_kernels=False,
    ).to(model_tp.device)
    model_ref.eval()

    # StaticCache.early_initialization must allocate 1 KV head per rank (2 // gcd(2, 4) = 1).
    num_heads, head_dim = model_tp._get_static_cache_init_shape()
    assert num_heads == 1 and head_dim == model_tp.config.head_dim
    cache_tp = StaticCache(config=model_tp.config, max_cache_len=16)
    cache_tp.early_initialization(
        batch_size=1,
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=torch.float32,
        device=model_tp.device,
    )
    assert cache_tp.layers[0].keys.shape[1] == 1

    cache_ref = StaticCache(config=model_ref.config, max_cache_len=16)

    prompt = torch.tensor([[1, 5, 9, 13, 17]], device=model_tp.device)
    next_token = torch.tensor([[21]], device=model_tp.device)

    with torch.no_grad():
        # Prefill (q_len=5)
        out_tp_prefill = model_tp(prompt, past_key_values=cache_tp, use_cache=True)
        out_ref_prefill = model_ref(prompt, past_key_values=cache_ref, use_cache=True)
        torch.testing.assert_close(out_tp_prefill.logits.cpu(), out_ref_prefill.logits.cpu(), rtol=1e-4, atol=1e-5)

        # Decode (q_len=1)
        out_tp_decode = model_tp(next_token, past_key_values=cache_tp, use_cache=True)
        out_ref_decode = model_ref(next_token, past_key_values=cache_ref, use_cache=True)
        torch.testing.assert_close(out_tp_decode.logits.cpu(), out_ref_decode.logits.cpu(), rtol=1e-4, atol=1e-5)


@is_tensor_parallel_test
class TestUnitParallel(TestCasePlus):
    """`unit_colwise`/`unit_rowwise` must give every rank whole heads, and never split one."""

    HEAD_DIM = 8
    HIDDEN = 64

    class FakeMesh:
        """Enough of a DeviceMesh for `get_unit_mesh` to reshape, with no process groups."""

        def __init__(self, ranks, rank=0):
            self.mesh, self.rank = ranks, rank
            self.device_type, self.mesh_dim_names = "cpu", None
            self.ndim = ranks.ndim

        def size(self):
            return int(self.mesh.numel())

        def get_local_rank(self):
            return self.rank

        def __getitem__(self, dims):
            return self

    def _manager(self, world_size):
        """A `TransformersDeviceMesh` whose `tp` mesh is fake, and whose unit meshes are fake too."""
        return TransformersDeviceMesh(self.FakeMesh(torch.arange(world_size)), None)

    def _fake_device_mesh(self):
        return patch(
            "torch.distributed.device_mesh.DeviceMesh",
            lambda device_type, mesh, mesh_dim_names=None: self.FakeMesh(mesh),
        )

    def _attention(self, num_heads, num_key_value_heads):
        """A real attention layer from a one-layer Llama, plus the config the unit styles read."""
        config = LlamaConfig(
            hidden_size=num_heads * self.HEAD_DIM,
            intermediate_size=2 * num_heads * self.HEAD_DIM,
            num_hidden_layers=1,
            num_attention_heads=num_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=self.HEAD_DIM,
            vocab_size=32,
        )
        attention = LlamaModel(config).layers[0].self_attn
        return attention, config

    def _shard(self, module, name, style, manager, config):
        """Shard one projection, returning the placements it asked for."""
        with (
            self._fake_device_mesh(),
            patch.object(
                tensor_parallel, "distribute_tensor", side_effect=lambda tensor, *a, **kw: tensor
            ) as distribute,
        ):
            style.shard_param(module, name, manager.get_mesh("tp"), config=config, mesh_manager=manager)
            return distribute.call_args.args[2]

    @parameterized.expand(
        [
            (2, 2, 4),  # fewer heads than ranks -> replicated
            (6, 6, 4),  # heads do not divide the world
            (7, 7, 4),  # coprime -> fully replicated
            (8, 8, 4),  # exact fit, no replication
            (12, 12, 8),
            (2, 2, 8),
            (32, 8, 8),  # GQA
            (32, 8, 16),  # GQA, more ranks than kv heads
            (8, 1, 4),  # MQA
        ]
    )
    def test_every_rank_owns_whole_heads(self, num_heads, num_key_value_heads, world_size):
        manager = self._manager(world_size)
        with self._fake_device_mesh():
            for units in (num_heads, num_key_value_heads):
                groups, replicas = manager.get_unit_mesh(units).mesh.shape
                self.assertEqual(groups * replicas, world_size, "the mesh must cover every rank")
                self.assertEqual(groups, math.gcd(units, world_size), "replication must be the least possible")
                self.assertEqual(units % groups, 0, "a head may not be split across ranks")
                self.assertGreaterEqual(units // groups, 1, "no rank may be left without a head")

    @parameterized.expand([(2, 2, 4), (6, 6, 4), (8, 8, 4), (32, 8, 8), (32, 8, 16), (8, 1, 4)])
    def test_projections_are_sharded_on_the_head_axis(self, num_heads, num_key_value_heads, world_size):
        attention, config = self._attention(num_heads, num_key_value_heads)
        manager = self._manager(world_size)
        colwise, rowwise = ALL_PARALLEL_STYLES["unit_colwise"], ALL_PARALLEL_STYLES["unit_rowwise"]

        for name, units in (("q_proj", num_heads), ("k_proj", num_key_value_heads), ("v_proj", num_key_value_heads)):
            proj = getattr(attention, name)
            placements = self._shard(proj, "weight", colwise, manager, config)
            groups = math.gcd(units, world_size)
            self.assertEqual(placements[0].dim, 0, f"{name} shards its output features")
            self.assertTrue(placements[1].is_replicate(), f"{name} replicates along the second axis")
            self.assertEqual(proj.weight.shape[0] // groups % self.HEAD_DIM, 0, f"{name} split a head")

        placements = self._shard(attention.o_proj, "weight", rowwise, manager, config)
        self.assertEqual(placements[0].dim, 1, "o_proj shards its input features")
        self.assertTrue(placements[1].is_replicate())
        self.assertEqual(attention.o_proj.weight.shape[1] // math.gcd(num_heads, world_size) % self.HEAD_DIM, 0)

    @parameterized.expand([(2, 4), (6, 4), (8, 4), (12, 8), (32, 16)])
    def test_colwise_and_rowwise_agree_on_the_mesh(self, num_heads, world_size):
        """o_proj consumes q_proj's output, so the two must land on the same unit mesh."""
        attention, config = self._attention(num_heads, num_heads)
        manager = self._manager(world_size)
        self._shard(attention.q_proj, "weight", ALL_PARALLEL_STYLES["unit_colwise"], manager, config)
        self._shard(attention.o_proj, "weight", ALL_PARALLEL_STYLES["unit_rowwise"], manager, config)
        self.assertIs(attention.q_proj._unit_mesh, attention.o_proj._unit_mesh, "the unit mesh is built once")

    def test_resolve_module_config_and_apply_tp_composite_model(self):
        """Composite multimodal models must resolve each tower's own config (e.g. vision_config vs text_config)."""
        text_cfg = SimpleNamespace(head_dim=256, num_attention_heads=8, hidden_size=2048)
        vision_cfg = SimpleNamespace(head_dim=128, num_attention_heads=10, hidden_size=1280)
        composite_cfg = SimpleNamespace(
            sub_configs={"text_config": text_cfg, "vision_config": vision_cfg},
            get_text_config=lambda: text_cfg,
        )

        vision_tower = torch.nn.Module()
        vision_tower.config = vision_cfg
        vision_tower.q_proj = torch.nn.Linear(1280, 10 * 128, bias=False)
        vision_tower.o_proj = torch.nn.Linear(10 * 128, 1280, bias=False)

        language_model = torch.nn.Module()
        language_model.q_proj = torch.nn.Linear(2048, 8 * 256, bias=False)

        model = torch.nn.Module()
        model.config = composite_cfg
        model.vision_tower = vision_tower
        model.language_model = language_model
        manager = self._manager(world_size=4)
        model._mesh_manager = manager

        modules = dict(model.named_modules())
        self.assertIs(_resolve_module_config(modules, "vision_tower.q_proj", text_cfg), vision_cfg)
        self.assertIs(_resolve_module_config(modules, "vision_tower.o_proj", text_cfg), vision_cfg)
        # No non-composite ancestor with head_dim -> falls back to default_config (text_cfg).
        self.assertIs(_resolve_module_config(modules, "language_model.q_proj", text_cfg), text_cfg)

        tp_plan = {
            "vision_tower.q_proj.weight": "unit_colwise",
            "vision_tower.o_proj.weight": "unit_rowwise",
            "language_model.q_proj.weight": "unit_colwise",
        }
        with (
            self._fake_device_mesh(),
            patch.object(tensor_parallel, "distribute_tensor", side_effect=lambda tensor, *a, **kw: tensor),
        ):
            apply_tensor_parallelism(model, manager.get_mesh("tp"), tp_plan)

        # vision_tower: 10 heads at head_dim=128, gcd(10, 4)=2 -> (2 groups, 2 replicas) = 5 heads (640) per rank.
        # (Had it used text_cfg.head_dim=256, 1280 // 256 = 5, gcd(5, 4)=1 -> (1, 4).)
        self.assertEqual(vision_tower.q_proj._unit_mesh.mesh.shape, (2, 2))
        self.assertEqual(vision_tower.o_proj._unit_mesh.mesh.shape, (2, 2))
        # language_model: 8 heads at head_dim=256, gcd(8, 4)=4 -> (4 groups, 1 replica).
        self.assertEqual(language_model.q_proj._unit_mesh.mesh.shape, (4, 1))

    def test_resolve_module_config_heterogeneous_gemma4(self):
        """Heterogeneous configs (e.g. Gemma4TextConfig) resolve per-layer head_dim and never raise on missing layer_idx."""
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

        gemma4_cfg = Gemma4TextConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            global_head_dim=32,
            layer_types=["sliding_attention", "full_attention"],
        )
        self.assertTrue(gemma4_cfg.is_heterogeneous)

        def _make_layer(layer_idx: int) -> torch.nn.Module:
            layer = torch.nn.Module()
            layer.config = gemma4_cfg
            layer.layer_idx = layer_idx
            layer.self_attn = torch.nn.Module()
            layer.self_attn.config = gemma4_cfg
            layer.self_attn.layer_idx = layer_idx
            layer.self_attn.q_proj = torch.nn.Linear(64, 64, bias=False)
            layer.mlp = torch.nn.Module()
            layer.mlp.up_proj = torch.nn.Linear(64, 128, bias=False)
            return layer

        model = torch.nn.Module()
        model.config = gemma4_cfg
        model.layers = torch.nn.ModuleList([_make_layer(0), _make_layer(1)])
        model.standalone = torch.nn.Module()
        model.standalone.config = gemma4_cfg
        model.standalone.up_proj = torch.nn.Linear(64, 128, bias=False)

        modules = dict(model.named_modules())
        self.assertEqual(_resolve_module_config(modules, "layers.0.self_attn.q_proj", gemma4_cfg).head_dim, 16)
        self.assertEqual(_resolve_module_config(modules, "layers.1.self_attn.q_proj", gemma4_cfg).head_dim, 32)
        self.assertEqual(_resolve_module_config(modules, "layers.0.mlp.up_proj", gemma4_cfg).head_dim, 16)
        # Ancestor has heterogeneous config without layer_idx -> must not raise AmbiguousGlobalPerLayerAttributeError.
        self.assertIs(_resolve_module_config(modules, "standalone.up_proj", gemma4_cfg), gemma4_cfg)

    def test_get_static_cache_init_shape_scopes_tp_plan_to_decoder(self):
        """Non-decoder colwise rules must not leak into `get_kv_heads_per_rank` for decoder StaticCache sizing."""
        from transformers.generation.utils import GenerationMixin

        text_cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=8,
        )

        class TinyCompositeModel(GenerationMixin, torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(get_text_config=lambda decoder=False: text_cfg)
                self.vision_tower = torch.nn.Module()
                self.language_model = torch.nn.Module()
                self._tp_size = 4
                self.tp_plan: dict[str, str] = {}

            def get_decoder(self):
                return self.language_model

        model = TinyCompositeModel()

        # Vision uses colwise, decoder uses unit_colwise -> 2 // gcd(2, 4) = 1 KV head per rank (not None).
        model.tp_plan = {
            "vision_tower.layers.*.self_attn.k_proj": "colwise",
            "language_model.layers.*.self_attn.k_proj": "unit_colwise",
        }
        self.assertEqual(model._get_static_cache_init_shape(), (1, 8))

        # Vision uses colwise, decoder is unsharded -> full 2 KV heads (not None).
        model.tp_plan = {"vision_tower.layers.*.self_attn.k_proj": "colwise"}
        self.assertEqual(model._get_static_cache_init_shape(), (2, 8))

    def test_unit_gqa_tp4_static_cache_prefill_and_decode_parity(self):
        """GQA (8 Q heads, 2 KV heads) at TP=4 with unit_colwise/unit_rowwise and StaticCache matches TP=1."""
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=8,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            LlamaForCausalLM(config).save_pretrained(tmp_dir)
            run_distributed(world_size=4, backend="gloo")(_test_unit_gqa_static_cache_prefill_decode_impl)(tmp_dir)


class TestTensorParallelTiedWeights(TestCasePlus):
    @parameterized.expand([("equal", True), ("different", False)])
    @require_torch_non_single_accelerator
    def test_checkpoint_with_both_tied_keys_matches_tp1(self, _, equal):
        """A tying config whose checkpoint stores both keys: `tie_weights` ties them only if they are equal."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            model = LlamaForCausalLM(_tiny_llama_config(tie_word_embeddings=False))
            model.lm_head.weight.data.copy_(model.model.embed_tokens.weight)
            if not equal:
                # Only one rank's vocab shard differs, so every rank must agree before tying.
                model.lm_head.weight.data[0, 0] += 1
            model.save_pretrained(tmp_dir)
            _tiny_llama_config(tie_word_embeddings=True).save_pretrained(tmp_dir)
            run_distributed(world_size=2)(_test_checkpoint_with_both_tied_keys_impl)(tmp_dir, equal)

    def test_checkpoint_with_both_tied_keys_sharded_differently(self):
        """A plan that shards `embed_tokens` but not `lm_head`: one parameter cannot be both, so they stay untied."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            model = LlamaForCausalLM(_tiny_llama_config(tie_word_embeddings=False))
            model.lm_head.weight.data.copy_(model.model.embed_tokens.weight)
            model.save_pretrained(tmp_dir)
            _tiny_llama_config(tie_word_embeddings=True).save_pretrained(tmp_dir)
            run_distributed(world_size=2)(_test_tied_keys_sharded_differently_impl)(tmp_dir)
