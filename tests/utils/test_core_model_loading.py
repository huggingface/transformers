# Copyright 2025 HuggingFace Inc.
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
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
from torch.distributed.tensor.placement_types import Shard

from transformers import PreTrainedConfig, PreTrainedModel
from transformers.conversion_mapping import (
    get_checkpoint_conversion_mapping,
    get_model_conversion_mapping,
    register_checkpoint_conversion_mapping,
)
from transformers.core_model_loading import (
    Chunk,
    Concatenate,
    Conv3dToLinear,
    ErnieFuseAndSplitTextVisionExperts,
    GroupWeightRename,
    LinearToConv3d,
    MergeModulelist,
    PermuteForRope,
    PrefixChange,
    Split,
    SplitModulelist,
    VisionFuseAndPermuteForRope,
    VisionUnfuseAndPermuteForRope,
    WeightConverter,
    WeightRenaming,
    build_glob_alternation,
    convert_and_load_state_dict_in_model,
    rename_source_key,
    revert_weight_conversion,
    spawn_materialize,
)
from transformers.modeling_utils import LoadStateDictConfig
from transformers.quantizers.base import HfQuantizer, QuantizationOp

from .._helpers import compare_state_dicts
from .test_distributed_sharding_utils import FakeMesh, _make_dtensor_shard_op


class TestWeightGlobMatching(unittest.TestCase):
    def setUp(self):
        self.weight_globs_digits = [
            "model.layers.*.mlp.gate_up_proj.weight",
            "model.layers.*.self_attn.q_proj.weight",
            "embed_tokens.weight",
        ]
        self.alt_digits, self.map_digits, _ = build_glob_alternation(self.weight_globs_digits)

        self.weight_globs_any = [
            "model.layers.*.mlp.gate_up_proj.weight",
            "model.layers.*.self_attn.q_proj.weight",
            "embed_tokens.weight",
        ]
        self.alt_any, self.map_any, _ = build_glob_alternation(self.weight_globs_any)

    @staticmethod
    def _match_glob(key, alt, mapping):
        matched = alt.search(key)
        return mapping.get(matched.lastgroup) if matched else None

    def test_exact_match(self):
        self.assertEqual(
            self._match_glob("embed_tokens.weight", self.alt_digits, self.map_digits), "embed_tokens.weight"
        )

    def test_digits_only_star_accepts_digits(self):
        self.assertEqual(
            self._match_glob("model.layers.0.mlp.gate_up_proj.weight", self.alt_digits, self.map_digits),
            "model.layers.*.mlp.gate_up_proj.weight",
        )
        self.assertEqual(
            self._match_glob("model.layers.12.self_attn.q_proj.weight", self.alt_digits, self.map_digits),
            "model.layers.*.self_attn.q_proj.weight",
        )

    def test_anychar_star_accepts_nondigits(self):
        self.assertEqual(
            self._match_glob("model.layers.a.mlp.gate_up_proj.weight", self.alt_any, self.map_any),
            "model.layers.*.mlp.gate_up_proj.weight",
        )
        self.assertEqual(
            self._match_glob("model.layers.00x.mlp.gate_up_proj.weight", self.alt_any, self.map_any),
            "model.layers.*.mlp.gate_up_proj.weight",
        )

    def test_no_match(self):
        self.assertIsNone(self._match_glob("model.layers.0.mlp.up_proj.weight", self.alt_digits, self.map_digits))

    def test_leftmost_alternative_wins_for_overlapping_patterns(self):
        # Overlapping patterns: both could match; ensure leftmost wins
        globs = [
            "model.layers.*.mlp.*.weight",  # broader (first)
            "model.layers.0.mlp.gate_up_proj.weight",  # more specific (second)
        ]
        alt, mapping, _ = build_glob_alternation(globs)

        # Both branches match; Python's regex picks the leftmost alternative → index 0
        self.assertEqual(
            self._match_glob("model.layers.0.mlp.gate_up_proj.weight", alt, mapping), "model.layers.*.mlp.*.weight"
        )

    def test_multiple_patterns_same_prefix(self):
        globs = [
            "model.layers.*.self_attn.q_proj.weight",
            "model.layers.*.self_attn.k_proj.weight",
            "model.layers.*.self_attn.v_proj.weight",
        ]
        alt, mapping, _ = build_glob_alternation(
            globs,
        )

        self.assertEqual(
            self._match_glob("model.layers.3.self_attn.q_proj.weight", alt, mapping),
            "model.layers.*.self_attn.q_proj.weight",
        )
        self.assertEqual(
            self._match_glob("model.layers.3.self_attn.k_proj.weight", alt, mapping),
            "model.layers.*.self_attn.k_proj.weight",
        )
        self.assertEqual(
            self._match_glob("model.layers.3.self_attn.v_proj.weight", alt, mapping),
            "model.layers.*.self_attn.v_proj.weight",
        )

    def test_anchor_full_match_only(self):
        self.assertIsNotNone(
            self._match_glob("model.layers.0.mlp.gate_up_proj.weight.bar", self.alt_any, self.map_any)
        )

    def test_large_batch_performance_smoke(self):
        # Not a perf benchmark, but ensures building and matching a larger alternation is OK
        globs = [f"model.layers.*.mlp.block{i}.weight" for i in range(200)]
        alt, mapping, _ = build_glob_alternation(globs)
        key = "model.layers.123.mlp.block57.weight"
        self.assertEqual(self._match_glob(key, alt, mapping), "model.layers.*.mlp.block57.weight")

    def test_sub_key_rewrites_targets(self):
        renamings = [
            WeightRenaming("block_sparse_moe.experts.*.w1.weight", "mlp.experts.gate_up_proj"),
            WeightRenaming("block_sparse_moe.experts.*.w2.weight", "mlp.experts.down_proj"),
            WeightRenaming("model.language_model.*", "language_model"),
        ]

        self.assertEqual(
            rename_source_key("foo.block_sparse_moe.experts.3.w1.weight", renamings, [])[0],
            "foo.mlp.experts.gate_up_proj",
        )
        self.assertEqual(
            rename_source_key("foo.block_sparse_moe.experts.3.w2.weight", renamings, [])[0],
            "foo.mlp.experts.down_proj",
        )
        self.assertEqual(rename_source_key("model.language_model.lm_head.weight", renamings, [])[0], "language_model")

    def test_sub_key_no_match_returns_original(self):
        renamings = [
            WeightRenaming("block_sparse_moe.experts.*.w1.weight", "*.mlp.experts.gate_up_proj"),
        ]

        key = "unrelated.key"
        renamed_key, _ = rename_source_key(key, renamings, [])
        self.assertEqual(renamed_key, key)

    def test_reverse_keeps_escaped_dots_in_capturing_group(self):
        renaming = WeightRenaming(source_patterns=r"\.moe\.(experts\.|gate\.)", target_patterns=r"\.mlp\.\1")
        reverse = renaming.reverse_transform()
        self.assertEqual(reverse.rename_source_key("model.mlp.experts.0.w")[0], "model.moe.experts.0.w")
        # the group keeps its escapes: `gate\.` matches `gate.` only, so `gateX` stays as is
        self.assertEqual(reverse.rename_source_key("model.mlp.gateX.w")[0], "model.mlp.gateX.w")


class DummyParamModule(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(shape))


class DummySelfAttn(nn.Module):
    def __init__(self, attention_shapes=((1, 2), (1, 2), (1, 2))):
        super().__init__()
        q_shape, k_shape, v_shape = attention_shapes
        self.q_proj = DummyParamModule(q_shape)
        self.k_proj = DummyParamModule(k_shape)
        self.v_proj = DummyParamModule(v_shape)


class DummySelfAttnMerged(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = DummyParamModule((3, 2))


class DummyExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = DummyParamModule((2, 4, 2))
        self.down_proj = DummyParamModule((2, 2, 2))


class DummyLayer(nn.Module):
    def __init__(self, add_extra_moe=False, attention_shapes=((1, 2), (1, 2), (1, 2))):
        super().__init__()
        self.self_attn = DummySelfAttn(attention_shapes)
        self.experts = DummyExperts()
        if add_extra_moe:
            self.extra_experts = DummyExperts()


class DummyLayerMerged(nn.Module):
    def __init__(self, add_extra_moe=False):
        super().__init__()
        self.self_attn = DummySelfAttnMerged()
        self.experts = DummyExperts()
        if add_extra_moe:
            self.extra_experts = DummyExperts()


class DummyTopModel(nn.Module):
    def __init__(self, add_extra_moe=False, attention_shapes=((1, 2), (1, 2), (1, 2))):
        super().__init__()
        self.layers = nn.ModuleList(
            [DummyLayer(add_extra_moe, attention_shapes), DummyLayer(add_extra_moe, attention_shapes)]
        )


class DummyTopModelMerged(nn.Module):
    def __init__(self, add_extra_moe=False):
        super().__init__()
        self.layers = nn.ModuleList([DummyLayerMerged(add_extra_moe), DummyLayerMerged(add_extra_moe)])


class DummyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = DummyParamModule((2, 2))


class DummyModelWithNorm(PreTrainedModel):
    base_model_prefix = "model"
    config: PreTrainedConfig

    def __init__(self, config, add_extra_moe=False, attention_shapes=((1, 2), (1, 2), (1, 2))):
        super().__init__(config)
        self.model = DummyTopModel(add_extra_moe, attention_shapes)
        self.norm1 = nn.LayerNorm(16)
        self.norm2 = nn.LayerNorm(16)
        self.post_init()


class DummyRoot(PreTrainedModel):
    base_model_prefix = "model"
    config: PreTrainedConfig

    def __init__(self, config, add_extra_moe=False, with_mlp=True):
        super().__init__(config)
        self.model = DummyTopModel(add_extra_moe)
        if with_mlp:
            self.mlp = DummyMLP()
        self.post_init()


class DummyRootMerged(PreTrainedModel):
    base_model_prefix = "model"
    config: PreTrainedConfig

    def __init__(self, config, add_extra_moe=False, with_mlp=True):
        super().__init__(config)
        self.model = DummyTopModelMerged(add_extra_moe)
        if with_mlp:
            self.mlp = DummyMLP()
        self.post_init()


class TestConvertAndLoadStateDict(unittest.TestCase):
    def test_dtensor_shard_aware_mixtral_conversion_uses_only_local_experts(self):
        """Integration test: FSDP-sharded expert loading + WeightConverter.

        The problem: Mixtral has 8 experts. The checkpoint stores them separately::

            experts.0.w1.weight  (2x2)
            experts.0.w3.weight  (2x2)
            experts.1.w1.weight  (2x2)
            experts.1.w3.weight  (2x2)

        The model stores them packed into one tensor::

            experts.gate_up_proj.weight  (2, 4, 2)
                                          ^  ^  ^
                                          |  |  +-- features
                                          |  +-- w1 (2) + w3 (2) concatenated
                                          +-- num_experts

        With FSDP2, params become DTensors and FSDP can shard the same
        dimension as TP or EP (e.g. expert axis 0). On a 2D (fsdp, tp) mesh
        the loader must compose both placements either: [Shard(d), Shard(d)] for contiguous double-shard,
        or [_StridedShard(d), Shard(d)] for fused weights.DtensorShardOperation handles this; the legacy TP path did not.

        What the test checks::

            checkpoint files              shard_tensor              rank 0 gets
            ----------------              ------------              -----------
            experts.0.w1  [[0,1],[2,3]]   idx=0 -> kept            [[0,1],[2,3]]
            experts.1.w1  [[10,11],...]   idx=1 -> None (not owned)
            experts.0.w3  [[4,5],[6,7]]   idx=0 -> kept            [[4,5],[6,7]]
            experts.1.w3  [[14,15],...]   idx=1 -> None (not owned)

        WeightConverter then combines only the kept tensors::

            MergeModulelist(dim=0): stack owned experts  -> shape (1, 2, 2) each
            Concatenate(dim=1):     cat w1 + w3 along dim 1

            gate_up_proj = [[[0,1],[2,3],[4,5],[6,7]]]   shape (1, 4, 2)
                              ~~~~~~~~~~  ~~~~~~~~~~
                                  w1          w3

        The key point: DtensorShardOperation.shard_tensor(tensor_idx=1) returns
        None for rank 0, so the converter never even processes expert 1's data.
        This saves memory during loading.
        """
        shard_op = _make_dtensor_shard_op(
            FakeMesh(shape=(2,), rank=0),
            [Shard(0)],
            param_shape=(2, 4, 2),
            local_shape=(1, 4, 2),
        )
        converter = WeightConverter(
            ["experts.*.w1.weight", "experts.*.w3.weight"],
            "experts.gate_up_proj.weight",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        )

        for idx, tensor in enumerate(
            [
                torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
                torch.tensor([[10.0, 11.0], [12.0, 13.0]]),
            ]
        ):
            converter.add_tensor(
                "experts.*.w1.weight",
                "",
                spawn_materialize(None, tensor, device="cpu", dtype=None, sharding_op=shard_op, tensor_idx=idx),
            )

        for idx, tensor in enumerate(
            [
                torch.tensor([[4.0, 5.0], [6.0, 7.0]]),
                torch.tensor([[14.0, 15.0], [16.0, 17.0]]),
            ]
        ):
            converter.add_tensor(
                "experts.*.w3.weight",
                "",
                spawn_materialize(None, tensor, device="cpu", dtype=None, sharding_op=shard_op, tensor_idx=idx),
            )

        converted = converter.convert("model.layers.0.experts.gate_up_proj.weight")

        self.assertEqual(list(converted), ["model.layers.0.experts.gate_up_proj.weight"])
        torch.testing.assert_close(
            converted["model.layers.0.experts.gate_up_proj.weight"],
            torch.tensor([[[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]]),
        )

    def test_moe_and_qkv_conversion(self):
        model = DummyRoot(PreTrainedConfig())

        raw_tensors = {
            "model.layers.0.experts.0.w1.weight": torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
            "model.layers.0.experts.1.w1.weight": torch.tensor([[10.0, 11.0], [12.0, 13.0]]),
            "model.layers.0.experts.0.w3.weight": torch.tensor([[4.0, 5.0], [6.0, 7.0]]),
            "model.layers.0.experts.1.w3.weight": torch.tensor([[14.0, 15.0], [16.0, 17.0]]),
            "model.layers.0.experts.0.w2.weight": torch.tensor([[20.0, 21.0], [22.0, 23.0]]),
            "model.layers.0.experts.1.w2.weight": torch.tensor([[24.0, 25.0], [26.0, 27.0]]),
            "model.layers.1.experts.0.w1.weight": torch.tensor([[30.0, 31.0], [32.0, 33.0]]),
            "model.layers.1.experts.1.w1.weight": torch.tensor([[34.0, 35.0], [36.0, 37.0]]),
            "model.layers.1.experts.0.w3.weight": torch.tensor([[38.0, 39.0], [40.0, 41.0]]),
            "model.layers.1.experts.1.w3.weight": torch.tensor([[42.0, 43.0], [44.0, 45.0]]),
            "model.layers.1.experts.0.w2.weight": torch.tensor([[46.0, 47.0], [48.0, 49.0]]),
            "model.layers.1.experts.1.w2.weight": torch.tensor([[50.0, 51.0], [52.0, 53.0]]),
            "model.layers.0.self_attn.qkv_proj.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            "model.layers.1.self_attn.qkv_proj.weight": torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
            "mlp.w2.weight": torch.tensor([[60.0, 61.0], [62.0, 63.0]]),
        }
        state_dict = {k: v.clone() for k, v in raw_tensors.items()}

        weight_mapping = [
            WeightConverter(
                ["experts.*.w1.weight", "experts.*.w3.weight"],
                "experts.gate_up_proj.weight",
                operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
            ),
            WeightConverter(
                "experts.*.w2.weight",
                "experts.down_proj.weight",
                operations=[MergeModulelist(dim=0)],
            ),
            WeightConverter(
                "model.layers.0.self_attn.qkv_proj.weight",
                [
                    "model.layers.0.self_attn.q_proj.weight",
                    "model.layers.0.self_attn.k_proj.weight",
                    "model.layers.0.self_attn.v_proj.weight",
                ],
                operations=[Chunk(dim=0)],
            ),
            WeightRenaming("mlp.w2.weight", "mlp.down_proj.weight"),
        ]

        load_config = LoadStateDictConfig(
            weight_mapping=weight_mapping,
        )
        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            state_dict,
            load_config,
        )

        self.assertEqual(
            loading_info.missing_keys,
            {
                "model.layers.1.self_attn.k_proj.weight",
                "model.layers.1.self_attn.v_proj.weight",
                "model.layers.1.self_attn.q_proj.weight",
            },
        )
        self.assertEqual(loading_info.unexpected_keys, {"model.layers.1.self_attn.qkv_proj.weight"})
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        model_state = model.state_dict()

        def cat_gate(layer_prefix: str) -> torch.Tensor:
            w1 = [
                raw_tensors[f"{layer_prefix}.experts.0.w1.weight"],
                raw_tensors[f"{layer_prefix}.experts.1.w1.weight"],
            ]
            w3 = [
                raw_tensors[f"{layer_prefix}.experts.0.w3.weight"],
                raw_tensors[f"{layer_prefix}.experts.1.w3.weight"],
            ]
            return torch.cat([torch.stack(w1, dim=0), torch.stack(w3, dim=0)], dim=1)

        torch.testing.assert_close(
            model_state["model.layers.0.experts.gate_up_proj.weight"], cat_gate("model.layers.0")
        )
        torch.testing.assert_close(
            model_state["model.layers.1.experts.gate_up_proj.weight"], cat_gate("model.layers.1")
        )

        def stack_down(layer_prefix: str) -> torch.Tensor:
            return torch.stack(
                [
                    raw_tensors[f"{layer_prefix}.experts.0.w2.weight"],
                    raw_tensors[f"{layer_prefix}.experts.1.w2.weight"],
                ],
                dim=0,
            )

        torch.testing.assert_close(
            model_state["model.layers.0.experts.down_proj.weight"], stack_down("model.layers.0")
        )
        torch.testing.assert_close(
            model_state["model.layers.1.experts.down_proj.weight"], stack_down("model.layers.1")
        )

        for layer_idx in range(2):
            key = f"model.layers.{layer_idx}.self_attn.qkv_proj.weight"
            expected_q, expected_k, expected_v = torch.chunk(raw_tensors[key], chunks=3, dim=0)
            prefix = f"model.layers.{layer_idx}.self_attn"
            if layer_idx == 1:
                # These were missing and thus not loaded
                continue
            torch.testing.assert_close(model_state[f"{prefix}.q_proj.weight"], expected_q)
            torch.testing.assert_close(model_state[f"{prefix}.k_proj.weight"], expected_k)
            torch.testing.assert_close(model_state[f"{prefix}.v_proj.weight"], expected_v)

        torch.testing.assert_close(model_state["mlp.down_proj.weight"], raw_tensors["mlp.w2.weight"])

    def test_moe_and_qkv_conversion_reversed(self):
        model = DummyRoot(PreTrainedConfig())

        raw_tensors = {
            "model.layers.0.experts.0.w1.weight": torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
            "model.layers.0.experts.1.w1.weight": torch.tensor([[10.0, 11.0], [12.0, 13.0]]),
            "model.layers.0.experts.0.w3.weight": torch.tensor([[4.0, 5.0], [6.0, 7.0]]),
            "model.layers.0.experts.1.w3.weight": torch.tensor([[14.0, 15.0], [16.0, 17.0]]),
            "model.layers.0.experts.0.w2.weight": torch.tensor([[20.0, 21.0], [22.0, 23.0]]),
            "model.layers.0.experts.1.w2.weight": torch.tensor([[24.0, 25.0], [26.0, 27.0]]),
            "model.layers.1.experts.0.w1.weight": torch.tensor([[30.0, 31.0], [32.0, 33.0]]),
            "model.layers.1.experts.1.w1.weight": torch.tensor([[34.0, 35.0], [36.0, 37.0]]),
            "model.layers.1.experts.0.w3.weight": torch.tensor([[38.0, 39.0], [40.0, 41.0]]),
            "model.layers.1.experts.1.w3.weight": torch.tensor([[42.0, 43.0], [44.0, 45.0]]),
            "model.layers.1.experts.0.w2.weight": torch.tensor([[46.0, 47.0], [48.0, 49.0]]),
            "model.layers.1.experts.1.w2.weight": torch.tensor([[50.0, 51.0], [52.0, 53.0]]),
            "model.layers.0.self_attn.qkv_proj.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            "model.layers.1.self_attn.qkv_proj.weight": torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
            "mlp.w2.weight": torch.tensor([[60.0, 61.0], [62.0, 63.0]]),
        }
        state_dict = {k: v.clone() for k, v in raw_tensors.items()}

        weight_mapping = [
            WeightConverter(
                ["experts.*.w1.weight", "experts.*.w3.weight"],
                "experts.gate_up_proj.weight",
                operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
            ),
            WeightConverter(
                "experts.*.w2.weight",
                "experts.down_proj.weight",
                operations=[MergeModulelist(dim=0)],
            ),
            WeightConverter(
                "self_attn.qkv_proj.weight",
                [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                operations=[Chunk(dim=0)],
            ),
            WeightRenaming("mlp.w2.weight", "mlp.down_proj.weight"),
        ]

        # Use the mapping to load
        load_config = LoadStateDictConfig(
            weight_mapping=weight_mapping,
        )
        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            state_dict,
            load_config,
        )
        self.assertTrue(len(loading_info.missing_keys) == 0)
        self.assertTrue(len(loading_info.unexpected_keys) == 0)
        self.assertTrue(len(loading_info.mismatched_keys) == 0)
        self.assertTrue(len(loading_info.conversion_errors) == 0)

        # Try to revert the mapping
        reversed_state_dict = revert_weight_conversion(model, model.state_dict())

        # Make sure both saved state_dict are identical
        self.assertTrue(compare_state_dicts(reversed_state_dict, state_dict))

    def test_qkv_chunk_rope_permute_with_fp8_quantization(self):
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize, Fp8Quantize

        n_heads = 2
        head_dim = 4
        in_dim = 4
        out_dim = n_heads * head_dim
        block_size = (4, 4)

        class RopeProjector(nn.Module):
            def __init__(self, *, with_scale: bool = False):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(out_dim, in_dim))
                if with_scale:
                    scale_shape = (out_dim // block_size[0], in_dim // block_size[1])
                    self.weight_scale_inv = nn.Parameter(torch.ones(scale_shape))

        class RopeSelfAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = RopeProjector(with_scale=True)
                self.k_proj = RopeProjector(with_scale=True)
                self.v_proj = RopeProjector(with_scale=True)

        class RopeLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = RopeSelfAttn()

        class RopeModel(PreTrainedModel):
            base_model_prefix = "model"

            def __init__(self, config):
                super().__init__(config)
                self.layers = nn.ModuleList([RopeLayer()])
                self.post_init()

        config = PreTrainedConfig()
        config.num_attention_heads = n_heads
        model = RopeModel(config)

        raw_q = torch.tensor(
            [
                [1.0, -1.0, 1.0, -1.0],
                [0.5, -0.5, 0.5, -0.5],
                [-1.0, 1.0, -1.0, 1.0],
                [-0.5, 0.5, -0.5, 0.5],
                [1.0, 1.0, -1.0, -1.0],
                [0.5, 0.5, -0.5, -0.5],
                [-1.0, -1.0, 1.0, 1.0],
                [-0.5, -0.5, 0.5, 0.5],
            ],
            dtype=torch.float32,
        )
        raw_k = torch.arange(out_dim * in_dim, dtype=torch.float32).reshape(out_dim, in_dim)
        raw_v = torch.arange(out_dim * in_dim, dtype=torch.float32).reshape(out_dim, in_dim) + 100.0
        raw_qkv = torch.cat([raw_q, raw_k, raw_v], dim=0)
        state_dict = {"model.layers.0.self_attn.qkv_proj.weight": raw_qkv.clone()}

        class MiniFP8Quantizer:
            pre_quantized = False
            serialized_names = {"weight_scale_inv": "weight"}
            param_needs_quantization = HfQuantizer.param_needs_quantization

            def __init__(self):
                self.quantization_config = SimpleNamespace(weight_block_size=block_size, scale_fmt="float")

            def weight_converter(self, transform, model, param_name, reverse=False):
                transform.operations = [*transform.operations, Fp8Quantize(self.quantization_config)]
                return transform

        quantizer = MiniFP8Quantizer()

        weight_mapping = [
            WeightConverter(
                "self_attn.qkv_proj.weight",
                [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                operations=[Chunk(dim=0), PermuteForRope()],
            )
        ]
        load_config = LoadStateDictConfig(weight_mapping=weight_mapping, hf_quantizer=quantizer)
        loading_info, _ = convert_and_load_state_dict_in_model(model, state_dict, load_config)

        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        permute_op = PermuteForRope()
        expected_q = permute_op._permute_for_rope(raw_q, model.config)
        expected_k = permute_op._permute_for_rope(raw_k, model.config)
        expected_v = permute_op._permute_for_rope(raw_v, model.config)

        model_state = model.state_dict()
        self.assertFalse(torch.allclose(raw_k, expected_k))
        dequant = Fp8Dequantize(quantizer)
        expected_dtype = torch.float8_e4m3fn if hasattr(torch, "float8_e4m3fn") else torch.int8
        for proj, expected in (("q_proj", expected_q), ("k_proj", expected_k), ("v_proj", expected_v)):
            w_key = f"layers.0.self_attn.{proj}.weight"
            s_key = f"layers.0.self_attn.{proj}.weight_scale_inv"
            self.assertIn(s_key, model_state)
            self.assertEqual(model_state[w_key].dtype, expected_dtype)
            self.assertEqual(model_state[w_key].shape, torch.Size((out_dim, in_dim)))
            self.assertEqual(model_state[s_key].dtype, torch.float32)
            self.assertEqual(
                model_state[s_key].shape,
                torch.Size((out_dim // block_size[0], in_dim // block_size[1])),
            )
            dequantized = dequant._dequantize_one(model_state[w_key], model_state[s_key], output_dtype=torch.float32)
            torch.testing.assert_close(dequantized, expected, rtol=1e-1, atol=1e-1)

    def test_fp8_ue8m0_quantize_dequantize_round_trip(self):
        # ``scale_fmt="ue8m0"`` rounds weight_scale_inv to a power of two; the weight has to be
        # quantized with that same rounded scale, or ``weight * weight_scale_inv`` at dequant
        # disagrees with the scale the weight was divided by (a silent per-block error up to an octave).
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize, Fp8Quantize

        if not hasattr(torch, "float8_e8m0fnu"):
            self.skipTest("ue8m0 storage requires torch.float8_e8m0fnu")

        quantizer = SimpleNamespace(
            quantization_config=SimpleNamespace(weight_block_size=(128, 128), scale_fmt="ue8m0")
        )
        torch.manual_seed(0)
        weight = torch.randn(128, 128, dtype=torch.float32)

        quantized = Fp8Quantize(quantizer)._quantize_one("layer.weight", weight)
        recovered = Fp8Dequantize(quantizer)._dequantize_one(
            quantized["layer.weight"], quantized["layer.weight_scale_inv"], output_dtype=torch.float32
        )
        rel_err = ((recovered - weight).abs().sum() / weight.abs().sum()).item()
        self.assertLess(rel_err, 5e-2)  # fp8 round-trip is ~2e-2; a scale mismatch inflates it past 0.2

    def test_fp8_float_scale_fmt_quantization_unchanged(self):
        # The ue8m0 reordering must leave the default scale_fmt="float" path bit-identical to the
        # original single-division formula (scales = _FP8_MAX / max_abs). Any divergence only shows
        # on rare fp32-ULP block maxima, so scan many random 128x128 blocks rather than one.
        from transformers.integrations.finegrained_fp8 import _FP8_DTYPE, _FP8_MAX, _FP8_MIN, Fp8Quantize

        quantizer = Fp8Quantize(
            SimpleNamespace(quantization_config=SimpleNamespace(weight_block_size=(128, 128), scale_fmt="float"))
        )
        for seed in range(100):
            torch.manual_seed(seed)
            weight = torch.randn(128, 128, dtype=torch.float32)
            out = quantizer._quantize_one("layer.weight", weight)
            scales = _FP8_MAX / weight.abs().amax()
            ref_q = torch.clamp(weight * scales, min=_FP8_MIN, max=_FP8_MAX).to(_FP8_DTYPE)
            ref_inv = (1.0 / scales).to(torch.float32).reshape(1, 1)
            self.assertTrue(torch.equal(out["layer.weight"], ref_q), f"float weight diverged at seed {seed}")
            self.assertTrue(
                torch.equal(out["layer.weight_scale_inv"], ref_inv), f"float scale diverged at seed {seed}"
            )

    def test_scoped_renaming_does_not_leak_to_sibling_or_parent(self):
        """scope_prefix gates a WeightRenaming to keys under one submodel only —
        neither the sibling submodel nor the parent's own keys must be affected.

        This mirrors the real use-case: a composite model (e.g. vision-language) has
        two top-level submodels and a root-level weight, each with an ``old_q`` key.
        The rename is registered only for ``vision_model``; the sibling
        ``language_model.old_q`` and the root-level ``old_q`` must remain unmatched.
        """

        class _Submodel(nn.Module):
            def __init__(self):
                super().__init__()
                self.q = DummyParamModule((1, 2))

        class _CompositeModel(PreTrainedModel):
            base_model_prefix = ""

            def __init__(self, config):
                super().__init__(config)
                self.vision_model = _Submodel()
                self.language_model = _Submodel()
                self.q = DummyParamModule((1, 2))  # root-level weight with the same name
                self.post_init()

        model = _CompositeModel(PreTrainedConfig())

        vision_val = torch.tensor([[1.0, 2.0]])
        checkpoint = {
            "vision_model.old_q.weight": vision_val.clone(),
            "language_model.old_q.weight": torch.tensor([[9.0, 9.0]]),
            "old_q.weight": torch.tensor([[7.0, 7.0]]),  # root-level, must not be renamed
        }

        scoped_rename = WeightRenaming("^old_q", "q")
        scoped_rename.scope_prefix = "vision_model"

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            checkpoint,
            LoadStateDictConfig(weight_mapping=[scoped_rename]),
        )

        # Sibling and parent keys must be unmatched.
        self.assertEqual(loading_info.unexpected_keys, {"language_model.old_q.weight", "old_q.weight"})
        self.assertEqual(loading_info.missing_keys, {"language_model.q.weight", "q.weight"})
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        torch.testing.assert_close(model.vision_model.q.weight, vision_val)
        torch.testing.assert_close(model.language_model.q.weight, torch.zeros(1, 2))
        torch.testing.assert_close(model.q.weight, torch.zeros(1, 2))

    def test_scoped_match_falls_back_when_checkpoint_omits_base_prefix(self):
        """``scope_prefix == base_model_prefix`` and the checkpoint key omits the prefix
        (raw submodule checkpoint, ``old_q.weight``): the rename must still land at
        ``model.q.weight`` via ``base_model_prefix``-adjusted matching.
        """

        class _Sub(PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.q = DummyParamModule((1, 2))
                self.post_init()

        class _Root(PreTrainedModel):
            base_model_prefix = "model"

            def __init__(self, config):
                super().__init__(config)
                self.model = _Sub(config)
                self.post_init()

        model = _Root(PreTrainedConfig())
        val = torch.tensor([[1.0, 2.0]])
        checkpoint = {"old_q.weight": val.clone()}

        scoped_rename = WeightRenaming("^old_q", "q")
        scoped_rename.scope_prefix = ""
        scoped_rename.base_model_prefix = "model"

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            checkpoint,
            LoadStateDictConfig(weight_mapping=[scoped_rename]),
        )

        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})
        torch.testing.assert_close(model.model.q.weight, val)

    def test_scoped_match_strips_one_base_prefix_level_for_nested_scope(self):
        """``scope_prefix`` is nested under ``base_model_prefix`` (``'model.sub'`` with
        ``base_model_prefix='model'``) and the checkpoint omits the outer ``'model.'``
        (``sub.old_q.weight``): the rename must still land at ``model.sub.q.weight``.
        """

        class _Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.q = DummyParamModule((1, 2))

        class _Middle(PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.sub = _Inner()
                self.post_init()

        class _Root(PreTrainedModel):
            base_model_prefix = "model"

            def __init__(self, config):
                super().__init__(config)
                self.model = _Middle(config)
                self.post_init()

        model = _Root(PreTrainedConfig())
        val = torch.tensor([[1.0, 2.0]])
        checkpoint = {"sub.old_q.weight": val.clone()}

        scoped_rename = WeightRenaming("^old_q", "q")
        scoped_rename.scope_prefix = "sub"
        scoped_rename.base_model_prefix = "model"

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            checkpoint,
            LoadStateDictConfig(weight_mapping=[scoped_rename]),
        )

        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})
        torch.testing.assert_close(model.model.sub.q.weight, val)

    def test_scoped_match_round_trips_when_scope_equals_base_model_prefix(self):
        """``scope_prefix == base_model_prefix``: loading a checkpoint and then saving via
        ``revert_weight_conversion`` must reconstruct the same checkpoint keys (forward and
        reverse renames are symmetric).
        """

        class _Sub(PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.q = DummyParamModule((1, 2))
                self.post_init()

        class _Root(PreTrainedModel):
            base_model_prefix = "model"

            def __init__(self, config):
                super().__init__(config)
                self.model = _Sub(config)
                self.post_init()

        model = _Root(PreTrainedConfig())
        val = torch.tensor([[1.0, 2.0]])
        checkpoint = {"model.old_q.weight": val.clone()}

        scoped_rename = WeightRenaming("^old_q", "q")
        scoped_rename.scope_prefix = ""
        scoped_rename.base_model_prefix = "model"

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            checkpoint,
            LoadStateDictConfig(weight_mapping=[scoped_rename]),
        )
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        saved = revert_weight_conversion(model, model.state_dict())
        self.assertTrue(compare_state_dicts(saved, checkpoint))

    def test_interleaved_renaming_and_converter_round_trip(self):
        """A WeightRenaming preceding a WeightConverter must also fire on the save path
        even after the converter has already set source_pattern.

        Loading (checkpoint key → model key):
          1. WeightRenaming  (source "^decoder", target "encoder"):
             "decoder.attn.qkv_proj.weight"          → "encoder.attn.qkv_proj.weight"
          2. WeightConverter (source "^attn.qkv_proj.weight", targets "attn.{q,k,v}_proj.weight", scope "encoder"):
             strips "encoder.", matches source, unpacks QKV, re-attaches "encoder."
             "encoder.attn.qkv_proj.weight"          → "encoder.attn.{q,k,v}_proj.weight"

        Saving (model key → checkpoint key, transforms applied in reverse):
          1. rev(WeightConverter) (source "attn.{q,k,v}_proj.weight", target "^attn.qkv_proj.weight", scope "encoder"):
             strips "encoder.", matches source, repacks QKV, re-attaches "encoder."
             "encoder.attn.{q,k,v}_proj.weight"      → "encoder.attn.qkv_proj.weight"
          2. rev(WeightRenaming) (source "^encoder", target "decoder"):
             "encoder.attn.qkv_proj.weight"          → "decoder.attn.qkv_proj.weight"
        """

        class _Attn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = DummyParamModule((2, 4))
                self.k_proj = DummyParamModule((2, 4))
                self.v_proj = DummyParamModule((2, 4))

        class _Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = _Attn()

        class _InterleavedModel(PreTrainedModel):
            base_model_prefix = ""

            def __init__(self, config):
                super().__init__(config)
                self.encoder = _Encoder()
                self.post_init()

        qkv = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        model = _InterleavedModel(PreTrainedConfig())

        # Checkpoint uses a "decoder" prefix and stores QKV packed together.
        checkpoint = {"decoder.attn.qkv_proj.weight": qkv.clone()}

        qkv_converter = WeightConverter(
            "^attn.qkv_proj.weight",
            ["attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight"],
            operations=[Chunk(dim=0)],
        )
        # scope_prefix mirrors what get_model_conversion_mapping sets for a submodel
        qkv_converter.scope_prefix = "encoder"

        weight_mapping = [
            WeightRenaming("^decoder", "encoder"),  # step 1: fix prefix
            qkv_converter,  # step 2: unpack QKV (fires after rename, scoped to encoder)
        ]

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            checkpoint,
            LoadStateDictConfig(weight_mapping=weight_mapping),
        )

        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        q, k, v = torch.chunk(qkv, 3, dim=0)
        torch.testing.assert_close(model.encoder.attn.q_proj.weight, q)
        torch.testing.assert_close(model.encoder.attn.k_proj.weight, k)
        torch.testing.assert_close(model.encoder.attn.v_proj.weight, v)

        # Round-trip: saving must reconstruct the original "decoder.*" checkpoint.
        # This relies on rev(WeightRenaming) firing after rev(WeightConverter) has set
        # source_pattern — if it were skipped the prefix would remain "encoder".
        saved = revert_weight_conversion(model, model.state_dict())
        self.assertTrue(compare_state_dicts(saved, checkpoint))

    def test_ernie4_5_vl_moe_conversion(self):
        model = DummyRoot(PreTrainedConfig(), add_extra_moe=True)

        raw_tensors = {
            "model.layers.0.experts.0.w1.weight": torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
            "model.layers.0.experts.1.w1.weight": torch.tensor([[10.0, 11.0], [12.0, 13.0]]),
            "model.layers.0.experts.2.w1.weight": torch.tensor([[11.0, 12.0], [13.0, 14.0]]),
            "model.layers.0.experts.3.w1.weight": torch.tensor([[12.0, 13.0], [14.0, 15.0]]),
            "model.layers.0.experts.0.w3.weight": torch.tensor([[4.0, 5.0], [6.0, 7.0]]),
            "model.layers.0.experts.1.w3.weight": torch.tensor([[14.0, 15.0], [16.0, 17.0]]),
            "model.layers.0.experts.2.w3.weight": torch.tensor([[15.0, 16.0], [17.0, 18.0]]),
            "model.layers.0.experts.3.w3.weight": torch.tensor([[16.0, 17.0], [18.0, 19.0]]),
            "model.layers.0.experts.0.w2.weight": torch.tensor([[20.0, 21.0], [22.0, 23.0]]),
            "model.layers.0.experts.1.w2.weight": torch.tensor([[24.0, 25.0], [26.0, 27.0]]),
            "model.layers.0.experts.2.w2.weight": torch.tensor([[25.0, 26.0], [27.0, 28.0]]),
            "model.layers.0.experts.3.w2.weight": torch.tensor([[26.0, 27.0], [28.0, 29.0]]),
            "model.layers.1.experts.0.w1.weight": torch.tensor([[30.0, 31.0], [32.0, 33.0]]),
            "model.layers.1.experts.1.w1.weight": torch.tensor([[34.0, 35.0], [36.0, 37.0]]),
            "model.layers.1.experts.2.w1.weight": torch.tensor([[35.0, 36.0], [37.0, 38.0]]),
            "model.layers.1.experts.3.w1.weight": torch.tensor([[36.0, 37.0], [38.0, 39.0]]),
            "model.layers.1.experts.0.w3.weight": torch.tensor([[38.0, 39.0], [40.0, 41.0]]),
            "model.layers.1.experts.1.w3.weight": torch.tensor([[42.0, 43.0], [44.0, 45.0]]),
            "model.layers.1.experts.2.w3.weight": torch.tensor([[43.0, 44.0], [45.0, 46.0]]),
            "model.layers.1.experts.3.w3.weight": torch.tensor([[44.0, 45.0], [46.0, 47.0]]),
            "model.layers.1.experts.0.w2.weight": torch.tensor([[46.0, 47.0], [48.0, 49.0]]),
            "model.layers.1.experts.1.w2.weight": torch.tensor([[50.0, 51.0], [52.0, 53.0]]),
            "model.layers.1.experts.2.w2.weight": torch.tensor([[51.0, 52.0], [53.0, 54.0]]),
            "model.layers.1.experts.3.w2.weight": torch.tensor([[52.0, 53.0], [54.0, 55.0]]),
            "model.layers.0.self_attn.qkv_proj.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            "model.layers.1.self_attn.qkv_proj.weight": torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
            "mlp.w2.weight": torch.tensor([[60.0, 61.0], [62.0, 63.0]]),
        }
        state_dict = {k: v.clone() for k, v in raw_tensors.items()}

        weight_mapping = [
            WeightConverter(
                ["experts.*.w1.weight", "experts.*.w3.weight"],
                ["experts.gate_up_proj.weight", "extra_experts.gate_up_proj.weight"],
                operations=[ErnieFuseAndSplitTextVisionExperts(stack_dim=0, concat_dim=1)],
            ),
            WeightConverter(
                "experts.*.w2.weight",
                ["experts.down_proj.weight", "extra_experts.down_proj.weight"],
                operations=[ErnieFuseAndSplitTextVisionExperts(stack_dim=0, concat_dim=1)],
            ),
            WeightConverter(
                "self_attn.qkv_proj.weight",
                [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                operations=[Chunk(dim=0)],
            ),
            WeightRenaming("mlp.w2.weight", "mlp.down_proj.weight"),
        ]
        loading_info, _ = convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(weight_mapping=weight_mapping)
        )

        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        model_state = model.state_dict()

        def cat_gate(layer_prefix: str) -> torch.Tensor:
            moe_1_w1 = [
                raw_tensors[f"{layer_prefix}.experts.0.w1.weight"],
                raw_tensors[f"{layer_prefix}.experts.1.w1.weight"],
            ]
            moe_2_w1 = [
                raw_tensors[f"{layer_prefix}.experts.2.w1.weight"],
                raw_tensors[f"{layer_prefix}.experts.3.w1.weight"],
            ]
            moe_1_w3 = [
                raw_tensors[f"{layer_prefix}.experts.0.w3.weight"],
                raw_tensors[f"{layer_prefix}.experts.1.w3.weight"],
            ]
            moe_2_w3 = [
                raw_tensors[f"{layer_prefix}.experts.2.w3.weight"],
                raw_tensors[f"{layer_prefix}.experts.3.w3.weight"],
            ]
            moe_1 = torch.cat([torch.stack(moe_1_w1, dim=0), torch.stack(moe_1_w3, dim=0)], dim=1)
            moe_2 = torch.cat([torch.stack(moe_2_w1, dim=0), torch.stack(moe_2_w3, dim=0)], dim=1)
            return moe_1, moe_2

        moe_1, moe_2 = cat_gate("model.layers.0")
        torch.testing.assert_close(model_state["model.layers.0.experts.gate_up_proj.weight"], moe_1)
        torch.testing.assert_close(model_state["model.layers.0.extra_experts.gate_up_proj.weight"], moe_2)

        moe_1, moe_2 = cat_gate("model.layers.1")
        torch.testing.assert_close(model_state["model.layers.1.experts.gate_up_proj.weight"], moe_1)
        torch.testing.assert_close(model_state["model.layers.1.extra_experts.gate_up_proj.weight"], moe_2)

        def stack_down(layer_prefix: str) -> torch.Tensor:
            moe_1 = torch.stack(
                [
                    raw_tensors[f"{layer_prefix}.experts.0.w2.weight"],
                    raw_tensors[f"{layer_prefix}.experts.1.w2.weight"],
                ],
                dim=0,
            )
            moe_2 = torch.stack(
                [
                    raw_tensors[f"{layer_prefix}.experts.2.w2.weight"],
                    raw_tensors[f"{layer_prefix}.experts.3.w2.weight"],
                ],
                dim=0,
            )
            return moe_1, moe_2

        moe_1, moe_2 = stack_down("model.layers.0")
        torch.testing.assert_close(model_state["model.layers.0.experts.down_proj.weight"], moe_1)
        torch.testing.assert_close(model_state["model.layers.0.extra_experts.down_proj.weight"], moe_2)

        moe_1, moe_2 = stack_down("model.layers.1")
        torch.testing.assert_close(model_state["model.layers.1.experts.down_proj.weight"], moe_1)
        torch.testing.assert_close(model_state["model.layers.1.extra_experts.down_proj.weight"], moe_2)

    def test_ernie4_5_vl_moe_conversion_reversed(self):
        model = DummyRoot(PreTrainedConfig(), add_extra_moe=True)

        raw_tensors = {
            "model.layers.0.experts.0.w1.weight": torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
            "model.layers.0.experts.1.w1.weight": torch.tensor([[10.0, 11.0], [12.0, 13.0]]),
            "model.layers.0.experts.2.w1.weight": torch.tensor([[11.0, 12.0], [13.0, 14.0]]),
            "model.layers.0.experts.3.w1.weight": torch.tensor([[12.0, 13.0], [14.0, 15.0]]),
            "model.layers.0.experts.0.w3.weight": torch.tensor([[4.0, 5.0], [6.0, 7.0]]),
            "model.layers.0.experts.1.w3.weight": torch.tensor([[14.0, 15.0], [16.0, 17.0]]),
            "model.layers.0.experts.2.w3.weight": torch.tensor([[15.0, 16.0], [17.0, 18.0]]),
            "model.layers.0.experts.3.w3.weight": torch.tensor([[16.0, 17.0], [18.0, 19.0]]),
            "model.layers.0.experts.0.w2.weight": torch.tensor([[20.0, 21.0], [22.0, 23.0]]),
            "model.layers.0.experts.1.w2.weight": torch.tensor([[24.0, 25.0], [26.0, 27.0]]),
            "model.layers.0.experts.2.w2.weight": torch.tensor([[25.0, 26.0], [27.0, 28.0]]),
            "model.layers.0.experts.3.w2.weight": torch.tensor([[26.0, 27.0], [28.0, 29.0]]),
            "model.layers.1.experts.0.w1.weight": torch.tensor([[30.0, 31.0], [32.0, 33.0]]),
            "model.layers.1.experts.1.w1.weight": torch.tensor([[34.0, 35.0], [36.0, 37.0]]),
            "model.layers.1.experts.2.w1.weight": torch.tensor([[35.0, 36.0], [37.0, 38.0]]),
            "model.layers.1.experts.3.w1.weight": torch.tensor([[36.0, 37.0], [38.0, 39.0]]),
            "model.layers.1.experts.0.w3.weight": torch.tensor([[38.0, 39.0], [40.0, 41.0]]),
            "model.layers.1.experts.1.w3.weight": torch.tensor([[42.0, 43.0], [44.0, 45.0]]),
            "model.layers.1.experts.2.w3.weight": torch.tensor([[43.0, 44.0], [45.0, 46.0]]),
            "model.layers.1.experts.3.w3.weight": torch.tensor([[44.0, 45.0], [46.0, 47.0]]),
            "model.layers.1.experts.0.w2.weight": torch.tensor([[46.0, 47.0], [48.0, 49.0]]),
            "model.layers.1.experts.1.w2.weight": torch.tensor([[50.0, 51.0], [52.0, 53.0]]),
            "model.layers.1.experts.2.w2.weight": torch.tensor([[51.0, 52.0], [53.0, 54.0]]),
            "model.layers.1.experts.3.w2.weight": torch.tensor([[52.0, 53.0], [54.0, 55.0]]),
            "model.layers.0.self_attn.qkv_proj.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            "model.layers.1.self_attn.qkv_proj.weight": torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
            "mlp.w2.weight": torch.tensor([[60.0, 61.0], [62.0, 63.0]]),
        }
        state_dict = {k: v.clone() for k, v in raw_tensors.items()}

        weight_mapping = [
            WeightConverter(
                ["experts.*.w1.weight", "experts.*.w3.weight"],
                ["experts.gate_up_proj.weight", "extra_experts.gate_up_proj.weight"],
                operations=[ErnieFuseAndSplitTextVisionExperts(stack_dim=0, concat_dim=1)],
            ),
            WeightConverter(
                "experts.*.w2.weight",
                ["experts.down_proj.weight", "extra_experts.down_proj.weight"],
                operations=[ErnieFuseAndSplitTextVisionExperts(stack_dim=0, concat_dim=1)],
            ),
            WeightConverter(
                "self_attn.qkv_proj.weight",
                [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                operations=[Chunk(dim=0)],
            ),
            WeightRenaming("mlp.w2.weight", "mlp.down_proj.weight"),
        ]

        # Use the mapping to load
        loading_info, _ = convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(weight_mapping=weight_mapping)
        )
        self.assertTrue(len(loading_info.missing_keys) == 0)
        self.assertTrue(len(loading_info.unexpected_keys) == 0)
        self.assertTrue(len(loading_info.mismatched_keys) == 0)
        self.assertTrue(len(loading_info.conversion_errors) == 0)

        # Try to revert the mapping
        reversed_state_dict = revert_weight_conversion(model, model.state_dict())

        # Make sure both saved state_dict are identical
        self.assertTrue(compare_state_dicts(reversed_state_dict, state_dict))

    def test_qkv_chunk_rope_permute_vision_config(self):
        n_heads = 2
        head_dim = 8

        class RopeProjector(nn.Module):
            def __init__(self, in_dim, out_dim):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(out_dim, in_dim))

        class RopeSelfAttn(nn.Module):
            def __init__(self, fused_qkv: bool = False):
                super().__init__()
                if fused_qkv:
                    self.qkv_proj = RopeProjector(n_heads * head_dim, n_heads * head_dim * 3)
                else:
                    self.q_proj = RopeProjector(n_heads * head_dim, n_heads * head_dim)
                    self.k_proj = RopeProjector(n_heads * head_dim, n_heads * head_dim)
                    self.v_proj = RopeProjector(n_heads * head_dim, n_heads * head_dim)

        class RopeLayer(nn.Module):
            def __init__(self, fused_qkv: bool = False):
                super().__init__()
                self.self_attn = RopeSelfAttn(fused_qkv=fused_qkv)

        class RopeModel(PreTrainedModel):
            base_model_prefix = "model"

            def __init__(self, config, fused_qkv: bool = False):
                super().__init__(config)
                self.layers = nn.ModuleList([RopeLayer(fused_qkv=fused_qkv)])
                self.post_init()

        vision_config = PreTrainedConfig(hidden_size=16, head_dim=8, num_attention_heads=2)
        config = PreTrainedConfig(vision_config=vision_config)
        model = RopeModel(config)
        model_fused = RopeModel(config, fused_qkv=True)

        qkv_weight = torch.randn(3 * vision_config.hidden_size, vision_config.hidden_size, dtype=torch.float32)

        q_proj, k_proj, v_proj = torch.chunk(qkv_weight, 3, dim=0)

        q_proj = q_proj.view(
            vision_config.num_attention_heads, vision_config.head_dim // 2, 2, vision_config.hidden_size
        )
        q_proj = q_proj.transpose(1, 2).reshape(vision_config.hidden_size, vision_config.hidden_size)

        k_proj = k_proj.view(
            vision_config.num_attention_heads, vision_config.head_dim // 2, 2, vision_config.hidden_size
        )
        k_proj = k_proj.transpose(1, 2).reshape(vision_config.hidden_size, vision_config.hidden_size)

        state_dict_fused = {"model.layers.0.self_attn.qkv_proj.weight": qkv_weight.clone()}
        weight_mapping = [
            WeightConverter(
                "self_attn.qkv_proj.weight",
                [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                operations=[VisionUnfuseAndPermuteForRope(dim=0, permute_layer_names=["q_proj", "k_proj"])],
            )
        ]
        load_config = LoadStateDictConfig(weight_mapping=weight_mapping)
        loading_info, _ = convert_and_load_state_dict_in_model(model, state_dict_fused, load_config)

        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        model_state = model.state_dict()
        torch.testing.assert_close(model_state["layers.0.self_attn.q_proj.weight"], q_proj)
        torch.testing.assert_close(model_state["layers.0.self_attn.k_proj.weight"], k_proj)
        torch.testing.assert_close(model_state["layers.0.self_attn.v_proj.weight"], v_proj)

        # Now test if the revert conversion works
        state_dict_unfused = {
            "model.layers.0.self_attn.q_proj.weight": q_proj.clone(),
            "model.layers.0.self_attn.k_proj.weight": k_proj.clone(),
            "model.layers.0.self_attn.v_proj.weight": v_proj.clone(),
        }
        weight_mapping = [
            WeightConverter(
                [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                "self_attn.qkv_proj.weight",
                operations=[
                    VisionFuseAndPermuteForRope(dim=0, permute_layer_names=["q_proj", "k_proj"], inverse=True)
                ],
            )
        ]
        load_config = LoadStateDictConfig(weight_mapping=weight_mapping)
        loading_info, _ = convert_and_load_state_dict_in_model(model_fused, state_dict_unfused, load_config)

        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        model_state = model_fused.state_dict()
        torch.testing.assert_close(model_state["layers.0.self_attn.qkv_proj.weight"], qkv_weight)

    def test_split_to_target_parameter_sizes(self):
        model = DummyModelWithNorm(PreTrainedConfig(), attention_shapes=((4, 2), (2, 2), (2, 2)))
        fused = torch.arange(16.0).reshape(8, 2)
        weight_mapping = [
            WeightConverter(
                "self_attn.qkv_proj.weight",
                ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
                operations=[Split(dim=0)],
            )
        ]
        state_dict = {f"model.layers.{index}.self_attn.qkv_proj.weight": fused.clone() for index in range(2)}

        loading_info, _ = convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(weight_mapping=weight_mapping)
        )

        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})
        model_state = model.state_dict()
        for index in range(2):
            prefix = f"model.layers.{index}.self_attn"
            torch.testing.assert_close(model_state[f"{prefix}.q_proj.weight"], fused[:4])
            torch.testing.assert_close(model_state[f"{prefix}.k_proj.weight"], fused[4:6])
            torch.testing.assert_close(model_state[f"{prefix}.v_proj.weight"], fused[6:])

        reversed_state_dict = revert_weight_conversion(model, model_state)
        reversed_qkv = {key: value for key, value in reversed_state_dict.items() if "qkv_proj" in key}
        self.assertTrue(compare_state_dicts(reversed_qkv, state_dict))

    def test_reverse_renames_the_converter_outputs_many_to_one(self):
        """Test that Converter and Renaming work well together even if they are applied on the same subkey during reverse conversion,
        in the case of a many-to-one conversion during reverse conversion."""
        # The renaming writes the name the converter reads, so the save must convert before it renames back
        model = DummyRoot(PreTrainedConfig(), with_mlp=False)

        # Mapping with both Renaming and Converter applied to the same subkey, i.e. part of the Converter patterns use the
        # result of the Renaming
        weight_mapping = [
            WeightRenaming(r"\.attention\.", ".self_attn."),
            WeightConverter(
                "self_attn.qkv_proj.weight",
                ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
                operations=[Chunk(dim=0)],
            ),
        ]

        state_dict = {
            f"model.layers.{index}.attention.qkv_proj.weight": torch.arange(6.0).reshape(3, 2) + index
            for index in range(2)
        }

        loading_info, _ = convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(weight_mapping=weight_mapping)
        )
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        saved = revert_weight_conversion(model, model.state_dict())
        saved_qkv = {key: value for key, value in saved.items() if "qkv_proj" in key}
        self.assertTrue(compare_state_dicts(saved_qkv, state_dict))

    def test_quantize_on_load_receives_the_checkpoint_dtype(self):
        # Casting to the int8 storage before quantizing would zero the weight
        class QuantizeOp(QuantizationOp):
            def convert(self, input_dict, full_layer_name=None, **kwargs):
                tensor = next(iter(input_dict.values()))
                tensor = tensor[0] if isinstance(tensor, list) else tensor
                received.append(tensor.dtype)
                return {"": (tensor * 10).round().to(torch.int8)}

        class OnTheFlyQuantizer:
            pre_quantized = False
            param_needs_quantization = HfQuantizer.param_needs_quantization

            def weight_converter(self, transform, model, param_name, reverse=False):
                if param_name.endswith("down_proj.weight"):
                    transform.operations = [*transform.operations, QuantizeOp()]
                return transform

        received = []
        model = DummyRoot(PreTrainedConfig(), with_mlp=True)
        model.mlp.down_proj.weight = nn.Parameter(torch.zeros(2, 2, dtype=torch.int8), requires_grad=False)
        state_dict = {"mlp.down_proj.weight": torch.full((2, 2), 0.5)}

        convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(hf_quantizer=OnTheFlyQuantizer(), dtype=torch.float32)
        )

        self.assertEqual(received, [torch.float32])
        self.assertTrue(torch.equal(model.mlp.down_proj.weight, torch.full((2, 2), 5, dtype=torch.int8)))

    def test_mixtral_mini_fp8_cpu_roundtrips(self):
        """Two mini Mixtral CPU fixtures verifying 3-level load/revert:
        1. Dense old-format BF16 -> on-the-fly FP8 -> save back to old-format FP8.
        2. Pre-quantized old-format FP8 -> reload keep-FP8 (bit-exact) -> save again (bit-exact) + reload dequantize=True.
        """
        import tempfile
        from unittest.mock import patch

        from safetensors.torch import load_file

        from transformers import AutoModelForCausalLM, FineGrainedFP8Config, MixtralConfig, MixtralForCausalLM
        from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

        config = MixtralConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=2,
            num_experts_per_tok=2,
        )
        fp8_cfg = FineGrainedFP8Config(weight_block_size=(32, 32))

        with (
            patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None),
            tempfile.TemporaryDirectory() as tmp,
        ):
            torch.manual_seed(0)
            MixtralForCausalLM(config).save_pretrained(f"{tmp}/mixtral_bf16")

            on_the_fly = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/mixtral_bf16", quantization_config=fp8_cfg, device_map="cpu"
            )
            otf_sd = on_the_fly.state_dict()
            self.assertIn("model.layers.0.mlp.experts.gate_up_proj_scale_inv", otf_sd)
            self.assertIn("model.layers.1.mlp.experts.down_proj_scale_inv", otf_sd)
            self.assertEqual(otf_sd["model.layers.0.mlp.experts.gate_up_proj"].dtype, torch.float8_e4m3fn)

            on_the_fly.save_pretrained(f"{tmp}/mixtral_fp8")
            fp8_disk = load_file(f"{tmp}/mixtral_fp8/model.safetensors")
            for layer in (0, 1):
                for expert in (0, 1):
                    for proj in ("w1", "w2", "w3"):
                        w_key = f"model.layers.{layer}.block_sparse_moe.experts.{expert}.{proj}.weight"
                        s_key = f"model.layers.{layer}.block_sparse_moe.experts.{expert}.{proj}.weight_scale_inv"
                        self.assertIn(w_key, fp8_disk)
                        self.assertIn(s_key, fp8_disk)
                        self.assertEqual(fp8_disk[w_key].dtype, torch.float8_e4m3fn)

            reloaded = AutoModelForCausalLM.from_pretrained(f"{tmp}/mixtral_fp8", device_map="cpu")
            rel_sd = reloaded.state_dict()
            self.assertEqual(rel_sd.keys(), otf_sd.keys())
            for k in otf_sd:
                torch.testing.assert_close(rel_sd[k].float(), otf_sd[k].float(), rtol=0, atol=0)

            reloaded.save_pretrained(f"{tmp}/mixtral_fp8_roundtrip")
            fp8_disk_2 = load_file(f"{tmp}/mixtral_fp8_roundtrip/model.safetensors")
            self.assertEqual(fp8_disk_2.keys(), fp8_disk.keys())
            for k in fp8_disk:
                torch.testing.assert_close(fp8_disk_2[k].float(), fp8_disk[k].float(), rtol=0, atol=0)

            dequantized = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/mixtral_fp8",
                quantization_config=FineGrainedFP8Config(weight_block_size=(32, 32), dequantize=True),
                device_map="cpu",
            )
            deq_sd = dequantized.state_dict()
            self.assertFalse(any("scale_inv" in k for k in deq_sd))
            self.assertNotEqual(deq_sd["model.layers.0.mlp.experts.gate_up_proj"].dtype, torch.float8_e4m3fn)

    def test_single_weight_converter_handles_weight_bias_and_scale(self):
        """One `.weight` converter handles `weight`, `bias`, and quant scales; `QuantizationOp` skips `bias`."""

        class MockProj(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(2, 3))
                self.weight_scale = nn.Parameter(torch.zeros(2, 1))
                self.bias = nn.Parameter(torch.zeros(2))

        class MockAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = MockProj()
                self.k_proj = MockProj()
                self.v_proj = MockProj()

        class MockModel(PreTrainedModel):
            base_model_prefix = "model"

            def __init__(self, config):
                super().__init__(config)
                self.self_attn = MockAttn()
                self.post_init()

        class MockQuantizeOp(QuantizationOp):
            def convert(self, input_dict, **kwargs):
                w = input_dict[""]
                scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
                return {"": w / scale, "_scale": scale}

        class MockQuantizer:
            pre_quantized = False
            serialized_names = {"weight_scale": "weight"}
            param_needs_quantization = HfQuantizer.param_needs_quantization

            def weight_converter(self, transform, model, param_name, reverse=False):
                if not reverse and param_name.endswith(".weight"):
                    transform.operations = [*transform.operations, MockQuantizeOp()]
                return transform

        q_w, k_w, v_w = torch.randn(2, 3), torch.randn(2, 3), torch.randn(2, 3)
        q_b, k_b, v_b = torch.randn(2), torch.randn(2), torch.randn(2)
        state_dict = {
            "model.self_attn.qkv_proj.weight": torch.cat([q_w, k_w, v_w], dim=0),
            "model.self_attn.qkv_proj.bias": torch.cat([q_b, k_b, v_b], dim=0),
        }
        mapping = [
            WeightConverter(
                "self_attn.qkv_proj",
                ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                operations=[Chunk(dim=0)],
            )
        ]

        model = MockModel(PreTrainedConfig())
        info, _ = convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(weight_mapping=mapping, hf_quantizer=MockQuantizer())
        )
        self.assertEqual(info.missing_keys, set())
        self.assertEqual(info.unexpected_keys, set())
        self.assertEqual(info.conversion_errors, {})

        for name, raw_w, raw_b in (("q_proj", q_w, q_b), ("k_proj", k_w, k_b), ("v_proj", v_w, v_b)):
            proj = getattr(model.self_attn, name)
            torch.testing.assert_close(proj.weight * proj.weight_scale, raw_w, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(proj.bias, raw_b)

        model.hf_quantizer = MockQuantizer()
        reverted = revert_weight_conversion(model, model.state_dict())
        torch.testing.assert_close(reverted["self_attn.qkv_proj.bias"], state_dict["model.self_attn.qkv_proj.bias"])
        self.assertEqual(reverted["self_attn.qkv_proj.weight"].shape, (6, 3))
        self.assertEqual(reverted["self_attn.qkv_proj.weight_scale"].shape, (6, 1))

    def test_reverse_save_mixed_precision_and_on_the_fly_quantize_cpu(self):
        """Reverse saving end-to-end on CPU:
        1. Mixed-precision Mixtral (layer 0 experts + layer 1 q_proj FP8, rest BF16) -> save back to original
           unfused format -> reload bit-exact with identical module types.
        2. Dense BF16 Mixtral -> `save_pretrained(..., quantization_config=plan)` (quantize on the fly during save,
           leaving live model BF16) -> reload as mixed-precision FP8.
        3. Dense BF16 Llama (no model converters) -> `save_pretrained(..., quantization_config=fp8)` -> reload FP8.
        """
        import tempfile
        from unittest.mock import patch

        from safetensors.torch import load_file

        from transformers import (
            AutoModelForCausalLM,
            FineGrainedFP8Config,
            LlamaConfig,
            LlamaForCausalLM,
            MixtralConfig,
            MixtralForCausalLM,
        )
        from transformers.integrations.finegrained_fp8 import FP8Experts, FP8Linear
        from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

        mixtral_cfg = MixtralConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=2,
            num_experts_per_tok=2,
        )
        fp8_cfg = FineGrainedFP8Config(weight_block_size=(32, 32))
        mix_plan = {
            "layers.0.mlp.experts": fp8_cfg,
            "layers.1.self_attn.q_proj": fp8_cfg,
            "*": None,
        }

        with (
            patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None),
            tempfile.TemporaryDirectory() as tmp,
        ):
            torch.manual_seed(0)
            bf16_mixtral = MixtralForCausalLM(mixtral_cfg)
            bf16_mixtral.save_pretrained(f"{tmp}/mixtral_bf16")

            # 1. Mixed-precision load -> save back to original unfused format -> reload bit-exact
            mixed = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/mixtral_bf16", quantization_config=mix_plan, device_map="cpu"
            )
            self.assertIsInstance(mixed.model.layers[0].mlp.experts, FP8Experts)
            self.assertNotIsInstance(mixed.model.layers[1].mlp.experts, FP8Experts)
            self.assertIsInstance(mixed.model.layers[1].self_attn.q_proj, FP8Linear)
            self.assertNotIsInstance(mixed.model.layers[0].self_attn.q_proj, FP8Linear)

            mixed.save_pretrained(f"{tmp}/mixtral_mixed")
            mixed_disk = load_file(f"{tmp}/mixtral_mixed/model.safetensors")
            self.assertIn("model.layers.0.block_sparse_moe.experts.0.w1.weight_scale_inv", mixed_disk)
            self.assertNotIn("model.layers.1.block_sparse_moe.experts.0.w1.weight_scale_inv", mixed_disk)
            self.assertIn("model.layers.1.self_attn.q_proj.weight_scale_inv", mixed_disk)
            self.assertNotIn("model.layers.0.self_attn.q_proj.weight_scale_inv", mixed_disk)

            reloaded = AutoModelForCausalLM.from_pretrained(f"{tmp}/mixtral_mixed", device_map="cpu")
            self.assertIsInstance(reloaded.model.layers[0].mlp.experts, FP8Experts)
            self.assertNotIsInstance(reloaded.model.layers[1].mlp.experts, FP8Experts)
            self.assertIsInstance(reloaded.model.layers[1].self_attn.q_proj, FP8Linear)
            self.assertNotIsInstance(reloaded.model.layers[0].self_attn.q_proj, FP8Linear)
            mixed_sd, rel_sd = mixed.state_dict(), reloaded.state_dict()
            self.assertEqual(rel_sd.keys(), mixed_sd.keys())
            for k in mixed_sd:
                torch.testing.assert_close(rel_sd[k].float(), mixed_sd[k].float(), rtol=0, atol=0)

            # 2. BF16 Mixtral -> revert_weight_conversion(..., hf_quantizer=plan) quantizing on the fly
            from safetensors.torch import save_file

            from transformers.quantizers.auto import AutoHfQuantizer

            save_plan_quantizer = AutoHfQuantizer.from_plan(mix_plan, mix_plan, pre_quantized=False)
            for q in save_plan_quantizer.all_quantizers:
                q._process_model_before_weight_loading(bf16_mixtral)
            save_plan_quantizer.map_module_to_quantizer(bf16_mixtral)
            otf_disk = revert_weight_conversion(
                bf16_mixtral, bf16_mixtral.state_dict(), hf_quantizer=save_plan_quantizer
            )
            # Live model remains untouched dense BF16
            self.assertNotIsInstance(bf16_mixtral.model.layers[0].mlp.experts, FP8Experts)
            self.assertIn("model.layers.0.block_sparse_moe.experts.0.w1.weight_scale_inv", otf_disk)
            self.assertNotIn("model.layers.1.block_sparse_moe.experts.0.w1.weight_scale_inv", otf_disk)
            self.assertIn("model.layers.1.self_attn.q_proj.weight_scale_inv", otf_disk)
            self.assertNotIn("model.layers.0.self_attn.q_proj.weight_scale_inv", otf_disk)

            # Write to disk with the saved plan config and reload as mixed-precision FP8
            import os

            os.makedirs(f"{tmp}/mixtral_otf_save", exist_ok=True)
            bf16_mixtral.config.quantization_config = save_plan_quantizer.quantization_config
            bf16_mixtral.config.save_pretrained(f"{tmp}/mixtral_otf_save")
            delattr(bf16_mixtral.config, "quantization_config")
            save_file(otf_disk, f"{tmp}/mixtral_otf_save/model.safetensors", metadata={"format": "pt"})
            reloaded_otf = AutoModelForCausalLM.from_pretrained(f"{tmp}/mixtral_otf_save", device_map="cpu")
            self.assertIsInstance(reloaded_otf.model.layers[0].mlp.experts, FP8Experts)
            self.assertNotIsInstance(reloaded_otf.model.layers[1].mlp.experts, FP8Experts)
            self.assertIsInstance(reloaded_otf.model.layers[1].self_attn.q_proj, FP8Linear)

            # 3. BF16 Llama (no model converters) -> revert_weight_conversion(..., hf_quantizer=fp8)
            llama_cfg = LlamaConfig(
                vocab_size=64,
                hidden_size=64,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
            )
            bf16_llama = LlamaForCausalLM(llama_cfg)
            save_fp8_quantizer = AutoHfQuantizer.from_plan({"*": fp8_cfg}, fp8_cfg, pre_quantized=False)
            save_fp8_quantizer._process_model_before_weight_loading(bf16_llama)
            llama_disk = revert_weight_conversion(bf16_llama, bf16_llama.state_dict(), hf_quantizer=save_fp8_quantizer)
            self.assertIn("model.layers.0.self_attn.q_proj.weight_scale_inv", llama_disk)
            self.assertNotIn("lm_head.weight_scale_inv", llama_disk)
            os.makedirs(f"{tmp}/llama_otf_save", exist_ok=True)
            bf16_llama.config.quantization_config = save_fp8_quantizer.quantization_config
            bf16_llama.config.save_pretrained(f"{tmp}/llama_otf_save")
            delattr(bf16_llama.config, "quantization_config")
            save_file(llama_disk, f"{tmp}/llama_otf_save/model.safetensors", metadata={"format": "pt"})
            reloaded_llama = AutoModelForCausalLM.from_pretrained(f"{tmp}/llama_otf_save", device_map="cpu")
            self.assertIsInstance(reloaded_llama.model.layers[0].self_attn.q_proj, FP8Linear)
            self.assertNotIsInstance(reloaded_llama.lm_head, FP8Linear)

    def test_split_modulelist_squeezes_only_the_split_dim(self):
        # One column of block scales per expert keeps its size-1 dim
        scales = torch.arange(4.0).reshape(2, 2, 1)
        split = SplitModulelist(dim=0).convert({"experts.scale": scales}, ["experts.scale"], ["experts.*.scale"])
        self.assertEqual(split["experts.0.scale"].shape, (2, 1))
        self.assertEqual(split["experts.1.scale"].shape, (2, 1))

    def test_many_to_many_requires_an_operation_that_supports_it(self):
        with self.assertRaises(ValueError):
            WeightConverter(["a", "b"], ["c", "d"], operations=[Concatenate(dim=0)])
        WeightConverter(["a", "b"], ["c", "d"], operations=[ErnieFuseAndSplitTextVisionExperts()])

    def test_copy_keeps_force_cpu(self):
        converter = WeightConverter("a", "b", operations=[Concatenate(dim=0)], force_cpu=True)
        self.assertTrue(converter.copy("c", "d", operations=converter.operations).force_cpu)

    def test_reverse_renames_the_converter_outputs_one_to_many(self):
        """Test that Converter and Renaming work well together even if they are applied on the same subkey during reverse conversion,
        in the case of a one-to-many conversion during reverse conversion."""
        # The renaming writes the name the converter reads, so the save must convert before it renames back
        model = DummyRootMerged(PreTrainedConfig(), with_mlp=False)

        # Mapping with both Renaming and Converter applied to the same subkey, i.e. part of the Converter patterns use the
        # result of the Renaming
        weight_mapping = [
            WeightRenaming(r"\.attention\.", ".self_attn."),
            WeightConverter(
                ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
                "self_attn.qkv_proj.weight",
                operations=[Concatenate(dim=0)],
            ),
        ]
        state_dict = {
            "model.layers.0.attention.q_proj.weight": torch.arange(2.0).reshape(1, 2),
            "model.layers.0.attention.k_proj.weight": torch.arange(2.0, 4.0).reshape(1, 2),
            "model.layers.0.attention.v_proj.weight": torch.arange(4.0, 6.0).reshape(1, 2),
            "model.layers.1.attention.q_proj.weight": torch.arange(2.0).reshape(1, 2) + 10,
            "model.layers.1.attention.k_proj.weight": torch.arange(2.0, 4.0).reshape(1, 2) + 10,
            "model.layers.1.attention.v_proj.weight": torch.arange(4.0, 6.0).reshape(1, 2) + 10,
        }

        loading_info, _ = convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(weight_mapping=weight_mapping)
        )
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        saved = revert_weight_conversion(model, model.state_dict())
        saved_qkv = {
            key: value for key, value in saved.items() if any(x in key for x in ["q_proj", "k_proj", "v_proj"])
        }
        self.assertTrue(compare_state_dicts(saved_qkv, state_dict))


class TestConversionMapping(unittest.TestCase):
    def test_group_weight_rename(self):
        model = DummyModelWithNorm(PreTrainedConfig())

        bad_serialized_checkpoints = {
            k.replace("norm1", "norm0").replace("norm2", "norm1"): v.clone() for k, v in model.state_dict().items()
        }
        weight_mapping = [
            GroupWeightRename(
                source_patterns=[r"norm0", r"norm1"],
                target_patterns=[r"norm1", r"norm2"],
            )
        ]

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            bad_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(bad_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == bad_serialized_checkpoints[k]).all())

        # Now, check that using the same conversion with already good keys works when loading and resaving
        good_serialized_checkpoints = {k: v.clone() for k, v in model.state_dict().items()}

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            good_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(good_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == good_serialized_checkpoints[k]).all())

    def test_conv3d_linear_conversion_ops(self):
        weight_name = "patch_embed.proj.weight"
        kernel_size = (2, 2, 2)

        def convert(converter, weight):
            return converter.convert({weight_name: weight}, [weight_name], [weight_name])[weight_name]

        conv_to_linear = Conv3dToLinear(in_channels=3, kernel_size=kernel_size)
        linear_to_conv = LinearToConv3d(in_channels=3, kernel_size=kernel_size)

        conv_weight = torch.randn(2 * 3 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 3, *kernel_size)
        linear_weight = torch.randn(2 * 24, dtype=torch.float32).reshape(2, 24)

        # test conv3d -> linear
        torch.testing.assert_close(convert(conv_to_linear, conv_weight), conv_weight.reshape(2, 24))
        # test linear -> conv3d
        torch.testing.assert_close(convert(linear_to_conv, linear_weight), linear_weight.reshape(2, 3, *kernel_size))
        # test conv3d -> linear -> conv3d round trip
        torch.testing.assert_close(
            convert(conv_to_linear.reverse_op, convert(conv_to_linear, conv_weight)), conv_weight
        )

    def test_register_checkpoint_conversion_mapping(self):
        register_checkpoint_conversion_mapping(
            "foobar",
            [
                WeightRenaming(".block_sparse_moe.gate", ".mlp.gate"),
            ],
        )
        self.assertEqual(len(get_checkpoint_conversion_mapping("foobar")), 1)

    def test_register_checkpoint_conversion_mapping_overwrites(self):
        register_checkpoint_conversion_mapping(
            "foobarbaz",
            [
                WeightRenaming(".block_sparse_moe.gate", ".mlp.gate"),
            ],
        )
        with self.assertRaises(ValueError):
            register_checkpoint_conversion_mapping(
                "foobarbaz",
                [
                    WeightRenaming(".block_sparse_moe.foo", ".mlp.foo"),
                    WeightRenaming(".block_sparse_moe.bar", ".mlp.bar"),
                ],
            )

        register_checkpoint_conversion_mapping(
            "foobarbaz",
            [
                WeightRenaming(".block_sparse_moe.foo", ".mlp.foo"),
                WeightRenaming(".block_sparse_moe.bar", ".mlp.bar"),
            ],
            overwrite=True,
        )

        self.assertEqual(len(get_checkpoint_conversion_mapping("foobarbaz")), 2)

    def test_can_remove_prefix(self):
        model = DummyRoot(PreTrainedConfig())

        bad_serialized_checkpoints = {f"bad_name.{k}": v.clone() for k, v in model.state_dict().items()}
        weight_mapping = [PrefixChange(prefix_to_remove="bad_name")]

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            bad_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict, re-adding the bad prefix
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(bad_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == bad_serialized_checkpoints[k]).all())

        # Now, check that using the same conversion with already good keys works when loading and resaving
        good_serialized_checkpoints = {k: v.clone() for k, v in model.state_dict().items()}

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            good_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict, i.e. it will not re-add the bad prefix since it was
        # not present at loading time
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(good_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == good_serialized_checkpoints[k]).all())

        # Now, use a fresh model, without going trough loading first, so the model won't have `_weight_conversions` attached
        # and the prefix should not be added when saving directly (i.e. the conversion should be dropped)
        model = DummyRoot(PreTrainedConfig())
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        model_state_dict = model.state_dict()
        self.assertEqual(set(model_state_dict.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == model_state_dict[k]).all())

    def test_can_add_prefix(self):
        # we cannot have another param next to the model, otherwise the prefix adding will already be added even with correct
        # checkpoints starting with the prefix
        model = DummyRoot(PreTrainedConfig(), with_mlp=False)

        bad_serialized_checkpoints = {k.removeprefix("model."): v.clone() for k, v in model.state_dict().items()}
        weight_mapping = [PrefixChange(prefix_to_add="model")]

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            bad_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict, re-adding the bad prefix
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(bad_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == bad_serialized_checkpoints[k]).all())

        # Now, check that using the same conversion with already good keys works when loading and resaving
        good_serialized_checkpoints = {k: v.clone() for k, v in model.state_dict().items()}

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            good_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict, i.e. it will not remove the prefix since it was
        # already present at loading time
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(good_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == good_serialized_checkpoints[k]).all())

        # Now, use a fresh model, without going trough loading first, so the model won't have `_weight_conversions` attached
        # and the prefix should not be removed when saving directly (i.e. the conversion should be dropped)
        model = DummyRoot(PreTrainedConfig())
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        model_state_dict = model.state_dict()
        self.assertEqual(set(model_state_dict.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == model_state_dict[k]).all())

    def test_can_remove_prefix_submodule(self):
        model = DummyRoot(PreTrainedConfig())

        bad_serialized_checkpoints = {
            f"model.layers.bad_name.{k.replace('model.layers.', '')}" if "model.layers." in k else k: v.clone()
            for k, v in model.state_dict().items()
        }
        weight_mapping = [PrefixChange(prefix_to_remove="bad_name", model_prefix="model.layers")]

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            bad_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict, re-adding the bad prefix
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(bad_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == bad_serialized_checkpoints[k]).all())

        # Now, check that using the same conversion with already good keys works when loading and resaving
        good_serialized_checkpoints = {k: v.clone() for k, v in model.state_dict().items()}

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            good_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict, i.e. it will not re-add the bad prefix since it was
        # not present at loading time
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(good_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == good_serialized_checkpoints[k]).all())

        # Now, use a fresh model, without going trough loading first, so the model won't have `_weight_conversions` attached
        # and the prefix should not be added when saving directly (i.e. the conversion should be dropped)
        model = DummyRoot(PreTrainedConfig())
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        model_state_dict = model.state_dict()
        self.assertEqual(set(model_state_dict.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == model_state_dict[k]).all())

    def test_can_add_prefix_submodule(self):
        # we cannot have another param next to the model, otherwise the prefix adding will already be added even with correct
        # checkpoints starting with the prefix
        model = DummyRoot(PreTrainedConfig(), with_mlp=False)

        bad_serialized_checkpoints = {k.replace(".layers.", "."): v.clone() for k, v in model.state_dict().items()}
        weight_mapping = [PrefixChange(prefix_to_add="layers", model_prefix="model")]

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            bad_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict, re-adding the bad prefix
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(bad_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == bad_serialized_checkpoints[k]).all())

        # Now, check that using the same conversion with already good keys works when loading and resaving
        good_serialized_checkpoints = {k: v.clone() for k, v in model.state_dict().items()}

        loading_info, _ = convert_and_load_state_dict_in_model(
            model,
            good_serialized_checkpoints,
            LoadStateDictConfig(weight_mapping=copy.deepcopy(weight_mapping)),
        )

        # Assert we can load without issues
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.mismatched_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})

        # Assert that re-saving will lead to the exact same state_dict, i.e. it will not remove the prefix since it was
        # already present at loading time
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(good_serialized_checkpoints.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == good_serialized_checkpoints[k]).all())

        # Now, use a fresh model, without going trough loading first, so the model won't have `_weight_conversions` attached
        # and the prefix should not be removed when saving directly (i.e. the conversion should be dropped)
        model = DummyRoot(PreTrainedConfig())
        saved_state_dict = revert_weight_conversion(model, model.state_dict())
        model_state_dict = model.state_dict()
        self.assertEqual(set(model_state_dict.keys()), set(saved_state_dict.keys()))
        for k, v in saved_state_dict.items():
            self.assertTrue((v == model_state_dict[k]).all())

    def test_class_name_wins_over_model_type(self):
        """Class-name registry entry takes priority over model_type for the same model."""
        register_checkpoint_conversion_mapping("_TstCls", [WeightRenaming(r"^cls_key", "cls_renamed")], overwrite=True)
        register_checkpoint_conversion_mapping(
            "_tst_mtype", [WeightRenaming(r"^type_key", "type_renamed")], overwrite=True
        )

        class _TstCls(PreTrainedModel): ...

        class _TstOther(PreTrainedModel): ...

        # A module whose class name has a registry entry → class entry wins.
        transforms = get_model_conversion_mapping(_TstCls(PreTrainedConfig(model_type="_tst_mtype")), add_legacy=False)
        patterns = [t.source_patterns for t in transforms]
        self.assertIn(["^cls_key"], patterns)
        self.assertNotIn(["^type_key"], patterns)

        # A module with no class entry falls through to the model_type entry.
        transforms = get_model_conversion_mapping(
            _TstOther(PreTrainedConfig(model_type="_tst_mtype")), add_legacy=False
        )
        patterns = [t.source_patterns for t in transforms]
        self.assertIn(["^type_key"], patterns)
        self.assertNotIn(["^cls_key"], patterns)

    def test_sibling_submodels_same_model_type_both_get_transforms(self):
        """Two sibling sub-models sharing a model_type must each get their own scoped transforms.

        Old flat-set deduplication would mark the model_type seen after the first
        sibling and silently skip the second one.  The ancestor-based check must
        allow both because neither sibling is an ancestor of the other.
        """
        register_checkpoint_conversion_mapping(
            "_tst_shared_type", [WeightRenaming(r"^w", "renamed_w")], overwrite=True
        )

        class _TstEncCls(PreTrainedModel): ...

        class _TstDecCls(PreTrainedModel): ...

        class _TstRoot(PreTrainedModel): ...

        child_a = _TstEncCls(PreTrainedConfig(model_type="_tst_shared_type"))
        child_b = _TstDecCls(PreTrainedConfig(model_type="_tst_shared_type"))
        root = _TstRoot(PreTrainedConfig(model_type="_tst_root_only"))
        root.encoder = child_a
        root.decoder = child_b

        transforms = get_model_conversion_mapping(root, add_legacy=False)
        scope_prefixes = [t.scope_prefix for t in transforms]

        # Both siblings must be represented with their own scoped transforms.
        self.assertIn("encoder", scope_prefixes)
        self.assertIn("decoder", scope_prefixes)

    def test_sibling_submodels_same_class_both_get_transforms(self):
        """Two sibling sub-models of the *same* class must each get their own scoped transforms."""
        register_checkpoint_conversion_mapping("_TstSharedCls", [WeightRenaming(r"^w", "renamed_w")], overwrite=True)

        class _TstSharedCls(PreTrainedModel): ...

        class _TstRootSharedCls(PreTrainedModel): ...

        child_a = _TstSharedCls(PreTrainedConfig(model_type="_tst_shared_cls_mtype"))
        child_b = _TstSharedCls(PreTrainedConfig(model_type="_tst_shared_cls_mtype"))
        root = _TstRootSharedCls(PreTrainedConfig(model_type="_tst_root_only2"))
        root.encoder = child_a
        root.decoder = child_b

        transforms = get_model_conversion_mapping(root, add_legacy=False)
        scope_prefixes = [t.scope_prefix for t in transforms]

        self.assertIn("encoder", scope_prefixes)
        self.assertIn("decoder", scope_prefixes)

    def test_child_with_same_model_type_as_root_is_skipped(self):
        """When the root model claims a model_type unscoped, a nested child with the
        same model_type must NOT produce a second (incorrectly scoped) copy of those
        transforms — the root's unscoped transforms already cover all keys."""

        class _TstChildSame(PreTrainedModel): ...

        class _TstRootSame(PreTrainedModel): ...

        register_checkpoint_conversion_mapping(
            "_tst_root_child_shared", [WeightRenaming(r"^w", "renamed_w")], overwrite=True
        )

        child = _TstChildSame(PreTrainedConfig(model_type="_tst_root_child_shared"))
        root = _TstRootSame(PreTrainedConfig(model_type="_tst_root_child_shared"))
        root.submodel = child

        transforms = get_model_conversion_mapping(root, add_legacy=False)
        # Only one unscoped transform (from the root); child must be suppressed.
        self.assertEqual(len(transforms), 1)
        self.assertIsNone(transforms[0].scope_prefix)


if __name__ == "__main__":
    unittest.main()
