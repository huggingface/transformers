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
    ConversionOps,
    ErnieFuseAndSplitTextVisionExperts,
    FuseWeightNorm,
    GroupWeightRename,
    Interleave,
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
from transformers.utils.import_utils import is_triton_available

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


class DummyConvModel(PreTrainedModel):
    config: PreTrainedConfig

    def __init__(self, config):
        super().__init__(config)
        self.conv = nn.Conv1d(4, 6, kernel_size=3)
        self.conv_t = nn.ConvTranspose1d(6, 4, kernel_size=4, stride=2)
        self.post_init()


class TestConvertAndLoadStateDict(unittest.TestCase):
    def test_fused_weight_shape_round_trip(self):
        """Shape metadata follows the described weight, including fused gate/up saves."""
        for dim, dtype in ((0, torch.int64), (1, torch.int32)):
            with self.subTest(dim=dim, dtype=dtype):
                conversion = WeightConverter(
                    "mlp.fused",
                    ["mlp.gate", "mlp.up"],
                    operations=[Interleave(dim=dim), Chunk(dim=dim)],
                )
                model = SimpleNamespace(_weight_conversions=[conversion], config=PreTrainedConfig())
                original = {
                    f"mlp.{name}.{suffix}": tensor.clone() if suffix == "weight_shape" else tensor + offset
                    for name, offset in (("gate", 0), ("up", 100))
                    for suffix, tensor in (
                        ("weight", torch.arange(64).reshape(4, 16)),
                        ("weight_packed", torch.arange(8, dtype=torch.int32).reshape(4, 2)),
                        ("weight_scale", torch.arange(8, dtype=torch.float32).reshape(4, 2)),
                        ("weight_shape", torch.tensor([4, 16], dtype=dtype)),
                    )
                }
                saved = revert_weight_conversion(model, original)
                self.assertEqual(saved["mlp.fused.weight_shape"].tolist(), list(saved["mlp.fused.weight"].shape))
                self.assertEqual(saved["mlp.fused.weight_shape"].dtype, dtype)
                self.assertEqual(saved["mlp.fused.weight_shape"].device, original["mlp.gate.weight_shape"].device)
                for suffix in ("weight", "weight_packed", "weight_scale"):
                    expected = torch.stack(
                        [original[f"mlp.gate.{suffix}"], original[f"mlp.up.{suffix}"]], dim=dim + 1
                    ).flatten(dim, dim + 1)
                    torch.testing.assert_close(saved[f"mlp.fused.{suffix}"], expected)
                model._weight_conversions = [conversion.reverse_transform()]
                restored = revert_weight_conversion(model, saved)
                self.assertTrue(compare_state_dicts(restored, original))

    def test_inkling_weight_shape_round_trip(self):
        """Use the real checkpoint mapping without allocating mini or full-size weights."""
        for shape in ([512, 128], [24576, 6144]):
            with self.subTest(shape=shape):
                conversion = next(
                    entry
                    for entry in get_checkpoint_conversion_mapping("inkling_mm_model")
                    if entry.source_patterns == ["mlp.w13_dn.weight"]
                )
                # Quantized companion tensors have explicit conversion rules, like HfQuantizer creates on load.
                conversion = conversion.copy(
                    [name + "_shape" for name in conversion.source_patterns],
                    [name + "_shape" for name in conversion.target_patterns],
                    operations=conversion.operations,
                )
                model = SimpleNamespace(_weight_conversions=[conversion], config=PreTrainedConfig())
                original = {
                    f"model.layers.0.mlp.{name}.weight_shape": torch.tensor(shape) for name in ("gate_proj", "up_proj")
                }
                saved = revert_weight_conversion(model, original)
                self.assertEqual(list(saved), ["model.layers.0.mlp.w13_dn.weight_shape"])
                self.assertEqual(next(iter(saved.values())).tolist(), [2 * shape[0], shape[1]])
                model._weight_conversions = [conversion.reverse_transform()]
                self.assertTrue(compare_state_dicts(revert_weight_conversion(model, saved), original))

    def test_concatenate_incompatible_weight_shapes(self):
        with self.assertRaises(RuntimeError):
            Concatenate(dim=0).convert(
                {"gate.weight": torch.tensor([4, 6]), "up.weight": torch.tensor([4, 8])},
                ["gate.weight", "up.weight"],
                ["fused.weight"],
                full_layer_name="mlp.fused.weight_shape",
            )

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
                "model.layers.0.experts.gate_up_proj.weight",
                f"model.layers.0.experts.{idx}.w1.weight",
                "experts.*.w1.weight",
                spawn_materialize(None, tensor, device="cpu", dtype=None, sharding_op=shard_op, tensor_idx=idx),
            )

        for idx, tensor in enumerate(
            [
                torch.tensor([[4.0, 5.0], [6.0, 7.0]]),
                torch.tensor([[14.0, 15.0], [16.0, 17.0]]),
            ]
        ):
            converter.add_tensor(
                "model.layers.0.experts.gate_up_proj.weight",
                f"model.layers.0.experts.{idx}.w3.weight",
                "experts.*.w3.weight",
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
        if is_triton_available():
            from transformers.integrations.finegrained_fp8 import Fp8Dequantize, Fp8Quantize
        else:
            self.skipTest("Fine-grained FP8 integration tests require Triton to be installed.")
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
                self.k_proj = RopeProjector()
                self.v_proj = RopeProjector()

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

        quantizer_cls = type(
            "FineGrainedFP8HfQuantizer",
            (),
            {
                "__init__": lambda self, bs=block_size: setattr(
                    self, "quantization_config", SimpleNamespace(weight_block_size=bs)
                ),
                "param_needs_quantization": lambda self, _model, param_name: param_name.endswith("q_proj.weight"),
                "get_quantize_ops": lambda self: Fp8Quantize(self),
                "pre_quantized": False,
            },
        )
        quantizer = quantizer_cls()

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
        permute_op.config = model.config
        expected_q = permute_op._apply(raw_q)
        expected_k = permute_op._apply(raw_k)
        expected_v = permute_op._apply(raw_v)

        model_state = model.state_dict()
        self.assertFalse(torch.allclose(raw_k, expected_k))
        torch.testing.assert_close(model_state["model.layers.0.self_attn.k_proj.weight"], expected_k)
        torch.testing.assert_close(model_state["model.layers.0.self_attn.v_proj.weight"], expected_v)

        q_weight_key = "model.layers.0.self_attn.q_proj.weight"
        scale_key = "model.layers.0.self_attn.q_proj.weight_scale_inv"
        self.assertIn(scale_key, model_state)
        expected_dtype = torch.float8_e4m3fn if hasattr(torch, "float8_e4m3fn") else torch.int8
        self.assertEqual(model_state[q_weight_key].dtype, expected_dtype)
        self.assertEqual(model_state[q_weight_key].shape, torch.Size((out_dim, in_dim)))
        self.assertEqual(model_state[scale_key].dtype, torch.float32)
        self.assertEqual(
            model_state[scale_key].shape,
            torch.Size((out_dim // block_size[0], in_dim // block_size[1])),
        )

        dequant = Fp8Dequantize(block_size=block_size)
        dequantized_q = dequant.convert(
            [model_state[q_weight_key], model_state[scale_key]],
            context={"quantization_config": quantizer.quantization_config},
        )
        torch.testing.assert_close(dequantized_q, expected_q, rtol=1e-2, atol=1e-2)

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

    def test_rope_permute_grouped_query_attention(self):
        # 4 query heads and 2 key heads of size 4: each head is permuted on its own, so `k_proj` needs 2 heads, not 4
        config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2, head_dim=4)
        permute_op = PermuteForRope()
        raw_q = torch.arange(16.0)[:, None].repeat(1, 3)
        raw_k = torch.arange(8.0)[:, None].repeat(1, 3)

        q = permute_op._permute_for_rope(raw_q, config)
        k = permute_op._permute_for_rope(raw_k, config)
        # interleaved (x0, y0, x1, y1) -> half-split (x0, x1, y0, y1) inside each head
        self.assertEqual(q[:, 0].tolist(), [0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15])
        self.assertEqual(k[:, 0].tolist(), [0, 2, 1, 3, 4, 6, 5, 7])

        reverse_op = permute_op.reverse_op
        torch.testing.assert_close(reverse_op._permute_for_rope(q, config), raw_q)
        torch.testing.assert_close(reverse_op._permute_for_rope(k, config), raw_k)

        # without `head_dim` in the config, the head count is `num_attention_heads` as before
        config = SimpleNamespace(num_attention_heads=4)
        torch.testing.assert_close(permute_op._permute_for_rope(raw_q, config), q)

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

    def test_fuse_weight_norm(self):
        # a checkpoint of weight-normalized convolutions: each weight is saved as its magnitude and direction
        reference = DummyConvModel(PreTrainedConfig())
        for name in ("conv", "conv_t"):
            module = nn.utils.parametrizations.weight_norm(getattr(reference, name))
            with torch.no_grad():
                module.parametrizations.weight.original0.uniform_(0.5, 1.5)
                module.parametrizations.weight.original1.normal_()
        state_dict = {key: value.clone() for key, value in reference.state_dict().items()}
        self.assertIn("conv.parametrizations.weight.original0", state_dict)

        model = DummyConvModel(PreTrainedConfig())
        weight_mapping = [
            WeightConverter(
                ["parametrizations.weight.original0", "parametrizations.weight.original1"],
                "weight",
                operations=[FuseWeightNorm()],
            )
        ]
        loading_info, _ = convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(weight_mapping=weight_mapping)
        )
        self.assertEqual(loading_info.missing_keys, set())
        self.assertEqual(loading_info.unexpected_keys, set())
        self.assertEqual(loading_info.conversion_errors, {})
        # the loaded weights are the ones the parametrization computes at every forward
        for name in ("conv", "conv_t"):
            torch.testing.assert_close(getattr(model, name).weight, getattr(reference, name).weight)
            torch.testing.assert_close(getattr(model, name).bias, getattr(reference, name).bias)

        # saving splits each weight again, as `weight_norm` does when it is applied to the loaded weights
        expected = DummyConvModel(PreTrainedConfig())
        expected.load_state_dict(model.state_dict())
        for name in ("conv", "conv_t"):
            nn.utils.parametrizations.weight_norm(getattr(expected, name))
        reversed_state_dict = revert_weight_conversion(model, model.state_dict())
        self.assertEqual(set(reversed_state_dict), set(state_dict))
        for key, value in expected.state_dict().items():
            torch.testing.assert_close(reversed_state_dict[key], value)

    def test_quantize_on_load_receives_the_checkpoint_dtype(self):
        # Casting to the int8 storage before quantizing would zero the weight
        class QuantizeOp(ConversionOps):
            def convert(self, input_dict, full_layer_name=None, **kwargs):
                tensor = next(iter(input_dict.values()))[0]
                received.append(tensor.dtype)
                return {full_layer_name: (tensor * 10).round().to(torch.int8)}

        class OnTheFlyQuantizer:
            pre_quantized = False

            def param_needs_quantization(self, model, param_name):
                return param_name.endswith("down_proj.weight")

            def get_quantize_ops(self):
                return QuantizeOp()

        received = []
        model = DummyRoot(PreTrainedConfig(), with_mlp=True)
        model.mlp.down_proj.weight = nn.Parameter(torch.zeros(2, 2, dtype=torch.int8), requires_grad=False)
        state_dict = {"mlp.down_proj.weight": torch.full((2, 2), 0.5)}

        convert_and_load_state_dict_in_model(
            model, state_dict, LoadStateDictConfig(hf_quantizer=OnTheFlyQuantizer(), dtype=torch.float32)
        )

        self.assertEqual(received, [torch.float32])
        self.assertTrue(torch.equal(model.mlp.down_proj.weight, torch.full((2, 2), 5, dtype=torch.int8)))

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
