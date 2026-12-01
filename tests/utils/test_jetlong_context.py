# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

import unittest
from types import SimpleNamespace

from transformers import (
    LlamaConfig,
    Phi3Config,
    Qwen2VLTextConfig,
    Qwen3_5TextConfig,
    Qwen3VLTextConfig,
    is_torch_available,
)
from transformers.testing_utils import require_torch


if is_torch_available():
    import torch

    from transformers.cache_utils import DynamicCache, StaticCache
    from transformers.integrations.jetlong_rotary import jetlong_key_coefficients, jetlong_query_coefficients
    from transformers.jetlong_context import (
        commit_jetlong_context,
        jetlong_mrope_axis_assignment,
        prepare_jetlong_context,
    )
    from transformers.modeling_jetlong import jetlong_attention_forward
    from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding
    from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLRotaryEmbedding
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding, apply_rotary_pos_emb
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding


@require_torch
class JetLongContextTest(unittest.TestCase):
    def prepare(self, positions, mask=None, cache=None, inv_freq=None, **kwargs):
        return prepare_jetlong_context(
            {"type": "jetlong", "native_context_length": 3, "local_window": 1},
            positions,
            batch_size=positions.shape[-2],
            attention_mask=mask,
            cache=cache,
            inv_freq=torch.tensor([1.0, 0.5]) if inv_freq is None else inv_freq,
            **kwargs,
        )

    def append(self, cache, context):
        batch, length = context.q_positions.shape[-2:]
        kv = torch.zeros(batch, 1, length, 4)
        cache.update(kv, kv, 0)
        commit_jetlong_context(cache, context)

    def test_packed_groups_use_native_boundaries(self):
        positions = torch.tensor([[9, 10, 11, 20, 21, 22, 23, 24]])
        context = self.prepare(positions)

        self.assertEqual(context.q_segments.tolist(), [[0, 0, 0, 1, 1, 1, 1, 1]])
        self.assertEqual(context.q_relative_positions.tolist(), [[0, 1, 2, 0, 1, 2, 3, 4]])
        self.assertEqual(context.group_size.tolist(), [[1, 1, 1, 2, 2, 2, 2, 2]])
        self.assertEqual(context.varying_group_ids, (1, 2))
        self.assertIsNone(context.group_per_row)
        self.assertTrue(context.active)
        self.assertFalse(context.is_unpadded)
        self.assertTrue(context.is_packed)
        self.assertIs(context.to(torch.device("cpu")), context)
        self.assertTrue(self.prepare(positions, infer_packing=False).is_unpadded)

        query_coefficients = jetlong_query_coefficients(context)
        key_coefficients = jetlong_key_coefficients(context)
        self.assertIs(key_coefficients, jetlong_key_coefficients(context))
        for query_table, key_table in zip(query_coefficients[:2], key_coefficients[:2]):
            torch.testing.assert_close(query_table, key_table, rtol=0, atol=0)

    def test_unmasked_cached_groups_and_bounded_coefficient_retention(self):
        cache = DynamicCache()
        self.append(cache, self.prepare(torch.tensor([[17, 18]]), cache=cache))
        context = self.prepare(torch.tensor([[19, 20, 21, 22, 23]]), cache=cache)
        self.assertTrue(context.is_unpadded)
        self.assertEqual(context.group_size.tolist(), [[1, 2, 2, 2, 3]])
        self.assertEqual(context.varying_group_ids, (1, 2, 3))
        self.assertIsNone(context.group_per_row)
        kept = jetlong_key_coefficients(context, group=2)
        temporary = jetlong_key_coefficients(context, group=3, retain=False)
        self.assertIs(jetlong_key_coefficients(context, group=2), kept)
        self.assertIsNot(jetlong_key_coefficients(context, group=3, retain=False), temporary)
        self.assertNotIn((3, context.k_positions.size(-1)), context._phase_cache)

    def test_padded_cache_preserves_positions_and_batch_transforms(self):
        positions = torch.tensor([[77, 10, 12, 77, 15, 16], [77, 77, 20, 77, 25, 26]])
        mask = torch.tensor([[0, 1, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1]])
        cache = DynamicCache()
        context = self.prepare(positions, mask, cache)
        self.assertEqual(context.q_ordinals.tolist(), [[0, 0, 1, 1, 2, 3], [0, 0, 0, 0, 1, 2]])
        self.assertEqual(context.group_per_row.tolist(), [[2], [1]])
        self.assertFalse(context.is_packed)
        indices = context.valid_indices
        self.assertEqual(
            [(q.tolist(), k.tolist()) for q, k in indices], [([1, 2, 4, 5], [1, 2, 4, 5]), ([2, 4, 5], [2, 4, 5])]
        )
        self.assertIs(indices, context.valid_indices)
        self.assertEqual(context.to(torch.device("meta")).valid_indices[0][0].device.type, "meta")
        self.append(cache, context)

        positions.fill_(0)
        next_positions = torch.tensor([[17, 18, 19], [27, 28, 29]])
        next_mask = torch.cat((mask, torch.ones(2, 3, dtype=mask.dtype)), dim=-1)
        with self.assertRaisesRegex(ValueError, "full attention mask"):
            self.prepare(next_positions, cache=cache)
        context = self.prepare(next_positions, next_mask, cache)
        self.assertEqual(context.q_relative_positions.tolist(), [[7, 8, 9], [7, 8, 9]])
        self.assertEqual(context.group_size.tolist(), [[2, 2, 3], [2, 2, 2]])
        self.append(cache, context)

        cache.reorder_cache(torch.tensor([1, 0]))
        cache.batch_repeat_interleave(2)
        cache.batch_select_indices((0, 2))
        cache.crop(-1)
        self.assertEqual(
            cache._jetlong_metadata[0].tolist(), [[77, 77, 20, 77, 25, 26, 27, 28], [77, 10, 12, 77, 15, 16, 17, 18]]
        )
        cache.crop(-8)
        self.assertIsNone(cache._jetlong_metadata)
        cache.reset()
        self.assertEqual(cache.get_seq_length(), 0)

    def test_custom_mask_and_foreign_cache(self):
        mask = torch.ones(1, 1, 1, 8, dtype=torch.bool)
        context = self.prepare(torch.arange(8)[None], mask)
        self.assertIs(context.mask_override, mask)
        self.assertFalse(context.is_unpadded)
        self.assertEqual(context.to(torch.device("meta")).mask_override.device.type, "meta")

        kv = torch.ones(1, 1, 4, 4)
        foreign = DynamicCache(ddp_cache_data=[(kv, kv)])
        with self.assertRaisesRegex(ValueError, "original positions"):
            self.prepare(torch.tensor([[4]]), cache=foreign)
        static = StaticCache(config=LlamaConfig(num_hidden_layers=1), max_cache_len=8)
        visibility = torch.ones(1, 1, 1, 8, dtype=torch.bool)
        context = self.prepare(torch.arange(4)[None], visibility, cache=static)
        self.assertEqual(context.static_capacity, 8)
        self.assertEqual(context.mask_override.shape, (1, 1, 1, 4))

    def test_custom_visibility_with_independent_padding(self):
        padding = torch.tensor([[0, 0, 1, 1, 1]])
        visibility = padding[:, None, None].bool()
        positions = torch.arange(5)[None]
        cache = DynamicCache()
        self.assertTrue(self.prepare(positions, visibility).active)
        with self.assertRaisesRegex(ValueError, "spanning the batch and all keys"):
            self.prepare(positions, visibility, padding_mask=padding[:, :-1])
        context = self.prepare(positions, visibility, cache, padding_mask=padding)
        self.assertIs(context.mask_override, visibility)
        self.assertFalse(context.active)
        self.assertEqual(context.q_ordinals.tolist(), [[0, 0, 0, 1, 2]])
        self.append(cache, context)

        padding = torch.tensor([[0, 0, 1, 1, 1, 1]])
        visibility = padding[:, None, None].bool()
        context = self.prepare(torch.tensor([[5]]), visibility, cache, padding_mask=padding)
        self.assertEqual(context.group_size.tolist(), [[2]])
        self.assertIsNone(context.valid_indices)
        padding[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "previously cached tokens"):
            self.prepare(torch.tensor([[5]]), visibility, cache, padding_mask=padding)

    def test_native_longrope_history_survives_in_place_updates_and_crop(self):
        config = Phi3Config(
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=12,
            original_max_position_embeddings=4,
            rope_parameters={
                "rope_type": "longrope",
                "factor": 3.0,
                "short_factor": [1.0, 1.0],
                "long_factor": [2.0, 3.0],
                "attention_factor": 1.4,
            },
        )
        rope = Phi3RotaryEmbedding(config)
        cache = DynamicCache()

        def step(positions):
            rope(torch.zeros((*positions.shape, 4)), positions)
            context = self.prepare(
                positions,
                cache=cache,
                inv_freq=rope.inv_freq,
                rope_type=rope.rope_type,
                attention_scaling=rope.attention_scaling,
            )
            self.append(cache, context)
            return context

        short = step(torch.arange(4)[None])
        native_buffer_address = rope.inv_freq.data_ptr()
        short_freq = short.inv_freq.clone()
        long = step(torch.tensor([[4]]))
        self.assertEqual(rope.inv_freq.data_ptr(), native_buffer_address)
        self.assertEqual([span.end for span in long.key_rotary_spans], [4, 5])
        torch.testing.assert_close(short_freq, long.key_rotary_spans[0].inv_freq)
        self.assertFalse(torch.equal(short_freq, long.inv_freq))
        self.assertEqual(long.key_rotary_spans[0].attention_scaling, 1.4)

        later = step(torch.tensor([[5, 6]]))
        self.assertEqual([span.end for span in later.key_rotary_spans], [4, 7])
        self.assertEqual(later.inv_freq.data_ptr(), long.inv_freq.data_ptr())
        cache.crop(-4)
        self.assertEqual([span.end for span in cache._jetlong_rotary_spans], [3])
        recovered = step(torch.tensor([[3]]))
        self.assertEqual(recovered.key_rotary_spans, ())
        torch.testing.assert_close(recovered.inv_freq, short_freq)

    def test_axial_native_pair_assignment_and_coordinates(self):
        params = {"rope_type": "default", "mrope_section": [2, 2, 2]}
        contiguous = Qwen2VLRotaryEmbedding(
            Qwen2VLTextConfig(hidden_size=24, num_attention_heads=2, rope_parameters=params.copy())
        )
        interleaved = Qwen3VLTextRotaryEmbedding(
            Qwen3VLTextConfig(hidden_size=24, num_attention_heads=2, head_dim=12, rope_parameters=params.copy())
        )
        self.assertEqual(jetlong_mrope_axis_assignment(contiguous).tolist(), [0, 0, 1, 1, 2, 2])
        assignment = jetlong_mrope_axis_assignment(interleaved)
        self.assertEqual(assignment.tolist(), [0, 1, 2, 0, 1, 2])

        positions = torch.tensor(
            [[[10, 11, 12, 20, 21, 22, 23]], [[15, 16, 15, 25, 26, 24, 27]], [[18, 17, 19, 28, 29, 29, 30]]]
        )
        packing_positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3]])
        context = self.prepare(
            positions,
            inv_freq=interleaved.inv_freq,
            packing_position_ids=packing_positions,
            axis_assignment=assignment,
        )
        self.assertEqual(context.q_segments.tolist(), [[0, 0, 0, 1, 1, 1, 1]])
        self.assertEqual(
            context.q_relative_positions[:, 0].tolist(),
            [[0, 1, 2, 0, 1, 2, 3], [0, 1, 0, 0, 1, -1, 2], [0, -1, 1, 0, 1, 1, 2]],
        )
        self.assertEqual(context.q_ordinals.tolist(), [[0, 1, 2, 0, 1, 2, 3]])
        self.assertEqual(context.group_size.tolist(), [[1, 1, 1, 2, 2, 2, 2]])

        cache = DynamicCache()
        context = self.prepare(positions, cache=cache, inv_freq=interleaved.inv_freq, axis_assignment=assignment)
        self.append(cache, context)
        cache.batch_repeat_interleave(2)
        cache.batch_select_indices((1,))
        cache.crop(-1)
        torch.testing.assert_close(cache._jetlong_metadata[0], positions[..., :-1])

    def test_axial_partial_rotation_matches_native_bifocal_scores(self):
        rope = Qwen3_5TextRotaryEmbedding(
            Qwen3_5TextConfig(
                hidden_size=32,
                num_attention_heads=2,
                head_dim=16,
                rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.75, "mrope_section": [2, 2, 2]},
            )
        )
        positions = torch.tensor(
            [[[10, 11, 12, 13, 14, 15, 16]], [[15, 16, 15, 25, 26, 24, 27]], [[18, 17, 19, 28, 29, 29, 30]]]
        )
        context = self.prepare(positions, inv_freq=rope.inv_freq, axis_assignment=jetlong_mrope_axis_assignment(rope))
        generator = torch.Generator().manual_seed(38)
        query = torch.randn(1, 2, 7, 16, generator=generator)
        key = torch.randn(1, 1, 7, 16, generator=generator)
        value = torch.randn(1, 1, 7, 16, generator=generator)
        q_native, k_native = apply_rotary_pos_emb(query, key, *rope(query, positions))
        q_group, k_group = apply_rotary_pos_emb(query, key, *rope(query, (positions - positions[..., :1]) // 3))

        ordinals = torch.arange(7)
        distance = ordinals[:, None] - ordinals[None, :]
        near_logits = q_native @ k_native.transpose(-1, -2)
        far_logits = q_group @ k_group.transpose(-1, -2)
        logits = torch.where(distance > 1, far_logits, near_logits) * 0.25
        expected = logits.masked_fill(distance < 0, -torch.inf).softmax(-1)
        module = SimpleNamespace(config=SimpleNamespace(output_attentions=True), is_causal=True)
        output, weights = jetlong_attention_forward(
            module, q_native, k_native, value, None, jetlong_context=context, scaling=0.25
        )

        torch.testing.assert_close(weights, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(output, (expected @ value).transpose(1, 2), atol=1e-6, rtol=1e-5)
