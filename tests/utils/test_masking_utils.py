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

import unittest

import pytest
from parameterized import parameterized

from transformers.testing_utils import (
    is_torch_available,
    require_flash_attn,
    require_torch,
    require_torch_accelerator,
    require_torch_greater_or_equal,
    torch_device,
)

from ..test_memory_cleanup_mixin import MemoryCleanupMixin


if is_torch_available():
    import torch
    from torch.nn.attention.flex_attention import create_block_mask

    from transformers import DynamicCache, LlamaConfig, Qwen3NextConfig, StaticCache
    from transformers.cache_utils import DynamicSlidingWindowLayer
    from transformers.masking_utils import (
        add_offsets_to_mask_function,
        bidirectional_mask_function,
        causal_mask_function,
        create_bidirectional_mask,
        create_causal_mask,
        create_chunked_causal_mask,
        create_masks_for_generate,
        create_masks_per_layer,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
        find_packed_sequence_indices,
    )


# fmt: off
EXPECTED_PACKED_MASK = torch.tensor([[[
    [ True, False, False, False, False, False, False, False, False, False],
    [ True,  True, False, False, False, False, False, False, False, False],
    [ True,  True,  True, False, False, False, False, False, False, False],
    [ True,  True,  True,  True, False, False, False, False, False, False],
    [False, False, False, False,  True, False, False, False, False, False],
    [False, False, False, False,  True,  True, False, False, False, False],
    [False, False, False, False, False, False,  True, False, False, False],
    [False, False, False, False, False, False,  True,  True, False, False],
    [False, False, False, False, False, False,  True,  True,  True, False],
    [False, False, False, False, False, False,  True,  True,  True,  True]]],


  [[[ True, False, False, False, False, False, False, False, False, False],
    [ True,  True, False, False, False, False, False, False, False, False],
    [ True,  True,  True, False, False, False, False, False, False, False],
    [ True,  True,  True,  True, False, False, False, False, False, False],
    [ True,  True,  True,  True,  True, False, False, False, False, False],
    [ True,  True,  True,  True,  True,  True, False, False, False, False],
    [False, False, False, False, False, False,  True, False, False, False],
    [False, False, False, False, False, False,  True,  True, False, False],
    [False, False, False, False, False, False,  True,  True,  True, False],
    [False, False, False, False, False, False,  True,  True,  True,  True]
]]], dtype=torch.bool)
# fmt: on


@require_torch
class MaskTest(MemoryCleanupMixin, unittest.TestCase):
    def test_packed_sequence_mask_sdpa(self):
        config = LlamaConfig()
        config._attn_implementation = "sdpa"

        batch_size = 2
        sequence_length = 10

        # First batch has 3 packed sequences of 4, 2 and 4 tokens respectively, second has 2 of 6 and 4 tokens
        position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]])

        causal_mask = create_causal_mask(
            config=config,
            # we only need batch size, seq_length and dtype here - we don't care about the values of the embeddings
            inputs_embeds=torch.empty((batch_size, sequence_length), dtype=torch.float16),
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )

        self.assertTrue((causal_mask == EXPECTED_PACKED_MASK).all())

    def test_packed_sequence_mask_eager(self):
        config = LlamaConfig()
        config._attn_implementation = "eager"

        batch_size = 2
        sequence_length = 10

        # First batch has 3 packed sequences of 4, 2 and 4 tokens respectively, second has 2 of 6 and 4 tokens
        position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]])

        causal_mask = create_causal_mask(
            config=config,
            # we only need batch size, seq_length and dtype here - we don't care about the values of the embeddings
            inputs_embeds=torch.empty((batch_size, sequence_length), dtype=torch.float16),
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )

        min_dtype = torch.finfo(torch.float16).min
        self.assertTrue((causal_mask == torch.where(EXPECTED_PACKED_MASK, 0.0, min_dtype)).all())

    def test_packed_sequence_mask_flex_attention(self):
        config = LlamaConfig()
        config._attn_implementation = "flex_attention"

        batch_size = 2
        sequence_length = 10

        # First batch has 3 packed sequences of 4, 2 and 4 tokens respectively, second has 2 of 6 and 4 tokens
        position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]])

        causal_mask = create_causal_mask(
            config=config,
            # we only need batch size, seq_length and dtype here - we don't care about the values of the embeddings
            inputs_embeds=torch.empty((batch_size, sequence_length), dtype=torch.float16),
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )

        def dummy_mask_mod(b, h, q, kv):
            return EXPECTED_PACKED_MASK[b, h, q, kv]

        EXPECTED_BLOCK_MASK = create_block_mask(dummy_mask_mod, 2, None, 10, 10, device="cpu")

        # We compatre the str representations, as the BlockMask objects themselves cannot easily be compared
        self.assertEqual(causal_mask.to_string(), EXPECTED_BLOCK_MASK.to_string())

    def test_mask_function_snapshots_tensor_offsets(self):
        # Flex evaluates the mask function lazily, after `StaticLayer.update` has advanced the cache's
        # `cumulative_length` (the tensor passed as `q_offset`) in place
        q_offset = torch.tensor(3)
        mask_function = add_offsets_to_mask_function(causal_mask_function, q_offset, 0)
        q_offset.add_(1)
        self.assertFalse(mask_function(0, 0, torch.tensor(0), torch.tensor(4)))

    def test_find_packed_sequence_indices(self):
        position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]])
        EXPECTED_SEQUENCE_INDICES = torch.tensor([[0, 0, 0, 0, 1, 1, 2, 2, 2, 2], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]])
        self.assertTrue((find_packed_sequence_indices(position_ids) == EXPECTED_SEQUENCE_INDICES).all())

    def test_nonpacked_sequence_mask_skip(self):
        config = LlamaConfig()
        config._attn_implementation = "sdpa"

        batch_size = 2
        sequence_length = 10

        # Non-packed sequences
        position_ids = torch.arange(sequence_length)[None, :]

        causal_mask = create_causal_mask(
            config=config,
            # we only need batch size, seq_length and dtype here - we don't care about the values of the embeddings
            inputs_embeds=torch.empty((batch_size, sequence_length), dtype=torch.float16),
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )
        # packed sequence should be skipped
        self.assertTrue(causal_mask is None)

        create_causal_mask_compiled = torch.compile(create_causal_mask, mode="reduce-overhead")
        causal_mask = create_causal_mask_compiled(
            config=config,
            # we only need batch size, seq_length and dtype here - we don't care about the values of the embeddings
            inputs_embeds=torch.empty((batch_size, sequence_length), dtype=torch.float16),
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )
        # cannot be skipped under compile, should result into a triu mask
        self.assertTrue(torch.equal(~torch.ones(*causal_mask.shape).triu(diagonal=1).bool(), causal_mask))

    @require_torch_greater_or_equal("2.14")
    def test_mask_skip_without_padding_mask_under_compile(self):
        """
        Checks whether the mask creation can still be skipped under `torch.compile` if we have no padding mask at all.
        Whether a padding mask is provided is a static property that dynamo guards on - only the checks reading its
        values are data-dependent, and have to be skipped while tracing.

        Requires torch>=2.14: before https://github.com/pytorch/pytorch/pull/176499, dynamo replaced calls to
        `torch.compiler.is_exporting()` by a constant `True`, so we treated `torch.compile` as export and never
        skipped. On older versions the mask is therefore still materialized.
        """
        config = LlamaConfig()
        config._attn_implementation = "sdpa"

        batch_size = 2
        sequence_length = 10
        inputs_embeds = torch.empty((batch_size, sequence_length, 8), dtype=torch.float16, device=torch_device)
        padded_mask = torch.ones(batch_size, sequence_length, dtype=torch.long, device=torch_device)
        padded_mask[0, :3] = 0

        def create_masks(attention_mask):
            causal_mask = create_causal_mask(
                config=config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=None,
            )
            bidirectional_mask = create_bidirectional_mask(
                config=config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )
            return causal_mask, bidirectional_mask

        compiled_create_masks = torch.compile(create_masks, fullgraph=True)

        # Without a padding mask, both masks are skipped in eager as well as under compile
        self.assertEqual(create_masks(None), (None, None))
        self.assertEqual(compiled_create_masks(None), (None, None))

        # With a padding mask, the masks are materialized. Under compile, reading its values must be skipped
        # instead of raising a data-dependent control flow error
        causal_mask, bidirectional_mask = create_masks(padded_mask)
        self.assertIsNotNone(causal_mask)
        self.assertIsNotNone(bidirectional_mask)

        compiled_causal_mask, compiled_bidirectional_mask = compiled_create_masks(padded_mask)
        self.assertIsNotNone(compiled_causal_mask)
        self.assertIsNotNone(compiled_bidirectional_mask)

    @require_torch_greater_or_equal("2.14")
    def test_static_cache_prefill_mask_under_compile(self):
        """
        With a static cache, the query offset is a tensor. A compiled prefill without a padding mask (as in chunked
        prefill) cannot read it to decide whether the cache is empty: the mask must be materialized instead of breaking
        the graph on a data-dependent condition.
        """
        config = LlamaConfig(num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=8)
        config._attn_implementation = "sdpa"

        sequence_length, max_cache_len = 4, 16
        inputs_embeds = torch.empty((1, sequence_length, 8), dtype=torch.float16, device=torch_device)
        cache = StaticCache(config=config, max_cache_len=max_cache_len)
        cache.early_initialization(1, 2, 8, torch.float16, torch_device)

        def create_mask(allow_is_causal_skip=True):
            return create_causal_mask(
                config=config,
                inputs_embeds=inputs_embeds,
                attention_mask=None,
                cache=cache,
                allow_is_causal_skip=allow_is_causal_skip,
            )

        # In eager, the cache is seen to be empty and the mask is skipped
        self.assertIsNone(create_mask())

        compiled_mask = torch.compile(create_mask, fullgraph=True)()
        self.assertTrue(torch.equal(compiled_mask, create_mask(allow_is_causal_skip=False)))

    def test_chunked_mask_with_left_padding_and_large_prefill(self):
        # Make sure we have an attention_chunk_size in the config
        config = LlamaConfig(attention_chunk_size=3, attn_implementation="sdpa")

        batch_size = 2
        sequence_length = 8
        pad_tokens = 4

        input_ids = torch.randint(100, 200, (batch_size, sequence_length))
        attention_mask = torch.tensor(
            [[0 if i < pad_tokens else 1 for i in range(sequence_length)], [1] * sequence_length]
        )
        inputs_embeds = torch.empty_like(input_ids, dtype=torch.float16)
        positions = torch.arange(sequence_length)
        position_ids = torch.empty(batch_size, sequence_length, dtype=positions.dtype)
        position_ids[0, :pad_tokens] = 1
        position_ids[0, pad_tokens:] = torch.arange(sequence_length - pad_tokens)
        position_ids[1, :] = positions

        chunked_attention_mask = create_chunked_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=None,
            position_ids=position_ids,
        )

        # fmt: off
        EXPECTED_CHUNKED_MASK = torch.tensor(
            # Here, for the padded sequence, the chunk size should start correctly at index 4 (otherwise, with 4 padding
            # tokens are chunk_size=3, the first chunk is from indices 0-2, then 3-6 if we don't account for the padding correctly)
            [[[[False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False],
                [False, False, False, False, False, False, False, False],
                [False, False, False, False,  True, False, False, False],
                [False, False, False, False,  True,  True, False, False],
                [False, False, False, False,  True,  True,  True, False],
                [False, False, False, False, False, False, False,  True]]],


            [[[ True, False, False, False, False, False, False, False],
                [ True,  True, False, False, False, False, False, False],
                [ True,  True,  True, False, False, False, False, False],
                [False, False, False,  True, False, False, False, False],
                [False, False, False,  True,  True, False, False, False],
                [False, False, False,  True,  True,  True, False, False],
                [False, False, False, False, False, False,  True, False],
                [False, False, False, False, False, False,  True,  True]]]],
            dtype=torch.bool)
        # fmt: on

        self.assertTrue((chunked_attention_mask == EXPECTED_CHUNKED_MASK).all())

    def test_chunked_mask_with_left_padding_decoding(self):
        # Make sure we have an attention_chunk_size in the config
        config = LlamaConfig(attention_chunk_size=4, attn_implementation="sdpa", num_hidden_layers=1)

        cache = DynamicCache(config=config)
        # Sanity check
        self.assertEqual(len(cache), 1)
        self.assertTrue(isinstance(cache.layers[0], DynamicSlidingWindowLayer))

        # Fill-in the Cache (sequence length is bigger than chunk size here)
        batch_size = 2
        prefill_size = 8
        pad_tokens = 7
        fake_kv = torch.rand(batch_size, 32, prefill_size, 32)
        cache.update(fake_kv, fake_kv, 0, torch.arange(prefill_size))

        # Create a new input after the prefill
        input_ids = torch.randint(100, 200, (batch_size, 1))
        attention_mask = torch.tensor(
            [[0 if i < pad_tokens else 1 for i in range(prefill_size + 1)], [1] * (prefill_size + 1)]
        )
        inputs_embeds = torch.empty_like(input_ids, dtype=torch.float16)
        position_ids = torch.tensor([[prefill_size - pad_tokens], [prefill_size]])

        chunked_attention_mask = create_chunked_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        )

        # To understand a bit more the following expected mask, here is the full 2d mask, where the "|" characters are the chunk
        # separators (where the tokens should stop seeing each other)
        # [0, 0, 0, 0, 0, 0, 0, | 1, 1],    -> due to left padding, the first chunk only starts after the padding tokens
        # [| 1, 1, 1, 1, | 1, 1, 1, 1, | 1]])  -> easy case, each 4 tokens is a new chunk

        # fmt: off
        EXPECTED_CHUNKED_MASK = torch.tensor(
            # Here, for the padded sequence, the chunk size should start correctly at index 7 (the first unpadded
            # index), and so only indices 7 and 8 should be True
            [[[[False, False,  True,  True]]],

            # Here, for the unpadded sequence, the chunks start at index 0. Since we have 9 tokens in total, the last
            # token (index 8) will only see itself (we have 2 full chunks before)
            [[[False, False, False,  True]]]],
            dtype=torch.bool)
        # fmt: on

        self.assertTrue((chunked_attention_mask == EXPECTED_CHUNKED_MASK).all())

    def test_chunked_mask_with_packed_sequences(self):
        # Make sure we have an attention_chunk_size in the config
        config = LlamaConfig(attn_implementation="sdpa", attention_chunk_size=3)

        batch_size = 1
        sequence_length = 11
        # This corresponds to 3 packed sequences, with the 1st and 3rd being of length 4 which is larger than the chunk_size.
        # It also makes sure that without correct re-mapping of indices, the offsets of the chunks would be wrong
        position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3]])
        inputs_embeds = torch.empty((batch_size, sequence_length))

        chunked_attention_mask = create_chunked_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )

        # fmt: off
        EXPECTED_CHUNKED_MASK = torch.tensor(
             [[[[ True, False, False, False, False, False, False, False, False, False, False],
                [ True,  True, False, False, False, False, False, False, False, False, False],
                [ True,  True,  True, False, False, False, False, False, False, False, False],
                [False, False, False,  True, False, False, False, False, False, False, False],
                [False, False, False, False,  True, False, False, False, False, False, False],
                [False, False, False, False,  True,  True, False, False, False, False, False],
                [False, False, False, False,  True,  True,  True, False, False, False, False],
                [False, False, False, False, False, False, False,  True, False, False, False],
                [False, False, False, False, False, False, False,  True,  True, False, False],
                [False, False, False, False, False, False, False,  True,  True,  True, False],
                [False, False, False, False, False, False, False, False, False, False, True]]]],
            dtype=torch.bool)
        # fmt: on

        self.assertTrue((chunked_attention_mask == EXPECTED_CHUNKED_MASK).all())

    def test_chunked_mask_fa_raise_outside_chunk_size(self):
        """Test if we go beyond the chunk size, we raise if trying to create a mask with FA as we cannot respect the pattern"""
        config = LlamaConfig(attention_chunk_size=4, num_hidden_layers=1)
        config._attn_implementation = "flash_attention_2"
        caches = [DynamicCache(config=config), StaticCache(config=config, max_cache_len=8)]

        for cache in caches:
            # Just to make sure
            self.assertEqual(len(cache), 1)
            self.assertTrue(cache.layers[0].is_sliding)

            # Prefill within the chunk_size, until `chunk_size - 1`
            cache.update(torch.rand(1, 2, 3, 8), torch.rand(1, 2, 3, 8), 0)

            # Adding only 1 should work (exactly the window size) and create a None mask since all positions are valid
            mask = create_chunked_causal_mask(
                config=config, inputs_embeds=torch.empty(1, 1, 12), attention_mask=None, cache=cache
            )
            self.assertIsNone(mask)
            # Trying to add 2 more tokens should fail
            with self.assertRaisesRegex(ValueError, "Flash attention cannot handle chunked attention"):
                create_chunked_causal_mask(
                    config=config, inputs_embeds=torch.empty(1, 2, 12), attention_mask=None, cache=cache
                )

            # Adding 1 more token to the cache, so the total is exactly chunk_size
            cache.update(torch.rand(1, 2, 1, 8), torch.rand(1, 2, 1, 8), 0)

            # Trying to add 1 more token should fail
            with self.assertRaisesRegex(ValueError, "Flash attention cannot handle chunked attention"):
                create_chunked_causal_mask(
                    config=config, inputs_embeds=torch.empty(1, 1, 12), attention_mask=None, cache=cache
                )

    def _assert_packed_blockwise_overlay_preserves_isolation(self, mask_fn):
        config = LlamaConfig()
        config._attn_implementation = "sdpa"
        config.sliding_window = 4
        config.attention_chunk_size = 3

        position_ids = torch.tensor([[0, 1, 2, 0, 1, 2]])
        # The two samples reuse block id 0 at different offsets: A = [txt, img, img], B = [img, img, txt]
        block_ids = torch.tensor([[-1, 0, 0, 0, 0, -1]])

        # fmt: off
        EXPECTED = torch.tensor(
             [[[[1, 0, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [0, 0, 0, 1, 1, 0],
                [0, 0, 0, 1, 1, 0],
                [0, 0, 0, 1, 1, 1]]]],
            dtype=torch.bool,
        )
        # fmt: on

        mask = mask_fn(
            config=config,
            inputs_embeds=torch.zeros(1, 6, config.hidden_size),
            attention_mask=None,
            past_key_values=None,
            position_ids=position_ids,
            block_sequence_ids=block_ids,
            allow_is_causal_skip=False,
        )
        self.assertTrue(torch.equal(mask, EXPECTED))

    def test_packed_blockwise_overlay_causal(self):
        self._assert_packed_blockwise_overlay_preserves_isolation(create_causal_mask)

    def test_packed_blockwise_overlay_sliding_window(self):
        self._assert_packed_blockwise_overlay_preserves_isolation(create_sliding_window_causal_mask)

    def test_packed_blockwise_overlay_chunked(self):
        self._assert_packed_blockwise_overlay_preserves_isolation(create_chunked_causal_mask)

    @staticmethod
    def _run_bidirectional_mask(mask_fn, attn_implementation):
        def run_mask_creation(mask_fn, config, inputs_embeds, encoder_mask, cross_mask, encoder_hidden_states):
            encoder_attn_mask = mask_fn(
                config=config,
                inputs_embeds=inputs_embeds,
                attention_mask=encoder_mask,
            )
            cross_attn_mask = mask_fn(
                config=config,
                inputs_embeds=inputs_embeds,
                attention_mask=cross_mask,
                encoder_hidden_states=encoder_hidden_states,
            )
            return encoder_attn_mask, cross_attn_mask

        # We use llama but could be also bert/bart --> we only need the `_attn_implementation` here
        config = LlamaConfig()
        config._attn_implementation = attn_implementation

        # Meta data
        batch_size = 2
        q_length = 10
        kv_length = 5

        inputs_embeds = torch.ones((batch_size, q_length, 1), device=torch_device, dtype=torch.float16)
        encoder_hidden_states = torch.ones((batch_size, kv_length, 1), device=torch_device, dtype=torch.float16)

        encoder_mask = torch.ones_like(inputs_embeds)[..., 0]
        cross_mask = torch.ones_like(encoder_hidden_states)[..., 0]

        # Case 1: Full mask
        full_mask_encoder_1, full_mask_cross_1 = run_mask_creation(
            mask_fn=mask_fn,
            config=config,
            inputs_embeds=inputs_embeds,
            encoder_mask=encoder_mask,
            cross_mask=cross_mask,
            encoder_hidden_states=encoder_hidden_states,
        )
        full_mask_encoder_2, full_mask_cross_2 = run_mask_creation(
            mask_fn=mask_fn,
            config=config,
            inputs_embeds=inputs_embeds,
            encoder_mask=None,
            cross_mask=None,
            encoder_hidden_states=encoder_hidden_states,
        )

        # Case 2: Padding involved
        cross_mask[:, -1] = 0
        encoder_mask[:, -1] = 0

        padded_mask_encoder, padded_mask_cross = run_mask_creation(
            mask_fn=mask_fn,
            config=config,
            inputs_embeds=inputs_embeds,
            encoder_mask=encoder_mask,
            cross_mask=cross_mask,
            encoder_hidden_states=encoder_hidden_states,
        )

        full_masks = (full_mask_encoder_1, full_mask_encoder_2), (full_mask_cross_1, full_mask_cross_2)
        padded_masks = (padded_mask_encoder, padded_mask_cross)
        return full_masks, padded_masks

    def test_bidirectional_mask_cudagraphs(self):
        """
        Checks whether the bidirectional mask creation is compatible with cuda graphs, i.e. we do not into any error
        during this test.
        """
        mask_creation_function = torch.compile(create_bidirectional_mask, mode="reduce-overhead")
        self._run_bidirectional_mask(mask_fn=mask_creation_function, attn_implementation="sdpa")

    def test_bidirectional_mask_skip_eager(self):
        """
        Checks whether the bidirectional mask creation can skip the mask creation if we have a full mask.
        """
        full_masks, padded_mask = self._run_bidirectional_mask(
            mask_fn=create_bidirectional_mask, attn_implementation="eager"
        )

        for alternative_masks in full_masks:
            self.assertTrue(alternative_masks[0] is None)
            self.assertTrue(alternative_masks[1] is None)

        self.assertTrue(padded_mask[0] is not None)
        self.assertTrue(padded_mask[1] is not None)

    @parameterized.expand([(create_causal_mask,), (create_bidirectional_mask,), (create_sliding_window_causal_mask,)])
    @require_flash_attn
    @require_torch_accelerator
    @pytest.mark.flash_attn_test
    def test_flash_attention_raises_on_mask_overlay(self, mask_fn):
        # Flash Attention only receives the padding mask, so it would silently drop the overlay
        config = LlamaConfig(sliding_window=4, attn_implementation="flash_attention_2")
        inputs_embeds = torch.zeros(1, 8, 16)
        with self.assertRaisesRegex(ValueError, "Flash Attention cannot handle mask overlays"):
            mask_fn(
                config, inputs_embeds, attention_mask=None, cache=None, or_mask_function=bidirectional_mask_function
            )

    def test_recurrent_mask_kept_on_continued_multi_token_forward(self):
        """
        Continued multi-token forwards (chunked prefill, cache continuation) must still receive the
        padding mask for recurrent layers, otherwise pad tokens of the new segment leak into the
        linear-attention/conv state. Only single-token decode may skip it.
        """
        config = Qwen3NextConfig(
            hidden_size=32,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            linear_conv_kernel_dim=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
        )
        cache = DynamicCache(config=config)
        # 8 seen tokens, row 0 left-padded with 6 pads; the continued chunk covers the last 4 positions
        attention_mask = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]], device=torch_device)
        inputs_embeds = torch.zeros(2, 4, config.hidden_size, device=torch_device)

        # simulate the state left behind by the first (prefill) chunk
        cache.update_conv_state(torch.zeros(2, 4, config.linear_conv_kernel_dim, device=torch_device), 0)
        self.assertTrue(cache.has_previous_state(0))

        mask = create_recurrent_attention_mask(
            config=config, inputs_embeds=inputs_embeds, attention_mask=attention_mask, cache=cache
        )
        self.assertIsNotNone(mask)
        torch.testing.assert_close(mask, attention_mask[:, -4:])

        # single-token decode keeps skipping the mask (a generated token is never padding)
        decode_embeds = torch.zeros(2, 1, config.hidden_size, device=torch_device)
        decode_mask = create_recurrent_attention_mask(
            config=config, inputs_embeds=decode_embeds, attention_mask=attention_mask, cache=cache
        )
        self.assertIsNone(decode_mask)

    def test_create_masks_for_generate_defers_for_unmapped_layer_types(self):
        """
        `create_masks_for_generate` pre-builds attention masks for compilable caches by mapping each
        `config.layer_types` entry through `LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING`. Hybrid models with a
        non-attention layer type (e.g. ``moe`` / ``mlp`` in Nemotron-H) have no mask function — the helper must
        not raise `KeyError`; instead the raw attention mask is returned so the model can build its own masks.
        """
        config = LlamaConfig(num_hidden_layers=2)
        config.layer_types = ["full_attention", "moe"]
        attention_mask = torch.ones((1, 5), dtype=torch.long, device=torch_device)

        # Must not raise (previously `KeyError: 'moe'`), and defers the raw mask to the model.
        out = create_masks_for_generate(config, inputs_embeds=None, attention_mask=attention_mask, cache=None)
        self.assertIs(out, attention_mask)

        # `None` (no padding) is deferred too.
        self.assertIsNone(create_masks_for_generate(config, inputs_embeds=None, attention_mask=None, cache=None))

    def test_create_masks_per_layer_with_per_layer_sliding_windows(self):
        """Test that the masks are correctly prepared for the correct layers with per_layer_configs."""
        config = LlamaConfig(
            num_hidden_layers=4,
            sliding_window=2,
            layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
            per_layer_config={1: {"sliding_window": 4}},
            attn_implementation="eager",
        )
        mask_kwargs = {
            "inputs_embeds": torch.zeros(1, 6, 8),
            "attention_mask": torch.ones(1, 6, dtype=torch.long),
            "cache": DynamicCache(config=config),
        }

        masks = create_masks_per_layer(config=config, **mask_kwargs)
        self.assertEqual(sorted(masks), [0, 1, 2, 3])
        # Layers needing the same mask share it
        self.assertIs(masks[0], masks[3])
        self.assertEqual(len({id(mask) for mask in masks.values()}), 3)
        for layer_idx, create_mask in enumerate(
            [create_sliding_window_causal_mask, create_sliding_window_causal_mask, create_causal_mask]
        ):
            expected = create_mask(config=config.per_layer_config[layer_idx], layer_idx=layer_idx, **mask_kwargs)
            torch.testing.assert_close(masks[layer_idx], expected)

        # Masks prepared per layer type can't tell the windows apart
        masks_per_type = {"full_attention": masks[2], "sliding_attention": masks[0]}
        with self.assertRaisesRegex(ValueError, "prepared per layer type"):
            create_masks_per_layer(config=config, **{**mask_kwargs, "attention_mask": masks_per_type})

    def test_create_masks_per_layer_maps_masks_prepared_per_layer_type(self):
        """Test that without several values for `sliding_window` or `attention_chunk_size`, the masks are
        remapped to layer indices if they exist per layer-type."""
        config = LlamaConfig(
            num_hidden_layers=3,
            sliding_window=2,
            layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        )
        masks_per_type = {"full_attention": torch.zeros(1), "sliding_attention": torch.ones(1)}
        masks = create_masks_per_layer(
            config=config, inputs_embeds=torch.zeros(1, 6, 8), attention_mask=masks_per_type, cache=None
        )
        for layer_idx, layer_type in enumerate(config.layer_types):
            self.assertIs(masks[layer_idx], masks_per_type[layer_type])

    def test_create_masks_per_layer_rejects_layer_types_with_several_masks(self):
        config = LlamaConfig(
            num_hidden_layers=2,
            sliding_window=2,
            layer_types=["hybrid_sliding", "hybrid_sliding"],
            per_layer_config={1: {"sliding_window": 4}},
        )
        with self.assertRaisesRegex(ValueError, "hybrid_sliding"):
            create_masks_per_layer(config=config, inputs_embeds=torch.zeros(1, 6, 8), attention_mask=None, cache=None)

    def test_causal_mask_default_layer_skips_linear_layers(self):
        """A linear layer is not sliding either, so the default must not pick it over the full-attention layer."""
        config = LlamaConfig(
            num_hidden_layers=4,
            hidden_size=32,
            sliding_window=4,
            attn_implementation="sdpa",
            layer_types=["sliding_attention", "conv", "conv", "full_attention"],
        )
        cache = DynamicCache(config=config)
        self.assertEqual(cache.is_sliding, [True, False, False, False])
        self.assertEqual(cache.is_linear, [False, True, True, False])

        # 10 cached tokens on both attention layers, then decode a single token at position 10
        prefill_size = 10
        inputs_embeds = torch.zeros(1, prefill_size, config.hidden_size)
        attention_mask = torch.ones(1, prefill_size, dtype=torch.long)
        position_ids = torch.arange(prefill_size)[None, :]

        # This must not raise saying that the methods get_seq_length/get_mask_sizes do not exist because they were called on index 1
        # (first non-sliding layer), which is a linear layer that does not have them -> instead it must go to index 3 (full_attention)
        causal_mask = create_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            allow_is_causal_skip=False,
        )
        # This must be correct
        self.assertEqual(causal_mask.shape, (1, 1, prefill_size, prefill_size))
        self.assertTrue((causal_mask == torch.tril(torch.ones(prefill_size, prefill_size))[None, None, :, :]).all())

        # During prefill beyond sliding_window, both sliding and full layers were expected to have the full mask, so now check that after
        # 1 forward, we are still using the full_attention, i.e. the size must not be the sliding_window (i.e. 4)
        fake_kv = torch.rand(1, 2, prefill_size, 8)
        fake_conv_state = torch.rand(1, 8, prefill_size)
        cache.update(fake_kv, fake_kv, layer_idx=0)
        cache.update_conv_state(conv_states=fake_conv_state, layer_idx=1)
        cache.update_conv_state(conv_states=fake_conv_state, layer_idx=2)
        cache.update(fake_kv, fake_kv, layer_idx=3)

        # Mimic decoding 1 token after prefill
        inputs_embeds = torch.zeros(1, 1, config.hidden_size)
        attention_mask = torch.ones(1, prefill_size + 1, dtype=torch.long)
        position_ids = torch.tensor([[prefill_size]])
        causal_mask = create_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            allow_is_causal_skip=False,
        )
        # This must be correct
        self.assertEqual(causal_mask.shape, (1, 1, 1, prefill_size + 1))
        self.assertTrue(causal_mask.all())

    def test_build_selection_mask(self):
        from transformers.masking_utils import build_selection_mask

        # Standard selection with -1 padding, out-of-range indices, duplicates, and boundary indices
        topk_indices = torch.tensor(
            [
                [
                    [0, 2, 2, -1, 10],  # col 0 valid + duplicate + invalid
                    [3, -1, -5, 8, 3],  # col 0 absent + out-of-range (kv_length) + duplicates
                    [-1, -1, 8, 9, -2],  # all invalid
                ]
            ],
            dtype=torch.int32,
        )
        mask = build_selection_mask(topk_indices, kv_length=8)
        expected = torch.tensor(
            [
                [
                    [True, False, True, False, False, False, False, False],
                    [False, False, False, True, False, False, False, False],
                    [False, False, False, False, False, False, False, False],
                ]
            ],
            dtype=torch.bool,
        )
        self.assertEqual(mask.dtype, torch.bool)
        self.assertTrue(mask.is_contiguous())
        self.assertTrue(torch.equal(mask, expected))

        # Edge cases: kv_length == 0, kv_length == 1 (with/without 0), and empty selection dimension
        empty_kv = build_selection_mask(topk_indices, kv_length=0)
        self.assertEqual(empty_kv.shape, (1, 3, 0))
        self.assertEqual(empty_kv.dtype, torch.bool)

        kv1 = build_selection_mask(torch.tensor([[[-1, 0, 2], [-1, -1, 2]]], dtype=torch.int32), kv_length=1)
        self.assertTrue(torch.equal(kv1, torch.tensor([[[True], [False]]], dtype=torch.bool)))

        empty_k = build_selection_mask(torch.empty((2, 4, 0), dtype=torch.int32), kv_length=5)
        self.assertEqual(empty_k.shape, (2, 4, 5))
        self.assertFalse(empty_k.any().item())
