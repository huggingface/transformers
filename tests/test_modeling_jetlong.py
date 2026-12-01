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

import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from parameterized import parameterized

from transformers import AutoConfig, is_torch_available
from transformers.testing_utils import require_torch, require_torch_gpu, torch_device


if is_torch_available():
    import torch

    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        CompileConfig,
        ContinuousBatchingConfig,
        DataCollatorWithFlattening,
        GenerationConfig,
        LlamaConfig,
        LlamaForCausalLM,
    )
    from transformers.cache_utils import Cache, DynamicCache, DynamicLayer, QuantizedCache, StaticCache, StaticLayer
    from transformers.jetlong_context import commit_jetlong_context, prepare_jetlong_context
    from transformers.modeling_jetlong import _tiled_attention, jetlong_attention_forward


POLICY = {"type": "jetlong", "native_context_length": 8, "local_window": 2}


def rotate_raw(states, positions, inv_freq, *, interleaved, amplitude):
    """Direct rotary construction using complex pairs, independent of the production correction."""
    rotary_dim = inv_freq.numel() * 2
    rotary = states[..., :rotary_dim]
    if interleaved:
        pairs = rotary.reshape(*rotary.shape[:-1], -1, 2)
    else:
        pairs = rotary.reshape(*rotary.shape[:-1], 2, -1).transpose(-1, -2)
    phase = (positions[:, None, :, None] if positions.ndim == 2 else positions[:, None, :, :]) * inv_freq
    rotated = torch.view_as_real(torch.view_as_complex(pairs.contiguous()) * torch.polar(amplitude, phase))
    if not interleaved:
        rotated = rotated.transpose(-1, -2)
    return torch.cat((rotated.flatten(-2), states[..., rotary_dim:]), dim=-1)


@require_torch
class JetLongAttentionTest(unittest.TestCase):
    @parameterized.expand([("modernbert", True), ("modernbert", False), ("llama", True), ("llama", False)])
    @torch.no_grad()
    def test_padding_free_model_uses_explicit_sequence_boundaries(self, model_type, return_position_ids):
        torch.manual_seed(67)
        config = AutoConfig.for_model(
            model_type,
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            context_extension={"type": "jetlong", "native_context_length": 4, "local_window": 2},
            attn_implementation="eager",
        )
        model = AutoModel.from_config(config).eval()
        # Exercise the Jet-Long adapter with native FlashAttention metadata on CPU.
        model.config._attn_implementation = "flash_attention_2"
        collate = DataCollatorWithFlattening(return_flash_attn_kwargs=True, return_position_ids=return_position_ids)
        kept = {"input_ids": [1, 3, 5, 7, 9, 2]}
        first = {"input_ids": [1, 11, 12, 13, 14, 2]}
        second = {"input_ids": [1, 21, 22, 23, 24, 2]}
        if model_type == "llama":
            left, right = collate([first, kept]), collate([second, kept])
            position = slice(6, 12)
        else:
            left, right = collate([kept, first]), collate([kept, second])
            position = slice(0, 6)

        output = model(**left).last_hidden_state[:, position]
        other = model(**right).last_hidden_state[:, position]
        torch.testing.assert_close(output, other, rtol=0, atol=0)

    @torch.no_grad()
    def test_single_sequence_flash_boundaries_keep_cache_positions(self):
        torch.manual_seed(67)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            context_extension={"type": "jetlong", "native_context_length": 4, "local_window": 2},
        )
        model = LlamaForCausalLM(config).eval()
        prefix = torch.tensor([[1, 3, 5, 7, 9, 2]])
        cache = model(prefix, use_cache=True).cache
        reference_cache = model(prefix, use_cache=True).cache
        explicitly_bounded = model(
            torch.tensor([[11]]),
            cache=cache,
            use_cache=True,
            cu_seq_lens_q=torch.tensor([0, 1], dtype=torch.int32),
            cu_seq_lens_k=torch.tensor([0, 7], dtype=torch.int32),
            max_length_q=1,
            max_length_k=7,
        )
        reference = model(torch.tensor([[11]]), cache=reference_cache, use_cache=True)
        torch.testing.assert_close(explicitly_bounded.logits, reference.logits, rtol=0, atol=0)
        self.assertEqual(cache._jetlong_metadata[0].shape[-1], 7)

        next_result = model(torch.tensor([[12]]), cache=cache, use_cache=True)
        reference = model(torch.tensor([[12]]), cache=reference_cache, use_cache=True)
        torch.testing.assert_close(next_result.logits, reference.logits, rtol=0, atol=0)

    def test_compiled_attention_consumes_the_same_padding_mask_as_eager(self):
        torch.manual_seed(7)
        device = torch_device
        positions = torch.arange(21, device=device)[None].expand(2, -1)
        padding = torch.ones_like(positions, dtype=torch.bool)
        padding[0, :4] = False
        key = torch.randn(2, 2, 21, 8, device=device)
        value = torch.randn_like(key)
        query = torch.randn(2, 2, 1, 8, device=device)
        cache = DynamicCache()
        inv_freq = torch.logspace(0, -4, 4, device=device)
        prefix = prepare_jetlong_context(
            POLICY, positions[:, :-1], batch_size=2, attention_mask=padding[:, :-1], cache=cache, inv_freq=inv_freq
        )
        cache.update(key[..., :-1, :], value[..., :-1, :], 0)
        commit_jetlong_context(cache, prefix)
        context = prepare_jetlong_context(
            POLICY, positions[:, -1:], batch_size=2, attention_mask=padding, cache=cache, inv_freq=inv_freq
        )
        module = SimpleNamespace(config=SimpleNamespace(output_attentions=False), training=False, is_causal=True)

        def attention(q, k, v, mask):
            return jetlong_attention_forward(module, q, k, v, mask, jetlong_context=context)[0]

        with torch.inference_mode():
            actual = torch.compile(attention, fullgraph=True, backend="eager")(query, key, value, padding)
            expected = attention(query, key, value, padding)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_attention_broadcasts_learned_queries_and_shared_values(self):
        torch.manual_seed(7)
        length = 13
        positions = torch.arange(length, device=torch_device).unsqueeze(0)
        inv_freq = torch.tensor([1.0, 0.021], device=torch_device)
        query = torch.randn(1, 4, length, 4, device=torch_device)
        key = torch.randn(2, 2, length, 4, device=torch_device)
        value = torch.randn(1, 2, length, 3, device=torch_device)
        module = SimpleNamespace(config=SimpleNamespace(output_attentions=False), training=False, is_causal=True)
        context = prepare_jetlong_context(
            POLICY, positions, batch_size=2, attention_mask=None, cache=None, inv_freq=inv_freq
        )
        actual, _ = jetlong_attention_forward(module, query, key, value, None, jetlong_context=context)
        row_context = prepare_jetlong_context(
            POLICY, positions, batch_size=1, attention_mask=None, cache=None, inv_freq=inv_freq
        )
        expected = [
            jetlong_attention_forward(module, query, row, value, None, jetlong_context=row_context)[0]
            for row in key.split(1)
        ]
        torch.testing.assert_close(actual, torch.cat(expected), atol=1e-6, rtol=1e-5)

    @parameterized.expand([(False, True), (True, False)])
    def test_pairwise_reference(self, interleaved, is_causal):
        torch.manual_seed(7)
        length = 19
        device = torch_device
        dtype = torch.float64
        positions = torch.arange(21, 21 + length, device=device).unsqueeze(0)
        frequencies = torch.tensor([1.0, 0.021], dtype=dtype, device=device)
        raw_q = torch.randn(1, 4, length, 8, dtype=dtype, device=device)
        raw_k = torch.randn(1, 2, length, 8, dtype=dtype, device=device)
        value = torch.randn(1, 2, length, 5, dtype=dtype, device=device)
        sinks = torch.randn(4, dtype=dtype, device=device)
        amplitude = torch.tensor(1.2, dtype=dtype, device=device)
        q = rotate_raw(raw_q, positions, frequencies, interleaved=interleaved, amplitude=amplitude)
        k = rotate_raw(raw_k, positions, frequencies, interleaved=interleaved, amplitude=amplitude)
        far_positions = torch.arange(length, device=device).unsqueeze(0) // 3
        far_q = rotate_raw(raw_q, far_positions, frequencies, interleaved=interleaved, amplitude=amplitude)
        far_k = rotate_raw(raw_k, far_positions, frequencies, interleaved=interleaved, amplitude=amplitude)
        order = torch.arange(length, device=device)
        distance = order[:, None] - order[None, :]
        near = q @ k.repeat_interleave(2, dim=1).transpose(-1, -2)
        far = far_q @ far_k.repeat_interleave(2, dim=1).transpose(-1, -2)
        scale, softcap = 0.31, 2.7
        scores = torch.where(distance.abs() <= 2, near, far) * scale
        scores = (scores / softcap).tanh() * softcap
        if is_causal:
            scores = scores.masked_fill(distance < 0, -torch.inf)
        weights = torch.cat((scores, sinks.view(1, 4, 1, 1).expand(1, 4, length, 1)), dim=-1).softmax(-1)[..., :-1]
        expected = (weights @ value.repeat_interleave(2, dim=1)).transpose(1, 2)
        context = prepare_jetlong_context(
            POLICY,
            positions,
            batch_size=1,
            attention_mask=None,
            cache=None,
            inv_freq=frequencies,
            rotary_layout="interleaved" if interleaved else "half_split",
        )
        module = SimpleNamespace(config=SimpleNamespace(output_attentions=True), training=False, is_causal=is_causal)
        output, actual_weights = jetlong_attention_forward(
            module,
            q,
            k,
            value,
            None,
            jetlong_context=context,
            scaling=scale,
            softcap=softcap,
            s_aux=sinks,
        )
        torch.testing.assert_close(output, expected, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(actual_weights, weights, rtol=1e-10, atol=1e-10)

    def test_tiles_additive_mask_and_empty_rows(self):
        torch.manual_seed(6)
        length = 1027
        device = torch_device
        positions = torch.arange(length, device=device).unsqueeze(0)
        frequencies = torch.tensor([0.1], device=device)
        base = torch.zeros(1, 1, length, 2, device=device)
        value = torch.randn_like(base)
        mask = torch.full((1, 1, length, length), -torch.inf, device=device)
        mask[..., 1:, 0] = 0.0
        mask[..., 1:, -1] = 1.0
        context = prepare_jetlong_context(
            POLICY,
            positions,
            batch_size=1,
            attention_mask=mask,
            cache=None,
            inv_freq=frequencies,
        )
        module = SimpleNamespace(config=SimpleNamespace(output_attentions=False), training=False, is_causal=True)
        output, _ = jetlong_attention_forward(module, base, base, value, None, jetlong_context=context, scaling=1.0)
        expected = (value[..., 0, :] + torch.exp(torch.tensor(1.0)) * value[..., -1, :]) / (
            1.0 + torch.exp(torch.tensor(1.0))
        )
        torch.testing.assert_close(output[:, :1], torch.zeros_like(output[:, :1]))
        torch.testing.assert_close(output[:, 1:], expected[:, None].expand_as(output[:, 1:]))

    def test_grouped_phase_survives_large_native_position_offsets(self):
        torch.manual_seed(6)
        order = torch.arange(12, device=torch_device)[None, :]
        positions = order + 100_000_000
        inv_freq = torch.tensor([1.0, 0.13], device=torch_device)
        amplitude = inv_freq.new_tensor(1.0)
        raw = torch.randn(1, 1, 12, 4, device=torch_device)
        base = rotate_raw(raw, positions, inv_freq, interleaved=False, amplitude=amplitude)
        grouped = rotate_raw(raw, order // 2, inv_freq, interleaved=False, amplitude=amplitude)
        distance = order[:, :, None] - order[:, None, :]
        scores = torch.where(distance <= 2, base @ base.transpose(-1, -2), grouped @ grouped.transpose(-1, -2))
        expected = ((scores * 0.5).masked_fill(distance < 0, -torch.inf).softmax(-1) @ raw).transpose(1, 2)
        context = prepare_jetlong_context(
            POLICY, positions, batch_size=1, attention_mask=None, cache=None, inv_freq=inv_freq
        )
        module = SimpleNamespace(config=SimpleNamespace(output_attentions=False), training=False, is_causal=True)
        output, _ = jetlong_attention_forward(module, base, base, raw, None, jetlong_context=context, scaling=0.5)
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)

    def test_sdpa_broadcast_mask_and_position_bias_across_tiles(self):
        length = 1027
        positions = torch.arange(length, device=torch_device)[None, :]
        query = torch.zeros(1, 1, length, 2, dtype=torch.float64, device=torch_device)
        value = torch.linspace(0, 1, length, dtype=torch.float64, device=torch_device)[None, None, :, None]
        mask = torch.ones(1, 1, length, 1, dtype=torch.bool, device=torch_device)
        mask[..., -1, :] = False
        bias = torch.zeros(1, length, dtype=torch.float64, device=torch_device)
        bias[..., -1] = 1.0
        context = prepare_jetlong_context(
            POLICY,
            positions,
            batch_size=1,
            attention_mask=mask,
            cache=None,
            inv_freq=torch.ones(1, dtype=torch.float64, device=torch_device),
        )
        module = SimpleNamespace(config=SimpleNamespace(output_attentions=False), training=False)
        actual, _ = jetlong_attention_forward(
            module, query, query, value, None, jetlong_context=context, position_bias=bias
        )
        sdpa_mask = torch.where(mask, bias, float("-inf"))
        expected = torch.nn.functional.scaled_dot_product_attention(query, query, value, attn_mask=sdpa_mask)
        torch.testing.assert_close(actual, expected.transpose(1, 2), atol=1e-10, rtol=1e-10)

    @parameterized.expand([(1.2, 0.9), (0.0, 0.0)])
    def test_cached_native_basis_and_axial_positions(self, initial_gain, current_gain):
        torch.manual_seed(9)
        device = torch_device
        dtype = torch.float64
        order = torch.arange(12, device=device)[None, :]
        axes = torch.stack((order, order + 7, order // 2 + 23))
        native_positions = torch.stack((axes[0], axes[2]), dim=-1)
        far_positions = (native_positions - native_positions[:, :1]) // 2
        axis_assignment = torch.tensor([0, 2], device=device)
        raw = torch.randn(1, 1, 12, 6, dtype=dtype, device=device)
        value = torch.randn_like(raw)
        initial_freq = torch.tensor([1.0, 0.012], dtype=dtype, device=device)
        current_freq = torch.tensor([0.91, 0.09], dtype=dtype, device=device)
        initial_amplitude = torch.tensor(initial_gain, dtype=dtype, device=device)
        current_amplitude = torch.tensor(current_gain, dtype=dtype, device=device)
        cache = DynamicCache()
        prefix = prepare_jetlong_context(
            POLICY,
            axes[..., :8],
            batch_size=1,
            attention_mask=None,
            cache=cache,
            inv_freq=initial_freq,
            rope_type="dynamic",
            attention_scaling=initial_gain,
            axis_assignment=axis_assignment,
        )
        old_key = rotate_raw(
            raw[:, :, :8], native_positions[:, :8], initial_freq, interleaved=False, amplitude=initial_amplitude
        )
        cache.update(old_key, value[:, :, :8], 0)
        commit_jetlong_context(cache, prefix)
        context = prepare_jetlong_context(
            POLICY,
            axes[..., 8:],
            batch_size=1,
            attention_mask=None,
            cache=cache,
            inv_freq=current_freq,
            rope_type="dynamic",
            attention_scaling=current_gain,
            axis_assignment=axis_assignment,
        )
        current = rotate_raw(
            raw[:, :, 8:], native_positions[:, 8:], current_freq, interleaved=False, amplitude=current_amplitude
        )
        keys, values = cache.update(current, value[:, :, 8:], 0)
        far = rotate_raw(raw, far_positions, current_freq, interleaved=False, amplitude=current_amplitude)
        distance = order[:, 8:, None] - order[:, None, :]
        scores = torch.where(distance <= 2, current @ keys.transpose(-1, -2), far[:, :, 8:] @ far.transpose(-1, -2))
        weights = (scores * 0.5).masked_fill(distance < 0, -torch.inf).softmax(-1)
        expected = (weights @ value).transpose(1, 2)
        module = SimpleNamespace(config=SimpleNamespace(output_attentions=False), training=False, is_causal=True)
        output, _ = jetlong_attention_forward(
            module, current, keys, values, None, jetlong_context=context, scaling=0.5
        )
        torch.testing.assert_close(output, expected, rtol=1e-10, atol=1e-10)


class JetLongConfigTest(unittest.TestCase):
    def test_policy_serialization_and_defaults(self):
        config = AutoConfig.for_model("llama", context_extension={"type": "jetlong", "native_context_length": 8})
        self.assertEqual(config.context_extension, {**POLICY, "local_window": 7})
        with tempfile.TemporaryDirectory() as folder:
            config.save_pretrained(folder)
            self.assertEqual(AutoConfig.from_pretrained(folder).context_extension, config.context_extension)

    @parameterized.expand(
        [(None,), ({"type": "yarn"},), ({**POLICY, "native_context_length": True},), ({**POLICY, "local_window": 8},)]
    )
    def test_rejects_invalid_policy(self, policy):
        if policy is None:
            self.assertIsNone(AutoConfig.for_model("llama").context_extension)
        else:
            with self.assertRaises(ValueError):
                AutoConfig.for_model("llama", context_extension=policy)


@require_torch
class JetLongLlamaTest(unittest.TestCase):
    def make_models(self, attn_implementation="eager", **overrides):
        torch.manual_seed(5)
        settings = {
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "eos_token_id": None,
            "attn_implementation": attn_implementation,
        }
        settings.update(overrides)
        native = LlamaForCausalLM(LlamaConfig(**settings)).eval().to(torch_device)
        extended = LlamaForCausalLM(LlamaConfig(**settings, context_extension=POLICY)).eval().to(torch_device)
        extended.load_state_dict(native.state_dict())
        return native, extended

    @parameterized.expand([("eager",), ("sdpa",)])
    def test_native_short_and_cached_group_transition(self, attn_implementation):
        native, extended = self.make_models(attn_implementation)
        ids = torch.arange(1, 14, device=torch_device).unsqueeze(0)
        with torch.inference_mode():
            short_native = native(ids[:, :8]).logits
            torch.testing.assert_close(extended(ids[:, :8]).logits, short_native, rtol=0, atol=0)
            chunked = extended(ids[:, :7], use_cache=True)
            incremental = extended(ids[:, :7], use_cache=True)

            chunked = extended(ids[:, 7:], cache=chunked.cache)
            pieces = []
            for token in ids[:, 7:].split(1, dim=-1):
                incremental = extended(token, cache=incremental.cache)
                pieces.append(incremental.logits)
            torch.testing.assert_close(chunked.logits, torch.cat(pieces, dim=1), rtol=1e-5, atol=1e-6)
            self.assertGreater((chunked.logits - native(ids).logits[:, 7:]).abs().max().item(), 1e-6)

    def test_mixed_padded_and_packed_sequences(self):
        _, extended = self.make_models()
        short = torch.arange(1, 7, device=torch_device).unsqueeze(0)
        long = torch.arange(1, 14, device=torch_device).unsqueeze(0)
        padded = torch.nn.functional.pad(short, (long.shape[1] - short.shape[1], 0))
        batch = torch.cat((padded, long), dim=0)
        packed = torch.cat((short, long), dim=1)
        positions = torch.cat((torch.arange(short.shape[1]), torch.arange(long.shape[1]))).to(torch_device)[None, :]
        with torch.inference_mode():
            short_output = extended(short, use_cache=False).logits
            long_output = extended(long, use_cache=False).logits
            padded_output = extended(batch, attention_mask=batch.ne(0), use_cache=False).logits
            packed_output = extended(packed, position_ids=positions, use_cache=False).logits
        torch.testing.assert_close(padded_output[0, -short.shape[1] :], short_output[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(padded_output[1], long_output[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(packed_output, torch.cat((short_output, long_output), dim=1), rtol=1e-5, atol=1e-6)

    def test_auto_model_load_and_generate(self):
        native, _ = self.make_models()
        ids = torch.arange(1, 10, device=torch_device)[None, :]
        with tempfile.TemporaryDirectory() as folder:
            native.save_pretrained(folder)
            model = AutoModelForCausalLM.from_pretrained(folder, context_extension=POLICY, use_kernels=False)
            model = model.to(torch_device).eval()
            self.assertEqual(model.config.context_extension, POLICY)
            self.assertEqual(model.generate(ids, max_new_tokens=3).shape, (1, 12))
            self.assertEqual(model.generate(ids, max_new_tokens=3, num_beams=3).shape, (1, 12))

    @parameterized.expand([("dynamic",), ("static",)])
    def test_chunked_prefill_uses_full_prompt_group(self, cache_implementation):
        _, model = self.make_models("sdpa")
        ids = torch.arange(1, 18, device=torch_device).repeat(2, 1)
        ids[0, :6] = 0
        kwargs = {
            "attention_mask": ids.ne(0),
            "max_new_tokens": 3,
            "return_dict_in_generate": True,
            "output_logits": True,
            "cache_implementation": cache_implementation,
        }
        full = model.generate(ids, **kwargs)
        chunked = model.generate(ids, prefill_chunk_size=4, **kwargs)
        torch.testing.assert_close(chunked.sequences, full.sequences, rtol=0, atol=0)
        for actual, expected in zip(chunked.logits, full.logits):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_assisted_prefill_keeps_prompt_group_when_drafts_cross_boundary(self):
        _, model = self.make_models("sdpa")
        ids = torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3]], device=torch_device)
        kwargs = {"max_new_tokens": 5, "return_dict_in_generate": True, "output_logits": True}
        full = model.generate(ids, **kwargs)
        verified_lengths = []

        def record_verification(module, args, inputs):
            verified_lengths.append(inputs["input_ids"].shape[-1])

        hook = model.register_forward_pre_hook(record_verification, with_kwargs=True)
        try:
            assisted = model.generate(ids, prompt_lookup_num_tokens=3, **kwargs)
        finally:
            hook.remove()
        self.assertGreater(verified_lengths[0], POLICY["native_context_length"])
        torch.testing.assert_close(assisted.sequences, full.sequences, rtol=0, atol=0)
        for actual, expected in zip(assisted.logits, full.logits):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_paged_batches_match_individual_chunked_generation(self):
        _, model = self.make_models("sdpa")
        prompts = [list(range(1, 8)), list(range(1, 14)), list(range(6, 23))]
        gen_config = GenerationConfig(max_new_tokens=4, pad_token_id=0, eos_token_id=None, do_sample=False)
        expected = {}
        for prompt in prompts:
            tokens = torch.tensor([prompt], device=torch_device)
            output = model.generate(
                tokens, max_new_tokens=4, do_sample=False, output_logits=True, return_dict_in_generate=True
            )
            continuation = output.sequences[0, len(prompt) :]
            logits = torch.cat(output.logits).log_softmax(dim=-1)
            logprobs = logits.gather(-1, continuation.unsqueeze(-1)).squeeze(-1).tolist()
            expected[tuple(prompt)] = continuation.tolist(), logprobs

        cb_config = ContinuousBatchingConfig(
            max_batch_tokens=8,
            num_blocks=32,
            page_size=8,
            auto_switch_to_flash=False,
            use_cuda_graph=False,
            use_async_batching=False,
            return_logprobs=True,
        )
        actual = model.generate_batch(
            prompts, generation_config=gen_config, continuous_batching_config=cb_config, warmup=False
        )
        self.assertEqual(len(actual), len(expected))
        for request in actual.values():
            self.assertIsNone(request.error)
            tokens, logprobs = expected[tuple(request.prompt_ids)]
            self.assertEqual(request.generated_tokens, tokens)
            torch.testing.assert_close(torch.tensor(request.logprobs), torch.tensor(logprobs), rtol=1e-5, atol=1e-6)

    def test_paged_prefix_sharing_respects_prompt_group(self):
        _, model = self.make_models("sdpa")
        generation = GenerationConfig(max_new_tokens=2, pad_token_id=0, eos_token_id=None, do_sample=False)
        batching = ContinuousBatchingConfig(
            max_batch_tokens=8,
            num_blocks=32,
            page_size=4,
            auto_switch_to_flash=False,
            use_cuda_graph=False,
            use_async_batching=False,
            allow_block_sharing=True,
        )
        prompts = {"original": list(range(1, 12)), "same": list(range(1, 15)), "different": list(range(1, 20))}
        expected = {
            name: model.generate(torch.tensor([prompt], device=torch_device), generation_config=generation)[
                0, len(prompt) :
            ].tolist()
            for name, prompt in prompts.items()
        }
        with model.continuous_batching_context_manager(
            generation, continuous_batching_config=batching, warmup=False
        ) as manager:
            request = manager.add_request(prompts["original"], request_id="original")
            first = manager.get_result(request, timeout=20)
            self.assertIsNotNone(first)
            self.assertEqual(first.generated_tokens, expected["original"])

            cache = manager.batch_processor.cache
            search_prefix = cache.search_prefix_match
            matches = {}

            def record_match(request_id, prompt):
                matches[request_id] = search_prefix(request_id, prompt)
                return matches[request_id]

            with patch.object(cache, "search_prefix_match", side_effect=record_match):
                for name in ("same", "different"):
                    request = manager.add_request(prompts[name], request_id=name)
                    result = manager.get_result(request, timeout=20)
                    self.assertIsNotNone(result)
                    self.assertIsNone(result.error)
                    self.assertEqual(result.generated_tokens, expected[name])
            self.assertGreaterEqual(matches["same"], 8)
            self.assertEqual(matches["different"], 0)

    @require_torch_gpu
    def test_paged_cuda_graph_replays_with_different_requests(self):
        _, model = self.make_models("sdpa")
        model = model.to(dtype=torch.bfloat16)
        prompts = [list(range(2, 9)), list(range(1, 13)), list(range(4, 20))]
        generation = GenerationConfig(max_new_tokens=4, pad_token_id=0, eos_token_id=None, do_sample=False)
        expected = {
            tuple(prompt): model.generate(torch.tensor([prompt], device=torch_device), generation_config=generation)[
                0, len(prompt) :
            ].tolist()
            for prompt in prompts
        }
        batching = ContinuousBatchingConfig(
            max_batch_tokens=8,
            num_blocks=32,
            page_size=4,
            auto_switch_to_flash=False,
            use_cuda_graph=True,
            use_async_batching=True,
            q_padding_interval_size=4,
            kv_padding_interval_size=16,
        )
        actual = model.generate_batch(
            prompts, generation_config=generation, continuous_batching_config=batching, warmup=False
        )
        self.assertEqual(len(actual), len(expected))
        for result in actual.values():
            self.assertIsNone(result.error)
            self.assertEqual(result.generated_tokens, expected[tuple(result.prompt_ids)])

    @parameterized.expand([("dynamic",), ("longrope",)])
    def test_paged_rope_basis_changes_during_chunked_prefill(self, rope_type):
        rope = {"rope_type": rope_type, "factor": 4.0}
        if rope_type == "longrope":
            rope.update(
                original_max_position_embeddings=8,
                short_factor=[1.0] * 4,
                long_factor=[2.0, 3.0, 4.0, 5.0],
            )
        _, model = self.make_models(
            "sdpa", rope_parameters=rope, max_position_embeddings=8 if rope_type == "dynamic" else 32
        )
        paged_model = copy.deepcopy(model)
        tokens = torch.arange(1, 15, device=torch_device)[None]
        config = GenerationConfig(
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=None,
            output_logits=True,
            return_dict_in_generate=True,
            prefill_chunk_size=4,
        )
        expected = model.generate(tokens, generation_config=config)
        continued = expected.sequences[0, tokens.shape[-1] :]
        logprobs = torch.cat(expected.logits).log_softmax(dim=-1).gather(-1, continued[:, None]).squeeze(-1)

        batching = ContinuousBatchingConfig(
            max_batch_tokens=4,
            num_blocks=32,
            page_size=4,
            auto_switch_to_flash=False,
            use_cuda_graph=False,
            use_async_batching=False,
            return_logprobs=True,
        )
        actual = paged_model.generate_batch(
            tokens.tolist(), generation_config=config, continuous_batching_config=batching, warmup=False
        )["req_0"]
        self.assertIsNone(actual.error)
        self.assertEqual(actual.generated_tokens, continued.tolist())
        torch.testing.assert_close(torch.tensor(actual.logprobs), logprobs.cpu(), rtol=1e-5, atol=1e-6)

    def test_static_cache_with_capacity_mask_and_cropped_prefix(self):
        _, model = self.make_models("sdpa")
        ids = torch.arange(1, 16, device=torch_device).repeat(2, 1)
        ids[0, :3] = 0
        mask = ids.ne(0)
        static = StaticCache(config=model.config, max_cache_len=24)
        with torch.inference_mode():
            dynamic = model(ids[:, :11], attention_mask=mask[:, :11], use_cache=True).cache
            model(ids[:, :11], attention_mask=mask[:, :11], cache=static)

            expected = model(ids[:, 11:14], attention_mask=mask[:, :14], cache=dynamic)
            actual = model(ids[:, 11:14], attention_mask=mask[:, :14], cache=static)
            torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)

            static.crop(-2)
            dynamic.crop(-2)
            expected = model(ids[:, 13:14], attention_mask=mask[:, :13], cache=dynamic)
            capacity_mask = torch.nn.functional.pad(mask[:, :13], (0, 11))
            actual = model(ids[:, 13:14], attention_mask=capacity_mask, cache=static)
            torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)

            expected = model.generate(ids[:, :11], attention_mask=mask[:, :11], max_new_tokens=3)
            actual = model.generate(
                ids[:, :11], attention_mask=mask[:, :11], max_new_tokens=3, cache_implementation="static"
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @parameterized.expand([(False,), (True,)])
    def test_compiled_static_decode_uses_one_graph(self, padded):
        _, model = self.make_models("sdpa")
        ids = torch.arange(1, 18, device=torch_device).repeat(2, 1)
        if padded:
            ids[0, :3] = 0
        mask = ids.ne(0)
        capacity, prefix_length = 24, 7
        eager_cache = StaticCache(config=model.config, max_cache_len=capacity)
        compiled_cache = StaticCache(config=model.config, max_cache_len=capacity)
        graphs = []

        def collect_graph(graph_module, _):
            graphs.append(graph_module)
            return graph_module.forward

        def arguments(length):
            if not padded:
                return {}
            return {"attention_mask": torch.nn.functional.pad(mask[:, :length], (0, capacity - length))}

        with torch.inference_mode():
            for cache in (eager_cache, compiled_cache):
                model(ids[:, :prefix_length], cache=cache, **arguments(prefix_length))
            compiled = torch.compile(model, backend=collect_graph, fullgraph=True, dynamic=False)
            for index in range(prefix_length, ids.shape[-1]):
                token = ids[:, index : index + 1]
                kwargs = arguments(index + 1)
                expected = model(token, cache=eager_cache, **kwargs).logits
                actual = compiled(token, cache=compiled_cache, **kwargs).logits
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

            cursor = compiled_cache._jetlong_static_length
            eager_cache.crop(-1)
            compiled_cache.crop(-1)
            self.assertIs(compiled_cache._jetlong_static_length, cursor)
            self.assertEqual(int(cursor), ids.shape[-1] - 1)
            kwargs = arguments(ids.shape[-1])
            expected = model(ids[:, -1:], cache=eager_cache, **kwargs).logits
            actual = compiled(ids[:, -1:], cache=compiled_cache, **kwargs).logits
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(int(compiled_cache.get_seq_length()), ids.shape[-1])
        self.assertEqual(len(graphs), 1)

    def test_compiled_static_cache_accepts_logical_position_bias(self):
        _, model = self.make_models("sdpa")
        ids = torch.arange(1, 13, device=torch_device)[None, :]
        eager_cache = StaticCache(config=model.config, max_cache_len=20)
        compiled_cache = StaticCache(config=model.config, max_cache_len=20)
        bias = torch.linspace(0, 2, ids.shape[-1], device=torch_device)
        with torch.inference_mode():
            for cache in (eager_cache, compiled_cache):
                model(ids[:, :-1], cache=cache)
            expected = model(ids[:, -1:], cache=eager_cache, position_bias=bias).logits
            compiled = torch.compile(model, backend="eager", fullgraph=True)
            actual = compiled(ids[:, -1:], cache=compiled_cache, position_bias=bias).logits
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_export_dynamic_lengths_in_jetlong_attention(self):
        _, model = self.make_models("sdpa")
        tokens = torch.arange(1, 14, device=torch_device)[None]
        sequence_length = torch.export.Dim("tokens", min=9, max=20)
        with torch.no_grad():
            exported = torch.export.export(
                model,
                (tokens,),
                kwargs={"use_cache": False},
                dynamic_shapes={"input_ids": {1: sequence_length}, "use_cache": None},
                strict=True,
            ).module()
            for length in (9, 20):
                inputs = torch.arange(1, length + 1, device=torch_device)[None]
                torch.testing.assert_close(
                    exported(inputs, use_cache=False).logits,
                    model(inputs, use_cache=False).logits,
                    atol=1e-6,
                    rtol=1e-5,
                )

    def test_quantized_cache_retains_jetlong_positions(self):
        _, model = self.make_models("sdpa")
        ids = torch.arange(1, 14, device=torch_device)[None, :]
        cache = QuantizedCache(backend="fp8", config=model.config)
        with torch.inference_mode():
            model(ids[:, :11], cache=cache)
            out = model(ids[:, 11:], cache=cache)
        self.assertEqual(cache.get_seq_length(), ids.shape[-1])
        self.assertEqual(cache.layers[0]._quantized_keys[0].dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(cache._jetlong_metadata[0], torch.arange(13, device=torch_device)[None, :])
        self.assertTrue(torch.isfinite(out.logits).all().item())

    def test_cache_constructed_from_native_layers(self):
        _, model = self.make_models("sdpa")
        tokens = torch.arange(1, 14, device=torch_device)[None]
        layers = model.config.num_hidden_layers
        dynamic = Cache(layers=[DynamicLayer() for _ in range(layers)])
        static = Cache(layers=[StaticLayer(max_cache_len=24) for _ in range(layers)])
        with torch.inference_mode():
            reference = model(tokens[:, :9], use_cache=True).cache
            model(tokens[:, :9], cache=dynamic)
            model(tokens[:, :9], cache=static)
            expected = model(tokens[:, 9:], cache=reference).logits
            torch.testing.assert_close(model(tokens[:, 9:], cache=dynamic).logits, expected, atol=0, rtol=0)
            torch.testing.assert_close(model(tokens[:, 9:], cache=static).logits, expected, atol=0, rtol=0)

        eager = model.generate(tokens, max_new_tokens=4, disable_compile=True)
        static = Cache(layers=[StaticLayer(max_cache_len=24) for _ in range(layers)])
        compile_config = CompileConfig(backend="eager", fullgraph=True)
        compile_config._compile_all_devices = True
        with patch.object(model, "get_compiled_call", wraps=model.get_compiled_call) as compile_call:
            compiled = model.generate(tokens, cache=static, max_new_tokens=4, compile_config=compile_config)
        compile_call.assert_called_once()
        torch.testing.assert_close(compiled, eager, atol=0, rtol=0)

    @parameterized.expand([("dynamic",), ("static",)])
    @require_torch_gpu
    def test_offloaded_cache_matches_device_cache(self, implementation):
        _, model = self.make_models("sdpa")
        model = model.to(dtype=torch.bfloat16)
        ids = torch.arange(1, 18, device=torch_device).repeat(2, 1)
        ids[0, :3] = 0
        cache_class = DynamicCache if implementation == "dynamic" else StaticCache
        options = {"max_cache_len": 24} if implementation == "static" else {}
        cached = cache_class(config=model.config, **options)
        offloaded = cache_class(config=model.config, offloading=True, **options)
        with torch.inference_mode():
            for start, end in ((0, 13), (13, 16), (16, 17)):
                inputs = {"input_ids": ids[:, start:end], "attention_mask": ids[:, :end].ne(0)}
                expected = model(**inputs, cache=cached).logits
                actual = model(**inputs, cache=offloaded).logits
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_jetlong_preserves_llama3_rotary_parameters(self):
        base, _ = self.make_models()
        settings = base.config.to_dict()
        settings.update(
            rope_parameters={
                "rope_type": "llama3",
                "rope_theta": 500_000.0,
                "factor": 8.0,
                "original_max_position_embeddings": 8,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
            }
        )
        base = LlamaForCausalLM(LlamaConfig(**settings)).to(torch_device).eval()
        extended = LlamaForCausalLM(LlamaConfig(**{**settings, "context_extension": POLICY})).to(torch_device).eval()
        extended.load_state_dict(base.state_dict())
        torch.testing.assert_close(base.model.rotary_emb.inv_freq, extended.model.rotary_emb.inv_freq, rtol=0, atol=0)
        tokens = torch.arange(1, 9, device=torch_device)[None, :]
        with torch.inference_mode():
            torch.testing.assert_close(base(tokens).logits, extended(tokens).logits, rtol=0, atol=0)

    def test_reject_untracked_prefix_cache(self):
        native, extended = self.make_models()
        ids = torch.arange(1, 10, device=torch_device)[None, :]
        with torch.inference_mode():
            cache = native(ids, use_cache=True).cache
            self.assertIsInstance(cache, DynamicCache)
            with self.assertRaisesRegex(ValueError, "original positions"):
                extended(ids[:, :1], cache=cache)

    def test_generated_model_does_not_implicitly_gain_support(self):
        config = AutoConfig.for_model(
            "apertus",
            vocab_size=32,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            context_extension=POLICY,
        )
        with self.assertRaisesRegex(ValueError, "Jet-Long is not supported.*apertus"):
            AutoModel.from_config(config)


@require_torch
class JetLongSpecializedLayerTest(unittest.TestCase):
    MLA = {
        "kv_lora_rank": 8,
        "q_lora_rank": 8,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 8,
        "first_k_dense_replace": 2,
        "num_key_value_heads": 4,
    }
    GEMMA_SHARED = {
        "num_hidden_layers": 4,
        "num_kv_shared_layers": 2,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        "head_dim": 8,
        "hidden_size_per_layer_input": 8,
        "vocab_size_per_layer_input": 32,
        "sliding_window": 4,
    }

    @parameterized.expand(
        [
            ("deepseek_v2", MLA, True, 2),
            ("deepseek_v3", {**MLA, "rope_interleave": True}, True, 2),
            ("glm4_moe_lite", {**MLA, "mlp_layer_types": ["dense", "dense"]}, True, 2),
            ("mistral4", MLA, True, 2),
            ("diffllama", {}, True, 4),
            ("falcon", {"alibi": False}, True, 2),
            ("gemma3n_text", {**GEMMA_SHARED, "altup_num_inputs": 2, "laurel_rank": 4}, True, 2),
            ("gemma4_text", {**GEMMA_SHARED, "global_head_dim": 16}, True, 2),
            (
                "gpt_oss",
                {
                    "num_local_experts": 4,
                    "num_experts_per_tok": 2,
                    "layer_types": ["full_attention", "sliding_attention"],
                    "sliding_window": 4,
                },
                True,
                1,
            ),
            (
                "llama4_text",
                {
                    "no_rope_layers": [1, 0],
                    "use_qk_norm": True,
                    "moe_layers": [],
                    "layer_types": ["full_attention", "full_attention"],
                },
                True,
                1,
            ),
            (
                "modernbert",
                {
                    "layer_types": ["full_attention", "sliding_attention"],
                    "local_attention": 8,
                    "cls_token_id": 1,
                    "sep_token_id": 2,
                },
                False,
                1,
            ),
            ("nomic_bert", {}, False, 2),
            ("jina_embeddings_v3", {}, False, 2),
        ]
    )
    def test_native_short_and_extended_layers(self, model_type, overrides, causal, expected_dispatches):
        torch.manual_seed(12)
        kwargs = {
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "attn_implementation": "eager",
            **overrides,
        }
        native = AutoModel.from_config(AutoConfig.for_model(model_type, **kwargs)).to(torch_device).eval()
        extended = AutoModel.from_config(AutoConfig.for_model(model_type, **kwargs, context_extension=POLICY))
        extended = extended.to(torch_device).eval()
        extended.load_state_dict(native.state_dict())
        ids = torch.arange(1, 14, device=torch_device)[None, :]
        forward_kwargs = {"use_cache": True} if causal else {}
        with (
            torch.inference_mode(),
            patch("transformers.modeling_jetlong._tiled_attention", wraps=_tiled_attention) as op,
        ):
            short = extended(ids[:, :8], **forward_kwargs).last_hidden_state
            torch.testing.assert_close(short, native(ids[:, :8], **forward_kwargs).last_hidden_state, rtol=0, atol=0)
            self.assertEqual(op.call_count, 0)
            result = extended(ids, **forward_kwargs)
            self.assertEqual(op.call_count, expected_dispatches)
            self.assertTrue(result.last_hidden_state.isfinite().all())
            self.assertFalse(torch.equal(result.last_hidden_state, native(ids, **forward_kwargs).last_hidden_state))

            if causal:
                self.assertEqual(result.cache.get_seq_length(), ids.shape[1])
                cached = extended(ids[:, :1], cache=result.cache, use_cache=True)
                self.assertEqual(cached.cache.get_seq_length(), ids.shape[1] + 1)
                self.assertTrue(cached.last_hidden_state.isfinite().all())

            if model_type in {"gemma3n_text", "gemma4_text", "gpt_oss", "llama4_text", "modernbert"}:
                if model_type != "gpt_oss":
                    native.set_attn_implementation("sdpa")
                    extended.set_attn_implementation("sdpa")
                positions = torch.arange(ids.shape[-1], device=ids.device)
                distance = positions[:, None] - positions
                visible = distance >= 0 if causal else torch.ones_like(distance, dtype=torch.bool)
                visible[-1, 0] = False
                full_mask = torch.where(visible[None, None], 0.0, -torch.inf)
                sliding_mask = torch.where((visible & (distance.abs() < 4))[None, None], 0.0, -torch.inf)
                masks = {"full_attention": full_mask, "sliding_attention": sliding_mask}
                short_masks = {name: mask[..., :8, :8] for name, mask in masks.items()}
                expected = native(ids[:, :8], attention_mask=short_masks, **forward_kwargs).last_hidden_state
                actual = extended(ids[:, :8], attention_mask=short_masks, **forward_kwargs).last_hidden_state
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

                op.reset_mock()
                result = extended(ids, attention_mask=masks, **forward_kwargs)
                self.assertTrue(result.last_hidden_state.isfinite().all())
                self.assertEqual(op.call_count, expected_dispatches)
                for call in op.call_args_list:
                    self.assertIs(call.args[5].mask_override, full_mask)

    @parameterized.expand([("dense", 1), ("masked", 2), ("packed", 1), ("recorded", 1)])
    def test_gemma4_shared_kv_preserves_suffix_logits(self, case, logits_to_keep):
        torch.manual_seed(12)
        config = AutoConfig.for_model(
            "gemma4_text",
            vocab_size=32,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            global_head_dim=16,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            attn_implementation="sdpa",
            context_extension=POLICY,
            **self.GEMMA_SHARED,
        )
        model = AutoModelForCausalLM.from_config(config).to(torch_device).eval()
        length = 27
        indices = torch.arange(length, device=torch_device)
        input_ids = (indices + 1)[None, :]
        kwargs = {"use_cache": case != "packed"}
        if case == "packed":
            kwargs["position_ids"] = torch.cat((indices[:9], indices[:18]))[None, :]
        elif case == "masked":
            distance = indices[:, None] - indices[None, :]
            kwargs["attention_mask"] = {
                "full_attention": ((distance >= 0) & (distance != 5))[None, None],
                "sliding_attention": ((distance >= 0) & (distance < config.sliding_window))[None, None],
            }
        elif case == "recorded":
            kwargs["output_hidden_states"] = True

        query_lengths = []

        def observe_queries(_, args):
            query_lengths.append(args[0].shape[1])

        with torch.inference_mode():
            reference = model(input_ids, logits_to_keep=0, **kwargs)
            hooks = [layer.register_forward_pre_hook(observe_queries) for layer in model.model.layers]
            try:
                actual = model(input_ids, logits_to_keep=logits_to_keep, **kwargs)
            finally:
                for hook in hooks:
                    hook.remove()

        suffix_length = length if case == "recorded" else logits_to_keep
        self.assertEqual(query_lengths, [length, length, suffix_length, suffix_length])
        torch.testing.assert_close(actual.logits, reference.logits[..., -logits_to_keep:, :], atol=1e-6, rtol=1e-5)
        if kwargs["use_cache"]:
            self.assertEqual(actual.cache.get_seq_length(), length)
            self.assertEqual(actual.cache._jetlong_metadata[0].shape[-1], length)
