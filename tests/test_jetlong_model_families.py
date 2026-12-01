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
import unittest
from contextlib import nullcontext
from importlib import import_module
from inspect import unwrap
from unittest.mock import patch

from parameterized import parameterized

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, is_torch_available
from transformers.testing_utils import require_torch


if is_torch_available():
    import torch

    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, modeling_jetlong


_POLICY = {"type": "jetlong", "native_context_length": 4, "local_window": 2}
_SMALL = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "max_position_embeddings": 48,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
_MIXED = {"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 3}
_MOE = {"num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 24}
_HYBRID = {
    "layer_types": ["linear_attention", "full_attention"],
    "head_dim": 8,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_conv_kernel_dim": 3,
}
_MROPE = {"rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1]}}
_FAMILIES = {
    "llama": {},
    "qwen2": {},
    "qwen2_moe": {**_MOE, "use_sliding_window": True, "sliding_window": 3, "max_window_layers": 2},
    "qwen3": {},
    "qwen3_moe": _MOE,
    "gemma": {"head_dim": 8},
    "gemma2": {**_MIXED, "head_dim": 8},
    "gemma3_text": {**_MIXED, "head_dim": 8},
    "mistral": {"sliding_window": None},
    "mixtral": {"sliding_window": None, "num_local_experts": 2, "num_experts_per_tok": 1},
    "granite": {},
    "granitemoe": {"num_local_experts": 2, "num_experts_per_tok": 1},
    "olmo": {},
    "olmo2": {},
    "olmo3": _MIXED,
    "olmoe": _MOE,
    "phi": {},
    "phi3": {"sliding_window": None},
    "gpt_neox": {},
    "cohere": {},
    "qwen3_next": {**_HYBRID, **_MOE},
    "qwen3_5_text": _HYBRID,
    "qwen3_5_moe_text": {**_HYBRID, **_MOE},
    "qwen2_vl_text": _MROPE,
    "qwen2_5_vl_text": _MROPE,
    "qwen3_vl_text": {"head_dim": 8},
    "qwen3_vl_moe_text": {"head_dim": 8, **_MOE},
    "glm": {},
    "glm4": {},
    "glm4_moe": {"n_routed_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 24},
    "gptj": {"rotary_dim": 4},
    "codegen": {"rotary_dim": 4},
    "stablelm": {},
    "flex_olmo": {"num_experts": 2, "num_experts_per_tok": 1},
    "minimax_m2": {"head_dim": 8, "num_local_experts": 2, "num_experts_per_tok": 1},
    "seed_oss": {"head_dim": 8},
    "ernie4_5": {"head_dim": 8},
    "ernie4_5_moe": {"moe_num_experts": 2, "moe_k": 1, "moe_intermediate_size": 24},
    "ministral": {**_MIXED, "head_dim": 8},
    "ministral3": {
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 1_000_000.0,
            "factor": 12.0,
            "original_max_position_embeddings": 4,
            "llama_4_scaling_beta": 0.1,
        }
    },
    "hunyuan_v1_dense": {"head_dim": 8},
    "hunyuan_v1_moe": {"head_dim": 8, "num_experts": 2},
}
_AXIAL_FAMILIES = {
    "qwen3_5_text",
    "qwen3_5_moe_text",
    "qwen2_vl_text",
    "qwen2_5_vl_text",
    "qwen3_vl_text",
    "qwen3_vl_moe_text",
}


def _model(model_type, *, policy=None, auto_class=AutoModel, **kwargs):
    config = AutoConfig.for_model(model_type, **(_SMALL | _FAMILIES[model_type] | kwargs), context_extension=policy)
    model = auto_class.from_config(config, attn_implementation="eager").eval()
    if model.device.type == "cuda" and "linear_attention" in (getattr(config, "layer_types", None) or ()):
        model = model.to(dtype=torch.bfloat16)
    return model


def _stock_linear_attention(model_type):
    if "linear_attention" not in _FAMILIES[model_type].get("layer_types", ()):
        return nullcontext()
    name = model_type.removesuffix("_text")
    module = import_module(f"transformers.models.{name}.modeling_{name}")
    # Use the built-in PyTorch backends for tiny hybrid fixtures on every device.
    operators = (
        "causal_conv1d_forward",
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    )
    return patch.multiple(module, **{operator: unwrap(getattr(module, operator)) for operator in operators})


@require_torch
class JetLongModelFamilyTest(unittest.TestCase):
    @parameterized.expand([(model_type,) for model_type in _FAMILIES])
    def test_short_parity_and_long_dispatch(self, model_type):
        native = _model(model_type)
        model = _model(model_type, policy=_POLICY)
        model.load_state_dict(native.state_dict())
        tokens = torch.arange(3, 11).unsqueeze(0)
        layer_types = getattr(model.config, "layer_types", None)
        full_layers = layer_types.count("full_attention") if layer_types else model.config.num_hidden_layers
        positions = None
        if model_type in _AXIAL_FAMILIES:
            # The first row is used by the text mask. The remaining rows include a spatial grid.
            positions = torch.tensor(
                [
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    [0, 1, 2, 2, 2, 3, 4, 5],
                    [0, 1, 2, 3, 2, 3, 4, 5],
                    [0, 1, 2, 2, 3, 3, 4, 5],
                ]
            ).unsqueeze(1)
        short_positions = positions[..., :4] if positions is not None else None
        next_position = positions[..., 4:5] if positions is not None else None

        with (
            torch.no_grad(),
            _stock_linear_attention(model_type),
            patch.object(
                modeling_jetlong, "jetlong_attention_forward", wraps=modeling_jetlong.jetlong_attention_forward
            ) as attention,
        ):
            short_args = {"input_ids": tokens[:, :4], "position_ids": short_positions}
            short_native = native(**short_args, use_cache=True).last_hidden_state
            short_extended = model(**short_args, use_cache=True)
            self.assertTrue(torch.equal(short_native, short_extended.last_hidden_state))
            attention.assert_not_called()
            output = model(input_ids=tokens, position_ids=positions, use_cache=False, output_attentions=True)
            self.assertTrue(torch.isfinite(output.last_hidden_state).all())
            self.assertTrue(any(weights is not None for weights in output.attentions))
            self.assertEqual(attention.call_count, full_layers)
            if positions is not None:
                context = attention.call_args.kwargs["jetlong_context"]
                self.assertTrue(torch.equal(context.q_positions, positions[1:]))

            attention.reset_mock()
            decode = model(
                input_ids=tokens[:, 4:5], position_ids=next_position, cache=short_extended.cache, use_cache=True
            )
            self.assertTrue(torch.isfinite(decode.last_hidden_state).all())
            self.assertEqual(decode.cache.get_seq_length(), 5)
            self.assertEqual(attention.call_count, full_layers)

    @parameterized.expand([("gptj",), ("codegen",)])
    def test_grows_rotary_positions_beyond_native_table(self, model_type):
        model = _model(model_type, policy=_POLICY, max_position_embeddings=4)
        inputs = torch.arange(3, 11).unsqueeze(0)
        with torch.no_grad():
            expected = model(input_ids=inputs, use_cache=False).last_hidden_state
            compiled = torch.compile(model, backend="eager", fullgraph=True)
            actual = compiled(input_ids=inputs, use_cache=False).last_hidden_state
        self.assertTrue(torch.isfinite(expected).all())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @parameterized.expand([("hunyuan_v1_dense",), ("hunyuan_v1_moe",)])
    def test_learned_post_rotary_norm_is_applied_to_each_branch(self, model_type):
        model = _model(model_type, policy=_POLICY)
        layer = model.layers[0]
        attn = layer.self_attn
        ids = torch.arange(3, 12).unsqueeze(0)
        positions = torch.arange(ids.shape[-1])
        dim = attn.head_dim
        inv_freq = model.rotary_emb.inv_freq

        def rotate_and_normalize(states, positions, norm):
            first, second = states.chunk(2, dim=-1)
            complex_states = torch.complex(first, second)
            angles = positions[:, None] * inv_freq
            rotated = complex_states * torch.polar(torch.ones_like(angles), angles)
            states = torch.cat((rotated.real, rotated.imag), dim=-1)
            return torch.nn.functional.rms_norm(states, (dim,), norm.weight, norm.variance_epsilon)

        with torch.no_grad():
            attn.query_layernorm.weight.copy_(torch.linspace(0.2, 1.9, dim))
            attn.key_layernorm.weight.copy_(torch.linspace(1.6, 0.3, dim))
            hidden = layer.input_layernorm(model.embed_tokens(ids))
            queries = attn.q_proj(hidden).view(1, ids.shape[-1], -1, dim).transpose(1, 2)
            keys = attn.k_proj(hidden).view(1, ids.shape[-1], -1, dim).transpose(1, 2)
            keys = keys.repeat_interleave(attn.num_key_value_groups, dim=1)

            prefill = model(input_ids=ids, use_cache=False, output_attentions=True)
            prefix = model(input_ids=ids[:, :4], use_cache=True).cache
            decode = model(input_ids=ids[:, 4:], cache=prefix, use_cache=True, output_attentions=True)
            for start, output in ((0, prefill), (4, decode)):
                rows = []
                for index in range(start, ids.shape[-1]):
                    length = index + 1 if start else ids.shape[-1]
                    group = (length - 1) // _POLICY["native_context_length"] + 1
                    query = queries[..., index : index + 1, :]
                    p = positions[index : index + 1]
                    near_query = rotate_and_normalize(query, p, attn.query_layernorm)
                    near_key = rotate_and_normalize(keys, positions, attn.key_layernorm)
                    far_query = rotate_and_normalize(query, p // group, attn.query_layernorm)
                    far_key = rotate_and_normalize(keys, positions // group, attn.key_layernorm)
                    near = near_query @ near_key.transpose(-2, -1)
                    far = far_query @ far_key.transpose(-2, -1)
                    scores = torch.where(index - positions <= _POLICY["local_window"], near, far) * attn.scaling
                    rows.append(scores.masked_fill(positions > index, -torch.inf).softmax(dim=-1))
                expected = torch.cat(rows, dim=-2)
                torch.testing.assert_close(output.attentions[0], expected, atol=2e-6, rtol=2e-5)

    @parameterized.expand([("llama",), ("gemma2",), ("qwen3_5_text",)])
    def test_left_padded_generation_isolates_sequences(self, model_type):
        model = _model(model_type, policy=_POLICY, auto_class=AutoModelForCausalLM)
        input_ids = torch.tensor([[0, 0, 0, 6, 5, 3], [5, 9, 7, 3, 8, 6]])
        attention_mask = input_ids.ne(0).long()
        with torch.no_grad(), _stock_linear_attention(model_type):
            batch = model.generate(input_ids, attention_mask=attention_mask, max_new_tokens=3, min_new_tokens=3)
            for i, (ids, mask) in enumerate(zip(input_ids, attention_mask)):
                ids = ids[mask.bool()].unsqueeze(0)
                single = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=3, min_new_tokens=3)
                self.assertTrue(torch.equal(single[0, -3:], batch[i, -3:]))

    def _make_qwen3_vl(self, **kwargs):
        config = Qwen3VLConfig(
            text_config={**_SMALL, "head_dim": 8, "context_extension": _POLICY},
            vision_config={
                "depth": 2,
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_heads": 4,
                "out_hidden_size": 32,
                "patch_size": 2,
                "spatial_merge_size": 1,
                "temporal_patch_size": 1,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [0],
            },
            image_token_id=3,
            video_token_id=4,
            vision_start_token_id=5,
            vision_end_token_id=6,
            **kwargs,
        )
        return Qwen3VLForConditionalGeneration(config).eval()

    def test_qwen3_vl_image_prefill_and_generation(self):
        model = self._make_qwen3_vl()
        inputs = {
            "input_ids": torch.tensor([[1, 5, 3, 3, 3, 3, 6, 8, 9]]),
            "attention_mask": torch.ones(1, 9, dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0]]),
            "pixel_values": torch.randn(4, 12),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }
        with (
            torch.no_grad(),
            patch.object(
                modeling_jetlong, "jetlong_attention_forward", wraps=modeling_jetlong.jetlong_attention_forward
            ) as attention,
        ):
            result = model(**inputs, use_cache=False)
            self.assertTrue(torch.isfinite(result.logits).all())
            self.assertEqual(attention.call_count, 2)  # Only the two text layers use Jet-Long.
            context = attention.call_args.kwargs["jetlong_context"]
            self.assertFalse(torch.equal(context.q_positions[0], context.q_positions[1]))
            attention.reset_mock()
            generated = model.generate(**inputs, max_new_tokens=3, min_new_tokens=3)
            self.assertEqual(attention.call_count, 6)
            self.assertEqual(generated.shape, (1, 12))

    def test_qwen3_vl_text_only_paged_generation(self):
        from transformers import ContinuousBatchingConfig, GenerationConfig
        from transformers.generation.continuous_batching.cache import PagedAttentionMemoryHandler

        with torch.random.fork_rng():
            torch.manual_seed(817)
            model = self._make_qwen3_vl(attn_implementation="sdpa")
        paged_model = copy.deepcopy(model)
        prompts = [list(range(8, 17)), list(range(18, 24))]
        config = GenerationConfig(
            max_new_tokens=4, eos_token_id=2, pad_token_id=0, output_logits=True, return_dict_in_generate=True
        )
        kwargs = ContinuousBatchingConfig(
            num_blocks=32,
            page_size=4,
            max_batch_tokens=5,
            auto_switch_to_flash=False,
            use_cuda_graph=False,
            use_async_batching=False,
            cpu_offload_space=0,
            return_logprobs=True,
        )
        with patch.object(PagedAttentionMemoryHandler, "get_available_memory", return_value=2**30):
            batch = paged_model.generate_batch(
                prompts, generation_config=config, continuous_batching_config=kwargs, warmup=False
            )
        for row, prompt in enumerate(prompts):
            with self.subTest(prompt_length=len(prompt)):
                actual = batch[f"req_{row}"]
                self.assertIsNone(actual.error)
                individual = model.generate(torch.tensor([prompt]), generation_config=config)
                tokens = individual.sequences[0, len(prompt) :]
                self.assertEqual(actual.generated_tokens, tokens.tolist())
                expected = torch.cat(individual.logits).log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1)
                torch.testing.assert_close(torch.tensor(actual.logprobs), expected, atol=2e-6, rtol=0)

    def test_paged_multiaxis_rope_rejects_noncanonical_positions(self):
        from transformers.generation.continuous_batching.cache import JetLongPagedBatch, PagedAttentionCache
        from transformers.jetlong_context import prepare_jetlong_context

        cache = PagedAttentionCache.__new__(PagedAttentionCache)
        cache._jetlong_batch = JetLongPagedBatch(
            torch.tensor([0, 2]), torch.tensor([0, 6]), torch.tensor([6]), 6, torch.arange(6), torch.arange(4, 6), ()
        )
        positions = torch.tensor([[4, 5]]).expand(3, -1, -1)
        wrong_axis = positions.clone()
        wrong_axis[1, 0, 0] = 1
        for invalid in (wrong_axis, positions + 1):
            with self.assertRaisesRegex(RuntimeError, "canonical text positions"):
                prepare_jetlong_context(
                    _POLICY,
                    invalid,
                    batch_size=1,
                    attention_mask=None,
                    cache=cache,
                    inv_freq=torch.ones(4),
                    axis_assignment=torch.tensor([0, 1, 2, 0]),
                )
