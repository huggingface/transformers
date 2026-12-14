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
import subprocess
import tempfile
import unittest

import pytest
from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import (
    backend_device_count,
    is_flaky,
    require_cuda_capability_at_least,
    require_torch,
    require_torch_accelerator,
    require_torch_gpu,
    require_torch_large_accelerator,
    require_torch_n_accelerators,
    skip_tpu,
    slow,
    torch_device,
)

from ..._helpers import ids_tensor


if is_torch_available():
    import torch

    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        DeepseekV4ForCausalLM,
        DeepseekV4Model,
        DynamicCache,
        FineGrainedFP8Config,
        StaticCache,
    )
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Indexer

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin


def _v4_chat(prompt: str) -> str:
    """V4-Flash chat-mode template (canonical form in ``encoding/encoding_dsv4.py``
    on the model repo). ``</think>`` after ``<｜Assistant｜>`` skips the reasoning
    block and goes straight to the answer. Pair with ``add_special_tokens=False``
    when tokenizing — the literal BOS is already in the template."""
    return f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>"


class DeepseekV4ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = DeepseekV4Model
        causal_lm_class = DeepseekV4ForCausalLM

    small_config_overrides = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "max_position_embeddings": 64,
        "head_dim": 32,
        "partial_rotary_factor": 0.25,
        "q_lora_rank": 32,
        "o_groups": 2,
        "o_lora_rank": 16,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "attention_bias": False,
        "attention_dropout": 0.0,
        # MoE
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        # Hash routing requires input_ids.
        "mlp_layer_types": ["moe", "moe"],
        # Compression
        "layer_types": ["heavily_compressed_attention", "compressed_sparse_attention"],
        "sliding_window": 8,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 2,
        # mHC
        "hc_mult": 2,
        "hc_sinkhorn_iters": 3,
        "hc_eps": 1e-06,
        "num_nextn_predict_layers": 0,
    }


@require_torch
class DeepseekV4ModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = DeepseekV4ModelTester

    # Not every expert receives a gradient, and indexer selection is non-differentiable.
    test_all_params_have_gradient = False
    is_compression_based = True

    def is_pipeline_test_to_skip(self, *args, **kwargs):
        return True

    @pytest.mark.generate
    @skip_tpu("test aborts")
    def test_beam_sample_generate_dict_output(self):
        super().test_beam_sample_generate_dict_output()

    @pytest.mark.generate
    @skip_tpu("test aborts")
    def test_beam_search_generate_dict_output(self):
        super().test_beam_search_generate_dict_output()

    @pytest.mark.generate
    @skip_tpu("test aborts")
    def test_greedy_generate_dict_outputs(self):
        super().test_greedy_generate_dict_outputs()

    @pytest.mark.generate
    @skip_tpu("test aborts")
    def test_sample_generate_dict_output(self):
        super().test_sample_generate_dict_output()

    @pytest.mark.generate
    @skip_tpu("test aborts")
    def test_cached_decode_matches_cacheless(self):
        super().test_cached_decode_matches_cacheless()

    @unittest.skip("GroupedLinear uses torch.bmm, which requires optional mslk support for Float8Tensor.")
    def test_tp_generation_quantized(self):
        pass

    @unittest.skip(reason="DSV4 does not support packed sequences yet.")
    def test_eager_padding_matches_padding_free_with_position_ids_and_fa_kwargs(self):
        pass

    def _check_attentions_for_generate(
        self, batch_size, attentions, prompt_length, output_length, config, decoder_cache
    ):
        # Compressed entries extend the KV axis by a different amount per layer.
        self.assertIsInstance(attentions, tuple)
        self.assertEqual(len(attentions), output_length - prompt_length)

        for iter_attentions in attentions:
            self.assertIsInstance(iter_attentions, tuple)
            self.assertEqual(len(iter_attentions), config.num_hidden_layers)
            for layer_attention in iter_attentions:
                self.assertIsInstance(layer_attention, torch.Tensor)
                self.assertEqual(layer_attention.shape[:2], (batch_size, config.num_attention_heads))

    def _check_cache_for_generate(self, batch_size, cache, seq_length, config):
        # All layers store sliding-window KV; compressed entries live in separate streams.
        for layer_idx, layer in enumerate(cache.layers):
            self.assertEqual(layer.keys.shape, layer.values.shape)
            self.assertEqual(layer.keys.shape[:2], (batch_size, config.num_key_value_heads))
            self.assertEqual(layer.keys.shape[-1], config.head_dim)
            self.assertLessEqual(layer.keys.shape[-2], config.sliding_window)

            layer_type = config.layer_types[layer_idx]
            if layer_type != "sliding_attention":
                self.assertIn("compressor", layer.compressed_states)
                self.assertIn("compressor", layer.compression_tails)
                if layer_type == "compressed_sparse_attention":
                    self.assertIn("indexer", layer.compressed_states)
                    self.assertIn("indexer", layer.compression_tails)

    def _check_hidden_states_for_generate(
        self, batch_size, hidden_states, prompt_length, output_length, config, use_cache=False
    ):
        """Override to account for the difference in MHC and the final state shapes"""
        self.assertIsInstance(hidden_states, tuple)
        self.assertListEqual(
            [isinstance(iter_hidden_states, tuple) for iter_hidden_states in hidden_states],
            [True] * len(hidden_states),
        )
        self.assertEqual(len(hidden_states), (output_length - prompt_length))

        # When `output_hidden_states=True`, each iteration of generate appends the hidden states corresponding to the
        # new token(s)
        # NOTE: `StaticCache` may have different lengths on different layers, if this test starts failing add more
        # elaborate checks
        for generated_length, iter_hidden_states in enumerate(hidden_states):
            # regardless of using cache, the first forward pass will have the full prompt as input
            if use_cache and generated_length > 0:
                model_input_length = 1
            else:
                model_input_length = prompt_length + generated_length

            # We have raw MHC shapes until the final one which is collapsed
            mhc_shape = (batch_size, model_input_length, config.hc_mult, config.hidden_size)
            final_shape = (batch_size, model_input_length, config.hidden_size)
            expected_shapes = [mhc_shape] * (len(iter_hidden_states) - 1)
            expected_shapes.append(final_shape)

            # check hidden size
            self.assertListEqual(
                [state.shape for state in iter_hidden_states],
                expected_shapes,
            )

    def test_attention_outputs(self):
        """Override to account for the additional compressed KV entries."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        batch_size, seq_length = inputs_dict["input_ids"].shape

        for model_class in self.all_model_classes:
            for output_attentions in (False, True):
                config.output_attentions = output_attentions
                model = model_class(config).to(torch_device).eval()

                inputs = self._prepare_for_class(inputs_dict, model_class)
                inputs["use_cache"] = False
                if not output_attentions:
                    inputs["output_attentions"] = True

                with torch.no_grad():
                    outputs = model(**inputs)

                self.assertEqual(len(outputs.attentions), config.num_hidden_layers)

                for layer_type, attention in zip(config.layer_types, outputs.attentions):
                    kv_length = seq_length
                    if layer_type != "sliding_attention":
                        group_size = config.compress_rates[layer_type]
                        kv_length += (seq_length + group_size - 1) // group_size

                    self.assertEqual(
                        attention.shape,
                        (batch_size, config.num_attention_heads, seq_length, kv_length),
                    )

    def test_hidden_states_output(self):
        """Override to account for the difference in MHC and the final state shapes"""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.output_hidden_states = True

        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            text_config = model.config.get_text_config()

            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))

            hidden_states = outputs.hidden_states
            self.assertIsNotNone(hidden_states)
            self.assertEqual(len(hidden_states), text_config.num_hidden_layers + 1)

            batch_size, seq_len = inputs_dict["input_ids"].shape

            # Raw MHC shapes
            for layer_hidden_states in hidden_states[:-1]:
                self.assertEqual(
                    layer_hidden_states.shape,
                    (
                        batch_size,
                        seq_len,
                        text_config.hc_mult,
                        text_config.hidden_size,
                    ),
                )

            # Final output is standard again
            self.assertEqual(
                hidden_states[-1].shape,
                (
                    batch_size,
                    seq_len,
                    text_config.hidden_size,
                ),
            )

    def test_chunked_indexer_matches_unchunked(self):
        torch.manual_seed(0)
        model = DeepseekV4Model(self.model_tester.get_config()).to(torch_device).eval()
        # One query per chunk
        chunked_config = DeepseekV4ModelTester(self, index_chunk_size=1).get_config()
        chunked_model = DeepseekV4Model(chunked_config).to(torch_device).eval()
        chunked_model.load_state_dict(model.state_dict())
        indices = []
        for module in [*model.modules(), *chunked_model.modules()]:
            if isinstance(module, DeepseekV4Indexer):
                module.register_forward_hook(lambda module, args, output: indices.append(output))

        config = model.config
        input_ids = ids_tensor([2, 24], config.vocab_size)
        attention_mask = torch.ones_like(input_ids)
        attention_mask[1, :5] = 0

        def run_indexer(model):
            indices.clear()
            with torch.no_grad():
                model(input_ids, attention_mask=attention_mask, use_cache=False)

                # Prefill, chunked prefill and decode
                cache = DynamicCache(config=config)
                model(input_ids[:, :13], attention_mask=attention_mask[:, :13], cache=cache)
                model(input_ids[:, 13:23], attention_mask=attention_mask[:, :23], cache=cache)
                model(input_ids[:, 23:], attention_mask=attention_mask, cache=cache)

                cache = StaticCache(config=config, max_cache_len=32)
                model(input_ids[:, :23], cache=cache)
                model(input_ids[:, 23:], cache=cache)
            return list(indices)

        expected = run_indexer(model)
        actual = run_indexer(chunked_model)

        self.assertEqual(len(actual), len(expected))
        for actual_indices, expected_indices in zip(actual, expected):
            torch.testing.assert_close(actual_indices, expected_indices, rtol=0, atol=0)

    @unittest.skip("Reverse loading mapping is broken for V4's two-pass weight renaming.")
    def test_reverse_loading_mapping(self):
        pass

    def test_hash_routing(self):
        """Check token-ID-based expert selection and normalized routing weights."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.mlp_layer_types = ["hash_moe", *config.mlp_layer_types[1:]]
        model = DeepseekV4Model(config).to(torch_device).eval()
        router = model.layers[0].mlp.gate

        input_ids = inputs_dict["input_ids"]
        expert_offsets = torch.arange(config.num_experts_per_tok, device=torch_device)
        token_ids = torch.arange(config.vocab_size, device=torch_device)
        expert_ids = (token_ids[:, None] + expert_offsets) % router.num_experts
        expected_indices = expert_ids[input_ids.flatten()]

        with torch.no_grad():
            router.tid2eid.copy_(expert_ids)
            _, weights, indices = router(model.embed_tokens(input_ids), input_ids)
            outputs = model(input_ids=input_ids, use_cache=False)

        torch.testing.assert_close(indices, expected_indices)
        torch.testing.assert_close(weights.sum(-1), torch.full_like(weights[:, 0], config.routed_scaling_factor))
        self.assertTrue(torch.isfinite(outputs.last_hidden_state).all())

    @parameterized.expand(["heavily_compressed_attention", "compressed_sparse_attention"])
    def test_compressed_attention_causality(self, layer_type):
        """Check that compressed attention only attends to completed groups within its budget."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.layer_types = [layer_type] * config.num_hidden_layers

        group_size = config.compress_rates[layer_type]
        seq_length = (config.index_topk + 1) * group_size + 1
        config.max_position_embeddings = max(config.max_position_embeddings, seq_length)

        model = DeepseekV4Model(config).to(torch_device).eval()
        input_ids = ids_tensor([1, seq_length], config.vocab_size).to(torch_device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, output_attentions=True, use_cache=False)

        completed_groups = torch.arange(1, seq_length + 1, device=torch_device) // group_size

        for attention in outputs.attentions:
            compressed = attention[..., seq_length:]
            candidates = torch.arange(compressed.shape[-1], device=torch_device)

            # Incomplete and future groups must be masked.
            invalid = candidates >= completed_groups[:, None]
            self.assertEqual(torch.count_nonzero(compressed.masked_select(invalid)).item(), 0)

            # CSA restricts the number of visible groups.
            expected_groups = completed_groups
            if layer_type == "compressed_sparse_attention":
                expected_groups = expected_groups.clamp(max=config.index_topk)

            visible_groups = compressed.ne(0).sum(-1)
            torch.testing.assert_close(visible_groups, expected_groups.expand_as(visible_groups))


@require_torch
@require_torch_accelerator
@slow
class DeepseekV4IntegrationTest(unittest.TestCase):
    """End-to-end check on the published DeepSeek-V4-Flash checkpoint.

    Loads the real 43-layer FP8 weights, dequantizes on the fly via
    :class:`FineGrainedFP8Config`, and greedy-generates a continuation of a fixed
    prompt. The forward path that this test covers is everything past the typical
    tiny-config tests can reach: the per-layer FP8 dequant in
    ``update_weight_conversions``, the ``compress_ratios → layer_types`` config
    translation (sliding / CSA / HCA), the ``coff=2`` overlap-window pooling on CSA
    layers and the indexer's inner pool, the per-head Q rescale in
    :class:`DeepseekV4Attention`, the YaRN-blended ``compress_rope_theta`` in the
    compressor, the trailing-rope partial-RoPE convention, and the cross-layer
    Hyper-Connection signal propagation. Any regression in those would tip
    generation back into a single-token collapse or pure ``<EOS>`` output (the
    failure modes we hit while landing the architecture).

    Marked ``@slow`` because the checkpoint is ~700 GB on disk and only loadable
    on a multi-GPU host (``device_map="auto"`` plus FP8 dequant materializes the
    weights in bf16). Run manually with::

        RUN_SLOW=1 pytest tests/models/deepseek_v4/test_modeling_deepseek_v4.py::DeepseekV4IntegrationTest -k generation -s
    """

    model_id = "deepseek-ai/DeepSeek-V4-Flash"
    prompt = "Pipeline parallelism in ai is "

    @is_flaky(
        description=(
            "Greedy decoding of 64 tokens on the FP8-dequantized checkpoint across `device_map='auto'` "
            "accumulates tiny floating-point nondeterminism (cross-device reduction order, non-deterministic "
            "CUDA kernels); when two candidate logits are near-tied a late token occasionally flips and the "
            "exact-string snapshot diverges. Retry to absorb the rare flip while keeping the strict snapshot."
        )
    )
    def test_v4_flash_dequantized_generation(self):
        quantization_config = FineGrainedFP8Config(dequantize=True)
        config = AutoConfig.from_pretrained(self.model_id)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            config=config,
            dtype="auto",
            device_map="auto",
            attn_implementation="eager",
            quantization_config=quantization_config,
        )

        inputs = tokenizer(self.prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)

        # Snapshot of greedy-decoded text. The exact continuation is deterministic
        # under ``do_sample=False`` for a fixed prompt — if this snapshot drifts,
        # something in the V4 forward / RoPE / Q-rescale / HC stack changed.
        expected = (
            "Pipeline parallelism in ai is  a technique where a model is split across multiple devices, "
            "with each device responsible for a subset of layers. This allows for training of larger "
            "models that cannot fit on a single device. However, it introduces idle time (bubbles) due to "
            "sequential dependencies between stages. Techniques like micro-batching and gradient "
            "accumulation are used"
        )
        decoded = tokenizer.decode(output_ids[0], skip_special_tokens=False)
        self.assertEqual(decoded, expected)

    @is_flaky(
        description=(
            "Same source of flakiness as `test_v4_flash_dequantized_generation`: greedy decoding accumulates "
            "floating-point nondeterminism across `device_map='auto'`, so an occasional near-tied logit flips a "
            "late token and one of the per-prompt exact-string snapshots diverges. Retry to absorb the rare flip."
        )
    )
    def test_v4_flash_dequantized_chat_seven_prompts(self):
        """Chat-templated greedy generation across 7 prompts of varying length.

        Covers: short factual recall (1, 2), translation (3), code generation (4),
        out-of-distribution recall (5), open-ended creative writing (6), and a
        long-context summarisation (7, 234 input tokens — exercises the HCA path
        since input >> ``compress_rates['heavily_compressed_attention']`` = 128).
        Each completion is a fixed snapshot of the current greedy output. If any
        snapshot drifts, something changed in: per-layer-type RoPE selection
        (sliding ``main`` vs CSA / HCA ``compress``), the CSA / HCA per-query
        ``block_bias`` causal mask, the Hyper-Connection Sinkhorn projection or
        the residual mixing direction, or the fp32 promotion in the MoE path.
        """

        long_prompt = (
            "Please read the following extended passage carefully and then provide a concise "
            "three-sentence summary that captures the main themes and the most important details. "
            'Be precise and avoid restating the wording; paraphrase. Passage: "It is a truth '
            "universally acknowledged, that a single man in possession of a good fortune, must be "
            "in want of a wife. However little known the feelings or views of such a man may be "
            "on his first entering a neighbourhood, this truth is so well fixed in the minds of "
            "the surrounding families, that he is considered the rightful property of some one or "
            "other of their daughters. 'My dear Mr. Bennet,' said his lady to him one day, 'have "
            "you heard that Netherfield Park is let at last?' Mr. Bennet replied that he had not. "
            "'But it is,' returned she; 'for Mrs. Long has just been here, and she told me all "
            "about it.' Mr. Bennet made no answer. 'Do not you want to know who has taken it?' "
            "cried his wife impatiently. 'You want to tell me, and I have no objection to hearing "
            "it.' This was invitation enough.\""
        )

        cases: list[tuple[str, str]] = [
            (
                "The capital of France is",
                "The capital of France is Paris.",
            ),
            (
                "List the first ten prime numbers:",
                "The first ten prime numbers are:\n\n2, 3, 5, 7, 11, 13, 17, 19, 23, 29",
            ),
            (
                "Translate to French: 'The quick brown fox jumps over the lazy dog.'",
                '"Le rapide renard brun saute par-dessus le chien paresseux."',
            ),
            (
                "Write a Python function fibonacci(n) that returns the nth Fibonacci number.",
                (
                    "Here's a Python function that returns the nth Fibonacci number:\n\n"
                    "## Method 1: Iterative (Most Efficient)\n\n"
                    '```python\ndef fibonacci(n):\n    """\n    Returns the nth Fibonacci number.\n    \n'
                    "    Args:\n        n: Non-negative integer (0-indexed: fib(0)=0, fib(1)="
                ),
            ),
            (
                "What are the three properties of the UE8M0 scale factor format?",
                (
                    "Based on the standard naming convention for fixed-point data types, the **UE8M0** "
                    "format has the following three properties:\n\n"
                    "1.  **Unsigned (U):** The value is an unsigned integer. It cannot represent negative "
                    "numbers.\n2.  **8 Integer Bits (E8):** The integer part"
                ),
            ),
            (
                'Write a short story that begins with: "Once upon a time, in a forest far away, there lived a..."',
                (
                    "Once upon a time, in a forest far away, there lived a squirrel named Pip who could "
                    "not store nuts. While every other squirrel in the Great Wood spent the golden autumn "
                    "days frantically burying acorns and hazelnuts, Pip simply… forgot. He’d find a "
                    "perfect, glossy acorn, hold"
                ),
            ),
            (
                long_prompt,
                (
                    "The opening establishes a societal assumption that wealthy single men are naturally "
                    "seeking wives, making them prime targets for local families with eligible daughters. "
                    "Mrs. Bennet eagerly informs her indifferent husband that Netherfield Park has been "
                    "leased, hoping to spark his interest in the new, presumably wealthy, tenant. Their "
                    "exchange highlights the central theme"
                ),
            ),
        ]

        quantization_config = FineGrainedFP8Config(dequantize=True)
        config = AutoConfig.from_pretrained(self.model_id)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            config=config,
            dtype="auto",
            device_map="auto",
            attn_implementation="eager",
            quantization_config=quantization_config,
        )

        for i, (prompt, expected) in enumerate(cases, start=1):
            with self.subTest(prompt_index=i):
                inputs = tokenizer(_v4_chat(prompt), return_tensors="pt", add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=64,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                new_tokens = output_ids[0, inputs.input_ids.size(1) :]
                completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
                self.assertEqual(completion, expected)


# `{loadtime_dispatch}` is forwarded to `from_pretrained(experts_implementation=…)`
# (set once at load time). `{runtime_dispatches}` is the tuple of impls the worker
# exercises sequentially via `set_experts_implementation` on that load. The remaining
# placeholders (`model_id`, `prompt`, `expected`, `add_special_tokens`) let the same
# worker drive multiple FP8 V4 variants — the expected string is asserted as a
# substring of the decoded output so it works for both base-completion and instruct
# models. Instruct prompts include the literal ``<｜begin▁of▁sentence｜>`` and pair with
# ``add_special_tokens=False``; base-completion prompts skip it and pair with True.
_DISTRIBUTED_WORKER_SCRIPT_TEMPLATE = """\
import os
import sys

import torch
import torch.distributed as dist

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.distributed import DistributedConfig
from transformers.utils.quantization_config import FineGrainedFP8Config


LOADTIME_DISPATCH = {loadtime_dispatch!r}
RUNTIME_DISPATCHES = {runtime_dispatches!r}
MODEL_ID = {model_id!r}
PROMPT = {prompt!r}
EXPECTED = {expected!r}
ADD_SPECIAL_TOKENS = {add_special_tokens!r}


def main() -> int:
    # `from_pretrained(distributed_config=…)` auto-sets `tp_plan="auto"`, which calls
    # `initialize_tensor_parallelism`, which calls `torch.cuda.set_device(local_rank)`
    # and `init_process_group` from the RANK/LOCAL_RANK/WORLD_SIZE env vars torchrun sets.
    rank = int(os.environ["RANK"])
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype="auto",
        attn_implementation="eager",
        experts_implementation=LOADTIME_DISPATCH,
        distributed_config=DistributedConfig(
            tp_size=int(os.environ["WORLD_SIZE"]), ep_size=int(os.environ["WORLD_SIZE"])
        ),
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    inputs = tokenizer(PROMPT, return_tensors="pt", add_special_tokens=ADD_SPECIAL_TOKENS).to(model.device)

    # FP8 only: Triton multi-expert kernels generate wrong tokens after DeepGEMM has run on
    # the same module (root cause unknown — per-row kernel outputs measure bit-perfect, yet
    # end-to-end generation degrades; not reproducible with DeepGEMM disabled). Force the
    # Triton fallback in `fp8_linear` for batched_mm / grouped_mm so attention/MLP linears
    # stay Triton-only too. FP4 is unaffected and keeps DeepGEMM for performance.
    is_fp8 = getattr(model.config, "expert_dtype", "fp8") != "fp4"

    failed = []
    for dispatch in RUNTIME_DISPATCHES:
        model.set_experts_implementation(dispatch)
        if is_fp8 and dispatch in ("batched_mm", "grouped_mm"):
            os.environ["TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR"] = "1"
        else:
            os.environ.pop("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", None)
        dist.barrier()
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        dist.barrier()
        if rank == 0:
            decoded = tokenizer.decode(out[0], skip_special_tokens=True)
            print(f"[{{dispatch}}] decoded: {{decoded!r}}", flush=True)
            # Normalize internal whitespace so trivial extra spaces (e.g. from kernels
            # emitting an odd tokenization for a comma-separated list) don't fail an
            # otherwise-correct generation.
            if EXPECTED not in decoded:
                failed.append(f"[{{dispatch}}] {{decoded!r}} does not contain {{EXPECTED!r}}")

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and failed:
        print("FAILED:\\n" + "\\n".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""


# Forward-only sibling of ``_DISTRIBUTED_WORKER_SCRIPT_TEMPLATE``. Per dispatch:
# reset the compiler cache, ``torch.compile(model, fullgraph=True)``, do one forward,
# check logits shape. No ``generate()``, no expected-string assertion — this catches
# graph breaks / unsupported ops, not numerical correctness (that's the generation tests).
_DISTRIBUTED_COMPILE_WORKER_SCRIPT_TEMPLATE = """\
import os
import sys

import torch
import torch.distributed as dist

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.distributed import DistributedConfig


LOADTIME_DISPATCH = {loadtime_dispatch!r}
RUNTIME_DISPATCHES = {runtime_dispatches!r}
MODEL_ID = {model_id!r}
PROMPT = {prompt!r}
ADD_SPECIAL_TOKENS = {add_special_tokens!r}


def main() -> int:
    rank = int(os.environ["RANK"])
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype="auto",
        attn_implementation="eager",
        experts_implementation=LOADTIME_DISPATCH,
        distributed_config=DistributedConfig(
            tp_size=int(os.environ["WORLD_SIZE"]), ep_size=int(os.environ["WORLD_SIZE"])
        ),
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    inputs = tokenizer(PROMPT, return_tensors="pt", add_special_tokens=ADD_SPECIAL_TOKENS).to(model.device)
    expected_logits_shape = inputs.input_ids.shape

    is_fp8 = getattr(model.config, "expert_dtype", "fp8") != "fp4"

    failed = []
    for dispatch in RUNTIME_DISPATCHES:
        # Megamoe is locked at load; switching to/from it errors out, so only call
        # set_experts_implementation when the requested impl is reachable.
        if dispatch != LOADTIME_DISPATCH:
            model.set_experts_implementation(dispatch)
        if is_fp8 and dispatch in ("batched_mm", "grouped_mm"):
            os.environ["TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR"] = "1"
        else:
            os.environ.pop("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", None)
        torch.compiler.reset()
        compiled = torch.compile(model, fullgraph=True)
        dist.barrier()
        ok = True
        try:
            with torch.no_grad():
                outputs = compiled(**inputs)
            shape = tuple(outputs.logits.shape[:2])
            if shape != tuple(expected_logits_shape):
                failed.append(f"[{{dispatch}}] logits.shape[:2]={{shape}} != {{tuple(expected_logits_shape)}}")
                ok = False
        except Exception as e:
            failed.append(f"[{{dispatch}}] {{type(e).__name__}}: {{e}}")
            ok = False
        dist.barrier()
        if rank == 0:
            print(f"[{{dispatch}}] {{'OK' if ok else 'FAIL'}}", flush=True)

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and failed:
        print("FAILED:\\n" + "\\n".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""


def _run_distributed_compile_worker(
    loadtime_dispatch,
    runtime_dispatches,
    model_id: str,
    prompt: str,
    add_special_tokens: bool,
) -> int:
    script = _DISTRIBUTED_COMPILE_WORKER_SCRIPT_TEMPLATE.format(
        loadtime_dispatch=loadtime_dispatch,
        runtime_dispatches=tuple(runtime_dispatches),
        model_id=model_id,
        prompt=prompt,
        add_special_tokens=add_special_tokens,
    )
    num_gpus = backend_device_count(torch_device)
    if num_gpus < 1:
        raise RuntimeError(f"No visible devices for torch_device={torch_device!r}")
    redirects = ",".join(f"{r}:1" for r in range(1, num_gpus))
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix="_distributed_compile_worker.py") as f:
        f.write(script)
        f.flush()
        result = subprocess.run(
            ["torchrun", f"--nproc_per_node={num_gpus}", f"--redirects={redirects}", f.name],
            check=False,
        )
    return result.returncode


def _run_distributed_worker(
    loadtime_dispatch,
    runtime_dispatches,
    model_id: str,
    prompt: str,
    expected: str,
    add_special_tokens: bool,
) -> int:
    script = _DISTRIBUTED_WORKER_SCRIPT_TEMPLATE.format(
        loadtime_dispatch=loadtime_dispatch,
        runtime_dispatches=tuple(runtime_dispatches),
        model_id=model_id,
        prompt=prompt,
        expected=expected,
        add_special_tokens=add_special_tokens,
    )
    # Reuse the test-suite-selected accelerator backend.
    num_gpus = backend_device_count(torch_device)
    if num_gpus < 1:
        raise RuntimeError(f"No visible devices for torch_device={torch_device!r}")
    # Redirect only stdout (`:1`) for ranks 1..N-1 to suppress duplicated generation chatter.
    # Stderr is left attached so worker tracebacks (OOM, NCCL, kernel crash) surface in the
    # subprocess stderr and the test failure message — `:3` would file-log both and turn any
    # rank>0 crash into a bare non-zero return code with no diagnostic.
    redirects = ",".join(f"{r}:1" for r in range(1, num_gpus))
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix="_distributed_worker.py") as f:
        f.write(script)
        f.flush()
        result = subprocess.run(
            ["torchrun", f"--nproc_per_node={num_gpus}", f"--redirects={redirects}", f.name],
            check=False,
        )
    return result.returncode


@require_torch
@require_torch_accelerator
@require_torch_n_accelerators(n=8)
@require_torch_large_accelerator(memory=30)
@require_cuda_capability_at_least(10, 0)
@slow
class DeepseekV4FlashIntegrationTest(unittest.TestCase):
    """Multi-device native FP4 generation on DSv4-Flash.

    - `test_v4_flash_fp4_generation_distributed`: EP=8 via `torchrun`, loops
      eager → batched_mm → grouped_mm → deepgemm. ``batched_mm`` / ``grouped_mm``
      route FP4 through the Triton ``matmul_batched`` / ``matmul_grouped`` dispatchers
      (``w4a8_block_dynamic_fp4_matmul_*``); DeepGEMM remains the fastest path but
      Triton is now a functional fallback.
    - `test_v4_flash_fp4_generation_megamoe_distributed`: separate load with
      `experts_implementation="deepgemm_megamoe"` (TP plan + weight layout are
      committed at load and can't be switched at runtime).
    - `test_v4_flash_fp4_generation_device_map_auto`: single-process multi-GPU
      via ``device_map="auto"``. ``deepgemm`` is excluded (DeepGEMM kernels race
      in single-process multi-GPU); ``eager`` and ``grouped_mm`` both route FP4
      through Triton.
    """

    model_id = "deepseek-ai/DeepSeek-V4-Flash"
    prompt = _v4_chat("List the first ten prime numbers:")
    expected_primes = "2, 3, 5, 7, 11, 13, 17, 19, 23, 29"

    def test_v4_flash_fp4_generation_distributed(self):
        # DeepGEMM is CUDA-only — drop it on non-CUDA backends (e.g. XPU) so the rest
        # of the dispatch sweep still runs.
        runtime_dispatches = (
            ("eager", "batched_mm", "grouped_mm", "deepgemm")
            if torch.cuda.is_available()
            else ("eager", "batched_mm", "grouped_mm")
        )
        rc = _run_distributed_worker(
            loadtime_dispatch=None,
            runtime_dispatches=runtime_dispatches,
            model_id=self.model_id,
            prompt=self.prompt,
            expected=self.expected_primes,
            add_special_tokens=False,
        )
        self.assertEqual(rc, 0, "torchrun worker failed; see stdout above")

    @require_torch_gpu
    def test_v4_flash_fp4_generation_megamoe_distributed(self):
        rc = _run_distributed_worker(
            loadtime_dispatch="deepgemm_megamoe",
            runtime_dispatches=("deepgemm_megamoe",),
            model_id=self.model_id,
            prompt=self.prompt,
            expected=self.expected_primes,
            add_special_tokens=False,
        )
        self.assertEqual(rc, 0, "torchrun worker failed; see stdout above")

    def test_v4_flash_fp4_generation_device_map_auto(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype="auto",
            device_map="auto",
            attn_implementation="eager",
        )
        inputs = tokenizer(self.prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_len = inputs.input_ids.size(1)
        # `deepgemm` experts impl is excluded — DeepGEMM kernels race in single-process
        # multi-GPU runs (which `device_map="auto"` always is for a model this size).
        for impl in ("eager", "batched_mm", "grouped_mm"):
            model.set_experts_implementation(impl)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            completion = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
            self.assertIn(self.expected_primes, completion, f"[{impl}] {completion!r}")

    def test_v4_flash_fp4_forward_compile_fullgraph_distributed(self):
        """EP=8 via ``torchrun``: one forward per impl through ``torch.compile(fullgraph=True)``.
        Each rank drives one device so ``deepgemm`` and ``deepgemm_megamoe`` are available;
        megamoe is load-locked so it has its own sibling test."""
        # DeepGEMM is CUDA-only — drop it on non-CUDA backends (e.g. XPU) so the rest
        # of the dispatch sweep still runs.
        runtime_dispatches = (
            ("batched_mm", "grouped_mm", "deepgemm") if torch.cuda.is_available() else ("batched_mm", "grouped_mm")
        )
        rc = _run_distributed_compile_worker(
            loadtime_dispatch=None,
            runtime_dispatches=runtime_dispatches,
            model_id=self.model_id,
            prompt=self.prompt,
            add_special_tokens=False,
        )
        self.assertEqual(rc, 0, "torchrun forward-compile worker failed; see stdout above")

    @require_torch_gpu
    def test_v4_flash_fp4_forward_compile_fullgraph_megamoe_distributed(self):
        rc = _run_distributed_compile_worker(
            loadtime_dispatch="deepgemm_megamoe",
            runtime_dispatches=("deepgemm_megamoe",),
            model_id=self.model_id,
            prompt=self.prompt,
            add_special_tokens=False,
        )
        self.assertEqual(rc, 0, "torchrun forward-compile worker failed; see stdout above")


@require_torch
@require_torch_accelerator
@require_torch_n_accelerators(n=8)
@require_torch_large_accelerator(memory=60)
@require_cuda_capability_at_least(9, 0)
@slow
class DeepseekV4FlashBaseIntegrationTest(unittest.TestCase):
    """Multi-device native FP8 generation on DSv4-Flash-Base.

    Mirrors :class:`DeepseekV4FlashIntegrationTest` (FP4 mixed) but for the base
    completion variant.

      - `test_v4_flash_base_fp8_generation_distributed`: EP=8 via `torchrun`,
        exercises all four experts impls (``eager``, ``batched_mm``, ``grouped_mm``,
        ``deepgemm``) — distributed gives every impl a working configuration since
        each rank drives one device.
      - `test_v4_flash_base_fp8_generation_device_map_auto`: single-process multi-GPU via
        ``device_map="auto"``. The ``deepgemm`` experts impl is excluded because
        DeepGEMM kernels race in this regime (see :func:`_assert_single_device`).
    """

    model_id = "deepseek-ai/DeepSeek-V4-Flash-Base"
    prompt = "Here is the list of the first ten prime numbers, separated by commas:"
    expected_primes = "2, 3, 5, 7, 11, 13, 17, 19, 23, 29"

    def test_v4_flash_base_fp8_generation_distributed(self):
        # DeepGEMM is CUDA-only — drop it on non-CUDA backends (e.g. XPU) so the rest
        # of the dispatch sweep still runs.
        runtime_dispatches = (
            ("eager", "batched_mm", "grouped_mm", "deepgemm")
            if torch.cuda.is_available()
            else ("eager", "batched_mm", "grouped_mm")
        )
        rc = _run_distributed_worker(
            loadtime_dispatch=None,
            runtime_dispatches=runtime_dispatches,
            model_id=self.model_id,
            prompt=self.prompt,
            expected=self.expected_primes,
            add_special_tokens=True,
        )
        self.assertEqual(rc, 0, "torchrun worker failed; see stdout above")

    def test_v4_flash_base_fp8_generation_device_map_auto(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype="auto",
            device_map="auto",
            attn_implementation="eager",
        )
        inputs = tokenizer(self.prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs.input_ids.size(1)
        # `deepgemm` experts impl is excluded — DeepGEMM kernels race in single-process
        # multi-GPU runs (which `device_map="auto"` always is for a model this size).
        for impl in ("eager", "batched_mm", "grouped_mm"):
            model.set_experts_implementation(impl)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            completion = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
            self.assertIn(self.expected_primes, completion, f"[{impl}] {completion!r}")

    def test_v4_flash_base_fp8_forward_compile_fullgraph_distributed(self):
        """EP=8 via ``torchrun``: one forward per impl through ``torch.compile(fullgraph=True)``.
        Each rank drives one device so ``deepgemm`` is in the sweep; megamoe is FP4-only."""
        rc = _run_distributed_compile_worker(
            loadtime_dispatch=None,
            runtime_dispatches=("batched_mm", "grouped_mm", "deepgemm"),
            model_id=self.model_id,
            prompt=self.prompt,
            add_special_tokens=True,
        )
        self.assertEqual(rc, 0, "torchrun forward-compile worker failed; see stdout above")
