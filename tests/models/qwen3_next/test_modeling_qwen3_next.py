# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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

import itertools
import tempfile
import unittest
from unittest.mock import patch

from parameterized import parameterized

from transformers import DataCollatorWithFlattening, is_torch_available
from transformers.testing_utils import (
    require_causal_conv1d,
    require_flash_linear_attention,
    require_torch,
    require_torch_gpu,
    require_torch_multi_accelerator,
    slow,
    torch_device,
)
from transformers.utils import is_flash_linear_attention_available


if is_torch_available():
    import torch

    from transformers import (
        DynamicCache,
        Qwen3NextForCausalLM,
        Qwen3NextModel,
    )
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

from ..._helpers import ids_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_modeling_common import (
    TEST_EAGER_MATCHES_SDPA_INFERENCE_PARAMETERIZATION,
    _test_eager_matches_sdpa_inference,
)
from ...unittest_compat import UnittestCompatMixin


class Qwen3NextModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = Qwen3NextModel

    small_config_overrides = {
        # NOTE(3outeille): must be 0.0 for TP backward tests. In train mode, non-zero dropout causes
        # different RNG states between the non-TP and TP model forward passes (they run sequentially),
        # leading to different dropout masks and mismatched losses.
        "attention_probs_dropout_prob": 0.0,
        "hidden_act": "silu",
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
    }

    def get_gated_delta_rule_inputs(
        self, batch_size, seq_length, num_k_heads, num_v_heads, k_head_dim, v_head_dim, requires_grad=False
    ):
        query = torch.randn(
            batch_size, seq_length, num_k_heads, k_head_dim, device=torch_device, requires_grad=requires_grad
        )
        key = torch.randn(
            batch_size, seq_length, num_k_heads, k_head_dim, device=torch_device, requires_grad=requires_grad
        )
        value = torch.randn(
            batch_size, seq_length, num_v_heads, v_head_dim, device=torch_device, requires_grad=requires_grad
        )
        g = -torch.rand(batch_size, seq_length, num_v_heads, device=torch_device)  # log-decays, must be <= 0
        beta = torch.rand(batch_size, seq_length, num_v_heads, device=torch_device)
        return query, key, value, g, beta


@require_torch
class Qwen3NextModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Qwen3NextModelTester

    def _get_conv_state_shape(self, batch_size: int, config):
        num_v_heads = config.linear_num_value_heads
        num_k_heads = config.linear_num_key_heads
        head_k_dim = config.linear_key_head_dim
        head_v_dim = config.linear_value_head_dim
        intermediate_size = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim

        return (batch_size, intermediate_size, config.linear_conv_kernel_dim)

    def _get_recurrent_state_shape(self, batch_size: int, config):
        num_v_heads = config.linear_num_value_heads
        head_k_dim = config.linear_key_head_dim
        head_v_dim = config.linear_value_head_dim

        return (batch_size, num_v_heads, head_k_dim, head_v_dim)

    def test_attention_outputs(self):
        "Needs to be overwritten as Qwen3-Next alternates between attention layers and gated deltanet layers."
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        # force eager attention to support output attentions
        config._attn_implementation = "eager"
        seq_len = getattr(self.model_tester, "seq_length", None)

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = False
            config.return_dict = True
            model = model_class._from_config(config, attn_implementation="eager")
            config = model.config
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), sum(layer == "full_attention" for layer in config.layer_types))

            # check that output_attentions also work using config
            del inputs_dict["output_attentions"]
            config.output_attentions = True
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), sum(layer == "full_attention" for layer in config.layer_types))
            self.assertListEqual(list(attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])
            out_len = len(outputs)

            # Check attention is always last and order is fine
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = True
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
                self_attentions = outputs.attentions

            self.assertEqual(out_len + 1, len(outputs))
            self.assertEqual(len(self_attentions), sum(layer == "full_attention" for layer in config.layer_types))
            self.assertListEqual(list(self_attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])

    def test_linear_attention_multi_token_cached_forward_matches_single_token(self):
        """
        Qwen3-Next's gated-delta-net layers must produce the same output for a token regardless of
        whether it's fed as a single-token cached forward or as the first token of a multi-token chunk
        after the cache has been populated (chunked-prefill continuation / speculative verification).
        A causal LM's logits at position `i` cannot depend on tokens at positions > `i`, even across
        separate forward calls with a shared cache.
        """
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        # GatedDeltaNet's fused norm-gate kernel only supports silu/swish/sigmoid; the shared tester
        # default `gelu` would raise before exercising the cache path.
        config.hidden_act = "silu"
        model = Qwen3NextModel._from_config(config)
        model.to(torch_device)
        model.eval()

        prefill_len = 8
        prompt = ids_tensor((1, prefill_len), config.vocab_size).to(torch_device)
        next_token = ids_tensor((1, 1), config.vocab_size).to(torch_device)

        # Reference: prefill, then forward the next token alone with the populated cache.
        cache_single = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, cache=cache_single, use_cache=True)
            single_out = model(input_ids=next_token, cache=cache_single, use_cache=True)
        ref_first = single_out.last_hidden_state[:, 0, :]

        # Under test: prefill, then forward [next_token, *distractors] in one call. The first
        # position must match the single-token forward exactly (causal attention).
        distractors = ids_tensor((1, 7), config.vocab_size).to(torch_device)
        multi_input = torch.cat([next_token, distractors], dim=1)
        cache_multi = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, cache=cache_multi, use_cache=True)
            multi_out = model(input_ids=multi_input, cache=cache_multi, use_cache=True)
        under_test_first = multi_out.last_hidden_state[:, 0, :]

        torch.testing.assert_close(under_test_first, ref_first, rtol=1e-4, atol=1e-4)

    @require_causal_conv1d
    @require_flash_linear_attention
    @require_torch_gpu
    def test_padding_free_matches_padded_fast_path_regression(self):
        torch.manual_seed(0)
        config = self.model_tester.get_config()
        model = Qwen3NextForCausalLM(config).to(torch_device).eval()

        data_collator = DataCollatorWithFlattening(
            return_tensors="pt", return_seq_idx=True, return_flash_attn_kwargs=True
        )
        test_cases = [
            (
                torch.tensor([[0, 0, 0, 1, 2, 3], [0, 0, 0, 0, 4, 5]], device=torch_device),
                torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1]], dtype=torch.long, device=torch_device),
                [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}],
            ),
            (
                torch.tensor([[0, 1, 2, 3, 4, 5], [0, 0, 0, 0, 0, 6]], device=torch_device),
                torch.tensor([[0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1]], dtype=torch.long, device=torch_device),
                [{"input_ids": [1, 2, 3, 4, 5]}, {"input_ids": [6]}],
            ),
        ]

        for padded_input_ids, attention_mask, features in test_cases:
            position_ids = ((attention_mask == 1).long().cumsum(dim=1) - 1) * (attention_mask == 1).long()
            padding_free_batch = data_collator(features)
            padding_free_batch = {
                key: value.to(torch_device) if torch.is_tensor(value) else value
                for key, value in padding_free_batch.items()
            }

            with torch.no_grad():
                res_padded = model(
                    input_ids=padded_input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                res_padfree = model(**padding_free_batch, use_cache=False)

            logits_padded = res_padded.logits[attention_mask.bool()]
            logits_padfree = res_padfree.logits[0]

            torch.testing.assert_close(logits_padded, logits_padfree, atol=1e-5, rtol=1e-5)

    @parameterized.expand(TEST_EAGER_MATCHES_SDPA_INFERENCE_PARAMETERIZATION)
    def test_eager_matches_sdpa_inference(
        self,
        name,
        dtype,
        padding_side,
        use_attention_mask,
        output_attentions,
        enable_kernels,
    ):
        """
        We need to overwrite this without the fp16 part of the dtype, because the slow path `torch_chunk_gated_delta_rule`
        is not robust enough (flaky test) in fp16 due to upscaling in fp32 and then downscaling to fp16 at the end
        """
        if dtype == "fp16":
            self.skipTest("Not robust in fp16")
        _test_eager_matches_sdpa_inference(
            self,
            name,
            dtype,
            padding_side,
            use_attention_mask,
            output_attentions,
            enable_kernels,
        )

    @require_torch_multi_accelerator
    def test_can_use_device_map(self):
        """
        Test that this model can be dispatched on multiple accelerators. It's not obvious as the Cache is not standard,
        and each layer need to use the correct device on which it reside (i.e. it needs to be lazy initialized).
        """
        for model_class in self.all_generative_model_classes:
            config, inputs_dict = self.prepare_config_and_inputs_for_generate()
            inputs_dict = {k: v.to(0) if isinstance(v, torch.Tensor) else v for k, v in inputs_dict.items()}
            # We want the linear attention layer to reside on device 1 with the device map (i.e. not the first/default device),
            # to check if cache initialization is on the correct device
            config.layer_types = ["full_attention", "linear_attention"]
            model = model_class(config).eval()

            with tempfile.TemporaryDirectory() as tmpdirname:
                model.save_pretrained(tmpdirname)
                del model
                model = model_class.from_pretrained(
                    tmpdirname,
                    device_map={
                        "lm_head": 0,
                        "model.embed_tokens": 0,
                        "model.norm": 0,
                        "model.layers.0": 0,
                        "model.layers.1": 1,
                    },
                )

                # Check that we indeed use 2 different devices for each layer
                self.assertTrue({param.device for param in model.model.layers[0].parameters()} == {torch.device(0)})
                self.assertTrue({param.device for param in model.model.layers[1].parameters()} == {torch.device(1)})

                # This should not crash
                _ = model.generate(**inputs_dict, max_new_tokens=5, min_new_tokens=5)

    @unittest.skipIf(is_flash_linear_attention_available(), "Targets the PyTorch GDN fallback")
    def test_gdn_empty_chunked_prefix(self):
        # Assisted decoding may process every input token in the recurrent suffix.
        query, key, value, g, beta = self.model_tester.get_gated_delta_rule_inputs(2, 0, 2, 4, 8, 16)
        state = torch.randn(2, 4, 8, 16, device=torch_device, dtype=torch.float16)
        with patch.object(torch.linalg, "solve_triangular", wraps=torch.linalg.solve_triangular) as solve:
            for initial_state in (None, state):
                for return_state in (False, True):
                    out, final_state = torch_chunk_gated_delta_rule(
                        query, key, value, g=g, beta=beta, initial_state=initial_state, output_final_state=return_state
                    )
                    torch.testing.assert_close(out, value)
                    if return_state:
                        expected = torch.zeros_like(state).float() if initial_state is None else state.float()
                        torch.testing.assert_close(final_state, expected)
                    else:
                        self.assertIsNone(final_state)
            solve.assert_not_called()

    # seq_length 3 fits in one padded chunk, 12 spans exactly 3 chunks, 13 spans 4 chunks with padding
    @parameterized.expand(itertools.product([3, 12, 13], [False, True]))
    def test_gdn_chunked_matches_recurrent(self, seq_length: int, with_initial_state: bool):
        """Ensures that the GDN implementation matches the recurrent one. This does not test if the GDN implementation
        is still correct, for this check PR #47625 or https://gist.github.com/remi-or/40397649f763f2dd38f8f7e453f08cb3
        """
        torch.manual_seed(0)
        batch_size, num_heads, k_head_dim, v_head_dim = 2, 3, 8, 16
        query, key, value, g, beta = self.model_tester.get_gated_delta_rule_inputs(
            batch_size, seq_length, num_heads, num_heads, k_head_dim, v_head_dim
        )
        initial_state = None
        if with_initial_state:
            initial_state = torch.randn(batch_size, num_heads, k_head_dim, v_head_dim, device=torch_device)

        # `g` and `beta` by keyword: FLA's fused recurrent kernel takes `gk` and `gv` between them
        chunk_out, chunk_state = torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=4,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        recurrent_out, recurrent_state = torch_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        # FLA's chunked kernel runs its dot products in TF32 (largest gap measured on a B200: 1.5e-3), the torch path in fp32
        atol, rtol = (5e-3, 5e-3) if is_flash_linear_attention_available() else (1e-5, 1e-4)
        torch.testing.assert_close(chunk_out, recurrent_out, rtol=rtol, atol=atol)
        torch.testing.assert_close(chunk_state, recurrent_state, rtol=rtol, atol=atol)

    @parameterized.expand([("chunked", True), ("recurrent", False)])
    def test_gdn_grouped_value_heads_match_repeated_query_key(self, name: str, chunked: bool):
        """Passing fewer query/key heads than value heads (grouped value attention, as in Qwen3.5 checkpoints) must
        match repeating each query/key head over its group of value heads, for the torch path and FLA kernels alike."""
        torch.manual_seed(0)
        batch_size, seq_length, num_k_heads, num_v_heads, k_head_dim, v_head_dim = 2, 13, 2, 6, 8, 16
        group_size = num_v_heads // num_k_heads
        query, key, value, g, beta = self.model_tester.get_gated_delta_rule_inputs(
            batch_size, seq_length, num_k_heads, num_v_heads, k_head_dim, v_head_dim, requires_grad=True
        )
        gated_delta_rule = torch_chunk_gated_delta_rule if chunked else torch_recurrent_gated_delta_rule
        # By keyword: FLA's fused recurrent kernel takes `gk` and `gv` between `g` and `beta`
        kwargs = {"g": g, "beta": beta, "output_final_state": True, "use_qk_l2norm_in_kernel": True}

        grouped_out, grouped_state = gated_delta_rule(query, key, value, **kwargs)
        repeated_out, repeated_state = gated_delta_rule(
            query.repeat_interleave(group_size, dim=2), key.repeat_interleave(group_size, dim=2), value, **kwargs
        )
        torch.testing.assert_close(grouped_out, repeated_out, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(grouped_state, repeated_state, rtol=1e-4, atol=1e-5)

        # FLA's fused recurrent kernel is forward-only; training goes through the chunked kernel
        if chunked:
            grad_out = torch.randn_like(grouped_out)
            grouped_grads = torch.autograd.grad(grouped_out, (query, key, value), grad_out)
            repeated_grads = torch.autograd.grad(repeated_out, (query, key, value), grad_out)
            for grouped_grad, repeated_grad in zip(grouped_grads, repeated_grads):
                torch.testing.assert_close(grouped_grad, repeated_grad, rtol=1e-4, atol=1e-5)


@slow
class Qwen3NextIntegrationTest(unittest.TestCase):
    pass
