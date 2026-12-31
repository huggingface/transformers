# Copyright 2026 the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Raon-1 mini model."""

import unittest
from unittest import mock

from transformers import AutoTokenizer, is_torch_available
from transformers.testing_utils import (
    Expectations,
    cleanup,
    is_flash_linear_attention_available,
    require_torch,
    require_torch_large_accelerator,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import Raon1MiniConfig, Raon1MiniForCausalLM, Raon1MiniModel
    from transformers.models.raon1_mini.generation_raon1_mini import Raon1MiniPresencePenaltyLogitsProcessor
    from transformers.models.raon1_mini.modeling_raon1_mini import Raon1MiniDeltaAttention, Raon1MiniHyperConnection
    from transformers.quantizers import AutoHfQuantizer


class Raon1MiniModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = Raon1MiniModel

    small_config_overrides = {
        "hidden_act": "silu",
        # Both attention types, with a dense MLP and with a mixture of experts
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "mlp_layer_types": ["dense", "sparse"],
        "linear_conv_kernel_dim": 2,
        "linear_head_dim": 16,
        "linear_num_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 16,
        "v_head_dim": 32,
        "moe_intermediate_size": 16,
        "num_local_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "reasoning_effort_steering": {"layers": [1], "alpha": {"none": 0, "high": 0.05, "max": 0}, "default": "high"},
    }


@require_torch
class Raon1MiniModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Raon1MiniModelTester
    model_tester: Raon1MiniModelTester

    def _get_conv_state_shape(self, batch_size: int, config):
        return (batch_size, 3 * config.linear_num_heads * config.linear_head_dim, config.linear_conv_kernel_dim)

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_heads, config.linear_head_dim, config.linear_head_dim)

    @unittest.skipIf(
        is_flash_linear_attention_available(),
        "FLA wraps `fused_recurrent_kda_fwd` in `torch.compiler.disable`, so the decode step cannot be traced as a "
        "full graph when the FLA kernel is installed",
    )
    def test_generate_compile_model_forward_fullgraph(self):
        super().test_generate_compile_model_forward_fullgraph()

    @unittest.skip("The specific cache format cannot be instantiated from dp/ddp data.")
    def test_multi_gpu_data_parallel_forward(self):
        pass

    @unittest.skip("MLA creates different head dims which avoids invoking the FA backend")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def test_recurrent_layers_mask_padding_on_continued_forward(self):
        with mock.patch("transformers.utils.import_utils.is_torchdynamo_compiling", return_value=True):
            super().test_recurrent_layers_mask_padding_on_continued_forward()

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
            mhc_shape = (batch_size, model_input_length, config.raon_mhc_streams, config.hidden_size)
            final_shape = (batch_size, model_input_length, config.hidden_size)
            expected_shapes = [mhc_shape] * (len(iter_hidden_states) - 1)
            expected_shapes.append(final_shape)

            # check hidden size
            self.assertListEqual(
                [state.shape for state in iter_hidden_states],
                expected_shapes,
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
                        text_config.raon_mhc_streams,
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

    def test_attention_outputs(self):
        """Overwritten: Raon-1 mini alternates linear attention layers with full-attention (MLA) layers, so only the
        latter contribute an attention map."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        config._attn_implementation = "eager"
        seq_len = getattr(self.model_tester, "seq_length", None)
        expected_num_attentions = sum(layer == "full_attention" for layer in config.layer_types)

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = False
            model = model_class._from_config(config, attn_implementation="eager")
            config = model.config
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(len(outputs.attentions), expected_num_attentions)

            # check that output_attentions also work using config
            del inputs_dict["output_attentions"]
            config.output_attentions = True
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), expected_num_attentions)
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
            self.assertEqual(out_len + 1, len(outputs))
            self_attentions = outputs.attentions
            self.assertEqual(len(self_attentions), expected_num_attentions)
            self.assertListEqual(list(self_attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])

    def test_residual_mixing_is_doubly_stochastic(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        hyper_connection = Raon1MiniHyperConnection(config).to(torch_device)
        with torch.no_grad():
            for name, param in hyper_connection.named_parameters():
                param.copy_(torch.randn_like(param) * (3.0 if name == "b_z" else 1.0))
            streams = torch.randn(2, 5, config.raon_mhc_streams, config.hidden_size, device=torch_device)
            _, comb, _ = hyper_connection(streams)
        ones = torch.ones_like(comb[..., 0])
        torch.testing.assert_close(comb.sum(-1), ones)
        torch.testing.assert_close(comb.sum(-2), ones)
        self.assertGreaterEqual(comb.min().item(), -1e-6)

    def test_write_gate_is_separate_from_erase_gate(self):
        """The recurrence must be `S <- S - erase * (S k) k^T + write * v k^T`, with one decay per key channel."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        layer = Raon1MiniDeltaAttention(config, layer_idx=0).to(torch_device).eval()
        with torch.no_grad():
            for param in layer.parameters():
                param.copy_(torch.randn_like(param) * 0.5)
            hidden_states = torch.randn(1, 6, config.hidden_size, device=torch_device)
            output = layer(hidden_states)

            projections = [layer.q_proj, layer.k_proj, layer.v_proj]
            mixed_qkv = torch.cat([proj(hidden_states) for proj in projections], dim=-1).transpose(1, 2)
            mixed_qkv = torch.nn.functional.silu(layer.conv1d(mixed_qkv)[..., :6]).transpose(1, 2)
            q, k, v = (x.view(6, layer.num_heads, layer.head_dim) for x in mixed_qkv.chunk(3, dim=-1))
            q, k = (x / (x.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
            decay = layer.forget_gate(hidden_states)[0].exp()
            erase = layer.b_proj(hidden_states)[0]
            write = torch.sigmoid(erase + layer.rda_w_proj(hidden_states)[0])
            erase = torch.sigmoid(erase)

            state = torch.zeros(layer.num_heads, layer.head_dim, layer.head_dim, device=torch_device)
            outputs = []
            for i in range(6):
                state = state * decay[i].unsqueeze(-1)
                memory = torch.einsum("hkv,hk->hv", state, k[i])
                update = write[i, :, None] * v[i] - erase[i, :, None] * memory
                state = state + torch.einsum("hk,hv->hkv", k[i], update)
                outputs.append(torch.einsum("hkv,hk->hv", state, q[i]) * layer.head_dim**-0.5)
            gate = layer.g_proj(hidden_states).view(6, layer.num_heads, layer.head_dim)
            expected = layer.o_proj(layer.o_norm(torch.stack(outputs), gate).reshape(1, 6, -1))
        torch.testing.assert_close(output, expected, rtol=1e-3, atol=1e-4)

    def test_reasoning_effort_steers_the_experts(self):
        """Each effort adds the steering vector with its own strength, and `none` is not the same as unsteered."""
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = Raon1MiniForCausalLM(config).to(torch_device).eval()
        layer, steering = model.model.layers[1], torch.randn(config.hidden_size, device=torch_device)
        layer.reasoning_effort_steering.copy_(steering)

        hidden_states = torch.randn(1, 3, config.hidden_size, device=torch_device)
        with torch.no_grad():
            for effort, alpha in (("none", 0.1), ("high", 0.05), (None, 0.05), ("max", 0.0)):
                torch.testing.assert_close(layer.steer(hidden_states, effort), hidden_states + alpha * steering)

            logits = {effort: model(**inputs, reasoning_effort=effort).logits for effort in ("none", "high", None)}
        torch.testing.assert_close(logits[None], logits["high"])
        self.assertFalse(torch.allclose(logits["none"], logits["high"]))

        model.generate(inputs["input_ids"], max_new_tokens=2, reasoning_effort="none")
        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            model.generate(inputs["input_ids"], max_new_tokens=2, reasoning_effort="unknown")

    def test_presence_penalty(self):
        """It is applied once per generated token and not to the prompt, from the generation config or as an argument."""
        processor = Raon1MiniPresencePenaltyLogitsProcessor(penalty=1.5, prompt_length=2)
        input_ids = torch.tensor([[0, 1, 2, 2, 3]], device=torch_device)
        scores = processor(input_ids, torch.zeros(1, 5, device=torch_device))
        self.assertEqual(scores.tolist(), [[0.0, 0.0, -1.5, -1.5, 0.0]])

        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = Raon1MiniForCausalLM(config).to(torch_device).eval()
        model.generation_config.eos_token_id = None
        prompt = inputs["input_ids"]

        def generate(**kwargs):
            return model.generate(prompt, max_new_tokens=10, do_sample=False, **kwargs)[:, prompt.shape[1] :]

        # No token is repeated with a penalty this large
        penalized = generate(presence_penalty=1e4)
        self.assertTrue(all(len(set(row)) == len(row) for row in penalized.tolist()))
        unpenalized = generate()
        model.generation_config.presence_penalty = 1e4
        self.assertEqual(generate().tolist(), penalized.tolist())
        self.assertEqual(generate(presence_penalty=0).tolist(), unpenalized.tolist())

    def test_config_of_released_checkpoints(self):
        config = Raon1MiniConfig(
            num_hidden_layers=5,
            hidden_act="situ",
            first_k_dense_replace=1,
            rda_config={
                "num_heads": 8,
                "head_dim": 32,
                "conv_kernel_size": 3,
                "gate_lower_bound": -4.0,
                "rda_layers": [1, 2, 3],
                "mla_layers": [4, 5],
            },
        )
        self.assertEqual(config.layer_types, ["linear_attention"] * 3 + ["full_attention"] * 2)
        self.assertEqual(config.mlp_layer_types, ["dense"] + ["sparse"] * 4)
        self.assertEqual((config.linear_num_heads, config.linear_head_dim), (8, 32))
        self.assertEqual((config.linear_conv_kernel_dim, config.linear_lower_bound), (3, -4.0))
        self.assertEqual(config.hidden_act, "silu")

    def test_mxfp8_config_of_released_checkpoints_only_quantizes_experts(self):
        """The skip-list of the released checkpoints was written for modules that are named and split differently."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        quantization_config = {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "ignored_layers": [
                "lm_head",
                "model.layers.*.self_attn*",
                "model.layers.*.mlp*",
                "model.layers.*.moe.gate*",
                "model.layers.*.moe.shared_experts*",
                "model.layers.*.moe.experts$",
            ],
            "dequantize": False,
        }
        config = Raon1MiniConfig(**{**config.to_dict(), "quantization_config": quantization_config})
        self.assertEqual(config.quantization_config["scale_fmt"], "ue8m0")

        for model_class, prefix in ((Raon1MiniForCausalLM, "model."), (Raon1MiniModel, "")):
            with self.subTest(model_class=model_class), torch.device("meta"):
                model = model_class(config)
                quantizer = AutoHfQuantizer.from_config(config.quantization_config, pre_quantized=True)
                quantizer._process_model_before_weight_loading(model)
                quantized = [name for name, param in model.named_parameters() if param.dtype == torch.float8_e4m3fn]
                experts = f"{prefix}layers.1.mlp.experts"
                self.assertEqual(quantized, [f"{experts}.gate_up_proj", f"{experts}.down_proj"])


@slow
@require_torch_large_accelerator(memory=40)
@require_torch
class Raon1MiniIntegrationTest(unittest.TestCase):
    model_id = "KRAFTON/Raon-1-mini"

    def setUp(self):
        cleanup(torch_device, gc_collect=True)

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    # The experts of the checkpoint are stored in FP8, which only runs with the kernel from the hub
    @mock.patch.dict("os.environ", {"USE_HUB_KERNELS": "YES"})
    def test_generation_with_thinking_turned_off(self):
        model = Raon1MiniForCausalLM.from_pretrained(self.model_id, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        prompts = ["What is 17 * 23?", "Tell me about the french revolution."]
        inputs = tokenizer.apply_chat_template(
            [[{"role": "user", "content": prompt}] for prompt in prompts],
            add_generation_prompt=True,
            enable_thinking=False,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(torch_device)

        outputs = model.generate(**inputs, reasoning_effort="none", max_new_tokens=30, do_sample=False)
        decoded_outputs = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)

        EXPECTED_DECODED_TEXT = Expectations({  # evaluated on an L40S
            (None, None): [
                "17 × 23 = **391**",
                "The French Revolution (1789–1799) was a period of radical social and political upheaval in France that transformed the country and had profound effects on Europe and the world. Here's an overview:\n\n**",
            ],
        }).get_expectation()  # fmt: skip
        self.assertEqual(decoded_outputs, EXPECTED_DECODED_TEXT)
