# Copyright 2025 The HuggingFace Team. All rights reserved.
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

import json
import math
import os
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from parameterized import parameterized

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    FineGrainedFP8Config,
    OPTForCausalLM,
)
from transformers.integrations.finegrained_fp8 import Fp8Dequantize
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
from transformers.testing_utils import (
    get_device_properties,
    require_accelerate,
    require_torch_accelerator,
    require_torch_gpu,
    require_torch_multi_accelerator,
    require_torch_multi_gpu,
    slow,
    torch_device,
)
from transformers.utils import is_torch_available

from ...test_memory_cleanup_mixin import MemoryCleanupMixin, with_grad


if is_torch_available():
    import torch


@contextmanager
def _patch_no_accelerator():
    with ExitStack() as stack:
        stack.enter_context(patch("torch.cuda.is_available", return_value=False))
        if hasattr(torch, "xpu"):
            stack.enter_context(patch("torch.xpu.is_available", return_value=False))
            stack.enter_context(
                patch("transformers.quantizers.quantizer_finegrained_fp8.is_torch_xpu_available", return_value=False)
            )
        yield


@require_torch_accelerator
class FineGrainedFP8ConfigTest(unittest.TestCase):
    def test_to_dict(self):
        """
        Simple test that checks if one uses a config and converts it to a dict, the dict is the same as the config object
        """
        quantization_config = FineGrainedFP8Config()
        config_to_dict = quantization_config.to_dict()

        for key in config_to_dict:
            self.assertEqual(getattr(quantization_config, key), config_to_dict[key])

    def test_from_dict(self):
        """
        Simple test that checks if one uses a dict and converts it to a config object, the config object is the same as the dict
        """
        dict = {"modules_to_not_convert": ["lm_head.weight"], "quant_method": "fp8"}
        quantization_config = FineGrainedFP8Config.from_dict(dict)

        self.assertEqual(dict["modules_to_not_convert"], quantization_config.modules_to_not_convert)
        self.assertEqual(dict["quant_method"], quantization_config.quant_method)


@slow
@require_accelerate
@require_torch_accelerator
@unittest.skipIf(
    get_device_properties()[0] == "cuda"
    and (get_device_properties()[1] < 8 or (get_device_properties()[1] == 8 and get_device_properties()[2] < 9)),
    "Skipping FP8QuantizerTest because it is not supported on GPU with capability < 8.9",
)
class FP8QuantizerTest(MemoryCleanupMixin, unittest.TestCase):
    model_name = "meta-llama/Llama-3.2-1B"
    quantized_model_name = "hf-internal-testing/Llama-3.2-1B-Instruct-fp8"
    input_text = "Once upon a time"
    max_new_tokens = 10
    EXPECTED_OUTPUTS = {
        "Once upon a time, there was a little girl who loved to play",
        "Once upon a time, there was a man who was very rich.",
        "Once upon a time, there was a man who was a very rich",
    }
    EXPECTED_DEQUANTIZED_OUTPUT = "Once upon a time, in a small village nestled in the rolling hills"
    device_map = torch_device
    offload_device_map = {
        "model.embed_tokens": 0,
        "model.layers.0": 0,
        "model.layers.1": 0,
        "model.layers.2": 0,
        "model.layers.3": 0,
        "model.layers.4": 0,
        "model.layers.5": 0,
        "model.layers.6": 0,
        "model.layers.7": "cpu",
        "model.layers.8": "cpu",
        "model.layers.9": "cpu",
        "model.layers.10": "cpu",
        "model.layers.11": "cpu",
        "model.layers.12": "cpu",
        "model.layers.13": "cpu",
        "model.layers.14": "cpu",
        "model.layers.15": "cpu",
        "model.rotary_emb": "cpu",
        "model.norm": "cpu",
        "lm_head": 0,
    }

    @classmethod
    def setUpClass(cls):
        """
        Setup quantized model
        """
        super().setUpClass()
        cls.quantization_config = FineGrainedFP8Config()
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model_name)
        cls.quantized_model = AutoModelForCausalLM.from_pretrained(
            cls.model_name, device_map=cls.device_map, quantization_config=cls.quantization_config
        )

    @parameterized.expand(
        [
            "hf-internal-testing/tiny-random-Qwen3MoeForCausalLM",
            "hf-internal-testing/tiny-random-MixtralForCausalLM",
        ]
    )
    def test_moe_conversion_doesnt_raise(self, model_id):
        quantization_config = FineGrainedFP8Config(weight_block_size=(32, 32))
        AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quantization_config)

    def test_quantized_model_conversion(self):
        """
        Simple test that checks if the quantized model has been converted properly
        """

        from transformers.integrations import FP8Linear, replace_with_fp8_linear

        model_id = "facebook/opt-350m"
        config = AutoConfig.from_pretrained(model_id, revision="cb32f77e905cccbca1d970436fb0f5e6b58ee3c5")
        quantization_config = FineGrainedFP8Config()

        with torch.device("meta"):
            model = OPTForCausalLM(config)

        nb_linears = 0
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                nb_linears += 1
        model = replace_with_fp8_linear(model, quantization_config=quantization_config)
        nb_fp8_linear = 0
        for module in model.modules():
            if isinstance(module, FP8Linear):
                nb_fp8_linear += 1
        self.assertEqual(nb_linears, nb_fp8_linear)
        with torch.device("meta"):
            model = OPTForCausalLM(config)
        quantization_config = FineGrainedFP8Config()
        model = replace_with_fp8_linear(model, modules_to_not_convert=["fc1"], quantization_config=quantization_config)
        nb_fp8_linear = 0
        for module in model.modules():
            if isinstance(module, FP8Linear):
                nb_fp8_linear += 1
        self.assertEqual(nb_linears - 24, nb_fp8_linear)

    def test_quantizer_validation_no_accelerator(self):
        """Test quantizer validation when CUDA/XPU is not available"""
        with _patch_no_accelerator():
            config = FineGrainedFP8Config()
            quantizer = FineGrainedFP8HfQuantizer(config)
            quantizer.pre_quantized = False

            with self.assertRaises(RuntimeError):
                quantizer.validate_environment()

    def test_dequantization_no_accelerator(self):
        """Test dequantization when CUDA/XPU is not available"""
        with _patch_no_accelerator():
            config = FineGrainedFP8Config()
            quantizer = FineGrainedFP8HfQuantizer(config)
            quantizer.pre_quantized = True
            quantizer.validate_environment()
            self.assertTrue(quantizer.quantization_config.dequantize)

    def test_quantized_model(self):
        """
        Simple test that checks if the quantized model is working properly
        """
        input_ids = self.tokenizer(self.input_text, return_tensors="pt").to(self.device_map)

        output = self.quantized_model.generate(**input_ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        output_tokens = self.tokenizer.decode(output[0], skip_special_tokens=True)
        self.assertIn(output_tokens, self.EXPECTED_OUTPUTS)

    def test_dequantized_model(self):
        """
        Simple test that checks if the dequantized model is working properly
        """
        quantization_config = FineGrainedFP8Config(dequantize=True)
        dequantized_model = AutoModelForCausalLM.from_pretrained(
            self.quantized_model_name, device_map=self.device_map, quantization_config=quantization_config
        )
        input_ids = self.tokenizer(self.input_text, return_tensors="pt").to(self.device_map)
        output = dequantized_model.generate(**input_ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        output_tokens = self.tokenizer.decode(output[0], skip_special_tokens=True)
        self.assertEqual(output_tokens, self.EXPECTED_DEQUANTIZED_OUTPUT)
        del dequantized_model

    def test_dequantize_when_no_accelerator(self):
        """
        Simple test that checks if the dequantized model is working properly when no accelerator is available
        """
        with _patch_no_accelerator():
            dequantized_model = AutoModelForCausalLM.from_pretrained(self.quantized_model_name, device_map="cpu")
            input_ids = self.tokenizer(self.input_text, return_tensors="pt").to("cpu")
            output = dequantized_model.generate(**input_ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            output_tokens = self.tokenizer.decode(output[0], skip_special_tokens=True)
            self.assertEqual(output_tokens, self.EXPECTED_DEQUANTIZED_OUTPUT)
            del dequantized_model

    def test_save_pretrained(self):
        """
        Simple test that checks if the quantized model is working properly after being saved and loaded
        """
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.quantized_model.save_pretrained(tmpdirname)

            model = AutoModelForCausalLM.from_pretrained(tmpdirname, device_map=self.device_map)

            input_ids = self.tokenizer(self.input_text, return_tensors="pt").to(self.device_map)

            output = model.generate(**input_ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            self.assertIn(self.tokenizer.decode(output[0], skip_special_tokens=True), self.EXPECTED_OUTPUTS)

    def test_weight_and_weight_scale_inv(self):
        """
        Simple test that checks if the weight and weight_scale_inv are working properly
        """
        weight = self.quantized_model.model.layers[0].self_attn.q_proj.weight
        weight_scale_inv = self.quantized_model.model.layers[0].self_attn.q_proj.weight_scale_inv
        self.assertEqual(weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(weight_scale_inv.dtype, torch.float32)
        self.assertEqual(weight.shape, (weight_scale_inv.shape[0] * 128, weight_scale_inv.shape[1] * 128))

    def test_block_size(self):
        """
        Simple test that checks if the block size is working properly
        """
        self.assertEqual(self.quantized_model.config.quantization_config.weight_block_size, (128, 128))
        quantization_config = FineGrainedFP8Config(weight_block_size=(32, 32))
        quantized_model = AutoModelForCausalLM.from_pretrained(
            self.model_name, device_map=self.device_map, quantization_config=quantization_config
        )
        self.assertEqual(quantized_model.config.quantization_config.weight_block_size, (32, 32))

    @require_torch_multi_accelerator
    def test_quantized_model_multi_accelerators(self):
        """
        Simple test that checks if the quantized model is working properly with multiple accelerators
        set CUDA_VISIBLE_DEVICES=0,1 if you have more than 2 GPUs; or set ZE_AFFINITY_MASK=0,1 if you
        have more than 2 XPUs.
        """
        input_ids = self.tokenizer(self.input_text, return_tensors="pt").to(self.device_map)
        quantization_config = FineGrainedFP8Config()
        # need to empty cache or set max_memory, otherwise we will use the reserved memory that was not allocated when computing max-memory
        # this will lead to put the entire model to device 0.
        quantized_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            quantization_config=quantization_config,
            max_memory={0: "1GB", 1: "10GB"},
        )
        self.assertTrue(set(quantized_model.hf_device_map.values()) == {0, 1})

        output = quantized_model.generate(**input_ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        self.assertIn(self.tokenizer.decode(output[0], skip_special_tokens=True), self.EXPECTED_OUTPUTS)

    @require_torch_multi_accelerator
    def test_save_pretrained_multi_accelerators(self):
        """
        Simple test that checks if the quantized model is working properly after being saved and loaded
        """
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.quantized_model.save_pretrained(tmpdirname)
            # need to empty cache or set max_memory, otherwise we will use the reserved memory that was not allocated when computing max-memory
            # this will lead to put the entire model to device 0.
            model = AutoModelForCausalLM.from_pretrained(
                tmpdirname, device_map="auto", max_memory={0: "1GB", 1: "10GB"}
            )
            self.assertTrue(set(model.hf_device_map.values()) == {0, 1})

            input_ids = self.tokenizer(self.input_text, return_tensors="pt").to(self.device_map)

            output = model.generate(**input_ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            self.assertIn(self.tokenizer.decode(output[0], skip_special_tokens=True), self.EXPECTED_OUTPUTS)

    def test_quantized_model_offload(self):
        """
        Simple test that checks if the quantized model returns an error when loading with cpu/disk offloaded
        """
        with self.assertRaisesRegex(
            ValueError, "You are attempting to load an FP8 model with a device_map that contains a cpu/disk device."
        ):
            AutoModelForCausalLM.from_pretrained(
                self.model_name, device_map=self.offload_device_map, quantization_config=self.quantization_config
            )

    def test_save_pretrained_offload(self):
        """
        Simple test that checks if the saved quantized model is working properly cpu/disk offload
        """
        with tempfile.TemporaryDirectory() as tmpdirname:
            self.quantized_model.save_pretrained(tmpdirname)

            input_ids = self.tokenizer(self.input_text, return_tensors="pt").to(self.device_map)

            quantized_model = AutoModelForCausalLM.from_pretrained(tmpdirname, device_map=self.offload_device_map)
            output = quantized_model.generate(**input_ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            self.assertIn(self.tokenizer.decode(output[0], skip_special_tokens=True), self.EXPECTED_OUTPUTS)

    def test_compute_module_sizes(self):
        r"""
        Test if we compute the right module sizes needed to generate the device map.
        Also test if we get the right values for `total_byte_count` in `caching_allocator_warmup`.
        """
        from transformers.integrations import FP8Linear
        from transformers.integrations.accelerate import compute_module_sizes
        from transformers.modeling_utils import expand_device_map, get_total_byte_count
        from transformers.quantizers import AutoHfQuantizer

        # we need to preprocess the model like that because device_map calculation happens before we load the weights inside the model.
        # For normal wieghts, it's fine but for quantized weights, the tensors dtype might change during loading.
        with torch.device("meta"):
            config = AutoConfig.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
            model_size, _ = compute_module_sizes(model, only_modules=False)

            expected_keys = [name for name, _ in model.named_parameters()] + [
                name for name, _ in model.named_buffers()
            ]
            expanded_device_map = expand_device_map({"": torch_device}, expected_keys)
            total_byte_count = list(get_total_byte_count(model, expanded_device_map).values())[0]

            # testing prequantized = False should be enough, the shape should be the same whether it is pre-quantized or not
            hf_quantizer = AutoHfQuantizer.from_config(FineGrainedFP8Config(), pre_quantized=False)
            hf_quantizer.preprocess_model(model=model, config=model.config)
            quantized_model_size, _ = compute_module_sizes(model, hf_quantizer, only_modules=False)

            expected_keys = [name for name, _ in model.named_parameters()] + [
                name for name, _ in model.named_buffers()
            ]
            expanded_device_map = expand_device_map({"": torch_device}, expected_keys)
            quantized_total_byte_count = list(get_total_byte_count(model, expanded_device_map, hf_quantizer).values())[
                0
            ]

        for name, module in model.named_modules():
            if isinstance(module, FP8Linear):
                # from 16 bits to 8 bits
                assert int(model_size[f"{name}.weight"] // 2) == int(quantized_model_size[f"{name}.weight"])

        # check that we get the same value, as we use `compute_module_sizes` in `get_total_byte_count`
        assert total_byte_count == model_size[""]
        assert quantized_total_byte_count == quantized_model_size[""]

        # we should at least have 1.5 times memory reduction in total
        assert model_size[""] > quantized_model_size[""] * 1.5

    @parameterized.expand(["eager", "batched_mm", "grouped_mm", "deepgemm"])
    def test_quantized_moe_forward(self, experts_implementation):
        """
        Checks implicitly if the moe implementation is correct, i.e. it does not crash for cases
        where the indices go over `top_k` as shown within the Minimax M2 model
        """
        # deepgemm only has CUDA kernels, skip on other devices
        if experts_implementation == "deepgemm" and torch_device != "cuda":
            self.skipTest("deepgemm is only supported on CUDA")
        if experts_implementation == "deepgemm":
            from transformers.integrations.deepgemm import is_sm100

            if is_sm100():
                self.skipTest("DeepGEMM takes only UE8M0 scales on SM100, and this checkpoint's are float32")

        model = AutoModelForCausalLM.from_pretrained(
            "hf-internal-testing/MiniMax-M2-Tiny-FP8",  # single layer version
            experts_implementation=experts_implementation,
            device_map=self.device_map,
        )
        assert model.config._experts_implementation == experts_implementation

        tokenizer = AutoTokenizer.from_pretrained("MiniMaxAI/MiniMax-M2")
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "What is your favourite condiment?"}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "Well, I'm quite partial to a good squeeze of fresh lemon juice. It adds just the right amount of zesty flavour to whatever I'm cooking up in the kitchen!",
                    }
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "Do you have mayonnaise recipes?"}]},
        ]
        model_inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(
            self.device_map
        )

        # Only caring about this not crashing
        _ = model.generate(**model_inputs, max_new_tokens=24)

    def test_dequantized_model_takes_the_requested_dtype(self):
        """
        Checks that a dequantized model takes the requested dtype everywhere, including the weights the checkpoint
        stores unquantized (embeddings, norms, lm_head)
        """
        model = AutoModelForCausalLM.from_pretrained(
            "hf-internal-testing/MiniMax-M2-Tiny-FP8",
            quantization_config=FineGrainedFP8Config(dequantize=True),
            dtype=torch.float32,
            device_map=self.device_map,
        )
        self.assertEqual({param.dtype for param in model.parameters()}, {torch.float32})
        model(input_ids=torch.arange(10, 20, device=self.device_map).unsqueeze(0))

    def test_experts_only(self):
        """
        Checks that `experts_only=True` keeps the experts in FP8 and loads the other linear layers dequantized, and
        that the model saves and reloads as is
        """
        from transformers.integrations.finegrained_fp8 import FP8Experts, FP8Linear

        model_id = "hf-internal-testing/MiniMax-M2-Tiny-FP8"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=FineGrainedFP8Config(experts_only=True), device_map=self.device_map
        )
        self.assertFalse(any(isinstance(module, FP8Linear) for module in model.modules()))
        self.assertTrue(any(isinstance(module, FP8Experts) for module in model.modules()))

        # The other linear layers have the weights of a fully dequantized model
        dequantized = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=FineGrainedFP8Config(dequantize=True), device_map=self.device_map
        )
        dequantized_state_dict = dequantized.state_dict()
        q_proj_weight = model.model.layers[0].self_attn.q_proj.weight
        self.assertEqual(q_proj_weight.dtype, torch.bfloat16)
        torch.testing.assert_close(
            q_proj_weight, dequantized_state_dict["model.layers.0.self_attn.q_proj.weight"], rtol=0, atol=0
        )

        # The config keeps the checkpoint's unquantized layers and adds the dequantized ones
        modules_to_not_convert = model.config.quantization_config.modules_to_not_convert
        self.assertEqual(modules_to_not_convert[:3], ["gate", "e_score_correction_bias", "lm_head"])
        self.assertIn("model.layers.0.self_attn.q_proj", modules_to_not_convert)

        input_ids = torch.arange(10, 20, device=self.device_map).unsqueeze(0)
        with torch.no_grad():
            logits = model(input_ids).logits
        # Reloads as saved, then as a loader that doesn't read `experts_only` would: the saved list of the layers left
        # out of FP8 is enough
        for drop_experts_only in [False, True]:
            with tempfile.TemporaryDirectory() as tmpdirname:
                model.save_pretrained(tmpdirname)
                if drop_experts_only:
                    config_path = os.path.join(tmpdirname, "config.json")
                    with open(config_path, encoding="utf-8") as f:
                        config = json.load(f)
                    del config["quantization_config"]["experts_only"]
                    with open(config_path, "w", encoding="utf-8") as f:
                        json.dump(config, f)
                reloaded = AutoModelForCausalLM.from_pretrained(tmpdirname, device_map=self.device_map)
            reloaded_state_dict = reloaded.state_dict()
            self.assertEqual(reloaded_state_dict.keys(), model.state_dict().keys())
            for name, param in model.state_dict().items():
                torch.testing.assert_close(reloaded_state_dict[name], param, rtol=0, atol=0)
            with torch.no_grad():
                torch.testing.assert_close(reloaded(input_ids).logits, logits, rtol=0, atol=0)

    def test_experts_only_quantize_while_loading(self):
        """
        Checks that quantizing while loading with `experts_only=True` only quantizes the experts
        """
        from transformers.integrations.finegrained_fp8 import FP8Experts, FP8Linear

        quantization_config = FineGrainedFP8Config(weight_block_size=(32, 32), experts_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            "hf-internal-testing/tiny-random-Qwen3MoeForCausalLM",
            quantization_config=quantization_config,
            device_map=self.device_map,
        )
        self.assertFalse(any(isinstance(module, FP8Linear) for module in model.modules()))
        self.assertTrue(any(isinstance(module, FP8Experts) for module in model.modules()))
        self.assertEqual(model.model.layers[0].self_attn.q_proj.weight.dtype, torch.bfloat16)
        model(input_ids=torch.arange(10, 20, device=self.device_map).unsqueeze(0))

    @parameterized.expand(["eager", "grouped_mm"])
    @with_grad
    def test_quantized_moe_backward(self, experts_implementation):
        """
        Checks that the FP8 layers pass the input gradient back through their dequantized weights, so adapters can
        train on top of them: the gradient matches the one of the dequantized model
        """
        model_id = "hf-internal-testing/MiniMax-M2-Tiny-FP8"
        input_ids = torch.arange(10, 74, device=self.device_map).unsqueeze(0)
        grads = []
        for kwargs in [
            {"experts_implementation": experts_implementation},
            {"quantization_config": FineGrainedFP8Config(dequantize=True)},
        ]:
            model = AutoModelForCausalLM.from_pretrained(model_id, device_map=self.device_map, **kwargs)
            inputs_embeds = model.get_input_embeddings()(input_ids).detach().requires_grad_()
            model(inputs_embeds=inputs_embeds, labels=input_ids).loss.backward()
            grads.append(inputs_embeds.grad.float())

        grad, expected = grads
        # The FP8 forward also quantizes the activations, hence the tolerance
        self.assertLess(((grad - expected).norm() / expected.norm()).item(), 0.1)


@require_torch_accelerator
@unittest.skipIf(
    get_device_properties()[0] == "cuda"
    and (get_device_properties()[1] < 8 or (get_device_properties()[1] == 8 and get_device_properties()[2] < 9)),
    "Skipping FP8LinearTest because it is not supported on GPU with capability < 8.9",
)
class FP8LinearTest(unittest.TestCase):
    device = torch_device

    def test_linear_preserves_shape(self):
        """
        Test that FP8Linear preserves shape when in_features == out_features.
        """
        from transformers.integrations import FP8Linear

        linear = FP8Linear(256, 256, block_size=(128, 128)).to(self.device)
        x = torch.rand((1, 5, 256)).to(self.device)

        x_ = linear(x)
        self.assertEqual(x_.shape, x.shape)

    def test_linear_with_diff_feature_size_preserves_shape(self):
        """
        Test that FP8Linear generates the correct shape when in_features != out_features.
        """
        from transformers.integrations import FP8Linear

        linear = FP8Linear(128, 256, block_size=(128, 128)).to(self.device)
        x = torch.rand((1, 5, 128)).to(self.device)

        x_ = linear(x)
        self.assertEqual(x_.shape, (1, 5, 256))

    def test_linear_backward_goes_through_dequantized_weight(self):
        """
        Test that FP8Linear passes the input gradient through its dequantized weight, so adapters can train on top of it.
        """
        from transformers.integrations import FP8Linear

        linear = FP8Linear(256, 384, block_size=(128, 128)).to(self.device)
        linear.weight.data = torch.randn(384, 256).to(self.device, torch.float8_e4m3fn)
        linear.weight_scale_inv.data = torch.rand(3, 2).to(self.device) + 0.5
        x = torch.randn((1, 5, 256), dtype=torch.bfloat16).to(self.device).requires_grad_()

        linear(x).sum().backward()

        # The backward runs in the input's dtype: the weight and its scales are cast to it before they are multiplied
        scale = linear.weight_scale_inv.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        weight = linear.weight.to(torch.bfloat16) * scale.to(torch.bfloat16)
        expected = torch.ones(1, 5, 384, dtype=torch.bfloat16, device=self.device) @ weight
        torch.testing.assert_close(x.grad, expected, rtol=1e-2, atol=1e-1)

    def test_grouped_linear_backward_goes_through_dequantized_weight(self):
        """
        Test that FP8GroupedLinear passes the input gradient through its dequantized weight, group by group.
        """
        from transformers.integrations.finegrained_fp8 import FP8GroupedLinear

        linear = FP8GroupedLinear(256, 512, n_groups=2, block_size=(128, 128)).to(self.device)
        linear.weight.data = torch.randn(512, 256).to(self.device, torch.float8_e4m3fn)
        linear.weight_scale_inv.data = torch.rand(4, 2).to(self.device) + 0.5
        x = torch.randn((3, 2, 256), dtype=torch.bfloat16).to(self.device).requires_grad_()

        linear(x).sum().backward()

        # The backward runs in the input's dtype: the weight and its scales are cast to it before they are multiplied
        scale = linear.weight_scale_inv.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        weight = (linear.weight.to(torch.bfloat16) * scale.to(torch.bfloat16)).view(2, 256, 256)
        expected = torch.ones(3, 2, 1, 256, dtype=torch.bfloat16, device=self.device) @ weight
        torch.testing.assert_close(x.grad, expected.squeeze(2), rtol=1e-2, atol=1e-1)


class FP8EmbeddingTest(unittest.TestCase):
    """
    Some checkpoints quantize an embedding *table* rather than a linear (Qwen4-Exp's n-gram/PLE
    table).
    """

    def test_lookup_applies_the_per_tensor_scale(self):
        """Without the rescale the rows come back as raw FP8 and blow up the next matmul."""
        from transformers.integrations import FP8Embedding

        table = torch.randn(64, 16, dtype=torch.bfloat16)
        scale = table.abs().max().float() / torch.finfo(torch.float8_e4m3fn).max
        embedding = FP8Embedding(64, 16)
        embedding.weight = torch.nn.Parameter((table.float() / scale).to(torch.float8_e4m3fn), requires_grad=False)
        embedding.weight_scale = torch.nn.Parameter(scale.to(torch.bfloat16).reshape(1), requires_grad=False)

        ids = torch.randint(0, 64, (2, 5))
        rows, expected = embedding(ids), table[ids]

        self.assertEqual(rows.dtype, expected.dtype)
        error = (rows.float() - expected.float()).abs().max() / expected.float().abs().max()
        self.assertLess(error, 0.1)

    def test_patterns_match_by_suffix_and_honour_the_skip_list(self):
        """Suffixes match whether or not the text model is nested under a multimodal wrapper."""
        from transformers.integrations import FP8Embedding, replace_with_fp8_embedding

        model = torch.nn.ModuleDict(
            {n: torch.nn.ModuleDict({"table": torch.nn.Embedding(8, 4)}) for n in ("layers", "language_model")}
        )
        model.other = torch.nn.Embedding(8, 4)
        replace_with_fp8_embedding(model, ["table"], modules_to_not_convert=["language_model.table"])

        self.assertIsInstance(model["layers"]["table"], FP8Embedding)  # matched by suffix
        self.assertIs(type(model["language_model"]["table"]), torch.nn.Embedding)  # skip-listed
        self.assertIs(type(model.other), torch.nn.Embedding)  # no pattern match


class FP8DeepGEMMMultiDeviceTest(unittest.TestCase):
    """`_disable_deepgemm_on_multi_device` must flag FP8 modules based on the devices they actually
    occupy — DeepGEMM's kernels are bound to a single CUDA context and corrupt across devices, but a
    model that fits on one device must keep DeepGEMM even when other GPUs are visible (no overshoot).
    """

    @staticmethod
    def _fp8_module(device):
        from transformers.integrations import FP8Linear

        return FP8Linear(256, 256, block_size=(128, 128)).to(device)

    @require_torch_multi_gpu
    def test_multi_device_disables_deepgemm(self):
        from transformers.integrations.finegrained_fp8 import _disable_deepgemm_on_multi_device

        model = torch.nn.Module()
        model.a = self._fp8_module("cuda:0")
        model.b = self._fp8_module("cuda:1")
        _disable_deepgemm_on_multi_device(model)
        self.assertTrue(model.a._deepgemm_disabled)
        self.assertTrue(model.b._deepgemm_disabled)

    @require_torch_gpu
    def test_single_device_keeps_deepgemm(self):
        from transformers.integrations.finegrained_fp8 import _disable_deepgemm_on_multi_device

        model = torch.nn.Module()
        model.a = self._fp8_module("cuda:0")
        model.b = self._fp8_module("cuda:0")
        _disable_deepgemm_on_multi_device(model)
        self.assertFalse(model.a._deepgemm_disabled)
        self.assertFalse(model.b._deepgemm_disabled)


class FP8DequantizedSaveTest(unittest.TestCase):
    @patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None)
    def test_save_dequantized_model(self):
        """A model loaded with `dequantize=True` saves unquantized, and reloads identically"""
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(
            vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=4,
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            LlamaForCausalLM(config).save_pretrained(f"{tmp}/bf16")
            quantized = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/bf16", quantization_config=FineGrainedFP8Config(), device_map="cpu"
            )
            quantized.save_pretrained(f"{tmp}/fp8")
            model = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/fp8", quantization_config=FineGrainedFP8Config(dequantize=True), device_map="cpu"
            )
            model.save_pretrained(f"{tmp}/dequantized")
            reloaded = AutoModelForCausalLM.from_pretrained(f"{tmp}/dequantized", device_map="cpu")

        reloaded_state_dict = reloaded.state_dict()
        self.assertEqual(reloaded_state_dict.keys(), model.state_dict().keys())
        for name, param in model.state_dict().items():
            torch.testing.assert_close(reloaded_state_dict[name], param, rtol=0, atol=0)

    @patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None)
    def test_save_dequantized_model_keeps_checkpoint_names(self):
        """A model loaded with `dequantize=True` saves its weights under the names of its checkpoint"""
        from safetensors import safe_open

        from transformers import Mistral3Config, Mistral3ForConditionalGeneration

        def get_names(folder):
            with safe_open(f"{folder}/model.safetensors", "pt") as f:
                return set(f.keys())

        config = Mistral3Config(
            text_config={
                "model_type": "mistral", "vocab_size": 64, "hidden_size": 128, "intermediate_size": 256,
                "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4,
            },
            vision_config={
                "model_type": "pixtral", "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 1,
                "num_attention_heads": 4, "image_size": 28, "patch_size": 14,
            },
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            Mistral3ForConditionalGeneration(config).save_pretrained(f"{tmp}/bf16", save_original_format=False)
            quantized = Mistral3ForConditionalGeneration.from_pretrained(
                f"{tmp}/bf16", quantization_config=FineGrainedFP8Config(), device_map="cpu"
            )
            quantized.save_pretrained(f"{tmp}/fp8")
            model = Mistral3ForConditionalGeneration.from_pretrained(
                f"{tmp}/fp8", quantization_config=FineGrainedFP8Config(dequantize=True), device_map="cpu"
            )
            model.save_pretrained(f"{tmp}/dequantized")
            self.assertEqual(get_names(f"{tmp}/dequantized"), get_names(f"{tmp}/bf16"))


class FP8Ue8m0LoadingTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(torch, "float8_e8m0fnu"), "needs torch.float8_e8m0fnu")
    @patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None)
    def test_float32_scale_container_loads_as_ue8m0(self):
        # dsv4-flash-base ships power-of-two ue8m0 scales as float32 under `.scale`; they must load as e8m0
        from safetensors.torch import load_file, save_file

        from transformers import MixtralConfig, MixtralForCausalLM

        config = MixtralConfig(
            vocab_size=64, hidden_size=128, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2,
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            MixtralForCausalLM(config).save_pretrained(f"{tmp}/bf16")
            quantized = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/bf16", quantization_config=FineGrainedFP8Config(scale_fmt="ue8m0"), device_map="cpu"
            )
            expected = {k: v.float() for k, v in quantized.state_dict().items() if k.endswith("scale_inv")}
            quantized.save_pretrained(f"{tmp}/fp8")
            path = f"{tmp}/fp8/model.safetensors"
            state_dict = {
                k.replace("proj.weight_scale_inv", "proj.scale"): v.float() if k.endswith("scale_inv") else v
                for k, v in load_file(path).items()
            }
            save_file(state_dict, path, metadata={"format": "pt"})

            loaded = AutoModelForCausalLM.from_pretrained(f"{tmp}/fp8", device_map="cpu")
        scales = {k: v for k, v in loaded.state_dict().items() if k.endswith("scale_inv")}
        self.assertEqual(scales.keys(), expected.keys())
        for name, scale in scales.items():
            self.assertEqual(scale.dtype, torch.float8_e8m0fnu, name)
            torch.testing.assert_close(scale.float(), expected[name], rtol=0, atol=0)


class FP8ModulesToNotConvertTest(unittest.TestCase):
    @patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None)
    def test_checkpoint_module_names_follow_weight_renamings(self):
        # The checkpoint's `self_attn.f_a_proj` loads as `self_attn.forget_gate.f_a_proj`
        from transformers import KimiLinearConfig, KimiLinearForCausalLM
        from transformers.integrations.finegrained_fp8 import FP8Linear

        config = KimiLinearConfig(
            vocab_size=64, pad_token_id=0, bos_token_id=1, eos_token_id=2, hidden_size=64, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4, layer_types=["linear_attention"],
            mlp_layer_types=["dense"], linear_conv_kernel_dim=2, linear_head_dim=16, linear_num_heads=4,
        )  # fmt: skip
        quantization_config = FineGrainedFP8Config(
            weight_block_size=(16, 16), modules_to_not_convert=["model.layers.0.self_attn.f_a_proj"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            KimiLinearForCausalLM(config).save_pretrained(tmp)
            model = AutoModelForCausalLM.from_pretrained(
                tmp, quantization_config=quantization_config, device_map="cpu"
            )
        forget_gate = model.model.layers[0].self_attn.forget_gate
        self.assertNotIsInstance(forget_gate.f_a_proj, FP8Linear)
        self.assertIsInstance(forget_gate.f_b_proj, FP8Linear)

    @parameterized.expand([False, True])
    @patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None)
    def test_unquantized_weights_merged_on_load_take_the_requested_dtype(self, dequantize):
        # The checkpoint's bf16 `q_conv1d`, `k_conv1d` and `v_conv1d` load merged into `conv1d`
        from transformers import KimiLinearConfig, KimiLinearForCausalLM

        config = KimiLinearConfig(
            vocab_size=64, pad_token_id=0, bos_token_id=1, eos_token_id=2, hidden_size=64, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4, layer_types=["linear_attention"],
            mlp_layer_types=["dense"], linear_conv_kernel_dim=2, linear_head_dim=16, linear_num_heads=4,
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            KimiLinearForCausalLM(config).to(torch.bfloat16).save_pretrained(f"{tmp}/bf16")
            quantized = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/bf16", quantization_config=FineGrainedFP8Config(weight_block_size=(16, 16)), device_map="cpu"
            )
            quantized.save_pretrained(f"{tmp}/fp8")
            model = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/fp8",
                quantization_config=FineGrainedFP8Config(dequantize=dequantize),
                dtype=torch.float32,
                device_map="cpu",
            )
        self.assertEqual(model.model.layers[0].self_attn.conv1d.weight.dtype, torch.float32)

    @patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None)
    def test_dequantized_weights_not_named_weight_take_the_requested_dtype(self):
        # The checkpoint's bf16 `sconv.static_w` and `sconv.weight_proj` load as `sconv.static_weight` and
        # `sconv.weight_proj.weight`
        from transformers import Inkling2ForCausalLM, Inkling2TextConfig

        config = Inkling2TextConfig(
            vocab_size=64, unpadded_vocab_size=64, eos_token_id=2, hidden_size=32, intermediate_size=32,
            moe_intermediate_size=16, n_routed_experts=8, num_hidden_layers=2, layer_types=["hybrid_sliding", "hybrid"],
            num_attention_heads=2, num_key_value_heads=2, head_dim=16, swa_num_attention_heads=2,
            swa_num_key_value_heads=2, swa_head_dim=16,
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            Inkling2ForCausalLM(config).to(torch.bfloat16).save_pretrained(f"{tmp}/bf16")
            quantized = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/bf16", quantization_config=FineGrainedFP8Config(weight_block_size=(16, 16)), device_map="cpu"
            )
            quantized.save_pretrained(f"{tmp}/fp8")
            model = AutoModelForCausalLM.from_pretrained(
                f"{tmp}/fp8",
                quantization_config=FineGrainedFP8Config(dequantize=True),
                dtype=torch.float32,
                device_map="cpu",
            )
        self.assertEqual({param.dtype for param in model.parameters()}, {torch.float32})


class Fp8DequantizeTest(unittest.TestCase):
    def test_dequantize_partial_block(self):
        # Verify 576 rows with 128-block size (DeepSeek MLA kv_a_proj shape)
        block = 128
        rows, cols = 576, 256
        scale_m, scale_n = math.ceil(rows / block), math.ceil(cols / block)

        q = torch.randint(-100, 100, (rows, cols), dtype=torch.float32)
        scales = torch.rand((scale_m, scale_n), dtype=torch.float32)

        config = FineGrainedFP8Config(weight_block_size=[block, block])
        quantizer = FineGrainedFP8HfQuantizer(config)

        dequantizer = Fp8Dequantize(hf_quantizer=quantizer)
        got = dequantizer._dequantize_one(q, scales, output_dtype=torch.float32)

        expected_s = scales.repeat_interleave(block, 0).repeat_interleave(block, 1)[:rows, :cols]
        expected = q * expected_s

        torch.testing.assert_close(got, expected)

    def test_dequantize_exact_division_different_block_size(self):
        block = 128
        rows, cols = 192, 256
        scale_m, scale_n = math.ceil(rows / block), math.ceil(cols / block)

        q = torch.randint(-100, 100, (rows, cols), dtype=torch.float32)
        scales = torch.rand((scale_m, scale_n), dtype=torch.float32)

        config = FineGrainedFP8Config(weight_block_size=[block, block])
        quantizer = FineGrainedFP8HfQuantizer(config)

        dequantizer = Fp8Dequantize(hf_quantizer=quantizer)
        got = dequantizer._dequantize_one(q, scales, output_dtype=torch.float32)

        expected_s = scales.repeat_interleave(block, 0).repeat_interleave(block, 1)[:rows, :cols]
        expected = q * expected_s

        torch.testing.assert_close(got, expected)
