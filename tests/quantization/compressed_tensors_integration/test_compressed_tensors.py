import gc
import os
import tempfile
import unittest
from concurrent.futures import Future

from transformers import AutoModelForCausalLM, AutoTokenizer, CompressedTensorsConfig
from transformers.testing_utils import (
    backend_empty_cache,
    require_compressed_tensors,
    require_cuda_capability_at_least,
    require_torch,
    require_torch_accelerator,
    torch_device,
)
from transformers.utils import is_torch_available


if is_torch_available():
    import torch


@require_compressed_tensors
@require_torch
class CompressedTensorsTest(unittest.TestCase):
    tinyllama_w4a16 = "nm-testing/TinyLlama-1.1B-Chat-v1.0-W4A16-G128-compressed"
    tinyllama_int8 = "nm-testing/TinyLlama-1.1B-Chat-v1.0-W8A8-Dynamic-Per-Token-compressed"
    tinyllama_fp8 = "nm-testing/TinyLlama-1.1B-Chat-v1.0-FP8-Dynamic-compressed"
    tinyllama_fp8_static = "nm-testing/TinyLlama-1.1B-Chat-v1.0-FP8-e2e"
    tinyllama_w8a16 = "nm-testing/TinyLlama-1.1B-Chat-v1.0-W8A16-G128-compressed"
    llama3_fp8_frozen = "RedHatAI/Llama-3.2-1B-Instruct-FP8"
    qwen3_kv_cache_only = "inference-optimization/TinyQwen3-KV-Cache-Only"

    prompt = "The capital of France is Paris, the capital of Germany is Berlin"

    @property
    def optimized(self):
        """The optimized inference path is opt-in; without it the regular compressed-tensors route is used."""
        return CompressedTensorsConfig(use_optimized_inference=True)

    def tearDown(self):
        gc.collect()
        backend_empty_cache(torch_device)
        gc.collect()

    def test_config_args(self):
        with self.assertRaises(ValueError):
            # passing quant scheme directly is not allowed
            CompressedTensorsConfig(config_groups={"weights": {"num_bits": 8}})
        CompressedTensorsConfig(
            config_groups={"FP8": ["Linear"]},
            ignore=["lm_head"],
            quantization_status="frozen",
        )

    def test_config_to_from_dict(self):
        config = CompressedTensorsConfig(config_groups={"FP8": ["Linear"]})
        config_dict = config.to_dict()
        config_from_dict = CompressedTensorsConfig.from_dict(config_dict)

        from compressed_tensors import QuantizationConfig

        self.assertIsInstance(config_from_dict.quantization_config, QuantizationConfig)

    def test_moe_expert_decompression(self):
        from compressed_tensors.compressors.pack_quantized import pack_to_int32

        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer

        for model_type in ("qwen2_moe", "lfm2_moe"):
            for symmetric in (True, False):
                for async_loading in (True, False):
                    with self.subTest(model_type=model_type, symmetric=symmetric, async_loading=async_loading):
                        scheme = "W4A16" if symmetric else "W4A16_ASYM"
                        config = CompressedTensorsConfig(
                            config_groups={scheme: ["Linear"]},
                            format="pack-quantized",
                            quantization_status="compressed",
                        )
                        quantizer = CompressedTensorsHfQuantizer(config)
                        quantizer.validate_environment()
                        model = torch.nn.Module()
                        block = torch.nn.Module()
                        block.experts = torch.nn.Module()
                        block.experts.gate_up_proj = torch.nn.Parameter(torch.empty(2, 16, 256, dtype=torch.bfloat16))
                        block.experts.down_proj = torch.nn.Parameter(torch.empty(2, 8, 256, dtype=torch.bfloat16))
                        model.add_module("mlp" if model_type == "qwen2_moe" else "feed_forward", block)
                        conversions = get_checkpoint_conversion_mapping(model_type)
                        updated = quantizer.update_weight_conversions(conversions, model)
                        for original, converter in zip(conversions, updated):
                            projections = []
                            for projection_index, source in enumerate(original.source_patterns):
                                experts = []
                                for expert_index in range(2):
                                    quantized = (torch.arange(8 * 256).reshape(8, 256) % 16 - 8).to(torch.int8)
                                    scale = torch.full((8, 2), 0.5, dtype=torch.bfloat16)
                                    # Distinct zero points catch reuse across experts, projections, and groups.
                                    zero_point = torch.zeros((8, 2), dtype=torch.int8)
                                    if not symmetric:
                                        zero_point[:, 0] = expert_index + projection_index + 1
                                        zero_point[:, 1] = -expert_index - projection_index - 1
                                    experts.append(
                                        (quantized.to(scale.dtype) - zero_point.repeat_interleave(128, dim=1))
                                        * scale.repeat_interleave(128, dim=1)
                                    )
                                    tensors = {
                                        "packed": pack_to_int32(quantized, 4),
                                        "scale": scale,
                                        "shape": torch.tensor(quantized.shape),
                                    }
                                    if not symmetric:
                                        tensors["zero_point"] = pack_to_int32(zero_point, 4, packed_dim=0)
                                    for suffix, tensor in tensors.items():
                                        key = source.replace("*", str(expert_index)) + "_" + suffix
                                        target, pattern = converter.rename_source_key(key)
                                        self.assertIsNotNone(pattern, key)
                                        if async_loading:
                                            value = Future()
                                            value.set_result(tensor)
                                        else:

                                            def value(tensor=tensor):
                                                return tensor

                                        converter.add_tensor(target, key, pattern, value)
                                projections.append(torch.stack(experts))
                            target = original.target_patterns[0]
                            actual = converter.convert(target, model=model)[target]
                            expected = torch.cat(projections, dim=1)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_tinyllama_w4a16(self):
        # Non-FP8 schemes have no kernels and are dequantized at load time.
        self._test_quantized_model(self.tinyllama_w4a16, 20.0, expect_quantized=False)

    def test_tinyllama_int8(self):
        self._test_quantized_model(self.tinyllama_int8, 30.0, expect_quantized=False)

    @require_torch_accelerator
    @require_cuda_capability_at_least(8, 9)
    def test_tinyllama_fp8(self):
        self._test_quantized_model(self.tinyllama_fp8, 20.0, quantization_config=self.optimized)

    def test_tinyllama_w8a16(self):
        self._test_quantized_model(self.tinyllama_w8a16, 20.0, expect_quantized=False)

    def test_frozen_fp8_dequantized_on_load(self):
        quantization_config = CompressedTensorsConfig(dequantize=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.llama3_fp8_frozen,
            device_map=torch_device,
            torch_dtype=torch.float32,
            quantization_config=quantization_config,
        )
        weight = model.model.layers[0].self_attn.q_proj.weight
        # Dequantized max is small (~0.68); raw fp8 max would be 448.0
        self.assertLess(weight.abs().max().item(), 5.0)

        tokenizer = AutoTokenizer.from_pretrained(self.llama3_fp8_frozen)
        inputs = tokenizer(self.prompt, return_tensors="pt").to(torch_device)
        output_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        self.assertGreater(output_ids.shape[1], inputs["input_ids"].shape[1])

    def _test_quantized_model(
        self,
        model_name: str,
        expected_perplexity: float,
        expect_quantized: bool = True,
        quantization_config=None,
    ):
        # load model. NB: `quantization_config=None` cannot be passed through, it is not the same as
        # not passing it at all -- `from_pretrained` then tries to merge it with the checkpoint's own
        kwargs = {} if quantization_config is None else {"quantization_config": quantization_config}
        quantized_model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        device = quantized_model.device

        if expect_quantized:
            # check config
            self.assertIsNotNone(
                quantized_model.config.quantization_config,
                "quantization_config should not be None",
            )
            # check scales
            self.assertTrue(
                any(
                    key
                    for key, tensor in quantized_model.state_dict().items()
                    if "scale" in key and not torch.all(tensor == 1.0)
                ),
                "quantized model should load a non-trivial scale into the state dict",
            )

        # compute outputs with loss
        inputs = tokenizer(self.prompt, return_tensors="pt").to(device)
        labels = inputs["input_ids"]
        with torch.no_grad():
            outputs = quantized_model(**inputs, labels=labels)

        # check perplexity
        perplexity = torch.exp(outputs.loss)
        self.assertLessEqual(perplexity, expected_perplexity)

    @require_torch_accelerator
    @require_cuda_capability_at_least(8, 9)
    def test_tinyllama_fp8_uses_fp8_kernel(self):
        """With `use_optimized_inference=True`, an FP8 model uses CompressedTensorsFP8Linear on GPU/XPU."""
        from transformers.integrations.compressed_tensors import CompressedTensorsFP8Linear

        model = AutoModelForCausalLM.from_pretrained(
            self.tinyllama_fp8, device_map="auto", quantization_config=self.optimized
        )

        fp8_count = sum(1 for m in model.modules() if isinstance(m, CompressedTensorsFP8Linear))
        self.assertGreater(fp8_count, 0, "FP8 model should use CompressedTensorsFP8Linear on GPU/XPU")

        # Verify weights are in FP8 dtype and the scale was reshaped into the row-wise
        # kernel layout at load time (see `ConvertFP8LinearScale`).
        for module in model.modules():
            if isinstance(module, CompressedTensorsFP8Linear):
                self.assertEqual(module.weight.dtype, torch.float8_e4m3fn)
                self.assertEqual(module.weight_scale.shape, (1, module.out_features))
                self.assertEqual(module.weight_scale.dtype, torch.float32)
                self.assertTrue(module.weight_scale.is_contiguous())
                break

    def test_tinyllama_fp8_dequantize(self):
        """With `dequantize=True` the weights are dequantized at load time."""
        from transformers.integrations.compressed_tensors import CompressedTensorsFP8Linear

        quantization_config = CompressedTensorsConfig(dequantize=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.tinyllama_fp8, device_map="auto", quantization_config=quantization_config
        )

        fp8_count = sum(1 for m in model.modules() if isinstance(m, CompressedTensorsFP8Linear))
        self.assertEqual(fp8_count, 0, "dequantize=True should NOT use CompressedTensorsFP8Linear")
        self.assertEqual(model.model.layers[0].self_attn.q_proj.weight.dtype, model.dtype)

        # Model should still generate sensible outputs after dequantization.
        tokenizer = AutoTokenizer.from_pretrained(self.tinyllama_fp8)
        inputs = tokenizer(self.prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        self.assertLessEqual(torch.exp(outputs.loss), 20.0)

    @require_torch_accelerator
    @require_cuda_capability_at_least(8, 9)
    def test_tinyllama_fp8_save_reload(self):
        """An FP8 model should still work after saving and reloading."""
        model = AutoModelForCausalLM.from_pretrained(
            self.tinyllama_fp8, device_map="auto", quantization_config=self.optimized
        )
        tokenizer = AutoTokenizer.from_pretrained(self.tinyllama_fp8)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)
            del model
            gc.collect()
            backend_empty_cache(torch_device)

            # Saving must restore the compressed-tensors checkpoint layout (`RevertFP8LinearScale`
            # reverses the load-time reshape), so the checkpoint stays loadable by other
            # compressed-tensors consumers (llm-compressor, vLLM).
            from safetensors import safe_open

            with safe_open(os.path.join(tmp_dir, "model.safetensors"), framework="pt") as f:
                scale = f.get_tensor("model.layers.0.self_attn.q_proj.weight_scale")
                weight = f.get_tensor("model.layers.0.self_attn.q_proj.weight")
            self.assertEqual(scale.shape, (weight.shape[0], 1))

            reloaded = AutoModelForCausalLM.from_pretrained(
                tmp_dir, device_map="auto", quantization_config=self.optimized
            )
            inputs = tokenizer(self.prompt, return_tensors="pt").to(reloaded.device)
            with torch.no_grad():
                outputs = reloaded(**inputs, labels=inputs["input_ids"])
            self.assertLessEqual(torch.exp(outputs.loss), 20.0)

    @require_torch_accelerator
    @require_cuda_capability_at_least(8, 9)
    def test_tinyllama_fp8_per_tensor_save_reload(self):
        """Per-tensor (static) FP8: the single weight scale is expanded to (1, out_features)
        at load time and collapsed back to a single element on save."""
        from transformers.integrations.compressed_tensors import CompressedTensorsFP8Linear

        model = AutoModelForCausalLM.from_pretrained(
            self.tinyllama_fp8_static, device_map="auto", quantization_config=self.optimized
        )
        module = next(m for m in model.modules() if isinstance(m, CompressedTensorsFP8Linear))
        self.assertEqual(module.weight_scale.shape, (1, module.out_features))

        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)
            del model
            gc.collect()
            backend_empty_cache(torch_device)

            from safetensors import safe_open

            with safe_open(os.path.join(tmp_dir, "model.safetensors"), framework="pt") as f:
                scale = f.get_tensor("model.layers.0.self_attn.q_proj.weight_scale")
            self.assertEqual(scale.numel(), 1)

            reloaded = AutoModelForCausalLM.from_pretrained(
                tmp_dir, device_map="auto", quantization_config=self.optimized
            )
            tokenizer = AutoTokenizer.from_pretrained(self.tinyllama_fp8_static)
            inputs = tokenizer(self.prompt, return_tensors="pt").to(reloaded.device)
            with torch.no_grad():
                outputs = reloaded(**inputs, labels=inputs["input_ids"])
            self.assertLessEqual(torch.exp(outputs.loss), 20.0)

    def test_use_optimized_inference_is_opt_in(self):
        """Without `use_optimized_inference=True`, an FP8 checkpoint takes the regular compressed-tensors
        route: no kernels, and with `dequantize=False` the weights are left compressed until the
        first forward pass decompresses them."""
        from transformers.integrations.compressed_tensors import CompressedTensorsFP8Linear

        model = AutoModelForCausalLM.from_pretrained(self.tinyllama_fp8, device_map=torch_device)
        module = model.model.layers[0].self_attn.q_proj

        self.assertNotIsInstance(module, CompressedTensorsFP8Linear)
        self.assertEqual(module.weight.dtype, torch.float8_e4m3fn, "weights must not be decompressed at load time")

        tokenizer = AutoTokenizer.from_pretrained(self.tinyllama_fp8)
        inputs = tokenizer(self.prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        # compressed-tensors decompressed the model on that first forward pass
        self.assertEqual(module.weight.dtype, model.dtype)
        self.assertLessEqual(torch.exp(outputs.loss), 20.0)

    def test_non_fp8_model_unaffected(self):
        """Verify non-FP8 models (e.g. INT8) do not use the FP8 kernel path."""
        from transformers.integrations.compressed_tensors import CompressedTensorsFP8Linear

        int8_model = "nm-testing/tinyllama-w8a8-compressed"
        model = AutoModelForCausalLM.from_pretrained(int8_model, device_map="auto")
        fp8_count = sum(1 for m in model.modules() if isinstance(m, CompressedTensorsFP8Linear))
        self.assertEqual(fp8_count, 0, "INT8 model should NOT use CompressedTensorsFP8Linear")

    def test_kv_cache_only_model(self):
        """A checkpoint quantizing only the KV cache (no weight quantization groups) should load
        and run: every attention module carries its `k_scale`/`v_scale`, and the dense weights
        are unaffected."""
        from transformers.integrations.compressed_tensors import CompressedTensorsFP8Linear

        model = AutoModelForCausalLM.from_pretrained(self.qwen3_kv_cache_only, device_map=torch_device)

        fp8_count = sum(1 for m in model.modules() if isinstance(m, CompressedTensorsFP8Linear))
        self.assertEqual(fp8_count, 0, "KV-cache-only model should NOT use CompressedTensorsFP8Linear")

        for layer in model.model.layers:
            self.assertTrue(hasattr(layer.self_attn, "k_scale"), "attention module should carry k_scale")
            self.assertTrue(hasattr(layer.self_attn, "v_scale"), "attention module should carry v_scale")
            self.assertEqual(layer.self_attn.k_scale.numel(), 1)
            self.assertEqual(layer.self_attn.v_scale.numel(), 1)
        # weights stay dense
        self.assertEqual(model.model.layers[0].self_attn.q_proj.weight.dtype, model.dtype)

        tokenizer = AutoTokenizer.from_pretrained(self.qwen3_kv_cache_only)
        inputs = tokenizer(self.prompt, return_tensors="pt").to(model.device)
        labels = inputs["input_ids"]
        with torch.no_grad():
            outputs = model(**inputs, labels=labels)
        # smoke model: perplexity only needs to stay in the same ballpark as the dense model (~1255)
        self.assertLessEqual(torch.exp(outputs.loss), 5000.0)

    def test_ignore_in_checkpoint_layout_is_renamed(self):
        """VLM checkpoints saved before the v5 renames (e.g. RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic)
        list the vision tower in `ignore` under the checkpoint's names (`vision_tower.*`). They must still match the
        model's renamed modules (`model.vision_tower.*`), or the vision tower is built quantized."""
        from safetensors.torch import save_file

        from transformers import Mistral3Config, Mistral3ForConditionalGeneration, MistralConfig, PixtralVisionConfig

        config = Mistral3Config(
            text_config=MistralConfig(
                vocab_size=99,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                tie_word_embeddings=False,
            ),
            vision_config=PixtralVisionConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                image_size=32,
                patch_size=16,
                head_dim=16,
            ),
        )
        reference = Mistral3ForConditionalGeneration(config).to(torch.bfloat16)
        to_checkpoint = {
            "model.language_model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
            "model.vision_tower.": "vision_tower.",
            "model.multi_modal_projector.": "multi_modal_projector.",
        }

        def checkpoint_name(name):
            prefix = next(p for p in to_checkpoint if name.startswith(p))
            return to_checkpoint[prefix] + name.removeprefix(prefix)

        state_dict = {checkpoint_name(k): v.clone() for k, v in reference.state_dict().items()}
        ignore = []
        for name, module in reference.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if name.startswith("model.language_model."):
                scale = module.weight.abs().amax(dim=1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
                state_dict[checkpoint_name(name) + ".weight"] = (module.weight / scale).to(torch.float8_e4m3fn)
                state_dict[checkpoint_name(name) + ".weight_scale"] = scale
            else:
                ignore.append(checkpoint_name(name + ".").removesuffix("."))
        fp8 = {"num_bits": 8, "type": "float", "symmetric": True}
        config.quantization_config = {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {**fp8, "strategy": "channel", "dynamic": False},
                    "input_activations": {**fp8, "strategy": "token", "dynamic": True},
                }
            },
            "ignore": ignore,
        }

        with tempfile.TemporaryDirectory() as tmp:
            config.save_pretrained(tmp)
            save_file({k: v.contiguous() for k, v in state_dict.items()}, os.path.join(tmp, "model.safetensors"))
            model = Mistral3ForConditionalGeneration.from_pretrained(tmp, dtype=torch.bfloat16)

        for name, module in reference.named_modules():
            if isinstance(module, torch.nn.Linear) and not name.startswith("model.language_model."):
                loaded = model.get_submodule(name)
                self.assertIsNone(getattr(loaded, "quantization_scheme", None), name)
                torch.testing.assert_close(loaded.weight, module.weight, rtol=0, atol=0, msg=name)
        self.assertIsNotNone(model.model.language_model.layers[0].self_attn.q_proj.quantization_scheme)
