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

import gc
import tempfile
import unittest

from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    GemmaQuantizationConfig,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.testing_utils import (
    backend_empty_cache,
    require_accelerate,
    require_torch_accelerator,
    slow,
    torch_device,
)
from transformers.utils import is_torch_available


if is_torch_available():
    import torch


# Fill in once the released hub repo is published.
MODEL_ID = ""


class GemmaQuantizationConfigTest(unittest.TestCase):
    def test_to_dict_round_trip(self):
        cfg = GemmaQuantizationConfig(num_bits=8, quantize_embeddings=True)
        d = cfg.to_dict()
        for key, value in d.items():
            self.assertEqual(getattr(cfg, key), value)
        self.assertEqual(d["quant_method"], "gemma")


class ReplaceWithQuantLayersTest(unittest.TestCase):
    def test_replaces_linear_and_embedding(self):
        from transformers.integrations.gemma_quant import (
            QuantizedEmbedding,
            QuantizedLinear,
            replace_with_quant_layers,
        )

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(8, 4, bias=False)
                self.emb = torch.nn.Embedding(16, 8)

        model = Model()
        cfg = GemmaQuantizationConfig(quantize_embeddings=True)
        replace_with_quant_layers(model, quantization_config=cfg)
        self.assertIsInstance(model.lin, QuantizedLinear)
        self.assertIsInstance(model.emb, QuantizedEmbedding)

    def test_router_projection_kept_in_full_precision(self):
        from transformers.integrations.gemma_quant import (
            QuantizedLinear,
            replace_with_quant_layers,
        )

        class Router(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 4, bias=False)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(8, 8, bias=False)
                self.router = Router()

        model = Model()
        cfg = GemmaQuantizationConfig(num_bits=4)
        replace_with_quant_layers(model, quantization_config=cfg)

        # Standard linear should be quantized
        self.assertIsInstance(model.q_proj, QuantizedLinear)
        # Router projection must remain unquantized nn.Linear in full precision
        self.assertIsInstance(model.router.proj, torch.nn.Linear)
        self.assertNotIsInstance(model.router.proj, QuantizedLinear)

    def test_router_projection_kept_via_keep_in_fp32_modules(self):
        from transformers.integrations.gemma_quant import (
            QuantizedLinear,
            replace_with_quant_layers,
        )

        class Router(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 4, bias=False)

        class Model(torch.nn.Module):
            _keep_in_fp32_modules = ["router.proj"]

            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(8, 8, bias=False)
                self.router = Router()

        model = Model()
        cfg = GemmaQuantizationConfig(num_bits=4)
        replace_with_quant_layers(model, quantization_config=cfg)

        self.assertIsInstance(model.q_proj, QuantizedLinear)
        self.assertIsInstance(model.router.proj, torch.nn.Linear)

    def test_modules_to_not_convert_with_router_string(self):
        from transformers.integrations.gemma_quant import (
            QuantizedLinear,
            replace_with_quant_layers,
        )

        class Router(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 4, bias=False)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(8, 8, bias=False)
                self.router = Router()

        model = Model()
        cfg = GemmaQuantizationConfig(num_bits=4, modules_to_not_convert=["router"])
        replace_with_quant_layers(model, quantization_config=cfg, modules_to_not_convert=cfg.modules_to_not_convert)

        self.assertIsInstance(model.q_proj, QuantizedLinear)
        self.assertIsInstance(model.router.proj, torch.nn.Linear)

    def test_gemma4_pretrained_model_defines_keep_in_fp32_modules(self):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4PreTrainedModel

        self.assertIsNotNone(Gemma4PreTrainedModel._keep_in_fp32_modules)
        self.assertIn("router.proj", Gemma4PreTrainedModel._keep_in_fp32_modules)


class GemmaQuantizerLoadingTest(unittest.TestCase):
    def test_from_pretrained_multi_scale_embedding_scale(self):
        from transformers.integrations.gemma_quant import (
            QuantizedEmbedding,
            replace_with_quant_layers,
        )

        class TinyConfig(PretrainedConfig):
            model_type = "tiny_gemma_quant"

            def __init__(self, vocab_size=16, hidden_size=8, **kwargs):
                super().__init__(**kwargs)
                self.vocab_size = vocab_size
                self.hidden_size = hidden_size

        class TinyModel(PreTrainedModel):
            config_class = TinyConfig

            def __init__(self, config):
                super().__init__(config)
                self.emb = torch.nn.Embedding(config.vocab_size, config.hidden_size)
                self.lin = torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)
                self.post_init()

        quant_config = GemmaQuantizationConfig(num_bits=8, quantize_embeddings=True, modules_to_not_convert=[])
        config = TinyConfig(vocab_size=16, hidden_size=8)
        config.quantization_config = quant_config

        model = TinyModel(config)
        replace_with_quant_layers(model, quantization_config=quant_config)

        # Populate quantized embedding with block-wise multi-scale embedding_scale of shape (vocab_size, 2)
        expected_quant = torch.randint(-8, 8, (16, 8), dtype=torch.int8)
        expected_scale = torch.linspace(0.1, 3.2, 16 * 2, dtype=torch.float32).reshape(16, 2)
        model.emb.embedding_quantized = torch.nn.Parameter(expected_quant, requires_grad=False)
        model.emb.embedding_scale = torch.nn.Parameter(expected_scale, requires_grad=False)
        expected_dequant = model.emb.weight.clone()

        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)
            reloaded = TinyModel.from_pretrained(tmp_dir, ignore_mismatched_sizes=False)

        self.assertIsInstance(reloaded.emb, QuantizedEmbedding)
        self.assertEqual(reloaded.emb.embedding_scale.shape, (16, 2))
        self.assertTrue(torch.equal(reloaded.emb.embedding_scale, expected_scale))
        self.assertTrue(torch.equal(reloaded.emb.embedding_quantized, expected_quant))
        self.assertTrue(torch.allclose(reloaded.emb.weight, expected_dequant))


@slow
@require_torch_accelerator
@require_accelerate
@unittest.skipUnless(MODEL_ID, "MODEL_ID is empty — fill in once the released hub repo is published.")
class GemmaQuantInferenceTest(unittest.TestCase):
    """End-to-end smoke test against a freshly-converted local checkpoint."""

    @classmethod
    def setUpClass(cls):
        cls.processor = AutoProcessor.from_pretrained(MODEL_ID)
        cls.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=torch_device)
        cls.model.eval()

    @classmethod
    def tearDownClass(cls):
        del cls.model
        gc.collect()
        backend_empty_cache(torch_device)
        gc.collect()

    def test_quantized_linears_installed(self):
        from transformers.integrations.gemma_quant import QuantizedLinear

        q_proj = self.model.get_submodule("model.language_model.layers.0.self_attn.q_proj")
        self.assertIsInstance(q_proj, QuantizedLinear)

    def test_greedy_generation_capital_of_france(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "What is the capital of France?"}]}]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=16, do_sample=False, num_beams=1)
        text = self.processor.tokenizer.decode(gen[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        self.assertIn("Paris", text)
