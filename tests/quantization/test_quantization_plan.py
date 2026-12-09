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
import tempfile
import unittest
from unittest.mock import patch

from huggingface_hub import hf_hub_download

from transformers import (
    AutoConfig,
    BitsAndBytesConfig,
    DeepseekV4Config,
    DeepseekV4ForCausalLM,
    FineGrainedFP8Config,
    LlamaConfig,
    LlamaForCausalLM,
    Mistral4ForCausalLM,
    NVFP4Config,
)
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.integrations.finegrained_fp8 import FP8Linear
from transformers.quantizers.auto import (
    AutoHfQuantizer,
    MixQuantizationQuantizer,
    get_hf_quantizer,
)
from transformers.quantizers.base import HfQuantizer
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
from transformers.testing_utils import require_kernels, require_torch, require_torch_gpu, slow
from transformers.utils import is_torch_available


if is_torch_available():
    import torch


# A tiny Mistral4 saved pre-quantized like Mistral-Large-4's NVFP4 release: fp8 attention, nvfp4 shared linears.
# `dense_reference.pt` holds the bf16 weights it was quantized from.
REPO = "hf-internal-testing/tiny-random-Mistral4-fp8-nvfp4"

TINY_DEEPSEEK = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "vocab_size": 128,
    "n_routed_experts": 4,
    "moe_intermediate_size": 32,
}


@require_torch
class QuantizationPlanTest(unittest.TestCase):
    def dense_reference(self):
        return torch.load(hf_hub_download(REPO, "dense_reference.pt"))  # TODO: should be a safetensor?

    def check_logits(self, model):
        config = AutoConfig.from_pretrained(REPO)
        del config.quantization_config
        dense = Mistral4ForCausalLM(config).to("cuda", torch.bfloat16).eval()
        dense.load_state_dict(self.dense_reference())
        # One token: the sm120 NVFP4 GEMM fails for more rows, its decode GEMV works
        input_ids = torch.randint(0, config.vocab_size, (1, 1), generator=torch.Generator().manual_seed(0)).cuda()
        with torch.no_grad():
            expected, logits = dense(input_ids).logits.float(), model(input_ids).logits.float()
        self.assertLess(((logits - expected).norm() / expected.norm()).item(), 0.2)

    def test_custom_tests(self):
        from transformers import AutoModelForCausalLM

        AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2.5-230M-GGUF", gguf_file="LFM2.5-230M-Q4_K_M.gguf")

    def test_dequantized(self):
        # Every pattern of the checkpoint's plan, without restating its recipe
        model = Mistral4ForCausalLM.from_pretrained(
            REPO, dtype=torch.bfloat16, quantization_config={"dequantize": True}
        )
        # Each weight dequantized from its own format: fp8 ~2.6%, nvfp4 ~9.5% away from the bf16 it came from
        for name, weight in self.dense_reference().items():
            loaded = model.state_dict()[name]
            self.assertEqual(loaded.dtype, torch.bfloat16, name)
            self.assertLess(((loaded.float() - weight.float()).norm() / weight.float().norm()).item(), 0.12, name)
        # Every pattern dequantized: the plan leaves the model, which saves and reloads plain unquantized
        self.assertFalse(model.is_quantized)
        self.assertFalse(hasattr(model.config, "quantization_config"))
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            reloaded = Mistral4ForCausalLM.from_pretrained(tmp, dtype=torch.bfloat16)
        self.assertFalse(hasattr(reloaded.config, "quantization_config"))
        for name, weight in model.state_dict().items():
            torch.testing.assert_close(reloaded.state_dict()[name], weight, msg=name)

    def test_rejects_mixing_formats_swapping_their_modules_themselves(self):
        # bitsandbytes swaps every linear itself: mixed in a plan, it would take the other format's layers
        bnb = AutoHfQuantizer.from_config(BitsAndBytesConfig(load_in_8bit=True))
        fp8 = AutoHfQuantizer.from_config(FineGrainedFP8Config(), pre_quantized=True)
        with self.assertRaisesRegex(ValueError, "can't be mixed"):
            MixQuantizationQuantizer({"*.mlp.*": bnb, "*": fp8})
        MixQuantizationQuantizer({"*": bnb})  # alone, it swaps its own modules as before

    def test_loading_attributes_keep_the_saved_config_class(self):
        # A saved FP8 plan takes `FineGrainedFP8Config(dequantize=True)`'s loading attributes, not another format's
        saved = {"*.mlp.*": {"quant_method": "fp8", "weight_block_size": [128, 128]}, "*": None}
        plan = AutoHfQuantizer.from_plan(saved, FineGrainedFP8Config(dequantize=True), pre_quantized=True)
        self.assertTrue(plan.quantizers["*.mlp.*"].quantization_config.dequantize)
        with self.assertRaisesRegex(ValueError, "quantized with FineGrainedFP8Config but you are passing a"):
            AutoHfQuantizer.from_plan(saved, BitsAndBytesConfig(load_in_8bit=True), pre_quantized=True)

    def test_postprocess_drops_dequantized_patterns(self):
        plan = MixQuantizationQuantizer(
            {
                "*.self_attn.*": AutoHfQuantizer.from_config(
                    FineGrainedFP8Config(dequantize=True), pre_quantized=True
                ),
                "*.mlp.*": AutoHfQuantizer.from_config(NVFP4Config(), pre_quantized=True),
            }
        )
        model = LlamaForCausalLM(
            LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1, vocab_size=128)
        )
        plan.map_module_to_quantizer(model)
        plan.postprocess_model(model)
        self.assertIsNone(
            model.config.quantization_config.plan["*.self_attn.*"]
        )  # stays, so no broader pattern claims it
        self.assertIsNotNone(model.config.quantization_config.plan["*.mlp.*"])
        self.assertIsNone(plan.get_quantizer("model.layers.0.self_attn.q_proj.weight"))
        self.assertFalse(plan.is_serializable())  # NVFP4 can't be saved

    def test_skip_list_folds_into_the_plan(self):
        # An exact name, a prefix and a suffix: `gate` skips the router, not `gate_proj`
        skips = ["model.layers.1.self_attn.q_proj", "model.layers.0.mlp", "gate"]
        plan = AutoHfQuantizer.from_plan({"*": FineGrainedFP8Config(modules_to_not_convert=skips)}, None, True)
        with torch.device("meta"):
            model = LlamaForCausalLM(
                LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, vocab_size=128)
            )
            model.model.layers[1].mlp.gate = torch.nn.Linear(64, 4, bias=False)
        plan.preprocess_model(model)
        skipped = ["model.layers.1.self_attn.q_proj", "model.layers.1.mlp.gate"]
        skipped += [f"model.layers.0.mlp.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) or hasattr(module, "source_cls"):
                expected = "Linear" if name in skipped else "FP8Linear"
                self.assertEqual(type(module).__name__, expected, name)
        self.assertEqual(type(model.model.layers[1].mlp.gate_proj).__name__, "FP8Linear")
        # A single-method plan returns the quantizer directly — no plan wrapper
        self.assertTrue(isinstance(plan, HfQuantizer))
        self.assertIsNone(getattr(plan, "quantizers", None))

    def test_param_needs_quantization_asks_the_param_quantizer(self):
        # The loading's shape check asks the plan: it must answer as the param's quantizer, or the quantized weights
        # of bitsandbytes, whose shape differs from the module's, are reported mismatched
        plan = AutoHfQuantizer.from_plan({"*.mlp.*": FineGrainedFP8Config(), "*": None}, None, pre_quantized=False)
        with torch.device("meta"):
            model = LlamaForCausalLM(
                LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1, vocab_size=128)
            )
        plan.preprocess_model(model)
        self.assertTrue(plan.param_needs_quantization(model, "model.layers.0.mlp.up_proj.weight"))
        self.assertFalse(plan.param_needs_quantization(model, "model.layers.0.self_attn.q_proj.weight"))

    def test_plan_patterns_are_module_boundaries(self):
        # `experts` must not name `shared_experts`, and a `.` in a pattern is a module boundary, not any char
        plan = AutoHfQuantizer.from_plan(
            {
                "experts": FineGrainedFP8Config(scale_fmt="ue8m0"),
                "layers.1": FineGrainedFP8Config(weight_block_size=[32, 32]),
                "*": FineGrainedFP8Config(scale_fmt="float"),
            },
            None,
            pre_quantized=False,
        )
        with torch.device("meta"):
            model = DeepseekV4ForCausalLM(DeepseekV4Config(**TINY_DEEPSEEK))
        plan.map_module_to_quantizer(model)
        experts, layer_1, fallback = plan.quantizers["experts"], plan.quantizers["layers.1"], plan.quantizers["*"]
        self.assertIs(plan.get_quantizer("model.layers.0.mlp.experts"), experts)
        self.assertIs(plan.get_quantizer("model.layers.0.mlp.shared_experts"), fallback)
        self.assertIs(plan.get_quantizer("model.layers.1.mlp.up_proj"), layer_1)
        self.assertIsNot(plan.get_quantizer("model.layersa1"), layer_1)  # `.` is not any-char
        self.assertIsNot(plan.get_quantizer("model.layers.11.mlp.up_proj"), layer_1)

    @patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *args, **kwargs: None)
    def test_only_a_dequantizing_layer_folds_its_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = LlamaConfig(
                vocab_size=64,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=4,
            )
            tiny = LlamaForCausalLM(config)
            tiny.save_pretrained(f"{tmp}/bf16")

            # First load: layer 0 down_proj untouched (None), everything else fp8
            model = LlamaForCausalLM.from_pretrained(
                f"{tmp}/bf16",
                quantization_config={
                    "layers.0.mlp.down_proj": None,
                    "*": FineGrainedFP8Config(),
                },
            )
            self.assertIsInstance(model.hf_quantizer, MixQuantizationQuantizer)
            # Layer 0 down_proj is plain Linear, no scale_inv
            layer0 = model.model.layers[0].mlp.down_proj
            self.assertIs(type(layer0), torch.nn.Linear)
            self.assertFalse(any("scale_inv" in n for n, _ in layer0.named_parameters()))

            # Save: layer 0 is bf16, rest is fp8
            model.save_pretrained(f"{tmp}/mixed")

            # Second load: both layers fp8, layer 1 with a different block size
            model2 = LlamaForCausalLM.from_pretrained(
                f"{tmp}/mixed",
                ignore_mismatched_sizes=True,
                quantization_config={
                    "layers.0.mlp.down_proj": FineGrainedFP8Config(),
                    "layers.1.mlp.down_proj": FineGrainedFP8Config(weight_block_size=(32, 32)),
                    "*": FineGrainedFP8Config(),
                },
            )
            self.assertIs(type(model2.model.layers[0].mlp.down_proj), FP8Linear)
            self.assertIs(type(model2.model.layers[1].mlp.down_proj), FP8Linear)
            # Different block sizes produce different scale shapes
            self.assertNotEqual(
                model2.model.layers[0].mlp.down_proj.weight_scale_inv.shape,
                model2.model.layers[1].mlp.down_proj.weight_scale_inv.shape,
            )

    def test_mixed_plan_config_has_a_quant_method(self):
        # vLLM/SGLang, `trainer_utils` and `save_pretrained`'s "not serializable" error all read
        # `quantization_config.quant_method`: a plan used to hand them a bare dict
        plan = AutoHfQuantizer.from_plan(
            {"*.mlp.*": FineGrainedFP8Config(), "*": NVFP4Config()}, None, pre_quantized=True
        )
        config = plan.quantization_config
        self.assertEqual(config.quant_method, "mix")
        self.assertEqual(list(config.plan), ["*.mlp.*", "*"])
        self.assertEqual(config.to_dict()["quant_method"], "mix")
        self.assertEqual(list(config.to_dict()["plan"]), ["*.mlp.*", "*"])
        self.assertFalse(plan.is_serializable())  # nvfp4, so the error message is what names the method

    def test_a_pattern_that_names_no_module_is_reported(self):
        # Plans are written against a checkpoint's module names: one that names nothing here is a typo, and the
        # modules it was meant for silently keep `*` otherwise
        plan = AutoHfQuantizer.from_plan(
            {"layers.99.mlp.experts": FineGrainedFP8Config(), "*": NVFP4Config()}, None, pre_quantized=True
        )
        with torch.device("meta"):
            model = DeepseekV4ForCausalLM(DeepseekV4Config(**TINY_DEEPSEEK))
        plan.map_module_to_quantizer(model, get_model_conversion_mapping(model))
        for name, _ in model.named_parameters():  # what the load does: resolve every key
            plan.get_quantizer(name)
        with self.assertLogs("transformers.quantizers.auto", level="WARNING") as logs:
            plan.postprocess_model(model)
        self.assertTrue(any("layers.99.mlp.experts" in line for line in logs.output), logs.output)

    def test_modelopt_single_algo_survives_preprocess(self):
        # `preprocess_model` runs before the weights, so without the model's converters: it must not crash, and must
        # not rename (or wipe) the plan either — the loader renames it, see `map_module_to_quantizer`
        config = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1, vocab_size=128)
        config.quantization_config = {"quant_method": "modelopt", "quant_algo": "FP8"}
        with patch.object(MixQuantizationQuantizer, "validate_environment"):
            plan = get_hf_quantizer(config, None, None, True, {})[0]
        with torch.device("meta"):
            model = LlamaForCausalLM(config)
        plan.preprocess_model(model)
        self.assertIn("*", plan.quantizers)
        self.assertTrue(plan.checkpoint_names)  # still the checkpoint's names, the loader renames them

    def plan_from_config(self, quantization_config):
        config = DeepseekV4Config(**TINY_DEEPSEEK, quantization_config=dict(quantization_config))
        with patch.object(MixQuantizationQuantizer, "validate_environment"):
            return get_hf_quantizer(config, None, None, True, {})[:2]

    def test_quantization_plan_parsing(self):
        # ModelOpt MIXED_PRECISION with FP8 and NVFP4 layers; exact checkpoint names beat the "*" fallback
        saved = {
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "layers.0.ffn.experts": {"quant_algo": "NVFP4", "group_size": 16},
                "layers.1.attention.wq": {"quant_algo": "FP8_PB_WO"},
            },
            "ignore": ["*.attn.*", "*.ffn.shared_experts.*", "head", "mtp.*"],
        }
        hf_quantizer, config = self.plan_from_config(saved)
        # Three distinct configs: NVFP4 for the experts, the per-layer FP8_PB_WO, and the file's fp8 fallback
        self.assertEqual(len(hf_quantizer.all_quantizers), 3)
        # The saved plan names the checkpoint's modules (`ffn`), ours (`mlp`) come from the conversion mapping
        self.assertIn("layers.0.ffn.experts", hf_quantizer.quantizers)
        self.assertIn("*", hf_quantizer.quantizers)
        nvfp4, fp8 = hf_quantizer.quantizers["layers.0.ffn.experts"], hf_quantizer.quantizers["*"]
        self.assertIsNot(nvfp4, fp8)
        with torch.device("meta"):
            model = DeepseekV4ForCausalLM(DeepseekV4Config(**TINY_DEEPSEEK))
        hf_quantizer.map_module_to_quantizer(model, get_model_conversion_mapping(model))
        self.assertIn("layers.0.mlp.experts", hf_quantizer.quantizers)
        examples = [
            ("model.layers.0.mlp.experts.gate_up_proj", nvfp4),
            ("model.layers.1.mlp.experts.down_proj", fp8),
            ("model.layers.1.self_attn.q_proj.weight", fp8),
        ]
        for name, expected in examples:
            self.assertIs(hf_quantizer.get_quantizer(name), expected, name)
        # The base quantizer covers everything ModelOpt left out, its `ignore` included
        self.assertNotIn("head", hf_quantizer.quantization_config.plan)

    def test_modelopt_single_algo_and_weight_only(self):
        saved = {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16, "ignore": ["lm_head"]}
        plan = self.plan_from_config(saved)[0].quantization_config.plan
        self.assertEqual(list(plan), ["lm_head", "*"])
        self.assertIsNone(plan["lm_head"])
        self.assertEqual(repr(plan["*"]), repr(NVFP4Config()))

        saved = {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "kv_cache_quant_algo": "FP8"}
        with self.assertLogs("transformers.quantizers.schema_readers", level="WARNING") as logs:
            config = self.plan_from_config(saved)[0].quantization_config
        self.assertEqual(repr(config), repr(NVFP4Config(weight_only=True)))
        self.assertTrue(any("kv_cache_quant_algo=FP8" in line for line in logs.output))

    @slow
    @require_torch_gpu
    @require_kernels
    def test_quantized(self):
        if torch.cuda.get_device_capability()[0] < 10:
            self.skipTest("NVFP4 needs a Blackwell GPU")
        plan = {
            "*.self_attn.*_proj*": FineGrainedFP8Config(weight_block_size=(32, 32)),
            "*.mlp.experts.*": FineGrainedFP8Config(weight_block_size=(128, 128)),
            "*.mlp.shared_experts.*": NVFP4Config(),
        }
        model = Mistral4ForCausalLM.from_pretrained(
            REPO, dtype=torch.bfloat16, device_map="cuda", quantization_config=plan
        )
        layer = model.model.layers[0]
        self.assertEqual(type(layer.self_attn.q_b_proj).__name__, "FP8Linear")
        self.assertEqual(type(layer.mlp.experts).__name__, "FP8Experts")
        self.assertEqual(type(layer.mlp.shared_experts.gate_proj).__name__, "NVFP4Linear")
        self.assertEqual(type(model.lm_head), torch.nn.Linear)
        self.check_logits(model)

    @slow
    @require_torch_gpu
    @require_kernels
    def test_fp8_quantized_nvfp4_dequantized(self):
        plan = {
            "*.self_attn.*_proj*": FineGrainedFP8Config(weight_block_size=(32, 32)),
            "*.mlp.experts.*": FineGrainedFP8Config(weight_block_size=(128, 128)),
            "*.mlp.shared_experts.*": NVFP4Config(dequantize=True),
        }
        model = Mistral4ForCausalLM.from_pretrained(
            REPO, dtype=torch.bfloat16, device_map="cuda", quantization_config=plan
        )
        layer = model.model.layers[0]
        self.assertEqual(type(layer.mlp.experts).__name__, "FP8Experts")
        self.assertEqual(type(layer.mlp.shared_experts.gate_proj), torch.nn.Linear)
        self.check_logits(model)
