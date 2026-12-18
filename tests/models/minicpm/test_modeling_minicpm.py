# Copyright 2026 The OpenBMB Team and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch MiniCPM model."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoConfig, is_torch_available
from transformers.testing_utils import Expectations, require_torch, require_torch_accelerator, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import AutoTokenizer, MiniCPMConfig, MiniCPMForCausalLM, MiniCPMModel


class MiniCPMModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = MiniCPMModel

    def __init__(
        self,
        parent,
        vocab_size=99,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        **kwargs,
    ):
        super().__init__(
            parent=parent,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            **kwargs,
        )


@require_torch
class MiniCPMModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = MiniCPMModelTester
    model_split_percents = [0.5, 0.7, 0.8]

    _torch_compile_train_cls = MiniCPMForCausalLM if is_torch_available() else None

    def test_minicpm_config_loads_with_or_without_model_type(self):
        checkpoint_config = {
            "architectures": ["MiniCPMForCausalLM"],
            "auto_map": {"AutoConfig": "configuration_minicpm.MiniCPMConfig"},
            "vocab_size": 99,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "rope_scaling": {
                "rope_type": "longrope",
                "short_factor": [1.0] * 32,
                "long_factor": [1.0] * 32,
                "original_max_position_embeddings": 32768,
            },
            "scale_emb": 12,
            "scale_depth": 1.4,
            "dim_model_base": 256,
        }
        for model_type in (None, "minicpm"):
            with self.subTest(model_type=model_type), tempfile.TemporaryDirectory() as directory:
                config_dict = checkpoint_config.copy()
                if model_type is not None:
                    config_dict["model_type"] = model_type
                Path(directory, "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
                if model_type is None:
                    with self.assertRaisesRegex(ValueError, "contains custom code"):
                        AutoConfig.from_pretrained(directory, trust_remote_code=False)
                    config = MiniCPMConfig.from_pretrained(directory)
                else:
                    config = AutoConfig.from_pretrained(directory, trust_remote_code=False)

                self.assertIsInstance(config, MiniCPMConfig)
                self.assertEqual(config.model_type, "minicpm")
                self.assertEqual(config.rope_parameters["rope_type"], "longrope")
                self.assertTrue(config.tie_word_embeddings)
                self.assertIsNone(config.pad_token_id)

    @slow
    def test_bitcpm_config_without_model_type_requires_remote_code(self):
        with self.assertRaisesRegex(ValueError, "contains custom code"):
            AutoConfig.from_pretrained(
                "openbmb/BitCPM4-1B",
                revision="70d989c4972efa636e8a2211975515d188e000b0",
                trust_remote_code=False,
            )

    @slow
    def test_minicpm_embedding_config_requires_custom_pooling(self):
        with self.assertRaisesRegex(ValueError, "MiniCPM embedding checkpoints use custom pooling"):
            AutoConfig.from_pretrained(
                "openbmb/MiniCPM-Embedding-Light",
                trust_remote_code=False,
            )


@slow
@require_torch
class MiniCPMIntegrationTest(unittest.TestCase):
    model_id = "openbmb/MiniCPM4-0.5B"

    @require_torch_accelerator
    def test_minicpm4_0_5b_logits(self):
        input_ids = torch.tensor([[1, 1507, 8107, 1379, 8360, 1410]], device=torch_device)
        model = MiniCPMForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=False,
            dtype="auto",
            device_map="auto",
        )

        with torch.no_grad():
            logits = model(input_ids).logits.float()

        expected_logits = Expectations(
            {(None, None): [-5.375, 1.6328125, 5.78125, -6.5625, -6.0, 9.875, 1.4296875, -5.6875, -6.0625, -5.5625]}
        ).get_expectation()
        torch.testing.assert_close(logits[0, -1, :10].cpu(), torch.tensor(expected_logits), rtol=1e-3, atol=1e-3)

    @require_torch_accelerator
    def test_minicpm4_0_5b_generation(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        model = MiniCPMForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=False,
            dtype="auto",
            device_map="auto",
        )
        inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
        generated_ids = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        expected_text = Expectations(
            {
                (None, None): (
                    "The capital of France is Paris. Which of the following statements about Paris is true?\n"
                    "[A]. Paris is the"
                )
            }
        ).get_expectation()
        self.assertEqual(generated_text, expected_text)
