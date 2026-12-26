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
"""Testing suite for the PyTorch HyenaDNA model."""

import unittest

from transformers import AutoTokenizer, HyenaDNAConfig, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ..._helpers import ids_tensor
from ...generation.test_utils import GenerationTesterMixin
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import HyenaDNAForCausalLM, HyenaDNAForSequenceClassification, HyenaDNAModel


class HyenaDNAModelTester(ModelTesterConfigMixin):
    small_config_overrides = {
        "batch_size": 13,
        "seq_length": 7,
        "is_training": True,
        "use_labels": True,
        "vocab_size": 99,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 37,
        "max_position_embeddings": 64,
        "filter_order": 16,
        "filter_emb_dim": 5,
        "filter_num_inner_layers": 2,
        "num_labels": 3,
        "pad_token_id": 0,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)

    def get_config(self):
        return HyenaDNAConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            intermediate_size=self.intermediate_size,
            max_position_embeddings=self.max_position_embeddings,
            filter_order=self.filter_order,
            filter_emb_dim=self.filter_emb_dim,
            filter_num_inner_layers=self.filter_num_inner_layers,
            num_labels=self.num_labels,
            pad_token_id=self.pad_token_id,
        )

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        sequence_labels = ids_tensor([self.batch_size], self.num_labels) if self.use_labels else None
        token_labels = ids_tensor([self.batch_size, self.seq_length], self.vocab_size) if self.use_labels else None
        return self.get_config(), input_ids, sequence_labels, token_labels

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, _, _ = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids}

    def create_and_check_model(self, config, input_ids, *args):
        model = HyenaDNAModel(config).to(torch_device).eval()
        with torch.no_grad():
            result = model(input_ids, output_hidden_states=True)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))
        self.parent.assertEqual(len(result.hidden_states), config.num_hidden_layers + 1)

    def create_and_check_causal_lm(self, config, input_ids, sequence_labels, token_labels):
        model = HyenaDNAForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            result = model(input_ids, labels=token_labels)
        # The vocabulary is padded to a multiple of `pad_vocab_size_multiple`
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.seq_length, config.vocab_size))
        self.parent.assertEqual(config.vocab_size % config.pad_vocab_size_multiple, 0)
        self.parent.assertEqual(result.loss.shape, ())

    def create_and_check_causality(self, config, input_ids, *args):
        # The short and long convolutions are causal: changing a token must not change earlier outputs
        model = HyenaDNAModel(config).to(torch_device).eval()
        changed_ids = input_ids.clone()
        changed_ids[:, -1] = (changed_ids[:, -1] + 1) % self.vocab_size
        with torch.no_grad():
            original = model(input_ids).last_hidden_state
            changed = model(changed_ids).last_hidden_state
        torch.testing.assert_close(original[:, :-1], changed[:, :-1])
        self.parent.assertFalse(torch.allclose(original[:, -1], changed[:, -1]))

    def create_and_check_sequence_classification(self, config, input_ids, sequence_labels, *args):
        model = HyenaDNAForSequenceClassification(config).to(torch_device).eval()
        with torch.no_grad():
            result = model(input_ids, labels=sequence_labels)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.num_labels))


@require_torch
class HyenaDNAModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    model_tester_class = HyenaDNAModelTester
    all_model_classes = (
        (HyenaDNAModel, HyenaDNAForCausalLM, HyenaDNAForSequenceClassification) if is_torch_available() else ()
    )
    pipeline_model_mapping = (
        {
            "feature-extraction": HyenaDNAModel,
            "text-classification": HyenaDNAForSequenceClassification,
            "zero-shot": HyenaDNAForSequenceClassification,
        }
        if is_torch_available()
        else {}
    )
    has_attentions = False

    def setUp(self):
        self.model_tester = HyenaDNAModelTester(self)
        self.config_tester = ConfigTester(
            self, config_class=HyenaDNAConfig, common_properties=["hidden_size", "num_hidden_layers"]
        )

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_reverse_loading_mapping(self):
        # The released checkpoints nest the base model under `hyena.backbone.`, a prefix only models with a head have
        super().test_reverse_loading_mapping(skip_base_model=True)

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_causal_lm(self):
        self.model_tester.create_and_check_causal_lm(*self.model_tester.prepare_config_and_inputs())

    def test_causality(self):
        self.model_tester.create_and_check_causality(*self.model_tester.prepare_config_and_inputs())

    def test_sequence_classification(self):
        self.model_tester.create_and_check_sequence_classification(*self.model_tester.prepare_config_and_inputs())

    def test_sequence_longer_than_filters_raises(self):
        config, input_ids, _, _ = self.model_tester.prepare_config_and_inputs()
        model = HyenaDNAModel(config).to(torch_device).eval()
        too_long = ids_tensor([1, config.max_position_embeddings + 1], self.model_tester.vocab_size)
        with self.assertRaises(ValueError):
            model(too_long)

    def test_original_config_names(self):
        # The released checkpoints' configs use the names of the original code
        config = HyenaDNAConfig(d_model=64, d_inner=256, n_layer=3, max_seq_len=1026, emb_dim=5, num_inner_mlps=2)
        self.assertEqual(
            (config.hidden_size, config.intermediate_size, config.num_hidden_layers, config.max_position_embeddings),
            (64, 256, 3, 1026),
        )


@slow
@require_torch
class HyenaDNAIntegrationTest(unittest.TestCase):
    checkpoint = "LongSafari/hyenadna-tiny-1k-seqlen-hf"

    def test_tiny_logits(self):
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = HyenaDNAForCausalLM.from_pretrained(self.checkpoint).to(torch_device).eval()
        inputs = tokenizer(["ACTGACTGACTGNNACGTTGCA", "GATTACAGATTACA"], padding=True, return_tensors="pt")
        self.assertEqual(inputs["input_ids"][1, :9].tolist(), [4] * 8 + [9])

        with torch.no_grad():
            logits = model(**inputs.to(torch_device)).logits

        # Computed with the original HyenaDNA code on the Hub, with transformers 4.46.1
        expected_logits = torch.tensor(
            [
                [
                    [1.0855, 1.0050, -0.4059, 1.2776, -13.8800],
                    [0.9009, 0.6637, 1.0603, 0.8450, -13.8107],
                    [0.0173, 0.2886, -0.1378, 0.1195, -2.0954],
                ],
                [
                    [2.9605, 0.1078, -1.2126, -0.0320, -14.4006],
                    [0.7576, 0.7327, 1.2754, 1.1134, -15.4318],
                    [-0.0219, 0.0826, 1.0589, 0.1675, -5.9268],
                ],
            ]
        )
        torch.testing.assert_close(logits[:, -3:, 7:12].cpu(), expected_logits, rtol=1e-4, atol=1e-4)
