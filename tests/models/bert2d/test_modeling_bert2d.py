# Copyright 2027 The HuggingFace Team. All rights reserved.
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

import unittest

from transformers import Bert2DConfig, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ..._helpers import ids_tensor
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin
from ...test_pipeline_mixin import PipelineTesterMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import (
        AutoModelForMaskedLM,
        AutoModelForPreTraining,
        AutoTokenizer,
        Bert2DForMaskedLM,
        Bert2DForPreTraining,
        Bert2DModel,
    )


class Bert2DModelTester(ModelTesterConfigMixin):
    defaults = {}
    small_config_overrides = {
        "batch_size": 3,
        "seq_length": 7,
        "is_training": True,
        "vocab_size": 99,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "intermediate_size": 37,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)

    def get_config(self):
        return Bert2DConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_attention_heads=self.num_attention_heads,
            num_hidden_layers=self.num_hidden_layers,
            intermediate_size=self.intermediate_size,
            max_word_position_embeddings=32,
        )

    def prepare_config_and_inputs_for_common(self):
        shape = [self.batch_size, self.seq_length]
        return self.get_config(), {
            "input_ids": ids_tensor(shape, self.vocab_size),
            "attention_mask": torch.ones(shape, device=torch_device, dtype=torch.long),
            "word_ids": ids_tensor(shape, self.seq_length),
            "subword_ids": ids_tensor(shape, 4),
        }


@require_torch
class Bert2DModelTest(ModelTesterMixin, PipelineTesterMixin, UnittestCompatMixin):
    model_tester_class = Bert2DModelTester
    all_model_classes = (Bert2DModel, Bert2DForMaskedLM, Bert2DForPreTraining) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": Bert2DModel, "fill-mask": Bert2DForMaskedLM} if is_torch_available() else {}
    )

    def setUp(self):
        self.model_tester = Bert2DModelTester(self)

    def test_config(self):
        ConfigTester(self, config_class=Bert2DConfig, hidden_size=32).run_common_tests()

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)
        if return_labels and model_class is Bert2DForPreTraining:
            inputs["labels"] = torch.zeros_like(inputs["input_ids"])
            inputs["next_sentence_label"] = torch.zeros_like(inputs["input_ids"][:, 0])
        return inputs

    def test_position_tables(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = Bert2DModel(config).to(torch_device).eval()
        embeddings = model.embeddings
        token_types = torch.ones_like(inputs["input_ids"])
        expected = embeddings.word_embeddings(inputs["input_ids"]) + embeddings.token_type_embeddings(token_types)
        expected = (
            expected
            + embeddings.whole_word_embeddings(inputs["word_ids"])
            + embeddings.subword_embeddings(inputs["subword_ids"])
        )
        output = model(**inputs, token_type_ids=token_types, output_hidden_states=True)
        torch.testing.assert_close(output.hidden_states[0], embeddings.LayerNorm(expected))

    def test_left_padding_fallback(self):
        model = Bert2DModel(self.model_tester.get_config()).to(torch_device).eval()
        ids = torch.tensor([[0, 0, 3, 4], [1, 2, 3, 4]], device=torch_device)
        words = torch.tensor([[0, 0, 0, 1], [0, 1, 2, 3]], device=torch_device)
        mask = ids.ne(0)
        expected = model(ids, attention_mask=mask, word_ids=words, subword_ids=torch.zeros_like(ids))
        torch.testing.assert_close(model(ids, attention_mask=mask).last_hidden_state, expected.last_hidden_state)

    def test_pretraining_loss(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = Bert2DForPreTraining(config).to(torch_device)
        targets = inputs["input_ids"]
        relations = torch.zeros_like(targets[:, 0])
        output = model(**inputs, labels=targets, next_sentence_label=relations)
        loss = torch.nn.functional.cross_entropy(output.prediction_logits.transpose(1, 2), targets)
        loss += torch.nn.functional.cross_entropy(output.seq_relationship_logits, relations)
        torch.testing.assert_close(output.loss, loss)


@require_torch
class Bert2DIntegrationTest(unittest.TestCase):
    @slow
    def test_load_full_pretraining_checkpoint(self):
        model, info = AutoModelForPreTraining.from_pretrained(
            "yigitbekir/Bert2D-cased-Turkish-128K-WWM-NSW2", trust_remote_code=False, output_loading_info=True
        )
        assert isinstance(model, Bert2DForPreTraining)
        assert not info["missing_keys"]
        assert not info["unexpected_keys"]
        assert not info["mismatched_keys"]
        assert model.get_input_embeddings().weight is model.get_output_embeddings().weight

    @slow
    def test_turkish_masked_lm(self):
        checkpoint = "yigitbekir/Bert2D-cased-Turkish-128K-WWM-NSW2"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
        model = AutoModelForMaskedLM.from_pretrained(checkpoint, trust_remote_code=False).to(torch_device).eval()
        inputs = tokenizer("Çocuklarımızdan [MASK] bekliyoruz.", return_tensors="pt").to(torch_device)
        assert inputs["word_ids"].tolist() == [[0, 1, 1, 2, 3, 4, 5]]
        assert inputs["subword_ids"].tolist() == [[0, 0, 1, 0, 0, 0, 0]]
        with torch.no_grad():
            logits = model(**inputs).logits[0, 3]
        expected = torch.tensor([-4.9284, 4.2876, -6.6834, -6.6188, -3.2307], device=torch_device)
        torch.testing.assert_close(logits[:5], expected, atol=1e-3, rtol=1e-3)
        assert logits.argmax().item() == 2915
