# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import random
import unittest
from unittest.mock import patch

import numpy as np
from parameterized import parameterized

from transformers import TimeH2OConfig, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ..._helpers import floats_tensor
from ...test_configuration_common import ConfigTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import TEST_EAGER_MATCHES_SDPA_INFERENCE_PARAMETERIZATION, ModelTesterMixin


if is_torch_available():
    import torch

    from transformers import TimeH2OModelForPrediction


class TimeH2OModelTester:
    def __init__(
        self,
        parent,
        patch_length: int = 8,
        context_length: int = 64,
        horizon_length: int = 16,
        num_hidden_layers: int = 2,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        num_attention_heads: int = 2,
        quantiles: list[float] = [0.1, 0.5, 0.9],
        lookahead_patches: int = 1,
        is_training: bool = True,
        batch_size: int = 3,
        sequence_length: int = 60,
    ):
        self.parent = parent
        self.patch_length = patch_length
        self.context_length = context_length
        self.horizon_length = horizon_length
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.quantiles = quantiles
        self.lookahead_patches = lookahead_patches
        self.is_training = is_training
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        # Context (rounded up to whole patches) plus the horizon, in patches.
        self.seq_length = -(-sequence_length // patch_length) + horizon_length // patch_length

    def get_config(self):
        return TimeH2OConfig(
            patch_length=self.patch_length,
            context_length=self.context_length,
            horizon_length=self.horizon_length,
            num_hidden_layers=self.num_hidden_layers,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_attention_heads=self.num_attention_heads,
            quantiles=self.quantiles,
            lookahead_patches=self.lookahead_patches,
            future_covariate_embed=bool(self.lookahead_patches),
            variable_patch_sizes=True,
        )

    def get_pipeline_config(self):
        return self.get_config()

    def prepare_config_and_inputs(self):
        steps = np.linspace(0, 20, self.sequence_length)
        past_values = torch.tensor(
            np.stack([np.sin(steps), np.cos(steps), 3 * np.sin(steps / 2) + 1]), dtype=torch.float32
        )[: self.batch_size].to(torch_device)
        return self.get_config(), past_values

    def prepare_config_and_inputs_for_common(self):
        config, past_values = self.prepare_config_and_inputs()
        return config, {"past_values": past_values}


@require_torch
class TimeH2OModelTest(ModelTesterMixin, unittest.TestCase):
    all_model_classes = (TimeH2OModelForPrediction,) if is_torch_available() else ()
    test_resize_embeddings = False
    is_encoder_decoder = False
    test_inputs_embeds = False

    def setUp(self):
        self.model_tester = TimeH2OModelTester(self)
        self.config_tester = ConfigTester(self, config_class=TimeH2OConfig, has_text_modality=False)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_create_and_run_model(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = TimeH2OModelForPrediction(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**inputs_dict)
        batch_size = inputs_dict["past_values"].shape[0]
        self.assertEqual(
            outputs.quantile_predictions.shape, (batch_size, len(config.quantiles), config.horizon_length)
        )
        self.assertEqual(outputs.mean_predictions.shape, (batch_size, config.horizon_length))
        self.assertTrue(torch.isfinite(outputs.quantile_predictions).all())
        # Quantiles are sorted.
        self.assertTrue((outputs.quantile_predictions.diff(dim=1) >= 0).all())

    def test_optional_checkpoint_fields(self):
        # `h2oai/timeh2o-v1-tiny` leaves these fields out, which means a single patch size
        config = TimeH2OConfig(
            patch_size=8, variate_attention=False, lookahead_patches=0, future_covariate_embed=False
        )
        self.assertEqual(config.patch_sizes, [8])
        self.assertEqual(config.variate_attention_every, 1)

    def test_missing_values_and_short_horizon(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = TimeH2OModelForPrediction(config).to(torch_device).eval()
        past_values = inputs_dict["past_values"].clone()
        past_values[0, :20] = float("nan")
        past_values[1, 30:35] = float("nan")
        with torch.no_grad():
            outputs = model(past_values=past_values, horizon_length=5)
        self.assertEqual(outputs.mean_predictions.shape, (past_values.shape[0], 5))
        self.assertTrue(torch.isfinite(outputs.mean_predictions).all())

    def test_group_attention_with_future_covariates(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = TimeH2OModelForPrediction(config).to(torch_device).eval()
        past_values = inputs_dict["past_values"]
        group_ids = torch.tensor([0, 0, 1], device=torch_device)
        future_covariate_mask = torch.tensor([False, True, False], device=torch_device)
        future_covariate_values = torch.full((3, config.horizon_length), float("nan"), device=torch_device)
        future_covariate_values[1] = torch.randn(config.horizon_length, device=torch_device)
        with torch.no_grad():
            grouped = model(
                past_values=past_values,
                group_ids=group_ids,
                future_covariate_mask=future_covariate_mask,
                future_covariate_values=future_covariate_values,
            ).quantile_predictions
            alone = model(past_values=past_values).quantile_predictions
        # The covariate changes the forecast of its own group only.
        self.assertFalse(torch.allclose(grouped[0], alone[0]))
        torch.testing.assert_close(grouped[2], alone[2])

    def test_invalid_inputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = TimeH2OModelForPrediction(config).to(torch_device).eval()
        with self.assertRaisesRegex(ValueError, "horizon_length must be at most"):
            model(**inputs_dict, horizon_length=config.horizon_length + 1)
        # Future values of a row that is not marked as a known covariate
        with self.assertRaisesRegex(ValueError, "must be NaN"):
            model(
                **inputs_dict,
                future_covariate_mask=torch.tensor([False, True, False], device=torch_device),
                future_covariate_values=torch.zeros(3, config.horizon_length, device=torch_device),
            )

    def test_flip_equivariance(self):
        config = self.model_tester.get_config()
        config.lookahead_patches = 0
        config.future_covariate_embed = False
        model = TimeH2OModelForPrediction(config).to(torch_device).eval()
        _, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        past_values = inputs_dict["past_values"]
        with torch.no_grad():
            forecast = model(past_values=past_values).quantile_predictions
            flipped = model(past_values=-past_values).quantile_predictions
        # Negating the input negates the forecast and mirrors the quantiles.
        torch.testing.assert_close(flipped, -forecast.flip(1), atol=1e-4, rtol=1e-4)

    def test_loss(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = TimeH2OModelForPrediction(config).to(torch_device)
        inputs = self._prepare_for_class(inputs_dict, TimeH2OModelForPrediction, return_labels=True)
        loss = model(**inputs).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_patch_ensemble(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.context_length = 256  # 32 tokens: patch sizes 4 and 8 hold a 100-step history, size 2 does not
        model = TimeH2OModelForPrediction(config).to(torch_device).eval()
        self.assertEqual(config.patch_sizes, [2, 4, 8])
        past_values = torch.randn(2, 100, device=torch_device).cumsum(-1)
        with torch.no_grad(), patch.object(model, "_forecast", wraps=model._forecast) as forecast:
            for kwargs, expected in [({}, [4, 8]), ({"patch_ensemble": False}, [8])]:
                forecast.reset_mock()
                model(past_values=past_values, **kwargs)
                self.assertEqual([call.args[-1] for call in forecast.call_args_list], expected)
        with self.assertRaises(ValueError):
            model.model(past_values=past_values, patch_length=16)

    @unittest.skip(reason="Model does not have input embeddings")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(
        reason="The model builds its own attention masks from missing values; flash attention is unsupported"
    )
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    @parameterized.expand(TEST_EAGER_MATCHES_SDPA_INFERENCE_PARAMETERIZATION)
    def test_eager_matches_sdpa_inference(
        self, name, dtype, padding_side, use_attention_mask, output_attentions, enable_kernels
    ):
        """TimeH2O builds its own attention masks from the missing values, so the generic test (which injects
        external masks) does not apply. This override checks eager vs SDPA equivalence directly."""
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        if dtype == torch.float16 and torch_device == "cpu":
            self.skipTest("float16 is not well supported on CPU")
        tolerance = {torch.float32: 1e-4, torch.bfloat16: 1e-2, torch.float16: 1e-2}[dtype]

        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model_eager = TimeH2OModelForPrediction._from_config(config, attn_implementation="eager")
        model_eager.to(dtype=dtype, device=torch_device).eval()
        model_sdpa = TimeH2OModelForPrediction._from_config(config, attn_implementation="sdpa")
        model_sdpa.load_state_dict(model_eager.state_dict())
        model_sdpa.to(dtype=dtype, device=torch_device).eval()

        with torch.no_grad():
            out_eager = model_eager(past_values=inputs_dict["past_values"], output_hidden_states=True)
            out_sdpa = model_sdpa(past_values=inputs_dict["past_values"], output_hidden_states=True)

        torch.testing.assert_close(
            out_eager.hidden_states[-1].float(), out_sdpa.hidden_states[-1].float(), atol=tolerance, rtol=tolerance
        )
        torch.testing.assert_close(
            out_eager.mean_predictions, out_sdpa.mean_predictions, atol=10 * tolerance, rtol=10 * tolerance
        )

    def test_retain_grad_hidden_states_attentions(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.output_hidden_states = True
        config.output_attentions = True
        model = TimeH2OModelForPrediction._from_config(config, attn_implementation="eager").to(torch_device)
        outputs = model(**inputs_dict)
        hidden_states = outputs.hidden_states[0]
        hidden_states.retain_grad()
        attentions = outputs.attentions[0]
        attentions.retain_grad()
        outputs.last_hidden_state.flatten()[0].backward(retain_graph=True)
        self.assertIsNotNone(hidden_states.grad)
        self.assertIsNotNone(attentions.grad)

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)
        if return_labels:
            batch_size = inputs_dict["past_values"].shape[0]
            inputs_dict["future_values"] = floats_tensor(
                [batch_size, self.model_tester.horizon_length], rng=random.Random(42)
            ).to(torch_device)
        return inputs_dict


@require_torch
@slow
class TimeH2OModelIntegrationTests(MemoryCleanupMixin, unittest.TestCase):
    # The original `h2ofm` checkpoint loads as-is; expected values come from `h2ofm`'s `TimeH2O.forecast`.

    def _forecast(self, checkpoint="h2oai/timeh2o-v1", **kwargs):
        model = TimeH2OModelForPrediction.from_pretrained(checkpoint).to(torch_device).eval()
        past_values = torch.tensor(np.sin(np.arange(200) / 10), dtype=torch.float32, device=torch_device)[None]
        with torch.no_grad():
            outputs = model(past_values=past_values, horizon_length=24, **kwargs)
        self.assertEqual(outputs.mean_predictions.shape, (1, 24))
        self.assertEqual(outputs.quantile_predictions.shape, (1, 9, 24))
        return outputs

    def test_inference(self):
        # Default: average over patch sizes 2, 4, 8 and 16, as `TimeH2O.forecast(...)`.
        outputs = self._forecast()
        # fmt: off
        expected_mean = torch.tensor(
            [0.9126, 0.9482, 0.9753, 0.9925, 0.9995, 0.9966, 0.9846, 0.9623, 0.9306, 0.8893, 0.8389, 0.7810],
            device=torch_device,
        )
        expected_q10 = torch.tensor([0.9071, 0.9433, 0.9704, 0.9872, 0.9947, 0.9914], device=torch_device)
        expected_q90 = torch.tensor([0.9173, 0.9532, 0.9808, 0.9973, 1.0051, 1.0016], device=torch_device)
        # fmt: on
        torch.testing.assert_close(outputs.mean_predictions[0, :12], expected_mean, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(outputs.quantile_predictions[0, 0, :6], expected_q10, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(outputs.quantile_predictions[0, -1, :6], expected_q90, atol=1e-4, rtol=1e-4)

    def test_inference_single_patch_length(self):
        # As `TimeH2O.forecast(..., patch_ensemble=False)`.
        outputs = self._forecast(patch_ensemble=False)
        # fmt: off
        expected_mean = torch.tensor(
            [0.9147, 0.9488, 0.9757, 0.9929, 0.9999, 0.9980, 0.9845, 0.9623, 0.9313, 0.8882, 0.8364, 0.7762],
            device=torch_device,
        )
        expected_q10 = torch.tensor([0.9087, 0.9441, 0.9716, 0.9880, 0.9963, 0.9919], device=torch_device)
        expected_q90 = torch.tensor([0.9189, 0.9539, 0.9821, 0.9971, 1.0061, 1.0018], device=torch_device)
        # fmt: on
        torch.testing.assert_close(outputs.mean_predictions[0, :12], expected_mean, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(outputs.quantile_predictions[0, 0, :6], expected_q10, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(outputs.quantile_predictions[0, -1, :6], expected_q90, atol=1e-4, rtol=1e-4)

    def test_inference_tiny(self):
        # A univariate checkpoint with a single patch size
        outputs = self._forecast("h2oai/timeh2o-v1-tiny")
        # fmt: off
        expected_mean = torch.tensor(
            [0.8974, 0.9326, 0.9682, 0.9969, 1.0039, 1.0063, 0.9993, 0.9742, 0.9263, 0.8865, 0.8390, 0.7907],
            device=torch_device,
        )
        # fmt: on
        torch.testing.assert_close(outputs.mean_predictions[0, :12], expected_mean, atol=1e-4, rtol=1e-4)
