# Copyright 2026 The HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoConfig, Chronos2Config, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device


if is_torch_available():
    import torch

    from transformers import AutoModel, AutoModelForTimeSeriesPrediction, Chronos2Model


@require_torch
class Chronos2ModelTest(unittest.TestCase):
    all_model_classes = (Chronos2Model,) if is_torch_available() else ()

    def setUp(self):
        torch.manual_seed(42)
        self.config = Chronos2Config(
            d_model=16,
            d_kv=8,
            d_ff=32,
            num_layers=2,
            num_heads=2,
            initializer_factor=0.5,
            dropout_rate=0.0,
            context_length=12,
            input_patch_size=4,
            input_patch_stride=4,
            output_patch_size=4,
            quantiles=[0.1, 0.5, 0.9],
            max_output_patches=3,
            use_reg_token=True,
            use_arcsinh=True,
        )
        self.context = torch.arange(30, device=torch_device, dtype=torch.float32).reshape(3, 10)

    def make_model(self):
        return Chronos2Model(self.config).to(torch_device).eval()

    def test_univariate_forecasting(self):
        self.config.use_reg_token = False
        model = self.make_model()
        with torch.no_grad():
            batched = model(self.context, num_output_patches=2).quantile_preds
            separate = model(self.context[:1], num_output_patches=2, return_dict=False)[0]
        self.assertEqual(batched.shape, (3, 3, 8))
        self.assertTrue(batched.isfinite().all())
        torch.testing.assert_close(batched[:1], separate)

    def test_multivariate_and_covariate_forecasting(self):
        model = self.make_model()
        groups = torch.tensor([0, 0, 1], device=torch_device)
        covariates = self.context.new_full((3, 5), torch.nan)
        changed_context = self.context.clone()
        changed_context[1] = changed_context[1].flip(0)
        with torch.no_grad():
            baseline = model(self.context, group_ids=groups, num_output_patches=2).quantile_preds
            past_only = model(changed_context, group_ids=groups, num_output_patches=2).quantile_preds
            covariates[1] = torch.arange(18.0, 23.0, device=torch_device)
            known_future = model(self.context, group_ids=groups, future_covariates=covariates, num_output_patches=2)
        self.assertFalse(torch.allclose(baseline[0], past_only[0]))
        self.assertFalse(torch.allclose(baseline[0], known_future.quantile_preds[0]))
        torch.testing.assert_close(baseline[2], past_only[2])
        torch.testing.assert_close(baseline[2], known_future.quantile_preds[2])

    def test_padding_truncation_and_explicit_masks(self):
        model = self.make_model()
        history = self.context.clone()
        history[0] = torch.nan
        history[1, :5] = torch.nan
        covariates = history.new_full((3, 3), torch.nan)
        covariates[1, 0] = 22.0
        with torch.no_grad():
            inferred = model(history, future_covariates=covariates).quantile_preds
            masked = model(
                history.nan_to_num(nan=123.0),
                context_mask=~history.isnan(),
                future_covariates=covariates.nan_to_num(nan=100.0),
                future_covariates_mask=~covariates.isnan(),
            ).quantile_preds
            longer = torch.cat((history.new_zeros(3, 3), history), dim=-1)
            truncated = model(longer, future_covariates=covariates).quantile_preds
            tail = model(longer[:, -self.config.context_length :], future_covariates=covariates).quantile_preds
        self.assertTrue(inferred.isfinite().all())
        torch.testing.assert_close(inferred, masked)
        torch.testing.assert_close(truncated, tail)

    def test_patching_and_embedding(self):
        model = self.make_model()
        context = self.context.new_tensor([[torch.nan, 2, 4, 6, 8, 10]])
        future_covariates = self.context.new_tensor([[12, torch.nan, 14, 16, 18]])
        embedding_inputs = []

        def capture_patches(_module, args):
            embedding_inputs.append(args[0])

        hook = model.input_patch_embedding.register_forward_pre_hook(capture_patches)
        try:
            with torch.no_grad():
                model(context, future_covariates=future_covariates, num_output_patches=2)
        finally:
            hook.remove()

        # The five observed history values have mean 6 and variance 8.
        # The same statistics scale both history and future covariates.
        history_values = (context.new_tensor([[0, 0, 0, -4], [-2, 0, 2, 4]]) / 8**0.5).arcsinh()
        future_values = (context.new_tensor([[6, 0, 8, 10], [12, 0, 0, 0]]) / 8**0.5).arcsinh()
        history_times = context.new_tensor([[-8, -7, -6, -5], [-4, -3, -2, -1]]) / 12
        future_times = context.new_tensor([[0, 1, 2, 3], [4, 5, 6, 7]]) / 12
        history_mask = context.new_tensor([[0, 0, 0, 1], [1, 1, 1, 1]])
        future_mask = context.new_tensor([[1, 0, 1, 1], [1, 0, 0, 0]])

        self.assertEqual(len(embedding_inputs), 2)
        torch.testing.assert_close(
            embedding_inputs[0], torch.cat((history_times, history_values, history_mask), dim=-1)[None]
        )
        torch.testing.assert_close(
            embedding_inputs[1], torch.cat((future_times, future_values, future_mask), dim=-1)[None]
        )

    def test_quantile_loss_masks_targets_and_backpropagates(self):
        model = self.make_model().train()
        target = self.context[:, :3] + 10
        target[0, 1] = torch.nan
        covariates = torch.full_like(target, torch.nan)
        covariates[1, 0] = 22.0
        output = model(self.context, future_covariates=covariates, future_target=target)
        changed_target = target.clone()
        changed_target[0, 1] = 999.0
        changed_target[1, 0] = 999.0
        masked = model(
            self.context,
            future_covariates=covariates,
            future_target=changed_target,
            future_target_mask=~target.isnan(),
        )
        torch.testing.assert_close(output.loss, masked.loss)
        self.assertGreater(output.loss.item(), 0.0)
        output.loss.backward()
        gradient = model.output_patch_embedding.output_layer.weight.grad
        self.assertTrue(gradient.isfinite().all())
        self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_attention_masks_and_sdpa_parity(self):
        model = self.make_model()
        model.set_attn_implementation("sdpa")
        groups = torch.tensor([1, 1, 2], device=torch_device)
        context = self.context.clone()
        context[0, :2] = torch.nan  # The entire left-padded first patch is missing.
        with torch.no_grad():
            sdpa = model(context, group_ids=groups)
            eager = model(context, group_ids=groups, output_attentions=True)
        torch.testing.assert_close(sdpa.quantile_preds, eager.quantile_preds, atol=1e-5, rtol=1e-5)
        self.assertIsNone(sdpa.enc_time_self_attn_weights)
        self.assertEqual(len(eager.enc_time_self_attn_weights), self.config.num_layers)
        self.assertEqual(len(eager.enc_group_self_attn_weights), self.config.num_layers)
        time_weights = eager.enc_time_self_attn_weights[0]
        group_weights = eager.enc_group_self_attn_weights[0]
        self.assertEqual(time_weights.shape, (3, 2, 5, 5))
        self.assertEqual(group_weights.shape, (5, 2, 3, 3))
        self.assertEqual(time_weights[0, :, :, 0].count_nonzero().item(), 0)
        self.assertEqual(group_weights[:, :, :2, 2].count_nonzero().item(), 0)

    def test_config_and_auto_model_round_trip(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            config_path = Path(directory) / "config.json"
            native = AutoConfig.from_pretrained(directory)
            self.assertIsInstance(native, Chronos2Config)
            self.assertEqual(native.quantiles, self.config.quantiles)
            loaded = AutoModel.from_pretrained(directory).to(torch_device)
            with torch.no_grad():
                torch.testing.assert_close(loaded(self.context).quantile_preds, model(self.context).quantile_preds)

            legacy = json.loads(config_path.read_text(encoding="utf-8"))
            fields = ("context_length", "input_patch_size", "input_patch_stride", "output_patch_size", "quantiles")
            legacy["chronos_config"] = {name: getattr(self.config, name) for name in fields}
            for name in fields:
                legacy.pop(name, None)
            legacy["model_type"] = "t5"
            config_path.write_text(json.dumps(legacy), encoding="utf-8")
            restored = AutoModelForTimeSeriesPrediction.from_pretrained(directory).to(torch_device)
            self.assertIsInstance(restored, Chronos2Model)
            with torch.no_grad():
                torch.testing.assert_close(restored(self.context).quantile_preds, model(self.context).quantile_preds)

    def test_invalid_inputs(self):
        model = self.make_model()
        for inputs, message in (
            ({"num_output_patches": 0}, "num_output_patches"),
            ({"num_output_patches": 4}, "num_output_patches"),
            ({"future_covariates": self.context}, "future_covariates must have shape"),
            ({"future_target_mask": self.context}, "future_target_mask requires"),
            ({"group_ids": self.context}, "group_ids must have shape"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                model(self.context, **inputs)

    def test_full_context_and_forecast_horizon(self):
        self.config.context_length = self.config.time_encoding_scale = 8192
        self.config.input_patch_size = self.config.input_patch_stride = self.config.output_patch_size = 16
        self.config.max_output_patches = 64
        model = self.make_model()
        context = torch.arange(8192, device=torch_device, dtype=torch.float32)[None]
        with torch.no_grad():
            output = model(context, num_output_patches=64)
        self.assertEqual(output.quantile_preds.shape, (1, 3, 1024))
        self.assertTrue(output.quantile_preds.isfinite().all())


@require_torch
class Chronos2IntegrationTest(unittest.TestCase):
    @slow
    def test_amazon_checkpoint(self):
        model, loading_info = AutoModelForTimeSeriesPrediction.from_pretrained(
            "amazon/chronos-2", revision="29ec3766d36d6f73f0696f85560a422f50e8498c", output_loading_info=True
        )
        self.assertIsInstance(model, Chronos2Model)
        self.assertFalse(loading_info["missing_keys"])
        self.assertFalse(loading_info["unexpected_keys"])
        model.to(torch_device)
        median = model.config.quantiles.index(0.5)
        context = torch.arange(128, dtype=torch.float32, device=torch_device)[None, :]
        with torch.no_grad():
            forecasts = model(context, num_output_patches=2).quantile_preds
        self.assertEqual(forecasts.shape, (1, 21, 32))
        self.assertTrue(forecasts.isfinite().all())

        # Reference outputs from Amazon's Chronos-2 implementation using the same checkpoint.
        expected = context.new_tensor([128.67261, 129.50832, 130.31358, 130.90955, 131.91898])
        torch.testing.assert_close(forecasts[0, median, :5], expected, atol=2e-3, rtol=1e-5)

        # Build inputs on CPU to keep the reference fixture identical across accelerators.
        time = torch.arange(129, dtype=torch.float32)
        context = torch.stack((time + 5 * time.sin(), time.sin(), time.cos()))
        context[0, :7] = torch.nan
        future = torch.arange(129, 160, dtype=torch.float32)
        unknown = torch.full_like(future, torch.nan)
        covariates = torch.stack((unknown, future.sin(), unknown))
        with torch.no_grad():
            forecasts = model(
                context.to(torch_device),
                group_ids=torch.tensor([0, 0, 1], device=torch_device),
                future_covariates=covariates.to(torch_device),
                num_output_patches=2,
            ).quantile_preds
        self.assertEqual(forecasts.shape, (3, 21, 32))
        expected = forecasts.new_tensor([128.22560, 124.77274, 127.22099, 132.51855, 137.98470])
        torch.testing.assert_close(forecasts[0, median, :5], expected, atol=2e-3, rtol=1e-5)
