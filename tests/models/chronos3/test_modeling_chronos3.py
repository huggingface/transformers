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

import json
import os
import unittest

import numpy as np
from parameterized import parameterized

from transformers import Chronos3Config, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ...test_configuration_common import ConfigTester
from ...test_modeling_common import TEST_EAGER_MATCHES_SDPA_INFERENCE_PARAMETERIZATION, ModelTesterMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import AutoModelForTimeSeriesPrediction, Chronos3Model, Chronos3ModelForPrediction
    from transformers.models.chronos3.convert_chronos3_original_to_hf import convert_config, convert_state_dict


class Chronos3ModelTester:
    def __init__(
        self,
        parent,
        batch_size: int = 3,
        context_length: int = 64,
        patch_size: int = 8,
        hidden_size: int = 32,
        head_dim: int = 16,
        intermediate_size: int = 64,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 2,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        use_aggregation_head: bool = True,
        aggregation_head_num_layers: int = 1,
        text_embed_dim: int = 16,
        scale_hint_distance: float = 10.0,
        num_row_tags: int = 4,
        is_training: bool = True,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.context_length = context_length
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.quantiles = quantiles
        self.use_aggregation_head = use_aggregation_head
        self.aggregation_head_num_layers = aggregation_head_num_layers
        self.text_embed_dim = text_embed_dim
        self.scale_hint_distance = scale_hint_distance
        self.num_row_tags = num_row_tags
        self.is_training = is_training
        self.seq_length = context_length // patch_size

    def get_config(self):
        return Chronos3Config(
            hidden_size=self.hidden_size,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_attention_heads,
            context_length=self.context_length,
            patch_size=self.patch_size,
            quantiles=self.quantiles,
            use_aggregation_head=self.use_aggregation_head,
            aggregation_head_num_layers=self.aggregation_head_num_layers,
            time_encoding_scale=self.context_length,
            max_position_embeddings=self.context_length,
            text_embed_dim=self.text_embed_dim,
            scale_hint_distance=self.scale_hint_distance,
            num_row_tags=self.num_row_tags,
        )

    def prepare_config_and_inputs(self):
        t = np.linspace(0, 20, self.context_length, dtype=np.float32)
        series = [
            torch.tensor(np.sin(t + i), dtype=torch.float32, device=torch_device) for i in range(self.batch_size)
        ]
        past_values = torch.stack(series)
        return self.get_config(), past_values

    def prepare_config_and_inputs_for_common(self):
        config, past_values = self.prepare_config_and_inputs()
        inputs_dict = {"past_values": past_values}
        return config, inputs_dict


@require_torch
class Chronos3ModelTest(ModelTesterMixin, UnittestCompatMixin):
    all_model_classes = (Chronos3Model, Chronos3ModelForPrediction) if is_torch_available() else ()
    test_resize_embeddings = False
    is_encoder_decoder = False
    test_inputs_embeds = False
    test_head_masking = False
    test_pruning = False
    test_torchscript = False

    def setUp(self):
        self.model_tester = Chronos3ModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Chronos3Config, has_text_modality=False)

    @unittest.skip(reason="Model does not have input embeddings")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(reason="Model does not use token_type_ids / standard text inputs")
    def test_attention_outputs(self):
        pass

    @unittest.skip(reason="Model uses custom patch sequence length instead of input_ids")
    def test_hidden_states_output(self):
        pass

    def test_training(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Chronos3ModelForPrediction(config).to(torch_device)
        model.train()
        past_values = inputs_dict["past_values"]
        batch_size = past_values.shape[0]
        num_output_patches = 2
        horizon = num_output_patches * config.patch_size
        future_values = torch.randn(batch_size, horizon, device=torch_device)
        group_ids = torch.tensor([0, 0, 1], device=torch_device)
        aggregation_mask = torch.ones(batch_size, 1, horizon, device=torch_device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        losses = []
        for _ in range(3):
            optimizer.zero_grad()
            out = model(
                past_values=past_values,
                group_ids=group_ids,
                num_output_patches=num_output_patches,
                future_values=future_values,
                aggregation_mask=aggregation_mask,
            )
            self.assertIsNotNone(out.loss)
            self.assertTrue(torch.isfinite(out.loss))
            out.loss.backward()
            optimizer.step()
            losses.append(out.loss.item())

        self.assertLess(losses[-1], losses[0], f"Expected loss to decrease during training: {losses}")

    @unittest.skip(reason="Time series model uses past_values/future_values instead of input_ids/labels")
    def test_kernels_can_run_without_crashing_training(self):
        pass

    @unittest.skip(reason="FA backend not yet supported because of forced masks")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    @parameterized.expand(TEST_EAGER_MATCHES_SDPA_INFERENCE_PARAMETERIZATION)
    @unittest.skip(reason="Covered by test_eager_matches_sdpa (mixin expects input_ids/hidden_states)")
    def test_eager_matches_sdpa_inference(self, *args):
        pass

    @unittest.skip(
        reason="Chronos-3 uses TimeRoPE with odd dim pairs zeroed for SeriesPhase and only supports default RoPE"
    )
    def test_model_rope_scaling_frequencies(self):
        pass

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_auto_model_registration(self):
        config = self.model_tester.get_config()
        model = AutoModelForTimeSeriesPrediction.from_config(config)
        self.assertIsInstance(model, Chronos3ModelForPrediction)

    def test_backbone_forward_and_capture_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Chronos3Model(config).to(torch_device).eval()
        outputs = model(**inputs_dict, num_output_patches=2, output_hidden_states=True, output_attentions=True)
        batch_size = inputs_dict["past_values"].shape[0]
        # [task_token, no_text_token, frame_token, context_patches, reg_token, future_patches]
        expected_len = 3 + config.context_length // config.patch_size + 1 + 2
        self.assertEqual(outputs.last_hidden_state.shape, (batch_size, expected_len, config.hidden_size))
        self.assertEqual(len(outputs.hidden_states), config.num_hidden_layers + 1)
        self.assertEqual(outputs.loc.shape, (batch_size, 1))
        self.assertEqual(outputs.scale.shape, (batch_size, 1))

    def test_prediction_univariate_loss_and_monotonicity(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Chronos3ModelForPrediction(config).to(torch_device)
        batch_size = inputs_dict["past_values"].shape[0]
        num_output_patches = 2
        horizon = num_output_patches * config.patch_size
        future_values = torch.randn(batch_size, horizon, device=torch_device)

        model.train()
        train_out = model(**inputs_dict, num_output_patches=num_output_patches, future_values=future_values)
        self.assertIsNotNone(train_out.loss)
        self.assertTrue(torch.isfinite(train_out.loss))
        self.assertEqual(train_out.quantile_preds.shape, (batch_size, len(config.quantiles), horizon))

        # Backprop through quantile head and encoder
        train_out.loss.backward()
        self.assertIsNotNone(model.output_patch_embedding.output_layer.weight.grad)

        model.eval()
        with torch.no_grad():
            eval_out = model(**inputs_dict, num_output_patches=num_output_patches)
        self.assertTrue((eval_out.quantile_preds.diff(dim=1) >= 0).all(), "Quantiles must be non-decreasing.")

    def test_prediction_grouped_covariates_aggregation_and_text(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Chronos3ModelForPrediction(config).to(torch_device).eval()
        past_values = inputs_dict["past_values"].clone()
        past_values[0, :5] = float("nan")
        batch_size = past_values.shape[0]
        num_output_patches = 2
        horizon = num_output_patches * config.patch_size

        group_ids = torch.tensor([0, 0, 1], device=torch_device)
        future_covariates = torch.randn(batch_size, horizon, device=torch_device)
        future_values = torch.randn(batch_size, horizon, device=torch_device)
        aggregation_mask = torch.zeros(batch_size, 2, horizon, device=torch_device)
        aggregation_mask[:, 0, : horizon // 2] = 1.0
        aggregation_mask[:, 1, :] = 1.0
        text_embeds = torch.randn(batch_size, 3, config.text_embed_dim, device=torch_device)
        text_mask = torch.tensor([[True, True, False], [True, False, False], [True, True, True]], device=torch_device)
        scale_hints = torch.tensor([[100.0], [float("nan")], [5.0]], device=torch_device)
        row_tags = torch.tensor([-1, 0, -1], dtype=torch.long, device=torch_device)

        with torch.no_grad():
            out = model(
                past_values=past_values,
                group_ids=group_ids,
                future_covariates=future_covariates,
                num_output_patches=num_output_patches,
                future_values=future_values,
                aggregation_mask=aggregation_mask,
                text_embeds=text_embeds,
                text_mask=text_mask,
                scale_hints=scale_hints,
                row_tags=row_tags,
            )
        self.assertEqual(out.quantile_preds.shape, (batch_size, len(config.quantiles), horizon))
        self.assertEqual(out.aggregate_preds.shape, (batch_size, 2, 3, len(config.quantiles)))
        self.assertIsNotNone(out.loss)
        self.assertTrue(torch.isfinite(out.loss))
        # Aggregate quantiles (sum, max, min) must be non-decreasing across quantile levels at eval time.
        self.assertTrue((out.aggregate_preds.diff(dim=-1) >= 0).all())

    def test_group_attention_cross_series_dependence(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Chronos3ModelForPrediction(config).to(torch_device).eval()
        past_values = inputs_dict["past_values"].clone()
        group_ids = torch.tensor([0, 0, 1], device=torch_device)

        with torch.no_grad():
            out_base = model(past_values=past_values, group_ids=group_ids, num_output_patches=1).quantile_preds
            perturbed = past_values.clone()
            perturbed[1] = perturbed[1] * 10.0 + 5.0
            out_perturbed = model(past_values=perturbed, group_ids=group_ids, num_output_patches=1).quantile_preds

        # Row 2 is in its own group, so perturbing row 1 must not change row 2.
        torch.testing.assert_close(out_base[2], out_perturbed[2], atol=1e-5, rtol=1e-5)
        # Row 0 shares group 0 with row 1, so its forecast should change.
        self.assertFalse(torch.allclose(out_base[0], out_perturbed[0]))

    def test_eager_matches_sdpa(self):
        config = self.model_tester.get_config()
        model_eager = Chronos3ModelForPrediction(config).to(torch_device).eval()
        model_eager.config._attn_implementation = "eager"

        model_sdpa = Chronos3ModelForPrediction(config).to(torch_device).eval()
        model_sdpa.load_state_dict(model_eager.state_dict())
        model_sdpa.config._attn_implementation = "sdpa"

        past_values = torch.randn(2, config.context_length, device=torch_device)
        group_ids = torch.tensor([0, 0], device=torch_device)
        with torch.no_grad():
            out_eager = model_eager(past_values=past_values, group_ids=group_ids, num_output_patches=2)
            out_sdpa = model_sdpa(past_values=past_values, group_ids=group_ids, num_output_patches=2)
        torch.testing.assert_close(out_eager.quantile_preds, out_sdpa.quantile_preds, atol=1e-4, rtol=1e-4)

    def test_flex_matches_eager(self):
        from transformers.utils import is_torch_flex_attn_available

        if not is_torch_flex_attn_available() or not torch.cuda.is_available():
            self.skipTest("flex_attention requires CUDA and PyTorch flex_attention support")

        config = self.model_tester.get_config()
        model_eager = Chronos3ModelForPrediction(config).to("cuda", dtype=torch.bfloat16).eval()
        model_eager.config._attn_implementation = "eager"

        model_flex = Chronos3ModelForPrediction(config).to("cuda", dtype=torch.bfloat16).eval()
        model_flex.load_state_dict(model_eager.state_dict())
        model_flex.config._attn_implementation = "flex_attention"

        past_values = torch.randn(2, config.context_length, device="cuda", dtype=torch.bfloat16)
        past_values[0, :8] = float("nan")
        group_ids = torch.tensor([0, 0], device="cuda")
        with torch.no_grad():
            out_eager = model_eager(past_values=past_values, group_ids=group_ids, num_output_patches=2)
            out_flex = model_flex(past_values=past_values, group_ids=group_ids, num_output_patches=2)
        torch.testing.assert_close(out_eager.quantile_preds, out_flex.quantile_preds, atol=1e-2, rtol=1e-2)

    def test_left_padding_invariance_with_text(self):
        config = self.model_tester.get_config()
        model = Chronos3ModelForPrediction(config).to(torch_device).eval()
        series = torch.sin(torch.linspace(0, 10, 32, device=torch_device))
        unpadded = series.unsqueeze(0)
        left_padded = torch.cat([torch.full((1, 16), float("nan"), device=torch_device), unpadded], dim=-1)
        with torch.no_grad():
            out_unpadded = model(past_values=unpadded, num_output_patches=1).quantile_preds
            out_padded = model(past_values=left_padded, num_output_patches=1).quantile_preds
        torch.testing.assert_close(out_unpadded, out_padded, atol=1e-4, rtol=1e-4)

    @slow
    def test_chronos3_tiny_integration(self):
        """Verify converted `amazon/chronos-3-tiny` produces expected median forecasts."""
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        repo_dir = snapshot_download("amazon/chronos-3-tiny", allow_patterns=["config.json", "model.safetensors"])
        with open(os.path.join(repo_dir, "config.json"), encoding="utf-8") as f:
            orig_config = json.load(f)
        orig_sd = load_file(os.path.join(repo_dir, "model.safetensors"))

        hf_config = convert_config(orig_config)
        hf_model = Chronos3ModelForPrediction(hf_config).to(torch.float32).eval()
        hf_model.load_state_dict(convert_state_dict(orig_sd), strict=True)

        grid = torch.linspace(0, 10, 128, dtype=torch.float32)
        past_values = torch.stack([torch.sin(grid), torch.cos(grid)], dim=0)
        group_ids = torch.tensor([0, 0], dtype=torch.long)
        with torch.no_grad():
            outputs = hf_model(past_values=past_values, group_ids=group_ids, num_output_patches=1)

        self.assertEqual(outputs.quantile_preds.shape, (2, 103, 16))
        expected_median_slice = torch.tensor(
            [
                [-0.56815815, -0.63679743, -0.67623055, -0.72784299, -0.76160210],
                [-0.85300541, -0.79170918, -0.74495298, -0.67140603, -0.61755997],
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(outputs.quantile_preds[:, 51, :5], expected_median_slice, atol=1e-4, rtol=1e-4)
