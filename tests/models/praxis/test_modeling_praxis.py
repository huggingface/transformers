# Copyright 2026 Runway and The HuggingFace Inc. team. All rights reserved.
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

from transformers import PraxisConfig, is_torch_available
from transformers.testing_utils import require_torch, require_torch_large_accelerator, slow, torch_device

from ..._helpers import floats_tensor
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin


if is_torch_available():
    import torch

    from transformers import PraxisForConditionalGeneration, PraxisModel


class PraxisModelTester:
    def __init__(self, parent):
        self.parent = parent
        self.batch_size = 2
        self.is_training = True
        self.seq_length = 4 + 8 + 3 + (4 + 2) * 8  # Registers, anchor, text, noised and clean frames.
        self.hidden_size = 32
        self.num_hidden_layers = 2
        self.num_attention_heads = 2

    def get_config(self):
        video = {
            "hidden_size": self.hidden_size,
            "intermediate_size": 32,
            "moe_intermediate_size": 8,
            "num_hidden_layers": self.num_hidden_layers,
            "first_k_dense_replace": 1,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "latent_channels": 4,
            "timestep_embedding_size": 8,
            "text_hidden_size": 12,
        }
        return PraxisConfig(
            encoder_config=dict(video, tap_layers=[0, 1]),
            decoder_config=video,
            action_expert_config={
                "hidden_size": self.hidden_size,
                "intermediate_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "action_size": 6,
                "proprio_size": 3,
                "num_future_tokens": 2,
                "encoder_hidden_size": self.hidden_size,
            },
            latents_per_chunk=2,
        )

    def prepare_config_and_inputs_for_common(self):
        batch = self.batch_size
        return self.get_config(), {
            "text_embeds": floats_tensor([batch, 3, 12]),
            "anchor_latents": floats_tensor([batch, 4, 1, 4, 8]),
            "noised_latents": floats_tensor([batch, 4, 4, 4, 8]),
            "clean_latents": floats_tensor([batch, 4, 2, 4, 8]),
            "timesteps": floats_tensor([batch, 2]),
            "noised_actions": floats_tensor([batch, 4, 6]),
            "action_timesteps": floats_tensor([batch, 2]),
            "proprio": floats_tensor([batch, 2, 3]),
        }


class PraxisConfigTester(ConfigTester):
    def create_and_test_config_from_and_save_pretrained_composite(self):
        # Both towers use PraxisVideoConfig, so only the parent knows which defaults belong to each.
        config = self.parent.model_tester.get_config()
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            restored = PraxisConfig.from_pretrained(directory)
        self.parent.assertEqual(config.to_dict(), restored.to_dict())


@require_torch
class PraxisModelTest(ModelTesterMixin, unittest.TestCase):
    all_model_classes = (PraxisModel, PraxisForConditionalGeneration) if is_torch_available() else ()
    test_resize_embeddings = False
    _is_composite = True
    additional_model_inputs = [
        "anchor_latents",
        "noised_latents",
        "clean_latents",
        "timesteps",
        "noised_actions",
        "action_timesteps",
        "proprio",
    ]

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs = super()._prepare_for_class(inputs_dict, model_class, return_labels=False)
        if model_class is PraxisModel:
            for name in ("noised_actions", "action_timesteps", "proprio"):
                inputs.pop(name, None)
        elif return_labels:
            inputs["video_targets"] = torch.zeros_like(inputs["noised_latents"])
            inputs["action_targets"] = torch.zeros_like(inputs["noised_actions"])
        return inputs

    def test_reverse_loading_mapping(self):
        # Only the full model has the backbone prefix and action expert in the original checkpoint.
        super().test_reverse_loading_mapping(skip_base_model=True)

    @unittest.skip("Praxis consumes continuous latents and precomputed text embeddings.")
    def test_model_get_set_embeddings(self):
        pass

    def setUp(self):
        self.model_tester = PraxisModelTester(self)
        self.config_tester = PraxisConfigTester(self, config_class=PraxisConfig, has_text_modality=False)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_lerobot_sampler_config(self):
        config = PraxisConfig.from_dict({"num_steps": 3, "t_shift": 1.0, "cfg_video_scale": 1.0, "cfg_scale": 2.0})
        self.assertEqual(config.num_inference_steps, 3)
        self.assertEqual(config.timestep_shift, 1.0)
        self.assertEqual(config.video_guidance_scale, 1.0)
        self.assertEqual(config.action_guidance_scale, 2.0)

    def test_flow_loss(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = False
        model = PraxisForConditionalGeneration(config).to(torch_device)
        video_targets = torch.zeros_like(inputs["noised_latents"])
        action_targets = torch.zeros_like(inputs["noised_actions"])
        loss, video, actions = model(**inputs, video_targets=video_targets, action_targets=action_targets)
        expected = (video - video_targets).square().mean() + (actions - action_targets).square().mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNotNone(model.model.encoder.latent_projection.weight.grad)
        self.assertIsNotNone(model.action_expert.action_out_proj.weight.grad)

    def test_router_logits(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = PraxisForConditionalGeneration(config).to(torch_device).eval()
        outputs = model(**inputs, output_router_logits=True)
        # One sparse layer in each tower. The decoder sees registers and full-resolution noised frames.
        encoder, decoder = outputs.router_logits
        self.assertEqual(encoder.shape, (2 * self.model_tester.seq_length, 4))
        self.assertEqual(decoder.shape, (2 * (4 + 4 * 4 * 8), 4))

    def test_chunk_causality(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = PraxisForConditionalGeneration(config).to(torch_device).eval()
        with torch.no_grad():
            reference = model(**inputs)
            inputs["noised_latents"][:, :, 2:] += 1
            inputs["noised_actions"][:, 2:] += 1
            inputs["clean_latents"] += 1
            output = model(**inputs)
        torch.testing.assert_close(output.video_velocity[:, :, :2], reference.video_velocity[:, :, :2])
        torch.testing.assert_close(output.action_velocity[:, :2], reference.action_velocity[:, :2])

    def test_sample_actions(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = PraxisForConditionalGeneration(config).to(torch_device).eval()
        inputs.pop("timesteps")
        inputs.pop("action_timesteps")
        inputs["video_noise"] = inputs.pop("noised_latents")
        inputs["action_noise"] = inputs.pop("noised_actions")
        inputs["negative_text_embeds"] = torch.zeros_like(inputs["text_embeds"][:, :1])
        output = model.sample_actions(**inputs)
        joint = model.sample_actions(**inputs, return_video=True)
        self.assertIsNone(output.video_latents)
        self.assertEqual(joint.video_latents.shape, (2, 4, 2, 4, 8))
        self.assertEqual(output.actions.shape, (2, 2, 6))
        torch.testing.assert_close(output.actions, joint.actions)


@slow
@require_torch_large_accelerator(memory=60)
class PraxisIntegrationTest(unittest.TestCase):
    def test_droid_sample_actions(self):
        model, info = PraxisForConditionalGeneration.from_pretrained(
            "runwayml/praxis-1-droid-lerobot", dtype=torch.bfloat16, device_map=torch_device, output_loading_info=True
        )
        self.assertFalse(any(info.values()), info)
        generator = torch.Generator().manual_seed(7)

        def sample(*shape):
            return torch.randn(*shape, generator=generator).to(torch_device, torch.bfloat16)

        output = model.sample_actions(
            text_embeds=sample(1, 8, 2048),
            anchor_latents=sample(1, 48, 1, 4, 6),
            proprio=sample(1, 1, 10),
            negative_text_embeds=sample(1, 1, 2048),
            video_noise=sample(1, 48, 6, 4, 6),
            action_noise=sample(1, 6, 40),
        )
        self.assertEqual(output.actions.shape, (1, 6, 40))
        expected = torch.tensor([-0.16081, 0.00781, 0.00231, 0.97461, -0.00723, -0.04688, -0.00524, 0.97866])
        torch.testing.assert_close(output.actions[0, 0, :8].cpu(), expected, atol=1e-2, rtol=1e-2)
