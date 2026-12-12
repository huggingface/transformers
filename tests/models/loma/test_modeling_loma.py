# Copyright 2026 the HuggingFace Team. All rights reserved.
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
import inspect
import unittest

from huggingface_hub.errors import StrictDataclassClassValidationError

from transformers.models.loma.configuration_loma import LoMaConfig
from transformers.testing_utils import get_device_properties, require_torch, require_vision, slow, torch_device
from transformers.utils import is_datasets_available, is_torch_available

from ..._helpers import floats_tensor
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin


if is_datasets_available():
    from datasets import load_dataset

if is_torch_available():
    import torch

    from transformers import AutoImageProcessor, LoMaForKeypointMatching
    from transformers.models.loma.modeling_loma import (
        LoMaDescriptorNetwork,
        LoMaMatchAssignmentLayer,
        LoMaPositionalEncoder,
        LoMaTransformerLayer,
    )


class LoMaModelTester:
    def __init__(
        self,
        parent,
        batch_size=2,
        image_width=56,
        image_height=42,
        keypoint_detector_config={
            "encoder_hidden_sizes": [32, 32, 64],
            "decoder_hidden_size": 64,
            "keypoint_decoder_dim": 65,
            "descriptor_decoder_dim": 64,
            "keypoint_threshold": 0.005,
            "max_keypoints": 64,
            "nms_radius": 4,
            "border_removal_distance": 4,
        },
        descriptor_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        filter_threshold: float = 0.1,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.image_width = image_width
        self.image_height = image_height

        self.keypoint_detector_config = keypoint_detector_config
        self.descriptor_dim = descriptor_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.filter_threshold = filter_threshold
        self.backbone_config = {
            "model_type": "dinov2",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "patch_size": 14,
            "image_size": 70,
            "out_features": ["stage2"],
            "reshape_hidden_states": True,
        }

    def prepare_config_and_inputs(self):
        pixel_values = floats_tensor([self.batch_size, 2, 3, self.image_height, self.image_width])
        config = self.get_config()
        return config, pixel_values

    def get_config(self):
        return LoMaConfig(
            keypoint_detector_config=self.keypoint_detector_config,
            descriptor_dim=self.descriptor_dim,
            descriptor_hidden_blocks=1,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_heads,
            filter_threshold=self.filter_threshold,
            backbone_config=self.backbone_config,
            encoder_config={"hidden_sizes": [8, 16, 32, 32], "num_hidden_layers": [1, 1, 1, 1]},
            decoder_config={
                "hidden_sizes": [32, 32, 16, 8, 4],
                "context_channels": [32, 16, 8, 4, 1],
            },
            attn_implementation="eager",
        )

    def create_and_check_model(self, config, pixel_values):
        model = LoMaForKeypointMatching(config=config)
        model.to(torch_device)
        model.eval()
        result = model(pixel_values)
        maximum_num_matches = result.mask.shape[-1]
        self.parent.assertEqual(
            result.keypoints.shape,
            (self.batch_size, 2, maximum_num_matches, 2),
        )
        self.parent.assertEqual(
            result.matches.shape,
            (self.batch_size, 2, maximum_num_matches),
        )
        self.parent.assertEqual(
            result.matching_scores.shape,
            (self.batch_size, 2, maximum_num_matches),
        )

    def prepare_config_and_inputs_for_common(self):
        config_and_inputs = self.prepare_config_and_inputs()
        config, pixel_values = config_and_inputs
        inputs_dict = {"pixel_values": pixel_values}
        return config, inputs_dict


@require_torch
class LoMaModelTest(ModelTesterMixin, unittest.TestCase):
    all_model_classes = (LoMaForKeypointMatching,) if is_torch_available() else ()
    all_generative_model_classes = () if is_torch_available() else ()

    test_resize_embeddings = False
    has_attentions = True
    test_torch_exportable = False  # keypoint matching has data-dependent top-k / non-max suppression

    def setUp(self):
        self.model_tester = LoMaModelTester(self)
        self.config_tester = ConfigTester(self, config_class=LoMaConfig, has_text_modality=False, descriptor_dim=64)

    def test_config(self):
        self.config_tester.create_and_test_config_to_json_string()
        self.config_tester.create_and_test_config_to_json_file()
        self.config_tester.create_and_test_config_from_and_save_pretrained()
        self.config_tester.create_and_test_config_with_num_labels()
        self.config_tester.check_config_can_be_init_without_params()
        self.config_tester.check_config_arguments_init()

    def test_config_matches_loma_architecture(self):
        config = LoMaConfig()

        self.assertEqual(config.input_descriptor_dim, 256)
        self.assertEqual(config.descriptor_dim, 256)
        self.assertEqual(config.hidden_size, 256)
        self.assertEqual(config.num_attention_heads, 4)
        self.assertEqual(config.num_hidden_layers, 9)
        self.assertEqual(config.filter_threshold, 0.1)

        for attribute in (
            "depth_confidence",
            "width_confidence",
        ):
            self.assertFalse(hasattr(config, attribute))

    def test_config_validates_divisibility(self):
        with self.assertRaisesRegex(StrictDataclassClassValidationError, "descriptor_dim % num_heads"):
            LoMaConfig(descriptor_dim=250)

    def test_descriptor_network_configuration(self):
        config = LoMaConfig(
            input_descriptor_dim=16,
            descriptor_hidden_blocks=1,
            encoder_config={"hidden_sizes": [8, 16, 32, 64], "num_hidden_layers": [1, 1, 1, 1]},
            decoder_config={
                "hidden_sizes": [64, 32, 16, 8, 4],
                "context_channels": [32, 16, 8, 4, 1],
            },
            backbone_config=self.model_tester.backbone_config,
        )
        model = LoMaDescriptorNetwork(config)

        self.assertEqual(model.encoder.layers[0].blocks[0].conv.out_channels, 8)
        self.assertEqual(model.decoder.layers["14"].block1.conv.out_channels, 64)
        self.assertEqual(model.decoder.layers["8"].block1.conv.in_channels, 64 + 32)

        with self.assertRaisesRegex(StrictDataclassClassValidationError, "hidden_sizes and num_hidden_layers"):
            LoMaConfig(encoder_config={"hidden_sizes": [64], "num_hidden_layers": []})

    def test_descriptor_network(self):
        config = self.model_tester.get_config()
        model = LoMaDescriptorNetwork(config).to(torch_device)
        pixel_values = floats_tensor([2, 3, 42, 56]).to(torch_device)
        keypoints = torch.tensor(
            [[[-0.5, -0.5], [0.0, 0.0], [0.5, 0.5]], [[-0.25, 0.25], [0.25, -0.25], [0.0, 0.0]]],
            device=torch_device,
        )

        descriptor_grid = model(pixel_values)
        descriptors = model.describe_keypoints(pixel_values, keypoints)

        self.assertEqual(descriptor_grid.shape[0], 2)
        self.assertEqual(descriptor_grid.shape[1], config.input_descriptor_dim)
        self.assertEqual(descriptors.shape, (2, 3, config.input_descriptor_dim))

    def test_matching_transformer(self):
        config = self.model_tester.get_config()
        positional_encoder = LoMaPositionalEncoder(config).to(torch_device)
        transformer_layer = LoMaTransformerLayer(config, layer_idx=0).to(torch_device)
        match_assignment = LoMaMatchAssignmentLayer(config).to(torch_device).eval()

        # Interleaved batch format: (batch*2, num_keypoints, dim)
        num_kp = 5
        descriptors = floats_tensor([4, num_kp, 64]).to(torch_device)  # batch=2, interleaved -> 4
        keypoints = floats_tensor([4, num_kp, 2]).to(torch_device)
        position_embeddings = positional_encoder(keypoints)

        output, hidden_states, attentions = transformer_layer(descriptors, position_embeddings[0], attention_mask=None)
        scores = match_assignment(output)

        self.assertEqual(output.shape, (4, num_kp, 64))
        self.assertEqual(scores.shape, (2, num_kp, num_kp))  # batch=2 after de-interleave
        self.assertTrue(torch.all((scores >= 0) & (scores <= 1)))

    def test_batching_equivalence(self):
        device_properties = get_device_properties()
        if device_properties[0] == "cuda" and device_properties[1] == 8:
            self.skipTest(reason="After switching to A10, this test always fails, but pass on CPU or T4.")
        super().test_batching_equivalence()

    @unittest.skip(reason="LoMaForKeypointMatching does not use inputs_embeds")
    def test_inputs_embeds(self):
        pass

    @unittest.skip(reason="LoMaForKeypointMatching does not support input and output embeddings")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(reason="LoMaForKeypointMatching does not use feedforward chunking")
    def test_feed_forward_chunking(self):
        pass

    @unittest.skip(reason="This module does not support standalone training")
    def test_training(self):
        pass

    @unittest.skip(reason="This module does not support standalone training")
    def test_training_gradient_checkpointing(self):
        pass

    @unittest.skip(reason="This module does not support standalone training")
    def test_training_gradient_checkpointing_use_reentrant_false(self):
        pass

    @unittest.skip(reason="This module does not support standalone training")
    def test_training_gradient_checkpointing_use_reentrant_true(self):
        pass

    @unittest.skip(reason="LoMa does not output any loss term in the forward pass")
    def test_retain_grad_hidden_states_attentions(self):
        pass

    def test_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model(*config_and_inputs)

    def test_forward_signature(self):
        config, _ = self.model_tester.prepare_config_and_inputs()

        for model_class in self.all_model_classes:
            model = model_class(config)
            signature = inspect.signature(model.forward)
            # signature.parameters is an OrderedDict => so arg_names order is deterministic
            arg_names = [*signature.parameters.keys()]

            expected_arg_names = ["pixel_values"]
            self.assertListEqual(arg_names[:1], expected_arg_names)

    def test_hidden_states_output(self):
        def check_hidden_states_output(inputs_dict, config, model_class):
            model = model_class(config)
            model.to(torch_device)
            model.eval()

            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))

            hidden_states = outputs.hidden_states
            self.assertIsNotNone(hidden_states)
            self.assertEqual(len(hidden_states), config.num_hidden_layers + 1)

            # Each hidden state should have interleaved batch format (batch*2, n, dim)
            for hidden_state in hidden_states:
                self.assertEqual(hidden_state.shape[0], self.model_tester.batch_size * 2)

        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

        for model_class in self.all_model_classes:
            inputs_dict["output_hidden_states"] = True
            check_hidden_states_output(inputs_dict, config, model_class)

            # Check that output_hidden_states also works when configured on the model.
            del inputs_dict["output_hidden_states"]
            config.output_hidden_states = True

            check_hidden_states_output(inputs_dict, config, model_class)

    def test_capture_outputs_decorator(self):
        # DINOv2 captures hidden states internally to build feature maps. Only matcher states belong in LoMa's output.
        config, pixel_values = self.model_tester.prepare_config_and_inputs()
        model = LoMaForKeypointMatching(config).to(torch_device).eval()

        matcher_states = []

        def record_layer(module, inputs, output):
            if not matcher_states:
                matcher_states.append(inputs[0])
            matcher_states.append(output[0])

        hooks = [layer.register_forward_hook(record_layer) for layer in model.layers]
        try:
            with torch.inference_mode():
                outputs = model(pixel_values)
        finally:
            for hook in hooks:
                hook.remove()

        with torch.inference_mode():
            traced_outputs = model(pixel_values, output_hidden_states=True)
            repeated_outputs = model(pixel_values)

        self.assertEqual(len(matcher_states), config.num_hidden_layers + 1)
        torch.testing.assert_close(traced_outputs.hidden_states, tuple(matcher_states))
        torch.testing.assert_close(traced_outputs.matches, outputs.matches)
        torch.testing.assert_close(traced_outputs.matching_scores, outputs.matching_scores)
        torch.testing.assert_close(outputs.matches, repeated_outputs.matches)
        torch.testing.assert_close(outputs.matching_scores, repeated_outputs.matching_scores)

    def test_torch_compile_with_precomputed_keypoints(self):
        config, pixel_values = self.model_tester.prepare_config_and_inputs()
        model = LoMaForKeypointMatching(config).to(torch_device).eval()
        inputs = {
            "pixel_values": pixel_values,
            "keypoints": torch.rand(self.model_tester.batch_size, 2, 8, 2, device=torch_device),
            "mask": torch.ones(self.model_tester.batch_size, 2, 8, dtype=torch.bool, device=torch_device),
        }

        with torch.inference_mode():
            expected = model(**inputs)
            compiled_outputs = torch.compile(model, fullgraph=True, backend="eager")(**inputs)

        torch.testing.assert_close(compiled_outputs.matches, expected.matches)
        torch.testing.assert_close(compiled_outputs.matching_scores, expected.matching_scores)

    def test_non_square_input(self):
        """Verify the model handles non-square images (e.g. 56x84, both multiples of 14)."""
        config = self.model_tester.get_config()
        model = LoMaForKeypointMatching(config).to(torch_device).eval()
        pixel_values = floats_tensor([1, 2, 3, 56, 84]).to(torch_device)

        with torch.inference_mode():
            outputs = model(pixel_values)

        self.assertEqual(outputs.matches.shape[0], 1)
        self.assertEqual(outputs.matches.shape[1], 2)

    def test_asymmetric_and_zero_keypoints(self):
        """Verify 0 keypoints and one-sided masked keypoints never produce NaNs or phantom matches."""
        config, pixel_values = self.model_tester.prepare_config_and_inputs()
        model = LoMaForKeypointMatching(config).to(torch_device).eval()

        with torch.inference_mode():
            empty_kpts = torch.empty((self.model_tester.batch_size, 2, 0, 2), device=torch_device)
            empty_out = model(pixel_values, keypoints=empty_kpts)
            self.assertEqual(empty_out.matches.shape, (self.model_tester.batch_size, 2, 0))
            self.assertEqual(empty_out.matching_scores.shape, (self.model_tester.batch_size, 2, 0))

            asym_kpts = torch.rand((self.model_tester.batch_size, 2, 4, 2), device=torch_device)
            asym_mask = torch.ones((self.model_tester.batch_size, 2, 4), dtype=torch.bool, device=torch_device)
            asym_mask[:, 1] = False
            asym_out = model(pixel_values, keypoints=asym_kpts, mask=asym_mask)
            self.assertTrue(torch.isfinite(asym_out.matching_scores).all())
            self.assertTrue((asym_out.matches == -1).all())
            self.assertTrue((asym_out.matching_scores == 0.0).all())

    def test_bt601_grayscale_for_detector_rgb_for_descriptor(self):
        """Verify public forward passes BT.601 luminance to keypoint_detector and RGB to descriptor_network."""
        config = self.model_tester.get_config()
        config.keypoint_detector_config.keypoint_threshold = 0.0
        model = LoMaForKeypointMatching(config).to(torch_device).eval()

        # Construct a textured luminance field in [0.35, 0.55] so SuperPoint detects keypoints, then create
        # two RGB pairs with identical BT.601 luminance (0.2989*R + 0.5870*G + 0.1140*B) and distinct R, G, B.
        lum = torch.zeros((1, 2, 1, 42, 56), device=torch_device)
        lum[:, :, :, ::8, ::8] = 0.2
        lum = lum + 0.35

        rgb_a = lum.expand(1, 2, 3, 42, 56).clone()
        expected_bt601 = 0.2989 * lum + 0.5870 * lum + 0.1140 * lum
        red = lum + 0.12
        green = lum - 0.08
        blue = (expected_bt601 - 0.2989 * red - 0.5870 * green) / 0.1140
        rgb_b = torch.cat([red, green, blue], dim=2)

        detector_inputs = []
        descriptor_inputs = []
        matcher_descriptors = []
        hooks = [
            model.keypoint_detector.register_forward_pre_hook(
                lambda mod, args: detector_inputs.append(args[0].clone())
            ),
            model.descriptor_network.register_forward_pre_hook(
                lambda mod, args: descriptor_inputs.append(args[0].clone())
            ),
            model.input_projection.register_forward_pre_hook(
                lambda mod, args: matcher_descriptors.append(args[0].clone())
            ),
        ]
        try:
            with torch.inference_mode():
                _ = model(rgb_a)
                _ = model(rgb_b)
        finally:
            for hook in hooks:
                hook.remove()

        self.assertEqual(len(detector_inputs), 2)
        self.assertEqual(len(descriptor_inputs), 2)
        self.assertEqual(len(matcher_descriptors), 2)
        self.assertEqual(detector_inputs[0].shape, (2, 1, 42, 56))
        self.assertEqual(detector_inputs[1].shape, (2, 1, 42, 56))
        self.assertEqual(descriptor_inputs[0].shape, (2, 3, 42, 56))
        self.assertEqual(descriptor_inputs[1].shape, (2, 3, 42, 56))

        # If forward passed R, G, or B alone to SuperPoint, detector_inputs[1] would diverge from expected_bt601.
        expected_lum = expected_bt601.reshape(2, 1, 42, 56)
        torch.testing.assert_close(detector_inputs[0], expected_lum, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(detector_inputs[1], expected_lum, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(descriptor_inputs[0], rgb_a.reshape(2, 3, 42, 56))
        torch.testing.assert_close(descriptor_inputs[1], rgb_b.reshape(2, 3, 42, 56))

        self.assertGreater(matcher_descriptors[0].shape[1], 0)
        self.assertFalse(torch.allclose(matcher_descriptors[0], matcher_descriptors[1]))

    @unittest.skip(reason="LoMa uses scaled dot-product attention without exposing attention weights")
    def test_attention_outputs(self):
        pass


def prepare_imgs():
    dataset = load_dataset(
        "hf-internal-testing/image-matching-test-dataset",
        split="train",
        revision="7f2b76caac3e249bfd5223c1cab45f38b234d918",
    )
    image0 = dataset[0]["image"]
    image1 = dataset[1]["image"]
    return [image0, image1]


@require_torch
@require_vision
class LoMaModelIntegrationTest(unittest.TestCase):
    checkpoint_id = "Falcon7211/loma-b"
    checkpoint_revision = "ca614d862cccb3ee0dbac3895adbe39e012bb8d2"

    @slow
    def test_matcher_matches_reference_output(self):
        """Check the converted matcher against outputs from official davnords/LoMa loma_B.pt (detector-independent)."""
        model = LoMaForKeypointMatching.from_pretrained(self.checkpoint_id, revision=self.checkpoint_revision).to(
            torch_device
        )
        model.eval()

        keypoints_0 = torch.tensor([[[-0.8, -0.6], [-0.3, 0.1], [0.2, -0.4], [0.7, 0.5]]], device=torch_device)
        keypoints_1 = torch.tensor([[[-0.7, 0.4], [-0.1, -0.2], [0.4, 0.3], [0.8, -0.5]]], device=torch_device)
        descriptors = torch.arange(2048, dtype=torch.float32, device=torch_device).reshape(1, 2, 4, 256) / 1024

        with torch.no_grad():
            descriptors_flat = model.input_projection(descriptors.reshape(2, 4, 256))
            keypoints_flat = torch.cat([keypoints_0, keypoints_1], dim=0)  # (2, 4, 2)
            pos_out = model.positional_encoder(keypoints_flat)
            position_embeddings = pos_out[0]  # (cos, sin) tuple

            for layer in model.layers:
                descriptors_flat, _, _ = layer(descriptors_flat, position_embeddings, attention_mask=None)
            mask = torch.ones(2, 4, dtype=torch.bool, device=torch_device)
            scores = model.match_assignment(descriptors_flat, mask)

        # Generated directly from davnords/LoMa loma_B.pt (sha256: 3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758).
        expected_scores = torch.tensor(
            [
                [
                    [0.020573, 0.0025817, 0.00057579, 6.4956e-06],
                    [0.16517, 0.0041020, 0.0011885, 2.3902e-05],
                    [0.55115, 0.0038557, 0.0015510, 6.5036e-05],
                    [0.0011464, 0.19158, 0.27597, 0.48650],
                ]
            ],
            device=torch_device,
        )
        # The pinned reference scores are rounded; keep tolerance below 1e-5 absolute error.
        torch.testing.assert_close(scores, expected_scores, rtol=1e-4, atol=1e-5)

        # Mutual matching on this score matrix yields [-1, -1, 0, 3] for image 0
        maximum_scores_0, maximum_scores_1 = scores.max(dim=2), scores.max(dim=1)
        matches_0, matches_1 = maximum_scores_0.indices, maximum_scores_1.indices
        indices = torch.arange(4, device=scores.device)[None]
        mutual_0 = indices == matches_1.gather(1, matches_0)
        valid_0 = mutual_0 & (maximum_scores_0.values > 0.1)
        matches_0 = torch.where(valid_0, matches_0, torch.full_like(matches_0, -1))
        expected_matches_0 = torch.tensor([[-1, -1, 0, 3]], device=torch_device)
        torch.testing.assert_close(matches_0, expected_matches_0)

    @slow
    def test_descriptor_network_matches_reference_output(self):
        """Check DeDoDe-G descriptor parity vs davnords/LoMa loma_B.pt at 518x518 RGB on the docs image pair."""
        image_processor = AutoImageProcessor.from_pretrained(self.checkpoint_id, revision=self.checkpoint_revision)
        model = LoMaForKeypointMatching.from_pretrained(self.checkpoint_id, revision=self.checkpoint_revision).to(
            torch_device
        )
        model.eval()

        images = prepare_imgs()
        inputs = image_processor(images=images, size={"height": 518, "width": 518}, return_tensors="pt").to(
            torch_device
        )
        pixel_values_flat = inputs["pixel_values"][0]
        keypoints = torch.tensor(
            [[[-0.5, -0.5], [0.0, 0.0], [0.5, 0.5]], [[-0.25, 0.25], [0.25, -0.25], [0.0, 0.0]]],
            device=torch_device,
        )

        with torch.inference_mode():
            descriptors = model.descriptor_network.describe_keypoints(pixel_values_flat, keypoints)

        # Generated from davnords/LoMa loma_B.pt DeDoDeDescriptor(arch="dedode_g") on the 518x518 RGB pair.
        expected_descriptors = torch.tensor(
            [
                [
                    [-1.881607, -0.255079, 0.764471, -0.813971, 1.984797, 1.917682],
                    [0.915879, 0.464990, -1.583072, -0.610341, 3.356795, -2.430399],
                    [0.675678, 0.840273, -1.638545, -2.456405, 3.382892, 5.903478],
                ],
                [
                    [0.628288, -0.811118, 2.669465, -1.313949, 2.443017, 4.709099],
                    [-0.615950, 1.031660, -1.167839, 0.771132, 1.570319, -1.880283],
                    [-0.577499, 0.187420, -1.716312, 0.117726, -0.720581, -0.447916],
                ],
            ],
            device=torch_device,
        )
        torch.testing.assert_close(descriptors[:, :, :6], expected_descriptors, rtol=1e-4, atol=1e-4)

    @slow
    def test_inference_documentation_image_pair(self):
        """End-to-end SuperPoint+LoMa regression on the exact hf-internal-testing image pair shown in loma.md."""
        image_processor = AutoImageProcessor.from_pretrained(self.checkpoint_id, revision=self.checkpoint_revision)
        model = LoMaForKeypointMatching.from_pretrained(self.checkpoint_id, revision=self.checkpoint_revision).to(
            torch_device
        )
        model.eval()

        images = prepare_imgs()
        inputs = image_processor(images=images, return_tensors="pt").to(torch_device)
        self.assertEqual(tuple(inputs["pixel_values"].shape[-2:]), (784, 784))

        with torch.inference_mode():
            outputs = model(**inputs)

        valid_matches = outputs.matches[0, 0] >= 0
        self.assertGreaterEqual(valid_matches.sum().item(), 400)
        self.assertTrue(torch.all(outputs.matching_scores[0, 0][valid_matches] > model.config.filter_threshold))
        # Recorded from a CPU run of the native SuperPoint + LoMa pipeline (distinct from reference DaD).
        valid_indices = torch.where(valid_matches)[0]
        expected_first_matches = torch.tensor([40, 57, 88, 115, 78], device=torch_device)
        expected_first_scores = torch.tensor([0.305924, 0.482981, 0.411972, 0.188829, 0.721372], device=torch_device)
        torch.testing.assert_close(outputs.matches[0, 0][valid_indices[:5]], expected_first_matches)
        torch.testing.assert_close(
            outputs.matching_scores[0, 0][valid_indices[:5]], expected_first_scores, atol=1e-3, rtol=1e-3
        )
