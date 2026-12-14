# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Depth Anything model."""

import unittest

from transformers import DepthAnythingConfig, Dinov2Config
from transformers.file_utils import is_torch_available, is_vision_available
from transformers.testing_utils import require_torch, require_vision, slow, torch_device

from ..._helpers import floats_tensor, ids_tensor
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import DepthAnythingForDepthEstimation


if is_vision_available():
    from PIL import Image

    from transformers import DPTImageProcessorPil


class DepthAnythingModelTester:
    def __init__(
        self,
        parent,
        batch_size=2,
        num_channels=3,
        image_size=32,
        patch_size=16,
        use_labels=True,
        num_labels=3,
        is_training=True,
        hidden_size=4,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=8,
        out_features=["stage1", "stage2"],
        apply_layernorm=False,
        reshape_hidden_states=False,
        neck_hidden_sizes=[2, 2],
        fusion_hidden_size=6,
        depth_estimation_type="metric",
        max_depth=20,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.out_features = out_features
        self.apply_layernorm = apply_layernorm
        self.reshape_hidden_states = reshape_hidden_states
        self.use_labels = use_labels
        self.num_labels = num_labels
        self.is_training = is_training
        self.neck_hidden_sizes = neck_hidden_sizes
        self.fusion_hidden_size = fusion_hidden_size
        self.depth_estimation_type = depth_estimation_type
        self.max_depth = max_depth
        # DPT's sequence length
        self.seq_length = (self.image_size // self.patch_size) ** 2 + 1

    # Copied from tests.models.dpt.test_modeling_dpt_auto_backbone.DPTModelTester.prepare_config_and_inputs
    def prepare_config_and_inputs(self):
        pixel_values = floats_tensor([self.batch_size, self.num_channels, self.image_size, self.image_size])

        labels = None
        if self.use_labels:
            labels = ids_tensor([self.batch_size, self.image_size, self.image_size], self.num_labels)

        config = self.get_config()

        return config, pixel_values, labels

    def get_config(self):
        return DepthAnythingConfig(
            backbone_config=self.get_backbone_config(),
            reassemble_hidden_size=self.hidden_size,
            patch_size=self.patch_size,
            neck_hidden_sizes=self.neck_hidden_sizes,
            fusion_hidden_size=self.fusion_hidden_size,
            depth_estimation_type=self.depth_estimation_type,
            max_depth=self.max_depth,
        )

    # Copied from tests.models.dpt.test_modeling_dpt_auto_backbone.DPTModelTester.get_backbone_config
    def get_backbone_config(self):
        return Dinov2Config(
            image_size=self.image_size,
            patch_size=self.patch_size,
            num_channels=self.num_channels,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            is_training=self.is_training,
            out_features=self.out_features,
            reshape_hidden_states=self.reshape_hidden_states,
        )

    # Copied from tests.models.dpt.test_modeling_dpt_auto_backbone.DPTModelTester.create_and_check_for_depth_estimation with DPT->DepthAnything
    def create_and_check_for_depth_estimation(self, config, pixel_values, labels):
        config.num_labels = self.num_labels
        model = DepthAnythingForDepthEstimation(config)
        model.to(torch_device)
        model.eval()
        result = model(pixel_values)
        self.parent.assertEqual(result.predicted_depth.shape, (self.batch_size, self.image_size, self.image_size))

    # Copied from tests.models.dpt.test_modeling_dpt_auto_backbone.DPTModelTester.prepare_config_and_inputs_for_common
    def prepare_config_and_inputs_for_common(self):
        config_and_inputs = self.prepare_config_and_inputs()
        config, pixel_values, labels = config_and_inputs
        inputs_dict = {"pixel_values": pixel_values}
        return config, inputs_dict


@require_torch
class DepthAnythingModelTest(ModelTesterMixin, PipelineTesterMixin, unittest.TestCase):
    """
    Here we also overwrite some of the tests of test_modeling_common.py, as Depth Anything does not use input_ids, inputs_embeds,
    attention_mask and seq_length.
    """

    all_model_classes = (DepthAnythingForDepthEstimation,) if is_torch_available() else ()
    pipeline_model_mapping = {"depth-estimation": DepthAnythingForDepthEstimation} if is_torch_available() else {}

    test_resize_embeddings = False
    test_all_params_have_gradient = False  # The backbone's mask_token is unused

    def setUp(self):
        self.model_tester = DepthAnythingModelTester(self)
        self.config_tester = ConfigTester(
            self,
            config_class=DepthAnythingConfig,
            has_text_modality=False,
            hidden_size=32,
            common_properties=["patch_size"],
        )

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)

        if return_labels:
            batch_size, _, height, width = inputs_dict["pixel_values"].shape
            inputs_dict["labels"] = torch.linspace(
                0, self.model_tester.max_depth, batch_size * height * width, device=torch_device
            ).view(batch_size, height, width)

        return inputs_dict

    def test_config(self):
        self.config_tester.run_common_tests()

    @unittest.skip(reason="Depth Anything with AutoBackbone does not have a base model and hence no input_embeddings")
    def test_inputs_embeds(self):
        pass

    def test_for_depth_estimation(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_for_depth_estimation(*config_and_inputs)

    @unittest.skip(reason="Depth Anything with AutoBackbone does not have a base model and hence no input_embeddings")
    def test_model_get_set_embeddings(self):
        pass

    def test_for_depth_estimation_loss(self):
        config, pixel_values, _ = self.model_tester.prepare_config_and_inputs()
        model = DepthAnythingForDepthEstimation(config).to(torch_device).eval()

        with torch.no_grad():
            predicted_depth = model(pixel_values).predicted_depth
            labels = predicted_depth / 2
            labels[:, 0] = 0  # invalid pixels are ignored
            loss = model(pixel_values, labels=labels).loss

        # Every valid log difference is log(2), so the SiLog loss is log(2) * sqrt(1 - silog_loss_lambda)
        expected_loss = torch.tensor(2.0, device=torch_device).log() * (1 - config.silog_loss_lambda) ** 0.5
        torch.testing.assert_close(loss, expected_loss)

    def test_for_relative_depth_estimation_loss(self):
        config, pixel_values, _ = self.model_tester.prepare_config_and_inputs()
        config.depth_estimation_type = "relative"
        model = DepthAnythingForDepthEstimation(config).to(torch_device)
        self.assertEqual(model.loss_type, "ForRelativeDepthEstimation")

        # Affine-transformed predictions should have zero loss
        predictions = torch.linspace(0.5, 4.5, 2 * 16 * 16, device=torch_device).view(2, 16, 16)
        labels = 3.0 * predictions + 5.0
        labels[:, 0] = 0  # invalid pixels are ignored
        zero_loss = model.loss_function(predictions, labels)
        torch.testing.assert_close(zero_loss, torch.tensor(0.0, device=torch_device))

        # All-invalid labels should also return zero loss
        empty_loss = model.loss_function(predictions, torch.zeros_like(labels))
        torch.testing.assert_close(empty_loss, torch.tensor(0.0, device=torch_device))

        # End-to-end forward and backward through the model
        batch_size, _, height, width = pixel_values.shape
        target_labels = torch.linspace(1.0, 10.0, batch_size * height * width, device=torch_device).view(
            batch_size, height, width
        )
        loss = model(pixel_values, labels=target_labels).loss
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(model.head.conv3.weight.grad).all())

    @slow
    def test_model_from_pretrained(self):
        model_name = "LiheYoung/depth-anything-small-hf"
        model = DepthAnythingForDepthEstimation.from_pretrained(model_name)
        self.assertIsNotNone(model)

    def test_backbone_selection(self):
        def _validate_backbone_init():
            for model_class in self.all_model_classes:
                model = model_class(config)
                model.to(torch_device)
                model.eval()

                # Confirm out_indices propagated to backbone
                self.assertEqual(len(model.backbone.out_indices), 2)

        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

        # These kwargs are all removed and are supported only for BC
        # In new models we have only `backbone_config`. Let's test that there is no regression
        # Load a timm backbone
        config_dict = config.to_dict()
        config_dict["backbone"] = "resnet18"
        config_dict["use_pretrained_backbone"] = True
        config_dict["use_timm_backbone"] = True
        config_dict["backbone_config"] = None
        config_dict["backbone_kwargs"] = {"out_indices": (-2, -1)}
        config = config.__class__(**config_dict)
        _validate_backbone_init()

        # Load a HF backbone
        config_dict = config.to_dict()
        config_dict["backbone"] = "facebook/dinov2-small"
        config_dict["use_pretrained_backbone"] = True
        config_dict["use_timm_backbone"] = False
        config_dict["backbone_config"] = None
        config_dict["backbone_kwargs"] = {"out_indices": [-2, -1]}
        config = config.__class__(**config_dict)
        _validate_backbone_init()


# We will verify our results on an image of cute cats
def prepare_img():
    image = Image.open("./tests/fixtures/tests_samples/COCO/000000039769.png")
    return image


@require_torch
@require_vision
@slow
class DepthAnythingModelIntegrationTest(unittest.TestCase):
    def test_inference(self):
        # -- `relative` depth model --
        image_processor = DPTImageProcessorPil.from_pretrained("LiheYoung/depth-anything-small-hf")
        model = DepthAnythingForDepthEstimation.from_pretrained("LiheYoung/depth-anything-small-hf").to(torch_device)

        image = prepare_img()
        inputs = image_processor(images=image, return_tensors="pt").to(torch_device)

        # forward pass
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth

        # verify the predicted depth
        expected_shape = torch.Size([1, 518, 686])
        self.assertEqual(predicted_depth.shape, expected_shape)

        expected_slice = torch.tensor(
            [[8.8223, 8.6483, 8.6215], [8.3332, 8.6047, 8.7545], [8.6547, 8.6885, 8.7472]],
        ).to(torch_device)

        torch.testing.assert_close(predicted_depth[0, :3, :3], expected_slice, rtol=1e-4, atol=1e-4)

        # -- `metric` depth model --
        image_processor = DPTImageProcessorPil.from_pretrained(
            "depth-anything/depth-anything-V2-metric-indoor-small-hf"
        )
        model = DepthAnythingForDepthEstimation.from_pretrained(
            "depth-anything/depth-anything-V2-metric-indoor-small-hf"
        ).to(torch_device)

        inputs = image_processor(images=image, return_tensors="pt").to(torch_device)

        # forward pass
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth

        # verify the predicted depth
        expected_shape = torch.Size([1, 518, 686])
        self.assertEqual(predicted_depth.shape, expected_shape)

        expected_slice = torch.tensor(
            [[1.3349, 1.2947, 1.2802], [1.2794, 1.2338, 1.2901], [1.2630, 1.2219, 1.2478]],
        ).to(torch_device)

        torch.testing.assert_close(predicted_depth[0, :3, :3], expected_slice, rtol=1e-4, atol=1e-4)
