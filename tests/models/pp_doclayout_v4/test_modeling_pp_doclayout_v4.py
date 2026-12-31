# coding = utf-8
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
"""Testing suite for the PP-DocLayoutV4 model."""

import math
import unittest

from transformers import (
    PPDocLayoutV4Config,
    PPDocLayoutV4ForObjectDetection,
    PPDocLayoutV4ImageProcessor,
    is_torch_available,
    is_vision_available,
)
from transformers.image_utils import load_image
from transformers.testing_utils import (
    Expectations,
    require_scipy,
    require_torch,
    require_vision,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor
from ...test_configuration_common import ConfigTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import ModelTesterMixin
from ...test_pipeline_mixin import PipelineTesterMixin
from ...test_processing_common import url_to_local_path
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch


class PPDocLayoutV4ModelTester:
    def __init__(self, parent, batch_size=3, image_size=128, num_labels=25):
        self.parent = parent
        self.batch_size = batch_size
        self.num_channels = 3
        self.image_size = image_size
        self.num_labels = num_labels
        self.is_training = False

        self.encoder_hidden_dim = 32
        self.encoder_in_channels = [32, 32, 32]
        self.feat_strides = [8, 16, 32]
        self.encoder_layers = 1
        self.encoder_attention_heads = 2
        self.d_model = 32
        self.num_queries = 30
        self.decoder_layers = 2
        self.decoder_attention_heads = 2

        self.encoder_seq_length = math.ceil(self.image_size / self.feat_strides[-1]) ** 2

    def prepare_config_and_inputs(self):
        pixel_values = floats_tensor([self.batch_size, self.num_channels, self.image_size, self.image_size])
        return self.get_config(), pixel_values

    def get_config(self):
        backbone_config = {
            "model_type": "hgnet_v2",
            "hidden_sizes": [32, 32, 32, 32],
            "stem_channels": [3, 32, 32],
            "stage_in_channels": [32, 32, 32, 32],
            "stage_mid_channels": [32, 32, 32, 32],
            "stage_out_channels": [32, 32, 32, 32],
            # PP-DocLayoutV4 consumes the last three stages only.
            "return_idx": [1, 2, 3],
            "out_features": ["stage2", "stage3", "stage4"],
        }
        return PPDocLayoutV4Config(
            backbone_config=backbone_config,
            num_labels=self.num_labels,
            encoder_hidden_dim=self.encoder_hidden_dim,
            encoder_in_channels=self.encoder_in_channels,
            feat_strides=self.feat_strides,
            encoder_layers=self.encoder_layers,
            encoder_ffn_dim=64,
            encoder_attention_heads=self.encoder_attention_heads,
            d_model=self.d_model,
            num_queries=self.num_queries,
            decoder_in_channels=[32, 32, 32],
            decoder_ffn_dim=8,
            decoder_layers=self.decoder_layers,
            decoder_attention_heads=self.decoder_attention_heads,
            # Denoising is a training-only path, and PP-DocLayoutV4 does not support training.
            num_denoising=0,
            global_pointer_head_size=8,
            gp_dropout_value=0.0,
        )

    def prepare_config_and_inputs_for_common(self):
        config, pixel_values = self.prepare_config_and_inputs()
        return config, {"pixel_values": pixel_values}


@require_torch
class PPDocLayoutV4ModelTest(ModelTesterMixin, PipelineTesterMixin, UnittestCompatMixin):
    all_model_classes = (PPDocLayoutV4ForObjectDetection,) if is_torch_available() else ()
    pipeline_model_mapping = {"object-detection": PPDocLayoutV4ForObjectDetection} if is_torch_available() else {}
    is_encoder_decoder = True

    test_resize_embeddings = False

    @unittest.skip(reason="This inference-only detector does not implement a training loss.")
    def test_num_items_in_batch(self):
        pass

    def setUp(self):
        self.model_tester = PPDocLayoutV4ModelTester(self)
        self.config_tester = ConfigTester(
            self,
            config_class=PPDocLayoutV4Config,
            has_text_modality=False,
        )

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_auxiliary_heads_are_preserved_but_unused(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = PPDocLayoutV4ForObjectDetection(config).to(torch_device).eval()
        decoder = model.model.decoder
        heads = (decoder.class_embed, decoder.successor_order_head.proj, decoder.relative_order_head.proj)
        for head_list in heads:
            self.assertEqual(len(head_list), config.decoder_layers)

        with torch.no_grad():
            expected = model(**inputs_dict)
            for head_list in heads:
                for head in head_list[:-1]:
                    head.weight.fill_(float("nan"))
                    head.bias.fill_(float("nan"))
            actual = model(**inputs_dict)

        for name in ("logits", "pred_boxes", "relative_order_logits", "successor_order_logits"):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name))

    @unittest.skip(reason="PPDocLayoutV4 does not support input and output embeddings")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(reason="Feed forward chunking is not implemented")
    def test_feed_forward_chunking(self):
        pass

    @unittest.skip(reason="PPDocLayoutV4 does not support training")
    def test_retain_grad_hidden_states_attentions(self):
        pass

    # PP-DocLayoutV4 has no `num_hidden_layers`: the encoder depth follows `encoder_in_channels` and the encoder
    # hidden states are feature maps, not sequences, so the common shape checks do not apply.
    def test_hidden_states_output(self):
        def check_hidden_states_output(inputs_dict, config, model_class):
            model = model_class(config).to(torch_device).eval()

            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))

            feature_size = self.model_tester.image_size // self.model_tester.feat_strides[-1]
            encoder_hidden_states = outputs.encoder_hidden_states
            self.assertEqual(len(encoder_hidden_states), len(self.model_tester.encoder_in_channels) - 1)
            self.assertListEqual(list(encoder_hidden_states[1].shape[-2:]), [feature_size, feature_size])

            decoder_hidden_states = outputs.decoder_hidden_states
            self.assertEqual(len(decoder_hidden_states), self.model_tester.decoder_layers + 1)
            self.assertListEqual(
                list(decoder_hidden_states[0].shape[-2:]),
                [self.model_tester.num_queries, self.model_tester.d_model],
            )

        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

        for model_class in self.all_model_classes:
            inputs_dict["output_hidden_states"] = True
            check_hidden_states_output(inputs_dict, config, model_class)

            del inputs_dict["output_hidden_states"]
            config.output_hidden_states = True
            check_hidden_states_output(inputs_dict, config, model_class)

    # Same reason, plus the model returns more outputs than the common `correct_outlen` accounts for.
    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        inputs_dict["output_attentions"] = True

        for model_class in self.all_model_classes:
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))

            self.assertEqual(len(outputs.encoder_attentions), self.model_tester.encoder_layers)
            self.assertListEqual(
                list(outputs.encoder_attentions[0].shape[-3:]),
                [
                    self.model_tester.encoder_attention_heads,
                    self.model_tester.encoder_seq_length,
                    self.model_tester.encoder_seq_length,
                ],
            )

            self.assertEqual(len(outputs.decoder_attentions), self.model_tester.decoder_layers)
            self.assertListEqual(
                list(outputs.decoder_attentions[0].shape[-3:]),
                [
                    self.model_tester.decoder_attention_heads,
                    self.model_tester.num_queries,
                    self.model_tester.num_queries,
                ],
            )


@unittest.skip(reason="Weights will be published later")
@require_scipy
@require_torch
@require_vision
@slow
class PPDocLayoutV4ModelIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        model_path = "PaddlePaddle/PP-DocLayoutV4_safetensors"
        self.model = PPDocLayoutV4ForObjectDetection.from_pretrained(model_path).to(torch_device)
        self.image_processor = (
            PPDocLayoutV4ImageProcessor.from_pretrained(model_path) if is_vision_available() else None
        )
        img_url = url_to_local_path(
            "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/layout_demo.jpg"
        )
        self.image = load_image(img_url)

    def test_inference_object_detection_head(self):
        inputs = self.image_processor(images=self.image, return_tensors="pt").to(torch_device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        expected_shape_logits = torch.Size((1, 300, self.model.config.num_labels))
        logits_expectations = Expectations(
            {
                (None, None): [
                    [-4.2486, -4.8831, -4.7990],
                    [-3.8614, -5.4523, -3.9363],
                    [-8.9768, -6.3783, -4.0130],
                ]
            }
        )
        expected_logits = torch.tensor(logits_expectations.get_expectation()).to(torch_device)
        self.assertEqual(outputs.logits.shape, expected_shape_logits)
        torch.testing.assert_close(outputs.logits[0, :3, :3], expected_logits, rtol=2e-4, atol=2e-2)

        expected_shape_boxes = torch.Size((1, 300, self.model.config.num_coords))
        boxes_expectations = Expectations(
            {
                (None, None): [
                    [0.3712, 0.1785, 0.3311],
                    [0.3701, 0.4902, 0.3322],
                    [0.0732, 0.9699, 0.4911],
                ]
            }
        )
        expected_boxes = torch.tensor(boxes_expectations.get_expectation()).to(torch_device)
        self.assertEqual(outputs.pred_boxes.shape, expected_shape_boxes)
        torch.testing.assert_close(outputs.pred_boxes[0, :3, :3], expected_boxes, rtol=2e-4, atol=2e-2)

        expected_shape_order_logits = torch.Size((1, 300, 300))
        self.assertEqual(outputs.relative_order_logits.shape, expected_shape_order_logits)
        self.assertEqual(outputs.successor_order_logits.shape, expected_shape_order_logits)
        relative_order_expectations = Expectations(
            {
                (None, None): [
                    [0.0000, 29.3936, 26.5176],
                    [-29.3936, 0.0000, 30.0546],
                    [-26.5176, -30.0546, 0.0000],
                ]
            }
        )
        expected_relative_order_logits = torch.tensor(relative_order_expectations.get_expectation()).to(torch_device)
        torch.testing.assert_close(
            outputs.relative_order_logits[0, :3, :3], expected_relative_order_logits, rtol=2e-2, atol=2e-2
        )

        # verify postprocessing
        results = self.image_processor.post_process_object_detection(
            outputs, threshold=0.5, target_sizes=[self.image.size[::-1]]
        )[0]

        scores_expectations = Expectations(
            {
                (None, None): [
                    0.9914,
                    0.9833,
                    0.9937,
                    0.9787,
                    0.9913,
                    0.9908,
                    0.9843,
                    0.9692,
                    0.9722,
                    0.5507,
                    0.7776,
                    0.9810,
                    0.9695,
                ]
            }
        )
        expected_scores = torch.tensor(scores_expectations.get_expectation()).to(torch_device)
        torch.testing.assert_close(results["scores"], expected_scores, rtol=2e-2, atol=2e-2)

        expected_labels = [22, 17, 22, 22, 22, 22, 22, 22, 22, 22, 10, 16, 8]
        self.assertSequenceEqual(results["labels"].tolist(), expected_labels)

        # Results come back sorted by reading order, which the model resolves into a single chain here.
        self.assertSequenceEqual(results["order_seq"].tolist(), list(range(13)))

        slice_boxes_expectations = Expectations(
            {
                (None, None): [
                    [334.5687, 182.0230, 893.1158, 652.7181],
                    [337.3473, 683.4015, 868.3945, 797.3905],
                    [334.7218, 841.7142, 889.7272, 1451.6581],
                    [920.9368, 183.3390, 1477.1572, 463.4896],
                ]
            }
        )
        expected_slice_boxes = torch.tensor(slice_boxes_expectations.get_expectation()).to(torch_device)
        torch.testing.assert_close(results["boxes"][:4], expected_slice_boxes, rtol=2e-2, atol=2e-2)

        # Unlike PP-DocLayoutV3 the polygon is always the four regressed corners, in TL, TR, BR, BL order.
        polygon_points_expectations = Expectations(
            {
                (None, None): [
                    [334.5687, 182.0230],
                    [893.0937, 182.3383],
                    [893.1158, 652.7181],
                    [334.8837, 652.4763],
                ]
            }
        )
        expected_polygon_points = torch.tensor(polygon_points_expectations.get_expectation()).to(torch_device)
        self.assertEqual(results["polygon_points"].shape, torch.Size((13, 4, 2)))
        torch.testing.assert_close(results["polygon_points"][0], expected_polygon_points, rtol=2e-2, atol=2e-2)

    def test_inference_page_geometry(self):
        inputs = self.image_processor(images=self.image, return_tensors="pt").to(torch_device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.image_processor.post_process_object_detection(
            outputs, threshold=0.5, target_sizes=[self.image.size[::-1]]
        )[0]

        # Paddle reference geometry for the same document; allow the interpolation difference between backends.
        expected_warp = torch.tensor([[-0.0528717, 0.9999689, 0.0729437, 0.0023888, 0.0047123]], device=torch_device)
        torch.testing.assert_close(outputs.warp_params, expected_warp, rtol=0, atol=0.002)
        torch.testing.assert_close(results["warp_params"], outputs.warp_params[0])
        empty = self.image_processor.post_process_object_detection(
            outputs, threshold=1.0, target_sizes=[self.image.size[::-1]]
        )[0]
        self.assertEqual(len(empty["scores"]), 0)
        torch.testing.assert_close(empty["warp_params"], outputs.warp_params[0])
