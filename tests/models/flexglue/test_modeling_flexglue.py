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
import unittest
from functools import cached_property

from datasets import load_dataset

from transformers import FlexGlueConfig
from transformers.testing_utils import (
    Expectations,
    require_torch,
    require_vision,
    slow,
    torch_device,
)
from transformers.utils import is_torch_available, is_vision_available

from ..._helpers import floats_tensor
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin


if is_torch_available():
    import torch

    from transformers import FlexGlueForKeypointMatching, FlexGlueImageProcessor, FlexGlueModel

if is_vision_available():
    from transformers import AutoImageProcessor


class FlexGlueModelTester(ModelTesterConfigMixin):
    defaults = {}
    small_config_overrides = {
        "batch_size": 2,
        "image_height": 64,  # needs to be a multiple of the backbone stride (32)
        "image_width": 96,
        "num_keypoints": 12,
        "backbone_depths": [1, 1, 1, 1],
        "backbone_hidden_sizes": [8, 16, 16, 32],
        "neck_hidden_size": 32,
        "feature_dim": 16,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "search_dim": 8,
        "offset_hidden_size": 16,
        "offset_num_bins": 4,
        "max_num_samples": 40,
        "is_training": False,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)

    def prepare_config_and_inputs(self):
        pixel_values = floats_tensor([self.batch_size, 2, 3, self.image_height, self.image_width])
        # keypoints inside the images, so that the matches of the common tests are deterministic
        keypoints = floats_tensor([self.batch_size, 2, self.num_keypoints, 2], scale=0.8) + 0.1
        config = self.get_config()
        return config, pixel_values, keypoints

    def get_config(self):
        return FlexGlueConfig(
            backbone_config={
                "model_type": "dinov3_convnext",
                "depths": self.backbone_depths,
                "hidden_sizes": self.backbone_hidden_sizes,
                "out_features": ["stage1", "stage2", "stage3", "stage4"],
            },
            neck_hidden_size=self.neck_hidden_size,
            feature_dim=self.feature_dim,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            search_dim=self.search_dim,
            offset_hidden_size=self.offset_hidden_size,
            offset_num_bins=self.offset_num_bins,
            max_num_samples=self.max_num_samples,
            # thresholds off, so that the outputs of the common tests are continuous in the inputs
            filter_threshold=0.0,
            max_distance_px=None,
        )

    def create_and_check_model(self, config, pixel_values, keypoints):
        model = FlexGlueForKeypointMatching(config=config)
        model.to(torch_device)
        model.eval()
        with torch.no_grad():
            result = model(pixel_values)
        grid_height = self.image_height // config.coarse_stride
        grid_width = self.image_width // config.coarse_stride
        num_matches = min(config.max_num_samples, 2 * grid_height * grid_width)
        self.parent.assertEqual(result.keypoints.shape, (self.batch_size, 2, num_matches, 2))
        self.parent.assertEqual(result.matches.shape, (self.batch_size, 2, num_matches))
        self.parent.assertEqual(result.matching_scores.shape, (self.batch_size, 2, num_matches))
        self.parent.assertEqual(result.covisibility_score.shape, (self.batch_size,))
        self.parent.assertEqual(result.dense_correspondences.shape, (self.batch_size, 2, grid_height, grid_width, 2))
        self.parent.assertEqual(result.dense_confidence.shape, (self.batch_size, 2, grid_height, grid_width))
        # sampled points match their k-th counterpart in the other image
        valid = result.matches[:, 0] > -1
        indices = torch.arange(num_matches, device=torch_device).expand(self.batch_size, -1)
        self.parent.assertTrue(torch.equal(result.matches[:, 0][valid], indices[valid]))

    def create_and_check_model_with_keypoints(self, config, pixel_values, keypoints):
        model = FlexGlueForKeypointMatching(config=config)
        model.to(torch_device)
        model.eval()
        with torch.no_grad():
            result = model(pixel_values, keypoints=keypoints)
        # the keypoints of both images, concatenated with their correspondences in the other image
        num_matches = 2 * self.num_keypoints
        self.parent.assertEqual(result.keypoints.shape, (self.batch_size, 2, num_matches, 2))
        self.parent.assertEqual(result.matches.shape, (self.batch_size, 2, num_matches))
        torch.testing.assert_close(result.keypoints[:, 0, : self.num_keypoints], keypoints[:, 0])
        torch.testing.assert_close(result.keypoints[:, 1, self.num_keypoints :], keypoints[:, 1])
        self.parent.assertIsNone(result.dense_correspondences)

        model.config.sparse_matching = True
        with torch.no_grad():
            result = model(pixel_values, keypoints=keypoints)
        # the input keypoints, matched with mutual nearest neighbors
        self.parent.assertEqual(result.keypoints.shape, (self.batch_size, 2, self.num_keypoints, 2))
        self.parent.assertEqual(result.matches.shape, (self.batch_size, 2, self.num_keypoints))
        torch.testing.assert_close(result.keypoints, keypoints)
        matches0, matches1 = result.matches[:, 0], result.matches[:, 1]
        valid = matches0 >= 0
        self.parent.assertTrue(valid.any())
        indices = torch.arange(self.num_keypoints, device=matches0.device).expand_as(matches0)
        torch.testing.assert_close(matches1.gather(1, matches0.clamp_min(0))[valid], indices[valid])

    def create_and_check_model_with_keypoints_mask(self, config, pixel_values, keypoints):
        model = FlexGlueForKeypointMatching(config=config)
        model.to(torch_device)
        model.eval()
        # the last keypoints of the first image are padding
        keypoints_mask = torch.ones(keypoints.shape[:-1], dtype=torch.bool, device=torch_device)
        keypoints_mask[:, 0, -3:] = False
        with torch.no_grad():
            result = model(pixel_values, keypoints=keypoints, keypoints_mask=keypoints_mask)
        # the masked keypoints are unmatched, so the default mode needs no mask
        masked = torch.cat([keypoints_mask[:, 0], keypoints_mask[:, 1]], -1)[:, None].expand(-1, 2, -1)
        self.parent.assertTrue((result.mask == 1).all())
        self.parent.assertTrue((result.matches[~masked] == -1).all())
        self.parent.assertTrue((result.matching_scores[~masked] == 0).all())

        # post-processing pairs each point with its own correspondence
        image_processor = FlexGlueImageProcessor()
        target_sizes = [[(self.image_height, self.image_width)] * 2] * self.batch_size
        processed = image_processor.post_process_keypoint_matching(result, target_sizes, threshold=0.0)
        size = torch.tensor([self.image_width, self.image_height], device=torch_device)
        for batch_index, processed_pair in enumerate(processed):
            valid = result.matches[batch_index, 0] > -1
            expected = (result.keypoints[batch_index, :, valid] * size).to(torch.int32)
            self.parent.assertTrue(torch.equal(processed_pair["keypoints0"], expected[0]))
            self.parent.assertTrue(torch.equal(processed_pair["keypoints1"], expected[1]))

        # keypoints in the first image only: their predicted correspondences in the second image
        keypoints_mask[:, 1] = False
        with torch.no_grad():
            result = model(pixel_values, keypoints=keypoints, keypoints_mask=keypoints_mask)
        self.parent.assertTrue((result.matches[:, :, self.num_keypoints - 3 :] == -1).all())
        self.parent.assertTrue((result.matches[:, :, : self.num_keypoints - 3] > -1).all())

        model.config.sparse_matching = True
        with torch.no_grad():
            result = model(pixel_values, keypoints=keypoints, keypoints_mask=keypoints_mask)
        self.parent.assertTrue((result.mask == 1).all())
        self.parent.assertTrue((result.matches == -1).all())

        # Only the last target is valid. Its match still indexes the original keypoints.
        keypoints_mask[:, 1, -1] = True
        with torch.no_grad():
            result = model(pixel_values, keypoints=keypoints, keypoints_mask=keypoints_mask)
        processed = image_processor.post_process_keypoint_matching(result, target_sizes)
        for batch_index, pair in enumerate(processed):
            expected = (result.keypoints[batch_index, 1, -1:] * size).to(torch.int32)
            torch.testing.assert_close(pair["keypoints1"], expected)

    def prepare_config_and_inputs_for_common(self):
        config, pixel_values, keypoints = self.prepare_config_and_inputs()
        inputs_dict = {"pixel_values": pixel_values, "keypoints": keypoints}
        return config, inputs_dict


@require_torch
class FlexGlueModelTest(ModelTesterMixin, unittest.TestCase):
    model_tester_class = FlexGlueModelTester
    all_model_classes = (FlexGlueModel, FlexGlueForKeypointMatching) if is_torch_available() else ()

    test_resize_embeddings = False
    has_attentions = True

    def setUp(self):
        self.model_tester = FlexGlueModelTester(self)
        self.config_tester = ConfigTester(self, config_class=FlexGlueConfig, has_text_modality=False)

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)
        if model_class is FlexGlueModel:
            inputs_dict.pop("keypoints", None)
        return inputs_dict

    def test_config(self):
        self.config_tester.run_common_tests()

    @unittest.skip(reason="FlexGlue does not support input and output embeddings")
    def test_model_get_set_embeddings(self):
        pass

    def test_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model(*config_and_inputs)

    def test_model_with_keypoints(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model_with_keypoints(*config_and_inputs)

    def test_model_cast_to_bfloat16(self):
        # casting after loading puts the match heads in bf16 too, the features must follow their dtype
        config, pixel_values, keypoints = self.model_tester.prepare_config_and_inputs()
        model = FlexGlueForKeypointMatching(config).to(torch_device).eval().to(torch.bfloat16)
        with torch.no_grad():
            result = model(pixel_values.to(torch.bfloat16), keypoints=keypoints)
            self.assertTrue(result.matching_scores.isfinite().all())
            model.config.sparse_matching = True
            sparse = model(pixel_values.to(torch.bfloat16), keypoints=keypoints)
        # the coordinates stay in fp32: the matches index the input keypoints, which are returned unchanged
        torch.testing.assert_close(sparse.keypoints, keypoints)

    def test_model_with_keypoints_mask(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model_with_keypoints_mask(*config_and_inputs)

    def test_hidden_states_output(self):
        def check_hidden_states_output(inputs_dict, config, model_class):
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            hidden_states = outputs.hidden_states
            # the input tokens and the output of each layer
            self.assertEqual(len(hidden_states), self.model_tester.num_hidden_layers + 1)
            num_cells = (self.model_tester.image_height // 8) * (self.model_tester.image_width // 8)
            # all of them as tokens, the last one included
            for hidden_state in hidden_states:
                self.assertListEqual(
                    list(hidden_state.shape), [self.model_tester.batch_size * 2, num_cells, config.hidden_size]
                )

        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            # reset by the previous class, so that the argument alone is tested
            config.output_hidden_states = False
            inputs_dict["output_hidden_states"] = True
            check_hidden_states_output(inputs_dict, config, model_class)

            # check that output_hidden_states also work using config
            del inputs_dict["output_hidden_states"]
            config.output_hidden_states = True
            check_hidden_states_output(inputs_dict, config, model_class)

    def test_attention_outputs(self):
        def check_attention_output(inputs_dict, config, model_class):
            config._attn_implementation = "eager"
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            # one self attention and one cross attention per layer
            self.assertEqual(len(attentions), 2 * self.model_tester.num_hidden_layers)
            num_cells = (self.model_tester.image_height // 8) * (self.model_tester.image_width // 8)
            for attention in attentions:
                self.assertListEqual(
                    list(attention.shape[-3:]), [self.model_tester.num_attention_heads, num_cells, num_cells]
                )

        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            # reset by the previous class, so that the argument alone is tested
            config.output_attentions = False
            inputs_dict["output_attentions"] = True
            check_attention_output(inputs_dict, config, model_class)

            # check that output_attentions also work using config
            del inputs_dict["output_attentions"]
            config.output_attentions = True
            check_attention_output(inputs_dict, config, model_class)

    def test_forward_labels_should_be_none(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                model_inputs = self._prepare_for_class(inputs_dict, model_class)
                model_inputs["labels"] = torch.rand((128, 128))
                with self.assertRaises(ValueError):
                    model(**model_inputs)


def prepare_imgs():
    dataset = load_dataset("hf-internal-testing/image-matching-test-dataset", split="train")
    image0 = dataset[0]["image"]
    image1 = dataset[1]["image"]
    image2 = dataset[2]["image"]
    return [[image0, image1], [image2, image1]]


@require_torch
@require_vision
class FlexGlueModelIntegrationTest(unittest.TestCase):
    @cached_property
    def default_image_processor(self):
        return AutoImageProcessor.from_pretrained("ETH-CVG/flexglue") if is_vision_available() else None

    @cached_property
    def default_model(self):
        return FlexGlueForKeypointMatching.from_pretrained("ETH-CVG/flexglue").to(torch_device).eval()

    @slow
    def test_inference_dense(self):
        inputs = self.default_image_processor(images=prepare_imgs(), return_tensors="pt").to(torch_device)
        torch.manual_seed(0)
        with torch.no_grad():
            outputs = self.default_model(**inputs)

        self.assertEqual(outputs.matches.shape, (2, 2, 5000))
        self.assertEqual(outputs.dense_correspondences.shape, (2, 2, 64, 64, 2))

        expected_covisibility = Expectations({(None, None): [0.9993, 0.1188]}).get_expectation()
        expected_dense_correspondences = Expectations(
            {
                (None, None): [
                    [[0.2863, 0.4913], [0.3008, 0.4919], [0.3150, 0.4922]],
                    [[0.4076, 0.3770], [0.4197, 0.3762], [0.4320, 0.3753]],
                ]
            }
        ).get_expectation()
        expected_dense_confidence = Expectations(
            {(None, None): [[0.9952, 0.9894, 0.9707], [0.9822, 0.9752, 0.9902]]}
        ).get_expectation()
        expected_number_of_valid_cells = Expectations({(None, None): [1607, 1692]}).get_expectation()

        torch.testing.assert_close(
            outputs.covisibility_score,
            torch.tensor(expected_covisibility, device=torch_device),
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            outputs.dense_correspondences[:, 0, 32, 30:33],
            torch.tensor(expected_dense_correspondences, device=torch_device),
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            outputs.dense_confidence[:, 0, 32, 30:33],
            torch.tensor(expected_dense_confidence, device=torch_device),
            rtol=1e-3,
            atol=1e-3,
        )
        number_of_valid_cells = (outputs.dense_confidence > 0).flatten(1).sum(-1).tolist()
        for number, expected_number in zip(number_of_valid_cells, expected_number_of_valid_cells):
            self.assertTrue(abs(number - expected_number) < 20)

        # each valid sampled match pairs the center of a cell of one image with its dense correspondence in the other
        for batch_index in range(2):
            valid = outputs.matches[batch_index, 0] > -1
            points = outputs.keypoints[batch_index][:, valid]
            from_grid = []
            for image_index in range(2):
                cells = points[image_index] * 64 - 0.5
                is_center = (cells - cells.round()).abs().amax(-1) < 1e-3
                column, row = cells[is_center].round().long().unbind(-1)
                torch.testing.assert_close(
                    points[1 - image_index][is_center],
                    outputs.dense_correspondences[batch_index, image_index, row, column],
                )
                from_grid.append(is_center)
            self.assertTrue((from_grid[0] ^ from_grid[1]).all())

    @slow
    def test_inference_keypoints(self):
        inputs = self.default_image_processor(images=prepare_imgs(), return_tensors="pt").to(torch_device)
        # keypoints of the first image, and their correspondences in the second image from a reference dense run,
        # shifted by 1 pixel
        columns_and_rows = torch.tensor([[3, 1], [5, 1], [3, 2], [4, 2], [5, 2], [6, 2], [1, 3], [3, 3]])
        keypoints0 = (0.1 + columns_and_rows * 0.8 / 9).expand(2, -1, -1).to(torch_device)
        keypoints1 = torch.tensor(
            [
                [
                    [0.2231, 0.2026], [0.3876, 0.2111], [0.2128, 0.2821], [0.2994, 0.2868],
                    [0.3775, 0.2895], [0.4506, 0.2921], [0.0129, 0.3534], [0.2013, 0.3622],
                ],
                [
                    [0.3308, 0.2675], [0.4582, 0.2496], [0.3250, 0.2956], [0.3966, 0.2933],
                    [0.4598, 0.2832], [0.5316, 0.2714], [0.1830, 0.3333], [0.3215, 0.3269],
                ],
            ],
            device=torch_device,
        )  # fmt: skip
        keypoints = torch.stack([keypoints0, keypoints1], 1)

        with torch.no_grad():
            outputs = self.default_model(**inputs, keypoints=keypoints)

        self.assertEqual(outputs.matches.shape, (2, 2, 16))
        expected_number_of_matches = Expectations({(None, None): [10, 13]}).get_expectation()
        expected_matching_scores = Expectations(
            {
                (None, None): [
                    [0.0, 0.0, 0.8100, 0.4616, 0.9309, 0.6564, 0.0, 0.9874],
                    [0.9053, 0.1147, 0.0, 0.7475, 0.7761, 0.0, 0.3128, 0.9647],
                ]
            }
        ).get_expectation()
        number_of_matches = (outputs.matches[:, 0] > -1).sum(-1).tolist()
        self.assertListEqual(number_of_matches, expected_number_of_matches)
        torch.testing.assert_close(
            outputs.matching_scores[:, 0, :8],
            torch.tensor(expected_matching_scores, device=torch_device),
            rtol=1e-3,
            atol=1e-3,
        )
        # confident, but 7 pixels away from its keypoint after the cycle: rejected by the cycle check
        self.assertEqual(outputs.matches[1, 0, 2].item(), -1)

        # keypoints in the first image only: their predicted correspondences in the second image
        keypoints_mask = torch.ones(keypoints.shape[:-1], dtype=torch.bool, device=torch_device)
        keypoints_mask[:, 1] = False
        with torch.no_grad():
            outputs = self.default_model(**inputs, keypoints=keypoints, keypoints_mask=keypoints_mask)
        expected_number_of_matches = Expectations({(None, None): [5, 6]}).get_expectation()
        number_of_matches = (outputs.matches[:, 0] > -1).sum(-1).tolist()
        self.assertListEqual(number_of_matches, expected_number_of_matches)
        self.assertTrue((outputs.matches[:, :, 8:] == -1).all())
