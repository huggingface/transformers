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
"""Testing suite for the PyTorch Co-DETR model."""

import copy
import tempfile
import unittest

from transformers import CoDetrConfig, CoDetrViTConfig, is_torch_available, is_vision_available
from transformers.testing_utils import require_torch, require_vision, slow, torch_device

from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, floats_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import CoDetrForObjectDetection, CoDetrModel
    from transformers.models.co_detr.convert_co_detr_to_hf import convert_state_dict
    from transformers.models.co_detr.modeling_co_detr import (
        CoDetrViTModel,
        build_rotary_embedding,
        gen_sine_embed_for_position,
        rotate_half,
    )


if is_vision_available():
    from PIL import Image

    from transformers import CoDetrImageProcessor

CHECKPOINT = "omkar334/co-detr-vit-large-coco-hf"  # TODO: move to the official org once the weights are transferred


def get_tiny_config(**kwargs):
    backbone_config = CoDetrViTConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=48,
        pretrain_image_size=64,
        window_size=4,
        window_block_indices=[0, 1, 2],
    )
    config_kwargs = {
        "backbone_config": backbone_config,
        "d_model": 32,
        "num_queries": 20,
        "encoder_layers": 2,
        "decoder_layers": 2,
        "encoder_ffn_dim": 64,
        "decoder_ffn_dim": 64,
        "encoder_attention_heads": 4,
        "decoder_attention_heads": 4,
        "encoder_n_points": 2,
        "decoder_n_points": 2,
        "num_labels": 3,
    }
    config_kwargs.update(kwargs)
    return CoDetrConfig(**config_kwargs)


class CoDetrModelTester(ModelTesterConfigMixin):
    defaults = {}
    small_config_overrides = {
        "batch_size": 2,
        "is_training": False,
        "image_size": 96,
        "num_channels": 3,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_queries": 20,
        "num_labels": 3,
        "num_feature_levels": 5,
        "encoder_n_points": 2,
        "decoder_n_points": 2,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        # sequence length of the flattened multi-scale feature maps (strides 4, 8, 16, 32, 64 of the input image)
        base = values["image_size"] // 16  # stride 16 map of the ViT
        sizes = [base * 4, base * 2, base, (base + 1) // 2, (((base + 1) // 2) + 1) // 2]
        values["encoder_seq_length"] = sum(size**2 for size in sizes)
        values["decoder_seq_length"] = values["num_queries"]
        return values

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)

    def get_config(self):
        return get_tiny_config(num_labels=self.num_labels, num_queries=self.num_queries)

    def prepare_config_and_inputs(self):
        pixel_values = floats_tensor([self.batch_size, self.num_channels, self.image_size, self.image_size])
        pixel_mask = torch.ones([self.batch_size, self.image_size, self.image_size], device=torch_device)
        return self.get_config(), pixel_values, pixel_mask

    def prepare_config_and_inputs_for_common(self):
        config, pixel_values, pixel_mask = self.prepare_config_and_inputs()
        return config, {"pixel_values": pixel_values, "pixel_mask": pixel_mask}

    def create_and_check_model(self, config, pixel_values, pixel_mask):
        model = CoDetrModel(config=config).to(torch_device).eval()
        result = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        result = model(pixel_values)
        self.parent.assertEqual(
            result.last_hidden_state.shape, (self.batch_size, self.num_queries, config.hidden_size)
        )

    def create_and_check_object_detection_head_model(self, config, pixel_values, pixel_mask):
        model = CoDetrForObjectDetection(config=config).to(torch_device).eval()
        result = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.num_queries, self.num_labels))
        self.parent.assertEqual(result.pred_boxes.shape, (self.batch_size, self.num_queries, 4))


@require_torch
class CoDetrCommonModelTest(ModelTesterMixin, PipelineTesterMixin, unittest.TestCase):
    model_tester_class = CoDetrModelTester
    all_model_classes = (CoDetrModel, CoDetrForObjectDetection) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"image-feature-extraction": CoDetrModel, "object-detection": CoDetrForObjectDetection}
        if is_torch_available()
        else {}
    )
    is_encoder_decoder = True
    test_missing_keys = False

    def setUp(self):
        self.model_tester = CoDetrModelTester(self)
        self.config_tester = ConfigTester(
            self,
            config_class=CoDetrConfig,
            has_text_modality=False,
            common_properties=["hidden_size", "num_attention_heads"],
        )

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_object_detection_head_model(self):
        self.model_tester.create_and_check_object_detection_head_model(*self.model_tester.prepare_config_and_inputs())

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        tester = self.model_tester
        for model_class in self.all_model_classes:
            for use_kwarg in (True, False):
                inputs = dict(inputs_dict)
                model_config = copy.deepcopy(config)
                if use_kwarg:
                    inputs["output_attentions"] = True
                else:  # check that `output_attentions` also works using the config
                    model_config.output_attentions = True
                model = model_class._from_config(model_config, attn_implementation="eager").to(torch_device).eval()
                with torch.no_grad():
                    outputs = model(**self._prepare_for_class(inputs, model_class))

                # deformable attention weights: (batch, queries, heads, levels, points) -> last 3 dims checked
                encoder_attentions = outputs.encoder_attentions
                self.assertEqual(len(encoder_attentions), tester.num_hidden_layers)
                self.assertListEqual(
                    list(encoder_attentions[0].shape[-3:]),
                    [tester.num_attention_heads, tester.num_feature_levels, tester.encoder_n_points],
                )
                # self-attention of the decoder is a regular attention over the queries
                decoder_attentions = outputs.decoder_attentions
                self.assertEqual(len(decoder_attentions), tester.num_hidden_layers)
                self.assertListEqual(
                    list(decoder_attentions[0].shape[-3:]),
                    [tester.num_attention_heads, tester.num_queries, tester.num_queries],
                )
                cross_attentions = outputs.cross_attentions
                self.assertEqual(len(cross_attentions), tester.num_hidden_layers)
                self.assertListEqual(
                    list(cross_attentions[0].shape[-3:]),
                    [tester.num_attention_heads, tester.num_feature_levels, tester.decoder_n_points],
                )

    def test_retain_grad_hidden_states_attentions(self):
        # no retain_grad on `decoder_hidden_states`: the (learned) queries don't require grad as input of the decoder
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.output_hidden_states = True
        config.output_attentions = True

        model = self.all_model_classes[0](config).to(torch_device)
        outputs = model(**self._prepare_for_class(inputs_dict, self.all_model_classes[0]))

        # `last_hidden_state` is the second item (after `init_reference_points`)
        output = outputs[1]
        tensors = [
            outputs.encoder_hidden_states[0],
            outputs.encoder_attentions[0],
            outputs.decoder_attentions[0],
            outputs.cross_attentions[0],
        ]
        for tensor in tensors:
            tensor.retain_grad()
        output.flatten()[0].backward(retain_graph=True)
        for tensor in tensors:
            self.assertIsNotNone(tensor.grad)

    @unittest.skip(reason="Co-DETR does not use inputs_embeds")
    def test_inputs_embeds(self):
        pass

    @unittest.skip(reason="Co-DETR does not use inputs_embeds")
    def test_inputs_embeds_matches_input_ids(self):
        pass

    @unittest.skip(reason="Co-DETR does not have a token embedding matrix to resize")
    def test_resize_tokens_embeddings(self):
        pass

    @unittest.skip(reason="Co-DETR does not have a token embedding matrix")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(reason="Co-DETR does not use feed forward chunking")
    def test_feed_forward_chunking(self):
        pass


@require_torch
class CoDetrModelTest(unittest.TestCase):
    batch_size = 2
    image_size = 96  # not a multiple of 64 on purpose: exercises window padding and interpolated position embeddings

    def get_inputs(self, batch_size=None, height=None, width=None):
        torch.manual_seed(0)
        batch_size = batch_size or self.batch_size
        return torch.randn(batch_size, 3, height or self.image_size, width or self.image_size, device=torch_device)

    def get_model(self, **kwargs):
        torch.manual_seed(0)
        return CoDetrForObjectDetection(get_tiny_config(**kwargs)).to(torch_device).eval()

    def test_config(self):
        ConfigTester(self, config_class=CoDetrConfig, has_text_modality=False).run_common_tests()
        config = CoDetrConfig()
        self.assertEqual(config.backbone_config.model_type, "co_detr_vit")
        self.assertEqual(config.num_queries, 1500)
        self.assertEqual(config.backbone_config.window_block_indices, [i for i in range(24) if i % 4 != 3])

    def test_forward_shapes(self):
        model = self.get_model()
        pixel_values = self.get_inputs()
        with torch.no_grad():
            outputs = model(pixel_values)
        config = model.config
        self.assertEqual(outputs.logits.shape, (self.batch_size, config.num_queries, config.num_labels))
        self.assertEqual(outputs.pred_boxes.shape, (self.batch_size, config.num_queries, 4))
        self.assertEqual(
            outputs.intermediate_hidden_states.shape,
            (self.batch_size, config.decoder_layers, config.num_queries, config.d_model),
        )
        self.assertEqual(
            outputs.intermediate_reference_points.shape,
            (self.batch_size, config.decoder_layers, config.num_queries, 4),
        )
        self.assertTrue(((outputs.pred_boxes >= 0) & (outputs.pred_boxes <= 1)).all())
        self.assertTrue(torch.isfinite(outputs.logits).all())

    def test_batch_independent_and_deterministic(self):
        model = self.get_model()
        pixel_values = self.get_inputs()
        with torch.no_grad():
            batched = model(pixel_values)
            single = model(pixel_values[:1])
            again = model(pixel_values)
        torch.testing.assert_close(batched.logits[:1], single.logits, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(batched.pred_boxes[:1], single.pred_boxes, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(batched.logits, again.logits)

    def test_pixel_mask_default_matches_ones(self):
        model = self.get_model()
        pixel_values = self.get_inputs()
        mask = torch.ones(self.batch_size, self.image_size, self.image_size, dtype=torch.long, device=torch_device)
        with torch.no_grad():
            default = model(pixel_values)
            explicit = model(pixel_values, pixel_mask=mask)
        torch.testing.assert_close(default.logits, explicit.logits)

    def test_pixel_mask_changes_valid_region_outputs_only_through_padding(self):
        """Padding with a mask must change the output vs. treating the padded canvas as a real image."""
        model = self.get_model()
        pixel_values = self.get_inputs(batch_size=1, height=96, width=128)
        mask = torch.ones(1, 96, 128, dtype=torch.long, device=torch_device)
        mask[:, :, 96:] = 0
        pixel_values[..., 96:] = 0
        with torch.no_grad():
            masked = model(pixel_values, pixel_mask=mask)
            unmasked = model(pixel_values)
        self.assertEqual(masked.logits.shape, unmasked.logits.shape)
        self.assertFalse(torch.allclose(masked.logits, unmasked.logits))
        self.assertTrue(torch.isfinite(masked.logits).all())

    def test_save_load_roundtrip(self):
        model = self.get_model()
        pixel_values = self.get_inputs(batch_size=1)
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            loaded = CoDetrForObjectDetection.from_pretrained(tmp).to(torch_device).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(pixel_values).logits, loaded(pixel_values).logits)

    def test_base_model_matches_head_model(self):
        model = self.get_model()
        base = CoDetrModel(model.config).to(torch_device).eval()
        base.load_state_dict(model.model.state_dict())
        pixel_values = self.get_inputs(batch_size=1)
        with torch.no_grad():
            torch.testing.assert_close(
                base(pixel_values).last_hidden_state, model(pixel_values).last_hidden_state, rtol=1e-5, atol=1e-5
            )

    def test_two_stage_selection_is_topk_of_encoder_scores(self):
        model = self.get_model()
        with torch.no_grad():
            outputs = model(self.get_inputs(batch_size=1))
        scores = outputs.enc_outputs_class.max(-1)[0][0]
        # selected proposals are returned sorted by decreasing score
        self.assertTrue((scores[:-1] >= scores[1:]).all())
        torch.testing.assert_close(outputs.init_reference_points, outputs.enc_outputs_coord_logits.sigmoid())

    def test_backbone_feature_map_resolution(self):
        backbone = CoDetrViTModel(get_tiny_config().backbone_config).to(torch_device).eval()
        with torch.no_grad():
            feature_map = backbone(self.get_inputs(height=96, width=128)).last_hidden_state
        self.assertEqual(feature_map.shape, (self.batch_size, 32, 6, 8))

    def test_window_and_global_attention_blocks(self):
        backbone = CoDetrViTModel(get_tiny_config().backbone_config)
        self.assertEqual([layer.window_size for layer in backbone.layers], [4, 4, 4, 0])

    def test_rotary_embedding_properties(self):
        cos, sin = build_rotary_embedding(6, 8, 64, 16, 10000.0, torch.device("cpu"))
        self.assertEqual(cos.shape, (48, 64))
        torch.testing.assert_close(cos**2 + sin**2, torch.ones_like(cos))
        # position (0, 0) is not rotated
        torch.testing.assert_close(cos[0], torch.ones(64))
        torch.testing.assert_close(sin[0], torch.zeros(64))
        # rotate_half is a 90 degree rotation of consecutive pairs: applying it twice negates the input
        x = torch.randn(2, 4, 64)
        torch.testing.assert_close(rotate_half(rotate_half(x)), -x)

    def test_box_sine_embedding_shape(self):
        embedding = gen_sine_embed_for_position(torch.rand(2, 5, 4), 16)
        self.assertEqual(embedding.shape, (2, 5, 64))

    def test_convert_state_dict_rules(self):
        """Original keys that exercise the non-trivial rules: dropped keys, packed q/k/v and Sequential indices."""
        hf_keys = set(CoDetrForObjectDetection(get_tiny_config()).state_dict())
        original = {
            "backbone.blocks.0.attn.q_bias": torch.zeros(4),
            "backbone.blocks.0.attn.rope.freqs_cos": torch.zeros(2),
            "ema_backbone_blocks_0_attn_q_bias": torch.zeros(4),
            "rpn_head.rpn_cls.weight": torch.zeros(1),
            "neck.p3.1.weight": torch.zeros(1),
            "neck.p3.2.bias": torch.zeros(1),
            "neck.p6.7.weight": torch.zeros(1),
            "query_head.transformer.decoder.layers.0.attentions.0.attn.in_proj_weight": torch.arange(12.0).view(12, 1),
            "query_head.transformer.decoder.layers.0.attentions.0.attn.in_proj_bias": torch.arange(12.0),
            "query_head.reg_branches.2.4.weight": torch.zeros(1),
            "query_head.transformer.decoder.ref_point_head.2.bias": torch.zeros(1),
        }
        converted = convert_state_dict(original)
        self.assertEqual(
            set(converted),
            {
                "model.backbone.layers.0.attention.q_proj.bias",
                "model.neck.stages.1.layers.1.convolution.weight",
                "model.neck.stages.1.layers.1.normalization.bias",
                "model.neck.stages.4.layers.3.convolution.weight",
                "model.decoder.layers.0.self_attn.q_proj.weight",
                "model.decoder.layers.0.self_attn.k_proj.weight",
                "model.decoder.layers.0.self_attn.v_proj.weight",
                "model.decoder.layers.0.self_attn.q_proj.bias",
                "model.decoder.layers.0.self_attn.k_proj.bias",
                "model.decoder.layers.0.self_attn.v_proj.bias",
                "model.bbox_embed.2.layers.2.weight",
                "model.decoder.ref_point_head.layers.1.bias",
            },
        )
        # every converted key must be a real parameter of the model
        self.assertTrue(set(converted).issubset(hf_keys), set(converted) - hf_keys)
        torch.testing.assert_close(converted["model.decoder.layers.0.self_attn.k_proj.bias"], torch.arange(4.0, 8.0))
        with self.assertRaises(ValueError):
            convert_state_dict({"some.unknown.key": torch.zeros(1)})


@require_torch
@require_vision
@slow
class CoDetrModelIntegrationTest(unittest.TestCase):
    def test_inference_object_detection_head(self):
        # two cats, two remotes and a couch; values obtained with the converted original checkpoint
        image = Image.open("./tests/fixtures/tests_samples/COCO/000000039769.png")
        # smaller scale than the default (1280, 2048) to keep the test light
        image_processor = CoDetrImageProcessor(size={"shortest_edge": 640, "longest_edge": 1024})
        model = CoDetrForObjectDetection.from_pretrained(CHECKPOINT).to(torch_device).eval()

        inputs = image_processor(images=image, return_tensors="pt").to(torch_device)
        self.assertEqual(tuple(inputs["pixel_values"].shape), (1, 3, 640, 864))
        with torch.no_grad():
            outputs = model(**inputs)

        self.assertEqual(outputs.logits.shape, (1, 1500, 80))
        results = image_processor.post_process_object_detection(
            outputs, threshold=0.5, target_sizes=[image.size[::-1]]
        )[0]
        self.assertEqual(results["labels"].tolist(), [15, 15, 65, 65, 57])
        torch.testing.assert_close(
            results["scores"].cpu(), torch.tensor([0.882, 0.868, 0.836, 0.826, 0.753]), rtol=0, atol=1e-2
        )
        expected_boxes = torch.tensor(
            [
                [346.3, 24.9, 639.9, 372.6],
                [11.2, 54.3, 316.8, 473.3],
                [40.1, 73.6, 175.5, 117.2],
                [333.5, 76.9, 370.3, 187.3],
                [0.4, 1.1, 639.8, 474.3],
            ]
        )
        torch.testing.assert_close(results["boxes"].cpu(), expected_boxes, rtol=0, atol=1.0)
