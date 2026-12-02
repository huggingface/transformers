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

import tempfile
import unittest

from parameterized import parameterized

from transformers import AutoConfig, AutoModel, AutoModelForImageClassification, CctConfig
from transformers.testing_utils import require_torch, require_vision, slow, torch_device
from transformers.utils import is_torch_available

from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, floats_tensor, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch
    from torch import nn

    from transformers import CctForImageClassification, CctModel
    from transformers.models.cct.convert_cct_original_pytorch_checkpoint_to_pytorch import (
        MODEL_NAMES,
        convert_cct_checkpoint,
        convert_state_dict,
        get_cct_config,
    )


class CctModelTester(ModelTesterConfigMixin):
    defaults = {}
    small_config_overrides = {
        "batch_size": 2,
        "image_size": 16,
        "num_channels": 3,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 37,
        "is_training": True,
        "use_labels": True,
        "type_sequence_label_size": 10,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)
        self.seq_length = ((self.image_size + 1) // 2) ** 2

    def get_config(self):
        return CctConfig(
            image_size=self.image_size,
            num_channels=self.num_channels,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            num_conv_layers=1,
            conv_kernel_size=3,
            conv_stride=1,
            conv_padding=1,
            num_labels=self.type_sequence_label_size,
        )

    def prepare_config_and_inputs(self):
        config = self.get_config()
        pixels = floats_tensor([self.batch_size, self.num_channels, self.image_size, self.image_size])
        labels = ids_tensor([self.batch_size], self.type_sequence_label_size) if self.use_labels else None
        return config, pixels, labels

    def prepare_config_and_inputs_for_common(self):
        config, pixels, _ = self.prepare_config_and_inputs()
        return config, {"pixel_values": pixels}


@require_torch
class CctModelTest(ModelTesterMixin, PipelineTesterMixin, unittest.TestCase):
    model_tester_class = CctModelTester
    all_model_classes = (CctModel, CctForImageClassification) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"image-feature-extraction": CctModel, "image-classification": CctForImageClassification}
        if is_torch_available()
        else {}
    )
    test_resize_embeddings = False

    def setUp(self):
        self.model_tester = CctModelTester(self)
        self.config_tester = ConfigTester(self, config_class=CctConfig, has_text_modality=False, hidden_size=32)

    def test_config(self):
        self.config_tester.run_common_tests()

    @unittest.skip(reason="CCT accepts pixel_values rather than inputs_embeds")
    def test_inputs_embeds(self):
        pass

    def test_model_get_set_embeddings(self):
        config = self.model_tester.get_config()
        for cls in self.all_model_classes:
            model = cls(config)
            embeddings = model.get_input_embeddings()
            self.assertIsInstance(embeddings, nn.Module)
            model.set_input_embeddings(embeddings)
            self.assertIs(model.get_input_embeddings(), embeddings)
            self.assertIsNone(model.get_output_embeddings())

    def test_model(self):
        config, pixels, _ = self.model_tester.prepare_config_and_inputs()
        model = CctModel(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(pixels)
        self.assertEqual(outputs.last_hidden_state.shape, (2, self.model_tester.seq_length, 32))
        self.assertEqual(outputs.pooler_output.shape, (2, 32))
        weights = model.pooler.attention_pool(outputs.last_hidden_state).softmax(1)
        expected = (weights * outputs.last_hidden_state).sum(1)
        torch.testing.assert_close(outputs.pooler_output, expected)

    def test_for_image_classification(self):
        config, pixels, labels = self.model_tester.prepare_config_and_inputs()
        model = CctForImageClassification(config).to(torch_device)
        outputs = model(pixels, labels=labels)
        self.assertEqual(outputs.logits.shape, (2, 10))
        self.assertEqual(outputs.loss.ndim, 0)
        outputs.loss.backward()
        self.assertIsNotNone(model.cct.pooler.attention_pool.weight.grad)

    @parameterized.expand([("learnable",), ("sine",), ("none",)])
    def test_position_embeddings(self, positional_embedding):
        config, pixels, _ = self.model_tester.prepare_config_and_inputs()
        config.positional_embedding = positional_embedding
        model = CctModel(config).to(torch_device).eval()
        position = model.embeddings.position_embeddings
        if positional_embedding == "none":
            self.assertIsNone(position)
        else:
            self.assertEqual(position.requires_grad, positional_embedding == "learnable")
            if positional_embedding == "sine":
                expected = torch.tensor([0.0, 1.0, 0.0, 1.0], device=torch_device)
                torch.testing.assert_close(position[0, 0, :4], expected)
                self.assertNotEqual(position[0, 1, 0].item(), 0)
        with torch.no_grad():
            original = model(pixels).last_hidden_state
            interpolated = model(pixels, interpolate_pos_encoding=True).last_hidden_state
            torch.testing.assert_close(original, interpolated)
            other = torch.randn(2, 3, 20, 24, device=torch_device)
            resized = model(other, interpolate_pos_encoding=True)
        self.assertEqual(resized.last_hidden_state.shape, (2, 120, 32))
        if position is not None:
            with self.assertRaisesRegex(ValueError, "interpolate_pos_encoding"):
                model(other)
        else:
            self.assertEqual(model(other).last_hidden_state.shape, (2, 120, 32))

    def test_rectangular_and_multistage_tokenizer(self):
        config = self.model_tester.get_config()
        config.image_size = [20, 28]
        config.num_conv_layers = 2
        model = CctModel(config).to(torch_device).eval()
        pixels = torch.randn(2, 3, 20, 28, device=torch_device)
        self.assertEqual(model(pixels).last_hidden_state.shape, (2, 35, 32))
        self.assertEqual(model.embeddings.patch_embeddings.grid_size, (5, 7))

    def test_auto_classes_and_save_load(self):
        config, pixels, _ = self.model_tester.prepare_config_and_inputs()
        self.assertIsInstance(AutoConfig.for_model("cct"), CctConfig)
        self.assertIsInstance(AutoModel.from_config(config), CctModel)
        model = AutoModelForImageClassification.from_config(config).to(torch_device).eval()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = AutoModelForImageClassification.from_pretrained(directory).to(torch_device).eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(pixels).logits, model(pixels).logits)

    def test_checkpoint_key_conversion(self):
        config = self.model_tester.get_config()
        qkv = torch.arange(3 * 32 * 32).reshape(96, 32).float()
        converted = convert_state_dict({"module.classifier.blocks.0.self_attn.qkv.weight": qkv}, config)
        for i, name in enumerate(("q_proj", "k_proj", "v_proj")):
            torch.testing.assert_close(converted[f"cct.layers.0.attention.{name}.weight"], qkv[i * 32 : (i + 1) * 32])
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            convert_state_dict({"unknown.weight": qkv}, config)
        with self.assertRaisesRegex(ValueError, "Unexpected fused"):
            convert_state_dict({"classifier.blocks.0.self_attn.qkv.weight": qkv[:32]}, config)

    def test_released_checkpoint_configs(self):
        for name in MODEL_NAMES:
            config = get_cct_config(name)
            self.assertIn(config.num_labels, (10, 100, 102, 1000))
            self.assertEqual(config.hidden_size % config.num_attention_heads, 0)

    def test_invalid_config_and_input(self):
        with self.assertRaisesRegex(ValueError, "positional_embedding"):
            CctConfig(positional_embedding="invalid")
        config = self.model_tester.get_config()
        model = CctModel(config).to(torch_device)
        with self.assertRaisesRegex(ValueError, "channels"):
            model(torch.randn(2, 1, 16, 16, device=torch_device))

    @require_vision
    def test_local_image_classification_pipeline(self):
        from PIL import Image

        from transformers import AutoImageProcessor, BitImageProcessor, pipeline

        config = self.model_tester.get_config()
        model = CctForImageClassification(config).eval()
        processor = BitImageProcessor(size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16})
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            processor.save_pretrained(directory)
            restored_processor = AutoImageProcessor.from_pretrained(directory)
            classifier = pipeline(
                "image-classification", model=directory, image_processor=restored_processor, device="cpu"
            )
            predictions = classifier(Image.new("RGB", (24, 20), (20, 80, 140)), top_k=2)
        self.assertEqual(len(predictions), 2)
        self.assertIn(predictions[0]["label"], config.label2id)
        self.assertGreaterEqual(predictions[0]["score"], predictions[1]["score"])


@require_torch
@require_vision
class CctModelIntegrationTest(unittest.TestCase):
    @slow
    def test_original_checkpoint_conversion(self):
        from transformers import AutoImageProcessor

        state_dict = torch.hub.load_state_dict_from_url(
            "http://shi-labs.com/projects/cct/checkpoints/pretrained/cct_7_3x1_32_cifar10_300epochs.pth",
            map_location="cpu",
            weights_only=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = f"{directory}/original.pth"
            torch.save(state_dict, checkpoint_path)
            converted_path = f"{directory}/converted"
            model, processor = convert_cct_checkpoint("cct_7_3x1_32", checkpoint_path, converted_path)
            restored = AutoModelForImageClassification.from_pretrained(converted_path).eval()
            restored_processor = AutoImageProcessor.from_pretrained(converted_path)
            self.assertEqual(restored_processor.image_mean, processor.image_mean)
            self.assertEqual(restored_processor.crop_size, {"height": 32, "width": 32})
            pixel_values = torch.linspace(-1, 1, 3 * 32 * 32).reshape(1, 3, 32, 32)
            with torch.no_grad():
                logits = restored(pixel_values).logits
                torch.testing.assert_close(logits, model(pixel_values).logits)
        # Reference logits from SHI-Labs' CCT-7 implementation and published CIFAR-10 weights.
        expected = torch.tensor(
            [
                [
                    1.7087739706,
                    -0.7446781993,
                    0.6543155909,
                    -0.4117981791,
                    -0.1392361224,
                    -0.5091476440,
                    -0.6142919064,
                    -0.4683475494,
                    0.5476350784,
                    -0.9262396693,
                ]
            ]
        )
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
