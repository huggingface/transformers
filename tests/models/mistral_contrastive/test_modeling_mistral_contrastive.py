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
"""Testing suite for the PyTorch MistralContrastive (Mistral Multimodal Embed) model."""

import tempfile
import unittest

import numpy as np
from parameterized import parameterized

from transformers import (
    AutoProcessor,
    MistralConfig,
    MistralContrastiveConfig,
    MistralContrastiveTemporalConfig,
    PixtralVisionConfig,
    is_torch_available,
)
from transformers.image_utils import load_image
from transformers.testing_utils import require_torch, require_vision, slow, torch_device

from ..._helpers import floats_tensor, ids_tensor
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin


if is_torch_available():
    import torch

    from transformers import MistralContrastiveModel


class MistralContrastiveModelTester(ModelTesterConfigMixin):
    defaults = {}
    small_config_overrides = {
        "batch_size": 7,  # the SDPA test runs 7 samples and would extend `image_sizes` with random values
        "seq_length": 7,
        "vocab_size": 99,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "image_size": 16,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "num_frames": 3,
        "hidden_size": 32,
        "num_hidden_layers": 2,  # in all three encoders
        "projection_dim": 24,
        "is_training": False,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)

    def get_config(self):
        text_config = MistralConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=37,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            bos_token_id=1,
            use_cache=False,
            sliding_window=None,
        )
        vision_config = PixtralVisionConfig(
            hidden_size=self.hidden_size,
            intermediate_size=37,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=8,
            image_size=self.image_size,
            patch_size=self.patch_size,
            hidden_act="silu",
        )
        temporal_config = MistralContrastiveTemporalConfig(
            hidden_size=self.hidden_size,
            intermediate_size=37,
            num_hidden_layers=2,
            num_attention_heads=4,
        )
        return MistralContrastiveConfig(
            text_config=text_config,
            vision_config=vision_config,
            temporal_config=temporal_config,
            projection_dim=self.projection_dim,
            spatial_merge_size=self.spatial_merge_size,
        )

    def prepare_config_and_inputs(self):
        # Every text ends with EOS, as the tokenizer appends it
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_ids[input_ids == self.eos_token_id] = self.pad_token_id
        input_ids[:, -1] = self.eos_token_id
        attention_mask = torch.ones_like(input_ids)
        pixel_values = floats_tensor([self.batch_size, 3, self.image_size, self.image_size])
        image_sizes = torch.tensor([[self.image_size, self.image_size]] * self.batch_size, device=torch_device)
        return self.get_config(), input_ids, attention_mask, pixel_values, image_sizes

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, attention_mask, pixel_values, image_sizes = self.prepare_config_and_inputs()
        inputs_dict = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_sizes": image_sizes,
        }
        return config, inputs_dict

    def create_and_check_model(self, config, input_ids, attention_mask, pixel_values, image_sizes):
        model = MistralContrastiveModel(config).to(torch_device).eval()
        with torch.no_grad():
            result = model(
                input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_sizes=image_sizes
            )
        self.parent.assertEqual(result.logits_per_image.shape, (self.batch_size, self.batch_size))
        self.parent.assertEqual(result.logits_per_text.shape, (self.batch_size, self.batch_size))
        self.parent.assertEqual(result.text_embeds.shape, (self.batch_size, self.projection_dim))
        self.parent.assertEqual(result.image_embeds.shape, (self.batch_size, self.projection_dim))
        norms = torch.linalg.vector_norm(result.image_embeds, dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))


@require_torch
class MistralContrastiveModelTest(ModelTesterMixin, unittest.TestCase):
    all_model_classes = (MistralContrastiveModel,) if is_torch_available() else ()
    additional_model_inputs = ["pixel_values", "image_sizes"]
    # Pixtral packs all the images of a batch into one sequence
    skip_test_image_features_output_shape = True
    skip_test_video_features_output_shape = True

    test_resize_embeddings = False
    test_attention_outputs = False
    _is_composite = True

    def setUp(self):
        self.model_tester = MistralContrastiveModelTester(self)
        self.config_tester = ConfigTester(
            self,
            config_class=MistralContrastiveConfig,
            has_text_modality=False,
            common_properties=["projection_dim", "logit_scale_init_value"],
        )

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model(*config_and_inputs)

    def test_return_dict_false(self):
        config, input_ids, attention_mask, pixel_values, image_sizes = self.model_tester.prepare_config_and_inputs()
        config.return_dict = False
        model = MistralContrastiveModel(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_sizes=image_sizes
            )
        self.assertIsInstance(outputs, tuple)

    def test_video_features(self):
        config, input_ids, attention_mask, _, _ = self.model_tester.prepare_config_and_inputs()
        model = MistralContrastiveModel(config).to(torch_device).eval()
        size, num_frames = self.model_tester.image_size, self.model_tester.num_frames
        videos = floats_tensor([2, num_frames, 3, size, size])
        video_sizes = torch.tensor([[size, size]] * 2, device=torch_device)
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values_videos=videos,
                video_sizes=video_sizes,
            )
        self.assertEqual(outputs.video_embeds.shape, (2, self.model_tester.projection_dim))
        self.assertEqual(outputs.logits_per_video.shape, (2, self.model_tester.batch_size))
        self.assertIsNone(outputs.logits_per_image)

    def test_padding_is_ignored(self):
        # An image or a video padded into a larger batch must embed exactly like the same input alone
        config, *_ = self.model_tester.prepare_config_and_inputs()
        model = MistralContrastiveModel(config).to(torch_device).eval()
        size, num_frames = self.model_tester.image_size, self.model_tester.num_frames
        small = floats_tensor([1, num_frames, 3, size // 2, size])
        padded = floats_tensor([2, num_frames, 3, size, size])
        padded[0, :, :, size // 2 :] = 0
        padded[0, :, :, : size // 2] = small[0]
        sizes = torch.tensor([[size // 2, size], [size, size]], device=torch_device)
        with torch.no_grad():
            image_alone = model.get_image_features(pixel_values=small[:, 0], image_sizes=sizes[:1]).pooler_output
            image_batched = model.get_image_features(pixel_values=padded[:, 0], image_sizes=sizes).pooler_output
            video_alone = model.get_video_features(pixel_values_videos=small, video_sizes=sizes[:1]).pooler_output
            video_batched = model.get_video_features(pixel_values_videos=padded, video_sizes=sizes).pooler_output
        torch.testing.assert_close(image_batched[:1], image_alone, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(video_batched[:1], video_alone, rtol=1e-4, atol=1e-4)

    def test_save_load_keeps_original_checkpoint_keys(self):
        config, *_ = self.model_tester.prepare_config_and_inputs()
        model = MistralContrastiveModel(config).eval()
        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)
            reloaded = MistralContrastiveModel.from_pretrained(tmp_dir).eval()
        for (name, param), (_, other) in zip(model.state_dict().items(), reloaded.state_dict().items()):
            torch.testing.assert_close(param, other, msg=name)

    def _video_features_prepare_config_and_inputs(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        size = self.model_tester.image_size
        videos = floats_tensor([2, self.model_tester.num_frames, 3, size, size])
        video_sizes = torch.tensor([[size, size]] * 2, device=torch_device)
        return config, {"pixel_values_videos": videos, "video_sizes": video_sizes}

    @unittest.skip(reason="Videos are encoded clip by clip, the per-layer outputs are tested on images")
    def test_get_video_features_hidden_states(self):
        pass

    @unittest.skip(reason="Videos are encoded clip by clip, the per-layer outputs are tested on images")
    def test_get_video_features_attentions(self):
        pass

    @unittest.skip(reason="The Pixtral vision tower already runs this test")
    def test_vision_axial_rope(self):
        pass

    @parameterized.expand([("linear",), ("dynamic",), ("yarn",)])
    @unittest.skip(reason="RoPE scaling is tested on the Mistral text tower, this model returns no last hidden state")
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    @unittest.skip(reason="Hidden states are tested in the Mistral and Pixtral model tests")
    def test_hidden_states_output(self):
        pass

    @unittest.skip(reason="MistralContrastiveModel does not take inputs_embeds")
    def test_inputs_embeds(self):
        pass

    @unittest.skip(reason="MistralContrastiveModel does not take inputs_embeds")
    def test_inputs_embeds_matches_input_ids(self):
        pass

    @unittest.skip(reason="Retain grad is tested in the Mistral and Pixtral model tests")
    def test_retain_grad_hidden_states_attentions(self):
        pass


# Values from mistralai/mistral-multimodal-embed-1B in float32 on CPU
EXPECTED_LOGITS_PER_IMAGE = [[24.6425, 9.5766]]
EXPECTED_LOGITS_PER_VIDEO = [[4.9042, 14.0241]]
EXPECTED_TEXT_SLICE = [[0.0055, -0.0264, 0.0272, -0.0096, 0.0008], [0.008, -0.0064, 0.035, -0.0058, 0.013]]


@require_torch
@require_vision
@slow
class MistralContrastiveIntegrationTest(unittest.TestCase):
    model_id = "mistralai/mistral-multimodal-embed-1B"

    def test_inference(self):
        model = MistralContrastiveModel.from_pretrained(self.model_id, dtype=torch.float32).to(torch_device).eval()
        processor = AutoProcessor.from_pretrained(self.model_id)
        image = load_image("http://images.cocodataset.org/val2017/000000039769.jpg")
        # A synthetic 16-frame clip: a white square moving from left to right on a dark background
        video = np.full((16, 224, 224, 3), 32, dtype=np.uint8)
        for frame_index in range(16):
            left = 8 + 12 * frame_index
            video[frame_index, 80:144, left : left + 16] = 255
        inputs = processor(
            text=["two cats on a couch", "a photo of a dog"], images=image, videos=[video], return_tensors="pt"
        ).to(torch_device)
        with torch.no_grad():
            outputs = model(**inputs)

        expected_logits_per_image = torch.tensor(EXPECTED_LOGITS_PER_IMAGE, device=torch_device)
        torch.testing.assert_close(outputs.logits_per_image, expected_logits_per_image, rtol=1e-3, atol=1e-3)
        expected_logits_per_video = torch.tensor(EXPECTED_LOGITS_PER_VIDEO, device=torch_device)
        torch.testing.assert_close(outputs.logits_per_video, expected_logits_per_video, rtol=1e-3, atol=1e-3)
        expected_text_slice = torch.tensor(EXPECTED_TEXT_SLICE, device=torch_device)
        torch.testing.assert_close(outputs.text_embeds[:, :5], expected_text_slice, rtol=1e-3, atol=1e-3)
