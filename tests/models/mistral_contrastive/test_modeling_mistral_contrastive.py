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

import unittest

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
from transformers.testing_utils import Expectations, require_torch, require_vision, slow, torch_device

from ..._helpers import floats_tensor, ids_tensor
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin
from ...test_processing_common import url_to_local_path


if is_torch_available():
    import torch

    from transformers import MistralContrastiveModel


class MistralContrastiveModelTester(ModelTesterConfigMixin):
    defaults = {}
    small_config_overrides = {
        "batch_size": 7,  # the SDPA test runs 7 samples and would extend `image_sizes` with random values
        "seq_length": 7,
        "num_frames": 3,
        "is_training": False,
        "projection_dim": 24,
        "spatial_merge_size": 2,
        "text_config": {
            "vocab_size": 99,
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "use_cache": False,
            "sliding_window": None,
        },
        "vision_config": {
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 8,
            "image_size": 16,
            "patch_size": 2,
            "hidden_act": "silu",
        },
        "temporal_config": {
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
        },
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)
        self.vocab_size = self.text_config["vocab_size"]
        self.eos_token_id = self.text_config["eos_token_id"]
        self.pad_token_id = self.text_config["pad_token_id"]
        self.image_size = self.vision_config["image_size"]
        self.num_hidden_layers = self.text_config["num_hidden_layers"]

    def get_config(self):
        return MistralContrastiveConfig(
            text_config=MistralConfig(**self.text_config),
            vision_config=PixtralVisionConfig(**self.vision_config),
            temporal_config=MistralContrastiveTemporalConfig(**self.temporal_config),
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

    def prepare_config_and_inputs_for_common_video(self):
        config = self.get_config()
        videos = floats_tensor([2, self.num_frames, 3, self.image_size, self.image_size])
        video_sizes = torch.tensor([[self.image_size, self.image_size]] * 2, device=torch_device)
        return config, {"pixel_values_videos": videos, "video_sizes": video_sizes}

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
        # Clips of the same size go through the video encoder as one batch
        with torch.no_grad():
            two_clips = model.get_video_features(
                pixel_values_videos=padded[1:].repeat(2, 1, 1, 1, 1), video_sizes=sizes[1:].repeat(2, 1)
            ).pooler_output
            one_clip = model.get_video_features(pixel_values_videos=padded[1:], video_sizes=sizes[1:]).pooler_output
        torch.testing.assert_close(two_clips, one_clip.repeat(2, 1), rtol=1e-4, atol=1e-4)

    def _video_features_prepare_config_and_inputs(self):
        return self.model_tester.prepare_config_and_inputs_for_common_video()

    @unittest.skip(
        reason="`get_video_features` returns no per-layer outputs of the video encoder; the vision tower is tested on images"
    )
    def test_get_video_features_hidden_states(self):
        pass

    @unittest.skip(
        reason="`get_video_features` returns no per-layer outputs of the video encoder; the vision tower is tested on images"
    )
    def test_get_video_features_attentions(self):
        pass

    @unittest.skip(reason="The Pixtral vision tower already runs this test")
    def test_vision_axial_rope(self):
        pass

    @parameterized.expand([("linear",), ("dynamic",), ("yarn",)])
    @unittest.skip(reason="RoPE scaling is tested on the Mistral text tower, this model returns no last hidden state")
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    @unittest.skip(
        reason="Like CLIP, the output has no top-level `hidden_states`: the hidden states of each tower are checked by "
        "the `test_get_*_features_hidden_states` tests"
    )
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


@require_torch
@require_vision
@slow
class MistralContrastiveIntegrationTest(unittest.TestCase):
    model_id = "mistralai/mistral-multimodal-embed-1B"
    image_url = (
        "https://huggingface.co/datasets/hf-internal-testing/fixtures-coco/resolve/main/val2017/000000039769.jpg"
    )
    video_url = "https://huggingface.co/datasets/hf-internal-testing/fixtures_videos/resolve/main/tennis.mp4"

    def test_inference(self):
        # The checkpoint is stored in bfloat16 without a `dtype` in its config: float32 keeps the values device-agnostic
        model = MistralContrastiveModel.from_pretrained(self.model_id, dtype=torch.float32, device_map=torch_device)
        processor = AutoProcessor.from_pretrained(self.model_id)
        inputs = processor(
            text=["two cats on a couch", "people playing tennis"],
            images=load_image(url_to_local_path(self.image_url)),
            videos=[url_to_local_path(self.video_url)],
            padding=True,
            return_tensors="pt",
        ).to(torch_device)
        with torch.no_grad():
            outputs = model(**inputs)

        # Computed in float32 on CPU
        expected_logits_per_image = Expectations({(None, None): [[24.6425, 6.0386]]}).get_expectation()
        expected_logits_per_video = Expectations({(None, None): [[-4.0128, 24.352]]}).get_expectation()
        expected_text_slice = Expectations(
            {(None, None): [[0.0055, -0.0264, 0.0272, -0.0096, 0.0008], [-0.0147, 0.0134, 0.0122, 0.0091, 0.0254]]}
        ).get_expectation()
        torch.testing.assert_close(
            outputs.logits_per_image,
            torch.tensor(expected_logits_per_image, device=torch_device),
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            outputs.logits_per_video,
            torch.tensor(expected_logits_per_video, device=torch_device),
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            outputs.text_embeds[:, :5], torch.tensor(expected_text_slice, device=torch_device), rtol=1e-3, atol=1e-3
        )
