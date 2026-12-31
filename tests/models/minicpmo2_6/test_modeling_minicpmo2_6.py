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
"""Testing suite for the PyTorch MiniCPM-o 2.6 model."""

import unittest

from transformers import AutoProcessor, MiniCPMO2_6Config, is_torch_available
from transformers.testing_utils import (
    Expectations,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...alm_tester import ALMModelTest, ALMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...vlm_tester import VLMModelTest, VLMModelTester
from ..minicpmv2_6.test_modeling_minicpmv2_6 import MiniCPMV2_6VisionText2TextModelTester


if is_torch_available():
    import torch

    from transformers import MiniCPMO2_6ForConditionalGeneration, MiniCPMO2_6Model


# Shared by both testers, which build the full model (vision tower, audio encoder and a tiny Qwen2)
SMALL_CONFIG = {
    "batch_size": 2,
    "image_token_id": 3,
    "audio_token_id": 4,
    "image_size": 32,
    "patch_size": 8,  # each test image is one 4x4-patch slice
    "resampler_num_latents": 4,  # ... which the resampler turns into 4 tokens
    "resampler_num_heads": 4,
    "num_image_tokens": 4,
    "hidden_size": 128,
    "intermediate_size": 37,
    "num_attention_heads": 4,
    "head_dim": 32,
    "hidden_act": "silu",
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "vision_hidden_act": "gelu_pytorch_tanh",
    "vision_intermediate_size": 37,
    "audio_hidden_size": 32,
    "audio_num_hidden_layers": 2,
    "audio_num_attention_heads": 2,
    "audio_intermediate_size": 37,
    "audio_max_source_positions": 32,
    "audio_chunk_size": 8,  # 64 mel frames -> 32 encoder frames in 4 attention chunks -> 16 audio tokens
    "feat_seq_length": 64,
    "num_mel_bins": 80,
}


class MiniCPMO2_6Vision2TextModelTester(VLMModelTester):
    base_model_class = MiniCPMO2_6Model
    config_class = MiniCPMO2_6Config
    conditional_generation_class = MiniCPMO2_6ForConditionalGeneration
    small_config_overrides = SMALL_CONFIG

    # Same image inputs as MiniCPM-V 2.6
    create_pixel_values = MiniCPMV2_6VisionText2TextModelTester.create_pixel_values
    get_additional_inputs = MiniCPMV2_6VisionText2TextModelTester.get_additional_inputs


class MiniCPMO2_6Audio2TextModelTester(ALMModelTester):
    base_model_class = MiniCPMO2_6Model
    config_class = MiniCPMO2_6Config
    conditional_generation_class = MiniCPMO2_6ForConditionalGeneration
    audio_mask_key = "input_features_mask"
    small_config_overrides = SMALL_CONFIG

    def create_audio_mask(self, batch_size: int | None = None):
        # Windows are right-padded
        return super().create_audio_mask(batch_size).sort(dim=-1, descending=True).values

    def get_audio_embeds_mask(self, audio_mask):
        # The encoder's strided conv and the projector's pooling each halve the frames
        lengths = ((audio_mask.sum(-1) - 1) // 2 + 1 - 2) // 2 + 1
        positions = torch.arange(int(lengths.max()), device=audio_mask.device)[None, :]
        return (positions < lengths[:, None]).long()


class MiniCPMO2_6ModelTestMixin:
    """Overrides shared by both test classes, including `get_*_features` inputs for both modalities."""

    # each class feeds a single modality, so the other tower gets no gradient
    test_all_params_have_gradient = False

    @unittest.skip(reason="Flash-only SDPA takes neither the padded slices' mask nor the audio encoder's chunked mask")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def test_reverse_loading_mapping(self):
        # As in llava, the base model has no `model.` prefix to reverse the `^llm\.model\.` rename onto
        super().test_reverse_loading_mapping(skip_base_model=True)

    def _image_features_prepare_config_and_inputs(self):
        config, inputs_dict = MiniCPMO2_6Vision2TextModelTester(self).prepare_config_and_inputs_for_common()
        return config, {
            key: inputs_dict[key] for key in ("pixel_values", "pixel_attention_mask", "patch_position_ids")
        }

    def _audio_features_prepare_config_and_inputs(self):
        config, inputs_dict = MiniCPMO2_6Audio2TextModelTester(self).prepare_config_and_inputs_for_common()
        return config, {key: inputs_dict[key] for key in ("input_features", "input_features_mask")}


@require_torch
class MiniCPMO2_6Vision2TextModelTest(MiniCPMO2_6ModelTestMixin, VLMModelTest, unittest.TestCase):
    model_tester_class = MiniCPMO2_6Vision2TextModelTester


@require_torch
class MiniCPMO2_6Audio2TextModelTest(MiniCPMO2_6ModelTestMixin, ALMModelTest, unittest.TestCase):
    model_tester_class = MiniCPMO2_6Audio2TextModelTester

    # TODO: drop once https://huggingface.co/openbmb/MiniCPM-o-2_6/discussions/59 is merged
    @unittest.skip(reason="Reads the Hub repo's current config; its native keys come with the Hub PR")
    def test_save_pretrained_matches_hub_checkpoint(self):
        pass

    @unittest.skip(reason="The audio tester has no images")
    def test_multimodal_outputs_are_returned(self):
        pass

    @unittest.skip(reason="The audio tester has no images, the only modality that is pre-encoded")
    def test_generate_from_multimodal_encoder_outputs_and_raw_data(self):
        pass

    @unittest.skip(reason="Checks the first checkpointing layer, a vision layer, which the audio tester doesn't run")
    def check_training_gradient_checkpointing(self, gradient_checkpointing_kwargs=None):
        pass


@slow
@require_torch_accelerator
class MiniCPMO2_6IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "openbmb/MiniCPM-o-2_6"
    revision = "refs/pr/59"  # TODO: drop once https://huggingface.co/openbmb/MiniCPM-o-2_6/discussions/59 is merged

    def test_small_model_generation_batched(self):
        # An audio prompt and an image prompt of different lengths in one left-padded batch
        processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        model = MiniCPMO2_6ForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, dtype=torch.bfloat16, device_map=torch_device
        )
        audio_url = (
            "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/bcn_weather.mp3"
        )
        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Please listen to the audio snippet carefully and transcribe the content.",
                        },
                        {"type": "audio", "url": url_to_local_path(audio_url)},
                    ],
                }
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "url": url_to_local_path("http://images.cocodataset.org/val2017/000000039769.jpg"),
                        },
                        {"type": "text", "text": "What is in this image?"},
                    ],
                }
            ],
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(torch_device)
        output = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        decoded = processor.post_process_image_text_to_text(output[:, inputs["input_ids"].shape[1] :])
        expected_texts = Expectations(
            {
                ("cuda", None): [
                    "Yesterday it was 35 degrees in Barcelona, but today the temperature will go down to -20 degrees.",
                    (
                        "The image features two cats lying on a pink surface, possibly a couch or bed. Both cats appear "
                        "to be in a relaxed state, with their bodies stretched out"
                    ),
                ],
            }
        )
        self.assertEqual(decoded, expected_texts.get_expectation())
