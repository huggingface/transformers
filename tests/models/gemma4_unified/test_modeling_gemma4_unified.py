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
"""Testing suite for the PyTorch Gemma4Unified model."""

import string
import unittest
from unittest.mock import patch

import pytest
from parameterized import parameterized

from transformers import (
    AutoTokenizer,
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    is_torch_available,
)
from transformers.testing_utils import (
    Expectations,
    cleanup,
    require_flash_attn,
    require_torch,
    require_torch_accelerator,
    require_torch_multi_gpu,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor, ids_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...generation.test_utils import GenerationTesterMixin
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin
from ...test_processing_common import url_to_local_path
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import (
        AutoModelForCausalLM,
        Gemma4UnifiedForCausalLM,
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedModel,
        Gemma4UnifiedProcessor,
        Gemma4UnifiedTextModel,
    )
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedRMSNorm


def _normalize_text(text):
    text = text.lower()
    translator = str.maketrans("", "", string.punctuation)
    text = text.translate(translator)
    return text


class Gemma4UnifiedTextModelTester(CausalLMModelTester):
    forced_config_args = ["pad_token_id", "per_layer_config"]

    if is_torch_available():
        config_class = Gemma4UnifiedTextConfig
        base_model_class = Gemma4UnifiedTextModel
        causal_lm_class = Gemma4UnifiedForCausalLM

    small_config_overrides = {
        # override to correctly test sharing cache pattern
        "num_hidden_layers": 4,
        # important to override
        "num_kv_shared_layers": 2,
        # similarly we want to test sharing on both types
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        # Test if bidirectional image mask path works
        "use_bidirectional_attention": "vision",
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values["per_layer_config"] = {
            layer_idx: {"head_dim": 2 * values["head_dim"]}
            for (layer_idx, layer_type) in enumerate(values["layer_types"])
            if layer_type == "full_attention"
        }
        return values


@require_torch
class Gemma4UnifiedTextModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Gemma4UnifiedTextModelTester
    # used in `test_torch_compile_for_training`
    _torch_compile_train_cls = Gemma4UnifiedForCausalLM if is_torch_available() else None

    @unittest.skip("We need 4 layers to correctly test cache sharing.")
    def test_num_layers_is_small(self):
        pass

    @unittest.skip(
        "Flaky on CI, but not locally on Mac. If model is set to fp32 instead of bf16, not flaky anymore."
        "TODO Cyril/Anton: investigate where the loss of precision between bf16 and fp32 comes from."
    )
    def test_sdpa_padding_matches_padding_free_with_position_ids(self):
        pass

    @unittest.skip(
        "Same as gemma4: Fails after fully removing the unused weights, even if `forward` is exactly the same. Investigate why."
    )
    def test_tp_generation_quantized(self):
        pass

    def test_flash_attn_2_equivalence(self):
        """Override: Exchange RMS norm with identity as it creates too big shifts otherwise"""

        def identity_forward(self, hidden_states):
            return hidden_states

        with patch.object(Gemma4UnifiedRMSNorm, "forward", identity_forward):
            super().test_flash_attn_2_equivalence()

    def flash_attn_inference_equivalence(
        self, attn_implementation: str, padding_side: str, atol: float = 4e-2, rtol: float = 4e-2
    ) -> None:
        """Override: Exchange RMS norm with identity as it creates too big shifts otherwise"""

        def identity_forward(self, hidden_states):
            return hidden_states

        with patch.object(Gemma4UnifiedRMSNorm, "forward", identity_forward):
            super().flash_attn_inference_equivalence(attn_implementation, padding_side, atol, rtol)


class Gemma4UnifiedAudio2TextModelTester(ModelTesterConfigMixin):
    defaults = {}

    small_config_overrides = {
        "image_token_id": 4,
        "boi_token_id": 5,
        "eoi_token_id": 6,
        "audio_token_id": 7,
        "boa_token_id": 8,
        "eoa_token_index": 9,
        "video_token_id": 10,
        "seq_length": 50,
        "audio_seq_length": 50,
        "audio_num_channels": 32,
        "is_training": True,
        "audio_config": {"audio_embed_dim": 32},
        "batch_size": 3,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)
        self.llm_tester = Gemma4UnifiedTextModelTester(self.parent)
        self.llm_tester.use_bidirectional_attention = None
        self.text_config = self.llm_tester.get_config()

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        # mirror the text model tester's sizes
        text_values = Gemma4UnifiedTextModelTester.get_small_config_defaults()
        for key in ("pad_token_id", "num_hidden_layers", "vocab_size", "hidden_size", "num_attention_heads"):
            values[key] = text_values[key]
        values["encoder_seq_length"] = values["seq_length"]
        return values

    def get_config(self):
        return Gemma4UnifiedConfig(
            text_config=self.text_config,
            vision_config=None,
            audio_config=self.audio_config,
            image_token_id=self.image_token_id,
            boi_token_id=self.boi_token_id,
            eoi_token_id=self.eoi_token_id,
            audio_token_id=self.audio_token_id,
            boa_token_id=self.boa_token_id,
            eoa_token_index=self.eoa_token_index,
            video_token_id=self.video_token_id,
        )

    def prepare_config_and_inputs(self):
        input_features = floats_tensor([self.batch_size, self.audio_seq_length, self.audio_num_channels])
        input_features_mask = torch.ones(self.batch_size, self.audio_seq_length, dtype=torch.bool, device=torch_device)
        config = self.get_config()
        return config, input_features, input_features_mask

    def prepare_config_and_inputs_for_common(self):
        config, input_features, input_features_mask = self.prepare_config_and_inputs()
        input_ids = ids_tensor([self.batch_size, self.seq_length], config.text_config.vocab_size - 1) + 1
        attention_mask = input_ids.ne(self.pad_token_id).to(torch_device)

        # Ensure no tokens accidentally match special token IDs
        for token_id in [config.image_token_id, config.video_token_id, config.audio_token_id]:
            input_ids[input_ids == token_id] = self.pad_token_id

        # For the unified model, there is no subsampling.
        # We need as many placeholder tokens as audio features.
        num_audio_tokens = self.audio_seq_length
        input_ids[:, :num_audio_tokens] = config.audio_token_id

        inputs_dict = {
            "input_features": input_features,
            "input_features_mask": input_features_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": torch.zeros_like(input_ids),
        }
        return config, inputs_dict


@require_torch
class Gemma4UnifiedAudio2TextModelTest(ModelTesterMixin, GenerationTesterMixin, unittest.TestCase):
    model_tester_class = Gemma4UnifiedAudio2TextModelTester

    all_model_classes = (Gemma4UnifiedModel, Gemma4UnifiedForConditionalGeneration) if is_torch_available() else ()
    all_generative_model_classes = (Gemma4UnifiedForConditionalGeneration,) if is_torch_available() else ()
    test_resize_embeddings = False

    def setUp(self):
        self.model_tester = Gemma4UnifiedAudio2TextModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Gemma4UnifiedConfig, hidden_size=37)
        self.skip_mm_output_format()

    def skip_mm_output_format(self):
        # This test doesn't have any images/videos in input
        skippable_tests = [
            "test_get_image_features_hidden_states",
            "test_get_image_features_attentions",
            "test_get_image_features_output",
            "test_get_image_features_pooler_output",
            "test_get_video_features_hidden_states",
            "test_get_video_features_attentions",
            "test_get_video_features_output",
            "test_get_video_features_pooler_output",
            "test_get_audio_features_hidden_states",
            "test_get_audio_features_attentions",
            # no last-hidden-states returned, only pooler output
            "test_get_audio_features_output",
        ]

        for test in skippable_tests:
            if self._testMethodName.startswith(test):
                self.skipTest(reason="Gemma4 unified does not collect any hidden states or attentions (no mm tower)")

    @unittest.skip("The tester has no image in input dict and mm-encoder-output don't yet support audio")
    def test_generate_from_multimodal_encoder_outputs_and_raw_data(self):
        pass

    @unittest.skip("The tester has no image in input dict and mm-encoder-output don't yet support audio")
    def test_generate_from_multimodal_encoder_outputs(self):
        pass

    @unittest.skip("We need 4 layers to correctly test cache sharing.")
    def test_num_layers_is_small(self):
        pass

    @unittest.skip("Conversions only happen when a vision embedder is included!")
    def test_reverse_loading_mapping(self, check_keys_were_modified=False, skip_base_model=False):
        pass


class Gemma4UnifiedVision2TextModelTester(ModelTesterConfigMixin):
    defaults = {}

    small_config_overrides = {
        "mm_tokens_per_image": 2,
        # `image_token_id` is set to 0 to pass "resize_embeddings" test, do not modify
        "image_token_id": 4,
        "video_token_id": 7,
        "audio_token_id": 8,
        "boi_token_id": 5,
        "eoi_token_id": 6,
        "seq_length": 25,
        "is_training": True,
        "vision_config": {
            "use_labels": True,
            "mm_embed_dim": 64,
            "output_proj_dims": 64,
            "image_size": 20,
            "patch_size": 5,
            "num_channels": 3,
            "is_training": True,
            "initializer_range": 0.02,
            "pooling_kernel_size": 2,
        },
        "batch_size": 3,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)
        self.llm_tester = Gemma4UnifiedTextModelTester(self.parent)
        self.text_config = self.llm_tester.get_config()

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        # mirror the text model tester's sizes
        text_values = Gemma4UnifiedTextModelTester.get_small_config_defaults()
        for key in ("pad_token_id", "num_hidden_layers", "vocab_size", "hidden_size", "num_attention_heads"):
            values[key] = text_values[key]
        values["encoder_seq_length"] = values["seq_length"]
        values["num_channels"] = values["vision_config"]["num_channels"]
        values["image_size"] = values["vision_config"]["image_size"]
        return values

    def get_config(self):
        return Gemma4UnifiedConfig(
            text_config=self.text_config,
            vision_config=self.vision_config,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            audio_token_id=self.audio_token_id,
            boi_token_id=self.boi_token_id,
            eoi_token_id=self.eoi_token_id,
            mm_tokens_per_image=self.mm_tokens_per_image,
        )

    def prepare_config_and_inputs(self):
        config = self.get_config()

        # (num_images, max_num_patches, model_patch_size * model_patch_size * num_channels)
        pixel_values = floats_tensor(
            [
                self.batch_size,
                self.vision_config["image_size"],
                config.vision_config.model_patch_size
                * config.vision_config.model_patch_size
                * self.vision_config["num_channels"],
            ]
        )
        # (num_images, max_num_patches, 2) for height/width positions. Let it be all ones for testign
        pixel_position_ids = torch.ones(self.vision_config["image_size"], device=torch_device, dtype=torch.long)
        pixel_position_ids = pixel_position_ids[None, :, None].repeat(self.batch_size, 1, 2)

        return config, pixel_values, pixel_position_ids

    def prepare_config_and_inputs_for_common(self):
        config_and_inputs = self.prepare_config_and_inputs()
        config, pixel_values, pixel_position_ids = config_and_inputs
        input_ids = ids_tensor([self.batch_size, self.seq_length], config.text_config.vocab_size - 1) + 1
        attention_mask = input_ids.ne(self.pad_token_id).to(torch_device)

        # Ensure no tokens accidentally match special token IDs
        for token_id in [config.image_token_id, config.video_token_id, config.audio_token_id]:
            input_ids[input_ids == token_id] = self.pad_token_id

        num_image_tokens = 1
        pixel_values = pixel_values[:, :num_image_tokens, :]
        pixel_position_ids = pixel_position_ids[:, :num_image_tokens, :]
        input_ids[:, :num_image_tokens] = config.image_token_id

        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == config.image_token_id] = 1

        inputs_dict = {
            "pixel_values": pixel_values,
            "image_position_ids": pixel_position_ids,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
        }
        return config, inputs_dict


@require_torch
class Gemma4UnifiedVision2TextModelTest(ModelTesterMixin, GenerationTesterMixin, unittest.TestCase):
    model_tester_class = Gemma4UnifiedVision2TextModelTester

    all_model_classes = (Gemma4UnifiedModel, Gemma4UnifiedForConditionalGeneration) if is_torch_available() else ()
    all_generative_model_classes = (Gemma4UnifiedForConditionalGeneration,) if is_torch_available() else ()
    additional_model_inputs = ["mm_token_type_ids"]
    test_resize_embeddings = False
    # No vision tower: the frames' patches are embedded directly, so there is no tower output shape to check
    skip_test_video_features_output_shape = True

    def setUp(self):
        self.model_tester = Gemma4UnifiedVision2TextModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Gemma4UnifiedConfig, hidden_size=37)
        self.skip_mm_output_format()
        self.skip_flash_attn_tests()

    def skip_flash_attn_tests(self):
        skippable_tests = [
            "test_eager_matches_fa2_generate",
            "test_eager_matches_fa3_generate",
            "test_eager_matches_fa4_generate",
            "test_flash_attention_2_continue_generate_with_position_ids",
            "test_flash_attn_2_fp32_ln",
            "test_flash_attn_2_from_config",
            "test_flash_attn_3_from_config",
            "test_flash_attn_4_from_config",
            "test_flash_attn_2_inference_equivalence",
            "test_flash_attn_3_inference_equivalence",
            "test_flash_attn_4_inference_equivalence",
            "test_flash_attn_kernels_inference_equivalence",
        ]
        for test in skippable_tests:
            if self._testMethodName.startswith(test):
                self.skipTest(reason="Flash Attention is refused with `use_bidirectional_attention='vision'`")

    def skip_mm_output_format(self):
        # This test doesn't have any audio in input, and without a vision tower videos have no hidden states or attentions
        skippable_tests = [
            "test_get_image_features_hidden_states",
            "test_get_image_features_attentions",
            "test_get_video_features_hidden_states",
            "test_get_video_features_attentions",
            "test_get_audio_features_hidden_states",
            "test_get_audio_features_attentions",
            "test_get_audio_features_output",
        ]

        for test in skippable_tests:
            if self._testMethodName.startswith(test):
                self.skipTest(reason="Gemma4 unified does not collect any hidden states or attentions (no mm tower)")

    def _video_features_prepare_config_and_inputs(self):
        # Videos are frames encoded like images, concatenated over all videos, with each video's frame count
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        num_frames = 2
        inputs_dict = {
            "pixel_values_videos": inputs_dict["pixel_values"].repeat_interleave(num_frames, dim=0),
            "video_position_ids": inputs_dict["image_position_ids"].repeat_interleave(num_frames, dim=0),
            "num_frames_per_video": torch.full((self.model_tester.batch_size,), num_frames, device=torch_device),
        }
        return config, inputs_dict

    @unittest.skip("We need 4 layers to correctly test cache sharing.")
    def test_num_layers_is_small(self):
        pass

    def test_forward_with_videos(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = Gemma4UnifiedForConditionalGeneration(config).to(torch_device).eval()

        # Two videos with 2 and 3 frames
        num_frames_per_video = torch.tensor([2, 3], device=torch_device)
        num_tokens = 2  # per frame, one token per patch
        patch_dim = config.vision_config.model_patch_size**2 * config.vision_config.num_channels
        pixel_values_videos = floats_tensor([5, num_tokens, patch_dim]).to(torch_device)
        video_position_ids = torch.ones(5, num_tokens, 2, dtype=torch.long, device=torch_device)
        input_ids = torch.ones((2, 3 * num_tokens + 2), dtype=torch.long, device=torch_device)
        input_ids[0, 1 : 1 + 2 * num_tokens] = config.video_token_id
        input_ids[1, 1 : 1 + 3 * num_tokens] = config.video_token_id
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == config.video_token_id] = 2

        with torch.no_grad():
            video_features = model.model.get_video_features(
                pixel_values_videos, video_position_ids, num_frames_per_video=num_frames_per_video
            )
            # `generate` encodes the videos first, so check that raw pixels give the same output
            expected = model(
                input_ids, mm_token_type_ids=mm_token_type_ids, mm_encoder_outputs={"video": video_features}
            )
            output = model(
                input_ids,
                mm_token_type_ids=mm_token_type_ids,
                pixel_values_videos=pixel_values_videos,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
            )
        torch.testing.assert_close(output.logits, expected.logits)

    @unittest.skip("We use vision based masks that use `block_sequence_ids` which force mask materialization")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    @require_flash_attn
    @require_torch_accelerator
    @pytest.mark.flash_attn_test
    def test_flash_attention_on_language_model_without_images(self):
        # Without images there is no bidirectional mask to drop, so Flash Attention can run the language model
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        input_ids = inputs_dict["input_ids"].to(torch_device)
        input_ids[input_ids == config.image_token_id] = self.model_tester.pad_token_id
        model = Gemma4UnifiedForConditionalGeneration(config).to(torch_device, dtype=torch.bfloat16).eval()
        with torch.no_grad():
            expected = model(input_ids=input_ids).logits
            model.get_decoder().set_attn_implementation("flash_attention_2")
            output = model(input_ids=input_ids).logits
        torch.testing.assert_close(output, expected, atol=4e-2, rtol=4e-2)


@slow
@require_torch_accelerator
@unittest.skip(reason="Update after release")  # TODO(vasqu)
class Gemma4UnifiedIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.model_name = "gg-hf-gu/gemma-4-12B-it"
        self.processor = Gemma4UnifiedProcessor.from_pretrained(self.model_name)

        self.url1 = url_to_local_path(
            "https://huggingface.co/datasets/hf-internal-testing/fixtures-captioning/resolve/main/cow_beach_1.png"
        )
        self.url2 = url_to_local_path(
            "https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/resolve/main/australia.jpg"
        )
        self.messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": self.url1},
                    {"type": "text", "text": "What is shown in this image?"},
                ],
            },
        ]

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    def test_model_with_image(self):
        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(self.model_name, device_map=torch_device)

        inputs = self.processor.apply_chat_template(
            self.messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(torch_device)

        output = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        input_size = inputs.input_ids.shape[-1]
        output_text = self.processor.batch_decode(output[:, input_size:], skip_special_tokens=True)

        EXPECTED_TEXTS = Expectations(
            {
                ("cuda", 8): ['This image shows a **brown and white cow** standing on a **sandy beach** with the **ocean and a blue sky** in the background'],
            }
        )  # fmt: skip
        EXPECTED_TEXT = EXPECTED_TEXTS.get_expectation()
        self.assertEqual(output_text, EXPECTED_TEXT)

    def test_model_with_image_batch(self):
        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(self.model_name, device_map=torch_device)

        messages_2 = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": self.url1,
                    },
                    {"type": "image", "url": self.url2},
                    {"type": "text", "text": "Are these images identical?"},
                ],
            },
        ]

        inputs = self.processor.apply_chat_template(
            [self.messages, messages_2],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            processor_kwargs={"padding": True},
        ).to(torch_device)

        output = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        input_size = inputs.input_ids.shape[-1]
        output_text = self.processor.batch_decode(output[:, input_size:], skip_special_tokens=True)

        EXPECTED_TEXTS = Expectations(
            {
                ("cuda", (8, 0)): [
                    "This image shows a **brown and white cow** standing on a **sandy beach** with the **ocean and a blue sky** in the background",
                    "No, these images are not identical.\n\nThe first image is a photograph of a **cow** standing on a beach under a blue sky.\n\n",
                ],
                ("cuda", (8, 6)): [
                    "This image shows a **brown and white cow** standing on a **sandy beach** with the **ocean and a blue sky** in the background",
                    "No, these images are not identical.\n\nThe first image is a photograph of a **brown and white cow standing on a beach** under a blue",
                ],
            }
        )
        EXPECTED_TEXT = EXPECTED_TEXTS.get_expectation()
        self.assertEqual(output_text, EXPECTED_TEXT)

    def test_model_multiimage(self):
        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(self.model_name, device_map=torch_device)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": self.url2},
                    {"type": "text", "text": "What do you see here?"},
                ],
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            processor_kwargs={"padding": True},
        ).to(torch_device)

        output = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        input_size = inputs.input_ids.shape[-1]
        output_text = self.processor.batch_decode(output[:, input_size:], skip_special_tokens=True)
        EXPECTED_TEXTS = Expectations(
            {
                ("cuda", 8): ['Based on the image, here is a description of what I see:\n\n**Foreground & Street Scene:**\n* **Traffic Sign:** The most prominent'],
            }
        )  # fmt: skip
        EXPECTED_TEXT = EXPECTED_TEXTS.get_expectation()
        self.assertEqual(output_text, EXPECTED_TEXT)

    @require_torch_multi_gpu
    def test_model_text_only_multigpu(self):
        model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Write a poem about Machine Learning."}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(model.device)

        output = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        input_size = inputs.input_ids.shape[-1]
        output_text = self.processor.batch_decode(output[:, input_size:], skip_special_tokens=True)

        EXPECTED_TEXTS = Expectations(
            {
                ("cuda", (8, 0)): ['## The Algorithmic Mind\n\nA whisper starts, a seed unseen,\nOf data vast, a vibrant sheen.\nA sea of numbers,'],
                ("cuda", (8, 6)): ['## The Algorithmic Mind\n\nA tapestry of data, vast and deep,\nWhere silent numbers in their slumber sleep.\nA sea of text'],
            }
        )  # fmt: skip
        EXPECTED_TEXT = EXPECTED_TEXTS.get_expectation()
        self.assertEqual(output_text, EXPECTED_TEXT)

    def test_model_text_only(self):
        model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map=torch_device)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Write a poem about Machine Learning."}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(torch_device)

        output = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        input_size = inputs.input_ids.shape[-1]
        output_text = self.processor.batch_decode(output[:, input_size:], skip_special_tokens=True)

        EXPECTED_TEXTS = Expectations(
            {
                ("cuda", (8, 0)): ['## The Algorithmic Mind\n\nA whisper starts, a seed unseen,\nOf data vast, a vibrant sheen.\nA sea of numbers,'],
                ("cuda", (8, 6)): ['## The Algorithmic Mind\n\nA tapestry of data, vast and deep,\nWhere silent numbers in their slumber sleep.\nA sea of text'],
            }
        )  # fmt: skip
        EXPECTED_TEXT = EXPECTED_TEXTS.get_expectation()
        self.assertEqual(output_text, EXPECTED_TEXT)

    def test_states_sharing_with_and_without_cache(self):
        model = AutoModelForCausalLM.from_pretrained(self.model_name, device_map=torch_device)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Who are you? What can you do?"}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(torch_device)
        input_size = inputs.input_ids.shape[-1]

        # With and without cache generatiom should share kv states the same way
        output_with_cache = model.generate(**inputs, max_new_tokens=30, do_sample=False, use_cache=True)
        output_without_cache = model.generate(**inputs, max_new_tokens=30, do_sample=False, use_cache=False)

        output_text_with_cache = tokenizer.batch_decode(output_with_cache[:, input_size:], skip_special_tokens=True)
        output_text_without_cache = tokenizer.batch_decode(
            output_without_cache[:, input_size:], skip_special_tokens=True
        )

        self.assertEqual(output_text_with_cache, output_text_without_cache)

    # Note: we do not test FA2 as the head dim is 512 on some layers, which is not compatible with the kernels
    @parameterized.expand([("sdpa",), ("eager",)])
    def test_generation_beyond_sliding_window(self, attn_implementation: str):
        """Test that we can correctly generate beyond the sliding window. Outputs for every attention functions
        should be coherent and identical.
        """

        input_text = [
            "This is a nice place. " * 800 + "I really enjoy the scenery,",  # This is larger than 4096 tokens
            "A list of colors: red, blue",  # This will almost all be padding tokens
        ]
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding="left")
        input_text = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": item}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for item in input_text
        ]
        inputs = tokenizer(input_text, padding=True, return_tensors="pt").to(torch_device)

        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            self.model_name,
            device_map=torch_device,
            attn_implementation=attn_implementation,
        )

        # Make sure prefill is larger than sliding window
        input_size = inputs.input_ids.shape[-1]
        self.assertTrue(input_size > model.config.get_text_config().sliding_window)

        out = model.generate(**inputs, max_new_tokens=16, do_sample=False, cache_implementation="static")
        output_text = tokenizer.batch_decode(out[:, input_size:])

        EXPECTED_COMPLETIONS = Expectations(
            {
                ("cuda", 8): [
                    "That sounds lovely! It seems like you're really enjoying the place you'",
                    "Here are a few ways you could use or expand upon that list, depending on",
                ]
            }
        )
        self.assertEqual(output_text, EXPECTED_COMPLETIONS.get_expectation())

    def test_model_with_audio(self):
        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(self.model_name, device_map=torch_device)

        audio_url = url_to_local_path(
            "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/dude_where_is_my_car.wav"
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this:"},
                    {"type": "audio", "url": audio_url},
                ],
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(torch_device)

        output = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        input_size = inputs.input_ids.shape[-1]
        output_text = self.processor.batch_decode(output[:, input_size:], skip_special_tokens=True)

        EXPECTED_TEXTS = Expectations(
            {
                ("cuda", 8): ["come on dude you got a tattoo"],
            }
        )
        EXPECTED_TEXT = EXPECTED_TEXTS.get_expectation()
        self.assertEqual(_normalize_text(output_text[0]), EXPECTED_TEXT[0])

    def test_model_with_audio_batch(self):
        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(self.model_name, device_map=torch_device)

        audio_url1 = url_to_local_path(
            "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/dude_where_is_my_car.wav"
        )
        audio_url2 = url_to_local_path(
            "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/obama.mp3"
        )
        messages_1 = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this:"},
                    {"type": "audio", "url": audio_url1},
                ],
            },
        ]
        messages_2 = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Are these audio clips saying the same thing?"},
                    {"type": "audio", "url": audio_url2},
                    {"type": "audio", "url": audio_url1},
                ],
            },
        ]

        inputs = self.processor.apply_chat_template(
            [messages_1, messages_2],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            processor_kwargs={"padding": True},
        ).to(torch_device)

        output = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        input_size = inputs.input_ids.shape[-1]
        output_text = self.processor.batch_decode(output[:, input_size:], skip_special_tokens=True)

        EXPECTED_TEXTS = Expectations(
            {
                ("cuda", 8): ["come on dude you got a tattoo", "the first audio clip is a speech and the"],
            }
        )
        EXPECTED_TEXT = EXPECTED_TEXTS.get_expectation()
        self.assertEqual(_normalize_text(output_text[0]), EXPECTED_TEXT[0])
        self.assertEqual(_normalize_text(output_text[1]), EXPECTED_TEXT[1])

    @pytest.mark.torch_export_test
    def test_export_text_only(self):
        from transformers.integrations.executorch import TorchExportableModuleForDecoderOnlyLM

        model = Gemma4UnifiedForConditionalGeneration.from_pretrained(self.model_name, device_map=torch_device)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        exportable_module = TorchExportableModuleForDecoderOnlyLM(
            model, batch_size=1, max_cache_len=1024, device=torch_device
        )
        exported_program = exportable_module.export(
            input_ids=torch.tensor([[1]], device=torch_device, dtype=torch.long),
        )

        # Test generation with the exported model
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is the capital of France?"}],
            tokenize=False,
            add_generation_prompt=True,
        )

        max_new_tokens_to_generate = 20
        # Generate text with the exported model
        export_generated_text = TorchExportableModuleForDecoderOnlyLM.generate(
            exported_program, tokenizer, prompt, max_new_tokens=max_new_tokens_to_generate, device=torch_device
        )

        input_text = tokenizer(prompt, return_tensors="pt").to(torch_device)
        eager_outputs = model.generate(
            **input_text,
            max_new_tokens=max_new_tokens_to_generate,
            do_sample=False,  # Use greedy decoding to match the exported model
        )

        eager_generated_text = tokenizer.decode(eager_outputs[0], skip_special_tokens=True)
        self.assertEqual(export_generated_text, eager_generated_text)
