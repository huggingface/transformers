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
"""Tests for the PyTorch Dots 3 Note Preview model."""

import unittest

from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    Dots3NoteConfig,
    Dots3NoteForCausalLM,
    Dots3NoteForConditionalGeneration,
    Dots3NoteModel,
    Dots3NoteTextModel,
    is_torch_available,
)
from transformers.testing_utils import (
    Expectations,
    require_torch,
    require_torchvision,
    slow,
    torch_device,
)

from ...alm_tester import ALMModelTest, ALMModelTester
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers.core_model_loading import build_glob_alternation


class Dots3NoteTextModelTester(CausalLMModelTester):
    # The common tester's constructor-signature filter omits the inherited per_layer_config argument.
    forced_config_args = ["pad_token_id", "per_layer_config"]
    base_model_class = Dots3NoteTextModel
    causal_lm_class = Dots3NoteForCausalLM

    small_config_overrides = {
        "head_dim": 16,
        "hidden_size": 64,
        "intermediate_size": 256,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "per_layer_config": {},
        "index_head_dim": 32,
        "index_topk": 4,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_experts_intermediate_size": 16,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values["qk_rope_head_dim"] = values["head_dim"] // 2
        values["qk_nope_head_dim"] = values["head_dim"] - values["qk_rope_head_dim"]
        values["v_head_dim"] = values["head_dim"]
        values["layer_types"] = ["indexed_attention", "sliding_attention"] * (values["num_hidden_layers"] // 2)
        values["sliding_window"] = values["max_position_embeddings"]
        return values


@require_torch
class Dots3NoteTextModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Dots3NoteTextModelTester
    test_all_params_have_gradient = False  # The shared DSA indexer has no auxiliary training loss.
    is_compression_based = True

    @unittest.skip("DSA/SWA require attention masks, which the Flash-only SDPA backend does not support.")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def setUp(self):
        super().setUp()
        # DSA and SWA have different head counts, so no global num_attention_heads exists.
        self.config_tester.common_properties = ["hidden_size", "num_hidden_layers"]


@require_torch
class Dots3NoteVision2TextModelTester(VLMModelTester):
    base_model_class = Dots3NoteModel
    config_class = Dots3NoteConfig
    conditional_generation_class = Dots3NoteForConditionalGeneration

    small_config_overrides = {
        "batch_size": 7,
        "image_token_id": 3,
        "video_token_id": 4,
        "audio_token_id": 5,
        "image_size": 8,
        "patch_size": 2,
        "num_image_tokens": 4,
        "seq_length": 16,
        "hidden_size": 64,
        "intermediate_size": 64,
        "moe_intermediate_size": 64,
        "num_attention_heads": 4,
        "spatial_merge_size": 2,
        "mlp_layer_types": ["dense", "sparse"],
        "num_local_experts": 2,
        "num_experts_per_tok": 2,
        "adapter_in_dim": 64,
        "adapter_out_dim": 64,
        "adapter_merge_size": 2,
        "audio_feature_size": 8,
        "audio_hop_length": 4,
        "audio_downsample_hidden_size": 4,
        "audio_adapter_input_size": 64,
        "text_intermediate_size": 256,
        "text_q_lora_rank": 16,
        "text_kv_lora_rank": 16,
        "text_head_dim": 16,
        "text_qk_rope_head_dim": 8,
        "text_qk_nope_head_dim": 8,
        "text_v_head_dim": 16,
        "text_layer_types": ["indexed_attention", "sliding_attention"],
        "text_mlp_layer_types": ["dense", "sparse"],
        "text_per_layer_config": {},
        "text_index_head_dim": 32,
        "text_index_topk": 4,
        "text_n_routed_experts": 4,
        "text_shared_experts_intermediate_size": 16,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values.setdefault("text_num_key_value_heads", values["num_attention_heads"])
        values["encoder_seq_length"] = values["seq_length"]
        return values

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.image_token_id, self.video_token_id, self.audio_token_id}

    def create_pixel_values(self, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        return torch.randn(batch_size, 16, self.num_channels * self.patch_size**2, device=torch_device)

    def get_additional_inputs(self, config, input_ids, modality_inputs, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        input_ids[:, self.num_image_tokens : 2 * self.num_image_tokens] = config.video_token_id
        grid = torch.tensor([[1, 4, 4]], device=torch_device).repeat(batch_size, 1)
        return {
            "image_grid_thw": grid,
            "pixel_values_videos": modality_inputs.clone(),
            "video_grid_thw": grid.clone(),
        }


class Dots3NoteAudio2TextModelTester(ALMModelTester):
    base_model_class = Dots3NoteModel
    config_class = Dots3NoteConfig
    audio_mask_key = "chunk_sample_lengths"
    conditional_generation_class = Dots3NoteForConditionalGeneration

    small_config_overrides = {
        "audio_token_id": 5,
        "feat_seq_length": 16,
        "num_mel_bins": 8,
        "feature_size": 8,
        "hop_length": 4,
        "downsample_hidden_size": 4,
        "hidden_size": 64,
        "adapter_input_size": 64,
        "adapter_out_dim": 64,
        "num_attention_heads": 2,
        "head_dim": 16,
        "intermediate_size": 64,
        "vision_patch_size": 2,
        "vision_spatial_merge_size": 2,
        "vision_adapter_in_dim": 64,
        "vision_adapter_merge_size": 2,
        "vision_mlp_layer_types": ["dense", "sparse"],
        "vision_num_local_experts": 2,
        "vision_num_experts_per_tok": 2,
        "text_intermediate_size": 256,
        "text_moe_intermediate_size": 64,
        "text_q_lora_rank": 16,
        "text_kv_lora_rank": 16,
        "text_qk_rope_head_dim": 8,
        "text_qk_nope_head_dim": 8,
        "text_v_head_dim": 16,
        "text_layer_types": ["indexed_attention", "sliding_attention"],
        "text_mlp_layer_types": ["dense", "sparse"],
        "text_per_layer_config": {},
        "text_index_head_dim": 32,
        "text_index_topk": 4,
        "text_n_routed_experts": 4,
        "text_num_experts_per_tok": 2,
        "text_shared_experts_intermediate_size": 16,
        "text_initializer_range": 0.02,
        "text_tie_word_embeddings": False,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values.setdefault("text_num_key_value_heads", values["num_attention_heads"])
        values["encoder_seq_length"] = values["seq_length"]
        return values

    def create_audio_mask(self, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        return torch.ones(batch_size, self.feat_seq_length, device=torch_device, dtype=torch.long)

    def get_audio_embeds_mask(self, audio_mask):
        return audio_mask[:, ::8]

    def get_additional_inputs(self, config, input_ids, modality_inputs, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        return {
            "chunk_sample_lengths": torch.full(
                (batch_size,), self.feat_seq_length * self.hop_length, device=torch_device
            )
        }


@require_torch
class Dots3NoteVision2TextModelTest(VLMModelTest, UnittestCompatMixin):
    model_tester_class = Dots3NoteVision2TextModelTester
    test_all_params_have_gradient = False
    is_compression_based = True
    additional_model_inputs = ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"]
    # TODO: Cover packed/variable-resolution feature shapes instead of batch-first assertions.
    skip_test_image_features_output_shape = True
    skip_test_video_features_output_shape = True

    @unittest.skip("DSA/SWA require attention masks, which the Flash-only SDPA backend does not support.")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def _audio_features_prepare_config_and_inputs(self):
        self.skipTest("Audio features are covered by Dots3NoteAudio2TextModelTest")

    def test_get_image_features_attentions(self, modality="image"):
        """The reused GLM-OCR vision attention does not return weights, even when capture is requested."""
        config, inputs = getattr(self, f"_{modality}_features_prepare_config_and_inputs")()
        config.vision_config.output_attentions = True
        for model_class in self.all_model_classes:
            model = model_class(config).base_model.to(torch_device).eval()
            model.set_attn_implementation("eager")
            with torch.no_grad():
                for kwargs in ({}, {"output_attentions": True}):
                    outputs = getattr(model, f"get_{modality}_features")(**inputs, **kwargs)
                    self.assertIsNone(outputs.attentions)

    def test_get_video_features_attentions(self):
        self.test_get_image_features_attentions("video")


@require_torch
class Dots3NoteAudio2TextModelTest(ALMModelTest, UnittestCompatMixin):
    model_tester_class = Dots3NoteAudio2TextModelTester
    is_compression_based = True
    test_all_params_have_gradient = False
    additional_model_inputs = ["chunk_sample_lengths"]

    @unittest.skip("DSA/SWA require attention masks, which the Flash-only SDPA backend does not support.")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def _image_features_prepare_config_and_inputs(self):
        self.skipTest("Image features are covered by Dots3NoteVision2TextModelTest")

    def _video_features_prepare_config_and_inputs(self):
        self.skipTest("Video features are covered by Dots3NoteVision2TextModelTest")

    def _audio_features_prepare_config_and_inputs(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        return config, {key: inputs[key] for key in ("input_features", "chunk_sample_lengths")}


@slow
@require_torch
@require_torchvision
class Dots3NoteHubIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "hf-internal-testing/dummy-dots3"

    def test_text_generation(self):
        expected = Expectations(
            {
                ("cpu", None): (
                    "\ufffd3\u0229\u0016\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\u001f"
                    "\ufffd1\ufffd\u0016\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\u001f"
                    "\ufffdG\ufffd"
                ),
                ("cuda", None): (
                    "\ufffd3\u0229\u0016\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\u001f"
                    "\ufffd1\ufffd(\u007fj\ufffd<dots_function_response>H\u001f\ufffdG\ufffd\u007fj\ufffd"
                ),
                ("xpu", None): (
                    "\ufffd3\u0229\u0016\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\u001f"
                    "\ufffd1\ufffd(\u007fj\ufffd<dots_function_response>H\u001f\ufffdG\ufffd\u007fj\ufffd"
                ),
                ("tpu", None): (
                    "\ufffd3ȩ\x16\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\x1f\ufffd1\ufffd\x16\ufffd\ufffdG\ufffd\x7fj\ufffd<dots_function_response>H\x1f\ufffd"
                ),
            }
        )
        self._check_generation("text", None, "Briefly introduce yourself.", expected)

    def test_image_generation(self):
        expected = Expectations(
            {
                ("cpu", None): (
                    "\ufffd3\u0229(\u0006\ufffd<dots_function_response>H\u001f\ufffdG\ufffd\u007fj\ufffd<do"
                    "ts_function_response>H\u001f\ufffd1\ufffd\u0016H\u001f\ufffd1\ufffd\u0016"
                ),
                ("cuda", None): (
                    "\ufffd3\u0229\u0016\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\u001f"
                    "\ufffdG\ufffd\u007fj\ufffd<dots_function_response>H\u001f\ufffdG\ufffd\u007fj\ufffd<do"
                    "ts_function_response>H"
                ),
                ("xpu", None): (
                    "\ufffd3\u0229\u0016\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\u001f"
                    "\ufffdG\ufffd\u007fj\ufffd<dots_function_response>H\u001f\ufffdG\ufffd\u007fj\ufffd<do"
                    "ts_function_response>H"
                ),
                ("tpu", None): (
                    "\ufffd3ȩ\x16\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\x1f\ufffd1\ufffd(\x7fj\ufffd<dots_function_response>H\x1f\ufffdG\ufffd\x7fj\ufffd"
                ),
            }
        )
        url = "https://huggingface.co/datasets/hf-internal-testing/fixtures-captioning/resolve/main/cow_beach_1.png"
        self._check_generation("image", url, "What is shown in this image?", expected)

    def test_audio_generation(self):
        expected = Expectations(
            {
                (None, None): (
                    "\ufffd3\u0229\u0016H\u001f\ufffd1\ufffd\u0016H\u001f\ufffd1\ufffd\u0016H\u001f\ufffd1"
                    "\ufffd\u0016H\u001f\ufffdH"
                ),
            }
        )
        url = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/audio/mr_quiller.flac"
        self._check_generation("audio", url, "Transcribe this recording.", expected)

    def test_video_generation(self):
        expected = Expectations(
            {
                ("cpu", None): (
                    "\ufffd3\u0229\u0016\ufffd\ufffd\ufffd<no_think>\ufffd<dots_function_response>H\u001fW"
                    "\ufffd\ufffdd!\u0014\ufffdo\u001f\ufffd1\ufffd\u0016H\u001f\ufffd"
                ),
                ("cuda", None): (
                    "\ufffd3\u0229(\u007fj\ufffd<dots_function_response>H\u001f\ufffd1\ufffd\ufffd\ufffd"
                    "\ufffd<no_think>\ufffd<dots_function_response>H\u001f\ufffdG\ufffd\u007fj\ufffd<dots_f"
                    "unction_response>H"
                ),
                ("xpu", None): (
                    "\ufffd3\u0229(\u007fj\ufffd<dots_function_response>H\u001f\ufffd1\ufffd\ufffd\ufffd"
                    "\ufffd<no_think>\ufffd<dots_function_response>H\u001f\ufffdG\ufffd\u007fj\ufffd<dots_f"
                    "unction_response>H"
                ),
                ("tpu", None): (
                    "\ufffd3\u0229(\u007fj\ufffd<dots_function_response>H\u001f\ufffd1\ufffd\ufffd\ufffd"
                    "\ufffd<no_think>\ufffd<dots_function_response>H\u001f\ufffdG\ufffd\u007fj\ufffd<dots_f"
                    "unction_response>H"
                ),
            }
        )
        url = "https://huggingface.co/datasets/hf-internal-testing/fixtures_videos/resolve/main/tiny_video.mp4"
        self._check_generation("video", url, "Describe this video.", expected)

    def _check_generation(self, modality, url, question, expected):
        processor = AutoProcessor.from_pretrained(self.model_id)
        model, loading_info = AutoModelForMultimodalLM.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            experts_implementation="eager",
            output_loading_info=True,
        )
        model = model.to(torch_device).eval()
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            self.assertFalse(loading_info.get(key), loading_info)
        # Parameters matching `_keep_in_fp32_modules_strict` (e.g. the MoE router `gate.weight`) stay in fp32
        fp32_modules, _, _ = build_glob_alternation(list(model._keep_in_fp32_modules_strict))
        for name, parameter in model.named_parameters():
            expected_dtype = torch.float32 if fp32_modules.search(name) else torch.bfloat16
            self.assertEqual(parameter.dtype, expected_dtype, name)

        content = [] if url is None else [{"type": modality, "url": url_to_local_path(url)}]
        content.append({"type": "text", "text": question})
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(torch_device, dtype=model.dtype)
        logits = model(**inputs, use_cache=False).logits
        self.assertTrue(torch.isfinite(logits).all())
        if modality != "text":
            media_key = {"image": "pixel_values", "audio": "input_features", "video": "pixel_values_videos"}[modality]
            # Random weights may generate the same tokens for different media, so also check the logits depend on it.
            ablated_inputs = {**inputs, media_key: torch.zeros_like(inputs[media_key])}
            ablated_logits = model(**ablated_inputs, use_cache=False).logits
            self.assertGreater((logits.float() - ablated_logits.float()).abs().max().item(), 0)

        generated = model.generate(**inputs, do_sample=False, max_new_tokens=32)
        decoded = processor.batch_decode(generated[:, inputs.input_ids.shape[-1] :], skip_special_tokens=True)
        self.assertEqual(decoded[0], expected.get_expectation())
