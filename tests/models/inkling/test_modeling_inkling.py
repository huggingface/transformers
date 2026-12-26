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
"""Testing suite for the PyTorch Inkling model."""

import os
import tempfile
import unittest

import pytest
from huggingface_hub import download_bucket_files
from parameterized import parameterized
from safetensors.torch import load_file

from transformers import (
    AutoProcessor,
    InklingConfig,
    InklingTextConfig,
    is_torch_available,
)
from transformers.testing_utils import (
    cleanup,
    get_graph_break_reasons,
    require_torch,
    require_torch_accelerator,
    require_torch_bf16,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor, ids_tensor
from ...alm_tester import ALMModelTest, ALMModelTester
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers import InklingForCausalLM, InklingForConditionalGeneration, InklingModel, InklingTextModel


class InklingTextModelTester(CausalLMModelTester):
    if is_torch_available():
        config_class = InklingTextConfig
        base_model_class = InklingTextModel
        causal_lm_class = InklingForCausalLM

    small_config_overrides = {
        "num_hidden_layers": 2,
        # we want to test sharing on both types
        "layer_types": ["hybrid_sliding", "hybrid"],
        "mlp_layer_types": ["dense", "sparse"],
        # To activate moe blocks
        "moe_intermediate_size": 16,
        "n_routed_experts": 16,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values["swa_num_attention_heads"] = values["num_attention_heads"]
        values["swa_num_key_value_heads"] = values["num_key_value_heads"]
        values["swa_head_dim"] = values["head_dim"]
        return values


class InklingTextModelTests(CausalLMModelTest, unittest.TestCase):
    model_tester_class = InklingTextModelTester
    _torch_compile_train_cls = InklingForCausalLM if is_torch_available() else None
    model_split_percents = [0.5, 0.8, 0.9]

    @unittest.skip("MoE routing on a tiny randomly-initialized model makes the overfit target unstable.")
    def test_training_overfit(self):
        pass

    def test_dense_intermediate_size_keeps_expert_width(self):
        # Official checkpoints: `intermediate_size` is the routed experts' width and
        # `dense_intermediate_size` is the dense MLP's width.
        config = InklingTextConfig.from_dict({"intermediate_size": 2048, "dense_intermediate_size": 16384})
        self.assertEqual(config.intermediate_size, 16384)
        self.assertEqual(config.moe_intermediate_size, 2048)

        config = InklingTextConfig.from_dict({"intermediate_size": 3072, "dense_intermediate_size": 24576})
        self.assertEqual(config.intermediate_size, 24576)
        self.assertEqual(config.moe_intermediate_size, 3072)

    @parameterized.expand([("bfloat16", False), ("bfloat16", True), ("float32", True)])
    @require_torch_bf16
    def test_router_precision(self, dtype, use_autocast):
        dtype = getattr(torch, dtype)
        config = self.model_tester.get_config()
        config.num_experts_per_tok = 2
        model = InklingForCausalLM(config)
        gate = model.model.layers[1].mlp.gate
        with torch.no_grad():
            gate.weight.zero_()
            gate.weight[:8, 0].copy_(torch.tensor([6.25, 6.5, 7, 7.5, 8, 8.5, 9, 10]))
            gate.e_score_correction_bias.fill_(0.000123)
            gate.global_scale.fill_(1.234567)
        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)
            model = InklingForCausalLM.from_pretrained(tmp_dir, dtype=dtype).to(torch_device)

        loaded_gate = model.model.layers[1].mlp.gate
        hidden_states = torch.zeros(1, config.hidden_size, dtype=dtype, device=torch_device)
        hidden_states[..., 0] = 1
        with torch.autocast(device_type=hidden_states.device.type, dtype=torch.bfloat16, enabled=use_autocast):
            _, weights, indices, gammas = loaded_gate(hidden_states)

        # These exactly representable logits have distinct FP32 sigmoid scores, but all round to 1 in BF16.
        self.assertEqual(indices.sort().values.tolist(), [[6, 7]])
        torch.testing.assert_close(
            loaded_gate.e_score_correction_bias.cpu(), gate.e_score_correction_bias, rtol=0, atol=0
        )
        torch.testing.assert_close(loaded_gate.global_scale.cpu(), gate.global_scale, rtol=0, atol=0)
        self.assertEqual(weights.dtype, dtype)
        self.assertEqual(gammas.dtype, dtype)

    @require_torch_bf16
    def test_sdpa_padded_float32_model_under_bfloat16_autocast(self):
        config, input_ids, *_ = self.model_tester.prepare_config_and_inputs()
        model = InklingForCausalLM(config).to(torch_device)
        model.set_attn_implementation("sdpa")
        attention_mask = torch.ones_like(input_ids)
        attention_mask[0, :2] = 0
        with torch.autocast(device_type=torch_device, dtype=torch.bfloat16):
            logits = model(input_ids, attention_mask=attention_mask).logits
        self.assertTrue(torch.isfinite(logits).all())

    def test_transition_scores_with_unpadded_vocabulary(self):
        config = self.model_tester.get_config()
        config.unpadded_vocab_size = config.vocab_size - 1
        model = InklingForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[1, 3], [1, 4]], device=torch_device)
        output = model.generate(
            input_ids, max_new_tokens=1, do_sample=False, output_scores=True, return_dict_in_generate=True
        )

        scores = output.scores[0]
        self.assertEqual(scores.shape[-1], config.unpadded_vocab_size)
        for normalize in (False, True):
            with self.subTest(normalize=normalize):
                expected = scores.log_softmax(dim=-1) if normalize else scores
                expected = expected.gather(1, output.sequences[:, -1:])
                actual = model.compute_transition_scores(output.sequences, output.scores, normalize_logits=normalize)
                torch.testing.assert_close(actual, expected)

    def test_generate_static_cache_matches_dynamic_cache(self):
        """
        Verify that greedy generation with `cache_implementation="static"` succeeds and matches
        `cache_implementation="dynamic"` when sequence length exceeds `sliding_window_size` on `hybrid_sliding` layers.
        """
        config, input_ids, *_ = self.model_tester.prepare_config_and_inputs()
        config.sliding_window = 4
        config.sliding_window_size = 4
        config._attn_implementation = "eager"

        model = InklingForCausalLM(config).to(torch_device).eval()

        out_dynamic = model.generate(input_ids, max_new_tokens=5, cache_implementation="dynamic", do_sample=False)
        out_static = model.generate(input_ids, max_new_tokens=5, cache_implementation="static", do_sample=False)
        torch.testing.assert_close(out_static, out_dynamic)


class InklingAudio2TextModelTester(ALMModelTester):
    base_model_class = InklingModel
    conditional_generation_class = InklingForConditionalGeneration
    config_class = InklingConfig

    audio_mask_key = "audio_input_ids_mask"

    small_config_overrides = {
        "image_token_id": 4,
        "audio_token_id": 7,
        "pad_token_id": 0,
        "seq_length": 50,
        "feat_seq_length": 4,
        "n_mel_bins": 4,
        "mel_vocab_size": 8,
        "layer_types": ["hybrid_sliding", "hybrid"],
        "mlp_layer_types": ["dense", "sparse"],
        "moe_intermediate_size": 16,
        "n_routed_experts": 16,
        "head_dim": 16,
        "swa_num_attention_heads": 2,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 16,
        "patch_size": 5,
        "num_channels": 3,
    }

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.image_token_id}

    def create_attention_mask(self, input_ids):
        return input_ids.ne(self.pad_token_id).to(torch_device)

    def create_audio_features(self, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        # Quantized mel frames: (num_audios, num_frames, n_mel_bins)
        return ids_tensor([batch_size, self.feat_seq_length, self.n_mel_bins], self.mel_vocab_size)

    def get_audio_embeds_mask(self, audio_mask):
        return audio_mask

    def get_audio_feature_key(self):
        return "audio_input_ids"


@require_torch
class InklingAudio2TextModelTest(ALMModelTest, UnittestCompatMixin):
    model_tester_class = InklingAudio2TextModelTester
    test_all_params_have_gradient = False  # e-score correction bias is only used for expert routing
    # Audio embeddings are packed per valid frame, so last_hidden_state[0] is the total frame count, not batch size
    skip_test_audio_features_output_shape = True

    @unittest.skip(
        "Inkling chains tower namespace and internal renames, so intermediate source keys are absent after reverse mapping"
    )
    def test_reverse_loading_mapping(self):
        pass

    @unittest.skip("Inkling's audio tower is an embedding+norm module with no attention or hidden-state layers")
    def test_get_audio_features_hidden_states(self):
        pass

    @unittest.skip("Inkling's audio tower is an embedding+norm module with no attention or hidden-state layers")
    def test_get_audio_features_attentions(self):
        pass

    @unittest.skip("The tester has no image in input dict")
    def test_get_image_features_hidden_states(self):
        pass

    @unittest.skip("The tester has no image in input dict")
    def test_get_image_features_attentions(self):
        pass

    @parameterized.expand([True, False, None])
    @unittest.skip("The tester has no image in input dict")
    def test_get_image_features_output(self, return_dict: bool | None):
        pass

    @unittest.skip("The tester has no image in input dict")
    def test_get_image_features_pooler_output(self):
        pass

    @unittest.skip("The tester has no videos in input dict")
    def test_get_video_features_hidden_states(self):
        pass

    @unittest.skip("The tester has no videos in input dict")
    def test_get_video_features_attentions(self):
        pass

    @parameterized.expand([True, False, None])
    @unittest.skip("The tester has no videos in input dict")
    def test_get_video_features_output(self, return_dict: bool | None):
        pass

    @unittest.skip("The tester has no image in input dict")
    def test_generate_from_multimodal_encoder_outputs_and_raw_data(self):
        pass

    @unittest.skip("We need 4 layers to correctly test cache sharing.")
    def test_num_layers_is_small(self):
        pass

    @unittest.skip("Inkling needs correct embeddings for per-layer-input computation, random won't work!")
    def test_generate_from_random_inputs_embeds(self):
        pass

    @unittest.skip("Inkling requires an explicit prompt for generation")
    def test_generate_without_input_ids(self):
        pass

    @unittest.skip("Accelerate does not create a device map when the entire tiny model fits on CPU")
    def test_cpu_offload(self):
        pass

    @unittest.skip("Accelerate maps the entire tiny model to disk instead of producing a split device map")
    def test_disk_offload_bin(self):
        pass

    @unittest.skip("Accelerate maps the entire tiny model to disk instead of producing a split device map")
    def test_disk_offload_safetensors(self):
        pass

    @unittest.skip("Randomly initialized Inkling MoE routers are too sensitive to tiny eager/FA2 input differences")
    def test_flash_attn_2_inference_equivalence(self):
        pass

    @unittest.skip("Randomly initialized Inkling MoE routers are too sensitive to tiny eager/FA2 input differences")
    def test_flash_attn_2_inference_equivalence_right_padding(self):
        pass

    @unittest.skip(
        reason="Inkling attention always adds a relative position bias, which requires a float additive mask that is incompatible with the SDPA flash backend"
    )
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    @unittest.skip(
        reason="The audio tower and embeddings are non-splittable and hold almost all of the weights, so device_map='auto' can't split the model across GPUs"
    )
    def test_model_parallelism(self):
        pass

    @pytest.mark.torch_compile_test
    def test_padded_audio_forward_has_no_graph_breaks(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        self.assertFalse(inputs_dict["audio_input_ids_mask"].bool().all(), "the inputs must contain padded frames")
        model = InklingModel(config).to(torch_device).eval()

        with torch.no_grad():
            self.assertEqual(get_graph_break_reasons(model, inputs_dict), [])

            torch._dynamo.reset()
            compiled = torch.compile(model, backend="eager", fullgraph=True)(**inputs_dict)
            eager = model(**inputs_dict)

        torch.testing.assert_close(compiled.last_hidden_state, eager.last_hidden_state)


class InklingVision2TextModelTester(VLMModelTester):
    base_model_class = InklingModel
    conditional_generation_class = InklingForConditionalGeneration
    config_class = InklingConfig

    small_config_overrides = {
        "image_token_id": 4,
        "audio_token_id": 8,
        "seq_length": 25,
        "num_image_tokens": 1,
        "patch_size": 5,
        "temporal_patch_size": 2,
        "layer_types": ["hybrid_sliding", "hybrid"],
        "mlp_layer_types": ["dense", "sparse"],
        "moe_intermediate_size": 16,
        "n_routed_experts": 16,
        "swa_num_attention_heads": 2,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 16,
        "n_mel_bins": 4,
        "mel_vocab_size": 8,
    }

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.audio_token_id}

    def create_attention_mask(self, input_ids):
        return input_ids.ne(self.pad_token_id).to(torch_device)

    def create_pixel_values(self, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        # One packed patch per image placeholder: (num_patches, time, height, width, channels)
        return floats_tensor(
            [batch_size, self.temporal_patch_size, self.patch_size, self.patch_size, self.num_channels]
        )

    def place_image_tokens(self, input_ids, config):
        # override - model always generates encoded-images of one-token each
        image_token_id = getattr(config, "image_token_id", self.image_token_id)
        # Clear any accidental image tokens first
        input_ids = input_ids.clone()
        input_ids[input_ids == image_token_id] = self.bos_token_id
        # Place image tokens at the start
        input_ids[:, : self.num_image_tokens] = image_token_id
        return input_ids


@require_torch
class InklingVision2TextModelTest(VLMModelTest, UnittestCompatMixin):
    model_tester_class = InklingVision2TextModelTester
    test_all_params_have_gradient = False  # e-score correction bias is only used for expert routing
    test_torch_exportable = False  # data-dependent control flow in the HMLP vision tower (time/space folding)
    model_split_percents = [0.85, 0.9]

    @unittest.skip(
        "Inkling chains tower namespace and internal renames, so intermediate source keys are absent after reverse mapping"
    )
    def test_reverse_loading_mapping(self):
        pass

    def test_training(self):
        # Overwrite to test training with text-only samples, should not raise errors
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True

        model = InklingForConditionalGeneration(config)
        model.to(torch_device)
        model.train()
        inputs = self._prepare_for_class(inputs_dict, InklingForConditionalGeneration, return_labels=True)
        loss = model(**inputs).loss
        loss.backward()

        # pop out image-related inputs and try to run forward
        inputs.pop("pixel_values", None)
        loss = model(**inputs).loss
        loss.backward()

    def test_bfloat16_model_with_float32_pixel_values(self):
        # The processor returns float32 pixel values, and the checkpoints load in bfloat16 (#51047)
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = InklingForConditionalGeneration(config).to(torch_device, dtype=torch.bfloat16).eval()
        self.assertEqual(inputs_dict["pixel_values"].dtype, torch.float32)
        with torch.no_grad():
            model(**inputs_dict)

    @unittest.skip("The tester has no audios in input dict")
    def test_get_audio_features_hidden_states(self):
        pass

    @unittest.skip("The tester has no audios in input dict")
    def test_get_audio_features_attentions(self):
        pass

    @parameterized.expand([True, False, None])
    @unittest.skip("The tester has no audios in input dict")
    def test_get_audio_features_output(self, return_dict: bool | None):
        pass

    @unittest.skip("Inkling's HMLP vision tower has no attention or hidden-state outputs")
    def test_get_image_features_hidden_states(self):
        pass

    @unittest.skip("Inkling's HMLP vision tower has no attention or hidden-state outputs")
    def test_get_image_features_attentions(self):
        pass

    @unittest.skip("The tester has no videos in input dict")
    def test_get_video_features_hidden_states(self):
        pass

    @unittest.skip("The tester has no videos in input dict")
    def test_get_video_features_attentions(self):
        pass

    @parameterized.expand([True, False, None])
    @unittest.skip("The tester has no videos in input dict")
    def test_get_video_features_output(self, return_dict: bool | None):
        pass

    @unittest.skip("We need 4 layers to correctly test cache sharing.")
    def test_num_layers_is_small(self):
        pass

    @unittest.skip("Inkling needs correct embeddings for per-layer-input computation, random won't work!")
    def test_generate_from_random_inputs_embeds(self):
        pass

    @unittest.skip("Inkling requires an explicit prompt for generation")
    def test_generate_without_input_ids(self):
        pass

    @unittest.skip(
        reason="Inkling attention always adds a relative position bias, which requires a float additive mask that is incompatible with the SDPA flash backend"
    )
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    @unittest.skip(
        reason="The vision tower and embeddings are non-splittable and hold almost all of the weights, so device_map='auto' can't split the model across GPUs"
    )
    def test_model_parallelism(self):
        pass

    @unittest.skip(
        "Randomly starts failing after module order changed in the __init__ because accelertate is not robust enough"
    )
    def test_cpu_offload(self):
        pass

    @unittest.skip(
        "Randomly starts failing after module order changed in the __init__ because accelertate is not robust enough"
    )
    def test_disk_offload_bin(self):
        pass

    @unittest.skip(
        "Randomly starts failing after module order changed in the __init__ because accelertate is not robust enough"
    )
    def test_disk_offload_safetensors(self):
        pass


@slow
@require_torch_accelerator
class InklingIntegrationTest(unittest.TestCase):
    """Validate the Inkling next-token distribution against sglang, across every input modality.

    reproducer (single sglang Engine, all cases, uploads the golden to
    ``hf://buckets/hf-internal-testing/tml-integration-tests/<case>/expected_next_token_logprobs.safetensors``):
        ~/tml/reproducers/reproducer_logits.py
    gist: https://gist.github.com/eustlb/cb2a5df1676911fa0eb07d0a76a38ae7
    """

    IMAGE_URL = (
        "https://huggingface.co/datasets/hf-internal-testing/fixtures-coco/resolve/main/val2017/000000039769.jpg"
    )
    IMAGE_URL_2 = (
        "https://huggingface.co/datasets/hf-internal-testing/fixtures-coco/resolve/main/val2017/000000000139.jpg"
    )
    AUDIO_URL = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/zs_medium.wav"
    AUDIO_URL_2 = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/zs_short.wav"

    @classmethod
    def setUpClass(cls):
        cls.checkpoint_name = "hf-internal-testing/tiny-inkling"
        cls.bucket = "hf-internal-testing/inkling-integration-test"
        cls.processor = AutoProcessor.from_pretrained(cls.checkpoint_name)
        cls.model = InklingForConditionalGeneration.from_pretrained(cls.checkpoint_name, device_map=torch_device)

    @classmethod
    def tearDownClass(cls):
        del cls.model
        cleanup(torch_device, gc_collect=True)

    def _load_expected_logprobs(self, case: str):
        remote = f"{case}/expected_next_token_logprobs.safetensors"
        with tempfile.TemporaryDirectory() as tmp:
            local = os.path.join(tmp, "expected_next_token_logprobs.safetensors")
            download_bucket_files(self.bucket, files=[(remote, local)])
            return load_file(local)["next_token_logprobs"]

    def _assert_next_token_logprobs(self, case: str, messages: list):
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device, dtype=self.model.dtype)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float().cpu()
        logprobs = torch.log_softmax(logits, dim=-1)

        expected_logprobs = self._load_expected_logprobs(case)

        self.assertEqual(tuple(logprobs.shape), tuple(expected_logprobs.shape))
        torch.testing.assert_close(logprobs.exp(), expected_logprobs.exp(), rtol=1e-3, atol=1e-4)

    def test_text_next_token_logprobs(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "What is the capital of France?"}]}]
        self._assert_next_token_logprobs("text", messages)

    def test_image_next_token_logprobs(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is shown in this image?"},
                    {"type": "image", "url": self.IMAGE_URL},
                ],
            }
        ]
        self._assert_next_token_logprobs("image", messages)

    def test_audio_next_token_logprobs(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is said in this clip?"},
                    {"type": "audio", "url": self.AUDIO_URL},
                ],
            }
        ]
        self._assert_next_token_logprobs("audio", messages)

    def test_image_audio_next_token_logprobs(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the image and tell me what is said in the clip."},
                    {"type": "image", "url": self.IMAGE_URL},
                    {"type": "audio", "url": self.AUDIO_URL},
                ],
            }
        ]
        self._assert_next_token_logprobs("image_audio", messages)

    def test_multi_image_next_token_logprobs(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these two images."},
                    {"type": "image", "url": self.IMAGE_URL},
                    {"type": "image", "url": self.IMAGE_URL_2},
                ],
            }
        ]
        self._assert_next_token_logprobs("multi_image", messages)

    def test_multi_audio_next_token_logprobs(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is said in these two clips?"},
                    {"type": "audio", "url": self.AUDIO_URL},
                    {"type": "audio", "url": self.AUDIO_URL_2},
                ],
            }
        ]
        self._assert_next_token_logprobs("multi_audio", messages)
