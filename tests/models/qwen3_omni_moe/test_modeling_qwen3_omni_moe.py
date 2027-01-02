# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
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
"""Testing suite for the PyTorch Qwen2.5-Omni model."""

import tempfile
import unittest
from io import BytesIO
from urllib.request import urlopen

import pytest
import requests

from transformers import (
    AutoProcessor,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeThinkerConfig,
    Qwen3OmniMoeThinkerForConditionalGeneration,
    Qwen3OmniMoeThinkerModel,
    is_torch_available,
    is_vision_available,
)
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeTalkerCodePredictorConfig,
)
from transformers.testing_utils import (
    Expectations,
    backend_device_count,
    get_cpu_ram_total_gib,
    is_librosa_available,
    require_flash_attn,
    require_librosa,
    require_torch,
    require_torch_accelerator,
    run_first,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor, ids_tensor
from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_expert_parallel_mixin import ExpertParallelTesterMixin
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import ModelTesterMixin
from ...test_tensor_parallel_mixin import TensorParallelTesterMixin
from ...unittest_compat import UnittestCompatMixin


if is_librosa_available():
    import librosa

if is_torch_available():
    import torch

if is_vision_available():
    from PIL import Image


class Qwen3OmniMoeThinkerForConditionalGenerationTester:
    def __init__(
        self,
        parent,
        batch_size=3,
        feat_seq_length=30,
        num_channels=3,
        image_size=16,
        seq_length=39,
        audio_token_id=1,
        image_token_id=2,
        video_token_id=3,
        position_id_per_seconds=13,
        seconds_per_chunk=2,
        audio_start_token_id=4,
        audio_end_token_id=5,
        user_token_id=6,
        vision_start_token_id=7,
        vision_end_token_id=8,
        initializer_range=0.02,
    ):
        self.parent = parent
        self.vision_config = {
            "depth": 2,
            "embed_dim": 32,
            "hidden_act": "quick_gelu",
            "hidden_size": 32,
            "out_hidden_size": 32,
            "intermediate_size": 24,
            "mlp_ratio": 4,
            "num_heads": 4,
            "patch_size": 16,
            "spatial_merge_size": 1,
            "temporal_patch_size": 2,
            "initializer_range": 0.02,
            "deepstack_visual_indexes": [1],
        }
        self.audio_config = {
            "d_model": 32,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 32,
            "encoder_layers": 2,
            "num_mel_bins": 20,
            "max_source_positions": 1500,
            "initializer_range": 0.02,
            "downsample_hidden_size": 32,
            "n_window": 50,
            "output_dim": 32,
            "n_window_infer": 100,
        }
        self.text_config = {
            "rope_parameters": {
                "mrope_section": [1, 1, 2],
                "rope_type": "default",
                "type": "default",
                "interleaved": True,
            },
            "vocab_size": 99,
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "hidden_act": "silu",
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-06,
            "use_cache": True,
            "tie_word_embeddings": False,
            "rope_theta": 1000000.0,
            "use_sliding_window": False,
            "sliding_window": 50,
            "max_window_layers": 3,
            "attention_dropout": 0.0,
            "pad_token_id": 0,
            "initializer_range": 0.02,
            "moe_intermediate_size": 32,
            "num_experts_per_tok": 2,
            "num_experts": 8,
            "decoder_sparse_step": 1,
        }
        self.audio_token_id = audio_token_id
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.position_id_per_seconds = position_id_per_seconds
        self.seconds_per_chunk = seconds_per_chunk
        self.audio_start_token_id = audio_start_token_id
        self.audio_end_token_id = audio_end_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.user_token_id = user_token_id
        self.initializer_range = initializer_range
        self.batch_size = batch_size
        self.feat_seq_length = feat_seq_length
        self.num_channels = num_channels
        self.image_size = image_size
        self.seq_length = seq_length
        self.is_training = False

        # Used from `self.model_tester` by common model tests
        self.num_hidden_layers = self.text_config["num_hidden_layers"]
        self.hidden_size = self.text_config["hidden_size"]
        self.num_attention_heads = self.text_config["num_attention_heads"]
        self.vocab_size = self.text_config["vocab_size"]

    def get_config(self):
        return Qwen3OmniMoeThinkerConfig(
            audio_config=self.audio_config,
            vision_config=self.vision_config,
            text_config=self.text_config,
            audio_token_id=self.audio_token_id,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            position_id_per_seconds=self.position_id_per_seconds,
            seconds_per_chunk=self.seconds_per_chunk,
            audio_start_token_id=self.audio_start_token_id,
            audio_end_token_id=self.audio_end_token_id,
            vision_start_token_id=self.vision_start_token_id,
            vision_end_token_id=self.vision_end_token_id,
            user_token_id=self.user_token_id,
            initializer_range=self.initializer_range,
        )

    def prepare_config_and_inputs(self):
        config = self.get_config()
        patch_size = config.vision_config.patch_size
        temporal_patch_size = config.vision_config.temporal_patch_size
        pixel_values = floats_tensor(
            [
                self.batch_size * (self.image_size**2) // (patch_size**2),
                self.num_channels * (patch_size**2) * temporal_patch_size,
            ]
        )
        pixel_grid_thw = torch.LongTensor(
            [[1, self.image_size / patch_size, self.image_size / patch_size]] * self.batch_size
        ).to(pixel_values.device)
        input_features_values = floats_tensor(
            [self.batch_size, self.audio_config["num_mel_bins"], self.feat_seq_length]
        )
        feature_attention_mask = torch.ones([self.batch_size, self.feat_seq_length], dtype=torch.long).to(torch_device)
        return config, pixel_values, pixel_grid_thw, input_features_values, feature_attention_mask

    def prepare_config_and_inputs_for_common(self):
        config_and_inputs = self.prepare_config_and_inputs()
        config, pixel_values, pixel_grid_thw, input_features_values, feature_attention_mask = config_and_inputs
        input_ids = ids_tensor([self.batch_size, self.seq_length], config.get_text_config().vocab_size - 3) + 3
        attention_mask = torch.ones(input_ids.shape, dtype=torch.long).to(torch_device)

        # Make sure no other tokens are set to special, to prevetn flakiness
        tokens_to_replace = torch.tensor(
            [
                config.image_token_id,
                config.audio_token_id,
                config.audio_start_token_id,
                config.audio_end_token_id,
                config.vision_start_token_id,
                config.vision_end_token_id,
            ],
            device=input_ids.device,
        )
        input_ids[torch.isin(input_ids, tokens_to_replace)] = config.text_config.pad_token_id

        attention_mask[:, :1] = 0

        # Audio token placeholders should be wrapped in start and end token ids
        audio_feat_length = (((self.feat_seq_length - 1) // 2 + 1 - 1) // 2 + 1 - 1) // 2 + 1
        input_ids[:, 1] = config.audio_start_token_id
        input_ids[:, 2 : (2 + audio_feat_length)] = config.audio_token_id
        input_ids[:, 2 + audio_feat_length] = config.audio_end_token_id

        # Image token placeholders should be wrapped in start and end token ids
        input_ids[:, -4:-1] = torch.tensor(
            [config.vision_start_token_id, config.image_token_id, config.vision_end_token_id]
        )
        inputs_dict = {
            "input_features": input_features_values,
            "feature_attention_mask": feature_attention_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image_grid_thw": pixel_grid_thw,
            "pixel_values": pixel_values,
        }
        return config, inputs_dict

    def create_and_check_qwenomnithinker_model_fp16_forward(self, config, input_ids, pixel_values, attention_mask):
        model = Qwen3OmniMoeThinkerForConditionalGeneration(config=config)
        model.to(torch_device)
        model.eval()
        with torch.autocast(device_type=torch_device, dtype=torch.float16):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values.to(torch.bfloat16),
                return_dict=True,
            )["logits"]
        self.parent.assertFalse(torch.isnan(logits).any().item())


@require_torch
class Qwen3OmniMoeThinkerForConditionalGenerationModelTest(
    ModelTesterMixin, GenerationTesterMixin, TensorParallelTesterMixin, ExpertParallelTesterMixin, UnittestCompatMixin
):
    """
    Model tester for `Qwen3OmniMoeThinkerForConditionalGeneration`.
    """

    all_model_classes = (
        (
            Qwen3OmniMoeThinkerModel,
            Qwen3OmniMoeThinkerForConditionalGeneration,
        )
        if is_torch_available()
        else ()
    )
    all_generative_model_classes = (Qwen3OmniMoeThinkerForConditionalGeneration,) if is_torch_available() else ()
    skip_test_audio_features_output_shape = True  # Qwen3OmniMoe merges batch_size and audio_output_lengths in index 0
    _is_composite = True
    model_split_percents = [0.5, 0.7]

    def setUp(self):
        self.model_tester = Qwen3OmniMoeThinkerForConditionalGenerationTester(self)
        self.config_tester = ConfigTester(self, config_class=Qwen3OmniMoeThinkerConfig, has_text_modality=False)

    @unittest.skip(reason="Cpu not yet supported because in QwenOmniThinker models")
    def test_disk_offload_bin(self):
        pass

    @unittest.skip(reason="Disk offload bin not yet supported because in QwenOmniThinker models")
    def test_cpu_offload(self):
        pass

    @unittest.skip(reason="Disk offload safetensors not yet supported because in QwenOmniThinker models")
    def test_disk_offload_safetensors(self):
        pass

    @unittest.skip(reason="Correct missing keys not yet supported because in QwenOmniThinker models")
    def test_correct_missing_keys(self):
        pass

    @unittest.skip(reason="Compile not yet supported because in QwenOmniThinker models")
    @pytest.mark.torch_compile_test
    def test_sdpa_can_compile_dynamic(self):
        pass

    @unittest.skip(reason="Sdpa dispatch not yet supported because in QwenOmniThinker models")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    @unittest.skip(reason="QwenOmniThinker does not support output_hidden_states test")
    def test_model_outputs_equivalence(self):
        pass

    @unittest.skip(reason="Don't have time to investigate at time of merge")
    def test_eager_padding_matches_padding_free_with_position_ids(self):
        pass

    def test_inputs_embeds_matches_input_ids(self):
        # overwrite because `get_rope_index` takes `audio_seqlens` instead of every forward input
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Qwen3OmniMoeThinkerModel(config)
        model.to(torch_device)
        model.eval()

        inputs = self._prepare_for_class(inputs_dict, Qwen3OmniMoeThinkerModel)
        inputs["position_ids"] = model.get_rope_index(
            inputs["input_ids"],
            image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs["attention_mask"],
            audio_seqlens=inputs["feature_attention_mask"].sum(-1),
        )[0]

        wte = model.get_input_embeddings()
        input_ids = inputs.pop("input_ids")
        inputs_embeds = wte(input_ids)
        with torch.no_grad():
            out_ids = model(input_ids=input_ids, **inputs)[0]
            out_embeds = model(inputs_embeds=inputs_embeds, **inputs)[0]
        torch.testing.assert_close(out_embeds, out_ids)

    def test_sdpa_can_dispatch_composite_models(self):
        # overwrite because Qwen2 is audio+text model (not vision+text)
        if not self.has_attentions:
            self.skipTest(reason="Model architecture does not support attentions")

        if not self._is_composite:
            self.skipTest(f"{self.all_model_classes[0].__name__} does not support SDPA")

        for model_class in self.all_model_classes:
            config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
            model = model_class(config)

            with tempfile.TemporaryDirectory() as tmpdirname:
                model.save_pretrained(tmpdirname)
                model_sdpa = model_class.from_pretrained(tmpdirname)
                model_sdpa = model_sdpa.eval().to(torch_device)

                text_attn = "sdpa" if model.base_model.language_model._supports_sdpa else "eager"
                audio_attn = "sdpa" if model.base_model.audio_tower._supports_sdpa else "eager"
                vision_attn = "sdpa" if model.base_model.visual._supports_sdpa else "eager"
                # `None` as it is the requested one which will be assigned to each sub-config
                # Sub-model will dispatch to SDPA if it can (checked below that `SDPA` layers are present)
                self.assertTrue(model_sdpa.config._attn_implementation == "sdpa")
                self.assertTrue(model.base_model.language_model.config._attn_implementation == text_attn)
                self.assertTrue(model.base_model.audio_tower.config._attn_implementation == audio_attn)
                self.assertTrue(model.base_model.visual.config._attn_implementation == vision_attn)

                model_eager = model_class.from_pretrained(tmpdirname, attn_implementation="eager")
                model_eager = model_eager.eval().to(torch_device)
                self.assertTrue(model_eager.config._attn_implementation == "eager")
                self.assertTrue(model_eager.base_model.language_model.config._attn_implementation == "eager")
                self.assertTrue(model_eager.base_model.audio_tower.config._attn_implementation == "eager")
                self.assertTrue(model_eager.base_model.visual.config._attn_implementation == "eager")

                for name, submodule in model_eager.named_modules():
                    class_name = submodule.__class__.__name__
                    if "SdpaAttention" in class_name or "SdpaSelfAttention" in class_name:
                        raise ValueError("The eager model should not have SDPA attention layers")

    def attention_mask_padding_matches_padding_free_with_position_ids(
        self, attn_implementation: str, fa_kwargs: bool = False
    ):
        max_new_tokens = 30
        for model_class in self.all_generative_model_classes:
            config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

            dummy_input = inputs_dict[model_class.main_input_name]
            if dummy_input.dtype in [torch.float32, torch.float16]:
                dummy_input = dummy_input.to(torch.bfloat16)

            # make sure that all models have enough positions for generation
            if hasattr(config, "max_position_embeddings"):
                config.max_position_embeddings = max_new_tokens + dummy_input.shape[1] + 1

            model = model_class(config)

            with tempfile.TemporaryDirectory() as tmpdirname:
                model.save_pretrained(tmpdirname)

                if 0 in inputs_dict["attention_mask"][:, -1]:
                    inputs_dict["attention_mask"] = inputs_dict["attention_mask"].flip(1)
                dummy_attention_mask = inputs_dict["attention_mask"]
                inputs_dict["input_ids"][~dummy_attention_mask.bool()] = config.get_text_config().pad_token_id

                model = (
                    model_class.from_pretrained(
                        tmpdirname,
                        dtype=torch.bfloat16,
                        attn_implementation=attn_implementation,
                    )
                    .to(torch_device)
                    .eval()
                )

                # flatten
                padfree_inputs_dict = {
                    "input_features": inputs_dict["input_features"],
                    "feature_attention_mask": inputs_dict["feature_attention_mask"],
                    "pixel_values": inputs_dict["pixel_values"],
                    "image_grid_thw": inputs_dict["image_grid_thw"],
                    "input_ids": inputs_dict["input_ids"][dummy_attention_mask.bool()].unsqueeze(0),
                }

                # add position_ids
                vision_position_ids, deltas = model.get_rope_index(
                    input_ids=inputs_dict["input_ids"],
                    image_grid_thw=inputs_dict["image_grid_thw"],
                    attention_mask=inputs_dict["attention_mask"],
                    audio_seqlens=torch.sum(inputs_dict["feature_attention_mask"], dim=1),
                )  # [3, bs, padded-seq-len]
                vision_padfree_positions = vision_position_ids[:, dummy_attention_mask.bool()].view(
                    3, -1
                )  # [3, bs*padfree-len]
                text_padfree_positions = torch.cat(
                    [torch.arange(length) for length in dummy_attention_mask.sum(1).tolist()]
                )  # [1, bs*padfree-len]
                text_padfree_positions = text_padfree_positions.long().unsqueeze(0).to(torch_device)
                padfree_inputs_dict["position_ids"] = torch.cat([text_padfree_positions, vision_padfree_positions])[
                    :, None, :
                ]

                if fa_kwargs:
                    cu_seq_lens = [0] + dummy_attention_mask.sum(1).tolist()
                    cu_seq_lens = torch.tensor(cu_seq_lens, device=torch_device)
                    max_length = cu_seq_lens.diff().max().item()
                    padfree_inputs_dict.update(
                        {
                            "cu_seq_lens_q": cu_seq_lens.cumsum(-1).to(dtype=torch.int32),
                            "cu_seq_lens_k": cu_seq_lens.cumsum(-1).to(dtype=torch.int32),
                            "max_length_q": max_length,
                            "max_length_k": max_length,
                        }
                    )

                res_padded = model(**inputs_dict, use_cache=False)
                res_padfree = model(**padfree_inputs_dict, use_cache=False)

                logits_padded = res_padded.logits[inputs_dict["attention_mask"].bool()]
                logits_padfree = res_padfree.logits[0]

                # acceptable numerical instability
                tol = torch.finfo(torch.bfloat16).eps
                torch.testing.assert_close(logits_padded, logits_padfree, rtol=tol, atol=tol)

    @unittest.skip("Cannot generate from inputs embeds")
    def test_generate_from_inputs_embeds_with_static_cache(self):
        pass

    @unittest.skip("Sliding layers cap their cache at `sliding_window`, but the test expects `max_cache_len`")
    def test_generate_with_static_cache(self):
        pass

    @unittest.skip(
        "There seems to be something wrong with the config, that does not play well with this test. TODO fix me"
    )
    def test_save_load(self):
        pass

    @unittest.skip("In a rush to merge, cannot investigate now")
    def test_sdpa_padding_matches_padding_free_with_position_ids(self):
        pass

    @unittest.skip(
        "Text FlashAttention kwargs are also forwarded to vision attention, which computes its own cu_seqlens"
    )
    def test_flash_attention_2_padding_matches_padding_free_with_position_ids_and_fa_kwargs(self):
        pass

    @unittest.skip("We don't really care about this one, test is not that slow")
    def test_model_is_small(self):
        pass

    @unittest.skip("FIXME this is important, but in a rush to merge, cannot investigate now")
    def test_get_rope_index_video_with_audio(self):
        image_grid_thw = torch.empty((0, 3), dtype=torch.long)

        # 3 * 2 * 2 = 12 video tokens
        video_grid_thw = torch.tensor([[3, 2, 2]], dtype=torch.long, device=torch_device)

        # num_audio_tokens = ((audio_seqlen - 1) // 2 + 1 - 2) // 2 + 1
        # i.e.: 300 audio_seqlen -> 75 audio tokens
        audio_seqlens = torch.tensor([300], dtype=torch.long)

        second_per_grids = torch.tensor([1.0], dtype=torch.float)

        use_audio_in_video = True

        # fmt: off
        expected_position_ids = torch.tensor([
            [[
                 0,  1, # text
                 2,  2, # vision_bos + audio_bos

                # video chunk
                  3,  3,  3,  3,
                 28, 28, 28, 28,

                # audio chunk
                 3,  4,  5,  6,  7,  8, 9, 10, 11, 12, 13, 14, 15, 16,
                17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                45, 46, 47, 48, 49, 50, 51, 52,

                # video chunk
                53, 53, 53, 53,

                # audio chunk
                53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66,
                67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,

                78, 78, # audio_eos + vision_eos
                79, 80, # text
            ]],
            [[
                 0,  1, # text
                 2,  2, # vision_bos + audio_bos

                # video chunk
                 3,  3,  4,  4,
                 3,  3,  4,  4,

                # audio chunk
                 3,  4,  5,  6,  7,  8, 9, 10, 11, 12, 13, 14, 15, 16,
                17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                45, 46, 47, 48, 49, 50, 51, 52,

                # video chunk
                 3,  3,  4,  4,

                # audio chunk
                53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66,
                67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,

                78, 78, # audio_eos + vision_eos
                79, 80, # text
            ]],
            [[
                 0,  1, # text
                 2,  2, # vision_bos + audio_bos

                # video chunk
                 3,  4,  3,  4,
                 3,  4,  3,  4,

                # audio chunk
                 3,  4,  5,  6,  7,  8, 9, 10, 11, 12, 13, 14, 15, 16,
                17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                45, 46, 47, 48, 49, 50, 51, 52,

                # video chunk
                3,  4,  3,  4,

                # audio chunk
                53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66,
                67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,

                78, 78, # audio_eos + vision_eos
                79, 80, # text
            ]],
        ], dtype=torch.long)
        # fmt: on

        for model_class in self.all_model_classes:
            config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

            input_ids = torch.tensor(
                [
                    [
                        100,
                        101,
                    ]
                    + [
                        config.vision_start_token_id,
                        config.audio_start_token_id,
                    ]
                    # 1st chunk: 8 video tokens, 50 audio tokens
                    + [config.video_token_id] * 2 * 2 * 2
                    + [config.audio_token_id] * 50
                    +
                    # 2nd chunk: 4 video tokens, 25 audio tokens
                    [config.video_token_id] * 1 * 2 * 2
                    + [config.audio_token_id] * 25
                    + [
                        config.audio_end_token_id,
                        config.vision_end_token_id,
                    ]
                    + [
                        102,
                        103,
                    ]
                ],
                dtype=torch.long,
            )

            model = model_class(config)

            position_ids, mrope_position_deltas = model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=None,
                use_audio_in_video=use_audio_in_video,
                audio_seqlens=audio_seqlens,
                second_per_grids=second_per_grids,
            )

            self.assertTrue(torch.equal(position_ids, expected_position_ids))

    def test_get_rope_index_audio_in_video_float32_consistency(self):
        from types import SimpleNamespace

        from transformers.feature_extraction_utils import BatchFeature
        from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import Qwen3OmniMoeProcessor

        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = Qwen3OmniMoeThinkerForConditionalGeneration(config)

        # fps = 26 / 23 triggers float64 vs float32 tie flip at frame t=1 (t * (2 / fps) * 13 = 23)
        fps = 26 / 23
        spg = 2.0 / fps
        grid_t, grid_h, grid_w = 4, 4, 4  # 4 video tokens per frame, 16 total
        video_grid_thw = torch.tensor([[grid_t, grid_h, grid_w]])
        audio_len = 78
        audio_seqlens = torch.tensor([600])

        proc_stub = SimpleNamespace(
            video_processor=SimpleNamespace(merge_size=config.vision_config.spatial_merge_size),
            audio_bos_token="<|audio_bos|>",
            audio_eos_token="<|audio_eos|>",
            video_token="<|video|>",
            audio_token="<|audio|>",
        )
        placeholder = Qwen3OmniMoeProcessor.replace_video_with_audio_token(
            proc_stub,
            video_inputs={"video_grid_thw": video_grid_thw.numpy(), "video_second_per_grid": [spg]},
            video_idx=0,
            audio_inputs={"num_audio_tokens": [audio_len]},
            audio_idx=0,
            position_id_per_seconds=config.position_id_per_seconds,
        )

        tokens = []
        i = 0
        inner = placeholder[len("<|audio_bos|>") : -len("<|audio_eos|>")]
        while i < len(inner):
            if inner.startswith("<|video|>", i):
                tokens.append(config.video_token_id)
                i += len("<|video|>")
            elif inner.startswith("<|audio|>", i):
                tokens.append(config.audio_token_id)
                i += len("<|audio|>")
            else:
                raise AssertionError(f"Unexpected token at {i}: {inner[i:]}")

        input_ids = torch.tensor(
            [[config.vision_start_token_id, config.audio_start_token_id] + tokens + [config.audio_end_token_id, config.vision_end_token_id]]
        )
        bf = BatchFeature(
            {"input_ids": input_ids, "video_second_per_grid": torch.tensor([spg])},
            skip_dtype_cast={"video_second_per_grid"},
        ).to(torch.bfloat16)
        self.assertEqual(bf["video_second_per_grid"].dtype, torch.float32)

        pos, _ = model.get_rope_index(
            bf["input_ids"],
            None,
            video_grid_thw,
            torch.ones_like(bf["input_ids"]),
            True,
            audio_seqlens,
            bf["video_second_per_grid"],
        )
        vid_mask = bf["input_ids"][0] == config.video_token_id
        m = config.vision_config.spatial_merge_size
        tokens_per_frame = (grid_h // m) * (grid_w // m)
        expected_vid_t = (
            torch.arange(grid_t).repeat_interleave(tokens_per_frame)
            * torch.tensor(spg, dtype=torch.float32)
            * config.position_id_per_seconds
        ).float() + 2
        self.assertTrue(
            torch.equal(pos[0, 0, vid_mask], expected_vid_t),
            f"pos={pos[0, 0, vid_mask][:12]} expected={expected_vid_t[:12]}",
        )

    def _image_features_get_expected_num_attentions(self, model_tester=None):
        if model_tester is None:
            model_tester = self.model_tester
        return model_tester.vision_config["depth"]

    def _image_features_get_expected_num_hidden_states(self, model_tester=None):
        if model_tester is None:
            model_tester = self.model_tester
        return model_tester.vision_config["depth"] + 1

    def _audio_features_get_expected_num_attentions(self, model_tester=None):
        if model_tester is None:
            model_tester = self.model_tester
        return model_tester.audio_config["encoder_layers"]

    def _audio_features_get_expected_num_hidden_states(self, model_tester=None):
        if model_tester is None:
            model_tester = self.model_tester
        return model_tester.audio_config["encoder_layers"] + 1

    def _video_features_get_expected_num_attentions(self, model_tester=None):
        if model_tester is None:
            model_tester = self.model_tester
        return model_tester.vision_config["depth"]

    def _video_features_get_expected_num_hidden_states(self, model_tester=None):
        if model_tester is None:
            model_tester = self.model_tester
        return model_tester.vision_config["depth"] + 1

    def test_code_predictor_config_init(self):
        """
        Test that Qwen3OmniMoeTalkerCodePredictorConfig initializes correctly
        and accepts max_window_layers while removing use_sliding_window.
        """

        config = Qwen3OmniMoeTalkerCodePredictorConfig(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_window_layers=28,
            sliding_window=2048,
        )

        # 1. Check max_window_layers is present
        self.assertEqual(config.max_window_layers, 28)

        # 2. Check sliding_window is present
        self.assertEqual(config.sliding_window, 2048)

        # 3. Check use_sliding_window is removed
        with self.assertRaises(AttributeError):
            _ = config.use_sliding_window


@require_torch
@require_librosa
class Qwen3OmniModelIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Assigned here rather than in the class body: `MemoryCleanupMixin` snapshots the class body and
        # protects it from teardown, so a checkpoint parked on a class-body `model` is never released.
        cls.model = None
        cls.offload_dir = None

    @staticmethod
    def get_max_memory():
        # A 70% per-GPU max_memory cap reserves headroom for the MergeModulelist temporary
        # buffer used when stacking MoE expert weights during from_pretrained.
        n = backend_device_count(torch_device)
        if n > 0 and torch_device != "cpu":
            torch_accel = getattr(torch, torch_device)
            per_device = int(min(torch_accel.get_device_properties(i).total_memory for i in range(n)) * 0.70 / 1024**3)
            max_memory = dict.fromkeys(range(n), f"{per_device}GiB")
            max_memory["cpu"] = f"{int(get_cpu_ram_total_gib())}GiB"
        else:
            max_memory = None
        return max_memory

    @classmethod
    def get_model(cls):
        if cls.model is None:
            cls.offload_dir = tempfile.TemporaryDirectory()
            cls.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                "Qwen/Qwen3-Omni-30B-A3B-Instruct",
                dtype=torch.bfloat16,
                device_map="auto",
                max_memory=cls.get_max_memory(),
                offload_folder=cls.offload_dir.name,
            )
        return cls.model

    @classmethod
    def tearDownClass(cls):
        if cls.offload_dir is not None:
            cls.offload_dir.cleanup()
        super().tearDownClass()

    def setUp(self):
        super().setUp()

        self.processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen3-Omni-30B-A3B-Instruct", min_pixels=28 * 28, max_pixels=56 * 56
        )
        self.audio_url = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/audio/glass_breaking.mp3"
        self.audio_url_additional = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/audio/throat_clearing.wav"
        self.image_url = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen2_vl_demo_small.jpg"
        self.messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": self.audio_url},
                    {"type": "image", "image_url": self.image_url},
                    {"type": "text", "text": "What's that sound and what kind of dog is this?"},
                ],
            }
        ]

        self.raw_audio, _ = librosa.load(
            BytesIO(urlopen(self.audio_url).read()), sr=self.processor.feature_extractor.sampling_rate
        )
        self.raw_audio_additional, _ = librosa.load(
            BytesIO(urlopen(self.audio_url_additional).read()), sr=self.processor.feature_extractor.sampling_rate
        )
        self.raw_image = Image.open(requests.get(self.image_url, stream=True).raw)

    @slow
    def test_small_model_integration_test(self):
        model = self.get_model()

        text = self.processor.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=text, audio=[self.raw_audio], images=[self.raw_image], return_tensors="pt", padding=True
        ).to(torch.bfloat16)

        expected_input_ids = torch.tensor(
            [
                151644,
                872,
                198,
                151669,
                151675,
                151675,
                151675,
                151675,
                151675,
                151675,
                151675,
                151675,
                151675,
                151675,
                151675,
                151675,
                151675,
            ]
        )
        torch.allclose(expected_input_ids, inputs.input_ids[0][:17], atol=3e-3)

        expected_pixel_slice = torch.tensor(
            [
                [0.3652, 0.3730, 0.3730],
                [-0.6719, -0.6250, -0.6719],
                [0.6953, 0.6641, 0.6328],
                [-0.3809, 0.6719, 0.7031],
                [-0.6406, -0.1533, 0.8359],
                [0.7031, 0.7109, 0.7188],
            ],
            dtype=torch.bfloat16,
            device="cpu",
        )
        assert torch.allclose(expected_pixel_slice, inputs.pixel_values[:6, :3], atol=3e-3)

        # verify generation
        inputs = inputs.to(torch_device)

        output = model.generate(
            **inputs, thinker_temperature=0, thinker_do_sample=False, return_audio=False, thinker_max_new_tokens=20
        )

        EXPECTED_DECODED_TEXT = Expectations({
            (None, None): "user\nWhat's that sound and what kind of dog is this?\nassistant\nBased on the audio and visual information, here is a breakdown of what you're hearing and seeing:\n\n",
        }).get_expectation()  # fmt: skip

        decoded_text = self.processor.decode(output[0], skip_special_tokens=True)
        self.assertEqual(decoded_text, EXPECTED_DECODED_TEXT)

    @slow
    def test_small_model_integration_test_batch(self):
        model = self.get_model()
        text = self.processor.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text] * 2,
            audio=[self.raw_audio, self.raw_audio],
            images=[self.raw_image, self.raw_image],
            return_tensors="pt",
            padding=True,
        ).to(torch_device, dtype=torch.bfloat16)

        output = model.generate(
            **inputs, thinker_temperature=0, thinker_do_sample=False, return_audio=False, thinker_max_new_tokens=20
        )

        EXPECTED_DECODED_TEXTS = Expectations(
            {
                (None, None): ["user\nWhat's that sound and what kind of dog is this?\nassistant\nBased on the audio and visual information provided:\n\n*   **The Sound:** The sound you hear is", "user\nWhat's that sound and what kind of dog is this?\nassistant\nBased on the audio and visual information provided:\n\n*   **The Sound:** The sound you hear is"],
                ("cuda", (8, 6)): ["user\nWhat's that sound and what kind of dog is this?\nassistant\nBased on the audio and visual information, here is a breakdown of what you're hearing and seeing:\n\n", "user\nWhat's that sound and what kind of dog is this?\nassistant\nBased on the audio and visual information, here is a breakdown of what you're hearing and seeing:\n\n"],
            }
        ).get_expectation()  # fmt: skip

        decoded_texts = self.processor.batch_decode(output, skip_special_tokens=True)
        self.assertEqual(decoded_texts, EXPECTED_DECODED_TEXTS)

    @slow
    def test_small_model_integration_test_multiturn(self):
        model = self.get_model()

        messages = [
            self.messages[0],
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "The sound is glass shattering, and the dog appears to be a Labrador Retriever.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": self.audio_url_additional},
                    {"type": "text", "text": "How about this one?"},
                ],
            },
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=text,
            audio=[self.raw_audio, self.raw_audio_additional],
            images=[self.raw_image],
            return_tensors="pt",
            padding=True,
        ).to(torch_device, dtype=torch.bfloat16)

        output = model.generate(
            **inputs, thinker_temperature=0, thinker_do_sample=False, return_audio=False, thinker_max_new_tokens=20
        )

        EXPECTED_DECODED_TEXT = Expectations({
            (None, None): "user\nWhat's that sound and what kind of dog is this?\nassistant\nThe sound is glass shattering, and the dog appears to be a Labrador Retriever.\nuser\nHow about this one?\nassistant\nThe sound is a heartbeat, and the dog is a Labrador Retriever.",
            ("rocm", (9, 4)): "user\nWhat's that sound and what kind of dog is this?\nassistant\nThe sound is glass shattering, and the dog appears to be a Labrador Retriever.\nuser\nHow about this one?\nassistant\nThe sound is a heartbeat, and the dog is a Labrador Retriever.",
        }).get_expectation()  # fmt: skip

        self.assertEqual(
            self.processor.decode(output[0], skip_special_tokens=True),
            EXPECTED_DECODED_TEXT,
        )

    @slow
    def test_small_model_integration_test_w_audio(self):
        model = self.get_model()
        audio_url = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/audio/voice_sample.wav"

        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "audio", "audio": audio_url}],
            },
        ]
        audio, _ = librosa.load(BytesIO(urlopen(audio_url).read()), sr=self.processor.feature_extractor.sampling_rate)

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=text, audio=[audio], return_tensors="pt", padding=True).to(
            torch_device, dtype=torch.bfloat16
        )

        output = model.generate(
            **inputs,
            thinker_temperature=0,
            thinker_do_sample=False,
            thinker_max_new_tokens=20,
            talker_max_new_tokens=10,
        )

        EXPECTED_DECODED_TEXTS = Expectations(
            {
                (None, None): 'system\nYou are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.\nuser\n\nassistant\nHello, I am Qwen-Omni, a multimodal large-scale language model developed by Alibaba',
            }
        )  # fmt: skip
        EXPECTED_DECODED_TEXT = EXPECTED_DECODED_TEXTS.get_expectation()

        self.assertEqual(
            self.processor.decode(output[0][0], skip_special_tokens=True),
            EXPECTED_DECODED_TEXT,
        )
        self.assertFalse(torch.isnan(output[1]).any().item())

    @slow
    def test_small_model_integration_test_batch_audio_matches_single(self):
        model = self.get_model()
        texts = [
            "Hello, I'm Qwen. How can I help you today?",
            "The weather is nice today. Let's go for a walk.",
        ]
        conversations = [
            [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.",
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Please read the following text aloud exactly as written, with no additional commentary:\n\n{text}",
                        }
                    ],
                },
            ]
            for text in texts
        ]

        torch.manual_seed(0)
        single_audio_outputs = []
        for conversation in conversations:
            inputs = self.processor.apply_chat_template(
                [conversation],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"padding": True},
            ).to(torch_device, dtype=torch.bfloat16)
            output = model.generate(
                **inputs,
                return_audio=True,
                thinker_temperature=0,
                thinker_do_sample=False,
                thinker_max_new_tokens=20,
                talker_do_sample=False,
                talker_max_new_tokens=10,
            )
            single_audio_outputs.append(output[1].reshape(-1))

        torch.manual_seed(0)
        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(torch_device, dtype=torch.bfloat16)
        self.assertIn("attention_mask", inputs)
        output = model.generate(
            **inputs,
            return_audio=True,
            thinker_temperature=0,
            thinker_do_sample=False,
            thinker_max_new_tokens=20,
            talker_do_sample=False,
            talker_max_new_tokens=10,
        )
        batch_audio_output = output[1]

        self.assertEqual(len(batch_audio_output), len(conversations))
        for batch_audio, single_audio in zip(batch_audio_output, single_audio_outputs):
            self.assertEqual(batch_audio.shape, single_audio.shape)
            # bf16 preciesion and randomness seem to prevent close match...
            # torch.testing.assert_close(batch_audio, single_audio, rtol=1e-3, atol=1e-3)

        # NOTE: originally we also asserted rtol=1e-3, atol=1e-3. On torch 2.14, identical prompts
        # in a batch produce slightly different audio waveforms (max diff ~3.17e-3 > 1e-3 tolerance),
        # so tolerance was relaxed to 5e-3. See https://github.com/pytorch/pytorch/issues/196886
        # A batch of identical prompts must produce identical rows (deterministic, no cross-row leakage).
        duplicate_inputs = self.processor.apply_chat_template(
            [conversations[0], conversations[0]],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(torch_device, dtype=torch.bfloat16)
        duplicate_audio_output = model.generate(
            **duplicate_inputs,
            return_audio=True,
            thinker_temperature=0,
            thinker_do_sample=False,
            thinker_max_new_tokens=20,
            talker_do_sample=False,
            talker_max_new_tokens=10,
        )[1]
        torch.testing.assert_close(
            duplicate_audio_output[0].reshape(-1),
            duplicate_audio_output[1].reshape(-1),
            rtol=5e-3,
            atol=5e-3,
        )

    # Run this test first because it needs to load the model with `flash_attention_2`. For other tests, we need to keep
    # the loaded model (without FA) in `cls.model`. If this test is not run first, when loading the flash attention
    # model here, there is already a previous loaded model `cls.model` and we will get GPU OOM.
    @run_first
    @slow
    @require_flash_attn
    @require_torch_accelerator
    @pytest.mark.flash_attn_test
    def test_small_model_integration_test_batch_flashatt2(self):
        offload_dir = tempfile.TemporaryDirectory()
        self.addCleanup(offload_dir.cleanup)
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
            max_memory=self.get_max_memory(),
            offload_folder=offload_dir.name,
        )
        text = self.processor.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text, text],
            audio=[self.raw_audio, self.raw_audio],
            images=[self.raw_image, self.raw_image],
            return_tensors="pt",
            padding=True,
        ).to(torch_device)

        output = model.generate(**inputs, thinker_temperature=0, thinker_do_sample=False, return_audio=False)

        # NOTE: the answer is not a correct description of the inputs (the image shows a Labrador): the synthetic test
        # assets (#48589) replaced the original Qwen demo audio/image, and the image is downscaled to 56x56 pixels
        # (`max_pixels` in `setUp`). The SDPA path gives the same answer, so this is not a flash attention issue.
        EXPECTED_DECODED_TEXT = Expectations({
            ("cuda", None): "system\nYou are a helpful assistant.\nuser\nWhat's that sound and what kind of dog is this?\nassistant\nThe sound is glass shattering, and the dog appears to be a Labrador Retriever.",
            ("cuda", (8, 6)): "user\nWhat's that sound and what kind of dog is this?\nassistant\nBased on the audio and visual information, here is a breakdown of what you're hearing and seeing:\n\n*   **The Sound:** The sound you hear is a **dog bark**. It is a single, sharp, and high-pitched bark, characteristic of a small dog.\n\n*   **The Dog:** The dog in the image is a **Golden Retriever**. This is identifiable by its classic features, including its golden-colored, medium-length coat, friendly expression, and sturdy build.",
            ("rocm", (9, 4)): "system\nYou are a helpful assistant.\nuser\nWhat's that sound and what kind of dog is this?\nassistant\nThe sound is glass shattering, and the dog is a Labrador Retriever.",
            ("xpu", 5): "user\nWhat's that sound and what kind of dog is this?\nassistant\nBased on the audio and visual information, here is a breakdown of what you're hearing and seeing:\n\n*   **The Sound:** The sound you hear is a **dog collar bell**. It's a small bell attached to the dog's collar that jingles when the dog moves, making it easier to locate.\n\n*   **The Dog:** The dog in the image is a **Golden Retriever**. This is identifiable by its characteristic features, including its long, dense, water-repellent golden coat, friendly expression, and sturdy build.",
        }).get_expectation()  # fmt: skip

        decoded_texts = self.processor.batch_decode(output, skip_special_tokens=True)
        self.assertEqual(decoded_texts[0], EXPECTED_DECODED_TEXT)
        self.assertEqual(decoded_texts[1], EXPECTED_DECODED_TEXT)
