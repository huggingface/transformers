# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Blt model."""

import tempfile
import unittest

import pytest
from parameterized import parameterized

from transformers import AutoTokenizer, is_torch_available
from transformers.testing_utils import (
    Expectations,
    require_torch,
    require_torch_accelerator,
    require_torch_bf16,
    slow,
    torch_device,
)

from ..._helpers import ids_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import (
    TEST_EAGER_MATCHES_SDPA_INFERENCE_PARAMETERIZATION,
    _test_eager_matches_sdpa_inference,
)
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import BltConfig, BltForCausalLM, BltModel
    from transformers.models.blt.modeling_blt import BltPatcher


@require_torch
def test_process_patch_lengths_vectorized():
    from transformers.models.blt.modeling_blt import process_patch_lengths
    from transformers.models.blt.modular_blt import process_patch_lengths as modular_process_patch_lengths

    patch_lengths = torch.tensor([[0, 5, 9, 0], [4, 0, 13, 1]], device=torch_device)
    expected = torch.tensor([[4, 1, 4, 4, 1, 0], [4, 4, 4, 4, 1, 1]], device=torch_device)

    assert torch.equal(process_patch_lengths(patch_lengths, 4), expected)
    assert torch.equal(modular_process_patch_lengths(patch_lengths, 4), expected)


class BltModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = BltModel

    small_config_overrides = {
        "ignore_index": -100,
        "seq_length": 7,
        "is_training": True,
        "batch_size": 3,
        # Derived from the shared hidden_size=32 / num_attention_heads=2, before the overrides below.
        "head_dim": 16,
        # Common parameters for all configs
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "intermediate_size": 32,
        "hidden_act": "silu",
        "max_position_embeddings": 32,
        "vocab_size": 32,
        "rope_theta": 500000.0,
        "rope_parameters": {"rope_type": "default"},
        "rms_norm_eps": 1e-5,
        "dropout": 0.0,
        "encoder_hash_byte_group_size": [2, 3],
        "encoder_hash_byte_group_vocab": 64,
        "encoder_hash_byte_group_nb_functions": 1,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        # Common parameters for all configs
        common = {
            "num_hidden_layers": values["num_hidden_layers"],
            "num_attention_heads": values["num_attention_heads"],
            "num_key_value_heads": values["num_key_value_heads"],
            "intermediate_size": values["intermediate_size"],
            "max_position_embeddings": values["max_position_embeddings"],
            "rope_theta": values["rope_theta"],
            "rope_parameters": values["rope_parameters"],
            "hidden_act": values["hidden_act"],
            "rms_norm_eps": values["rms_norm_eps"],
            "dropout": values["dropout"],
        }
        values["patcher_config"] = {"hidden_size": values["hidden_size"], **common}
        values["encoder_config"] = {"hidden_size": values["hidden_size"], **common}
        values["decoder_config"] = {
            "vocab_size": values["vocab_size"],
            "hidden_size": values["hidden_size"],
            # Must match global transformer output size
            "hidden_size_global": values["hidden_size"] * 2,
            **common,
        }
        # Double the hidden size for global transformer
        values["global_config"] = {"hidden_size": values["hidden_size"] * 2, **common}
        return values

    def get_config(self):
        config = BltConfig(
            vocab_size=self.vocab_size,
            max_position_embeddings=self.max_position_embeddings,
            patch_in_forward=False,  # Disable patching for tests
            patch_size=4,
            patching_mode="entropy",
            patching_threshold=1.335442066192627,
            patching_batch_size=1,
            max_patch_length=None,
            cross_attn_k=2,
            encoder_hash_byte_group_size=self.encoder_hash_byte_group_size,
            encoder_hash_byte_group_vocab=self.encoder_hash_byte_group_vocab,
            encoder_hash_byte_group_nb_functions=self.encoder_hash_byte_group_nb_functions,
            patcher_config=self.patcher_config,
            encoder_config=self.encoder_config,
            decoder_config=self.decoder_config,
            global_config=self.global_config,
            rope_parameters=self.rope_parameters,
            tie_word_embeddings=False,
        )

        config.num_attention_heads = config.decoder_config.num_attention_heads
        config.num_hidden_layers = config.encoder_config.num_hidden_layers
        config.hidden_size = config.decoder_config.hidden_size

        return config


@require_torch
class BltModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = BltModelTester

    # Need to use `0.8` instead of `0.9` for `test_cpu_offload`
    # This is because we are hitting edge cases with the causal_mask buffer
    model_split_percents = [0.5, 0.7, 0.8]

    # used in `test_torch_compile_for_training`
    _torch_compile_train_cls = BltForCausalLM if is_torch_available() else None

    @parameterized.expand([("greedy", 1), ("beam search", 2)])
    @pytest.mark.generate
    @unittest.skip(
        "Blt requires real token IDs for its hash-based embedding computation, making inputs_embeds generation incompatible with identical outputs"
    )
    def test_generate_from_inputs_embeds(self, _, num_beams):
        pass

    @pytest.mark.generate
    def test_generate_with_quant_cache(self):
        self.skipTest("BLT uses EncoderDecoderCache internally and does not support quantized cache")

    @pytest.mark.generate
    @unittest.skip(
        "BLT rebuilds its hash n-gram embeddings, patch lengths and global-transformer states from the "
        "current step's `input_ids` alone, and calls the global transformer with no cache at all, so a "
        "one-byte decode step carries no byte history: the n-grams come out zero-padded and the trunk "
        "restarts its positions. Cached decode is a different computation rather than a cached one (measured: "
        "the divergence is already there in the hash embeddings, before attention). TODO: keep the byte "
        "window for hashing/patching and give the global transformer a cache."
    )
    def test_cached_decode_matches_cacheless(self):
        pass

    @pytest.mark.generate
    @unittest.skip(
        "BLT requires real token IDs for its hash-based embedding computation; continuing from inputs_embeds "
        "diverges by one token vs continuing from input_ids."
    )
    def test_generate_continue_from_inputs_embeds(self):
        pass

    @pytest.mark.generate
    @unittest.skip(
        "BLT's EncoderDecoderCache cross-attention path produces a kv length that disagrees with the causal "
        "mask shape when assisted decoding rolls the cache back across rejected drafts."
    )
    def test_assisted_decoding_matches_greedy_search_0_random(self):
        pass

    @pytest.mark.generate
    @unittest.skip(
        "BLT's EncoderDecoderCache cross-attention path produces a kv length that disagrees with the causal "
        "mask shape when assisted decoding rolls the cache back across rejected drafts."
    )
    def test_assisted_decoding_matches_greedy_search_1_same(self):
        pass

    @pytest.mark.generate
    @unittest.skip(
        "BLT's EncoderDecoderCache cross-attention path produces a kv length that disagrees with the causal "
        "mask shape when assisted decoding rolls the cache back across rejected drafts."
    )
    def test_assisted_decoding_sample(self):
        pass

    @pytest.mark.generate
    @unittest.skip(
        "Blt requires real token IDs for its hash-based embedding computation, making inputs_embeds generation incompatible with identical outputs"
    )
    def test_inputs_embeds_matches_input_ids(self):
        pass

    @parameterized.expand(TEST_EAGER_MATCHES_SDPA_INFERENCE_PARAMETERIZATION)
    def test_eager_matches_sdpa_inference(
        self,
        name,
        torch_dtype,
        padding_side,
        use_attention_mask,
        output_attentions,
        enable_kernels,
    ):
        "We need to relax a bit the `atols` for fp32 here due to the altup projections"
        atols = {
            ("cpu", False, torch.float32): 2e-2,  # this was relaxed
            ("cpu", False, torch.float16): 5e-3,
            ("cpu", False, torch.bfloat16): 1e-2,
            ("cpu", True, torch.float32): 2e-2,  # this was relaxed
            ("cpu", True, torch.float16): 5e-3,
            ("cpu", True, torch.bfloat16): 1e-2,
            ("cuda", False, torch.float32): 2e-2,  # this was relaxed
            ("cuda", False, torch.bfloat16): 1e-2,
            ("cuda", False, torch.float16): 5e-3,
            ("cuda", True, torch.float32): 2e-2,  # this was relaxed
            ("cuda", True, torch.bfloat16): 1e-2,
            ("cuda", True, torch.float16): 5e-3,
        }
        _test_eager_matches_sdpa_inference(
            self, name, torch_dtype, padding_side, use_attention_mask, output_attentions, enable_kernels, atols=atols
        )

    def test_sliding_window_config_defaults_and_roundtrip(self):
        config = BltConfig()
        self.assertEqual(config.patcher_config.sliding_window, 512)
        self.assertEqual(config.local_attention_window_len, 512)
        self.assertEqual(config.encoder_config.sliding_window, 512)

        config = BltConfig(local_attention_window_len=64, patcher_config={"sliding_window": 32})
        with tempfile.TemporaryDirectory() as tmpdirname:
            config.save_pretrained(tmpdirname)
            reloaded = BltConfig.from_pretrained(tmpdirname)
        self.assertEqual(reloaded.patcher_config.sliding_window, 32)
        self.assertEqual(reloaded.local_attention_window_len, 64)
        self.assertEqual(reloaded.encoder_config.sliding_window, 64)

        config = BltConfig(local_attention_window_len=None, patcher_config={"sliding_window": None})
        self.assertIsNone(config.patcher_config.sliding_window)
        self.assertIsNone(config.encoder_config.sliding_window)

    def test_patcher_sliding_window_limits_receptive_field(self):
        config = self.model_tester.get_config().patcher_config
        config.num_hidden_layers = 1
        config.sliding_window = 4
        patcher = BltPatcher(config).to(torch_device).eval()

        input_ids = ids_tensor([1, 12], config.vocab_size)
        perturbed_ids = input_ids.clone()
        perturbed_ids[0, 0] = (input_ids[0, 0] + 1) % config.vocab_size

        with torch.no_grad():
            entropies = patcher(input_ids)[0]
            perturbed_entropies = patcher(perturbed_ids)[0]
            patcher.config.sliding_window = None
            full_causal_entropies = patcher(perturbed_ids)[0]

        torch.testing.assert_close(entropies[:, 4:], perturbed_entropies[:, 4:])
        self.assertFalse(torch.allclose(entropies[:, 0], perturbed_entropies[:, 0]))
        self.assertFalse(torch.allclose(perturbed_entropies[:, 4:], full_causal_entropies[:, 4:]))

    def test_local_attention_window(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        window = 4
        self.assertGreater(inputs_dict["input_ids"].shape[1], window)

        config.local_attention_window_len = None
        config.encoder_config.sliding_window = None
        model = BltModel(config).to(torch_device).eval()
        with torch.no_grad():
            full_causal = model(input_ids=inputs_dict["input_ids"]).last_hidden_state
            model.config.local_attention_window_len = window
            model.config.encoder_config.sliding_window = window
            windowed = model(input_ids=inputs_dict["input_ids"]).last_hidden_state

        torch.testing.assert_close(full_causal[:, :window], windowed[:, :window])
        self.assertFalse(torch.allclose(full_causal[:, window:], windowed[:, window:]))

    @require_torch_accelerator
    @slow
    def test_sdpa_can_dispatch_on_flash(self):
        self.skipTest("BLT always has an attention_mask input")


@require_torch_accelerator
class BltIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    @slow
    def test_model(self):
        NUM_TOKENS_TO_GENERATE = 200
        EXPECTED_TEXT = "my name is alex and i am a student at the university of michigan. i am a senior majoring in computer science and minoring in mathematics. i am also a member of the michigan math club and the michigan computer s"

        prompt = "my name is"

        model = BltForCausalLM.from_pretrained("itazap/blt-1b-hf", device_map="auto", attn_implementation="sdpa")

        tokenizer = AutoTokenizer.from_pretrained("itazap/blt-1b-hf")

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **inputs, max_new_tokens=NUM_TOKENS_TO_GENERATE, do_sample=False, use_cache=False
        )

        output_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(output_text, EXPECTED_TEXT)

    @slow
    def test_model_logits(self):
        # fmt: off
        EXPECTED_OUTPUT = Expectations(
            {
                (None, None): torch.tensor(
                    [
                        [-10.5000, -10.6875, -6.2500, -10.5625, -10.3125, -9.1875, -8.5000, -8.5625, -9.1875, -9.6250, -9.3750, -8.5000, -9.1250, -3.3906, 2.9688, -10.3125, -6.4688, -6.0312, -9.7500, -9.1875, -8.8125, -9.8750, -9.8125, -9.5000, -9.8125, -9.5000, -9.0625, -9.8125, -9.5000, -9.3750],
                        [-13.2500, -13.1250, -5.6875, -13.1875, -13.3750, -8.6875, -6.9688, -6.9375, -10.0625, -10.3125, -9.8125, -7.7188, -8.8125, -5.2188, -3.5000, -12.4375, -9.0625, -6.6250, -10.3125, -9.1875, -10.6250, -11.4375, -11.1250, -10.8750, -10.5000, -10.8750, -11.0000, -11.3125, -10.5000, -9.8750],
                    ]
                ),
                ("cuda", 8): torch.tensor(
                    [
                        [-10.5000, -10.6875, -6.2812, -10.5625, -10.3125, -9.1875, -8.5625, -8.6250, -9.2500, -9.6250, -9.4375, -8.5000, -9.1250, -3.3750, 2.9688, -10.3125, -6.4375, -6.0312, -9.7500, -9.2500, -8.8125, -9.8750, -9.8125, -9.5000, -9.8125, -9.5000, -9.0625, -9.8750, -9.5000, -9.3750],
                        [-13.2500, -13.1250, -5.8125, -13.2500, -13.4375, -8.6875, -7.0000, -7.0000, -10.1250, -10.3125, -9.8125, -7.7500, -8.8125, -5.2188, -3.5469, -12.5000, -9.1250, -6.6875, -10.3125, -9.2500, -10.6250, -11.5000, -11.1875, -10.9375, -10.5625, -10.8750, -11.0000, -11.3125, -10.5000, -9.9375],
                    ]
                ),
                ("xpu", None): torch.tensor(
                    [
                        [-10.4375, -10.6875, -6.1875, -10.5000, -10.3125, -9.1250, -8.4375, -8.6250, -9.1875, -9.5625, -9.3125, -8.4375, -9.0625, -3.4375, 2.9531, -10.2500, -6.4062, -6.0000, -9.6875, -9.1875, -8.8125, -9.8125, -9.7500, -9.4375, -9.7500, -9.4375, -9.0000, -9.8125, -9.4375, -9.3125],
                        [-13.3125, -13.2500, -5.5938, -13.3125, -13.5000, -8.7500, -7.0625, -7.0312, -10.1875, -10.3750, -9.9375, -7.8438, -8.8750, -5.3438, -3.5938, -12.5625, -9.2500, -6.8125, -10.3750, -9.3125, -10.6875, -11.5625, -11.3125, -11.0000, -10.6250, -10.9375, -11.0625, -11.3750, -10.5625, -10.0000],
                    ]
                ),
            }
        ).get_expectation()
        EXPECTED_OUTPUT = EXPECTED_OUTPUT.to(torch_device)
        # fmt: on

        input_ids = [1, 42, 21, 12, 43, 23, 1, 4]

        model = BltForCausalLM.from_pretrained("itazap/blt-1b-hf", attn_implementation="sdpa", device_map="auto")

        with torch.no_grad():
            output = model(torch.tensor([input_ids]).to(torch_device))[0]

        torch.testing.assert_close(EXPECTED_OUTPUT, output[0, :2, :30].to(torch_device), rtol=1e-3, atol=1e-3)

    @slow
    @require_torch_bf16
    def test_model_bf16(self):
        """Test Blt model with bfloat16 precision."""
        NUM_TOKENS_TO_GENERATE = 200
        # fmt: off
        EXPECTED_TEXT = Expectations(
            {
                (None, None): "my name is alex and i am a student at the university of michigan. i am a senior majoring in computer science and minoring in mathematics. i am also a member of the michigan math club and the michigan computer s",
                ("xpu", None): "my name is alex and i am a student at the university of michigan. i am a senior majoring in computer science and minoring in mathematics. i am also a member of the michigan math club and the michigan computer s",
            }
        )
        # fmt: on

        prompt = "my name is"

        model = BltForCausalLM.from_pretrained(
            "itazap/blt-1b-hf", device_map="auto", attn_implementation="sdpa", torch_dtype=torch.bfloat16
        )

        tokenizer = AutoTokenizer.from_pretrained("itazap/blt-1b-hf")

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **inputs, max_new_tokens=NUM_TOKENS_TO_GENERATE, do_sample=False, use_cache=False
        )

        output_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(output_text, EXPECTED_TEXT.get_expectation())

    @slow
    @require_torch_bf16
    def test_model_logits_bf16(self):
        """Test Blt model logits with bfloat16 precision."""

        # fmt: off
        EXPECTED_OUTPUT = Expectations(
            {
                (None, None): torch.tensor(
                    [
                        [-10.5000, -10.6875, -6.2500, -10.5625, -10.3125, -9.1875, -8.5000, -8.5625, -9.1875, -9.6250, -9.3750, -8.5000, -9.1250, -3.3906, 2.9688, -10.3125, -6.4688, -6.0312, -9.7500, -9.1875, -8.8125, -9.8750, -9.8125, -9.5000, -9.8125, -9.5000, -9.0625, -9.8125, -9.5000, -9.3750],
                        [-13.2500, -13.1250, -5.6875, -13.1875, -13.3750, -8.6875, -6.9688, -6.9375, -10.0625, -10.3125, -9.8125, -7.7188, -8.8125, -5.2188, -3.5000, -12.4375, -9.0625, -6.6250, -10.3125, -9.1875, -10.6250, -11.4375, -11.1250, -10.8750, -10.5000, -10.8750, -11.0000, -11.3125, -10.5000, -9.8750],
                    ]
                ),
                ("cuda", 8): torch.tensor(
                    [
                        [-10.5000, -10.6875, -6.2812, -10.5625, -10.3125, -9.1875, -8.5625, -8.6250, -9.2500, -9.6250, -9.4375, -8.5000, -9.1250, -3.3750, 2.9688, -10.3125, -6.4375, -6.0312, -9.7500, -9.2500, -8.8125, -9.8750, -9.8125, -9.5000, -9.8125, -9.5000, -9.0625, -9.8750, -9.5000, -9.3750],
                        [-13.2500, -13.1250, -5.8125, -13.2500, -13.4375, -8.6875, -7.0000, -7.0000, -10.1250, -10.3125, -9.8125, -7.7500, -8.8125, -5.2188, -3.5469, -12.5000, -9.1250, -6.6875, -10.3125, -9.2500, -10.6250, -11.5000, -11.1875, -10.9375, -10.5625, -10.8750, -11.0000, -11.3125, -10.5000, -9.9375],
                    ]
                ),
                ("xpu", None): torch.tensor(
                    [
                        [-10.4375, -10.6875, -6.1875, -10.5000, -10.3125, -9.1250, -8.4375, -8.6250, -9.1875, -9.5625, -9.3125, -8.4375, -9.0625, -3.4375, 2.9531, -10.2500, -6.4062, -6.0000, -9.6875, -9.1875, -8.8125, -9.8125, -9.7500, -9.4375, -9.7500, -9.4375, -9.0000, -9.8125, -9.4375, -9.3125],
                        [-13.3125, -13.2500, -5.5938, -13.3125, -13.5000, -8.7500, -7.0625, -7.0312, -10.1875, -10.3750, -9.9375, -7.8438, -8.8750, -5.3438, -3.5938, -12.5625, -9.2500, -6.8125, -10.3750, -9.3125, -10.6875, -11.5625, -11.3125, -11.0000, -10.6250, -10.9375, -11.0625, -11.3750, -10.5625, -10.0000],
                    ]
                ),
            }
        ).get_expectation()
        EXPECTED_OUTPUT = EXPECTED_OUTPUT.to(torch_device)
        # fmt: on

        input_ids = [1, 42, 21, 12, 43, 23, 1, 4]

        model = BltForCausalLM.from_pretrained(
            "itazap/blt-1b-hf", device_map="auto", attn_implementation="sdpa", torch_dtype=torch.bfloat16
        )

        with torch.no_grad():
            output = model(torch.tensor([input_ids]).to(torch_device))[0]

        torch.testing.assert_close(EXPECTED_OUTPUT, output[0, :2, :30].to(torch_device), rtol=1e-3, atol=1e-3)

    @slow
    def test_model_eager(self):
        """Test Blt model with bfloat16 precision using eager attention implementation."""
        NUM_TOKENS_TO_GENERATE = 200
        # fmt: off
        EXPECTED_TEXT = Expectations(
            {
                (None, None): "my name is alex and i am a student at the university of michigan. i am a senior majoring in computer science and minoring in mathematics. i am also a member of the michigan math club and the michigan computer s",
                ("xpu", None): "my name is alex and i am a student at the university of michigan in the college of arts and sciences. i am a senior majoring in computer science and minoring in mathematics. i am also a member of the michigan m",
            }
        )
        # fmt: on

        prompt = "my name is"

        model = BltForCausalLM.from_pretrained("itazap/blt-1b-hf", device_map="auto", attn_implementation="eager")

        tokenizer = AutoTokenizer.from_pretrained("itazap/blt-1b-hf")

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **inputs, max_new_tokens=NUM_TOKENS_TO_GENERATE, do_sample=False, use_cache=False
        )

        output_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(output_text, EXPECTED_TEXT.get_expectation())

    @slow
    @require_torch_bf16
    def test_model_bf16_static_cache(self):
        """Test Blt model with bfloat16 precision and static cache."""
        NUM_TOKENS_TO_GENERATE = 200
        # fmt: off
        EXPECTED_TEXT = Expectations(
            {
                (None, None): "my name is alex and i am a student at the university of michigan. i am a senior majoring in computer science and minoring in mathematics. i am also a member of the michigan math club and the michigan computer s",
                ("xpu", None): "my name is alex and i am a student at the university of michigan. i am a senior majoring in computer science and minoring in mathematics. i am also a member of the michigan math club and the michigan computer s",
            }
        )
        # fmt: on

        prompt = "my name is"

        model = BltForCausalLM.from_pretrained(
            "itazap/blt-1b-hf", device_map="auto", attn_implementation="sdpa", torch_dtype=torch.bfloat16
        )

        model.generation_config.cache_implementation = "static"

        tokenizer = AutoTokenizer.from_pretrained("itazap/blt-1b-hf")

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **inputs, max_new_tokens=NUM_TOKENS_TO_GENERATE, do_sample=False, use_cache=False
        )

        output_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(output_text, EXPECTED_TEXT.get_expectation())
