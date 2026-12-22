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
"""Testing suite for the PyTorch UnlimitedOcr model."""

import unittest

import pytest

from transformers import (
    AutoProcessor,
    UnlimitedOcrConfig,
    is_torch_available,
    is_vision_available,
)
from transformers.testing_utils import (
    Expectations,
    require_flash_attn,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers import (
        DynamicCache,
        StaticCache,
        UnlimitedOcrForConditionalGeneration,
        UnlimitedOcrModel,
    )
    from transformers.models.unlimited_ocr.configuration_unlimited_ocr import (
        UnlimitedOcrTextConfig,
        UnlimitedOcrVisionConfig,
    )
    from transformers.models.unlimited_ocr.modeling_unlimited_ocr import create_reference_sliding_window_causal_mask

if is_vision_available():
    from transformers.image_utils import load_image


class UnlimitedOcrVisionText2TextModelTester(VLMModelTester):
    base_model_class = UnlimitedOcrModel
    config_class = UnlimitedOcrConfig
    conditional_generation_class = UnlimitedOcrForConditionalGeneration
    text_config_class = UnlimitedOcrTextConfig
    vision_config_class = UnlimitedOcrVisionConfig

    small_config_overrides = {
        "num_image_tokens": 7,
        "image_token_id": 1,
        "image_size": 16,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "pad_token_id": 4,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "mlp_layer_types": ["dense", "sparse"],
        "moe_intermediate_size": 64,
        "num_experts_per_tok": 2,
        "sliding_window": 4,
        "vision_sam_hidden_size": 32,
        "vision_sam_output_channels": 16,
        "vision_sam_image_size": 16,
        "vision_sam_patch_size": 2,
        "vision_sam_hidden_act": "gelu",
        "vision_sam_mlp_ratio": 4.0,
        "vision_sam_mlp_dim": 128,
        "vision_sam_window_size": 4,
        "vision_sam_global_attn_indexes": [1],
        "vision_sam_downsample_channels": [32, 64],
        "vision_encoder_hidden_size": 64,
        "vision_encoder_intermediate_size": 128,
        "vision_encoder_rms_norm_eps": 1.0,
    }


@require_torch
class UnlimitedOcrModelTest(VLMModelTest, UnittestCompatMixin):
    model_tester_class = UnlimitedOcrVisionText2TextModelTester

    @unittest.skip(
        reason="UnlimitedOcrVisionModel builds a hybrid bidirectional+causal mask internally, so SDPA is always called with a non-null `attn_mask`."
    )
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def _image_features_prepare_config_and_inputs(self):
        # `test_get_image_features_output` requires `vision_config.hidden` size to be set.
        # This is not the case by default as the vision model is a combination of two submodels (SAM + CLIP vision encoder).
        config, inputs_dict = super()._image_features_prepare_config_and_inputs()
        config.vision_config.hidden_size = (
            config.vision_config.sam_config.downsample_channels[-1] + config.vision_config.encoder_config.hidden_size
        )
        return config, inputs_dict

    def test_image_features_with_empty_pixel_values_local(self):
        """An empty `pixel_values_local` means that no image has local patches, like `None`."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = UnlimitedOcrModel(config).to(torch_device).eval()
        pixel_values = inputs_dict["pixel_values"]
        with torch.no_grad():
            expected = model.get_image_features(pixel_values).pooler_output
            features = model.get_image_features(
                pixel_values, pixel_values_local=pixel_values[:0], num_local_patches=[0] * len(pixel_values)
            ).pooler_output
        torch.testing.assert_close(features, expected)

    def _check_cache_for_generate(self, batch_size, cache, seq_length, config):
        # max cache length can be smaller than sequence length
        max_length = cache.get_max_length()
        seq_length = min(seq_length, max_length) if max_length >= 0 else seq_length
        super()._check_cache_for_generate(batch_size, cache, seq_length, config)

    def _check_attention_shapes(self, layer, seq_length, k_shape, v_shape):
        # Super method assumes that there is only layer.keys/values but reference sliding window layers
        # can have layer.prefill_keys/prefill_values as well which results in wrong assertions in the
        # super method.
        def seq_len(tensor):
            return tensor.shape[-2] if tensor.dim() > 1 else 0

        combined_keys_length = seq_len(layer.prefill_keys) + seq_len(layer.keys)
        combined_values_length = seq_len(layer.prefill_values) + seq_len(layer.values)
        self.assertEqual((*layer.prefill_keys.shape[:-2], combined_keys_length, layer.prefill_keys.shape[-1]), k_shape)
        self.assertEqual(
            (*layer.prefill_values.shape[:-2], combined_values_length, layer.prefill_values.shape[-1]), v_shape
        )

    def _check_generate_cache_sliding_window_too_small(self, cache_implementation: str, prefill_max_new_tokens: int):
        """Test that reference sliding window cache works correctly when decoding more than sliding_window tokens at once."""
        for model_class in self.all_generative_model_classes:
            config, inputs_dict = self.prepare_config_and_inputs_for_generate()
            self.assertEqual(config.text_config.sliding_window, 4)

            model = model_class(config).to(torch_device).eval()

            # Resume from cache doesn't work with random attention mask.
            inputs_dict["attention_mask"] = torch.ones_like(inputs_dict["attention_mask"])

            out_reference = model.generate(**inputs_dict, max_new_tokens=15, do_sample=False)

            # Prefill the cache
            out_prefill = model.generate(
                **inputs_dict,
                max_new_tokens=prefill_max_new_tokens,
                max_cache_len=100,
                do_sample=False,
                return_dict_in_generate=True,
                use_cache=True,
                cache_implementation=cache_implementation,
            )

            # Decode from cache and pass more than sliding_window unseen input ids.
            input_ids_reference = out_reference[:, :-3]
            out = model.generate(
                input_ids=input_ids_reference,
                # Pass attention mask explicitly as input_ids_reference sometimes contains randomly generated
                # pad tokens which trips up the automatic attention mask generation.
                attention_mask=torch.ones_like(input_ids_reference),
                cache=out_prefill.cache,
                max_new_tokens=3,
                do_sample=False,
                return_dict_in_generate=True,
                use_cache=True,
            )
            self.assertEqual(out.sequences.tolist(), out_reference.tolist())

            prompt_length = inputs_dict["input_ids"].shape[1]
            reference_layers = [
                layer for layer in out.cache.layers if layer._layer_type == "reference_sliding_attention"
            ]
            self.assertGreater(len(reference_layers), 0)
            for layer in reference_layers:
                self.assertEqual(layer.prefill_length, prompt_length)

    def test_generate_dynamic_cache_sliding_window_too_small(self):
        self._check_generate_cache_sliding_window_too_small(cache_implementation="dynamic", prefill_max_new_tokens=1)

    def test_generate_static_cache_sliding_window_too_small(self):
        self._check_generate_cache_sliding_window_too_small(cache_implementation="static", prefill_max_new_tokens=1)

    def test_generate_dynamic_cache_sliding_window_too_small_cache_full(self):
        """Continue from full cache"""
        self._check_generate_cache_sliding_window_too_small(cache_implementation="dynamic", prefill_max_new_tokens=6)

    def test_generate_static_cache_sliding_window_too_small_cache_full(self):
        """Continue from full cache"""
        self._check_generate_cache_sliding_window_too_small(cache_implementation="static", prefill_max_new_tokens=6)

    def _check_manual_forward_cache(self, cache_implementation: str):
        """Test that the states of the first forward pass are the prefill states if set_prefill_length is not explicitly called."""
        for model_class in self.all_generative_model_classes:
            config, inputs_dict = self.prepare_config_and_inputs_for_generate()
            sliding_window = config.text_config.sliding_window
            num_decode_steps = 2 * sliding_window

            model = model_class(config).to(torch_device).eval()
            input_ids = inputs_dict["input_ids"]
            prompt_length = input_ids.shape[1]
            cache = (
                StaticCache(config=config.get_text_config(), max_cache_len=prompt_length + num_decode_steps)
                if cache_implementation == "static"
                else DynamicCache(config=config.get_text_config())
            )

            next_tokens = input_ids
            with torch.no_grad():
                for _ in range(num_decode_steps + 1):
                    outputs = model(input_ids=next_tokens, cache=cache, use_cache=True)
                    next_tokens = outputs.logits[:, -1:].argmax(dim=-1)

            reference_layers = [layer for layer in cache.layers if layer._layer_type == "reference_sliding_attention"]
            self.assertGreater(len(reference_layers), 0)
            for layer in reference_layers:
                self.assertEqual(layer.prefill_length, prompt_length)

    def test_manual_forward_dynamic_cache(self):
        self._check_manual_forward_cache(cache_implementation="dynamic")

    def test_manual_forward_static_cache(self):
        self._check_manual_forward_cache(cache_implementation="static")

    @require_flash_attn
    @require_torch_accelerator
    @pytest.mark.flash_attn_test
    def test_flash_attention_raises_on_several_tokens_after_prefill(self):
        # Flash Attention attends to the whole forward, so it cannot apply the window to several tokens after the prefill
        config, inputs_dict = self.prepare_config_and_inputs_for_generate()
        model = UnlimitedOcrForConditionalGeneration(config).to(torch_device).eval()
        cache = DynamicCache(config=config.get_text_config())
        with torch.no_grad():
            model(input_ids=inputs_dict["input_ids"], cache=cache, use_cache=True)

        text_config = config.get_text_config()
        text_config._attn_implementation = "flash_attention_2"
        inputs_embeds = torch.zeros(inputs_dict["input_ids"].shape[0], 2, text_config.hidden_size, device=torch_device)
        with self.assertRaisesRegex(ValueError, "Flash Attention cannot handle mask overlays"):
            create_reference_sliding_window_causal_mask(text_config, inputs_embeds, attention_mask=None, cache=cache)
        # A single token after the prefill only sees the prefill and the last window kept in the cache
        create_reference_sliding_window_causal_mask(
            text_config, inputs_embeds[:, :1], attention_mask=None, cache=cache
        )

    def test_generate_cache_chunked_prefill(self):
        """Test that a chunked prefill keeps all prompt tokens as prefill, not only the first chunk."""
        for model_class in self.all_generative_model_classes:
            config, inputs_dict = self.prepare_config_and_inputs_for_generate()
            model = model_class(config).to(torch_device).eval()

            input_ids = inputs_dict["input_ids"]
            prompt_length = input_ids.shape[1]
            out = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=3,
                min_new_tokens=3,
                do_sample=False,
                prefill_chunk_size=prompt_length // 2,
                return_dict_in_generate=True,
            )

            reference_layers = [
                layer for layer in out.cache.layers if layer._layer_type == "reference_sliding_attention"
            ]
            self.assertGreater(len(reference_layers), 0)
            for layer in reference_layers:
                self.assertEqual(layer.prefill_length, prompt_length)


@require_torch
class UnlimitedOcrIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "baidu/Unlimited-OCR"

    def setUp(self):
        super().setUp()
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def get_messages(self, images, text):
        if not isinstance(images, list):
            images = [images]
        return [
            {
                "role": "user",
                "content": [{"type": "image", "image": image} for image in images] + [{"type": "text", "text": text}],
            }
        ]

    @slow
    @require_torch_accelerator
    def test_small_model_integration_test_document_parsing(self):
        model = UnlimitedOcrForConditionalGeneration.from_pretrained(self.model_id, device_map=torch_device).eval()
        image = load_image(
            url_to_local_path(
                "https://huggingface.co/datasets/hf-internal-testing/fixtures_got_ocr/resolve/main/image_ocr.jpg"
            )
        )
        messages = self.get_messages(image, "document parsing.")
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        # The reference implementation uses autocast: https://huggingface.co/baidu/Unlimited-OCR/blob/main/modeling_unlimitedocr.py#L1042
        with torch.autocast(device_type=torch_device, dtype=torch.bfloat16):
            generate_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=20,
            )
        decoded, detections = self.processor.decode(
            generate_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False, return_detections=True
        )
        # Expected text is a regex because predicted bbox coordinates can vary by some pixels due to non-determinism.
        # We check bbox separately.
        EXPECTED_TEXT, EXPECTED_BOXES = Expectations(
            {
                ("cuda", 9): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 88, 497, 171]]),
                ("cuda", 8): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 88, 497, 171]]),
                ("rocm", 9): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 87, 497, 171]]),
                ("xpu", 5): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 87, 497, 171]]),
                ("cpu", None): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 87, 497, 171]]),
                ("tpu", None): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 88, 497, 171]]),
            }
        ).get_expectation()  # fmt: skip
        self.assertRegex(decoded, rf"\A{EXPECTED_TEXT}\Z")
        boxes = [detection["box"] for detection in detections]
        torch.testing.assert_close(torch.tensor(boxes), torch.tensor(EXPECTED_BOXES), atol=2, rtol=0)

    @slow
    @require_torch_accelerator
    def test_small_model_integration_test_document_parsing_no_skip_special_tokens(self):
        model = UnlimitedOcrForConditionalGeneration.from_pretrained(self.model_id, device_map=torch_device).eval()
        image = load_image(
            url_to_local_path(
                "https://huggingface.co/datasets/hf-internal-testing/fixtures_got_ocr/resolve/main/image_ocr.jpg"
            )
        )
        messages = self.get_messages(image, "document parsing.")
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        with torch.autocast(device_type=torch_device, dtype=torch.bfloat16):
            generate_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=20,
            )
        decoded, detections = self.processor.decode(
            generate_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False, return_detections=True
        )
        # Expected text is a regex because predicted bbox coordinates can vary by some pixels due to non-determinism.
        # We check bbox separately.
        EXPECTED_TEXT, EXPECTED_BOXES = Expectations(
            {
                ("cuda", 9): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 88, 497, 171]]),
                ("cuda", 8): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 88, 497, 171]]),
                ("rocm", 9): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 88, 497, 171]]),
                ("xpu", 5): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 87, 497, 171]]),
                ("cpu", None): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 87, 497, 171]]),
                ("tpu", None): (r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+", [[383, 88, 497, 171]]),
            }
        ).get_expectation()  # fmt: skip
        self.assertRegex(decoded, rf"\A{EXPECTED_TEXT}\Z")
        self.assertEqual(
            [(detection["region_type"], detection["text"]) for detection in detections], [("image", "\n")]
        )
        boxes = [detection["box"] for detection in detections]
        torch.testing.assert_close(torch.tensor(boxes), torch.tensor(EXPECTED_BOXES), atol=2, rtol=0)

    @slow
    @require_torch_accelerator
    def test_small_model_integration_test_document_parsing_batched(self):
        model = UnlimitedOcrForConditionalGeneration.from_pretrained(self.model_id, device_map=torch_device).eval()
        image1 = load_image(
            url_to_local_path(
                "https://huggingface.co/datasets/hf-internal-testing/fixtures_got_ocr/resolve/main/image_ocr.jpg"
            )
        )
        image2 = load_image(
            url_to_local_path(
                "https://huggingface.co/datasets/hf-internal-testing/fixtures_got_ocr/resolve/main/multi_box.png"
            )
        )
        messages = [self.get_messages(image, "document parsing.") for image in [image1, image2]]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device, dtype=torch.bfloat16)

        with torch.autocast(device_type=torch_device, dtype=torch.bfloat16):
            generate_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=20,
            )
        decoded, detections = self.processor.batch_decode(
            generate_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=False, return_detections=True
        )
        # Expected text is a regex because predicted bbox coordinates can vary by some pixels due to non-determinism.
        # We check bbox separately.
        EXPECTED_TEXTS, EXPECTED_BOXES = Expectations(
            {
                ("cuda", 9): (
                    [
                        r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+",
                        r"<\|det\|>header \[\d+, \d+, \d+, \d+\]<\|/det\|>Advanced Template and Styl",
                    ],
                    [[[383, 88, 497, 171]], [[53, 23, 365, 41]]],
                ),
                ("cuda", 8): (
                    [
                        r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+",
                        r"<\|det\|>header \[\d+, \d+, \d+, \d+\]<\|/det\|>Advanced Template and Styl",
                    ],
                    [[[383, 88, 497, 171]], [[53, 23, 365, 41]]],
                ),
                ("rocm", 9): (
                    [
                        r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+",
                        r"<\|det\|>header \[\d+, \d+, \d+, \d+\]<\|/det\|>Advanced Template and Styl",
                    ],
                    [[[383, 88, 497, 171]], [[53, 23, 365, 41]]],
                ),
                ("xpu", 5): (
                    [
                        r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+",
                        r"<\|det\|>header \[\d+, \d+, \d+, \d+\]<\|/det\|>Advanced Template and Styl",
                    ],
                    [[[383, 87, 497, 171]], [[53, 23, 365, 41]]],
                ),
                ("cpu", None): (
                    [
                        r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+",
                        r"<\|det\|>header \[\d+, \d+, \d+, \d+\]<\|/det\|>Advanced Template and Styl",
                    ],
                    [[[383, 87, 497, 171]], [[53, 23, 365, 41]]],
                ),
                ("tpu", None): (
                    [
                        r"<\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>title \[\d+",
                        r"<\|det\|>header \[\d+, \d+, \d+, \d+\]<\|/det\|>Advanced Template and Styl",
                    ],
                    [[[383, 88, 497, 171]], [[53, 23, 365, 41]]],
                ),
            }
        ).get_expectation()
        self.assertEqual(len(decoded), len(EXPECTED_TEXTS))
        self.assertRegex(decoded[0], rf"\A{EXPECTED_TEXTS[0]}\Z")
        self.assertRegex(decoded[1], rf"\A{EXPECTED_TEXTS[1]}\Z")
        boxes = [[detection["box"] for detection in sample_detections] for sample_detections in detections]
        torch.testing.assert_close(torch.tensor(boxes), torch.tensor(EXPECTED_BOXES), atol=2, rtol=0)

    @slow
    @require_torch_accelerator
    def test_small_model_integration_test_multi_page_document_parsing(self):
        model = UnlimitedOcrForConditionalGeneration.from_pretrained(self.model_id, device_map=torch_device).eval()
        image1 = load_image(
            url_to_local_path(
                "https://huggingface.co/datasets/hf-internal-testing/fixtures_got_ocr/resolve/main/image_ocr.jpg"
            )
        )
        image2 = load_image(
            url_to_local_path(
                "https://huggingface.co/datasets/hf-internal-testing/fixtures_got_ocr/resolve/main/multi_box.png"
            )
        )
        messages = self.get_messages([image1, image2], "Multi page parsing.")
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"crop_to_patches": False},
        ).to(model.device)

        with torch.autocast(device_type=torch_device, dtype=torch.bfloat16):
            generate_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=20,
            )
        decoded, detections = self.processor.decode(
            generate_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False, return_detections=True
        )
        # Expected text is a regex because predicted bbox coordinates can vary by some pixels due to non-determinism.
        # We check bbox separately.
        EXPECTED_TEXT, EXPECTED_BOXES = Expectations(
            {
                ("cuda", 9): (r"<PAGE><\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>", [[382, 87, 489, 174]]),
                ("cuda", 8): (r"<PAGE><\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>", [[382, 87, 489, 174]]),
                ("rocm", 9): (r"<PAGE><\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>", [[384, 87, 489, 174]]),
                ("xpu", 5): (r"<PAGE><\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>", [[384, 87, 489, 174]]),
                ("cpu", None): (r"<PAGE><\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>", [[384, 87, 489, 174]]),
                ("tpu", None): (r"<PAGE><\|det\|>image \[\d+, \d+, \d+, \d+\]<\|/det\|>\n<\|det\|>", [[382, 87, 489, 174]]),
            }
        ).get_expectation()  # fmt: skip
        self.assertRegex(decoded, rf"\A{EXPECTED_TEXT}\Z")
        boxes = [detection["box"] for detection in detections]
        torch.testing.assert_close(torch.tensor(boxes), torch.tensor(EXPECTED_BOXES), atol=3, rtol=0)
