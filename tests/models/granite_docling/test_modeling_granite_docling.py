# Copyright 2026 IBM and The HuggingFace Team. All rights reserved.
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
"""Testing suite for the PyTorch GraniteDocling model."""

import unittest
from unittest import mock

from huggingface_hub import hf_hub_download

from transformers import (
    AutoProcessor,
    GraniteDoclingConfig,
    GraniteDoclingForConditionalGeneration,
    GraniteDoclingModel,
    is_torch_available,
)
from transformers.image_utils import load_image
from transformers.testing_utils import (
    Expectations,
    require_torch,
    slow,
    torch_device,
)

from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import floats_tensor, ids_tensor
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch


def _concat_features(features):
    if isinstance(features, torch.Tensor):
        return features
    return torch.cat(list(features), dim=0)


class GraniteDoclingModelTester(VLMModelTester):
    base_model_class = GraniteDoclingModel
    config_class = GraniteDoclingConfig
    conditional_generation_class = GraniteDoclingForConditionalGeneration

    small_config_overrides = {
        # fixes unwanted conversions during sdpa vs eager tests (forces bsz==7)
        "batch_size": 7,
        "hidden_size": 64,
        "intermediate_size": 37,
        "shared_intermediate_size": 37,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        # A 16x16 tile with 4x4 patches gives 16 patch tokens per tile; pixel shuffling by 2 leaves 4 image tokens
        # on the coarse path, which the shared tests take, and 16 on the fine path.
        "image_size": 16,
        "patch_size": 4,
        "scale_factor": 2,
        "num_image_tokens": 4,
        "num_tiles": 1,
        "deepstack_visual_indexes": [1],
        "density_router_hidden_size": 8,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values.setdefault("out_hidden_size", values["hidden_size"])
        # The checkpoint defaults scale attention scores by 1/64; keep the usual 1/sqrt(head_dim) for the tiny model
        values.setdefault("attention_multiplier", (values["hidden_size"] // values["num_attention_heads"]) ** -0.5)
        if "seq_length" not in kwargs:
            values["seq_length"] = 7 + 4 * values["num_image_tokens"]
        return values

    def create_pixel_values(self, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        return floats_tensor(
            [batch_size, self.num_tiles, self.num_channels, self.image_size, self.image_size], scale=1.0
        )

    def place_image_tokens(self, input_ids, config):
        image_token_id = getattr(config, "image_token_id", self.image_token_id)
        input_ids = input_ids.clone()
        input_ids[input_ids == image_token_id] = self.bos_token_id
        input_ids[:, : self.num_image_tokens] = image_token_id
        return input_ids

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size=None):
        # As from the processor: every tile is real and the batch takes the coarse path (no `tile_fine_mask`)
        pixel_attention_mask = torch.ones(pixel_values.shape[:2], dtype=torch.bool, device=pixel_values.device)
        router_labels = torch.zeros(pixel_values.shape[0], dtype=torch.float32)
        router_labels[0] = 1.0
        return {"pixel_attention_mask": pixel_attention_mask, "router_labels": router_labels}


@require_torch
class GraniteDoclingModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = GraniteDoclingModelTester
    additional_model_inputs = ["pixel_attention_mask"]  # needed for e.g. FA tests
    # Image tokens of all tiles come flattened in tile order, not one row per image
    skip_test_image_features_output_shape = True
    # A batch takes one connector path, so the fine path gets no gradient from the coarse batch of the shared tests
    test_all_params_have_gradient = False

    def prepare_config_and_inputs_for_generate(self, batch_size=2):
        # Like `labels`, the router labels are a training target, not a generation input
        config, inputs_dict = super().prepare_config_and_inputs_for_generate(batch_size=batch_size)
        inputs_dict.pop("router_labels", None)
        return config, inputs_dict

    def test_fine_route_image_features(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteDoclingModel(config).to(torch_device).eval()
        pixel_values, pixel_attention_mask = inputs_dict["pixel_values"], inputs_dict["pixel_attention_mask"]
        batch_size = pixel_values.shape[0]
        hidden_size = config.text_config.hidden_size
        coarse_tokens = self.model_tester.num_image_tokens
        fine_tokens = coarse_tokens * 4

        with torch.no_grad():
            coarse = model.get_image_features(pixel_values, pixel_attention_mask)
            fine = model.get_image_features(
                pixel_values, pixel_attention_mask, tile_fine_mask=torch.ones(batch_size, dtype=torch.bool)
            )

        # One tensor per sample, four times as many image tokens per tile on the fine path
        self.assertEqual(len(coarse.pooler_output), batch_size)
        self.assertEqual(_concat_features(coarse.pooler_output).shape, (batch_size * coarse_tokens, hidden_size))
        self.assertEqual(_concat_features(fine.pooler_output).shape, (batch_size * fine_tokens, hidden_size))
        for coarse_features, fine_features in zip(coarse.deepstack_features, fine.deepstack_features):
            self.assertEqual(_concat_features(coarse_features).shape, (batch_size * coarse_tokens, hidden_size))
            self.assertEqual(_concat_features(fine_features).shape, (batch_size * fine_tokens, hidden_size))
        # The vision encoder does not depend on the route
        torch.testing.assert_close(coarse.last_hidden_state, fine.last_hidden_state)

    def test_padding_tiles_are_dropped(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteDoclingModel(config).to(torch_device).eval()
        pixel_values = inputs_dict["pixel_values"]
        batch_size = pixel_values.shape[0]
        # Every sample gets a second tile, which is a real tile for the first sample only
        padded_pixel_values = torch.cat([pixel_values, torch.rand_like(pixel_values)], dim=1)
        pixel_attention_mask = torch.ones(batch_size, 2, dtype=torch.bool, device=pixel_values.device)
        pixel_attention_mask[1:, 1] = False

        with torch.no_grad():
            features = model.get_image_features(padded_pixel_values, pixel_attention_mask)
            reference = model.get_image_features(pixel_values, inputs_dict["pixel_attention_mask"])

        tile_tokens = self.model_tester.num_image_tokens
        self.assertEqual(
            [len(sample) for sample in features.pooler_output], [2 * tile_tokens] + [tile_tokens] * (batch_size - 1)
        )
        for sample, expected in zip(features.pooler_output[1:], reference.pooler_output[1:]):
            torch.testing.assert_close(sample, expected)
        self.assertEqual(features.router_logits.shape, (batch_size,))

    def test_router_loss(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteDoclingForConditionalGeneration(config).to(torch_device)
        model.train()
        batch_size = inputs_dict["input_ids"].shape[0]
        router_labels = torch.zeros(batch_size, dtype=torch.bool, device=torch_device)
        router_labels[0] = True

        inputs = {key: value for key, value in inputs_dict.items() if key != "router_labels"}
        outputs = model(**inputs, labels=inputs["input_ids"], router_labels=router_labels)
        self.assertEqual(outputs.router_logits.shape, (batch_size,))
        self.assertTrue(torch.isfinite(outputs.loss))
        outputs.loss.backward()
        for name, parameter in model.named_parameters():
            if name.startswith("model.density_router."):
                self.assertIsNotNone(parameter.grad, f"{name} has no gradient")

        # Without the router the same inputs still run and the loss is the language modeling loss only
        config.density_router_hidden_size = None
        model = GraniteDoclingForConditionalGeneration(config).to(torch_device).eval()
        self.assertIsNone(model.model.density_router)
        outputs = model(**inputs_dict, labels=inputs_dict["input_ids"])
        self.assertIsNone(outputs.router_logits)
        self.assertTrue(torch.isfinite(outputs.loss))

    def _auto_fine_route_inputs(self, config):
        # Three one-tile samples; the prompt has the image tokens of the coarse path, as the processor returns it
        tester = self.model_tester
        tile_tokens = tester.num_image_tokens
        seq_length = tile_tokens + 5
        input_ids = ids_tensor([3, seq_length], config.text_config.vocab_size - 4) + 4
        input_ids[input_ids == config.image_token_id] = tester.bos_token_id
        input_ids[:, 1 : 1 + tile_tokens] = config.image_token_id
        pixel_values = floats_tensor([3, 1, tester.num_channels, tester.image_size, tester.image_size], scale=1.0)
        pixel_attention_mask = torch.ones((3, 1), dtype=torch.bool, device=torch_device)
        return input_ids, pixel_values, pixel_attention_mask

    def test_auto_fine_route_generate(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteDoclingForConditionalGeneration(config).to(torch_device).eval()
        input_ids, pixel_values, pixel_attention_mask = self._auto_fine_route_inputs(config)
        seq_length = input_ids.shape[1]
        generate_kwargs = {"max_new_tokens": 4, "min_new_tokens": 4, "pad_token_id": config.text_config.pad_token_id}
        # The router sends the first and the last sample to the fine path
        fine_route_mask = [True, False, True]
        router_logits = torch.tensor([8.0, -8.0, 8.0], device=torch_device)

        with (
            mock.patch.object(model.model.density_router, "forward", return_value=router_logits),
            mock.patch.object(
                model.model.vision_model, "encode", wraps=model.model.vision_model.encode
            ) as vision_encoder,
            torch.no_grad(),
        ):
            routed = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                fine_route="auto",
                **generate_kwargs,
            )
            # The router decision and the image features come from one pass of the vision encoder
            self.assertEqual(vision_encoder.call_count, 1)

            # The prompt comes back as it was passed, also for the samples that got more image tokens
            self.assertEqual(routed.shape, (3, seq_length + 4))
            torch.testing.assert_close(routed[:, :seq_length], input_ids)

            # Each sample generates what it generates alone on the path the router chose
            for sample_idx, fine in enumerate(fine_route_mask):
                sample_ids = input_ids[sample_idx : sample_idx + 1]
                inputs = {}
                if fine:
                    repeats = torch.where(sample_ids[0] == config.image_token_id, 4, 1)
                    sample_ids = sample_ids[0].repeat_interleave(repeats)[None]
                    inputs["tile_fine_mask"] = torch.ones(1, dtype=torch.bool, device=torch_device)
                alone = model.generate(
                    input_ids=sample_ids,
                    pixel_values=pixel_values[sample_idx : sample_idx + 1],
                    pixel_attention_mask=pixel_attention_mask[sample_idx : sample_idx + 1],
                    **inputs,
                    **generate_kwargs,
                )
                torch.testing.assert_close(routed[sample_idx, seq_length:], alone[0, sample_ids.shape[1] :])

            dict_outputs = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                fine_route="auto",
                return_dict_in_generate=True,
                **generate_kwargs,
            )
            torch.testing.assert_close(dict_outputs.sequences, routed)

    def test_auto_fine_route_image_features(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteDoclingModel(config).to(torch_device).eval()
        _, pixel_values, pixel_attention_mask = self._auto_fine_route_inputs(config)
        router_logits = torch.tensor([8.0, -8.0, 8.0], device=torch_device)

        with mock.patch.object(model.density_router, "forward", return_value=router_logits), torch.no_grad():
            routed = model.get_image_features(pixel_values, pixel_attention_mask, fine_route="auto")
            coarse = model.get_image_features(pixel_values, pixel_attention_mask)
            fine = model.get_image_features(
                pixel_values, pixel_attention_mask, tile_fine_mask=torch.ones(3, dtype=torch.bool)
            )

        self.assertEqual(routed.fine_route_mask.tolist(), [True, False, True])
        # On one path, the features are those of the vision model with its connector
        tiles = pixel_values[pixel_attention_mask].to(model.dtype)
        for is_fine, outputs in ((False, coarse), (True, fine)):
            with torch.no_grad():
                expected = model.vision_model(pixel_values=tiles, fine=is_fine)
            torch.testing.assert_close(torch.cat(outputs.pooler_output), expected.pooler_output)
            for features, expected_features in zip(outputs.deepstack_features, expected.deepstack_features):
                torch.testing.assert_close(torch.cat(features), expected_features)
        # Each sample has the image features of its own path
        for sample_idx, expected in enumerate([fine, coarse, fine]):
            torch.testing.assert_close(routed.pooler_output[sample_idx], expected.pooler_output[sample_idx])
            for routed_features, expected_features in zip(routed.deepstack_features, expected.deepstack_features):
                torch.testing.assert_close(routed_features[sample_idx], expected_features[sample_idx])

    def test_fine_route_errors(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteDoclingForConditionalGeneration(config).to(torch_device).eval()
        input_ids, pixel_values, pixel_attention_mask = self._auto_fine_route_inputs(config)
        inputs = {"input_ids": input_ids, "pixel_values": pixel_values, "pixel_attention_mask": pixel_attention_mask}
        # The fine path of the whole batch is built by the processor (`tile_fine_mask`), not by `generate`
        with self.assertRaisesRegex(ValueError, "call the processor"):
            model.generate(**inputs, fine_route=True, max_new_tokens=2)
        with self.assertRaisesRegex(ValueError, "without `fine_route`"):
            model.generate(
                **inputs, tile_fine_mask=torch.ones(3, dtype=torch.bool), fine_route="auto", max_new_tokens=2
            )

        # A model without a density router cannot choose the path
        config.density_router_hidden_size = None
        model = GraniteDoclingForConditionalGeneration(config).to(torch_device).eval()
        with self.assertRaisesRegex(ValueError, "needs a density router"):
            model.generate(**inputs, fine_route="auto", max_new_tokens=2)

    def test_beam_search_expands_per_sample_image_features(self):
        # Generation repeats each sample's image features once per beam, which needs one feature tensor per sample.
        # The two samples have different tile counts, so the second one carries a padding tile.
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteDoclingForConditionalGeneration(config).to(torch_device).eval()
        tile_tokens = self.model_tester.num_image_tokens
        seq_length = 2 * tile_tokens + 5
        text_ids = ids_tensor([2, seq_length], config.text_config.vocab_size - 4) + 4
        input_ids = text_ids.clone()
        input_ids[0, : 2 * tile_tokens] = config.image_token_id
        input_ids[1, :tile_tokens] = config.image_token_id
        tester = self.model_tester
        pixel_values = floats_tensor([2, 2, tester.num_channels, tester.image_size, tester.image_size], scale=1.0)
        pixel_attention_mask = torch.tensor([[True, True], [True, False]], device=torch_device)
        generate_kwargs = {"max_new_tokens": 4, "min_new_tokens": 4, "pad_token_id": config.text_config.pad_token_id}

        with torch.no_grad():
            beams = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                num_beams=2,
                num_return_sequences=2,
                **generate_kwargs,
            )
            sampled = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                do_sample=True,
                num_return_sequences=2,
                **generate_kwargs,
            )
            first_alone = model.generate(
                input_ids=input_ids[:1],
                pixel_values=pixel_values[:1],
                pixel_attention_mask=pixel_attention_mask[:1],
                num_beams=2,
                num_return_sequences=2,
                **generate_kwargs,
            )
            second_alone = model.generate(
                input_ids=input_ids[1:],
                pixel_values=pixel_values[1:, :1],
                pixel_attention_mask=pixel_attention_mask[1:, :1],
                num_beams=2,
                num_return_sequences=2,
                **generate_kwargs,
            )

        self.assertEqual(beams.shape, (4, seq_length + 4))
        self.assertEqual(sampled.shape, (4, seq_length + 4))
        # Beams 0-1 belong to the first sample and 2-3 to the second, as when each sample runs alone
        torch.testing.assert_close(beams[:2], first_alone)
        torch.testing.assert_close(beams[2:], second_alone)


@unittest.skip(reason="waiting for official ckpts to go public")
@require_torch
@slow
class GraniteDoclingIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "ibm-granite/granite-docling-v2-500m"

    def setUp(self):
        super().setUp()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        # Page 1 of Auer et al., "Docling Technical Report", arXiv:2408.09869, stored next to the checkpoint
        self.image = load_image(hf_hub_download(self.model_id, "docling_technical_report_p1.png"))
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "<doclang>"}]}]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)

    def test_model_integration(self):
        expected_num_tiles = 13
        # Decode keeps the DocLang tags. skip_special_tokens=False is what a parser consumes.
        expected_output = Expectations(
            {
                (
                    "cuda",
                    None,
                ): '<doclang><page_header><layer value="furniture"/><location value="15"/><location value="105"/><location value="30"/><location value="359"/>arXiv:2408.09869v5  [cs.CL]  9 Dec 2024</page_header><picture><label value="logo"/><location value="220"/><location value="50"/><location value="290"/><location value="105"/></picture><heading level="2"><location value="178"/><location value="145"/><location value="334"/><location value="156"/>Docling Technical Report</heading><text><location value="237"/><location value="181"/><location value="275"/><location value="187"/>Version 1.0</text>'
            }
        )
        model = GraniteDoclingForConditionalGeneration.from_pretrained(self.model_id, dtype=torch.bfloat16).to(
            torch_device
        )
        inputs = self.processor(text=self.prompt, images=self.image, return_tensors="pt").to(model.device)
        self.assertEqual(inputs["pixel_values"].shape[1], expected_num_tiles)
        self.assertEqual((inputs["input_ids"] == self.processor.image_token_id).sum().item(), expected_num_tiles * 64)

        output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        generated_text = self.processor.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False)
        self.assertEqual(generated_text, expected_output.get_expectation())

    def test_model_integration_fine_route(self):
        expected_num_tiles = 13
        expected_output = Expectations(
            {
                (
                    "cuda",
                    None,
                ): '<doclang><page_header><layer value="furniture"/><location value="15"/><location value="105"/><location value="30"/><location value="359"/>arXiv:2408.09869v5 [cs.CL] 9 Dec 2024</page_header><picture><label value="logo"/><location value="220"/><location value="50"/><location value="290"/><location value="105"/></picture><heading level="2"><location value="178"/><location value="145"/><location value="334"/><location value="156"/>Docling Technical Report</heading><text><location value="237"/><location value="181"/><location value="275"/><location value="187"/>Version 1.0</text><text><location value="95"/>'
            }
        )
        model = GraniteDoclingForConditionalGeneration.from_pretrained(self.model_id, dtype=torch.bfloat16).to(
            torch_device
        )
        inputs = self.processor(text=self.prompt, images=self.image, return_tensors="pt", fine_route=True).to(
            model.device
        )
        self.assertEqual((inputs["input_ids"] == self.processor.image_token_id).sum().item(), expected_num_tiles * 256)
        self.assertTrue(inputs["tile_fine_mask"].all())

        output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        generated_text = self.processor.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False)
        self.assertEqual(generated_text, expected_output.get_expectation())

    def test_model_integration_batched(self):
        expected_output = Expectations(
            {
                ("cuda", None): [
                    '<doclang><page_header><layer value="furniture"/><location value="15"/><location value="105"/><location value="30"/><location value="359"/>arXiv:2408.09869v5  [cs.CL]  9 Dec ',
                    '<doclang><picture><label value="logo"/><location value="220"/><location value="150"/><location value="291"/><location value="318"/></picture><heading level="2"><location value="177"/><location value="432"/><location value="334"/><location value="467"/>Docling Technical Report</heading><page_footer><layer value="furniture"/><location value="13"/><location value="417"/><location value="29"/><location value="496"/>2024</page_footer></doclang>',
                ]
            }
        )
        model = GraniteDoclingForConditionalGeneration.from_pretrained(self.model_id, dtype=torch.bfloat16).to(
            torch_device
        )
        # The top third of the report page is a wide strip, so it takes a different tile grid from the full page
        # and the processor pads its tiles.
        strip = self.image.crop((0, 0, self.image.width, self.image.height // 3))
        pages = [self.image, strip]
        inputs = self.processor(
            text=[self.prompt, self.prompt], images=[[page] for page in pages], padding=True, return_tensors="pt"
        ).to(model.device)
        self.assertFalse(inputs["pixel_attention_mask"].all())

        output = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        generated_texts = self.processor.batch_decode(
            output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=False
        )
        self.assertEqual(generated_texts, expected_output.get_expectation())

        # Each page of the batch decodes as it does alone
        for page, generated_text in zip(pages, generated_texts):
            single = self.processor(text=self.prompt, images=page, return_tensors="pt").to(model.device)
            alone = model.generate(**single, max_new_tokens=32, do_sample=False)
            alone_text = self.processor.decode(alone[0, single["input_ids"].shape[1] :], skip_special_tokens=False)
            self.assertEqual(alone_text, generated_text)
