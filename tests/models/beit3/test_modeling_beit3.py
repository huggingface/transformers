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
"""Testing suite for the PyTorch BEiT-3 model."""

import unittest

from parameterized import parameterized

from transformers import Beit3Config, is_torch_available, is_vision_available, set_seed
from transformers.testing_utils import require_torch, require_vision, slow, torch_device

from ...test_backbone_common import BackboneTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, floats_tensor, ids_tensor, random_attention_mask


if is_vision_available():
    from PIL import Image

if is_torch_available():
    import torch

    from transformers import (
        AutoProcessor,
        Beit3Backbone,
        Beit3ForCaptioning,
        Beit3ForImageClassification,
        Beit3ForImageTextRetrieval,
        Beit3ForVisualQuestionAnswering,
        Beit3ForVisualReasoning,
        Beit3Model,
    )


class Beit3ModelTester:
    def __init__(
        self,
        parent,
        batch_size=3,
        seq_length=7,
        image_size=32,
        patch_size=8,
        num_channels=3,
        vocab_size=99,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=37,
        max_position_embeddings=32,
        num_labels=5,
        is_training=True,
        num_masks=4,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_labels = num_labels
        self.is_training = is_training
        self.num_masks = num_masks
        self.num_vision_tokens = (image_size // patch_size) ** 2 + 1
        # image tokens + text tokens, used by the common tests
        self.expected_seq_len = self.num_vision_tokens + seq_length
        # `bool_masked_pos` has one entry per image patch (without the [CLS] token)
        self.mask_length = self.num_vision_tokens - 1

    def get_config(self):
        return Beit3Config(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            image_size=self.image_size,
            patch_size=self.patch_size,
            num_channels=self.num_channels,
            max_position_embeddings=self.max_position_embeddings,
            num_labels=self.num_labels,
            mask_token_id=self.vocab_size - 1,
        )

    def prepare_config_and_inputs(self):
        pixel_values = floats_tensor([self.batch_size, self.num_channels, self.image_size, self.image_size])
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        attention_mask = random_attention_mask([self.batch_size, self.seq_length])
        return self.get_config(), pixel_values, input_ids, attention_mask

    def prepare_config_and_inputs_for_common(self):
        config, pixel_values, input_ids, attention_mask = self.prepare_config_and_inputs()
        return config, {"pixel_values": pixel_values, "input_ids": input_ids, "attention_mask": attention_mask}

    def create_and_check_model(self, config, pixel_values, input_ids, attention_mask):
        model = Beit3Model(config).to(torch_device).eval()
        with torch.no_grad():
            joint = model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask)
            image = model(pixel_values=pixel_values)
            text = model(input_ids=input_ids, attention_mask=attention_mask)
        self.parent.assertEqual(
            joint.last_hidden_state.shape,
            (self.batch_size, self.num_vision_tokens + self.seq_length, self.hidden_size),
        )
        self.parent.assertEqual(
            image.last_hidden_state.shape, (self.batch_size, self.num_vision_tokens, self.hidden_size)
        )
        self.parent.assertEqual(text.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))


class Beit3VisualReasoningModelTester(Beit3ModelTester):
    def prepare_config_and_inputs_for_common(self):
        config, inputs_dict = super().prepare_config_and_inputs_for_common()
        # a pair of images per sentence
        inputs_dict["pixel_values"] = torch.stack([inputs_dict["pixel_values"]] * 2, dim=1)
        return config, inputs_dict


@require_torch
class Beit3TestMixin(ModelTesterMixin):
    test_torch_exportable = False
    # the text branch (weights of the text tokens) is not used by the image classification model
    test_all_params_have_gradient = False
    additional_model_inputs = ["pixel_values"]
    model_tester_class = Beit3ModelTester

    def setUp(self):
        self.model_tester = self.model_tester_class(self)
        self.config_tester = ConfigTester(self, config_class=Beit3Config, hidden_size=37)

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)
        batch_size = self.model_tester.batch_size
        if model_class.__name__ == "Beit3ForImageClassification":
            inputs_dict.pop("input_ids", None)
            inputs_dict.pop("attention_mask", None)
        if return_labels:
            if model_class.__name__ in ("Beit3ForImageClassification", "Beit3ForVisualReasoning"):
                inputs_dict["labels"] = torch.zeros(batch_size, dtype=torch.long, device=torch_device)
            elif model_class.__name__ == "Beit3ForCaptioning":
                inputs_dict["labels"] = torch.zeros(
                    batch_size, self.model_tester.seq_length, dtype=torch.long, device=torch_device
                )
            elif model_class.__name__ == "Beit3ForImageTextRetrieval":
                inputs_dict["return_loss"] = True
            elif model_class.__name__ == "Beit3ForVisualQuestionAnswering":
                inputs_dict["labels"] = torch.zeros(
                    batch_size, self.model_tester.num_labels, dtype=torch.float, device=torch_device
                )
        return inputs_dict

    def _encoder_outputs_and_seq_len(self, model_class, outputs):
        """The output holding `hidden_states` / `attentions` and the number of tokens that went through the encoder."""
        if model_class.__name__ == "Beit3ForImageClassification":
            return outputs, self.model_tester.num_vision_tokens
        if model_class.__name__ == "Beit3ForImageTextRetrieval":  # separate image and text passes
            return outputs.vision_model_output, self.model_tester.num_vision_tokens
        return outputs, self.model_tester.expected_seq_len

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class), output_attentions=True)
            outputs, seq_len = self._encoder_outputs_and_seq_len(model_class, outputs)
            self.assertEqual(len(outputs.attentions), self.model_tester.num_hidden_layers)
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]), [self.model_tester.num_attention_heads, seq_len, seq_len]
            )

    def test_hidden_states_output(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class), output_hidden_states=True)
            outputs, seq_len = self._encoder_outputs_and_seq_len(model_class, outputs)
            # embeddings + one output per layer
            self.assertEqual(len(outputs.hidden_states), self.model_tester.num_hidden_layers + 1)
            self.assertListEqual(list(outputs.hidden_states[0].shape[-2:]), [seq_len, self.model_tester.hidden_size])

    @unittest.skip(
        reason="BEiT-3 has separate (multiway) weights for the image and text tokens, not shared embeddings"
    )
    def test_model_get_set_embeddings(self):
        pass


@require_torch
class Beit3ModelTest(Beit3TestMixin, unittest.TestCase):
    all_model_classes = (
        (Beit3Model, Beit3ForImageClassification, Beit3ForVisualQuestionAnswering, Beit3ForCaptioning)
        if is_torch_available()
        else ()
    )

    # captioning decodes with a trailing `[MASK]` token and without a cache, which the generic generation tests do not
    # cover: see `test_captioning_generate`
    all_generative_model_classes = ()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_interpolate_pos_encoding(self):
        config, pixel_values, input_ids, _ = self.model_tester.prepare_config_and_inputs()
        model = Beit3Model(config).to(torch_device).eval()
        size = config.image_size
        bigger = floats_tensor([pixel_values.shape[0], config.num_channels, size + 16, size + 16]).to(torch_device)
        pixel_values = pixel_values.to(torch_device)
        input_ids = input_ids.to(torch_device)

        with torch.no_grad():
            # another resolution requires the flag, which resamples the position embeddings of the patches
            with self.assertRaises(ValueError):
                model(pixel_values=bigger)
            num_patches = ((size + 16) // config.patch_size) ** 2
            image_out = model(pixel_values=bigger, interpolate_pos_encoding=True).last_hidden_state
            self.assertEqual(image_out.shape[1], num_patches + 1)
            joint_out = model(
                pixel_values=bigger, input_ids=input_ids, use_prefix_causal_mask=True, interpolate_pos_encoding=True
            ).last_hidden_state
            self.assertEqual(joint_out.shape[1], num_patches + 1 + input_ids.shape[1])
            # with the prefix-causal mask the image tokens do not see the text: they equal the image-only pass
            torch.testing.assert_close(joint_out[:, : num_patches + 1], image_out)

            # at the native resolution the interpolation is the identity
            torch.testing.assert_close(
                model(pixel_values=pixel_values, interpolate_pos_encoding=True).last_hidden_state,
                model(pixel_values=pixel_values).last_hidden_state,
            )

    def test_heads_interpolate_pos_encoding(self):
        config, pixel_values, input_ids, _ = self.model_tester.prepare_config_and_inputs()
        size = config.image_size + 16
        bigger = floats_tensor([pixel_values.shape[0], config.num_channels, size, size]).to(torch_device)
        input_ids = input_ids.to(torch_device)
        with torch.no_grad():
            logits = (
                Beit3ForImageClassification(config)
                .to(torch_device)
                .eval()(pixel_values=bigger, interpolate_pos_encoding=True)
                .logits
            )
            self.assertEqual(logits.shape, (bigger.shape[0], config.num_labels))
            logits = (
                Beit3ForVisualQuestionAnswering(config)
                .to(torch_device)
                .eval()(pixel_values=bigger, input_ids=input_ids, interpolate_pos_encoding=True)
                .logits
            )
            self.assertEqual(logits.shape, (bigger.shape[0], config.num_labels))
            # the text part of the captioning logits does not depend on the number of image tokens
            logits = (
                Beit3ForCaptioning(config)
                .to(torch_device)
                .eval()(pixel_values=bigger, input_ids=input_ids, interpolate_pos_encoding=True)
                .logits
            )
            self.assertEqual(logits.shape, (bigger.shape[0], input_ids.shape[1], config.vocab_size))

    def test_sdpa_can_dispatch_on_flash(self):
        # the captioning model always needs its prefix-causal mask, which the flash kernel cannot take
        all_model_classes = self.all_model_classes
        self.all_model_classes = tuple(cls for cls in all_model_classes if cls is not Beit3ForCaptioning)
        try:
            super().test_sdpa_can_dispatch_on_flash()
        finally:
            self.all_model_classes = all_model_classes

    def test_multiway_routing(self):
        """Image tokens only use the vision weights and text tokens only the text weights."""
        config, pixel_values, input_ids, _ = self.model_tester.prepare_config_and_inputs()
        model = Beit3Model(config).to(torch_device).eval()
        with torch.no_grad():
            image_out = model(pixel_values=pixel_values).last_hidden_state
            text_out = model(input_ids=input_ids).last_hidden_state
            # perturbing the text weights must change the text output but leave the image output untouched
            for module in model.modules():
                if hasattr(module, "text") and hasattr(module, "vision"):
                    for p in module.text.parameters():
                        p.add_(1.0)
            image_out_after = model(pixel_values=pixel_values).last_hidden_state
            text_out_after = model(input_ids=input_ids).last_hidden_state
        torch.testing.assert_close(image_out, image_out_after)
        self.assertFalse(torch.allclose(text_out, text_out_after))

    def test_padding_does_not_leak(self):
        """Text padding tokens must not influence the other tokens."""
        config, pixel_values, input_ids, _ = self.model_tester.prepare_config_and_inputs()
        model = Beit3Model(config).to(torch_device).eval()
        attention_mask = torch.ones_like(input_ids)
        attention_mask[:, -2:] = 0
        changed_ids = input_ids.clone()
        changed_ids[:, -2:] = (changed_ids[:, -2:] + 1) % config.vocab_size
        with torch.no_grad():
            a = model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            b = model(
                pixel_values=pixel_values, input_ids=changed_ids, attention_mask=attention_mask
            ).last_hidden_state
        keep = a.shape[1] - 2
        torch.testing.assert_close(a[:, :keep], b[:, :keep])

    def test_captioning_is_causal_on_text(self):
        config, pixel_values, input_ids, _ = self.model_tester.prepare_config_and_inputs()
        model = Beit3ForCaptioning(config).to(torch_device).eval()
        changed_ids = input_ids.clone()
        changed_ids[:, -1] = (changed_ids[:, -1] + 1) % config.vocab_size
        with torch.no_grad():
            a = model(input_ids=input_ids, pixel_values=pixel_values).logits
            b = model(input_ids=changed_ids, pixel_values=pixel_values).logits
        # a change of the last token only impacts the last position
        torch.testing.assert_close(a[:, :-1], b[:, :-1])
        self.assertFalse(torch.allclose(a[:, -1], b[:, -1]))
        # image tokens do not see the text tokens: the text-free image pass equals the image part of the joint pass
        with torch.no_grad():
            image_only = Beit3Model(config, use_mask_token=False).to(torch_device)
            image_only.load_state_dict(model.beit3.state_dict())
            image_only.eval()
            joint = image_only(
                input_ids=input_ids, pixel_values=pixel_values, use_prefix_causal_mask=True
            ).last_hidden_state
            image = image_only(pixel_values=pixel_values).last_hidden_state
        torch.testing.assert_close(joint[:, : image.shape[1]], image)

    def test_captioning_generate(self):
        config, pixel_values, _, _ = self.model_tester.prepare_config_and_inputs()
        model = Beit3ForCaptioning(config).to(torch_device).eval()
        input_ids = torch.full((self.model_tester.batch_size, 1), config.bos_token_id, device=torch_device)
        for kwargs in ({"do_sample": False}, {"do_sample": False, "num_beams": 2}):
            outputs = model.generate(
                input_ids=input_ids, pixel_values=pixel_values, max_new_tokens=4, min_new_tokens=4, **kwargs
            )
            self.assertEqual(outputs.shape, (self.model_tester.batch_size, 5))
        # greedy decoding picks the logits at a trailing `[MASK]` token, like the original model
        mask = torch.full_like(input_ids, config.mask_token_id)
        with torch.no_grad():
            logits = model(input_ids=torch.cat([input_ids, mask], dim=1), pixel_values=pixel_values).logits[:, -1]
        greedy = model.generate(input_ids=input_ids, pixel_values=pixel_values, max_new_tokens=1, do_sample=False)
        self.assertTrue((greedy[:, -1] == logits.argmax(-1)).all())

    def test_mask_token_requires_config(self):
        config, pixel_values, _, _ = self.model_tester.prepare_config_and_inputs()
        model = Beit3Model(config, use_mask_token=False).to(torch_device).eval()
        bool_masked_pos = torch.ones(pixel_values.shape[0], self.model_tester.mask_length, dtype=torch.bool)
        with self.assertRaises(ValueError):
            model(pixel_values=pixel_values, bool_masked_pos=bool_masked_pos.to(torch_device))


@require_torch
class Beit3ForVisualReasoningTest(Beit3TestMixin, unittest.TestCase):
    all_model_classes = (Beit3ForVisualReasoning,) if is_torch_available() else ()
    model_tester_class = Beit3VisualReasoningModelTester

    @unittest.skip(reason="The two images of each sample are stacked along the batch dimension in the hidden states")
    def test_batching_equivalence(self):
        pass

    def _encoder_outputs_and_seq_len(self, model_class, outputs):
        return outputs, self.model_tester.expected_seq_len


@require_torch
class Beit3ForImageTextRetrievalTest(Beit3TestMixin, unittest.TestCase):
    all_model_classes = (Beit3ForImageTextRetrieval,) if is_torch_available() else ()

    @parameterized.expand([True, False, None])
    def test_get_text_features_output(self, return_dict):
        # the common test reads `config.text_config`, BEiT-3 has a single flat config
        config, inputs_dict = self._text_features_prepare_config_and_inputs()
        if return_dict is not None:
            config.return_dict = return_dict
        model = Beit3ForImageTextRetrieval(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model.get_text_features(**inputs_dict)
        if return_dict in (True, None):
            batch_size, seq_len = inputs_dict["input_ids"].shape
            self.assertEqual(outputs.last_hidden_state.shape, (batch_size, seq_len, config.hidden_size))
            self.assertEqual(outputs.pooler_output.shape, (batch_size, config.hidden_size))
        else:
            self.assertIsInstance(outputs, tuple)

    def test_retrieval_embeddings_are_normalized(self):
        config, pixel_values, input_ids, attention_mask = self.model_tester.prepare_config_and_inputs()
        model = Beit3ForImageTextRetrieval(config).to(torch_device).eval()
        with torch.no_grad():
            out = model(
                pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask, return_loss=True
            )
        ones = torch.ones(self.model_tester.batch_size, device=torch_device)
        torch.testing.assert_close(out.image_embeds.norm(dim=-1), ones)
        torch.testing.assert_close(out.text_embeds.norm(dim=-1), ones)
        self.assertEqual(out.logits_per_image.shape, (self.model_tester.batch_size,) * 2)
        self.assertIsNotNone(out.loss)

    def test_retain_grad_hidden_states_attentions(self):
        # the hidden states and attentions are in `vision_model_output` / `text_model_output`
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Beit3ForImageTextRetrieval._from_config(config, attn_implementation="eager").to(torch_device)
        outputs = model(**inputs_dict, output_hidden_states=True, output_attentions=True, return_loss=True)
        tensors = [
            outputs.vision_model_output.hidden_states[0],
            outputs.vision_model_output.attentions[0],
            outputs.text_model_output.hidden_states[0],
            outputs.text_model_output.attentions[0],
        ]
        for tensor in tensors:
            tensor.retain_grad()
        outputs.loss.backward()
        for tensor in tensors:
            self.assertIsNotNone(tensor.grad)

    def test_gradient_checkpointing_gradients_match(self):
        # the retrieval model runs the (checkpointed) layers twice per forward (image and text), which the common
        # gradient checkpointing tests do not support: check the gradients explicitly instead
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        inputs = self._prepare_for_class(inputs_dict, Beit3ForImageTextRetrieval, return_labels=True)
        grads = {}
        for use_checkpointing in (False, True):
            set_seed(0)
            model = Beit3ForImageTextRetrieval(config).to(torch_device).train()
            if use_checkpointing:
                model.gradient_checkpointing_enable()
            model(**inputs).loss.backward()
            grads[use_checkpointing] = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        self.assertEqual(grads[False].keys(), grads[True].keys())
        for name in grads[False]:
            torch.testing.assert_close(grads[False][name], grads[True][name], msg=name)

    @unittest.skip(
        reason="The layers run twice per forward (image and text), see `test_gradient_checkpointing_gradients_match`"
    )
    def test_training_gradient_checkpointing(self):
        pass

    @unittest.skip(
        reason="The layers run twice per forward (image and text), see `test_gradient_checkpointing_gradients_match`"
    )
    def test_training_gradient_checkpointing_use_reentrant_false(self):
        pass

    @unittest.skip(
        reason="The layers run twice per forward (image and text), see `test_gradient_checkpointing_gradients_match`"
    )
    def test_training_gradient_checkpointing_use_reentrant_true(self):
        pass


@require_torch
class Beit3BackboneTest(unittest.TestCase, BackboneTesterMixin):
    all_model_classes = (Beit3Backbone,) if is_torch_available() else ()
    config_class = Beit3Config

    def setUp(self):
        self.model_tester = Beit3ModelTester(self)


def prepare_img():
    return Image.open("./tests/fixtures/tests_samples/COCO/000000039769.png").convert("RGB")


@require_torch
@require_vision
class Beit3ModelIntegrationTest(unittest.TestCase):
    """Reference values come from the original implementation (`microsoft/unilm/beit3`, with `torchscale`), the
    checkpoints are the original ones converted with `convert_beit3_original_to_pytorch.py`."""

    text_kwargs = {"padding": "max_length", "max_length": 64, "return_tensors": "pt"}

    @slow
    def test_inference_model(self):
        checkpoint = "omkar334/beit3-base-patch16-224"
        processor = AutoProcessor.from_pretrained(checkpoint)
        model = Beit3Model.from_pretrained(checkpoint).to(torch_device).eval()
        inputs = processor(images=prepare_img(), return_tensors="pt").to(torch_device)
        with torch.no_grad():
            outputs = model(**inputs)

        self.assertEqual(outputs.last_hidden_state.shape, (1, 197, 768))
        expected_slice = torch.tensor([[-0.9059, 1.3595, -0.2175], [-0.0952, -0.9068, 0.3536]]).to(torch_device)
        torch.testing.assert_close(outputs.last_hidden_state[0, :2, :3], expected_slice, rtol=1e-3, atol=1e-3)

    @slow
    def test_inference_image_classification(self):
        checkpoint = "omkar334/beit3-base-patch16-224-in1k"
        processor = AutoProcessor.from_pretrained(checkpoint)
        model = Beit3ForImageClassification.from_pretrained(checkpoint).to(torch_device).eval()
        inputs = processor(images=prepare_img(), return_tensors="pt").to(torch_device)
        with torch.no_grad():
            logits = model(pixel_values=inputs.pixel_values).logits

        self.assertEqual(logits.shape, (1, 1000))
        top = logits[0].topk(3)
        self.assertEqual(top.indices.tolist(), [761, 281, 285])  # remote control, tabby cat, Egyptian cat
        torch.testing.assert_close(
            top.values, torch.tensor([8.7217, 5.9649, 5.7707]).to(torch_device), rtol=1e-3, atol=1e-3
        )

    @slow
    def test_inference_image_text_retrieval(self):
        checkpoint = "omkar334/beit3-base-patch16-384-coco-retrieval"
        processor = AutoProcessor.from_pretrained(checkpoint)
        model = Beit3ForImageTextRetrieval.from_pretrained(checkpoint).to(torch_device).eval()
        texts = ["two cats lying on a pink couch", "a dog running on the beach", "a plate of food"]
        inputs = processor(images=prepare_img(), text=texts, **self.text_kwargs).to(torch_device)
        with torch.no_grad():
            outputs = model(**inputs)

        self.assertEqual(outputs.logits_per_image.shape, (1, 3))
        expected = torch.tensor([[63.0095, 29.5084, 41.7983]]).to(torch_device)
        torch.testing.assert_close(outputs.logits_per_image, expected, rtol=1e-3, atol=1e-2)

    @slow
    def test_inference_visual_question_answering(self):
        checkpoint = "omkar334/beit3-base-patch16-480-vqa"
        processor = AutoProcessor.from_pretrained(checkpoint)
        model = Beit3ForVisualQuestionAnswering.from_pretrained(checkpoint).to(torch_device).eval()
        inputs = processor(images=prepare_img(), text=["What are the cats doing?"], **self.text_kwargs).to(
            torch_device
        )
        with torch.no_grad():
            logits = model(**inputs).logits

        self.assertEqual(logits.shape, (1, 3129))
        top = logits[0].topk(3)
        self.assertEqual(top.indices.tolist(), [931, 289, 625])
        torch.testing.assert_close(
            top.values, torch.tensor([2.7140, -2.5529, -2.5593]).to(torch_device), rtol=1e-3, atol=1e-2
        )

    @slow
    def test_inference_visual_reasoning(self):
        checkpoint = "omkar334/beit3-base-patch16-224-nlvr2"
        processor = AutoProcessor.from_pretrained(checkpoint)
        model = Beit3ForVisualReasoning.from_pretrained(checkpoint).to(torch_device).eval()
        image = prepare_img()
        pixel_values = torch.stack(
            [
                processor.image_processor(image, return_tensors="pt").pixel_values,
                processor.image_processor(image.transpose(Image.FLIP_LEFT_RIGHT), return_tensors="pt").pixel_values,
            ],
            dim=1,
        ).to(torch_device)
        text = processor(text=["There are two cats."], **self.text_kwargs).to(torch_device)
        with torch.no_grad():
            logits = model(
                input_ids=text.input_ids, attention_mask=text.attention_mask, pixel_values=pixel_values
            ).logits

        self.assertEqual(logits.shape, (1, 2))
        torch.testing.assert_close(logits, torch.tensor([[6.3773, -6.3729]]).to(torch_device), rtol=1e-3, atol=1e-2)

    @slow
    def test_inference_captioning(self):
        checkpoint = "omkar334/beit3-base-patch16-480-coco-captioning"
        processor = AutoProcessor.from_pretrained(checkpoint)
        model = Beit3ForCaptioning.from_pretrained(checkpoint).to(torch_device).eval()
        pixel_values = processor(images=prepare_img(), return_tensors="pt").pixel_values.to(torch_device)
        input_ids = torch.tensor([[model.config.bos_token_id]], device=torch_device)
        generated = model.generate(input_ids=input_ids, pixel_values=pixel_values, max_new_tokens=20, do_sample=False)

        self.assertEqual(generated[0].tolist(), [0, 1273, 4912, 6672, 20, 10, 4897, 24, 10, 4704, 620, 5, 2])
        self.assertEqual(
            processor.tokenizer.decode(generated[0], skip_special_tokens=True),
            "Two cats laying on a couch with a remote control.",
        )
