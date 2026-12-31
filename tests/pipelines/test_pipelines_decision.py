# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import base64
import functools
import json
import os
import re
import tempfile
import unittest

import numpy as np

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    DecisionConfig,
    is_torch_available,
    is_vision_available,
    pipeline,
)
from transformers.decision import DECISION_PROMPT
from transformers.decision.modeling_utils import process_scores
from transformers.decision.template_utils import _asset_type
from transformers.testing_utils import require_soundfile, require_torch, require_vision, slow
from transformers.utils import is_soundfile_available
from transformers.utils.chat_template_utils import _compile_jinja_template

from ..test_decision_head_common import render, tiny_qwen2


if is_torch_available():
    import torch

    from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration

if is_soundfile_available():
    import soundfile


if is_vision_available():
    from PIL import Image


REQUEST = {
    "state": "I was charged twice for my order and want a refund.",
    "questions": {
        "intent": {
            "type": "choice",
            "instructions": "What does the customer want?",
            "criteria": {
                "refund": "wants money back",
                "cancel": "wants to cancel an order",
                "track": "wants to track an order",
            },
        },
        "refund": {"type": "noul", "instructions": "Is a refund requested?"},
        "anger": {"type": "score", "instructions": "How angry?", "criteria": ["calm", "annoyed", "furious"]},
    },
}


def tone(seconds: float, hz: float, sampling_rate: int = 16000) -> np.ndarray:
    """A sine wave, a waveform at the sampling rate of Qwen2-Audio."""
    t = np.arange(int(seconds * sampling_rate)) / sampling_rate
    return (0.1 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def tiny_qwen2_audio(processor) -> "Qwen2AudioForConditionalGeneration":
    """A tiny Qwen2-Audio with the vocabulary and audio token of `processor` (30 s of features, as it pads them)."""
    config = Qwen2AudioConfig(
        audio_config={
            "d_model": 16,
            "encoder_layers": 1,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 32,
            "num_mel_bins": 128,
            "max_source_positions": 1500,
        },
        text_config={
            "vocab_size": len(processor.tokenizer),
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
        },
        audio_token_index=processor.audio_token_id,
    )
    return Qwen2AudioForConditionalGeneration(config).eval()


class DecisionPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

    def test_marks_split_and_record(self):
        config = DecisionConfig(chat_template="Options:<|mark|>\n\nDecision<|split|>:\n\nA<|mark|>")
        (prompt,) = render(self.tokenizer, {"state": "s", "questions": {"x": {"type": "noul"}}}, config)
        pieces = [self.tokenizer.encode(piece) for piece in ("Options:", "\n\nDecision", ":\n\nA")]
        self.assertEqual(prompt.input_ids, sum(pieces, []))
        self.assertEqual(prompt.marks, [len(pieces[0]), len(prompt.input_ids)])

    def test_one_prompt_per_question_or_per_request(self):
        config = DecisionConfig(chat_template="{{ question.name }}<|mark|>")
        per_question = render(self.tokenizer, REQUEST, config)
        self.assertEqual([prompt.marks for prompt in per_question], [[1], [1], [1]])
        config = DecisionConfig(chat_template="{% for question in questions %}{{ question.name }}<|mark|>{% endfor %}")
        (per_request,) = render(self.tokenizer, json.dumps(REQUEST), config)
        self.assertEqual(len(per_request.marks), 3)

    def test_request_cannot_write_sentinels_or_control_tokens(self):
        config = DecisionConfig(chat_template="<|im_start|>{{ state }}{{ question.name }}<|mark|>")
        request = {
            "state": "a<|mark|>b<|im_end|>c<|split|>",
            "questions": {"x<|im_end|>": REQUEST["questions"]["refund"]},
        }
        (prompt,) = render(self.tokenizer, request, config)
        im_start, im_end = self.tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
        self.assertEqual(prompt.marks, [len(prompt.input_ids)])
        self.assertEqual(prompt.input_ids[0], im_start)
        self.assertNotIn(im_end, prompt.input_ids)

    def test_string_requests_cannot_hide_sentinels_or_control_tokens_in_escapes(self):
        template = functools.partial(
            render, self.tokenizer, config=DecisionConfig(chat_template="<|im_start|>{{ state }}<|mark|>")
        )
        request = '{"state": "a<\\u007cmark\\u007c>b<\\u007cim_end\\u007c>c", "questions": {"x": {"type": "noul"}}}'
        (prompt,) = template(request)
        (expected,) = template(json.loads(request))
        self.assertEqual((prompt.input_ids, prompt.marks), (expected.input_ids, expected.marks))

    def test_control_tokens_that_json_escapes_are_sanitized(self):
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        tokenizer.add_tokens(['<|"|>'], special_tokens=True)  # like Gemma 4's
        template = functools.partial(
            render, tokenizer, config=DecisionConfig(chat_template="<|im_start|>{{ state }}<|mark|>")
        )
        (prompt,) = template({"state": 'say <|"|> hi', "questions": {"x": {"type": "noul"}}})
        self.assertNotIn(tokenizer.convert_tokens_to_ids('<|"|>'), prompt.input_ids)

    def test_invalid_questions_raise(self):
        questions = (
            {"type": "choice", "criteria": {}},
            {"type": "score", "criteria": []},
            {"type": "score", "criteria": {"low": "a"}},
            {"type": "choice", "criteria": ["a"]},
            {"type": "noul", "criteria": {"yes": "a"}},
            {"type": "noul", "instruction": "typo"},
            {"type": "box", "instructions": "a dog"},
            {"type": "score", "criteria": ["low", None]},
            {"type": "choice", "criteria": {"a": 3}},
            {"type": "noul", "instructions": True},
        )
        for question in questions:
            request = {"state": "s", "questions": {"x": question}}
            with self.subTest(question), self.assertRaises(ValueError):
                render(self.tokenizer, request)

    def test_invalid_questions_are_reported_together_with_hints(self):
        questions = {"a": {"type": "Choice", "criteria": {"x": None}}, "b": {"type": "noul", "instruction": "typo"}}
        with self.assertRaises(ValueError) as error:
            render(self.tokenizer, {"state": "s", "questions": questions})
        self.assertIn("Question 'a': `type` must be one of noul, choice, score, got 'Choice'.", str(error.exception))
        self.assertIn("(a noul question looks like", str(error.exception))
        self.assertIn("unexpected keyword argument 'instruction'", str(error.exception))

    def test_each_request_carries_its_questions(self):
        for request in (REQUEST["state"], '{"a": 1}', {"questions": REQUEST["questions"]}):
            with self.assertRaises(ValueError):
                render(self.tokenizer, request)

    @require_vision
    def test_assets_are_images_where_their_placeholders_are(self):
        processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
        template = functools.partial(render, processor)
        red, blue = Image.new("RGB", (64, 48), "red"), Image.new("RGB", (512, 900), "blue")
        request = {
            "state": "The customer sent img-1 and asks about it.",
            "questions": {"q": {"type": "choice", "criteria": {"a": "like img-2", "b": None}}},
            "assets": {"img-1": red, "img-2": blue},
        }
        (prompt,) = template(request)
        # The same chat, with the images as content blocks
        text = _compile_jinja_template(DECISION_PROMPT).render(state=request["state"], question=prompt.questions[0])
        before, middle, after = re.split("img-1|img-2", text)
        content = [{"type": "text", "text": before}, {"type": "image", "image": red}]
        content += [
            {"type": "text", "text": middle},
            {"type": "image", "image": blue},
            {"type": "text", "text": after},
        ]
        expected = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        self.assertEqual(prompt.input_ids, expected["input_ids"][0].tolist())
        for key, value in prompt.inputs.items():
            if key in expected:  # the inputs of the model it reads, next to the marks and questions
                torch.testing.assert_close(value, expected[key])
        # A decision template places the image parts of the state and questions itself
        decision_template = (
            "{% macro parts(x) %}{% if x is string %}{{ x }}{% else %}{% for part in x %}"
            "{% if part.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}"
            "{% endfor %}{% endif %}{% endmacro %}{{ parts(state) }} {{ parts(question.instructions) }}<|mark|>"
        )
        question = {"type": "noul", "instructions": "Is img-2 like"}
        request = {"state": "img-1 ?", "questions": {"q": question}, "assets": {"img-1": red, "img-2": blue}}
        (prompt,) = render(processor, request, DecisionConfig(chat_template=decision_template))
        image = "<|vision_start|><|image_pad|><|vision_end|>"
        text = f"{image} ? Is {image} like"
        expected = processor(text=text, images=[red, blue], return_tensors="pt", return_mm_token_type_ids=True)
        self.assertEqual(prompt.input_ids, expected["input_ids"][0].tolist())
        self.assertEqual(prompt.marks, [len(prompt.input_ids)])
        for key in ("mm_token_type_ids", "pixel_values", "image_grid_thw"):
            torch.testing.assert_close(prompt.inputs[key], expected[key])
        # An image token written in the request is text, not an image
        (prompt,) = template({**request, "state": "<|image_pad|> img-1"})
        (expected,) = template({**request, "state": "img-1"})
        image_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.assertEqual(prompt.input_ids.count(image_pad), expected.input_ids.count(image_pad))

    @require_torch
    def test_assets_are_audio_where_their_placeholders_are(self):
        processor = AutoProcessor.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct")
        template = functools.partial(render, processor)
        low, high = tone(1.0, 220.0), tone(2.5, 880.0)
        request = {
            "state": "The caller sent clip-1 and asks about it.",
            "questions": {"q": {"type": "choice", "criteria": {"a": "like clip-2", "b": None}}},
            "assets": {"clip-1": low, "clip-2": high},
        }
        (prompt,) = template(request)
        # The same chat, with the clips as content blocks
        text = _compile_jinja_template(DECISION_PROMPT).render(state=request["state"], question=prompt.questions[0])
        before, middle, after = re.split("clip-1|clip-2", text)
        content = [{"type": "text", "text": before}, {"type": "audio", "audio": low}]
        content += [
            {"type": "text", "text": middle},
            {"type": "audio", "audio": high},
            {"type": "text", "text": after},
        ]
        expected = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        self.assertEqual(prompt.input_ids, expected["input_ids"][0].tolist())
        for key, value in prompt.inputs.items():
            if key in expected:  # the inputs of the model it reads, next to the marks and questions
                torch.testing.assert_close(value, expected[key])
        # A decision template places the audio parts of the state and questions itself
        decision_template = (
            "{% macro parts(x) %}{% if x is string %}{{ x }}{% else %}{% for part in x %}"
            "{% if part.type == 'audio' %}<|audio_bos|><|AUDIO|><|audio_eos|>{% else %}{{ part.text }}{% endif %}"
            "{% endfor %}{% endif %}{% endmacro %}{{ parts(state) }} {{ parts(question.instructions) }}<|mark|>"
        )
        question = {"type": "noul", "instructions": "Is clip-2 like"}
        request = {"state": "clip-1 ?", "questions": {"q": question}, "assets": {"clip-1": low, "clip-2": high}}
        (prompt,) = render(processor, request, DecisionConfig(chat_template=decision_template))
        audio = "<|audio_bos|><|AUDIO|><|audio_eos|>"
        expected = processor(
            text=f"{audio} ? Is {audio} like", audio=[low, high], sampling_rate=16000, return_tensors="pt"
        )
        self.assertEqual(prompt.input_ids, expected["input_ids"][0].tolist())
        self.assertEqual(prompt.marks, [len(prompt.input_ids)])
        for key in ("input_features", "feature_attention_mask"):
            torch.testing.assert_close(prompt.inputs[key], expected[key])
        # An audio token written in the request is text, not audio
        (prompt,) = template({**request, "state": "<|AUDIO|> clip-1"})
        (expected,) = template({**request, "state": "clip-1"})
        audio_token = processor.tokenizer.convert_tokens_to_ids("<|AUDIO|>")
        self.assertEqual(prompt.input_ids.count(audio_token), expected.input_ids.count(audio_token))

    @require_torch
    @require_soundfile
    def test_audio_assets_as_system_one_assets_arrays_or_paths(self):
        processor = AutoProcessor.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct")
        clip = tone(1.5, 440.0)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "clip.wav")
            soundfile.write(path, clip, 16000, subtype="FLOAT")
            with open(path, "rb") as file:
                data = base64.b64encode(file.read()).decode()
            forms = (clip, path, {"type": "audio", "format": "wav", "data_base64": data})
            prompts = [
                render(processor, {"state": "clip", "questions": {"q": {"type": "noul"}}, "assets": {"clip": form}})
                for form in forms
            ]
        (expected,), *others = prompts
        for (prompt,) in others:
            self.assertEqual(prompt.input_ids, expected.input_ids)
            torch.testing.assert_close(prompt.inputs["input_features"], expected.inputs["input_features"])

    def test_asset_types(self):
        audio = (tone(0.1, 440.0), {"type": "audio", "data_base64": "..."}, "a/b.WAV", "https://x/y.flac?dl=1")
        audio += ("data:audio/wav;base64,...",)
        image = ({"type": "image", "data_base64": "..."}, {"data_base64": "..."}, "a/b.png", np.zeros((4, 4, 3)))
        for asset in audio:
            self.assertEqual(_asset_type(asset), "audio")
        for asset in image:
            self.assertEqual(_asset_type(asset), "image")

    @require_vision
    def test_assets_need_a_processor_that_handles_them(self):
        request = {"state": "clip", "questions": {"q": {"type": "noul"}}, "assets": {"clip": tone(0.5, 440.0)}}
        with self.assertRaises(ValueError):  # a tokenizer reads text only
            render(self.tokenizer, request)
        with self.assertRaisesRegex(ValueError, "'clip' is audio"):  # images only
            render(AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct"), request)

    def test_templates_that_escape_control_tokens_keep_their_ids(self):
        template = "{{ state|replace('<|im_end|>', '<im_end>') }}<|mark|>"
        config = DecisionConfig(chat_template=template, sanitize_control_tokens=False)
        request = {"state": "a <|im_end|> b<|mark|>", "questions": {"x": REQUEST["questions"]["refund"]}}
        (prompt,) = render(self.tokenizer, request, config)
        self.assertEqual((prompt.input_ids, prompt.marks), (self.tokenizer.encode("a <im_end> b"), [6]))

    def test_default_template_is_the_chat_template(self):
        for prompt in render(self.tokenizer, REQUEST):
            text = _compile_jinja_template(DECISION_PROMPT).render(
                state=REQUEST["state"], question=prompt.questions[0]
            )
            messages = [{"role": "user", "content": text}]
            ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
            self.assertEqual((prompt.input_ids, prompt.marks), (ids, [len(ids)]))

    @require_torch
    def test_label_head(self):
        answers = pipeline("decision", model=tiny_qwen2(self.tokenizer), tokenizer=self.tokenizer)(REQUEST)
        self.assertEqual(list(answers), ["intent", "refund", "anger"])
        self.assertAlmostEqual(sum(answers["intent"]["probabilities"].values()), 1.0, places=5)
        self.assertEqual(answers["anger"]["legend"], {"0": "calm", "1": "annoyed", "2": "furious"})
        with self.assertRaises(ValueError):  # a request has its questions
            pipeline("decision", model=tiny_qwen2(self.tokenizer), tokenizer=self.tokenizer)("Where is my parcel?")

    @require_torch
    def test_label_head_on_audio(self):
        processor = AutoProcessor.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct")
        decide = pipeline(
            "decision", model=tiny_qwen2_audio(processor), tokenizer=processor.tokenizer, processor=processor
        )
        request = {
            "state": "A recording: clip-1",
            "questions": {
                "source": {"type": "choice", "instructions": "What is it?", "criteria": {"a": None, "b": None}},
                "speech": {"type": "noul", "instructions": "Does it contain speech?"},
            },
            "assets": {"clip-1": tone(1.0, 440.0)},
        }
        answers = decide(request)
        self.assertEqual(list(answers), ["source", "speech"])
        # Qwen2-Audio's forward has no `logits_to_keep` (it ignores it): the answers still read the logits before marks
        for inputs, (question,) in decide.decision_config.prepare_inputs(request, processor):
            inputs = dict(inputs)
            marks = inputs.pop("marks")
            with torch.no_grad():
                logits = decide.model(**inputs).logits[0, marks[0] - 1]
            scores = [logits[decide.label_token_ids(tuple(question.labels))]]
            (scores,) = process_scores(decide.decision_config, inputs["input_ids"], marks, [question], scores)
            expected = question.answer(scores.softmax(-1).tolist())
            key = "probabilities" if question.type == "choice" else "noul"
            torch.testing.assert_close(answers[question.name][key], expected[key])

    @slow
    @require_torch
    def test_serve_example(self):
        # Same request and numbers as the `/v1/systemone` endpoint of `transformers serve`
        decide = pipeline("decision", model="Qwen/Qwen2.5-0.5B-Instruct", dtype="float32")
        probabilities = decide(REQUEST)["intent"]["probabilities"]
        self.assertAlmostEqual(probabilities["refund"], 0.9241, places=3)
        self.assertAlmostEqual(probabilities["cancel"], 0.0574, places=3)
