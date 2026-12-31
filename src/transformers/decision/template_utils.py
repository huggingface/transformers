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
"""
TLDR: decision models answer a question in a single forward pass, by reading the answer at a known position of the
prompt. A request is `{"state": ..., "questions": {name: question}}`, rendered with a chat template into a prompt per
question (or one for all of them, when the template uses `questions`).

A model with a `decision_template.jinja` places two sentinel tokens:

- `<|mark|>`: where the head reads, which depends on the head:

      jev    ... [decision]:<|mark|>
             reads 1 token: the one before each mark (one per question)
      kev    ... opt A<|mark|> opt B<|mark|> opt C<|mark|> state<|mark|>
             reads 1 token before each mark, one mark after each option
      von    ... [MASK]<|mark|> [MASK]<|mark|> ... <|mark|>
             reads 1 token per option; the last mark ends the block
      clef   INSTRUCTION: <|mark|>What is the tone?<|mark|>
             OPTION 1: <|mark|>{"option_id":"calm"}<|mark|>
             OPTION 2: <|mark|>{"option_id":"pushy"}<|mark|>
             reads every token between a pair of marks, pooled (hidden states + output embeddings of the span):
             the spans sit mid-sequence, not at the end

- `<|split|>`: is added to enforce splitting the encoding and is only there for "safety", ensuring user text never parses any control / special tokens.

Both are dropped from the input ids: [`~DecisionMixin.decide`] keeps the token ids and the number of tokens before each
`<|mark|>`.

We otherwise can turn any model into a decision model with a `DECISION_PROMPT`, where the logits of the option labels (`A`, `B`, ... or `Yes`/`No`) are read after the generation prompt, e.g. for `Qwen/Qwen2.5-0.5B-Instruct`:

```
    <|im_start|>system
    You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
    <|im_start|>user
    {"message": "WIN a FREE iPhone, click here!"}

    What is the tone?
    A. calm
    B. pushy: Pressures the reader
    Answer with the letter of the option that fits best (A to B) only.<|im_end|>
    <|im_start|>assistant
```

The rest of this file handles the different input validation, escaping user text from the mark/split tokens,
and replacing placeholders with the corresponding assets (images or audio).

We support arbitrary kind of inputs, users should be able to expand it to his needs.
"""

import functools
import json
import re
import string
from dataclasses import asdict, dataclass
from typing import Any, Literal

from huggingface_hub.dataclasses import strict
from huggingface_hub.errors import StrictDataclassError

from ..audio_utils import load_audio
from ..image_utils import load_image
from ..tokenization_utils_base import AddedToken
from ..utils.chat_template_utils import _compile_jinja_template, _get_template_variables
from .configuration_utils import DecisionConfig


MARK, SPLIT = "<|mark|>", "<|split|>"
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".webm")

Content = str | dict | list


@strict
@dataclass
class NoulQuestion:
    """{"type": "noul", "instructions": "Is this message spam?", "criteria": {"true": "Unsolicited ads", "false": "A real conversation"}}"""

    type: Literal["noul"] = "noul"
    instructions: Content | None = None
    criteria: dict[Literal["true", "false"], Content | None] | None = None


@strict
@dataclass
class ChoiceQuestion:
    """{"type": "choice", "instructions": "What is the tone?", "criteria": {"calm": "A polite message", "angry": null}}"""

    criteria: dict[str, Content | None]
    type: Literal["choice"] = "choice"
    instructions: Content | None = None


@strict
@dataclass
class ScoreQuestion:
    """{"type": "score", "instructions": "How urgent is it?", "criteria": ["Can wait", "This week", "Today"]}"""

    criteria: list[Content]
    type: Literal["score"] = "score"
    instructions: Content | None = None


# Models that don't ship a decision_template.jinja default to this one, the prompt of the `v1/systemone` endpoint of
# `transformers serve`: any chat model answers with the next-token logits of the option labels
DECISION_PROMPT = """
{%- macro text(x) %}{{ "" if x is none else x if x is string else x|tojson }}{% endmacro -%}
{%- set ns = namespace(lines=[text(question.instructions)]) -%}
{%- for option in question.options -%}
    {%- set label, answer = question.labels[loop.index0], text(question.descriptions[loop.index0]) -%}
    {%- if question.type == "noul" -%}
        {%- set answer = answer or (option if question.labels != ["Yes", "No"] else "") -%}
        {%- set ns.lines = ns.lines + ([label ~ ": " ~ answer] if answer else []) -%}
    {%- else -%}
        {%- set answer = (option ~ ": " ~ answer if answer else option) if question.type == "choice" else answer -%}
        {%- set ns.lines = ns.lines + [label ~ ". " ~ answer] -%}
    {%- endif -%}
{%- endfor -%}
{{- text(state) ~ "\\n\\n" ~ ns.lines|select|join("\\n") ~ "\\n" -}}
{%- if question.type == "noul" -%}
    {{- "Answer " ~ question.labels[0] ~ " or " ~ question.labels[1] ~ " only." -}}
{%- else -%}
    {%- set kind = "letter" if question.labels == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: question.labels|length]|list else "label" -%}
    {{- "Answer with the " ~ kind ~ " of the " ~ ("option" if question.type == "choice" else "level") -}}
    {{- " that fits best (" ~ question.labels[0] ~ " to " ~ question.labels[-1] ~ ") only." -}}
{%- endif -%}
"""


@dataclass
class Question:
    """One System One question, with its options (choice keys, score levels or true/false) in template order."""

    name: str
    type: Literal["noul", "choice", "score"]
    instructions: Any
    options: list[str]
    labels: list[str]
    descriptions: list[Any]
    questions_schemes = {"noul": NoulQuestion, "choice": ChoiceQuestion, "score": ScoreQuestion}
    questions_types = tuple(questions_schemes)

    @classmethod
    def from_request(cls, name: str, question: dict[str, Any], config: DecisionConfig) -> "Question":
        kind = question.get("type") if isinstance(question, dict) else None
        if kind not in cls.questions_schemes:
            got = kind if isinstance(question, dict) else question
            raise ValueError(
                f"Question {name!r}: `type` must be one of {', '.join(cls.questions_types)}, got {got!r}."
            )

        schema = cls.questions_schemes[kind]
        try:
            question = asdict(schema(**question))
        except (TypeError, StrictDataclassError) as error:
            raise ValueError(f"Question {name!r}: {error} (a {kind} question looks like {schema.__doc__})") from error

        criteria = question["criteria"]
        if kind != "noul" and not criteria:
            raise ValueError(f"Question {name!r}: a {kind} question needs `criteria` with its options.")
        if kind == "noul":
            criteria = {option: (criteria or {}).get(option) for option in config.noul_options}
        elif kind == "score":
            criteria = {str(index): level for index, level in enumerate(criteria)}

        labels = config.labels.get(kind) or (["Yes", "No"] if kind == "noul" else list(string.ascii_uppercase))
        if len(labels) < len(criteria):
            raise ValueError(
                f"Question {name!r}: this model reads at most {len(labels)} options for a {kind} question, got "
                f"{len(criteria)} (`labels.{kind}` in its decision config)."
            )
        options, descriptions = list(criteria), list(criteria.values())
        return cls(name, kind, question.get("instructions"), options, labels[: len(options)], descriptions)

    def answer(self, probabilities: list[float]) -> dict[str, Any]:
        """The System One answer, from the probabilities of the options."""
        by_option, n_options = dict(zip(self.options, probabilities)), len(probabilities)
        if self.type == "noul":
            return {"type": "noul", "noul": by_option["true"]}

        best = max(by_option, key=by_option.get)
        if self.type == "choice":
            confidence = 1.0 if n_options == 1 else max(0.0, (by_option[best] - 1 / n_options) / (1 - 1 / n_options))
            return {"type": "choice", "choice": best, "confidence": confidence, "probabilities": by_option}

        distance = sum(probability * abs(level - int(best)) for level, probability in enumerate(probabilities))
        uniform_distance = sum(abs(level - (n_options - 1) / 2) for level in range(n_options)) / n_options
        confidence = 1.0 if n_options == 1 else max(0.0, 1 - distance / uniform_distance)
        score = sum(level * probability for level, probability in enumerate(probabilities))
        return {
            "type": "score",
            "score": score,
            "legend": dict(zip(self.options, self.descriptions)),
            "confidence": confidence,
            "probabilities": by_option,
        }


def label_token_ids(tokenizer, labels: tuple[str, ...]) -> list[int]:
    """
    The ids of the `labels` of a question, which must be distinct single known tokens. Only for models without a decision
    head (e.g. `ArthurZ/d3-nano`): the score of each option is the logit of its label token, at the last token before
    the mark. Heads (clef, jev, ...) read hidden states instead.
    """
    ids = tokenizer(list(labels), add_special_tokens=False)["input_ids"]
    label_ids = [token_ids[0] for token_ids in ids if len(token_ids) == 1 and token_ids[0] != tokenizer.unk_token_id]
    if len(set(label_ids)) != len(ids):
        raise ValueError(f"The labels {list(labels)} are not distinct single tokens for this model.")
    return label_ids


def parse_questions(questions: dict[str, Any], config: DecisionConfig) -> list[Question]:
    """
    Validates the `questions` of a System One request and puts them in template order, raising one `ValueError` that
    lists every invalid question, each with an example of a valid one.
    """
    if not isinstance(questions, dict) or not questions:
        raise ValueError(f"`questions` maps names to questions, with at least one question; got {questions!r}.")
    parsed, errors = [], []
    for name, question in questions.items():
        try:
            parsed.append(Question.from_request(name, question, config))
        except ValueError as error:
            errors.append(str(error))
    if errors:
        raise ValueError("\n".join(errors))
    return parsed


def _asset_type(asset: Any) -> Literal["image", "audio"]:
    """
    `"audio"` for a System One audio asset (`{"type": "audio", "data_base64": ...}`), a waveform (a 1-D array), a
    `data:audio/...` URI or a path or URL to an audio file; `"image"` for anything else.
    """
    if isinstance(asset, dict):
        return "audio" if asset.get("type") == "audio" else "image"
    if getattr(asset, "ndim", None) == 1:
        return "audio"
    if isinstance(asset, str) and (
        asset.startswith("data:audio/") or asset.split("?")[0].lower().endswith(AUDIO_EXTENSIONS)
    ):
        return "audio"
    return "image"


def _split_at_placeholders(text: str, assets: dict[str, Any], load) -> list[dict[str, Any]]:
    """
    This goes from the System One way of passing an image or an audio clip (a placeholder in the text, the asset in
    `assets`) to the chat template way (an image or audio block in the content), which the processor turns into image
    or audio tokens, e.g. for Qwen2.5-VL:

        "Is <img-1> a cat?", {"img-1": ...}
        -> [{"type": "text", "text": "Is "}, {"type": "image", "image": ...}, {"type": "text", "text": " a cat?"}]
        -> "Is <|vision_start|><|image_pad|>...<|image_pad|><|vision_end|> a cat?"  (one `<|image_pad|>` per patch)

    `load` gives the type of an asset and the asset itself, e.g. `("audio", <waveform>)` for a clip.
    """
    if not assets:
        return [{"type": "text", "text": text}]
    pattern = re.compile("|".join(re.escape(name) for name in sorted(assets, key=len, reverse=True)))
    content, last = [], 0
    for match in pattern.finditer(text):
        kind, asset = load(match[0])
        content += [{"type": "text", "text": text[last : match.start()]}, {"type": kind, kind: asset}]
        last = match.end()
    content.append({"type": "text", "text": text[last:]})
    return [block for block in content if block.get("text") != ""]


def _insert_assets(
    template_inputs: dict[str, Any], assets: dict[str, Any], load
) -> tuple[dict[str, Any], dict[str, list]]:
    """
    Puts the images and audio clips of a request into the inputs of a decision template (`state`, `question`), where
    an asset is a placeholder anywhere in a string, e.g. deep in the state:

        template_inputs = {"state": {"photo": "img-1"}, "question": {"instructions": "Is it like img-2?"}}
        assets = {"img-1": <red>, "img-2": <blue>}

    Returns:
        - the inputs with each such string as content blocks, so the template prints the model's image tokens there:
          {"state": {"photo": [{"type": "image", "image": <red>}]},
           "question": {"instructions": [{"type": "text", "text": "Is it like "}, {"type": "image", "image": <blue>}, ...]}}
        - the assets by type, `{"images": [<red>, <blue>], "audio": []}`, for the processor: it only collects them from
          `messages`, not from template inputs. They are in dict order, the order templates print them in (state,
          instructions, options). An audio clip is an `{"type": "audio", "audio": <waveform>}` block in the same way.
    """
    found = {"image": [], "audio": []}

    def insert(value):  # visits the values in dict order
        if isinstance(value, dict):
            return {key: insert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [insert(item) for item in value]
        if isinstance(value, str):
            parts = _split_at_placeholders(value, assets, load)
            for part in parts:
                if part["type"] in found:
                    found[part["type"]].append(part[part["type"]])
            return parts if any(part["type"] != "text" for part in parts) else value
        return value

    return insert(template_inputs), {"images": found["image"], "audio": found["audio"]}


def read_marks(inputs: dict[str, Any], sentinel_ids: list[int]) -> tuple[dict[str, Any], Any]:
    """
    Drops the sentinels from the inputs of a prompt (a batch of one): the marks are the number of tokens before each
    `<|mark|>`, or all of them for a prompt without marks (read after the generation prompt).
    """
    mark, split = sentinel_ids
    input_ids = inputs["input_ids"][0]
    keep = (input_ids != mark) & (input_ids != split)
    marks = keep.cumsum(0)[input_ids == mark]
    inputs = {
        key: value[:, keep] if getattr(value, "shape", ())[-1:] == input_ids.shape else value
        for key, value in inputs.items()
        if key != "attention_mask"
    }
    return inputs, marks if len(marks) else keep.sum(0, keepdim=True)


def prepare_inputs(
    config: DecisionConfig, request: dict[str, Any] | str, processor
) -> list[tuple[dict[str, Any], list[Question]]]:
    """
    Tokenizes a decision `request` (`{"state": ..., "questions": ..., "assets": ...}`, or its JSON) into one prompt per
    question, or a single prompt when the template reads `questions`. Returns `(inputs, questions)` per prompt: `inputs`
    has no sentinels and gives `marks`, the positions [`~DecisionMixin.decide`] reads.

    `assets` map placeholders in the strings of the request to images or audio clips: a System One asset
    (`{"type": "image" or "audio", "data_base64": ...}`), or anything [`~image_utils.load_image`] or
    [`~audio_utils.load_audio`] takes (a waveform at the sampling rate of the model, or a path or URL to an audio
    file).
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    if MARK not in tokenizer.get_vocab():  # special: they split the text they're in, and requests can't write them
        tokenizer.add_tokens([AddedToken(token, special=True, normalized=False) for token in (MARK, SPLIT)])
    sentinel_ids = tokenizer.convert_tokens_to_ids([MARK, SPLIT])

    if isinstance(request, str):  # parsed, so that `\u` escapes can't hide control tokens
        request = json.loads(request)
    if not isinstance(request, dict) or "questions" not in request or "state" not in request:
        raise ValueError('A request is {"state": ..., "questions": {name: question, ...}}, as a dict or its JSON.')
    if not config.sanitize_control_tokens:  # the template doesn't escape user text: strip sentinels from it
        assets = request.get("assets")  # images and waveforms aren't JSON, and have no sentinels
        request = {key: value for key, value in request.items() if key != "assets"}
        request = json.loads(json.dumps(request, ensure_ascii=False).replace(MARK, "").replace(SPLIT, ""))
        request["assets"] = assets
    questions, state, assets = parse_questions(request["questions"], config), request["state"], request.get("assets")
    image_processor = getattr(processor, "image_processor", None)
    audio_processor = getattr(processor, "_audio_processor", None)
    is_multimodal = image_processor is not None or audio_processor is not None
    if assets and not is_multimodal:
        raise ValueError("Images and audio need a model whose processor handles them.")

    template_input_names = _get_template_variables(config.chat_template or DECISION_PROMPT)
    chat_kwargs = {"enable_thinking": False}
    if is_multimodal and "enable_thinking" not in _get_template_variables(processor.chat_template):
        chat_kwargs = {}  # processors pass the variables their template doesn't use to the processor

    @functools.cache
    def load(name):  # a System One asset (`{"data_base64": ...}`), or anything `load_image` or `load_audio` takes
        asset = assets[name]
        kind, data = _asset_type(asset), asset["data_base64"] if isinstance(asset, dict) else asset
        if kind == "audio":
            if audio_processor is None:
                raise ValueError(f"Asset {name!r} is audio: it needs a model whose processor handles audio.")
            return kind, load_audio(data, sampling_rate=audio_processor.sampling_rate)
        if image_processor is None:
            raise ValueError(f"Asset {name!r} is an image: it needs a model whose processor handles images.")
        return kind, load_image(data)

    prompts = []
    groups = [questions] if "questions" in template_input_names else [[question] for question in questions]
    for group in groups:
        kwargs = {"add_generation_prompt": True, "sanitize_control_tokens": config.sanitize_control_tokens}
        if config.chat_template is None:  # the generic prompt, as the user message of the model's chat template
            text = _compile_jinja_template(DECISION_PROMPT).render(state=state, question=group[0])
            content = _split_at_placeholders(text, assets, load) if is_multimodal else text
        else:
            template_inputs = {"state": state, "question": asdict(group[0]), "questions": [asdict(q) for q in group]}
            template_inputs = {name: value for name, value in template_inputs.items() if name in template_input_names}
            if assets:
                template_inputs, found = _insert_assets(template_inputs, assets, load)
                kwargs["processor_kwargs"] = {key: value for key, value in found.items() if value}
            content = ""
            kwargs |= {"chat_template": config.chat_template, **template_inputs}
        conversation = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            conversation, **chat_kwargs, **kwargs, tokenize=True, return_dict=True, return_tensors="pt"
        )
        inputs, marks = read_marks(dict(inputs), sentinel_ids)
        prompts.append(({**inputs, "marks": marks}, group))
    return prompts


__all__ = [
    "DECISION_PROMPT",
    "Question",
    "label_token_ids",
    "parse_questions",
    "prepare_inputs",
    "read_marks",
]
