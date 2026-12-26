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
from collections.abc import Mapping, Sequence

from ...decision import DecisionProcessor, Question
from ...decision.target_utils import _prepare_target
from ...feature_extraction_utils import BatchFeature
from ...utils import is_torch_available


if is_torch_available():
    import torch


class JevProcessor(DecisionProcessor):
    """Prepare JEV inputs from a tokenizer or multimodal processor and a decision config."""

    @staticmethod
    def prepare_batch(
        prompts: Sequence[tuple[dict, list[Question]]],
        *,
        targets: Sequence[Mapping[str, float] | Sequence[float]] | None = None,
    ) -> BatchFeature:
        """Prepare a batch of rendered prompts for the model's forward pass.

        Args:
            prompts (`Sequence[tuple[dict, list[Question]]]`):
                Tokenized prompts and their parsed questions, as returned by
                [`DecisionConfig.prepare_inputs`]. JEV takes one prompt, which can contain several questions.
            targets (`Sequence[Mapping[str, float] | Sequence[float]]`, *optional*):
                Supply option names mapped to probabilities (omitted options receive zero), or use the sequence format below.
                One probability distribution per question in prompt order. Each starts with the null probability,
                followed by the probabilities of the options in question order. JEV requires zero null probability.
                If omitted, the returned inputs contain no labels.
        """
        if len(prompts) != 1:
            raise ValueError("This decision head expects one rendered prompt per forward pass.")

        inputs, questions = prompts[0]
        marks = inputs["marks"]
        counts = [len(question.options) for question in questions]
        types = [Question.questions_types.index(question.type) for question in questions]
        model_inputs = {
            **inputs,
            "marks": marks[None],
            "num_options": marks.new_tensor([counts]),
            "question_type_ids": marks.new_tensor([types]),
        }

        if targets is not None:
            if len(targets) != len(counts):
                raise ValueError("Expected one target distribution per question.")

            labels = []
            for target, question, count in zip(targets, questions, counts):
                target = _prepare_target(target, question)
                if len(target) != count + 1:
                    raise ValueError("Expected a null probability followed by one probability per option.")
                if target[0] != 0:
                    raise ValueError("This decision head does not support null targets.")
                labels.extend(target[1:])

            model_inputs["labels"] = marks.new_tensor([labels], dtype=torch.float32)

        return BatchFeature(data=model_inputs)


__all__ = ["JevProcessor"]
