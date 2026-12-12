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
from collections.abc import Sequence
from typing import Any

import torch

from ..feature_extraction_utils import BatchFeature
from .configuration_utils import DecisionConfig
from .template_utils import Question


class DecisionSpanProcessor:
    """Render requests for decision heads that encode the state and each option separately."""

    def __init__(self, processor: Any, decision_config: DecisionConfig):
        self.processor = processor
        self.decision_config = decision_config

    def render(self, request: dict[str, Any] | str) -> list[tuple[dict, list[Question]]]:
        """Render and tokenize a request so callers can inspect its parsed questions."""
        return self.decision_config.prepare_inputs(request, self.processor)

    def __call__(
        self,
        requests: dict[str, Any] | str | Sequence[dict[str, Any] | str],
        *,
        targets: Sequence[Sequence[float]] | None = None,
        **kwargs,
    ) -> BatchFeature:
        """Prepare one forward batch. Supply null-first target distributions to include training labels."""
        if isinstance(requests, (dict, str)):
            requests = [requests]

        prompts = [prompt for request in requests for prompt in self.render(request)]
        return self.prepare_batch(prompts, targets=targets, **kwargs)

    @staticmethod
    def prepare_batch(
        prompts: Sequence[tuple[dict, list[Question]]],
        *,
        targets: Sequence[Sequence[float]] | None = None,
    ) -> BatchFeature:
        """Build model inputs from rendered prompts and optional target distributions."""
        raise NotImplementedError

    @staticmethod
    def _split_decision_spans(
        prompts: Sequence[tuple[dict, list[Question]]],
        max_state_length: int | None,
        max_option_length: int | None,
        truncation: str,
    ) -> list[tuple[torch.Tensor, tuple[torch.Tensor, ...], Question]]:
        """Split marked decision prompts into state and candidate token sequences."""
        if not prompts:
            raise ValueError("Expected at least one rendered decision prompt.")
        if truncation not in {"error", "left", "right"}:
            raise ValueError("truncation must be 'error', 'left', or 'right'.")
        if any(limit is not None and limit < 1 for limit in (max_state_length, max_option_length)):
            raise ValueError("State and option length limits must be positive.")

        batch = []
        for inputs, questions in prompts:
            marks = inputs["marks"]
            if len(questions) != 1 or len(marks) != len(questions[0].options) + 1:
                raise ValueError("Expected one state span followed by one span per option for each question.")

            lengths = marks.diff(prepend=marks.new_zeros(1)).tolist()
            segments = inputs["input_ids"][0, : int(marks[-1])].split(lengths)
            trimmed = []
            for index, segment in enumerate(segments):
                limit = max_state_length if index == 0 else max_option_length
                if limit is not None and len(segment) > limit:
                    if truncation == "error":
                        raise ValueError(f"Decision span exceeds its {limit} token limit.")
                    segment = segment[-limit:] if truncation == "left" else segment[:limit]
                trimmed.append(segment)

            batch.append((trimmed[0], tuple(trimmed[1:]), questions[0]))

        return batch


__all__ = ["DecisionSpanProcessor"]
