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
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from ..feature_extraction_utils import BatchFeature
from .configuration_utils import DecisionConfig
from .template_utils import Question


class DecisionProcessor(ABC):
    """Base class for decision processors. Subclasses implement `prepare_batch` to convert rendered
    prompts and optional targets into the inputs expected by their model.

    Args:
        processor ([`PreTrainedTokenizerBase`] or [`ProcessorMixin`]):
            The checkpoint tokenizer or multimodal processor used to render requests.
        decision_config (`DecisionConfig`):
            The decision template and settings for the checkpoint.
    """

    def __init__(self, processor: Any, decision_config: DecisionConfig):
        self.processor = processor
        self.decision_config = decision_config

    def render(self, request: dict[str, Any] | str) -> list[tuple[dict, list[Question]]]:
        """Render and tokenize a request so callers can inspect its parsed questions."""
        return self.decision_config.prepare_inputs(request, self.processor)

    @staticmethod
    def prepare_target(target: Mapping[str, float] | Sequence[float], question: Question) -> Sequence[float]:
        """Order named probabilities by the rendered options and prepend zero null mass."""
        if not isinstance(target, Mapping):
            return target

        unknown = set(target) - set(question.options)
        if unknown:
            raise ValueError(f"Target for question {question.name!r} contains unknown options: {unknown}")
        probabilities = [target.get(option, 0.0) for option in question.options]
        total = sum(probabilities)
        if any(not math.isfinite(p) or p < 0 for p in probabilities) or not math.isclose(
            total, 1.0, rel_tol=0, abs_tol=1e-5
        ):
            raise ValueError("Target probabilities must be finite, nonnegative and sum to one.")
        return [0.0, *(p / total for p in probabilities)]

    @staticmethod
    @abstractmethod
    def prepare_batch(
        prompts: Sequence[tuple[dict, list[Question]]],
        *,
        targets: Sequence[Mapping[str, float] | Sequence[float]] | None = None,
    ) -> BatchFeature:
        """Build model inputs from rendered prompts and optional targets in question order."""
        raise NotImplementedError

    def __call__(
        self,
        requests: dict[str, Any] | str | Sequence[dict[str, Any] | str],
        *,
        targets: Sequence[Mapping[str, float] | Sequence[float]] | None = None,
        **kwargs,
    ) -> BatchFeature:
        """Render requests and prepare a batch.

        Supply one target per rendered question, either a mapping from option names to probabilities
        or a sequence starting with the null probability followed by probabilities in option order.
        Missing options in a mapping receive zero probability.
        """
        if isinstance(requests, (dict, str)):
            requests = [requests]

        prompts = [prompt for request in requests for prompt in self.render(request)]
        return self.prepare_batch(prompts, targets=targets, **kwargs)


__all__ = ["DecisionProcessor"]
