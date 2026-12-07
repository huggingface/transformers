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
from collections.abc import Callable, Sequence
from typing import Any

from .configuration_utils import DecisionConfig
from .template_utils import Question


class DecisionProcessor:
    """Prepare decision requests using an existing tokenizer or processor and a model's batching hook.

    Args:
        processor ([`PreTrainedTokenizerBase`] or [`ProcessorMixin`]):
            The checkpoint tokenizer or multimodal processor used to render requests.
        decision_config (`DecisionConfig`):
            The decision template and settings for the checkpoint.
        prepare_inputs_for_decision (`Callable`):
            The model hook that converts rendered prompts and optional targets into forward inputs.
    """

    def __init__(
        self,
        processor: Any,
        decision_config: DecisionConfig,
        prepare_inputs_for_decision: Callable[..., dict[str, Any]],
    ):
        self.processor = processor
        self.decision_config = decision_config
        self._prepare_inputs_for_decision = prepare_inputs_for_decision

    def render(self, request: dict[str, Any] | str) -> list[tuple[dict, list[Question]]]:
        """Render and tokenize a request so callers can inspect its parsed questions."""
        return self.decision_config.prepare_inputs(request, self.processor)

    def prepare_batch(
        self,
        prompts: Sequence[tuple[dict, list[Question]]],
        *,
        targets: Sequence[Sequence[float]] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Build forward inputs from rendered prompts and optional targets in parsed question order."""
        return self._prepare_inputs_for_decision(prompts, targets=targets, **kwargs)

    def __call__(
        self,
        requests: dict[str, Any] | str | Sequence[dict[str, Any] | str],
        *,
        targets: Sequence[Sequence[float]] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Prepare one forward batch. Supply null-first target distributions to include training labels."""
        if isinstance(requests, (dict, str)):
            requests = [requests]

        prompts = [prompt for request in requests for prompt in self.render(request)]
        return self.prepare_batch(prompts, targets=targets, **kwargs)


__all__ = ["DecisionProcessor"]
