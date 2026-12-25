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
from collections.abc import Mapping, Sequence

from .template_utils import Question


def _prepare_target(target: Mapping[str, float] | Sequence[float], question: Question) -> Sequence[float]:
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
