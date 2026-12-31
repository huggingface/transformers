# Copyright 2026 KRAFTON and the HuggingFace Inc. team. All rights reserved.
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
import torch

from ...generation import LogitsProcessor


class Raon1MiniPresencePenaltyLogitsProcessor(LogitsProcessor):
    r"""
    Subtracts a penalty from the scores of the tokens that were already generated, once per token no matter how often
    it was generated. The tokens of the prompt are not penalized.

    Args:
        penalty (`float`):
            Value subtracted from the scores. Positive values encourage new tokens.
        prompt_length (`int`):
            Length of the prompt, including padding.
    """

    supports_continuous_batching = False

    def __init__(self, penalty: float, prompt_length: int):
        self.penalty = penalty
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, input_ids[:, self.prompt_length :], True)
        return torch.where(generated, scores - self.penalty, scores)
