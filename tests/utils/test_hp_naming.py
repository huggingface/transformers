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

from transformers.utils.hp_naming import TrialShortNamer


def test_shortname_for_word_fallback_increments_on_collision():
    info = {
        "short_word": {},
        "reverse_short_word": {"a": "x", "ab": "y", "ab#": "z"},
    }
    short = TrialShortNamer.shortname_for_word(info, "ab")
    assert short == "ab#B"
    assert info["short_word"]["ab"] == "ab#B"
    assert info["reverse_short_word"]["ab#B"] == "ab"
