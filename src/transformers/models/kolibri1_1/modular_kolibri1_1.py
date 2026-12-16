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

from ..bienenelfe1_1.configuration_bienenelfe1_1 import Bienenelfe1_1Config
from ..bienenelfe1_1.modeling_bienenelfe1_1 import (
    Bienenelfe1_1ForCausalLM,
    Bienenelfe1_1Model,
    Bienenelfe1_1PreTrainedModel,
)


class Kolibri1_1Config(Bienenelfe1_1Config):
    model_type = "kolibri1_1"


class Kolibri1_1PreTrainedModel(Bienenelfe1_1PreTrainedModel):
    _supports_continuous_batching = False
    pass


class Kolibri1_1Model(Bienenelfe1_1Model):
    pass


class Kolibri1_1ForCausalLM(Bienenelfe1_1ForCausalLM):
    pass


__all__ = ["Kolibri1_1Config", "Kolibri1_1ForCausalLM", "Kolibri1_1Model", "Kolibri1_1PreTrainedModel"]
