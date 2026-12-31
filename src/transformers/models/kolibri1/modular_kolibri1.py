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

from ..bienenelfe1.configuration_bienenelfe1 import Bienenelfe1Config
from ..bienenelfe1.modeling_bienenelfe1 import (
    Bienenelfe1ForCausalLM,
    Bienenelfe1Model,
    Bienenelfe1PreTrainedModel,
)


class Kolibri1Config(Bienenelfe1Config):
    model_type = "kolibri1"


class Kolibri1PreTrainedModel(Bienenelfe1PreTrainedModel):
    pass


class Kolibri1Model(Bienenelfe1Model):
    pass


class Kolibri1ForCausalLM(Bienenelfe1ForCausalLM):
    pass


__all__ = ["Kolibri1Config", "Kolibri1ForCausalLM", "Kolibri1Model", "Kolibri1PreTrainedModel"]
