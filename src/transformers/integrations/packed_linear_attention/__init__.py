# Copyright 2026 The HuggingFace Inc. team.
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

from typing import TYPE_CHECKING

from .conv1d import supports_packed_inference_conv1d
from .ssd import gated_norm_forward, supports_packed_inference_ssd_scan


if TYPE_CHECKING:
    from .gated_delta_net import supports_packed_inference_gated_delta_rule


__all__ = [
    "gated_norm_forward",
    "supports_packed_inference_conv1d",
    "supports_packed_inference_gated_delta_rule",
    "supports_packed_inference_ssd_scan",
]


def __getattr__(name: str):
    # The gated delta rule module imports `flash-linear-attention` when it loads, and that package registers its own
    # Mamba models in the Auto classes. So it is only loaded by the models that use it, not by those that only need
    # the conv1d.
    if name == "supports_packed_inference_gated_delta_rule":
        from .gated_delta_net import supports_packed_inference_gated_delta_rule

        return supports_packed_inference_gated_delta_rule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
