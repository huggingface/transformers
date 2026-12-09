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
from .base import HfQuantizer


class MixedHfQuantizer(HfQuantizer):
    """Track per-layer mixed-format metadata while model converters dequantize weights during loading."""

    def update_weight_conversions(self, weight_conversions, model):
        if model.config.model_type not in {"inkling2", "inkling2_text"}:
            raise ValueError(
                f"Mixed quantization with FP8 and NVFP4 experts is only supported for Inkling2 models, "
                f"got {model.config.model_type}."
            )

        from ..core_model_loading import Inkling2LoopDequantizeExperts, Interleave, WeightConverter, WeightTransform

        expert_sources = {
            r"mlp\.experts\.w13_weight",
            r"mlp\.experts\.w2_weight",
        }
        expert_source_patterns = {
            r"mlp\.experts\.w13_weight",
            r"mlp\.experts\.w13_weight_scale",
            r"mlp\.experts\.w13_weight_amax",
            r"mlp\.experts\.w13_weight_outer_scale_denominator",
            r"mlp\.experts\.w2_weight",
            r"mlp\.experts\.w2_weight_scale",
            r"mlp\.experts\.w2_weight_amax",
            r"mlp\.experts\.w2_weight_outer_scale_denominator",
        }
        source_indexes = {
            converter._original_source_patterns[0]: index
            for index, converter in enumerate(weight_conversions)
            if isinstance(converter, WeightTransform) and converter._original_source_patterns[0] in expert_sources
        }
        if len(source_indexes) != len(expert_sources):
            raise ValueError(
                f"Mixed quantization for {model.config.model_type} requires the model's expert weight converters."
            )

        first_converter = weight_conversions[min(source_indexes.values())]
        scope_prefix = first_converter.scope_prefix
        base_model_prefix = first_converter.base_model_prefix

        replacements = [
            WeightConverter(
                source_patterns=[
                    r"mlp\.experts\.w13_weight",
                    r"mlp\.experts\.w13_weight_scale",
                    r"mlp\.experts\.w13_weight_amax",
                    r"mlp\.experts\.w13_weight_outer_scale_denominator",
                ],
                target_patterns=r"mlp.experts.gate_up_proj",
                operations=[Inkling2LoopDequantizeExperts(), Interleave(dim=1)],
            ),
            WeightConverter(
                source_patterns=[
                    r"mlp\.experts\.w2_weight",
                    r"mlp\.experts\.w2_weight_scale",
                    r"mlp\.experts\.w2_weight_amax",
                    r"mlp\.experts\.w2_weight_outer_scale_denominator",
                ],
                target_patterns=r"mlp.experts.down_proj",
                operations=[Inkling2LoopDequantizeExperts()],
            ),
        ]
        for converter in replacements:
            converter.scope_prefix = scope_prefix
            converter.base_model_prefix = base_model_prefix

        updated_conversions = []
        added_replacements = False
        for converter in weight_conversions:
            original_sources = (
                set(converter._original_source_patterns) if isinstance(converter, WeightTransform) else set()
            )
            if original_sources & expert_source_patterns:
                if not added_replacements:
                    updated_conversions.extend(replacements)
                    added_replacements = True
                continue
            updated_conversions.append(converter)

        return updated_conversions

    @property
    def is_serializable(self) -> bool:
        return False

    @property
    def is_trainable(self) -> bool:
        return False
