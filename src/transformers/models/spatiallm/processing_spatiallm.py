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
"""Processor class for SpatialLM."""

import re

import numpy as np

from ...feature_extraction_utils import BatchFeature
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import TextInput
from ...utils import auto_docstring


# Size, in meters or radians, that the `num_bins` values of the model cover for each kind of parameter
POSITION_RANGE = (0.0, 32.0)
LENGTH_RANGE = (0.0, 25.6)
SCALE_RANGE = (0.0, 20.0)
ANGLE_RANGE = (-6.2832, 6.2832)

POSITION = {"position_x": POSITION_RANGE, "position_y": POSITION_RANGE, "position_z": POSITION_RANGE}
LAYOUT_PARAMETERS = {
    "wall": {
        **dict.fromkeys(("ax", "ay", "az", "bx", "by", "bz"), POSITION_RANGE),
        "height": LENGTH_RANGE,
        "thickness": LENGTH_RANGE,
    },
    "door": {"wall_id": None, **POSITION, "width": LENGTH_RANGE, "height": LENGTH_RANGE},
    "window": {"wall_id": None, **POSITION, "width": LENGTH_RANGE, "height": LENGTH_RANGE},
    "bbox": {
        "class": None,
        **POSITION,
        "angle_z": ANGLE_RANGE,
        **dict.fromkeys(("scale_x", "scale_y", "scale_z"), SCALE_RANGE),
    },
}


@auto_docstring
class SpatialLMProcessor(ProcessorMixin):
    text_kwargs = {"padding": True}

    def __init__(
        self,
        feature_extractor,
        tokenizer,
        chat_template=None,
        point_token="<|point_pad|>",
        downsampling_ratio=16,
    ):
        r"""
        point_token (`str`, *optional*, defaults to `"<|point_pad|>"`):
            Placeholder of a point cloud in the text.
        downsampling_ratio (`int`, *optional*, defaults to 16):
            Ratio between the voxel grid of the point cloud and the one of the output of the encoder.
        """
        self.point_token = point_token
        self.point_token_id = tokenizer.convert_tokens_to_ids(point_token)
        self.downsampling_ratio = downsampling_ratio
        # The original checkpoints only have the chat template of the tokenizer
        chat_template = chat_template if chat_template is not None else tokenizer.chat_template
        super().__init__(feature_extractor, tokenizer, chat_template=chat_template)

    @auto_docstring
    def __call__(
        self,
        text: TextInput | list[TextInput] | None = None,
        point_clouds: np.ndarray | list[np.ndarray] | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature:
        r"""
        point_clouds (`np.ndarray`, `torch.Tensor`, `list[np.ndarray]` or `list[torch.Tensor]`, *optional*):
            Point cloud, or list of point clouds, of shape `(num_points, 6)`. The columns are the `xyz` position in
            meters, and the `rgb` color between 0 and 255. Each of them replaces a `point_token`, which can only be once in
            each text.

        Returns:
            [`BatchFeature`]: The tokenized text, with the fields `input_ids` and `attention_mask`, and the prepared point
            clouds, with the fields `point_values`, `point_coordinates` and `point_attention_mask`.
        """
        if text is None and point_clouds is None:
            raise ValueError("You need to specify at least one of `text` and `point_clouds`.")

        text_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)["text_kwargs"]
        return_tensors = text_kwargs.pop("return_tensors", None)
        return_offsets = text_kwargs.pop("return_text_replacement_offsets", False)
        if text_kwargs.pop("return_mm_token_type_ids", False):
            raise ValueError(
                "`return_mm_token_type_ids` is not supported, as there is no token type for point clouds."
            )

        num_point_tokens, point_inputs = [], {}
        if point_clouds is not None and len(point_clouds) > 0:
            point_inputs = self.feature_extractor(point_clouds)
            for coordinates, mask in zip(point_inputs["point_coordinates"], point_inputs["point_attention_mask"]):
                # The encoder outputs a hidden state per occupied voxel of its last, coarser, grid
                voxels = np.unique(coordinates[mask.astype(bool)] // self.downsampling_ratio, axis=0)
                num_point_tokens.append(len(voxels))

        text_inputs = {}
        if text is not None:
            text = [text] if isinstance(text, str) else list(text)
            num_placeholders = sum(sample.count(self.point_token) for sample in text)
            if num_placeholders != len(num_point_tokens):
                raise ValueError(
                    f"The text has {num_placeholders} {self.point_token} tokens, but {len(num_point_tokens)} point clouds "
                    "were passed. There must be one token per point cloud."
                )
            if any(sample.count(self.point_token) > 1 for sample in text):
                raise ValueError("Each text can only have one point cloud.")
            text, replacement_offsets = self._expand_point_tokens(text, num_point_tokens)
            text_inputs = self.tokenizer(text, **text_kwargs)
            self._check_special_mm_tokens(text, text_inputs, modalities=["point"])
            if return_offsets:
                text_inputs["text_replacement_offsets"] = replacement_offsets

        return BatchFeature(
            {**text_inputs, **point_inputs},
            tensor_type=return_tensors,
            skip_tensor_conversion=self.skip_tensor_conversion,
        )

    def _expand_point_tokens(self, text: list[str], num_point_tokens: list[int]) -> tuple[list[str], list[list[dict]]]:
        """Repeat each point token, and return where they were and are, like `get_text_with_replacements`."""
        counts = iter(num_point_tokens)
        expanded_text, batch_offsets = [], []
        for sample in text:
            offsets, gained = [], 0
            for match in re.finditer(re.escape(self.point_token), sample):
                replacement = match.group() * next(counts)
                new_start = match.start() + gained
                gained += len(replacement) - len(match.group())
                offsets.append(
                    {
                        "type": "point",
                        "span": match.span(),
                        "new_span": (new_start, new_start + len(replacement)),
                        "text": match.group(),
                        "replacement": replacement,
                    }
                )
            for offset in reversed(offsets):
                start, end = offset["span"]
                sample = sample[:start] + offset["replacement"] + sample[end:]
            expanded_text.append(sample)
            batch_offsets.append(offsets)
        return expanded_text, batch_offsets

    def post_process_layout(
        self, text: str | list[str], origins: np.ndarray | list | None = None
    ) -> list[list[dict[str, str | float]]]:
        """
        Convert the generated text to walls, doors, windows and boxes in meters and radians. Lines that are not valid,
        such as an incomplete last line, are skipped, as well as doors and windows whose wall was not written before them.

        Args:
            text (`str` or `list[str]`):
                Generated text, after decoding.
            origins (`np.ndarray` or `list`, *optional*):
                Minimum `xyz` corner of each point cloud, of shape `(batch_size, 3)`, to get the positions in the
                coordinate system of the point clouds. By default, positions are relative to this corner.

        Returns:
            `list[list[dict]]`: For each text, a list of elements. Each element has a `type`, an `id`, and the parameters
            of the element.
        """
        text = [text] if isinstance(text, str) else text
        origins = np.zeros((len(text), 3)) if origins is None else np.asarray(origins, dtype=float).reshape(-1, 3)
        if len(origins) != len(text):
            raise ValueError(f"Got {len(text)} texts but {len(origins)} origins.")

        num_bins = self.feature_extractor.num_bins
        layouts = []
        for sample, origin in zip(text, origins):
            layout, wall_ids = [], set()
            for match in re.finditer(
                r"^(wall|door|window|bbox)_(\d+)=(\w+)\(([^()\n]*)\)\s*$", sample, flags=re.MULTILINE
            ):
                element_type, element_id, class_name, values = match.groups()
                if class_name != element_type.capitalize():
                    continue
                parameters, values = LAYOUT_PARAMETERS[element_type], values.split(",")
                if len(values) != len(parameters):
                    continue

                element = {"type": element_type, "id": f"{element_type}_{element_id}"}
                for (name, value_range), value in zip(parameters.items(), values):
                    if value_range is None:
                        element[name] = value.strip()
                    elif value.strip().isdecimal() and int(value) <= num_bins:
                        low, high = value_range
                        element[name] = int(value) / num_bins * (high - low) + low
                        if value_range is POSITION_RANGE:
                            element[name] += float(origin["xyz".index(name[-1])])
                    else:
                        break
                else:
                    if element_type == "wall":
                        wall_ids.add(element["id"])
                    elif "wall_id" in element and element["wall_id"] not in wall_ids:
                        continue
                    layout.append(element)
            layouts.append(layout)
        return layouts


__all__ = ["SpatialLMProcessor"]
