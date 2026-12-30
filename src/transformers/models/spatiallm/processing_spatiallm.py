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
from ...processing_utils import _UNMARKED, ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import TextInput
from ...utils import auto_docstring


# Range of each kind of parameter, in meters or radians, that the model divides in `num_bins` values
POSITION, LENGTH, SCALE, ANGLE = (0.0, 32.0), (0.0, 25.6), (0.0, 20.0), (-6.2832, 6.2832)

LAYOUT_PARAMETERS = {
    "wall": {**dict.fromkeys(["ax", "ay", "az", "bx", "by", "bz"], POSITION), "height": LENGTH, "thickness": LENGTH},
    "door": {**dict.fromkeys(["position_x", "position_y", "position_z"], POSITION), "width": LENGTH, "height": LENGTH},
    "bbox": {
        **dict.fromkeys(["position_x", "position_y", "position_z"], POSITION),
        "angle_z": ANGLE,
        **dict.fromkeys(["scale_x", "scale_y", "scale_z"], SCALE),
    },
}
LAYOUT_PARAMETERS["window"] = LAYOUT_PARAMETERS["door"]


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
            meters, and the `rgb` color between 0 and 255. Each of them replaces a `point_token`, which can only be
            once in each text.

        Returns:
            [`BatchFeature`]: The tokenized text, with the fields `input_ids` and `attention_mask`, and the prepared
            point clouds, with the fields `point_values` and `point_coordinates`.
        """
        if text is None and point_clouds is None:
            raise ValueError("You need to specify at least one of `text` and `point_clouds`.")

        text_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)["text_kwargs"]

        num_point_tokens, point_inputs = [], {}
        if point_clouds is not None and len(point_clouds) > 0:
            point_inputs = self.feature_extractor(point_clouds)
            for coordinates in point_inputs["point_coordinates"]:
                # The encoder outputs a hidden state per occupied voxel of its last, coarser, grid
                voxels = coordinates[coordinates[:, 0] >= 0] // self.downsampling_ratio
                num_point_tokens.append(len(voxels.unique(dim=0)))

        text_inputs = {}
        if text is not None:
            text, replacement_offsets = self._expand_point_tokens(
                [text] if isinstance(text, str) else text, num_point_tokens
            )
            text_inputs = super().__call__(text=text, **kwargs)
            self._check_special_mm_tokens(text, text_inputs, modalities=["point"])
            if "text_replacement_offsets" in text_inputs:
                text_inputs["text_replacement_offsets"] = replacement_offsets

        return BatchFeature(
            {**text_inputs, **point_inputs},
            tensor_type=text_kwargs.get("return_tensors"),
            skip_tensor_conversion=self.skip_tensor_conversion,
        )

    def _expand_point_tokens(self, text: list[str], num_point_tokens: list[int]) -> tuple[list[str], list[list[dict]]]:
        """Repeat the point token of each text, and return its positions like `get_text_with_replacements`."""
        parts = [re.split(_UNMARKED + re.escape(self.point_token), sample) for sample in text]
        num_placeholders = [len(sample) - 1 for sample in parts]
        if sum(num_placeholders) != len(num_point_tokens) or max(num_placeholders) > 1:
            raise ValueError(
                f"There must be one {self.point_token} token per point cloud, and at most one in each text. Got "
                f"{len(num_point_tokens)} point clouds, and texts with {num_placeholders} tokens."
            )

        counts, expanded_text, offsets = iter(num_point_tokens), [], []
        for before, *after in parts:
            token = self.point_token if after else ""
            replacement = token * next(counts) if after else ""
            expanded_text.append(before + replacement + "".join(after))
            span, new_span = [(len(before), len(before) + len(value)) for value in (token, replacement)]
            offset = {"type": "point", "span": span, "new_span": new_span, "text": token, "replacement": replacement}
            offsets.append([offset] if after else [])
        return expanded_text, offsets

    def post_process_layout(
        self, text: str | list[str], origins: np.ndarray | list | None = None
    ) -> list[list[dict[str, str | float]]]:
        """
        Convert the generated text to walls, doors, windows and boxes in meters and radians. Lines that are not valid,
        such as an incomplete last line, are skipped, as well as doors and windows whose wall was not written before
        them.

        Args:
            text (`str` or `list[str]`):
                Generated text, after decoding.
            origins (`np.ndarray` or `list`, *optional*):
                Minimum `xyz` corner of each point cloud, of shape `(batch_size, 3)`, to get the positions in the
                coordinate system of the point clouds. By default, positions are relative to this corner.

        Returns:
            `list[list[dict]]`: For each text, a list of elements. Each element has a `type`, an `id`, and the
            parameters of the element.
        """
        text = [text] if isinstance(text, str) else text
        origins = np.zeros((len(text), 3)) if origins is None else origins
        # For example `wall_1=Wall(0,40,80,1280,40,80,100,0)` or `door_0=Door(wall_1,40,80,120,50,100)`
        pattern = r"^((wall|door|window|bbox)_\d+)=(?:Wall\(|(?:Door|Window|Bbox)\(([^,()]+), *)(\d+(?:, *\d+)*)\)"
        layouts = []
        for sample, origin in zip(text, origins, strict=True):
            layout, walls = [], set()
            for element_id, element_type, name, values in re.findall(pattern, sample, flags=re.MULTILINE):
                parameters, values = LAYOUT_PARAMETERS[element_type], values.split(",")
                if len(values) != len(parameters) or (element_type in ("door", "window") and name not in walls):
                    continue
                element = {"type": element_type, "id": element_id}
                if element_type == "wall":
                    walls.add(element_id)
                else:
                    element["class" if element_type == "bbox" else "wall_id"] = name
                for (parameter, (low, high)), value in zip(parameters.items(), values):
                    element[parameter] = int(value) / self.feature_extractor.num_bins * (high - low) + low
                    if parameters[parameter] is POSITION:
                        element[parameter] += float(origin["xyz".index(parameter[-1])])
                layout.append(element)
            layouts.append(layout)
        return layouts


__all__ = ["SpatialLMProcessor"]
