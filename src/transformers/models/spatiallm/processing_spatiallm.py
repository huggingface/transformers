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
import torch
from torch.nn.utils.rnn import pad_sequence

from ...feature_extraction_utils import BatchFeature
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import TextInput
from ...utils import auto_docstring, logging
from ...utils.import_utils import requires


logger = logging.get_logger(__name__)

# Parameters of each element of the layout, in the order in which the model writes them
LAYOUT_PARAMETERS = {
    "wall": ["ax", "ay", "az", "bx", "by", "bz", "height", "thickness"],
    "door": ["position_x", "position_y", "position_z", "width", "height"],
    "window": ["position_x", "position_y", "position_z", "width", "height"],
    "bbox": ["position_x", "position_y", "position_z", "angle_z", "scale_x", "scale_y", "scale_z"],
}


@auto_docstring
@requires(backends=("torch",))
class SpatialLMProcessor(ProcessorMixin):
    text_kwargs = {"padding": True}

    def __init__(
        self,
        tokenizer,
        chat_template=None,
        point_token: str = "<|point_pad|>",
        voxel_size: float = 0.025,
        num_bins: int = 1280,
        downsampling_ratio: int = 16,
    ):
        r"""
        point_token (`str`, *optional*, defaults to `"<|point_pad|>"`):
            Placeholder of a point cloud in the text.
        voxel_size (`float`, *optional*, defaults to 0.025):
            Size of the voxels, in meters.
        num_bins (`int`, *optional*, defaults to 1280):
            Number of voxels along each axis. Points that are further away are moved to the last voxel.
        downsampling_ratio (`int`, *optional*, defaults to 16):
            Ratio between the voxel grid of the point cloud and the one of the output of the encoder.
        """
        self.point_token = point_token
        self.point_token_id = tokenizer.convert_tokens_to_ids(point_token)
        self.voxel_size = voxel_size
        self.num_bins = num_bins
        self.downsampling_ratio = downsampling_ratio
        # The original checkpoints only have the chat template of the tokenizer
        super().__init__(tokenizer, chat_template=chat_template or tokenizer.chat_template)

    @property
    def model_input_names(self):
        return super().model_input_names + ["point_values", "point_coordinates"]

    @auto_docstring
    def __call__(
        self,
        text: TextInput | list[TextInput] | None = None,
        point_clouds: np.ndarray | list[np.ndarray] | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature:
        r"""
        point_clouds (`np.ndarray` or `list[np.ndarray]`, *optional*):
            Point cloud, or list of point clouds, of shape `(num_points, 6)`. The columns are the `xyz` position in
            meters, with the `z` axis pointing up, and the `rgb` color between 0 and 255. Each of them replaces a
            `point_token`, which can only be once in each text. Points that are not finite are ignored.

        Returns:
            [`BatchFeature`]: The tokenized text, with the fields `input_ids` and `attention_mask`, and:

            - **point_values** -- Position and color of each point, of shape `(batch_size, num_points, 6)`.
            - **point_coordinates** -- Voxel of each point, of shape `(batch_size, num_points, 3)`. Padding points are
              indicated by `(-1, -1, -1)`.
        """
        if text is None and point_clouds is None:
            raise ValueError("You need to specify at least one of `text` and `point_clouds`.")

        text_inputs, point_inputs, num_point_tokens = {}, {}, []
        if point_clouds is not None and not isinstance(point_clouds, (list, tuple)):
            point_clouds = [point_clouds]
        if point_clouds:
            values, coordinates = zip(*[self._voxelize(point_cloud) for point_cloud in point_clouds])
            # The encoder outputs a hidden state per occupied voxel of its last, coarser, grid
            num_point_tokens = [len((voxels // self.downsampling_ratio).unique(dim=0)) for voxels in coordinates]
            point_inputs["point_values"] = pad_sequence(values, batch_first=True)
            point_inputs["point_coordinates"] = pad_sequence(coordinates, batch_first=True, padding_value=-1)

        if text is not None:
            text = [text] if isinstance(text, str) else list(text)
            num_placeholders = [sample.count(self.point_token) for sample in text]
            if sum(num_placeholders) != len(num_point_tokens) or max(num_placeholders) > 1:
                raise ValueError(
                    f"There must be one {self.point_token} token per point cloud, and at most one in each text. Got "
                    f"{len(num_point_tokens)} point clouds, and texts with {num_placeholders} tokens."
                )
            replacements = iter([self.point_token * num_tokens for num_tokens in num_point_tokens])
            offsets = [[] for _ in text]  # In the format of `get_text_with_replacements`
            for idx, sample in enumerate(text):
                before, token, after = sample.partition(self.point_token)
                if token:
                    start, replacement = len(before), next(replacements)
                    text[idx] = before + replacement + after
                    spans = {"span": (start, start + len(token)), "new_span": (start, start + len(replacement))}
                    offsets[idx] = [{"type": "point", **spans, "text": token, "replacement": replacement}]

            text_inputs = super().__call__(text=text, **kwargs)
            self._check_special_mm_tokens(text, text_inputs, modalities=["point"])
            if "text_replacement_offsets" in text_inputs:
                text_inputs["text_replacement_offsets"] = offsets

        return BatchFeature(
            {**text_inputs, **point_inputs},
            tensor_type=kwargs.get("return_tensors"),
            skip_tensor_conversion=self.skip_tensor_conversion,
        )

    def _voxelize(self, point_cloud: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Move the minimum corner of the point cloud to the origin, and keep a single point per voxel."""
        point_cloud = np.asarray(point_cloud, dtype=np.float64)
        if point_cloud.ndim != 2 or point_cloud.shape[1] != 6:
            raise ValueError(
                "A point cloud must have the shape `(num_points, 6)`, with the position and the color of each point. "
                f"Got {point_cloud.shape}."
            )
        point_cloud = point_cloud[np.isfinite(point_cloud).all(axis=1)]
        if len(point_cloud) == 0:
            raise ValueError("A point cloud must have at least one point with a finite position and color.")
        positions = point_cloud[:, :3] - point_cloud[:, :3].min(axis=0)
        coordinates = (positions / self.voxel_size).astype(np.int64)
        if coordinates.max() >= self.num_bins:
            logger.warning(
                f"The point cloud is larger than the {self.num_bins * self.voxel_size} meters that the model supports."
                " The points that are further away are moved to the border."
            )
            coordinates = coordinates.clip(max=self.num_bins - 1)

        # The first point of each voxel. The one of the original implementation depends on an unstable sort
        _, index = np.unique(coordinates @ [1 << 32, 1 << 16, 1], return_index=True)
        values = np.concatenate([positions, point_cloud[:, 3:] / 127.5 - 1], axis=1)
        return torch.from_numpy(values[index]).float(), torch.from_numpy(coordinates[index])

    def post_process_layout(self, text: str, origin: np.ndarray | tuple = (0.0, 0.0, 0.0)) -> list[dict]:
        """
        Convert the generated text to walls, doors, windows and boxes in meters and radians. Lines that are not valid,
        such as an incomplete last line, are skipped, as well as doors and windows whose wall was not written before
        them.

        Args:
            text (`str`):
                Generated text, after decoding.
            origin (`np.ndarray` or `tuple`, *optional*, defaults to `(0.0, 0.0, 0.0)`):
                Minimum `xyz` corner of the finite points, to get the positions in the coordinate system of the point
                cloud. By default, positions are relative to this corner.

        Returns:
            `list[dict]`: The elements of the layout. Each of them has a `type`, an `id`, and its parameters.
        """
        # For example `wall_1=Wall(0,40,80,1280,40,80,100,0)` or `door_0=Door(wall_1,40,80,120,50,100)`
        pattern = r"^((wall|door|window|bbox)_\d+)=(?i:\2)\((?:([^,()]+), *)??(\d+(?:, *\d+)*)\)"
        layout, walls = [], set()
        for element_id, element_type, name, values in re.findall(pattern, text, flags=re.MULTILINE):
            parameters, values = LAYOUT_PARAMETERS[element_type], values.split(",")
            # Only walls have no name
            if len(values) != len(parameters) or bool(name) == (element_type == "wall"):
                continue
            if element_type in ("door", "window") and name not in walls:
                continue
            element = {"type": element_type, "id": element_id}
            if element_type == "wall":
                walls.add(element_id)
            else:
                element["class" if element_type == "bbox" else "wall_id"] = name
            for parameter, value in zip(parameters, values):
                # The model divides the range of each kind of parameter, in meters or radians, in `num_bins` values
                fraction = int(value) / self.num_bins
                if parameter == "angle_z":
                    element[parameter] = fraction * 12.5664 - 6.2832
                elif parameter in ("scale_x", "scale_y", "scale_z"):
                    element[parameter] = fraction * 20.0
                elif parameter in ("width", "height", "thickness"):
                    element[parameter] = fraction * 25.6
                else:
                    element[parameter] = fraction * 32.0 + float(origin["xyz".index(parameter[-1])])
            layout.append(element)
        return layout


__all__ = ["SpatialLMProcessor"]
