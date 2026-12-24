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
"""Feature extractor class for SpatialLM."""

import numpy as np

from ...feature_extraction_utils import BatchFeature, FeatureExtractionMixin
from ...utils import TensorType, logging


logger = logging.get_logger(__name__)


class SpatialLMFeatureExtractor(FeatureExtractionMixin):
    r"""
    Constructs a SpatialLM feature extractor, which prepares colored point clouds for the model.

    Each point cloud is moved so that its minimum corner is at the origin, divided into voxels, and reduced to a single
    point per voxel. The point clouds must be in meters, with the `z` axis pointing up.

    Args:
        voxel_size (`float`, *optional*, defaults to 0.025):
            Size of the voxels, in meters.
        num_bins (`int`, *optional*, defaults to 1280):
            Number of voxels along each axis. Points that are further away are moved to the last voxel.
    """

    model_input_names = ["point_values", "point_coordinates", "point_attention_mask"]

    def __init__(self, voxel_size: float = 0.025, num_bins: int = 1280, **kwargs):
        super().__init__(**kwargs)
        self.voxel_size = voxel_size
        self.num_bins = num_bins

    def _extract_point_cloud(self, point_cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        point_cloud = np.asarray(point_cloud, dtype=np.float64)
        if point_cloud.ndim != 2 or point_cloud.shape[1] != 6:
            raise ValueError(
                "A point cloud must have the shape `(num_points, 6)`, with the position and the color of each point. "
                f"Got {point_cloud.shape}."
            )
        point_cloud = point_cloud[np.isfinite(point_cloud).all(axis=1)]
        if len(point_cloud) == 0:
            raise ValueError("The point cloud does not have any point with a finite position and color.")

        positions = point_cloud[:, :3] - point_cloud[:, :3].min(axis=0)
        colors = point_cloud[:, 3:] / 127.5 - 1

        coordinates = np.floor(positions / self.voxel_size).astype(np.int64)
        if coordinates.max() >= self.num_bins:
            logger.warning(
                f"The point cloud is larger than the {self.num_bins * self.voxel_size} meters that the model supports. "
                "The points that are further away are moved to the border."
            )
            coordinates = coordinates.clip(max=self.num_bins - 1)

        # Keep the first point of each voxel. The original implementation takes a point whose rank depends on an unstable
        # sort, so it is not the same one with all the versions of NumPy.
        coordinates, index = np.unique(coordinates, axis=0, return_index=True)
        values = np.concatenate([positions[index], colors[index]], axis=1).astype(np.float32)
        return values, coordinates

    def __call__(
        self,
        point_clouds: np.ndarray | list[np.ndarray],
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        """
        Prepare one or several point clouds for the model.

        Args:
            point_clouds (`np.ndarray`, `torch.Tensor`, `list[np.ndarray]` or `list[torch.Tensor]`):
                Point cloud, or list of point clouds, of shape `(num_points, 6)`. The columns are the `xyz` position in
                meters, and the `rgb` color between 0 and 255.
            return_tensors (`str` or [`~utils.TensorType`], *optional*):
                If set, will return tensors instead of numpy arrays.

        Returns:
            [`BatchFeature`]: A [`BatchFeature`] with the following fields:

            - **point_values** -- Position and color of each point, of shape `(batch_size, num_points, 6)`.
            - **point_coordinates** -- Voxel of each point, of shape `(batch_size, num_points, 3)`.
            - **point_attention_mask** -- Mask of the points that are not padding, of shape `(batch_size, num_points)`.
        """
        if not isinstance(point_clouds, (list, tuple)):
            point_clouds = [point_clouds] if point_clouds.ndim == 2 else list(point_clouds)

        if len(point_clouds) == 0:
            raise ValueError("You need to specify at least one point cloud.")
        extracted = [self._extract_point_cloud(point_cloud) for point_cloud in point_clouds]
        shape = (len(extracted), max(len(values) for values, _ in extracted))
        point_values = np.zeros((*shape, 6), dtype=np.float32)
        point_coordinates = np.zeros((*shape, 3), dtype=np.int64)
        point_attention_mask = np.zeros(shape, dtype=np.int64)
        for idx, (values, coordinates) in enumerate(extracted):
            point_values[idx, : len(values)] = values
            point_coordinates[idx, : len(values)] = coordinates
            point_attention_mask[idx, : len(values)] = 1

        data = {
            "point_values": point_values,
            "point_coordinates": point_coordinates,
            "point_attention_mask": point_attention_mask,
        }
        return BatchFeature(data, tensor_type=return_tensors)


__all__ = ["SpatialLMFeatureExtractor"]
