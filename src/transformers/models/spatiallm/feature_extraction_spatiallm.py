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
from ...utils import TensorType, is_torch_available, logging
from ...utils.import_utils import requires


if is_torch_available():
    import torch
    from torch.nn.utils.rnn import pad_sequence


logger = logging.get_logger(__name__)


@requires(backends=("torch",))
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

    model_input_names = ["point_values", "point_coordinates"]

    def __init__(self, voxel_size: float = 0.025, num_bins: int = 1280, **kwargs):
        super().__init__(**kwargs)
        self.voxel_size = voxel_size
        self.num_bins = num_bins

    def _extract_point_cloud(self, point_cloud: "np.ndarray | torch.Tensor") -> "tuple[torch.Tensor, torch.Tensor]":
        point_cloud = torch.as_tensor(point_cloud, dtype=torch.float64)
        if point_cloud.ndim != 2 or point_cloud.shape[1] != 6:
            raise ValueError(
                "A point cloud must have the shape `(num_points, 6)`, with the position and the color of each point. "
                f"Got {tuple(point_cloud.shape)}."
            )
        point_cloud = point_cloud[point_cloud.isfinite().all(-1)]
        if len(point_cloud) == 0:
            raise ValueError("The point cloud does not have any point with a finite position and color.")

        positions = point_cloud[:, :3] - point_cloud[:, :3].amin(0)
        colors = point_cloud[:, 3:] / 127.5 - 1

        coordinates = (positions / self.voxel_size).floor().long()
        if coordinates.max() >= self.num_bins:
            logger.warning(
                f"The point cloud is larger than the {self.num_bins * self.voxel_size} meters that the model supports."
                " The points that are further away are moved to the border."
            )
            coordinates = coordinates.clamp(max=self.num_bins - 1)

        # Keep the first point of each voxel. The one of the original implementation depends on an unstable sort
        x, y, z = coordinates.unbind(-1)
        voxels, order = ((x << 32) + (y << 16) + z).sort(stable=True)
        index = order[voxels.diff(prepend=voxels[:1] - 1) > 0]
        return torch.cat([positions, colors], dim=-1)[index].float(), coordinates[index]

    def __call__(
        self,
        point_clouds: "np.ndarray | torch.Tensor | list[np.ndarray] | list[torch.Tensor]",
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
                Type of the returned tensors, PyTorch by default.

        Returns:
            [`BatchFeature`]: A [`BatchFeature`] with the following fields:

            - **point_values** -- Position and color of each point, of shape `(batch_size, num_points, 6)`.
            - **point_coordinates** -- Voxel of each point, of shape `(batch_size, num_points, 3)`. Padding points are
              indicated by `(-1, -1, -1)`.
        """
        if not isinstance(point_clouds, (list, tuple)):
            point_clouds = [point_clouds] if point_clouds.ndim == 2 else list(point_clouds)

        values, coordinates = zip(*[self._extract_point_cloud(point_cloud) for point_cloud in point_clouds])
        data = {
            "point_values": pad_sequence(values, batch_first=True),
            "point_coordinates": pad_sequence(coordinates, batch_first=True, padding_value=-1),
        }
        return BatchFeature(data, tensor_type=return_tensors)


__all__ = ["SpatialLMFeatureExtractor"]
