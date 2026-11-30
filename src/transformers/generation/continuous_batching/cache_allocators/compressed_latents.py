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

import torch

from .full_attention import FullAttentionCacheAllocator


class MLACacheAllocator(FullAttentionCacheAllocator):
    """Cache allocator for a group of MLA layers, which cache two single-head latents per token instead of regular
    keys and values: the compressed KV latent as their `"key"` row, and the rotated key as their `"value"` row. Blocks,
    pages and indices work like they do in the parent class, only the rows differ. The layers expand the latents to
    keys and values after the cache read, so the block table kernels, which read keys and values from the cache, do
    not apply.
    """

    supports_block_table = False

    def __init__(
        self,
        index: int,
        rows: dict[str, tuple[tuple[int, ...], torch.dtype]],
        page_size: int,
        layer_indices: list[int],
        allow_block_sharing: bool,
    ) -> None:
        """Initializes the cache allocator for a group of MLA layers. The arguments are the ones of the parent class,
        with the two latents as `rows`."""
        super().__init__(
            index=index,
            rows=rows,
            page_size=page_size,
            layer_indices=layer_indices,
            allow_block_sharing=allow_block_sharing,
        )
        # The latents are expanded after the cache read, which the block table kernels skip, whatever the rows
        self.supports_block_table = False
