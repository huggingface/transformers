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

from math import prod

import torch

from ....configuration_utils import PreTrainedConfig
from .cache_allocator import CacheAllocator
from .cache_pool import CachePool


class LinearAttentionCacheAllocator(CacheAllocator):
    """Cache allocator for a group of linear attention layers.
    Each layer has two cached states:
    - a conv state with shape [conv_kernel_size - 1, conv_dim]
    - a recurrent state with a shape dependant on the model type: [num_v_heads, k_head_dim, v_head_dim] for a gated
      delta net, [intermediate_size, state_size] for Mamba, ...

    For a 3 layer model, with 2 blocks per sector, the cache is arranged this way:

        [ L0 CONV | L0 RECURRENT | L1 CONV | L1 RECURRENT | L2 CONV | L2 RECURRENT | L0 CONV | L0 RECURRENT | ... ]
        [ ------- PAGE 0 ------- | ------- PAGE 1 ------- | ------- PAGE 2 ------- | ------- PAGE 3 ------- | ... ]
        [ ------------------------------- BLOCK 0 -------------------------------- | -------- BLOCK 1 ------- ... ]
        [ --------------------------------------------- SECTOR ---------------------------------------------- ... ]

    The states can be accessed independantly through a view in the main cache tensor.
    """

    supports_block_sharing = False
    supports_block_table = False
    layer_type = "linear_attention"

    rows_per_token = 1  # ?

    def __init__(
        self,
        index: int,
        config: PreTrainedConfig,
        cache_tensor_meta: dict[int, list[tuple[torch.Size, torch.dtype, torch.device]]],
        cache_dtype: torch.dtype,
        page_size: int,
        layer_indices: list[int],
        allow_block_sharing: bool,
    ) -> None:
        """Initializes the cache allocator for a group of linear attention layers.

        Args:
            - config: the configuration of the model, unused here but kept so all allocators share one constructor
            - cache_tensor_meta: the meta data of the cache tensors, formatted as layer_idx -> (shape, dtype, device).
              For linear attention layers, it holds the conv state, as the regular cache stores it, then the recurrent
              state, for a batch of one.
            - cache_dtype: the dtype of the cache, also used to determine the number of bytes per page
            - page_size: the number of tokens per page
            - layer_indices: the indices of the layers which cache is handled by this allocator
            - allow_block_sharing: unused, since linear attention states cannot be shared between requests
        """
        self.cache_dtype = cache_dtype

        # Infer the shapes of the states and make sure they are the same across all layers
        state_shapes = {(cache_tensor_meta[i][0][0], cache_tensor_meta[i][1][0]) for i in layer_indices}
        if len(state_shapes) != 1:
            raise RuntimeError(f"The conv and recurrent state shapes differ between layers: {state_shapes = }")
        conv_shape, recurrent_shape = state_shapes.pop()
        # Captured conv_states have shape [batch_size, conv_dim, conv_kernel_size]. For the conv_states cache, we only
        # need to keep the last (conv_kernel_size - 1) inputs, channels-last
        _, conv_dim, conv_kernel_size = conv_shape
        self.conv_state_shape = (conv_kernel_size - 1, conv_dim)
        # Captured recurrent_states have shape [batch_size, *state_shape]
        self.recurrent_state_shape = tuple(recurrent_shape[1:])

        bytes_per_page = cache_dtype.itemsize * (prod(self.conv_state_shape) + prod(self.recurrent_state_shape))
        self._before_cache_tensor_init(
            index=index,
            layer_indices=layer_indices,
            tokens_per_page=page_size,
            bytes_per_page=bytes_per_page,
            allow_block_sharing=False,
        )

    def register_cache_tensor(
        self, bytes_per_sector: int, non_trash_bytes: int, cache_tensor: torch.Tensor, pool: CachePool
    ) -> None:
        """Registers the cache tensor so the allocator can use it for updates. TODO"""
        self.bytes_per_sector = bytes_per_sector
        # Byte view of the whole tensor as one row per block, used to copy blocks when forking
        self._copy_view = cache_tensor.view(-1, self.bytes_per_block)

        # Reshape the cache. The views span the entire tensor, including the two leading trash sectors
        total_bytes = non_trash_bytes + 2 * bytes_per_sector
        cache_shape = (total_bytes // self.bytes_per_page, self.bytes_per_page // self.cache_dtype.itemsize)

        # Cast, truncate, reshape
        cache_tensor = cache_tensor.view(self.cache_dtype)
        cache_tensor = cache_tensor[:prod(cache_shape)]
        cache_tensor = cache_tensor.view(*cache_shape)

        self._after_cache_tensor_init(non_trash_bytes, bytes_per_sector, cache_tensor, pool)
        # The states are indexed by block, not by token, so change the write trash index accordingly
        self.write_trash_index = self.blocks_per_sector

        # Compute the strided views for the conv and recurrent states
        stride = self.pages_per_block  # the stride between pages for the same layer is pages_per_block
        numel_conv = prod(self.conv_state_shape)
        self._conv_state_views: dict[int, torch.Tensor] = {
            layer_idx: self.cache_tensor[i :: stride, :numel_conv].unflatten(-1, self.conv_state_shape)
            for i, layer_idx in enumerate(self.layer_indices)
        }
        self._recurrent_state_views: dict[int, torch.Tensor] = {
            layer_idx: self.cache_tensor[i :: stride, numel_conv:].unflatten(-1, self.recurrent_state_shape)
            for i, layer_idx in enumerate(self.layer_indices)
        }

    # _________________________________________________ BLOCK LEVEL __________________________________________________ #

    def needs_new_blocks(self, request_id: str, past_length: int, query_length: int) -> int:
        """Returns the number of new blocks needed to store the new tokens for a given request. It can be zero."""
        return 1 - len(self.block_table.get(request_id, []))

    def allocate_cache_to_request(self, request_id: str, past_length: int, query_length: int) -> None:
        """Allocates the single block of the request, if it does not have one yet."""
        if request_id not in self.block_table:
            self.block_table[request_id] = self.pool.get_free_blocks(self.index, 1)

    # ______________________________________________ INPUT PREPARATION _______________________________________________ #

    def get_seqlen_k(self, past_length: int, query_length: int) -> int:
        return -1

    def get_read_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        """Returns the physical indices of where to read request_id's cache. For a group of linear attention layers, we
        read the cache, perform linear attention, and write the modified states back to the cache."""
        block_table = self.block_table.get(request_id)
        if block_table is None:
            raise ValueError(f"No block table found for request {request_id}")
        return block_table[:]

    def get_write_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        """Since for a group of linear attention layer, the write indices are the same as the read indices, they are
        re-purposed as a tensor indicating if there is a previous state."""
        return [int(past_length > 0)]

    def fill_block_table(
        self, request_id: str, past_length: int, query_length: int, block_table: torch.Tensor
    ) -> None:
        """Called for every allocator when the block table is used, but linear attention layers do not read it."""

    # ________________________________________________ RUNTIME UPDATE ________________________________________________ #

    def update(
        self,
        key_states: torch.Tensor,  # shape [seqlen_q, num_kv_heads, head_dim]
        value_states: torch.Tensor,  # shape [seqlen_q, num_kv_heads, head_dim]
        layer_idx: int,
        read_index: torch.Tensor,  # shape [seqlen_q + past_length]
        write_index: torch.Tensor,  # shape [seqlen_q]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("Linear attention does not support update.")

    def get_conv_state(self, layer_idx: int, state_idx: int) -> torch.Tensor:
        if state_idx != 0:
            raise ValueError(f"State index {state_idx} is not supported for CB.")
        return self._conv_state_views[layer_idx]

    def get_recurrent_state(self, layer_idx: int, state_idx: int) -> torch.Tensor:
        """Returns the recurrent states of all the blocks of a layer, of shape [num_blocks, *recurrent_state_shape]."""
        if state_idx != 0:
            raise ValueError(f"State index {state_idx} is not supported for CB.")
        return self._recurrent_state_views[layer_idx]

    def get_cache_for_block_table(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("Linear attention does not support block table.")
