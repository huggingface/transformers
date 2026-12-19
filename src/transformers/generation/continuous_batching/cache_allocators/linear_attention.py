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

from math import ceil, lcm, prod

import numpy as np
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

        [ L0 CONV | L0 RECURRENT | L1 CONV | L1 RECURRENT | L2 CONV | L2 RECURRENT | PAD | L0 CONV | - ... ]
        [ ------- PAGE 0 ------- | ------- PAGE 1 ------- | ------- PAGE 2 ------- |     | -- PAGE 3 - ... ]
        [ ----------------------------------- BLOCK 0 ---------------------------------- | - BLOCK 1 - ... ]
        [ ------------------------------------------- SECTOR ----------------------------------------- ... ]

    Each block ends with padding, sized so the sector stays small (see `pad_block`). The states of a layer are accessed
    through a view in the main cache tensor, which steps from block to block.
    """

    supports_block_sharing = False
    supports_block_table = False
    layer_type = "linear_attention"

    rows_per_token = 1  # unused: the states are indexed by block, not by token

    def __init__(
        self,
        index: int,
        config: PreTrainedConfig,
        cached_tensor_meta: dict[int, list[tuple[torch.Size, torch.dtype, torch.device]]],
        cache_dtype: torch.dtype,
        page_size: int,
        layer_indices: list[int],
        allow_block_sharing: bool,
    ) -> None:
        """Initializes the cache allocator for a group of linear attention layers.

        Args:
            - config: the configuration of the model, unused here but kept so all allocators share one constructor
            - cached_tensor_meta: metadata of the cached tensors, as layer_idx -> [(shape, dtype, device), ...]
              For linear attention layers, it holds the conv state, as the regular cache stores it, then the recurrent
              state, for a batch of one.
            - cache_dtype: the dtype of the cache, also used to determine the number of bytes per page
            - page_size: the number of tokens per page
            - layer_indices: the indices of the layers which cache is handled by this allocator
            - allow_block_sharing: unused, since linear attention states cannot be shared between requests
        """
        self.cache_dtype = cache_dtype

        # Infer the shapes of the states and make sure they are the same across all layers
        states_meta = set()
        for layer_idx in layer_indices:
            (conv_shape, conv_dtype, _), (recurrent_shape, recurrent_dtype, _) = cached_tensor_meta[layer_idx]
            states_meta.add((conv_shape, conv_dtype, recurrent_shape, recurrent_dtype))
        if len(states_meta) != 1:
            raise RuntimeError(f"The conv and recurrent state metadata differ between layers: {states_meta = }")
        conv_shape, conv_dtype, recurrent_shape, recurrent_dtype = states_meta.pop()
        # Captured conv_states have shape [batch_size, conv_dim, conv_kernel_size]. For the conv_states cache, we only
        # need to keep the last (conv_kernel_size - 1) inputs, channels-last
        _, conv_dim, conv_kernel_size = conv_shape
        self.conv_state_shape = (conv_kernel_size - 1, conv_dim)
        self.conv_state_dtype = conv_dtype
        # Captured recurrent_states have shape [batch_size, *state_shape]
        self.recurrent_state_shape = tuple(recurrent_shape[1:])
        self.recurrent_state_dtype = recurrent_dtype

        conv_bytes = self.conv_state_dtype.itemsize * prod(self.conv_state_shape)
        bytes_per_page = conv_bytes + self.recurrent_state_dtype.itemsize * prod(self.recurrent_state_shape)
        # Each state is viewed in its own dtype from its byte offset, which must be a multiple of that dtype's size
        if conv_bytes % self.recurrent_state_dtype.itemsize or bytes_per_page % self.conv_state_dtype.itemsize:
            # NOTE: this means conv_dim is odd: that means the model arch is very weird, but we never know...
            raise ValueError(
                f"Misaligned linear attention states: {conv_bytes = }, {bytes_per_page = }. Please report this bug."
            )

        # For a linear attention allocator, a page holds states, not tokens. We keep the page_size so the token-based
        # limits of hybrid models stay those of the attention allocators, and a fully linear model can take requests of
        # any practical length
        self._before_cache_tensor_init(
            index=index,
            layer_indices=layer_indices,
            tokens_per_page=page_size,
            bytes_per_page=bytes_per_page,
            allow_block_sharing=False,
        )

    def pad_block(self, partial_lcm: int, max_padding: float = 0.02) -> None:
        """Pads the block so the sector, which is the LCM of all block sizes, stays small. This is possible because the
        states are only read through views that step from block to block, so a block can end with unused bytes. The
        padded block is a multiple of 128 bytes, at most `max_padding` larger, and the one giving the smallest sector.
        """
        min_bytes = ceil(self.bytes_per_block / 128) * 128
        max_bytes = max(min_bytes, int(self.bytes_per_block * (1 + max_padding)))
        others = lcm(partial_lcm, 128)
        self.bytes_per_block = min(range(min_bytes, max_bytes + 1, 128), key=lambda b: lcm(others, b))

    def register_cache_tensor(
        self, bytes_per_sector: int, non_trash_bytes: int, cache_tensor: torch.Tensor, pool: CachePool
    ) -> None:
        """Registers the cache tensor so the allocator can use it for updates."""
        self.bytes_per_sector = bytes_per_sector
        # View the cache as one row per block, including the two leading trash sectors. It's also used to copy blocks
        # when forking
        cache_tensor = cache_tensor.view(-1, self.bytes_per_block)
        self._copy_view = cache_tensor
        self._after_cache_tensor_init(non_trash_bytes, bytes_per_sector, cache_tensor, pool)
        # The states are indexed by block, not by token, so change the write trash index accordingly
        self.write_trash_index = self.blocks_per_sector

        # Each layer's states are a slice of every block: its conv state, then its recurrent state. We slice the bytes
        # first, then cast them to each state's dtype and unflatten them to its shape
        conv_bytes = self.conv_state_dtype.itemsize * prod(self.conv_state_shape)
        self._conv_state_views: dict[int, torch.Tensor] = {
            layer_idx: cache_tensor[:, i * self.bytes_per_page : i * self.bytes_per_page + conv_bytes]
            .view(self.conv_state_dtype)
            .unflatten(-1, self.conv_state_shape)
            for i, layer_idx in enumerate(self.layer_indices)
        }
        self._recurrent_state_views: dict[int, torch.Tensor] = {
            layer_idx: cache_tensor[:, i * self.bytes_per_page + conv_bytes : (i + 1) * self.bytes_per_page]
            .view(self.recurrent_state_dtype)
            .unflatten(-1, self.recurrent_state_shape)
            for i, layer_idx in enumerate(self.layer_indices)
        }

        # Precompute a single view per layer for compile regions, which cannot take the two states as two tensors that
        # share memory: the bytes of the layer in every block
        self._region_byte_views: dict[int, torch.Tensor] = {
            layer_idx: cache_tensor[:, i * self.bytes_per_page : (i + 1) * self.bytes_per_page]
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
        """Returns the physical index of the block to read request_id's states from. A request with no past has no
        states yet, so it reads the read trash, which is never written to and thus all zeros."""
        if past_length == 0:
            return [self.read_trash_index]
        return self.get_write_indices(request_id, past_length, query_length)

    def get_write_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        """Returns the physical index of the block to write request_id's states to: its only block."""
        block_table = self.block_table.get(request_id)
        if block_table is None:
            raise ValueError(f"No block table found for request {request_id}")
        return block_table[:]

    def fill_block_table(self, request_id: str, past_length: int, query_length: int, block_table: np.ndarray) -> None:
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

    def get_compile_region_view(self, layer_idx: int, use_block_table: bool) -> torch.Tensor:
        """Returns the states of a layer as a single view of bytes, of shape [num_blocks, bytes_per_page]: the conv
        state is the first `conv_bytes` bytes of each row and the recurrent state is the rest."""
        if use_block_table:
            raise NotImplementedError("Linear attention does not support block table.")
        return self._region_byte_views[layer_idx]

    def get_compile_region_layout(self) -> tuple:
        """The layout holds the number of bytes of the conv state, then the dtype and the shape of the conv state and
        of the recurrent state: the bytes are only viewed as states inside the ops of the compile regions."""
        conv_bytes = self.conv_state_dtype.itemsize * prod(self.conv_state_shape)
        return (
            "states",
            conv_bytes,
            self.conv_state_dtype,
            tuple(self.conv_state_shape),
            self.recurrent_state_dtype,
            tuple(self.recurrent_state_shape),
        )
