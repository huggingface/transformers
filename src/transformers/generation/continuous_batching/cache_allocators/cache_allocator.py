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

import hashlib
from abc import ABC, abstractmethod
from array import array

import numpy as np
import torch

from ..utils import exact_div
from .cache_pool import CachePool


def compute_block_hash(parent_hash: int | None, tokens: list[int]) -> int:
    """Computes the hash of a block, from its parent's and the tokens it stores."""
    h = hashlib.blake2b(digest_size=8)  # Used instead of "hash" because "hash" is salted per-process (would break TP)
    if parent_hash is not None:
        h.update(parent_hash.to_bytes(8, "little", signed=False))
    h.update(array("i", tokens).tobytes())
    return int.from_bytes(h.digest(), "little", signed=False)


class BlockLedger:
    """The ledger used by each CacheAllocator to track the state of its blocks. It tracks:
        - how many requests reference each shared block
        - the content hash of each fully-written block
        - the unreferenced blocks kept cached for de-duplication
    A block absent from every structure is either free in the pool or owned by a request.
    """

    def __init__(self) -> None:
        # Reference counts of shared blocks: a block has an entry only when it is referenced by 2+ requests
        self.shared_ref_counts: dict[int, int] = {}
        # Hash tables of the fully-written blocks, used for de-duplication
        self.hash_to_block: dict[int, int] = {}
        self.block_to_hash: dict[int, int] = {}
        # Blocks referenced by no request but kept for their reusable content (dict used as an ordered set)
        self.cached_blocks: dict[int, None] = {}

    def reset(self) -> None:
        """Forgets all reference counts, hashes and cached blocks."""
        self.shared_ref_counts.clear()
        self.hash_to_block.clear()
        self.block_to_hash.clear()
        self.cached_blocks.clear()

    def acquire(self, block_id: int) -> None:
        """Adds a reference to a block, claiming it from the cached blocks if it was unreferenced."""
        if block_id in self.cached_blocks:
            self.cached_blocks.pop(block_id)
            # no need to add to the ref count, it used to be 0, now it is 1 (implicit)
        else:
            self.shared_ref_counts[block_id] = self.shared_ref_counts.get(block_id, 1) + 1

    def release(self, block_id: int, no_cache: bool = False) -> bool:
        """Removes a reference from a block and returns True when it can go back to the pool, ie. when it is not
        referenced and not complete (no hash). Unreferenced hashed blocks are kept cached to instead.
        If the `no_cache` flag is passed, the block is never cached, even if it is complete."""
        new_ref_count = self.shared_ref_counts.pop(block_id, 1) - 1
        # Only keep track of the ref count if it is > 1: a ref count of 1 is implicit
        if new_ref_count > 1:
            self.shared_ref_counts[block_id] = new_ref_count
        # If the block is still referenced, it cannot go back to the free block pool
        if new_ref_count > 0:
            return False
        # If the block is not referenced anymore, it is kept as a cached block only if it's complete (ie. has a hash)
        # and the `no_cache` flag was not passed
        if block_id in self.block_to_hash:
            # A hashed block going back to the pool must lose its hash, or a later match would alias a block that's gone
            if no_cache:
                block_hash = self.block_to_hash.pop(block_id)
                self.hash_to_block.pop(block_hash)
            else:
                self.cached_blocks[block_id] = None
                return False
        return True

    def register_new_hash(self, block_id: int, block_hash: int) -> int | None:
        """Registers the content hash of a complete block while guarding against duplication: if a block with the same
        hash already exists, then no registration is performed, and we return the id of the existing block. Otherwise,
        the new block is registered and we return None."""
        identical_block = self.hash_to_block.get(block_hash)
        if identical_block is None:
            self.hash_to_block[block_hash] = block_id
            self.block_to_hash[block_id] = block_hash
            return None
        return identical_block

    def evict_cached_blocks(self) -> list[int]:
        """Evicts all the cached blocks: their hashes are forgotten and they are returned, so the caller can give
        them back to the pool."""
        evicted_blocks = list(self.cached_blocks)
        self.cached_blocks.clear()
        for block_id in evicted_blocks:
            block_hash = self.block_to_hash.pop(block_id)
            self.hash_to_block.pop(block_hash)
        return evicted_blocks


class CacheAllocator(ABC):
    """Base class for cache allocators.

    A cache allocator receives cache sectors from the PagedAttentionCache and allocates them to the requests that need
    them. A single cache allocator takes care of all layers with a given attention type (e.g. full attention, sliding
    attention, MLA, ...). The cache allocators partition the memory using the following hierarchy:

    PAGE:
        A page is a unit of the cache dedicated to one layer. It stores "page_size" tokens for one layer. For example,
        for a full attention layer, the page holds the cache of "page_size" tokens for both keys and values. A page
        looks like this:

            [  TOKEN 0  |  TOKEN 1  |  TOKEN 2  |  ...  |  TOKEN PAGE_SIZE  ]

        The stride between two tokens depends on the attention type, and is called "block_physical_stride".

    BLOCK:
        A block is a unit of cache dedicated to one request. For a given attention type, if the model has X layers with
        that attention type, the block will have X pages. Because of cache sharing, a block can be referenced by
        multiple requests sharing the same cache. A block looks like this:

            [  PAGE 0  |  PAGE 1  |  PAGE 2  |  ...  |  PAGE "num_layers_with_attn_type"  ]


    SECTOR:
        A sector is a unit of cache dedicated to one attention type. Free sectors don't have a set number of blocks
        inside them, but depending on the attention type it gets assigned to, the sector will be partionned into
        "N = sector_size / block_size[attn_type]" blocks. A sector looks like this:

        [  BLOCK 0  |  BLOCK 1  |  BLOCK 2  |  ...  |  BLOCK N  ]
    """

    # These attributes depend on the attention type
    supports_block_sharing: bool
    supports_block_table: bool
    rows_per_token: int
    layer_type: str
    # These attributes are only known once the cache tensor is registered
    blocks_per_sector: int
    num_pages: int
    num_blocks: int
    _copy_view: torch.Tensor  # cache tensor viewed as [num_blocks, bytes_per_block] for copying

    # ________________________________________________ INITIALIZATION ________________________________________________ #

    def _before_cache_tensor_init(
        self,
        index: int,
        layer_indices: list[int],
        tokens_per_page: int,
        bytes_per_page: int,
        allow_block_sharing: bool,
    ) -> None:
        """Initializes the cache allocator before the cache tensor is registered. Since cache allocators can differ
        quite a bit, there is no base __init__ method, but this still needs to be called from the subclasses."""
        # Model-related attributes
        self.index = index
        self.layer_indices = layer_indices
        self.pages_per_block = len(layer_indices)
        # Cache dimensions attributes
        self.tokens_per_page = tokens_per_page
        self.tokens_per_block = tokens_per_page * self.pages_per_block
        self.block_physical_stride = self.rows_per_token * self.tokens_per_block
        self.bytes_per_page = bytes_per_page
        self.bytes_per_block = bytes_per_page * self.pages_per_block
        # Bookkeeping attributes
        self.block_table: dict[str, list[int]] = {}
        # Ledger of the logical block states: reference counts, content hashes and cached blocks
        self.use_block_sharing = allow_block_sharing and self.supports_block_sharing
        self.ledger = BlockLedger()

    @abstractmethod
    def register_cache_tensor(
        self, bytes_per_sector: int, non_trash_bytes: int, cache_tensor: torch.Tensor, pool: CachePool
    ) -> None:
        """Registers the cache tensor so the allocator can use it for updates."""

    def _after_cache_tensor_init(
        self, non_trash_bytes: int, bytes_per_sector: int, cache_tensor: torch.Tensor, pool: CachePool
    ) -> None:
        """Initializes the cache allocator after the cache tensor is registered. It consitutes the second part of the
        initialization. Afterwards, the cache allocator is ready to be used."""
        # Cache dimensions attributes
        self.num_blocks = exact_div(non_trash_bytes, self.bytes_per_block)
        self.num_pages = self.num_blocks * self.pages_per_block
        self.blocks_per_sector = exact_div(bytes_per_sector, self.bytes_per_block)
        # Cache is a static tensor with shape [num_pages * tokens_per_page, ...]
        self.cache_tensor = cache_tensor
        torch._dynamo.mark_static_address(self.cache_tensor)
        # Cache pool to keep track of the free blocks
        self.pool = pool
        self.pool.set_blocks_per_sector(self.index, self.blocks_per_sector)
        # The first two sectors of the tensor are the trash sectors, and no allocator ever allocates from them.
        # Sector 0 holds the read trash, from which padding tokens read their (zeroed, never written) cache, and the
        # sentinel index, marking where to insert the new key or value states for sliding window attention groups.
        # Sector 1 holds the write trash, where padding tokens can safely write their cache (it is never read from).
        self.read_trash_index = 0
        self.sentinel_index = 1
        self.write_trash_index = self.block_physical_stride * self.blocks_per_sector

    # _________________________________________________ SECTOR LEVEL _________________________________________________ #

    def needs_new_sectors(self, request_id: str, past_length: int, query_length: int) -> int:
        """Returns the number of new sectors needed to store the new tokens for a given request. It can be zero."""
        num_blocks_needed = self.needs_new_blocks(request_id, past_length, query_length)
        num_free_blocks = self.pool.count_free_blocks(self.index)
        fresh_blocks_needed = num_blocks_needed - num_free_blocks
        if fresh_blocks_needed <= 0:
            return 0
        # Round up: a partially needed sector is still a whole sector
        return (fresh_blocks_needed + self.blocks_per_sector - 1) // self.blocks_per_sector

    # _________________________________________________ BLOCK LEVEL __________________________________________________ #

    @abstractmethod
    def needs_new_blocks(self, request_id: str, past_length: int, query_length: int) -> int:
        """Returns the number of new blocks needed to store the new tokens for a given request. It can be zero."""

    @abstractmethod
    def allocate_cache_to_request(self, request_id: str, past_length: int, query_length: int) -> None:
        """Allocates the cache to the request."""

    def free_blocks(self, request_id: str, no_cache: bool = False) -> None:
        """Discards the block table of a request and tries to free as many blocks as possible. Some blocks may not be
        freed because they are owned by other requests or because they are complete: then, they are cached but may be
        released anytime. If the `no_cache` flag is passed, the blocks are never cached, even if they are complete."""
        blocks_ids = self.block_table.pop(request_id, [])
        freed_blocks = [block_id for block_id in blocks_ids if self.ledger.release(block_id, no_cache)]
        self.pool.free_blocks(self.index, freed_blocks)

    def count_shareable_blocks(self, source_request_id: str, past_length: int) -> int:
        """Counts the number of the source request's blocks a fork can share instead of copying."""
        if not self.use_block_sharing:
            return 0
        return min(past_length // self.tokens_per_page, len(self.block_table[source_request_id]))

    def count_non_shareable_blocks(self, source_request_id: str, past_length: int) -> int:
        """Counts the number of fresh blocks a fork of the source request would need, i.e. its non-shareable blocks."""
        num_blocks = len(self.block_table[source_request_id])
        return num_blocks - self.count_shareable_blocks(source_request_id, past_length)

    def fork_blocks(
        self, source_request_id: str, dest_request_id: str, past_length: int
    ) -> tuple[list[int], list[int]]:
        """Builds the block table of a fork of the source request: fully-written blocks are shared (their reference
        count increases) if allowed, and others are backed by fresh blocks. Returns the (source, destination) block
        id pairs which content the caller must copy."""
        source_table = self.block_table[source_request_id]
        num_shared = self.count_shareable_blocks(source_request_id, past_length)
        # It's always the first num_shared blocks that are shareable, so the rest we have to copy
        shared_blocks, blocks_to_copy = source_table[:num_shared], source_table[num_shared:]
        for block_id in shared_blocks:
            self.ledger.acquire(block_id)
        fresh_blocks = self.pool.get_free_blocks(self.index, len(blocks_to_copy))
        self.block_table[dest_request_id] = shared_blocks + fresh_blocks
        return blocks_to_copy, fresh_blocks

    def match_prefix_blocks(self, prompt_ids: list[int], hash_root: int) -> list[int]:
        """Matches the longest prefix of the prompt against the ledger's hashed blocks, block by block, starting from
        (hash_root). Returns the list of matched blocks."""
        matched_blocks = []
        current_hash = hash_root
        for b in range((len(prompt_ids) - 1) // self.tokens_per_page):
            tokens = prompt_ids[b * self.tokens_per_page : (b + 1) * self.tokens_per_page]
            current_hash = compute_block_hash(current_hash, tokens)
            block_id = self.ledger.hash_to_block.get(current_hash)
            if block_id is None:
                break
            matched_blocks.append(block_id)
        return matched_blocks

    def acquire_prefix_blocks(self, request_id: str, prefix_len: int, block_ids: list[int]) -> None:
        """For a given request id, construct a new block table using the given block_ids on a certain length."""
        kept_blocks = prefix_len // self.tokens_per_page
        shared_blocks = block_ids[:kept_blocks]
        self.block_table[request_id] = shared_blocks
        for block_id in shared_blocks:
            self.ledger.acquire(block_id)

    def mark_complete_blocks(self, request_id: str, token_ids: list[int], new_new_blocks: int, hash_root: int) -> None:
        """Registers the content hashes of the request's blocks completed by the last forward pass, walking the block
        table from the start so each hash chains to its parent's, starting from (hash_root). A block whose content
        duplicates an already-hashed block is de-duplicated on the spot: the request adopts the existing block and
        releases its duplicate."""
        block_table = self.block_table[request_id]
        parent_hash = hash_root
        for i, block_id in enumerate(block_table):
            block_hash = self.ledger.block_to_hash.get(block_id)
            if block_hash is None:
                tokens = token_ids[i * self.tokens_per_page : (i + 1) * self.tokens_per_page]
                if new_new_blocks == 0 or len(tokens) < self.tokens_per_page:
                    break
                block_hash = compute_block_hash(parent_hash, tokens)
                new_new_blocks -= 1
                identical_block = self.ledger.register_new_hash(block_id, block_hash)
                # If there is an identical block, replace the new block with it
                if identical_block is not None:
                    self.ledger.acquire(identical_block)
                    block_table[i] = identical_block
                    if self.ledger.release(block_id):
                        self.pool.free_blocks(self.index, [block_id])
            parent_hash = block_hash

    def copy_blocks(self, source_block_ids: list[int], dest_block_ids: list[int]) -> None:
        """Copies whole blocks (keys and values of every layer of the group) inside the cache tensor. The copy is
        chunked to bound the size of the transient index_select, which can grow too large for the free memory."""
        device = self._copy_view.device
        chunk_size = 1024 << 20  # 1 GB

        source = torch.tensor(source_block_ids, device=device, dtype=torch.long)
        dest = torch.tensor(dest_block_ids, device=device, dtype=torch.long)
        blocks_per_chunk = max(1, chunk_size // self.bytes_per_block)

        for i in range(0, len(source_block_ids), blocks_per_chunk):
            src, dst = source[i : i + blocks_per_chunk], dest[i : i + blocks_per_chunk]
            self._copy_view.index_copy_(0, dst, self._copy_view.index_select(0, src))

    def free_all_requests(self) -> None:
        """Mark all blocks owned by all requests as free."""
        request_ids = list(self.block_table.keys())
        for request_id in request_ids:
            self.free_blocks(request_id)

    # ______________________________________________ INPUT PREPARATION _______________________________________________ #

    @abstractmethod
    def get_seqlen_k(self, past_length: int, query_length: int) -> int:
        """Returns the sequence length of the key for a given request_id, past_length and query_length."""

    @abstractmethod
    def get_read_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        """Returns the physical indices of where to read request_id's cache."""

    @abstractmethod
    def get_write_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        """Returns the physical indices for writing to the cache."""

    @abstractmethod
    def fill_block_table(self, request_id: str, past_length: int, query_length: int, block_table: np.ndarray) -> None:
        """Fills the block table for a given request_id, past_length and query_length."""

    # ________________________________________________ RUNTIME UPDATE ________________________________________________ #

    @abstractmethod
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Writes the new key and value states in the cache for the given layer and retrieves the KV states needed for
        the attention computation, as indicated by the read and write indices."""

    @abstractmethod
    def get_cache_for_block_table(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the K and V cache views for a block table update."""

    @abstractmethod
    def get_compile_region_view(self, use_block_table: bool) -> torch.Tensor:
        """Returns the cache of all the layers of the allocator as a single view. A compile region cannot take two
        tensors that share memory, so a layer gets this view and the ops of the region select its part of it (see
        `compile_regions.py`). All the layers get the same view: torch.compile only reuses what it computed for a
        region when the inputs of the region look the same, and the views of two layers would start at different
        offsets."""

    @abstractmethod
    def get_compile_region_layout(self) -> tuple:
        """Returns the layout of the view of `get_compile_region_view`: the kind of layout, then the constants needed
        to select the tensors a layer reads and writes in the view, given the position of the layer in
        `layer_indices`."""
