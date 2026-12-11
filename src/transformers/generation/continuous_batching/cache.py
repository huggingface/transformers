# Copyright 2025 The HuggingFace Inc. team.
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
import inspect
import os
import threading
import warnings
from math import ceil, lcm
from typing import TYPE_CHECKING, Any

import torch

from ...configuration_utils import PreTrainedConfig
from ...generation.configuration_utils import ContinuousBatchingConfig
from ...utils.generic import is_flash_attention_requested
from .cache_allocators import (
    FULL_ATTENTION,
    INDEXED_ATTENTION,
    LINEAR_ATTENTION,
    SLIDING_ATTENTION,
    CacheAllocator,
    CachePool,
    FullAttentionCacheAllocator,
    IndexedMLACacheAllocator,
    LinearAttentionCacheAllocator,
    MLACacheAllocator,
    SlidingAttentionCacheAllocator,
)
from .cache_allocators.cache_allocator import compute_block_hash
from .cache_allocators.compressed_latents import mla_block_table_enabled
from .requests import RequestState, RequestStatus
from .utils import logger, synchronize_device


if TYPE_CHECKING:
    from transformers.modeling_utils import PreTrainedModel


# Maps each attention type to the allocator class handling its cache
ATTN_TYPE_TO_ALLOCATOR = {
    FULL_ATTENTION: FullAttentionCacheAllocator,
    SLIDING_ATTENTION: SlidingAttentionCacheAllocator,
    INDEXED_ATTENTION: IndexedMLACacheAllocator,
    LINEAR_ATTENTION: LinearAttentionCacheAllocator,
}


def group_layers_by_attn_type(config: PreTrainedConfig) -> dict[str, list[int]]:
    """Groups layers depending on their attention type.

    For a model with the following layer types: ["sliding", "full", "full", "sliding", "full", "full", "full", "full"]
    We would get two groups: {"sliding_attention": [0, 3], "full_attention": [1, 2, 4, 5, 6, 7]}.
    """
    layer_types = getattr(config, "layer_types", None)

    # If the config has no layer_type attribute, it means all layers are the same attention type
    if layer_types is None:
        # If there is a sliding window, assume all layers are sliding attention
        sliding_window = getattr(config, "sliding_window", None)
        if sliding_window is not None:
            return {SLIDING_ATTENTION: list(range(config.num_hidden_layers))}
        # Otherwise, assume all layers are full attention
        return {FULL_ATTENTION: list(range(config.num_hidden_layers))}

    # Otherwise simply count the number of layers of each type, making sure they are supported at the same time
    layer_counts = {}
    for i, layer_type in enumerate(layer_types):
        if layer_type not in ATTN_TYPE_TO_ALLOCATOR:
            raise ValueError(f"Invalid layer type: {layer_type}")
        layer_counts[layer_type] = layer_counts.get(layer_type, []) + [i]
    # gap2-mtp prototype: the MTP module caches its latents and indexer keys like one more indexed layer, in slot
    # `num_hidden_layers`, at the same rows of a block as the main layers
    if os.environ.get("GLM_MTP", "0") == "1" and getattr(config, "num_nextn_predict_layers", 0) > 0:
        layer_counts[INDEXED_ATTENTION] = layer_counts[INDEXED_ATTENTION] + [config.num_hidden_layers]
    return layer_counts


class PagedAttentionCache:
    """
    High-level manager for any cache used by continuous batching. This object own the cache tensors and distributes
    sectors to sub-allocators, each for a different kind of cache (full-attention layers, MSA layers, embeddings cache,
    etc.).

    The cache tensors are the physical memory on which the cache is stored.
    Virtually, the cache is allocated in a tiered system (smaller units first):
        - layer-level units: pages
        - request-level units: blocks
        - attention-type-level units: sectors
    You can find a more detailled description in the CacheAllocator class documentation. The PagedAttentionCache object
    only concerns itself with the sectors, and anything beyond that granularity is handled by the CacheAllocators.

    For a given attention type, there is only one allocator, which is responsible for the cache of all layers with that
    attention type. For instance, in a 4 layers model with layer types ["sliding", "full", "sliding", "sliding"], there
    are two allocators: one FullAttentionCacheAllocator (for layer 1) and one SlidingAttentionCacheAllocator (for layers
    0, 2 and 3).
    Because of this, the block size for the full attention allocator is not the same as the block size for the sliding
    attention allocator. This is an issue: if the paged cache gave out similar-sized blocks to the two allocators, the
    storage for the full attention allocator would be 3x what is necessary. Hence, we need to find a way to grow the
    storage at different rates for the two allocators.

    To do that, we define "sectors" : a sector is a contiguous region of the cache that is allocated to a single
    allocator. The size of a sector is computed so that all cache allocators can divide a sector into blocks. The paged
    attention cache delegates the responasibilty of managing blocks to the cache allocators, which only request sectors.
    In our example, the amount of memory needed to store all sliding pages is x3 the amount of memory needed to store
    one full page. Hence, one block of sliding cache is 3 blocks of full cache. Taking the LCM(1, 3) = 3, we compute the
    size of a sector to be 3 blocks of full cache, or 1 block of sliding cache.

                           [ -------------------------------------- SECTOR -------------------------------------- ]

    used for full attn:    [ ------ FULL BLOCK 0 ------ | ------ FULL BLOCK 1 ------ | ------ FULL BLOCK 2 ------ ]
                           [ ---- PAGE FOR LAYER 1 ---- | ---- PAGE FOR LAYER 1 ---- | ---- PAGE FOR LAYER 1 ---- ]

    used for sliding attn: [ ---------------------------------- SLIDING BLOCK 0 --------------------------------- ]
                           [ ---- PAGE FOR LAYER 0 ---- | ---- PAGE FOR LAYER 2 ---- | ---- PAGE FOR LAYER 3 ---- ]

    For a more in depth figure, check FullAttentionCacheAllocator.register_cache_tensor docstring.

    Physically, the cache is stored on a single flat tensor, whose first two sectors are never-allocated trash
    sectors used by padding tokens (see FullAttentionCacheAllocator.register_cache_tensor).

    The way this cache breaks down global cache into sectors was inspired by the mechanism described in this vLLM's PR
    (https://github.com/vllm-project/vllm/issues/11382) and the Jenga paper (https://arxiv.org/html/2503.18292v1#S5),
    so we would like to thank the vLLM team and the Jenga authors for their work.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        continuous_batching_config: ContinuousBatchingConfig,
        device: torch.device,
        cached_tensor_meta: dict[int, list[tuple[torch.Size, torch.dtype, torch.device]]],
        dtype: torch.dtype = torch.float16,
        max_cached_requests: int | None = None,
    ) -> None:
        """Initialize a paged attention cache for efficient memory usage. Also turns on prefix sharing if the model has
        only full attention layers.

        Args:
            config: Model configuration
            continuous_batching_config: Continuous batching configuration containing cache parameters. The parameter
            `max_batch_tokens` needs to be resolved, and so does `num_blocks` if `num_sectors` is not set, or the
            initialization will fail.
            device: Device for the cache tensors
            cached_tensor_meta: Shape, dtype and device of the tensors each layer passes to `update`, as recorded by
                `hook_cached_tensor_meta`. Formatted as layer_idx -> [(shape, dtype, device), ...]
            dtype: Data type of the cache
            max_cached_requests: The most requests the cache holds at once, if known. A cache sized from `num_blocks`
                then gives linear attention allocators, which hold one block per request, no more blocks than that
        """
        self.max_batch_tokens = continuous_batching_config.max_batch_tokens
        self.config = config
        self.dtype = dtype
        self.device = device
        self.max_blocks_per_request = continuous_batching_config.max_blocks_per_request or 0  # if not resolved, off

        if self.max_batch_tokens is None:
            raise ValueError(f"The continuous batching config must have a resolved {self.max_batch_tokens = }.")

        # Construct the necessary cache allocator for each attention type
        self.cache_allocators: dict[str, CacheAllocator] = {}
        self.layer_to_allocator: dict[int, CacheAllocator] = {}
        self._has_linear_layers = False
        for index, (attn_type, layer_indices) in enumerate(group_layers_by_attn_type(config).items()):
            # Create the allocator and register it by name and layer indices
            allocator = self._create_allocator(
                continuous_batching_config, attn_type, index, layer_indices, cached_tensor_meta
            )
            self.cache_allocators[attn_type] = allocator
            self.layer_to_allocator = self.layer_to_allocator | dict.fromkeys(layer_indices, allocator)
            self._has_linear_layers |= isinstance(allocator, LinearAttentionCacheAllocator)

        # Because they are usually much bigger than other block and may have "weird" sizes (i.e. non even), linear attn
        # block can end with padding, to minimize the overall LCM and thus the sector size.
        if self._has_linear_layers:
            other_blocks = [
                ca.bytes_per_block
                for ca in self.cache_allocators.values()
                if not isinstance(ca, LinearAttentionCacheAllocator)
            ]
            for ca in self.cache_allocators.values():
                if isinstance(ca, LinearAttentionCacheAllocator):
                    ca.pad_block(lcm(*other_blocks))

        # To have the maximal granularity while ensuring alignment for all cache allocators, we compute the LCM of all
        # cache allocator block sizes AND a default alignment of 128 bytes
        self.bytes_per_sector = lcm(*(ca.bytes_per_block for ca in self.cache_allocators.values()), 128)

        # We plan for the "worst" sector, i.e. the one with the most tokens and so the biggest index tensor
        self.tokens_per_sector = max(
            (self.bytes_per_sector // ca.bytes_per_block) * ca.tokens_per_page for ca in self.cache_allocators.values()
        )

        # If num_sectors isn't set, it's computed from num_blocks so that all allocators can hold num_blocks blocks at
        # the same time
        num_sectors = continuous_batching_config.num_sectors
        if num_sectors is None:
            num_blocks = continuous_batching_config.num_blocks
            if num_blocks is None or num_blocks <= 0:
                raise ValueError(
                    f"Without `num_sectors`, the cache needs a positive number of blocks, got {num_blocks = }"
                )
            num_sectors = 0
            for ca in self.cache_allocators.values():
                ca_blocks = num_blocks
                if max_cached_requests is not None and isinstance(ca, LinearAttentionCacheAllocator):
                    ca_blocks = min(num_blocks, max_cached_requests)
                sectors_per_block = ca.bytes_per_block / self.bytes_per_sector
                num_sectors += ceil(ca_blocks * sectors_per_block)
        # Check that the number of sectors is positive
        if num_sectors <= 0:
            raise ValueError(f"The cache needs a positive number of sectors, got {num_sectors = }.")
        self.num_sectors = num_sectors

        mb_per_sector = self.bytes_per_sector // 1024**2
        logger.info(f"Paged cache initialized: {self.max_batch_tokens = }, {self.num_sectors = }, {mb_per_sector = }")

        # TODO: could be reduced to 1 trash sector under certain hit / miss conditions
        # The cache holds two trash sectors followed by the data sectors. The trash sectors are never allocated.
        non_trash_bytes = self.num_sectors * self.bytes_per_sector
        trash_bytes = 2 * self.bytes_per_sector
        self.cache_tensor = torch.zeros(non_trash_bytes + trash_bytes, dtype=torch.uint8, device=self.device)
        # Cache pool, which keeps track of the free sectors and their allocation
        self.pool = CachePool(self.num_sectors, len(self.cache_allocators))
        # Distribute the cache across all allocators
        for allocator in self.cache_allocators.values():
            allocator.register_cache_tensor(self.bytes_per_sector, non_trash_bytes, self.cache_tensor, self.pool)

        # Block and prefix sharing
        self.allow_block_sharing = continuous_batching_config.allow_block_sharing
        allocators_can_share = all(ca.use_block_sharing for ca in self.cache_allocators.values())
        self.use_prefix_sharing = allocators_can_share and self.allow_block_sharing

        # Cache release, see `release_memory`: the host copy is allocated at the first release and kept afterwards
        self._host_copy: torch.Tensor | None = None  # where the cache waits while it is released, see release_memory
        self._released_address: int | None = None  # the cache's address before it was released, None if not released
        self._release_lock = threading.Lock()  # needed to prevent two threads copying the cache at the same time

        # Helper attributes for the scheduler
        self.read_cache_limit = self._infer_read_cache_limit()
        self.max_block_table_length = self._infer_max_block_table_length()
        self.use_varlen_block_table = self._infer_use_varlen_block_table()
        # [scratch] Every layer attends on compressed latents (MLA): the decode-only steps of the varlen path keep
        # max_length_q = 1, so the absorbed attention can split their keys over the SMs
        self.latent_attention = all(type(a) is MLACacheAllocator for a in self.cache_allocators.values())
        # [scratch] MLA decode batches take the prototype block table upload (see `mla_block_table_enabled`)
        self.proto_mla_block_table = mla_block_table_enabled(self.config) and all(
            isinstance(a, MLACacheAllocator) for a in self.cache_allocators.values()
        )
        # The most new tokens a request brings to a step: a longer prompt is split over several steps
        self.max_request_step_tokens = self.max_batch_tokens
        # The new tokens of a step are all written to the pages before attention: a sliding window ring then also holds
        # the new tokens of a request, so none of them overwrites a key that an earlier token of the step attends to.
        # Requests bring at most 1024 tokens to a step, so the ring holds the window plus 1024 tokens
        if self.use_varlen_block_table and SLIDING_ATTENTION in self.cache_allocators:
            self.max_request_step_tokens = min(self.max_batch_tokens, 1024)
            sliding = self.cache_allocators[SLIDING_ATTENTION]
            ring_tokens = sliding.sliding_window + self.max_request_step_tokens
            sliding.ring_size = ceil(ring_tokens / sliding.tokens_per_page) * sliding.tokens_per_page
        # [scratch] Otherwise a step stores only the last window of a longer prompt (`get_write_indices`): a request that
        # shares the prompt's blocks would resume before the end of the window and read keys that were never written
        elif SLIDING_ATTENTION in self.cache_allocators:
            self.cache_allocators[SLIDING_ATTENTION].use_block_sharing = False
            self.use_prefix_sharing = False
        # FA3 checks the new tokens of a whole step against the width of the block table, so it spans max_batch_tokens
        if self.use_varlen_block_table:
            # [scratch] not the linear attention allocators: one block (its states) per request whatever the length. With
            # their 1-token "pages", Granite-4.0-H's table was 8,192 wide: a 64 MiB upload and host reset every step
            min_blocks = max(
                ceil(self.max_batch_tokens / ca.tokens_per_page)
                for ca in self.cache_allocators.values()
                if not isinstance(ca, LinearAttentionCacheAllocator)
            )
            self.max_blocks_per_request = max(self.max_blocks_per_request, min_blocks)
            self.max_block_table_length = self._infer_max_block_table_length()
        # Helper attribute for the input/output classes
        self.max_tokens_read = max(ca.tokens_per_page * ca.num_blocks for ca in self.cache_allocators.values())
        # Helper attribute for the model runner and for admitting requests (computed while the cache is empty)
        self.max_single_request_tokens = self._infer_max_single_request_tokens()

    def _create_allocator(
        self,
        continuous_batching_config: ContinuousBatchingConfig,
        attn_type: str,
        index: int,
        layer_indices: list[int],
        cached_tensor_meta: dict[int, list[tuple[torch.Size, torch.dtype, torch.device]]],
    ) -> CacheAllocator:
        """Creates the cache allocator for a given set of layers with the same attention type."""
        # Catch a special case: MLA layers are created with the same attention type as full attention layers
        if attn_type == FULL_ATTENTION and getattr(self.config, "kv_lora_rank", None) is not None:
            allocator_class = MLACacheAllocator
        else:
            allocator_class = ATTN_TYPE_TO_ALLOCATOR[attn_type]

        allocator = allocator_class(
            index=index,
            layer_indices=layer_indices,
            config=self.config,
            cached_tensor_meta=cached_tensor_meta,
            cache_dtype=self.dtype,
            page_size=continuous_batching_config.page_size,
            allow_block_sharing=continuous_batching_config.allow_block_sharing,
        )
        return allocator

    def _max_num_sectors(
        self,
        available_bytes: int,
        probe_static_bytes: int | None,
        bytes_per_cache_token: int,
        max_rows: int,
        pre_lm_head_peak: float,
        pre_row_cost: float,
        read_cost: float,
        lm_head_peak: float,
        lm_head_row_cost: float,
    ) -> tuple[int, int]:
        """Returns the largest number of sectors a cache with the same allocators can have, for continuous batching to
        fit in `available_bytes`, and the most requests a batch on that cache can have. This cache is the probe that
        measured the memory of a batch:
            - probe_static_bytes: the bytes allocated to build the probe (this cache and the IO tensors), None if unknown
            - bytes_per_cache_token: the bytes of the IO tensors that have one column per cache token
            - max_rows: the most requests a batch can have, `max_requests_per_batch`
            - pre_lm_head_peak: the peak before the LM head of a one-request batch reading no cache
            - pre_row_cost: the growth of that peak per request in the batch
            - read_cost: the growth of that peak per cache token read
            - lm_head_peak: the peak of the LM head onwards (LM head, logits processing and sampling) for one request
            - lm_head_row_cost: the growth of that peak per request in the batch
        """
        # Each sector costs its own bytes, plus the columns of the IO tensors sized after the cache
        sector_cost = self.bytes_per_sector + self.tokens_per_sector * bytes_per_cache_token

        # If probe measurements are available, adjust them for the cost of the probe's cache
        static_bytes = (probe_static_bytes - self.num_sectors * sector_cost) if probe_static_bytes is not None else 0
        # At least allocate two sectors worth of static bytes for the trash sectors
        static_bytes = max(2 * self.bytes_per_sector, static_bytes)
        budget = available_bytes - static_bytes

        # A batch has one row per request, and a request holds at least one block of each allocator: a cache of n
        # sectors holds at most n * requests_per_sector requests, which caps the rows of its batches. That matters when
        # the blocks are large, like the states of linear attention layers
        requests_per_sector = self.bytes_per_sector / sum(ca.bytes_per_block for ca in self.cache_allocators.values())

        def fitting_sectors(peak: float, row_cost: float, cost_per_sector: float) -> float:
            """The largest n such that n * cost_per_sector + peak + row_cost * (rows - 1) <= budget, where rows is
            min(max_rows, n * requests_per_sector)."""
            num_sectors = (budget - peak - row_cost * (max_rows - 1)) / cost_per_sector
            # If that cache cannot hold a full batch, its batches have as many rows as it holds requests
            if num_sectors * requests_per_sector < max_rows:
                num_sectors = (budget - peak + row_cost) / (cost_per_sector + row_cost * requests_per_sector)
            return num_sectors

        # In the worst case, a step reads the whole cache, which adds to the peak before the LM head but not to the LM
        # head peak, which does not depend on the cache.
        sectors_for_pre_lm_head = fitting_sectors(
            pre_lm_head_peak, pre_row_cost, sector_cost + self.tokens_per_sector * read_cost
        )
        sectors_for_lm_head = fitting_sectors(lm_head_peak, lm_head_row_cost, sector_cost)
        num_sectors = int(min(sectors_for_pre_lm_head, sectors_for_lm_head))
        num_rows = max(1, min(max_rows, int(num_sectors * requests_per_sector)))

        mb = 1024**2
        logger.info(
            f"Cache sizing: {available_bytes // mb} MB available, {static_bytes // mb} MB of static tensors, peak "
            f"before the LM head of {int(pre_lm_head_peak + pre_row_cost * (num_rows - 1)) // mb} MB + "
            f"{read_cost:.0f} B per cache token read, LM head peak of "
            f"{int(lm_head_peak + lm_head_row_cost * (num_rows - 1)) // mb} MB for batches of up to {num_rows} "
            f"requests. Cache of {num_sectors} sectors of {self.bytes_per_sector // mb} MB."
        )
        if num_sectors <= 0:
            batch_bytes = int(static_bytes + max(pre_lm_head_peak, lm_head_peak))
            raise MemoryError(
                f"Not enough memory for the cache: {available_bytes // mb} MB are available but a batch of "
                f"{self.max_batch_tokens} tokens already needs {batch_bytes // mb} MB. Lower `max_batch_tokens` or "
                "`max_requests_per_batch`, or raise `max_memory_percent`."
            )
        return num_sectors, num_rows

    def _infer_read_cache_limit(self) -> int | None:
        """The maximum number of tokens that can be read from the cache for a single request."""
        # There is only a limit if there are only sliding window attention layers: then the limit is the sliding window
        allocators = list(self.cache_allocators.keys())
        if allocators == [SLIDING_ATTENTION]:
            return self.cache_allocators[SLIDING_ATTENTION].sliding_window  # type: ignore
        return None

    def _infer_max_block_table_length(self) -> int:
        """Infers the maximum length of a request for it to use the block table. If any of the
        attention type doesn't support block tables, the block table is not available."""
        if not all(ca.supports_block_table for ca in self.cache_allocators.values()):
            return 0
        acc = float("inf")
        for allocator in self.cache_allocators.values():
            acc = min(acc, allocator.tokens_per_page * self.max_blocks_per_request)
        return int(acc)

    def _infer_use_varlen_block_table(self) -> bool:
        """Every step (prefill, mixed, decode) goes through the block table when the paged kernels take varlen queries:
        FA3's `flash_attn_with_kvcache` does (`cu_seqlens_q`), and FA2's and FA4's `flash_attn_varlen_func` do with a
        block table, once the new K/V are in the pages."""
        return self.max_block_table_length > 0 and is_flash_attention_requested(self.config, version=[2, 3, 4])

    def _infer_max_single_request_tokens(self) -> int:
        """Returns the largest total length a single request can have on an empty cache, i.e. the largest length for
        which all allocators can be served enough sectors at the same time."""
        dummy_state = RequestState(request_id="", initial_tokens=[])
        # Solve using dichotomy
        low, high = 0, self.max_tokens_read
        while low < high:
            mid = (low + high + 1) // 2
            if self.can_store_request_tokens(dummy_state, mid, dry_run=True):
                low = mid
            else:
                high = mid - 1
        return low

    def can_hold_request(self, num_tokens: int) -> bool:
        """Whether a request of `num_tokens` tokens in total fits in the cache when it is the only request."""
        # The read_cache_limit applies for instance when all layers are sliding, so the nb of cached tokens is capped
        num_tokens = min(num_tokens, self.read_cache_limit) if self.read_cache_limit is not None else num_tokens
        return num_tokens <= self.max_single_request_tokens

    def can_store_request_tokens(self, state: RequestState, request_len: int, dry_run: bool = False) -> bool:
        """Checks if the new tokens for a request can be stored in the cache. If they can, actual cache allocation is
        performed. Otherwise, this has no side effects. If the dry_run flag is set, the cache allocation is not
        performed."""
        sectors_needed = {}
        # Check if any new sectors are needed for the request
        for name, allocator in self.cache_allocators.items():
            new_sectors = allocator.needs_new_sectors(state.request_id, state.current_len(), request_len)
            if new_sectors > 0:
                sectors_needed[name] = new_sectors

        # Stop here if this is a dry run or if there are not enough free sectors
        enough_free_sectors = self.pool.num_free_sectors >= sum(sectors_needed.values())
        if dry_run or not enough_free_sectors:
            return enough_free_sectors

        # For each allocator, allocate the needed sectors (empty loop if no sector is needed)
        for name, new_sectors in sectors_needed.items():
            allocator = self.cache_allocators[name]
            for _ in range(new_sectors):
                self.pool.allocate_sector(allocator.index)

        # For each allocator, allocate the cache to the request
        for allocator in self.cache_allocators.values():
            allocator.allocate_cache_to_request(state.request_id, state.current_len(), request_len)
        return True

    def count_storable_requests(self, list_blocks_needed: list[dict[str, int]]) -> int:
        """Given a list of blocks needed for each allocator, taken in order, counts how many could allocate the cache
        needed if they were admitted one by one. This is a simulation only, no actual allocation is performed."""
        # These track the status of the simluated cache
        free_sectors = self.pool.num_free_sectors
        free_blocks = {name: self.pool.count_free_blocks(ca.index) for name, ca in self.cache_allocators.items()}
        # Loop over the requests in order, stopping when a request cannot be admitted
        for num_storable, blocks_needed in enumerate(list_blocks_needed):
            # Loop over allocators and simulate allocations
            for name, allocator in self.cache_allocators.items():
                missing_blocks = blocks_needed[name] - free_blocks[name]
                if missing_blocks > 0:
                    new_sectors = ceil(missing_blocks / allocator.blocks_per_sector)
                    if new_sectors > free_sectors:
                        return num_storable  # no more free sectors: request cannot be scheduled
                    free_sectors -= new_sectors
                    free_blocks[name] += new_sectors * allocator.blocks_per_sector
                free_blocks[name] -= blocks_needed[name]
        return len(list_blocks_needed)

    def zero_foreign_sectors(self) -> None:
        """[scratch] Zeroes the sectors the pool handed to an allocator other than their last owner, on the current
        stream (the step's compute stream, before its forward). A kernel that loads whole pages and masks the slots past
        a sequence's end (flashinfer's TRT-LLM context kernel) multiplies their values by zero: stale Qwen3-Next linear
        attention states read as bf16 keys are NaN there, and 0 * NaN is NaN. Old keys of the same allocator are finite."""
        if not self.pool.foreign_sectors:
            return
        sectors = self.cache_tensor.view(-1, self.bytes_per_sector)
        for sector_id in self.pool.foreign_sectors:
            sectors[sector_id].zero_()
        self.pool.foreign_sectors.clear()

    def free_blocks(self, request_id: str, no_cache: bool = False) -> None:
        """Signals all cache allocators that a request's cache can be freed. If the `no_cache` flag is passed, the freed
        blocks go straight to the free pool, and cannot be reused later."""
        self.clear_pending_prefix(request_id)
        for allocator in self.cache_allocators.values():
            allocator.free_blocks(request_id, no_cache)

    # [scratch, bench only] CB_PROTO_PREFIX_WAIT: prompt pages being computed by a forward in flight, so a request whose
    # next uncached page is one of them waits for the hash to be registered instead of computing the same page again
    def _prefix_page_hashes(self, token_ids: list[int], num_pages: int) -> list[int]:
        allocator = next(iter(self.cache_allocators.values()))
        tokens_per_page = allocator.tokens_per_page
        current_hash, hashes = allocator.ledger.epoch or None, []
        for b in range(num_pages):
            current_hash = compute_block_hash(current_hash, token_ids[b * tokens_per_page : (b + 1) * tokens_per_page])
            hashes.append(current_hash)
        return hashes

    def prefix_wait_key(self, prompt_ids: list[int]) -> int | None:
        """The hash of the first page of the prompt that is not in the cache yet (only full pages that leave at least
        one token to prefill, as `match_prefix_blocks`), or None if there is none."""
        allocator = next(iter(self.cache_allocators.values()))
        num_pages = (len(prompt_ids) - 1) // allocator.tokens_per_page
        for page_hash in self._prefix_page_hashes(prompt_ids, num_pages):
            if allocator.ledger.hash_to_block.get(page_hash) is None:
                return page_hash
        return None

    def note_pending_prefix(self, state: RequestState, request_len: int) -> None:
        """Records the prompt pages the coming forward completes for a prefilling request, until they are registered."""
        allocator = next(iter(self.cache_allocators.values()))
        tokens_per_page = allocator.tokens_per_page
        start = state.current_len()
        end = min(start + request_len, len(state.initial_tokens))
        first_page, end_page = start // tokens_per_page, end // tokens_per_page
        if end_page <= first_page:
            return
        hashes = self._prefix_page_hashes(state.initial_tokens, end_page)[first_page:]
        pending = self.__dict__.setdefault("_prefix_pending", {})
        by_request = self.__dict__.setdefault("_prefix_pending_by_request", {})
        for page_hash in hashes:
            if allocator.ledger.hash_to_block.get(page_hash) is None:
                pending[page_hash] = pending.get(page_hash, 0) + 1
                by_request.setdefault(state.request_id, []).append(page_hash)

    def clear_pending_prefix(self, request_id: str) -> None:
        pending = self.__dict__.get("_prefix_pending")
        if not pending:
            return
        for page_hash in self.__dict__["_prefix_pending_by_request"].pop(request_id, []):
            count = pending.get(page_hash, 0) - 1
            if count > 0:
                pending[page_hash] = count
            else:
                pending.pop(page_hash, None)

    def is_prefix_pending(self, page_hash: int) -> bool:
        return page_hash in self.__dict__.get("_prefix_pending", {})

    def free_all_requests(self, clear_ledgers: bool = False) -> None:
        """Signals all cache allocators that all requests' caches can be freed. Also clears the ledgers if requested."""
        for allocator in self.cache_allocators.values():
            allocator.free_all_requests()
            if clear_ledgers:
                allocator.ledger.reset()

    def search_prefix_match(self, request_id: str, prompt_ids: list[int]) -> int:
        """Searches the prompt for a prefix whose blocks are already in the cache. Matched blocks are shared with the
        request instead of being recomputed, and the number of matched tokens is returned."""
        if not self.use_prefix_sharing:
            return 0

        # Loop over all allocators to find the longest prefix match by all
        prefix_len = 2**32 - 1  # ~inf
        all_matched_blocks = {}
        for name, allocator in self.cache_allocators.items():
            matched_blocks = allocator.match_prefix_blocks(prompt_ids)
            # Stop if there was no prefill match
            if not matched_blocks:
                prefix_len = 0
                break
            # Otherwise, update accumulators
            else:
                prefix_len = min(prefix_len, len(matched_blocks) * allocator.tokens_per_page)
                all_matched_blocks[name] = matched_blocks

        # If there was a prefix match, acquire the blocks and return the number of matched tokens
        if prefix_len > 0:
            logger.debug(f"Found a prefix match of {prefix_len} tokens for request {request_id}")
            for name, matched_blocks in all_matched_blocks.items():
                self.cache_allocators[name].acquire_prefix_blocks(request_id, prefix_len, matched_blocks)
        return prefix_len

    def count_new_complete_blocks(self, state: RequestState, request_len: int) -> dict[str, int]:
        """Counts the blocks that the forward pass over request_len new tokens will complete for the request, so they
        can be marked for de-duplication after the forward."""
        if not self.use_prefix_sharing:
            return {}
        complete_blocks = {}
        for name, allocator in self.cache_allocators.items():
            tokens_in_last_block = state.current_len() % allocator.tokens_per_page
            new_complete_blocks = (tokens_in_last_block + request_len) // allocator.tokens_per_page
            if new_complete_blocks:
                complete_blocks[name] = new_complete_blocks
        return complete_blocks

    def mark_complete_blocks(self, state: RequestState, complete_blocks: dict[str, int]) -> None:
        """Registers the content hashes of the blocks the last forward pass completed for the request, making them
        available for de-duplication."""
        # The status can be FINISHED in async mode, because batch N+1 offloaded the request before batch N was over:
        # the block table no longer exists in that case
        if not self.allow_block_sharing or not complete_blocks or state.status == RequestStatus.FINISHED:
            return
        token_ids = state.initial_tokens + state.generated_tokens
        for name, new_complete_blocks in complete_blocks.items():
            self.cache_allocators[name].mark_complete_blocks(state.request_id, token_ids, new_complete_blocks)
        self.clear_pending_prefix(state.request_id)  # its pages are registered now

    def evict_cached_blocks(self) -> bool:
        """Evicts all the blocks kept cached for de-duplication, returning them to the pool. Returns True if any block
        was evicted. Called under memory pressure: cached blocks are a bonus, never worth starving live requests."""
        evicted_any = False
        for allocator in self.cache_allocators.values():
            evicted_blocks = allocator.ledger.evict_cached_blocks()
            if evicted_blocks:
                logger.debug(f"Evicting {len(evicted_blocks)} cached blocks from allocator {allocator.index}")
                self.pool.free_blocks(allocator.index, evicted_blocks)
                evicted_any = True
        return evicted_any

    def reset_prefix_cache(self) -> None:
        """Makes the keys and values computed so far unreachable to prefix matching, typically because the weights
        changed. Blocks kept only for prefix sharing go back to the pool. Blocks of requests in flight stay with their
        requests, but new requests never match them, since their hash chains start from a new root."""
        self.evict_cached_blocks()
        for allocator in self.cache_allocators.values():
            allocator.ledger.epoch += 1

    def extend_read_and_write_indices(
        self,
        request_id: str,
        past_length: int,
        query_length: int,
        read_index: list[list[int]] | None,
        write_index: list[list[int]],
    ) -> None:
        """Retrieve physical cache indices for reading KV states in the cache across all allocators. This method
        coordinates with all cache allocators to build the complete set of read indices needed for attention computation.
        When read_index is None, the batch has no cache reads and we only compute the write indices.
        The i-th list of each accumulator corresponds to the i-th allocator, in the order of the cache_allocators dict.
        """
        # Write indices are always computed
        for allocator, write_indices in zip(self.cache_allocators.values(), write_index):
            write_indices.extend(allocator.get_write_indices(request_id, past_length, query_length))
        # Read indices are only computed if there are cache indices
        if read_index is not None:
            for allocator, read_indices in zip(self.cache_allocators.values(), read_index):
                read_indices.extend(allocator.get_read_indices(request_id, past_length, query_length))

    @torch.compiler.disable  # does not play well with the views of the cache tensor
    def update(
        self,
        key_states: torch.Tensor,  # shape [1, num_kv_heads, seqlen_q, head_dim]
        value_states: torch.Tensor,  # shape [1, num_kv_heads, seqlen_q, head_dim]
        layer_idx: int,
        kwargs: dict[str, Any],  # updated in place
    ) -> tuple[torch.Tensor, torch.Tensor]:  # shape [1, num_kv_heads, seqlen_q + past_length, head_dim]
        """Updates the cache or the kwargs before entering the flash attention wrapper. The kwargs are updated in place.
        For an index-based update, the keys and values are actually updated to seqlen "seqlen_q + past_length". For a
        block table update, the KV states are untouched but the kwargs are filled with what is needed to call flash.
        """
        allocator = self.layer_to_allocator[layer_idx]

        # Select the right keywords arguments for this layer. These are always needed.
        kwargs["cu_seq_lens_k"] = kwargs["cu_seq_lens_k"][allocator.layer_type].to(torch.int32)
        kwargs["max_length_k"] = kwargs["max_length_k"][allocator.layer_type]

        # Block table "update": no real update, just prepare the kwargs for the flash call, which will update the cache
        block_table = kwargs.get("block_table")
        if block_table is not None:
            k_cache, v_cache = allocator.get_cache_for_block_table(layer_idx)
            kwargs["block_table"] = block_table[allocator.index]
            kwargs["k_cache"] = k_cache
            kwargs["v_cache"] = v_cache

        # Index-based update: actually update the cache and return full KV
        else:
            read_index = kwargs["read_index"][allocator.index]
            write_index = kwargs["write_index"][allocator.index]
            # Allocator update is done with the KV cache shape: [seqlen_q, num_kv_heads, head_dim]. We also return the
            # KV states in the same shape they were passed. It will help when we unify with regular Cache.
            key_states, value_states = (x.squeeze(0).transpose(0, 1) for x in (key_states, value_states))
            key_states, value_states = allocator.update(key_states, value_states, layer_idx, read_index, write_index)
            key_states, value_states = (x.transpose(0, 1).unsqueeze(0) for x in (key_states, value_states))

        return key_states, value_states

    def update_compressed_states(
        self,
        states: torch.Tensor,  # shape [1, seqlen_q, index_head_dim]
        layer_idx: int,
        attention_mask: torch.Tensor,
        query_length: int,
    ) -> torch.Tensor:  # shape [1, seqlen_q + past_length, index_head_dim]
        """Updates the indexer key cache of an indexed attention layer, at the indices of its last `update`, and returns
        the complete indexer keys. The keys are not compressed (a group size of 1), so the attention mask and the query
        length are not needed."""
        indexer_key_states = self.layer_to_allocator[layer_idx].update_indexer(states[0], layer_idx)
        return indexer_key_states.unsqueeze(0)

    def release_memory(self) -> int:
        """Copies the cache tensor to host memory and frees its GPU memory, returning how much was released. The tensor
        and every view of it stay valid objects and the requests keep their blocks, but nothing may read or write the
        cache until `restore_memory` copies it back. Does nothing and returns 0 if the cache is already released."""
        # Several threads holding the same pause may ask at once, so the release is in a lock
        with self._release_lock:
            if self._released_address is not None:
                return 0
            if self._host_copy is None:
                self._host_copy = torch.empty(self.cache_tensor.numel(), dtype=torch.uint8, pin_memory=True)
            self._host_copy.copy_(self.cache_tensor, non_blocking=True)
            # The copy reads the memory about to be freed
            synchronize_device(self.device)
            self._released_address = self.cache_tensor.data_ptr()
            self.cache_tensor.untyped_storage().resize_(0)
            return self._host_copy.numel()

    def restore_memory(self) -> bool:
        """Reallocates the memory freed by `release_memory` and copies the cache back into it. Returns whether the cache
        came back at the same address, which captured CUDA graphs rely on. Does nothing and returns True if the cache is
        not released."""
        if self._released_address is None:
            return True
        # Whatever used the memory in between can leave it reserved by the caching allocator in pieces, none of them
        # large enough for the cache: hand them back to the device first
        if hasattr(device_module := torch.get_device_module(), "empty_cache"):
            device_module.empty_cache()
        # A tensor allocated during the pause and still alive can hold the memory the cache needs
        try:
            self.cache_tensor.untyped_storage().resize_(self.cache_tensor.numel())
        except torch.OutOfMemoryError as error:
            raise RuntimeError(
                "Could not allocate the KV cache again after `pause(release_memory=True)`. Free the tensors allocated "
                "during the pause before it ends."
            ) from error
        self.cache_tensor.copy_(self._host_copy, non_blocking=True)
        # The copy runs on the current stream, while the forward may read the cache on the compute stream
        synchronize_device(self.device)
        same_address = self.cache_tensor.data_ptr() == self._released_address
        self._released_address = None
        return same_address

    def get_linear_state_indices(
        self, layer_idx: int, state_idx: int = 0, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the read and write indices of the states of the given layer, one of each per sequence."""
        allocator = self.layer_to_allocator[layer_idx]
        if not isinstance(allocator, LinearAttentionCacheAllocator):
            raise ValueError(f"The allocator for {layer_idx = } is of type {type(allocator).__name__}.")
        return kwargs["read_index"][allocator.index], kwargs["write_index"][allocator.index]

    def get_conv_state(self, layer_idx: int, state_idx: int, kwargs: dict[str, Any]) -> torch.Tensor:
        """Returns the conv state for the given layer and state index and updates the kwargs with the right read and
        write indices."""
        # Retrieve the conv state from the allocator
        allocator = self.layer_to_allocator[layer_idx]
        if not isinstance(allocator, LinearAttentionCacheAllocator):
            raise ValueError(f"The allocator for {layer_idx = } is of type {type(allocator).__name__}.")
        conv_state = allocator.get_conv_state(layer_idx, state_idx)
        # Select the right read and write indices for this allocator
        kwargs["read_index"] = kwargs["read_index"][allocator.index]
        kwargs["write_index"] = kwargs["write_index"][allocator.index]
        # Return the conv state in the shape expected by the conv1d kernel
        return conv_state.transpose(1, 2)

    def get_recurrent_state(self, layer_idx: int, state_idx: int, kwargs: dict[str, Any]) -> torch.Tensor:
        """Returns the recurrent state for the given layer and state index."""
        # Retrieve the recurrent state from the allocator
        allocator = self.layer_to_allocator[layer_idx]
        if not isinstance(allocator, LinearAttentionCacheAllocator):
            raise ValueError(f"The allocator for {layer_idx = } is of type {type(allocator).__name__}.")
        recurrent_state = allocator.get_recurrent_state(layer_idx, state_idx)
        # Select the right read and write indices for this allocator
        kwargs["read_index"] = kwargs["read_index"][allocator.index]
        kwargs["write_index"] = kwargs["write_index"][allocator.index]
        return recurrent_state

    def update_recurrent_state(
        self, recurrent_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kwargs
    ) -> None:
        """Updates the recurrent state for the given layer."""
        allocator = self.layer_to_allocator[layer_idx]
        if not isinstance(allocator, LinearAttentionCacheAllocator):
            raise ValueError(f"The allocator for {layer_idx = } is of type {type(allocator).__name__}.")
        old_recurrent_state = allocator.get_recurrent_state(layer_idx, state_idx)
        write_index = kwargs["write_index"][allocator.index]
        old_recurrent_state.index_copy_(0, write_index.long(), recurrent_states.to(old_recurrent_state.dtype))

    def reset(self) -> None:
        """Frees the cache of all requests and returns all sectors to the global pool."""
        self.free_all_requests(clear_ledgers=True)
        self.pool.reset()

    def prepare_fork_request(
        self, src_state: RequestState, dst_req_ids: list[str], copy_src_and_dst: dict[str, tuple[list[int], list[int]]]
    ) -> list[str]:
        """Forks the cache of the source request into new requests: fully-written blocks are shared when block sharing
        is allowed, the others will be copied. Children are forked in order while the cache has room, and the ids
        actually forked are returned. The caller must handle the remaining ids another way and call perform_cache_copy.
        """
        past_length = src_state.current_len()

        # Count the number of blocks needed for each allocator
        blocks_needed = {
            name: allocator.count_non_shareable_blocks(src_state.request_id, past_length)
            for name, allocator in self.cache_allocators.items()
        }

        # Loop over the destination request ids
        forked_ids = []
        for dest_request_id in dst_req_ids:
            # Check that the child fits, in the same way as can_store_request_tokens but with direct block counts
            # TODO: this could probably be merged with can_store_request_tokens
            sectors_needed = {}
            for name, allocator in self.cache_allocators.items():
                missing_blocks = blocks_needed[name] - self.pool.count_free_blocks(allocator.index)
                if missing_blocks > 0:
                    sectors_needed[name] = ceil(missing_blocks / allocator.blocks_per_sector)
            # Stop here if the child doesn't fit
            if self.pool.num_free_sectors < sum(sectors_needed.values()):
                break
            # Allocate the needed sectors and build the child's block table
            for name, new_sectors in sectors_needed.items():
                for _ in range(new_sectors):
                    self.pool.allocate_sector(self.cache_allocators[name].index)
            for name, allocator in self.cache_allocators.items():
                src_blocks, dst_blocks = allocator.fork_blocks(src_state.request_id, dest_request_id, past_length)
                copy_src_and_dst[name][0].extend(src_blocks)
                copy_src_and_dst[name][1].extend(dst_blocks)
            forked_ids.append(dest_request_id)

        return forked_ids

    def perform_cache_copy(self, copy_src_and_dst: dict[str, tuple[list[int], list[int]]]) -> None:
        """Performs the cache copy for the given source and destination blocks."""
        for name, (src_blocks, dst_blocks) in copy_src_and_dst.items():
            if src_blocks:
                self.cache_allocators[name].copy_blocks(src_blocks, dst_blocks)

    def compute_free_capacity(self, relative: bool = True) -> int | float:
        """Returns the free capacity of the cache in bytes or as a percentage of the total capacity."""
        free_bytes = len(self.pool.free_sectors) * self.bytes_per_sector
        for allocator in self.cache_allocators.values():
            free_bytes += allocator.pool.count_free_blocks(allocator.index) * allocator.bytes_per_block
        return free_bytes / (self.num_sectors * self.bytes_per_sector if relative else 1)

    def fill_block_table(
        self, request_id: str, past_length: int, query_length: int, block_table: torch.Tensor
    ) -> None:
        """Fills each allocator's row of the kernel block table for the given request."""
        for allocator in self.cache_allocators.values():
            allocator.fill_block_table(request_id, past_length, query_length, block_table[allocator.index])

    # DEPRECATED METHODS
    def get_cache_for_block_table(self, layer_idx: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Deprecated method to get the K and V cache views for a block table update. Now baked in "update"."""
        warnings.warn(
            "The get_cache_for_block_table function is deprecated and will be removed in v5.23 .",
            FutureWarning,
            stacklevel=2,
        )
        allocator = self.layer_to_allocator[layer_idx]
        k_cache, v_cache = allocator.get_cache_for_block_table(layer_idx)
        return allocator.index, k_cache, v_cache

    def get_block_table_key(self, flash_attn_with_kvcache_fn: Any) -> str:
        """Deprecated method to get the name of the block table key for the given flash_attn_with_kvcache_fn. The
        function's signature is only inspected once. This is necessary because different version of flash have different
        names for the block table key."""
        warnings.warn(
            "The get_block_table_key function is deprecated and will be removed in v5.23 .",
            FutureWarning,
            stacklevel=2,
        )
        _block_table_key = getattr(self, "_block_table_key", None)
        if _block_table_key is None:
            kwarg_names = inspect.signature(flash_attn_with_kvcache_fn).parameters.keys()
            if "block_table" in kwarg_names:
                self._block_table_key = "block_table"
            elif "page_table" in kwarg_names:
                self._block_table_key = "page_table"
            else:
                raise ValueError(
                    f"flash_attn_with_kvcache_fn does not have a block_table or page_table argument: "
                    f"{inspect.signature(flash_attn_with_kvcache_fn)}"
                )
        return self._block_table_key


class HookedDummyCache:
    def __init__(self) -> None:
        self.hooked = {}
        # No per-layer cache objects: the masks of indexed attention layers look them up
        self.layers = []

    # __________________________________ Update for full, sliding, MLA, ... layers ___________________________________ #
    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, kwargs: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.hooked[layer_idx] = [
            (key_states.shape, key_states.dtype, key_states.device),
            (value_states.shape, value_states.dtype, value_states.device),
        ]
        return key_states, value_states

    def update_compressed_states(
        self, states: torch.Tensor, layer_idx: int, attention_mask: torch.Tensor | None, query_length: int
    ) -> torch.Tensor:
        """The indexer keys of indexed attention layers: the cache allocator sizes them from the config."""
        return states

    # ___________________________________________ Update for linear layers ___________________________________________ #
    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> None:
        """Returns None to exercise the prefill path, which updates the conv states."""
        return None

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> None:
        """Returns None to exercise the prefill path, which updates the recurrent states."""
        return None

    def update_conv_state(
        self, conv_states: torch.Tensor, layer_idx: int, state_idx: int = 0, *, conv_kernel_size: int
    ) -> torch.Tensor:
        # Replace the last dim of the state (the sequence length, that does not matter) with the conv_kernel_size
        conv_state_shape = torch.Size([*conv_states.shape[:-1], conv_kernel_size])
        current_states = self.hooked.get(layer_idx, [None, None])
        current_states[0] = (conv_state_shape, conv_states.dtype, conv_states.device)
        self.hooked[layer_idx] = current_states
        return conv_states

    def update_recurrent_state(
        self, recurrent_states: torch.Tensor, layer_idx: int, state_idx: int = 0
    ) -> torch.Tensor:
        recurrent_state_meta = (recurrent_states.shape, recurrent_states.dtype, recurrent_states.device)
        self.hooked.setdefault(layer_idx, [None, None])[1] = recurrent_state_meta
        return recurrent_states

    # ____________________________________ Misc. methods used by the Cache object ____________________________________ #
    def get_recurrent_states_to_keep(self, layer_idx: int | None = None) -> int:
        return 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return 0

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return query_length, 0


def hook_cached_tensor_meta(
    model: "PreTrainedModel", num_tokens: int
) -> dict[int, list[tuple[torch.Size, torch.dtype, torch.device]]]:
    """Runs a forward pass on a hooked model to get the meta-data of the model's cached tensors."""
    cache = HookedDummyCache()
    # One sequence with the varlen kwargs of a generation step, so attention takes the same path as in generation (e.g.
    # attention sinks under FA2 only run there)
    cu_seq_lens = torch.tensor([0, num_tokens], dtype=torch.int32, device=model.device)
    with torch.no_grad():
        model(
            input_ids=torch.zeros((1, num_tokens), dtype=torch.long, device=model.device),
            position_ids=torch.arange(num_tokens, device=model.device).unsqueeze(0),
            attention_mask=None,
            cache=cache,
            cu_seq_lens_q=cu_seq_lens,
            cu_seq_lens_k=cu_seq_lens,
            max_length_q=num_tokens,
            max_length_k=num_tokens,
        )
    # [scratch] Mamba layers keep their SSM state in the model's dtype, as vLLM does: in float32, the 4 MiB state per layer
    # and request of Granite-4.0-H-Small lets about 50 requests fit next to its weights on an H100
    for module in model.modules():
        layer_idx = getattr(module, "layer_idx", None)
        if hasattr(module, "ssm_state_size") and layer_idx in cache.hooked:
            shape, _, device = cache.hooked[layer_idx][1]
            cache.hooked[layer_idx][1] = (shape, model.dtype, device)
    return cache.hooked
