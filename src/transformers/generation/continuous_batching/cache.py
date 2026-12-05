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
import warnings
import os
from math import ceil, lcm
from time import perf_counter
from typing import Any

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
    MLACacheAllocator,
    LinearAttentionCacheAllocator,
    SlidingAttentionCacheAllocator,
    StateSpec,
)
from .cache_allocators.compressed_latents import mla_block_table_enabled
from .cache_allocators.cache_allocator import compute_block_hash
from .distributed import DistributedHelper
from .requests import RequestState, RequestStatus
from .utils import (
    find_head_dim,
    find_num_key_value_heads,
    get_device_and_memory_breakdown,
    logger,
    proto_no_mask,
)


# WP train (prototype): `release_memory` keeps on the host only the byte ranges of the blocks in use
_RELEASE_LIVE_ONLY = os.environ.get("CB_RELEASE_LIVE_ONLY", "0") == "1"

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

# PROTOTYPES of the engine work package (bench only), see PagedAttentionMemoryHandler. Unset, both follow the model:
# on for the attention that reads MLA latents in place (below), off otherwise
_PROTO_NO_READBACK_BUDGET = os.environ.get("CB_PROTO_NO_READBACK_BUDGET")
_PROTO_VARLEN_PEAK_GB = os.environ.get("CB_PROTO_VARLEN_PEAK_GB")


def _reads_latents_in_place(config) -> bool:
    """[scratch] DeepSeek-V2 / V3's absorbed attention (PROTO_MLA_ABSORB) and GLM-5's sparse path attend on the cached
    latents in place: no cache token is ever expanded to per-head keys and values. Budgeting that expansion for every
    cache token held DeepSeek-V3.1 (B300 TP4) to 16.75 GiB of cache with 61 GiB left free: long prompts went in waves
    of ~30 sequences (TTFT p50 16.2 s); budgeted as read in place, 49.3 GiB holds all 64 (8.5 s), 440 -> 587 tok/s."""
    model_type = getattr(config, "model_type", None)
    if model_type in ("deepseek_v2", "deepseek_v3"):
        return os.environ.get("PROTO_MLA_ABSORB", "1") == "1"
    return model_type == "glm_moe_dsa"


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
        device: torch.device | str,
        distributed_helper: DistributedHelper,
        dtype: torch.dtype = torch.float16,
        model_supports_logits_to_keep: bool = False,
        do_sample: bool = False,
        cache_states: dict[int, list[StateSpec]] | None = None,
    ) -> None:
        """Initialize a paged attention cache for efficient memory usage. Also turns in prefix sharing if the model has
        only full attention layers.

        Args:
            config: Model configuration
            continuous_batching_config: Continuous batching configuration containing cache parameters
            device: Device for the cache tensors
            distributed_helper: TP-aware helper. Used to dispatch attention heads and ensure coherent cache size
            dtype: Data type of the activation and the cache (for now, these are the same)
            model_supports_logits_to_keep: When True, memory sizing charges the LM head peak per request instead of
                per batch token, since the model slices hidden states before the LM head
            do_sample: Whether next tokens are sampled, which holds more fp32 copies of the logits at once than argmax
            cache_states: The shape and dtype of the per-request states of each linear attention layer,
                by layer index, as the layers declare them through `cache_states`
        """
        self.config = config
        self.dtype = dtype
        self.device = device
        self.max_blocks_per_request = continuous_batching_config.max_blocks_per_request or 0  # if not resolved, off

        # If the KV heads are TP'ed, each KV head is dispatched to a different GPU, so the effective number of KV heads
        # per GPU is simply divided by the TP size. We need to solve this before we can construct the cache allocators.
        num_key_value_heads = find_num_key_value_heads(config)
        kv_tp_size = 1
        if distributed_helper.tp_size > 1 and distributed_helper.are_kv_heads_tp_ed():
            if num_key_value_heads % distributed_helper.tp_size != 0:
                raise ValueError(
                    f"Number of key value heads {num_key_value_heads} must be divisible by tensor parallel size "
                    f"{distributed_helper.tp_size}."
                )
            kv_tp_size = distributed_helper.tp_size
            num_key_value_heads //= kv_tp_size

        # Construct the necessary cache allocator for each attention type
        self.cache_allocators: dict[str, CacheAllocator] = {}
        self.layer_to_allocator: dict[int, CacheAllocator] = {}
        # The linear attention allocator comes last: its blocks are sized to a multiple of the other allocators'
        # blocks, which keeps the sectors (the LCM of all block sizes) small
        layer_groups = group_layers_by_attn_type(config)
        linear_layers = layer_groups.pop(LINEAR_ATTENTION, None)
        for attn_type, layer_indices in layer_groups.items():
            # Create the allocator and register it by name and layers indices
            allocator = self._create_allocator(
                continuous_batching_config, attn_type, len(self.cache_allocators), layer_indices, num_key_value_heads
            )
            self.cache_allocators[attn_type] = allocator
            self.layer_to_allocator = self.layer_to_allocator | dict.fromkeys(layer_indices, allocator)
        if linear_layers is not None:
            states = self._get_cache_states(linear_layers, cache_states or {})
            block_alignment = lcm(*(ca.bytes_per_block for ca in self.cache_allocators.values()), 128)
            linear_kwargs = {
                "num_key_value_heads": num_key_value_heads,
                "config": config,
                "cache_dtype": self.dtype,
                "page_size": continuous_batching_config.page_size,
                "allow_block_sharing": continuous_batching_config.allow_block_sharing,
                "states": states,
                "block_alignment": block_alignment,
            }
            self._add_cache_allocator(LINEAR_ATTENTION, linear_layers, linear_kwargs)

        # To have the maximal granularity while ensuring alignment for all cache allocators, we compute the LCM of all
        # cache allocator block sizes AND a default alignment of 128 bytes
        self.bytes_per_sector = lcm(*(ca.bytes_per_block for ca in self.cache_allocators.values()), 128)

        # We plan for the "worst" sector, ie. the one with the most tokens and so the biggest index tensor
        self.tokens_per_sector = max(
            (self.bytes_per_sector // ca.bytes_per_block) * ca.tokens_per_page for ca in self.cache_allocators.values()
        )
        # Bytes of one cache block (page_size tokens of KV for every layer of the model), used to convert the num_blocks
        # config attribute to and from bytes
        bytes_per_block = sum(ca.bytes_per_block for ca in self.cache_allocators.values())

        max_batch_tokens, num_sectors = PagedAttentionMemoryHandler(
            config=config,
            cb_config=continuous_batching_config,
            dtype=self.dtype,
            bytes_per_sector=self.bytes_per_sector,
            tokens_per_sector=self.tokens_per_sector,
            bytes_per_block=bytes_per_block,
            attn_types=list(self.cache_allocators.keys()),
            model_supports_logits_to_keep=model_supports_logits_to_keep,
            kv_tp_size=kv_tp_size,
            do_sample=do_sample,
        ).infer_max_batch_tokens_and_num_sectors()

        # For TP, align max_batch_tokens and num_blocks to the minimal value across the TP group
        if distributed_helper.tp_size > 1:
            sync = torch.tensor([max_batch_tokens, num_sectors], device=self.device, dtype=torch.int64)
            distributed_helper.tp_all_reduce_min(sync)
            max_batch_tokens, num_sectors = int(sync[0].item()), int(sync[1].item())
        # Add the inferred attributes to the class
        self.max_batch_tokens, self.num_sectors = max_batch_tokens, num_sectors
        mb_per_sector = self.bytes_per_sector // 1024**2
        logger.info(f"Paged cache initialized: {self.max_batch_tokens = }, {self.num_sectors = }, {mb_per_sector = }")

        # TODO: could be reduced to 1 trash sector under certain hit / miss conditions
        # The cache holds two trash sectors followed by the data sectors. The trash sectors are never allocated.
        non_trash_bytes = self.num_sectors * self.bytes_per_sector
        trash_bytes = 2 * self.bytes_per_sector
        self._vmm = None
        self._pause_detail: dict = {}  # [scratch, gap4 pause] timings of the last release / restore
        if os.environ.get("CB_CACHE_VMM", "0") == "1":
            # [scratch, gap4 pause] a fixed virtual address range, mapped chunk by chunk (see `_proto_vmm.py`)
            from ._proto_vmm import VmmBuffer

            chunk_bytes = int(float(os.environ.get("CB_CACHE_VMM_CHUNK_MIB", 64)) * 2**20)
            self._vmm = VmmBuffer(non_trash_bytes + trash_bytes, torch.device(self.device), chunk_bytes)
            self.cache_tensor = self._vmm.make_tensor().zero_()
        else:
            self.cache_tensor = torch.zeros(non_trash_bytes + trash_bytes, dtype=torch.uint8, device=self.device)
        self._host_copy: torch.Tensor | None = None  # where the cache waits while it is released, see release_memory
        # Cache pool, which keeps track of the free sectors and their allocation
        self.pool = CachePool(self.num_sectors, len(self.cache_allocators))
        # Distribute the cache across all allocators
        for allocator in self.cache_allocators.values():
            allocator.register_cache_tensor(self.bytes_per_sector, non_trash_bytes, self.cache_tensor, self.pool)

        # Block and prefix sharing
        self.allow_block_sharing = continuous_batching_config.allow_block_sharing
        allocators_can_share = all(ca.use_block_sharing for ca in self.cache_allocators.values())
        self.use_prefix_sharing = allocators_can_share and self.allow_block_sharing

        # Helper attribute: the cache capacity expressed in whole-model blocks
        self.num_blocks = non_trash_bytes // bytes_per_block
        # Helper attributes for the scheduler
        self.read_cache_limit = self._infer_read_cache_limit()
        self.max_decode_fast_path_length = self._infer_max_decode_fast_path_length()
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
            self.max_decode_fast_path_length = self._infer_max_decode_fast_path_length()
        # Helper attribute for the input/output classes
        self.max_tokens_read = max(ca.tokens_per_page * ca.num_blocks for ca in self.cache_allocators.values())

    def _create_allocator(
        self,
        continuous_batching_config: ContinuousBatchingConfig,
        attn_type: str,
        index: int,
        layer_indices: list[int],
        num_key_value_heads: int,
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
            num_key_value_heads=num_key_value_heads,
            config=self.config,
            cache_dtype=self.dtype,
            page_size=continuous_batching_config.page_size,
            allow_block_sharing=continuous_batching_config.allow_block_sharing,
        )
        return allocator
    @staticmethod
    def _get_cache_states(layer_indices: list[int], cache_states: dict[int, list[StateSpec]]) -> list[StateSpec]:
        """The states the linear attention layers declare, which have to be the same for all of them since the
        allocator gives every layer the same page."""
        states = []
        for layer_idx in layer_indices:
            if layer_idx not in cache_states:
                raise ValueError(
                    f"Layer {layer_idx} is a linear attention layer that declares no states: continuous batching "
                    "supports the linear attention layers that declare their per-request states through "
                    "`cache_states`, like the gated delta net of Qwen3-Next."
                )
            states.append(cache_states[layer_idx])
        if any(layer_states != states[0] for layer_states in states):
            raise ValueError(f"The linear attention layers declare different states: {states}")
        return states[0]

    def _add_cache_allocator(self, attn_type: str, layer_indices: list[int], ca_kwargs: dict[str, Any]) -> None:
        """Creates the allocator of an attention type and registers it by name and layer indices."""
        index = len(self.cache_allocators)
        allocator = ATTN_TYPE_TO_ALLOCATOR[attn_type](index=index, layer_indices=layer_indices, **ca_kwargs)
        self.cache_allocators[attn_type] = allocator
        self.layer_to_allocator = self.layer_to_allocator | dict.fromkeys(layer_indices, allocator)

    def _infer_read_cache_limit(self) -> int | None:
        """The maximum number of tokens that can be read from the cache for a single request."""
        # There is only a limit if there are only sliding window attention layers: then the limit is the sliding window
        allocators = list(self.cache_allocators.keys())
        if allocators == [SLIDING_ATTENTION]:
            return self.cache_allocators[SLIDING_ATTENTION].sliding_window  # type: ignore
        return None

    def _infer_max_decode_fast_path_length(self) -> int:
        """Infers the maximum length of a request for it to be eligible for the decode fast path. If any of the
        attention type doesn't support block tables, the fast path is not available."""
        if not all(ca.supports_block_table for ca in self.cache_allocators.values()):
            return 0
        acc = float("inf")
        for allocator in self.cache_allocators.values():
            # An allocator indexing by sequence holds one block per request whatever its length
            if not allocator.indexes_by_sequence:
                acc = min(acc, allocator.tokens_per_page * self.max_blocks_per_request)
        return int(acc)

    def _infer_use_varlen_block_table(self) -> bool:
        """Every step (prefill, mixed, decode) goes through the block table when the paged kernels take varlen queries:
        FA3's `flash_attn_with_kvcache` does (`cu_seqlens_q`), and FA2's and FA4's `flash_attn_varlen_func` do with a
        block table, once the new K/V are in the pages."""
        return self.max_decode_fast_path_length > 0 and is_flash_attention_requested(self.config, version=[2, 3, 4])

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

    def _live_byte_ranges(self) -> list[tuple[int, int]]:
        """Byte ranges of the cache tensor that hold blocks in use, adjacent ranges merged. Left out: the two trash
        sectors (the read trash is zeros, the write trash is never read), free sectors and the free blocks of allocated
        sectors. Block `b` of an allocator spans bytes `[b, b + 1) * bytes_per_block` of the tensor, sector `s` spans
        `[s, s + 1) * bytes_per_sector`."""
        free = [(0, 2 * self.bytes_per_sector)]
        free += [(s * self.bytes_per_sector, (s + 1) * self.bytes_per_sector) for s in self.pool.free_sectors]
        for allocator in self.cache_allocators.values():
            size = allocator.bytes_per_block
            for leaves in self.pool._free_blocks[allocator.index].trees.values():
                free += [(leaf * size, (leaf + 1) * size) for leaf in leaves]
        keep, start = [], 0
        for free_start, free_end in sorted(free):
            if free_start > start:
                keep.append((start, free_start))
            start = max(start, free_end)
        if start < self.cache_tensor.numel():
            keep.append((start, self.cache_tensor.numel()))
        return keep

    def release_memory(self, nbytes: int | None = None) -> int:
        """Copies the cache tensor to host memory and frees its GPU memory, returning the number of bytes released.
        The tensor and every view of it stay valid objects and the requests keep their blocks, but nothing may read or
        write the cache until `restore_memory` copies it back."""
        if self._vmm is not None:
            # [scratch, gap4 pause] the chunks holding blocks in use stay mapped where they are, the others go back to
            # the device. Prefix-only blocks are dropped first, as with CB_RELEASE_LIVE_ONLY
            t0 = perf_counter()
            self.evict_cached_blocks()
            chunk = self._vmm.chunk
            keep = set()
            live = 0
            for begin, end in self._live_byte_ranges():
                keep.update(range(begin // chunk, (end - 1) // chunk + 1))
                live += end - begin
            t1 = perf_counter()
            torch.accelerator.synchronize()  # nothing in flight may touch a chunk once it is unmapped
            t2 = perf_counter()
            self._released_address = self.cache_tensor.data_ptr()
            free_chunks = [i for i in range(self._vmm.num_chunks) if i not in keep]
            if nbytes is not None:
                # [scratch, gap4 pause] only what the caller asks for, from the start of the cache (the pool hands out
                # sectors from the end): unmapping and mapping cost ~1.5 ms per GiB, whatever the chunk size
                free_chunks = free_chunks[: -(-nbytes // chunk)]
            freed = self._vmm.unmap_chunks(free_chunks)
            self._pause_detail = {"live_gib": round(live / 2**30, 3), "kept_chunks": len(keep), "chunks": self._vmm.num_chunks,
                                  "ranges_s": round(t1 - t0, 4), "sync_s": round(t2 - t1, 4), "unmap_s": round(perf_counter() - t2, 4)}
            return freed
        if _RELEASE_LIVE_ONLY:
            # WP train: only the blocks in use go to the host, so host memory follows the requests in flight instead
            # of the cache size (the whole cache, pinned, is 139 GiB per rank on GLM-5.3 at TP8). Prefix-only blocks
            # are dropped first: after a weight update they are stale anyway.
            self.evict_cached_blocks()
            ranges = self._live_byte_ranges()
            nbytes = sum(end - begin for begin, end in ranges)
            if self._host_copy is None or self._host_copy.numel() < nbytes:
                # pinning is slow (2-6 GB/s): grow with headroom so a slowly growing set of requests re-pins rarely
                self._host_copy = None
                self._host_copy = torch.empty(int(nbytes * 1.25) + 1, dtype=torch.uint8, pin_memory=True)
            offset = 0
            for begin, end in ranges:
                self._host_copy[offset : offset + end - begin].copy_(self.cache_tensor[begin:end], non_blocking=True)
                offset += end - begin
            self._live_ranges, self._host_live_bytes = ranges, nbytes
            torch.accelerator.synchronize()
            self._pause_detail = {"live_gib": round(nbytes / 2**30, 3)}
            self._released_address = self.cache_tensor.data_ptr()
            self.cache_tensor.untyped_storage().resize_(0)
            return self.cache_tensor.numel()
        if self._host_copy is None:
            self._host_copy = torch.empty(self.cache_tensor.numel(), dtype=torch.uint8, pin_memory=True)
        self._host_copy.copy_(self.cache_tensor, non_blocking=True)
        # The copy reads the memory about to be freed
        torch.accelerator.synchronize()
        self._released_address = self.cache_tensor.data_ptr()
        self.cache_tensor.untyped_storage().resize_(0)
        return self._host_copy.numel()

    def restore_memory(self) -> bool:
        """Reallocates the memory freed by `release_memory` and copies the cache back into it. Returns whether the cache
        came back at the same address, which captured CUDA graphs rely on."""
        # Whatever used the memory in between can leave it reserved by the caching allocator in pieces, none of them
        # large enough for the cache: hand them back to the device first
        t0 = perf_counter()
        # [scratch, gap4 pause] CB_RESTORE_KEEP_CACHED=1: no empty_cache here. The cache's old segment is still reserved
        # by the caching allocator, so once the caller freed what it allocated the cache gets it back (same address, no
        # cudaFree / cudaMalloc, ~6 ms/GiB at TP8 as the ranks' driver calls serialize); if something the caller kept
        # sits in it, the allocator takes new memory, and frees its unused cached segments first if it runs out
        keep_cached = os.environ.get("CB_RESTORE_KEEP_CACHED", "0") == "1"
        if not keep_cached and hasattr(device_module := torch.get_device_module(), "empty_cache"):
            device_module.empty_cache()
        t1 = perf_counter()
        if self._vmm is not None:
            # [scratch, gap4 pause] new physical memory at the same addresses, zeroed as the cache was created (the
            # read trash must be zeros, and no bytes of the caller's use of the memory may sit in the cache). With
            # CB_RESTORE_KEEP_CACHED=1 the caller's cached segments are only handed back if the device runs short
            chunks = self._vmm.unmapped_chunks()
            try:
                self._vmm.map_chunks(chunks)
            except RuntimeError:
                if not keep_cached:
                    raise
                torch.get_device_module().empty_cache()
                self._vmm.map_chunks(self._vmm.unmapped_chunks())
            t2 = perf_counter()
            runs = []  # [first, last + 1) runs of consecutive chunks, one memset each
            for i in chunks:
                if runs and runs[-1][1] == i:
                    runs[-1][1] = i + 1
                else:
                    runs.append([i, i + 1])
            chunk, numel = self._vmm.chunk, self.cache_tensor.numel()
            for first, end in runs:
                self.cache_tensor[first * chunk : min(end * chunk, numel)].zero_()
            torch.accelerator.synchronize()
            self._pause_detail.update({"empty_cache_s": round(t1 - t0, 4), "map_s": round(t2 - t1, 4),
                                       "zero_s": round(perf_counter() - t2, 4), "mapped_chunks": len(chunks)})
            return True
        self.cache_tensor.untyped_storage().resize_(self.cache_tensor.numel())
        if _RELEASE_LIVE_ONLY:
            # what was not kept comes back as zeros, as the cache was created: the read trash must be zeros, and no
            # bytes left by the caller's use of the memory (NaN patterns included) sit in rows a kernel may mask out
            t2 = perf_counter()
            self.cache_tensor.zero_()
            offset = 0
            for begin, end in self._live_ranges:
                self.cache_tensor[begin:end].copy_(self._host_copy[offset : offset + end - begin], non_blocking=True)
                offset += end - begin
            torch.accelerator.synchronize()
            self._pause_detail.update({"empty_cache_s": round(t1 - t0, 4), "alloc_s": round(t2 - t1, 4),
                                       "zero_copy_s": round(perf_counter() - t2, 4)})
            return self.cache_tensor.data_ptr() == self._released_address
        self.cache_tensor.copy_(self._host_copy, non_blocking=True)
        # The generation loop reads the cache on its own stream
        torch.accelerator.synchronize()
        return self.cache_tensor.data_ptr() == self._released_address

    def invalidate_prefix_cache(self) -> None:
        """WP train: the weights changed. Blocks kept only for prefix sharing go back to the pool, and the hash chains
        of new requests start from a new root, so they never match a block computed with the old weights (requests in
        flight keep their blocks and keep sharing among themselves)."""
        self.evict_cached_blocks()
        for allocator in self.cache_allocators.values():
            allocator.ledger.epoch += 1
    @torch.compiler.disable  # does not play well with the views of the cache tensor
    def read_cache_states(self, layer_idx: int, kwargs: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        """Reads the states of the batch's sequences for a linear attention layer, in batch order and in the order the
        layer declares them, each of shape [num_sequences, *shape]. A sequence with no past reads zeros, from the
        read trash block."""
        allocator: LinearAttentionCacheAllocator = self.layer_to_allocator[layer_idx]  # type: ignore
        index = self._linear_attention_state_index(allocator, kwargs, write=False)
        return tuple(view[index] for view in allocator.state_views(layer_idx))

    @torch.compiler.disable  # does not play well with the views of the cache tensor
    def write_cache_states(self, layer_idx: int, states: tuple[torch.Tensor, ...], kwargs: dict[str, Any]) -> None:
        """Writes the states of the batch's sequences for a linear attention layer, given in batch order and in the
        order the layer declares them. Padding sequences write to the write trash block."""
        allocator: LinearAttentionCacheAllocator = self.layer_to_allocator[layer_idx]  # type: ignore
        index = self._linear_attention_state_index(allocator, kwargs, write=True)
        for view, state in zip(allocator.state_views(layer_idx), states):
            view.index_copy_(0, index, state.to(view.dtype))

    @staticmethod
    def _linear_attention_state_index(allocator: CacheAllocator, kwargs: dict[str, Any], write: bool) -> torch.Tensor:
        """The block holding each sequence's states. On the decode fast path it comes from the block table, whose
        padding rows hold -1 and are sent to the trash blocks; otherwise it is the allocator's read or write index."""
        block_table = kwargs.get("block_table")
        if block_table is None:
            return kwargs["write_index" if write else "read_index"][allocator.index]
        index = block_table[allocator.index][:, 0].to(torch.int64)
        trash_index = allocator.write_trash_index if write else allocator.read_trash_index
        index = torch.where(index < 0, trash_index, index)
        # [scratch] With varlen block tables, prompts go through the block table too: a sequence with no past reads
        # zeros from the read trash, not its new block, which still holds the states of the block's previous owner
        if not write and "cache_seqlens" in kwargs:
            index = torch.where(kwargs["cache_seqlens"] == 0, trash_index, index)
        return index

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


# TODO: can we get rid of this class?
class PagedAttentionMemoryHandler:
    """Determines the max batch tokens (M) and number of cache sectors (S) for the paged attention cache, given the
    available GPU memory.

    M is fixed upfront: it comes from the config, or defaults to 8192. Every input tensor (IO buffers and activation
    peaks) scales linearly with M, so the memory they occupy is then known, and the rest of the available memory is
    turned into cache sectors. Each sector costs its cache bytes plus the linear per-cache-token tensors it entails
    (cache reads and read indices). The attention masks, which depend on both M and S, are planned for last: once S
    is decided, we remove as many sectors as needed to pay for them.
    """

    _default_max_batch_tokens = 8192

    def __init__(
        self,
        config: PreTrainedConfig,
        cb_config: ContinuousBatchingConfig,
        dtype: torch.dtype,
        bytes_per_sector: int,
        tokens_per_sector: int,
        bytes_per_block: int,
        attn_types: list[str],
        model_supports_logits_to_keep: bool = False,
        kv_tp_size: int = 1,
        do_sample: bool = False,
    ) -> None:
        """Initialize the memory handler with the model configuration, the continuous batching configuration, the data
        type of the activation and the cache, the sector geometry computed by the PagedAttentionCache, and the tensor
        parallel size the attention heads are sharded over (1 when they are not)."""
        self.config = config
        self.cb_config = cb_config
        self.cache_dtype = dtype
        self.activation_dtype = dtype
        self.model_supports_logits_to_keep = model_supports_logits_to_keep
        self.do_sample = do_sample

        self.bytes_per_sector = bytes_per_sector
        self.tokens_per_sector = tokens_per_sector
        self.bytes_per_block = bytes_per_block
        self.trash_bytes = 2 * bytes_per_sector  # the two trash sectors at the start of the cache tensor
        self.num_groups = len(attn_types)

        # Under tensor parallelism each rank holds 1 / tp_size of the heads, in the cache and in the activations.
        # TODO: Add `q_tp_size` for Q heads only. Current code is ok because if KV heads use TP, so do Q heads.
        self.num_attention_heads = self.config.num_attention_heads // kv_tp_size
        self.num_key_value_heads = find_num_key_value_heads(self.config) // kv_tp_size
        # Flash reads GQA heads natively, but eager/sdpa repeat KV heads to num_attention_heads while V is in VRAM
        if is_flash_attention_requested(self.config):
            self.num_attention_masks = 0
            self.kv_heads_at_peak = 2 * self.num_key_value_heads
        elif proto_no_mask(self.config):  # PROTOTYPE: no mask allocated for MLA models
            self.num_attention_masks = 0
            self.kv_heads_at_peak = 2 * self.num_attention_heads + self.num_key_value_heads
        else:
            # TODO: when we generalize to allow for block-attn, we can use `num_attention_masks=len(set(attn_types))`
            self.num_attention_masks = 2 if SLIDING_ATTENTION in attn_types else 1
            self.kv_heads_at_peak = 2 * self.num_attention_heads + self.num_key_value_heads  # repeated KV + V

        if cb_config.max_blocks_per_request is None:
            self.max_blocks_per_request = cb_config.fallback_max_blocks_per_request
        else:
            self.max_blocks_per_request = cb_config.max_blocks_per_request

        # This is the number of output rows for the output_ids tensor
        self.num_output_rows = 2 if cb_config.return_logprobs else 1
        # This account for the set of 2 IOs if async batching is used
        self.io_multiplier = 2 if cb_config.use_async_batching else 1
        self.available_memory = self.get_available_memory()

    @property
    def kv_numel_at_peak(self) -> int:
        """The number of elements one token takes in the key and value states at the attention peak."""
        config = self.config
        if getattr(config, "kv_lora_rank", None) is None:
            return self.kv_heads_at_peak * find_head_dim(config)
        # PROTOTYPE (CB_PROTO_NO_READBACK_BUDGET=1): the prototype attention reads the latents in place, so the only
        # per-token read-back left is the indexer key of the packed context on varlen batches, one layer at a time
        no_readback = _PROTO_NO_READBACK_BUDGET == "1" if _PROTO_NO_READBACK_BUDGET else _reads_latents_in_place(config)
        if no_readback:
            return getattr(config, "index_head_dim", 0)
        # MLA layers read two latents back from the cache and expand them to heads: the projected keys and values,
        # the keys completed with their rotated part and, for flash, the values padded to the key head dimension
        qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        expanded_dim = config.qk_nope_head_dim + config.v_head_dim + qk_head_dim
        if is_flash_attention_requested(config) and config.v_head_dim != qk_head_dim:
            expanded_dim += qk_head_dim
        # Indexed MLA layers also read back the indexer key of each token
        index_head_dim = getattr(config, "index_head_dim", 0)
        return (
            config.kv_lora_rank + config.qk_rope_head_dim + index_head_dim + self.num_attention_heads * expanded_dim
        )

    @property
    def bytes_per_batch_token(self) -> int:
        """The memory cost of one batch token: its share of the IO tensors plus the largest activation peak, which is
        either the LM head peak (hidden states turned into fp32 logits), the attention peak (hidden states, query
        projection and new key / value states) or, for MoE models, the experts peak (top-k copies of the hidden
        states)."""
        i = torch.int32.itemsize
        a = self.activation_dtype.itemsize
        head_dim = find_head_dim(self.config)

        # Only one activation peak is live at a time, so we reserve for the largest
        if self.model_supports_logits_to_keep:  # turns the memory cost constant thanks to slicing
            lm_head_peak = 0
        else:
            lm_head_peak = self.config.hidden_size * a + self.config.vocab_size * torch.float32.itemsize
        attention_peak = a * (
            self.config.hidden_size  # hidden states, shape [M, hidden_size]
            + self.num_attention_heads * head_dim  # query projection, shape [M, num_heads * head_dim]
            + 2 * self.num_key_value_heads * head_dim  # new K and V states
            + self.kv_numel_at_peak  # their copy in the K and V read back from the cache # TODO: optimize
        )
        # The grouped_mm experts hold four [M * top_k, hidden_size] tensors at their peak: the gathered inputs, the
        # down projection output, its weighted copy and that copy put back in token order
        num_experts_per_tok = getattr(self.config, "num_experts_per_tok", None)
        experts_peak = 4 * num_experts_per_tok * self.config.hidden_size * a if num_experts_per_tok else 0
        io_bytes = self.io_multiplier * (
            8 * i  # bulk_input: [8, M] int32, packed as 8 rows
            + self.num_output_rows * i  # output_ids: [num_output_rows, M] int32
            + self.num_groups * self.max_blocks_per_request * i  # block_table (zero when fast-decode is off)
            + self.num_groups * 8  # write_index: [num_groups, M] int64
            + self.num_groups * 8  # read_index: [num_groups, N + M] (M part, int64)
        )
        return max(lm_head_peak, attention_peak, experts_peak) + io_bytes

    @property
    def bytes_per_cache_token(self) -> int:
        """The memory cost of one readable cache token beside the cache itself: the old key and value states read from
        the cache at the attention peak, plus its share of the read indices."""
        kv_read_bytes = self.kv_numel_at_peak * self.activation_dtype.itemsize
        read_index_bytes = self.io_multiplier * self.num_groups * 8  # read_index: [num_groups, N + M] (N part, int64)
        return kv_read_bytes + read_index_bytes

    @property
    def bytes_per_cache_sector(self) -> int:
        """The total memory cost of one cache sector: the sector itself plus the per-cache-token tensors it entails."""
        return self.bytes_per_sector + self.tokens_per_sector * self.bytes_per_cache_token

    @property
    def fixed_overhead_bytes(self) -> int:
        """Reservations that scale with neither batch tokens nor cache size: the trash sectors and, when the model
        slices hidden states with logits_to_keep, the LM head and sampling peak of the per-request logit rows."""
        overhead = self.trash_bytes
        # PROTOTYPE (CB_PROTO_VARLEN_PEAK_GB=<float>): explicit reservation for the transient peak of the largest varlen
        # (prefill) forward and its graph pool, which the read-back term used to cover by accident
        # (8 GB by default where the read-back is not budgeted: the peak of an 8,192-token DeepSeek-V3.1 / GLM-5.3 prompt)
        varlen_peak_gb = float(_PROTO_VARLEN_PEAK_GB) if _PROTO_VARLEN_PEAK_GB else 8.0 * _reads_latents_in_place(self.config)
        overhead += int(varlen_peak_gb * 1024**3)
        if self.model_supports_logits_to_keep:
            a = self.activation_dtype.itemsize
            f = torch.float32.itemsize
            # 1024 mirrors FALLBACK_DEFAULTS["max_requests_per_batch"] in initialization.py (import would be circular)
            max_logit_rows = self.cb_config.max_requests_per_batch or 1024
            # Per logit row, the peak is either the cast to fp32 (the logits are live in both dtypes) or the fp32 copies
            # the sampler holds at once: the logits, their softmax when sampling or returning logprobs, and the noise
            # torch.multinomial draws when sampling
            num_fp32_copies = 3 if self.do_sample else 2 if self.cb_config.return_logprobs else 1
            overhead += max_logit_rows * self.config.vocab_size * max(a + f, num_fp32_copies * f)
        return overhead

    def attention_mask_bytes(self, max_batch_tokens: int, num_sectors: int) -> int:
        """The memory cost of the attention masks, of shape [1, 1, M, N + M], for given M and number of sectors."""
        num_readable_tokens = num_sectors * self.tokens_per_sector
        mask_numel = max_batch_tokens * (num_readable_tokens + max_batch_tokens)
        return self.io_multiplier * self.num_attention_masks * self.activation_dtype.itemsize * mask_numel

    def get_available_memory(self) -> int:
        """Calculate available GPU memory for cache allocation in bytes, accounting for the maximum memory percent limit
        fixed by the continuous batching config."""
        _, total, reserved, allocated = get_device_and_memory_breakdown()
        available_memory = total - max(allocated, reserved)
        available_memory = int(available_memory * self.cb_config.max_memory_percent)  # type: ignore
        logger.info(f"Memory available for cache allocation: {available_memory // 1024**2} MB")
        return available_memory

    def num_sectors_from_config(self) -> int | None:
        """Converts the `num_blocks` config attribute into a number of sectors. `num_blocks` is a capacity target:
        the number of whole-model blocks of `page_size` tokens the cache should be able to hold."""
        if self.cb_config.num_blocks is None:
            return None
        target_bytes = self.cb_config.num_blocks * self.bytes_per_block
        return max(1, ceil(target_bytes / self.bytes_per_sector))

    def infer_max_batch_tokens_and_num_sectors(self) -> tuple[int, int]:
        """Infers max_batch_tokens and num_sectors based on the available memory. Max batch tokens comes from the
        config or a default of 8192. Unless the number of sectors is also fixed by the config, the memory left once
        the M-proportional tensors are paid for becomes cache sectors, minus the sectors removed to pay for the
        attention masks."""
        max_batch_tokens = self.cb_config.max_batch_tokens
        if max_batch_tokens is None:
            max_batch_tokens = self._default_max_batch_tokens

        num_sectors = self.num_sectors_from_config()
        if num_sectors is None:
            # Memory left for the cache once the M-proportional tensors and the fixed overhead are paid for
            cache_memory = self.available_memory - self.fixed_overhead_bytes
            cache_memory -= max_batch_tokens * self.bytes_per_batch_token
            num_sectors = cache_memory // self.bytes_per_cache_sector
            # Plan for the attention masks by removing sectors: each removed sector frees its own cost and also
            # shrinks the masks, so the removal denominator includes both and the sizing stays one-shot.
            mask_bytes = self.attention_mask_bytes(max_batch_tokens, num_sectors)
            mask_bytes_per_sector = self.attention_mask_bytes(max_batch_tokens, num_sectors + 1) - mask_bytes
            num_sectors -= ceil(mask_bytes / (self.bytes_per_cache_sector + mask_bytes_per_sector))

        return self._check_footprint(max_batch_tokens, num_sectors)

    def _check_footprint(self, max_batch_tokens: int, num_sectors: int) -> tuple[int, int]:
        """Checks if the footprint of the cache is within the available memory."""
        memory_footprint = self.compute_memory_footprint(max_batch_tokens, num_sectors)
        if memory_footprint > self.available_memory:
            raise MemoryError(
                f"Memory footprint {memory_footprint} is more than available memory {self.available_memory}"
            )
        if max_batch_tokens <= 0 or num_sectors <= 0:
            raise ValueError(f"Invalid values: {max_batch_tokens = }, {num_sectors = }")
        return max_batch_tokens, num_sectors

    def compute_memory_footprint(self, max_batch_tokens: int, num_sectors: int) -> int:
        """Computes the memory footprint of the cache and every tensor that scales with it, as the exact inverse of
        the sizing performed in infer_max_batch_tokens_and_num_sectors."""
        return (
            self.fixed_overhead_bytes
            + max_batch_tokens * self.bytes_per_batch_token
            + num_sectors * self.bytes_per_cache_sector
            + self.attention_mask_bytes(max_batch_tokens, num_sectors)
        )
