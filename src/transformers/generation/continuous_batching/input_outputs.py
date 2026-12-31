# Copyright 2026 The HuggingFace Inc. team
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
import warnings
from functools import partial
from itertools import repeat
from typing import NotRequired, TypedDict

import numpy as np
import torch

from transformers.configuration_utils import PretrainedConfig
from transformers.generation.configuration_utils import ContinuousBatchingConfig

from ...utils import get_available_devices
from .cache import PagedAttentionCache
from .cache_allocators import FULL_ATTENTION, SLIDING_ATTENTION
from .cb_logits_processors import ContinuousBatchingLogitsProcessorList
from .requests import TMP_TOKEN_ID, FutureRequestState, MultimodalPrompt, ScheduledBatch
from .utils import (
    CudaGraphBuffer,
    aligned_divide,
    attn_mask_is_needed,
    build_attention_mask,
    create_device_stream,
    logger,
    pad_to_pow4,
    stream_context,
    synchronize_device,
)


class PagedAttentionArgs(TypedDict):
    """The keyword arguments for a forward pass using paged attention, passed directly as model forward kwargs.

    Attributes:
        input_ids: Input token IDs tensor of shape `(1, total_query_tokens)`.
        attention_mask: Attention mask tensor or dictionary mapping layer types to masks. Can be `None` if the
            attention implementation doesn't require explicit masks.
        position_ids: Position IDs tensor of shape `(1, total_query_tokens)`.
        cu_seq_lens_q: Cumulative sequence lengths for queries, used for variable-length batching.
        cu_seq_lens_k: Cumulative sequence lengths for keys/values. It's a dictionary mapping layer types
            (e.g., "full_attention", "sliding_attention") to tensors for hybrid models.
        max_length_q: Maximum query sequence length in the batch.
        max_length_k: Maximum key/value sequence length. It's a dictionary for hybrid models.
        write_index: List of tensors indicating where to write new KV states in the cache, one per attention group.
        read_index: List of tensors indicating which cache positions to read from, one per attention group.
        logits_indices: Tensor indicating which positions in the output should be used for next-token prediction.
        cache: The [`PagedAttentionCache`] instance managing the KV cache.
        block_table: Block table for paged KV cache. If provided, uses `flash_attn_with_kvcache` for fused attention +
            cache update. More information in src/transformers/integrations/flash_attention.py
        logits_processor_args: List of tensors containing the arguments for the logits processors, one per request.
        use_cache: Whether to use caching (always `False` in continuous batching as the cache is managed externally).
        is_causal: Determined internally. SDPA / eager are never causal (custom mask) while flash always is (no mask)
        multimodal_embeds: Embeddings of shape `(total_query_tokens, hidden_size)` that replace the embeddings of the
            prompt tokens of multimodal requests. Only present when the batch has such tokens. It is not a model input:
            the model runner merges it with the embeddings of `input_ids` and passes the result as `inputs_embeds`.
        multimodal_mask: Boolean tensor of shape `(total_query_tokens,)`, True where `multimodal_embeds` is used.
        deepstack_visual_embeds: Visual features of shape `(num_layers, total_query_tokens, hidden_size)` that the
            text decoder adds to the outputs of its first layers, zero for the tokens that have none. Only present
            for the models that have such features, which take them under this name.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor | dict[str, torch.Tensor] | None
    position_ids: torch.Tensor
    cu_seq_lens_q: torch.Tensor
    cu_seq_lens_k: dict[str, torch.Tensor]
    max_length_q: int
    max_length_k: dict[str, int]
    write_index: list[torch.Tensor]
    read_index: list[torch.Tensor]
    logits_indices: torch.Tensor
    cache: PagedAttentionCache
    block_table: torch.Tensor | None
    logits_processor_args: torch.Tensor
    use_cache: bool
    is_causal: bool
    multimodal_embeds: NotRequired[torch.Tensor]
    multimodal_mask: NotRequired[torch.Tensor]
    deepstack_visual_embeds: NotRequired[torch.Tensor]


def _deprecated_batch_attribute(name: str, replacement: str) -> property:
    """Returns a read-only property for an attribute of the IOs that now lives in their `current_batch`. The
    replacement is either an attribute of the batch or `len`, for the number of requests."""

    def getter(self: "ContinuousBatchingIOs"):
        new_name = "len(current_batch)" if replacement == "len" else f"current_batch.{replacement}"
        warnings.warn(
            f"`{name}` is deprecated as an attribute of the continuous batching IOs and will be removed in v5.32. "
            f"Please use `{new_name}` instead.",
            FutureWarning,
            stacklevel=2,
        )
        batch = self.current_batch
        return len(batch) if replacement == "len" else getattr(batch, replacement)

    return property(getter)


class ContinuousBatchingIOs:
    """A class to hold inputs and outputs for a continuous batching forward pass, using static tensors as storage. The
    class is meant to be self-contained, so once a set of inputs have been created, the class can be used to update the
    batch alone.
    """

    static_inputs: int = 7  # Number of static inputs always present in the bulk tensor

    # Deprecated attributes, which are now attributes of the current batch
    num_q_tokens = _deprecated_batch_attribute("num_q_tokens", "num_q_tokens")
    max_kv_read = _deprecated_batch_attribute("max_kv_read", "max_kv_read")
    use_block_table = _deprecated_batch_attribute("use_block_table", "use_block_table")
    requests_in_batch = _deprecated_batch_attribute("requests_in_batch", "requests")
    num_request_in_batch = _deprecated_batch_attribute("num_request_in_batch", "len")

    def __init__(
        self,
        cache: PagedAttentionCache,
        config: PretrainedConfig,
        continuous_batching_config: ContinuousBatchingConfig,
        device: torch.device,
        model_dtype: torch.dtype,
        logit_processor: ContinuousBatchingLogitsProcessorList,
    ) -> None:
        """Initialize the continuous batching I/O manager. Args:
        - cache: The [`PagedAttentionCache`] instance managing the KV cache. Meant to be unique.
        - config: The model's pretrained configuration.
        - continuous_batching_config: The continuous batching configuration.
        - device: The device to allocate tensors on. If the device is CPU, then the memory is pinned.
        - model_dtype: The data type for model computations.
        - logit_processor: The [`ContinuousBatchingLogitsProcessorList`] object used to process the logits.
        """
        # Memoize attributes
        self.cache = cache
        self.device = device
        self.config = config
        self.model_dtype = model_dtype
        self.max_requests_per_batch = continuous_batching_config.max_requests_per_batch
        self.return_logprobs = continuous_batching_config.return_logprobs
        # Setup input-related accumulators
        self.current_batch = ScheduledBatch([], False, 0, 0)
        self.true_read_sizes = [0 for _ in cache.cache_allocators]
        self.true_write_sizes = [0 for _ in cache.cache_allocators]
        # Setup other accumulators
        self.req_id_to_new_token_position: dict[str, int] = {}  # only used for async API
        self.graphs: CudaGraphBuffer = CudaGraphBuffer()
        # For each multimodal request prefilled by the batch: the index of its first token in the batch, and the slice of
        # its prompt the batch holds. Its embeddings, positions and layer features are written to static tensors, which
        # the first of these batches allocates
        self.multimodal_slices: list[tuple[int, MultimodalPrompt, slice]] = []
        self.multimodal_embeds: torch.Tensor | None = None
        self.multimodal_mask: torch.Tensor | None = None
        self.multimodal_position_ids: torch.Tensor | None = None
        self.multimodal_layer_embeds: torch.Tensor | None = None
        # Setup static tensors
        self._setup_static_tensors(logit_processor=logit_processor)
        self._reset_static_tensors(full_reset=True)
        # If the device is an accelerator that supports streams, also create a compute stream
        self.compute_stream = create_device_stream(device) if device.type != "cpu" else None
        # The stream the multimodal inputs are written on, which has to be the one the forward pass runs on
        self.multimodal_stream = self.compute_stream

    def _setup_static_tensors(self, logit_processor: ContinuousBatchingLogitsProcessorList) -> None:
        """Allocates static tensors for generation inputs and outputs. This is called only once at init time, to avoid
        repeated allocations and enable CUDA graphs. All tensors are allocated with maximum possible sizes.
        The allocated tensors are:

        - `_bulk_input_tensor`: Storage for all the small inputs: `input_ids`, `position_ids`, `cumulative_seqlens_q`,
          `logits_indices`, `cumulative_seqlens_k`, `carry_over_ids`.
        - `attention_mask`: Optional attention masks (only for eager/SDPA implementations)
        - `write_index` and `read_index` storage: Cache indexing tensors for each attention group
        - `output_ids`: Storage for generated token IDs and maybe log probabilities if return_logprobs is True
        """
        max_batch_tokens = self.cache.max_batch_tokens
        max_requests_per_batch = self.max_requests_per_batch  # guaranteed to be <= max_batch_tokens
        # Pin memory on CPU only when an accelerator is available, to speed up H2D transfers
        pin_memory = self.device.type == "cpu" and len(get_available_devices()) > 1

        # Small inputs are allocated as slices in a larger tensor aligned to 128 bytes (32 * 4b). This reduces the
        # reduces fragmentation, so it lowers the number of D2H transfers and speeds up transfers.
        bulk_lines = self.static_inputs + logit_processor.tensors_required
        bulk_columns = aligned_divide(max_batch_tokens + 1, 1, 32)
        self._bulk_input_tensor = torch.empty(
            (bulk_lines, bulk_columns), dtype=torch.int32, device=self.device, pin_memory=pin_memory
        )
        # Prepare a tensor to hold the default values for the logits processors
        self.logits_processors_defaults = torch.empty(
            (logit_processor.tensors_required, 1), dtype=torch.int32, device=self.device
        )
        logit_processor.fill_defaults(self.logits_processors_defaults)

        # TODO: update this to use a single and more precise bulk tensor
        self.input_ids = self._bulk_input_tensor[0, :max_batch_tokens]
        self.position_ids = self._bulk_input_tensor[1, :max_batch_tokens]
        self.cumulative_seqlens_q = self._bulk_input_tensor[2, : max_requests_per_batch + 1]
        self.logits_indices = self._bulk_input_tensor[3, :max_requests_per_batch]
        full_attention_cumulative_seqlens_k = self._bulk_input_tensor[4, : max_requests_per_batch + 1]
        sliding_attention_cumulative_seqlens_k = self._bulk_input_tensor[5, : max_requests_per_batch + 1]
        self.carry_over_ids = self._bulk_input_tensor[6, :max_batch_tokens]  # only used for async API

        # For sequence length of KV, the entries in the dict depend on the model
        self.cumulative_seqlens_k: dict[str, torch.Tensor] = {}
        if FULL_ATTENTION in self.cache.cache_allocators:
            self.cumulative_seqlens_k["full_attention"] = full_attention_cumulative_seqlens_k
        if SLIDING_ATTENTION in self.cache.cache_allocators:
            self.cumulative_seqlens_k["sliding_attention"] = sliding_attention_cumulative_seqlens_k

        # Output tensor and scalars
        num_output_rows = 2 if self.return_logprobs else 1
        # output_ids are sized to the input_ids to perform carry over, + 1 to have a static 0 at the end for carry over
        self.output_ids = torch.empty(
            (num_output_rows, max_batch_tokens + 1), dtype=torch.int32, device=self.device, pin_memory=pin_memory
        )
        self.output_ids.zero_()
        self.total_seqlen_q = 0
        self.total_seqlen_k: dict[str, int] = dict.fromkeys(self.cumulative_seqlens_k.keys(), 0)
        self.max_length_q = 0
        self.max_length_k: dict[str, int] = dict.fromkeys(self.cumulative_seqlens_k.keys(), 0)

        # If the attention mask is needed, it is allocated separately
        if attn_mask_is_needed(self.config):
            self.attention_mask = {}
            for layer_type in self.cumulative_seqlens_k.keys():
                self.attention_mask[layer_type] = torch.empty(
                    size=(1, 1, max_batch_tokens, self.cache.max_tokens_read + max_batch_tokens),
                    dtype=self.model_dtype,
                    device=self.device,
                    pin_memory=pin_memory,
                )
        else:
            self.attention_mask = None

        # No block table == No elements in the block table tensor
        num_attn_types = len(self.cache.cache_allocators)
        n = num_attn_types if self.cache.max_blocks_per_request > 0 else 0
        self.block_table = torch.empty(
            (n, max_requests_per_batch, self.cache.max_blocks_per_request),
            dtype=torch.int32,
            device=self.device,
            pin_memory=pin_memory,
        )
        # The block table is prepared as a numpy array during the batch preparation, and copied to the block table
        # tensor when the inputs are tensorized. If the block table tensor is on CPU, the array is a view of the tensor.
        if self.device.type == "cpu":
            self.numpy_block_table = self.block_table.numpy()
        else:
            self.numpy_block_table = np.full(tuple(self.block_table.shape), -1, dtype=np.int32)

        # For other kwargs, we need a list of tensors with as many tensors as there are groups
        self.write_index_storage = torch.empty(
            (num_attn_types, max_batch_tokens), dtype=torch.int64, device=self.device, pin_memory=pin_memory
        )
        self.read_index_storage = torch.empty(
            (num_attn_types, self.cache.max_tokens_read + max_batch_tokens),
            dtype=torch.int64,
            device=self.device,
            pin_memory=pin_memory,
        )
        # For read index, the +T is because there are sentinel indices for seqlen_q when model uses a sliding window

    def _bytes_per_cache_token(self) -> int:
        """The bytes taken by the static tensors that grow with the number of tokens the cache can hold: the read
        indices and the attention masks, which have one column per cache token."""
        num_bytes = self.read_index_storage.size(0) * self.read_index_storage.element_size()
        if self.attention_mask is not None:
            num_bytes += sum(mask.size(-2) * mask.element_size() for mask in self.attention_mask.values())
        return num_bytes

    def _transfer_inputs(
        self, other: "ContinuousBatchingIOs", stream: torch.cuda.Stream, non_blocking: bool = False
    ) -> None:
        # Transfer accumulators
        other.current_batch = self.current_batch
        other.true_read_sizes = self.true_read_sizes[:]
        other.true_write_sizes = self.true_write_sizes[:]
        other.multimodal_slices = self.multimodal_slices
        # Transfer scalar attributes
        other.total_seqlen_q = self.total_seqlen_q
        other.total_seqlen_k = dict(self.total_seqlen_k)
        other.max_length_q = self.max_length_q
        other.max_length_k = dict(self.max_length_k)
        # Transfer static tensors
        with stream_context(stream):
            other._bulk_input_tensor.copy_(self._bulk_input_tensor, non_blocking=non_blocking)  # fast bulk transfer
            # Only transfer the block table if the batch uses it
            if self.current_batch.use_block_table:
                other.block_table.copy_(self.block_table, non_blocking=non_blocking)
            # Otherwise, we transfer the write indices (and read indices if the batch uses any cache reads)
            else:
                other.write_index_storage.copy_(self.write_index_storage, non_blocking=non_blocking)
                if self.current_batch.max_kv_read > 0:
                    other.read_index_storage.copy_(self.read_index_storage, non_blocking=non_blocking)
            # Transfer the attention masks if needed
            if self.attention_mask is not None and other.attention_mask is not None:
                for layer_type in self.attention_mask.keys():
                    other.attention_mask[layer_type].copy_(self.attention_mask[layer_type], non_blocking=non_blocking)

    @torch.no_grad()
    def _reset_static_tensors(self, full_reset: bool = False) -> None:
        """Reset static tensors for the next batch. For efficiency, this only resets the portions of tensors that were
        actually used in the previous batch, using the attributes num_q_tokens and max_kv_read. If a (full_reset)
        is requested, the entire tensor storage is reset.
        """
        # Compute the slice to reset
        if full_reset:
            q_len = self.write_index_storage.size(-1)
            kv_len = self.read_index_storage.size(-1)
            b_size = self.max_requests_per_batch + 1
        else:
            q_len = self.current_batch.num_q_tokens
            kv_len = self.current_batch.max_kv_read
            b_size = self._get_num_sequences()

        # Reset the attributes part of the bulk input tensor in one kernel
        self._bulk_input_tensor[: self.static_inputs, : q_len + 1].zero_()
        if full_reset:
            self._bulk_input_tensor[self.static_inputs :] = self.logits_processors_defaults
        self.max_length_q = 0

        # Reset the logits indices and output ids
        self.logits_indices[:b_size].zero_()
        self.output_ids[:, :b_size].zero_()

        # Reset the attributes that are either tensors or dict of tensors
        for layer_type in self.cumulative_seqlens_k:
            self.max_length_k[layer_type] = 0
            self.total_seqlen_k[layer_type] = 0
            if self.attention_mask is not None:
                self.attention_mask[layer_type][:, :, :q_len, : q_len + kv_len].fill_(
                    torch.finfo(self.model_dtype).min
                )

        # If this is a full reset, we reset every tensors
        if full_reset:
            self.numpy_block_table[:, :b_size] = -1
            self._reset_read_and_write_indices(q_len, kv_len)
        # If this is not a full reset, and we are going to use the block table, we only reset it
        elif self.current_batch.use_block_table:
            self.numpy_block_table[:, :b_size] = -1
        # Otherwise, the read and write indices are the ones used, so we reset them
        else:
            self._reset_read_and_write_indices(q_len, kv_len)

    def _reset_read_and_write_indices(self, q_len: int, kv_len: int) -> None:
        """Resets each allocator's row of the index storages to its own trash indices."""
        for i, ca in enumerate(self.cache.cache_allocators.values()):
            self.write_index_storage[i, :q_len].fill_(ca.write_trash_index)
            self.read_index_storage[i, : q_len + kv_len].fill_(ca.read_trash_index)

    def reset(self) -> None:
        """Reset all relevant states for a new generation loop."""
        self._reset_static_tensors(full_reset=True)
        self.current_batch = ScheduledBatch(requests=[], use_block_table=False, num_q_tokens=0, max_kv_read=0)
        self.req_id_to_new_token_position = {}
        self.multimodal_slices = []
        if self.compute_stream is not None:
            self.compute_stream.synchronize()

    # These getter function help create a common interface for the sync and async IOs
    def get_cumulative_seqlens(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Get the cumulative sequence lengths for the current batch."""
        return self.cumulative_seqlens_q, self.cumulative_seqlens_k

    def carry_over_tokens(
        self, input_ids: torch.Tensor, carry_over_ids: torch.Tensor, prev_output_ids: torch.Tensor
    ) -> None:
        pass

    def retrieve_device_outputs(self) -> None:
        if self.compute_stream is not None:
            self.compute_stream.synchronize()

    def prepare_batch_update(self) -> tuple[list[FutureRequestState], list[int], list[float] | None]:
        new_tokens = self.output_ids[0, : len(self.current_batch)].tolist()
        # If logprobs are generated, we retrieve them from the output tensor and cast them to the right dtype
        if self.return_logprobs:
            logprobs = self.output_ids[1, : len(self.current_batch)].view(dtype=torch.float32).tolist()
        # Otherwise, we can return an empty list because they won't be used
        else:
            logprobs = None
        return self.current_batch.requests, new_tokens, logprobs

    def prepare_batch_tensors(
        self, batch: ScheduledBatch, logits_processors: ContinuousBatchingLogitsProcessorList
    ) -> None:
        """Prepare tensors and metadata for the next model forward pass, using the given requests as data. This method:

        1. Resets the static tensors from the previous batch
        2. Iterates through requests to accumulate input_ids, position_ids, and sequence lengths
        3. Extends read/write indices for cache management
        4. Builds attention masks if needed (for eager/SDPA implementations)
        5. Converts accumulated lists to tensors and copies them to static storage

        This method also modifies the `position_offset` attribute of each request to track progress and adds a
        temporary token at the end of the requests for which there will a new token.
        """
        if batch.is_empty:
            raise ValueError("No requests in batch")

        # Keep track of the batch, which is used to build the model kwargs and to update the requests later
        self.current_batch = batch
        # Reset the static storage that is going to be used for the next batch
        self._reset_static_tensors()

        # Reset accumulators
        num_attn_types = len(self.cache.cache_allocators)
        self.true_read_sizes = [0 for _ in range(num_attn_types)]
        self.true_write_sizes = [0 for _ in range(num_attn_types)]
        self.req_id_to_new_token_position = {}
        self.multimodal_slices = []

        # Prepare accumulators. For batches with no past cache to read, we leave read_index empty: the cache.update
        # will detect the 0-size indices and skip the read.
        input_ids = []
        position_ids = []
        cumulative_seqlens_q = [0]
        logits_indices = []
        cumulative_seqlens_k = {layer_type: [0] for layer_type in self.cumulative_seqlens_k.keys()}
        write_index = [[] for _ in range(num_attn_types)]
        read_index = None if self.current_batch.max_kv_read == 0 else [[] for _ in range(num_attn_types)]

        # Go through all the requests in the batch
        for i, future_state in enumerate(batch.requests):
            # First we retrieve the lengths related to the request
            state = future_state.state
            past_length = state.position_offset
            query_length = future_state.query_length

            # Update the internal state of the request
            state.position_offset += query_length

            # Then we accumulate for the object used in the kwargs
            input_ids.extend(state.tokens_to_process)
            multimodal = state.multimodal
            if multimodal is None:
                position_ids.extend(range(past_length, past_length + query_length))
            else:
                position_ids.extend(multimodal.get_text_positions(past_length, past_length + query_length))
                # The tokens from the first to the last media token take their embeddings from the request
                start = max(past_length, multimodal.media_start)
                end = min(past_length + query_length, multimodal.media_start + len(multimodal.encoded.tokens))
                if start < end:
                    batch_offset = cumulative_seqlens_q[-1] + start - past_length
                    encoded_slice = slice(start - multimodal.media_start, end - multimodal.media_start)
                    self.multimodal_slices.append((batch_offset, multimodal, encoded_slice))

            cumulative_seqlens_q.append(cumulative_seqlens_q[-1] + query_length)
            self.max_length_q = max(self.max_length_q, query_length)

            # Accumulate the key sequence lengths for the current request
            for layer_type, cache_allocator in self.cache.cache_allocators.items():
                seqlen_k = cache_allocator.get_seqlen_k(past_length, query_length)
                cumulative_seqlens_k[layer_type].append(cumulative_seqlens_k[layer_type][-1] + seqlen_k)
                self.max_length_k[layer_type] = max(self.max_length_k[layer_type], seqlen_k)

            # We extend the read and write indices for the cache, or fill the block table if the kernel can read and
            # write the cache itself
            if self.current_batch.use_block_table:
                self.cache.fill_block_table(state.request_id, past_length, query_length, self.numpy_block_table[:, i])
            else:
                self.cache.extend_read_and_write_indices(
                    state.request_id, past_length, query_length, read_index, write_index
                )

            # If the request has no remaining prefill tokens, it means the next token prediction is relevant
            if future_state.has_new_token:
                logits_indices.append(cumulative_seqlens_q[-1] - 1)
                state.tokens_to_process = [TMP_TOKEN_ID]
                self.req_id_to_new_token_position[state.request_id] = logits_indices[-1]

        # Also prepare the tensor arguments for the logits processors
        logits_processors.prepare_tensor_args(
            requests_in_batch=batch.requests,
            arg_storage=self._bulk_input_tensor[self.static_inputs :],
        )

        # Scalar attribute update
        self.total_seqlen_q = cumulative_seqlens_q[-1]

        # If needed, build the attention mask with the un-padded sequence lengths
        if self.attention_mask is not None:
            for layer_type, layer_type_seqlens_k in cumulative_seqlens_k.items():
                sliding_window = (
                    getattr(self.config, "sliding_window", None) if layer_type == "sliding_attention" else 1
                )
                build_attention_mask(
                    attention_mask=self.attention_mask[layer_type],
                    cumulative_seqlens_q=cumulative_seqlens_q,
                    cumulative_seqlens_k=layer_type_seqlens_k,
                    sliding_window=sliding_window,
                )

        # If there is padding, we need to make sure the cumulative_seqlens and total_seqlen are coherent
        if self.current_batch.is_padded:
            num_sequences_in_next_batch = self._get_num_sequences()
            fake_sequences = num_sequences_in_next_batch - len(self.current_batch)
            cumulative_seqlens_q.extend(repeat(self.total_seqlen_q, fake_sequences))
            # k will be padded in its own loop to avoid multiple loops
        else:
            fake_sequences = 0

        # When looping over request is done, we can build the actual tensors. This is faster than modifying the static
        # tensors inside the loop.
        to_tensor = partial(torch.tensor, dtype=torch.int32, device=self.device)

        # Those kwargs always have the same type regardless of the model
        self.input_ids[: len(input_ids)] = to_tensor(input_ids)
        self.position_ids[: len(position_ids)] = to_tensor(position_ids)
        self.cumulative_seqlens_q[: len(cumulative_seqlens_q)] = to_tensor(cumulative_seqlens_q)
        self.logits_indices[: len(logits_indices)] = to_tensor(logits_indices)

        # Those kwargs are either dict of tensors or tensors, so we need to handle both cases
        for layer_type, layer_type_seqlens_k in cumulative_seqlens_k.items():
            total_seqlen_k = layer_type_seqlens_k[-1]
            self.total_seqlen_k[layer_type] = total_seqlen_k
            layer_type_seqlens_k.extend(repeat(total_seqlen_k, fake_sequences))
            self.cumulative_seqlens_k[layer_type][: len(layer_type_seqlens_k)] = to_tensor(layer_type_seqlens_k)

        # If we are not using the block table, we populate the write indices (and maybe the read indices)
        if not self.current_batch.use_block_table:
            to_index_tensor = partial(torch.tensor, dtype=torch.int64, device=self.device)
            for i, group_write_indices in enumerate(write_index):
                self.write_index_storage[i, : len(group_write_indices)] = to_index_tensor(group_write_indices)
                self.true_write_sizes[i] = len(group_write_indices)
            if read_index is not None:
                for i, group_read_indices in enumerate(read_index):
                    self.read_index_storage[i, : len(group_read_indices)] = to_index_tensor(group_read_indices)
                    self.true_read_sizes[i] = len(group_read_indices)
        # Otherwise, if the numpy block table is not a view of the block table tensor, copy the array into the tensor
        elif self.device.type != "cpu":
            b_size = self._get_num_sequences()
            tensor_view = torch.from_numpy(self.numpy_block_table[:, :b_size])
            self.block_table[:, :b_size].copy_(tensor_view)

    def _get_num_sequences(self) -> int:
        """Get the number of sequences for the current batch, accounting for padding if there is any."""
        if self.current_batch.is_padded:
            return min(self.current_batch.num_q_tokens, self.max_requests_per_batch)
        return len(self.current_batch)

    def _write_multimodal_inputs(self) -> None:
        """Copies what the current batch needs from its multimodal requests to static tensors: the embeddings of their
        prompt tokens, their positions if they have several axes, and their layer features if the model has some. These
        tensors are allocated by the first batch that needs them, so that text-only workloads don't pay for them."""
        q_size = self.current_batch.num_q_tokens
        max_batch_tokens = self.cache.max_batch_tokens
        with stream_context(self.multimodal_stream):
            # A prompt without image has no positions of its own and no layer features, even if its model has some
            for _, multimodal, _ in self.multimodal_slices:
                encoded = multimodal.get_encoded()
                if self.multimodal_embeds is None or self.multimodal_mask is None:
                    self.multimodal_embeds = torch.zeros_like(encoded.embeds[:1]).repeat(max_batch_tokens, 1)
                    self.multimodal_mask = torch.zeros(max_batch_tokens, dtype=torch.bool, device=self.device)
                if self.multimodal_position_ids is None and encoded.position_ids is not None:
                    num_axes = encoded.position_ids.size(0)
                    self.multimodal_position_ids = torch.zeros(
                        (num_axes, max_batch_tokens), dtype=torch.int32, device=self.device
                    )
                if self.multimodal_layer_embeds is None and encoded.layer_embeds is not None:
                    self.multimodal_layer_embeds = torch.zeros_like(encoded.layer_embeds[:, :1]).repeat(
                        1, max_batch_tokens, 1
                    )
            self.multimodal_mask[:q_size] = False
            if self.multimodal_position_ids is not None:
                # Every axis starts from the positions of the text tokens, which are the same on all axes
                self.multimodal_position_ids[:, :q_size] = self.position_ids[:q_size]
            if self.multimodal_layer_embeds is not None:
                self.multimodal_layer_embeds[:, :q_size] = 0
            for batch_offset, multimodal, encoded_slice in self.multimodal_slices:
                encoded = multimodal.get_encoded()
                batch_slice = slice(batch_offset, batch_offset + encoded_slice.stop - encoded_slice.start)
                self.multimodal_embeds[batch_slice] = encoded.embeds[encoded_slice]
                self.multimodal_mask[batch_slice] = True
                if self.multimodal_position_ids is not None and encoded.position_ids is not None:
                    # Saved positions are counted from the first media token
                    position_ids = encoded.position_ids[:, encoded_slice] + multimodal.media_start
                    self.multimodal_position_ids[:, batch_slice] = position_ids
                if self.multimodal_layer_embeds is not None and encoded.layer_embeds is not None:
                    self.multimodal_layer_embeds[:, batch_slice] = encoded.layer_embeds[:, encoded_slice]

    def get_model_kwargs(self) -> PagedAttentionArgs:
        """Get model keyword arguments for the current batch, eventually padding the query dimension and KV dimensions
        if the batch is padded. The padding is only useful if we want static shapes, like when using cuda graphs."""
        if self.multimodal_slices:
            self._write_multimodal_inputs()
        q_size = self.current_batch.num_q_tokens
        kv_size = self.current_batch.max_kv_read + self.current_batch.num_q_tokens
        num_sequences = self._get_num_sequences()

        # Prepare the kwargs, the attributes that are either tensors or dict of tensors are initialized to empty dicts.
        kwargs = PagedAttentionArgs(
            input_ids=self.input_ids[:q_size].unsqueeze(0),
            position_ids=self.position_ids[:q_size].unsqueeze(0),
            cu_seq_lens_q=self.cumulative_seqlens_q[: num_sequences + 1],
            max_length_q=self.max_length_q,
            logits_indices=self.logits_indices[:num_sequences],
            logits_processor_args=self._bulk_input_tensor[self.static_inputs :, :num_sequences],
            cu_seq_lens_k={},
            max_length_k={},
            attention_mask=None if self.attention_mask is None else {},
            read_index=[],
            write_index=[],
            cache=self.cache,
            block_table=self.block_table[:, :num_sequences] if self.current_batch.use_block_table else None,
            use_cache=False,
            is_causal=self.attention_mask is None,  # False for SDPA and eager, True for flash
        )

        # If there is padding, the max lengths are padded too, because they are part of the graph key
        if self.current_batch.is_padded:
            # For varlen batches, we pad max_length_q to q_size = sum(query_lengths) >= max_length_q
            if self.max_length_q > 1:
                self.max_length_q = q_size
            # If the block table is not used, max_length_k is padded to a power of 4, to lower the number of graphs. It
            # sizes the kernel's work split, not the KV gathered from the cache, so it is padded more coarsely
            if not self.current_batch.use_block_table:
                self.max_length_k = {
                    layer_type: pad_to_pow4(self.max_length_k[layer_type], self.cache.max_tokens_read, 1024)
                    for layer_type in self.max_length_k.keys()
                }

        # When using block table, max_length_q and max_length_k are not used by flash_attn_with_kvcache, so we set them
        # to constant `1` to avoid dynamo guards on these changing integer values. This applies throughout this method.
        kwargs["max_length_q"] = 1 if self.current_batch.use_block_table else self.max_length_q

        # For the attributes that are lists of tensors, we construct list of tensor references
        for i in range(len(self.cache.cache_allocators)):
            write_index_size = q_size if self.current_batch.is_padded else self.true_write_sizes[i]
            kwargs["write_index"].append(self.write_index_storage[i, :write_index_size])
            # If there is no cache to read, pass a list of empty tensors so `cache.update` uses the write-only fast path
            if self.current_batch.max_kv_read == 0:
                read_index_size = 0
            else:
                read_index_size = kv_size if self.current_batch.is_padded else self.true_read_sizes[i]
            kwargs["read_index"].append(self.read_index_storage[i, :read_index_size])

        # For the attributes that are dict of tensors, we first fill the dict with the actual values
        for layer_type, seqlens_k in self.cumulative_seqlens_k.items():
            kwargs["cu_seq_lens_k"][layer_type] = seqlens_k[: num_sequences + 1]
            max_length_k = 1 if self.current_batch.use_block_table else self.max_length_k[layer_type]
            kwargs["max_length_k"][layer_type] = max_length_k
            if self.attention_mask is not None:
                k_len = kv_size if self.current_batch.is_padded else self.total_seqlen_k[layer_type]
                kwargs["attention_mask"][layer_type] = self.attention_mask[layer_type][..., :q_size, :k_len]

        # The masking utils expect a single tensor if the model has only one layer type
        if len(self.cumulative_seqlens_k.keys()) == 1 and self.attention_mask is not None:
            kwargs["attention_mask"] = kwargs["attention_mask"].popitem()[1]  # type: ignore

        if self.multimodal_slices and self.multimodal_embeds is not None and self.multimodal_mask is not None:
            kwargs["multimodal_embeds"] = self.multimodal_embeds[:q_size]
            kwargs["multimodal_mask"] = self.multimodal_mask[:q_size]
            if self.multimodal_position_ids is not None:
                kwargs["position_ids"] = self.multimodal_position_ids[:, None, :q_size]
            if self.multimodal_layer_embeds is not None:
                kwargs["deepstack_visual_embeds"] = self.multimodal_layer_embeds[:, :q_size]

        return kwargs

    def get_cb_kwargs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the tensors used inside the generation step that are not inputs to the model forward pass. In
        synchronous batching, there is no carry over, so the only tensor that will be used is output_ids, but we still
        return 3 tensors to have the same interface as when using async batching."""
        return self.carry_over_ids, self.output_ids, self.output_ids

    def _get_graph_key(self) -> tuple[int, ...]:
        """Returns the key for the CUDA graph used for the current batch. Since the key includes `max_length_q`, the
        varlen and decode batches can never be mixed up."""
        key = (self.current_batch.num_q_tokens, self.max_length_q)
        # A batch with multimodal prompt tokens runs on embeddings, which is another graph. It is another one again
        # once these batches have positions with several axes or layer features, which a prompt without image doesn't
        if self.multimodal_slices:
            key += (-1, int(self.multimodal_position_ids is not None), int(self.multimodal_layer_embeds is not None))
        #  If the batch uses a block table, since there is no KV index, this is enough
        if self.current_batch.use_block_table:
            return key
        # Otherwise, we need to add the max KV read and the max length of each KV type
        return key + (self.current_batch.max_kv_read, *self.max_length_k.values())

    def get_graph(self, prefix: str = "") -> torch.cuda.CUDAGraph | None:
        key = self._get_graph_key()
        graph = self.graphs.get_graph(key)
        # If this point is reached, it means the next step will be a new graph capture
        if graph is None:
            logger.info(f"{prefix}Creating graph for {key = }")
        return graph

    def set_graph(self, graph: torch.cuda.CUDAGraph) -> None:
        key = self._get_graph_key()
        self.graphs.set_graph(key, graph)
        logger.info(f"Setting graph for {key = }")

    def clear_graphs(self) -> None:
        """Drops the captured CUDA graphs, so the next batches capture them again."""
        self.graphs = CudaGraphBuffer()


class HostDeviceIOPair:
    def __init__(
        self,
        cache: PagedAttentionCache,
        config: PretrainedConfig,
        continuous_batching_config: ContinuousBatchingConfig,
        device: torch.device,
        model_dtype: torch.dtype,
        logit_processor: ContinuousBatchingLogitsProcessorList,
    ) -> None:
        # The host IO has automatic pinned memory because it is created on the CPU
        self.host_io = ContinuousBatchingIOs(
            cache=cache,
            config=config,
            continuous_batching_config=continuous_batching_config,
            device=torch.device("cpu"),
            model_dtype=model_dtype,
            logit_processor=logit_processor,
        )
        self.device_io = ContinuousBatchingIOs(
            cache=cache,
            config=config,
            continuous_batching_config=continuous_batching_config,
            device=device,
            model_dtype=model_dtype,
            logit_processor=logit_processor,
        )
        self.h2d_over = torch.Event(device, enable_timing=False)
        self.compute_over = torch.Event(device, enable_timing=False)
        self.d2h_over = torch.Event(device, enable_timing=False)

    def reset(self) -> None:
        self.host_io.reset()
        self.device_io.reset()
        for event in [self.h2d_over, self.compute_over, self.d2h_over]:
            event.synchronize()

    def transfer_inputs_h2d(self, stream: torch.cuda.Stream) -> None:
        self.host_io._transfer_inputs(self.device_io, stream=stream, non_blocking=True)

    def transfer_outputs_d2h(self, stream: torch.cuda.Stream | None) -> None:
        with stream_context(stream):
            self.host_io.output_ids.copy_(self.device_io.output_ids, non_blocking=True)


class ContinuousBatchingAsyncIOs:
    """A class to handle the inputs and outputs for the asynchronous API. It uses two IO pairs to avoid race conditions
    between the two batches, which means twice as more VRAM is used for static input tensors and CUDA graph. If your GPU
    is large enough or you want to generate long sequences, this is a good trade-off to make.

    Asynchronous batching works by creating two pairs of host - device inputs and outputs:

                                    inputs
                      ┌──────────┐ ────────► ┌────────────┐
    IO pair object:   │ Host IOs │           │ Device IOs │       (for a CUDA system, Host = CPU and Device = GPU)
                      └──────────┘ ◄──────── └────────────┘
                                    outputs

    Each pair is separate from the other. This means that each pairs has its own CUDA graphs set, because CUDA graphs
    need to have static addresses for input tensors. To have a unique set of CUDA graph, we would need to copy the input
    tensors to a third device-side buffer. This could limit the memory cost of CUDA graphs but would slow down the
    forward pass.
    But the CUDA streams orchestrating the transfer from host to device (H2D) and device to host (D2H) are the same for
    both pairs. Same for the compute stream.
    The order of steps in async batching looks like this (for 3 batches of compute):

         │ ┌────┬────┐                  ┌────┬────┐     ┌────┬────┐       ┌────┐          ┌────┐
    CPU  │ │PR 0│PR 1│                  │UP 0│PR 2│     │UP 1│PR 3│       │UP 2│          │UP 3│
         │ └────┼───┬┴──┐               └────┴────┼───┐ └────┴────┼───┐   └────┘          └────┘
    H2D  │      │0->│1->│               ¦         │2->│ ¦         │3->│   ¦               ¦
         │      └───┼───┴───────────┬─────────────┴─┬─┼───────────┴───┼───────────────┐   ¦
    GPU  │          │   COMPUTE 0   │   COMPUTE 1   │█│   COMPUTE 2   │   COMPUTE 3   │   ¦
         │          └───────────────┼───┬───────────┼─┴─┬─────────────┼───┬───────────┼───┤
    D2H  │                          │0<-│           │1<-│             │2<-│           │3<-│
         │                          └───┘           └───┘             └───┘           └───┘

    with: - CPU: actions happening on the CPU (host-side)
          - GPU: actions happening on the GPU (device-side)
          - H2D: host to device transfer
          - D2H: device to host transfer
    and:
          - PR N: preparation of batch N
          - ->N: host to device transfer of batch N
          - COMPUTE N: compute step for batch N
          - <-N: device to host transfer of batch N
          - UP N: update of batch N

    You can see that the GPU is almost always busy, except where the █ is.
    Proper ordering of steps is ensured through the use of CUDA events and streams.
    """

    _supported_device_types = ("cuda", "xpu")

    def __init__(
        self,
        cache: PagedAttentionCache,
        config: PretrainedConfig,
        continuous_batching_config: ContinuousBatchingConfig,
        device: torch.device,
        model_dtype: torch.dtype,
        logit_processor: ContinuousBatchingLogitsProcessorList,
    ) -> None:
        # Check device module is compatible with async batching
        if device.type not in self._supported_device_types:
            raise RuntimeError(
                f"Async batching requires a device type in {self._supported_device_types} but got {device.type = }"
            )
        if not torch.get_device_module(device).is_available():
            raise RuntimeError("Async batching requires an available device.")
        self.device = device
        # IO pairs used to avoid race conditions
        self.current_pair = 0
        self.io_pairs = [
            HostDeviceIOPair(
                cache=cache,
                config=config,
                continuous_batching_config=continuous_batching_config,
                device=device,
                model_dtype=model_dtype,
                logit_processor=logit_processor,
            )
            for _ in range(2)
        ]
        # CUDA streams
        self.h2d_stream: torch.cuda.Stream = create_device_stream(device)
        self.d2h_stream: torch.cuda.Stream = create_device_stream(device)
        self.compute_stream: torch.cuda.Stream = create_device_stream(device)
        if self.h2d_stream is None or self.d2h_stream is None or self.compute_stream is None:
            raise RuntimeError(f"Async batching requires stream to function. Stream creation failed with {device = }.")
        # Set all unused compute streams to None
        self.io_pairs[0].host_io.compute_stream = None
        self.io_pairs[0].device_io.compute_stream = None
        self.io_pairs[1].host_io.compute_stream = None
        self.io_pairs[1].device_io.compute_stream = None
        # The device IOs still write the multimodal inputs, which has to happen on the stream of the forward pass
        self.io_pairs[0].device_io.multimodal_stream = self.compute_stream
        self.io_pairs[1].device_io.multimodal_stream = self.compute_stream
        # Used in carry over ids computation
        self.max_batch_tokens = cache.max_batch_tokens
        # The device IOs are reset on the current stream, which the H2D stream does not wait for
        synchronize_device(device)

    def _bytes_per_cache_token(self) -> int:
        """The bytes taken on the device by the static tensors that grow with the number of tokens the cache can hold,
        summed over both IO pairs. The host-side tensors live in pinned CPU memory and are not counted."""
        return sum(io_pair.device_io._bytes_per_cache_token() for io_pair in self.io_pairs)

    # These methods are simple wrapper dispatching to the current IO pair
    def get_cumulative_seqlens(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.io_pairs[self.current_pair].host_io.get_cumulative_seqlens()

    # The prepare_batch_tensor method also has to prepare the carry over ids
    def prepare_batch_tensors(
        self, batch: ScheduledBatch, logits_processors: ContinuousBatchingLogitsProcessorList
    ) -> None:
        io_pair = self.io_pairs[self.current_pair]
        io_pair.host_io.prepare_batch_tensors(batch, logits_processors)
        io_pair.host_io.carry_over_ids.copy_(self.infer_carry_over_ids())

    def infer_carry_over_ids(self) -> torch.Tensor:
        """Infers the ids of the tokens to carry over from batch N to batch N+1. In asynchronous batching mode, we can
        schedule a request for batch N+1 without knowing the token predicted for that request in batch N. For that
        reason, we might need to carry over tokens just predicted in batch N before launching the forward pass of batch
        N+1. This method computes the ids of the tokens to carry over."""
        next_req_id_to_new_token_position = self.io_pairs[self.current_pair].host_io.req_id_to_new_token_position
        prev_req_id_to_new_token_position = self.io_pairs[1 - self.current_pair].host_io.req_id_to_new_token_position
        carry_over_ids = [-1 for _ in range(self.max_batch_tokens)]
        # Carry over happens after the raw predictions have been indexed with logits_indices. So output_ids contains the
        # a sequence of contiguous new tokens in the order the request were added to the batch. Eg:
        # output_ids = [new_tok_req3, new_tok_req1, new_tok_req2]
        # Since it's also the order of req_id_to_new_token_position, we just iterate over the old positions and look for
        # a request_id match: if there is one, we carry the predicted token over to its new position.
        for i, req_id in enumerate(prev_req_id_to_new_token_position.keys()):
            new_token_position = next_req_id_to_new_token_position.get(req_id)
            if new_token_position is not None:
                carry_over_ids[new_token_position] = i
        return torch.tensor(carry_over_ids, dtype=torch.int32)

    # The get_model_kwargs method is where the H2D transfer happens
    def get_model_kwargs(self) -> PagedAttentionArgs:
        io_pair = self.io_pairs[self.current_pair]
        io_pair.transfer_inputs_h2d(self.h2d_stream)
        self.h2d_stream.record_event(io_pair.h2d_over)
        self.compute_stream.wait_event(io_pair.h2d_over)
        return io_pair.device_io.get_model_kwargs()

    def get_cb_kwargs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the tensors used inside the generation step that are not inputs to the model forward pass. Those
        tensors could be retrieved using this object, but it would trigger a recompile if using torch.compile. They are:
        - output_ids: the output ids of the current batch
        - prev_output_ids: the output ids of the previous batch, required to carry over outputs tokens of the previous
            batch to the input tokens of the next batch.
        - carry_over_ids: a mask representing how to carry over tokens.
        """
        current_pair = self.io_pairs[self.current_pair]
        previous_pair = self.io_pairs[1 - self.current_pair]
        return (
            current_pair.device_io.carry_over_ids,
            previous_pair.device_io.output_ids,
            current_pair.device_io.output_ids,
        )

    # TODO: this should be moved to the model runner, and have it called conditioned on optional carry over ids
    def carry_over_tokens(
        self,
        input_ids: torch.Tensor,  # shape [1, seq_len]
        carry_over_ids: torch.Tensor,  # shape [seq_len]
        prev_output_ids: torch.Tensor,  # shape [1, max_batch_tokens + 1]
    ) -> None:
        """As explained in the infer_carry_over_ids method, we might need to carry over tokens just predicted in batch N
        before launching the forward pass of batch N+1. This method performs the carry over, and is recorded in CUDA
        graphs if they are enabled."""
        # Compute tokens to carry over and the corresponding mask
        carried_over_ids = prev_output_ids[0, carry_over_ids]  # shape [seq_len]
        carried_over_mask = (carry_over_ids != -1).int()  # shape [seq_len]
        # Truncate everything to the right size
        carried_over_ids = carried_over_ids[: input_ids.size(1)]  # shape [seq_len]
        carried_over_mask = carried_over_mask[: input_ids.size(1)]  # shape [seq_len]
        # Perform the carry over
        input_ids[0] = carried_over_ids * carried_over_mask + input_ids[0] * (1 - carried_over_mask)

    # This is called during compute, so we always pick the device IO in the IO pair
    @property
    def output_ids(self) -> torch.Tensor:
        # The output ids are used to copy_ the inferred tokens: they need to be on the device
        return self.io_pairs[self.current_pair].device_io.output_ids

    # Same as above, this is called during compute, so the batch being computed is the one in the device IO
    @property
    def current_batch(self) -> ScheduledBatch:
        return self.io_pairs[self.current_pair].device_io.current_batch

    def get_graph(self) -> torch.cuda.CUDAGraph | None:
        prefix = f"(IO {self.current_pair})"
        return self.io_pairs[self.current_pair].device_io.get_graph(prefix=prefix)

    def set_graph(self, graph: torch.cuda.CUDAGraph) -> None:
        self.io_pairs[self.current_pair].device_io.set_graph(graph)

    def clear_graphs(self) -> None:
        """Drops the CUDA graphs captured by both IO pairs, so the next batches capture them again."""
        for io_pair in self.io_pairs:
            io_pair.device_io.clear_graphs()

    # The retrieve_device_outputs method is where the D2H transfer happens AND where we switch IO pair
    def retrieve_device_outputs(self) -> None:
        io_pair = self.io_pairs[self.current_pair]
        # Wait for compute to finish before starting D2H transfer
        self.compute_stream.record_event(io_pair.compute_over)
        self.d2h_stream.wait_event(io_pair.compute_over)
        # Transfer the outputs to the host
        io_pair.transfer_outputs_d2h(self.d2h_stream)
        self.d2h_stream.record_event(io_pair.d2h_over)
        # Swap IO pair
        self.swap_io_pairs()

    def swap_io_pairs(self) -> None:
        """Switch to the other IO pair so the next batch reads from / writes into a fresh set of static buffers."""
        self.current_pair = 1 - self.current_pair

    # This method is called after the switch and not during the first batch
    def prepare_batch_update(self) -> tuple[list[FutureRequestState], list[int], list[float] | None]:
        io_pair = self.io_pairs[self.current_pair]
        io_pair.d2h_over.synchronize()  # ty:ignore[unresolved-attribute]  <- this is always a CUDA event
        return io_pair.host_io.prepare_batch_update()

    def reset(self) -> None:
        """Reset all state for a new generation session. Used in persistent mode between sessions."""
        self.current_pair = 0
        for io_pair in self.io_pairs:
            io_pair.reset()
        synchronize_device(self.device)
