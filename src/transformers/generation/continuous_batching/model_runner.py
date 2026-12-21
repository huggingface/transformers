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
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from math import ceil

import torch
from torch import nn

from ...configuration_utils import PreTrainedConfig
from ...generation.configuration_utils import ContinuousBatchingConfig
from ...integrations.hub_kernels import lazy_load_kernel
from .cache import PagedAttentionCache
from .cb_logits_processors import ContinuousBatchingLogitsProcessorList
from .input_outputs import ContinuousBatchingAsyncIOs, ContinuousBatchingIOs
from .requests import RequestStatus, ScheduledBatch
from .utils import (
    accelerator_graph_capture_context,
    create_accelerator_graph,
    get_memory_pools,
    logger,
    memory_pool_context,
    pad_to_pow2,
    pad_to_pow4,
    pop_peak_memory,
    stream_context,
    synchronize_device,
)


def _read_memory(device: torch.device) -> tuple[int, int]:
    """Stricter version of `pop_peak_memory` that raises an error if the peak is not tracked."""
    memory = pop_peak_memory(device)
    if memory is None:
        raise RuntimeError(f"The peak of allocated memory is not tracked on {device}.")
    return memory


class ModelRunner:
    """This class is the continuous batching entry point for running the model. As a rule of thumb, anything running on
    the device should happen from this class. The class is also used to size the cache through a few probe forwards."""

    # Parameters for the cache sizing probe
    _probe_max_rows = 32
    _probe_query_tokens = (16, 64)
    _probe_read_tokens = 16384
    # Share of the peak of a batch added to the block reserved for CUDA graphs, see `reserve_graph_pool`
    _graph_pool_slack = 0.2

    def __init__(
        self,
        logit_processor: ContinuousBatchingLogitsProcessorList,
        cb_config: ContinuousBatchingConfig,
        inputs_and_outputs: ContinuousBatchingIOs | ContinuousBatchingAsyncIOs,
        cache: PagedAttentionCache,
        do_sample: bool,
        return_logprobs: bool,
    ) -> None:
        # Main attributes
        self.logit_processor = logit_processor
        self.cb_config = cb_config
        self.inputs_and_outputs = inputs_and_outputs
        # Helper attributes
        self.do_sample = do_sample
        self.return_logprobs = return_logprobs
        self.use_cuda_graph_varlen, self.use_cuda_graph_decode = self.cb_config.cuda_graph_booleans
        self.cache = cache
        # Picks the next tokens without a softmax over the vocabulary. None when it has no build for this hardware
        self.sampling_kernel = lazy_load_kernel("sampling") if do_sample else None
        self._model_supports_logits_to_keep: bool | None = None  # resolved on first forward

        # A batch is only padded if its kind (varlen or decode) uses CUDA graphs or compile
        self._pad_varlen_batches = self.use_cuda_graph_varlen or self.cb_config.varlen_compile_config is not None
        self._pad_decode_batches = self.use_cuda_graph_decode or self.cb_config.decode_compile_config is not None

        # Set up the graph pool. This allows all graphs to share the same memory pool, greatly saving memory.
        if self.use_cuda_graph_varlen or self.use_cuda_graph_decode:
            self.mem_pool, self.graph_pool_id = get_memory_pools()
        else:
            self.mem_pool, self.graph_pool_id = None, None

        # Set up compiled version of the forward pass for varlen batches
        self._compiled_varlen = None
        if self.cb_config.varlen_compile_config is not None:
            self._compiled_varlen = torch.compile(
                self._forward_process_and_sample, **self.cb_config.varlen_compile_config.to_dict()
            )

        # Set up compiled version of the forward pass for decode batches
        self._compiled_decode = None
        if self.cb_config.decode_compile_config is not None:
            self._compiled_decode = torch.compile(
                self._forward_process_and_sample, **self.cb_config.decode_compile_config.to_dict()
            )

    def maybe_pad_inputs(self, batch: ScheduledBatch, force_padding: bool = False) -> None:
        """Pads the input sizes for the next batch to powers of 2, if its kind (varlen or decode) uses CUDA graphs or
        compile. Updates the ScheduledBatch object in place."""
        use_padding = (self._pad_decode_batches if batch.is_decode else self._pad_varlen_batches) or force_padding
        if not use_padding:
            return None

        # Pad the number of query tokens: for varlen batches, between the lower bound and max_batch_tokens; for decode
        # batches, up to max_requests_per_batch
        if batch.is_decode:
            batch.num_q_tokens = pad_to_pow2(batch.num_q_tokens, self.cb_config.max_requests_per_batch)
        else:
            batch.num_q_tokens = pad_to_pow2(
                batch.num_q_tokens, self.cache.max_batch_tokens, self.cb_config.q_padding_lower_bound
            )
        # Pad the amount of KV read from cache: if the block table is used, we read no KV; otherwise, we pad between the
        # lower bound and the cache size
        if batch.use_block_table:
            batch.max_kv_read = 0
        else:
            # TODO: keep max_kv_read at 0 when it is 0, so that pure-prefill batches use the write-only fast path of
            # cache.update instead of gathering kv_padding_lower_bound tokens in every layer
            batch.max_kv_read = pad_to_pow2(
                batch.max_kv_read, self.cache.max_tokens_read, self.cb_config.kv_padding_lower_bound
            )
        # Mark the batch as padded
        batch.is_padded = True

    def supports_logits_to_keep(self, model: nn.Module) -> bool:
        """Returns True if the model accepts the logits_to_keep kwarg in its forward."""
        if self._model_supports_logits_to_keep is None:
            self._model_supports_logits_to_keep = (
                hasattr(model, "_supports_logits_to_keep") and model._supports_logits_to_keep()
            )
        return self._model_supports_logits_to_keep

    def compute_batch(self, model: nn.Module, batch_data: dict) -> None:
        """Runs the forward pass, processes the logits and samples the next tokens. It also handles which version of
        the forward pass to use (varlen or decode), whether to use CUDA graphs (with the eventual capture of the graph)
        and torch compile."""
        # These tensors are device-resident, this is just pointer retrieval
        carry_over_ids, prev_output_ids, output_ids = self.inputs_and_outputs.get_cb_kwargs()
        # This is the stream on which the compute happens
        compute_stream = self.inputs_and_outputs.compute_stream

        # If supported, the model slices hidden states at logits_indices before lm_head, instead of us slicing logits
        if self.supports_logits_to_keep(model):
            batch_data["logits_to_keep"] = batch_data["logits_indices"]

        # Get the appropriate forward function (compiled or not) for the batch kind. Padded or not, only decode batches
        # have max_length_q == 1
        forward_fn, use_cuda_graph = self._get_forward_fn(is_varlen_batch=batch_data["max_length_q"] > 1)
        # A request with no query token, eg. one waiting to be forked, can make a batch run as a different kind than it
        # was padded for. An unpadded batch always runs eagerly, since its shapes would trigger captures or recompiles
        if not self.inputs_and_outputs.current_batch.is_padded:
            forward_fn, use_cuda_graph = self._forward_process_and_sample, False

        # If we are not using CUDA graphs, we perform the generation step and return
        if not use_cuda_graph:
            pool_context = nullcontext() if self.mem_pool is None else memory_pool_context(self.mem_pool)
            with stream_context(compute_stream), pool_context:
                forward_fn(model, batch_data, carry_over_ids, prev_output_ids, output_ids)

        # Otherwise, we either create or replay the graph (an accelerator is available in this path)
        else:
            graph = self.inputs_and_outputs.get_graph()
            # Case: the graph already exists, so we replay it
            if graph is not None:
                with stream_context(compute_stream):
                    graph.replay()
            # Otherwise, the graph does not exist, so we create it
            else:
                args = (model, batch_data, carry_over_ids, prev_output_ids, output_ids)
                self._capture_graph(forward_fn, compute_stream, *args)

    def _get_forward_fn(self, is_varlen_batch: bool) -> tuple[Callable, bool]:
        """Helper function to get the appropriate forward function based on the batch kind and compile behavior."""
        if is_varlen_batch:
            forward_fn = self._forward_process_and_sample if self._compiled_varlen is None else self._compiled_varlen
            use_cuda_graph = self.use_cuda_graph_varlen
        else:
            forward_fn = self._forward_process_and_sample if self._compiled_decode is None else self._compiled_decode
            use_cuda_graph = self.use_cuda_graph_decode
        return forward_fn, use_cuda_graph

    def _capture_graph(self, forward_fn: Callable, compute_stream: torch.cuda.Stream, *args) -> None:
        """Helper function to capture and store a graph for a given forward function."""
        # Warmup (ensures the right result is computed before capturing the graph)
        with stream_context(compute_stream), memory_pool_context(self.mem_pool):
            forward_fn(*args)
        # Capture using a thread-local capture mode to avoid capturing GPU operations from outside the model forward
        graph = create_accelerator_graph()
        with accelerator_graph_capture_context(graph, stream=compute_stream, pool=self.graph_pool_id):
            forward_fn(*args)
        # Store
        self.inputs_and_outputs.set_graph(graph)

    def reserve_graph_pool(self, pre_lm_head_peak: float, read_cost: float, lm_head_peak: float) -> None:
        """Allocates a temporary tensor in the graph memory pool, so that the pool reserves non-fragmented memory in one
        go. The tensor is freed right away when this function returns. This function reserves slightly more needed,
        because it's preferable to have a bit too much of non fragmented memory than to have unplannedfragmentation."""
        # Skip this step if no batch kind uses CUDA graphs, in which case there is no graph pool
        if self.mem_pool is None:
            return
        # In the worst case, a batch reads the whole cache
        num_cache_tokens = self.cache.num_sectors * self.cache.tokens_per_sector
        peak_bytes = max(pre_lm_head_peak + read_cost * num_cache_tokens, lm_head_peak)
        size = int(peak_bytes * (1 + self._graph_pool_slack))
        # Reserve and free the block right away: it's still kept in the pool for graphs captured on the compute stream
        with stream_context(self.inputs_and_outputs.compute_stream), memory_pool_context(self.mem_pool):
            torch.empty(size, dtype=torch.uint8, device=self.cache.device)

    def _forward_process_and_sample(
        self,
        model: nn.Module,
        batch_data: dict,
        carry_over_ids: torch.Tensor,
        prev_output_ids: torch.Tensor,
        output_ids: torch.Tensor,
    ) -> None:
        """This function performs the forward pass, logits processing, and sampling. This is what is either captured
        and/or compiled."""
        # Perform carry-over (no-op for synchronous batching)
        self.inputs_and_outputs.carry_over_tokens(batch_data["input_ids"], carry_over_ids, prev_output_ids)

        # Run model forward pass
        logits = model(**batch_data).logits  # shape [1, seq_len OR num_logits, vocab_size]

        # If it has not been done by the model, extract only the logits that are used to predict new tokens
        logits_indices = batch_data["logits_indices"]  # shape [num_logits]
        if "logits_to_keep" not in batch_data:
            logits = logits[:, logits_indices, :]  # shape [1, num_logits, vocab_size]
        # Convert to fp32 to match generate
        logits = logits.float()  # shape [1, num_logits, vocab_size]

        # Whether every request of the batch is greedy. A graph is recorded for each of the two cases
        is_greedy = self.inputs_and_outputs.current_batch.is_greedy

        # Process logits if there are any logit processors
        if self.logit_processor.do_processing:
            # Handle shape inconsistency between generate and continuous batching (dummy_dim is always 1)
            dummy_dim, num_logits, vocab_size = logits.shape
            logits_2d = logits.view(dummy_dim * num_logits, vocab_size)
            sliced_input_ids_2d = batch_data["input_ids"][0, logits_indices]  # shape [num_logits]
            # Process with 2D tensors
            logits_2d = self.logit_processor(
                sliced_input_ids_2d, logits_2d, batch_data["logits_processor_args"], is_greedy
            )
            # Reshape back to 3D
            scores = logits_2d.view(dummy_dim, num_logits, vocab_size)
        else:
            scores = logits

        # Sample next tokens
        self._sample(scores, output_ids, is_greedy)

    def _sample(self, scores: torch.Tensor, output_ids: torch.Tensor, is_greedy: bool = False) -> None:
        """Private method to sample next tokens from the scores. A greedy batch takes the largest score of each row."""
        do_sample = self.do_sample and not is_greedy
        use_kernel = do_sample and self.sampling_kernel is not None

        # The kernel draws the tokens, and gives their log probabilities, without a softmax over the vocabulary
        if use_kernel and self.return_logprobs:
            next_tokens, logprobs = self.sampling_kernel.pick_tokens(scores[0], return_logprobs=True)
            next_tokens = next_tokens.unsqueeze(-1)  # shape [num_logits, 1]
        elif use_kernel:
            next_tokens = self.sampling_kernel.pick_tokens(scores[0]).unsqueeze(-1)  # shape [num_logits, 1]
        else:
            # Apply softmax if we are sampling or if we are generating log probabilities
            if self.return_logprobs or do_sample:
                probs = nn.functional.softmax(scores[0], dim=-1)  # shape [num_logits, vocab_size]
            else:
                probs = scores.squeeze(0)  # shape [num_logits, vocab_size]

            # Retrieve next tokens through sampling or argmax
            if do_sample:
                next_tokens = torch.multinomial(probs, num_samples=1)  # shape [num_logits, 1]
            else:
                next_tokens = torch.argmax(probs, dim=-1, keepdim=True)  # shape [num_logits, 1]

            # Maybe retrieve log probabilities
            if self.return_logprobs:
                per_token_probs = probs.gather(dim=1, index=next_tokens).squeeze(-1)
                logprobs = per_token_probs.log()  # shape [num_logits]

        # Always remove the extra dimension for the gather
        next_tokens = next_tokens.squeeze(-1)  # shape [num_logits]

        # Copy the next tokens and maybe their logprobs to the static output tensor
        tokens = next_tokens.size(0)
        output_ids[0, :tokens].copy_(next_tokens)
        if self.return_logprobs:
            # In order to match the dtype of output_ids, we cast the fp32 logprobs as int32 without changing the
            # underlying data. It's just a trick to use the same storage for both tensors.
            output_ids[1, :tokens].copy_(logprobs.view(dtype=torch.int32))

    @torch.no_grad()
    def warmup(self, model: nn.Module) -> None:
        """Pre-capture CUDA graphs and/or trigger compile warmup for varlen and decode batches. Each batch kind is only
        warmed up if it uses CUDA graphs or compile, but varlen batches are also warmed up to size the graph pool."""
        # Early return if the warmup is not needed
        if not (self._pad_varlen_batches or self._pad_decode_batches):
            return None

        # In async mode, each IO pair has its own graph buffer and static tensors, so we warm up both
        total_duration = 0
        iterations = 2 if isinstance(self.inputs_and_outputs, ContinuousBatchingAsyncIOs) else 1
        for _ in range(iterations):
            # Warm up varlen batches, w/ the largest possible sizes to get the biggest pool and avoid fragmentation.
            # Eager varlen batches also run in the graph pool, so they are warmed up whenever there is one
            if self._pad_varlen_batches or self.mem_pool is not None:
                num_q_tokens = self.cache.max_batch_tokens
                max_kv_read = max(0, self.cache.max_single_request_tokens - num_q_tokens)
                total_duration += self.run_one_warmup(model=model, num_q_tokens=num_q_tokens, max_kv_read=max_kv_read)

            # Warm up decode batches for every padded number of requests, with or without the block table
            if self._pad_decode_batches:
                num_requests = 1
                while True:
                    total_duration += self.run_one_warmup(model=model, num_q_tokens=num_requests, max_kv_read=None)
                    if num_requests >= self.cb_config.max_requests_per_batch:
                        break
                    num_requests = min(2 * num_requests, self.cb_config.max_requests_per_batch)

            # Switch to the other IO pair if this is async
            if isinstance(self.inputs_and_outputs, ContinuousBatchingAsyncIOs):
                self.inputs_and_outputs.swap_io_pairs()
        # Warmup requests pull all sectors into their allocators, so reset the cache toreturn them to the global pool
        self.cache.reset()
        logger.info(f"Warmup completed in {total_duration:.2f}s")

    @contextmanager
    def _fake_batch(
        self,
        num_requests: int,
        status: RequestStatus,
        num_q_tokens: int,
        past_length: int,
        use_block_table: bool,
        allow_partial: bool = False,
    ) -> Iterator[ScheduledBatch]:
        """Makes up a batch of fake requests with their cache blocks allocated, and frees their blocks on exit. If the
        cache cannot hold all the requests, a RuntimeError is raised, unless `allow_partial` is True: then the batch
        only has the requests that fit."""
        fake_batch = ScheduledBatch.fake_batch(
            self.cache, num_requests, status, num_q_tokens, past_length, use_block_table, allow_partial
        )
        try:
            yield fake_batch
        finally:
            for fs in fake_batch.requests:
                self.cache.free_blocks(fs.state.request_id)

    def run_one_warmup(self, model: nn.Module, num_q_tokens: int, max_kv_read: int | None) -> float:
        """Warms up a varlen batch (if max_kv_read is an int) or a decode batch (if max_kv_read is None) for a specific
        number of query and cache-resident tokens. `max_kv_read` is the number of tokens already in cache, matching the
        terminology used by `prepare_batch_tensors` and the scheduler. For a decode batch, `num_q_tokens` is the number
        of requests and each request has one page in cache."""
        # Make up fake request states according to the chosen batch kind
        is_varlen_batch = max_kv_read is not None
        if is_varlen_batch:
            num_requests = 1
            status = RequestStatus.PREFILLING
            logger.debug(f"Warming up varlen batch for {num_q_tokens = }, {max_kv_read = }.")
        else:
            num_requests = num_q_tokens
            status = RequestStatus.DECODING
            num_q_tokens = 1
            # Each request has one page in cache, which the batch reads unless it uses the block table
            max_kv_read = num_requests * self.cb_config.page_size
            logger.debug(f"Warming up decode batch for {num_requests = }.")

        # As in the scheduler, only decode batches use the block table, if it is available
        use_block_table = not is_varlen_batch and self.cache.max_block_table_length > 0
        # Each fake request has at most one page in cache, which limits the compute cost of prefill warmup
        past_length = min(max_kv_read, self.cb_config.page_size)
        # The batch is always padded, so it can hold fewer fake requests than asked for: real batches do too
        with self._fake_batch(num_requests, status, num_q_tokens, past_length, use_block_table, True) as batch:
            if batch.is_empty:
                logger.warning(
                    f"Failed to warm up: no blocks allocated for {num_requests = }, {num_q_tokens = }, {past_length = }."
                )
                return 0.0

            # A varlen warmup reads max_kv_read tokens through the padding, not only the page its fake request holds
            if is_varlen_batch:
                batch.max_kv_read = max_kv_read
            # Always pad the inputs so that warmup always sizes the graph pool as large as it can be
            self.maybe_pad_inputs(batch, force_padding=True)

            # Actual warmup, in a try-except block since a failed warmup only degrades performance
            start = time.perf_counter()
            try:
                self.inputs_and_outputs.prepare_batch_tensors(batch, self.logit_processor)
                batch_data = self.inputs_and_outputs.get_model_kwargs()
                # Fake requests can be longer than the model's context, which would make the forward crash
                text_config: PreTrainedConfig = model.config.get_text_config()  # ty:ignore[unresolved-attribute]
                max_positions = getattr(text_config, "max_position_embeddings", None)
                if max_positions is not None:
                    batch_data["position_ids"].remainder_(max_positions)
                # Flash sizes the workspace according to max_length_k, so we set it to the maximum value for one request.
                # Decode batches keep the padded max_length_k of their requests, as real decode batches do
                if is_varlen_batch:
                    # The graph key is read from the IO holding the graphs, so we update it there as well
                    io = self.inputs_and_outputs
                    io = io.io_pairs[io.current_pair].device_io if isinstance(io, ContinuousBatchingAsyncIOs) else io
                    for allocator in self.cache.cache_allocators.values():
                        max_length_k = allocator.get_seqlen_k(max_kv_read, num_q_tokens)
                        max_length_k = pad_to_pow4(max_length_k, self.cache.max_tokens_read, 1024)
                        batch_data["max_length_k"][allocator.layer_type] = max_length_k
                        io.max_length_k[allocator.layer_type] = max_length_k
                self.compute_batch(model, batch_data)
                # The next warmup rewrites the static inputs this forward reads, so wait for it to finish
                if self.inputs_and_outputs.compute_stream is not None:
                    self.inputs_and_outputs.compute_stream.synchronize()
                duration = time.perf_counter() - start
                logger.debug(f"Warmup completed in {duration:.2f}s")
            except Exception as e:
                duration = 0.0
                logger.warning(f"Failed to warm up: {e}.\nGraph pool may fragment and OOM under load.")
        return duration

    @torch.no_grad()
    def _measure_peak_memory(
        self, model: nn.Module, num_requests: int, num_q_tokens: int, past_length: int, use_padding: bool = False
    ) -> tuple[int, int, int]:
        """Runs one eager varlen step on fake requests (`num_requests` requests of `num_q_tokens` query tokens, each with
        `past_length` tokens already in cache) and measures the memory it allocates. The step is split in two parts at
        the LM head: before the LM head (inputs preparation and decoder), and the LM head onwards (LM head, logits
        processing and sampling) because the size of activations after the LM head only depends on the number of
        requests, not tokens. If the model has no output embeddings to split the step on, both peaks are the peak of the
        whole step and `allocated_at_lm_head` is 0. Errors are not caught.

        Returns, in bytes and relative to the memory allocated before the step:
            - `pre_lm_head_peak`: the peak of the part before the LM head
            - `lm_head_peak`: the peak of the LM head onwards part
            - `allocated_at_lm_head`: the memory still allocated when the LM head starts, eg. the hidden states left by
              the decoder. The LM head onwards part allocates `lm_head_peak - allocated_at_lm_head` by itself.
        """
        device = torch.device(self.cache.device)

        # Right before the LM head, the peak so far is read and the peak tracking restarts for the rest of the step
        memory_at_lm_head = []  # (allocated, peak since the step started) when the LM head starts
        output_embeddings = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        hook = None
        if output_embeddings is not None:
            hook = output_embeddings.register_forward_pre_hook(
                lambda module, args: None if memory_at_lm_head else memory_at_lm_head.append(_read_memory(device))
            )

        try:
            # The measure needs the exact batch, so this raises if the cache cannot hold all the fake requests
            with self._fake_batch(num_requests, RequestStatus.PREFILLING, num_q_tokens, past_length, False) as batch:
                # Wait for the previous step to be done with the inputs before overwriting them
                synchronize_device(device)

                # Measure the memory allocated before the batch is prepared, as it can create large temporary tensors
                allocated_before, _ = _read_memory(device)
                # The batch takes the padded code path at its exact sizes: rounding them, as maybe_pad_inputs does,
                # would make the forward run at other sizes than the ones the caller measures a slope between
                batch.is_padded = use_padding
                self.inputs_and_outputs.prepare_batch_tensors(batch, self.logit_processor)
                batch_data = self.inputs_and_outputs.get_model_kwargs()
                # Fake requests can be longer than the model's context, which would make the forward crash
                text_config: PreTrainedConfig = model.config.get_text_config()  # ty:ignore[unresolved-attribute]
                max_positions = getattr(text_config, "max_position_embeddings", None)
                if max_positions is not None:
                    batch_data["position_ids"].remainder_(max_positions)
                if self.supports_logits_to_keep(model):
                    batch_data["logits_to_keep"] = batch_data["logits_indices"]  # ty:ignore[invalid-key]

                # The forward always runs on the default stream rather than on the probe's compute stream because that
                # slows down downstream generation
                synchronize_device(device)
                self._forward_process_and_sample(model, batch_data, *self.inputs_and_outputs.get_cb_kwargs())
                synchronize_device(device)
                _, final_peak = _read_memory(device)  # peak since the LM head started, or since the step started

        # In all cases, un-hook the model if it was hooked
        finally:
            if hook is not None:
                hook.remove()

        # If the model can't be split at the LM head, use the whole step peak as both peaks
        if not memory_at_lm_head:
            step_peak = final_peak - allocated_before
            return step_peak, step_peak, 0
        # Otherwise, offset the values read during the step by the memory allocated before it
        allocated_at_lm_head, pre_lm_head_peak = (memory - allocated_before for memory in memory_at_lm_head[0])
        lm_head_peak = final_peak - allocated_before
        return pre_lm_head_peak, lm_head_peak, allocated_at_lm_head

    @classmethod
    def _infer_probe_num_blocks(cls, cb_config: ContinuousBatchingConfig) -> int:
        """Infers the number of cache blocks the probe needs to run `_measure_batch_activations`. Since the probe
        forwards run one by one and free their blocks, the probe cache only needs to fit the largest forward."""
        max_batch_tokens, page_size = cb_config.max_batch_tokens, cb_config.page_size
        probed_rows = min(cb_config.max_requests_per_batch, cls._probe_max_rows)
        read_tokens = max(max_batch_tokens, cls._probe_read_tokens)
        return max(
            ceil(max_batch_tokens / page_size),  # one request with all the batch tokens
            probed_rows,  # one-token requests, each holding one block
            ceil((read_tokens + max(cls._probe_query_tokens)) / page_size),  # few query tokens reading a long context
        )

    def _measure_batch_activations(self, model: nn.Module) -> tuple[float, ...]:
        """Measures the activations of the worst-case batch with eager steps on fake requests. Returns the peak before
        the LM head of a batch reading no cache, the growth of that peak per cache token read, and the peak of the LM
        head onwards (LM head, logits processing and sampling) for `max_requests_per_batch` rows of logits. The cache
        must have at least `probe_num_blocks` blocks."""
        max_batch_tokens, num_rows = self.cache.max_batch_tokens, self.cb_config.max_requests_per_batch
        probed_rows = min(num_rows, self._probe_max_rows)
        read_tokens = max(max_batch_tokens, self._probe_read_tokens)

        # Peaks of a batch made of a single request with all the batch tokens
        pre_lm_head_peak, lm_head_peak, _ = self._measure_peak_memory(model, 1, max_batch_tokens, 0)
        # The peak of the LM head onwards grows with the number of logit rows: we extrapolate it linearly. The cost of a
        # row is measured on one-token requests, so the decoder leaves almost nothing allocated when the LM head starts:
        # in a large batch, the hidden states still allocated then can hide that cost behind them.
        if probed_rows > 1:
            half_rows = probed_rows // 2
            _, half_lm_head_peak, half_allocated_at_lm_head = self._measure_peak_memory(model, half_rows, 1, 0)
            _, full_lm_head_peak, full_allocated_at_lm_head = self._measure_peak_memory(model, probed_rows, 1, 0)
            # What the LM head onwards allocates by itself, on top of what the decoder left allocated
            half_rows_cost = half_lm_head_peak - half_allocated_at_lm_head
            full_rows_cost = full_lm_head_peak - full_allocated_at_lm_head
            row_cost = max(0, full_rows_cost - half_rows_cost) / (probed_rows - half_rows)
            lm_head_peak += row_cost * (num_rows - 1)

        # Here, we want to measure the growth of memory cost per cache token read. To avoid measuring something that
        # only depends on the number of input tokens, we use only a few query tokens, and measure the slope between two
        # amount of tokens read. With the slope, we can extrapolate the growth to any number of tokens read.
        query_lengths = sorted({min(q, max_batch_tokens) for q in self._probe_query_tokens})
        read_costs = []
        for num_q_tokens in query_lengths:
            half_read_peak, _, _ = self._measure_peak_memory(
                model, 1, num_q_tokens, read_tokens // 2, use_padding=True
            )
            full_read_peak, _, _ = self._measure_peak_memory(model, 1, num_q_tokens, read_tokens, use_padding=True)
            read_costs.append(max(0, full_read_peak - half_read_peak) / (read_tokens - read_tokens // 2))
        read_cost = read_costs[0]
        if len(read_costs) > 1:
            per_query_token = max(0.0, (read_costs[1] - read_costs[0]) / (query_lengths[1] - query_lengths[0]))
            read_cost += per_query_token * (max_batch_tokens - query_lengths[0])
        return pre_lm_head_peak, read_cost, lm_head_peak
