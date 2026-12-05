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
from collections.abc import Callable

import torch
from torch import nn

from ...generation.configuration_utils import ContinuousBatchingConfig
from .cache import PagedAttentionCache
from .cb_logits_processors import ContinuousBatchingLogitsProcessorList
from .input_outputs import ContinuousBatchingAsyncIOs, ContinuousBatchingIOs
from .requests import RequestState, RequestStatus, create_warmup_future_states
from .sampling import _normalize_sampling_seed, sample_request_local
from .utils import (
    accelerator_graph_capture_context,
    create_accelerator_graph,
    get_memory_pools,
    logger,
    memory_pool_context,
    pad_to_interval,
    pad_to_pow2,
    stream_context,
)


def infer_max_single_request_tokens(cache: PagedAttentionCache) -> int:
    """Returns the largest total length a single request can have on an empty cache, i.e. the largest length for
    which all allocators can be served enough sectors at the same time."""
    dummy_state = RequestState(request_id="", initial_tokens=[])
    # Solve using dichotomy
    low, high = 0, cache.max_tokens_read
    while low < high:
        mid = (low + high + 1) // 2
        if cache.can_store_request_tokens(dummy_state, mid, dry_run=True):
            low = mid
        else:
            high = mid - 1
    return low


class ModelRunner:
    """This class is the continuous batching entry point for running the model. As a rule of thumb, anything running on
    the device should happen from this class."""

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
        self._model_supports_logits_to_keep: bool | None = None  # resolved on first forward

        # Padding only happen when CUDA graphs or compile is used
        cuda_graph = self.use_cuda_graph_varlen or self.use_cuda_graph_decode
        compile = self.cb_config.varlen_compile_config is not None or self.cb_config.decode_compile_config is not None
        self.pad_inputs = cuda_graph or compile

        # Set up the graph pool. This allows all graphs to share the same memory pool, greatly saving memory.
        if self.use_cuda_graph_varlen or self.use_cuda_graph_decode:
            self.mem_pool, self.graph_pool_id = get_memory_pools()
        else:
            self.mem_pool, self.graph_pool_id = None, None

        # Set up compiled version of the forward pass for the varlen path
        self._compiled_varlen = None
        if self.cb_config.varlen_compile_config is not None:
            self._compiled_varlen = torch.compile(
                self._forward_process_and_sample, **self.cb_config.varlen_compile_config.to_dict()
            )

        # Set up compiled version of the forward pass for the decode path
        self._compiled_decode = None
        if self.cb_config.decode_compile_config is not None:
            self._compiled_decode = torch.compile(
                self._forward_process_and_sample, **self.cb_config.decode_compile_config.to_dict()
            )

    def maybe_pad_inputs(self, num_q_tokens: int, max_kv_read: int, use_decode_fast_path: bool) -> tuple[int, int]:
        """Pads the input sizes for the next batch if it is needed. Often it is, for max performance."""
        if not self.pad_inputs:
            return num_q_tokens, max_kv_read
        max_batch_tokens = self.cache.max_batch_tokens
        # For varlen batches, we pad using interval sizes
        if not use_decode_fast_path:
            num_q_tokens = pad_to_interval(num_q_tokens, self.cb_config.q_padding_interval_size, max_batch_tokens)
            max_kv_read = pad_to_interval(
                max_kv_read, self.cb_config.kv_padding_interval_size, self.cache.max_tokens_read
            )
        # For decode fast path batches, we pad using powers of 2 and use no KV
        else:
            num_q_tokens = pad_to_pow2(num_q_tokens, self.cb_config.max_requests_per_batch)
            max_kv_read = 0
        return num_q_tokens, max_kv_read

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

        # Get the appropriate forward function (compiled or not, based on current path)
        forward_fn, use_cuda_graph = self._get_forward_fn(use_block_table=self.inputs_and_outputs.use_block_table)

        # Prepare request-local metadata outside graph capture.
        # Updating the persistent buffers on the compute stream
        # orders their writes before capture/replay.
        with stream_context(compute_stream):
            seeded_requests, sampling_metadata = self._prepare_request_sampling(
                batch_data, use_cuda_graph=use_cuda_graph
            )

            args = (model, batch_data, carry_over_ids, prev_output_ids, output_ids)

            if sampling_metadata is not None:
                args += (sampling_metadata,)

            if not use_cuda_graph:
                forward_fn(*args)
            else:
                graph = self.inputs_and_outputs.get_graph()

                if graph is not None:
                    graph.replay()
                else:
                    self._capture_graph(forward_fn, compute_stream, *args)

            # Reserve exactly one sampling position per submitted
            # request. Warmup and graph capture do not advance it.
            for state in seeded_requests:
                state.sampling_counter += 1

    def _prepare_request_sampling(
        self, batch_data: dict, use_cuda_graph: bool = False
    ) -> tuple[list[RequestState], tuple[torch.Tensor, ...] | None]:
        """Pack sampling metadata in compacted logits-row order.

        All metadata is transferred together. CUDA graph variants read
        fixed-size views into persistent, IO-pair-specific storage.
        """
        request_io = device_io = self.inputs_and_outputs

        if isinstance(request_io, ContinuousBatchingAsyncIOs):
            pair = request_io.io_pairs[request_io.current_pair]
            request_io, device_io = pair.host_io, pair.device_io

        device_io.sampling_graph_key = ()

        if not self.do_sample:
            return [], None

        seeded_requests = []
        seeded_rows, unseeded_rows = [], []
        seeds, counters = [], []

        # Compact logits rows contain only requests that sample a token.
        for future in request_io.requests_in_batch:
            if not future.has_new_token:
                continue

            state = future.state
            row = len(seeded_rows) + len(unseeded_rows)

            if state.sampling_seed is None:
                unseeded_rows.append(row)
                continue

            seed = _normalize_sampling_seed(state.sampling_seed)
            counter = state.sampling_counter

            if isinstance(counter, bool) or not isinstance(counter, int) or not 0 <= counter < 2**63 - 1:
                raise ValueError("Invalid request-local sampling counter.")

            seeded_requests.append(state)
            seeded_rows.append(row)
            seeds.append(seed)
            counters.append(counter)

        if not seeded_requests:
            return [], None

        if self._compiled_varlen is not None or self._compiled_decode is not None:
            raise NotImplementedError("Request-local sampling currently does not support torch.compile.")

        num_seeded = len(seeded_rows)
        num_unseeded = len(unseeded_rows)
        logits_indices = batch_data["logits_indices"]

        if num_seeded + num_unseeded > logits_indices.numel():
            raise RuntimeError("Request-local sampling rows exceed the logits buffer.")

        # A single CPU tensor replaces four individual device transfers.
        host_metadata = torch.tensor(
            seeded_rows + unseeded_rows + seeds + counters,
            dtype=torch.int64,
            device="cpu",
        )

        if use_cuda_graph:
            if device_io.sampling_buffers is None:
                device_io.sampling_buffers = torch.empty(
                    (4, device_io.max_requests_per_batch),
                    dtype=torch.int64,
                    device=logits_indices.device,
                )

            packed = device_io.sampling_buffers.view(-1)[: host_metadata.numel()]

            # This copy occurs on the compute stream outside capture.
            # The source tensor is never mutated after submission.
            packed.copy_(host_metadata, non_blocking=True)

            # Counts determine view shapes and offsets, so they must
            # remain part of the captured graph's cache key.
            device_io.sampling_graph_key = (-1, num_seeded, num_unseeded)
        else:
            packed = host_metadata.to(logits_indices.device, non_blocking=True)

        metadata = packed.split((num_seeded, num_unseeded, num_seeded, num_seeded))

        return seeded_requests, metadata

    def _get_forward_fn(self, use_block_table: bool) -> tuple[Callable, bool]:
        """Helper function to get the appropriate forward function based on the block table and compile behavior."""
        if use_block_table:
            forward_fn = self._forward_process_and_sample if self._compiled_decode is None else self._compiled_decode
            use_cuda_graph = self.use_cuda_graph_decode
        else:
            forward_fn = self._forward_process_and_sample if self._compiled_varlen is None else self._compiled_varlen
            use_cuda_graph = self.use_cuda_graph_varlen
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

    def _forward_process_and_sample(
        self,
        model: nn.Module,
        batch_data: dict,
        carry_over_ids: torch.Tensor,
        prev_output_ids: torch.Tensor,
        output_ids: torch.Tensor,
        sampling_metadata: tuple[torch.Tensor, ...] | None = None,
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

        # Process logits if there are any logit processors
        if self.logit_processor.do_processing:
            # Handle shape inconsistency between generate and continuous batching (dummy_dim is always 1)
            dummy_dim, num_logits, vocab_size = logits.shape
            logits_2d = logits.view(dummy_dim * num_logits, vocab_size)
            sliced_input_ids_2d = batch_data["input_ids"][0, logits_indices]  # shape [num_logits]
            # Process with 2D tensors
            logits_2d = self.logit_processor(sliced_input_ids_2d, logits_2d, batch_data["logits_processor_args"])
            # Reshape back to 3D
            scores = logits_2d.view(dummy_dim, num_logits, vocab_size)
        else:
            scores = logits

        # Sample next tokens
        self._sample(scores, output_ids, sampling_metadata)

    def _sample(
        self,
        scores: torch.Tensor,
        output_ids: torch.Tensor,
        sampling_metadata: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        """Private method to sample next tokens from the scores."""
        # Apply softmax if we are sampling or if we are generating log probabilities
        if self.do_sample or self.return_logprobs:
            probs = nn.functional.softmax(scores[0], dim=-1)  # shape [num_logits, vocab_size]
        else:
            probs = scores.squeeze(0)  # shape [num_logits, vocab_size]

        # Retrieve next tokens through sampling or argmax
        if self.do_sample and sampling_metadata is not None:
            seeded_rows, unseeded_rows, seeds, counters = sampling_metadata

            if unseeded_rows.numel() == 0:
                # Metadata is compacted in increasing logits-row order.
                # With no unseeded rows, all active rows form a prefix.
                num_seeded = seeds.numel()
                next_tokens = sample_request_local(probs[:num_seeded], seeds, counters)

                # Only padded or inactive output rows require zero filling.
                if num_seeded < probs.shape[0]:
                    next_tokens = nn.functional.pad(next_tokens, (0, 0, 0, probs.shape[0] - num_seeded))
            else:
                # Mixed batches still require explicit row routing.
                next_tokens = torch.zeros((probs.shape[0], 1), dtype=torch.long, device=probs.device)
                seeded_tokens = sample_request_local(probs.index_select(0, seeded_rows), seeds, counters)
                next_tokens.index_copy_(0, seeded_rows, seeded_tokens)

                unseeded_tokens = torch.multinomial(probs.index_select(0, unseeded_rows), num_samples=1)
                next_tokens.index_copy_(0, unseeded_rows, unseeded_tokens)
        elif self.do_sample:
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
        """Pre-capture CUDA graphs and/or trigger compile warmup for varlen and decode paths (if available). Unless the
        force_warmup flag is set, the warmup is only performed if the CUDA graphs or compile are enabled."""
        # Early return if the warmup is not needed
        if not self.pad_inputs:
            return None

        # In async mode, each IO pair has its own graph buffer and static tensors, so we warm up both
        total_duration = 0
        iterations = 2 if isinstance(self.inputs_and_outputs, ContinuousBatchingAsyncIOs) else 1
        for _ in range(iterations):
            # Warm up the varlen path, w/ the largest possible sizes to get the biggest pool and avoid fragmentation
            num_q_tokens = self.cache.max_batch_tokens
            max_kv_read = max(0, infer_max_single_request_tokens(self.cache) - num_q_tokens)
            total_duration += self.run_one_warmup(model=model, num_q_tokens=num_q_tokens, max_kv_read=max_kv_read)

            # Warm up the decode fast path if it is available
            if self.cache.max_decode_fast_path_length > 0:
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

    def run_one_warmup(self, model: nn.Module, num_q_tokens: int, max_kv_read: int | None) -> float:
        """Warms up the decode fast path (if max_kv_read is None) or varlen path (if max_kv_read is an int) for a
        specific number of query and cache-resident tokens. `max_kv_read` is the number of tokens already in cache,
        matching the terminology used by `prepare_batch_tensors` and the scheduler."""
        # Make up fake request states according to the chosen path
        use_decode_fast_path = max_kv_read is None
        if use_decode_fast_path:
            num_requests = num_q_tokens
            status = RequestStatus.DECODING
            num_q_tokens = 1
            max_kv_read = self.cb_config.page_size
            logger.debug(f"Warming up decode fast path for {num_requests = }.")
        else:
            num_requests = 1
            status = RequestStatus.PREFILLING
            logger.debug(f"Warming up varlen path for {num_q_tokens = }, {max_kv_read = }.")
        # To limit the compute cost of prefill warmup, we cap the past length to the page size
        past_length = min(max_kv_read, self.cb_config.page_size)
        future_states = create_warmup_future_states(num_requests, status, num_q_tokens, past_length, self.cache)
        if not future_states:
            logger.warning(
                f"Failed to warm up: no blocks allocated for {num_requests = }, {num_q_tokens = }, {past_length = }."
            )
            return 0.0

        # Pad the inputs to the appropriate size
        padded_q, padded_kv = self.maybe_pad_inputs(
            num_q_tokens=num_q_tokens * num_requests,
            max_kv_read=max_kv_read,
            use_decode_fast_path=use_decode_fast_path,
        )

        # Actual warmup, which happens in a try-finally block to ensure the blocks are freed even if the warmup fails
        start = time.perf_counter()
        try:
            self.inputs_and_outputs.prepare_batch_tensors(
                future_states, self.logit_processor, use_decode_fast_path, padded_q, padded_kv, use_padding=True
            )
            batch_data = self.inputs_and_outputs.get_model_kwargs(use_padding=True)
            # Flash sizes the workspace according to max_length_k, so we set it to the maximum value for one request
            if not use_decode_fast_path:
                # The graph key is read from the IO holding the graphs, so we update it there as well
                io = self.inputs_and_outputs
                io = io.io_pairs[io.current_pair].device_io if isinstance(io, ContinuousBatchingAsyncIOs) else io
                for allocator in self.cache.cache_allocators.values():
                    max_length_k = allocator.get_seqlen_k(max_kv_read, num_q_tokens)
                    if self.use_cuda_graph_varlen:
                        max_length_k = pad_to_pow2(max_length_k, self.cache.max_tokens_read, 1024)
                    batch_data["max_length_k"][allocator.layer_type] = max_length_k
                    io.max_length_k[allocator.layer_type] = max_length_k
            self.compute_batch(model, batch_data)
            # The next warmup rewrites the static inputs this forward reads, so wait for it to finish
            if self.inputs_and_outputs.compute_stream is not None:
                self.inputs_and_outputs.compute_stream.synchronize()
            duration = time.perf_counter() - start
            logger.debug(f"Warmup completed in {duration:.2f}s")

        # Exception handling
        except Exception as e:
            duration = 0.0
            logger.warning(f"Failed to warm up: {e}.\nGraph pool may fragment and OOM under load.")

        # In any case, free the blocks allocated for the fake warmup requests
        finally:
            for fs in future_states:
                self.cache.free_blocks(fs.state.request_id)
        return duration
