# Copyright 2024 The HuggingFace Inc. team.
# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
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
import asyncio
import gc
import queue
import threading
from abc import abstractmethod
from collections.abc import Callable, Generator
from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from ...configuration_utils import PretrainedConfig
from ...generation.configuration_utils import ContinuousBatchingConfig, GenerationConfig
from ...utils.generic import is_flash_attention_requested
from ...utils.import_utils import is_flash_attn_2_available, is_flash_attn_3_available, is_torch_greater_or_equal
from ...utils.logging import logging
from ..logits_process import LogitsProcessorList
from .cache import PagedAttentionCache, hook_cached_tensor_meta
from .cache_allocators import SLIDING_ATTENTION
from .cb_logits_processors import ContinuousBatchingLogitsProcessorList
from .distributed import DistributedHelper
from .initialization import resolve_continuous_batching_config
from .input_outputs import ContinuousBatchingAsyncIOs, ContinuousBatchingIOs
from .model_runner import ModelRunner
from .offloading_manager import OffloadingManager
from .requests import GenerationOutput, RequestState, RequestStatus
from .scheduler import SCHEDULER_MAPPING, FIFOScheduler, Scheduler
from .utils import (
    ThreadLocalCounter,
    WorkloadHints,
    drain_queue,
    get_device_and_memory_breakdown,
    logger,
    pop_peak_memory,
    stream_context,
)


"""
To enable cuda graphs, we need the dimensions of all tensors to be static, which is counter-intuitive for CB. In CB, as
generation goes on, there are two dimensions that change:
- the number of queries tokens (Q), which can vary from batch to batch
- the number of keys/values tokens (KV), which grows as the cache does

To solve this, we pad those dimensions to powers of 2, with a lower bound of q_padding_lower_bound query tokens (64 by
default) and kv_padding_lower_bound KV tokens read from cache (1024 by default). For example, with the defaults, a
query length of 20 is padded to 64 tokens and one of 100 to 128 tokens. Raising a lower bound means fewer unique graph
signatures, but more padding for small batches. Graphs take memory and time to create, and are kept until
`clear_graphs` is called.

The padding defaults are the fields of ContinuousBatchingConfig, other defaults are in initialization.FALLBACK_DEFAULTS.

There are two kinds of batches:
- varlen batches, where requests can have any number of query tokens
- decode batches, where each request has a single query token
Each kind has its own CUDA graph and compile settings: `use_cuda_graph=(varlen, decode)`, `varlen_compile_config` and
`decode_compile_config`. A batch is only padded if its kind uses CUDA graphs or compile. The query tokens of varlen
batches are padded as above, while decode batches pad their number of requests to a power of 2, capped at
max_requests_per_batch.

The padded sizes form the graph key. It also holds max_length_q, the longest query of a request: num_q_tokens for padded
varlen batches and 1 for decode batches, so the key keeps the two kinds apart. Batches that use the block table read
the cache through it and gather no KV, so they are keyed by (num_q_tokens, max_length_q) only. Other batches are keyed
by (num_q_tokens, max_length_q, max_kv_read, *max_length_k), where max_length_k, the longest key of a request (one per
attention type), is padded to a power of 4. For now, only decode batches use the block table, when the model and the
attention kernel support it.
"""


# We cannot use `PreTrainedModel` for circular import reasons, so this helps keep track of the basic types
class ProtoPretrainedModel(nn.Module):
    config: PretrainedConfig
    dtype: torch.dtype
    device: torch.device

    @abstractmethod
    def set_attn_implementation(self, attn_implementation: str) -> None:
        pass

    @abstractmethod
    def _get_logits_processor(self, generation_config: GenerationConfig) -> LogitsProcessorList:
        pass


class OutputRouter:
    """Dedicated object for routing generation outputs to the right destination.

    When an async handler is registered for a request, the output is forwarded
    to that handler via ``call_soon_threadsafe``. Otherwise the output is placed
    on the shared ``output_queue``.
    """

    def __init__(self) -> None:
        self.output_queue = queue.Queue()
        self.result_handlers: dict[str, tuple[Callable, asyncio.AbstractEventLoop]] = {}
        self._lock = threading.Lock()

    def deliver(self, output: GenerationOutput) -> None:
        """Route a single output to its registered handler or the output_queue."""
        with self._lock:
            entry = self.result_handlers.get(output.request_id)
        if entry is not None:
            callback, loop = entry
            loop.call_soon_threadsafe(callback, output)
        else:
            self.output_queue.put(output)

    def deliver_batch(self, outputs: list[GenerationOutput]) -> None:
        """Route a batch of outputs, using a single ``call_soon_threadsafe`` to minimize cross-thread overhead.

        Outputs without a registered handler fall back to the shared ``output_queue``.
        """
        callbacks: list[tuple[Callable, GenerationOutput]] = []
        loop = None
        with self._lock:
            for output in outputs:
                entry = self.result_handlers.get(output.request_id)
                if entry is not None:
                    callback, loop = entry
                    callbacks.append((callback, output))
                else:
                    self.output_queue.put(output)
        if callbacks and loop is not None:

            def _run_batch(batch=callbacks):
                for cb, out in batch:
                    cb(out)

            loop.call_soon_threadsafe(_run_batch)

    def fail_and_deliver(self, state: RequestState, error: Exception) -> None:
        """Fail the request and deliver the output to the output router. This is made from the OutputRouter so that it
        can be called even when a batch processor could not be created."""
        state.status = RequestStatus.FAILED
        state.error = str(error)
        self.deliver(state.to_generation_output())


class BackgroundThreadStatus:
    """Tracks the status of the background thread locally and in its TP group. The status is an int that can only
    increase, representing how soon the thread should stop.
    Through this object, threads sharing the model can also pause the generation loop. Any number of threads may ask at
    once, and the loop resumes once they are all done.
    """

    # Stop statuses, in increasing order of urgency. The local status can only ever increase.
    DONT_STOP = 0
    FLUSH_AND_STOP = 1
    HARD_STOP = 2
    STOPPED = 3

    def __init__(self) -> None:
        self.fatal_error = None
        self._condition = threading.Condition()
        # These variables reflect the local stop_status and the stop_status agreed upon by the TP group
        self._local_status = self.DONT_STOP
        self._tp_status = self.DONT_STOP
        # Same for the pause mechanism, with also a counter to track the number of threads that have requested a pause
        self._pauses_requested = 0
        self._local_pauses_requested = ThreadLocalCounter()
        self._paused = False
        # Whether a prefix cache reset was requested since the last TP sync
        self._prefix_cache_reset_requested = False

    def clear(self) -> None:
        """Clear the statuses and the pause state. This method should ONLY be called by the main thread itself BEFORE
        starting the background thread."""
        with self._condition:
            self._tp_status = self.DONT_STOP
            self._local_status = self.DONT_STOP
            self.fatal_error = None
            self._pauses_requested = 0
            self._local_pauses_requested.value = 0
            self._paused = False
            self._condition.notify_all()

    # ---------------------------------------------- STOP STATUS METHODS --------------------------------------------- #

    def request_stop(self, status: int, global_rank: int) -> None:
        """Request the background thread to stop. This does not take effect immediately, only after the TP group has
        communicated."""
        if status not in [self.FLUSH_AND_STOP, self.HARD_STOP]:
            raise ValueError(f"Invalid stop status {status} from rank {global_rank}")
        with self._condition:
            self._local_status = max(status, self._local_status, self._tp_status)
        logger.info(
            f"Rank {global_rank} requested background thread to stop with {status = }. Now {self._local_status = }"
        )

    def record_fatal_error(self, error: Exception) -> None:
        """Record a fatal error if none has been recorded yet. This is called when the thread crashes and the stop
        status goes to HARD_STOP."""
        with self._condition:
            if self.fatal_error is not None:
                logger.error(f"A fatal error was already recorded, ignoring later error: {error}")
            else:
                self.fatal_error = error
            # If the main thread is waiting for a pause, wake it up since no pause will come (thread just crashed)
            self._condition.notify_all()

    def mark_as_stopped(self) -> None:
        """Mark the background thread as stopped. This should be called by the background thread itself when the
        generation loop finishes, on every exit path."""
        with self._condition:
            self._local_status = self.STOPPED
            # If the main thread is waiting for a pause, wake it up since no pause will come (thread just stopped)
            self._condition.notify_all()

    def update_with_tp_status(self, tp_status: int) -> None:
        """Update the local and TP statuses with the new TP status."""
        if tp_status < self._tp_status:
            raise ValueError(f"TP communicated a lower stop status: {tp_status = }, {self._tp_status = }")
        self._tp_status = tp_status
        # We need to use the condition's lock here because main thread might change the local status after the comm
        with self._condition:
            self._local_status = max(self._local_status, tp_status)

    def can_accept_new_requests(self) -> str | None:
        """If the background thread cannot accept new requests, return the reason why. Otherwise, returns None."""
        if self.fatal_error is not None:
            return "The background thread died with a fatal error."
        if self.local_status != self.DONT_STOP:
            return "The background thread is stopping."
        return None

    @property
    def local_status(self) -> int:
        """The locally requested status, possibly ahead of the value agreed upon by the TP group."""
        return self._local_status

    @property
    def tp_status(self) -> int:
        """The status last agreed upon by the TP group through a MAX-reduce operation."""
        return self._tp_status

    # ------------------------------------------------ PAUSE METHODS ------------------------------------------------ #

    def _pause_predicate(self) -> bool:
        """What a thread waiting for a pause blocks on: the loop paused, or it is never going to."""
        loop_is_done = self._local_status == self.STOPPED or self.fatal_error is not None
        return self._paused or loop_is_done

    def _drop_pause_request(self) -> None:
        """Drop a pause request and notifies threads waiting on the condition. Should be called with the condition held."""
        self._pauses_requested -= 1
        self._local_pauses_requested.value -= 1
        if self._pauses_requested == 0:  # the pause ends when all threads have released it, not just the local one
            self._paused = False
        self._condition.notify_all()

    def acquire_pause(self, wake_up_loop: threading.Event, reset_prefix_cache: bool = False) -> None:
        """Called by a thread sharing the model to ask the generation loop to pause. The request is picked up by the
        loop at its next TP all-reduce, see `is_pause_requested`. Any number of threads may ask at the same time. The
        thread then waits until the loop is paused, and raises if the loop is gone before waiting is over.
        If `reset_prefix_cache` is True, the loop also resets the prefix cache when the pause ends."""
        with self._condition:
            # Request the pause, and the reset with it so the loop reads both at the same TP all-reduce
            self._prefix_cache_reset_requested |= reset_prefix_cache
            self._pauses_requested += 1
            self._local_pauses_requested.value += 1
            # This wakes up the loop if it is waiting for new work (new or cancelled requests)
            wake_up_loop.set()

            # Wait for the pause, in a try block so we can handle an error that happens while waiting
            try:
                self._condition.wait_for(self._pause_predicate)
            # If an error happens while waiting, we drop the pause request and re-raise the error
            except BaseException:
                self._drop_pause_request()
                raise

            # If the wait_for ended, two possibilities: the loop paused or it is gone. Latter is fatal.
            if not self._paused:
                self._drop_pause_request()
                raise RuntimeError("The generation loop stopped before it could pause.") from self.fatal_error

    def release_pause(self) -> None:
        """Called by a thread that asked for a pause once it is done with the model. The last one out closes the pause
        window, letting the generation loop resume."""
        with self._condition:
            self._drop_pause_request()

    def is_pause_requested(self, local: bool = False) -> bool:
        """Whether a thread on this rank asked for a pause and has not released it yet. If the local flag is True, only
        check the calling thread's counter."""
        # Local-only check, needs no lock by definition
        if local:
            return self._local_pauses_requested.value > 0
        # Global check, needs to be locked
        with self._condition:
            return self._pauses_requested > 0

    def pause_and_wait(self) -> None:
        """Called by the generation loop to open the pause window. The loop waits here until all threads close the
        pause window."""
        with self._condition:
            self._paused = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._paused)

    # --------------------------------------------- PREFIX CACHE METHODS --------------------------------------------- #

    def request_prefix_cache_reset(self) -> None:
        """Called by any thread to ask the generation loop to reset the prefix cache. The loop applies it at its next
        TP all-reduce, on all ranks, before it schedules the requests it receives there."""
        with self._condition:
            self._prefix_cache_reset_requested = True

    def read_pause_and_reset_requests(self) -> tuple[bool, bool]:
        """Called by the generation loop. Returns whether a pause is requested and whether a prefix cache reset was
        requested since the last call, then clears the reset request."""
        with self._condition:
            reset_requested = self._prefix_cache_reset_requested
            self._prefix_cache_reset_requested = False
            return self._pauses_requested > 0, reset_requested


# Continuous Batch Processor (Internal Logic)
class ContinuousBatchProcessor:
    inputs_and_outputs: ContinuousBatchingIOs | ContinuousBatchingAsyncIOs
    scheduler: Scheduler

    def __init__(
        self,
        cache: PagedAttentionCache,
        config: PretrainedConfig,
        generation_config: GenerationConfig,
        continuous_batching_config: ContinuousBatchingConfig,
        logit_processor: ContinuousBatchingLogitsProcessorList,
        input_queue: queue.Queue | None,
        cancel_queue: queue.Queue | None,
        output_router: OutputRouter,
        background_thread_status: BackgroundThreadStatus,
        model_device: torch.device,
        model_dtype: torch.dtype,
        scheduler: Scheduler,
        distributed_helper: DistributedHelper,
    ) -> None:
        """Initialize the continuous batch processor.

        Args:
            cache: A [`PagedAttentionCache`] object
            config: The model configuration
            generation_config: The generation configuration
            continuous_batching_config: The continuous batching configuration
            logit_processor: The [`ContinuousBatchingLogitsProcessorList`] object used to process the logits.
            input_queue: Queue for incoming requests. Is None if this process is not a TP driver.
            cancel_queue: Queue for cancellation request_ids. Is None if this process is not a TP driver.
            output_router: An [`OutputRouter`] object that routes outputs to handlers or the output queue.
            background_thread_status: A [`BackgroundThreadStatus`] object to track the background thread status.
            model_device: Device for model inputs/outputs
            model_dtype: Data type for model inputs/outputs
            scheduler: The [`Scheduler`] to use
            distributed_helper: The [`DistributedHelper`] to use
        """
        self.cache = cache
        self.config = config
        self.cb_config = continuous_batching_config
        self.logit_processor = logit_processor
        self.input_queue: queue.Queue[RequestState] | None = input_queue
        self.cancel_queue: queue.Queue[str] | None = cancel_queue
        self.output_router = output_router
        self.background_thread_status = background_thread_status
        self.model_device = model_device
        self.model_dtype = model_dtype
        self.scheduler = scheduler
        self.distributed_helper = distributed_helper

        # Generation-related attributes
        self.do_sample = getattr(generation_config, "do_sample", True)
        self.return_logprobs = continuous_batching_config.return_logprobs

        # Get an integer seed for the TP group. Also work for no TP.
        self.distributed_helper.set_tp_seed(continuous_batching_config.seed, model_device)

        # Retrieve the size of the sliding window if there is one
        self.sliding_window = 1 if getattr(config, "sliding_window", None) is None else config.sliding_window

        self.max_batch_tokens = cache.max_batch_tokens

        # Setup inputs and outputs
        io_kwargs = {
            "cache": cache,
            "config": config,
            "continuous_batching_config": continuous_batching_config,
            "device": model_device,
            "model_dtype": model_dtype,
            "logit_processor": self.logit_processor,
        }
        self.use_async_batching = self.cb_config.use_async_batching

        if self.use_async_batching:
            self.inputs_and_outputs = ContinuousBatchingAsyncIOs(**io_kwargs)
        else:
            self.inputs_and_outputs = ContinuousBatchingIOs(**io_kwargs)

        # Offloading manager: handles CPU offloading, soft reset, and restoration
        self.offloading_manager = OffloadingManager(
            cache=cache,
            scheduler=scheduler,
            cpu_offload_space_gib=continuous_batching_config.cpu_offload_space,
            safety_threshold=continuous_batching_config.cpu_offload_space_safety_threshold,
            compute_stream=self.inputs_and_outputs.compute_stream,
            distributed_helper=self.distributed_helper,
        )

        # Setup the model runner
        self.model_runner = ModelRunner(
            logit_processor=self.logit_processor,
            cb_config=self.cb_config,
            cache=self.cache,
            inputs_and_outputs=self.inputs_and_outputs,
            do_sample=self.do_sample,
            return_logprobs=self.return_logprobs,
        )

    def __repr__(self) -> str:
        return (
            f"ContinuousBatchProcessor(input_queue={self.input_queue}, "
            f"active_requests={self.scheduler.active_requests}, waiting_requests={self.scheduler.waiting_requests})"
            + self.inputs_and_outputs.get_model_kwargs().__repr__()
        )

    def __del__(self) -> None:
        self.inputs_and_outputs = None  # clean up CUDA graphs in priority
        if hasattr(device_module := torch.get_device_module(), "empty_cache"):
            device_module.empty_cache()

    def reset(self) -> None:
        """Reset the batch processor for a new generation loop."""
        self.offloading_manager.reset()
        self.scheduler.reset()
        self.inputs_and_outputs.reset()
        self.cache.free_all_requests()

    def _update_tp_group_state(self) -> bool:
        """Communicates with the TP group to get A. the new requests and cancellations from the TP driver, and B. a
        possible stop signal from any process in the TP group. Returns True if the TP group is hard-stopping, False
        otherwise."""
        # First the TP driver retrieves new requests and cancellations from the queues
        if self.input_queue is not None and self.cancel_queue is not None:
            payload = (drain_queue(self.input_queue), drain_queue(self.cancel_queue))
        else:
            payload = ([], [])

        # Cheap 4 ints broadcast of payload size (from rank 0), requested stop status, requested pause and requested
        # prefix cache reset (all to all)
        pause_requested, reset_prefix_cache = self.background_thread_status.read_pause_and_reset_requests()
        payload_size, tp_status, pause_requested, reset_prefix_cache = self.distributed_helper.tp_all_reduce_state(
            payload_size=len(payload[0]) + len(payload[1]),  # always 0 for non-TP drivers
            stop_status=self.background_thread_status.local_status,
            pause_requested=pause_requested,
            reset_prefix_cache=reset_prefix_cache,
        )

        # Update the local stop status with the new one
        self.background_thread_status.update_with_tp_status(tp_status)
        # Exit early if the TP group is hard-stopping
        if self.background_thread_status.tp_status == BackgroundThreadStatus.HARD_STOP:
            return True

        # Pause window: if any thread of the TP group asked for a pause, all ranks wait here until their own threads
        # are done pausing. Thanks to the barrier (one per rank), all ranks leave the pause at the same time.
        if pause_requested:
            # Wait for the work on the compute stream to be done before pausing
            if self.inputs_and_outputs.compute_stream is not None:
                self.inputs_and_outputs.compute_stream.synchronize()
            self.background_thread_status.pause_and_wait()
            # A thread may have released the cache during the pause, so make sure it is restored before resuming
            restored_at_same_address = self.cache.restore_memory()  # no-op if there was no release
            # Under TP, the graphs run collectives, so all ranks drop them together if any rank's cache moved
            same_address = torch.tensor(restored_at_same_address, dtype=torch.int32)
            same_address_on_all_ranks = self.distributed_helper.tp_all_reduce_min(same_address, on_cpu=True).item()
            if not same_address_on_all_ranks and any(self.cb_config.cuda_graph_booleans):
                self.inputs_and_outputs.clear_graphs()
                logger.warning_once(
                    "The KV cache came back at a different address after `pause(release_memory=True)`, so the captured "
                    "CUDA graphs were dropped and will be captured again. Free the tensors allocated during the pause "
                    "before it ends, so the cache can take its memory back."
                )
            if self.distributed_helper.cpu_comm_group is not None:
                timeout = self.cb_config.cpu_group_timeout
                dist.monitored_barrier(  # ty: ignore[possibly-missing-attribute]
                    group=self.distributed_helper.cpu_comm_group,
                    timeout=timedelta(seconds=timeout) if timeout is not None else None,
                    wait_all_ranks=True,
                )

        # The reset happens before the new requests are added, so none of them can match a block cached before it
        if reset_prefix_cache:
            self.cache.reset_prefix_cache()

        # After the pause window is done, we can still exit early if there is no payload
        if payload_size == 0:
            return False
        # Otherwise, distribute the payload of TP rank 0 to all other TP ranks
        new_states, cancellations = self.distributed_helper.tp_broadcast_object_from_rank_0(payload)

        # All ranks apply the same updates in the same order.
        for state in new_states:
            try:
                self.logit_processor.check_kwargs(state.logit_processor_kwargs)
                # A request too big for the cache could never be scheduled, so it is denied before it reaches the queue
                if not self.cache.can_hold_request(len(state.initial_tokens) + 1):
                    raise ValueError(
                        f"Request {state.request_id} needs {len(state.initial_tokens) + 1} tokens (prompt and a new "
                        f"token), but the KV cache holds at most {self.cache.max_single_request_tokens} tokens for a "
                        "single request."
                    )
                self.scheduler.add_waiting_request(state)
            except Exception as e:
                logger.error(f"Error processing new request: {e}", exc_info=True)
                self._handle_request_error(e, state)
        for request_id in cancellations:
            self.scheduler.set_request_cancellation(request_id)
        return False

    def _handle_request_error(self, error: Exception, state: RequestState) -> None:
        """Handle general request processing error."""
        # Include any generated tokens if this is an active request
        if isinstance(state.request_id, str):
            state.generated_tokens = self.scheduler.get_active_request_static_outputs(state.request_id)
        else:
            state.generated_tokens = []
        # Actual failing of the request
        self.output_router.fail_and_deliver(state, error)
        # Children not forked yet fail too, otherwise callers waiting for every return sequence would hang
        for i in range(state.num_children):
            self.output_router.fail_and_deliver(state.fork(f"{state.request_id}__child#{i}"), error)

    def prepare_next_batch(self) -> bool:
        """Prepare tensors and metadata for the next model forward pass. Returns True if there are requests to process,
        False otherwise."""

        # Communicate with the TP driver to retrieve new requests, cancellations and an eventual stop signal
        hard_stopping = self._update_tp_group_state()
        if hard_stopping:
            return False

        cancelled_states = self.scheduler.clear_cancelled_requests()
        # Also free CPU-offloaded cache for cancelled states. This is CPU-only, so it isn't batched like D2H transfers
        for state in cancelled_states:
            self.offloading_manager.free_request_cpu_cache(state)
        if not self.scheduler.has_pending_requests():
            return False

        # Schedule the next batch of requests
        scheduled_batch = self.scheduler.schedule_batch(self.max_batch_tokens, self.cache.max_tokens_read)

        # If the scheduled_batch is None, it means the cache is full and no requests can be scheduled. We loop over
        # active requests and offload enough so that the remaining ones can all be scheduled. The loop is necessary
        # because of prefix sharing: offloading a fully shared request has 0 impact. Its termination is guaranteed.
        while scheduled_batch is None:
            # Stop case: no request can be offloaded
            if not self.offloading_manager.offload_requests():
                raise RuntimeError("No requests can be scheduled and no requests can be offloaded.")
            # Otherwise, the loop has offloaded at least one request, and we try scheduling again.
            scheduled_batch = self.scheduler.schedule_batch(self.max_batch_tokens, self.cache.max_tokens_read)

        # If the list of scheduled requests is empty, it means we have no requests to process anymore
        if scheduled_batch.is_empty:
            return False
        # If some active requests could not get new blocks, offload enough of them so it won't happen again next batch
        if self.scheduler.starved_requests:
            self.offloading_manager.offload_requests()  # NOTE: this only offload non-scheduled requests

        # Restore any CPU-offloaded requests that were just scheduled
        self.offloading_manager.restore_scheduled_requests(scheduled_batch.requests)

        # If inputs are static sized, eg. for compile, we find the padded sizes of the queries and keys/values
        self.model_runner.maybe_pad_inputs(scheduled_batch)

        self.inputs_and_outputs.prepare_batch_tensors(scheduled_batch, logits_processors=self.logit_processor)
        return True

    def update_batch(self) -> None:
        """Update request states based on generated tokens."""
        requests_in_batch, new_tokens, logprobs = self.inputs_and_outputs.prepare_batch_update()
        current_logits_index = 0
        pending_outputs = []
        for future_state in requests_in_batch:
            state = future_state.state
            # Early return if the request was finished, failed or offloaded between scheduling and update (async mode)
            if state.status in (RequestStatus.FINISHED, RequestStatus.FAILED, RequestStatus.PENDING):
                if self.use_async_batching:
                    # Skip this request, but still consume its token from new_tokens if it had one
                    if future_state.has_new_token:
                        current_logits_index += 1
                    continue
                raise RuntimeError(f"Tried to update {state.status.name} request {state.request_id} in sync mode.")
            # Register the blocks completed in this forward pass (before the token update may finish the request)
            self.cache.mark_complete_blocks(state, future_state.complete_blocks)
            # If the request has a new token, it means prefill has already ended or just finished
            if future_state.has_new_token:
                # If there is just one temporary token, it means prefill just ended
                if state.generated_len() == 0:
                    state.status = RequestStatus.DECODING

                token = new_tokens[current_logits_index]
                logprob = logprobs[current_logits_index] if logprobs is not None else None
                current_logits_index += 1

                # Update the request and stop if it is complete
                is_finished = state.update_and_check_completion(token, logprob)
                # If the request is finished, we can schedule new requests again
                if is_finished:
                    self.scheduler.finish_request(state.request_id)
                    self.scheduler.block_new_requests = False
                # If the next token can't fit in the cache even if the request is alone, fail it. The current length
                # counts the tokens in flight, so this check holds in async mode too.
                elif not self.cache.can_hold_request(state.current_len() + 1):
                    # TODO: in async mode, the token in flight may be an EOS or the last one allowed by max_new_tokens,
                    # which would end the request instead
                    error = RuntimeError(
                        f"Request {state.request_id} filled the KV cache before its end or max_new_tokens: it needs "
                        f"{state.current_len() + 1} tokens, but the KV cache holds at most "
                        f"{self.cache.max_single_request_tokens} tokens for a single request."
                    )
                    self._handle_request_error(error, state)
                    self.scheduler.finish_request(state.request_id)
                    self.scheduler.block_new_requests = False
                    continue  # no need to add to pending outputs because _handle_request_error takes care of it

                if state.streaming or state.status == RequestStatus.FINISHED:
                    pending_outputs.append(state.to_generation_output())

        if pending_outputs:
            self.output_router.deliver_batch(pending_outputs)

        # If some requests need to be forked, we do it now. The block copies run on the compute stream so they cannot
        # race with the in-flight forward when async batching is used.
        if self.scheduler._requests_to_fork:
            self.cache.pool.try_to_free_sectors()  # once to maximize the nb of free sectors available for the forks

            # Loop over the requests to fork and accumulate the block copies to do
            fork_src_and_dst = {name: ([], []) for name in self.cache.cache_allocators}
            while self.scheduler._requests_to_fork:
                # Get the number of children and reset it so the request is not forked again
                state_to_fork = self.scheduler._requests_to_fork.pop()
                num_children = state_to_fork.num_children
                state_to_fork.num_children = 0
                new_request_ids = [f"{state_to_fork.request_id}__child#{i}" for i in range(num_children)]
                # Fork the cache of as many children as it can hold and register them as active requests
                forked_ids = self.cache.prepare_fork_request(state_to_fork, new_request_ids, fork_src_and_dst)
                for new_request_id in forked_ids:
                    self.scheduler.active_requests[new_request_id] = state_to_fork.fork(new_request_id)
                # Children that did not fit become new pending requests instead, prefilled from scratch
                for new_request_id in new_request_ids[len(forked_ids) :]:
                    child_state = state_to_fork.create_equivalent_initial_request()
                    child_state.request_id = new_request_id
                    self.scheduler.add_waiting_request(child_state)

            # Actually perform the block copies
            with stream_context(self.inputs_and_outputs.compute_stream):
                self.cache.perform_cache_copy(fork_src_and_dst)

    def has_pending_requests(self) -> bool:
        """Check if there are any active or waiting requests."""
        return self.scheduler.has_pending_requests()

    def handle_batch_error(self, error):  # TODO: this is dead code, deprecate it and the rest
        """Handle errors during batch processing."""
        failed_future_states = self.inputs_and_outputs.prepare_batch_update()[0]
        for future_state in failed_future_states:
            self._handle_request_error(error, future_state.state)
            self.scheduler.finish_request(future_state.state.request_id)

    def fail_all_requests(self, error: Exception) -> None:
        """Fail all active requests with the given error."""

        requests = list(self.scheduler.active_requests.values())
        for state in requests:
            self._handle_request_error(error, state)
            self.scheduler.finish_request(state.request_id)

        # Also fail any requests in the waiting queue
        self.offloading_manager.free_all_waiting_cpu_caches()
        for req_id in list(self.scheduler.waiting_requests.keys()):
            state = self.scheduler.waiting_requests.pop(req_id)
            self._handle_request_error(error, state)

        # Clear the ordering queue
        self.scheduler.waiting_requests_order.clear()

    @torch.no_grad()
    def _generation_step(self, model: nn.Module) -> None:
        """Perform a single generation step."""
        # Retrieve the model kwargs with or without padding. After this function returns, everything happens on the
        # device. Hence, to make the limit clear, this is left out of the model runner scope.
        batch_data = self.inputs_and_outputs.get_model_kwargs()

        # This takes care of the forward pass, logits processing, and sampling. After this returns, the compute is
        # scheduled on the device's compute stream, but may not have finished yet. A batch with no query token, eg. a
        # request waiting to be forked, has nothing to compute: it only goes through the step to get updated.
        if batch_data["max_length_q"] > 0:
            self.model_runner.compute_batch(model, batch_data)

        # This initiates the transfer of the outputs to the host. It is blocking in sync mode and non-blocking in async
        # mode.
        self.inputs_and_outputs.retrieve_device_outputs()

    @torch.no_grad()
    def warmup(self, model: nn.Module) -> None:
        """Pre-capture CUDA graphs (or trigger compile warmup) for varlen and decode batches. In async mode, both IO
        pairs are warmed up since each has its own graph buffer and static tensors. Varlen batches are warmed up at
        the largest possible `(q, kv)` sizes so subsequent captures fit inside it without growing the pool."""
        self.model_runner.warmup(model)


# Manager Class (User Interface)
class ContinuousBatchingManager:
    """Manager for handling continuous batching of generation requests. It provides a user interface for submitting
    generation requests, retrieving results, and managing the background generation thread. This class should not be
    created directly, but through one of the following entry points (all methods of the `ContinuousMixin` mixin):
    - `init_continuous_batching`
    - `continuous_batching_context_manager`
    - `generate_batch`

    Args:
        model (`ProtoPretrainedModel`):
            The language model used for generation, which will be switched to a continuous batching-friendly attention
            implementation.
        generation_config (`GenerationConfig`):
            Configuration parameters that control how text is generated during inference.
        continuous_batching_config (`ContinuousBatchingConfig`):
            Configuration parameters that define the behavior of the continuous batching system, such as queue sizes
            and processor settings.
        workload_hints (`WorkloadHints`, *optional*):
            Optional hints about the expected workload to assist in initializing the continuous batching system.
    """

    def __init__(
        self,
        model: ProtoPretrainedModel,
        generation_config: GenerationConfig,
        continuous_batching_config: ContinuousBatchingConfig,
        workload_hints: WorkloadHints | None = None,
    ) -> None:
        """Initialize the continuous batching manager.

        Args:
            model: The language model for generation
            generation_config: Configuration for generation parameters
            continuous_batching_config: Configuration for continuous batching parameters
            workload_hints: Workload hints for the continuous batching initialization (optional)
        """
        # Accumulators for request handling
        self.input_queue: queue.Queue[RequestState] = queue.Queue(maxsize=continuous_batching_config.max_queue_size)
        self.cancel_queue: queue.Queue[str] = queue.Queue()
        self._request_counter = 0
        self._request_lock = threading.Lock()
        self._wake_up_loop = threading.Event()

        # Processor-related attributes
        self.background_thread_status = BackgroundThreadStatus()
        self.output_router = OutputRouter()
        self.batch_processor: ContinuousBatchProcessor | None = None
        self._generation_thread = None

        # Control flow attributes
        self.warmed_up = False  # Set to True after warmup is completed. Useful for persistent managers.

        # Model-related attributes
        self._original_attn_impl = None  # needs to be set before the model is switched to paged attention
        self.switch_to_cb_friendly_attn(model, continuous_batching_config.auto_switch_to_flash)
        self.model = model.eval()

        # Generation config related attributes
        self.generation_config = generation_config
        num_return_sequences = getattr(generation_config, "num_return_sequences", None)
        self.num_return_sequences = num_return_sequences if num_return_sequences is not None else 1

        # Initialize TP-related attributes
        self.distributed_helper = DistributedHelper(
            device_mesh=getattr(self.model, "_device_mesh", None),
            cpu_group_timeout=continuous_batching_config.cpu_group_timeout,
            tp_plan=getattr(self.model, "tp_plan", {}),
        )
        self.is_tp_driver = self.distributed_helper.is_tp_driver
        # If TP is on, check if NCCL graph mixing is disabled (helps with performance)
        if continuous_batching_config.disable_nccl_graph_mixing:
            self.distributed_helper.maybe_warn_nccl_graph_mixing()

        # Turn the classic logits processors into a CB-friendly version
        self.logit_processor = ContinuousBatchingLogitsProcessorList(
            logits_processor=self.model._get_logits_processor(generation_config),
            per_request_processors=continuous_batching_config.per_request_processors,
            drop_unsupported_processors=continuous_batching_config.drop_unsupported_processors,
        )

        # Fully resolve the continuous batching config now that we have the model, the config and the logit processor
        self.continuous_batching_config = resolve_continuous_batching_config(
            config=self.model.config.get_text_config(),
            cb_config=continuous_batching_config,
            workload_hints=workload_hints,
            device=model.device,
        )
        # This is an approximation until the cache is created: it will infer the correct value in cache.__init__
        self._use_prefix_sharing = self.continuous_batching_config.allow_block_sharing
        # The activations of a batch measured by the sizing probe, kept for the caches re-created with the same size
        self._activation_sizes: tuple[float, ...] | None = None

        # For MPS, warn if the torch version is old enough to cause performance issues
        if self.model.device.type == "mps" and not is_torch_greater_or_equal("2.14", accept_dev=True):
            logger.warning(
                f"Continuous batching on MPS with torch {torch.__version__} is slow and memory-hungry (cache reads "
                "and memory allocation are much slower than on torch >= 2.14). For correct performance, please upgrade "
                "to torch >= 2.14."
            )

    def switch_to_cb_friendly_attn(self, model: ProtoPretrainedModel, auto_switch_to_flash: bool = True) -> None:
        """Switch the attn implementation of the text model to one that is CB compatible. If auto_switch_to_flash is
        True, and the attn implementation is SDPA or eager, also switch to flash if it is supported and available.

        Args:
            model (`ProtoPretrainedModel`):
                The model whose text model's attention implementation will be modified
            auto_switch_to_flash (`bool`, *optional*, defaults to `True`):
                A boolean flag that, when true and the current implementation is SDPA or eager, attempts to switch to a
                supported flash attention version if the model runs in half precision
        """
        # Retrieve the text model and config: the rest is left untouched
        text_config = model.config.get_text_config()
        text_model = model if text_config is model.config else model.get_decoder()
        # The self._original_attn_impl is set only if the attn implementation is changed (makes this fn idempotent)
        original_attn_impl = text_config._attn_implementation
        target_implem = original_attn_impl

        # Check if flash attention is supported and available
        flash_supported = text_model._supports_flash_attn
        is_flash = is_flash_attention_requested(requested_attention_implementation=target_implem)
        is_paged = target_implem == "paged|eager"
        # Flash attention only runs in half precision: a model in another dtype (e.g. float32) is not switched
        is_half_precision = text_model.dtype in (torch.float16, torch.bfloat16)
        if not is_flash and not is_paged and flash_supported and is_half_precision and auto_switch_to_flash:
            # Try to use FA3, then FA2, then give up. Both regular package or kernels is fine.
            if is_flash_attn_3_available(kernels_fallback_ok=True):
                version = 3
            elif is_flash_attn_2_available(kernels_fallback_ok=True):
                version = 2
            # TODO: add FA4 to this list
            else:
                version = None
            # Change and warn
            msg = "Continuous batching is much better when using flash attention."
            if version is not None:
                target_implem = f"flash_attention_{version}"
                logger.warning(
                    f"{msg} Switching from {original_attn_impl} to {target_implem}. If you need to use eager or sdpa, "
                    "set `auto_switch_to_flash=False` in the continuous batching config."
                )
            else:
                logger.info(f"{msg} Consider using a flash `attn_implementation` when loading the model.")

        # If the implementation is still eager, switch to paged|eager to avoid a crash
        target_implem = "paged|eager" if target_implem == "eager" else target_implem

        # Check the implementation is valid for CB
        is_flash = is_flash_attention_requested(requested_attention_implementation=target_implem)
        if not (target_implem in ["paged|eager", "sdpa"] or is_flash):
            raise ValueError(
                f"Implementation {target_implem} is not supported for continuous batching. Use 'paged|eager', 'sdpa' "
                "or a flash implementation instead."
            )

        # If the target implementation is different from the original, set it and save the original
        if target_implem != original_attn_impl:
            text_model.set_attn_implementation(target_implem)
            self._original_attn_impl = original_attn_impl

    def warmup(self) -> None:
        """Pre-capture CUDA graphs for varlen and decode batches by running dummy batches. Initializes the batch
        processor if not already done."""
        if self.batch_processor is None:
            self.batch_processor = self._get_batch_processor()
        self.batch_processor.warmup(self.model)
        self.warmed_up = True

    # --------------------------------------------- CONTROL FLOW METHODS --------------------------------------------- #

    def is_running(self) -> bool:
        """Returns True if the background generation thread has been started and is still alive.

        Returns:
            `bool`: A boolean indicating whether the background generation thread has been started and is still alive.
        """
        return self._generation_thread is not None and self._generation_thread.is_alive()

    def start(self) -> None:
        """Start the background generation thread."""
        if self.is_running():
            logger.warning("Manager thread is already running.")
            return None
        self.background_thread_status.clear()
        # Inference mode is thread-local: run the generation loop with the same inference mode as the caller
        use_inference_mode = torch.is_inference_mode_enabled()
        self._generation_thread = threading.Thread(
            target=self._run_generation_loop, kwargs={"use_inference_mode": use_inference_mode}
        )
        self._generation_thread.start()

    def stop(
        self,
        block: bool = True,
        timeout: float | None = None,
        keep_for_next_session: bool = False,
        hard_stop: bool = False,
    ) -> None:
        """Stop the background generation thread. If the `block` flag is set to True, then this method waits for the
        thread to stop for a maximum time of `timeout` seconds (None means no timeout). If the `keep_for_next_session`
        flag is set to True, then the manager is cached on the model for future use. If the `hard_stop` flag is set,
        the background generation thread will be stopped immediately and pending requests will be failed.

        Args:
            block (`bool`, *optional*, defaults to `True`):
                If True, waits for the background thread to stop for a maximum duration specified by `timeout` seconds;
                if False, returns immediately without waiting.
            timeout (`float`, *optional*):
                The maximum number of seconds to wait for the background thread to stop when `block` is True; None
                indicates no timeout limit.
            keep_for_next_session (`bool`, *optional*, defaults to `False`):
                If True, caches the manager on the model for reuse in future sessions instead of clearing it.
            hard_stop (`bool`, *optional*, defaults to `False`):
                If True, stops the background thread immediately and fails any pending requests rather than flushing
                them.
        """

        # We expect the batch processor to be initialized at this point. Warn otherwise.
        if self.batch_processor is None:
            logger.warning("\nBatch processor was not initialized.")

        # If the manager is not started, warn and return.
        if self._generation_thread is None:
            msg = "Manager not started."
            if keep_for_next_session:
                msg += " Hence the unstarted manager will not be kept for next session."
            logger.warning(msg)
            return None

        # Stopping and pausing are conflicting operations: a thread inside a pause cannot stop the manager, because that
        # would deadlock (pause waits for the stop to complete, stop hangs because the loop is paused)
        if self.background_thread_status.is_pause_requested(local=True):
            raise RuntimeError(
                "Cannot stop the manager from inside a pause: the generation loop is paused and cannot exit, so "
                "this would wait forever. Leave the `pause` context before calling `stop`."
            )

        # Signal the background thread to stop
        stop_trigger_time = perf_counter()
        stop_status = BackgroundThreadStatus.HARD_STOP if hard_stop else BackgroundThreadStatus.FLUSH_AND_STOP
        self.background_thread_status.request_stop(stop_status, self.distributed_helper.global_rank)
        # And maybe wait for that to happen
        if block:
            self.join(stop_trigger_time, timeout)

        # If the manager is not being kept for next session, we clear the batch processor
        if not keep_for_next_session:
            self.batch_processor = None
        # Otherwise, we keep the batch processor and cache the manager as a model attribute
        else:
            logger.info("Continuous batching manager will be kept for next session.")
            self.model._cached_continuous_batching_manager = self  # type: ignore

        # Restore the original attention implementation (on the text model only, as it is the only one switched)
        if self._original_attn_impl is not None:
            text_config = self.model.config.get_text_config()
            text_model = self.model if text_config is self.model.config else self.model.get_decoder()
            text_model.set_attn_implementation(self._original_attn_impl)
            self._original_attn_impl = None

        # In all cases, a little cleanup is good
        gc.collect()
        if hasattr(device_module := torch.get_device_module(), "empty_cache"):
            device_module.empty_cache()

    def join(self, stop_trigger_time: float, timeout: float | None = None) -> None:
        """Wait for the background thread to finish. Wait can be capped using the timeout argument (in seconds).

        Args:
            stop_trigger_time (`float`):
                The timestamp when the stop signal was sent to the background thread, used to calculate how long the
                thread took to stop.
            timeout (`float`, *optional*):
                An optional maximum duration in seconds to wait for the thread to finish; if not provided, the method
                waits indefinitely.
        """
        # Early return if the thread is not running
        if self._generation_thread is None:
            return None
        # Join (maybe w/ timeout) and check if the thread is still alive afterwards. If it is, then it means the thread
        # is still running despite the stop signal, so we warn the user who might expect otherwise.
        self._generation_thread.join(timeout=timeout)
        if self._generation_thread.is_alive():
            logger.warning(f"Generation thread did not exit after join timeout ({timeout}).")
        else:
            end = perf_counter()
            logger.info(f"Background generation thread stopped after {end - stop_trigger_time:.2f}s.")
            self._generation_thread = None

    def destroy(self) -> None:
        """Terminate the manager and release distributed resources. Safe to call multiple times. After calling this,
        the manager cannot be restarted."""
        if self.is_running():
            self.stop(block=True, keep_for_next_session=False)
        self.distributed_helper.destroy_cpu_comm_group()

    @contextmanager
    def pause(self, release_memory: bool = False, reset_prefix_cache: bool = False) -> Generator[int | None]:
        """A context manager that pauses the generation loop, so the calling thread can use the model, typically to
        update it in place. The thread only enters this context once the loop is paused, and the loop resumes on exit,
        keeping its cache and its in-flight requests: nothing is drained and no request is lost.
        Several threads may hold the pause at the same time, and the loop resumes once the last one leaves.
        If TP is on, all ranks must enter this context, otherwise other ranks will hang forever.
        If `release_memory` is True, the KV cache is offloaded to host and the device memory is freed. When the
        generation loop resumes, it copies it back to the device (captured graphs are dropped and captured again if the
        cache comes back at a different address). The host-side buffer is kept alive for future releases.
        If `release_memory` is True, this yields the number of bytes released by this thread, or 0 if the cache was
        already released. If `release_memory` is False, this yields None.
        If `reset_prefix_cache` is True, the prefix cache is reset when the pause ends, before the loop runs anything
        with the new weights. Use it when you update the weights inside the pause. Under TP, pass the same value on
        every rank. If another thread already holds the pause, the reset only happens one step after the pause ends.

        Args:
            release_memory (`bool`, *optional*, defaults to `False`):
                If True, offloads the KV cache to host memory and frees device memory; if False, no memory is released.
                This parameter defaults to False.
            reset_prefix_cache (`bool`, *optional*, defaults to `False`):
                Whether to reset the prefix cache when the pause ends. Set it when you update the weights inside the
                pause.

        Returns:
            `Generator[int | None]`: Yields the number of bytes released by this thread if `release_memory` is True,
            otherwise yields None.
        """
        # Error out if the caller asks for a pause while no generation loop is running
        if not self.is_running():
            raise RuntimeError("Cannot pause generation while no generation loop is running.")

        self.background_thread_status.acquire_pause(self._wake_up_loop, reset_prefix_cache)
        try:
            released_bytes = None
            if release_memory:
                # Make sure the batch processor is still there
                if self.batch_processor is None:
                    raise RuntimeError("Cannot release the KV cache: the manager was stopped during the pause.")
                released_bytes = self.batch_processor.cache.release_memory()
            yield released_bytes
        finally:
            self.background_thread_status.release_pause()

    def reset_prefix_cache(self) -> None:
        """Resets the prefix cache: requests submitted after this call never reuse the keys and values cached before
        it, for example after the weights of the model changed. Requests in flight keep their cache. The generation
        loop applies the reset at its next step, on all TP ranks, so it can be called from any rank."""
        self.background_thread_status.request_prefix_cache_reset()

    # ---------------------------- REQUEST SUBMISSION, CANCELLATION AND RETRIEVAL METHODS ---------------------------- #

    def add_request(
        self,
        input_ids: list[int],
        request_id: str | None = None,
        max_new_tokens: int | None = None,
        streaming: bool = False,
        record_timestamps: bool = False,
        eos_token_id: int | list[int] | None = None,
        **logit_processor_kwargs: Any,
    ) -> str | None:
        """Add a new generation request to the queue. If the process is not a TP driver, this is a no-op.

        Args:
            input_ids: Input token IDs to use as prompt
            request_id: Optional custom request ID (auto-generated if None)
            max_new_tokens: Maximum number of new tokens to generate
            streaming: Whether to stream tokens as they're generated
            record_timestamps: Whether to record timestamps for each generated token
            eos_token_id: End-of-sequence token ID(s)
            logit_processor_kwargs: Keyword arguments for the logits processor.

        Returns:
            str | None: The request ID if the process is a TP driver, None otherwise.
        """
        # If this process is not a TP driver, request submission is a no-op
        if not self.is_tp_driver:
            return None
        # If the manager is not accepting new requests, stop here.
        denial_msg = self.background_thread_status.can_accept_new_requests()
        if denial_msg is not None:
            preview = f"{input_ids[:3]}"[:-1] + ", ..., " + f"{input_ids[-3:]}"[1:]
            logger.warning(f"{denial_msg}. Request with ids {preview} will be dropped.")
            return None

        if request_id is None:
            with self._request_lock:
                request_id = f"req_{self._request_counter}"
                self._request_counter += 1
        max_new_tokens = self.generation_config.max_new_tokens if max_new_tokens is None else max_new_tokens
        eos_token_id = self.generation_config.eos_token_id if eos_token_id is None else eos_token_id

        # NOTE: do we want to handle a case when the user wants token ids returned instead of decoded text?
        state = RequestState(
            request_id=request_id,
            initial_tokens=list(input_ids),
            num_children=self.num_return_sequences - 1,
            record_timestamps=record_timestamps,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            streaming=streaming,
            logit_processor_kwargs=logit_processor_kwargs,
        )

        # Use block=True with timeout to handle backpressure if queue is full
        self.input_queue.put(state, block=True, timeout=10)
        self._wake_up_loop.set()
        return request_id

    def add_requests(
        self,
        inputs: list[list[int]],
        max_new_tokens: int | None = None,
        streaming: bool = False,
        record_timestamps: bool = False,
        **logit_processor_kwargs: Any,
    ) -> list[str]:
        """Utility function to batch `add_request` and return their IDs. Check its documentation for more details.

        Args:
            inputs (`list[list[int]]`):
                A list of lists containing integer token IDs representing the input sequences for each request.
            max_new_tokens (`int`, *optional*):
                An optional integer specifying the maximum number of new tokens to generate for each request, or None
                to use the default from the generation config.
            streaming (`bool`, *optional*, defaults to `False`):
                A boolean flag indicating whether to stream the generated tokens for the requests.
            record_timestamps (`bool`, *optional*, defaults to `False`):
                A boolean flag indicating whether to record timestamps during the generation process.

        Returns:
            `list[str]`: A list of string identifiers corresponding to the added requests.
        """
        # Infer the request ids of all incoming requests
        num_requests = len(inputs)
        with self._request_lock:
            request_ids = [f"req_{i}" for i in range(self._request_counter, self._request_counter + num_requests)]
            self._request_counter += num_requests
        # If there is prefix sharing, we sort the inputs to maximize cache hits but keep the order of the requests
        ids_and_inputs = list(zip(request_ids, inputs))
        if self._use_prefix_sharing:
            ids_and_inputs = sorted(ids_and_inputs, key=lambda x: x[1], reverse=True)
        # EOS determination order: generation config -> model config -> -1 (no EOS)
        eos_token_id = self.generation_config.eos_token_id
        eos_token_id = self.model.config.eos_token_id if eos_token_id is None else eos_token_id
        eos_token_id = -1 if eos_token_id is None else eos_token_id
        # Add requests in order
        for request_id, input_ids in ids_and_inputs:
            self.add_request(
                input_ids=input_ids,
                request_id=request_id,
                max_new_tokens=max_new_tokens,
                streaming=streaming,
                record_timestamps=record_timestamps,
                eos_token_id=eos_token_id,
                **logit_processor_kwargs,
            )
        return request_ids

    def cancel_request(self, request_id: str) -> None:
        """Cancel a request by its ID. If this called from a process that is not a TP driver, it's a no-op: only TP
        driver processes interact with the manager.

        Args:
            request_id (`str`):
                The unique identifier of the request to cancel.
        """
        if self.is_tp_driver:
            self.cancel_queue.put(request_id)
            self._wake_up_loop.set()

    # TODO (remi-or) : handle benchmarking properly when updating / fixing the requeue logic
    # TODO (remi-or) : this NEEDS to get fixed in a future PR -- it's quite wasteful
    def get_result(self, request_id: str | None = None, timeout: float | None = None) -> GenerationOutput | None:
        """Retrieve one result from the output queue. If an ID is provided, returns the first matching request. If a
        timeout is provided, returns None after the timeout (in seconds).

        Args:
            request_id (`str`, *optional*):
                An optional string identifier to filter results; if provided, only the first matching request is
                returned.
            timeout (`float`, *optional*):
                An optional float specifying the maximum time in seconds to wait for a result before returning None.

        Returns:
            `GenerationOutput | None`: The `GenerationOutput` object corresponding to the retrieved result, or `None`
            if no matching result is available within the timeout or if the background thread has stopped.
        """
        # Stop if the output queue is empty and the bg thread is not going to produce new results (crashed or stopped)
        if self.output_router.output_queue.empty():
            if self._generation_thread is None or self.background_thread_status.fatal_error is not None:
                return None
        # Otherwise, wait for a result from the output queue
        try:
            result = self.output_router.output_queue.get(block=True, timeout=timeout)
            if request_id is not None and result.request_id != request_id:
                self.output_router.output_queue.put(result)
                return None
            return result
        except queue.Empty:
            return None

    def __iter__(self):
        """Iterate over results as they become available, until the generation thread has stopped and all of its
        results have been retrieved."""
        # Check the thread before the queue: once the thread is dead, all of its results are already in the queue
        while self.is_running() or not self.output_router.output_queue.empty():
            result = self.get_result(timeout=0.1)
            if result is not None:
                yield result

    def request_id_iter(self, request_id: str) -> Generator[GenerationOutput]:
        """Iterate over results matching a specific request id (blocking). Uses the shared output queue with requeue.
        For high-concurrency serving, use :meth:`register_result_handler` instead.
        """
        # This loops until the generation thread dies or the request finishes
        while self.is_running():
            result = self.get_result(request_id=request_id, timeout=0.1)
            if result is not None:
                yield result
                if result.is_finished():
                    return
        # The thread is dead, so no new results will come and the queue size is fixed. Go through the queue only once:
        # `get_result` requeues results of other requests, so looking for a request that isn't there could loop forever
        for _ in range(self.output_router.output_queue.qsize()):
            result = self.get_result(request_id=request_id, timeout=0)
            if result is not None:
                yield result
                if result.is_finished():
                    return

    def register_result_handler(self, request_id: str, callback: Callable) -> None:
        """Register a callback for result delivery (streaming or non-streaming).

        The callback is invoked on the event loop via ``call_soon_threadsafe`` each time a result is produced for this
        request. For streaming requests, this happens on every token; for non-streaming, only on completion. The handler
        is automatically cleaned up when the request finishes.

        Args:
            request_id (`str`): The request ID to receive outputs for.
            callback (`callable`): Called with a ``GenerationOutput`` for each result.
        """
        loop = asyncio.get_running_loop()

        def _auto_cleanup(result):
            callback(result)
            if result.is_finished():
                with self.output_router._lock:
                    self.output_router.result_handlers.pop(request_id, None)

        with self.output_router._lock:
            self.output_router.result_handlers[request_id] = (_auto_cleanup, loop)

    # ---------------------------------------- BACKGROUND THREAD ONLY METHODS ---------------------------------------- #

    def _generation_loop_body(self, batch_processor: ContinuousBatchProcessor, bootstrapping: bool) -> bool:
        """Body of the generation loop. Returns True if the loop should continue, False otherwise. Behaves differently
        if this is for bootstrapping an async run: in that case, there is no need to update the batch, and the first
        step should exit the bootstrapping loop."""
        # If some request is available, perform a generation step
        requests_available = batch_processor.prepare_next_batch()
        if requests_available:
            self._generation_step()
            self.current_batch += 1
            if bootstrapping:  # no update when bootstrapping an async batching generation
                return False
            else:
                batch_processor.update_batch()
                return True
        # Stop waiting if the TP group is hard-stopping
        elif self.background_thread_status.tp_status == BackgroundThreadStatus.HARD_STOP:
            return False
        # Stop waiting if the TP group is flushing and there are no pending requests
        elif (
            self.background_thread_status.tp_status == BackgroundThreadStatus.FLUSH_AND_STOP
            and not batch_processor.has_pending_requests()
        ):
            return False
        # Otherwise, we wait for new requests and retry
        else:
            self._wake_up_loop.wait(timeout=0.1)  # wait for new requests instead of busy-spinning.
            self._wake_up_loop.clear()
            return True

    def _run_generation_loop(self, use_inference_mode: bool) -> None:
        """Main processing loop running in the background thread, in the caller's inference mode."""
        batch_processor = None
        torch_cm = torch.inference_mode if use_inference_mode else torch.no_grad

        with torch_cm():
            # Everything is inside this try / except / finally block so we can handle critical errors gracefully
            try:
                # Scope the device for the generation loop (thread-scoped)
                if self.model.device.type == "cuda" and self.model.device.index is not None:
                    torch.cuda.set_device(self.model.device)

                # Start the generation loop
                batch_processor = self._get_batch_processor()
                self.batch_processor = batch_processor  # register the batch processor for main thread access
                self.current_batch = 0

                # If using the async API, we bootstrap the first batch w/out update
                if batch_processor.use_async_batching:
                    while self._generation_loop_body(batch_processor, bootstrapping=True):
                        pass

                # The loop continues until a stop signal has been broadcasted in the TP group
                while self._generation_loop_body(batch_processor, bootstrapping=False):
                    pass

                # In async mode, the last batch's results are still in flight: switch to the right IO pair and process
                # them. Also happens for a hard stop, since the results are already available on the device
                if isinstance(batch_processor.inputs_and_outputs, ContinuousBatchingAsyncIOs):
                    async_ios = batch_processor.inputs_and_outputs
                    async_ios.current_pair = 1 - async_ios.current_pair
                    batch_processor.update_batch()

                # This should be a no-op unless a user asked for a hard stop
                error = RuntimeError(
                    f"Generation loop finished before this request completed w/ {self.background_thread_status.tp_status = }"
                )
                self._fail_all_remaining_requests(error, batch_processor)

            # All exceptions are caught here so we can shut down the thread and TP group as gracefully as possible
            except Exception as e:
                logger.error(f"Error in generation loop: {e}", exc_info=True)
                self._handle_critical_error(e, batch_processor)
            finally:
                self.background_thread_status.mark_as_stopped()
                logger.info("Generation loop finished and background thread exited successfully.")

    def _generation_step(self) -> None:
        """Perform a single generation step. This is mostly cuda graphed"""
        if self.batch_processor is None:
            raise RuntimeError("Tried to perform a generation step before the batch processor was initialized.")
        self.batch_processor._generation_step(self.model)

    def _get_batch_processor(self) -> ContinuousBatchProcessor:
        """Create a new batch processor. If an already initialized batch processor exists, it is reset and returned."""
        # Early return if a batch processor exists already
        batch_processor = getattr(self, "batch_processor", None)
        if isinstance(batch_processor, ContinuousBatchProcessor):
            batch_processor.reset()
            return batch_processor

        # Run a forward pass to get the shapes of the tensors each layer caches
        cached_tensor_meta = hook_cached_tensor_meta(self.model, num_tokens=16)

        # Unless the size of the cache is set, measure the memory a batch needs and fill the rest with cache
        if self.continuous_batching_config.num_sectors is None and self.continuous_batching_config.num_blocks is None:
            # TODO: each non-persistent manager runs the probe again. The measured sizes depend on the model + config,
            # not on free memory, so we could keep them on the model and only recompute the number of sectors.
            num_sectors = self._run_probe_and_infer_num_sectors(cached_tensor_meta)

            # TP ranks must align to the minimal number of sectors across the group to stay in sync
            if self.distributed_helper.tp_size > 1:
                sync = torch.tensor([num_sectors], device=self.model.device, dtype=torch.int64)
                self.distributed_helper.tp_all_reduce_min(sync)
                num_sectors = int(sync.item())
            self.continuous_batching_config.num_sectors = num_sectors

        batch_processor = self._build_cache_and_batch_processor(cached_tensor_meta, self.continuous_batching_config)
        # Before any graph is captured, reserve the memory the sizing planned for their activations
        if self._activation_sizes is not None:
            batch_processor.model_runner.reserve_graph_pool(*self._activation_sizes)
        # Memoize the size of the cache in the config, so a re-created cache gets the same size
        self.continuous_batching_config.num_sectors = batch_processor.cache.num_sectors
        # Update the approximation now that we know if there is prefix sharing
        self._use_prefix_sharing = batch_processor.cache.use_prefix_sharing
        return batch_processor

    def _build_cache_and_batch_processor(
        self,
        cached_tensor_meta: dict[int, list[tuple[torch.Size, torch.dtype, torch.device]]],
        continuous_batching_config: ContinuousBatchingConfig,
    ) -> ContinuousBatchProcessor:
        """Builds a batch processor with its cache and scheduler."""
        paged_attention_cache = PagedAttentionCache(
            config=self.model.config.get_text_config(),
            continuous_batching_config=continuous_batching_config,
            device=self.model.device,
            cached_tensor_meta=cached_tensor_meta,
            dtype=self.model.dtype,
        )

        # Disable the block table if the model has sliding window attention (TODO)
        if SLIDING_ATTENTION in paged_attention_cache.cache_allocators:
            continuous_batching_config.max_blocks_per_request = 0

        # Retrieve the scheduler class
        scheduler_cls = SCHEDULER_MAPPING.get(continuous_batching_config.scheduler_type, None)
        if scheduler_cls is None:
            logger.warning(f"Scheduler '{continuous_batching_config.scheduler_type}' not found. Defaulting to FIFO.")
            scheduler_cls = FIFOScheduler
        # Instantiate the actual scheduler
        scheduler = scheduler_cls(
            cache=paged_attention_cache,
            safety_margin=continuous_batching_config.safety_margin,
            max_requests_per_batch=continuous_batching_config.max_requests_per_batch,
        )

        # Create the batch processor
        return ContinuousBatchProcessor(
            cache=paged_attention_cache,
            config=self.model.config.get_text_config(),
            generation_config=self.generation_config,
            continuous_batching_config=continuous_batching_config,
            logit_processor=self.logit_processor,
            input_queue=self.input_queue if self.is_tp_driver else None,
            cancel_queue=self.cancel_queue if self.is_tp_driver else None,
            output_router=self.output_router,
            background_thread_status=self.background_thread_status,
            model_device=self.model.device,
            model_dtype=self.model.dtype,
            scheduler=scheduler,
            distributed_helper=self.distributed_helper,
        )

    def _run_probe_and_infer_num_sectors(
        self, cached_tensor_meta: dict[int, list[tuple[torch.Size, torch.dtype, torch.device]]]
    ) -> int:
        """Infers how many cache sectors fit in memory. To do that with real values, this function creates a temporary
        batch processor with a small cache and measures the memory cost of a batch. On devices that do not track peak
        memory (MPS, CPU) activations are not measured so CB relies on the margin left by `max_memory_percent` instead.
        Returns the number of sectors and saves the activation sizes for later use.
        """
        # Get the total memory available for CB on this device
        _, total, reserved, allocated = get_device_and_memory_breakdown()
        available = int((total - max(allocated, reserved)) * self.continuous_batching_config.max_memory_percent)
        # Activations are only measured on devices that track the peak of allocated memory
        memory_before_probe = pop_peak_memory(self.model.device)

        # Prepare the probe's config and build it
        probe_config = deepcopy(self.continuous_batching_config)
        probe_config.cpu_offload_space = 0.0  # a CPU swap pool would fault the measurements
        probe_config.num_blocks = ModelRunner._infer_probe_num_blocks(probe_config)
        try:
            probe = self._build_cache_and_batch_processor(cached_tensor_meta, probe_config)

            # The probe gives details about cache geometry
            bytes_per_cache_token = probe.inputs_and_outputs._bytes_per_cache_token()

            # And if memory tracking is available, we can measure static and transient memory usage
            probe_static_bytes, pre_lm_head_peak, read_cost, lm_head_peak = None, 0.0, 0.0, 0.0

            if memory_before_probe is not None:
                # Static cost
                memory_after_probe = pop_peak_memory(self.model.device)
                if memory_after_probe is None:
                    raise RuntimeError(f"The peak of allocated memory stopped being tracked on {self.model.device}.")
                probe_static_bytes = memory_after_probe[0] - memory_before_probe[0]
                # Transient cost, measured by running a few forwards
                pre_lm_head_peak, read_cost, lm_head_peak = probe.model_runner._measure_batch_activations(self.model)
        # The probe is not bounded by `max_memory_percent`, so the device itself can run out of memory
        except torch.OutOfMemoryError as error:
            raise MemoryError(
                f"Not enough memory for the sizing probe, which runs batches of {probe_config.max_batch_tokens} tokens "
                f"on a cache of {probe_config.num_blocks * probe_config.page_size} tokens. Lower `max_batch_tokens` or "
                "`max_requests_per_batch`, or set `num_blocks` to size the cache yourself and skip the probe."
            ) from error

        # If any batch kind uses CUDA graphs, all batches run in the graph pool, where we reserve the memory needed for
        # activations in one go, with some slack, to avoid fragmentation
        scale = 1 + ModelRunner._graph_pool_slack if any(self.continuous_batching_config.cuda_graph_booleans) else 1
        # Compute the number of sectors that fit in memory
        sizes = (pre_lm_head_peak * scale, read_cost * scale, lm_head_peak * scale)
        num_sectors = probe.cache._max_num_sectors(available, probe_static_bytes, bytes_per_cache_token, *sizes)

        # Free the probe before the real cache is built, and run garbage collection if the allocated memory isnt freed
        del probe
        memory_after_free = pop_peak_memory(self.model.device)
        if memory_before_probe is None or memory_after_free is None or memory_after_free[0] > memory_before_probe[0]:
            gc.collect()
        if hasattr(device_module := torch.get_device_module(), "empty_cache"):
            device_module.empty_cache()

        # Save the measured activation sizes
        self._activation_sizes = (pre_lm_head_peak, read_cost, lm_head_peak)
        return num_sectors

    def _handle_critical_error(self, error: Exception, batch_processor: ContinuousBatchProcessor | None) -> None:
        """Handle critical errors that terminate the generation loop."""
        # Request a hard stop., only on this rank. Other ranks will be notified at the comm
        self.background_thread_status.request_stop(
            status=BackgroundThreadStatus.HARD_STOP, global_rank=self.distributed_helper.global_rank
        )
        # Fail all remaining requests
        self._fail_all_remaining_requests(error, batch_processor)
        # After failing the remaining requests (and so retrieving their partial outputs), record the fatal error
        self.background_thread_status.record_fatal_error(error)
        # Communicate to other ranks in the TP group that the group is stopping (they could have not crashed)
        # Since the other processes need to reach the collective, it may take a few seconds to complete.
        self.distributed_helper.tp_all_reduce_state(0, BackgroundThreadStatus.HARD_STOP)

    def _fail_all_remaining_requests(self, error: Exception, batch_processor: ContinuousBatchProcessor | None) -> None:
        """Fail all remaining requests in the input queue and active requests."""
        # Fail pending requests in input queue
        try:
            while True:
                req_data = self.input_queue.get_nowait()
                if batch_processor is not None:
                    batch_processor._handle_request_error(error, req_data)
                else:
                    self.output_router.fail_and_deliver(req_data, error)
        except queue.Empty:
            pass
        # Fail active and waiting requests
        if batch_processor is not None:
            batch_processor.fail_all_requests(error)


class ContinuousMixin:
    """Mixin class for models to add continuous batching capabilities. Continuous batching has three entry points:
    - `init_continuous_batching`, which is the actual entry point for continuous batching
    - `continuous_batching_context_manager`, which itself is a wrapper around `init_continuous_batching`
    - `generate_batch`, which is really a wrapper around `continuous_batching_context_manager`

    They are defined in this order. Any change made to any of those three entry points should be reflected in the other
    two.
    """

    generation_config: GenerationConfig

    @torch.no_grad()
    def init_continuous_batching(
        self,
        generation_config: GenerationConfig | None = None,
        continuous_batching_config: ContinuousBatchingConfig | None = None,
        workload_hints: WorkloadHints | None = None,
    ) -> ContinuousBatchingManager:
        """Initialize a manager for continuous batching inference.

        Args:
            generation_config: An optional generation configuration, which may contain a CompileConfig object
            continuous_batching_config: An optional continuous batching configuration
            workload_hints: Optional WorkloadHints to help the continuous batching manager make better decisions for
                default values
        Returns:
            `ContinuousBatchingManager`: The manager instance to add requests and retrieve results.
        """
        # Mandatory attributes
        if not hasattr(self, "config") or not hasattr(self, "device") or not hasattr(self, "dtype"):
            raise AttributeError("Model must have 'config', 'device', and 'dtype' attributes.")

        # If a persistent manager is found we return it
        cached_manager = getattr(self, "_cached_continuous_batching_manager", None)
        if isinstance(cached_manager, ContinuousBatchingManager):
            logger.info(
                "Cached continuous batching manager found: it will be re-used instead of creating a new one. If you"
                " want to create a new manager, you should call `destroy_cached_continuous_batching_manager` first."
            )
            auto_switch_to_flash = cached_manager.continuous_batching_config.auto_switch_to_flash
            cached_manager.switch_to_cb_friendly_attn(self, auto_switch_to_flash)  # might have switched in .stop
            return cached_manager

        # Retrieve generation config
        gen_config = generation_config if generation_config is not None else self.generation_config
        if gen_config is None:
            raise ValueError("A GenerationConfig must be provided or set in the model.")
        # Warn about EOS
        if gen_config.eos_token_id is None:
            logger.warning("`eos_token_id` not set in GenerationConfig. Setting to -1 (disabled).")
            gen_config.eos_token_id = -1

        # Retrieve continuous batching config, or create it if none is provided
        if continuous_batching_config is None:
            if isinstance(getattr(gen_config, "continuous_batching_config", None), ContinuousBatchingConfig):
                logger.warning(
                    "Passing ContinuousBatchingConfig through GenerationConfig is deprecated. Please pass it separately"
                    " using the continuous_batching_config kwarg."
                )
                continuous_batching_config = gen_config.continuous_batching_config
            else:
                continuous_batching_config = ContinuousBatchingConfig()

        # Create and return the manager
        return ContinuousBatchingManager(
            model=self,
            generation_config=gen_config,
            continuous_batching_config=continuous_batching_config,
            workload_hints=workload_hints,
        )

    def destroy_cached_continuous_batching_manager(self) -> None:
        """Destroy the cached continuous batching manager and free GPU resources."""
        cached_manager = getattr(self, "_cached_continuous_batching_manager", None)
        if isinstance(cached_manager, ContinuousBatchingManager):
            cached_manager.destroy()
            delattr(self, "_cached_continuous_batching_manager")

    @contextmanager
    @torch.no_grad()
    def continuous_batching_context_manager(
        self,
        generation_config: GenerationConfig | None = None,
        block: bool = True,
        timeout: float | None = None,
        continuous_batching_config: ContinuousBatchingConfig | None = None,
        persistent_manager: bool = False,
        warmup: bool = True,
        workload_hints: WorkloadHints | None = None,
    ) -> Generator[ContinuousBatchingManager]:
        """A context manager to safely use the continuous batching manager. Arguments are similar to the ones of
        `init_continuous_batching`, except for:
            - block: whether to block the thread when stopping the manager. Default is True.
            - timeout: maximum time to wait for the thread to stop. Default is None (no timeout).
            - warmup: whether to pre-capture CUDA graphs at the largest sizes before running. Default is True.

        Args:
            generation_config (`GenerationConfig`, *optional*):
                An optional generation configuration to use for initializing the manager; if not provided, the model's
                default generation config is used.
            block (`bool`, *optional*, defaults to `True`):
                A boolean indicating whether to block the current thread while waiting for the manager to stop.
            timeout (`float`, *optional*):
                The maximum time in seconds to wait for the manager to stop before proceeding; if None, there is no
                timeout.
            continuous_batching_config (`ContinuousBatchingConfig`, *optional*):
                An optional continuous batching configuration to apply when initializing the manager.
            persistent_manager (`bool`, *optional*, defaults to `False`):
                A boolean indicating whether to keep the manager alive after stopping instead of destroying it
                immediately.
            warmup (`bool`, *optional*, defaults to `True`):
                A boolean indicating whether to pre-capture CUDA graphs at the largest sizes before processing
                requests.
            workload_hints (`WorkloadHints`, *optional*):
                Optional hints to help the continuous batching manager make better decisions for default values.

        Returns:
            `Generator[ContinuousBatchingManager]`: A generator that yields the initialized ContinuousBatchingManager
            instance for use within the context.
        """
        manager = self.init_continuous_batching(
            generation_config=generation_config,
            continuous_batching_config=continuous_batching_config,
            workload_hints=workload_hints,
        )
        if warmup and not manager.warmed_up:
            # TODO: have a progress bar for the warmup as well, like other inference engine
            logger.info("Warming up for continuous batching...")
            start = perf_counter()
            manager.warmup()
            logger.info(f"Warming up completed in {perf_counter() - start:.2f}s.")
        manager.start()
        try:
            yield manager
        finally:
            # This is a dummy log needed for the logs of stop to show. It won't show.
            logger.debug("Continuous batching loop finished")
            manager.stop(block=block, timeout=timeout, keep_for_next_session=persistent_manager)
            if not persistent_manager:
                manager.destroy()

    # TODO: support streaming
    @torch.no_grad()
    def generate_batch(
        self,
        inputs: list[list[int]],
        generation_config: GenerationConfig | None = None,
        continuous_batching_config: ContinuousBatchingConfig | None = None,
        record_timestamps: bool = False,
        progress_bar: bool = False,
        persistent_manager: bool = False,
        warmup: bool = True,
        **kwargs,
    ) -> dict[str, GenerationOutput]:
        """Generate sequences for a batch of prompts using continuous batching.

        Args:
            inputs: List of input token sequences (prompts)
            generation_config: Optional generation configuration
            continuous_batching_config: Optional continuous batching configuration
            record_timestamps: If set to true, the requests will have a timestamp for each token generated
            progress_bar: If set to true, a progress bar will be displayed
            persistent_manager: whether to persist the manager after the generation is finished. Default is False.
            warmup: whether to pre-capture CUDA graphs before processing requests. Default is True.
        Returns:
            `dict[str, GenerationOutput]`: a dictionary of request ids to GenerationOutput objects
        """
        # If no input are provided, return an empty dictionary
        if not inputs:
            return {}

        # If the logger level is less than DEBUG, disable the progress bar
        if logger.getEffectiveLevel() <= logging.DEBUG:
            logger.info("Progress bar is disabled when logger level is less than DEBUG")
            progress_bar = False

        # Compute the total number of requests
        gen_cfg = self.generation_config if generation_config is None else generation_config
        num_return_sequences = gen_cfg.num_return_sequences if gen_cfg.num_return_sequences is not None else 1
        num_requests = len(inputs) * num_return_sequences

        # Extract max_new_tokens from kwargs because it's the only expected kwarg
        max_new_tokens = kwargs.pop("max_new_tokens", None)
        max_new_tokens = gen_cfg.max_new_tokens if max_new_tokens is None else max_new_tokens

        # Compute workload hints
        workload_hints = WorkloadHints(
            max_prompt_length=max(len(input_ids) for input_ids in inputs),
            max_generated_length=max_new_tokens if max_new_tokens is not None else 0,
            num_requests=num_requests,
        )
        if persistent_manager:
            logger.warning(
                "Since you passed `persistent_manager=True`, the manager will be kept alive after the generation is "
                "finished. However, it was sized specifically for the requests passed in `generate_batch`. If you plan "
                "to reuse the manager for a very different workload, you might want to create a new manager instead."
            )

        # Prepare context managers for the main loop
        manager_cm = self.continuous_batching_context_manager(
            generation_config=generation_config,
            continuous_batching_config=continuous_batching_config,
            block=True,
            timeout=5,
            persistent_manager=persistent_manager,
            warmup=warmup,
            workload_hints=workload_hints,
        )
        logging_cm = logging_redirect_tqdm([logger])
        pbar_cm = tqdm(
            total=num_requests,
            disable=(not progress_bar),
            desc=f"Solving {num_requests} requests",
            unit="request",
        )

        # Main loop
        results = {}
        finished_count = 0
        request_ids = []  # if the manager fails before add_requests returns, request_ids should not be unbounded
        with manager_cm as manager, logging_cm, pbar_cm as pbar:
            try:
                request_ids = manager.add_requests(
                    inputs=inputs, max_new_tokens=max_new_tokens, record_timestamps=record_timestamps
                )
                while finished_count < num_requests:
                    result = manager.get_result(timeout=1)
                    if result:
                        req_id = result.request_id
                        if result.is_finished():
                            results[req_id] = result
                            finished_count += 1
                            pbar.update(1)
                    elif not manager.is_running():
                        logger.error("Generation thread terminated unexpectedly.")
                        # This helps get some information in stdout
                        print("Returning results of generate_batch despite unexpected termination.")
                        break

            except Exception as e:
                logger.error(f"Error during batch generation: {e}", exc_info=True)

        # Re-order requests to match the order of the inputs, forked children right after their parent
        reordered_results = {}
        missing_keys, failed_keys = [], []
        for request_id in request_ids:
            # If there are multiple return sequences, taken it into account
            selected_ids = [f"{request_id}__child#{i}" for i in range(num_return_sequences - 1)]
            selected_ids.append(request_id)
            # Add the parent and child IDs to the list
            for selected_id in selected_ids:
                result = results.get(selected_id)
                if result is not None:
                    reordered_results[selected_id] = result
                    if result.error is not None:
                        failed_keys.append(selected_id)
                else:
                    missing_keys.append(selected_id)

        if missing_keys:
            logger.error(f"Requests {missing_keys} not found in results.")
        if failed_keys:
            logger.error(f"Requests {failed_keys} failed during generation.")
        return reordered_results
