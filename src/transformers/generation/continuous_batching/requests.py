# Copyright 2025 The HuggingFace Inc. team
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
import time
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import torch

from ...utils.logging import logging
from .utils import logger


if TYPE_CHECKING:
    from .cache import PagedAttentionCache


# This is a temporary token ID used to represent a token that is not yet generated
# TODO: update this to 0 and check it breaks nothing + simplify carry over and time new logic
TMP_TOKEN_ID = -1


def get_device_and_memory_breakdown() -> tuple[torch.device, int, int, int]:
    from .utils import get_device_and_memory_breakdown as utils_version

    warnings.warn(
        "`get_device_and_memory_breakdown` has been moved to continuous_batching/utils.py and will be deleted from "
        "requests.py in v5.24. Please import it from there instead.",
        FutureWarning,
        stacklevel=2,
    )

    return utils_version()


class RequestStatus(IntEnum):
    """Status of a generation request through its lifecycle."""

    PENDING = 0
    PREFILLING = 1
    DECODING = 2
    FINISHED = 3
    FAILED = 4


@dataclass
class GenerationOutput:
    """Tracks the output of a generation request.

    Attributes:
        request_id (str): The ID of the generation request.
        prompt_ids (list[int]): The IDs of the prompt tokens.
        generated_tokens (list[int]): The generated tokens.
        logprobs (list[float]): The log probabilities of the generated tokens.
        error (Optional[str]): Any error message associated with the request. When None, the request was successful.
        status (RequestStatus): The status of the request.
        created_time (float): The time the request was created.
        lifespan (tuple[float, float]): The time the request was no longer pending and the time the request finished.
    """

    request_id: str
    prompt_ids: list[int] = field(default_factory=list)
    generated_tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    error: str | None = None
    status: RequestStatus = RequestStatus.PENDING
    created_time: float = field(default_factory=time.perf_counter)
    lifespan: tuple[float, float] = (-1, -1)  # (time request was no longer pending, time request finished)
    timestamps: list[float] | None = None  # Timestamps of the generated tokens

    def is_finished(self) -> bool:
        """Whether the request reached a terminal state, either because it finished generating or because it failed."""
        return self.status >= RequestStatus.FINISHED


@dataclass
class EncodedMedia:
    """What the model computed for the images, videos or audios of a prompt. It covers the prompt from its first to
    its last media token, the tokens that stand for an image, a video or an audio. Prompts with the same images,
    videos or audios share it.

    Attributes:
        tokens (tuple[int, ...]): The token ids of the prompt from its first to its last media token.
        position_delta (int): What to add to the index of a token that comes after the media tokens to get its
            position: an image can take fewer positions than it has tokens.
        embeds (torch.Tensor | None): The embeddings of `tokens`, of shape `(num_tokens, hidden_size)`. None once they
            are dropped to make room for others.
        position_ids (torch.Tensor | None): The positions of `tokens`, counted from the first one, of shape
            `(num_axes, num_tokens)`, for the models where the position of an image token has several axes.
        layer_embeds (torch.Tensor | None): Visual features of `tokens`, of shape `(num_layers, num_tokens,
            hidden_size)`, for the models that add some to the outputs of their first layers.
    """

    tokens: tuple[int, ...]
    position_delta: int = 0
    embeds: torch.Tensor | None = None
    position_ids: torch.Tensor | None = None
    layer_embeds: torch.Tensor | None = None


@dataclass
class MultimodalPrompt:
    """What a prompt holding images, videos or audios has on top of its token ids.

    Attributes:
        inputs (dict[str, torch.Tensor]): What the processor returned for this prompt besides the token ids, like
            `pixel_values` or `input_features`, batched for a single prompt. Emptied once they are encoded.
        num_tokens (int): The number of tokens of the prompt.
        media_ids (list[str] | None): One id per image, video or audio of the prompt, in the order of the prompt, like
            a hash of each file. Without them, `inputs` are hashed as a whole, which takes longer (an image of 896 x
            896 pixels can be 19 MB of pixel values) and cannot tell which part of a prompt has the same images as
            another prompt.
        media_hash (int): A hash of `media_ids` or of `inputs`, so two prompts only share what was encoded when their
            images, videos or audios are the same. An input with one value per prompt token, like
            `mm_token_type_ids`, is not hashed: it changes with the text of the prompt.
        media_start (int): The index of the first media token of the prompt.
        prefix_hashes (dict[int, int]): What tells the cache of this prompt apart from the one of a prompt with the
            same tokens and other images: by index of the first token of an image, video or audio, a hash of all the
            ones of the prompt up to this one. Without `media_ids`, `media_hash` at `media_start`.
        encoded (EncodedMedia | None): What the model computed for `inputs`. None until the request is scheduled.
    """

    inputs: dict[str, torch.Tensor]
    num_tokens: int
    media_ids: list[str] | None = None
    media_hash: int = 0
    media_start: int = 0
    prefix_hashes: dict[int, int] = field(default_factory=dict)
    encoded: EncodedMedia | None = None

    def __post_init__(self):
        media_hash = hashlib.blake2b(digest_size=8)
        if self.media_ids is not None:
            media_hash.update("\n".join(self.media_ids).encode())
        else:
            for name in sorted(self.inputs):
                if self.inputs[name].shape == (1, self.num_tokens):
                    continue
                media_hash.update(name.encode())
                media_hash.update(self.inputs[name].reshape(-1).contiguous().view(torch.uint8).numpy())
        self.media_hash = int.from_bytes(media_hash.digest(), "little")

    def __deepcopy__(self, memo: dict) -> "MultimodalPrompt":
        # Nothing changes once the prompt is encoded, so the forks of a request share it instead of copying tensors
        return self

    def set_media_starts(self, media_starts: list[int]) -> None:
        """Sets the index of the first token of each image, video or audio of the prompt."""
        self.media_start = media_starts[0] if media_starts else self.num_tokens
        self.prefix_hashes = {self.media_start: self.media_hash}
        if self.media_ids is not None and len(self.media_ids) == len(media_starts):
            # One hash per image, of the ids up to this image: a prompt shares the cache of another one up to the
            # first image they don't have in common
            media_hash = hashlib.blake2b(digest_size=8)
            for media_start, media_id in zip(media_starts, self.media_ids):
                media_hash.update(media_id.encode() + b"\n")
                self.prefix_hashes[media_start] = int.from_bytes(media_hash.digest(), "little")

    def set_encoded(self, encoded: EncodedMedia, media_starts: list[int]) -> None:
        """Gives the prompt what the model computed for its images, videos or audios, which are no longer needed: an
        image can take as much memory as its embeddings."""
        self.set_media_starts(media_starts)
        self.encoded = encoded
        self.inputs = {}

    def get_encoded(self) -> EncodedMedia:
        """Returns what the model computed for the images, videos or audios of the prompt."""
        if self.encoded is None:
            raise RuntimeError("The prompt is not encoded yet.")
        return self.encoded

    def get_text_positions(self, start: int, end: int) -> list[int]:
        """Returns the positions of the tokens of index `start` to `end`, assuming they are text tokens: their index,
        shifted for the ones after the media tokens."""
        encoded = self.get_encoded()
        media_end = self.media_start + len(encoded.tokens)
        return [index if index < media_end else index + encoded.position_delta for index in range(start, end)]


@dataclass
class RequestState:
    """Tracks the state of a generation request through its lifecycle.

    Attributes:
        request_id (str): The ID of the generation request.
        initial_tokens (list[int]): The initial prompt tokens.
        num_children (int): The number of children requests
        full_prompt_ids (list[int] | None): The tokens IDs of the full prompt.
        prompt_ids (list[int] | None): The tokens IDs currently being processed.
        remaining_prompt_ids (list[int]): The initial tokens IDs remaining to be processed.
        static_outputs (list[int]): The generated tokens.
        allocated_blocks (int): The number of blocks allocated to the request.
        position_offset (int): The current position in the sequence for position_ids.
        status (RequestStatus): The status of the request: can be one of PENDING, PREFILLING, PREFILLING_SPLIT,
                                SPLIT_PENDING_REMAINDER, DECODING, FINISHED, FAILED
        max_new_tokens (int | None): The maximum number of new tokens to generate.
        eos_token_id (None | int | list[int]): The ID(s) of the end-of-sequence tokens. Only used in post-init.
        _eos_token_ids (set[int]): The IDs of the end-of-sequence tokens, formatted as a set.
        streaming (bool): Whether to stream tokens as they're generated
        created_time (float): The time the request was created.
        error (Optional[str]): Any error message associated with the request. When None, has had no error yet.
        multimodal (MultimodalPrompt | None): The images, videos or audios of the prompt, if it has any.
    """

    # Required fields
    request_id: str
    initial_tokens: list[int]  # Initial prompt tokens # TODO: rename this as prefill tokens

    # Optional fields (CB parameters)
    streaming: bool = False  # Whether to stream tokens as they're generated
    record_timestamps: bool = False  # Whether to record timestamps for the generated tokens

    # Optional fields (generation parameters)
    max_new_tokens: int | None = 20  # Maximum number of new tokens to generate. None means no limit. Default to 20.
    eos_token_id: int | list[int] | None = None  # ID(s) of the end-of-sequence tokens. Only used in post-init.
    num_children: int = 0  # Number of children requests
    logit_processor_kwargs: dict = field(default_factory=dict)  # Keyword arguments for the logits processor.
    multimodal: MultimodalPrompt | None = None  # The images, videos or audios of the prompt, if it has any

    # Internal fields (for scheduling)
    tokens_to_process: list[int] = field(default_factory=list)  # Tokens IDs currently being processed
    generated_tokens: list[int] = field(default_factory=list)  # Generated tokens
    logprobs: list[float] = field(default_factory=list)  # Log probabilities of the generated tokens
    position_offset: int = 0  # Current position in the sequence for position_ids
    allocated_blocks: int = 0  # Number of blocks allocated to the request
    _hash_root: int = 0  # Hash root when the request started, so its blocks never match after a prefix cache reset

    _status: RequestStatus = RequestStatus.PENDING  # Status of the request, hidden behind a property
    _eos_token_ids: set[int] = field(default_factory=set)  # IDs of the end-of-sequence tokens, formatted as a set

    # Internal fields (for tracking)
    created_time: float = field(default_factory=time.perf_counter)  # Time the request was created
    error: str | None = None  # Error message if the request failed
    lifespan: tuple[float, float] = (-1, -1)  # (time request was no longer pending, time request finished)
    _timestamps: list[float] = field(default_factory=list)  # Timestamps of the generated tokens
    _true_initial_tokens: int = 0  # The true number of initial tokens, useful when soft resetting requests
    # TODO: remove the attribute above to _num_initial_tokens once initial_tokens is renamed

    # Fields overwritten in __post_init__
    _new_tokens_limit: int = 2147483647  # An int to check the max number of new tokens w/out always comparing w/ None
    remaining_prefill_tokens: list[int] = field(default_factory=list)  # Initial tokens left to process
    is_cpu_offloaded: bool = False  # True when the request's KV cache is in the CPU swap pool

    def __post_init__(self):
        # If no max length is set, we set an absurdly high value which will never be reached
        self._new_tokens_limit = 2147483647 if self.max_new_tokens is None else self.max_new_tokens
        # Keep a copy of the initial tokens to process
        self.remaining_prefill_tokens = self.initial_tokens[:]
        # Format the EOS token ID(s) as a set of ints. If there is no EOS token ID, it's an empty set
        if self.eos_token_id is None:
            pass
        # If there is a single EOS token ID, add it to the set only if the ID is valid, ie. non-negative
        elif isinstance(self.eos_token_id, int):
            if self.eos_token_id >= 0:
                self._eos_token_ids.add(self.eos_token_id)
        # If there are multiple EOS token IDs, add them to the set only if they are valid, ie. non-negative
        else:
            for token_id in self.eos_token_id:
                if token_id >= 0:
                    self._eos_token_ids.add(token_id)

    @property
    def status(self) -> RequestStatus:
        return self._status

    @status.setter
    def status(self, value: RequestStatus):
        # Leaving the pending state means the request started: we stamp the start of its lifespan
        if self._status == RequestStatus.PENDING:
            self.lifespan = (time.perf_counter(), -1)
        # Reaching a terminal state means the request is over: we stamp the end of its lifespan
        if value >= RequestStatus.FINISHED:
            self.lifespan = (self.lifespan[0], time.perf_counter())
            if logger.isEnabledFor(logging.DEBUG):
                self.log_end_of_request()
        self._status = value

    @property
    def timestamps(self) -> list[float] | None:
        return self._timestamps if self.record_timestamps else None

    def log_end_of_request(self):
        prefill_len = len(self.initial_tokens)
        decode_len = self.generated_len()
        start_time = self.lifespan[0] - self.created_time
        end_time = self.lifespan[1] - self.created_time
        logger.debug(
            f"Request {self.request_id} finished: {prefill_len = } {decode_len = } {start_time = } {end_time = }"
        )

    def current_len(self) -> int:
        """Get the current length of the sequence (prompt + generated tokens)."""
        return self.position_offset

    def generated_len(self) -> int:
        """Get the number of tokens generated so far."""
        return len(self.generated_tokens)

    # TODO: this logic seems one token off, check it out
    def update_and_check_completion(self, token_id: int, logprob: float | None) -> bool:
        """Update the request with a newly generated token (and optional log probability of the token) and check for
        completion. Returns True if the request is now complete, False otherwise."""
        # Only update if we're in decoding state # TODO: seems useless (always true) -- remove this
        if self.status != RequestStatus.DECODING:
            return False

        # If we're recording timestamps, add timestamp to the list
        if self.record_timestamps:
            self._timestamps.append(time.perf_counter())

        # Stop if we reached an EOS token
        is_eos = token_id in self._eos_token_ids
        current_len = self.generated_len()

        # Replace the temporary token if we're not finishing due to max length
        # (EOS tokens should still be added to the output)
        if is_eos or (current_len < self._new_tokens_limit):
            self.generated_tokens.append(token_id)
            self.tokens_to_process = [token_id]  # this works for 2 levels of pipelines, but not sure for more
            current_len += 1
            if logprob is not None:
                self.logprobs.append(logprob)
        else:
            logger.warning(f"Request {self.request_id} generated a useless token: {token_id}")

        if is_eos or current_len >= self._new_tokens_limit:
            self.status = RequestStatus.FINISHED
            return True
        return False  # We still need to process more tokens

    def __repr__(self):
        msg = [
            f"request_id={self.request_id}",
            f"status={self._status}",
            f"out_tokens={self.generated_len()}",
            f"query_length={len(self.tokens_to_process)}",
            f"remaining_tokens={len(self.remaining_prefill_tokens)}",
            f"kv_length={self.position_offset}",
            f"full_prompt_length={len(self.initial_tokens)}",
            f"allocated_blocks={self.allocated_blocks}",
            f"generated_tokens={self.generated_tokens}",
            f"logit_processor_kwargs={self.logit_processor_kwargs}",
        ]
        return "RequestState(\n\t" + ",\n\t".join(msg) + "\n)"

    def to_generation_output(self):
        """Convert the request state to a GenerationOutput object."""
        if self._true_initial_tokens:
            generated_tokens = self.initial_tokens[self._true_initial_tokens :] + self.generated_tokens
            prompt_ids = self.initial_tokens[: self._true_initial_tokens]
        else:
            generated_tokens = self.generated_tokens[:]
            prompt_ids = self.initial_tokens
        return GenerationOutput(
            request_id=self.request_id,
            prompt_ids=prompt_ids,
            generated_tokens=generated_tokens,
            logprobs=self.logprobs[:],
            error=self.error,
            status=self.status,
            created_time=self.created_time,
            lifespan=self.lifespan,
            timestamps=self.timestamps[:] if self.timestamps is not None else None,
        )

    def fork(self, new_request_id: str) -> "RequestState":
        """Fork the request into a new request with the same state except for request_id, created_time and lifespan."""
        new_request = deepcopy(self)
        # Update tracking fields
        new_request.request_id = new_request_id
        new_request.created_time = time.perf_counter()
        new_request.lifespan = (new_request.created_time, -1)
        new_request._timestamps = []
        # Update fields overwritten in __post_init__
        new_request.remaining_prefill_tokens = self.remaining_prefill_tokens[:]
        return new_request

    def get_request_config(self) -> dict:
        """Get all the fields necessary to create a request that would have the same configuration."""
        return {
            "streaming": self.streaming,
            "record_timestamps": self.record_timestamps,
            "max_new_tokens": self.max_new_tokens,
            "eos_token_id": self.eos_token_id,
            "num_children": self.num_children,
            "logit_processor_kwargs": deepcopy(self.logit_processor_kwargs),
        }

    def create_equivalent_initial_request(self) -> "RequestState":
        """Creates an equivalent new request by removing the generated tokens and adding them to the initial prompt. The
        created request has THE SAME request_id. Notably, we can retrieve the original request from the created one with
        the _true_initial_tokens attribute. The logprobs of the generated tokens are kept in the new request."""

        request_config = self.get_request_config()
        # If there is a number of max new tokens, we update it to account for the already generated tokens
        if self.max_new_tokens is not None:
            request_config["max_new_tokens"] = self.max_new_tokens - len(self.generated_tokens)
        # Create new request state
        new_state = RequestState(
            request_id=self.request_id,
            initial_tokens=self.initial_tokens + self.generated_tokens,
            logprobs=self.logprobs[:],
            _true_initial_tokens=self._true_initial_tokens + len(self.initial_tokens),
            multimodal=self.multimodal,
            **request_config,
        )
        # If the request has been soft reset once already, this stays the same
        if self._true_initial_tokens:
            new_state._true_initial_tokens = self._true_initial_tokens
        # Otherwise, we set the true initial tokens to the number of initial tokens
        else:
            new_state._true_initial_tokens = len(self.initial_tokens)
        return new_state


class FutureRequestState:
    """Tracks the current state of a request and the relevant information to update it."""

    # This makes instantiating this class faster
    __slots__ = ("state", "has_new_token", "complete_blocks", "query_length")

    def __init__(
        self, state: RequestState, has_new_token: bool, complete_blocks: dict[str, int], query_length: int
    ) -> None:
        self.state = state
        self.has_new_token = has_new_token
        self.complete_blocks = complete_blocks
        self.query_length = query_length


class ScheduledBatch:
    """A batch of requests that has been scheduled successfully and is going to be processed."""

    def __init__(
        self, requests: list[FutureRequestState], use_block_table: bool, num_q_tokens: int, max_kv_read: int
    ) -> None:
        """Initialize a successfully scheduled batch. Args:
        - requests: the list of scheduled requests in their "FutureRequestState" form
        - use_block_table: a boolean indicating if the batch uses the block table
        - num_q_tokens: the total number of query tokens
        - max_kv_read: the maximum number of kv tokens read. Zeroed if use_block_table is True
        """
        self.requests = requests
        self.use_block_table = use_block_table
        self.num_q_tokens = num_q_tokens
        self.max_kv_read = 0 if use_block_table else max_kv_read

        self.is_decode = len(requests) == num_q_tokens  # TODO: this is false if we allows for 0 token requests
        self.is_padded = False

    def __len__(self) -> int:
        return len(self.requests)

    @property
    def is_empty(self) -> bool:
        """Whether the batch is empty."""
        return len(self.requests) == 0

    def remove(self, future_state: FutureRequestState) -> None:
        """Removes a request from the batch."""
        self.requests.remove(future_state)
        self.num_q_tokens -= future_state.query_length
        self.is_decode = len(self.requests) == self.num_q_tokens

    @classmethod
    def fake_batch(
        cls,
        cache: "PagedAttentionCache",
        num_requests: int,
        status: RequestStatus,
        num_q_tokens: int,
        past_length: int,
        use_block_table: bool,
        allow_partial: bool = False,
    ) -> "ScheduledBatch":
        """Returns a fake ScheduledBatch of `num_requests` requests, each with `num_q_tokens` query tokens and
        `past_length` tokens already in cache, with their cache blocks allocated.

        If the cache cannot hold all the requests, a RuntimeError is raised, unless `allow_partial` is True. In that
        case, the batch contains only the requests that fit, but its `num_q_tokens` and `max_kv_read` still describe
        the full batch that was asked for. Such a partial batch must be padded before use: the missing requests
        become padding."""
        # Setup
        request_ids = [f"__warmup_{status.name}_{i}__" for i in range(num_requests)]
        total_tokens = num_q_tokens + past_length
        # Main loop
        future_states = []
        for req_id in request_ids:
            state = RequestState(request_id=req_id, initial_tokens=[0] * total_tokens, max_new_tokens=1)
            state._status = status  # bypass the property setter to avoid the lifecycle side effects
            state.tokens_to_process = [0] * num_q_tokens
            state.position_offset = past_length
            # Stop if allocation fails for any request. Since position_offset acts as the past length, this allocates
            # enough cache for the whole fake request (past + query).
            if not cache.can_store_request_tokens(state, num_q_tokens):
                if allow_partial:
                    break
                # Free the blocks of the requests allocated so far, since no batch is returned to free them later
                for future_state in future_states:
                    cache.free_blocks(future_state.state.request_id)
                raise RuntimeError(
                    f"The cache cannot hold a fake batch of {num_requests} requests of {total_tokens} tokens: only "
                    f"{len(future_states)} fit."
                )
            future_states.append(
                FutureRequestState(state, has_new_token=True, complete_blocks=0, query_length=num_q_tokens)
            )
        batch = cls(
            requests=future_states,
            use_block_table=use_block_table,
            num_q_tokens=num_requests * num_q_tokens,
            max_kv_read=num_requests * past_length,
        )
        # The batch kind is the one of the full batch, even if some requests could not be allocated
        batch.is_decode = num_q_tokens == 1
        return batch


# Deprecated functions
def create_warmup_future_states(num: int, status, num_q_tokens: int, max_kv_read: int, cache) -> list:
    """A deprecated utility function to create a list of FutureRequestStates for the warmup of CB."""

    warnings.warn(
        "`create_warmup_future_states` has been replaced by ScheduledBatch.fake_batch() and will be deleted from "
        "requests.py in v5.32. Please use ScheduledBatch.fake_batch() instead.",
        FutureWarning,
        stacklevel=2,
    )

    fake_batch = ScheduledBatch.fake_batch(cache, num, status, num_q_tokens, max_kv_read, False, allow_partial=True)
    return fake_batch.requests
