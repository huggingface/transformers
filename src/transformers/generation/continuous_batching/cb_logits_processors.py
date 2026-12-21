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
from abc import ABC, abstractmethod
from typing import Any

import torch

from ...integrations.hub_kernels import lazy_load_kernel
from ..logits_process import (
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)
from .requests import FutureRequestState
from .utils import logger


# Abstract base class for all continuous batching logits processors
class ContinuousBatchingLogitsProcessor(ABC):
    # Kwargs that this processor uses, mapped to their expected type. Only the type is checked at runtime, value-range
    # validation (e.g. temperature > 0) is not performed to keep a light API. You can open a PR if this is needed.
    supported_kwargs: dict[str, type]
    # Kwargs that this processor recognizes but ignores
    ignored_kwargs: tuple[str, ...]
    # Rows of per-request arguments this processor reads: called with the row if it reads one, with its rows otherwise
    tensors_required: int = 1

    @abstractmethod
    def fill_defaults(self, int32_tensor: torch.Tensor) -> None:
        """Fills the given tensor int32 tensor with the default values for this processor."""
        pass

    @abstractmethod
    def prepare_tensor_args(self, requests_with_new_token: list[FutureRequestState]) -> torch.Tensor:
        pass

    @abstractmethod
    def __call__(self, scores: torch.Tensor, tensor_arg: torch.Tensor) -> torch.Tensor:
        """Applies the logits processor in a per-token manner.
        Args:
            - scores (torch.Tensor): The scores to process, with shape [num_tokens, vocab_size]
            - tensor_arg (torch.Tensor): The tensor argument to use for the logits processor, with shape
                [max_num_tokens] and dtype torch.int32. The dtype might not be representative of the actual data, for
                instance it's common to have a float32 tensor viewed as int32 (eg. temperature)
        Returns:
            - torch.Tensor: The processed scores, with shape [num_tokens, vocab_size]
        """
        pass


# Main class for managing a list of processors (CB version or not) for batched generation
class ContinuousBatchingLogitsProcessorList:
    """A class to hold logits processors for continuous batching (CB).

    Each processor has a base class, which is the one used in regular `generate` and some have a per-request version
    adapted for CB. The list of logits processors present is generated using  the `_get_logits_processor` method from
    the model, which will only include processors if their presence is required by the generation config.

    Temperature, top-k and top-p are the exception: a request can always set them, whatever the generation config,
    which only gives their default values. See `ContinuousBatchingFusedSamplingLogitsWarper`.

    On support of base processors:
        Some base processors are not supported by CB and will be dropped when this class is instantiated. Some
        processors have not yet been categorized as supported or not and will be kept but with a warning. All processors
        can be kept by setting the flag `drop_unsupported_processors` to False.
    On per-request processors:
        Temperature, top-k and top-p are replaced by one processor that reads them per request.
    """

    def __init__(
        self,
        logits_processor: LogitsProcessorList,
        drop_unsupported_processors: bool = True,
    ) -> None:
        self.logits_processor = logits_processor
        self.tensors_required = 0  # number of tensors required to store CB logits processors arguments
        # Validate and optionally filter processors based on their CB support
        self._validate_processors(drop_unsupported_processors)
        self._fuse_sampling_processors()
        self._retrieve_processors_kwargs()
        # Static boolean to know if there is any logits processing to do. Helps with torch.compile().
        self.do_processing = len(self.logits_processor) > 0

    def __repr__(self) -> str:
        return f"ContinuousBatchingLogitsProcessorList(logits_processor={self.logits_processor}, tensors_required={self.tensors_required})"

    def clear(self) -> None:
        self.logits_processor = LogitsProcessorList()
        self.tensors_required = 0
        self.supported_keys = {}
        self.ignored_keys = set()
        self.do_processing = False
        self.sampling_processor = None

    def _fuse_sampling_processors(self) -> None:
        """Replaces the temperature, top-k and top-p processors by one that does the work of the three for each
        request, with their values as its defaults. It is always there, so that a request can always set them, and
        comes after the other processors.

        Example: [repetition penalty, temperature, top-k, top-p] becomes [repetition penalty, fused]."""
        replaced_processors = ContinuousBatchingFusedSamplingLogitsWarper.replaced_processors
        fused = {}
        kept = []
        for processor in self.logits_processor:
            if type(processor) in replaced_processors:
                fused[replaced_processors[type(processor)]] = processor
            else:
                kept.append(processor)
        self.sampling_processor = ContinuousBatchingFusedSamplingLogitsWarper(fused)
        self.logits_processor = LogitsProcessorList([*kept, self.sampling_processor])
        self.tensors_required = self.sampling_processor.tensors_required

    def _validate_processors(self, drop_unsupported: bool) -> None:
        """Validates the logits processors and optionally removes unsupported ones. When drop_unsupported is True,
        processors explicitly marked as unsupported are removed. Otherwise, all processors are kept but warnings are
        logged for unsupported or unknown ones.
        """
        filtered_processors = []
        for processor in self.logits_processor:
            class_name = processor.__class__.__name__
            supported = getattr(processor, "supports_continuous_batching", None)

            # Keep all ContinuousBatchingLogitsProcessor or supported processors
            if isinstance(processor, ContinuousBatchingLogitsProcessor) or supported:
                filtered_processors.append(processor)
            # Keep processors with support status unknown
            elif supported is None:
                logger.warning(f"Processor {class_name} might not be supported by CB.")
                filtered_processors.append(processor)
            # Otherwise, processor is not supported, then behavior depends on the flag drop_unsupported
            elif drop_unsupported:
                logger.warning(f"Processor {class_name} isn't supported by CB. Dropping it.")
            else:
                logger.warning(f"Processor {class_name} isn't supported by CB. Kept it because {drop_unsupported = }.")
                filtered_processors.append(processor)

        # Update the list of logits processors (preserve LogitsProcessorList type)
        self.logits_processor = LogitsProcessorList(filtered_processors)

    def _retrieve_processors_kwargs(self) -> None:
        """Retrieves the supported (with types) and ignored kwargs from continuous batching processors."""
        self.supported_keys: dict[str, type] = {}
        self.ignored_keys = set()
        for processor in self.logits_processor:
            if isinstance(processor, ContinuousBatchingLogitsProcessor):
                self.supported_keys.update(processor.supported_kwargs)
                self.ignored_keys.update(processor.ignored_kwargs)

    def check_kwargs(self, kwargs: dict) -> None:
        """Checks that the provided kwargs are compatible with the current CB processors. Warn for ignored kwargs."""
        if not kwargs:
            return None
        # Validate types for supported keys, detect unsupported keys
        problematic_keys = set()
        for key, value in kwargs.items():
            if key not in self.supported_keys:
                problematic_keys.add(key)
            else:
                expected_type = self.supported_keys[key]
                if not isinstance(value, expected_type):
                    raise TypeError(
                        f"logit_processor_kwargs['{key}'] has type {type(value).__name__}, expected {expected_type.__name__}"
                    )
        # Stop if there are only supported keys
        if not problematic_keys:
            return
        # Check if there are unknown keys
        unknown_keys = problematic_keys - self.ignored_keys
        if unknown_keys:
            raise ValueError(
                f"Unknown logit_processor_kwargs: {unknown_keys}. {self.supported_keys = } and {self.ignored_keys = }"
                "If you expect a key to not be ignored, make sure its default value (in the generation config) is not "
                "None. Eg. if temperature is None or 1.0 at creation time, no processor will be created for temperature"
            )
        # If there are none, throw a warning about the ignored keys
        logger.warning(
            f"Ignored logit_processor_kwargs: {problematic_keys}. {self.supported_keys = } and {self.ignored_keys = }"
        )

    def fill_defaults(self, int32_tensor: torch.Tensor) -> None:
        """Fills the given tensor int32 tensor with the default values for this processor."""
        i = 0
        for processor in self.logits_processor:
            if isinstance(processor, ContinuousBatchingLogitsProcessor):
                processor.fill_defaults(int32_tensor[i : i + processor.tensors_required])
                i += processor.tensors_required

    def is_greedy(self, requests_in_batch: list[FutureRequestState]) -> bool:
        """Whether every request of the batch is greedy, in which case the batch needs neither the sampling processor
        nor a random pick."""
        if self.sampling_processor is None:
            return False
        return all(
            self.sampling_processor.request_settings(request.state.logit_processor_kwargs)[1] == 1
            for request in requests_in_batch
        )

    def prepare_tensor_args(
        self, requests_in_batch: list[FutureRequestState], arg_storage: torch.Tensor
    ) -> torch.Tensor:
        # Since the logits processors are applied to new tokens only, we skip requests that don't have a new token
        requests_with_new_token = [request for request in requests_in_batch if request.has_new_token]
        current_arg_id = 0
        for processor in self.logits_processor:
            if not isinstance(processor, ContinuousBatchingLogitsProcessor):
                continue
            num_rows = processor.tensors_required
            if num_rows == 0:  # one setting for the whole batch: nothing to write per request
                continue
            # One row per setting the processor reads, one column per request
            tensorized_arg = processor.prepare_tensor_args(requests_with_new_token)
            tensorized_arg = tensorized_arg.reshape(num_rows, len(requests_with_new_token))
            # TODO: FIXME: investigate if this does slow down sync generation
            arg_storage[current_arg_id : current_arg_id + num_rows, : tensorized_arg.size(1)] = tensorized_arg.to(
                arg_storage.device
            )
            current_arg_id += num_rows
        return arg_storage

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.Tensor,
        logits_processor_args: torch.Tensor,
        is_greedy: bool = False,
    ) -> torch.Tensor:
        current_arg_id = 0
        for processor in self.logits_processor:
            if isinstance(processor, ContinuousBatchingLogitsProcessor):
                rows = logits_processor_args[current_arg_id : current_arg_id + processor.tensors_required]
                # A greedy batch takes its largest scores, whatever the sampling processor would keep
                if not (is_greedy and processor is self.sampling_processor):
                    scores = processor(scores, rows[0] if processor.tensors_required == 1 else rows)
                current_arg_id += processor.tensors_required
            else:
                scores = processor(input_ids, scores)
        return scores


# Here are all the continuous batching logits processors that are supported
class ContinuousBatchingFusedSamplingLogitsWarper(ContinuousBatchingLogitsProcessor):
    """Temperature, top-k and top-p of each request in one processor, which avoids sorting the vocabulary when it can.
    A request sets any of the three. The others are the ones of the processors it replaces (`processors`, by the name
    of their setting), or are off. There is no limit on the top-k or on the top-p.

    A request samples as soon as one of the three has a value, its own or one of `processors`. It is greedy when
    none has, or with a temperature of 0 or a top-k of 1: it keeps its largest score only. When every request of a
    batch is greedy, this processor is skipped.

    - On CUDA, the `kernels-community/sampling` kernel, if it loads, finds what to keep without a sort.
    - Elsewhere, when every row has a top-k, only the largest scores of each row are looked at: `num_candidates` of
      them, or more for a large top-k. Without a top-k on every row, the vocabulary is sorted once.
    - On CUDA without the kernel, and in a compiled step, the vocabulary is always sorted once.
    """

    supported_kwargs: dict[str, type] = {"temperature": float, "top_k": int, "top_p": float}
    ignored_kwargs: tuple[str, ...] = ("filter_value", "min_tokens_to_keep")
    tensors_required: int = 3
    # Without the kernel, the top-k and the top-p are first looked for among this many of the largest scores of each
    # row, which is faster than sorting the vocabulary. A row that needs more is sorted, so the result is the same
    num_candidates: int = 1024
    # Temperature, top-k and top-p of a greedy request
    greedy_settings: tuple[float, int, float] = (1.0, 1, 1.0)
    # The processors this one replaces, with the name of their setting
    replaced_processors: dict[type, str] = {
        TemperatureLogitsWarper: "temperature",
        TopKLogitsWarper: "top_k",
        TopPLogitsWarper: "top_p",
    }

    def __init__(self, processors: dict[str, Any]) -> None:
        # Without a processor to replace, a request that sets nothing is greedy
        self.samples_by_default = len(processors) > 0
        # A top-k of 0 and a top-p of 1 are off
        self.defaults = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
        self.filter_value = -float("inf")
        for name, processor in processors.items():
            self.defaults[name] = getattr(processor, name)
            self.filter_value = getattr(processor, "filter_value", self.filter_value)
        # None when the kernel has no build for this hardware
        self.kernel = lazy_load_kernel("sampling")

    def request_settings(self, kwargs: dict) -> tuple[float, int, float]:
        """Temperature, top-k and top-p of a request with these `logit_processor_kwargs`."""
        temperature, top_k, top_p = (kwargs.get(name, default) for name, default in self.defaults.items())
        samples = self.samples_by_default or any(name in kwargs for name in self.defaults)
        if not samples or temperature == 0:
            return self.greedy_settings
        return temperature, top_k, top_p

    def _to_tensor(self, settings: list[tuple[float, int, float]]) -> torch.Tensor:
        """One row per setting, one column per request, with the floats viewed as int32."""
        temperature = torch.tensor([setting[0] for setting in settings], dtype=torch.float32)
        top_k = torch.tensor([setting[1] for setting in settings], dtype=torch.int32)
        top_p = torch.tensor([setting[2] for setting in settings], dtype=torch.float32)
        return torch.stack([temperature.view(dtype=torch.int32), top_k, top_p.view(dtype=torch.int32)])

    def fill_defaults(self, int32_tensor: torch.Tensor) -> None:
        int32_tensor.copy_(self._to_tensor([self.request_settings({})]))

    def prepare_tensor_args(self, requests_with_new_token: list[FutureRequestState]) -> torch.Tensor:
        settings = [self.request_settings(request.state.logit_processor_kwargs) for request in requests_with_new_token]
        return self._to_tensor(settings)

    def __call__(self, scores: torch.Tensor, tensor_args: torch.Tensor) -> torch.Tensor:
        num_rows, vocab_size = scores.shape
        temperature = tensor_args[0, :num_rows].view(dtype=torch.float32)
        top_k = tensor_args[1, :num_rows]
        top_k = torch.where(top_k < 1, vocab_size, top_k).clamp(max=vocab_size)
        top_p = tensor_args[2, :num_rows].view(dtype=torch.float32)

        if self.kernel is not None and scores.is_cuda:
            return self.kernel.filter_scores(scores, temperature, top_k, top_p, self.filter_value)

        scores = scores / temperature.unsqueeze(-1)
        num_candidates = vocab_size
        # Looking at fewer scores is a choice made from the settings of the batch, which a step recorded in a CUDA
        # graph or compiled cannot make: on CUDA without the kernel, and when compiling, the vocabulary is sorted
        can_choose = not scores.is_cuda and not torch.compiler.is_compiling()
        if can_choose and (top_k < vocab_size).all():
            # Twice the largest top-k, to also hold the scores equal to a k-th largest one, which a top-k keeps
            num_candidates = min(vocab_size, max(self.num_candidates, 2 * int(top_k.max())))
        return self._apply_top_k_top_p(scores, top_k, top_p, num_candidates)

    def _apply_top_k_top_p(
        self, scores: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, num_candidates: int
    ) -> torch.Tensor:
        """Applies the top-k then the top-p of each row, and returns the filtered scores.

        Only the `num_candidates` largest scores of each row are looked at. When they do not hold every score a row
        has to keep, the whole vocabulary is looked at instead, which is what llama.cpp's top-k and top-p samplers
        do."""
        vocab_size = scores.size(-1)
        if num_candidates == vocab_size:
            values, indices = torch.sort(scores, dim=-1, descending=True)
        else:
            values, indices = torch.topk(scores, num_candidates, dim=-1)  # [B, num_candidates], descending

        # Keep the scores at or above the k-th largest
        last_candidate = values[:, -1:]
        kth_id = top_k.clamp(max=num_candidates).to(dtype=torch.int64).unsqueeze(-1) - 1
        kth = values.gather(dim=-1, index=kth_id)  # [B, 1]
        if num_candidates < vocab_size:
            # The candidates hold every score at or above the k-th largest if it is one of them and not the last
            # one, which may be equal to scores that are not candidates
            has_all_kept = (top_k.unsqueeze(-1) <= num_candidates) & (kth > last_candidate)
            if not has_all_kept.all():
                return self._apply_top_k_top_p(scores, top_k, top_p, vocab_size)
        values = values.masked_fill(values < kth, self.filter_value)

        cumulative_probs = values.flip(-1).softmax(dim=-1).cumsum(dim=-1)  # ascending, as the top-p processor
        to_remove = (cumulative_probs <= (1 - top_p.unsqueeze(-1))).flip(-1) & (top_p.unsqueeze(-1) < 1)
        to_remove[:, 0] = False
        values = values.masked_fill(to_remove, self.filter_value)
        return torch.full_like(scores, self.filter_value).scatter_(-1, indices, values)
