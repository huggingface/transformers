# Copyright 2025 The HuggingFace Team Inc.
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

import contextlib
import copy
import functools
import gc
import io
import itertools
import math
import os
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from parameterized import parameterized

import transformers.modeling_flash_attention_utils as fa_utils
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    CompileConfig,
    ContinuousBatchingConfig,
    DeepseekV3ForCausalLM,
    GenerationConfig,
    GenerationMixin,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
    StaticCache,
)
from transformers.generation.continuous_batching import compile_regions, continuous_api, initialization
from transformers.generation.continuous_batching.cache import (
    PagedAttentionCache,
    group_layers_by_attn_type,
)
from transformers.generation.continuous_batching.cache_allocators import (
    CacheAllocator,
    CachePool,
    FullAttentionCacheAllocator,
    LinearAttentionCacheAllocator,
    MLACacheAllocator,
    SlidingAttentionCacheAllocator,
)
from transformers.generation.continuous_batching.continuous_api import (
    BackgroundThreadStatus,
    ContinuousBatchingManager,
    OutputRouter,
)
from transformers.generation.continuous_batching.distributed import DistributedHelper
from transformers.generation.continuous_batching.input_outputs import ContinuousBatchingIOs, build_attention_mask
from transformers.generation.continuous_batching.offloading_manager import OffloadingManager
from transformers.generation.continuous_batching.requests import (
    GenerationOutput,
    RequestState,
    RequestStatus,
)
from transformers.generation.continuous_batching.utils import (
    DEVICE_TYPE_TO_GRAPH_NAME,
    _get_allowed_numa_nodes,
    _get_numa_nodes_memory,
    get_accelerator_graph_name,
    get_device_and_memory_breakdown,
)
from transformers.integrations.packed_linear_attention.conv1d import conv1d_and_update_varlen
from transformers.modeling_utils import PreTrainedModel
from transformers.testing_utils import (
    Expectations,
    require_deterministic_for_xpu,
    require_flash_attn,
    require_flash_attn_3,
    require_torch_accelerator,
    require_torch_gpu,
    require_torch_multi_accelerator,
    scoped_non_kernels,
    slow,
    torch_device,
)
from transformers.utils import (
    is_flash_attn_2_available,
    is_flash_attn_3_available,
    is_torch_cuda_available,
    is_torch_mps_available,
    is_torch_xpu_available,
)
from transformers.utils.generic import is_flash_attention_requested

from ..distributed_testing_utils import run_distributed
from ..models.deepseek_v3.test_modeling_deepseek_v3 import DeepseekV3ModelTester


# Constants for tests
_DEFAULT_USER_MESSAGES = [
    "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
    "Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?",
]  # fmt: skip
# Number of cache blocks for tests that do not test the cache sizing. A fixed number skips the sizing probe and keeps
# the cache, and everything that grows with it (attention masks, warmup reads), the same size on every GPU. 32 blocks of
# 256 tokens hold the requests of every test with room to spare.
_TEST_NUM_BLOCKS = 32
# With eager attention in float32, a batch of 8192 tokens peaks at 16.8 GB, so we use a little less to fit the A100
_TEST_MAX_BATCH_TOKENS = 1024


# Helper functions
def flush_memory(flush_compile: bool = True) -> None:
    """Flushes the memory of the current device and, if the flush_compile flag is True, all data related to
    torch.compile."""
    gc.collect()
    # If needed, flush everything related to torch.compile
    if flush_compile:
        # Dynamo resets
        torch._dynamo.reset()
        torch._dynamo.reset_code_caches()
        if hasattr(torch._inductor, "codecache"):
            # Clear FX graph cache
            if hasattr(torch._inductor.codecache, "FxGraphCache"):
                torch._inductor.codecache.FxGraphCache.clear()
            # Clear PyCodeCache
            if hasattr(torch._inductor.codecache, "PyCodeCache"):
                torch._inductor.codecache.PyCodeCache.cache_clear()
            # Clear TritonFuture cache (for async compilation)
            if hasattr(torch._inductor.codecache, "TritonFuture"):
                if hasattr(torch._inductor.codecache.TritonFuture, "_compile_cache"):
                    torch._inductor.codecache.TritonFuture._compile_cache.clear()
    # Clear CUDA cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    elif torch.xpu.is_available():
        torch.xpu.empty_cache()
        torch.xpu.synchronize()
    gc.collect()


@scoped_non_kernels
def get_tokenizer_and_model(
    model_id: str,
    attn_implementation: str,
    device: str,
    dtype: str | torch.dtype = "auto",
    upcast_lm_head: bool = False,
) -> tuple[AutoTokenizer, GenerationMixin]:
    """Returns a tokenizer and a model for the given model ID. Attributes to setup the models (attn_implementation,
    dtype and device) are needed as arguments."""
    # Get tokenizer, with a padding token if not present
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if not hasattr(tokenizer, "pad_token") and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token
    # Load model
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation=attn_implementation, torch_dtype=dtype)
    model = model.to(device).eval()
    # If needed, upcast the lm_head to fp32 for added precision. This helps break ties in bf16 that would lead to token
    # divergence between CB and generate, while not affecting the rest of the model: if there is a real divergence in
    # the model, it will accumulate over layers, and having a more precise LM head will not close the gap.
    if upcast_lm_head:
        model.lm_head = copy.deepcopy(model.lm_head).to(torch.float32)  # copy in case embedding are tied
        model.lm_head.register_forward_pre_hook(lambda m, args: (args[0].float(), *args[1:]))
    return tokenizer, model


def with_flush_memory(func):
    """Decorator that ensures flush_memory is called after the test, even if it fails."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Determine flush_compile value from continuous_batching_config or generation_config
        cb_config = kwargs.get("continuous_batching_config")
        generation_config = kwargs.get("generation_config")
        if isinstance(cb_config, ContinuousBatchingConfig):
            flush_compile = (
                cb_config.default_compile_level > 0
                or cb_config.varlen_compile_config is not None
                or cb_config.decode_compile_config is not None
            )
        elif isinstance(generation_config, GenerationConfig):
            flush_compile = generation_config.compile_config is not None
        else:
            flush_compile = False
        # Run the test and always flush memory
        try:
            return func(*args, **kwargs)
        finally:
            flush_memory(flush_compile=flush_compile)

    return wrapper


def flexible_flash_skip(test_case: unittest.TestCase, attn_implementation: str) -> None:
    """Skip the test if Flash Attention 2 or 3 is required but not available."""
    is_fa2 = is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=2)
    if is_fa2 and not is_flash_attn_2_available(kernels_fallback_ok=True):
        test_case.skipTest("Flash Attention 2 is not available, as a package or through `kernels`. Skipping test.")

    is_fa3 = is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=3)
    if is_fa3 and not is_flash_attn_3_available(kernels_fallback_ok=True):
        test_case.skipTest("Flash Attention 3 is not available, as a package or through `kernels`. Skipping test.")


def get_generation_inputs(
    user_messages: list[str], tokenizer: AutoTokenizer, for_continuous_batching: bool = False
) -> Any:
    """Returns the tokenized inputs for batched or non-batched generation."""
    chats = [[{"role": "user", "content": user_message}] for user_message in user_messages]
    if for_continuous_batching:
        tokenized = [tokenizer.apply_chat_template(chat, add_generation_prompt=True) for chat in chats]
        input_ids = [(x if isinstance(x, list) else x["input_ids"]) for x in tokenized]
        return input_ids
    else:
        inputs = tokenizer.apply_chat_template(
            chats,
            add_generation_prompt=True,
            return_tensors="pt",
            padding=True,
            return_dict=True,
            return_attention_mask=True,
        )
        return inputs


def regular_generate(
    model: GenerationMixin,
    tokenizer: AutoTokenizer,
    user_messages: list[str],
    **generate_kwargs,
) -> tuple[list[list[int]], list[list[float]]]:
    # Run generation
    inputs = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=False)
    generate_outputs = model.generate(**inputs.to(model.device), return_dict_in_generate=True, **generate_kwargs)

    # Keep only generated tokens
    all_generated_tokens = []
    num_input_tokens = inputs.input_ids.shape[1]
    for i in range(len(user_messages)):
        # Remove left-side input and padding tokens
        generated_toks = generate_outputs.sequences[i, num_input_tokens:].tolist()
        # Remove right-side padding tokens
        while generated_toks[-1] == model.generation_config.pad_token_id:
            generated_toks.pop()
        all_generated_tokens.append(generated_toks)

    # Retrieve logprobs if the scores were requested
    per_prompt_logprobs = []
    if generate_kwargs.get("output_scores", False):
        # Loop over prompts
        for i in range(len(user_messages)):
            logprobs = []
            tokens_for_prompt = generate_outputs.sequences[i, num_input_tokens:].tolist()
            for score, token in zip(generate_outputs.scores, tokens_for_prompt):
                # Scores already have logits processors applied (including temperature)
                probs = torch.nn.functional.softmax(score[i], dim=-1)
                logprobs.append(probs[token].log().item())
            per_prompt_logprobs.append(logprobs)
    # Otherwise, return an empty list
    else:
        per_prompt_logprobs = []
    return all_generated_tokens, per_prompt_logprobs


def _setup_cache_pool(allocators: list[CacheAllocator], num_sectors: int) -> CachePool:
    """Computes the sector geometry the same way as PagedAttentionCache, then builds the cache tensor and the pool
    and registers both on the given allocators."""
    bytes_per_sector = math.lcm(*(allocator.bytes_per_block for allocator in allocators), 128)
    non_trash_bytes = num_sectors * bytes_per_sector
    cache_tensor = torch.zeros(non_trash_bytes + 2 * bytes_per_sector, dtype=torch.uint8)
    pool = CachePool(num_sectors=num_sectors, num_allocators=len(allocators))
    for allocator in allocators:
        allocator.register_cache_tensor(bytes_per_sector, non_trash_bytes, cache_tensor, pool)
    return pool


def _make_allocator(
    cls: type[FullAttentionCacheAllocator | SlidingAttentionCacheAllocator],
    head_dim: int,
    num_kv_heads: int,
    page_size: int,
    layer_indices: list[int] | None = None,
    index: int = 0,
    sliding_window: int | None = None,
    allow_block_sharing: bool = True,
) -> FullAttentionCacheAllocator | SlidingAttentionCacheAllocator:
    """Builds an allocator on a minimal namespace config: allocators only read sliding_window from the model config,
    so tests do not need a full PreTrainedConfig. The shapes of the cached keys and values are given as metadata."""
    layer_indices = layer_indices if layer_indices is not None else [0]
    key_or_value_meta = (torch.Size([1, num_kv_heads, 1, head_dim]), torch.float16, torch.device("cpu"))
    return cls(
        index=index,
        config=SimpleNamespace(sliding_window=sliding_window),  # type: ignore
        cached_tensor_meta={layer_idx: [key_or_value_meta, key_or_value_meta] for layer_idx in layer_indices},
        cache_dtype=torch.float16,
        page_size=page_size,
        layer_indices=layer_indices,
        allow_block_sharing=allow_block_sharing,
    )


def _make_linear_allocator(
    layer_indices: list[int],
    conv_dim: int = 6,
    conv_kernel_size: int = 3,
    recurrent_shape: tuple[int, ...] = (2, 4, 4),
    conv_dtype: torch.dtype = torch.float16,
    recurrent_dtype: torch.dtype = torch.float32,
) -> LinearAttentionCacheAllocator:
    """Builds a linear attention allocator from the metadata of the states its layers cache, for a batch of one: the
    conv state as the regular cache stores it, [1, conv_dim, conv_kernel_size], then the recurrent state."""
    conv_meta = (torch.Size([1, conv_dim, conv_kernel_size]), conv_dtype, torch.device("cpu"))
    recurrent_meta = (torch.Size([1, *recurrent_shape]), recurrent_dtype, torch.device("cpu"))
    return LinearAttentionCacheAllocator(
        index=0,
        config=None,  # type: ignore
        cached_tensor_meta=dict.fromkeys(layer_indices, [conv_meta, recurrent_meta]),
        cache_dtype=conv_dtype,
        page_size=256,
        layer_indices=layer_indices,
        allow_block_sharing=False,
    )


# Pure PyTorch stand-ins for the flash attention kernels, with their signatures. They make the flash attention path of
# continuous batching, and so its compile regions, run without an accelerator.
def _reference_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: float | None, causal: bool
) -> torch.Tensor:
    """Attention of one sequence: q of shape [len_q, num_heads, head_dim], k and v of shape [len_k, num_kv_heads, _].
    When causal, the queries are the last tokens of the sequence."""
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    k, v = (x.repeat_interleave(q.shape[0] // x.shape[0], dim=0) for x in (k, v))
    scores = torch.matmul(q, k.transpose(-1, -2)) * (softmax_scale or q.shape[-1] ** -0.5)
    if causal:
        len_q, len_k = q.shape[1], k.shape[1]
        positions_q = torch.arange(len_q, device=q.device) + len_k - len_q
        scores = scores.masked_fill(torch.arange(len_k, device=q.device) > positions_q[:, None], float("-inf"))
    return torch.matmul(scores.softmax(-1), v).transpose(0, 1)


def _reference_flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False):
    return torch.stack([_reference_attention(*sequence, softmax_scale, causal) for sequence in zip(q, k, v)])


def _reference_flash_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None, causal=False
):
    q_bounds, k_bounds = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    # Like the kernel, return a row per query token, the padding tokens after the last sequence included
    out = q.new_zeros(*q.shape[:-1], v.shape[-1])
    for q_start, q_end, k_start, k_end in zip(q_bounds[:-1], q_bounds[1:], k_bounds[:-1], k_bounds[1:]):
        if q_end > q_start:
            out[q_start:q_end] = _reference_attention(
                q[q_start:q_end], k[k_start:k_end], v[k_start:k_end], softmax_scale, causal
            )
    return out


def _reference_flash_attn_with_kvcache(
    q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, block_table=None, softmax_scale=None, causal=False
):
    # Like the kernel, write the new token of each sequence in its pages, then attend to the whole sequence
    page_size = k_cache.shape[1]
    out = q.new_zeros(*q.shape[:-1], v_cache.shape[-1])
    for i, length in enumerate(cache_seqlens.tolist()):
        pages = block_table[i, : length // page_size + 1].long()
        k_cache[pages[-1], length % page_size] = k[i, 0]
        v_cache[pages[-1], length % page_size] = v[i, 0]
        keys, values = (cache[pages].flatten(0, 1)[: length + 1] for cache in (k_cache, v_cache))
        out[i] = _reference_attention(q[i], keys, values, softmax_scale, causal=False)
    return out


@contextlib.contextmanager
def reference_flash_attention(model: PreTrainedModel, implementation: str = "flash_attention_2"):
    """Makes `model` use flash attention, with the reference kernels above. The block table is only offered on some
    accelerators, so its availability check is skipped."""
    kernels = {
        "_flash_fn": _reference_flash_attn_func,
        "_flash_varlen_fn": _reference_flash_attn_varlen_func,
        "_flash_with_kvcache_fn": torch.compiler.disable(_reference_flash_attn_with_kvcache),
        "_process_flash_kwargs_fn": fa_utils._lazy_define_process_function(_reference_flash_attn_varlen_func),
        "_process_with_kvcache_kwargs_fn": fa_utils._lazy_define_process_function(_reference_flash_attn_with_kvcache),
        "_loaded_implementation": implementation,
    }
    configs = {id(module.config): module.config for module in model.modules() if hasattr(module, "config")}
    original_implementations = {key: config._attn_implementation_internal for key, config in configs.items()}
    try:
        for config in configs.values():
            config._attn_implementation_internal = implementation
        with patch.multiple(fa_utils, **kernels), patch.object(initialization, "ensure_block_table_is_available"):
            yield
    finally:
        for key, config in configs.items():
            config._attn_implementation_internal = original_implementations[key]


# Class for all continuous batching tests that do not require any accelerator. Usually those tests are faster to run.
class ContinuousBatchingNoAcceleratorTest(unittest.TestCase):
    def test_generation_outputs_are_snapshots(self):
        state = RequestState(
            request_id="r", initial_tokens=[10, 11], max_new_tokens=3, streaming=True, record_timestamps=True
        )
        state._status = RequestStatus.DECODING

        self.assertFalse(state.update_and_check_completion(101, -1.01))
        first_output = state.to_generation_output()
        self.assertEqual(first_output.generated_tokens, [101])
        self.assertEqual(first_output.logprobs, [-1.01])
        self.assertEqual(len(first_output.timestamps), 1)

        self.assertFalse(state.update_and_check_completion(102, -1.02))
        second_output = state.to_generation_output()

        self.assertEqual(first_output.generated_tokens, [101])
        self.assertEqual(first_output.logprobs, [-1.01])
        self.assertEqual(len(first_output.timestamps), 1)
        self.assertEqual(second_output.generated_tokens, [101, 102])
        self.assertEqual(second_output.logprobs, [-1.01, -1.02])
        self.assertEqual(len(second_output.timestamps), 2)

    def test_mla_allocator_returns_contiguous_latents(self):
        """The latents read back from the cache go through the projections of the model, and some linear layers
        (the fp8 ones for instance) only accept contiguous inputs."""
        # Each MLA layer caches a KV latent of kv_lora_rank=6 and a rotated key of qk_rope_head_dim=2
        latents_meta = [
            (torch.Size([1, 1, 1, 6]), torch.float16, torch.device("cpu")),
            (torch.Size([1, 1, 1, 2]), torch.float16, torch.device("cpu")),
        ]
        allocator = MLACacheAllocator(
            index=0,
            config=SimpleNamespace(),  # type: ignore
            cached_tensor_meta={0: latents_meta, 1: latents_meta},
            cache_dtype=torch.float16,
            page_size=4,
            layer_indices=[0, 1],
            allow_block_sharing=True,
        )
        _setup_cache_pool([allocator], num_sectors=2)
        kv_latent = torch.randn(3, 1, 6, dtype=torch.float16)
        rotated_key = torch.randn(3, 1, 2, dtype=torch.float16)
        index = 2 * allocator.write_trash_index + torch.arange(3)  # the first rows after the two trash sectors
        for layer_idx in (0, 1):
            cached_kv_latent, cached_rotated_key = allocator.update(kv_latent, rotated_key, layer_idx, index, index)
            self.assertTrue(cached_kv_latent.is_contiguous() and cached_rotated_key.is_contiguous())
            torch.testing.assert_close(cached_kv_latent, kv_latent)
            torch.testing.assert_close(cached_rotated_key, rotated_key)

    def test_streaming_output_after_soft_reset_does_not_shorten_generation(self):
        state = RequestState(request_id="r", initial_tokens=[10, 11], max_new_tokens=5, streaming=True)
        state._status = RequestStatus.DECODING
        for token_id in [101, 102]:
            self.assertFalse(state.update_and_check_completion(token_id, None))

        reset_state = state.create_equivalent_initial_request()
        reset_state._status = RequestStatus.DECODING
        reset_state.streaming = True

        accepted_tokens = []
        streamed_tokens = []
        for token_id in [103, 104, 105, 106]:
            previous_tokens = reset_state.generated_tokens[:]
            is_finished = reset_state.update_and_check_completion(token_id, None)
            if reset_state.generated_tokens != previous_tokens:
                accepted_tokens.append(token_id)
            streamed_tokens.append(reset_state.to_generation_output().generated_tokens)
            if is_finished:
                break

        self.assertEqual(accepted_tokens, [103, 104, 105])
        self.assertEqual(streamed_tokens, [[101, 102, 103], [101, 102, 103, 104], [101, 102, 103, 104, 105]])
        self.assertEqual(reset_state.generated_tokens, [103, 104, 105])
        self.assertEqual(reset_state.initial_tokens, [10, 11, 101, 102])

    @parameterized.expand(
        [
            ("f", None, {"f": [0]}),
            ("ffff", None, {"f": [0, 1, 2, 3]}),
            ("sssss", 4096, {"s": [0, 1, 2, 3, 4]}),
            ("fs", 4096, {"f": [0], "s": [1]}),
            ("ssfssf", 4096, {"f": [2, 5], "s": [0, 1, 3, 4]}),
            ("ssssf", 4096, {"f": [4], "s": [0, 1, 2, 3]}),
            ("fffsffs", 4096, {"f": [0, 1, 2, 4, 5], "s": [3, 6]}),
            ("lllflllf", None, {"l": [0, 1, 2, 4, 5, 6], "f": [3, 7]}),
            # No layer_types attribute: falls back on the presence of a sliding window
            (None, None, {"f": [0, 1, 2, 3]}),
            (None, 4096, {"s": [0, 1, 2, 3]}),
        ]
    )
    def test_group_layers(
        self,
        layer_types_str: str | None,
        sliding_window: int | None,
        expected_groups: dict[str, list[int]],
    ) -> None:
        """Test the layer grouping: one group per attention type, holding the indices of its layers in order."""
        letter_to_type = {"f": "full_attention", "s": "sliding_attention", "l": "linear_attention"}

        # Take a config and change the layer_types attribute to the mix we want
        config = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM-1.7B")
        config.sliding_window = sliding_window

        if layer_types_str is not None:
            config.layer_types = [letter_to_type[char] for char in layer_types_str]
        else:
            config.num_hidden_layers = 4

        # Expand the expected groups
        expected_groups = {letter_to_type[key]: value for key, value in expected_groups.items()}

        layer_groups = group_layers_by_attn_type(config)
        self.assertEqual(
            layer_groups,
            expected_groups,
            f"Test failed for: {layer_types_str = }, {sliding_window = }, {expected_groups = }, {layer_groups = }",
        )

    @parameterized.expand(
        [
            ([0, 4], [0, 4], 1, ["1000", "1100", "1110", "1111"]),
            ([0, 4], [0, 4], 2, ["1000", "1100", "0110", "0011"]),
            ([0, 3], [0, 5], 1, ["11100", "11110", "11111"]),
            ([0, 3], [0, 5], 3, ["11100", "01110", "00111"]),
            ([0, 3, 6], [0, 3, 6], 1, ["100000", "110000", "111000", "000100", "000110", "000111"]),
            ([0, 3, 6], [0, 3, 6], 2, ["100000", "110000", "011000", "000100", "000110", "000011"]),
        ]
    )
    def test_attention_mask(
        self,
        cumulative_seqlens_q: list[int],
        cumulative_seqlens_k: list[int],
        sliding_window: int,  # the sliding window size, 1 means no sliding window
        str_expected_mask_lines: list[str],  # the attention mask, broken down by line as a string of 0s and 1s
    ) -> None:
        """Tests the correctness of the attention mask used in the continuous batching API."""
        # Build expected mask
        minus_inf = torch.finfo(torch.float32).min
        expected_mask = torch.empty((cumulative_seqlens_q[-1], cumulative_seqlens_k[-1]), dtype=torch.float32)
        for i, line in enumerate(str_expected_mask_lines):
            expected_mask[i, :] = torch.tensor([minus_inf if c == "0" else 0 for c in line])
        # Build actual mask
        actual_mask = torch.full_like(expected_mask, minus_inf)  # function modifies in place
        build_attention_mask(actual_mask, cumulative_seqlens_q, cumulative_seqlens_k, sliding_window)
        # Check that the actual mask matches the expected mask
        matches = (expected_mask == actual_mask).all()
        # If it doesn't match, print the masks in a readable form and fail the test
        if not matches:
            str_mask = [
                "".join("1" if x == 0 else "0" for x in token_attn_vector) for token_attn_vector in actual_mask
            ]
            str_mask = "\n".join(str_mask)
            str_expected_mask = "\n".join(str_expected_mask_lines)
            self.fail(
                f"Test failed for: {cumulative_seqlens_q = }, {cumulative_seqlens_k = }, {sliding_window = }\n"
                f"Expected mask:\n{str_expected_mask}\n"
                f"Actual mask:\n{str_mask}"
            )

    def test_continuous_batching_can_store_request_tokens(self) -> None:
        """Tests the allocation check on a hybrid full + sliding cache: the sliding allocator caps its need at the
        window, zero new tokens always fit, and a dry run leaves the pool untouched while a real allocation
        consumes it."""

        def make_cache(num_sectors: int) -> PagedAttentionCache:
            common: dict[str, Any] = {"head_dim": 2, "num_kv_heads": 1, "page_size": 4, "allow_block_sharing": False}
            full = _make_allocator(FullAttentionCacheAllocator, **common)
            sliding = _make_allocator(
                SlidingAttentionCacheAllocator, layer_indices=[1], index=1, sliding_window=8, **common
            )
            # bytes_per_block = 32 for both allocators, so each sector of lcm(32, 128) = 128 bytes holds 4 blocks
            pool = _setup_cache_pool([full, sliding], num_sectors)
            cache = PagedAttentionCache.__new__(PagedAttentionCache)
            cache.pool = pool
            cache.cache_allocators = {"full_attention": full, "sliding_attention": sliding}
            return cache

        state = RequestState(request_id="req_0", initial_tokens=[0])

        # Each sector holds 4 pages of 4 tokens. 32 new tokens need 2 full-attention sectors but only 1 sliding
        # sector, since the sliding need is capped at the window (8 tokens = 2 pages): 3 sectors in total
        cache = make_cache(num_sectors=3)
        self.assertTrue(cache.can_store_request_tokens(state, 32, dry_run=True))
        self.assertEqual(cache.pool.num_free_sectors, 3)  # a dry run does not allocate
        self.assertFalse(make_cache(num_sectors=2).can_store_request_tokens(state, 32, dry_run=True))

        # Zero new tokens always fit, even with no free sectors
        empty_cache = make_cache(num_sectors=3)
        for _ in range(3):
            empty_cache.pool.allocate_sector(0)
        self.assertEqual(empty_cache.pool.num_free_sectors, 0)
        self.assertTrue(empty_cache.can_store_request_tokens(state, 0, dry_run=True))

        # A real allocation consumes the sectors
        cache = make_cache(num_sectors=3)
        self.assertTrue(cache.can_store_request_tokens(state, 32))
        self.assertEqual(cache.pool.num_free_sectors, 0)

        # Growing the now window-full request only costs full-attention blocks (1 fresh sector the pool cannot serve)
        state.position_offset = 32
        self.assertFalse(cache.can_store_request_tokens(state, 16, dry_run=True))

    @parameterized.expand(
        [
            # (block_size, block_table, past_length, query_length)
            # Contiguous blocks
            (32, [0, 1, 2], 0, 16),
            (32, [0, 1, 2], 0, 64),
            (32, [0, 1, 2], 16, 16),
            (32, [0, 1, 2], 31, 2),
            # Non-contiguous blocks
            (32, [0, 3, 6], 0, 64),
            (32, [2, 5, 8], 60, 10),
            # Different block sizes
            (16, [0, 1, 2, 3], 14, 4),
            (64, [0, 1], 60, 10),
        ]
    )
    def test_full_attention_get_indices(
        self,
        block_size: int,
        block_table: list[int],
        past_length: int,
        query_length: int,
    ) -> None:
        """Test FullAttentionCacheAllocator.get_read_indices and get_write_indices return correct physical indices."""
        allocator = _make_allocator(FullAttentionCacheAllocator, head_dim=8, num_kv_heads=2, page_size=block_size)
        allocator.block_table["req"] = block_table

        def reference_indices(start: int, end: int) -> list[int]:
            """Reference implementation: converts logical indices to physical row indices. The token slot t of block b
            lives at row b * block_physical_stride + t."""
            return [
                block_table[i // block_size] * allocator.block_physical_stride + i % block_size
                for i in range(start, end)
            ]

        # Test read indices (from 0 to past_length + query_length)
        expected_read = reference_indices(0, past_length + query_length)
        self.assertEqual(allocator.get_read_indices("req", past_length, query_length), expected_read)

        # Test write indices (from past_length to past_length + query_length)
        expected_write = reference_indices(past_length, past_length + query_length)
        self.assertEqual(allocator.get_write_indices("req", past_length, query_length), expected_write)

    @parameterized.expand(
        [
            # (block_size, sliding_window, block_table, past_length, query_length)
            # Prefill from empty: no cache read, only sentinels in the read indices
            (4, 8, [0, 1], 0, 3),
            # Decode within the window
            (4, 8, [0, 1], 5, 1),
            # Chunked prefill in the middle of the window
            (4, 8, [0, 1], 2, 4),
            # Past length beyond the window: rolling-buffer wrap-around
            (4, 8, [0, 1], 10, 1),
            (4, 8, [0, 1], 14, 3),
            # Non-contiguous blocks
            (4, 8, [3, 5], 6, 2),
            # Query longer than the window: write indices get left-padded with the write trash index
            (4, 8, [0, 1], 0, 10),
            # Single-block window (block_size == sliding_window)
            (4, 4, [7], 3, 1),
            # Larger block size
            (16, 32, [0, 1], 20, 4),
        ]
    )
    def test_sliding_attention_get_indices(
        self,
        block_size: int,
        sliding_window: int,
        block_table: list[int],
        past_length: int,
        query_length: int,
    ) -> None:
        """Test SlidingAttentionCacheAllocator.get_read_indices and get_write_indices place the cache, sentinel and
        write trash indices correctly, including for small block sizes and rolling-buffer wrap-around."""
        allocator = _make_allocator(
            SlidingAttentionCacheAllocator,
            head_dim=8,
            num_kv_heads=2,
            page_size=block_size,
            sliding_window=sliding_window,
        )
        allocator.block_table["req"] = block_table

        # The special indices live in the trash zone above the allocatable blocks (see PagedAttentionCache). We pick a
        # num_blocks larger than any block id used here so they never collide with real cache positions.
        num_blocks = 64
        self.assertTrue(all(b < num_blocks for b in block_table))
        allocator.read_trash_index = num_blocks * allocator.block_physical_stride
        allocator.sentinel_index = sentinel_index = num_blocks * allocator.block_physical_stride + 1
        allocator.write_trash_index = write_trash_index = (num_blocks + 1) * allocator.block_physical_stride

        def to_physical(position: int) -> int:
            """Reference position-to-physical-row mapping inside the rolling buffer."""
            slot = position % sliding_window
            return block_table[slot // block_size] * allocator.block_physical_stride + slot % block_size

        # Read indices: the last min(past_length, sliding_window - 1) positions, then one sentinel per query token
        read_cache_length = min(past_length, sliding_window - 1)
        read_start = past_length - read_cache_length
        expected_read = [to_physical(p) for p in range(read_start, read_start + read_cache_length)]
        expected_read += [sentinel_index] * query_length
        read = allocator.get_read_indices("req", past_length, query_length)

        # Main check
        self.assertEqual(read, expected_read)
        # No sentinel in the real indices
        self.assertNotIn(sentinel_index, read[:read_cache_length])
        # Cache reads land in allocated blocks
        for idx in read[:read_cache_length]:
            self.assertIn(idx // allocator.block_physical_stride, block_table)

        # Write indices: the last min(query_length, sliding_window) positions are stored in their slots, left-padded
        # with the write trash index when the query overflows the window
        write_cache_length = min(query_length, sliding_window)
        padding_length = query_length - write_cache_length
        read_start = past_length + padding_length
        expected_write = [write_trash_index] * padding_length
        expected_write += [to_physical(p) for p in range(read_start, read_start + write_cache_length)]
        write = allocator.get_write_indices("req", past_length, query_length)

        # Main check
        self.assertEqual(write, expected_write)
        # Trash only at the front
        self.assertNotIn(write_trash_index, write[padding_length:])
        # Cache writes land in allocated blocks
        for idx in write[padding_length:]:
            self.assertIn(idx // allocator.block_physical_stride, block_table)

    def test_fork_blocks_sharing_and_copy(self) -> None:
        """Tests forking at the allocator level: fully-written blocks are shared through a reference count, the others
        are backed by fresh blocks and copied, and a shared block returns to the pool only when its last owner frees."""
        ca_kwargs: dict[str, Any] = {"head_dim": 8, "num_kv_heads": 2, "page_size": 4}
        full = _make_allocator(FullAttentionCacheAllocator, layer_indices=[0, 1], **ca_kwargs)
        sliding = _make_allocator(
            SlidingAttentionCacheAllocator, layer_indices=[2], index=1, sliding_window=8, **ca_kwargs
        )

        num_sectors = 6
        pool = _setup_cache_pool([full, sliding], num_sectors)

        # Allocate a source request with 10 cached tokens: 3 full-attention blocks, 2 sliding ones (window of 8)
        past_length = 10
        for allocator in (full, sliding):
            for _ in range(allocator.needs_new_sectors("src", 0, past_length)):
                pool.allocate_sector(allocator.index)
            allocator.allocate_cache_to_request("src", 0, past_length)
        self.assertEqual(len(full.block_table["src"]), 3)
        self.assertEqual(len(sliding.block_table["src"]), 2)

        # Only the 2 fully-written full-attention blocks are shareable, and only when sharing is in use: the sliding
        # allocator never shares (use_block_sharing resolves to False despite allow_block_sharing=True)
        self.assertEqual(full.count_non_shareable_blocks("src", past_length), 1)
        self.assertEqual(sliding.count_non_shareable_blocks("src", past_length), 2)
        full.use_block_sharing = False
        self.assertEqual(full.count_non_shareable_blocks("src", past_length), 3)
        full.use_block_sharing = True

        # Stamp each source block with a distinct byte pattern, then fork a child request
        for allocator in (full, sliding):
            for block_id in allocator.block_table["src"]:
                allocator._copy_view[block_id] = (allocator.index * 100 + block_id) % 256
        for allocator, num_copied in ((full, 1), (sliding, 2)):
            missing_blocks = num_copied - pool.count_free_blocks(allocator.index)
            for _ in range((missing_blocks + allocator.blocks_per_sector - 1) // allocator.blocks_per_sector):
                pool.allocate_sector(allocator.index)
            src_blocks, dst_blocks = allocator.fork_blocks("src", "child", past_length)
            self.assertEqual(len(src_blocks), num_copied)
            allocator.copy_blocks(src_blocks, dst_blocks)
            # The child's table starts with the shared blocks, and the copied content matches the source
            num_shared = len(allocator.block_table["src"]) - num_copied
            self.assertEqual(allocator.block_table["child"][:num_shared], allocator.block_table["src"][:num_shared])
            for src_block, dst_block in zip(src_blocks, dst_blocks):
                self.assertTrue(torch.equal(allocator._copy_view[dst_block], allocator._copy_view[src_block]))

        # Shared blocks are ref-counted: freeing the source keeps them alive for the child
        shared_blocks = full.block_table["src"][:2]
        self.assertEqual(full.ledger.shared_ref_counts, dict.fromkeys(shared_blocks, 2))
        self.assertEqual(sliding.ledger.shared_ref_counts, {})
        # Sliding never shares: the child's table is fully disjoint from the source's
        self.assertTrue(set(sliding.block_table["child"]).isdisjoint(sliding.block_table["src"]))
        full.free_blocks("src")
        sliding.free_blocks("src")
        self.assertEqual(full.ledger.shared_ref_counts, {})  # counts of 1 are implicit
        self.assertEqual(full.block_table["child"][:2], shared_blocks)
        self.assertEqual(pool.count_free_blocks(full.index), 1)  # only the copied-from block was freed
        self.assertEqual(pool.count_free_blocks(sliding.index), 2)
        # Freeing the child releases everything: after reclaim, the pool is whole again
        full.free_blocks("child")
        sliding.free_blocks("child")
        pool.try_to_free_sectors()
        self.assertEqual(pool.num_free_sectors, num_sectors)

    def test_prefix_match_and_dedup(self) -> None:
        """Tests block de-duplication at the allocator level: completed blocks are hashed, later requests match them
        as a prefix, unreferenced hashed blocks are kept cached instead of freed, and eviction returns them to the
        pool."""
        allocator = _make_allocator(FullAttentionCacheAllocator, head_dim=8, num_kv_heads=2, page_size=4)
        num_sectors = 8
        pool = _setup_cache_pool([allocator], num_sectors)
        ledger = allocator.ledger

        def allocate(request_id: str, num_tokens: int) -> None:
            for _ in range(allocator.needs_new_sectors(request_id, 0, num_tokens)):
                pool.allocate_sector(0)
            allocator.allocate_cache_to_request(request_id, 0, num_tokens)

        # "src" caches 10 tokens over 3 blocks, of which the first 2 are complete (page_size = 4)
        tokens = list(range(100, 110))
        allocate("src", 10)
        src_table = allocator.block_table["src"][:]
        allocator.mark_complete_blocks("src", tokens, new_new_blocks=2, hash_root=0)
        self.assertEqual(len(ledger.hash_to_block), 2)
        self.assertEqual(set(ledger.block_to_hash), set(src_table[:2]))

        # A request computing the same content is de-duplicated on the spot: it adopts the existing blocks, its
        # duplicates are freed immediately, and no new hash is registered
        allocate("dup", 10)
        allocator.mark_complete_blocks("dup", tokens, new_new_blocks=2, hash_root=0)
        self.assertEqual(len(ledger.hash_to_block), 2)
        self.assertEqual(allocator.block_table["dup"][:2], src_table[:2])
        self.assertEqual(pool.count_free_blocks(0), 2)  # the two duplicate blocks were freed by the swap
        self.assertEqual(ledger.shared_ref_counts, dict.fromkeys(src_table[:2], 2))
        allocator.free_blocks("dup")  # releases the adopted blocks and frees its own incomplete one
        self.assertEqual(pool.count_free_blocks(0), 3)

        def match_and_acquire(request_id: str, prompt: list[int]) -> int:
            """Mirrors PagedAttentionCache.search_prefix_match at the single-allocator level."""
            matched_blocks = allocator.match_prefix_blocks(prompt, hash_root=0)
            prefix_len = len(matched_blocks) * allocator.tokens_per_page
            allocator.acquire_prefix_blocks(request_id, prefix_len, matched_blocks)
            return prefix_len

        # Prefix matching: same 8 first tokens match 2 blocks, 5 matching tokens only cover 1 complete block, and a
        # prompt that is an exact multiple of the page size never matches its own last block
        self.assertEqual(match_and_acquire("same", tokens[:8] + [1, 2, 3]), 8)
        self.assertEqual(allocator.block_table["same"], src_table[:2])
        self.assertEqual(match_and_acquire("partial", tokens[:5] + [9, 9, 9]), 4)
        self.assertEqual(match_and_acquire("exact", tokens[:8]), 4)
        self.assertEqual(ledger.shared_ref_counts, {src_table[0]: 4, src_table[1]: 2})

        # Freeing every request moves the hashed blocks to the cached set, not to the pool
        for request_id in ("src", "same", "partial", "exact"):
            allocator.free_blocks(request_id)
        self.assertEqual(set(ledger.cached_blocks), set(src_table[:2]))
        self.assertEqual(pool.count_free_blocks(0), 4)  # only the incomplete block of "src" was freed

        # A new match claims the cached blocks back, and freeing it caches them again
        self.assertEqual(match_and_acquire("revive", tokens[:8] + [7]), 8)
        self.assertEqual(ledger.cached_blocks, {})
        self.assertEqual(ledger.shared_ref_counts, {})  # single owner stays implicit
        allocator.free_blocks("revive")

        # Eviction drops the hashes and releases the blocks: the pool ends up whole again
        evicted_blocks = ledger.evict_cached_blocks()
        self.assertEqual(set(evicted_blocks), set(src_table[:2]))
        self.assertEqual(ledger.hash_to_block, {})
        pool.free_blocks(0, evicted_blocks)
        pool.try_to_free_sectors()
        self.assertEqual(pool.num_free_sectors, num_sectors)

    def test_count_storable_requests(self) -> None:
        """Tests the cumulative fit simulation: when a request opens a fresh sector, the sector's unused blocks must
        be credited to the following requests, which a per-request or global-sum check would miss."""
        allocator = _make_allocator(
            FullAttentionCacheAllocator, head_dim=2, num_kv_heads=1, page_size=4, allow_block_sharing=False
        )
        # bytes_per_block = 32 and bytes_per_sector = lcm(32, 128) = 128, so each sector holds 4 blocks
        pool = _setup_cache_pool([allocator], num_sectors=2)
        self.assertEqual(allocator.blocks_per_sector, 4)

        # Build a bare cache exposing only what the simulation reads
        cache = PagedAttentionCache.__new__(PagedAttentionCache)
        cache.pool = pool
        cache.cache_allocators = {"full_attention": allocator}

        def blocks_needed(num_blocks: int) -> dict[str, int]:
            return {"full_attention": num_blocks}

        # 8 free blocks in 2 sectors: four 2-block requests fit thanks to the leftover blocks of opened sectors
        # (a per-request ceil would claim 1 sector each and only admit 2), and a fifth request does not fit
        requests = [blocks_needed(2) for _ in range(5)]
        self.assertEqual(cache.count_storable_requests(requests[:4]), 4)
        self.assertEqual(cache.count_storable_requests(requests), 4)

        # 3-block requests: r1 opens a sector (1 block left), r2 takes it and opens the last sector (2 blocks left),
        # r3 needs a third sector that does not exist
        requests = [blocks_needed(3) for _ in range(3)]
        self.assertEqual(cache.count_storable_requests(requests), 2)

        # Blocks already free in the allocator's bucket count towards the fit
        pool.allocate_sector(0)
        self.assertEqual(cache.count_storable_requests([blocks_needed(4), blocks_needed(4)]), 2)

    def test_reserve_cpu_blocks_with_fully_free_sector(self) -> None:
        """Checks that reserving CPU blocks returns None, instead of raising, when the CPU pool is too small. The pool
        has two sectors of 4 blocks. Allocator "a" owns one that is fully free, and allocator "b" owns one with no
        free block left. To give "b" a new sector, the reservation releases the sector of "a", which also removes its
        4 blocks from the free blocks of "a". These blocks must not still be counted for "a"."""
        allocators = {
            "a": SimpleNamespace(index=0, blocks_per_sector=4),
            "b": SimpleNamespace(index=1, blocks_per_sector=4),
        }
        cpu_pool = CachePool(num_sectors=2, num_allocators=2, num_reserved_sectors=0)
        for allocator in allocators.values():
            cpu_pool.set_blocks_per_sector(allocator.index, allocator.blocks_per_sector)
            cpu_pool.allocate_sector(allocator.index)
        cpu_pool.get_free_blocks(allocators["b"].index, 4)

        # Build a bare offloading manager exposing only what the reservation reads
        manager = OffloadingManager.__new__(OffloadingManager)
        manager.cache = SimpleNamespace(cache_allocators=allocators)
        manager._cpu_pool = cpu_pool

        # 4 blocks of "a" and 1 block of "b" need two sectors, and only one sector can be released
        self.assertIsNone(manager._reserve_cpu_blocks({"a": 4, "b": 1}))

    @parameterized.expand(
        [
            # (block_size, sliding_window, block_table, query_lengths)
            # Prefill shorter than the window, then decode past the wrap-around
            (4, 8, [0, 1], [3] + [1] * 16),
            # Prefill exactly the size of the window, then decode
            (4, 8, [0, 1], [8] + [1] * 16),
            # Prefill longer than the window, then decode
            (4, 8, [3, 5], [11] + [1] * 16),
            # Chunked prefill, with chunks smaller and larger than the window
            (4, 8, [0, 1], [3, 5, 4, 10, 2] + [1] * 8),
            # Single-block window
            (4, 4, [7], [1] * 12),
            # Larger block size
            (16, 32, [0, 1], [5] + [1] * 40),
        ]
    )
    def test_sliding_attention_read_write_round_trip(
        self,
        block_size: int,
        sliding_window: int,
        block_table: list[int],
        query_lengths: list[int],
    ) -> None:
        """Replays a sequence of prefill/decode steps through the rolling buffer, tracking which logical token each
        physical slot holds, and checks that every read returns the `sliding_window - 1` most recent tokens in
        chronological order. Reads and writes are only consistent with each other if both agree on where a given
        logical position lives, so this catches off-by-one errors that the two index computations would otherwise hide
        from each other."""
        allocator = _make_allocator(
            SlidingAttentionCacheAllocator,
            head_dim=8,
            num_kv_heads=2,
            page_size=block_size,
            sliding_window=sliding_window,
        )
        allocator.block_table["req"] = block_table
        # Special indices are normally set when registering the cache tensor, which we skip here. Physical indices are
        # always non-negative, so negative sentinels cannot collide with them.
        allocator.sentinel_index = -1
        allocator.write_trash_index = -2

        slot_to_token: dict[int, int] = {}  # physical slot -> logical position currently stored there
        past_length = 0
        for query_length in query_lengths:
            # Reads happen before writes, and only when there is cache to read from
            if past_length > 0:
                read = allocator.get_read_indices("req", past_length, query_length)
                self.assertEqual(read[-query_length:], [allocator.sentinel_index] * query_length)
                cached_tokens = [slot_to_token[idx] for idx in read[:-query_length]]
                expected_tokens = list(range(max(0, past_length - sliding_window + 1), past_length))
                self.assertEqual(
                    cached_tokens,
                    expected_tokens,
                    f"Wrong cache read at {past_length = } for {sliding_window = }, {block_size = }",
                )
            for offset, idx in enumerate(allocator.get_write_indices("req", past_length, query_length)):
                if idx != allocator.write_trash_index:
                    slot_to_token[idx] = past_length + offset
            past_length += query_length

    def test_linear_attention_blocks_and_indices(self) -> None:
        """A request owns one block of states for its whole life. It reads from the zeroed read trash while it has no
        past, then from its block, and it always writes to its block."""
        allocator = _make_linear_allocator(layer_indices=[0, 2])
        pool = _setup_cache_pool([allocator], num_sectors=2)
        pool.allocate_sector(allocator.index)

        self.assertEqual(allocator.needs_new_blocks("req", 0, 5), 1)
        allocator.allocate_cache_to_request("req", 0, 5)
        block = allocator.block_table["req"]
        self.assertEqual(len(block), 1)
        self.assertEqual(allocator.needs_new_blocks("req", 5, 100), 0)

        self.assertEqual(allocator.get_read_indices("req", 0, 5), [allocator.read_trash_index])
        self.assertEqual(allocator.get_read_indices("req", 5, 1), block)
        self.assertEqual(allocator.get_write_indices("req", 0, 5), block)
        self.assertEqual(allocator.get_write_indices("req", 5, 1), block)
        self.assertNotIn(block[0], (allocator.read_trash_index, allocator.write_trash_index))

        # The block goes back to the pool when the request is freed
        free_blocks = pool.count_free_blocks(allocator.index)
        allocator.free_blocks("req")
        self.assertEqual(pool.count_free_blocks(allocator.index), free_blocks + 1)

    def test_linear_attention_block_padding(self) -> None:
        """The linear attention block is padded so the sector, the LCM of all block sizes, stays small. With the
        geometry of Qwen3.5-0.8B, the sector goes from 2,385 MiB to 57 MiB for 1.97% of padding."""
        allocator = _make_linear_allocator(
            layer_indices=list(range(18)),
            conv_dim=6144,
            conv_kernel_size=4,
            recurrent_shape=(16, 128, 128),
            conv_dtype=torch.bfloat16,
        )
        full_attention_block = 3 * 2**20  # 6 layers of 256 tokens with 2 KV heads of dimension 256, in bfloat16
        unpadded_block = allocator.bytes_per_block
        self.assertEqual(math.lcm(full_attention_block, unpadded_block, 128), 2385 * 2**20)
        allocator.pad_block(full_attention_block)
        self.assertEqual(allocator.bytes_per_block, 19 * 2**20)
        self.assertEqual(math.lcm(full_attention_block, allocator.bytes_per_block, 128), 57 * 2**20)
        self.assertLessEqual(allocator.bytes_per_block, 1.02 * unpadded_block)

        # A tiny block is still padded to a multiple of 128 bytes, even past the padding budget
        allocator = _make_linear_allocator(layer_indices=[0])
        allocator.pad_block(1000)
        self.assertEqual(allocator.bytes_per_block, 256)

    def test_linear_attention_states_round_trip(self) -> None:
        """The states of each layer are views into the padded blocks. A request with no past reads zeros through the
        read trash, the states written to its block are read back, and neither layers nor blocks overlap."""
        allocator = _make_linear_allocator(layer_indices=[0, 2])
        allocator.pad_block(1000)  # pads the 304-byte block to 384 bytes, so the views have to skip the padding
        pool = _setup_cache_pool([allocator], num_sectors=2)
        for _ in range(2):
            pool.allocate_sector(allocator.index)
        cache = PagedAttentionCache.__new__(PagedAttentionCache)
        cache.layer_to_allocator = {0: allocator, 2: allocator}
        for request_id in ("a", "b"):
            allocator.allocate_cache_to_request(request_id, 0, 1)
        blocks = torch.tensor([allocator.block_table["a"][0], allocator.block_table["b"][0]])

        # New requests read the read trash: they have no previous state, and their initial recurrent states are zeros
        read_index = torch.full((2,), allocator.read_trash_index)
        kwargs = {"read_index": [read_index], "write_index": [blocks]}
        initial_state = cache.get_recurrent_state(0, 0, kwargs=dict(kwargs))[read_index]
        self.assertEqual(tuple(initial_state.shape), (2, 2, 4, 4))
        self.assertTrue((initial_state == 0).all())
        # get_conv_state returns the states of all blocks and selects this allocator's indices in the kwargs it gets
        self.assertTrue((cache.get_conv_state(0, 0, kwargs=dict(kwargs))[read_index] == 0).all())

        # Write the states of layer 0 to the blocks, then read them back as the next initial states
        torch.manual_seed(0)
        recurrent_states = torch.randn(2, 2, 4, 4)
        conv_states = torch.randn(2, 6, 2)  # [batch_size, conv_dim, conv_kernel_size - 1], as the conv sees them
        cache.update_recurrent_state(recurrent_states, 0, **kwargs)
        conv_state = cache.get_conv_state(0, 0, kwargs=dict(kwargs))
        conv_state.index_copy_(0, blocks, conv_states.to(conv_state.dtype))
        kwargs["read_index"] = [blocks]
        torch.testing.assert_close(cache.get_recurrent_state(0, 0, kwargs=dict(kwargs))[blocks], recurrent_states)
        torch.testing.assert_close(
            cache.get_conv_state(0, 0, kwargs=dict(kwargs))[blocks], conv_states.to(torch.float16)
        )

        # Layer 2 uses the same blocks but other bytes, and the read trash still holds zeros
        self.assertTrue((cache.get_recurrent_state(2, 0, kwargs=dict(kwargs))[blocks] == 0).all())
        self.assertTrue((cache.get_conv_state(2, 0, kwargs=dict(kwargs))[blocks] == 0).all())
        self.assertTrue((cache.get_recurrent_state(0, 0, kwargs=dict(kwargs))[allocator.read_trash_index] == 0).all())
        self.assertTrue((cache.get_conv_state(0, 0, kwargs=dict(kwargs))[allocator.read_trash_index] == 0).all())

    def test_linear_attention_misaligned_states_raise(self) -> None:
        """Each state is viewed in its own dtype from its byte offset. A float16 conv state of 3 elements would leave
        the float32 recurrent state on a misaligned offset, so it is refused."""
        with self.assertRaisesRegex(ValueError, "Misaligned linear attention states"):
            _make_linear_allocator(layer_indices=[0], conv_dim=3, conv_kernel_size=2)

    @parameterized.expand(
        [
            # (sequence lengths, whether each sequence has a cached state, conv kernel size)
            ([3, 1, 5], [True, False, True], 2),
            ([3, 1, 5], [True, True, False], 4),
            ([1, 1, 1], [True, True, True], 4),  # decode tokens only
            ([2, 6], [False, True], 7),  # sequences shorter than the kernel
        ]
    )
    def test_conv1d_and_update_varlen(
        self, lengths: list[int], has_previous: list[bool], conv_kernel_size: int
    ) -> None:
        """Each packed sequence is convolved after the state at its read index (the zero-filled read trash if it has
        none), as if it was convolved alone. The last inputs it sees become its new cached state, at its write index,
        and the other cached states, including the read trash, are kept."""
        torch.manual_seed(0)
        conv_dim, state_len, cache_size = 5, conv_kernel_size - 1, 6
        weight, bias = torch.randn(conv_dim, conv_kernel_size), torch.randn(conv_dim)
        # The cache is channels-last, and handed out as [cache_size, conv_dim, state_len] like the paged cache does
        conv_state = torch.randn(cache_size, state_len, conv_dim).transpose(1, 2)
        conv_state[0] = 0  # the read trash
        old_conv_state = conv_state.clone()
        write_index = torch.tensor([4, 1, 3][: len(lengths)])
        read_index = torch.where(torch.tensor(has_previous), write_index, 0)
        hidden_states = torch.randn(conv_dim, sum(lengths))
        cu_seq_lens_q = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)

        out = conv1d_and_update_varlen(
            hidden_states, weight, bias, conv_state, cu_seq_lens_q, read_index, write_index, "silu"
        )

        bounds = cu_seq_lens_q.tolist()
        for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            window = torch.cat([old_conv_state[read_index[i]], hidden_states[:, start:end]], dim=-1)
            expected = torch.nn.functional.conv1d(window[None], weight[:, None], bias, groups=conv_dim)[0]
            torch.testing.assert_close(out[:, start:end], torch.nn.functional.silu(expected))
            torch.testing.assert_close(conv_state[write_index[i]], window[:, -state_len:])
        untouched = [j for j in range(cache_size) if j not in write_index.tolist()]
        torch.testing.assert_close(conv_state[untouched], old_conv_state[untouched])

    def test_generate_batch_under_inference_mode(self) -> None:
        """The background generation thread runs in the caller's `torch.inference_mode()`."""
        tokenizer, model = get_tokenizer_and_model(
            "hf-internal-testing/tiny-random-LlamaForCausalLM", "sdpa", torch_device, dtype=torch.float32
        )
        input_ids = get_generation_inputs(["Where is Paris?"], tokenizer, for_continuous_batching=True)
        generation_config = GenerationConfig(do_sample=False, max_new_tokens=5, eos_token_id=-1)
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=False,
            use_async_batching=False,
            auto_switch_to_flash=False,
            num_blocks=16,
            max_batch_tokens=256,
        )

        expected = model.generate_batch(
            inputs=input_ids,
            generation_config=generation_config,
            continuous_batching_config=continuous_batching_config,
        )
        forward_in_inference_mode = []
        model.register_forward_pre_hook(lambda *_: forward_in_inference_mode.append(torch.is_inference_mode_enabled()))
        with torch.inference_mode():
            outputs = model.generate_batch(
                inputs=input_ids,
                generation_config=generation_config,
                continuous_batching_config=continuous_batching_config,
            )
        self.assertTrue(forward_in_inference_mode)
        self.assertTrue(all(forward_in_inference_mode))
        self.assertEqual(len(outputs["req_0"].generated_tokens), 5)
        self.assertEqual(outputs["req_0"].generated_tokens, expected["req_0"].generated_tokens)

    def test_generate_batch_requests_too_big_for_the_cache(self) -> None:
        """A request whose prompt fits in the cache but not with all its new tokens fails once it fills the cache, and
        one whose prompt doesn't fit is denied, both along with their return sequences, instead of crashing the
        generation loop once the cache is full."""
        _, model = get_tokenizer_and_model(
            "hf-internal-testing/tiny-random-LlamaForCausalLM", "sdpa", torch_device, dtype=torch.float32
        )
        generation_config = GenerationConfig(
            do_sample=True, max_new_tokens=20, num_return_sequences=2, eos_token_id=-1
        )
        # The model only has full attention layers, so the cache holds exactly 16 * 16 = 256 tokens
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=False,
            use_async_batching=False,
            auto_switch_to_flash=False,
            num_blocks=16,
            page_size=16,
            max_batch_tokens=256,
        )

        outputs = model.generate_batch(
            inputs=[[1] * 10, [1] * 250, [1] * 256],
            generation_config=generation_config,
            continuous_batching_config=continuous_batching_config,
        )
        for request_id in ["req_0", "req_0__child#0"]:
            self.assertEqual(outputs[request_id].status, RequestStatus.FINISHED)
            self.assertEqual(len(outputs[request_id].generated_tokens), 20)
        # req_1 fills the cache with its prompt and 6 new tokens, and fails as it can't store the 7th it generated
        for request_id in ["req_1", "req_1__child#0"]:
            self.assertEqual(outputs[request_id].status, RequestStatus.FAILED)
            self.assertEqual(len(outputs[request_id].generated_tokens), 7)
            self.assertIn("filled the KV cache", outputs[request_id].error)
        # The prompt of req_2 leaves no room for a new token
        for request_id in ["req_2", "req_2__child#0"]:
            self.assertEqual(outputs[request_id].status, RequestStatus.FAILED)
            self.assertIn("needs 257 tokens", outputs[request_id].error)

    def test_continuous_batching_no_accelerators(self) -> None:
        """Test continuous batching generation when no accelerator is available. It uses a simulated CPU-only PyTorch
        environment by mocking all accelerator availability checks to return False"""
        model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        # Accelerator availability are cached, so we clear the cache before mocking to ensure the CPU-only
        cached_availability_checks = [is_torch_cuda_available, is_torch_mps_available, is_torch_xpu_available]
        for check in cached_availability_checks:
            check.cache_clear()

        # Mock all accelerator availability checks to simulate CPU-only PyTorch
        try:
            with (
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.xpu.is_available", return_value=False),
                patch("torch.backends.mps.is_available", return_value=False),
            ):
                # Verify patches work
                self.assertFalse(torch.cuda.is_available())
                self.assertFalse(is_torch_xpu_available())
                self.assertFalse(torch.backends.mps.is_available())

                tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", "cpu", dtype=torch.float32)
                user_messages = ["Where is Paris?"]
                input_ids = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=True)
                num_input_tokens = len(input_ids[0])

                model.generation_config.max_new_tokens = 10
                model.generation_config.do_sample = False

                continuous_batching_config = ContinuousBatchingConfig(
                    use_cuda_graph=False,
                    use_async_batching=False,
                    auto_switch_to_flash=False,
                    num_blocks=16,
                    max_batch_tokens=256,
                )

                # This should not crash even with all accelerators unavailable
                outputs = model.generate_batch(
                    inputs=input_ids,
                    generation_config=model.generation_config,
                    continuous_batching_config=continuous_batching_config,
                )
                cb_output_tokens = outputs["req_0"].generated_tokens

                # Verify we got outputs
                self.assertEqual(len(outputs), len(input_ids))
                for output in outputs.values():
                    self.assertIsNotNone(output.generated_tokens)
                    self.assertGreater(len(output.generated_tokens), 0)

                # Run regular generation to compare
                inputs = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=False)
                generate_outputs = model.generate(**inputs, generation_config=model.generation_config)
                generate_output_tokens = generate_outputs[0, num_input_tokens:].tolist()

                self.assertEqual(cb_output_tokens, generate_output_tokens)
        finally:
            # Clear the caches again so the mocked availabilities do not leak into subsequent tests.
            for check in cached_availability_checks:
                check.cache_clear()

    @parameterized.expand(["eager", "sdpa"])
    def test_continuous_batching_mla(self, attn_implementation: str) -> None:
        """Test continuous batching on a model with MLA layers: they cache two latents of different shapes rather than
        keys and values of shape [num_key_value_heads, head_dim]."""
        torch.manual_seed(0)
        # The default tester config has latents of the same shape, so we make them ragged like real checkpoints
        config = DeepseekV3ModelTester(self, qk_rope_head_dim=8).get_config()
        model = DeepseekV3ForCausalLM(config).to(torch_device).eval()
        model.set_attn_implementation(attn_implementation)
        generation_config = GenerationConfig(max_new_tokens=10, do_sample=False, pad_token_id=config.pad_token_id)
        # Prompts both shorter and longer than max_batch_tokens, so the prefill of the long one reads from the cache
        input_ids = [torch.randint(1, config.vocab_size, (length,)).tolist() for length in (5, 23, 70)]

        continuous_batching_config = ContinuousBatchingConfig(
            auto_switch_to_flash=False, page_size=16, num_blocks=64, max_batch_tokens=64, return_logprobs=True
        )
        outputs = model.generate_batch(
            inputs=input_ids,
            generation_config=generation_config,
            continuous_batching_config=continuous_batching_config,
        )

        # The logprobs of the generated tokens have to match those of a plain forward over each whole sequence. Greedy
        # tokens alone tell little on a tiny random model: a lost cache row can leave the argmax unchanged
        self.assertEqual(len(outputs), len(input_ids))
        for output in outputs.values():
            self.assertIsNone(output.error)
            self.assertEqual(len(output.generated_tokens), generation_config.max_new_tokens)
            sequence = torch.tensor([output.prompt_ids + output.generated_tokens], device=torch_device)
            with torch.no_grad():
                logprobs = model(sequence).logits[0].float().log_softmax(dim=-1)
            generated = torch.tensor(output.generated_tokens, device=torch_device)
            expected = logprobs[len(output.prompt_ids) - 1 : -1].gather(-1, generated[:, None])[:, 0]
            torch.testing.assert_close(torch.tensor(output.logprobs, device=torch_device), expected, rtol=0, atol=1e-4)

    def test_output_router_deliver_to_queue(self):
        """Test that OutputRouter.deliver places outputs on the queue when no handler is registered."""
        router = OutputRouter()
        output = GenerationOutput(request_id="req_0", status=RequestStatus.FINISHED)
        router.deliver(output)
        result = router.output_queue.get_nowait()
        self.assertEqual(result.request_id, "req_0")
        self.assertTrue(router.output_queue.empty())

    def test_output_router_deliver_to_handler(self):
        """Test that OutputRouter.deliver forwards to a registered handler instead of the queue."""
        router = OutputRouter()
        received = []
        loop = unittest.mock.Mock()

        with router._lock:
            router.result_handlers["req_0"] = (lambda out: received.append(out), loop)

        output = GenerationOutput(request_id="req_0", status=RequestStatus.DECODING)
        router.deliver(output)

        # TODO: the loop is a mock so the handler never runs: check the call args instead, and drop `received`
        loop.call_soon_threadsafe.assert_called_once()
        self.assertTrue(router.output_queue.empty())

    def test_distributed_helper_no_dist(self) -> None:
        """Test that DistributedHelper falls back to a single-rank, TP-driver setup when distributed is not on."""
        helper = DistributedHelper(device_mesh=None, cpu_group_timeout=300, tp_plan={})
        self.assertFalse(helper.dist_on)
        self.assertEqual(helper.global_rank, 0)
        self.assertEqual(helper.world_size, 1)
        self.assertEqual(helper.tp_size, 1)
        self.assertEqual(helper.tp_local_rank, 0)
        self.assertEqual(helper.dp_rank, 0)
        self.assertEqual(helper.dp_size, 1)
        self.assertTrue(helper.is_tp_driver)
        self.assertIsNone(helper.tp_group)
        self.assertIsNone(helper.cpu_comm_group)

        # Tensor and object broadcasts should be no-ops without a TP group
        tensor = torch.tensor([1.0, 2.0])
        self.assertTrue(torch.equal(helper.tp_broadcast_from_rank_0(tensor), tensor))
        obj = {"some_request": "payload"}
        self.assertIs(helper.tp_broadcast_object_from_rank_0(obj), obj)

        # All-reduce-min should be a no-op without a TP group
        reduce_tensor = torch.tensor([7, 3], dtype=torch.int64)
        self.assertIs(helper.tp_all_reduce_min(reduce_tensor), reduce_tensor)
        self.assertTrue(torch.equal(reduce_tensor, torch.tensor([7, 3], dtype=torch.int64)))

    @parameterized.expand(
        [
            (AutoModelForCausalLM, "hf-tiny-v2/tiny-random-Qwen3ForCausalLM"),
            (AutoModelForImageTextToText, "hf-tiny-v2/tiny-random-Gemma3ForConditionalGeneration"),
        ]
    )
    def test_distributed_helper_finds_the_sharded_kv_heads(self, auto_class: type, model_id: str) -> None:
        """The cache splits the key/value heads across ranks when the model's TP plan shards the key and value
        projections, whatever the path to the decoder layers: `model.language_model.layers` in a vision-language
        model."""
        with torch.device("meta"):
            model = auto_class.from_config(AutoConfig.from_pretrained(model_id))
        helper = DistributedHelper(device_mesh=None, cpu_group_timeout=300, tp_plan=model.tp_plan)
        self.assertTrue(helper.are_kv_heads_tp_ed())

    def test_distributed_helper_set_tp_seed_no_dist(self) -> None:
        """Test that set_tp_seed sets a torch seed without distributed initialized, both with and without a user seed."""
        helper = DistributedHelper(device_mesh=None, cpu_group_timeout=300, tp_plan={})

        # Explicit seed: torch RNG state must be reproducible across calls
        helper.set_tp_seed(seed=42, model_device=torch.device("cpu"))
        first = torch.randint(0, 2**31 - 1, (4,))
        helper.set_tp_seed(seed=42, model_device=torch.device("cpu"))
        second = torch.randint(0, 2**31 - 1, (4,))
        self.assertTrue(torch.equal(first, second))

        # No seed: should not raise and should still set a torch seed
        helper.set_tp_seed(seed=None, model_device=torch.device("cpu"))

    def test_continuous_batching_config_disables_nccl_graph_mixing(self) -> None:
        """Test that ContinuousBatchingConfig sets NCCL_GRAPH_MIXING_SUPPORT=0 only under a distributed launch
        (WORLD_SIZE > 1) and respects the disable_nccl_graph_mixing flag."""
        original_nccl = os.environ.pop("NCCL_GRAPH_MIXING_SUPPORT", None)
        original_ws = os.environ.pop("WORLD_SIZE", None)
        try:
            # Single-GPU launch (no WORLD_SIZE): env var is left untouched
            ContinuousBatchingConfig()
            self.assertNotIn("NCCL_GRAPH_MIXING_SUPPORT", os.environ)

            # Distributed launch (WORLD_SIZE > 1): env var is set to "0"
            os.environ["WORLD_SIZE"] = "2"
            ContinuousBatchingConfig()
            self.assertEqual(os.environ.get("NCCL_GRAPH_MIXING_SUPPORT"), "0")

            # Explicitly disabled flag: env var is left untouched even under a distributed launch
            os.environ.pop("NCCL_GRAPH_MIXING_SUPPORT", None)
            ContinuousBatchingConfig(disable_nccl_graph_mixing=False)
            self.assertNotIn("NCCL_GRAPH_MIXING_SUPPORT", os.environ)

            # setdefault semantics: a pre-existing value is preserved
            os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = "1"
            ContinuousBatchingConfig()
            self.assertEqual(os.environ.get("NCCL_GRAPH_MIXING_SUPPORT"), "1")
        finally:
            if original_nccl is None:
                os.environ.pop("NCCL_GRAPH_MIXING_SUPPORT", None)
            else:
                os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = original_nccl
            if original_ws is None:
                os.environ.pop("WORLD_SIZE", None)
            else:
                os.environ["WORLD_SIZE"] = original_ws


@unittest.skipUnless(compile_regions.REGIONS_SUPPORTED, "Compile regions need a more recent version of PyTorch.")
class ContinuousBatchingCompileRegionsTest(unittest.TestCase):
    """Tests for the compile regions of the decoder layers, which are used when a continuous batching forward is
    compiled with flash attention. They run on CPU, with reference flash attention kernels."""

    def tearDown(self) -> None:
        flush_memory(flush_compile=True)

    def _get_model(self, kind: str) -> PreTrainedModel:
        """Returns a tiny random model, with at least two layers of each kind so that a region is reused."""
        torch.manual_seed(0)
        sizes = {
            "vocab_size": 99,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "pad_token_id": 0,
        }
        if kind == "mla":
            config = DeepseekV3ModelTester(self, qk_rope_head_dim=8).get_config()
            model = DeepseekV3ForCausalLM(config)
        elif kind == "linear_attention":
            layer_types = ["linear_attention", "linear_attention", "full_attention", "full_attention"]
            config = Qwen3_5TextConfig(
                **sizes,
                head_dim=8,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                layer_types=layer_types,
            )
            model = Qwen3_5ForCausalLM(config)
        else:
            # With a sliding window, the two first layers still use full attention: the cache has two allocators
            is_sliding = kind == "sliding_attention"
            config = Qwen2Config(**sizes, use_sliding_window=is_sliding, sliding_window=16, max_window_layers=2)
            model = Qwen2ForCausalLM(config)
        return model.eval()

    @parameterized.expand(
        [
            ("full_attention", True, 0),
            ("full_attention", False, 0),
            ("full_attention", False, 8),  # with the block table, which only decode batches use
            ("sliding_attention", True, 0),
            ("mla", True, 0),
            ("linear_attention", True, 0),
            ("linear_attention", False, 0),
        ]
    )
    def test_compile_regions_parity(self, kind: str, compile_varlen: bool, max_blocks_per_request: int) -> None:
        """A forward compiled with regions gives the same logprobs as one that is not compiled. When only the decode
        batches are compiled, the regions read a cache that was written outside of them."""
        model = self._get_model(kind)
        generation_config = GenerationConfig(max_new_tokens=12, do_sample=False, pad_token_id=0, eos_token_id=None)
        # Prompts both shorter and longer than max_batch_tokens, so the prefill of the long one reads from the cache
        generator = torch.Generator().manual_seed(0)
        input_ids = [torch.randint(1, 99, (length,), generator=generator).tolist() for length in (5, 23, 70)]
        # Without regions, the flash attention path cannot be compiled as a single graph: `fullgraph` makes sure that
        # the regions are used. The `aot_eager` backend does not need a C++ compiler.
        compile_config = CompileConfig(backend="aot_eager", fullgraph=True, dynamic=True)

        # If a layer gets no region, the manager compiles without `fullgraph`, which would hide that no region is used
        all_logprobs, prepared = [], []
        prepare_regions = compile_regions._prepare_compile_regions
        record_prepared = patch.object(
            continuous_api,
            "_prepare_compile_regions",
            side_effect=lambda *args: prepared.append(prepare_regions(*args)) or prepared[-1],
        )
        with reference_flash_attention(model), record_prepared:
            for config in (None, compile_config):
                continuous_batching_config = ContinuousBatchingConfig(
                    page_size=16,
                    num_blocks=64,
                    max_batch_tokens=32,
                    max_blocks_per_request=max_blocks_per_request,
                    q_padding_lower_bound=8,
                    kv_padding_lower_bound=32,
                    use_cuda_graph=False,
                    return_logprobs=True,
                    varlen_compile_config=config if compile_varlen else None,
                    decode_compile_config=config,
                )
                outputs = model.generate_batch(
                    inputs=input_ids,
                    generation_config=generation_config,
                    continuous_batching_config=continuous_batching_config,
                    warmup=False,
                )
                self.assertEqual(len(outputs), len(input_ids))
                for output in outputs.values():
                    self.assertIsNone(output.error)
                    self.assertEqual(len(output.generated_tokens), generation_config.max_new_tokens)
                all_logprobs.append([outputs[request_id].logprobs for request_id in sorted(outputs)])

        self.assertTrue(prepared and all(prepared))
        # Greedy tokens alone tell little on a tiny random model: a lost cache row can leave the argmax unchanged
        torch.testing.assert_close(torch.tensor(all_logprobs[1]), torch.tensor(all_logprobs[0]), rtol=0, atol=1e-4)

    @require_torch_accelerator
    def test_compile_regions_second_session(self) -> None:
        """A forward is compiled again when a second session changes what it returns. The cache of the second session
        has another size, and the regions must still be reused by all the layers. This needs the default backend,
        whose checks on reused regions `aot_eager` does not run."""
        model = self._get_model("full_attention").to(torch_device)
        generation_config = GenerationConfig(max_new_tokens=4, do_sample=False, pad_token_id=0, eos_token_id=None)
        with reference_flash_attention(model):
            for num_blocks, return_logprobs in ((64, False), (96, True)):
                continuous_batching_config = ContinuousBatchingConfig(
                    page_size=16,
                    num_blocks=num_blocks,
                    max_batch_tokens=32,
                    use_cuda_graph=False,
                    return_logprobs=return_logprobs,
                    decode_compile_config=CompileConfig(fullgraph=True, dynamic=True),
                )
                outputs = model.generate_batch(
                    inputs=[[1, 2, 3, 4, 5]],
                    generation_config=generation_config,
                    continuous_batching_config=continuous_batching_config,
                    warmup=False,
                )
                for output in outputs.values():
                    self.assertIsNone(output.error)
                    self.assertEqual(len(output.generated_tokens), generation_config.max_new_tokens)

    def test_compile_region_views(self) -> None:
        """The view of the cache that the layers of an allocator take in their region holds the tensors each layer uses
        outside of a region, where the layout says."""
        layer_indices = [0, 1, 2]

        full = _make_allocator(FullAttentionCacheAllocator, 8, 2, page_size=4, layer_indices=layer_indices)
        _setup_cache_pool([full], num_sectors=4)
        kind, tokens_per_page, sentinel_index = full.get_compile_region_layout()
        self.assertEqual((kind, tokens_per_page, sentinel_index), ("kv", 4, None))
        token_view = full.get_compile_region_view(use_block_table=False)
        page_view = full.get_compile_region_view(use_block_table=True)
        for position, layer_idx in enumerate(layer_indices):
            first_token = 2 * position * tokens_per_page
            region_views = (
                token_view[first_token:],
                token_view[first_token + tokens_per_page :],
                page_view[2 * position : -1],
                page_view[2 * position + 1 :],
            )
            views = (*full._kv_token_views[layer_idx], *full.get_cache_for_block_table(layer_idx))
            for region_view, view in zip(region_views, views):
                self.assertEqual(region_view.data_ptr(), view.data_ptr())
                self.assertEqual(region_view.shape, view.shape)

        sliding = _make_allocator(
            SlidingAttentionCacheAllocator, 8, 2, page_size=4, layer_indices=layer_indices, sliding_window=4
        )
        _setup_cache_pool([sliding], num_sectors=4)
        self.assertEqual(sliding.get_compile_region_layout(), ("kv", 4, sliding.sentinel_index))

        latents_meta = [
            (torch.Size([1, 1, 1, 6]), torch.float16, torch.device("cpu")),
            (torch.Size([1, 1, 1, 2]), torch.float16, torch.device("cpu")),
        ]
        mla = MLACacheAllocator(
            index=0,
            config=SimpleNamespace(),  # type: ignore
            cached_tensor_meta=dict.fromkeys(layer_indices, latents_meta),
            cache_dtype=torch.float16,
            page_size=4,
            layer_indices=layer_indices,
            allow_block_sharing=True,
        )
        _setup_cache_pool([mla], num_sectors=4)
        kind, tokens_per_page, kv_lora_rank = mla.get_compile_region_layout()
        self.assertEqual((kind, tokens_per_page, kv_lora_rank), ("latents", 4, 6))
        row_view = mla.get_compile_region_view(use_block_table=False)
        for position, layer_idx in enumerate(layer_indices):
            rows = row_view[position * tokens_per_page :]
            region_views = (rows[:, :kv_lora_rank], rows[:, kv_lora_rank:])
            for region_view, view in zip(region_views, mla._latent_token_views[layer_idx]):
                self.assertEqual(region_view.data_ptr(), view.data_ptr())
                self.assertEqual(region_view.shape, view.shape)

        linear = _make_linear_allocator(layer_indices)
        _setup_cache_pool([linear], num_sectors=4)
        kind, bytes_per_page, conv_bytes, conv_dtype, conv_shape, recurrent_dtype, recurrent_shape = (
            linear.get_compile_region_layout()
        )
        self.assertEqual(kind, "states")
        byte_view = linear.get_compile_region_view(use_block_table=False)
        for position, layer_idx in enumerate(layer_indices):
            layer_bytes = byte_view[:, position * bytes_per_page : (position + 1) * bytes_per_page]
            conv_state = layer_bytes[:, :conv_bytes].view(conv_dtype).unflatten(-1, conv_shape)
            recurrent_state = layer_bytes[:, conv_bytes:].view(recurrent_dtype).unflatten(-1, recurrent_shape)
            for region_view, view in (
                (conv_state, linear._conv_state_views),
                (recurrent_state, linear._recurrent_state_views),
            ):
                self.assertEqual(region_view.data_ptr(), view[layer_idx].data_ptr())
                self.assertEqual(region_view.shape, view[layer_idx].shape)

    @parameterized.expand(
        [(FullAttentionCacheAllocator, 0), (FullAttentionCacheAllocator, 5), (SlidingAttentionCacheAllocator, 5)]
    )
    def test_cache_handle_update(self, allocator_class: type[FullAttentionCacheAllocator], num_read: int) -> None:
        """The update of the cache handle, which replaces the cache in a region, writes the same cache and returns
        the same states as the update of the cache allocator."""
        torch.manual_seed(0)
        layer_indices, num_new = [0, 1, 2], 3
        outputs, caches = [], []
        for use_handle in (False, True):
            allocator = _make_allocator(
                allocator_class, 8, 2, page_size=4, layer_indices=layer_indices, sliding_window=4
            )
            _setup_cache_pool([allocator], num_sectors=4)
            generator = torch.Generator().manual_seed(0)
            allocator.cache_tensor.copy_(torch.randn(allocator.cache_tensor.shape, generator=generator))
            key_states, value_states = torch.randn(2, 1, 2, num_new, 8, generator=generator).half().unbind(0)
            write_index = torch.tensor([9, 10, 11])
            read_index = torch.tensor([4, 5, 9, 10, 11][:num_read])
            if num_read and allocator_class is SlidingAttentionCacheAllocator:
                # Sliding attention reads the old tokens, and marks the slots of the new ones
                read_index = torch.tensor([4, 5] + [allocator.sentinel_index] * num_new)
            for position, layer_idx in enumerate(layer_indices):
                if use_handle:
                    kwargs = {
                        "cb_cache_view": allocator.get_compile_region_view(use_block_table=False),
                        "cb_layer_position": torch.tensor(position),
                        "cb_cache_layout": allocator.get_compile_region_layout(),
                        "read_index": read_index,
                        "write_index": write_index,
                    }
                    out = compile_regions._CacheHandle().update(key_states, value_states, layer_idx, kwargs)
                else:
                    states = (x.squeeze(0).transpose(0, 1) for x in (key_states, value_states))
                    out = allocator.update(*states, layer_idx, read_index, write_index)
                    out = tuple(x.transpose(0, 1).unsqueeze(0) for x in out)
                outputs.append(out)
            caches.append(allocator.cache_tensor.clone())

        torch.testing.assert_close(caches[1], caches[0], rtol=0, atol=0)
        num_calls = len(layer_indices)
        for (keys, values), (expected_keys, expected_values) in zip(outputs[num_calls:], outputs[:num_calls]):
            torch.testing.assert_close(keys, expected_keys, rtol=0, atol=0)
            torch.testing.assert_close(values, expected_values, rtol=0, atol=0)


class ContinuousBatchingPauseTest(unittest.TestCase):
    """Tests for the pause API in states a real single-rank generation loop cannot reach. The generation loop is
    replaced by a plain thread driving `BackgroundThreadStatus` directly, so no model or accelerator is needed. Pausing
    a real generation loop is tested in `ContinuousBatchingWithAcceleratorTest`."""

    @staticmethod
    def _get_minimal_manager(status: BackgroundThreadStatus, thread: threading.Thread | None):
        """Builds a bare manager with just enough states for `pause` and `stop` to work."""
        manager = ContinuousBatchingManager.__new__(ContinuousBatchingManager)
        manager._wake_up_loop = threading.Event()
        manager.background_thread_status = status
        manager._generation_thread = thread
        manager.distributed_helper = SimpleNamespace(cpu_comm_group=None, global_rank=0)
        # Attributes torn down by `stop`
        manager.batch_processor = None
        manager._original_attn_impl = None
        return manager

    def test_pause_on_a_peer_initiated_pause(self) -> None:
        """Under TP the pause request is MAX-reduced across ranks, so a loop can be paused before a local thread asked
        for it. A thread arriving on an already paused loop must enter the pause directly."""
        status = BackgroundThreadStatus()
        resumed = threading.Event()

        def generation_loop() -> None:
            """Simulates a loop that was paused by a thread on another rank."""
            try:
                self.assertFalse(status.is_pause_requested())  # should be false because this rank did not pause
                status.pause_and_wait()  # enters the pause on behalf of the other rank
                resumed.set()  # signals that the pause ended
            finally:
                status.mark_as_stopped()

        # Setup the loop thread and the manager
        loop_thread = threading.Thread(target=generation_loop)
        loop_thread.start()
        manager = self._get_minimal_manager(status, loop_thread)

        # Enter an already paused loop and check that the loop did not resume yet
        entered = []
        with manager.pause():
            entered.append(True)
            self.assertFalse(resumed.is_set(), "the loop resumed while the pause was held")
        loop_thread.join(timeout=3)  # should leave enough for the loop to resume

        self.assertEqual(entered, [True], "the thread did not enter the already paused loop")
        self.assertTrue(resumed.is_set(), "the loop did not resume after the pause was released")

    def test_pause_request_is_dropped_when_the_wait_is_interrupted(self) -> None:
        """If an exception (e.g. KeyboardInterrupt) is raised while waiting for the loop to pause, the pause request
        must be dropped. Otherwise `is_pause_requested` stays true and the loop pauses forever with nobody to release
        it. The exception is injected through the wait predicate, so it is raised inside `wait_for` with the lock held,
        like a real interrupt would be."""
        status = BackgroundThreadStatus()
        loop_resumed = threading.Event()

        def generation_loop() -> None:
            try:
                status.pause_and_wait()
                loop_resumed.set()
            finally:
                status.mark_as_stopped()

        loop_thread = threading.Thread(target=generation_loop)
        loop_thread.start()
        manager = self._get_minimal_manager(status, loop_thread)
        # Wait for the loop to pause, so that the interrupted request is the only one keeping it paused
        deadline = time.monotonic() + 3
        while not status.is_pause_requested() and time.monotonic() < deadline:
            time.sleep(0.01)

        def interrupted_predicate() -> bool:
            raise KeyboardInterrupt("interrupted while waiting for the pause")

        # Replace the pause predicate with a function that raises an exception, so that it is raised while waiting
        status._pause_predicate = interrupted_predicate
        with self.assertRaises(KeyboardInterrupt):
            with manager.pause():
                pass

        self.assertFalse(status.is_pause_requested(), "the interrupted pause request was not withdrawn")
        self.assertFalse(status.is_pause_requested(local=True), "the local pause counter was not decremented")
        loop_thread.join(timeout=3)
        self.assertTrue(loop_resumed.is_set(), "the loop stayed paused after the interrupted request")

    def test_stop_from_inside_a_pause_raises(self) -> None:
        """`stop` waits for the generation loop to exit, and the loop cannot exit while a pause is held. So a thread
        calling `stop` from inside its own pause would wait forever: it must raise instead, whatever `block` and
        `timeout` are."""
        status = BackgroundThreadStatus()
        loop_thread = threading.Thread(target=status.pause_and_wait)
        loop_thread.start()
        manager = self._get_minimal_manager(status, loop_thread)

        try:
            with manager.pause():
                for kwargs in [{}, {"block": False}, {"block": True, "timeout": 5.0}]:
                    with self.assertRaises(RuntimeError) as context:
                        manager.stop(**kwargs)
                    self.assertIn("from inside a pause", str(context.exception), f"wrong error for {kwargs}")
        finally:
            loop_thread.join(timeout=10)
        self.assertFalse(loop_thread.is_alive())

    def test_stop_from_another_thread_while_paused(self) -> None:
        """A thread that does not hold a pause can call `stop` while another thread does: the stop waits for the pause
        to be released and the loop to exit. Only a blocking stop is tested, since a non-blocking stop tears down the
        manager while the loop is still running, which is a pre-existing issue of `stop` unrelated to pausing."""
        status = BackgroundThreadStatus()
        loop_thread = threading.Thread(target=status.pause_and_wait)
        loop_thread.start()
        manager = self._get_minimal_manager(status, loop_thread)

        holding = threading.Event()
        release = threading.Event()

        def holder() -> None:
            with manager.pause():
                holding.set()
                release.wait(timeout=10)

        holder_thread = threading.Thread(target=holder)
        holder_thread.start()
        try:
            self.assertTrue(holding.wait(timeout=10), "the holder did not get its pause")
            # A blocking stop should wait for the holder to release the pause
            stopped = threading.Event()
            stopper = threading.Thread(target=lambda: (manager.stop(), stopped.set()))
            stopper.start()
            self.assertFalse(stopped.wait(timeout=0.5), "stop returned while the pause was still held")
            release.set()
            stopper.join(timeout=10)
            self.assertTrue(stopped.is_set(), "stop did not complete after the pause was released")
        finally:
            release.set()
            holder_thread.join(timeout=10)
            loop_thread.join(timeout=10)
        self.assertFalse(loop_thread.is_alive())

    @staticmethod
    def _pause_in_thread(manager, timeout: float = 10) -> tuple[bool, Exception | None]:
        """Enters and exits `pause` in a separate thread, so a hang shows up as a timeout instead of blocking the test
        suite. Returns whether the thread finished and the exception it raised, if any."""
        raised: list[Exception] = []

        def enter_and_leave() -> None:
            try:
                with manager.pause():
                    pass
            except Exception as e:
                raised.append(e)

        thread = threading.Thread(target=enter_and_leave)
        thread.start()
        thread.join(timeout=timeout)
        finished = not thread.is_alive()
        return finished, (raised[0] if raised else None)

    def test_pause_raises_when_the_loop_cannot_pause(self) -> None:
        """When the loop will never pause, `pause` must raise instead of blocking. This covers a loop that died on a
        fatal error, a loop that hard-stopped right after seeing the request, a manager that was never started and a
        manager that was already stopped."""
        # 1. The loop dies with a fatal error while a pause is pending: the error is chained as `__cause__`
        fatal_error = RuntimeError("boom in the forward pass")
        status = BackgroundThreadStatus()
        keep_unwinding = threading.Event()

        def dying_loop() -> None:
            try:
                while not status.is_pause_requested():
                    time.sleep(0.001)
                # Same order as `_handle_critical_error`: request the hard stop, then record the error
                status.request_stop(BackgroundThreadStatus.HARD_STOP, 0)
                status.record_fatal_error(fatal_error)
                keep_unwinding.wait(timeout=10)  # keep the thread alive while `pause` gives up
            finally:
                status.mark_as_stopped()

        loop_thread = threading.Thread(target=dying_loop)
        loop_thread.start()
        manager = self._get_minimal_manager(status, loop_thread)
        finished, error = self._pause_in_thread(manager)
        self.assertTrue(finished, "pause blocked after the generation loop died")
        self.assertIsInstance(error, RuntimeError)
        self.assertIs(error.__cause__, fatal_error)
        # The manager should be stopped rather than left half-dead
        self.assertEqual(status.local_status, BackgroundThreadStatus.HARD_STOP)
        keep_unwinding.set()
        loop_thread.join(timeout=10)

        # 2. The loop hard-stops with a pause pending. `_update_tp_group_state` returns on HARD_STOP before reaching the
        # pause window, so the loop sees the request but never pauses. There is no fatal error, but `pause` must still
        # return.
        status = BackgroundThreadStatus()

        def hard_stopping_loop() -> None:
            try:
                while not status.is_pause_requested():
                    time.sleep(0.001)
            finally:
                status.mark_as_stopped()

        loop_thread = threading.Thread(target=hard_stopping_loop)
        loop_thread.start()
        manager = self._get_minimal_manager(status, loop_thread)
        finished, error = self._pause_in_thread(manager)
        loop_thread.join(timeout=10)
        self.assertTrue(finished, "pause blocked after the generation loop hard-stopped")
        self.assertIsInstance(error, RuntimeError)
        self.assertGreaterEqual(status.local_status, BackgroundThreadStatus.HARD_STOP)

        # 3. A manager that was never started
        manager = self._get_minimal_manager(BackgroundThreadStatus(), None)
        finished, error = self._pause_in_thread(manager)
        self.assertTrue(finished, "pause blocked on a manager that was never started")
        self.assertIsInstance(error, RuntimeError)

        # 4. A manager whose generation thread has already exited
        status = BackgroundThreadStatus()
        loop_thread = threading.Thread(target=status.mark_as_stopped)
        loop_thread.start()
        loop_thread.join(timeout=10)
        manager = self._get_minimal_manager(status, loop_thread)
        finished, error = self._pause_in_thread(manager)
        self.assertTrue(finished, "pause blocked on an already stopped manager")
        self.assertIsInstance(error, RuntimeError)


@require_torch_accelerator
class ContinuousBatchingWithAcceleratorTest(unittest.TestCase):
    # -----------------------------------------------Parity tests----------------------------------------------- #
    #         Ensure continuous batching and non-continuous batching generation produce the same outputs         #
    # ---------------------------------------------------------------------------------------------------------- #
    @require_deterministic_for_xpu
    @with_flush_memory
    def _test_continuous_batching_parity(
        self,
        model_id: str,
        continuous_batching_config: ContinuousBatchingConfig,
        attn_implementation: str,
        max_new_tokens: int = 20,
        num_repeat_prompts: int = 1,
        upcast_lm_head: bool = False,
    ) -> None:
        """Tests the parity between continuous batching and non-continuous batching generation."""

        # Skip the test if Flash Attention 2 or 3 is required but not available.
        flexible_flash_skip(self, attn_implementation)
        # Skip the test if cuda graph is on but the device does not support graph capture
        device_type = torch_device.type if isinstance(torch_device, torch.device) else torch_device
        if any(continuous_batching_config.cuda_graph_booleans) and device_type not in DEVICE_TYPE_TO_GRAPH_NAME:
            supported = list(DEVICE_TYPE_TO_GRAPH_NAME.keys())
            self.skipTest(f"CUDA graph is only supported on {supported}, but {device_type = }. Skipping test.")

        # If the config turns on compile, change the generation config to use the default mode instead of
        # max-autotune-no-cudagraphs which can change the kernels between generate_batch and generate
        if continuous_batching_config.default_compile_level > 0:
            # Paged attention is wrapped in @torch.compiler.disable so fullgraph is not possible
            compile_config = CompileConfig(mode="default", fullgraph=False, dynamic=True)
            continuous_batching_config.varlen_compile_config = compile_config

        # Eager and SDPA implementations get a precision boost to account for the fact that an attention mask is used in
        # continuous batching but not in generate
        is_fa = is_flash_attention_requested(requested_attention_implementation=attn_implementation)
        dtype = "auto" if is_fa else torch.float32
        # Disable auto-switch to flash: if requested by the test, we keep SDPA or eager
        continuous_batching_config.auto_switch_to_flash = False
        # Use a small fixed cache, unless the test sizes it itself
        if continuous_batching_config.num_blocks is None:
            continuous_batching_config.num_blocks = _TEST_NUM_BLOCKS

        # Prepare inputs
        paged_attn_implem = "paged|eager" if attn_implementation == "eager" else attn_implementation
        tokenizer, model = get_tokenizer_and_model(model_id, paged_attn_implem, torch_device, dtype, upcast_lm_head)
        if (
            attn_implementation == "flash_attention_2"
            and torch_device == "cpu"
            and getattr(model.config, "sliding_window", None) is not None
            and model.config.sliding_window > 0
        ):
            self.skipTest("Flash Attention 2 with sliding window attention is not supported on CPU. Skipping test.")

        user_messages = _DEFAULT_USER_MESSAGES * num_repeat_prompts
        input_ids = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=True)

        model.generation_config.max_new_tokens = max_new_tokens
        model.generation_config.do_sample = False

        # Generation with continuous batching
        continuous_batching_outputs = model.generate_batch(
            inputs=input_ids,
            generation_config=model.generation_config,
            continuous_batching_config=continuous_batching_config,
        )

        # Prepare non-continuous batching inputs and model
        inputs = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=False)
        num_input_tokens = inputs.input_ids.shape[1]

        # Flush compile cache if CB used compile
        if continuous_batching_config.default_compile_level > 0:
            flush_memory(flush_compile=True)

        # Generation without continuous batching (reload model to avoid any state contamination)
        _, model = get_tokenizer_and_model(model_id, attn_implementation, torch_device, dtype, upcast_lm_head)
        model.generation_config.max_new_tokens = max_new_tokens
        model.generation_config.do_sample = False

        model.generation_config.compile_config = continuous_batching_config.varlen_compile_config
        # Create a static cache if compile_config is set, because regular generate requires a compileable cache
        cache = None
        if model.generation_config.compile_config is not None:
            max_cache_len = num_input_tokens + max_new_tokens
            cache = StaticCache(config=model.config, max_cache_len=max_cache_len)

        generate_outputs = model.generate(
            **inputs.to(torch_device), generation_config=model.generation_config, cache=cache
        )

        for i, user_message in enumerate(user_messages):
            # Find the corresponding request in the continuous batching outputs
            input_tokens = inputs.input_ids[i][inputs.attention_mask[i] == 1].tolist()
            key_to_pop = None
            for key, state in continuous_batching_outputs.items():
                if state.prompt_ids == input_tokens:
                    key_to_pop = key
                    break
            if key_to_pop is None:
                self.fail(f"Request {i} not found in continuous batching outputs")
            continuous_batching_output = continuous_batching_outputs.pop(key_to_pop).generated_tokens

            generate_output = generate_outputs[i][num_input_tokens:].tolist()
            while generate_output[-1] == model.generation_config.pad_token_id:
                generate_output.pop()

            if continuous_batching_output != generate_output:
                decoded_continuous_batching_output = tokenizer.decode(continuous_batching_output)
                decoded_generate_output = tokenizer.decode(generate_output)
                msg = f"Test failed for {model_id = } {continuous_batching_config = }, {attn_implementation = }\n"
                msg += f"User message              : {repr(user_message)}\n"
                msg += f"Continuous batching output: {repr(decoded_continuous_batching_output)}\n"
                msg += f"Generate output           : {repr(decoded_generate_output)}"
                self.fail(msg)

    @parameterized.expand(
        list(
            itertools.product(
                [False, True],
                ["eager", "sdpa", "flash_attention_2"],
                [False, True],
            )
        )
    )
    @slow
    def test_continuous_batching_config_combinations_no_compile(
        self,
        allow_block_sharing: bool,
        attn_implementation: str,
        use_cuda_graph: bool,
    ) -> None:
        # Compiling adds a lot of overhead, so it's better not to include here (2*3*2=12 tests because of cross product)
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        continuous_batching_config = ContinuousBatchingConfig(
            allow_block_sharing=allow_block_sharing,
            use_cuda_graph=use_cuda_graph,
            default_compile_level=0,
            max_batch_tokens=_TEST_MAX_BATCH_TOKENS,
        )
        self._test_continuous_batching_parity(
            model_id=model_id,
            continuous_batching_config=continuous_batching_config,
            attn_implementation=attn_implementation,
        )

    @parameterized.expand([("eager", False), ("sdpa", False), ("sdpa", True), ("flash_attention_2", True)])
    @slow
    def test_continuous_batching_config_combinations_with_compile(
        self,
        attn_implementation: str,
        use_cuda_graph: bool,
    ) -> None:
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=use_cuda_graph,
            default_compile_level=1,
            max_batch_tokens=_TEST_MAX_BATCH_TOKENS,
        )
        # Flash runs in bf16, where compile and padding can flip near-tied greedy picks: upcast the lm_head
        self._test_continuous_batching_parity(
            model_id=model_id,
            continuous_batching_config=continuous_batching_config,
            attn_implementation=attn_implementation,
            upcast_lm_head=is_flash_attention_requested(requested_attention_implementation=attn_implementation),
        )

    @parameterized.expand(
        [
            (False, False),  # _supports_flash_attn=False: stays on sdpa
            (False, True),  # same, even with auto switch on: stay on SDPA
            (True, False),  # flash-capable model on a non-flash impl, but auto switch off: stay on SDPA
            (True, True),  # flash-capable model on a non-flash impl, with auto switch on: switch to flash
            (True, True, torch.float32),  # same, but flash does not support float32: stay on SDPA
        ]
    )
    @slow
    def test_switch_to_cb_friendly_attn(
        self, supports_flash_attn: bool, auto_switch_to_flash: bool, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        """Continuous batching switches to a paged (ideally flash) attention and restores the original on stop."""

        flash_available = is_flash_attn_2_available(kernels_fallback_ok=True)
        flash_available |= is_flash_attn_3_available(kernels_fallback_ok=True)
        if not flash_available:
            self.skipTest("Flash attention is unavailable, cannot test the auto-switch to flash.")

        # Retrieve the model
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        _, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, dtype)

        model._supports_flash_attn = supports_flash_attn
        original_attn_impl = model.config._attn_implementation
        # Creating the manager switches the model to a CB-friendly attention implementation
        cb_config = ContinuousBatchingConfig(
            num_blocks=8, block_size=32, use_cuda_graph=False, auto_switch_to_flash=auto_switch_to_flash
        )
        manager = model.init_continuous_batching(continuous_batching_config=cb_config)
        final_attn_impl = model.config._attn_implementation

        if supports_flash_attn and auto_switch_to_flash and dtype != torch.float32:
            self.assertTrue(is_flash_attention_requested(requested_attention_implementation=final_attn_impl))
        else:
            self.assertEqual(final_attn_impl, "sdpa")

        # Stopping the manager restores the original attention implementation
        manager.start()
        manager.stop(block=True)
        self.assertEqual(model.config._attn_implementation, original_attn_impl)

    # FIXME: Qwen2.5-0.5B-Instruct is not here because it's  broken (it uses a repetition penalty logits processor)
    # TODO: replace gemma2 with a tiny version of GPT-OSS? That way we can test sliding window AND attention sink
    @parameterized.expand(
        list(
            itertools.product(
                ["google/gemma-2-2b-it"],
                [False, True],
                [False, True],
            )
        )
    )
    @slow
    def test_continuous_batching_diverse_models(self, model_id: str, use_cuda_graph: bool, use_compile: bool) -> None:
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=use_cuda_graph, default_compile_level=1 if use_compile else 0
        )
        self._test_continuous_batching_parity(
            model_id=model_id,
            continuous_batching_config=continuous_batching_config,
            attn_implementation="flash_attention_2",
        )

    @slow
    def test_hybrid_sliding_window_crossing_parity(self) -> None:
        """Tests that a hybrid full+sliding model matches generate() token-for-token on prompts that cross the
        sliding window, both during decode (prompt just under the window) and during prefill (prompt over the
        window). This exercises the rolling-buffer read and write indices past the window boundary."""
        model_id = "google/gemma-3-1b-it"
        max_new_tokens = 30
        # Use float32 so any mismatch is a real indexing bug and not a numerical tie-flip
        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, dtype=torch.float32)
        sliding_window = model.config.sliding_window

        # Build prompts around the sliding window size
        base_text = "The mitochondria is the powerhouse of the cell. " * 200
        long_ids = tokenizer(base_text).input_ids
        prompts = [
            tokenizer("The capital of France is").input_ids,
            long_ids[: sliding_window - 10],  # crosses the window during decode
            long_ids[: sliding_window + 100],  # crosses the window during prefill
        ]

        # Reference: plain generate, one prompt at a time to avoid any padding effect
        references = []
        for ids in prompts:
            with torch.no_grad():
                out = model.generate(
                    torch.tensor([ids], device=torch_device),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            references.append(out[0, len(ids) :].tolist())

        # Continuous batching, all prompts at once
        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, dtype=torch.float32)
        gen_config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=None)
        cb_config = ContinuousBatchingConfig(
            use_cuda_graph=False, use_async_batching=False, auto_switch_to_flash=False
        )
        results = model.generate_batch(
            inputs=prompts,
            generation_config=gen_config,
            continuous_batching_config=cb_config,
            progress_bar=False,
        )
        ordered_keys = sorted(results.keys(), key=lambda x: int(x.split("_")[1]))
        for i, (key, reference) in enumerate(zip(ordered_keys, references)):
            self.assertEqual(
                results[key].generated_tokens,
                reference,
                f"CB output diverges from generate() for prompt {i} (length {len(prompts[i])}, {sliding_window = })",
            )

    @parameterized.expand([(False, False), (False, True), (True, True)])
    @slow
    def test_continuous_batching_linear_attention_parity(self, use_cuda_graph: bool, use_async_batching: bool) -> None:
        """Checks that continuous batching matches `generate` on a hybrid model with linear attention layers, which
        keep their conv and recurrent states in the paged cache. With CUDA graphs requested, only decode batches use
        them."""
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=use_cuda_graph, use_async_batching=use_async_batching
        )
        self._test_continuous_batching_parity(
            model_id="hf-tiny-v2/tiny-random-Qwen3_5ForCausalLM",
            continuous_batching_config=continuous_batching_config,
            attn_implementation="sdpa",
        )

    @parameterized.expand([(True, False), (False, True)])
    @require_flash_attn_3
    @slow
    def test_continuous_batching_tuple_cuda_graph(self, varlen_cg: bool, decode_cg: bool) -> None:
        """Tests that use_cuda_graph can be a tuple to independently control varlen and decode batches."""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=(varlen_cg, decode_cg),
            use_async_batching=False,
        )
        self._test_continuous_batching_parity(
            model_id=model_id,
            continuous_batching_config=continuous_batching_config,
            attn_implementation="flash_attention_3",
        )

    def test_continuous_batching_fast(self) -> None:
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=False,
            allow_block_sharing=False,
            use_async_batching=False,
            default_compile_level=0,
        )
        self._test_continuous_batching_parity(
            model_id=model_id,
            continuous_batching_config=continuous_batching_config,
            attn_implementation="sdpa",
        )

    @parameterized.expand([(False,), (True,)])
    @with_flush_memory
    def test_memory_footprint_respects_max_memory_percent(self, use_cuda_graph: bool) -> None:
        """Runs a short batched generation with an auto-inferred cache size and checks that the real peak memory the
        cache, IOs and activations add on top of the model stays within the configured max_memory_percent of the free
        device memory (within a tolerance, to account for allocator rounding and the spare cache blocks). With CUDA
        graphs, this includes the block reserved for the graph pool."""
        if not (torch.cuda.is_available() or is_torch_xpu_available()):
            self.skipTest("Peak memory tracking requires CUDA or XPU")
        accelerator = torch.cuda if torch.cuda.is_available() else torch.xpu

        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        max_memory_percent = 0.5
        tolerance = 0.05

        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, torch.float16)
        input_ids = get_generation_inputs(_DEFAULT_USER_MESSAGES, tokenizer, for_continuous_batching=True)
        model.generation_config.max_new_tokens = 20
        model.generation_config.do_sample = False
        cb_config = ContinuousBatchingConfig(
            max_memory_percent=max_memory_percent,
            use_cuda_graph=use_cuda_graph,
            use_async_batching=False,
            auto_switch_to_flash=False,
        )

        # Budget = max_memory_percent of the free device memory, computed exactly as the memory handler does
        _, total, reserved, allocated = get_device_and_memory_breakdown()
        budget = max_memory_percent * (total - max(allocated, reserved))

        # Everything continuous batching allocates (cache + IOs + activations) lives on top of the already-loaded model
        accelerator.reset_peak_memory_stats()
        model_footprint = accelerator.memory_allocated()
        model.generate_batch(
            inputs=input_ids,
            generation_config=model.generation_config,
            continuous_batching_config=cb_config,
        )
        cb_footprint = accelerator.max_memory_allocated() - model_footprint

        self.assertLessEqual(
            cb_footprint,
            budget * (1 + tolerance),
            f"Continuous batching peak footprint {cb_footprint / 1024**2:.0f} MB exceeds the {max_memory_percent:.0%} "
            f"budget of {budget / 1024**2:.0f} MB (+{tolerance:.0%} tolerance)",
        )

    @slow
    def test_continuous_batching_long_generate(self) -> None:
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=True, allow_block_sharing=True, use_async_batching=False, default_compile_level=1
        )
        self._test_continuous_batching_parity(
            model_id=model_id,
            continuous_batching_config=continuous_batching_config,
            attn_implementation="sdpa",
            max_new_tokens=80,
        )

    @require_torch_multi_accelerator
    @with_flush_memory
    def test_cuda_graph_capture_on_non_default_device(self) -> None:
        """The background generation thread does not inherit the main thread's current accelerator device: it's a thread-local
        variable. A freshly spawned thread starts on device 0. A model living on any other device therefore used to bind
        its graph memory pool to device 0 while capturing on the model's device, which tripped an allocator assert
        (`use_count > 0`) on the first in-thread capture. Regression test for #48312.

        The graphs must be captured by the background thread, so this test must not call `warmup()` before `start()`:
        warming up captures on the main thread instead, which is a documented workaround for the bug.
        """
        if get_accelerator_graph_name() is None:
            self.skipTest("Graph capture is not supported on this accelerator. Skipping test.")

        # The whole point of the test is that the model does NOT live on device 0, where the background thread starts
        device = f"{torch_device}:1"
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", device, torch.bfloat16)

        gen_config = GenerationConfig(max_new_tokens=5, do_sample=False, eos_token_id=tokenizer.eos_token_id)
        cb_config = ContinuousBatchingConfig(
            use_cuda_graph=True, use_async_batching=False, max_memory_percent=0.2, auto_switch_to_flash=False
        )

        manager = model.init_continuous_batching(generation_config=gen_config, continuous_batching_config=cb_config)
        manager.start()
        try:
            input_ids = get_generation_inputs(_DEFAULT_USER_MESSAGES, tokenizer, for_continuous_batching=True)
            request_ids = manager.add_requests(input_ids, max_new_tokens=5)
            for _ in request_ids:
                output = manager.get_result(timeout=120)
                self.assertIsNotNone(output, "The background generation thread died before returning a result")
                self.assertIsNone(output.error, f"Request failed during in-thread graph capture: {output.error}")
                self.assertTrue(output.generated_tokens, "Request returned no generated tokens")
            # The cache and the graph memory pool must have been created on the model's device, not on device 0
            self.assertEqual(manager.batch_processor.cache.device, torch.device(device))
        finally:
            manager.stop(block=True, timeout=60)

    @parameterized.expand([(False, False), (False, True), (True, False), (True, True)])
    @slow
    @require_deterministic_for_xpu
    def test_continuous_batching_log_probs(self, use_cuda_graph: bool, use_async_batching: bool) -> None:
        """Test that log probabilities match between continuous batching and regular generate."""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

        # Retrieve tokenizer, model and eos_token_id (required otherwise logits will be misaligned)
        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, torch.float32)
        eos_token_id = model.config.eos_token_id  # type: ignore[attr-defined]

        # Run CB generation
        user_messages = ["What is 2+2?", "Hello world"]
        input_ids = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=True)
        gen_config = GenerationConfig(max_new_tokens=10, do_sample=False, eos_token_id=eos_token_id)
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=use_cuda_graph,
            use_async_batching=use_async_batching,
            return_logprobs=True,
            auto_switch_to_flash=False,
            num_blocks=_TEST_NUM_BLOCKS,
        )
        cb_outputs = model.generate_batch(
            inputs=input_ids, generation_config=gen_config, continuous_batching_config=continuous_batching_config
        )

        # Load fresh model for regular generate
        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, torch.float32)
        # Run regular generate
        regular_outputs, regular_logprobs = regular_generate(
            model=model,
            tokenizer=tokenizer,
            user_messages=user_messages,
            max_new_tokens=10,
            do_sample=False,
            output_scores=True,
            eos_token_id=eos_token_id,
        )

        # Compare log_probs for each request, matching by prompt_ids
        for i, cb_output in enumerate(cb_outputs.values()):
            # Compare Cb and regular generate outputs
            cb_output_ids = cb_output.generated_tokens
            regular_output_ids = regular_outputs[i]
            self.assertEqual(len(cb_output_ids), len(regular_output_ids))
            self.assertEqual(cb_output_ids, regular_output_ids)

            # Retrieve logprobs from CB and regular generate
            cb_logprobs = cb_output.logprobs
            expected_logprobs = regular_logprobs[i]

            # Because of padding, we need to truncate to the same length
            min_len = min(len(cb_logprobs), len(expected_logprobs))
            cb_logprobs = cb_logprobs[:min_len]
            expected_logprobs = expected_logprobs[:min_len]
            self.assertEqual(len(cb_logprobs), len(expected_logprobs))

            # Compare with tolerance for floating point differences (because of padding, tol is higher for cuda graphs)
            delta = 2e-5 if use_cuda_graph else 1e-5
            for j, (cb_lp, exp_lp) in enumerate(zip(cb_logprobs, expected_logprobs)):
                error_msg = f"logprob mismatch at position {j} for request {i}: CB={cb_lp}, expected={exp_lp}"
                self.assertAlmostEqual(cb_lp, exp_lp, delta=delta, msg=error_msg)

    def test_continuous_batching_few_blocks(self) -> None:
        """This test verifies that generation works with a very small number of blocks, ie. small enough that we need to
        offload a request at some point. To add more complexity, we repeat the same prompt 4 times and enable prefix
        sharing."""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        # 4 blocks of 32 tokens: small enough to force offloading
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=True, allow_block_sharing=True, use_async_batching=False, num_blocks=4, page_size=32
        )

        # Patch offload_requests to verify it's called at least once
        original_offload = OffloadingManager.offload_requests
        with patch.object(
            OffloadingManager, "offload_requests", autospec=True, side_effect=original_offload
        ) as mock_offload:
            self._test_continuous_batching_parity(
                model_id=model_id,
                continuous_batching_config=continuous_batching_config,
                attn_implementation="sdpa",
                max_new_tokens=30,
                num_repeat_prompts=4,
            )
            self.assertTrue(mock_offload.called, "Offload method was not called.")

    # ---------------------------------------Streaming tests--------------------------------------- #
    #           Ensures the requests have the right behavior with and without streaming             #
    # --------------------------------------------------------------------------------------------- #
    def _test_streaming_or_not_request(self, with_streaming: bool, with_non_streaming: bool) -> None:
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        max_new_tokens = 3

        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device)
        cb_config = ContinuousBatchingConfig(auto_switch_to_flash=False)
        manager = model.init_continuous_batching(continuous_batching_config=cb_config)
        manager.logit_processor.clear()
        manager.start()

        user_messages = ["What is the Transformers library known for?"]
        inputs = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=True)[0]

        # Test with non-streaming
        if with_non_streaming:
            request_id = manager.add_request(inputs, max_new_tokens=max_new_tokens, streaming=False)

            # In non-streaming mode, the total number of generated tokens is equal to the max new tokens
            chunk = next(manager.request_id_iter(request_id))
            self.assertEqual(len(chunk.generated_tokens), max_new_tokens)

        # Test with streaming
        if with_streaming:
            request_id = manager.add_request(inputs, max_new_tokens=max_new_tokens, streaming=True)

            # In streaming mode, the total number of generated tokens is incremented by 1 on each iteration
            chunk_1 = next(manager.request_id_iter(request_id))
            self.assertEqual(len(chunk_1.generated_tokens), 1)

            chunk_2 = next(manager.request_id_iter(request_id))
            self.assertEqual(len(chunk_2.generated_tokens), 2)

            chunk_3 = next(manager.request_id_iter(request_id))
            self.assertEqual(len(chunk_3.generated_tokens), 3)

        manager.stop(block=True)

    def test_streaming_request(self) -> None:
        self._test_streaming_or_not_request(with_streaming=True, with_non_streaming=False)

    def test_non_streaming_request(self) -> None:
        self._test_streaming_or_not_request(with_streaming=False, with_non_streaming=True)

    def test_streaming_and_non_streaming_requests_can_alternate(self) -> None:
        self._test_streaming_or_not_request(with_streaming=True, with_non_streaming=True)

    def test_register_result_handler(self) -> None:
        """Test that register_result_handler receives streaming outputs through the OutputRouter."""
        import asyncio

        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        max_new_tokens = 3

        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device)
        cb_config = ContinuousBatchingConfig(auto_switch_to_flash=False)
        manager = model.init_continuous_batching(continuous_batching_config=cb_config)
        manager.logit_processor.clear()
        manager.start()

        user_messages = ["What is the Transformers library known for?"]
        inputs = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=True)[0]

        async def collect_results():
            token_counts = []
            future = asyncio.get_running_loop().create_future()

            def on_result(output):
                token_counts.append(len(output.generated_tokens))
                if output.is_finished():
                    self.assertEqual(output.status, RequestStatus.FINISHED)  # fail if the request failed
                    future.set_result(True)

            request_id = manager.add_request(inputs, max_new_tokens=max_new_tokens, streaming=True)
            manager.register_result_handler(request_id, on_result)

            await asyncio.wait_for(future, timeout=30)
            return token_counts

        token_counts = asyncio.run(collect_results())

        # Streaming via handler: incremental token count, same as request_id_iter
        self.assertEqual(token_counts, [1, 2, 3])
        # Queue should be empty — everything went through the handler
        self.assertTrue(manager.output_router.output_queue.empty())

        manager.stop(block=True)

    # -----------------------------------------Misc. tests----------------------------------------- #
    #                     Various tests that don't fit into the other categories                    #
    # --------------------------------------------------------------------------------------------- #
    def _test_block_sharing(self, model_id: str, expected_attn_types: set[str], input_msg: str) -> None:
        # Use float32 for SDPA to handle precision differences from attention masks (same as parity test)
        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, dtype=torch.float32)
        model._supports_flash_attn = False

        # Configure generation for parity: disable processors not supported by CB (like repetition_penalty)
        model.generation_config.max_new_tokens = 32
        model.generation_config.do_sample = False
        model.generation_config.repetition_penalty = None

        # Get expected output from regular generate for parity check
        expected_output_tokens, _ = regular_generate(model, tokenizer, [input_msg])

        # Prefix sharing only activates when every allocator can share, i.e. on full-attention-only models
        prefix_sharing_expected = expected_attn_types == {"full_attention"}

        # Spy on prefix matching to observe how many prompt tokens get matched
        matched_tokens: list[int] = []
        original_search = PagedAttentionCache.search_prefix_match

        def spy_search(cache_self, request_id, prompt_ids):
            matched = original_search(cache_self, request_id, prompt_ids)
            matched_tokens.append(matched)
            return matched

        cb_context_manager = model.continuous_batching_context_manager(
            generation_config=model.generation_config,
            continuous_batching_config=ContinuousBatchingConfig(page_size=32),
        )
        with (
            patch.object(PagedAttentionCache, "search_prefix_match", autospec=True, side_effect=spy_search),
            cb_context_manager as manager,
        ):
            # The prompt must span 2 blocks (>= 33 tokens so decode completes the 2nd block: the prompt plus 31
            # written decode tokens must reach 64) and its 2nd block must not be complete at prefill (< 64 tokens)
            inputs = get_generation_inputs([input_msg], tokenizer, for_continuous_batching=True)[0]
            self.assertGreaterEqual(len(inputs), 33, f"Input length is {len(inputs)} instead of at least 33")
            self.assertLess(len(inputs), 64, f"Input length is {len(inputs)} instead of less than 64")

            # First request, which populates the cache with 2 complete blocks (1 by prefill, 1 during decode)
            request_id = manager.add_request(inputs, max_new_tokens=32)
            chunk_no_reuse = next(manager.request_id_iter(request_id))

            if manager.batch_processor is None:
                raise RuntimeError("Batch processor is None even after a request was added.")
            cache = manager.batch_processor.cache

            # Assert there is one allocator per expected attention type, and prefix sharing is on when possible
            self.assertEqual(set(cache.cache_allocators.keys()), expected_attn_types)
            self.assertEqual(cache.use_prefix_sharing, prefix_sharing_expected)

            # On a full-attention-only model, the first request leaves 2 hashed blocks; on a hybrid model, prefix
            # sharing is off so no block is ever hashed
            num_hashed_blocks = sum(len(ca.ledger.hash_to_block) for ca in cache.cache_allocators.values())
            expected_hashes = 2 if prefix_sharing_expected else 0
            self.assertEqual(num_hashed_blocks, expected_hashes, f"{num_hashed_blocks = }, {expected_hashes = }")
            self.assertEqual(sum(matched_tokens), 0)

            # Second request, which should match the first complete block of the first request as a prefix
            request_id = manager.add_request(inputs, max_new_tokens=32)
            chunk_with_reuse = next(manager.request_id_iter(request_id))

            # De-duplication: the second request computes identical content, so no new hash is registered
            num_hashed_blocks = sum(len(ca.ledger.hash_to_block) for ca in cache.cache_allocators.values())
            self.assertEqual(num_hashed_blocks, expected_hashes, f"{num_hashed_blocks = }, {expected_hashes = }")

            # The prompt has less than 64 tokens, so only its first block can be matched (32 tokens)
            expected_total_prefix_length = 32 if prefix_sharing_expected else 0
            self.assertEqual(
                sum(matched_tokens),
                expected_total_prefix_length,
                f"Expected {expected_total_prefix_length} matched prefix tokens, got {sum(matched_tokens)}",
            )

        # Check the outputs were the same (block sharing should produce identical results)
        self.assertEqual(chunk_no_reuse.generated_tokens, chunk_with_reuse.generated_tokens)

        # Verify parity with regular generate
        self.assertEqual(chunk_no_reuse.generated_tokens, expected_output_tokens[0])

    # ------------------------------------------------- Pause tests ------------------------------------------------- #

    def _started_manager_with_requests(self, max_new_tokens: int = 200):
        """Returns a started manager with a few requests in flight, along with the model and the number of requests."""
        tokenizer, model = get_tokenizer_and_model("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "sdpa", torch_device)
        input_ids = get_generation_inputs(_DEFAULT_USER_MESSAGES, tokenizer, for_continuous_batching=True)
        cb_config = ContinuousBatchingConfig(
            use_cuda_graph=False, use_async_batching=False, auto_switch_to_flash=False
        )
        manager = model.init_continuous_batching(continuous_batching_config=cb_config)
        manager.logit_processor.clear()
        manager.warmup()  # so that no graph capture happens on the loop thread during the test
        manager.start()
        for ids in input_ids:
            manager.add_request(ids, max_new_tokens=max_new_tokens)
        return model, manager, len(input_ids)

    def _wait_until_generating(self, manager, timeout: float = 60) -> None:
        """Blocks until the generation loop has run at least one step. Requests are admitted to the scheduler after the
        pause window in `_update_tp_group_state`, so a pause taken on the first iteration would pause an empty scheduler
        and the step counter checks would be meaningless."""
        # `current_batch` is only set once the loop thread has started
        deadline = time.monotonic() + timeout
        while getattr(manager, "current_batch", 0) == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertGreater(getattr(manager, "current_batch", 0), 0, "the generation loop never started generating")

    @staticmethod
    def _collect_finished(manager, expected: int, timeout: float = 120):
        """Drains the manager's outputs until `expected` requests have finished or the timeout expires."""
        outputs = {}
        deadline = time.monotonic() + timeout
        while len(outputs) < expected and time.monotonic() < deadline:
            result = manager.get_result(timeout=1.0)
            if result is not None and result.is_finished():
                outputs[result.request_id] = result
        return outputs

    @with_flush_memory
    def test_pause_during_generation(self) -> None:
        """Pauses the manager several times while requests are in flight, like a trainer sharing the model would. The
        generation loop must not run a step while the pause is held, and all requests must still complete."""
        num_pauses = 5
        model, manager, num_requests = self._started_manager_with_requests()
        try:
            self._wait_until_generating(manager)
            for i in range(num_pauses):
                with manager.pause():
                    batches_at_pause = manager.current_batch
                    # The step counter check below only means something if the loop still has work to do
                    self.assertTrue(
                        manager.batch_processor.has_pending_requests(),
                        f"generation finished before pause {i}",
                    )
                    # Stands in for a trainer updating the weights in place
                    with torch.no_grad():
                        for parameter in model.parameters():
                            parameter.add_(0.0)
                    # A generation step takes a few ms, so hold the pause long enough for a loop that ignored it to
                    # run several steps
                    time.sleep(0.3)
                    self.assertEqual(manager.current_batch, batches_at_pause, f"the loop ran during pause {i}")
            outputs = self._collect_finished(manager, num_requests)
        finally:
            manager.stop(block=True)

        self.assertEqual(len(outputs), num_requests, "some requests did not complete")
        for request_id, output in outputs.items():
            self.assertGreater(len(output.generated_tokens), 0, f"{request_id} generated no tokens")

    @with_flush_memory
    def test_pause_with_several_holders(self) -> None:
        """Several threads can hold the pause at once, and the loop must stay paused until the last one releases it.
        The holders are released one at a time and the step counter is checked after each release."""
        num_holders = 3
        model, manager, num_requests = self._started_manager_with_requests()
        # The main thread is the extra party: it runs its checks once every holder is inside its pause
        all_inside = threading.Barrier(num_holders + 1, timeout=60)
        may_leave = [threading.Event() for _ in range(num_holders)]
        has_left = [threading.Event() for _ in range(num_holders)]
        holder_errors = []

        def holder(index: int) -> None:
            try:
                with manager.pause():
                    all_inside.wait()
                    may_leave[index].wait(timeout=60)
                has_left[index].set()
            except Exception as error:  # a holder that fails to enter the pause would break the barrier
                holder_errors.append(error)

        threads = [threading.Thread(target=holder, args=(index,)) for index in range(num_holders)]
        try:
            self._wait_until_generating(manager)
            for thread in threads:
                thread.start()
            all_inside.wait()
            batches_at_pause = manager.current_batch
            # The step counter checks below only mean something if the loop still has work to do
            self.assertTrue(
                manager.batch_processor.has_pending_requests(),
                "generation finished before the holders entered their pause",
            )

            for index in range(num_holders):
                may_leave[index].set()
                self.assertTrue(has_left[index].wait(timeout=30), f"holder {index} did not exit its pause")
                # Give a loop that resumed too early time to run a few steps
                time.sleep(0.3)
                if index < num_holders - 1:
                    self.assertEqual(
                        manager.current_batch,
                        batches_at_pause,
                        f"the loop resumed with {num_holders - index - 1} holders still inside",
                    )

            for thread in threads:
                thread.join(timeout=30)
            outputs = self._collect_finished(manager, num_requests)
        finally:
            for event in may_leave:
                event.set()
            manager.stop(block=True)

        self.assertEqual(holder_errors, [], f"some holders failed to enter the pause: {holder_errors}")
        self.assertGreater(
            manager.current_batch, batches_at_pause, "the loop did not resume after the last holder left"
        )
        self.assertEqual(len(outputs), num_requests, "some requests did not complete")

    @parameterized.expand([("eager", False, False), ("cuda_graphs", True, False), ("async", True, True)])
    @with_flush_memory
    def test_release_memory_during_generation(self, _, use_cuda_graph: bool, use_async_batching: bool) -> None:
        """Frees the KV cache while requests are in flight and overwrites its memory, like a trainer that needs the
        memory for its step would. The memory must really be freed, and every request must finish with the tokens it
        gets without the release, since its cache went to host memory and back."""
        tokenizer, model = get_tokenizer_and_model("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "sdpa", torch_device)
        input_ids = get_generation_inputs(_DEFAULT_USER_MESSAGES, tokenizer, for_continuous_batching=True)
        cb_config = ContinuousBatchingConfig(
            use_cuda_graph=use_cuda_graph,
            use_async_batching=use_async_batching,
            auto_switch_to_flash=False,
            num_blocks=_TEST_NUM_BLOCKS,  # the cache is copied to host memory, keep it small
        )

        def generate(release: bool) -> list[list[int]]:
            manager = model.init_continuous_batching(continuous_batching_config=cb_config)
            manager.logit_processor.clear()
            manager.warmup()
            manager.start()
            request_ids = [manager.add_request(ids, max_new_tokens=100) for ids in input_ids]
            try:
                if release:
                    self._wait_until_generating(manager)
                    cache_tensor = manager.batch_processor.cache.cache_tensor
                    cache_address = cache_tensor.data_ptr()
                    with manager.pause(release_memory=True) as released_bytes:
                        self.assertTrue(manager.batch_processor.scheduler.active_requests, "no request in flight")
                        self.assertEqual(released_bytes, cache_tensor.numel())
                        self.assertEqual(cache_tensor.untyped_storage().nbytes(), 0, "the KV cache was not freed")
                        # Overwrite the freed memory: the requests only finish right if their cache comes back from
                        # host memory
                        filler = torch.full((cache_tensor.numel(),), 255, dtype=torch.uint8, device=torch_device)
                        self.assertEqual(filler.data_ptr(), cache_address, "the freed memory was not reused")
                        del filler  # so the cache can come back at its address
                outputs = self._collect_finished(manager, len(input_ids))
            finally:
                manager.stop(block=True)
            self.assertEqual(len(outputs), len(input_ids), "some requests did not complete")
            return [outputs[request_id].generated_tokens for request_id in request_ids]

        self.assertEqual(generate(release=True), generate(release=False))

    def test_prefix_sharing(self) -> None:
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        input_msg = "What is the Transformers library known for?"
        return self._test_block_sharing(model_id, {"full_attention"}, input_msg)

    def test_reset_prefix_cache_after_weight_update(self) -> None:
        """After a weight update and a prefix cache reset, the same manager generates what a fresh manager generates
        with the new weights, and the blocks cached before the reset are gone."""
        tokenizer, model = get_tokenizer_and_model(
            "Qwen/Qwen2.5-0.5B-Instruct", "sdpa", torch_device, dtype=torch.float32
        )
        model.generation_config.max_new_tokens = 8
        model.generation_config.do_sample = False
        model.generation_config.repetition_penalty = None
        inputs = get_generation_inputs(
            ["What is the Transformers library known for?"], tokenizer, for_continuous_batching=True
        )[0]
        self.assertGreaterEqual(len(inputs), 33, "the prompt must hold a complete block of 32 tokens")

        def generate(manager) -> list[int]:
            request_id = manager.add_request(inputs, max_new_tokens=8)
            return next(manager.request_id_iter(request_id)).generated_tokens

        def block_hashes(manager) -> set[int]:
            return {
                h for ca in manager.batch_processor.cache.cache_allocators.values() for h in ca.ledger.hash_to_block
            }

        cb_config = ContinuousBatchingConfig(page_size=32, auto_switch_to_flash=False, num_blocks=_TEST_NUM_BLOCKS)
        with model.continuous_batching_context_manager(
            generation_config=model.generation_config, continuous_batching_config=cb_config
        ) as manager:
            tokens_before_update = generate(manager)
            hashes_before_update = block_hashes(manager)
            self.assertGreater(len(hashes_before_update), 0)
            with manager.pause(reset_prefix_cache=True):
                with torch.no_grad():
                    model.model.layers[0].self_attn.v_proj.weight.neg_()
            # The reset applied as the pause ended, so the next pause already sees it
            with manager.pause():
                self.assertEqual(manager.batch_processor.cache.hash_root, 1)
            tokens_after_update = generate(manager)
            # The blocks cached before the reset were evicted, and the new request's blocks hash from a new root
            hashes_after_update = block_hashes(manager)
            self.assertGreater(len(hashes_after_update), 0)
            self.assertTrue(hashes_after_update.isdisjoint(hashes_before_update))
        self.assertNotEqual(tokens_after_update, tokens_before_update)

        with model.continuous_batching_context_manager(
            generation_config=model.generation_config, continuous_batching_config=cb_config
        ) as manager:
            expected_tokens = generate(manager)
        self.assertEqual(tokens_after_update, expected_tokens)

    def test_block_sharing_with_hybrid_model(self) -> None:
        model_id = "google/gemma-3-1b-it"
        input_msg = "I am a software engineer looking to use open source software to build a new AI agent. What is the Transformers library known for?"
        return self._test_block_sharing(model_id, {"full_attention", "sliding_attention"}, input_msg)

    @parameterized.expand([True, False])
    @require_flash_attn  # otherwise the test can fail because attention bias has a very slight impact on SDPA and eager
    def test_num_return_sequences(self, allow_block_sharing: bool) -> None:
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer, model = get_tokenizer_and_model(model_id, "flash_attention_2", torch_device)
        user_messages = _DEFAULT_USER_MESSAGES[:1]
        input_ids = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=True)

        model.generation_config.max_new_tokens = 30
        model.generation_config.do_sample = False

        # Generation with continuous batching
        cb_context_manager = model.continuous_batching_context_manager(
            continuous_batching_config=ContinuousBatchingConfig(allow_block_sharing=allow_block_sharing),
            block=True,
            timeout=5,
        )
        # Main loop
        results = []
        with cb_context_manager as manager:
            manager.num_return_sequences = 2
            manager.add_requests(inputs=input_ids, max_new_tokens=30)
            requests_left = 2
            while requests_left:
                result = manager.get_result(timeout=1)
                if result and result.is_finished():
                    self.assertEqual(result.status, RequestStatus.FINISHED)  # fail if the request failed
                    results.append(result)
                    requests_left -= 1
                else:
                    if not manager.is_running():
                        break

        self.assertEqual(len(results), 2, f"Expected 2 results, but got {len(results) = }")
        self.assertEqual(results[0].generated_tokens, results[1].generated_tokens)

    # ----------------------------------Additional features tests---------------------------------- #
    #               Tests to check additional features of CB do not change its results              #
    # --------------------------------------------------------------------------------------------- #
    @parameterized.expand(
        [
            # SDPA: basic features or full features
            ("sdpa", False, False),
            ("sdpa", True, True),
            # FA2: full coverage
            ("flash_attention_2", False, False),
            ("flash_attention_2", False, True),
            ("flash_attention_2", True, False),
            ("flash_attention_2", True, True),
            # FA3: always turn on CUDA graphs
            ("flash_attention_3", True, False),
            ("flash_attention_3", True, True),
        ]
    )
    @slow
    def test_continuous_batching_async(
        self, attn_implementation: str, use_cuda_graph: bool, use_compile: bool
    ) -> None:
        # Again, we try to not overly use_compile because it adds a lot of overhead
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        # Flash runs in bf16, where compile and padding can flip near-tied greedy picks: upcast the lm_head
        is_fa = is_flash_attention_requested(requested_attention_implementation=attn_implementation)
        self._test_continuous_batching_parity(
            model_id=model_id,
            continuous_batching_config=ContinuousBatchingConfig(
                allow_block_sharing=True,
                use_cuda_graph=use_cuda_graph,
                use_async_batching=True,
                default_compile_level=1 if use_compile else 0,
            ),
            attn_implementation=attn_implementation,
            upcast_lm_head=is_fa and use_compile,
        )

    @parameterized.expand([(False, False), (False, True), (True, False), (True, True)])
    @slow
    @require_flash_attn
    def test_flash_attn_with_kvcache_parity(self, use_cuda_graph: bool, use_async: bool) -> None:
        """Test that flash attention with kvcache (flash_attn_with_kvcache path) produces same outputs as varlen."""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        # Upcast the lm_head: in bf16, near-tied logits round to the same value and padding (CUDA graphs) flips greedy picks
        tokenizer, model = get_tokenizer_and_model(
            model_id, "flash_attention_2", torch_device, torch.bfloat16, upcast_lm_head=True
        )
        user_messages = _DEFAULT_USER_MESSAGES[:]
        input_ids = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=True)

        gen_config = GenerationConfig(do_sample=False, max_new_tokens=20)
        continuous_batching_config = ContinuousBatchingConfig(
            page_size=256,
            num_blocks=64,
            max_batch_tokens=16,
            use_cuda_graph=use_cuda_graph,
            use_async_batching=use_async,
        )

        # Generate without the block table
        continuous_batching_config.max_blocks_per_request = 0
        outputs_varlen = model.generate_batch(
            inputs=input_ids, generation_config=gen_config, continuous_batching_config=continuous_batching_config
        )

        # Generate with flash_attn_with_kvcache path for decode
        continuous_batching_config.max_blocks_per_request = 16
        # Wrap the kvcache function to check the block table path is actually used
        og_kvcache_fn = fa_utils._flash_with_kvcache_fn
        called = [False]

        @functools.wraps(og_kvcache_fn)
        def spy_kvcache_fn(*args, **kwargs):
            called[0] = True
            return og_kvcache_fn(*args, **kwargs)

        fa_utils._flash_with_kvcache_fn = spy_kvcache_fn
        try:
            outputs_kvcache = model.generate_batch(
                inputs=input_ids, generation_config=gen_config, continuous_batching_config=continuous_batching_config
            )
            # Check the global was not swapped back
            self.assertIs(fa_utils._flash_with_kvcache_fn, spy_kvcache_fn)
        finally:
            fa_utils._flash_with_kvcache_fn = og_kvcache_fn

        self.assertTrue(called[0], "The block table (flash_attn_with_kvcache) was not used.")

        self.assertEqual(len(outputs_varlen), len(outputs_kvcache))
        for (_, out_varlen), (_, out_kvcache) in zip(outputs_varlen.items(), outputs_kvcache.items()):
            text_varlen = tokenizer.decode(out_varlen.generated_tokens, skip_special_tokens=True)
            text_kvcache = tokenizer.decode(out_kvcache.generated_tokens, skip_special_tokens=True)
            self.assertEqual(text_varlen, text_kvcache, f"Mismatch:\nvarlen: {text_varlen}\nkvcache: {text_kvcache}")

    @parameterized.expand(list(itertools.product([(False, True), (True, True)], [0, 16])))
    @slow
    @with_flush_memory
    def test_decode_batches_have_their_own_graphs(
        self, use_cuda_graph: tuple[bool, bool], max_blocks_per_request: int
    ) -> None:
        """Varlen and decode batches never share a graph: the longest query of a request is part of the graph key, and it
        is the padded number of query tokens for varlen batches and 1 for decode batches. Decode batches use the decode
        graphs, whether they read the cache through the block table or not. The warmup captures a decode graph for every
        padded number of requests, and the outputs match the ones generated without CUDA graphs."""
        flexible_flash_skip(self, "flash_attention_2")
        device_type = torch_device.type if isinstance(torch_device, torch.device) else torch_device
        if device_type not in DEVICE_TYPE_TO_GRAPH_NAME:
            self.skipTest(f"CUDA graph is only supported on {list(DEVICE_TYPE_TO_GRAPH_NAME)}, but {device_type = }.")

        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        # Upcast the lm_head: in bf16, near-tied logits round to the same value and padding (CUDA graphs) flips greedy picks
        tokenizer, model = get_tokenizer_and_model(
            model_id, "flash_attention_2", torch_device, torch.bfloat16, upcast_lm_head=True
        )
        input_ids = get_generation_inputs(_DEFAULT_USER_MESSAGES, tokenizer, for_continuous_batching=True)
        gen_config = GenerationConfig(do_sample=False, max_new_tokens=20)

        def get_cb_config(use_cuda_graph: bool | tuple[bool, bool]) -> ContinuousBatchingConfig:
            return ContinuousBatchingConfig(
                page_size=256,
                num_blocks=64,
                max_requests_per_batch=4,
                max_blocks_per_request=max_blocks_per_request,
                use_cuda_graph=use_cuda_graph,
                use_async_batching=False,
            )

        # Reference outputs, without CUDA graphs
        reference = model.generate_batch(
            inputs=input_ids, generation_config=gen_config, continuous_batching_config=get_cb_config(False)
        )
        reference = {tuple(output.prompt_ids): output.generated_tokens for output in reference.values()}

        manager = model.init_continuous_batching(
            generation_config=gen_config, continuous_batching_config=get_cb_config(use_cuda_graph)
        )
        manager.warmup()
        uses_block_table = manager.batch_processor.cache.max_block_table_length > 0
        if uses_block_table != (max_blocks_per_request > 0):
            self.skipTest("The block table is not available for flash_attention_2 on this setup.")
        graphs = manager.batch_processor.inputs_and_outputs.graphs._storage

        # The warmup captures a decode graph for every padded number of requests, up to max_requests_per_batch
        decode_keys = [key for key in graphs if key[1] == 1]
        self.assertEqual(sorted(key[0] for key in decode_keys), [1, 2, 4])
        # Decode batches using the block table gather no KV, so their key only has the two query sizes
        self.assertTrue(all((len(key) == 2) == uses_block_table for key in decode_keys), decode_keys)

        # Generate with CUDA graphs and keep the graph keys before the manager is stopped
        manager.start()
        try:
            outputs = {}
            for _ in manager.add_requests(input_ids, max_new_tokens=20):
                output = manager.get_result(timeout=120)
                self.assertIsNotNone(output, "The generation thread died before returning a result")
                self.assertIsNone(output.error, f"Request failed: {output.error}")
                outputs[tuple(output.prompt_ids)] = output.generated_tokens
            keys = list(graphs)
        finally:
            manager.stop(block=True, timeout=60)

        # Other graphs are varlen graphs, whose longest query is the padded number of query tokens. There are some only
        # if varlen batches use CUDA graphs: decode batches never fall back to them, even without the block table.
        varlen_keys = [key for key in keys if key[1] != 1]
        self.assertTrue(all(key[1] == key[0] for key in varlen_keys), varlen_keys)
        self.assertEqual(len(varlen_keys) > 0, use_cuda_graph[0], keys)

        # The outputs match the ones generated without CUDA graphs
        self.assertEqual(outputs.keys(), reference.keys())
        for prompt, generated_tokens in outputs.items():
            text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            reference_text = tokenizer.decode(reference[prompt], skip_special_tokens=True)
            self.assertEqual(text, reference_text, f"Mismatch:\nCUDA graphs: {text}\nreference: {reference_text}")

    @parameterized.expand([(False, False), (False, True), (True, True)])
    @slow
    @require_flash_attn
    def test_upcast_lm_head_safety(self, use_cuda_graph: bool, use_async: bool) -> None:
        """Safety net for `upcast_lm_head`: CB with a fp32 lm_head must still match the outputs of a regular bf16
        generate, with expectations generated by the latter. A few tokens suffice to catch an upcast that badly breaks
        generation."""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer, model = get_tokenizer_and_model(
            model_id, "flash_attention_2", torch_device, torch.bfloat16, upcast_lm_head=True
        )
        input_ids = get_generation_inputs(_DEFAULT_USER_MESSAGES, tokenizer, for_continuous_batching=True)

        gen_config = GenerationConfig(do_sample=False, max_new_tokens=8)
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=use_cuda_graph, use_async_batching=use_async
        )
        outputs = model.generate_batch(
            inputs=input_ids, generation_config=gen_config, continuous_batching_config=continuous_batching_config
        )

        # Generated with a regular generate in bf16, without CB nor upcast lm_head
        expected_texts = Expectations(
            {
                ("cuda", (10, 0)): ["The robe takes 2 bolts", "Janet's ducks lay ", "If Seattle has 20 sheep,"],
                # Default expectation was not tested but needs to be there to avoid crashes. Feel free to change.
                (None, None): ["The robe takes 2 bolts", "Janet's ducks lay ", "If Seattle has 20 sheep,"],
            }
        ).get_expectation()
        self.assertEqual(len(outputs), len(expected_texts))
        for i, expected_text in enumerate(expected_texts):
            text = tokenizer.decode(outputs[f"req_{i}"].generated_tokens, skip_special_tokens=True)
            self.assertEqual(text, expected_text, f"Request {i} mismatch")

    @parameterized.expand([("flash_attention_2",), ("flash_attention_3",)])
    @slow
    def test_block_table_wide_batch_parity(self, attn_implementation: str) -> None:
        """Outputs with the block table must match the ones without it when more requests decode concurrently than
        `max_blocks_per_request` (regression test for the `pad_to_pow2` cap truncating the decode batch)."""
        # Skip the test if Flash Attention 2 or 3 is required but not available.
        flexible_flash_skip(self, attn_implementation)

        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer, model = get_tokenizer_and_model(model_id, attn_implementation, torch_device, torch.bfloat16)
        # 12 requests but only 4 blocks per request: the decode batch is wider than max_blocks_per_request
        input_ids = get_generation_inputs(_DEFAULT_USER_MESSAGES * 4, tokenizer, for_continuous_batching=True)
        gen_config = GenerationConfig(do_sample=False, max_new_tokens=20)
        # CUDA graphs enable input padding, which is where the truncation happened
        cb_config = ContinuousBatchingConfig(page_size=256, num_blocks=64, use_cuda_graph=True)

        cb_config.max_blocks_per_request = 0  # reference, without the block table
        outputs_varlen = model.generate_batch(
            inputs=input_ids, generation_config=gen_config, continuous_batching_config=cb_config
        )
        cb_config.max_blocks_per_request = 4  # block table, narrower than the batch
        outputs_block_table = model.generate_batch(
            inputs=input_ids, generation_config=gen_config, continuous_batching_config=cb_config
        )

        self.assertEqual(len(outputs_varlen), len(outputs_block_table))
        for (_, out_varlen), (_, out_block_table) in zip(outputs_varlen.items(), outputs_block_table.items()):
            text_varlen = tokenizer.decode(out_varlen.generated_tokens, skip_special_tokens=True)
            text_block_table = tokenizer.decode(out_block_table.generated_tokens, skip_special_tokens=True)
            self.assertEqual(
                text_varlen, text_block_table, f"Mismatch:\nvarlen: {text_varlen}\nblock table: {text_block_table}"
            )

    @parameterized.expand([(False, False), (False, True), (True, False), (True, True)])
    @slow
    @require_deterministic_for_xpu
    def test_per_request_logits_processors(self, use_cuda_graph: bool, use_async_batching: bool) -> None:
        """Tests that per-request logits processor kwargs (temperature, top_k, top_p) work correctly in generation."""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        max_new_tokens = 10
        temperatures = [0.5, 1.5]
        top_ks = [10, 50]
        top_ps = [0.9, 0.99]

        # Run in fp32: in bf16, CB and regular generate logprobs differ by ~1e-3, far above the tolerance used below
        tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, torch.float32)
        eos_token_id = model.config.eos_token_id  # type: ignore[attr-defined]

        # Same prompt for both requests
        user_messages = ["Write a random number:"]
        input_ids = get_generation_inputs(user_messages, tokenizer, for_continuous_batching=True)[0]

        # Use the context manager to add requests with different per-request kwargs
        generation_config = GenerationConfig(
            do_sample=True,
            temperature=max(temperatures) + 1,  # enables temperature warping
            top_k=max(top_ks) + 1,
            top_p=min(top_ps) - 0.01,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=use_cuda_graph,
            use_async_batching=use_async_batching,
            per_request_processors=True,
            return_logprobs=True,
            q_padding_lower_bound=16,  # allows for exact comparison between CB and regular generation
            auto_switch_to_flash=False,
            num_blocks=_TEST_NUM_BLOCKS,
        )
        manager = model.init_continuous_batching(
            generation_config=generation_config,
            continuous_batching_config=continuous_batching_config,
        )

        # Trick to have temperature, top-k, top-p ... without randomness: disable sampling after manager creation
        manager.generation_config.do_sample = False

        manager.start()
        try:
            # Request 0: low temperature (more deterministic)
            req0_id = manager.add_request(
                input_ids, max_new_tokens=max_new_tokens, temperature=temperatures[0], top_k=top_ks[0], top_p=top_ps[0]
            )
            # Request 1: high temperature (more random)
            req1_id = manager.add_request(
                input_ids, max_new_tokens=max_new_tokens, temperature=temperatures[1], top_k=top_ks[1], top_p=top_ps[1]
            )
            # Collect results
            results = {}
            while len(results) < 2:
                result = manager.get_result(timeout=1)
                if result is not None and result.is_finished():
                    self.assertEqual(result.status, RequestStatus.FINISHED)  # fail if the request failed
                    results[result.request_id] = result
                elif not manager.is_running():
                    break
        finally:
            manager.stop(block=True)

        # Both requests should complete and have logprobs
        self.assertEqual(len(results), 2, f"Expected 2 results, got {len(results)}")
        self.assertGreater(len(results[req0_id].logprobs), 0)
        self.assertGreater(len(results[req1_id].logprobs), 0)
        # Also ensure the logprobs were not the same
        self.assertNotEqual(results[req0_id].logprobs, results[req1_id].logprobs)

        # Compare each request with regular generation
        # Build logits processor with do_sample=True (so temperature is included), then set do_sample=False for
        # deterministic generation, which is the same trick that CB uses
        delta = 2e-5 if use_cuda_graph else 1e-5
        # XPU deterministic kernels leave a fixed ~2e-5 gap between CB and generate
        if torch_device == "xpu":
            delta = 3e-5
        for i, req_id in enumerate([req0_id, req1_id]):
            tokenizer, model = get_tokenizer_and_model(model_id, "sdpa", torch_device, torch.float32)
            gen_config = GenerationConfig(
                do_sample=True,
                temperature=temperatures[i],
                top_k=top_ks[i],
                top_p=top_ps[i],
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
            )
            logits_processor = model._get_logits_processor(gen_config)
            regular_generated_tokens, regular_logprobs = regular_generate(
                model=model,
                tokenizer=tokenizer,
                user_messages=user_messages,
                logits_processor=logits_processor,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                eos_token_id=eos_token_id,
            )
            self.assertEqual(results[req_id].generated_tokens, regular_generated_tokens[0])
            for j, (cb_lp, exp_lp) in enumerate(zip(results[req_id].logprobs, regular_logprobs[0])):
                error_msg = f"Request {i}: logprob mismatch at position {j}: CB={cb_lp}, expected={exp_lp}"
                self.assertAlmostEqual(cb_lp, exp_lp, delta=delta, msg=error_msg)

    # ---------------------------------- CPU offloading tests ---------------------------------- #

    def test_cpu_offloading_parity(self) -> None:
        """Test that CPU offloading produces the same results as the legacy soft-reset path, and that it is actually
        called at least once. Uses a very small cache (few blocks) to force offloading."""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        # 4 blocks of 32 tokens: small enough to force offloading
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=True,
            allow_block_sharing=True,
            use_async_batching=False,
            num_blocks=4,
            page_size=32,
            cpu_offload_space=1.0,
        )

        original_offload = OffloadingManager._offload_to_cpu
        with patch.object(
            OffloadingManager, "_offload_to_cpu", autospec=True, side_effect=original_offload
        ) as mock_offload:
            self._test_continuous_batching_parity(
                model_id=model_id,
                continuous_batching_config=continuous_batching_config,
                attn_implementation="sdpa",
                max_new_tokens=30,
                num_repeat_prompts=4,
            )
            self.assertTrue(mock_offload.called, "_offload_to_cpu was not called despite few blocks being available.")

    def test_cpu_offloading_parity_async(self) -> None:
        """Same as test_cpu_offloading_parity but with async batching, where offloading can evict requests that are
        in flight in the previous batch, exercising the rollback-on-restore path."""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        # 4 blocks of 32 tokens: small enough to force offloading
        continuous_batching_config = ContinuousBatchingConfig(
            use_cuda_graph=True,
            allow_block_sharing=True,
            use_async_batching=True,
            num_blocks=4,
            page_size=32,
            cpu_offload_space=1.0,
        )

        # Spy on _offload_to_cpu to check it ran and that at least one victim was in flight (rollback path)
        original_offload = OffloadingManager._offload_to_cpu
        in_flight_victim_seen = False

        def spy_offload(manager, victims, victim_block_tables):
            nonlocal in_flight_victim_seen
            in_flight_victim_seen |= any(
                state.position_offset == len(state.initial_tokens) + len(state.generated_tokens) for state in victims
            )
            return original_offload(manager, victims, victim_block_tables)

        with patch.object(OffloadingManager, "_offload_to_cpu", autospec=True, side_effect=spy_offload) as mock:
            self._test_continuous_batching_parity(
                model_id=model_id,
                continuous_batching_config=continuous_batching_config,
                attn_implementation="sdpa",
                max_new_tokens=30,
                num_repeat_prompts=4,
            )
            self.assertTrue(mock.called, "_offload_to_cpu was not called despite few blocks being available.")
            self.assertTrue(in_flight_victim_seen, "No in-flight victim was offloaded: rollback path not exercised.")

    @require_torch_gpu
    def test_async_batching_waits_for_current_stream(self) -> None:
        """Async batching initializes and resets its device inputs on the current stream, then reads them on its own
        streams: a delayed current stream, as on a busy GPU, must not change the outputs."""
        original_reset = ContinuousBatchingIOs._reset_static_tensors

        def delayed_reset(io, *args, **kwargs):
            if io.device.type == "cuda":
                torch.cuda._sleep(int(5e9))
            return original_reset(io, *args, **kwargs)

        with patch.object(ContinuousBatchingIOs, "_reset_static_tensors", autospec=True, side_effect=delayed_reset):
            self._test_continuous_batching_parity(
                model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                continuous_batching_config=ContinuousBatchingConfig(
                    use_cuda_graph=True, use_async_batching=True, num_blocks=16, max_batch_tokens=256
                ),
                attn_implementation="sdpa",
            )


class ContinuousBatchingMemoryTests(unittest.TestCase):
    """Tests the detection of the CPU memory available to the process, with the /proc and /sys files faked."""

    STATUS = "/proc/self/status"
    NUMA_MAPS = "/proc/self/numa_maps"

    @staticmethod
    def fake_files(files: dict[str, str]):
        """Patches `open` in the CB utils so it reads from `files` (path -> content) instead of the filesystem."""

        def _open(path, *args, **kwargs):
            if path not in files:
                raise FileNotFoundError(path)
            return io.StringIO(files[path])

        return patch("transformers.generation.continuous_batching.utils.open", _open, create=True)

    def test_allowed_numa_nodes(self):
        cases = [
            # (Mems_allowed_list, first numa_maps line, expected)
            ("0-1", "00400000 default file=/usr/bin/python3", {0, 1}),  # unrestricted
            ("0", "00400000 bind:0-1 file=/usr/bin/python3", {0}),  # cpuset narrower than policy
            ("0-1", "00400000 bind=static:1 file=/usr/bin/python3", {1}),  # policy flags
            ("0-1", "00400000 prefer:1 file=/usr/bin/python3", {0, 1}),  # not a hard limit
            (None, "00400000 bind:1 file=/usr/bin/python3", {1}),  # no cpuset line
            (None, None, set()),  # not Linux
        ]
        for mems_allowed, first_mapping, expected in cases:
            files = {}
            if mems_allowed is not None:
                files[self.STATUS] = f"Name:\tpython\nMems_allowed_list:\t{mems_allowed}\n"
            if first_mapping is not None:
                files[self.NUMA_MAPS] = first_mapping + "\n"
            with self.subTest(mems_allowed=mems_allowed, first_mapping=first_mapping), self.fake_files(files):
                self.assertEqual(_get_allowed_numa_nodes(), expected)

    def test_numa_nodes_memory(self):
        meminfo = "/sys/devices/system/node/node{}/meminfo"
        files = {
            meminfo.format(0): "Node 0 MemTotal:       1024 kB\nNode 0 MemFree: ...\n",
            meminfo.format(1): "Node 1 MemTotal:       2048 kB\n",
        }
        with self.fake_files(files):
            self.assertEqual(_get_numa_nodes_memory({0, 1}), 3072 * 1024)
            self.assertIsNone(_get_numa_nodes_memory({0, 2}))  # node 2 unreadable


# Worker functions for the TP continuous batching tests, spawned through `run_distributed`.
def _tp_continuous_batching_worker(
    rank: int,
    model_id: str,
    attn_implementation: str,
    max_new_tokens: int,
    do_sample: bool,
    seed: int,
    use_cuda_graph: bool,
    use_async_batching: bool,
) -> None:
    """Loads `model_id` with `DistributedConfig(tp_size=...)`, checks three TP-specific paths in the same process: (a) direct
    broadcasts via `DistributedHelper`, (b) per-rank parity of CB-generated tokens via `dist.all_gather_object`, and
    (c) reproducibility across two CB runs sharing the same seed. Rank 0 owns all the assertions; the other ranks
    only need to participate in the collectives."""
    import torch
    import torch.distributed as dist

    from transformers.distributed import DistributedConfig
    from transformers.generation.continuous_batching.distributed import DistributedHelper

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if not hasattr(tokenizer, "pad_token") and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        attn_implementation=attn_implementation,
        distributed_config=DistributedConfig(tp_size=int(os.environ["WORLD_SIZE"])),
        dtype="auto",
    ).eval()

    # Direct broadcast tests: only rank 0's value should propagate to every TP rank
    helper = DistributedHelper(device_mesh=model._device_mesh, cpu_group_timeout=300, tp_plan=model._tp_plan)

    received_obj = helper.tp_broadcast_object_from_rank_0({"src_rank": rank})
    assert received_obj == {"src_rank": 0}, f"tp_broadcast_object: rank {rank} got {received_obj}"

    sent_tensor = torch.tensor([float(rank)], device=model.device)
    helper.tp_broadcast_from_rank_0(sent_tensor)
    assert sent_tensor.item() == 0.0, f"tp_broadcast_from_rank_0: rank {rank} got {sent_tensor.item()}"

    # CB runs: same seed twice, assert reproducibility AND cross-rank parity
    user_messages = [
        "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?"
    ]
    chats = [[{"role": "user", "content": m}] for m in user_messages]
    tokenized = [tokenizer.apply_chat_template(chat, add_generation_prompt=True) for chat in chats]
    input_ids = [(x if isinstance(x, list) else x["input_ids"]) for x in tokenized]

    cb_config_kwargs = {"use_cuda_graph": use_cuda_graph, "use_async_batching": use_async_batching, "seed": seed}
    gen_config = GenerationConfig(do_sample=do_sample, max_new_tokens=max_new_tokens)
    first_outputs = model.generate_batch(
        inputs=input_ids,
        generation_config=gen_config,
        continuous_batching_config=ContinuousBatchingConfig(**cb_config_kwargs),
    )
    second_outputs = model.generate_batch(
        inputs=input_ids,
        generation_config=gen_config,
        continuous_batching_config=ContinuousBatchingConfig(**cb_config_kwargs),
    )

    # Cross-rank parity: every TP rank must produce the same tokens, otherwise the seed broadcast / TP collectives are
    # diverging silently. Gather the first run's tokens onto all ranks and let rank 0 compare.
    local_tokens = [out.generated_tokens for out in first_outputs.values()]
    gathered_tokens = [None] * helper.tp_size
    dist.all_gather_object(gathered_tokens, local_tokens, group=helper.tp_group)

    if rank != 0:
        return

    assert len(first_outputs) == len(input_ids), f"Expected {len(input_ids)} CB outputs, got {len(first_outputs)}"
    for i, (_, output) in enumerate(first_outputs.items()):
        assert len(output.generated_tokens) > 0, f"Request {i} got no generated tokens"

    for src_rank, src_tokens in enumerate(gathered_tokens):
        if src_tokens != gathered_tokens[0]:
            raise AssertionError(
                f"TP continuous batching diverges across ranks: rank {src_rank} got {src_tokens}, rank 0 got "
                f"{gathered_tokens[0]}"
            )

    second_tokens = [out.generated_tokens for out in second_outputs.values()]
    if local_tokens != second_tokens:
        raise AssertionError(
            f"TP continuous batching is not reproducible across runs with the same seed\n"
            f"First run : {local_tokens}\n"
            f"Second run: {second_tokens}"
        )


def _tp_cancellation_worker(
    rank: int,
    model_id: str,
    attn_implementation: str,
    use_cuda_graph: bool = False,
    use_async_batching: bool = False,
) -> None:
    """Loads `model_id` with `DistributedConfig(tp_size=...)`, submits a long-running streaming request, and cancels it mid-flight.
    The cancellation goes through the cancel-queue + `tp_broadcast_object` path: if the broadcast were broken, the
    non-driver rank's scheduler would not learn about the cancellation and the test would hang or crash on the next
    TP forward pass. Rank 0 owns the assertions."""
    import time

    from transformers.distributed import DistributedConfig

    cb_config = ContinuousBatchingConfig(use_cuda_graph=use_cuda_graph, use_async_batching=use_async_batching)

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if not hasattr(tokenizer, "pad_token") and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        attn_implementation=attn_implementation,
        distributed_config=DistributedConfig(tp_size=int(os.environ["WORLD_SIZE"])),
        dtype="auto",
    ).eval()

    chat = [{"role": "user", "content": "Tell me a long story about a robot exploring the galaxy."}]
    tokenized = tokenizer.apply_chat_template(chat, add_generation_prompt=True)
    inputs = tokenized if isinstance(tokenized, list) else tokenized["input_ids"]

    max_new_tokens = 200
    cancel_after_n_chunks = 3

    manager = model.init_continuous_batching(continuous_batching_config=cb_config)
    manager.logit_processor.clear()
    # Warm up synchronously so CUDA-graph capture doesn't eat the streaming-loop deadline below
    manager.warmup()
    manager.start()
    try:
        request_id = manager.add_request(inputs, max_new_tokens=max_new_tokens, streaming=True)
        chunks_seen = 0
        cancelled = False
        deadline = time.time() + 60
        while time.time() < deadline:
            chunk = manager.get_result(request_id=request_id, timeout=2.0)
            if chunk is None:
                # No new chunks for 2s after cancel — cancellation took effect on every rank
                break
            chunks_seen += 1
            if chunks_seen >= cancel_after_n_chunks and not cancelled:
                manager.cancel_request(request_id)
                cancelled = True
        if rank == 0:
            assert cancelled, "Test setup did not reach the cancel call"
            assert chunks_seen < max_new_tokens, (
                f"Cancellation did not stop generation early: saw {chunks_seen} chunks "
                f"for max_new_tokens={max_new_tokens}"
            )
    finally:
        manager.stop(block=True)


def _tp_pause_generation_worker(
    rank: int,
    model_id: str,
    attn_implementation: str,
    max_new_tokens: int,
    num_pauses: int,
    skew_seconds: float,
    use_async_batching: bool = False,
    use_cuda_graph: bool = False,
) -> None:
    """Loads `model_id` with `DistributedConfig(tp_size=...)` and runs a generation loop on every rank, plus a second
    thread that repeatedly pauses it. Each rank starts pausing at a different time, so the ranks reach the pause window
    at different iterations. Since the pause request is MAX-reduced across ranks, a rank ends up paused before its own
    thread asked for it, which a single-rank test cannot reproduce.

    Inside the pause, every rank issues a collective on the TP group. If a rank resumed generation instead of staying
    paused, the collectives of its forward pass would pair up with this probe on the other ranks, and the probe would
    return a wrong value or hang. Rank 0 owns the assertions."""
    import threading
    import time

    import torch
    import torch.distributed as dist

    from transformers.distributed import DistributedConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if not hasattr(tokenizer, "pad_token") and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        attn_implementation=attn_implementation,
        distributed_config=DistributedConfig(tp_size=int(os.environ["WORLD_SIZE"])),
        dtype="auto",
    ).eval()

    chats = [[{"role": "user", "content": message}] for message in _DEFAULT_USER_MESSAGES]
    tokenized = [tokenizer.apply_chat_template(chat, add_generation_prompt=True) for chat in chats]
    input_ids = [(x if isinstance(x, list) else x["input_ids"]) for x in tokenized]

    # A dedicated group for the test's own synchronization: the manager's groups are used by the generation loop
    # thread, and issuing collectives on them from the main thread at the same time would interleave.
    sync_group = dist.new_group(backend="gloo")

    cb_config = ContinuousBatchingConfig(
        use_cuda_graph=use_cuda_graph, use_async_batching=use_async_batching, cpu_group_timeout=120
    )
    manager = model.init_continuous_batching(continuous_batching_config=cb_config)
    manager.logit_processor.clear()
    # Warm up synchronously so that no CUDA-graph capture happens on the loop thread during the test
    manager.warmup()
    manager.start()

    tp_group = manager.distributed_helper.tp_group
    tp_size = manager.distributed_helper.tp_size
    expected_probe = float(sum(range(1, tp_size + 1)))
    pauses_taken = []
    pause_errors = []

    def pauser() -> None:
        """Stands in for a trainer thread updating the model between generation steps."""
        try:
            time.sleep(skew_seconds * rank)  # so that the ranks do not ask for the pause at the same iteration
            for _ in range(num_pauses):
                with manager.pause():
                    # A collective on the TP group, like a training step would issue. It only returns the right value
                    # if every rank is in the same pause window.
                    probe = torch.full((16,), float(rank + 1), device=model.device)
                    dist.all_reduce(probe, group=tp_group)
                    if probe[0].item() != expected_probe:
                        raise AssertionError(
                            f"TP collective inside the pause returned {probe[0].item()}, expected {expected_probe}: "
                            f"the ranks are not in the same pause window"
                        )
                    pauses_taken.append(1)
                time.sleep(0.02)  # let the generation loop progress between pauses
        except Exception as error:  # re-raised on the main thread below
            pause_errors.append(error)

    pause_thread = threading.Thread(target=pauser)
    pause_thread.start()

    try:
        # `add_request` only enqueues on the TP driver and returns None on the other ranks. The requests are then
        # broadcast, so every rank produces outputs for the driver's request ids: collect by count and key on the ids
        # that come back.
        for ids in input_ids:
            manager.add_request(ids, max_new_tokens=max_new_tokens, streaming=False)
        outputs = {}
        deadline = time.time() + 300
        while len(outputs) < len(input_ids) and time.time() < deadline:
            result = manager.get_result(timeout=1.0)
            if result is not None and result.is_finished():
                outputs[result.request_id] = result
        pause_thread.join(timeout=120)
    finally:
        # The pause thread must be done before stopping: `stop` joins the generation thread, which cannot exit while a
        # pause is held. Also, no rank may stop while another rank is still pausing, since the stop goes through the
        # same all-reduce as the pause and the late rank would be left waiting on a loop that no longer exists.
        if not pause_thread.is_alive():
            dist.barrier(group=sync_group)
            manager.stop(block=True)

    assert not pause_thread.is_alive(), f"rank {rank}: the pausing thread did not finish"
    if pause_errors:
        # `is_running()` does not distinguish a dead loop from a stopped one, so chain the fatal error if there is one
        loop_error = manager.background_thread_status.fatal_error
        raise pause_errors[0] from loop_error
    assert len(pauses_taken) == num_pauses, f"rank {rank}: took {len(pauses_taken)} pauses, expected {num_pauses}"
    assert len(outputs) == len(input_ids), f"rank {rank}: got {len(outputs)}/{len(input_ids)} requests back"

    # Pausing must not change the generated tokens nor make the ranks diverge. Sorting by request id gives every rank
    # the same order.
    local_tokens = [outputs[request_id].generated_tokens for request_id in sorted(outputs)]
    gathered_tokens = [None] * tp_size
    dist.all_gather_object(gathered_tokens, local_tokens, group=tp_group)

    if rank != 0:
        return

    for index, tokens in enumerate(local_tokens):
        assert len(tokens) > 0, f"Request {index} got no generated tokens"
    for src_rank, src_tokens in enumerate(gathered_tokens):
        if src_tokens != gathered_tokens[0]:
            raise AssertionError(
                f"Generation diverges across ranks when pausing: rank {src_rank} got {src_tokens}, rank 0 got "
                f"{gathered_tokens[0]}"
            )


def _tp_reset_prefix_cache_worker(rank: int, model_id: str, attn_implementation: str) -> None:
    """Loads `model_id` with `DistributedConfig(tp_size=...)` and generates the same prompt twice, with a prefix cache
    reset asked by rank 0 only in between. Every rank must apply the reset before scheduling the second request: a rank
    that kept its cached block would skip part of the prefill, and its forward pass would no longer match the
    collectives of the other ranks. Rank 0 owns the cross-rank assertions."""
    import time

    import torch.distributed as dist

    from transformers.distributed import DistributedConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        attn_implementation=attn_implementation,
        distributed_config=DistributedConfig(tp_size=int(os.environ["WORLD_SIZE"])),
        dtype="auto",
    ).eval()
    chat = [{"role": "user", "content": _DEFAULT_USER_MESSAGES[1]}]
    input_ids = tokenizer.apply_chat_template(chat, add_generation_prompt=True)
    input_ids = input_ids if isinstance(input_ids, list) else input_ids["input_ids"]
    assert len(input_ids) >= 33, "the prompt must hold a complete block of 32 tokens"

    # A dedicated group for the test's own synchronization, see `_tp_pause_generation_worker`
    sync_group = dist.new_group(backend="gloo")
    manager = model.init_continuous_batching(
        generation_config=GenerationConfig(do_sample=False, max_new_tokens=8),
        continuous_batching_config=ContinuousBatchingConfig(
            page_size=32, auto_switch_to_flash=False, num_blocks=_TEST_NUM_BLOCKS, cpu_group_timeout=120
        ),
    )
    manager.logit_processor.clear()
    manager.start()

    def generate() -> list[int]:
        # `add_request` only enqueues on the TP driver, and the request is then broadcast to every rank
        manager.add_request(input_ids, max_new_tokens=8, streaming=False)
        deadline = time.time() + 120
        while time.time() < deadline:
            result = manager.get_result(timeout=1.0)
            if result is not None and result.is_finished():
                return result.generated_tokens
        raise TimeoutError(f"rank {rank}: the request did not finish")

    try:
        tokens_before_reset = generate()
        if rank == 0:
            manager.reset_prefix_cache()
        tokens_after_reset = generate()
        hash_root = manager.batch_processor.cache.hash_root
    finally:
        # No rank may stop while another one still waits for its result, since the stop goes through the same
        # all-reduce as the requests
        dist.barrier(group=sync_group)
        manager.stop(block=True)

    assert hash_root == 1, f"rank {rank}: hash root is {hash_root} after one reset"
    # The weights did not change, so recomputing the prefix gives the same tokens
    assert tokens_after_reset == tokens_before_reset, f"rank {rank}: {tokens_after_reset} != {tokens_before_reset}"

    gathered_tokens = [None] * manager.distributed_helper.tp_size
    dist.all_gather_object(gathered_tokens, tokens_after_reset, group=manager.distributed_helper.tp_group)
    if rank == 0:
        assert all(tokens == gathered_tokens[0] for tokens in gathered_tokens), f"ranks diverge: {gathered_tokens}"


@require_torch_multi_accelerator
class ContinuousBatchingTensorParallelTest(unittest.TestCase):
    """Integration tests for continuous batching with tensor parallelism. Each test spawns a TP-sized process group
    via `run_distributed` (see `tests/test_tensor_parallel_mixin.py`) with the NCCL backend."""

    @property
    def tp_size(self) -> int:
        return min(torch.cuda.device_count(), 2)

    def _run_cb_worker(self, max_new_tokens: int = 20, **worker_kwargs) -> None:
        """Spawn `_tp_continuous_batching_worker` on `tp_size` NCCL processes with sensible defaults."""
        defaults = {
            "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "attn_implementation": "flash_attention_2",
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "seed": 42,
            "use_cuda_graph": False,
            "use_async_batching": False,
        }
        defaults.update(worker_kwargs)
        flexible_flash_skip(self, defaults["attn_implementation"])
        run_distributed(world_size=self.tp_size, backend="nccl")(_tp_continuous_batching_worker)(**defaults)

    def test_continuous_batching_tp_fast(self) -> None:
        """Test that continuous batching with `DistributedConfig(tp_size=...)` produces non-empty, reproducible greedy outputs and
        that all TP ranks agree on the generated tokens."""
        self._run_cb_worker(max_new_tokens=4)

    @require_flash_attn
    def test_continuous_batching_tp_pause(self) -> None:
        """Test that `pause` keeps the TP ranks in the same pause window even when they request it at different
        iterations, and that pausing repeatedly mid-generation loses no request and does not make the ranks diverge."""
        run_distributed(world_size=self.tp_size, backend="nccl")(_tp_pause_generation_worker)(
            model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            attn_implementation="flash_attention_2",
            max_new_tokens=20,
            num_pauses=5,
            skew_seconds=0.25,
        )

    def test_continuous_batching_tp_reset_prefix_cache(self) -> None:
        """Test that a prefix cache reset asked by one rank is applied on every TP rank before the next requests are
        scheduled, so the ranks keep running the same forward passes."""
        # sdpa, since flash paged attention needs pages of 256 tokens and the test uses pages of 32
        run_distributed(world_size=self.tp_size, backend="nccl")(_tp_reset_prefix_cache_worker)(
            model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0", attn_implementation="sdpa"
        )

    @slow
    def test_continuous_batching_tp_greedy(self) -> None:
        """Test that continuous batching with `DistributedConfig(tp_size=...)` produces non-empty, reproducible greedy outputs and
        that all TP ranks agree on the generated tokens."""
        self._run_cb_worker()

    @slow
    def test_continuous_batching_tp_with_sampling(self) -> None:
        """Test that continuous batching with TP and sampling is reproducible across runs with the same seed and that
        all TP ranks agree on the sampled tokens — implicitly validating the seed broadcast from rank 0."""
        self._run_cb_worker(do_sample=True, seed=123)

    @slow
    def test_continuous_batching_tp_with_cuda_graph(self) -> None:
        """Test that continuous batching with TP and CUDA graphs is reproducible across runs and that all TP ranks
        agree on the generated tokens — captured-graph collectives must stay in sync across ranks."""
        self._run_cb_worker(use_cuda_graph=True)

    @slow
    def test_continuous_batching_tp_with_cuda_graph_and_async(self) -> None:
        """Test that continuous batching with TP, CUDA graphs, and async batching is reproducible across runs and
        that all TP ranks agree on the generated tokens — the toughest combination, exercising both captured-graph
        collectives and the async producer/consumer split."""
        self._run_cb_worker(use_cuda_graph=True, use_async_batching=True)

    @slow
    @require_flash_attn
    def test_continuous_batching_tp_cancellation(self) -> None:
        """Test that `cancel_request` propagates across the TP group: the driver enqueues the cancellation, broadcasts
        it to non-driver ranks via `tp_broadcast_object`, and generation stops well before `max_new_tokens`."""
        run_distributed(world_size=self.tp_size, backend="nccl")(_tp_cancellation_worker)(
            model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            attn_implementation="flash_attention_2",
        )

    @slow
    @require_flash_attn
    def test_continuous_batching_tp_cancellation_realistic(self) -> None:
        """Test that `cancel_request` propagates across the TP group: the driver enqueues the cancellation, broadcasts
        it to non-driver ranks via `tp_broadcast_object`, and generation stops well before `max_new_tokens`."""
        run_distributed(world_size=self.tp_size, backend="nccl")(_tp_cancellation_worker)(
            model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            attn_implementation="flash_attention_2",
            use_async_batching=True,
            use_cuda_graph=True,
        )
