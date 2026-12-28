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
"""Compile regions for continuous batching, with flash attention.

In a compiled CB forward with flash attention, each decoder layer runs in a compile region
(`torch.compiler.nested_compile_region`) that it shares with the other layers of the same kind. Each kind of layer is
traced and compiled once, instead of once per layer. What does not depend on the cache is in
`utils/compile_regions.py`; this file holds what depends on the paged cache.

A region cannot take two tensors that share memory, and all the tensors of the cache share the memory of its pool. So a
layer enters its region with the cache of its allocator as a single view, along with the layout of that view (see
`CacheAllocator.get_compile_region_view` and `get_compile_region_layout`) and its position in the allocator, as a
tensor. The custom ops of this file get the view and the position, and select the part of the layer in the view.

All the layers of an allocator take the same view, and not a view of their own part of the cache. When torch.compile
meets a region again, it only reuses what it computed the first time if the inputs look the same, and their offset in
memory is part of that. With a view per layer, a model of 32 layers compiles about 7 seconds slower. The views of the
layers were also separate inputs, each with its own dynamic shape, which made the compilation fail when a forward was
compiled again with a cache of another size.

The code of the models and of the attention functions knows nothing about the regions. A layer reaches the ops in two
ways:

- Inside the region, the cache is replaced by a `_CacheHandle`, whose `update` calls an op.
- The functions that read or write the cache themselves (the flash attention call, which writes the cache with a block
  table, and the packed conv and gated delta rule of linear attention) are substituted: when torch.compile traces a
  call to one of them in a region, it traces a function of this file instead, which calls an op. The op calls the
  original function on the part of the layer. See `_substitute_in_regions`.

The ops write to the cache in place without declaring it (`mutates_args=()`). torch.compile cannot handle these writes
if they are declared: it fails on views of one pool that have different dtypes, and up to torch 2.14 at least, it
rebuilds a slice of a view with the wrong offset, so the write silently lands on the wrong rows. Since torch.compile
does not know about these writes, it is free to move or drop what it thinks is not needed. So the code that runs in a
region must follow two rules:

1. Only the ops read or write the cache. The rest of the code must not use the values of the view of the cache:
   torch.compile could move such a read after an op that writes the cache.
2. An op that writes the cache returns a tensor that the layer uses. Otherwise, torch.compile drops the op.

With other attention implementations, the layers run outside of any region, like without this file.
"""

import inspect
import threading
import types
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from ...utils.compile_regions import REGIONS_SUPPORTED, layer_structure, remove_compile_region, set_compile_region
from ...utils.generic import is_flash_attention_requested
from .cache import PagedAttentionCache
from .cache_allocators.full_attention import write_then_read
from .cache_allocators.sliding_attention import read_then_write


class _CacheHandle(nn.Module):
    """Replaces the cache inside a compile region. Its update gives an op the view of the cache that the layer got,
    with the position of the layer and what the op needs from the layout to select the part of the layer. It is a
    module because a region that is reused only takes tensors, constants and modules as inputs."""

    def __init__(self) -> None:
        super().__init__()
        # The position of each layer in its cache allocator, as a tensor on CPU: a layer enters its region with it
        self.layer_positions: dict[int, torch.Tensor] = {}

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, kwargs: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Same as `PagedAttentionCache.update`, on the view of the cache that is in the kwargs. With a block table,
        the flash attention op writes the cache. Otherwise, an op writes the new states to the cache and returns all
        the states the attention needs."""
        kind, tokens_per_page, *layout = kwargs["cb_cache_layout"]
        if kind == "kv":
            (sentinel_index,), kv_lora_rank = layout, None
            if kwargs.get("block_table") is not None:
                return key_states, value_states
        elif kind == "latents":
            (kv_lora_rank,), sentinel_index = layout, None
        else:
            raise ValueError(f"The layer {layer_idx} cannot update a cache with the layout {kind!r}.")
        # The cache is laid out as [num_tokens, num_heads, head_dim], and the states as [1, num_heads, num_tokens,
        # head_dim]
        key_states, value_states = (x.squeeze(0).transpose(0, 1) for x in (key_states, value_states))
        key_states, value_states = torch.ops.transformers.cb_update_cache(
            kwargs["cb_cache_view"],
            kwargs["cb_layer_position"],
            tokens_per_page,
            kv_lora_rank,
            key_states,
            value_states,
            kwargs["read_index"],
            kwargs["write_index"],
            sentinel_index,
        )
        return key_states.transpose(0, 1).unsqueeze(0), value_states.transpose(0, 1).unsqueeze(0)


class _LayerStates:
    """What the linear attention ops give as cache to the functions they call: the states of one layer."""

    def __init__(self, states: torch.Tensor) -> None:
        self.states = states

    def get_conv_state(self, layer_idx: int, state_idx: int, kwargs: dict) -> torch.Tensor:
        return self.states

    def get_recurrent_state(self, layer_idx: int, state_idx: int, kwargs: dict) -> torch.Tensor:
        return self.states


# ------------------------------------------------------- OPS -------------------------------------------------------- #

# The ops below get the view of the cache of an allocator and the position of a layer as arguments. They select the part
# of the layer in the view, and write it in place without declaring it (see the top of this file). They stay in the graph
# because their outputs are used. Their outputs are contiguous, like the ones of their fake implementations, and are
# never one of their inputs, which an op cannot return.

if REGIONS_SUPPORTED:

    @torch.library.custom_op("transformers::cb_update_cache", mutates_args=())
    def _update_cache(
        cache: torch.Tensor,
        layer_position: torch.Tensor,
        tokens_per_page: int,
        kv_lora_rank: int | None,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
        sentinel_index: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Writes the new states of a layer to the cache, and returns all the states its attention needs. This is the
        index-based update of the cache allocators: the one of sliding attention if there is a sentinel index, the one
        of full attention otherwise. The first dim of all tensors is the token dim."""
        first_token = int(layer_position) * tokens_per_page
        if kv_lora_rank is None:
            # The cache is a view of tokens, where a layer has a page of keys then a page of values
            k_cache, v_cache = cache[2 * first_token :], cache[2 * first_token + tokens_per_page :]
        else:
            # The cache has a row per token, which holds the two latents of an MLA layer, without a head dim
            rows = cache[first_token:]
            k_cache, v_cache = rows[:, :kv_lora_rank].unsqueeze(1), rows[:, kv_lora_rank:].unsqueeze(1)
        if sentinel_index is None:
            outputs = write_then_read(k_cache, v_cache, key_states, value_states, read_index, write_index)
        else:
            outputs = read_then_write(
                k_cache, v_cache, key_states, value_states, read_index, write_index, sentinel_index
            )
        # With nothing to read, the update returns the new states themselves
        if outputs[0] is key_states:
            outputs = tuple(states.clone(memory_format=torch.contiguous_format) for states in outputs)
        return outputs

    @_update_cache.register_fake
    def _(
        cache: torch.Tensor,
        layer_position: torch.Tensor,
        tokens_per_page: int,
        kv_lora_rank: int | None,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
        sentinel_index: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = read_index.shape[0] if read_index.shape[0] != 0 else key_states.shape[0]
        return (
            key_states.new_empty(num_tokens, *key_states.shape[1:]),
            value_states.new_empty(num_tokens, *value_states.shape[1:]),
        )

    @torch.library.custom_op("transformers::cb_flash_attention", mutates_args=())
    def _flash_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        qv: torch.Tensor | None,
        s_aux: torch.Tensor | None,
        cu_seq_lens_q: torch.Tensor,
        cu_seq_lens_k: torch.Tensor,
        max_length_q: int,
        max_length_k: int,
        block_table: torch.Tensor | None,
        cache: torch.Tensor,
        layer_position: torch.Tensor,
        is_causal: bool,
        dropout: float,
        softmax_scale: float | None,
        sliding_window: int | None,
        use_top_left_mask: bool,
        softcap: float | None,
        deterministic: bool | None,
        target_dtype: torch.dtype | None,
        attn_implementation: str,
    ) -> torch.Tensor:
        """Computes the flash attention of packed sequences, with tensors of shape [1, num_tokens, num_heads,
        head_dim]. With a block table, the flash kernel also writes the new KV states of the layer to the cache."""
        from ...modeling_flash_attention_utils import _flash_attention_forward

        k_cache = v_cache = None
        if block_table is not None:
            # The cache is a view of pages, where a layer has a page of keys then a page of values. The kernel needs K
            # and V to hold the same number of pages.
            pages = cache[2 * int(layer_position) :]
            k_cache, v_cache = pages[:-1], pages[1:]
        out = _flash_attention_forward(
            query,
            key,
            value,
            None,
            query_length=query.shape[1],
            is_causal=is_causal,
            dropout=dropout,
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            use_top_left_mask=use_top_left_mask,
            softcap=softcap,
            deterministic=deterministic,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            target_dtype=target_dtype,
            attn_implementation=attn_implementation,
            block_table=block_table,
            k_cache=k_cache,
            v_cache=v_cache,
            qv=qv,
            s_aux=s_aux,
        )
        return out.contiguous()

    @_flash_attention.register_fake
    def _(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        qv: torch.Tensor | None,
        s_aux: torch.Tensor | None,
        cu_seq_lens_q: torch.Tensor,
        cu_seq_lens_k: torch.Tensor,
        max_length_q: int,
        max_length_k: int,
        block_table: torch.Tensor | None,
        cache: torch.Tensor,
        layer_position: torch.Tensor,
        is_causal: bool,
        dropout: float,
        softmax_scale: float | None,
        sliding_window: int | None,
        use_top_left_mask: bool,
        softcap: float | None,
        deterministic: bool | None,
        target_dtype: torch.dtype | None,
        attn_implementation: str,
    ) -> torch.Tensor:
        # The output has the head dim of the values, in the dtype the query is cast to
        return query.new_empty(*query.shape[:-1], value.shape[-1], dtype=target_dtype or query.dtype)

    @torch.library.custom_op("transformers::cb_causal_conv1d", mutates_args=())
    def _causal_conv1d(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        cache: torch.Tensor,
        layer_position: torch.Tensor,
        bytes_per_page: int,
        conv_bytes: int,
        state_dtype: torch.dtype,
        state_shape: list[int],
        activation: str | None,
        cu_seq_lens_q: torch.Tensor,
        max_length_q: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the packed causal conv1d of a layer, which reads and writes its conv states in the cache. The conv
        states come as the bytes of the cache, with a row per block, and are viewed in their dtype and shape here:
        torch.compile does not handle views of another dtype well. The output is returned as
        [1, num_tokens, conv_dim], which is how the conv lays it out in memory, so making it contiguous does not copy
        it."""
        from ...integrations.packed_linear_attention.conv1d import packed_causal_conv1d_forward

        # Same view as `LinearAttentionCacheAllocator`, in the shape expected by the conv (see `get_conv_state`)
        first_byte = int(layer_position) * bytes_per_page
        state_bytes = cache[:, first_byte : first_byte + conv_bytes]
        conv_state = state_bytes.view(state_dtype).unflatten(-1, state_shape).transpose(1, 2)
        out = packed_causal_conv1d_forward(
            types.SimpleNamespace(weight=weight, bias=bias),  # all the function reads of the conv
            hidden_states,
            _LayerStates(conv_state),
            layer_idx=0,
            activation=activation,
            cu_seq_lens_q=cu_seq_lens_q,
            max_length_q=max_length_q,
            read_index=read_index,
            write_index=write_index,
        )
        return out.transpose(1, 2).contiguous()

    @_causal_conv1d.register_fake
    def _(hidden_states: torch.Tensor, *args: object) -> torch.Tensor:
        return hidden_states.new_empty(1, hidden_states.shape[2], hidden_states.shape[1])

    @torch.library.custom_op("transformers::cb_gated_delta_rule", mutates_args=())
    def _gated_delta_rule(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        cache: torch.Tensor,
        layer_position: torch.Tensor,
        bytes_per_page: int,
        conv_bytes: int,
        state_dtype: torch.dtype,
        state_shape: list[int],
        cu_seq_lens_q: torch.Tensor,
        cu_seq_lens_q_cpu: torch.Tensor | None,
        max_length_q: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the packed gated delta rule of a layer, which reads and writes its recurrent states in the cache.
        Like for the conv, the recurrent states come as the bytes of the cache and are viewed in their dtype and shape
        here."""
        from ...integrations.packed_linear_attention.gated_delta_net import packed_gated_delta_rule_forward

        # The recurrent state of a layer comes after its conv state
        first_byte = int(layer_position) * bytes_per_page
        state_bytes = cache[:, first_byte + conv_bytes : first_byte + bytes_per_page]
        recurrent_state = state_bytes.view(state_dtype).unflatten(-1, state_shape)
        out = packed_gated_delta_rule_forward(
            query,
            key,
            value,
            g,
            beta,
            _LayerStates(recurrent_state),
            layer_idx=0,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_q_cpu=cu_seq_lens_q_cpu,
            max_length_q=max_length_q,
            read_index=read_index,
            write_index=write_index,
        )
        return out.contiguous()

    @_gated_delta_rule.register_fake
    def _(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: object) -> torch.Tensor:
        return value.new_empty(value.shape)


# --------------------------------------------------- SUBSTITUTES ---------------------------------------------------- #

# What torch.compile traces in a region in place of the functions that read or write the cache themselves. Each takes
# the arguments of a call to the function it stands for, by name, and returns `None` if the call is not made in a region.


def _region_flash_attention(arguments: dict[str, Any]) -> torch.Tensor | None:
    """Stands for `_flash_attention_forward`. torch.compile cannot trace all the flash kernels, and must not see the
    block table kernel write the cache."""
    if "cb_cache_view" not in arguments:
        return None
    return torch.ops.transformers.cb_flash_attention(
        arguments["query_states"],
        arguments["key_states"],
        arguments["value_states"],
        arguments.get("qv"),
        arguments.get("s_aux"),
        arguments["cu_seq_lens_q"],
        arguments["cu_seq_lens_k"],
        arguments["max_length_q"],
        arguments["max_length_k"],
        arguments.get("block_table"),
        arguments["cb_cache_view"],
        arguments["cb_layer_position"],
        arguments["is_causal"],
        arguments.get("dropout", 0.0),
        arguments.get("softmax_scale"),
        arguments.get("sliding_window"),
        arguments.get("use_top_left_mask", False),
        arguments.get("softcap"),
        arguments.get("deterministic"),
        arguments.get("target_dtype"),
        arguments["attn_implementation"],
    )


def _region_causal_conv1d(arguments: dict[str, Any]) -> torch.Tensor | None:
    """Stands for `packed_causal_conv1d_forward`, which reads and writes the conv states of the layer."""
    if not isinstance(arguments["cache"], _CacheHandle):
        return None
    _, bytes_per_page, conv_bytes, state_dtype, state_shape, _, _ = arguments["cb_cache_layout"]
    conv1d = arguments["conv1d"]
    out = torch.ops.transformers.cb_causal_conv1d(
        arguments["hidden_states"],
        conv1d.weight,
        conv1d.bias,
        arguments["cb_cache_view"],
        arguments["cb_layer_position"],
        bytes_per_page,
        conv_bytes,
        state_dtype,
        list(state_shape),
        arguments.get("activation"),
        arguments["cu_seq_lens_q"],
        arguments["max_length_q"],
        arguments["read_index"],
        arguments["write_index"],
    )
    return out.transpose(1, 2)


def _region_gated_delta_rule(arguments: dict[str, Any]) -> torch.Tensor | None:
    """Stands for `packed_gated_delta_rule_forward`, which reads and writes the recurrent states of the layer."""
    if not isinstance(arguments["cache"], _CacheHandle):
        return None
    _, bytes_per_page, conv_bytes, _, _, state_dtype, state_shape = arguments["cb_cache_layout"]
    return torch.ops.transformers.cb_gated_delta_rule(
        arguments["query"],
        arguments["key"],
        arguments["value"],
        arguments["g"],
        arguments["beta"],
        arguments["cb_cache_view"],
        arguments["cb_layer_position"],
        bytes_per_page,
        conv_bytes,
        state_dtype,
        list(state_shape),
        arguments["cu_seq_lens_q"],
        arguments.get("cu_seq_lens_q_cpu"),
        arguments["max_length_q"],
        arguments["read_index"],
        arguments["write_index"],
    )


def _substitute_in_regions(function: Callable, region_function: Callable[[dict[str, Any]], Any]) -> None:
    """Makes torch.compile trace `region_function` in place of `function`. When `region_function` returns `None`, the
    call is not made in a region and `function` is traced as usual. Nothing changes for the calls torch.compile does
    not trace. The substitution lasts as long as the process."""
    names = tuple(inspect.signature(function).parameters)
    # A copy of the function, since torch.compile would trace the substitute again in place of the function itself
    traced_function = types.FunctionType(
        function.__code__, function.__globals__, function.__name__, function.__defaults__, function.__closure__
    )
    traced_function.__kwdefaults__ = function.__kwdefaults__

    @torch.compiler.substitute_in_graph(function)
    def substitute(*args, **kwargs):
        out = region_function(dict(zip(names, args)) | kwargs)
        return traced_function(*args, **kwargs) if out is None else out


_substitution_lock = threading.Lock()
_substituted = False


def _substitute_cache_functions() -> None:
    """Substitutes, once, the functions that read or write the cache themselves (see the top of this file)."""
    global _substituted
    with _substitution_lock:
        if _substituted:
            return
        from ...integrations.packed_linear_attention.conv1d import packed_causal_conv1d_forward
        from ...integrations.packed_linear_attention.gated_delta_net import packed_gated_delta_rule_forward
        from ...modeling_flash_attention_utils import _flash_attention_forward

        _substitute_in_regions(_flash_attention_forward, _region_flash_attention)
        _substitute_in_regions(packed_causal_conv1d_forward, _region_causal_conv1d)
        _substitute_in_regions(packed_gated_delta_rule_forward, _region_gated_delta_rule)
        _substituted = True


# ----------------------------------------------------- REGIONS ------------------------------------------------------ #


def _prepare_compile_regions(model: nn.Module, cache: PagedAttentionCache) -> bool:
    """Gives a compile region to the decoder layers of `model`, to run with `cache`, if the model uses flash attention.
    Returns whether all the layers of the cache got one: if not, the cache updates of the other layers break the graph.
    The cache gets a handle, which replaces it inside the regions and holds the position of each layer in its cache
    allocator. Each layer gets `_cb_region`: its layer index, and the index, the layer type and the layout of its
    cache allocator. Two layers are of the same kind, and share a
    region, if they have the same structure and the same cache allocator. Layers whose submodules do not agree on a
    layer index get no region.

    What the regions need from the allocator is stored on the layer because torch.compile takes the integers of a
    module as constants. With dynamic shapes, the integers of any other object are symbolic, and a region cannot be
    reused when one of its inputs is computed from them."""
    if not REGIONS_SUPPORTED or not is_flash_attention_requested(model.config):
        return False
    from ...modeling_layers import GradientCheckpointingLayer  # circular import

    _substitute_cache_functions()
    cache._handle = handle = _CacheHandle()
    for layer in model.modules():
        if not isinstance(layer, GradientCheckpointingLayer):
            continue
        # A layer that got a region for another cache may not be a layer of this one
        remove_compile_region(layer)
        layer.__dict__.pop("_cb_region", None)
        indices = {m.layer_idx for m in layer.modules() if isinstance(getattr(m, "layer_idx", None), int)}
        if len(indices) != 1:
            continue
        layer_idx = indices.pop()
        allocator = cache.layer_to_allocator.get(layer_idx)
        if allocator is None:
            continue
        layout = allocator.get_compile_region_layout()
        handle.layer_positions[layer_idx] = torch.tensor(allocator.layer_indices.index(layer_idx))
        setattr(layer, "_cb_region", (layer_idx, allocator.index, allocator.layer_type, layout))
        set_compile_region(layer, hash((layer_structure(layer), allocator.index, layout)), _get_region_kwargs)
    return set(handle.layer_positions) == set(cache.layer_to_allocator)


def _remove_compile_regions(model: nn.Module) -> None:
    """Removes the compile regions that `_prepare_compile_regions` gave to the decoder layers of `model`."""
    for layer in model.modules():
        if "_cb_region" in layer.__dict__:
            remove_compile_region(layer)
            del layer.__dict__["_cb_region"]


def _get_region_kwargs(layer: nn.Module, kwargs: dict) -> dict | None:
    """Returns the keyword arguments a decoder layer enters its compile region with: what belongs to the cache
    allocator of the layer (its view of the cache, read and write indices, block table and KV lengths), the position of
    the layer in that allocator, and the handle of the cache instead of the cache. Returns `None` if the cache has no
    handle, so that the layer runs normally. This is the case of the call made inside the region, where the cache is
    the handle."""
    handle = getattr(kwargs.get("cache"), "_handle", None)
    if handle is None:
        return None
    cache = kwargs["cache"]
    layer_idx, allocator_index, layer_type, cache_layout = layer._cb_region
    use_block_table = kwargs.get("block_table") is not None
    kwargs = kwargs | {
        "cache": handle,
        "cb_cache_view": cache.layer_to_allocator[layer_idx].get_compile_region_view(use_block_table),
        "cb_layer_position": handle.layer_positions[layer_idx],
        "cb_cache_layout": cache_layout,
        "read_index": kwargs["read_index"][allocator_index],
        "write_index": kwargs["write_index"][allocator_index],
    }
    if use_block_table:
        kwargs["block_table"] = kwargs["block_table"][allocator_index]
    # Linear attention layers have no KV lengths. The KV lengths are copied because they can be a slice of the same
    # tensor as the query lengths, and the tensors a region gets cannot share memory.
    if layer_type in kwargs["cu_seq_lens_k"]:
        kwargs["cu_seq_lens_k"] = kwargs["cu_seq_lens_k"][layer_type].to(torch.int32, copy=True)
        kwargs["max_length_k"] = kwargs["max_length_k"][layer_type]
    return kwargs
