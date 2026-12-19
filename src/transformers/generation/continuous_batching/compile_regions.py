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
layer enters its region with its part of the cache as a single view, along with the layout of that view (see
`CacheAllocator.get_compile_region_view` and `get_compile_region_layout`). Inside the region, the cache is replaced by a
`_CacheHandle`, which splits the view and gives the pieces to the custom ops of this file.

The ops write to the cache in place without declaring it (`mutates_args=()`). torch.compile cannot handle these writes
if they are declared: it fails on views of one pool that have different dtypes, and up to torch 2.14 at least, it
rebuilds a slice of a view with the wrong offset, so the write silently lands on the wrong rows. Since torch.compile
does not know about these writes, it is free to move or drop what it thinks is not needed. So the code that runs in a
region must follow two rules:

1. Only the ops read or write the cache. The rest of the code may slice the view of the cache, but not use its values:
   torch.compile could move such a read after an op that writes the cache.
2. An op that writes the cache returns a tensor that the layer uses. Otherwise, torch.compile drops the op.

With other attention implementations, the layers run outside of any region, like without this file.
"""

import torch
from torch import nn

from ...utils.compile_regions import REGIONS_SUPPORTED, layer_structure, remove_compile_region, set_compile_region
from ...utils.generic import is_flash_attention_requested
from .cache import PagedAttentionCache
from .cache_allocators.full_attention import write_then_read
from .cache_allocators.sliding_attention import read_then_write


class _CacheHandle(nn.Module):
    """Replaces the cache inside a compile region. It splits the view of the cache that the layer got, as told by its
    layout, and gives the pieces to the ops. It is a module because a region that is reused only takes tensors,
    constants and modules as inputs."""

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, kwargs: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Same as `PagedAttentionCache.update`, on the view of the cache that is in the kwargs. With a block table,
        the kwargs get the K and V pages, and the flash attention op writes the cache. Otherwise, an op writes the new
        states to the cache and returns all the states the attention needs."""
        view, (kind, *layout) = kwargs["cb_cache_view"], kwargs["cb_cache_layout"]
        if kind == "kv":
            # The values of a layer are its keys shifted by one page. With a block table, the view is made of pages.
            tokens_per_page, sentinel_index = layout
            if kwargs.get("block_table") is not None:
                kwargs["k_cache"], kwargs["v_cache"] = view[:-1], view[1:]
                return key_states, value_states
            caches = (view[:-tokens_per_page], view[tokens_per_page:])
        elif kind == "latents":
            # The latents of an MLA layer are stored without a head dim
            (kv_lora_rank,), sentinel_index = layout, None
            caches = (view[:, :kv_lora_rank].unsqueeze(1), view[:, kv_lora_rank:].unsqueeze(1))
        else:
            raise ValueError(f"The layer {layer_idx} cannot update a cache with the layout {kind!r}.")
        # The cache is laid out as [num_tokens, num_heads, head_dim], and the states as [1, num_heads, num_tokens,
        # head_dim]
        key_states, value_states = (x.squeeze(0).transpose(0, 1) for x in (key_states, value_states))
        key_states, value_states = torch.ops.transformers.cb_update_cache(
            *caches, key_states, value_states, kwargs["read_index"], kwargs["write_index"], sentinel_index
        )
        return key_states.transpose(0, 1).unsqueeze(0), value_states.transpose(0, 1).unsqueeze(0)

    def causal_conv1d(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str | None,
        kwargs: dict,
    ) -> torch.Tensor:
        """Same as `packed_causal_conv1d`, on the conv states of the view of the cache that is in the kwargs."""
        _, conv_bytes, state_dtype, state_shape, _, _ = kwargs["cb_cache_layout"]
        out = torch.ops.transformers.cb_causal_conv1d(
            hidden_states,
            weight,
            bias,
            kwargs["cb_cache_view"][:, :conv_bytes],
            state_dtype,
            list(state_shape),
            activation,
            kwargs["cu_seq_lens_q"],
            kwargs["max_length_q"],
            kwargs["read_index"],
            kwargs["write_index"],
        )
        return out.transpose(1, 2)

    def gated_delta_rule(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        kwargs: dict,
    ) -> torch.Tensor:
        """Same as `packed_gated_delta_rule`, on the recurrent states of the view of the cache that is in the kwargs."""
        _, conv_bytes, _, _, state_dtype, state_shape = kwargs["cb_cache_layout"]
        return torch.ops.transformers.cb_gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            kwargs["cb_cache_view"][:, conv_bytes:],
            state_dtype,
            list(state_shape),
            kwargs["cu_seq_lens_q"],
            kwargs.get("cu_seq_lens_q_cpu"),
            kwargs["max_length_q"],
            kwargs["read_index"],
            kwargs["write_index"],
        )


# ------------------------------------------------------- OPS -------------------------------------------------------- #

# The ops below get tensors of the cache as arguments and write them in place without declaring it (see the top of this
# file). They stay in the graph because their outputs are used. Their outputs are contiguous, like the ones of their
# fake implementations, and are never one of their inputs, which an op cannot return.

if REGIONS_SUPPORTED:

    @torch.library.custom_op("transformers::cb_update_cache", mutates_args=())
    def _update_cache(
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
        sentinel_index: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Writes the new states of a layer to its two cache tensors, and returns all the states its attention needs.
        This is the index-based update of the cache allocators: the one of sliding attention if there is a sentinel
        index, the one of full attention otherwise. The first dim of all tensors is the token dim."""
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
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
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
        k_cache: torch.Tensor | None,
        v_cache: torch.Tensor | None,
        is_causal: bool,
        dropout: float,
        softmax_scale: float | None,
        sliding_window: int | None,
        softcap: float | None,
        deterministic: bool | None,
        target_dtype: torch.dtype | None,
        attn_implementation: str,
    ) -> torch.Tensor:
        """Computes the flash attention of packed sequences, with tensors of shape [1, num_tokens, num_heads,
        head_dim]. With a block table, the flash kernel also writes the new KV states to `k_cache` and `v_cache`."""
        from ...integrations.flash_attention import _use_top_left_mask
        from ...modeling_flash_attention_utils import _flash_attention_forward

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
            use_top_left_mask=_use_top_left_mask,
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
        k_cache: torch.Tensor | None,
        v_cache: torch.Tensor | None,
        is_causal: bool,
        dropout: float,
        softmax_scale: float | None,
        sliding_window: int | None,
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
        state_bytes: torch.Tensor,
        state_dtype: torch.dtype,
        state_shape: list[int],
        activation: str | None,
        cu_seq_lens_q: torch.Tensor,
        max_length_q: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the packed causal conv1d of a layer, which reads and writes its conv states in the cache. The conv
        states come as the bytes of the cache, of shape [num_blocks, num_bytes], and are viewed in their dtype and
        shape here: torch.compile does not handle views of another dtype well. The output is returned as
        [1, num_tokens, conv_dim], which is how the conv lays it out in memory, so making it contiguous does not copy
        it."""
        from ...integrations.packed_linear_attention.conv1d import packed_causal_conv1d

        # Same view as `LinearAttentionCacheAllocator`, in the shape expected by the conv (see `get_conv_state`)
        conv_state = state_bytes.view(state_dtype).unflatten(-1, state_shape).transpose(1, 2)
        out = packed_causal_conv1d(
            hidden_states, weight, bias, conv_state, activation, cu_seq_lens_q, max_length_q, read_index, write_index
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
        state_bytes: torch.Tensor,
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
        from ...integrations.packed_linear_attention.gated_delta_net import packed_gated_delta_rule

        recurrent_state = state_bytes.view(state_dtype).unflatten(-1, state_shape)
        out = packed_gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            recurrent_state,
            cu_seq_lens_q,
            cu_seq_lens_q_cpu,
            max_length_q,
            read_index,
            write_index,
        )
        return out.contiguous()

    @_gated_delta_rule.register_fake
    def _(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: object) -> torch.Tensor:
        return value.new_empty(value.shape)


# ----------------------------------------------------- REGIONS ------------------------------------------------------ #


def _prepare_compile_regions(model: nn.Module, cache: PagedAttentionCache) -> None:
    """Gives a compile region to the decoder layers of `model`, to run with `cache`, if the model uses flash attention.
    The cache gets a handle, which replaces it inside the regions. Each layer gets `_cb_region`: its layer index, and
    the index, the layer type and the layout of its cache allocator. Two layers are of the same kind, and share a
    region, if they have the same structure and the same cache allocator. Layers whose submodules do not agree on a
    layer index get no region.

    What the regions need from the allocator is stored on the layer because torch.compile takes the integers of a
    module as constants. With dynamic shapes, the integers of any other object are symbolic, and a region cannot be
    reused when one of its inputs is computed from them."""
    if not REGIONS_SUPPORTED or not is_flash_attention_requested(model.config):
        return
    from ...modeling_layers import GradientCheckpointingLayer  # circular import

    cache._handle = _CacheHandle()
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
        setattr(layer, "_cb_region", (layer_idx, allocator.index, allocator.layer_type, layout))
        set_compile_region(layer, hash((layer_structure(layer), allocator.index, layout)), _get_region_kwargs)


def _get_region_kwargs(layer: nn.Module, kwargs: dict) -> dict | None:
    """Returns the keyword arguments a decoder layer enters its compile region with: what belongs to the cache
    allocator of the layer (its view of the cache, read and write indices, block table and KV lengths), and the handle
    of the cache instead of the cache. Returns `None` if the cache has no handle, so that the layer runs normally. This
    is the case of the call made inside the region, where the cache is the handle."""
    handle = getattr(kwargs.get("cache"), "_handle", None)
    if handle is None:
        return None
    cache = kwargs["cache"]
    layer_idx, allocator_index, layer_type, cache_layout = layer._cb_region
    use_block_table = kwargs.get("block_table") is not None
    kwargs = kwargs | {
        "cache": handle,
        "cb_cache_view": cache.layer_to_allocator[layer_idx].get_compile_region_view(layer_idx, use_block_table),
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
