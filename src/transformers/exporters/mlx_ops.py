# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""MLX programs: an exported ATen graph and its weights, run by rebuilding each op as the MLX op computing it. The
exporter checks its graphs against `MLX_OPS` and the runner runs them."""

from __future__ import annotations

import contextlib
import functools
import itertools
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..utils.import_utils import is_mlx_available, is_torch_available
from .mlx_kernels import decode_attention, gated_delta_rule, moe_experts, norm_rope, quantized_moe_experts


if is_torch_available():
    import torch

if is_mlx_available():
    import mlx.core as mx


@dataclass
class MLXProgram:
    """An MLX export: its graph (`{"inputs", "nodes", "outputs"}`, JSON) and the weights its nodes read, and its
    `.mlxfn` with them bound where one was saved (`MLXExporter.save_mlxfn`)."""

    graph: dict[str, Any]
    weights: dict[str, mx.array]
    mlxfn: Callable | None = None


# ── Values ──────────────────────────────────────────────────────────────────
# A node's argument in the graph's JSON: `{"__node__": name}` for another node's value, `{"__dtype__": name}` for a dtype,
# lists, and plain scalars.


def mlx_dtype(name: str):
    return mx.bool_ if name == "bool" else getattr(mx, name)


def dtype_name(dtype) -> str:
    """An MLX dtype's name in torch (`bool`, not MLX's `bool_`), which `mlx_dtype` reads back."""
    return str(dtype).rpartition(".")[2].removesuffix("_")


class _Ref(str):
    """A node's argument that is the value of another node, an input or a weight, by name."""


def _lower(value) -> Any:
    """A node's argument as JSON, read once: its dtypes and subgraphs (a loop's condition and body) built, and the
    values it reads as `_Ref`s, which `_fill` looks up on each call."""
    if isinstance(value, dict):
        if "__node__" in value:
            return _Ref(value["__node__"])
        if "__graph__" in value:
            return functools.partial(run_graph, lower_graph(value["__graph__"]), {})
        if "__dtype__" in value:
            return mlx_dtype(value["__dtype__"])
        return {key: _lower(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_lower(item) for item in value]
    return value


def _fill(value, values: dict[str, Any]) -> Any:
    if type(value) is _Ref:
        return values[value]
    if type(value) is list:
        return [_fill(item, values) for item in value]
    if type(value) is dict:
        return {key: _fill(item, values) for key, item in value.items()}
    return value


def lower_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """`graph`, as saved, ready to run: each node as its MLX op and its arguments, read once."""
    nodes = [
        (MLX_OPS[node["target"]], _lower(node["args"]), _lower(node["kwargs"]), node["name"])
        for node in graph["nodes"]
    ]
    return {**graph, "nodes": nodes}


def run_graph(graph: dict[str, Any], weights: dict[str, mx.array], *arrays) -> tuple:
    """The outputs of a graph `lower_graph` returned for its inputs `arrays`, as MLX's lazy arrays."""
    values = {**weights, **graph["constants"], **dict(zip(graph["inputs"], arrays))}
    for op, args, kwargs, name in graph["nodes"]:
        values[name] = op(*_fill(args, values), **_fill(kwargs, values))
    return tuple(values[name] for name in graph["outputs"])


# ── Ops ─────────────────────────────────────────────────────────────────────
# Each takes the ATen op's arguments, with MLX arrays for its tensors and MLX dtypes, and returns what it returns.


def _astype(x, dtype=None):
    return x if dtype is None else x.astype(dtype)


def _axes(dim) -> list[int] | None:
    """Torch's `dim` argument of a reduction (`None` or empty for all axes) as MLX's `axis`."""
    if dim is None or (isinstance(dim, list) and len(dim) == 0):
        return None
    return dim if isinstance(dim, list) else [dim]


def _scalar_dtype(value):
    if isinstance(value, bool):
        return mx.bool_
    return mx.int64 if isinstance(value, int) else mx.float32


def _arange(start, end=None, step=1, dtype=None, **_):
    if end is None:
        start, end = 0, start
    if dtype is None:
        dtype = mx.int64 if all(isinstance(v, int) for v in (start, end, step)) else mx.float32
    return mx.arange(start, end, step, dtype=dtype)


def _expand(x, size, implicit=False):
    offset = len(size) - x.ndim
    return mx.broadcast_to(x, [x.shape[i - offset] if s == -1 else s for i, s in enumerate(size)])


def _slice(x, dim=0, start=None, end=None, step=1):
    index = [slice(None)] * x.ndim
    index[dim] = slice(start, None if end is not None and end >= x.shape[dim] else end, step)
    return x[tuple(index)]


def _slice_scatter(x, src, dim=0, start=None, end=None, step=1):
    """`x` with `src` written over `x[start:end:step]` on `dim`."""
    dim = dim % x.ndim
    start = 0 if start is None else start if start >= 0 else start + x.shape[dim]
    shape = [1] * x.ndim
    shape[dim] = src.shape[dim]
    positions = mx.arange(start, start + step * src.shape[dim], step).reshape(shape)
    return mx.put_along_axis(x, mx.broadcast_to(positions, src.shape), src.astype(x.dtype), axis=dim)


def _scatter_value(x, dim, index, value):
    """`x` with `value` written at `index` along `dim`, over the block of `x` that `index` covers on the other axes."""
    dim = dim % x.ndim
    block = tuple(slice(None) if axis == dim else slice(0, size) for axis, size in enumerate(index.shape))
    written = mx.put_along_axis(x[block], index, mx.full(index.shape, value, dtype=x.dtype), axis=dim)
    out = mx.array(x)
    out[block] = written
    return out


def _split(x, split_size, dim=0):
    return mx.split(x, list(range(split_size, x.shape[dim], split_size)), axis=dim)


def _split_with_sizes(x, split_sizes, dim=0):
    return mx.split(x, list(itertools.accumulate(split_sizes))[:-1], axis=dim)


def _cat(tensors, dim=0):
    # Torch skips the legacy empty 1D tensors (an empty `DynamicCache` layer's keys)
    kept = [t for t in tensors if not (t.ndim == 1 and t.shape[0] == 0)]
    return mx.concatenate(kept, axis=dim) if len(kept) > 1 else kept[0]


def _positions(indices) -> tuple:
    """Torch's `indices` as MLX's: a boolean mask as the positions it selects, read on the host (MLX indexes with
    integers only)."""
    import numpy as np

    index = []
    for i in indices:
        if i is not None and i.dtype == mx.bool_:
            index.extend(mx.array(positions) for positions in np.nonzero(np.asarray(i)))
        else:
            index.append(slice(None) if i is None else i)
    return tuple(index)


def _index(x, indices):
    return x[_positions(indices)]


def _index_put(x, indices, values, accumulate=False):
    masks = [axis for axis, i in enumerate(indices) if i is not None and i.dtype == mx.bool_]
    if not accumulate and len(masks) == 1 and all(i is None for i in indices[: masks[0]]):
        # `x[mask] = values` with one value for every masked row: a select, without reading the mask on the host
        mask = indices[masks[0]]
        rest = x.ndim - masks[0] - mask.ndim
        if values.ndim <= rest or values.shape[0] == 1:
            return mx.where(
                mask.reshape(mask.shape + (1,) * rest), values.reshape(values.shape[-rest:] if rest else ()), x
            )
    index = _positions(indices)
    wide = x.dtype in (mx.int64, mx.uint64)
    if wide and not accumulate:
        # MLX's GPU scatter takes no 64-bit integers (positions, ids, a sort's inverse permutation): written as their
        # two 32-bit halves, the same bits
        halves = x.view(mx.int32).reshape(*x.shape, 2)
        values = mx.array(values, dtype=x.dtype) if not isinstance(values, mx.array) else values.astype(x.dtype)
        # A scalar as one element, which broadcasts as it does: `view` can't change a scalar's width
        values = values.reshape(values.shape or (1,))
        out = mx.array(halves)
        out[index] = values.view(mx.int32).reshape(*values.shape, 2)
        return out.reshape(-1).view(x.dtype).reshape(x.shape)
    # A 64-bit sum, whose carry crosses the halves, on the CPU, which shares the memory
    with mx.stream(mx.cpu) if wide else contextlib.nullcontext():
        if accumulate:
            return x.at[index].add(values)
        # A copy: other nodes may still read `x`, which `__setitem__` would rewrite under them
        out = mx.array(x)
        out[index] = values
        return out


def _squeeze(x, dims=None):
    dims = range(x.ndim) if dims is None else [dims] if isinstance(dims, int) else dims
    dims = [d % x.ndim for d in dims if x.shape[d] == 1]
    return mx.squeeze(x, dims) if dims else x


def _constant_pad_nd(x, pad, value=0):
    widths = [(0, 0)] * x.ndim
    for i in range(len(pad) // 2):
        widths[x.ndim - 1 - i] = (pad[2 * i], pad[2 * i + 1])
    return mx.pad(x, widths, constant_values=value)


def _gelu(x, approximate="none"):
    if approximate == "tanh":
        return 0.5 * x * (1 + mx.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
    return 0.5 * x * (1 + mx.erf(x / math.sqrt(2)))


def _div(a, b, rounding_mode=None):
    if rounding_mode == "floor":
        return mx.floor_divide(a, b)
    quotient = mx.divide(a, b)
    if rounding_mode == "trunc":
        quotient = mx.where(quotient < 0, mx.ceil(quotient), mx.floor(quotient))
        integer = isinstance(a, mx.array) and mx.issubdtype(a.dtype, mx.integer)
        return quotient.astype(a.dtype) if integer else quotient
    return quotient


def _max_dim(x, dim, keepdim=False):
    return mx.max(x, axis=dim, keepdims=keepdim), mx.argmax(x, axis=dim, keepdims=keepdim).astype(mx.int64)


def _min_dim(x, dim, keepdim=False):
    return mx.min(x, axis=dim, keepdims=keepdim), mx.argmin(x, axis=dim, keepdims=keepdim).astype(mx.int64)


def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    scale = 1 / math.sqrt(q.shape[-1]) if scale is None else scale
    # A decode step (one query token): one kernel, where MLX's own takes no mask on CUDA
    if not is_causal and (out := decode_attention(q, k, v, attn_mask, scale)) is not None:
        return out
    mask = attn_mask
    if is_causal:
        # Torch aligns the causal mask top-left, MLX's `"causal"` bottom-right: they agree on a square one
        q_len, kv_len = q.shape[-2], k.shape[-2]
        mask = "causal" if q_len == kv_len else mx.tril(mx.ones((q_len, kv_len), dtype=mx.bool_))
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def rms_norm(x, weight, eps, dtype):
    """`mx.fast.rms_norm`, which `mlx_fusions` writes in place of the ops of an RMS norm."""
    return mx.fast.rms_norm(x, weight.astype(x.dtype), eps).astype(dtype)


def swiglu(gate, up):
    """`silu(gate) * up`, which `mlx_fusions` writes in place of its three ops."""
    return gate * mx.sigmoid(gate) * up


def _native_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    axes = list(range(-len(normalized_shape), 0))
    mean = mx.mean(x, axis=axes, keepdims=True)
    rstd = mx.rsqrt(mx.var(x, axis=axes, keepdims=True) + eps)
    if len(normalized_shape) == 1:
        out = mx.fast.layer_norm(x, weight, bias, eps)
    else:
        out = (x - mean) * rstd
        out = out if weight is None else out * weight
        out = out if bias is None else out + bias
    # The mean and inverse deviation, which MLX only computes if read (backward graphs)
    return out, mean, rstd


def _linear(x, weight, bias=None):
    # A matmul on the transposed view, rather than the permute and `addmm` the decomposition writes
    out = x @ weight.T
    return out if bias is None else out + bias


def quantized_linear(x, weight, scales, biases, bias, group_size, bits, mode):
    """`linear` on a weight `MLXQuantizer` quantized: `mx.quantized_matmul`."""
    out = mx.quantized_matmul(x, weight, scales, biases, transpose=True, group_size=group_size, bits=bits, mode=mode)
    return out if bias is None else out + bias


def quantized_embedding(weight, scales, biases, indices, *_, group_size, bits, mode):
    """`embedding` on a weight `MLXQuantizer` quantized: the rows it reads, dequantized."""
    biases = None if biases is None else biases[indices]
    return mx.dequantize(
        weight[indices], scales[indices], biases, group_size=group_size, bits=bits, mode=mode, dtype=scales.dtype
    )


def _layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
    return _native_layer_norm(x, normalized_shape, weight, bias, eps)[0]


def _rms_norm(x, normalized_shape, weight=None, eps=None):
    eps = mx.finfo(x.dtype).eps if eps is None else eps
    if len(normalized_shape) == 1:
        return mx.fast.rms_norm(x, weight, eps)
    axes = list(range(-len(normalized_shape), 0))
    out = x * mx.rsqrt(mx.mean(mx.square(x), axis=axes, keepdims=True) + eps)
    return out if weight is None else out * weight


def slice_write(x, values, start, axis):
    """`x` with `values` written from `start` on `axis`: `mx.slice_update`, which `mlx_fusions` writes in place of an
    `index_put` at consecutive positions (a static cache write). One position (a decode step) is one scatter, where a
    `slice_update` at a position read from an array takes two kernels."""
    if values.shape[axis] == 1:
        index = mx.broadcast_to(start.reshape([1] * x.ndim), values.shape)
        return mx.put_along_axis(x, index, values, axis=axis)
    return mx.slice_update(x, values, start.reshape(1), (axis,))


def rope(x, positions, inv_freq, scaling, base=None):
    """`mx.fast.rope`, which `mlx_fusions` writes in place of a rotary embedding's ops: on MLX's own frequencies when
    the embedding's are the standard `base ** (-2i / d)` (`base`), on its `inv_freq` otherwise. Each token is rotated
    at its own position: exact for any positions, padded or packed ones included."""
    batch, heads, length, head_dim = x.shape
    frequencies = {"base": base, "freqs": None if base is not None else 1 / inv_freq.astype(mx.float32)}
    offsets = mx.broadcast_to(positions, (batch, length)).reshape(-1).astype(mx.int32)
    if length == 1:
        # One token per row, at the row's offset
        out = mx.fast.rope(x, head_dim, traditional=False, scale=1.0, offset=offsets, **frequencies)
    else:
        rows = x.transpose(0, 2, 1, 3).reshape(batch * length, heads, 1, head_dim)
        rows = mx.fast.rope(rows, head_dim, traditional=False, scale=1.0, offset=offsets, **frequencies)
        out = rows.reshape(batch, length, heads, head_dim).transpose(0, 2, 1, 3)
    return out if scaling == 1.0 else out * scaling


def _convolution(x, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    # MLX convolves channels-last, with `(out_channels, *kernel, in_channels / groups)` weights
    spatial = x.ndim - 2
    x = mx.moveaxis(x, 1, -1)
    if transposed:
        # A transposed convolution is a convolution of the stride-dilated input with the flipped kernel
        in_channels, group_out_channels, *kernel = weight.shape
        weight = weight.reshape(groups, in_channels // groups, group_out_channels, *kernel)
        weight = mx.moveaxis(weight, 1, -1).reshape(groups * group_out_channels, *kernel, in_channels // groups)
        low = [d * (k - 1) - p for d, k, p in zip(dilation, kernel, padding)]
        high = [lo + extra for lo, extra in zip(low, output_padding)]
        options = {"padding": (low, high), "kernel_dilation": dilation, "input_dilation": stride, "flip": True}
    else:
        weight = mx.moveaxis(weight, 1, -1)
        options = {"stride": stride, "padding": padding, "kernel_dilation": dilation}
    if groups == 1 or spatial < 3:
        out = mx.conv_general(x, weight, groups=groups, **options)
    else:
        # MLX groups only 1D and 2D convolutions
        pairs = zip(mx.split(x, groups, axis=-1), mx.split(weight, groups, axis=0))
        out = mx.concatenate([mx.conv_general(xs, ws, **options) for xs, ws in pairs], axis=-1)
    out = mx.moveaxis(out, -1, 1)
    return out if bias is None else out + bias.reshape(-1, *[1] * spatial)


def _pool_arguments(dims, kernel_size, stride, padding, dilation=1):
    def per_axis(value):
        return [value] * dims if isinstance(value, int) else list(value) * (dims if len(value) == 1 else 1)

    return per_axis(kernel_size), per_axis(stride or kernel_size), per_axis(padding), per_axis(dilation)


def _pool_padding(sizes, kernel, stride, padding, dilation, ceil_mode) -> list[tuple[int, int]]:
    """Each axis' `(low, high)` padding: `padding`, and on the high side what a `ceil_mode` window reads past it."""
    widths = []
    for size, k, s, p, d in zip(sizes, kernel, stride, padding, dilation):
        span = size + 2 * p - d * (k - 1) - 1
        windows = (-(-span // s) if ceil_mode else span // s) + 1
        # The last window starts inside the input or its low padding
        if ceil_mode and (windows - 1) * s >= size + p:
            windows -= 1
        widths.append((p, p + max(0, (windows - 1) * s + d * (k - 1) + 1 - (size + 2 * p))))
    return widths


def _pool_windows(x, kernel, stride, dilation):
    """The windows over `x`'s last `len(kernel)` axes, as `(*leading, *windows, *kernel)` (a strided view)."""
    dims = len(kernel)
    leading, sizes = x.shape[: x.ndim - dims], x.shape[x.ndim - dims :]
    strides = [1] * x.ndim
    for axis in range(x.ndim - 2, -1, -1):
        strides[axis] = strides[axis + 1] * x.shape[axis + 1]
    spatial = strides[x.ndim - dims :]
    windows = [(n - d * (k - 1) - 1) // s + 1 for n, k, s, d in zip(sizes, kernel, stride, dilation)]
    return mx.as_strided(
        x,
        (*leading, *windows, *kernel),
        (
            *strides[: x.ndim - dims],
            *[a * s for a, s in zip(spatial, stride)],
            *[a * d for a, d in zip(spatial, dilation)],
        ),
    )


def _avg_pool(
    dims, x, kernel_size, stride=(), padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None
):
    kernel, stride, padding, dilation = _pool_arguments(dims, kernel_size, stride, padding)
    widths = _pool_padding(x.shape[-dims:], kernel, stride, padding, dilation, ceil_mode)
    kernel_axes = tuple(range(-dims, 0))
    padded = mx.pad(x, [(0, 0)] * (x.ndim - dims) + widths)
    total = _pool_windows(padded, kernel, stride, dilation).sum(axis=kernel_axes)
    if divisor_override:
        return (total / divisor_override).astype(x.dtype)
    # Each window's divisor: the elements it covers of the input, and of its padding if counted, never of the high
    # side a `ceil_mode` window reads past it
    covered = mx.ones(x.shape[-dims:], dtype=mx.float32)
    if count_include_pad:
        covered = mx.pad(covered, [(p, p) for p in padding], constant_values=1)
        covered = mx.pad(covered, [(0, high - p) for (_, high), p in zip(widths, padding)])
    else:
        covered = mx.pad(covered, widths)
    count = _pool_windows(covered, kernel, stride, dilation).sum(axis=kernel_axes)
    return (total / count).astype(x.dtype)


def _max_pool_with_indices(dims, x, kernel_size, stride=(), padding=0, dilation=1, ceil_mode=False):
    kernel, stride, padding, dilation = _pool_arguments(dims, kernel_size, stride, padding, dilation)
    sizes = x.shape[-dims:]
    widths = _pool_padding(sizes, kernel, stride, padding, dilation, ceil_mode)
    padded = mx.pad(x, [(0, 0)] * (x.ndim - dims) + widths, constant_values=-float("inf"))
    windows = _pool_windows(padded, kernel, stride, dilation)
    windows = windows.reshape(*windows.shape[: x.ndim], -1)
    argmax = mx.argmax(windows, axis=-1, keepdims=True)
    # Indices into each input plane, as torch returns them (MLX computes them only if read)
    positions = mx.pad(mx.arange(math.prod(sizes)).reshape(sizes), widths, constant_values=-1)
    positions = _pool_windows(positions, kernel, stride, dilation)
    positions = mx.broadcast_to(positions.reshape(*positions.shape[:dims], -1), windows.shape)
    indices = mx.take_along_axis(positions, argmax, axis=-1).squeeze(-1).astype(mx.int64)
    return mx.max(windows, axis=-1), indices


def _vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    x = mx.abs(_astype(x, dtype))
    axes = _axes(dim)
    if ord == float("inf"):
        return mx.max(x, axis=axes, keepdims=keepdim)
    if ord == -float("inf"):
        return mx.min(x, axis=axes, keepdims=keepdim)
    if ord == 0:
        return mx.sum(x != 0, axis=axes, keepdims=keepdim).astype(x.dtype)
    return mx.power(mx.sum(mx.power(x, ord), axis=axes, keepdims=keepdim), 1 / ord)


def _topk(x, k, dim=-1, largest=True, sorted=True):
    indices = mx.argsort(-x if largest else x, axis=dim)
    # The first `k` as a slice, which costs no kernel
    indices = indices[tuple(slice(None) if axis != dim % x.ndim else slice(0, k) for axis in range(x.ndim))]
    return mx.take_along_axis(x, indices, axis=dim), indices.astype(mx.int64)


def _sort(x, dim=-1, descending=False, stable=None):
    indices = mx.argsort(-x if descending else x, axis=dim)
    return mx.take_along_axis(x, indices, axis=dim), indices.astype(mx.int64)


def _histc(x, bins=100, min=0, max=0):
    # Each value's bin over `[min, max]`, the top edge in the last bin and values outside it in none
    low, high = (mx.min(x), mx.max(x)) if min == max else (min, max)
    index = mx.floor((x - low) * bins / (high - low)).astype(mx.int32)
    index = mx.where(x == high, bins - 1, index)
    inside = (x >= low) & (x <= high)
    hits = (index.reshape(-1, 1) == mx.arange(bins)) & inside.reshape(-1, 1)
    return mx.sum(hits, axis=0).astype(x.dtype)


def _grouped_mm(x, weight, offs=None, bias=None, out_dtype=None):
    """`(S, in) @ weight[expert]` for rows sorted by expert, `offs` their cumulative counts: one `mx.gather_mm`, rows
    past the last count (dropped by the router) zero."""
    experts = weight.shape[0]
    expert = mx.sum(mx.arange(x.shape[0])[:, None] >= offs[None, :], axis=-1)
    rows = mx.gather_mm(
        x[:, None, :], weight, rhs_indices=mx.minimum(expert, experts - 1).astype(mx.uint32), sorted_indices=True
    ).squeeze(1)
    rows = rows if bias is None else rows + bias[mx.minimum(expert, experts - 1)]
    return _astype(mx.where((expert < experts)[:, None], rows, 0), out_dtype or x.dtype)


def _while_loop(cond_fn, body_fn, carried_inputs, additional_inputs):
    carried = tuple(carried_inputs)
    while cond_fn(*carried, *additional_inputs)[0].item():
        carried = body_fn(*carried, *additional_inputs)
    return carried


def _scan(combine_fn, init, xs, additional_inputs):
    """`combine_fn` over the leading axis of `xs`, carrying `init`: the last carry, then each step's outputs stacked."""
    carry, outputs = list(init), []
    for step in range(xs[0].shape[0]):
        results = combine_fn(*carry, *(x[step] for x in xs), *additional_inputs)
        carry, step_outputs = list(results[: len(init)]), results[len(init) :]
        outputs.append(step_outputs)
    return (*carry, *(mx.stack(stacked) for stacked in zip(*outputs)))


def _flip(x, dims):
    return x[
        tuple(slice(None, None, -1) if axis in {d % x.ndim for d in dims} else slice(None) for axis in range(x.ndim))
    ]


def _unfold(x, dimension, size, step):
    """Windows of `size` every `step` along `dimension`, as a new last axis."""
    count = (x.shape[dimension] - size) // step + 1
    windows = mx.take(x, mx.arange(count)[:, None] * step + mx.arange(size), axis=dimension)
    return mx.moveaxis(windows, dimension % x.ndim + 1, -1)


def _native_group_norm(x, weight, bias, batch, channels, spatial, groups, eps):
    grouped = x.reshape(batch, groups, -1).astype(mx.float32)
    mean = grouped.mean(axis=-1, keepdims=True)
    rstd = mx.rsqrt(grouped.var(axis=-1, keepdims=True) + eps)
    out = ((grouped - mean) * rstd).reshape(x.shape).astype(x.dtype)
    affine_shape = (channels,) + (1,) * (x.ndim - 2)
    if weight is not None:
        out = out * weight.reshape(affine_shape)
    if bias is not None:
        out = out + bias.reshape(affine_shape)
    return out, mean.squeeze(-1).astype(x.dtype), rstd.squeeze(-1).astype(x.dtype)


def _upsample_nearest(x, output_size, scale_factors=None):
    """Torch's nearest source index `min(floor(i * scale), size - 1)` on each upsampled axis, `scale` the inverse of the
    `scale_factors` given, else `size / output_size`."""
    axes = len(output_size) if output_size is not None else len(scale_factors)
    for index, axis in enumerate(range(x.ndim - axes, x.ndim)):
        size = x.shape[axis]
        if output_size is not None:
            out_size, scale = output_size[index], size / output_size[index]
        else:
            out_size, scale = math.floor(size * scale_factors[index]), 1 / scale_factors[index]
        source = mx.minimum(mx.floor(mx.arange(out_size, dtype=mx.float32) * scale).astype(mx.int32), size - 1)
        x = mx.take(x, source, axis=axis)
    return x


def _bucketize(x, boundaries, out_int32=False, right=False):
    passed = (x[..., None] >= boundaries) if right else (x[..., None] > boundaries)
    return passed.sum(axis=-1).astype(mx.int32 if out_int32 else mx.int64)


def _unique_consecutive(x, return_inverse=False, return_counts=False, dim=None):
    """On the host, as its output's size depends on the values."""
    import numpy as np

    if dim is not None:
        raise NotImplementedError("The MLX exporter has no conversion for `unique_consecutive` along a dim.")
    flat = np.asarray(x).reshape(-1)
    starts = np.concatenate([[True], flat[1:] != flat[:-1]]) if flat.size else np.zeros(0, dtype=bool)
    inverse = (np.cumsum(starts) - 1).reshape(x.shape)
    counts = np.diff(np.append(np.flatnonzero(starts), flat.size))
    return mx.array(flat[starts]), mx.array(inverse.astype(np.int64)), mx.array(counts.astype(np.int64))


def _identity(x, *_, **__):
    return x


def _ignored(*_, **__):
    return None


MLX_OPS: dict[str, Callable] = {}
if is_mlx_available():
    MLX_OPS = {
        # The graph's own arithmetic on sizes, and items of a multi-output op
        "operator.add": operator.add,
        "operator.sub": operator.sub,
        "operator.mul": operator.mul,
        "operator.floordiv": operator.floordiv,
        "operator.truediv": operator.truediv,
        "operator.mod": operator.mod,
        "operator.neg": operator.neg,
        "operator.getitem": operator.getitem,
        "torch.sym_max": max,
        "torch.sym_min": min,
        "operator.eq": operator.eq,
        "operator.ne": operator.ne,
        "operator.lt": operator.lt,
        "operator.le": operator.le,
        "operator.gt": operator.gt,
        "operator.ge": operator.ge,
        "operator.and_": operator.and_,
        "operator.or_": operator.or_,
        "torch.sym_not": operator.not_,
        "torch.sym_ite": lambda condition, true, false: true if condition else false,
        "torch.ops.higher_order.while_loop": _while_loop,
        "torch.ops.higher_order.scan": _scan,
        # A value read on the host (`.item()`): the runner runs such a graph without `mx.compile`
        "aten._local_scalar_dense.default": lambda x: x.item(),
        "aten._is_all_true.default": mx.all,
        # Values and views
        "aten._assert_tensor_metadata.default": _ignored,
        "aten._assert_scalar.default": _ignored,
        "aten.sym_constrain_range_for_size.default": _ignored,
        "aten.alias.default": _identity,
        "aten.clone.default": _identity,
        "aten.lift_fresh_copy.default": _identity,
        "aten.detach.default": _identity,
        "aten._to_copy.default": lambda x, dtype=None, **_: _astype(x, dtype),
        "aten.sym_size.int": lambda x, dim: x.shape[dim],
        "aten.scalar_tensor.default": lambda value, dtype=None, **_: mx.array(value, dtype=dtype or mx.float32),
        "aten.full.default": lambda size, value, dtype=None, **_: mx.full(
            size, value, dtype=dtype or _scalar_dtype(value)
        ),
        "aten.full_like.default": lambda x, value, dtype=None, **_: mx.full(x.shape, value, dtype=dtype or x.dtype),
        "aten.zeros_like.default": lambda x, dtype=None, **_: mx.zeros(x.shape, dtype=dtype or x.dtype),
        # Uninitialized in torch: zeros are one of its possible values
        "aten.empty_permuted.default": lambda size, physical_layout, dtype=None, **_: mx.zeros(
            size, dtype=dtype or mx.float32
        ),
        "aten.copy.default": lambda x, src, non_blocking=False: mx.broadcast_to(src, x.shape).astype(x.dtype),
        "aten.repeat.default": mx.tile,
        "aten.ones_like.default": lambda x, dtype=None, **_: mx.ones(x.shape, dtype=dtype or x.dtype),
        "aten.arange.default": _arange,
        "aten.arange.start": _arange,
        "aten.arange.start_step": _arange,
        "aten.view.default": mx.reshape,
        "aten._unsafe_view.default": mx.reshape,
        "aten.reshape.default": mx.reshape,
        "aten.permute.default": mx.transpose,
        "aten.t.default": mx.transpose,
        "aten.unsqueeze.default": lambda x, dim: mx.expand_dims(x, dim if dim >= 0 else dim + x.ndim + 1),
        "aten.squeeze.default": _squeeze,
        "aten.squeeze.dim": _squeeze,
        "aten.squeeze.dims": _squeeze,
        "aten.expand.default": _expand,
        "aten.slice.Tensor": _slice,
        "aten.slice_scatter.default": _slice_scatter,
        "aten.scatter.value": _scatter_value,
        "aten.select.int": lambda x, dim, index: mx.take(x, index, axis=dim),
        "aten.cat.default": _cat,
        "aten.split.Tensor": _split,
        "aten.split_with_sizes.default": _split_with_sizes,
        "aten.constant_pad_nd.default": _constant_pad_nd,
        "aten.embedding.default": lambda weight, indices, *_: mx.take(weight, indices, axis=0),
        "aten.index.Tensor": _index,
        "aten.index_put.default": _index_put,
        "aten.index_select.default": lambda x, dim, index: mx.take(x, index, axis=dim),
        "aten.gather.default": lambda x, dim, index, **_: mx.take_along_axis(x, index, axis=dim),
        "aten.flip.default": _flip,
        "aten.unfold.default": _unfold,
        "aten.bucketize.Tensor": _bucketize,
        "aten.unique_consecutive.default": _unique_consecutive,
        "aten.tril.default": lambda x, diagonal=0: mx.tril(x, diagonal),
        "aten.triu.default": lambda x, diagonal=0: mx.triu(x, diagonal),
        "aten.where.self": mx.where,
        # Elementwise
        "aten.add.Tensor": lambda a, b, alpha=1: a + (b if alpha == 1 else alpha * b),
        "aten.add.Scalar": lambda a, b, alpha=1: a + alpha * b,
        "aten.sub.Tensor": lambda a, b, alpha=1: a - (b if alpha == 1 else alpha * b),
        "aten.sub.Scalar": lambda a, b, alpha=1: a - alpha * b,
        "aten.rsub.Scalar": lambda a, b, alpha=1: b - alpha * a,
        "aten.mul.Tensor": operator.mul,
        "aten.mul.Scalar": operator.mul,
        "aten.div.Tensor": _div,
        "aten.div.Scalar": _div,
        "aten.div.Tensor_mode": _div,
        "aten.remainder.Tensor": mx.remainder,
        "aten.remainder.Scalar": mx.remainder,
        "aten.pow.Tensor_Scalar": lambda x, e: mx.square(x) if e == 2 else x**e,
        "aten.pow.Tensor_Tensor": mx.power,
        "aten.pow.Scalar": mx.power,
        "aten.neg.default": mx.negative,
        "aten.abs.default": mx.abs,
        "aten.relu.default": lambda x: mx.maximum(x, 0),
        "aten.log1p.default": mx.log1p,
        "aten.exp.default": mx.exp,
        "aten.log.default": mx.log,
        "aten.sqrt.default": mx.sqrt,
        "aten.rsqrt.default": mx.rsqrt,
        "aten.reciprocal.default": mx.reciprocal,
        "aten.sin.default": mx.sin,
        "aten.cos.default": mx.cos,
        "aten.tanh.default": mx.tanh,
        "aten.erf.default": mx.erf,
        "aten.sigmoid.default": mx.sigmoid,
        "aten.floor.default": mx.floor,
        "aten.ceil.default": mx.ceil,
        "aten.gelu.default": _gelu,
        "aten.maximum.default": mx.maximum,
        "aten.minimum.default": mx.minimum,
        "aten.clamp.default": lambda x, min=None, max=None: mx.clip(x, min, max),
        "aten.clamp.Tensor": lambda x, min=None, max=None: mx.clip(x, min, max),
        "aten.eq.Tensor": mx.equal,
        "aten.eq.Scalar": mx.equal,
        "aten.ne.Tensor": mx.not_equal,
        "aten.ne.Scalar": mx.not_equal,
        "aten.lt.Tensor": mx.less,
        "aten.lt.Scalar": mx.less,
        "aten.le.Tensor": mx.less_equal,
        "aten.le.Scalar": mx.less_equal,
        "aten.gt.Tensor": mx.greater,
        "aten.gt.Scalar": mx.greater,
        "aten.ge.Tensor": mx.greater_equal,
        "aten.ge.Scalar": mx.greater_equal,
        "aten.logical_not.default": mx.logical_not,
        "aten.logical_and.default": mx.logical_and,
        "aten.logical_or.default": mx.logical_or,
        "aten.bitwise_not.default": lambda x: mx.logical_not(x) if x.dtype == mx.bool_ else mx.bitwise_invert(x),
        "aten.bitwise_and.Tensor": lambda a, b: mx.logical_and(a, b) if a.dtype == mx.bool_ else mx.bitwise_and(a, b),
        "aten.bitwise_or.Tensor": lambda a, b: mx.logical_or(a, b) if a.dtype == mx.bool_ else mx.bitwise_or(a, b),
        # Reductions
        "aten.sum.dim_IntList": lambda x, dim=None, keepdim=False, dtype=None: _astype(
            mx.sum(x, axis=_axes(dim), keepdims=keepdim), dtype
        ),
        "aten.prod.dim_int": lambda x, dim, keepdim=False, dtype=None: _astype(
            mx.prod(x, axis=dim, keepdims=keepdim), dtype
        ),
        "aten.prod.default": lambda x, dtype=None: _astype(mx.prod(x), dtype),
        "aten.mean.dim": lambda x, dim=None, keepdim=False, dtype=None: _astype(
            mx.mean(x, axis=_axes(dim), keepdims=keepdim), dtype
        ),
        "aten.amax.default": lambda x, dim=(), keepdim=False: mx.max(x, axis=_axes(dim), keepdims=keepdim),
        "aten.amin.default": lambda x, dim=(), keepdim=False: mx.min(x, axis=_axes(dim), keepdims=keepdim),
        "aten.any.dim": lambda x, dim, keepdim=False: mx.any(x, axis=dim, keepdims=keepdim),
        "aten.any.dims": lambda x, dim=None, keepdim=False: mx.any(x, axis=_axes(dim), keepdims=keepdim),
        "aten.any.default": mx.any,
        "aten.all.dim": lambda x, dim, keepdim=False: mx.all(x, axis=dim, keepdims=keepdim),
        "aten.max.dim": _max_dim,
        "aten.min.dim": _min_dim,
        "aten.argmax.default": lambda x, dim=None, keepdim=False: mx.argmax(x, axis=dim, keepdims=keepdim).astype(
            mx.int64
        ),
        "aten.linalg_vector_norm.default": _vector_norm,
        "aten.topk.default": _topk,
        "aten.sort.default": _sort,
        "aten.sort.stable": lambda x, stable=None, dim=-1, descending=False: _sort(x, dim, descending),
        "aten.histc.default": _histc,
        "aten.cumsum.default": lambda x, dim, dtype=None: _astype(mx.cumsum(x, axis=dim), dtype),
        "aten._softmax.default": lambda x, dim, half_to_float=False: mx.softmax(x, axis=dim, precise=True),
        "aten._log_softmax.default": lambda x, dim, half_to_float=False: x - mx.logsumexp(x, axis=dim, keepdims=True),
        # Linear algebra
        "aten.mm.default": mx.matmul,
        "aten.bmm.default": mx.matmul,
        "aten.addmm.default": lambda bias, a, b, beta=1, alpha=1: mx.addmm(bias, a, b, alpha=alpha, beta=beta),
        "aten.scaled_dot_product_attention.default": _sdpa,
        "aten.native_layer_norm.default": _native_layer_norm,
        "aten.layer_norm.default": _layer_norm,
        "aten.native_group_norm.default": _native_group_norm,
        "aten.rms_norm.default": _rms_norm,
        "aten.linear.default": _linear,
        "aten._grouped_mm.default": _grouped_mm,
        "transformers.grouped_mm_fallback.default": _grouped_mm,
        "aten.silu.default": lambda x: x * mx.sigmoid(x),
        # Convolutions and pooling
        "aten.convolution.default": _convolution,
        "aten.avg_pool1d.default": functools.partial(_avg_pool, 1),
        "aten.avg_pool2d.default": functools.partial(_avg_pool, 2),
        "aten.avg_pool3d.default": functools.partial(_avg_pool, 3),
        "aten.max_pool2d_with_indices.default": functools.partial(_max_pool_with_indices, 2),
        "aten.max_pool3d_with_indices.default": functools.partial(_max_pool_with_indices, 3),
        "aten.upsample_nearest1d.vec": _upsample_nearest,
        "aten.upsample_nearest2d.vec": _upsample_nearest,
        "aten.upsample_nearest3d.vec": _upsample_nearest,
        # Fusions (`mlx_fusions`)
        "transformers.exporters.mlx_ops.rms_norm": rms_norm,
        "transformers.exporters.mlx_ops.swiglu": swiglu,
        "transformers.exporters.mlx_ops.rope": rope,
        "transformers.exporters.mlx_ops.slice_write": slice_write,
        # Quantized (`MLXQuantizer`)
        "transformers.exporters.mlx_ops.quantized_linear": quantized_linear,
        "transformers.exporters.mlx_ops.quantized_embedding": quantized_embedding,
        "transformers.exporters.mlx_kernels.quantized_moe_experts": quantized_moe_experts,
        # Kernels (`mlx_kernels`)
        "transformers_mlx.gated_delta_rule.default": gated_delta_rule,
        "transformers_mlx.moe_experts.default": moe_experts,
        "transformers.exporters.mlx_kernels.norm_rope": norm_rope,
    }


# ── Tensors ─────────────────────────────────────────────────────────────────


def to_mlx(tensor: torch.Tensor) -> mx.array:
    """A torch tensor as an MLX array: the array itself for a view `to_torch` made, else a copy through host memory.
    NumPy has no bfloat16: its bits cross as int16."""
    if (array := getattr(tensor, "_mlx_array", None)) is not None:
        return array
    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        return mx.array(tensor.view(torch.int16).numpy()).view(mx.bfloat16)
    return mx.array(tensor.numpy())


class _CudaArrayInterface:
    """A CUDA pointer as `__cuda_array_interface__`, for torch to view: its layout too, as an MLX output can be a strided
    slice of another (a question-answering head's `start_logits` and `end_logits`)."""

    def __init__(self, tensor: torch.Tensor):
        array = tensor.numpy()
        self.__cuda_array_interface__ = {
            "shape": array.shape,
            "typestr": array.dtype.str,
            "data": (tensor.data_ptr(), False),
            "strides": array.strides,
            "version": 3,
        }


def to_torch(array: mx.array, device: torch.device | str = "cpu") -> torch.Tensor:
    """An evaluated MLX array as a torch tensor on `device` sharing its memory, which keeps the array alive and gives it
    back to `to_mlx`. MLX's CUDA arrays are in unified memory, which a CUDA tensor views too; another device (MPS) gets
    a copy. NumPy has no bfloat16: its bits cross as int16."""
    import numpy as np

    device = torch.device(device)
    bf16 = array.dtype == mx.bfloat16
    tensor = torch.from_numpy(np.asarray(memoryview(array.view(mx.int16) if bf16 else array)))
    if device.type == "cuda" and mx.cuda.is_available():
        tensor = torch.as_tensor(_CudaArrayInterface(tensor), device=device)
    elif device.type != "cpu":
        return (tensor.view(torch.bfloat16) if bf16 else tensor).to(device)
    tensor = tensor.view(torch.bfloat16) if bf16 else tensor
    tensor._mlx_array = array
    return tensor


def to_placeholder(array: mx.array) -> torch.Tensor:
    """An MLX array not evaluated yet as a torch tensor of its shape and dtype, without data (on `meta`), which `to_mlx`
    gives back as the array."""
    tensor = torch.empty(array.shape, dtype=getattr(torch, dtype_name(array.dtype)), device="meta")
    tensor._mlx_array = array
    return tensor
