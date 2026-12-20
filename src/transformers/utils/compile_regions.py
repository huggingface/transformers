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
"""Compile regions for decoder layers.

A decoder layer that was given a compile region runs, when its forward is compiled, in a region
(`torch.compiler.nested_compile_region`) that it shares with the other layers of the same kind. Each kind of layer is
traced and compiled once, instead of once per layer.

This file only holds what does not depend on the cache. A layer gets its region from the code that knows its cache (see
`generation/continuous_batching/compile_regions.py`), which also tells how to turn the arguments of the layer into the
inputs of the region.
"""

import inspect
from collections.abc import Callable

import torch
from torch import nn

from .import_utils import is_torch_greater_or_equal


# The layers of a kind share a region through `reuse_hash_fn`. This was only tested from torch 2.13.
REGIONS_SUPPORTED = (
    is_torch_greater_or_equal("2.13", accept_dev=True)
    and "reuse_hash_fn" in inspect.signature(torch.compiler.nested_compile_region).parameters
)

_SCALARS = (bool, int, float, str, type(None))


def layer_structure(layer: nn.Module) -> tuple:
    """Returns what decides whether two decoder layers trace to the same graph: their module types, their scalar
    attributes, and the shapes and dtypes of their parameters and buffers. The layer index is left out: it must only
    select the part of the cache of the layer, which the layer gets as an input of its region."""
    items = []
    for name, module in layer.named_modules():
        attributes = tuple(
            sorted(
                (key, value)
                for key, value in vars(module).items()
                if not key.startswith("_")
                and key not in ("layer_idx", "training")
                and (
                    isinstance(value, _SCALARS)
                    or (isinstance(value, tuple) and all(isinstance(v, _SCALARS) for v in value))
                )
            )
        )
        items.append((name, type(module).__name__, attributes))
    for tensors in (layer.named_parameters(), layer.named_buffers()):
        items.extend((name, tuple(tensor.shape), tensor.dtype) for name, tensor in tensors)
    return tuple(items)


def set_compile_region(
    layer: nn.Module, kind: int, get_region_kwargs: Callable[[nn.Module, dict], dict | None]
) -> None:
    """Gives a compile region to a decoder layer. Layers with the same `kind` share a region: it is traced with the
    first of them and reused as is by the others, without any check, so `kind` must cover everything that changes the
    graph of the layer (see `layer_structure`). `get_region_kwargs` takes the layer and the keyword arguments of a
    call, and returns the keyword arguments to enter the region with, or `None` if this call must not run in the
    region."""
    setattr(layer, "_compile_region", (kind, get_region_kwargs))


def remove_compile_region(layer: nn.Module) -> None:
    """Removes the compile region of a decoder layer, if it has one."""
    layer.__dict__.pop("_compile_region", None)


def get_compile_region_kwargs(layer: nn.Module, args: tuple, kwargs: dict) -> dict | None:
    """Returns the keyword arguments to run a decoder layer call in its compile region with, or `None` if the call
    must run normally. A call runs in the region when the forward is being compiled, the layer has a region, the
    hidden states are its only positional argument, and the region accepts the call. The layer is called again inside
    the region: the region must not accept that call, which then runs normally."""
    # Not `torch.compiler.is_compiling`, which is also True in the other threads while a thread compiles
    if not torch.compiler.is_dynamo_compiling() or len(args) != 1 or not hasattr(layer, "_compile_region"):
        return None
    return layer._compile_region[1](layer, kwargs)


def _build(node):
    """Turns the nodes that `_unflatten` made back into dicts, tuples, lists and leaves."""
    if isinstance(node, tuple):
        return node[0]
    first = next(iter(node))
    if first[0] in "di":
        return {(int(key[1:]) if key[0] == "i" else key[1:]): _build(item) for key, item in node.items()}
    items = [_build(node[f"{first[0]}{index}"]) for index in range(len(node))]
    return tuple(items) if first[0] == "t" else items


def _unflatten(structure: str, leaves: tuple) -> dict:
    """Rebuilds the keyword arguments that `run_in_compile_region` took apart. `structure` holds the path of each
    leaf, like "/dposition_embeddings/t0" for the first item of the tuple `position_embeddings`: "d" is a dict key,
    "i" an integer dict key, "t" a tuple index and "l" a list index. An empty container has a path of its own, that
    ends with "e" and its kind, and no leaf."""
    root = {}
    index = 0
    for path in structure.split("|"):
        parts = path.split("/")[1:]
        if parts[-1] in ("ed", "et", "el"):
            node = root
            for part in parts[:-2]:
                node = node.setdefault(part, {})
            node[parts[-2]] = ({"ed": {}, "et": (), "el": []}[parts[-1]],)
            continue
        node = root
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = (leaves[index],)
        index += 1
    return _build(root)


def _layer_body(layer: nn.Module, hidden_states: torch.Tensor, structure: str, *leaves) -> torch.Tensor:
    return layer.forward(hidden_states, **_unflatten(structure, leaves))


if REGIONS_SUPPORTED:
    # The region of a kind of layer is traced with the first layer of that kind, then reused as is by the others
    _region = torch.compiler.nested_compile_region(
        _layer_body, reuse_hash_fn=lambda layer, *args: layer._compile_region[0]
    )
else:
    _region = _layer_body


def run_in_compile_region(layer: nn.Module, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
    """Runs a decoder layer in its compile region. The region gets the keyword arguments as flat positional
    arguments: torch.compile is much slower to match a call with a region it already traced when the call has keyword
    or nested arguments."""
    # No function is called in this loop: each call costs about a millisecond to trace, for every layer
    paths, leaves = [], []
    stack = [("", kwargs)]
    while stack:
        path, value = stack.pop()
        if isinstance(value, dict):
            if value:
                stack.extend(
                    [(path + ("/i" if isinstance(key, int) else "/d") + str(key), item) for key, item in value.items()]
                )
            else:
                paths.append(path + "/ed")
        elif isinstance(value, (tuple, list)):
            kind = "t" if isinstance(value, tuple) else "l"
            if value:
                stack.extend([(path + "/" + kind + str(index), item) for index, item in enumerate(value)])
            else:
                paths.append(path + "/e" + kind)
        else:
            paths.append(path)
            leaves.append(value)
    return _region(layer, hidden_states, "|".join(paths), *leaves)
