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
"""Exports a model to MLX: the `torch.export` program decomposed to core ATen, saved as its graph (JSON) and its weights
(safetensors), which the MLX runner rebuilds op by op as MLX ops (`mlx_ops`)."""

from __future__ import annotations

import functools
import itertools
import json
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils.import_utils import is_mlx_available, is_torch_available
from . import mlx_kernels  # noqa: F401  (registers the kernels' patches)
from .configs import ExportFormat, MLXConfig
from .exporter_dynamo import DynamoExporter
from .mlx_fusions import fuse_for_mlx
from .mlx_ops import MLX_OPS, MLXProgram, dtype_name, lower_graph, mlx_dtype, run_graph, to_mlx, to_torch
from .utils import apply_patches, quantize_converted_model


if is_torch_available():
    import torch

if is_mlx_available():
    import mlx.core as mx

if TYPE_CHECKING:
    from torch.export import ExportedProgram

    from ..modeling_utils import PreTrainedModel
    from .base import ExportedModel
    from .metadata import ExportMetadata


# The weights of all the graphs of an export
WEIGHTS_FILE = "mlx_weights.safetensors"


class MLXExporter(DynamoExporter):
    """Exporter that converts a [`PreTrainedModel`] to an [`MLXProgram`]: its ATen graph and weights, which MLX runs on
    Apple Silicon GPUs, CUDA GPUs and CPUs.

    Example:

    ```python
    >>> from transformers.exporters import MLXConfig, MLXExporter

    >>> exported = MLXExporter().export(model, inputs, config=MLXConfig(dynamic=True))
    >>> outputs = exported(**inputs)  # on MLX
    >>> exported.save_pretrained("exported")  # `mlx_model.json`, `mlx_weights.safetensors`, metadata and model config
    ```
    """

    export_format = ExportFormat.MLX
    config_class = MLXConfig
    program_prefix = "mlx_"
    program_suffix = ".json"
    # A JSON graph and safetensors weights, loading them runs no code
    requires_trust_remote_code = False

    required_packages = ["torch", "mlx"]
    tested_versions = {"torch": "2.13.0", "mlx": "0.32.5"}

    def __init__(self):
        super().__init__()
        # The MLX copy of each torch tensor the exports read, by storage: the components of one model (a generation
        # export's prefill and decode) share their weights instead of each holding a copy
        self._mlx_arrays: dict[tuple, tuple] = {}

    def export_program(
        self,
        model: PreTrainedModel,
        sample_inputs: MutableMapping[str, Any],
        config: MLXConfig,
    ) -> tuple[MLXProgram, ExportMetadata]:
        with apply_patches("mlx"):
            exported_program, metadata = super().export_program(model, sample_inputs, config=config)
        exported_program = exported_program.run_decompositions(_mlx_decompositions())
        state = {**exported_program.state_dict, **exported_program.constants}
        buffers = {
            spec.arg.name: state[spec.target]
            for spec in exported_program.graph_signature.input_specs
            if spec.target in state and isinstance(state[spec.target], torch.Tensor)
        }
        fuse_for_mlx(exported_program.graph, buffers)
        program, metadata.out_constants = _to_mlx_program(exported_program, self._mlx_arrays, self.source_model)
        return quantize_converted_model(program, sample_inputs, config), metadata

    @classmethod
    def save_program(cls, program: MLXProgram, path) -> None:
        path = Path(path)
        cls.save_programs({path.name: program}, path.parent)

    @classmethod
    def save_programs(cls, programs: dict[str, MLXProgram], directory: Path, save_weights: bool = True) -> None:
        """Each graph as JSON, and their tensors in one `mlx_weights.safetensors`: the model's weights once, by their
        names in the model (left to its checkpoint without `save_weights`, quantized ones too: loading quantizes them
        again, to the same values), and each graph's own constants."""
        arrays = {}
        for filename, program in programs.items():
            for key, name in _stored_names(program.graph, Path(filename).stem).items():
                if save_weights or key in program.graph["tensors"]:
                    arrays[name] = program.weights[key]
            (directory / filename).write_text(json.dumps(program.graph), encoding="utf-8")
        mx.save_safetensors(str(directory / WEIGHTS_FILE), arrays)

    @classmethod
    def save_mlxfn(cls, exported: ExportedModel, directory, prompt_lengths: Sequence[int] = ()) -> None:
        """Write each graph of `exported` as MLX's own `.mlxfn` (`mlx_<name>.mlxfn`), which MLX's C++ and Swift APIs run
        without Python. A graph whose sequence length is dynamic (a prompt graph) is traced once per length in
        `prompt_lengths`, every other size at the one it was traced with (a static cache's length too): a prompt is then
        padded up to one of them.
        Each takes the graph's inputs in order (`inputs` in its JSON) and, by name, the weights of the
        `mlx_weights.safetensors` that `save_pretrained` writes beside it. Our kernels are traced as the source of the
        GPU tracing them (CUDA's or Metal's): an `.mlxfn` for Apple devices is traced on one, or on the CPU."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, component in exported.components.items():
            program, stem = component.program, f"{cls.program_prefix}{name}"
            if not program.graph["compiled"]:
                raise NotImplementedError(
                    f"`{name}` reads values on the host (a data-dependent size, a loop), which a trace can't."
                )
            stored = _stored_names(program.graph, stem)
            weights = {name: program.weights[key] for key, name in stored.items()}
            graph = lower_graph(program.graph)

            def function(*arrays, graph=graph, stored=stored, **named):
                return run_graph(graph, {key: named[weight] for key, weight in stored.items()}, *arrays)

            with mx.exporter(str(directory / f"{stem}.mlxfn"), function) as exporter:
                for sizes in _trace_sizes(program.graph, prompt_lengths):
                    inputs = [
                        mx.zeros(_sizes(dims, sizes), dtype=mlx_dtype(dtype))
                        for dims, dtype in program.graph["input_specs"]
                    ]
                    exporter(*inputs, **weights)

    @classmethod
    def program_files(cls, filename: str) -> list[str]:
        """The `.json` graph and the tensors file of the export's graphs."""
        return [filename, WEIGHTS_FILE]

    @classmethod
    def optional_program_files(cls, filename: str) -> list[str]:
        """The graph's `.mlxfn`, where `save_mlxfn` wrote one."""
        return [f"{filename.removesuffix('.json')}.mlxfn"]

    @classmethod
    def load_program(cls, path) -> MLXProgram:
        path = Path(path)
        return cls.load_programs({path.name: path})[path.name]

    @classmethod
    def load_programs(cls, paths: dict[str, Path], load_model=None) -> dict[str, MLXProgram]:
        """The graphs, reading their tensors file once, and the model's weights it lacks from the model's checkpoint
        (`load_model`): the graphs share their arrays."""
        graphs = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
        arrays = mx.load(str(next(iter(paths.values())).parent / WEIGHTS_FILE))
        specs = {name: spec for graph in graphs.values() for name, *spec in graph["weights"].values()}
        quantized = {
            graph["weights"][key][0]: quantization
            for graph in graphs.values()
            for key, quantization in graph.get("quantized", {}).items()
        }
        # The model's weights to read: the quantized ones only where their quantized parts weren't saved
        specs = {
            name: spec
            for name, spec in specs.items()
            if name not in quantized or _quantized_name(name, quantized[name]) not in arrays
        }
        if missing := specs.keys() - arrays.keys():
            if load_model is None:
                raise ValueError(
                    f"This export saved no weights, and has no checkpoint to load {sorted(missing)} from."
                )
            arrays.update(_checkpoint_weights(load_model(next(iter(graphs.values()))["model_class"]), missing))
        for name, (shape, dtype) in specs.items():
            array = arrays[name]
            if list(array.shape) != shape or dtype_name(array.dtype) != dtype:
                raise ValueError(
                    f"`{name}` is {dtype_name(array.dtype)}{list(array.shape)}, but the export was traced with "
                    f"{dtype}{shape}: the checkpoint changed since."
                )
        for name, quantization in quantized.items():
            if (stored := _quantized_name(name, quantization)) not in arrays:
                parts = mx.quantize(arrays[name], **{key: quantization[key] for key in ("group_size", "bits", "mode")})
                mx.eval(parts)
                arrays.update({stored + suffix: part for suffix, part in zip(quantization["parts"], parts)})
        programs = {}
        for name, path in paths.items():
            stored = _stored_names(graphs[name], path.stem)
            weights = {weight: arrays[weight] for weight in stored.values()}
            mlxfn = path.with_suffix(".mlxfn")
            function = functools.partial(mx.import_function(str(mlxfn)), **weights) if mlxfn.exists() else None
            programs[name] = MLXProgram(
                graphs[name], {key: weights[weight] for key, weight in stored.items()}, function
            )
        return programs


def _stored_names(graph: dict, stem: str) -> dict[str, str]:
    """The name each of a graph's weights is stored under: its name in the model (with its format's, and its parts', for
    one `MLXQuantizer` quantized), or the graph's own (`<stem>.<name>`) for a constant the trace lifted."""
    names = {}
    for key, (name, *_) in graph["weights"].items():
        if (quantization := graph.get("quantized", {}).get(key)) is None:
            names[key] = name
        else:
            stored = _quantized_name(name, quantization)
            names.update({key + suffix: stored + suffix for suffix in quantization["parts"]})
    return {**names, **{key: f"{stem}.{name}" for key, name in graph["tensors"].items()}}


def _quantized_name(name: str, quantization: dict) -> str:
    """A quantized weight's name: its name in the model and its format (`.weight.affine4g64`)."""
    return f"{name}.{quantization['mode']}{quantization['bits']}g{quantization['group_size']}"


def _trace_sizes(graph: dict, prompt_lengths: Sequence[int]) -> list[dict[str, int]]:
    """The values of a graph's size symbols to trace it at: its sequence length (its inputs' second axis: ids,
    positions, embeddings) at each of `prompt_lengths`, the others at their traced values."""
    hints = graph["symbols"]
    lengths = {dims[1] for dims, _ in graph["input_specs"] if len(dims) > 1 and dims[1] in hints}
    if not lengths or not prompt_lengths:
        return [hints]
    return [{**hints, **dict.fromkeys(lengths, prompt_length)} for prompt_length in prompt_lengths]


def _sizes(dims: list, sizes: dict[str, int]) -> list[int]:
    import sympy

    return [dim if isinstance(dim, int) else int(sympy.sympify(dim).subs(sizes)) for dim in dims]


def _input_specs(graph: torch.fx.Graph, inputs: list[str]) -> tuple[list, dict[str, int]]:
    """Each input's `[sizes, dtype]`, a size symbolic in a dynamic export (`"s0"`), and each symbol's traced value."""
    values = {node.name: node.meta.get("val") for node in graph.nodes if node.op == "placeholder"}
    specs, symbols = [], {}
    for name in inputs:
        dims = []
        for dim in values[name].shape:
            expr = dim.node.expr if isinstance(dim, torch.SymInt) else None
            if expr is None or not expr.free_symbols:
                dims.append(int(dim))
                continue
            shape_env = dim.node.shape_env
            # `var_to_val` in older torch
            traced = getattr(shape_env, "backed_var_to_val", None) or shape_env.var_to_val
            for symbol in expr.free_symbols:
                if (value := traced.get(symbol)) is not None:
                    symbols[str(symbol)] = int(value)
            dims.append(str(expr))
        specs.append([dims, str(values[name].dtype).removeprefix("torch.")])
    return specs, symbols


def _checkpoint_weights(model: PreTrainedModel, names: set[str]) -> dict[str, mx.array]:
    """`model`'s tensors named `names` as MLX arrays, each copied once: on the CPU, the model's tensor then views it, so
    the two never both hold the weights."""
    tensors = {
        **dict(model.named_parameters(remove_duplicate=False)),
        **dict(model.named_buffers(remove_duplicate=False)),
    }
    return {name: _shared_mlx_array(tensors[name], {}) for name in names}


def _state_names(model: PreTrainedModel) -> dict[tuple, str]:
    """`model`'s tensors' names, by storage: the first name of tied weights."""
    names = {}
    for name, tensor in itertools.chain(
        model.named_parameters(remove_duplicate=False), model.named_buffers(remove_duplicate=False)
    ):
        names.setdefault(_tensor_key(tensor), name)
    return names


def _mlx_decompositions() -> dict:
    """The core ATen decompositions, keeping the ops MLX has: they map to its fused kernels (`mx.fast`) and matmuls,
    which their decompositions would lose."""
    aten = torch.ops.aten
    table = torch.export.default_decompositions()
    for op in (
        aten.scaled_dot_product_attention.default,
        aten.linear.default,
        aten.layer_norm.default,
        aten.rms_norm.default,
        aten.silu.default,
    ):
        table.pop(op, None)
    return table


def _encode(value) -> Any:
    """A node's argument as JSON: `{"__node__": name}` for another node's value, `{"__dtype__": name}` for a dtype,
    `{"__graph__": graph}` for a submodule (a loop's condition or body)."""
    if isinstance(value, torch.fx.Node):
        if value.op == "get_attr":
            return {"__graph__": _subgraph(getattr(value.graph.owning_module, value.target).graph)}
        return {"__node__": value.name}
    if isinstance(value, torch.dtype):
        return {"__dtype__": str(value).removeprefix("torch.")}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (torch.device, torch.layout, torch.memory_format)):
        # Placement and layout: MLX arrays have neither
        return None
    return value


def _target_name(target) -> str:
    if isinstance(target, torch._ops.OpOverload):
        return str(target)
    return f"{'operator' if target.__module__ == '_operator' else target.__module__}.{target.__name__}"


def _nodes(graph: torch.fx.Graph) -> list[dict]:
    return [
        {
            "name": node.name,
            "target": _target_name(node.target),
            "args": _encode(node.args),
            "kwargs": _encode(node.kwargs),
        }
        for node in graph.nodes
        if node.op == "call_function"
    ]


def _subgraph(graph: torch.fx.Graph) -> dict:
    """A submodule's graph, which takes all its inputs as arguments."""
    outputs = graph.output_node().args[0]
    return {
        "inputs": [node.name for node in graph.nodes if node.op == "placeholder"],
        "constants": {},
        "nodes": _nodes(graph),
        "outputs": [node.name for node in (outputs if isinstance(outputs, (list, tuple)) else [outputs])],
    }


def _tensor_key(tensor: torch.Tensor) -> tuple:
    return tensor.data_ptr(), tensor.dtype, tuple(tensor.shape), tensor.stride()


def _shared_mlx_array(tensor: torch.Tensor, mlx_arrays: dict[tuple, tuple]) -> mx.array:
    """The MLX copy of `tensor`, made once. A CPU tensor then reads it: its data becomes a view of the MLX array, so the
    model and its export share one copy of the weights."""
    if (cached := mlx_arrays.get(_tensor_key(tensor))) is not None:
        return cached[0]
    array = to_mlx(tensor)
    mx.eval(array)
    if tensor.device.type == "cpu":
        tensor.data = to_torch(array)
    # Keyed by the storage the tensor now has, and holding the tensor: no other tensor can take that address
    mlx_arrays[_tensor_key(tensor)] = (array, tensor)
    return array


def _to_mlx_program(
    exported_program: ExportedProgram, mlx_arrays: dict[tuple, tuple], source_model: PreTrainedModel | None = None
) -> tuple[MLXProgram, list]:
    """The program's graph and weights, and its non-tensor outputs as `[leaf index, value]`. The weights that are
    `source_model`'s tensors are named as it names them, to be loaded from its checkpoint; the others (constants the
    trace lifted) are the graph's own `tensors`.

    The graph returns the mutated inputs' new values (a `StaticCache` write), then the tensor outputs, as the program
    does: runners unflatten the outputs from the end."""
    from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

    signature = exported_program.graph_signature
    if any(spec.kind == OutputKind.BUFFER_MUTATION for spec in signature.output_specs):
        raise NotImplementedError("The MLX exporter can't export a model that mutates its own buffers yet.")
    graph = exported_program.graph
    modules = [
        module for module in exported_program.graph_module.modules() if isinstance(module, torch.fx.GraphModule)
    ]
    calls = [node for module in modules for node in module.graph.nodes if node.op == "call_function"]
    unsupported = sorted({_target_name(node.target) for node in calls} - set(MLX_OPS))
    if unsupported:
        raise NotImplementedError(f"The MLX exporter has no conversion for {unsupported}.")

    state = {**exported_program.state_dict, **exported_program.constants}
    weights, inputs, constants = {}, [], {}
    for spec in signature.input_specs:
        if spec.kind != InputKind.USER_INPUT:
            weights[spec.arg.name] = _shared_mlx_array(state[spec.target], mlx_arrays)
        elif isinstance(spec.arg, TensorArgument):
            inputs.append(spec.arg.name)
        else:
            # A non-tensor input the program was traced with as a constant
            constants[spec.arg.name] = spec.arg.value

    # Named once the weights are MLX arrays, which the model's CPU tensors now view
    names = _state_names(source_model) if source_model is not None else {}
    model_weights, tensors = {}, {}
    for spec in signature.input_specs:
        if spec.kind == InputKind.USER_INPUT:
            continue
        tensor = state[spec.target]
        if (name := names.get(_tensor_key(tensor))) is not None:
            model_weights[spec.arg.name] = [name, list(tensor.shape), str(tensor.dtype).removeprefix("torch.")]
        else:
            tensors[spec.arg.name] = spec.target

    input_specs, symbols = _input_specs(graph, inputs)

    output_args = graph.output_node().args[0]
    num_mutations = sum(spec.kind == OutputKind.USER_INPUT_MUTATION for spec in signature.output_specs)
    user_outputs = output_args[num_mutations:]
    outputs = [node.name for node in output_args[:num_mutations]]
    outputs += [node.name for node in user_outputs if isinstance(node, torch.fx.Node)]
    out_constants = [
        [index, value] for index, value in enumerate(user_outputs) if not isinstance(value, torch.fx.Node)
    ]

    program_graph = {
        "inputs": inputs,
        "constants": constants,
        "nodes": _nodes(graph),
        "outputs": outputs,
        # The model's tensors the graph reads, as `[name in the model, shape, dtype]`, and its other tensors' names
        "weights": model_weights,
        "tensors": tensors,
        "model_class": type(source_model).__name__ if source_model is not None else None,
        # Each input's `[sizes, dtype]` and its size symbols' traced values, which `.mlxfn` traces at
        "input_specs": input_specs,
        "symbols": symbols,
        # The input each of the first outputs is the new value of (the cache the graph writes)
        "mutations": [spec.target for spec in signature.output_specs if spec.kind == OutputKind.USER_INPUT_MUTATION],
        # Whether `mx.compile` can trace it: not when it reads values on the host, for a size that depends on them
        # (`.item()`, a boolean mask's selection) or a loop's condition
        "compiled": not any(
            free_unbacked_symbols(node.meta.get("val")) or node.target == torch.ops.higher_order.while_loop
            for node in calls
        ),
    }
    return MLXProgram(program_graph, weights), out_constants
