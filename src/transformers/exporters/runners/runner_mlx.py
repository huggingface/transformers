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
"""Runs an MLX export: its graph rebuilt as MLX ops on every call, compiled once per input shape. Sizes are read from the
arrays the call gets, so one export runs on any shape its graph allows."""

from __future__ import annotations

from typing import Any

from ...utils.import_utils import is_mlx_available, is_torch_available
from ..decompose import PREFILL_GRAPH
from ..metadata import ExportMetadata, load_treespec
from ..mlx_ops import MLXProgram, lower_graph, run_graph, to_mlx, to_placeholder, to_torch
from .base import ModelRunner


if is_torch_available():
    import torch

if is_mlx_available():
    import mlx.core as mx


class MLXModelRunner(ModelRunner):
    """Runs an [`MLXProgram`] on its tensor inputs flattened as `torch.export` traced them, compiled by `mx.compile`
    once per input shape. Outputs are torch views of MLX's memory.

    While `generate` runs, the runner keeps the cache as its own state, as mlx-lm does: the arrays the graph updates
    (`program.graph["mutations"]`) stay in MLX from one step to the next, where nothing else holds them, so MLX writes
    them in place, and `generate` keeps its own cache object, whose lengths it advances itself."""

    def __init__(self, program: MLXProgram, metadata: ExportMetadata, device=None):
        super().__init__(metadata)
        self.in_spec = load_treespec(metadata.in_spec)
        # As mlx-lm generates: on a stream of its own, which other MLX work never queues behind, and on a Mac with the
        # weights wired, so they stay in GPU memory between steps
        self.stream = mx.new_stream(device or mx.default_device())
        self.output_device = self.device
        if mx.metal.is_available():
            mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
        # Each distinct output computed and converted once: a mutated cache is also returned in the cache
        names = program.graph["outputs"]
        outputs = list(dict.fromkeys(names))
        self.output_positions = [outputs.index(name) for name in names]
        # The inputs the graph updates (the cache), each with the position of its new value among the outputs, which
        # come first in the program's
        inputs = program.graph["inputs"]
        self.state_positions = {
            inputs.index(name): outputs.index(names[index])
            for index, name in enumerate(program.graph.get("mutations", []))
        }
        self.state: dict[int, mx.array] = {}
        # Switched on by `sample` for its loop: a call then queues the graph instead of waiting for it, and returns
        # placeholders of its outputs, which the next call takes back as they are
        self.lazy = False
        graph, weights = lower_graph({**program.graph, "outputs": outputs}), program.weights
        self.function = lambda *arrays: run_graph(graph, weights, *arrays)
        if graph["compiled"]:
            self.function = mx.compile(self.function)

    @property
    def device(self) -> torch.device:
        """Where the outputs come back, as views of MLX's memory: the device the model was exported from, so that
        `generate` runs as it would on the model (its tensors, its cache). MPS, which can't view MLX's memory, and a
        device this machine lacks give the CPU, which Apple Silicon's GPU shares."""
        device = torch.device(self.metadata.export_device or "cpu")
        return device if device.type == "cuda" and torch.cuda.is_available() else torch.device("cpu")

    @property
    def stateful(self) -> bool:
        return bool(self.state_positions)

    @classmethod
    def from_program(cls, program: MLXProgram, metadata: ExportMetadata, device=None) -> MLXModelRunner:
        """`device` is MLX's: `"gpu"`, `"cpu"`, or `None` for its default (the GPU where there is one)."""
        return cls(program, metadata, None if device is None else mx.Device(getattr(mx, str(device))))

    def reset_state(self) -> None:
        """Start the cache over, from the one the next call passes."""
        self.state = {}

    def load_state(self, other: MLXModelRunner) -> None:
        """Take over the cache `other` holds: the one a prompt graph left, for the decode graph to continue from."""
        self.state = dict(other.state)

    def reorder_state(self, beam_idx: torch.Tensor) -> None:
        """Beam search's reorder of the cache, along its batch axis (its lengths have none)."""
        rows = to_mlx(beam_idx)
        self.state = {
            index: mx.take(array, rows, axis=0) if array.ndim > 0 and array.shape[0] == rows.size else array
            for index, array in self.state.items()
        }

    def __call__(self, share_inputs: bool = True, share_outputs: bool = False, **kwargs) -> Any:
        """`share_outputs`, which `generate` passes, keeps the cache as state: the call reads it from the last one's
        instead of from the cache passed, which keeps its old values, and returns that cache as it got it."""
        leaves = torch.fx._pytree.tree_flatten_spec(((), {**self.metadata.in_constants, **kwargs}), self.in_spec)
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        state, self.state = self.state if share_outputs else {}, {}
        if self.output_device.type == "cuda":
            # The views of MLX's arrays it reads back, which torch may still be writing
            torch.cuda.current_stream(self.output_device).synchronize()
        arrays = [state.pop(index) if index in state else to_mlx(tensor) for index, tensor in enumerate(tensors)]
        with mx.stream(self.stream):
            outputs = self.function(*arrays)
            # Held by the graph alone from here on, the cache is written in place
            del arrays
            if share_outputs:
                self.state = {index: outputs[position] for index, position in self.state_positions.items()}
                stale = {position: tensors[index] for index, position in self.state_positions.items()}
            else:
                stale = {}
            if self.lazy:
                mx.async_eval(outputs)
            else:
                mx.eval(outputs)
            convert = to_placeholder if self.lazy else lambda output: to_torch(output, self.output_device)
            outputs_torch = [
                stale[position] if position in stale else convert(output) for position, output in enumerate(outputs)
            ]
        result = self.unflatten([outputs_torch[position] for position in self.output_positions])
        # A cache written in place throughout is the loop's own. One that also returns new tensors (a growing cache's
        # keys beside LFM2's conv states written in place) is the graph's, holding the loop's tensors for the rest.
        if share_outputs and kwargs.get("cache") is not None and "cache" in result:
            in_place = {id(tensor) for tensor in stale.values()}
            if all(id(leaf) in in_place for leaf in torch.utils._pytree.tree_leaves(result["cache"])):
                result["cache"] = kwargs["cache"]
        return result

    @staticmethod
    def can_sample(logits_processor, generation_config, synced_gpus, kwargs) -> bool:
        """Whether `sample` runs this `generate` call: not with scores processed or returned, nor with a cache passed in
        (whose tensors its steps would leave as placeholders)."""
        passed_cache = getattr(kwargs.get("cache"), "_is_user_defined", False)
        return not (logits_processor or generation_config.return_dict_in_generate or synced_gpus or passed_cache)

    def sample(self, model, input_ids, stopping_criteria, generation_config, streamer, kwargs) -> torch.LongTensor:
        """[`~GenerationMixin._sample`] for `model`, whose decode graph this runs, as mlx-lm generates: each token is
        picked in MLX, and the step after it is queued before the token is read, so the host's work for a token (reading
        it, the stopping criteria, the next step's inputs) runs while MLX computes the next one."""
        import numpy as np

        do_sample = generation_config.do_sample
        if do_sample:
            mx.random.seed(int(torch.randint(2**31 - 1, ())))
        has_eos = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
        unfinished = torch.ones(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        def advance(outputs, kwargs):
            return model._update_model_kwargs_for_generation(
                outputs, kwargs, is_encoder_decoder=model.config.is_encoder_decoder
            )

        # The text graphs only: a multimodal prompt's encoders return what torch reads
        runners = [runner for runner in (self, model.runners.get(PREFILL_GRAPH)) if runner is not None]
        for runner in runners:
            runner.lazy = True
        try:
            outputs = model._prefill(input_ids, generation_config, kwargs)
            kwargs = advance(outputs, kwargs)
            token = self._pick(outputs, do_sample)
            while token is not None:
                following = None
                if input_ids.shape[-1] + 1 < stopping_criteria.max_length:
                    outputs = self._queue_step(model, input_ids, token, kwargs)
                    kwargs = advance(outputs, kwargs)
                    following = self._pick(outputs, do_sample)
                tokens = torch.from_numpy(np.array(token)).to(input_ids.device)
                if has_eos:
                    tokens = torch.where(unfinished, tokens, generation_config._pad_token_tensor)
                input_ids = torch.cat([input_ids, tokens[:, None]], dim=-1)
                if streamer is not None:
                    streamer.put(tokens.cpu())
                unfinished &= ~stopping_criteria(input_ids, None)
                token = following if unfinished.any() else None
        finally:
            for runner in runners:
                runner.lazy = False
        if streamer is not None:
            streamer.end()
        return input_ids

    @staticmethod
    def _queue_step(model, input_ids, token: mx.array, kwargs: dict) -> Any:
        """Queue `model`'s step after `token`, still being computed, on `generate`'s own inputs: they only take lengths
        from the ids, so `token`'s place holds a stand-in, and the text the graph reads is `token` itself."""
        from ..generation import _text_name

        ids = torch.cat([input_ids, input_ids[:, -1:]], dim=-1)
        model_inputs = model.prepare_inputs_for_generation(ids, next_sequence_length=1, **kwargs)
        text = _text_name(model_inputs)
        model_inputs[text] = torch.zeros_like(model_inputs[text])
        model_inputs[text]._mlx_array = token[:, None]
        return model(**model_inputs)

    def _pick(self, outputs, do_sample: bool) -> mx.array:
        """The next token from `outputs`' logits, queued: greedy, or drawn from MLX's generator, which torch's seeds."""
        with mx.stream(self.stream):
            logits = to_mlx(outputs.logits)[:, -1].astype(mx.float32)
            token = mx.random.categorical(logits) if do_sample else mx.argmax(logits, axis=-1)
            token = token.astype(mx.int64)
        mx.async_eval(token)
        return token
