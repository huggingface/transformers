# Copyright 2026 The HuggingFace Team. All rights reserved.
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
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from huggingface_hub import split_torch_state_dict_into_shards

from ..utils import (
    SAFE_WEIGHTS_INDEX_NAME,
    SAFE_WEIGHTS_NAME,
    is_torch_available,
    is_torch_greater_or_equal,
    logging,
)
from .utils import (
    _check_distributed_checkpointing_available,
    _distributed_barrier,
    _get_torch_distributed_rank,
    _get_torch_distributed_world_size,
    _is_torch_distributed_initialized,
    is_dtensor,
)


if TYPE_CHECKING:
    from huggingface_hub import StateDictSplit

    from ...modeling_utils import PreTrainedModel
    from ..quantizers import HfQuantizer


logger = logging.get_logger(__name__)

if is_torch_available():
    import torch
    from safetensors.torch import save as safe_save
    from safetensors.torch import save_file as safe_save_file
    from torch.utils._pytree import tree_map

    from ..core_model_loading import _revert_weight_conversion_per_transform, revert_weight_conversion

if _check_distributed_checkpointing_available():
    from torch.distributed.tensor import Shard
    from torch.distributed.tensor.placement_types import _StridedShard


_MIN_CAPPED_FILE_BYTES = 2**30


def _redistribute_state_dict(state_dict, reference_state_dict: dict | None = None):
    """
    The DTensor hooks used by DCP to save/load a state dict are broken for `_StridedShard` placements.

    Example:
        Context:
            - Global tensor: [10, 11, 12, 13, 14, 15, 16, 17]
            - Placement: _StridedShard(dim=0, split_factor=2)
            - Mesh size:    2
            - Rank 0 local: [10, 11, 14, 15]

        Torch DCP machinery uses DTensor hooks (`__create_write_items__`, `__create_chunk_list__`, and
        `__get_tensor_shard__`) to save/load a state dict.

        The issue is that they expose the local storage as a single contiguous region, which would be saved
        as a single chunk:
        ```
            __create_write_items__:
                [WriteItem(name="weight", global_shape=[8], offset=[0], size=[4])]

            __create_chunk_list__:
                [ChunkStorageMetadata(offsets=[0], sizes=[4])]

            __get_tensor_shard__(MetadataIndex("weight", offset=[0])):
                [10, 11, 14, 15]
        ```
        While the data is correct, the chunk metadata is misleading because it implies that the local storage
        corresponds to a single contiguous region of the global tensor, which is not the case.

        The hooks should expose the local storage as two disjoint regions, which should be saved as two chunks:
        ```
            __create_write_items__:
                [WriteItem(name="weight", global_shape=[8], offset=[0], size=[2]),
                 WriteItem(name="weight", global_shape=[8], offset=[4], size=[2])]
            __create_chunk_list__:
                [ChunkStorageMetadata(offsets=[0], sizes=[2]),
                 ChunkStorageMetadata(offsets=[4], sizes=[2])]
            __get_tensor_shard__(MetadataIndex("weight", offset=[0])):
                [10, 11]
            __get_tensor_shard__(MetadataIndex("weight", offset=[4])):
                [14, 15]
        ```

        A solution would be to fix this machinary in PyTorch or by extending the DCP API to support it.
        Until then, one workaround is to redistribute the DTensors with `_StridedShard` placements to equivalent
        `Shard` placements before saving the state dict.

    If `reference_state_dict` is given, the DTensors are instead redistributed back to the placements of the matching
    DTensors in `reference_state_dict`, which undoes a previous call (e.g. after loading).
    """
    if not _check_distributed_checkpointing_available():
        raise OSError("Distributed checkpointing requires `torch>=2.8` with `torch.distributed` available.")

    def redistribute(value, reference=None):
        if not is_dtensor(value):
            return value
        if reference is not None:
            placements = reference.placements
        else:
            placements = tuple(Shard(p.dim) if isinstance(p, _StridedShard) else p for p in value.placements)
        if placements == value.placements:
            return value
        return value.redistribute(placements=placements)

    # tree_map allows to map a function on arbitrarily nested structures.
    if reference_state_dict is None:
        return tree_map(redistribute, state_dict)
    return tree_map(redistribute, state_dict, reference_state_dict)


def _save_model_checkpoint_distributed(model, checkpoint_dir: str | os.PathLike) -> None:
    """Save rank-local model shards as safetensors with DCP."""
    if not _check_distributed_checkpointing_available():
        raise OSError("Distributed checkpointing requires `torch>=2.8` with `torch.distributed` available.")

    # Import here because otherwise it emits a warning every time it's imported on some hardware - this keeps the warning from
    # being emitted if the function is not used
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageWriter
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    # DCP describes each DTensor as one rectangular chunk, which cannot represent strided shards.
    # We redistribute any strided shards to contiguous shards so DCP can write them out.
    # Sub-optimal compared to a future DCP that can write strided shards directly, but works for now.
    state_dict = _redistribute_state_dict(get_model_state_dict(model))

    writer = HuggingFaceStorageWriter(
        path=checkpoint_dir,
        save_distributed=True,
        enable_consolidation=False,
    )
    dcp.save(state_dict, storage_writer=writer)

    # All ranks wait until the checkpoint is ready for loading or consolidation.
    _distributed_barrier()


_STAGING_BUFFER_BYTES = 32 * 2**20  # 32 MiB
_MAX_PENDING_WRITE_BYTES = 2**30  # 1 GiB


@lru_cache
def _safetensors_dtype(dtype: torch.dtype) -> str:
    # Serialize an empty tensor to read the dtype name safetensors uses, rather than relying on its private tables.
    data = safe_save({"tensor": torch.empty(0, dtype=dtype)})
    header_size = int.from_bytes(data[:8], "little")
    return json.loads(data[8 : 8 + header_size])["tensor"]["dtype"]


def _plan_safetensors_files(
    filename_to_tensors: dict[str, list[str]], tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None
) -> tuple[dict[str, bytes], dict[str, tuple[str, int]]]:
    """
    Build the header of every safetensors file from meta `tensors`, and the location (file and absolute
    byte offset) of every tensor. Like `safetensors`, larger dtypes come first so that every tensor is aligned on its dtype.
    """
    headers, locations = {}, {}
    for filename, names in filename_to_tensors.items():
        names = sorted(names, key=lambda name: (-tensors[name].element_size(), name))
        header = {"__metadata__": metadata} if metadata else {}
        offsets, offset = {}, 0
        for name in names:
            tensor = tensors[name]
            header[name] = {
                "dtype": _safetensors_dtype(tensor.dtype),
                "shape": list(tensor.shape),
                "data_offsets": [offset, offset + tensor.nbytes],
            }
            offsets[name] = offset
            offset += tensor.nbytes
        header = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # The data starts on an 8-byte boundary, as in files written by `safetensors`.
        header += b" " * (-len(header) % 8)
        header = len(header).to_bytes(8, "little") + header
        headers[filename] = header
        locations.update({name: (filename, len(header) + tensor_offset) for name, tensor_offset in offsets.items()})
    return headers, locations


def _write_at(fd: int, data: memoryview, offset: int) -> None:
    # Each file descriptor is only used by one thread, so seeking then writing is safe and also works on Windows.
    os.lseek(fd, offset, os.SEEK_SET)
    while data:
        data = data[os.write(fd, data) :]


def _create_safetensors_file(path: str, header: bytes) -> int:
    """Create the file with its header, and return it open for writing the tensors at their planned offsets."""
    # `O_BINARY` only exists, and is needed, on Windows.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o666)
    try:
        _write_at(fd, memoryview(header), 0)
    except BaseException:
        os.close(fd)
        raise
    return fd


class _SafetensorsWriter:
    """Write tensors to their assigned offsets in safetensors files on a background thread.

    For asynchronous device-to-CPU copies, the writer alternates between two pinned buffers
    so it can write one chunk while the next is being copied. Call `close()` to wait for
    pending writes and close the files.
    """

    def __init__(
        self,
        fds: dict[str, int],
        locations: dict[str, tuple[str, int]],
        device: torch.device,
        buffer_size: int | None = None,
        max_pending_bytes: int = _MAX_PENDING_WRITE_BYTES,
    ):
        self._fds = fds
        self._locations = locations
        self.buffer_size = _STAGING_BUFFER_BYTES if buffer_size is None else buffer_size
        self.max_pending_bytes = max_pending_bytes

        self._buffers = self._stream = None
        if fds and device.type != "cpu" and is_torch_greater_or_equal("2.7"):
            self._stream = torch.Stream(device=device)
            self._buffers = [torch.empty(self.buffer_size, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="safetensors-writer")
        self._pending = deque()
        self._pending_bytes = 0

    def submit(self, name: str, tensor: torch.Tensor) -> None:
        if name not in self._locations:
            raise ValueError(f"Tensor {name} is not in the locations mapping.")

        while self._pending and self._pending_bytes + tensor.nbytes > self.max_pending_bytes:
            pending_future, pending_size = self._pending.popleft()
            pending_future.result()
            self._pending_bytes -= pending_size

        produced = None
        if tensor.device.type != "cpu":
            if self._stream is None:
                tensor = tensor.cpu()
            else:
                # To make sure the tensor being written has been produced properly,
                # we record an event on the current stream of the tensor's device.
                # The writer thread will wait for this event to start copying the tensor
                # to CPU.
                produced = torch.Event(device=tensor.device)
                current_stream = torch.get_device_module(tensor.device).current_stream(tensor.device)
                produced.record(current_stream)

        future = self._pool.submit(self._move_and_write, name, tensor, produced)
        self._pending.append((future, tensor.nbytes))
        self._pending_bytes += tensor.nbytes

    def close(self) -> None:
        try:
            self._pool.shutdown(wait=True)
            for future, _ in self._pending:
                future.result()
        finally:
            for fd in self._fds.values():
                os.close(fd)

    def _move_and_write(self, name: str, tensor: torch.Tensor, produced: torch.Event | None) -> None:
        with torch.no_grad():
            if produced is None:
                filename, offset = self._locations[name]
                tensor = tensor.contiguous().reshape(-1).view(torch.uint8)
                _write_at(self._fds[filename], memoryview(tensor.numpy()), offset)
                return

            previous = None
            with self._stream:
                self._stream.wait_event(produced)
                data = tensor.contiguous().reshape(-1).view(torch.uint8)
                data = data.split(self.buffer_size)

                for index, chunk in enumerate(data):
                    buffer = self._buffers[index % 2][: chunk.numel()]
                    buffer.copy_(chunk, non_blocking=True)
                    ready = torch.Event(device=tensor.device)
                    ready.record()

                    if previous is not None:
                        previous_buffer, previous_event, previous_local_offset = previous
                        previous_event.synchronize()
                        filename, offset = self._locations[name]
                        _write_at(
                            self._fds[filename], memoryview(previous_buffer.numpy()), offset + previous_local_offset
                        )
                    previous = (buffer, ready, index * self.buffer_size)
                if previous is not None:
                    previous_buffer, previous_event, previous_local_offset = previous
                    previous_event.synchronize()
                    filename, offset = self._locations[name]
                    _write_at(self._fds[filename], memoryview(previous_buffer.numpy()), offset + previous_local_offset)


def _interleave_output_files(groups, weight_map, world_size):
    """Order one group per rank per round, preferring distinct files and then larger groups."""
    groups = sorted(groups, key=lambda group: sum(tensor.nbytes for tensor in group[1].values()), reverse=True)
    pending = defaultdict(deque)
    for index, (_, outputs) in enumerate(groups):
        files = frozenset(weight_map[name] for name in outputs)
        pending[files].append(index)

    ordered = []
    file_uses = Counter()

    def priority(files):
        # For a group spanning several files, consider its busiest file this round.
        busiest = max((file_uses[filename] for filename in files), default=0)
        return busiest, pending[files][0]

    while pending:
        if len(ordered) % world_size == 0:
            file_uses.clear()
        files = min(pending, key=priority)
        ordered.append(groups[pending[files].popleft()])
        file_uses.update(files)
        if not pending[files]:
            del pending[files]
    return ordered


def save_sharded_state_dict(
    model,
    state_dict: dict[str, torch.Tensor],
    save_directory: str | os.PathLike,
    *,
    filename_pattern: str,
    max_shard_size: int | str,
    metadata: dict[str, str],
    save_original_format: bool,
) -> tuple[StateDictSplit, dict[str, str]]:
    """
    Write a sharded `state_dict` as regular safetensors files. Every rank must call this function.

    1. Each rank uses meta tensors to plan which output weights go in each file. When `save_original_format=True`,
       the plan accounts for the weights produced by reversing each conversion.
    2. Assign one conversion group per rank per round, preferring distinct files and then larger groups.
    3. All ranks gather each group in the same order. Its assigned rank reverts the conversion if needed
       and submits all outputs to its background writer, even when they span multiple files.

    Returns the shard plan and a mapping from output weight names to filenames.
    """

    if not _is_torch_distributed_initialized():
        raise ValueError(
            "Saving a TP- or FSDP-sharded model requires torch.distributed to be initialized. "
            "Call save_pretrained from every rank after init_process_group."
        )
    rank = _get_torch_distributed_rank()
    world_size = _get_torch_distributed_world_size()

    def to_meta(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Returns a new state dict with the same keys and tensors with same shapes and dtypes on the meta device"""
        return {
            name: torch.empty(tensor.shape, dtype=tensor.dtype, device="meta") for name, tensor in state_dict.items()
        }

    def revert(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Revert the weight conversions for a group of tensors, if needed"""
        return revert_weight_conversion(model, tensors) if save_original_format else tensors

    meta_state_dict = to_meta(state_dict)

    # Compute how each weight in the current state dict is potentially transformers
    # to other weights in the state dict to save.
    if save_original_format:
        groups = _revert_weight_conversion_per_transform(model, meta_state_dict)
    else:
        groups = [([name], {name: tensor}) for name, tensor in meta_state_dict.items()]

    # Flatten output_groups to a single dict of name -> tensor, it is the state dict to save.
    meta_state_dict_to_save = {}
    for _, output_tensors in groups:
        meta_state_dict_to_save.update(to_meta(output_tensors))

    state_dict_split = split_torch_state_dict_into_shards(
        meta_state_dict_to_save, filename_pattern=filename_pattern, max_shard_size=max_shard_size
    )
    weight_map = state_dict_split.tensor_to_filename
    headers, locations = _plan_safetensors_files(
        state_dict_split.filename_to_tensors, meta_state_dict_to_save, metadata
    )

    groups = _interleave_output_files(groups, weight_map, world_size)

    # Every file is created with its header before any rank writes into it.
    fds = {
        filename: _create_safetensors_file(os.path.join(save_directory, filename), header)
        for index, (filename, header) in enumerate(headers.items())
        if index % world_size == rank
    }
    _distributed_barrier()
    for _, outputs in groups[rank::world_size]:
        for filename in {weight_map[name] for name in outputs} - fds.keys():
            fds[filename] = os.open(os.path.join(save_directory, filename), os.O_WRONLY | getattr(os, "O_BINARY", 0))
    device = next((tensor.device for tensor in state_dict.values()), torch.device("cpu"))
    writer = _SafetensorsWriter(fds, locations, device)
    try:
        with torch.no_grad():
            for index, (input_names, _) in enumerate(groups):
                owns_output = index % world_size == rank
                tensors = {}
                for name in input_names:
                    tensor = state_dict[name]
                    # Collective: every rank must gather, even if it does not own the group.
                    if is_dtensor(tensor):
                        tensor = tensor.full_tensor()
                    if owns_output:
                        tensors[name] = tensor.detach()
                    del tensor
                if not owns_output:
                    continue
                outputs = revert(tensors)
                for name, tensor in outputs.items():
                    writer.submit(name, tensor)
                del tensors, outputs
    finally:
        writer.close()

    # The files are only complete once every rank is done writing.
    _distributed_barrier()
    return state_dict_split, weight_map


def consolidate_distributed_checkpoint(
    checkpoint_dir: str | os.PathLike,
    output_dir: str | os.PathLike | None = None,
    max_shard_size: int | str = "50GB",
    model: PreTrainedModel = None,
    num_workers: int | None = None,
) -> None:
    """
    Merge the rank-local safetensors files of a distributed checkpoint into regular safetensors files of at most
    `max_shard_size` each, like `save_pretrained` writes them. Call it from a single process, or
    from every rank of an initialized process group: file `i` is then written by rank `i % world_size`.

    `model` is the model the checkpoint was saved from: its weight conversions are reverted and its tied weights
    are dropped. Without it, the tensors are written as they are stored, which might not be the expected format.

    Each process writes its files in parallel with `num_workers` threads, one per file by default. Each thread holds
    one file in CPU memory, so the memory used per process is about `num_workers * max_shard_size`.
    """
    if not _check_distributed_checkpointing_available() or not is_torch_greater_or_equal("2.9"):
        raise OSError(
            "Consolidating a distributed checkpoint requires `torch>=2.9` with `torch.distributed` available."
        )

    # Import here because otherwise it emits a warning every time it's imported on some hardware
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystem
    from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader

    from ..modeling_utils import remove_tied_weights_from_state_dict

    if output_dir is None:
        output_dir = checkpoint_dir
    in_place = os.path.realpath(checkpoint_dir) == os.path.realpath(output_dir)
    weights_stem = re.escape(SAFE_WEIGHTS_NAME.removesuffix(".safetensors"))
    model_file_pattern = re.compile(rf"{weights_stem}(?:-\d{{5,}}-of-\d{{5,}})?\.safetensors")

    class ConsolidationInputFileSystem(FileSystem):
        def ls(self, path: str | os.PathLike) -> list[str]:
            # In-place consolidation leaves the rank-local DCP shards beside the regular model files.
            return [file for file in super().ls(path) if not model_file_pattern.fullmatch(os.path.basename(file))]

    def checkpoint_reader() -> HuggingFaceStorageReader:
        reader = HuggingFaceStorageReader(str(checkpoint_dir))
        if in_place:
            reader.fs = ConsolidationInputFileSystem()
        return reader

    if model is None:
        logger.warning(
            "No `model` was given to `consolidate_distributed_checkpoint`: the weight conversions are not reverted, so "
            "the consolidated checkpoint might not be in the expected format. Pass the model the checkpoint was saved "
            "from to get the original format."
        )

    # Plan on the tensors in their final save format. All inputs to a reverse conversion must be loaded together.
    meta_state_dict = {
        name: torch.empty(entry.size, dtype=entry.properties.dtype, device="meta")
        for name, entry in checkpoint_reader().read_metadata().state_dict_metadata.items()
    }
    if model is not None:
        meta_state_dict = remove_tied_weights_from_state_dict(meta_state_dict, model)
        groups = _revert_weight_conversion_per_transform(model, meta_state_dict)
    else:
        groups = [([name], {name: tensor}) for name, tensor in meta_state_dict.items()]
    inputs_by_output = {name: input_names for input_names, outputs in groups for name in outputs}
    # Independent meta tensors give each output its own storage for shard sizing.
    output_tensors = {
        name: torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
        for _, outputs in groups
        for name, tensor in outputs.items()
    }
    state_dict_split = split_torch_state_dict_into_shards(
        output_tensors,
        filename_pattern=SAFE_WEIGHTS_NAME.replace(".safetensors", "{suffix}.safetensors"),
        max_shard_size=max_shard_size,
    )

    def write_file(path: str, output_names: list[str]) -> None:
        input_names = dict.fromkeys(name for output in output_names for name in inputs_by_output[output])
        tensors = {
            name: torch.empty(meta_state_dict[name].shape, dtype=meta_state_dict[name].dtype, device="cpu")
            for name in input_names
        }
        # Each worker uses its own reader, since readers keep state.
        dcp.load(tensors, storage_reader=checkpoint_reader(), no_dist=True)
        if model is not None:
            tensors = revert_weight_conversion(model, tensors)
        # A conversion can produce outputs for more than one shard.
        shard = {name: tensors[name].contiguous() for name in output_names}
        safe_save_file(shard, path, metadata={"format": "pt"})

    rank, world_size = 0, 1
    if _is_torch_distributed_initialized():
        rank, world_size = _get_torch_distributed_rank(), _get_torch_distributed_world_size()
    files = state_dict_split.filename_to_tensors
    owned_files = list(files.items())[rank::world_size]

    os.makedirs(output_dir, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging_dir:
        if owned_files:
            with ThreadPoolExecutor(max_workers=num_workers or len(owned_files)) as pool:
                futures = [
                    pool.submit(write_file, os.path.join(staging_dir, filename), names)
                    for filename, names in owned_files
                ]
                # `result()` raises the exception of a failed file.
                for future in futures:
                    future.result()

        # Keep the existing checkpoint until all ranks have finished writing the new files.
        _distributed_barrier()
        for filename, _ in owned_files:
            os.replace(os.path.join(staging_dir, filename), os.path.join(output_dir, filename))
        _distributed_barrier()

    if rank == 0:
        index_path = os.path.join(output_dir, SAFE_WEIGHTS_INDEX_NAME)
        if state_dict_split.is_sharded:
            index = {"metadata": state_dict_split.metadata, "weight_map": state_dict_split.tensor_to_filename}
            with open(index_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
        elif os.path.isfile(index_path):
            os.remove(index_path)

        # Remove the weights files of a previous save: a stale `model.safetensors` takes precedence over a new
        # sharded checkpoint when loading.
        for name in os.listdir(output_dir):
            if model_file_pattern.fullmatch(name) and name not in files:
                os.remove(os.path.join(output_dir, name))

    _distributed_barrier()


def is_sharded_checkpoint(checkpoint_dir: str | os.PathLike) -> bool:
    """Return True if the checkpoint directory contains sharded safetensors files."""
    pattern = r"^shard-[0-9]{5}-model-[0-9]{5}-of-[0-9]{5}\.safetensors$"
    if not os.path.isdir(checkpoint_dir):
        return False
    return any(re.match(pattern, name) for name in os.listdir(checkpoint_dir))


def _load_model_checkpoint_distributed(model, checkpoint_dir: str | os.PathLike, strict: bool = True) -> None:
    """Load rank-local DCP files from checkpoint_dir into an initialized model, preserving its mesh and placements."""
    if not _check_distributed_checkpointing_available():
        raise OSError("Distributed checkpointing requires `torch>=2.8` with `torch.distributed` available.")

    # Import here because otherwise it emits a warning every time it's imported on some hardware - this keeps the warning from
    # being emitted if the function is not used
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict

    reader = HuggingFaceStorageReader(str(checkpoint_dir))

    original_state = get_model_state_dict(model)
    if any(value.is_meta for value in original_state.values() if isinstance(value, torch.Tensor)):
        raise ValueError("Materialize the model's tensors before loading a distributed checkpoint.")
    state = _redistribute_state_dict(original_state)
    # `allow_partial_load=False` (i.e. strict) raises if a key in `state` (the model's own params) has no
    # matching entry in the checkpoint, checkpoint keys absent from `state` are always silently ignored.
    dcp.load(state, storage_reader=reader, planner=DefaultLoadPlanner(allow_partial_load=not strict))
    state = _redistribute_state_dict(state, reference_state_dict=original_state)
    set_model_state_dict(model, state)


def save_optimizer_distributed(model, optimizer, checkpoint_dir: str) -> None:
    """Save optimizer state via DCP. All ranks must call."""
    if not _check_distributed_checkpointing_available():
        raise OSError("Distributed checkpointing requires `torch>=2.8` with `torch.distributed` available.")

    # Import here because otherwise it emits a warning every time it's imported on some hardware - this keeps the warning from
    # being emitted if the function is not used
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

    # Flatten optimizer state and group options into fully qualified name entries.
    # A mesh change can alter which parameters are DTensors and therefore how optimizer groups are constructed, fully
    # qualified name keys make the checkpoint independent of grouping.
    options = StateDictOptions(flatten_optimizer_state_dict=True)
    optimizer_state_dict = _redistribute_state_dict(get_optimizer_state_dict(model, optimizer, options=options))
    dcp.save({"optimizer": optimizer_state_dict}, checkpoint_id=checkpoint_dir)


def load_optimizer_distributed(model, optimizer, checkpoint_dir: str) -> None:
    """Load optimizer state from a DCP directory."""
    if not _check_distributed_checkpointing_available():
        raise OSError("Distributed checkpointing requires `torch>=2.8` with `torch.distributed` available.")

    # Import here because otherwise it emits a warning every time it's imported on some hardware - this keeps the warning from
    # being emitted if the function is not used
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
        set_optimizer_state_dict,
    )

    # Use the same fully qualified name keys format as for saving so PyTorch can map the checkpoint into the destination
    # optimizer's current groups, even when a mesh change has altered their structure.
    options = StateDictOptions(flatten_optimizer_state_dict=True)
    optimizer_state_dict = get_optimizer_state_dict(model, optimizer, options=options)
    checkpoint_state_dict = _redistribute_state_dict(optimizer_state_dict)
    dcp.load({"optimizer": checkpoint_state_dict}, checkpoint_id=checkpoint_dir)
    optimizer_state_dict = _redistribute_state_dict(checkpoint_state_dict, reference_state_dict=optimizer_state_dict)
    set_optimizer_state_dict(model, optimizer, optimizer_state_dict)


def get_distributed_checkpoint_dir(
    pretrained_model_name_or_path: str | os.PathLike | None,
    subfolder: str,
    gguf_file: str | None,
    state_dict: dict | None,
) -> str | os.PathLike | None:
    if pretrained_model_name_or_path is None or gguf_file is not None or state_dict is not None:
        return None

    candidate_dir = os.path.join(pretrained_model_name_or_path, subfolder)
    if is_sharded_checkpoint(candidate_dir):
        return candidate_dir
    return None


def _get_resolved_distributed_checkpoint_files(
    distributed_checkpoint_dir: str | os.PathLike,
    hf_quantizer: HfQuantizer | None = None,
) -> list[str]:
    if not _check_distributed_checkpointing_available():
        raise OSError("Loading a distributed checkpoint requires torch>=2.8.")
    if hf_quantizer is not None:
        raise ValueError("Quantization is not supported when loading a distributed checkpoint.")
    return sorted(
        os.path.join(distributed_checkpoint_dir, name)
        for name in os.listdir(distributed_checkpoint_dir)
        if name.endswith(".safetensors")
    )
