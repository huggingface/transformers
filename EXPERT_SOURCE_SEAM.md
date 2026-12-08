# Expert-source disk-read seam for safetensors fast reads (for @LucGeorges)

Goal: one pluggable byte-mover behind `ExpertsOffloadStore` so a Rust reader (O_DIRECT /
io_uring on Linux, F_NOCACHE on macOS, all GIL-released) drops in without touching the
scheduling / slot-cache / MPS-event logic. Revives #50717's `expert_source` plug point, but
shaped to how the current store actually reads.

## Today: four bespoke read bodies in `distributed/offload.py`

1. `ExpertsOffloadStore._prefetch_batch` (CUDA) — `safe_open(file).prefetch(plan, threads=16)`.
2. `_MPSHostRouter._install_many` fast path — `prefetch(device="mps", out=slots)` (safetensors#996).
3. `_MPSHostRouter._install_many` fallback — `_read_into` → `os.preadv(fd, [slot_mv], offset)`.
4. `ExpertsOffloadStore._read` (generic/CPU) — `slice[rows].to("cpu")` (slow; no Linux fast path).

`_locate` already parses the safetensors header into `(fd, file_offset, row_bytes)` per bank,
so 2–4 all reduce to: **copy `nbytes` from `path@offset` into a destination buffer.**

## The seam: `ExpertByteReader`

```python
class ReadJob(NamedTuple):
    path: str        # checkpoint file
    offset: int      # byte offset of the row in the file
    nbytes: int      # row size
    dest: int        # destination address (raw pointer): an MPS slot, or a CPU tensor's data_ptr

class ExpertByteReader(Protocol):
    # Fill every job's dest from its (path, offset, nbytes). Must release the GIL while in I/O.
    # Called from io threads and from the MPS host thread; implementations must be thread-safe.
    def read_into(self, jobs: list[ReadJob]) -> None: ...
    read_bytes: int      # cumulative, for stats()
    read_calls: int
```

A pointer-based `read_into` covers paths 3 (MPS slot address) and 4 (CPU tensor `data_ptr`)
uniformly. Path 2 (safetensors `prefetch` into MPS) and path 1 (CUDA prefetch) stay as the
"safetensors fast path" and are selected first when available; the reader is the fallback /
Linux path and the extension point. A reader may advertise `handles_device` to also take over
paths 1–2.

## Default implementations (shipped), chosen per OS by `default_expert_reader()`

- **`PreadvReader`** (POSIX: Linux, macOS, BSD) — `os.preadv` per job into the dest address, GIL
  released; positional, so one fd per path is shared lock-free. No-behaviour-change extraction of
  the old `_read_into`.
- **`WindowsReader`** (Windows) — `os.preadv` / `os.pread` don't exist there, so a raw unbuffered
  file per path with a per-file lock, `seek` + `readinto` straight into the dest (no copy). Correct
  baseline, serialised per file.

Both are page-cached baselines, **not** the fast path — that's what a plugged-in reader adds
(O_DIRECT / io_uring on Linux, F_NOCACHE on macOS, ReadFileScatter / overlapped on Windows).
`ExpertByteReader` is the base carrying the contract; `default_expert_reader()` picks the right
default, and `reader=` overrides it everywhere.

> Per-OS fast paths all land behind the same one-method `read_into(jobs)` seam — Luc's crate can
> cover all three natively, or just Linux first and let the Python defaults hold the other two.

## What Luc ships

```python
from safetensors_fastread import ODirectReader   # Rust: O_DIRECT + io_uring on Linux, F_NOCACHE on mac
model = AutoModel.from_pretrained(..., device_map={...: "disk"},
                                  experts_offload_reader=ODirectReader())
```
`ODirectReader.read_into(jobs)` issues all rows of a batch as one io_uring submission (or
aligned O_DIRECT preadv), filling the destinations directly. The store's slot cache,
read-ahead, MPS host-thread handshake and stats are unchanged.

## Wiring (minimal, no hot-path behaviour change by default)

1. `ExpertsOffloadStore.__init__(..., reader: ExpertByteReader | None = None)` →
   `self.reader = reader or PreadvReader()`.
2. `_MPSHostRouter._install_many` fallback loop builds `ReadJob`s and calls
   `self.store.reader.read_into(jobs)` instead of the inline `_read_into` loop.
3. `ExpertsOffloadStore._read` builds a CPU tensor per bank and fills it via
   `self.reader.read_into([ReadJob(path, offset, nbytes, tensor.data_ptr())])`
   (needs a `_locate`-equivalent for the generic path — folded into a shared `_bank_layout`).
4. `stats()` adds `reader.read_bytes` / `reader.read_calls`.
5. `apply_experts_offload(..., reader=)` and the `from_pretrained` kwarg thread it through.

Fast paths (safetensors `prefetch`, CUDA) stay default-on; a reader with `handles_device=True`
can force its own path via a `use_prefetch=False` guard.

## Benchmark hook

`benchmark_v2/experts_offload/` already profiles decode. Add a `--reader {preadv,odirect,...}`
switch and a samply-friendly microbench that times `read_into` on a batch of cold rows, so the
Python↔Rust boundary and the Linux O_DIRECT win are measurable in isolation.
```
```
