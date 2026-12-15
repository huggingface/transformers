# Expert-source disk-read seam for safetensors fast reads (for @LucGeorges, @McPatate)

Goal: one pluggable row-reader behind `ExpertsOffloadStore` so safetensors' Rust `Reader`
(O_DIRECT + io_uring on Linux, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING on Windows, all
GIL-released) drops in without touching the scheduling / slot-cache / MPS-event logic. Revives
#50717's `expert_source` plug point, but shaped to how the current store actually reads.

Adopted reader API: safetensors **PR #998** (`safetensors.Reader(filenames).read_many([(name,
index, out), ...])`), with the Windows build from **PR #1078**. The earlier byte-level
experiment (safetensors#1077) is closed in favour of it.

## Today: four bespoke read bodies in `distributed/offload.py`

1. `ExpertsOffloadStore._prefetch_batch` (CUDA) — `safe_open(file).prefetch(plan, threads=16)`.
2. `_MPSHostRouter._install_many` fast path — `prefetch(device="mps", out=slots)` (safetensors#996).
3. `_MPSHostRouter._install_many` fallback — `os.preadv(fd, [slot_mv], offset)`.
4. `ExpertsOffloadStore._read` (generic/CPU) — `slice[rows].to("cpu")` (slow; no Linux fast path).

`_locate` already parses the safetensors header, so 2–4 all reduce to: **move `name[row]` of
`path` into a destination slot** — equivalently, copy `nbytes` from `path@offset` to `dest`.

## The seam: `ExpertRowReader`

```python
class ReadRow(NamedTuple):
    path: str        # checkpoint file
    name: str        # bank (tensor) name in the file
    row: int         # expert row index (rows are contiguous in the file)
    out: Tensor      # destination: a 1-row view of the pool bank (CPU or MPS)
    offset: int      # byte offset of the row in the file   \ byte form for the
    nbytes: int      # row size                              |  POSIX baseline
    dest: int        # raw host address of the slot view    /

class ExpertRowReader(Protocol):
    # Fill every row from its checkpoint. Must release the GIL while in I/O.
    # Called from io threads and from the MPS host thread; implementations must be thread-safe.
    def read_rows(self, rows: list[ReadRow]) -> None: ...
    read_bytes: int      # cumulative, for stats()
    read_calls: int
```

A row carries **both forms**: safetensors-style readers use `(name, row, out)` and hand them to
`read_many` (the header stays inside safetensors); the POSIX baseline uses `(offset, nbytes,
dest)` and never touches tensors. That is what lets the adopted upstream API plug in unchanged.

## Defaults and the shipped glue

- **POSIX (Linux, macOS, BSD)**: default `PreadvReader` — `os.preadv` per row into the dest
  address, GIL released; one fd per path shared lock-free. A page-cached baseline, **not** the
  fast path.
- **Windows and the fast path**: `SafetensorsReader` — thin glue from the seam to safetensors'
  tensor-level `Reader` (#998/#1078). It opens one safetensors reader per file, turns each batch
  into one `read_many` per file (all in flight before the first wait), and waits. This is the
  store's default where `os.preadv` doesn't exist, and `reader=SafetensorsReader(direct=True)`
  opts into page-cache-bypassing reads everywhere else.

```python
reader = SafetensorsReader(threads=8, direct=True)  # O_DIRECT on Linux, NO_BUFFERING on Windows
model = AutoModelForCausalLM.from_pretrained(..., experts_offload={"reader": reader, ...})
```

`reader=` overrides the default everywhere. Low-level per-OS byte movement stays in safetensors,
not in more per-OS file code in transformers.

Paths 1–2 (safetensors `prefetch`, CUDA) stay default-on when available; the seam covers the
fallback/generic paths and is the extension point. A reader may advertise `handles_device` to
also take over paths 1–2.

## Wiring

1. `ExpertsOffloadStore.__init__(..., reader: ExpertRowReader | None = None)` →
   `self.reader = reader or (PreadvReader() if hasattr(os, "preadv") else SafetensorsReader())`;
   `from_pretrained(..., experts_offload_reader=...)` threads it.
2. `_MPSHostRouter._install_many` fallback builds `ReadRow`s and calls
   `self.store.reader.read_rows(rows)` instead of the inline per-row `preadv` loop.
3. `ExpertsOffloadStore._read` (generic/CPU/MPS) resolves plain stacked rows through the shared
   `_bank_row` (header parsed once per file, shared with `_locate`) and fills a host slot via
   `read_rows`; anything needing dtype conversion keeps the slice path.
4. `stats()` surfaces `reader.read_bytes` / `reader.read_calls`.

## Benchmark hook

`benchmark_v2/experts_offload/` already profiles decode. Add a `--reader {preadv,safetensors}`
switch and a microbench that times `read_rows` on a batch of cold rows, so the Python↔Rust
boundary and the Linux O_DIRECT win are measurable in isolation.
