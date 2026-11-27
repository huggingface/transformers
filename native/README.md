# Lightformer native

RMSNorm is a shared operator for contiguous FP32, FP16 and BF16 rows. Each model passes
its layer epsilon and selects how the checkpoint represents the scale:

| Mode | Multiplier after normalization | Example |
| --- | --- | --- |
| `LF_RMSNORM_WEIGHT` | `weight[col]` | Llama, T5 |
| `LF_RMSNORM_WEIGHT_DELTA` | `1 + weight[col]` | Gemma, Qwen3.5 decoder RMSNorm |
| `LF_RMSNORM_UNIT` | `1` | RMSNorm with the affine scale disabled |

The operator reduces the last dimension. For gated layers, the model must
apply the gate in the order defined by its architecture. The native model format selector supplies the cast order and result type for
Llama and Gemma. Variance is accumulated in FP32. Llama rounds the normalized
activation to its input dtype before multiplying by the weight. Gemma scales
in FP32 and rounds once to the input dtype. The CPU implementation uses a C
compiler supporting `_Float16` (tested with GCC 13).
The native libraries build independently of Python, PyTorch and BLAS.

From the repository root:

| Backend | Build and run the numerical test | Requirements |
| --- | --- | --- |
| CPU | `make -C native test` | C11 compiler, make, ar, system math library |
| NVIDIA | `make -C native test-cuda` | CUDA toolkit and compatible NVIDIA driver/GPU |
| AMD | `make -C native test-rocm` | ROCm HIP toolchain and compatible AMD driver/GPU |

Use the targets `cpu`, `cuda` or `rocm` to build just the corresponding
static library in `native/build/`. Set `NVCCFLAGS="-O2 -arch=sm_89"` or
`HIPFLAGS="-O2 --offload-arch=gfx1100"`, for example, to target a specific GPU.

[The C API](include/lightformer.h) accepts host pointers on CPU and
caller-owned device pointers on GPU. The CUDA and HIP entry points compile
the same reduction kernel for their respective platforms. The caller chooses
where to execute each call and when to transfer data. Full-model execution,
generation and automatic layer offloading are future work.


### Running existing Transformers layers

For a native C caller, select the layer policy with `lf_model_rmsnorm_format`,
then call `lf_rmsnorm_forward_cpu`, `lf_rmsnorm_forward_cuda` or
`lf_rmsnorm_forward_hip` with the result. The optional Python adapter applies
this same API to Llama and Gemma RMSNorm instances in a Transformers model.
Build the shared library for each device used, for example
`make -C native build/liblightformer_cpu.so`. From the repository root:

```python
from native.rmsnorm import native_rmsnorm
import torch

with torch.inference_mode(), native_rmsnorm(model):
    output = model(**inputs)
```

The context temporarily changes the selected instances' forward methods.
Use it with a model instance owned by the caller. GPU work uses the current
PyTorch stream. Calls with gradients enabled use the original forward.
For numerical reference tests in a Transformers development environment, run
`PYTHONPATH=.:src python native/tests/check_transformers_rmsnorm.py cpu cuda`
after building both shared libraries.

## CPU checkpoint CLI

On little-endian 64-bit Linux, build with GCC, Make, ar and the system C/math
libraries. The inspector reads JSON metadata and file sizes. It resolves shard
filenames through the index when present. The Llama command reads only the requested
embedding rows and first norm weight. It supports original F32, F16 and BF16
weights, CausalLM and bare model tensor names, explicit hidden_size, vocab_size and
rms_norm_eps. Scope is a local checkpoint with shard files directly in its directory.
Metadata documents are limited to 100 MB and tensor rank to 32.

From the repository root, download the reference checkpoint outside the checkout:

```sh
weights=/tmp/lf-smollm2-135m
rev=93efa2f097d58c2a74874c7e644dbc9b0cee75a2
mkdir -p "$weights"
for f in config.json model.safetensors; do
    curl -fLsS "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/$rev/$f?download=true" -o "$weights/$f"
done
make -C native lightformer test
cli=native/build/lightformer
"$cli" inspect "$weights" --tensor model.embed_tokens.weight
"$cli" first-norm "$weights" --ids 7,1,7 > /tmp/first-norm.json
"$cli" inspect /home/jorge/qwen35-engine/models/Qwen3.5-0.8B --tensor model.language_model.layers.0.input_layernorm.weight
```

Each output is JSON. The norm result stores row-major values as little-endian hex
bytes, shape [number of IDs, hidden_size], and a safetensors dtype. Read it exactly
in a Transformers test environment:

```python
import json
from pathlib import Path
import torch

data = json.loads(Path("/tmp/first-norm.json").read_text())
dtype = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}[data["dtype"]]
rows = torch.frombuffer(bytearray.fromhex(data["little_endian_hex"]), dtype=dtype).reshape(data["shape"])
```

Run the fixture and independent reference checks from the repository root:

```sh
python3 native/tests/test_checkpoint.py
PYTHONPATH=src python native/tests/check_first_norm.py "$weights" /tmp/first-norm.json
```

On the pinned SmolLM2-135M checkpoint the embedding and first norm weight are BF16.
All 1,728 BF16 outputs matched exactly (maximum absolute error 0). The two token-7
rows were byte-identical, and token 1 matched an independent reference lookup.
The Qwen3.5 inspector reported BF16, shape [1024], 2048 bytes.

To reproduce the clean CPU build, use the same Debian bookworm-slim image and
mount the source and checkpoint read-only. The build directory starts empty:

```sh
docker run --rm -v "$PWD/native:/src:ro" -v "$weights:/weights:ro" \
  debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e sh -ec '
    apt-get update -qq >&2
    apt-get install -qy --no-install-recommends gcc libc6-dev make binutils >&2
    for p in python python3 nvcc hipcc; do if command -v "$p"; then exit 1; fi; done
    cd /src
    make BUILD=/tmp/build lightformer test >&2
    readelf -d /tmp/build/lightformer | grep NEEDED >&2
    /tmp/build/lightformer inspect /weights --tensor model.embed_tokens.weight >&2
    /tmp/build/lightformer first-norm /weights --ids 7,1,7
  ' > /tmp/first-norm-clean.json
cmp /tmp/first-norm.json /tmp/first-norm-clean.json
```

Verified with Debian GCC 12.2 on x86-64. ELF NEEDED entries were libc.so.6 and
libm.so.6. Both CPU builds produced identical output bytes.

### First Llama query projection on CPU

With the checkpoint above, run the query projection before reshaping heads or applying RoPE:

```sh
make -C native lightformer
native/build/lightformer q-proj "$weights" --ids 7,1,7 > /tmp/q-proj.json
PYTHONPATH=src python native/tests/check_first_norm.py "$weights" /tmp/q-proj.json --q-proj
```

The Llama forward passes normalized rows in memory to the shared CPU linear operator.
Its weight layout is [output, input]. Input, weights and optional bias share a dtype
(F32, F16 or BF16). The operator accumulates in FP32 and rounds at output.
The CLI serializes the resulting rows using the same JSON format as first-norm.
On the pinned SmolLM2 checkpoint all 1,728 BF16 values matched Transformers
(maximum absolute error 0). The CPU fixture also checks a rectangular F32 matrix
with bias and an explicit head dimension.

### First Llama key and value projections on CPU

`k-proj` and `v-proj` use the same normalized input and CPU linear operator as
`q-proj`. Each command reads its own weights and optional bias. The output width
is `num_key_value_heads * head_dim`; a missing or null KV head count defaults to
the number of query heads. Outputs are captured before head reshaping or RoPE.

```sh
for projection in k-proj v-proj; do
    native/build/lightformer "$projection" "$weights" --ids 7,1,7 > "/tmp/$projection.json"
    PYTHONPATH=src python native/tests/check_first_norm.py "$weights" "/tmp/$projection.json" "--$projection"
done
```

On the pinned SmolLM2 checkpoint, each result has shape [3, 192] in BF16
(three KV heads of width 64). Against Transformers the maximum absolute errors
were 0 for keys and 4.76837158203125e-7 for values, within the projection tolerances.
