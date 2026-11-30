# Lightformer native

## Generate text on CPU

Build from the repository root on little-endian x86-64 Linux with GCC, Make, ar
and glibc (including the C.UTF-8 locale). Give the executable a local Hugging
Face directory containing config.json, tokenizer.json, and the original
safetensors weights and shard index where applicable.

```sh
make -C native lightformer
native/build/lightformer generate /path/to/checkpoint "Once upon a time" --max-new-tokens 5
```

The default output is the decoded continuation. Use `--json` to include the
prompt IDs and generated IDs. The CLI uses greedy decoding on a single text
prompt, with an incremental KV cache and, for Qwen3.5, per-layer convolution
and Gated DeltaNet state. It stops at EOS or the requested token count.
Greedy selection honors a checkpoint's `repetition_penalty` by adjusting scores for
tokens already present in the prompt or generated prefix. A value of 1 (the
default) leaves scores unchanged. Chat templates, image inputs and stochastic
sampling are outside this path.

| Tested checkpoint | Revision | Five-token continuation for “Once upon a time” |
| --- | --- | --- |
| Xenova/llama2.c-stories15M | `17c2f1eabe1e163acc15ad35e225794e7b907682` | `, there was a little` |
| HuggingFaceTB/SmolLM2-135M | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `, there was a little` |
| Qwen/Qwen3.5-0.8B (text decoder) | `2fc06364715b967f1860aea9cf38778875588b17` | `, in a world where` |

The [coverage inventory](../pendant.md) lists thirty additional verified checkpoints
and their pinned configurations. Qwen1.5, Qwen2 and Qwen2.5 (including Coder) use the
shared Qwen2 attention policy. Dense Qwen3 uses per-head Q/K normalization.
The tested Qwen2 and Qwen3 configurations use full attention throughout.
For TinyLlama chat, the native tokenizer reads the checkpoint’s prefix-space
policy so the text after an embedded `</s>` starts with the same token as in
Transformers. Pass the rendered chat template to `generate`.

The supported configurations use dense SiLU MLPs, default RoPE and the
checkpoint BPE profiles tested above. SmolLM2 shares the Llama decoder.
Generation promotes F16/BF16 checkpoint weights to FP32 once at startup and
computes in FP32. Budget about four bytes per text parameter plus tokenizer
tables, recurrent state and the KV cache for the requested context. Earlier
inspection/projection commands continue to expose their original dtype paths.

### Generate text on NVIDIA or AMD GPUs

Build one executable for the target GPU. The examples target an RTX 4070 Ti
and an AMD gfx1030 device. Set the architecture flags for your hardware.

```sh
make -C native lightformer-cuda NVCC=/usr/local/cuda/bin/nvcc NVCCFLAGS='-O2 -arch=sm_89'
make -C native lightformer-hip HIPFLAGS='-O2 --offload-arch=gfx1030'
native/build/lightformer-cuda generate /path/to/checkpoint 'Once upon a time' --max-new-tokens 16 --json
native/build/lightformer-hip generate /path/to/checkpoint 'Once upon a time' --max-new-tokens 16 --json
```

The GPU holds FP32 decoder weights, KV cache, recurrent state and activations.
Device kernels handle the embedding row copy, projections, normalization, RoPE,
attention, convolution, gated delta update, MLP, residuals, output head and
greedy selection. The host loads checkpoints, tokenizes text, schedules kernels
and reads back the winning ID for each prediction. The model and context must fit
in device memory. Both GPU targets use their platform runtime and native kernels
without BLAS or an inference framework.

For each binary on a machine with the corresponding device, run the following
with the pinned checkpoints from **Reference validation**. The CPU and CUDA runs
matched Transformers for all three prompts on every checkpoint, checking prompt
IDs, generated IDs and decoded text. The HIP executable was compiled and linked
for gfx1030 using Debian bookworm hipcc; AMD runtime parity is pending.

```sh
binary=native/build/lightformer-cuda  # or lightformer / lightformer-hip in the same directory
LIGHTFORMER_BINARY="$binary" python3 native/tests/test_generate_cli.py
for prompt in 'Once upon a time' 'España  42: París' 'The capital of France is Paris. The capital of Spain is'; do
    PYTHONPATH=src python native/tests/check_generation.py --binary "$binary" --prompt "$prompt" --count 16 \
        /tmp/lf-stories15m /tmp/lf-smollm2-135m /tmp/lf-qwen35 || exit 1
done
```

### Layout

For each port, start at the Python reference in `src/transformers/` and follow
the corresponding path under [native/src/transformers](src/transformers).
Both trees use the upstream family identifiers, including `qwen3_5`.
SmolLM2 uses `model_type: llama` and therefore shares the Llama implementation.

| Where to look in Transformers | Where to work in the native tree |
| --- | --- |
| `models/<family>/modeling_<family>.py` | [Llama](src/transformers/models/llama/modeling_llama.c), [Qwen2](src/transformers/models/qwen2/modeling_qwen2.c), [Qwen3](src/transformers/models/qwen3/modeling_qwen3.c) and [Qwen3.5](src/transformers/models/qwen3_5/modeling_qwen3_5.c) for family-specific logic |
| `modeling_utils.py`, `modeling_layers.py` | [Shared decoder](src/transformers/modeling_utils.c) and [shared attention layer](src/transformers/modeling_layers.c) for layer composition and cache use |
| `configuration_utils.py`, `core_model_loading.py` | [Configuration](src/transformers/configuration_utils.c) and [checkpoint I/O](src/transformers/core_model_loading.c) |
| Tokenization modules, `generation/utils.py`, `cli/` | [BPE](src/transformers/tokenization_bpe.c), [generation](src/transformers/generation/utils.c) and [CLI](src/transformers/cli/main.c) |
| `integrations/` | [Optional Transformers adapter](src/transformers/integrations/rmsnorm.py) for Python callers |

Lightformer implements its own tensor operations. [ops/](src/transformers/ops)
defines internal operations shared across families, precision conventions and
dtype conversion. [backends/c](src/transformers/backends/c) implements CPU kernels;
[backends/cuda](src/transformers/backends/cuda) and [backends/hip](src/transformers/backends/hip)
hold NVIDIA and AMD entry points. [backends/shared](src/transformers/backends/shared)
contains GPU kernel code compiled by both toolchains. Keep checkpoint names and
layer order in the model, device arithmetic in the backend and public C
signatures in [include/lightformer.h](include/lightformer.h). Add the counterpart
of an upstream module when its first native operation is ported.

CPU generation builds independently with the system C toolchain and links to
libc and libm. GPU builds require their platform SDK and driver. The three decoder executables share the C model and generation code and link their
respective tensor backend at build time.

### Reproduce a pinned checkpoint comparison

The [coverage inventory](../pendant.md) links each model to its exact Hub revision.
Use a separate directory for each checkpoint. For example, from the repository root:

```sh
repo=HuggingFaceTB/SmolLM2-360M
revision=f8027fd0eaeea54caa13c31d31b9fdc459c38b49
weights=/tmp/lf-six/SmolLM2-360M
hf download "$repo" --revision "$revision" --local-dir "$weights" \
    --include '*.safetensors' '*.json' tokenizer.model merges.txt chat_template.jinja --exclude '*/*'
python3 native/tests/verify_checkpoint.py "$weights" "$repo" "$revision"
PYTHONPATH=src python native/tests/check_generation.py "$weights" --count 16 \
    --binary native/build/lightformer --binary native/build/lightformer-cuda \
    --prompt 'Once upon a time' --prompt 'España  42: París' \
    --prompt 'The capital of France is Paris. The capital of Spain is'
```

The verifier streams each local file and checks its published LFS SHA-256 or
Git blob ID against that revision, including tokenizer files and any shard index.
The comparison loads the original weights in Transformers, computes one CPU FP32
greedy reference per prompt, then checks prompt IDs, generated IDs and the decoded
continuation for each selected native binary. For a CUDA FP32 Transformers reference,
install Accelerate in the reference environment and pass `--reference-device cuda`.
The native CPU and GPU binaries can both be checked against this reference. On AMD use
`--binary native/build/lightformer-hip` with the same files and prompts.

### Reference validation

For a reproducible comparison, download the pinned text files in a separate
development environment. The HF CLI, PyTorch and Python are used only to obtain
checkpoints or run the reference. Example from the repository root:

```sh
download() {
    hf download "$1" --revision "$2" --local-dir "$3" \
        --include '*.json' '*.safetensors' tokenizer.model --exclude 'onnx/*'
}
download Xenova/llama2.c-stories15M 17c2f1eabe1e163acc15ad35e225794e7b907682 /tmp/lf-stories15m
download HuggingFaceTB/SmolLM2-135M 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 /tmp/lf-smollm2-135m
download Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17 /tmp/lf-qwen35
make -C native lightformer test
python3 native/tests/test_checkpoint.py
python3 native/tests/test_generate_cli.py
PYTHONPATH=src python native/tests/check_generation.py /tmp/lf-stories15m /tmp/lf-smollm2-135m /tmp/lf-qwen35
PYTHONPATH=src python native/tests/check_generation.py /tmp/lf-stories15m /tmp/lf-smollm2-135m /tmp/lf-qwen35 \
    --prompt 'España  42: París' --count 3
```

The test checks the registered Transformers tokenizer, the entire FP32 reference
model's greedy IDs, and the decoded continuation. Both prompts matched on all
three checkpoints. A longer regression also matched all 16 generated IDs per model
for `The capital of France is Paris. The capital of Spain is` (use `--count 16`).
These comparisons establish token agreement on the tested prompts. The clean Debian CPU build described below also
ran the English prompt on each checkpoint, without Python or a GPU toolkit.

## Native RMSNorm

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

Use the targets `c` (alias `cpu`), `cuda` or `hip` (alias `rocm`) to build just the corresponding
static library in `native/build/`. Set `NVCCFLAGS="-O2 -arch=sm_89"` or
`HIPFLAGS="-O2 --offload-arch=gfx1100"`, for example, to target a specific GPU.

[The C API](include/lightformer.h) accepts host pointers on CPU and
caller-owned device pointers on GPU. The CUDA and HIP entry points compile
the same reduction kernel for their respective platforms. The caller chooses
where to execute each call and when to transfer data. The generation binaries place the whole text decoder on their selected device.
Automatic layer offloading is future work.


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
