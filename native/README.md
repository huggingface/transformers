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
where to execute each call and when to transfer data. Model loading,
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
