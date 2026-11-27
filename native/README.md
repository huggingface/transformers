# Lightformer native

RMSNorm is a shared operator for contiguous float32 rows. Each model passes
its layer epsilon and selects how the checkpoint represents the scale:

| Mode | Multiplier after normalization | Example |
| --- | --- | --- |
| `LF_RMSNORM_WEIGHT` | `weight[col]` | Llama, T5 |
| `LF_RMSNORM_WEIGHT_DELTA` | `1 + weight[col]` | Gemma, Qwen3.5 decoder RMSNorm |
| `LF_RMSNORM_UNIT` | `1` | RMSNorm with the affine scale disabled |

The operator reduces the last dimension. For gated layers, the model must
apply the gate in the order defined by its architecture. Mixed-precision
casts likewise belong at the positions specified by the model.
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
