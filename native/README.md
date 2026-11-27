# Lightformer native

The first port is the float32 forward pass of Qwen3.5 RMSNorm for contiguous
rows. Its weight is the scale delta stored in the original checkpoint.
The model reference is [Qwen3_5RMSNorm](../src/transformers/models/qwen3_5/modeling_qwen3_5.py).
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
