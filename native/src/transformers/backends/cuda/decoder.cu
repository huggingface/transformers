#include <cuda_runtime.h>
#define gpu(api) cuda##api
#define gpu_norm lf_rmsnorm_cuda
#include "backends/shared/decoder_gpu.h"
