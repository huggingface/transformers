#include <hip/hip_runtime.h>
#define gpu(api) hip##api
#define gpu_norm lf_rmsnorm_hip
#include "backends/shared/decoder_gpu.h"
