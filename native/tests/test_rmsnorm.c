#include <math.h>
#include <stdio.h>
#include "lightformer.h"

#if defined(LF_TEST_CUDA)
#include <cuda_runtime_api.h>
#define allocate cudaMalloc
#define release cudaFree
#define transfer cudaMemcpy
#define to_device cudaMemcpyHostToDevice
#define from_device cudaMemcpyDeviceToHost
#define run lf_qwen35_rmsnorm_cuda
#elif defined(LF_TEST_HIP)
#include <hip/hip_runtime.h>
#define allocate hipMalloc
#define release hipFree
#define transfer hipMemcpy
#define to_device hipMemcpyHostToDevice
#define from_device hipMemcpyDeviceToHost
#define run lf_qwen35_rmsnorm_hip
#else
#define run lf_qwen35_rmsnorm_cpu
#endif

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "failed at line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main(void) {
    enum { rows = 3, width = 1031 };
    float data[rows * width], expected[rows * width], weight[width];
    const float epsilon = 1e-6f;
    for (int col = 0; col < width; ++col)
        weight[col] = (float)(col % 9 - 4) * 0.25f;
    for (int row = 0; row < rows; ++row) {
        double sum = 0.0;
        for (int col = 0; col < width; ++col) {
            float x = row * (float)(col % 17 - 8) / 7.0f;
            data[row * width + col] = x;
            sum += (double)x * x;
        }
        for (int col = 0; col < width; ++col)
            expected[row * width + col] =
                (float)(data[row * width + col] / sqrt(sum / width + epsilon) * (1.0 + weight[col]));
    }
    CHECK(run(data, data, weight, rows, 0, epsilon) != 0);
#if defined(LF_TEST_CUDA) || defined(LF_TEST_HIP)
    float *gpu_data, *gpu_weight;
    CHECK(allocate((void **)&gpu_data, sizeof(data)) == 0);
    CHECK(allocate((void **)&gpu_weight, sizeof(weight)) == 0);
    CHECK(transfer(gpu_data, data, sizeof(data), to_device) == 0);
    CHECK(transfer(gpu_weight, weight, sizeof(weight), to_device) == 0);
    CHECK(run(gpu_data, gpu_data, gpu_weight, rows, width, epsilon) == 0);
    CHECK(transfer(data, gpu_data, sizeof(data), from_device) == 0);
    CHECK(release(gpu_weight) == 0);
    CHECK(release(gpu_data) == 0);
#else
    CHECK(run(data, data, weight, rows, width, epsilon) == 0);
#endif
    for (int i = 0; i < rows * width; ++i)
        CHECK(fabsf(expected[i] - data[i]) <= 1e-5f);
    puts("Qwen3.5 RMSNorm passed");
    return 0;
}
