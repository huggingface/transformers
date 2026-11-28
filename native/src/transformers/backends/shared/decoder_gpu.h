// Common FP32 greedy decoder kernels, compiled with either platform compiler.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
extern "C" {
#include "ops/ops.h"
}

static void check(gpu(Error_t) status) {
    if (status != gpu(Success)) {
        fprintf(stderr, "GPU decoder: %s\n", gpu(GetErrorString)(status));
        exit(EXIT_FAILURE);
    }
}
static size_t bytes(size_t count) {
    if (count > SIZE_MAX / sizeof(float)) {
        fprintf(stderr, "GPU tensor size overflow\n");
        exit(EXIT_FAILURE);
    }
    return count * sizeof(float);
}
static void *reserve(size_t size) {
    void *p;
    check(gpu(Malloc)(&p, size));
    return p;
}
float *adopt(float *host, size_t count) {
    size_t size = bytes(count);
    float *p = (float *)reserve(size);
    check(gpu(Memcpy)(p, host, size, gpu(MemcpyHostToDevice)));
    free(host);
    return p;
}
float *tensor_zeros(size_t count) {
    size_t size = bytes(count);
    float *p = (float *)reserve(size);
    check(gpu(Memset)(p, 0, size));
    return p;
}
void tensor_free(float *p) {
    if (p)
        check(gpu(Free)(p));
}
void tensor_copy(float *dst, const float *src, size_t count) {
    check(gpu(MemcpyAsync)(dst, src, bytes(count), gpu(MemcpyDeviceToDevice), 0));
}
static constexpr int threads = 128;
static size_t blocks(size_t count) { return (count - 1) / threads + 1; }
static __device__ size_t index1d() { return (size_t)blockIdx.x * blockDim.x + threadIdx.x; }
static __device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

static __device__ float sum_block(float value) {
    __shared__ float sums[threads];
    unsigned lane = threadIdx.x;
    sums[lane] = value;
    __syncthreads();
    for (unsigned step = threads / 2; step; step /= 2) {
        if (lane < step)
            sums[lane] += sums[lane + step];
        __syncthreads();
    }
    return sums[0];
}
static __global__ void matvec(float *out, const float *x, const float *w, const float *bias, size_t width) {
    size_t row = blockIdx.x;
    float sum = 0;
    for (size_t i = threadIdx.x; i < width; i += threads)
        sum += w[row * width + i] * x[i];
    sum = sum_block(sum);
    if (!threadIdx.x)
        out[row] = sum + (bias ? bias[row] : 0);
}
void linear(float *out, const float *x, const float *w, const float *bias, size_t width, size_t rows) {
    matvec<<<rows, threads>>>(out, x, w, bias, width);
    check(gpu(GetLastError)());
}
void normalize(float *out, const float *x, const float *w, size_t n, float eps, lf_rmsnorm_scale scale) {
    if (gpu_norm(out, x, w, 1, n, eps, scale)) {
        fprintf(stderr, "GPU RMSNorm launch failed\n");
        exit(EXIT_FAILURE);
    }
}
static __global__ void add_kernel(float *x, const float *y, size_t n) {
    size_t i = index1d();
    if (i < n)
        x[i] += y[i];
}
void residual(float *x, const float *y, size_t n) {
    add_kernel<<<blocks(n), threads>>>(x, y, n);
    check(gpu(GetLastError)());
}
static __global__ void gate_kernel(float *out, const float *gate, const float *value, size_t n, bool silu) {
    size_t i = index1d();
    if (i < n) {
        float g = gate[i];
        out[i] = (silu ? g * sigmoid(g) : sigmoid(g)) * value[i];
    }
}
void silu_product(float *out, const float *gate, const float *value, size_t n) {
    gate_kernel<<<blocks(n), threads>>>(out, gate, value, n, true);
    check(gpu(GetLastError)());
}
void sigmoid_product(float *out, const float *gate, size_t n) {
    gate_kernel<<<blocks(n), threads>>>(out, gate, out, n, false);
    check(gpu(GetLastError)());
}
static __global__ void rope_kernel(float *x, size_t half, float theta, size_t pos) {
    size_t i = index1d();
    if (i >= half)
        return;
    float angle = pos / powf(theta, (float)i / half);
    float c = cosf(angle), s = sinf(angle), left = x[i], right = x[half + i];
    x[i] = left * c - right * s;
    x[half + i] = left * s + right * c;
}
void rotary_embedding(float *x, size_t width, float theta, size_t pos) {
    rope_kernel<<<blocks(width / 2), threads>>>(x, width / 2, theta, pos);
    check(gpu(GetLastError)());
}
static __global__ void score_kernel(float *scores, const float *q, const float *keys, size_t width,
                                    size_t stride) {
    size_t t = blockIdx.x;
    float sum = 0;
    for (size_t j = threadIdx.x; j < width; j += threads)
        sum += q[j] * keys[t * stride + j];
    sum = sum_block(sum);
    if (!threadIdx.x)
        scores[t] = sum / sqrtf((float)width);
}
static __global__ void softmax(float *scores, size_t n) {
    float maximum = -INFINITY;
    for (size_t t = 0; t < n; t++)
        maximum = fmaxf(maximum, scores[t]);
    float sum = 0;
    for (size_t t = 0; t < n; t++)
        sum += (scores[t] = expf(scores[t] - maximum));
    for (size_t t = 0; t < n; t++)
        scores[t] /= sum;
}
static __global__ void mix(float *out, const float *scores, const float *values, size_t width, size_t stride,
                           size_t n) {
    size_t j = index1d();
    if (j >= width)
        return;
    float sum = 0;
    for (size_t t = 0; t < n; t++)
        sum += scores[t] * values[t * stride + j];
    out[j] = sum;
}
void attention_head(float *out, const float *q, const float *keys, const float *values, size_t width,
                    size_t stride, size_t n, float *scores) {
    score_kernel<<<n, threads>>>(scores, q, keys, width, stride);
    check(gpu(GetLastError)());
    softmax<<<1, 1>>>(scores, n);
    check(gpu(GetLastError)());
    mix<<<blocks(width), threads>>>(out, scores, values, width, stride, n);
    check(gpu(GetLastError)());
}
static __global__ void conv_kernel(float *x, float *past, const float *w, size_t channels, size_t kernel) {
    size_t i = index1d();
    if (i >= channels)
        return;
    float *history = past + i * kernel;
    for (size_t j = 1; j < kernel; j++)
        history[j - 1] = history[j];
    history[kernel - 1] = x[i];
    float sum = 0;
    for (size_t j = 0; j < kernel; j++)
        sum += history[j] * w[i * kernel + j];
    x[i] = sum * sigmoid(sum);
}
void conv_step(float *x, float *past, const float *w, size_t ch, size_t kernel) {
    conv_kernel<<<blocks(ch), threads>>>(x, past, w, ch, kernel);
    check(gpu(GetLastError)());
}
static __global__ void unit_kernel(float *x, size_t n, float scale) {
    float sum = 0;
    for (size_t i = threadIdx.x; i < n; i += threads)
        sum += x[i] * x[i];
    scale /= sqrtf(sum_block(sum) + 1e-6f);
    for (size_t i = threadIdx.x; i < n; i += threads)
        x[i] *= scale;
}
void unit_vector(float *x, size_t n, float scale) {
    unit_kernel<<<1, threads>>>(x, n, scale);
    check(gpu(GetLastError)());
}
static __global__ void delta_kernel(float *out, float *state, const float *q, const float *k, const float *v,
                                    size_t kh, size_t vh, const float *a, const float *dt_bias,
                                    const float *log_a, const float *b) {
    size_t j = index1d();
    if (j >= vh)
        return;
    float dt = *a + *dt_bias;
    float decay = expf(-expf(*log_a) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt)))));
    float delta = v[j];
    for (size_t i = 0; i < kh; i++) {
        state[i * vh + j] *= decay;
        delta -= k[i] * state[i * vh + j];
    }
    delta *= sigmoid(*b);
    float sum = 0;
    for (size_t i = 0; i < kh; i++) {
        state[i * vh + j] += k[i] * delta;
        sum += q[i] * state[i * vh + j];
    }
    out[j] = sum;
}
void delta_head(float *out, float *state, const float *q, const float *k, const float *v, size_t kh,
                size_t vh, const float *a, const float *dt_bias, const float *log_a, const float *b) {
    delta_kernel<<<blocks(vh), threads>>>(out, state, q, k, v, kh, vh, a, dt_bias, log_a, b);
    check(gpu(GetLastError)());
}
static __global__ void mark_seen_kernel(float *seen, size_t token) { seen[token] = 1.0f; }
void mark_seen(float *seen, size_t token) {
    mark_seen_kernel<<<1, 1>>>(seen, token);
    check(gpu(GetLastError)());
}
static __global__ void repetition_kernel(float *logits, const float *seen, size_t count, float penalty) {
    size_t i = index1d();
    if (i < count && seen[i])
        logits[i] = logits[i] < 0 ? logits[i] * penalty : logits[i] / penalty;
}
void apply_repetition_penalty(float *logits, const float *seen, size_t count, float penalty) {
    repetition_kernel<<<blocks(count), threads>>>(logits, seen, count, penalty);
    check(gpu(GetLastError)());
}
static __global__ void argmax(const float *x, size_t n, size_t *result) {
    __shared__ size_t indices[threads];
    unsigned lane = threadIdx.x;
    size_t best = 0;
    for (size_t i = lane; i < n; i += threads)
        if (x[i] > x[best])
            best = i;
    indices[lane] = best;
    __syncthreads();
    for (unsigned step = threads / 2; step; step /= 2) {
        if (lane < step) {
            size_t rhs = indices[lane + step], lhs = indices[lane];
            if (x[rhs] > x[lhs] || (x[rhs] == x[lhs] && rhs < lhs))
                indices[lane] = rhs;
        }
        __syncthreads();
    }
    if (!lane)
        *result = indices[0];
}
size_t top_token(const float *x, size_t n) {
    size_t *p = (size_t *)reserve(sizeof(size_t)), id;
    argmax<<<1, threads>>>(x, n, p);
    check(gpu(GetLastError)());
    check(gpu(Memcpy)(&id, p, sizeof(id), gpu(MemcpyDeviceToHost)));
    check(gpu(Free)(p));
    return id;
}
