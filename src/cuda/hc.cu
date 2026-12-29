// ZeusLLM — быстрые Q8_0 GEMV-ы для HC-миксера (M<=8): down с split-K и shared-кэшем X, up с shared X.
#include "zeus/cuda/hc.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

namespace zeus::cuda {
namespace {

__device__ __forceinline__ float h2f(const uint8_t* p) {
    uint16_t b; memcpy(&b, p, 2);
    return __half2float(*reinterpret_cast<const __half*>(&b));
}

// down: один блок = 8 строк веса x одна K-полоса. X-полоса (M x slice) грузится в shared.
template <int BM>
__global__ void __launch_bounds__(256) hc_down_q8_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                         float* __restrict__ partial, int M, int rows, int cols, int split) {
    extern __shared__ float xs[];
    const int slice = cols / split;
    const int kb = slice >> 5;
    const int y = blockIdx.y;
    const int k0 = y * slice;
    const int kblk0 = k0 >> 5;
    for (int idx = threadIdx.x; idx < M * slice; idx += 256) {
        const int m = idx / slice, k = idx - m * slice;
        xs[idx] = x[static_cast<size_t>(m) * cols + k0 + k];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int nb_row = cols >> 5;
    const uint8_t* wrow = w + static_cast<size_t>(row) * nb_row * 34 + static_cast<size_t>(kblk0) * 34;
    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    for (int b = 0; b < kb; ++b) {
        const uint8_t* blk = wrow + b * 34;
        const float wv = h2f(blk) * static_cast<float>(reinterpret_cast<const int8_t*>(blk)[2 + lane]);
#pragma unroll
        for (int m = 0; m < BM; ++m)
            if (m < M) acc[m] = fmaf(wv, xs[m * slice + b * 32 + lane], acc[m]);
    }
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) partial[static_cast<size_t>(y) * M * rows + static_cast<size_t>(m) * rows + row] = v;
        }
    }
}

__global__ void hc_prep_reduce_kernel(const float* __restrict__ partial, float* __restrict__ lo,
                                      float* __restrict__ inject, int M, int lr, int hc, int split, float inv_hc) {
    const int rows = lr + hc;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * rows) return;
    float s = 0.0f;
    for (int y = 0; y < split; ++y) s += partial[static_cast<size_t>(y) * M * rows + idx];
    const int m = idx / rows, i = idx - m * rows;
    const float v = s * inv_hc;
    if (i < lr) lo[m * lr + i] = v / (1.0f + expf(-v));
    else inject[m * hc + (i - lr)] = v;
}

// up: блок = ROWS строк веса, X[M][cols] целиком в shared. cols <= 1024.
template <int BM, int ROWS>
__global__ void __launch_bounds__(256) hc_up_q8_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                       float* __restrict__ y, int M, int rows, int cols) {
    extern __shared__ float xs[];
    for (int idx = threadIdx.x; idx < M * cols; idx += 256) xs[idx] = x[idx];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = cols >> 5;
    constexpr int RPW = ROWS / 8;
    const int rbase = blockIdx.x * ROWS + warp;
#pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
        const int row = rbase + rr * 8;
        if (row >= rows) continue;
        const uint8_t* wrow = w + static_cast<size_t>(row) * nb * 34;
        float acc[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + b * 34;
            const float wv = h2f(blk) * static_cast<float>(reinterpret_cast<const int8_t*>(blk)[2 + lane]);
#pragma unroll
            for (int m = 0; m < BM; ++m)
                if (m < M) acc[m] = fmaf(wv, xs[m * cols + b * 32 + lane], acc[m]);
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float v = acc[m];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) y[static_cast<size_t>(m) * rows + row] = v;
            }
        }
    }
}

template <int BM>
int launch_down(const void* w, const float* x, float* partial, int M, int rows, int cols, int split, cudaStream_t s) {
    const int slice = cols / split;
    dim3 grid((rows + 7) / 8, split);
    hc_down_q8_kernel<BM><<<grid, 256, static_cast<size_t>(M) * slice * sizeof(float), s>>>(
        static_cast<const uint8_t*>(w), x, partial, M, rows, cols, split);
    return static_cast<int>(cudaGetLastError());
}
template <int BM>
int launch_up(const void* w, const float* x, float* y, int M, int rows, int cols, cudaStream_t s) {
    constexpr int ROWS = 32;
    const int grid = (rows + ROWS - 1) / ROWS;
    hc_up_q8_kernel<BM, ROWS><<<grid, 256, static_cast<size_t>(M) * cols * sizeof(float), s>>>(
        static_cast<const uint8_t*>(w), x, y, M, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

int hc_down_q8_split(const void* w, const float* x, float* partial, int M, int rows, int cols, int split, void* stream) {
    if (M < 1 || M > 8 || (cols % (split * 32)) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    static cudaStream_t zs = nullptr;
    cudaGetLastError();
    switch (M) {
        case 1: return launch_down<1>(w, x, partial, M, rows, cols, split, s);
        case 2: return launch_down<2>(w, x, partial, M, rows, cols, split, s);
        case 3: return launch_down<3>(w, x, partial, M, rows, cols, split, s);
        case 4: return launch_down<4>(w, x, partial, M, rows, cols, split, s);
        case 5: return launch_down<5>(w, x, partial, M, rows, cols, split, s);
        case 6: return launch_down<6>(w, x, partial, M, rows, cols, split, s);
        case 7: return launch_down<7>(w, x, partial, M, rows, cols, split, s);
        case 8: return launch_down<8>(w, x, partial, M, rows, cols, split, s);
        default: return -1;
    }
    (void)zs;
}

int hc_prep_reduce(const float* partial, float* lo, float* inject, int M, int lr, int hc, int split, float inv_hc,
                   void* stream) {
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const int n = M * (lr + hc);
    hc_prep_reduce_kernel<<<(n + 255) / 256, 256, 0, s>>>(partial, lo, inject, M, lr, hc, split, inv_hc);
    return static_cast<int>(cudaGetLastError());
}

int hc_up_q8(const void* w, const float* x, float* y, int M, int rows, int cols, void* stream) {
    if (M < 1 || M > 8 || (cols & 31) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    switch (M) {
        case 1: return launch_up<1>(w, x, y, M, rows, cols, s);
        case 2: return launch_up<2>(w, x, y, M, rows, cols, s);
        case 3: return launch_up<3>(w, x, y, M, rows, cols, s);
        case 4: return launch_up<4>(w, x, y, M, rows, cols, s);
        case 5: return launch_up<5>(w, x, y, M, rows, cols, s);
        case 6: return launch_up<6>(w, x, y, M, rows, cols, s);
        case 7: return launch_up<7>(w, x, y, M, rows, cols, s);
        case 8: return launch_up<8>(w, x, y, M, rows, cols, s);
        default: return -1;
    }
}

void hc_warmup() {
    const int M = 8, rows = 260, cols = 8192, split = 8, lr = 256, hc = 4;
    uint8_t* dw = nullptr; float *dx = nullptr, *dpart = nullptr, *dlo = nullptr, *dinj = nullptr, *dy = nullptr;
    cudaMalloc(&dw, static_cast<size_t>(rows + cols) * (cols / 32) * 34);
    cudaMemset(dw, 0, 1024);
    cudaMalloc(&dx, static_cast<size_t>(M) * cols * sizeof(float));
    cudaMalloc(&dpart, static_cast<size_t>(split) * M * rows * sizeof(float));
    cudaMalloc(&dlo, static_cast<size_t>(M) * lr * sizeof(float));
    cudaMalloc(&dinj, static_cast<size_t>(M) * hc * sizeof(float));
    cudaMalloc(&dy, static_cast<size_t>(M) * (cols + 260) * sizeof(float));
    for (int m = 1; m <= 8; ++m) {
        hc_down_q8_split(dw, dx, dpart, m, 260, 8192, 8, nullptr);
        hc_up_q8(dw, dx, dy, m, 8192, 256, nullptr);
    }
    hc_prep_reduce(dpart, dlo, dinj, M, lr, hc, split, 0.25f, nullptr);
    cudaDeviceSynchronize();
    cudaFree(dw); cudaFree(dx); cudaFree(dpart); cudaFree(dlo); cudaFree(dinj); cudaFree(dy);
}

}  // namespace zeus::cuda
