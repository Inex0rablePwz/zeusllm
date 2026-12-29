// zeus-bench-gemm — микробенчмарк FP16 tensor-core GEMM (sm_86).
// Проверяет точность на маленькой матрице и меряет TFLOPS/время на разных M (prefill/verify).
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "zeus/cuda/gemm.hpp"
#include "zeus/quant.hpp"

using namespace zeus;

static double now_ms() {
    cudaDeviceSynchronize();
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static float rnd(std::mt19937& rng) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    return d(rng);
}

int main(int argc, char** argv) {
    int N = 32768, K = 2048, iters = 50;
    if (argc > 1) N = std::stoi(argv[1]);
    if (argc > 2) K = std::stoi(argv[2]);
    if (argc > 3) iters = std::stoi(argv[3]);

    std::mt19937 rng(42);
    // 1) Проверка на 64x64x64 против CPU.
    {
        const int m = 128, n = 64, k = 64;
        std::vector<__half> ha(m * k), hw(n * k);
        std::vector<float> fa(m * k), fw(n * k), y(m * n), ref(m * n);
        for (int i = 0; i < m * k; ++i) { ha[i] = __float2half(rnd(rng)); fa[i] = __half2float(ha[i]); }
        for (int i = 0; i < n * k; ++i) { hw[i] = __float2half(rnd(rng)); fw[i] = __half2float(hw[i]); }
        for (int i = 0; i < m * n; ++i) ref[i] = 0;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                double acc = 0;
                for (int t = 0; t < k; ++t) acc += double(fa[i * k + t]) * double(fw[j * k + t]);
                ref[i * n + j] = float(acc);
            }
        __half *da = nullptr, *dw = nullptr;
        float* dy = nullptr;
        cudaMalloc(&da, m * k * 2); cudaMalloc(&dw, n * k * 2); cudaMalloc(&dy, m * n * 4);
        cudaMemcpy(da, ha.data(), m * k * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), n * k * 2, cudaMemcpyHostToDevice);
        int rc = cuda::gemm_f16_mma(da, dw, dy, m, n, k);
        if (rc != 0) { std::fprintf(stderr, "launch error %d\n", rc); return 1; }
        cudaDeviceSynchronize();
        cudaMemcpy(y.data(), dy, m * n * 4, cudaMemcpyDeviceToHost);
        double max_abs = 0, max_rel = 0;
        for (int i = 0; i < m * n; ++i) {
            double diff = std::fabs(y[i] - ref[i]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / (std::fabs(ref[i]) + 1e-3));
        }
        std::printf("check 128x64x64: max_abs=%.6g max_rel=%.6g %s\n", max_abs, max_rel,
                    max_rel < 2e-2 ? "OK" : "FAIL");
        if (max_rel >= 2e-2) return 1;
        cudaFree(da); cudaFree(dw); cudaFree(dy);
    }

    // 2) Бенчмарк: W фиксирован N x K fp16, разные M (prefill / verify window).
    __half *dw = nullptr;
    cudaMalloc(&dw, static_cast<size_t>(N) * K * 2);
    cudaMemset(dw, 0x3c, static_cast<size_t>(N) * K * 2);  // ~1.0 в half
    for (int M : {16, 64, 128, 256, 512}) {
        int mm = (M + 127) / 128 * 128;
        __half* da = nullptr;
        float* dy = nullptr;
        cudaMalloc(&da, static_cast<size_t>(mm) * K * 2);
        cudaMalloc(&dy, static_cast<size_t>(mm) * N * 4);
        cudaMemset(da, 0x3c, static_cast<size_t>(mm) * K * 2);
        cuda::gemm_f16_mma(da, dw, dy, mm, N, K);
        cudaDeviceSynchronize();
        int it = iters;
        double t0 = now_ms();
        for (int i = 0; i < it; ++i) cuda::gemm_f16_mma(da, dw, dy, mm, N, K);
        double t1 = now_ms();
        double per_ms = (t1 - t0) / it;
        double flops = 2.0 * mm * N * K;
        std::printf("M=%-4d N=%d K=%d: %.3f ms/iter -> %.1f TFLOPS (%.1f GB/s по W)\n",
                    mm, N, K, per_ms, flops / (per_ms / 1e3) / 1e12,
                    (double(N) * K * 2 / 1e9) / (per_ms / 1e3));
        cudaFree(da); cudaFree(dy);
    }
    cudaFree(dw);
    return 0;
}
