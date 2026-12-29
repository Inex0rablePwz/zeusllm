// zeus-bench-gemv — микробенчмарк CUDA GEMV (Q8_0/Q4_K/Q6_K) на реальном тензоре из GGUF.
// Использование: zeus-bench-gemv <model.gguf> [--tensor NAME] [--iters 50]
// Если tensor не задан — берёт самый большой подходящий тензор Q8_0/Q4_K/Q6_K.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "zeus/cuda/gemv.hpp"
#include "zeus/gguf.hpp"
#include "zeus/quant.hpp"

using namespace zeus;

static double now_ms() {
    cudaDeviceSynchronize();
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: zeus-bench-gemv <model.gguf> [--tensor NAME] [--iters N]\n");
        return 2;
    }
    std::string path = argv[1], want;
    int iters = 50;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tensor" && i + 1 < argc) want = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
    }
    try {
        GgufFile f(path);
        const TensorInfo* best = nullptr;
        for (const auto& t : f.tensors()) {
            bool supported = t.type == GgufType::Q8_0 || t.type == GgufType::Q4_K || t.type == GgufType::Q6_K ||
                             t.type == GgufType::IQ3_S || t.type == GgufType::IQ4_XS ||
                             t.type == GgufType::IQ2_XXS || t.type == GgufType::IQ2_XS || t.type == GgufType::IQ2_S ||
                             t.type == GgufType::Q5_K || t.type == GgufType::IQ1_M;
            if (!supported || t.dims.size() < 2 || t.n_bytes == 0) continue;
            if (!want.empty()) {
                if (t.name == want) { best = &t; break; }
                continue;
            }
            if (!best || t.n_bytes > best->n_bytes) best = &t;
        }
        if (!best) { std::fprintf(stderr, "tensor not found\n"); return 1; }
        const TensorInfo& t = *best;
        const int cols = static_cast<int>(t.dims[0]);   // быстрая ось = столбцы
        const int rows = static_cast<int>(t.n_elements / cols);
        std::printf("tensor %s: %s, %dx%d, %.2f MiB, iters=%d\n", t.name.c_str(),
                    gguf_type_traits(t.type).name, rows, cols, t.n_bytes / 1048576.0, iters);

        std::vector<float> x(cols), y_cpu(rows), y_gpu(rows);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : x) v = dist(rng);

        // CPU-эталон: первые 8 строк.
        const int check_rows = std::min(rows, 8);
        {
            std::vector<float> row(cols), dec(cols);
            for (int r = 0; r < check_rows; ++r) {
                const uint8_t* p = f.tensor_data(t) + static_cast<size_t>(r) * (t.n_bytes / rows);
                dequant_row(t.type, p, cols, dec.data());
                double acc = 0;
                for (int c = 0; c < cols; ++c) acc += static_cast<double>(dec[c]) * x[c];
                y_cpu[r] = static_cast<float>(acc);
            }
        }

        // Для Q6_K ZeusLLM грузит веса в упакованном виде: блок 210 Б -> 224 Б (выравнивание полей под LDG.64/128).
        std::vector<uint8_t> packed;
        const uint8_t* src_w = f.tensor_data(t);
        size_t w_bytes = t.n_bytes;
        if (t.type == GgufType::Q6_K) {
            const size_t nblocks = t.n_elements / 256;
            packed.resize(nblocks * 224, 0);
            for (size_t b = 0; b < nblocks; ++b) std::memcpy(packed.data() + b * 224, src_w + b * 210, 210);
            src_w = packed.data();
            w_bytes = packed.size();
        } else if (t.type == GgufType::IQ3_S) {
            const size_t nblocks = t.n_elements / 256;
            packed.resize(nblocks * 112, 0);
            for (size_t b = 0; b < nblocks; ++b) std::memcpy(packed.data() + b * 112, src_w + b * 110, 110);
            src_w = packed.data();
            w_bytes = packed.size();
        }

        void* dw = nullptr;
        float *dx = nullptr, *dy = nullptr;
        cudaMalloc(&dw, w_bytes);
        cudaMalloc(&dx, cols * sizeof(float));
        cudaMalloc(&dy, rows * sizeof(float));
        cudaMemcpy(dw, src_w, w_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), cols * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(dy, 0, rows * sizeof(float));

        auto launch = [&]() -> int {
            switch (t.type) {
                case GgufType::Q8_0: return cuda::gemv_q8_0(dw, dx, dy, rows, cols);
                case GgufType::Q4_K: return cuda::gemv_q4_k(dw, dx, dy, rows, cols);
                case GgufType::Q6_K: return cuda::gemv_q6_k(dw, dx, dy, rows, cols);
                case GgufType::IQ3_S: return cuda::gemv_iq3_s(dw, dx, dy, rows, cols);
                case GgufType::IQ4_XS: return cuda::gemv_iq4_xs(dw, dx, dy, rows, cols);
                case GgufType::IQ2_XXS: return cuda::gemv_iq2_xxs(dw, dx, dy, rows, cols);
                case GgufType::IQ2_XS: return cuda::gemv_iq2_xs(dw, dx, dy, rows, cols);
                case GgufType::IQ2_S: return cuda::gemv_iq2_s(dw, dx, dy, rows, cols);
                case GgufType::Q5_K: return cuda::gemv_q5_k(dw, dx, dy, rows, cols);
                case GgufType::IQ1_M: return cuda::gemv_iq1_m(dw, dx, dy, rows, cols);
                default: return -1;
            }
        };
        int rc = launch();
        if (rc != 0) { std::fprintf(stderr, "cuda launch error %d\n", rc); return 1; }
        cudaDeviceSynchronize();
        cudaMemcpy(y_gpu.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost);
        double max_abs = 0.0, max_rel = 0.0;
        for (int r = 0; r < check_rows; ++r) {
            double diff = std::fabs(static_cast<double>(y_gpu[r]) - y_cpu[r]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / (std::fabs(y_cpu[r]) + 1e-6));
        }
        std::printf("check (first %d rows): max_abs=%.6g max_rel=%.6g\n", check_rows, max_abs, max_rel);

        // Разогрев, затем замер.
        for (int i = 0; i < 5; ++i) launch();
        double t0 = now_ms();
        for (int i = 0; i < iters; ++i) launch();
        double t1 = now_ms();
        double total_ms = t1 - t0;
        double per_ms = total_ms / iters;
        double gbps = (t.n_bytes / 1e9) / (per_ms / 1e3);
        std::printf("time %.3f ms/iter (total %.1f ms) -> effective %.1f GB/s (logical tensor bytes)\n",
                    per_ms, total_ms, gbps);
        if (max_rel > 1e-3) { std::fprintf(stderr, "dequant mismatch!\n"); return 1; }
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
