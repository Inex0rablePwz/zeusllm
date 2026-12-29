// ZeusLLM — быстрый repack плотных квантованных весов (Q4_K/Q5_K/Q6_K) для батчевого GEMM (M<=16, prefill позже):
// пре-вычисленные float-масштабы на подблок, значения lane-мажорно (8 значений на lane подряд, uint4 store).
#pragma once
#include <cstdint>
namespace zeus::cuda {
enum QFastKind { QF_NONE = 0, QF_Q4K = 1, QF_Q5K = 2, QF_Q6K = 3, QF_IQ4XS = 4 };
struct QFast {
    int kind = QF_NONE;
    int rows = 0;
    int cols = 0;
    void* data = nullptr;
    uint64_t bytes = 0;
};
// Сборка fast-формата из сырых блоков GGUF (mmap). Возвращает true при успехе.
bool qfast_build(int gguf_raw_type, const uint8_t* src, int rows, int cols, QFast* out);
// Y[M][N] = X[M][K] * W[N][K]^T; out[M][N]; M 1..16; N кратен 32; K кратен 256.
int qfast_gemm(const QFast* qf, const float* x, float* y, int M, int N, int K);
void qfast_init(int max_floats);
void qfast_warmup();
}  // namespace zeus::cuda
