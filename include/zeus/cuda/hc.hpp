// ZeusLLM — быстрый HC-путь qwen4exp (Q8_0): batched down (split-K + reduce/silu) и up (LR -> hc*ne).
#pragma once
#include <cstdint>
namespace zeus::cuda {
// partial[split][M][rows] = X[M][cols] * W_q8_0[rows][cols]^T (split-K по cols; cols кратен split*32).
int hc_down_q8_split(const void* w, const float* x, float* partial, int M, int rows, int cols, int split, void* stream);
// lo[M][lr], inject[M][hc] из partial[split][M][rows], rows = lr + hc.
int hc_prep_reduce(const float* partial, float* lo, float* inject, int M, int lr, int hc, int split, float inv_hc,
                   void* stream);
// y[M][rows] = X[M][cols] * W_q8_0[rows][cols]^T (cols кратен 32, обычно 256).
int hc_up_q8(const void* w, const float* x, float* y, int M, int rows, int cols, void* stream);
// Прогрев всех инстанциаций и буферов перед захватом CUDA Graph (внутри capture нельзя cudaMalloc/ленивую загрузку).
void hc_warmup();
}  // namespace zeus::cuda
