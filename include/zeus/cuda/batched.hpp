// ZeusLLM — батчевые GEMV для M<=8 токенов (верификация MTP, короткий prefill): одно чтение веса на M активаций.
#pragma once
#include <cstdint>

namespace zeus::cuda {
// y[M][rows] = W[rows, cols] * x[M][cols]; x — [M][cols], y — [M][rows].
int gemv_batched_dispatch(uint32_t gguf_type, const void* w, const float* x, float* y, int rows, int cols, int M);
}  // namespace zeus::cuda
