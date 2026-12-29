// ZeusLLM — мультитокенные MoE-ядра (все M*k пар экспертов за один запуск, x в shared).
#pragma once
#include <cstdint>
namespace zeus::cuda {
// gate_up: x_tokens[M][cols], y[M*k][rows] = silu(gate)*up для пар p=m*k+e (ids[M*k]).
// Пока поддержан IQ3_S; возвращает 0 при запуске, -1 если тип не поддержан.
int moe_gateup_multi(uint32_t gguf_type, const void* wg, const void* wu, const int* ids, size_t exp_off,
                     const float* x_tokens, float* y, int M, int k, int rows, int cols, void* stream,
                     const void* xq_pre = nullptr, const void* xsc_pre = nullptr, void* xq_hid_out = nullptr,
                     void* xsc_hid_out = nullptr);
// down: hid[M*k][cols], y[M*k][rows].
int moe_down_multi(uint32_t gguf_type, const void* w, const int* ids, size_t exp_off, const float* hid, float* y,
                   int M, int k, int rows, int cols, void* stream, const void* xq_hid = nullptr,
                   const void* xsc_hid = nullptr);
void moe_fast_warmup();
}  // namespace zeus::cuda
