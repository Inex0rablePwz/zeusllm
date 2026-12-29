// ZeusLLM — CUDA-ядра GEMV для Ampere (sm_86) по квантованным весам.
#pragma once

#include <cstdint>

namespace zeus::cuda {

// y[rows] = W_q8_0[rows, cols] * x[cols]; W в блоках Q8_0 (32 значения, 34 байта).
// Возвращает 0 при успехе, код CUDA-ошибки иначе.
int gemv_q8_0(const void* w, const float* x, float* y, int rows, int cols);

// То же для Q4_K (256 значений, 144 байта).
int gemv_q4_k(const void* w, const float* x, float* y, int rows, int cols);

// То же для Q6_K (упакованный блок 224 байта, 256 значений).
int gemv_q6_k(const void* w, const float* x, float* y, int rows, int cols);

// То же для IQ3_S (упакованный блок 112 байт, 256 значений).
int gemv_iq3_s(const void* w, const float* x, float* y, int rows, int cols);

// Деквант упакованных блоков IQ3_S (112 Б) в fp16 (для prefill/verify-пути: fp16 тайлы + mma).
// nblocks — число 256-значных блоков; out_f16 — nblocks*256 half.
int dequant_iq3_s_f16(const void* w_packed, void* out_f16, int nblocks);

// GEMV для IQ4_XS (блок 136 Б, 256 значений).
int gemv_iq4_xs(const void* w, const float* x, float* y, int rows, int cols);

// F32 / BF16 / IQ3_XXS (98 Б).
int gemv_f32(const void* w, const float* x, float* y, int rows, int cols);
int gemv_bf16(const void* w, const float* x, float* y, int rows, int cols);
int gemv_iq3_xxs(const void* w, const float* x, float* y, int rows, int cols);

// Универсальный диспетчер по типу тензора GGUF (GgufType raw). Возвращает 0 / код ошибки.
int gemv_dispatch(uint32_t gguf_type, const void* w, const float* x, float* y, int rows, int cols);

// MoE-эксперты: grid.y = слот эксперта (0..k-1), id = ids[e] (device) или 0 если ids==nullptr.
// wg и wu — базовые указатели gate/up (или down при wu==nullptr); exp_off — байт на эксперта.
// dual (wu != nullptr): y[e*rows + r] = silu(gate_dot) * up_dot (fused gate+up+swiglu).
// single (wu == nullptr): y[e*rows + r] = dot(down_row, x).
int moe_gemv_dual(uint32_t gguf_type, const void* wg, const void* wu, const int* ids, size_t exp_off,
                  const float* x, float* y, int rows, int cols, int k);

// Сбор логits только по выбранным строкам Q6_K-головы (draft vocab): logits[idx] = dot(W[ids[idx]], x).
int head_gather_q6k(const void* w_packed, const int* ids, int count, const float* x, float* logits, int rows, int cols);

// Поток по умолчанию для всех ядер GEMV (нужен для захвата CUDA graph; nullptr = legacy stream 0).
void set_gemv_stream(void* stream);

// GEMV для IQ2_XXS (66 Б), IQ2_XS (74 Б), IQ2_S (82 Б), IQ1_M (56 Б) — блок 256 значений.
int gemv_iq2_xxs(const void* w, const float* x, float* y, int rows, int cols);
int gemv_iq2_xs(const void* w, const float* x, float* y, int rows, int cols);
int gemv_iq2_s(const void* w, const float* x, float* y, int rows, int cols);
// Q5_K (176 Б) и IQ1_M (56 Б).
int gemv_q5_k(const void* w, const float* x, float* y, int rows, int cols);
int gemv_iq1_m(const void* w, const float* x, float* y, int rows, int cols);

}  // namespace zeus::cuda
