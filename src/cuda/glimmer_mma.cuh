// ZeusLLM — INT8-ядро (IMMA + dp4a) для плотных моделей Glimmer.
// Активации квантуются по строке (один fp32-масштаб на токен) в int8; веса декодируются из GGUF на лету
// в int8-коды с целочисленными множителями на блок; IMMA/dp4a копят int32 на 256 колонок,
// после чего результат переводится в fp32 с fp16-масштабом веса и масштабом активации.
#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace zeus::cuda {

// Внутренний формат веса после конвертации при загрузке: int5-коды ([-15,15]) с
// целочисленным множителем на 32-группу и fp32-масштабом на 256-блок, плитка 64x256.
constexpr uint32_t GL_Q5G32 = 250u;

// Размер блока веса в VRAM (байт) после выравнивания до 8; 0 — не поддерживается MMA-путём.
inline int gl_padded_sb(uint32_t type) {
    switch (type) {
        case 8: return 48;
        case 42: return 32;
        case 10: return 96;
        case 11: return 112;
        case 12: return 144;
        case 14: return 224;
        case 16: return 80;
        case 17: return 80;
        case 18: return 112;
        case 19: return 64;
        case 21: return 112;
        case 22: return 96;
        case 23: return 144;
        case 29: return 64;
        default: return 0;
    }
}

// Квантование x[T][K] (fp32) -> xq[Tpad][K] int8 + sx[Tpad] fp32 (amax по строке / 127);
// строки [T, Tpad) заполняются нулями.
void glimmer_quantize_x(const float* x, int T, int Tpad, int K, int8_t* xq, float* sx,
                        cudaStream_t stream);

// Число сплитов K (по 256-блокам) для GEMV; partial должен вмещать splits*rows float.
int glimmer_gemv_splits(int rows, int cols);

// y[rows] = W[rows][cols] * x (один токен, dp4a). xq[0..cols), sx[0].
void glimmer_gemv_int8(const void* w, uint32_t type, int rows, int cols, int row_bytes,
                       const int8_t* xq, const float* sx, float* y, float* partial, int splits,
                       cudaStream_t stream);

// y[T][rows] = x[T][cols] * W[rows][cols]^T (int8 IMMA). Tpad кратен 16/64; строки [T,Tpad) — нули.
// Конвертация исходного GGUF-тензора (раскладка pfdev::sb_bytes_dev) в GL_Q5G32.
void glimmer_convert_q5g32(const void* raw, uint32_t type, int rows, int cols,
                           size_t raw_row_bytes, void* out, cudaStream_t stream);

// partial (>= 4M float) используется для split-K при Tpad<=16; можно nullptr (без split-K).
void glimmer_gemm_int8(const void* w, uint32_t type, int rows, int cols, int row_bytes,
                       const int8_t* xq, const float* sx, float* y, int T, int Tpad,
                       cudaStream_t stream, float* partial = nullptr);

}  // namespace zeus::cuda
