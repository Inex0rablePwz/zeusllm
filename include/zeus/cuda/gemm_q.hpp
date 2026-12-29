// ZeusLLM — fused dequant→fp16→tensor-core GEMM для батчевого verify/prefill (M<=16, K кратен 256).
#pragma once
#include <cstdint>
namespace zeus::cuda {
// Y[M][N] = X[M][K] * W[N][K]^T; W — квантованный тензор GGUF (упакованные Q6_K 224Б / IQ3_S 112Б).
int gemm_quant_dispatch(uint32_t gguf_type, const void* w, const float* x, float* y, int M, int N, int K);
// Прогрев перед захватом CUDA Graph: выделяет fp16-буфер X и загружает все инстанциации ядер (cudaMalloc/ленивая
// загрузка модулей внутри capture запрещены).
int dense_dp4a_gemm(uint32_t gguf_type, const void* w, const float* x, float* y, int M, int N, int K);
int dense_dp4a_gemm_pre(uint32_t gguf_type, const void* w, const void* xq, const void* xsc, const void* xsum,
                        float* y, int M, int N, int K);
int quantize_head_q6k_to_q4sym(const void* w6, void* wq4, int rows, int cols, void* stream);
int head_q4sym_gemm(const void* wq4, const float* x, float* y, int rows, int cols, void* stream, int M = 1);
void gemm_quant_init(int max_floats);
}  // namespace zeus::cuda
