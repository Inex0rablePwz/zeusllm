// ZeusLLM — FP16 tensor-core GEMM для Ampere (sm_86), mma.sync.aligned.m16n8k16.
#pragma once

namespace zeus::cuda {

// Y[M x N] (fp32, row-major) = A[M x K] (fp16, row-major) * W[N x K]^T (fp16, row-major).
// M кратно 128, N кратно 64, K кратно 32. Возвращает 0 при успехе, код CUDA-ошибки иначе.
int gemm_f16_mma(const void* a_f16, const void* w_f16, float* y, int m, int n, int k);

}  // namespace zeus::cuda
