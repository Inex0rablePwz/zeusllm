// ZeusLLM — тайловые транспонированные плотные матрицы (repack на загрузке) и быстрый tgemv для M<=8 / M=1.
// Формат: kind 0 = F32, kind 1 = Q8_0 (int8 + fp32 scale на 32-блок). Тайл 32 строки × 32 k:
// элемент (r, k) лежит в [kb=k>>5][rt=r>>5][lane=r&31][j=k&31], т.е. 32 значения k одного lane — подряд.
#pragma once
#include <cstdint>
namespace zeus::cuda {
struct TMat {
    int kind = -1;       // -1 = нет, 0 = F32, 1 = Q8_0 (int8 + scales)
    int rows = 0;
    int rows_pad = 0;
    int cols = 0;
    void* data = nullptr;
    float* scales = nullptr;
    uint64_t bytes = 0;
};
// y[M][rows] = x[M][cols] * W[rows][cols]^T, W в тайловом транспонированном формате.
int tgemv(int kind, const void* data, const float* scales, const float* x, float* y, float* partial, int M, int rows,
          int cols, void* stream);
// Q8_0 TMat с предквантованным x (per-32: xq [M][cols] int8, xsc [M][cols/32] float).
int tgemv_q8_pre(const void* data, const float* scales, const void* xq, const float* xsc, float* y, float* partial,
                 int M, int rows, int cols, void* stream);
// HC down Q8_0 + fused reduce/silu/inject: rows = lr + hc, cols кратен 256; partial — буфер >= 64*8*(rows).
int hc_down_apply_q8(const void* data, const float* scales, const float* x, float* lo, float* inject, float* partial,
                     int M, int rows, int cols, int lr, int hc, void* stream);
// prequant: xq [M][cols] int8 (per-32 блоки), xsc [M][cols/32] float; дополнительно пишет xq_lo/xsc_lo для lo.
int hc_down_apply_q8_pre(const void* data, const float* scales, const void* xq, const float* xsc, float* lo,
                         float* inject, float* partial, void* xq_lo, void* xsc_lo, int M, int rows, int cols, int lr,
                         int hc, void* stream);
// HC up Q8_0 (строки переставлены r' = e*hc + s) + fused mean_gate: x_lo[M][cols], xn[M][hc][ne], mixed[M][ne].
int hc_up_fuse_q8(const void* data, const float* scales, const float* x_lo, const float* xn, float* mixed, int M,
                  int rows, int cols, int hc, void* stream, void* xq_out = nullptr, void* xsc_out = nullptr,
                  void* xsum_out = nullptr);
int hc_up_fuse_q8_pre(const void* data, const float* scales, const void* xq_lo, const float* xsc_lo, const float* xn,
                      float* mixed, int M, int rows, int cols, int hc, void* stream, void* xq_out = nullptr,
                      void* xsc_out = nullptr, void* xsum_out = nullptr);
// shared-expert down Q8_0 (rows=ne, cols=n_ff) + fused reduce + sigmoid(sgate)*add в out[M][rows].
int shexp_down_add_q8(const void* data, const float* scales, const float* x, const float* sgate, float* out,
                      float* partial, int M, int rows, int cols, void* stream);
void tmat_warmup();
}  // namespace zeus::cuda
