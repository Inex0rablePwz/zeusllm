// ZeusLLM — CUDA-ядра GEMV для sm_86 (Ampere).
// Один варп считает одну строку матрицы; деквант на лету в регистрах.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "zeus/gguf.hpp"

namespace zeus::cuda { cudaStream_t g_zeus_stream = nullptr; }
#define ZS (::zeus::cuda::g_zeus_stream)

#include "zeus/cuda/gemv.hpp"

namespace zeus::cuda {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float half_at(const uint8_t* p) {
    uint16_t bits;
    memcpy(&bits, p, 2);
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}

// Q8_0: 32 значения в блоке (fp16 scale + 32 int8). 2 строки на варп-пару; при малом числе строк —
// split-K (WPR варпов на пару строк, WPR in {1,2,4,8}), чтобы занять все SM (иначе rows=260 -> 33 блока).
__global__ void gemv_q8_0_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int rows, int cols, int wpr) {
    __shared__ float sh0[8], sh1[8];
    const int lane = threadIdx.x & 31;
    const int warp_in = threadIdx.x >> 5;  // 0..7
    const int pairs_per_block = 8 / wpr;
    const int pair = blockIdx.x * pairs_per_block + warp_in / wpr;
    const int split = warp_in % wpr;
    const int r = pair * 2;
    const bool active = r < rows;
    const int nblocks = cols >> 5;
    const size_t row_stride = static_cast<size_t>(nblocks) * 34;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (active) {
        const uint8_t* row0 = w + static_cast<size_t>(r) * row_stride;
        const bool has1 = (r + 1) < rows;
        const uint8_t* row1 = has1 ? row0 + row_stride : row0;
        for (int b = split; b < nblocks; b += wpr) {
            const float xv = x[b * 32 + lane];
            const uint8_t* b0 = row0 + b * 34;
            const uint8_t* b1 = row1 + b * 34;
            const float s0 = half_at(b0);
            const float s1 = has1 ? half_at(b1) : 0.0f;
            const int q0 = static_cast<int8_t>(b0[2 + lane]);
            const int q1 = has1 ? static_cast<int8_t>(b1[2 + lane]) : 0;
            acc0 += s0 * static_cast<float>(q0) * xv;
            acc1 += s1 * static_cast<float>(q1) * xv;
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
    }
    if (lane == 0) { sh0[warp_in] = acc0; sh1[warp_in] = acc1; }
    __syncthreads();
    if (split == 0 && lane == 0 && active) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < wpr; ++k) { s0 += sh0[warp_in + k]; s1 += sh1[warp_in + k]; }
        y[r] = s0;
        if (r + 1 < rows) y[r + 1] = s1;
    }
}

// Q4_K: 256 значений в суперблоке (8 подблоков по 32). 8 варпов/строку не делаем: один варп, по 8 значений на lane.
__device__ __forceinline__ void q4k_scale_min(int k, const uint8_t* sc, int& s, int& m) {
    if (k < 4) {
        s = sc[k] & 63;
        m = sc[k + 4] & 63;
    } else {
        s = (sc[k + 4] & 0x0F) | ((sc[k - 4] >> 6) << 4);
        m = (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4);
    }
}

__global__ void gemv_q4_k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;  // по 256 значений
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * nblocks * 144;
        float acc = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* blk = row + b * 144;
            const float d = half_at(blk);
            const float dmin = half_at(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* q = blk + 16;
            // 4 куска по 64 значения; в куске 32 байта qs: младшие тетрады -> [0..31], старшие -> [32..63].
            // lane читает q[lane] (l = lane): даёт элемент lane (low) и lane+32 (high) в каждом куске.
            for (int c = 0; c < 4; ++c) {
                int s1, m1, s2, m2;
                q4k_scale_min(c * 2 + 0, sc, s1, m1);
                q4k_scale_min(c * 2 + 1, sc, s2, m2);
                const uint8_t qb = q[c * 32 + lane];
                const int lo = qb & 0x0F;
                const int hi = qb >> 4;
                const int base = b * 256 + c * 64;
                acc += (d * s1 * lo - dmin * m1) * x[base + lane];
                acc += (d * s2 * hi - dmin * m2) * x[base + 32 + lane];
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}

// Q6_K v5: упакованный блок 224 Б (ql 128, qh 64, scales 16, fp16 d, паддинг).
// X (cols) грузится в shared один раз на блок, затем 8 варпов × RPW строк читают его оттуда —
// убирает повторные чтения X из L2 (для output head 248320×2048: 0.73→0.41 мс).
struct Q6KBlock {
    uint2 ql, qh;
    int8_t sc;
    float d;
};

__device__ __forceinline__ Q6KBlock q6k_load(const uint8_t* __restrict__ blk, int ql_in_blk, int qh_in_blk,
                                             int sc_idx) {
    Q6KBlock r;
    r.ql = __ldcs(reinterpret_cast<const uint2*>(blk + ql_in_blk));
    r.qh = __ldcs(reinterpret_cast<const uint2*>(blk + qh_in_blk));
    r.sc = static_cast<int8_t>(__ldcs(reinterpret_cast<const signed char*>(blk + 192 + sc_idx)));
    const uint16_t dbits = __ldcs(reinterpret_cast<const unsigned short*>(blk + 208));
    r.d = __half2float(*reinterpret_cast<const __half*>(&dbits));
    return r;
}

__device__ __forceinline__ float q6k_dot(const Q6KBlock& blk, int shift, int high_nib,
                                         const float4& xa, const float4& xb) {
    const uint32_t qlw[2] = {blk.ql.x, blk.ql.y};
    const uint32_t qhw[2] = {blk.qh.x, blk.qh.y};
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float dot = 0.0f;
#pragma unroll
    for (int wd = 0; wd < 2; ++wd) {
        const uint32_t qlword = qlw[wd];
        const uint32_t qhword = qhw[wd];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int qbyte = static_cast<int>((qlword >> (8 * i)) & 0xFFu);
            const int hbyte = static_cast<int>((qhword >> (8 * i)) & 0xFFu);
            const int nib = high_nib ? (qbyte >> 4) : (qbyte & 0x0F);
            const int q = nib | (((hbyte >> shift) & 3) << 4);
            dot += static_cast<float>(q - 32) * xv[wd * 4 + i];
        }
    }
    return blk.d * static_cast<float>(blk.sc) * dot;
}

__global__ void __launch_bounds__(256) gemv_q6_k_kernel(const uint8_t* __restrict__ w,
                                                        const float* __restrict__ x, float* __restrict__ y,
                                                        int rows, int cols) {
    extern __shared__ float xs[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < cols; i += 256) xs[i] = __ldg(x + i);
    __syncthreads();
    const int nblocks = cols >> 8;
    const size_t row_stride = static_cast<size_t>(nblocks) * 224;
    const int half = lane >> 4;
    const int lh = lane & 15;
    const int ql_in_blk = half * 64 + (lh & 7) * 8;
    const int qh_in_blk = 128 + half * 32 + (lane & 3) * 8;
    const int shift = 2 * ((lh >> 2) & 3);
    const int high_nib = lh >= 8;
    const int sc_idx = half * 8 + (lh >> 1);
    const int xbase = half * 128 + lh * 8;
    const int base = blockIdx.x * 16 + warp * 2;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = base + rr;
        if (r >= rows) continue;
        const uint8_t* row = w + static_cast<size_t>(r) * row_stride;
        float acc = 0.0f;
        Q6KBlock c = q6k_load(row, ql_in_blk, qh_in_blk, sc_idx);
        for (int b = 0; b < nblocks; ++b) {
            Q6KBlock n;
            if (b + 1 < nblocks) n = q6k_load(row + (b + 1) * 224, ql_in_blk, qh_in_blk, sc_idx);
            const float4 xa = *reinterpret_cast<const float4*>(&xs[b * 256 + xbase]);
            const float4 xb = *reinterpret_cast<const float4*>(&xs[b * 256 + xbase + 4]);
            acc += q6k_dot(c, shift, high_nib, xa, xb);
            c = n;
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}

__global__ void __launch_bounds__(256) head_gather_q6k_kernel(const uint8_t* __restrict__ w,
                                                              const int* __restrict__ ids, int count,
                                                              const float* __restrict__ x, float* __restrict__ logits,
                                                              int rows, int cols) {
    extern __shared__ __align__(16) float xs[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < cols; i += 256) xs[i] = __ldg(x + i);
    __syncthreads();
    const int nblocks = cols >> 8;
    const size_t row_stride = static_cast<size_t>(nblocks) * 224;
    const int half = lane >> 4, lh = lane & 15;
    const int ql_in_blk = half * 64 + (lh & 7) * 8;
    const int qh_in_blk = 128 + half * 32 + (lane & 3) * 8;
    const int shift = 2 * ((lh >> 2) & 3), high_nib = lh >= 8, sc_idx = half * 8 + (lh >> 1);
    const int xbase = half * 128 + lh * 8;
    const int base_idx = blockIdx.x * 32 + warp * 4;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int idx = base_idx + rr;
        if (idx >= count) continue;
        const int r = ids[idx];
        if (r < 0 || r >= rows) continue;
        const uint8_t* row = w + static_cast<size_t>(r) * row_stride;
        Q6KBlock c = q6k_load(row, ql_in_blk, qh_in_blk, sc_idx);
        float acc = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            Q6KBlock n;
            if (b + 1 < nblocks) n = q6k_load(row + (b + 1) * 224, ql_in_blk, qh_in_blk, sc_idx);
            const float4 xa = *reinterpret_cast<const float4*>(&xs[b * 256 + xbase]);
            const float4 xb = *reinterpret_cast<const float4*>(&xs[b * 256 + xbase + 4]);
            acc += q6k_dot(c, shift, high_nib, xa, xb);
            c = n;
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[idx] = acc;
    }
}

}  // namespace

int gemv_q8_0(const void* w, const float* x, float* y, int rows, int cols) {
    const int pairs = (rows + 1) / 2;
    int wpr = 1;
    if (pairs < 512) wpr = 8;
    else if (pairs < 1024) wpr = 4;
    else if (pairs < 4096) wpr = 2;
    const int ppr = 8 / wpr;
    const int blocks = (pairs + ppr - 1) / ppr;
    gemv_q8_0_kernel<<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols, wpr);
    return static_cast<int>(cudaGetLastError());
}

int gemv_q4_k(const void* w, const float* x, float* y, int rows, int cols) {
    const int threads = 256;
    int blocks = (rows + (threads / 32) - 1) / (threads / 32);
    if (blocks > 4096) blocks = 4096;
    gemv_q4_k_kernel<<<blocks, threads, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

int gemv_q6_k(const void* w, const float* x, float* y, int rows, int cols) {
    const int blocks = (rows + 15) / 16;
    gemv_q6_k_kernel<<<blocks, 256, static_cast<size_t>(cols) * sizeof(float), ZS>>>(
        static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace zeus::cuda

// ===================== IQ3_S GEMV (упакованный блок 112 Б, 256 значений) =====================
// Раскладка блока IQ3_S: d(0..1), qs(2..65), qh(66..73), signs(74..105), scales(106..109), паддинг до 112.
// lane l: sb = l>>2 (подблок 32 значений), ll = l&3 (группа из 8 значений) -> значения l*8 .. l*8+7.
namespace zeus::cuda {
namespace {
#include "iq_tables_dev.cuh"

__global__ void gemv_iq3_s_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
    __shared__ uint32_t sgrid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sgrid[i] = kZeus_iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;
    const int sb = lane >> 2;
    const int ll = lane & 3;
    const int p = sb >> 1;
    const int half = sb & 1;
    const int qs_off = 2 + p * 16 + half * 8 + 2 * ll;
    const int qh_off = 66 + sb;
    const int signs_off = 74 + p * 8 + half * 4 + ll;  // == 74 + lane
    const int scales_off = 106 + p;
    const int shift1 = 8 - 2 * ll;
    const int shift2 = 7 - 2 * ll;
    const size_t row_stride = static_cast<size_t>(nblocks) * 112;
    for (int r = warp * 2; r < rows; r += nwarps * 2) {
        const uint8_t* row0 = w + static_cast<size_t>(r) * row_stride;
        const bool has1 = (r + 1) < rows;
        const uint8_t* row1 = has1 ? row0 + row_stride : row0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* b0 = row0 + b * 112;
            const uint8_t* b1 = row1 + b * 112;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8 + 4));
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            // Читаем метаданные обоих рядов (по 1 байту на поле лейна).
            const uint8_t qh0 = b0[qh_off], qh1 = b1[qh_off];
            const uint8_t sg0 = b0[signs_off], sg1 = b1[signs_off];
            const uint8_t sc0 = b0[scales_off], sc1 = b1[scales_off];
            const uint8_t qs0a = b0[qs_off], qs0b = b0[qs_off + 1];
            const uint8_t qs1a = b1[qs_off], qs1b = b1[qs_off + 1];
            uint16_t d0h, d1h;
            memcpy(&d0h, b0, 2);
            memcpy(&d1h, b1, 2);
            const float d0 = half_at(reinterpret_cast<const uint8_t*>(&d0h));
            const float d1 = half_at(reinterpret_cast<const uint8_t*>(&d1h));
            const int n0 = half ? (sc0 >> 4) : (sc0 & 0xF);
            const int n1 = half ? (sc1 >> 4) : (sc1 & 0xF);
            const float db0 = d0 * (1.0f + 2.0f * n0);
            const float db1 = d1 * (1.0f + 2.0f * n1);
            const uint32_t i0a = qs0a | ((qh0 << shift1) & 256u);
            const uint32_t i0b = qs0b | ((qh0 << shift2) & 256u);
            const uint32_t i1a = qs1a | ((qh1 << shift1) & 256u);
            const uint32_t i1b = qs1b | ((qh1 << shift2) & 256u);
            const uint32_t g0a = sgrid[i0a], g0b = sgrid[i0b];
            const uint32_t g1a = sgrid[i1a], g1b = sgrid[i1b];
            float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0a = ((g0a >> (8 * j)) & 0xFF) * ((sg0 & (1u << j)) ? -1.0f : 1.0f);
                const float v0b = ((g0b >> (8 * j)) & 0xFF) * ((sg0 & (1u << (j + 4))) ? -1.0f : 1.0f);
                const float v1a = ((g1a >> (8 * j)) & 0xFF) * ((sg1 & (1u << j)) ? -1.0f : 1.0f);
                const float v1b = ((g1b >> (8 * j)) & 0xFF) * ((sg1 & (1u << (j + 4))) ? -1.0f : 1.0f);
                dot0 += v0a * xv[j] + v0b * xv[j + 4];
                dot1 += v1a * xv[j] + v1b * xv[j + 4];
            }
            acc0 += db0 * dot0;
            acc1 += db1 * dot1;
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        if (lane == 0) {
            y[r] = acc0;
            if (has1) y[r + 1] = acc1;
        }
    }
}
}  // namespace

int gemv_iq3_s(const void* w, const float* x, float* y, int rows, int cols) {
    const int threads = 256;
    int blocks = (rows + (threads / 32) - 1) / (threads / 32);
    if (blocks > 4096) blocks = 4096;
    gemv_iq3_s_kernel<<<blocks, threads, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda

namespace zeus::cuda {
namespace {
__global__ void dequant_iq3_s_f16_kernel(const uint8_t* __restrict__ w, __half* __restrict__ out, int nblocks) {
    __shared__ uint32_t sgrid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sgrid[i] = kZeus_iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int sb = lane >> 2;
    const int ll = lane & 3;
    const int p = sb >> 1;
    const int half = sb & 1;
    const int qs_off = 2 + p * 16 + half * 8 + 2 * ll;
    const int qh_off = 66 + sb;
    const int signs_off = 74 + lane;
    const int scales_off = 106 + p;
    const int shift1 = 8 - 2 * ll;
    const int shift2 = 7 - 2 * ll;
    for (int blk_idx = warp; blk_idx < nblocks; blk_idx += nwarps) {
        const uint8_t* b = w + static_cast<size_t>(blk_idx) * 112;
        uint16_t dh;
        memcpy(&dh, b, 2);
        const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
        const uint8_t qh = b[qh_off];
        const uint8_t sg = b[signs_off];
        const uint8_t sc = b[scales_off];
        const int nib = half ? (sc >> 4) : (sc & 0xF);
        const float db = d * (1.0f + 2.0f * nib);
        const uint32_t i1 = b[qs_off] | ((qh << shift1) & 256u);
        const uint32_t i2 = b[qs_off + 1] | ((qh << shift2) & 256u);
        const uint32_t g1 = sgrid[i1], g2 = sgrid[i2];
        __half hv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v1 = ((g1 >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
            const float v2 = ((g2 >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
            hv[j] = __float2half_rn(db * v1);
            hv[j + 4] = __float2half_rn(db * v2);
        }
        uint4 pack;
        memcpy(&pack, hv, 16);
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(blk_idx) * 256 + lane * 8) = pack;
    }
}
}  // namespace

int dequant_iq3_s_f16(const void* w_packed, void* out_f16, int nblocks) {
    const int threads = 256;
    int blocks = (nblocks + 7) / 8;
    if (blocks > 4096) blocks = 4096;
    dequant_iq3_s_f16_kernel<<<blocks, threads, 0, ZS>>>(static_cast<const uint8_t*>(w_packed),
                                                  static_cast<__half*>(out_f16), nblocks);
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda

namespace zeus::cuda {
namespace {
// Кодбук IQ4_NL (стандартные 16 значений формата, симметричный).
__device__ __constant__ int8_t kIq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
__global__ void gemv_iq4_xs_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                   float* __restrict__ y, int rows, int cols) {
    __shared__ int8_t sLut[16];
    if (threadIdx.x < 16) sLut[threadIdx.x] = kIq4nl[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;
    const int sb = lane >> 2, ll = lane & 3;
    const size_t row_stride = static_cast<size_t>(nblocks) * 136;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * row_stride;
        float acc = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* blk = row + b * 136;
            uint16_t dh, sh16;
            memcpy(&dh, blk, 2); memcpy(&sh16, blk + 2, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            const int ls = ((blk[4 + (sb >> 1)] >> (4 * (sb & 1))) & 0x0F) | (((sh16 >> (2 * sb)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            uint32_t q4;
            memcpy(&q4, blk + 8 + 16 * sb + 4 * ll, 4);
            const int base = b * 256 + sb * 32 + ll * 4;
            const float4 xl = *reinterpret_cast<const float4*>(x + base);
            const float4 xh = *reinterpret_cast<const float4*>(x + base + 16);
            const float xl4[4] = {xl.x, xl.y, xl.z, xl.w};
            const float xh4[4] = {xh.x, xh.y, xh.z, xh.w};
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int byte = (q4 >> (8 * j)) & 0xFF;
                dot += static_cast<float>(sLut[byte & 0xF]) * xl4[j];
                dot += static_cast<float>(sLut[byte >> 4]) * xh4[j];
            }
            acc += dl * dot;
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}
}  // namespace
int gemv_iq4_xs(const void* w, const float* x, float* y, int rows, int cols) {
    int blocks = (rows + 7) / 8; if (blocks > 4096) blocks = 4096;
    gemv_iq4_xs_kernel<<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda

// ===================== IQ2 GEMV (IQ2_XXS 66 Б, IQ2_XS 74 Б, IQ2_S 82 Б) =====================
// Один lane = одна группа из 8 значений (lane*8..lane*8+7); 32 lane = 256 значений блока.
// Грид (256/512/1024 x uint64) и таблица знаков копируются из constant в shared: в варпе индексы расходятся.
namespace zeus::cuda {
namespace {
#include "iq_tables_dev.cuh"

// ВАЖНО: не (g >> 8*j) по uint64 — nvcc генерит медленные SHF.R.U64 + I2F.U64.
// Разбиваем на два u32: сдвиги 32-битные, конверсия I2F.U32.
__device__ __forceinline__ float dot_grid8(uint64_t g, uint8_t sg, const float* xv) {
    const uint32_t lo = static_cast<uint32_t>(g);
    const uint32_t hi = static_cast<uint32_t>(g >> 32);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = static_cast<float>((lo >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
        const float v1 = static_cast<float>((hi >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
        dot = fmaf(v0, xv[j], dot);
        dot = fmaf(v1, xv[j + 4], dot);
    }
    return dot;
}

// IQ2_XXS: d(0..1) + qs[64] (2..65). ib=lane>>2 (0..7), l=lane&3.
// byte idx = qs[8*ib+l]; a1 = u32 qs[8*ib+4..7] (биты 0..27 — 4x7 знаков, 28..31 — масштаб).
__global__ void gemv_iq2_xxs_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                    float* __restrict__ y, int rows, int cols) {
    __shared__ uint64_t sgrid[256];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sgrid[i] = kZeus_iq2xxs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t row_stride = static_cast<size_t>(nblocks) * 66;
    for (int r = warp * 2; r < rows; r += nwarps * 2) {
        const uint8_t* row0 = w + static_cast<size_t>(r) * row_stride;
        const bool has1 = (r + 1) < rows;
        const uint8_t* row1 = has1 ? row0 + row_stride : row0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* b0 = row0 + b * 66;
            const uint8_t* b1 = row1 + b * 66;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8 + 4));
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            uint16_t d0h, d1h;
            memcpy(&d0h, b0, 2); memcpy(&d1h, b1, 2);
            const float d0 = half_at(reinterpret_cast<const uint8_t*>(&d0h));
            const float d1 = half_at(reinterpret_cast<const uint8_t*>(&d1h));
            uint32_t a0, a1;
            memcpy(&a0, b0 + 2 + 8 * ib + 4, 4);
            memcpy(&a1, b1 + 2 + 8 * ib + 4, 4);
            const float db0 = d0 * (0.5f + static_cast<float>(a0 >> 28)) * 0.25f;
            const float db1 = d1 * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            const uint64_t g0 = sgrid[b0[2 + 8 * ib + l]];
            const uint64_t g1 = sgrid[b1[2 + 8 * ib + l]];
            const uint8_t sg0 = ssigns[(a0 >> (7 * l)) & 127];
            const uint8_t sg1 = ssigns[(a1 >> (7 * l)) & 127];
            acc0 += db0 * dot_grid8(g0, sg0, xv);
            acc1 += db1 * dot_grid8(g1, sg1, xv);
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        if (lane == 0) {
            y[r] = acc0;
            if (has1) y[r + 1] = acc1;
        }
    }
}

// IQ2_XS: d(0..1) + qs[32] u16 (2..65) + scales[8] (66..73). lane = 4*ib+l.
// q16 = qs[lane]; idx = q16 & 511; sign = ksigns[q16 >> 9]; scale = nibble scales[ib] (l<2 — младший).
__global__ void gemv_iq2_xs_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                   float* __restrict__ y, int rows, int cols) {
    __shared__ uint64_t sgrid[512];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sgrid[i] = kZeus_iq2xs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t row_stride = static_cast<size_t>(nblocks) * 74;
    for (int r = warp * 2; r < rows; r += nwarps * 2) {
        const uint8_t* row0 = w + static_cast<size_t>(r) * row_stride;
        const bool has1 = (r + 1) < rows;
        const uint8_t* row1 = has1 ? row0 + row_stride : row0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* b0 = row0 + b * 74;
            const uint8_t* b1 = row1 + b * 74;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8 + 4));
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            uint16_t d0h, d1h;
            memcpy(&d0h, b0, 2); memcpy(&d1h, b1, 2);
            const float d0 = half_at(reinterpret_cast<const uint8_t*>(&d0h));
            const float d1 = half_at(reinterpret_cast<const uint8_t*>(&d1h));
            uint16_t q0, q1;
            memcpy(&q0, b0 + 2 + 2 * lane, 2);
            memcpy(&q1, b1 + 2 + 2 * lane, 2);
            const int sc0 = b0[66 + ib], sc1 = b1[66 + ib];
            const int n0 = (l < 2) ? (sc0 & 0x0F) : (sc0 >> 4);
            const int n1 = (l < 2) ? (sc1 & 0x0F) : (sc1 >> 4);
            const float db0 = d0 * (0.5f + static_cast<float>(n0)) * 0.25f;
            const float db1 = d1 * (0.5f + static_cast<float>(n1)) * 0.25f;
            const uint64_t g0 = sgrid[q0 & 511];
            const uint64_t g1 = sgrid[q1 & 511];
            const uint8_t sg0 = ssigns[q0 >> 9];
            const uint8_t sg1 = ssigns[q1 >> 9];
            acc0 += db0 * dot_grid8(g0, sg0, xv);
            acc1 += db1 * dot_grid8(g1, sg1, xv);
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        if (lane == 0) {
            y[r] = acc0;
            if (has1) y[r + 1] = acc1;
        }
    }
}

// IQ2_S: d(0..1) + qs[64] (2..65: qs[0..31] индексы, qs[32..63] знаки) + qh[8] (66..73) + scales[8] (74..81).
// idx = qs[lane] | (((qh[ib] >> (2*l)) & 3) << 8); sign = qs[32+lane]; scale = nibble scales[ib].
__global__ void gemv_iq2_s_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
    __shared__ uint64_t sgrid[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) sgrid[i] = kZeus_iq2s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t row_stride = static_cast<size_t>(nblocks) * 82;
    for (int r = warp * 2; r < rows; r += nwarps * 2) {
        const uint8_t* row0 = w + static_cast<size_t>(r) * row_stride;
        const bool has1 = (r + 1) < rows;
        const uint8_t* row1 = has1 ? row0 + row_stride : row0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* b0 = row0 + b * 82;
            const uint8_t* b1 = row1 + b * 82;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8 + 4));
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            uint16_t d0h, d1h;
            memcpy(&d0h, b0, 2); memcpy(&d1h, b1, 2);
            const float d0 = half_at(reinterpret_cast<const uint8_t*>(&d0h));
            const float d1 = half_at(reinterpret_cast<const uint8_t*>(&d1h));
            const uint8_t qh0 = b0[66 + ib], qh1 = b1[66 + ib];
            const int sc0 = b0[74 + ib], sc1 = b1[74 + ib];
            const int n0 = (l < 2) ? (sc0 & 0x0F) : (sc0 >> 4);
            const int n1 = (l < 2) ? (sc1 & 0x0F) : (sc1 >> 4);
            const float db0 = d0 * (0.5f + static_cast<float>(n0)) * 0.25f;
            const float db1 = d1 * (0.5f + static_cast<float>(n1)) * 0.25f;
            const uint32_t i0 = b0[2 + lane] | (((qh0 >> (2 * l)) & 3u) << 8);
            const uint32_t i1 = b1[2 + lane] | (((qh1 >> (2 * l)) & 3u) << 8);
            const uint64_t g0 = sgrid[i0], g1 = sgrid[i1];
            const uint8_t sg0 = b0[34 + lane], sg1 = b1[34 + lane];
            acc0 += db0 * dot_grid8(g0, sg0, xv);
            acc1 += db1 * dot_grid8(g1, sg1, xv);
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        if (lane == 0) {
            y[r] = acc0;
            if (has1) y[r + 1] = acc1;
        }
    }
}
}  // namespace

int gemv_iq2_xxs(const void* w, const float* x, float* y, int rows, int cols) {
    int blocks = (rows + 15) / 16; if (blocks > 4096) blocks = 4096;
    gemv_iq2_xxs_kernel<<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
int gemv_iq2_xs(const void* w, const float* x, float* y, int rows, int cols) {
    int blocks = (rows + 15) / 16; if (blocks > 4096) blocks = 4096;
    gemv_iq2_xs_kernel<<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
int gemv_iq2_s(const void* w, const float* x, float* y, int rows, int cols) {
    int blocks = (rows + 15) / 16; if (blocks > 4096) blocks = 4096;
    gemv_iq2_s_kernel<<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda

// ===================== Q5_K GEMV (блок 176 Б) =====================
// d(0..1)/dmin(2..3), scales[12](4..15), qh[32](16..47), qs[128](48..175). 4 куска по 64 значения.
namespace zeus::cuda {
namespace {
__global__ void gemv_q5_k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;
    const size_t row_stride = static_cast<size_t>(nblocks) * 176;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * row_stride;
        float acc = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* blk = row + b * 176;
            const float d = half_at(blk);
            const float dmin = half_at(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            const int qhb = qh[lane];
            int u1 = 1, u2 = 2;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int s1, m1, s2, m2;
                q4k_scale_min(c * 2 + 0, sc, s1, m1);
                q4k_scale_min(c * 2 + 1, sc, s2, m2);
                const uint8_t qb = ql[c * 32 + lane];
                const int hi1 = (qhb & u1) ? 16 : 0;
                const int hi2 = (qhb & u2) ? 16 : 0;
                const int base = b * 256 + c * 64;
                acc += (d * s1 * ((qb & 0x0F) + hi1) - dmin * m1) * x[base + lane];
                acc += (d * s2 * ((qb >> 4) + hi2) - dmin * m2) * x[base + 32 + lane];
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}
}  // namespace

int gemv_q5_k(const void* w, const float* x, float* y, int rows, int cols) {
    int blocks = (rows + 7) / 8; if (blocks > 4096) blocks = 4096;
    gemv_q5_k_kernel<<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda

// ===================== IQ1_M GEMV (блок 56 Б, грид iq1s_grid[2048] int8) =====================
// qs[32](0..31), qh[16](32..47), scales[8](48..55). lane=ib*4+l (ib 0..7, l 0..3).
namespace zeus::cuda {
namespace {
#include "iq_tables_dev.cuh"

__device__ __forceinline__ float dot_grid8_i8(uint64_t g, const float* xv) {
    const uint32_t lo = static_cast<uint32_t>(g);
    const uint32_t hi = static_cast<uint32_t>(g >> 32);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = static_cast<float>(static_cast<int8_t>((lo >> (8 * j)) & 0xFF));
        const float v1 = static_cast<float>(static_cast<int8_t>((hi >> (8 * j)) & 0xFF));
        dot = fmaf(v0, xv[j], dot);
        dot = fmaf(v1, xv[j + 4], dot);
    }
    return dot;
}

__global__ void gemv_iq1_m_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
    __shared__ uint64_t sgrid[2048];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) sgrid[i] = kZeus_iq1s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const int shift_sc = 6 * (ib & 1) + (l < 2 ? 0 : 3);   // 6-битное поле в 16-битном слове scales
    const int sc_word_off = 48 + 2 * (ib >> 1);
    const int qh_off = 32 + 2 * ib + (l >> 1);
    const int shift_qh = (l & 1) ? 4 : 8;
    const int delta_bit = (l & 1) ? 0x80 : 0x08;
    const size_t row_stride = static_cast<size_t>(nblocks) * 56;
    for (int r = warp * 2; r < rows; r += nwarps * 2) {
        const uint8_t* row0 = w + static_cast<size_t>(r) * row_stride;
        const bool has1 = (r + 1) < rows;
        const uint8_t* row1 = has1 ? row0 + row_stride : row0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* b0 = row0 + b * 56;
            const uint8_t* b1 = row1 + b * 56;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8 + 4));
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float xsum = xv[0] + xv[1] + xv[2] + xv[3] + xv[4] + xv[5] + xv[6] + xv[7];
            // fp16-масштаб dd собирается из 4 старших/средних полубайтов 4 слов scales.
            uint2 sc0, sc1;
            memcpy(&sc0, b0 + 48, 8);
            memcpy(&sc1, b1 + 48, 8);
            const uint32_t s00 = sc0.x & 0xFFFF, s01 = sc0.x >> 16, s02 = sc0.y & 0xFFFF, s03 = sc0.y >> 16;
            const uint32_t s10 = sc1.x & 0xFFFF, s11 = sc1.x >> 16, s12 = sc1.y & 0xFFFF, s13 = sc1.y >> 16;
            const uint16_t scale0 = static_cast<uint16_t>((s00 >> 12) | ((s01 >> 8) & 0xF0) | ((s02 >> 4) & 0xF00) | (s03 & 0xF000));
            const uint16_t scale1 = static_cast<uint16_t>((s10 >> 12) | ((s11 >> 8) & 0xF0) | ((s12 >> 4) & 0xF00) | (s13 & 0xF000));
            const float dd0 = half_at(reinterpret_cast<const uint8_t*>(&scale0));
            const float dd1 = half_at(reinterpret_cast<const uint8_t*>(&scale1));
            uint16_t sw0, sw1;
            memcpy(&sw0, b0 + sc_word_off, 2);
            memcpy(&sw1, b1 + sc_word_off, 2);
            const float dl0 = dd0 * static_cast<float>(2 * ((sw0 >> shift_sc) & 7) + 1);
            const float dl1 = dd1 * static_cast<float>(2 * ((sw1 >> shift_sc) & 7) + 1);
            const uint8_t qh0 = b0[qh_off], qh1 = b1[qh_off];
            const uint32_t i0 = b0[lane] | ((qh0 << shift_qh) & 0x700u);
            const uint32_t i1 = b1[lane] | ((qh1 << shift_qh) & 0x700u);
            const float delta0 = (qh0 & delta_bit) ? -0.125f : 0.125f;
            const float delta1 = (qh1 & delta_bit) ? -0.125f : 0.125f;
            const float d0 = dot_grid8_i8(sgrid[i0], xv) + delta0 * xsum;
            const float d1 = dot_grid8_i8(sgrid[i1], xv) + delta1 * xsum;
            acc0 += dl0 * d0;
            acc1 += dl1 * d1;
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        if (lane == 0) {
            y[r] = acc0;
            if (has1) y[r + 1] = acc1;
        }
    }
}
}  // namespace

int gemv_iq1_m(const void* w, const float* x, float* y, int rows, int cols) {
    int blocks = (rows + 15) / 16; if (blocks > 4096) blocks = 4096;
    gemv_iq1_m_kernel<<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda


// ===================== F32 / BF16 / IQ3_XXS GEMV =====================
namespace zeus::cuda {
namespace {
__device__ __forceinline__ float block_sum_d(float v, float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (wid == 0) r = warp_sum(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    return sh[0];
}
__global__ void gemv_f32_kernel(const float* __restrict__ w, const float* __restrict__ x,
                                float* __restrict__ y, int rows, int cols) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += row[c] * x[c];
    acc = block_sum_d(acc, sh);
    if (threadIdx.x == 0) y[r] = acc;
}

__global__ void gemv_bf16_kernel(const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int rows, int cols) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* row = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += __bfloat162float(row[c]) * x[c];
    acc = block_sum_d(acc, sh);
    if (threadIdx.x == 0) y[r] = acc;
}

// IQ3_XXS (98 Б): d(0..1) + qs[64](2..65) + scales_signs[32](66..97). 8 подблоков по 32 значения.
// lane = ib*4 + ll (ib 0..7, ll 0..3) -> значения lane*8..lane*8+7 (4 из g1, 4 из g2).
__device__ __forceinline__ float dot4_sign(uint32_t g, uint8_t sg, const float* xv) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = static_cast<float>((g >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
        acc = fmaf(v, xv[j], acc);
    }
    return acc;
}

__global__ void gemv_iq3_xxs_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                    float* __restrict__ y, int rows, int cols) {
    __shared__ uint32_t sgrid[256];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sgrid[i] = kZeus_iq3xxs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, ll = lane & 3;
    const int qs_off = 2 + 8 * ib + 2 * ll;
    const int aux_off = 66 + 4 * ib;
    const size_t row_stride = static_cast<size_t>(nblocks) * 98;
    for (int r = warp * 2; r < rows; r += nwarps * 2) {
        const uint8_t* row0 = w + static_cast<size_t>(r) * row_stride;
        const bool has1 = (r + 1) < rows;
        const uint8_t* row1 = has1 ? row0 + row_stride : row0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* b0 = row0 + b * 98;
            const uint8_t* b1 = row1 + b * 98;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + b * 256 + lane * 8 + 4));
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            uint16_t d0h, d1h;
            memcpy(&d0h, b0, 2); memcpy(&d1h, b1, 2);
            const float d0 = half_at(reinterpret_cast<const uint8_t*>(&d0h));
            const float d1 = half_at(reinterpret_cast<const uint8_t*>(&d1h));
            uint32_t aux0, aux1;
            memcpy(&aux0, b0 + aux_off, 4);
            memcpy(&aux1, b1 + aux_off, 4);
            const float db0 = d0 * (0.5f + static_cast<float>(aux0 >> 28)) * 0.5f;
            const float db1 = d1 * (0.5f + static_cast<float>(aux1 >> 28)) * 0.5f;
            const uint8_t sg0 = ssigns[(aux0 >> (7 * ll)) & 127];
            const uint8_t sg1 = ssigns[(aux1 >> (7 * ll)) & 127];
            const uint32_t g0a = sgrid[b0[qs_off]], g0b = sgrid[b0[qs_off + 1]];
            const uint32_t g1a = sgrid[b1[qs_off]], g1b = sgrid[b1[qs_off + 1]];
            const float dot0 = dot4_sign(g0a, sg0, xv) + dot4_sign(g0b, static_cast<uint8_t>(sg0 >> 4), xv + 4);
            const float dot1 = dot4_sign(g1a, sg1, xv) + dot4_sign(g1b, static_cast<uint8_t>(sg1 >> 4), xv + 4);
            acc0 += db0 * dot0;
            acc1 += db1 * dot1;
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        if (lane == 0) {
            y[r] = acc0;
            if (has1) y[r + 1] = acc1;
        }
    }
}

// Дополнительные форматы GGUF для плотных моделей (Q2_K/Q3_K/IQ1_S/Q2_0).
// Один варп на строку; lane обрабатывает 8 подряд идущих столбцов, шаг 256.
template <int RAW>
__device__ __forceinline__ void decode8_extra(const uint8_t* __restrict__ rowp, int col, float* v) {
    if constexpr (RAW == 42) {  // Q2_0: блок 64 (18 Б)
        const uint8_t* sb = rowp + static_cast<size_t>(col >> 6) * 18;
        const int off = col & 63, t = off >> 3;
        const float d = half_at(sb);
        const uint8_t* qs = sb + 2;
        const uint32_t q = static_cast<uint32_t>(qs[2 * t]) | (static_cast<uint32_t>(qs[2 * t + 1]) << 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * (static_cast<float>((q >> (2 * j)) & 3) - 1.0f);
    } else if constexpr (RAW == 10) {  // Q2_K: блок 256 (84 Б)
        const uint8_t* sb = rowp + static_cast<size_t>(col >> 8) * 84;
        const int off = col & 255, t = off >> 3, g = t >> 2, l = t & 3;
        const uint8_t s = sb[t >> 1];
        const float d = half_at(sb + 80) * static_cast<float>(s & 15);
        const float m = half_at(sb + 82) * static_cast<float>(s >> 4);
        const uint8_t* qs = sb + 16 + 32 * (g >> 2) + 8 * l;
        const int sh = 2 * (g & 3);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * static_cast<float>((qs[j] >> sh) & 3) - m;
    } else if constexpr (RAW == 11) {  // Q3_K: блок 256 (110 Б)
        const uint8_t* sb = rowp + static_cast<size_t>(col >> 8) * 110;
        const int off = col & 255, t = off >> 3, g = t >> 2, l = t & 3, r = t >> 1;
        const uint8_t* hmask = sb;
        const uint8_t* qs = sb + 32 + 32 * (g >> 2) + 8 * l;
        const uint8_t* scales = sb + 96;
        const int s = ((scales[r % 8] >> (4 * (r / 8))) & 15) | (((scales[8 + r % 4] >> (2 * (r / 4))) & 3) << 4);
        const float dl = half_at(sb + 108) * static_cast<float>(s - 32);
        const int sh = 2 * (g & 3);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = (qs[j] >> sh) & 3;
            const int hb = (hmask[8 * l + j] & (1 << g)) ? 0 : 4;
            v[j] = dl * static_cast<float>(q - hb);
        }
    } else if constexpr (RAW == 19) {  // IQ1_S: блок 256 (50 Б)
        const uint8_t* sb = rowp + static_cast<size_t>(col >> 8) * 50;
        const int off = col & 255, t = off >> 3, grp = t >> 2, l = t & 3;
        const uint32_t h = static_cast<uint32_t>(sb[34 + 2 * grp]) | (static_cast<uint32_t>(sb[35 + 2 * grp]) << 8);
        const float d = half_at(sb) * static_cast<float>(2 * ((h >> 12) & 7) + 1);
        const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t index = static_cast<uint32_t>(sb[2 + t]) | (((h >> (3 * l)) & 7u) << 8);
        const uint64_t gr = kZeus_iq1s_grid[index];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t gv = static_cast<int8_t>((gr >> (8 * j)) & 0xFFull);
            v[j] = d * (static_cast<float>(gv) + delta);
        }
    }
}

template <int RAW>
__global__ void __launch_bounds__(256) gemv_extra_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                         float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int block_elems = (RAW == 42) ? 64 : 256;
    const int block_bytes = (RAW == 42) ? 18 : (RAW == 10 ? 84 : (RAW == 11 ? 110 : 50));
    const size_t row_bytes = static_cast<size_t>(cols / block_elems) * block_bytes;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* rowp = w + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int base = 0; base < cols; base += 256) {
            const int col = base + lane * 8;
            if (col >= cols) continue;
            float v[8];
            decode8_extra<RAW>(rowp, col, v);
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + col));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + col + 4));
            acc = fmaf(v[0], xa.x, acc); acc = fmaf(v[1], xa.y, acc);
            acc = fmaf(v[2], xa.z, acc); acc = fmaf(v[3], xa.w, acc);
            acc = fmaf(v[4], xb.x, acc); acc = fmaf(v[5], xb.y, acc);
            acc = fmaf(v[6], xb.z, acc); acc = fmaf(v[7], xb.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}

}  // namespace

int gemv_f32(const void* w, const float* x, float* y, int rows, int cols) {
    gemv_f32_kernel<<<rows, 256, 0, ZS>>>(static_cast<const float*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
int gemv_bf16(const void* w, const float* x, float* y, int rows, int cols) {
    gemv_bf16_kernel<<<rows, 256, 0, ZS>>>(static_cast<const __nv_bfloat16*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
int gemv_iq3_xxs(const void* w, const float* x, float* y, int rows, int cols) {
    int blocks = (rows + 15) / 16; if (blocks > 4096) blocks = 4096;
    gemv_iq3_xxs_kernel<<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

int gemv_dispatch(uint32_t t, const void* w, const float* x, float* y, int rows, int cols) {
    switch (static_cast<GgufType>(t)) {
        case GgufType::F32: return gemv_f32(w, x, y, rows, cols);
        case GgufType::F16: return -100;
        case GgufType::BF16: return gemv_bf16(w, x, y, rows, cols);
        case GgufType::Q8_0: return gemv_q8_0(w, x, y, rows, cols);
        case GgufType::Q4_K: return gemv_q4_k(w, x, y, rows, cols);
        case GgufType::Q5_K: return gemv_q5_k(w, x, y, rows, cols);
        case GgufType::Q6_K: return gemv_q6_k(w, x, y, rows, cols);
        case GgufType::IQ3_S: return gemv_iq3_s(w, x, y, rows, cols);
        case GgufType::IQ3_XXS: return gemv_iq3_xxs(w, x, y, rows, cols);
        case GgufType::IQ4_XS: return gemv_iq4_xs(w, x, y, rows, cols);
        case GgufType::IQ2_XXS: return gemv_iq2_xxs(w, x, y, rows, cols);
        case GgufType::IQ2_XS: return gemv_iq2_xs(w, x, y, rows, cols);
        case GgufType::IQ2_S: return gemv_iq2_s(w, x, y, rows, cols);
        case GgufType::IQ1_M: return gemv_iq1_m(w, x, y, rows, cols);
        case GgufType::Q2_K: { int blocks = (rows + 7) / 8; if (blocks > 4096) blocks = 4096;
            gemv_extra_kernel<10><<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
            return static_cast<int>(cudaGetLastError()); }
        case GgufType::Q3_K: { int blocks = (rows + 7) / 8; if (blocks > 4096) blocks = 4096;
            gemv_extra_kernel<11><<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
            return static_cast<int>(cudaGetLastError()); }
        case GgufType::IQ1_S: { int blocks = (rows + 7) / 8; if (blocks > 4096) blocks = 4096;
            gemv_extra_kernel<19><<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
            return static_cast<int>(cudaGetLastError()); }
        case GgufType::Q2_0: { int blocks = (rows + 7) / 8; if (blocks > 4096) blocks = 4096;
            gemv_extra_kernel<42><<<blocks, 256, 0, ZS>>>(static_cast<const uint8_t*>(w), x, y, rows, cols);
            return static_cast<int>(cudaGetLastError()); }
        default: return -1;
    }
}
}  // namespace zeus::cuda

// ===================== MoE expert-aware GEMV (fused gate+up+swiglu / down) =====================
// grid = (ceil(rows/8), k): варп считает одну строку r эксперта e=blockIdx.y (id=ids[e]).
// Если wu != nullptr — одновременно читается строка up и результат = silu(gate)*up.
namespace zeus::cuda {
namespace {

__global__ void expert_q4k_kernel(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                  const int* __restrict__ ids, size_t exp_off, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int e = blockIdx.y;
    const int id = ids ? ids[e] : 0;
    const int nblocks = cols >> 8;
    const size_t row_stride = static_cast<size_t>(nblocks) * 144;
    const uint8_t* rg = wg + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride;
    const bool dual = (wu != nullptr);
    const float* xe = dual ? x : (x + static_cast<size_t>(e) * cols);
    const uint8_t* ru = dual ? (wu + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride) : rg;
    float ag = 0.0f, au = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* bg = rg + b * 144;
        const uint8_t* bu = ru + b * 144;
        const float dg = half_at(bg), dmg = half_at(bg + 2);
        const float du = dual ? half_at(bu) : 0.0f, dmu = dual ? half_at(bu + 2) : 0.0f;
        const uint8_t* scg = bg + 4; const uint8_t* qg = bg + 16;
        const uint8_t* scu = bu + 4; const uint8_t* qu = bu + 16;
        for (int c = 0; c < 4; ++c) {
            int s1, m1, s2, m2;
            q4k_scale_min(c * 2 + 0, scg, s1, m1);
            q4k_scale_min(c * 2 + 1, scg, s2, m2);
            const uint8_t qb = qg[c * 32 + lane];
            const int base = b * 256 + c * 64;
            const float xl = xe[base + lane], xh = xe[base + 32 + lane];
            ag += (dg * s1 * (qb & 0x0F) - dmg * m1) * xl;
            ag += (dg * s2 * (qb >> 4) - dmg * m2) * xh;
            if (dual) {
                q4k_scale_min(c * 2 + 0, scu, s1, m1);
                q4k_scale_min(c * 2 + 1, scu, s2, m2);
                const uint8_t ub = qu[c * 32 + lane];
                au += (du * s1 * (ub & 0x0F) - dmu * m1) * xl;
                au += (du * s2 * (ub >> 4) - dmu * m2) * xh;
            }
        }
    }
    ag = warp_sum(ag);
    if (dual) au = warp_sum(au);
    if (lane == 0) y[static_cast<size_t>(e) * rows + r] = dual ? (ag / (1.0f + expf(-ag))) * au : ag;
}

__global__ void expert_iq3_s_kernel(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                    const int* __restrict__ ids, size_t exp_off, const float* __restrict__ x,
                                    float* __restrict__ y, int rows, int cols) {
    __shared__ uint32_t sgrid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sgrid[i] = kZeus_iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int e = blockIdx.y;
    const int id = ids ? ids[e] : 0;
    const int nblocks = cols >> 8;
    const int sb = lane >> 2, ll = lane & 3;
    const int p = sb >> 1, half = sb & 1;
    const int qs_off = 2 + p * 16 + half * 8 + 2 * ll;
    const int qh_off = 66 + sb;
    const int signs_off = 74 + lane;
    const int scales_off = 106 + p;
    const int shift1 = 8 - 2 * ll, shift2 = 7 - 2 * ll;
    const size_t row_stride = static_cast<size_t>(nblocks) * 112;
    const uint8_t* rg = wg + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride;
    const bool dual = (wu != nullptr);
    const float* xe = dual ? x : (x + static_cast<size_t>(e) * cols);
    const uint8_t* ru = dual ? (wu + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride) : rg;
    float ag = 0.0f, au = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* b0 = rg + b * 112;
        const uint8_t* b1 = ru + b * 112;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8 + 4));
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        {
            uint16_t dh; memcpy(&dh, b0, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            const uint8_t qh = b0[qh_off], sg = b0[signs_off], sc = b0[scales_off];
            const int nib = half ? (sc >> 4) : (sc & 0xF);
            const float db = d * (1.0f + 2.0f * nib);
            const uint32_t i1 = b0[qs_off] | ((qh << shift1) & 256u);
            const uint32_t i2 = b0[qs_off + 1] | ((qh << shift2) & 256u);
            const uint32_t g1 = sgrid[i1], g2 = sgrid[i2];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = ((g1 >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
                const float v2 = ((g2 >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
                dot += v1 * xv[j] + v2 * xv[j + 4];
            }
            ag += db * dot;
        }
        if (dual) {
            uint16_t dh; memcpy(&dh, b1, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            const uint8_t qh = b1[qh_off], sg = b1[signs_off], sc = b1[scales_off];
            const int nib = half ? (sc >> 4) : (sc & 0xF);
            const float db = d * (1.0f + 2.0f * nib);
            const uint32_t i1 = b1[qs_off] | ((qh << shift1) & 256u);
            const uint32_t i2 = b1[qs_off + 1] | ((qh << shift2) & 256u);
            const uint32_t g1 = sgrid[i1], g2 = sgrid[i2];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = ((g1 >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
                const float v2 = ((g2 >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
                dot += v1 * xv[j] + v2 * xv[j + 4];
            }
            au += db * dot;
        }
    }
    ag = warp_sum(ag);
    if (dual) au = warp_sum(au);
    if (lane == 0) y[static_cast<size_t>(e) * rows + r] = dual ? (ag / (1.0f + expf(-ag))) * au : ag;
}

__device__ __forceinline__ float dot_grid8_8(uint64_t g, uint8_t sg, const float* xv) {
    const uint32_t lo = static_cast<uint32_t>(g);
    const uint32_t hi = static_cast<uint32_t>(g >> 32);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = static_cast<float>((lo >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
        const float v1 = static_cast<float>((hi >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
        dot = fmaf(v0, xv[j], dot);
        dot = fmaf(v1, xv[j + 4], dot);
    }
    return dot;
}

__global__ void expert_iq2_xxs_kernel(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                      const int* __restrict__ ids, size_t exp_off, const float* __restrict__ x,
                                      float* __restrict__ y, int rows, int cols) {
    __shared__ uint64_t sgrid[256];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sgrid[i] = kZeus_iq2xxs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int e = blockIdx.y;
    const int id = ids ? ids[e] : 0;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t row_stride = static_cast<size_t>(nblocks) * 66;
    const uint8_t* rg = wg + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride;
    const bool dual = (wu != nullptr);
    const float* xe = dual ? x : (x + static_cast<size_t>(e) * cols);
    const uint8_t* ru = dual ? (wu + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride) : rg;
    float ag = 0.0f, au = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* b0 = rg + b * 66;
        const uint8_t* b1 = ru + b * 66;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8 + 4));
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        {
            uint16_t dh; memcpy(&dh, b0, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            uint32_t a1; memcpy(&a1, b0 + 2 + 8 * ib + 4, 4);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            ag += db * dot_grid8_8(sgrid[b0[2 + 8 * ib + l]], ssigns[(a1 >> (7 * l)) & 127], xv);
        }
        if (dual) {
            uint16_t dh; memcpy(&dh, b1, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            uint32_t a1; memcpy(&a1, b1 + 2 + 8 * ib + 4, 4);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            au += db * dot_grid8_8(sgrid[b1[2 + 8 * ib + l]], ssigns[(a1 >> (7 * l)) & 127], xv);
        }
    }
    ag = warp_sum(ag);
    if (dual) au = warp_sum(au);
    if (lane == 0) y[static_cast<size_t>(e) * rows + r] = dual ? (ag / (1.0f + expf(-ag))) * au : ag;
}

__global__ void expert_iq2_xs_kernel(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                     const int* __restrict__ ids, size_t exp_off, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int cols) {
    __shared__ uint64_t sgrid[512];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sgrid[i] = kZeus_iq2xs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int e = blockIdx.y;
    const int id = ids ? ids[e] : 0;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t row_stride = static_cast<size_t>(nblocks) * 74;
    const uint8_t* rg = wg + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride;
    const bool dual = (wu != nullptr);
    const float* xe = dual ? x : (x + static_cast<size_t>(e) * cols);
    const uint8_t* ru = dual ? (wu + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride) : rg;
    float ag = 0.0f, au = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* b0 = rg + b * 74;
        const uint8_t* b1 = ru + b * 74;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8 + 4));
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        {
            uint16_t dh; memcpy(&dh, b0, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            uint16_t q16; memcpy(&q16, b0 + 2 + 2 * lane, 2);
            const int sc = b0[66 + ib];
            const int n = (l < 2) ? (sc & 0x0F) : (sc >> 4);
            const float db = d * (0.5f + static_cast<float>(n)) * 0.25f;
            ag += db * dot_grid8_8(sgrid[q16 & 511], ssigns[q16 >> 9], xv);
        }
        if (dual) {
            uint16_t dh; memcpy(&dh, b1, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            uint16_t q16; memcpy(&q16, b1 + 2 + 2 * lane, 2);
            const int sc = b1[66 + ib];
            const int n = (l < 2) ? (sc & 0x0F) : (sc >> 4);
            const float db = d * (0.5f + static_cast<float>(n)) * 0.25f;
            au += db * dot_grid8_8(sgrid[q16 & 511], ssigns[q16 >> 9], xv);
        }
    }
    ag = warp_sum(ag);
    if (dual) au = warp_sum(au);
    if (lane == 0) y[static_cast<size_t>(e) * rows + r] = dual ? (ag / (1.0f + expf(-ag))) * au : ag;
}

__global__ void expert_iq2_s_kernel(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                    const int* __restrict__ ids, size_t exp_off, const float* __restrict__ x,
                                    float* __restrict__ y, int rows, int cols) {
    __shared__ uint64_t sgrid[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) sgrid[i] = kZeus_iq2s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int e = blockIdx.y;
    const int id = ids ? ids[e] : 0;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t row_stride = static_cast<size_t>(nblocks) * 82;
    const uint8_t* rg = wg + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride;
    const bool dual = (wu != nullptr);
    const float* xe = dual ? x : (x + static_cast<size_t>(e) * cols);
    const uint8_t* ru = dual ? (wu + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride) : rg;
    float ag = 0.0f, au = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* b0 = rg + b * 82;
        const uint8_t* b1 = ru + b * 82;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8 + 4));
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        {
            uint16_t dh; memcpy(&dh, b0, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            const uint8_t qh = b0[66 + ib];
            const int sc = b0[74 + ib];
            const int n = (l < 2) ? (sc & 0x0F) : (sc >> 4);
            const float db = d * (0.5f + static_cast<float>(n)) * 0.25f;
            const uint32_t idx = b0[2 + lane] | (((qh >> (2 * l)) & 3u) << 8);
            ag += db * dot_grid8_8(sgrid[idx], b0[34 + lane], xv);
        }
        if (dual) {
            uint16_t dh; memcpy(&dh, b1, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            const uint8_t qh = b1[66 + ib];
            const int sc = b1[74 + ib];
            const int n = (l < 2) ? (sc & 0x0F) : (sc >> 4);
            const float db = d * (0.5f + static_cast<float>(n)) * 0.25f;
            const uint32_t idx = b1[2 + lane] | (((qh >> (2 * l)) & 3u) << 8);
            au += db * dot_grid8_8(sgrid[idx], b1[34 + lane], xv);
        }
    }
    ag = warp_sum(ag);
    if (dual) au = warp_sum(au);
    if (lane == 0) y[static_cast<size_t>(e) * rows + r] = dual ? (ag / (1.0f + expf(-ag))) * au : ag;
}

__global__ void expert_iq3_xxs_kernel(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                      const int* __restrict__ ids, size_t exp_off, const float* __restrict__ x,
                                      float* __restrict__ y, int rows, int cols) {
    __shared__ uint32_t sgrid[256];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sgrid[i] = kZeus_iq3xxs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int e = blockIdx.y;
    const int id = ids ? ids[e] : 0;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, ll = lane & 3;
    const int qs_off = 2 + 8 * ib + 2 * ll;
    const int aux_off = 66 + 4 * ib;
    const size_t row_stride = static_cast<size_t>(nblocks) * 98;
    const uint8_t* rg = wg + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride;
    const bool dual = (wu != nullptr);
    const float* xe = dual ? x : (x + static_cast<size_t>(e) * cols);
    const uint8_t* ru = dual ? (wu + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride) : rg;
    float ag = 0.0f, au = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* b0 = rg + b * 98;
        const uint8_t* b1 = ru + b * 98;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8 + 4));
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        {
            uint16_t dh; memcpy(&dh, b0, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            uint32_t aux; memcpy(&aux, b0 + aux_off, 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sg = ssigns[(aux >> (7 * ll)) & 127];
            const float dot = dot4_sign(sgrid[b0[qs_off]], sg, xv) +
                              dot4_sign(sgrid[b0[qs_off + 1]], static_cast<uint8_t>(sg >> 4), xv + 4);
            ag += db * dot;
        }
        if (dual) {
            uint16_t dh; memcpy(&dh, b1, 2);
            const float d = half_at(reinterpret_cast<const uint8_t*>(&dh));
            uint32_t aux; memcpy(&aux, b1 + aux_off, 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sg = ssigns[(aux >> (7 * ll)) & 127];
            const float dot = dot4_sign(sgrid[b1[qs_off]], sg, xv) +
                              dot4_sign(sgrid[b1[qs_off + 1]], static_cast<uint8_t>(sg >> 4), xv + 4);
            au += db * dot;
        }
    }
    ag = warp_sum(ag);
    if (dual) au = warp_sum(au);
    if (lane == 0) y[static_cast<size_t>(e) * rows + r] = dual ? (ag / (1.0f + expf(-ag))) * au : ag;
}

__global__ void expert_iq1_m_kernel(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                    const int* __restrict__ ids, size_t exp_off, const float* __restrict__ x,
                                    float* __restrict__ y, int rows, int cols) {
    __shared__ uint64_t sgrid[2048];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) sgrid[i] = kZeus_iq1s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int e = blockIdx.y;
    const int id = ids ? ids[e] : 0;
    const int nblocks = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const int shift_sc = 6 * (ib & 1) + (l < 2 ? 0 : 3);
    const int sc_word_off = 48 + 2 * (ib >> 1);
    const int qh_off = 32 + 2 * ib + (l >> 1);
    const int shift_qh = (l & 1) ? 4 : 8;
    const int delta_bit = (l & 1) ? 0x80 : 0x08;
    const size_t row_stride = static_cast<size_t>(nblocks) * 56;
    const uint8_t* rg = wg + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride;
    const bool dual = (wu != nullptr);
    const float* xe = dual ? x : (x + static_cast<size_t>(e) * cols);
    const uint8_t* ru = dual ? (wu + static_cast<size_t>(id) * exp_off + static_cast<size_t>(r) * row_stride) : rg;
    float ag = 0.0f, au = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* b0 = rg + b * 56;
        const uint8_t* b1 = ru + b * 56;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xe + b * 256 + lane * 8 + 4));
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float xsum = xv[0] + xv[1] + xv[2] + xv[3] + xv[4] + xv[5] + xv[6] + xv[7];
        {
            uint2 sc0; memcpy(&sc0, b0 + 48, 8);
            const uint32_t s00 = sc0.x & 0xFFFF, s01 = sc0.x >> 16, s02 = sc0.y & 0xFFFF, s03 = sc0.y >> 16;
            const uint16_t scale = static_cast<uint16_t>((s00 >> 12) | ((s01 >> 8) & 0xF0) | ((s02 >> 4) & 0xF00) | (s03 & 0xF000));
            const float dd = half_at(reinterpret_cast<const uint8_t*>(&scale));
            uint16_t sw; memcpy(&sw, b0 + sc_word_off, 2);
            const float dl = dd * static_cast<float>(2 * ((sw >> shift_sc) & 7) + 1);
            const uint8_t qh = b0[qh_off];
            const uint32_t idx = b0[lane] | ((qh << shift_qh) & 0x700u);
            const float delta = (qh & delta_bit) ? -0.125f : 0.125f;
            ag += dl * (dot_grid8_i8(sgrid[idx], xv) + delta * xsum);
        }
        if (dual) {
            uint2 sc0; memcpy(&sc0, b1 + 48, 8);
            const uint32_t s00 = sc0.x & 0xFFFF, s01 = sc0.x >> 16, s02 = sc0.y & 0xFFFF, s03 = sc0.y >> 16;
            const uint16_t scale = static_cast<uint16_t>((s00 >> 12) | ((s01 >> 8) & 0xF0) | ((s02 >> 4) & 0xF00) | (s03 & 0xF000));
            const float dd = half_at(reinterpret_cast<const uint8_t*>(&scale));
            uint16_t sw; memcpy(&sw, b1 + sc_word_off, 2);
            const float dl = dd * static_cast<float>(2 * ((sw >> shift_sc) & 7) + 1);
            const uint8_t qh = b1[qh_off];
            const uint32_t idx = b1[lane] | ((qh << shift_qh) & 0x700u);
            const float delta = (qh & delta_bit) ? -0.125f : 0.125f;
            au += dl * (dot_grid8_i8(sgrid[idx], xv) + delta * xsum);
        }
    }
    ag = warp_sum(ag);
    if (dual) au = warp_sum(au);
    if (lane == 0) y[static_cast<size_t>(e) * rows + r] = dual ? (ag / (1.0f + expf(-ag))) * au : ag;
}

}  // namespace

int moe_gemv_dual(uint32_t t, const void* wg, const void* wu, const int* ids, size_t exp_off,
                  const float* x, float* y, int rows, int cols, int k) {
    const dim3 grid((rows + 7) / 8, k, 1);
    const int blk = 256;
    switch (static_cast<GgufType>(t)) {
        case GgufType::Q4_K: expert_q4k_kernel<<<grid, blk, 0, ZS>>>((const uint8_t*)wg, (const uint8_t*)wu, ids, exp_off, x, y, rows, cols); break;
        case GgufType::IQ3_S: expert_iq3_s_kernel<<<grid, blk, 0, ZS>>>((const uint8_t*)wg, (const uint8_t*)wu, ids, exp_off, x, y, rows, cols); break;
        case GgufType::IQ2_XXS: expert_iq2_xxs_kernel<<<grid, blk, 0, ZS>>>((const uint8_t*)wg, (const uint8_t*)wu, ids, exp_off, x, y, rows, cols); break;
        case GgufType::IQ2_XS: expert_iq2_xs_kernel<<<grid, blk, 0, ZS>>>((const uint8_t*)wg, (const uint8_t*)wu, ids, exp_off, x, y, rows, cols); break;
        case GgufType::IQ2_S: expert_iq2_s_kernel<<<grid, blk, 0, ZS>>>((const uint8_t*)wg, (const uint8_t*)wu, ids, exp_off, x, y, rows, cols); break;
        case GgufType::IQ3_XXS: expert_iq3_xxs_kernel<<<grid, blk, 0, ZS>>>((const uint8_t*)wg, (const uint8_t*)wu, ids, exp_off, x, y, rows, cols); break;
        case GgufType::IQ1_M: expert_iq1_m_kernel<<<grid, blk, 0, ZS>>>((const uint8_t*)wg, (const uint8_t*)wu, ids, exp_off, x, y, rows, cols); break;
        default: return -1;
    }
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda

namespace zeus::cuda {
int head_gather_q6k(const void* w, const int* ids, int count, const float* x, float* logits, int rows, int cols) {
    if ((cols & 255) != 0 || count < 1) return -1;
    const int blocks = (count + 31) / 32;
    head_gather_q6k_kernel<<<blocks, 256, static_cast<size_t>(cols) * sizeof(float), ZS>>>(
        static_cast<const uint8_t*>(w), ids, count, x, logits, rows, cols);
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda

namespace zeus::cuda { void set_gemv_stream(void* s) { g_zeus_stream = reinterpret_cast<cudaStream_t>(s); } }
