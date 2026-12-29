// ZeusLLM — мультитокенные MoE-ядра для всех GSQ/IQ типов экспертов: все M*k пар за один запуск,
// x (скрытое токена для gate_up / скрытое пары для down) в shared в транспонированном виде
// [b][j8][lane32] (чтение без bank-конфликтов), grid.y = M*k, 1 варп = строка веса.
#include "zeus/cuda/moe_fast.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>

namespace zeus::cuda {
namespace {

#include "iq_tables_dev.cuh"

__device__ __forceinline__ float half_at(const uint8_t* p) {
    uint16_t bits;
    memcpy(&bits, p, 2);
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float dot4_sign(uint32_t g, uint8_t sg, const float* xv) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = static_cast<float>((g >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
        acc = fmaf(v, xv[j], acc);
    }
    return acc;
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
__device__ __forceinline__ void q4k_scale_min(int k, const uint8_t* sc, int& s, int& m) {
    if (k < 4) { s = sc[k] & 63; m = sc[k + 4] & 63; }
    else { s = (sc[k + 4] & 0x0F) | ((sc[k - 4] >> 6) << 4); m = (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4); }
}

__device__ __forceinline__ uint32_t swar_neg4(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x00204081u) & 0x01010101u;
    const uint32_t m = b * 0xFFu;
    return (g ^ m) + b;
}
__device__ __forceinline__ int dp4a8(uint32_t glo, uint32_t ghi, uint2 xw) {
    return __dp4a(static_cast<int>(glo), static_cast<int>(xw.x), 0) +
           __dp4a(static_cast<int>(ghi), static_cast<int>(xw.y), 0);
}

// Транспонированный индекс x в shared-блоке 256 значений: [j8][lane32].
__device__ __forceinline__ int tr_idx(int pos) { return (pos & 7) * 32 + (pos >> 3); }

template <int T> struct Traits;

// Q4_K (type 12), bsz 144
template <> struct Traits<12> {
    static constexpr int bsz = 144;
    static constexpr int table_bytes = 0;
    static constexpr bool use_i8 = true;
    static __device__ __forceinline__ void load_tables(uint8_t*, int) {}
    static __device__ __forceinline__ float dot_block_i8(const uint8_t* b0, int lane, const uint8_t* sm,
                                                          const uint8_t* xb, float xsl) {
        const uint4 meta = __ldg(reinterpret_cast<const uint4*>(b0));
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&meta.x));
        const int g = lane >> 2;
        const int sh = (g & 3) * 8;
        const uint32_t y = (meta.y >> sh) & 0xFFu;
        const uint32_t z = (meta.z >> sh) & 0xFFu;
        const uint32_t w = (meta.w >> sh) & 0xFFu;
        const bool hi = (g >= 4);
        const int sc = hi ? static_cast<int>(((w & 0x0Fu) | ((y >> 6) << 4))) : static_cast<int>(y & 0x3Fu);
        const int mn = hi ? static_cast<int>(((w >> 4) | ((z >> 6) << 4))) : static_cast<int>(z & 0x3Fu);
        const int off = 16 + (g >> 1) * 32 + (lane & 3) * 8;
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(b0 + off));
        const int qsh = (g & 1) ? 4 : 0;
        const uint32_t w0 = (q.x >> qsh) & 0x0F0F0F0Fu;
        const uint32_t w1 = (q.y >> qsh) & 0x0F0F0F0Fu;
        const uint2 xw = *reinterpret_cast<const uint2*>(xb + lane * 8);
        const int dot = __dp4a(static_cast<int>(w0), static_cast<int>(xw.x), 0) +
                        __dp4a(static_cast<int>(w1), static_cast<int>(xw.y), 0);
        const int isum = __dp4a(0x01010101, static_cast<int>(xw.x), 0) +
                         __dp4a(0x01010101, static_cast<int>(xw.y), 0);
        return xsl * (dd.x * static_cast<float>(sc) * static_cast<float>(dot) -
                      dd.y * static_cast<float>(mn) * static_cast<float>(isum));
    }
};

// IQ3_S (21), bsz 112
template <> struct Traits<21> {
    static constexpr int bsz = 112;
    static constexpr int table_bytes = 2048;
    static constexpr bool use_i8 = true;
    static __device__ __forceinline__ void load_tables(uint8_t* sm, int tid) {
        uint32_t* sgrid = reinterpret_cast<uint32_t*>(sm);
        for (int i = tid; i < 512; i += 256) sgrid[i] = kZeus_iq3s_grid[i];
    }
    static __device__ __forceinline__ float dot_block_i8(const uint8_t* b0, int lane, const uint8_t* sm,
                                                          const uint8_t* xb, float xsl) {
        const uint32_t* sgrid = reinterpret_cast<const uint32_t*>(sm);
        const int sb = lane >> 2, ll = lane & 3, half = sb & 1, pr = sb >> 1;
        const int qs_off = 2 + pr * 16 + half * 8 + 2 * ll;
        const int qh_off = 66 + sb, signs_off = 74 + lane, scales_off = 106 + pr;
        const int shift1 = 8 - 2 * ll, shift2 = 7 - 2 * ll;
        const float d = half_at(b0);
        const uint8_t qh = b0[qh_off], sg = b0[signs_off], sc = b0[scales_off];
        const int nib = half ? (sc >> 4) : (sc & 0xF);
        const float db = d * (1.0f + 2.0f * nib);
        const uint32_t i1 = b0[qs_off] | ((qh << shift1) & 256u);
        const uint32_t i2 = b0[qs_off + 1] | ((qh << shift2) & 256u);
        const uint2 xw = *reinterpret_cast<const uint2*>(xb + lane * 8);
        const int idot = dp4a8(swar_neg4(sgrid[i1], sg & 15u), swar_neg4(sgrid[i2], (sg >> 4) & 15u), xw);
        return db * xsl * static_cast<float>(idot);
    }
};

// IQ3_XXS (18), bsz 98
template <> struct Traits<18> {
    static constexpr int bsz = 98;
    static constexpr int table_bytes = 1024;
    static constexpr bool use_i8 = true;
    static __device__ __forceinline__ void load_tables(uint8_t* sm, int tid) {
        uint32_t* sgrid = reinterpret_cast<uint32_t*>(sm);
        for (int i = tid; i < 256; i += 256) sgrid[i] = kZeus_iq3xxs_grid[i];
    }
    static __device__ __forceinline__ float dot_block_i8(const uint8_t* b0, int lane, const uint8_t* sm,
                                                          const uint8_t* xb, float xsl) {
        const uint32_t* sgrid = reinterpret_cast<const uint32_t*>(sm);
        const int ib = lane >> 2, ll = lane & 3;
        const int qs_off = 2 + 8 * ib + 2 * ll;
        const int aux_off = 66 + 4 * ib;
        const float d = half_at(b0);
        uint32_t aux;
        memcpy(&aux, b0 + aux_off, 4);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t sgi = (aux >> (7 * ll)) & 127u;
        const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
        const uint2 xw = *reinterpret_cast<const uint2*>(xb + lane * 8);
        const int idot = dp4a8(swar_neg4(sgrid[b0[qs_off]], signs & 15u),
                               swar_neg4(sgrid[b0[qs_off + 1]], (signs >> 4) & 15u), xw);
        return db * xsl * static_cast<float>(idot);
    }
};

// IQ2_XXS (16), bsz 66
template <> struct Traits<16> {
    static constexpr int bsz = 66;
    static constexpr int table_bytes = 2048;
    static constexpr bool use_i8 = true;
    static __device__ __forceinline__ void load_tables(uint8_t* sm, int tid) {
        uint64_t* sgrid = reinterpret_cast<uint64_t*>(sm);
        for (int i = tid; i < 256; i += 256) sgrid[i] = kZeus_iq2xxs_grid[i];
    }
    static __device__ __forceinline__ float dot_block_i8(const uint8_t* b0, int lane, const uint8_t* sm,
                                                          const uint8_t* xb, float xsl) {
        const uint64_t* sgrid = reinterpret_cast<const uint64_t*>(sm);
        const int ib = lane >> 2, l = lane & 3;
        const float d = half_at(b0);
        uint32_t a1;
        memcpy(&a1, b0 + 2 + 8 * ib + 4, 4);
        const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        const uint32_t sgi = (a1 >> (7 * l)) & 127u;
        const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
        const uint64_t g = sgrid[b0[2 + 8 * ib + l]];
        const uint2 xw = *reinterpret_cast<const uint2*>(xb + lane * 8);
        const int idot = dp4a8(swar_neg4(static_cast<uint32_t>(g), signs & 15u),
                               swar_neg4(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15u), xw);
        return db * xsl * static_cast<float>(idot);
    }
};

// IQ2_XS (17), bsz 74
template <> struct Traits<17> {
    static constexpr int bsz = 74;
    static constexpr int table_bytes = 4096;
    static constexpr bool use_i8 = true;
    static __device__ __forceinline__ void load_tables(uint8_t* sm, int tid) {
        uint64_t* sgrid = reinterpret_cast<uint64_t*>(sm);
        for (int i = tid; i < 512; i += 256) sgrid[i] = kZeus_iq2xs_grid[i];
    }
    static __device__ __forceinline__ float dot_block_i8(const uint8_t* b0, int lane, const uint8_t* sm,
                                                          const uint8_t* xb, float xsl) {
        const uint64_t* sgrid = reinterpret_cast<const uint64_t*>(sm);
        const int ib = lane >> 2, l = lane & 3;
        const float d = half_at(b0);
        uint16_t q16;
        memcpy(&q16, b0 + 2 + 2 * lane, 2);
        const int sc = b0[66 + ib];
        const int n = (l < 2) ? (sc & 0x0F) : (sc >> 4);
        const float db = d * (0.5f + static_cast<float>(n)) * 0.25f;
        const uint32_t sgi = q16 >> 9;
        const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
        const uint64_t g = sgrid[q16 & 511];
        const uint2 xw = *reinterpret_cast<const uint2*>(xb + lane * 8);
        const int idot = dp4a8(swar_neg4(static_cast<uint32_t>(g), signs & 15u),
                               swar_neg4(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15u), xw);
        return db * xsl * static_cast<float>(idot);
    }
};

// IQ2_S (22), bsz 82
template <> struct Traits<22> {
    static constexpr int bsz = 82;
    static constexpr int table_bytes = 8192;
    static constexpr bool use_i8 = true;
    static __device__ __forceinline__ void load_tables(uint8_t* sm, int tid) {
        uint64_t* sgrid = reinterpret_cast<uint64_t*>(sm);
        for (int i = tid; i < 1024; i += 256) sgrid[i] = kZeus_iq2s_grid[i];
    }
    static __device__ __forceinline__ float dot_block_i8(const uint8_t* b0, int lane, const uint8_t* sm,
                                                          const uint8_t* xb, float xsl) {
        const uint64_t* sgrid = reinterpret_cast<const uint64_t*>(sm);
        const int ib = lane >> 2, l = lane & 3;
        const float d = half_at(b0);
        const uint8_t qh = b0[66 + ib];
        const int sc = b0[74 + ib];
        const int n = (l < 2) ? (sc & 0x0F) : (sc >> 4);
        const float db = d * (0.5f + static_cast<float>(n)) * 0.25f;
        const uint32_t idx = b0[2 + lane] | (((qh >> (2 * l)) & 3u) << 8);
        const uint32_t signs = b0[34 + lane];
        const uint64_t g = sgrid[idx];
        const uint2 xw = *reinterpret_cast<const uint2*>(xb + lane * 8);
        const int idot = dp4a8(swar_neg4(static_cast<uint32_t>(g), signs & 15u),
                               swar_neg4(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15u), xw);
        return db * xsl * static_cast<float>(idot);
    }
};

// IQ1_M (29), bsz 56
template <> struct Traits<29> {
    static constexpr int bsz = 56;
    static constexpr int table_bytes = 16384;
    static constexpr bool use_i8 = true;
    static __device__ __forceinline__ void load_tables(uint8_t* sm, int tid) {
        uint64_t* sgrid = reinterpret_cast<uint64_t*>(sm);
        for (int i = tid; i < 2048; i += 256) sgrid[i] = kZeus_iq1s_grid[i];
    }
    static __device__ __forceinline__ float dot_block_i8(const uint8_t* b0, int lane, const uint8_t* sm,
                                                          const uint8_t* xb, float xsl) {
        const uint64_t* sgrid = reinterpret_cast<const uint64_t*>(sm);
        const int ib = lane >> 2, l = lane & 3;
        const int shift_sc = 6 * (ib & 1) + (l < 2 ? 0 : 3);
        const int sc_word_off = 48 + 2 * (ib >> 1);
        const int qh_off = 32 + 2 * ib + (l >> 1);
        const int shift_qh = (l & 1) ? 4 : 8;
        const int delta_bit = (l & 1) ? 0x80 : 0x08;
        uint2 sc0;
        memcpy(&sc0, b0 + 48, 8);
        const uint32_t s00 = sc0.x & 0xFFFF, s01 = sc0.x >> 16, s02 = sc0.y & 0xFFFF, s03 = sc0.y >> 16;
        const uint16_t scale = static_cast<uint16_t>((s00 >> 12) | ((s01 >> 8) & 0xF0) | ((s02 >> 4) & 0xF00) | (s03 & 0xF000));
        const float dd = half_at(reinterpret_cast<const uint8_t*>(&scale));
        uint16_t sw;
        memcpy(&sw, b0 + sc_word_off, 2);
        const float dl = dd * static_cast<float>(2 * ((sw >> shift_sc) & 7) + 1);
        const uint8_t qh = b0[qh_off];
        const uint32_t idx = b0[lane] | ((qh << shift_qh) & 0x700u);
        const float delta = (qh & delta_bit) ? -0.125f : 0.125f;
        const uint64_t g = sgrid[idx];
        const uint2 xw = *reinterpret_cast<const uint2*>(xb + lane * 8);
        const int idot = __dp4a(static_cast<int>(static_cast<uint32_t>(g)), static_cast<int>(xw.x), 0) +
                         __dp4a(static_cast<int>(static_cast<uint32_t>(g >> 32)), static_cast<int>(xw.y), 0);
        const int isum = __dp4a(static_cast<int>(xw.x), 0x01010101, 0) +
                         __dp4a(static_cast<int>(xw.y), 0x01010101, 0);
        return dl * xsl * (static_cast<float>(idot) + delta * static_cast<float>(isum));
    }
};

template <int T>
__device__ __forceinline__ void load_x_transposed(float* xs, const float* xsrc, int cols, int tid) {
    for (int i = tid; i < cols; i += 256) {
        const int b = i >> 8, pos = i & 255;
        xs[static_cast<size_t>(b) * 256 + tr_idx(pos)] = __ldg(xsrc + i);
    }
}

// Квантование x в int8: на каждый блок 256 значений — 32 группы по 8 последовательных значений
// (одна группа = один lane), у каждой группы свой float-масштаб. Раскладка xq[g*8+j] = x[b*256+lane*8+j].
__device__ __forceinline__ void load_x_q8(uint8_t* __restrict__ xq, float* __restrict__ xsc,
                                          const float* __restrict__ xsrc, int cols, int tid) {
    const int ngroups = cols >> 3;
    for (int g = tid; g < ngroups; g += 256) {
        const float* p = xsrc + static_cast<size_t>(g) * 8;
        const float4 a = __ldg(reinterpret_cast<const float4*>(p));
        const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
        float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xsc[g] = scale;
        const int q0 = max(-127, min(127, __float2int_rn(a.x * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(a.y * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(a.z * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(a.w * inv)));
        const int q4 = max(-127, min(127, __float2int_rn(b.x * inv)));
        const int q5 = max(-127, min(127, __float2int_rn(b.y * inv)));
        const int q6 = max(-127, min(127, __float2int_rn(b.z * inv)));
        const int q7 = max(-127, min(127, __float2int_rn(b.w * inv)));
        uint2 w;
        w.x = static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
              (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        w.y = static_cast<uint32_t>(q4 & 0xFF) | (static_cast<uint32_t>(q5 & 0xFF) << 8) |
              (static_cast<uint32_t>(q6 & 0xFF) << 16) | (static_cast<uint32_t>(q7 & 0xFF) << 24);
        *reinterpret_cast<uint2*>(xq + static_cast<size_t>(g) * 8) = w;
    }
}

template <int T, int RPW>
__global__ void __launch_bounds__(256) gateup_multi_kernel(const uint8_t* __restrict__ wg,
                                                            const uint8_t* __restrict__ wu,
                                                            const int* __restrict__ ids, size_t exp_off,
                                                            const float* __restrict__ xbase, float* __restrict__ y,
                                                            int M, int k, int rows, int cols,
                                                            const uint8_t* __restrict__ xqp,
                                                            const float* __restrict__ xsp,
                                                            int8_t* __restrict__ xq_hid,
                                                            float* __restrict__ xsc_hid) {
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float sy[32];
    constexpr int TB = Traits<T>::table_bytes;
    constexpr bool I8 = Traits<T>::use_i8;
    Traits<T>::load_tables(smem, threadIdx.x);
    const int p = blockIdx.y;
    const int m = p / k;
    const int id = ids[p];
    const int nblocks = cols >> 8;
    uint8_t* xq = smem + TB;
    float* xsc = reinterpret_cast<float*>(xq + static_cast<size_t>(nblocks) * 256);
    float* xs = reinterpret_cast<float*>(smem + TB);
    if constexpr (I8) {
        if (xqp) {
            const int qvec = cols >> 4;
            const uint8_t* srcq = xqp + static_cast<size_t>(m) * cols;
            for (int i = threadIdx.x; i < qvec; i += 256)
                reinterpret_cast<uint4*>(xq)[i] = __ldg(reinterpret_cast<const uint4*>(srcq) + i);
            const int ng = cols >> 3;
            const float* srcs = xsp + static_cast<size_t>(m) * ng;
            const int sv = ng >> 2;
            for (int i = threadIdx.x; i < sv; i += 256)
                reinterpret_cast<float4*>(xsc)[i] = __ldg(reinterpret_cast<const float4*>(srcs) + i);
        } else {
            load_x_q8(xq, xsc, xbase + static_cast<size_t>(m) * cols, cols, threadIdx.x);
        }
    } else {
        load_x_transposed<T>(xs, xbase + static_cast<size_t>(m) * cols, cols, threadIdx.x);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t row_stride = static_cast<size_t>(nblocks) * Traits<T>::bsz;
    const size_t eb = static_cast<size_t>(id) * exp_off;
    const int row0 = blockIdx.x * (8 * RPW) + warp * RPW;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row0 + r;
        if (row >= rows) continue;
        const uint8_t* rg = wg + eb + static_cast<size_t>(row) * row_stride;
        const uint8_t* ru = wu + eb + static_cast<size_t>(row) * row_stride;
        float ag = 0.0f, au = 0.0f;
        if constexpr (I8) {
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* xb = xq + b * 256;
                const float xsl = xsc[b * 32 + lane];
                ag += Traits<T>::dot_block_i8(rg + b * Traits<T>::bsz, lane, smem, xb, xsl);
                au += Traits<T>::dot_block_i8(ru + b * Traits<T>::bsz, lane, smem, xb, xsl);
            }
        } else {
            for (int b = 0; b < nblocks; ++b) {
                const float* xsp = xs + b * 256;
                ag += Traits<T>::dot_block(rg + b * Traits<T>::bsz, lane, smem, xsp);
                au += Traits<T>::dot_block(ru + b * Traits<T>::bsz, lane, smem, xsp);
            }
        }
        ag = wsum(ag);
        au = wsum(au);
        if (lane == 0) {
            const float val = (ag / (1.0f + expf(-ag))) * au;
            y[static_cast<size_t>(p) * rows + row] = val;
            if (xq_hid && RPW <= 4) sy[warp * RPW + r] = val;
        }
    }
    if constexpr (RPW <= 4) {
        if (xq_hid) {
            __syncthreads();
            if (threadIdx.x < RPW) {
                const int sub = threadIdx.x;
                const int g0 = blockIdx.x * RPW + sub;
                const int rowbase = g0 * 8;
                if (rowbase + 7 < rows) {
                    float v[8];
                    float amax = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        v[e] = sy[sub * 8 + e];
                        amax = fmaxf(amax, fabsf(v[e]));
                    }
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    uint32_t lo = 0, hi = 0;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int q = max(-127, min(127, __float2int_rn(v[e] * inv)));
                        lo |= static_cast<uint32_t>(q & 0xFF) << (8 * e);
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int q = max(-127, min(127, __float2int_rn(v[4 + e] * inv)));
                        hi |= static_cast<uint32_t>(q & 0xFF) << (8 * e);
                    }
                    *reinterpret_cast<uint2*>(xq_hid + static_cast<size_t>(p) * rows + rowbase) = make_uint2(lo, hi);
                    xsc_hid[static_cast<size_t>(p) * (rows >> 3) + g0] = amax * (1.0f / 127.0f);
                }
            }
        }
    }
}

template <int T, int RPW>
__global__ void __launch_bounds__(256) down_multi_kernel(const uint8_t* __restrict__ w, const int* __restrict__ ids,
                                                          size_t exp_off, const float* __restrict__ hid,
                                                          float* __restrict__ y, int M, int k, int rows, int cols,
                                                          const uint8_t* __restrict__ xq_hid,
                                                          const float* __restrict__ xsc_hid) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int TB = Traits<T>::table_bytes;
    constexpr bool I8 = Traits<T>::use_i8;
    Traits<T>::load_tables(smem, threadIdx.x);
    const int p = blockIdx.y;
    const int id = ids[p];
    const int nblocks = cols >> 8;
    uint8_t* xq = smem + TB;
    float* xsc = reinterpret_cast<float*>(xq + static_cast<size_t>(nblocks) * 256);
    float* xs = reinterpret_cast<float*>(smem + TB);
    if constexpr (I8) {
        if (xq_hid) {
            const int qv = cols >> 4;
            const uint8_t* srcq = xq_hid + static_cast<size_t>(p) * cols;
            for (int i = threadIdx.x; i < qv; i += 256)
                reinterpret_cast<uint4*>(xq)[i] = __ldg(reinterpret_cast<const uint4*>(srcq) + i);
            const int ng = cols >> 3;
            const float* srcs = xsc_hid + static_cast<size_t>(p) * ng;
            const int sv = ng >> 2;
            for (int i = threadIdx.x; i < sv; i += 256)
                reinterpret_cast<float4*>(xsc)[i] = __ldg(reinterpret_cast<const float4*>(srcs) + i);
        } else {
            load_x_q8(xq, xsc, hid + static_cast<size_t>(p) * cols, cols, threadIdx.x);
        }
    } else {
        load_x_transposed<T>(xs, hid + static_cast<size_t>(p) * cols, cols, threadIdx.x);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t row_stride = static_cast<size_t>(nblocks) * Traits<T>::bsz;
    const size_t eb = static_cast<size_t>(id) * exp_off;
    const int row0 = blockIdx.x * (8 * RPW) + warp * RPW;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row0 + r;
        if (row >= rows) continue;
        const uint8_t* rg = w + eb + static_cast<size_t>(row) * row_stride;
        float acc = 0.0f;
        if constexpr (I8) {
            for (int b = 0; b < nblocks; ++b) {
                acc += Traits<T>::dot_block_i8(rg + b * Traits<T>::bsz, lane, smem,
                                               xq + b * 256, xsc[b * 32 + lane]);
            }
        } else {
            for (int b = 0; b < nblocks; ++b) {
                acc += Traits<T>::dot_block(rg + b * Traits<T>::bsz, lane, smem, xs + b * 256);
            }
        }
        acc = wsum(acc);
        if (lane == 0) y[static_cast<size_t>(p) * rows + row] = acc;
    }
}

template <int T, int RPW>
int launch_gateup(const void* wg, const void* wu, const int* ids, size_t exp_off, const float* x_tokens, float* y,
                  int M, int k, int rows, int cols, cudaStream_t st, const void* xq_pre, const void* xsc_pre,
                  void* xq_hid, void* xsc_hid) {
    const size_t nblocks = static_cast<size_t>(cols) >> 8;
    const size_t smem = Traits<T>::use_i8
                            ? static_cast<size_t>(Traits<T>::table_bytes) + nblocks * (256 + 32 * sizeof(float))
                            : static_cast<size_t>(Traits<T>::table_bytes) + static_cast<size_t>(cols) * sizeof(float);
    dim3 grid((rows + 8 * RPW - 1) / (8 * RPW), M * k);
    gateup_multi_kernel<T, RPW><<<grid, 256, smem, st>>>(
        static_cast<const uint8_t*>(wg), static_cast<const uint8_t*>(wu), ids, exp_off, x_tokens, y, M, k, rows, cols,
        static_cast<const uint8_t*>(xq_pre), static_cast<const float*>(xsc_pre),
        static_cast<int8_t*>(xq_hid), static_cast<float*>(xsc_hid));
    return static_cast<int>(cudaGetLastError());
}
template <int T>
int launch_gateup_rpw(int rpw, const void* wg, const void* wu, const int* ids, size_t exp_off, const float* x_tokens,
                      float* y, int M, int k, int rows, int cols, cudaStream_t st, const void* xq_pre,
                      const void* xsc_pre, void* xq_hid, void* xsc_hid) {
    if (rpw == 4) return launch_gateup<T, 4>(wg, wu, ids, exp_off, x_tokens, y, M, k, rows, cols, st, xq_pre, xsc_pre, xq_hid, xsc_hid);
    if (rpw == 2) return launch_gateup<T, 2>(wg, wu, ids, exp_off, x_tokens, y, M, k, rows, cols, st, xq_pre, xsc_pre, xq_hid, xsc_hid);
    return launch_gateup<T, 1>(wg, wu, ids, exp_off, x_tokens, y, M, k, rows, cols, st, xq_pre, xsc_pre, xq_hid, xsc_hid);
}
template <int T, int RPW>
int launch_down(const void* w, const int* ids, size_t exp_off, const float* hid, float* y, int M, int k, int rows,
                int cols, cudaStream_t st, const void* xq_hid, const void* xsc_hid) {
    const size_t nblocks = static_cast<size_t>(cols) >> 8;
    const size_t smem = Traits<T>::use_i8
                            ? static_cast<size_t>(Traits<T>::table_bytes) + nblocks * (256 + 32 * sizeof(float))
                            : static_cast<size_t>(Traits<T>::table_bytes) + static_cast<size_t>(cols) * sizeof(float);
    dim3 grid((rows + 8 * RPW - 1) / (8 * RPW), M * k);
    down_multi_kernel<T, RPW><<<grid, 256, smem, st>>>(
        static_cast<const uint8_t*>(w), ids, exp_off, hid, y, M, k, rows, cols,
        static_cast<const uint8_t*>(xq_hid), static_cast<const float*>(xsc_hid));
    return static_cast<int>(cudaGetLastError());
}
template <int T>
int launch_down_rpw(int rpw, const void* w, const int* ids, size_t exp_off, const float* hid, float* y, int M, int k,
                    int rows, int cols, cudaStream_t st, const void* xq_hid, const void* xsc_hid) {
    if (rpw == 16) return launch_down<T, 16>(w, ids, exp_off, hid, y, M, k, rows, cols, st, xq_hid, xsc_hid);
    if (rpw == 8) return launch_down<T, 8>(w, ids, exp_off, hid, y, M, k, rows, cols, st, xq_hid, xsc_hid);
    if (rpw == 4) return launch_down<T, 4>(w, ids, exp_off, hid, y, M, k, rows, cols, st, xq_hid, xsc_hid);
    if (rpw == 2) return launch_down<T, 2>(w, ids, exp_off, hid, y, M, k, rows, cols, st, xq_hid, xsc_hid);
    return launch_down<T, 1>(w, ids, exp_off, hid, y, M, k, rows, cols, st, xq_hid, xsc_hid);
}

int moe_rpw_gateup() {
    static const int v = []() {
        const char* e = getenv("ZEUS_MOE_RPW");
        return e ? atoi(e) : 1;
    }();
    return v;
}
int moe_rpw_down() {
    static const int v = []() {
        const char* e = getenv("ZEUS_MOE_RPW_D");
        return e ? atoi(e) : 4;
    }();
    return v;
}

}  // namespace

int moe_gateup_multi(uint32_t t, const void* wg, const void* wu, const int* ids, size_t exp_off, const float* x_tokens,
                     float* y, int M, int k, int rows, int cols, void* stream, const void* xq_pre,
                     const void* xsc_pre, void* xq_hid_out, void* xsc_hid_out) {
    if ((cols & 255) != 0) return -1;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int rpw = moe_rpw_gateup();
#define ZG(C) case C: return launch_gateup_rpw<C>(rpw, wg, wu, ids, exp_off, x_tokens, y, M, k, rows, cols, st, xq_pre, xsc_pre, xq_hid_out, xsc_hid_out)
    switch (t) {
        ZG(12); ZG(21); ZG(18); ZG(16); ZG(17); ZG(22); ZG(29);
        default: return -1;
    }
#undef ZG
}

int moe_down_multi(uint32_t t, const void* w, const int* ids, size_t exp_off, const float* hid, float* y, int M, int k,
                   int rows, int cols, void* stream, const void* xq_hid, const void* xsc_hid) {
    if ((cols & 255) != 0) return -1;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int rpw = moe_rpw_down();
#define ZD(C) case C: return launch_down_rpw<C>(rpw, w, ids, exp_off, hid, y, M, k, rows, cols, st, xq_hid, xsc_hid)
    switch (t) {
        ZD(12); ZD(21); ZD(18); ZD(16); ZD(17); ZD(22); ZD(29);
        default: return -1;
    }
#undef ZD
}

void moe_fast_warmup() {
    uint8_t* dw = nullptr;
    int* dids = nullptr;
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dw, 1 << 20);
    cudaMemset(dw, 0, 1 << 20);
    cudaMalloc(&dids, 16 * 8 * sizeof(int));
    cudaMemset(dids, 0, 16 * 8 * sizeof(int));
    cudaMalloc(&dx, 16 * 8 * 512 * sizeof(float));
    cudaMemset(dx, 0, 16 * 8 * 512 * sizeof(float));
    cudaMalloc(&dy, 16 * 8 * 512 * sizeof(float));
    const uint32_t types[] = {12, 21, 18, 16, 17, 22, 29};
    for (uint32_t t : types) {
        for (int m : {1, 2, 4, 8, 16}) {
            moe_gateup_multi(t, dw, dw, dids, 1 << 19, dx, dy, m, 8, 8, 256, nullptr);
            moe_down_multi(t, dw, dids, 1 << 19, dx, dy, m, 8, 8, 256, nullptr);
        }
    }
    cudaDeviceSynchronize();
    cudaFree(dw); cudaFree(dids); cudaFree(dx); cudaFree(dy);
}

}  // namespace zeus::cuda
