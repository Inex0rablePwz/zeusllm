// ZeusLLM — fused dequant→fp16→mma GEMM: тайл BM=16 (токены), BN=64 (строки веса), BK=256 (один квант-блок).
// Варп де-квантует 8 строк веса в shared fp16, затем mma.m16n8k16 по всему BK; 8 варпов = 8 n-тайлов по 8 колонок.
#include "zeus/cuda/gemm_q.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdlib>

#include "zeus/gguf.hpp"

namespace zeus::cuda { extern cudaStream_t g_zeus_stream; }
#define ZS (::zeus::cuda::g_zeus_stream)

namespace zeus::cuda {
namespace {

#include "iq_tables_dev.cuh"
__device__ const int8_t kQ4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

__device__ __forceinline__ float h2f(const uint8_t* p) {
    uint16_t b; memcpy(&b, p, 2);
    return __half2float(*reinterpret_cast<const __half*>(&b));
}
__device__ __forceinline__ __half f2h(float v) { return __float2half_rn(v); }
__device__ __forceinline__ void sm4(int k, const uint8_t* sc, int& s, int& m) {
    if (k < 4) { s = sc[k] & 63; m = sc[k + 4] & 63; }
    else { s = (sc[k + 4] & 0x0F) | ((sc[k - 4] >> 6) << 4); m = (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4); }
}
__device__ __forceinline__ void mma16816(float& d0, float& d1, float& d2, float& d3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- де-квант 256 значений блока в __half o[256] (lane пишет 8 значений) ----
__device__ __forceinline__ void dq_q4k(const uint8_t* blk, int lane, __half* o) {
    const float d = h2f(blk), dm = h2f(blk + 2);
    const uint8_t* sc = blk + 4; const uint8_t* q = blk + 16;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int s1, m1, s2, m2;
        sm4(c * 2, sc, s1, m1); sm4(c * 2 + 1, sc, s2, m2);
        const uint8_t qb = q[c * 32 + lane];
        o[c * 64 + lane] = f2h(d * s1 * (qb & 0x0F) - dm * m1);
        o[c * 64 + 32 + lane] = f2h(d * s2 * (qb >> 4) - dm * m2);
    }
}
__device__ __forceinline__ void dq_q5k(const uint8_t* blk, int lane, __half* o) {
    const float d = h2f(blk), dm = h2f(blk + 2);
    const uint8_t* sc = blk + 4; const uint8_t* qh = blk + 16; const uint8_t* ql = blk + 48;
    const int qhb = qh[lane];
    int u1 = 1, u2 = 2;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int s1, m1, s2, m2;
        sm4(c * 2, sc, s1, m1); sm4(c * 2 + 1, sc, s2, m2);
        const uint8_t qb = ql[c * 32 + lane];
        o[c * 64 + lane] = f2h(d * s1 * ((qb & 0x0F) + ((qhb & u1) ? 16 : 0)) - dm * m1);
        o[c * 64 + 32 + lane] = f2h(d * s2 * ((qb >> 4) + ((qhb & u2) ? 16 : 0)) - dm * m2);
        u1 <<= 2; u2 <<= 2;
    }
}
__device__ __forceinline__ void dq_q6k(const uint8_t* blk, int lane, __half* o) {
    const uint8_t* ql = blk; const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = h2f(blk + 208);
    const int l = lane, sub = l >> 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* qlp = ql + h * 64; const uint8_t* qhp = qh + h * 32;
        const int q1 = (qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4);
        const int q2 = (qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4);
        const int q3 = (qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4);
        const int q4 = (qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4);
        const int sb = h * 8 + sub;
        const int base = h * 128 + l;
        o[base] = f2h(d * sc[sb + 0] * (q1 - 32));
        o[base + 32] = f2h(d * sc[sb + 2] * (q2 - 32));
        o[base + 64] = f2h(d * sc[sb + 4] * (q3 - 32));
        o[base + 96] = f2h(d * sc[sb + 6] * (q4 - 32));
    }
}
__device__ __forceinline__ void dq_iq3s(const uint8_t* blk, int lane, __half* o,
                                        const uint32_t* g, const uint8_t* sgnt) {
    const float d = h2f(blk);
    const int sb = lane >> 2, ll = lane & 3, p = sb >> 1, half = sb & 1;
    const uint8_t qh = blk[66 + sb], sg = blk[74 + lane], sc = blk[106 + p];
    const int nib = half ? (sc >> 4) : (sc & 0xF);
    const float db = d * (1.0f + 2.0f * nib);
    const int qo = 2 + p * 16 + half * 8 + 2 * ll;
    const uint32_t g1 = g[blk[qo] | ((qh << (8 - 2 * ll)) & 256u)];
    const uint32_t g2 = g[blk[qo + 1] | ((qh << (7 - 2 * ll)) & 256u)];
    const __half sgm = sgnt[sg];
    (void)sgm;
    // знаки — напрямую по битам sg (kmask_iq2xs[j]=1<<j)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o[lane * 8 + j] = f2h(db * ((g1 >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f));
        o[lane * 8 + j + 4] = f2h(db * ((g2 >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f));
    }
}
__device__ __forceinline__ void dq_iq4xs(const uint8_t* blk, int lane, __half* o) {
    const float d = h2f(blk);
    uint16_t sh; memcpy(&sh, blk + 2, 2);
    const int sb = lane >> 2, ll = lane & 3;
    const int ls = ((blk[4 + (sb >> 1)] >> (4 * (sb & 1))) & 0x0F) | (((sh >> (2 * sb)) & 3) << 4);
    const float dl = d * static_cast<float>(ls - 32);
    uint32_t q4; memcpy(&q4, blk + 8 + 16 * sb + 4 * ll, 4);
    const int base = sb * 32 + ll * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int byte = (q4 >> (8 * j)) & 0xFF;
        o[base + j] = f2h(dl * kQ4nl[byte & 0xF]);
        o[base + 16 + j] = f2h(dl * kQ4nl[byte >> 4]);
    }
}
__device__ __forceinline__ void dq_iq3xxs(const uint8_t* blk, int lane, __half* o,
                                          const uint32_t* g, const uint8_t* sgnt) {
    const float d = h2f(blk);
    const int ib = lane >> 2, ll = lane & 3;
    uint32_t aux; memcpy(&aux, blk + 66 + 4 * ib, 4);
    const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    const uint8_t sg = sgnt[(aux >> (7 * ll)) & 127];
    const uint32_t g1 = g[blk[2 + 8 * ib + 2 * ll]], g2 = g[blk[2 + 8 * ib + 2 * ll + 1]];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o[lane * 8 + j] = f2h(db * ((g1 >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f));
        o[lane * 8 + j + 4] = f2h(db * ((g2 >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f));
    }
}
__device__ __forceinline__ void dq_iq2xxs(const uint8_t* blk, int lane, __half* o,
                                          const uint64_t* g, const uint8_t* sgnt) {
    const float d = h2f(blk);
    const int ib = lane >> 2, l = lane & 3;
    uint32_t a1; memcpy(&a1, blk + 2 + 8 * ib + 4, 4);
    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    const uint64_t gg = g[blk[2 + 8 * ib + l]];
    const uint8_t sg = sgnt[(a1 >> (7 * l)) & 127];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int byte = (j < 4) ? ((gg >> (8 * j)) & 0xFF) : ((gg >> (8 * (j - 4) + 32)) & 0xFF);
        o[lane * 8 + j] = f2h(db * byte * ((sg & (1u << j)) ? -1.0f : 1.0f));
    }
}
__device__ __forceinline__ void dq_iq2xs(const uint8_t* blk, int lane, __half* o,
                                         const uint64_t* g, const uint8_t* sgnt) {
    const float d = h2f(blk);
    const int ib = lane >> 2, l = lane & 3;
    uint16_t q16; memcpy(&q16, blk + 2 + 2 * lane, 2);
    const int sc = blk[66 + ib];
    const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
    const uint64_t gg = g[q16 & 511];
    const uint8_t sg = sgnt[q16 >> 9];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int byte = (j < 4) ? ((gg >> (8 * j)) & 0xFF) : ((gg >> (8 * (j - 4) + 32)) & 0xFF);
        o[lane * 8 + j] = f2h(db * byte * ((sg & (1u << j)) ? -1.0f : 1.0f));
    }
}
__device__ __forceinline__ void dq_iq2s(const uint8_t* blk, int lane, __half* o, const uint64_t* g) {
    const float d = h2f(blk);
    const int ib = lane >> 2, l = lane & 3;
    const uint8_t qh = blk[66 + ib];
    const int sc = blk[74 + ib];
    const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
    const uint32_t idx = blk[2 + lane] | (((qh >> (2 * l)) & 3u) << 8);
    const uint64_t gg = g[idx];
    const uint8_t sg = blk[34 + lane];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int byte = (j < 4) ? ((gg >> (8 * j)) & 0xFF) : ((gg >> (8 * (j - 4) + 32)) & 0xFF);
        o[lane * 8 + j] = f2h(db * byte * ((sg & (1u << j)) ? -1.0f : 1.0f));
    }
}
__device__ __forceinline__ void dq_iq1m(const uint8_t* blk, int lane, __half* o, const uint64_t* g) {
    const int ib = lane >> 2, l = lane & 3;
    uint2 sc0; memcpy(&sc0, blk + 48, 8);
    const uint32_t s00 = sc0.x & 0xFFFF, s01 = sc0.x >> 16, s02 = sc0.y & 0xFFFF, s03 = sc0.y >> 16;
    const uint16_t scale = static_cast<uint16_t>((s00 >> 12) | ((s01 >> 8) & 0xF0) | ((s02 >> 4) & 0xF00) | (s03 & 0xF000));
    const float dd = h2f(reinterpret_cast<const uint8_t*>(&scale));
    uint16_t sw; memcpy(&sw, blk + 48 + 2 * (ib >> 1), 2);
    const float dl = dd * static_cast<float>(2 * ((sw >> (6 * (ib & 1) + (l < 2 ? 0 : 3))) & 7) + 1);
    const uint8_t qh = blk[32 + 2 * ib + (l >> 1)];
    const uint32_t idx = blk[lane] | ((qh << ((l & 1) ? 4 : 8)) & 0x700u);
    const float delta = (qh & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
    const uint64_t gg = g[idx];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int byte = (j < 4) ? ((gg >> (8 * j)) & 0xFF) : ((gg >> (8 * (j - 4) + 32)) & 0xFF);
        const float gv = static_cast<float>(static_cast<int8_t>(byte));
        o[lane * 8 + j] = f2h(dl * (gv + delta));
    }
}

// T — GgufType raw: 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K(packed), 16=IQ2_XXS, 17=IQ2_XS, 18=IQ3_XXS,
// 21=IQ3_S(packed), 22=IQ2_S, 23=IQ4_XS, 29=IQ1_M, 30=BF16, 0=F32.
template <int T>
__device__ __forceinline__ int block_bytes_256() {
    if constexpr (T == 12) return 144;
    if constexpr (T == 13) return 176;
    if constexpr (T == 14) return 224;
    if constexpr (T == 16) return 66;
    if constexpr (T == 17) return 74;
    if constexpr (T == 18) return 98;
    if constexpr (T == 21) return 112;
    if constexpr (T == 22) return 82;
    if constexpr (T == 23) return 136;
    if constexpr (T == 29) return 56;
    if constexpr (T == 8) return 272;
    if constexpr (T == 30) return 512;
    if constexpr (T == 0) return 1024;
    return 0;
}

template <int T>
__device__ __forceinline__ void deq256(const uint8_t* blk, int lane, __half* o, size_t /*kblk*/) {
    if constexpr (T == 12) dq_q4k(blk, lane, o);
    else if constexpr (T == 13) dq_q5k(blk, lane, o);
    else if constexpr (T == 14) dq_q6k(blk, lane, o);
    else if constexpr (T == 18) dq_iq3xxs(blk, lane, o, kZeus_iq3xxs_grid, kZeus_ksigns_iq2xs);
    else if constexpr (T == 21) dq_iq3s(blk, lane, o, kZeus_iq3s_grid, kZeus_ksigns_iq2xs);
    else if constexpr (T == 23) dq_iq4xs(blk, lane, o);
    else if constexpr (T == 22) dq_iq2s(blk, lane, o, kZeus_iq2s_grid);
    else if constexpr (T == 17) dq_iq2xs(blk, lane, o, kZeus_iq2xs_grid, kZeus_ksigns_iq2xs);
    else if constexpr (T == 16) dq_iq2xxs(blk, lane, o, kZeus_iq2xxs_grid, kZeus_ksigns_iq2xs);
    else if constexpr (T == 29) dq_iq1m(blk, lane, o, kZeus_iq1s_grid);
    else if constexpr (T == 8) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint8_t* b = blk + q * 34;
            o[q * 32 + lane] = f2h(h2f(b) * static_cast<float>(static_cast<int8_t>(b[2 + lane])));
        }
    } else if constexpr (T == 30) {
        const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(blk);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[lane * 8 + j] = f2h(__bfloat162float(src[lane * 8 + j]));
    } else if constexpr (T == 0) {
        const float* src = reinterpret_cast<const float*>(blk);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[lane * 8 + j] = f2h(src[lane * 8 + j]);
    }
}

__device__ __forceinline__ int gq_bsz(int T);  // fwd

__global__ void gq_f32_to_f16(const float* __restrict__ x, __half* __restrict__ xh, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xh[i] = __float2half_rn(x[i]);
}

template <int T>
__global__ void __launch_bounds__(512) gemm_q_kernel(const uint8_t* __restrict__ w, const __half* __restrict__ xh,
                                                     float* __restrict__ y, int M, int N, int K) {
    constexpr int SSTRIDE = 264;
    __shared__ __align__(16) __half As[16][SSTRIDE];
    __shared__ __align__(16) __half Bs[16][SSTRIDE];   // BN=16: 16 варпов = по строке на варп при де-кванте
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * 16;
    const int group = lane >> 2, t4 = (lane & 3) * 2;
    const int bsz = block_bytes_256<T>();
    const int kb256 = K >> 8;
    const size_t row_bytes = static_cast<size_t>(kb256) * bsz;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int b = 0; b < kb256; ++b) {
        for (int idx = tid; idx < 16 * 256; idx += 512) {
            const int rr = idx >> 8, cc = idx & 255;
            As[rr][cc] = (rr < M) ? xh[static_cast<size_t>(rr) * K + b * 256 + cc] : __half(0);
        }
        {
            const int r = warp;  // 0..15 — строка веса
            const int nr = n0 + r;
            if (nr < N) {
                deq256<T>(w + static_cast<size_t>(nr) * row_bytes + static_cast<size_t>(b) * bsz, lane, &Bs[r][0], b);
            } else {
                for (int j = lane; j < 256; j += 32) Bs[r][j] = __half(0);
            }
        }
        __syncthreads();
        if (warp < 2) {
            const int br = warp * 8 + group;
#pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Bs[br][kk + t4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Bs[br][kk + t4 + 8]);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&As[group][kk + t4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&As[group + 8][kk + t4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&As[group][kk + t4 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&As[group + 8][kk + t4 + 8]);
                mma16816(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    if (warp < 2) {
        const int col = n0 + warp * 8 + t4;
        if (group < M && col + 1 < N) {
            y[static_cast<size_t>(group) * N + col] = c0;
            y[static_cast<size_t>(group) * N + col + 1] = c1;
        }
        if (group + 8 < M && col + 1 < N) {
            y[static_cast<size_t>(group + 8) * N + col] = c2;
            y[static_cast<size_t>(group + 8) * N + col + 1] = c3;
        }
    }
}

template <int T>
int launch_q(const void* w, const __half* xh, float* y, int M, int N, int K) {
    dim3 grid((N + 15) / 16);
    gemm_q_kernel<T><<<grid, 512, 0, ZS>>>(static_cast<const uint8_t*>(w), xh, y, M, N, K);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

static __half* g_xh = nullptr;
static size_t g_xh_cap = 0;
static uint8_t* g_dxq = nullptr;
static float* g_dxsc = nullptr;
static int16_t* g_dxsum = nullptr;
static int g_dmax = 0;

void gemm_quant_init(int max_floats) {
    if (g_dmax < max_floats) {
        if (g_dxq) cudaFree(g_dxq);
        if (g_dxsc) cudaFree(g_dxsc);
        if (g_dxsum) cudaFree(g_dxsum);
        cudaMalloc(&g_dxq, static_cast<size_t>(max_floats));
        cudaMemset(g_dxq, 0, static_cast<size_t>(max_floats));
        cudaMalloc(&g_dxsc, static_cast<size_t>(max_floats / 8) * sizeof(float));
        cudaMemset(g_dxsc, 0, static_cast<size_t>(max_floats / 8) * sizeof(float));
        cudaMalloc(&g_dxsum, static_cast<size_t>(max_floats / 8) * sizeof(int16_t));
        cudaMemset(g_dxsum, 0, static_cast<size_t>(max_floats / 8) * sizeof(int16_t));
        g_dmax = max_floats;
    }
    if (static_cast<int>(g_xh_cap) < max_floats) {
        if (g_xh) cudaFree(g_xh);
        cudaMalloc(&g_xh, static_cast<size_t>(max_floats) * sizeof(__half));
        cudaMemset(g_xh, 0, static_cast<size_t>(max_floats) * sizeof(__half));
        g_xh_cap = static_cast<size_t>(max_floats);
    }
    static void* dw = nullptr; static float *dx = nullptr, *dy = nullptr;
    if (!dw) {
        cudaMalloc(&dw, 16 * 1024); cudaMemset(dw, 0, 16 * 1024);
        cudaMalloc(&dx, 16 * 256 * sizeof(float)); cudaMemset(dx, 0, 16 * 256 * sizeof(float));
        cudaMalloc(&dy, 16 * 16 * sizeof(float));
    }
    gq_f32_to_f16<<<16, 256, 0, ZS>>>(dx, g_xh, 16 * 256);
    const uint32_t types[] = {12, 13, 14, 16, 17, 18, 21, 22, 23, 29, 8, 30, 0};
    for (uint32_t t : types) {
        switch (static_cast<GgufType>(t)) {
            case GgufType::Q4_K: launch_q<12>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::Q5_K: launch_q<13>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::Q6_K: launch_q<14>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::IQ2_XXS: launch_q<16>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::IQ2_XS: launch_q<17>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::IQ3_XXS: launch_q<18>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::IQ3_S: launch_q<21>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::IQ2_S: launch_q<22>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::IQ4_XS: launch_q<23>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::IQ1_M: launch_q<29>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::Q8_0: launch_q<8>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::BF16: launch_q<30>(dw, g_xh, dy, 1, 16, 256); break;
            case GgufType::F32: launch_q<0>(dw, g_xh, dy, 1, 16, 256); break;
            default: break;
        }
    }
    cudaStreamSynchronize(ZS);
}


// ===================== Плотный decode-GEMM на квантованных весах + dp4a =====================
// Y[M][N] = X[M][K] * W[N][K]^T; W — сырые блоки Q4_K/Q5_K/Q6_K/IQ4_XS (Q6_K padded 224Б в DevTensor).
// Warp = RPW строк; lane = 8 последовательных k-значений; x квантуется в int8 по 8 значений (свой scale).
// Веса читаются компактно (упакованные блоки GGUF), распаковываются в целые байты для __dp4a; префетч следующего блока.
namespace {

__device__ __forceinline__ int dp4a_words(uint32_t w0, uint32_t w1, uint32_t x0, uint32_t x1) {
    return __dp4a(static_cast<int>(w0), static_cast<int>(x0), 0) +
           __dp4a(static_cast<int>(w1), static_cast<int>(x1), 0);
}

template <int T> struct DenseRaw;

// Q4_K
struct R12 {
    uint4 meta;
    uint2 q;
};
__device__ __forceinline__ void load12(const uint8_t* blk, int lane, R12& r) {
    const int g = lane >> 2;
    const int off = 16 + (g >> 1) * 32 + (lane & 3) * 8;
    r.meta = __ldg(reinterpret_cast<const uint4*>(blk));
    r.q = __ldg(reinterpret_cast<const uint2*>(blk + off));
}
__device__ __forceinline__ void q4kq5k_sc(const uint4& meta, int lane, int& sc, int& mn) {
    const int g = lane >> 2;
    const int sh = (g & 3) * 8;
    const uint32_t y = (meta.y >> sh) & 0xFFu;
    const uint32_t z = (meta.z >> sh) & 0xFFu;
    const uint32_t w = (meta.w >> sh) & 0xFFu;
    const bool hi = (g >= 4);
    sc = hi ? static_cast<int>(((w & 0x0Fu) | ((y >> 6) << 4))) : static_cast<int>(y & 0x3Fu);
    mn = hi ? static_cast<int>(((w >> 4) | ((z >> 6) << 4))) : static_cast<int>(z & 0x3Fu);
}
template <> struct DenseRaw<12> {
    static constexpr int bsz = 144;
    static constexpr bool needs_sum = true;
    using Raw = R12;
    static __device__ __forceinline__ void load(const uint8_t* blk, int lane, Raw& r) { load12(blk, lane, r); }
    static __device__ __forceinline__ void eval(const Raw& r, int lane, uint32_t& w0, uint32_t& w1, float& ca,
                                                float& cb) {
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&r.meta.x));
        int sc, mn;
        q4kq5k_sc(r.meta, lane, sc, mn);
        ca = dd.x * static_cast<float>(sc);
        cb = dd.y * static_cast<float>(mn);
        const int sh = ((lane >> 2) & 1) ? 4 : 0;
        w0 = (r.q.x >> sh) & 0x0F0F0F0Fu;
        w1 = (r.q.y >> sh) & 0x0F0F0F0Fu;
    }
};

// Q5_K
struct R13 {
    uint4 meta;
    uint2 ql;
    uint2 qh;
};
__device__ __forceinline__ void load13(const uint8_t* blk, int lane, R13& r) {
    const int g = lane >> 2;
    const int off = (g >> 1) * 32 + (lane & 3) * 8;
    r.meta = __ldg(reinterpret_cast<const uint4*>(blk));
    r.ql = __ldg(reinterpret_cast<const uint2*>(blk + 48 + off));
    r.qh = __ldg(reinterpret_cast<const uint2*>(blk + 16 + (lane & 3) * 8));
}
template <> struct DenseRaw<13> {
    static constexpr int bsz = 176;
    static constexpr bool needs_sum = true;
    using Raw = R13;
    static __device__ __forceinline__ void load(const uint8_t* blk, int lane, Raw& r) { load13(blk, lane, r); }
    static __device__ __forceinline__ void eval(const Raw& r, int lane, uint32_t& w0, uint32_t& w1, float& ca,
                                                float& cb) {
        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&r.meta.x));
        int sc, mn;
        q4kq5k_sc(r.meta, lane, sc, mn);
        ca = dd.x * static_cast<float>(sc);
        cb = dd.y * static_cast<float>(mn);
        const int g = lane >> 2;
        const int sh = (g & 1) ? 4 : 0;
        const uint32_t h0 = ((r.qh.x >> g) & 0x01010101u) << 4;
        const uint32_t h1 = ((r.qh.y >> g) & 0x01010101u) << 4;
        w0 = ((r.ql.x >> sh) & 0x0F0F0F0Fu) | h0;
        w1 = ((r.ql.y >> sh) & 0x0F0F0F0Fu) | h1;
    }
};

// Q6_K
struct R14 {
    uint32_t scw;
    uint16_t dh;
    uint2 ql;
    uint2 qh;
};
__device__ __forceinline__ void load14(const uint8_t* blk, int lane, R14& r) {
    const int h = lane >> 4;
    const int t = (lane >> 2) & 3;
    const int sb = h * 8 + ((lane >> 1) & 7);
    const int off = h * 64 + (t & 1) * 32 + (lane & 3) * 8;
    r.scw = __ldg(reinterpret_cast<const uint32_t*>(blk + 192) + (sb >> 2));
    r.dh = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
    r.ql = __ldg(reinterpret_cast<const uint2*>(blk + off));
    r.qh = __ldg(reinterpret_cast<const uint2*>(blk + 128 + h * 32 + (lane & 3) * 8));
}
template <> struct DenseRaw<14> {
    static constexpr int bsz = 224;
    static constexpr bool needs_sum = true;
    using Raw = R14;
    static __device__ __forceinline__ void load(const uint8_t* blk, int lane, Raw& r) { load14(blk, lane, r); }
    static __device__ __forceinline__ void eval(const Raw& r, int lane, uint32_t& w0, uint32_t& w1, float& ca,
                                                float& cb) {
        const int h = lane >> 4;
        const int t = (lane >> 2) & 3;
        const int sb = h * 8 + ((lane >> 1) & 7);
        const float d = __half2float(*reinterpret_cast<const __half*>(&r.dh));
        const int8_t sci = static_cast<int8_t>((r.scw >> (8 * (sb & 3))) & 0xFFu);
        const float sc = static_cast<float>(sci);
        ca = d * sc;
        cb = ca * 32.0f;
        const int sh = (t >= 2) ? 4 : 0;
        const uint32_t n0 = (r.ql.x >> sh) & 0x0F0F0F0Fu;
        const uint32_t n1 = (r.ql.y >> sh) & 0x0F0F0F0Fu;
        const uint32_t b0 = ((r.qh.x >> (2 * t)) & 0x03030303u) << 4;
        const uint32_t b1 = ((r.qh.y >> (2 * t)) & 0x03030303u) << 4;
        w0 = n0 | b0;
        w1 = n1 | b1;
    }
};

// IQ4_XS
struct R23 {
    uint2 meta;
    uint2 q;
};
__device__ __forceinline__ void load23(const uint8_t* blk, int lane, R23& r) {
    const int sb = lane >> 2;
    const int off = 8 + sb * 16 + (lane & 1) * 8;
    r.meta = __ldg(reinterpret_cast<const uint2*>(blk));
    r.q = __ldg(reinterpret_cast<const uint2*>(blk + off));
}
__device__ __forceinline__ uint32_t iq4_prmt4(uint32_t b) {
    constexpr uint32_t tbl0 = 0xBFAD9881u, tbl1 = 0xF6EADDCFu, tbl2 = 0x26190D01u, tbl3 = 0x71594535u;
    const uint32_t n = b & 0x0F0F0F0Fu;
    const uint32_t sel = (n & 7u) | ((n >> 4) & 0x70u) | ((n >> 8) & 0x700u) | ((n >> 12) & 0x7000u);
    const uint32_t lo = __byte_perm(tbl0, tbl1, sel);
    const uint32_t hi = __byte_perm(tbl2, tbl3, sel);
    const uint32_t m8 = ((n & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m8) | (hi & m8);
}
template <> struct DenseRaw<23> {
    static constexpr int bsz = 136;
    static constexpr bool needs_sum = false;
    using Raw = R23;
    static __device__ __forceinline__ void load(const uint8_t* blk, int lane, Raw& r) { load23(blk, lane, r); }
    static __device__ __forceinline__ void eval(const Raw& r, int lane, uint32_t& w0, uint32_t& w1, float& ca,
                                                float& cb) {
        const int sb = lane >> 2;
        const float d = __half2float(*reinterpret_cast<const __half*>(&r.meta.x));
        const uint32_t sh = (r.meta.x >> 16) & 0xFFFFu;
        const uint32_t scl = (r.meta.y >> (8 * (sb >> 1))) & 0xFFu;
        const int ls = static_cast<int>((scl >> (4 * (sb & 1))) & 0x0Fu) |
                       (static_cast<int>((sh >> (2 * sb)) & 3u) << 4);
        ca = d * static_cast<float>(ls - 32);
        cb = 0.0f;
        const int qsh = ((lane >> 1) & 1) ? 4 : 0;
        w0 = iq4_prmt4(r.q.x >> qsh);
        w1 = iq4_prmt4(r.q.y >> qsh);
    }
};

__device__ __forceinline__ void quant_chunk8(const float* p, uint32_t& w0, uint32_t& w1, float& sc, int& s) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(a.x * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(a.y * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(a.z * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(a.w * inv)));
    const int q4 = max(-127, min(127, __float2int_rn(b.x * inv)));
    const int q5 = max(-127, min(127, __float2int_rn(b.y * inv)));
    const int q6 = max(-127, min(127, __float2int_rn(b.z * inv)));
    const int q7 = max(-127, min(127, __float2int_rn(b.w * inv)));
    w0 = static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
         (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
    w1 = static_cast<uint32_t>(q4 & 0xFF) | (static_cast<uint32_t>(q5 & 0xFF) << 8) |
         (static_cast<uint32_t>(q6 & 0xFF) << 16) | (static_cast<uint32_t>(q7 & 0xFF) << 24);
    sc = amax * (1.0f / 127.0f);
    s = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
}

__global__ void __launch_bounds__(256) dense_dp4a_prep_kernel(const float* __restrict__ x, uint8_t* __restrict__ xq,
                                                              float* __restrict__ xsc, int16_t* __restrict__ xsum,
                                                              int M, int K, int needs_sum) {
    const int nchunks = K >> 3;
    const int nblocks = K >> 8;
    const int total = M * nchunks;
    for (int g = blockIdx.x * 256 + threadIdx.x; g < total; g += gridDim.x * 256) {
        const int m = g / nchunks, chunk = g - m * nchunks;
        uint32_t w0, w1;
        float sc;
        int s;
        quant_chunk8(x + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8, w0, w1, sc, s);
        *reinterpret_cast<uint2*>(xq + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8) = make_uint2(w0, w1);
        xsc[static_cast<size_t>(m) * nchunks + chunk] = sc;
        if (needs_sum) {
            const int b = chunk >> 5, ln = chunk & 31;
            xsum[(static_cast<size_t>(m) * nblocks + b) * 32 + ln] = static_cast<int16_t>(s);
        }
    }
}

template <int T, int M, int RPW, bool PREP>
__global__ void __launch_bounds__(256) dense_dp4a_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                         const uint8_t* __restrict__ gxq,
                                                         const float* __restrict__ gxsc,
                                                         const int16_t* __restrict__ gxsum, float* __restrict__ y,
                                                         int N, int K, int ntiles) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblocks = K >> 8;
    const int nchunks = K >> 3;
    uint8_t* xq = smem;
    float* xsc = reinterpret_cast<float*>(xq + static_cast<size_t>(M) * K);
    int16_t* xsum = reinterpret_cast<int16_t*>(xsc + static_cast<size_t>(M) * nchunks);
    if constexpr (PREP) {
        const int xqv = (M * K) >> 4;
        for (int i = tid; i < xqv; i += 256)
            reinterpret_cast<uint4*>(xq)[i] = __ldg(reinterpret_cast<const uint4*>(gxq) + i);
        const int scv = (M * nchunks) >> 2;
        for (int i = tid; i < scv; i += 256)
            reinterpret_cast<float4*>(xsc)[i] = __ldg(reinterpret_cast<const float4*>(gxsc) + i);
        if (DenseRaw<T>::needs_sum) {
            const int smv = (M * nblocks * 32) >> 3;
            for (int i = tid; i < smv; i += 256)
                reinterpret_cast<uint4*>(xsum)[i] = __ldg(reinterpret_cast<const uint4*>(gxsum) + i);
        }
    } else {
        for (int g = tid; g < M * nchunks; g += 256) {
            const int m = g / nchunks, chunk = g - m * nchunks;
            uint32_t w0, w1;
            float sc;
            int s;
            quant_chunk8(x + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8, w0, w1, sc, s);
            *reinterpret_cast<uint2*>(xq + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8) =
                make_uint2(w0, w1);
            xsc[g] = sc;
            if (DenseRaw<T>::needs_sum) {
                const int b = chunk >> 5, ln = chunk & 31;
                xsum[(static_cast<size_t>(m) * nblocks + b) * 32 + ln] = static_cast<int16_t>(s);
            }
        }
    }
    __syncthreads();
    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int row0 = tile * (8 * RPW) + warp * RPW;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            const uint8_t* rp = w + static_cast<size_t>(row) * nblocks * DenseRaw<T>::bsz;
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            for (int b = 0; b < nblocks; ++b) {
                typename DenseRaw<T>::Raw cur;
                DenseRaw<T>::load(rp + static_cast<size_t>(b) * DenseRaw<T>::bsz, lane, cur);
                uint32_t w0, w1;
                float ca, cb;
                DenseRaw<T>::eval(cur, lane, w0, w1, ca, cb);
                const int chunk = b * 32 + lane;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint2 xb = *reinterpret_cast<const uint2*>(
                        xq + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8);
                    const int dot = dp4a_words(w0, w1, xb.x, xb.y);
                    float v = ca * static_cast<float>(dot);
                    if (DenseRaw<T>::needs_sum) {
                        const int s = xsum[(static_cast<size_t>(m) * nblocks + b) * 32 + lane];
                        v = fmaf(-cb, static_cast<float>(s), v);
                    }
                    acc[m] = fmaf(xsc[static_cast<size_t>(m) * nchunks + chunk], v, acc[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = acc[m];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) y[static_cast<size_t>(m) * N + row] = v;
            }
        }
    }
}

template <int T, int M, bool PREP>
__global__ void __launch_bounds__(256) dense_dp4a_pair_kernel(const uint8_t* __restrict__ w,
                                                              const float* __restrict__ x,
                                                              const uint8_t* __restrict__ gxq,
                                                              const float* __restrict__ gxsc,
                                                              const int16_t* __restrict__ gxsum,
                                                              float* __restrict__ y, int N, int K, int ntiles) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblocks = K >> 8;
    const int nchunks = K >> 3;
    uint8_t* xq = smem;
    float* xsc = reinterpret_cast<float*>(xq + static_cast<size_t>(M) * K);
    int16_t* xsum = reinterpret_cast<int16_t*>(xsc + static_cast<size_t>(M) * nchunks);
    if constexpr (PREP) {
        const int xqv = (M * K) >> 4;
        for (int i = tid; i < xqv; i += 256)
            reinterpret_cast<uint4*>(xq)[i] = __ldg(reinterpret_cast<const uint4*>(gxq) + i);
        const int scv = (M * nchunks) >> 2;
        for (int i = tid; i < scv; i += 256)
            reinterpret_cast<float4*>(xsc)[i] = __ldg(reinterpret_cast<const float4*>(gxsc) + i);
        if (DenseRaw<T>::needs_sum) {
            const int smv = (M * nblocks * 32) >> 3;
            for (int i = tid; i < smv; i += 256)
                reinterpret_cast<uint4*>(xsum)[i] = __ldg(reinterpret_cast<const uint4*>(gxsum) + i);
        }
    } else {
        for (int g = tid; g < M * nchunks; g += 256) {
            const int m = g / nchunks, chunk = g - m * nchunks;
            uint32_t w0, w1;
            float sc;
            int sm;
            quant_chunk8(x + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8, w0, w1, sc, sm);
            *reinterpret_cast<uint2*>(xq + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8) =
                make_uint2(w0, w1);
            xsc[g] = sc;
            if (DenseRaw<T>::needs_sum) {
                const int b = chunk >> 5, ln = chunk & 31;
                xsum[(static_cast<size_t>(m) * nblocks + b) * 32 + ln] = static_cast<int16_t>(sm);
            }
        }
    }
    __syncthreads();
    const size_t row_bytes = static_cast<size_t>(nblocks) * DenseRaw<T>::bsz;
    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int rowA = tile * 16 + warp * 2;
        const int rowB = rowA + 1;
        const uint8_t* rpA = w + static_cast<size_t>(rowA) * row_bytes;
        const uint8_t* rpB = w + static_cast<size_t>(rowB) * row_bytes;
        float accA[M], accB[M];
#pragma unroll
        for (int m = 0; m < M; ++m) { accA[m] = 0.0f; accB[m] = 0.0f; }
        for (int b = 0; b < nblocks; ++b) {
            typename DenseRaw<T>::Raw ra, rb;
            DenseRaw<T>::load(rpA + static_cast<size_t>(b) * DenseRaw<T>::bsz, lane, ra);
            DenseRaw<T>::load(rpB + static_cast<size_t>(b) * DenseRaw<T>::bsz, lane, rb);
            uint32_t w0a, w1a, w0b, w1b;
            float caa, cba, cab, cbb;
            DenseRaw<T>::eval(ra, lane, w0a, w1a, caa, cba);
            DenseRaw<T>::eval(rb, lane, w0b, w1b, cab, cbb);
            const int chunk = b * 32 + lane;
            const int b32 = (b * 32 + lane) & 31;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint2 xb = *reinterpret_cast<const uint2*>(
                    xq + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8);
                const float sc = xsc[static_cast<size_t>(m) * nchunks + chunk];
                const int dotA = dp4a_words(w0a, w1a, xb.x, xb.y);
                const int dotB = dp4a_words(w0b, w1b, xb.x, xb.y);
                float vA = caa * static_cast<float>(dotA);
                float vB = cab * static_cast<float>(dotB);
                if (DenseRaw<T>::needs_sum) {
                    const int sm = xsum[(static_cast<size_t>(m) * nblocks + b) * 32 + lane];
                    vA = fmaf(-cba, static_cast<float>(sm), vA);
                    vB = fmaf(-cbb, static_cast<float>(sm), vB);
                }
                accA[m] = fmaf(sc, vA, accA[m]);
                accB[m] = fmaf(sc, vB, accB[m]);
            }
            (void)b32;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float va = accA[m], vb = accB[m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                va += __shfl_down_sync(0xffffffffu, va, o);
                vb += __shfl_down_sync(0xffffffffu, vb, o);
            }
            if (lane == 0) {
                y[static_cast<size_t>(m) * N + rowA] = va;
                y[static_cast<size_t>(m) * N + rowB] = vb;
            }
        }
    }
}

template <typename Fn>
static inline void dense_optin_smem(Fn fn, size_t smem) {
    if (smem > 48 * 1024)
        cudaFuncSetAttribute(reinterpret_cast<const void*>(fn), cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
}

template <int T, int M>
int launch_dense_dp4a(const void* w, const float* x, float* y, int N, int K, cudaStream_t st) {
    const int nblocks = K >> 8;
    const int nchunks = K >> 3;
    static const int env_rpw = []() {
        const char* e = std::getenv("ZEUS_DENSE_RPW");
        return e ? std::atoi(e) : 0;
    }();
    static const int env_prep = []() {
        const char* e = std::getenv("ZEUS_DENSE_PREP");
        return e ? std::atoi(e) : 0;
    }();
    static const int env_pgrid = []() {
        const char* e = std::getenv("ZEUS_DENSE_PGRID");
        return e ? std::atoi(e) : 0;
    }();
    static const int env_pair = []() {
        const char* e = std::getenv("ZEUS_DENSE_PAIR");
        return e ? std::atoi(e) : 1;
    }();
    int RPW = env_rpw ? env_rpw : ((M == 1) ? 1 : ((N >= 8192 || (N >= 2048 && T != 14)) ? 2 : 1));
    const size_t smem = static_cast<size_t>(M) * K + static_cast<size_t>(M) * nchunks * sizeof(float) +
                        static_cast<size_t>(M) * nblocks * 32 * sizeof(int16_t);
    const int ntiles = (N + 8 * RPW - 1) / (8 * RPW);
    int grid = ntiles;
    if (env_pgrid > 0 && env_pgrid < grid) grid = env_pgrid;
    if (env_prep) {
        const int total = M * nchunks;
        dense_dp4a_prep_kernel<<<(total + 255) / 256, 256, 0, st>>>(x, g_dxq, g_dxsc, g_dxsum, M, K,
                                                                   DenseRaw<T>::needs_sum ? 1 : 0);
    }
    if (env_pair && RPW == 2 && (N % 16) == 0) {
        dense_optin_smem(dense_dp4a_pair_kernel<T, M, false>, smem);
        dense_dp4a_pair_kernel<T, M, false><<<grid, 256, smem, st>>>(
            static_cast<const uint8_t*>(w), x, g_dxq, g_dxsc, g_dxsum, y, N, K, ntiles);
        return static_cast<int>(cudaGetLastError());
    }
#define ZLD(RP, PR)                                                                                     \
    do {                                                                                                \
        dense_optin_smem(dense_dp4a_kernel<T, M, RP, PR>, smem);                                        \
        dense_dp4a_kernel<T, M, RP, PR><<<grid, 256, smem, st>>>(                                       \
            static_cast<const uint8_t*>(w), x, g_dxq, g_dxsc, g_dxsum, y, N, K, ntiles);                \
    } while (0)
    if (env_prep) {
        if (RPW == 4) ZLD(4, true);
        else if (RPW == 2) ZLD(2, true);
        else ZLD(1, true);
    } else {
        if (RPW == 4) ZLD(4, false);
        else if (RPW == 2) ZLD(2, false);
        else ZLD(1, false);
    }
#undef ZLD
    return static_cast<int>(cudaGetLastError());
}

template <int T, int M>
int launch_dense_dp4a_pre(const void* w, const void* xq, const void* xsc, const void* xsum, float* y, int N, int K,
                          cudaStream_t st) {
    const int nblocks = K >> 8;
    const int nchunks = K >> 3;
    static const int env_rpw = []() {
        const char* e = std::getenv("ZEUS_DENSE_RPW");
        return e ? std::atoi(e) : 0;
    }();
    static const int env_pair = []() {
        const char* e = std::getenv("ZEUS_DENSE_PAIR");
        return e ? std::atoi(e) : 1;
    }();
    int RPW = env_rpw ? env_rpw : ((N >= 8192 || (N >= 2048 && T != 14)) ? 2 : 1);
    const size_t smem = static_cast<size_t>(M) * K + static_cast<size_t>(M) * nchunks * sizeof(float) +
                        static_cast<size_t>(M) * nblocks * 32 * sizeof(int16_t);
    if (env_pair && RPW == 2 && (N % 16) == 0) {
        const int ntiles = (N + 15) / 16;
        dense_optin_smem(dense_dp4a_pair_kernel<T, M, true>, smem);
        dense_dp4a_pair_kernel<T, M, true><<<ntiles, 256, smem, st>>>(
            static_cast<const uint8_t*>(w), nullptr, static_cast<const uint8_t*>(xq),
            static_cast<const float*>(xsc), static_cast<const int16_t*>(xsum), y, N, K, ntiles);
    } else {
        const int ntiles = (N + 8 * RPW - 1) / (8 * RPW);
        if (RPW == 4) {
            dense_optin_smem(dense_dp4a_kernel<T, M, 4, true>, smem);
            dense_dp4a_kernel<T, M, 4, true><<<ntiles, 256, smem, st>>>(
                static_cast<const uint8_t*>(w), nullptr, static_cast<const uint8_t*>(xq),
                static_cast<const float*>(xsc), static_cast<const int16_t*>(xsum), y, N, K, ntiles);
        } else if (RPW == 2) {
            dense_optin_smem(dense_dp4a_kernel<T, M, 2, true>, smem);
            dense_dp4a_kernel<T, M, 2, true><<<ntiles, 256, smem, st>>>(
                static_cast<const uint8_t*>(w), nullptr, static_cast<const uint8_t*>(xq),
                static_cast<const float*>(xsc), static_cast<const int16_t*>(xsum), y, N, K, ntiles);
        } else {
            dense_optin_smem(dense_dp4a_kernel<T, M, 1, true>, smem);
            dense_dp4a_kernel<T, M, 1, true><<<ntiles, 256, smem, st>>>(
                static_cast<const uint8_t*>(w), nullptr, static_cast<const uint8_t*>(xq),
                static_cast<const float*>(xsc), static_cast<const int16_t*>(xsum), y, N, K, ntiles);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

template <int T>
int dispatch_dense_m_pre(const void* w, const void* xq, const void* xsc, const void* xsum, float* y, int M, int N,
                         int K, cudaStream_t st) {
    switch (M) {
        case 1: return launch_dense_dp4a_pre<T, 1>(w, xq, xsc, xsum, y, N, K, st);
        case 2: return launch_dense_dp4a_pre<T, 2>(w, xq, xsc, xsum, y, N, K, st);
        case 3: return launch_dense_dp4a_pre<T, 3>(w, xq, xsc, xsum, y, N, K, st);
        case 4: return launch_dense_dp4a_pre<T, 4>(w, xq, xsc, xsum, y, N, K, st);
        case 5: return launch_dense_dp4a_pre<T, 5>(w, xq, xsc, xsum, y, N, K, st);
        case 6: return launch_dense_dp4a_pre<T, 6>(w, xq, xsc, xsum, y, N, K, st);
        case 7: return launch_dense_dp4a_pre<T, 7>(w, xq, xsc, xsum, y, N, K, st);
        case 8: return launch_dense_dp4a_pre<T, 8>(w, xq, xsc, xsum, y, N, K, st);
        default: return -2;
    }
}

template <int T>
int dispatch_dense_m(const void* w, const float* x, float* y, int M, int N, int K, cudaStream_t st) {
    switch (M) {
        case 1: return launch_dense_dp4a<T, 1>(w, x, y, N, K, st);
        case 2: return launch_dense_dp4a<T, 2>(w, x, y, N, K, st);
        case 3: return launch_dense_dp4a<T, 3>(w, x, y, N, K, st);
        case 4: return launch_dense_dp4a<T, 4>(w, x, y, N, K, st);
        case 5: return launch_dense_dp4a<T, 5>(w, x, y, N, K, st);
        case 6: return launch_dense_dp4a<T, 6>(w, x, y, N, K, st);
        case 7: return launch_dense_dp4a<T, 7>(w, x, y, N, K, st);
        case 8: return launch_dense_dp4a<T, 8>(w, x, y, N, K, st);
        default: return -2;
    }
}

// ===================== Draft-head Q4sym (блок 256: 128Б нибблов lane-major + 8 half scales) =====================
__global__ void __launch_bounds__(256) quantize_head_q6k_q4sym_kernel(const uint8_t* __restrict__ w6,
                                                                     uint8_t* __restrict__ wq4, int rows, int cols) {
    const int nblocks = cols >> 8;
    const int total = rows * nblocks;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int idx = blockIdx.x * 8 + warp;
    if (idx >= total) return;
    const int row = idx / nblocks, b = idx - row * nblocks;
    const uint8_t* blk = w6 + (static_cast<size_t>(row) * nblocks + b) * DenseRaw<14>::bsz;
    typename DenseRaw<14>::Raw r;
    DenseRaw<14>::load(blk, lane, r);
    uint32_t w0, w1;
    float ca, cb;
    DenseRaw<14>::eval(r, lane, w0, w1, ca, cb);
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = ca * static_cast<float>((w0 >> (8 * j)) & 0xFFu) - cb;
        v[j + 4] = ca * static_cast<float>((w1 >> (8 * j)) & 0xFFu) - cb;
    }
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float scale = amax * 0.125f;
    uint32_t pack = 0;
    if (scale > 0.0f) {
        const float inv = 1.0f / scale;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = __float2int_rn(v[j] * inv);
            q = max(-8, min(7, q));
            pack |= static_cast<uint32_t>(q + 8) << (4 * j);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) pack |= 8u << (4 * j);
    }
    uint8_t* out = wq4 + (static_cast<size_t>(row) * nblocks + b) * 144;
    *reinterpret_cast<uint32_t*>(out + lane * 4) = pack;
    if ((lane & 3) == 0) {
        const __half h = __float2half_rn(scale);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        memcpy(out + 128 + 2 * (lane >> 2), &bits, 2);
    }
}

template <int M>
__global__ void __launch_bounds__(256) head_q4sym_gemm_kernel(const uint8_t* __restrict__ wq4,
                                                              const float* __restrict__ x, float* __restrict__ y,
                                                              int N, int K) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblocks = K >> 8;
    const int nchunks = K >> 3;
    uint8_t* xq = smem;
    float* xsc = reinterpret_cast<float*>(xq + static_cast<size_t>(M) * K);
    for (int g = tid; g < M * nchunks; g += 256) {
        const int m = g / nchunks, chunk = g - m * nchunks;
        uint32_t w0, w1;
        float sc;
        int sm;
        quant_chunk8(x + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8, w0, w1, sc, sm);
        *reinterpret_cast<uint2*>(xq + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8) =
            make_uint2(w0, w1);
        xsc[g] = sc;
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const uint8_t* rp = wq4 + static_cast<size_t>(row) * nblocks * 144;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* blk = rp + static_cast<size_t>(b) * 144;
        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(blk + lane * 4));
        const uint32_t t0 = w & 0x0F0F0F0Fu;
        const uint32_t t1 = (w >> 4) & 0x0F0F0F0Fu;
        const uint32_t b0 = __byte_perm(t0, t1, 0x5140u);
        const uint32_t b1 = __byte_perm(t0, t1, 0x7362u);
        const uint32_t w0 = __vsub4(b0, 0x08080808u);
        const uint32_t w1 = __vsub4(b1, 0x08080808u);
        uint16_t hb;
        memcpy(&hb, blk + 128 + 2 * (lane >> 2), 2);
        const float ws = __half2float(*reinterpret_cast<const __half*>(&hb));
        const int chunk = b * 32 + lane;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint2 xb = *reinterpret_cast<const uint2*>(
                xq + static_cast<size_t>(m) * K + static_cast<size_t>(chunk) * 8);
            const int d = dp4a_words(w0, w1, xb.x, xb.y);
            acc[m] = fmaf(xsc[static_cast<size_t>(m) * nchunks + chunk] * ws, static_cast<float>(d), acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) y[static_cast<size_t>(m) * N + row] = v;
    }
}

}  // namespace

int dense_dp4a_gemm(uint32_t t, const void* w, const float* x, float* y, int M, int N, int K) {
    if (M < 1 || M > 8 || (K & 255) != 0 || K <= 0) return -1;
    cudaStream_t st = ZS;
    switch (static_cast<GgufType>(t)) {
        case GgufType::Q4_K: return dispatch_dense_m<12>(w, x, y, M, N, K, st);
        case GgufType::Q5_K: return dispatch_dense_m<13>(w, x, y, M, N, K, st);
        case GgufType::Q6_K: return dispatch_dense_m<14>(w, x, y, M, N, K, st);
        case GgufType::IQ4_XS: return dispatch_dense_m<23>(w, x, y, M, N, K, st);
        default: return -1;
    }
}

int dense_dp4a_gemm_pre(uint32_t t, const void* w, const void* xq, const void* xsc, const void* xsum, float* y,
                        int M, int N, int K) {
    if (M < 1 || M > 8 || (K & 255) != 0 || K <= 0) return -1;
    cudaStream_t st = ZS;
    switch (static_cast<GgufType>(t)) {
        case GgufType::Q4_K: return dispatch_dense_m_pre<12>(w, xq, xsc, xsum, y, M, N, K, st);
        case GgufType::Q5_K: return dispatch_dense_m_pre<13>(w, xq, xsc, xsum, y, M, N, K, st);
        case GgufType::Q6_K: return dispatch_dense_m_pre<14>(w, xq, xsc, xsum, y, M, N, K, st);
        case GgufType::IQ4_XS: return dispatch_dense_m_pre<23>(w, xq, xsc, xsum, y, M, N, K, st);
        default: return -1;
    }
}

int gemm_quant_dispatch(uint32_t t, const void* w, const float* x, float* y, int M, int N, int K) {
    if (M < 1 || M > 16 || (K & 255) != 0) return -100;
    // X -> fp16 один раз на вызов (кэш в статическом буфере устройства), затем все N-тайлы читают fp16.
    static __half* xh = nullptr;
    static size_t cap = 0;
    (void)xh; (void)cap;
    const size_t need = static_cast<size_t>(M) * K;
    if (need > g_xh_cap) return -2;
    __half* xh2 = g_xh;
    xh = xh2; cap = g_xh_cap;
    const int nth = (static_cast<int>(need) + 255) / 256;
    gq_f32_to_f16<<<nth, 256, 0, ZS>>>(x, xh, static_cast<int>(need));
    switch (static_cast<GgufType>(t)) {
        case GgufType::Q4_K: return launch_q<12>(w, xh, y, M, N, K);
        case GgufType::Q5_K: return launch_q<13>(w, xh, y, M, N, K);
        case GgufType::Q6_K: return launch_q<14>(w, xh, y, M, N, K);
        case GgufType::IQ2_XXS: return launch_q<16>(w, xh, y, M, N, K);
        case GgufType::IQ2_XS: return launch_q<17>(w, xh, y, M, N, K);
        case GgufType::IQ3_XXS: return launch_q<18>(w, xh, y, M, N, K);
        case GgufType::IQ3_S: return launch_q<21>(w, xh, y, M, N, K);
        case GgufType::IQ2_S: return launch_q<22>(w, xh, y, M, N, K);
        case GgufType::IQ4_XS: return launch_q<23>(w, xh, y, M, N, K);
        case GgufType::IQ1_M: return launch_q<29>(w, xh, y, M, N, K);
        case GgufType::Q8_0: return launch_q<8>(w, xh, y, M, N, K);
        case GgufType::BF16: return launch_q<30>(w, xh, y, M, N, K);
        case GgufType::F32: return launch_q<0>(w, xh, y, M, N, K);
        default: return -1;
    }
}

int quantize_head_q6k_to_q4sym(const void* w6, void* wq4, int rows, int cols, void* stream) {
    if ((cols & 255) != 0) return -1;
    const int total = rows * (cols >> 8);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    quantize_head_q6k_q4sym_kernel<<<(total + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint8_t*>(w6), reinterpret_cast<uint8_t*>(wq4), rows, cols);
    return static_cast<int>(cudaGetLastError());
}

int head_q4sym_gemm(const void* wq4, const float* x, float* y, int rows, int cols, void* stream, int M) {
    if ((cols & 255) != 0 || rows <= 0 || M < 1 || M > 8) return -1;
    const size_t smem = static_cast<size_t>(M) * cols + static_cast<size_t>(M) * (cols >> 3) * sizeof(float);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
#define ZH4(MV)                                                                                         \
    case MV:                                                                                            \
        head_q4sym_gemm_kernel<MV><<<(rows + 7) / 8, 256, smem, st>>>(                                  \
            reinterpret_cast<const uint8_t*>(wq4), x, y, rows, cols);                                   \
        break;
    switch (M) {
        ZH4(1) ZH4(2) ZH4(3) ZH4(4) ZH4(5) ZH4(6) ZH4(7) ZH4(8)
        default: return -1;
    }
#undef ZH4
    return static_cast<int>(cudaGetLastError());
}

}  // namespace zeus::cuda
