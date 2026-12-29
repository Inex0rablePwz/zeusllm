// ZeusLLM — батчевые GEMV по квантованным форматам GGUF (M<=8): деквант блока веса считается один раз,
// затем M FMA по активациям (вес читается из VRAM один раз на M токенов).
#include "zeus/cuda/batched.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstring>
#include <cstdint>

#include "zeus/gguf.hpp"

namespace zeus::cuda { extern cudaStream_t g_zeus_stream; }
#define ZS (::zeus::cuda::g_zeus_stream)
#define BM 16

namespace zeus::cuda {
namespace {

#include "iq_tables_dev.cuh"
__device__ const int8_t kZeus_kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

__device__ __forceinline__ float bsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float bhalf(const uint8_t* p) {
    uint16_t b; memcpy(&b, p, 2);
    return __half2float(*reinterpret_cast<const __half*>(&b));
}
__device__ __forceinline__ void bq4k_scale_min(int k, const uint8_t* sc, int& s, int& m) {
    if (k < 4) { s = sc[k] & 63; m = sc[k + 4] & 63; }
    else { s = (sc[k + 4] & 0x0F) | ((sc[k - 4] >> 6) << 4); m = (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4); }
}
__device__ __forceinline__ void bgrid8(uint64_t g, uint8_t sg, float* v) {
    const uint32_t lo = static_cast<uint32_t>(g), hi = static_cast<uint32_t>(g >> 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = static_cast<float>((lo >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
        v[j + 4] = static_cast<float>((hi >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
    }
}
__device__ __forceinline__ void bgrid8_i8(uint64_t g, float* v) {
    const uint32_t lo = static_cast<uint32_t>(g), hi = static_cast<uint32_t>(g >> 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = static_cast<float>(static_cast<int8_t>((lo >> (8 * j)) & 0xFF));
        v[j + 4] = static_cast<float>(static_cast<int8_t>((hi >> (8 * j)) & 0xFF));
    }
}
// dot 8 contiguous values v[0..7] с x_m[base..base+7]
__device__ __forceinline__ void bdot8(float* acc, const float* v, const float* x, int cols, int base, int M) {
    _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) {
        const float* xm = x + static_cast<size_t>(m) * cols + base;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xm));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xm + 4));
        float d = v[0] * xa.x;
        d = fmaf(v[1], xa.y, d);
        d = fmaf(v[2], xa.z, d);
        d = fmaf(v[3], xa.w, d);
        d = fmaf(v[4], xb.x, d);
        d = fmaf(v[5], xb.y, d);
        d = fmaf(v[6], xb.z, d);
        d = fmaf(v[7], xb.w, d);
        acc[m] += d;
    }
}
__device__ __forceinline__ void bwrite(float* y, const float* acc, int r, int rows, int M) {
#pragma unroll
    for (int m = 0; m < BM; ++m) if (m < M) y[static_cast<size_t>(m) * rows + r] = acc[m];
}
__device__ __forceinline__ void binit(float* acc) {
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
}
__device__ __forceinline__ void bsum_all(float* acc, int M) {
    _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) acc[m] = bsum(acc[m]);
}

__device__ __forceinline__ void bwrite_blockred(const float* acc, float* sh, float* y, int r, int rows, int M) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) {
        const float v = bsum(acc[m]);
        if (lane == 0) sh[m * 8 + wid] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) {
            float s = 0.0f;
            for (int w = 0; w < nw; ++w) s += sh[m * 8 + w];
            y[static_cast<size_t>(m) * rows + r] = s;
        }
    }
}

// Q8_0: блок на строку (split-K потоками), M аккумуляторов — хорошо для малых rows (hc_down 260x8192 и т.п.).
__global__ void b_q8_0(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                       int rows, int cols, int M) {
    __shared__ float sh[BM * 8];
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    const uint8_t* row = w + static_cast<size_t>(r) * ((cols >> 5) * 34);
    float acc[BM]; binit(acc);
    for (int c = t; c < cols; c += blockDim.x) {
        const uint8_t* blk = row + (c >> 5) * 34;
        const float v = bhalf(blk) * static_cast<float>(reinterpret_cast<const int8_t*>(blk)[2 + (c & 31)]);
        _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) acc[m] += v * x[static_cast<size_t>(m) * cols + c];
    }
    bwrite_blockred(acc, sh, y, r, rows, M);
}

__global__ void b_q4_k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                       int rows, int cols, int M) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const size_t stride = static_cast<size_t>(nb) * 144;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 144;
            const float d = bhalf(blk), dm = bhalf(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* q = blk + 16;
            for (int c = 0; c < 4; ++c) {
                int s1, m1, s2, m2;
                bq4k_scale_min(c * 2, sc, s1, m1);
                bq4k_scale_min(c * 2 + 1, sc, s2, m2);
                const uint8_t qb = q[c * 32 + lane];
                const float v1 = d * s1 * (qb & 0x0F) - dm * m1;
                const float v2 = d * s2 * (qb >> 4) - dm * m2;
                const int base = b * 256 + c * 64 + lane;
                _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) {
                    const float* xm = x + static_cast<size_t>(m) * cols;
                    acc[m] += v1 * xm[base] + v2 * xm[base + 32];
                }
            }
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_q5_k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                       int rows, int cols, int M) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const size_t stride = static_cast<size_t>(nb) * 176;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 176;
            const float d = bhalf(blk), dm = bhalf(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            const int qhb = qh[lane];
            int u1 = 1, u2 = 2;
            for (int c = 0; c < 4; ++c) {
                int s1, m1, s2, m2;
                bq4k_scale_min(c * 2, sc, s1, m1);
                bq4k_scale_min(c * 2 + 1, sc, s2, m2);
                const uint8_t qb = ql[c * 32 + lane];
                const int h1 = (qhb & u1) ? 16 : 0, h2 = (qhb & u2) ? 16 : 0;
                const float v1 = d * s1 * ((qb & 0x0F) + h1) - dm * m1;
                const float v2 = d * s2 * ((qb >> 4) + h2) - dm * m2;
                const int base = b * 256 + c * 64 + lane;
                _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) {
                    const float* xm = x + static_cast<size_t>(m) * cols;
                    acc[m] += v1 * xm[base] + v2 * xm[base + 32];
                }
                u1 <<= 2; u2 <<= 2;
            }
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_q6_k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                       int rows, int cols, int M) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const size_t stride = static_cast<size_t>(nb) * 224;
    const int sub = lane >> 4;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 224;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = bhalf(blk + 208);
            for (int half = 0; half < 2; ++half) {
                const uint8_t* qlp = ql + half * 64;
                const uint8_t* qhp = qh + half * 32;
                const int l = lane;
                const int q1 = (qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4);
                const int q2 = (qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4);
                const int q3 = (qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4);
                const int q4 = (qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4);
                const int sb = half * 8 + sub;
                const float v1 = d * sc[sb + 0] * (q1 - 32);
                const float v2 = d * sc[sb + 2] * (q2 - 32);
                const float v3 = d * sc[sb + 4] * (q3 - 32);
                const float v4 = d * sc[sb + 6] * (q4 - 32);
                const int base = b * 256 + half * 128 + l;
                _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) {
                    const float* xm = x + static_cast<size_t>(m) * cols + base;
                    acc[m] += v1 * xm[0] + v2 * xm[32] + v3 * xm[64] + v4 * xm[96];
                }
            }
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

// IQ-типы: lane = группа из 8 подряд идущих значений (lane*8 .. lane*8+7).
__global__ void b_iq3_s(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                        int rows, int cols, int M) {
    __shared__ uint32_t sgrid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sgrid[i] = kZeus_iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const int sb = lane >> 2, ll = lane & 3, p = sb >> 1, half = sb & 1;
    const int qs_off = 2 + p * 16 + half * 8 + 2 * ll;
    const int qh_off = 66 + sb, signs_off = 74 + lane, scales_off = 106 + p;
    const int sh1 = 8 - 2 * ll, sh2 = 7 - 2 * ll;
    const size_t stride = static_cast<size_t>(nb) * 112;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 112;
            const float d = bhalf(blk);
            const uint8_t qh = blk[qh_off], sg = blk[signs_off], sc = blk[scales_off];
            const int nib = half ? (sc >> 4) : (sc & 0xF);
            const float db = d * (1.0f + 2.0f * nib);
            const uint32_t g1 = sgrid[blk[qs_off] | ((qh << sh1) & 256u)];
            const uint32_t g2 = sgrid[blk[qs_off + 1] | ((qh << sh2) & 256u)];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = db * ((g1 >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
                v[j + 4] = db * ((g2 >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
            bdot8(acc, v, x, cols, b * 256 + lane * 8, M);
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_iq3_xxs(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                          int rows, int cols, int M) {
    __shared__ uint32_t sgrid[256];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sgrid[i] = kZeus_iq3xxs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const int ib = lane >> 2, ll = lane & 3;
    const int qs_off = 2 + 8 * ib + 2 * ll, aux_off = 66 + 4 * ib;
    const size_t stride = static_cast<size_t>(nb) * 98;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 98;
            const float d = bhalf(blk);
            uint32_t aux; memcpy(&aux, blk + aux_off, 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sg = ssigns[(aux >> (7 * ll)) & 127];
            const uint32_t g1 = sgrid[blk[qs_off]], g2 = sgrid[blk[qs_off + 1]];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = db * ((g1 >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
                v[j + 4] = db * ((g2 >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
            bdot8(acc, v, x, cols, b * 256 + lane * 8, M);
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_iq4_xs(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                         int rows, int cols, int M) {
    __shared__ int8_t slut[16];
    if (threadIdx.x < 16) slut[threadIdx.x] = kZeus_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const int sb = lane >> 2, ll = lane & 3;
    const size_t stride = static_cast<size_t>(nb) * 136;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 136;
            const float d = bhalf(blk);
            uint16_t sh; memcpy(&sh, blk + 2, 2);
            const int ls = ((blk[4 + (sb >> 1)] >> (4 * (sb & 1))) & 0x0F) | (((sh >> (2 * sb)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            uint32_t q4; memcpy(&q4, blk + 8 + 16 * sb + 4 * ll, 4);
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int byte = (q4 >> (8 * j)) & 0xFF;
                v[j] = dl * static_cast<float>(slut[byte & 0xF]);
                v[j + 4] = dl * static_cast<float>(slut[byte >> 4]);
            }
            const int base = b * 256 + sb * 32 + ll * 4;
            _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) {
                const float* xm = x + static_cast<size_t>(m) * cols + base;
                acc[m] += v[0] * xm[0] + v[1] * xm[1] + v[2] * xm[2] + v[3] * xm[3];
                acc[m] += v[4] * xm[16] + v[5] * xm[17] + v[6] * xm[18] + v[7] * xm[19];
            }
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_iq2_xxs(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                          int rows, int cols, int M) {
    __shared__ uint64_t sgrid[256];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sgrid[i] = kZeus_iq2xxs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t stride = static_cast<size_t>(nb) * 66;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 66;
            const float d = bhalf(blk);
            uint32_t a1; memcpy(&a1, blk + 2 + 8 * ib + 4, 4);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            float v[8];
            bgrid8(sgrid[blk[2 + 8 * ib + l]], ssigns[(a1 >> (7 * l)) & 127], v);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] *= db;
            bdot8(acc, v, x, cols, b * 256 + lane * 8, M);
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_iq2_xs(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                         int rows, int cols, int M) {
    __shared__ uint64_t sgrid[512];
    __shared__ uint8_t ssigns[128];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sgrid[i] = kZeus_iq2xs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) ssigns[i] = kZeus_ksigns_iq2xs[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t stride = static_cast<size_t>(nb) * 74;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 74;
            const float d = bhalf(blk);
            uint16_t q16; memcpy(&q16, blk + 2 + 2 * lane, 2);
            const int sc = blk[66 + ib];
            const int n = (l < 2) ? (sc & 0x0F) : (sc >> 4);
            const float db = d * (0.5f + static_cast<float>(n)) * 0.25f;
            float v[8];
            bgrid8(sgrid[q16 & 511], ssigns[q16 >> 9], v);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] *= db;
            bdot8(acc, v, x, cols, b * 256 + lane * 8, M);
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_iq2_s(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                        int rows, int cols, int M) {
    __shared__ uint64_t sgrid[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) sgrid[i] = kZeus_iq2s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t stride = static_cast<size_t>(nb) * 82;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 82;
            const float d = bhalf(blk);
            const uint8_t qh = blk[66 + ib];
            const int sc = blk[74 + ib];
            const int n = (l < 2) ? (sc & 0x0F) : (sc >> 4);
            const float db = d * (0.5f + static_cast<float>(n)) * 0.25f;
            const uint32_t idx = blk[2 + lane] | (((qh >> (2 * l)) & 3u) << 8);
            float v[8];
            bgrid8(sgrid[idx], blk[34 + lane], v);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] *= db;
            bdot8(acc, v, x, cols, b * 256 + lane * 8, M);
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_iq1_m(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                        int rows, int cols, int M) {
    __shared__ uint64_t sgrid[2048];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) sgrid[i] = kZeus_iq1s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nb = cols >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const int shift_sc = 6 * (ib & 1) + (l < 2 ? 0 : 3);
    const int sc_word_off = 48 + 2 * (ib >> 1);
    const int qh_off = 32 + 2 * ib + (l >> 1);
    const int shift_qh = (l & 1) ? 4 : 8;
    const int delta_bit = (l & 1) ? 0x80 : 0x08;
    const size_t stride = static_cast<size_t>(nb) * 56;
    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* row = w + static_cast<size_t>(r) * stride;
        float acc[BM]; binit(acc);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 56;
            uint2 sc0; memcpy(&sc0, blk + 48, 8);
            const uint32_t s00 = sc0.x & 0xFFFF, s01 = sc0.x >> 16, s02 = sc0.y & 0xFFFF, s03 = sc0.y >> 16;
            const uint16_t scale = static_cast<uint16_t>((s00 >> 12) | ((s01 >> 8) & 0xF0) | ((s02 >> 4) & 0xF00) | (s03 & 0xF000));
            const float dd = bhalf(reinterpret_cast<const uint8_t*>(&scale));
            uint16_t sw; memcpy(&sw, blk + sc_word_off, 2);
            const float dl = dd * static_cast<float>(2 * ((sw >> shift_sc) & 7) + 1);
            const uint8_t qh = blk[qh_off];
            const uint32_t idx = blk[lane] | ((qh << shift_qh) & 0x700u);
            const float delta = (qh & delta_bit) ? -0.125f : 0.125f;
            float v[8];
            bgrid8_i8(sgrid[idx], v);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = dl * (v[j] + delta);
            bdot8(acc, v, x, cols, b * 256 + lane * 8, M);
        }
        bsum_all(acc, M);
        if (lane == 0) bwrite(y, acc, r, rows, M);
    }
}

__global__ void b_bf16(const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                       int rows, int cols, int M) {
    __shared__ float sh[BM * 8];
    const int r = blockIdx.x;
    const __nv_bfloat16* row = w + static_cast<size_t>(r) * cols;
    float acc[BM]; binit(acc);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(row[c]);
        _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) acc[m] += v * x[static_cast<size_t>(m) * cols + c];
    }
    bwrite_blockred(acc, sh, y, r, rows, M);
}

__global__ void b_f32(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                      int rows, int cols, int M) {
    __shared__ float sh[BM * 8];
    const int r = blockIdx.x;
    const float* row = w + static_cast<size_t>(r) * cols;
    float acc[BM]; binit(acc);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = row[c];
        _Pragma("unroll") for (int m = 0; m < BM; ++m) if (m < M) acc[m] += v * x[static_cast<size_t>(m) * cols + c];
    }
    bwrite_blockred(acc, sh, y, r, rows, M);
}

}  // namespace

int gemv_batched_dispatch(uint32_t t, const void* w, const float* x, float* y, int rows, int cols, int M) {
    if (M < 1 || M > BM) return -100;
    int blocks = (rows + 7) / 8;
    if (blocks > 4096) blocks = 4096;
    const int threads = 256;
    switch (static_cast<GgufType>(t)) {
        case GgufType::Q8_0: b_q8_0<<<rows, 128, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::Q4_K: b_q4_k<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::Q5_K: b_q5_k<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::Q6_K: b_q6_k<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::IQ3_S: b_iq3_s<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::IQ3_XXS: b_iq3_xxs<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::IQ4_XS: b_iq4_xs<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::IQ2_XXS: b_iq2_xxs<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::IQ2_XS: b_iq2_xs<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::IQ2_S: b_iq2_s<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::IQ1_M: b_iq1_m<<<blocks, threads, 0, ZS>>>((const uint8_t*)w, x, y, rows, cols, M); break;
        case GgufType::BF16: b_bf16<<<rows, 128, 0, ZS>>>((const __nv_bfloat16*)w, x, y, rows, cols, M); break;
        case GgufType::F32: b_f32<<<rows, 128, 0, ZS>>>((const float*)w, x, y, rows, cols, M); break;
        default: return -1;
    }
    return static_cast<int>(cudaGetLastError());
}
}  // namespace zeus::cuda
