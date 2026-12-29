// ZeusLLM — быстрый транспонированный GEMV (M<=8 / M=1), decode.
// Q8_0: тайловый формат [kb][rt][lane32][32 байта] + fp32 scales; dp4a по int8-квантованному x (32-блок).
// F32:  плоский [k][rows] (коалесценция по 32 строкам), x срезом в shared (float4 broadcast).
// 8 варпов делят k-подзадачи (KB=16 байт), суммируются в shared; split-K по блокам при малых rows.
#include "zeus/cuda/tmat.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cuda_bf16.h>

namespace zeus::cuda {
namespace {

constexpr int TM_NW = 8;   // варпов в блоке
constexpr int TM_KB = 16;  // байт k на lane в одной подзадаче варпа

template <int M, int NWARPS, int KBB>
__global__ void __launch_bounds__(NWARPS * 32) tgemv_q8_sub_kernel(const int8_t* __restrict__ T,
                                                                   const float* __restrict__ S,
                                                                   const float* __restrict__ x,
                                                                   float* __restrict__ out,
                                                                   float* __restrict__ partial, int rows, int rows_pad,
                                                                   int cols, int ksplit) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int Kslice = cols / ksplit;
    const int nkb_slice = Kslice >> 5;
    const int r0 = blockIdx.x * 32;
    const int rt = blockIdx.x;
    const int rtiles = rows_pad >> 5;
    const int s = blockIdx.y;
    const int kbase = s * Kslice;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    float* sx = reinterpret_cast<float*>(xq + static_cast<size_t>(M) * Kslice);
    float* red = sx + static_cast<size_t>(M) * nkb_slice;
    for (int g = warp; g < M * nkb_slice; g += NWARPS) {
        const int m = g / nkb_slice, kb = g - m * nkb_slice;
        const float v = __ldg(x + static_cast<size_t>(m) * cols + kbase + kb * 32 + lane);
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        int q = 0;
        if (am > 0.0f) {
            q = __float2int_rn(v * (127.0f / am));
            q = max(-127, min(127, q));
        }
        xq[static_cast<size_t>(m) * Kslice + kb * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) sx[static_cast<size_t>(m) * nkb_slice + kb] = am * (1.0f / 127.0f);
    }
    __syncthreads();
    const int r = r0 + lane;
    const int kb0 = kbase >> 5;
    const int chunks = 32 / KBB;
    const int ntasks = nkb_slice * chunks;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if (r < rows_pad) {
        for (int task = warp; task < ntasks; task += NWARPS) {
            const int kb = task / chunks, ch = task - kb * chunks;
            const int gkb = kb0 + kb;
            const size_t base = (static_cast<size_t>(gkb) * rtiles + rt) * 1024 +
                                static_cast<size_t>(lane) * 32 + ch * KBB;
            const int off = kb * 32 + ch * KBB;
            const float sc = __ldg(S + static_cast<size_t>(gkb) * rows_pad + r);
            if constexpr (KBB == 8) {
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(T + base));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(m) * Kslice + off);
                    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(xv.x), 0);
                    d = __dp4a(static_cast<int>(w.y), static_cast<int>(xv.y), d);
                    acc[m] = fmaf(sc * sx[static_cast<size_t>(m) * nkb_slice + kb], static_cast<float>(d), acc[m]);
                }
            } else {
                const uint4 w = __ldg(reinterpret_cast<const uint4*>(T + base));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(m) * Kslice + off);
                    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(xv.x), 0);
                    d = __dp4a(static_cast<int>(w.y), static_cast<int>(xv.y), d);
                    d = __dp4a(static_cast<int>(w.z), static_cast<int>(xv.z), d);
                    d = __dp4a(static_cast<int>(w.w), static_cast<int>(xv.w), d);
                    acc[m] = fmaf(sc * sx[static_cast<size_t>(m) * nkb_slice + kb], static_cast<float>(d), acc[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) red[(warp * M + m) * 32 + lane] = acc[m];
    __syncthreads();
    if (warp == 0 && r < rows) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) v += red[(w * M + m) * 32 + lane];
            if (ksplit == 1) out[static_cast<size_t>(m) * rows + r] = v;
            else partial[static_cast<size_t>(s) * M * rows + static_cast<size_t>(m) * rows + r] = v;
        }
    }
}

template <int M, int NWARPS, int KBB>
__global__ void __launch_bounds__(NWARPS * 32) tgemv_q8_sub_pre_kernel(
    const int8_t* __restrict__ T, const float* __restrict__ S, const int8_t* __restrict__ gxq,
    const float* __restrict__ gxsc, float* __restrict__ out, float* __restrict__ partial, int rows, int rows_pad,
    int cols, int ksplit) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int Kslice = cols / ksplit;
    const int nkb_slice = Kslice >> 5;
    const int r0 = blockIdx.x * 32;
    const int rt = blockIdx.x;
    const int rtiles = rows_pad >> 5;
    const int s = blockIdx.y;
    const int kbase = s * Kslice;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    float* sx = reinterpret_cast<float*>(xq + static_cast<size_t>(M) * Kslice);
    float* red = sx + static_cast<size_t>(M) * nkb_slice;
    {
        const int per_m = Kslice >> 4;
        const int qvec = M * per_m;
        for (int i = tid; i < qvec; i += NWARPS * 32) {
            const int m = i / per_m, off = (i - m * per_m) * 16;
            reinterpret_cast<uint4*>(xq)[i] =
                __ldg(reinterpret_cast<const uint4*>(gxq + static_cast<size_t>(m) * cols + kbase + off));
        }
        const int nsc = M * nkb_slice;
        const int kb0 = kbase >> 5;
        for (int i = tid; i < nsc; i += NWARPS * 32) {
            const int m = i / nkb_slice, kb = i - m * nkb_slice;
            sx[i] = __ldg(gxsc + static_cast<size_t>(m) * (cols >> 5) + kb0 + kb);
        }
    }
    __syncthreads();
    const int r = r0 + lane;
    const int kb0 = kbase >> 5;
    const int chunks = 32 / KBB;
    const int ntasks = nkb_slice * chunks;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if (r < rows_pad) {
        for (int task = warp; task < ntasks; task += NWARPS) {
            const int kb = task / chunks, ch = task - kb * chunks;
            const int gkb = kb0 + kb;
            const size_t base = (static_cast<size_t>(gkb) * rtiles + rt) * 1024 +
                                static_cast<size_t>(lane) * 32 + ch * KBB;
            const int off = kb * 32 + ch * KBB;
            const float sc = __ldg(S + static_cast<size_t>(gkb) * rows_pad + r);
            if constexpr (KBB == 8) {
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(T + base));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(m) * Kslice + off);
                    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(xv.x), 0);
                    d = __dp4a(static_cast<int>(w.y), static_cast<int>(xv.y), d);
                    acc[m] = fmaf(sc * sx[static_cast<size_t>(m) * nkb_slice + kb], static_cast<float>(d), acc[m]);
                }
            } else {
                const uint4 w = __ldg(reinterpret_cast<const uint4*>(T + base));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(m) * Kslice + off);
                    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(xv.x), 0);
                    d = __dp4a(static_cast<int>(w.y), static_cast<int>(xv.y), d);
                    d = __dp4a(static_cast<int>(w.z), static_cast<int>(xv.z), d);
                    d = __dp4a(static_cast<int>(w.w), static_cast<int>(xv.w), d);
                    acc[m] = fmaf(sc * sx[static_cast<size_t>(m) * nkb_slice + kb], static_cast<float>(d), acc[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) red[(warp * M + m) * 32 + lane] = acc[m];
    __syncthreads();
    if (warp == 0 && r < rows) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) v += red[(w * M + m) * 32 + lane];
            if (ksplit == 1) out[static_cast<size_t>(m) * rows + r] = v;
            else partial[static_cast<size_t>(s) * M * rows + static_cast<size_t>(m) * rows + r] = v;
        }
    }
}

// reduce partial + sigmoid + inject + prequant lo (per-32 блоки) для hc_up_pre. lr == 256, 256 потоков.
template <int M>
__global__ void __launch_bounds__(256) hc_reduce_apply_pre_kernel(const float* __restrict__ partial,
                                                                  float* __restrict__ lo, float* __restrict__ inject,
                                                                  int8_t* __restrict__ xq_lo,
                                                                  float* __restrict__ xsc_lo, int lr, int hc,
                                                                  int ksplit, float inv_hc) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int rows = lr + hc;
    const int total = M * rows;
    const int lane = tid & 31, warp = tid >> 5;
    if (tid < 256) {
        float s = 0.0f;
        for (int k = 0; k < ksplit; ++k)
            s += partial[static_cast<size_t>(k) * total + static_cast<size_t>(m) * rows + tid];
        const float v = s * inv_hc;
        const float lv = v / (1.0f + expf(-v));
        lo[static_cast<size_t>(m) * lr + tid] = lv;
        float am = fabsf(lv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        int q = 0;
        if (am > 0.0f) q = max(-127, min(127, __float2int_rn(lv * (127.0f / am))));
        xq_lo[static_cast<size_t>(m) * lr + tid] = static_cast<int8_t>(q);
        if (lane == 0) xsc_lo[static_cast<size_t>(m) * (lr >> 5) + warp] = am * (1.0f / 127.0f);
    }
    if (tid < hc) {
        float s = 0.0f;
        for (int k = 0; k < ksplit; ++k)
            s += partial[static_cast<size_t>(k) * total + static_cast<size_t>(m) * rows + lr + tid];
        inject[static_cast<size_t>(m) * hc + tid] = s * inv_hc;
    }
}

template <int M, int NWARPS>
__device__ __forceinline__ void hc_up_epilogue(const float* __restrict__ red, const float* __restrict__ xn,
                                               float* __restrict__ mixed, float* __restrict__ shmix, int rows, int hc,
                                               int r0, int lane, int8_t* __restrict__ xq_out,
                                               float* __restrict__ xsc_out, int16_t* __restrict__ xsum_out) {
    const int rp = r0 + lane;
    if (rp < rows) {
        const int ee = rp / hc;
        const int ss = rp - ee * hc;
        const int ne_total = rows / hc;
        const bool pre = (xq_out != nullptr);
        const int ee_local = lane / hc;
        const int ne_ee0 = (r0 / hc);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) v += red[(w * M + m) * 32 + lane];
            const float term = xn[(static_cast<size_t>(m) * hc + ss) * ne_total + ee] / (1.0f + expf(-v));
            float sum = term;
            for (int o = 1; o < hc; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (ss == 0) {
                const float val = sum / static_cast<float>(hc);
                mixed[static_cast<size_t>(m) * ne_total + ee] = val;
                if (pre && ee_local < 8) shmix[m * 8 + ee_local] = val;
            }
        }
        if (pre) {
            __syncwarp();
            if (lane < M) {
                const int m = lane;
                float vals[8];
                float am = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    vals[e] = shmix[m * 8 + e];
                    am = fmaxf(am, fabsf(vals[e]));
                }
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                uint32_t lo = 0, hi = 0;
                int sq = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int q = max(-127, min(127, __float2int_rn(vals[e] * inv)));
                    lo |= (static_cast<uint32_t>(q & 0xFF) << (8 * e));
                    sq += q;
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int q = max(-127, min(127, __float2int_rn(vals[4 + e] * inv)));
                    hi |= (static_cast<uint32_t>(q & 0xFF) << (8 * e));
                    sq += q;
                }
                const int g = ne_ee0 >> 3;
                *reinterpret_cast<uint2*>(xq_out + static_cast<size_t>(m) * ne_total + ne_ee0) = make_uint2(lo, hi);
                xsc_out[static_cast<size_t>(m) * (ne_total >> 3) + g] = am * (1.0f / 127.0f);
                if (xsum_out) xsum_out[static_cast<size_t>(m) * (ne_total >> 3) + g] = static_cast<int16_t>(sq);
            }
        }
    }
}

template <int M, int NWARPS, int KBB>
__global__ void __launch_bounds__(NWARPS * 32) hc_up_fuse_pre_kernel(
    const int8_t* __restrict__ T, const float* __restrict__ S, const int8_t* __restrict__ gxq,
    const float* __restrict__ gxsc, const float* __restrict__ xn, float* __restrict__ mixed, int rows, int rows_pad,
    int cols, int hc, int8_t* __restrict__ xq_out, float* __restrict__ xsc_out, int16_t* __restrict__ xsum_out) {
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float shmix[16 * 8];
    const int Kslice = cols;
    const int nkb = Kslice >> 5;
    const int r0 = blockIdx.x * 32;
    const int rt = blockIdx.x;
    const int rtiles = rows_pad >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    float* sx = reinterpret_cast<float*>(xq + static_cast<size_t>(M) * Kslice);
    float* red = sx + static_cast<size_t>(M) * nkb;
    {
        const int per_m = Kslice >> 4;
        const int qvec = M * per_m;
        for (int i = tid; i < qvec; i += NWARPS * 32) {
            const int m = i / per_m, off = (i - m * per_m) * 16;
            reinterpret_cast<uint4*>(xq)[i] =
                __ldg(reinterpret_cast<const uint4*>(gxq + static_cast<size_t>(m) * cols + off));
        }
        const int nsc = M * nkb;
        for (int i = tid; i < nsc; i += NWARPS * 32) sx[i] = __ldg(gxsc + i);
    }
    __syncthreads();
    const int r = r0 + lane;
    const int chunks = 32 / KBB;
    const int ntasks = nkb * chunks;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if (r < rows_pad) {
        for (int task = warp; task < ntasks; task += NWARPS) {
            const int kb = task / chunks, ch = task - kb * chunks;
            const size_t base = (static_cast<size_t>(kb) * rtiles + rt) * 1024 + static_cast<size_t>(lane) * 32 +
                                ch * KBB;
            const int off = kb * 32 + ch * KBB;
            const float sc = __ldg(S + static_cast<size_t>(kb) * rows_pad + r);
            if constexpr (KBB == 8) {
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(T + base));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(m) * Kslice + off);
                    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(xv.x), 0);
                    d = __dp4a(static_cast<int>(w.y), static_cast<int>(xv.y), d);
                    acc[m] = fmaf(sc * sx[static_cast<size_t>(m) * nkb + kb], static_cast<float>(d), acc[m]);
                }
            } else {
                const uint4 w = __ldg(reinterpret_cast<const uint4*>(T + base));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(m) * Kslice + off);
                    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(xv.x), 0);
                    d = __dp4a(static_cast<int>(w.y), static_cast<int>(xv.y), d);
                    d = __dp4a(static_cast<int>(w.z), static_cast<int>(xv.z), d);
                    d = __dp4a(static_cast<int>(w.w), static_cast<int>(xv.w), d);
                    acc[m] = fmaf(sc * sx[static_cast<size_t>(m) * nkb + kb], static_cast<float>(d), acc[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) red[(warp * M + m) * 32 + lane] = acc[m];
    __syncthreads();
    if (warp == 0) hc_up_epilogue<M, NWARPS>(red, xn, mixed, shmix, rows, hc, r0, lane, xq_out, xsc_out, xsum_out);
}

template <int M>
__global__ void __launch_bounds__(256) tgemv_f32_kernel(const float* __restrict__ T, const float* __restrict__ x,
                                                        float* __restrict__ out, float* __restrict__ partial,
                                                        int rows, int cols, int ksplit) {
    extern __shared__ __align__(16) float xs[];
    const int Kslice = cols / ksplit;
    const int r0 = blockIdx.x * 32;
    const int s = blockIdx.y;
    const int kbase = s * Kslice;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    {
        const int k4 = Kslice >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* xs4 = reinterpret_cast<float4*>(xs);
#pragma unroll
        for (int m = 0; m < M; ++m)
            for (int i = tid; i < k4; i += 256)
                xs4[static_cast<size_t>(m) * k4 + i] =
                    __ldg(x4 + (static_cast<size_t>(m) * cols + kbase) / 4 + i);
    }
    __syncthreads();
    const int r = r0 + lane;
    const int wlen = Kslice >> 3;
    const int k0 = warp * wlen;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if (r < rows) {
        int j = 0;
        for (; j + 3 < wlen; j += 4) {
            const size_t kk0 = static_cast<size_t>(kbase + k0 + j) * rows + r;
            const float w0 = __ldg(T + kk0);
            const float w1 = __ldg(T + kk0 + rows);
            const float w2 = __ldg(T + kk0 + 2 * rows);
            const float w3 = __ldg(T + kk0 + 3 * rows);
            const int xk = k0 + j;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = *reinterpret_cast<const float4*>(&xs[m * Kslice + xk]);
                acc[m] = fmaf(w0, xv.x, acc[m]);
                acc[m] = fmaf(w1, xv.y, acc[m]);
                acc[m] = fmaf(w2, xv.z, acc[m]);
                acc[m] = fmaf(w3, xv.w, acc[m]);
            }
        }
        for (; j < wlen; ++j) {
            const float wv = __ldg(T + static_cast<size_t>(kbase + k0 + j) * rows + r);
            const int xk = k0 + j;
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = fmaf(wv, xs[m * Kslice + xk], acc[m]);
        }
    }
    __shared__ float red[8][M][32];
#pragma unroll
    for (int m = 0; m < M; ++m) red[warp][m][lane] = (r < rows) ? acc[m] : 0.0f;
    __syncthreads();
    if (warp == 0 && r < rows) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += red[w][m][lane];
            if (ksplit == 1) out[static_cast<size_t>(m) * rows + r] = v;
            else partial[static_cast<size_t>(s) * M * rows + static_cast<size_t>(m) * rows + r] = v;
        }
    }
}

// Полуточный TMat (kind 2): [kp=k/2][rows] uint32 (half2 пары соседних k), x float.
template <int M>
__global__ void __launch_bounds__(256) tgemv_h2_kernel(const uint32_t* __restrict__ T, const float* __restrict__ x,
                                                       float* __restrict__ out, float* __restrict__ partial,
                                                       int rows, int cols, int ksplit) {
    extern __shared__ __align__(16) float xs[];
    const int Kslice = cols / ksplit;             // float k-values на блок
    const int Kslice_pairs = Kslice >> 1;
    const int r0 = blockIdx.x * 32;
    const int s = blockIdx.y;
    const int kbase = s * Kslice;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    {
        const int k4 = Kslice >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* xs4 = reinterpret_cast<float4*>(xs);
#pragma unroll
        for (int m = 0; m < M; ++m)
            for (int i = tid; i < k4; i += 256)
                xs4[static_cast<size_t>(m) * k4 + i] =
                    __ldg(x4 + (static_cast<size_t>(m) * cols + kbase) / 4 + i);
    }
    __syncthreads();
    const int r = r0 + lane;
    const int wlen = Kslice_pairs >> 3;
    const int kp0 = warp * wlen;
    const int kb = kbase >> 1;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if (r < rows) {
        int j = 0;
        for (; j + 1 < wlen; j += 2) {
            const uint32_t h0 = __ldg(T + static_cast<size_t>(kb + kp0 + j) * rows + r);
            const uint32_t h1 = __ldg(T + static_cast<size_t>(kb + kp0 + j + 1) * rows + r);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1));
            const int xk = (kp0 + j) * 2;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 xa = *reinterpret_cast<const float2*>(&xs[m * Kslice + xk]);
                const float2 xb = *reinterpret_cast<const float2*>(&xs[m * Kslice + xk + 2]);
                acc[m] = fmaf(w0.x, xa.x, acc[m]);
                acc[m] = fmaf(w0.y, xa.y, acc[m]);
                acc[m] = fmaf(w1.x, xb.x, acc[m]);
                acc[m] = fmaf(w1.y, xb.y, acc[m]);
            }
        }
        for (; j < wlen; ++j) {
            const uint32_t h0 = __ldg(T + static_cast<size_t>(kb + kp0 + j) * rows + r);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0));
            const int xk = (kp0 + j) * 2;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 xa = *reinterpret_cast<const float2*>(&xs[m * Kslice + xk]);
                acc[m] = fmaf(w0.x, xa.x, acc[m]);
                acc[m] = fmaf(w0.y, xa.y, acc[m]);
            }
        }
    }
    __shared__ float red[8][M][32];
#pragma unroll
    for (int m = 0; m < M; ++m) red[warp][m][lane] = (r < rows) ? acc[m] : 0.0f;
    __syncthreads();
    if (warp == 0 && r < rows) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += red[w][m][lane];
            if (ksplit == 1) out[static_cast<size_t>(m) * rows + r] = v;
            else partial[static_cast<size_t>(s) * M * rows + static_cast<size_t>(m) * rows + r] = v;
        }
    }
}

template <int M>
__global__ void __launch_bounds__(256) hc_reduce_apply_kernel(const float* __restrict__ partial, float* __restrict__ lo,
                                                              float* __restrict__ inject, int lr, int hc, int ksplit,
                                                              float inv_hc) {
    const int rows = lr + hc;
    const int total = M * rows;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float s = 0.0f;
    for (int k = 0; k < ksplit; ++k) s += partial[static_cast<size_t>(k) * total + idx];
    const int m = idx / rows, i = idx - m * rows;
    const float v = s * inv_hc;
    if (i < lr) lo[m * lr + i] = v / (1.0f + expf(-v));
    else if (inject) inject[m * hc + (i - lr)] = v;
}

template <int M, int NWARPS, int KBB>
__global__ void __launch_bounds__(NWARPS * 32) hc_up_fuse_kernel(const int8_t* __restrict__ T,
                                                                  const float* __restrict__ S,
                                                                  const float* __restrict__ x_lo,
                                                                  const float* __restrict__ xn,
                                                                  float* __restrict__ mixed, int rows, int rows_pad,
                                                                  int cols, int hc, int8_t* __restrict__ xq_out,
                                                                  float* __restrict__ xsc_out,
                                                                  int16_t* __restrict__ xsum_out) {
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float shmix[16 * 8];
    const int Kslice = cols;
    const int nkb = Kslice >> 5;
    const int r0 = blockIdx.x * 32;
    const int rt = blockIdx.x;
    const int rtiles = rows_pad >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    float* sx = reinterpret_cast<float*>(xq + static_cast<size_t>(M) * Kslice);
    float* red = sx + static_cast<size_t>(M) * nkb;
    for (int g = warp; g < M * nkb; g += NWARPS) {
        const int m = g / nkb, kb = g - m * nkb;
        const float v = __ldg(x_lo + static_cast<size_t>(m) * cols + kb * 32 + lane);
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        int q = 0;
        if (am > 0.0f) {
            q = __float2int_rn(v * (127.0f / am));
            q = max(-127, min(127, q));
        }
        xq[static_cast<size_t>(m) * Kslice + kb * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) sx[static_cast<size_t>(m) * nkb + kb] = am * (1.0f / 127.0f);
    }
    __syncthreads();
    const int r = r0 + lane;
    const int chunks = 32 / KBB;
    const int ntasks = nkb * chunks;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if (r < rows_pad) {
        for (int task = warp; task < ntasks; task += NWARPS) {
            const int kb = task / chunks, ch = task - kb * chunks;
            const size_t base = (static_cast<size_t>(kb) * rtiles + rt) * 1024 + static_cast<size_t>(lane) * 32 +
                                ch * KBB;
            const int off = kb * 32 + ch * KBB;
            const float sc = __ldg(S + static_cast<size_t>(kb) * rows_pad + r);
            if constexpr (KBB == 8) {
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(T + base));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(m) * Kslice + off);
                    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(xv.x), 0);
                    d = __dp4a(static_cast<int>(w.y), static_cast<int>(xv.y), d);
                    acc[m] = fmaf(sc * sx[static_cast<size_t>(m) * nkb + kb], static_cast<float>(d), acc[m]);
                }
            } else {
                const uint4 w = __ldg(reinterpret_cast<const uint4*>(T + base));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(m) * Kslice + off);
                    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(xv.x), 0);
                    d = __dp4a(static_cast<int>(w.y), static_cast<int>(xv.y), d);
                    d = __dp4a(static_cast<int>(w.z), static_cast<int>(xv.z), d);
                    d = __dp4a(static_cast<int>(w.w), static_cast<int>(xv.w), d);
                    acc[m] = fmaf(sc * sx[static_cast<size_t>(m) * nkb + kb], static_cast<float>(d), acc[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) red[(warp * M + m) * 32 + lane] = acc[m];
    __syncthreads();
    if (warp == 0) hc_up_epilogue<M, NWARPS>(red, xn, mixed, shmix, rows, hc, r0, lane, xq_out, xsc_out, xsum_out);
}

__global__ void shexp_down_add_kernel(const float* __restrict__ partial, const float* __restrict__ sgate,
                                      float* __restrict__ out, int total, int ksplit, int rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float s = 0.0f;
    for (int k = 0; k < ksplit; ++k) s += partial[static_cast<size_t>(k) * total + idx];
    const int m = idx / rows;
    const float gs = 1.0f / (1.0f + expf(-sgate[m]));
    out[idx] += gs * s;
}

__global__ void tgemv_reduce_kernel(const float* __restrict__ partial, float* __restrict__ out, int total, int ksplit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float s = 0.0f;
    for (int k = 0; k < ksplit; ++k) s += partial[static_cast<size_t>(k) * total + idx];
    out[idx] = s;
}

int choose_ksplit(int rows, int cols, int M) {
    const int tiles = (rows + 31) / 32;
    int maxk = cols / 32;
    if (maxk < 1) maxk = 1;
    int k = 1;
    while (k * 2 <= maxk && tiles * k < 128 && cols % ((k * 2) * 32) == 0) k *= 2;
    while (M * (cols / k) * 4 > 32768 && k * 2 <= maxk && cols % ((k * 2) * 32) == 0) k *= 2;
    return k;
}

template <int KIND, int M>
void launch(const void* T, const float* S, const float* x, float* y, float* partial, int rows, int rows_pad, int cols,
            int ksplit, cudaStream_t st) {
    const int tiles = (rows + 31) / 32;
    const int Kslice = cols / ksplit;
    dim3 grid(tiles, ksplit);
    if (KIND == 1) {
        const int nkb_slice = Kslice >> 5;
        const size_t smem = static_cast<size_t>(M) * Kslice + static_cast<size_t>(M) * nkb_slice * sizeof(float) +
                            static_cast<size_t>(TM_NW) * M * 32 * sizeof(float);
        tgemv_q8_sub_kernel<M, TM_NW, TM_KB><<<grid, TM_NW * 32, smem, st>>>(
            reinterpret_cast<const int8_t*>(T), S, x, y, partial, rows, rows_pad, cols, ksplit);
    } else if (KIND == 2) {
        const size_t smem = static_cast<size_t>(M) * Kslice * sizeof(float);
        tgemv_h2_kernel<M><<<grid, 256, smem, st>>>(reinterpret_cast<const uint32_t*>(T), x, y, partial, rows, cols,
                                                    ksplit);
    } else {
        const size_t smem = static_cast<size_t>(M) * Kslice * sizeof(float);
        tgemv_f32_kernel<M><<<grid, 256, smem, st>>>(reinterpret_cast<const float*>(T), x, y, partial, rows, cols,
                                                     ksplit);
    }
    if (ksplit > 1) {
        const int total = M * rows;
        tgemv_reduce_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, y, total, ksplit);
    }
}

}  // namespace

int tgemv(int kind, const void* data, const float* scales, const float* x, float* y, float* partial, int M, int rows,
          int cols, void* stream) {
    if (M < 1 || M > 16 || rows < 1 || cols < 1) return -1;
    if ((cols % 32) != 0) return -2;
    if (kind != 0 && kind != 1 && kind != 2) return -3;
    const int rows_pad = (rows + 31) & ~31;
    const int ksplit = choose_ksplit(rows, cols, M);
    auto st = reinterpret_cast<cudaStream_t>(stream);
#define ZT_DISPATCH(KIND)                                                                                       \
    switch (M) {                                                                                                \
        case 1: launch<KIND, 1>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 2: launch<KIND, 2>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 3: launch<KIND, 3>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 4: launch<KIND, 4>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 5: launch<KIND, 5>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 6: launch<KIND, 6>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 7: launch<KIND, 7>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 8: launch<KIND, 8>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 9: launch<KIND, 9>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;          \
        case 10: launch<KIND, 10>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;        \
        case 11: launch<KIND, 11>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;        \
        case 12: launch<KIND, 12>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;        \
        case 13: launch<KIND, 13>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;        \
        case 14: launch<KIND, 14>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;        \
        case 15: launch<KIND, 15>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;        \
        case 16: launch<KIND, 16>(data, scales, x, y, partial, rows, rows_pad, cols, ksplit, st); break;        \
        default: return -1;                                                                                     \
    }
    if (kind == 0) ZT_DISPATCH(0)
    else if (kind == 1) ZT_DISPATCH(1)
    else ZT_DISPATCH(2)
#undef ZT_DISPATCH
    return static_cast<int>(cudaGetLastError());
}

int hc_down_apply_q8(const void* data, const float* scales, const float* x, float* lo, float* inject,
                     float* partial, int M, int rows, int cols, int lr, int hc, void* stream) {
    if (M < 1 || M > 16 || (cols % 32) != 0) return -1;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int rows_pad = (rows + 31) & ~31;
    const int ksplit = choose_ksplit(rows, cols, M);
    const int Kslice = cols / ksplit;
    const int nkb_slice = Kslice >> 5;
    const size_t smem = static_cast<size_t>(M) * Kslice + static_cast<size_t>(M) * nkb_slice * sizeof(float) +
                        static_cast<size_t>(TM_NW) * M * 32 * sizeof(float);
    dim3 grid((rows + 31) / 32, ksplit);
    const int8_t* T = reinterpret_cast<const int8_t*>(data);
#define ZHA(MV)                                                                                                        \
    case MV:                                                                                                           \
        tgemv_q8_sub_kernel<MV, TM_NW, TM_KB><<<grid, TM_NW * 32, smem, st>>>(T, scales, x, nullptr, partial, rows,    \
                                                                               rows_pad, cols, ksplit);                \
        hc_reduce_apply_kernel<MV><<<(M * rows + 255) / 256, 256, 0, st>>>(partial, lo, inject, lr, hc, ksplit,        \
                                                                          1.0f / static_cast<float>(hc));              \
        break;
    switch (M) {
        ZHA(1) ZHA(2) ZHA(3) ZHA(4) ZHA(5) ZHA(6) ZHA(7) ZHA(8) ZHA(9) ZHA(10) ZHA(11) ZHA(12) ZHA(13) ZHA(14) ZHA(15) ZHA(16)
        default: return -1;
    }
#undef ZHA
    return static_cast<int>(cudaGetLastError());
}

int hc_up_fuse_q8(const void* data, const float* scales, const float* x_lo, const float* xn, float* mixed, int M,
                  int rows, int cols, int hc, void* stream, void* xq_out, void* xsc_out, void* xsum_out) {
    if (M < 1 || M > 16 || hc < 1 || (hc & (hc - 1)) != 0 || hc > 32 || (32 % hc) != 0) return -1;
    if (xq_out && (!xsc_out || (rows % (32 * hc)) != 0 || ((rows / hc) & 7) != 0)) return -2;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int rows_pad = (rows + 31) & ~31;
    const int nkb = cols >> 5;
    const size_t smem = static_cast<size_t>(M) * cols + static_cast<size_t>(M) * nkb * sizeof(float) +
                        static_cast<size_t>(TM_NW) * M * 32 * sizeof(float);
    const int8_t* T = reinterpret_cast<const int8_t*>(data);
    dim3 grid(rows_pad / 32);
#define ZHF(MV)                                                                                                  \
    case MV:                                                                                                     \
        hc_up_fuse_kernel<MV, TM_NW, TM_KB><<<grid, TM_NW * 32, smem, st>>>(                                     \
            T, scales, x_lo, xn, mixed, rows, rows_pad, cols, hc,                                                \
            reinterpret_cast<int8_t*>(xq_out), reinterpret_cast<float*>(xsc_out),                                 \
            reinterpret_cast<int16_t*>(xsum_out));                                                               \
        break;
    switch (M) {
        ZHF(1) ZHF(2) ZHF(3) ZHF(4) ZHF(5) ZHF(6) ZHF(7) ZHF(8) ZHF(9) ZHF(10) ZHF(11) ZHF(12) ZHF(13) ZHF(14) ZHF(15) ZHF(16)
        default: return -1;
    }
#undef ZHF
    return static_cast<int>(cudaGetLastError());
}

int hc_down_apply_q8_pre(const void* data, const float* scales, const void* xq, const float* xsc, float* lo,
                         float* inject, float* partial, void* xq_lo, void* xsc_lo, int M, int rows, int cols, int lr,
                         int hc, void* stream) {
    if (M < 1 || M > 16 || lr != 256 || (cols % 32) != 0) return -1;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int rows_pad = (rows + 31) & ~31;
    const int ksplit = choose_ksplit(rows, cols, M);
    const int Kslice = cols / ksplit;
    const int nkb_slice = Kslice >> 5;
    const size_t smem = static_cast<size_t>(M) * Kslice + static_cast<size_t>(M) * nkb_slice * sizeof(float) +
                        static_cast<size_t>(TM_NW) * M * 32 * sizeof(float);
    dim3 grid((rows + 31) / 32, ksplit);
    const int8_t* T = reinterpret_cast<const int8_t*>(data);
    const int8_t* XQ = reinterpret_cast<const int8_t*>(xq);
    int8_t* XQL = reinterpret_cast<int8_t*>(xq_lo);
    float* XSL = reinterpret_cast<float*>(xsc_lo);
#define ZHAP(MV)                                                                                                        \
    case MV:                                                                                                           \
        tgemv_q8_sub_pre_kernel<MV, TM_NW, TM_KB><<<grid, TM_NW * 32, smem, st>>>(                                    \
            T, scales, XQ, xsc, nullptr, partial, rows, rows_pad, cols, ksplit);                                      \
        hc_reduce_apply_pre_kernel<MV><<<M, 256, 0, st>>>(partial, lo, inject, XQL, XSL, lr, hc, ksplit,              \
                                                          1.0f / static_cast<float>(hc));                             \
        break;
    switch (M) {
        ZHAP(1) ZHAP(2) ZHAP(3) ZHAP(4) ZHAP(5) ZHAP(6) ZHAP(7) ZHAP(8) ZHAP(9) ZHAP(10) ZHAP(11) ZHAP(12) ZHAP(13) ZHAP(14) ZHAP(15) ZHAP(16)
        default: return -1;
    }
#undef ZHAP
    return static_cast<int>(cudaGetLastError());
}

int hc_up_fuse_q8_pre(const void* data, const float* scales, const void* xq_lo, const float* xsc_lo, const float* xn,
                      float* mixed, int M, int rows, int cols, int hc, void* stream, void* xq_out, void* xsc_out,
                      void* xsum_out) {
    if (M < 1 || M > 16 || hc < 1 || (hc & (hc - 1)) != 0 || hc > 32 || (32 % hc) != 0) return -1;
    if (xq_out && (!xsc_out || (rows % (32 * hc)) != 0 || ((rows / hc) & 7) != 0)) return -2;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int rows_pad = (rows + 31) & ~31;
    const int nkb = cols >> 5;
    const size_t smem = static_cast<size_t>(M) * cols + static_cast<size_t>(M) * nkb * sizeof(float) +
                        static_cast<size_t>(TM_NW) * M * 32 * sizeof(float);
    const int8_t* T = reinterpret_cast<const int8_t*>(data);
    const int8_t* XQ = reinterpret_cast<const int8_t*>(xq_lo);
    dim3 grid(rows_pad / 32);
#define ZHFP(MV)                                                                                                     \
    case MV:                                                                                                         \
        hc_up_fuse_pre_kernel<MV, TM_NW, TM_KB><<<grid, TM_NW * 32, smem, st>>>(                                     \
            T, scales, XQ, xsc_lo, xn, mixed, rows, rows_pad, cols, hc,                                              \
            reinterpret_cast<int8_t*>(xq_out), reinterpret_cast<float*>(xsc_out),                                     \
            reinterpret_cast<int16_t*>(xsum_out));                                                                   \
        break;
    switch (M) {
        ZHFP(1) ZHFP(2) ZHFP(3) ZHFP(4) ZHFP(5) ZHFP(6) ZHFP(7) ZHFP(8) ZHFP(9) ZHFP(10) ZHFP(11) ZHFP(12) ZHFP(13) ZHFP(14) ZHFP(15) ZHFP(16)
        default: return -1;
    }
#undef ZHFP
    return static_cast<int>(cudaGetLastError());
}

int tgemv_q8_pre(const void* data, const float* scales, const void* xq, const float* xsc, float* y, float* partial,
                 int M, int rows, int cols, void* stream) {
    if (M < 1 || M > 16 || rows < 1 || cols < 1 || (cols % 32) != 0) return -1;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int rows_pad = (rows + 31) & ~31;
    const int ksplit = choose_ksplit(rows, cols, M);
    const int Kslice = cols / ksplit;
    const int nkb_slice = Kslice >> 5;
    const size_t smem = static_cast<size_t>(M) * Kslice + static_cast<size_t>(M) * nkb_slice * sizeof(float) +
                        static_cast<size_t>(TM_NW) * M * 32 * sizeof(float);
    dim3 grid((rows + 31) / 32, ksplit);
    const int8_t* T = reinterpret_cast<const int8_t*>(data);
    const int8_t* XQ = reinterpret_cast<const int8_t*>(xq);
#define ZTP(MV)                                                                                                       \
    case MV:                                                                                                          \
        tgemv_q8_sub_pre_kernel<MV, TM_NW, TM_KB><<<grid, TM_NW * 32, smem, st>>>(                                   \
            T, scales, XQ, xsc, y, partial, rows, rows_pad, cols, ksplit);                                            \
        break;
    switch (M) {
        ZTP(1) ZTP(2) ZTP(3) ZTP(4) ZTP(5) ZTP(6) ZTP(7) ZTP(8) ZTP(9) ZTP(10) ZTP(11) ZTP(12) ZTP(13) ZTP(14) ZTP(15) ZTP(16)
        default: return -1;
    }
#undef ZTP
    if (ksplit > 1) {
        const int total = M * rows;
        tgemv_reduce_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, y, total, ksplit);
    }
    return static_cast<int>(cudaGetLastError());
}

int shexp_down_add_q8(const void* data, const float* scales, const float* x, const float* sgate, float* out,
                      float* partial, int M, int rows, int cols, void* stream) {
    if (M < 1 || M > 16 || (cols % 32) != 0) return -1;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int rows_pad = (rows + 31) & ~31;
    const int ksplit = choose_ksplit(rows, cols, M);
    const int Kslice = cols / ksplit;
    const int nkb_slice = Kslice >> 5;
    const size_t smem = static_cast<size_t>(M) * Kslice + static_cast<size_t>(M) * nkb_slice * sizeof(float) +
                        static_cast<size_t>(TM_NW) * M * 32 * sizeof(float);
    dim3 grid((rows + 31) / 32, ksplit);
    const int8_t* T = reinterpret_cast<const int8_t*>(data);
#define ZSD(MV)                                                                                                        \
    case MV:                                                                                                           \
        tgemv_q8_sub_kernel<MV, TM_NW, TM_KB><<<grid, TM_NW * 32, smem, st>>>(T, scales, x, nullptr, partial, rows,    \
                                                                               rows_pad, cols, ksplit);                \
        shexp_down_add_kernel<<<(M * rows + 255) / 256, 256, 0, st>>>(partial, sgate, out, M * rows, ksplit, rows);     \
        break;
    switch (M) {
        ZSD(1) ZSD(2) ZSD(3) ZSD(4) ZSD(5) ZSD(6) ZSD(7) ZSD(8) ZSD(9) ZSD(10) ZSD(11) ZSD(12) ZSD(13) ZSD(14) ZSD(15) ZSD(16)
        default: return -1;
    }
#undef ZSD
    return static_cast<int>(cudaGetLastError());
}

void tmat_warmup() {
    void* td = nullptr;
    float* ts = nullptr;
    float *tx = nullptr, *ty = nullptr, *tp = nullptr;
    cudaMalloc(&td, 4 << 20);
    cudaMemset(td, 0, 4 << 20);
    cudaMalloc(&ts, 1 << 20);
    cudaMemset(ts, 0, 1 << 20);
    cudaMalloc(&tx, 16 * 8192 * sizeof(float));
    cudaMemset(tx, 0, 16 * 8192 * sizeof(float));
    cudaMalloc(&ty, 16 * 8192 * sizeof(float));
    cudaMalloc(&tp, 64 * 16 * 1024 * sizeof(float));
    float* txn = nullptr;
    cudaMalloc(&txn, 16 * 4 * 256 * sizeof(float));
    cudaMemset(txn, 0, 16 * 4 * 256 * sizeof(float));
    float* tlo = nullptr;
    cudaMalloc(&tlo, 16 * 256 * sizeof(float));
    cudaMemset(tlo, 0, 16 * 256 * sizeof(float));
    float* tinj = nullptr;
    cudaMalloc(&tinj, 16 * 4 * sizeof(float));
    for (int m = 1; m <= 16; ++m) {
        tgemv(0, td, nullptr, tx, ty, tp, m, 32, 2048, nullptr);
        tgemv(0, td, nullptr, tx, ty, tp, m, 64, 256, nullptr);
        tgemv(1, td, ts, tx, ty, tp, m, 256, 2048, nullptr);
        tgemv(1, td, ts, tx, ty, tp, m, 8192, 256, nullptr);
        tgemv(2, td, nullptr, tx, ty, tp, m, 64, 2048, nullptr);
        tgemv(2, td, nullptr, tx, ty, tp, m, 512, 2048, nullptr);
        hc_down_apply_q8(td, ts, tx, tlo, tinj, tp, m, 260, 256, 256, 4, nullptr);
        hc_up_fuse_q8(td, ts, tlo, txn, ty, m, 1024, 256, 4, nullptr);
        shexp_down_add_q8(td, ts, tx, tlo, ty, tp, m, 2048, 512, nullptr);
    }
    cudaFree(txn); cudaFree(tlo); cudaFree(tinj);
    cudaDeviceSynchronize();
    cudaFree(td); cudaFree(ts); cudaFree(tx); cudaFree(ty); cudaFree(tp);
}

}  // namespace zeus::cuda
