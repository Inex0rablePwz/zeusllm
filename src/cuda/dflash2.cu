// ZeusLLM — DFlash2 block drafter (Qwen4-35B-A3B, DF2P v1 pack).
#include "zeus/cuda/dflash2.hpp"
#include "zeus/cuda/tmat.hpp"
#include "zeus/cuda/gemm_q.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <stdexcept>
#include <vector>

namespace zeus::cuda {
namespace {

constexpr int DF2_HD = 128;
constexpr int DF2_RING = 2064;
constexpr int DF2_CHUNK = 8;

__constant__ float c_df2_freq[64];

__device__ __forceinline__ float bf16_to_f32(uint16_t h) { return __uint_as_float(static_cast<uint32_t>(h) << 16); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void df2_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                   float* __restrict__ out, int rows, int N, float eps) {
    __shared__ float sh[8];
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* xr = x + static_cast<size_t>(r) * N;
    float* yr = out + static_cast<size_t>(r) * N;
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += sh[w];
    const float sc = rsqrtf(tot / static_cast<float>(N) + eps);
    for (int i = tid; i < N; i += 256) yr[i] = xr[i] * sc * gamma[i];
}

__global__ void df2_conv_pre_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                    const float* __restrict__ base, float* __restrict__ out, int rows, int H, int group,
                                    int kernel, int n_sides, int side) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * H) return;
    const int b = idx / H, c = idx - b * H;
    const int G = H / group;
    const int dyn_stride = n_sides * kernel * G;
    float acc = 0.0f;
    for (int o = 0; o < kernel; ++o) {
        if (b - o < 0) continue;
        const float k = base[(side * kernel + o) * H + c] +
                        dyn[b * dyn_stride + side * kernel * G + o * G + (c / group)];
        acc = fmaf(k, x[(b - o) * H + c], acc);
    }
    out[idx] = acc;
}

__global__ void df2_conv_finish_add_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                           const float* __restrict__ base, float* __restrict__ h, int rows, int H,
                                           int group, int kernel, int n_sides, int side) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * H) return;
    const int b = idx / H, c = idx - b * H;
    const int G = H / group;
    const int dyn_stride = n_sides * kernel * G;
    float acc = 0.0f;
    for (int o = 0; o < kernel; ++o) {
        if (b - o < 0) continue;
        const float k = base[(side * kernel + o) * H + c] +
                        dyn[b * dyn_stride + side * kernel * G + o * G + (c / group)];
        acc = fmaf(k, x[(b - o) * H + c], acc);
    }
    h[idx] += acc;
}

__global__ void df2_quant32_kernel(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xsc,
                                   int M, int cols) {
    const int kb = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int row = blockIdx.y, lane = threadIdx.x & 31;
    if (kb * 32 >= cols) return;
    const float v = x[static_cast<size_t>(row) * cols + kb * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    int q = 0;
    if (am > 0.0f) q = max(-127, min(127, __float2int_rn(v * (127.0f / am))));
    xq[static_cast<size_t>(row) * cols + kb * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) xsc[static_cast<size_t>(row) * (cols >> 5) + kb] = am * (1.0f / 127.0f);
}

__global__ void df2_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                  float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
}

// norm + rope for q (NH heads) and k (NKV heads) of the 8-row block.
__global__ void df2_norm_rope_qk_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                        const float* __restrict__ gq, const float* __restrict__ gk,
                                        float* __restrict__ qn, float* __restrict__ kb,
                                        const int32_t* __restrict__ pos_dev, int NH, int NKV, float eps) {
    __shared__ float red[4];
    __shared__ float y[DF2_HD];
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const int anchor_pos = pos_dev[0];
    const bool isq = hh < NH;
    const int h = isq ? hh : hh - NH;
    const float* in = isq ? q + (static_cast<size_t>(r) * NH + h) * DF2_HD
                          : k + (static_cast<size_t>(r) * NKV + h) * DF2_HD;
    const float* gamma = isq ? gq : gk;
    float* out = isq ? qn + (static_cast<size_t>(r) * NH + h) * DF2_HD
                     : kb + (static_cast<size_t>(r) * NKV + h) * DF2_HD;
    const float x = in[d];
    float ss = warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / static_cast<float>(DF2_HD) + eps) * gamma[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    float sn, c;
    __sincosf(static_cast<float>(anchor_pos + r) * c_df2_freq[i], &sn, &c);
    out[d] = (d < 64) ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

// context KV ring write: k norm + rope, v copy.
__global__ void df2_kv_ring_kernel(const float* __restrict__ kin, const float* __restrict__ vin,
                                   const float* __restrict__ gk, float* __restrict__ kring,
                                   float* __restrict__ vring, const int32_t* __restrict__ pos_dev, int NKV, int RING,
                                   float eps) {
    __shared__ float red[4];
    __shared__ float y[DF2_HD];
    const int pos0 = pos_dev[0];
    const int r = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    const float* in = kin + (static_cast<size_t>(r) * NKV + kvh) * DF2_HD;
    const float x = in[d];
    float ss = warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / static_cast<float>(DF2_HD) + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    float sn, c;
    __sincosf(static_cast<float>(pos0 + r) * c_df2_freq[i], &sn, &c);
    const int slot = (pos0 + r) % RING;
    const size_t at = (static_cast<size_t>(kvh) * RING + slot) * DF2_HD + d;
    kring[at] = (d < 64) ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    vring[at] = vin[(static_cast<size_t>(r) * NKV + kvh) * DF2_HD + d];
}

// split attention v2: one 1024-thread block per (kv_head, 64-key chunk) handles ALL 64 queries
// (8 rows x 8 q-heads per kv head), reads K/V once per chunk (no 8x row duplication).
constexpr int DF2_ATTN_CHUNK = 64;
constexpr int DF2_ATTN_CHUNKS = 33;  // ceil((2047 + 8) / 64)

__global__ void __launch_bounds__(1024) df2_attn_part_kernel(
    const float* __restrict__ qn, const float* __restrict__ kblk, const float* __restrict__ vblk,
    const float* __restrict__ kring, const float* __restrict__ vring, float* __restrict__ part, int NH, int NKV,
    int window, int RING, const int32_t* __restrict__ pos_dev) {
    __shared__ float sK[8][DF2_HD];
    __shared__ float sV[8][DF2_HD];
    const int kvh = blockIdx.x, ch = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int anchor_pos = pos_dev[0];
    const int lo = (anchor_pos - (window - 1) > 0) ? (anchor_pos - (window - 1)) : 0;
    const int nctx = anchor_pos - lo;
    const int nkeys = nctx + 8;
    const int row = warp >> 2;
    const int qh0 = (warp & 3) * 2;
    const int nqpk = NH / NKV;
    const int q_local0 = row * nqpk + qh0;
    float qv[2][4];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int qhead = kvh * nqpk + qh0 + b;
        const float* qp = qn + (static_cast<size_t>(row) * NH + qhead) * DF2_HD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) qv[b][i] = qp[i];
    }
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const float scale = 0.08838834764831845f;
    const int k0 = ch * DF2_ATTN_CHUNK;
    const int k1 = (k0 + DF2_ATTN_CHUNK < nkeys) ? (k0 + DF2_ATTN_CHUNK) : nkeys;
    for (int kb = k0; kb < k1; kb += 8) {
        const int nt = (kb + 8 <= k1) ? 8 : (k1 - kb);
        // 1024 threads load nt keys x 128 dims x 2 (K,V)
        for (int i = tid; i < nt * DF2_HD * 2; i += blockDim.x) {
            const int side = i / (nt * DF2_HD);
            const int rem = i - side * nt * DF2_HD;
            const int t = rem / DF2_HD, d = rem - t * DF2_HD;
            const int ki = kb + t;
            const float* src;
            if (ki < nctx) {
                const int p = lo + ki;
                const int slot = p % RING;
                src = (side == 0 ? kring : vring) + (static_cast<size_t>(kvh) * RING + slot) * DF2_HD;
            } else {
                const int rr = ki - nctx;
                src = (side == 0 ? kblk : vblk) + (static_cast<size_t>(rr) * NKV + kvh) * DF2_HD;
            }
            if (side == 0) sK[t][d] = __ldg(src + d);
            else sV[t][d] = __ldg(src + d);
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            const int ki = kb + t;
            bool valid;
            if (ki < nctx) {
                valid = (lo + ki) > (anchor_pos + row - window);
            } else {
                valid = (ki - nctx) <= row;
            }
            if (!valid) continue;
            float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float kv = sK[t][lane * 4 + i];
                dot0 = fmaf(qv[0][i], kv, dot0);
                dot1 = fmaf(qv[1][i], kv, dot1);
            }
            dot0 = warp_sum(dot0);
            dot1 = warp_sum(dot1);
            const float sc0 = dot0 * scale, sc1 = dot1 * scale;
            const float om0 = m[0], om1 = m[1];
            if (sc0 > m[0]) m[0] = sc0;
            if (sc1 > m[1]) m[1] = sc1;
            const float a0 = (om0 == -INFINITY) ? 0.0f : __expf(om0 - m[0]);
            const float a1 = (om1 == -INFINITY) ? 0.0f : __expf(om1 - m[1]);
            const float w0 = __expf(sc0 - m[0]);
            const float w1 = __expf(sc1 - m[1]);
            l[0] = l[0] * a0 + w0;
            l[1] = l[1] * a1 + w1;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float vv = sV[t][lane * 4 + i];
                o[0][i] = fmaf(w0, vv, o[0][i] * a0);
                o[1][i] = fmaf(w1, vv, o[1][i] * a1);
            }
        }
        __syncthreads();
    }
    for (int b = 0; b < 2; ++b) {
        const int q_local = q_local0 + b;
        const size_t base = ((static_cast<size_t>(kvh) * 64 + q_local) * DF2_ATTN_CHUNKS + ch) * 130;
        if (lane == 0) {
            part[base + 0] = m[b];
            part[base + 1] = l[b];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) part[base + 2 + lane * 4 + i] = o[b][i];
    }
}

__global__ void df2_attn_merge_kernel(const float* __restrict__ part, float* __restrict__ out, int NH, int NKV) {
    const int kvh = blockIdx.y, q_local = blockIdx.x, d = threadIdx.x;
    const int nqpk = NH / NKV;
    const int row = q_local / nqpk, qh = q_local - row * nqpk;
    const int qhead = kvh * nqpk + qh;
    float mg = -INFINITY, lg = 0.0f, og = 0.0f;
    for (int c = 0; c < DF2_ATTN_CHUNKS; ++c) {
        const size_t base = ((static_cast<size_t>(kvh) * 64 + q_local) * DF2_ATTN_CHUNKS + c) * 130;
        const float mc = part[base + 0];
        const float lc = part[base + 1];
        if (lc <= 0.0f) continue;
        const float mn = (mc > mg) ? mc : mg;
        const float alpha = (mg == -INFINITY) ? 0.0f : __expf(mg - mn);
        const float beta = __expf(mc - mn);
        lg = lg * alpha + lc * beta;
        og = og * alpha + part[base + 2 + d] * beta;
        mg = mn;
    }
    const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    out[(static_cast<size_t>(row) * NH + qhead) * DF2_HD + d] = og * inv;
}

// top-16 logits: stage 1 = 32 blocks per row -> partial top16; stage 2 = merge 512 candidates.
constexpr int DF2_TOP_BLOCKS = 32;

__global__ void df2_topk_part_kernel(const float* __restrict__ logits, int n, float* __restrict__ pval,
                                     int32_t* __restrict__ ptok) {
    __shared__ float sv[256][16];
    __shared__ int32_t si[256][16];
    const int row = blockIdx.x, blk = blockIdx.y, t = threadIdx.x;
    const int chunk = (n + DF2_TOP_BLOCKS - 1) / DF2_TOP_BLOCKS;
    const int c0 = blk * chunk;
    const int c1 = (c0 + chunk < n) ? (c0 + chunk) : n;
    const float* lg = logits + static_cast<size_t>(row) * n;
    float lv[16];
    int32_t li[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        lv[k] = -INFINITY;
        li[k] = 0x7fffffff;
    }
    for (int idx = c0 + t; idx < c1; idx += 256) {
        float v = lg[idx];
        int32_t id = idx;
        if (!(v > lv[15] || (v == lv[15] && id < li[15]))) continue;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (v > lv[j] || (v == lv[j] && id < li[j])) {
                const float tv = lv[j];
                const int32_t ti = li[j];
                lv[j] = v;
                li[j] = id;
                v = tv;
                id = ti;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        sv[t][k] = lv[k];
        si[t][k] = li[k];
    }
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (t < stride) {
            float mv[16];
            int32_t mi[16];
            int a = 0, b = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (b >= 16) { mv[k] = sv[t][a]; mi[k] = si[t][a]; ++a; continue; }
                if (a >= 16) { mv[k] = sv[t + stride][b]; mi[k] = si[t + stride][b]; ++b; continue; }
                const float va = sv[t][a];
                const float vb = sv[t + stride][b];
                const bool takea = (va > vb) || (va == vb && si[t][a] < si[t + stride][b]);
                if (takea) { mv[k] = va; mi[k] = si[t][a]; ++a; }
                else { mv[k] = vb; mi[k] = si[t + stride][b]; ++b; }
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) { sv[t][k] = mv[k]; si[t][k] = mi[k]; }
        }
        __syncthreads();
    }
    if (t == 0) {
        const size_t o = (static_cast<size_t>(row) * DF2_TOP_BLOCKS + blk) * 16;
        for (int k = 0; k < 16; ++k) {
            pval[o + k] = sv[0][k];
            ptok[o + k] = si[0][k];
        }
    }
}

__global__ void df2_topk_merge_kernel(const float* __restrict__ pval, const int32_t* __restrict__ ptok,
                                      float* __restrict__ out_val, int32_t* __restrict__ out_tok) {
    __shared__ float sv[DF2_TOP_BLOCKS * 16];
    __shared__ int32_t si[DF2_TOP_BLOCKS * 16];
    __shared__ float wv[8];
    __shared__ int32_t wi[8], wp[8];
    const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int NC = DF2_TOP_BLOCKS * 16;
    for (int i = t; i < NC; i += 256) {
        const size_t o = static_cast<size_t>(row) * NC + i;
        sv[i] = pval[o];
        si[i] = ptok[o];
    }
    __syncthreads();
    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        int bp = -1;
        for (int i = t; i < NC; i += 256) {
            if (si[i] != 0x7fffffff && (sv[i] > bv || (sv[i] == bv && si[i] < bi))) {
                bv = sv[i];
                bi = si[i];
                bp = i;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int op = __shfl_xor_sync(0xffffffffu, bp, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if (lane == 0) {
            wv[warp] = bv;
            wi[warp] = bi;
            wp[warp] = bp;
        }
        __syncthreads();
        if (t == 0) {
            float v = wv[0];
            int32_t id = wi[0];
            int p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > v || (wv[w] == v && wi[w] < id)) {
                    v = wv[w];
                    id = wi[w];
                    p = wp[w];
                }
            }
            out_val[row * 16 + k] = v;
            out_tok[row * 16 + k] = id;
            if (p >= 0) si[p] = 0x7fffffff;
        }
        __syncthreads();
    }
}

// selector walk: 7 rows sequentially, block 256 threads (rank=256, top_k=16).
__global__ void df2_selector_kernel(const float* __restrict__ hp, const float* __restrict__ topval,
                                    const int32_t* __restrict__ toptok, const uint16_t* __restrict__ pred_cb,
                                    const uint16_t* __restrict__ succ_cb, int rank, int rows,
                                    const int32_t* __restrict__ anchor_dev, int32_t* __restrict__ out_tok,
                                    float* __restrict__ out_prob, int use_sel) {
    __shared__ float vp[256];
    __shared__ float sc[16];
    __shared__ int prev;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor_dev;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        const int pr = prev;
        vp[tid] = bf16_to_f32(pred_cb[static_cast<size_t>(pr) * rank + tid]) * hp[static_cast<size_t>(i) * rank + tid];
        __syncthreads();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = warp * 2 + jj;
            const int t = toptok[i * 16 + j];
            const uint16_t* row = succ_cb + static_cast<size_t>(t) * rank;
            float acc = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(bf16_to_f32(row[lane * 8 + e]), vp[lane * 8 + e], acc);
            acc = warp_sum(acc);
            if (lane == 0) sc[j] = topval[i * 16 + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            if (use_sel) {
                for (int j = 1; j < 16; ++j) {
                    if (sc[j] > bv) {
                        bv = sc[j];
                        bj = j;
                    }
                }
            }
            float z = 0.0f;
            for (int j = 0; j < 16; ++j) z += __expf(sc[j] - bv);
            const int tok = toptok[i * 16 + bj];
            out_tok[i] = tok;
            out_prob[i] = 1.0f / z;
            prev = tok;
        }
        __syncthreads();
    }
}

__global__ void df2_gather_ring_kernel(const float* __restrict__ ring, float* __restrict__ dst, int ring_slots,
                                       int row_floats, int pos0, int rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * row_floats;
    if (idx >= total) return;
    const int r = idx / row_floats, c = idx - r * row_floats;
    const int slot = (pos0 + r) % ring_slots;
    dst[idx] = ring[static_cast<size_t>(slot) * row_floats + c];
}

static float host_half_to_float(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, 2);
    return __half2float(hh);
}

struct TensorInfo {
    std::string name, dtype;
    long long rows = 0, cols = 0, off = 0, bytes = 0;
};

struct Layer {
    TMat q, k, v, o, gate, up, down, aconv, mconv;
    float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *abase = nullptr, *mbase = nullptr;
    float *kring = nullptr, *vring = nullptr;
};

}  // namespace

struct DFlash2Drafter::Impl {
    int max_ctx = 8192;
    int hidden = 2048, layers = 5, heads = 16, kv_heads = 2, head_dim = 128, inter = 6144;
    int window = 2048, group = 16, ksize = 2, block_size = 8, rank = 256, top_k = 16;
    int mask_token = 248077, vocab = 248320;
    float theta = 1e7f, eps = 1e-6f;
    std::vector<int> taps = {19, 23, 27, 31, 35};
    size_t vram = 0;
    std::vector<void*> allocs;
    std::vector<TensorInfo> tensors;
    std::map<std::string, const TensorInfo*> by_name;

    TMat fc, sel_hidden;
    float *hidden_norm = nullptr, *norm = nullptr;
    Layer L[8];
    uint16_t *pred_cb = nullptr, *succ_cb = nullptr;
    float* partial = nullptr;
    // scratch
    float *h_dev = nullptr, *xn_dev = nullptr, *xc_dev = nullptr, *dyn_dev = nullptr, *q_dev = nullptr;
    float *k_dev = nullptr, *v_dev = nullptr, *qn_dev = nullptr, *kblk_dev = nullptr, *attn_dev = nullptr;
    float *o_dev = nullptr, *gate_dev = nullptr, *up_dev = nullptr, *swi_dev = nullptr, *mlp_dev = nullptr;
    float *fn_dev = nullptr, *hp_dev = nullptr, *logits_dev = nullptr, *topval_dev = nullptr;
    float* top_pval = nullptr;
    float* attn_part = nullptr;
    int8_t* xq_dev = nullptr;
    float* xsc_dev = nullptr;
    int32_t* toptok_dev = nullptr;
    int32_t* top_ptok = nullptr;
    int32_t* out_tok_dev = nullptr;
    float* out_prob_dev = nullptr;
    float* embed_dev = nullptr;
    // context staging
    float *ctx_taps = nullptr, *fcy_dev = nullptr, *hctx_dev = nullptr, *kctx_dev = nullptr, *vctx_dev = nullptr;
    cudaEvent_t pev[8] = {};
    bool prof = false;
    int prof_n = 0;
    int32_t* meta_dev = nullptr;
    cudaGraphExec_t draft_exec[8] = {};
    cudaGraphExec_t ctx_exec[9] = {};

    template <typename T>
    T* dalloc(size_t n) {
        T* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return nullptr;
        allocs.push_back(p);
        vram += n * sizeof(T);
        return p;
    }

    const TensorInfo& find(const char* name) {
        auto it = by_name.find(name);
        if (it == by_name.end()) throw std::runtime_error(std::string("dflash2: tensor missing: ") + name);
        return *it->second;
    }

    bool load_tmat_q4(FILE* f, long data_off, const TensorInfo& t, TMat& tm) {
        const int rows = static_cast<int>(t.rows), cols = static_cast<int>(t.cols);
        if (cols % 32 != 0) return false;
        std::vector<uint8_t> raw(static_cast<size_t>(t.bytes));
        if (fseeko(f, data_off + static_cast<off_t>(t.off), SEEK_SET) != 0 ||
            std::fread(raw.data(), 1, raw.size(), f) != raw.size())
            return false;
        const int nkb = cols / 32;
        const int rows_pad = (rows + 31) & ~31;
        const int rtiles = rows_pad / 32;
        std::vector<int8_t> T(static_cast<size_t>(cols) * rows_pad, 0);
        std::vector<float> S(static_cast<size_t>(nkb) * rows_pad, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = raw.data() + static_cast<size_t>(r) * nkb * 18;
            const size_t tile_base = static_cast<size_t>(r >> 5) * 1024 + static_cast<size_t>(r & 31) * 32;
            for (int b = 0; b < nkb; ++b) {
                const uint8_t* blk = row + b * 18;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                S[static_cast<size_t>(b) * rows_pad + r] = host_half_to_float(dh);
                int8_t* dst = T.data() + static_cast<size_t>(b) * rtiles * 1024 + tile_base;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t q = blk[2 + i];
                    dst[i] = static_cast<int8_t>(static_cast<int>(q & 15) - 8);
                    dst[i + 16] = static_cast<int8_t>(static_cast<int>(q >> 4) - 8);
                }
            }
        }
        void* dT = nullptr;
        void* dS = nullptr;
        if (cudaMalloc(&dT, T.size()) != cudaSuccess) return false;
        allocs.push_back(dT);
        vram += T.size();
        if (cudaMalloc(&dS, S.size() * sizeof(float)) != cudaSuccess) return false;
        allocs.push_back(dS);
        vram += S.size() * sizeof(float);
        if (cudaMemcpy(dT, T.data(), T.size(), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        if (cudaMemcpy(dS, S.data(), S.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        tm.kind = 1;
        tm.rows = rows;
        tm.rows_pad = rows_pad;
        tm.cols = cols;
        tm.data = dT;
        tm.scales = reinterpret_cast<float*>(dS);
        tm.bytes = T.size() + S.size() * sizeof(float);
        return true;
    }

    bool load_f32(FILE* f, long data_off, const TensorInfo& t, float** out) {
        std::vector<float> tmp(static_cast<size_t>(t.bytes / 4));
        if (fseeko(f, data_off + static_cast<off_t>(t.off), SEEK_SET) != 0 ||
            std::fread(tmp.data(), 1, static_cast<size_t>(t.bytes), f) != static_cast<size_t>(t.bytes))
            return false;
        float* d = dalloc<float>(tmp.size());
        if (!d) return false;
        if (cudaMemcpy(d, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        *out = d;
        return true;
    }

    bool load_bf16(FILE* f, long data_off, const TensorInfo& t, uint16_t** out) {
        std::vector<uint8_t> raw(static_cast<size_t>(t.bytes));
        if (fseeko(f, data_off + static_cast<off_t>(t.off), SEEK_SET) != 0 ||
            std::fread(raw.data(), 1, raw.size(), f) != raw.size())
            return false;
        uint16_t* d = dalloc<uint16_t>(raw.size() / 2);
        if (!d) return false;
        if (cudaMemcpy(d, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        *out = d;
        return true;
    }

    void q32(const float* x, int M, int cols, cudaStream_t st) {
        const int grid_x = ((cols / 32) + 7) / 8;
        df2_quant32_kernel<<<dim3(grid_x, M), 256, 0, st>>>(x, xq_dev, xsc_dev, M, cols);
    }

    bool run_context_chunk(const float* taps_dev, int n, int pos0, cudaStream_t st, std::string* err) {
        auto check_rc = [&](int rc, const char* what) {
            if (rc != 0) {
                if (err) *err = std::string("dflash2: ") + what + " rc=" + std::to_string(rc);
                return false;
            }
            return true;
        };
        const int tap_floats = static_cast<int>(taps.size()) * hidden;
        q32(taps_dev, n, tap_floats, st);
        if (!check_rc(tgemv_q8_pre(fc.data, fc.scales, xq_dev, xsc_dev, fcy_dev, partial, n, hidden, tap_floats, st),
                      "fc"))
            return false;
        df2_rmsnorm_kernel<<<n, 256, 0, st>>>(fcy_dev, hidden_norm, hctx_dev, n, hidden, eps);
        q32(hctx_dev, n, hidden, st);
        for (int l = 0; l < layers; ++l) {
            if (!check_rc(tgemv_q8_pre(L[l].k.data, L[l].k.scales, xq_dev, xsc_dev, kctx_dev, partial, n,
                                       kv_heads * head_dim, hidden, st), "k_proj"))
                return false;
            if (!check_rc(tgemv_q8_pre(L[l].v.data, L[l].v.scales, xq_dev, xsc_dev, vctx_dev, partial, n,
                                       kv_heads * head_dim, hidden, st), "v_proj"))
                return false;
            const int hd0 = head_dim;
            df2_kv_ring_kernel<<<dim3(n, kv_heads), hd0, 0, st>>>(kctx_dev, vctx_dev, L[l].k_norm, L[l].kring,
                                                                  L[l].vring, meta_dev + 2, kv_heads, DF2_RING, eps);
        }
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            if (err) *err = std::string("dflash2 context: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
};

DFlash2Drafter::DFlash2Drafter() : p_(std::make_unique<Impl>()) {}
DFlash2Drafter::~DFlash2Drafter() {
    if (p_) {
        for (int i = 0; i < 8; ++i) if (p_->draft_exec[i]) cudaGraphExecDestroy(p_->draft_exec[i]);
        for (int i = 0; i < 9; ++i) if (p_->ctx_exec[i]) cudaGraphExecDestroy(p_->ctx_exec[i]);
        for (void* q : p_->allocs) cudaFree(q);
    }
}

bool DFlash2Drafter::load(const std::string& pack_path, int max_ctx, void* stream, std::string* err) {
    Impl& m = *p_;
    m.max_ctx = max_ctx;
    FILE* f = std::fopen(pack_path.c_str(), "rb");
    if (!f) {
        if (err) *err = "dflash2: cannot open pack " + pack_path;
        return false;
    }
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) {
        if (err) *err = "dflash2: bad DF2P header";
        return false;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) {
        if (err) *err = "dflash2: truncated index";
        return false;
    }
    const long data_off = 12 + static_cast<long>(hdr[2]);
    size_t pos = 0;
    while (pos < index.size()) {
        const size_t e = index.find('\n', pos);
        if (e == std::string::npos) break;
        const std::string line = index.substr(pos, e - pos);
        pos = e + 1;
        char a[256], b[256], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string k = b;
            if (k == "hidden") m.hidden = std::atoi(c);
            else if (k == "layers") m.layers = std::atoi(c);
            else if (k == "heads") m.heads = std::atoi(c);
            else if (k == "kv_heads") m.kv_heads = std::atoi(c);
            else if (k == "head_dim") m.head_dim = std::atoi(c);
            else if (k == "inter") m.inter = std::atoi(c);
            else if (k == "window") m.window = std::atoi(c);
            else if (k == "rope_theta") m.theta = static_cast<float>(std::atof(c));
            else if (k == "eps") m.eps = static_cast<float>(std::atof(c));
            else if (k == "conv_group") m.group = std::atoi(c);
            else if (k == "conv_kernel") m.ksize = std::atoi(c);
            else if (k == "block") m.block_size = std::atoi(c);
            else if (k == "rank") m.rank = std::atoi(c);
            else if (k == "top_k") m.top_k = std::atoi(c);
            else if (k == "mask_token") m.mask_token = std::atoi(c);
            else if (k == "vocab") m.vocab = std::atoi(c);
            else if (k == "taps") {
                m.taps.clear();
                for (const char* q = c; *q;) {
                    m.taps.push_back(std::atoi(q));
                    while (*q && *q != ',') ++q;
                    if (*q == ',') ++q;
                }
            }
        } else if (line.rfind("t ", 0) == 0 &&
                   std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            TensorInfo t;
            t.name = a;
            t.dtype = b;
            t.rows = v1;
            t.cols = v2;
            t.off = v3;
            t.bytes = v4;
            m.tensors.push_back(t);
        }
    }
    for (auto& t : m.tensors) m.by_name[t.name] = &t;
    if (m.hidden != 2048 || m.layers != 5 || m.heads != 16 || m.kv_heads != 2 || m.head_dim != 128 || m.inter != 6144 ||
        m.rank != 256 || m.top_k != 16 || m.group != 16 || m.ksize != 2 || m.block_size != 8) {
        if (err) *err = "dflash2: unsupported pack config";
        return false;
    }
    if (!m.load_tmat_q4(f, data_off, m.find("fc.weight"), m.fc) ||
        !m.load_tmat_q4(f, data_off, m.find("candidate_selector.hidden_projection.weight"), m.sel_hidden)) {
        if (err) *err = "dflash2: failed to load fc/selector weights";
        return false;
    }
    if (!m.load_f32(f, data_off, m.find("hidden_norm.weight"), &m.hidden_norm) ||
        !m.load_f32(f, data_off, m.find("norm.weight"), &m.norm)) {
        if (err) *err = "dflash2: failed to load norms";
        return false;
    }
    const char* names[9] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "attention_conv.kernel_projection",
                            "mlp_conv.kernel_projection"};
    for (int l = 0; l < m.layers; ++l) {
        Layer& L = m.L[l];
        TMat* mats[9] = {&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down, &L.aconv, &L.mconv};
        for (int i = 0; i < 9; ++i) {
            char nm[160];
            std::snprintf(nm, sizeof(nm), "layers.%d.%s.weight", l, names[i]);
            if (!m.load_tmat_q4(f, data_off, m.find(nm), *mats[i])) {
                if (err) *err = std::string("dflash2: failed load ") + nm;
                return false;
            }
        }
        char nm[160];
        auto load_norm = [&](const char* suffix, float** dst) {
            std::snprintf(nm, sizeof(nm), "layers.%d.%s", l, suffix);
            return m.load_f32(f, data_off, m.find(nm), dst);
        };
        if (!load_norm("input_layernorm.weight", &L.in_norm) ||
            !load_norm("post_attention_layernorm.weight", &L.post_norm) ||
            !load_norm("self_attn.q_norm.weight", &L.q_norm) ||
            !load_norm("self_attn.k_norm.weight", &L.k_norm) ||
            !load_norm("attention_conv.base_kernel", &L.abase) ||
            !load_norm("mlp_conv.base_kernel", &L.mbase)) {
            if (err) *err = "dflash2: failed load layer norms/base";
            return false;
        }
        const size_t ring_elems = static_cast<size_t>(m.kv_heads) * DF2_RING * m.head_dim;
        L.kring = m.dalloc<float>(ring_elems);
        L.vring = m.dalloc<float>(ring_elems);
        if (!L.kring || !L.vring) {
            if (err) *err = "dflash2: ring alloc failed";
            return false;
        }
        cudaMemset(L.kring, 0, ring_elems * sizeof(float));
        cudaMemset(L.vring, 0, ring_elems * sizeof(float));
    }
    if (!m.load_bf16(f, data_off, m.find("candidate_selector.predecessor_codebook"), &m.pred_cb) ||
        !m.load_bf16(f, data_off, m.find("candidate_selector.successor_codebook"), &m.succ_cb)) {
        if (err) *err = "dflash2: failed load selector codebooks";
        return false;
    }
    // initialize rope frequencies
    float freq[64];
    for (int i = 0; i < 64; ++i) freq[i] = static_cast<float>(std::pow(static_cast<double>(m.theta), -2.0 * i / 128.0));
    cudaMemcpyToSymbol(c_df2_freq, freq, sizeof(freq));
    // scratch
    m.partial = m.dalloc<float>(1u << 20);
    const size_t R = 8;
    m.h_dev = m.dalloc<float>(R * m.hidden);
    m.xn_dev = m.dalloc<float>(R * m.hidden);
    m.xc_dev = m.dalloc<float>(R * m.hidden);
    m.dyn_dev = m.dalloc<float>(R * 2 * m.ksize * (m.hidden / m.group));
    m.q_dev = m.dalloc<float>(R * m.heads * m.head_dim);
    m.k_dev = m.dalloc<float>(R * m.kv_heads * m.head_dim);
    m.v_dev = m.dalloc<float>(R * m.kv_heads * m.head_dim);
    m.qn_dev = m.dalloc<float>(R * m.heads * m.head_dim);
    m.kblk_dev = m.dalloc<float>(R * m.kv_heads * m.head_dim);
    m.attn_dev = m.dalloc<float>(R * m.heads * m.head_dim);
    m.o_dev = m.dalloc<float>(R * m.hidden);
    m.gate_dev = m.dalloc<float>(R * m.inter);
    m.up_dev = m.dalloc<float>(R * m.inter);
    m.swi_dev = m.dalloc<float>(R * m.inter);
    m.mlp_dev = m.dalloc<float>(R * m.hidden);
    m.fn_dev = m.dalloc<float>(R * m.hidden);
    m.hp_dev = m.dalloc<float>(R * m.rank);
    m.logits_dev = m.dalloc<float>(static_cast<size_t>(R - 1) * m.vocab);
    m.topval_dev = m.dalloc<float>((R - 1) * 16);
    m.toptok_dev = m.dalloc<int32_t>((R - 1) * 16);
    m.top_pval = m.dalloc<float>((R - 1) * DF2_TOP_BLOCKS * 16);
    m.top_ptok = m.dalloc<int32_t>((R - 1) * DF2_TOP_BLOCKS * 16);
    m.attn_part = m.dalloc<float>(static_cast<size_t>(m.kv_heads) * 64 * DF2_ATTN_CHUNKS * 130);
    const size_t qmax = static_cast<size_t>(8) * static_cast<size_t>(
        std::max(m.inter, static_cast<int>(m.taps.size()) * m.hidden));
    m.xq_dev = m.dalloc<int8_t>(qmax);
    m.xsc_dev = m.dalloc<float>(qmax / 32);
    m.meta_dev = m.dalloc<int32_t>(8);
    m.out_tok_dev = m.dalloc<int32_t>(R);
    m.out_prob_dev = m.dalloc<float>(R);
    m.embed_dev = m.dalloc<float>(R * m.hidden);
    m.ctx_taps = m.dalloc<float>(static_cast<size_t>(DF2_CHUNK) * static_cast<int>(m.taps.size()) * m.hidden);
    m.fcy_dev = m.dalloc<float>(static_cast<size_t>(DF2_CHUNK) * m.hidden);
    m.hctx_dev = m.dalloc<float>(static_cast<size_t>(DF2_CHUNK) * m.hidden);
    m.kctx_dev = m.dalloc<float>(static_cast<size_t>(DF2_CHUNK) * m.kv_heads * m.head_dim);
    m.vctx_dev = m.dalloc<float>(static_cast<size_t>(DF2_CHUNK) * m.kv_heads * m.head_dim);
    if (!m.partial || !m.h_dev || !m.xn_dev || !m.xc_dev || !m.dyn_dev || !m.q_dev || !m.k_dev || !m.v_dev ||
        !m.qn_dev || !m.kblk_dev || !m.attn_dev || !m.o_dev || !m.gate_dev || !m.up_dev || !m.swi_dev || !m.mlp_dev ||
        !m.fn_dev || !m.hp_dev || !m.logits_dev || !m.topval_dev || !m.toptok_dev || !m.top_pval || !m.top_ptok ||
        !m.attn_part || !m.xq_dev || !m.xsc_dev || !m.meta_dev || !m.out_tok_dev ||
        !m.out_prob_dev || !m.embed_dev || !m.ctx_taps || !m.fcy_dev || !m.hctx_dev || !m.kctx_dev || !m.vctx_dev) {
        if (err) *err = "dflash2: scratch alloc failed";
        return false;
    }
    (void)stream;
    return true;
}

void DFlash2Drafter::reset_state() {}

int DFlash2Drafter::n_embd() const { return p_->hidden; }
int DFlash2Drafter::mask_token() const { return p_->mask_token; }
int DFlash2Drafter::max_drafts() const { return p_->block_size - 1; }
const std::vector<int>& DFlash2Drafter::tap_layers() const { return p_->taps; }
size_t DFlash2Drafter::vram_bytes() const { return p_->vram; }
int32_t* DFlash2Drafter::out_draft_dev() { return p_->out_tok_dev; }
float* DFlash2Drafter::out_prob_dev() { return p_->out_prob_dev; }
float* DFlash2Drafter::embed_dev() { return p_->embed_dev; }

bool DFlash2Drafter::context_add(const float* taps_dev, int n, int pos0, void* stream, std::string* err) {
    Impl& m = *p_;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int row_floats = static_cast<int>(m.taps.size()) * m.hidden;
    if (n <= 0) return true;
    static const bool no_graph = std::getenv("ZEUS_NO_DF2_GRAPH") != nullptr;
    if (n <= 8 && !m.prof && !no_graph) {
        const int32_t pos_host = pos0;
        cudaMemcpyAsync(m.meta_dev + 2, &pos_host, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        if (!m.ctx_exec[n]) {
            cudaStreamSynchronize(st);
            cudaGraph_t graph;
            const cudaError_t bce = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            if (bce != cudaSuccess) { if (err) *err = std::string("df2 ctx capture begin: ") + cudaGetErrorString(bce); return false; }
            if (!m.run_context_chunk(taps_dev, n, pos0, st, err)) {
                cudaStreamEndCapture(st, &graph);
                return false;
            }
            const cudaError_t ece = cudaStreamEndCapture(st, &graph);
            if (ece != cudaSuccess) { if (err) *err = std::string("df2 ctx capture end: ") + cudaGetErrorString(ece); return false; }
            const cudaError_t ice = cudaGraphInstantiate(&m.ctx_exec[n], graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            if (ice != cudaSuccess) { if (err) *err = std::string("df2 ctx instantiate: ") + cudaGetErrorString(ice); return false; }
        }
        const cudaError_t lce = cudaGraphLaunch(m.ctx_exec[n], st);
        if (lce != cudaSuccess) { if (err) *err = std::string("df2 ctx graph launch: ") + cudaGetErrorString(lce); return false; }
        return true;
    }
    for (int off = 0; off < n; off += DF2_CHUNK) {
        const int cnt = std::min(DF2_CHUNK, n - off);
        const int32_t pos_host = pos0 + off;
        cudaMemcpyAsync(m.meta_dev + 2, &pos_host, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        if (!m.run_context_chunk(taps_dev + static_cast<size_t>(off) * row_floats, cnt, pos0 + off, st, err))
            return false;
    }
    return true;
}

bool DFlash2Drafter::context_from_ring(const float* ring_dev, int ring_slots, int pos0, int n, void* stream,
                                       std::string* err) {
    Impl& m = *p_;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const int row_floats = static_cast<int>(m.taps.size()) * m.hidden;
    for (int off = 0; off < n; off += DF2_CHUNK) {
        const int cnt = std::min(DF2_CHUNK, n - off);
        const int total = cnt * row_floats;
        const int32_t pos_host = pos0 + off;
        cudaMemcpyAsync(m.meta_dev + 2, &pos_host, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        df2_gather_ring_kernel<<<(total + 255) / 256, 256, 0, st>>>(ring_dev, m.ctx_taps, ring_slots, row_floats,
                                                                     pos0 + off, cnt);
        if (!m.run_context_chunk(m.ctx_taps, cnt, pos0 + off, st, err)) return false;
    }
    return true;
}

bool DFlash2Drafter::draft_block(const float* emb_dev, int anchor_tok, int anchor_pos, uint32_t head_type,
                                 const void* head_w, int vocab, int n_drafts, void* stream, std::string* err,
                                 const void* head_q4) {
    Impl& m = *p_;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    auto tmv = [&](const TMat& tm, const float* x, float* y, int M) {
        const int rc = tgemv(tm.kind, tm.data, tm.scales, x, y, m.partial, M, tm.rows, tm.cols, st);
        if (rc != 0) return rc;
        return 0;
    };
    auto tpre_q = [&](const TMat& tm, float* y, int M) {
        return tgemv_q8_pre(tm.data, tm.scales, m.xq_dev, m.xsc_dev, y, m.partial, M, tm.rows, tm.cols, st);
    };
    if (!m.prof && std::getenv("ZEUS_DF2_PROF") && m.prof_n == 0) {
        m.prof = true;
        for (int i = 0; i < 8; ++i) cudaEventCreate(&m.pev[i]);
    }
    const int ndraft = std::min(n_drafts, 7);
    const int R = ndraft + 1;  // causal block: output rows 1..ndraft need only rows 0..R-1
    int32_t meta_host[2] = {anchor_pos, anchor_tok};
    cudaMemcpyAsync(m.meta_dev, meta_host, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    const int G = m.hidden / m.group;
    const int dyn_n = 2 * m.ksize * G;
    auto enqueue = [&]() {
        if (m.prof) cudaEventRecord(m.pev[0], st);
        cudaMemcpyAsync(m.h_dev, emb_dev, static_cast<size_t>(R) * m.hidden * sizeof(float),
                        cudaMemcpyDeviceToDevice, st);
        for (int l = 0; l < m.layers; ++l) {
            Layer& L = m.L[l];
            df2_rmsnorm_kernel<<<R, 256, 0, st>>>(m.h_dev, L.in_norm, m.xn_dev, 8, m.hidden, m.eps);
            m.q32(m.xn_dev, R, m.hidden, st);
            int rc = tpre_q(L.aconv, m.dyn_dev, R);
            if (rc) throw std::runtime_error("aconv rc=" + std::to_string(rc));
            const int nconv = R * m.hidden;
            df2_conv_pre_kernel<<<(nconv + 255) / 256, 256, 0, st>>>(m.xn_dev, m.dyn_dev, L.abase, m.xc_dev,
                                                                     R, m.hidden, m.group, m.ksize, 2, 0);
            m.q32(m.xc_dev, R, m.hidden, st);
            if ((rc = tpre_q(L.q, m.q_dev, R))) throw std::runtime_error("q rc=" + std::to_string(rc));
            if ((rc = tpre_q(L.k, m.k_dev, R))) throw std::runtime_error("k rc=" + std::to_string(rc));
            if ((rc = tpre_q(L.v, m.v_dev, R))) throw std::runtime_error("v rc=" + std::to_string(rc));
            df2_norm_rope_qk_kernel<<<dim3(R, m.heads + m.kv_heads), m.head_dim, 0, st>>>(
                m.q_dev, m.k_dev, L.q_norm, L.k_norm, m.qn_dev, m.kblk_dev, m.meta_dev, m.heads, m.kv_heads, m.eps);
            df2_attn_part_kernel<<<dim3(m.kv_heads, DF2_ATTN_CHUNKS), R * 128, 0, st>>>(
                m.qn_dev, m.kblk_dev, m.v_dev, L.kring, L.vring, m.attn_part, m.heads, m.kv_heads, m.window,
                DF2_RING, m.meta_dev);
            df2_attn_merge_kernel<<<dim3(R * 8, m.kv_heads), 128, 0, st>>>(m.attn_part, m.attn_dev, m.heads, m.kv_heads);
            m.q32(m.attn_dev, R, m.hidden, st);
            if ((rc = tpre_q(L.o, m.o_dev, R))) throw std::runtime_error("o rc=" + std::to_string(rc));
            df2_conv_finish_add_kernel<<<(nconv + 255) / 256, 256, 0, st>>>(m.o_dev, m.dyn_dev, L.abase, m.h_dev, R,
                                                                            m.hidden, m.group, m.ksize, 2, 1);
            df2_rmsnorm_kernel<<<R, 256, 0, st>>>(m.h_dev, L.post_norm, m.xn_dev, 8, m.hidden, m.eps);
            m.q32(m.xn_dev, R, m.hidden, st);
            if ((rc = tpre_q(L.mconv, m.dyn_dev, R))) throw std::runtime_error("mconv rc=" + std::to_string(rc));
            df2_conv_pre_kernel<<<(nconv + 255) / 256, 256, 0, st>>>(m.xn_dev, m.dyn_dev, L.mbase, m.xc_dev,
                                                                     R, m.hidden, m.group, m.ksize, 2, 0);
            m.q32(m.xc_dev, R, m.hidden, st);
            if ((rc = tpre_q(L.gate, m.gate_dev, R))) throw std::runtime_error("gate rc=" + std::to_string(rc));
            if ((rc = tpre_q(L.up, m.up_dev, R))) throw std::runtime_error("up rc=" + std::to_string(rc));
            const int n_swi = R * m.inter;
            df2_swiglu_kernel<<<(n_swi + 255) / 256, 256, 0, st>>>(m.gate_dev, m.up_dev, m.swi_dev, n_swi);
            m.q32(m.swi_dev, R, m.inter, st);
            if ((rc = tpre_q(L.down, m.mlp_dev, R))) throw std::runtime_error("down rc=" + std::to_string(rc));
            df2_conv_finish_add_kernel<<<(nconv + 255) / 256, 256, 0, st>>>(m.mlp_dev, m.dyn_dev, L.mbase, m.h_dev,
                                                                           R, m.hidden, m.group, m.ksize, 2, 1);
        }
        if (m.prof) cudaEventRecord(m.pev[1], st);
        df2_rmsnorm_kernel<<<R, 256, 0, st>>>(m.h_dev, m.norm, m.fn_dev, R, m.hidden, m.eps);
        if (m.prof) cudaEventRecord(m.pev[2], st);
        int hrc;
        if (head_q4 != nullptr) {
            hrc = head_q4sym_gemm(head_q4, m.fn_dev + m.hidden, m.logits_dev, vocab, m.hidden, st, ndraft);
        } else {
            hrc = dense_dp4a_gemm(head_type, head_w, m.fn_dev + m.hidden, m.logits_dev, ndraft, vocab, m.hidden);
        }
        if (hrc != 0) throw std::runtime_error("head dense_dp4a_gemm rc=" + std::to_string(hrc));
        if (m.prof) cudaEventRecord(m.pev[3], st);
        df2_topk_part_kernel<<<dim3(ndraft, DF2_TOP_BLOCKS), 256, 0, st>>>(m.logits_dev, vocab, m.top_pval,
                                                                           m.top_ptok);
        if (m.prof) cudaEventRecord(m.pev[4], st);
        df2_topk_merge_kernel<<<ndraft, 256, 0, st>>>(m.top_pval, m.top_ptok, m.topval_dev, m.toptok_dev);
        if (m.prof) cudaEventRecord(m.pev[5], st);
        m.q32(m.fn_dev + m.hidden, ndraft, m.hidden, st);
        int rc = tpre_q(m.sel_hidden, m.hp_dev, ndraft);
        if (rc) throw std::runtime_error("sel_hidden rc=" + std::to_string(rc));
        static const int use_sel = std::getenv("ZEUS_DF2_NOSEL") ? 0 : 1;
        df2_selector_kernel<<<1, 256, 0, st>>>(m.hp_dev, m.topval_dev, m.toptok_dev, m.pred_cb, m.succ_cb, m.rank,
                                               ndraft, m.meta_dev + 1, m.out_tok_dev, m.out_prob_dev, use_sel);
        if (m.prof) cudaEventRecord(m.pev[6], st);
    };
    static const bool no_graph = std::getenv("ZEUS_NO_DF2_GRAPH") != nullptr;
    const int key = std::min(n_drafts, 7);
    try {
        if (m.prof || no_graph) {
            enqueue();
        } else {
            if (!m.draft_exec[key]) {
                cudaStreamSynchronize(st);
                cudaGraph_t graph;
                const cudaError_t bce = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
                if (bce != cudaSuccess) return fail(std::string("df2 capture begin: ") + cudaGetErrorString(bce));
                enqueue();
                const cudaError_t ece = cudaStreamEndCapture(st, &graph);
                if (ece != cudaSuccess) return fail(std::string("df2 capture end: ") + cudaGetErrorString(ece));
                const cudaError_t ice = cudaGraphInstantiate(&m.draft_exec[key], graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
                if (ice != cudaSuccess) return fail(std::string("df2 instantiate: ") + cudaGetErrorString(ice));
            }
            const cudaError_t lce = cudaGraphLaunch(m.draft_exec[key], st);
            if (lce != cudaSuccess) return fail(std::string("df2 graph launch: ") + cudaGetErrorString(lce));
        }
    } catch (const std::exception& ex) {
        return fail(std::string("dflash2 draft: ") + ex.what());
    }
    if (m.prof) {
        cudaStreamSynchronize(st);
        float ms[6];
        for (int i = 0; i < 6; ++i) cudaEventElapsedTime(&ms[i], m.pev[i], m.pev[i + 1]);
        std::fprintf(stderr, "[df2prof] layers=%.3f fn=%.3f head=%.3f topk_part=%.3f topk_merge=%.3f sel_tot=%.3f ms\n",
                     ms[0], ms[1], ms[2], ms[3], ms[4], ms[5]);
        ++m.prof_n;
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return fail(std::string("dflash2 draft: ") + cudaGetErrorString(ce));
    return true;
}

}  // namespace zeus::cuda
