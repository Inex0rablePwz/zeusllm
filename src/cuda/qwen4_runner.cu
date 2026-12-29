// ZeusLLM — CUDA-рантайм qwen4exp (декод, M=1) с захватом всего шага в CUDA Graph.
// Семантика совпадает с CPU-эталоном src/model.cpp (step_qwen4exp).
// Динамика внутри графа: позиция pos, счётчик ячеек внимания n_cells, выбор пулов QSA и топ-k роутера —
// всё на GPU (device meta); хост лишь готовит pinned-буферы embedding/PLE и читает argmax.
#include "zeus/cuda/qwen4_runner.hpp"
#include "zeus/cuda/dflash2.hpp"
#include "kvq4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "zeus/cuda/gemv.hpp"
#include "zeus/cuda/batched.hpp"
#include "zeus/cuda/gemm_q.hpp"
#include "zeus/cuda/hc.hpp"
#include "zeus/cuda/tmat.hpp"
#include "zeus/cuda/moe_fast.hpp"
#include "zeus/cuda/qfast.hpp"
#include "prefill_kernels.cuh"
#include <map>
#include <algorithm>

#define ZCUDA_CHECK(x)                                                                                     \
    do {                                                                                                   \
        cudaError_t _e = (x);                                                                              \
        if (_e != cudaSuccess) {                                                                           \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e) + " at " + #x); \
        }                                                                                                  \
    } while (0)

namespace zeus::cuda {
namespace {

__device__ __forceinline__ float warp_sum_d(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max_d(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float block_sum_d(float v, float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum_d(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (wid == 0) r = warp_sum_d(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float block_max_d(float v, float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_max_d(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : -1e30f;
    if (wid == 0) r = warp_max_d(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }

// ===================== elementwise / norm / rope =====================

__global__ void copy_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void store_at_pos_kernel(float* __restrict__ base, const float* __restrict__ src,
                                    const int* __restrict__ meta, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    base[static_cast<size_t>(meta[0]) * n + i] = src[i];
}

__global__ void scale_kernel(float* __restrict__ x, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}
__global__ void scale_silu_kernel(float* __restrict__ x, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float v = x[i] * s; x[i] = v / (1.0f + expf(-v)); }
}
__global__ void silu_inplace_kernel(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = siluf(x[i]);
}
__global__ void silu_mul_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf(a[i]) * b[i];
}
__global__ void silu_mul_split_kernel(const float* __restrict__ gu, float* __restrict__ out, int n_tok, int n_ff) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * n_ff) return;
    const int t = idx / n_ff, j = idx - t * n_ff;
    const float* row = gu + static_cast<size_t>(t) * 2 * n_ff;
    out[idx] = siluf(row[j]) * row[n_ff + j];
}
__global__ void add_scaled_kernel(float* __restrict__ dst, const float* __restrict__ src, float w, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += w * src[i];
}
__global__ void fill_hc_kernel(float* __restrict__ res, const float* __restrict__ x, int hc, int ne) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const float v = x[e];
    for (int s = 0; s < hc; ++s) res[e + s * ne] = v;
}
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                               int n, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n;
    const float* wr = w + static_cast<size_t>(row) * n;
    float* orow = out + static_cast<size_t>(row) * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = xr[i]; ss += v * v; }
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = xr[i] * sc * wr[i];
}
__global__ void head_rmsnorm_kernel(float* __restrict__ x, const float* __restrict__ w, int hd, float eps) {
    __shared__ float sh[32];
    float* v = x + static_cast<size_t>(blockIdx.x) * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { float t = v[i]; ss += t * t; }
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(hd) + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) v[i] = v[i] * sc * w[i];
}
__global__ void l2norm_heads_kernel(float* __restrict__ x, int hd, float eps) {
    __shared__ float sh[32];
    float* v = x + static_cast<size_t>(blockIdx.x) * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { float t = v[i]; ss += t * t; }
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) v[i] *= sc;
}

// Частичный RoPE (NEOX-пары), позиция берётся из device meta[0].
__global__ void rope_partial_dyn_kernel(float* __restrict__ x, int head_dim, int n_rot, const int* __restrict__ meta,
                                        float freq_base) {
    const int i = threadIdx.x;
    const int half = n_rot / 2;
    if (i >= half) return;
    const float pos = static_cast<float>(meta[0]);
    float* v = x + static_cast<size_t>(blockIdx.x) * head_dim;
    const float theta = pos * powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
    const float c = cosf(theta), s = sinf(theta);
    const float a = v[i], b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
}

__global__ void rmsnorm_mean_gate_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                         float* __restrict__ mixed, int hc, int ne) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const float g = gate[e + s * ne];
        acc += xn[e + s * ne] / (1.0f + expf(-g));
    }
    mixed[e] = acc / static_cast<float>(hc);
}
__global__ void hc_combine_kernel(float* __restrict__ res, const float* __restrict__ block_out,
                                  const float* __restrict__ inject, int hc, int ne) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const float b = block_out[e];
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f / (1.0f + expf(-inject[s]));
        res[e + s * ne] += b * w;
    }
}

// ===================== GDN =====================

__global__ void gdn_conv_kernel(const float* __restrict__ qkv, const float* __restrict__ cw, float* __restrict__ state,
                                float* __restrict__ out, int conv_dim, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float win[8];
    float* hist = state + static_cast<size_t>(c) * (K - 1);
    for (int k = 0; k < K - 1; ++k) win[k] = hist[k];
    win[K - 1] = qkv[c];
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += win[k] * cw[static_cast<size_t>(c) * K + k];
    out[c] = siluf(acc);
    for (int k = 0; k < K - 1; ++k) hist[k] = win[k + 1];
}
__global__ void gdn_gates_kernel(const float* __restrict__ ba, const float* __restrict__ dt, const float* __restrict__ sa,
                                 float* __restrict__ beta, float* __restrict__ gate, int nv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    beta[i] = 1.0f / (1.0f + expf(-ba[i]));
    const float x = ba[nv + i] + dt[i];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    gate[i] = sp * sa[i];
}
// Состояние GDN хранится транспонированным: M_T[i * head_v_dim + j] (i — k-измерение, j — v-измерение).
// Столбцы j независимы: 4 блока по 32 потока (по 32 столбца) на голову -> 128 блоков, лучше по SM.
// Первый проход считает dot(k) по decayed state без записи, второй — decay + delta*k, запись и dot(q).
__global__ void gdn_step_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                const float* __restrict__ beta, const float* __restrict__ gate,
                                float* __restrict__ state, float* __restrict__ out, int d_state, int head_v_dim,
                                int n_v_heads, int n_k_heads) {
    __shared__ float sq[256];
    __shared__ float sk[256];
    const int hv = blockIdx.x;
    const int chunk = blockIdx.y;
    const int lane = threadIdx.x;
    const int j = chunk * 32 + lane;
    const int kh = hv % n_k_heads;
    for (int i = lane; i < d_state; i += 32) {
        sq[i] = q[kh * d_state + i];
        sk[i] = k[kh * d_state + i];
    }
    __syncthreads();
    float* M = state + static_cast<size_t>(hv) * d_state * head_v_dim;
    const float decay = expf(gate[hv]);
    const float b = beta[hv];
    float dk = 0.0f;
    for (int i = 0; i < d_state; ++i) dk += M[static_cast<size_t>(i) * head_v_dim + j] * sk[i];
    dk *= decay;
    const float delta = (v[hv * head_v_dim + j] - dk) * b;
    float dq = 0.0f;
    for (int i = 0; i < d_state; ++i) {
        float* cell = M + static_cast<size_t>(i) * head_v_dim + j;
        const float val = *cell * decay + delta * sk[i];
        *cell = val;
        dq += val * sq[i];
    }
    out[hv * head_v_dim + j] = dq * rsqrtf(static_cast<float>(d_state));
}
__global__ void gated_norm_kernel(const float* __restrict__ core, const float* __restrict__ z,
                                  const float* __restrict__ w, float* __restrict__ out, int d, float eps,
                                  int use_sigmoid) {
    __shared__ float sh[32];
    const int hh = blockIdx.x;
    const float* c = core + static_cast<size_t>(hh) * d;
    const float* zz = z + static_cast<size_t>(hh) * d;
    float* o = out + static_cast<size_t>(hh) * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { float t = c[i]; ss += t * t; }
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float g = zz[i];
        const float a = use_sigmoid ? 1.0f / (1.0f + expf(-g)) : siluf(g);
        o[i] = c[i] * sc * w[i] * a;
    }
}

// ===================== attention / QSA (динамические) =====================

__global__ void split_qgate_kernel(const float* __restrict__ qfull, float* __restrict__ q, float* __restrict__ gate,
                                   int n_heads, int hd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_heads * hd) return;
    const int hh = idx / hd, i = idx % hd;
    q[idx] = qfull[hh * 2 * hd + i];
    gate[idx] = qfull[hh * 2 * hd + hd + i];
}

// Обновление пула indexer по завершении блока ratio токенов: среднее сырых ключей, RMSNorm с k_norm, RoPE по start.
__global__ void idx_pool_update_kernel(const float* __restrict__ raw, const float* __restrict__ knorm_w,
                                       float* __restrict__ pool, const int* __restrict__ meta, int ratio, int idx_dim,
                                       float eps, int n_rot, float freq_base, int ring_cap) {
    __shared__ float sh[32];
    const int pos = meta[0];
    if ((pos + 1) % ratio != 0) return;
    const int i = threadIdx.x;
    const int pc = (pos + 1) / ratio - 1;
    const int start = pos - (ratio - 1);
    float avg = 0.0f;
    for (int m = 0; m < ratio; ++m) avg += raw[static_cast<size_t>((start + m) % ring_cap) * idx_dim + i];
    avg /= static_cast<float>(ratio);
    const float ss = block_sum_d(avg * avg, sh);
    const float sc = rsqrtf(ss / static_cast<float>(idx_dim) + eps);
    float* out = pool + static_cast<size_t>(pc) * idx_dim;
    out[i] = avg * sc * knorm_w[i];
    __syncthreads();
    if (i < n_rot / 2) {
        const float theta = static_cast<float>(start) * powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
        const float c = cosf(theta), s = sinf(theta);
        const float a = out[i], b = out[i + n_rot / 2];
        out[i] = a * c - b * s;
        out[i + n_rot / 2] = a * s + b * c;
    }
}

__global__ void idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ pools,
                                 float* __restrict__ scores, const int* __restrict__ meta, int idx_h, int idx_dim,
                                 int ratio) {
    __shared__ float sh[32];
    const int pos = meta[0];
    const int n_pool = (pos + 1) / ratio;
    const int i = threadIdx.x;
    for (int p = blockIdx.x; p < n_pool; p += gridDim.x) {
        const float* pk = pools + static_cast<size_t>(p) * idx_dim;
        for (int hh = 0; hh < idx_h; ++hh) {
            float v = iq[hh * idx_dim + i] * pk[i];
            v = warp_sum_d(v);
            const int lane = i & 31, wid = i >> 5;
            if (lane == 0) sh[wid] = v;
            __syncthreads();
            if (i == 0) {
                float s = 0.0f;
                const int nw = (blockDim.x + 31) >> 5;
                for (int w = 0; w < nw; ++w) s += sh[w];
                sh[16 + hh] = s;
            }
            __syncthreads();
        }
        if (i == 0) {
            float sc = 0.0f;
            for (int hh = 0; hh < idx_h; ++hh) { const float hv = sh[16 + hh]; if (hv > 0.0f) sc += hv; }
            scores[p] = sc * rsqrtf(static_cast<float>(idx_dim));
        }
        __syncthreads();
    }
}

// Выбор ячеек QSA на GPU (радикс-порог + компактный отсортированный список выбранных пулов).
__global__ void qsa_select_cells_kernel(const float* __restrict__ scores, int* __restrict__ meta,
                                        int* __restrict__ cells, int ratio, int top_k, int max_ctx) {
    __shared__ unsigned int hist[256];
    __shared__ int s_red[17];
    __shared__ int warp_sums[16];
    __shared__ int sel_pool[520];
    const int pos = meta[0];
    const int n_tokens = pos + 1;
    const int n_pool = n_tokens / ratio;
    const int cap = top_k / ratio;
    const int t = threadIdx.x;
    if (n_pool <= cap) {
        for (int i = t; i < n_tokens; i += blockDim.x) cells[i] = i;
        if (t == 0) meta[1] = n_tokens;
        return;
    }
    const float* sc_m = scores;
    auto block_sum = [&](int v) -> int {
        __syncthreads();
        const int lane = t & 31, wid = t >> 5;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) s_red[wid] = v;
        __syncthreads();
        if (wid == 0) {
            int wv = (lane < 16) ? s_red[lane] : 0;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) wv += __shfl_down_sync(0xffffffffu, wv, o);
            if (lane == 0) s_red[16] = wv;
        }
        __syncthreads();
        const int r = s_red[16];
        __syncthreads();
        return r;
    };
    uint32_t prefix = 0;
    int remaining = cap;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = t; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = t; i < n_pool; i += blockDim.x) {
            const uint32_t key = __float_as_uint(sc_m[i]);
            if (pass == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8))) {
                const uint32_t d = (key >> shift) & 255u;
                atomicAdd(&hist[d], 1);
            }
        }
        __syncthreads();
        if (t == 0) {
            int acc = 0, chosen = 0;
            for (int d = 255; d >= 0; --d) {
                if (acc + static_cast<int>(hist[d]) >= remaining) { chosen = d; break; }
                acc += static_cast<int>(hist[d]);
            }
            hist[0] = static_cast<unsigned int>(chosen);
            hist[1] = static_cast<unsigned int>(remaining - acc);
        }
        __syncthreads();
        const uint32_t dig = hist[0];
        remaining = static_cast<int>(hist[1]);
        prefix |= dig << shift;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    int cgt = 0, ceq = 0;
    for (int i = t; i < n_pool; i += blockDim.x) {
        const uint32_t key = __float_as_uint(sc_m[i]);
        if (key > thr) cgt++;
        else if (key == thr) ceq++;
    }
    cgt = block_sum(cgt);
    ceq = block_sum(ceq);
    const int need = cap - cgt;
    int id_thr = n_pool;
    if (ceq > need) {
        int lo = 0, hi = n_pool - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            int cnt = 0;
            for (int i = t; i < n_pool; i += blockDim.x)
                if (i <= mid && __float_as_uint(sc_m[i]) == thr) cnt++;
            const int tot = block_sum(cnt);
            if (tot >= need) hi = mid;
            else lo = mid + 1;
        }
        id_thr = lo;
    }
    const int wid = t >> 5, lane = t & 31;
    int running = 0;
    for (int base = 0; base < n_pool; base += blockDim.x) {
        const int i = base + t;
        int pred = 0;
        if (i < n_pool) {
            const uint32_t key = __float_as_uint(sc_m[i]);
            pred = (key > thr || (key == thr && i <= id_thr)) ? 1 : 0;
        }
        int v = pred;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += n;
        }
        if (lane == 31) warp_sums[wid] = v;
        __syncthreads();
        if (wid == 0) {
            int wv = (lane < 16) ? warp_sums[lane] : 0;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += n;
            }
            if (lane < 16) warp_sums[lane] = wv;
        }
        __syncthreads();
        const int off = running + (v - pred) + (wid > 0 ? warp_sums[wid - 1] : 0);
        if (pred && off < 520) sel_pool[off] = i;
        running += warp_sums[15];
        __syncthreads();
    }
    if (t < running) {
        const int p = sel_pool[t];
        for (int r = 0; r < ratio; ++r) cells[t * ratio + r] = p * ratio + r;
    }
    const int tail = n_tokens - n_pool * ratio;
    for (int q = t; q < tail; q += blockDim.x) cells[running * ratio + q] = n_pool * ratio + q;
    if (t == 0) meta[1] = running * ratio + tail;
}

__global__ void attn_scores_kernel(const float* __restrict__ q, const float* __restrict__ kcache,
                                   const int* __restrict__ cells, float* __restrict__ scores,
                                   const int* __restrict__ meta, int n_heads, int n_kv, int hd, int kv_dim, float scale) {
    const int n_cells = meta[1];
    const int hh = blockIdx.x;
    const int warp_in = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = hh / (n_heads / n_kv);
    const float* qh = q + static_cast<size_t>(hh) * hd;
    for (int ci = blockIdx.y * warps_per_block + warp_in; ci < n_cells; ci += gridDim.y * warps_per_block) {
        const int cell = cells[ci];
        const float* kh = kcache + static_cast<size_t>(cell) * kv_dim + kvh * hd;
        float dot = 0.0f;
        for (int i = lane; i < hd; i += 32) dot += qh[i] * kh[i];
        dot = warp_sum_d(dot);
        if (lane == 0) scores[static_cast<size_t>(hh) * n_cells + ci] = dot * scale;
    }
}

__global__ void softmax_rows_kernel(float* __restrict__ scores, const int* __restrict__ meta) {
    __shared__ float sh[32];
    const int n_cells = meta[1];
    float* s = scores + static_cast<size_t>(blockIdx.x) * n_cells;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) mx = fmaxf(mx, s[i]);
    mx = block_max_d(mx, sh);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) {
        const float e = expf(s[i] - mx);
        s[i] = e;
        sum += e;
    }
    sum = block_sum_d(sum, sh);
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) s[i] /= sum;
}

__global__ void attn_accum_kernel(const float* __restrict__ probs, const float* __restrict__ vcache,
                                  const int* __restrict__ cells, const float* __restrict__ gate,
                                  float* __restrict__ attn, const int* __restrict__ meta, int n_heads, int n_kv,
                                  int hd, int kv_dim) {
    const int n_cells = meta[1];
    const int hh = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= hd) return;
    const int kvh = hh / (n_heads / n_kv);
    const float* p = probs + static_cast<size_t>(hh) * n_cells;
    float acc = 0.0f;
    for (int ci = 0; ci < n_cells; ++ci) {
        const int cell = cells[ci];
        acc += p[ci] * vcache[static_cast<size_t>(cell) * kv_dim + kvh * hd + d];
    }
    const float g = gate[hh * hd + d];
    attn[hh * hd + d] = acc / (1.0f + expf(-g));
}

__global__ void attn_scores_q4_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq,
                                      const __half* __restrict__ ks, const int* __restrict__ cells,
                                      float* __restrict__ scores, const int* __restrict__ meta, int n_heads, int n_kv,
                                      int hd, int kv_dim, float scale, int qbits, const int* __restrict__ pt) {
    const int n_cells = meta[1];
    const int hh = blockIdx.x;
    const int warp_in = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = hh / (n_heads / n_kv);
    const float* qh = q + static_cast<size_t>(hh) * hd;
    for (int ci = blockIdx.y * warps_per_block + warp_in; ci < n_cells; ci += gridDim.y * warps_per_block) {
        const int cell = cells[ci];
        const int row = pt ? (pt[cell >> 2] * 4 + (cell & 3)) : cell;
        float dot = 0.0f;
        for (int i = lane; i < hd; i += 32) dot += qh[i] * kvq_get(kq, ks, qbits, row, kvh * hd + i, kv_dim);
        dot = warp_sum_d(dot);
        if (lane == 0) scores[static_cast<size_t>(hh) * n_cells + ci] = dot * scale;
    }
}

__global__ void attn_accum_q4_kernel(const float* __restrict__ probs, const uint8_t* __restrict__ vq,
                                     const __half* __restrict__ vs, const int* __restrict__ cells,
                                     const float* __restrict__ gate, float* __restrict__ attn,
                                     const int* __restrict__ meta, int n_heads, int n_kv, int hd, int kv_dim, int qbits,
                                     const int* __restrict__ pt) {
    const int n_cells = meta[1];
    const int hh = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= hd) return;
    const int kvh = hh / (n_heads / n_kv);
    const float* p = probs + static_cast<size_t>(hh) * n_cells;
    float acc = 0.0f;
    for (int ci = 0; ci < n_cells; ++ci) {
        const int cell = cells[ci];
        const int row = pt ? (pt[cell >> 2] * 4 + (cell & 3)) : cell;
        acc += p[ci] * kvq_get(vq, vs, qbits, row, kvh * hd + d, kv_dim);
    }
    const float g = gate[hh * hd + d];
    attn[hh * hd + d] = acc / (1.0f + expf(-g));
}

__global__ void build_eh_kernel(float* __restrict__ eh, const float* __restrict__ enorm,
                                const float* __restrict__ hnorm, int hc, int ne) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hc * 2 * ne) return;
    const int st = idx / (2 * ne);
    const int off = idx % (2 * ne);
    eh[idx] = (off < ne) ? enorm[off] : hnorm[st * ne + (off - ne)];
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// ===================== PLE =====================

__global__ void ple_gate_kernel(const float* __restrict__ kn, const float* __restrict__ qn, float* __restrict__ gate,
                                int ne) {
    __shared__ float sh[32];
    const int st = blockIdx.x;
    float dot = 0.0f;
    for (int e = threadIdx.x; e < ne; e += blockDim.x) dot += kn[st * ne + e] * qn[st * ne + e];
    dot = block_sum_d(dot, sh);
    if (threadIdx.x == 0) {
        const float sv = dot * rsqrtf(static_cast<float>(ne));
        if (sv == 0.0f) {
            gate[st] = 0.5f;
        } else {
            const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
            const float x = (sv > 0.0f ? 1.0f : -1.0f) * mag;
            gate[st] = 1.0f / (1.0f + expf(-x));
        }
    }
}
__global__ void ple_gated_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                 float* __restrict__ gated, int hc, int ne) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const float v = value[e];
    for (int s = 0; s < hc; ++s) gated[e + s * ne] = v * gate[s];
}
__global__ void ple_conv_kernel(const float* __restrict__ normed, const float* __restrict__ cw,
                                float* __restrict__ state, float* __restrict__ out, int hc_dim, int K, int dil,
                                int hist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int t_off = (K - 1 - k) * dil;
        const float xv = (t_off == 0) ? normed[c] : state[static_cast<size_t>(hist - t_off) * hc_dim + c];
        acc += cw[static_cast<size_t>(c) * K + k] * xv;
    }
    out[c] = siluf(acc);
    for (int r = 0; r + 1 < hist; ++r) state[static_cast<size_t>(r) * hc_dim + c] = state[static_cast<size_t>(r + 1) * hc_dim + c];
    state[static_cast<size_t>(hist - 1) * hc_dim + c] = normed[c];
}
__global__ void add2_kernel(float* __restrict__ res, const float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) res[i] += a[i] + b[i];
}

// ===================== MoE / argmax =====================

__global__ void moe_add_shexp_kernel(float* __restrict__ out, const float* __restrict__ sd,
                                     const float* __restrict__ gate_scalar, int n) {
    const float gs = 1.0f / (1.0f + expf(-gate_scalar[0]));
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += gs * sd[i];
}

__global__ void router_topk_kernel(const float* __restrict__ logits, int n_exp, int k, float wmul,
                                   int* __restrict__ ids, float* __restrict__ weights) {
    __shared__ float sval[256];
    __shared__ int sidx[256];
    __shared__ float raw[16];
    const int t = threadIdx.x;
    const float v = (t < n_exp) ? logits[t] : -1e30f;
    sval[t] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) sval[t] = fmaxf(sval[t], sval[t + s]);
        __syncthreads();
    }
    const float mx = sval[0];
    const float e = (t < n_exp) ? expf(v - mx) : 0.0f;
    sval[t] = e;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) sval[t] += sval[t + s];
        __syncthreads();
    }
    const float sum = sval[0];
    float p = (t < n_exp) ? e / sum : -1.0f;
    for (int it = 0; it < k; ++it) {
        sval[t] = p;
        sidx[t] = t;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (t < s) {
                const float vo = sval[t + s];
                const int io = sidx[t + s];
                if (vo > sval[t] || (vo == sval[t] && io < sidx[t])) { sval[t] = vo; sidx[t] = io; }
            }
            __syncthreads();
        }
        if (t == 0) { ids[it] = sidx[0]; raw[it] = sval[0]; }
        __syncthreads();
        if (t == sidx[0]) p = -2.0f;
    }
    if (t == 0) {
        float ws = 0.0f;
        for (int i = 0; i < k; ++i) ws += raw[i];
        if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
        for (int i = 0; i < k; ++i) weights[i] = raw[i] / ws * wmul;
    }
}

__global__ void moe_weighted_sum_kernel(const float* __restrict__ de, const float* __restrict__ w_e,
                                        float* __restrict__ out, int ne, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    float acc = 0.0f;
    for (int e = 0; e < k; ++e) acc += w_e[e] * de[static_cast<size_t>(e) * ne + i];
    out[i] = acc;
}

__global__ void argmax_kernel(const float* __restrict__ logits, int n, int* __restrict__ out_idx) {
    float best = -1e30f;
    int bidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best) { best = v; bidx = i; }
    }
    __shared__ float sval[256];
    __shared__ int sidx[256];
    sval[threadIdx.x] = best;
    sidx[threadIdx.x] = bidx;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            const float vo = sval[threadIdx.x + step];
            const int io = sidx[threadIdx.x + step];
            if (vo > sval[threadIdx.x] || (vo == sval[threadIdx.x] && io < sidx[threadIdx.x])) {
                sval[threadIdx.x] = vo;
                sidx[threadIdx.x] = io;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_idx = sidx[0];
}


// ===================== батчевые ядра (M<=8 токенов) =====================
#define BMAX 16

__global__ void rmsnorm_group_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                     float* __restrict__ out, int n, int hc_mod, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n;
    const float* wr = w + static_cast<size_t>(row % hc_mod) * n;
    float* orow = out + static_cast<size_t>(row) * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = xr[i]; ss += v * v; }
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = xr[i] * sc * wr[i];
}

// Векторизованный rmsnorm_group для n кратного 1024 (ne=2048): float4 + регистры.
__global__ void rmsnorm_group_vec_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                         float* __restrict__ out, int n, int hc_mod, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * n);
    const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(row % hc_mod) * n);
    float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(row) * n);
    const int n4 = n >> 2;
    float4 v0 = x4[threadIdx.x];
    float4 v1 = x4[threadIdx.x + 256];
    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
    ss += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(n) + eps);
    const float4 g0 = w4[threadIdx.x];
    const float4 g1 = w4[threadIdx.x + 256];
    o4[threadIdx.x] = make_float4(v0.x * sc * g0.x, v0.y * sc * g0.y, v0.z * sc * g0.z, v0.w * sc * g0.w);
    o4[threadIdx.x + 256] = make_float4(v1.x * sc * g1.x, v1.y * sc * g1.y, v1.z * sc * g1.z, v1.w * sc * g1.w);
}

// Fused hc_combine + rmsnorm_group: res += cur * 2*sigmoid(inject_s), затем xnb = rmsnorm_group(res, norm).
// Один блок на (m,s) строку (n=2048); res_new держим в регистрах и пишем в res и xnb.
__global__ void hc_combine_norm_kernel(float* __restrict__ res, const float* __restrict__ cur,
                                       const float* __restrict__ inject, const float* __restrict__ norm,
                                       float* __restrict__ xnb, int M, int hc, int ne, float eps,
                                       int8_t* __restrict__ xq32 = nullptr,
                                       float* __restrict__ xsc32 = nullptr) {
    __shared__ float sh[32];
    const int row = blockIdx.x;  // m*hc + s
    const int m = row / hc, s = row % hc;
    if (ne != 2048) return;
    float* rr = res + static_cast<size_t>(row) * ne;
    const float* cr = cur + static_cast<size_t>(m) * ne;
    const float* nr = norm + static_cast<size_t>(s) * ne;
    float* xr = xnb + static_cast<size_t>(row) * ne;
    const float w = 2.0f / (1.0f + expf(-inject[m * hc + s]));
    float4* r4 = reinterpret_cast<float4*>(rr);
    const float4* c4 = reinterpret_cast<const float4*>(cr);
    const float4* n4 = reinterpret_cast<const float4*>(nr);
    float4* x4 = reinterpret_cast<float4*>(xr);
    float4 a0 = r4[threadIdx.x], a1 = r4[threadIdx.x + 256];
    const float4 b0 = c4[threadIdx.x], b1 = c4[threadIdx.x + 256];
    a0.x += b0.x * w; a0.y += b0.y * w; a0.z += b0.z * w; a0.w += b0.w * w;
    a1.x += b1.x * w; a1.y += b1.y * w; a1.z += b1.z * w; a1.w += b1.w * w;
    r4[threadIdx.x] = a0;
    r4[threadIdx.x + 256] = a1;
    float ss = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w;
    ss += a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(ne) + eps);
    const float4 g0 = n4[threadIdx.x], g1 = n4[threadIdx.x + 256];
    const float4 y0 = make_float4(a0.x * sc * g0.x, a0.y * sc * g0.y, a0.z * sc * g0.z, a0.w * sc * g0.w);
    const float4 y1 = make_float4(a1.x * sc * g1.x, a1.y * sc * g1.y, a1.z * sc * g1.z, a1.w * sc * g1.w);
    x4[threadIdx.x] = y0;
    x4[threadIdx.x + 256] = y1;
    if (xq32) {
        const int tid = threadIdx.x;
        // группы по 8 потоков = 32 значения; tid 0..255 покрывают 0..1023 (y0) и 1024..2047 (y1)
        float am0 = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        float am1 = fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w)));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, o));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, o));
        }
        const int grp = tid >> 3;
        const size_t xqbase = static_cast<size_t>(row) * ne;
        int8_t* xr = xq32 + xqbase;
        const float inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
        const float inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
        const int off0 = tid * 4, off1 = 1024 + tid * 4;
        uint32_t p0 = 0, p1 = 0;
        const int q00 = max(-127, min(127, __float2int_rn(y0.x * inv0)));
        const int q01 = max(-127, min(127, __float2int_rn(y0.y * inv0)));
        const int q02 = max(-127, min(127, __float2int_rn(y0.z * inv0)));
        const int q03 = max(-127, min(127, __float2int_rn(y0.w * inv0)));
        const int q10 = max(-127, min(127, __float2int_rn(y1.x * inv1)));
        const int q11 = max(-127, min(127, __float2int_rn(y1.y * inv1)));
        const int q12 = max(-127, min(127, __float2int_rn(y1.z * inv1)));
        const int q13 = max(-127, min(127, __float2int_rn(y1.w * inv1)));
        p0 = static_cast<uint32_t>(q00 & 0xFF) | (static_cast<uint32_t>(q01 & 0xFF) << 8) |
             (static_cast<uint32_t>(q02 & 0xFF) << 16) | (static_cast<uint32_t>(q03 & 0xFF) << 24);
        p1 = static_cast<uint32_t>(q10 & 0xFF) | (static_cast<uint32_t>(q11 & 0xFF) << 8) |
             (static_cast<uint32_t>(q12 & 0xFF) << 16) | (static_cast<uint32_t>(q13 & 0xFF) << 24);
        *reinterpret_cast<uint32_t*>(xr + off0) = p0;
        *reinterpret_cast<uint32_t*>(xr + off1) = p1;
        if ((tid & 7) == 0) {
            xsc32[static_cast<size_t>(row) * (ne >> 5) + grp] = am0 * (1.0f / 127.0f);
            xsc32[static_cast<size_t>(row) * (ne >> 5) + 32 + grp] = am1 * (1.0f / 127.0f);
        }
    }
}

// Fused hc_combine + rmsnorm + fp16-копия xn (для последующего fp16 GEMM down без отдельной конвертации).
__global__ void hc_combine_norm_h_kernel(float* __restrict__ res, const float* __restrict__ cur,
                                         const float* __restrict__ inject, const float* __restrict__ norm,
                                         __half* __restrict__ xnb16, int M, int hc, int ne, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x;  // m*hc + s
    const int m = row / hc, s = row % hc;
    if (ne != 2048) return;
    float* rr = res + static_cast<size_t>(row) * ne;
    const float* cr = cur + static_cast<size_t>(m) * ne;
    const float* nr = norm + static_cast<size_t>(s) * ne;
    const float w = 2.0f / (1.0f + expf(-inject[m * hc + s]));
    float4* r4 = reinterpret_cast<float4*>(rr);
    const float4* c4 = reinterpret_cast<const float4*>(cr);
    const float4* n4 = reinterpret_cast<const float4*>(nr);
    float4 a0 = r4[threadIdx.x], a1 = r4[threadIdx.x + 256];
    const float4 b0 = c4[threadIdx.x], b1 = c4[threadIdx.x + 256];
    a0.x += b0.x * w; a0.y += b0.y * w; a0.z += b0.z * w; a0.w += b0.w * w;
    a1.x += b1.x * w; a1.y += b1.y * w; a1.z += b1.z * w; a1.w += b1.w * w;
    r4[threadIdx.x] = a0;
    r4[threadIdx.x + 256] = a1;
    float ss = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w;
    ss += a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(ne) + eps);
    const float4 g0 = n4[threadIdx.x], g1 = n4[threadIdx.x + 256];
    const float4 o0 = make_float4(a0.x * sc * g0.x, a0.y * sc * g0.y, a0.z * sc * g0.z, a0.w * sc * g0.w);
    const float4 o1 = make_float4(a1.x * sc * g1.x, a1.y * sc * g1.y, a1.z * sc * g1.z, a1.w * sc * g1.w);
    __half2* h2 = reinterpret_cast<__half2*>(xnb16 + static_cast<size_t>(row) * ne);
    const __half2 p0 = __floats2half2_rn(o0.x, o0.y), p1 = __floats2half2_rn(o0.z, o0.w);
    const __half2 p2 = __floats2half2_rn(o1.x, o1.y), p3 = __floats2half2_rn(o1.z, o1.w);
    h2[threadIdx.x * 2] = p0;
    h2[threadIdx.x * 2 + 1] = p1;
    h2[512 + threadIdx.x * 2] = p2;
    h2[512 + threadIdx.x * 2 + 1] = p3;
}

__global__ void copy_h_in_kernel(float* __restrict__ dst, const float* __restrict__ hist,
                                 const int* __restrict__ meta, int n, int cap) {
    const int pos = meta[0];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = (pos > 0) ? hist[static_cast<size_t>((pos - 1) % cap) * n + i] : 0.0f;
}

__global__ void fill_hc_batched_kernel(float* __restrict__ res, const float* __restrict__ x, int M, int hc, int ne) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * ne) return;
    const int m = idx / ne, e = idx % ne;
    const float v = x[idx];
    for (int s = 0; s < hc; ++s) res[(static_cast<size_t>(m) * hc + s) * ne + e] = v;
}

__global__ void hc_prep_kernel(float* __restrict__ lo_out, float* __restrict__ inject_out,
                               const float* __restrict__ lo_inj, int M, int lr, int hc, float inv_hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int rows = lr + hc;
    if (idx >= M * rows) return;
    const int m = idx / rows, i = idx % rows;
    const float v = lo_inj[idx] * inv_hc;
    if (i < lr) lo_out[m * lr + i] = v / (1.0f + expf(-v));
    else inject_out[m * hc + (i - lr)] = v;
}

__global__ void mean_gate_batched_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                         float* __restrict__ mixed, int M, int hc, int ne) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * ne) return;
    const int m = idx / ne, e = idx % ne;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const size_t off = (static_cast<size_t>(m) * hc + s) * ne + e;
        acc += xn[off] / (1.0f + expf(-gate[off]));
    }
    mixed[idx] = acc / static_cast<float>(hc);
}

__global__ void hc_combine_batched_kernel(float* __restrict__ res, const float* __restrict__ cur,
                                          const float* __restrict__ inject, int M, int hc, int ne) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * ne) return;
    const int m = idx / ne, e = idx % ne;
    const float b = cur[idx];
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f / (1.0f + expf(-inject[m * hc + s]));
        res[(static_cast<size_t>(m) * hc + s) * ne + e] += b * w;
    }
}

__global__ void gdn_gates_batched_kernel(const float* __restrict__ ba, const float* __restrict__ dt,
                                         const float* __restrict__ sa, float* __restrict__ beta,
                                         float* __restrict__ gate, int M, int nv) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * nv) return;
    const int m = idx / nv, i = idx % nv;
    const float* b = ba + m * 2 * nv;
    beta[idx] = 1.0f / (1.0f + expf(-b[i]));
    const float x = b[nv + i] + dt[i];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    gate[idx] = sp * sa[i];
}

__global__ void gdn_conv_batched_kernel(const float* __restrict__ qkv, const float* __restrict__ cw,
                                        float* __restrict__ state, float* __restrict__ out, float* __restrict__ snap,
                                        int M, int conv_dim, int qkv_stride, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float* hist = state + static_cast<size_t>(c) * (K - 1);
    for (int m = 0; m < M; ++m) {
        if (snap) {
            float* sm = snap + static_cast<size_t>(m) * conv_dim * (K - 1) + static_cast<size_t>(c) * (K - 1);
            for (int k = 0; k < K - 1; ++k) sm[k] = hist[k];
        }
        float win[8];
        for (int k = 0; k < K - 1; ++k) win[k] = hist[k];
        win[K - 1] = qkv[static_cast<size_t>(m) * qkv_stride + c];
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += win[k] * cw[static_cast<size_t>(c) * K + k];
        out[static_cast<size_t>(m) * conv_dim + c] = siluf(acc);
        for (int k = 0; k < K - 1; ++k) hist[k] = win[k + 1];
    }
}

// Decode GDN: conv1d (q,k,v) + состояние + сразу L2-норма q/k (головы по 128) в одном ядре.
__global__ void __launch_bounds__(256) gdn_conv_l2_batched_kernel(const float* __restrict__ qkv,
                                                                   const float* __restrict__ cw,
                                                                   float* __restrict__ state,
                                                                   float* __restrict__ out, float* __restrict__ snap,
                                                                   int M, int conv_dim, int qkv_stride, int K,
                                                                   int norm_dim, int hd, float eps) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= conv_dim) return;
    float* hist = state + static_cast<size_t>(c) * (K - 1);
    const bool do_norm = (blockIdx.x * 256) < norm_dim;
    const int group = threadIdx.x >> 7;
    const int wg = (threadIdx.x >> 5) & 3;
    __shared__ float shpart[2][4];
    __shared__ float shscale[2];
    for (int m = 0; m < M; ++m) {
        if (snap) {
            float* sm = snap + static_cast<size_t>(m) * conv_dim * (K - 1) + static_cast<size_t>(c) * (K - 1);
            for (int k = 0; k < K - 1; ++k) sm[k] = hist[k];
        }
        float win[8];
        for (int k = 0; k < K - 1; ++k) win[k] = hist[k];
        win[K - 1] = qkv[static_cast<size_t>(m) * qkv_stride + c];
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += win[k] * cw[static_cast<size_t>(c) * K + k];
        float val = siluf(acc);
        if (do_norm) {
            float ss = val * val;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if ((threadIdx.x & 31) == 0) shpart[group][wg] = ss;
            __syncthreads();
            if (threadIdx.x == 0) {
                shscale[0] = rsqrtf(shpart[0][0] + shpart[0][1] + shpart[0][2] + shpart[0][3] + eps);
            } else if (threadIdx.x == 128) {
                shscale[1] = rsqrtf(shpart[1][0] + shpart[1][1] + shpart[1][2] + shpart[1][3] + eps);
            }
            __syncthreads();
            val *= shscale[group];
        }
        out[static_cast<size_t>(m) * conv_dim + c] = val;
        for (int k = 0; k < K - 1; ++k) hist[k] = win[k + 1];
        if (do_norm) __syncthreads();
    }
}

__global__ void l2norm_heads_batched_kernel(float* __restrict__ x, int hd, float eps, int row_stride) {
    __shared__ float sh[32];
    float* v = x + static_cast<size_t>(blockIdx.y) * row_stride + static_cast<size_t>(blockIdx.x) * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { float t = v[i]; ss += t * t; }
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) v[i] *= sc;
}

// Батчевый GDN state-шаг (512/1024 потока на голову: split-K по i на 8 групп, block=1024, grid=n_v_heads).
// Много варпов на SM (32 head-блоков × 32 варпа) — latency hiding; в snap[m] состояние ДО токена m.
__global__ void gdn_step_batched_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                        const float* __restrict__ v, const float* __restrict__ beta,
                                        const float* __restrict__ gate, float* __restrict__ state,
                                        float* __restrict__ snap, float* __restrict__ out, int M, int d_state,
                                        int head_v_dim, int n_v_heads, int n_k_heads, int conv_stride,
                                        int vec_stride) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float pd[2][128];
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;       // 0..255
    const int j = tid & 127;           // столбец j (0..127)
    const int g = tid >> 7;            // группа i (0..1), по 64 строки
    const int i0 = g * 64;
    const int kh = hv % n_k_heads;
    const size_t layer_state = static_cast<size_t>(n_v_heads) * d_state * head_v_dim;
    float* Mst = state + static_cast<size_t>(hv) * d_state * head_v_dim;
    for (int m = 0; m < M; ++m) {
        if (tid < d_state) {
            sk[tid] = k[static_cast<size_t>(m) * conv_stride + kh * d_state + tid];
            sq[tid] = q[static_cast<size_t>(m) * conv_stride + kh * d_state + tid];
        }
        __syncthreads();
        const float decay = expf(gate[m * n_v_heads + hv]);
        const float b = beta[m * n_v_heads + hv];
        float dk = 0.0f;
        for (int i = i0; i < i0 + 64; ++i) dk += Mst[static_cast<size_t>(i) * head_v_dim + j] * sk[i];
        pd[g][j] = dk;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) tot += pd[g2][j];
        const float delta = (v[static_cast<size_t>(m) * conv_stride + hv * head_v_dim + j] - tot * decay) * b;
        __syncthreads();
        float dq = 0.0f;
        float* sm = snap ? (snap + static_cast<size_t>(m) * layer_state + static_cast<size_t>(hv) * d_state * head_v_dim) : nullptr;
        for (int i = i0; i < i0 + 64; ++i) {
            float* cell = Mst + static_cast<size_t>(i) * head_v_dim + j;
            const float old = *cell;
            if (sm) sm[static_cast<size_t>(i) * head_v_dim + j] = old;
            const float val = old * decay + delta * sk[i];
            *cell = val;
            dq += val * sq[i];
        }
        pd[g][j] = dq;
        __syncthreads();
        if (g == 0) {
            float o = 0.0f;
#pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) o += pd[g2][j];
            out[static_cast<size_t>(m) * vec_stride + hv * head_v_dim + j] = o * rsqrtf(static_cast<float>(d_state));
        }
        __syncthreads();
    }
}

// GDN state-шаг v2: j-колонки разбиты на 4 блока по 32 колонки (grid 4×32=128 блоков — загрузка всех SM),
// 8 групп рядов i по d_state/8. Каждый столбец состояния независим, межблочных синков нет.
__global__ void __launch_bounds__(256) gdn_step_batched_v2_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ gate, float* __restrict__ state,
    float* __restrict__ snap, float* __restrict__ out, int M, int d_state, int head_v_dim, int n_v_heads,
    int n_k_heads, int conv_stride, int vec_stride) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float pd[8][32];
    __shared__ float delta_s[32];
    const int hv = blockIdx.y;
    const int j = blockIdx.x * 32 + (threadIdx.x & 31);
    const int tid = threadIdx.x;
    const int jj = tid & 31;
    const int g = tid >> 5;
    const int rows = d_state >> 3;
    const int i0 = g * rows;
    const int kh = hv % n_k_heads;
    const size_t layer_state = static_cast<size_t>(n_v_heads) * d_state * head_v_dim;
    float* Mst = state + static_cast<size_t>(hv) * d_state * head_v_dim;
    for (int m = 0; m < M; ++m) {
        if (tid < d_state) {
            sk[tid] = k[static_cast<size_t>(m) * conv_stride + kh * d_state + tid];
            sq[tid] = q[static_cast<size_t>(m) * conv_stride + kh * d_state + tid];
        }
        __syncthreads();
        const float decay = expf(gate[m * n_v_heads + hv]);
        const float b = beta[m * n_v_heads + hv];
        float dk = 0.0f;
        for (int i = i0; i < i0 + rows; ++i) dk += Mst[static_cast<size_t>(i) * head_v_dim + j] * sk[i];
        pd[g][jj] = dk;
        __syncthreads();
        if (g == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) tot += pd[g2][jj];
            delta_s[jj] = (v[static_cast<size_t>(m) * conv_stride + hv * head_v_dim + j] - tot * decay) * b;
        }
        __syncthreads();
        const float delta = delta_s[jj];
        float dq = 0.0f;
        float* sm = snap ? (snap + static_cast<size_t>(m) * layer_state + static_cast<size_t>(hv) * d_state * head_v_dim)
                         : nullptr;
        for (int i = i0; i < i0 + rows; ++i) {
            float* cell = Mst + static_cast<size_t>(i) * head_v_dim + j;
            const float old = *cell;
            if (sm) sm[static_cast<size_t>(i) * head_v_dim + j] = old;
            const float val = old * decay + delta * sk[i];
            *cell = val;
            dq += val * sq[i];
        }
        pd[g][jj] = dq;
        __syncthreads();
        if (g == 0) {
            float o = 0.0f;
#pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) o += pd[g2][jj];
            out[static_cast<size_t>(m) * vec_stride + hv * head_v_dim + j] = o * rsqrtf(static_cast<float>(d_state));
        }
    }
}

// GDN state-шаг v3: beta/alpha и decay считаются на месте из ba/dt/sa (без отдельного gates-ядра).
__global__ void __launch_bounds__(256) gdn_step_batched_v3_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ ba, const float* __restrict__ dt, const float* __restrict__ sa,
    float* __restrict__ state, float* __restrict__ snap, float* __restrict__ out, int M, int d_state,
    int head_v_dim, int n_v_heads, int n_k_heads, int conv_stride, int vec_stride) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float pd[8][32];
    __shared__ float delta_s[32];
    const int hv = blockIdx.y;
    const int j = blockIdx.x * 32 + (threadIdx.x & 31);
    const int tid = threadIdx.x;
    const int jj = tid & 31;
    const int g = tid >> 5;
    const int rows = d_state >> 3;
    const int i0 = g * rows;
    const int kh = hv % n_k_heads;
    const size_t layer_state = static_cast<size_t>(n_v_heads) * d_state * head_v_dim;
    float* Mst = state + static_cast<size_t>(hv) * d_state * head_v_dim;
    for (int m = 0; m < M; ++m) {
        if (tid < d_state) {
            sk[tid] = k[static_cast<size_t>(m) * conv_stride + kh * d_state + tid];
            sq[tid] = q[static_cast<size_t>(m) * conv_stride + kh * d_state + tid];
        }
        __syncthreads();
        const float* bal = ba + static_cast<size_t>(m) * 2 * n_v_heads;
        const float b = 1.0f / (1.0f + expf(-bal[hv]));
        const float gx = bal[n_v_heads + hv] + dt[hv];
        const float sp = (gx > 20.0f) ? gx : log1pf(expf(gx));
        const float decay = expf(sp * sa[hv]);
        float dk = 0.0f;
        for (int i = i0; i < i0 + rows; ++i) dk += Mst[static_cast<size_t>(i) * head_v_dim + j] * sk[i];
        pd[g][jj] = dk;
        __syncthreads();
        if (g == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) tot += pd[g2][jj];
            delta_s[jj] = (v[static_cast<size_t>(m) * conv_stride + hv * head_v_dim + j] - tot * decay) * b;
        }
        __syncthreads();
        const float delta = delta_s[jj];
        float dq = 0.0f;
        float* sm = snap ? (snap + static_cast<size_t>(m) * layer_state + static_cast<size_t>(hv) * d_state * head_v_dim)
                         : nullptr;
        for (int i = i0; i < i0 + rows; ++i) {
            float* cell = Mst + static_cast<size_t>(i) * head_v_dim + j;
            const float old = *cell;
            if (sm) sm[static_cast<size_t>(i) * head_v_dim + j] = old;
            const float val = old * decay + delta * sk[i];
            *cell = val;
            dq += val * sq[i];
        }
        pd[g][jj] = dq;
        __syncthreads();
        if (g == 0) {
            float o = 0.0f;
#pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) o += pd[g2][jj];
            out[static_cast<size_t>(m) * vec_stride + hv * head_v_dim + j] = o * rsqrtf(static_cast<float>(d_state));
        }
    }
}

__global__ void gated_norm_batched_kernel(const float* __restrict__ core, const float* __restrict__ z,
                                          const float* __restrict__ w, float* __restrict__ out, int d, float eps,
                                          int use_sigmoid, int core_stride, int z_stride) {
    __shared__ float sh[32];
    const int m = blockIdx.y;
    const int hh = blockIdx.x;
    const float* c = core + static_cast<size_t>(m) * core_stride + static_cast<size_t>(hh) * d;
    const float* zz = z + static_cast<size_t>(m) * z_stride + static_cast<size_t>(hh) * d;
    float* o = out + static_cast<size_t>(m) * core_stride + static_cast<size_t>(hh) * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { float t = c[i]; ss += t * t; }
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float g = zz[i];
        const float a = use_sigmoid ? 1.0f / (1.0f + expf(-g)) : siluf(g);
        o[i] = c[i] * sc * w[i] * a;
    }
}

__global__ void store_pos_batched_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                         const int* __restrict__ posdev, int M, int n) {
    const int pos0 = posdev[0];
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[static_cast<size_t>(pos0 + m) * n + i] = src[static_cast<size_t>(m) * n + i];
}

__global__ void store_pos_ring_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                      const int* __restrict__ posdev, int M, int n, int cap) {
    const int pos0 = posdev[0];
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int slot = (pos0 + m) % cap;
    dst[static_cast<size_t>(slot) * n + i] = src[static_cast<size_t>(m) * n + i];
}

__global__ void store_at_pos_ring_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                         const int* __restrict__ meta, int n, int cap) {
    const int pos = meta[0];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int slot = pos % cap;
    dst[static_cast<size_t>(slot) * n + i] = src[i];
}

__global__ void store_kvq4_kernel(const float* __restrict__ src, uint8_t* __restrict__ q, __half* __restrict__ s,
                                  const int* __restrict__ posdev, int M, int kv_dim, int qbits) {
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int nblk = kv_dim >> 5;
    const int m = blockIdx.y;
    if (blk >= nblk) return;
    const int pos = posdev[0] + m;
    const float v = src[static_cast<size_t>(m) * kv_dim + blk * 32 + lane];
    kvq_quant_warp(v, q, s, qbits, pos, blk * 32, kv_dim);
}

// KV streaming: запись нового токена всегда в host-копию (row=pos), и в VRAM-слот, если блок резидентен.
__global__ void store_kvq4_stream_kernel(const float* __restrict__ src, uint8_t* __restrict__ q_slot,
                                         __half* __restrict__ s_slot, uint8_t* __restrict__ q_host,
                                         __half* __restrict__ s_host, const int* __restrict__ pt,
                                         const int* __restrict__ posdev, int M, int kv_dim, int qbits) {
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int nblk = kv_dim >> 5;
    const int m = blockIdx.y;
    if (blk >= nblk) return;
    const int pos = posdev[0] + m;
    const float v = src[static_cast<size_t>(m) * kv_dim + blk * 32 + lane];
    const int slot = pt[pos >> 2];
    const int row1 = (slot >= 0) ? (slot * 4 + (pos & 3)) : -1;
    kvq_quant_warp_dual(v, q_host, s_host, pos, q_slot, s_slot, row1, qbits, blk * 32, kv_dim);
}

__device__ __forceinline__ void kv_copy16(void* dst, const void* src, int bytes, int tid, int nthreads) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    const int n16 = bytes >> 4;
    for (int i = tid; i < n16; i += nthreads) d[i] = s[i];
}

// Residency resolve (одна выборка / батч строк): помечает используемые слоты epoch'ом, забирает
// отсутствующие блоки (page_table -1 -> -2), выбирает жертвы CLOCK-проходом (не трогая используемые
// этим вызовом) и обновляет page_table.
__global__ void __launch_bounds__(1024) kv_stream_resolve_kernel(
    int32_t* __restrict__ pt, int32_t* __restrict__ slot_block, int32_t* __restrict__ slot_stamp,
    int32_t* __restrict__ miss_block, int32_t* __restrict__ miss_slot, int32_t* __restrict__ ctl,
    int n_slots, const int* __restrict__ cells, const int* __restrict__ ncells, int n_rows, int cell_stride) {
    __shared__ int s_epoch;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int ep = ctl[0] + 1;
        if (ep <= 0) ep = 1;
        ctl[0] = ep;
        ctl[2] = 0;
        ctl[3] = 0;
        s_epoch = ep;
    }
    __syncthreads();
    const int epoch = s_epoch;
    for (int r = 0; r < n_rows; ++r) {
        const int nc = ncells[r];
        const int* crow = cells + static_cast<size_t>(r) * cell_stride;
        for (int i = tid; i < nc; i += blockDim.x) {
            const int b = crow[i] >> 2;
            const int v = atomicCAS(&pt[b], -1, -2);
            if (v == -1) {
                const int idx = atomicAdd(&ctl[2], 1);
                if (idx < n_slots) miss_block[idx] = b;
                else atomicAdd(&ctl[3], 1);
            } else if (v >= 0) {
                slot_stamp[v] = epoch;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int nmiss = ctl[2];
        if (nmiss > n_slots) nmiss = n_slots;
        int hand = ctl[1];
        if (hand < 0 || hand >= n_slots) hand = 0;
        for (int j = 0; j < nmiss; ++j) {
            const int b = miss_block[j];
            int guard = 0;
            while (slot_stamp[hand] == epoch && guard < n_slots) {
                ++hand;
                if (hand >= n_slots) hand = 0;
                ++guard;
            }
            if (guard >= n_slots) {
                ctl[3] = ctl[3] + 1;
                nmiss = j;
                break;
            }
            const int victim = hand;
            hand = (hand + 1 >= n_slots) ? 0 : hand + 1;
            const int old = slot_block[victim];
            if (old >= 0) pt[old] = -1;
            slot_block[victim] = b;
            slot_stamp[victim] = epoch;
            miss_slot[j] = victim;
            pt[b] = victim;
        }
        ctl[1] = hand;
        ctl[2] = nmiss;
        ctl[4] = ctl[4] + nmiss;
        ctl[5] = ctl[5] + 1;
    }
}

// Копирование промахнувшихся блоков host -> VRAM слоты (zero-copy чтение pinned host памяти).
__global__ void __launch_bounds__(256) kv_stream_copy_kernel(
    const uint8_t* __restrict__ hkq, const uint8_t* __restrict__ hvq,
    const __half* __restrict__ hks, const __half* __restrict__ hvs,
    uint8_t* __restrict__ kq, uint8_t* __restrict__ vq, __half* __restrict__ ks, __half* __restrict__ vs,
    const int32_t* __restrict__ miss_block, const int32_t* __restrict__ miss_slot, const int32_t* __restrict__ ctl,
    int kv_dim, int qbits) {
    const int nmiss = ctl[2];
    const int rowb = (qbits == 8) ? kv_dim : (kv_dim >> 1);
    const int nblk = kv_dim >> 5;
    const int kbytes = 4 * rowb;
    const int sbytes = 4 * nblk * 2;
    const int tid = threadIdx.x;
    for (int j = blockIdx.x; j < nmiss; j += gridDim.x) {
        const int b = miss_block[j];
        const int slot = miss_slot[j];
        kv_copy16(kq + static_cast<size_t>(slot) * kbytes, hkq + static_cast<size_t>(b) * kbytes, kbytes, tid, 256);
        kv_copy16(ks + static_cast<size_t>(slot) * 4 * nblk, hks + static_cast<size_t>(b) * 4 * nblk, sbytes, tid, 256);
        kv_copy16(vq + static_cast<size_t>(slot) * kbytes, hvq + static_cast<size_t>(b) * kbytes, kbytes, tid, 256);
        kv_copy16(vs + static_cast<size_t>(slot) * 4 * nblk, hvs + static_cast<size_t>(b) * 4 * nblk, sbytes, tid, 256);
    }
}

__global__ void pool_update_batched_kernel(const float* __restrict__ raw, const float* __restrict__ knorm_w,
                                           float* __restrict__ pool, const int* __restrict__ posdev, int M, int ratio,
                                           int idx_dim, float eps, int n_rot, float freq_base, int ring_cap) {
    __shared__ float sh[32];
    const int pos0 = posdev[0];
    const int i = threadIdx.x;
    for (int m = 0; m < M; ++m) {
        const int pos = pos0 + m;
        if ((pos + 1) % ratio != 0) continue;
        const int pc = (pos + 1) / ratio - 1;
        const int start = pos - (ratio - 1);
        float avg = 0.0f;
        for (int t = 0; t < ratio; ++t) avg += raw[static_cast<size_t>((start + t) % ring_cap) * idx_dim + i];
        avg /= static_cast<float>(ratio);
        const float ss = block_sum_d(avg * avg, sh);
        const float sc = rsqrtf(ss / static_cast<float>(idx_dim) + eps);
        float* out = pool + static_cast<size_t>(pc) * idx_dim;
        out[i] = avg * sc * knorm_w[i];
        __syncthreads();
        if (i < n_rot / 2) {
            const float theta = static_cast<float>(start) * powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
            const float c = cosf(theta), s = sinf(theta);
            const float a = out[i], b = out[i + n_rot / 2];
            out[i] = a * c - b * s;
            out[i + n_rot / 2] = a * s + b * c;
        }
        __syncthreads();
    }
}

__global__ void head_rmsnorm_batched_kernel(float* __restrict__ x, const float* __restrict__ w, int hd, float eps,
                                            int row_stride) {
    __shared__ float sh[32];
    float* v = x + static_cast<size_t>(blockIdx.y) * row_stride + static_cast<size_t>(blockIdx.x) * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { float t = v[i]; ss += t * t; }
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(hd) + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) v[i] = v[i] * sc * w[i];
}

__global__ void rope_batched_kernel(float* __restrict__ x, int head_dim, int n_rot, const int* __restrict__ posdev,
                                    float freq_base) {
    const int i = threadIdx.x;
    const int half = n_rot / 2;
    if (i >= half) return;
    const int m = blockIdx.y;
    const float pos = static_cast<float>(posdev[0] + m);
    float* v = x + (static_cast<size_t>(m) * gridDim.x + blockIdx.x) * head_dim;
    const float theta = pos * powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
    const float c = cosf(theta), s = sinf(theta);
    const float a = v[i], b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
}

__global__ void idx_score_batched_kernel(const float* __restrict__ iq, const float* __restrict__ pools,
                                         float* __restrict__ scores, const int* __restrict__ posdev, int M, int ratio,
                                         int idx_h, int idx_dim, int score_stride, int m_base = 0) {
    // 1 варп на голову индексера (idx_h=4 при blockDim=128); 1 синк-проход на пул.
    __shared__ float sh[8];
    const int m = m_base + blockIdx.y;
    const int i = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;
    const int pos = posdev[0] + m;
    const int n_pool = (pos + 1) / ratio;
    const float* iqm = iq + static_cast<size_t>(m) * idx_h * idx_dim;
    for (int p = blockIdx.x; p < n_pool; p += gridDim.x) {
        const float* pk = pools + static_cast<size_t>(p) * idx_dim;
        if (warp < idx_h) {
            const float* qh = iqm + static_cast<size_t>(warp) * idx_dim;
            float v = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) v = fmaf(qh[d], pk[d], v);
            v = warp_sum_d(v);
            if (lane == 0) sh[warp] = v;
        }
        __syncthreads();
        if (i == 0) {
            float sc = 0.0f;
            for (int hh = 0; hh < idx_h; ++hh)
                if (sh[hh] > 0.0f) sc += sh[hh];
            scores[static_cast<size_t>(m) * score_stride + p] = sc * rsqrtf(static_cast<float>(idx_dim));
        }
        __syncthreads();
    }
}

// Свёртка 4 голов indexer'а по 32 лейнам: 9 shuffle вместо 20 (схема scatter сохраняет порядок
// сложений warp_sum: xor16/xor8 оставляют по одной голове на лан, xor4/2/1, затем сбор голов на lane0).
__device__ __forceinline__ float score4_relu_reduce(float v0, float v1, float v2, float v3, int lane) {
    const bool low = (lane < 16);
    const float send0 = low ? v2 : v0;
    const float send1 = low ? v3 : v1;
    const float r0 = __shfl_xor_sync(0xffffffffu, send0, 16);
    const float r1 = __shfl_xor_sync(0xffffffffu, send1, 16);
    float a = low ? (v0 + r0) : (v2 + r0);
    float b = low ? (v1 + r1) : (v3 + r1);
    const bool keep_first = (lane & 8) == 0;
    const float send = keep_first ? b : a;
    const float r = __shfl_xor_sync(0xffffffffu, send, 8);
    float x;
    if (keep_first) { a += r; x = a; } else { b += r; x = b; }
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    const float h0 = __shfl_sync(0xffffffffu, x, 0);
    const float h1 = __shfl_sync(0xffffffffu, x, 8);
    const float h2 = __shfl_sync(0xffffffffu, x, 16);
    const float h3 = __shfl_sync(0xffffffffu, x, 24);
    float sc = 0.0f;
    if (h0 > 0.0f) sc += h0;
    if (h1 > 0.0f) sc += h1;
    if (h2 > 0.0f) sc += h2;
    if (h3 > 0.0f) sc += h3;
    return sc;
}

__device__ __forceinline__ float score4_q(const float qreg[4][4], float p0, float p1, float p2, float p3,
                                          int idx_h, int lane) {
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (idx_h > 0) { float a = 0.0f; a = fmaf(qreg[0][0], p0, a); a = fmaf(qreg[0][1], p1, a); a = fmaf(qreg[0][2], p2, a); a = fmaf(qreg[0][3], p3, a); v0 = a; }
    if (idx_h > 1) { float a = 0.0f; a = fmaf(qreg[1][0], p0, a); a = fmaf(qreg[1][1], p1, a); a = fmaf(qreg[1][2], p2, a); a = fmaf(qreg[1][3], p3, a); v1 = a; }
    if (idx_h > 2) { float a = 0.0f; a = fmaf(qreg[2][0], p0, a); a = fmaf(qreg[2][1], p1, a); a = fmaf(qreg[2][2], p2, a); a = fmaf(qreg[2][3], p3, a); v2 = a; }
    if (idx_h > 3) { float a = 0.0f; a = fmaf(qreg[3][0], p0, a); a = fmaf(qreg[3][1], p1, a); a = fmaf(qreg[3][2], p2, a); a = fmaf(qreg[3][3], p3, a); v3 = a; }
    return score4_relu_reduce(v0, v1, v2, v3, lane);
}

// Выбор ячеек QSA для M токенов: блок на токен; пишет cells[m][...] и ncells[m].
__global__ void idx_score_warp_kernel(const float* __restrict__ iq, const float* __restrict__ pools,
                                      float* __restrict__ scores, const int* __restrict__ posdev, int m_base,
                                      int ratio, int idx_h, int idx_dim, int score_stride) {
    // 1 блок (4 варпа) на токен; каждый варп обрабатывает пулы p = warp; p < n_pool; p += 4.
    // Арифметика бит-в-бит как в idx_score_batched_kernel: lane накапливает d = lane + 32*j, затем
    // warp_sum (xor 16..1) по каждой голове, relu-сумма по головам в порядке 0..idx_h-1.
    const int m = m_base + blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = posdev[0] + m;
    const int n_pool = (pos + 1) / ratio;
    const float* iqm = iq + static_cast<size_t>(m) * idx_h * idx_dim;
    float qreg[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            qreg[h][j] = (h < idx_h && lane + 32 * j < idx_dim) ? iqm[h * idx_dim + lane + 32 * j] : 0.0f;
    }
    const float rsqrt_d = rsqrtf(static_cast<float>(idx_dim));
    const int nwarps = blockDim.x >> 5;
    for (int p = blockIdx.x * nwarps + warp; p < n_pool; p += gridDim.x * nwarps) {
        const float* pk = pools + static_cast<size_t>(p) * idx_dim;
        float pv[4];
        pv[0] = pk[lane];
        pv[1] = pk[lane + 32];
        pv[2] = pk[lane + 64];
        pv[3] = pk[lane + 96];
        const float sc = score4_q(qreg, pv[0], pv[1], pv[2], pv[3], idx_h, lane);
        if (lane == 0) scores[static_cast<size_t>(m) * score_stride + p] = sc * rsqrt_d;
    }
}

__global__ void idx_score_sub_kernel(const float* __restrict__ iq_local,
                                      const float* __restrict__ pools, float* __restrict__ scores_local,
                                      int pos0, int rows, int ratio, int idx_h, int idx_dim, int score_stride) {
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = pos0 + r;
    const int n_pool = (pos + 1) / ratio;
    const float* iqm = iq_local + static_cast<size_t>(r) * idx_h * idx_dim;
    float qreg[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            qreg[h][j] = (h < idx_h && d < idx_dim) ? iqm[h * idx_dim + d] : 0.0f;
        }
    }
    const float rsqrt_d = rsqrtf(static_cast<float>(idx_dim));
    const int nwarps = blockDim.x >> 5;
    for (int p = blockIdx.x * nwarps + warp; p < n_pool; p += gridDim.x * nwarps) {
        const float* pk = pools + static_cast<size_t>(p) * idx_dim;
        const float p0v = pk[lane], p1v = pk[lane + 32], p2v = pk[lane + 64], p3v = pk[lane + 96];
        const float sc = score4_q(qreg, p0v, p1v, p2v, p3v, idx_h, lane);
        if (lane == 0) scores_local[static_cast<size_t>(r) * score_stride + p] = sc * rsqrt_d;
    }
}

__global__ void __launch_bounds__(256) idx_score_blk_kernel(
    const float* __restrict__ iq, const float* __restrict__ pools, float* __restrict__ scores,
    const int* __restrict__ posdev, int m_base, int n_rows, int ratio, int idx_h, int idx_dim, int score_stride) {
    // Блок: 8 токенов (по варпу), пулы тайлами по 32 в shared (переиспользуются 8 токенами, 16 КБ).
    __shared__ float psh[32][128];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    const int m = m_base + row;
    const bool valid = row < n_rows;
    const int pos = valid ? (posdev[0] + m) : 0;
    const int n_pool = valid ? ((pos + 1) / ratio) : 0;
    const int max_pos = posdev[0] + m_base + min(n_rows - 1, blockIdx.y * 8 + 7);
    const int max_pool = (max_pos + 1) / ratio;
    const float rsqrt_d = rsqrtf(static_cast<float>(idx_dim));
    float qreg[4][4];
    const float* iqm = iq + static_cast<size_t>(m) * idx_h * idx_dim;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            qreg[h][j] = (valid && h < idx_h && lane + 32 * j < idx_dim) ? iqm[h * idx_dim + lane + 32 * j] : 0.0f;
    }
    for (int p0 = 0; p0 < max_pool; p0 += 64) {
        const int cnt = min(64, max_pool - p0);
        for (int i = threadIdx.x; i < cnt * 32; i += 256) {
            const int r = i >> 5, c4 = i & 31;   // 32 float4 на строку 128
            *reinterpret_cast<float4*>(&psh[r][c4 * 4]) =
                reinterpret_cast<const float4*>(pools + static_cast<size_t>(p0 + r) * idx_dim)[c4];
        }
        __syncthreads();
        if (valid) {
            for (int j = 0; j < cnt; ++j) {
                const int p = p0 + j;
                if (p >= n_pool) break;
                float pv[4];
                pv[0] = psh[j][lane];
                pv[1] = psh[j][lane + 32];
                pv[2] = psh[j][lane + 64];
                pv[3] = psh[j][lane + 96];
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    if (h < idx_h) {
                        float a = 0.0f;
#pragma unroll
                        for (int k = 0; k < 4; ++k) a = fmaf(qreg[h][k], pv[k], a);
                        v[h] = a;
                    }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                    for (int h = 0; h < 4; ++h)
                        v[h] += __shfl_xor_sync(0xffffffffu, v[h], o);
                }
                if (lane == 0) {
                    float sc = 0.0f;
#pragma unroll
                    for (int h = 0; h < 4; ++h)
                        if (h < idx_h && v[h] > 0.0f) sc += v[h];
                    scores[static_cast<size_t>(m) * score_stride + p] = sc * rsqrt_d;
                }
            }
        }
        __syncthreads();
    }
}

// Prefill-скоринг indexer: 8 строк/блок, пулы тайлами 64 в shared (переиспользуются 8 строками),
// blockIdx.x делит тайлы пулов между блоками для параллелизма. idx_dim == 128.
__global__ void __launch_bounds__(256) idx_score_tile_kernel(
    const float* __restrict__ iq, const float* __restrict__ pools, float* __restrict__ scores,
    int pos_base, int rows, int ratio, int idx_h, int idx_dim, int score_stride) {
    __shared__ float psh[64][128];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    const bool valid = row < rows;
    const int pos = valid ? (pos_base + row) : 0;
    const int n_pool = valid ? ((pos + 1) / ratio) : 0;
    const int max_row = min(rows - 1, blockIdx.y * 8 + 7);
    const int max_pool = (pos_base + max_row + 1) / ratio;
    const float rsqrt_d = rsqrtf(static_cast<float>(idx_dim));
    float qreg[4][4];
    const float* iqm = iq + static_cast<size_t>(row) * idx_h * idx_dim;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            qreg[h][j] = (valid && h < idx_h && lane + 32 * j < idx_dim) ? iqm[h * idx_dim + lane + 32 * j] : 0.0f;
    }
    for (int p0 = blockIdx.x * 32; p0 < max_pool; p0 += gridDim.x * 32) {
        const int cnt = min(32, max_pool - p0);
        for (int i = threadIdx.x; i < cnt * 32; i += 256) {
            const int r = i >> 5, c4 = i & 31;
            *reinterpret_cast<float4*>(&psh[r][c4 * 4]) =
                reinterpret_cast<const float4*>(pools + static_cast<size_t>(p0 + r) * idx_dim)[c4];
        }
        __syncthreads();
        if (valid) {
            for (int j = 0; j < cnt; ++j) {
                const int p = p0 + j;
                if (p >= n_pool) break;
                float pv[4];
                pv[0] = psh[j][lane];
                pv[1] = psh[j][lane + 32];
                pv[2] = psh[j][lane + 64];
                pv[3] = psh[j][lane + 96];
                const float sc = score4_q(qreg, pv[0], pv[1], pv[2], pv[3], idx_h, lane);
                if (lane == 0) scores[static_cast<size_t>(row) * score_stride + p] = sc * rsqrt_d;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128) idx_score_warp2_kernel(
    const float* __restrict__ iq, const float* __restrict__ pools, float* __restrict__ scores,
    const int* __restrict__ posdev, int m_base, int n_rows, int ratio, int idx_h, int idx_dim, int score_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowA = blockIdx.y * 2;
    const int mA = m_base + rowA;
    const bool validA = rowA < n_rows;
    const bool validB = (rowA + 1) < n_rows;
    const int mB = mA + 1;
    const int posA = validA ? (posdev[0] + mA) : 0;
    const int posB = validB ? (posdev[0] + mB) : 0;
    const int nA = validA ? ((posA + 1) / ratio) : 0;
    const int nB = validB ? ((posB + 1) / ratio) : 0;
    const int nmax = (nA > nB) ? nA : nB;
    const float rsqrt_d = rsqrtf(static_cast<float>(idx_dim));
    float qA[4][4], qB[4][4];
    const float* iqA = iq + static_cast<size_t>(mA) * idx_h * idx_dim;
    const float* iqB = iq + static_cast<size_t>(mB) * idx_h * idx_dim;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            qA[h][j] = (validA && h < idx_h && d < idx_dim) ? iqA[h * idx_dim + d] : 0.0f;
            qB[h][j] = (validB && h < idx_h && d < idx_dim) ? iqB[h * idx_dim + d] : 0.0f;
        }
    }
    const int nwarps = blockDim.x >> 5;
    for (int p = blockIdx.x * nwarps + warp; p < nmax; p += gridDim.x * nwarps) {
        const float* pk = pools + static_cast<size_t>(p) * idx_dim;
        const float p0 = pk[lane], p1 = pk[lane + 32], p2 = pk[lane + 64], p3 = pk[lane + 96];
        if (p < nA) {
            const float sc = score4_q(qA, p0, p1, p2, p3, idx_h, lane);
            if (lane == 0) scores[static_cast<size_t>(mA) * score_stride + p] = sc * rsqrt_d;
        }
        if (p < nB) {
            const float sc = score4_q(qB, p0, p1, p2, p3, idx_h, lane);
            if (lane == 0) scores[static_cast<size_t>(mB) * score_stride + p] = sc * rsqrt_d;
        }
    }
}

__global__ void qsa_select_batched_kernel(const float* __restrict__ scores, int* __restrict__ cells,
                                          int* __restrict__ ncells, const int* __restrict__ posdev,
                                          int pos_offset, int score_row_base, int token_row_base, int ratio,
                                          int top_k, int max_ctx, int score_stride, int max_cells) {
    __shared__ unsigned int hist[256];
    __shared__ int s_red[17];
    __shared__ int warp_sums[16];
    __shared__ int sel_pool[520];
    const int row = blockIdx.x;
    const int token = token_row_base + row;
    const int score_row = score_row_base + row;
    const int pos = posdev[0] + pos_offset + row;
    const int n_tokens = pos + 1;
    const int n_pool = n_tokens / ratio;
    const int cap = top_k / ratio;
    const int t = threadIdx.x;
    int* cells_m = cells + static_cast<size_t>(token) * max_cells;
    if (n_pool <= cap) {
        for (int i = t; i < n_tokens; i += blockDim.x) cells_m[i] = i;
        if (t == 0) ncells[token] = n_tokens;
        return;
    }
    const float* sc_m = scores + static_cast<size_t>(score_row) * score_stride;
    auto block_sum = [&](int v) -> int {
        __syncthreads();
        const int lane = t & 31, wid = t >> 5;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) s_red[wid] = v;
        __syncthreads();
        if (wid == 0) {
            int wv = (lane < 16) ? s_red[lane] : 0;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) wv += __shfl_down_sync(0xffffffffu, wv, o);
            if (lane == 0) s_red[16] = wv;
        }
        __syncthreads();
        const int r = s_red[16];
        __syncthreads();
        return r;
    };
    uint32_t prefix = 0;
    int remaining = cap;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = t; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = t; i < n_pool; i += blockDim.x) {
            const uint32_t key = __float_as_uint(sc_m[i]);
            if (pass == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8))) {
                const uint32_t d = (key >> shift) & 255u;
                atomicAdd(&hist[d], 1);
            }
        }
        __syncthreads();
        if (t == 0) {
            int acc = 0, chosen = 0;
            for (int d = 255; d >= 0; --d) {
                if (acc + static_cast<int>(hist[d]) >= remaining) { chosen = d; break; }
                acc += static_cast<int>(hist[d]);
            }
            hist[0] = static_cast<unsigned int>(chosen);
            hist[1] = static_cast<unsigned int>(remaining - acc);
        }
        __syncthreads();
        const uint32_t dig = hist[0];
        remaining = static_cast<int>(hist[1]);
        prefix |= dig << shift;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    int cgt = 0, ceq = 0;
    for (int i = t; i < n_pool; i += blockDim.x) {
        const uint32_t key = __float_as_uint(sc_m[i]);
        if (key > thr) cgt++;
        else if (key == thr) ceq++;
    }
    cgt = block_sum(cgt);
    ceq = block_sum(ceq);
    const int need = cap - cgt;
    int id_thr = n_pool;
    if (ceq > need) {
        int lo = 0, hi = n_pool - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            int cnt = 0;
            for (int i = t; i < n_pool; i += blockDim.x)
                if (i <= mid && __float_as_uint(sc_m[i]) == thr) cnt++;
            const int tot = block_sum(cnt);
            if (tot >= need) hi = mid;
            else lo = mid + 1;
        }
        id_thr = lo;
    }
    const int wid = t >> 5, lane = t & 31;
    int running = 0;
    for (int base = 0; base < n_pool; base += blockDim.x) {
        const int i = base + t;
        int pred = 0;
        if (i < n_pool) {
            const uint32_t key = __float_as_uint(sc_m[i]);
            pred = (key > thr || (key == thr && i <= id_thr)) ? 1 : 0;
        }
        int v = pred;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += n;
        }
        if (lane == 31) warp_sums[wid] = v;
        __syncthreads();
        if (wid == 0) {
            int wv = (lane < 16) ? warp_sums[lane] : 0;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += n;
            }
            if (lane < 16) warp_sums[lane] = wv;
        }
        __syncthreads();
        const int off = running + (v - pred) + (wid > 0 ? warp_sums[wid - 1] : 0);
        if (pred && off < 520) sel_pool[off] = i;
        running += warp_sums[15];
        __syncthreads();
    }
    if (t < running) {
        const int p = sel_pool[t];
        for (int r = 0; r < ratio; ++r) cells_m[t * ratio + r] = p * ratio + r;
    }
    const int tail = n_tokens - n_pool * ratio;
    for (int q = t; q < tail; q += blockDim.x) cells_m[running * ratio + q] = n_pool * ratio + q;
    if (t == 0) ncells[token] = running * ratio + tail;
}

__global__ void attn_scores_m_kernel(const float* __restrict__ q, const float* __restrict__ kcache,
                                     const int* __restrict__ cells, int n_cells, float* __restrict__ scores,
                                     int n_heads, int n_kv, int hd, int kv_dim, float scale) {
    const int hh = blockIdx.x;
    const int warp_in = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = hh / (n_heads / n_kv);
    const float* qh = q + static_cast<size_t>(hh) * hd;
    for (int ci = blockIdx.y * warps_per_block + warp_in; ci < n_cells; ci += gridDim.y * warps_per_block) {
        const int cell = cells[ci];
        const float* kh = kcache + static_cast<size_t>(cell) * kv_dim + kvh * hd;
        float dot = 0.0f;
        for (int i = lane; i < hd; i += 32) dot += qh[i] * kh[i];
        dot = warp_sum_d(dot);
        if (lane == 0) scores[static_cast<size_t>(hh) * n_cells + ci] = dot * scale;
    }
}

__global__ void softmax_m_kernel(float* __restrict__ scores, int n_cells) {
    __shared__ float sh[32];
    float* s = scores + static_cast<size_t>(blockIdx.x) * n_cells;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) mx = fmaxf(mx, s[i]);
    mx = block_max_d(mx, sh);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) { const float e = expf(s[i] - mx); s[i] = e; sum += e; }
    sum = block_sum_d(sum, sh);
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) s[i] /= sum;
}

__global__ void attn_accum_m_kernel(const float* __restrict__ probs, const float* __restrict__ vcache,
                                    const int* __restrict__ cells, int n_cells, const float* __restrict__ gate,
                                    float* __restrict__ attn, int n_heads, int n_kv, int hd, int kv_dim) {
    const int hh = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= hd) return;
    const int kvh = hh / (n_heads / n_kv);
    const float* p = probs + static_cast<size_t>(hh) * n_cells;
    float acc = 0.0f;
    for (int ci = 0; ci < n_cells; ++ci) {
        const int cell = cells[ci];
        acc += p[ci] * vcache[static_cast<size_t>(cell) * kv_dim + kvh * hd + d];
    }
    const float g = gate[hh * hd + d];
    attn[hh * hd + d] = acc / (1.0f + expf(-g));
}

// Батчевое внимание целиком (без синка ncells на хост): grid (nh, M, 16) для скоров и (nh, M) для softmax/accum.
__global__ void attn_scores_all_kernel(const float* __restrict__ q, const float* __restrict__ kcache,
                                       const int* __restrict__ cells, const int* __restrict__ ncells,
                                       float* __restrict__ scores, int n_heads, int n_kv, int hd, int kv_dim,
                                       float scale, int q_dim, int max_cells) {
    const int m = blockIdx.y;
    const int hh = blockIdx.x;
    const int n_cells = ncells[m];
    const int warp_in = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = hh / (n_heads / n_kv);
    const float* qh = q + static_cast<size_t>(m) * q_dim + static_cast<size_t>(hh) * hd;
    const int* cells_m = cells + static_cast<size_t>(m) * max_cells;
    float* sc_row = scores + (static_cast<size_t>(m) * n_heads + hh) * max_cells;
    for (int ci = blockIdx.z * warps_per_block + warp_in; ci < n_cells; ci += gridDim.z * warps_per_block) {
        const int cell = cells_m[ci];
        const float* kh = kcache + static_cast<size_t>(cell) * kv_dim + kvh * hd;
        float dot = 0.0f;
        for (int i = lane; i < hd; i += 32) dot += qh[i] * kh[i];
        dot = warp_sum_d(dot);
        if (lane == 0) sc_row[ci] = dot * scale;
    }
}

__global__ void softmax_all_kernel(float* __restrict__ scores, const int* __restrict__ ncells, int n_heads,
                                   int max_cells) {
    __shared__ float sh[32];
    const int m = blockIdx.y;
    const int n_cells = ncells[m];
    float* s = scores + (static_cast<size_t>(m) * n_heads + blockIdx.x) * max_cells;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) mx = fmaxf(mx, s[i]);
    mx = block_max_d(mx, sh);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) { const float e = expf(s[i] - mx); s[i] = e; sum += e; }
    sum = block_sum_d(sum, sh);
    for (int i = threadIdx.x; i < n_cells; i += blockDim.x) s[i] /= sum;
}

__global__ void attn_accum_all_kernel(const float* __restrict__ probs, const float* __restrict__ vcache,
                                      const int* __restrict__ cells, const int* __restrict__ ncells,
                                      const float* __restrict__ gate, float* __restrict__ attn, int n_heads, int n_kv,
                                      int hd, int kv_dim, int q_dim, int max_cells) {
    const int m = blockIdx.y;
    const int hh = blockIdx.x;
    const int n_cells = ncells[m];
    const int d = threadIdx.x;
    if (d >= hd) return;
    const int kvh = hh / (n_heads / n_kv);
    const int* cells_m = cells + static_cast<size_t>(m) * max_cells;
    const float* p = probs + (static_cast<size_t>(m) * n_heads + hh) * max_cells;
    float acc = 0.0f;
    for (int ci = 0; ci < n_cells; ++ci) {
        const int cell = cells_m[ci];
        acc += p[ci] * vcache[static_cast<size_t>(cell) * kv_dim + kvh * hd + d];
    }
    const size_t off = static_cast<size_t>(m) * q_dim + static_cast<size_t>(hh) * hd + d;
    attn[off] = acc / (1.0f + expf(-gate[off]));
}

__global__ void attn_scores_all_q4_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq,
                                          const __half* __restrict__ ks, const int* __restrict__ cells,
                                          const int* __restrict__ ncells, float* __restrict__ scores, int n_heads,
                                          int n_kv, int hd, int kv_dim, float scale, int q_dim, int max_cells,
                                          int qbits, const int* __restrict__ pt) {
    const int m = blockIdx.y;
    const int hh = blockIdx.x;
    const int n_cells = ncells[m];
    const int warp_in = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = hh / (n_heads / n_kv);
    const float* qh = q + static_cast<size_t>(m) * q_dim + static_cast<size_t>(hh) * hd;
    const int* cells_m = cells + static_cast<size_t>(m) * max_cells;
    float* sc_row = scores + (static_cast<size_t>(m) * n_heads + hh) * max_cells;
    for (int ci = blockIdx.z * warps_per_block + warp_in; ci < n_cells; ci += gridDim.z * warps_per_block) {
        const int cell = cells_m[ci];
        const int row = pt ? (pt[cell >> 2] * 4 + (cell & 3)) : cell;
        float dot = 0.0f;
        for (int i = lane; i < hd; i += 32) dot += qh[i] * kvq_get(kq, ks, qbits, row, kvh * hd + i, kv_dim);
        dot = warp_sum_d(dot);
        if (lane == 0) sc_row[ci] = dot * scale;
    }
}

__global__ void attn_accum_all_q4_kernel(const float* __restrict__ probs, const uint8_t* __restrict__ vq,
                                         const __half* __restrict__ vs, const int* __restrict__ cells,
                                         const int* __restrict__ ncells, const float* __restrict__ gate,
                                         float* __restrict__ attn, int n_heads, int n_kv, int hd, int kv_dim,
                                         int q_dim, int max_cells, int qbits, const int* __restrict__ pt) {
    const int m = blockIdx.y;
    const int hh = blockIdx.x;
    const int n_cells = ncells[m];
    const int d = threadIdx.x;
    if (d >= hd) return;
    const int kvh = hh / (n_heads / n_kv);
    const int* cells_m = cells + static_cast<size_t>(m) * max_cells;
    const float* p = probs + (static_cast<size_t>(m) * n_heads + hh) * max_cells;
    float acc = 0.0f;
    for (int ci = 0; ci < n_cells; ++ci) {
        const int cell = cells_m[ci];
        const int row = pt ? (pt[cell >> 2] * 4 + (cell & 3)) : cell;
        acc += p[ci] * kvq_get(vq, vs, qbits, row, kvh * hd + d, kv_dim);
    }
    const size_t off = static_cast<size_t>(m) * q_dim + static_cast<size_t>(hh) * hd + d;
    attn[off] = acc / (1.0f + expf(-gate[off]));
}

__device__ __forceinline__ void rope_rot_pair(float& a, float& b, int i, int n_rot, float pos, float freq_base) {
    const float theta = pos * powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
    const float c = cosf(theta), s = sinf(theta);
    const float x = a, y = b;
    a = x * c - y * s;
    b = x * s + y * c;
}

__global__ void __launch_bounds__(256) qsa_q_fused_kernel(const float* __restrict__ qfull, float* __restrict__ q,
                                                          float* __restrict__ gate, const float* __restrict__ wnorm,
                                                          const int* __restrict__ posdev, int n_heads,
                                                          int n_rot, float freq_base, float eps) {
    __shared__ float sh[32];
    __shared__ float qv[256];
    const int tid = threadIdx.x;
    const int hh = blockIdx.x, m = blockIdx.y;
    const int hd = 256;
    const float* src = qfull + static_cast<size_t>(m) * 2 * n_heads * hd + static_cast<size_t>(hh) * 2 * hd;
    const float val = src[tid];
    gate[(static_cast<size_t>(m) * n_heads + hh) * hd + tid] = src[hd + tid];
    float ss = val * val;
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(hd) + eps);
    qv[tid] = val * sc * wnorm[tid];
    __syncthreads();
    if (tid < n_rot / 2) rope_rot_pair(qv[tid], qv[tid + n_rot / 2], tid, n_rot,
                                      static_cast<float>(posdev[0] + m), freq_base);
    __syncthreads();
    q[(static_cast<size_t>(m) * n_heads + hh) * hd + tid] = qv[tid];
}

__global__ void __launch_bounds__(256) qsa_kv_fused_kernel(const float* __restrict__ kb, const float* __restrict__ vb,
                                                           const float* __restrict__ wnorm,
                                                           float* __restrict__ kc, float* __restrict__ vc,
                                                           __half* __restrict__ k16, __half* __restrict__ v16,
                                                           const int* __restrict__ posdev, int kv_dim,
                                                           int n_rot, float freq_base, float eps) {
    __shared__ float sh[32];
    __shared__ float qv[256];
    const int tid = threadIdx.x;
    const int kvh = blockIdx.x, m = blockIdx.y;
    const int hd = 256;
    const size_t in_base = static_cast<size_t>(m) * kv_dim + static_cast<size_t>(kvh) * hd;
    const float val = kb[in_base + tid];
    const float vval = vb[in_base + tid];
    float ss = val * val;
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(hd) + eps);
    qv[tid] = val * sc * wnorm[tid];
    __syncthreads();
    if (tid < n_rot / 2) rope_rot_pair(qv[tid], qv[tid + n_rot / 2], tid, n_rot,
                                      static_cast<float>(posdev[0] + m), freq_base);
    __syncthreads();
    const size_t out_base = static_cast<size_t>(posdev[0] + m) * kv_dim + static_cast<size_t>(kvh) * hd;
    const float kk = qv[tid];
    kc[out_base + tid] = kk;
    vc[out_base + tid] = vval;
    k16[out_base + tid] = __float2half_rn(kk);
    v16[out_base + tid] = __float2half_rn(vval);
}

__global__ void __launch_bounds__(256) qsa_kv_fused_q4_kernel(
    const float* __restrict__ kb, const float* __restrict__ vb, const float* __restrict__ wnorm,
    uint8_t* __restrict__ kq, __half* __restrict__ ks, uint8_t* __restrict__ vq, __half* __restrict__ vs,
    __half* __restrict__ k16, __half* __restrict__ v16, const int* __restrict__ posdev, int kv_dim, int k16_cap,
    int n_rot, float freq_base, float eps, int qbits) {
    __shared__ float sh[32];
    __shared__ float qv[256];
    const int tid = threadIdx.x;
    const int kvh = blockIdx.x, m = blockIdx.y;
    const int hd = 256;
    const int pos = posdev[0] + m;
    const size_t in_base = static_cast<size_t>(m) * kv_dim + static_cast<size_t>(kvh) * hd;
    const float val = kb[in_base + tid];
    const float vval = vb[in_base + tid];
    float ss = val * val;
    ss = block_sum_d(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(hd) + eps);
    qv[tid] = val * sc * wnorm[tid];
    __syncthreads();
    if (tid < n_rot / 2) rope_rot_pair(qv[tid], qv[tid + n_rot / 2], tid, n_rot, static_cast<float>(pos), freq_base);
    __syncthreads();
    const float kk = qv[tid];
    const int col0 = kvh * hd + (tid & ~31);
    kvq_quant_warp(kk, kq, ks, qbits, pos, col0, kv_dim);
    kvq_quant_warp(vval, vq, vs, qbits, pos, col0, kv_dim);
    if (pos < k16_cap) {
        const size_t out_base = static_cast<size_t>(pos) * kv_dim + static_cast<size_t>(kvh) * hd;
        k16[out_base + tid] = __float2half_rn(kk);
        v16[out_base + tid] = __float2half_rn(vval);
    }
}

__global__ void split_qgate_batched_kernel(const float* __restrict__ qfull, float* __restrict__ q,
                                           float* __restrict__ gate, int n_heads, int hd) {
    const int m = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_heads * hd) return;
    const int hh = idx / hd, i = idx % hd;
    const float* src = qfull + static_cast<size_t>(m) * 2 * n_heads * hd;
    q[static_cast<size_t>(m) * n_heads * hd + idx] = src[hh * 2 * hd + i];
    gate[static_cast<size_t>(m) * n_heads * hd + idx] = src[hh * 2 * hd + hd + i];
}

// Один ряд F32 на все M токенов (gate_inp_shexp): grid=M блоков, warp-редукция.
__global__ void dot_row_batched_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                       int M, int cols) {
    const int m = blockIdx.x;
    const float* xm = x + static_cast<size_t>(m) * cols;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += w[i] * xm[i];
    __shared__ float sh[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) sh[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += sh[i];
        y[m] = s;
    }
}

// Быстрый router top-k: warp-редукции вместо 256-поточных shared-деревьев (2 синка на итерацию вместо 16).
__global__ void router_topk_batched_fast_kernel(const float* __restrict__ logits, int n_exp, int k, float wmul,
                                                int* __restrict__ ids, float* __restrict__ weights) {
    __shared__ float sw[16];
    __shared__ int si[8];
    __shared__ float raw[16];
    const int m = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* lg = logits + static_cast<size_t>(m) * n_exp;
    const float v = (t < n_exp) ? lg[t] : -1e30f;
    float mx = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sw[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < 8) ? sw[lane] : -1e30f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
        if (lane == 0) sw[0] = wm;
    }
    __syncthreads();
    const float gmax = sw[0];
    const float e = (t < n_exp) ? expf(v - gmax) : 0.0f;
    float sm = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
    if (lane == 0) sw[warp] = sm;
    __syncthreads();
    if (warp == 0) {
        float ws = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
        if (lane == 0) sw[0] = ws;
    }
    __syncthreads();
    float p = (t < n_exp) ? e / sw[0] : -1.0f;
    for (int it = 0; it < k; ++it) {
        float bv = p;
        int bi = t;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sw[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (t == 0) {
            float b2 = sw[0];
            int i2 = si[0];
            for (int w = 1; w < 8; ++w) {
                const float ov = sw[w];
                const int oi = si[w];
                if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
            }
            ids[m * k + it] = i2;
            raw[it] = b2;
            si[0] = i2;
        }
        __syncthreads();
        if (t == si[0]) p = -2.0f;
    }
    if (t == 0) {
        float ws = 0.0f;
        for (int i = 0; i < k; ++i) ws += raw[i];
        if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
        for (int i = 0; i < k; ++i) weights[m * k + i] = raw[i] / ws * wmul;
    }
}

// Быстрый decode-router top-k: один варп на токен (n_exp<=256, k<=8), без ветвлений и shared.
// Ключ сортировки uint64: (float_bits(e) << 32) | (0xFFFFFFFF - idx) — максимум даёт больший вес и меньший idx.
__global__ void router_topk_warp_kernel(const float* __restrict__ logits, int n_exp, int k, float wmul,
                                        int* __restrict__ ids, float* __restrict__ weights) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + static_cast<size_t>(m) * n_exp;
    float val[8];
    float mx = -1e30f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = lane + 32 * j;
        const float v = (idx < n_exp) ? __ldg(lg + idx) : -1e30f;
        val[j] = v;
        mx = fmaxf(mx, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float z = 0.0f;
    unsigned long long key[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = lane + 32 * j;
        const float e = (idx < n_exp) ? expf(val[j] - mx) : 0.0f;
        z += e;
        const unsigned int eb = __float_as_uint(e);
        key[j] = (idx < n_exp) ? ((static_cast<unsigned long long>(eb) << 32) | (0xFFFFFFFFu - static_cast<unsigned>(idx)))
                               : 0ull;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    const float invz = (z > 0.0f) ? (1.0f / z) : 0.0f;
    unsigned long long top[8];
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        unsigned long long bv = 0ull;
#pragma unroll
        for (int j = 0; j < 8; ++j) bv = (key[j] > bv) ? key[j] : bv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned long long ov = __shfl_xor_sync(0xffffffffu, bv, o);
            bv = (ov > bv) ? ov : bv;
        }
        top[it] = bv;
#pragma unroll
        for (int j = 0; j < 8; ++j) key[j] = (key[j] == bv) ? 0ull : key[j];
    }
    if (lane == 0) {
        float raw[8];
        int outi[8];
        float ws = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned int eb = static_cast<unsigned int>(top[i] >> 32);
            const float e = __uint_as_float(eb);
            raw[i] = e * invz;
            outi[i] = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned int>(top[i] & 0xFFFFFFFFull));
            if (i < k) ws += raw[i];
        }
        if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
        const float wdiv = wmul / ws;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < k) {
                ids[m * k + i] = outi[i];
                weights[m * k + i] = raw[i] * wdiv;
            }
        }
    }
}

__global__ void router_topk_batched_kernel(const float* __restrict__ logits, int n_exp, int k, float wmul,
                                           int* __restrict__ ids, float* __restrict__ weights) {
    __shared__ float sval[256];
    __shared__ int sidx[256];
    __shared__ float raw[16];
    const int m = blockIdx.x;
    const int t = threadIdx.x;
    const float* lg = logits + static_cast<size_t>(m) * n_exp;
    const float v = (t < n_exp) ? lg[t] : -1e30f;
    sval[t] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) sval[t] = fmaxf(sval[t], sval[t + s]); __syncthreads(); }
    const float mx = sval[0];
    const float e = (t < n_exp) ? expf(v - mx) : 0.0f;
    sval[t] = e;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) sval[t] += sval[t + s]; __syncthreads(); }
    const float sum = sval[0];
    float p = (t < n_exp) ? e / sum : -1.0f;
    for (int it = 0; it < k; ++it) {
        sval[t] = p;
        sidx[t] = t;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (t < s) {
                const float vo = sval[t + s];
                const int io = sidx[t + s];
                if (vo > sval[t] || (vo == sval[t] && io < sidx[t])) { sval[t] = vo; sidx[t] = io; }
            }
            __syncthreads();
        }
        if (t == 0) { ids[m * k + it] = sidx[0]; raw[it] = sval[0]; }
        __syncthreads();
        if (t == sidx[0]) p = -2.0f;
    }
    if (t == 0) {
        float ws = 0.0f;
        for (int i = 0; i < k; ++i) ws += raw[i];
        if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
        for (int i = 0; i < k; ++i) weights[m * k + i] = raw[i] / ws * wmul;
    }
}

__global__ void silu_mul_gu_batched_kernel(const float* __restrict__ gu, float* __restrict__ out, int M, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * n) return;
    const int m = idx / n, e = idx - m * n;
    const float* base = gu + static_cast<size_t>(m) * 2 * n;
    const float g = base[e], u = base[n + e];
    out[idx] = (g / (1.0f + expf(-g))) * u;
}

__global__ void moe_add_shexp_batched_kernel(float* __restrict__ out, const float* __restrict__ sd,
                                             const float* __restrict__ sgate, int M, int ne) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * ne) return;
    const int m = idx / ne;
    const float gs = 1.0f / (1.0f + expf(-sgate[m]));
    out[idx] += gs * sd[idx];
}

__device__ constexpr int ARGMAX_NBLK = 1024;

// Быстрый 2-стадийный argmax: 128 блоков × 256 потоков на строку, затем reduce 128 партиалов.
__global__ void moe_weighted_sum_batched_kernel(const float* __restrict__ de, const float* __restrict__ w,
                                                float* __restrict__ out, int M, int k, int ne) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    float s = 0.0f;
    for (int e = 0; e < k; ++e) s += w[m * k + e] * de[(static_cast<size_t>(m * k + e)) * ne + i];
    out[static_cast<size_t>(m) * ne + i] = s;
}

__global__ void argmax_part_kernel(const float* __restrict__ logits, int n, float* __restrict__ pval,
                                   int* __restrict__ pidx, int nblk) {
    const int row = blockIdx.y;
    const float* lg = logits + static_cast<size_t>(row) * n;
    const int chunk = (n + nblk - 1) / nblk;
    const int start = blockIdx.x * chunk;
    const int end = min(n, start + chunk);
    float best = -1e30f;
    int bidx = 0x7fffffff;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        const float v = lg[i];
        if (v > best || (v == best && i < bidx)) { best = v; bidx = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    const int t = threadIdx.x;
    sv[t] = best;
    si[t] = bidx;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (t < st) {
            const float vo = sv[t + st];
            const int io = si[t + st];
            if (vo > sv[t] || (vo == sv[t] && io < si[t])) { sv[t] = vo; si[t] = io; }
        }
        __syncthreads();
    }
    if (t == 0) {
        pval[static_cast<size_t>(row) * nblk + blockIdx.x] = sv[0];
        pidx[static_cast<size_t>(row) * nblk + blockIdx.x] = si[0];
    }
}

__global__ void argmax_reduce_kernel(const float* __restrict__ pval, const int* __restrict__ pidx, int nblk,
                                     int* __restrict__ out_idx) {
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    float best = -1e30f;
    int bidx = 0x7fffffff;
    for (int j = t; j < nblk; j += blockDim.x) {
        const float v = pval[static_cast<size_t>(row) * nblk + j];
        const int id = pidx[static_cast<size_t>(row) * nblk + j];
        if (v > best || (v == best && id < bidx)) { best = v; bidx = id; }
    }
    __shared__ float sv[128];
    __shared__ int si[128];
    sv[t] = best;
    si[t] = bidx;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (t < st) {
            const float vo = sv[t + st];
            const int io = si[t + st];
            if (vo > sv[t] || (vo == sv[t] && io < si[t])) { sv[t] = vo; si[t] = io; }
        }
        __syncthreads();
    }
    if (t == 0) out_idx[row] = si[0];
}

__global__ void argmax_batched_kernel(const float* __restrict__ logits, int n, int* __restrict__ out_idx) {
    const int m = blockIdx.x;
    const float* lg = logits + static_cast<size_t>(m) * n;
    float best = -1e30f;
    int bidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = lg[i];
        if (v > best) { best = v; bidx = i; }
    }
    __shared__ float sval[256];
    __shared__ int sidx[256];
    sval[threadIdx.x] = best;
    sidx[threadIdx.x] = bidx;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            const float vo = sval[threadIdx.x + step];
            const int io = sidx[threadIdx.x + step];
            if (vo > sval[threadIdx.x] || (vo == sval[threadIdx.x] && io < sidx[threadIdx.x])) {
                sval[threadIdx.x] = vo;
                sidx[threadIdx.x] = io;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_idx[m] = sidx[0];
}

__global__ void ple_gate_batched_kernel(const float* __restrict__ kn, const float* __restrict__ qn,
                                        float* __restrict__ gate, int ne) {
    __shared__ float sh[32];
    const int row = blockIdx.x;  // m*hc + st
    const float* a = kn + static_cast<size_t>(row) * ne;
    const float* b = qn + static_cast<size_t>(row) * ne;
    float dot = 0.0f;
    for (int e = threadIdx.x; e < ne; e += blockDim.x) dot += a[e] * b[e];
    dot = block_sum_d(dot, sh);
    if (threadIdx.x == 0) {
        const float sv = dot * rsqrtf(static_cast<float>(ne));
        if (sv == 0.0f) gate[row] = 0.5f;
        else {
            const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
            const float x = (sv > 0.0f ? 1.0f : -1.0f) * mag;
            gate[row] = 1.0f / (1.0f + expf(-x));
        }
    }
}

__global__ void ple_gated_batched_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                         float* __restrict__ gated, int hc, int ne) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const int m = blockIdx.y;
    const float v = value[static_cast<size_t>(m) * ne + e];
    for (int s = 0; s < hc; ++s) gated[(static_cast<size_t>(m) * hc + s) * ne + e] = v * gate[m * hc + s];
}

__global__ void ple_conv_batched_kernel(const float* __restrict__ normed, const float* __restrict__ cw,
                                        float* __restrict__ state, float* __restrict__ snap, float* __restrict__ out,
                                        int M, int hc_dim, int K, int dil, int hist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    for (int m = 0; m < M; ++m) {
        if (snap) {
            float* sm = snap + static_cast<size_t>(m) * hist * hc_dim;
            for (int r = 0; r < hist; ++r) sm[static_cast<size_t>(r) * hc_dim + c] = state[static_cast<size_t>(r) * hc_dim + c];
        }
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int t_off = (K - 1 - k) * dil;
            const float xv = (t_off == 0) ? normed[static_cast<size_t>(m) * hc_dim + c]
                                          : state[static_cast<size_t>(hist - t_off) * hc_dim + c];
            acc += cw[static_cast<size_t>(c) * K + k] * xv;
        }
        out[static_cast<size_t>(m) * hc_dim + c] = siluf(acc);
        for (int r = 0; r + 1 < hist; ++r) state[static_cast<size_t>(r) * hc_dim + c] = state[static_cast<size_t>(r + 1) * hc_dim + c];
        state[static_cast<size_t>(hist - 1) * hc_dim + c] = normed[static_cast<size_t>(m) * hc_dim + c];
    }
}

__global__ void hc_apply_kernel(const float* __restrict__ full, float* __restrict__ lo, float* __restrict__ inject,
                                int M, int lr, int hc, float inv_hc) {
    const int rows = lr + hc;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * rows) return;
    const int m = idx / rows, i = idx - m * rows;
    const float v = full[idx] * inv_hc;
    if (i < lr) lo[m * lr + i] = v / (1.0f + expf(-v));
    else if (inject) inject[m * hc + (i - lr)] = v;
}

// ===================== host helpers =====================

int block_bytes_packed(GgufType t) {
    if (t == GgufType::Q6_K) return 224;
    if (t == GgufType::IQ3_S) return 112;
    return static_cast<int>(gguf_type_traits(t).bytes);
}
size_t tensor_row_bytes(GgufType t, int cols) {
    const TypeTraits tr = gguf_type_traits(t);
    return static_cast<size_t>(cols / tr.block) * block_bytes_packed(t);
}

}  // namespace

struct DevTensor {
    void* p = nullptr;
    uint32_t type = static_cast<uint32_t>(GgufType::UNKNOWN);
    int cols = 0;
    int rows = 0;
    int n_experts = 0;
    uint64_t bytes = 0;
    QFast qf;
    GgufType gt() const { return static_cast<GgufType>(type); }
};

struct DevLayer {
    DevTensor hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    DevTensor hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up;
    DevTensor gate_inp, gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
    DevTensor gate_exps, up_exps, down_exps;
    DevTensor wqkv, beta_alpha, conv1d, dt, ssm_a, ssm_norm, ssm_out;
    DevTensor attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm;
    DevTensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
    DevTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    TMat t_hc_ad, t_hc_au, t_hc_fd, t_hc_fu;      // hc down/up (Q8_0 -> транспонированный)
    TMat t_router, t_gate_shexp, t_up_shexp, t_down_shexp, t_beta, t_sgate_inp, t_shexp_gu;
    TMat t_attn_k, t_attn_v, t_idx_k, t_idx_q;
    TMat t_ple_key, t_ple_value;
    bool recurrent = false;
    bool is_ple = false;
};

__global__ void df2_tap_landing_kernel(const float* __restrict__ res, float* __restrict__ dst, int M, int hc, int ne,
                                        int slot, int ntaps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * ne) return;
    const int m = idx / ne, i = idx - m * ne;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += res[(static_cast<size_t>(m) * hc + c) * ne + i];
    dst[(static_cast<size_t>(m) * ntaps + slot) * ne + i] = s / static_cast<float>(hc);
}

__global__ void df2_tap_ring_kernel(const float* __restrict__ res, float* __restrict__ ring, int T, int hc, int ne,
                                    int pos0, int slot, int ntaps, int ring_rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * ne) return;
    const int r = idx / ne, i = idx - r * ne;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += res[(static_cast<size_t>(r) * hc + c) * ne + i];
    const int slot_row = (pos0 + r) % ring_rows;
    ring[(static_cast<size_t>(slot_row) * ntaps + slot) * ne + i] = s / static_cast<float>(hc);
}

struct Qwen4Runner::Impl {
    Model model_;
    ModelConfig cfg_;
    int max_ctx = 8192;
    double upload_ms_ = 0.0;
    size_t vram_bytes_ = 0;
    cudaStream_t stream_ = nullptr;
    cudaStream_t stream2_ = nullptr;
    cudaEvent_t ev_moe_start_[256] = {};
    cudaEvent_t ev_moe_join_[256] = {};

    DevTensor out_hc_norm_, out_hc_down_, out_hc_up_, output_;
    TMat t_out_hc_down_, t_out_hc_up_;
    DevTensor nextn_eh_proj_, nextn_enorm_, nextn_hnorm_, nextn_head_norm_, nextn_head_down_, nextn_head_up_;
    std::vector<DevLayer> L;

    // scratch
    float* d_x = nullptr;
    float* d_res = nullptr;
    float* d_xn = nullptr;
    float* d_mixed = nullptr;
    float* d_cur = nullptr;
    float* d_ffn = nullptr;
    float* d_lo_inj = nullptr;
    float* d_lo = nullptr;
    float* d_gate_hc = nullptr;
    float* d_inject = nullptr;
    float* d_qfull = nullptr;
    float* d_q = nullptr;
    float* d_gateA = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn = nullptr;
    float* d_qkv = nullptr;
    float* d_ba = nullptr;
    float* d_beta = nullptr;
    float* d_gate = nullptr;
    float* d_conv = nullptr;
    float* d_core = nullptr;
    float* d_final = nullptr;
    float* d_kraw = nullptr;
    float* d_iq = nullptr;
    float* d_scores_pool = nullptr;
    float* d_cells_scores = nullptr;
    int* d_cells = nullptr;
    int* d_meta = nullptr;      // [0]=pos, [1]=n_cells
    float* d_ple_emb = nullptr;
    float* d_ple_key = nullptr;
    float* d_ple_value = nullptr;
    float* d_ple_kn = nullptr;
    float* d_ple_qn = nullptr;
    float* d_ple_gate = nullptr;
    float* d_ple_gated = nullptr;
    float* d_ple_normed = nullptr;
    float* d_ple_conv = nullptr;
    float* d_ple_cw = nullptr;
    float* d_moe_g = nullptr;
    float* d_moe_u = nullptr;
    float* d_moe_hid = nullptr;
    float* d_moe_de = nullptr;
    float* d_moe_sd = nullptr;
    float* d_moe_sgate = nullptr;
    float* d_router = nullptr;
    int* d_moe_ids = nullptr;
    float* d_moe_w = nullptr;
    float* d_moe_hid_k = nullptr;
    float* d_moe_de_k = nullptr;
    float* d_logits = nullptr;
    int* d_out_idx = nullptr;
    // ---- батчевые буферы (M<=8) ----
    int M_ = 0;
    size_t batch_start_ = 0;
    int batch_M_ = 0;
    float *d_xb = nullptr, *d_resb = nullptr, *d_xnb = nullptr, *d_mixedb = nullptr, *d_curb = nullptr, *d_ffnb = nullptr;
    std::unique_ptr<DFlash2Drafter> df2_;
    std::vector<int> df2_tap_slot_;
    float* df2_tap_ring_ = nullptr;
    float* df2_tap_landing_ = nullptr;
    int df2_ntaps_ = 0;
    std::vector<float> df2_mask_emb_;
    int df2_last_pos_ = 0;
    bool df2_ctx_started_ = false;
    int8_t *d_xq_xnb_ = nullptr, *d_xq_lo_ = nullptr;
    float *d_xsc_xnb_ = nullptr, *d_xsc_lo_ = nullptr;
    int8_t *d_xq_mixed_ = nullptr;
    float *d_xsc_mixed_ = nullptr;
    int16_t *d_xsum_mixed_ = nullptr;
    int8_t *d_xq_hid_ = nullptr;
    float *d_xsc_hid_ = nullptr;
    float *d_lo_injb = nullptr, *d_lob = nullptr, *d_injectb = nullptr, *d_gate_hcb = nullptr;
    float* d_hc_part_ = nullptr;
    float* d_tpartial_ = nullptr;
    float* d_tpartial2_ = nullptr;
    void* draft_head_q4_ = nullptr;
    float* d_argmax_val_ = nullptr;
    int* d_argmax_idx_ = nullptr;
    int* d_draft_vocab_ = nullptr;
    float* d_draft_hin_ = nullptr;
    float* d_shexp_gu_ = nullptr;
    cudaGraphExec_t dgraph_[3][2] = {};
    int dgraph_calls_[3][2] = {};
    std::vector<int> draft_vocab_;
    std::vector<uint8_t> draft_vocab_in_;
    bool draft_vocab_dirty_ = false;
    bool use_draft_vocab_ = true;
    float *d_qkvb = nullptr, *d_bab = nullptr, *d_betab = nullptr, *d_gateb = nullptr, *d_convb = nullptr;
    float *d_coreb = nullptr, *d_finalb = nullptr;
    float *d_qfullb = nullptr, *d_qb = nullptr, *d_gateAb = nullptr, *d_kb = nullptr, *d_vb = nullptr, *d_attnb = nullptr;
    float *d_krawb = nullptr, *d_iqb = nullptr, *d_scores_poolb = nullptr, *d_cells_scoresb = nullptr;
    int *d_cellsb = nullptr, *d_ncellsb = nullptr;
    float *d_ple_embb = nullptr, *d_ple_keyb = nullptr, *d_ple_valueb = nullptr, *d_ple_knb = nullptr;
    float *d_ple_qnb = nullptr, *d_ple_gateb = nullptr, *d_ple_gatedb = nullptr, *d_ple_normedb = nullptr, *d_ple_convb = nullptr;
    float *d_routerb = nullptr, *d_moe_wb = nullptr, *d_moe_gb = nullptr, *d_moe_ub = nullptr, *d_moe_hidb = nullptr;
    float *d_moe_sdb = nullptr, *d_moe_sgateb = nullptr, *d_logitsb = nullptr;
    int *d_moe_idsb = nullptr, *d_out_idxb = nullptr;
    int *d_meta_b = nullptr;
    int *pinned_meta_b = nullptr;
    cudaGraphExec_t bgraph_[BMAX + 1] = {};
    bool graph_capturing_ = false;
    float *pinned_xb = nullptr, *pinned_pleb = nullptr;
    std::vector<float*> snap_state_, snap_conv_, snap_ple_;
    // MTP-драфтер (слой 40)
    float* d_h_nextn = nullptr;   // h_nextn цели после последнего шага
    float* d_h_hist = nullptr;    // [max_ctx][hc*ne] h_nextn по позициям
    float* d_mtp_h = nullptr;     // h_nextn выхода предыдущего шага MTP
    float* d_zero = nullptr;      // [hc*ne] нули
    float* d_e = nullptr;         // [ne] эмбеддинг токена
    float* d_enorm = nullptr;     // [ne]
    float* d_ehnorm = nullptr;    // [hc*ne]
    float* d_eh_in = nullptr;     // [hc*2*ne]

    // pinned host-буферы, читаются нодами memcpy внутри графа
    float* pinned_x = nullptr;
    float* pinned_ple = nullptr;
    int* pinned_meta = nullptr;

    // состояние
    std::vector<float*> kcache_, vcache_, idx_raw_;
    std::vector<float*> idx_pool_;
    std::vector<uint8_t*> kq_, vq_;
    std::vector<__half*> ks_, vs_;
    bool kv_q4_ = false;
    int kv_bits_ = 32;
    int snap_rows_ = 8;
    // KV streaming: pinned host copy + resident VRAM page slots
    bool kv_stream_ = false;
    int kv_slots_ = 0;
    int kv_resident_cells_ = 0;
    int stream_nblocks_ = 0;
    std::vector<int32_t*> pt_, slot_block_, slot_stamp_, slot_ref_, miss_block_, miss_slot_, ctl_;
    std::vector<uint8_t*> hkq_, hvq_;
    std::vector<__half*> hks_, hvs_;
    std::vector<uint8_t*> cpukq_, cpuvq_;
    std::vector<__half*> cpuk_s_, cpuv_s_;
    std::vector<void*> host_pin_ptrs_;
    uint8_t *skq_ = nullptr, *svq_ = nullptr;
    __half *sks_ = nullptr, *svs_ = nullptr;
    cudaEvent_t ev_stg_ready_ = nullptr, ev_stg_attn_done_ = nullptr;
    bool stg_pending_ = false;
    int stg_pending_il_ = -1;
    int idx_raw_cap_ = 0;
    int h_hist_cap_ = 0;
    std::vector<float*> conv_state_, ssm_state_, ple_state_;
    int pos_ = 0;
    std::vector<int> tokens_;
    std::vector<float> host_logits_;
    bool any_ple_ = false;
    int ple_emb_floats_ = 0;
    const uint8_t* token_embd_ptr_ = nullptr;
    GgufType token_embd_type_ = GgufType::F32;
    size_t token_embd_row_bytes_ = 0;
    const uint8_t* ple_table_ = nullptr;
    GgufType ple_table_type_ = GgufType::F32;
    int ple_row_bytes_ = 0;

    // граф
    cudaGraphExec_t graph_exec_ = nullptr;
    bool graph_ready_ = false;
    // профилирование фаз через event-ноды графа (ZEUS_PROFILE=1)
    bool prof_ = false;
    bool skip_moe_ = false, skip_gdn_ = false, skip_attn_ = false, skip_hc_ = false, skip_out_ = false;
    bool skip_ple_ = false, skip_moe_router_ = false, skip_moe_exp_ = false, skip_moe_shared_ = false;
    std::vector<cudaEvent_t> pev_;
    size_t pidx_ = 0;
    void mark() {
        if (!prof_) return;
        cudaEventRecord(pev_[pidx_++], stream_);
    }

    explicit Impl(const std::string& path, int max_ctx_in) : model_(path), max_ctx(max_ctx_in) {
        cfg_ = model_.config();
        if (cfg_.kind != ArchKind::Qwen4Exp) throw std::runtime_error("Qwen4Runner: model is not qwen4exp");
        if (cfg_.n_expert > 256) throw std::runtime_error("router_topk: n_expert > 256 not supported");
        if (max_ctx <= 0) max_ctx = cfg_.n_ctx;
        if (cfg_.n_ctx > 0 && max_ctx > cfg_.n_ctx) max_ctx = cfg_.n_ctx;
        if (cfg_.indexer_top_k > 2048) throw std::runtime_error("qsa: top_k too large");
        kv_q4_ = false;
        kv_bits_ = 32;
        snap_rows_ = 8;
        if (const char* sr = std::getenv("ZEUS_SNAP_ROWS")) {
            snap_rows_ = std::atoi(sr);
            if (snap_rows_ < 1) snap_rows_ = 1;
            if (snap_rows_ > BMAX) snap_rows_ = BMAX;
        }
        prof_ = std::getenv("ZEUS_PROFILE") != nullptr;
        use_draft_vocab_ = std::getenv("ZEUS_USE_DRAFT_VOCAB") != nullptr;
        if (const char* vf = std::getenv("ZEUS_DRAFT_VOCAB_LIST")) {
            FILE* fp = std::fopen(vf, "rb");
            if (fp) {
                std::vector<int> lst;
                int v;
                while (std::fread(&v, sizeof(int), 1, fp) == 1) lst.push_back(v);
                std::fclose(fp);
                if (!lst.empty()) {
                    use_draft_vocab_ = true;
                    draft_vocab_in_.assign(static_cast<size_t>(cfg_.vocab), 0);
                    for (int id : lst) {
                        if (id >= 0 && id < cfg_.vocab && !draft_vocab_in_[id]) {
                            draft_vocab_in_[id] = 1;
                            draft_vocab_.push_back(id);
                        }
                    }
                    draft_vocab_dirty_ = true;
                }
            }
        }
        if (const char* sk = std::getenv("ZEUS_SKIP")) {
            std::string ss(sk);
            auto has = [&](const std::string& tok) {
                size_t p = 0;
                while (p <= ss.size()) {
                    size_t q = ss.find(',', p);
                    if (q == std::string::npos) q = ss.size();
                    if (ss.substr(p, q - p) == tok) return true;
                    p = q + 1;
                }
                return false;
            };
            skip_moe_ = has("moe");
            skip_gdn_ = has("gdn");
            skip_attn_ = has("attn");
            skip_hc_ = has("hc");
            skip_out_ = has("out");
            skip_ple_ = has("ple");
            skip_moe_router_ = has("moe_r");
            skip_moe_exp_ = has("moe_e");
            skip_moe_shared_ = has("moe_s");
        }
        ZCUDA_CHECK(cudaStreamCreate(&stream_));
        ZCUDA_CHECK(cudaStreamCreateWithFlags(&stream2_, cudaStreamNonBlocking));
        ZCUDA_CHECK(cudaEventCreateWithFlags(&ev_stg_ready_, cudaEventDisableTiming));
        ZCUDA_CHECK(cudaEventCreateWithFlags(&ev_stg_attn_done_, cudaEventDisableTiming));
        for (int i = 0; i < 256; ++i) {
            ZCUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_start_[i], cudaEventDisableTiming));
            ZCUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_join_[i], cudaEventDisableTiming));
        }
        set_gemv_stream(reinterpret_cast<void*>(stream_));
        upload_all();
        pick_kv_mode();
        alloc_scratch();
        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("scratch");
        alloc_state();
        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("state");
        prepare_ple();
        gemm_quant_init(16 * 8192);
        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("gemm_quant_init");
        hc_warmup();
        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("hc_warmup");
        tmat_warmup();
        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("tmat_warmup");
        moe_fast_warmup();
        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("moe_fast_warmup");
        qfast_init(16 * 8192);
        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("qfast_init");
        qfast_warmup();
        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("qfast_warmup");
        if (L[0].recurrent) {
            gdn_step_batched_v2_kernel<<<dim3(4, cfg_.ssm_dt_rank), 256, 0, stream_>>>(
                d_convb, d_convb + cfg_.ssm_d_state * cfg_.ssm_n_group,
                d_convb + 2 * cfg_.ssm_d_state * cfg_.ssm_n_group, d_betab, d_gateb, ssm_state_[0], snap_state_[0],
                d_coreb, 1, cfg_.ssm_d_state, cfg_.ssm_d_inner / cfg_.ssm_dt_rank, cfg_.ssm_dt_rank, cfg_.ssm_n_group,
                2 * cfg_.ssm_d_state * cfg_.ssm_n_group + cfg_.ssm_d_inner, cfg_.ssm_d_inner);
            ZCUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        const int k = cfg_.n_expert_used;
        const int kb = (k + 1) / 2;
        // буферы работают и для gate_exps/up_exps (k*n_ff) — почему не n_ff*2*k? мы пишем hid k*n_ff только для dual
        (void)kb;
        if (const char* dfenv = std::getenv("ZEUS_DFLASH2"); dfenv && *dfenv) {
            const char* pack_env = std::getenv("ZEUS_DF2_PACK");
            std::string dpath = (std::strcmp(dfenv, "1") == 0)
                                    ? std::string(pack_env ? pack_env : "qwen4-dflash2.pack")
                                    : std::string(dfenv);
            df2_ = std::make_unique<DFlash2Drafter>();
            std::string derr;
            if (!df2_->load(dpath, max_ctx, stream_, &derr))
                throw std::runtime_error("dflash2 load: " + derr);
            df2_tap_slot_.assign(cfg_.n_layer_all, -1);
            const auto& tl = df2_->tap_layers();
            df2_ntaps_ = static_cast<int>(tl.size());
            for (int i = 0; i < df2_ntaps_; ++i)
                if (tl[i] >= 0 && tl[i] < cfg_.n_layer) df2_tap_slot_[tl[i]] = i;
            const size_t ring_floats = static_cast<size_t>(2048) * df2_ntaps_ * cfg_.n_embd;
            const size_t land_floats = static_cast<size_t>(BMAX) * df2_ntaps_ * cfg_.n_embd;
            ZCUDA_CHECK(cudaMalloc(&df2_tap_ring_, ring_floats * sizeof(float)));
            ZCUDA_CHECK(cudaMalloc(&df2_tap_landing_, land_floats * sizeof(float)));
            vram_bytes_ += (ring_floats + land_floats) * sizeof(float) + df2_->vram_bytes();
            df2_mask_emb_.resize(cfg_.n_embd);
            const int mt = df2_->mask_token();
            dequant_row(token_embd_type_, token_embd_ptr_ + static_cast<size_t>(mt) * token_embd_row_bytes_,
                        static_cast<uint64_t>(cfg_.n_embd), df2_mask_emb_.data());
            ZCUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }

    ~Impl() {
        if (stream_) cudaStreamSynchronize(stream_);
        for (void* hp : host_pin_ptrs_) if (hp) cudaFreeHost(hp);
        host_pin_ptrs_.clear();
        df2_.reset();
        if (df2_tap_ring_) cudaFree(df2_tap_ring_);
        if (df2_tap_landing_) cudaFree(df2_tap_landing_);
        for (int i = 0; i <= BMAX; ++i) if (bgraph_[i]) cudaGraphExecDestroy(bgraph_[i]);
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 2; ++j) if (dgraph_[i][j]) cudaGraphExecDestroy(dgraph_[i][j]);
        if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
        if (pf_pin_x) cudaFreeHost(pf_pin_x);
        if (pf_pin_ple) cudaFreeHost(pf_pin_ple);
        if (pf_pin_pos) cudaFreeHost(pf_pin_pos);
        for (auto e : pf_evs_) cudaEventDestroy(e);
        set_gemv_stream(nullptr);
        if (ev_stg_ready_) cudaEventDestroy(ev_stg_ready_);
        if (ev_stg_attn_done_) cudaEventDestroy(ev_stg_attn_done_);
        if (stream2_) cudaStreamDestroy(stream2_);
        for (int i = 0; i < 256; ++i) {
            if (ev_moe_start_[i]) cudaEventDestroy(ev_moe_start_[i]);
            if (ev_moe_join_[i]) cudaEventDestroy(ev_moe_join_[i]);
        }
        if (stream_) cudaStreamDestroy(stream_);
    }

    void upload_tensor(DevTensor& dt, const std::string& name, bool make_qf = false) {
        GgufType t = GgufType::UNKNOWN;
        std::vector<uint64_t> dims;
        uint64_t nbytes = 0;
        const uint8_t* src = model_.tensor_ptr(name, &t, &dims, &nbytes);
        if (!src) return;
        const int blk = (t == GgufType::Q6_K) ? 210 : (t == GgufType::IQ3_S ? 110 : 0);
        const int pad = (t == GgufType::Q6_K) ? 224 : (t == GgufType::IQ3_S ? 112 : 0);
        if (blk) {
            const size_t nb = static_cast<size_t>(nbytes / blk);
            std::vector<uint8_t> tmp(nb * pad, 0);
            for (size_t i = 0; i < nb; ++i) std::memcpy(tmp.data() + i * pad, src + i * blk, blk);
            ZCUDA_CHECK(cudaMalloc(&dt.p, tmp.size()));
            ZCUDA_CHECK(cudaMemcpy(dt.p, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
            dt.bytes = tmp.size();
        } else {
            ZCUDA_CHECK(cudaMalloc(&dt.p, nbytes));
            ZCUDA_CHECK(cudaMemcpy(dt.p, src, nbytes, cudaMemcpyHostToDevice));
            dt.bytes = nbytes;
        }
        vram_bytes_ += dt.bytes;
        dt.type = static_cast<uint32_t>(t);
        dt.cols = static_cast<int>(dims[0]);
        dt.rows = dims.size() > 1 ? static_cast<int>(dims[1]) : 1;
        dt.n_experts = dims.size() > 2 ? static_cast<int>(dims[2]) : 0;
        const bool qf_force = std::getenv("ZEUS_QF_ALL") != nullptr;
        if (make_qf && dims.size() == 2 && (dt.rows % 32) == 0 && (dt.cols % 256) == 0 &&
            (t == GgufType::Q4_K || t == GgufType::Q5_K || t == GgufType::Q6_K || t == GgufType::IQ4_XS) &&
            (qf_force || name == "nextn.eh_proj.weight")) {
            if (qfast_build(static_cast<int>(t), src, dt.rows, dt.cols, &dt.qf)) vram_bytes_ += dt.qf.bytes;
        }
    }

    static float host_half_to_float(uint16_t h) {
        __half hh;
        std::memcpy(&hh, &h, 2);
        return __half2float(hh);
    }

    // Repack плотного тензора в тайловый транспонированный TMat (F32/BF16 -> F32, Q8_0 -> int8 + fp32 scales).
    void upload_tmat(TMat& tm, const std::string& name, int perm_hc = 0) {
        GgufType t = GgufType::UNKNOWN;
        std::vector<uint64_t> dims;
        uint64_t nbytes = 0;
        const uint8_t* src = model_.tensor_ptr(name, &t, &dims, &nbytes);
        if (!src || dims.empty()) return;
        const int cols = static_cast<int>(dims[0]);
        const int rows = dims.size() > 1 ? static_cast<int>(dims[1]) : 1;
        if (cols % 32 != 0) return;
        const int rows_pad = (rows + 31) & ~31;
        const int rtiles = rows_pad / 32;
        const int nkb = cols / 32;
        if (t == GgufType::Q8_0) {
            const size_t row_b = static_cast<size_t>(nkb) * 34;
            std::vector<int8_t> T(static_cast<size_t>(cols) * rows_pad, 0);
            std::vector<float> S(static_cast<size_t>(nkb) * rows_pad, 0.0f);
            for (int r = 0; r < rows; ++r) {
                const int orig_r = perm_hc ? ((r % perm_hc) * (rows / perm_hc) + (r / perm_hc)) : r;
                const uint8_t* row = src + static_cast<size_t>(orig_r) * row_b;
                const size_t tile_base = static_cast<size_t>(r >> 5) * 1024 + static_cast<size_t>(r & 31) * 32;
                for (int b = 0; b < nkb; ++b) {
                    const uint8_t* blk = row + b * 34;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    S[static_cast<size_t>(b) * rows_pad + r] = host_half_to_float(dh);
                    const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
                    int8_t* dst = T.data() + static_cast<size_t>(b) * rtiles * 1024 + tile_base;
                    for (int j = 0; j < 32; ++j) dst[j] = q[j];
                }
            }
            ZCUDA_CHECK(cudaMalloc(&tm.data, T.size()));
            ZCUDA_CHECK(cudaMemcpy(tm.data, T.data(), T.size(), cudaMemcpyHostToDevice));
            ZCUDA_CHECK(cudaMalloc(&tm.scales, S.size() * sizeof(float)));
            ZCUDA_CHECK(cudaMemcpy(tm.scales, S.data(), S.size() * sizeof(float), cudaMemcpyHostToDevice));
            tm.kind = 1;
            tm.rows = rows;
            tm.rows_pad = rows_pad;
            tm.cols = cols;
            tm.bytes = T.size() + S.size() * sizeof(float);
            vram_bytes_ += tm.bytes;
        } else if (t == GgufType::F32) {
            // F32 (router): точный kind 0 [k][rows] — сохраняет top-k экспертов бит-в-бит.
            std::vector<float> T(static_cast<size_t>(cols) * rows);
            for (int r = 0; r < rows; ++r) {
                const float* row = reinterpret_cast<const float*>(src) + static_cast<size_t>(r) * cols;
                for (int k = 0; k < cols; ++k) T[static_cast<size_t>(k) * rows + r] = row[k];
            }
            ZCUDA_CHECK(cudaMalloc(&tm.data, T.size() * sizeof(float)));
            ZCUDA_CHECK(cudaMemcpy(tm.data, T.data(), T.size() * sizeof(float), cudaMemcpyHostToDevice));
            tm.kind = 0;
            tm.rows = rows;
            tm.rows_pad = rows;
            tm.cols = cols;
            tm.bytes = T.size() * sizeof(float);
            vram_bytes_ += tm.bytes;
        } else if (t == GgufType::BF16) {
            // kind 2: [kp=k/2][rows] bf16x2-пары — вдвое меньше трафика, значения BF16 точно как в модели.
            const int kpairs = cols >> 1;
            std::vector<uint32_t> T(static_cast<size_t>(kpairs) * rows);
            for (int r = 0; r < rows; ++r) {
                const uint32_t* row =
                    reinterpret_cast<const uint32_t*>(src) + static_cast<size_t>(r) * kpairs;
                for (int kp = 0; kp < kpairs; ++kp)
                    T[static_cast<size_t>(kp) * rows + r] = row[kp];
            }
            ZCUDA_CHECK(cudaMalloc(&tm.data, T.size() * sizeof(uint32_t)));
            ZCUDA_CHECK(cudaMemcpy(tm.data, T.data(), T.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            tm.kind = 2;
            tm.rows = rows;
            tm.rows_pad = rows;
            tm.cols = cols;
            tm.bytes = T.size() * sizeof(uint32_t);
            vram_bytes_ += tm.bytes;
        }
    }

    // Слитный TMat для gate+up shared experts (Q8_0): rows = rows_g + rows_u, строки [0..rg) = gate, [rg..) = up.
    void upload_tmat_gu(TMat& tm, const std::string& name1, const std::string& name2) {
        GgufType t1 = GgufType::UNKNOWN, t2 = GgufType::UNKNOWN;
        std::vector<uint64_t> d1, d2;
        uint64_t n1 = 0, n2 = 0;
        const uint8_t* s1 = model_.tensor_ptr(name1, &t1, &d1, &n1);
        const uint8_t* s2 = model_.tensor_ptr(name2, &t2, &d2, &n2);
        if (!s1 || !s2 || d1.size() < 2 || d2.size() < 2) return;
        if (t1 != GgufType::Q8_0 || t2 != GgufType::Q8_0) return;
        const int cols = static_cast<int>(d1[0]);
        const int r1 = static_cast<int>(d1[1]), r2 = static_cast<int>(d2[1]);
        const int rows = r1 + r2;
        if (static_cast<int>(d2[0]) != cols || cols % 32 != 0) return;
        const int rows_pad = (rows + 31) & ~31;
        const int rtiles = rows_pad / 32;
        const int nkb = cols / 32;
        const size_t row_b = static_cast<size_t>(nkb) * 34;
        std::vector<int8_t> T(static_cast<size_t>(cols) * rows_pad, 0);
        std::vector<float> S(static_cast<size_t>(nkb) * rows_pad, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const int rr = (r < r1) ? r : (r - r1);
            const uint8_t* src = (r < r1) ? s1 : s2;
            const uint8_t* row = src + static_cast<size_t>(rr) * row_b;
            const size_t tile_base = static_cast<size_t>(r >> 5) * 1024 + static_cast<size_t>(r & 31) * 32;
            for (int b = 0; b < nkb; ++b) {
                const uint8_t* blk = row + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                S[static_cast<size_t>(b) * rows_pad + r] = host_half_to_float(dh);
                const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
                int8_t* dst = T.data() + static_cast<size_t>(b) * rtiles * 1024 + tile_base;
                for (int j = 0; j < 32; ++j) dst[j] = q[j];
            }
        }
        ZCUDA_CHECK(cudaMalloc(&tm.data, T.size()));
        ZCUDA_CHECK(cudaMemcpy(tm.data, T.data(), T.size(), cudaMemcpyHostToDevice));
        ZCUDA_CHECK(cudaMalloc(&tm.scales, S.size() * sizeof(float)));
        ZCUDA_CHECK(cudaMemcpy(tm.scales, S.data(), S.size() * sizeof(float), cudaMemcpyHostToDevice));
        tm.kind = 1;
        tm.rows = rows;
        tm.rows_pad = rows_pad;
        tm.cols = cols;
        tm.bytes = T.size() + S.size() * sizeof(float);
        vram_bytes_ += tm.bytes;
    }

    void mem_dbg(const char* tag) {
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        std::fprintf(stderr, "[mem] %-16s free=%.2f GiB (vram_bytes=%.2f)\n", tag, f / 1073741824.0, vram_bytes_ / 1073741824.0);
    }

    template <typename T>
    T* alloc_pinned_mapped(size_t n, T** host_cpu_out, const char* tag) {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostAlloc failed (") + tag + ") bytes=" +
                                     std::to_string(n * sizeof(T)));
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
            cudaFreeHost(hp);
            throw std::runtime_error(std::string("cudaHostGetDevicePointer failed (") + tag + ")");
        }
        host_pin_ptrs_.push_back(hp);
        *host_cpu_out = static_cast<T*>(hp);
        return static_cast<T*>(dp);
    }

    void stream_invalidate_all() {
        if (!kv_stream_) return;
        for (int il = 0; il < cfg_.n_layer_all; ++il) {
            if (!pt_[il]) continue;
            ZCUDA_CHECK(cudaMemsetAsync(pt_[il], 0xFF, static_cast<size_t>(stream_nblocks_) * sizeof(int32_t), stream_));
            ZCUDA_CHECK(cudaMemsetAsync(slot_block_[il], 0xFF, static_cast<size_t>(kv_slots_) * sizeof(int32_t), stream_));
            ZCUDA_CHECK(cudaMemsetAsync(slot_stamp_[il], 0, static_cast<size_t>(kv_slots_) * sizeof(int32_t), stream_));
            ZCUDA_CHECK(cudaMemsetAsync(slot_ref_[il], 0, static_cast<size_t>(kv_slots_) * sizeof(int32_t), stream_));
            ZCUDA_CHECK(cudaMemsetAsync(ctl_[il], 0, 16 * sizeof(int32_t), stream_));
        }
    }

    void pick_kv_mode() {
        int n_qsa = 0;
        for (int il = 0; il < cfg_.n_layer_all; ++il) {
            const bool rec = (il < cfg_.n_layer) ? (cfg_.recurrent[il] != 0) : false;
            if (!rec) ++n_qsa;
        }
        const int kv_dim = cfg_.n_head_kv * cfg_.key_length;
        const int idx_dim = cfg_.indexer_head_size;
        const size_t per_layer_q8 = 2ull * static_cast<size_t>(max_ctx) *
                                    (static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_dim / 32) * 2);
        const size_t per_layer_q4 = 2ull * static_cast<size_t>(max_ctx) *
                                    (static_cast<size_t>(kv_dim / 2) + static_cast<size_t>(kv_dim / 32) * 2);
        const size_t idx_pool_bytes = static_cast<size_t>(n_qsa) * static_cast<size_t>(max_ctx / 4 + 4) * idx_dim * 4;
        const size_t base_state = static_cast<size_t>(n_qsa) * (static_cast<size_t>(std::min(max_ctx, 4096)) * idx_dim * 4);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { free_b = 0; total_b = 0; }
        const size_t reserve = static_cast<size_t>(2304) * 1024 * 1024;
        const size_t need8 = static_cast<size_t>(n_qsa) * per_layer_q8 + idx_pool_bytes + base_state + reserve;
        const size_t need4 = static_cast<size_t>(n_qsa) * per_layer_q4 + idx_pool_bytes + base_state + reserve;
        const bool force_q4 = std::getenv("ZEUS_KV_Q4") != nullptr;
        const bool force_q8 = std::getenv("ZEUS_KV_Q8") != nullptr;
        const bool force_fp32 = std::getenv("ZEUS_KV_FP32") != nullptr;
        const bool force_stream = std::getenv("ZEUS_KV_STREAM") != nullptr;
        const bool no_stream = std::getenv("ZEUS_KV_NO_STREAM") != nullptr;
        int mode = 32;
        bool stream = false;
        if (max_ctx > 8192) {
            if (free_b >= need8) {
                mode = 8;
            } else if (no_stream) {
                mode = 4;
            } else {
                mode = 8;
                stream = true;   // не влезает в VRAM: int8 KV в pinned host RAM + резидентные слоты
            }
        }
        if (force_fp32) { mode = 32; stream = false; }
        else if (force_q4) { mode = 4; if (stream && no_stream) stream = false; }
        else if (force_q8) { mode = 8; if (stream && no_stream) stream = false; }
        if (force_stream && mode != 32) stream = true;
        kv_bits_ = mode;
        kv_q4_ = (mode != 32);
        kv_stream_ = stream;
        kv_slots_ = 0;
        kv_resident_cells_ = 0;
        stream_nblocks_ = 0;
        if (kv_stream_) {
            // Слоты: страница = 4 ячейки = один indexer-блок. Должно хватать на объединение выборок
            // всех строк verify-батча (до BMAX) в одном resolve-вызове.
            const int top_blocks = cfg_.indexer_top_k / 4 + 2;
            const int req_blocks = (BMAX + 1) * top_blocks + 64;
            const int min_cells = ((req_blocks * 4 + 1023) / 1024) * 1024;
            int cells = 81920;
            if (const char* rs = std::getenv("ZEUS_KV_RESIDENT")) {
                const int v = std::atoi(rs);
                if (v > 0) cells = v;
            }
            if (cells < min_cells) cells = min_cells;
            const int total_blocks = (max_ctx + 3) / 4 + 2;
            const int blocks = cells / 4;
            kv_slots_ = blocks;
            kv_resident_cells_ = blocks * 4;
            stream_nblocks_ = total_blocks;
        }
        if (std::getenv("ZEUS_KV_DEBUG") != nullptr) {
            std::fprintf(stderr, "[kv] max_ctx=%d mode=q%d stream=%d slots=%d nblocks=%d free=%.2f GiB q8=%.2f q4=%.2f pool=%.2f base=%.2f host=%.2f GiB\n",
                         max_ctx, mode, static_cast<int>(kv_stream_), kv_slots_, stream_nblocks_,
                         free_b / 1073741824.0, static_cast<size_t>(n_qsa) * per_layer_q8 / 1073741824.0,
                         static_cast<size_t>(n_qsa) * per_layer_q4 / 1073741824.0, idx_pool_bytes / 1073741824.0,
                         base_state / 1073741824.0, static_cast<double>(max_ctx) * n_qsa * 2.0 *
                         ((mode == 4 ? (kv_dim / 2) : kv_dim) + (kv_dim / 32) * 2.0) / 1073741824.0);
        }
    }

    void upload_all() {
        const auto t0 = std::chrono::steady_clock::now();
        upload_tensor(out_hc_norm_, "output_hc_norm.weight");
        upload_tensor(out_hc_down_, "output_hc_down.weight");
        upload_tensor(out_hc_up_, "output_hc_up.weight");
        upload_tmat(t_out_hc_down_, "output_hc_down.weight");
        upload_tmat(t_out_hc_up_, "output_hc_up.weight");
        upload_tensor(output_, "output.weight", true);
        const int n_all = cfg_.n_layer_all;
        L.assign(n_all, DevLayer{});
        for (int il = 0; il < n_all; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            DevLayer& d = L[il];
            d.recurrent = (il < cfg_.n_layer) ? (cfg_.recurrent[il] != 0) : false;
            d.is_ple = (il < cfg_.n_layer) ? (cfg_.is_ple_layer[il] != 0) : false;
            upload_tensor(d.hc_attn_norm, b + "hc_attn_norm.weight");
            upload_tensor(d.hc_attn_down_inject, b + "hc_attn_down_inject.weight");
            upload_tensor(d.hc_attn_up, b + "hc_attn_up.weight");
            upload_tensor(d.hc_ffn_norm, b + "hc_ffn_norm.weight");
            upload_tensor(d.hc_ffn_down_inject, b + "hc_ffn_down_inject.weight");
            upload_tensor(d.hc_ffn_up, b + "hc_ffn_up.weight");
            upload_tensor(d.gate_inp, b + "ffn_gate_inp.weight");
            upload_tensor(d.gate_inp_shexp, b + "ffn_gate_inp_shexp.weight");
            upload_tensor(d.gate_shexp, b + "ffn_gate_shexp.weight", true);
            upload_tensor(d.up_shexp, b + "ffn_up_shexp.weight", true);
            upload_tensor(d.down_shexp, b + "ffn_down_shexp.weight", true);
            upload_tensor(d.gate_exps, b + "ffn_gate_exps.weight");
            upload_tensor(d.up_exps, b + "ffn_up_exps.weight");
            upload_tensor(d.down_exps, b + "ffn_down_exps.weight");
            if (d.recurrent) {
                upload_tensor(d.wqkv, b + "attn_qkv_gate.weight", true);
                upload_tensor(d.beta_alpha, b + "ssm_beta_alpha.weight");
                upload_tensor(d.conv1d, b + "ssm_conv1d.weight");
                upload_tensor(d.dt, b + "ssm_dt.bias");
                upload_tensor(d.ssm_a, b + "ssm_a");
                upload_tensor(d.ssm_norm, b + "ssm_norm.weight");
                upload_tensor(d.ssm_out, b + "ssm_out.weight", true);
            } else {
                upload_tensor(d.attn_q, b + "attn_q.weight", true);
                upload_tensor(d.attn_k, b + "attn_k.weight", true);
                upload_tensor(d.attn_v, b + "attn_v.weight", true);
                upload_tensor(d.attn_output, b + "attn_output.weight", true);
                upload_tensor(d.attn_q_norm, b + "attn_q_norm.weight");
                upload_tensor(d.attn_k_norm, b + "attn_k_norm.weight");
                upload_tensor(d.idx_q_proj, b + "indexer.q_proj.weight");
                upload_tensor(d.idx_k_proj, b + "indexer.k_proj.weight");
                upload_tensor(d.idx_q_norm, b + "indexer.q_norm.weight");
                upload_tensor(d.idx_k_norm, b + "indexer.k_norm.weight");
            }
            if (d.is_ple) {
                upload_tensor(d.ple_key, b + "ple_key.weight");
                upload_tensor(d.ple_value, b + "ple_value.weight");
                upload_tensor(d.ple_norm_key, b + "ple_norm_key.weight");
                upload_tensor(d.ple_norm_query, b + "ple_norm_query.weight");
                upload_tensor(d.ple_norm_conv, b + "ple_norm_conv.weight");
                upload_tensor(d.ple_conv1d, b + "ple_conv1d.weight");
            }
            upload_tmat(d.t_hc_ad, b + "hc_attn_down_inject.weight");
            upload_tmat(d.t_hc_au, b + "hc_attn_up.weight", cfg_.hc);
            upload_tmat(d.t_hc_fd, b + "hc_ffn_down_inject.weight");
            upload_tmat(d.t_hc_fu, b + "hc_ffn_up.weight", cfg_.hc);
            upload_tmat(d.t_router, b + "ffn_gate_inp.weight");
            upload_tmat(d.t_gate_shexp, b + "ffn_gate_shexp.weight");
            upload_tmat(d.t_up_shexp, b + "ffn_up_shexp.weight");
            upload_tmat(d.t_down_shexp, b + "ffn_down_shexp.weight");
            upload_tmat_gu(d.t_shexp_gu, b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight");
            upload_tmat(d.t_sgate_inp, b + "ffn_gate_inp_shexp.weight");
            if (d.recurrent) upload_tmat(d.t_beta, b + "ssm_beta_alpha.weight");
            else {
                upload_tmat(d.t_attn_k, b + "attn_k.weight");
                upload_tmat(d.t_attn_v, b + "attn_v.weight");
                upload_tmat(d.t_idx_q, b + "indexer.q_proj.weight");
                upload_tmat(d.t_idx_k, b + "indexer.k_proj.weight");
            }
            if (d.is_ple) {
                upload_tmat(d.t_ple_key, b + "ple_key.weight");
                upload_tmat(d.t_ple_value, b + "ple_value.weight");
            }
            if (d.gate_exps.p) {
                if (d.gate_exps.type != d.up_exps.type) throw std::runtime_error("moe: gate/up expert types differ");
                (void)k_supported_check(d.gate_exps.type);
                (void)k_supported_check(d.down_exps.type);
            }
            if (il == cfg_.n_layer) {
                upload_tensor(nextn_eh_proj_, b + "nextn.eh_proj.weight", true);
                upload_tensor(nextn_enorm_, b + "nextn.enorm.weight");
                upload_tensor(nextn_hnorm_, b + "nextn.hnorm.weight");
                upload_tensor(nextn_head_norm_, b + "nextn.hc_head_norm.weight");
                upload_tensor(nextn_head_down_, b + "nextn.hc_head_down.weight", true);
                upload_tensor(nextn_head_up_, b + "nextn.hc_head_up.weight", true);
            }
        }
        // token_embd (хост)
        GgufType tt = GgufType::UNKNOWN;
        std::vector<uint64_t> dims;
        uint64_t nb = 0;
        token_embd_ptr_ = model_.tensor_ptr("token_embd.weight", &tt, &dims, &nb);
        token_embd_type_ = tt;
        const TypeTraits tr = gguf_type_traits(tt);
        token_embd_row_bytes_ = static_cast<size_t>((cfg_.n_embd / tr.block) * tr.bytes);
        ple_table_ = model_.ple_table_ptr(&ple_table_type_);
        if (ple_table_) {
            const TypeTraits ptr = gguf_type_traits(ple_table_type_);
            ple_row_bytes_ = static_cast<int>((cfg_.ple_head_dim / ptr.block) * ptr.bytes);
        }
        if (output_.p && output_.type == static_cast<uint32_t>(GgufType::Q6_K) &&
            std::getenv("ZEUS_DRAFT_HEAD_Q6") == nullptr) {
            const size_t nb = static_cast<size_t>(cfg_.vocab) * (cfg_.n_embd / 256) * 144;
            ZCUDA_CHECK(cudaMalloc(&draft_head_q4_, nb));
            if (quantize_head_q6k_to_q4sym(output_.p, draft_head_q4_, cfg_.vocab, cfg_.n_embd, stream_) != 0)
                throw std::runtime_error("quantize_head_q6k_to_q4sym failed");
            vram_bytes_ += nb;
        }
        ZCUDA_CHECK(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        upload_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    static bool k_supported_check(uint32_t t) {
        switch (static_cast<GgufType>(t)) {
            case GgufType::Q4_K: case GgufType::IQ3_S: case GgufType::IQ2_XXS: case GgufType::IQ2_XS:
            case GgufType::IQ2_S: case GgufType::IQ3_XXS: case GgufType::IQ1_M: return true;
            default: throw std::runtime_error("moe expert type not supported: " + std::to_string(t));
        }
    }

    template <typename T>
    T* alloc(size_t n) {
        void* p = nullptr;
        ZCUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        vram_bytes_ += n * sizeof(T);
        ZCUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
        return static_cast<T*>(p);
    }

    void alloc_scratch() {
        const int ne = cfg_.n_embd, hc = cfg_.hc;
        const int hd = cfg_.key_length;
        const int nh = cfg_.n_head, nkv = cfg_.n_head_kv;
        const int q_dim = nh * hd, kv_dim = nkv * hd;
        const int d_state = cfg_.ssm_d_state;
        const int n_k_heads = cfg_.ssm_n_group;
        const int n_v_heads = cfg_.ssm_dt_rank;
        const int head_v_dim = cfg_.ssm_d_inner / n_v_heads;
        const int key_dim = d_state * n_k_heads;
        const int value_dim = cfg_.ssm_d_inner;
        const int conv_dim = key_dim * 2 + value_dim;
        const int idx_dim = cfg_.indexer_head_size;
        const int idx_h = cfg_.indexer_n_head;
        const int max_cells = cfg_.indexer_top_k + 8;
        d_x = alloc<float>(ne);
        d_res = alloc<float>(static_cast<size_t>(hc) * ne);
        d_xn = alloc<float>(static_cast<size_t>(hc) * ne);
        d_mixed = alloc<float>(ne);
        d_cur = alloc<float>(ne);
        d_ffn = alloc<float>(ne);
        d_lo_inj = alloc<float>(cfg_.hc_low_rank + hc);
        d_lo = alloc<float>(cfg_.hc_low_rank);
        d_gate_hc = alloc<float>(static_cast<size_t>(hc) * ne);
        d_inject = alloc<float>(hc);
        d_qfull = alloc<float>(2 * q_dim);
        d_q = alloc<float>(q_dim);
        d_gateA = alloc<float>(q_dim);
        d_k = alloc<float>(kv_dim);
        d_v = alloc<float>(kv_dim);
        d_attn = alloc<float>(q_dim);
        d_qkv = alloc<float>(conv_dim + value_dim);
        d_ba = alloc<float>(2 * n_v_heads);
        d_beta = alloc<float>(n_v_heads);
        d_gate = alloc<float>(n_v_heads);
        d_conv = alloc<float>(conv_dim);
        d_core = alloc<float>(value_dim);
        d_final = alloc<float>(value_dim);
        d_kraw = alloc<float>(idx_dim);
        d_iq = alloc<float>(idx_h * idx_dim);
        d_scores_pool = alloc<float>(max_ctx / 4 + 16);
        h_hist_cap_ = std::min(max_ctx, 1024);
        d_cells_scores = alloc<float>(static_cast<size_t>(nh) * max_cells);
        d_cells = alloc<int>(max_cells);
        d_meta = alloc<int>(4);
        const int hc_p = hc * ne;
        any_ple_ = false;
        for (int il = 0; il < cfg_.n_layer; ++il) if (cfg_.is_ple_layer[il]) any_ple_ = true;
        ple_emb_floats_ = cfg_.ple_n_heads * cfg_.ple_head_dim;
        d_ple_emb = alloc<float>(std::max(1, ple_emb_floats_));
        d_ple_key = alloc<float>(hc_p);
        d_ple_value = alloc<float>(ne);
        d_ple_kn = alloc<float>(hc_p);
        d_ple_qn = alloc<float>(hc_p);
        d_ple_gate = alloc<float>(hc);
        d_ple_gated = alloc<float>(hc_p);
        d_ple_normed = alloc<float>(hc_p);
        d_ple_conv = alloc<float>(hc_p);
        d_ple_cw = alloc<float>(std::max(1, cfg_.ple_conv_kernel * hc_p));
        d_moe_g = alloc<float>(cfg_.n_ff_exp);
        d_moe_u = alloc<float>(cfg_.n_ff_exp);
        d_moe_hid = alloc<float>(cfg_.n_ff_exp);
        d_moe_de = alloc<float>(ne);
        d_moe_sd = alloc<float>(ne);
        d_moe_sgate = alloc<float>(1);
        d_router = alloc<float>(cfg_.n_expert);
        d_moe_ids = alloc<int>(cfg_.n_expert_used);
        d_moe_w = alloc<float>(cfg_.n_expert_used);
        d_moe_hid_k = alloc<float>(static_cast<size_t>(cfg_.n_expert_used) * cfg_.n_ff_exp);
        d_moe_de_k = alloc<float>(static_cast<size_t>(cfg_.n_expert_used) * ne);
        d_logits = alloc<float>(cfg_.vocab);
        d_out_idx = alloc<int>(1);
        d_h_nextn = alloc<float>(static_cast<size_t>(hc) * ne);
        d_draft_hin_ = alloc<float>(static_cast<size_t>(hc) * ne);
        d_h_hist = alloc<float>(static_cast<size_t>(h_hist_cap_) * hc * ne);
        d_mtp_h = alloc<float>(static_cast<size_t>(hc) * ne);
        d_zero = alloc<float>(static_cast<size_t>(hc) * ne);
        d_e = alloc<float>(ne);
        d_enorm = alloc<float>(ne);
        d_ehnorm = alloc<float>(static_cast<size_t>(hc) * ne);
        d_eh_in = alloc<float>(static_cast<size_t>(hc) * 2 * ne);
        ZCUDA_CHECK(cudaHostAlloc(&pinned_x, static_cast<size_t>(ne) * sizeof(float), cudaHostAllocDefault));
        ZCUDA_CHECK(cudaHostAlloc(&pinned_ple, static_cast<size_t>(std::max(1, ple_emb_floats_)) * sizeof(float), cudaHostAllocDefault));
        ZCUDA_CHECK(cudaHostAlloc(&pinned_meta, 4 * sizeof(int), cudaHostAllocDefault));
        std::memset(pinned_meta, 0, 4 * sizeof(int));
        host_logits_.resize(cfg_.vocab);
        {
            const int lr = cfg_.hc_low_rank, nh2 = cfg_.n_head, nkv2 = cfg_.n_head_kv;
            const int qd = nh2 * cfg_.key_length, kvd = nkv2 * cfg_.key_length;
            const int max_pools_b = max_ctx / 4 + 32;
            const int max_cells_b = cfg_.indexer_top_k + 16;
            d_xb = alloc<float>(static_cast<size_t>(BMAX) * ne);
            d_resb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_xnb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_mixedb = alloc<float>(static_cast<size_t>(BMAX) * ne);
            d_xq_xnb_ = alloc<int8_t>(static_cast<size_t>(BMAX) * cfg_.hc * ne);
            d_xsc_xnb_ = alloc<float>(static_cast<size_t>(BMAX) * cfg_.hc * ne / 32);
            d_xq_lo_ = alloc<int8_t>(static_cast<size_t>(BMAX) * cfg_.hc_low_rank);
            d_xsc_lo_ = alloc<float>(static_cast<size_t>(BMAX) * cfg_.hc_low_rank / 32);
            d_xq_mixed_ = alloc<int8_t>(static_cast<size_t>(BMAX) * ne);
            d_xsc_mixed_ = alloc<float>(static_cast<size_t>(BMAX) * (ne / 8));
            d_xsum_mixed_ = alloc<int16_t>(static_cast<size_t>(BMAX) * (ne / 8));
            d_curb = alloc<float>(static_cast<size_t>(BMAX) * ne);
            d_ffnb = alloc<float>(static_cast<size_t>(BMAX) * ne);
            d_lo_injb = alloc<float>(static_cast<size_t>(BMAX) * (lr + hc));
            d_lob = alloc<float>(static_cast<size_t>(BMAX) * lr);
            d_injectb = alloc<float>(static_cast<size_t>(BMAX) * hc);
            d_gate_hcb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_hc_part_ = alloc<float>(static_cast<size_t>(8) * BMAX * (lr + hc));
            d_qkvb = alloc<float>(static_cast<size_t>(BMAX) * (conv_dim + value_dim));
            d_bab = alloc<float>(static_cast<size_t>(BMAX) * 2 * n_v_heads);
            d_betab = alloc<float>(static_cast<size_t>(BMAX) * n_v_heads);
            d_gateb = alloc<float>(static_cast<size_t>(BMAX) * n_v_heads);
            d_convb = alloc<float>(static_cast<size_t>(BMAX) * conv_dim);
            d_coreb = alloc<float>(static_cast<size_t>(BMAX) * value_dim);
            d_finalb = alloc<float>(static_cast<size_t>(BMAX) * value_dim);
            d_qfullb = alloc<float>(static_cast<size_t>(BMAX) * 2 * qd);
            d_qb = alloc<float>(static_cast<size_t>(BMAX) * qd);
            d_gateAb = alloc<float>(static_cast<size_t>(BMAX) * qd);
            d_kb = alloc<float>(static_cast<size_t>(BMAX) * kvd);
            d_vb = alloc<float>(static_cast<size_t>(BMAX) * kvd);
            d_attnb = alloc<float>(static_cast<size_t>(BMAX) * qd);
            d_krawb = alloc<float>(static_cast<size_t>(BMAX) * idx_dim);
            d_iqb = alloc<float>(static_cast<size_t>(BMAX) * idx_h * idx_dim);
            d_scores_poolb = alloc<float>(static_cast<size_t>(BMAX) * max_pools_b);
            d_cellsb = alloc<int>(static_cast<size_t>(BMAX) * max_cells_b);
            d_ncellsb = alloc<int>(BMAX);
            d_cells_scoresb = alloc<float>(static_cast<size_t>(BMAX) * nh2 * max_cells_b);
            d_ple_embb = alloc<float>(static_cast<size_t>(BMAX) * std::max(1, ple_emb_floats_));
            d_ple_keyb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_ple_valueb = alloc<float>(static_cast<size_t>(BMAX) * ne);
            d_ple_knb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_ple_qnb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_ple_gateb = alloc<float>(static_cast<size_t>(BMAX) * hc);
            d_ple_gatedb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_ple_normedb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_ple_convb = alloc<float>(static_cast<size_t>(BMAX) * hc * ne);
            d_routerb = alloc<float>(static_cast<size_t>(BMAX) * cfg_.n_expert);
            d_moe_idsb = alloc<int>(static_cast<size_t>(BMAX) * cfg_.n_expert_used);
            d_moe_wb = alloc<float>(static_cast<size_t>(BMAX) * cfg_.n_expert_used);
            d_moe_gb = alloc<float>(static_cast<size_t>(BMAX) * cfg_.n_ff_shexp);
            d_moe_ub = alloc<float>(static_cast<size_t>(BMAX) * cfg_.n_ff_shexp);
            d_moe_hidb = alloc<float>(static_cast<size_t>(BMAX) * cfg_.n_ff_shexp);
            d_moe_hid_k = alloc<float>(static_cast<size_t>(BMAX) * cfg_.n_expert_used * cfg_.n_ff_exp);
            d_xq_hid_ = alloc<int8_t>(static_cast<size_t>(BMAX) * cfg_.n_expert_used * cfg_.n_ff_exp);
            d_xsc_hid_ = alloc<float>(static_cast<size_t>(BMAX) * cfg_.n_expert_used * (cfg_.n_ff_exp / 8));
            d_moe_de_k = alloc<float>(static_cast<size_t>(BMAX) * cfg_.n_expert_used * ne);
            d_moe_sdb = alloc<float>(static_cast<size_t>(BMAX) * ne);
            d_moe_sgateb = alloc<float>(BMAX);
            d_shexp_gu_ = alloc<float>(static_cast<size_t>(BMAX) * 2 * cfg_.n_ff_shexp);
            d_logitsb = alloc<float>(static_cast<size_t>(BMAX) * cfg_.vocab);
            d_out_idxb = alloc<int>(BMAX);
            d_meta_b = alloc<int>(4);
            d_tpartial_ = alloc<float>(static_cast<size_t>(64) * BMAX * 1024);
            d_tpartial2_ = alloc<float>(static_cast<size_t>(64) * BMAX * 1024);
            d_argmax_val_ = alloc<float>(static_cast<size_t>(BMAX) * ARGMAX_NBLK);
            d_argmax_idx_ = alloc<int>(static_cast<size_t>(BMAX) * ARGMAX_NBLK);
            d_draft_vocab_ = alloc<int>(cfg_.vocab);
            ZCUDA_CHECK(cudaHostAlloc(&pinned_meta_b, 4 * sizeof(int), cudaHostAllocDefault));
            std::memset(pinned_meta_b, 0, 4 * sizeof(int));
            ZCUDA_CHECK(cudaHostAlloc(&pinned_xb, static_cast<size_t>(BMAX) * ne * sizeof(float), cudaHostAllocDefault));
            ZCUDA_CHECK(cudaHostAlloc(&pinned_pleb, static_cast<size_t>(BMAX) * std::max(1, ple_emb_floats_) * sizeof(float), cudaHostAllocDefault));
        }
        argmax_fast(d_logitsb, cfg_.vocab, d_out_idxb, BMAX);
        router_topk_warp_kernel<<<BMAX, 32, 0, stream_>>>(d_routerb, cfg_.n_expert, cfg_.n_expert_used, 1.0f,
                                                                    d_moe_idsb, d_moe_wb);
        if (L[0].gate_inp_shexp.p)
            dot_row_batched_kernel<<<BMAX, 256, 0, stream_>>>(static_cast<const float*>(L[0].gate_inp_shexp.p), d_mixedb,
                                                               d_moe_sgateb, BMAX, cfg_.n_embd);
        if (L[0].hc_attn_norm.p && cfg_.n_embd == 2048)
            hc_combine_norm_kernel<<<BMAX * cfg_.hc, 256, 0, stream_>>>(d_resb, d_curb, d_injectb,
                                                                        static_cast<const float*>(L[0].hc_attn_norm.p),
                                                                        d_xnb, BMAX, cfg_.hc, cfg_.n_embd, cfg_.rms_eps);
        rmsnorm_group_vec_kernel<<<BMAX * cfg_.hc, 256, 0, stream_>>>(d_resb, static_cast<const float*>(L[0].hc_attn_norm.p),
                                                                        d_xnb, cfg_.n_embd, cfg_.hc, cfg_.rms_eps);
        ZCUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void alloc_state() {
        const int n = cfg_.n_layer_all;
        kcache_.assign(n, nullptr); vcache_.assign(n, nullptr);
        kq_.assign(n, nullptr); vq_.assign(n, nullptr);
        ks_.assign(n, nullptr); vs_.assign(n, nullptr);
        idx_raw_.assign(n, nullptr); idx_pool_.assign(n, nullptr);
        pt_.assign(n, nullptr); slot_block_.assign(n, nullptr); slot_stamp_.assign(n, nullptr);
        slot_ref_.assign(n, nullptr); miss_block_.assign(n, nullptr); miss_slot_.assign(n, nullptr);
        ctl_.assign(n, nullptr);
        hkq_.assign(n, nullptr); hvq_.assign(n, nullptr); hks_.assign(n, nullptr); hvs_.assign(n, nullptr);
        cpukq_.assign(n, nullptr); cpuvq_.assign(n, nullptr); cpuk_s_.assign(n, nullptr); cpuv_s_.assign(n, nullptr);
        conv_state_.assign(n, nullptr); ssm_state_.assign(n, nullptr); ple_state_.assign(n, nullptr);
        snap_state_.assign(n, nullptr); snap_conv_.assign(n, nullptr); snap_ple_.assign(n, nullptr);
        const int ne = cfg_.n_embd, hc = cfg_.hc;
        const int kv_dim = cfg_.n_head_kv * cfg_.key_length;
        const int idx_dim = cfg_.indexer_head_size;
        const int d_state = cfg_.ssm_d_state;
        const int n_v_heads = cfg_.ssm_dt_rank;
        const int head_v_dim = cfg_.ssm_d_inner / n_v_heads;
        const int key_dim = d_state * cfg_.ssm_n_group;
        const int value_dim = cfg_.ssm_d_inner;
        const int conv_channels = key_dim * 2 + value_dim;
        const int max_pools = max_ctx / 4 + 4;
        idx_raw_cap_ = std::min(max_ctx, 4096);
        for (int il = 0; il < n; ++il) {
            const bool rec = (il < cfg_.n_layer) ? (cfg_.recurrent[il] != 0) : false;
            if (rec) {
                conv_state_[il] = alloc<float>(static_cast<size_t>(cfg_.ssm_d_conv - 1) * conv_channels);
                ssm_state_[il] = alloc<float>(static_cast<size_t>(n_v_heads) * d_state * head_v_dim);
                snap_conv_[il] = alloc<float>(static_cast<size_t>(snap_rows_) * (cfg_.ssm_d_conv - 1) * conv_channels);
                snap_state_[il] = alloc<float>(static_cast<size_t>(snap_rows_) * n_v_heads * d_state * head_v_dim);
            } else {
                if (kv_q4_) {
                    const int rowb = (kv_bits_ == 8) ? kv_dim : (kv_dim / 2);
                    const int nsc = kv_dim / 32;
                    if (kv_stream_) {
                        // VRAM: пул резидентных слотов (страница = 4 строки); host: полная identity-копия в pinned RAM
                        kq_[il] = alloc<uint8_t>(static_cast<size_t>(kv_resident_cells_) * rowb);
                        vq_[il] = alloc<uint8_t>(static_cast<size_t>(kv_resident_cells_) * rowb);
                        ks_[il] = alloc<__half>(static_cast<size_t>(kv_resident_cells_) * nsc);
                        vs_[il] = alloc<__half>(static_cast<size_t>(kv_resident_cells_) * nsc);
                        hkq_[il] = alloc_pinned_mapped<uint8_t>(static_cast<size_t>(max_ctx) * rowb, &cpukq_[il], "kv.kq");
                        hvq_[il] = alloc_pinned_mapped<uint8_t>(static_cast<size_t>(max_ctx) * rowb, &cpuvq_[il], "kv.vq");
                        hks_[il] = alloc_pinned_mapped<__half>(static_cast<size_t>(max_ctx) * nsc, &cpuk_s_[il], "kv.ks");
                        hvs_[il] = alloc_pinned_mapped<__half>(static_cast<size_t>(max_ctx) * nsc, &cpuv_s_[il], "kv.vs");
                        pt_[il] = alloc<int32_t>(stream_nblocks_);
                        slot_block_[il] = alloc<int32_t>(kv_slots_);
                        slot_stamp_[il] = alloc<int32_t>(kv_slots_);
                        slot_ref_[il] = alloc<int32_t>(kv_slots_);
                        miss_block_[il] = alloc<int32_t>(kv_slots_);
                        miss_slot_[il] = alloc<int32_t>(kv_slots_);
                        ctl_[il] = alloc<int32_t>(16);
                    } else {
                        const size_t plane = static_cast<size_t>(max_ctx) * rowb;
                        kq_[il] = alloc<uint8_t>(plane);
                        vq_[il] = alloc<uint8_t>(plane);
                        ks_[il] = alloc<__half>(static_cast<size_t>(max_ctx) * nsc);
                        vs_[il] = alloc<__half>(static_cast<size_t>(max_ctx) * nsc);
                    }
                } else {
                    kcache_[il] = alloc<float>(static_cast<size_t>(max_ctx) * kv_dim);
                    vcache_[il] = alloc<float>(static_cast<size_t>(max_ctx) * kv_dim);
                }
                idx_raw_[il] = alloc<float>(static_cast<size_t>(idx_raw_cap_) * idx_dim);
                idx_pool_[il] = alloc<float>(static_cast<size_t>(max_pools) * idx_dim);
            }
            if (il < cfg_.n_layer && cfg_.is_ple_layer[il]) {
                const int hist = (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram_size;
                ple_state_[il] = alloc<float>(static_cast<size_t>(hist) * hc * ne);
                snap_ple_[il] = alloc<float>(static_cast<size_t>(snap_rows_) * hist * hc * ne);
            }
        }
        if (kv_stream_) {
            // staging-пул одного QSA-слоя для prompt-пути (identity layout, полный max_ctx)
            const int rowb = (kv_bits_ == 8) ? kv_dim : (kv_dim / 2);
            const int nsc = kv_dim / 32;
            skq_ = alloc<uint8_t>(static_cast<size_t>(max_ctx) * rowb);
            svq_ = alloc<uint8_t>(static_cast<size_t>(max_ctx) * rowb);
            sks_ = alloc<__half>(static_cast<size_t>(max_ctx) * nsc);
            svs_ = alloc<__half>(static_cast<size_t>(max_ctx) * nsc);
            stream_invalidate_all();
        }
    }

    void prepare_ple() {
        // конвертация BF16 conv-веса PLE в F32 (один PLE-слой в модели; для нескольких — предупреждение)
        int cnt = 0;
        for (int il = 0; il < cfg_.n_layer; ++il) if (L[il].is_ple) cnt++;
        if (cnt > 1) throw std::runtime_error("PLE: more than one PLE layer not supported");
        for (int il = 0; il < cfg_.n_layer; ++il) {
            if (!L[il].is_ple) continue;
            const int n = cfg_.ple_conv_kernel * cfg_.hc * cfg_.n_embd;
            if (L[il].ple_conv1d.gt() == GgufType::BF16) {
                bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(static_cast<const __nv_bfloat16*>(L[il].ple_conv1d.p), d_ple_cw, n);
            } else if (L[il].ple_conv1d.gt() == GgufType::F32) {
                ZCUDA_CHECK(cudaMemcpyAsync(d_ple_cw, L[il].ple_conv1d.p, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            } else {
                throw std::runtime_error("ple_conv1d type not supported");
            }
        }
        ZCUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void gemv(const DevTensor& W, const float* x, float* y, int rows, int cols, size_t byte_off = 0) {
        const int rc = gemv_dispatch(W.type, static_cast<const uint8_t*>(W.p) + byte_off, x, y, rows, cols);
        if (rc != 0) throw std::runtime_error("gemv_dispatch failed rc=" + std::to_string(rc) + " type=" + std::to_string(W.type));
    }

    bool tgemv_if(const TMat& tm, const float* x, float* y, int M, cudaStream_t st = nullptr,
                  float* part = nullptr) {
        if (tm.kind < 0) return false;
        const int rc = tgemv(tm.kind, tm.data, tm.scales, x, y, part ? part : d_tpartial_, M, tm.rows, tm.cols,
                             st ? st : stream_);
        if (rc != 0) throw std::runtime_error("tgemv rc=" + std::to_string(rc) + " kind=" + std::to_string(tm.kind));
        return true;
    }

    // ====== операции шага (все запуски — в stream_, пригодны для захвата в граф) ======

    void argmax_fast(const float* logits, int n, int* out, int M) {
        argmax_part_kernel<<<dim3(ARGMAX_NBLK, M), 256, 0, stream_>>>(logits, n, d_argmax_val_, d_argmax_idx_,
                                                                       ARGMAX_NBLK);
        argmax_reduce_kernel<<<M, 128, 0, stream_>>>(d_argmax_val_, d_argmax_idx_, ARGMAX_NBLK, out);
    }

    void draft_vocab_add(int t) {
        if (!use_draft_vocab_ || t < 0 || t >= cfg_.vocab) return;
        if (draft_vocab_.size() >= static_cast<size_t>(cfg_.vocab)) return;
        if (draft_vocab_in_.empty()) draft_vocab_in_.assign(static_cast<size_t>(cfg_.vocab), 0);
        if (draft_vocab_in_[t]) return;
        draft_vocab_in_[t] = 1;
        draft_vocab_.push_back(t);
        draft_vocab_dirty_ = true;
    }

    void hc_mix(const float* res, const DevTensor& norm, const DevTensor& down, const TMat& tdown,
                bool down_has_inject, const DevTensor& up, const TMat& tup, float* mixed, float* inject_out) {
        const int ne = cfg_.n_embd, hc = cfg_.hc, lr = cfg_.hc_low_rank;
        const int hc_dim = hc * ne;
        rmsnorm_kernel<<<hc, 256, 0, stream_>>>(res, static_cast<const float*>(norm.p), d_xn, ne, cfg_.rms_eps);
        const int rows_down = lr + (down_has_inject ? hc : 0);
        if (down_has_inject && inject_out && tdown.kind == 1 && tup.kind == 1 && tdown.rows == rows_down) {
            int rc = hc_down_apply_q8(tdown.data, tdown.scales, d_xn, d_lo, inject_out, d_tpartial_, 1, rows_down,
                                      hc_dim, lr, hc, stream_);
            if (rc != 0) throw std::runtime_error("hc_down_apply_q8(single) rc=" + std::to_string(rc));
            rc = hc_up_fuse_q8(tup.data, tup.scales, d_lo, d_xn, mixed, 1, hc_dim, lr, hc, stream_);
            if (rc != 0) throw std::runtime_error("hc_up_fuse_q8(single) rc=" + std::to_string(rc));
            return;
        } else if (down_has_inject && inject_out && tdown.kind >= 0 && tup.kind >= 0 && tdown.rows == rows_down) {
            tgemv_if(tdown, d_xn, d_lo_inj, 1);
            hc_apply_kernel<<<(rows_down + 255) / 256, 256, 0, stream_>>>(d_lo_inj, d_lo, inject_out, 1, lr, hc,
                                                                          1.0f / hc);
            tgemv_if(tup, d_lo, d_gate_hc, 1);
        } else if (!down_has_inject && tdown.kind >= 0 && tup.kind >= 0 && tdown.rows == lr) {
            tgemv_if(tdown, d_xn, d_lo_inj, 1);
            scale_silu_kernel<<<(lr + 255) / 256, 256, 0, stream_>>>(d_lo_inj, 1.0f / static_cast<float>(hc), lr);
            tgemv_if(tup, d_lo_inj, d_gate_hc, 1);
        } else if (down_has_inject && inject_out && down.gt() == GgufType::Q8_0 && up.gt() == GgufType::Q8_0 &&
            (hc_dim % (8 * 32)) == 0 && lr <= 1024) {
            const int split = 8;
            int rc = hc_down_q8_split(down.p, d_xn, d_hc_part_, 1, rows_down, hc_dim, split, stream_);
            if (rc != 0) throw std::runtime_error("hc_down_q8_split(single) rc=" + std::to_string(rc));
            rc = hc_prep_reduce(d_hc_part_, d_lo, inject_out, 1, lr, hc, split, 1.0f / hc, stream_);
            if (rc != 0) throw std::runtime_error("hc_prep_reduce(single) rc=" + std::to_string(rc));
            rc = hc_up_q8(up.p, d_lo, d_gate_hc, 1, hc_dim, lr, stream_);
            if (rc != 0) throw std::runtime_error("hc_up_q8(single) rc=" + std::to_string(rc));
        } else {
            gemv(down, d_xn, d_lo_inj, rows_down, hc_dim);
            if (inject_out && down_has_inject) {
                scale_kernel<<<1, 32, 0, stream_>>>(d_lo_inj + lr, 1.0f / static_cast<float>(hc), hc);
                copy_f32_kernel<<<1, 32, 0, stream_>>>(inject_out, d_lo_inj + lr, hc);
            }
            scale_silu_kernel<<<(lr + 255) / 256, 256, 0, stream_>>>(d_lo_inj, 1.0f / static_cast<float>(hc), lr);
            gemv(up, d_lo_inj, d_gate_hc, hc_dim, lr);
        }
        rmsnorm_mean_gate_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_xn, d_gate_hc, mixed, hc, ne);
    }

    void step_gdn(int il, const float* h) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd;
        const int d_state = cfg_.ssm_d_state;
        const int n_k_heads = cfg_.ssm_n_group;
        const int n_v_heads = cfg_.ssm_dt_rank;
        const int head_v_dim = cfg_.ssm_d_inner / n_v_heads;
        const int key_dim = d_state * n_k_heads;
        const int value_dim = cfg_.ssm_d_inner;
        const int conv_dim = key_dim * 2 + value_dim;
        const int K = cfg_.ssm_d_conv;
        gemv(d.wqkv, h, d_qkv, conv_dim + value_dim, ne);
        if (!tgemv_if(d.t_beta, h, d_ba, 1)) gemv(d.beta_alpha, h, d_ba, 2 * n_v_heads, ne);
        gdn_gates_kernel<<<1, 32, 0, stream_>>>(d_ba, static_cast<const float*>(d.dt.p), static_cast<const float*>(d.ssm_a.p),
                                                d_beta, d_gate, n_v_heads);
        gdn_conv_kernel<<<(conv_dim + 255) / 256, 256, 0, stream_>>>(d_qkv, static_cast<const float*>(d.conv1d.p),
                                                                     conv_state_[il], d_conv, conv_dim, K);
        l2norm_heads_kernel<<<n_k_heads, 128, 0, stream_>>>(d_conv, d_state, cfg_.rms_eps);
        l2norm_heads_kernel<<<n_k_heads, 128, 0, stream_>>>(d_conv + key_dim, d_state, cfg_.rms_eps);
        gdn_step_kernel<<<dim3(n_v_heads, head_v_dim / 32), 32, 0, stream_>>>(
            d_conv, d_conv + key_dim, d_conv + 2 * key_dim, d_beta, d_gate, ssm_state_[il], d_core, d_state,
            head_v_dim, n_v_heads, n_k_heads);
        gated_norm_kernel<<<n_v_heads, 128, 0, stream_>>>(d_core, d_qkv + conv_dim, static_cast<const float*>(d.ssm_norm.p),
                                                          d_final, head_v_dim, cfg_.rms_eps, 1);
        gemv(d.ssm_out, d_final, d_cur, ne, value_dim);
    }

    void stream_resolve(int il, const int* cells, const int* ncells, int n_rows, int cell_stride) {
        if (!kv_stream_) return;
        const int kv_dim = cfg_.n_head_kv * cfg_.key_length;
        kv_stream_resolve_kernel<<<1, 1024, 0, stream_>>>(
            pt_[il], slot_block_[il], slot_stamp_[il], miss_block_[il], miss_slot_[il], ctl_[il], kv_slots_,
            cells, ncells, n_rows, cell_stride);
        kv_stream_copy_kernel<<<128, 256, 0, stream_>>>(
            hkq_[il], hvq_[il], hks_[il], hvs_[il], kq_[il], vq_[il], ks_[il], vs_[il],
            miss_block_[il], miss_slot_[il], ctl_[il], kv_dim, kv_bits_);
    }

    void step_attn(int il, const float* cur) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd;
        const int nh = cfg_.n_head, nkv = cfg_.n_head_kv;
        const int hd = cfg_.key_length;
        const int q_dim = nh * hd, kv_dim = nkv * hd;
        const int idx_dim = cfg_.indexer_head_size;
        const int idx_h = cfg_.indexer_n_head;
        const int ratio = cfg_.compress_ratio[il] > 0 ? cfg_.compress_ratio[il] : 4;
        // indexer k текущего токена -> raw[pos]; пул обновляется ядром по meta[0]
        if (!tgemv_if(d.t_idx_k, cur, d_kraw, 1)) gemv(d.idx_k_proj, cur, d_kraw, idx_dim, ne);
        store_at_pos_ring_kernel<<<(idx_dim + 255) / 256, 256, 0, stream_>>>(idx_raw_[il], d_kraw, d_meta, idx_dim,
                                                                             idx_raw_cap_);
        idx_pool_update_kernel<<<1, idx_dim, 0, stream_>>>(idx_raw_[il], static_cast<const float*>(d.idx_k_norm.p),
                                                           idx_pool_[il], d_meta, ratio, idx_dim,
                                                           cfg_.rms_eps, cfg_.n_rot, cfg_.rope_freq_base, idx_raw_cap_);
        // indexer q
        if (!tgemv_if(d.t_idx_q, cur, d_iq, 1)) gemv(d.idx_q_proj, cur, d_iq, idx_h * idx_dim, ne);
        head_rmsnorm_kernel<<<idx_h, 128, 0, stream_>>>(d_iq, static_cast<const float*>(d.idx_q_norm.p), idx_dim, cfg_.rms_eps);
        rope_partial_dyn_kernel<<<idx_h, cfg_.n_rot / 2, 0, stream_>>>(d_iq, idx_dim, cfg_.n_rot, d_meta, cfg_.rope_freq_base);
        // скоры пулов и выбор ячеек (на GPU)
        idx_score_warp_kernel<<<dim3(128, 1), 256, 0, stream_>>>(d_iq, idx_pool_[il], d_scores_pool,
                                                               d_meta, 0, ratio, idx_h, idx_dim, 0);
        qsa_select_cells_kernel<<<1, 512, 0, stream_>>>(d_scores_pool, d_meta, d_cells, ratio, cfg_.indexer_top_k, max_ctx);
        // Q/K/V
        gemv(d.attn_q, cur, d_qfull, 2 * q_dim, ne);
        split_qgate_kernel<<<(q_dim + 255) / 256, 256, 0, stream_>>>(d_qfull, d_q, d_gateA, nh, hd);
        if (!tgemv_if(d.t_attn_k, cur, d_k, 1)) gemv(d.attn_k, cur, d_k, kv_dim, ne);
        if (!tgemv_if(d.t_attn_v, cur, d_v, 1)) gemv(d.attn_v, cur, d_v, kv_dim, ne);
        head_rmsnorm_kernel<<<nh, 256, 0, stream_>>>(d_q, static_cast<const float*>(d.attn_q_norm.p), hd, cfg_.rms_eps);
        head_rmsnorm_kernel<<<nkv, 256, 0, stream_>>>(d_k, static_cast<const float*>(d.attn_k_norm.p), hd, cfg_.rms_eps);
        rope_partial_dyn_kernel<<<nh, cfg_.n_rot / 2, 0, stream_>>>(d_q, hd, cfg_.n_rot, d_meta, cfg_.rope_freq_base);
        rope_partial_dyn_kernel<<<nkv, cfg_.n_rot / 2, 0, stream_>>>(d_k, hd, cfg_.n_rot, d_meta, cfg_.rope_freq_base);
        if (kv_stream_) {
            store_kvq4_stream_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, 1), 256, 0, stream_>>>(
                d_k, kq_[il], ks_[il], hkq_[il], hks_[il], pt_[il], d_meta, 1, kv_dim, kv_bits_);
            store_kvq4_stream_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, 1), 256, 0, stream_>>>(
                d_v, vq_[il], vs_[il], hvq_[il], hvs_[il], pt_[il], d_meta, 1, kv_dim, kv_bits_);
        } else if (kv_q4_) {
            store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, 1), 256, 0, stream_>>>(d_k, kq_[il], ks_[il], d_meta, 1, kv_dim, kv_bits_);
            store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, 1), 256, 0, stream_>>>(d_v, vq_[il], vs_[il], d_meta, 1, kv_dim, kv_bits_);
        } else {
            store_at_pos_kernel<<<(kv_dim + 255) / 256, 256, 0, stream_>>>(kcache_[il], d_k, d_meta, kv_dim);
            store_at_pos_kernel<<<(kv_dim + 255) / 256, 256, 0, stream_>>>(vcache_[il], d_v, d_meta, kv_dim);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        if (kv_q4_) {
            if (kv_stream_) stream_resolve(il, d_cells, d_meta + 1, 1, 0);
            const int* ptp = kv_stream_ ? pt_[il] : nullptr;
            attn_scores_q4_kernel<<<dim3(nh, 16), 256, 0, stream_>>>(d_q, kq_[il], ks_[il], d_cells, d_cells_scores,
                                                                     d_meta, nh, nkv, hd, kv_dim, scale, kv_bits_, ptp);
            softmax_rows_kernel<<<nh, 256, 0, stream_>>>(d_cells_scores, d_meta);
            attn_accum_q4_kernel<<<nh, hd, 0, stream_>>>(d_cells_scores, vq_[il], vs_[il], d_cells, d_gateA, d_attn,
                                                         d_meta, nh, nkv, hd, kv_dim, kv_bits_, ptp);
        } else {
            attn_scores_kernel<<<dim3(nh, 16), 256, 0, stream_>>>(d_q, kcache_[il], d_cells, d_cells_scores, d_meta, nh, nkv, hd, kv_dim, scale);
            softmax_rows_kernel<<<nh, 256, 0, stream_>>>(d_cells_scores, d_meta);
            attn_accum_kernel<<<nh, hd, 0, stream_>>>(d_cells_scores, vcache_[il], d_cells, d_gateA, d_attn, d_meta, nh, nkv, hd, kv_dim);
        }
        gemv(d.attn_output, d_attn, d_cur, ne, q_dim);
    }

    void build_ple_emb_ctx(int token, int pos, const int* all_tokens, int ntoks, float* out) const {
        const int n_heads = cfg_.ple_n_heads;
        const int dim = cfg_.ple_head_dim;
        const int eos = cfg_.ple_eos_token_id;
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        int ctx[8];
        ctx[0] = token;
        bool cut = false;
        for (int sh = 1; sh < n_gram; ++sh) {
            const int pi = pos - sh;
            const int t = (pi >= 0 && pi < ntoks) ? all_tokens[pi] : -1;
            cut = cut || (t < 0) || (t == eos);
            ctx[sh] = (sh < 8) ? (cut ? eos : t) : -1;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(ctx[0])) * cfg_.ple_layer_mult64[0];
            for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(static_cast<int64_t>(ctx[j])) * cfg_.ple_layer_mult64[j];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int hi = base + g;
                if (hi >= n_heads) break;
                const int64_t row = static_cast<int64_t>(mixed % cfg_.ple_head_vocab_sizes[hi] + cfg_.ple_head_offsets[hi]);
                dequant_row(ple_table_type_, ple_table_ + static_cast<size_t>(row) * ple_row_bytes_,
                            static_cast<uint64_t>(dim), out + hi * dim);
            }
        }
    }

    std::vector<float> build_ple_emb(int token, int pos) const {
        std::vector<float> emb(static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim);
        build_ple_emb_ctx(token, pos, tokens_.data(), static_cast<int>(tokens_.size()), emb.data());
        return emb;
    }

    void step_ple(int il) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd, hc = cfg_.hc;
        const int hc_dim = hc * ne;
        gemv(d.ple_key, d_ple_emb, d_ple_key, hc_dim, ne);
        gemv(d.ple_value, d_ple_emb, d_ple_value, ne, ne);
        rmsnorm_kernel<<<hc, 256, 0, stream_>>>(d_ple_key, static_cast<const float*>(d.ple_norm_key.p), d_ple_kn, ne, cfg_.rms_eps);
        rmsnorm_kernel<<<hc, 256, 0, stream_>>>(d_res, static_cast<const float*>(d.ple_norm_query.p), d_ple_qn, ne, cfg_.rms_eps);
        ple_gate_kernel<<<hc, 256, 0, stream_>>>(d_ple_kn, d_ple_qn, d_ple_gate, ne);
        ple_gated_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_ple_value, d_ple_gate, d_ple_gated, hc, ne);
        rmsnorm_kernel<<<hc, 256, 0, stream_>>>(d_ple_gated, static_cast<const float*>(d.ple_norm_conv.p), d_ple_normed, ne, cfg_.rms_eps);
        const int K = cfg_.ple_conv_kernel, dil = cfg_.ple_ngram_size, hist = (K - 1) * dil;
        ple_conv_kernel<<<(hc_dim + 255) / 256, 256, 0, stream_>>>(d_ple_normed, d_ple_cw, ple_state_[il], d_ple_conv, hc_dim, K, dil, hist);
        add2_kernel<<<(hc_dim + 255) / 256, 256, 0, stream_>>>(d_res, d_ple_gated, d_ple_conv, hc_dim);
    }

    void step_moe(int il) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd;
        const int n_exp = cfg_.n_expert;
        const int k = cfg_.n_expert_used;
        const int n_ff = cfg_.n_ff_exp;
        const int n_shexp = cfg_.n_ff_shexp;
        if (!skip_moe_router_) {
        if (!tgemv_if(d.t_router, d_mixed, d_router, 1)) gemv(d.gate_inp, d_mixed, d_router, n_exp, ne);
        const float wmul = (cfg_.expert_weights_scale != 0.0f && cfg_.expert_weights_scale != 1.0f) ? cfg_.expert_weights_scale : 1.0f;
        router_topk_warp_kernel<<<1, 32, 0, stream_>>>(d_router, n_exp, k, wmul, d_moe_ids, d_moe_w);
        }
        const size_t row_g = tensor_row_bytes(d.gate_exps.gt(), ne);
        const size_t row_d = tensor_row_bytes(d.down_exps.gt(), n_ff);
        const size_t off_g = static_cast<size_t>(n_ff) * row_g;
        const size_t off_d = static_cast<size_t>(ne) * row_d;
        if (!skip_moe_exp_) {
        int rc = moe_gemv_dual(d.gate_exps.type, d.gate_exps.p, d.up_exps.p, d_moe_ids, off_g, d_mixed, d_moe_hid_k, n_ff, ne, k);
        if (rc != 0) throw std::runtime_error("moe gate_up failed rc=" + std::to_string(rc));
        rc = moe_gemv_dual(d.down_exps.type, d.down_exps.p, nullptr, d_moe_ids, off_d, d_moe_hid_k, d_moe_de_k, ne, n_ff, k);
        if (rc != 0) throw std::runtime_error("moe down failed rc=" + std::to_string(rc));
        moe_weighted_sum_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_moe_de_k, d_moe_w, d_ffn, ne, k);
        }
        // shared expert
        if (skip_moe_shared_) return;
        if (!tgemv_if(d.t_gate_shexp, d_mixed, d_moe_g, 1)) gemv(d.gate_shexp, d_mixed, d_moe_g, n_shexp, ne);
        if (!tgemv_if(d.t_up_shexp, d_mixed, d_moe_u, 1)) gemv(d.up_shexp, d_mixed, d_moe_u, n_shexp, ne);
        silu_mul_kernel<<<(n_shexp + 255) / 256, 256, 0, stream_>>>(d_moe_g, d_moe_u, d_moe_hid, n_shexp);
        if (!tgemv_if(d.t_down_shexp, d_moe_hid, d_moe_sd, 1)) gemv(d.down_shexp, d_moe_hid, d_moe_sd, ne, n_shexp);
        dot_row_batched_kernel<<<1, 256, 0, stream_>>>(static_cast<const float*>(d.gate_inp_shexp.p), d_mixed,
                                                       d_moe_sgate, 1, ne);
        moe_add_shexp_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_ffn, d_moe_sd, d_moe_sgate, ne);
    }

    // Запись всего шага в поток stream_ (для захвата в CUDA Graph или обычного исполнения).
    void enqueue_token() {
        const int ne = cfg_.n_embd, hc = cfg_.hc;
        ZCUDA_CHECK(cudaMemcpyAsync(d_x, pinned_x, static_cast<size_t>(ne) * sizeof(float), cudaMemcpyHostToDevice, stream_));
        if (any_ple_) {
            ZCUDA_CHECK(cudaMemcpyAsync(d_ple_emb, pinned_ple, static_cast<size_t>(ple_emb_floats_) * sizeof(float), cudaMemcpyHostToDevice, stream_));
        }
        ZCUDA_CHECK(cudaMemcpyAsync(d_meta, pinned_meta, 4 * sizeof(int), cudaMemcpyHostToDevice, stream_));
        fill_hc_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_res, d_x, hc, ne);
        mark();
        for (int il = 0; il < cfg_.n_layer; ++il) {
            const DevLayer& d = L[il];
            if (d.is_ple && !skip_ple_) step_ple(il);
            if (!skip_hc_) hc_mix(d_res, d.hc_attn_norm, d.hc_attn_down_inject, d.t_hc_ad, true, d.hc_attn_up, d.t_hc_au, d_mixed, d_inject);
            if (d.recurrent) { if (!skip_gdn_) step_gdn(il, d_mixed); }
            else { if (!skip_attn_) step_attn(il, d_mixed); }
            if (!skip_hc_) hc_combine_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_res, d_cur, d_inject, hc, ne);
            if (!skip_hc_) hc_mix(d_res, d.hc_ffn_norm, d.hc_ffn_down_inject, d.t_hc_fd, true, d.hc_ffn_up, d.t_hc_fu, d_mixed, d_inject);
            if (!skip_moe_) step_moe(il);
            if (!skip_hc_) hc_combine_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_res, d_ffn, d_inject, hc, ne);
        }
        // h_nextn цели (res_hc после слоя 39) для MTP-драфтера + история по позициям
        copy_f32_kernel<<<(hc * ne + 255) / 256, 256, 0, stream_>>>(d_h_nextn, d_res, hc * ne);
        store_at_pos_ring_kernel<<<(hc * ne + 255) / 256, 256, 0, stream_>>>(d_h_hist, d_res, d_meta, hc * ne,
                                                                              h_hist_cap_);
        if (!skip_hc_) hc_mix(d_res, out_hc_norm_, out_hc_down_, t_out_hc_down_, false, out_hc_up_, t_out_hc_up_, d_mixed, nullptr);
        if (!skip_out_) gemv(output_, d_mixed, d_logits, cfg_.vocab, ne);
        argmax_fast(d_logits, cfg_.vocab, d_out_idx, 1);
    }

    void prepare_host_inputs(int token, int pos) {
        std::vector<float> hx(cfg_.n_embd);
        dequant_row(token_embd_type_, token_embd_ptr_ + static_cast<size_t>(token) * token_embd_row_bytes_,
                    static_cast<uint64_t>(cfg_.n_embd), hx.data());
        std::memcpy(pinned_x, hx.data(), static_cast<size_t>(cfg_.n_embd) * sizeof(float));
        if (any_ple_) {
            std::vector<float> emb = build_ple_emb(token, pos);
            std::memcpy(pinned_ple, emb.data(), emb.size() * sizeof(float));
        }
        pinned_meta[0] = pos;
        pinned_meta[1] = 0;
    }

    // Обновление KV/index-кэша слоя 40 без вычисления attention-выхода (для skip_head catch-up).
    void draft_update_cache(int il, const float* cur) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd;
        const int hd = cfg_.key_length;
        const int nh = cfg_.n_head, nkv = cfg_.n_head_kv;
        const int kv_dim = nkv * hd;
        const int idx_dim = cfg_.indexer_head_size;
        const int ratio = cfg_.compress_ratio[il] > 0 ? cfg_.compress_ratio[il] : 4;
        if (!tgemv_if(d.t_idx_k, cur, d_kraw, 1)) gemv(d.idx_k_proj, cur, d_kraw, idx_dim, ne);
        store_at_pos_ring_kernel<<<(idx_dim + 255) / 256, 256, 0, stream_>>>(idx_raw_[il], d_kraw, d_meta, idx_dim,
                                                                             idx_raw_cap_);
        idx_pool_update_kernel<<<1, idx_dim, 0, stream_>>>(idx_raw_[il], static_cast<const float*>(d.idx_k_norm.p),
                                                           idx_pool_[il], d_meta, ratio, idx_dim,
                                                           cfg_.rms_eps, cfg_.n_rot, cfg_.rope_freq_base, idx_raw_cap_);
        if (!tgemv_if(d.t_attn_k, cur, d_k, 1)) gemv(d.attn_k, cur, d_k, kv_dim, ne);
        if (!tgemv_if(d.t_attn_v, cur, d_v, 1)) gemv(d.attn_v, cur, d_v, kv_dim, ne);
        head_rmsnorm_kernel<<<nkv, 256, 0, stream_>>>(d_k, static_cast<const float*>(d.attn_k_norm.p), hd,
                                                      cfg_.rms_eps);
        rope_partial_dyn_kernel<<<nkv, cfg_.n_rot / 2, 0, stream_>>>(d_k, hd, cfg_.n_rot, d_meta,
                                                                     cfg_.rope_freq_base);
        if (kv_stream_) {
            store_kvq4_stream_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, 1), 256, 0, stream_>>>(
                d_k, kq_[il], ks_[il], hkq_[il], hks_[il], pt_[il], d_meta, 1, kv_dim, kv_bits_);
            store_kvq4_stream_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, 1), 256, 0, stream_>>>(
                d_v, vq_[il], vs_[il], hvq_[il], hvs_[il], pt_[il], d_meta, 1, kv_dim, kv_bits_);
        } else if (kv_q4_) {
            store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, 1), 256, 0, stream_>>>(d_k, kq_[il], ks_[il], d_meta, 1, kv_dim, kv_bits_);
            store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, 1), 256, 0, stream_>>>(d_v, vq_[il], vs_[il], d_meta, 1, kv_dim, kv_bits_);
        } else {
            store_at_pos_kernel<<<(kv_dim + 255) / 256, 256, 0, stream_>>>(kcache_[il], d_k, d_meta, kv_dim);
            store_at_pos_kernel<<<(kv_dim + 255) / 256, 256, 0, stream_>>>(vcache_[il], d_v, d_meta, kv_dim);
        }
    }

    // MTP-драфтер: один шаг слоя 40 (по весам blk.40.* + blk.40.nextn.*).
    // h_mode: 0 — нули, 1 — h_hist[pos-1] (h_nextn цели), 2 — d_mtp_h (прошлый шаг MTP).
    int run_draft(int token, int pos, int h_mode) {
        const bool dprof = std::getenv("ZEUS_DPROF") != nullptr;
        std::vector<std::pair<const char*, cudaEvent_t>> dev;
        auto D = [&](const char* tag) {
            if (!dprof) return;
            cudaEvent_t e; cudaEventCreate(&e); cudaEventRecord(e, stream_); dev.push_back({tag, e});
        };
        auto Dreport = [&]() {
            if (!dprof) return;
            double tot = 0;
            for (size_t i = 0; i + 1 < dev.size(); ++i) {
                float ms = 0; cudaEventElapsedTime(&ms, dev[i].second, dev[i + 1].second);
                std::fprintf(stderr, "  [draft] %-12s %.3f ms\n", dev[i + 1].first, ms);
                tot += ms;
            }
            std::fprintf(stderr, "  [draft] total_inner=%.3f ms\n", tot);
            for (auto& e : dev) cudaEventDestroy(e.second);
            dev.clear();
        };
        D("start");
        const int ne = cfg_.n_embd, hc = cfg_.hc;
        const int il = cfg_.n_layer;  // 40
        if (il >= cfg_.n_layer_all) throw std::runtime_error("model has no MTP layer");
        const DevLayer& d = L[il];
        std::vector<float> e_host(ne);
        dequant_row(token_embd_type_, token_embd_ptr_ + static_cast<size_t>(token) * token_embd_row_bytes_,
                    static_cast<uint64_t>(ne), e_host.data());
        std::memcpy(pinned_x, e_host.data(), static_cast<size_t>(ne) * sizeof(float));
        pinned_meta[0] = pos;
        pinned_meta[1] = 0;
        const int hm = h_mode & 3;
        const bool skip_head = (h_mode & 4) != 0;
        const float* h_in = (hm == 0) ? d_zero : (hm == 1) ? d_draft_hin_ : d_mtp_h;
        // Граф драфт-шага (для каждого hm и skip_head): первый вызов идёт напрямую (прогрев ядер), второй —
        // захват, далее replay. Убирает хост-задержки ~50 ядер на шаг.
        if (!dprof && !use_draft_vocab_) {
            const int gi = hm & 3, gs = skip_head ? 1 : 0;
            auto enq = [&]() {
                ZCUDA_CHECK(cudaMemcpyAsync(d_e, pinned_x, static_cast<size_t>(ne) * sizeof(float),
                                            cudaMemcpyHostToDevice, stream_));
                ZCUDA_CHECK(cudaMemcpyAsync(d_meta, pinned_meta, 4 * sizeof(int), cudaMemcpyHostToDevice, stream_));
                if (hm == 1) copy_h_in_kernel<<<(hc * ne + 255) / 256, 256, 0, stream_>>>(d_draft_hin_, d_h_hist, d_meta, hc * ne, h_hist_cap_);
                rmsnorm_kernel<<<1, 256, 0, stream_>>>(d_e, static_cast<const float*>(nextn_enorm_.p), d_enorm, ne, cfg_.rms_eps);
                rmsnorm_kernel<<<hc, 256, 0, stream_>>>(h_in, static_cast<const float*>(nextn_hnorm_.p), d_ehnorm, ne, cfg_.rms_eps);
                build_eh_kernel<<<(hc * 2 * ne + 255) / 256, 256, 0, stream_>>>(d_eh_in, d_enorm, d_ehnorm, hc, ne);
                if (nextn_eh_proj_.qf.kind != 0) qfast_gemm(&nextn_eh_proj_.qf, d_eh_in, d_res, hc, ne, 2 * ne);
                else gemv_batched_dispatch(nextn_eh_proj_.type, nextn_eh_proj_.p, d_eh_in, d_res, ne, 2 * ne, hc);
                hc_mix(d_res, d.hc_attn_norm, d.hc_attn_down_inject, d.t_hc_ad, true, d.hc_attn_up, d.t_hc_au, d_mixed, d_inject);
                if (skip_head) {
                    draft_update_cache(il, d_mixed);
                } else {
                step_attn(il, d_mixed);
                hc_combine_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_res, d_cur, d_inject, hc, ne);
                hc_mix(d_res, d.hc_ffn_norm, d.hc_ffn_down_inject, d.t_hc_fd, true, d.hc_ffn_up, d.t_hc_fu, d_mixed, d_inject);
                step_moe(il);
                hc_combine_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_res, d_ffn, d_inject, hc, ne);
                copy_f32_kernel<<<(hc * ne + 255) / 256, 256, 0, stream_>>>(d_mtp_h, d_res, hc * ne);
                {
                    rmsnorm_kernel<<<hc, 256, 0, stream_>>>(d_res, static_cast<const float*>(nextn_head_norm_.p), d_xn, ne, cfg_.rms_eps);
                    const int lr = cfg_.hc_low_rank;
                    gemv(nextn_head_down_, d_xn, d_lo_inj, lr, hc * ne);
                    scale_silu_kernel<<<(lr + 255) / 256, 256, 0, stream_>>>(d_lo_inj, 1.0f / static_cast<float>(hc), lr);
                    gemv(nextn_head_up_, d_lo_inj, d_gate_hc, hc * ne, lr);
                    rmsnorm_mean_gate_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_xn, d_gate_hc, d_mixed, hc, ne);
                    if (draft_head_q4_ && std::getenv("ZEUS_DRAFT_HEAD_Q6") == nullptr) {
                        if (head_q4sym_gemm(draft_head_q4_, d_mixed, d_logits, cfg_.vocab, ne, stream_) != 0)
                            gemv(output_, d_mixed, d_logits, cfg_.vocab, ne);
                    } else if (std::getenv("ZEUS_DRAFT_HEAD_GEMV") != nullptr ||
                               dense_dp4a_gemm(output_.type, output_.p, d_mixed, d_logits, 1, cfg_.vocab, ne) != 0)
                        gemv(output_, d_mixed, d_logits, cfg_.vocab, ne);
                    argmax_fast(d_logits, cfg_.vocab, d_out_idx, 1);
                }
                }
            };
            cudaGraphExec_t* slot = &dgraph_[gi][gs];
            if (*slot == nullptr && dgraph_calls_[gi][gs] == 0) {
                enq();
                dgraph_calls_[gi][gs]++;
            } else if (*slot == nullptr) {
                ZCUDA_CHECK(cudaStreamSynchronize(stream_));
                cudaGraph_t graph;
                ZCUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                enq();
                ZCUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
                ZCUDA_CHECK(cudaGraphInstantiate(slot, graph, nullptr, nullptr, 0));
                cudaGraphDestroy(graph);
                ZCUDA_CHECK(cudaGraphLaunch(*slot, stream_));
                dgraph_calls_[gi][gs]++;
            } else {
                ZCUDA_CHECK(cudaGraphLaunch(*slot, stream_));
            }
            if (skip_head) {
                ZCUDA_CHECK(cudaStreamSynchronize(stream_));
                return 0;
            }
            int best = 0;
            ZCUDA_CHECK(cudaMemcpyAsync(&best, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost, stream_));
            ZCUDA_CHECK(cudaStreamSynchronize(stream_));
            return best;
        }
        ZCUDA_CHECK(cudaMemcpyAsync(d_e, pinned_x, static_cast<size_t>(ne) * sizeof(float), cudaMemcpyHostToDevice, stream_));
        ZCUDA_CHECK(cudaMemcpyAsync(d_meta, pinned_meta, 4 * sizeof(int), cudaMemcpyHostToDevice, stream_));
        D("embed");
        if (hm == 1) copy_h_in_kernel<<<(hc * ne + 255) / 256, 256, 0, stream_>>>(d_draft_hin_, d_h_hist, d_meta, hc * ne, h_hist_cap_);
        rmsnorm_kernel<<<1, 256, 0, stream_>>>(d_e, static_cast<const float*>(nextn_enorm_.p), d_enorm, ne, cfg_.rms_eps);
        rmsnorm_kernel<<<hc, 256, 0, stream_>>>(h_in, static_cast<const float*>(nextn_hnorm_.p), d_ehnorm, ne, cfg_.rms_eps);
        build_eh_kernel<<<(hc * 2 * ne + 255) / 256, 256, 0, stream_>>>(d_eh_in, d_enorm, d_ehnorm, hc, ne);
        D("norm_eh");
        {
            const GgufType et = nextn_eh_proj_.gt();
            int rc = -1;
            if (nextn_eh_proj_.qf.kind != 0) rc = qfast_gemm(&nextn_eh_proj_.qf, d_eh_in, d_res, hc, ne, 2 * ne);
            if (rc != 0 && (2 * ne & 255) == 0 && ne >= 1024 &&
                (et == GgufType::Q4_K || et == GgufType::Q5_K || et == GgufType::Q6_K || et == GgufType::IQ4_XS))
                rc = gemm_quant_dispatch(nextn_eh_proj_.type, nextn_eh_proj_.p, d_eh_in, d_res, hc, ne, 2 * ne);
            if (rc != 0) rc = gemv_batched_dispatch(nextn_eh_proj_.type, nextn_eh_proj_.p, d_eh_in, d_res, ne, 2 * ne, hc);
            if (rc != 0) throw std::runtime_error("eh_proj batched rc=" + std::to_string(rc));
        }
        D("eh_proj");
        // один слой qwen4exp (il=40): attention QSA + MoE
        hc_mix(d_res, d.hc_attn_norm, d.hc_attn_down_inject, d.t_hc_ad, true, d.hc_attn_up, d.t_hc_au, d_mixed, d_inject);
        D("hc_attn");
        if (skip_head) {
            draft_update_cache(il, d_mixed);
            D("attn40");
            D("end");
            Dreport();
            return 0;
        }
        step_attn(il, d_mixed);
        D("attn40");
        hc_combine_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_res, d_cur, d_inject, hc, ne);
        hc_mix(d_res, d.hc_ffn_norm, d.hc_ffn_down_inject, d.t_hc_fd, true, d.hc_ffn_up, d.t_hc_fu, d_mixed, d_inject);
        D("hc_ffn");
        step_moe(il);
        D("moe40");
        hc_combine_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_res, d_ffn, d_inject, hc, ne);
        copy_f32_kernel<<<(hc * ne + 255) / 256, 256, 0, stream_>>>(d_mtp_h, d_res, hc * ne);
        D("comb");
        if (skip_head) {
            ZCUDA_CHECK(cudaStreamSynchronize(stream_));
            D("end");
            Dreport();
            return 0;
        }
        // nextn head mixer: grouped RMSNorm -> down (rows=lr, cols=hc*ne) -> silu -> up -> mean gate
        rmsnorm_kernel<<<hc, 256, 0, stream_>>>(d_res, static_cast<const float*>(nextn_head_norm_.p), d_xn, ne, cfg_.rms_eps);
        const int lr = cfg_.hc_low_rank;
        gemv(nextn_head_down_, d_xn, d_lo_inj, lr, hc * ne);
        scale_silu_kernel<<<(lr + 255) / 256, 256, 0, stream_>>>(d_lo_inj, 1.0f / static_cast<float>(hc), lr);
        gemv(nextn_head_up_, d_lo_inj, d_gate_hc, hc * ne, lr);
        rmsnorm_mean_gate_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_xn, d_gate_hc, d_mixed, hc, ne);
        D("head_mix");
        draft_vocab_add(token);
        int best = 0;
        const int V = static_cast<int>(draft_vocab_.size());
        if (use_draft_vocab_ && V >= 64) {
            if (draft_vocab_dirty_) {
                ZCUDA_CHECK(cudaMemcpyAsync(d_draft_vocab_, draft_vocab_.data(), static_cast<size_t>(V) * sizeof(int),
                                            cudaMemcpyHostToDevice, stream_));
                draft_vocab_dirty_ = false;
            }
            const int rc = head_gather_q6k(output_.p, d_draft_vocab_, V, d_mixed, d_logits, cfg_.vocab, ne);
            if (rc != 0) throw std::runtime_error("head_gather_q6k rc=" + std::to_string(rc));
            argmax_fast(d_logits, V, d_out_idx, 1);
            int idx = 0;
            ZCUDA_CHECK(cudaMemcpyAsync(&idx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost, stream_));
            ZCUDA_CHECK(cudaStreamSynchronize(stream_));
            best = (idx >= 0 && idx < V) ? draft_vocab_[idx] : 0;
        } else {
            if (draft_head_q4_ && std::getenv("ZEUS_DRAFT_HEAD_Q6") == nullptr) {
                if (head_q4sym_gemm(draft_head_q4_, d_mixed, d_logits, cfg_.vocab, ne, stream_) != 0)
                    gemv(output_, d_mixed, d_logits, cfg_.vocab, ne);
            } else if (std::getenv("ZEUS_DRAFT_HEAD_GEMV") != nullptr ||
                       dense_dp4a_gemm(output_.type, output_.p, d_mixed, d_logits, 1, cfg_.vocab, ne) != 0)
                gemv(output_, d_mixed, d_logits, cfg_.vocab, ne);
            argmax_fast(d_logits, cfg_.vocab, d_out_idx, 1);
            ZCUDA_CHECK(cudaMemcpyAsync(&best, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost, stream_));
            ZCUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        D("out_head");
        D("end");
        Dreport();
        return best;
    }


    // ===================== батчевый forward (M<=8 токенов) =====================
    void gemvb(const DevTensor& W, const float* x, float* y, int rows, int cols) {
        static const bool qf_first = std::getenv("ZEUS_M8_QF") != nullptr;
        if (qf_first && M_ >= 4 && W.qf.kind != 0) {
            const int rc = qfast_gemm(&W.qf, x, y, M_, rows, cols);
            if (rc == 0) return;
        }
        {
            const int rc = dense_dp4a_gemm(W.type, W.p, x, y, M_, rows, cols);
            if (rc == 0) return;
        }
        if (W.qf.kind != 0) {
            const int rc = qfast_gemm(&W.qf, x, y, M_, rows, cols);
            if (rc == 0) return;
        }
        const GgufType gt = W.gt();
        if (M_ >= 2 && M_ <= 16 && (cols & 255) == 0 && rows >= 1024 &&
            (gt == GgufType::Q4_K || gt == GgufType::Q5_K || gt == GgufType::Q6_K || gt == GgufType::IQ4_XS)) {
            const int rc = gemm_quant_dispatch(W.type, W.p, x, y, M_, rows, cols);
            if (rc == 0) return;
        }
        const int rc = gemv_batched_dispatch(W.type, W.p, x, y, rows, cols, M_);
        if (rc != 0) throw std::runtime_error("gemv_batched failed rc=" + std::to_string(rc) + " type=" + std::to_string(W.type));
    }

    bool pre_tmat_on() const {
        static const bool on = std::getenv("ZEUS_NO_PRE_TMAT") == nullptr;
        return on;
    }
    bool pre_mix_on() const {
        static const bool on = std::getenv("ZEUS_NO_PRE_MIX") == nullptr;
        return on;
    }
    void gemvb_pre(const DevTensor& W, const float* x, float* y, int rows, int cols) {
        if (pre_mix_on() && x == d_mixedb && M_ >= 1 && M_ <= 8 && (cols & 255) == 0) {
            const int rc = dense_dp4a_gemm_pre(W.type, W.p, d_xq_mixed_, d_xsc_mixed_, d_xsum_mixed_, y, M_, rows, cols);
            if (rc == 0) return;
        }
        gemvb(W, x, y, rows, cols);
    }

    void hc_mix_batched(const float* res, const DevTensor& norm, const DevTensor& down, const TMat& tdown,
                        const DevTensor& up, const TMat& tup, float* mixed, float* inject,
                        const float* comb_cur = nullptr, const float* comb_inject = nullptr) {
        const int ne = cfg_.n_embd, hc = cfg_.hc, lr = cfg_.hc_low_rank, hc_dim = hc * ne;
        const int M = M_;
        const bool pre = pre_tmat_on() && comb_cur && comb_inject && ne == 2048 && lr == 256;
        const bool premix = pre_mix_on() && ne == 2048 && lr == 256 && (hc == 4);
        int8_t* mxq = premix ? d_xq_mixed_ : nullptr;
        float* mxsc = premix ? d_xsc_mixed_ : nullptr;
        int16_t* mxsum = premix ? d_xsum_mixed_ : nullptr;
        if (comb_cur && comb_inject && ne == 2048) {
            hc_combine_norm_kernel<<<M * hc, 256, 0, stream_>>>(const_cast<float*>(res), comb_cur, comb_inject,
                                                                    static_cast<const float*>(norm.p), d_xnb, M, hc, ne,
                                                                    cfg_.rms_eps, pre ? d_xq_xnb_ : nullptr,
                                                                    pre ? d_xsc_xnb_ : nullptr);
        } else {
            if (comb_cur && comb_inject)
                hc_combine_batched_kernel<<<(M * ne + 255) / 256, 256, 0, stream_>>>(const_cast<float*>(res), comb_cur,
                                                                                      comb_inject, M, hc, ne);
            if (ne == 2048)
                rmsnorm_group_vec_kernel<<<M * hc, 256, 0, stream_>>>(res, static_cast<const float*>(norm.p), d_xnb, ne, hc, cfg_.rms_eps);
            else
                rmsnorm_group_kernel<<<M * hc, 256, 0, stream_>>>(res, static_cast<const float*>(norm.p), d_xnb, ne, hc, cfg_.rms_eps);
        }
        P("hc.norm");
        if (tdown.kind == 1 && tup.kind == 1 && tdown.rows == lr + hc) {
            int rc;
            if (pre) {
                rc = hc_down_apply_q8_pre(tdown.data, tdown.scales, d_xq_xnb_, d_xsc_xnb_, d_lob, inject, d_tpartial_,
                                          d_xq_lo_, d_xsc_lo_, M, lr + hc, hc_dim, lr, hc, stream_);
                if (rc != 0) throw std::runtime_error("hc_down_apply_q8_pre rc=" + std::to_string(rc));
                P("hc.down");
                P("hc.prep");
                rc = hc_up_fuse_q8_pre(tup.data, tup.scales, d_xq_lo_, d_xsc_lo_, d_xnb, mixed, M, hc_dim, lr, hc,
                                       stream_, mxq, mxsc, mxsum);
                if (rc != 0) throw std::runtime_error("hc_up_fuse_q8_pre rc=" + std::to_string(rc));
                P("hc.up");
                return;
            }
            rc = hc_down_apply_q8(tdown.data, tdown.scales, d_xnb, d_lob, inject, d_tpartial_, M, lr + hc, hc_dim,
                                  lr, hc, stream_);
            if (rc != 0) throw std::runtime_error("hc_down_apply_q8 rc=" + std::to_string(rc));
            P("hc.down");
            P("hc.prep");
            rc = hc_up_fuse_q8(tup.data, tup.scales, d_lob, d_xnb, mixed, M, hc_dim, lr, hc, stream_, mxq, mxsc,
                               mxsum);
            if (rc != 0) throw std::runtime_error("hc_up_fuse_q8 rc=" + std::to_string(rc));
            P("hc.up");
            return;
        } else if (tgemv_if(tdown, d_xnb, d_lo_injb, M)) {
            P("hc.down");
            hc_apply_kernel<<<(M * (lr + hc) + 255) / 256, 256, 0, stream_>>>(d_lo_injb, d_lob, inject, M, lr, hc, 1.0f / hc);
            P("hc.prep");
            tgemv_if(tup, d_lob, d_gate_hcb, M);
            P("hc.up");
        } else if (down.gt() == GgufType::Q8_0 && up.gt() == GgufType::Q8_0 && (hc_dim % (8 * 32)) == 0 && lr <= 1024) {
            const int split = 8;
            int rc = hc_down_q8_split(down.p, d_xnb, d_hc_part_, M, lr + hc, hc_dim, split, stream_);
            if (rc != 0) throw std::runtime_error("hc_down_q8_split rc=" + std::to_string(rc));
            P("hc.down");
            rc = hc_prep_reduce(d_hc_part_, d_lob, inject, M, lr, hc, split, 1.0f / hc, stream_);
            if (rc != 0) throw std::runtime_error("hc_prep_reduce rc=" + std::to_string(rc));
            P("hc.prep");
            rc = hc_up_q8(up.p, d_lob, d_gate_hcb, M, hc_dim, lr, stream_);
            if (rc != 0) throw std::runtime_error("hc_up_q8 rc=" + std::to_string(rc));
            P("hc.up");
        } else {
            gemvb(down, d_xnb, d_lo_injb, lr + hc, hc_dim);
            P("hc.down");
            hc_prep_kernel<<<(M * (lr + hc) + 255) / 256, 256, 0, stream_>>>(d_lob, inject, d_lo_injb, M, lr, hc, 1.0f / hc);
            P("hc.prep");
            gemvb(up, d_lob, d_gate_hcb, hc_dim, lr);
            P("hc.up");
        }
        mean_gate_batched_kernel<<<(M * ne + 255) / 256, 256, 0, stream_>>>(d_xnb, d_gate_hcb, mixed, M, hc, ne);
        P("hc.gate");
    }

    void batched_ple(int il) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd, hc = cfg_.hc, hc_dim = hc * ne, M = M_;
        if (!tgemv_if(d.t_ple_key, d_ple_embb, d_ple_keyb, M)) gemvb(d.ple_key, d_ple_embb, d_ple_keyb, hc_dim, ne);
        P("ple.key");
        if (!tgemv_if(d.t_ple_value, d_ple_embb, d_ple_valueb, M)) gemvb(d.ple_value, d_ple_embb, d_ple_valueb, ne, ne);
        P("ple.value");
        rmsnorm_group_kernel<<<M * hc, 256, 0, stream_>>>(d_ple_keyb, static_cast<const float*>(d.ple_norm_key.p), d_ple_knb, ne, hc, cfg_.rms_eps);
        rmsnorm_group_kernel<<<M * hc, 256, 0, stream_>>>(d_resb, static_cast<const float*>(d.ple_norm_query.p), d_ple_qnb, ne, hc, cfg_.rms_eps);
        ple_gate_batched_kernel<<<M * hc, 256, 0, stream_>>>(d_ple_knb, d_ple_qnb, d_ple_gateb, ne);
        ple_gated_batched_kernel<<<dim3((ne + 255) / 256, M), 256, 0, stream_>>>(d_ple_valueb, d_ple_gateb, d_ple_gatedb, hc, ne);
        rmsnorm_group_kernel<<<M * hc, 256, 0, stream_>>>(d_ple_gatedb, static_cast<const float*>(d.ple_norm_conv.p), d_ple_normedb, ne, hc, cfg_.rms_eps);
        P("ple.gate");
        const int K = cfg_.ple_conv_kernel, dil = cfg_.ple_ngram_size, hist = (K - 1) * dil;
        ple_conv_batched_kernel<<<(hc_dim + 255) / 256, 256, 0, stream_>>>(d_ple_normedb, d_ple_cw, ple_state_[il],
                                                                           (M <= snap_rows_) ? snap_ple_[il] : nullptr,
                                                                           d_ple_convb, M, hc_dim, K, dil, hist);
        add2_kernel<<<(M * hc_dim + 255) / 256, 256, 0, stream_>>>(d_resb, d_ple_gatedb, d_ple_convb, M * hc_dim);
        P("ple.conv");
    }

    void batched_gdn(int il) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd, M = M_;
        const int d_state = cfg_.ssm_d_state, n_k_heads = cfg_.ssm_n_group, n_v_heads = cfg_.ssm_dt_rank;
        const int head_v_dim = cfg_.ssm_d_inner / n_v_heads;
        const int key_dim = d_state * n_k_heads, value_dim = cfg_.ssm_d_inner;
        const int conv_dim = key_dim * 2 + value_dim;
        const int K = cfg_.ssm_d_conv;
        const bool ovl_beta = (d.t_beta.kind >= 0);
        cudaEvent_t eb_start = nullptr, eb_join = nullptr;
        if (ovl_beta) {
            const int slot = 64 + il;
            eb_start = ev_moe_start_[slot];
            eb_join = ev_moe_join_[slot];
            ZCUDA_CHECK(cudaEventRecord(eb_start, stream_));
            ZCUDA_CHECK(cudaStreamWaitEvent(stream2_, eb_start, 0));
            if (!tgemv_if(d.t_beta, d_mixedb, d_bab, M, stream2_, d_tpartial2_))
                throw std::runtime_error("t_beta tgemv failed");
            ZCUDA_CHECK(cudaEventRecord(eb_join, stream2_));
        }
        gemvb_pre(d.wqkv, d_mixedb, d_qkvb, conv_dim + value_dim, ne);
        P("gdn.qkv");
        if (!ovl_beta && !tgemv_if(d.t_beta, d_mixedb, d_bab, M)) gemvb(d.beta_alpha, d_mixedb, d_bab, 2 * n_v_heads, ne);
        P("gdn.ba");
        if ((conv_dim % 256) == 0 && (2 * key_dim % 256) == 0 && (d_state % 128) == 0 && head_v_dim == 128) {
            gdn_conv_l2_batched_kernel<<<(conv_dim + 255) / 256, 256, 0, stream_>>>(
                d_qkvb, static_cast<const float*>(d.conv1d.p), conv_state_[il], d_convb,
                (M <= snap_rows_) ? snap_conv_[il] : nullptr, M, conv_dim, conv_dim + value_dim, K, 2 * key_dim,
                d_state, cfg_.rms_eps);
        } else {
            gdn_conv_batched_kernel<<<(conv_dim + 255) / 256, 256, 0, stream_>>>(
                d_qkvb, static_cast<const float*>(d.conv1d.p), conv_state_[il], d_convb,
                (M <= snap_rows_) ? snap_conv_[il] : nullptr, M, conv_dim, conv_dim + value_dim, K);
            l2norm_heads_batched_kernel<<<dim3(n_k_heads, M), 128, 0, stream_>>>(d_convb, d_state, cfg_.rms_eps, conv_dim);
            l2norm_heads_batched_kernel<<<dim3(n_k_heads, M), 128, 0, stream_>>>(d_convb + key_dim, d_state, cfg_.rms_eps, conv_dim);
        }
        P("gdn.conv");
        if (ovl_beta) ZCUDA_CHECK(cudaStreamWaitEvent(stream_, eb_join, 0));
        if (d_state == 128 && head_v_dim == 128) {
            gdn_step_batched_v3_kernel<<<dim3(4, n_v_heads), 256, 0, stream_>>>(
                d_convb, d_convb + key_dim, d_convb + 2 * key_dim, d_bab, static_cast<const float*>(d.dt.p),
                static_cast<const float*>(d.ssm_a.p), ssm_state_[il], (M <= snap_rows_) ? snap_state_[il] : nullptr,
                d_coreb, M, d_state, head_v_dim, n_v_heads, n_k_heads, conv_dim, value_dim);
        } else {
            gdn_gates_batched_kernel<<<(M * n_v_heads + 255) / 256, 256, 0, stream_>>>(
                d_bab, static_cast<const float*>(d.dt.p), static_cast<const float*>(d.ssm_a.p), d_betab, d_gateb, M, n_v_heads);
            gdn_step_batched_kernel<<<n_v_heads, 256, 0, stream_>>>(
                d_convb, d_convb + key_dim, d_convb + 2 * key_dim, d_betab, d_gateb, ssm_state_[il],
                (M <= snap_rows_) ? snap_state_[il] : nullptr, d_coreb, M, d_state, head_v_dim, n_v_heads, n_k_heads,
                conv_dim, value_dim);
        }
        P("gdn.step");
        gated_norm_batched_kernel<<<dim3(n_v_heads, M), 128, 0, stream_>>>(
            d_coreb, d_qkvb + conv_dim, static_cast<const float*>(d.ssm_norm.p), d_finalb, head_v_dim, cfg_.rms_eps, 1,
            value_dim, conv_dim + value_dim);
        P("gdn.gnorm");
        gemvb(d.ssm_out, d_finalb, d_curb, ne, value_dim);
        P("gdn.out");
    }

    void batched_attn(int il, int pos0) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd, M = M_;
        const int nh = cfg_.n_head, nkv = cfg_.n_head_kv, hd = cfg_.key_length;
        const int q_dim = nh * hd, kv_dim = nkv * hd;
        const int idx_dim = cfg_.indexer_head_size, idx_h = cfg_.indexer_n_head;
        const int ratio = cfg_.compress_ratio[il] > 0 ? cfg_.compress_ratio[il] : 4;
        const int max_cells = cfg_.indexer_top_k + 16;
        const int score_stride = max_ctx / 4 + 32;
        const bool ovl = (d.t_idx_k.kind >= 0 && d.t_idx_q.kind >= 0 && d.t_attn_k.kind >= 0 &&
                          d.t_attn_v.kind >= 0);
        cudaEvent_t ea_start = nullptr, ea_join = nullptr;
        if (ovl) {
            const int slot = 128 + il;
            ea_start = ev_moe_start_[slot];
            ea_join = ev_moe_join_[slot];
            ZCUDA_CHECK(cudaEventRecord(ea_start, stream_));
            ZCUDA_CHECK(cudaStreamWaitEvent(stream2_, ea_start, 0));
            // Ветка indexer на stream2_.
            if (!tgemv_if(d.t_idx_k, d_mixedb, d_krawb, M, stream2_, d_tpartial2_))
                throw std::runtime_error("idx_k tgemv failed");
            store_pos_ring_kernel<<<dim3((idx_dim + 255) / 256, M), 256, 0, stream2_>>>(idx_raw_[il], d_krawb, d_meta_b,
                                                                                        M, idx_dim, idx_raw_cap_);
            pool_update_batched_kernel<<<1, idx_dim, 0, stream2_>>>(idx_raw_[il], static_cast<const float*>(d.idx_k_norm.p),
                                                                     idx_pool_[il], d_meta_b, M, ratio,
                                                                     idx_dim, cfg_.rms_eps, cfg_.n_rot, cfg_.rope_freq_base,
                                                                     idx_raw_cap_);
            if (!tgemv_if(d.t_idx_q, d_mixedb, d_iqb, M, stream2_, d_tpartial2_))
                throw std::runtime_error("idx_q tgemv failed");
            head_rmsnorm_batched_kernel<<<dim3(idx_h, M), 128, 0, stream2_>>>(d_iqb, static_cast<const float*>(d.idx_q_norm.p), idx_dim, cfg_.rms_eps, idx_h * idx_dim);
            rope_batched_kernel<<<dim3(idx_h, M), cfg_.n_rot / 2, 0, stream2_>>>(d_iqb, idx_dim, cfg_.n_rot, d_meta_b, cfg_.rope_freq_base);
            idx_score_warp_kernel<<<dim3(128, M), 256, 0, stream2_>>>(d_iqb, idx_pool_[il],
                                                                   d_scores_poolb, d_meta_b, 0, ratio, idx_h, idx_dim,
                                                                   score_stride);
            qsa_select_batched_kernel<<<M, 512, 0, stream2_>>>(d_scores_poolb, d_cellsb, d_ncellsb, d_meta_b, 0, 0, 0,
                                                               ratio, cfg_.indexer_top_k, max_ctx, score_stride, max_cells);
            ZCUDA_CHECK(cudaEventRecord(ea_join, stream2_));
            // Ветка Q/K/V на stream_.
            gemvb_pre(d.attn_q, d_mixedb, d_qfullb, 2 * q_dim, ne);
            split_qgate_batched_kernel<<<dim3((q_dim + 255) / 256, M), 256, 0, stream_>>>(d_qfullb, d_qb, d_gateAb, nh, hd);
            if (!tgemv_if(d.t_attn_k, d_mixedb, d_kb, M)) gemvb(d.attn_k, d_mixedb, d_kb, kv_dim, ne);
            if (!tgemv_if(d.t_attn_v, d_mixedb, d_vb, M)) gemvb(d.attn_v, d_mixedb, d_vb, kv_dim, ne);
            head_rmsnorm_batched_kernel<<<dim3(nh, M), 256, 0, stream_>>>(d_qb, static_cast<const float*>(d.attn_q_norm.p), hd, cfg_.rms_eps, q_dim);
            head_rmsnorm_batched_kernel<<<dim3(nkv, M), 256, 0, stream_>>>(d_kb, static_cast<const float*>(d.attn_k_norm.p), hd, cfg_.rms_eps, kv_dim);
            rope_batched_kernel<<<dim3(nh, M), cfg_.n_rot / 2, 0, stream_>>>(d_qb, hd, cfg_.n_rot, d_meta_b, cfg_.rope_freq_base);
            rope_batched_kernel<<<dim3(nkv, M), cfg_.n_rot / 2, 0, stream_>>>(d_kb, hd, cfg_.n_rot, d_meta_b, cfg_.rope_freq_base);
            if (kv_stream_) {
                store_kvq4_stream_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, M), 256, 0, stream_>>>(
                    d_kb, kq_[il], ks_[il], hkq_[il], hks_[il], pt_[il], d_meta_b, M, kv_dim, kv_bits_);
                store_kvq4_stream_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, M), 256, 0, stream_>>>(
                    d_vb, vq_[il], vs_[il], hvq_[il], hvs_[il], pt_[il], d_meta_b, M, kv_dim, kv_bits_);
            } else if (kv_q4_) {
                store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, M), 256, 0, stream_>>>(d_kb, kq_[il], ks_[il], d_meta_b, M, kv_dim, kv_bits_);
                store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, M), 256, 0, stream_>>>(d_vb, vq_[il], vs_[il], d_meta_b, M, kv_dim, kv_bits_);
            } else {
                store_pos_batched_kernel<<<dim3((kv_dim + 255) / 256, M), 256, 0, stream_>>>(kcache_[il], d_kb, d_meta_b, M, kv_dim);
                store_pos_batched_kernel<<<dim3((kv_dim + 255) / 256, M), 256, 0, stream_>>>(vcache_[il], d_vb, d_meta_b, M, kv_dim);
            }
            ZCUDA_CHECK(cudaStreamWaitEvent(stream_, ea_join, 0));
        } else {
            if (!tgemv_if(d.t_idx_k, d_mixedb, d_krawb, M)) gemvb(d.idx_k_proj, d_mixedb, d_krawb, idx_dim, ne);
            P("attn.idxk");
            store_pos_ring_kernel<<<dim3((idx_dim + 255) / 256, M), 256, 0, stream_>>>(idx_raw_[il], d_krawb, d_meta_b,
                                                                                      M, idx_dim, idx_raw_cap_);
            pool_update_batched_kernel<<<1, idx_dim, 0, stream_>>>(idx_raw_[il], static_cast<const float*>(d.idx_k_norm.p),
                                                                   idx_pool_[il], d_meta_b, M, ratio,
                                                                   idx_dim, cfg_.rms_eps, cfg_.n_rot, cfg_.rope_freq_base,
                                                                   idx_raw_cap_);
            P("attn.pool");
            if (!tgemv_if(d.t_idx_q, d_mixedb, d_iqb, M)) gemvb(d.idx_q_proj, d_mixedb, d_iqb, idx_h * idx_dim, ne);
            P("attn.idxq");
            head_rmsnorm_batched_kernel<<<dim3(idx_h, M), 128, 0, stream_>>>(d_iqb, static_cast<const float*>(d.idx_q_norm.p), idx_dim, cfg_.rms_eps, idx_h * idx_dim);
            rope_batched_kernel<<<dim3(idx_h, M), cfg_.n_rot / 2, 0, stream_>>>(d_iqb, idx_dim, cfg_.n_rot, d_meta_b, cfg_.rope_freq_base);
            P("attn.idxnorm");
            idx_score_warp_kernel<<<dim3(128, M), 256, 0, stream_>>>(d_iqb, idx_pool_[il],
                                                                  d_scores_poolb, d_meta_b, 0, ratio, idx_h, idx_dim,
                                                                  score_stride);
            P("attn.idxscore");
            qsa_select_batched_kernel<<<M, 512, 0, stream_>>>(d_scores_poolb, d_cellsb, d_ncellsb, d_meta_b, 0, 0, 0,
                                                              ratio, cfg_.indexer_top_k, max_ctx, score_stride, max_cells);
            P("attn.select");
            gemvb_pre(d.attn_q, d_mixedb, d_qfullb, 2 * q_dim, ne);
            P("attn.q");
            split_qgate_batched_kernel<<<dim3((q_dim + 255) / 256, M), 256, 0, stream_>>>(d_qfullb, d_qb, d_gateAb, nh, hd);
            P("attn.split");
            if (!tgemv_if(d.t_attn_k, d_mixedb, d_kb, M)) gemvb(d.attn_k, d_mixedb, d_kb, kv_dim, ne);
            if (!tgemv_if(d.t_attn_v, d_mixedb, d_vb, M)) gemvb(d.attn_v, d_mixedb, d_vb, kv_dim, ne);
            P("attn.kv");
            head_rmsnorm_batched_kernel<<<dim3(nh, M), 256, 0, stream_>>>(d_qb, static_cast<const float*>(d.attn_q_norm.p), hd, cfg_.rms_eps, q_dim);
            head_rmsnorm_batched_kernel<<<dim3(nkv, M), 256, 0, stream_>>>(d_kb, static_cast<const float*>(d.attn_k_norm.p), hd, cfg_.rms_eps, kv_dim);
            rope_batched_kernel<<<dim3(nh, M), cfg_.n_rot / 2, 0, stream_>>>(d_qb, hd, cfg_.n_rot, d_meta_b, cfg_.rope_freq_base);
            rope_batched_kernel<<<dim3(nkv, M), cfg_.n_rot / 2, 0, stream_>>>(d_kb, hd, cfg_.n_rot, d_meta_b, cfg_.rope_freq_base);
            P("attn.rope");
            if (kv_stream_) {
                store_kvq4_stream_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, M), 256, 0, stream_>>>(
                    d_kb, kq_[il], ks_[il], hkq_[il], hks_[il], pt_[il], d_meta_b, M, kv_dim, kv_bits_);
                store_kvq4_stream_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, M), 256, 0, stream_>>>(
                    d_vb, vq_[il], vs_[il], hvq_[il], hvs_[il], pt_[il], d_meta_b, M, kv_dim, kv_bits_);
            } else if (kv_q4_) {
                store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, M), 256, 0, stream_>>>(d_kb, kq_[il], ks_[il], d_meta_b, M, kv_dim, kv_bits_);
                store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, M), 256, 0, stream_>>>(d_vb, vq_[il], vs_[il], d_meta_b, M, kv_dim, kv_bits_);
            } else {
                store_pos_batched_kernel<<<dim3((kv_dim + 255) / 256, M), 256, 0, stream_>>>(kcache_[il], d_kb, d_meta_b, M, kv_dim);
                store_pos_batched_kernel<<<dim3((kv_dim + 255) / 256, M), 256, 0, stream_>>>(vcache_[il], d_vb, d_meta_b, M, kv_dim);
            }
            P("attn.store");
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const int n_z = 8;
        if (kv_q4_) {
            if (kv_stream_) stream_resolve(il, d_cellsb, d_ncellsb, M, max_cells);
            const int* ptp = kv_stream_ ? pt_[il] : nullptr;
            attn_scores_all_q4_kernel<<<dim3(nh, M, n_z), 256, 0, stream_>>>(
                d_qb, kq_[il], ks_[il], d_cellsb, d_ncellsb, d_cells_scoresb, nh, nkv, hd, kv_dim, scale, q_dim,
                max_cells, kv_bits_, ptp);
            P("attn.scores");
            softmax_all_kernel<<<dim3(nh, M), 256, 0, stream_>>>(d_cells_scoresb, d_ncellsb, nh, max_cells);
            P("attn.softmax");
            attn_accum_all_q4_kernel<<<dim3(nh, M), hd, 0, stream_>>>(
                d_cells_scoresb, vq_[il], vs_[il], d_cellsb, d_ncellsb, d_gateAb, d_attnb, nh, nkv, hd, kv_dim, q_dim,
                max_cells, kv_bits_, ptp);
        } else {
            attn_scores_all_kernel<<<dim3(nh, M, n_z), 256, 0, stream_>>>(
                d_qb, kcache_[il], d_cellsb, d_ncellsb, d_cells_scoresb, nh, nkv, hd, kv_dim, scale, q_dim, max_cells);
            P("attn.scores");
            softmax_all_kernel<<<dim3(nh, M), 256, 0, stream_>>>(d_cells_scoresb, d_ncellsb, nh, max_cells);
            P("attn.softmax");
            attn_accum_all_kernel<<<dim3(nh, M), hd, 0, stream_>>>(
                d_cells_scoresb, vcache_[il], d_cellsb, d_ncellsb, d_gateAb, d_attnb, nh, nkv, hd, kv_dim, q_dim, max_cells);
        }
        P("attn.accum");
        gemvb(d.attn_output, d_attnb, d_curb, ne, q_dim);
        P("attn.out");
    }

    void batched_moe(int il) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd, M = M_;
        const int n_exp = cfg_.n_expert, k = cfg_.n_expert_used;
        const int n_ff = cfg_.n_ff_exp, n_shexp = cfg_.n_ff_shexp;
        const bool ovl = (d.t_shexp_gu.kind == 1 && d.t_down_shexp.kind == 1 && !skip_moe_shared_ &&
                          !skip_moe_router_ && !skip_moe_exp_);
        cudaEvent_t e_start = nullptr, e_join = nullptr;
        if (ovl) {
            const int slot = il & 63;
            e_start = ev_moe_start_[slot];
            e_join = ev_moe_join_[slot];
            // Форк ветки shared-expert на stream2_: она не зависит от роутера и экспертов (только от d_mixedb).
            ZCUDA_CHECK(cudaEventRecord(e_start, stream_));
            ZCUDA_CHECK(cudaStreamWaitEvent(stream2_, e_start, 0));
            if (!tgemv_if(d.t_shexp_gu, d_mixedb, d_shexp_gu_, M, stream2_, d_tpartial2_))
                throw std::runtime_error("shexp_gu tgemv failed");
            silu_mul_gu_batched_kernel<<<(M * n_shexp + 255) / 256, 256, 0, stream2_>>>(d_shexp_gu_, d_moe_hidb, M, n_shexp);
            dot_row_batched_kernel<<<M, 256, 0, stream2_>>>(static_cast<const float*>(d.gate_inp_shexp.p), d_mixedb,
                                                            d_moe_sgateb, M, ne);
            if (!tgemv_if(d.t_down_shexp, d_moe_hidb, d_moe_sdb, M, stream2_, d_tpartial2_))
                throw std::runtime_error("shexp_down tgemv failed");
            ZCUDA_CHECK(cudaEventRecord(e_join, stream2_));
        }
        if (!skip_moe_router_) {
            if (!tgemv_if(d.t_router, d_mixedb, d_routerb, M)) gemvb(d.gate_inp, d_mixedb, d_routerb, n_exp, ne);
            P("moe.rgate");
            const float wmul = (cfg_.expert_weights_scale != 0.0f && cfg_.expert_weights_scale != 1.0f) ? cfg_.expert_weights_scale : 1.0f;
            router_topk_warp_kernel<<<M, 32, 0, stream_>>>(d_routerb, n_exp, k, wmul, d_moe_idsb, d_moe_wb);
            P("moe.rgate");
        }
        const size_t row_g = tensor_row_bytes(d.gate_exps.gt(), ne);
        const size_t row_d = tensor_row_bytes(d.down_exps.gt(), n_ff);
        const size_t off_g = static_cast<size_t>(n_ff) * row_g;
        const size_t off_d = static_cast<size_t>(ne) * row_d;
        if (!skip_moe_exp_) {
            const bool pre = pre_mix_on();
            static const bool pre_hid = std::getenv("ZEUS_NO_PRE_HID") == nullptr;
            int mrc = moe_gateup_multi(d.gate_exps.type, d.gate_exps.p, d.up_exps.p, d_moe_idsb, off_g, d_mixedb,
                                       d_moe_hid_k, M, k, n_ff, ne, stream_, pre ? d_xq_mixed_ : nullptr,
                                       pre ? d_xsc_mixed_ : nullptr, pre_hid ? d_xq_hid_ : nullptr,
                                       pre_hid ? d_xsc_hid_ : nullptr);
            if (mrc == 0) {
                P("moe.gate_up");
                mrc = moe_down_multi(d.down_exps.type, d.down_exps.p, d_moe_idsb, off_d, d_moe_hid_k, d_moe_de_k, M, k,
                                     ne, n_ff, stream_, pre_hid ? d_xq_hid_ : nullptr,
                                     pre_hid ? d_xsc_hid_ : nullptr);
                if (mrc != 0) throw std::runtime_error("moe_down_multi rc=" + std::to_string(mrc));
                P("moe.down");
                moe_weighted_sum_batched_kernel<<<dim3((ne + 255) / 256, M), 256, 0, stream_>>>(
                    d_moe_de_k, d_moe_wb, d_ffnb, M, k, ne);
                P("moe.wsum");
            } else for (int m = 0; m < M; ++m) {
                const float* xm = d_mixedb + static_cast<size_t>(m) * ne;
                int rc = moe_gemv_dual(d.gate_exps.type, d.gate_exps.p, d.up_exps.p, d_moe_idsb + m * k, off_g, xm,
                                       d_moe_hid_k, n_ff, ne, k);
                if (rc != 0) throw std::runtime_error("moe_batched gate_up rc=" + std::to_string(rc));
                P("moe.gate_up");
                rc = moe_gemv_dual(d.down_exps.type, d.down_exps.p, nullptr, d_moe_idsb + m * k, off_d, d_moe_hid_k,
                                   d_moe_de_k, ne, n_ff, k);
                if (rc != 0) throw std::runtime_error("moe_batched down rc=" + std::to_string(rc));
                P("moe.down");
                moe_weighted_sum_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(d_moe_de_k, d_moe_wb + m * k,
                                                                              d_ffnb + static_cast<size_t>(m) * ne, ne, k);
                P("moe.wsum");
            }
        }
        if (ovl) {
            ZCUDA_CHECK(cudaStreamWaitEvent(stream_, e_join, 0));
            moe_add_shexp_batched_kernel<<<(M * ne + 255) / 256, 256, 0, stream_>>>(d_ffnb, d_moe_sdb, d_moe_sgateb, M, ne);
            P("moe.sgate");
            return;
        }
        if (skip_moe_shared_) return;
        if (d.t_shexp_gu.kind == 1) {
            if (!tgemv_if(d.t_shexp_gu, d_mixedb, d_shexp_gu_, M)) {
                if (!tgemv_if(d.t_gate_shexp, d_mixedb, d_moe_gb, M)) gemvb(d.gate_shexp, d_mixedb, d_moe_gb, n_shexp, ne);
                if (!tgemv_if(d.t_up_shexp, d_mixedb, d_moe_ub, M)) gemvb(d.up_shexp, d_mixedb, d_moe_ub, n_shexp, ne);
            }
        } else {
            if (!tgemv_if(d.t_gate_shexp, d_mixedb, d_moe_gb, M)) gemvb(d.gate_shexp, d_mixedb, d_moe_gb, n_shexp, ne);
            if (!tgemv_if(d.t_up_shexp, d_mixedb, d_moe_ub, M)) gemvb(d.up_shexp, d_mixedb, d_moe_ub, n_shexp, ne);
        }
        if (d.t_shexp_gu.kind == 1)
            silu_mul_gu_batched_kernel<<<(M * n_shexp + 255) / 256, 256, 0, stream_>>>(d_shexp_gu_, d_moe_hidb, M, n_shexp);
        else
            silu_mul_kernel<<<(M * n_shexp + 255) / 256, 256, 0, stream_>>>(d_moe_gb, d_moe_ub, d_moe_hidb, M * n_shexp);
        P("moe.sup");
        dot_row_batched_kernel<<<M, 256, 0, stream_>>>(static_cast<const float*>(d.gate_inp_shexp.p), d_mixedb,
                                                       d_moe_sgateb, M, ne);
        if (d.t_down_shexp.kind == 1) {
            int rc = shexp_down_add_q8(d.t_down_shexp.data, d.t_down_shexp.scales, d_moe_hidb, d_moe_sgateb, d_ffnb,
                                       d_tpartial_, M, ne, n_shexp, stream_);
            if (rc != 0) throw std::runtime_error("shexp_down_add_q8 rc=" + std::to_string(rc));
        } else {
            if (!tgemv_if(d.t_down_shexp, d_moe_hidb, d_moe_sdb, M)) gemvb(d.down_shexp, d_moe_hidb, d_moe_sdb, ne, n_shexp);
            moe_add_shexp_batched_kernel<<<(M * ne + 255) / 256, 256, 0, stream_>>>(d_ffnb, d_moe_sdb, d_moe_sgateb, M, ne);
        }
        P("moe.sgate");
    }

    bool bprof_ = std::getenv("ZEUS_BATCH_PROF") != nullptr;
    std::vector<cudaEvent_t> bev_;
    void bmark() { if (!bprof_ || graph_capturing_) return; cudaEvent_t e; cudaEventCreate(&e); cudaEventRecord(e, stream_); bev_.push_back(e); }

    bool lprof_ = std::getenv("ZEUS_LPROF") != nullptr;
    std::vector<std::pair<const char*, cudaEvent_t>> lev_;
    std::vector<cudaEvent_t> lev_pool_;
    void P(const char* tag) {
        if (!lprof_ || graph_capturing_) return;
        if (lev_pool_.size() <= lev_.size()) {
            cudaEvent_t e; cudaEventCreate(&e); lev_pool_.push_back(e);
        }
        cudaEvent_t e = lev_pool_[lev_.size()];
        cudaEventRecord(e, stream_);
        lev_.push_back({tag, e});
    }
    void lp_report(int M) {
        if (!lprof_) return;
        std::map<std::string, double> sums;
        for (size_t i = 0; i + 1 < lev_.size(); ++i) {
            float ms = 0; cudaEventElapsedTime(&ms, lev_[i].second, lev_[i + 1].second);
            sums[lev_[i + 1].first] += ms;
        }
        double tot = 0;
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : sums) { v.push_back({kv.second, kv.first}); tot += kv.second; }
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::fprintf(stderr, "[lprof] M=%d total=%.2f ms\n", M, tot);
        for (auto& q : v) std::fprintf(stderr, "  %-18s %7.2f ms\n", q.second.c_str(), q.first);
        lev_.clear();
    }

    std::vector<int> run_batch(const std::vector<int>& toks, int pos0) {
        const int M = static_cast<int>(toks.size());
        if (M < 1 || M > BMAX) throw std::runtime_error("run_batch: M out of range");
        const int ne = cfg_.n_embd, hc = cfg_.hc, lr = cfg_.hc_low_rank;
        M_ = M;
        batch_start_ = tokens_.size();
        batch_M_ = M;
        if (static_cast<int>(batch_start_) != pos0) pos0 = static_cast<int>(batch_start_);
        df2_last_pos_ = pos0;
        const auto hp0 = std::chrono::steady_clock::now();
        for (int m = 0; m < M; ++m) {
            const int tok = toks[m];
            dequant_row(token_embd_type_, token_embd_ptr_ + static_cast<size_t>(tok) * token_embd_row_bytes_,
                        static_cast<uint64_t>(ne), pinned_xb + static_cast<size_t>(m) * ne);
            if (any_ple_) {
                std::vector<float> emb = build_ple_emb(tok, pos0 + m);
                std::memcpy(pinned_pleb + static_cast<size_t>(m) * ple_emb_floats_, emb.data(),
                            static_cast<size_t>(ple_emb_floats_) * sizeof(float));
            }
            tokens_.push_back(tok);
        }
        pinned_meta_b[0] = pos0;
        pinned_meta_b[1] = 0;
        const double host_prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hp0).count();
        auto enqueue = [&]() {
            ZCUDA_CHECK(cudaMemcpyAsync(d_xb, pinned_xb, static_cast<size_t>(M) * ne * sizeof(float), cudaMemcpyHostToDevice, stream_));
            if (any_ple_) {
                ZCUDA_CHECK(cudaMemcpyAsync(d_ple_embb, pinned_pleb, static_cast<size_t>(M) * ple_emb_floats_ * sizeof(float),
                                            cudaMemcpyHostToDevice, stream_));
            }
            ZCUDA_CHECK(cudaMemcpyAsync(d_meta_b, pinned_meta_b, 4 * sizeof(int), cudaMemcpyHostToDevice, stream_));
            bev_.clear();
            bmark();
            fill_hc_batched_kernel<<<(M * ne + 255) / 256, 256, 0, stream_>>>(d_resb, d_xb, M, hc, ne);
            const float* pend_cur = nullptr;
            const float* pend_inj = nullptr;
            for (int il = 0; il < cfg_.n_layer; ++il) {
                const DevLayer& d = L[il];
                if (d.is_ple) {
                    if (pend_cur) {
                        hc_combine_batched_kernel<<<(M * ne + 255) / 256, 256, 0, stream_>>>(d_resb, pend_cur, pend_inj, M, hc, ne);
                        pend_cur = nullptr;
                        pend_inj = nullptr;
                    }
                    batched_ple(il);
                }
                hc_mix_batched(d_resb, d.hc_attn_norm, d.hc_attn_down_inject, d.t_hc_ad, d.hc_attn_up, d.t_hc_au, d_mixedb, d_injectb,
                               pend_cur, pend_inj);
                if (df2_ && il > 0 && df2_tap_slot_[il - 1] >= 0) {
                    const int total = M * ne;
                    df2_tap_landing_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                        d_resb, df2_tap_landing_, M, hc, ne, df2_tap_slot_[il - 1], df2_ntaps_);
                }
                pend_cur = nullptr;
                pend_inj = nullptr;
                if (bprof_) bmark();
                if (d.recurrent) batched_gdn(il); else batched_attn(il, pos0);
                if (bprof_) bmark();
                P("comb1");
                if (bprof_) bmark();
                hc_mix_batched(d_resb, d.hc_ffn_norm, d.hc_ffn_down_inject, d.t_hc_fd, d.hc_ffn_up, d.t_hc_fu, d_mixedb, d_injectb,
                               d_curb, d_injectb);
                if (bprof_) bmark();
                batched_moe(il);
                if (bprof_) bmark();
                pend_cur = d_ffnb;
                pend_inj = d_injectb;
                P("comb2");
                if (bprof_) bmark();
            }
            if (pend_cur) {
                hc_combine_batched_kernel<<<(M * ne + 255) / 256, 256, 0, stream_>>>(d_resb, pend_cur, pend_inj, M, hc, ne);
            }
            if (bprof_) bmark();
            store_pos_ring_kernel<<<dim3((hc * ne + 255) / 256, M), 256, 0, stream_>>>(d_h_hist, d_resb, d_meta_b, M,
                                                                                      hc * ne, h_hist_cap_);
            rmsnorm_group_kernel<<<M * hc, 256, 0, stream_>>>(d_resb, static_cast<const float*>(out_hc_norm_.p), d_xnb, ne, hc, cfg_.rms_eps);
            gemvb(out_hc_down_, d_xnb, d_lob, lr, hc * ne);
            scale_silu_kernel<<<(M * lr + 255) / 256, 256, 0, stream_>>>(d_lob, 1.0f / hc, M * lr);
            gemvb(out_hc_up_, d_lob, d_gate_hcb, hc * ne, lr);
            mean_gate_batched_kernel<<<(M * ne + 255) / 256, 256, 0, stream_>>>(d_xnb, d_gate_hcb, d_mixedb, M, hc, ne);
            P("final.hc");
            gemvb(output_, d_mixedb, d_logitsb, cfg_.vocab, ne);
            P("final.logits");
            argmax_fast(d_logitsb, cfg_.vocab, d_out_idxb, M);
            P("final.argmax");
        };
        if (bprof_ || std::getenv("ZEUS_NO_BGRAPH")) {
            enqueue();
        } else {
            if (!bgraph_[M]) {
                ZCUDA_CHECK(cudaStreamSynchronize(stream_));
                cudaGraph_t graph;
                graph_capturing_ = true;
                ZCUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                enqueue();
                ZCUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
                ZCUDA_CHECK(cudaGraphInstantiate(&bgraph_[M], graph, nullptr, nullptr, 0));
                cudaGraphDestroy(graph);
                graph_capturing_ = false;
            }
            ZCUDA_CHECK(cudaGraphLaunch(bgraph_[M], stream_));
        }
        std::vector<int> preds(M);
        ZCUDA_CHECK(cudaMemcpyAsync(preds.data(), d_out_idxb, M * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        ZCUDA_CHECK(cudaStreamSynchronize(stream_));
        if (bprof_) {
            double ph[8] = {0};
            for (size_t i = 1; i < bev_.size(); ++i) {
                float ms = 0; cudaEventElapsedTime(&ms, bev_[i - 1], bev_[i]);
                const int idx = static_cast<int>(i - 1);
                if (idx < 6 * cfg_.n_layer) ph[idx % 6] += ms;
                else ph[6] += ms;
            }
            std::fprintf(stderr, "[bprof] M=%d host_prep=%.2f | hc_attn=%.2f branch=%.2f comb1=%.2f hc_ffn=%.2f moe=%.2f comb2=%.2f final=%.2f ms\n",
                         M, host_prep_ms, ph[0], ph[1], ph[2], ph[3], ph[4], ph[5], ph[6]);
            for (auto e : bev_) cudaEventDestroy(e);
            bev_.clear();
        }
        if (use_draft_vocab_) {
            const int nb = ARGMAX_NBLK;
            std::vector<int> pidx(static_cast<size_t>(M) * nb);
            std::vector<float> pval(static_cast<size_t>(M) * nb);
            ZCUDA_CHECK(cudaMemcpy(pidx.data(), d_argmax_idx_, pidx.size() * sizeof(int), cudaMemcpyDeviceToHost));
            ZCUDA_CHECK(cudaMemcpy(pval.data(), d_argmax_val_, pval.size() * sizeof(float), cudaMemcpyDeviceToHost));
            static const float margin = []() {
                const char* e = std::getenv("ZEUS_DRAFT_MARGIN");
                return e ? static_cast<float>(std::atof(e)) : 5.0f;
            }();
            const size_t before = draft_vocab_.size();
            for (int m = 0; m < M; ++m) {
                const int off = m * nb;
                float mx = -1e30f;
                for (int b = 0; b < nb; ++b) mx = std::max(mx, pval[off + b]);
                for (int b = 0; b < nb; ++b)
                    if (pval[off + b] >= mx - margin) draft_vocab_add(pidx[off + b]);
            }
            for (int pv : preds) draft_vocab_add(pv);
            if (!toks.empty()) draft_vocab_add(toks[0]);
            if (std::getenv("ZEUS_DRAFT_STATS"))
                std::fprintf(stderr, "[draft_vocab] M=%d added=%zu size=%zu\n", M, draft_vocab_.size() - before,
                             draft_vocab_.size());
        }
        lp_report(M);
        pos_ = pos0 + M;
        return preds;
    }

    // Откат к принятому префиксу keep (0..batch_M_): восстановление GDN/conv/PLE состояний из снапшотов.
    void rollback(int keep) {
        const int M = batch_M_;
        if (keep < 0 || keep > M) throw std::runtime_error("rollback: keep out of range");
        const int ne = cfg_.n_embd, hc = cfg_.hc;
        const int d_state = cfg_.ssm_d_state, n_v_heads = cfg_.ssm_dt_rank;
        const int head_v_dim = cfg_.ssm_d_inner / n_v_heads;
        const int key_dim = d_state * cfg_.ssm_n_group;
        const int conv_channels = key_dim * 2 + cfg_.ssm_d_inner;
        const size_t state_sz = static_cast<size_t>(n_v_heads) * d_state * head_v_dim;
        const size_t conv_sz = static_cast<size_t>(cfg_.ssm_d_conv - 1) * conv_channels;
        for (int il = 0; il < cfg_.n_layer; ++il) {
            if (cfg_.recurrent[il]) {
                if (keep < M) {
                    ZCUDA_CHECK(cudaMemcpyAsync(ssm_state_[il], snap_state_[il] + static_cast<size_t>(keep) * state_sz,
                                                state_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                    ZCUDA_CHECK(cudaMemcpyAsync(conv_state_[il], snap_conv_[il] + static_cast<size_t>(keep) * conv_sz,
                                                conv_sz * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                }
            }
            if (cfg_.is_ple_layer[il]) {
                const int hist = (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram_size;
                const size_t psz = static_cast<size_t>(hist) * hc * ne;
                if (keep < M) {
                    ZCUDA_CHECK(cudaMemcpyAsync(ple_state_[il], snap_ple_[il] + static_cast<size_t>(keep) * psz,
                                                psz * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                }
            }
        }
        tokens_.resize(batch_start_ + keep);
        pos_ = static_cast<int>(batch_start_) + keep;
        ZCUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // ==================== Pre-fill большими чанками (T до pf_Tmax, FP16 TC GEMM) ====================
    int pf_Tmax = 0;
    int pf_f16_cap_ = 0;
    int pf_idx_chunk_ = 0;
    bool pf_ready_ = false;
    bool pf_bm_auto = true;
    pf::GroupBufs pf_gb;
    float *pf_x = nullptr, *pf_ple_emb = nullptr, *pf_res = nullptr, *pf_xn = nullptr;
    float *pf_loinj = nullptr, *pf_lo = nullptr, *pf_inj = nullptr, *pf_gate_hc = nullptr, *pf_mixed = nullptr;
    float *pf_curb = nullptr, *pf_ffnb = nullptr;
    float *pf_ple_key = nullptr, *pf_ple_value = nullptr, *pf_ple_kn = nullptr, *pf_ple_qn = nullptr;
    float *pf_ple_gate = nullptr, *pf_ple_gated = nullptr, *pf_ple_normed = nullptr, *pf_ple_conv = nullptr;
    float *pf_qkvb = nullptr, *pf_bab = nullptr, *pf_betab = nullptr, *pf_gateb = nullptr;
    float *pf_convb = nullptr, *pf_coreb = nullptr, *pf_finalb = nullptr;
    float *pf_krawb = nullptr, *pf_iqb = nullptr, *pf_scores_poolb = nullptr, *pf_cells_scoresb = nullptr;
    int *pf_cellsb = nullptr, *pf_ncellsb = nullptr;
    float *pf_qfullb = nullptr, *pf_qb = nullptr, *pf_gateAb = nullptr, *pf_kb = nullptr, *pf_vb = nullptr, *pf_attnb = nullptr;
    float *pf_router = nullptr, *pf_moe_hid1 = nullptr, *pf_moe_hid2 = nullptr, *pf_moe_de = nullptr;
    float *pf_moe_gb = nullptr, *pf_moe_ub = nullptr, *pf_moe_hidb = nullptr, *pf_moe_sdb = nullptr, *pf_moe_sgate = nullptr;
    __half* pf_moe_h1_16 = nullptr;
    __half* pf_moe_de16 = nullptr;
    int8_t* pf_x8 = nullptr;
    float* pf_xs = nullptr;
    int8_t* pf_h1_8 = nullptr;
    float* pf_h1_s = nullptr;
    float* pf_shexp_gu = nullptr;
    int *pf_moe_ids = nullptr;
    float *pf_moe_w = nullptr, *pf_logits = nullptr;
    int *pf_out_idx = nullptr, *pf_posdev = nullptr;
    int *pf_num_tiles = nullptr, *pf_bounds = nullptr, *pf_cursor = nullptr, *pf_row_slot = nullptr;
    int *pf_tile_expert = nullptr, *pf_tile_row0 = nullptr;
    float* pf_pin_x = nullptr;
    float* pf_pin_ple = nullptr;
    int* pf_pin_pos = nullptr;
    __half* pf_x16 = nullptr;
    __half* pf_w16 = nullptr;
    __half* pf_lo16 = nullptr;
    __half* pf_k16 = nullptr;
    __half* pf_v16 = nullptr;
    __half* pf_qk16 = nullptr;
    uint32_t* pf_uni = nullptr;
    int* pf_ucnt = nullptr;
    float* pf_splitk = nullptr;
    float* pf_gcum = nullptr;
    float* pf_gdnA = nullptr;
    float* pf_gdnP = nullptr;
    bool pf_prof_ = false;
    std::vector<cudaEvent_t> pf_evs_;
    std::vector<const char*> pf_tags_;

    void pf_init(int Tmax) {
        if (pf_ready_) return;
        const int ne = cfg_.n_embd, hc = cfg_.hc, lr = cfg_.hc_low_rank;
        const int hd = cfg_.key_length, nh = cfg_.n_head, nkv = cfg_.n_head_kv;
        const int q_dim = nh * hd, kv_dim = nkv * hd;
        const int d_state = cfg_.ssm_d_state, n_k_heads = cfg_.ssm_n_group, n_v_heads = cfg_.ssm_dt_rank;
        const int key_dim = d_state * n_k_heads, value_dim = cfg_.ssm_d_inner;
        const int conv_dim = key_dim * 2 + value_dim;
        const int idx_dim = cfg_.indexer_head_size, idx_h = cfg_.indexer_n_head;
        const int max_cells = cfg_.indexer_top_k + 16;
        const int max_pools = max_ctx / 4 + 32;
        pf_idx_chunk_ = Tmax;
        if (max_ctx > 8192) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const size_t other = static_cast<size_t>(Tmax) * 760000ull + 96ull * 1024 * 1024;
            const size_t margin = 300ull * 1024 * 1024;
            size_t avail = (free_b > other + margin) ? (free_b - other - margin) : 0;
            if (avail > 256ull * 1024 * 1024) avail = 256ull * 1024 * 1024;
            const int budget_floats = static_cast<int>(avail / 4);
            pf_idx_chunk_ = std::max(1, std::min(Tmax, budget_floats / max_pools));
        }
        const int n_exp = cfg_.n_expert, k = cfg_.n_expert_used, n_ff = cfg_.n_ff_exp, n_shexp = cfg_.n_ff_shexp;
        pf_Tmax = Tmax;
        pf_x = alloc<float>(static_cast<size_t>(Tmax) * ne);
        pf_ple_emb = alloc<float>(static_cast<size_t>(Tmax) * std::max(1, ple_emb_floats_));
        pf_res = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_xn = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_loinj = alloc<float>(static_cast<size_t>(Tmax) * (lr + hc));
        pf_lo = alloc<float>(static_cast<size_t>(Tmax) * lr);
        pf_inj = alloc<float>(static_cast<size_t>(Tmax) * hc);
        pf_gate_hc = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_mixed = alloc<float>(static_cast<size_t>(Tmax) * ne);
        pf_curb = alloc<float>(static_cast<size_t>(Tmax) * ne);
        pf_ffnb = alloc<float>(static_cast<size_t>(Tmax) * ne);
        pf_ple_key = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_ple_value = alloc<float>(static_cast<size_t>(Tmax) * ne);
        pf_ple_kn = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_ple_qn = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_ple_gate = alloc<float>(static_cast<size_t>(Tmax) * hc);
        pf_ple_gated = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_ple_normed = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_ple_conv = alloc<float>(static_cast<size_t>(Tmax) * hc * ne);
        pf_qkvb = alloc<float>(static_cast<size_t>(Tmax) * (conv_dim + value_dim));
        pf_bab = alloc<float>(static_cast<size_t>(Tmax) * 2 * n_v_heads);
        pf_betab = alloc<float>(static_cast<size_t>(Tmax) * n_v_heads);
        pf_gateb = alloc<float>(static_cast<size_t>(Tmax) * n_v_heads);
        pf_convb = alloc<float>(static_cast<size_t>(Tmax) * conv_dim);
        pf_coreb = alloc<float>(static_cast<size_t>(Tmax) * value_dim);
        pf_finalb = alloc<float>(static_cast<size_t>(Tmax) * value_dim);
        pf_krawb = alloc<float>(static_cast<size_t>(Tmax) * idx_dim);
        pf_iqb = alloc<float>(static_cast<size_t>(Tmax) * idx_h * idx_dim);
        pf_scores_poolb = alloc<float>(static_cast<size_t>(pf_idx_chunk_) * max_pools);
        // pf_cells_scoresb не нужен: fused QSA считает softmax online без промежуточных scores.
        pf_cellsb = alloc<int>(static_cast<size_t>(Tmax) * max_cells);
        pf_ncellsb = alloc<int>(Tmax);
        pf_qfullb = alloc<float>(static_cast<size_t>(Tmax) * 2 * q_dim);
        pf_qb = alloc<float>(static_cast<size_t>(Tmax) * q_dim);
        pf_gateAb = alloc<float>(static_cast<size_t>(Tmax) * q_dim);
        pf_kb = alloc<float>(static_cast<size_t>(Tmax) * kv_dim);
        pf_vb = alloc<float>(static_cast<size_t>(Tmax) * kv_dim);
        pf_attnb = alloc<float>(static_cast<size_t>(Tmax) * q_dim);
        pf_router = alloc<float>(static_cast<size_t>(Tmax) * n_exp);
        pf_moe_ids = alloc<int>(static_cast<size_t>(Tmax) * k);
        pf_moe_w = alloc<float>(static_cast<size_t>(Tmax) * k);
        pf_moe_hid1 = alloc<float>(static_cast<size_t>(Tmax) * k * n_ff);
        pf_moe_hid2 = alloc<float>(static_cast<size_t>(Tmax) * k * n_ff);
        pf_moe_h1_16 = alloc<__half>(static_cast<size_t>(Tmax) * k * n_ff);
        pf_moe_de16 = alloc<__half>(static_cast<size_t>(Tmax) * k * ne);
        pf_x8 = alloc<int8_t>(static_cast<size_t>(Tmax) * ne);
        pf_xs = alloc<float>(static_cast<size_t>(Tmax) * (ne / 32));
        pf_h1_8 = alloc<int8_t>(static_cast<size_t>(Tmax) * k * n_ff);
        pf_h1_s = alloc<float>(static_cast<size_t>(Tmax) * k * (n_ff / 32));
        pf_shexp_gu = alloc<float>(static_cast<size_t>(Tmax) * 2 * n_shexp);
        {
            const bool need_de_f32 = (std::getenv("ZEUS_PF_MOE_INT8") != nullptr) ||
                                     (std::getenv("ZEUS_PF_DE_FP32") != nullptr);
            if (need_de_f32) pf_moe_de = alloc<float>(static_cast<size_t>(Tmax) * k * ne);
        }
        pf_moe_gb = alloc<float>(static_cast<size_t>(Tmax) * n_shexp);
        pf_moe_ub = alloc<float>(static_cast<size_t>(Tmax) * n_shexp);
        pf_moe_hidb = alloc<float>(static_cast<size_t>(Tmax) * n_shexp);
        pf_moe_sdb = alloc<float>(static_cast<size_t>(Tmax) * ne);
        pf_moe_sgate = alloc<float>(Tmax);
        pf_logits = alloc<float>(cfg_.vocab);
        pf_x16 = alloc<__half>(static_cast<size_t>(Tmax) * 8192);
        pf_lo16 = alloc<__half>(static_cast<size_t>(Tmax) * 256);
        pf_w16 = alloc<__half>(12288ull * 2048ull);
        pf_f16_cap_ = kv_q4_ ? std::min(max_ctx, 4096) : max_ctx;
        pf_k16 = alloc<__half>(static_cast<size_t>(pf_f16_cap_) * kv_dim);
        pf_v16 = alloc<__half>(static_cast<size_t>(pf_f16_cap_) * kv_dim);
        pf_qk16 = alloc<__half>(static_cast<size_t>(Tmax) * 2 * cfg_.ssm_d_state * cfg_.ssm_n_group);
        {
            const int max_cells_ = cfg_.indexer_top_k + 16;
            const int ustride_ = 2 * max_cells_ + 8;
            const int pairs_max_ = (Tmax + 1) / 2 + 1;
            pf_uni = alloc<uint32_t>(static_cast<size_t>(pairs_max_) * ustride_);
            pf_ucnt = alloc<int>(pairs_max_);
        }
        pf_splitk = alloc<float>(4ull * Tmax * 512ull);
        {
            const int nchunks_max = (Tmax + pf::PF_GDN_CH - 1) / pf::PF_GDN_CH;
            pf_gcum = alloc<float>(static_cast<size_t>(Tmax) * n_v_heads);
            const size_t ap_sz = static_cast<size_t>(nchunks_max) * n_v_heads * pf::PF_GDN_AP_STRIDE;
            pf_gdnA = alloc<float>(ap_sz);
            pf_gdnP = alloc<float>(ap_sz);
        }
        pf_out_idx = alloc<int>(1);
        pf_posdev = alloc<int>(4);

        pf_gb.tile_bm = std::getenv("ZEUS_PF_BM") ? std::max(16, std::atoi(std::getenv("ZEUS_PF_BM"))) : 32;
        if (pf_gb.tile_bm != 32 && pf_gb.tile_bm != 64 && pf_gb.tile_bm != 128) pf_gb.tile_bm = 32;
        pf_bm_auto = std::getenv("ZEUS_PF_BM") == nullptr;
        pf_gb.max_tiles = (Tmax * k) / pf_gb.tile_bm + n_exp + 64;
        pf_num_tiles = alloc<int>(1);
        pf_bounds = alloc<int>(n_exp + 1);
        pf_cursor = alloc<int>(n_exp);
        pf_row_slot = alloc<int>(static_cast<size_t>(Tmax) * k);
        pf_tile_expert = alloc<int>(pf_gb.max_tiles);
        pf_tile_row0 = alloc<int>(pf_gb.max_tiles);
        pf_gb.num_tiles = pf_num_tiles;
        pf_gb.bounds = pf_bounds;
        pf_gb.cursor = pf_cursor;
        pf_gb.row_slot = pf_row_slot;
        pf_gb.tile_expert = pf_tile_expert;
        pf_gb.tile_row0 = pf_tile_row0;

        if (std::getenv("ZEUS_KV_DEBUG")) mem_dbg("pf_init");
        ZCUDA_CHECK(cudaHostAlloc(&pf_pin_x, static_cast<size_t>(Tmax) * ne * sizeof(float), cudaHostAllocDefault));
        ZCUDA_CHECK(cudaHostAlloc(&pf_pin_ple, static_cast<size_t>(Tmax) * std::max(1, ple_emb_floats_) * sizeof(float),
                                 cudaHostAllocDefault));
        ZCUDA_CHECK(cudaHostAlloc(&pf_pin_pos, 4 * sizeof(int), cudaHostAllocDefault));
        pf::iq_init_tables(stream_);
        pf_prof_ = std::getenv("ZEUS_PF_PROF") != nullptr;
        if (pf_prof_) {
            pf_evs_.resize(4096);
            pf_tags_.resize(4096);
            for (auto& e : pf_evs_) cudaEventCreate(&e);
        }
        pf_ready_ = true;
    }

    size_t pf_ev_n_ = 0;
    void pf_mark(const char* tag) {
        if (!pf_prof_) return;
        if (pf_ev_n_ < pf_evs_.size()) {
            cudaEventRecord(pf_evs_[pf_ev_n_], stream_);
            pf_tags_[pf_ev_n_] = tag;
            ++pf_ev_n_;
        }
    }

    pf::MatDesc pf_md(const DevTensor& t) const {
        pf::MatDesc m;
        m.p = t.p;
        m.type = t.type;
        m.rows = t.rows;
        m.cols = t.cols;
        m.row_bytes = tensor_row_bytes(t.gt(), t.cols);
        m.expert_bytes = m.row_bytes * static_cast<size_t>(t.rows);
        return m;
    }

    void pf_prep_x(const float* x, int x_stride, int T, int cols, __half* dst = nullptr) {
        __half* d = dst ? dst : pf_x16;
        const int rc = pf::f32_to_f16(x, x_stride, d, cols, T, cols, stream_);
        if (rc != 0) throw std::runtime_error("pf::f32_to_f16 failed rc=" + std::to_string(rc));
    }
    void pf_gemm16(const DevTensor& t, float* y, int y_stride, int T, int perm_hc = 0, const __half* x16 = nullptr) {
        int rc = pf::deq_mat_f16(pf_md(t), pf_w16, t.cols, perm_hc, stream_);
        if (rc != 0) throw std::runtime_error("pf::deq_mat_f16 failed rc=" + std::to_string(rc) + " type=" + std::to_string(t.type));
        rc = pf::gemm_f16_ex(pf_w16, x16 ? x16 : pf_x16, t.cols, y, y_stride, t.rows, t.cols, T, pf_splitk, stream_);
        if (rc != 0) throw std::runtime_error("pf::gemm_f16 failed rc=" + std::to_string(rc));
    }
    void pf_gemm16_up_mg(const DevTensor& t, const __half* a16, float* mixed, int T, int hc, int ne) {
        int rc = pf::deq_mat_f16(pf_md(t), pf_w16, t.cols, hc, stream_);
        if (rc != 0) throw std::runtime_error("pf::deq_mat_f16(perm) failed rc=" + std::to_string(rc));
        rc = pf::gemm_f16_meangate(pf_w16, a16, t.cols, pf_x16, mixed, hc, ne, t.rows, t.cols, T, stream_);
        if (rc != 0) throw std::runtime_error("pf::gemm_f16_meangate failed rc=" + std::to_string(rc));
    }

    void pf_hc_mix(const DevTensor& norm, const DevTensor& down, const DevTensor& up,
                   const float* comb_cur, const float* comb_inject, float* mixed, float* inject_out, int T) {
        const int ne = cfg_.n_embd, hc = cfg_.hc, lr = cfg_.hc_low_rank, hc_dim = hc * ne;
        if (comb_cur && comb_inject && ne == 2048) {
            hc_combine_norm_h_kernel<<<T * hc, 256, 0, stream_>>>(pf_res, comb_cur, comb_inject,
                                                                  static_cast<const float*>(norm.p), pf_x16, T, hc, ne,
                                                                  cfg_.rms_eps);
        } else {
            if (comb_cur && comb_inject)
                hc_combine_batched_kernel<<<(T * ne + 255) / 256, 256, 0, stream_>>>(pf_res, comb_cur, comb_inject, T, hc, ne);
            if (ne == 2048)
                rmsnorm_group_vec_kernel<<<T * hc, 256, 0, stream_>>>(pf_res, static_cast<const float*>(norm.p), pf_xn, ne, hc,
                                                                      cfg_.rms_eps);
            else
                rmsnorm_group_kernel<<<T * hc, 256, 0, stream_>>>(pf_res, static_cast<const float*>(norm.p), pf_xn, ne, hc,
                                                                  cfg_.rms_eps);
            pf_prep_x(pf_xn, hc_dim, T, hc_dim);
        }
        pf_mark("hc_norm");
        pf_gemm16(down, pf_loinj, lr + hc, T);
        pf_mark("hc_down");
        hc_apply_kernel<<<(T * (lr + hc) + 255) / 256, 256, 0, stream_>>>(pf_loinj, pf_lo, inject_out, T, lr, hc, 1.0f / hc);
        if (hc == 4 && ne == 2048) {
            pf_prep_x(pf_lo, lr, T, lr, pf_lo16);
            pf_gemm16_up_mg(up, pf_lo16, mixed, T, hc, ne);
            pf_mark("hc_up");
        } else {
            pf_prep_x(pf_lo, lr, T, lr);
            pf_gemm16(up, pf_gate_hc, hc_dim, T);
            pf_mark("hc_up");
            mean_gate_batched_kernel<<<(T * ne + 255) / 256, 256, 0, stream_>>>(pf_xn, pf_gate_hc, mixed, T, hc, ne);
        }
        pf_mark("hc_gate");
    }

    void pf_ple(int il, int T) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd, hc = cfg_.hc, hc_dim = hc * ne;
        pf_prep_x(pf_ple_emb, ne, T, ne);
        pf_gemm16(d.ple_key, pf_ple_key, hc_dim, T);
        pf_gemm16(d.ple_value, pf_ple_value, ne, T);
        pf_mark("ple_gem");
        rmsnorm_group_kernel<<<T * hc, 256, 0, stream_>>>(pf_ple_key, static_cast<const float*>(d.ple_norm_key.p), pf_ple_kn,
                                                          ne, hc, cfg_.rms_eps);
        rmsnorm_group_kernel<<<T * hc, 256, 0, stream_>>>(pf_res, static_cast<const float*>(d.ple_norm_query.p), pf_ple_qn,
                                                          ne, hc, cfg_.rms_eps);
        ple_gate_batched_kernel<<<T * hc, 256, 0, stream_>>>(pf_ple_kn, pf_ple_qn, pf_ple_gate, ne);
        ple_gated_batched_kernel<<<dim3((ne + 255) / 256, T), 256, 0, stream_>>>(pf_ple_value, pf_ple_gate, pf_ple_gated, hc, ne);
        rmsnorm_group_kernel<<<T * hc, 256, 0, stream_>>>(pf_ple_gated, static_cast<const float*>(d.ple_norm_conv.p),
                                                          pf_ple_normed, ne, hc, cfg_.rms_eps);
        const int K = cfg_.ple_conv_kernel, dil = cfg_.ple_ngram_size, hist = (K - 1) * dil;
        ple_conv_batched_kernel<<<(hc_dim + 255) / 256, 256, 0, stream_>>>(pf_ple_normed, d_ple_cw, ple_state_[il],
                                                                           nullptr, pf_ple_conv, T, hc_dim, K, dil, hist);
        add2_kernel<<<(T * hc_dim + 255) / 256, 256, 0, stream_>>>(pf_res, pf_ple_gated, pf_ple_conv, T * hc_dim);
        pf_mark("ple_conv");
    }

    void pf_gdn(int il, int T) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd;
        const int d_state = cfg_.ssm_d_state, n_k_heads = cfg_.ssm_n_group, n_v_heads = cfg_.ssm_dt_rank;
        const int head_v_dim = cfg_.ssm_d_inner / n_v_heads;
        const int key_dim = d_state * n_k_heads, value_dim = cfg_.ssm_d_inner;
        const int conv_dim = key_dim * 2 + value_dim;
        const int K = cfg_.ssm_d_conv;
        pf_prep_x(pf_mixed, ne, T, ne);
        pf_gemm16(d.wqkv, pf_qkvb, conv_dim + value_dim, T);
        pf_gemm16(d.beta_alpha, pf_bab, 2 * n_v_heads, T);
        pf_mark("gdn_qkv");
        gdn_gates_batched_kernel<<<(T * n_v_heads + 255) / 256, 256, 0, stream_>>>(
            pf_bab, static_cast<const float*>(d.dt.p), static_cast<const float*>(d.ssm_a.p), pf_betab, pf_gateb, T, n_v_heads);
        {
            const int rc = pf::gdn_conv_prefill(pf_qkvb, static_cast<const float*>(d.conv1d.p), conv_state_[il], pf_convb,
                                               T, conv_dim, conv_dim + value_dim, K, stream_);
            if (rc != 0) throw std::runtime_error("pf::gdn_conv_prefill failed rc=" + std::to_string(rc));
        }
        l2norm_heads_batched_kernel<<<dim3(n_k_heads, T), 128, 0, stream_>>>(pf_convb, d_state, cfg_.rms_eps, conv_dim);
        l2norm_heads_batched_kernel<<<dim3(n_k_heads, T), 128, 0, stream_>>>(pf_convb + key_dim, d_state, cfg_.rms_eps, conv_dim);
        pf::conv_qk_f16(pf_convb, conv_dim, pf_qk16, 2 * key_dim, T, key_dim, stream_);
        pf_mark("gdn_conv");
        if (d_state == 128 && head_v_dim == 128) {
            const int rc = pf::gdn_chunk_prefill(pf_convb, pf_betab, pf_gateb, ssm_state_[il], pf_coreb, T, d_state,
                                                 n_k_heads, n_v_heads, head_v_dim, conv_dim, value_dim,
                                                 pf_gcum, pf_gdnA, pf_gdnP, stream_, pf_qk16, 2 * key_dim);
            if (rc != 0) throw std::runtime_error("pf::gdn_chunk_prefill failed rc=" + std::to_string(rc));
        } else {
            gdn_step_batched_kernel<<<n_v_heads, 256, 0, stream_>>>(
                pf_convb, pf_convb + key_dim, pf_convb + 2 * key_dim, pf_betab, pf_gateb, ssm_state_[il], nullptr,
                pf_coreb, T, d_state, head_v_dim, n_v_heads, n_k_heads, conv_dim, value_dim);
        }
        pf_mark("gdn_ssm");
        gated_norm_batched_kernel<<<dim3(n_v_heads, T), 128, 0, stream_>>>(
            pf_coreb, pf_qkvb + conv_dim, static_cast<const float*>(d.ssm_norm.p), pf_finalb, head_v_dim, cfg_.rms_eps, 1,
            value_dim, conv_dim + value_dim);
        pf_prep_x(pf_finalb, value_dim, T, value_dim);
        pf_mark("gdn_gnorm");
        pf_gemm16(d.ssm_out, pf_curb, ne, T);
        pf_mark("gdn_out");
    }

    void issue_stage_prefix(int il, int pos0, bool wait_attn_done) {
        if (!kv_stream_ || pos0 <= 0) return;
        const int kv_dim = cfg_.n_head_kv * cfg_.key_length;
        const int kv_rowb = (kv_bits_ == 8) ? kv_dim : (kv_dim >> 1);
        const int kv_nsc = kv_dim >> 5;
        const size_t kb = static_cast<size_t>(pos0) * kv_rowb;
        const size_t sb = static_cast<size_t>(pos0) * kv_nsc * 2;
        if (wait_attn_done) ZCUDA_CHECK(cudaStreamWaitEvent(stream2_, ev_stg_attn_done_, 0));
        ZCUDA_CHECK(cudaMemcpyAsync(skq_, cpukq_[il], kb, cudaMemcpyHostToDevice, stream2_));
        ZCUDA_CHECK(cudaMemcpyAsync(sks_, cpuk_s_[il], sb, cudaMemcpyHostToDevice, stream2_));
        ZCUDA_CHECK(cudaMemcpyAsync(svq_, cpuvq_[il], kb, cudaMemcpyHostToDevice, stream2_));
        ZCUDA_CHECK(cudaMemcpyAsync(svs_, cpuv_s_[il], sb, cudaMemcpyHostToDevice, stream2_));
        ZCUDA_CHECK(cudaEventRecord(ev_stg_ready_, stream2_));
        stg_pending_il_ = il;
        stg_pending_ = true;
    }

    void pf_attn(int il, int T, int pos0, int next_qsa_il = -1) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd;
        const int nh = cfg_.n_head, nkv = cfg_.n_head_kv, hd = cfg_.key_length;
        const int q_dim = nh * hd, kv_dim = nkv * hd;
        const int idx_dim = cfg_.indexer_head_size, idx_h = cfg_.indexer_n_head;
        const int ratio = cfg_.compress_ratio[il] > 0 ? cfg_.compress_ratio[il] : 4;
        const int max_cells = cfg_.indexer_top_k + 16;
        const int score_stride = max_ctx / 4 + 32;
        const bool stg = kv_stream_;
        const int kv_rowb = (kv_bits_ == 8) ? kv_dim : (kv_dim >> 1);
        const int kv_nsc = kv_dim >> 5;
        if (stg && pos0 > 0 && !(stg_pending_ && stg_pending_il_ == il)) {
            // fallback без prefetch: префикс слоя host -> staging на основном потоке
            const size_t kb = static_cast<size_t>(pos0) * kv_rowb;
            const size_t sb = static_cast<size_t>(pos0) * kv_nsc * 2;
            ZCUDA_CHECK(cudaMemcpyAsync(skq_, cpukq_[il], kb, cudaMemcpyHostToDevice, stream_));
            ZCUDA_CHECK(cudaMemcpyAsync(sks_, cpuk_s_[il], sb, cudaMemcpyHostToDevice, stream_));
            ZCUDA_CHECK(cudaMemcpyAsync(svq_, cpuvq_[il], kb, cudaMemcpyHostToDevice, stream_));
            ZCUDA_CHECK(cudaMemcpyAsync(svs_, cpuv_s_[il], sb, cudaMemcpyHostToDevice, stream_));
        }
        uint8_t* kdst_q = stg ? skq_ : kq_[il];
        __half* kdst_s = stg ? sks_ : ks_[il];
        uint8_t* vdst_q = stg ? svq_ : vq_[il];
        __half* vdst_s = stg ? svs_ : vs_[il];
        pf_prep_x(pf_mixed, ne, T, ne);
        pf_gemm16(d.idx_k_proj, pf_krawb, idx_dim, T);
        store_pos_ring_kernel<<<dim3((idx_dim + 255) / 256, T), 256, 0, stream_>>>(idx_raw_[il], pf_krawb, pf_posdev,
                                                                                   T, idx_dim, idx_raw_cap_);
        {
            const int rc = pf::pool_update_prefill(idx_raw_[il], static_cast<const float*>(d.idx_k_norm.p),
                                                   idx_pool_[il], pos0, T, ratio, idx_dim, cfg_.rms_eps,
                                                   cfg_.n_rot, cfg_.rope_freq_base, idx_raw_cap_, stream_);
            if (rc != 0) throw std::runtime_error("pf::pool_update_prefill failed rc=" + std::to_string(rc));
        }
        pf_mark("qsa_pool");
        const int cap_pool = cfg_.indexer_top_k / ratio;
        int nd = 0;
        while (nd < T && (pos0 + nd + 1) / ratio <= cap_pool) ++nd;
        if (nd < T) {
            pf_gemm16(d.idx_q_proj, pf_iqb, idx_h * idx_dim, T);
            head_rmsnorm_batched_kernel<<<dim3(idx_h, T), 128, 0, stream_>>>(pf_iqb, static_cast<const float*>(d.idx_q_norm.p),
                                                                             idx_dim, cfg_.rms_eps, idx_h * idx_dim);
            rope_batched_kernel<<<dim3(idx_h, T), cfg_.n_rot / 2, 0, stream_>>>(pf_iqb, idx_dim, cfg_.n_rot, pf_posdev,
                                                                                 cfg_.rope_freq_base);
            pf_mark("qsa_idxprep");
            const int max_pool_chunk = (pos0 + T) / ratio;
            if (pf_idx_chunk_ < T) {
                for (int base = nd; base < T; base += pf_idx_chunk_) {
                    const int rows = std::min(pf_idx_chunk_, T - base);
                    if (idx_dim == 128) {
                        const int nz = 16;
                        idx_score_tile_kernel<<<dim3(nz, (rows + 7) / 8), 256, 0, stream_>>>(
                            pf_iqb + static_cast<size_t>(base) * idx_h * idx_dim, idx_pool_[il], pf_scores_poolb,
                            pos0 + base, rows, ratio, idx_h, idx_dim, score_stride);
                    } else {
                        idx_score_sub_kernel<<<dim3(128, rows), 256, 0, stream_>>>(
                            pf_iqb + static_cast<size_t>(base) * idx_h * idx_dim, idx_pool_[il],
                            pf_scores_poolb, pos0 + base, rows, ratio, idx_h, idx_dim, score_stride);
                    }
                    pf_mark("qsa_idxscore");
                    qsa_select_batched_kernel<<<rows, 512, 0, stream_>>>(
                        pf_scores_poolb, pf_cellsb, pf_ncellsb, pf_posdev, base, 0, base, ratio, cfg_.indexer_top_k,
                        max_ctx, score_stride, max_cells);
                    pf_mark("qsa_selrow");
                }
            } else {
                if (max_pool_chunk > 1300)
                    idx_score_warp2_kernel<<<dim3(256, (T - nd + 1) / 2), 128, 0, stream_>>>(
                        pf_iqb, idx_pool_[il], pf_scores_poolb, pf_posdev, nd, T - nd, ratio, idx_h,
                        idx_dim, score_stride);
                else
                    idx_score_warp_kernel<<<dim3(128, T - nd), 256, 0, stream_>>>(pf_iqb, idx_pool_[il],
                                                                                pf_scores_poolb, pf_posdev, nd, ratio,
                                                                                idx_h, idx_dim, score_stride);
                pf_mark("qsa_idxscore");
                qsa_select_batched_kernel<<<T - nd, 512, 0, stream_>>>(pf_scores_poolb, pf_cellsb, pf_ncellsb, pf_posdev, nd, nd, nd,
                                                                       ratio, cfg_.indexer_top_k, max_ctx, score_stride, max_cells);
            }
        }
        pf_mark("qsa_sel");
        pf_gemm16(d.attn_q, pf_qfullb, 2 * q_dim, T);
        pf_gemm16(d.attn_k, pf_kb, kv_dim, T);
        pf_gemm16(d.attn_v, pf_vb, kv_dim, T);
        if (hd == 256 && cfg_.n_rot <= 64) {
            qsa_q_fused_kernel<<<dim3(nh, T), 256, 0, stream_>>>(pf_qfullb, pf_qb, pf_gateAb,
                                                                 static_cast<const float*>(d.attn_q_norm.p), pf_posdev,
                                                                 nh, cfg_.n_rot, cfg_.rope_freq_base, cfg_.rms_eps);
            if (kv_q4_) {
                qsa_kv_fused_q4_kernel<<<dim3(nkv, T), 256, 0, stream_>>>(
                    pf_kb, pf_vb, static_cast<const float*>(d.attn_k_norm.p), kdst_q, kdst_s, vdst_q, vdst_s,
                    pf_k16, pf_v16, pf_posdev, kv_dim, pf_f16_cap_, cfg_.n_rot, cfg_.rope_freq_base, cfg_.rms_eps,
                    kv_bits_);
            } else {
                qsa_kv_fused_kernel<<<dim3(nkv, T), 256, 0, stream_>>>(
                    pf_kb, pf_vb, static_cast<const float*>(d.attn_k_norm.p), kcache_[il], vcache_[il], pf_k16, pf_v16,
                    pf_posdev, kv_dim, cfg_.n_rot, cfg_.rope_freq_base, cfg_.rms_eps);
            }
        } else {
            split_qgate_batched_kernel<<<dim3((q_dim + 255) / 256, T), 256, 0, stream_>>>(pf_qfullb, pf_qb, pf_gateAb, nh, hd);
            head_rmsnorm_batched_kernel<<<dim3(nh, T), 256, 0, stream_>>>(pf_qb, static_cast<const float*>(d.attn_q_norm.p), hd,
                                                                          cfg_.rms_eps, q_dim);
            head_rmsnorm_batched_kernel<<<dim3(nkv, T), 256, 0, stream_>>>(pf_kb, static_cast<const float*>(d.attn_k_norm.p), hd,
                                                                           cfg_.rms_eps, kv_dim);
            rope_batched_kernel<<<dim3(nh, T), cfg_.n_rot / 2, 0, stream_>>>(pf_qb, hd, cfg_.n_rot, pf_posdev, cfg_.rope_freq_base);
            rope_batched_kernel<<<dim3(nkv, T), cfg_.n_rot / 2, 0, stream_>>>(pf_kb, hd, cfg_.n_rot, pf_posdev, cfg_.rope_freq_base);
            if (kv_q4_) {
                store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, T), 256, 0, stream_>>>(pf_kb, kdst_q, kdst_s, pf_posdev, T, kv_dim, kv_bits_);
                store_kvq4_kernel<<<dim3(((kv_dim >> 5) + 7) / 8, T), 256, 0, stream_>>>(pf_vb, vdst_q, vdst_s, pf_posdev, T, kv_dim, kv_bits_);
            } else {
                store_pos_batched_kernel<<<dim3((kv_dim + 255) / 256, T), 256, 0, stream_>>>(kcache_[il], pf_kb, pf_posdev, T, kv_dim);
                store_pos_batched_kernel<<<dim3((kv_dim + 255) / 256, T), 256, 0, stream_>>>(vcache_[il], pf_vb, pf_posdev, T, kv_dim);
            }
            if (pos0 + T <= pf_f16_cap_) {
                pf::store_pos_f16(pf_k16, pf_kb, pf_posdev, T, kv_dim, stream_);
                pf::store_pos_f16(pf_v16, pf_vb, pf_posdev, T, kv_dim, stream_);
            }
        }
        pf_mark("qsa_qkv");
        if (stg && stg_pending_ && stg_pending_il_ == il) {
            ZCUDA_CHECK(cudaStreamWaitEvent(stream_, ev_stg_ready_, 0));
            stg_pending_ = false;
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        {
            if (nd > 0) {
                const int rc = pf::qsa_attn_dense_fused(pf_qb, pf_gateAb, pf_k16, pf_v16, pf_attnb, pos0, nd,
                                                       nh, nkv, hd, kv_dim, q_dim, scale, stream_);
                if (rc != 0) throw std::runtime_error("pf::qsa_attn_dense_fused failed rc=" + std::to_string(rc));
            }
            if (nd < T) {
                const int ustride_ = 2 * max_cells + 8;
                int nwords = (pos0 + T + 31) / 32;
                if (nwords < 1) nwords = 1;
                int rc = pf::qsa_union_build(pf_cellsb, pf_ncellsb, nd, T, max_cells, pf_uni, pf_ucnt, ustride_,
                                             nwords, stream_);
                if (rc != 0) throw std::runtime_error("pf::qsa_union_build failed rc=" + std::to_string(rc));
                const uint8_t* sp_kq = stg ? skq_ : (kv_q4_ ? kq_[il] : nullptr);
                const __half* sp_ks = stg ? sks_ : (kv_q4_ ? ks_[il] : nullptr);
                const uint8_t* sp_vq = stg ? svq_ : (kv_q4_ ? vq_[il] : nullptr);
                const __half* sp_vs = stg ? svs_ : (kv_q4_ ? vs_[il] : nullptr);
                rc = pf::qsa_attn_sparse2(pf_qb, pf_gateAb, pf_k16, pf_v16, pf_uni, pf_ucnt, pf_attnb,
                                          nd, T, nh, nkv, hd, kv_dim, q_dim, ustride_, scale, stream_,
                                          sp_kq, sp_ks, sp_vq, sp_vs, kv_bits_);
                if (rc != 0) throw std::runtime_error("pf::qsa_attn_sparse2 failed rc=" + std::to_string(rc));
            }
        }
        pf_mark("qsa_attn");
        if (stg && next_qsa_il >= 0) {
            // prefetch следующего QSA-слоя: стартует после текущего attention, перекрывается с D2H и промежуточными слоями
            ZCUDA_CHECK(cudaEventRecord(ev_stg_attn_done_, stream_));
            issue_stage_prefix(next_qsa_il, pos0, true);
        }
        if (stg) {
            // staging -> pinned host (DMA, не kernel-запись в PCIe)
            const size_t kb = static_cast<size_t>(T) * kv_rowb;
            const size_t sb = static_cast<size_t>(T) * kv_nsc * 2;
            ZCUDA_CHECK(cudaMemcpyAsync(cpukq_[il] + static_cast<size_t>(pos0) * kv_rowb,
                                        skq_ + static_cast<size_t>(pos0) * kv_rowb, kb, cudaMemcpyDeviceToHost, stream_));
            ZCUDA_CHECK(cudaMemcpyAsync(cpuk_s_[il] + static_cast<size_t>(pos0) * kv_nsc,
                                        sks_ + static_cast<size_t>(pos0) * kv_nsc, sb, cudaMemcpyDeviceToHost, stream_));
            ZCUDA_CHECK(cudaMemcpyAsync(cpuvq_[il] + static_cast<size_t>(pos0) * kv_rowb,
                                        svq_ + static_cast<size_t>(pos0) * kv_rowb, kb, cudaMemcpyDeviceToHost, stream_));
            ZCUDA_CHECK(cudaMemcpyAsync(cpuv_s_[il] + static_cast<size_t>(pos0) * kv_nsc,
                                        svs_ + static_cast<size_t>(pos0) * kv_nsc, sb, cudaMemcpyDeviceToHost, stream_));
        }
        pf_prep_x(pf_attnb, q_dim, T, q_dim);
        pf_gemm16(d.attn_output, pf_curb, ne, T);
        pf_mark("qsa_out");
    }

    void pf_moe(int il, int T) {
        const DevLayer& d = L[il];
        const int ne = cfg_.n_embd, n_exp = cfg_.n_expert, k = cfg_.n_expert_used;
        const int n_ff = cfg_.n_ff_exp, n_shexp = cfg_.n_ff_shexp;
        pf_prep_x(pf_mixed, ne, T, ne);
        pf_gemm16(d.gate_inp, pf_router, n_exp, T);
        const float wmul = (cfg_.expert_weights_scale != 0.0f && cfg_.expert_weights_scale != 1.0f) ? cfg_.expert_weights_scale : 1.0f;
        router_topk_batched_fast_kernel<<<T, 256, 0, stream_>>>(pf_router, n_exp, k, wmul, pf_moe_ids, pf_moe_w);
        pf_mark("moe_rt");
        auto i8_type = [](uint32_t t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22; };
        static const bool use_i8 = std::getenv("ZEUS_PF_MOE_INT8") != nullptr;
        int rc = 0;
        static const bool chk8 = std::getenv("ZEUS_PF_CHK8") != nullptr;
        if (use_i8 && i8_type(d.gate_exps.type) && i8_type(d.up_exps.type) && i8_type(d.down_exps.type)) {
            rc = pf::moe_i8(pf_md(d.gate_exps), pf_md(d.up_exps), pf_md(d.down_exps), pf_x16, ne, pf_moe_ids, pf_moe_w,
                            pf_moe_hid1, pf_moe_hid2, pf_moe_h1_16, pf_moe_de, pf_ffnb,
                            pf_x8, pf_xs, pf_h1_8, pf_h1_s, T, k, ne, n_ff, n_exp, pf_gb, stream_);
            if (chk8 && il < 8) {
                cudaStreamSynchronize(stream_);
                const size_t nn = static_cast<size_t>(T) * ne;
                std::vector<float> a(nn), b(nn);
                cudaMemcpy(a.data(), pf_ffnb, nn * sizeof(float), cudaMemcpyDeviceToHost);
                // swap ids/w identical; rerun fp16 into pf_ffnb
                pf::moe(pf_md(d.gate_exps), pf_md(d.up_exps), pf_md(d.down_exps), pf_x16, ne, pf_moe_ids, pf_moe_w,
                        pf_moe_hid1, pf_moe_hid2, pf_moe_h1_16, pf_moe_de, pf_ffnb, T, k, ne, n_ff, n_exp, pf_gb, stream_);
                cudaStreamSynchronize(stream_);
                cudaMemcpy(b.data(), pf_ffnb, nn * sizeof(float), cudaMemcpyDeviceToHost);
                double md = 0, ss = 0, sb_ = 0;
                for (size_t i = 0; i < nn; ++i) { double d = fabs(a[i] - b[i]); if (d > md) md = d; ss += d * d; sb_ += (double)b[i] * b[i]; }
                std::fprintf(stderr, "[chk8] il=%d types=%u/%u/%u maxdiff=%.5g rel=%.3g refmax=%.4g a0=%.5g b0=%.5g\n", il, d.gate_exps.type, d.up_exps.type, d.down_exps.type, md, sqrt(ss / (sb_ + 1e-30)), sqrt(sb_ / nn), a[0], b[0]);
                // restore int8 result is not needed for layer flow check; continue with fp16 result
            }
        } else {
            static const bool half_de = std::getenv("ZEUS_PF_DE_FP32") == nullptr;
            rc = pf::moe(pf_md(d.gate_exps), pf_md(d.up_exps), pf_md(d.down_exps), pf_x16, ne, pf_moe_ids, pf_moe_w,
                         pf_moe_hid1, pf_moe_hid2, pf_moe_h1_16, pf_moe_de, pf_ffnb, T, k, ne, n_ff, n_exp, pf_gb,
                         stream_, half_de ? pf_moe_de16 : nullptr);
        }
        if (rc != 0) throw std::runtime_error("pf::moe failed rc=" + std::to_string(rc));
        pf_mark("moe_exp");
        if (n_shexp == 512 && ne == 2048) {
            // gate+up одним GEMM: W16 = [gate(512 строк); up(512 строк)], выход [T][1024]
            int rc = pf::deq_mat_f16(pf_md(d.gate_shexp), pf_w16, ne, 0, stream_);
            if (rc == 0) rc = pf::deq_mat_f16(pf_md(d.up_shexp), pf_w16 + static_cast<size_t>(n_shexp) * ne, ne, 0, stream_);
            if (rc == 0)
                rc = pf::gemm_f16_ex(pf_w16, pf_x16, ne, pf_shexp_gu, 2 * n_shexp, 2 * n_shexp, ne, T, pf_splitk, stream_);
            if (rc != 0) throw std::runtime_error("pf shexp gu failed rc=" + std::to_string(rc));
            silu_mul_split_kernel<<<(T * n_shexp + 255) / 256, 256, 0, stream_>>>(pf_shexp_gu, pf_moe_hidb, T, n_shexp);
        } else {
            pf_gemm16(d.gate_shexp, pf_moe_gb, n_shexp, T);
            pf_gemm16(d.up_shexp, pf_moe_ub, n_shexp, T);
            silu_mul_kernel<<<(T * n_shexp + 255) / 256, 256, 0, stream_>>>(pf_moe_gb, pf_moe_ub, pf_moe_hidb, T * n_shexp);
        }
        pf_prep_x(pf_moe_hidb, n_shexp, T, n_shexp);
        pf_gemm16(d.down_shexp, pf_moe_sdb, ne, T);
        dot_row_batched_kernel<<<T, 256, 0, stream_>>>(static_cast<const float*>(d.gate_inp_shexp.p), pf_mixed, pf_moe_sgate,
                                                       T, ne);
        moe_add_shexp_batched_kernel<<<(T * ne + 255) / 256, 256, 0, stream_>>>(pf_ffnb, pf_moe_sdb, pf_moe_sgate, T, ne);
        pf_mark("moe_shexp");
    }

    int run_prefill_chunk(const std::vector<int>& toks, int pos0, int pf_Tmax) {
        const int T = static_cast<int>(toks.size());
        const int ne = cfg_.n_embd, hc = cfg_.hc, lr = cfg_.hc_low_rank, hc_dim = hc * ne;
        if (pos0 != static_cast<int>(tokens_.size()))
            throw std::runtime_error("prefill pos0 != tokens_.size()");
        if (pos0 + T > max_ctx) throw std::runtime_error("prefill exceeds max_ctx");
        const auto h0 = std::chrono::steady_clock::now();
        ZCUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<int> all;
        all.reserve(static_cast<size_t>(pos0 + T));
        all.insert(all.end(), tokens_.begin(), tokens_.end());
        all.insert(all.end(), toks.begin(), toks.end());
        const int* allp = all.data();
        const int nall = static_cast<int>(all.size());
        const uint8_t* emb_base = token_embd_ptr_;
        const size_t emb_row_b = token_embd_row_bytes_;
        const GgufType emb_t = token_embd_type_;
        float* px = pf_pin_x;
        float* pple = pf_pin_ple;
        const int pef = ple_emb_floats_;
        const bool has_ple = any_ple_;
        {
            auto prep_range = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const int tok = toks[m];
                    dequant_row(emb_t, emb_base + static_cast<size_t>(tok) * emb_row_b, static_cast<uint64_t>(ne),
                                px + static_cast<size_t>(m) * ne);
                    if (has_ple) {
                        build_ple_emb_ctx(tok, pos0 + m, allp, nall, pple + static_cast<size_t>(m) * pef);
                    }
                }
            };
            // CPU-подготовка эмбеддингов чанка (OpenMP в CUDA-файле не активен — используем std::thread).
            unsigned hw = std::thread::hardware_concurrency();
            int nt = static_cast<int>(hw ? hw : 1);
            if (nt > 12) nt = 12;
            if (T < 64) nt = 1;
            if (nt <= 1) {
                prep_range(0, T);
            } else {
                std::vector<std::thread> th;
                th.reserve(static_cast<size_t>(nt - 1));
                for (int k = 1; k < nt; ++k) {
                    const int m0 = static_cast<int>(static_cast<long long>(T) * k / nt);
                    const int m1 = static_cast<int>(static_cast<long long>(T) * (k + 1) / nt);
                    th.emplace_back(prep_range, m0, m1);
                }
                prep_range(0, static_cast<int>(static_cast<long long>(T) / nt));
                for (auto& x : th) x.join();
            }
        }
        pf_pin_pos[0] = pos0;
        pf_pin_pos[1] = 0;
        pf_pin_pos[2] = 0;
        pf_pin_pos[3] = 0;
        const auto h1 = std::chrono::steady_clock::now();

        ZCUDA_CHECK(cudaMemcpyAsync(pf_x, pf_pin_x, static_cast<size_t>(T) * ne * sizeof(float), cudaMemcpyHostToDevice, stream_));
        if (has_ple)
            ZCUDA_CHECK(cudaMemcpyAsync(pf_ple_emb, pf_pin_ple, static_cast<size_t>(T) * pef * sizeof(float),
                                        cudaMemcpyHostToDevice, stream_));
        ZCUDA_CHECK(cudaMemcpyAsync(pf_posdev, pf_pin_pos, 4 * sizeof(int), cudaMemcpyHostToDevice, stream_));
        fill_hc_batched_kernel<<<(T * ne + 255) / 256, 256, 0, stream_>>>(pf_res, pf_x, T, hc, ne);
        if (pf_bm_auto) pf_gb.tile_bm = (T > 768) ? 64 : 32;
        pf_ev_n_ = 0;
        pf_mark("hc0");
        if (kv_stream_) {
            stg_pending_ = false;
            int first_qsa = -1;
            for (int il = 0; il < cfg_.n_layer; ++il) if (!L[il].recurrent) { first_qsa = il; break; }
            if (first_qsa >= 0 && pos0 > 0) issue_stage_prefix(first_qsa, pos0, false);
        }

        const float* pend_cur = nullptr;
        const float* pend_inj = nullptr;
        for (int il = 0; il < cfg_.n_layer; ++il) {
            const DevLayer& d = L[il];
            if (d.is_ple) {
                if (pend_cur) {
                    hc_combine_batched_kernel<<<(T * ne + 255) / 256, 256, 0, stream_>>>(pf_res, pend_cur, pend_inj, T, hc, ne);
                    pend_cur = nullptr;
                    pend_inj = nullptr;
                }
                pf_ple(il, T);
            }
            pf_hc_mix(d.hc_attn_norm, d.hc_attn_down_inject, d.hc_attn_up, pend_cur, pend_inj, pf_mixed, pf_inj, T);
            if (df2_ && il > 0 && df2_tap_slot_[il - 1] >= 0) {
                const int total = T * ne;
                df2_tap_ring_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(pf_res, df2_tap_ring_, T, hc, ne, pos0,
                                                                               df2_tap_slot_[il - 1], df2_ntaps_, 2048);
            }
            pend_cur = nullptr;
            pend_inj = nullptr;
            if (d.recurrent) pf_gdn(il, T);
            else {
                int nq = -1;
                for (int j = il + 1; j < cfg_.n_layer; ++j) if (!L[j].recurrent) { nq = j; break; }
                pf_attn(il, T, pos0, nq);
            }
            pf_hc_mix(d.hc_ffn_norm, d.hc_ffn_down_inject, d.hc_ffn_up, pf_curb, pf_inj, pf_mixed, pf_inj, T);
            pf_moe(il, T);
            pend_cur = pf_ffnb;
            pend_inj = pf_inj;
        }
        if (pend_cur) {
            hc_combine_batched_kernel<<<(T * ne + 255) / 256, 256, 0, stream_>>>(pf_res, pend_cur, pend_inj, T, hc, ne);
        }
        store_pos_ring_kernel<<<dim3((hc * ne + 255) / 256, T), 256, 0, stream_>>>(d_h_hist, pf_res, pf_posdev, T,
                                                                                  hc * ne, h_hist_cap_);
        const float* last_res = pf_res + static_cast<size_t>(T - 1) * hc_dim;
        rmsnorm_group_kernel<<<hc, 256, 0, stream_>>>(last_res, static_cast<const float*>(out_hc_norm_.p), pf_xn, ne, hc,
                                                      cfg_.rms_eps);
        gemv(out_hc_down_, pf_xn, pf_lo, lr, hc * ne);
        scale_silu_kernel<<<(lr + 255) / 256, 256, 0, stream_>>>(pf_lo, 1.0f / hc, lr);
        gemv(out_hc_up_, pf_lo, pf_gate_hc, hc * ne, lr);
        mean_gate_batched_kernel<<<(ne + 255) / 256, 256, 0, stream_>>>(pf_xn, pf_gate_hc, pf_mixed, 1, hc, ne);
        gemv(output_, pf_mixed, pf_logits, cfg_.vocab, ne);
        argmax_fast(pf_logits, cfg_.vocab, pf_out_idx, 1);
        pf_mark("head");

        int pred = -1;
        ZCUDA_CHECK(cudaMemcpyAsync(&pred, pf_out_idx, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        ZCUDA_CHECK(cudaStreamSynchronize(stream_));
        const auto h2 = std::chrono::steady_clock::now();

        tokens_.insert(tokens_.end(), toks.begin(), toks.end());
        pos_ = pos0 + T;
        batch_M_ = 0;
        M_ = 1;

        if (pf_prof_) {
            std::map<std::string, double> sums;
            double total = 0.0;
            for (size_t i = 0; i + 1 < pf_ev_n_; ++i) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, pf_evs_[i], pf_evs_[i + 1]);
                sums[pf_tags_[i + 1]] += ms;
                total += ms;
            }
            const double hms = std::chrono::duration<double, std::milli>(h1 - h0).count();
            std::fprintf(stderr, "[pf] T=%d pos0=%d host=%.2f ms gpu=%.2f ms (events sum=%.2f ms, %.0f tok/s)\n",
                         T, pos0, hms, std::chrono::duration<double, std::milli>(h2 - h1).count(), total,
                         T / std::max(1e-6, total / 1000.0));
            for (const auto& kv : sums) std::fprintf(stderr, "  %-6s %7.2f ms\n", kv.first.c_str(), kv.second);
        } else if (std::getenv("ZEUS_PF_VERBOSE")) {
            const double hms = std::chrono::duration<double, std::milli>(h1 - h0).count();
            const double gms = std::chrono::duration<double, std::milli>(h2 - h1).count();
            std::fprintf(stderr, "[pf] T=%d pos0=%d host=%.2f ms gpu=%.2f ms\n", T, pos0, hms, gms);
        }
        (void)pf_Tmax;
        return pred;
    }

    int run_prefill(const std::vector<int>& tokens) {
        if (tokens.empty()) return -1;
        int Tmax = 2048;
        if (const char* pt = std::getenv("ZEUS_PREFILL_T")) {
            Tmax = std::atoi(pt);
        } else {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
                // pf_init в fp32 ~760 КБ на строку Tmax + ~64 МБ фикс; держим запас на графы/фрагментацию.
                const size_t margin = static_cast<size_t>(256) * 1024 * 1024;
                auto est = [](int T) { return static_cast<size_t>(T) * 760000ull + 64ull * 1024 * 1024; };
                if (free_b < est(Tmax) + margin) Tmax = 1024;
                if (free_b < est(Tmax) + margin) Tmax = 512;
                if (free_b < est(Tmax) + margin) Tmax = 256;
            }
        }
        if (Tmax < 64) Tmax = 64;
        Tmax = (Tmax / 64) * 64;
        if (Tmax > max_ctx) Tmax = std::max(64, (max_ctx / 64) * 64);
        pf_init(Tmax);
        if (kv_stream_) {
            stream_invalidate_all();
            ZCUDA_CHECK(cudaStreamSynchronize(stream2_));
            stg_pending_ = false;
        }
        batch_M_ = 0;
        int pred = -1;
        const size_t N = tokens.size();
        const size_t nchunks = (N + static_cast<size_t>(pf_Tmax) - 1) / static_cast<size_t>(pf_Tmax);
        size_t i = 0;
        for (size_t c = 0; c < nchunks; ++c) {
            const size_t rem = N - i;
            const size_t left = nchunks - c;
            const size_t n = (rem + left - 1) / left;  // равномерные чанки (без крошечного хвоста)
            std::vector<int> chunk(tokens.begin() + static_cast<long>(i),
                                   tokens.begin() + static_cast<long>(i + n));
            pred = run_prefill_chunk(chunk, pos_, pf_Tmax);
            i += n;
        }
        if (df2_ && !df2_ctx_started_) {
            const int L = pos_;
            const int nwin = std::min(L, 2047);
            if (nwin > 0) {
                std::string derr;
                if (!df2_->context_from_ring(df2_tap_ring_, 2048, L - nwin, nwin, stream_, &derr))
                    throw std::runtime_error("dflash2 prompt context: " + derr);
            }
            df2_ctx_started_ = true;
        }
        return pred;
    }

    void df2_draft(int anchor, int pos, int n_drafts, std::vector<int>& out) {
        if (!df2_) throw std::runtime_error("dflash2 not active");
        const int ne = cfg_.n_embd;
        std::vector<float> emb(static_cast<size_t>(8) * ne);
        dequant_row(token_embd_type_, token_embd_ptr_ + static_cast<size_t>(anchor) * token_embd_row_bytes_,
                    static_cast<uint64_t>(ne), emb.data());
        for (int m = 1; m < 8; ++m)
            std::memcpy(emb.data() + static_cast<size_t>(m) * ne, df2_mask_emb_.data(),
                        static_cast<size_t>(ne) * sizeof(float));
        ZCUDA_CHECK(cudaMemcpyAsync(df2_->embed_dev(), emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice,
                                    stream_));
        std::string derr;
        const void* hq4 = (draft_head_q4_ && std::getenv("ZEUS_DF2_HEAD_Q4") != nullptr) ? draft_head_q4_ : nullptr;
        if (!df2_->draft_block(df2_->embed_dev(), anchor, pos, output_.type, output_.p, cfg_.vocab, n_drafts, stream_,
                               &derr, hq4))
            throw std::runtime_error("dflash2 draft: " + derr);
        out.resize(static_cast<size_t>(n_drafts));
        ZCUDA_CHECK(cudaMemcpyAsync(out.data(), df2_->out_draft_dev(), static_cast<size_t>(n_drafts) * sizeof(int),
                                    cudaMemcpyDeviceToHost, stream_));
        ZCUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void df2_add_verified(int keep) {
        if (!df2_ || keep <= 0) return;
        std::string derr;
        if (!df2_->context_add(df2_tap_landing_, keep, df2_last_pos_, stream_, &derr))
            throw std::runtime_error("dflash2 context_add: " + derr);
    }

    int run_token(int token) {
        const int pos = pos_;
        prepare_host_inputs(token, pos);
        if (!graph_ready_) {
            cudaGraph_t graph;
            ZCUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            enqueue_token();
            ZCUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            ZCUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            graph_ready_ = true;
        }
        ZCUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_));
        int best = 0;
        ZCUDA_CHECK(cudaMemcpyAsync(&best, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        ZCUDA_CHECK(cudaStreamSynchronize(stream_));
        tokens_.push_back(token);
        pos_ = pos + 1;
        return best;
    }
};

Qwen4Runner::Qwen4Runner(const std::string& gguf_path, int max_ctx) : impl_(std::make_unique<Impl>(gguf_path, max_ctx)) {}
Qwen4Runner::~Qwen4Runner() = default;

void Qwen4Runner::reset() {
    Impl& m = *impl_;
    m.pos_ = 0;
    m.tokens_.clear();
    const int ne = m.cfg_.n_embd, hc = m.cfg_.hc;
    for (auto& p : m.kcache_) if (p) ZCUDA_CHECK(cudaMemsetAsync(p, 0, static_cast<size_t>(m.max_ctx) * m.cfg_.n_head_kv * m.cfg_.key_length * sizeof(float), m.stream_));
    for (auto& p : m.vcache_) if (p) ZCUDA_CHECK(cudaMemsetAsync(p, 0, static_cast<size_t>(m.max_ctx) * m.cfg_.n_head_kv * m.cfg_.key_length * sizeof(float), m.stream_));
    for (auto& p : m.idx_raw_) if (p) ZCUDA_CHECK(cudaMemsetAsync(p, 0, static_cast<size_t>(m.idx_raw_cap_) * m.cfg_.indexer_head_size * sizeof(float), m.stream_));
    for (auto& p : m.idx_pool_) if (p) ZCUDA_CHECK(cudaMemsetAsync(p, 0, static_cast<size_t>(m.max_ctx / 4 + 4) * m.cfg_.indexer_head_size * sizeof(float), m.stream_));
    for (auto& p : m.conv_state_) if (p) ZCUDA_CHECK(cudaMemsetAsync(p, 0, static_cast<size_t>(m.cfg_.ssm_d_conv - 1) * (2 * m.cfg_.ssm_d_state * m.cfg_.ssm_n_group + m.cfg_.ssm_d_inner) * sizeof(float), m.stream_));
    for (auto& p : m.ssm_state_) if (p) ZCUDA_CHECK(cudaMemsetAsync(p, 0, static_cast<size_t>(m.cfg_.ssm_dt_rank) * m.cfg_.ssm_d_state * (m.cfg_.ssm_d_inner / m.cfg_.ssm_dt_rank) * sizeof(float), m.stream_));
    for (auto& p : m.ple_state_) if (p) ZCUDA_CHECK(cudaMemsetAsync(p, 0, static_cast<size_t>((m.cfg_.ple_conv_kernel - 1) * m.cfg_.ple_ngram_size) * hc * ne * sizeof(float), m.stream_));
    if (m.kv_stream_) m.stream_invalidate_all();
    if (m.df2_) { m.df2_->reset_state(); m.df2_ctx_started_ = false; m.df2_last_pos_ = 0; }
    ZCUDA_CHECK(cudaStreamSynchronize(m.stream_));
}

int Qwen4Runner::step(int token) { return impl_->run_token(token); }

int Qwen4Runner::draft_step(int token, int pos, int h_mode) { return impl_->run_draft(token, pos, h_mode); }

int Qwen4Runner::prefill(const std::vector<int>& tokens) { return impl_->run_prefill(tokens); }

std::vector<int> Qwen4Runner::step_batch(const std::vector<int>& tokens) { return impl_->run_batch(tokens, impl_->pos_); }
void Qwen4Runner::rollback_to(int keep) { impl_->rollback(keep); }
bool Qwen4Runner::dflash2_active() const { return impl_->df2_ != nullptr; }
void Qwen4Runner::dflash2_draft(int anchor, int pos, int n_drafts, std::vector<int>& out) {
    impl_->df2_draft(anchor, pos, n_drafts, out);
}
void Qwen4Runner::dflash2_add_verified(int keep) { impl_->df2_add_verified(keep); }

std::vector<float> Qwen4Runner::step_logits(int token) {
    impl_->run_token(token);
    ZCUDA_CHECK(cudaMemcpy(impl_->host_logits_.data(), impl_->d_logits, static_cast<size_t>(impl_->cfg_.vocab) * sizeof(float), cudaMemcpyDeviceToHost));
    return impl_->host_logits_;
}
double Qwen4Runner::upload_ms() const { return impl_->upload_ms_; }
size_t Qwen4Runner::vram_bytes() const { return impl_->vram_bytes_; }
const Model& Qwen4Runner::model() const { return impl_->model_; }

}  // namespace zeus::cuda
