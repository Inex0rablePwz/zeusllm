// ZeusLLM — DFlash-драфтер Glimmer: 5 слоёв (split-half RoPE, SWA W=2048, dynamic conv 2-tap),
// селектор кандидатов (bigram codebook rank 256, top-16).
#include "zeus/cuda/glimmer_draft.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "zeus/gguf.hpp"
#include "zeus/quant.hpp"
#include "glimmer_mma.cuh"

namespace zeus::cuda {
namespace {

#define ZDR_CHECK(x)                                                                                   \
    do {                                                                                               \
        cudaError_t _e = (x);                                                                          \
        if (_e != cudaSuccess)                                                                         \
            throw std::runtime_error(std::string("draft CUDA error: ") + cudaGetErrorString(_e) +      \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));               \
    } while (0)

constexpr int DH = 6656, DI = 19968, DV = 202048, DL = 5;
constexpr int DW = 2048;       // sliding window / ring
constexpr int DQ = 4096;       // q dim (32 heads)
constexpr int DK = 1024;       // kv dim (8 heads)
constexpr int DM = 16;         // block size
constexpr int DHD = 128;
constexpr int DNH = 32, DNKV = 8;
constexpr float DEPS = 1e-5f;
constexpr int DTAP[5] = {1, 13, 25, 37, 49};
constexpr int PAD_TOKEN = 201818;

__device__ __forceinline__ float d_bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
__device__ __forceinline__ float d_bf16r(float f) {
    return __bfloat162float(__float2bfloat16_rn(f));
}
__device__ __forceinline__ uint16_t d_f32_to_bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) != 0x7F800000u) u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return static_cast<uint16_t>(u >> 16);
}

static float bf16r_host(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) != 0x7F800000u) u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) != 0x7F800000u) u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return static_cast<uint16_t>(u >> 16);
}

// ---------- ядра ----------
__global__ void k_round_bf16(float* p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = d_bf16r(p[i]);
}

__global__ void k_tap_ring(const float* __restrict__ res, int rows, int pos, float* __restrict__ ring,
                           int tap, int W, int H) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * H) return;
    const int row = i / H, c = i % H;
    const int slot = (pos + row) % W;
    ring[(static_cast<size_t>(tap) * W + slot) * H + c] = res[i];
}

__global__ void k_tap16(const float* __restrict__ res, int rows, float* __restrict__ tap16, int tap) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * DH) return;
    tap16[static_cast<size_t>(tap) * DM * DH + i] = res[i];
}

__global__ void k_gather5_ring(const float* __restrict__ ring, int W, int start, int rows,
                               float* __restrict__ x5) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * 5 * DH) return;
    const int t = (i / DH) % 5;
    const int row = i / (5 * DH);
    const int c = i % DH;
    const int slot = (start + row) % W;
    x5[i] = ring[(static_cast<size_t>(t) * W + slot) * DH + c];
}

__global__ void k_gather5_tap16(const float* __restrict__ tap16, int valid, float* __restrict__ x5) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= DM * 5 * DH) return;
    const int t = (i / DH) % 5;
    const int row = i / (5 * DH);
    const int c = i % DH;
    x5[i] = (row < valid) ? tap16[(static_cast<size_t>(t) * DM + row) * DH + c] : 0.f;
}

__global__ void k_embed16_rows(const uint16_t* __restrict__ emb16, float* __restrict__ x) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= DM * DH) return;
    x[i] = d_bf16_to_f32(emb16[i]);
}

__global__ void k_rms_rows(const float* __restrict__ x, const float* __restrict__ gain,
                           float* __restrict__ y, int rows, int n) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n;
    float* yr = y + static_cast<size_t>(row) * n;
    float ss = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    __shared__ float sh[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sh[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh[tid] : 0.f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (tid == 0) sh[0] = rsqrtf(v / static_cast<float>(n) + DEPS);
    }
    __syncthreads();
    const float sc = sh[0];
    for (int i = tid; i < n; i += blockDim.x) yr[i] = d_bf16r(xr[i] * sc * gain[i]);
}

__global__ void k_conv(const float* __restrict__ x, const float* __restrict__ delta,
                       const float* __restrict__ base, float* __restrict__ y, int rows, int side) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * DH) return;
    const int b = i / DH, c = i % DH;
    const int g = c >> 4;
    const float* dr = delta + static_cast<size_t>(b) * 1664 + side * 832;
    const float* bs = base + side * 2 * DH + c;
    const float k0 = bs[0] + dr[g];
    const float v0 = x[i];
    const float k1 = bs[DH] + dr[416 + g];
    const float v1 = (b > 0) ? x[i - DH] : 0.f;
    const float acc = __fadd_rn(__fmul_rn(k0, v0), __fmul_rn(k1, v1));
    y[i] = d_bf16r(acc);
}

__global__ void k_resid(float* __restrict__ x, const float* __restrict__ y, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = d_bf16r(x[i] + y[i]);
}

__global__ void k_swiglu(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float a = gate[i];
    gate[i] = d_bf16r((a / (1.f + expf(-a))) * up[i]);
}

__device__ __forceinline__ float d_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Split-half HF RMSNorm+RoPE на месте: x[M][heads*128], пара (t, t+64), theta=pos*500000^{-t/64}.
__global__ void k_rope_noise(float* __restrict__ x, const float* __restrict__ gain, int pos_base,
                             int rows, int heads) {
    const int h = blockIdx.x, row = blockIdx.y;
    if (row >= rows) return;
    const int t = threadIdx.x;  // 0..63
    const int pos = pos_base + row;
    float* p = x + (static_cast<size_t>(row) * heads + h) * 128;
    float a = p[t], b = p[t + 64];
    float z = a * a + b * b;
    __shared__ float sw[2];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if ((t & 31) == 0) sw[t >> 5] = z;
    __syncthreads();
    const float inv = rsqrtf((sw[0] + sw[1]) / 128.f + DEPS);
    a = d_bf16r(a * inv * gain[t]);
    b = d_bf16r(b * inv * gain[t + 64]);
    float sn, cs;
    sincosf(pos * powf(500000.f, -static_cast<float>(t) / 64.f), &sn, &cs);
    p[t] = d_bf16r(a * cs - b * sn);
    p[t + 64] = d_bf16r(b * cs + a * sn);
}

// Контекстный K/V: K проходит RMSNorm+RoPE и пишется в кэш на слот pos%W; V пишется как есть.
__global__ void k_rope_context_kv(const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ gain, int pos_base, int rows,
                                  float* __restrict__ kc, float* __restrict__ vc) {
    const int h = blockIdx.x, row = blockIdx.y;
    if (row >= rows) return;
    const int t = threadIdx.x;
    const int slot = (pos_base + row) % DW;
    const int pos = pos_base + row;
    const float* kp = k + static_cast<size_t>(row) * DK + h * 128;
    const float* vp = v + static_cast<size_t>(row) * DK + h * 128;
    float a = kp[t], b = kp[t + 64];
    float z = a * a + b * b;
    __shared__ float sw[2];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if ((t & 31) == 0) sw[t >> 5] = z;
    __syncthreads();
    const float inv = rsqrtf((sw[0] + sw[1]) / 128.f + DEPS);
    a = d_bf16r(a * inv * gain[t]);
    b = d_bf16r(b * inv * gain[t + 64]);
    float sn, cs;
    sincosf(pos * powf(500000.f, -static_cast<float>(t) / 64.f), &sn, &cs);
    float* kd = kc + (static_cast<size_t>(slot) * DNKV + h) * 128;
    float* vd = vc + (static_cast<size_t>(slot) * DNKV + h) * 128;
    kd[t] = d_bf16r(a * cs - b * sn);
    kd[t + 64] = d_bf16r(b * cs + a * sn);
    vd[t] = d_bf16r(vp[t]);
    vd[t + 64] = d_bf16r(vp[t + 64]);
}

// SWA драфтера: контекст (окно W) + 16 приватных строк (двунаправленно), GQA 32/8, 8 варпов на блок.
__global__ void __launch_bounds__(256) k_swa(const float* __restrict__ kc,
                                             const float* __restrict__ vc,
                                             const float* __restrict__ q,
                                             const float* __restrict__ kn,
                                             const float* __restrict__ vn,
                                             float* __restrict__ out, int pos) {
    const int h = blockIdx.x, r = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int lo = max(0, pos + r - DW + 1);
    const int qoff = (r * DNH + h) * 128 + lane;
    float a[4], y[4] = {0.f, 0.f, 0.f, 0.f};
    float mx = -INFINITY, den = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = q[qoff + 32 * j];
    for (int p = lo + w; p < pos + DM; p += 8) {
        const int base = ((p < pos ? (p % DW) * DNKV + (h >> 2) : (p - pos) * DNKV + (h >> 2))) * 128;
        const float* kp = (p < pos ? kc : kn) + base + lane;
        const float* vp = (p < pos ? vc : vn) + base + lane;
        float z = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) z = fmaf(a[j], kp[32 * j], z);
        z = d_warp_sum(z) * 0.08838834764831845f;
        const float nm = fmaxf(mx, z);
        const float old = expf(mx - nm), add = expf(z - nm);
        den = den * old + add;
        mx = nm;
#pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = fmaf(y[j], old, add * vp[32 * j]);
    }
    __shared__ float acc[8][128], sm[8], sd[8];
    if (lane == 0) { sm[w] = mx; sd[w] = den; }
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[w][lane + 32 * j] = y[j];
    __syncthreads();
    if (t < 128) {
        float mm = sm[0];
#pragma unroll
        for (int j = 1; j < 8; ++j) mm = fmaxf(mm, sm[j]);
        float val = 0.f, dd = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float sc = expf(sm[j] - mm);
            val += sc * acc[j][t];
            dd += sc * sd[j];
        }
        out[(r * DNH + h) * 128 + t] = d_bf16r(val / dd);
    }
}

__global__ void k_sel_proj(const float* __restrict__ x, const uint16_t* __restrict__ w,
                           float* __restrict__ gate, int rows) {
    const int gid = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gid >= rows * 256) return;
    const int row = gid / 256, col = gid % 256;
    const float* xr = x + static_cast<size_t>(row) * DH;
    const uint16_t* wr = w + static_cast<size_t>(col) * DH;
    float v = 0.f;
    for (int k = lane; k < DH; k += 32) v = fmaf(xr[k], d_bf16_to_f32(wr[k]), v);
    v = d_warp_sum(v);
    if (lane == 0) gate[row * 256 + col] = d_bf16r(v);
}

struct Candidate {
    float score;
    int id;
};

__global__ void k_topk16(const float* __restrict__ logits, Candidate* __restrict__ cand, int V) {
    const int row = blockIdx.x;  // 0..14 -> строка логатов row+1
    const int tid = threadIdx.x;
    const float* lp = logits + static_cast<size_t>(row + 1) * V;
    __shared__ float sv[8];
    __shared__ int si[8];
    float last_score = INFINITY;
    int last_id = -1;
    for (int k = 0; k < 16; ++k) {
        float best = -INFINITY;
        int bid = V;
        for (int i = tid; i < V; i += 256) {
            float v = d_bf16r(lp[i]);
            bool after = (k == 0) || (v < last_score) || (v == last_score && i > last_id);
            if (after && (v > best || (v == best && i < bid))) { best = v; bid = i; }
        }
        const int lane = tid & 31, wid = tid >> 5;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, o);
            const int oi = __shfl_down_sync(0xffffffffu, bid, o);
            if (ov > best || (ov == best && oi < bid)) { best = ov; bid = oi; }
        }
        if (lane == 0) { sv[wid] = best; si[wid] = bid; }
        __syncthreads();
        if (tid == 0) {
            float b = sv[0];
            int bi = si[0];
            for (int j = 1; j < 8; ++j)
                if (sv[j] > b || (sv[j] == b && si[j] < bi)) { b = sv[j]; bi = si[j]; }
            sv[0] = b; si[0] = bi;
            cand[row * 16 + k].score = b;
            cand[row * 16 + k].id = bi;
        }
        __syncthreads();
        last_score = sv[0];
        last_id = si[0];
    }
}

__global__ void k_pairs(const uint16_t* __restrict__ pred_w, const uint16_t* __restrict__ succ_w,
                        const Candidate* __restrict__ cand, const float* __restrict__ gate,
                        float* __restrict__ scores, int anchor) {
    const int row = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + warp;
    if (j >= 256) return;
    const int pred_id = row ? cand[(row - 1) * 16 + (j >> 4)].id : anchor;
    const Candidate succ = cand[row * 16 + (j & 15)];
    const uint16_t* pr = pred_w + static_cast<size_t>(pred_id) * 256;
    const uint16_t* sr = succ_w + static_cast<size_t>(succ.id) * 256;
    const float* gr = gate + static_cast<size_t>(row) * 256;
    float v = 0.f;
    for (int k = lane; k < 256; k += 32) {
        const float a = d_bf16r(d_bf16_to_f32(pr[k]) * gr[k]);
        v = fmaf(a, d_bf16_to_f32(sr[k]), v);
    }
    v = d_warp_sum(v);
    if (lane == 0) scores[row * 256 + j] = succ.score + d_bf16r(v);
}

__global__ void k_choose(const Candidate* __restrict__ cand, const float* __restrict__ scores,
                         int anchor, int* __restrict__ ids) {
    if (threadIdx.x != 0) return;
    ids[0] = anchor;
    int last = 0;
    for (int r = 0; r < 15; ++r) {
        int best = 0;
        const float* a = scores + r * 256 + 16 * last;
        const Candidate* c = cand + r * 16;
        for (int i = 1; i < 16; ++i)
            if (a[i] > a[best] || (a[i] == a[best] && c[i].id < c[best].id)) best = i;
        ids[r + 1] = c[best].id;
        last = best;
    }
}

int pad_rows_draft(int M) { return M <= 16 ? 16 : ((M + 63) / 64) * 64; }

}  // namespace

struct GlimmerDraft::Impl {
    struct W {
        void* p = nullptr;
        uint32_t type = 0;
        int rows = 0, cols = 0;
        size_t row_bytes = 0;
    };
    struct Layer {
        W q, k, v, o, gate, up, down, attn_conv_proj, ffn_conv_proj;
        float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        float *attn_base = nullptr, *ffn_base = nullptr;
    };
    GgufFile df_;
    std::unordered_map<std::string, const TensorInfo*> dm_;
    std::vector<void*> allocs_;
    size_t vram_ = 0;
    double upload_ms_ = 0;
    Layer L_[DL];
    W fc_, out_head_;
    float *hidden_norm_ = nullptr, *output_norm_ = nullptr;
    uint16_t *sel_hidden_ = nullptr, *sel_pred_ = nullptr, *sel_succ_ = nullptr;
    const uint16_t* embed_host_ = nullptr;
    size_t embed_row_bytes_ = 0;
    uint16_t* embed16_host_ = nullptr;
    uint16_t* embed16_dev_ = nullptr;

    // кэши и тапы
    float *kc_ = nullptr, *vc_ = nullptr;  // [5][W][DK]
    float *ring_ = nullptr;                // [5][W][DH]
    float *tap16_ = nullptr;               // [5][16][DH]
    // scratch
    float *x_ = nullptr, *norm_ = nullptr, *prepared_ = nullptr, *branch_ = nullptr;
    float *delta_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *attn_ = nullptr;
    float *gate_ = nullptr, *up_ = nullptr, *normout_ = nullptr, *logits_ = nullptr;
    float *cache_x5_ = nullptr, *cache_yfc_ = nullptr, *cache_ctx_ = nullptr;
    float *cache_kv_ = nullptr, *cache_vv_ = nullptr;  // [256][DK] each? k and v separate
    float *cache_vv2_ = nullptr;
    Candidate* cand_ = nullptr;
    float* scores_ = nullptr;
    float* gate_sel_ = nullptr;
    int* ids_dev_ = nullptr;
    int8_t* xq_ = nullptr;
    float* sx_ = nullptr;
    float* gpartial_ = nullptr;
    cudaStream_t stream_ = nullptr;

    template <typename T>
    T* alloc(size_t n) {
        T* p = nullptr;
        ZDR_CHECK(cudaMalloc(&p, n * sizeof(T)));
        allocs_.push_back(p);
        vram_ += n * sizeof(T);
        return p;
    }
    const TensorInfo& tensor(const std::string& name) const {
        auto it = dm_.find(name);
        if (it == dm_.end()) throw std::runtime_error("draft: missing tensor " + name);
        return *it->second;
    }
    W upload_mat(const std::string& name) {
        const TensorInfo& t = tensor(name);
        const TypeTraits tr = gguf_type_traits_raw(t.type_raw);
        const uint8_t* src = df_.tensor_data(t);
        const size_t raw_sb = tr.bytes;
        int pbytes_raw = static_cast<int>(raw_sb);
        if (t.type_raw == 21) pbytes_raw = 112;
        else if (t.type_raw == 14) pbytes_raw = 224;
        W w;
        w.type = GL_Q5G32;
        w.cols = static_cast<int>(t.cols());
        w.rows = static_cast<int>(t.rows());
        const size_t nb = static_cast<size_t>(t.n_bytes) / raw_sb;
        void* raw_dev = nullptr;
        if (static_cast<size_t>(pbytes_raw) != raw_sb) {
            std::vector<uint8_t> tmp(nb * static_cast<size_t>(pbytes_raw), 0);
            for (size_t i = 0; i < nb; ++i)
                std::memcpy(tmp.data() + i * pbytes_raw, src + i * raw_sb, raw_sb);
            ZDR_CHECK(cudaMalloc(&raw_dev, tmp.size()));
            ZDR_CHECK(cudaMemcpy(raw_dev, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
        } else {
            ZDR_CHECK(cudaMalloc(&raw_dev, t.n_bytes));
            ZDR_CHECK(cudaMemcpy(raw_dev, src, t.n_bytes, cudaMemcpyHostToDevice));
        }
        const size_t raw_row_bytes = nb * static_cast<size_t>(pbytes_raw) / static_cast<size_t>(w.rows);
        const int NB = w.cols / 256;
        const int tiles = (w.rows + 63) / 64;
        const size_t out_bytes = static_cast<size_t>(tiles) * 8 * NB * 1376;
        ZDR_CHECK(cudaMalloc(&w.p, out_bytes));
        glimmer_convert_q5g32(raw_dev, t.type_raw, w.rows, w.cols, raw_row_bytes, w.p, stream_);
        ZDR_CHECK(cudaStreamSynchronize(stream_));
        ZDR_CHECK(cudaFree(raw_dev));
        vram_ += out_bytes;
        w.row_bytes = static_cast<size_t>(NB) * 1376;
        allocs_.push_back(w.p);
        return w;
    }

    float* upload_f32_bf16(const std::string& name) {
        const TensorInfo& t = tensor(name);
        if (t.type_raw != 0) throw std::runtime_error("draft: expected F32 tensor " + name);
        const size_t n = static_cast<size_t>(t.n_elements);
        const float* src = reinterpret_cast<const float*>(df_.tensor_data(t));
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16r_host(src[i]);
        float* p = alloc<float>(n);
        ZDR_CHECK(cudaMemcpy(p, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    }
    uint16_t* dequant_to_bf16(const std::string& name, int type_expect) {
        const TensorInfo& t = tensor(name);
        if (static_cast<int>(t.type_raw) != type_expect)
            throw std::runtime_error("draft: unexpected quant type for " + name);
        const size_t n = static_cast<size_t>(t.n_elements);
        std::vector<float> tmp(n);
        const uint64_t got = dequant_row(static_cast<GgufType>(t.type_raw), df_.tensor_data(t), n, tmp.data());
        if (got != n) throw std::runtime_error("draft: dequant failed for " + name);
        std::vector<uint16_t> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = f32_to_bf16_host(tmp[i]);
        uint16_t* p = alloc<uint16_t>(n);
        ZDR_CHECK(cudaMemcpy(p, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        return p;
    }

    void linear(const W& w, int M, const float* x, float* y) {
        const int tp = pad_rows_draft(M);
        glimmer_quantize_x(x, M, tp, w.cols, xq_, sx_, stream_);
        glimmer_gemm_int8(w.p, w.type, w.rows, w.cols, static_cast<int>(w.row_bytes), xq_, sx_, y, M, tp,
                          stream_, gpartial_);
        const int n = M * w.rows;
        if (n > 0) k_round_bf16<<<(n + 255) / 256, 256, 0, stream_>>>(y, n);
    }

    void run_propose(int pos, int anchor, std::vector<int>& ids_out) {
        int hids[DM];
        hids[0] = anchor;
        for (int i = 1; i < DM; ++i) hids[i] = PAD_TOKEN;
        ZDR_CHECK(cudaMemcpyAsync(ids_dev_, hids, sizeof(hids), cudaMemcpyHostToDevice, stream_));
        {
            uint16_t* hrows = embed16_host_;
            const size_t row_elems = embed_row_bytes_ / 2;
            for (int i = 0; i < DM; ++i)
                std::memcpy(hrows + static_cast<size_t>(i) * DH,
                            embed_host_ + static_cast<size_t>(hids[i]) * row_elems, DH * 2);
            ZDR_CHECK(cudaMemcpyAsync(embed16_dev_, embed16_host_, DM * DH * 2,
                                      cudaMemcpyHostToDevice, stream_));
        }
        k_embed16_rows<<<(DM * DH + 255) / 256, 256, 0, stream_>>>(embed16_dev_, x_);
        for (int l = 0; l < DL; ++l) {
            Layer& L = L_[l];
            k_rms_rows<<<DM, 256, 0, stream_>>>(x_, L.attn_norm, norm_, DM, DH);
            linear(L.attn_conv_proj, DM, norm_, delta_);
            k_conv<<<(DM * DH + 255) / 256, 256, 0, stream_>>>(norm_, delta_, L.attn_base, prepared_, DM, 0);
            linear(L.q, DM, prepared_, q_);
            k_rope_noise<<<dim3(DNH, DM), 64, 0, stream_>>>(q_, L.q_norm, pos, DM, DNH);
            linear(L.k, DM, prepared_, k_);
            k_rope_noise<<<dim3(DNKV, DM), 64, 0, stream_>>>(k_, L.k_norm, pos, DM, DNKV);
            linear(L.v, DM, prepared_, v_);
            const size_t coff = static_cast<size_t>(l) * DW * DK;
            k_swa<<<dim3(DNH, DM), 256, 0, stream_>>>(kc_ + coff, vc_ + coff, q_, k_, v_, attn_, pos);
            linear(L.o, DM, attn_, branch_);
            k_conv<<<(DM * DH + 255) / 256, 256, 0, stream_>>>(branch_, delta_, L.attn_base, prepared_, DM, 1);
            k_resid<<<(DM * DH + 255) / 256, 256, 0, stream_>>>(x_, prepared_, DM * DH);
            // FFN
            k_rms_rows<<<DM, 256, 0, stream_>>>(x_, L.ffn_norm, norm_, DM, DH);
            linear(L.ffn_conv_proj, DM, norm_, delta_);
            k_conv<<<(DM * DH + 255) / 256, 256, 0, stream_>>>(norm_, delta_, L.ffn_base, prepared_, DM, 0);
            linear(L.gate, DM, prepared_, gate_);
            linear(L.up, DM, prepared_, up_);
            k_swiglu<<<(DM * DI + 255) / 256, 256, 0, stream_>>>(gate_, up_, DM * DI);
            linear(L.down, DM, gate_, branch_);
            k_conv<<<(DM * DH + 255) / 256, 256, 0, stream_>>>(branch_, delta_, L.ffn_base, prepared_, DM, 1);
            k_resid<<<(DM * DH + 255) / 256, 256, 0, stream_>>>(x_, prepared_, DM * DH);
        }
        k_rms_rows<<<DM, 256, 0, stream_>>>(x_, output_norm_, normout_, DM, DH);
        linear(out_head_, DM, normout_, logits_);
        // кандидаты для строк 1..15
        k_topk16<<<15, 256, 0, stream_>>>(logits_, cand_, DV);
        // selector: проекция скрытых строк 1..15
        const int pairs = 15 * 256;
        k_sel_proj<<<(pairs + 3) / 4, 128, 0, stream_>>>(normout_ + DH, sel_hidden_, gate_sel_, 15);
        k_pairs<<<dim3(32, 15), 256, 0, stream_>>>(sel_pred_, sel_succ_, cand_, gate_sel_, scores_, anchor);
        k_choose<<<1, 1, 0, stream_>>>(cand_, scores_, anchor, ids_dev_);
        ZDR_CHECK(cudaMemcpyAsync(hids, ids_dev_, sizeof(hids), cudaMemcpyDeviceToHost, stream_));
        ZDR_CHECK(cudaStreamSynchronize(stream_));
        ids_out.assign(hids, hids + DM);
    }

    void run_prefix_ring(int prompt_pos) {
        const int total = std::min(prompt_pos, DW);
        const int start = prompt_pos - total;
        for (int c = 0; c < total; c += 256) {
            const int M = std::min(256, total - c);
            const int posc = start + c;
            k_gather5_ring<<<(M * 5 * DH + 255) / 256, 256, 0, stream_>>>(ring_, DW, posc, M, cache_x5_);
            linear(fc_, M, cache_x5_, cache_yfc_);
            k_rms_rows<<<M, 256, 0, stream_>>>(cache_yfc_, hidden_norm_, cache_ctx_, M, DH);
            for (int l = 0; l < DL; ++l) {
                Layer& L = L_[l];
                linear(L.k, M, cache_ctx_, cache_kv_);
                linear(L.v, M, cache_ctx_, cache_vv_);
                const size_t coff = static_cast<size_t>(l) * DW * DK;
                k_rope_context_kv<<<dim3(DNKV, M), 64, 0, stream_>>>(cache_kv_, cache_vv_, L.k_norm, posc, M,
                                                                      kc_ + coff, vc_ + coff);
            }
        }
    }

    void run_append(int base_pos, int rows) {
        k_gather5_tap16<<<(DM * 5 * DH + 255) / 256, 256, 0, stream_>>>(tap16_, rows, cache_x5_);
        linear(fc_, DM, cache_x5_, cache_yfc_);
        k_rms_rows<<<DM, 256, 0, stream_>>>(cache_yfc_, hidden_norm_, cache_ctx_, DM, DH);
        for (int l = 0; l < DL; ++l) {
            Layer& L = L_[l];
            linear(L.k, DM, cache_ctx_, k_);
            linear(L.v, DM, cache_ctx_, v_);
            const size_t coff = static_cast<size_t>(l) * DW * DK;
            k_rope_context_kv<<<dim3(DNKV, rows), 64, 0, stream_>>>(k_, v_, L.k_norm, base_pos, rows, kc_ + coff,
                                                                     vc_ + coff);
        }
    }

    Impl(const std::string& path, const DraftWeightDesc& out_head, const uint16_t* embed_host,
         size_t embed_row_bytes, cudaStream_t stream)
        : df_(path), stream_(stream), embed_host_(embed_host), embed_row_bytes_(embed_row_bytes) {
        const auto t0 = std::chrono::steady_clock::now();
        out_head_.p = out_head.p;
        out_head_.type = out_head.type;
        out_head_.rows = out_head.rows;
        out_head_.cols = out_head.cols;
        out_head_.row_bytes = out_head.row_bytes;
        for (const auto& t : df_.tensors()) dm_[t.name] = &t;
        fc_ = upload_mat("fc.weight");
        hidden_norm_ = upload_f32_bf16("enc.output_norm.weight");
        output_norm_ = upload_f32_bf16("output_norm.weight");
        sel_hidden_ = dequant_to_bf16("selector_hidden.weight", 12);
        sel_pred_ = dequant_to_bf16("selector_predecessor.weight", 12);
        sel_succ_ = dequant_to_bf16("selector_successor.weight", 12);
        for (int l = 0; l < DL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            Layer& L = L_[l];
            L.q = upload_mat(b + "attn_q.weight");
            L.k = upload_mat(b + "attn_k.weight");
            L.v = upload_mat(b + "attn_v.weight");
            L.o = upload_mat(b + "attn_output.weight");
            L.gate = upload_mat(b + "ffn_gate.weight");
            L.up = upload_mat(b + "ffn_up.weight");
            L.down = upload_mat(b + "ffn_down.weight");
            L.attn_conv_proj = upload_mat(b + "attn_conv_proj.weight");
            L.ffn_conv_proj = upload_mat(b + "ffn_conv_proj.weight");
            L.attn_norm = upload_f32_bf16(b + "attn_norm.weight");
            L.ffn_norm = upload_f32_bf16(b + "ffn_norm.weight");
            L.q_norm = upload_f32_bf16(b + "attn_q_norm.weight");
            L.k_norm = upload_f32_bf16(b + "attn_k_norm.weight");
            L.attn_base = upload_f32_bf16(b + "attn_conv_base");
            L.ffn_base = upload_f32_bf16(b + "ffn_conv_base");
        }
        // буферы
        kc_ = alloc<float>(static_cast<size_t>(DL) * DW * DK);
        vc_ = alloc<float>(static_cast<size_t>(DL) * DW * DK);
        ring_ = alloc<float>(static_cast<size_t>(DL) * DW * DH);
        tap16_ = alloc<float>(static_cast<size_t>(DL) * DM * DH);
        x_ = alloc<float>(DM * DH);
        norm_ = alloc<float>(DM * DH);
        prepared_ = alloc<float>(DM * DH);
        branch_ = alloc<float>(DM * DH);
        delta_ = alloc<float>(DM * 1664);
        q_ = alloc<float>(DM * DQ);
        k_ = alloc<float>(DM * DK);
        v_ = alloc<float>(DM * DK);
        attn_ = alloc<float>(DM * DQ);
        gate_ = alloc<float>(DM * DI);
        up_ = alloc<float>(DM * DI);
        normout_ = alloc<float>(DM * DH);
        logits_ = alloc<float>(static_cast<size_t>(DM) * DV);
        cache_x5_ = alloc<float>(256 * 5 * DH);
        cache_yfc_ = alloc<float>(256 * DH);
        cache_ctx_ = alloc<float>(256 * DH);
        cache_kv_ = alloc<float>(256 * DK);
        cache_vv_ = alloc<float>(256 * DK);
        cand_ = alloc<Candidate>(15 * 16);
        scores_ = alloc<float>(15 * 256);
        gate_sel_ = alloc<float>(15 * 256);
        ids_dev_ = alloc<int>(DM);
        embed16_dev_ = alloc<uint16_t>(DM * DH);
        ZDR_CHECK(cudaHostAlloc(&embed16_host_, DM * DH * 2, cudaHostAllocDefault));
        xq_ = alloc<int8_t>(256 * 5 * DH);
        sx_ = alloc<float>(256 * (5 * DH / 32));
        gpartial_ = alloc<float>(1 << 20);
        ZDR_CHECK(cudaStreamSynchronize(stream_));
        const auto t1 = std::chrono::steady_clock::now();
        upload_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    ~Impl() {
        if (stream_) cudaStreamSynchronize(stream_);
        if (embed16_host_) cudaFreeHost(embed16_host_);
        for (void* p : allocs_) cudaFree(p);
    }
};

GlimmerDraft::GlimmerDraft(const std::string& draft_path, const DraftWeightDesc& out_head,
                           const uint16_t* embed_bf16_host, size_t embed_row_bytes,
                           cudaStream_t stream)
    : impl_(std::make_unique<Impl>(draft_path, out_head, embed_bf16_host, embed_row_bytes, stream)) {}
GlimmerDraft::~GlimmerDraft() = default;

size_t GlimmerDraft::vram_bytes() const { return impl_->vram_; }
double GlimmerDraft::upload_ms() const { return impl_->upload_ms_; }

void GlimmerDraft::capture_tap_ring(int tap, const float* res, int rows, int pos, cudaStream_t st) {
    k_tap_ring<<<(rows * DH + 255) / 256, 256, 0, st>>>(res, rows, pos, impl_->ring_, tap, DW, DH);
}
void GlimmerDraft::capture_tap16(int tap, const float* res, int rows, cudaStream_t st) {
    k_tap16<<<(rows * DH + 255) / 256, 256, 0, st>>>(res, rows, impl_->tap16_, tap);
}
void GlimmerDraft::prefix_ring(int prompt_pos, cudaStream_t st) {
    (void)st;
    impl_->run_prefix_ring(prompt_pos);
}
void GlimmerDraft::append_tap16(int base_pos, int rows, cudaStream_t st) {
    (void)st;
    impl_->run_append(base_pos, rows);
}
void GlimmerDraft::propose(int pos, int anchor, std::vector<int>& ids_out, cudaStream_t st) {
    (void)st;
    impl_->run_propose(pos, anchor, ids_out);
}

}  // namespace zeus::cuda
