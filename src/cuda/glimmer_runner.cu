// ZeusLLM — Muse Glimmer 1.5 30B (muse-glimmer, GGUF, sm_86) — target-модель.
// Численная семантика: pre-norm + post-norm подблоки (eps_pre=1e-5, eps_post=1e-8),
// gated GQA 32Q/2KV hd128 со scale 3.87/sqrt(128), sliding-window 2048 на слоях i%4!=3,
// NoPE на full-attention слоях i%4==3 (глобальный q8 KV), SwiGLU FFN, softcap 20 с scale 1/sqrt(26).
#include "zeus/cuda/glimmer_runner.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "zeus/gguf.hpp"
#include "zeus/tokenizer.hpp"
#include "zeus/jinja.hpp"
#include "zeus/cuda/gemv.hpp"
#include "zeus/cuda/gemm_q.hpp"
#include "prefill_kernels.cuh"
#include "glimmer_mma.cuh"
#include "zeus/cuda/glimmer_draft.hpp"

namespace zeus::cuda {
namespace {

#define ZGL_CHECK(x)                                                                                   \
    do {                                                                                               \
        cudaError_t _e = (x);                                                                          \
        if (_e != cudaSuccess)                                                                         \
            throw std::runtime_error(std::string("Glimmer CUDA error: ") + cudaGetErrorString(_e) +     \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));               \
    } while (0)

constexpr int GL_H = 6656;        // hidden
constexpr int GL_I = 19968;       // ffn
constexpr int GL_V = 202048;      // vocab
constexpr int GL_L = 52;          // layers
constexpr int GL_NH = 32;         // query heads
constexpr int GL_NKV = 2;         // kv heads
constexpr int GL_HD = 128;        // head dim
constexpr int GL_NQ = GL_NH * GL_HD;    // 4096
constexpr int GL_KV = GL_NKV * GL_HD;   // 256
constexpr int GL_SLIDE = 2048;    // sliding window
constexpr int GL_RING = 4096;     // кольцо KV для sliding (окно + запас на чанк)
constexpr float GL_QK_SCALE = 0.08838834764831845f;   // 1/sqrt(128)
constexpr float GL_Q_GAIN = 3.87f;
constexpr float GL_ROPE_BASE = 500000.f;
constexpr float GL_EPS_PRE = 1e-5f;
constexpr float GL_EPS_POST = 1e-8f;
constexpr float GL_LOGIT_SCALE = 0.19611613513818404f;  // 1/sqrt(26)
constexpr float GL_SOFTCAP = 20.f;
__device__ __forceinline__ float gl_bf16r(float f) {
    return __bfloat162float(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float gl_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float gl_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float gl_block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = gl_warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float r = 0.0f;
    if (wid == 0) {
        float w = (lane < nw) ? sh[lane] : 0.0f;
        w = gl_warp_sum(w);
        if (lane == 0) sh[0] = w;
    }
    __syncthreads();
    r = sh[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float gl_block_max(float v, float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = gl_warp_max(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float w = (lane < nw) ? sh[lane] : 0.0f;
        w = gl_warp_max(w);
        if (lane == 0) sh[0] = w;
    }
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}

// RMSNorm по строкам: out = in * rsqrt(mean(in^2)+eps) * w (w может быть nullptr).
__global__ void gl_rmsnorm_kernel(float* __restrict__ out, const float* __restrict__ in,
                                  const float* __restrict__ w, int n, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x;
    const float* x = in + static_cast<size_t>(row) * n;
    float* y = out + static_cast<size_t>(row) * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = gl_block_sum(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float g = w ? w[i] : 1.0f;
        y[i] = x[i] * sc * g;
    }
}

// Post-norm ветви + добавление к остатку: res += norm(branch, eps_post) * w_post.
__global__ void gl_postadd_kernel(float* __restrict__ res, const float* __restrict__ branch,
                                  const float* __restrict__ w, int n) {
    __shared__ float sh[32];
    const int row = blockIdx.x;
    float* r = res + static_cast<size_t>(row) * n;
    const float* b = branch + static_cast<size_t>(row) * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = b[i];
        ss = fmaf(v, v, ss);
    }
    ss = gl_block_sum(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(n) + GL_EPS_POST);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        r[i] += b[i] * sc * w[i];
    }
}

// Post-norm ветви + добавление к остатку, затем сразу pre-norm следующего слоя в x.
__global__ void gl_postadd_norm_kernel(float* __restrict__ res, const float* __restrict__ branch,
                                       const float* __restrict__ w_post,
                                       const float* __restrict__ w_pre,
                                       float* __restrict__ x, int n) {
    __shared__ float sh[32];
    const int row = blockIdx.x;
    float* r = res + static_cast<size_t>(row) * n;
    const float* b = branch + static_cast<size_t>(row) * n;
    float* xo = x + static_cast<size_t>(row) * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = b[i];
        ss = fmaf(v, v, ss);
    }
    ss = gl_block_sum(ss, sh);
    const float sc = rsqrtf(ss / static_cast<float>(n) + GL_EPS_POST);
    float sr = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r[i] + b[i] * sc * w_post[i];
        r[i] = v;
        sr = fmaf(v, v, sr);
    }
    sr = gl_block_sum(sr, sh);
    const float sc2 = rsqrtf(sr / static_cast<float>(n) + GL_EPS_PRE);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        xo[i] = r[i] * sc2 * w_pre[i];
}

// Q/K нормализация + RoPE (sliding), BF16-вход из линейного слоя, затем
// симметричная int8-квантизация на голову (128 dims), как в attention8.
template <bool SLIDE>
__global__ void gl_qk_prep_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                  int8_t* __restrict__ q_out, float* __restrict__ q_scale,
                                  int8_t* __restrict__ kq, float* __restrict__ ks,
                                  int max_ctx, int pos0, int rope_interleaved) {
    const int row = blockIdx.x, bh = blockIdx.y;
    const int pos = pos0 + row;
    const int d = threadIdx.x;  // 0..127
    const bool is_q = bh < GL_NH;
    __shared__ float sh[32];
    __shared__ float pa[128];
    const float* src;
    if (is_q) src = q + static_cast<size_t>(row) * GL_NQ + static_cast<size_t>(bh) * GL_HD;
    else src = k + static_cast<size_t>(row) * GL_KV + static_cast<size_t>(bh - GL_NH) * GL_HD;
    const float vin = gl_bf16r(src[d]);
    const float ss = gl_block_sum(vin * vin, sh);
    const float inv = rsqrtf(ss / static_cast<float>(GL_HD) + GL_EPS_PRE);
    float a = vin * (is_q ? (inv * GL_Q_GAIN) : inv);
    if constexpr (SLIDE) {
        if (rope_interleaved) {
            const int i = d >> 1;
            const float theta = static_cast<float>(pos) * powf(GL_ROPE_BASE, -static_cast<float>(i) / 64.0f);
            const float c = cosf(theta), sn = sinf(theta);
            const float other = __shfl_xor_sync(0xffffffffu, a, 1);
            a = (d & 1) ? (other * sn + a * c) : (a * c - other * sn);
        } else {
            pa[d] = a;
            __syncthreads();
            const float x = a;
            const float y = pa[d ^ 64];
            const int j = d & 63;
            const float theta = static_cast<float>(pos) * powf(GL_ROPE_BASE, -static_cast<float>(j) / 64.0f);
            const float c = cosf(theta), sn = sinf(theta);
            a = (d < 64) ? (x * c - y * sn) : (x * c + y * sn);
        }
    }
    const float amax = gl_block_max(fabsf(a), sh);
    const float scale = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    int qi = __float2int_rn(a / scale);
    qi = max(-127, min(127, qi));
    if (is_q) {
        q_out[static_cast<size_t>(row) * GL_NQ + static_cast<size_t>(bh) * GL_HD + d] = static_cast<int8_t>(qi);
        if (d == 0) q_scale[static_cast<size_t>(row) * GL_NH + bh] = scale;
    } else {
        const int kh = bh - GL_NH;
        const int stride_pos = SLIDE ? GL_RING : max_ctx;
        const int slot = SLIDE ? (pos & (GL_RING - 1)) : pos;
        const size_t off = (static_cast<size_t>(kh) * stride_pos + slot) * GL_HD + d;
        const size_t so = static_cast<size_t>(kh) * stride_pos + slot;
        kq[off] = static_cast<int8_t>(qi);
        if (d == 0) ks[so] = scale;
    }
}

// Запись V: BF16-вход, int8-квантизация на голову, хранение де-квантованных float.
template <bool SLIDE>
__global__ void gl_v_store_kernel(const float* __restrict__ v, float* __restrict__ vf,
                                  int max_ctx, int pos0) {
    const int row = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    const int pos = pos0 + row;
    __shared__ float sh[32];
    const float a = gl_bf16r(v[static_cast<size_t>(row) * GL_KV + static_cast<size_t>(kh) * GL_HD + d]);
    const float amax = gl_block_max(fabsf(a), sh);
    const float scale = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    int qi = __float2int_rn(a / scale);
    qi = max(-127, min(127, qi));
    const int stride_pos = SLIDE ? GL_RING : max_ctx;
    const int slot = SLIDE ? (pos & (GL_RING - 1)) : pos;
    const size_t off = (static_cast<size_t>(kh) * stride_pos + slot) * GL_HD + d;
    vf[off] = static_cast<float>(qi) * scale;
}

__device__ __forceinline__ int gl_attn_dp4a(uint32_t a, uint32_t b) {
    int r = 0;
    asm("dp4a.s32.s32 %0,%1,%2,%0;" : "+r"(r) : "r"(a), "r"(b));
    return r;
}

// Attention: dp4a-коды Q/K (масштаб на голову), V в float, softmax fp32, gating с BF16.
template <bool SLIDE>
__global__ void __launch_bounds__(32) gl_attn_kernel(const int8_t* __restrict__ qcode,
                                                     const float* __restrict__ qscale,
                                                     const float* __restrict__ gate,
                                                     const int8_t* __restrict__ kq,
                                                     const float* __restrict__ ks,
                                                     const float* __restrict__ vf,
                                                     float* __restrict__ out, int max_ctx, int pos0) {
    const int h = blockIdx.x;   // 0..31
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = h / (GL_NH / GL_NKV);
    const int pos = pos0 + row;
    const int stride_pos = SLIDE ? GL_RING : max_ctx;
    const int8_t* qr = qcode + (static_cast<size_t>(row) * GL_NH + h) * GL_HD;
    const float qs = qscale[static_cast<size_t>(row) * GL_NH + h];
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(qr + lane * 4);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float m = -1e30f, l = 0.f;
    int start, end = pos;
    if constexpr (SLIDE) start = max(0, pos - (GL_SLIDE - 1));
    else start = 0;
    for (int t = start; t <= end; ++t) {
        const int slot = SLIDE ? (t & (GL_RING - 1)) : t;
        const size_t so = static_cast<size_t>(kvh) * stride_pos + slot;
        const size_t base = so * GL_HD;
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(kq + base + lane * 4);
        int dot = gl_attn_dp4a(qw, kw);
        dot = __reduce_add_sync(0xffffffffu, dot);
        const float score = static_cast<float>(dot) * qs * ks[so] * GL_QK_SCALE;
        const float nm = fmaxf(m, score);
        const float a = expf(m - nm), b = expf(score - nm);
        l = l * a + b;
        const float4 vv = *reinterpret_cast<const float4*>(vf + base + lane * 4);
        acc[0] = fmaf(acc[0], a, b * vv.x);
        acc[1] = fmaf(acc[1], a, b * vv.y);
        acc[2] = fmaf(acc[2], a, b * vv.z);
        acc[3] = fmaf(acc[3], a, b * vv.w);
        m = nm;
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float* gr = gate + static_cast<size_t>(row) * GL_NQ + static_cast<size_t>(h) * GL_HD + lane * 4;
    float* orow = out + static_cast<size_t>(row) * GL_NQ + static_cast<size_t>(h) * GL_HD + lane * 4;
    const float4 gv = *reinterpret_cast<const float4*>(gr);
    const float gs4[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = gl_bf16r(gs4[j]);
        const float sig = gl_bf16r(1.0f / (1.0f + expf(-g)));
        const float mean = gl_bf16r(acc[j] * inv);
        orow[j] = gl_bf16r(mean * sig);
    }
}

__global__ void gl_swiglu_kernel(float* __restrict__ gate_up, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate_up[i];
    gate_up[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void gl_softcap_kernel(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = GL_SOFTCAP * tanhf((x[i] * GL_LOGIT_SCALE) / GL_SOFTCAP);
}

__global__ void gl_argmax_part_kernel(const float* __restrict__ x, int n, float* __restrict__ vals,
                                      int* __restrict__ ids, int nblk) {
    const int b = blockIdx.x, t = threadIdx.x;
    float best = -1e30f;
    int bi = 0;
    for (int i = b * blockDim.x + t; i < n; i += nblk * blockDim.x) {
        const float v = x[i];
        if (v > best) { best = v; bi = i; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = t & 31, wid = t >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > best) { best = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = best; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        best = (lane < 8) ? sv[lane] : -1e30f;
        bi = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > best) { best = ov; bi = oi; }
        }
        if (lane == 0) { vals[b] = best; ids[b] = bi; }
    }
}

__global__ void gl_argmax_final_kernel(const float* __restrict__ vals, const int* __restrict__ ids, int n,
                                       int* __restrict__ out) {
    if (threadIdx.x == 0) {
        float best = -1e30f;
        int bi = 0;
        for (int i = 0; i < n; ++i)
            if (vals[i] > best) { best = vals[i]; bi = ids[i]; }
        *out = bi;
    }
}

__global__ void gl_argmax_rows_kernel(const float* __restrict__ x, int n, int rows,
                                     int* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n;
    float best = -1e30f;
    int bi = n;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = xr[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = tid & 31, wid = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = best; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float b = sv[0];
        int bid = si[0];
        for (int j = 1; j < 8; ++j)
            if (sv[j] > b || (sv[j] == b && si[j] < bid)) { b = sv[j]; bid = si[j]; }
        out[row] = bid;
    }
}

__host__ __device__ inline float gl_bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int dequant_blocks_for_type(uint32_t t, int cols) {
    const TypeTraits tr = gguf_type_traits_raw(t);
    if (tr.block == 0) return -1;
    return (cols + static_cast<int>(tr.block) - 1) / static_cast<int>(tr.block);
}

}  // namespace

struct GlimmerRunner::Impl {
    struct W {
        void* p = nullptr;
        uint32_t type = 0;
        int rows = 0, cols = 0;
        size_t row_bytes = 0;
    };
    struct Layer {
        bool slide = true;
        int kv_idx = 0;  // индекс в пуле (global: 0..12, slide: 0..38)
        W attn_q, attn_k, attn_v, attn_gate, attn_o;
        W ffn_gate, ffn_up, ffn_down;
        float *attn_norm = nullptr, *post_attn_norm = nullptr, *ffn_norm = nullptr, *post_ffw_norm = nullptr;
    };

    GgufFile f_;
    std::unordered_map<std::string, const TensorInfo*> tmap_;
    Tokenizer tok_;
    int max_ctx_ = 8192;
    int Tmax_ = 512;
    int pos_ = 0;
    size_t vram_bytes_ = 0;
    double upload_ms_ = 0.0;

    std::vector<Layer> L_;
    W output_w_;
    float* output_norm_ = nullptr;
    const uint8_t* token_embd_ = nullptr;
    size_t token_embd_row_bytes_ = GL_H * 2;
    std::string chat_tmpl_;
    std::string bos_piece_;
    std::unique_ptr<GlimmerDraft> draft_;
    bool tap16_mode_ = false;
    int* verify_ids_ = nullptr;
    double draft_upload_ms_ = 0.0;

    int n_global_ = 0, n_slide_ = 0;
    // KV-кэш: int8-коды [layer][2][positions][128] + fp32 scale на голову/позицию
    int8_t *g_kq_ = nullptr;
    float *g_ks_ = nullptr, *g_vf_ = nullptr;
    size_t g_kv_elems_ = 0, g_sc_elems_ = 0;
    int8_t *s_kq_ = nullptr;
    float *s_ks_ = nullptr, *s_vf_ = nullptr;
    int8_t* qn_q_ = nullptr;
    float* qn_s_ = nullptr;

    // scratch
    float *res_ = nullptr, *x_ = nullptr, *q_ = nullptr, *gate_ = nullptr;
    float *kraw_ = nullptr, *vraw_ = nullptr, *attn_ = nullptr, *proj_ = nullptr;
    float *ffn_g_ = nullptr, *ffn_u_ = nullptr, *logits_ = nullptr;
    __half *x16_ = nullptr, *w16_ = nullptr;
    float *splitk_ = nullptr;
    bool use_mma_ = true;
    bool rope_interleaved_ = true;
    int8_t* xq_ = nullptr;
    float* sx_ = nullptr;
    float* partial_ = nullptr;
    float* gemm_partial_ = nullptr;
    float *amax_v_ = nullptr;
    int* amax_i_ = nullptr;
    float* emb_host_ = nullptr;
    int* d_argmax_out_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool prof_ = false;
    static constexpr int kProfMax = 16384;
    std::vector<cudaEvent_t> pev_;
    int pev_n_ = 0;
    inline void pmark() {
        if (!prof_) return;
        if (pev_n_ >= kProfMax) return;
        cudaEventRecord(pev_[pev_n_++], stream_);
    }

    template <typename T>
    T* alloc(size_t n) {
        T* p = nullptr;
        ZGL_CHECK(cudaMalloc(&p, n * sizeof(T)));
        vram_bytes_ += n * sizeof(T);
        return p;
    }

    const TensorInfo& tensor(const std::string& name) const {
        auto it = tmap_.find(name);
        if (it == tmap_.end()) throw std::runtime_error("Glimmer: missing tensor " + name);
        return *it->second;
    }

    W upload_w(const std::string& name, bool allow_pad = true) {
        (void)allow_pad;
        const TensorInfo& t = tensor(name);
        W w;
        w.type = t.type_raw;
        w.cols = static_cast<int>(t.cols());
        w.rows = static_cast<int>(t.rows());
        const TypeTraits tr = gguf_type_traits_raw(t.type_raw);
        if (tr.block == 0) throw std::runtime_error("Glimmer: unknown tensor type for " + name);
        const uint8_t* src = f_.tensor_data(t);
        const size_t raw_sb = tr.bytes;
        if (use_mma_ && mma_type_ok(t.type_raw)) {
            int pbytes_raw = static_cast<int>(raw_sb);
            if (t.type_raw == 21) pbytes_raw = 112;
            else if (t.type_raw == 14) pbytes_raw = 224;
            const size_t nb = static_cast<size_t>(t.n_bytes) / raw_sb;
            void* raw_dev = nullptr;
            if (static_cast<size_t>(pbytes_raw) != raw_sb) {
                std::vector<uint8_t> tmp(nb * static_cast<size_t>(pbytes_raw), 0);
                for (size_t i = 0; i < nb; ++i)
                    std::memcpy(tmp.data() + i * pbytes_raw, src + i * raw_sb, raw_sb);
                ZGL_CHECK(cudaMalloc(&raw_dev, tmp.size()));
                ZGL_CHECK(cudaMemcpy(raw_dev, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
            } else {
                ZGL_CHECK(cudaMalloc(&raw_dev, t.n_bytes));
                ZGL_CHECK(cudaMemcpy(raw_dev, src, t.n_bytes, cudaMemcpyHostToDevice));
            }
            const size_t raw_row_bytes = nb * static_cast<size_t>(pbytes_raw) / static_cast<size_t>(w.rows);
            const int NB = w.cols / 256;
            const int tiles = (w.rows + 63) / 64;
            const size_t out_bytes = static_cast<size_t>(tiles) * 8 * NB * 1376;
            ZGL_CHECK(cudaMalloc(&w.p, out_bytes));
            glimmer_convert_q5g32(raw_dev, t.type_raw, w.rows, w.cols, raw_row_bytes, w.p, stream_);
            ZGL_CHECK(cudaStreamSynchronize(stream_));
            ZGL_CHECK(cudaFree(raw_dev));
            w.type = GL_Q5G32;
            w.row_bytes = static_cast<size_t>(NB) * 1376;
            vram_bytes_ += out_bytes;
            return w;
        }
        int pbytes = gl_padded_sb(t.type_raw);
        if (!use_mma_) {
            if (t.type_raw == 21) pbytes = 112;
            else if (t.type_raw == 14) pbytes = 224;
            else pbytes = static_cast<int>(raw_sb);
        } else if (pbytes == 0) {
            pbytes = static_cast<int>(raw_sb);
        }
        if (raw_sb > 0 && static_cast<size_t>(pbytes) != raw_sb) {
            const size_t nb = static_cast<size_t>(t.n_bytes) / raw_sb;
            std::vector<uint8_t> tmp(nb * static_cast<size_t>(pbytes), 0);
            for (size_t i = 0; i < nb; ++i)
                std::memcpy(tmp.data() + i * pbytes, src + i * raw_sb, raw_sb);
            ZGL_CHECK(cudaMalloc(&w.p, tmp.size()));
            ZGL_CHECK(cudaMemcpy(w.p, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
            w.row_bytes = static_cast<size_t>(w.cols / static_cast<int>(tr.block)) * pbytes;
            vram_bytes_ += tmp.size();
            return w;
        }
        ZGL_CHECK(cudaMalloc(&w.p, t.n_bytes));
        ZGL_CHECK(cudaMemcpy(w.p, src, t.n_bytes, cudaMemcpyHostToDevice));
        vram_bytes_ += t.n_bytes;
        const size_t per_row = static_cast<size_t>(t.n_bytes) / static_cast<size_t>(w.rows);
        w.row_bytes = per_row;
        return w;
    }

    float* upload_f32(const std::string& name, int n_expect) {
        const TensorInfo& t = tensor(name);
        if (t.type_raw != 0 || static_cast<int>(t.n_elements) != n_expect)
            throw std::runtime_error("Glimmer: bad F32 tensor " + name);
        float* p = alloc<float>(static_cast<size_t>(n_expect));
        ZGL_CHECK(cudaMemcpy(p, f_.tensor_data(t), static_cast<size_t>(n_expect) * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    }

    pf::MatDesc md(const W& w) const {
        pf::MatDesc m;
        m.p = w.p;
        m.type = w.type;
        m.rows = w.rows;
        m.cols = w.cols;
        m.row_bytes = w.row_bytes;
        m.expert_bytes = 0;
        return m;
    }

    static bool mma_type_ok(uint32_t t) {
        switch (t) {
            case 250: case 8: case 42: case 10: case 11: case 12: case 16: case 17:
            case 18: case 19: case 21: case 22: case 23: case 29: return true;
            default: return false;
        }
    }
    void linear_decode(const W& w, const float* x, float* y) {
        const int rc = gemv_dispatch(w.type, w.p, x, y, w.rows, w.cols);
        if (rc != 0) throw std::runtime_error("Glimmer gemv failed rc=" + std::to_string(rc) + " type=" + std::to_string(w.type));
    }
    void linear_prefill(const W& w, const float* x, float* y, int T) {
        int rc = pf::deq_mat_f16(md(w), w16_, w.cols, 0, stream_);
        if (rc != 0) throw std::runtime_error("Glimmer deq_mat_f16 failed rc=" + std::to_string(rc) + " type=" + std::to_string(w.type));
        rc = pf::f32_to_f16(x, w.cols, x16_, w.cols, T, w.cols, stream_);
        if (rc != 0) throw std::runtime_error("Glimmer f32_to_f16 failed rc=" + std::to_string(rc));
        rc = pf::gemm_f16_ex(w16_, x16_, w.cols, y, w.rows, w.rows, w.cols, T, splitk_, stream_);
        if (rc != 0) throw std::runtime_error("Glimmer gemm_f16 failed rc=" + std::to_string(rc));
    }
    static int pad_t(int T) { return T == 1 ? 1 : (T <= 16 ? 16 : ((T + 63) / 64) * 64); }
    void prepare_x(const float* x, int T, int K) {
        if (use_mma_) glimmer_quantize_x(x, T, pad_t(T), K, xq_, sx_, stream_);
    }
    void linear(const W& w, const float* x, float* y, int T, bool prequant) {
        if (use_mma_ && mma_type_ok(w.type)) {
            const int tp = pad_t(T);
            if (!prequant) glimmer_quantize_x(x, T, tp, w.cols, xq_, sx_, stream_);
            if (T == 1) {
                const int sp = glimmer_gemv_splits(w.rows, w.cols);
                glimmer_gemv_int8(w.p, w.type, w.rows, w.cols, static_cast<int>(w.row_bytes), xq_, sx_, y,
                                  partial_, sp, stream_);
            } else {
                glimmer_gemm_int8(w.p, w.type, w.rows, w.cols, static_cast<int>(w.row_bytes), xq_, sx_, y, T,
                                  tp, stream_, gemm_partial_);
            }
        } else {
            if (T == 1) linear_decode(w, x, y);
            else linear_prefill(w, x, y, T);
        }
    }

    void gather_embeddings(const std::vector<int>& toks, int n, float* out_host) const {
        for (int r = 0; r < n; ++r) {
            const int id = toks[r];
            if (id < 0 || id >= GL_V) throw std::runtime_error("Glimmer: token id out of range");
            const uint16_t* row = reinterpret_cast<const uint16_t*>(token_embd_ + static_cast<size_t>(id) * token_embd_row_bytes_);
            float* dst = out_host + static_cast<size_t>(r) * GL_H;
            float ss = 0.0f;
            for (int i = 0; i < GL_H; ++i) {
                const float v = gl_bf16_to_f32(row[i]);
                dst[i] = v;
                ss = fmaf(v, v, ss);
            }
            // Входная нормализация эмбеддинга (unit RMS, eps=1e-5) перед слоями.
            const float sc = 1.0f / sqrtf(ss / static_cast<float>(GL_H) + GL_EPS_PRE);
            for (int i = 0; i < GL_H; ++i) dst[i] *= sc;
        }
    }

    int head_decode(const float* res_row) {
        // pre-norm финального остатка -> x -> logits -> softcap -> argmax
        gl_rmsnorm_kernel<<<1, 256, 0, stream_>>>(x_, res_row, output_norm_, GL_H, GL_EPS_PRE);
        linear(output_w_, x_, logits_, 1, false);
        gl_softcap_kernel<<<(GL_V + 255) / 256, 256, 0, stream_>>>(logits_, GL_V);
        gl_argmax_part_kernel<<<256, 256, 0, stream_>>>(logits_, GL_V, amax_v_, amax_i_, 256);
        gl_argmax_final_kernel<<<1, 32, 0, stream_>>>(amax_v_, amax_i_, 256, d_argmax_out_);
        int best = 0;
        ZGL_CHECK(cudaMemcpyAsync(&best, d_argmax_out_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        ZGL_CHECK(cudaStreamSynchronize(stream_));
        return best;
    }

    void run_layers(const std::vector<int>& toks, int pos0, int T) {
        ZGL_CHECK(cudaMemcpyAsync(res_, emb_host_, static_cast<size_t>(T) * GL_H * sizeof(float),
                                  cudaMemcpyHostToDevice, stream_));
        const size_t nH = static_cast<size_t>(T) * GL_H;
        const size_t nQ = static_cast<size_t>(T) * GL_NQ;
        const size_t nI = static_cast<size_t>(T) * GL_I;
        for (int il = 0; il < GL_L; ++il) {
            Layer& L = L_[il];
            pmark();
            // x уже посчитан fused-нормой предыдущего слоя (кроме слоя 0)
            if (il == 0)
                gl_rmsnorm_kernel<<<T, 256, 0, stream_>>>(x_, res_, L.attn_norm, GL_H, GL_EPS_PRE);
            pmark();
            // Q, gate, K, V
            prepare_x(x_, T, GL_H);
            linear(L.attn_q, x_, q_, T, use_mma_);
            linear(L.attn_gate, x_, gate_, T, use_mma_);
            linear(L.attn_k, x_, kraw_, T, use_mma_);
            linear(L.attn_v, x_, vraw_, T, use_mma_);
            pmark();
            const int grp = GL_NH + GL_NKV;
            if (L.slide) {
                const size_t koff = static_cast<size_t>(L.kv_idx) * GL_NKV * GL_RING;
                gl_qk_prep_kernel<true><<<dim3(T, grp), 128, 0, stream_>>>(
                    q_, kraw_, qn_q_, qn_s_, s_kq_ + koff * GL_HD, s_ks_ + koff,
                    max_ctx_, pos0, rope_interleaved_ ? 1 : 0);
                gl_v_store_kernel<true><<<dim3(T, GL_NKV), 128, 0, stream_>>>(
                    vraw_, s_vf_ + koff * GL_HD, max_ctx_, pos0);
            } else {
                const size_t koff = static_cast<size_t>(L.kv_idx) * GL_NKV * max_ctx_;
                gl_qk_prep_kernel<false><<<dim3(T, grp), 128, 0, stream_>>>(
                    q_, kraw_, qn_q_, qn_s_, g_kq_ + koff * GL_HD, g_ks_ + koff,
                    max_ctx_, pos0, 0);
                gl_v_store_kernel<false><<<dim3(T, GL_NKV), 128, 0, stream_>>>(
                    vraw_, g_vf_ + koff * GL_HD, max_ctx_, pos0);
            }
            pmark();
            // attention
            if (L.slide) {
                const size_t koff = static_cast<size_t>(L.kv_idx) * GL_NKV * GL_RING;
                gl_attn_kernel<true><<<dim3(GL_NH, T), 32, 0, stream_>>>(
                    qn_q_, qn_s_, gate_, s_kq_ + koff * GL_HD, s_ks_ + koff,
                    s_vf_ + koff * GL_HD, attn_, max_ctx_, pos0);
            } else {
                const size_t koff = static_cast<size_t>(L.kv_idx) * GL_NKV * max_ctx_;
                gl_attn_kernel<false><<<dim3(GL_NH, T), 32, 0, stream_>>>(
                    qn_q_, qn_s_, gate_, g_kq_ + koff * GL_HD, g_ks_ + koff,
                    g_vf_ + koff * GL_HD, attn_, max_ctx_, pos0);
            }
            pmark();
            // O projection
            prepare_x(attn_, T, GL_NQ);
            linear(L.attn_o, attn_, proj_, T, use_mma_);
            pmark();
            // res += post_norm(proj); x = pre_norm(res, ffn_norm)
            gl_postadd_norm_kernel<<<T, 256, 0, stream_>>>(res_, proj_, L.post_attn_norm, L.ffn_norm,
                                                           x_, GL_H);
            pmark();
            // FFN SwiGLU
            prepare_x(x_, T, GL_H);
            linear(L.ffn_gate, x_, ffn_g_, T, use_mma_);
            linear(L.ffn_up, x_, ffn_u_, T, use_mma_);
            pmark();
            gl_swiglu_kernel<<<(nI + 255) / 256, 256, 0, stream_>>>(ffn_g_, ffn_u_, static_cast<int>(nI));
            pmark();
            prepare_x(ffn_g_, T, GL_I);
            linear(L.ffn_down, ffn_g_, proj_, T, use_mma_);
            pmark();
            if (il + 1 < GL_L)
                gl_postadd_norm_kernel<<<T, 256, 0, stream_>>>(res_, proj_, L.post_ffw_norm,
                                                               L_[il + 1].attn_norm, x_, GL_H);
            else
                gl_postadd_kernel<<<T, 256, 0, stream_>>>(res_, proj_, L.post_ffw_norm, GL_H);
            pmark();
            if (draft_ && (il % 12) == 1) {
                const int tap = il / 12;
                if (tap16_mode_) draft_->capture_tap16(tap, res_, T, stream_);
                else draft_->capture_tap_ring(tap, res_, T, pos0, stream_);
            }
        }
        (void)nH;
    }

    explicit Impl(const std::string& path, int max_ctx, const std::string& draft_path)
        : f_(path), tok_(f_) {
        const auto t0 = std::chrono::steady_clock::now();
        chat_tmpl_ = f_.get_string("tokenizer.chat_template", "");
        if (tok_.special().bos >= 0) bos_piece_ = tok_.decode_one(tok_.special().bos);
        const std::string arch = f_.get_string("general.architecture");
        if (arch != "muse-glimmer") throw std::runtime_error("GlimmerRunner: unsupported architecture '" + arch + "'");
        const int n_layer = static_cast<int>(f_.get_u64("muse-glimmer.block_count", GL_L));
        const int n_embd = static_cast<int>(f_.get_u64("muse-glimmer.embedding_length", GL_H));
        const int n_ff = static_cast<int>(f_.get_u64("muse-glimmer.feed_forward_length", GL_I));
        const int n_vocab = static_cast<int>(f_.get_u64("muse-glimmer.vocab_size", GL_V));
        const int ctx_train = static_cast<int>(f_.get_u64("muse-glimmer.context_length", 1048576));
        if (n_layer != GL_L || n_embd != GL_H || n_ff != GL_I)
            throw std::runtime_error("GlimmerRunner: geometry is not Glimmer 1.5 30B");
        (void)n_vocab;
        max_ctx_ = max_ctx > 0 ? max_ctx : ctx_train;
        if (max_ctx_ > ctx_train) max_ctx_ = ctx_train;
        if (const char* e = std::getenv("GLIMMER_T")) {
            Tmax_ = std::atoi(e);
        }
        if (Tmax_ < 1) Tmax_ = 1;
        if (!draft_path.empty() && Tmax_ < 16) Tmax_ = 16;
        if (Tmax_ > max_ctx_) Tmax_ = std::max(1, max_ctx_);
        if (const char* e = std::getenv("GLIMMER_MMA")) use_mma_ = !(e && e[0] == '0');
        if (const char* e = std::getenv("GLIMMER_ROPE")) rope_interleaved_ = (std::string(e) == "interleaved");
        ZGL_CHECK(cudaStreamCreate(&stream_));
        if (const char* e = std::getenv("GLIMMER_PROF"); e && e[0] == '1') {
            prof_ = true;
            pev_.resize(kProfMax);
            for (int i = 0; i < kProfMax; ++i) cudaEventCreate(&pev_[i]);
        }
        set_gemv_stream(reinterpret_cast<void*>(stream_));
        for (const auto& t : f_.tensors()) tmap_[t.name] = &t;
        // специальные тензоры
        const TensorInfo& te = tensor("token_embd.weight");
        if (te.type_raw != 30) throw std::runtime_error("Glimmer: token_embd is not BF16");
        token_embd_ = f_.tensor_data(te);
        token_embd_row_bytes_ = static_cast<size_t>(te.n_bytes) / static_cast<size_t>(te.rows());

        output_w_ = upload_w("output.weight");
        output_norm_ = upload_f32("output_norm.weight", GL_H);
        L_.resize(GL_L);
        for (int il = 0; il < GL_L; ++il) {
            Layer& L = L_[il];
            const std::string b = "blk." + std::to_string(il) + ".";
            L.slide = (il % 4) != 3;
            if (L.slide) L.kv_idx = n_slide_++;
            else L.kv_idx = n_global_++;
            L.attn_norm = upload_f32(b + "attn_norm.weight", GL_H);
            L.post_attn_norm = upload_f32(b + "post_attention_norm.weight", GL_H);
            L.ffn_norm = upload_f32(b + "ffn_norm.weight", GL_H);
            L.post_ffw_norm = upload_f32(b + "post_ffw_norm.weight", GL_H);
            L.attn_q = upload_w(b + "attn_q.weight");
            L.attn_k = upload_w(b + "attn_k.weight");
            L.attn_v = upload_w(b + "attn_v.weight");
            L.attn_gate = upload_w(b + "attn_gate.weight");
            L.attn_o = upload_w(b + "attn_output.weight");
            L.ffn_gate = upload_w(b + "ffn_gate.weight");
            L.ffn_up = upload_w(b + "ffn_up.weight");
            L.ffn_down = upload_w(b + "ffn_down.weight");
        }
        if (!draft_path.empty()) {
            DraftWeightDesc od;
            od.p = output_w_.p; od.type = output_w_.type; od.rows = output_w_.rows; od.cols = output_w_.cols;
            od.row_bytes = static_cast<int>(output_w_.row_bytes);
            draft_ = std::make_unique<GlimmerDraft>(draft_path, od,
                reinterpret_cast<const uint16_t*>(token_embd_), token_embd_row_bytes_, stream_);
            draft_upload_ms_ = draft_->upload_ms();
            vram_bytes_ += draft_->vram_bytes();
        }
        // KV cache
        g_kv_elems_ = static_cast<size_t>(n_global_) * GL_NKV * max_ctx_ * GL_HD;
        g_sc_elems_ = static_cast<size_t>(n_global_) * GL_NKV * max_ctx_;
        g_kq_ = alloc<int8_t>(g_kv_elems_);
        g_ks_ = alloc<float>(g_sc_elems_);
        g_vf_ = alloc<float>(g_kv_elems_);
        const size_t s_elems = static_cast<size_t>(n_slide_) * GL_NKV * GL_RING * GL_HD;
        const size_t s_sc = static_cast<size_t>(n_slide_) * GL_NKV * GL_RING;
        s_kq_ = alloc<int8_t>(s_elems);
        s_ks_ = alloc<float>(s_sc);
        s_vf_ = alloc<float>(s_elems);
        // scratch
        res_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_H);
        x_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_H);
        q_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_NQ);
        qn_q_ = alloc<int8_t>(static_cast<size_t>(Tmax_) * GL_NQ);
        qn_s_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_NH);
        gate_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_NQ);
        kraw_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_KV);
        vraw_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_KV);
        attn_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_NQ);
        proj_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_H);
        ffn_g_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_I);
        ffn_u_ = alloc<float>(static_cast<size_t>(Tmax_) * GL_I);
        logits_ = alloc<float>(static_cast<size_t>(16) * GL_V);
        verify_ids_ = alloc<int>(16);
        const size_t w16_elems = static_cast<size_t>(GL_I) * GL_H;
        x16_ = alloc<__half>(static_cast<size_t>(Tmax_) * GL_I);
        w16_ = alloc<__half>(w16_elems);
        splitk_ = alloc<float>(static_cast<size_t>(4) * Tmax_ * 512);
        const int tpad_max = ((Tmax_ + 63) / 64) * 64;
        xq_ = alloc<int8_t>(static_cast<size_t>(tpad_max) * GL_I);
        sx_ = alloc<float>(static_cast<size_t>(tpad_max) * (GL_I / 256));
        partial_ = alloc<float>(65536);
        gemm_partial_ = alloc<float>(1 << 20);
        amax_v_ = alloc<float>(256);
        amax_i_ = alloc<int>(256);
        d_argmax_out_ = alloc<int>(1);
        ZGL_CHECK(cudaHostAlloc(&emb_host_, static_cast<size_t>(Tmax_) * GL_H * sizeof(float), cudaHostAllocDefault));
        ZGL_CHECK(cudaStreamSynchronize(stream_));
        const auto t1 = std::chrono::steady_clock::now();
        upload_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count() + draft_upload_ms_;
    }

    ~Impl() {
        if (stream_) cudaStreamSynchronize(stream_);
        if (prof_) {
            double acc[10] = {0};
            const int stride = 11;
            for (int i = 0; i + stride - 1 < pev_n_; i += stride) {
                for (int k = 0; k < 10; ++k) {
                    float ms = 0.f;
                    cudaEventElapsedTime(&ms, pev_[i + k], pev_[i + k + 1]);
                    acc[k] += ms;
                }
            }
            const char* nm[10] = {"prenorm", "qkv_gemv", "qkprep+kv", "attn", "oproj", "postnorm", "ffn_gu", "swiglu", "ffn_down", "postadd"};
            double tot = 0;
            for (int k = 0; k < 10; ++k) tot += acc[k];
            std::fprintf(stderr, "[prof] events=%d total=%.2f ms\n", pev_n_, tot);
            for (int k = 0; k < 10; ++k) std::fprintf(stderr, "[prof] %-10s %8.2f ms\n", nm[k], acc[k]);
        }
        for (auto e : pev_) cudaEventDestroy(e);
        draft_.reset();
        if (emb_host_) cudaFreeHost(emb_host_);
        if (stream_) cudaStreamDestroy(stream_);
    }
};

GlimmerRunner::GlimmerRunner(const std::string& gguf_path, int max_ctx, const std::string& draft_path)
    : impl_(std::make_unique<Impl>(gguf_path, max_ctx, draft_path)) {}
GlimmerRunner::~GlimmerRunner() = default;

int GlimmerRunner::prefill(const std::vector<int>& tokens) {
    Impl& m = *impl_;
    m.pos_ = 0;
    int pred = -1;
    const int N = static_cast<int>(tokens.size());
    for (int off = 0; off < N; off += m.Tmax_) {
        const int T = std::min(m.Tmax_, N - off);
        std::vector<int> chunk(tokens.begin() + off, tokens.begin() + off + T);
        m.gather_embeddings(chunk, T, m.emb_host_);
        m.run_layers(chunk, off, T);
        m.pos_ = off + T;
    }
    // голова по последнему токену
    const int last_row = N > 0 ? ((N - 1) % m.Tmax_) : 0;
    const float* last = (N > 0) ? (m.res_ + static_cast<size_t>(last_row) * GL_H) : m.res_;
    pred = m.head_decode(last);
    return pred;
}

int GlimmerRunner::prefill_logits(const std::vector<int>& tokens, std::vector<float>& logits) {
    Impl& m = *impl_;
    int pred = prefill(tokens);
    logits.resize(GL_V);
    ZGL_CHECK(cudaMemcpy(logits.data(), m.logits_, static_cast<size_t>(GL_V) * sizeof(float), cudaMemcpyDeviceToHost));
    return pred;
}

int GlimmerRunner::step(int token) {
    Impl& m = *impl_;
    const int pos0 = m.pos_;
    std::vector<int> one{token};
    m.gather_embeddings(one, 1, m.emb_host_);
    m.run_layers(one, pos0, 1);
    const int pred = m.head_decode(m.res_);
    m.pos_ = pos0 + 1;
    return pred;
}

std::vector<float> GlimmerRunner::step_logits(int token) {
    Impl& m = *impl_;
    step(token);
    std::vector<float> out(GL_V);
    ZGL_CHECK(cudaMemcpy(out.data(), m.logits_, static_cast<size_t>(GL_V) * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

void GlimmerRunner::reset() { impl_->pos_ = 0; }
int GlimmerRunner::pos() const { return impl_->pos_; }
int GlimmerRunner::max_ctx() const { return impl_->max_ctx_; }
size_t GlimmerRunner::vram_bytes() const { return impl_->vram_bytes_; }
double GlimmerRunner::upload_ms() const { return impl_->upload_ms_; }
const Tokenizer& GlimmerRunner::tokenizer() const { return impl_->tok_; }

std::vector<int> GlimmerRunner::chat_ids(const std::vector<std::pair<std::string, std::string>>& messages,
                                        bool add_generation_prompt, const std::string& reasoning_effort,
                                        const std::string& current_date) const {
    const Impl& m = *impl_;
    if (m.chat_tmpl_.empty()) {
        // Фолбэк, если в GGUF нет Jinja-шаблона.
        std::string text;
        for (const auto& [role, content] : messages) text += "<|start|>" + role + "<|message|>" + content + "<|eot|>";
        if (add_generation_prompt) text += "<|start|>assistant";
        return m.tok_.encode_special(text);
    }
    JinjaInput ctx = JinjaInput::dict_of();
    JinjaInput list = JinjaInput::list_of();
    for (const auto& [role, content] : messages) {
        JinjaInput msg = JinjaInput::dict_of();
        msg.set("role", JinjaInput::str(role));
        msg.set("content", JinjaInput::str(content));
        list.list.push_back(std::move(msg));
    }
    ctx.set("messages", std::move(list));
    ctx.set("add_generation_prompt", JinjaInput::boolean(add_generation_prompt));
    ctx.set("bos_token", JinjaInput::str(m.bos_piece_));
    if (!reasoning_effort.empty()) ctx.set("reasoning_effort", JinjaInput::str(reasoning_effort));
    std::string date = current_date;
    if (date.empty()) {
        std::time_t t = std::time(nullptr);
        std::tm tmv{};
        gmtime_r(&t, &tmv);
        char buf[32];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tmv);
        date = buf;
    }
    ctx.set("current_date", JinjaInput::str(date));
    const std::string text = jinja_render(m.chat_tmpl_, ctx);
    return m.tok_.encode_special(text);
}

bool GlimmerRunner::has_draft() const { return static_cast<bool>(impl_->draft_); }
void GlimmerRunner::draft_prefix() {
    if (!impl_->draft_) throw std::runtime_error("draft_prefix: draft not loaded");
    impl_->draft_->prefix_ring(impl_->pos_, impl_->stream_);
}
std::vector<int> GlimmerRunner::draft_propose(int anchor) {
    if (!impl_->draft_) throw std::runtime_error("draft_propose: draft not loaded");
    std::vector<int> ids;
    impl_->draft_->propose(impl_->pos_, anchor, ids, impl_->stream_);
    return ids;
}
void GlimmerRunner::draft_append(int base_pos, int rows) {
    if (!impl_->draft_) throw std::runtime_error("draft_append: draft not loaded");
    impl_->draft_->append_tap16(base_pos, rows, impl_->stream_);
}
void GlimmerRunner::advance_pos(int k) { impl_->pos_ += k; }
void GlimmerRunner::verify_batch(const std::vector<int>& tokens, std::vector<int>& target) {
    Impl& m = *impl_;
    if (!m.draft_) throw std::runtime_error("verify_batch: draft not loaded");
    if (tokens.size() != 16) throw std::runtime_error("verify_batch: expected 16 tokens");
    m.gather_embeddings(tokens, 16, m.emb_host_);
    m.tap16_mode_ = true;
    m.run_layers(tokens, m.pos_, 16);
    m.tap16_mode_ = false;
    gl_rmsnorm_kernel<<<16, 256, 0, m.stream_>>>(m.x_, m.res_, m.output_norm_, GL_H, GL_EPS_PRE);
    m.linear(m.output_w_, m.x_, m.logits_, 16, false);
    gl_softcap_kernel<<<(16 * GL_V + 255) / 256, 256, 0, m.stream_>>>(m.logits_, 16 * GL_V);
    gl_argmax_rows_kernel<<<16, 256, 0, m.stream_>>>(m.logits_, GL_V, 16, m.verify_ids_);
    ZGL_CHECK(cudaStreamSynchronize(m.stream_));
    target.resize(16);
    ZGL_CHECK(cudaMemcpy(target.data(), m.verify_ids_, 16 * sizeof(int), cudaMemcpyDeviceToHost));
}

}  // namespace zeus::cuda
