// ZeusLLM — интерфейс prefill-ядер (FP16 tensor cores, деквант весов в shared, grouped MoE без хост-синков).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace zeus::cuda::pf {

// Параметры chunked GDN (используются и в runner для размеров скретча).
constexpr int PF_GDN_CH = 32;
constexpr int PF_GDN_AP_STRIDE = 528;

struct MatDesc {
    const void* p = nullptr;
    uint32_t type = 0;
    int rows = 0;            // строк в матрице (на одного эксперта для 3D)
    int cols = 0;            // элементов в строке (кратно 64)
    size_t row_bytes = 0;    // байт на строку в VRAM-упаковке
    size_t expert_bytes = 0; // байт на эксперта (для 3D MoE)
};

struct GroupBufs {
    int* num_tiles = nullptr;     // [1]
    int* bounds = nullptr;        // [n_exp + 1]
    int* cursor = nullptr;        // [n_exp]
    int* row_slot = nullptr;      // [TMAX * k]
    int* tile_expert = nullptr;   // [max_tiles]
    int* tile_row0 = nullptr;     // [max_tiles]
    int max_tiles = 0;
    int tile_bm = 64;             // BM для тайлов групп (32 или 64)
};

// Плотный GEMM: Y[t * y_stride + n] = sum_k X[t * x_stride + k] * W[n][k], t = 0..T-1, n = 0..rows-1.
int gemm(const MatDesc& W, const __half* X, int x_stride, float* Y, int y_stride, int T, cudaStream_t stream);

void iq_init_tables(cudaStream_t stream);
int store_pos_f16(__half* dst, const float* src, const int* posdev, int M, int n, cudaStream_t stream);
int pool_update_prefill(const float* raw, const float* knorm_w, float* pool, int pos0, int T, int ratio,
                        int idx_dim, float eps, int n_rot, float freq_base, int ring_cap, cudaStream_t stream);

// Dense FP16-путь: деквант GGUF-матрицы в FP16-скретч (один раз на чанк), конверсия X, FP16 TC GEMM.
int deq_mat_f16(const MatDesc& W, __half* dst_f16, int dst_stride, int perm_hc, cudaStream_t stream);
int f32_to_f16(const float* src, int src_stride, __half* dst_f16, int dst_stride, int T, int cols, cudaStream_t stream);
int gemm_f16(const __half* W_f16, const __half* A_f16, int a_stride, float* Y, int y_stride,
             int rows, int cols, int T, cudaStream_t stream);
// То же, с опциональным split-K (partial — скретч [4][T][512] float) для малосеточных GEMM.
int gemm_f16_ex(const __half* W_f16, const __half* A_f16, int a_stride, float* Y, int y_stride,
                int rows, int cols, int T, float* partial, cudaStream_t stream);
// hc_up GEMM (строки W переставлены e*hc+s) + fused mean_gate в mixed [T][ne].
int gemm_f16_meangate(const __half* W_f16, const __half* A_f16, int a_stride, const __half* xn16, float* mixed,
                      int hc, int ne, int rows, int cols, int T, cudaStream_t stream);

// GDN depthwise causal conv, параллельный по M (состояние обновляется отдельным ядром после).
int gdn_conv_prefill(const float* qkv, const float* cw, float* state, float* out,
                     int T, int conv_dim, int qkv_stride, int K, cudaStream_t stream);

// Chunked GDN prefill (CH=64): cumsum -> kkt -> fwd (state в регистрах, FP32).
// gcum [T, n_v_heads]; A/P [nchunks_max, n_v_heads, 64, 64]; state [n_v_heads, d_state, head_v_dim] in/out;
// oc [T, vec_stride] (без norm, уже умножен на rsqrt(d_state)); qkv: q@0, k@key_dim, v@2*key_dim (stride conv_stride).
int gdn_chunk_prefill(const float* qkv, const float* beta, const float* gate, float* state, float* oc,
                      int T, int d_state, int n_k_heads, int n_v_heads, int head_v_dim,
                      int conv_stride, int vec_stride, float* gcum, float* A, float* P, cudaStream_t stream,
                      const __half* qk16 = nullptr, int qk16_stride = 0);
// Конверсия q/k секций conv-выхода [T][2*key_dim] fp32 -> fp16 (для быстрых загрузок в GDN fwd).
int conv_qk_f16(const float* qkv, int qkv_stride, __half* dst16, int dst_stride,
                int T, int key_dim, cudaStream_t stream);

// Fused QSA attention (разреженный): блок на (токен, kv-голову); online softmax + gateA, K/V в shared.
int qsa_attn_fused(const float* q, const float* gate,
                   const __half* kcache, const __half* vcache,
                   const int* cells, const int* ncells, float* attn,
                   int T, int m_base, int n_head, int n_kv, int hd, int kv_dim, int q_dim, int max_cells,
                   float scale, cudaStream_t stream);

// Fused QSA attention (плотный каузальный префикс): токены m = 0..nd-1 чанка (позиции pos0+m),
// ключи 0..pos0+m; тайлы по 16 ключей переиспользуются 4 запросами и 8 q-головами.
int qsa_attn_dense_fused(const float* q, const float* gate,
                         const __half* kcache, const __half* vcache,
                         float* attn, int pos0, int nd,
                         int n_head, int n_kv, int hd, int kv_dim, int q_dim,
                         float scale, cudaStream_t stream);

// Разреженный QSA на 2 токена/блок по объединённому списку cells (union строится qsa_union_build).
int qsa_union_build(const int* cells, const int* ncells, int m_base, int T, int max_cells,
                    uint32_t* uni, int* ucnt, int ustride, int max_tok_words, cudaStream_t stream);
int qsa_attn_sparse2(const float* q, const float* gate, const __half* kcache, const __half* vcache,
                     const uint32_t* uni, const int* ucnt, float* attn,
                     int m_base, int T, int n_head, int n_kv, int hd, int kv_dim, int q_dim,
                     int ustride, float scale, cudaStream_t stream,
                     const uint8_t* kq = nullptr, const __half* ks = nullptr,
                     const uint8_t* vq = nullptr, const __half* vs = nullptr, int kbits = 0);

// Grouped MoE по заранее посчитанному router top-k (ids[T*k], w[T*k]):
// hid1/hid2 — scratch [T*k, n_ff]; de — scratch [T*k, ne]; out — [T, ne] (сумма с весами w).
int moe(const MatDesc& gate, const MatDesc& up, const MatDesc& down,
        const __half* X, int x_stride, const int* ids, const float* w,
        float* hid1, float* hid2, __half* hid1_16, float* de, float* out,
        int T, int k, int ne, int n_ff, int n_exp, GroupBufs& gb, cudaStream_t stream,
        __half* de16 = nullptr);


// INT8-путь grouped MoE (mma.m16n8k32 s8): активации квантуются per-32 (x8/xs, h8/hs — скретчи),
// веса IQ декодируются SWAR-ом в int8 (масштаб per-32 применяется в fp32-аккумулятор).
int moe_i8(const MatDesc& gate, const MatDesc& up, const MatDesc& down,
           const __half* X16, int x16_stride, const int* ids, const float* w,
           float* hid1, float* hid2, __half* hid1_16, float* de, float* out,
           int8_t* x8, float* xs, int8_t* h8, float* hs,
           int T, int k, int ne, int n_ff, int n_exp, GroupBufs& gb, cudaStream_t stream);

}  // namespace zeus::cuda::pf
