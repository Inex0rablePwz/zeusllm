// ZeusLLM — chunked GDN prefill (CH=32): cumsum -> kkt (packed A/P) -> WMMA fwd (state fp32 в shared).
// CH=32 выбран, чтобы fwd-ядро умещалось в ~42 КБ shared (2 блока/SM, 8 варпов) вместо 1 блока/SM.
// Математика (на чанк, на голову; столбцы j независимы):
//   c_t = cumsum(gate) внутри чанка, sigma = c_{nt-1};
//   A[t][s] = beta_t * exp(c_t - c_s) * (k_t . k_s), s < t;
//   P[t][s] = exp(c_t - c_s) * (q_t . k_s), s <= t;
//   u_t = k_t^T W_in, qW_t = q_t^T W_in;
//   delta_t = beta_t (v_t - exp(c_t) u_t) - sum_{s<t} A[t][s] delta_s;
//   o_t = (exp(c_t) qW_t + sum_{s<=t} P[t][s] delta_s) * rsqrt(d_state);
//   W_out = exp(sigma) W_in + sum_s k_s * exp(sigma - c_s) * delta_s^T.
// A/P хранятся упакованным треугольником (stride AP_STRIDE=528 float на (chunk, hv)):
//   P: offset t*(t+1)/2 + s (s<=t), A: offset t*(t-1)/2 + s (s<t).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <type_traits>
#include <cstdio>
#include <cstdlib>

#include "prefill_kernels.cuh"

namespace zeus::cuda::pf {
namespace {

constexpr int CH = PF_GDN_CH;
constexpr int AP_STRIDE = PF_GDN_AP_STRIDE;

// 1) cumsum gate внутри чанка (warp scan): grid (nchunks, n_v_heads), block 32.
__global__ void __launch_bounds__(32) gdn_chunk_cumsum_kernel(float* __restrict__ gcum,
                                                              const float* __restrict__ gate,
                                                              int T, int nv) {
    const int hv = blockIdx.y;
    const int tc = threadIdx.x;
    const int lt = blockIdx.x * CH + tc;
    float v = (tc < CH && lt < T) ? gate[static_cast<size_t>(lt) * nv + hv] : 0.0f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float t = __shfl_up_sync(0xffffffffu, v, off);
        if (tc >= off) v += t;
    }
    if (tc < CH && lt < T) gcum[static_cast<size_t>(lt) * nv + hv] = v;
}

// 2) packed A/P на (chunk, hv): блок на (chunk, k-голову), 128 потоков, dynamic shared 2*CH*(129)*4 = 33 КБ.
__global__ void __launch_bounds__(256) gdn_chunk_kkt_kernel(
    float* __restrict__ A, float* __restrict__ P,
    const float* __restrict__ qkv, const float* __restrict__ beta, const float* __restrict__ gcum,
    int T, int d_state, int n_k_heads, int n_v_heads, int conv_stride) {
    constexpr int SP = 129;
    extern __shared__ float shm[];
    float* ks = shm;
    float* qs = shm + CH * SP;
    const int kh = blockIdx.y;
    const int ch = blockIdx.x;
    const int base = ch * CH;
    const int nt = min(CH, T - base);
    const int key_dim = d_state * n_k_heads;
    const float* kbase = qkv + key_dim + static_cast<size_t>(kh) * d_state;
    const float* qbase = qkv + static_cast<size_t>(kh) * d_state;
    for (int i = threadIdx.x; i < CH * d_state; i += blockDim.x) {
        const int t = i / d_state, j = i % d_state;
        if (t < nt) {
            const size_t off = static_cast<size_t>(base + t) * conv_stride + j;
            ks[t * SP + j] = kbase[off];
            qs[t * SP + j] = qbase[off];
        } else {
            ks[t * SP + j] = 0.0f;
            qs[t * SP + j] = 0.0f;
        }
    }
    __syncthreads();
    const int heads_per_k = n_v_heads / n_k_heads;  // 2
    for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
        const int t = p / CH, s = p % CH;
        if (s > t || t >= nt) continue;
        const float* qt = &qs[t * SP];
        const float* kt = &ks[t * SP];
        const float* ks_ = &ks[s * SP];
        float pq0 = 0.0f, pq1 = 0.0f, pk0 = 0.0f, pk1 = 0.0f;
        if (s < t) {
#pragma unroll 4
            for (int i = 0; i < 128; i += 2) {
                pq0 = fmaf(qt[i], ks_[i], pq0);
                pq1 = fmaf(qt[i + 1], ks_[i + 1], pq1);
                pk0 = fmaf(kt[i], ks_[i], pk0);
                pk1 = fmaf(kt[i + 1], ks_[i + 1], pk1);
            }
        } else {
#pragma unroll 4
            for (int i = 0; i < 128; i += 2) {
                pq0 = fmaf(qt[i], ks_[i], pq0);
                pq1 = fmaf(qt[i + 1], ks_[i + 1], pq1);
            }
        }
        const float pq = pq0 + pq1, pk = pk0 + pk1;
        const int p_off = t * (t + 1) / 2 + s;
        const int a_off = t * (t - 1) / 2 + s;
        for (int r = 0; r < heads_per_k; ++r) {
            const int hv = kh + r * n_k_heads;
            const float dec = expf(gcum[static_cast<size_t>(base + t) * n_v_heads + hv] -
                                   gcum[static_cast<size_t>(base + s) * n_v_heads + hv]);
            float* Pp = P + (static_cast<size_t>(ch) * n_v_heads + hv) * AP_STRIDE;
            Pp[p_off] = pq * dec;
            if (s < t) {
                float* Ap = A + (static_cast<size_t>(ch) * n_v_heads + hv) * AP_STRIDE;
                Ap[a_off] = pk * dec * beta[static_cast<size_t>(base + t) * n_v_heads + hv];
            }
        }
    }
}

// 2b) A/P на tensor cores (fp16 K/Q из qk16): 4 варпа, 2 матрицы 32x32 (KK^T, QK^T).
__global__ void __launch_bounds__(128) gdn_chunk_kkt_tc_kernel(
    float* __restrict__ A, float* __restrict__ P,
    const __half* __restrict__ qk16, int qk16_stride,
    const float* __restrict__ beta, const float* __restrict__ gcum,
    int T, int d_state, int n_k_heads, int n_v_heads) {
    using namespace nvcuda;
    __shared__ __align__(16) __half kh[CH][136];
    __shared__ __align__(16) __half qh[CH][136];
    __shared__ __align__(16) float Skk[CH][36];
    __shared__ __align__(16) float Sqk[CH][36];
    const int kh_head = blockIdx.y;
    const int ch = blockIdx.x;
    const int base = ch * CH;
    const int nt = min(CH, T - base);
    const int key_dim = d_state * n_k_heads;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    // загрузка K/Q [nt][128] fp16 (16B чанки по 8 half)
    for (int i = tid; i < CH * 16; i += 128) {
        const int row = i >> 4, j = i & 15;
        uint4 kv = make_uint4(0, 0, 0, 0), qv = make_uint4(0, 0, 0, 0);
        if (row < nt) {
            const size_t off = static_cast<size_t>(base + row) * qk16_stride + kh_head * d_state + j * 8;
            qv = *reinterpret_cast<const uint4*>(qk16 + off);
            kv = *reinterpret_cast<const uint4*>(qk16 + off + key_dim);
        }
        *reinterpret_cast<uint4*>(&qh[row][j * 8]) = qv;
        *reinterpret_cast<uint4*>(&kh[row][j * 8]) = kv;
    }
    __syncthreads();
    {
        const int mt = (warp >> 1) * 16;
        const int nts = (warp & 1) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> accK, accQ;
        wmma::fill_fragment(accK, 0.0f);
        wmma::fill_fragment(accQ, 0.0f);
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aK, aQ;
            wmma::load_matrix_sync(aK, &kh[mt][kk], 136);
            wmma::load_matrix_sync(aQ, &qh[mt][kk], 136);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bK;
            wmma::load_matrix_sync(bK, &kh[nts][kk], 136);
            wmma::mma_sync(accK, aK, bK, accK);
            wmma::mma_sync(accQ, aQ, bK, accQ);
        }
        wmma::store_matrix_sync(&Skk[mt][nts], accK, 36, wmma::mem_row_major);
        wmma::store_matrix_sync(&Sqk[mt][nts], accQ, 36, wmma::mem_row_major);
    }
    __syncthreads();
    constexpr int AP_STRIDE = PF_GDN_AP_STRIDE;
    for (int p = tid; p < CH * CH; p += 128) {
        const int t = p >> 5, s = p & 31;
        if (s > t || t >= nt) continue;
        const float skk = Skk[t][s], sqk = Sqk[t][s];
        const int p_off = t * (t + 1) / 2 + s;
        const int a_off = t * (t - 1) / 2 + s;
        for (int r = 0; r < 2; ++r) {
            const int hv = kh_head + r * n_k_heads;
            const float dec = expf(gcum[static_cast<size_t>(base + t) * n_v_heads + hv] -
                                   gcum[static_cast<size_t>(base + s) * n_v_heads + hv]);
            float* Pp = P + (static_cast<size_t>(ch) * n_v_heads + hv) * AP_STRIDE;
            Pp[p_off] = sqk * dec;
            if (s < t) {
                float* Ap = A + (static_cast<size_t>(ch) * n_v_heads + hv) * AP_STRIDE;
                Ap[a_off] = skk * dec * beta[static_cast<size_t>(base + t) * n_v_heads + hv];
            }
        }
    }
}

// Shared-стейт WMMA fwd: блок на (hv, 16 столбцов value), 128 потоков (4 варпа), ~42 КБ.
struct alignas(32) FwdWmmaSmem {
    __half kh[CH][136];       // +8 паддинг: без банк-конфликтов ldmatrix/wmma (stride 136)
    __half qh[CH][136];
    float Ap[AP_STRIDE];
    float Pp[AP_STRIDE];
    float dlt[CH][16];
    float vs[CH][16];
    float U[64][16];          // [0..31] — u_t, [32..63] — qW_t
    float W_sh[128][24];      // stride 24 (было 16 — конфликты wmma load/store)
    __half W16_col[16][136];
    __half dlt16_col[16][40];
    float ex[CH][2];
    float beta_s[CH];
};

// 3) chunk-serial fwd: solve (delta и o) — 16 колонок × 8 sub-lane (s разбит по sub=0..7, shfl-reduce).
__global__ void __launch_bounds__(256) gdn_chunk_fwd_kernel(
    const float* __restrict__ qkv, const float* __restrict__ beta, const float* __restrict__ gcum,
    const float* __restrict__ A, const float* __restrict__ P,
    float* __restrict__ state, float* __restrict__ oc,
    int T, int nchunks, int d_state, int n_k_heads, int n_v_heads, int head_v_dim,
    int conv_stride, int vec_stride, const __half* __restrict__ qk16, int qk16_stride) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    FwdWmmaSmem& sm = *reinterpret_cast<FwdWmmaSmem*>(smem_raw);
    const int hv = blockIdx.y, sl = blockIdx.x, j0 = sl * 16, kh = hv % n_k_heads;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int col = tid >> 3;   // 0..15 (только tid < 128)
    const int sub = tid & 7;    // 0..7

    const int key_dim = d_state * n_k_heads;
    const int v_off = 2 * key_dim + hv * head_v_dim;
    const size_t st_base = static_cast<size_t>(hv) * d_state * head_v_dim;
    for (int i = tid; i < 128 * 16; i += 256) {
        const int r = i >> 4, c = i & 15;
        sm.W_sh[r][c] = state[st_base + static_cast<size_t>(r) * head_v_dim + j0 + c];
    }
    __syncthreads();
    const float rsqrt_S = rsqrtf(static_cast<float>(d_state));

    for (int ch = 0; ch < nchunks; ++ch) {
        const int base = ch * CH;
        const int nt = min(CH, T - base);
        const float sg = gcum[static_cast<size_t>(base + nt - 1) * n_v_heads + hv];
        const float* Ap = A + (static_cast<size_t>(ch) * n_v_heads + hv) * AP_STRIDE;
        const float* Pp = P + (static_cast<size_t>(ch) * n_v_heads + hv) * AP_STRIDE;
        for (int i = tid; i < 128 * 16; i += 256) {
            const int r = i >> 4, c = i & 15;
            sm.W16_col[c][r] = __float2half(sm.W_sh[r][c]);
        }
        {
            const float4* Ap4 = reinterpret_cast<const float4*>(Ap);
            const float4* Pp4 = reinterpret_cast<const float4*>(Pp);
            float4* As4 = reinterpret_cast<float4*>(sm.Ap);
            float4* Ps4 = reinterpret_cast<float4*>(sm.Pp);
            for (int i = tid; i < AP_STRIDE / 4; i += 256) {
                As4[i] = Ap4[i];
                Ps4[i] = Pp4[i];
            }
        }
        if (tid < CH) {
            const float gc = (tid < nt) ? gcum[static_cast<size_t>(base + tid) * n_v_heads + hv] : sg;
            sm.ex[tid][0] = expf(gc);
            sm.ex[tid][1] = expf(sg - gc);
            sm.beta_s[tid] = (tid < nt) ? beta[static_cast<size_t>(base + tid) * n_v_heads + hv] : 0.0f;
        }
        const int cs4 = conv_stride >> 2;
        if (qk16 != nullptr) {
            // fp16 копия q/k: 8 значений (uint4) на чанк по 128 измерениям
#pragma unroll 4
            for (int i = tid; i < nt * 16; i += 256) {
                const int t = i >> 4, j4 = i & 15;
                const size_t rowoff = static_cast<size_t>(base + t) * qk16_stride + kh * d_state + j4 * 8;
                const uint4 qv = *reinterpret_cast<const uint4*>(qk16 + rowoff);
                const uint4 kv = *reinterpret_cast<const uint4*>(qk16 + rowoff + key_dim);
                *reinterpret_cast<uint4*>(&sm.qh[t][j4 * 8]) = qv;
                *reinterpret_cast<uint4*>(&sm.kh[t][j4 * 8]) = kv;
            }
            if (nt < CH) {
                const uint4 z4 = make_uint4(0, 0, 0, 0);
                for (int i = tid + nt * 16; i < CH * 16; i += 256) {
                    const int t = i >> 4, j4 = i & 15;
                    *reinterpret_cast<uint4*>(&sm.qh[t][j4 * 8]) = z4;
                    *reinterpret_cast<uint4*>(&sm.kh[t][j4 * 8]) = z4;
                }
            }
        } else {
            const float4* qb4 = reinterpret_cast<const float4*>(qkv + static_cast<size_t>(kh) * d_state);
            const float4* kb4 = reinterpret_cast<const float4*>(qkv + key_dim + static_cast<size_t>(kh) * d_state);
#pragma unroll 4
            for (int i = tid; i < nt * 32; i += 256) {
                const int t = i >> 5, j4 = i & 31;
                const size_t off4 = static_cast<size_t>(base + t) * cs4 + j4;
                const float4 qv = qb4[off4];
                const float4 kv = kb4[off4];
                uint2 q2, k2;
                __half2 h0 = __floats2half2_rn(qv.x, qv.y), h1 = __floats2half2_rn(qv.z, qv.w);
                q2.x = *reinterpret_cast<const uint32_t*>(&h0);
                q2.y = *reinterpret_cast<const uint32_t*>(&h1);
                h0 = __floats2half2_rn(kv.x, kv.y);
                h1 = __floats2half2_rn(kv.z, kv.w);
                k2.x = *reinterpret_cast<const uint32_t*>(&h0);
                k2.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(&sm.qh[t][j4 * 4]) = q2;
                *reinterpret_cast<uint2*>(&sm.kh[t][j4 * 4]) = k2;
            }
            if (nt < CH) {
                const uint2 z2 = make_uint2(0, 0);
                for (int i = tid + nt * 32; i < CH * 32; i += 256) {
                    const int t = i >> 5, j4 = i & 31;
                    *reinterpret_cast<uint2*>(&sm.qh[t][j4 * 4]) = z2;
                    *reinterpret_cast<uint2*>(&sm.kh[t][j4 * 4]) = z2;
                }
            }
        }
        const float4* vb4 = reinterpret_cast<const float4*>(qkv + v_off + j0);
#pragma unroll 2
        for (int i = tid; i < nt * 4; i += 256) {
            const int t = i >> 2, c4 = i & 3;
            *reinterpret_cast<float4*>(&sm.vs[t][c4 * 4]) = vb4[static_cast<size_t>(base + t) * cs4 + c4];
        }
        if (nt < CH) {
            const float4 z4 = make_float4(0, 0, 0, 0);
            for (int i = tid + nt * 4; i < CH * 4; i += 256) {
                const int t = i >> 2, c4 = i & 3;
                *reinterpret_cast<float4*>(&sm.vs[t][c4 * 4]) = z4;
            }
        }
        __syncthreads();

        // U = [K;Q] @ W_in: U_ROWS/16 M-тайлов по 1 на варп (при CH=16 — варпы 0,1; при CH=32 — все 4)
        {
            constexpr int U_MTILES = (2 * CH) / 16;
            if (warp_id < U_MTILES) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> accU;
                wmma::fill_fragment(accU, 0.0f);
                const int row0 = warp_id * 16;
                const __half* Ab = (row0 < CH) ? (&sm.kh[0][0] + row0 * 136)
                                               : (&sm.qh[0][0] + (row0 - CH) * 136);
                for (int kk = 0; kk < 128; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
                    wmma::load_matrix_sync(aF, Ab + kk, 136);
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bF;
                    wmma::load_matrix_sync(bF, &sm.W16_col[0][0] + kk, 136);
                    wmma::mma_sync(accU, aF, bF, accU);
                }
                wmma::store_matrix_sync(&sm.U[row0][0], accU, 16, wmma::mem_row_major);
            }
        }
        __syncthreads();

        // Solve + выход: 4 группы по 8 токенов (tb), развёрнуто (j=0..7, k=0..7), dreg[k] — delta для s=sub+8k.
        constexpr int TBG = CH / 8;  // групп по 8 токенов (4 при CH=32)
        float dreg[TBG];
#pragma unroll
        for (int k = 0; k < TBG; ++k) dreg[k] = 0.0f;
        auto solve_loop = [&](auto is_full) {
            constexpr bool FULL = decltype(is_full)::value;
#pragma unroll
            for (int tb = 0; tb < TBG; ++tb) {
                const int t0 = tb * 8;
                if (!FULL && t0 >= nt) break;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int t = t0 + j;
                    if (!FULL && t >= nt) break;
                    const float u_t = sm.U[t][col];
                    const float qW_t = sm.U[CH + t][col];
                    const float b = sm.beta_s[t];
                    const float ex0 = sm.ex[t][0];
                    const float v_t = sm.vs[t][col];
                    const int baseA = t * (t - 1) / 2;
                    float part0 = 0.0f, part1 = 0.0f;
#pragma unroll
                    for (int k = 0; k < TBG; ++k) {
                        const bool inc = (k < tb) || (k == tb && sub < j);
                        if (inc) {
                            const float av = -sm.Ap[baseA + sub + 8 * k];
                            if (k & 1) part1 = fmaf(av, dreg[k], part1);
                            else part0 = fmaf(av, dreg[k], part0);
                        }
                    }
                    float part = part0 + part1;
                    part += __shfl_xor_sync(0xffffffffu, part, 1);
                    part += __shfl_xor_sync(0xffffffffu, part, 2);
                    part += __shfl_xor_sync(0xffffffffu, part, 4);
                    const float delta = b * (v_t - ex0 * u_t) + part;
                    if (sub == j) dreg[tb] = delta;
                    if (sub == 0) sm.dlt[t][col] = delta;
                }
            }
        };
        if (tid < 128) {
            if (nt == CH) solve_loop(std::true_type{});
            else solve_loop(std::false_type{});
        }
        __syncthreads();
        // Выход o_t = exp(c_t) qW_t + sum_{s<=t} P[t][s] delta_s (без последовательной зависимости).
        {
            const int ocol = tid & 15;
            const int tgrp = tid >> 4;   // 0..15 (256 потоков)
            for (int t = tgrp; t < nt; t += 16) {
                float op = sm.ex[t][0] * sm.U[CH + t][ocol];
                const int baseP = t * (t + 1) / 2;
                for (int s = 0; s <= t; ++s)
                    op = fmaf(sm.Pp[baseP + s], sm.dlt[s][ocol], op);
                oc[static_cast<size_t>(base + t) * vec_stride + hv * head_v_dim + j0 + ocol] = op * rsqrt_S;
            }
        }

        // Δ_decay (fp16, col-major) + затухание W_sh
        for (int i = tid; i < CH * 16; i += 256) {
            const int s = i >> 4, c = i & 15;
            sm.dlt16_col[c][s] = (s < nt) ? __float2half(sm.dlt[s][c] * sm.ex[s][1]) : __float2half(0.0f);
        }
        const float sg_exp = sm.ex[nt - 1][0];
        for (int i = tid; i < 128 * 16; i += 256) {
            const int r = i >> 4, c = i & 15;
            sm.W_sh[r][c] *= sg_exp;
        }
        __syncthreads();

        // W_out = exp(sigma) W_in + K^T @ Δ_decay (8 варпов по 16 строк)
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> accW;
            const int row0 = warp_id * 16;
            wmma::load_matrix_sync(accW, &sm.W_sh[row0][0], 24, wmma::mem_row_major);
#pragma unroll
            for (int s0 = 0; s0 < CH; s0 += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> aF;
                wmma::load_matrix_sync(aF, &sm.kh[s0][row0], 136);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bF;
                wmma::load_matrix_sync(bF, &sm.dlt16_col[0][s0], 40);
                wmma::mma_sync(accW, aF, bF, accW);
            }
            wmma::store_matrix_sync(&sm.W_sh[row0][0], accW, 24, wmma::mem_row_major);
        }
        __syncthreads();
    }
    for (int i = tid; i < 128 * 16; i += 256) {
        const int r = i >> 4, c = i & 15;
        state[st_base + static_cast<size_t>(r) * head_v_dim + j0 + c] = sm.W_sh[r][c];
    }
}

__global__ void __launch_bounds__(256) conv_qk_f16_kernel(const float* __restrict__ qkv, int qkv_stride,
                                                          __half* __restrict__ dst16, int dst_stride,
                                                          int T, int key_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int chunks_per_row = (2 * key_dim) / 8;
    const int total = T * chunks_per_row;
    if (idx >= total) return;
    const int row = idx / chunks_per_row;
    const int c8 = idx % chunks_per_row;
    const int col = c8 * 8;
    float4 a, b;
    const float* sp = qkv + static_cast<size_t>(row) * qkv_stride + col;
    a = *reinterpret_cast<const float4*>(sp);
    b = *reinterpret_cast<const float4*>(sp + 4);
    uint4 u;
    __half2 h0 = __floats2half2_rn(a.x, a.y), h1 = __floats2half2_rn(a.z, a.w);
    __half2 h2 = __floats2half2_rn(b.x, b.y), h3 = __floats2half2_rn(b.z, b.w);
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    u.z = *reinterpret_cast<const uint32_t*>(&h2);
    u.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(dst16 + static_cast<size_t>(row) * dst_stride + col) = u;
}

}  // namespace

int conv_qk_f16(const float* qkv, int qkv_stride, __half* dst16, int dst_stride,
                int T, int key_dim, cudaStream_t stream) {
    if (T <= 0 || key_dim <= 0) return 0;
    const int total = T * (2 * key_dim) / 8;
    const int blocks = (total + 255) / 256;
    // 8 значений на поток (float4x2 -> uint4)
    conv_qk_f16_kernel<<<blocks, 256, 0, stream>>>(qkv, qkv_stride, dst16, dst_stride, T, key_dim);
    return static_cast<int>(cudaGetLastError());
}

int gdn_chunk_prefill(const float* qkv, const float* beta, const float* gate, float* state, float* oc,
                      int T, int d_state, int n_k_heads, int n_v_heads, int head_v_dim,
                      int conv_stride, int vec_stride, float* gcum, float* A, float* P, cudaStream_t stream,
                      const __half* qk16, int qk16_stride) {
    if (T <= 0) return 0;
    if (d_state != 128 || head_v_dim != 128 || (n_v_heads % n_k_heads) != 0) return -1;
    const int nchunks = (T + CH - 1) / CH;
    const int smem_kkt = 2 * CH * 129 * sizeof(float);
    const int smem_fwd = static_cast<int>(sizeof(FwdWmmaSmem));
    static const bool init = []() {
        cudaFuncSetAttribute(gdn_chunk_kkt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             2 * CH * 129 * static_cast<int>(sizeof(float)));
        cudaFuncSetAttribute(gdn_chunk_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(FwdWmmaSmem)));
        cudaFuncSetAttribute(gdn_chunk_fwd_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)init;
    static const bool gprof = std::getenv("ZEUS_GDN_PROF") != nullptr;
    cudaEvent_t e0, e1, e2, e3;
    if (gprof) { cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3); cudaEventRecord(e0, stream); }
    gdn_chunk_cumsum_kernel<<<dim3(nchunks, n_v_heads), 32, 0, stream>>>(gcum, gate, T, n_v_heads);
    if (gprof) cudaEventRecord(e1, stream);
    if (qk16 != nullptr) {
        gdn_chunk_kkt_tc_kernel<<<dim3(nchunks, n_k_heads), 128, 0, stream>>>(
            A, P, qk16, qk16_stride, beta, gcum, T, d_state, n_k_heads, n_v_heads);
    } else {
        gdn_chunk_kkt_kernel<<<dim3(nchunks, n_k_heads), 256, smem_kkt, stream>>>(
            A, P, qkv, beta, gcum, T, d_state, n_k_heads, n_v_heads, conv_stride);
    }
    if (gprof) cudaEventRecord(e2, stream);
    gdn_chunk_fwd_kernel<<<dim3(8, n_v_heads), 256, smem_fwd, stream>>>(
        qkv, beta, gcum, A, P, state, oc, T, nchunks, d_state, n_k_heads, n_v_heads, head_v_dim,
        conv_stride, vec_stride, qk16, qk16_stride);
    if (gprof) {
        cudaEventRecord(e3, stream);
        cudaEventSynchronize(e3);
        float t1 = 0, t2 = 0, t3 = 0;
        cudaEventElapsedTime(&t1, e0, e1); cudaEventElapsedTime(&t2, e1, e2); cudaEventElapsedTime(&t3, e2, e3);
        static int cnt = 0;
        if (cnt++ < 4) std::fprintf(stderr, "[gdnprof] T=%d nch=%d cumsum=%.3f kkt=%.3f fwd=%.3f ms\n", T, nchunks, t1, t2, t3);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace zeus::cuda::pf
