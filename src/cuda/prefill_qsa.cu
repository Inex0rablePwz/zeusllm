// ZeusLLM — QSA attention для prefill на tensor cores (mma.m16n8k16 + ldmatrix):
//  - DENSE=false: разреженный случай (произвольный список cells токена), блок на (токен, kv-голову),
//    строки M 0..7 — 8 q-голов, 8..15 — нули;
//  - DENSE=true:  плотный каузальный префикс (cells = 0..pos), блок на (2 токена, kv-голову):
//    строки M 0..7 — 8 q-голов первого токена, 8..15 — второго; K/V-тайл 32 ячейки общий,
//    маска по позиции строки (lane < pos_row - tile + 1).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#include "prefill_kernels.cuh"
#include "kvq4.cuh"

namespace zeus::cuda::pf {
namespace {

constexpr int QSA_HD = 256;

__device__ __forceinline__ void mma_tc_16x8x16(float& d0, float& d1, float& d2, float& d3,
                                               uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm_x4_tc(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldm_x2_tc(uint32_t& r0, uint32_t& r1, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldm_x4t_tc(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}

__device__ __forceinline__ void cp_async16_tc(void* smem, const void* gmem, int bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit_tc() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0_tc() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ float warp_max_tc(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum_tc(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

constexpr int TC_NC = 32;
constexpr int TC_STRIDE = 264;  // 256 + 8 (без банк-конфликтов ldmatrix)

struct alignas(16) QsaTcSmem {
    __half qs[16][TC_STRIDE];    // 8448 B: Q [16 строк: 2 токена x 8 голов][256]
    __half ks[TC_NC][TC_STRIDE]; // 16896 B: K-тайл row-major [cell][dim]
    __half vs[TC_NC][TC_STRIDE]; // 16896 B: V-тайл row-major [cell][dim]
    __half P16[16][40];          // 1280 B: P [row][cell] fp16
    float Sh[16][33];            // 2112 B: скоры (row, cell)
    float m_h[16];
    float l_h[16];
    float alpha_h[16];
};

template <bool DENSE>
__global__ void __launch_bounds__(128) qsa_attn_tc_kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ kcache, const __half* __restrict__ vcache,
    const int* __restrict__ cells, const int* __restrict__ ncells,
    float* __restrict__ attn,
    int pos0, int m_base, int n_tok, int n_head, int n_kv, int kv_dim, int q_dim, int max_cells, float scale) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    QsaTcSmem& sm = *reinterpret_cast<QsaTcSmem*>(smem_raw);
    const int kvh = blockIdx.y;
    const int heads_per_kv = n_head / n_kv;   // 8
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;              // 0..7
    const int t4 = (lane & 3) * 2;
    const __half* kbase = kcache + static_cast<size_t>(kvh) * 256;
    const __half* vbase = vcache + static_cast<size_t>(kvh) * 256;

    int tokA = 0, tokB = 0;
    int n_cells_A = 0, n_cells_B = 0;
    bool validB = false;
    const int* cells_m = nullptr;
    if constexpr (DENSE) {
        tokA = blockIdx.x * 2;
        validB = (tokA + 1) < n_tok;
        tokB = validB ? (tokA + 1) : tokA;
        n_cells_A = pos0 + tokA + 1;
        n_cells_B = validB ? (pos0 + tokB + 1) : 0;
    } else {
        const int m = m_base + blockIdx.x;
        tokA = tokB = m;
        cells_m = cells + static_cast<size_t>(m) * max_cells;
        n_cells_A = n_cells_B = ncells[m];
    }
    const int max_cells_total = (n_cells_A > n_cells_B) ? n_cells_A : n_cells_B;

    // Q в shared (fp16)
    for (int i = tid; i < 16 * 64; i += 128) {
        const int row = i >> 6, c4 = i & 63;
        const bool valid = (row < 8) || (DENSE && validB);
        const int tok = (row < 8) ? tokA : tokB;
        uint2 u = make_uint2(0, 0);
        if (valid) {
            const int head = kvh * heads_per_kv + (row & 7);
            const float* qb = q + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * 256;
            const float4 qv = reinterpret_cast<const float4*>(qb)[c4];
            __half2 h0 = __floats2half2_rn(qv.x, qv.y), h1 = __floats2half2_rn(qv.z, qv.w);
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
        }
        *reinterpret_cast<uint2*>(&sm.qs[row][c4 * 4]) = u;
    }
    if (tid < 16) {
        sm.m_h[tid] = -1e30f;
        sm.l_h[tid] = 0.0f;
        sm.alpha_h[tid] = 0.0f;
    }
    if constexpr (!DENSE) {
        const uint4 z4 = make_uint4(0, 0, 0, 0);
        for (int i = tid; i < 8 * 5; i += 128) {
            const int row = 8 + (i / 5);
            *reinterpret_cast<uint4*>(&sm.P16[row][(i % 5) * 8]) = z4;
        }
    }
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[ni][j] = 0.0f;

    const int arow = lane & 15;
    const int acol = ((lane >> 4) & 1) * 8;
    const int krow = (lane & 7);
    const int kcol = ((lane >> 3) & 1) * 8;
    const int vrow_off = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int vcol_off = ((lane >> 4) & 1) * 8;
    uint32_t qreg[16][4];
#pragma unroll
    for (int kk = 0; kk < 256; kk += 16)
        ldm_x4_tc(qreg[kk >> 4][0], qreg[kk >> 4][1], qreg[kk >> 4][2], qreg[kk >> 4][3],
                  &sm.qs[arow][kk + acol]);

    // Предзагрузка K/V следующего тайла в регистры во время счёта текущего.
    uint4 kbuf[8], vbuf[8];
    auto load_tile_regs = [&](int t0, uint4* kb, uint4* vb) {
        const int cnt_t = min(TC_NC, max_cells_total - t0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ci = warp * 8 + j;
            int cell = -1;
            if (ci < cnt_t) {
                if constexpr (DENSE) cell = t0 + ci;
                else cell = cells_m[t0 + ci];
            }
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (cell >= 0) {
                kv = reinterpret_cast<const uint4*>(kbase + static_cast<size_t>(cell) * kv_dim)[lane];
                vv = reinterpret_cast<const uint4*>(vbase + static_cast<size_t>(cell) * kv_dim)[lane];
            }
            kb[j] = kv;
            vb[j] = vv;
        }
    };
    load_tile_regs(0, kbuf, vbuf);
    for (int tile = 0; tile < max_cells_total; tile += TC_NC) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ci = warp * 8 + j;
            *reinterpret_cast<uint4*>(&sm.ks[ci][lane * 8]) = kbuf[j];
            *reinterpret_cast<uint4*>(&sm.vs[ci][lane * 8]) = vbuf[j];
        }
        __syncthreads();
        {
            const int ntile = tile + TC_NC;
            if (ntile < max_cells_total) load_tile_regs(ntile, kbuf, vbuf);
        }

        // QK^T: варп w -> ячейки [w*8 .. w*8+7], 16 строк
        {
            const int wn = warp * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                uint32_t b0, b1;
                const uint32_t* qr = qreg[kk >> 4];
                ldm_x2_tc(b0, b1, &sm.ks[wn + krow][kk + kcol]);
                mma_tc_16x8x16(c0, c1, c2, c3, qr[0], qr[1], qr[2], qr[3], b0, b1);
            }
            sm.Sh[group][wn + t4] = c0;
            sm.Sh[group][wn + t4 + 1] = c1;
            sm.Sh[group + 8][wn + t4] = c2;
            sm.Sh[group + 8][wn + t4 + 1] = c3;
        }
        __syncthreads();

        // softmax
        constexpr int RPB = DENSE ? 4 : 2;
#pragma unroll
        for (int rj = 0; rj < RPB; ++rj) {
            const int r = warp * RPB + rj;
            int lim;
            if constexpr (DENSE) {
                const int nc = (r < 8) ? n_cells_A : n_cells_B;
                lim = nc - tile;
            } else {
                lim = n_cells_A - tile;
            }
            if (lim > TC_NC) lim = TC_NC;
            const float s = (lane < lim) ? sm.Sh[r][lane] * scale : -1e30f;
            const float mx = warp_max_tc(s);
            const float m_old = sm.m_h[r];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = __expf(m_old - m_new);
            const float p = (lane < lim) ? __expf(s - m_new) : 0.0f;
            const float sum = warp_sum_tc(p);
            if (lane == 0) {
                sm.m_h[r] = m_new;
                sm.l_h[r] = sm.l_h[r] * alpha + sum;
                sm.alpha_h[r] = alpha;
            }
            sm.P16[r][lane] = __float2half_rn(p);
        }
        __syncthreads();

        // PV: варп w -> 64 измерений (8 n8-тайлов)
        {
            const float aA = sm.alpha_h[group];
            const float aB = sm.alpha_h[group + 8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                acc[ni][0] *= aA;
                acc[ni][1] *= aA;
                acc[ni][2] *= aB;
                acc[ni][3] *= aB;
            }
            const int dim_base = warp * 64;
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                uint32_t a0, a1, a2, a3;
                ldm_x4_tc(a0, a1, a2, a3, &sm.P16[arow][kk + acol]);
#pragma unroll
                for (int nh = 0; nh < 4; ++nh) {
                    const int vs_row = kk + vrow_off;
                    const int vs_col = dim_base + nh * 16 + vcol_off;
                    uint32_t b0, b1, b2, b3;
                    ldm_x4t_tc(b0, b1, b2, b3, &sm.vs[vs_row][vs_col]);
                    mma_tc_16x8x16(acc[2 * nh][0], acc[2 * nh][1], acc[2 * nh][2], acc[2 * nh][3],
                                   a0, a1, a2, a3, b0, b1);
                    mma_tc_16x8x16(acc[2 * nh + 1][0], acc[2 * nh + 1][1], acc[2 * nh + 1][2], acc[2 * nh + 1][3],
                                   a0, a1, a2, a3, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    // выход: acc / l * sigmoid(gate)
    const int dim_base = warp * 64;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int d = dim_base + ni * 8 + t4;
#pragma unroll
        for (int half = 0; half < (DENSE ? 2 : 1); ++half) {
            if (DENSE && half == 1 && !validB) continue;
            const int r = group + half * 8;
            const int tok = (half == 0) ? tokA : tokB;
            const int head = kvh * heads_per_kv + (r & 7);
            const float inv_l = 1.0f / sm.l_h[r];
            float* out = attn + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * 256;
            const float* gh = gate + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * 256;
            out[d] = acc[ni][half * 2] * inv_l / (1.0f + __expf(-gh[d]));
            out[d + 1] = acc[ni][half * 2 + 1] * inv_l / (1.0f + __expf(-gh[d + 1]));
        }
    }
}

}  // namespace

int qsa_attn_fused(const float* q, const float* gate,
                   const __half* kcache, const __half* vcache,
                   const int* cells, const int* ncells, float* attn,
                   int T, int m_base, int n_head, int n_kv, int hd, int kv_dim, int q_dim, int max_cells,
                   float scale, cudaStream_t stream) {
    if (T <= 0) return 0;
    if (hd != QSA_HD || (n_head % n_kv) != 0 || (n_head / n_kv) != 8) return -1;
    const int smem = static_cast<int>(sizeof(QsaTcSmem));
    static const bool init = [&]() {
        cudaFuncSetAttribute(qsa_attn_tc_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(qsa_attn_tc_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)init;
    qsa_attn_tc_kernel<false><<<dim3(T, n_kv), 128, smem, stream>>>(
        q, gate, kcache, vcache, cells, ncells, attn, 0, m_base, T, n_head, n_kv, kv_dim, q_dim, max_cells, scale);
    return static_cast<int>(cudaGetLastError());
}

int qsa_attn_dense_fused(const float* q, const float* gate,
                         const __half* kcache, const __half* vcache,
                         float* attn, int pos0, int nd,
                         int n_head, int n_kv, int hd, int kv_dim, int q_dim,
                         float scale, cudaStream_t stream) {
    if (nd <= 0) return 0;
    if (hd != QSA_HD || (n_head % n_kv) != 0 || (n_head / n_kv) != 8) return -1;
    const int smem = static_cast<int>(sizeof(QsaTcSmem));
    static const bool init = [&]() {
        cudaFuncSetAttribute(qsa_attn_tc_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(qsa_attn_tc_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)init;
    const int npair = (nd + 1) / 2;
    qsa_attn_tc_kernel<true><<<dim3(npair, n_kv), 128, smem, stream>>>(
        q, gate, kcache, vcache, nullptr, nullptr, attn, pos0, 0, nd, n_head, n_kv, kv_dim, q_dim, 0, scale);
    return static_cast<int>(cudaGetLastError());
}

// ---------- объединённый список cells для пары токенов ----------
__global__ void __launch_bounds__(256) qsa_union_kernel(const int* __restrict__ cells, const int* __restrict__ ncells,
                                                      int m_base, int T, int max_cells,
                                                      uint32_t* __restrict__ uni, int* __restrict__ ucnt,
                                                      int ustride, int max_tok_words) {
    extern __shared__ uint32_t bmp[];   // [2][max_tok_words]
    __shared__ int wcnt[256];
    __shared__ int warp_sums[8];
    const int pair = blockIdx.x;
    const int t = threadIdx.x;
    const int mA = m_base + pair * 2;
    const int mB = mA + 1;
    const int nA = (mA < T) ? ncells[mA] : 0;
    const int nB = (mB < T) ? ncells[mB] : 0;
    const int* cA = cells + static_cast<size_t>(mA) * max_cells;
    const int* cB = cells + static_cast<size_t>(mB < T ? mB : mA) * max_cells;
    uint32_t* ba = bmp;
    uint32_t* bb = bmp + max_tok_words;
    for (int i = t; i < 2 * max_tok_words; i += 256) bmp[i] = 0;
    __syncthreads();
    for (int i = t; i < nA; i += 256) {
        const int c = cA[i];
        atomicOr(&ba[c >> 5], 1u << (c & 31));
    }
    for (int i = t; i < nB; i += 256) {
        const int c = cB[i];
        atomicOr(&bb[c >> 5], 1u << (c & 31));
    }
    __syncthreads();
    // Тайлы по 256 слов: работает для любого max_tok_words (не только <=256).
    int base_cells = 0;
    const int lane = t & 31, wid = t >> 5;
    for (int w0 = 0; w0 < max_tok_words; w0 += 256) {
        const int wi = w0 + t;
        const int cnt = (wi < max_tok_words) ? __popc(ba[wi] | bb[wi]) : 0;
        int v = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += n;
        }
        if (lane == 31) warp_sums[wid] = v;
        __syncthreads();
        if (wid == 0) {
            int wv = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += n;
            }
            if (lane < 8) warp_sums[lane] = wv;
        }
        __syncthreads();
        const int total = warp_sums[7];
        if (wi < max_tok_words) {
            uint32_t u = ba[wi] | bb[wi];
            if (u) {
                const int off = base_cells + (v - cnt) + (wid > 0 ? warp_sums[wid - 1] : 0);
                uint32_t* out = uni + static_cast<size_t>(pair) * ustride;
                int pos = off;
                while (u) {
                    const int b = __ffs(u) - 1;
                    u &= u - 1;
                    const uint32_t mask = ((ba[wi] >> b) & 1u) | (((bb[wi] >> b) & 1u) << 1);
                    out[pos++] = static_cast<uint32_t>(wi * 32 + b) | (mask << 16);
                }
            }
        }
        base_cells += total;
        __syncthreads();
    }
    if (t == 0) ucnt[pair] = base_cells;
}

// ---------- разреженное внимание: 2 токена/блок, общий union-тайл 32 ячейки ----------
__global__ void __launch_bounds__(128) qsa_attn_sparse2_kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ kcache, const __half* __restrict__ vcache,
    const uint32_t* __restrict__ uni, const int* __restrict__ ucnt, float* __restrict__ attn,
    int m_base, int T, int n_head, int n_kv, int kv_dim, int q_dim, int ustride, float scale,
    const uint8_t* __restrict__ kq, const __half* __restrict__ ks,
    const uint8_t* __restrict__ vq, const __half* __restrict__ vs, int kbits) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    QsaTcSmem& sm = *reinterpret_cast<QsaTcSmem*>(smem_raw);
    const int kvh = blockIdx.y;
    const int heads_per_kv = n_head / n_kv;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = (lane & 3) * 2;
    const int pair = blockIdx.x;
    const int tokA = m_base + pair * 2;
    const int tokB = tokA + 1;
    const bool validB = tokB < T;
    const int n_union = ucnt[pair];
    const uint32_t* entries = uni + static_cast<size_t>(pair) * ustride;
    const __half* kbase = kcache + static_cast<size_t>(kvh) * 256;
    const __half* vbase = vcache + static_cast<size_t>(kvh) * 256;

    for (int i = tid; i < 16 * 64; i += 128) {
        const int row = i >> 6, c4 = i & 63;
        const int qq = row >> 3;
        const int tok = (qq == 0) ? tokA : tokB;
        uint2 u = make_uint2(0, 0);
        if (qq == 0 || validB) {
            const int head = kvh * heads_per_kv + (row & 7);
            const float* qb = q + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * 256;
            const float4 qv = reinterpret_cast<const float4*>(qb)[c4];
            __half2 h0 = __floats2half2_rn(qv.x, qv.y), h1 = __floats2half2_rn(qv.z, qv.w);
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
        }
        *reinterpret_cast<uint2*>(&sm.qs[row][c4 * 4]) = u;
    }
    if (tid < 16) {
        sm.m_h[tid] = -1e30f;
        sm.l_h[tid] = 0.0f;
        sm.alpha_h[tid] = 0.0f;
    }
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[ni][j] = 0.0f;

    const int arow = lane & 15;
    const int acol = ((lane >> 4) & 1) * 8;
    const int krow = lane & 7;
    uint32_t qreg[16][4];
#pragma unroll
    for (int kk = 0; kk < 256; kk += 16)
        ldm_x4_tc(qreg[kk >> 4][0], qreg[kk >> 4][1], qreg[kk >> 4][2], qreg[kk >> 4][3],
                  &sm.qs[arow][kk + acol]);
    const int kcol = ((lane >> 3) & 1) * 8;
    const int vrow_off = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int vcol_off = ((lane >> 4) & 1) * 8;

    uint4 kbuf[8], vbuf[8];
    auto load_tile_regs = [&](int t0, uint4* kb, uint4* vb) {
        const int cnt_t = min(TC_NC, n_union - t0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ci = warp * 8 + j;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (ci < cnt_t) {
                const int cell = static_cast<int>(entries[t0 + ci] & 0xFFFFu);
                if (kq != nullptr) {
                    const size_t qrowb = (kbits == 8) ? static_cast<size_t>(kv_dim) : static_cast<size_t>(kv_dim >> 1);
                    const int nblk = kv_dim >> 5;
                    const int blk = kvh * 8 + (lane >> 2);
                    const int within = (lane & 3) * 8;
                    kv = kvq_load8_half(kq + static_cast<size_t>(cell) * qrowb,
                                        ks + static_cast<size_t>(cell) * nblk, kbits, blk, within);
                    vv = kvq_load8_half(vq + static_cast<size_t>(cell) * qrowb,
                                        vs + static_cast<size_t>(cell) * nblk, kbits, blk, within);
                } else {
                    kv = reinterpret_cast<const uint4*>(kbase + static_cast<size_t>(cell) * kv_dim)[lane];
                    vv = reinterpret_cast<const uint4*>(vbase + static_cast<size_t>(cell) * kv_dim)[lane];
                }
            }
            kb[j] = kv;
            vb[j] = vv;
        }
    };
    if (n_union > 0) load_tile_regs(0, kbuf, vbuf);

    for (int tile = 0; tile < n_union; tile += TC_NC) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ci = warp * 8 + j;
            *reinterpret_cast<uint4*>(&sm.ks[ci][lane * 8]) = kbuf[j];
            *reinterpret_cast<uint4*>(&sm.vs[ci][lane * 8]) = vbuf[j];
        }
        __syncthreads();
        {
            const int ntile = tile + TC_NC;
            if (ntile < n_union) load_tile_regs(ntile, kbuf, vbuf);
        }

        {
            const int wn = warp * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                uint32_t b0, b1;
                const uint32_t* qr = qreg[kk >> 4];
                ldm_x2_tc(b0, b1, &sm.ks[wn + krow][kk + kcol]);
                mma_tc_16x8x16(c0, c1, c2, c3, qr[0], qr[1], qr[2], qr[3], b0, b1);
            }
            sm.Sh[group][wn + t4] = c0;
            sm.Sh[group][wn + t4 + 1] = c1;
            sm.Sh[group + 8][wn + t4] = c2;
            sm.Sh[group + 8][wn + t4 + 1] = c3;
        }
        __syncthreads();

#pragma unroll
        for (int rj = 0; rj < 4; ++rj) {
            const int r = warp * 4 + rj;
            const int qq = r >> 3;
            const bool row_valid = (qq == 0) || validB;
            bool ok = false;
            if (row_valid && lane < TC_NC && tile + lane < n_union) {
                const uint32_t e = entries[tile + lane];
                const uint32_t mask = e >> 16;
                ok = (mask & (qq == 0 ? 1u : 2u)) != 0u;
            }
            const float s = ok ? sm.Sh[r][lane] * scale : -1e30f;
            const float mx = warp_max_tc(s);
            const float m_old = sm.m_h[r];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = __expf(m_old - m_new);
            const float p = ok ? __expf(s - m_new) : 0.0f;
            const float sum = warp_sum_tc(p);
            if (lane == 0) {
                sm.m_h[r] = m_new;
                sm.l_h[r] = sm.l_h[r] * alpha + sum;
                sm.alpha_h[r] = alpha;
            }
            sm.P16[r][lane] = __float2half_rn(p);
        }
        __syncthreads();

        {
            const float aA = sm.alpha_h[group];
            const float aB = sm.alpha_h[group + 8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                acc[ni][0] *= aA;
                acc[ni][1] *= aA;
                acc[ni][2] *= aB;
                acc[ni][3] *= aB;
            }
            const int dim_base = warp * 64;
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                uint32_t a0, a1, a2, a3;
                ldm_x4_tc(a0, a1, a2, a3, &sm.P16[arow][kk + acol]);
#pragma unroll
                for (int nh = 0; nh < 4; ++nh) {
                    const int vs_row = kk + vrow_off;
                    const int vs_col = dim_base + nh * 16 + vcol_off;
                    uint32_t b0, b1, b2, b3;
                    ldm_x4t_tc(b0, b1, b2, b3, &sm.vs[vs_row][vs_col]);
                    mma_tc_16x8x16(acc[2 * nh][0], acc[2 * nh][1], acc[2 * nh][2], acc[2 * nh][3],
                                   a0, a1, a2, a3, b0, b1);
                    mma_tc_16x8x16(acc[2 * nh + 1][0], acc[2 * nh + 1][1], acc[2 * nh + 1][2], acc[2 * nh + 1][3],
                                   a0, a1, a2, a3, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    const int dim_base = warp * 64;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int d = dim_base + ni * 8 + t4;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half == 1 && !validB) continue;
            const int r = half * 8 + group;
            const int tok = (half == 0) ? tokA : tokB;
            const int head = kvh * heads_per_kv + (r & 7);
            const float inv_l = 1.0f / sm.l_h[r];
            float* out = attn + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * 256;
            const float* gh = gate + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * 256;
            out[d] = acc[ni][half * 2] * inv_l / (1.0f + expf(-gh[d]));
            out[d + 1] = acc[ni][half * 2 + 1] * inv_l / (1.0f + expf(-gh[d + 1]));
        }
    }
}

// Merge двух отсортированных списков cells (без огромной shared-битовой карты, для больших контекстов).
__global__ void qsa_union_merge_kernel(const int* __restrict__ cells, const int* __restrict__ ncells,
                                       int m_base, int T, int max_cells, uint32_t* __restrict__ uni,
                                       int* __restrict__ ucnt, int ustride) {
    if (threadIdx.x != 0) return;
    const int pair = blockIdx.x;
    const int mA = m_base + pair * 2;
    const int mB = mA + 1;
    const int nA = (mA < T) ? ncells[mA] : 0;
    const int nB = (mB < T) ? ncells[mB] : 0;
    const int* cA = cells + static_cast<size_t>(mA) * max_cells;
    const int* cB = cells + static_cast<size_t>(mB < T ? mB : mA) * max_cells;
    uint32_t* out = uni + static_cast<size_t>(pair) * ustride;
    int i = 0, j = 0, o = 0;
    while (i < nA && j < nB) {
        const int a = cA[i], b = cB[j];
        if (a == b) { out[o++] = static_cast<uint32_t>(a) | (3u << 16); ++i; ++j; }
        else if (a < b) { out[o++] = static_cast<uint32_t>(a) | (1u << 16); ++i; }
        else { out[o++] = static_cast<uint32_t>(b) | (2u << 16); ++j; }
    }
    while (i < nA) out[o++] = static_cast<uint32_t>(cA[i++]) | (1u << 16);
    while (j < nB) out[o++] = static_cast<uint32_t>(cB[j++]) | (2u << 16);
    ucnt[pair] = o;
}

int qsa_union_build(const int* cells, const int* ncells, int m_base, int T, int max_cells,
                    uint32_t* uni, int* ucnt, int ustride, int max_tok_words, cudaStream_t stream) {
    const int nt = T - m_base;
    if (nt <= 0) return 0;
    const int npairs = (nt + 1) / 2;
    // bitmap-union (тайлы 256 слов) с opt-in shared до 96 КБ (контекст до ~384k), дальше — merge списков
    if (max_tok_words > 12000) {
        qsa_union_merge_kernel<<<npairs, 32, 0, stream>>>(cells, ncells, m_base, T, max_cells, uni, ucnt, ustride);
        return static_cast<int>(cudaGetLastError());
    }
    const int smem = 2 * max_tok_words * static_cast<int>(sizeof(uint32_t));
    if (smem > 48 * 1024) {
        static const bool init = [&]() {
            cudaFuncSetAttribute(qsa_union_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            return true;
        }();
        (void)init;
    }
    qsa_union_kernel<<<npairs, 256, smem, stream>>>(cells, ncells, m_base, T, max_cells, uni, ucnt, ustride, max_tok_words);
    return static_cast<int>(cudaGetLastError());
}

int qsa_attn_sparse2(const float* q, const float* gate, const __half* kcache, const __half* vcache,
                     const uint32_t* uni, const int* ucnt, float* attn,
                     int m_base, int T, int n_head, int n_kv, int hd, int kv_dim, int q_dim,
                     int ustride, float scale, cudaStream_t stream,
                     const uint8_t* kq, const __half* ks, const uint8_t* vq, const __half* vs, int kbits) {
    const int nt = T - m_base;
    if (nt <= 0) return 0;
    if (hd != QSA_HD || (n_head % n_kv) != 0 || (n_head / n_kv) != 8) return -1;
    const int smem = static_cast<int>(sizeof(QsaTcSmem));
    static const bool init = [&]() {
        cudaFuncSetAttribute(qsa_attn_sparse2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(qsa_attn_sparse2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)init;
    const int npairs = (nt + 1) / 2;
    qsa_attn_sparse2_kernel<<<dim3(npairs, n_kv), 128, smem, stream>>>(
        q, gate, kcache, vcache, uni, ucnt, attn, m_base, T, n_head, n_kv, kv_dim, q_dim, ustride, scale,
        kq, ks, vq, vs, kbits);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace zeus::cuda::pf
