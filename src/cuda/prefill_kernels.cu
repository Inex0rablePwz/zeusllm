// ZeusLLM — prefill GEMM и grouped MoE для Ampere (sm_86, RTX 3090).
// Плотные и сгруппированные матрицы деквантуются прямо из VRAM-pack в __half плитки в shared,
// умножение — mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32. Без хост-синхронизаций внутри MoE.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <type_traits>

#include "prefill_kernels.cuh"
#include "deq_dev.cuh"

namespace zeus::cuda::pf {

namespace {

constexpr int PAD = 8;

__device__ __forceinline__ void mma_16x8x16(float& d0, float& d1, float& d2, float& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_zero(int& d0, int& d1, int& d2, int& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    int z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}

__device__ __forceinline__ uint32_t h2u(__half2 h) {
    union { __half2 h; uint32_t u; } cvt;
    cvt.h = h;
    return cvt.u;
}
__device__ __forceinline__ void store16_half(__half* dst, const float* v) {
    uint4 a, b;
    a.x = h2u(__floats2half2_rn(v[0], v[1]));
    a.y = h2u(__floats2half2_rn(v[2], v[3]));
    a.z = h2u(__floats2half2_rn(v[4], v[5]));
    a.w = h2u(__floats2half2_rn(v[6], v[7]));
    b.x = h2u(__floats2half2_rn(v[8], v[9]));
    b.y = h2u(__floats2half2_rn(v[10], v[11]));
    b.z = h2u(__floats2half2_rn(v[12], v[13]));
    b.w = h2u(__floats2half2_rn(v[14], v[15]));
    reinterpret_cast<uint4*>(dst)[0] = a;
    reinterpret_cast<uint4*>(dst)[1] = b;
}
__device__ __forceinline__ void pack16_half(const float* v, uint32_t* o) {
    o[0] = h2u(__floats2half2_rn(v[0], v[1]));
    o[1] = h2u(__floats2half2_rn(v[2], v[3]));
    o[2] = h2u(__floats2half2_rn(v[4], v[5]));
    o[3] = h2u(__floats2half2_rn(v[6], v[7]));
    o[4] = h2u(__floats2half2_rn(v[8], v[9]));
    o[5] = h2u(__floats2half2_rn(v[10], v[11]));
    o[6] = h2u(__floats2half2_rn(v[12], v[13]));
    o[7] = h2u(__floats2half2_rn(v[14], v[15]));
}

// BM = 32 / 64 / 128; BN = 64; BK = 64; 256 потоков (8 варпов).
// ldmatrix.x4 для A и W, MMA m16n8k16. Деквант W и загрузка A для следующего k-блока
// выполняются в регистры после MMA текущего блока (асинхронно с tensor pipe) и пишутся в shared
// после барьера — один префетч-буфер, два __syncthreads на k-блок.
template <int BM, int BN, bool GROUPED, uint32_t WTYPE, bool OUT_HALF = false>
__global__ void __launch_bounds__(256) gemm_tc_kernel(
    const uint8_t* __restrict__ w_base, uint32_t type, size_t row_bytes, size_t expert_bytes, int sb_bytes,
    int rows, int cols,
    const __half* __restrict__ X, int x_stride, float* __restrict__ Y, int y_stride, int M_total,
    const int* __restrict__ tile_expert, const int* __restrict__ tile_row0,
    const int* __restrict__ bounds, const int* __restrict__ row_slot, const int* __restrict__ d_num_tiles,
    int k, int x_by_slot) {
    constexpr int BK = 64;
    constexpr int SSTRIDE = BK + PAD;  // 72
    constexpr int KCH = BK / 16;       // 4
    constexpr int THREADS = 256;
    constexpr int WM_WARPS = BM / 16;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WN_IT = (BN / WN_WARPS) / 8;
    constexpr int WN_STRIDE = BN / WN_WARPS;
    constexpr int ALOAD_IT = (BM * KCH + THREADS - 1) / THREADS;

    __shared__ __align__(16) __half sA[BM][SSTRIDE];
    __shared__ __align__(16) __half sW[BN][SSTRIDE];
    __shared__ int s_tok[BM];
    __shared__ int s_dst[BM];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp % WM_WARPS) * 16;
    const int wn = (warp / WM_WARPS) * WN_STRIDE;
    const int group = lane >> 2;
    const int t4 = (lane & 3) * 2;

    int e = 0, row0_g = 0, m0 = 0;
    const uint8_t* w_mat = w_base;
    if constexpr (GROUPED) {
        const int tile = blockIdx.y;
        if (tile >= *d_num_tiles) return;
        e = tile_expert[tile];
        row0_g = tile_row0[tile];
        w_mat = w_base + static_cast<size_t>(e) * expert_bytes;
        const int count_e = bounds[e + 1] - bounds[e];
        const int b0 = bounds[e];
        if (tid < BM) {
            const int gr = row0_g + tid;
            if (gr < count_e) {
                const int s = row_slot[b0 + gr];
                s_tok[tid] = x_by_slot ? s : (s / k);
                s_dst[tid] = s;
            } else {
                s_tok[tid] = -1;
                s_dst[tid] = -1;
            }
        }
    } else {
        m0 = blockIdx.x * BM;
        if (tid < BM) {
            const int m = m0 + tid;
            s_tok[tid] = (m < M_total) ? m : -1;
            s_dst[tid] = (m < M_total) ? m : -1;
        }
    }
    __syncthreads();
    int cnt_tile = 0;
    if constexpr (GROUPED) {
        const int count_e = bounds[e + 1] - bounds[e];
        cnt_tile = count_e - row0_g;
    } else {
        cnt_tile = M_total - m0;
    }
    if (cnt_tile > BM) cnt_tile = BM;

    const int n0 = (GROUPED ? blockIdx.x : blockIdx.y) * BN;
    const int wr_r = tid / KCH;
    const int wr_part = tid % KCH;
    const int wr = n0 + wr_r;
    const uint8_t* wp = (wr < rows) ? (w_mat + static_cast<size_t>(wr) * row_bytes) : nullptr;
    int a_row[ALOAD_IT], a_part[ALOAD_IT];
    const __half* xp[ALOAD_IT];
#pragma unroll
    for (int u = 0; u < ALOAD_IT; ++u) {
        const int idx = tid + u * THREADS;
        a_row[u] = (idx < BM * KCH) ? (idx / KCH) : -1;
        a_part[u] = (idx < BM * KCH) ? (idx % KCH) : 0;
        const int tk = (a_row[u] >= 0) ? s_tok[a_row[u]] : -1;
        xp[u] = (tk >= 0) ? (X + static_cast<size_t>(tk) * x_stride) : nullptr;
    }

    auto stage_w = [&](int off, uint32_t* outw) {
        if constexpr (WTYPE == 21 || WTYPE == 18 || WTYPE == 16 || WTYPE == 17 || WTYPE == 22) {
            if (wp && off + 16 <= cols) {
                int oin = 0;
                const uint8_t* sb = pfdev::sb_ptr_for(WTYPE, wp, off, oin, sb_bytes);
                pfdev::pf_deq16_h2_reg<WTYPE>(sb, oin, outw);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) outw[j] = 0;
            }
        } else {
            float tmp[16];
            if (wp && off < cols) {
                int oin = 0;
                const uint8_t* sb = pfdev::sb_ptr_for(WTYPE == 0xFFFFFFFFu ? type : WTYPE, wp, off, oin, sb_bytes);
                if constexpr (WTYPE == 0xFFFFFFFFu) {
                    pfdev::pf_deq16(type, sb, oin, tmp);
                } else {
                    pfdev::pf_deq16_fast<WTYPE>(sb, oin, tmp);
                }
                if (off + 16 > cols) {
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        if (off + j >= cols) tmp[j] = 0.0f;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) tmp[j] = 0.0f;
            }
            pack16_half(tmp, outw);
        }
    };
    auto stage_a = [&](int k0, uint4* ar) {
#pragma unroll
        for (int u = 0; u < ALOAD_IT; ++u) {
            if (a_row[u] >= 0) {
                const int aoff = k0 + a_part[u] * 16;
                if (xp[u] && aoff + 16 <= cols) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(xp[u] + aoff);
                    ar[2 * u] = x4[0];
                    ar[2 * u + 1] = x4[1];
                } else {
                    ar[2 * u] = make_uint4(0, 0, 0, 0);
                    ar[2 * u + 1] = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };
    auto write_shared = [&](const uint32_t* outw, const uint4* ar) {
        uint4* dw = reinterpret_cast<uint4*>(&sW[wr_r][wr_part * 16]);
        dw[0] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
        dw[1] = make_uint4(outw[4], outw[5], outw[6], outw[7]);
#pragma unroll
        for (int u = 0; u < ALOAD_IT; ++u) {
            if (a_row[u] >= 0) {
                __half* da = &sA[a_row[u]][a_part[u] * 16];
                reinterpret_cast<uint4*>(da)[0] = ar[2 * u];
                reinterpret_cast<uint4*>(da)[1] = ar[2 * u + 1];
            }
        }
    };

    float c[WN_IT][4];
#pragma unroll
    for (int j = 0; j < WN_IT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) c[j][q] = 0.0f;

    uint32_t wreg[8];
    uint4 areg[2 * ALOAD_IT];
    const int nst = cols / BK;
    stage_w(wr_part * 16, wreg);
    stage_a(0, areg);
    write_shared(wreg, areg);
    __syncthreads();

    const int arow = wm + (lane & 15);
    const int acol = ((lane >> 4) & 1) * 8;
    const int brow = wn + (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bcol0 = ((lane >> 3) & 1) * 8;

    for (int st = 0; st < nst; ++st) {
        if (wm < cnt_tile) {
#pragma unroll
            for (int sub = 0; sub < BK / 16; ++sub) {
                const int kk = sub * 16;
                uint32_t a0, a1, a2, a3;
                ldm_x4(a0, a1, a2, a3, &sA[arow][kk + acol]);
                uint32_t b0, b1, b2, b3;
                ldm_x4(b0, b1, b2, b3, &sW[brow][kk + bcol0]);
                if constexpr (WN_IT == 2) {
                    mma_16x8x16(c[0][0], c[0][1], c[0][2], c[0][3], a0, a1, a2, a3, b0, b1);
                    mma_16x8x16(c[1][0], c[1][1], c[1][2], c[1][3], a0, a1, a2, a3, b2, b3);
                } else {
                    uint32_t b4, b5, b6, b7;
                    ldm_x4(b4, b5, b6, b7, &sW[brow + 16][kk + bcol0]);
                    mma_16x8x16(c[0][0], c[0][1], c[0][2], c[0][3], a0, a1, a2, a3, b0, b1);
                    mma_16x8x16(c[1][0], c[1][1], c[1][2], c[1][3], a0, a1, a2, a3, b2, b3);
                    mma_16x8x16(c[2][0], c[2][1], c[2][2], c[2][3], a0, a1, a2, a3, b4, b5);
                    mma_16x8x16(c[3][0], c[3][1], c[3][2], c[3][3], a0, a1, a2, a3, b6, b7);
                }
            }
        }
        if (st + 1 < nst) {
            stage_w((st + 1) * BK + wr_part * 16, wreg);
            stage_a((st + 1) * BK, areg);
        }
        __syncthreads();
        if (st + 1 < nst) {
            write_shared(wreg, areg);
        }
        __syncthreads();
    }

    auto store_pair = [&](int row, int col, float v0, float v1) {
        if constexpr (OUT_HALF) {
            const __half2 h = __floats2half2_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(&reinterpret_cast<__half*>(Y)[static_cast<size_t>(row) * y_stride + col]) =
                *reinterpret_cast<const uint32_t*>(&h);
        } else {
            Y[static_cast<size_t>(row) * y_stride + col] = v0;
            Y[static_cast<size_t>(row) * y_stride + col + 1] = v1;
        }
    };
    auto store_one = [&](int row, int col, float v) {
        if constexpr (OUT_HALF) {
            reinterpret_cast<__half*>(Y)[static_cast<size_t>(row) * y_stride + col] = __float2half_rn(v);
        } else {
            Y[static_cast<size_t>(row) * y_stride + col] = v;
        }
    };
#pragma unroll
    for (int ni = 0; ni < WN_IT; ++ni) {
        const int col = n0 + wn + ni * 8 + t4;
        if (col >= rows) continue;
        const bool has_c1 = (col + 1) < rows;
        if constexpr (!GROUPED) {
            const int r0 = m0 + wm + group;
            const int r1 = r0 + 8;
            if (r0 < M_total) {
                if (has_c1) store_pair(r0, col, c[ni][0], c[ni][1]); else store_one(r0, col, c[ni][0]);
            }
            if (r1 < M_total) {
                if (has_c1) store_pair(r1, col, c[ni][2], c[ni][3]); else store_one(r1, col, c[ni][2]);
            }
        } else {
            const int l0 = wm + group;
            const int l1 = l0 + 8;
            const int d0 = s_dst[l0], d1 = s_dst[l1];
            if (d0 >= 0) {
                if (has_c1) store_pair(d0, col, c[ni][0], c[ni][1]); else store_one(d0, col, c[ni][0]);
            }
            if (d1 >= 0) {
                if (has_c1) store_pair(d1, col, c[ni][2], c[ni][3]); else store_one(d1, col, c[ni][2]);
            }
        }
    }
}

// Заполнение float-таблиц IQ-гридов (один раз при инициализации prefill).
__device__ __forceinline__ uint32_t pack2h_f(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void iq_init_tables_kernel() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 16) {
        uint32_t m = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i & (1 << j)) m |= 0xFFu << (8 * j);
        pfdev::kZeus_swar4[i] = m;
        const uint32_t lo = ((i & 1) ? 0x00008000u : 0u) | ((i & 2) ? 0x80000000u : 0u);
        const uint32_t hi = ((i & 4) ? 0x00008000u : 0u) | ((i & 8) ? 0x80000000u : 0u);
        pfdev::kPf_h_sign4[i] = make_uint2(lo, hi);
    }
    if (i < 256) {
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            w[j] = ((i & (1 << (2 * j))) ? 0x00008000u : 0u) | ((i & (1 << (2 * j + 1))) ? 0x80000000u : 0u);
        pfdev::kPf_h_sign8[i] = make_uint4(w[0], w[1], w[2], w[3]);
        const uint32_t g3 = kZeus_iq3xxs_grid[i];
        pfdev::kPf_h_iq3xxs[i] = make_uint2(
            pack2h_f((float)(g3 & 0xFF), (float)((g3 >> 8) & 0xFF)),
            pack2h_f((float)((g3 >> 16) & 0xFF), (float)((g3 >> 24) & 0xFF)));
        const uint64_t x2 = kZeus_iq2xxs_grid[i];
        pfdev::kPf_h_iq2xxs[i] = make_uint4(
            pack2h_f((float)(x2 & 0xFF), (float)((x2 >> 8) & 0xFF)),
            pack2h_f((float)((x2 >> 16) & 0xFF), (float)((x2 >> 24) & 0xFF)),
            pack2h_f((float)((x2 >> 32) & 0xFF), (float)((x2 >> 40) & 0xFF)),
            pack2h_f((float)((x2 >> 48) & 0xFF), (float)((x2 >> 56) & 0xFF)));
    }
    if (i < 512) {
        const uint32_t g3 = kZeus_iq3s_grid[i];
        pfdev::kPf_h_iq3s[i] = make_uint2(
            pack2h_f((float)(g3 & 0xFF), (float)((g3 >> 8) & 0xFF)),
            pack2h_f((float)((g3 >> 16) & 0xFF), (float)((g3 >> 24) & 0xFF)));
        const uint64_t x2 = kZeus_iq2xs_grid[i];
        pfdev::kPf_h_iq2xs[i] = make_uint4(
            pack2h_f((float)(x2 & 0xFF), (float)((x2 >> 8) & 0xFF)),
            pack2h_f((float)((x2 >> 16) & 0xFF), (float)((x2 >> 24) & 0xFF)),
            pack2h_f((float)((x2 >> 32) & 0xFF), (float)((x2 >> 40) & 0xFF)),
            pack2h_f((float)((x2 >> 48) & 0xFF), (float)((x2 >> 56) & 0xFF)));
    }
    if (i < 1024) {
        const uint64_t x2 = kZeus_iq2s_grid[i];
        pfdev::kPf_h_iq2s[i] = make_uint4(
            pack2h_f((float)(x2 & 0xFF), (float)((x2 >> 8) & 0xFF)),
            pack2h_f((float)((x2 >> 16) & 0xFF), (float)((x2 >> 24) & 0xFF)),
            pack2h_f((float)((x2 >> 32) & 0xFF), (float)((x2 >> 40) & 0xFF)),
            pack2h_f((float)((x2 >> 48) & 0xFF), (float)((x2 >> 56) & 0xFF)));
    }
    if (i < 512) {
        const uint32_t g = kZeus_iq3s_grid[i];
        pfdev::kPf_iq3s_f[i] = make_float4(static_cast<float>(g & 0xFF), static_cast<float>((g >> 8) & 0xFF),
                                    static_cast<float>((g >> 16) & 0xFF), static_cast<float>((g >> 24) & 0xFF));
        const uint64_t x = kZeus_iq2xs_grid[i];
        pfdev::kPf_iq2xs_f0[i] = make_float4(static_cast<float>(x & 0xFF), static_cast<float>((x >> 8) & 0xFF),
                                      static_cast<float>((x >> 16) & 0xFF), static_cast<float>((x >> 24) & 0xFF));
        pfdev::kPf_iq2xs_f1[i] = make_float4(static_cast<float>((x >> 32) & 0xFF), static_cast<float>((x >> 40) & 0xFF),
                                      static_cast<float>((x >> 48) & 0xFF), static_cast<float>((x >> 56) & 0xFF));
    }
    if (i < 256) {
        const uint32_t g = kZeus_iq3xxs_grid[i];
        pfdev::kPf_iq3xxs_f[i] = make_float4(static_cast<float>(g & 0xFF), static_cast<float>((g >> 8) & 0xFF),
                                      static_cast<float>((g >> 16) & 0xFF), static_cast<float>((g >> 24) & 0xFF));
        const uint64_t x = kZeus_iq2xxs_grid[i];
        pfdev::kPf_iq2xxs_f0[i] = make_float4(static_cast<float>(x & 0xFF), static_cast<float>((x >> 8) & 0xFF),
                                       static_cast<float>((x >> 16) & 0xFF), static_cast<float>((x >> 24) & 0xFF));
        pfdev::kPf_iq2xxs_f1[i] = make_float4(static_cast<float>((x >> 32) & 0xFF), static_cast<float>((x >> 40) & 0xFF),
                                       static_cast<float>((x >> 48) & 0xFF), static_cast<float>((x >> 56) & 0xFF));
    }
    if (i < 1024) {
        const uint64_t x = kZeus_iq2s_grid[i];
        pfdev::kPf_iq2s_f0[i] = make_float4(static_cast<float>(x & 0xFF), static_cast<float>((x >> 8) & 0xFF),
                                     static_cast<float>((x >> 16) & 0xFF), static_cast<float>((x >> 24) & 0xFF));
        pfdev::kPf_iq2s_f1[i] = make_float4(static_cast<float>((x >> 32) & 0xFF), static_cast<float>((x >> 40) & 0xFF),
                                     static_cast<float>((x >> 48) & 0xFF), static_cast<float>((x >> 56) & 0xFF));
    }
}

// BM = 32 / 64; BN = 64; BK = 64; 256 потоков (8 варпов), INT8 mma.m16n8k32.
// Активации X — int8 с per-32 масштабом (X8/XS), веса декодируются в int8 SWAR-ом (sW/sWs).
// Масштабы применяются в fp32-аккумулятор после каждого k32-блока.
template <int BM, bool GROUPED, uint32_t WTYPE>
__global__ void __launch_bounds__(256) gemm_i8_kernel(
    const uint8_t* __restrict__ w_base, size_t row_bytes, size_t expert_bytes, int sb_bytes,
    int rows, int cols,
    const int8_t* __restrict__ X, int x_stride, const float* __restrict__ XS, int xs_stride,
    float* __restrict__ Y, int y_stride, int M_total,
    const int* __restrict__ tile_expert, const int* __restrict__ tile_row0,
    const int* __restrict__ bounds, const int* __restrict__ row_slot, const int* __restrict__ d_num_tiles,
    int k, int x_by_slot) {
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int I8STRIDE = BK + 16;  // 80 Б: 16-байтные чанки без банк-конфликтов в ldmatrix
    constexpr int KCH = BK / 16;       // 4 чанка по 16 байт (16 значений)
    constexpr int THREADS = 256;
    constexpr int WM_WARPS = BM / 16;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WN_IT = (BN / WN_WARPS) / 8;
    constexpr int WN_STRIDE = BN / WN_WARPS;
    constexpr int ALOAD_IT = (BM * KCH + THREADS - 1) / THREADS;

    __shared__ __align__(16) int8_t sA[BM][I8STRIDE];
    __shared__ __align__(16) int8_t sW[BN][I8STRIDE];
    __shared__ float sXs[BM][4];
    __shared__ float sWs[BN][4];
    __shared__ int s_tok[BM];
    __shared__ int s_dst[BM];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp % WM_WARPS) * 16;
    const int wn = (warp / WM_WARPS) * WN_STRIDE;
    const int group = lane >> 2;
    const int t4 = (lane & 3) * 2;

    int e = 0, row0_g = 0, m0 = 0;
    const uint8_t* w_mat = w_base;
    if constexpr (GROUPED) {
        const int tile = blockIdx.y;
        if (tile >= *d_num_tiles) return;
        e = tile_expert[tile];
        row0_g = tile_row0[tile];
        w_mat = w_base + static_cast<size_t>(e) * expert_bytes;
        const int count_e = bounds[e + 1] - bounds[e];
        const int b0 = bounds[e];
        if (tid < BM) {
            const int gr = row0_g + tid;
            if (gr < count_e) {
                const int s = row_slot[b0 + gr];
                s_tok[tid] = x_by_slot ? s : (s / k);
                s_dst[tid] = s;
            } else {
                s_tok[tid] = -1;
                s_dst[tid] = -1;
            }
        }
    } else {
        m0 = blockIdx.x * BM;
        if (tid < BM) {
            const int m = m0 + tid;
            s_tok[tid] = (m < M_total) ? m : -1;
            s_dst[tid] = (m < M_total) ? m : -1;
        }
    }
    __syncthreads();
    int cnt_tile = 0;
    if constexpr (GROUPED) {
        const int count_e = bounds[e + 1] - bounds[e];
        cnt_tile = count_e - row0_g;
    } else {
        cnt_tile = M_total - m0;
    }
    if (cnt_tile > BM) cnt_tile = BM;

    const int n0 = (GROUPED ? blockIdx.x : blockIdx.y) * BN;
    const int wr_r = tid / KCH;
    const int wr_part = tid % KCH;
    const int wr = n0 + wr_r;
    const uint8_t* wp = (wr < rows) ? (w_mat + static_cast<size_t>(wr) * row_bytes) : nullptr;
    int a_row[ALOAD_IT], a_part[ALOAD_IT];
    const int8_t* xp[ALOAD_IT];
    const float* xsp[ALOAD_IT];
#pragma unroll
    for (int u = 0; u < ALOAD_IT; ++u) {
        const int idx = tid + u * THREADS;
        a_row[u] = (idx < BM * KCH) ? (idx / KCH) : -1;
        a_part[u] = (idx < BM * KCH) ? (idx % KCH) : 0;
        const int tk = (a_row[u] >= 0) ? s_tok[a_row[u]] : -1;
        xp[u] = (tk >= 0) ? (X + static_cast<size_t>(tk) * x_stride) : nullptr;
        xsp[u] = (tk >= 0) ? (XS + static_cast<size_t>(tk) * xs_stride) : nullptr;
    }

    auto stage_w = [&](int off, uint32_t* outw, float& sc) {
        if (wp && off + 16 <= cols) {
            int oin = 0;
            const uint8_t* sb = pfdev::sb_ptr_for(WTYPE, wp, off, oin, sb_bytes);
            pfdev::pf_deq16_i8<WTYPE>(sb, oin, outw, sc);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) outw[j] = 0;
            sc = 0.0f;
        }
    };
    auto stage_a = [&](int k0, uint4* ar, float* asc) {
#pragma unroll
        for (int u = 0; u < ALOAD_IT; ++u) {
            if (a_row[u] >= 0) {
                const int aoff = k0 + a_part[u] * 16;
                if (xp[u] && aoff + 16 <= cols) {
                    ar[u] = *reinterpret_cast<const uint4*>(xp[u] + aoff);
                } else {
                    ar[u] = make_uint4(0, 0, 0, 0);
                }
                asc[u] = xsp[u] ? xsp[u][aoff >> 5] : 0.0f;
            }
        }
    };
    auto write_shared = [&](const uint32_t* outw, float sc, const uint4* ar, const float* asc) {
        *reinterpret_cast<uint4*>(&sW[wr_r][wr_part * 16]) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
        sWs[wr_r][wr_part] = sc;
#pragma unroll
        for (int u = 0; u < ALOAD_IT; ++u) {
            if (a_row[u] >= 0) {
                *reinterpret_cast<uint4*>(&sA[a_row[u]][a_part[u] * 16]) = ar[u];
                sXs[a_row[u]][a_part[u]] = asc[u];
            }
        }
    };

    float cf[WN_IT][4];
#pragma unroll
    for (int j = 0; j < WN_IT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) cf[j][q] = 0.0f;

    uint32_t wreg[4];
    float wsc = 0.0f;
    uint4 areg[ALOAD_IT];
    float asc[ALOAD_IT];
    const int nst = cols / BK;
    stage_w(wr_part * 16, wreg, wsc);
    stage_a(0, areg, asc);
    write_shared(wreg, wsc, areg, asc);
    __syncthreads();

    const int arow = wm + (lane & 15);
    const int acol_lo = ((lane >> 4) & 1) * 16;
    const int brow = wn + (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bcol_lo = ((lane >> 3) & 1) * 16;

    for (int st = 0; st < nst; ++st) {
        if (wm < cnt_tile) {
            constexpr bool PER16 = (WTYPE == 17 || WTYPE == 22);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kb = sub * 32;
                uint32_t a0, a1, a2, a3;
                ldm_x4(a0, a1, a2, a3, &sA[arow][kb + acol_lo]);
                uint32_t b0, b1, b2, b3;
                ldm_x4(b0, b1, b2, b3, &sW[brow][kb + bcol_lo]);
                uint32_t b4 = 0, b5 = 0, b6 = 0, b7 = 0;
                if constexpr (WN_IT == 4) {
                    ldm_x4(b4, b5, b6, b7, &sW[brow + 16][kb + bcol_lo]);
                }
                const int kb_lo = 2 * sub, kb_hi = 2 * sub + 1;
                auto acc_ni = [&](int ni, uint32_t bb0, uint32_t bb1, const float* xs_hi,
                                  const float* ws_hi) {
                    const int lc = wn + ni * 8 + t4;
                    int ci[4];
                    if constexpr (PER16) {
                        mma_s8_zero(ci[0], ci[1], ci[2], ci[3], a0, a1, 0u, 0u, bb0, bb1);
                        const float y0 = sXs[wm + group][kb_lo], y1 = sXs[wm + group + 8][kb_lo];
                        const float w0 = sWs[lc][kb_lo], w1 = sWs[lc + 1][kb_lo];
                        cf[ni][0] = fmaf(static_cast<float>(ci[0]), y0 * w0, cf[ni][0]);
                        cf[ni][1] = fmaf(static_cast<float>(ci[1]), y0 * w1, cf[ni][1]);
                        cf[ni][2] = fmaf(static_cast<float>(ci[2]), y1 * w0, cf[ni][2]);
                        cf[ni][3] = fmaf(static_cast<float>(ci[3]), y1 * w1, cf[ni][3]);
                        mma_s8_zero(ci[0], ci[1], ci[2], ci[3], 0u, 0u, a2, a3, bb0, bb1);
                        const float z0 = sXs[wm + group][kb_hi], z1 = sXs[wm + group + 8][kb_hi];
                        const float v0 = sWs[lc][kb_hi], v1 = sWs[lc + 1][kb_hi];
                        cf[ni][0] = fmaf(static_cast<float>(ci[0]), z0 * v0, cf[ni][0]);
                        cf[ni][1] = fmaf(static_cast<float>(ci[1]), z0 * v1, cf[ni][1]);
                        cf[ni][2] = fmaf(static_cast<float>(ci[2]), z1 * v0, cf[ni][2]);
                        cf[ni][3] = fmaf(static_cast<float>(ci[3]), z1 * v1, cf[ni][3]);
                    } else {
                        mma_s8_zero(ci[0], ci[1], ci[2], ci[3], a0, a1, a2, a3, bb0, bb1);
                        const float y0 = sXs[wm + group][kb_lo], y1 = sXs[wm + group + 8][kb_lo];
                        const float w0 = sWs[lc][kb_lo], w1 = sWs[lc + 1][kb_lo];
                        cf[ni][0] = fmaf(static_cast<float>(ci[0]), y0 * w0, cf[ni][0]);
                        cf[ni][1] = fmaf(static_cast<float>(ci[1]), y0 * w1, cf[ni][1]);
                        cf[ni][2] = fmaf(static_cast<float>(ci[2]), y1 * w0, cf[ni][2]);
                        cf[ni][3] = fmaf(static_cast<float>(ci[3]), y1 * w1, cf[ni][3]);
                    }
                };
                if constexpr (WN_IT == 2) {
                    acc_ni(0, b0, b1, nullptr, nullptr);
                    acc_ni(1, b2, b3, nullptr, nullptr);
                } else {
                    acc_ni(0, b0, b1, nullptr, nullptr);
                    acc_ni(1, b2, b3, nullptr, nullptr);
                    acc_ni(2, b4, b5, nullptr, nullptr);
                    acc_ni(3, b6, b7, nullptr, nullptr);
                }
            }
        }
        if (st + 1 < nst) {
            stage_w((st + 1) * BK + wr_part * 16, wreg, wsc);
            stage_a((st + 1) * BK, areg, asc);
        }
        __syncthreads();
        if (st + 1 < nst) {
            write_shared(wreg, wsc, areg, asc);
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < WN_IT; ++ni) {
        const int col = n0 + wn + ni * 8 + t4;
        if (col >= rows) continue;
        const bool has_c1 = (col + 1) < rows;
        if constexpr (!GROUPED) {
            const int r0 = m0 + wm + group;
            const int r1 = r0 + 8;
            if (r0 < M_total) {
                Y[static_cast<size_t>(r0) * y_stride + col] = cf[ni][0];
                if (has_c1) Y[static_cast<size_t>(r0) * y_stride + col + 1] = cf[ni][1];
            }
            if (r1 < M_total) {
                Y[static_cast<size_t>(r1) * y_stride + col] = cf[ni][2];
                if (has_c1) Y[static_cast<size_t>(r1) * y_stride + col + 1] = cf[ni][3];
            }
        } else {
            const int l0 = wm + group;
            const int l1 = l0 + 8;
            const int d0 = s_dst[l0], d1 = s_dst[l1];
            if (d0 >= 0) {
                Y[static_cast<size_t>(d0) * y_stride + col] = cf[ni][0];
                if (has_c1) Y[static_cast<size_t>(d0) * y_stride + col + 1] = cf[ni][1];
            }
            if (d1 >= 0) {
                Y[static_cast<size_t>(d1) * y_stride + col] = cf[ni][2];
                if (has_c1) Y[static_cast<size_t>(d1) * y_stride + col + 1] = cf[ni][3];
            }
        }
    }
}

// Квантизация fp16 -> int8 с per-32 симметричным масштабом (amax/127, rintf).
__global__ void quant_i8_per32_kernel(const __half* __restrict__ x, int x_stride,
                                      int8_t* __restrict__ q, int q_stride,
                                      float* __restrict__ sc, int s_stride, int rows, int cols) {
    const int row = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + warp;
    if (blk * 32 >= cols) return;
    const int col = blk * 32 + lane;
    const float v = __half2float(x[static_cast<size_t>(row) * x_stride + col]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oth = __shfl_xor_sync(0xffffffffu, amax, o);
        if (oth > amax) amax = oth;
    }
    const float scv = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float qq = rintf(v / scv);
    qq = fminf(127.0f, fmaxf(-127.0f, qq));
    q[static_cast<size_t>(row) * q_stride + col] = static_cast<int8_t>(qq);
    if (lane == 0) sc[static_cast<size_t>(row) * s_stride + blk] = scv;
}

int sb_bytes_host(uint32_t type) {
    switch (type) {
        case 8: return 34;
        case 12: return 144;
        case 13: return 176;
        case 14: return 224;
        case 16: return 66;
        case 17: return 74;
        case 18: return 98;
        case 21: return 112;
        case 22: return 82;
        case 23: return 136;
        case 29: return 56;
        default: return 0;
    }
}

template <int BM, int BN, bool GROUPED, uint32_t WTYPE, bool OUT_HALF = false>
int launch_typed(const MatDesc& W, const __half* X, int x_stride, float* Y, int y_stride,
                 int T, int k, int x_by_slot, int n_exp, const GroupBufs* gb, cudaStream_t stream) {
    const int n_tiles_m = (T + BM - 1) / BM;
    const int n_tiles_n = (W.rows + BN - 1) / BN;
    if (n_tiles_n <= 0) return 0;
    dim3 grid;
    if constexpr (GROUPED) {
        const int max_blocks_m = T * k / BM + n_exp;
        if (max_blocks_m > gb->max_tiles) return -10;
        grid = dim3(n_tiles_n, max_blocks_m);
    } else {
        grid = dim3(n_tiles_m, n_tiles_n);
    }
    static const bool carve = []() {
        const char* cvenv = std::getenv("ZEUS_PF_CARVEOUT");
        const int cv = cvenv ? std::atoi(cvenv) : 50;
        cudaFuncSetAttribute(gemm_tc_kernel<BM, BN, GROUPED, WTYPE, OUT_HALF>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, cv);
        if (std::getenv("ZEUS_PF_OCC")) {
            int nb = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemm_tc_kernel<BM, BN, GROUPED, WTYPE, OUT_HALF>, 256, 0);
            cudaFuncAttributes fa;
            cudaFuncGetAttributes(&fa, gemm_tc_kernel<BM, BN, GROUPED, WTYPE, OUT_HALF>);
            std::fprintf(stderr, "[occ] BM=%d BN=%d G=%d type=%u blocks/SM=%d regs=%d smem=%zu\n",
                         BM, BN, (int)GROUPED, (unsigned)WTYPE, nb, fa.numRegs, fa.sharedSizeBytes);
        }
        return true;
    }();
    (void)carve;
    const uint8_t* wb = static_cast<const uint8_t*>(W.p);
    gemm_tc_kernel<BM, BN, GROUPED, WTYPE, OUT_HALF><<<grid, 256, 0, stream>>>(
        wb, W.type, W.row_bytes, W.expert_bytes, sb_bytes_host(W.type), W.rows, W.cols,
        X, x_stride, Y, y_stride, T,
        GROUPED ? gb->tile_expert : nullptr, GROUPED ? gb->tile_row0 : nullptr,
        GROUPED ? gb->bounds : nullptr, GROUPED ? gb->row_slot : nullptr,
        GROUPED ? gb->num_tiles : nullptr, k, x_by_slot);
    return static_cast<int>(cudaGetLastError());
}

template <int BM, bool GROUPED, bool OUT_HALF = false>
int launch_grouped_or_dense(const MatDesc& W, const __half* X, int x_stride, float* Y, int y_stride,
                            int T, int k, int x_by_slot, int n_exp, const GroupBufs* gb, cudaStream_t stream) {
    constexpr int BN = 64;
    if constexpr (!GROUPED) {
        return launch_typed<BM, BN, false, 0xFFFFFFFFu, false>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
    } else {
        switch (W.type) {
            case 0:  return launch_typed<BM, BN, true, 0, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 30: return launch_typed<BM, BN, true, 30, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 8:  return launch_typed<BM, BN, true, 8, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 12: return launch_typed<BM, BN, true, 12, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 13: return launch_typed<BM, BN, true, 13, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 14: return launch_typed<BM, BN, true, 14, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 16: return launch_typed<BM, BN, true, 16, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 17: return launch_typed<BM, BN, true, 17, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 18: return launch_typed<BM, BN, true, 18, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 21: return launch_typed<BM, BN, true, 21, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 22: return launch_typed<BM, BN, true, 22, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 23: return launch_typed<BM, BN, true, 23, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            case 29: return launch_typed<BM, BN, true, 29, OUT_HALF>(W, X, x_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
            default: return -2;
        }
    }
}

template <int BM, bool GROUPED, uint32_t WTYPE>
int launch_i8_typed(const MatDesc& W, const int8_t* X8, int xs_stride_elems, const float* XS, int xs_stride,
                    float* Y, int y_stride, int T, int k, int x_by_slot, int n_exp, const GroupBufs* gb,
                    cudaStream_t stream) {
    constexpr int BN = 64;
    const int n_tiles_m = (T + BM - 1) / BM;
    const int n_tiles_n = (W.rows + BN - 1) / BN;
    if (n_tiles_n <= 0) return 0;
    dim3 grid;
    if constexpr (GROUPED) {
        const int max_blocks_m = T * k / BM + n_exp;
        if (max_blocks_m > gb->max_tiles) return -10;
        grid = dim3(n_tiles_n, max_blocks_m);
    } else {
        grid = dim3(n_tiles_m, n_tiles_n);
    }
    static const bool occ = []() {
        if (std::getenv("ZEUS_PF_OCC")) {
            int nb = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemm_i8_kernel<BM, GROUPED, WTYPE>, 256, 0);
            cudaFuncAttributes fa;
            cudaFuncGetAttributes(&fa, gemm_i8_kernel<BM, GROUPED, WTYPE>);
            std::fprintf(stderr, "[occ-i8] BM=%d G=%d type=%u blocks/SM=%d regs=%d smem=%zu\n",
                         BM, (int)GROUPED, (unsigned)WTYPE, nb, fa.numRegs, fa.sharedSizeBytes);
        }
        return true;
    }();
    (void)occ;
    const uint8_t* wb = static_cast<const uint8_t*>(W.p);
    gemm_i8_kernel<BM, GROUPED, WTYPE><<<grid, 256, 0, stream>>>(
        wb, W.row_bytes, W.expert_bytes, sb_bytes_host(W.type), W.rows, W.cols,
        X8, xs_stride_elems, XS, xs_stride, Y, y_stride, T,
        GROUPED ? gb->tile_expert : nullptr, GROUPED ? gb->tile_row0 : nullptr,
        GROUPED ? gb->bounds : nullptr, GROUPED ? gb->row_slot : nullptr,
        GROUPED ? gb->num_tiles : nullptr, k, x_by_slot);
    return static_cast<int>(cudaGetLastError());
}

template <int BM>
int launch_i8(const MatDesc& W, const int8_t* X8, int x_stride, const float* XS, int xs_stride,
              float* Y, int y_stride, int T, int k, int x_by_slot, int n_exp, const GroupBufs* gb, cudaStream_t stream) {
    switch (W.type) {
        case 16: return launch_i8_typed<BM, true, 16>(W, X8, x_stride, XS, xs_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
        case 17: return launch_i8_typed<BM, true, 17>(W, X8, x_stride, XS, xs_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
        case 18: return launch_i8_typed<BM, true, 18>(W, X8, x_stride, XS, xs_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
        case 21: return launch_i8_typed<BM, true, 21>(W, X8, x_stride, XS, xs_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
        case 22: return launch_i8_typed<BM, true, 22>(W, X8, x_stride, XS, xs_stride, Y, y_stride, T, k, x_by_slot, n_exp, gb, stream);
        default: return -2;
    }
}

__global__ void group_build_kernel(const int* __restrict__ ids, int n_tok_k, int n_exp, int bm, int max_tiles,
                                   int* __restrict__ num_tiles, int* __restrict__ bounds, int* __restrict__ cursor,
                                   int* __restrict__ tile_expert, int* __restrict__ tile_row0) {
    __shared__ int s_cnt[256];
    const int t = threadIdx.x;
    if (t < 256) s_cnt[t] = 0;
    if (t == 0) *num_tiles = 0;
    __syncthreads();
    for (int i = t; i < n_tok_k; i += blockDim.x) {
        const int e = ids[i];
        if (e >= 0 && e < n_exp) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (t == 0) {
        int acc = 0;
        for (int e = 0; e < n_exp; ++e) {
            bounds[e] = acc;
            cursor[e] = acc;
            acc += s_cnt[e];
        }
        bounds[n_exp] = acc;
    }
    __syncthreads();
    if (t < n_exp) {
        const int cnt = s_cnt[t];
        const int nt = (cnt + bm - 1) / bm;
        if (nt > 0) {
            const int base = atomicAdd(num_tiles, nt);
            for (int j = 0; j < nt; ++j) {
                if (base + j < max_tiles) {
                    tile_expert[base + j] = t;
                    tile_row0[base + j] = j * bm;
                }
            }
        }
    }
}

__global__ void group_scatter_kernel(const int* __restrict__ ids, int n_tok_k, int n_exp,
                                     int* __restrict__ cursor, int* __restrict__ row_slot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tok_k) return;
    const int e = ids[i];
    if (e < 0 || e >= n_exp) return;
    const int pos = atomicAdd(&cursor[e], 1);
    row_slot[pos] = i;
}

__device__ __forceinline__ float siluf_dev(float x) { return x / (1.0f + expf(-x)); }

__global__ void emu_qdq32_kernel(const __half* __restrict__ x, __half* __restrict__ y, int rows, int stride) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= rows || lane >= 32) return;
    const int col = blk * 32 + lane;
    float v = __half2float(x[static_cast<size_t>(row) * stride + col]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oth = __shfl_xor_sync(0xffffffffu, amax, o);
        if (oth > amax) amax = oth;
    }
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float q = rintf(v / sc);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    y[static_cast<size_t>(row) * stride + col] = __float2half_rn(q * sc);
}

__global__ void silu_mul_v_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                  float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf_dev(g[i]) * u[i];
}

__global__ void silu_mul_v_to_half_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                          __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(siluf_dev(g[i]) * u[i]);
}

__global__ void moe_wsum_v_kernel(const float* __restrict__ de, const float* __restrict__ w,
                                  float* __restrict__ out, int k, int ne) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    float s = 0.0f;
    for (int j = 0; j < k; ++j) s += w[m * k + j] * de[static_cast<size_t>(m * k + j) * ne + i];
    out[static_cast<size_t>(m) * ne + i] = s;
}
__global__ void moe_wsum_v_half_kernel(const __half* __restrict__ de, const float* __restrict__ w,
                                  float* __restrict__ out, int k, int ne) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    float s = 0.0f;
    for (int j = 0; j < k; ++j) s += w[m * k + j] * __half2float(de[static_cast<size_t>(m * k + j) * ne + i]);
    out[static_cast<size_t>(m) * ne + i] = s;
}


// Конверсия fp32 -> fp16 при записи в позицию chunk: dst16[(pos0+m)*n + i] = half(src[m*n+i]).
__global__ void store_pos_f16_kernel(__half* __restrict__ dst, const float* __restrict__ src,
                                     const int* __restrict__ posdev, int n) {
    const int pos0 = posdev[0];
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[static_cast<size_t>(pos0 + m) * n + i] = __float2half_rn(src[static_cast<size_t>(m) * n + i]);
}

// ---------- GDN depthwise causal conv: тайл T×C (TB=8, C=128), 256 потоков ----------
constexpr int CONV_TB = 8;
constexpr int CONV_CT = 128;

__global__ void gdn_conv_tiled_kernel(const float* __restrict__ qkv, const float* __restrict__ cw,
                                      const float* __restrict__ state, float* __restrict__ out,
                                      int T, int conv_dim, int qkv_stride, int K) {
    __shared__ float tile[CONV_TB + 7][CONV_CT];
    const int c0 = blockIdx.x * CONV_CT;
    const int t0 = blockIdx.y * CONV_TB;
    const int tid = threadIdx.x;
    const int rows = min(CONV_TB + K - 1, CONV_TB + 7);
    for (int i = tid; i < rows * CONV_CT; i += 256) {
        const int r = i / CONV_CT, cc = i % CONV_CT;
        const int t_abs = t0 + r - (K - 1);
        const int c = c0 + cc;
        float v = 0.0f;
        if (c < conv_dim) {
            if (t_abs >= 0 && t_abs < T) v = qkv[static_cast<size_t>(t_abs) * qkv_stride + c];
            else if (t_abs < 0) v = state[static_cast<size_t>(c) * (K - 1) + (t_abs + (K - 1))];
        }
        tile[r][cc] = v;
    }
    __syncthreads();
    for (int i = tid; i < CONV_TB * CONV_CT; i += 256) {
        const int tt = i / CONV_CT, cc = i % CONV_CT;
        const int t = t0 + tt;
        const int c = c0 + cc;
        if (t >= T || c >= conv_dim) continue;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += cw[static_cast<size_t>(c) * K + k] * tile[tt + k][cc];
        out[static_cast<size_t>(t) * conv_dim + c] = siluf_dev(acc);
    }
}

__global__ void gdn_conv_state_kernel(const float* __restrict__ qkv, float* __restrict__ state,
                                      int T, int conv_dim, int qkv_stride, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float* hist = state + static_cast<size_t>(c) * (K - 1);
    float tmp[8];
    for (int r = 0; r < K - 1; ++r) {
        const int t_abs = T - (K - 1) + r;
        tmp[r] = (t_abs >= 0) ? qkv[static_cast<size_t>(t_abs) * qkv_stride + c] : hist[t_abs + (K - 1)];
    }
    for (int r = 0; r < K - 1; ++r) hist[r] = tmp[r];
}

// ---------- индексер-пулы: параллельно по пулам (pc = pc0 + blockIdx.x) ----------
__global__ void __launch_bounds__(128) pool_update_par_kernel(const float* __restrict__ raw,
                                                              const float* __restrict__ knorm_w,
                                                              float* __restrict__ pool, int pc0, int ratio,
                                                              int idx_dim, float eps, int n_rot, float freq_base,
                                                              int ring_cap) {
    __shared__ float sh[32];
    const int pc = pc0 + blockIdx.x;
    const int i = threadIdx.x;
    const int start = pc * ratio;
    float avg = 0.0f;
    for (int t = 0; t < ratio; ++t) avg += raw[static_cast<size_t>((start + t) % ring_cap) * idx_dim + i];
    avg /= static_cast<float>(ratio);
    float ss = avg * avg;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    const int lane = i & 31, wid = i >> 5;
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (i == 0) {
        float tot = 0.0f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) tot += sh[w];
        sh[0] = tot;
    }
    __syncthreads();
    const float sc = rsqrtf(sh[0] / static_cast<float>(idx_dim) + eps);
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

}  // namespace

void iq_init_tables(cudaStream_t stream) {
    iq_init_tables_kernel<<<4, 256, 0, stream>>>();
}

int store_pos_f16(__half* dst, const float* src, const int* posdev, int M, int n, cudaStream_t stream) {
    if (M <= 0 || n <= 0) return 0;
    store_pos_f16_kernel<<<dim3((n + 255) / 256, M), 256, 0, stream>>>(dst, src, posdev, n);
    return static_cast<int>(cudaGetLastError());
}

int pool_update_prefill(const float* raw, const float* knorm_w, float* pool, int pos0, int T, int ratio,
                        int idx_dim, float eps, int n_rot, float freq_base, int ring_cap, cudaStream_t stream) {
    if (T <= 0 || idx_dim <= 0) return 0;
    int pc_lo = (pos0 + ratio) / ratio - 1;
    if (pc_lo < 0) pc_lo = 0;
    const int pc_hi = (pos0 + T) / ratio - 1;
    if (pc_hi < pc_lo) return 0;
    const int n = pc_hi - pc_lo + 1;
    if (ring_cap <= 0) ring_cap = 1 << 30;
    pool_update_par_kernel<<<n, idx_dim, 0, stream>>>(raw, knorm_w, pool, pc_lo, ratio, idx_dim, eps, n_rot, freq_base,
                                                      ring_cap);
    return static_cast<int>(cudaGetLastError());
}

int gdn_conv_prefill(const float* qkv, const float* cw, float* state, float* out,
                     int T, int conv_dim, int qkv_stride, int K, cudaStream_t stream) {
    if (T <= 0 || conv_dim <= 0) return 0;
    if (K <= 1 || K > 8) return -1;
    gdn_conv_tiled_kernel<<<dim3((conv_dim + CONV_CT - 1) / CONV_CT, (T + CONV_TB - 1) / CONV_TB), 256, 0, stream>>>(
        qkv, cw, state, out, T, conv_dim, qkv_stride, K);
    gdn_conv_state_kernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(qkv, state, T, conv_dim, qkv_stride, K);
    return static_cast<int>(cudaGetLastError());
}

int gemm(const MatDesc& W, const __half* X, int x_stride, float* Y, int y_stride, int T, cudaStream_t stream) {
    if (T <= 0 || W.rows <= 0) return 0;
    if (W.cols % 64 != 0) return -1;
    if (W.type != 0 && W.type != 30 && sb_bytes_host(W.type) == 0) return -2;
    return launch_grouped_or_dense<64, false>(W, X, x_stride, Y, y_stride, T, 1, 0, 0, nullptr, stream);
}

int moe(const MatDesc& gate, const MatDesc& up, const MatDesc& down,
        const __half* X, int x_stride, const int* ids, const float* w,
        float* hid1, float* hid2, __half* hid1_16, float* de, float* out,
        int T, int k, int ne, int n_ff, int n_exp, GroupBufs& gb, cudaStream_t stream, __half* de16) {
    if (T <= 0) return 0;
    if (ne % 64 != 0 || n_ff % 64 != 0 || n_exp > 256 || n_exp <= 0) return -3;
    const int bm = (gb.tile_bm == 32) ? 32 : (gb.tile_bm == 64 ? 64 : 128);
    gb.tile_bm = bm;
    const int n_tok_k = T * k;
    static const bool emuq = std::getenv("ZEUS_PF_EMUQ") != nullptr;
    static __half* emu_scratch = nullptr;
    if (emuq) {
        if (!emu_scratch) cudaMalloc(&emu_scratch, static_cast<size_t>(4096) * 4096 * sizeof(__half));
        emu_qdq32_kernel<<<dim3((ne + 31) / 32, T), 32, 0, stream>>>(X, emu_scratch, T, ne);
        X = emu_scratch;
    }
    group_build_kernel<<<1, 256, 0, stream>>>(ids, n_tok_k, n_exp, bm, gb.max_tiles,
                                              gb.num_tiles, gb.bounds, gb.cursor, gb.tile_expert, gb.tile_row0);
    group_scatter_kernel<<<(n_tok_k + 255) / 256, 256, 0, stream>>>(ids, n_tok_k, n_exp, gb.cursor, gb.row_slot);

    static const bool mprof = std::getenv("ZEUS_PF_MOEPROF") != nullptr;
    cudaEvent_t e0, e0a, e1, e2, e3, e4, e5, e6;
    if (mprof) { cudaEventCreate(&e0); cudaEventCreate(&e0a); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3); cudaEventCreate(&e4); cudaEventCreate(&e5); cudaEventCreate(&e6); cudaEventRecord(e0, stream); }
    (void)e0a;
    int rc = 0;
    auto run3 = [&](auto bm_tag) -> int {
        constexpr int BMT = decltype(bm_tag)::value;
        if (mprof) cudaEventRecord(e0a, stream);
        int r = launch_grouped_or_dense<BMT, true>(gate, X, x_stride, hid1, n_ff, T, k, 0, n_exp, &gb, stream);
        if (mprof) cudaEventRecord(e1, stream);
        if (r == 0) r = launch_grouped_or_dense<BMT, true>(up, X, x_stride, hid2, n_ff, T, k, 0, n_exp, &gb, stream);
        if (mprof) cudaEventRecord(e2, stream);
        if (r == 0) {
            silu_mul_v_to_half_kernel<<<(n_tok_k * n_ff + 255) / 256, 256, 0, stream>>>(hid1, hid2, hid1_16, n_tok_k * n_ff);
            if (emuq) emu_qdq32_kernel<<<dim3(n_ff / 32, n_tok_k), 32, 0, stream>>>(hid1_16, hid1_16, n_tok_k, n_ff);
            if (mprof) cudaEventRecord(e3, stream);
            if (de16)
                r = launch_grouped_or_dense<BMT, true, true>(down, hid1_16, n_ff, reinterpret_cast<float*>(de16), ne,
                                                             T, k, 1, n_exp, &gb, stream);
            else
                r = launch_grouped_or_dense<BMT, true>(down, hid1_16, n_ff, de, ne, T, k, 1, n_exp, &gb, stream);
        }
        return r;
    };
    if (bm == 32) rc = run3(std::integral_constant<int, 32>{});
    else if (bm == 64) rc = run3(std::integral_constant<int, 64>{});
    else rc = run3(std::integral_constant<int, 128>{});
    if (rc != 0) return rc;
    if (mprof) cudaEventRecord(e4, stream);
    if (de16)
        moe_wsum_v_half_kernel<<<dim3((ne + 255) / 256, T), 256, 0, stream>>>(de16, w, out, k, ne);
    else
        moe_wsum_v_kernel<<<dim3((ne + 255) / 256, T), 256, 0, stream>>>(de, w, out, k, ne);
    if (mprof) {
        cudaEventRecord(e5, stream);
        cudaEventSynchronize(e5);
        float tg = 0, tu = 0, ts = 0, td = 0, tw = 0, tb = 0, tgr = 0;
        cudaEventElapsedTime(&tgr, e0, e0a);
        cudaEventElapsedTime(&tb, e0a, e1); cudaEventElapsedTime(&tg, e1, e2); cudaEventElapsedTime(&tu, e2, e3);
        cudaEventElapsedTime(&ts, e3, e4); cudaEventElapsedTime(&td, e4, e5);
        int nt = 0; cudaMemcpy(&nt, gb.num_tiles, sizeof(int), cudaMemcpyDeviceToHost);
        int hist[257] = {0}; int maxc = 0, over = 0;
        {
            std::vector<int> hid(n_tok_k);
            cudaMemcpy(hid.data(), ids, n_tok_k * sizeof(int), cudaMemcpyDeviceToHost);
            for (int e : hid) if (e >= 0 && e < 256) hist[e]++;
            for (int e = 0; e < n_exp; ++e) { if (hist[e] > maxc) maxc = hist[e]; if (hist[e] > bm) over++; }
        }
        std::fprintf(stderr, "[moeprof] T=%d tiles=%d maxc=%d over%d grp=%.3f gate=%.3f up=%.3f silu=%.3f down=%.3f wsum=%.3f ms\n",
                     T, nt, maxc, over, tgr, tb, tg, tu, ts, td, tw);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3); cudaEventDestroy(e4); cudaEventDestroy(e5); cudaEventDestroy(e6);
    }
    return static_cast<int>(cudaGetLastError());
}

int moe_i8(const MatDesc& gate, const MatDesc& up, const MatDesc& down,
           const __half* X16, int x16_stride, const int* ids, const float* w,
           float* hid1, float* hid2, __half* hid1_16, float* de, float* out,
           int8_t* x8, float* xs, int8_t* h8, float* hs,
           int T, int k, int ne, int n_ff, int n_exp, GroupBufs& gb, cudaStream_t stream) {
    if (T <= 0) return 0;
    if (ne % 64 != 0 || n_ff % 64 != 0 || n_exp > 256 || n_exp <= 0) return -3;
    const int bm = (gb.tile_bm == 32) ? 32 : (gb.tile_bm == 64 ? 64 : 128);
    gb.tile_bm = bm;
    const int n_tok_k = T * k;
    group_build_kernel<<<1, 256, 0, stream>>>(ids, n_tok_k, n_exp, bm, gb.max_tiles,
                                              gb.num_tiles, gb.bounds, gb.cursor, gb.tile_expert, gb.tile_row0);
    group_scatter_kernel<<<(n_tok_k + 255) / 256, 256, 0, stream>>>(ids, n_tok_k, n_exp, gb.cursor, gb.row_slot);

    static const bool mprof = std::getenv("ZEUS_PF_MOEPROF") != nullptr;
    cudaEvent_t e0, e0a, e1, e2, e3, e4, e5;
    if (mprof) { cudaEventCreate(&e0); cudaEventCreate(&e0a); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3); cudaEventCreate(&e4); cudaEventCreate(&e5); cudaEventRecord(e0, stream); }

    quant_i8_per32_kernel<<<dim3((ne / 32 + 3) / 4, T), 128, 0, stream>>>(X16, x16_stride, x8, ne, xs, ne / 32, T, ne);

    int rc = 0;
    auto run = [&](auto bm_tag) -> int {
        constexpr int BMT = decltype(bm_tag)::value;
        if (mprof) cudaEventRecord(e0a, stream);
        int r = launch_i8<BMT>(gate, x8, ne, xs, ne / 32, hid1, n_ff, T, k, 0, n_exp, &gb, stream);
        if (mprof) cudaEventRecord(e1, stream);
        if (r == 0) r = launch_i8<BMT>(up, x8, ne, xs, ne / 32, hid2, n_ff, T, k, 0, n_exp, &gb, stream);
        if (mprof) cudaEventRecord(e2, stream);
        if (r == 0) {
            silu_mul_v_to_half_kernel<<<(n_tok_k * n_ff + 255) / 256, 256, 0, stream>>>(hid1, hid2, hid1_16, n_tok_k * n_ff);
            quant_i8_per32_kernel<<<dim3((n_ff / 32 + 3) / 4, n_tok_k), 128, 0, stream>>>(hid1_16, n_ff, h8, n_ff, hs, n_ff / 32, n_tok_k, n_ff);
            if (mprof) cudaEventRecord(e3, stream);
            r = launch_i8<BMT>(down, h8, n_ff, hs, n_ff / 32, de, ne, T, k, 1, n_exp, &gb, stream);
        }
        return r;
    };
    if (bm == 32) rc = run(std::integral_constant<int, 32>{});
    else if (bm == 64) rc = run(std::integral_constant<int, 64>{});
    else return -4;
    if (rc != 0) return rc;
    if (mprof) cudaEventRecord(e4, stream);
    moe_wsum_v_kernel<<<dim3((ne + 255) / 256, T), 256, 0, stream>>>(de, w, out, k, ne);
    if (mprof) {
        cudaEventRecord(e5, stream);
        cudaEventSynchronize(e5);
        float tg = 0, tu = 0, ts = 0, td = 0, tb = 0, tgr = 0;
        cudaEventElapsedTime(&tgr, e0, e0a);
        cudaEventElapsedTime(&tb, e0a, e1); cudaEventElapsedTime(&tg, e1, e2); cudaEventElapsedTime(&tu, e2, e3);
        cudaEventElapsedTime(&ts, e3, e4); cudaEventElapsedTime(&td, e4, e5);
        int nt = 0; cudaMemcpy(&nt, gb.num_tiles, sizeof(int), cudaMemcpyDeviceToHost);
        int maxc = 0, over = 0;
        {
            std::vector<int> hid(n_tok_k);
            cudaMemcpy(hid.data(), ids, n_tok_k * sizeof(int), cudaMemcpyDeviceToHost);
            std::vector<int> hist(256, 0);
            for (int e : hid) if (e >= 0 && e < 256) hist[e]++;
            for (int e = 0; e < n_exp; ++e) { if (hist[e] > maxc) maxc = hist[e]; if (hist[e] > bm) over++; }
        }
        std::fprintf(stderr, "[moeprof-i8] T=%d tiles=%d maxc=%d over%d grp=%.3f gate=%.3f up=%.3f silu+q=%.3f down=%.3f wsum=%.3f ms\n",
                     T, nt, maxc, over, tgr, tb, tg, tu, ts, td);
        cudaEventDestroy(e0); cudaEventDestroy(e0a); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3); cudaEventDestroy(e4); cudaEventDestroy(e5);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace zeus::cuda::pf
