// ZeusLLM — prefill FP16-путь:
//  - deq_mat_f16: деквант плотной матрицы GGUF -> FP16 (один раз на чанк; опц. перестановка строк по hc);
//  - f32_to_f16:  конверсия активаций X (fp32) -> FP16;
//  - gemm_f16:    FP16 tensor-core GEMM (BM=128/64, BN=64, BK=32, cp.async double buffer), +
//                 split-K для малосеточных матриц и fused mean_gate эпилог для hc_up.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "prefill_kernels.cuh"
#include "deq_dev.cuh"

namespace zeus::cuda::pf {
namespace {

constexpr int BN = 64;
constexpr int BK = 32;
constexpr int PAD = 8;
constexpr int SSTRIDE = BK + PAD;  // 40

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
    unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_16_z(void* smem, const void* gmem) {
    unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(saddr), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void mma_16x8x16(float& d0, float& d1, float& d2, float& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm_x4_f16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}

// ---------- деквант матрицы GGUF -> FP16 (16 элементов на поток) ----------
template <uint32_t TYPE>
__global__ void __launch_bounds__(256) deq_mat_f16_kernel(const uint8_t* __restrict__ src, size_t row_bytes,
                                                          int rows, int cols, __half* __restrict__ dst,
                                                          int dst_stride, int perm_hc) {
    const size_t nchunks = (static_cast<size_t>(rows) * cols) >> 4;
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= nchunks) return;
    const int col = static_cast<int>((c << 4) % static_cast<size_t>(cols));
    const size_t row_dst = (c << 4) / static_cast<size_t>(cols);
    size_t row = row_dst;
    if (perm_hc > 0) {
        const int e = static_cast<int>(row_dst) / perm_hc;
        const int s = static_cast<int>(row_dst) % perm_hc;
        row = static_cast<size_t>(s) * static_cast<size_t>(rows / perm_hc) + e;
    }
    const uint8_t* rowp = src + row * row_bytes;
    int oin = 0;
    const uint8_t* sb = pfdev::sb_ptr_for(TYPE, rowp, col, oin, pfdev::sb_bytes_dev(TYPE));
    float tmp[16];
    pfdev::pf_deq16<TYPE>(sb, oin, tmp);
    __half2 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = __floats2half2_rn(tmp[2 * i], tmp[2 * i + 1]);
    uint4 a, b;
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(h);
    a.x = hp[0]; a.y = hp[1]; a.z = hp[2]; a.w = hp[3];
    b.x = hp[4]; b.y = hp[5]; b.z = hp[6]; b.w = hp[7];
    __half* d = dst + row_dst * dst_stride + col;
    reinterpret_cast<uint4*>(d)[0] = a;
    reinterpret_cast<uint4*>(d)[1] = b;
}

// ---------- fp32 -> fp16 (float4 -> 2x half2) ----------
__global__ void __launch_bounds__(256) f32_to_f16_kernel(const float* __restrict__ src, int src_stride,
                                                         __half* __restrict__ dst, int dst_stride,
                                                         int T, int cols) {
    const int cols4 = cols >> 2;
    const int total = T * cols4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c4 = idx % cols4;
    const int m = idx / cols4;
    const float4 v = reinterpret_cast<const float4*>(src + static_cast<size_t>(m) * src_stride)[c4];
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    reinterpret_cast<uint2*>(dst + static_cast<size_t>(m) * dst_stride)[c4] = u;
}

// 2D swizzle порядка блоков: M-тайлы в одной группе (W читается 1 раз), N-тайлы — группами по gn,
// чтобы рабочий набор gn*W_slice + A_slice держался в L2 и A не перечитывался на каждый N-тайл.
__host__ __device__ inline void gemm_swizzle(int T, int rows, int cols, int BM, int BNT, int& gm, int& gn,
                                             int& ngm, int& ngn, int& total) {
    const int nM = (T + BM - 1) / BM;
    const int nN = (rows + BNT - 1) / BNT;
    gm = (nM > 0) ? nM : 1;
    const long long a_slice = static_cast<long long>(BM) * cols * 2;
    const long long w_slice = static_cast<long long>(BNT) * cols * 2;
    const long long budget = 4500000;
    long long avail = budget - a_slice;
    int g = (avail > 0) ? static_cast<int>(avail / w_slice) : 1;
    if (g < 1) g = 1;
    if (g > nN) g = nN;
    gn = g;
    ngm = (nM + gm - 1) / gm;
    ngn = (nN + gn - 1) / gn;
    total = ngm * ngn * gm * gn;
}

// ---------- общий загрузчик стадии ----------
template <int BM, int THREADS, int BNT>
__device__ __forceinline__ void load_stage_f16(const __half* __restrict__ A, const __half* __restrict__ W,
                                               __half (*As)[BM][SSTRIDE], __half (*Bs)[BNT][SSTRIDE],
                                               int buf, int m0, int n0, int k0, int T, int rows, int cols,
                                               int a_stride, int w_stride, int tid) {
    constexpr int kChunksA = BM * (BK / 8);
    constexpr int kChunksB = BNT * (BK / 8);
    for (int idx = tid; idx < kChunksA + kChunksB; idx += THREADS) {
        if (idx < kChunksA) {
            const int row = idx >> 2, ch = idx & 3;
            const int m = m0 + row;
            const int k = k0 + ch * 8;
            if (m < T) cp_async_16(&As[buf][row][ch * 8], A + static_cast<size_t>(m) * a_stride + k);
            else cp_async_16_z(&As[buf][row][ch * 8], A);
        } else {
            const int j = idx - kChunksA;
            const int row = j >> 2, ch = j & 3;
            const int n = n0 + row;
            const int k = k0 + ch * 8;
            if (n < rows) cp_async_16(&Bs[buf][row][ch * 8], W + static_cast<size_t>(n) * w_stride + k);
            else cp_async_16_z(&Bs[buf][row][ch * 8], W);
        }
    }
}

// ---------- FP16 TC GEMM: BM x BNT тайл, BK=32, ldmatrix + cp.async double buffer ----------
// Каждый варп: 32 строки M x (NIT*8) колонок N; NIT=4 -> 32x32 (BNT = NWARPS/(BM/32)*32).
template <int BM, int NWARPS, int BNT = 64, int NIT = 4, bool FUSE_MG = false>
__global__ void __launch_bounds__(NWARPS * 32) gemm_f16_kernel(const __half* __restrict__ A,
                                                               const __half* __restrict__ W,
                                                               float* __restrict__ Y, int T, int rows, int cols,
                                                               int a_stride, int y_stride, int mn_swap,
                                                               const __half* __restrict__ xn16 = nullptr,
                                                               int hc = 0, int ne = 0) {
    constexpr int THREADS = NWARPS * 32;
    constexpr int WM_WARPS = BM / 32;
    constexpr int WN_WARPS = NWARPS / WM_WARPS;
    constexpr int WN_STR = NIT * 8;
    static_assert(WN_WARPS * WN_STR == BNT, "warp tiling");
    __shared__ __align__(16) __half As[2][BM][SSTRIDE];
    __shared__ __align__(16) __half Bs[2][BNT][SSTRIDE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp % WM_WARPS) * 32;
    const int wn = (warp / WM_WARPS) * WN_STR;
    int m0, n0;
    {
        int gm, gn, ngm, ngn, total;
        gemm_swizzle(T, rows, cols, BM, BNT, gm, gn, ngm, ngn, total);
        (void)total; (void)mn_swap;
        const int gs = gm * gn;
        const int grp = blockIdx.x / gs;
        const int rem = blockIdx.x % gs;
        const int mt = (grp / ngn) * gm + (rem / gn);
        const int nt = (grp % ngn) * gn + (rem % gn);
        if (mt >= (T + BM - 1) / BM || nt >= (rows + BNT - 1) / BNT) return;
        m0 = mt * BM;
        n0 = nt * BNT;
    }
    const int group = lane >> 2;
    const int t4 = (lane & 3) * 2;

    float c[2][NIT][4] = {};

    const int nstages = cols / BK;
    load_stage_f16<BM, THREADS, BNT>(A, W, As, Bs, 0, m0, n0, 0, T, rows, cols, a_stride, cols, tid);
    cp_commit();
    for (int s = 0; s < nstages; ++s) {
        const int cur = s & 1;
        if (s + 1 < nstages) {
            load_stage_f16<BM, THREADS, BNT>(A, W, As, Bs, cur ^ 1, m0, n0, (s + 1) * BK, T, rows, cols, a_stride, cols, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int arow = wm + (lane & 15);
        const int acol = ((lane >> 4) & 1) * 8;
        const int brow = wn + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int bcol = ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kk = sub * 16;
            uint32_t a[2][4], b[NIT / 2][4];
            ldm_x4_f16(a[0][0], a[0][1], a[0][2], a[0][3], &As[cur][arow][kk + acol]);
            ldm_x4_f16(a[1][0], a[1][1], a[1][2], a[1][3], &As[cur][arow + 16][kk + acol]);
#pragma unroll
            for (int nh = 0; nh < NIT / 2; ++nh)
                ldm_x4_f16(b[nh][0], b[nh][1], b[nh][2], b[nh][3], &Bs[cur][brow + nh * 16][kk + bcol]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int nh = 0; nh < NIT / 2; ++nh) {
#pragma unroll
                    for (int nk = 0; nk < 2; ++nk) {
                        const int ni = nh * 2 + nk;
                        mma_16x8x16(c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                                    a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[nh][nk * 2], b[nh][nk * 2 + 1]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NIT; ++ni) {
            const int r0 = m0 + wm + mi * 16 + group;
            const int r1 = r0 + 8;
            const int col = n0 + wn + ni * 8 + t4;
            if constexpr (FUSE_MG) {
                // Строки W переставлены: col = e*hc + s; t4 чётно -> пара (s, s+1) одного e.
                const int e = col / hc;
                const int s0 = col % hc;
                const bool wr0 = r0 < T, wr1 = r1 < T;
                float p0 = 0.0f, p1 = 0.0f;
                if (wr0) {
                    const float g0 = 1.0f / (1.0f + expf(-c[mi][ni][0]));
                    const float g1 = 1.0f / (1.0f + expf(-c[mi][ni][1]));
                    const __half* x0 = xn16 + (static_cast<size_t>(r0) * hc + s0) * ne + e;
                    p0 = __half2float(x0[0]) * g0 + __half2float(x0[ne]) * g1;
                }
                if (wr1) {
                    const float g0 = 1.0f / (1.0f + expf(-c[mi][ni][2]));
                    const float g1 = 1.0f / (1.0f + expf(-c[mi][ni][3]));
                    const __half* x1 = xn16 + (static_cast<size_t>(r1) * hc + s0) * ne + e;
                    p1 = __half2float(x1[0]) * g0 + __half2float(x1[ne]) * g1;
                }
                p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                if ((lane & 1) == 0) {
                    if (wr0) Y[static_cast<size_t>(r0) * ne + e] = p0 / static_cast<float>(hc);
                    if (wr1) Y[static_cast<size_t>(r1) * ne + e] = p1 / static_cast<float>(hc);
                }
            } else {
                if (col >= rows) continue;
                const bool has_c1 = (col + 1) < rows;
                if (r0 < T) {
                    Y[static_cast<size_t>(r0) * y_stride + col] = c[mi][ni][0];
                    if (has_c1) Y[static_cast<size_t>(r0) * y_stride + col + 1] = c[mi][ni][1];
                }
                if (r1 < T) {
                    Y[static_cast<size_t>(r1) * y_stride + col] = c[mi][ni][2];
                    if (has_c1) Y[static_cast<size_t>(r1) * y_stride + col + 1] = c[mi][ni][3];
                }
            }
        }
    }
}

// ---------- Split-K вариант для малосеточных GEMM (partial [S][T][512]) ----------
template <int BM, int NWARPS, int BNT = 64, int NIT = 4>
__global__ void __launch_bounds__(NWARPS * 32) gemm_f16_splitk_kernel(const __half* __restrict__ A,
                                                                      const __half* __restrict__ W,
                                                                      float* __restrict__ partial, int T, int rows,
                                                                      int cols, int a_stride, int k_split, int n_split,
                                                                      int mn_swap) {
    constexpr int THREADS = NWARPS * 32;
    constexpr int WM_WARPS = BM / 32;
    constexpr int WN_WARPS = NWARPS / WM_WARPS;
    constexpr int WN_STR = NIT * 8;
    static_assert(WN_WARPS * WN_STR == BNT, "warp tiling");
    __shared__ __align__(16) __half As[2][BM][SSTRIDE];
    __shared__ __align__(16) __half Bs[2][BNT][SSTRIDE];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp % WM_WARPS) * 32;
    const int wn = (warp / WM_WARPS) * WN_STR;
    int m0, n0;
    {
        int gm, gn, ngm, ngn, total;
        gemm_swizzle(T, rows, k_split, BM, BNT, gm, gn, ngm, ngn, total);
        (void)total; (void)mn_swap;
        const int gs = gm * gn;
        const int grp = blockIdx.x / gs;
        const int rem = blockIdx.x % gs;
        const int mt = (grp / ngn) * gm + (rem / gn);
        const int nt = (grp % ngn) * gn + (rem % gn);
        if (mt >= (T + BM - 1) / BM || nt >= (rows + BNT - 1) / BNT) return;
        m0 = mt * BM;
        n0 = nt * BNT;
    }
    const int z = blockIdx.z;
    const int group = lane >> 2;
    const int t4 = (lane & 3) * 2;
    float c[2][4][4] = {};
    const int kbase = z * k_split;
    const int nstages = k_split / BK;
    load_stage_f16<BM, THREADS, BNT>(A, W, As, Bs, 0, m0, n0, kbase, T, rows, cols, a_stride, cols, tid);
    cp_commit();
    for (int s = 0; s < nstages; ++s) {
        const int cur = s & 1;
        if (s + 1 < nstages) {
            load_stage_f16<BM, THREADS, BNT>(A, W, As, Bs, cur ^ 1, m0, n0, kbase + (s + 1) * BK, T, rows, cols, a_stride, cols, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const int arow = wm + (lane & 15);
        const int acol = ((lane >> 4) & 1) * 8;
        const int brow = wn + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int bcol = ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kk = sub * 16;
            uint32_t a[2][4], b[2][4];
            ldm_x4_f16(a[0][0], a[0][1], a[0][2], a[0][3], &As[cur][arow][kk + acol]);
            ldm_x4_f16(a[1][0], a[1][1], a[1][2], a[1][3], &As[cur][arow + 16][kk + acol]);
            ldm_x4_f16(b[0][0], b[0][1], b[0][2], b[0][3], &Bs[cur][brow][kk + bcol]);
            ldm_x4_f16(b[1][0], b[1][1], b[1][2], b[1][3], &Bs[cur][brow + 16][kk + bcol]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
                    for (int nk = 0; nk < 2; ++nk) {
                        const int ni = nh * 2 + nk;
                        mma_16x8x16(c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                                    a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[nh][nk * 2], b[nh][nk * 2 + 1]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NIT; ++ni) {
            const int r0 = m0 + wm + mi * 16 + group;
            const int r1 = r0 + 8;
            const int col = n0 + wn + ni * 8 + t4;
            if (col >= rows) continue;
            const bool has_c1 = (col + 1) < rows;
            if (r0 < T) {
                float* dst = partial + (static_cast<size_t>(z) * T + r0) * 512;
                dst[col] = c[mi][ni][0];
                if (has_c1) dst[col + 1] = c[mi][ni][1];
            }
            if (r1 < T) {
                float* dst = partial + (static_cast<size_t>(z) * T + r1) * 512;
                dst[col] = c[mi][ni][2];
                if (has_c1) dst[col + 1] = c[mi][ni][3];
            }
        }
    }
}

__global__ void reduce_splitk_kernel(const float* __restrict__ partial, float* __restrict__ Y,
                                     int y_stride, int rows, int T, int n_split) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= rows) return;
    float s = 0.0f;
    for (int z = 0; z < n_split; ++z) s += partial[(static_cast<size_t>(z) * T + t) * 512 + c];
    Y[static_cast<size_t>(t) * y_stride + c] = s;
}

}  // namespace

int deq_mat_f16(const MatDesc& W, __half* dst, int dst_stride, int perm_hc, cudaStream_t stream) {
    if (W.rows <= 0 || W.cols <= 0) return 0;
    if ((W.cols & 15) != 0) return -1;
    static const bool dprof = std::getenv("ZEUS_PF_DEQPROF") != nullptr;
    cudaEvent_t de0, de1;
    if (dprof) { cudaEventCreate(&de0); cudaEventCreate(&de1); cudaEventRecord(de0, stream); }
    const uint8_t* src = static_cast<const uint8_t*>(W.p);
    const size_t nchunks = (static_cast<size_t>(W.rows) * W.cols) >> 4;
    const int blocks = static_cast<int>((nchunks + 255) / 256);
    switch (W.type) {
        case 0:  deq_mat_f16_kernel<0><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 30: deq_mat_f16_kernel<30><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 8:  deq_mat_f16_kernel<8><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 12: deq_mat_f16_kernel<12><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 13: deq_mat_f16_kernel<13><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 14: deq_mat_f16_kernel<14><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 16: deq_mat_f16_kernel<16><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 17: deq_mat_f16_kernel<17><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 18: deq_mat_f16_kernel<18><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 21: deq_mat_f16_kernel<21><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 22: deq_mat_f16_kernel<22><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 23: deq_mat_f16_kernel<23><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 29: deq_mat_f16_kernel<29><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 10: deq_mat_f16_kernel<10><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 11: deq_mat_f16_kernel<11><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 19: deq_mat_f16_kernel<19><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        case 42: deq_mat_f16_kernel<42><<<blocks, 256, 0, stream>>>(src, W.row_bytes, W.rows, W.cols, dst, dst_stride, perm_hc); break;
        default: return -2;
    }
    const int rc = static_cast<int>(cudaGetLastError());
    if (dprof) {
        cudaEventRecord(de1, stream);
        cudaEventSynchronize(de1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, de0, de1);
        std::fprintf(stderr, "[deqprof] type=%u rows=%d cols=%d %.3f ms\n", W.type, W.rows, W.cols, ms);
        cudaEventDestroy(de0); cudaEventDestroy(de1);
    }
    return rc;
}

int f32_to_f16(const float* src, int src_stride, __half* dst, int dst_stride, int T, int cols, cudaStream_t stream) {
    if (T <= 0 || cols <= 0) return 0;
    if ((cols & 3) != 0) return -1;
    const int total = T * (cols >> 2);
    const int blocks = (total + 255) / 256;
    f32_to_f16_kernel<<<blocks, 256, 0, stream>>>(src, src_stride, dst, dst_stride, T, cols);
    return static_cast<int>(cudaGetLastError());
}

int gemm_f16_ex(const __half* W, const __half* A, int a_stride, float* Y, int y_stride,
                int rows, int cols, int T, float* partial, cudaStream_t stream) {
    if (T <= 0 || rows <= 0) return 0;
    if ((cols % BK) != 0) return -1;
    const int n_tiles_n = (rows + BN - 1) / BN;
    const int n_tiles_m128 = (T + 127) / 128;
    const int blocks128 = n_tiles_m128 * n_tiles_n;
    const size_t w_bytes = static_cast<size_t>(rows) * cols * 2;
    const size_t a_bytes = static_cast<size_t>(T) * cols * 2;
    const bool swap = (w_bytes <= 4500000 && a_bytes > w_bytes);
    int n_split = 1;
    if (partial && rows <= 512 && blocks128 < 132 && cols >= 512) {
        const int blocks64 = ((T + 63) / 64) * n_tiles_n;
        if (blocks64 < 160) {
            // 2 сплита обычно оптимальны (130 блоков = одна волна при 2 блоках/SM); 4 — для совсем мелких рядов.
            n_split = (blocks128 >= 32) ? 2 : 4;
            while (n_split > 1 && (cols % (n_split * BK)) != 0) n_split >>= 1;
        }
    }
    int gm_, gn_, ngm_, ngn_, total_;
    if (n_split > 1) {
        const int k_split = cols / n_split;
        if (T >= 512) {
            gemm_swizzle(T, rows, k_split, 128, 64, gm_, gn_, ngm_, ngn_, total_);
            const dim3 grid(total_, 1, n_split);
            gemm_f16_splitk_kernel<128, 8><<<grid, 256, 0, stream>>>(A, W, partial, T, rows, cols, a_stride, k_split, n_split, 0);
        } else {
            gemm_swizzle(T, rows, k_split, 64, 64, gm_, gn_, ngm_, ngn_, total_);
            const dim3 grid(total_, 1, n_split);
            gemm_f16_splitk_kernel<64, 4><<<grid, 128, 0, stream>>>(A, W, partial, T, rows, cols, a_stride, k_split, n_split, 0);
        }
        reduce_splitk_kernel<<<dim3((rows + 255) / 256, T), 256, 0, stream>>>(partial, Y, y_stride, rows, T, n_split);
    } else if (T >= 256 && rows >= 128) {
        gemm_swizzle(T, rows, cols, 128, 128, gm_, gn_, ngm_, ngn_, total_);
        gemm_f16_kernel<128, 16, 128, 4><<<total_, 512, 0, stream>>>(A, W, Y, T, rows, cols, a_stride, y_stride, 0);
    } else if (blocks128 < 132) {
        gemm_swizzle(T, rows, cols, 64, 64, gm_, gn_, ngm_, ngn_, total_);
        gemm_f16_kernel<64, 4><<<total_, 128, 0, stream>>>(A, W, Y, T, rows, cols, a_stride, y_stride, 0);
    } else {
        gemm_swizzle(T, rows, cols, 128, 64, gm_, gn_, ngm_, ngn_, total_);
        gemm_f16_kernel<128, 8><<<total_, 256, 0, stream>>>(A, W, Y, T, rows, cols, a_stride, y_stride, 0);
    }
    (void)swap; (void)n_tiles_n; (void)n_tiles_m128;
    return static_cast<int>(cudaGetLastError());
}

int gemm_f16(const __half* W, const __half* A, int a_stride, float* Y, int y_stride,
             int rows, int cols, int T, cudaStream_t stream) {
    return gemm_f16_ex(W, A, a_stride, Y, y_stride, rows, cols, T, nullptr, stream);
}

int gemm_f16_meangate(const __half* W, const __half* A, int a_stride, const __half* xn16, float* mixed,
                      int hc, int ne, int rows, int cols, int T, cudaStream_t stream) {
    if (T <= 0 || rows <= 0) return 0;
    if ((cols % BK) != 0 || hc != 4) return -1;
    int gm_, gn_, ngm_, ngn_, total_;
    if (T >= 256) {
        gemm_swizzle(T, rows, cols, 128, 128, gm_, gn_, ngm_, ngn_, total_);
        gemm_f16_kernel<128, 16, 128, 4, true><<<total_, 512, 0, stream>>>(A, W, mixed, T, rows, cols, a_stride, ne, 0, xn16, hc, ne);
    } else {
        gemm_swizzle(T, rows, cols, 128, 64, gm_, gn_, ngm_, ngn_, total_);
        gemm_f16_kernel<128, 8, 64, 4, true><<<total_, 256, 0, stream>>>(A, W, mixed, T, rows, cols, a_stride, ne, 0, xn16, hc, ne);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace zeus::cuda::pf
