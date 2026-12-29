// ZeusLLM — FP16 tensor-core GEMM v2 для Ampere (sm_86).
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, тайл блока 128x64x32, 256 потоков (8 варпов),
// cp.async double-buffer (два буфера в shared), паддинг строк shared для устранения bank conflicts.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "zeus/cuda/gemm.hpp"

namespace zeus::cuda {

namespace {

constexpr int BM = 128;
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int PAD = 8;                 // строка shared 40 half = 80 Б = 20 банков: без конфликтов на ldmatrix-паттерне
constexpr int SSTRIDE = BK + PAD;      // 40

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
    unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void mma_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void load_stage(const __half* __restrict__ A, const __half* __restrict__ W,
                                           __half (*As)[BM][SSTRIDE], __half (*Bs)[BN][SSTRIDE],
                                           int buf, int m0, int n0, int k0, int K, int tid) {
    constexpr int kChunksA = BM * (BK / 8);   // 128 * 4 = 512
    constexpr int kChunksB = BN * (BK / 8);   // 64 * 4 = 256
    for (int idx = tid; idx < kChunksA + kChunksB; idx += 256) {
        if (idx < kChunksA) {
            const int row = idx >> 2, ch = idx & 3;
            cp_async_16(&As[buf][row][ch * 8], A + static_cast<size_t>(m0 + row) * K + k0 + ch * 8);
        } else {
            const int j = idx - kChunksA;
            const int row = j >> 2, ch = j & 3;
            cp_async_16(&Bs[buf][row][ch * 8], W + static_cast<size_t>(n0 + row) * K + k0 + ch * 8);
        }
    }
}

__global__ void __launch_bounds__(256) gemm_f16_kernel(const __half* __restrict__ A,
                                                       const __half* __restrict__ W,
                                                       float* __restrict__ Y,
                                                       int M, int N, int K) {
    __shared__ __align__(16) __half As[2][BM][SSTRIDE];
    __shared__ __align__(16) __half Bs[2][BN][SSTRIDE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp & 3) * 32;   // 4 варпа по M (по 32 строки) -> 128
    const int wn = (warp >> 2) * 32;  // 2 варпа по N (по 32 столбца) -> 64
    // grid.x — тайлы M (их мало), grid.y — тайлы N: блоки одного N-столбца идут подряд и делят W-тайл в L2.
    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * BN;
    const int group = lane >> 2;
    const int t4 = (lane & 3) * 2;

    float c[2][4][4] = {};

    const int nstages = K / BK;
    load_stage(A, W, As, Bs, 0, m0, n0, 0, K, tid);
    cp_commit();
    for (int s = 0; s < nstages; ++s) {
        const int cur = s & 1;
        if (s + 1 < nstages) {
            load_stage(A, W, As, Bs, cur ^ 1, m0, n0, (s + 1) * BK, K, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kk = sub * 16;
            // B-фрагменты грузим один раз на все mi (вдвое меньше LDS.32).
            uint32_t b0[4], b1[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = wn + ni * 8 + group;
                b0[ni] = *reinterpret_cast<const uint32_t*>(&Bs[cur][br][kk + t4]);
                b1[ni] = *reinterpret_cast<const uint32_t*>(&Bs[cur][br][kk + t4 + 8]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm + mi * 16 + group;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&As[cur][ar][kk + t4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&As[cur][ar + 8][kk + t4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&As[cur][ar][kk + t4 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&As[cur][ar + 8][kk + t4 + 8]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k16(c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                                 a0, a1, a2, a3, b0[ni], b1[ni]);
                }
            }
        }
        __syncthreads();  // все варпы прочли cur-буфер: можно перезаписывать его на следующей итерации
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int r0 = m0 + wm + mi * 16 + group;
            const int r1 = r0 + 8;
            const int col = n0 + wn + ni * 8 + t4;
            Y[static_cast<size_t>(r0) * N + col] = c[mi][ni][0];
            Y[static_cast<size_t>(r0) * N + col + 1] = c[mi][ni][1];
            Y[static_cast<size_t>(r1) * N + col] = c[mi][ni][2];
            Y[static_cast<size_t>(r1) * N + col + 1] = c[mi][ni][3];
        }
    }
}

}  // namespace

int gemm_f16_mma(const void* a_f16, const void* w_f16, float* y, int m, int n, int k) {
    if ((m % BM) != 0 || (n % BN) != 0 || (k % BK) != 0) return -1;
    dim3 grid(m / BM, n / BN);
    gemm_f16_kernel<<<grid, 256>>>(static_cast<const __half*>(a_f16), static_cast<const __half*>(w_f16), y, m, n, k);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace zeus::cuda
