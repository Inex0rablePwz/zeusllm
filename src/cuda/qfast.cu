// ZeusLLM — fast repack + fused dequant→fp16→mma GEMM для Q4_K/Q5_K/Q6_K.
// Форматы блоков (256 весов):
//  QF_Q4K 192B: qs 32×u32 (lane l: 8 нибблов значений l*8..l*8+7), 8×float2 (A,B): w = A*nib - B.
//  QF_Q5K 224B: qs 128B, hic 32B (бит j = старший бит значения j lane), 8×float2 (A,B): w = A*q5 - B.
//  QF_Q6K 320B: 256 int8 (q-32, lane-мажорно = натуральный порядок), 16 float A (группы по 16): w = A*val.
#include "zeus/cuda/qfast.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#include <algorithm>

namespace zeus::cuda { extern cudaStream_t g_zeus_stream; }
#define ZQ (::zeus::cuda::g_zeus_stream)
namespace zeus::cuda {
namespace {
static inline float hbits(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, 2);
    return static_cast<float>(__half2float(hh));
}
static inline void q4k_sc(int k, const uint8_t* sc, int& s, int& m) {
    if (k < 4) { s = sc[k] & 63; m = sc[k + 4] & 63; }
    else { s = (sc[k + 4] & 0x0F) | ((sc[k - 4] >> 6) << 4); m = (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4); }
}

struct RawQ4K {
    float A[8], B[8];
};
size_t row_bytes_raw(int t, int cols) {
    const int nb = cols / 256;
    if (t == 12) return static_cast<size_t>(nb) * 144;
    if (t == 13) return static_cast<size_t>(nb) * 176;
    if (t == 14) return static_cast<size_t>(nb) * 210;
    if (t == 23) return static_cast<size_t>(nb) * 136;
    return 0;
}

void repack_row_q4k(const uint8_t* src_row, uint8_t* dst_row, int nb) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src_row + static_cast<size_t>(b) * 144;
        uint8_t* out = dst_row + static_cast<size_t>(b) * 192;
        const float d = hbits(*reinterpret_cast<const uint16_t*>(blk));
        const float dm = hbits(*reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        uint32_t* words = reinterpret_cast<uint32_t*>(out);
        float* ab = reinterpret_cast<float*>(out + 128);
        for (int g = 0; g < 8; ++g) {
            int s, m;
            q4k_sc(g, sc, s, m);
            ab[2 * g] = d * static_cast<float>(s);
            ab[2 * g + 1] = dm * static_cast<float>(m);
        }
        for (int l = 0; l < 32; ++l) {
            uint32_t w = 0;
            for (int j = 0; j < 8; ++j) {
                const int pos = l * 8 + j;
                const int c = pos >> 6, jj = pos & 63;
                int nib;
                if (jj < 32) nib = qs[c * 32 + jj] & 0x0F;
                else nib = qs[c * 32 + (jj - 32)] >> 4;
                w |= static_cast<uint32_t>(nib) << (4 * j);
            }
            words[l] = w;
        }
        std::memset(out + 192 - 0, 0, 0);
    }
}

void repack_row_q5k(const uint8_t* src_row, uint8_t* dst_row, int nb) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src_row + static_cast<size_t>(b) * 176;
        uint8_t* out = dst_row + static_cast<size_t>(b) * 224;
        const float d = hbits(*reinterpret_cast<const uint16_t*>(blk));
        const float dm = hbits(*reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        uint32_t* words = reinterpret_cast<uint32_t*>(out);
        uint8_t* hic = out + 128;
        float* ab = reinterpret_cast<float*>(out + 160);
        for (int g = 0; g < 8; ++g) {
            int s, m;
            q4k_sc(g, sc, s, m);
            ab[2 * g] = d * static_cast<float>(s);
            ab[2 * g + 1] = dm * static_cast<float>(m);
        }
        for (int l = 0; l < 32; ++l) {
            uint32_t w = 0;
            uint8_t hi = 0;
            for (int j = 0; j < 8; ++j) {
                const int pos = l * 8 + j;
                const int c = pos >> 6, jj = pos & 63;
                const int src_lane = pos & 31;
                int nib, hb;
                if (jj < 32) {
                    nib = ql[c * 32 + src_lane] & 0x0F;
                    hb = (qh[src_lane] >> (2 * c)) & 1;
                } else {
                    nib = ql[c * 32 + src_lane] >> 4;
                    hb = (qh[src_lane] >> (2 * c + 1)) & 1;
                }
                w |= static_cast<uint32_t>(nib) << (4 * j);
                hi |= static_cast<uint8_t>(hb << j);
            }
            words[l] = w;
            hic[l] = hi;
        }
    }
}

void repack_row_q6k(const uint8_t* src_row, uint8_t* dst_row, int nb) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src_row + static_cast<size_t>(b) * 210;
        uint8_t* out = dst_row + static_cast<size_t>(b) * 320;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = hbits(*reinterpret_cast<const uint16_t*>(blk + 208));
        float* A = reinterpret_cast<float*>(out + 256);
        for (int g = 0; g < 16; ++g) A[g] = d * static_cast<float>(sc[g]);
        int8_t* vals = reinterpret_cast<int8_t*>(out);
        for (int pos = 0; pos < 256; ++pos) {
            const int h = pos >> 7;
            const int k = (pos >> 5) & 3;
            const int l = pos & 31;
            const uint8_t* qlp = ql + h * 64;
            const uint8_t* qhp = qh + h * 32;
            int q;
            if (k == 0) q = (qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4);
            else if (k == 1) q = (qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4);
            else if (k == 2) q = (qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4);
            else q = (qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4);
            vals[pos] = static_cast<int8_t>(q - 32);
        }
    }
}


void repack_row_iq4xs(const uint8_t* src_row, uint8_t* dst_row, int nb) {
    static const int8_t kNl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src_row + static_cast<size_t>(b) * 136;
        uint8_t* out = dst_row + static_cast<size_t>(b) * 288;
        const float d = hbits(*reinterpret_cast<const uint16_t*>(blk));
        uint16_t sh;
        std::memcpy(&sh, blk + 2, 2);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        float* dl = reinterpret_cast<float*>(out + 256);
        for (int sb = 0; sb < 8; ++sb) {
            const int ls = ((sl[sb >> 1] >> (4 * (sb & 1))) & 0x0F) | (((sh >> (2 * sb)) & 3) << 4);
            dl[sb] = d * static_cast<float>(ls - 32);
        }
        int8_t* vals = reinterpret_cast<int8_t*>(out);
        for (int pos = 0; pos < 256; ++pos) {
            const int sb = pos >> 5;
            int w = pos & 31;
            int nib;
            if (w < 16) nib = qs[sb * 16 + w] & 0x0F;
            else { w -= 16; nib = qs[sb * 16 + w] >> 4; }
            vals[pos] = kNl[nib];
        }
    }
}

__global__ void qf_f32_to_f16(const float* __restrict__ x, __half* __restrict__ xh, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xh[i] = __float2half_rn(x[i]);
}

__device__ __forceinline__ void mma16816(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                         uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int KIND>
__global__ void __launch_bounds__(256) qfast_gemm_kernel(const uint8_t* __restrict__ w,
                                                         const __half* __restrict__ xh, float* __restrict__ y, int M,
                                                         int N, int K) {
    constexpr int BN = 32, NW = 8, SSTRIDE = 264;
    constexpr int BBS = (KIND == QF_Q4K) ? 192 : (KIND == QF_Q5K) ? 224 : (KIND == QF_Q6K) ? 320 : 288;
    __shared__ __align__(16) __half As[16][SSTRIDE];
    __shared__ __align__(16) __half Bs[BN][SSTRIDE];
    __shared__ float part[4][4][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * BN;
    const int group = lane >> 2, t4 = (lane & 3) * 2;
    const int kb = K >> 8;
    const size_t row_stride = static_cast<size_t>(kb) * BBS;
    const int ntile = warp & 3;   // n-tile 0..3
    const int khalf = warp >> 2;  // 0/1 — половина K внутри блока
    float c[2][4];
#pragma unroll
    for (int t = 0; t < 2; ++t) c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.0f;
    for (int b = 0; b < kb; ++b) {
        for (int idx = tid; idx < 16 * 32; idx += 256) {
            const int rr = idx >> 5, ch = (idx & 31) * 8;
            if (rr < M) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(xh + static_cast<size_t>(rr) * K + b * 256 + ch));
                *reinterpret_cast<uint4*>(&As[rr][ch]) = v;
            } else {
                *reinterpret_cast<uint4*>(&As[rr][ch]) = make_uint4(0, 0, 0, 0);
            }
        }
        const int relbase = warp * 4;
        {
            uint32_t qv[4];
            float av[4], bv[4];
            uint8_t hv[4];
            uint2 vv[4];
            bool vld[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int nr = n0 + relbase + r;
                vld[r] = nr < N;
                if (vld[r]) {
                    const uint8_t* blk = w + static_cast<size_t>(nr) * row_stride + static_cast<size_t>(b) * BBS;
                    if (KIND == QF_Q4K) {
                        qv[r] = __ldg(reinterpret_cast<const uint32_t*>(blk) + lane);
                        const float2 ab = __ldg(reinterpret_cast<const float2*>(blk + 128) + (lane >> 2));
                        av[r] = ab.x;
                        bv[r] = -ab.y;
                    } else if (KIND == QF_Q5K) {
                        qv[r] = __ldg(reinterpret_cast<const uint32_t*>(blk) + lane);
                        hv[r] = __ldg(blk + 128 + lane);
                        const float2 ab = __ldg(reinterpret_cast<const float2*>(blk + 160) + (lane >> 2));
                        av[r] = ab.x;
                        bv[r] = -ab.y;
                    } else if (KIND == QF_Q6K) {
                        vv[r] = __ldg(reinterpret_cast<const uint2*>(blk + lane * 8));
                        av[r] = __ldg(reinterpret_cast<const float*>(blk + 256) + (lane >> 1));
                    } else {
                        vv[r] = __ldg(reinterpret_cast<const uint2*>(blk + lane * 8));
                        av[r] = __ldg(reinterpret_cast<const float*>(blk + 256) + (lane >> 2));
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rel = relbase + r;
                if (!vld[r]) {
                    *reinterpret_cast<uint4*>(&Bs[rel][lane * 8]) = make_uint4(0, 0, 0, 0);
                    continue;
                }
                __half2 h[4];
                if (KIND == QF_Q4K) {
                    const uint32_t q = qv[r];
                    const float a = av[r], bb = bv[r];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float w0 = fmaf(a, static_cast<float>((q >> (8 * j)) & 0xF), bb);
                        const float w1 = fmaf(a, static_cast<float>((q >> (8 * j + 4)) & 0xF), bb);
                        h[j] = __floats2half2_rn(w0, w1);
                    }
                } else if (KIND == QF_Q5K) {
                    const uint32_t q = qv[r];
                    const uint8_t hi = hv[r];
                    const float a = av[r], bb = bv[r];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v0 = static_cast<float>(((q >> (8 * j)) & 0xF) | (((hi >> (2 * j)) & 1) << 4));
                        const float v1 = static_cast<float>(((q >> (8 * j + 4)) & 0xF) | (((hi >> (2 * j + 1)) & 1) << 4));
                        h[j] = __floats2half2_rn(fmaf(a, v0, bb), fmaf(a, v1, bb));
                    }
                } else {
                    const uint2 v = vv[r];
                    const uint32_t wd[2] = {v.x, v.y};
                    const float a = av[r];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t ww = wd[j >> 1];
                        const int sh = (j & 1) * 16;
                        const float w0 = a * static_cast<float>(static_cast<int8_t>((ww >> sh) & 0xFF));
                        const float w1 = a * static_cast<float>(static_cast<int8_t>((ww >> (sh + 8)) & 0xFF));
                        h[j] = __floats2half2_rn(w0, w1);
                    }
                }
                *reinterpret_cast<uint4*>(&Bs[rel][lane * 8]) = *reinterpret_cast<uint4*>(h);
            }
        }
        __syncthreads();
        const int kk0 = khalf * 128;
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const int kkabs = kk0 + kk;
            const int t = (kk >> 4) & 1;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&As[group][kkabs + t4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&As[group + 8][kkabs + t4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&As[group][kkabs + t4 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&As[group + 8][kkabs + t4 + 8]);
            const int br = ntile * 8 + group;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Bs[br][kkabs + t4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Bs[br][kkabs + t4 + 8]);
            mma16816(c[t][0], c[t][1], c[t][2], c[t][3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int t = 0; t < 2; ++t) { s[0] += c[t][0]; s[1] += c[t][1]; s[2] += c[t][2]; s[3] += c[t][3]; }
    if (khalf == 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) part[ntile][q][lane] = s[q];
    }
    __syncthreads();
    if (khalf == 0) {
        const int col = n0 + ntile * 8 + t4;
        const float o0 = s[0] + part[ntile][0][lane], o1 = s[1] + part[ntile][1][lane];
        const float o2 = s[2] + part[ntile][2][lane], o3 = s[3] + part[ntile][3][lane];
        if (group < M && col + 1 < N) {
            y[static_cast<size_t>(group) * N + col] = o0;
            y[static_cast<size_t>(group) * N + col + 1] = o1;
        }
        if (group + 8 < M && col + 1 < N) {
            y[static_cast<size_t>(group + 8) * N + col] = o2;
            y[static_cast<size_t>(group + 8) * N + col + 1] = o3;
        }
    }
}

}  // namespace

bool qfast_build(int t, const uint8_t* src, int rows, int cols, QFast* out) {
    if ((cols % 256) != 0) return false;
    int kind = QF_NONE;
    int bs = 0;
    if (t == 12) { kind = QF_Q4K; bs = 192; }
    else if (t == 13) { kind = QF_Q5K; bs = 224; }
    else if (t == 14) { kind = QF_Q6K; bs = 320; }
    else if (t == 23) { kind = QF_IQ4XS; bs = 288; }
    else return false;
    const int nb = cols / 256;
    const size_t rs_in = row_bytes_raw(t, cols);
    const size_t rs_out = static_cast<size_t>(nb) * bs;
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * rs_out);
    const int nthreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int ti = 0; ti < nthreads; ++ti) {
        th.emplace_back([&, ti]() {
            for (int r = ti; r < rows; r += nthreads) {
                const uint8_t* sr = src + static_cast<size_t>(r) * rs_in;
                uint8_t* dr = buf.data() + static_cast<size_t>(r) * rs_out;
                if (kind == QF_Q4K) repack_row_q4k(sr, dr, nb);
                else if (kind == QF_Q5K) repack_row_q5k(sr, dr, nb);
                else if (kind == QF_Q6K) repack_row_q6k(sr, dr, nb);
                else repack_row_iq4xs(sr, dr, nb);
            }
        });
    }
    for (auto& x : th) x.join();
    cudaMalloc(&out->data, buf.size());
    cudaMemcpy(out->data, buf.data(), buf.size(), cudaMemcpyHostToDevice);
    out->kind = kind;
    out->rows = rows;
    out->cols = cols;
    out->bytes = buf.size();
    return true;
}

static __half* g_qf_xh = nullptr;
static size_t g_qf_cap = 0;

void qfast_init(int max_floats) {
    if (static_cast<size_t>(max_floats) > g_qf_cap) {
        if (g_qf_xh) cudaFree(g_qf_xh);
        cudaMalloc(&g_qf_xh, static_cast<size_t>(max_floats) * sizeof(__half));
        cudaMemset(g_qf_xh, 0, static_cast<size_t>(max_floats) * sizeof(__half));
        g_qf_cap = static_cast<size_t>(max_floats);
    }
}

template <int KIND>
static int qf_launch(const void* w, const __half* xh, float* y, int M, int N, int K) {
    if ((N % 32) != 0) return -2;
    qfast_gemm_kernel<KIND><<<N / 32, 256, 0, ZQ>>>(static_cast<const uint8_t*>(w), xh, y, M, N, K);
    return static_cast<int>(cudaGetLastError());
}

int qfast_gemm(const QFast* qf, const float* x, float* y, int M, int N, int K) {
    if (!qf || qf->kind == QF_NONE) return -1;
    if (M < 1 || M > 16 || (K % 256) != 0) return -1;
    if (qf->rows != N || qf->cols != K) return -1;
    if (static_cast<size_t>(M) * K > g_qf_cap) return -2;
    const int nth = (M * K + 255) / 256;
    qf_f32_to_f16<<<nth, 256, 0, ZQ>>>(x, g_qf_xh, M * K);
    if (qf->kind == QF_Q4K) return qf_launch<QF_Q4K>(qf->data, g_qf_xh, y, M, N, K);
    if (qf->kind == QF_Q5K) return qf_launch<QF_Q5K>(qf->data, g_qf_xh, y, M, N, K);
    if (qf->kind == QF_Q6K) return qf_launch<QF_Q6K>(qf->data, g_qf_xh, y, M, N, K);
    if (qf->kind == QF_IQ4XS) return qf_launch<QF_IQ4XS>(qf->data, g_qf_xh, y, M, N, K);
    return -1;
}

void qfast_warmup() {
    void* dw = nullptr;
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dw, 1 << 20);
    cudaMemset(dw, 0, 1 << 20);
    cudaMalloc(&dx, 16 * 256 * sizeof(float));
    cudaMemset(dx, 0, 16 * 256 * sizeof(float));
    cudaMalloc(&dy, 16 * 64 * sizeof(float));
    const int kinds[] = {QF_Q4K, QF_Q5K, QF_Q6K, QF_IQ4XS};
    for (int k : kinds) {
        QFast qf;
        qf.kind = k; qf.rows = 64; qf.cols = 256; qf.data = dw;
        for (int m = 1; m <= 16; ++m) qfast_gemm(&qf, dx, dy, m, 64, 256);
    }
    cudaDeviceSynchronize();
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
}

}  // namespace zeus::cuda
