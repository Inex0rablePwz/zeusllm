// ZeusLLM — INT8-ядро для Glimmer: dp4a GEMV (decode) и IMMA GEMM (prefill/verify).
// Веса блоками 256 колонок предзагружаются в shared (векторно, по 8 байт) и декодируются из shared
// в int8-коды; активации квантуются по строке в int8; IMMA/dp4a копят int32 на 256 колонок.
#include "glimmer_mma.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

#include "iq_tables_dev.cuh"
#include "deq_dev.cuh"

namespace zeus::cuda {
namespace {

constexpr uint32_t kFullMask = 0xffffffffu;

__device__ __constant__ int8_t kGlIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                               1,    13,   25,   38,  53,  69,  89,  113};

__device__ __forceinline__ float gl_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}
__device__ __forceinline__ float gl_f16_bits(uint32_t h) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(h)));
}
__device__ __forceinline__ uint32_t gl_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}
__device__ __forceinline__ uint32_t gl_u32(const uint8_t* p) {
    return gl_u16(p) | (gl_u16(p + 2) << 16);
}
__device__ __forceinline__ int gl_dp4a(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t gl_sign4(uint32_t mag, uint32_t nib) {
    const uint32_t sp = ((nib & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (sp << 8) - sp;
    return (mag ^ m) + (m & 0x01010101u);
}
__device__ __forceinline__ void gl_mma8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                        uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},"
        "{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void gl_cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void gl_cp_async16_ca(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void gl_cp_async16_z(void* smem, const void* gmem, int nbytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(nbytes));
}
__device__ __forceinline__ void gl_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void gl_cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void gl_cp_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }

__device__ __forceinline__ uint32_t gl_b12(uint32_t w0, uint32_t w1, uint32_t w2, int idx) {
    uint32_t v;
    if (idx < 4) v = w0 >> (8 * idx);
    else if (idx < 8) v = w1 >> (8 * (idx - 4));
    else v = w2 >> (8 * (idx - 8));
    return v & 0xFFu;
}
__device__ __forceinline__ uint32_t gl_b16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                           int idx) {
    uint32_t v;
    if (idx < 4) v = w0 >> (8 * idx);
    else if (idx < 8) v = w1 >> (8 * (idx - 4));
    else if (idx < 12) v = w2 >> (8 * (idx - 8));
    else v = w3 >> (8 * (idx - 12));
    return v & 0xFFu;
}

struct GlDecI {
    uint32_t b0, b1;
    int is0, is1;
    int mn0i, mn1i;
    float dfac, dmin;
};

template <int TYPE>
struct GT {
    static constexpr bool SPLIT16 = (TYPE == 11 || TYPE == 14 || TYPE == 17 || TYPE == 22 || TYPE == 29);
    static constexpr bool IS_ONE = (TYPE == 10);
    static constexpr int MINMODE = (TYPE == 10) ? 1 : (TYPE == 12) ? 2 : 0;
    static constexpr bool PERCHUNK = (TYPE == 8 || TYPE == 42);
    static constexpr int BS = (TYPE == 8) ? 32 : (TYPE == 42) ? 64 : 256;
    static constexpr int SB = (TYPE == 8) ? 384 : (TYPE == 42) ? 128 : (TYPE == 10) ? 96 :
                              (TYPE == 11) ? 112 : (TYPE == 12) ? 144 : (TYPE == 14) ? 224 :
                              (TYPE == 16) ? 80 : (TYPE == 17) ? 80 : (TYPE == 18) ? 112 :
                              (TYPE == 19) ? 64 : (TYPE == 21) ? 112 : (TYPE == 22) ? 96 :
                              (TYPE == 23) ? 144 : 64;
    static constexpr int RB256 = SB;
};

template <> struct GT<250> {
    static constexpr bool SPLIT16 = false;
    static constexpr bool IS_ONE = false;
    static constexpr int MINMODE = 0;
    static constexpr bool PERCHUNK = false;
    static constexpr int BS = 256;
    static constexpr int SB = 176;
    static constexpr int RB256 = 176;
};

template <int TYPE> struct GlGridTrait { static constexpr int BYTES = 0; };
template <> struct GlGridTrait<18> { static constexpr int BYTES = 256 * 4; };
template <> struct GlGridTrait<21> { static constexpr int BYTES = 512 * 4; };
template <> struct GlGridTrait<16> { static constexpr int BYTES = 256 * 8; };
template <> struct GlGridTrait<17> { static constexpr int BYTES = 512 * 8; };
template <> struct GlGridTrait<22> { static constexpr int BYTES = 1024 * 8; };

template <int TYPE>
__device__ __forceinline__ void gl_load_grid(uint8_t* dst) {
    const int tid = threadIdx.x;
    if constexpr (TYPE == 18) {
        auto* g = reinterpret_cast<uint32_t*>(dst);
        for (int i = tid; i < 256; i += blockDim.x) g[i] = __ldg(&::kZeus_iq3xxs_grid[i]);
    } else if constexpr (TYPE == 21) {
        auto* g = reinterpret_cast<uint32_t*>(dst);
        for (int i = tid; i < 512; i += blockDim.x) g[i] = __ldg(&::kZeus_iq3s_grid[i]);
    } else if constexpr (TYPE == 16) {
        auto* g = reinterpret_cast<uint64_t*>(dst);
        for (int i = tid; i < 256; i += blockDim.x) g[i] = __ldg(&::kZeus_iq2xxs_grid[i]);
    } else if constexpr (TYPE == 17) {
        auto* g = reinterpret_cast<uint64_t*>(dst);
        for (int i = tid; i < 512; i += blockDim.x) g[i] = __ldg(&::kZeus_iq2xs_grid[i]);
    } else if constexpr (TYPE == 22) {
        auto* g = reinterpret_cast<uint64_t*>(dst);
        for (int i = tid; i < 1024; i += blockDim.x) g[i] = __ldg(&::kZeus_iq2s_grid[i]);
    }
}

// Декодировать 8 весов из shared-копии 256-блока (sb) для чанка off (0..224, кратен 32).
template <int TYPE>
__device__ __forceinline__ GlDecI gl_decode_sb(const uint8_t* __restrict__ sb, int off, int q,
                                               int lut_iq4, const uint8_t* __restrict__ grid) {
    GlDecI r{0, 0, 1, 1, 0, 0, 0.f, 0.f};
    const int ib = off >> 5;
    if constexpr (TYPE == 250) {  // GL_Q5G32
        const int g = ib;
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(sb + g * 16 + q * 4);
        const uint32_t lo = packed & 0x0F0F0F0Fu;
        const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
        const uint32_t r0 = __byte_perm(lo, hi, 0x5140);
        const uint32_t r1 = __byte_perm(lo, hi, 0x7362);
        const uint32_t m = sb[128 + g * 4 + q];
        const uint32_t s0 = (((m & 15u) * 0x00204081u) & 0x01010101u) * 0xF0u;
        const uint32_t s1 = ((((m >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 0xF0u;
        r.b0 = r0 | s0;
        r.b1 = r1 | s1;
        r.is0 = r.is1 = static_cast<int>(sb[160 + g]);
        r.dfac = *reinterpret_cast<const float*>(sb + 168);
        return r;
    }
    if constexpr (TYPE == 8) {  // Q8_0
        const uint8_t* b = sb + ib * 48;
        const int qoff = 2 + q * 8;
        r.b0 = gl_u16(b + qoff) | (gl_u16(b + qoff + 2) << 16);
        r.b1 = gl_u16(b + qoff + 4) | (gl_u16(b + qoff + 6) << 16);
        r.dfac = gl_f16(b);
    } else if constexpr (TYPE == 42) {  // Q2_0
        const uint8_t* b = sb + (ib >> 1) * 32;
        const int t = ((ib & 1) << 2) + q;
        const uint32_t q16 = gl_u16(b + 2 + 2 * t);
        uint32_t o0 = 0, o1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t bb =
                static_cast<uint32_t>(static_cast<int8_t>(((q16 >> (2 * j)) & 3u) - 1u)) & 0xFFu;
            if (j < 4) o0 |= bb << (8 * j);
            else o1 |= bb << (8 * (j - 4));
        }
        r.b0 = o0; r.b1 = o1; r.dfac = gl_f16(b);
    } else if constexpr (TYPE == 21) {  // IQ3_S
        const uint8_t* b = sb;
        const uint32_t scb = b[106 + (ib >> 1)];
        const int n = (ib & 1) ? (scb >> 4) : (scb & 15);
        const uint32_t qhb = b[66 + ib];
        const uint32_t sg = b[74 + 4 * ib + q];
        const uint32_t qp16 = gl_u16(b + 2 + 8 * ib + 2 * q);
        const uint32_t i1 = (qp16 & 0xFFu) | (((qhb >> (2 * q)) & 1u) << 8);
        const uint32_t i2 = (qp16 >> 8) | (((qhb >> (2 * q + 1)) & 1u) << 8);
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(grid);
        r.b0 = gl_sign4(gs[i1], sg & 15);
        r.b1 = gl_sign4(gs[i2], (sg >> 4) & 15);
        r.is0 = r.is1 = 1 + 2 * n;
        r.dfac = gl_f16(b);
    } else if constexpr (TYPE == 18) {  // IQ3_XXS
        const uint8_t* b = sb;
        const uint32_t aux = gl_u16(b + 66 + 4 * ib) | (gl_u16(b + 68 + 4 * ib) << 16);
        const uint32_t qp16 = gl_u16(b + 2 + 8 * ib + 2 * q);
        const uint32_t sgi = (aux >> (7 * q)) & 127u;
        const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(grid);
        r.b0 = gl_sign4(gs[qp16 & 0xFFu], signs & 15);
        r.b1 = gl_sign4(gs[qp16 >> 8], (signs >> 4) & 15);
        r.is0 = r.is1 = 1 + 2 * static_cast<int>(aux >> 28);
        r.dfac = gl_f16(b) * 0.25f;
    } else if constexpr (TYPE == 16) {  // IQ2_XXS
        const uint8_t* b = sb;
        const int o8 = 2 + 8 * ib;
        const uint32_t a0 = gl_u16(b + o8) | (gl_u16(b + o8 + 2) << 16);
        const uint32_t a1 = gl_u16(b + o8 + 4) | (gl_u16(b + o8 + 6) << 16);
        const uint32_t bi = (a0 >> (8 * q)) & 255u;
        const uint32_t sgi = (a1 >> (7 * q)) & 127u;
        const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
        const uint64_t g = reinterpret_cast<const uint64_t*>(grid)[bi];
        r.b0 = gl_sign4(static_cast<uint32_t>(g), signs & 15);
        r.b1 = gl_sign4(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15);
        r.is0 = r.is1 = 1 + 2 * static_cast<int>(a1 >> 28);
        r.dfac = gl_f16(b) * 0.125f;
    } else if constexpr (TYPE == 17) {  // IQ2_XS
        const uint8_t* b = sb;
        const uint32_t q16 = gl_u16(b + 2 + (4 * ib + q) * 2);
        const uint32_t sgi = q16 >> 9;
        const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
        const uint64_t g = reinterpret_cast<const uint64_t*>(grid)[q16 & 511u];
        const uint32_t scb = b[66 + ib];
        r.b0 = gl_sign4(static_cast<uint32_t>(g), signs & 15);
        r.b1 = gl_sign4(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15);
        r.is0 = 1 + 2 * static_cast<int>(scb & 15);
        r.is1 = 1 + 2 * static_cast<int>(scb >> 4);
        r.dfac = gl_f16(b) * 0.125f;
    } else if constexpr (TYPE == 22) {  // IQ2_S
        const uint8_t* b = sb;
        const uint32_t scb = b[74 + ib], qhb = b[66 + ib];
        const uint32_t idx = static_cast<uint32_t>(b[2 + 4 * ib + q]) |
                             ((((qhb >> (2 * q)) & 3u) << 8));
        const uint32_t signs = b[34 + 4 * ib + q];
        const uint64_t g = reinterpret_cast<const uint64_t*>(grid)[idx];
        r.b0 = gl_sign4(static_cast<uint32_t>(g), signs & 15);
        r.b1 = gl_sign4(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15);
        r.is0 = 1 + 2 * static_cast<int>(scb & 15);
        r.is1 = 1 + 2 * static_cast<int>(scb >> 4);
        r.dfac = gl_f16(b) * 0.125f;
    } else if constexpr (TYPE == 23) {  // IQ4_XS
        const uint8_t* b = sb;
        const uint32_t sh = gl_u16(b + 2);
        const uint32_t sl = gl_u32(b + 4);
        const uint32_t slb = (sl >> (8 * (ib >> 1))) & 0xFFu;
        const int ls = static_cast<int>(((slb >> (4 * (ib & 1))) & 15) |
                                        (((sh >> (2 * ib)) & 3) << 4));
        const uint2 qv = *reinterpret_cast<const uint2*>(b + 8 + 16 * ib + (q & 1) * 8);
        const int shift = (q >= 2) ? 4 : 0;
        uint32_t o0 = 0, o1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t word = (j < 4) ? qv.x : qv.y;
            const int nib = (word >> (8 * (j & 3) + shift)) & 15;
            const uint32_t bb = static_cast<uint32_t>(__shfl_sync(kFullMask, lut_iq4, nib)) & 0xFFu;
            if (j < 4) o0 |= bb << (8 * j);
            else o1 |= bb << (8 * (j - 4));
        }
        r.b0 = o0; r.b1 = o1;
        r.is0 = r.is1 = ls - 32;
        r.dfac = gl_f16(b);
    } else if constexpr (TYPE == 19) {  // IQ1_S
        const uint8_t* b = sb;
        const uint32_t h = gl_u16(b + 34 + 2 * ib);
        const int dsgn = (h & 0x8000u) ? -1 : 1;
        const uint32_t idx = static_cast<uint32_t>(b[2 + 4 * ib + q]) | (((h >> (3 * q)) & 7u) << 8);
        const uint64_t g = __ldg(&::kZeus_iq1s_grid[idx]);
        uint32_t o0 = 0, o1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu));
            const uint32_t bb = static_cast<uint32_t>(8 * gv + dsgn) & 0xFFu;
            if (j < 4) o0 |= bb << (8 * j);
            else o1 |= bb << (8 * (j - 4));
        }
        r.b0 = o0; r.b1 = o1;
        r.is0 = r.is1 = 2 * static_cast<int>((h >> 12) & 7) + 1;
        r.dfac = gl_f16(b) * 0.125f;
    } else if constexpr (TYPE == 29) {  // IQ1_M
        const uint8_t* b = sb;
        const uint32_t s0u = gl_u16(b + 48), s1u = gl_u16(b + 50);
        const uint32_t s2u = gl_u16(b + 52), s3u = gl_u16(b + 54);
        const uint32_t scale_bits =
            (s0u >> 12) | ((s1u >> 8) & 0xF0u) | ((s2u >> 4) & 0xF00u) | (s3u & 0xF000u);
        const uint32_t sc = (ib < 2) ? s0u : (ib < 4) ? s1u : (ib < 6) ? s2u : s3u;
        const int sh6 = 6 * (ib & 1);
        r.is0 = 2 * static_cast<int>((sc >> sh6) & 7) + 1;
        r.is1 = 2 * static_cast<int>((sc >> (sh6 + 3)) & 7) + 1;
        r.dfac = gl_f16_bits(scale_bits) * 0.125f;
        const uint8_t qh0 = b[32 + 2 * ib], qh1 = b[33 + 2 * ib];
        const uint8_t qh = (q < 2) ? qh0 : qh1;
        const int sub = q & 1;
        const uint32_t high3 = (static_cast<uint32_t>(qh) >> (4 * sub)) & 7u;
        const int dsgn = ((qh >> (4 * sub + 3)) & 1u) ? -1 : 1;
        const uint32_t idx = static_cast<uint32_t>(b[4 * ib + q]) | (high3 << 8);
        const uint64_t g = __ldg(&::kZeus_iq1s_grid[idx]);
        uint32_t o0 = 0, o1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu));
            const uint32_t bb = static_cast<uint32_t>(8 * gv + dsgn) & 0xFFu;
            if (j < 4) o0 |= bb << (8 * j);
            else o1 |= bb << (8 * (j - 4));
        }
        r.b0 = o0; r.b1 = o1;
    } else if constexpr (TYPE == 14) {  // Q6_K (split16, split-half halves в блоке)
        const uint8_t* b = sb;
        const int half = ib >> 2, sub = ib & 3;
        const uint2 ql = *reinterpret_cast<const uint2*>(b + 64 * half + ((sub & 1) ? 32 : 0) + 8 * q);
        const uint2 qh = *reinterpret_cast<const uint2*>(b + 128 + 32 * half + 8 * q);
        auto code4 = [&](uint32_t qw, uint32_t hw) -> uint32_t {
            const uint32_t nib = (sub >= 2) ? ((qw >> 4) & 0x0F0F0F0Fu) : (qw & 0x0F0F0F0Fu);
            const uint32_t hi = ((hw >> (2 * sub)) & 0x03030303u) << 4;
            const uint32_t q6 = nib | hi;
            const uint32_t neg = ((~(hw >> (2 * sub + 1))) & 0x01010101u) * 0xE0u;
            return (q6 & 0x1F1F1F1Fu) | neg;
        };
        r.b0 = code4(ql.x, qh.x);
        r.b1 = code4(ql.y, qh.y);
        const int sc_off = 192 + half * 8 + 2 * sub;
        r.is0 = static_cast<int8_t>(b[sc_off]);
        r.is1 = static_cast<int8_t>(b[sc_off + 1]);
        r.dfac = gl_f16(b + 208);
    } else if constexpr (TYPE == 10) {  // Q2_K
        const uint8_t* b = sb;
        const int sh = 2 * (ib & 3);
        const uint2 qw = *reinterpret_cast<const uint2*>(b + 16 + 32 * (ib >> 2) + 8 * q);
        const uint32_t bs = gl_u16(b + 2 * ib);
        const uint32_t bs0 = bs & 0xFFu, bs1 = bs >> 8;
        const int scl = static_cast<int>(((q >> 1) ? bs1 : bs0) & 15u);
        r.b0 = ((qw.x >> sh) & 0x03030303u) * scl;
        r.b1 = ((qw.y >> sh) & 0x03030303u) * scl;
        const uint32_t dm = gl_u32(b + 80);
        r.dfac = gl_f16_bits(dm & 0xFFFFu);
        r.dmin = gl_f16_bits(dm >> 16);
        r.mn0i = static_cast<int>(bs0 >> 4);
        r.mn1i = static_cast<int>(bs1 >> 4);
    } else if constexpr (TYPE == 12) {  // Q4_K
        const uint8_t* b = sb;
        const int c = off >> 6;
        const int h2 = (off & 63) >> 5;
        const int k = 2 * c + h2;
        int s2, m2;
        if (k < 4) {
            s2 = b[4 + k] & 63;
            m2 = b[8 + k] & 63;
        } else {
            s2 = (b[8 + k] & 15) | ((b[4 + k - 4] >> 6) << 4);
            m2 = (b[8 + k] >> 4) | ((b[4 + k] >> 6) << 4);
        }
        const uint8_t* qp = b + 16 + c * 32 + 8 * q;
        uint32_t o0 = 0, o1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t qv = h2 ? (qp[j] >> 4) : (qp[j] & 15);
            if (j < 4) o0 |= qv << (8 * j);
            else o1 |= qv << (8 * (j - 4));
        }
        r.b0 = o0; r.b1 = o1;
        r.is0 = r.is1 = s2;
        r.dfac = gl_f16(b);
        r.dmin = gl_f16(b + 2);
        r.mn0i = r.mn1i = m2;
    } else if constexpr (TYPE == 11) {  // Q3_K (split16, коды q_signed)
        const uint8_t* b = sb;
        const int sh = 2 * (ib & 3);
        const uint2 hm = *reinterpret_cast<const uint2*>(b + 8 * q);
        const uint2 qv = *reinterpret_cast<const uint2*>(b + 32 + 32 * (ib >> 2) + 8 * q);
        const uint32_t ha = ((~(hm.x >> ib)) & 0x01010101u) * 0xFCu;
        const uint32_t hb = ((~(hm.y >> ib)) & 0x01010101u) * 0xFCu;
        r.b0 = ((qv.x >> sh) & 0x03030303u) | ha;
        r.b1 = ((qv.y >> sh) & 0x03030303u) | hb;
        const uint32_t sc0 = gl_u32(b + 96);
        const uint32_t sc1 = gl_u32(b + 100);
        const uint32_t sc2 = gl_u32(b + 104);
        auto get_s = [&](int si) -> int {
            const int r8 = si & 7;
            const uint32_t sb0 = gl_b12(sc0, sc1, sc2, r8);
            const uint32_t sb1 = gl_b12(sc0, sc1, sc2, 8 + (si & 3));
            return static_cast<int>(((sb0 >> (4 * (si >> 3))) & 15u) |
                                    (((sb1 >> (2 * (si >> 2))) & 3u) << 4));
        };
        r.is0 = get_s(2 * ib) - 32;
        r.is1 = get_s(2 * ib + 1) - 32;
        r.dfac = gl_f16(b + 108);
    }
    return r;
}

__host__ __device__ inline int gl_sb_bytes_dev_q4(uint32_t type) {
    switch (type) {
        case 8: return 34;
        case 10: return 84;
        case 11: return 110;
        case 12: return 144;
        case 13: return 176;
        case 14: return 224;
        case 16: return 66;
        case 17: return 74;
        case 18: return 98;
        case 19: return 50;
        case 21: return 112;
        case 22: return 82;
        case 23: return 136;
        case 29: return 56;
        case 42: return 18;
        default: return 0;
    }
}

constexpr int Q5_STRIP_BYTES = 1376;

__global__ void gl_convert_q5g32_kernel(const uint8_t* __restrict__ raw, int rows, int cols,
                                        uint32_t type, size_t row_raw_stride,
                                        uint8_t* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = warp;
    const int NB = cols >> 8;
    const int strips = (rows + 7) >> 3;
    const int strip = blockIdx.x / NB;
    const int cb = blockIdx.x - strip * NB;
    if (strip >= strips) return;
    const int row = strip * 8 + r;
    const int sbb = gl_sb_bytes_dev_q4(type);
    float w[16];
    float local = 0.f;
    uint8_t* dst = out + (static_cast<size_t>(strip) * NB + cb) * Q5_STRIP_BYTES;
    if (row < rows) {
        const uint8_t* rowp = raw + static_cast<size_t>(row) * row_raw_stride;
        if (lane < 16) {
            int oin = 0;
            const uint8_t* sb = pfdev::sb_ptr_for(type, rowp, cb * 256 + lane * 16, oin, sbb);
            pfdev::pf_deq16(type, sb, oin, w);
#pragma unroll
            for (int i = 0; i < 16; ++i) local = fmaxf(local, fabsf(w[i]));
        }
    }
    float bmax = local;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
    constexpr float KMAX = 127.0f;
    const float dfac = (bmax > 0.f) ? (bmax / (15.0f * KMAX)) : 0.f;
    const float mg = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, 1));
    int isg = 1;
    if (bmax > 0.f) {
        isg = __float2int_rn(mg * (KMAX / bmax));
        isg = max(1, min(127, isg));
    }
    const float step = dfac * static_cast<float>(isg);
    if (row < rows && lane < 16) {
        const int g = lane >> 1;
        const int qbase = (lane & 1) * 2;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t word = 0;
            uint32_t hi = 0;
            const int qq = qbase + c;
            const int kl = r * 4 + qq;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int code = 0;
                if (step > 0.f) {
                    code = __float2int_rn(w[c * 8 + j] / step);
                    code = max(-15, min(15, code));
                }
                const uint32_t u = static_cast<uint32_t>(code) & 31u;
                word |= (u & 15u) << (4 * j);
                hi |= ((u >> 4) & 1u) << j;
            }
            *reinterpret_cast<uint32_t*>(dst + g * 128 + kl * 4) = word;
            dst[1024 + g * 32 + kl] = static_cast<uint8_t>(hi);
        }
        if ((lane & 1) == 0) dst[1280 + g * 8 + r] = static_cast<uint8_t>(isg);
        if (lane == 0) *reinterpret_cast<float*>(dst + 1344 + r * 4) = dfac;
    }
}

__global__ void gl_quantize_row_kernel(const float* __restrict__ xp, int T_, int Tpad, int K_,
                                       int8_t* __restrict__ xq_, float* __restrict__ sx_) {
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int k = blk * 256 + tid;
    const int64_t base = static_cast<int64_t>(row) * K_;
    const int tile = k >> 7, col = k & 127;
    const int64_t xoff = (static_cast<int64_t>(tile) * Tpad + row) * 128 + col;
    if (row >= T_) {
        if (k < K_) xq_[xoff] = 0;
        if (tid == 0) sx_[static_cast<size_t>(blk) * Tpad + row] = 0.f;
        return;
    }
    const float v = (k < K_) ? xp[base + k] : 0.f;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float sh[8];
    if ((tid & 31) == 0) sh[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float w = (tid < 8) ? sh[tid] : 0.f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
        if (tid == 0) sh[0] = w * (1.0f / 127.0f);
    }
    __syncthreads();
    const float s = sh[0];
    const float inv = (s > 0.f) ? (1.0f / s) : 0.f;
    if (k < K_) {
        int qv = __float2int_rn(v * inv);
        qv = max(-127, min(127, qv));
        xq_[xoff] = static_cast<int8_t>(qv);
    }
    if (tid == 0) sx_[static_cast<size_t>(blk) * Tpad + row] = s;
}

// ---------- GEMV (T=1): dp4a, веса в shared (cp.async double buffer) ----------
template <int TYPE>
__global__ void __launch_bounds__(128) gl_gemv_kernel(const uint8_t* __restrict__ w, int rows,
                                                      int cols, int row_bytes,
                                                      const int8_t* __restrict__ xq,
                                                      const float* __restrict__ sx,
                                                      float* __restrict__ y,
                                                      float* __restrict__ partial, int splits) {
    constexpr int SB = GT<TYPE>::SB;
    constexpr int SB16 = SB / 16;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = lane >> 2;
    const int q = lane & 3;
    const int wr_base = (blockIdx.x * 4 + warp) * 8;
    const int wr = wr_base + r;
    const int NB = cols >> 8;
    (void)row_bytes;
    const int s = blockIdx.y;
    const int bstart = (s * NB) / splits;
    const int bend = ((s + 1) * NB) / splits;
    const int lut_iq4 = (lane < 16) ? static_cast<int>(kGlIq4Nl[lane]) : 0;
    __shared__ __align__(8) uint8_t sgrid[GlGridTrait<TYPE>::BYTES ? GlGridTrait<TYPE>::BYTES : 8];
    if constexpr (GlGridTrait<TYPE>::BYTES > 0) gl_load_grid<TYPE>(sgrid);
    __shared__ __align__(16) int8_t wsm[2][4][8 * SB];
    int8_t* wb[2] = {&wsm[0][warp][0], &wsm[1][warp][0]};
    auto issue_w = [&](int blk, int buf) {
        constexpr int NW = 8 * SB16;
        for (int idx = lane; idx < NW; idx += 32) {
            const int row = idx / SB16;
            const int off = (idx - row * SB16) * 16;
            const int gr0 = wr_base + row;
            const bool valid = gr0 < rows;
            const int gr = valid ? gr0 : 0;
            const int row_tile = gr >> 6, rin = gr & 63;
            const uint8_t* gp = w + (((static_cast<size_t>(row_tile) * NB + blk) * 64 + rin) * SB) + off;
            gl_cp_async16_z(wb[buf] + row * SB + off, gp, valid ? 16 : 0);
        }
        gl_cp_commit();
    };
    float accf = 0.f;
    issue_w(bstart, 0);
    gl_cp_wait0();
    if constexpr (GlGridTrait<TYPE>::BYTES > 0) __syncthreads();
    __syncwarp();
    for (int blk = bstart; blk < bend; ++blk) {
        const float sx0 = sx[blk];
        const int cur = (blk - bstart) & 1;
        if (blk + 1 < bend) issue_w(blk + 1, 1 - cur);
        const uint8_t* sb_my = reinterpret_cast<const uint8_t*>(wb[cur]) + r * SB;
        int ai = 0, amin = 0;
        float dfac = 0.f, dmin = 0.f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            GlDecI dec = gl_decode_sb<TYPE>(sb_my, ib * 32, q, lut_iq4, sgrid);
            const uint2 xb = *reinterpret_cast<const uint2*>(xq + (blk << 8) + (ib << 5) + (q << 3));
            int dot = gl_dp4a(dec.b0, xb.x, 0);
            dot = gl_dp4a(dec.b1, xb.y, dot);
            if constexpr (GT<TYPE>::PERCHUNK) {
                dot += __shfl_xor_sync(kFullMask, dot, 1);
                dot += __shfl_xor_sync(kFullMask, dot, 2);
                accf += static_cast<float>(dot) * (sx0 * dec.dfac);
            } else if constexpr (GT<TYPE>::SPLIT16) {
                int dlo = (q < 2) ? dot : 0;
                int dhi = (q >= 2) ? dot : 0;
                dlo += __shfl_xor_sync(kFullMask, dlo, 1);
                dlo += __shfl_xor_sync(kFullMask, dlo, 2);
                dhi += __shfl_xor_sync(kFullMask, dhi, 1);
                dhi += __shfl_xor_sync(kFullMask, dhi, 2);
                ai += dlo * dec.is0 + dhi * dec.is1;
            } else {
                int tot = dot;
                tot += __shfl_xor_sync(kFullMask, tot, 1);
                tot += __shfl_xor_sync(kFullMask, tot, 2);
                if constexpr (GT<TYPE>::IS_ONE) ai += tot;
                else ai += tot * dec.is0;
                if constexpr (GT<TYPE>::MINMODE == 1) {
                    int sum8 = gl_dp4a(xb.x, 0x01010101u, 0);
                    sum8 = gl_dp4a(xb.y, 0x01010101u, sum8);
                    int sl = (q < 2) ? sum8 : 0;
                    int sh = (q >= 2) ? sum8 : 0;
                    sl += __shfl_xor_sync(kFullMask, sl, 1);
                    sl += __shfl_xor_sync(kFullMask, sl, 2);
                    sh += __shfl_xor_sync(kFullMask, sh, 1);
                    sh += __shfl_xor_sync(kFullMask, sh, 2);
                    amin += dec.mn0i * sl + dec.mn1i * sh;
                } else if constexpr (GT<TYPE>::MINMODE == 2) {
                    int sum8 = gl_dp4a(xb.x, 0x01010101u, 0);
                    sum8 = gl_dp4a(xb.y, 0x01010101u, sum8);
                    sum8 += __shfl_xor_sync(kFullMask, sum8, 1);
                    sum8 += __shfl_xor_sync(kFullMask, sum8, 2);
                    amin += dec.mn0i * sum8;
                }
            }
            dfac = dec.dfac;
            dmin = dec.dmin;
        }
        if constexpr (!GT<TYPE>::PERCHUNK) {
            accf += static_cast<float>(ai) * (sx0 * dfac);
            if constexpr (GT<TYPE>::MINMODE != 0)
                accf -= static_cast<float>(amin) * (sx0 * dmin);
        }
        if (blk + 1 < bend) {
            gl_cp_wait0();
            __syncwarp();
        }
    }
    if (q == 0 && wr < rows) {
        if (splits == 1) y[wr] = accf;
        else partial[static_cast<size_t>(s) * rows + wr] = accf;
    }
}

__global__ void __launch_bounds__(128) gl_q5_gemv_kernel(const uint8_t* __restrict__ w, int rows,
                                                         int cols, const int8_t* __restrict__ xq,
                                                         const float* __restrict__ sx,
                                                         float* __restrict__ y,
                                                         float* __restrict__ partial, int splits) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = lane >> 2;
    const int q = lane & 3;
    const int strip = blockIdx.x * 4 + warp;
    const int NB = cols >> 8;
    const int s = blockIdx.y;
    const int bstart = (s * NB) / splits;
    const int bend = ((s + 1) * NB) / splits;
    float acc = 0.f;
    for (int blk = bstart; blk < bend; ++blk) {
        const uint8_t* sp = w + (static_cast<size_t>(strip) * NB + blk) * Q5_STRIP_BYTES;
        const float df = *reinterpret_cast<const float*>(sp + 1344 + r * 4);
        const float sxb = sx[blk];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(sp + g * 128 + lane * 4);
            const uint32_t lo = packed & 0x0F0F0F0Fu;
            const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
            const uint32_t r0 = __byte_perm(lo, hi, 0x5140);
            const uint32_t r1 = __byte_perm(lo, hi, 0x7362);
            const uint32_t m = sp[1024 + g * 32 + lane];
            const uint32_t b0 = r0 | ((((m & 15u) * 0x00204081u) & 0x01010101u) * 0xF0u);
            const uint32_t b1 = r1 | (((((m >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 0xF0u);
            const int isg = sp[1280 + g * 8 + r];
            const uint2 xb = *reinterpret_cast<const uint2*>(xq + (blk << 8) + (g << 5) + (q << 3));
            int dot = gl_dp4a(b0, xb.x, 0);
            dot = gl_dp4a(b1, xb.y, dot);
            dot += __shfl_xor_sync(kFullMask, dot, 1);
            dot += __shfl_xor_sync(kFullMask, dot, 2);
            acc += static_cast<float>(dot) * (static_cast<float>(isg) * df * sxb);
        }
    }
    const int row = strip * 8 + r;
    if (q == 0 && row < rows) {
        if (splits == 1) y[row] = acc;
        else partial[static_cast<size_t>(s) * rows + row] = acc;
    }
}

__global__ void gl_reduce_kernel(const float* __restrict__ partial, float* __restrict__ out, int rows,
                                 int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float v = 0.f;
    for (int s = 0; s < splits; ++s) v += partial[static_cast<size_t>(s) * rows + i];
    out[i] = v;
}

__global__ void gl_gemm_reduce_kernel(const float* __restrict__ partial, float* __restrict__ y,
                                     int Treal, int rows, int Tpad, int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = Treal * rows;
    if (i >= total) return;
    float v = 0.f;
    for (int s = 0; s < splits; ++s) v += partial[static_cast<size_t>(s) * Tpad * rows + i];
    y[i] = v;
}

// ---------- GEMM (prefill/verify): IMMA m16n8k32, cp.async двойная буферизация A и весов ----------
template <int TYPE, int MAXT, int NT, bool SPLITK>
__global__ void __launch_bounds__(128, 2) gl_gemm_kernel(const uint8_t* __restrict__ w, int rows,
                                                        int cols, int row_bytes,
                                                        const int8_t* __restrict__ xq,
                                                        const float* __restrict__ sx,
                                                        float* __restrict__ y, int Treal, int Tpad,
                                                        float* __restrict__ partial, int splits) {
    constexpr int TC = MAXT * 16;
    constexpr int KTILE = 128;
    constexpr int SB = GT<TYPE>::SB;
    constexpr int SB16 = SB / 16;
    constexpr int RB256 = GT<TYPE>::RB256;
    constexpr int NR = NT * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int r = lane >> 2;
    const int q = lane & 3;
    const int src0 = 8 * q, src1 = 8 * q + 4;
    const int tokbase = blockIdx.y * TC;
    const int wr_base = blockIdx.x * NR + warp * (NT * 8);
    const int lut_iq4 = (lane < 16) ? static_cast<int>(kGlIq4Nl[lane]) : 0;
    const int NB = cols >> 8;
    (void)row_bytes;
    const int split = SPLITK ? static_cast<int>(blockIdx.z) : 0;
    const int bstart = SPLITK ? (split * NB) / splits : 0;
    const int bend = SPLITK ? ((split + 1) * NB) / splits : NB;
    int wr[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) wr[nt] = wr_base + nt * 8 + r;

    __shared__ __align__(16) int8_t smem[2][4 * TC * 32];
    __shared__ __align__(8) uint8_t sgrid[GlGridTrait<TYPE>::BYTES ? GlGridTrait<TYPE>::BYTES : 8];
    if constexpr (GlGridTrait<TYPE>::BYTES > 0) gl_load_grid<TYPE>(sgrid);
    __shared__ __align__(16) int8_t wsm[2][4][NT * 8 * SB];
    int8_t* wb[2] = {&wsm[0][warp][0], &wsm[1][warp][0]};
    auto issue_tile = [&](int tile, int buf) {
        const int nchunks = TC * 8;
        const int8_t* base = reinterpret_cast<const int8_t*>(xq) +
                             (static_cast<size_t>(tile) * Tpad + tokbase) * 128;
        for (int idx = tid; idx < nchunks; idx += 128) {
            gl_cp_async16_ca(&smem[buf][idx * 16], base + idx * 16);
        }
        gl_cp_commit();
    };
    auto issue_w = [&](int blk, int buf) {
        constexpr int NW = NT * 8 * SB16;
        for (int idx = lane; idx < NW; idx += 32) {
            const int row = idx / SB16;
            const int off = (idx - row * SB16) * 16;
            const int gr0 = wr_base + row;
            const bool valid = gr0 < rows;
            const int gr = valid ? gr0 : 0;
            const int row_tile = gr >> 6, rin = gr & 63;
            const uint8_t* gp = w + (((static_cast<size_t>(row_tile) * NB + blk) * 64 + rin) * SB) + off;
            gl_cp_async16_z(wb[buf] + row * SB + off, gp, valid ? 16 : 0);
        }
        gl_cp_commit();
    };
    float acc[NT][MAXT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int tp = 0; tp < MAXT; ++tp)
            acc[nt][tp][0] = acc[nt][tp][1] = acc[nt][tp][2] = acc[nt][tp][3] = 0.f;
    issue_tile(bstart * 2, 0);
    issue_w(bstart, 0);
    gl_cp_wait0();
    __syncthreads();

    for (int blk = bstart; blk < bend; ++blk) {
        const int wcur = (blk - bstart) & 1;
        const bool has_next = (blk + 1 < bend);
        issue_tile(blk * 2 + 1, 1);
        if (has_next) issue_w(blk + 1, 1 - wcur);
        int ai[NT][MAXT][4];
        int amin[NT][MAXT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int tp = 0; tp < MAXT; ++tp) {
                ai[nt][tp][0] = ai[nt][tp][1] = ai[nt][tp][2] = ai[nt][tp][3] = 0;
                if constexpr (GT<TYPE>::MINMODE != 0)
                    amin[nt][tp][0] = amin[nt][tp][1] = amin[nt][tp][2] = amin[nt][tp][3] = 0;
            }
        GlDecI dec_last[NT];
#pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            if (phase == 1) {
                if (has_next) gl_cp_wait1(); else gl_cp_wait0();
                __syncthreads();
                if (has_next) issue_tile(blk * 2 + 2, 0);
            }
            const int8_t* sbuf = has_next ? &smem[phase == 0 ? 0 : 1][0] : &smem[phase == 0 ? 0 : 1][0];
            (void)sbuf;
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const int off = phase * 128 + ib * 32;
                const int8_t* chunk = &smem[phase][0];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint8_t* sb = reinterpret_cast<const uint8_t*>(wb[wcur]) + (nt * 8 + r) * SB;
                    GlDecI dec = gl_decode_sb<TYPE>(sb, off, q, lut_iq4, sgrid);
                    if (phase == 1 && ib == 3) dec_last[nt] = dec;
                    if constexpr (GT<TYPE>::SPLIT16) {
                        const int is0_n0 = __shfl_sync(kFullMask, dec.is0, src0);
                        const int is0_n1 = __shfl_sync(kFullMask, dec.is0, src1);
                        const int is1_n0 = __shfl_sync(kFullMask, dec.is1, src0);
                        const int is1_n1 = __shfl_sync(kFullMask, dec.is1, src1);
#pragma unroll
                        for (int tp = 0; tp < MAXT; ++tp) {
                            const int tl0 = tp * 16 + r;
                            const uint2 xa = *reinterpret_cast<const uint2*>(chunk + tl0 * 128 + ib * 32 + q * 8);
                            const uint2 xb = *reinterpret_cast<const uint2*>(chunk + (tl0 + 8) * 128 + ib * 32 + q * 8);
                            int dlo[4] = {0, 0, 0, 0}, dhi[4] = {0, 0, 0, 0};
                            gl_mma8(dlo, xa.x, xb.x, xa.y, xb.y, (q < 2) ? dec.b0 : 0, (q < 2) ? dec.b1 : 0);
                            gl_mma8(dhi, xa.x, xb.x, xa.y, xb.y, (q >= 2) ? dec.b0 : 0, (q >= 2) ? dec.b1 : 0);
                            ai[nt][tp][0] += dlo[0] * is0_n0 + dhi[0] * is1_n0;
                            ai[nt][tp][1] += dlo[1] * is0_n1 + dhi[1] * is1_n1;
                            ai[nt][tp][2] += dlo[2] * is0_n0 + dhi[2] * is1_n0;
                            ai[nt][tp][3] += dlo[3] * is0_n1 + dhi[3] * is1_n1;
                        }
                    } else {
                        int is_n0 = 1, is_n1 = 1;
                        if constexpr (!GT<TYPE>::IS_ONE) {
                            is_n0 = __shfl_sync(kFullMask, dec.is0, src0);
                            is_n1 = __shfl_sync(kFullMask, dec.is0, src1);
                        }
                        int mn0l = 0, mn0h = 0, mn1l = 0, mn1h = 0;
                        if constexpr (GT<TYPE>::MINMODE == 1) {
                            mn0l = __shfl_sync(kFullMask, dec.mn0i, src0);
                            mn0h = __shfl_sync(kFullMask, dec.mn1i, src0);
                            mn1l = __shfl_sync(kFullMask, dec.mn0i, src1);
                            mn1h = __shfl_sync(kFullMask, dec.mn1i, src1);
                        } else if constexpr (GT<TYPE>::MINMODE == 2) {
                            mn0l = __shfl_sync(kFullMask, dec.mn0i, src0);
                            mn1l = __shfl_sync(kFullMask, dec.mn0i, src1);
                        }
                        if constexpr (GT<TYPE>::PERCHUNK) {
                            const float df0 = __shfl_sync(kFullMask, dec.dfac, src0);
                            const float df1 = __shfl_sync(kFullMask, dec.dfac, src1);
#pragma unroll
                            for (int tp = 0; tp < MAXT; ++tp) {
                                const int tl0 = tp * 16 + r;
                                const uint2 xa = *reinterpret_cast<const uint2*>(chunk + tl0 * 128 + ib * 32 + q * 8);
                                const uint2 xb = *reinterpret_cast<const uint2*>(chunk + (tl0 + 8) * 128 + ib * 32 + q * 8);
                                int d[4] = {0, 0, 0, 0};
                                gl_mma8(d, xa.x, xb.x, xa.y, xb.y, dec.b0, dec.b1);
                                const float s0 = sx[static_cast<size_t>(blk) * Tpad + tokbase + tl0];
                                const float s1 = sx[static_cast<size_t>(blk) * Tpad + tokbase + tl0 + 8];
                                acc[nt][tp][0] += static_cast<float>(d[0]) * (s0 * df0);
                                acc[nt][tp][1] += static_cast<float>(d[1]) * (s0 * df1);
                                acc[nt][tp][2] += static_cast<float>(d[2]) * (s1 * df0);
                                acc[nt][tp][3] += static_cast<float>(d[3]) * (s1 * df1);
                            }
                        } else {
#pragma unroll
                            for (int tp = 0; tp < MAXT; ++tp) {
                                const int tl0 = tp * 16 + r;
                                const uint2 xa = *reinterpret_cast<const uint2*>(chunk + tl0 * 128 + ib * 32 + q * 8);
                                const uint2 xb = *reinterpret_cast<const uint2*>(chunk + (tl0 + 8) * 128 + ib * 32 + q * 8);
                                int d[4] = {0, 0, 0, 0};
                                gl_mma8(d, xa.x, xb.x, xa.y, xb.y, dec.b0, dec.b1);
                                if constexpr (GT<TYPE>::IS_ONE) {
                                    ai[nt][tp][0] += d[0];
                                    ai[nt][tp][1] += d[1];
                                    ai[nt][tp][2] += d[2];
                                    ai[nt][tp][3] += d[3];
                                } else {
                                    ai[nt][tp][0] += d[0] * is_n0;
                                    ai[nt][tp][1] += d[1] * is_n1;
                                    ai[nt][tp][2] += d[2] * is_n0;
                                    ai[nt][tp][3] += d[3] * is_n1;
                                }
                                if constexpr (GT<TYPE>::MINMODE == 1) {
                                    int s0 = gl_dp4a(xa.x, 0x01010101u, 0) + gl_dp4a(xa.y, 0x01010101u, 0);
                                    int s1 = gl_dp4a(xb.x, 0x01010101u, 0) + gl_dp4a(xb.y, 0x01010101u, 0);
                                    const int bl = r << 2;
                                    const int lo0 = __shfl_sync(kFullMask, s0, bl) + __shfl_sync(kFullMask, s0, bl + 1);
                                    const int hi0 = __shfl_sync(kFullMask, s0, bl + 2) + __shfl_sync(kFullMask, s0, bl + 3);
                                    const int lo1 = __shfl_sync(kFullMask, s1, bl) + __shfl_sync(kFullMask, s1, bl + 1);
                                    const int hi1 = __shfl_sync(kFullMask, s1, bl + 2) + __shfl_sync(kFullMask, s1, bl + 3);
                                    amin[nt][tp][0] += mn0l * lo0 + mn0h * hi0;
                                    amin[nt][tp][1] += mn1l * lo0 + mn1h * hi0;
                                    amin[nt][tp][2] += mn0l * lo1 + mn0h * hi1;
                                    amin[nt][tp][3] += mn1l * lo1 + mn1h * hi1;
                                } else if constexpr (GT<TYPE>::MINMODE == 2) {
                                    int s0 = gl_dp4a(xa.x, 0x01010101u, 0) + gl_dp4a(xa.y, 0x01010101u, 0);
                                    int s1 = gl_dp4a(xb.x, 0x01010101u, 0) + gl_dp4a(xb.y, 0x01010101u, 0);
                                    s0 += __shfl_xor_sync(kFullMask, s0, 1);
                                    s0 += __shfl_xor_sync(kFullMask, s0, 2);
                                    s1 += __shfl_xor_sync(kFullMask, s1, 1);
                                    s1 += __shfl_xor_sync(kFullMask, s1, 2);
                                    amin[nt][tp][0] += mn0l * s0;
                                    amin[nt][tp][1] += mn1l * s0;
                                    amin[nt][tp][2] += mn0l * s1;
                                    amin[nt][tp][3] += mn1l * s1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (!GT<TYPE>::PERCHUNK) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float df_n0 = __shfl_sync(kFullMask, dec_last[nt].dfac, src0);
                const float df_n1 = __shfl_sync(kFullMask, dec_last[nt].dfac, src1);
                float dm_n0 = 0.f, dm_n1 = 0.f;
                if constexpr (GT<TYPE>::MINMODE != 0) {
                    dm_n0 = __shfl_sync(kFullMask, dec_last[nt].dmin, src0);
                    dm_n1 = __shfl_sync(kFullMask, dec_last[nt].dmin, src1);
                }
#pragma unroll
                for (int tp = 0; tp < MAXT; ++tp) {
                    const int tl0 = tp * 16 + r;
                    const float sx0 = sx[static_cast<size_t>(blk) * Tpad + tokbase + tl0];
                    const float sx1 = sx[static_cast<size_t>(blk) * Tpad + tokbase + tl0 + 8];
                    acc[nt][tp][0] += static_cast<float>(ai[nt][tp][0]) * (sx0 * df_n0);
                    acc[nt][tp][1] += static_cast<float>(ai[nt][tp][1]) * (sx0 * df_n1);
                    acc[nt][tp][2] += static_cast<float>(ai[nt][tp][2]) * (sx1 * df_n0);
                    acc[nt][tp][3] += static_cast<float>(ai[nt][tp][3]) * (sx1 * df_n1);
                    if constexpr (GT<TYPE>::MINMODE != 0) {
                        acc[nt][tp][0] -= static_cast<float>(amin[nt][tp][0]) * (sx0 * dm_n0);
                        acc[nt][tp][1] -= static_cast<float>(amin[nt][tp][1]) * (sx0 * dm_n1);
                        acc[nt][tp][2] -= static_cast<float>(amin[nt][tp][2]) * (sx1 * dm_n0);
                        acc[nt][tp][3] -= static_cast<float>(amin[nt][tp][3]) * (sx1 * dm_n1);
                    }
                }
            }
        }
        if (has_next) {
            gl_cp_wait0();
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n0 = 2 * q, n1 = n0 + 1;
        const int row0 = wr_base + nt * 8 + n0, row1 = row0 + 1;
#pragma unroll
        for (int tp = 0; tp < MAXT; ++tp) {
            const int tok0 = tokbase + tp * 16 + r;
            const int tok1 = tok0 + 8;
            float* base = SPLITK ? (partial + static_cast<size_t>(split) * Tpad * rows) : y;
            if (tok0 < Treal) {
                float* dst = base + static_cast<size_t>(tok0) * rows;
                if (row0 < rows) dst[row0] = acc[nt][tp][0];
                if (row1 < rows) dst[row1] = acc[nt][tp][1];
            }
            if (tok1 < Treal) {
                float* dst = base + static_cast<size_t>(tok1) * rows;
                if (row0 < rows) dst[row0] = acc[nt][tp][2];
                if (row1 < rows) dst[row1] = acc[nt][tp][3];
            }
        }
    }
    (void)Tpad;
}


// ---------- Q5G32: веса читаются из strip-раскладки в регистры по группам ----------
template <int MAXT, int NT, bool SPLITK>
__global__ void __launch_bounds__(128, 2) gl_q5_gemm_kernel(
    const uint8_t* __restrict__ w, int rows, int cols,
    const int8_t* __restrict__ xq, const float* __restrict__ sx,
    float* __restrict__ y, int Treal, int Tpad,
    float* __restrict__ partial, int splits, int tok_start) {
    constexpr int TC = MAXT * 16;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int r = lane >> 2;
    const int q = lane & 3;
    const int src0 = 8 * q, src1 = 8 * q + 4;
    const int tokbase = tok_start + blockIdx.y * TC;
    const int wr_base = blockIdx.x * (NT * 32) + warp * (NT * 8);
    const int strip0 = wr_base >> 3;
    const int NB = cols >> 8;
    const int split = SPLITK ? static_cast<int>(blockIdx.z) : 0;
    const int bstart = SPLITK ? (split * NB) / splits : 0;
    const int bend = SPLITK ? ((split + 1) * NB) / splits : NB;

    __shared__ __align__(16) int8_t smem[2][TC * 128];
    auto issue_a = [&](int tile, int buf) {
        constexpr int nchunks = TC * 8;
        const int8_t* base = reinterpret_cast<const int8_t*>(xq) +
                             (static_cast<size_t>(tile) * Tpad + tokbase) * 128;
        for (int idx = tid; idx < nchunks; idx += 128)
            gl_cp_async16(&smem[buf][idx * 16], base + idx * 16);
        gl_cp_commit();
    };

    float acc[NT][MAXT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int tp = 0; tp < MAXT; ++tp)
            acc[nt][tp][0] = acc[nt][tp][1] = acc[nt][tp][2] = acc[nt][tp][3] = 0.f;

    issue_a(bstart * 2, 0);
    gl_cp_wait0();
    __syncthreads();

    for (int blk = bstart; blk < bend; ++blk) {
        const bool has_next = (blk + 1 < bend);
        issue_a(blk * 2 + 1, 1);
        int ai[NT][MAXT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int tp = 0; tp < MAXT; ++tp)
                ai[nt][tp][0] = ai[nt][tp][1] = ai[nt][tp][2] = ai[nt][tp][3] = 0;
        float df[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint8_t* sp = w + (static_cast<size_t>(strip0 + nt) * NB + blk) * Q5_STRIP_BYTES;
            df[nt] = *reinterpret_cast<const float*>(sp + 1344 + r * 4);
        }
#pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            if (phase == 1) {
                gl_cp_wait0();
                __syncthreads();
                if (has_next) issue_a((blk + 1) * 2, 0);
            }
            const int8_t* at = &smem[phase][0];
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const int g = phase * 4 + ib;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint8_t* sp = w + (static_cast<size_t>(strip0 + nt) * NB + blk) * Q5_STRIP_BYTES;
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(sp + g * 128 + lane * 4);
                    const uint32_t lo = packed & 0x0F0F0F0Fu;
                    const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
                    const uint32_t r0 = __byte_perm(lo, hi, 0x5140);
                    const uint32_t r1 = __byte_perm(lo, hi, 0x7362);
                    const uint32_t m = sp[1024 + g * 32 + lane];
                    const uint32_t b0 = r0 | ((((m & 15u) * 0x00204081u) & 0x01010101u) * 0xF0u);
                    const uint32_t b1 = r1 | (((((m >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 0xF0u);
                    const int isg = sp[1280 + g * 8 + r];
                    const int is_n0 = __shfl_sync(kFullMask, isg, src0);
                    const int is_n1 = __shfl_sync(kFullMask, isg, src1);
#pragma unroll
                    for (int tp = 0; tp < MAXT; ++tp) {
                        const int tl0 = tp * 16 + r;
                        const uint2 xa = *reinterpret_cast<const uint2*>(at + tl0 * 128 + ib * 32 + q * 8);
                        const uint2 xb = *reinterpret_cast<const uint2*>(at + (tl0 + 8) * 128 + ib * 32 + q * 8);
                        int d[4] = {0, 0, 0, 0};
                        gl_mma8(d, xa.x, xb.x, xa.y, xb.y, b0, b1);
                        ai[nt][tp][0] += d[0] * is_n0;
                        ai[nt][tp][1] += d[1] * is_n1;
                        ai[nt][tp][2] += d[2] * is_n0;
                        ai[nt][tp][3] += d[3] * is_n1;
                    }
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float df0 = __shfl_sync(kFullMask, df[nt], src0);
            const float df1 = __shfl_sync(kFullMask, df[nt], src1);
#pragma unroll
            for (int tp = 0; tp < MAXT; ++tp) {
                const int tok = tokbase + tp * 16 + r;
                const float s0 = sx[static_cast<size_t>(blk) * Tpad + tok];
                const float s1 = sx[static_cast<size_t>(blk) * Tpad + tok + 8];
                acc[nt][tp][0] += static_cast<float>(ai[nt][tp][0]) * (s0 * df0);
                acc[nt][tp][1] += static_cast<float>(ai[nt][tp][1]) * (s0 * df1);
                acc[nt][tp][2] += static_cast<float>(ai[nt][tp][2]) * (s1 * df0);
                acc[nt][tp][3] += static_cast<float>(ai[nt][tp][3]) * (s1 * df1);
            }
        }
        if (has_next) {
            gl_cp_wait0();
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n0 = 2 * q, n1 = n0 + 1;
        const int row0 = wr_base + nt * 8 + n0, row1 = row0 + 1;
#pragma unroll
        for (int tp = 0; tp < MAXT; ++tp) {
            const int tok0 = tokbase + tp * 16 + r;
            const int tok1 = tok0 + 8;
            float* base = SPLITK ? (partial + static_cast<size_t>(split) * Tpad * rows) : y;
            if (tok0 < Treal) {
                float* dst = base + static_cast<size_t>(tok0) * rows;
                if (row0 < rows) dst[row0] = acc[nt][tp][0];
                if (row1 < rows) dst[row1] = acc[nt][tp][1];
            }
            if (tok1 < Treal) {
                float* dst = base + static_cast<size_t>(tok1) * rows;
                if (row0 < rows) dst[row0] = acc[nt][tp][2];
                if (row1 < rows) dst[row1] = acc[nt][tp][3];
            }
        }
    }
}

// ---------- Q5G32 T16: strip-вес через cp.async в shared (двойная буферизация) ----------
template <bool SPLITK>
__global__ void __launch_bounds__(128, 2) gl_q5_gemm16_kernel(
    const uint8_t* __restrict__ w, int rows, int cols,
    const int8_t* __restrict__ xq, const float* __restrict__ sx,
    float* __restrict__ y, int Treal, int Tpad,
    float* __restrict__ partial, int splits) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int r = lane >> 2;
    const int q = lane & 3;
    const int src0 = 8 * q, src1 = 8 * q + 4;
    const int wr_base = blockIdx.x * 32 + warp * 8;
    const int strip0 = wr_base >> 3;
    const int NB = cols >> 8;
    const int split = SPLITK ? static_cast<int>(blockIdx.z) : 0;
    const int bstart = SPLITK ? (split * NB) / splits : 0;
    const int bend = SPLITK ? ((split + 1) * NB) / splits : NB;

    __shared__ __align__(16) int8_t sa[2][2][4 * 16 * 32];
    __shared__ __align__(16) int8_t wsm[2][4][Q5_STRIP_BYTES];
    auto issue_block = [&](int blk, int buf) {
        const int8_t* xbase = reinterpret_cast<const int8_t*>(xq);
        for (int phase = 0; phase < 2; ++phase) {
            const int tile = blk * 2 + phase;
            const int8_t* base = xbase + static_cast<size_t>(tile) * Tpad * 128;
            gl_cp_async16(&sa[buf][phase][tid * 16], base + tid * 16);
        }
        const uint8_t* src = w + (static_cast<size_t>(strip0) * NB + blk) * Q5_STRIP_BYTES;
        int8_t* dst = &wsm[buf][warp][0];
        for (int idx = lane; idx < Q5_STRIP_BYTES / 16; idx += 32)
            gl_cp_async16(dst + idx * 16, src + idx * 16);
        gl_cp_commit();
    };

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    issue_block(bstart, 0);
    gl_cp_wait0();
    __syncthreads();

    for (int blk = bstart; blk < bend; ++blk) {
        const int cur = (blk - bstart) & 1;
        const bool has_next = (blk + 1 < bend);
        if (has_next) issue_block(blk + 1, 1 - cur);
        int ai[4] = {0, 0, 0, 0};
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(&wsm[cur][warp][0]);
        const float df_my = *reinterpret_cast<const float*>(sp + 1344 + r * 4);
#pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            const int8_t* at = &sa[cur][phase][0];
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const int g = phase * 4 + ib;
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(sp + g * 128 + lane * 4);
                const uint32_t lo = packed & 0x0F0F0F0Fu;
                const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
                const uint32_t r0 = __byte_perm(lo, hi, 0x5140);
                const uint32_t r1 = __byte_perm(lo, hi, 0x7362);
                const uint32_t m = sp[1024 + g * 32 + lane];
                const uint32_t b0 = r0 | ((((m & 15u) * 0x00204081u) & 0x01010101u) * 0xF0u);
                const uint32_t b1 = r1 | (((((m >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 0xF0u);
                const int isg = sp[1280 + g * 8 + r];
                const int is_n0 = __shfl_sync(kFullMask, isg, src0);
                const int is_n1 = __shfl_sync(kFullMask, isg, src1);
                const uint2 xa = *reinterpret_cast<const uint2*>(at + r * 128 + ib * 32 + q * 8);
                const uint2 xb = *reinterpret_cast<const uint2*>(at + (r + 8) * 128 + ib * 32 + q * 8);
                int d[4] = {0, 0, 0, 0};
                gl_mma8(d, xa.x, xb.x, xa.y, xb.y, b0, b1);
                ai[0] += d[0] * is_n0;
                ai[1] += d[1] * is_n1;
                ai[2] += d[2] * is_n0;
                ai[3] += d[3] * is_n1;
            }
        }
        const float df0 = __shfl_sync(kFullMask, df_my, src0);
        const float df1 = __shfl_sync(kFullMask, df_my, src1);
        const float s0 = sx[static_cast<size_t>(blk) * Tpad + r];
        const float s1 = sx[static_cast<size_t>(blk) * Tpad + r + 8];
        acc[0] += static_cast<float>(ai[0]) * (s0 * df0);
        acc[1] += static_cast<float>(ai[1]) * (s0 * df1);
        acc[2] += static_cast<float>(ai[2]) * (s1 * df0);
        acc[3] += static_cast<float>(ai[3]) * (s1 * df1);
        if (has_next) {
            gl_cp_wait0();
            __syncthreads();
        }
    }

    const int n0 = 2 * q, n1 = n0 + 1;
    const int row0 = wr_base + n0, row1 = row0 + 1;
    float* base = SPLITK ? (partial + static_cast<size_t>(split) * Tpad * rows) : y;
    if (r < Treal) {
        float* dst = base + static_cast<size_t>(r) * rows;
        if (row0 < rows) dst[row0] = acc[0];
        if (row1 < rows) dst[row1] = acc[1];
    }
    if (r + 8 < Treal) {
        float* dst = base + static_cast<size_t>(r + 8) * rows;
        if (row0 < rows) dst[row0] = acc[2];
        if (row1 < rows) dst[row1] = acc[3];
    }
}

// ---------- T16 (verify): специализированный pipeline с полной двойной буферизацией блока ----------
template <int TYPE, int NT, bool SPLITK>
__global__ void __launch_bounds__(128, 2) gl_gemm16_kernel(const uint8_t* __restrict__ w, int rows,
                                                           int cols, int row_bytes,
                                                           const int8_t* __restrict__ xq,
                                                           const float* __restrict__ sx,
                                                           float* __restrict__ y, int Treal, int Tpad,
                                                           float* __restrict__ partial, int splits) {
    constexpr int SB = GT<TYPE>::SB;
    constexpr int SB16 = SB / 16;
    constexpr int NR = NT * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int r = lane >> 2;
    const int q = lane & 3;
    const int src0 = 8 * q, src1 = 8 * q + 4;
    const int wr_base = blockIdx.x * NR + warp * (NT * 8);
    const int lut_iq4 = (lane < 16) ? static_cast<int>(kGlIq4Nl[lane]) : 0;
    const int NB = cols >> 8;
    (void)row_bytes;
    const int split = SPLITK ? static_cast<int>(blockIdx.z) : 0;
    const int bstart = SPLITK ? (split * NB) / splits : 0;
    const int bend = SPLITK ? ((split + 1) * NB) / splits : NB;

    __shared__ __align__(16) int8_t sa[2][2][4 * 16 * 32];
    __shared__ __align__(8) uint8_t sgrid[GlGridTrait<TYPE>::BYTES ? GlGridTrait<TYPE>::BYTES : 8];
    if constexpr (GlGridTrait<TYPE>::BYTES > 0) gl_load_grid<TYPE>(sgrid);
    __shared__ __align__(16) int8_t wsm[2][4][NT * 8 * SB];
    int8_t* wb[2] = {&wsm[0][warp][0], &wsm[1][warp][0]};

    auto issue_block = [&](int blk, int buf) {
        const int8_t* xbase = reinterpret_cast<const int8_t*>(xq);
        for (int phase = 0; phase < 2; ++phase) {
            const int tile = blk * 2 + phase;
            const int8_t* base = xbase + static_cast<size_t>(tile) * Tpad * 128;
            gl_cp_async16(&sa[buf][phase][tid * 16], base + tid * 16);
        }
        constexpr int NW = NT * 8 * SB16;
        for (int idx = lane; idx < NW; idx += 32) {
            const int row = idx / SB16;
            const int off = (idx - row * SB16) * 16;
            const int gr0 = wr_base + row;
            const bool valid = gr0 < rows;
            const int gr = valid ? gr0 : 0;
            const int row_tile = gr >> 6, rin = gr & 63;
            const uint8_t* gp = w + (((static_cast<size_t>(row_tile) * NB + blk) * 64 + rin) * SB) + off;
            gl_cp_async16_z(wb[buf] + row * SB + off, gp, valid ? 16 : 0);
        }
        gl_cp_commit();
    };

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    issue_block(bstart, 0);
    gl_cp_wait0();
    __syncthreads();

    for (int blk = bstart; blk < bend; ++blk) {
        const int cur = (blk - bstart) & 1;
        const bool has_next = (blk + 1 < bend);
        if (has_next) issue_block(blk + 1, 1 - cur);
        int ai[NT][4];
        int amin[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            ai[nt][0] = ai[nt][1] = ai[nt][2] = ai[nt][3] = 0;
            if constexpr (GT<TYPE>::MINMODE != 0)
                amin[nt][0] = amin[nt][1] = amin[nt][2] = amin[nt][3] = 0;
        }
        GlDecI dec_last[NT];
#pragma unroll
        for (int phase = 0; phase < 2; ++phase) {
            const int8_t* at = &sa[cur][phase][0];
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const int off = phase * 128 + ib * 32;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint8_t* sb = reinterpret_cast<const uint8_t*>(wb[cur]) + (nt * 8 + r) * SB;
                    GlDecI dec = gl_decode_sb<TYPE>(sb, off, q, lut_iq4, sgrid);
                    if (phase == 1 && ib == 3) dec_last[nt] = dec;
                    const int aoff = r * 128 + ib * 32 + q * 8;
                    const uint2 xa = *reinterpret_cast<const uint2*>(at + aoff);
                    const uint2 xb = *reinterpret_cast<const uint2*>(at + aoff + 8 * 128);
                    if constexpr (GT<TYPE>::SPLIT16) {
                        const int is0_n0 = __shfl_sync(kFullMask, dec.is0, src0);
                        const int is0_n1 = __shfl_sync(kFullMask, dec.is0, src1);
                        const int is1_n0 = __shfl_sync(kFullMask, dec.is1, src0);
                        const int is1_n1 = __shfl_sync(kFullMask, dec.is1, src1);
                        int dlo[4] = {0, 0, 0, 0}, dhi[4] = {0, 0, 0, 0};
                        gl_mma8(dlo, xa.x, xb.x, xa.y, xb.y, (q < 2) ? dec.b0 : 0, (q < 2) ? dec.b1 : 0);
                        gl_mma8(dhi, xa.x, xb.x, xa.y, xb.y, (q >= 2) ? dec.b0 : 0, (q >= 2) ? dec.b1 : 0);
                        ai[nt][0] += dlo[0] * is0_n0 + dhi[0] * is1_n0;
                        ai[nt][1] += dlo[1] * is0_n1 + dhi[1] * is1_n1;
                        ai[nt][2] += dlo[2] * is0_n0 + dhi[2] * is1_n0;
                        ai[nt][3] += dlo[3] * is0_n1 + dhi[3] * is1_n1;
                    } else if constexpr (GT<TYPE>::PERCHUNK) {
                        const float df0 = __shfl_sync(kFullMask, dec.dfac, src0);
                        const float df1 = __shfl_sync(kFullMask, dec.dfac, src1);
                        int d[4] = {0, 0, 0, 0};
                        gl_mma8(d, xa.x, xb.x, xa.y, xb.y, dec.b0, dec.b1);
                        const float s0 = sx[static_cast<size_t>(blk) * Tpad + r];
                        const float s1 = sx[static_cast<size_t>(blk) * Tpad + r + 8];
                        acc[nt][0] += static_cast<float>(d[0]) * (s0 * df0);
                        acc[nt][1] += static_cast<float>(d[1]) * (s0 * df1);
                        acc[nt][2] += static_cast<float>(d[2]) * (s1 * df0);
                        acc[nt][3] += static_cast<float>(d[3]) * (s1 * df1);
                    } else {
                        int is_n0 = 1, is_n1 = 1;
                        if constexpr (!GT<TYPE>::IS_ONE) {
                            is_n0 = __shfl_sync(kFullMask, dec.is0, src0);
                            is_n1 = __shfl_sync(kFullMask, dec.is0, src1);
                        }
                        int mn0l = 0, mn0h = 0, mn1l = 0, mn1h = 0;
                        if constexpr (GT<TYPE>::MINMODE == 1) {
                            mn0l = __shfl_sync(kFullMask, dec.mn0i, src0);
                            mn0h = __shfl_sync(kFullMask, dec.mn1i, src0);
                            mn1l = __shfl_sync(kFullMask, dec.mn0i, src1);
                            mn1h = __shfl_sync(kFullMask, dec.mn1i, src1);
                        } else if constexpr (GT<TYPE>::MINMODE == 2) {
                            mn0l = __shfl_sync(kFullMask, dec.mn0i, src0);
                            mn1l = __shfl_sync(kFullMask, dec.mn0i, src1);
                        }
                        int d[4] = {0, 0, 0, 0};
                        gl_mma8(d, xa.x, xb.x, xa.y, xb.y, dec.b0, dec.b1);
                        if constexpr (GT<TYPE>::IS_ONE) {
                            ai[nt][0] += d[0]; ai[nt][1] += d[1]; ai[nt][2] += d[2]; ai[nt][3] += d[3];
                        } else {
                            ai[nt][0] += d[0] * is_n0; ai[nt][1] += d[1] * is_n1;
                            ai[nt][2] += d[2] * is_n0; ai[nt][3] += d[3] * is_n1;
                        }
                        if constexpr (GT<TYPE>::MINMODE == 1) {
                            int s0 = gl_dp4a(xa.x, 0x01010101u, 0) + gl_dp4a(xa.y, 0x01010101u, 0);
                            int s1 = gl_dp4a(xb.x, 0x01010101u, 0) + gl_dp4a(xb.y, 0x01010101u, 0);
                            const int bl = r << 2;
                            const int lo0 = __shfl_sync(kFullMask, s0, bl) + __shfl_sync(kFullMask, s0, bl + 1);
                            const int hi0 = __shfl_sync(kFullMask, s0, bl + 2) + __shfl_sync(kFullMask, s0, bl + 3);
                            const int lo1 = __shfl_sync(kFullMask, s1, bl) + __shfl_sync(kFullMask, s1, bl + 1);
                            const int hi1 = __shfl_sync(kFullMask, s1, bl + 2) + __shfl_sync(kFullMask, s1, bl + 3);
                            amin[nt][0] += mn0l * lo0 + mn0h * hi0;
                            amin[nt][1] += mn1l * lo0 + mn1h * hi0;
                            amin[nt][2] += mn0l * lo1 + mn0h * hi1;
                            amin[nt][3] += mn1l * lo1 + mn1h * hi1;
                        } else if constexpr (GT<TYPE>::MINMODE == 2) {
                            int s0 = gl_dp4a(xa.x, 0x01010101u, 0) + gl_dp4a(xa.y, 0x01010101u, 0);
                            int s1 = gl_dp4a(xb.x, 0x01010101u, 0) + gl_dp4a(xb.y, 0x01010101u, 0);
                            s0 += __shfl_xor_sync(kFullMask, s0, 1); s0 += __shfl_xor_sync(kFullMask, s0, 2);
                            s1 += __shfl_xor_sync(kFullMask, s1, 1); s1 += __shfl_xor_sync(kFullMask, s1, 2);
                            amin[nt][0] += mn0l * s0; amin[nt][1] += mn1l * s0;
                            amin[nt][2] += mn0l * s1; amin[nt][3] += mn1l * s1;
                        }
                    }
                }
            }
        }
        if constexpr (!GT<TYPE>::PERCHUNK) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float df_n0 = __shfl_sync(kFullMask, dec_last[nt].dfac, src0);
                const float df_n1 = __shfl_sync(kFullMask, dec_last[nt].dfac, src1);
                float dm_n0 = 0.f, dm_n1 = 0.f;
                if constexpr (GT<TYPE>::MINMODE != 0) {
                    dm_n0 = __shfl_sync(kFullMask, dec_last[nt].dmin, src0);
                    dm_n1 = __shfl_sync(kFullMask, dec_last[nt].dmin, src1);
                }
                const float sx0 = sx[static_cast<size_t>(blk) * Tpad + r];
                const float sx1 = sx[static_cast<size_t>(blk) * Tpad + r + 8];
                acc[nt][0] += static_cast<float>(ai[nt][0]) * (sx0 * df_n0);
                acc[nt][1] += static_cast<float>(ai[nt][1]) * (sx0 * df_n1);
                acc[nt][2] += static_cast<float>(ai[nt][2]) * (sx1 * df_n0);
                acc[nt][3] += static_cast<float>(ai[nt][3]) * (sx1 * df_n1);
                if constexpr (GT<TYPE>::MINMODE != 0) {
                    acc[nt][0] -= static_cast<float>(amin[nt][0]) * (sx0 * dm_n0);
                    acc[nt][1] -= static_cast<float>(amin[nt][1]) * (sx0 * dm_n1);
                    acc[nt][2] -= static_cast<float>(amin[nt][2]) * (sx1 * dm_n0);
                    acc[nt][3] -= static_cast<float>(amin[nt][3]) * (sx1 * dm_n1);
                }
            }
        }
        if (has_next) {
            gl_cp_wait0();
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n0 = 2 * q, n1 = n0 + 1;
        const int row0 = wr_base + nt * 8 + n0, row1 = row0 + 1;
        const int tok0 = r, tok1 = r + 8;
        float* base = SPLITK ? (partial + static_cast<size_t>(split) * Tpad * rows) : y;
        if (tok0 < Treal) {
            float* dst = base + static_cast<size_t>(tok0) * rows;
            if (row0 < rows) dst[row0] = acc[nt][0];
            if (row1 < rows) dst[row1] = acc[nt][1];
        }
        if (tok1 < Treal) {
            float* dst = base + static_cast<size_t>(tok1) * rows;
            if (row0 < rows) dst[row0] = acc[nt][2];
            if (row1 < rows) dst[row1] = acc[nt][3];
        }
    }
}

}  // namespace

void glimmer_convert_q5g32(const void* raw, uint32_t type, int rows, int cols,
                           size_t raw_row_bytes, void* out, cudaStream_t stream) {
    const int NB = cols >> 8;
    const int strips = (rows + 7) >> 3;
    gl_convert_q5g32_kernel<<<strips * NB, 256, 0, stream>>>(
        static_cast<const uint8_t*>(raw), rows, cols, type, raw_row_bytes,
        static_cast<uint8_t*>(out));
}

void glimmer_quantize_x(const float* x, int T, int Tpad, int K, int8_t* xq, float* sx,
                        cudaStream_t stream) {
    const int nb = (K + 255) / 256;
    gl_quantize_row_kernel<<<dim3(nb, Tpad), 256, 0, stream>>>(x, T, Tpad, K, xq, sx);
}

int glimmer_gemv_splits(int rows, int cols) {
    const int row_blocks = (rows + 31) / 32;
    const int nb = cols >> 8;
    int splits = 1;
    while (row_blocks * 4 * splits < 2048 && splits < 16 && splits < nb) splits <<= 1;
    return splits;
}

void glimmer_gemv_int8(const void* w, uint32_t type, int rows, int cols, int row_bytes,
                       const int8_t* xq, const float* sx, float* y, float* partial, int splits,
                       cudaStream_t stream) {
    const int row_blocks = (rows + 31) / 32;
    const uint8_t* wp = static_cast<const uint8_t*>(w);
    float* out = (splits > 1) ? partial : y;
    dim3 grid(row_blocks, splits);
    if (type == GL_Q5G32) {
        gl_q5_gemv_kernel<<<grid, 128, 0, stream>>>(wp, rows, cols, xq, sx, out, partial, splits);
        if (splits > 1) {
            const int blocks = (rows + 255) / 256;
            gl_reduce_kernel<<<blocks, 256, 0, stream>>>(partial, y, rows, splits);
        }
        return;
    }
#define GL_GEMV_CASE(T)                                                                          \
    case T:                                                                                      \
        gl_gemv_kernel<T><<<grid, 128, 0, stream>>>(wp, rows, cols, row_bytes, xq, sx, out,      \
                                                     partial, splits);                            \
        break;
    switch (type) {
        GL_GEMV_CASE(8)
        GL_GEMV_CASE(42)
        GL_GEMV_CASE(10)
        GL_GEMV_CASE(11)
        GL_GEMV_CASE(12)
        GL_GEMV_CASE(14)
        GL_GEMV_CASE(16)
        GL_GEMV_CASE(17)
        GL_GEMV_CASE(18)
        GL_GEMV_CASE(19)
        GL_GEMV_CASE(21)
        GL_GEMV_CASE(22)
        GL_GEMV_CASE(23)
        GL_GEMV_CASE(29)
        default: break;
    }
#undef GL_GEMV_CASE
    if (splits > 1) {
        const int blocks = (rows + 255) / 256;
        gl_reduce_kernel<<<blocks, 256, 0, stream>>>(partial, y, rows, splits);
    }
}

void glimmer_gemm_int8(const void* w, uint32_t type, int rows, int cols, int row_bytes,
                       const int8_t* xq, const float* sx, float* y, int T, int Tpad,
                       cudaStream_t stream, float* partial) {
    const uint8_t* wp = static_cast<const uint8_t*>(w);
    if (type == GL_Q5G32) {
        const int NB = cols >> 8;
        if (Tpad <= 16) {
            const int rb = (rows + 31) / 32;
            int sp = 1;
            if (partial && NB > 1) {
                sp = (rb >= 180) ? 1 : std::min(16, std::max(1, (400 + rb - 1) / rb));
                sp = std::min(sp, NB);
            }
            dim3 g(rb, 1, sp);
            if (sp > 1)
                gl_q5_gemm16_kernel<true><<<g, 128, 0, stream>>>(wp, rows, cols, xq, sx, partial,
                                                                 T, Tpad, partial, sp);
            else
                gl_q5_gemm16_kernel<false><<<g, 128, 0, stream>>>(wp, rows, cols, xq, sx, y,
                                                                  T, Tpad, nullptr, 1);
            if (sp > 1) {
                const int total = T * rows;
                gl_gemm_reduce_kernel<<<(total + 255) / 256, 256, 0, stream>>>(partial, y, T, rows,
                                                                                Tpad, sp);
            }
        } else {
            const int rb = (rows + 63) / 64;
            const int full = T / 128;
            const int rem = T - full * 128;
            if (full > 0 && rb * full >= 200) {
                dim3 g(rb, full);
                gl_q5_gemm_kernel<8, 2, false><<<g, 128, 0, stream>>>(
                    wp, rows, cols, xq, sx, y, T, Tpad, nullptr, 1, 0);
                if (rem > 0) {
                    dim3 gt(rb, (rem + 63) / 64);
                    gl_q5_gemm_kernel<4, 2, false><<<gt, 128, 0, stream>>>(
                        wp, rows, cols, xq, sx, y, T, Tpad, nullptr, 1, full * 128);
                }
            } else {
                dim3 g(rb, (T + 63) / 64);
                gl_q5_gemm_kernel<4, 2, false><<<g, 128, 0, stream>>>(
                    wp, rows, cols, xq, sx, y, T, Tpad, nullptr, 1, 0);
            }
        }
        return;
    }
    if (Tpad <= 16) {
        const int NB = cols >> 8;
#define GL_GEMM16_CASE(TT, NT)                                                                   \
    case TT: {                                                                                   \
        const int rb = (rows + NT * 32 - 1) / (NT * 32);                                         \
        int sp = 1;                                                                              \
        if (partial && NB > 1) {                                                                 \
            sp = (rb >= 400) ? 1 : std::min(16, std::max(1, (400 + rb - 1) / rb));               \
            sp = std::min(sp, NB);                                                               \
        }                                                                                        \
        dim3 g(rb, 1, sp);                                                                       \
        if (sp > 1)                                                                              \
            gl_gemm16_kernel<TT, NT, true><<<g, 128, 0, stream>>>(wp, rows, cols, row_bytes, xq, \
                                                                   sx, partial, T, Tpad, partial, sp); \
        else                                                                                     \
            gl_gemm16_kernel<TT, NT, false><<<g, 128, 0, stream>>>(wp, rows, cols, row_bytes, xq,\
                                                                    sx, y, T, Tpad, nullptr, 1); \
        if (sp > 1) {                                                                            \
            const int total = T * rows;                                                          \
            gl_gemm_reduce_kernel<<<(total + 255) / 256, 256, 0, stream>>>(partial, y, T, rows,  \
                                                                            Tpad, sp);            \
        }                                                                                        \
        break;                                                                                   \
    }
        switch (type) {
            GL_GEMM16_CASE(8, 1) GL_GEMM16_CASE(42, 1) GL_GEMM16_CASE(10, 1) GL_GEMM16_CASE(11, 1)
            GL_GEMM16_CASE(12, 1) GL_GEMM16_CASE(14, 1) GL_GEMM16_CASE(16, 1) GL_GEMM16_CASE(17, 1)
            GL_GEMM16_CASE(18, 1) GL_GEMM16_CASE(19, 1) GL_GEMM16_CASE(21, 1) GL_GEMM16_CASE(22, 1)
            GL_GEMM16_CASE(23, 1) GL_GEMM16_CASE(29, 1)
            default: return;
        }
#undef GL_GEMM16_CASE
    } else {
        const int row_blocks2 = (rows + 63) / 64;
        const int row_blocks1 = (rows + 31) / 32;
        const dim3 grid2(row_blocks2, (Tpad + 63) / 64);
        const dim3 grid1(row_blocks1, (Tpad + 63) / 64);
#define GL_GEMM4_CASE(TT, NT)                                                                    \
    case TT: {                                                                                   \
        const dim3 g = (NT == 2) ? grid2 : grid1;                                                \
        gl_gemm_kernel<TT, 4, NT, false><<<g, 128, 0, stream>>>(wp, rows, cols, row_bytes, xq, sx, \
                                                                y, T, Tpad, nullptr, 1);          \
        break;                                                                                   \
    }
        switch (type) {
            GL_GEMM4_CASE(8, 2) GL_GEMM4_CASE(42, 2) GL_GEMM4_CASE(10, 1) GL_GEMM4_CASE(11, 2)
            GL_GEMM4_CASE(12, 1) GL_GEMM4_CASE(14, 1) GL_GEMM4_CASE(16, 2) GL_GEMM4_CASE(17, 2)
            GL_GEMM4_CASE(18, 2) GL_GEMM4_CASE(19, 2) GL_GEMM4_CASE(21, 2) GL_GEMM4_CASE(22, 2)
            GL_GEMM4_CASE(23, 2) GL_GEMM4_CASE(29, 2)
            default: break;
        }
#undef GL_GEMM4_CASE
    }
}

}  // namespace zeus::cuda
