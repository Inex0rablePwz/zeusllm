// ZeusLLM — точный device-деквантизатор 16 подряд идущих элементов внутри суперблока (для prefill GEMM).
// Инвариант вызова: off_in_sb кратен 16 и (off_in_sb + 16) <= span (span = 32 для Q8_0, 256 для остальных квантов,
// для F32/BF16 передаётся указатель уже на нужные 16 элементов и off_in_sb = 0).
// Все смещения полей и формулы соответствуют src/quant.cpp; шаг суперблока задаётся вызывающим (Q6_K=224, IQ3_S=112 в VRAM).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "zeus/gguf.hpp"
#include "iq_tables_dev.cuh"

namespace zeus::cuda::pfdev {

// Все размеры блоков GGUF чётные, а поля внутри блоков лежат по чётным смещениям,
// поэтому uint16-загрузки всегда выровнены (uint32 собираем из двух uint16).
__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}
__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    return static_cast<uint32_t>(ld_u16(p)) | (static_cast<uint32_t>(ld_u16(p + 2)) << 16);
}
__device__ __forceinline__ float fp16_at(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16(p)));
}
__device__ __forceinline__ float bf16_bits(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    return __uint_as_float(u);
}

__device__ int8_t kPfIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ void scale_min_k(int k, const uint8_t* sc, int& s, int& m) {
    if (k < 4) {
        s = sc[k] & 63;
        m = sc[k + 4] & 63;
    } else {
        s = (sc[k + 4] & 15) | ((sc[k - 4] >> 6) << 4);
        m = (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4);
    }
}

// g1/g2 — по 4 байта (8 значений подряд: 0..3 из g1, 4..7 из g2); sg — битовая маска знаков бит j.
__device__ __forceinline__ void emit8_2x4(float* o, uint32_t g1, uint32_t g2, uint32_t sg, float d) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
        const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
        o[j] = (sg & (1u << j)) ? -d * v1 : d * v1;
        o[j + 4] = (sg & (1u << (j + 4))) ? -d * v2 : d * v2;
    }
}

// g — 8 байт (8 значений), sg — маска знаков бит 0..7.
__device__ __forceinline__ void emit8_u64(float* o, uint64_t g, uint32_t sg, float d) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = static_cast<float>((g >> (8 * j)) & 0xFFull);
        o[j] = (sg & (1u << j)) ? -d * v : d * v;
    }
}

// Деквант 16 значений. Для F32/BF16 sb указывает сразу на 16 элементов (off_in_sb игнорируется).
__device__ __forceinline__ void pf_deq16_impl(uint32_t type, const uint8_t* sb, int off_in_sb, float* out) {
    switch (type) {
        case 0:  // F32
            out[0] = reinterpret_cast<const float*>(sb)[0];   out[1] = reinterpret_cast<const float*>(sb)[1];
            out[2] = reinterpret_cast<const float*>(sb)[2];   out[3] = reinterpret_cast<const float*>(sb)[3];
            out[4] = reinterpret_cast<const float*>(sb)[4];   out[5] = reinterpret_cast<const float*>(sb)[5];
            out[6] = reinterpret_cast<const float*>(sb)[6];   out[7] = reinterpret_cast<const float*>(sb)[7];
            out[8] = reinterpret_cast<const float*>(sb)[8];   out[9] = reinterpret_cast<const float*>(sb)[9];
            out[10] = reinterpret_cast<const float*>(sb)[10]; out[11] = reinterpret_cast<const float*>(sb)[11];
            out[12] = reinterpret_cast<const float*>(sb)[12]; out[13] = reinterpret_cast<const float*>(sb)[13];
            out[14] = reinterpret_cast<const float*>(sb)[14]; out[15] = reinterpret_cast<const float*>(sb)[15];
            return;
        case 30: {  // BF16
            const uint16_t* h = reinterpret_cast<const uint16_t*>(sb);
#pragma unroll
            for (int i = 0; i < 16; ++i) out[i] = bf16_bits(h[i]);
            return;
        }
        case 8: {  // Q8_0 (34 Б, span 32)
            const float d = fp16_at(sb);
            const int8_t* qs = reinterpret_cast<const int8_t*>(sb + 2) + off_in_sb;
#pragma unroll
            for (int i = 0; i < 16; ++i) out[i] = d * static_cast<float>(qs[i]);
            return;
        }
        case 12: {  // Q4_K (144 Б)
            const float ds = fp16_at(sb), dm = fp16_at(sb + 2);
            const uint8_t* sc = sb + 4;
            const int c = off_in_sb >> 6, r = off_in_sb & 63, h = r >> 5, l0 = r & 31;
            int s, m;
            scale_min_k(2 * c + h, sc, s, m);
            const float dls = ds * static_cast<float>(s), dmm = dm * static_cast<float>(m);
            const uint8_t* q = sb + 16 + c * 32 + l0;
            if (h == 0) {
#pragma unroll
                for (int i = 0; i < 16; ++i) out[i] = dls * static_cast<float>(q[i] & 15) - dmm;
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) out[i] = dls * static_cast<float>(q[i] >> 4) - dmm;
            }
            return;
        }
        case 13: {  // Q5_K (176 Б)
            const float ds = fp16_at(sb), dm = fp16_at(sb + 2);
            const uint8_t* sc = sb + 4;
            const int c = off_in_sb >> 6, r = off_in_sb & 63, h = r >> 5, l0 = r & 31;
            int s, m;
            scale_min_k(2 * c + h, sc, s, m);
            const float dls = ds * static_cast<float>(s), dmm = dm * static_cast<float>(m);
            const uint32_t u = 1u << (2 * c + h);
            const uint8_t* qh = sb + 16 + l0;
            const uint8_t* ql = sb + 48 + c * 32 + l0;
            if (h == 0) {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    out[i] = dls * static_cast<float>((ql[i] & 15) + ((qh[i] & u) ? 16 : 0)) - dmm;
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    out[i] = dls * static_cast<float>((ql[i] >> 4) + ((qh[i] & u) ? 16 : 0)) - dmm;
            }
            return;
        }
        case 14: {  // Q6_K (шаг в VRAM 224 Б; d на +208, scales int8 на +192)
            const float ds = fp16_at(sb + 208);
            const int8_t* sc = reinterpret_cast<const int8_t*>(sb + 192);
            const int half = off_in_sb >> 7, r = off_in_sb & 127, sub = r >> 5, l0 = r & 31;
            const uint8_t* ql = sb + 64 * half + l0;
            const uint8_t* qh = sb + 128 + 32 * half + l0;
            const float dls = ds * static_cast<float>(sc[half * 8 + 2 * sub + (l0 >> 4)]);
            if (sub == 0) {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    out[i] = dls * static_cast<float>(((ql[i] & 15) | ((qh[i] & 3) << 4)) - 32);
            } else if (sub == 1) {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    out[i] = dls * static_cast<float>(((ql[i + 32] & 15) | (((qh[i] >> 2) & 3) << 4)) - 32);
            } else if (sub == 2) {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    out[i] = dls * static_cast<float>(((ql[i] >> 4) | (((qh[i] >> 4) & 3) << 4)) - 32);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    out[i] = dls * static_cast<float>(((ql[i + 32] >> 4) | (((qh[i] >> 6) & 3) << 4)) - 32);
            }
            return;
        }
        case 21: {  // IQ3_S (шаг в VRAM 112 Б)
            const float dd = fp16_at(sb);
            const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
            const uint8_t scb = sb[106 + (ib >> 1)];
            const int s6 = (ib & 1) ? (scb >> 4) : (scb & 15);
            const float db = dd * (1.0f + 2.0f * static_cast<float>(s6));
            const uint8_t* qs = sb + 2 + 8 * ib;
            const uint8_t qhb = sb[66 + ib];
            const uint8_t* sg = sb + 74 + 4 * ib + l0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int l = l0 + j;
                const uint32_t i1 = qs[2 * l] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u);
                const uint32_t i2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u);
                emit8_2x4(out + 8 * j, ::kZeus_iq3s_grid[i1], ::kZeus_iq3s_grid[i2], sg[j], db);
            }
            return;
        }
        case 18: {  // IQ3_XXS (98 Б)
            const float dd = fp16_at(sb);
            const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
            const uint8_t* qs = sb + 2 + 8 * ib;
            const uint32_t aux = ld_u32(sb + 66 + 4 * ib);
            const float db = dd * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int l = l0 + j;
                const uint32_t signs = ::kZeus_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                emit8_2x4(out + 8 * j, ::kZeus_iq3xxs_grid[qs[2 * l]], ::kZeus_iq3xxs_grid[qs[2 * l + 1]], signs, db);
            }
            return;
        }
        case 16: {  // IQ2_XXS (66 Б)
            const float dd = fp16_at(sb);
            const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
            const uint8_t* qs = sb + 2 + 8 * ib;
            const uint32_t a0 = ld_u32(qs), a1 = ld_u32(qs + 4);
            const float db = dd * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int l = l0 + j;
                const uint32_t bi = (a0 >> (8 * l)) & 255u;
                const uint32_t signs = ::kZeus_ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
                emit8_u64(out + 8 * j, ::kZeus_iq2xxs_grid[bi], signs, db);
            }
            return;
        }
        case 17: {  // IQ2_XS (74 Б)
            const float dd = fp16_at(sb);
            const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
            const uint8_t scb = sb[66 + ib];
            const float db0 = dd * (0.5f + static_cast<float>(scb & 15)) * 0.25f;
            const float db1 = dd * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int l = l0 + j;
                const uint32_t q16 = ld_u16(sb + 2 + (4 * ib + l) * 2);
                const float db = (l < 2) ? db0 : db1;
                emit8_u64(out + 8 * j, ::kZeus_iq2xs_grid[q16 & 511u], ::kZeus_ksigns_iq2xs[q16 >> 9], db);
            }
            return;
        }
        case 22: {  // IQ2_S (82 Б)
            const float dd = fp16_at(sb);
            const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
            const uint8_t scb = sb[74 + ib], qhb = sb[66 + ib];
            const float db0 = dd * (0.5f + static_cast<float>(scb & 15)) * 0.25f;
            const float db1 = dd * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
            const uint8_t* qs = sb + 2 + 4 * ib + l0;
            const uint8_t* sgp = sb + 34 + 4 * ib + l0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int l = l0 + j;
                const uint32_t idx = qs[j] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
                const float db = (l < 2) ? db0 : db1;
                emit8_u64(out + 8 * j, ::kZeus_iq2s_grid[idx], sgp[j], db);
            }
            return;
        }
        case 23: {  // IQ4_XS (136 Б)
            const float dd = fp16_at(sb);
            const uint32_t sh = ld_u16(sb + 2);
            const uint8_t* sl = sb + 4;
            const int ib = off_in_sb >> 5;
            const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = dd * static_cast<float>(ls - 32);
            const uint8_t* qs = sb + 8 + 16 * ib;
            if ((off_in_sb & 31) == 0) {
#pragma unroll
                for (int i = 0; i < 16; ++i) out[i] = dl * static_cast<float>(kPfIq4Nl[qs[i] & 15]);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) out[i] = dl * static_cast<float>(kPfIq4Nl[qs[i] >> 4]);
            }
            return;
        }
        case 29: {  // IQ1_M (56 Б)
            const uint32_t s0 = ld_u16(sb + 48), s1 = ld_u16(sb + 50);
            const uint32_t s2 = ld_u16(sb + 52), s3 = ld_u16(sb + 54);
            const uint16_t scale = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0xF0) | ((s2 >> 4) & 0xF00) | (s3 & 0xF000));
            const float dd = __half2float(__ushort_as_half(scale));
            const uint32_t scw[4] = {s0, s1, s2, s3};
            const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
            const uint8_t* qs = sb + 4 * ib;
            const uint32_t qh0 = sb[32 + 2 * ib], qh1 = sb[33 + 2 * ib];
            const uint32_t sc = scw[ib >> 1], sh6 = 6 * (ib & 1);
            const float dl1 = dd * static_cast<float>(2 * ((sc >> sh6) & 7) + 1);
            const float dl2 = dd * static_cast<float>(2 * ((sc >> (sh6 + 3)) & 7) + 1);
            const uint32_t idx[4] = {
                static_cast<uint32_t>(qs[0]) | ((qh0 << 8) & 0x700u),
                static_cast<uint32_t>(qs[1]) | ((qh0 << 4) & 0x700u),
                static_cast<uint32_t>(qs[2]) | ((qh1 << 8) & 0x700u),
                static_cast<uint32_t>(qs[3]) | ((qh1 << 4) & 0x700u)
            };
            const float delta[4] = {
                (qh0 & 0x08) ? -0.125f : 0.125f, (qh0 & 0x80) ? -0.125f : 0.125f,
                (qh1 & 0x08) ? -0.125f : 0.125f, (qh1 & 0x80) ? -0.125f : 0.125f
            };
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int l = l0 + j;
                const uint64_t g = ::kZeus_iq1s_grid[idx[l]];
                const float dl = (l < 2) ? dl1 : dl2;
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int8_t gv = static_cast<int8_t>((g >> (8 * b)) & 0xFFull);
                    out[8 * j + b] = dl * (static_cast<float>(gv) + delta[l]);
                }
            }
            return;
        }
        case 10: {  // Q2_K (84 Б: scales[16], qs[64], d, dmin)
            const float ds = fp16_at(sb + 80), dm = fp16_at(sb + 82);
            const uint8_t* sc = sb;
            const uint8_t* qs = sb + 16;
            const int si = off_in_sb >> 4;
            const int s = sc[si];
            const float dl = ds * static_cast<float>(s & 15), ml = dm * static_cast<float>(s >> 4);
            const int g = si >> 1, l0 = (si & 1) * 2;
            const int qbase = 32 * (g >> 2) + 8 * l0;
            const int sh = 2 * (g & 3);
#pragma unroll
            for (int j = 0; j < 8; ++j) out[j] = dl * static_cast<float>((qs[qbase + j] >> sh) & 3) - ml;
#pragma unroll
            for (int j = 0; j < 8; ++j) out[8 + j] = dl * static_cast<float>((qs[qbase + 8 + j] >> sh) & 3) - ml;
            return;
        }
        case 11: {  // Q3_K (110 Б: hmask[32], qs[64], scales[12], d)
            const float dd = fp16_at(sb + 108);
            const uint8_t* hmask = sb;
            const uint8_t* qs = sb + 32;
            const uint8_t* scales = sb + 96;
            const int si = off_in_sb >> 4, r = si;
            const int s = ((scales[r % 8] >> (4 * (r / 8))) & 15) |
                          (((scales[8 + r % 4] >> (2 * (r / 4))) & 3) << 4);
            const float dl = dd * static_cast<float>(s - 32);
            const int g = si >> 1, l0 = (si & 1) * 2;
            const int qbase = 32 * (g >> 2) + 8 * l0;
            const int sh = 2 * (g & 3);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = (qs[qbase + j] >> sh) & 3;
                const int hb = (hmask[8 * l0 + j] & (1 << g)) ? 0 : 4;
                out[j] = dl * static_cast<float>(q - hb);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = (qs[qbase + 8 + j] >> sh) & 3;
                const int hb = (hmask[8 * (l0 + 1) + j] & (1 << g)) ? 0 : 4;
                out[8 + j] = dl * static_cast<float>(q - hb);
            }
            return;
        }
        case 19: {  // IQ1_S (50 Б: d, qs[32], qh[8] uint16)
            const float db0 = fp16_at(sb);
            const uint8_t* qs = sb + 2;
            const uint16_t* qh = reinterpret_cast<const uint16_t*>(sb + 34);
            const int t0 = off_in_sb >> 3, grp = t0 >> 2;
            const uint32_t h = qh[grp];
            const float dl = db0 * static_cast<float>(2 * ((h >> 12) & 7) + 1);
            const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int t = t0 + gi, l = t & 3;
                const uint32_t index = static_cast<uint32_t>(qs[t]) | (((h >> (3 * l)) & 7u) << 8);
                const uint64_t g = ::kZeus_iq1s_grid[index];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int8_t gv = static_cast<int8_t>((g >> (8 * j)) & 0xFFull);
                    out[gi * 8 + j] = dl * (static_cast<float>(gv) + delta);
                }
            }
            return;
        }
        case 42: {  // Q2_0 (блок 64: fp16 d, qs[16])
            const float d = fp16_at(sb);
            const uint8_t* qs = sb + 2;
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int t = (off_in_sb >> 3) + gi;
                const uint32_t q = static_cast<uint32_t>(qs[2 * t]) | (static_cast<uint32_t>(qs[2 * t + 1]) << 8);
#pragma unroll
                for (int j = 0; j < 8; ++j) out[gi * 8 + j] = d * (static_cast<float>((q >> (2 * j)) & 3) - 1.0f);
            }
            return;
        }
        default:
#pragma unroll
            for (int i = 0; i < 16; ++i) out[i] = 0.0f;
            return;
    }
}

__device__ __forceinline__ void pf_deq16(uint32_t type, const uint8_t* sb, int off_in_sb, float* out) {
    pf_deq16_impl(type, sb, off_in_sb, out);
}
template <uint32_t TYPE>
__device__ __forceinline__ void pf_deq16(const uint8_t* sb, int off_in_sb, float* out) {
    pf_deq16_impl(TYPE, sb, off_in_sb, out);
}

// Float-таблицы IQ-гридов (заполняются один раз iq_init_tables_kernel в prefill_kernels.cu).
__device__ float4 kPf_iq3s_f[512];
__device__ float4 kPf_iq3xxs_f[256];
__device__ float4 kPf_iq2xxs_f0[256], kPf_iq2xxs_f1[256];
__device__ float4 kPf_iq2xs_f0[512], kPf_iq2xs_f1[512];
__device__ float4 kPf_iq2s_f0[1024], kPf_iq2s_f1[1024];

__device__ __forceinline__ void pf_emit8_sign(float* o, float4 g0, float4 g1, uint32_t s, float d) {
    o[0] = (s & 1u) ? -d * g0.x : d * g0.x;
    o[1] = (s & 2u) ? -d * g0.y : d * g0.y;
    o[2] = (s & 4u) ? -d * g0.z : d * g0.z;
    o[3] = (s & 8u) ? -d * g0.w : d * g0.w;
    o[4] = (s & 16u) ? -d * g1.x : d * g1.x;
    o[5] = (s & 32u) ? -d * g1.y : d * g1.y;
    o[6] = (s & 64u) ? -d * g1.z : d * g1.z;
    o[7] = (s & 128u) ? -d * g1.w : d * g1.w;
}

// Быстрый деквант по float-таблицам гридов (только IQ-типы MoE: 21, 18, 16, 17, 22).
template <uint32_t TYPE>
__device__ __forceinline__ void pf_deq16_fast(const uint8_t* sb, int off_in_sb, float* out) {
    if constexpr (TYPE == 21) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[106 + (ib >> 1)];
        const float db = dd * (1.0f + 2.0f * static_cast<float>((ib & 1) ? (scb >> 4) : (scb & 15)));
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint8_t qhb = sb[66 + ib];
        const uint8_t* sg = sb + 74 + 4 * ib + l0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t i1 = qs[2 * l] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u);
            const uint32_t i2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u);
            pf_emit8_sign(out + 8 * j, kPf_iq3s_f[i1], kPf_iq3s_f[i2], sg[j], db);
        }
    } else if constexpr (TYPE == 18) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint32_t aux = ld_u32(sb + 66 + 4 * ib);
        const float db = dd * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t sgi = (aux >> (7 * l)) & 127u;
            const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
            pf_emit8_sign(out + 8 * j, kPf_iq3xxs_f[qs[2 * l]], kPf_iq3xxs_f[qs[2 * l + 1]], signs, db);
        }
    } else if constexpr (TYPE == 16) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint32_t a0 = ld_u32(qs), a1 = ld_u32(qs + 4);
        const float db = dd * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t bi = (a0 >> (8 * l)) & 255u;
            const uint32_t sgi = (a1 >> (7 * l)) & 127u;
            const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
            pf_emit8_sign(out + 8 * j, kPf_iq2xxs_f0[bi], kPf_iq2xxs_f1[bi], signs, db);
        }
    } else if constexpr (TYPE == 17) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[66 + ib];
        const float db0 = dd * (0.5f + static_cast<float>(scb & 15)) * 0.25f;
        const float db1 = dd * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t q16 = ld_u16(sb + 2 + (4 * ib + l) * 2);
            const uint32_t idx = q16 & 511u;
            pf_emit8_sign(out + 8 * j, kPf_iq2xs_f0[idx], kPf_iq2xs_f1[idx], kZeus_ksigns_iq2xs[q16 >> 9],
                          (l < 2) ? db0 : db1);
        }
    } else if constexpr (TYPE == 22) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[74 + ib], qhb = sb[66 + ib];
        const float db0 = dd * (0.5f + static_cast<float>(scb & 15)) * 0.25f;
        const float db1 = dd * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
        const uint8_t* qs = sb + 2 + 4 * ib + l0;
        const uint8_t* sgp = sb + 34 + 4 * ib + l0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t idx = qs[j] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
            pf_emit8_sign(out + 8 * j, kPf_iq2s_f0[idx], kPf_iq2s_f1[idx], sgp[j], (l < 2) ? db0 : db1);
        }
    } else {
        pf_deq16<TYPE>(sb, off_in_sb, out);
    }
}

__device__ __forceinline__ int sb_bytes_dev(uint32_t type) {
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
        case 10: return 84;
        case 11: return 110;
        case 19: return 50;
        case 29: return 56;
        case 42: return 18;
        default: return 0;
    }
}

// Адрес суперблока и смещение внутри него для элемента off (off кратно 16).
__device__ __forceinline__ const uint8_t* sb_ptr_for(uint32_t type, const uint8_t* rowp, int off, int& oin, int sb_bytes) {
    if (type == 0) { oin = 0; return rowp + static_cast<size_t>(off) * 4; }
    if (type == 30) { oin = 0; return rowp + static_cast<size_t>(off) * 2; }
    if (type == 8) { oin = off & 31; return rowp + static_cast<size_t>(off >> 5) * sb_bytes; }
    if (type == 42) { oin = off & 63; return rowp + static_cast<size_t>(off >> 6) * sb_bytes; }
    oin = off & 255;
    return rowp + static_cast<size_t>(off >> 8) * sb_bytes;
}


// ---------- half2-таблицы IQ-гридов для быстрого декванта в shared (MoE) ----------
__device__ uint2 kPf_h_iq3s[512];     // 4 значения (2x half2)
__device__ uint2 kPf_h_iq3xxs[256];
__device__ uint4 kPf_h_iq2xxs[256];   // 8 значений (4x half2)
__device__ uint4 kPf_h_iq2xs[512];
__device__ uint4 kPf_h_iq2s[1024];
__device__ uint2 kPf_h_sign4[16];     // маски знаков для 4 значений (half2: биты 0,1 / 2,3)
__device__ uint4 kPf_h_sign8[256];    // маски знаков для 8 значений

__device__ __forceinline__ uint32_t pf_pack2h(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pf_h2mul_xor(uint32_t g, uint32_t smask, __half2 d2) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&g), d2);
    return *reinterpret_cast<uint32_t*>(&r) ^ smask;
}

__device__ __forceinline__ uint2 pf_sign4_masks(uint32_t nib) {
    const uint32_t a = ((nib & 1u) ? 0x00008000u : 0u) | ((nib & 2u) ? 0x80000000u : 0u);
    const uint32_t b = ((nib & 4u) ? 0x00008000u : 0u) | ((nib & 8u) ? 0x80000000u : 0u);
    return make_uint2(a, b);
}
__device__ __forceinline__ uint4 pf_sign8_masks(uint32_t s) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        w[j] = (((s >> (2 * j)) & 1u) ? 0x00008000u : 0u) | (((s >> (2 * j + 1)) & 1u) ? 0x80000000u : 0u);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <uint32_t TYPE>
__device__ __forceinline__ bool pf_deq16_h2_reg(const uint8_t* sb, int off_in_sb, uint32_t* outw) {
    if constexpr (TYPE == 21) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[106 + (ib >> 1)];
        const float db = dd * (1.0f + 2.0f * static_cast<float>((ib & 1) ? (scb >> 4) : (scb & 15)));
        const __half2 d2 = __half2half2(__float2half_rn(db));
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint8_t qhb = sb[66 + ib];
        const uint8_t* sg = sb + 74 + 4 * ib + l0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t i1 = qs[2 * l] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u);
            const uint32_t i2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u);
            const uint2 g1 = kPf_h_iq3s[i1];
            const uint2 g2 = kPf_h_iq3s[i2];
            const uint32_t sgv = sg[j];
            const uint2 m1 = pf_sign4_masks(sgv & 15u);
            const uint2 m2 = pf_sign4_masks((sgv >> 4) & 15u);
            outw[4 * j + 0] = pf_h2mul_xor(g1.x, m1.x, d2);
            outw[4 * j + 1] = pf_h2mul_xor(g1.y, m1.y, d2);
            outw[4 * j + 2] = pf_h2mul_xor(g2.x, m2.x, d2);
            outw[4 * j + 3] = pf_h2mul_xor(g2.y, m2.y, d2);
        }
    } else if constexpr (TYPE == 18) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint32_t aux = ld_u32(sb + 66 + 4 * ib);
        const float db = dd * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const __half2 d2 = __half2half2(__float2half_rn(db));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t sgi = (aux >> (7 * l)) & 127u;
            const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
            const uint2 g1 = kPf_h_iq3xxs[qs[2 * l]];
            const uint2 g2 = kPf_h_iq3xxs[qs[2 * l + 1]];
            const uint2 m1 = pf_sign4_masks(signs & 15u);
            const uint2 m2 = pf_sign4_masks((signs >> 4) & 15u);
            outw[4 * j + 0] = pf_h2mul_xor(g1.x, m1.x, d2);
            outw[4 * j + 1] = pf_h2mul_xor(g1.y, m1.y, d2);
            outw[4 * j + 2] = pf_h2mul_xor(g2.x, m2.x, d2);
            outw[4 * j + 3] = pf_h2mul_xor(g2.y, m2.y, d2);
        }
    } else if constexpr (TYPE == 16) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint32_t a0 = ld_u32(qs), a1 = ld_u32(qs + 4);
        const float db = dd * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        const __half2 d2 = __half2half2(__float2half_rn(db));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t bi = (a0 >> (8 * l)) & 255u;
            const uint32_t sgi = (a1 >> (7 * l)) & 127u;
            const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
            const uint4 g = kPf_h_iq2xxs[bi];
            const uint4 m = pf_sign8_masks(signs);
            outw[4 * j + 0] = pf_h2mul_xor(g.x, m.x, d2);
            outw[4 * j + 1] = pf_h2mul_xor(g.y, m.y, d2);
            outw[4 * j + 2] = pf_h2mul_xor(g.z, m.z, d2);
            outw[4 * j + 3] = pf_h2mul_xor(g.w, m.w, d2);
        }
    } else if constexpr (TYPE == 17) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[66 + ib];
        const float db = (l0 < 2) ? dd * (0.5f + static_cast<float>(scb & 15)) * 0.25f
                                  : dd * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
        const __half2 d2 = __half2half2(__float2half_rn(db));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t q16 = ld_u16(sb + 2 + (4 * ib + l) * 2);
            const uint32_t idx = q16 & 511u;
            const uint32_t sgi = q16 >> 9;
            const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
            const uint4 g = kPf_h_iq2xs[idx];
            const uint4 m = pf_sign8_masks(signs);
            outw[4 * j + 0] = pf_h2mul_xor(g.x, m.x, d2);
            outw[4 * j + 1] = pf_h2mul_xor(g.y, m.y, d2);
            outw[4 * j + 2] = pf_h2mul_xor(g.z, m.z, d2);
            outw[4 * j + 3] = pf_h2mul_xor(g.w, m.w, d2);
        }
    } else if constexpr (TYPE == 22) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[74 + ib], qhb = sb[66 + ib];
        const float db = (l0 < 2) ? dd * (0.5f + static_cast<float>(scb & 15)) * 0.25f
                                  : dd * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
        const __half2 d2 = __half2half2(__float2half_rn(db));
        const uint8_t* qs = sb + 2 + 4 * ib + l0;
        const uint8_t* sgp = sb + 34 + 4 * ib + l0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t idx = qs[j] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
            const uint32_t signs = sgp[j];
            const uint4 g = kPf_h_iq2s[idx];
            const uint4 m = pf_sign8_masks(signs);
            outw[4 * j + 0] = pf_h2mul_xor(g.x, m.x, d2);
            outw[4 * j + 1] = pf_h2mul_xor(g.y, m.y, d2);
            outw[4 * j + 2] = pf_h2mul_xor(g.z, m.z, d2);
            outw[4 * j + 3] = pf_h2mul_xor(g.w, m.w, d2);
        }
    } else {
        return false;
    }
    return true;
}

template <uint32_t TYPE>
__device__ __forceinline__ bool pf_deq16_h2(const uint8_t* sb, int off_in_sb, __half* dst) {
    uint32_t outw[8];
    if (!pf_deq16_h2_reg<TYPE>(sb, off_in_sb, outw)) return false;
    uint4* d = reinterpret_cast<uint4*>(dst);
    d[0] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    d[1] = make_uint4(outw[4], outw[5], outw[6], outw[7]);
    return true;
}

// ---------- INT8-деквант весов IQ-форматов (для mma.m16n8k32 s8) ----------
// Все байты гридов IQ лежат в [1, 127], поэтому знак применяется SWAR-трюком без переносов:
// (g ^ m) + (m & 0x01010101), где m — побайтовая маска 0xFF для отрицательных значений.
__device__ uint32_t kZeus_swar4[16];

__device__ __forceinline__ uint32_t pf_swar_neg(uint32_t g, uint32_t nib) {
    const uint32_t m = kZeus_swar4[nib & 15u];
    return (g ^ m) + (m & 0x01010101u);
}

template <uint32_t TYPE>
__device__ __forceinline__ void pf_deq16_i8(const uint8_t* sb, int off_in_sb, uint32_t* outw, float& scale) {
    if constexpr (TYPE == 21) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[106 + (ib >> 1)];
        const float db = dd * (1.0f + 2.0f * static_cast<float>((ib & 1) ? (scb >> 4) : (scb & 15)));
        scale = __half2float(__float2half_rn(db));
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint8_t qhb = sb[66 + ib];
        const uint8_t* sg = sb + 74 + 4 * ib + l0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t i1 = qs[2 * l] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u);
            const uint32_t i2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u);
            const uint32_t sgv = sg[j];
            outw[2 * j] = pf_swar_neg(kZeus_iq3s_grid[i1], sgv & 15u);
            outw[2 * j + 1] = pf_swar_neg(kZeus_iq3s_grid[i2], (sgv >> 4) & 15u);
        }
    } else if constexpr (TYPE == 18) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint32_t aux = ld_u32(sb + 66 + 4 * ib);
        const float db = dd * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        scale = __half2float(__float2half_rn(db));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t sgi = (aux >> (7 * l)) & 127u;
            const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
            outw[2 * j] = pf_swar_neg(kZeus_iq3xxs_grid[qs[2 * l]], signs & 15u);
            outw[2 * j + 1] = pf_swar_neg(kZeus_iq3xxs_grid[qs[2 * l + 1]], (signs >> 4) & 15u);
        }
    } else if constexpr (TYPE == 16) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t* qs = sb + 2 + 8 * ib;
        const uint32_t a0 = ld_u32(qs), a1 = ld_u32(qs + 4);
        const float db = dd * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        scale = __half2float(__float2half_rn(db));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t bi = (a0 >> (8 * l)) & 255u;
            const uint32_t sgi = (a1 >> (7 * l)) & 127u;
            const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
            const uint64_t g = kZeus_iq2xxs_grid[bi];
            outw[2 * j] = pf_swar_neg(static_cast<uint32_t>(g), signs & 15u);
            outw[2 * j + 1] = pf_swar_neg(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15u);
        }
    } else if constexpr (TYPE == 17) {
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[66 + ib];
        const float db = (l0 < 2) ? dd * (0.5f + static_cast<float>(scb & 15)) * 0.25f
                                  : dd * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
        scale = __half2float(__float2half_rn(db));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t q16 = ld_u16(sb + 2 + (4 * ib + l) * 2);
            const uint32_t idx = q16 & 511u;
            const uint32_t sgi = q16 >> 9;
            const uint32_t signs = sgi | ((static_cast<uint32_t>(__popc(sgi)) & 1u) << 7);
            const uint64_t g = kZeus_iq2xs_grid[idx];
            outw[2 * j] = pf_swar_neg(static_cast<uint32_t>(g), signs & 15u);
            outw[2 * j + 1] = pf_swar_neg(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15u);
        }
    } else {  // 22 IQ2_S
        const float dd = fp16_at(sb);
        const int ib = off_in_sb >> 5, l0 = (off_in_sb & 31) >> 3;
        const uint8_t scb = sb[74 + ib], qhb = sb[66 + ib];
        const float db = (l0 < 2) ? dd * (0.5f + static_cast<float>(scb & 15)) * 0.25f
                                  : dd * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
        scale = __half2float(__float2half_rn(db));
        const uint8_t* qs = sb + 2 + 4 * ib + l0;
        const uint8_t* sgp = sb + 34 + 4 * ib + l0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l = l0 + j;
            const uint32_t idx = qs[j] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
            const uint32_t signs = sgp[j];
            const uint64_t g = kZeus_iq2s_grid[idx];
            outw[2 * j] = pf_swar_neg(static_cast<uint32_t>(g), signs & 15u);
            outw[2 * j + 1] = pf_swar_neg(static_cast<uint32_t>(g >> 32), (signs >> 4) & 15u);
        }
    }
}

}  // namespace zeus::cuda::pfdev
