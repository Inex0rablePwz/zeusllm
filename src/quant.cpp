#include "zeus/quant.hpp"
#include "zeus/iq_tables.hpp"

#include <cmath>
#include <cstring>

namespace zeus {

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            // subnormal
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

namespace {

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void deq_f32(const uint8_t* d, uint64_t n, float* out) {
    std::memcpy(out, d, n * 4);
}

void deq_f16(const uint8_t* d, uint64_t n, float* out) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(d);
    for (uint64_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(h[i]);
}

void deq_bf16(const uint8_t* d, uint64_t n, float* out) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(d);
    for (uint64_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(h[i]);
}

void deq_q8_0(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        float scale = fp16_to_fp32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) out[b * 32 + i] = scale * qs[i];
    }
}

void deq_q4_0(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 18;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        float scale = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            int lo = (qs[j] & 0x0F) - 8;
            int hi = (qs[j] >> 4) - 8;
            out[b * 32 + j] = scale * lo;
            out[b * 32 + j + 16] = scale * hi;
        }
    }
}

// Q4_K: 8 подблоков по 32 значения; 6-битные scale/min на подблок.
void get_q4k_scale_min(int k, const uint8_t* sc, int& s, int& m) {
    if (k < 4) {
        s = sc[k] & 63;
        m = sc[k + 4] & 63;
    } else {
        s = (sc[k + 4] & 0x0F) | ((sc[k - 4] >> 6) << 4);
        m = (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4);
    }
}

void deq_q4_k(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 144;
        uint16_t d16, m16;
        std::memcpy(&d16, blk, 2);
        std::memcpy(&m16, blk + 2, 2);
        const float dscale = fp16_to_fp32(d16);
        const float dmin = fp16_to_fp32(m16);
        const uint8_t* sc = blk + 4;
        const uint8_t* q = blk + 16;
        float* o = out + b * 256;
        // 4 куска по 64 значения; в каждом 32 байта qs: младшие тетрады — первые 32, старшие — вторые 32.
        for (int c = 0; c < 4; ++c) {
            int s1, m1, s2, m2;
            get_q4k_scale_min(c * 2 + 0, sc, s1, m1);
            get_q4k_scale_min(c * 2 + 1, sc, s2, m2);
            const float ds1 = dscale * s1, dm1 = dmin * m1;
            const float ds2 = dscale * s2, dm2 = dmin * m2;
            for (int l = 0; l < 32; ++l) o[c * 64 + l] = ds1 * (q[l] & 0x0F) - dm1;
            for (int l = 0; l < 32; ++l) o[c * 64 + 32 + l] = ds2 * (q[l] >> 4) - dm2;
            q += 32;
        }
    }
}

// Q6_K: 256 значений; ql[128], qh[64], scales[16] (int8), fp16 d.
void deq_q6_k(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh;
        std::memcpy(&dh, blk + 208, 2);
        const float ds = fp16_to_fp32(dh);
        float* o = out + b * 256;
        // 16 подблоков по 16 значений; для каждого 128-хвоста (половина 0..127 и 128..255).
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql_p = ql + half * 64;
            const uint8_t* qh_p = qh + half * 32;
            for (int l = 0; l < 32; ++l) {
                int is = half * 8 + l / 16;  // индекс scale (0..15)
                int shift = (l / 16) % 2 * 4;  // ? нет: ql: младшие/старшие тетрады
                // Классическая раскладка: для l в 0..31:
                //   q1 = (ql[l] & 0xF) | ((qh[l] >> 0) & 3) << 4
                //   q2 = (ql[l+32] & 0xF) | ((qh[l] >> 2) & 3) << 4
                //   q3 = (ql[l] >> 4) | ((qh[l] >> 4) & 3) << 4
                //   q4 = (ql[l+32] >> 4) | ((qh[l] >> 6) & 3) << 4
                // соответствуют позициям: half*128 + l, +32, +64, +96
                (void)is; (void)shift;
                int q1 = (ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4);
                int q2 = (ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4);
                int q3 = (ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4);
                int q4 = (ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4);
                int base = half * 128;
                o[base + l + 0] = ds * sc[half * 8 + 0 + l / 16] * (q1 - 32);
                o[base + l + 32] = ds * sc[half * 8 + 2 + l / 16] * (q2 - 32);
                o[base + l + 64] = ds * sc[half * 8 + 4 + l / 16] * (q3 - 32);
                o[base + l + 96] = ds * sc[half * 8 + 6 + l / 16] * (q4 - 32);
            }
        }
    }
}


// IQ3_XXS (98 Б): d fp16 + qs[64] + scales_and_signs[32]; 8 подблоков по 32 значения.
void deq_iq3_xxs(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 98;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dd = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = qs + 64;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux;
            std::memcpy(&aux, ss + 4 * ib, 4);
            const float db = dd * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = iq::ksigns_iq2xs[(aux >> (7 * l)) & 127];
                const uint32_t g1 = iq::iq3xxs_grid[qs[2 * l + 0]];
                const uint32_t g2 = iq::iq3xxs_grid[qs[2 * l + 1]];
                float* o = out + b * 256 + ib * 32 + l * 8;
                for (int j = 0; j < 4; ++j) {
                    float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFF);
                    float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFF);
                    if (signs & iq::kmask_iq2xs[j]) v1 = -v1;
                    if (signs & iq::kmask_iq2xs[j + 4]) v2 = -v2;
                    o[j] = db * v1;
                    o[j + 4] = db * v2;
                }
            }
            qs += 8;
        }
    }
}

// IQ3_S (110 Б): d fp16 + qs[64] + qh[8] + signs[32] + scales[4]; 8 подблоков по 32 значения.
void deq_iq3_s(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 110;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dd = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* scales = blk + 106;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const float db1 = dd * (1.0f + 2.0f * static_cast<float>(scales[ib32 / 2] & 0x0F));
            const float db2 = dd * (1.0f + 2.0f * static_cast<float>(scales[ib32 / 2] >> 4));
            for (int half = 0; half < 2; ++half) {
                const float db = half ? db2 : db1;
                const int ybase = static_cast<int>(b * 256) + (ib32 + half) * 32;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i1 = qs[2 * l + 0] | ((qh[half] << (8 - 2 * l)) & 256u);
                    const uint32_t i2 = qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256u);
                    const uint32_t g1 = iq::iq3s_grid[i1];
                    const uint32_t g2 = iq::iq3s_grid[i2];
                    const uint8_t sg = signs[l];
                    float* o = out + ybase + l * 8;
                    for (int j = 0; j < 4; ++j) {
                        float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFF);
                        float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFF);
                        if (sg & iq::kmask_iq2xs[j]) v1 = -v1;
                        if (sg & iq::kmask_iq2xs[j + 4]) v2 = -v2;
                        o[j] = db * v1;
                        o[j + 4] = db * v2;
                    }
                }
                qs += 8;
                signs += 4;
            }
            qh += 2;
        }
    }
}


// IQ2_XXS (66 Б): d fp16 + qs[64]; 8 подблоков по 32 значения (4 группы по 8, грид iq2xxs_grid[256]).
void deq_iq2_xxs(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 66;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dd = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t a0, a1;
            std::memcpy(&a0, qs + 8 * ib, 4);
            std::memcpy(&a1, qs + 8 * ib + 4, 4);
            const uint8_t aux8[8] = {uint8_t(a0), uint8_t(a0 >> 8), uint8_t(a0 >> 16), uint8_t(a0 >> 24),
                                     uint8_t(a1), uint8_t(a1 >> 8), uint8_t(a1 >> 16), uint8_t(a1 >> 24)};
            const float db = dd * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq::iq2xxs_grid[aux8[l]];
                const uint8_t signs = iq::ksigns_iq2xs[(a1 >> (7 * l)) & 127];
                float* o = out + b * 256 + ib * 32 + l * 8;
                for (int j = 0; j < 8; ++j) {
                    float v = static_cast<float>((g >> (8 * j)) & 0xFF);
                    if (signs & iq::kmask_iq2xs[j]) v = -v;
                    o[j] = db * v;
                }
            }
        }
    }
}

// IQ2_XS (74 Б): d fp16 + qs[32] uint16 + scales[8]; 8 подблоков по 32 (4 группы по 8, грид iq2xs_grid[512]).
void deq_iq2_xs(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 74;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dd = fp16_to_fp32(dh);
        const uint8_t* qsp = blk + 2;       // 32 x uint16
        const uint8_t* scales = blk + 66;   // 8 байт
        for (int ib = 0; ib < 8; ++ib) {
            const float db0 = dd * (0.5f + static_cast<float>(scales[ib] & 0x0F)) * 0.25f;
            const float db1 = dd * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                uint16_t q16;
                std::memcpy(&q16, qsp + (4 * ib + l) * 2, 2);
                const uint64_t g = iq::iq2xs_grid[q16 & 511];
                const uint8_t signs = iq::ksigns_iq2xs[q16 >> 9];
                const float db = (l < 2) ? db0 : db1;
                float* o = out + b * 256 + ib * 32 + l * 8;
                for (int j = 0; j < 8; ++j) {
                    float v = static_cast<float>((g >> (8 * j)) & 0xFF);
                    if (signs & iq::kmask_iq2xs[j]) v = -v;
                    o[j] = db * v;
                }
            }
        }
    }
}

// IQ2_S (82 Б): d fp16 + qs[64] (включая signs в qs[32..63]) + qh[8] + scales[8]; грид iq2s_grid[1024].
void deq_iq2_s(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 82;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dd = fp16_to_fp32(dh);
        const uint8_t* qbase = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* scales = blk + 74;
        const uint8_t* signs = qbase + 32;
        const uint8_t* qs = qbase;
        for (int ib = 0; ib < 8; ++ib) {
            const float db0 = dd * (0.5f + static_cast<float>(scales[ib] & 0x0F)) * 0.25f;
            const float db1 = dd * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300u);
                const uint64_t g = iq::iq2s_grid[idx];
                const uint8_t sg = signs[l];
                const float db = (l < 2) ? db0 : db1;
                float* o = out + b * 256 + ib * 32 + l * 8;
                for (int j = 0; j < 8; ++j) {
                    float v = static_cast<float>((g >> (8 * j)) & 0xFF);
                    if (sg & iq::kmask_iq2xs[j]) v = -v;
                    o[j] = db * v;
                }
            }
            qs += 4;
            signs += 4;
        }
    }
}

// IQ4_XS (136 Б): d fp16 + scales_h uint16 + scales_l[4] + qs[128]; кодбук kvalues_iq4nl[16].
void deq_iq4_xs(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 136;
        uint16_t dh, sh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&sh, blk + 2, 2);
        const float dd = fp16_to_fp32(dh);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = dd * static_cast<float>(ls - 32);
            float* o = out + b * 256 + ib * 32;
            for (int j = 0; j < 16; ++j) {
                o[j] = dl * static_cast<float>(iq::kvalues_iq4nl[qs[j] & 0x0F]);
                o[j + 16] = dl * static_cast<float>(iq::kvalues_iq4nl[qs[j] >> 4]);
            }
            qs += 16;
        }
    }
}


// IQ1_M (56 Б): qs[32] + qh[16] + scales[8]; грид iq1s_grid[2048] (int8 значения), IQ1S_DELTA=0.125.
void deq_iq1_m(const uint8_t* d, uint64_t n, float* out) {
    constexpr float kDelta = 0.125f;
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 56;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk + 48);
        uint16_t s0, s1, s2, s3;
        std::memcpy(&s0, sc + 0, 2); std::memcpy(&s1, sc + 1, 2);
        std::memcpy(&s2, sc + 2, 2); std::memcpy(&s3, sc + 3, 2);
        const uint16_t scale = (s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000);
        const float dd = fp16_to_fp32(scale);
        const uint16_t scw[4] = {s0, s1, s2, s3};
        for (int ib = 0; ib < 8; ++ib) {
            const float dl1 = dd * static_cast<float>(2 * ((scw[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
            const float dl2 = dd * static_cast<float>(2 * ((scw[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
            const uint32_t idx[4] = {
                static_cast<uint32_t>(qs[0] | ((qh[0] << 8) & 0x700)),
                static_cast<uint32_t>(qs[1] | ((qh[0] << 4) & 0x700)),
                static_cast<uint32_t>(qs[2] | ((qh[1] << 8) & 0x700)),
                static_cast<uint32_t>(qs[3] | ((qh[1] << 4) & 0x700)),
            };
            const float delta[4] = {qh[0] & 0x08 ? -kDelta : kDelta, qh[0] & 0x80 ? -kDelta : kDelta,
                                    qh[1] & 0x08 ? -kDelta : kDelta, qh[1] & 0x80 ? -kDelta : kDelta};
            float* o = out + b * 256 + ib * 32;
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq::iq1s_grid[idx[l]];
                const float dl = (l < 2) ? dl1 : dl2;
                for (int j = 0; j < 8; ++j) {
                    const int8_t gv = static_cast<int8_t>((g >> (8 * j)) & 0xFF);
                    o[l * 8 + j] = dl * (static_cast<float>(gv) + delta[l]);
                }
            }
            qs += 4;
            qh += 2;
        }
    }
}

// Q5_K (176 Б): d fp16 + dmin fp16 + scales[12] + qh[32] + qs[128]; 4 куска по 64 значения.
void deq_q5_k(const uint8_t* d, uint64_t n, float* out) {
    const uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = d + b * 176;
        uint16_t dh, mh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float dscale = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(mh);
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        float* o = out + b * 256;
        int u1 = 1, u2 = 2;
        for (int c = 0; c < 4; ++c) {
            int s1, m1, s2, m2;
            get_q4k_scale_min(c * 2 + 0, sc, s1, m1);
            get_q4k_scale_min(c * 2 + 1, sc, s2, m2);
            const float d1 = dscale * s1, mn1 = dmin * m1;
            const float d2 = dscale * s2, mn2 = dmin * m2;
            for (int l = 0; l < 32; ++l) {
                const int hi1 = (qh[l] & u1) ? 16 : 0;
                o[c * 64 + l] = d1 * ((ql[l] & 0x0F) + hi1) - mn1;
            }
            for (int l = 0; l < 32; ++l) {
                const int hi2 = (qh[l] & u2) ? 16 : 0;
                o[c * 64 + 32 + l] = d2 * ((ql[l] >> 4) + hi2) - mn2;
            }
            ql += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

}  // namespace

uint64_t dequant_row(GgufType t, const uint8_t* data, uint64_t n_elements, float* out) {
    TypeTraits tr = gguf_type_traits(t);
    if (tr.block == 0) return 0;
    uint64_t n = n_elements - (n_elements % tr.block);
    if (n == 0) return 0;
    switch (t) {
        case GgufType::F32: deq_f32(data, n, out); return n;
        case GgufType::F16: deq_f16(data, n, out); return n;
        case GgufType::BF16: deq_bf16(data, n, out); return n;
        case GgufType::Q8_0: deq_q8_0(data, n, out); return n;
        case GgufType::Q4_0: deq_q4_0(data, n, out); return n;
        case GgufType::Q4_K: deq_q4_k(data, n, out); return n;
        case GgufType::Q6_K: deq_q6_k(data, n, out); return n;
        case GgufType::IQ3_XXS: deq_iq3_xxs(data, n, out); return n;
        case GgufType::IQ3_S: deq_iq3_s(data, n, out); return n;
        case GgufType::IQ2_XXS: deq_iq2_xxs(data, n, out); return n;
        case GgufType::IQ2_XS: deq_iq2_xs(data, n, out); return n;
        case GgufType::IQ2_S: deq_iq2_s(data, n, out); return n;
        case GgufType::IQ4_XS: deq_iq4_xs(data, n, out); return n;
        case GgufType::IQ1_M: deq_iq1_m(data, n, out); return n;
        case GgufType::Q5_K: deq_q5_k(data, n, out); return n;
        default: return 0;
    }
}

}  // namespace zeus
