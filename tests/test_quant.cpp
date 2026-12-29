#include <cstdlib>
#define ZCHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::abort(); } } while (0)
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "zeus/quant.hpp"

using namespace zeus;

static void expect_near(float a, float b, float eps = 1e-4f) {
    if (std::fabs(a - b) > eps) {
        std::fprintf(stderr, "expected %g, got %g\n", b, a);
        std::abort();
    }
}

int main() {
    // fp16
    ZCHECK(fp16_to_fp32(0x3C00) == 1.0f);
    ZCHECK(fp16_to_fp32(0x3800) == 0.5f);
    ZCHECK(fp16_to_fp32(0xC000) == -2.0f);
    ZCHECK(fp32_to_fp16(1.0f) == 0x3C00);
    ZCHECK(fp32_to_fp16(-2.0f) == 0xC000);

    // Q8_0
    {
        std::vector<uint8_t> blk(34);
        uint16_t d = fp32_to_fp16(0.5f);
        std::memcpy(blk.data(), &d, 2);
        for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
        std::vector<float> out(32);
        ZCHECK(dequant_row(GgufType::Q8_0, blk.data(), 32, out.data()) == 32);
        for (int i = 0; i < 32; ++i) expect_near(out[i], 0.5f * (i - 16));
    }

    // Q4_0
    {
        std::vector<uint8_t> blk(18);
        uint16_t d = fp32_to_fp16(1.0f);
        std::memcpy(blk.data(), &d, 2);
        std::memset(blk.data() + 2, 0x21, 16);  // lo=1 -> -7, hi=2 -> -6
        std::vector<float> out(32);
        ZCHECK(dequant_row(GgufType::Q4_0, blk.data(), 32, out.data()) == 32);
        for (int i = 0; i < 16; ++i) { expect_near(out[i], -7.0f); expect_near(out[i + 16], -6.0f); }
    }

    // Q4_K: все scale=1, min=0
    {
        std::vector<uint8_t> blk(144, 0);
        uint16_t d = fp32_to_fp16(1.0f), dm = fp32_to_fp16(0.5f);
        std::memcpy(blk.data(), &d, 2);
        std::memcpy(blk.data() + 2, &dm, 2);
        blk[4 + 0] = 1; blk[4 + 1] = 1; blk[4 + 2] = 1; blk[4 + 3] = 1;  // sc[0..3]=1, m=0
        blk[4 + 8] = 1; blk[4 + 9] = 1; blk[4 + 10] = 1; blk[4 + 11] = 1;  // s(k>=4)=1, m=0
        std::memset(blk.data() + 16, 0x21, 128);  // low=1, high=2
        std::vector<float> out(256);
        ZCHECK(dequant_row(GgufType::Q4_K, blk.data(), 256, out.data()) == 256);
        for (int c = 0; c < 4; ++c) {
            for (int l = 0; l < 32; ++l) expect_near(out[c * 64 + l], 1.0f);
            for (int l = 0; l < 32; ++l) expect_near(out[c * 64 + 32 + l], 2.0f);
        }
    }

    // Q6_K: ql/qh нули -> все q = -32, scales=1, d=1 -> -32
    {
        std::vector<uint8_t> blk(210, 0);
        for (int i = 0; i < 16; ++i) blk[192 + i] = 1;
        uint16_t d = fp32_to_fp16(1.0f);
        std::memcpy(blk.data() + 208, &d, 2);
        std::vector<float> out(256);
        ZCHECK(dequant_row(GgufType::Q6_K, blk.data(), 256, out.data()) == 256);
        for (int i = 0; i < 256; ++i) expect_near(out[i], -32.0f);
    }

    std::printf("test_quant: OK\n");
    return 0;
}
