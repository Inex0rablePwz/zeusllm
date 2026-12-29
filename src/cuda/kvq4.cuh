// ZeusLLM — квантизованный KV-кэш (per-32 block, fp16 scale) с поддержкой signed int4 и int8.
// q4: q[token][kv_dim/2] (byte j = low nibble value j, high nibble value j+16), коды signed [-7..7] как code=q+8.
// q8: q[token][kv_dim] (int8), scales[token][kv_dim/32] (__half).
// qbits выбирает режим (4 или 8); для обоих масштаб хранится в отдельной half-плоскости scales[token][kv_dim/32].
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace zeus::cuda {

__device__ __forceinline__ float kvq_get(const uint8_t* __restrict__ q, const __half* __restrict__ s, int bits,
                                         int token, int col, int kv_dim) {
    const int blk = col >> 5;
    const int off = col & 31;
    const int nblk = kv_dim >> 5;
    if (bits == 8) {
        const int v = static_cast<int>(static_cast<int8_t>(q[static_cast<size_t>(token) * kv_dim + col]));
        return static_cast<float>(v) * __half2float(s[static_cast<size_t>(token) * nblk + blk]);
    }
    const size_t rowb = static_cast<size_t>(kv_dim >> 1);
    const uint8_t byte = q[static_cast<size_t>(token) * rowb + (blk << 4) + (off & 15)];
    const int nib = (off < 16) ? (byte & 15) : (byte >> 4);
    const float sc = __half2float(s[static_cast<size_t>(token) * nblk + blk]);
    return static_cast<float>(nib - 8) * sc;
}

__device__ __forceinline__ float kvq4_get(const uint8_t* __restrict__ q, const __half* __restrict__ s, int token,
                                          int col, int kv_dim) {
    return kvq_get(q, s, 4, token, col, kv_dim);
}

// Один варп (lane 0..31) квантует 32 значения col0+lane (col0 кратен 32) в строку token.
__device__ __forceinline__ void kvq_quant_warp(float v, uint8_t* __restrict__ q, __half* __restrict__ s, int bits,
                                               int token, int col0, int kv_dim) {
    const int lane = threadIdx.x & 31;
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const int blk = col0 >> 5;
    const int nblk = kv_dim >> 5;
    if (bits == 8) {
        const float scale = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int qi = __float2int_rn(v * inv);
        qi = max(-127, min(127, qi));
        q[static_cast<size_t>(token) * kv_dim + col0 + lane] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        if (lane == 0) s[static_cast<size_t>(token) * nblk + blk] = __float2half(scale);
        return;
    }
    const float scale = am * (1.0f / 7.0f);
    const float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
    int qi = __float2int_rn(v * inv);
    qi = max(-7, min(7, qi));
    const uint32_t code = static_cast<uint32_t>(qi + 8);
    const uint32_t code_hi = __shfl_down_sync(0xffffffffu, code, 16);
    const size_t rowb = static_cast<size_t>(kv_dim >> 1);
    if (lane < 16) {
        q[static_cast<size_t>(token) * rowb + (blk << 4) + lane] =
            static_cast<uint8_t>((code & 15u) | ((code_hi & 15u) << 4));
    }
    if (lane == 0) s[static_cast<size_t>(token) * nblk + blk] = __float2half(scale);
}

// Один варп квантует 32 значения и пишет в две строки: row0 (обязательно, host) и row1 (>=0, VRAM slot).
__device__ __forceinline__ void kvq_quant_warp_dual(float v, uint8_t* __restrict__ q0, __half* __restrict__ s0, int row0,
                                                    uint8_t* __restrict__ q1, __half* __restrict__ s1, int row1, int bits,
                                                    int col0, int kv_dim) {
    const int lane = threadIdx.x & 31;
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const int blk = col0 >> 5;
    const int nblk = kv_dim >> 5;
    if (bits == 8) {
        const float scale = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int qi = __float2int_rn(v * inv);
        qi = max(-127, min(127, qi));
        const uint8_t b = static_cast<uint8_t>(static_cast<int8_t>(qi));
        q0[static_cast<size_t>(row0) * kv_dim + col0 + lane] = b;
        if (row1 >= 0) q1[static_cast<size_t>(row1) * kv_dim + col0 + lane] = b;
        if (lane == 0) {
            const __half hs = __float2half(scale);
            s0[static_cast<size_t>(row0) * nblk + blk] = hs;
            if (row1 >= 0) s1[static_cast<size_t>(row1) * nblk + blk] = hs;
        }
        return;
    }
    const float scale = am * (1.0f / 7.0f);
    const float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
    int qi = __float2int_rn(v * inv);
    qi = max(-7, min(7, qi));
    const uint32_t code = static_cast<uint32_t>(qi + 8);
    const uint32_t code_hi = __shfl_down_sync(0xffffffffu, code, 16);
    const size_t rowb = static_cast<size_t>(kv_dim >> 1);
    if (lane < 16) {
        const uint8_t b = static_cast<uint8_t>((code & 15u) | ((code_hi & 15u) << 4));
        q0[static_cast<size_t>(row0) * rowb + (blk << 4) + lane] = b;
        if (row1 >= 0) q1[static_cast<size_t>(row1) * rowb + (blk << 4) + lane] = b;
    }
    if (lane == 0) {
        const __half hs = __float2half(scale);
        s0[static_cast<size_t>(row0) * nblk + blk] = hs;
        if (row1 >= 0) s1[static_cast<size_t>(row1) * nblk + blk] = hs;
    }
}

// 8 последовательных значений одного 32-блока (within = 0,8,16,24) -> 8 half в uint4.
__device__ __forceinline__ uint4 kvq_load8_half(const uint8_t* __restrict__ qrow, const __half* __restrict__ srow,
                                                int bits, int blk, int within) {
    const float sc = __half2float(srow[blk]);
    __half2 h[4];
    if (bits == 8) {
        const int8_t* p = reinterpret_cast<const int8_t*>(qrow + (blk << 5) + within);
        const uint2 bytes = *reinterpret_cast<const uint2*>(p);
        const uint32_t lo = bytes.x, hi = bytes.y;
        auto bx = [&](int j) -> float {
            const uint32_t word = (j < 4) ? lo : hi;
            const int sh = 8 * (j & 3);
            const int8_t sv = static_cast<int8_t>((word >> sh) & 0xFFu);
            return static_cast<float>(sv) * sc;
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(bx(2 * i), bx(2 * i + 1));
    } else {
        const uint8_t* p = qrow + (blk << 4) + (within & 15);
        const uint2 bytes = *reinterpret_cast<const uint2*>(p);
        const uint32_t lo = bytes.x, hi = bytes.y;
        const bool high = within >= 16;
        auto nib = [&](int j) -> float {
            const uint32_t word = (j < 4) ? lo : hi;
            const int sh = 8 * (j & 3);
            const int b = static_cast<int>((word >> sh) & 0xFFu);
            const int code = high ? (b >> 4) : (b & 15);
            return static_cast<float>(code - 8) * sc;
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(nib(2 * i), nib(2 * i + 1));
    }
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h[0]);
    out.y = *reinterpret_cast<const uint32_t*>(&h[1]);
    out.z = *reinterpret_cast<const uint32_t*>(&h[2]);
    out.w = *reinterpret_cast<const uint32_t*>(&h[3]);
    return out;
}

__device__ __forceinline__ uint4 kvq4_load8_half(const uint8_t* __restrict__ qrow, const __half* __restrict__ srow,
                                                 int blk, int within) {
    return kvq_load8_half(qrow, srow, 4, blk, within);
}

}  // namespace zeus::cuda
