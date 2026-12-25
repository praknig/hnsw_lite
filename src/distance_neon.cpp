/**
 * @file distance_neon.cpp
 * @brief NEON kernels: 4 floats per instruction (64-bit ARM only).
 *
 * NEON is always present on 64-bit ARM (Apple Silicon, AWS Graviton, phones),
 * so no special compiler flags or CPU check are needed.
 *
 * Same structure as the x86 versions:
 *  1. Main loop: 16 floats per step in 4 independent running sums.
 *  2. Leftover loop: 4 floats per step (normally unused, since n is a multiple of 16).
 *  3. Final sum: vaddvq_f32 adds the 4 values inside a register.
 *
 * Requires n to be a multiple of 4 (the padded stride always is).
 *
 * This file is part of every build, but its code only exists on 64-bit ARM.
 * On x86 it compiles to nothing, so IDEs on x86 show no errors for it.
 */
#include "half.h"
#include "kernels.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

namespace vecdb::kernels {
namespace {

/// Sum of (a[i] - b[i])^2.
inline float l2(const float* a, const float* b, std::size_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s0 = vfmaq_f32(s0, d0, d0);  // s0 += d0 * d0
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
    }
    for (; i < n; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        s0 = vfmaq_f32(s0, d, d);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

/// Sum of a[i] * b[i].
inline float dot(const float* a, const float* b, std::size_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i < n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

}  // namespace

/// Squared L2 distance.
float l2_neon(const float* a, const float* b, std::size_t n) { return l2(a, b, n); }

/// Inner-product distance: -(a . b).
float ip_neon(const float* a, const float* b, std::size_t n) { return -dot(a, b, n); }

/// Cosine distance for normalized vectors: 1 - (a . b).
float cos_neon(const float* a, const float* b, std::size_t n) { return 1.0f - dot(a, b, n); }

/// Sum of |a[i] - b[i]|.
float l1_neon(const float* a, const float* b, std::size_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vaddq_f32(s0, vabdq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        s1 = vaddq_f32(s1, vabdq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
        s2 = vaddq_f32(s2, vabdq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)));
        s3 = vaddq_f32(s3, vabdq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
    }
    for (; i < n; i += 4) s0 = vaddq_f32(s0, vabdq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

/// The number of bits that differ: counted per byte (cnt), widened and summed.
float hamming_neon(const float* a, const float* b, std::size_t n) {
    uint64x2_t acc = vdupq_n_u64(0);
    for (std::size_t i = 0; i < n; i += 4) {
        const uint8x16_t x = veorq_u8(vreinterpretq_u8_f32(vld1q_f32(a + i)), vreinterpretq_u8_f32(vld1q_f32(b + i)));
        acc = vpadalq_u32(acc, vpaddlq_u16(vpaddlq_u8(vcntq_u8(x))));
    }
    return static_cast<float>(vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1));
}


float sq8_l2_neon(const float* t, const float* s, const std::uint8_t* c, std::size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const uint16x8_t w16 = vmovl_u8(vld1_u8(c + j));
        const float32x4_t lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16))), hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w16)));
        const float32x4_t d0 = vfmsq_f32(vld1q_f32(t + j), lo, vld1q_f32(s + j));
        const float32x4_t d1 = vfmsq_f32(vld1q_f32(t + j + 4), hi, vld1q_f32(s + j + 4));
        acc = vfmaq_f32(vfmaq_f32(acc, d0, d0), d1, d1);
    }
    float sum = vaddvq_f32(acc);
    for (; j < n; ++j) {
        const float diff = t[j] - float(c[j]) * s[j];
        sum += diff * diff;
    }
    return sum;
}

float sq8_dot_neon(const float* w, const std::uint8_t* c, std::size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const uint16x8_t w16 = vmovl_u8(vld1_u8(c + j));
        acc = vfmaq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16))), vld1q_f32(w + j));
        acc = vfmaq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w16))), vld1q_f32(w + j + 4));
    }
    float sum = vaddvq_f32(acc);
    for (; j < n; ++j) sum += w[j] * float(c[j]);
    return sum;
}

float bits_sum_neon(const float* w, const std::uint8_t* c, std::size_t n) {
    const uint32x4_t lo_bits = {1, 2, 4, 8}, hi_bits = {16, 32, 64, 128};
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {  // one code byte: 8 dimensions
        const uint32x4_t b = vdupq_n_u32(c[j / 8]);
        acc = vaddq_f32(acc, vreinterpretq_f32_u32(vandq_u32(vtstq_u32(b, lo_bits), vreinterpretq_u32_f32(vld1q_f32(w + j)))));
        acc = vaddq_f32(acc, vreinterpretq_f32_u32(vandq_u32(vtstq_u32(b, hi_bits), vreinterpretq_u32_f32(vld1q_f32(w + j + 4)))));
    }
    float sum = vaddvq_f32(acc);
    for (; j < n; ++j)
        if ((c[j / 8] >> (j % 8)) & 1u) sum += w[j];
    return sum;
}

// Half precision: 4 values per step. float16 converts natively (fcvtl); bfloat16 is a
// 16-bit left shift into the top half of a float32.
namespace {
inline float32x4_t f16x4(const std::uint16_t* c) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(c))); }
inline float32x4_t bf16x4(const std::uint16_t* c) { return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(c), 16)); }
}  // namespace

float f16_l2_neon(const float* q, const std::uint16_t* c, std::size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(q + j), f16x4(c + j));
        acc = vfmaq_f32(acc, d, d);
    }
    float sum = vaddvq_f32(acc);
    for (; j < n; ++j) {
        const float d = q[j] - f16_to_float(c[j]);
        sum += d * d;
    }
    return sum;
}
float f16_dot_neon(const float* q, const std::uint16_t* c, std::size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) acc = vfmaq_f32(acc, vld1q_f32(q + j), f16x4(c + j));
    float sum = vaddvq_f32(acc);
    for (; j < n; ++j) sum += q[j] * f16_to_float(c[j]);
    return sum;
}
float bf16_l2_neon(const float* q, const std::uint16_t* c, std::size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(q + j), bf16x4(c + j));
        acc = vfmaq_f32(acc, d, d);
    }
    float sum = vaddvq_f32(acc);
    for (; j < n; ++j) {
        const float d = q[j] - bf16_to_float(c[j]);
        sum += d * d;
    }
    return sum;
}
float bf16_dot_neon(const float* q, const std::uint16_t* c, std::size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) acc = vfmaq_f32(acc, vld1q_f32(q + j), bf16x4(c + j));
    float sum = vaddvq_f32(acc);
    for (; j < n; ++j) sum += q[j] * bf16_to_float(c[j]);
    return sum;
}

void f16_decode_neon(const std::uint16_t* c, float* out, std::size_t n) {
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) vst1q_f32(out + j, f16x4(c + j));
    for (; j < n; ++j) out[j] = f16_to_float(c[j]);
}
void bf16_decode_neon(const std::uint16_t* c, float* out, std::size_t n) {
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) vst1q_f32(out + j, bf16x4(c + j));
    for (; j < n; ++j) out[j] = bf16_to_float(c[j]);
}

// SQ8 in integers: 16 bytes per step, widened to 16 bits and multiplied into 32-bit sums.
std::int32_t sq8_dot_i8_neon(const std::int8_t* w, const std::uint8_t* c, std::size_t n) {
    int32x4_t acc = vdupq_n_s32(0);
    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const uint8x16_t cb = vld1q_u8(c + j);
        const int8x16_t wb = vld1q_s8(w + j);
        const int16x8_t c_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(cb))), c_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(cb)));
        const int16x8_t w_lo = vmovl_s8(vget_low_s8(wb)), w_hi = vmovl_s8(vget_high_s8(wb));
        acc = vmlal_s16(acc, vget_low_s16(c_lo), vget_low_s16(w_lo));
        acc = vmlal_s16(acc, vget_high_s16(c_lo), vget_high_s16(w_lo));
        acc = vmlal_s16(acc, vget_low_s16(c_hi), vget_low_s16(w_hi));
        acc = vmlal_s16(acc, vget_high_s16(c_hi), vget_high_s16(w_hi));
    }
    std::int32_t sum = vaddvq_s32(acc);
    for (; j < n; ++j) sum += std::int32_t(c[j]) * std::int32_t(w[j]);
    return sum;
}

// Codes of 4 and 2 bits, 16 bytes per step. A pair of products is at most 2 * 15 * 127, so
// both planes' (or all four's) fit 16 bits before widening.
std::int32_t bits4_dot_i8_neon(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n) {
    int32x4_t acc = vdupq_n_s32(0);
    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const uint8x16_t code = vld1q_u8(c + j);
        const int8x16_t a = vreinterpretq_s8_u8(vandq_u8(code, vdupq_n_u8(15))), b = vreinterpretq_s8_u8(vshrq_n_u8(code, 4));
        const int8x16_t wa = vld1q_s8(w + j), wb = vld1q_s8(w + plane + j);
        int16x8_t s = vmull_s8(vget_low_s8(a), vget_low_s8(wa));
        s = vmlal_s8(s, vget_high_s8(a), vget_high_s8(wa));
        s = vmlal_s8(s, vget_low_s8(b), vget_low_s8(wb));
        s = vmlal_s8(s, vget_high_s8(b), vget_high_s8(wb));
        acc = vpadalq_s16(acc, s);
    }
    std::int32_t sum = vaddvq_s32(acc);
    for (; j < n; ++j) sum += std::int32_t(c[j] & 15) * w[j] + std::int32_t(c[j] >> 4) * w[plane + j];
    return sum;
}
std::int32_t bits2_dot_i8_neon(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n) {
    int32x4_t acc = vdupq_n_s32(0);
    const uint8x16_t low = vdupq_n_u8(3);
    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const uint8x16_t code = vld1q_u8(c + j);
        const int8x16_t v[4] = {vreinterpretq_s8_u8(vandq_u8(code, low)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(code, 2), low)),
                                vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(code, 4), low)), vreinterpretq_s8_u8(vshrq_n_u8(code, 6))};
        int16x8_t s = vdupq_n_s16(0);
        for (std::size_t p = 0; p < 4; ++p) {
            const int8x16_t wp = vld1q_s8(w + p * plane + j);
            s = vmlal_s8(s, vget_low_s8(v[p]), vget_low_s8(wp));
            s = vmlal_s8(s, vget_high_s8(v[p]), vget_high_s8(wp));
        }
        acc = vpadalq_s16(acc, s);
    }
    std::int32_t sum = vaddvq_s32(acc);
    for (std::size_t p = 0; p < 4; ++p)
        for (std::size_t i = j; i < n; ++i) sum += std::int32_t((c[i] >> (2 * p)) & 3) * w[p * plane + i];
    return sum;
}

// PQ4 fast scan: tbl looks 16 nibbles up in a table held in a register.
void pq4_block_neon(const std::uint8_t* lut, const std::uint8_t* block, std::size_t n, std::uint32_t* sums) {
    const uint8x16_t low = vdupq_n_u8(15);
    for (std::size_t i = 0; i < 32; ++i) sums[i] = 0;
    for (std::size_t b = 0; b < n;) {
        uint16x8_t s[4] = {vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0), vdupq_n_u16(0)};
        for (const std::size_t end = n - b > 128 ? b + 128 : n; b < end; ++b, lut += 32, block += 32) {
            const uint8x16_t first = vld1q_u8(lut), second = vld1q_u8(lut + 16);
            for (std::size_t h = 0; h < 2; ++h) {
                const uint8x16_t code = vld1q_u8(block + 16 * h);
                const uint8x16_t x = vqtbl1q_u8(first, vandq_u8(code, low)), y = vqtbl1q_u8(second, vshrq_n_u8(code, 4));
                s[2 * h] = vaddq_u16(s[2 * h], vaddl_u8(vget_low_u8(x), vget_low_u8(y)));
                s[2 * h + 1] = vaddq_u16(s[2 * h + 1], vaddl_u8(vget_high_u8(x), vget_high_u8(y)));
            }
        }
        for (std::size_t q = 0; q < 4; ++q) {
            vst1q_u32(sums + 8 * q, vaddw_u16(vld1q_u32(sums + 8 * q), vget_low_u16(s[q])));
            vst1q_u32(sums + 8 * q + 4, vaddw_u16(vld1q_u32(sums + 8 * q + 4), vget_high_u16(s[q])));
        }
    }
}

}  // namespace vecdb::kernels

#endif  // 64-bit ARM