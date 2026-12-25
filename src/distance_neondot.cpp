/**
 * @file distance_neondot.cpp
 * @brief ARMv8.2 DotProd kernels (Apple M1, Graviton 2, Cortex-A76 and later).
 *
 * sdot multiplies signed bytes and adds each group of four products to a 32-bit sum. The
 * codes are unsigned, so each is lowered by 128 to be signed; adding 128 times the sum of
 * the weights gives back the exact integer the other kernels compute.
 *
 * Compiled with its own flags; only called after dispatch.cpp has confirmed the CPU has it.
 */
#include <arm_neon.h>

#include <cstdint>

#include "kernels.h"

namespace vecdb::kernels {

std::int32_t sq8_dot_i8_neondot(const std::int8_t* w, const std::uint8_t* c, std::size_t n) {
    const uint8x16_t flip = vdupq_n_u8(0x80);
    const int8x16_t ones = vdupq_n_s8(1);
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0, weights = a0;
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        const int8x16_t w0 = vld1q_s8(w + j), w1 = vld1q_s8(w + j + 16), w2 = vld1q_s8(w + j + 32), w3 = vld1q_s8(w + j + 48);
        a0 = vdotq_s32(a0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c + j), flip)), w0);
        a1 = vdotq_s32(a1, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c + j + 16), flip)), w1);
        a2 = vdotq_s32(a2, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c + j + 32), flip)), w2);
        a3 = vdotq_s32(a3, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c + j + 48), flip)), w3);
        // Weights are within [-63, 63]: two of them added still fit a signed byte.
        weights = vdotq_s32(vdotq_s32(weights, vaddq_s8(w0, w1), ones), vaddq_s8(w2, w3), ones);
    }
    for (; j + 16 <= n; j += 16) {
        const int8x16_t wj = vld1q_s8(w + j);
        a0 = vdotq_s32(a0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c + j), flip)), wj);
        weights = vdotq_s32(weights, wj, ones);
    }
    std::int32_t sum = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3))) + 128 * vaddvq_s32(weights);
    for (; j < n; ++j) sum += std::int32_t(c[j]) * std::int32_t(w[j]);
    return sum;
}

}  // namespace vecdb::kernels
