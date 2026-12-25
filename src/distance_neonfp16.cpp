/**
 * @file distance_neonfp16.cpp
 * @brief Kernels for ARM CPUs with FP16 and FHM (Apple M1, Neoverse V1 and N2, and later).
 *
 * float16 pairs: fmlal multiplies float16 values and adds the exact products to float32
 * sums, 8 values in two instructions and with no separate widening. For L2 the difference
 * is rounded to float16 (11 bits) first; dot products are as exact as the float32 kernels.
 *
 * Compiled with its own flags; only called after dispatch.cpp has confirmed the CPU has it.
 */
#include <arm_neon.h>

#include <cstdint>

#include "kernels.h"

namespace vecdb::kernels {
namespace {

inline float16x8_t load(const std::uint16_t* p) { return vreinterpretq_f16_u16(vld1q_u16(p)); }

/// The last n (1 to 15) values and zeros after them, so that no loop needs a scalar tail.
/// (A shared inline function here would be compiled with this file's instructions and
/// could then be used on CPUs without them: see kernels.h.)
struct Tail {
    std::uint16_t v[16] = {};
    Tail(const std::uint16_t* p, std::size_t n) {
        for (std::size_t j = 0; j < n; ++j) v[j] = p[j];
    }
};

struct Sums {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    void add_products(float16x8_t a0, float16x8_t b0, float16x8_t a1, float16x8_t b1) {
        s0 = vfmlalq_low_f16(s0, a0, b0);
        s1 = vfmlalq_high_f16(s1, a0, b0);
        s2 = vfmlalq_low_f16(s2, a1, b1);
        s3 = vfmlalq_high_f16(s3, a1, b1);
    }
    void add_squares(const std::uint16_t* a, const std::uint16_t* b) {  // 16 squared differences
        const float16x8_t d0 = vsubq_f16(load(a), load(b)), d1 = vsubq_f16(load(a + 8), load(b + 8));
        add_products(d0, d0, d1, d1);
    }
    float total() const { return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))); }
};

/// Squared L2 with the differences in float32.
float l2_wide(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    const auto add4 = [&acc](const std::uint16_t* x, const std::uint16_t* y) {
        const float32x4_t d = vsubq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x))), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(y))));
        acc = vfmaq_f32(acc, d, d);
    };
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) add4(a + j, b + j);
    if (j < n) add4(Tail(a + j, n - j).v, Tail(b + j, n - j).v);
    return vaddvq_f32(acc);
}

}  // namespace

float f16_pair_l2_neonfp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
    Sums sums;
    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) sums.add_squares(a + j, b + j);
    if (j < n) sums.add_squares(Tail(a + j, n - j).v, Tail(b + j, n - j).v);
    const float sum = sums.total();
    // Two values more than 65504 apart: their difference became infinity in float16.
    return sum <= 3.4e38f ? sum : l2_wide(a, b, n);
}

float f16_pair_dot_neonfp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
    Sums sums;
    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) sums.add_products(load(a + j), load(b + j), load(a + j + 8), load(b + j + 8));
    if (j < n) {
        const Tail x(a + j, n - j), y(b + j, n - j);
        sums.add_products(load(x.v), load(y.v), load(x.v + 8), load(y.v + 8));
    }
    return sums.total();
}

}  // namespace vecdb::kernels
