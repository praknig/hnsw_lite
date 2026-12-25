/**
 * @file distance_scalar.cpp
 * @brief Scalar kernels: one float per step. Works on every CPU.
 *
 * This is the simplest, most obviously correct version. It is the fallback when
 * no SIMD is available and the speed baseline in benchmarks. The compiler does
 * not turn these loops into SIMD on its own, because that would change the order
 * of float additions, which strict floating-point rules forbid.
 *
 * Works for any n (no multiple-of-16 requirement).
 */
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "half.h"
#include "kernels.h"

namespace vecdb::kernels {
namespace {

/// Sum of (a[i] - b[i])^2.
float l2(const float* a, const float* b, std::size_t n) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

/// Sum of a[i] * b[i].
float dot(const float* a, const float* b, std::size_t n) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

}  // namespace

/// Squared L2 distance.
float l2_scalar(const float* a, const float* b, std::size_t n) { return l2(a, b, n); }

/// Inner-product distance: -(a . b), so smaller means closer.
float ip_scalar(const float* a, const float* b, std::size_t n) { return -dot(a, b, n); }

/// Cosine distance for normalized vectors: 1 - (a . b).
float cos_scalar(const float* a, const float* b, std::size_t n) { return 1.0f - dot(a, b, n); }

/// Sum of |a[i] - b[i]|.
float l1_scalar(const float* a, const float* b, std::size_t n) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) sum += std::fabs(a[i] - b[i]);
    return sum;
}

/// The number of bits that differ. Exact: a float holds every count up to 2^24, and a row
/// holds at most 2^24 packed dimensions.
float hamming_scalar(const float* a, const float* b, std::size_t n) {
    std::uint64_t bits = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t x, y;
        std::memcpy(&x, a + i, 4);
        std::memcpy(&y, b + i, 4);
        bits += static_cast<std::uint64_t>(std::popcount(x ^ y));
    }
    return static_cast<float>(bits);
}


float sq8_l2_scalar(const float* t, const float* s, const std::uint8_t* c, std::size_t n) {
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const float diff = t[j] - float(c[j]) * s[j];
        sum += diff * diff;
    }
    return sum;
}

float sq8_dot_scalar(const float* w, const std::uint8_t* c, std::size_t n) {
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += w[j] * float(c[j]);
    return sum;
}

float bits_sum_scalar(const float* w, const std::uint8_t* c, std::size_t n) {
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j)
        if ((c[j / 8] >> (j % 8)) & 1u) sum += w[j];
    return sum;
}

// Half precision: the reference results the SIMD versions must match.
float f16_l2_scalar(const float* q, const std::uint16_t* c, std::size_t n) {
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const float d = q[j] - f16_to_float(c[j]);
        sum += d * d;
    }
    return sum;
}
float f16_dot_scalar(const float* q, const std::uint16_t* c, std::size_t n) {
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += q[j] * f16_to_float(c[j]);
    return sum;
}
float bf16_l2_scalar(const float* q, const std::uint16_t* c, std::size_t n) {
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const float d = q[j] - bf16_to_float(c[j]);
        sum += d * d;
    }
    return sum;
}
float bf16_dot_scalar(const float* q, const std::uint16_t* c, std::size_t n) {
    float sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += q[j] * bf16_to_float(c[j]);
    return sum;
}

void f16_decode_scalar(const std::uint16_t* c, float* out, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) out[j] = f16_to_float(c[j]);
}
void bf16_decode_scalar(const std::uint16_t* c, float* out, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) out[j] = bf16_to_float(c[j]);
}

std::int32_t sq8_dot_i8_scalar(const std::int8_t* w, const std::uint8_t* c, std::size_t n) {
    std::int32_t sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += std::int32_t(c[j]) * std::int32_t(w[j]);
    return sum;
}

std::int32_t bits4_dot_i8_scalar(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n) {
    std::int32_t sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += std::int32_t(c[j] & 15) * w[j] + std::int32_t(c[j] >> 4) * w[plane + j];
    return sum;
}
std::int32_t bits2_dot_i8_scalar(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n) {
    std::int32_t sum = 0;
    for (std::size_t p = 0; p < 4; ++p)
        for (std::size_t j = 0; j < n; ++j) sum += std::int32_t((c[j] >> (2 * p)) & 3) * w[p * plane + j];
    return sum;
}
void pq4_block_scalar(const std::uint8_t* lut, const std::uint8_t* block, std::size_t n, std::uint32_t* sums) {
    for (std::size_t i = 0; i < 32; ++i) sums[i] = 0;
    for (std::size_t b = 0; b < n; ++b, lut += 32, block += 32)
        for (std::size_t i = 0; i < 32; ++i) sums[i] += std::uint32_t(lut[block[i] & 15]) + lut[16 + (block[i] >> 4)];
}

}  // namespace vecdb::kernels