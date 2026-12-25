/**
 * @file distance_avx2.cpp
 * @brief AVX2 + FMA kernels: 8 floats per instruction (x86-64 only).
 *
 * Compiled with -mavx2 -mfma (or /arch:AVX2). Only called after dispatch.cpp has
 * confirmed the CPU supports AVX2 and FMA.
 *
 * How each kernel works:
 *  1. Main loop: 32 floats per step, split into 4 independent running sums,
 *     so the CPU can work on 4 additions at once instead of waiting on one.
 *  2. Leftover loop: 8 floats per step for the last 16 floats, if any.
 *  3. Final sum: add the 4 running sums, then add the 8 values inside it.
 *
 * Requires n to be a multiple of 8 (the padded stride, a multiple of 16, always is).
 * Uses unaligned loads, which are just as fast on aligned data and never crash.
 */
#include <immintrin.h>

#include <cstdint>

#include "half.h"
#include "kernels.h"

namespace vecdb::kernels {
namespace {

/// Adds the 8 floats inside one register into a single float.
inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));  // 8 -> 4
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));                                         // 4 -> 2
    s = _mm_add_ss(s, _mm_movehdup_ps(s));                                          // 2 -> 1
    return _mm_cvtss_f32(s);
}

/// Sum of (a[i] - b[i])^2.
inline float l2(const float* a, const float* b, std::size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s0 = _mm256_fmadd_ps(d0, d0, s0);  // s0 += d0 * d0
        s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2);
        s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    for (; i < n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    return hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

/// Sum of a[i] * b[i].
inline float dot(const float* a, const float* b, std::size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i < n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    return hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

}  // namespace

/// Squared L2 distance.
float l2_avx2(const float* a, const float* b, std::size_t n) { return l2(a, b, n); }

/// Inner-product distance: -(a . b).
float ip_avx2(const float* a, const float* b, std::size_t n) { return -dot(a, b, n); }

/// Cosine distance for normalized vectors: 1 - (a . b).
float cos_avx2(const float* a, const float* b, std::size_t n) { return 1.0f - dot(a, b, n); }

/// Sum of |a[i] - b[i]|: the sign bit cleared, then added.
float l1_avx2(const float* a, const float* b, std::size_t n) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_add_ps(s0, _mm256_andnot_ps(sign, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i))));
        s1 = _mm256_add_ps(s1, _mm256_andnot_ps(sign, _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8))));
        s2 = _mm256_add_ps(s2, _mm256_andnot_ps(sign, _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16))));
        s3 = _mm256_add_ps(s3, _mm256_andnot_ps(sign, _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24))));
    }
    for (; i < n; i += 8)
        s0 = _mm256_add_ps(s0, _mm256_andnot_ps(sign, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i))));
    return hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

/// The number of bits that differ: each half byte's count looked up (vpshufb), the byte
/// counts summed into four 64-bit sums (vpsadbw).
float hamming_avx2(const float* a, const float* b, std::size_t n) {
    const __m256i counts = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(0x0F);
    __m256i acc = _mm256_setzero_si256();
    for (std::size_t i = 0; i < n; i += 8) {
        const __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
                                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i bytes = _mm256_add_epi8(_mm256_shuffle_epi8(counts, _mm256_and_si256(x, low)),  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
                                              _mm256_shuffle_epi8(counts, _mm256_and_si256(_mm256_srli_epi16(x, 4), low)));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(bytes, _mm256_setzero_si256()));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
    }
    alignas(32) std::uint64_t sums[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sums), acc);
    return static_cast<float>(sums[0] + sums[1] + sums[2] + sums[3]);
}


namespace {
inline __m256 bytes8(const std::uint8_t* c) {  // 8 bytes, widened to 8 floats
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c))));
}
}  // namespace

float sq8_l2_avx2(const float* t, const float* s, const std::uint8_t* c, std::size_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        const __m256 d0 = _mm256_fnmadd_ps(bytes8(c + j), _mm256_loadu_ps(s + j), _mm256_loadu_ps(t + j));
        const __m256 d1 = _mm256_fnmadd_ps(bytes8(c + j + 8), _mm256_loadu_ps(s + j + 8), _mm256_loadu_ps(t + j + 8));
        const __m256 d2 = _mm256_fnmadd_ps(bytes8(c + j + 16), _mm256_loadu_ps(s + j + 16), _mm256_loadu_ps(t + j + 16));
        const __m256 d3 = _mm256_fnmadd_ps(bytes8(c + j + 24), _mm256_loadu_ps(s + j + 24), _mm256_loadu_ps(t + j + 24));
        a0 = _mm256_fmadd_ps(d0, d0, a0);
        a1 = _mm256_fmadd_ps(d1, d1, a1);
        a2 = _mm256_fmadd_ps(d2, d2, a2);
        a3 = _mm256_fmadd_ps(d3, d3, a3);
    }
    for (; j + 8 <= n; j += 8) {
        const __m256 d = _mm256_fnmadd_ps(bytes8(c + j), _mm256_loadu_ps(s + j), _mm256_loadu_ps(t + j));
        a0 = _mm256_fmadd_ps(d, d, a0);
    }
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; j < n; ++j) {
        const float diff = t[j] - float(c[j]) * s[j];
        sum += diff * diff;
    }
    return sum;
}

float sq8_dot_avx2(const float* w, const std::uint8_t* c, std::size_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        a0 = _mm256_fmadd_ps(bytes8(c + j), _mm256_loadu_ps(w + j), a0);
        a1 = _mm256_fmadd_ps(bytes8(c + j + 8), _mm256_loadu_ps(w + j + 8), a1);
        a2 = _mm256_fmadd_ps(bytes8(c + j + 16), _mm256_loadu_ps(w + j + 16), a2);
        a3 = _mm256_fmadd_ps(bytes8(c + j + 24), _mm256_loadu_ps(w + j + 24), a3);
    }
    for (; j + 8 <= n; j += 8) a0 = _mm256_fmadd_ps(bytes8(c + j), _mm256_loadu_ps(w + j), a0);
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; j < n; ++j) sum += w[j] * float(c[j]);
    return sum;
}

float bits_sum_avx2(const float* w, const std::uint8_t* c, std::size_t n) {
    // Shifting each byte left by {31,30,29,28,27,26,25,24} puts bit k in lane k's
    // sign bit, which vblendvps reads directly — 2 vector ops per 8 dims instead of 4.
    const __m256i shift = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256 zero = _mm256_setzero_ps();
    __m256 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        const std::size_t b = j >> 3;
        const __m256 m0 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(c[b]), shift));
        const __m256 m1 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(c[b + 1]), shift));
        const __m256 m2 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(c[b + 2]), shift));
        const __m256 m3 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(c[b + 3]), shift));
        a0 = _mm256_add_ps(a0, _mm256_blendv_ps(zero, _mm256_loadu_ps(w + j), m0));
        a1 = _mm256_add_ps(a1, _mm256_blendv_ps(zero, _mm256_loadu_ps(w + j + 8), m1));
        a2 = _mm256_add_ps(a2, _mm256_blendv_ps(zero, _mm256_loadu_ps(w + j + 16), m2));
        a3 = _mm256_add_ps(a3, _mm256_blendv_ps(zero, _mm256_loadu_ps(w + j + 24), m3));
    }
    for (; j + 8 <= n; j += 8) {  // one code byte: 8 dimensions
        const __m256 m = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(c[j >> 3]), shift));
        a0 = _mm256_add_ps(a0, _mm256_blendv_ps(zero, _mm256_loadu_ps(w + j), m));
    }
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; j < n; ++j)
        if ((c[j >> 3] >> (j & 7u)) & 1u) sum += w[j];
    return sum;
}

// Half precision: 8 values per step. float16 widens with F16C (vcvtph2ps); bfloat16
// is the top half of a float32, so widening is a zero-extension and a 16-bit shift.
namespace {
inline __m256 f16x8(const std::uint16_t* c) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c))); }
inline float f16x1(std::uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h)))); }
inline __m256 bf16x8(const std::uint16_t* c) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c))), 16));
}
}  // namespace

float f16_l2_avx2(const float* q, const std::uint16_t* c, std::size_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(q + j), f16x8(c + j));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(q + j + 8), f16x8(c + j + 8));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(q + j + 16), f16x8(c + j + 16));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(q + j + 24), f16x8(c + j + 24));
        a0 = _mm256_fmadd_ps(d0, d0, a0);
        a1 = _mm256_fmadd_ps(d1, d1, a1);
        a2 = _mm256_fmadd_ps(d2, d2, a2);
        a3 = _mm256_fmadd_ps(d3, d3, a3);
    }
    for (; j + 8 <= n; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(q + j), f16x8(c + j));
        a0 = _mm256_fmadd_ps(d, d, a0);
    }
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; j < n; ++j) {
        const float d = q[j] - f16x1(c[j]);
        sum += d * d;
    }
    return sum;
}
float f16_dot_avx2(const float* q, const std::uint16_t* c, std::size_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j), f16x8(c + j), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j + 8), f16x8(c + j + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j + 16), f16x8(c + j + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j + 24), f16x8(c + j + 24), a3);
    }
    for (; j + 8 <= n; j += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j), f16x8(c + j), a0);
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; j < n; ++j) sum += q[j] * f16x1(c[j]);
    return sum;
}
float bf16_l2_avx2(const float* q, const std::uint16_t* c, std::size_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(q + j), bf16x8(c + j));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(q + j + 8), bf16x8(c + j + 8));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(q + j + 16), bf16x8(c + j + 16));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(q + j + 24), bf16x8(c + j + 24));
        a0 = _mm256_fmadd_ps(d0, d0, a0);
        a1 = _mm256_fmadd_ps(d1, d1, a1);
        a2 = _mm256_fmadd_ps(d2, d2, a2);
        a3 = _mm256_fmadd_ps(d3, d3, a3);
    }
    for (; j + 8 <= n; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(q + j), bf16x8(c + j));
        a0 = _mm256_fmadd_ps(d, d, a0);
    }
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; j < n; ++j) {
        const float d = q[j] - bf16_to_float(c[j]);
        sum += d * d;
    }
    return sum;
}
float bf16_dot_avx2(const float* q, const std::uint16_t* c, std::size_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j), bf16x8(c + j), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j + 8), bf16x8(c + j + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j + 16), bf16x8(c + j + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j + 24), bf16x8(c + j + 24), a3);
    }
    for (; j + 8 <= n; j += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + j), bf16x8(c + j), a0);
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; j < n; ++j) sum += q[j] * bf16_to_float(c[j]);
    return sum;
}

void f16_decode_avx2(const std::uint16_t* c, float* out, std::size_t n) {
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) _mm256_storeu_ps(out + j, f16x8(c + j));
    for (; j < n; ++j) out[j] = f16x1(c[j]);
}
void bf16_decode_avx2(const std::uint16_t* c, float* out, std::size_t n) {
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) _mm256_storeu_ps(out + j, bf16x8(c + j));
    for (; j < n; ++j) out[j] = bf16_to_float(c[j]);
}

// SQ8 in integers: 64 code bytes per step (2 independent accumulators; exact).
std::int32_t sq8_dot_i8_avx2(const std::int8_t* w, const std::uint8_t* c, std::size_t n) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0;
    const __m256i ones = _mm256_set1_epi16(1);
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        const __m256i p0 = _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + j)),
                                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + j)));
        const __m256i p1 = _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + j + 32)),
                                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + j + 32)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p0, ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p1, ones));
    }
    for (; j + 32 <= n; j += 32) {
        const __m256i pairs = _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + j)),
                                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + j)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(pairs, ones));
    }
    const __m256i acc = _mm256_add_epi32(a0, a1);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    std::int32_t sum = _mm_cvtsi128_si32(s);
    for (; j < n; ++j) sum += std::int32_t(c[j]) * std::int32_t(w[j]);
    return sum;
}

// Codes of 4 and 2 bits. A pair of products is at most 2 * 15 * 127 = 3810 (2 * 3 * 127 for
// 2 bits), so the planes' pairs can be added in 16 bits before widening.
namespace {
inline std::int32_t hsum_i32(__m256i acc) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}
inline __m256i load32(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
}  // namespace
std::int32_t bits4_dot_i8_avx2(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n) {
    __m256i acc = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1), low = _mm256_set1_epi8(15);
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        const __m256i code = load32(c + j);
        const __m256i a = _mm256_maddubs_epi16(_mm256_and_si256(code, low), load32(w + j));
        const __m256i b = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(code, 4), low), load32(w + plane + j));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_add_epi16(a, b), ones));
    }
    std::int32_t sum = hsum_i32(acc);
    for (; j < n; ++j) sum += std::int32_t(c[j] & 15) * w[j] + std::int32_t(c[j] >> 4) * w[plane + j];
    return sum;
}
std::int32_t bits2_dot_i8_avx2(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n) {
    __m256i acc = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1), low = _mm256_set1_epi8(3);
    std::size_t j = 0;
    for (; j + 32 <= n; j += 32) {
        const __m256i code = load32(c + j);
        __m256i pairs = _mm256_maddubs_epi16(_mm256_and_si256(code, low), load32(w + j));
        pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(code, 2), low), load32(w + plane + j)));
        pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(code, 4), low), load32(w + 2 * plane + j)));
        pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(code, 6), low), load32(w + 3 * plane + j)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
    }
    std::int32_t sum = hsum_i32(acc);
    for (std::size_t p = 0; p < 4; ++p)
        for (std::size_t i = j; i < n; ++i) sum += std::int32_t((c[i] >> (2 * p)) & 3) * w[p * plane + i];
    return sum;
}

// PQ4 fast scan: vpshufb looks 32 nibbles up in a 16-byte table held in a register. Sums are
// kept in 16 bits, the even and odd codes apart, and widened every 128 bytes of code (256
// lookups of at most 255 still fit).
void pq4_block_avx2(const std::uint8_t* lut, const std::uint8_t* block, std::size_t n, std::uint32_t* sums) {
    const __m256i low = _mm256_set1_epi8(15), bytes = _mm256_set1_epi16(255), zero = _mm256_setzero_si256();
    __m256i total[4] = {zero, zero, zero, zero};
    for (std::size_t b = 0; b < n;) {
        __m256i even = zero, odd = zero;
        for (const std::size_t end = n - b > 128 ? b + 128 : n; b < end; ++b, lut += 32, block += 32) {
            const __m256i code = load32(block), tables = load32(lut);
            const __m256i x = _mm256_shuffle_epi8(_mm256_permute2x128_si256(tables, tables, 0x00), _mm256_and_si256(code, low));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
            const __m256i y = _mm256_shuffle_epi8(_mm256_permute2x128_si256(tables, tables, 0x11), _mm256_and_si256(_mm256_srli_epi16(code, 4), low));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
            even = _mm256_add_epi16(even, _mm256_add_epi16(_mm256_and_si256(x, bytes), _mm256_and_si256(y, bytes)));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
            odd = _mm256_add_epi16(odd, _mm256_add_epi16(_mm256_srli_epi16(x, 8), _mm256_srli_epi16(y, 8)));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
        }
        const __m256i lo = _mm256_unpacklo_epi16(even, odd), hi = _mm256_unpackhi_epi16(even, odd);  // back in order, lane by lane  GCOVR_EXCL_BR_LINE: intrinsics have no branches
        const __m256i first = _mm256_permute2x128_si256(lo, hi, 0x20), second = _mm256_permute2x128_si256(lo, hi, 0x31);  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
        total[0] = _mm256_add_epi32(total[0], _mm256_cvtepu16_epi32(_mm256_castsi256_si128(first)));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
        total[1] = _mm256_add_epi32(total[1], _mm256_cvtepu16_epi32(_mm256_extracti128_si256(first, 1)));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
        total[2] = _mm256_add_epi32(total[2], _mm256_cvtepu16_epi32(_mm256_castsi256_si128(second)));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
        total[3] = _mm256_add_epi32(total[3], _mm256_cvtepu16_epi32(_mm256_extracti128_si256(second, 1)));  // GCOVR_EXCL_BR_LINE: intrinsics have no branches
    }
    for (std::size_t i = 0; i < 4; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums + 8 * i), total[i]);
}

}  // namespace vecdb::kernels