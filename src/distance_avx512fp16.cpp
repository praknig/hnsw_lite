/**
 * @file distance_avx512fp16.cpp
 * @brief Kernels for CPUs with AVX-512 FP16 (x86-64: Sapphire Rapids and later), which all
 *        have VPOPCNTDQ as well.
 *
 * float16 pairs: subtracting and multiplying 32 float16 values at a time, without widening
 * them, is about twice as fast as the float32 kernels on vectors in cache. The sums are kept
 * in float16 too, which limits what they can hold:
 *  - Precision: 11 bits, so the result has a relative error of about 1e-3. Searches use it to
 *    rank candidates only.
 *  - Range: a lane overflows above 65504, and squares below 6e-5 lose bits. Both are detected
 *    from the result, and the distance is then computed again in float32. Embeddings
 *    (values around 0.01 to 10) do not get there.
 *
 * Compiled with its own flags; only called after dispatch.cpp has confirmed the CPU has it.
 */
#include <immintrin.h>

#include <cstdint>

#include "kernels.h"

namespace vecdb::kernels {
namespace {

inline __m512h load(const std::uint16_t* p) { return _mm512_castsi512_ph(_mm512_loadu_si512(p)); }
/// The last n (1 to 31) values, the rest zero; nothing beyond them is read.
inline __m512h load_part(const std::uint16_t* p, std::size_t n) {
    return _mm512_castsi512_ph(_mm512_maskz_loadu_epi16((__mmask32(1) << n) - 1, p));
}
/// The sum of all lanes, added in float32.
inline float sum_wide(__m512h v) {
    const __m512i i = _mm512_castph_si512(v);
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(i)), _mm512_cvtph_ps(_mm512_extracti64x4_epi64(i, 1))));
}
/// 16 values (or the last n of them, the rest zero) widened to float32.
inline __m512 widen(const std::uint16_t* p, std::size_t n) {
    const __mmask16 m = n >= 16 ? __mmask16(0xFFFF) : static_cast<__mmask16>((1u << n) - 1);
    return _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(m, p));
}

/// The same distances in float32, for values the float16 sums cannot hold.
float l2_wide(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
    __m512 acc = _mm512_setzero_ps();
    for (std::size_t j = 0; j < n; j += 16) {
        const __m512 d = _mm512_sub_ps(widen(a + j, n - j), widen(b + j, n - j));
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    return _mm512_reduce_add_ps(acc);
}
float dot_wide(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
    __m512 acc = _mm512_setzero_ps();
    for (std::size_t j = 0; j < n; j += 16) acc = _mm512_fmadd_ps(widen(a + j, n - j), widen(b + j, n - j), acc);
    return _mm512_reduce_add_ps(acc);
}
/// Neither infinity nor NaN, without library calls (this file is built for one CPU level).
inline bool in_range(float x) { return x <= 3.4e38f && x >= -3.4e38f; }

}  // namespace

float f16_pair_l2_avx512fp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
    __m512h s0 = _mm512_setzero_ph(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t j = 0;
    for (; j + 128 <= n; j += 128) {
        const __m512h d0 = _mm512_sub_ph(load(a + j), load(b + j));
        const __m512h d1 = _mm512_sub_ph(load(a + j + 32), load(b + j + 32));
        const __m512h d2 = _mm512_sub_ph(load(a + j + 64), load(b + j + 64));
        const __m512h d3 = _mm512_sub_ph(load(a + j + 96), load(b + j + 96));
        s0 = _mm512_fmadd_ph(d0, d0, s0);
        s1 = _mm512_fmadd_ph(d1, d1, s1);
        s2 = _mm512_fmadd_ph(d2, d2, s2);
        s3 = _mm512_fmadd_ph(d3, d3, s3);
    }
    for (; j + 32 <= n; j += 32) {
        const __m512h d = _mm512_sub_ph(load(a + j), load(b + j));
        s0 = _mm512_fmadd_ph(d, d, s0);
    }
    if (j < n) {
        const __m512h d = _mm512_sub_ph(load_part(a + j, n - j), load_part(b + j, n - j));
        s1 = _mm512_fmadd_ph(d, d, s1);
    }
    const float sum = sum_wide(s0) + sum_wide(s1) + sum_wide(s2) + sum_wide(s3);
    // Squares averaging below 2^-14 (6e-5) are rounded to few bits, or to nothing.
    if (!in_range(sum) || sum < static_cast<float>(n) * 6.1035e-5f) return l2_wide(a, b, n);
    return sum;
}

float f16_pair_dot_avx512fp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
    __m512h s0 = _mm512_setzero_ph(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t j = 0;
    for (; j + 128 <= n; j += 128) {
        s0 = _mm512_fmadd_ph(load(a + j), load(b + j), s0);
        s1 = _mm512_fmadd_ph(load(a + j + 32), load(b + j + 32), s1);
        s2 = _mm512_fmadd_ph(load(a + j + 64), load(b + j + 64), s2);
        s3 = _mm512_fmadd_ph(load(a + j + 96), load(b + j + 96), s3);
    }
    for (; j + 32 <= n; j += 32) s0 = _mm512_fmadd_ph(load(a + j), load(b + j), s0);
    if (j < n) s1 = _mm512_fmadd_ph(load_part(a + j, n - j), load_part(b + j, n - j), s1);
    const float sum = sum_wide(s0) + sum_wide(s1) + sum_wide(s2) + sum_wide(s3);
    // Products averaging below 2^-17 (8e-6) may each have been rounded to few bits. Larger
    // ones that cancel look the same, and are computed again for nothing: rare, and harmless.
    const float least = static_cast<float>(n) * 7.6294e-6f;
    if (!in_range(sum) || (sum < least && sum > -least)) return dot_wide(a, b, n);
    return sum;
}

/// The number of bits that differ, counted 32 bits at a time by vpopcntd.
float hamming_avx512popcnt(const float* a, const float* b, std::size_t n) {
    __m512i s0 = _mm512_setzero_si512(), s1 = s0;
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm512_add_epi32(s0, _mm512_popcnt_epi32(_mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i))));
        s1 = _mm512_add_epi32(s1, _mm512_popcnt_epi32(_mm512_xor_si512(_mm512_loadu_si512(a + i + 16), _mm512_loadu_si512(b + i + 16))));
    }
    for (; i < n; i += 16)
        s0 = _mm512_add_epi32(s0, _mm512_popcnt_epi32(_mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i))));
    return static_cast<float>(_mm512_reduce_add_epi32(_mm512_add_epi32(s0, s1)));
}

}  // namespace vecdb::kernels
