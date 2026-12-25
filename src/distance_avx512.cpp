/**
 * @file distance_avx512.cpp
 * @brief AVX-512F kernels: 16 floats per instruction (x86-64 only).
 *
 * Compiled with -mavx512f (or /arch:AVX512). Only called after dispatch.cpp has
 * confirmed the CPU and operating system support AVX-512.
 *
 * Same structure as the AVX2 version, with registers twice as wide:
 *  1. Main loop: 64 floats per step in 4 independent running sums.
 *  2. Leftover loop: 16 floats per step.
 *  3. Final sum: _mm512_reduce_add_ps adds the 16 values inside a register.
 *
 * Requires n to be a multiple of 16 (the padded stride always is).
 */
#include <immintrin.h>

#include <cstdint>
#include <cstring>

#include "half.h"
#include "kernels.h"

namespace vecdb::kernels {
namespace {

/// Sum of (a[i] - b[i])^2.
inline float l2(const float* a, const float* b, std::size_t n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2);
        s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i < n; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

/// Sum of a[i] * b[i].
inline float dot(const float* a, const float* b, std::size_t n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    for (; i < n; i += 16)
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

}  // namespace

/// Squared L2 distance.
float l2_avx512(const float* a, const float* b, std::size_t n) { return l2(a, b, n); }

/// Inner-product distance: -(a . b).
float ip_avx512(const float* a, const float* b, std::size_t n) { return -dot(a, b, n); }

/// Cosine distance for normalized vectors: 1 - (a . b).
float cos_avx512(const float* a, const float* b, std::size_t n) { return 1.0f - dot(a, b, n); }

/// Sum of |a[i] - b[i]|.
float l1_avx512(const float* a, const float* b, std::size_t n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        s0 = _mm512_add_ps(s0, _mm512_abs_ps(_mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i))));
        s1 = _mm512_add_ps(s1, _mm512_abs_ps(_mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16))));
        s2 = _mm512_add_ps(s2, _mm512_abs_ps(_mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32))));
        s3 = _mm512_add_ps(s3, _mm512_abs_ps(_mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48))));
    }
    for (; i < n; i += 16) s0 = _mm512_add_ps(s0, _mm512_abs_ps(_mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i))));
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

/// The number of bits that differ: as the AVX2 version, 64 bytes at a time.
float hamming_avx512(const float* a, const float* b, std::size_t n) {
    const __m512i counts = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const __m512i low = _mm512_set1_epi8(0x0F);
    __m512i acc = _mm512_setzero_si512();
    for (std::size_t i = 0; i < n; i += 16) {
        const __m512i x = _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
        const __m512i bytes = _mm512_add_epi8(_mm512_shuffle_epi8(counts, _mm512_and_si512(x, low)),
                                              _mm512_shuffle_epi8(counts, _mm512_and_si512(_mm512_srli_epi16(x, 4), low)));
        acc = _mm512_add_epi64(acc, _mm512_sad_epu8(bytes, _mm512_setzero_si512()));
    }
    return static_cast<float>(_mm512_reduce_add_epi64(acc));
}


namespace {
inline __m512 bytes16(const std::uint8_t* c) {  // 16 bytes, widened to 16 floats
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c))));
}
inline __m256 bytes8(const std::uint8_t* c) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c))));
}
inline __m128 bytes4(const std::uint8_t* c) {
    std::uint32_t u;
    std::memcpy(&u, c, sizeof u);
    return _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(u))));
}
inline float hsum256(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 sh = _mm_movehdup_ps(x);
    __m128 s = _mm_add_ps(x, sh);
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(sh, s)));
}
inline float hsum128(__m128 x) {
    __m128 sh = _mm_movehdup_ps(x);
    __m128 s = _mm_add_ps(x, sh);
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(sh, s)));
}
inline float f16x1(std::uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
}  // namespace

float sq8_l2_avx512(const float* t, const float* s, const std::uint8_t* c, std::size_t n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        const __m512 d0 = _mm512_fnmadd_ps(bytes16(c + j), _mm512_loadu_ps(s + j), _mm512_loadu_ps(t + j));
        const __m512 d1 = _mm512_fnmadd_ps(bytes16(c + j + 16), _mm512_loadu_ps(s + j + 16), _mm512_loadu_ps(t + j + 16));
        const __m512 d2 = _mm512_fnmadd_ps(bytes16(c + j + 32), _mm512_loadu_ps(s + j + 32), _mm512_loadu_ps(t + j + 32));
        const __m512 d3 = _mm512_fnmadd_ps(bytes16(c + j + 48), _mm512_loadu_ps(s + j + 48), _mm512_loadu_ps(t + j + 48));
        a0 = _mm512_fmadd_ps(d0, d0, a0);
        a1 = _mm512_fmadd_ps(d1, d1, a1);
        a2 = _mm512_fmadd_ps(d2, d2, a2);
        a3 = _mm512_fmadd_ps(d3, d3, a3);
    }
    for (; j + 16 <= n; j += 16) {
        const __m512 d = _mm512_fnmadd_ps(bytes16(c + j), _mm512_loadu_ps(s + j), _mm512_loadu_ps(t + j));
        a0 = _mm512_fmadd_ps(d, d, a0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    if (j + 8 <= n) {
        const __m256 d = _mm256_fnmadd_ps(bytes8(c + j), _mm256_loadu_ps(s + j), _mm256_loadu_ps(t + j));
        sum += hsum256(_mm256_mul_ps(d, d));
        j += 8;
    }
    if (j + 4 <= n) {
        const __m128 d = _mm_fnmadd_ps(bytes4(c + j), _mm_loadu_ps(s + j), _mm_loadu_ps(t + j));
        sum += hsum128(_mm_mul_ps(d, d));
        j += 4;
    }
    for (; j < n; ++j) {
        const float diff = t[j] - float(c[j]) * s[j];
        sum += diff * diff;
    }
    return sum;
}

float sq8_dot_avx512(const float* w, const std::uint8_t* c, std::size_t n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        a0 = _mm512_fmadd_ps(bytes16(c + j), _mm512_loadu_ps(w + j), a0);
        a1 = _mm512_fmadd_ps(bytes16(c + j + 16), _mm512_loadu_ps(w + j + 16), a1);
        a2 = _mm512_fmadd_ps(bytes16(c + j + 32), _mm512_loadu_ps(w + j + 32), a2);
        a3 = _mm512_fmadd_ps(bytes16(c + j + 48), _mm512_loadu_ps(w + j + 48), a3);
    }
    for (; j + 16 <= n; j += 16) a0 = _mm512_fmadd_ps(bytes16(c + j), _mm512_loadu_ps(w + j), a0);
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    if (j + 8 <= n) {
        sum += hsum256(_mm256_mul_ps(bytes8(c + j), _mm256_loadu_ps(w + j)));
        j += 8;
    }
    if (j + 4 <= n) {
        sum += hsum128(_mm_mul_ps(bytes4(c + j), _mm_loadu_ps(w + j)));
        j += 4;
    }
    for (; j < n; ++j) sum += w[j] * float(c[j]);
    return sum;
}

float bits_sum_avx512(const float* w, const std::uint8_t* c, std::size_t n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        std::uint64_t m64;
        std::memcpy(&m64, c + (j >> 3), sizeof m64);
        a0 = _mm512_mask_add_ps(a0, static_cast<__mmask16>(m64), a0, _mm512_loadu_ps(w + j));
        a1 = _mm512_mask_add_ps(a1, static_cast<__mmask16>(m64 >> 16), a1, _mm512_loadu_ps(w + j + 16));
        a2 = _mm512_mask_add_ps(a2, static_cast<__mmask16>(m64 >> 32), a2, _mm512_loadu_ps(w + j + 32));
        a3 = _mm512_mask_add_ps(a3, static_cast<__mmask16>(m64 >> 48), a3, _mm512_loadu_ps(w + j + 48));
    }
    for (; j + 16 <= n; j += 16) {  // two code bytes are exactly a 16-lane mask
        std::uint16_t m16;
        std::memcpy(&m16, c + (j >> 3), sizeof m16);
        a0 = _mm512_mask_add_ps(a0, static_cast<__mmask16>(m16), a0, _mm512_loadu_ps(w + j));
    }
    if (j < n) {
        const std::size_t rem = n - j;
        std::uint16_t m16 = c[j >> 3];
        if (rem > 8) m16 |= static_cast<std::uint16_t>(c[(j >> 3) + 1]) << 8;
        const __mmask16 m = static_cast<__mmask16>(m16 & ((1u << rem) - 1u));
        a0 = _mm512_mask_add_ps(a0, m, a0, _mm512_maskz_loadu_ps(m, w + j));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
}

// Half precision: 16 values per step (vcvtph2ps zmm is part of AVX-512F),
// with exact-width 8/4/1 tails so we never issue a 64-byte masked load across
// unprefetched cache-line or 4 KB page boundaries past the end of `c`.
namespace {
inline __m512 f16x16(const std::uint16_t* c) { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c))); }
inline __m256 f16x8(const std::uint16_t* c) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c))); }
inline __m128 f16x4(const std::uint16_t* c) { return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c))); }
inline __m512 bf16x16(const std::uint16_t* c) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c))), 16));
}
inline __m256 bf16x8(const std::uint16_t* c) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c))), 16));
}
inline __m128 bf16x4(const std::uint16_t* c) {
    return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c))), 16));
}
}  // namespace

float f16_l2_avx512(const float* q, const std::uint16_t* c, std::size_t n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(q + j), f16x16(c + j));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(q + j + 16), f16x16(c + j + 16));
        const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(q + j + 32), f16x16(c + j + 32));
        const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(q + j + 48), f16x16(c + j + 48));
        a0 = _mm512_fmadd_ps(d0, d0, a0);
        a1 = _mm512_fmadd_ps(d1, d1, a1);
        a2 = _mm512_fmadd_ps(d2, d2, a2);
        a3 = _mm512_fmadd_ps(d3, d3, a3);
    }
    for (; j + 16 <= n; j += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(q + j), f16x16(c + j));
        a0 = _mm512_fmadd_ps(d, d, a0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    if (j + 8 <= n) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(q + j), f16x8(c + j));
        sum += hsum256(_mm256_mul_ps(d, d));
        j += 8;
    }
    if (j + 4 <= n) {
        const __m128 d = _mm_sub_ps(_mm_loadu_ps(q + j), f16x4(c + j));
        sum += hsum128(_mm_mul_ps(d, d));
        j += 4;
    }
    for (; j < n; ++j) {
        const float d = q[j] - f16x1(c[j]);
        sum += d * d;
    }
    return sum;
}
float f16_dot_avx512(const float* q, const std::uint16_t* c, std::size_t n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j), f16x16(c + j), a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j + 16), f16x16(c + j + 16), a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j + 32), f16x16(c + j + 32), a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j + 48), f16x16(c + j + 48), a3);
    }
    for (; j + 16 <= n; j += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j), f16x16(c + j), a0);
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    if (j + 8 <= n) {
        sum += hsum256(_mm256_mul_ps(_mm256_loadu_ps(q + j), f16x8(c + j)));
        j += 8;
    }
    if (j + 4 <= n) {
        sum += hsum128(_mm_mul_ps(_mm_loadu_ps(q + j), f16x4(c + j)));
        j += 4;
    }
    for (; j < n; ++j) sum += q[j] * f16x1(c[j]);
    return sum;
}
float bf16_l2_avx512(const float* q, const std::uint16_t* c, std::size_t n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(q + j), bf16x16(c + j));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(q + j + 16), bf16x16(c + j + 16));
        const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(q + j + 32), bf16x16(c + j + 32));
        const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(q + j + 48), bf16x16(c + j + 48));
        a0 = _mm512_fmadd_ps(d0, d0, a0);
        a1 = _mm512_fmadd_ps(d1, d1, a1);
        a2 = _mm512_fmadd_ps(d2, d2, a2);
        a3 = _mm512_fmadd_ps(d3, d3, a3);
    }
    for (; j + 16 <= n; j += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(q + j), bf16x16(c + j));
        a0 = _mm512_fmadd_ps(d, d, a0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    if (j + 8 <= n) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(q + j), bf16x8(c + j));
        sum += hsum256(_mm256_mul_ps(d, d));
        j += 8;
    }
    if (j + 4 <= n) {
        const __m128 d = _mm_sub_ps(_mm_loadu_ps(q + j), bf16x4(c + j));
        sum += hsum128(_mm_mul_ps(d, d));
        j += 4;
    }
    for (; j < n; ++j) {
        const float d = q[j] - bf16_to_float(c[j]);
        sum += d * d;
    }
    return sum;
}
float bf16_dot_avx512(const float* q, const std::uint16_t* c, std::size_t n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j), bf16x16(c + j), a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j + 16), bf16x16(c + j + 16), a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j + 32), bf16x16(c + j + 32), a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j + 48), bf16x16(c + j + 48), a3);
    }
    for (; j + 16 <= n; j += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + j), bf16x16(c + j), a0);
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    if (j + 8 <= n) {
        sum += hsum256(_mm256_mul_ps(_mm256_loadu_ps(q + j), bf16x8(c + j)));
        j += 8;
    }
    if (j + 4 <= n) {
        sum += hsum128(_mm_mul_ps(_mm_loadu_ps(q + j), bf16x4(c + j)));
        j += 4;
    }
    for (; j < n; ++j) sum += q[j] * bf16_to_float(c[j]);
    return sum;
}

void f16_decode_avx512(const std::uint16_t* c, float* out, std::size_t n) {
    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) _mm512_storeu_ps(out + j, f16x16(c + j));
    if (j + 8 <= n) { _mm256_storeu_ps(out + j, f16x8(c + j)); j += 8; }
    if (j + 4 <= n) { _mm_storeu_ps(out + j, f16x4(c + j)); j += 4; }
    for (; j < n; ++j) out[j] = f16x1(c[j]);
}
void bf16_decode_avx512(const std::uint16_t* c, float* out, std::size_t n) {
    std::size_t j = 0;
    for (; j + 16 <= n; j += 16) _mm512_storeu_ps(out + j, bf16x16(c + j));
    if (j + 8 <= n) { _mm256_storeu_ps(out + j, bf16x8(c + j)); j += 8; }
    if (j + 4 <= n) { _mm_storeu_ps(out + j, bf16x4(c + j)); j += 4; }
    for (; j < n; ++j) out[j] = bf16_to_float(c[j]);
}

// SQ8 in integers, 128 bytes per step (2 independent accumulators; exact).
std::int32_t sq8_dot_i8_avx512(const std::int8_t* w, const std::uint8_t* c, std::size_t n) {
    __m512i a0 = _mm512_setzero_si512(), a1 = a0;
    const __m512i ones = _mm512_set1_epi16(1);
    std::size_t j = 0;
    for (; j + 128 <= n; j += 128) {
        const __m512i p0 = _mm512_maddubs_epi16(_mm512_loadu_si512(c + j), _mm512_loadu_si512(w + j));
        const __m512i p1 = _mm512_maddubs_epi16(_mm512_loadu_si512(c + j + 64), _mm512_loadu_si512(w + j + 64));
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(p0, ones));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(p1, ones));
    }
    for (; j + 64 <= n; j += 64) {
        const __m512i pairs = _mm512_maddubs_epi16(_mm512_loadu_si512(c + j), _mm512_loadu_si512(w + j));
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(pairs, ones));
    }
    std::int32_t sum = _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
    if (j + 32 <= n) {
        const __m256i p = _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + j)),
                                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + j)));
        const __m256i s256 = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xB1));
        sum += _mm_cvtsi128_si32(s128);
        j += 32;
    }
    if (j + 16 <= n) {
        const __m128i p = _mm_maddubs_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + j)),
                                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + j)));
        __m128i s128 = _mm_madd_epi16(p, _mm_set1_epi16(1));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xB1));
        sum += _mm_cvtsi128_si32(s128);
        j += 16;
    }
    for (; j < n; ++j) sum += std::int32_t(c[j]) * std::int32_t(w[j]);
    return sum;
}

// Codes of 4 and 2 bits: as the AVX2 kernels, 64 bytes per step.
std::int32_t bits4_dot_i8_avx512(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n) {
    __m512i acc = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi16(1), low = _mm512_set1_epi8(15);
    std::size_t j = 0;
    for (; j + 64 <= n; j += 64) {
        const __m512i code = _mm512_loadu_si512(c + j);
        const __m512i a = _mm512_maddubs_epi16(_mm512_and_si512(code, low), _mm512_loadu_si512(w + j));
        const __m512i b = _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(code, 4), low), _mm512_loadu_si512(w + plane + j));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_add_epi16(a, b), ones));
    }
    if (j < n) {  // the last 1 to 63 bytes: the lanes beyond them read as zero, and are not read from memory
        const __mmask64 rest = (__mmask64(1) << (n - j)) - 1;
        const __m512i code = _mm512_maskz_loadu_epi8(rest, c + j);
        const __m512i a = _mm512_maddubs_epi16(_mm512_and_si512(code, low), _mm512_maskz_loadu_epi8(rest, w + j));
        const __m512i b = _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(code, 4), low), _mm512_maskz_loadu_epi8(rest, w + plane + j));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_add_epi16(a, b), ones));
    }
    return _mm512_reduce_add_epi32(acc);
}
std::int32_t bits2_dot_i8_avx512(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n) {
    __m512i acc = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi16(1), low = _mm512_set1_epi8(3);
    for (std::size_t j = 0; j < n; j += 64) {
        const __mmask64 take = n - j >= 64 ? ~__mmask64(0) : (__mmask64(1) << (n - j)) - 1;
        const __m512i code = _mm512_maskz_loadu_epi8(take, c + j);
        __m512i pairs = _mm512_maddubs_epi16(_mm512_and_si512(code, low), _mm512_maskz_loadu_epi8(take, w + j));
        pairs = _mm512_add_epi16(pairs, _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(code, 2), low), _mm512_maskz_loadu_epi8(take, w + plane + j)));
        pairs = _mm512_add_epi16(pairs, _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(code, 4), low), _mm512_maskz_loadu_epi8(take, w + 2 * plane + j)));
        pairs = _mm512_add_epi16(pairs, _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(code, 6), low), _mm512_maskz_loadu_epi8(take, w + 3 * plane + j)));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(pairs, ones));
    }
    return _mm512_reduce_add_epi32(acc);
}

// PQ4 fast scan: two bytes of each of the 32 codes per step, each half of the register with
// its own two tables. Widened every 256 bytes of code: a 16-bit sum then holds 256 lookups.
void pq4_block_avx512(const std::uint8_t* lut, const std::uint8_t* block, std::size_t n, std::uint32_t* sums) {
    const __m512i low = _mm512_set1_epi8(15), bytes = _mm512_set1_epi16(255), zero = _mm512_setzero_si512();
    __m512i evens = zero, odds = zero;  // the sums of codes 0, 2, ... and of 1, 3, ...
    for (std::size_t b = 0; b < n;) {
        __m512i even = zero, odd = zero;
        for (const std::size_t end = n - b > 256 ? b + 256 : n; b < end; b += 2, lut += 64, block += 64) {
            const __mmask64 take = end - b >= 2 ? ~__mmask64(0) : __mmask64(0xFFFFFFFFu);  // an odd last byte: half a register
            const __m512i code = _mm512_maskz_loadu_epi8(take, block), tables = _mm512_maskz_loadu_epi8(take, lut);
            const __m512i x = _mm512_shuffle_epi8(_mm512_shuffle_i64x2(tables, tables, 0xA0), _mm512_and_si512(code, low));
            const __m512i y = _mm512_shuffle_epi8(_mm512_shuffle_i64x2(tables, tables, 0xF5), _mm512_and_si512(_mm512_srli_epi16(code, 4), low));
            even = _mm512_add_epi16(even, _mm512_add_epi16(_mm512_and_si512(x, bytes), _mm512_and_si512(y, bytes)));
            odd = _mm512_add_epi16(odd, _mm512_add_epi16(_mm512_srli_epi16(x, 8), _mm512_srli_epi16(y, 8)));
        }
        evens = _mm512_add_epi32(evens, _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(even)),
                                                         _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(even, 1))));
        odds = _mm512_add_epi32(odds, _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(odd)),
                                                       _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(odd, 1))));
    }
    const __m512i first = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);  // even and odd codes in turn
    _mm512_storeu_si512(sums, _mm512_permutex2var_epi32(evens, first, odds));
    _mm512_storeu_si512(sums + 16, _mm512_permutex2var_epi32(evens, _mm512_add_epi32(first, _mm512_set1_epi32(8)), odds));
}

}  // namespace vecdb::kernels