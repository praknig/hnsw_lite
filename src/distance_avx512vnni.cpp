/**
 * @file distance_avx512vnni.cpp
 * @brief AVX-512 VNNI kernels (x86-64: Cascade Lake, Ice Lake, Zen 4 and later).
 *
 * vpdpbusd multiplies unsigned bytes by signed bytes and adds each group of four products
 * to a 32-bit sum, in one instruction: what the AVX-512BW kernel does in three. The result
 * is the same exact integer.
 *
 * Compiled with its own flags; only called after dispatch.cpp has confirmed the CPU has it.
 */
#include <immintrin.h>

#include <cstdint>

#include "kernels.h"

namespace vecdb::kernels {

// SQ8 in integers, 256 bytes per step: vpdpbusd takes 5 cycles and two start per cycle, so
// several independent sums keep it busy.
std::int32_t sq8_dot_i8_avx512vnni(const std::int8_t* w, const std::uint8_t* c, std::size_t n) {
    __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t j = 0;
    for (; j + 256 <= n; j += 256) {
        a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(c + j), _mm512_loadu_si512(w + j));
        a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(c + j + 64), _mm512_loadu_si512(w + j + 64));
        a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(c + j + 128), _mm512_loadu_si512(w + j + 128));
        a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(c + j + 192), _mm512_loadu_si512(w + j + 192));
    }
    for (; j + 64 <= n; j += 64) a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(c + j), _mm512_loadu_si512(w + j));
    if (j < n) {  // the last 1 to 63 bytes: the lanes beyond them read as zero, and are not read from memory
        const __mmask64 rest = (__mmask64(1) << (n - j)) - 1;
        a1 = _mm512_dpbusd_epi32(a1, _mm512_maskz_loadu_epi8(rest, c + j), _mm512_maskz_loadu_epi8(rest, w + j));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3)));
}

}  // namespace vecdb::kernels
