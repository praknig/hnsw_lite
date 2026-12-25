/**
 * @file kernels.h
 * @brief Internal declarations of every distance kernel (not part of the public API).
 *
 * Each kernel file (scalar, AVX2, AVX-512, NEON) defines three functions with the
 * DistanceFn shape: l2_*, ip_* and cos_*. dispatch.cpp picks among them.
 *
 * IMPORTANT: this header contains declarations only, no inline code. Kernel files
 * are compiled with special CPU flags (for example -mavx2). If they included a
 * header with inline functions, those functions could be compiled with AVX2
 * instructions and then used on CPUs without AVX2, causing a crash.
 */
#pragma once
#include <cstddef>
#include <cstdint>

namespace vecdb::kernels {

// Scalar: plain loops, works on every CPU. Also the reference for tests.
float l2_scalar(const float* a, const float* b, std::size_t n);
float ip_scalar(const float* a, const float* b, std::size_t n);
float cos_scalar(const float* a, const float* b, std::size_t n);

// AVX2 + FMA: 8 floats per instruction (x86-64 only).
float l2_avx2(const float* a, const float* b, std::size_t n);
float ip_avx2(const float* a, const float* b, std::size_t n);
float cos_avx2(const float* a, const float* b, std::size_t n);

// AVX-512F: 16 floats per instruction (x86-64 only).
float l2_avx512(const float* a, const float* b, std::size_t n);
float ip_avx512(const float* a, const float* b, std::size_t n);
float cos_avx512(const float* a, const float* b, std::size_t n);

// NEON: 4 floats per instruction (64-bit ARM only).
float l2_neon(const float* a, const float* b, std::size_t n);
float ip_neon(const float* a, const float* b, std::size_t n);
float cos_neon(const float* a, const float* b, std::size_t n);


// L1: the sum of |a[i] - b[i]|. Hamming: the number of bits that differ between two rows,
// whatever they hold (packed bits: see distance.h).
#define VECDB_L1_HAMMING_KERNELS(isa)                                 \
    float l1_##isa(const float* a, const float* b, std::size_t n);    \
    float hamming_##isa(const float* a, const float* b, std::size_t n);
VECDB_L1_HAMMING_KERNELS(scalar)
VECDB_L1_HAMMING_KERNELS(avx2)
VECDB_L1_HAMMING_KERNELS(avx512)
VECDB_L1_HAMMING_KERNELS(neon)
#undef VECDB_L1_HAMMING_KERNELS

// Newer instructions (see Isa): the kernels they replace, with the same results, except the
// float16 pairs (both sides float16; see CodeKernels).
std::int32_t sq8_dot_i8_avx512vnni(const std::int8_t* w, const std::uint8_t* c, std::size_t n);
float hamming_avx512popcnt(const float* a, const float* b, std::size_t n);
float f16_pair_l2_avx512fp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n);
float f16_pair_dot_avx512fp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n);
std::int32_t sq8_dot_i8_neondot(const std::int8_t* w, const std::uint8_t* c, std::size_t n);
float f16_pair_l2_neonfp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n);
float f16_pair_dot_neonfp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n);

// Code distances (codec.h), each with the same four versions:
//   sq8_l2:   sum over j of (t[j] - c[j] * s[j])^2   (SQ8, L2)
//   sq8_dot:  sum over j of w[j] * c[j]              (SQ8, inner product and cosine)
//   bits_sum: sum of w[j] over the set bits of c     (binary: bit j is c[j / 8] >> (j % 8))
float sq8_l2_scalar(const float* t, const float* s, const std::uint8_t* c, std::size_t n);
float sq8_dot_scalar(const float* w, const std::uint8_t* c, std::size_t n);
float bits_sum_scalar(const float* w, const std::uint8_t* c, std::size_t n);
float sq8_l2_avx2(const float* t, const float* s, const std::uint8_t* c, std::size_t n);
float sq8_dot_avx2(const float* w, const std::uint8_t* c, std::size_t n);
float bits_sum_avx2(const float* w, const std::uint8_t* c, std::size_t n);
float sq8_l2_avx512(const float* t, const float* s, const std::uint8_t* c, std::size_t n);
float sq8_dot_avx512(const float* w, const std::uint8_t* c, std::size_t n);
float bits_sum_avx512(const float* w, const std::uint8_t* c, std::size_t n);
float sq8_l2_neon(const float* t, const float* s, const std::uint8_t* c, std::size_t n);
float sq8_dot_neon(const float* w, const std::uint8_t* c, std::size_t n);
float bits_sum_neon(const float* w, const std::uint8_t* c, std::size_t n);

// Half-precision codes (HalfCodec), against a float32 query q, each with the same four versions:
//   f16_l2, f16_dot:   sum over j of (q[j] - h[j])^2 and of q[j] * h[j], h[j] the float16 c[j]
//   bf16_l2, bf16_dot: the same with bfloat16 codes
#define VECDB_HALF_KERNELS(isa)                                                  \
    float f16_l2_##isa(const float* q, const std::uint16_t* c, std::size_t n);   \
    float f16_dot_##isa(const float* q, const std::uint16_t* c, std::size_t n);  \
    float bf16_l2_##isa(const float* q, const std::uint16_t* c, std::size_t n);  \
    float bf16_dot_##isa(const float* q, const std::uint16_t* c, std::size_t n);  \
    void f16_decode_##isa(const std::uint16_t* c, float* out, std::size_t n);     \
    void bf16_decode_##isa(const std::uint16_t* c, float* out, std::size_t n);    \
    std::int32_t sq8_dot_i8_##isa(const std::int8_t* w, const std::uint8_t* c, std::size_t n);
VECDB_HALF_KERNELS(scalar)
VECDB_HALF_KERNELS(avx2)
VECDB_HALF_KERNELS(avx512)
VECDB_HALF_KERNELS(neon)
#undef VECDB_HALF_KERNELS

// Codes of 4 and 2 bits (see CodeKernels): exact integers, the same on every instruction set.
#define VECDB_SMALL_CODE_KERNELS(isa)                                                                                          \
    std::int32_t bits4_dot_i8_##isa(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n);            \
    std::int32_t bits2_dot_i8_##isa(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n);            \
    void pq4_block_##isa(const std::uint8_t* lut, const std::uint8_t* block, std::size_t n, std::uint32_t* sums);
VECDB_SMALL_CODE_KERNELS(scalar)
VECDB_SMALL_CODE_KERNELS(avx2)
VECDB_SMALL_CODE_KERNELS(avx512)
VECDB_SMALL_CODE_KERNELS(neon)
#undef VECDB_SMALL_CODE_KERNELS

// Hardware IEEE CRC-32 (0xEDB88320) via PCLMULQDQ + SSE4.1 (x86-64 only, n >= 64).
std::uint32_t crc32_pclmul(std::uint32_t crc, const void* data, std::size_t n) noexcept;
}  // namespace vecdb::kernels