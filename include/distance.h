/**
 * @file distance.h
 * @brief Public API of Layer 2: fast distance functions between two vectors.
 *
 * Every distance follows one rule: a SMALLER value means the vectors are CLOSER.
 *  - L2:           sum of squared differences (no square root; ranking is the same).
 *  - InnerProduct: -(a . b), so a larger dot product gives a smaller distance.
 *  - Cosine:       1 - (a . b). Vectors MUST be normalized first (see normalize()).
 *  - L1:           sum of absolute differences (Manhattan distance).
 *  - Hamming:      the number of bits that differ. Vectors MUST be packed first
 *                  (see pack_bits()): the kernels compare rows of bits, not floats.
 *
 * Each distance exists in several versions (Isa): Scalar, AVX2, AVX-512, NEON, and
 * levels with newer instructions that replace some of the kernels of those.
 * get_distance(metric) picks the fastest version this CPU supports, once.
 *
 * Input rules for every DistanceFn:
 *  - n must be a multiple of 16 (use VectorStore::stride(), not dim()).
 *  - Values after the real dimension must be zero (VectorStore guarantees this).
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vecdb {

/// Which distance to compute. The values are saved in index files: only append.
///
/// Hamming compares binary vectors, given as dim() values that are each 0 or 1 (anything
/// else is refused). They are stored packed, 24 dimensions per 4 bytes (see pack_bits()).
enum class Metric { L2, InnerProduct, Cosine, L1, Hamming };

/// The metric with the highest value: loaders refuse anything above it.
inline constexpr Metric kLastMetric = Metric::Hamming;

/// Which instruction set a kernel uses. The last four extend an earlier one: they have its
/// kernels, with those that newer instructions make faster replaced.
///  - Avx512Vnni: Avx512, and SQ8 dot products with vpdpbusd (Cascade Lake, Zen 4 and later).
///  - Avx512Fp16: Avx512Vnni, and Hamming with vpopcntd, float16 pairs in float16
///    arithmetic (Sapphire Rapids and later).
///  - NeonDot: Neon, and SQ8 dot products with udot/sdot (ARMv8.2 DotProd).
///  - NeonFp16: NeonDot, and float16 pairs with fmlal (ARMv8.2 FP16 and FHM).
enum class Isa { Scalar, Avx2, Avx512, Neon, Avx512Vnni, Avx512Fp16, NeonDot, NeonFp16 };

/// Shape of every distance kernel: two vectors of n floats in, one distance out.
using DistanceFn = float (*)(const float* a, const float* b, std::size_t n);

/// Returns the fastest kernel for `metric` on this CPU. Never returns nullptr.
DistanceFn get_distance(Metric metric);

/// Returns the kernel for `metric` in a specific version, or nullptr if this
/// build or this CPU does not support it. Used by tests and benchmarks.
DistanceFn get_distance(Metric metric, Isa isa);

/// True if `isa` was compiled into this build AND this CPU can run it.
bool isa_supported(Isa isa);

/// The version get_distance(metric) uses: the fastest supported one.
Isa active_isa();

/// Human-readable name: "scalar", "avx2", "avx512", "neon", "avx512_vnni",
/// "avx512_fp16", "neon_dotprod" or "neon_fp16".
const char* isa_name(Isa isa);

/// Human-readable name: "l2", "inner_product", "cosine", "l1" or "hamming".
const char* metric_name(Metric metric);

/// Binary vectors (Metric::Hamming) are stored in rows of floats like every other vector,
/// this many dimensions in each float.
///
/// Why 24 and not 32: the bits go into the sign and the 23 mantissa bits of a float whose
/// exponent is fixed, so every stored value is an ordinary finite number (1 to 2 in
/// magnitude). Storage, files, logs and checks then need no special case: a row with bits in all 32
/// positions would hold NaN patterns, which compare unequal to themselves and are refused
/// everywhere. The fixed bits are equal in every row, so they never count as different.
inline constexpr std::size_t kBitsPerFloat = 24;

/// The floats that hold `dim` packed bits.
constexpr std::size_t packed_bits_dim(std::size_t dim) { return dim / kBitsPerFloat + (dim % kBitsPerFloat != 0); }

/// Packs `v`, each value 0 or 1, into packed_bits_dim(v.size()) floats at `out`. Throws
/// std::invalid_argument for any other value, before writing anything.
void pack_bits(std::span<const float> v, float* out);
/// The inverse: out.size() values, each 0 or 1.
void unpack_bits(const float* packed, std::span<float> out);
/// Whether every float in `packed` is one pack_bits() could have written for `dim`
/// dimensions (loaders check this: any other value would distort distances).
bool valid_packed_bits(const float* packed, std::size_t dim);
/// Binary embeddings as they usually arrive, 8 dimensions per byte: `dim` values, each 0
/// or 1, ready for an index with Metric::Hamming. The first dimension is the byte's highest
/// bit, as numpy.packbits and most models write them (`low_bit_first`: the lowest).
/// Throws std::invalid_argument unless `bytes` holds exactly (dim + 7) / 8 bytes.
std::vector<float> bits_from_bytes(std::span<const std::uint8_t> bytes, std::size_t dim, bool low_bit_first = false);

/// Scales `v` to length 1, in place. A zero vector is left unchanged.
/// Call this before storing vectors (and on queries) when using Metric::Cosine.
void normalize(std::span<float> v);

/// The kernels behind codec distances (codec.h): for SQ8 the sum over j of
/// (t[j] - c[j] * s[j])^2 and of w[j] * c[j]; for binary codes the sum of w[j]
/// over the set bits of c (bit j is c[j / 8] >> (j % 8)).
/// The most bytes bits4_dot_i8 and bits2_dot_i8 take at once: 2 * 15 * 127 * 2^18 is under 2^31.
inline constexpr std::size_t kSmallCodeRun = std::size_t(1) << 18;
/// The codes one pq4_block call compares.
inline constexpr std::size_t kPq4Block = 32;

struct CodeKernels {
    float (*sq8_l2)(const float* t, const float* s, const std::uint8_t* c, std::size_t n);
    float (*sq8_dot)(const float* w, const std::uint8_t* c, std::size_t n);
    float (*bits_sum)(const float* w, const std::uint8_t* c, std::size_t n);
    /// Half precision (HalfCodec): squared L2 and dot product between a float32 query
    /// and float16 or bfloat16 codes.
    float (*f16_l2)(const float* q, const std::uint16_t* c, std::size_t n);
    float (*f16_dot)(const float* q, const std::uint16_t* c, std::size_t n);
    float (*bf16_l2)(const float* q, const std::uint16_t* c, std::size_t n);
    float (*bf16_dot)(const float* q, const std::uint16_t* c, std::size_t n);
    /// Half precision: n codes widened to float32 (decoding, for comparing two stored vectors).
    void (*f16_decode)(const std::uint16_t* c, float* out, std::size_t n);
    void (*bf16_decode)(const std::uint16_t* c, float* out, std::size_t n);
    /// SQ8 inner product in integers: sum of c[j] * w[j], the codes times weights in
    /// [-63, 63] (so pairs of products never saturate 16 bits). Exact: the same result
    /// on every instruction set.
    std::int32_t (*sq8_dot_i8)(const std::int8_t* w, const std::uint8_t* c, std::size_t n);
    /// Codes of 4 or 2 bits a value, n bytes of them, times weights in [-127, 127] kept as one
    /// row per position in the byte ("plane"): the sum of w[p * plane + i] * (value p of c[i],
    /// the lowest bits first). Exact; the caller keeps n within what 32 bits can sum
    /// (kSmallCodeRun).
    std::int32_t (*bits4_dot_i8)(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n);
    std::int32_t (*bits2_dot_i8)(const std::int8_t* w, std::size_t plane, const std::uint8_t* c, std::size_t n);
    /// PQ4 fast scan: 32 codes at once. `block` holds byte 0 of the 32 codes, then byte 1, ...
    /// (n bytes a code); each byte is two table positions, the low one first, and `lut` has 16
    /// bytes for each position. Writes the 32 sums of the bytes looked up. Exact.
    void (*pq4_block)(const std::uint8_t* lut, const std::uint8_t* block, std::size_t n, std::uint32_t* sums);
    /// Both sides float16 (a query rounded to float16 as well): squared L2 and dot product.
    /// nullptr unless the CPU computes in float16 (Isa::Avx512Fp16, Isa::NeonFp16), where
    /// they are faster than f16_l2 and f16_dot; there is no other reason to use them. On
    /// x86 the sums are kept in float16, so results are approximate (relative error about
    /// 1e-3): searches use them to choose candidates, and f16_l2 or f16_dot for distances.
    float (*f16_pair_l2)(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) = nullptr;
    float (*f16_pair_dot)(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) = nullptr;
};

/// The fastest code kernels this CPU supports (the same choice as get_distance).
CodeKernels get_code_kernels();

/// The code kernels of one instruction set (for tests and benchmarks).
/// Throws std::invalid_argument if this CPU does not support it.
CodeKernels get_code_kernels(Isa isa);

}  // namespace vecdb