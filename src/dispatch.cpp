/**
 * @file dispatch.cpp
 * @brief Implements distance.h: detects CPU features once and hands out the
 *        fastest kernel this machine supports.
 *
 * Two checks decide whether a version can be used:
 *  1. Compile time: CMake defines HNSW_LITE_HAVE_<LEVEL> only when that kernel file is
 *     part of the build (x86 files on x86, NEON on ARM; the newer levels only when the
 *     compiler knows their instructions).
 *  2. Run time: on x86, the cpuid instruction says what the CPU supports, and xgetbv says
 *     whether the operating system saves the wide registers. Both are needed: a CPU may
 *     support AVX-512 while the OS has it disabled. On ARM, the operating system is asked.
 *
 * The result is cached in function-local statics, which C++ initializes exactly
 * once, even when several threads call at the same time.
 */
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "common.h"
#include "distance.h"
#include "kernels.h"
#include "serialize.h"

#if defined(HNSW_LITE_HAVE_AVX2) || defined(HNSW_LITE_HAVE_AVX512) || defined(HNSW_LITE_HAVE_PCLMUL)
#define HNSW_LITE_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(HNSW_LITE_HAVE_NEON_DOT) || defined(HNSW_LITE_HAVE_NEON_FP16)
#define HNSW_LITE_ARM_LEVELS 1
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

namespace vecdb {
namespace {

#ifdef HNSW_LITE_X86
/// The four registers returned by the cpuid instruction.
struct CpuidRegs { unsigned a, b, c, d; };

/// Runs cpuid for a leaf (topic) and subleaf. Works on MSVC, GCC and Clang.
CpuidRegs cpuid(unsigned leaf, unsigned subleaf) {
    CpuidRegs r{};
#if defined(_MSC_VER) && !defined(__clang__)
    int v[4];
    __cpuidex(v, static_cast<int>(leaf), static_cast<int>(subleaf));
    r = {unsigned(v[0]), unsigned(v[1]), unsigned(v[2]), unsigned(v[3])};
#else
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
#endif
    return r;
}

/// Reads XCR0: which register groups the operating system saves and restores.
unsigned long long read_xcr0() {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
}

/// What this x86 CPU and operating system can run.
struct X86Features {
    bool avx2_fma = false;
    bool avx512f = false;
    bool avx512vnni = false;
    bool avx512fp16 = false;
    bool pclmul_sse41 = false;
};

/// Asks the CPU and OS which instruction sets are usable.
X86Features detect_x86() {
    X86Features f;
    const unsigned max_leaf = cpuid(0, 0).a;
    const CpuidRegs l1 = cpuid(1, 0);
    // PCLMULQDQ (bit 1) + SSE4.1 (bit 19) need no OS XCR0 state beyond SSE.
    f.pclmul_sse41 = (l1.c & (1u << 1)) && (l1.c & (1u << 19));  // GCOVR_EXCL_BR_LINE: CPU-dependent
    const bool fma = l1.c & (1u << 12);
    const bool osxsave = l1.c & (1u << 27);  // OS lets us call xgetbv
    const bool avx = l1.c & (1u << 28);
    if (!osxsave || !avx || max_leaf < 7) return f;  // GCOVR_EXCL_BR_LINE: CPU-dependent (emulated CPU runs)

    const unsigned long long xcr0 = read_xcr0();
    const bool os_saves_ymm = (xcr0 & 0x06) == 0x06;  // 128- and 256-bit registers
    const bool os_saves_zmm = (xcr0 & 0xE6) == 0xE6;  // plus all 512-bit state
    const CpuidRegs l7 = cpuid(7, 0);
    const bool f16c = l1.c & (1u << 29);  // float16 conversion: the half-precision kernels need it
    f.avx2_fma = os_saves_ymm && fma && f16c && (l7.b & (1u << 5));  // GCOVR_EXCL_BR_LINE: CPU-dependent
    // AVX-512F and BW together (bits 16 and 30), plus AVX2/FMA/F16C for exact-width
    // sub-512-bit tails. Every AVX-512 CPU since Skylake-X has all of them.
    f.avx512f = f.avx2_fma && os_saves_zmm && (l7.b & (1u << 16)) && (l7.b & (1u << 30));  // GCOVR_EXCL_BR_LINE: CPU-dependent
    f.avx512vnni = f.avx512f && (l7.c & (1u << 11));  // GCOVR_EXCL_BR_LINE: CPU-dependent
    // The FP16 file is compiled for DQ, VL and VPOPCNTDQ as well: every CPU with FP16 has them.
    f.avx512fp16 = f.avx512vnni && (l7.d & (1u << 23)) && (l7.c & (1u << 14)) && (l7.b & (1u << 17)) && (l7.b & (1u << 31));  // GCOVR_EXCL_BR_LINE: CPU-dependent
    return f;
}

/// Cached result of detect_x86(); runs the detection only once.
const X86Features& x86_features() {
    static const X86Features f = detect_x86();  // GCOVR_EXCL_BR_LINE: one-time initialization guard
    return f;
}
#endif

#ifdef HNSW_LITE_ARM_LEVELS
/// What this ARM CPU can run beyond NEON.
struct ArmFeatures {
    bool dot = false;   ///< DotProd: udot, sdot
    bool fp16 = false;  ///< FP16 and FHM: float16 arithmetic, and fmlal (float16 products into float32 sums)
};

ArmFeatures detect_arm() {
    ArmFeatures f;
#if defined(__APPLE__)
    const auto has = [](const char* name) {
        int value = 0;
        std::size_t size = sizeof value;
        return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value != 0;
    };
    f.dot = has("hw.optional.arm.FEAT_DotProd");
    f.fp16 = f.dot && has("hw.optional.arm.FEAT_FP16") && has("hw.optional.arm.FEAT_FHM");
#elif defined(__linux__)
    // The kernel's HWCAP bits (asm/hwcap.h), written out: old headers lack some of the names.
    const unsigned long caps = getauxval(AT_HWCAP);
    f.dot = caps & (1ul << 20);                                              // HWCAP_ASIMDDP
    f.fp16 = f.dot && (caps & (1ul << 10)) && (caps & (1ul << 23));          // HWCAP_ASIMDHP, HWCAP_ASIMDFHM
#endif
    return f;
}

const ArmFeatures& arm_features() {
    static const ArmFeatures f = detect_arm();
    return f;
}
#endif

/// The kernels of one version, in the order of Metric.
struct KernelSet { DistanceFn l2, ip, cos, l1, hamming; };

/// Returns the kernels of `isa`. Caller must check isa_supported() first.
KernelSet kernels_for(Isa isa) {
    switch (isa) {
#ifdef HNSW_LITE_HAVE_AVX2
        case Isa::Avx2: return {kernels::l2_avx2, kernels::ip_avx2, kernels::cos_avx2, kernels::l1_avx2, kernels::hamming_avx2};
#endif
#ifdef HNSW_LITE_HAVE_AVX512
        case Isa::Avx512:
        case Isa::Avx512Vnni: return {kernels::l2_avx512, kernels::ip_avx512, kernels::cos_avx512, kernels::l1_avx512, kernels::hamming_avx512};
#endif
#ifdef HNSW_LITE_HAVE_AVX512FP16
        case Isa::Avx512Fp16: return {kernels::l2_avx512, kernels::ip_avx512, kernels::cos_avx512, kernels::l1_avx512, kernels::hamming_avx512popcnt};
#endif
#ifdef HNSW_LITE_HAVE_NEON
        case Isa::Neon:
        case Isa::NeonDot:
        case Isa::NeonFp16: return {kernels::l2_neon, kernels::ip_neon, kernels::cos_neon, kernels::l1_neon, kernels::hamming_neon};
#endif
        default: return {kernels::l2_scalar, kernels::ip_scalar, kernels::cos_scalar, kernels::l1_scalar, kernels::hamming_scalar};
    }
}

}  // namespace

bool isa_supported(Isa isa) {
    switch (isa) {
        case Isa::Scalar: return true;
#ifdef HNSW_LITE_HAVE_AVX2
        case Isa::Avx2: return x86_features().avx2_fma;
#endif
#ifdef HNSW_LITE_HAVE_AVX512
        case Isa::Avx512: return x86_features().avx512f;
#endif
#ifdef HNSW_LITE_HAVE_NEON
        case Isa::Neon: return true;  // always present on 64-bit ARM
#endif
#ifdef HNSW_LITE_HAVE_AVX512VNNI
        case Isa::Avx512Vnni: return x86_features().avx512vnni;
#endif
#ifdef HNSW_LITE_HAVE_AVX512FP16
        case Isa::Avx512Fp16: return x86_features().avx512fp16;
#endif
#ifdef HNSW_LITE_HAVE_NEON_DOT
        case Isa::NeonDot: return arm_features().dot;
#endif
#ifdef HNSW_LITE_HAVE_NEON_FP16
        case Isa::NeonFp16: return arm_features().fp16;
#endif
        default: return false;
    }
}

Isa active_isa() {
    // Fastest first. Detected once, then reused.
    static const Isa best = [] {
        for (Isa isa : {Isa::Avx512Fp16, Isa::Avx512Vnni, Isa::Avx512, Isa::Avx2, Isa::NeonFp16, Isa::NeonDot, Isa::Neon})  // GCOVR_EXCL_BR_LINE: CPU-dependent
            if (isa_supported(isa)) return isa;              // GCOVR_EXCL_BR_LINE: CPU-dependent
        return Isa::Scalar;                                  // GCOVR_EXCL_LINE: only on CPUs without SIMD
    }();                                                     // GCOVR_EXCL_BR_LINE: initialization guard
    return best;
}

CodeKernels get_code_kernels(Isa isa) {
    if (!isa_supported(isa)) throw std::invalid_argument(std::string("code kernels: CPU does not support ") + isa_name(isa));
    [[maybe_unused]] CodeKernels k{};  // unused where the compiler has none of the newer levels
    switch (isa) {
        // The newer levels: an earlier level's kernels, some of them replaced.
#if defined(HNSW_LITE_HAVE_AVX512VNNI)
        case Isa::Avx512Vnni:
            k = get_code_kernels(Isa::Avx512);
            k.sq8_dot_i8 = kernels::sq8_dot_i8_avx512vnni;
            return k;
#endif
#if defined(HNSW_LITE_HAVE_AVX512FP16)
        case Isa::Avx512Fp16:
            k = get_code_kernels(Isa::Avx512Vnni);
            k.f16_pair_l2 = kernels::f16_pair_l2_avx512fp16;
            k.f16_pair_dot = kernels::f16_pair_dot_avx512fp16;
            return k;
#endif
#if defined(HNSW_LITE_HAVE_NEON_DOT)
        case Isa::NeonDot:
            k = get_code_kernels(Isa::Neon);
            k.sq8_dot_i8 = kernels::sq8_dot_i8_neondot;
            return k;
#endif
#if defined(HNSW_LITE_HAVE_NEON_FP16)
        case Isa::NeonFp16:
            k = get_code_kernels(Isa::NeonDot);
            k.f16_pair_l2 = kernels::f16_pair_l2_neonfp16;
            k.f16_pair_dot = kernels::f16_pair_dot_neonfp16;
            return k;
#endif
#if defined(HNSW_LITE_HAVE_AVX2)
        case Isa::Avx2: return {kernels::sq8_l2_avx2, kernels::sq8_dot_avx2, kernels::bits_sum_avx2, kernels::f16_l2_avx2,
                                 kernels::f16_dot_avx2, kernels::bf16_l2_avx2, kernels::bf16_dot_avx2,
                                 kernels::f16_decode_avx2, kernels::bf16_decode_avx2,
                                 kernels::sq8_dot_i8_avx2,
                                 kernels::bits4_dot_i8_avx2, kernels::bits2_dot_i8_avx2, kernels::pq4_block_avx2};
#endif
#if defined(HNSW_LITE_HAVE_AVX512)
        case Isa::Avx512: return {kernels::sq8_l2_avx512, kernels::sq8_dot_avx512, kernels::bits_sum_avx512, kernels::f16_l2_avx512,
                                 kernels::f16_dot_avx512, kernels::bf16_l2_avx512, kernels::bf16_dot_avx512,
                                 kernels::f16_decode_avx512, kernels::bf16_decode_avx512,
                                 kernels::sq8_dot_i8_avx512,
                                 kernels::bits4_dot_i8_avx512, kernels::bits2_dot_i8_avx512, kernels::pq4_block_avx512};
#endif
#if defined(HNSW_LITE_HAVE_NEON)
        case Isa::Neon: return {kernels::sq8_l2_neon, kernels::sq8_dot_neon, kernels::bits_sum_neon, kernels::f16_l2_neon,
                                 kernels::f16_dot_neon, kernels::bf16_l2_neon, kernels::bf16_dot_neon,
                                 kernels::f16_decode_neon, kernels::bf16_decode_neon,
                                 kernels::sq8_dot_i8_neon,
                                 kernels::bits4_dot_i8_neon, kernels::bits2_dot_i8_neon, kernels::pq4_block_neon};
#endif
        default: return {kernels::sq8_l2_scalar, kernels::sq8_dot_scalar, kernels::bits_sum_scalar, kernels::f16_l2_scalar,
                         kernels::f16_dot_scalar, kernels::bf16_l2_scalar, kernels::bf16_dot_scalar,
                         kernels::f16_decode_scalar, kernels::bf16_decode_scalar,
                         kernels::sq8_dot_i8_scalar,
                                 kernels::bits4_dot_i8_scalar, kernels::bits2_dot_i8_scalar, kernels::pq4_block_scalar};
    }
}

CodeKernels get_code_kernels() {
    static const CodeKernels best = get_code_kernels(active_isa());  // GCOVR_EXCL_BR_LINE: one-time initialization guard
    return best;
}

DistanceFn get_distance(Metric metric, Isa isa) {
    if (!isa_supported(isa)) return nullptr;
    const KernelSet k = kernels_for(isa);
    switch (metric) {
        case Metric::InnerProduct: return k.ip;
        case Metric::Cosine: return k.cos;
        case Metric::L1: return k.l1;
        case Metric::Hamming: return k.hamming;
        default: return k.l2;
    }
}

DistanceFn get_distance(Metric metric) { return get_distance(metric, active_isa()); }

const char* isa_name(Isa isa) {
    switch (isa) {
        case Isa::Avx2: return "avx2";
        case Isa::Avx512: return "avx512";
        case Isa::Neon: return "neon";
        case Isa::Avx512Vnni: return "avx512_vnni";
        case Isa::Avx512Fp16: return "avx512_fp16";
        case Isa::NeonDot: return "neon_dotprod";
        case Isa::NeonFp16: return "neon_fp16";
        default: return "scalar";
    }
}

const char* metric_name(Metric metric) {
    switch (metric) {
        case Metric::InnerProduct: return "inner_product";
        case Metric::Cosine: return "cosine";
        case Metric::L1: return "l1";
        case Metric::Hamming: return "hamming";
        default: return "l2";
    }
}

namespace {
/// The exponent of 1 to 2: what every packed float has besides its 24 bits (the sign and
/// the 23 mantissa bits).
constexpr std::uint32_t kPackedExponent = 0x3F800000u;
constexpr std::uint32_t kExponentBits = 0x7F800000u;
/// Where dimension j of a float goes: 0 to 22 in the mantissa, 23 in the sign bit.
constexpr std::uint32_t packed_bit(std::size_t j) { return j == 23 ? 0x80000000u : std::uint32_t(1) << j; }
}  // namespace

void pack_bits(std::span<const float> v, float* out) {
    for (const float x : v)
        if (x != 0.0f && x != 1.0f) throw std::invalid_argument("Hamming vectors must hold only 0 and 1");
    for (std::size_t i = 0; i < v.size(); i += kBitsPerFloat) {
        std::uint32_t word = kPackedExponent;
        for (std::size_t j = 0; j < kBitsPerFloat && i + j < v.size(); ++j)
            if (v[i + j] != 0.0f) word |= packed_bit(j);
        out[i / kBitsPerFloat] = std::bit_cast<float>(word);
    }
}

void unpack_bits(const float* packed, std::span<float> out) {
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = (std::bit_cast<std::uint32_t>(packed[i / kBitsPerFloat]) & packed_bit(i % kBitsPerFloat)) ? 1.0f : 0.0f;
}

bool valid_packed_bits(const float* packed, std::size_t dim) {
    const std::size_t words = packed_bits_dim(dim);
    for (std::size_t i = 0; i < words; ++i)
        if ((std::bit_cast<std::uint32_t>(packed[i]) & kExponentBits) != kPackedExponent) return false;
    for (std::size_t j = dim; j < words * kBitsPerFloat; ++j)  // beyond the last dimension: always 0
        if (std::bit_cast<std::uint32_t>(packed[words - 1]) & packed_bit(j % kBitsPerFloat)) return false;
    return true;
}

std::vector<float> bits_from_bytes(std::span<const std::uint8_t> bytes, std::size_t dim, bool low_bit_first) {
    if (bytes.size() != dim / 8 + (dim % 8 != 0)) throw std::invalid_argument("bits_from_bytes: expected (dim + 7) / 8 bytes");
    std::vector<float> v(dim);
    for (std::size_t i = 0; i < dim; ++i) v[i] = float((bytes[i / 8] >> (low_bit_first ? i % 8 : 7 - i % 8)) & 1u);
    return v;
}

void normalize(std::span<float> v) {
    double sum = 0.0;  // double avoids rounding error on long vectors
    for (float x : v) sum += static_cast<double>(x) * x;
    if (sum == 0.0) return;
    // Scale in double: for tiny vectors 1/length exceeds the float range.
    const double inv_len = 1.0 / std::sqrt(sum);
    for (float& x : v) x = static_cast<float>(x * inv_len);
}

namespace persist {
std::uint32_t crc32_hw(std::uint32_t crc, const void* data, std::size_t n) noexcept {
    using Fn = std::uint32_t (*)(std::uint32_t, const void*, std::size_t) noexcept;
    static const Fn fn = []() noexcept -> Fn {
#ifdef HNSW_LITE_HAVE_PCLMUL
        if (x86_features().pclmul_sse41) return kernels::crc32_pclmul;  // GCOVR_EXCL_BR_LINE: CPU-dependent
#endif
        return crc32_scalar;  // GCOVR_EXCL_LINE: fallback on CPUs without PCLMULQDQ
    }();  // GCOVR_EXCL_BR_LINE: one-time initialization guard
    return fn(crc, data, n);
}
}  // namespace persist

}  // namespace vecdb