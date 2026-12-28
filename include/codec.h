/**
 * @file codec.h
 * @brief Vector codecs: compact encodings of vectors, with distances computed
 *        directly from the encoded form.
 *
 * A codec is trained once on sample vectors, then encodes each vector into
 * code_size() bytes. Searching compares a full-precision query with codes
 * (asymmetric distance, more accurate than comparing two codes): prepare()
 * builds a small table from the query once, and distance() compares that table
 * with one code. Distances follow the library's conventions, so they are
 * directly comparable with full-precision ones: squared distance for L2,
 * negative dot product for inner product, 1 - dot product for cosine (whose
 * vectors are normalized before encoding), and the sum of absolute differences for L1
 * (every codec but RaBitQ, whose estimator is for angles). Hamming takes no codec: its
 * vectors are bits already.
 *
 * Encoding is deterministic: the same training data gives the same codes on
 * every CPU and compiler (codec.cpp is built without floating-point
 * contraction), because codes are saved in index files.
 */
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "common.h"
#include "distance.h"

namespace vecdb {

/// Which encoding an index uses for its vectors.
enum class CodecKind : std::uint8_t {
    None = 0,  ///< full-precision floats (no codec)
    SQ8 = 1,   ///< 8-bit scalar quantization: one byte per dimension
    Binary = 2,  ///< binary quantization: one bit per dimension
    PQ = 3,      ///< product quantization: one byte per part of the vector
    F16 = 4,     ///< half precision (IEEE float16): two bytes per dimension, values up to 65504
    BF16 = 5,    ///< bfloat16: two bytes per dimension, float32's range with 8 bits of precision
    RaBitQ = 6,  ///< RaBitQ: one bit per dimension (rounded up to whole bytes) and two numbers per vector
    RaBitQ2 = 7,  ///< RaBitQ with 2 bits per dimension
    RaBitQ4 = 8,  ///< RaBitQ with 4 bits per dimension (8 times smaller than floats): close to full precision by itself
    PQ4 = 9,      ///< product quantization with 16 centroids per part, 4 bits each; whole-index scans compare 32 codes at once
};
/// The last codec: files and settings naming a later one are refused.
inline constexpr CodecKind kLastCodec = CodecKind::PQ4;
/// Whether `k` is RaBitQ, with any number of bits.
inline constexpr bool is_rabitq(CodecKind k) { return k == CodecKind::RaBitQ || k == CodecKind::RaBitQ2 || k == CodecKind::RaBitQ4; }

/// What an index that changes its vectors (cosine normalizes them, Matryoshka truncation
/// shortens them) keeps of each vector as given, for get_vector() to return.
enum class OriginalsKind : std::uint8_t {
    Exact = 0,  ///< as given, bit for bit: as much memory as the vectors searched
    F16 = 1,    ///< as float16: half of that; about 3.3 significant digits, values up to 65504 (larger ones are refused)
    None = 2,   ///< nothing: get_vector() returns the stored vector (normalized, or its first truncate_to values)
};

/// How an index stores its vectors in compact form (see the compression and
/// index types plan). Full-precision vectors are kept as well by default
/// (keep_full_vectors), for re-ranking and get_vector().
struct QuantizationParams {
    CodecKind codec = CodecKind::None;  ///< None: full precision only, as before
    /// Train the codec automatically once this many vectors are stored (0: only
    /// when train_codec() is called). Until trained, searches use full precision.
    std::size_t train_after = 1000;
    /// Re-rank the best candidates found with codes at full precision: better
    /// recall for a little more work. Without it, distances come from codes.
    bool rerank = true;
    /// Exact searches with re-ranking compare k * rerank_factor candidates by
    /// code before re-ranking them (at least 1).
    std::size_t rerank_factor = 4;
    /// Matryoshka truncation: index and search only the first truncate_to
    /// dimensions of each vector (re-normalized for cosine), for embeddings
    /// trained to work shortened. Vectors and queries are still given in full,
    /// and get_vector() returns them in full. 0, or the full dimension: off.
    std::size_t truncate_to = 0;
    /// Keep each vector exactly as given (cosine indexes, which normalize, and
    /// truncating indexes otherwise store a changed copy), so get_vector() returns
    /// it exactly. false saves that memory: get_vector(), get() and scan() then
    /// return the stored vector (normalized for cosine; the first truncate_to
    /// values when truncating). With a codec it also drops the full-precision
    /// vectors once the codec is trained, keeping only codes: re-ranking is then
    /// off, vectors read back decoded, and that first training is final.
    bool keep_full_vectors = true;
    /// What to keep of each vector as given, where the index stores a changed copy (cosine,
    /// truncation; elsewhere the stored vector is the vector given, and this has no effect).
    /// None or F16 cut a cosine index's vector memory by half or by a quarter, searches and
    /// re-ranking unchanged: they never read these copies. Nothing is kept either way when
    /// keep_full_vectors is off.
    OriginalsKind originals = OriginalsKind::Exact;
    /// Product quantization: the number of parts each vector is split into (one
    /// byte of code each; half a byte with PQ4). 0: one part per 8 dimensions (PQ4: per 2,
    /// 16 times smaller than floats). At most the (indexed)
    /// dimension; dimensions that do not divide evenly go to the first parts.
    std::size_t pq_subspaces = 0;
};

/// Whether an index keeps each vector as given besides the stored one: when it
/// changes them (cosine normalizes, truncation shortens), keep_full_vectors, and
/// QuantizationParams::originals is not None.
inline std::size_t indexed_dim(const QuantizationParams& q, std::size_t dim);
inline bool keeps_originals(const QuantizationParams& q, Metric metric, std::size_t dim) {
    return q.keep_full_vectors && q.originals != OriginalsKind::None && (metric == Metric::Cosine || indexed_dim(q, dim) < dim);
}

/// Whether QuantizationParams::originals, set to something else than Exact, leaves the stored
/// vectors as the only exact copy (compaction and rebuilds then copy those).
inline bool keeps_as_stored(const QuantizationParams& q, Metric metric, std::size_t dim) {
    return q.keep_full_vectors && q.originals != OriginalsKind::Exact && metric != Metric::Hamming &&
           (metric == Metric::Cosine || indexed_dim(q, dim) < dim);
}

/// The number of dimensions an index stores and searches: `dim`, or the
/// truncation if one is set. Throws std::invalid_argument if the truncation
/// exceeds `dim`.
inline std::size_t indexed_dim(const QuantizationParams& q, std::size_t dim) {
    if (q.truncate_to > dim) throw std::invalid_argument("QuantizationParams::truncate_to exceeds the dimension");
    return q.truncate_to == 0 ? dim : q.truncate_to;
}

/// The floats an index stores for each vector: indexed_dim(), or for Metric::Hamming the
/// packed bits (packed_bits_dim()). Throws std::invalid_argument for settings Hamming does
/// not support: its vectors are one bit per dimension already, so there is no codec, and no
/// truncation.
inline std::size_t stored_dim(const QuantizationParams& q, Metric metric, std::size_t dim) {
    if (metric != Metric::Hamming) return indexed_dim(q, dim);
    if (q.codec != CodecKind::None) throw std::invalid_argument("Metric::Hamming stores one bit per dimension: it takes no codec");
    if (indexed_dim(q, dim) != dim) throw std::invalid_argument("Metric::Hamming does not support truncate_to");
    return packed_bits_dim(checked_dim(dim));
}

/// An inverted file (IVF) for FlatIndex: k-means divides the vectors into
/// `lists`, and a search scans only the `probes` lists nearest to the query
/// (more if they hold fewer than k matching vectors), instead of everything.
/// With a codec this is, for example, IVF-PQ. Range searches stay exact.
struct IvfParams {
    std::size_t lists = 0;          ///< 0: no inverted file (every search scans everything)
    std::size_t probes = 8;         ///< lists searched per query (SearchOptions::probes overrides)
    /// Train the lists automatically once this many vectors (and at least
    /// `lists`) are stored; 0: only when train_lists() is called.
    std::size_t train_after = 10000;
};

/// Throws std::invalid_argument for IVF settings that cannot work.
inline void validate(const IvfParams& p) {
    if (p.lists > 0 && p.probes < 1) throw std::invalid_argument("IvfParams::probes must be at least 1");
    if (p.lists > (std::size_t(1) << 31)) throw std::invalid_argument("IvfParams::lists is too large");
}

/// a * b, or SIZE_MAX if that would overflow (k * rerank_factor must never wrap).
inline std::size_t saturating_mul(std::size_t a, std::size_t b) {
    return (b != 0 && a > SIZE_MAX / b) ? SIZE_MAX : a * b;
}

/// Throws std::invalid_argument for settings that cannot work.
inline void validate(const QuantizationParams& q) {
    if (static_cast<int>(q.codec) > static_cast<int>(kLastCodec)) throw std::invalid_argument("QuantizationParams: unknown codec");
    if (static_cast<int>(q.originals) > static_cast<int>(OriginalsKind::None)) throw std::invalid_argument("QuantizationParams: unknown originals kind");
    if (q.rerank_factor < 1) throw std::invalid_argument("QuantizationParams::rerank_factor must be at least 1");
}

/// A trained encoding of vectors into compact codes. See the file comment.
class VectorCodec {
public:
    VectorCodec(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
        if (dim == 0) throw std::invalid_argument("codec: dimension must be at least 1");
    }
    virtual ~VectorCodec() = default;

    virtual CodecKind kind() const = 0;
    /// A copy, including the trained state.
    virtual std::unique_ptr<VectorCodec> clone() const = 0;

    /// The trained state as numbers, for saving (empty when untrained).
    virtual std::vector<float> state() const = 0;
    /// Restores a saved state. Throws std::invalid_argument if it is not valid.
    virtual void restore(std::span<const float> state) = 0;
    std::size_t dim() const { return dim_; }
    Metric metric() const { return metric_; }

    /// Bytes per encoded vector.
    virtual std::size_t code_size() const = 0;

    virtual bool trained() const = 0;

    /// Learns the encoding from `sample` (n * dim values, n >= 1, all finite).
    /// Training again replaces the previous encoding. Throws std::invalid_argument.
    virtual void train(std::span<const float> sample) = 0;

    /// Encodes one vector (dim values) into code_size() bytes at `code`.
    /// Throws std::logic_error before training, std::invalid_argument for a wrong size.
    virtual void encode(std::span<const float> v, std::uint8_t* code) const = 0;

    /// The approximate vector a code stands for (dim values).
    virtual void decode(const std::uint8_t* code, std::span<float> out) const = 0;

    /// Prepares `query` (dim values) for distance(): done once per query.
    virtual void prepare(std::span<const float> query, std::vector<float>& table) const = 0;

    /// The distance between a prepared query and one code (see the file comment).
    virtual float distance(const std::vector<float>& table, const std::uint8_t* code) const = 0;

    /// Throws std::invalid_argument if `v` (dim values, already validated as finite and,
    /// for cosine, normalized) cannot be encoded faithfully. Called before an insert or an
    /// update changes anything, since encoding itself happens in steps that must not
    /// throw. Only float16 refuses anything: values beyond its range (+-65504).
    virtual void check(std::span<const float> v) const { (void)v; }

    /// Whether distance_direct() is available: a distance between any float32 vector and
    /// a code with no prepare() step and no decoding (half precision: the prepared query
    /// is the vector itself). The index uses it to compare stored vectors quickly.
    virtual bool direct() const { return false; }
    /// The distance between `query` (dim values, prepared as the index prepares vectors)
    /// and a code, the same as distance() with a prepared query. Only when direct().
    virtual float distance_direct(const float* query, const std::uint8_t* code) const {
        (void)query;
        (void)code;
        return 0.0f;
    }

    /// Read-only access to the active SIMD code kernels for devirtualized hot loops.
    const CodeKernels& kernels() const noexcept { return kernels_; }

protected:
    /// The fastest code kernels for this CPU, chosen once (see distance.h).
    CodeKernels kernels_ = get_code_kernels();

    void check_trained() const {
        if (!trained()) throw std::logic_error("codec: not trained yet");
    }
    void check_size(std::span<const float> v) const {
        if (v.size() != dim_) throw std::invalid_argument("codec: vector has wrong dimension");
    }

private:
    std::size_t dim_;
    Metric metric_;
};

/**
 * @brief 8-bit scalar quantization (SQ8): each dimension is mapped onto 256
 *        evenly spaced levels between its smallest and largest trained value.
 *
 * One byte per dimension: 4 times smaller than floats. A value outside the
 * trained range is clamped to it. A dimension whose trained values are all
 * equal is stored exactly. The rounding error of a value within the range is
 * at most half a level: (max - min) / 510.
 */
class SQ8Codec final : public VectorCodec {
public:
    SQ8Codec(std::size_t dim, Metric metric) : VectorCodec(dim, metric) {}

    CodecKind kind() const override { return CodecKind::SQ8; }
    std::unique_ptr<VectorCodec> clone() const override { return std::make_unique<SQ8Codec>(*this); }
    /// The minimum of each dimension, then the step of each.
    std::vector<float> state() const override {
        std::vector<float> s(min_);
        s.insert(s.end(), step_.begin(), step_.end());
        return s;
    }
    void restore(std::span<const float> state) override {
        if (state.size() != 2 * dim()) throw std::invalid_argument("SQ8: saved state has wrong size");
        set_range(state.first(dim()), state.subspan(dim()));
    }
    std::size_t code_size() const override { return dim(); }
    bool trained() const override { return !min_.empty(); }
    void train(std::span<const float> sample) override;
    void encode(std::span<const float> v, std::uint8_t* code) const override;
    void decode(const std::uint8_t* code, std::span<float> out) const override;
    void prepare(std::span<const float> query, std::vector<float>& table) const override;
    float distance(const std::vector<float>& table, const std::uint8_t* code) const override;

    /// The trained range: value = minimum + code * step, per dimension.
    std::span<const float> minimum() const { return min_; }
    std::span<const float> step() const { return step_; }

    /// Sets a trained range directly (for example when loading a saved index).
    /// Throws std::invalid_argument for wrong sizes, negative steps or non-finite values.
    void set_range(std::span<const float> minimum, std::span<const float> step);

private:
    std::vector<float> min_, step_;
};

/**
 * @brief Binary quantization: one bit per dimension, 32 times smaller than floats.
 *
 * Training learns, for each dimension, a threshold (the mean of the sample)
 * and a spread (the mean absolute distance from it). A bit records whether a
 * value lies above its threshold, and decodes to threshold + spread or
 * threshold - spread. Distances compare the full-precision query with that
 * reconstruction (asymmetric, more accurate than comparing bits). Coarse:
 * meant to be combined with re-ranking at full precision.
 *
 * Decoding then encoding reproduces a code exactly, even for a dimension that
 * was constant in training (spread 0): a set bit then decodes to the smallest
 * value above the threshold.
 */
class BinaryCodec final : public VectorCodec {
public:
    BinaryCodec(std::size_t dim, Metric metric) : VectorCodec(dim, metric) {}

    CodecKind kind() const override { return CodecKind::Binary; }
    std::unique_ptr<VectorCodec> clone() const override { return std::make_unique<BinaryCodec>(*this); }
    /// The threshold of each dimension, then its spread.
    std::vector<float> state() const override {
        std::vector<float> s(threshold_);
        s.insert(s.end(), spread_.begin(), spread_.end());
        return s;
    }
    void restore(std::span<const float> state) override;
    std::size_t code_size() const override { return (dim() + 7) / 8; }
    bool trained() const override { return !threshold_.empty(); }
    void train(std::span<const float> sample) override;
    void encode(std::span<const float> v, std::uint8_t* code) const override;
    void decode(const std::uint8_t* code, std::span<float> out) const override;
    void prepare(std::span<const float> query, std::vector<float>& table) const override;
    float distance(const std::vector<float>& table, const std::uint8_t* code) const override;

private:
    float high(std::size_t j) const;  // what a set bit decodes to
    std::vector<float> threshold_, spread_;
};

/**
 * @brief RaBitQ (Gao and Long, SIGMOD 2024): each vector's residual from a centroid,
 * rotated at random, stored as its signs (one bit per dimension) plus two numbers,
 * the residual's length and <x, u> (the bits as a unit vector x against the rotated
 * unit residual u). Distances use RaBitQ's estimator <u_o, u_q> ~ <x, u_q> / <x, u_o>,
 * whose error shrinks as 1 / sqrt(dimensions), unlike plain sign bits.
 *
 * The rotation is a randomized Hadamard transform without padding: three rounds of
 * random signs, then a fast Walsh-Hadamard transform on the first P coordinates and
 * another on the last P (P the largest power of two not above the dimension; they
 * overlap). Each step is orthonormal, so the whole is a rotation of the d dimensions
 * themselves, taking O(d log d), stored as its signs (from std::mt19937's raw output),
 * with additions and one scaling: codes are identical on every platform. A code holds
 * one bit per dimension, as the binary codec does, plus two floats.
 *
 * With 2 or 4 bits (Gao et al., SIGMOD 2025), a code is the point of a grid whose
 * direction is closest to u: values +-0.5, +-1.5, ... in each dimension, up to 4 or 16 of
 * them. The estimator is the same, with that point for x; its error falls by about half
 * for each bit. The query is rounded to 8 bits, so the sum over the dimensions is one of
 * integers: the same on every CPU.
 */
class RaBitQCodec final : public VectorCodec {
public:
    /// `kind`: RaBitQ, RaBitQ2 or RaBitQ4 (1, 2 or 4 bits per dimension).
    RaBitQCodec(std::size_t dim, Metric metric, CodecKind kind = CodecKind::RaBitQ);

    CodecKind kind() const override { return kind_; }
    std::size_t bits() const { return bits_; }
    std::unique_ptr<VectorCodec> clone() const override { return std::make_unique<RaBitQCodec>(*this); }
    /// The centroid (dim values), then the rotation's signs (3 * dim values, each +1 or -1).
    std::vector<float> state() const override;
    void restore(std::span<const float> state) override;
    std::size_t code_size() const override { return bit_bytes() + 2 * sizeof(float); }
    bool trained() const override { return !centroid_.empty(); }
    void train(std::span<const float> sample) override;
    void encode(std::span<const float> v, std::uint8_t* code) const override;
    void decode(const std::uint8_t* code, std::span<float> out) const override;
    void prepare(std::span<const float> query, std::vector<float>& table) const override;
    float distance(const std::vector<float>& table, const std::uint8_t* code) const override;
    /// Whether a code's two numbers are possible: a finite length >= 0 and <x, u> finite
    /// and in range (up to rounding): 0 to 1 with one bit, to the longest grid vector with more. The loader refuses files with any other code, which
    /// could make distances NaN.
    bool valid_code(const std::uint8_t* code) const;
    /// Precomputed 1 / sqrt(dim), used in distance() to avoid per-neighbor sqrtf/divss.
    float inv_sqrt_d() const noexcept { return inv_sqrt_d_; }
    /// Bytes of packed values per code, before its two numbers.
    std::size_t bit_bytes() const noexcept { return (dim() * bits_ + 7) / 8; }

private:
    std::size_t value(const std::uint8_t* code, std::size_t j) const {  // with 2 or 4 bits: dimension j's, 0 to 2^bits - 1
        const std::size_t per_byte = 8 / bits_;
        return (std::size_t(code[j / per_byte]) >> (bits_ * (j % per_byte))) & ((std::size_t(1) << bits_) - 1);
    }
    double middle() const { return double((1 << bits_) - 1) / 2; }  // what a value stands for: value - middle()
    float encode_values(const std::vector<float>& u, std::uint8_t* code) const;
    double small_codes_dot(const std::vector<float>& table, const std::uint8_t* code) const;
    CodecKind kind_;
    std::size_t bits_;
    void rotate(std::vector<float>& x) const;    // dim values, in place
    void unrotate(std::vector<float>& x) const;  // its inverse
    std::size_t block_;  // P: the largest power of two not above dim
    float inv_sqrt_d_;   // 1 / sqrt(dim)
    std::vector<float> centroid_, signs_;
};

/**
 * @brief Half precision: each value stored in 16 bits, float16 (CodecKind::F16) or
 * bfloat16 (CodecKind::BF16), rounded to the nearest representable value.
 *
 * Needs no training (trained() is always true). With keep_full_vectors = false the
 * float32 vectors are dropped from the first insert, halving vector memory; distances
 * are then computed between the float32 query and the 16-bit values (SIMD kernels:
 * F16C on AVX2, AVX-512, NEON). float16 keeps about 3.3 significant digits and refuses
 * values beyond +-65504 (check); bfloat16 keeps float32's range with about 2.4 digits.
 * Cosine vectors are normalized before encoding, so both suit every metric.
 */
class HalfCodec final : public VectorCodec {
public:
    HalfCodec(CodecKind kind, std::size_t dim, Metric metric);

    CodecKind kind() const override { return kind_; }
    std::unique_ptr<VectorCodec> clone() const override { return std::make_unique<HalfCodec>(*this); }
    std::vector<float> state() const override { return {}; }
    void restore(std::span<const float> state) override;
    std::size_t code_size() const override { return 2 * dim(); }
    bool trained() const override { return true; }
    void train(std::span<const float> sample) override;
    void encode(std::span<const float> v, std::uint8_t* code) const override;
    void decode(const std::uint8_t* code, std::span<float> out) const override;
    void prepare(std::span<const float> query, std::vector<float>& table) const override;
    float distance(const std::vector<float>& table, const std::uint8_t* code) const override;
    void check(std::span<const float> v) const override;
    bool direct() const override { return true; }
    float distance_direct(const float* query, const std::uint8_t* code) const override;

    /// Whether `code` (code_size() bytes) holds only finite values: false for the bit
    /// patterns of infinity and NaN, which a damaged file could contain.
    bool finite(const std::uint8_t* code) const;

    /// Whether this CPU computes in float16 (Isa::Avx512Fp16, Isa::NeonFp16) and the codec
    /// and metric can use it: then distance_pair() is a faster, slightly less precise
    /// distance_direct(), for choosing candidates.
    bool has_pair() const {
        return kind_ == CodecKind::F16 && metric() != Metric::L1 && (metric() == Metric::L2 ? kernels_.f16_pair_l2 : kernels_.f16_pair_dot) != nullptr;
    }
    /// The query as float16 for distance_pair(). False, and nothing to use, if a value does
    /// not fit float16.
    bool prepare_pair(std::span<const float> query, std::vector<std::uint16_t>& half) const;
    float distance_pair(const std::uint16_t* query, const std::uint8_t* code) const;

private:
    CodecKind kind_;
};

/**
 * @brief Product quantization (PQ): each vector is split into parts, each part
 *        stored as the index of its nearest centroid, one byte.
 *
 * Training runs k-means (kmeans.h) on each part: 256 centroids, or as many as
 * there are training vectors if fewer. A query prepares a table of its
 * distance to every centroid of every part, so a distance is one lookup per
 * part. Encoding is deterministic on every CPU, and breaks ties toward the
 * lower centroid, so decoding then encoding reproduces a code exactly.
 */
class PQCodec final : public VectorCodec {
public:
    /// `parts`: the number of parts, 0 for one per 8 dimensions. Throws
    /// std::invalid_argument if it exceeds the dimension.
    /// `most_centroids`: 1 to 256 per part, fewer if training has fewer vectors.
    PQCodec(std::size_t dim, Metric metric, std::size_t parts = 0, std::size_t most_centroids = 256);

    CodecKind kind() const override { return CodecKind::PQ; }
    std::unique_ptr<VectorCodec> clone() const override { return std::make_unique<PQCodec>(*this); }
    /// The number of centroids per part, then every part's centroids in order.
    std::vector<float> state() const override;
    void restore(std::span<const float> state) override;
    std::size_t code_size() const override { return parts_; }
    bool trained() const override { return centroids_count_ > 0; }
    void train(std::span<const float> sample) override;
    void encode(std::span<const float> v, std::uint8_t* code) const override;
    void decode(const std::uint8_t* code, std::span<float> out) const override;
    void prepare(std::span<const float> query, std::vector<float>& table) const override;
    float distance(const std::vector<float>& table, const std::uint8_t* code) const override;

    std::size_t parts() const { return parts_; }
    std::size_t centroids() const { return centroids_count_; }
    /// The first dimension of part p (p up to parts()): the first part_extra_ parts have one dimension more.
    std::size_t part_begin(std::size_t p) const noexcept { return p * part_base_ + (p < part_extra_ ? p : part_extra_); }
    /// Centroid `c` of part `p`: part_begin(p + 1) - part_begin(p) values.
    const float* centroid(std::size_t p, std::size_t c) const {
        const std::size_t b = part_begin(p);
        return centroids_.data() + b * centroids_count_ + c * (part_begin(p + 1) - b);
    }

private:
    std::size_t parts_, most_, part_base_, part_extra_, centroids_count_ = 0;
    std::vector<float> centroids_;  // part by part: centroids_count_ x part dimension
};

/**
 * @brief Product quantization with at most 16 centroids per part (PQ4): two parts to a byte.
 *
 * A query's table has 16 entries per part, small enough for a CPU register: with the
 * entries rounded to bytes (one scale for all parts), a shuffle instruction looks 32 codes
 * up at once (the "fast scan" of Andre, Kermarrec and Le Scouarnec, VLDB 2015). FlatIndex
 * scans that way; distance() gives exactly the same number for one code. Rounding costs at
 * most half a step per part, a step being 1/255 of the widest part's range: fine for
 * choosing the candidates that are then re-ranked.
 */
class PQ4Codec final : public VectorCodec {
public:
    /// `parts`: the number of parts, 0 for one per 2 dimensions.
    PQ4Codec(std::size_t dim, Metric metric, std::size_t parts = 0)
        : VectorCodec(dim, metric), pq_(dim, metric, parts == 0 ? (dim + 1) / 2 : parts, 16) {}

    CodecKind kind() const override { return CodecKind::PQ4; }
    std::unique_ptr<VectorCodec> clone() const override { return std::make_unique<PQ4Codec>(*this); }
    std::vector<float> state() const override { return pq_.state(); }  ///< as PQCodec's
    void restore(std::span<const float> state) override { pq_.restore(state); }
    std::size_t code_size() const override { return (pq_.parts() + 1) / 2; }
    bool trained() const override { return pq_.trained(); }
    void train(std::span<const float> sample) override { pq_.train(sample); }
    void encode(std::span<const float> v, std::uint8_t* code) const override;
    void decode(const std::uint8_t* code, std::span<float> out) const override;
    /// Two numbers, base and step, then the tables: 32 bytes per code byte.
    void prepare(std::span<const float> query, std::vector<float>& table) const override;
    float distance(const std::vector<float>& table, const std::uint8_t* code) const override;

    /// The distances to kPq4Block codes laid out byte 0 of each, byte 1 of each, ...: what
    /// distance() gives for each of them.
    void distances(const std::vector<float>& table, const std::uint8_t* block, float* out) const;
    /// Whether every part names a centroid that exists, and an odd last half byte is 0.
    bool valid_code(const std::uint8_t* code) const;
    std::size_t parts() const { return pq_.parts(); }
    std::size_t centroids() const { return pq_.centroids(); }

private:
    float from_sum(const std::vector<float>& table, std::uint32_t sum) const { return static_cast<float>(double(table[0]) + double(table[1]) * double(sum)); }
    PQCodec pq_;
};

/// PQ4 codes a second time, 32 rows to a block, in the order PQ4Codec::distances() reads:
/// what FlatIndex scans. Derived from its codes and never saved; empty if it is not in use.
class Pq4Blocks {
public:
    std::size_t rows() const { return rows_; }
    void clear() { std::vector<std::uint8_t>().swap(data_); rows_ = 0; }
    /// Makes room for one more row: may throw, and changes nothing that can be seen.
    void reserve_row(std::size_t code_size) {
        const std::size_t need = (rows_ / kPq4Block + 1) * kPq4Block * code_size;
        if (data_.size() >= need) return;
        if (data_.capacity() < need) data_.reserve(std::max(need, data_.capacity() + data_.capacity() / 2));
        data_.resize(need);
    }
    /// Sets row `row`, at most rows(): the next one, for which there must be room.
    void set(std::size_t row, const std::uint8_t* code, std::size_t code_size) noexcept {
        std::uint8_t* at = data_.data() + row / kPq4Block * kPq4Block * code_size + row % kPq4Block;
        for (std::size_t b = 0; b < code_size; ++b) at[b * kPq4Block] = code[b];
        rows_ = std::max(rows_, row + 1);
    }
    void drop_last() noexcept { --rows_; }
    void assign(const std::uint8_t* codes, std::size_t rows, std::size_t code_size) {
        Pq4Blocks fresh;
        fresh.data_.resize((rows + kPq4Block - 1) / kPq4Block * kPq4Block * code_size);
        for (std::size_t r = 0; r < rows; ++r) fresh.set(r, codes + r * code_size, code_size);
        *this = std::move(fresh);
    }
    const std::uint8_t* block(std::size_t b, std::size_t code_size) const { return data_.data() + b * kPq4Block * code_size; }

private:
    std::vector<std::uint8_t> data_;
    std::size_t rows_ = 0;
};

/// Creates an untrained codec of the given kind (nullptr for CodecKind::None);
/// `pq_subspaces` is used by PQ and PQ4 only.
std::unique_ptr<VectorCodec> make_codec(CodecKind kind, std::size_t dim, Metric metric, std::size_t pq_subspaces = 0);

}  // namespace vecdb