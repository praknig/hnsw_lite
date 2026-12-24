/**
 * @file codec.cpp
 * @brief Vector codecs; see codec.h. Built without floating-point contraction
 *        (see CMakeLists.txt), so codes are identical on every CPU.
 */
#include <cstring>
#include <random>
#include "codec.h"
#include "half.h"
#include "kmeans.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vecdb {

namespace {
/// Sum of |query[j] - value j|, the values produced block by block by
/// decode(first, count, out): decoding vectorizes well, and L1 has a SIMD kernel, so codecs
/// need no kernels of their own for it.
template <class Decode>
float l1_in_blocks(const float* query, std::size_t n, Decode&& decode) {
    static const DistanceFn l1 = get_distance(Metric::L1);  // GCOVR_EXCL_BR_LINE: one-time initialization guard
    constexpr std::size_t kBlock = 128;  // a multiple of 16, as the kernel needs
    alignas(64) float x[kBlock], q[kBlock];
    float sum = 0;
    for (std::size_t b = 0; b < n; b += kBlock) {
        const std::size_t m = std::min(kBlock, n - b);
        decode(b, m, x);
        if (m == kBlock) {
            sum += l1(query + b, x, kBlock);
        } else {  // the last block: zeros after it, on both sides
            std::copy_n(query + b, m, q);
            std::fill(q + m, q + kBlock, 0.0f);
            std::fill(x + m, x + kBlock, 0.0f);
            sum += l1(q, x, kBlock);
        }
    }
    return sum;
}
}  // namespace

void SQ8Codec::train(std::span<const float> sample) {
    const std::size_t d = dim();
    if (sample.empty() || sample.size() % d != 0) throw std::invalid_argument("SQ8: sample must hold whole vectors, at least one");
    std::vector<float> lo(sample.begin(), sample.begin() + std::ptrdiff_t(d)), hi = lo;
    for (std::size_t i = 0; i < sample.size(); ++i) {
        const float x = sample[i];
        if (!std::isfinite(x)) throw std::invalid_argument("SQ8: sample contains NaN or infinity");
        lo[i % d] = std::min(lo[i % d], x);
        hi[i % d] = std::max(hi[i % d], x);
    }
    std::vector<float> step(d);
    // In double: hi - lo overflows a float when the values span more than its range.
    for (std::size_t j = 0; j < d; ++j) step[j] = static_cast<float>((double(hi[j]) - double(lo[j])) / 255.0);
    set_range(lo, step);
}

void SQ8Codec::set_range(std::span<const float> minimum, std::span<const float> step) {
    if (minimum.size() != dim() || step.size() != dim()) throw std::invalid_argument("SQ8: range has wrong size");
    for (std::size_t j = 0; j < dim(); ++j)
        if (!std::isfinite(minimum[j]) || !std::isfinite(step[j]) || step[j] < 0)
            throw std::invalid_argument("SQ8: range values must be finite, steps not negative");
    min_.assign(minimum.begin(), minimum.end());
    step_.assign(step.begin(), step.end());
}

void SQ8Codec::encode(std::span<const float> v, std::uint8_t* code) const {
    check_trained();
    check_size(v);
    for (std::size_t j = 0; j < dim(); ++j) {
        float level = 0;  // a constant dimension (step 0) is stored exactly as its minimum
        // In double (deterministic everywhere): v - min overflows a float for huge ranges.
        if (step_[j] > 0) level = static_cast<float>(std::floor((double(v[j]) - double(min_[j])) / double(step_[j]) + 0.5));
        code[j] = static_cast<std::uint8_t>(std::clamp(level, 0.0f, 255.0f));     // outside the range: clamped
    }
}

void SQ8Codec::decode(const std::uint8_t* code, std::span<float> out) const {
    check_trained();
    check_size(out);
    for (std::size_t j = 0; j < dim(); ++j) {  // in double, kept within the float range
        const double x = double(min_[j]) + double(code[j]) * double(step_[j]);
        out[j] = static_cast<float>(std::clamp(x, -double(std::numeric_limits<float>::max()), double(std::numeric_limits<float>::max())));
    }
}

void SQ8Codec::prepare(std::span<const float> query, std::vector<float>& table) const {
    check_trained();
    check_size(query);
    const std::size_t d = dim();
    if (metric() == Metric::L2) {
        // |q - (min + c * step)|^2 = sum ((q - min) - c * step)^2
        table.resize(d);
        for (std::size_t j = 0; j < d; ++j) table[j] = query[j] - min_[j];
    } else if (metric() == Metric::L1) {
        table.assign(query.begin(), query.end());
    } else {
        // q . (min + c * step) = sum q * min + sum (q * step) * c. The weights q * step
        // are quantized to integers in [-63, 63] with one scale per query, so the sum
        // runs in integer SIMD (2.5x to 2.8x faster than floats on AVX2): the table holds
        // the constant, the scale, then the weights as bytes. Each weight is off by at most
        // half a scale step, so a distance by at most scale / 2 * sum(c).
        //
        // In double: with values near float's limit, q * step and sum(q * min) exceed float's
        // range, and infinity minus infinity would make distances NaN (it did before integer
        // kernels too). The constant and the scale are kept as doubles, their 8 bytes copied
        // into two table slots each, and the distance is summed in double: at worst it
        // overflows to infinity when converted, never NaN.
        std::vector<double> weight(d);
        double constant = 0, largest = 0;
        for (std::size_t j = 0; j < d; ++j) {
            weight[j] = double(query[j]) * double(step_[j]);
            constant += double(query[j]) * double(min_[j]);
            largest = std::max(largest, std::abs(weight[j]));
        }
        const double scale = largest > 0 ? largest / 63.0 : 0.0;
        table.assign(4 + (d + 3) / 4, 0.0f);
        const double numbers[2] = {constant, scale};
        std::memcpy(table.data(), numbers, sizeof numbers);  // slots 0 to 3
        auto* w8 = reinterpret_cast<std::int8_t*>(table.data() + 4);
        for (std::size_t j = 0; j < d; ++j)
            w8[j] = scale > 0 ? static_cast<std::int8_t>(std::clamp(std::llround(weight[j] / scale), -63LL, 63LL)) : std::int8_t(0);
    }
}

float SQ8Codec::distance(const std::vector<float>& table, const std::uint8_t* code) const {
    const std::size_t d = dim();
    if (metric() == Metric::L2) {
        // With values near float's limit, q - min overflows to infinity; a kernel rounding
        // c * step to infinity too (the plain one: no fused multiply-subtract) then gets
        // infinity - infinity. NaN arises only there, where the true distance is beyond
        // float's range: infinity (found by a4 in a build using the plain kernel).
        const float l2 = kernels_.sq8_l2(table.data(), step_.data(), code, d);  // SIMD where available
        return std::isnan(l2) ? std::numeric_limits<float>::infinity() : l2;  // GCOVR_EXCL_BR_LINE: CPU-dependent (the plain kernel only)
    }
    if (metric() == Metric::L1) {
        const float* const lo = min_.data();
        const float* const step = step_.data();
        return l1_in_blocks(table.data(), d, [&](std::size_t b, std::size_t m, float* x) {
            for (std::size_t j = 0; j < m; ++j) x[j] = lo[b + j] + float(code[b + j]) * step[b + j];
        });
    }
    const auto* w8 = reinterpret_cast<const std::int8_t*>(table.data() + 4);
    double numbers[2];  // the constant and the scale (see prepare)
    std::memcpy(numbers, table.data(), sizeof numbers);
    const double dot = numbers[0] + numbers[1] * double(kernels_.sq8_dot_i8(w8, code, d));  // exact integer sum
    return static_cast<float>(metric() == Metric::Cosine ? 1.0 - dot : -dot);
}

void BinaryCodec::train(std::span<const float> sample) {
    const std::size_t d = dim();
    if (sample.empty() || sample.size() % d != 0) throw std::invalid_argument("Binary: sample must hold whole vectors, at least one");
    const std::size_t n = sample.size() / d;
    std::vector<double> mean(d, 0.0), deviation(d, 0.0);
    for (std::size_t i = 0; i < sample.size(); ++i) {
        if (!std::isfinite(sample[i])) throw std::invalid_argument("Binary: sample contains NaN or infinity");
        mean[i % d] += sample[i];
    }
    std::vector<float> threshold(d), spread(d);
    for (std::size_t j = 0; j < d; ++j) threshold[j] = static_cast<float>(mean[j] / double(n));
    for (std::size_t i = 0; i < sample.size(); ++i) deviation[i % d] += std::abs(double(sample[i]) - double(threshold[i % d]));
    for (std::size_t j = 0; j < d; ++j) spread[j] = static_cast<float>(deviation[j] / double(n));
    std::vector<float> state(threshold);
    state.insert(state.end(), spread.begin(), spread.end());
    restore(state);
}

void BinaryCodec::restore(std::span<const float> state) {
    const std::size_t d = dim();
    if (state.size() != 2 * d) throw std::invalid_argument("Binary: saved state has wrong size");
    for (std::size_t j = 0; j < d; ++j)
        if (!std::isfinite(state[j]) || !std::isfinite(state[d + j]) || state[d + j] < 0 || !std::isfinite(state[j] + state[d + j]) ||
            !std::isfinite(state[j] - state[d + j]))
            throw std::invalid_argument("Binary: thresholds and spreads must be finite, spreads not negative");
    threshold_.assign(state.begin(), state.begin() + std::ptrdiff_t(d));
    spread_.assign(state.begin() + std::ptrdiff_t(d), state.end());
}

float BinaryCodec::high(std::size_t j) const {
    // Above the threshold even when the spread is 0, so it encodes back to 1.
    return spread_[j] > 0 ? threshold_[j] + spread_[j] : std::nextafter(threshold_[j], std::numeric_limits<float>::infinity());
}

void BinaryCodec::encode(std::span<const float> v, std::uint8_t* code) const {
    check_trained();
    check_size(v);
    std::fill(code, code + code_size(), std::uint8_t(0));
    for (std::size_t j = 0; j < dim(); ++j)
        if (v[j] > threshold_[j]) code[j / 8] = static_cast<std::uint8_t>(code[j / 8] | (1u << (j % 8)));  // a comparison: same everywhere
}

void BinaryCodec::decode(const std::uint8_t* code, std::span<float> out) const {
    check_trained();
    check_size(out);
    for (std::size_t j = 0; j < dim(); ++j) out[j] = (code[j / 8] >> (j % 8)) & 1u ? high(j) : threshold_[j] - spread_[j];
}

void BinaryCodec::prepare(std::span<const float> query, std::vector<float>& table) const {
    check_trained();
    check_size(query);
    // Each dimension contributes one of two values, by its bit: the table holds
    // the contribution of a 0 bit, and how much a 1 bit adds, plus their sum.
    const std::size_t d = dim();
    table.resize(2 * d + 1);
    float base = 0;
    for (std::size_t j = 0; j < d; ++j) {
        const float low = threshold_[j] - spread_[j];
        float c0, c1;
        if (metric() == Metric::L2) {
            c0 = (query[j] - low) * (query[j] - low);
            c1 = (query[j] - high(j)) * (query[j] - high(j));
        } else if (metric() == Metric::L1) {
            c0 = std::fabs(query[j] - low);
            c1 = std::fabs(query[j] - high(j));
        } else {
            c0 = -query[j] * low;  // negative dot product
            c1 = -query[j] * high(j);
        }
        table[j] = c0;
        table[d + j] = c1 - c0;
        base += c0;
    }
    table[2 * d] = base;
}

float BinaryCodec::distance(const std::vector<float>& table, const std::uint8_t* code) const {
    const std::size_t d = dim();
    const float sum = table[2 * d] + kernels_.bits_sum(table.data() + d, code, d);  // SIMD where available
    return metric() == Metric::Cosine ? 1.0f + sum : sum;  // cosine: 1 - dot, and sum is -dot
}

PQCodec::PQCodec(std::size_t dim, Metric metric, std::size_t parts, std::size_t most_centroids)
    : VectorCodec(dim, metric), parts_(parts == 0 ? std::max<std::size_t>(1, dim / 8) : parts), most_(most_centroids) {
    if (parts_ > dim) throw std::invalid_argument("PQ: more parts than dimensions");
}

std::size_t PQCodec::part_begin(std::size_t p) const {
    const std::size_t base = dim() / parts_, extra = dim() % parts_;  // the first `extra` parts get one more
    return p * base + std::min(p, extra);
}

void PQCodec::train(std::span<const float> sample) {
    const std::size_t d = dim();
    if (sample.empty() || sample.size() % d != 0) throw std::invalid_argument("PQ: sample must hold whole vectors, at least one");
    for (float x : sample)
        if (!std::isfinite(x)) throw std::invalid_argument("PQ: sample contains NaN or infinity");
    const std::size_t n = sample.size() / d, k = std::min(most_, n);
    std::vector<float> state{float(k)};
    std::vector<float> part;
    for (std::size_t p = 0; p < parts_; ++p) {
        const std::size_t b = part_begin(p), e = part_begin(p + 1), pd = e - b;
        part.resize(n * pd);
        for (std::size_t i = 0; i < n; ++i) std::copy_n(sample.begin() + std::ptrdiff_t(i * d + b), pd, part.begin() + std::ptrdiff_t(i * pd));
        const KMeansResult r = kmeans(part, pd, KMeansParams{k, 25, 0x5051 + p, 0});  // the thread count never changes the result
        state.insert(state.end(), r.centroids.begin(), r.centroids.end());
    }
    restore(state);
}

std::vector<float> PQCodec::state() const {
    if (!trained()) return {};
    std::vector<float> s{float(centroids_count_)};
    s.insert(s.end(), centroids_.begin(), centroids_.end());
    return s;
}

void PQCodec::restore(std::span<const float> state) {
    if (state.empty() || !(state[0] >= 1 && state[0] <= float(most_)) || state[0] != std::floor(state[0]))
        throw std::invalid_argument("PQ: saved state must start with 1 to " + std::to_string(most_) + " centroids per part");
    const std::size_t k = std::size_t(state[0]);
    if (state.size() != 1 + k * dim()) throw std::invalid_argument("PQ: saved state has wrong size");
    for (std::size_t i = 1; i < state.size(); ++i)
        if (!std::isfinite(state[i])) throw std::invalid_argument("PQ: centroids must be finite");
    centroids_.assign(state.begin() + 1, state.end());
    centroids_count_ = k;
}

void PQCodec::encode(std::span<const float> v, std::uint8_t* code) const {
    check_trained();
    check_size(v);
    for (std::size_t p = 0; p < parts_; ++p) {
        const std::size_t b = part_begin(p), pd = part_begin(p + 1) - b;
        const std::span<const float> cs(centroids_.data() + b * centroids_count_, centroids_count_ * pd);
        code[p] = static_cast<std::uint8_t>(nearest_centroid(cs, pd, v.data() + b));  // ties: the lower centroid
    }
}

void PQCodec::decode(const std::uint8_t* code, std::span<float> out) const {
    check_trained();
    check_size(out);
    for (std::size_t p = 0; p < parts_; ++p) {
        const std::size_t b = part_begin(p), pd = part_begin(p + 1) - b;
        if (code[p] >= centroids_count_) throw std::invalid_argument("PQ: code refers to a centroid that does not exist");
        std::copy_n(centroids_.data() + b * centroids_count_ + std::size_t(code[p]) * pd, pd, out.begin() + std::ptrdiff_t(b));
    }
}

void PQCodec::prepare(std::span<const float> query, std::vector<float>& table) const {
    check_trained();
    check_size(query);
    // For every part and centroid: its share of the distance (squared distance,
    // or negative dot product). 256 entries per part, unused ones never read.
    table.assign(parts_ * 256, 0.0f);
    for (std::size_t p = 0; p < parts_; ++p) {
        const std::size_t b = part_begin(p), pd = part_begin(p + 1) - b;
        for (std::size_t c = 0; c < centroids_count_; ++c) {
            const float* x = centroids_.data() + b * centroids_count_ + c * pd;
            float share = 0;
            for (std::size_t j = 0; j < pd; ++j)
                share += metric() == Metric::L2   ? (query[b + j] - x[j]) * (query[b + j] - x[j])
                         : metric() == Metric::L1 ? std::fabs(query[b + j] - x[j])
                                                  : -query[b + j] * x[j];
            table[p * 256 + c] = share;
        }
    }
}

float PQCodec::distance(const std::vector<float>& table, const std::uint8_t* code) const {
    float sum = 0;
    for (std::size_t p = 0; p < parts_; ++p) sum += table[p * 256 + code[p]];  // one lookup per part
    return metric() == Metric::Cosine ? 1.0f + sum : sum;  // cosine: 1 - dot, and sum is -dot
}

// ---------------------------------------------------------------- product quantization, 4 bits

void PQ4Codec::encode(std::span<const float> v, std::uint8_t* code) const {
    thread_local std::vector<std::uint8_t> part;
    part.assign(2 * code_size(), 0);  // an odd number of parts: the last half byte is 0
    pq_.encode(v, part.data());
    for (std::size_t b = 0; b < code_size(); ++b) code[b] = static_cast<std::uint8_t>(part[2 * b] | (part[2 * b + 1] << 4));
}

void PQ4Codec::decode(const std::uint8_t* code, std::span<float> out) const {
    thread_local std::vector<std::uint8_t> part;
    part.resize(2 * code_size());
    for (std::size_t p = 0; p < part.size(); ++p) part[p] = (code[p / 2] >> (4 * (p % 2))) & 15;
    pq_.decode(part.data(), out);
}

bool PQ4Codec::valid_code(const std::uint8_t* code) const {
    for (std::size_t p = 0; p < 2 * code_size(); ++p)
        if (((code[p / 2] >> (4 * (p % 2))) & 15u) >= (p < parts() ? centroids() : 1)) return false;
    return true;
}

void PQ4Codec::prepare(std::span<const float> query, std::vector<float>& table) const {
    check_trained();
    check_size(query);
    const std::size_t k = centroids(), n = code_size();
    // Every part's share of the distance to every centroid, in double: finite for every
    // finite query. Each part's smallest share goes into the base; what is left is rounded
    // to 0 to 255 steps, the same step for all parts.
    thread_local std::vector<double> share;
    share.resize(parts() * k);
    double base = metric() == Metric::Cosine ? 1.0 : 0.0, widest = 0.0;
    for (std::size_t p = 0; p < parts(); ++p) {
        const std::size_t b = pq_.part_begin(p), pd = pq_.part_begin(p + 1) - b;
        double* const s = share.data() + p * k;
        for (std::size_t c = 0; c < k; ++c) {
            const float* x = pq_.centroid(p, c);
            double sum = 0;
            for (std::size_t j = 0; j < pd; ++j) {
                const double q = query[b + j], y = x[j];
                sum += metric() == Metric::L2 ? (q - y) * (q - y) : metric() == Metric::L1 ? std::fabs(q - y) : -q * y;
            }
            s[c] = sum;
        }
        const auto [low, high] = std::minmax_element(s, s + k);
        const double least = *low;
        widest = std::max(widest, *high - least);
        base += least;
        for (std::size_t c = 0; c < k; ++c) s[c] -= least;
    }
    constexpr double kMax = double(std::numeric_limits<float>::max());  // beyond it: saturated, never infinity in the table
    const double step = std::min(widest / 255.0, kMax);
    table.assign(2 + 8 * n, 0.0f);
    table[0] = static_cast<float>(std::clamp(base, -kMax, kMax));
    table[1] = static_cast<float>(step);
    if (!(step > 0)) return;  // one centroid, or all alike
    auto* const lut = reinterpret_cast<std::uint8_t*>(table.data() + 2);
    for (std::size_t p = 0; p < parts(); ++p)
        for (std::size_t c = 0; c < k; ++c) lut[16 * p + c] = static_cast<std::uint8_t>(std::min(255.0, std::floor(share[p * k + c] / step + 0.5)));
}

float PQ4Codec::distance(const std::vector<float>& table, const std::uint8_t* code) const {
    const auto* lut = reinterpret_cast<const std::uint8_t*>(table.data() + 2);
    std::uint32_t sum = 0;  // at most 255 * 2^24 parts
    for (std::size_t b = 0, n = code_size(); b < n; ++b, lut += 32) sum += std::uint32_t(lut[code[b] & 15]) + lut[16 + (code[b] >> 4)];
    return from_sum(table, sum);
}

void PQ4Codec::distances(const std::vector<float>& table, const std::uint8_t* block, float* out) const {
    std::uint32_t sums[kPq4Block];
    kernels_.pq4_block(reinterpret_cast<const std::uint8_t*>(table.data() + 2), block, code_size(), sums);
    for (std::size_t i = 0; i < kPq4Block; ++i) out[i] = from_sum(table, sums[i]);
}

// ---------------------------------------------------------------- half precision

HalfCodec::HalfCodec(CodecKind kind, std::size_t dim, Metric metric) : VectorCodec(dim, metric), kind_(kind) {
    if (kind != CodecKind::F16 && kind != CodecKind::BF16) throw std::invalid_argument("HalfCodec: kind must be F16 or BF16");
}

void HalfCodec::restore(std::span<const float> state) {
    if (!state.empty()) throw std::invalid_argument("HalfCodec: has no state to restore");
}

void HalfCodec::train(std::span<const float> sample) {
    if (sample.size() % dim() != 0) throw std::invalid_argument("HalfCodec: sample must hold whole vectors");
}

void HalfCodec::check(std::span<const float> v) const {
    if (kind_ != CodecKind::F16) return;  // bfloat16 holds every finite float32 magnitude
    for (const float x : v)
        if (std::fabs(x) > kF16Max)
            throw std::invalid_argument("float16 holds values up to 65504 in magnitude; use bfloat16 (CodecKind::BF16) for larger values");
}

void HalfCodec::encode(std::span<const float> v, std::uint8_t* code) const {
    if (v.size() != dim()) throw std::invalid_argument("HalfCodec: vector has the wrong dimension");
    for (std::size_t j = 0; j < v.size(); ++j) {
        const std::uint16_t h = kind_ == CodecKind::F16 ? float_to_f16(v[j]) : float_to_bf16(v[j]);
        std::memcpy(code + 2 * j, &h, 2);
    }
}

void HalfCodec::decode(const std::uint8_t* code, std::span<float> out) const {
    const std::size_t n = std::min(out.size(), dim());
    const auto* c = reinterpret_cast<const std::uint16_t*>(code);  // 2-byte aligned (see distance_direct)
    if (kind_ == CodecKind::F16) kernels_.f16_decode(c, out.data(), n);  // SIMD where available
    else kernels_.bf16_decode(c, out.data(), n);
}

void HalfCodec::prepare(std::span<const float> query, std::vector<float>& table) const {
    table.assign(query.begin(), query.end());  // distances compare the float32 query directly
}

float HalfCodec::distance(const std::vector<float>& table, const std::uint8_t* code) const {
    return distance_direct(table.data(), code);  // the prepared query is the query itself
}

float HalfCodec::distance_direct(const float* query, const std::uint8_t* code) const {
    // Codes start at multiples of code_size() in byte arrays from operator new, so they
    // are 2-byte aligned.
    const auto* c = reinterpret_cast<const std::uint16_t*>(code);
    const bool f16 = kind_ == CodecKind::F16;
    if (metric() == Metric::L1)
        return l1_in_blocks(query, dim(), [&](std::size_t b, std::size_t m, float* x) { (f16 ? kernels_.f16_decode : kernels_.bf16_decode)(c + b, x, m); });
    if (metric() == Metric::L2) return f16 ? kernels_.f16_l2(query, c, dim()) : kernels_.bf16_l2(query, c, dim());
    const float dot = f16 ? kernels_.f16_dot(query, c, dim()) : kernels_.bf16_dot(query, c, dim());
    return metric() == Metric::Cosine ? 1.0f - dot : -dot;
}

bool HalfCodec::prepare_pair(std::span<const float> query, std::vector<std::uint16_t>& half) const {
    for (const float x : query)
        if (std::fabs(x) > kF16Max) return false;
    half.resize(query.size());
    for (std::size_t j = 0; j < query.size(); ++j) half[j] = float_to_f16(query[j]);
    return true;
}

float HalfCodec::distance_pair(const std::uint16_t* query, const std::uint8_t* code) const {
    const auto* c = reinterpret_cast<const std::uint16_t*>(code);  // 2-byte aligned (see distance_direct)
    if (metric() == Metric::L2) return kernels_.f16_pair_l2(query, c, dim());
    const float dot = kernels_.f16_pair_dot(query, c, dim());
    return metric() == Metric::Cosine ? 1.0f - dot : -dot;
}

bool HalfCodec::finite(const std::uint8_t* code) const {
    const std::uint16_t exponent = kind_ == CodecKind::F16 ? 0x7C00 : 0x7F80;  // all ones: infinity or NaN
    for (std::size_t j = 0; j < dim(); ++j) {
        std::uint16_t h;
        std::memcpy(&h, code + 2 * j, 2);
        if ((h & exponent) == exponent) return false;
    }
    return true;
}

// ---------------------------------------------------------------- RaBitQ

namespace {
std::size_t largest_power_of_two(std::size_t n) {
    std::size_t p = 1;
    while (p * 2 <= n) p *= 2;
    return p;
}
// The fast Walsh-Hadamard transform, unnormalized: a fixed order of additions.
void walsh_hadamard(float* x, std::size_t n) {
    for (std::size_t h = 1; h < n; h *= 2)
        for (std::size_t i = 0; i < n; i += 2 * h)
            for (std::size_t j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
}
}  // namespace

RaBitQCodec::RaBitQCodec(std::size_t dim, Metric metric, CodecKind kind)
    : VectorCodec(dim, metric), kind_(kind), bits_(kind == CodecKind::RaBitQ4 ? 4 : kind == CodecKind::RaBitQ2 ? 2 : 1), block_(largest_power_of_two(dim)) {
    if (!is_rabitq(kind)) throw std::invalid_argument("RaBitQCodec: kind must be RaBitQ, RaBitQ2 or RaBitQ4");
    if (metric == Metric::L1) throw std::invalid_argument("RaBitQ estimates angles: it does not support Metric::L1");
}

std::vector<float> RaBitQCodec::state() const {
    std::vector<float> s(centroid_);
    s.insert(s.end(), signs_.begin(), signs_.end());
    return s;
}

void RaBitQCodec::restore(std::span<const float> state) {
    if (state.size() != 4 * dim()) throw std::invalid_argument("RaBitQ: state of the wrong size");
    for (std::size_t j = 0; j < dim(); ++j)
        if (!std::isfinite(state[j])) throw std::invalid_argument("RaBitQ: centroid not finite");
    for (std::size_t j = dim(); j < state.size(); ++j)
        if (state[j] != 1.0f && state[j] != -1.0f) throw std::invalid_argument("RaBitQ: rotation signs must be +1 or -1");
    centroid_.assign(state.begin(), state.begin() + std::ptrdiff_t(dim()));
    signs_.assign(state.begin() + std::ptrdiff_t(dim()), state.end());
}

void RaBitQCodec::train(std::span<const float> sample) {
    const std::size_t d = dim();
    if (sample.empty() || sample.size() % d != 0) throw std::invalid_argument("RaBitQ: sample must hold whole vectors, at least one");
    const std::size_t n = sample.size() / d;
    std::vector<double> mean(d, 0.0);
    for (std::size_t i = 0; i < sample.size(); ++i) {
        if (!std::isfinite(sample[i])) throw std::invalid_argument("RaBitQ: sample contains NaN or infinity");
        mean[i % d] += sample[i];
    }
    std::vector<float> centroid(d);
    for (std::size_t j = 0; j < d; ++j) centroid[j] = static_cast<float>(mean[j] / double(n));
    // Signs from the raw 32-bit output, which the C++ standard fixes for mt19937.
    std::mt19937 rng(0x5AB17u + static_cast<unsigned>(d));
    std::vector<float> signs(3 * d);
    for (float& s : signs) s = (rng() & 1u) ? 1.0f : -1.0f;
    centroid_ = std::move(centroid);
    signs_ = std::move(signs);
}

void RaBitQCodec::rotate(std::vector<float>& x) const {
    const std::size_t d = dim(), p = block_;
    const float scale = 1.0f / std::sqrt(static_cast<float>(p));  // makes each transform orthonormal
    for (std::size_t round = 0; round < 3; ++round) {
        const float* s = signs_.data() + round * d;
        for (std::size_t j = 0; j < d; ++j) x[j] *= s[j];
        walsh_hadamard(x.data(), p);
        for (std::size_t j = 0; j < p; ++j) x[j] *= scale;
        if (p < d) {  // the last P coordinates too: together they cover every dimension
            walsh_hadamard(x.data() + (d - p), p);
            for (std::size_t j = d - p; j < d; ++j) x[j] *= scale;
        }
    }
}

void RaBitQCodec::unrotate(std::vector<float>& x) const {
    const std::size_t d = dim(), p = block_;
    const float scale = 1.0f / std::sqrt(static_cast<float>(p));
    for (std::size_t round = 3; round-- > 0;) {  // every step undone in reverse (H / sqrt(P) is its own inverse)
        if (p < d) {
            walsh_hadamard(x.data() + (d - p), p);
            for (std::size_t j = d - p; j < d; ++j) x[j] *= scale;
        }
        walsh_hadamard(x.data(), p);
        for (std::size_t j = 0; j < p; ++j) x[j] *= scale;
        const float* s = signs_.data() + round * d;
        for (std::size_t j = 0; j < d; ++j) x[j] *= s[j];
    }
}

// 2 or 4 bits: writes the grid point whose direction is closest to `u` (a unit vector),
// and returns <x, u>. The point for a scale t rounds t * u to the grid; the best t is
// searched around the one that suits normally distributed values, which a rotation gives.
float RaBitQCodec::encode_values(const std::vector<float>& u, std::uint8_t* code) const {
    const std::size_t d = dim();
    const double half = double(1 << (bits_ - 1)), top = half - 1;
    const double usual = std::sqrt(double(d)) / (bits_ == 4 ? 0.335 : 0.996);  // 1 / the best step for a normal distribution
    double largest = 0;
    for (const float x : u) largest = std::max(largest, std::fabs(double(x)));
    double best = -1, scale = 0, alignment = 0;
    const auto attempt = [&](double t) {
        double dot = 0, square = 0;
        for (std::size_t j = 0; j < d; ++j) {
            const double a = std::fabs(double(u[j])), m = std::min(top, std::floor(t * a)) + 0.5;
            dot += m * a;
            square += m * m;
        }
        if (dot * dot > best * square) {  // the cosine, squared: greater
            best = dot * dot / square;
            scale = t;
            alignment = dot;
        }
    };
    attempt(half / largest * (1 - 1e-9));  // nothing cut off: best with few dimensions
    for (int i = 0; i < 12; ++i) attempt(usual * (0.55 + 0.1 * i));
    const std::size_t per_byte = 8 / bits_;
    for (std::size_t j = 0; j < d; ++j) {
        const auto m = static_cast<unsigned>(std::min(top, std::floor(scale * std::fabs(double(u[j])))));
        const unsigned c = u[j] > 0 ? unsigned(half) + m : unsigned(half) - 1 - m;
        code[j / per_byte] = static_cast<std::uint8_t>(code[j / per_byte] | (c << (bits_ * (j % per_byte))));
    }
    return static_cast<float>(alignment);
}

void RaBitQCodec::encode(std::span<const float> v, std::uint8_t* code) const {
    check_trained();
    check_size(v);
    // The residual in double: in float, values near float's limit overflow (3e38 - -3e38),
    // and infinity / infinity would make the code NaN. The unit residual (every value in
    // [-1, 1]) is rotated; the length is stored capped at float's maximum.
    thread_local std::vector<double> r;
    thread_local std::vector<float> u;
    const std::size_t d = dim();
    r.resize(d);
    double norm2 = 0;
    for (std::size_t j = 0; j < d; ++j) {
        r[j] = double(v[j]) - double(centroid_[j]);
        norm2 += r[j] * r[j];
    }
    const double norm = std::sqrt(norm2);
    u.assign(d, 0.0f);
    if (norm > 0)
        for (std::size_t j = 0; j < d; ++j) u[j] = static_cast<float>(r[j] / norm);
    rotate(u);
    std::fill(code, code + bit_bytes(), std::uint8_t(0));
    double ip = 0;  // <x, u>: the bits as a unit vector against the unit residual
    if (bits_ > 1) {
        const float factors[2] = {static_cast<float>(std::min(norm, double(std::numeric_limits<float>::max()))), norm > 0 ? encode_values(u, code) : 1.0f};
        std::memcpy(code + bit_bytes(), factors, sizeof factors);
        return;
    }
    if (norm > 0) {
        for (std::size_t j = 0; j < d; ++j) {
            if (u[j] > 0) code[j / 8] = static_cast<std::uint8_t>(code[j / 8] | (1u << (j % 8)));
            ip += std::abs(double(u[j]));
        }
        ip /= std::sqrt(double(d));
    }
    const float length = static_cast<float>(std::min(norm, double(std::numeric_limits<float>::max())));
    const float factors[2] = {length, norm > 0 ? static_cast<float>(std::min(ip, 1.0)) : 1.0f};
    std::memcpy(code + bit_bytes(), factors, sizeof factors);
}

void RaBitQCodec::decode(const std::uint8_t* code, std::span<float> out) const {
    check_trained();
    if (out.size() != dim()) throw std::invalid_argument("RaBitQ: decode needs dim values");
    float factors[2];
    std::memcpy(factors, code + bit_bytes(), sizeof factors);
    // The least-squares reconstruction along the bits' direction: c + |r| <x, u> P^-1 x.
    thread_local std::vector<float> x;
    const std::size_t d = dim();
    x.resize(d);
    if (bits_ > 1) {  // the same with a grid point x: c + |r| <x, u> / |x|^2 P^-1 x
        double square = 0;
        for (std::size_t j = 0; j < d; ++j) {
            const double y = double(value(code, j)) - middle();
            x[j] = static_cast<float>(y);
            square += y * y;
        }
        const double scale = double(factors[1]) / square;
        for (float& y : x) y = static_cast<float>(double(y) * scale);  // about a unit vector: no overflow below
        unrotate(x);
        for (std::size_t j = 0; j < d; ++j)
            out[j] = static_cast<float>(std::clamp(double(centroid_[j]) + double(factors[0]) * double(x[j]), -double(std::numeric_limits<float>::max()), double(std::numeric_limits<float>::max())));
        return;
    }
    const float unit = 1.0f / std::sqrt(static_cast<float>(d));
    for (std::size_t j = 0; j < d; ++j) x[j] = ((code[j / 8] >> (j % 8)) & 1u) ? unit : -unit;
    unrotate(x);
    for (std::size_t j = 0; j < d; ++j) out[j] = centroid_[j] + factors[0] * factors[1] * x[j];
}

void RaBitQCodec::prepare(std::span<const float> query, std::vector<float>& table) const {
    check_trained();
    check_size(query);
    // L2 compares residuals from the centroid; inner product and cosine the query itself,
    // plus <c, q> for the centroid's part. Table: the rotated unit query (D values), then
    // its sum, the query's length, and <c, q>.
    // In double, then the unit vector rotated (as in encode): no overflow to NaN.
    thread_local std::vector<double> base;
    const std::size_t d = dim();
    base.resize(d);
    double norm2 = 0, cq = 0;
    for (std::size_t j = 0; j < d; ++j) {
        base[j] = metric() == Metric::L2 ? double(query[j]) - double(centroid_[j]) : double(query[j]);
        norm2 += base[j] * base[j];
        cq += double(centroid_[j]) * double(query[j]);
    }
    const double norm = std::sqrt(norm2);
    table.assign(d, 0.0f);
    if (norm > 0)
        for (std::size_t j = 0; j < d; ++j) table[j] = static_cast<float>(base[j] / norm);
    rotate(table);
    double sum = 0;
    for (const float t : table) sum += t;
    const double kMax = double(std::numeric_limits<float>::max());  // beyond it: saturated, never infinity in the table
    if (bits_ > 1) {
        // The unit query in steps of 1/127 of its largest value, kept as bytes: a row for each
        // position in a code byte (see CodeKernels::bits4_dot_i8). Then <u_q, middle>, the step,
        // the query's length, and <c, q>.
        float largest = 0;
        for (const float t : table) largest = std::max(largest, std::fabs(t));
        const double step = double(largest) / 127.0;
        const std::size_t per_byte = 8 / bits_, plane = bit_bytes();
        thread_local std::vector<std::int8_t> w;
        w.assign((plane * per_byte + 3) / 4 * 4, 0);
        double total = 0;
        if (step > 0)
            for (std::size_t j = 0; j < d; ++j) {
                const double q = std::clamp(std::floor(double(table[j]) / step + 0.5), -127.0, 127.0);
                w[j % per_byte * plane + j / per_byte] = static_cast<std::int8_t>(q);
                total += q;
            }
        table.assign(w.size() / 4, 0.0f);
        std::memcpy(table.data(), w.data(), w.size());
        table.push_back(static_cast<float>(total * middle()));
        table.push_back(static_cast<float>(step));
    } else {
        table.push_back(static_cast<float>(sum));
    }
    table.push_back(static_cast<float>(std::min(norm, kMax)));
    table.push_back(static_cast<float>(std::clamp(cq, -kMax, kMax)));
}

bool RaBitQCodec::valid_code(const std::uint8_t* code) const {
    float factors[2];
    std::memcpy(factors, code + bit_bytes(), sizeof factors);
    return std::isfinite(factors[0]) && factors[0] >= 0.0f && std::isfinite(factors[1]) && factors[1] >= 0.0f &&
           factors[1] <= (bits_ == 1 ? 1.001 : std::max(1.0, 1.001 * middle() * std::sqrt(double(dim()))));
}

double RaBitQCodec::small_codes_dot(const std::vector<float>& table, const std::uint8_t* code) const {
    const auto* w = reinterpret_cast<const std::int8_t*>(table.data());
    const std::size_t plane = bit_bytes();
    const auto dot = bits_ == 4 ? kernels_.bits4_dot_i8 : kernels_.bits2_dot_i8;
    std::int64_t sum = 0;
    for (std::size_t j = 0; j < plane; j += kSmallCodeRun) sum += dot(w + j, plane, code + j, std::min(kSmallCodeRun, plane - j));
    const double centered = double(sum) - double(table[table.size() - 4]);  // <x, u_q> in steps of the query
    return centered * double(table[table.size() - 3]);
}

float RaBitQCodec::distance(const std::vector<float>& table, const std::uint8_t* code) const {
    float factors[2];
    std::memcpy(factors, code + bit_bytes(), sizeof factors);
    const std::size_t d = dim();
    const float sum = table[table.size() - 3], qnorm = table[table.size() - 2], cq = table[table.size() - 1];
    // <x, u_q> from the set bits: (2 * sum over set bits - sum over all) / sqrt(d).
    const float xq = bits_ > 1 ? static_cast<float>(small_codes_dot(table, code))
                               : (2.0f * kernels_.bits_sum(table.data(), code, d) - sum) / std::sqrt(static_cast<float>(d));
    // <u_o, u_q>, a cosine: clamped to its range. encode() never writes <x, u> = 0, but a
    // zeroed code could hold it: 0, not a division by zero (std::clamp passes NaN through).
    const float estimate = factors[1] > 0 ? std::clamp(xq / factors[1], -1.0f, 1.0f) : 0.0f;
    // In double: lengths up to float's range square past it, and in float inf - inf is NaN;
    // in double the result is finite, and converting it gives at worst infinity, never NaN.
    const double no = factors[0], nq = qnorm, e = estimate;
    if (metric() == Metric::L2) return static_cast<float>(std::max(0.0, no * no + nq * nq - 2.0 * no * nq * e));
    const double dot = double(cq) + no * nq * e;
    return static_cast<float>(metric() == Metric::Cosine ? 1.0 - dot : -dot);
}

std::unique_ptr<VectorCodec> make_codec(CodecKind kind, std::size_t dim, Metric metric, std::size_t pq_subspaces) {
    if (kind != CodecKind::None && metric == Metric::Hamming) throw std::invalid_argument("Metric::Hamming stores one bit per dimension: it takes no codec");
    switch (kind) {
        case CodecKind::None: return nullptr;
        case CodecKind::SQ8: return std::make_unique<SQ8Codec>(dim, metric);
        case CodecKind::Binary: return std::make_unique<BinaryCodec>(dim, metric);
        case CodecKind::PQ: return std::make_unique<PQCodec>(dim, metric, pq_subspaces);
        case CodecKind::F16:
        case CodecKind::BF16: return std::make_unique<HalfCodec>(kind, dim, metric);
        case CodecKind::RaBitQ:
        case CodecKind::RaBitQ2:
        case CodecKind::RaBitQ4: return std::make_unique<RaBitQCodec>(dim, metric, kind);
        case CodecKind::PQ4: return std::make_unique<PQ4Codec>(dim, metric, pq_subspaces);
    }
    throw std::invalid_argument("unknown codec kind");  // GCOVR_EXCL_LINE: every enumerator is handled above
}

}  // namespace vecdb