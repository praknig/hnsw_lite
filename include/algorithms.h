/**
 * @file algorithms.h
 * @brief Small algorithms used in several places: portable random numbers, random samples,
 *        sorted lists without repeats, and the best k results.
 *
 * What they return decides what an index holds and what its files contain, so each gives
 * the same results on every platform.
 */
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "common.h"

namespace vecdb {

/// The step between the states of SplitMix64.
inline constexpr std::uint64_t kSplitMixStep = 0x9E3779B97F4A7C15ull;

/// The mixing function of SplitMix64: every bit of the result depends on every bit of `z`.
constexpr std::uint64_t mix_bits(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/**
 * @brief SplitMix64 (Steele, Lea and Flood, 2014): a small, fast random number
 *        generator whose entire state is one 64-bit number.
 *
 * Used for random levels, samples and seeds. Its state is saved as plain bytes, so a
 * saved index continues identically on every platform. (The text form that C++ streams
 * write for std::mt19937_64 differs between standard libraries: a file saved
 * with libstdc++ could not be loaded with libc++.)
 */
struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed = 0) : state(seed) {}
    std::uint64_t operator()() { return mix_bits(state += kSplitMixStep); }
    /// A number in [0, 1).
    double uniform() { return double((*this)() >> 11) * 0x1.0p-53; }
};

/// A hash of the pair (base, other). Equal distances are ordered by it when links are
/// chosen: by node number, every copy of a vector would prefer the same lowest-numbered
/// copies, which would become hubs and leave the rest unreachable.
constexpr std::uint64_t pair_hash(NodeId base, NodeId other) {
    return mix_bits((std::uint64_t(base) << 32 | other) + kSplitMixStep);
}

/// Reorders `nodes` so that its first `take` entries are a random sample (a partial shuffle).
inline void sample_first(std::vector<NodeId>& nodes, std::size_t take, std::uint64_t seed) {
    SplitMix64 rng(seed);
    take = std::min(take, nodes.size());
    for (std::size_t i = 0; i < take; ++i) std::swap(nodes[i], nodes[i + std::size_t(rng() % (nodes.size() - i))]);
}

/// Sorts `v` and drops repeated values.
template <class T>
void sort_unique(std::vector<T>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

/// Orders results by distance, equal distances by ID.
struct NearestFirst {
    template <class R>
    bool operator()(const R& a, const R& b) const {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    }
};

/// Orders results by score, the highest first, equal scores by ID.
struct BestScoreFirst {
    template <class R>
    bool operator()(const R& a, const R& b) const {
        return a.score > b.score || (a.score == b.score && a.id < b.id);
    }
};

/// Keeps the first `k` of `results` in the order of `before`, sorted; drops the others.
template <class R, class Before>
void keep_first(std::vector<R>& results, std::size_t k, Before before) {
    const std::size_t n = std::min(k, results.size());
    std::partial_sort(results.begin(), results.begin() + static_cast<std::ptrdiff_t>(n), results.end(), before);
    results.resize(n);
}

}  // namespace vecdb
