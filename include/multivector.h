/**
 * @file multivector.h
 * @brief Documents of many vectors each, compared by MaxSim (late interaction, ColBERT).
 *
 * A late-interaction model gives a text not one vector but one per token. A query is
 * compared with a document by finding, for each query vector, the document's most
 * similar vector, and adding those similarities up. As a distance, which is what this
 * library orders by, lower is better:
 *
 *     distance(query, document) = sum over query vectors q of (min over the document's
 *                                 vectors d of distance(q, d))
 *
 * For unit vectors compared by cosine this is (query vectors) - MaxSim (see maxsim()).
 *
 * MultiVectorIndex keeps every document's vectors in one HnswIndex. A search looks up the
 * stored vectors nearest to each query vector, ranks the documents they belong to by what
 * was found, then compares the best of those with the query in full. Distances returned are
 * always computed in full; what is approximate is which documents are considered. Small
 * collections, and searches that would consider most of them anyway, compare every
 * document.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.h"
#include "filter.h"
#include "hnsw_index.h"
#include "search_result.h"
#include "thread_pool.h"

namespace vecdb {

/// The late-interaction distance defined above, computed directly. `query` and `document`
/// hold one or more vectors of `dim` values, one after another. Throws
/// std::invalid_argument for anything else, or a value the metric does not take.
double maxsim_distance(std::span<const float> query, std::span<const float> document, std::size_t dim, Metric metric);
/// ColBERT's score, higher is better: the sum of each query vector's highest cosine
/// similarity to a vector of the document.
double maxsim(std::span<const float> query, std::span<const float> document, std::size_t dim);

/// How MultiVectorIndex::search() looks for candidates. 0: chosen from k. (Measured on
/// 5,000 texts of 20 to 39 vectors, k = 10: recall 0.99 at a tenth of the time of comparing
/// everything; twice the vectors looked up, 0.99 to 1.00; half, 0.97 to 0.99.)
struct MaxSimOptions {
    std::size_t per_vector = 0;  ///< stored vectors looked up for each query vector; 0: max(8 k, 128)
    std::size_t ef = 0;          ///< beam width of those lookups; 0: per_vector
    std::size_t rescore = 0;     ///< documents then compared in full; 0: max(16 k, 256)
};

class MultiVectorIndex {
public:
    /// The most vectors one document can have.
    static constexpr std::size_t kMaxVectors = std::size_t(1) << 16;

    /// Vectors of `dim` values. Throws std::invalid_argument as HnswIndex does.
    MultiVectorIndex(std::size_t dim, Metric metric, const HnswParams& params = {});

    /// Adds a document: `vectors` holds its vectors one after another, at least one and at
    /// most kMaxVectors. Throws std::invalid_argument for a duplicate ID or invalid vectors
    /// (the index is then unchanged).
    void add(std::uint64_t id, std::span<const float> vectors);
    /// Adds or replaces; returns true if added.
    bool upsert(std::uint64_t id, std::span<const float> vectors);
    /// Many documents at once, on several threads (0: one per core); `counts` says how many
    /// vectors each has. All or nothing.
    void add_batch(std::span<const std::uint64_t> ids, std::span<const std::size_t> counts, std::span<const float> vectors,
                   std::size_t threads = 0);
    bool remove(std::uint64_t id);

    bool contains(std::uint64_t id) const;
    /// Documents, and their vectors together.
    std::size_t size() const;
    std::size_t vectors() const;
    /// A document's vectors, one after another, as HnswIndex::get_vector() gives them.
    std::optional<std::vector<float>> get(std::uint64_t id) const;
    std::vector<std::uint64_t> ids() const;  ///< ascending

    /// The k documents nearest to `query` (one or more vectors), nearest first, ties by ID.
    /// Of the options, these apply: predicate (on document IDs), among, strategy
    /// (ForceExact: every document is compared), deadline, cancel and stats. The others
    /// throw std::invalid_argument if set, rather than being ignored.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k, const SearchOptions& options = {},
                                     const MaxSimOptions& maxsim = {}) const;

    std::size_t dim() const { return tokens_->dim(); }
    Metric metric() const { return tokens_->metric(); }
    /// The index of all the vectors, to read (health, codec). Its IDs are internal.
    const HnswIndex& index() const { return *tokens_; }
    /// Upkeep of that index, for maintenance (these change no result a full comparison gives).
    UpkeepStats upkeep(const UpkeepOptions& upkeep_options = {}, const OperationOptions& options = {});
    RebuildStats rebuild(const RebuildOptions& rebuild_options = {}, const OperationOptions& options = {});

    void save(const std::string& path) const;
    void save(std::ostream& out) const;
    /// Throws FormatError for a damaged or foreign file.
    static std::unique_ptr<MultiVectorIndex> load(const std::string& path);
    static std::unique_ptr<MultiVectorIndex> load(std::istream& in);

    /// Reports searches and changes to `observer` from now on (null: to nobody); see observe.h.
    void observe(std::shared_ptr<Observer> observer, ObserveOptions options = {}) { observed_.set(std::move(observer), std::move(options)); }

private:
    friend class Collection;  // looks after the inner index (maintain())
    struct Row {
        std::uint64_t id = 0;
        std::uint32_t count = 0;  // vectors; 0: a free row
    };
    // A vector's ID in tokens_ is its document's row and its place in the document, so no
    // table is needed to find either from the other.
    static std::uint64_t token(std::size_t row, std::size_t i) { return std::uint64_t(row) << 16 | i; }
    std::size_t check(std::span<const float> vectors) const;
    std::size_t put(std::uint64_t id, std::span<const float> vectors, std::size_t count);
    void drop(std::size_t row);
    void append_tokens(std::size_t row, std::vector<std::uint64_t>& out) const;
    /// search(), unobserved.
    std::vector<SearchResult> search_now(std::span<const float> query, std::size_t k, const SearchOptions& options, const MaxSimOptions& maxsim) const;
    std::vector<SearchResult> compare(std::span<const float> query, std::span<const std::size_t> rows, std::size_t k, SearchStats& stats,
                                      const SearchOptions& options) const;

    std::unique_ptr<HnswIndex> tokens_;
    std::vector<Row> rows_;
    std::vector<std::size_t> free_;
    std::unordered_map<std::uint64_t, std::size_t> row_of_;
    detail::Observed observed_{"multivector"};
    mutable SharedMutex mutex_;
};

}  // namespace vecdb
