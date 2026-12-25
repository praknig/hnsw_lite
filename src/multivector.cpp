/**
 * @file multivector.cpp
 * @brief MultiVectorIndex: documents of many vectors, compared by MaxSim (see multivector.h).
 */
#include "multivector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "outer_lock.h"
#include "prepared_vector.h"
#include "serialize.h"

namespace vecdb {

namespace {

constexpr std::uint32_t kRows = persist::tag("MROW");
constexpr std::uint32_t kTokens = persist::tag("MTOK");
/// Vectors compared at a time: the matrix of distances stays small.
constexpr std::size_t kChunk = 4096;

std::size_t vectors_in(std::span<const float> v, std::size_t dim, const char* what) {
    if (v.empty() || v.size() % dim != 0)
        throw std::invalid_argument(std::string(what) + ": one or more vectors of " + std::to_string(dim) + " values each are required");
    return v.size() / dim;
}

}  // namespace

double maxsim_distance(std::span<const float> query, std::span<const float> document, std::size_t dim, Metric metric) {
    if (dim == 0) throw std::invalid_argument("maxsim_distance: dim must be at least 1");
    const std::size_t nq = vectors_in(query, dim, "maxsim_distance"), nd = vectors_in(document, dim, "maxsim_distance");
    const std::size_t inner = metric == Metric::Hamming ? packed_bits_dim(dim) : dim;
    std::vector<PreparedVector> docs;
    docs.reserve(nd);
    for (std::size_t i = 0; i < nd; ++i) {
        docs.emplace_back(inner);
        prepare_truncated(docs.back(), document.subspan(i * dim, dim), dim, metric);
    }
    const DistanceFn fn = get_distance(metric);
    PreparedVector q(inner);
    double sum = 0;
    for (std::size_t i = 0; i < nq; ++i) {
        prepare_truncated(q, query.subspan(i * dim, dim), dim, metric);
        float best = std::numeric_limits<float>::infinity();
        for (const PreparedVector& d : docs) best = std::min(best, index_distance(fn(q.data(), d.data(), q.stride()), metric == Metric::Cosine));
        sum += double(best);
    }
    return sum;
}

double maxsim(std::span<const float> query, std::span<const float> document, std::size_t dim) {
    const double d = maxsim_distance(query, document, dim, Metric::Cosine);
    return double(query.size() / dim) - d;
}

MultiVectorIndex::MultiVectorIndex(std::size_t dim, Metric metric, const HnswParams& params)
    : tokens_(std::make_unique<HnswIndex>(dim, metric, params)) {}

std::size_t MultiVectorIndex::check(std::span<const float> vectors) const {
    const std::size_t n = vectors_in(vectors, dim(), "MultiVectorIndex");
    if (n > kMaxVectors) throw std::invalid_argument("MultiVectorIndex: more than " + std::to_string(kMaxVectors) + " vectors in a document");
    return n;
}

void MultiVectorIndex::append_tokens(std::size_t row, std::vector<std::uint64_t>& out) const {
    for (std::size_t i = 0; i < rows_[row].count; ++i) out.push_back(token(row, i));
}

/// Stores a document in a free row, not yet in row_of_. All or nothing.
std::size_t MultiVectorIndex::put(std::uint64_t id, std::span<const float> vectors, std::size_t count) {
    std::vector<std::uint64_t> ids(count);
    const std::size_t row = free_.empty() ? rows_.size() : free_.back();
    for (std::size_t i = 0; i < count; ++i) ids[i] = token(row, i);
    reserve_one_more(rows_);
    free_.reserve(std::max(free_.capacity(), rows_.size() + 1));  // so that giving a row back cannot fail
    tokens_->add_batch(ids, vectors, 1);                           // the last step that can fail
    if (free_.empty()) rows_.emplace_back();
    else free_.pop_back();
    rows_[row] = Row{id, static_cast<std::uint32_t>(count)};
    return row;
}

/// Takes a document's vectors out and frees its row. Fails only before changing anything.
void MultiVectorIndex::drop(std::size_t row) {
    std::vector<std::uint64_t> ids;
    ids.reserve(rows_[row].count);
    append_tokens(row, ids);
    (void)tokens_->remove_batch(ids);
    rows_[row] = Row{};
    free_.push_back(row);  // reserved by put()
}

void MultiVectorIndex::add(std::uint64_t id, std::span<const float> vectors) {
    detail::Timed timed(observed_, "add");
    const auto lock = detail::write_lock(mutex_, this, "MultiVectorIndex");
    const std::size_t n = check(vectors);
    if (row_of_.count(id)) throw std::invalid_argument("MultiVectorIndex: duplicate id " + std::to_string(id));
    const auto it = row_of_.emplace(id, 0).first;
    try {
        it->second = put(id, vectors, n);
    } catch (...) {
        row_of_.erase(it);
        throw;
    }
}

bool MultiVectorIndex::upsert(std::uint64_t id, std::span<const float> vectors) {
    detail::Timed timed(observed_, "upsert");
    const auto lock = detail::write_lock(mutex_, this, "MultiVectorIndex");
    const std::size_t n = check(vectors);
    const auto [it, fresh] = row_of_.try_emplace(id, 0);
    std::size_t row = 0;
    try {
        row = put(id, vectors, n);
    } catch (...) {
        if (fresh) row_of_.erase(it);
        throw;
    }
    if (!fresh) {  // the new vectors are in: now the old ones go
        try {
            drop(it->second);
        } catch (...) {
            drop(row);  // GCOVR_EXCL_BR_LINE: could fail only by running out of memory twice in a row; the document is then as before, its new vectors unused
            throw;
        }
    }
    it->second = row;
    return fresh;
}

void MultiVectorIndex::add_batch(std::span<const std::uint64_t> ids, std::span<const std::size_t> counts, std::span<const float> vectors,
                                 std::size_t threads) {
    detail::Timed timed(observed_, "add_batch");
    timed.items = ids.size();
    const auto lock = detail::write_lock(mutex_, this, "MultiVectorIndex");
    if (counts.size() != ids.size()) throw std::invalid_argument("MultiVectorIndex::add_batch: one count per document is required");
    std::size_t total = 0;
    std::unordered_set<std::uint64_t> seen;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (counts[i] == 0 || counts[i] > kMaxVectors)
            throw std::invalid_argument("MultiVectorIndex::add_batch: a document needs 1 to " + std::to_string(kMaxVectors) + " vectors");
        total += counts[i];
        if (row_of_.count(ids[i]) || !seen.insert(ids[i]).second)
            throw std::invalid_argument("MultiVectorIndex::add_batch: duplicate id " + std::to_string(ids[i]));
    }
    if (vectors.size() / dim() != total || vectors.size() % dim() != 0)
        throw std::invalid_argument("MultiVectorIndex::add_batch: the vectors do not add up to the counts");
    if (ids.empty()) return;
    // Rows as put() would choose them, one document after another.
    const std::size_t reuse = std::min(ids.size(), free_.size());
    const auto row_for = [&](std::size_t i) { return i < reuse ? free_[free_.size() - 1 - i] : rows_.size() + (i - reuse); };
    std::vector<std::uint64_t> tokens;
    tokens.reserve(total);
    for (std::size_t i = 0; i < ids.size(); ++i)
        for (std::size_t j = 0; j < counts[i]; ++j) tokens.push_back(token(row_for(i), j));
    rows_.reserve(rows_.size() + ids.size() - reuse);
    free_.reserve(std::max(free_.capacity(), rows_.size() + ids.size() - reuse));
    std::size_t mapped = 0;
    try {
        for (; mapped < ids.size(); ++mapped) row_of_.emplace(ids[mapped], row_for(mapped));
        tokens_->add_batch(tokens, vectors, threads);  // the last step that can fail
    } catch (...) {
        for (std::size_t i = 0; i < mapped; ++i) row_of_.erase(ids[i]);
        throw;
    }
    rows_.resize(rows_.size() + ids.size() - reuse);  // reserved
    free_.resize(free_.size() - reuse);
    for (std::size_t i = 0; i < ids.size(); ++i) rows_[row_of_.find(ids[i])->second] = Row{ids[i], static_cast<std::uint32_t>(counts[i])};
}

bool MultiVectorIndex::remove(std::uint64_t id) {
    detail::Timed timed(observed_, "remove");
    const auto lock = detail::write_lock(mutex_, this, "MultiVectorIndex");
    const auto it = row_of_.find(id);
    if (it == row_of_.end()) return timed.none();
    drop(it->second);
    row_of_.erase(it);
    return true;
}

bool MultiVectorIndex::contains(std::uint64_t id) const {
    const auto lock = detail::read_lock(mutex_, this);
    return row_of_.count(id) != 0;
}

std::size_t MultiVectorIndex::size() const {
    const auto lock = detail::read_lock(mutex_, this);
    return row_of_.size();
}

std::size_t MultiVectorIndex::vectors() const {
    const auto lock = detail::read_lock(mutex_, this);
    return tokens_->size();
}

std::optional<std::vector<float>> MultiVectorIndex::get(std::uint64_t id) const {
    const auto lock = detail::read_lock(mutex_, this);
    const auto it = row_of_.find(id);
    if (it == row_of_.end()) return std::nullopt;
    std::vector<float> out;
    out.reserve(rows_[it->second].count * dim());
    for (std::size_t i = 0; i < rows_[it->second].count; ++i) {
        const std::vector<float> v = tokens_->get_vector(token(it->second, i)).value();
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

std::vector<std::uint64_t> MultiVectorIndex::ids() const {
    const auto lock = detail::read_lock(mutex_, this);
    std::vector<std::uint64_t> out;
    out.reserve(row_of_.size());
    for (const Row& r : rows_)
        if (r.count) out.push_back(r.id);
    std::sort(out.begin(), out.end());
    return out;
}

UpkeepStats MultiVectorIndex::upkeep(const UpkeepOptions& upkeep_options, const OperationOptions& options) {
    detail::Timed timed(observed_, "upkeep");
    const UpkeepStats st = tokens_->upkeep(upkeep_options, options);  // under the inner index's own lock: searches go on
    timed.items = st.nodes_repaired;
    return st;
}

RebuildStats MultiVectorIndex::rebuild(const RebuildOptions& rebuild_options, const OperationOptions& options) {
    detail::Timed timed(observed_, "rebuild");
    const RebuildStats st = tokens_->rebuild(rebuild_options, options);
    timed.items = st.kept;
    return st;
}

// ---------------------------------------------------------------- search

/// Compares the documents in `rows` with the query in full, and returns the k nearest.
std::vector<SearchResult> MultiVectorIndex::compare(std::span<const float> query, std::span<const std::size_t> rows, std::size_t k,
                                                    SearchStats& stats, const SearchOptions& options) const {
    const std::size_t nq = query.size() / dim();
    const auto closer = [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    };
    std::vector<SearchResult> found;
    std::vector<std::uint64_t> tokens;
    std::vector<std::size_t> first;  // where each document's vectors start in `tokens`
    std::vector<float> matrix;
    for (std::size_t from = 0; from < rows.size();) {
        if (stats.stopped_early || (options.cancel && options.cancel->load(std::memory_order_relaxed)) ||
            (options.deadline && std::chrono::steady_clock::now() >= *options.deadline)) {
            stats.stopped_early = true;
            break;
        }
        tokens.clear();
        first.clear();
        std::size_t to = from;
        while (to < rows.size() && (to == from || tokens.size() + rows_[rows[to]].count <= kChunk)) {
            first.push_back(tokens.size());
            append_tokens(rows[to++], tokens);
        }
        first.push_back(tokens.size());
        matrix.resize(nq * tokens.size());
        tokens_->distances(query, tokens, matrix);
        stats.distance_computations += matrix.size();
        for (std::size_t r = from; r < to; ++r) {
            double sum = 0;
            for (std::size_t q = 0; q < nq; ++q) {
                const float* d = matrix.data() + q * tokens.size();
                sum += double(*std::min_element(d + first[r - from], d + first[r - from + 1]));
            }
            constexpr double kMax = double(std::numeric_limits<float>::max());
            found.push_back({rows_[rows[r]].id, static_cast<float>(std::clamp(sum, -kMax, kMax))});
        }
        if (found.size() > 4 * std::min(k, found.size() / 2 + 1) + 1024) {  // keep only what can matter
            std::nth_element(found.begin(), found.begin() + std::ptrdiff_t(k), found.end(), closer);
            found.resize(k);
        }
        from = to;
    }
    const std::size_t n = std::min(k, found.size());
    std::partial_sort(found.begin(), found.begin() + std::ptrdiff_t(n), found.end(), closer);
    found.resize(n);
    return found;
}

std::vector<SearchResult> MultiVectorIndex::search(std::span<const float> query, std::size_t k, const SearchOptions& options,
                                                   const MaxSimOptions& maxsim) const {
    return detail::observed_search(observed_, k, options, [&](const SearchOptions& o) { return search_now(query, k, o, maxsim); });
}

std::vector<SearchResult> MultiVectorIndex::search_now(std::span<const float> query, std::size_t k, const SearchOptions& options,
                                                       const MaxSimOptions& maxsim) const {
    if (options.filter || options.planner || options.probes || options.target_recall || options.modifiers || options.diversity)
        throw std::invalid_argument("MultiVectorIndex::search: of the options, only predicate, among, strategy, deadline, cancel and stats apply");
    const auto lock = detail::read_lock(mutex_, this);
    const detail::Searching here(this);
    const std::size_t nq = vectors_in(query, dim(), "MultiVectorIndex::search");
    tokens_->distances(query, {}, {});  // the query's values checked, even if there is nothing to compare
    SearchStats stats;
    struct Report {
        const SearchOptions& options;
        SearchStats& stats;
        ~Report() {
            if (options.stats) *options.stats = stats;
        }
    } report{options, stats};
    if (k == 0 || row_of_.empty()) return {};
    k = std::min(k, row_of_.size());
    stats.strategy = Strategy::ForceExact;
    stats.reason = options.strategy == Strategy::Auto && !options.among ? PlanReason::NoFilter : PlanReason::Forced;
    std::vector<std::size_t> rows;
    const auto wanted = [&](std::size_t r) { return rows_[r].count != 0 && (!options.predicate || options.predicate(rows_[r].id)); };
    if (options.among) {
        for (const std::uint64_t id : *options.among)
            if (const auto it = row_of_.find(id); it != row_of_.end()) rows.push_back(it->second);
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        std::erase_if(rows, [&](std::size_t r) { return !wanted(r); });
        return compare(query, rows, k, stats, options);
    }
    const auto everything = [&] {
        rows.clear();
        for (std::size_t r = 0; r < rows_.size(); ++r)
            if (wanted(r)) rows.push_back(r);
        stats.strategy = Strategy::ForceExact;
        return compare(query, rows, k, stats, options);
    };
    const std::size_t stored = tokens_->size();
    const std::size_t rescore = std::max(k, maxsim.rescore ? maxsim.rescore : std::max<std::size_t>(saturating_mul(16, k), 256));
    std::size_t per_vector = maxsim.per_vector ? maxsim.per_vector : std::max<std::size_t>(saturating_mul(8, k), 128);
    // Looking up costs some distances for each link of each step; comparing everything costs
    // every stored vector. (Both once per query vector.)
    const double lookup = double(std::max(per_vector, maxsim.ef)) * double(tokens_->params().M) + double(rescore) * double(stored) / double(row_of_.size());
    if (options.strategy == Strategy::ForceExact || (options.strategy == Strategy::Auto && lookup >= double(stored))) return everything();
    struct Found {
        double sum = 0;            // of the distances found, one per query vector
        std::uint32_t hits = 0;    // query vectors that found this document
        std::uint32_t last = ~0u;  // the last of them (its first hit is its nearest)
    };
    // The predicate is asked once per document, not once per vector.
    std::unordered_map<std::size_t, bool> asked;
    SearchOptions lookups;
    lookups.deadline = options.deadline;
    lookups.cancel = options.cancel;
    if (options.predicate)
        lookups.predicate = [&](std::uint64_t t) {
            const std::size_t r = static_cast<std::size_t>(t >> 16);
            if (const auto it = asked.find(r); it != asked.end()) return it->second;
            const bool yes = options.predicate(rows_[r].id);
            asked.emplace(r, yes);
            return yes;
        };
    while (true) {
        std::unordered_map<std::size_t, Found> found;
        double missing = 0;  // what a query vector that did not find a document adds at least: the farthest it did find
        bool all = true;     // every vector there is (or that the predicate accepts) was found
        for (std::size_t q = 0; q < nq && !stats.stopped_early; ++q) {
            SearchStats st;
            lookups.stats = &st;
            const auto hits = tokens_->search(query.subspan(q * dim(), dim()), per_vector, std::max(per_vector, maxsim.ef), lookups);
            stats.distance_computations += st.distance_computations;
            stats.nodes_visited += st.nodes_visited;
            stats.stopped_early = stats.stopped_early || st.stopped_early;
            all = all && hits.size() < per_vector;
            if (hits.empty()) continue;
            const double farthest = double(hits.back().distance);
            missing += farthest;
            for (const SearchResult& h : hits) {
                Found& f = found[static_cast<std::size_t>(h.id >> 16)];
                if (f.last == q) continue;
                f.last = static_cast<std::uint32_t>(q);
                f.sum += double(h.distance) - farthest;
                ++f.hits;
            }
        }
        if (found.size() < k && !all && !stats.stopped_early) {  // a few long documents hold everything found: look further
            per_vector = saturating_mul(per_vector, 4);
            if (per_vector >= stored / 2) return everything();
            continue;
        }
        stats.strategy = Strategy::ForceGraph;
        stats.ef = std::max(per_vector, maxsim.ef);
        std::vector<std::pair<double, std::size_t>> order;
        order.reserve(found.size());
        for (const auto& [row, f] : found) order.push_back({f.sum + missing, row});
        const std::size_t n = std::min(rescore, order.size());
        std::partial_sort(order.begin(), order.begin() + std::ptrdiff_t(n), order.end());
        for (std::size_t i = 0; i < n; ++i) rows.push_back(order[i].second);
        const bool stopped = std::exchange(stats.stopped_early, false);  // out of time: what was found is still compared,
        SearchOptions compare_options = options;                         // or there would be nothing to return
        if (stopped) {
            compare_options.deadline.reset();
            compare_options.cancel = nullptr;
            rows.resize(std::min(rows.size(), k));
        }
        auto out = compare(query, rows, k, stats, compare_options);
        stats.stopped_early = stats.stopped_early || stopped;
        return out;
    }
}

// ---------------------------------------------------------------- persistence

void MultiVectorIndex::save(std::ostream& out) const {
    const auto lock = detail::read_lock(mutex_, this);
    persist::StreamErrorsThrow errors(out);
    persist::write_header(out, persist::IndexKind::MultiVector);
    persist::write_section(out, kRows, [&](persist::Writer& w) {
        w.put<std::uint64_t>(rows_.size());
        for (const Row& r : rows_) {
            w.put<std::uint64_t>(r.id);
            w.put<std::uint32_t>(r.count);
        }
        w.put<std::uint64_t>(free_.size());  // in order: rows are reused exactly as before
        for (const std::size_t r : free_) w.put<std::uint64_t>(r);
    });
    std::ostringstream tokens;
    tokens_->save(tokens);
    const std::string bytes = std::move(tokens).str();
    persist::write_section(out, kTokens, [&](persist::Writer& w) { w.put_blob(bytes); });
}

void MultiVectorIndex::save(const std::string& path) const {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot create " + tmp);
        try {
            save(out);
        } catch (...) {  // GCOVR_EXCL_START: needs a stream failing mid-write
            out.close();
            std::remove(tmp.c_str());
            throw;
        }  // GCOVR_EXCL_STOP
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {  // GCOVR_EXCL_START: a rename onto an existing file fails on some systems
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp, path);
    }  // GCOVR_EXCL_STOP
}

std::unique_ptr<MultiVectorIndex> MultiVectorIndex::load(std::istream& in) {
    persist::Reader r(in);
    r.read_header(persist::IndexKind::MultiVector);
    r.begin_section(kRows, "documents");
    const std::uint64_t n = r.get_count(12, "documents");
    std::vector<Row> rows;
    rows.reserve(n);
    std::unordered_map<std::uint64_t, std::size_t> row_of;
    std::uint64_t total = 0, unused = 0;
    for (std::uint64_t i = 0; i < n; ++i) {
        Row row;
        row.id = r.get<std::uint64_t>();
        row.count = r.get<std::uint32_t>();
        if (row.count > kMaxVectors) throw FormatError("multivector index: too many vectors in a document");
        if (row.count && !row_of.emplace(row.id, static_cast<std::size_t>(i)).second) throw FormatError("multivector index: duplicate id");
        total += row.count;
        unused += row.count == 0;
        rows.push_back(row);
    }
    const std::uint64_t nf = r.get_count(8, "free rows");
    if (nf != unused) throw FormatError("multivector index: free rows do not match");
    std::vector<std::size_t> free;
    free.reserve(rows.size());
    std::vector<std::uint8_t> seen(rows.size(), 0);
    for (std::uint64_t i = 0; i < nf; ++i) {
        const std::uint64_t row = r.get<std::uint64_t>();
        if (row >= rows.size() || rows[static_cast<std::size_t>(row)].count || seen[static_cast<std::size_t>(row)]) throw FormatError("multivector index: invalid free row");
        seen[static_cast<std::size_t>(row)] = 1;
        free.push_back(static_cast<std::size_t>(row));
    }
    r.end_section();
    r.begin_section(kTokens, "vectors");
    const std::string bytes = r.get_blob();
    r.end_section();
    r.expect_end_of_file();
    std::istringstream tokens(bytes);
    auto inner = HnswIndex::load(tokens);
    if (inner->size() != total) throw FormatError("multivector index: the vectors do not match the documents");
    for (std::size_t row = 0; row < rows.size(); ++row)
        for (std::size_t i = 0; i < rows[row].count; ++i)
            if (!inner->contains(token(row, i))) throw FormatError("multivector index: a document lacks a vector");
    auto index = std::make_unique<MultiVectorIndex>(1, Metric::L2);
    index->tokens_ = std::move(inner);
    index->rows_ = std::move(rows);
    index->free_ = std::move(free);
    index->row_of_ = std::move(row_of);
    return index;
}

std::unique_ptr<MultiVectorIndex> MultiVectorIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return load(in);
}

}  // namespace vecdb
