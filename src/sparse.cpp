/**
 * @file sparse.cpp
 * @brief Sparse vectors, the inverted index, BM25 and fusion; see sparse.h.
 *
 * Removal is lazy: a removed document leaves its posting entries in place
 * (searches skip dead slots) until dead entries outnumber live ones, when the
 * posting lists are rebuilt and slots renumbered. Document frequencies are kept
 * exact at every step.
 */
#include "common.h"
#include "text_analysis.h"
#include "scoring.h"
#include "wal_ops.h"
#include "sparse.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

#include "serialize.h"

namespace vecdb {

namespace {

constexpr std::uint32_t kDocs = persist::tag("SDOC");
constexpr std::uint32_t kMeta = persist::tag("SMET");

}  // namespace

double sparse_dot(const SparseVector& a, const SparseVector& b) {
    std::unordered_map<std::uint32_t, float> small;
    const SparseVector& s = a.size() <= b.size() ? a : b;
    const SparseVector& l = a.size() <= b.size() ? b : a;
    for (std::size_t i = 0; i < s.size(); ++i) small[s.indices[i]] += s.values[i];
    double dot = 0;
    for (std::size_t i = 0; i < l.size(); ++i)
        if (const auto it = small.find(l.indices[i]); it != small.end()) dot += double(it->second) * l.values[i];
    return dot;
}

// ---------------------------------------------------------------- SparseIndex

SparseIndex::SparseIndex(Schema schema) : metadata_(std::move(schema)) {}

SparseVector SparseIndex::normalized(const SparseVector& v) {
    if (v.indices.size() != v.values.size()) throw std::invalid_argument("sparse vector: indices and values differ in length");
    std::vector<std::size_t> order(v.size());
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return v.indices[x] < v.indices[y]; });
    SparseVector out;
    out.indices.reserve(v.size());
    out.values.reserve(v.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        const std::size_t j = order[i];
        if (!std::isfinite(v.values[j])) throw std::invalid_argument("sparse vector: weight is NaN or infinite");
        if (i > 0 && v.indices[j] == v.indices[order[i - 1]]) throw std::invalid_argument("sparse vector: repeated term");
        if (v.values[j] == 0.0f) continue;
        out.indices.push_back(v.indices[j]);
        out.values.push_back(v.values[j]);
    }
    return out;
}

void SparseIndex::insert_unlocked(std::uint64_t id, SparseVector v, const Metadata* metadata, bool keep_metadata) {
    // keep_metadata: a replacement keeping the old row (update without metadata).
    const auto old = slot_of_.find(id);
    const bool replacing = old != slot_of_.end();
    Metadata kept;
    if (keep_metadata && replacing) kept = metadata_.read(old->second);
    const Metadata& md = metadata ? *metadata : kept;
    metadata_.validate(md);
    if (id_of_.size() >= std::size_t(kEmpty)) throw std::length_error("sparse index: too many slots (compact it)");  // GCOVR_EXCL_LINE: 4 billion slots
    const NodeId slot = static_cast<NodeId>(id_of_.size());
    // Every allocation first: once the metadata is written, nothing can fail.
    reserve_one_more(id_of_);
    reserve_one_more(live_);
    reserve_one_more(docs_);
    for (const std::uint32_t t : v.indices) {
        Posting& p = postings_[t];
        p.reserve_one();
        df_.try_emplace(t, 0);  // incremented below without allocating
    }
    auto unreserve = [&]() noexcept {  // drop the counts created above if this fails
        for (const std::uint32_t t : v.indices)
            if (const auto d = df_.find(t); d != df_.end() && d->second == 0) df_.erase(d);
    };
    std::optional<MetadataStore::WriteUndo> undo;
    std::unordered_map<std::uint64_t, NodeId>::iterator at;
    try {
        undo = metadata_.write(slot, md);
        at = replacing ? old : slot_of_.try_emplace(id, slot).first;
    } catch (...) {
        if (undo) metadata_.undo_write(slot, *undo);
        unreserve();
        throw;
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        postings_[v.indices[i]].append(slot, v.values[i]);
        ++df_[v.indices[i]];
    }
    posting_entries_ += v.size();
    if (replacing) {  // retire the old version (its terms are counted down after the new ones are in)
        const NodeId was = at->second;
        for (const std::uint32_t t : docs_[was].indices)
            if (--df_[t] == 0) df_.erase(t);
        dead_entries_ += docs_[was].size();
        docs_[was] = {};
        live_[was] = 0;
        metadata_.clear(was);
        --live_count_;
    }
    at->second = slot;
    id_of_.push_back(id);
    live_.push_back(1);
    docs_.push_back(std::move(v));
    ++live_count_;
}

void SparseIndex::add(std::uint64_t id, const SparseVector& vector, const Metadata& metadata) {
    detail::Timed timed(observed_, "add");
    SparseVector v = normalized(vector);
    const auto guard = lock_.write("add");
    if (slot_of_.count(id)) throw std::invalid_argument("duplicate id " + std::to_string(id));
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSparseWrite, [&] { return walop::encode_sparse_write(walop::kSparseAdd, id, v, &metadata); }));
    insert_unlocked(id, std::move(v), &metadata, false);
}

bool SparseIndex::remove_unlocked(std::uint64_t id) {
    const auto it = slot_of_.find(id);
    if (it == slot_of_.end()) return false;
    const NodeId slot = it->second;
    for (const std::uint32_t t : docs_[slot].indices)
        if (--df_[t] == 0) df_.erase(t);
    dead_entries_ += docs_[slot].size();
    docs_[slot] = {};
    live_[slot] = 0;
    metadata_.clear(slot);
    slot_of_.erase(it);
    --live_count_;
    return true;
}

bool SparseIndex::remove(std::uint64_t id) {
    detail::Timed timed(observed_, "remove");
    const auto guard = lock_.write("remove");
    if (!slot_of_.count(id)) return timed.none();
    const ChangeLog::Scope logged(log_, log_.begin(walop::kRemove, [&] { return walop::encode_ids(std::span<const std::uint64_t>(&id, 1)); }));
    const bool removed = remove_unlocked(id);
    maybe_compact();
    return removed;
}

std::size_t SparseIndex::remove_batch(std::span<const std::uint64_t> ids) {
    detail::Timed timed(observed_, "remove_batch");
    const auto guard = lock_.write("remove_batch");
    const ChangeLog::Scope logged(log_, log_.begin(walop::kRemoveBatch, [&] { return walop::encode_ids(ids); }));
    std::size_t n = 0;
    {
        const MetadataStore::BulkRemoval bulk(metadata_, ids.size());  // posting lists rebuilt before compaction moves rows
        for (const std::uint64_t id : ids) n += remove_unlocked(id);
    }
    maybe_compact();
    return timed.items = n;
}

std::size_t SparseIndex::remove_where(const Filter& filter) {
    detail::Timed timed(observed_, "remove_where");
    const auto guard = lock_.write("remove_where");
    const CompiledFilter compiled(filter, metadata_);
    std::vector<std::uint64_t> ids;
    for (NodeId n = 0; n < id_of_.size(); ++n)
        if (live_[n] && compiled.matches(n)) ids.push_back(id_of_[n]);
    if (ids.empty()) return timed.items = 0;
    // Logged resolved, as IDs: replay never depends on evaluating the filter again.
    const ChangeLog::Scope logged(log_, log_.begin(walop::kRemoveBatch, [&] { return walop::encode_ids(ids); }));
    {
        const MetadataStore::BulkRemoval bulk(metadata_, ids.size());
        for (const std::uint64_t id : ids) (void)remove_unlocked(id);
    }
    maybe_compact();
    return timed.items = ids.size();
}

bool SparseIndex::update(std::uint64_t id, const SparseVector& vector) {
    detail::Timed timed(observed_, "update");
    SparseVector v = normalized(vector);
    const auto guard = lock_.write("update");
    if (!slot_of_.count(id)) return timed.none();
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSparseWrite, [&] { return walop::encode_sparse_write(walop::kSparseUpdate, id, v, nullptr); }));
    insert_unlocked(id, std::move(v), nullptr, true);
    maybe_compact();
    return true;
}

bool SparseIndex::update(std::uint64_t id, const SparseVector& vector, const Metadata& metadata) {
    detail::Timed timed(observed_, "update");
    SparseVector v = normalized(vector);
    const auto guard = lock_.write("update");
    if (!slot_of_.count(id)) return timed.none();
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSparseWrite, [&] { return walop::encode_sparse_write(walop::kSparseUpdate, id, v, &metadata); }));
    insert_unlocked(id, std::move(v), &metadata, false);
    maybe_compact();
    return true;
}

bool SparseIndex::upsert(std::uint64_t id, const SparseVector& vector) {
    detail::Timed timed(observed_, "upsert");
    SparseVector v = normalized(vector);
    const auto guard = lock_.write("upsert");
    const bool added = !slot_of_.count(id);
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSparseWrite, [&] { return walop::encode_sparse_write(walop::kSparseUpsert, id, v, nullptr); }));
    insert_unlocked(id, std::move(v), nullptr, true);
    maybe_compact();
    return added;
}

bool SparseIndex::upsert(std::uint64_t id, const SparseVector& vector, const Metadata& metadata) {
    detail::Timed timed(observed_, "upsert");
    SparseVector v = normalized(vector);
    const auto guard = lock_.write("upsert");
    const bool added = !slot_of_.count(id);
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSparseWrite, [&] { return walop::encode_sparse_write(walop::kSparseUpsert, id, v, &metadata); }));
    insert_unlocked(id, std::move(v), &metadata, false);
    maybe_compact();
    return added;
}

bool SparseIndex::set_metadata(std::uint64_t id, const Metadata& metadata) {
    detail::Timed timed(observed_, "set_metadata");
    const auto guard = lock_.write("set_metadata");
    const auto it = slot_of_.find(id);
    if (it == slot_of_.end()) return timed.none();
    const auto payload = [&] { return walop::encode_set_metadata(std::span<const std::uint64_t>(&id, 1), metadata); };
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSetMetadata, payload));
    metadata_.update(it->second, metadata);
    return true;
}

bool SparseIndex::contains(std::uint64_t id) const {
    const auto guard = lock_.read();
    return slot_of_.count(id) != 0;
}

std::size_t SparseIndex::size() const {
    const auto guard = lock_.read();
    return live_count_;
}

std::optional<SparseVector> SparseIndex::get_vector(std::uint64_t id) const {
    const auto guard = lock_.read();
    const auto it = slot_of_.find(id);
    if (it == slot_of_.end()) return std::nullopt;
    return docs_[it->second];
}

std::optional<Metadata> SparseIndex::get_metadata(std::uint64_t id) const {
    const auto guard = lock_.read();
    const auto it = slot_of_.find(id);
    if (it == slot_of_.end()) return std::nullopt;
    return metadata_.read(it->second);
}

std::vector<SparseRecord> SparseIndex::records() const {
    const auto guard = lock_.read();
    std::vector<SparseRecord> out;
    out.reserve(live_count_);
    for (NodeId n = 0; n < id_of_.size(); ++n)
        if (live_[n]) out.push_back({id_of_[n], docs_[n], metadata_.read(n)});
    std::sort(out.begin(), out.end(), [](const SparseRecord& a, const SparseRecord& b) { return a.id < b.id; });
    return out;
}

std::size_t SparseIndex::document_frequency(std::uint32_t term) const {
    const auto guard = lock_.read();
    const auto it = df_.find(term);
    return it == df_.end() ? 0 : it->second;
}

std::size_t SparseIndex::terms() const {
    const auto guard = lock_.read();
    return df_.size();
}

std::size_t SparseIndex::postings() const {
    const auto guard = lock_.read();
    return posting_entries_;
}

std::size_t SparseIndex::dead_postings() const {
    const auto guard = lock_.read();
    return dead_entries_;
}

Schema SparseIndex::schema() const {
    const auto guard = lock_.read();
    return metadata_.current_schema();
}

std::vector<std::string> SparseIndex::payload_indexes() const {
    const auto guard = lock_.read();
    return metadata_.indexed_fields();
}

std::size_t SparseIndex::slots() const {
    const auto guard = lock_.read();
    return id_of_.size();
}

/// A place in one query term's posting list.
struct SparseIndex::Cursor {
    static constexpr NodeId kEnd = kEmpty;  // after the last entry: larger than every slot
    const Posting* list;
    float weight;
    std::size_t order;     // of the term in the query: sums are made in that order
    double bound;          // the most this list can add to a document (0 if it can only subtract)
    std::size_t at = 0, block = 0;
    NodeId slot = 0;

    Cursor(const Posting& p, float w, std::size_t i) : list(&p), weight(w), order(i), bound(most(p.all)), slot(p.slots.front()) {}
    double most(const Posting::Bounds& b) const { return std::max(0.0, double(weight) * double(weight > 0 ? b.most : b.least)); }
    void next() { slot = ++at < list->slots.size() ? list->slots[at] : kEnd; }
    /// Moves `block` (not the position) to the block where `to` would be. False: past the end.
    bool look(NodeId to) {
        const std::size_t n = list->slots.size();
        block = std::max(block, at / Posting::kBlock);
        while (block < list->blocks.size() && list->slots[std::min(n, (block + 1) * Posting::kBlock) - 1] < to) ++block;
        return block < list->blocks.size();
    }
    NodeId block_last() const { return list->slots[std::min(list->slots.size(), (block + 1) * Posting::kBlock) - 1]; }
    /// Moves to the first entry not before `to`.
    void seek(NodeId to) {
        if (slot >= to) return;
        if (!look(to)) {
            at = list->slots.size();
            slot = kEnd;
            return;
        }
        const auto begin = list->slots.begin();
        const auto from = begin + std::ptrdiff_t(std::max(at, block * Posting::kBlock));
        const auto end = begin + std::ptrdiff_t(std::min(list->slots.size(), (block + 1) * Posting::kBlock));
        at = std::size_t(std::lower_bound(from, end, to) - begin);
        slot = list->slots[at];
    }
};

// Block-Max WAND (Ding and Suel, SIGIR 2011). The terms' lists are read side by side, each
// at its next document, in the order of those documents. The first document that the lists
// up to it could together lift to the k-th best score is the next candidate; the same test
// with the bounds of the blocks it would be in, much tighter, often rules out every
// document up to the end of the nearest block, unread. A candidate that remains is scored
// in full, its terms in the query's order: the sum an exhaustive search makes, bit for bit.
template <class Accept>
std::optional<std::vector<SearchResult>> SparseIndex::skip_search(const SparseVector& q, std::size_t k, const Accept& accept,
                                                                  const SearchOptions& options, SearchStats& stats,
                                                                  std::size_t entries) const {
    std::vector<Cursor> cursors;
    cursors.reserve(q.size());
    double slack = 0;  // what rounding can add to a sum in float, generously
    for (std::size_t i = 0; i < q.size(); ++i)
        if (const auto it = postings_.find(q.indices[i]); it != postings_.end() && !it->second.slots.empty()) {
            cursors.emplace_back(it->second, q.values[i], i);
            slack += std::fabs(double(q.values[i])) * std::max(std::fabs(double(it->second.all.most)), std::fabs(double(it->second.all.least)));
        }
    slack = slack * 2.4e-7 * double(q.size() + 2) + 1e-44 * double(q.size() + 2);  // the latter: products too small for float
    const auto better = [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    };
    std::vector<SearchResult> best;  // a heap, the worst on top
    best.reserve(std::min(k, live_count_) + 1);
    std::vector<Cursor*> order;
    for (Cursor& c : cursors) order.push_back(&c);
    const auto by_slot = [](const Cursor* a, const Cursor* b) { return a->slot < b->slot; };
    std::sort(order.begin(), order.end(), by_slot);
    const auto settle = [&](std::size_t moved) {  // the first `moved` have moved on: back in order
        for (std::size_t i = moved; i-- > 0;)
            for (std::size_t j = i; j + 1 < order.size() && order[j + 1]->slot < order[j]->slot; ++j) std::swap(order[j], order[j + 1]);
        while (!order.empty() && order.back()->slot == Cursor::kEnd) order.pop_back();
    };
    // A score that k documents are known to reach, so that skipping can start at once: the
    // k-th largest contribution of one term, where no term can take anything away. Read off
    // the shorter lists only. (Not with a predicate: it is asked only about candidates.)
    double floor = -1.0;
    const bool only_adds = std::all_of(cursors.begin(), cursors.end(), [](const Cursor& c) { return c.weight > 0 ? c.list->all.least >= 0 : c.list->all.most <= 0; });
    if (only_adds && !options.predicate) {
        std::vector<double> parts_of;
        for (const Cursor& c : cursors) {
            const std::size_t n = c.list->slots.size();
            if (n < k || n > 8192 || c.bound <= floor) continue;
            parts_of.clear();
            for (std::size_t j = 0; j < n; ++j)
                if (live_[c.list->slots[j]] && accept(c.list->slots[j])) parts_of.push_back(double(c.weight) * double(c.list->weights[j]));
            if (parts_of.size() < k) continue;
            std::nth_element(parts_of.begin(), parts_of.begin() + std::ptrdiff_t(k - 1), parts_of.end(), std::greater<>{});
            floor = std::max(floor, parts_of[k - 1]);
        }
    }
    std::vector<std::pair<std::size_t, float>> parts;
    double checked_at = 0;
    int slow = 0;
    for (std::size_t steps = 0; !order.empty(); ++steps) {
        if ((steps & 255) == 0 && ((options.deadline && std::chrono::steady_clock::now() >= *options.deadline) ||
                                   (options.cancel && options.cancel->load()))) {
            stats.stopped_early = true;
            break;
        }
        if (entries != 0 && (steps & 255) == 255) {
            // A step costs as much as reading some 4 entries. At the pace of the last 256,
            // will the rest take more than reading everything? Once is chance (and the first
            // steps, while the best k fill up, are the slowest): three times in a row it is not.
            const double now = double(order.front()->slot), size = double(id_of_.size());
            const double pace = std::max(1.0, now - checked_at) / 256.0;  // documents a step
            slow = (size - now) / pace * 4.0 > double(entries) ? slow + 1 : 0;
            if (slow == 3) return std::nullopt;
            checked_at = now;
        }
        const bool full = best.size() >= k, bounded = full || floor >= 0;
        // A score at least this may still enter (the floor is of exact products: rounding counts twice).
        const double needed = std::max(full ? -double(best.front().distance) - slack : -std::numeric_limits<double>::infinity(),
                                       floor >= 0 ? floor - 2 * slack : -std::numeric_limits<double>::infinity());
        std::size_t pivot = 0;
        if (bounded) {
            double sum = 0;
            while (pivot < order.size() && (sum += order[pivot]->bound) < needed) ++pivot;
            if (pivot == order.size()) break;  // no document left can enter
        }
        const NodeId candidate = order[pivot]->slot;
        while (pivot + 1 < order.size() && order[pivot + 1]->slot == candidate) ++pivot;
        if (bounded) {
            double sum = 0;
            for (std::size_t i = 0; i <= pivot; ++i)
                if (order[i]->look(candidate)) sum += order[i]->most(order[i]->list->blocks[order[i]->block]);
            if (sum < needed) {  // nothing up to the end of the nearest block, or the next list's document
                NodeId to = pivot + 1 < order.size() ? order[pivot + 1]->slot : Cursor::kEnd;
                for (std::size_t i = 0; i <= pivot; ++i)
                    if (order[i]->look(candidate)) to = std::min(to, order[i]->block_last() + 1);
                for (std::size_t i = 0; i <= pivot; ++i) order[i]->seek(to);
                settle(pivot + 1);
                continue;
            }
        }
        if (order.front()->slot != candidate) {  // bring the lists before it up to it
            std::size_t behind = 0;
            while (order[behind]->slot != candidate) order[behind++]->seek(candidate);
            settle(behind);
            continue;
        }
        std::size_t here = 0;
        while (here < order.size() && order[here]->slot == candidate) ++here;
        if (live_[candidate]) {
            parts.clear();
            for (std::size_t i = 0; i < here; ++i) parts.push_back({order[i]->order, order[i]->weight * order[i]->list->weights[order[i]->at]});
            std::sort(parts.begin(), parts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            float score = 0.0f;
            for (const auto& [i, x] : parts) score += x;
            ++stats.nodes_visited;
            stats.distance_computations += here;
            const SearchResult r{id_of_[candidate], -score};
            if ((!full || better(r, best.front())) && accept(candidate)) {
                best.push_back(r);
                std::push_heap(best.begin(), best.end(), better);
                if (best.size() > k) {
                    std::pop_heap(best.begin(), best.end(), better);
                    best.pop_back();
                }
            }
        }
        for (std::size_t i = 0; i < here; ++i) order[i]->next();
        settle(here);
    }
    std::sort_heap(best.begin(), best.end(), better);
    return best;
}

std::vector<SearchResult> SparseIndex::search(const SparseVector& query, std::size_t k, const SearchOptions& options) const {
    return detail::observed_search(observed_, k, options, [&](const SearchOptions& o) { return search_now(query, k, o); }, false);
}

std::vector<SearchResult> SparseIndex::search_now(const SparseVector& query, std::size_t k, const SearchOptions& options) const {
    if (options.diversity) throw std::invalid_argument("SearchOptions::diversity: dense indexes only (it compares the documents' vectors)");
    if (options.modifiers && !options.modifiers->empty()) {  // opt-in: base score is the dot product
        const ScoreModifiers& m = *options.modifiers;
        m.validate();
        SearchOptions plain = options;
        plain.modifiers.reset();
        return rescored(search(query, m.pool_for(k), plain), k, m, [&](std::uint64_t id) { return get_metadata(id); },
                        [](float d) { return -double(d); });
    }
    const SparseVector q = normalized(query);
    const auto guard = lock_.read();
    std::optional<CompiledFilter> compiled;
    if (options.filter) compiled.emplace(*options.filter, metadata_);
    if (options.stats) *options.stats = {};
    if (k == 0 || q.empty() || live_count_ == 0) return {};
    if (options.among) {  // only these documents: each scored directly, the same sum as below
        std::vector<NodeId> slots;
        for (const std::uint64_t id : *options.among)
            if (const auto it = slot_of_.find(id); it != slot_of_.end() && live_[it->second]) slots.push_back(it->second);
        std::sort(slots.begin(), slots.end());
        slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
        std::vector<SearchResult> found;
        std::size_t visited = 0;
        for (const NodeId s : slots) {
            const SparseVector& d = docs_[s];
            float score = 0.0f;  // in query order, in float: bit for bit the posting lists' sum below
            bool shared = false;
            for (std::size_t i = 0, j = 0; i < q.size(); ++i) {
                while (j < d.size() && d.indices[j] < q.indices[i]) ++j;
                if (j < d.size() && d.indices[j] == q.indices[i]) {
                    score += q.values[i] * d.values[j];
                    shared = true;
                }
            }
            visited += d.size();
            if (!shared) continue;  // as below: only documents sharing a term with the query
            if (compiled && !compiled->matches(s)) continue;
            if (options.predicate && !options.predicate(id_of_[s])) continue;
            found.push_back({id_of_[s], -score});
        }
        const auto better = [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
        };
        const std::size_t n = std::min(k, found.size());
        std::partial_sort(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(n), found.end(), better);
        found.resize(n);
        if (options.stats) {
            options.stats->nodes_visited = slots.size();
            options.stats->distance_computations = visited;
        }
        return found;
    }
    const auto accept = [&](NodeId s) { return (!compiled || compiled->matches(s)) && (!options.predicate || options.predicate(id_of_[s])); };
    if (options.strategy != Strategy::ForceExact) {
        std::size_t entries = 0;
        double magnitude = 0;  // no partial sum can exceed it
        for (std::size_t i = 0; i < q.size(); ++i)
            if (const auto it = postings_.find(q.indices[i]); it != postings_.end()) {
                entries += it->second.slots.size();
                magnitude += std::fabs(double(q.values[i])) * std::max(std::fabs(double(it->second.all.most)), std::fabs(double(it->second.all.least)));
            }
        // Skipping pays for a few results out of long lists. Scores near float's limit could
        // overflow, and infinities have no order to skip by: read in full.
        const bool automatic = options.strategy == Strategy::Auto;
        if ((!automatic || (entries >= 8192 && k <= entries / 2048 && q.size() <= 12)) && magnitude < 1e38) {
            SearchStats st;
            auto found = skip_search(q, k, accept, options, st, automatic ? entries : 0);
            if (found) {
                if (options.stats) *options.stats = st;
                return std::move(*found);
            }
        }
    }
    // Accumulate the products of the query's terms over their posting lists, in
    // per-thread buffers reused across searches: only the slots touched are reset,
    // so a search costs its posting lists, not the index size. A search nested in
    // a predicate on the same thread gets buffers of its own.
    struct Buffers {
        std::vector<float> score;
        std::vector<std::uint8_t> seen;
        std::vector<NodeId> touched;
        bool busy = false;
    };
    thread_local Buffers shared;
    Buffers own;
    Buffers& buf = shared.busy ? own : shared;
    if (buf.score.size() < id_of_.size()) {
        buf.score.resize(id_of_.size(), 0.0f);
        buf.seen.resize(id_of_.size(), 0);
    }
    buf.touched.clear();
    buf.busy = true;
    struct Release {
        Buffers& b;
        ~Release() {
            for (const NodeId s : b.touched) {
                b.score[s] = 0.0f;
                b.seen[s] = 0;
            }
            b.touched.clear();
            b.busy = false;
        }
    } release{buf};
    std::vector<float>& score = buf.score;
    std::vector<std::uint8_t>& seen = buf.seen;
    std::vector<NodeId>& touched = buf.touched;
    bool stopped = false;
    std::size_t visited = 0;
    for (std::size_t i = 0; i < q.size(); ++i) {
        if ((options.deadline && std::chrono::steady_clock::now() >= *options.deadline) ||
            (options.cancel && options.cancel->load())) {
            stopped = true;
            break;
        }
        const auto it = postings_.find(q.indices[i]);
        if (it == postings_.end()) continue;
        const Posting& p = it->second;
        const float w = q.values[i];
        for (std::size_t j = 0; j < p.slots.size(); ++j) {
            const NodeId s = p.slots[j];
            if (!live_[s]) continue;
            if (!seen[s]) {
                seen[s] = 1;
                touched.push_back(s);
            }
            score[s] += w * p.weights[j];
        }
        visited += p.slots.size();
    }
    std::vector<SearchResult> found;
    found.reserve(touched.size());
    for (const NodeId s : touched) {
        if (accept(s)) found.push_back({id_of_[s], -score[s]});
    }
    const auto better = [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    };
    const std::size_t n = std::min(k, found.size());
    std::partial_sort(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(n), found.end(), better);
    found.resize(n);
    if (options.stats) {
        options.stats->nodes_visited = touched.size();
        options.stats->distance_computations = visited;
        options.stats->stopped_early = stopped;
    }
    return found;
}

void SparseIndex::maybe_compact() {
    // Dead posting entries slow searches; dead slots (every update leaves one, and
    // empty documents leave no entries) cost memory and could exhaust 32-bit slots.
    const std::size_t dead_slots = id_of_.size() - live_count_;
    if ((dead_entries_ > 1024 && dead_entries_ > posting_entries_ - dead_entries_) || (dead_slots > 1024 && dead_slots > live_count_)) {
        try {
            detail::Timed timed(observed_, "compact");
            timed.items = live_count_;
            compact_unlocked();  // all or nothing
        } catch (const std::bad_alloc&) {
            // Optional: the change before it is done, and the next one retries.
        }
    }
}

void SparseIndex::compact() {
    detail::Timed timed(observed_, "compact");
    const auto guard = lock_.write("compact");
    timed.items = live_count_;
    const ChangeLog::Scope logged(log_, log_.begin(walop::kCompact, [] { return std::vector<unsigned char>{}; }));
    compact_unlocked();
}

void SparseIndex::compact_unlocked() {
    // Built aside, then swapped in: an allocation failure leaves the index as it was.
    std::vector<std::uint64_t> ids;
    std::vector<SparseVector> docs;
    std::vector<NodeId> from;
    ids.reserve(live_count_);
    docs.reserve(live_count_);
    from.reserve(live_count_);
    for (NodeId n = 0; n < id_of_.size(); ++n)
        if (live_[n]) {
            ids.push_back(id_of_[n]);
            docs.push_back(docs_[n]);
            from.push_back(n);
        }
    std::unordered_map<std::uint32_t, Posting> postings;
    std::size_t entries = 0;
    for (NodeId s = 0; s < docs.size(); ++s)
        for (std::size_t i = 0; i < docs[s].size(); ++i) {
            postings[docs[s].indices[i]].append(s, docs[s].values[i]);
            ++entries;
        }
    std::unordered_map<std::uint64_t, NodeId> slot_of;
    slot_of.reserve(ids.size());
    for (NodeId s = 0; s < ids.size(); ++s) slot_of.emplace(ids[s], s);
    std::vector<std::uint8_t> live(ids.size(), 1);
    // Nothing below allocates.
    for (NodeId s = 0; s < from.size(); ++s)
        if (from[s] != s) metadata_.move_row(from[s], s);
    id_of_.swap(ids);
    docs_.swap(docs);
    live_.swap(live);
    slot_of_.swap(slot_of);
    postings_.swap(postings);
    posting_entries_ = entries;
    dead_entries_ = 0;
}

// ---------------------------------------------------------------- persistence

void SparseIndex::save(std::ostream& out) const {
    const auto guard = lock_.read();
    save_unlocked(out);
}

void SparseIndex::save_unlocked(std::ostream& out) const {
    persist::StreamErrorsThrow errors(out);
    persist::write_header(out, persist::IndexKind::Sparse);
    // Live documents only, in slot order: what loading produces (a compacted
    // index), so the bytes do not depend on how many removals await compaction.
    persist::write_section(out, kDocs, [&](persist::Writer& w) {
        w.put<std::uint64_t>(live_count_);
        for (NodeId n = 0; n < id_of_.size(); ++n) {
            if (!live_[n]) continue;
            w.put<std::uint8_t>(live_[n]);
            w.put<std::uint64_t>(id_of_[n]);
            w.put<std::uint64_t>(docs_[n].size());
            for (const std::uint32_t t : docs_[n].indices) w.put<std::uint32_t>(t);
            w.put_floats(docs_[n].values.data(), docs_[n].values.size());
        }
    });
    // Metadata rows in the same order: a copy compacted like the documents.
    MetadataStore rows = metadata_;
    NodeId to = 0;
    for (NodeId n = 0; n < id_of_.size(); ++n)
        if (live_[n]) {
            if (n != to) rows.move_row(n, to);
            ++to;
        }
    persist::write_section(out, kMeta, [&](persist::Writer& w) { rows.save(w); });
}

void SparseIndex::save(const std::string& path) const {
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

std::unique_ptr<SparseIndex> SparseIndex::load(std::istream& in) {
    persist::Reader r(in);
    r.read_header(persist::IndexKind::Sparse);
    auto index = std::make_unique<SparseIndex>();
    SparseIndex& x = *index;
    r.begin_section(kDocs, "documents");
    const std::uint64_t slots = r.get_count(17, "documents");
    x.id_of_.reserve(slots);
    x.live_.reserve(slots);
    x.docs_.reserve(slots);
    for (std::uint64_t n = 0; n < slots; ++n) {
        const std::uint8_t live = r.get<std::uint8_t>();
        if (live > 1) throw FormatError("sparse index: invalid live flag");
        const std::uint64_t id = r.get<std::uint64_t>();
        const std::uint64_t nnz = r.get_count(8, "terms");
        SparseVector v;
        v.indices.resize(nnz);
        v.values.resize(nnz);
        for (auto& t : v.indices) t = r.get<std::uint32_t>();
        r.get_floats(v.values.data(), nnz);
        for (std::size_t i = 0; i < nnz; ++i) {
            if ((i > 0 && v.indices[i] <= v.indices[i - 1]) || !std::isfinite(v.values[i]) || v.values[i] == 0.0f)
                throw FormatError("sparse index: invalid document terms");
        }
        if (!live && nnz != 0) throw FormatError("sparse index: removed document with terms");
        if (live && !x.slot_of_.emplace(id, static_cast<NodeId>(n)).second) throw FormatError("sparse index: duplicate id");
        x.id_of_.push_back(id);
        x.live_.push_back(live);
        x.docs_.push_back(std::move(v));
    }
    r.end_section();
    r.begin_section(kMeta, "metadata");
    x.metadata_ = MetadataStore::load(r, static_cast<std::size_t>(slots), [&](NodeId n) { return x.live_[n] != 0; });
    r.end_section();
    r.expect_end_of_file();
    x.live_count_ = x.slot_of_.size();
    x.compact_unlocked();  // posting lists, densely numbered
    for (const SparseVector& v : x.docs_)
        for (const std::uint32_t t : v.indices) ++x.df_[t];
    return index;
}

std::unique_ptr<SparseIndex> SparseIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return load(in);
}

// ---------------------------------------------------------------- BM25

Bm25::Bm25(Bm25Params params) : params_(params) {
    if (!(params_.k1 >= 0) || !(params_.b >= 0 && params_.b <= 1) || !(params_.avg_doc_length > 0))
        throw std::invalid_argument("Bm25Params: k1 >= 0, 0 <= b <= 1 and avg_doc_length > 0 required");
}

std::vector<std::string> Bm25::tokenize(std::string_view text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (const char ch : text) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80) cur.push_back(ch);
        else if (c >= 'A' && c <= 'Z') cur.push_back(static_cast<char>(c - 'A' + 'a'));
        else if (!cur.empty()) tokens.push_back(std::move(cur)), cur.clear();
    }
    if (!cur.empty()) tokens.push_back(std::move(cur));
    return tokens;
}

std::vector<std::string> Bm25::analyze(std::string_view text) const {
    std::vector<std::string> tokens = params_.unicode ? tokenize_unicode(text) : tokenize(text);
    if (!params_.stop_words && !params_.stem) return tokens;
    std::vector<std::string> out;
    out.reserve(tokens.size());
    for (std::string& t : tokens) {
        if (params_.stop_words && is_english_stop_word(t)) continue;
        const bool english = std::all_of(t.begin(), t.end(), [](char c) { return unsigned(static_cast<unsigned char>(c) - 'a') < 26u || c == '\''; });
        out.push_back(params_.stem && english ? stem_english(t) : std::move(t));
    }
    return out;
}

std::uint32_t Bm25::term_id(std::string_view token) {
    std::uint32_t h = 2166136261u;
    for (const char c : token) {
        h ^= static_cast<unsigned char>(c);
        h *= 16777619u;
    }
    return h;
}

void Bm25::fit(std::span<const std::string_view> documents) {
    if (documents.empty()) return;
    double total = 0;
    for (const std::string_view d : documents) total += double(analyze(d).size());
    if (total > 0) params_.avg_doc_length = total / double(documents.size());
}

SparseVector Bm25::encode_document(std::string_view text) const {
    const auto tokens = analyze(text);
    std::map<std::uint32_t, double> tf;
    for (const auto& t : tokens) tf[term_id(t)] += 1;
    const double norm = params_.k1 * (1 - params_.b + params_.b * double(tokens.size()) / params_.avg_doc_length);
    SparseVector v;
    for (const auto& [term, f] : tf) {
        v.indices.push_back(term);
        v.values.push_back(static_cast<float>(f * (params_.k1 + 1) / (f + norm)));
    }
    return v;
}

SparseVector Bm25::encode_query(std::string_view text, const SparseIndex& index) const {
    const double n = double(index.size());
    std::map<std::uint32_t, double> weight;
    for (const auto& t : analyze(text)) {
        const std::uint32_t term = term_id(t);
        const double df = double(index.document_frequency(term));
        if (df == 0) continue;
        weight[term] += std::log(1 + (n - df + 0.5) / (df + 0.5));
    }
    SparseVector v;
    for (const auto& [term, w] : weight) {
        v.indices.push_back(term);
        v.values.push_back(static_cast<float>(w));
    }
    return v;
}

// ---------------------------------------------------------------- fusion

std::vector<HybridResult> fuse(std::span<const SearchResult> dense, std::span<const SearchResult> sparse, std::size_t k,
                               const HybridOptions& o) {
    if (!(o.dense_weight >= 0) || !(o.sparse_weight >= 0) || !(o.rrf_k >= 0) || !std::isfinite(o.dense_weight) ||
        !std::isfinite(o.sparse_weight) || !std::isfinite(o.rrf_k))
        throw std::invalid_argument("HybridOptions: weights and rrf_k must be finite and non-negative");
    std::unordered_map<std::uint64_t, HybridResult> by_id;
    // Weighted: each list's similarities (-distance) scaled to [0, 1].
    auto scaled = [](std::span<const SearchResult> list, std::size_t i) {
        const double hi = -double(list.front().distance), lo = -double(list.back().distance);
        return hi == lo ? 1.0 : (-double(list[i].distance) - lo) / (hi - lo);
    };
    auto add = [&](std::span<const SearchResult> list, double weight, bool is_dense) {
        for (std::size_t i = 0; i < list.size(); ++i) {
            HybridResult& r = by_id[list[i].id];
            r.id = list[i].id;
            if (is_dense) {
                if (r.dense_rank) continue;  // a repeated ID: the first (best) counts
                r.dense_rank = i + 1;
                r.dense_distance = list[i].distance;
            } else {
                if (r.sparse_rank) continue;
                r.sparse_rank = i + 1;
                r.sparse_score = -list[i].distance;
            }
            r.score += o.fusion == Fusion::Rrf ? weight / (o.rrf_k + double(i + 1)) : weight * scaled(list, i);
        }
    };
    add(dense, o.dense_weight, true);
    add(sparse, o.sparse_weight, false);
    std::vector<HybridResult> out;
    out.reserve(by_id.size());
    for (auto& [id, r] : by_id) out.push_back(r);
    const std::size_t n = std::min(k, out.size());
    std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n), out.end(),
                      [](const HybridResult& a, const HybridResult& b) { return a.score > b.score || (a.score == b.score && a.id < b.id); });
    out.resize(n);
    return out;
}

}  // namespace vecdb