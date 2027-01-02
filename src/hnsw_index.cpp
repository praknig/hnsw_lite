/**
 * @file hnsw_index.cpp
 * @brief Implementation of HnswIndex (see hnsw_index.h for the design).
 *
 * Follows Malkov & Yashunin, "Efficient and robust approximate nearest neighbor
 * search using Hierarchical Navigable Small World graphs" (arXiv:1603.09320),
 * with the same choices as hnswlib: a new node selects M neighbors on every
 * level, lists may grow to 2*M on level 0 through reverse links, and removal
 * repairs the removed node's neighbors.
 */
#include <unordered_set>
#include <mutex>
#include <numeric>
#include <random>
#include "scoring.h"
#include "hnsw_index.h"
#include "kmeans.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <functional>
#include <queue>
#include <stdexcept>

namespace vecdb {
namespace {

/// Largest M allowed: 2048 means 16 KB of level-0 links per vector, far beyond
/// any useful setting; larger values only cause huge allocations.
constexpr std::size_t kMaxM = 2048;

/// Throws if the settings cannot build a valid graph; otherwise returns them.
const HnswParams& validated(const HnswParams& p) {
    if (p.M < 2) throw std::invalid_argument("HnswParams::M must be at least 2");
    if (p.M > kMaxM) throw std::invalid_argument("HnswParams::M must be at most 2048");
    if (p.ef_construction < 1) throw std::invalid_argument("HnswParams::ef_construction must be >= 1");
    validate(p.quantization);
    if (p.colocate_links && p.quantization.codec != CodecKind::None) throw std::invalid_argument("HnswParams::colocate_links does not work with a codec: its searches read codes, not vectors");
    return p;
}

/// Highest level GraphStorage can store.
constexpr int kMaxLevel = 255;

}  // namespace

HnswIndex::HnswIndex(std::size_t dim, Metric metric, HnswParams params, Schema schema)
    : input_dim_(dim),
      metric_(metric),
      distance_(get_distance(metric)),
      params_(validated(params)),
      level_factor_(1.0 / std::log(static_cast<double>(params.M))),
      // Cosine and truncation keep the vectors as given (for get_vector).
      storage_(stored_dim(params.quantization, metric, dim), params.M,
               keeps_originals(params.quantization, metric, dim), dim, params.quantization.originals, params.colocate_links),
      stride_(storage_.vectors().stride()),
      scratch_(stored_dim(params.quantization, metric, dim)),
      rng_(params.seed),
      codec_(make_codec(params.quantization.codec, stored_dim(params.quantization, metric, dim), metric, params.quantization.pq_subspaces)),
      metadata_(std::move(schema)) {
    // A codec that needs no training (half precision) is ready at once: in codes-only
    // mode the float32 vectors are never kept, from the first insert.
    if (codec_ && codec_->trained() && !params_.quantization.keep_full_vectors) storage_.drop_vector_values();
}

void HnswIndex::colocate_links(bool on) {
    const auto guard = lock_.write("colocate_links");
    if (on && codec_) throw std::logic_error("colocate_links: an index with a codec searches codes, not vectors");
    storage_.colocate(on);
    params_.colocate_links = on;
}

void HnswIndex::prepare_checked(std::span<const float> vector) {
    prepare_truncated(scratch_, vector, dim(), metric_);
    if (codec_ && codec_->trained()) codec_->check(scratch_.values());  // before any change: encoding must not fail
    if (storage_.originals()) storage_.originals()->check(vector);  // likewise
}

int HnswIndex::random_level() { return random_level(rng_); }

int HnswIndex::random_level(SplitMix64& rng) const {
    // Uniform in [0, 1) from the top 53 bits. Done by hand instead of with
    // std::uniform_real_distribution so levels are identical on every compiler.
    const double u = static_cast<double>(rng() >> 11) * 0x1.0p-53;
    const double level = -std::log(1.0 - u) * level_factor_;  // 1 - u is in (0, 1]
    return static_cast<int>(std::min(level, static_cast<double>(kMaxLevel)));
}

namespace {
/// The code table of the search running on this thread, if it searches with
/// codes; distance_to() then compares codes instead of full vectors. Only
/// search_impl installs it, so building the graph always uses full precision.
struct CodeQuery {
    const HnswIndex* index;
    const VectorCodec* codec;
    const std::vector<float>* table;
    const std::uint8_t* codes;
    std::size_t code_size;
    // Set while a graph search chooses candidates in float16 arithmetic (see search_impl).
    const HalfCodec* half = nullptr;
    const std::uint16_t* pair = nullptr;
};
const CodeQuery*& current_code_query() {
    thread_local const CodeQuery* q = nullptr;
    return q;
}
class CodeQueryScope {
public:
    explicit CodeQueryScope(const CodeQuery* q) : prev_(current_code_query()) { current_code_query() = q; }
    ~CodeQueryScope() { current_code_query() = prev_; }
    CodeQueryScope(const CodeQueryScope&) = delete;
    CodeQueryScope& operator=(const CodeQueryScope&) = delete;

private:
    const CodeQuery* prev_;
};
}  // namespace

float HnswIndex::distance_to(const float* query, NodeId node) const {
    if (const CodeQuery* cq = current_code_query(); cq && cq->index == this)
        return cq->pair ? cq->half->distance_pair(cq->pair, cq->codes + std::size_t(node) * cq->code_size)
                        : cq->codec->distance(*cq->table, cq->codes + std::size_t(node) * cq->code_size);
    if (codes_only() && codec_->direct())  // half precision: straight from the code, no decoding
        return codec_->distance_direct(query, codes_.data() + std::size_t(node) * codec_->code_size());
    thread_local std::vector<float> buffer;  // codes only: the node, decoded
    return index_distance(distance_(query, stored_padded(node, buffer).data(), stride_), metric_ == Metric::Cosine);
}

HnswIndex::NodeDistance HnswIndex::node_distance(const float* query) const {
    NodeDistance d;
    d.query = query;
    d.cosine = metric_ == Metric::Cosine;
    d.index = this;
    if (const CodeQuery* cq = current_code_query(); cq && cq->index == this) {  // the same choice distance_to() makes
        d.path = NodeDistance::Path::Codes;
        d.codec = cq->codec;
        d.table = cq->table;
        d.codes = cq->codes;
        d.code_size = cq->code_size;
        d.half = cq->half;
        d.pair = cq->pair;
    } else if (codes_only() && codec_->direct()) {  // half precision: the same choice distance_to() makes
        d.path = NodeDistance::Path::Direct;
        d.codec = codec_.get();
        d.codes = codes_.data();
        d.code_size = codec_->code_size();
    } else if (!codes_only()) {
        d.path = NodeDistance::Path::Vectors;
        d.vectors = &storage_.vectors();
        d.fn = distance_;
        d.stride = stride_;
    }
    return d;
}

void HnswIndex::distances(std::span<const float> queries, std::span<const std::uint64_t> ids, std::span<float> out) const {
    const auto guard = lock_.read();
    const CodeQueryScope full_precision(nullptr);  // even inside a search of this index that compares codes
    if (queries.size() % dim() != 0) throw std::invalid_argument("distances: the queries are not whole vectors");
    const std::size_t nq = queries.size() / dim();
    if (out.size() != nq * ids.size()) throw std::invalid_argument("distances: out must have room for queries x ids values");
    std::vector<NodeId> rows(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto slot = storage_.ids().find(ids[i]);
        if (!slot) throw std::invalid_argument("distances: unknown id " + std::to_string(ids[i]));
        rows[i] = *slot;
    }
    PreparedVector q(indexed_dim());
    for (std::size_t i = 0; i < nq; ++i) {
        prepare_truncated(q, queries.subspan(i * dim(), dim()), dim(), metric_);
        const NodeDistance dist = node_distance(q.data());
        float* row = out.data() + i * ids.size();
        for (std::size_t j = 0; j < rows.size(); ++j) row[j] = dist(rows[j]);
    }
}

double HnswIndex::norm_of(NodeId a) const { return std::sqrt(std::max(0.0, -double(distance_between(a, a)))); }  // inner product: -dot

namespace testing {
namespace {
std::atomic<bool> g_insert_planning{true};
}  // namespace
void set_insert_planning(bool on) { g_insert_planning.store(on, std::memory_order_relaxed); }
bool insert_planning() { return g_insert_planning.load(std::memory_order_relaxed); }
}  // namespace testing

namespace {
// An update's repair, decided ahead: distances recorded while simulating it under the shared
// lock (record) and looked up during the real repair under the write lock (lookup). Per
// thread and per index, so nothing else (another index, another thread) sees them.
struct MemoState {
    const void* owner = nullptr;
    std::vector<std::pair<std::uint64_t, float>>* record = nullptr;
    const void* lookup = nullptr;  // a HnswIndex::DistanceMemo (private: named only inside the class)
};
thread_local MemoState t_memo;
struct MemoScope {
    MemoState saved;
    explicit MemoScope(const MemoState& now) : saved(t_memo) { t_memo = now; }
    ~MemoScope() { t_memo = saved; }
    MemoScope(const MemoScope&) = delete;
    MemoScope& operator=(const MemoScope&) = delete;
};
std::uint64_t memo_key(NodeId a, NodeId b) { return (std::uint64_t(a) << 32 | b) + 1; }  // ordered; never 0
std::uint64_t memo_hash(std::uint64_t k) {
    k ^= k >> 33;
    k *= 0xFF51AFD7ED558CCDull;
    return k ^ (k >> 33);
}
}  // namespace

void HnswIndex::DistanceMemo::build(const std::vector<std::pair<std::uint64_t, float>>& recorded) {
    std::size_t size = 16;
    while (size < 2 * recorded.size()) size *= 2;
    keys.assign(size, 0);
    values.assign(size, 0.0f);
    for (const auto& [key, value] : recorded)
        for (std::size_t i = memo_hash(key) & (size - 1);; i = (i + 1) & (size - 1)) {
            if (keys[i] == key) break;  // computed twice: the same float
            if (keys[i] == 0) {
                keys[i] = key;
                values[i] = value;
                break;
            }
        }
}

const float* HnswIndex::DistanceMemo::find(std::uint64_t key) const {
    if (keys.empty()) return nullptr;
    for (std::size_t i = memo_hash(key) & (keys.size() - 1);; i = (i + 1) & (keys.size() - 1)) {
        if (keys[i] == key) return &values[i];
        if (keys[i] == 0) return nullptr;
    }
}

float HnswIndex::distance_between(NodeId a, NodeId b) const {
    if (t_memo.owner == this) {
        if (t_memo.lookup)
            if (const float* known = static_cast<const DistanceMemo*>(t_memo.lookup)->find(memo_key(a, b))) return *known;
        if (t_memo.record) {
            const float d = distance_between_now(a, b);
            t_memo.record->push_back({memo_key(a, b), d});
            return d;
        }
    }
    return distance_between_now(a, b);
}

float HnswIndex::distance_between_now(NodeId a, NodeId b) const {
    // Compares two stored vectors: never through the code table of a search this
    // may run within, which belongs to another query.
    const CodeQueryScope full_precision(nullptr);
    thread_local std::vector<float> buffer;  // codes only: `a`, decoded
    return distance_to(stored_padded(a, buffer).data(), b);
}

std::span<const float> HnswIndex::stored_padded(NodeId slot, std::vector<float>& buffer) const {
    if (!codes_only()) return storage_.vectors().get_padded(slot);
    buffer.assign(stride_, 0.0f);  // padding stays zero
    codec_->decode(codes_.data() + std::size_t(slot) * codec_->code_size(), std::span<float>(buffer.data(), indexed_dim()));
    return buffer;
}

std::vector<float> HnswIndex::stored_copy(NodeId slot) const {
    std::vector<float> buffer;
    const auto v = stored_padded(slot, buffer);
    return std::vector<float>(v.begin(), v.begin() + std::ptrdiff_t(indexed_dim()));
}

std::vector<float> HnswIndex::read_back(NodeId slot) const {
    if (storage_.originals()) return storage_.originals()->read(slot);
    if (metric_ == Metric::Hamming) {
        std::vector<float> bits(dim());
        unpack_bits(storage_.vectors().get(slot).data(), bits);
        return bits;
    }
    return stored_copy(slot);
}

std::vector<float> HnswIndex::original_copy(NodeId slot) const {
    return storage_.originals() && !storage_.exact_originals() ? storage_.originals()->read(slot) : std::vector<float>{};
}

bool HnswIndex::same_vector(NodeId a, NodeId b) const {
    // For different vectors memcmp stops at the first differing byte, so this is cheap.
    if (codes_only()) {  // identical codes: identical stored vectors
        const std::size_t cs = codec_->code_size();
        return std::memcmp(codes_.data() + std::size_t(a) * cs, codes_.data() + std::size_t(b) * cs, cs) == 0;
    }
    const VectorStore& vs = storage_.vectors();
    return std::memcmp(vs.get(a).data(), vs.get(b).data(), vs.dim() * sizeof(float)) == 0;
}

Candidate HnswIndex::greedy_closest(const float* query, Candidate start, int level,
                                    NodeId exclude, LinkLocks* locks) const {
    const NodeDistance dist = node_distance(query);
    const GraphStorage& graph = storage_.graph();
    Candidate best = start;
    std::vector<NodeId> copy;  // parallel linking: each list is copied under its lock
    for (bool moved = true; moved;) {
        moved = false;
        std::span<const NodeId> links = graph.links(best.id, level);
        if (locks) {
            const std::lock_guard<std::mutex> l(locks->of(best.id));
            copy.assign(links.begin(), links.end());
            links = copy;
        }
        for (NodeId neighbor : links) {
            if (neighbor == kEmpty) break;
            if (neighbor == exclude || graph.level(neighbor) < level) continue;  // stale link
            const float d = dist(neighbor);
            if (d < best.distance) {
                best = {d, neighbor};
                moved = true;
            }
        }
    }
    return best;
}

namespace {
inline void prefetch_read(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);  // prefetcht0: pull upcoming neighbor directly into L1D
#endif
}
inline void prefetch_write(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 1, 3);  // prefetchw: bring visited slot into L1 in exclusive state
#endif
}
inline void prefetch_vector(const float* ptr, std::size_t stride) noexcept {
    prefetch_read(ptr);
    if (stride > 16) prefetch_read(ptr + 16);
    if (stride > 32) prefetch_read(ptr + 32);
    if (stride > 48) prefetch_read(ptr + 48);
}
inline void prefetch_bytes(const std::uint8_t* ptr, std::size_t n) noexcept {
    prefetch_read(ptr);
    if (n > 64) prefetch_read(ptr + 64);
    if (n > 128) prefetch_read(ptr + 128);
    if (n > 192) prefetch_read(ptr + 192);
}
inline std::uint64_t pack_candidate(float d, NodeId id) noexcept {
    // Canonicalize -0.0f to +0.0f and apply the bijective IEEE-754 order-preserving map
    // so every heap comparison (including deterministic id tie-break) is a single 64-bit cmp.
    std::uint32_t u = std::bit_cast<std::uint32_t>(d == 0.0f ? 0.0f : d);
    u ^= static_cast<std::uint32_t>(static_cast<std::int32_t>(u) >> 31) | 0x80000000u;
    return (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(id);
}
inline Candidate unpack_candidate(std::uint64_t key) noexcept {
    std::uint32_t u = static_cast<std::uint32_t>(key >> 32);
    u ^= static_cast<std::uint32_t>(~static_cast<std::int32_t>(u) >> 31) | 0x80000000u;
    return {std::bit_cast<float>(u), static_cast<NodeId>(key & 0xFFFFFFFFu)};
}

/// Min-heap of bit-packed (distance, NodeId) uint64_t keys: single-instruction integer
/// comparisons in sift-up and sift-down, borrowing a thread-local vector backing.
class PackedMinHeap {
public:
    explicit PackedMinHeap(std::vector<std::uint64_t>&& backing) noexcept : h_(std::move(backing)) { h_.clear(); }
    bool empty() const noexcept { return h_.empty(); }
    Candidate top() const noexcept { return unpack_candidate(h_[0]); }
    NodeId top_id() const noexcept { return static_cast<NodeId>(h_[0] & 0xFFFFFFFFu); }
    void push(Candidate c) { push(c.distance, c.id); }
    void push(float d, NodeId id) {
        const std::uint64_t key = pack_candidate(d, id);
        std::size_t i = h_.size();
        h_.push_back(key);
        std::uint64_t* const a = h_.data();
        while (i > 0) {
            const std::size_t p = (i - 1) >> 1;
            if (!(key < a[p])) break;
            a[i] = a[p];
            i = p;
        }
        a[i] = key;
    }
    void pop() noexcept {
        const std::uint64_t last = h_.back();
        h_.pop_back();
        const std::size_t n = h_.size();
        if (n == 0) return;
        std::uint64_t* const a = h_.data();
        std::size_t i = 0;
        for (;;) {
            std::size_t ch = (i << 1) + 1;
            if (ch >= n) break;
            if (ch + 1 < n && a[ch + 1] < a[ch]) ++ch;
            if (!(a[ch] < last)) break;
            a[i] = a[ch];
            i = ch;
        }
        a[i] = last;
    }
    std::vector<std::uint64_t> release_storage() noexcept { return std::move(h_); }

private:
    std::vector<std::uint64_t> h_;
};
}  // namespace

std::vector<Candidate> HnswIndex::search_level(const float* query,
                                               std::span<const Candidate> entries,
                                               std::size_t ef, int level, VisitedList& visited,
                                               NodeId exclude, const Eligibility& eligible,
                                               SearchStats* stats, LinkLocks* locks, std::size_t budget, bool* over_budget,
                                               std::size_t sorted, float stop_ratio, std::size_t stop_rank) const {
    const NodeDistance dist = node_distance(query);
    // The excluded node's mark too: a planned or batched insertion's node lies beyond the stored ones.
    visited.reset(exclude == kEmpty ? storage_.size() : std::max<std::size_t>(storage_.size(), std::size_t(exclude) + 1));
    if (exclude != kEmpty) visited.visit(exclude);  // never step onto the excluded node
    const GraphStorage& graph = storage_.graph();

    // candidates: nodes to expand, closest on top (packed uint64_t min-heap).
    // results:    best `ef` eligible nodes found, worst on top (TopK).
    // Both heaps borrow thread-local backing vectors (moved in, restored on exit),
    // so searches avoid per-call heap allocations while staying fully re-entrant.
    thread_local std::vector<std::uint64_t> cand_storage;
    thread_local std::vector<Candidate> res_storage;
    PackedMinHeap candidates(std::move(cand_storage));
    TopK results(ef, std::move(res_storage));
    TopK nearest(stop_ratio > 0 ? stop_rank : 0);  // with a stop ratio: what it is a ratio of
    struct GiveBack {  // return both buffers however the search ends
        PackedMinHeap& heap;
        TopK& topk;
        ~GiveBack() {
            cand_storage = heap.release_storage();
            res_storage = topk.release_storage();
        }
    } give_back{candidates, results};

    // Once `full`, only what is nearer than `worst` matters, and the search ends when nothing
    // left to expand is: with as many results as the beam holds or, given a stop ratio,
    // with stop_rank of them, `worst` then being that many times the last one's distance.
    bool full = false;
    float worst = std::numeric_limits<float>::infinity();
    const auto offer = [&results, &nearest, &full, &worst, stop_ratio](Candidate c) {
        if (!results.push(c)) return;
        if (results.full()) {
            full = true;
            worst = results.worst_distance();
        }
        if (stop_ratio > 0) {
            nearest.push(c);
            if (nearest.full()) {
                full = true;
                const float last = nearest.worst_distance();  // (an estimate from codes can be below 0)
                worst = std::min(results.full() ? results.worst_distance() : std::numeric_limits<float>::infinity(), std::max(last, stop_ratio * last));
            }
        }
    };

    const bool all_eligible = !eligible.filtered() && !eligible.include_pending &&
                              eligible.exclude == kEmpty && live_ == storage_.size();

    for (const Candidate& e : entries) {
        if (!visited.visit(e.id)) continue;  // GCOVR_EXCL_BR_LINE: defensive, entries are always unique
        candidates.push(e);
        if (all_eligible || eligible(e.id)) offer(e);
    }

    std::size_t expanded = 0, computed = 0;
    std::size_t steps = 0;
    const std::size_t m0 = graph.M0();

    if (level == 0 && !locks && dist.path == NodeDistance::Path::Vectors && m0 <= 64) {
        // Specialized hot path for unlocked full-precision level-0 search:
        // branchless visited compaction, single row_unchecked resolution per neighbor,
        // L1 prefetching, and a register-cached `worst` threshold whose IEEE-754
        // `!(d < worst)` test rejects both out-of-beam distances and NaN in 1 comiss.
        const VectorStore* const vectors = dist.vectors;
        const DistanceFn fn = dist.fn;
        const std::size_t stride = dist.stride;
        const bool cosine = dist.cosine;
        bool on = full;  // copies the compiler can keep in registers
        float limit = worst;
        NodeId raw[64];
        NodeId todo[64];
        const float* todo_ptrs[64];
        while (!candidates.empty()) {
            if ((++steps & 31) == 0 && detail::search_should_stop()) break;
            const Candidate current = candidates.top();
            if (on && current.distance > limit) break;
            candidates.pop();
            if (!candidates.empty()) prefetch_read(graph.layer0_unchecked(candidates.top_id()));
            ++expanded;

            const NodeId* const lp = graph.layer0_unchecked(current.id);
            std::size_t deg = 0;
            for (; deg < m0; ++deg) {
                const NodeId nb = lp[deg];
                if (nb == kEmpty) break;
                raw[deg] = nb;
                prefetch_write(visited.mark_ptr(nb));
            }
            const std::size_t todo_n = visited.compact_unvisited(raw, deg, todo);
            const std::size_t pf_init = std::min<std::size_t>(todo_n, 3);
            for (std::size_t i = 0; i < pf_init; ++i) {
                const float* const p = vectors->row_unchecked(todo[i]);
                todo_ptrs[i] = p;
                prefetch_vector(p, stride);
            }
            for (std::size_t i = pf_init; i < todo_n; ++i) {
                todo_ptrs[i] = vectors->row_unchecked(todo[i]);
            }
            computed += todo_n;
            for (std::size_t i = 0; i < todo_n; ++i) {
                if (i + 3 < todo_n) prefetch_vector(todo_ptrs[i + 3], stride);
                const NodeId nb = todo[i];
                float d = fn(query, todo_ptrs[i], stride);
                if (cosine && d < 0.0f) d = 0.0f;
                if (on) {
                    if (!(d < limit)) continue;  // rejects both d >= worst and NaN in 1 compare
                } else {
                    d = ordered_distance(d);
                }
                candidates.push(d, nb);
                if (all_eligible || eligible(nb)) {
                    offer({d, nb});
                    on = full;
                    limit = worst;
                }
            }
            if (budget && computed >= budget) {
                if (over_budget) *over_budget = true;  // GCOVR_EXCL_BR_LINE
                break;
            }
        }
    } else if (level == 0 && !locks &&
               (dist.path == NodeDistance::Path::Direct || dist.path == NodeDistance::Path::Codes) && m0 <= 64) {
        // Specialized hot path for unlocked quantized level-0 search (F16/BF16 direct
        // and SQ8/RaBitQ/PQ/Binary coded): hoists codec/metric dispatch outside the
        // traversal loop so every neighbor runs a direct SIMD kernel with zero virtual
        // calls, branchless visited compaction, pre-resolved code pointers, L1 prefetching,
        // and a register-cached `worst`.
        const VectorCodec* const codec = dist.codec;
        const std::vector<float>* const table = dist.table;
        const std::uint8_t* const codes = dist.codes;
        const std::size_t cs = dist.code_size;
        const CodeKernels& k = codec->kernels();
        const std::size_t d_dim = codec->dim();
        const CodecKind kind = codec->kind();

        auto run_quant = [&](auto&& eval_code) {
            const std::uint8_t* const q_codes = codes;
            const std::size_t q_cs = cs;
            const std::size_t q_m0 = m0;
            const bool q_all_eligible = all_eligible;
            const std::size_t q_budget = budget;
            std::size_t q_expanded = expanded, q_computed = computed, q_steps = steps;
            bool on = full;  // copies the compiler can keep in registers
            float limit = worst;
            NodeId raw[64];
            NodeId todo[64];
            const std::uint8_t* todo_codes[64];
            while (!candidates.empty()) {
                if ((++q_steps & 31) == 0 && detail::search_should_stop()) break;
                const Candidate current = candidates.top();
                if (on && current.distance > limit) break;
                candidates.pop();
                if (!candidates.empty()) prefetch_read(graph.layer0_unchecked(candidates.top_id()));
                ++q_expanded;

                const NodeId* const lp = graph.layer0_unchecked(current.id);
                std::size_t deg = 0;
                for (; deg < q_m0; ++deg) {
                    const NodeId nb = lp[deg];
                    if (nb == kEmpty) break;
                    raw[deg] = nb;
                    prefetch_write(visited.mark_ptr(nb));
                }
                const std::size_t todo_n = visited.compact_unvisited(raw, deg, todo);
                const std::size_t pf_init = std::min<std::size_t>(todo_n, 4);
                for (std::size_t i = 0; i < pf_init; ++i) {
                    const std::uint8_t* const cp = q_codes + std::size_t(todo[i]) * q_cs;
                    todo_codes[i] = cp;
                    prefetch_bytes(cp, q_cs);
                }
                for (std::size_t i = pf_init; i < todo_n; ++i) {
                    todo_codes[i] = q_codes + std::size_t(todo[i]) * q_cs;
                }
                q_computed += todo_n;
                for (std::size_t i = 0; i < todo_n; ++i) {
                    if (i + 4 < todo_n) prefetch_bytes(todo_codes[i + 4], q_cs);
                    const NodeId nb = todo[i];
                    float d = eval_code(todo_codes[i]);
                    if (on) {
                        if (!(d < limit)) continue;
                    } else {
                        d = ordered_distance(d);
                    }
                    candidates.push(d, nb);
                    if (q_all_eligible || eligible(nb)) {
                        offer({d, nb});
                        on = full;
                        limit = worst;
                    }
                }
                if (q_budget && q_computed >= q_budget) {
                    if (over_budget) *over_budget = true;  // GCOVR_EXCL_BR_LINE
                    break;
                }
            }
            expanded = q_expanded;
            computed = q_computed;
            steps = q_steps;
        };

        if (dist.pair) {  // a CPU that computes in float16: the query is float16 too
            run_quant([half = dist.half, pair = dist.pair](const std::uint8_t* code) { return half->distance_pair(pair, code); });
        } else if (metric_ == Metric::L1) {  // the kernels below are for L2 and dot products only
            run_quant([&dist](const std::uint8_t* code) { return dist.code_distance(code); });
        } else if (kind == CodecKind::F16 || kind == CodecKind::BF16) {
            const bool f16 = kind == CodecKind::F16;
            if (metric_ == Metric::L2) {
                const auto half_fn = f16 ? k.f16_l2 : k.bf16_l2;
                run_quant([=](const std::uint8_t* code) noexcept {
                    return half_fn(query, reinterpret_cast<const std::uint16_t*>(code), d_dim);
                });
            } else {
                const auto half_fn = f16 ? k.f16_dot : k.bf16_dot;
                const bool is_cos = metric_ == Metric::Cosine;
                run_quant([=](const std::uint8_t* code) noexcept {
                    const float dot = half_fn(query, reinterpret_cast<const std::uint16_t*>(code), d_dim);
                    return is_cos ? 1.0f - dot : -dot;
                });
            }
        } else if (kind == CodecKind::SQ8) {
            if (metric_ == Metric::L2) {
                const auto sq8_l2_fn = k.sq8_l2;
                const float* const t_ptr = table->data();
                const float* const s_ptr = static_cast<const SQ8Codec*>(codec)->step().data();
                run_quant([=](const std::uint8_t* code) noexcept {
                    return sq8_l2_fn(t_ptr, s_ptr, code, d_dim);
                });
            } else {
                const auto sq8_i8_fn = k.sq8_dot_i8;
                const auto* const w8 = reinterpret_cast<const std::int8_t*>(table->data() + 4);
                double numbers[2];
                std::memcpy(numbers, table->data(), sizeof numbers);
                const double c0 = numbers[0], c1 = numbers[1];
                const bool is_cos = metric_ == Metric::Cosine;
                run_quant([=](const std::uint8_t* code) noexcept {
                    const double dot = c0 + c1 * double(sq8_i8_fn(w8, code, d_dim));
                    return static_cast<float>(is_cos ? 1.0 - dot : -dot);
                });
            }
        } else if (kind == CodecKind::RaBitQ) {  // one bit; the 2- and 4-bit codes take the last branch
            const auto* const rq = static_cast<const RaBitQCodec*>(codec);
            const auto bits_fn = k.bits_sum;
            const float* const w_ptr = table->data();
            const float sum = (*table)[d_dim], qnorm = (*table)[d_dim + 1], cq = (*table)[d_dim + 2];
            const float inv_sq = rq->inv_sqrt_d();
            const std::size_t bb = rq->bit_bytes();
            const Metric met = metric_;
            run_quant([=](const std::uint8_t* code) noexcept {
                float factors[2];
                std::memcpy(factors, code + bb, sizeof factors);
                const float xq = (2.0f * bits_fn(w_ptr, code, d_dim) - sum) * inv_sq;
                const float estimate = factors[1] > 0 ? std::clamp(xq / factors[1], -1.0f, 1.0f) : 0.0f;
                const double no = factors[0], nq = qnorm, e = estimate;
                if (met == Metric::L2) return static_cast<float>(std::max(0.0, no * no + nq * nq - 2.0 * no * nq * e));
                const double dot = double(cq) + no * nq * e;
                return static_cast<float>(met == Metric::Cosine ? 1.0 - dot : -dot);
            });
        } else {
            run_quant([&dist](const std::uint8_t* code) { return dist.code_distance(code); });  // PQ, PQ4, Binary, RaBitQ2 and RaBitQ4
        }
    } else {
        std::vector<NodeId> copy;  // parallel linking: each list is copied under its lock
        while (!candidates.empty()) {
            if ((++steps & 31) == 0 && detail::search_should_stop()) break;  // deadline or cancel: best so far
            const Candidate current = candidates.top();
            // Nothing left can beat the current results: stop.
            if (full && current.distance > worst) break;
            candidates.pop();
            ++expanded;

            std::span<const NodeId> links = (level == 0 && !locks)
                ? std::span<const NodeId>(graph.layer0_unchecked(current.id), m0)
                : graph.links(current.id, level);
            if (locks) {
                const std::lock_guard<std::mutex> l(locks->of(current.id));
                copy.assign(links.begin(), links.end());
                links = copy;
            }
            for (NodeId neighbor : links) {
                if (neighbor == kEmpty) break;
                // A stale link to a reused slot whose node now stops lower; at level 0, where most
                // of every search is, none can: no read of the node's level there.
                if (level > 0 && graph.level(neighbor) < level) continue;
                if (!visited.visit(neighbor)) continue;
                const float d = dist(neighbor);
                ++computed;
                if (full && d >= worst) continue;
                candidates.push({d, neighbor});                       // ineligible nodes are traversed...
                if (all_eligible || eligible(neighbor)) offer({d, neighbor});  // ...but never returned
            }
            if (budget && computed >= budget) {  // the caller falls back to an exact scan
                if (over_budget) *over_budget = true;  // GCOVR_EXCL_BR_LINE: defensive: every caller passing a budget passes over_budget
                break;
            }
        }
    }
    if (stats) {
        stats->nodes_visited += expanded;
        stats->distance_computations += computed;
    }
    std::vector<Candidate> out;
    results.copy_best_into(sorted, out);
    return out;
}

bool HnswIndex::scarce_around(NodeId node, const Eligibility& eligible, double selectivity, double below) const {
    if (!(below > 0)) return false;
    const GraphStorage& graph = storage_.graph();
    constexpr std::size_t kLook = 256;
    std::size_t seen = 0, matching = 0;
    const auto look = [&](NodeId from) {  // (a node seen twice counts twice: only a share is needed)
        for (const NodeId n : graph.links(from, 0)) {
            if (n == kEmpty || seen >= kLook) break;
            ++seen;
            matching += eligible(n);
        }
    };
    look(node);
    for (const NodeId n : graph.links(node, 0)) {
        if (n == kEmpty || seen >= kLook) break;
        look(n);
    }
    const double expected = selectivity * double(seen);
    return expected >= 4.0 && double(matching) < below * expected;
}

std::vector<Candidate> HnswIndex::filter_seeds(const float* query, const Eligibility& eligible, std::size_t count,
                                               double selectivity, SearchStats& stats) const {
    // Rows in a scattered order that visits each once (a step without a common divisor with
    // their number), so matches that were added together are not all taken from one place.
    const std::size_t n = storage_.size();
    std::size_t step = std::max<std::size_t>(1, static_cast<std::size_t>(double(n) * 0.6180339887498949));
    while (std::gcd(step, n) != 1) ++step;
    count = std::min(count, n);
    const std::size_t most = std::min(n, clamped_count(4.0 * double(count) / std::max(selectivity, 1e-9), n));
    const NodeDistance dist = node_distance(query);
    std::vector<Candidate> seeds;
    for (std::size_t looked = 0, at = 0; looked < most && seeds.size() < count; ++looked, at = (at + step) % n) {
        const auto node = static_cast<NodeId>(at);
        if (eligible(node)) seeds.push_back({dist(node), node});
    }
    stats.distance_computations += seeds.size();
    return seeds;  // all of them: those far off are only expanded if nothing nearer is found
}

std::vector<Candidate> HnswIndex::acorn_level0(const float* query, std::span<const Candidate> entries, std::size_t ef,
                                               VisitedList& visited, const Eligibility& eligible, SearchStats* stats,
                                               std::size_t budget, bool* over_budget) const {
    const NodeDistance dist = node_distance(query);
    // ACORN-1 (Patel et al., SIGMOD 2024), on the existing graph: the beam holds
    // eligible nodes only, so no distance is spent on vectors a filter rejects; a
    // rejected neighbor is looked through to its own neighbors, which keeps the
    // graph connected as the filter sees it. The start (the descent's end) is only
    // traversed if it is rejected.
    visited.reset(storage_.size());
    // Whom a predicate rejected already: a node is seen from many others, and a predicate may
    // be slow (a collection's looks up its metadata), so each is asked about once. A filter
    // alone is quicker than this.
    auto rejected = visited_pool_.acquire(eligible.predicate ? storage_.size() : 0);
    const auto passes = [&](NodeId n) {
        if (!eligible.predicate) return eligible(n);
        if (rejected->visited(n)) return false;
        if (eligible(n)) return true;
        rejected->visit(n);
        return false;
    };
    const GraphStorage& graph = storage_.graph();
    const std::size_t m0 = graph.M0();

    thread_local std::vector<Candidate> cand_storage;
    thread_local std::vector<Candidate> res_storage;
    thread_local std::vector<NodeId> todo_storage;
    using Heap = std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>>;
    cand_storage.clear();
    Heap candidates(std::greater<>{}, std::move(cand_storage));
    TopK results(ef, std::move(res_storage));
    std::vector<NodeId> todo = std::move(todo_storage);
    struct GiveBack {
        Heap& heap;
        TopK& topk;
        std::vector<NodeId>& td;
        ~GiveBack() {
            struct Access : Heap {
                static std::vector<Candidate>& of(Heap& q) { return q.*&Access::c; }
            };
            cand_storage = std::move(Access::of(heap));
            res_storage = topk.release_storage();
            todo_storage = std::move(td);
        }
    } give_back{candidates, results, todo};

    for (const Candidate& entry : entries) {
        visited.visit(entry.id);
        candidates.push(entry);
        if (eligible(entry.id)) results.push(entry);
    }
    std::size_t expanded = 0, computed = 0, steps = 0;

    const bool fast_vec = dist.path == NodeDistance::Path::Vectors;
    const VectorStore* const vectors = dist.vectors;
    const DistanceFn fn = dist.fn;
    const std::size_t stride = dist.stride;
    const bool cosine = dist.cosine;

    while (!candidates.empty()) {
        if ((++steps & 31) == 0 && detail::search_should_stop()) break;  // deadline or cancel: best so far
        const Candidate current = candidates.top();
        if (results.full() && current.distance > results.worst_distance()) break;
        candidates.pop();
        if (!candidates.empty()) prefetch_read(graph.layer0_unchecked(candidates.top().id));
        ++expanded;
        todo.clear();
        const NodeId* const lp = graph.layer0_unchecked(current.id);
        for (std::size_t i = 0; i < m0; ++i) {
            const NodeId neighbor = lp[i];
            if (neighbor == kEmpty) break;
            if (visited.visited(neighbor)) continue;
            if (passes(neighbor)) {
                visited.visit(neighbor);
                todo.push_back(neighbor);
                if (fast_vec && todo.size() <= 3) prefetch_vector(vectors->row_unchecked(neighbor), stride);
            } else {  // look through it once, unscored
                visited.visit(neighbor);
                const NodeId* const lp2 = graph.layer0_unchecked(neighbor);
                for (std::size_t j = 0; j < m0; ++j) {
                    const NodeId second = lp2[j];
                    if (second == kEmpty) break;
                    if (visited.visited(second)) continue;
                    if (passes(second)) {
                        visited.visit(second);
                        todo.push_back(second);
                        if (fast_vec && todo.size() <= 3) prefetch_vector(vectors->row_unchecked(second), stride);
                    }
                }
            }
        }
        const std::size_t todo_n = todo.size();
        computed += todo_n;
        for (std::size_t i = 0; i < todo_n; ++i) {
            if (fast_vec && i + 3 < todo_n) prefetch_vector(vectors->row_unchecked(todo[i + 3]), stride);
            const NodeId n = todo[i];
            const float d = fast_vec ? index_distance(fn(query, vectors->row_unchecked(n), stride), cosine) : dist(n);
            if (results.full() && d >= results.worst_distance()) continue;
            candidates.push({d, n});
            results.push({d, n});
        }
        if (budget && computed >= budget) {  // the caller falls back to an exact scan
            if (over_budget) *over_budget = true;  // GCOVR_EXCL_BR_LINE: defensive: every caller passing a budget passes over_budget
            break;
        }
    }
    if (stats) {
        stats->nodes_visited += expanded;
        stats->distance_computations += computed;
    }
    return results.take_sorted();
}

std::vector<NodeId> HnswIndex::select_neighbors(NodeId base, const std::vector<Candidate>& sorted,
                                                std::size_t max, const float* base_vector) const {
    // Equal distances (identical vectors) in an order that differs for every base
    // node (see pair_hash): otherwise duplicates would become unreachable. Most candidate lists have no ties, and then nothing is reordered.
    bool ties = false;
    for (std::size_t i = 1; i < sorted.size() && !ties; ++i) ties = sorted[i].distance == sorted[i - 1].distance;
    std::vector<Candidate> reordered;
    if (ties) {
        reordered = sorted;
        // std::sort, not stable_sort: stable_sort asks for a buffer with a non-throwing
        // allocation and quietly falls back without it, so a failed allocation would
        // go unreported (found by md50). The order is total, so sort is deterministic.
        std::sort(reordered.begin(), reordered.end(), [&](const Candidate& a, const Candidate& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            const std::uint64_t ta = pair_hash(base, a.id), tb = pair_hash(base, b.id);
            return ta != tb ? ta < tb : a.id < b.id;
        });
    }
    const std::vector<Candidate>& order = ties ? reordered : sorted;

    // Fast direct distance helper bypassing TLS lookups and CodeQueryScope when
    // full vectors are stored and no repair memo is active (the common build path).
    const bool fast_dist = (t_memo.owner != this && !codes_only());
    const bool fast_code_build = (t_memo.owner != this && codes_only() &&
                                  (codec_->kind() == CodecKind::SQ8 || is_rabitq(codec_->kind())));
    const bool fast_direct_build = (t_memo.owner != this && codes_only() && codec_->direct());
    const VectorStore& vs = storage_.vectors();
    const DistanceFn fn = distance_;
    const std::size_t stride = stride_;
    const bool cosine = metric_ == Metric::Cosine;
    const std::size_t cs = (fast_code_build || fast_direct_build) ? codec_->code_size() : 0;
    const std::uint8_t* const code_base = (fast_code_build || fast_direct_build) ? codes_.data() : nullptr;
    thread_local std::vector<float> tl_code_buf, tl_kept_dec, tl_kept_self;
    thread_local std::vector<std::vector<float>> tl_kept_tables;
    auto dist_pair = [&](NodeId a, NodeId b) -> float {
        if (fast_dist) return index_distance(fn(vs.row_unchecked(a), vs.row_unchecked(b), stride), cosine);
        return distance_between(a, b);
    };

    // Copies of the base node itself (distance 0) are exempt from the diversity
    // rule: with one link each, identical vectors were almost all unreachable (591
    // of 600). Distinct neighbors are chosen first, by the usual rule, but only up
    // to the list minus room for the copies (half the list, or all the copies if
    // fewer); copies then fill whatever room remains. So a group of copies among
    // distinct vectors keeps half its links outward (it cannot close itself off),
    // and a group with nothing distinct near it uses its whole list to stay connected.
    thread_local std::vector<NodeId> tl_copies, tl_distinct;
    std::vector<NodeId> copies = std::move(tl_copies);
    std::vector<NodeId> distinct = std::move(tl_distinct);
    copies.clear();
    distinct.clear();
    struct ReturnScratch {
        std::vector<NodeId>& c;
        std::vector<NodeId>& d;
        ~ReturnScratch() {
            tl_copies = std::move(c);
            tl_distinct = std::move(d);
        }
    } return_scratch{copies, distinct};

    for (const Candidate& c : order)
        if (c.distance == 0) copies.push_back(c.id);
    const std::size_t copy_room = std::min(copies.size(), std::max<std::size_t>(1, max / 2));
    distinct.reserve(max);
    // Inner product is not a distance: one vector of large norm is "nearer" to almost every
    // candidate than the base node is, so the usual rule kept a link or two per node and
    // left most of the graph unreachable (mean degree 1.7, 88% unreachable; filtered graph
    // searches found half the right answers). For inner product the rule compares angles
    // instead: c is passed over if a kept neighbor k is closer to it in angle than the base
    // node is, cos(c, k) > cos(c, base), which is dot(c, k) |base| > dot(c, base) |k| (the
    // norm of c cancels). The dot products are the distances already computed (negated).
    const bool angular = metric_ == Metric::InnerProduct;
    // Not stored yet (an insertion decided ahead): the same kernel on the prepared vector,
    // which is what will be stored, gives the same number norm_of would.
    const double base_norm = !angular ? 0.0
                             : base_vector ? std::sqrt(std::max(0.0, -double(index_distance(distance_(base_vector, base_vector, stride_), false))))
                                           : std::sqrt(std::max(0.0, -double(dist_pair(base, base))));
    std::vector<double> kept_norms;
    if (angular) kept_norms.reserve(max);
    for (const Candidate& c : order) {
        if (c.distance == 0) continue;
        if (distinct.size() + copy_room >= max) break;
        // Skip c if an already-kept neighbor is closer to it than the base node is
        // (c is then reachable through that neighbor), or is an exact copy of it.
        bool diverse = true;
        std::optional<float> self;  // c's distance to itself: exactly what a copy of c is at
        const float* const c_row = fast_dist ? vs.row_unchecked(c.id) : nullptr;
        const std::uint8_t* const c_code = code_base ? code_base + std::size_t(c.id) * cs : nullptr;
        for (std::size_t i = 0; i < distinct.size(); ++i) {
            const NodeId k = distinct[i];
            const float between = fast_dist
                ? index_distance(fn(c_row, vs.row_unchecked(k), stride), cosine)
                : fast_code_build
                    ? codec_->distance(tl_kept_tables[i], c_code)
                    : fast_direct_build
                        ? codec_->distance_direct(tl_kept_dec.data() + i * stride, c_code)
                        : distance_between(c.id, k);
            const bool closer = angular ? -between * base_norm > -c.distance * kept_norms[i] : between < c.distance;
            // An exact copy of k gives the kernel the very inputs of c with itself, so the
            // same float: only then can the vectors be the same, and only then are they
            // compared (comparing every pair was 15% of an update's work). The same decision.
            float self_d = 0.0f;
            if (!closer) {
                if (fast_code_build || fast_direct_build) {
                    self_d = tl_kept_self[i];
                } else {
                    if (!self) self = metric_ == Metric::L2 ? 0.0f : dist_pair(c.id, c.id);
                    self_d = *self;
                }
            }
            if (closer || (between == self_d && same_vector(c.id, k))) {
                diverse = false;
                break;
            }
        }
        if (diverse) {
            const std::size_t slot_i = distinct.size();
            distinct.push_back(c.id);
            if (distinct.size() + copy_room < max) {
                if (fast_code_build) {
                    if (tl_kept_tables.size() <= slot_i) tl_kept_tables.resize(slot_i + 1);
                    if (tl_kept_self.size() <= slot_i) tl_kept_self.resize(slot_i + 1);
                    const auto decoded = stored_padded(c.id, tl_code_buf);
                    codec_->prepare(decoded.first(indexed_dim()), tl_kept_tables[slot_i]);
                    tl_kept_self[slot_i] = metric_ == Metric::L2 ? 0.0f
                        : codec_->distance(tl_kept_tables[slot_i], c_code);
                } else if (fast_direct_build) {
                    if (tl_kept_dec.size() < (slot_i + 1) * stride) tl_kept_dec.resize((slot_i + 1) * stride);
                    if (tl_kept_self.size() <= slot_i) tl_kept_self.resize(slot_i + 1);
                    const auto decoded = stored_padded(c.id, tl_code_buf);
                    std::copy_n(decoded.data(), stride, tl_kept_dec.data() + slot_i * stride);
                    tl_kept_self[slot_i] = metric_ == Metric::L2 ? 0.0f
                        : codec_->distance_direct(tl_kept_dec.data() + slot_i * stride, c_code);
                }
            }
            if (angular) kept_norms.push_back(std::sqrt(std::max(0.0, -double(dist_pair(c.id, c.id)))));
        }
    }
    // Inner product: backfill. Angles leave fewer links than the list holds; the nearest of
    // the candidates passed over fill the rest, so no node ends with only a link or two.
    if (angular)
        for (const Candidate& c : order) {
            if (distinct.size() + copy_room >= max) break;
            if (c.distance != 0 && std::find(distinct.begin(), distinct.end(), c.id) == distinct.end()) distinct.push_back(c.id);
        }
    // Nearest first, as callers expect: the copies (distance 0), then the others.
    std::vector<NodeId> kept;
    kept.reserve(max);
    for (std::size_t i = 0; i < copies.size() && kept.size() + distinct.size() < max; ++i) kept.push_back(copies[i]);
    kept.insert(kept.end(), distinct.begin(), distinct.end());
    return kept;
}

void HnswIndex::connect(NodeId node, const std::vector<NodeId>& neighbors, int level, LinkLocks* locks) {
    set_own_links(node, neighbors, level, locks);
    link_back(node, neighbors, level, locks);
}

void HnswIndex::set_own_links(NodeId node, const std::vector<NodeId>& neighbors, int level, LinkLocks* locks) {
    std::unique_lock<std::mutex> own;
    if (locks) own = std::unique_lock<std::mutex>(locks->of(node));
    storage_.graph().set_links(node, level, neighbors);
}

void HnswIndex::link_back(NodeId node, std::span<const NodeId> neighbors, int level, LinkLocks* locks) {
    GraphStorage& graph = storage_.graph();
    const IdMap& ids = storage_.ids();
    const std::size_t capacity = level == 0 ? graph.M0() : graph.M();
    const bool fast_dist = (t_memo.owner != this && !codes_only());
    const bool fast_code_build = (t_memo.owner != this && codes_only() &&
                                  (codec_->kind() == CodecKind::SQ8 || is_rabitq(codec_->kind())));
    const bool fast_direct_build = (t_memo.owner != this && codes_only() && codec_->direct());
    const VectorStore& vs = storage_.vectors();
    const DistanceFn fn = distance_;
    const std::size_t stride = stride_;
    const bool cosine = metric_ == Metric::Cosine;
    const std::size_t cs = (fast_code_build || fast_direct_build) ? codec_->code_size() : 0;
    const std::uint8_t* const code_base = (fast_code_build || fast_direct_build) ? codes_.data() : nullptr;

    thread_local std::vector<Candidate> tl_options;
    thread_local std::vector<float> tl_nb_buf, tl_nb_table;
    std::vector<Candidate> options = std::move(tl_options);
    struct ReturnOptions {
        std::vector<Candidate>& o;
        ~ReturnOptions() { tl_options = std::move(o); }
    } return_options{options};

    for (NodeId neighbor : neighbors) {
        // One list lock at a time, never two: no lock-order deadlock between threads.
        std::unique_lock<std::mutex> guard;
        if (locks) guard = std::unique_lock<std::mutex>(locks->of(neighbor));
        std::span<NodeId> slots = graph.links(neighbor, level);
        const std::size_t count = GraphStorage::count(slots);
        const auto used_end = slots.begin() + static_cast<std::ptrdiff_t>(count);
        if (std::find(slots.begin(), used_end, node) != used_end) continue;  // already linked
        if (count < capacity) {  // room left: just add the reverse link
            slots[count] = node;
            continue;
        }
        // Full: choose the best `capacity` links among the old ones plus `node`,
        // dropping links to removed nodes and stale links on the way.
        options.clear();
        options.reserve(count + 1);
        const float* const nb_row = fast_dist ? vs.row_unchecked(neighbor) : nullptr;
        const float* nb_dec = nullptr;
        if (fast_code_build) {
            const auto decoded = stored_padded(neighbor, tl_nb_buf);
            codec_->prepare(decoded.first(indexed_dim()), tl_nb_table);
        } else if (fast_direct_build) {
            nb_dec = stored_padded(neighbor, tl_nb_buf).data();
        }
        auto dist_nb = [&](NodeId other) -> float {
            if (fast_dist) return index_distance(fn(nb_row, vs.row_unchecked(other), stride), cosine);
            if (fast_code_build) return codec_->distance(tl_nb_table, code_base + std::size_t(other) * cs);
            if (fast_direct_build) return codec_->distance_direct(nb_dec, code_base + std::size_t(other) * cs);
            return distance_between(neighbor, other);
        };
        options.push_back({dist_nb(node), node});
        for (std::size_t i = 0; i < count; ++i) {
            const NodeId c = slots[i];
            if (ids.is_retired_unchecked(c) || (level > 0 && graph.level(c) < level)) continue;  // a batch's pending nodes are kept
            options.push_back({dist_nb(c), c});
        }
        std::sort(options.begin(), options.end());
        graph.set_links(neighbor, level, select_neighbors(neighbor, options, capacity));
    }
}

void HnswIndex::add(std::uint64_t id, std::span<const float> vector, const Metadata& metadata) {
    detail::Timed timed(observed_, "add");
    const std::optional<InsertPlan> plan = plan_insert(id, vector);  // under the shared lock
    const auto guard = lock_.write("add");
    const ChangeLog::Scope logged(log_, log_.begin(walop::kAdd, [&] { return walop::encode_add(id, vector, metadata); }));
    add_unlocked(id, vector, metadata, false, plan ? &*plan : nullptr);
}

void HnswIndex::add_unlocked(std::uint64_t id, std::span<const float> vector, const Metadata& metadata, bool prepared,
                             const InsertPlan* plan, std::span<const float> original) {
    const RngGuard rng_guard(rng_);  // a failed change draws no level
    note_change(id);  // for a running rebuild(); harmless if nothing changes
    // 1. Validate everything before changing anything (or drawing a random level).
    if (prepared) scratch_.prepare(vector, Metric::L2);  // copied exactly (L2 never normalizes): see the header
    else prepare_checked(vector);
    metadata_.validate(metadata);
    if (storage_.ids().find(id)) throw std::invalid_argument("external id already exists");
    if (original.empty()) original = vector;
    reserve_one_more(free_slots_);  // so a failed insert can always hand its slot back

    // 2. Metadata first (into the slot the vector will take), then the vector and
    //    its empty neighbor lists, reusing a free slot if any. All-or-nothing.
    const NodeId slot = free_slots_.empty() ? static_cast<NodeId>(storage_.size()) : free_slots_.back();
    reserve_code(slot);  // may throw: before any change
    const auto undo = metadata_.write(slot, metadata);
    const bool planned = plan_holds(plan, kEmpty, slot);
    const int level = planned ? plan->level : random_level();
    if (planned) rng_ = plan->rng;  // the same draw: the generator is as the plan copied it
    NodeId node;
    try {
        if (!free_slots_.empty()) {
            node = storage_.insert_into(slot, id, scratch_.values(), level, original);
            free_slots_.pop_back();
        } else {
            node = storage_.insert(id, scratch_.values(), level, original);
        }
    } catch (...) {
        metadata_.undo_write(slot, undo);
        throw;
    }
    encode_slot(node);
    ++live_;

    // 3. No live node yet: this one becomes the entry point.
    if (entry_ == kEmpty) {
        entry_ = node;
        max_level_ = level;
        return;
    }

    try {
        link_new_node(node, level, kEmpty, planned ? &plan->chosen : nullptr);
    } catch (...) {
        // Out of memory while linking: the node may be half-linked. Remove it
        // like any other vector: free its ID and put its slot back on the free
        // list. Undo the metadata write fully, including any field or string it
        // created (linking never touches metadata, so this write is the latest).
        storage_.ids().release(id);
        metadata_.undo_write(node, undo);
        --live_;
        free_slots_.push_back(node);  // cannot throw: capacity reserved in step 1
        throw;
    }
    maybe_train();
}

void HnswIndex::add_batch(std::span<const std::uint64_t> ids, std::span<const float> vectors, std::size_t threads,
                          const OperationOptions& options) {
    detail::Timed timed(observed_, "add_batch");
    timed.items = ids.size();
    if (!testing::insert_planning()) {  // tests: all of it under the write lock, as before
        const auto guard = lock_.write("add_batch");
        const ChangeLog::Scope logged(log_, log_.begin(walop::kAddBatch, [&] { return walop::encode_add_batch(ids, vectors, {}); }));
        add_batch_unlocked(ids, vectors, nullptr, threads, options);
        return;
    }
    const auto change = lock_.change("add_batch");  // other changes wait; searches run between its steps
    const ChangeLog::Scope logged(log_, log_.begin(walop::kAddBatch, [&] { return walop::encode_add_batch(ids, vectors, {}); }));
    add_batch_alongside(ids, vectors, nullptr, threads, options);
}

void HnswIndex::add_batch(std::span<const std::uint64_t> ids, std::span<const float> vectors,
                          std::span<const Metadata> metadata, std::size_t threads, const OperationOptions& options) {
    detail::Timed timed(observed_, "add_batch");
    timed.items = ids.size();
    if (metadata.size() != ids.size()) throw std::invalid_argument("add_batch: one metadata entry per vector is required");
    if (!testing::insert_planning()) {  // tests: all of it under the write lock, as before
        const auto guard = lock_.write("add_batch");
        const ChangeLog::Scope logged(log_, log_.begin(walop::kAddBatch, [&] { return walop::encode_add_batch(ids, vectors, metadata); }));
        add_batch_unlocked(ids, vectors, metadata.data(), threads, options);
        return;
    }
    const auto change = lock_.change("add_batch");  // other changes wait; searches run between its steps
    const ChangeLog::Scope logged(log_, log_.begin(walop::kAddBatch, [&] { return walop::encode_add_batch(ids, vectors, metadata); }));
    add_batch_alongside(ids, vectors, metadata.data(), threads, options);
}

void HnswIndex::add_batch_alongside(std::span<const std::uint64_t> ids, std::span<const float> vectors,
                                    const Metadata* metadata, std::size_t threads, const OperationOptions& options) {
    // The caller holds the change token: no other change runs, so links decided between
    // steps are still valid when applied; searches run between the steps and never see the
    // batch until it is published (its slots pending, its IDs unmapped, its metadata unwritten).
    const RngGuard rng_guard(rng_);  // a failed batch draws no levels
    const std::size_t n = ids.size(), d = dim();
    if (vectors.size() != n * d) throw std::invalid_argument("add_batch: expected ids.size() * dim() values");
    if (n == 0) return;
    const Metadata none;
    auto row = [&](std::size_t i) -> const Metadata& { return metadata ? metadata[i] : none; };
    auto vec = [&](std::size_t i) { return vectors.subspan(i * d, d); };
    std::vector<NodeId> nodes;
    std::vector<int> levels;
    std::size_t reuse = 0;
    // The caller's progress function runs between the steps, with no lock held: marked as inside
    // the index, so that a change from it is refused (std::logic_error) as from any other
    // operation's. Otherwise another batch would wait for this one's change token, held by its
    // own thread, for ever, and compact() would renumber the nodes being linked.
    OperationOptions between = options;
    if (options.progress)
        between.progress = [&](std::size_t done, std::size_t total) {
            const IndexLock::Hold inside(lock_);
            options.progress(done, total);
        };
    detail::OperationControl control(between, n);  // progress counts linked vectors; may throw Cancelled
    {   // 1. Validate everything and reserve what publishing and undoing need (one step).
        const auto step = lock_.write("add_batch");
        for (std::uint64_t id : ids) note_change(id);  // for a running rebuild(), before anything changes
        std::unordered_set<std::uint64_t> seen;
        seen.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            prepare_checked(vec(i));
            if (storage_.ids().find(ids[i]) || !seen.insert(ids[i]).second)
                throw std::invalid_argument("add_batch: an ID is already stored or appears twice in the batch");
        }
        if (metadata) metadata_.validate_batch(metadata, n);
        nodes.reserve(n);
        levels.reserve(n);
        free_slots_.reserve(free_slots_.size() + n);
        storage_.ids().reserve_entries(n);
        reuse = std::min(n, free_slots_.size());
        if (n > reuse) {
            const std::size_t total = storage_.size() + (n - reuse);
            storage_.ids().reserve_slots(total);
            storage_.graph().reserve(total);
            reserve_code(static_cast<NodeId>(total - 1));
        }
    }
    try {
        // 2. Vectors that reuse removed slots: one at a time, in the order add_batch has always
        //    used (a reused slot keeps its old links, which searches follow, until it is reused).
        for (std::size_t i = 0; i < reuse; ++i) {
            NodeId slot = 0;
            int level = 0;
            {
                const auto step = lock_.write("add_batch");
                prepare_checked(vec(i));
                slot = free_slots_.back();
                level = random_level();
                storage_.insert_into_unmapped(slot, ids[i], scratch_.values(), level, vec(i));
                storage_.ids().mark_pending(slot);
                free_slots_.pop_back();
                encode_slot(slot);
                nodes.push_back(slot);
                levels.push_back(level);
            }
            // Decided between the steps: no change can intervene (the change token), so the entry
            // point is the same when the decision is applied.
            std::vector<std::vector<NodeId>> decided;
            if (entry_ != kEmpty) decided = decide_levels(slot, level, kEmpty, scratch_.data(), entry_, max_level_, nullptr, nullptr);
            {
                const auto step = lock_.write("add_batch");
                if (entry_ == kEmpty) {
                    entry_ = slot;
                    max_level_ = level;
                } else {
                    link_new_node(slot, level, kEmpty, &decided);
                }
            }
            control.advance();
        }
        // 3. The rest: stored in order, pending, in one step (all storage grows here, so
        //    nothing reallocates while their links are decided).
        if (n > reuse) {
            const auto step = lock_.write("add_batch");
            for (std::size_t i = reuse; i < n; ++i) {
                prepare_checked(vec(i));
                const int level = random_level();
                const NodeId slot = storage_.insert_unmapped(ids[i], scratch_.values(), level, vec(i));
                storage_.ids().mark_pending(slot);
                encode_slot(slot);
                nodes.push_back(slot);
                levels.push_back(level);
                if ((i & 63) == 63) control.check();
            }
        }
        // 4. Their links: decided between steps (in parallel for a chunk, against the graph as
        //    the chunk began, as compact does), applied in a step. When workers > 1 and no node
        //    in the chunk raises max_level_, reverse links are grouped by target neighbor in
        //    exact insertion order and applied in parallel with zero locks — producing the exact
        //    same graph byte for byte regardless of thread count while scaling across cores.
        const std::size_t workers = std::min(effective_threads(threads), n - reuse);
        struct BackEdge {
            NodeId neighbor;
            int level;
            std::uint32_t seq;
            NodeId node;
        };
        std::vector<BackEdge> back_edges;
        std::vector<std::size_t> group_starts;
        for (std::size_t start = reuse; start < n;) {
            const std::size_t linked = live_ + start;
            const std::size_t chunk = workers <= 1 || linked < 1024 ? 1 : std::min<std::size_t>(256, linked / 32);
            const std::size_t end = std::min(n, start + chunk);
            const NodeId entry = entry_;
            const int top = max_level_;
            std::vector<std::vector<std::vector<NodeId>>> decided(end - start);
            if (entry != kEmpty) {
                auto decide = [&](std::size_t j) {
                    if (levels[start + j] > top) return;  // above the graph: linked directly, in the step
                    std::vector<float> buffer;
                    decided[j] = decide_levels(nodes[start + j], levels[start + j], kEmpty,
                                               stored_padded(nodes[start + j], buffer).data(), entry, top, nullptr, nullptr);
                };
                if (end - start > 1) pool_.get(workers)->parallel_for(end - start, decide);
                else decide(0);
            }
            {
                const auto step = lock_.write("add_batch");
                bool any_special = (workers <= 1 || end - start <= 1 || entry_ == kEmpty);
                if (!any_special) {
                    for (std::size_t j = start; j < end; ++j)
                        if (levels[j] > top) { any_special = true; break; }
                }
                if (any_special) {
                    for (std::size_t j = start; j < end; ++j) {
                        if (entry_ == kEmpty) {
                            entry_ = nodes[j];
                            max_level_ = levels[j];
                            continue;
                        }
                        const bool use = levels[j] <= top;
                        std::vector<float> buffer;
                        link_levels(nodes[j], levels[j], kEmpty, stored_padded(nodes[j], buffer).data(), entry_, max_level_, nullptr,
                                    use ? &decided[j - start] : nullptr);
                        if (levels[j] > max_level_) {
                            max_level_ = levels[j];
                            entry_ = nodes[j];
                        }
                    }
                } else {
                    back_edges.clear();
                    for (std::size_t j = start; j < end; ++j) {
                        const int highest = std::min(levels[j], top);
                        const auto& per_level = decided[j - start];
                        for (int l = highest; l >= 0; --l) {
                            const auto& nbs = per_level[std::size_t(highest - l)];
                            set_own_links(nodes[j], nbs, l, nullptr);
                            for (const NodeId nb : nbs)
                                back_edges.push_back({nb, l, static_cast<std::uint32_t>(j - start), nodes[j]});
                        }
                    }
                    std::sort(back_edges.begin(), back_edges.end(), [](const BackEdge& a, const BackEdge& b) {
                        if (a.neighbor != b.neighbor) return a.neighbor < b.neighbor;
                        if (a.level != b.level) return a.level < b.level;
                        return a.seq < b.seq;
                    });
                    group_starts.clear();
                    for (std::size_t i = 0; i < back_edges.size();) {
                        group_starts.push_back(i);
                        const NodeId nb = back_edges[i].neighbor;
                        while (i < back_edges.size() && back_edges[i].neighbor == nb) ++i;
                    }
                    group_starts.push_back(back_edges.size());
                    const std::size_t groups = group_starts.size() - 1;
                    if (groups > 0) {
                        pool_.get(workers)->parallel_for(groups, [&](std::size_t g) {
                            const std::size_t lo = group_starts[g], hi = group_starts[g + 1];
                            for (std::size_t i = lo; i < hi; ++i) {
                                const BackEdge& e = back_edges[i];
                                link_back(e.node, std::span<const NodeId>(&e.neighbor, 1), e.level, nullptr);
                            }
                        });
                    }
                }
            }
            for (std::size_t j = start; j < end; ++j) control.advance();
            start = end;
        }
        control.finish();  // a throwing progress callback undoes the batch too
        // 5. Publish, in one step: metadata, then the IDs (room reserved: cannot fail), the
        //    pending marks and the count. Searches then see all of the batch at once.
        const auto step = lock_.write("add_batch");
        std::vector<MetadataStore::WriteUndo> undo;
        undo.reserve(n);
        try {
            for (std::size_t k = 0; k < n; ++k) undo.push_back(metadata_.write(nodes[k], row(k)));
        } catch (...) {
            for (std::size_t k = undo.size(); k-- > 0;) metadata_.undo_write(nodes[k], undo[k]);
            throw;
        }
        IdMap& map = storage_.ids();
        for (const NodeId slot : nodes) {
            map.map_unmapped(slot);
            map.publish(slot);
        }
        live_ += n;
        maybe_train();
    } catch (...) {
        roll_back_pending(nodes);
        throw;
    }
}

void HnswIndex::roll_back_pending(const std::vector<NodeId>& nodes) noexcept {
    // Nothing of the batch was visible: its IDs were never mapped, its metadata never written,
    // the count never changed. Its slots are retired (free for later additions; the free list
    // has room), and the graph is repaired around them, best effort, as remove() does.
    const auto step = lock_.write("add_batch");
    IdMap& map = storage_.ids();
    for (std::size_t k = nodes.size(); k-- > 0;) {
        map.retire(nodes[k]);
        free_slots_.push_back(nodes[k]);
    }
    if (entry_ != kEmpty && map.is_deleted(entry_)) choose_new_entry();
    if (!params_.repair_on_remove) return;
    try {
        for (const NodeId node : nodes) repair_neighbors(node);
    } catch (...) {  // GCOVR_EXCL_LINE: needs memory to run out while undoing
    }
}

void HnswIndex::add_batch_unlocked(std::span<const std::uint64_t> ids, std::span<const float> vectors,
                                   const Metadata* metadata, std::size_t threads, const OperationOptions& options) {
    const RngGuard rng_guard(rng_);  // a failed batch draws no levels
    const std::size_t n = ids.size(), d = dim();
    if (vectors.size() != n * d) throw std::invalid_argument("add_batch: expected ids.size() * dim() values");
    if (n == 0) return;
    for (std::uint64_t id : ids) note_change(id);  // for a running rebuild(), before anything changes
    const Metadata none;  // for batches without metadata
    auto row = [&](std::size_t i) -> const Metadata& { return metadata ? metadata[i] : none; };
    auto vec = [&](std::size_t i) { return vectors.subspan(i * d, d); };

    // 1. Validate everything before changing anything (or drawing a random level).
    {
        std::unordered_set<std::uint64_t> seen;
        seen.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            prepare_checked(vec(i));
            if (storage_.ids().find(ids[i]) || !seen.insert(ids[i]).second)
                throw std::invalid_argument("add_batch: an ID is already stored or appears twice in the batch");
        }
        if (metadata) metadata_.validate_batch(metadata, n);
    }

    // 2. Reserve everything a rollback needs, so undoing a failure cannot fail.
    std::vector<NodeId> nodes;
    std::vector<int> levels;
    std::vector<MetadataStore::WriteUndo> undo;
    nodes.reserve(n);
    levels.reserve(n);
    undo.reserve(n);
    free_slots_.reserve(free_slots_.size() + n);

    const std::size_t reuse = std::min(n, free_slots_.size());
    if (n > reuse) reserve_code(static_cast<NodeId>(storage_.size() + (n - reuse) - 1));  // codes for every appended vector
    detail::OperationControl control(options, n);  // progress counts linked vectors; may throw Cancelled
    try {
        // 3. Vectors that reuse removed slots: one at a time, exactly as add() does,
        //    since a reused slot keeps its old links (other nodes route through it)
        //    until the moment it is reused.
        for (std::size_t i = 0; i < reuse; ++i) {
            prepare_checked(vec(i));
            const NodeId slot = free_slots_.back();
            undo.push_back(metadata_.write(slot, row(i)));
            const int level = random_level();
            try {
                storage_.insert_into(slot, ids[i], scratch_.values(), level, vec(i));
            } catch (...) {
                metadata_.undo_write(slot, undo.back());
                undo.pop_back();
                throw;
            }
            free_slots_.pop_back();
            encode_slot(slot);
            nodes.push_back(slot);
            levels.push_back(level);
            ++live_;
            if (entry_ == kEmpty) {
                entry_ = slot;
                max_level_ = level;
            } else {
                link_new_node(slot, level);
            }
            control.advance();
        }

        // 4. The rest: store every vector, its metadata and its empty link lists,
        //    appended in order, with levels drawn in order. Nothing links to them
        //    yet, so the graph does not change. All storage grows here, so nothing
        //    reallocates while threads link in step 5.
        for (std::size_t i = reuse; i < n; ++i) {
            prepare_checked(vec(i));
            const auto slot = static_cast<NodeId>(storage_.size());
            undo.push_back(metadata_.write(slot, row(i)));
            const int level = random_level();
            try {
                storage_.insert(ids[i], scratch_.values(), level, vec(i));
            } catch (...) {
                metadata_.undo_write(slot, undo.back());
                undo.pop_back();
                throw;
            }
            encode_slot(slot);
            nodes.push_back(slot);
            levels.push_back(level);
            ++live_;
            if ((i & 63) == 63) control.check();
        }

        // 5. Link them, from their stored vectors (already normalized for cosine).
        const std::size_t count = n - reuse;
        const std::size_t workers = std::min(effective_threads(threads), count);
        if (workers <= 1) {
            for (std::size_t i = reuse; i < n; ++i) {
                if (entry_ == kEmpty) {
                    entry_ = nodes[i];
                    max_level_ = levels[i];
                    control.advance();
                    continue;
                }
                std::vector<float> buffer;
                link_levels(nodes[i], levels[i], kEmpty, stored_padded(nodes[i], buffer).data(), entry_,
                            max_level_, nullptr);
                if (levels[i] > max_level_) {
                    max_level_ = levels[i];
                    entry_ = nodes[i];
                }
                control.advance();
            }
        } else {
            auto locks = std::make_unique<LinkLocks>(kLinkStripes);
            pool_.get(workers)->parallel_for(count, [&](std::size_t i) {
                link_concurrently(nodes[reuse + i], levels[reuse + i], *locks);
                control.advance();  // may throw Cancelled: the pool stops, then everything is rolled back
            });
        }
        control.finish();  // inside: a throwing progress callback rolls the batch back too
    } catch (...) {
        roll_back_batch(ids, nodes, undo);
        throw;
    }
    maybe_train();
}

void HnswIndex::link_concurrently(NodeId node, int level, LinkLocks& locks) {
    std::unique_lock<std::mutex> top(locks.top);
    if (entry_ == kEmpty) {  // the very first vector of an empty index
        entry_ = node;
        max_level_ = level;
        return;
    }
    const NodeId entry = entry_;
    const int top_level = max_level_;
    // As in hnswlib: a node that raises the top level keeps `top` while it links,
    // so two such nodes cannot each build an upper level the other cannot reach.
    if (level <= top_level) top.unlock();
    std::vector<float> buffer;  // codes only: this thread's copy of the node, decoded
    link_levels(node, level, kEmpty, stored_padded(node, buffer).data(), entry, top_level, &locks);
    if (level > top_level) {  // still holding `top`
        max_level_ = level;
        entry_ = node;
    }
}

void HnswIndex::roll_back_batch(std::span<const std::uint64_t> ids, const std::vector<NodeId>& nodes,
                                const std::vector<MetadataStore::WriteUndo>& undo) noexcept {
    // 1. Remove every node of the batch. Newest first, so each metadata undo
    //    removes exactly what its write created. Nothing here allocates (the free
    //    list was reserved in step 2), so this part always completes.
    for (std::size_t k = nodes.size(); k-- > 0;) {
        storage_.ids().release(ids[k]);
        metadata_.undo_write(nodes[k], undo[k]);
        --live_;
        free_slots_.push_back(nodes[k]);
    }
    if (entry_ != kEmpty && storage_.ids().is_deleted(entry_)) choose_new_entry();

    // 2. Repair around them, as remove() does, best effort. All of them are
    //    removed by now, so no repair links to another node of the batch. If
    //    memory is still short, stop: removed nodes stay traversable and every
    //    list touched so far is valid, so the graph is valid either way.
    if (!params_.repair_on_remove) return;
    try {
        for (NodeId node : nodes) repair_neighbors(node);
    } catch (...) {  // GCOVR_EXCL_LINE: the allocation hook fails one allocation per attempt
    }
}

void HnswIndex::link_new_node(NodeId node, int level, NodeId ignore, const std::vector<std::vector<NodeId>>* decided) {
    link_levels(node, level, ignore, scratch_.data(), entry_, max_level_, nullptr, decided);
    // 6. A node higher than all others becomes the new entry point.
    if (level > max_level_) {
        max_level_ = level;
        entry_ = node;
    }
}

std::vector<std::vector<NodeId>> HnswIndex::decide_levels(NodeId node, int level, NodeId ignore, const float* query, NodeId entry,
                                                          int top, LinkLocks* locks, const float* base_vector) const {
    // `ignore` (the old version of an updated vector) is traversed but never
    // chosen as a neighbor, since it is about to be removed.
    Eligibility eligible{&storage_.ids(), nullptr, nullptr, ignore};
    eligible.include_pending = true;  // a batch's pending nodes are candidates too
    const bool fast_code_build = codes_only() && (codec_->kind() == CodecKind::SQ8 || is_rabitq(codec_->kind()));
    thread_local std::vector<float> tl_build_table;
    CodeQuery code_query{this, codec_.get(), &tl_build_table, codes_.data(), fast_code_build ? codec_->code_size() : 0};
    std::optional<CodeQueryScope> code_scope;
    if (fast_code_build) {
        codec_->prepare(std::span<const float>(query, indexed_dim()), tl_build_table);
        code_scope.emplace(&code_query);
    }
    // 4. Greedy descent through the levels above the new node's level.
    Candidate current{distance_to(query, entry), entry};
    for (int l = top; l > level; --l) current = greedy_closest(query, current, l, node, locks);

    // 5. On each shared level, find candidates, pick neighbors, link both ways.
    //    In parallel linking (locks), every level is decided first and the node is
    //    published only when complete: its own lists are set, and only then do
    //    other nodes link to it. Until then no other thread can reach it, so none
    //    sees a half-linked node or writes a link that would later be overwritten.
    //    (Deferring changes nothing else: each level's search starts from the
    //    previous level's results, never from links this node created.)
    auto visited = visited_pool_.acquire(std::max<std::size_t>(storage_.size(), std::size_t(node) + 1));  // the node's own slot too: a plan's or a batch's may lie beyond the stored ones, and the search marks it
    std::vector<Candidate> entries{current};
    std::vector<std::vector<NodeId>> chosen;  // per level, top-down
    for (int l = std::min(level, top); l >= 0; --l) {
        // Removed nodes are traversed but not chosen as neighbors (as in hnswlib),
        // so new nodes do not waste link slots on them.
        std::vector<Candidate> found =
            search_level(query, entries, params_.ef_construction, l, *visited, node, eligible, nullptr, locks);
        if (found.empty()) {
            // Every node reachable from here is removed (possible after many
            // removals without repair). Search again from the entry point too,
            // which is always live, so the new node links to live nodes.
            entries.push_back({distance_to(query, entry), entry});
            found = search_level(query, entries, params_.ef_construction, l, *visited, node, eligible, nullptr, locks);
        }
        if (found.empty() && ignore != kEmpty) {
            // Updating, and the old version is the only live node reachable: link
            // through it as a last resort. After it is retired it stays
            // traversable, bridging to the new version, which would otherwise
            // have no links at all and could never be found.
            found = search_level(query, entries, params_.ef_construction, l, *visited, node, linkable(), nullptr, locks);
        }
        chosen.push_back(select_neighbors(node, found, params_.M, base_vector));
        if (!found.empty()) entries = std::move(found);  // empty only when updating the only vector
    }
    return chosen;
}

void HnswIndex::link_levels(NodeId node, int level, NodeId ignore, const float* query, NodeId entry, int top,
                            LinkLocks* locks, const std::vector<std::vector<NodeId>>* decided) {
    // Every level is decided first, then linked, top-down. Deciding never reads a link this
    // node creates (each level's search starts from the previous level's results, and
    // linking on one level changes no other level), so this is the graph that linking each
    // level as soon as it was decided gave. A decision made ahead, under the shared lock
    // (add, update and upsert: plan_insert), is applied the same way.
    std::vector<std::vector<NodeId>> own;
    if (!decided) {
        own = decide_levels(node, level, ignore, query, entry, top, locks, nullptr);
        decided = &own;
    }
    const int highest = std::min(level, top);
    if (locks) {  // parallel: the node is published only when complete
        for (int l = highest; l >= 0; --l) set_own_links(node, (*decided)[std::size_t(highest - l)], l, locks);
        for (int l = highest; l >= 0; --l) link_back(node, (*decided)[std::size_t(highest - l)], l, locks);
    } else {
        for (int l = highest; l >= 0; --l) connect(node, (*decided)[std::size_t(highest - l)], l);
    }
}

std::optional<HnswIndex::InsertPlan> HnswIndex::plan_insert(std::uint64_t id, std::span<const float> vector) const {
    // Under the shared lock, alongside searches: the vector prepared, the level drawn from a
    // copy of the generator, the slot it will take, and every level's neighbors chosen.
    // Invalid input, an empty or codes-only index: no plan, and the insertion reports or does
    // it all under the write lock, as without one (so a rejected change is still logged as
    // aborted). Out of memory is reported here: nothing has changed yet. Inside another index
    // operation, nothing is planned: the write lock refuses the change, as it always did.
    if (IndexLock::inside_any()) return std::nullopt;
    try {
        if (!testing::insert_planning()) return std::nullopt;
        const auto guard = lock_.read();
        if (entry_ == kEmpty || codes_only()) return std::nullopt;
        InsertPlan plan{lock_.writes(), kEmpty, 0, 0, rng_, PreparedVector(indexed_dim()), {}, {}, {}};
        if (const auto old = storage_.ids().find(id)) plan.ignore = *old;
        prepare_truncated(plan.vector, vector, dim(), metric_);
        if (codec_ && codec_->trained()) codec_->check(plan.vector.values());
        plan.level = random_level(plan.rng);
        plan.slot = free_slots_.empty() ? static_cast<NodeId>(storage_.size()) : free_slots_.back();
        plan.chosen = decide_levels(plan.slot, plan.level, plan.ignore, plan.vector.data(), entry_, max_level_, nullptr, plan.vector.data());
        if (plan.ignore != kEmpty && params_.repair_on_remove) {  // an update: its repair's distances, ahead
            std::vector<std::pair<std::uint64_t, float>> recorded;
            {
                const MemoScope recording(MemoState{this, &recorded, nullptr});
                simulate_repair(plan.ignore, plan.relinks);
            }
            plan.repair.build(recorded);
        }
        return plan;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (...) {
        return std::nullopt;
    }
}

bool HnswIndex::plan_holds(const InsertPlan* plan, NodeId ignore, NodeId slot) const {
    // The caller holds the write lock: no change since the plan means the graph, the entry
    // point, the free slots and the generator are as the plan saw them.
    if (!plan || plan->writes != lock_.writes() || plan->ignore != ignore || plan->slot != slot) return false;
    const auto a = plan->vector.values(), b = scratch_.values();
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) {
        return std::memcmp(&x, &y, sizeof x) == 0;  // the very same bits, as prepared now
    });
}

std::vector<NodeId> HnswIndex::live_neighbors(NodeId node, int level) const {
    const GraphStorage& graph = storage_.graph();
    std::vector<NodeId> around;
    for (NodeId nb : graph.links(node, level)) {
        if (nb == kEmpty) break;
        // Coverage: nb == node is impossible (lists never contain self-links).
        if (nb != node && !storage_.ids().is_deleted(nb) && graph.level(nb) >= level) around.push_back(nb);  // GCOVR_EXCL_BR_LINE
    }
    return around;
}

std::vector<NodeId> HnswIndex::rechosen_links(NodeId n, NodeId node, int level, const std::vector<NodeId>& around) const {
    const GraphStorage& graph = storage_.graph();
    const IdMap& ids = storage_.ids();
    std::vector<Candidate> options;
    auto consider = [&](NodeId c) {
        if (c == n || c == node || ids.is_deleted(c) || graph.level(c) < level) return;
        options.push_back({distance_between(n, c), c});
    };
    for (NodeId c : graph.links(n, level)) {
        if (c == kEmpty) break;
        consider(c);
    }
    for (NodeId c : around) consider(c);
    sort_unique_nodes(options);
    return select_neighbors(n, options, level == 0 ? graph.M0() : graph.M());
}

void HnswIndex::simulate_repair(NodeId node, std::vector<InsertPlan::Relink>& relinks) const {
    // repair_neighbors as it would run now, writing nothing: what it reads, and so every
    // distance it computes (recorded by the caller), on the graph as it is. The real repair
    // then finds them recorded, but for pairs with the new version, which it computes.
    const GraphStorage& graph = storage_.graph();
    for (int l = 0; l <= graph.level(node); ++l) {
        const std::vector<NodeId> around = live_neighbors(node, l);
        for (NodeId n : around) {
            const auto list = graph.links(n, l);
            relinks.push_back({l, n, std::vector<NodeId>(list.begin(), list.begin() + std::ptrdiff_t(GraphStorage::count(list))),
                               rechosen_links(n, node, l, around)});
        }
        for (NodeId x : around)
            for (NodeId n : around)
                if (n != x) (void)distance_between(n, x);
    }
}

void HnswIndex::repair_neighbors(NodeId node, const std::vector<InsertPlan::Relink>* decided, NodeId fresh) {
    // `decided`: an update's repair decided ahead, consumed in this loop's order. A decision
    // holds only if its every input is as it was: the neighbor's list unchanged, and no list
    // read (the neighbor's, or the removed node's, which every decision on its level reads)
    // naming `fresh`, the new version's slot: a removed node's slot when decided (passed
    // over), the new version now (taken). The same entry, another node: decided again.
    std::size_t next = 0;
    GraphStorage& graph = storage_.graph();
    for (int l = 0; l <= graph.level(node); ++l) {
        const std::vector<NodeId> around = live_neighbors(node, l);
        const std::size_t capacity = l == 0 ? graph.M0() : graph.M();
        const auto own = graph.links(node, l);
        const bool level_holds = std::find(own.begin(), own.end(), fresh) == own.end();
        for (NodeId n : around) {
            if (decided && next < decided->size() && (*decided)[next].level == l && (*decided)[next].node == n) {
                const InsertPlan::Relink& r = (*decided)[next++];
                const auto list = graph.links(n, l);
                const std::size_t count = GraphStorage::count(list);
                if (level_holds && count == r.before.size() && std::equal(r.before.begin(), r.before.end(), list.begin()) &&
                    std::find(r.before.begin(), r.before.end(), fresh) == r.before.end()) {
                    graph.set_links(n, l, r.after);  // every input as decided: the same list
                    continue;
                }
            }
            graph.set_links(n, l, rechosen_links(n, node, l, around));
        }
        // Each former neighbor lost an incoming link (the removed node's), and the
        // diversity rule above can leave one with none from this group: under
        // update churn such vectors became unreachable (see the project notes).
        // Give each one a link back from its nearest group member, if that member
        // has a free slot: never in place of another link, which could cut some
        // other vector's last incoming link (measured: replacing gained nothing more).
        for (NodeId x : around) {
            bool linked = false;
            NodeId host = kEmpty;
            float nearest = 0;
            for (NodeId n : around) {
                if (n == x) continue;
                const auto slots = graph.links(n, l);
                const std::size_t count = GraphStorage::count(slots);
                if (std::find(slots.begin(), slots.begin() + std::ptrdiff_t(count), x) != slots.begin() + std::ptrdiff_t(count)) {
                    linked = true;
                    break;
                }
                const float d = distance_between(n, x);
                if (host == kEmpty || d < nearest) {
                    host = n;
                    nearest = d;
                }
            }
            if (linked || host == kEmpty) continue;  // already linked, or alone
            // Written into the first empty slot: nothing here allocates, so this
            // step cannot fail. (It runs after every neighbor was re-linked without
            // the removed node; failing here would abandon an update whose old
            // version no longer had any incoming link.)
            const auto slots = graph.links(host, l);
            const std::size_t count = GraphStorage::count(slots);
            if (count < capacity && count < slots.size()) slots[count] = x;
        }
    }
}

void HnswIndex::choose_new_entry() {
    entry_ = kEmpty;
    max_level_ = -1;
    const IdMap& ids = storage_.ids();
    const GraphStorage& graph = storage_.graph();
    for (NodeId n = 0; n < storage_.size(); ++n) {
        if (!ids.is_deleted(n) && graph.level(n) > max_level_) {
            max_level_ = graph.level(n);
            entry_ = n;
        }
    }
}

bool HnswIndex::remove(std::uint64_t id) {
    detail::Timed timed(observed_, "remove");
    const auto guard = lock_.write("remove");
    IdMap& ids = storage_.ids();
    const auto node = ids.find(id);
    if (!node) return timed.none();
    const ChangeLog::Scope logged(log_, log_.begin(walop::kRemove, [&] { return walop::encode_ids(std::span<const std::uint64_t>(&id, 1)); }));
    note_change(id);
    reserve_one_more(free_slots_);  // may throw; nothing changed yet

    // Repair first, while the node is still live: if memory runs out here, the
    // vector simply stays stored and every list touched so far is still valid.
    if (params_.repair_on_remove) repair_neighbors(*node);

    // From here on nothing can throw.
    ids.release(id);
    metadata_.clear(*node);
    --live_;
    ++removals_since_upkeep_;
    free_slots_.push_back(*node);
    if (*node == entry_) choose_new_entry();
    maybe_auto_compact();
    return true;
}

bool HnswIndex::update(std::uint64_t id, std::span<const float> vector) { return update_row(id, vector, nullptr); }
bool HnswIndex::update(std::uint64_t id, std::span<const float> vector, const Metadata& metadata) { return update_row(id, vector, &metadata); }

bool HnswIndex::update_row(std::uint64_t id, std::span<const float> vector, const Metadata* metadata) {
    detail::Timed timed(observed_, "update");
    const std::optional<InsertPlan> plan = plan_insert(id, vector);  // under the shared lock
    const auto guard = lock_.write("update");
    // No existence check first: invalid input is rejected even for an unknown ID
    // (an unknown ID is logged, and replays as a no-op).
    const ChangeLog::Scope logged(log_, log_.begin(walop::kUpdate, [&] { return walop::encode_update(id, vector, metadata); }));
    return replace(id, vector, metadata, plan ? &*plan : nullptr) || timed.none();  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
}

bool HnswIndex::upsert(std::uint64_t id, std::span<const float> vector) { return upsert(id, vector, plan_upsert(id, vector)); }

HnswIndex::UpsertPlan HnswIndex::plan_upsert(std::uint64_t id, std::span<const float> vector) const {
    UpsertPlan p;
    p.owner_ = this;
    p.id_ = id;
    p.plan_ = plan_insert(id, vector);  // under the shared lock
    return p;
}

bool HnswIndex::upsert(std::uint64_t id, std::span<const float> vector, const UpsertPlan& prepared) {
    detail::Timed timed(observed_, "upsert");
    // Another index's plan, or another ID's, is not this insertion's: done directly then.
    const InsertPlan* const plan = prepared.owner_ == this && prepared.id_ == id && prepared.plan_ ? &*prepared.plan_ : nullptr;
    return upsert_row(id, vector, nullptr, plan);
}

bool HnswIndex::upsert(std::uint64_t id, std::span<const float> vector, const Metadata& metadata) {
    detail::Timed timed(observed_, "upsert");
    const std::optional<InsertPlan> plan = plan_insert(id, vector);  // under the shared lock
    return upsert_row(id, vector, &metadata, plan ? &*plan : nullptr);
}

bool HnswIndex::upsert_row(std::uint64_t id, std::span<const float> vector, const Metadata* metadata, const InsertPlan* plan) {
    const auto guard = lock_.write("upsert");  // one lock across both steps: atomic
    const bool exists = storage_.ids().find(id).has_value();  // logged as what it does: an update or an add
    const Metadata none;
    const Metadata& given = metadata ? *metadata : none;
    const ChangeLog::Scope logged(log_, log_.begin(exists ? walop::kUpdate : walop::kAdd, [&] {
        return exists ? walop::encode_update(id, vector, metadata) : walop::encode_add(id, vector, given);
    }));
    if (replace(id, vector, metadata, plan)) return false;
    add_unlocked(id, vector, given, false, plan);
    return true;
}

bool HnswIndex::replace(std::uint64_t id, std::span<const float> vector, const Metadata* metadata, const InsertPlan* plan) {
    const RngGuard rng_guard(rng_);  // a failed change draws no level
    // 1. Validate everything before changing anything.
    prepare_checked(vector);
    if (metadata) metadata_.validate(*metadata);
    IdMap& ids = storage_.ids();
    const auto found = ids.find(id);
    if (!found) return false;
    note_change(id);
    const NodeId old = *found;
    reserve_one_more(free_slots_);  // room for the old slot (or an abandoned new one)

    // 2. Build the new version in another slot. The old one stays live and
    //    findable throughout, so any failure below leaves it untouched.
    const Metadata md = metadata ? *metadata : metadata_.read(old);
    const bool reuse = !free_slots_.empty();
    const NodeId slot = reuse ? free_slots_.back() : static_cast<NodeId>(storage_.size());
    reserve_code(slot);  // may throw: before any change
    const auto undo = metadata_.write(slot, md);
    const bool planned = plan_holds(plan, old, slot);
    const int level = planned ? plan->level : random_level();
    if (planned) rng_ = plan->rng;  // the same draw: the generator is as the plan copied it
    try {
        if (reuse) storage_.insert_into_unmapped(slot, id, scratch_.values(), level, vector);
        else storage_.insert_unmapped(id, scratch_.values(), level, vector);
        encode_slot(slot);
    } catch (...) {
        metadata_.undo_write(slot, undo);
        throw;
    }

    // 3. Link the new version (never to the old one), then repair the graph
    //    around the old one while it is still live, as remove() does.
    const NodeId saved_entry = entry_;
    const int saved_max_level = max_level_;
    try {
        link_new_node(slot, level, old, planned ? &plan->chosen : nullptr);
        if (params_.repair_on_remove) {
            const MemoScope known(planned ? MemoState{this, nullptr, &plan->repair} : MemoState{});
            repair_neighbors(old, planned ? &plan->relinks : nullptr, slot);
        }
    } catch (...) {
        // Abandon the new version like a failed insert. Links made so far are
        // valid; the repair only re-chose neighbors' links.
        ids.retire(slot);
        metadata_.undo_write(slot, undo);
        entry_ = saved_entry;
        max_level_ = saved_max_level;
        if (!reuse) free_slots_.push_back(slot);  // cannot throw: reserved in step 1
        throw;
    }

    // 4. Commit: the ID now finds the new version; the old slot is freed.
    //    Nothing below can throw.
    ids.repoint(id, slot);
    ids.retire(old);
    metadata_.clear(old);
    if (reuse) free_slots_.pop_back();
    free_slots_.push_back(old);
    if (old == entry_) choose_new_entry();
    ++updates_since_upkeep_;
    maybe_auto_compact();
    return true;
}

bool HnswIndex::contains(std::uint64_t id) const {
    const auto guard = lock_.read();
    return storage_.ids().find(id).has_value();
}

Record HnswIndex::record(NodeId slot, bool with_vector, bool with_metadata) const {
    Record r;
    r.id = storage_.ids().external(slot);
    if (with_vector) {
        r.vector = read_back(slot);
    }
    if (with_metadata) r.metadata = metadata_.read(slot);
    return r;
}

std::optional<std::vector<SearchResult>> HnswIndex::search_by_id(std::uint64_t id, std::size_t k, std::size_t ef,
                                                                 const SearchOptions& options, bool include_self) const {
    const auto guard = lock_.read();  // the search below nests inside this read: the vector cannot change
    const auto node = storage_.ids().find(id);
    if (!node) return std::nullopt;
    const std::vector<float> v = as_input(*node);  // prepared again by search, as when stored
    if (include_self || k == 0) return search(v, k, ef, options);
    const std::size_t want = k == SIZE_MAX ? k : k + 1;  // one more, in case the record itself is among them
    auto results = search(v, want, std::max(ef, want), options);
    std::erase_if(results, [&](const SearchResult& r) { return r.id == id; });
    if (results.size() > k) results.resize(k);
    return results;
}

void HnswIndex::reserve_code(NodeId slot) {
    if (!codec_ || !codec_->trained()) return;
    const std::size_t needed = (std::size_t(slot) + 1) * codec_->code_size();
    if (codes_.size() < needed) {
        // Capacity grows geometrically, but only the codes in use are written: reserve()
        // leaves the rest untouched (not resident), where resize() would zero-fill it.
        if (codes_.capacity() < needed) codes_.reserve(std::max(needed, codes_.capacity() + codes_.capacity() / 2));
        codes_.resize(needed);
    }
}

void HnswIndex::encode_slot(NodeId slot) {
    // From the vector just prepared and stored (scratch_): with codes only there
    // are no stored floats to read back.
    if (!codec_ || !codec_->trained()) return;
    std::uint8_t* to = codes_.data() + std::size_t(slot) * codec_->code_size();
    if (code_given_) std::copy_n(code_given_, codec_->code_size(), to);  // compaction or rebuild: kept exactly
    else codec_->encode(scratch_.values(), to);
}

void HnswIndex::maybe_train() noexcept {
    const QuantizationParams& q = params_.quantization;
    if (!codec_ || codec_->trained() || q.train_after == 0 || live_ < q.train_after) return;
    try {
        train_codec_unlocked();
    } catch (...) {  // out of memory: stay untrained (searches use full precision) and try again on a later add
    }
}

void HnswIndex::train_codec_unlocked() {
    if (!codec_) throw std::logic_error("train_codec: this index has no codec (see HnswParams::quantization)");
    if (live_ == 0) throw std::invalid_argument("train_codec: the index is empty");
    // Codes only: the floats are gone, and training from decoded vectors can only
    // lose information (one bad sample would collapse every code for good).
    if (codes_only()) throw std::logic_error("train_codec: this index keeps only codes; training again from decoded vectors could only lose precision");
    // A deterministic sample of at most 100,000 live vectors, evenly spaced.
    std::vector<NodeId> live;
    live.reserve(live_);
    for (NodeId n = 0; n < storage_.size(); ++n)
        if (!storage_.ids().is_deleted(n)) live.push_back(n);
    const std::size_t take = std::min<std::size_t>(live.size(), 100000), d = indexed_dim();
    std::vector<float> sample(take * d);
    for (std::size_t i = 0; i < take; ++i) {
        const auto v = stored_copy(live[i * live.size() / take]);  // decoded, with codes only
        std::copy(v.begin(), v.end(), sample.begin() + std::ptrdiff_t(i * d));
    }
    auto trained = make_codec(codec_->kind(), d, metric_, params_.quantization.pq_subspaces);
    trained->train(sample);
    std::vector<std::uint8_t> codes(storage_.size() * trained->code_size());
    for (NodeId n = 0; n < storage_.size(); ++n) trained->encode(stored_copy(n), codes.data() + std::size_t(n) * trained->code_size());
    codec_ = std::move(trained);  // commit: moves only, and freeing memory
    codes_ = std::move(codes);
    if (!params_.quantization.keep_full_vectors) storage_.drop_vector_values();  // keep only codes from now on
}

void HnswIndex::train_codec() {
    detail::Timed timed(observed_, "train_codec");
    const auto guard = lock_.write("train_codec");
    timed.items = live_;
    const ChangeLog::Scope logged(log_, log_.begin(walop::kTrainCodec, [] { return std::vector<unsigned char>{}; }));
    train_codec_unlocked();
}

bool HnswIndex::codec_trained() const {
    const auto guard = lock_.read();
    return codec_ && codec_->trained();
}

std::optional<std::vector<std::uint8_t>> HnswIndex::get_code(std::uint64_t id) const {
    const auto guard = lock_.read();
    const auto node = storage_.ids().find(id);
    if (!node || !codec_ || !codec_->trained()) return std::nullopt;
    const std::uint8_t* c = codes_.data() + std::size_t(*node) * codec_->code_size();
    return std::vector<std::uint8_t>(c, c + codec_->code_size());
}

std::vector<float> HnswIndex::as_input(NodeId slot) const {
    std::vector<float> input = read_back(slot);
    input.resize(dim(), 0.0f);  // only when truncating without full vectors
    return input;
}

std::optional<std::vector<float>> HnswIndex::get_vector(std::uint64_t id) const {
    const auto guard = lock_.read();
    const auto node = storage_.ids().find(id);
    if (!node) return std::nullopt;
    return read_back(*node);
}

std::optional<Record> HnswIndex::get(std::uint64_t id) const {
    const auto guard = lock_.read();
    const auto node = storage_.ids().find(id);
    if (!node) return std::nullopt;
    return record(*node, true, true);
}

Page HnswIndex::scan(const ScanOptions& options) const {
    const auto guard = lock_.read();
    if (options.limit == 0) throw std::invalid_argument("scan: limit must be at least 1");
    std::optional<CompiledFilter> compiled;
    if (options.filter) compiled.emplace(*options.filter, metadata_);  // throws for an unknown field under a strict schema
    // Every candidate after the cursor; then the `limit` smallest IDs, in order.
    std::vector<std::pair<std::uint64_t, NodeId>> candidates;
    for (NodeId n = 0; n < storage_.size(); ++n) {
        if (storage_.ids().is_deleted(n)) continue;
        const std::uint64_t id = storage_.ids().external(n);
        if (options.after && id <= *options.after) continue;
        if (compiled && !compiled->matches(n)) continue;
        candidates.emplace_back(id, n);
    }
    const bool more = candidates.size() > options.limit;
    if (more) {
        std::nth_element(candidates.begin(), candidates.begin() + std::ptrdiff_t(options.limit), candidates.end());
        candidates.resize(options.limit);
    }
    std::sort(candidates.begin(), candidates.end());
    Page page;
    page.records.reserve(candidates.size());
    for (const auto& [id, n] : candidates) page.records.push_back(record(n, options.with_vectors, options.with_metadata));
    if (more) page.next = page.records.back().id;
    return page;
}

std::vector<NodeId> HnswIndex::matching_slots(const Filter& filter) const {
    const CompiledFilter compiled(filter, metadata_);  // throws for an unknown field under a strict schema
    const IdMap& ids = storage_.ids();
    std::vector<NodeId> slots;
    if (const auto rows = compiled.candidates()) {  // posting lists: only rows that can match
        for (const NodeId n : *rows)
            if (n < storage_.size() && !ids.is_deleted(n) && compiled.matches(n)) slots.push_back(n);
        return slots;
    }
    std::vector<std::uint8_t> match;  // every row: the filter a column at a time
    compiled.matches_all(static_cast<NodeId>(storage_.size()), match);
    for (NodeId n = 0; n < storage_.size(); ++n)
        if (match[n] && !ids.is_deleted(n)) slots.push_back(n);
    return slots;
}

std::vector<FacetResult> HnswIndex::facets(const std::vector<FacetRequest>& requests, const std::optional<Filter>& filter) const {
    const auto guard = lock_.read();
    if (filter) return count_facets(metadata_, requests, matching_slots(*filter));
    const IdMap& ids = storage_.ids();
    const std::function<std::vector<NodeId>()> all_live = [&] {
        std::vector<NodeId> slots;
        for (NodeId n = 0; n < storage_.size(); ++n)
            if (!ids.is_deleted(n)) slots.push_back(n);
        return slots;
    };
    std::size_t live = 0;
    for (NodeId n = 0; n < storage_.size(); ++n) live += !ids.is_deleted(n);
    return count_facets(metadata_, requests, live, all_live);
}

std::vector<FacetResult> HnswIndex::facets_for(std::span<const std::uint64_t> external, const std::vector<FacetRequest>& requests) const {
    const auto guard = lock_.read();
    const IdMap& ids = storage_.ids();
    std::vector<NodeId> slots;
    std::unordered_set<std::uint64_t> seen;
    for (const std::uint64_t id : external)
        if (seen.insert(id).second)
            if (const auto n = ids.find(id); n && !ids.is_deleted(*n)) slots.push_back(*n);
    return count_facets(metadata_, requests, slots);
}

std::size_t HnswIndex::count_where(const Filter& filter) const {
    const auto guard = lock_.read();
    return matching_slots(filter).size();
}

std::size_t HnswIndex::remove_where(const Filter& filter) {
    detail::Timed timed(observed_, "remove_where");
    const auto guard = lock_.write("remove_where");
    const std::vector<NodeId> slots = matching_slots(filter);
    if (slots.empty()) return timed.items = 0;
    const ChangeLog::Scope logged(log_, log_.begin(walop::kRemoveBatch, [&] {  // logged as the IDs it matched
        std::vector<std::uint64_t> ids;
        for (NodeId n : slots) ids.push_back(storage_.ids().external(n));
        return walop::encode_ids(ids);
    }));
    return timed.items = remove_slots(slots);
}

std::size_t HnswIndex::remove_batch(std::span<const std::uint64_t> ids) {
    detail::Timed timed(observed_, "remove_batch");
    const auto guard = lock_.write("remove_batch");
    const ChangeLog::Scope logged(log_, log_.begin(walop::kRemoveBatch, [&] { return walop::encode_ids(ids); }));
    std::vector<NodeId> slots;
    slots.reserve(ids.size());
    for (std::uint64_t id : ids)
        if (const auto node = storage_.ids().find(id)) slots.push_back(*node);  // unknown IDs are skipped
    sort_unique(slots);  // repeated IDs count once
    return timed.items = remove_slots(slots);
}

std::size_t HnswIndex::remove_slots(const std::vector<NodeId>& slots) {
    if (slots.empty()) return 0;
    for (NodeId n : slots) note_change(storage_.ids().external(n));  // before anything changes
    free_slots_.reserve(free_slots_.size() + slots.size());  // the last step that can fail

    // 1. Remove every match. Nothing here allocates, so this always completes.
    IdMap& ids = storage_.ids();
    const MetadataStore::BulkRemoval bulk(metadata_, slots.size());
    for (NodeId n : slots) {
        ids.release(ids.external(n));
        metadata_.clear(n);
        --live_;
        free_slots_.push_back(n);
    }
    removals_since_upkeep_ += slots.size();
    if (ids.is_deleted(entry_)) choose_new_entry();  // something matched, so there was an entry point

    // 2. Repair around them, as remove() does, best effort. All are removed by
    //    now, so no repair links to another match. If memory runs out, stop:
    //    removed nodes stay traversable, so the graph is valid either way.
    if (params_.repair_on_remove) {
        try {
            for (NodeId n : slots) repair_neighbors(n);
        } catch (const std::bad_alloc&) {  // GCOVR_EXCL_BR_LINE: repair can only fail by running out of memory
        }
    }
    maybe_auto_compact();
    return slots.size();
}

std::size_t HnswIndex::set_metadata_where(const Filter& filter, const Metadata& changes) {
    detail::Timed timed(observed_, "set_metadata_where");
    const auto guard = lock_.write("set_metadata_where");
    metadata_.validate(changes);  // rejected even when nothing matches
    const std::vector<NodeId> slots = matching_slots(filter);
    if (slots.empty()) return timed.items = 0;
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSetMetadataIds, [&] {  // logged as the IDs it matched
        std::vector<std::uint64_t> ids;
        for (NodeId n : slots) ids.push_back(storage_.ids().external(n));
        return walop::encode_set_metadata(ids, changes);
    }));
    for (NodeId n : slots) note_change(storage_.ids().external(n));
    MetadataStore staged = metadata_;  // all or nothing: change a copy, swap it in when complete
    for (NodeId n : slots) staged.update(n, changes);
    metadata_ = std::move(staged);
    return timed.items = slots.size();
}

bool HnswIndex::set_metadata(std::uint64_t id, const Metadata& metadata) {
    detail::Timed timed(observed_, "set_metadata");
    const auto guard = lock_.write("set_metadata");
    const auto node = storage_.ids().find(id);
    if (!node) return timed.none();
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSetMetadata, [&] { return walop::encode_set_metadata(std::span<const std::uint64_t>(&id, 1), metadata); }));
    note_change(id);
    metadata_.update(*node, metadata);
    return true;
}

std::optional<Metadata> HnswIndex::get_metadata(std::uint64_t id) const {
    const auto guard = lock_.read();
    const auto node = storage_.ids().find(id);
    if (!node) return std::nullopt;
    return metadata_.read(*node);
}

std::vector<SearchResult> HnswIndex::search(std::span<const float> query, std::size_t k,
                                            std::size_t ef) const {
    return search(query, k, ef, SearchOptions{});  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
}

Eligibility HnswIndex::eligibility(const SearchOptions& options, std::optional<CompiledFilter>& holder) const {
    if (options.planner) validate(*options.planner);
    if (options.filter && !options.filter->is_all()) holder.emplace(*options.filter, metadata_);
    return Eligibility{&storage_.ids(), holder ? &*holder : nullptr,
                       options.predicate ? &options.predicate : nullptr};
}

std::vector<SearchResult> HnswIndex::search(std::span<const float> query, std::size_t k, std::size_t ef,
                                            const SearchOptions& options) const {
    return detail::observed_search(observed_, k, options, [&](const SearchOptions& o) { return search_now(query, k, ef, o); });
}

std::vector<SearchResult> HnswIndex::search_now(std::span<const float> query, std::size_t k, std::size_t ef,
                                            const SearchOptions& options) const {
    const bool modify = options.modifiers && !options.modifiers->empty();
    if (modify || options.diversity) {  // opt-in: a larger pool, re-scored by metadata and/or diversified
        if (options.diversity && !(*options.diversity >= 0.0 && *options.diversity <= 1.0))
            throw std::invalid_argument("SearchOptions::diversity must be in [0, 1]");
        if (modify) options.modifiers->validate();
        SearchOptions plain = options;
        plain.modifiers.reset();
        plain.diversity.reset();
        const std::size_t pool = modify ? options.modifiers->pool_for(k) : default_pool(k);
        std::vector<SearchResult> found = search(query, pool, std::max(ef, pool), plain);
        const auto relevance = [&](float d) { return relevance_from_distance(d, metric_); };
        if (modify) {
            // The size first: function arguments are evaluated in no fixed order, and
            // moving `found` before reading its size kept nothing (found by CI: Clang
            // evaluates left to right, GCC right to left).
            const std::size_t all = found.size();
            found = rescored(std::move(found), all, *options.modifiers, [&](std::uint64_t id) { return get_metadata(id); }, relevance);
        }
        else for (SearchResult& r : found) r.score = static_cast<float>(relevance(r.distance));
        if (!options.diversity) {
            if (found.size() > k) found.resize(k);
            return found;
        }
        std::vector<double> rel(found.size());
        std::vector<std::optional<std::vector<float>>> vectors(found.size());
        for (std::size_t i = 0; i < found.size(); ++i) {
            rel[i] = found[i].score;
            vectors[i] = get_vector(found[i].id);
        }
        std::vector<SearchResult> chosen;
        for (const std::size_t i : mmr_order(rel, vectors, k, *options.diversity)) chosen.push_back(found[i]);
        return chosen;
    }
    const auto guard = lock_.read();
    const detail::SearchStopScope stop(options, options.stats);  // records stopped_early last
    // Re-entrant thread-local PreparedVector: avoids aligned heap allocation on every query.
    thread_local std::optional<PreparedVector> tl_query;
    std::optional<PreparedVector> q_holder;
    if (tl_query && tl_query->dim() == indexed_dim()) {
        q_holder.emplace(std::move(*tl_query));
        tl_query.reset();
    } else {
        q_holder.emplace(indexed_dim());
    }
    struct ReturnQuery {
        std::optional<PreparedVector>& holder;
        ~ReturnQuery() {
            if (!tl_query && holder) tl_query.emplace(std::move(*holder));
        }
    } return_query{q_holder};
    PreparedVector& q = *q_holder;
    prepare_truncated(q, query, dim(), metric_);  // validates even when the index is empty
    std::optional<CompiledFilter> compiled;
    Eligibility eligible = eligibility(options, compiled);
    std::vector<NodeId> rows;
    restrict_to(options, rows, eligible);
    SearchStats stats;
    const Effort how = effort(options, k, ef, eligible.filtered());
    auto results = search_impl(q.data(), k, how.ef, eligible, how.strategy,
                               options.planner ? *options.planner : planner_, stats, nullptr, how.stop_ratio);
    if (options.stats) *options.stats = stats;
    return results;
}

void HnswIndex::restrict_to(const SearchOptions& options, std::vector<NodeId>& rows, Eligibility& eligible) const {
    if (!options.among) return;  // the rows of the IDs given: unknown IDs dropped, removed ones by eligibility
    rows.reserve(options.among->size());
    for (const std::uint64_t id : *options.among)
        if (const auto slot = storage_.ids().find(id)) rows.push_back(*slot);
    sort_unique(rows);
    eligible.rows = &rows;
}

std::vector<Candidate> HnswIndex::exact_scan(const float* query, std::size_t k, const Eligibility& eligible,
                                             SearchStats& stats) const {
    const NodeDistance dist = node_distance(query);
    TopK top(k);
    std::size_t visited = 0;
    auto visit = [&](NodeId n) {
        ++visited;
        if (!eligible(n)) return;
        ++stats.distance_computations;
        top.push({dist(n), n});
    };
    if (eligible.rows) {  // SearchOptions::among: only the rows given
        for (std::size_t i = 0; i < eligible.rows->size(); ++i) {
            if ((i & 255) == 255 && detail::search_should_stop()) break;
            visit((*eligible.rows)[i]);
        }
    } else if (eligible.filter_bits) {  // pre-evaluated batch bitset: skip non-matching words directly
        const std::size_t n = storage_.size();
        const std::size_t words = (n + 63) / 64;
        for (std::size_t w = 0; w < words; ++w) {
            if ((w & 3) == 3 && detail::search_should_stop()) break;
            std::uint64_t bits = eligible.filter_bits[w];
            while (bits != 0) {
                const NodeId row = static_cast<NodeId>(w * 64 + static_cast<std::size_t>(std::countr_zero(bits)));
                bits &= bits - 1;
                if (row == eligible.exclude) continue;
                ++stats.distance_computations;
                top.push({dist(row), row});
            }
            visited = std::min(n, (w + 1) * 64);
        }
    } else if (const auto rows = eligible.filter ? eligible.filter->candidates() : std::nullopt) {  // posting lists: only rows that can match
        for (std::size_t i = 0; i < rows->size() && (*rows)[i] < storage_.size(); ++i) {
            if ((i & 255) == 255 && detail::search_should_stop()) break;
            visit((*rows)[i]);
        }
    } else if (eligible.filter) {  // every row: the filter evaluated a column at a time, the rest per row
        std::vector<std::uint8_t> match;
        eligible.filter->matches_all(static_cast<NodeId>(storage_.size()), match);
        Eligibility rest = eligible;
        rest.filter = nullptr;
        for (NodeId n = 0; n < storage_.size(); ++n) {
            if ((n & 255) == 255 && detail::search_should_stop()) break;
            ++visited;
            if (!match[n] || !rest(n)) continue;
            ++stats.distance_computations;
            top.push({dist(n), n});
        }
    } else {
        for (NodeId n = 0; n < storage_.size(); ++n) {
            if ((n & 255) == 255 && detail::search_should_stop()) break;
            visit(n);
        }
    }
    stats.nodes_visited += visited;
    return top.take_sorted();
}

std::shared_ptr<const FilterBits> HnswIndex::filter_bits(const CompiledFilter& filter, bool only_kept) const {
    const std::uint64_t writes = lock_.writes();  // the caller holds the lock: no change until it is done
    std::string key = filter.key();
    if (auto kept = filter_bits_.find(key, writes); kept || only_kept) return kept;
    auto made = std::make_shared<FilterBits>();
    made->matches = filter.fill_bitset(static_cast<NodeId>(storage_.size()), storage_.ids(), made->words);
    filter_bits_.put(std::move(key), writes, made);
    return made;
}

std::vector<SearchResult> HnswIndex::search_impl(const float* query, std::size_t k, std::size_t ef,
                                                 const Eligibility& asked, Strategy strategy,
                                                 const PlannerParams& params, SearchStats& stats,
                                                 VisitedList* reused_visited, float stop_ratio) const {
    if (k == 0 || live_ == 0) return {};
    k = std::min(k, live_);                          // cannot return more than exists
    ef = std::min(std::max(ef, k), storage_.size());  // at least k, at most every node
    const std::size_t asked_ef = ef;                  // before a plan widens it

    // Plan: no filter means a plain graph search unless exact search is forced.
    Eligibility eligible = asked;               // with the filter's match list, once there is one
    std::shared_ptr<const FilterBits> matching;  // keeps it
    const bool listable = eligible.filter && !eligible.predicate && !eligible.rows && storage_.size() > 0;
    Strategy run = strategy == Strategy::ForceExact ? Strategy::ForceExact : Strategy::ForceGraph;
    stats.reason = strategy == Strategy::Auto ? PlanReason::NoFilter : PlanReason::Forced;
    if (eligible.rows) {  // a list of candidates (SearchOptions::among): scored exactly, whatever was asked
        run = Strategy::ForceExact;
        stats.reason = PlanReason::Forced;
    } else if (eligible.filtered()) {
        const std::optional<std::size_t> counted = listable ? eligible.filter->exact_count() : std::nullopt;
        // A list kept from an earlier search only answers faster: what is planned must not
        // depend on which searches came before.
        if (listable && !counted && !eligible.filter_bits && (matching = filter_bits(*eligible.filter, true))) eligible.use(*matching);
        PlanDecision d = plan_search(storage_.size(), live_, eligible, counted, ef, strategy, params);
        if (listable && !d.exact_count && strategy == Strategy::Auto && d.strategy != Strategy::ForceGraph) {
            // Few matches, by a sample too small to tell 1% from 2%, which decides between an
            // exact scan and ACORN. Either is about to go over the filter's columns, so do
            // that now and plan again with the count.
            if (!eligible.filter_bits) {
                matching = filter_bits(*eligible.filter);
                eligible.use(*matching);
            }
            d = plan_search(storage_.size(), live_, eligible, eligible.filter_matches, ef, strategy, params);
        }
        run = d.strategy;
        stats.reason = d.reason;
        stats.selectivity = d.selectivity;
        stats.estimated_matches = d.estimated_matches;
        stats.exact_count = d.exact_count;
        ef = std::max(ef, d.ef);
    }
    if (run == Strategy::ForceAcorn && !eligible.filtered()) run = Strategy::ForceGraph;  // nothing to filter
    stats.strategy = run;

    // With a trained codec, distances come from codes while the search runs
    // (code_query below), then the candidates are re-ranked at full precision.
    const bool coded = codec_ && codec_->trained();
    std::vector<float> table;
    CodeQuery code_query{this, codec_.get(), &table, codes_.data(), coded ? codec_->code_size() : 0};
    std::optional<CodeQueryScope> code_scope;
    if (coded) {
        codec_->prepare(std::span<const float>(query, indexed_dim()), table);
        code_scope.emplace(&code_query);
    }
    const bool rerank = coded && params_.quantization.rerank && !codes_only();  // nothing to re-rank with otherwise
    // float16 codes on a CPU that computes in float16: a graph search chooses its candidates
    // that way (about twice as fast), and their distances are then computed as usual. Exact
    // scans never do: a slightly different order could cost them a result.
    thread_local std::vector<std::uint16_t> tl_pair;
    std::vector<std::uint16_t> pair = std::move(tl_pair);
    struct ReturnPair {
        std::vector<std::uint16_t>& p;
        ~ReturnPair() { tl_pair = std::move(p); }
    } return_pair{pair};
    bool paired = false;
    if (coded && run != Strategy::ForceExact && codec_->kind() == CodecKind::F16) {
        const auto* half = static_cast<const HalfCodec*>(codec_.get());
        if (half->has_pair() && half->prepare_pair(std::span<const float>(query, indexed_dim()), pair)) {
            code_query.half = half;
            code_query.pair = pair.data();
            paired = true;
        }
    }

    // A filtered graph or ACORN search the planner chose gets a budget of distances: past
    // it, an exact scan of the estimated matches is cheaper (PlannerParams::fallback_factor).
    std::size_t budget = 0;
    bool over_budget = false;
    if (strategy == Strategy::Auto && eligible.filtered() && run != Strategy::ForceExact && params.fallback_factor > 0)
    {
        // Saturated: any finite factor is valid, and a double beyond size_t's range would
        // make the conversion undefined (found reviewing adversarial settings: 1e300).
        const double wanted = params.fallback_factor * double(stats.estimated_matches);
        constexpr double kMax = double(std::numeric_limits<std::size_t>::max());  // 2^64 (or 2^32): at or above it, out of range
        const std::size_t scaled = wanted >= kMax ? std::numeric_limits<std::size_t>::max() : static_cast<std::size_t>(wanted);
        budget = std::max<std::size_t>(saturating_mul(4, ef), scaled);
    }
    std::vector<Candidate> found;
    if (run == Strategy::ForceExact) {
        const std::size_t wanted = rerank ? std::min(live_, saturating_mul(k, params_.quantization.rerank_factor)) : k;
        found = exact_scan(query, wanted, eligible, stats);
    }
    // Greedy descent from the entry point to level 1 (graph and ACORN searches).
    const auto descend = [&] {
        Candidate current{distance_to(query, entry_), entry_};
        for (int l = max_level_; l > 0; --l) current = greedy_closest(query, current, l, kEmpty);
        return current;
    };
    std::optional<Candidate> start;
    if (run != Strategy::ForceExact) start = descend();
    std::vector<Candidate> seeds;  // where the matches are, if not around the query
    if (strategy == Strategy::Auto && eligible.filtered() && run != Strategy::ForceExact &&
        scarce_around(start->id, eligible, stats.selectivity, params.correlation_below)) {
        seeds = filter_seeds(query, eligible, params.seeds, stats.selectivity, stats);
        if (!seeds.empty()) {
            run = stats.strategy = Strategy::ForceAcorn;
            stats.reason = PlanReason::Correlated;
            // A graph search's ef was widened for its non-matching nodes: ACORN's holds matches
            // only. Twice as wide as usual: from far away, matches differ little in distance,
            // and more of them must be compared (recall 0.96 with the usual beam, 0.98 and up so).
            ef = std::min(storage_.size(), clamped_count(double(asked_ef) * 2.0 * params.acorn_ef_multiplier, storage_.size()));
        }
    }
    // ACORN asks about far more nodes than match: from the match list, made once for all
    // searches with this filter (search_batch() passes it).
    if (run == Strategy::ForceAcorn && listable && !eligible.filter_bits && (stats.exact_count || stats.selectivity <= 0.20)) {
        matching = filter_bits(*eligible.filter);
        eligible.use(*matching);
    }
    if (run == Strategy::ForceAcorn) {
        stats.ef = ef;
        const std::span<const Candidate> starts = seeds.empty() ? std::span<const Candidate>(&*start, 1) : std::span<const Candidate>(seeds);
        if (reused_visited) {
            found = acorn_level0(query, starts, ef, *reused_visited, eligible, &stats, budget, &over_budget);
        } else {
            auto visited = visited_pool_.acquire(storage_.size());
            found = acorn_level0(query, starts, ef, *visited, eligible, &stats, budget, &over_budget);
        }
        if (!over_budget && found.size() < k) {
            // The matches are scattered beyond two hops of where the search went:
            // fall back to the ordinary filtered search, with a widened beam.
            stats.strategy = run = Strategy::ForceGraph;
            ef = clamped_count(double(ef) * params.max_ef_multiplier, storage_.size());
        }
    }
    if (run == Strategy::ForceGraph && !over_budget) {
        stats.ef = ef;
        stats.stop_ratio = stop_ratio;
        const std::size_t stop_rank = std::max<std::size_t>(k, 10);  // fewer make a poor measure of what is near
        const Candidate current = *start;
        // Only the order this needs: the best k, or none when re-ranking (it sorts again).
        const std::size_t sorted = rerank || paired ? 0 : k;
        auto run_level0 = [&](VisitedList& visited) {
            const Candidate first_entry[1] = {current};
            found = search_level(query, first_entry, ef, 0, visited, kEmpty, eligible, &stats, nullptr, budget, &over_budget, sorted, stop_ratio, stop_rank);
            if (!over_budget && found.size() < k) {
                // The descent ended where few eligible nodes are reachable (possible
                // after many removals without repair, or with a selective filter; links
                // are one-directional). Search again from the entry point too, which is
                // always live.
                const Candidate retry_entries[2] = {current, {distance_to(query, entry_), entry_}};
                found = search_level(query, retry_entries, ef, 0,
                                     visited, kEmpty, eligible, &stats, nullptr, budget, &over_budget, sorted, stop_ratio, stop_rank);
            }
        };
        if (reused_visited) {
            run_level0(*reused_visited);
        } else {
            auto visited = visited_pool_.acquire(storage_.size());
            run_level0(*visited);
        }
    }
    if (over_budget) {
        // The graph search crossed more nodes than an exact scan of the matches costs (a
        // filter correlated with the vectors): scan them exactly instead. Never worse in
        // recall; in cost, at most fallback_factor + 1 times the exact scan.
        stats.strategy = run = Strategy::ForceExact;
        stats.reason = PlanReason::ExactFallback;
        code_query.pair = nullptr;  // an exact scan
        paired = false;
        const std::size_t wanted = rerank ? std::min(live_, saturating_mul(k, params_.quantization.rerank_factor)) : k;
        found = exact_scan(query, wanted, eligible, stats);
    }
    code_scope.reset();  // full precision from here on
    if (rerank) {
        for (Candidate& c : found) c.distance = distance_to(query, c.id);
        std::sort(found.begin(), found.end());
    } else if (paired) {
        for (Candidate& c : found) c.distance = codec_->distance(table, codes_.data() + std::size_t(c.id) * codec_->code_size());
        std::sort(found.begin(), found.end());
    }
    if (found.size() > k) found.resize(k);

    std::vector<SearchResult> results;
    results.reserve(found.size());
    const IdMap& id_map = storage_.ids();
    for (const Candidate& c : found) results.push_back({id_map.external_unchecked(c.id), c.distance});
    return results;
}

EfCurve HnswIndex::tune_ef(std::size_t k, std::span<const float> queries, const TuneOptions& options) const {
    if (k == 0) throw std::invalid_argument("tune_ef: k must be at least 1");
    if (options.sample == 0) throw std::invalid_argument("TuneOptions::sample must be at least 1");
    const auto guard = lock_.read();
    if (!queries.empty()) (void)validate_batch(queries, dim(), metric_);
    const std::lock_guard<std::mutex> one_at_a_time(curves_mutex_);
    EfCurve curve = measure_ef(k, queries, options);
    if (curve.points.empty()) curves_.erase(k);
    else curves_[k] = curve;
    return curve;
}

HnswIndex::Effort HnswIndex::effort(const SearchOptions& options, std::size_t k, std::size_t ef, bool filtered) const {
    if (!options.target_recall) return {ef, options.strategy};
    const double target = *options.target_recall;
    if (!(target > 0.0 && target <= 1.0)) throw std::invalid_argument("SearchOptions::target_recall must be more than 0 and at most 1");
    if (target == 1.0 && options.strategy == Strategy::Auto) return {ef, Strategy::ForceExact};
    if (k == 0 || live_ == 0 || options.strategy == Strategy::ForceExact || options.among) return {ef, options.strategy};
    k = std::min(k, live_);
    const std::lock_guard<std::mutex> one_at_a_time(curves_mutex_);
    auto it = curves_.find(k);
    const bool stale = it != curves_.end() && (live_ / 2 > it->second.vectors || live_ < it->second.vectors / 2);
    if (it == curves_.end() || stale) {
        EfCurve curve = measure_ef(k, {}, TuneOptions{});
        if (curves_.size() >= 64) curves_.clear();  // a different k with every search: keep only the latest
        it = curves_.insert_or_assign(k, std::move(curve)).first;
    }
    const EfCurve& curve = it->second;
    if (const float ratio = filtered ? 0.0f : curve.ratio_for(target); ratio > 0) return {curve.ceiling, options.strategy, ratio};
    return {curve.ef_for(target), options.strategy};
}

EfCurve HnswIndex::measure_ef(std::size_t k, std::span<const float> queries, const TuneOptions& options) const {
    EfCurve curve;
    curve.k = k;
    curve.vectors = live_;
    if (live_ == 0) return curve;
    // The nearest of all to a made-up query is mostly the vector it was made from, which any
    // search finds: at least 10 are counted.
    k = std::min(queries.empty() ? std::max<std::size_t>(k, 10) : k, live_);
    const detail::SearchStopScope no_limit(SearchOptions{}, nullptr);  // not the deadline of the search that asked
    const CodeQueryScope own_query(nullptr);                            // nor its query (when called within one)
    std::vector<PreparedVector> trials;
    if (!queries.empty()) {
        for (std::size_t i = 0; i < queries.size() / dim(); ++i) {
            trials.emplace_back(indexed_dim());
            prepare_truncated(trials.back(), queries.subspan(i * dim(), dim()), dim(), metric_);
        }
    } else {
        std::vector<NodeId> nodes;
        nodes.reserve(live_);
        for (NodeId n = 0; n < storage_.size(); ++n)
            if (!storage_.ids().is_deleted(n)) nodes.push_back(n);
        std::mt19937_64 rng(options.seed);  // its raw output: the same on every platform
        const std::size_t take = std::min(options.sample, nodes.size());
        // Real queries lie off the stored vectors, about as far as those lie from their own
        // neighbors: each trial is a stored vector moved by the difference between two others
        // that are neighbors. (Points halfway between neighbors, used before, are far too easy:
        // asked for 0.95, real queries of SIFT1M and GloVe got 0.86, and 0.65 for k = 1.)
        for (std::size_t i = 0; i < take; ++i) std::swap(nodes[i], nodes[i + std::size_t(rng() % (nodes.size() - i))]);  // a partial shuffle
        for (std::size_t i = 0; i < take; ++i) {
            const std::vector<float> start = stored_copy(nodes[i]);
            std::vector<float> v = start;
            const NodeId from = nodes[std::size_t(rng() % nodes.size())];
            std::vector<NodeId> near;
            for (const NodeId other : storage_.graph().links(from, 0)) {
                if (other == kEmpty) break;
                if (!storage_.ids().is_deleted(other)) near.push_back(other);
            }
            if (!near.empty()) {
                const std::vector<float> a = stored_copy(from), b = stored_copy(near[std::size_t(rng() % near.size())]);
                for (std::size_t j = 0; j < v.size(); ++j) {
                    if (metric_ == Metric::Hamming)  // packed bits: those in which the two differ (the exponent is the same in both)
                        v[j] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(v[j]) ^ std::bit_cast<std::uint32_t>(a[j]) ^ std::bit_cast<std::uint32_t>(b[j]));
                    else
                        v[j] += a[j] - b[j];
                }
            }
            trials.emplace_back(indexed_dim());
            try {
                trials.back().prepare(v, metric_);  // (packed bits are copied as they are)
            } catch (const std::invalid_argument&) {  // too large, or nothing left to normalize
                trials.back().prepare(start, metric_);
            }
        }
    }
    curve.queries = trials.size();

    // The true nearest: an exact scan at full precision where that is affordable. An index
    // that keeps only codes is compared with a scan of those: the same distances.
    const std::size_t n = storage_.size();
    const Eligibility live{&storage_.ids(), nullptr, nullptr};
    curve.exact_truth = trials.size() <= options.max_exact_distances / live_;
    const std::size_t widest = std::min(n, std::max<std::size_t>(saturating_mul(20, k), 1000));
    std::vector<std::vector<SearchResult>> truth(trials.size());
    for (std::size_t t = 0; t < trials.size(); ++t) {
        const float* q = trials[t].data();
        SearchStats ignored;
        if (!curve.exact_truth) {
            truth[t] = search_impl(q, k, saturating_mul(2, widest), live, Strategy::ForceGraph, planner_, ignored);
        } else if (codes_only()) {
            truth[t] = search_impl(q, k, k, live, Strategy::ForceExact, planner_, ignored);
        } else {
            for (const Candidate& c : exact_scan(q, k, live, ignored)) truth[t].push_back({storage_.ids().external(c.id), c.distance});
        }
    }
    double computed = 0;  // distances per query, by the last call
    const auto recall = [&](std::size_t ef, float ratio) {
        std::size_t hits = 0, wanted = 0, distances = 0;
        for (std::size_t t = 0; t < trials.size(); ++t) {
            SearchStats st;
            const auto found = search_impl(trials[t].data(), k, ef, live, Strategy::ForceGraph, planner_, st, nullptr, ratio);
            wanted += truth[t].size();
            distances += st.distance_computations;
            for (const SearchResult& r : found)  // as near as the k-th nearest: right, whichever of equals it is
                hits += r.distance <= truth[t].back().distance;
        }
        computed = double(distances) / double(trials.size());
        return std::min(1.0, double(hits) / double(wanted));
    };
    double reached = 0;
    for (std::size_t ef = k;; ef = std::min(widest, ef + std::max<std::size_t>(1, ef / 4))) {
        reached = std::max(reached, recall(ef, 0));
        curve.points.push_back({ef, reached, computed});
        if (ef >= widest || reached >= 0.9999) break;
    }
    curve.ceiling = widest;
    // Stopping by a ratio pays only if learned from real queries: how far the 10th nearest lies
    // from the others is what made-up ones get wrong (SIFT1M, asked for 0.95: an ef learned from
    // them found 0.95 for real queries, a ratio 0.89; learned from real ones, both 0.95).
    if (queries.empty() || metric_ == Metric::InnerProduct) return curve;
    const double most = computed;  // past what the widest beam took, there is nothing to gain
    reached = 0;
    for (float beyond = 0.02f; beyond < 8 && reached < 0.9999; beyond *= 1.15f) {  // finer than for ef: the work grows faster
        reached = std::max(reached, recall(widest, 1.0f + beyond));
        curve.ratios.push_back({1.0f + beyond, reached, computed});
        if (computed >= most) break;
    }
    return curve;
}

std::vector<std::vector<SearchResult>> HnswIndex::search_batch(std::span<const float> queries, std::size_t k,
                                                               std::size_t ef, std::size_t threads,
                                                               const SearchOptions& options) const {
    refuse_unused(options, "HnswIndex::search_batch", false, false);
    detail::Timed timed(observed_, "search_batch");
    timed.event.k = k;
    const auto guard = lock_.read();
    const std::size_t nq = validate_batch(queries, dim(), metric_);  // every query checked before any work
    timed.event.queries = nq;
    std::optional<CompiledFilter> compiled;
    Eligibility eligible = eligibility(options, compiled);
    std::vector<NodeId> rows;
    restrict_to(options, rows, eligible);
    const PlannerParams& params = options.planner ? *options.planner : planner_;
    std::vector<std::vector<SearchResult>> results(nq);
    if (nq == 0 || k == 0 || live_ == 0) return results;
    std::shared_ptr<const FilterBits> matching;
    if (eligible.filter && !eligible.predicate && !eligible.rows && storage_.size() > 0 && nq >= 2) {
        matching = filter_bits(*eligible.filter);
        eligible.use(*matching);
    }
    const Effort how = effort(options, k, ef, eligible.filtered());
    std::atomic<bool> any_stopped{false};
    std::atomic<std::size_t> next{0};
    auto worker_loop = [&](std::size_t) {
        const IndexLock::Hold inside(lock_);  // pool threads work under the caller's read
        PreparedVector q(indexed_dim());
        auto visited = visited_pool_.acquire(storage_.size());
        for (std::size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < nq;) {
            const detail::SearchStopScope stop(options, nullptr);
            struct Note {
                const detail::SearchStopScope& s;
                std::atomic<bool>& any;
                ~Note() { if (s.stopped()) any = true; }
            } note{stop, any_stopped};
            prepare_truncated(q, queries.subspan(i * dim(), dim()), dim(), metric_);
            SearchStats stats;
            results[i] = search_impl(q.data(), k, how.ef, eligible, how.strategy, params, stats, &(*visited), how.stop_ratio);
        }
    };
    if (threads == 1 || nq <= 1) {
        worker_loop(0);
    } else {
        const std::size_t workers = std::min(effective_threads(threads), nq);
        pool_.get(workers)->parallel_for(workers, worker_loop);
    }
    if (options.stats) options.stats->stopped_early = any_stopped.load();
    if (timed)
        for (const auto& r : results) timed.event.results += r.size();
    return results;
}

std::vector<SearchResult> HnswIndex::search_range(std::span<const float> query, float radius,
                                                  std::size_t max_results, const SearchOptions& options) const {
    refuse_unused(options, "HnswIndex::search_range", true, true);
    detail::Timed timed(observed_, "search_range");
    timed.event.k = max_results == kNoLimit ? 0 : max_results;  // 0: no limit
    const auto guard = lock_.read();
    // Full precision: shadows the code marker of a search this one may be nested in
    // (from its predicate), which would otherwise compare codes with that search's query.
    const CodeQueryScope full_precision(nullptr);
    const detail::SearchStopScope stop(options, options.stats);
    PreparedVector q(indexed_dim());
    prepare_truncated(q, query, dim(), metric_);
    const NodeDistance dist = node_distance(q.data());
    if (std::isnan(radius)) throw std::invalid_argument("radius is NaN");
    std::optional<CompiledFilter> compiled;
    const Eligibility eligible = eligibility(options, compiled);
    SearchStats stats;
    std::vector<Candidate> hits;

    if (max_results > 0 && live_ > 0) {
        if (options.strategy == Strategy::ForceExact) {
            stats.strategy = Strategy::ForceExact;
            stats.reason = PlanReason::Forced;
            for (NodeId n = 0; n < storage_.size(); ++n) {
                if ((n & 255) == 255 && detail::search_should_stop()) break;
                if (!eligible(n)) continue;
                ++stats.distance_computations;
                const float d = dist(n);
                if (d <= radius) hits.push_back({d, n});
            }
            stats.nodes_visited = storage_.size();
        } else {
            stats.strategy = Strategy::ForceGraph;
            stats.reason = options.strategy == Strategy::Auto ? PlanReason::Graph : PlanReason::Forced;
            // 1. Seeds: the nearest live vectors, ignoring the filter (vectors that
            //    fail it still connect the region).
            const std::size_t seeds_ef = std::min<std::size_t>(storage_.size(), 64);
            Candidate current{distance_to(q.data(), entry_), entry_};
            for (int l = max_level_; l > 0; --l) current = greedy_closest(q.data(), current, l, kEmpty);
            //    The entry point (always live) is always a starting point too: links
            //    are one-directional, so after many removals the descent can end in
            //    a region that reaches only some of the live vectors.
            auto visited = visited_pool_.acquire(storage_.size());
            std::vector<Candidate> starts{current};
            if (current.id != entry_) starts.push_back({distance_to(q.data(), entry_), entry_});
            std::vector<Candidate> seeds =
                search_level(q.data(), starts, seeds_ef, 0, *visited, kEmpty, live_only(), &stats);

            // 2. Grow the region: from every vector inside the radius, visit its
            //    neighbors; vectors outside may be crossed for up to
            //    `range_expand_outside` hops to reach more of the region.
            visited->reset(storage_.size());
            std::vector<std::pair<NodeId, std::size_t>> queue;  // (node, hops outside the radius)
            auto consider = [&](NodeId n, float d, std::size_t parent_hops) {
                const bool inside = d <= radius;
                if (inside && eligible(n)) hits.push_back({d, n});
                const std::size_t hops = inside ? 0 : parent_hops + 1;
                if (hops <= options.range_expand_outside) queue.push_back({n, hops});
            };
            for (const Candidate& s : seeds)
                if (visited->visit(s.id)) consider(s.id, s.distance, 0);  // GCOVR_EXCL_BR_LINE: seeds are unique
            const GraphStorage& graph = storage_.graph();
            for (std::size_t head = 0; head < queue.size(); ++head) {
                if ((head & 31) == 31 && detail::search_should_stop()) break;
                const auto [node, hops] = queue[head];
                ++stats.nodes_visited;
                for (NodeId nb : graph.links(node, 0)) {
                    if (nb == kEmpty) break;
                    if (!visited->visit(nb)) continue;
                    ++stats.distance_computations;
                    consider(nb, dist(nb), hops);
                }
            }
        }
        std::sort(hits.begin(), hits.end());
        if (hits.size() > max_results) hits.resize(max_results);
    }
    if (options.stats) *options.stats = stats;
    std::vector<SearchResult> results;
    results.reserve(hits.size());
    for (const Candidate& c : hits) results.push_back({storage_.ids().external(c.id), c.distance});
    timed.event.results = results.size();
    return results;
}

CompactStats HnswIndex::compact(const OperationOptions& options) {
    detail::Timed timed(observed_, "compact");
    const auto guard = lock_.write("compact");
    timed.items = live_;
    const ChangeLog::Scope logged(log_, log_.begin(walop::kCompact, [] { return std::vector<unsigned char>{}; }));
    return compact_unlocked(options);
}

CompactStats HnswIndex::reorder(const OperationOptions& options) {
    detail::Timed timed(observed_, "reorder");
    const auto guard = lock_.write("reorder");
    timed.items = live_;
    const ChangeLog::Scope logged(log_, log_.begin(walop::kReorder, [] { return std::vector<unsigned char>{}; }));
    return reorder_unlocked(options);
}

CompactStats HnswIndex::reorder_unlocked(const OperationOptions& options) {
    const std::size_t reclaimed = deleted_count();
    const IdMap& ids = storage_.ids();
    const GraphStorage& graph = storage_.graph();
    const std::size_t slots = storage_.size();
    // 1. The new order: breadth-first over level 0 from the entry point, then any
    //    live node the walk did not reach, in slot order.
    std::vector<NodeId> order;
    order.reserve(live_);
    std::vector<NodeId> new_of(slots, kEmpty);
    auto take = [&](NodeId n) {
        new_of[n] = static_cast<NodeId>(order.size());
        order.push_back(n);
    };
    if (entry_ != kEmpty) {
        take(entry_);
        for (std::size_t head = 0; head < order.size(); ++head)
            for (const NodeId nb : graph.links(order[head], 0)) {
                if (nb == kEmpty) break;
                if (new_of[nb] == kEmpty && !ids.is_deleted(nb)) take(nb);
            }
    }
    for (NodeId n = 0; n < slots; ++n)
        if (new_of[n] == kEmpty && !ids.is_deleted(n)) take(n);
    // Then by place: breadth-first order alone keeps little locality in a graph of
    // this degree (its frontier grows ~2M-fold per step; measured: neighbors' numbers
    // only 17% closer). Nodes are grouped by their nearest of about sqrt(n) k-means
    // centroids (trained on a sample), keeping breadth-first order within a group:
    // a node's neighbors are near it in space, so mostly in its group, and so near
    // it in memory. Deterministic (k-means with a fixed seed, any thread count).
    const std::size_t dims = storage_.vectors().dim();
    if (order.size() >= 1024 && storage_.vectors().has_values() && metric_ != Metric::Hamming) {  // k-means over packed bits means nothing
        // Groups of about 1,024 nodes: near a CPU's L2 cache in size at common dimensions,
        // and assigning n nodes costs n * k distances, so k is kept small.
        const std::size_t k = std::min<std::size_t>(std::max<std::size_t>(2, order.size() / 1024), 4096);
        const std::size_t sample = std::min<std::size_t>(order.size(), std::max<std::size_t>(10000, 4 * k));
        std::vector<float> train(sample * dims);
        for (std::size_t i = 0; i < sample; ++i) {  // spread evenly through the breadth-first order
            const std::span<const float> v = storage_.vectors().get(order[i * order.size() / sample]);
            std::copy(v.begin(), v.end(), train.begin() + std::ptrdiff_t(i * dims));
        }
        const KMeansResult km = kmeans(train, dims, KMeansParams{k, 10, 0x5e0d, 0});
        std::vector<std::uint32_t> group(order.size());
        pool_.get(0)->parallel_for(order.size(), [&](std::size_t i) {  // independent: the same result on any thread count
            group[i] = nearest_centroid(km.centroids, dims, storage_.vectors().get(order[i]).data());
        });
        std::vector<std::size_t> pos(order.size());
        for (std::size_t i = 0; i < pos.size(); ++i) pos[i] = i;
        std::stable_sort(pos.begin(), pos.end(), [&](std::size_t a, std::size_t b) { return group[a] < group[b]; });
        std::vector<NodeId> grouped(order.size());
        for (std::size_t i = 0; i < pos.size(); ++i) grouped[i] = order[pos[i]];
        order.swap(grouped);
        for (std::size_t i = 0; i < order.size(); ++i) new_of[order[i]] = static_cast<NodeId>(i);
    }
    const NodeId new_entry = entry_ == kEmpty ? kEmpty : new_of[entry_];
    // 2. The same graph under the new numbers, built completely before the commit
    //    (a failure or a cancellation leaves this index untouched).
    HnswIndex fresh(dim(), metric_, params_, metadata_.current_schema());
    if (codec_) fresh.codec_ = codec_->clone();
    if (codes_only()) fresh.storage_.drop_vector_values();
    for (const std::string& field : metadata_.indexed_fields()) fresh.metadata_.index_field(field);
    fresh.planner_ = planner_;
    detail::OperationControl control(options, order.size());
    const bool values = storage_.vectors().has_values();
    for (const NodeId n : order) {
        const std::vector<float> decoded = values ? std::vector<float>{} : stored_copy(n);  // codes only: as stored
        const std::span<const float> v = values ? storage_.vectors().get(n) : std::span<const float>(decoded);
        const std::vector<float> original = storage_.originals() ? storage_.originals()->read(n) : std::vector<float>{};  // float16 converts back exactly
        const NodeId placed = fresh.storage_.insert(ids.external(n), v, graph.level(n), original);
        (void)fresh.metadata_.write(placed, metadata_.read(n));
        control.advance();
    }
    std::vector<NodeId> mapped;
    for (std::size_t i = 0; i < order.size(); ++i)
        for (int l = 0; l <= graph.level(order[i]); ++l) {
            mapped.clear();
            for (const NodeId nb : graph.links(order[i], l)) {
                if (nb == kEmpty) break;
                if (new_of[nb] != kEmpty) mapped.push_back(new_of[nb]);  // links to removed slots go, as compaction drops them
            }
            fresh.storage_.graph().set_links(static_cast<NodeId>(i), l, mapped);
        }
    if (codec_ && codec_->trained()) {  // codes copied byte for byte: re-encoding could change them
        const std::size_t cs = codec_->code_size();
        fresh.codes_.assign(order.size() * cs, 0);
        for (std::size_t i = 0; i < order.size(); ++i)
            std::copy_n(codes_.data() + std::size_t(order[i]) * cs, cs, fresh.codes_.data() + i * cs);
    }
    control.finish();
    // 3. Commit: moves only, nothing can throw.
    codec_ = std::move(fresh.codec_);
    codes_ = std::move(fresh.codes_);
    storage_ = std::move(fresh.storage_);
    metadata_ = std::move(fresh.metadata_);
    entry_ = new_entry;
    live_ = order.size();
    free_slots_.clear();
    visited_pool_.clear();
    filter_bits_.clear();
    return {live_, reclaimed};
}

void HnswIndex::set_auto_compact(double fraction) {
    if (!(fraction >= 0.0 && fraction <= 0.9)) throw std::invalid_argument("set_auto_compact: fraction must be in [0, 0.9]");
    const auto guard = lock_.write("set_auto_compact");
    const ChangeLog::Scope logged(log_, log_.begin(walop::kSetAutoCompact, [&] { return walop::encode_fraction(fraction); }));
    auto_compact_ = fraction;
}

double HnswIndex::auto_compact() const {
    const auto guard = lock_.read();
    return auto_compact_;
}

void HnswIndex::maybe_auto_compact() noexcept {
    const std::size_t free = free_slots_.size();
    if (auto_compact_ <= 0 || live_ == 0 || double(free) <= auto_compact_ * double(live_ + free)) return;
    try {
        detail::Timed timed(observed_, "compact");
        timed.items = live_;
        (void)compact_unlocked({});
    } catch (...) {  // GCOVR_EXCL_LINE: only out of memory; the index is intact (compact's guarantee), so the next change tries again
    }
}

CompactStats HnswIndex::compact_unlocked(const OperationOptions& options) {
    const std::size_t reclaimed = deleted_count();
    // Build the replacement completely first, so a failure leaves this index intact.
    HnswIndex fresh(dim(), metric_, params_, metadata_.current_schema());  // the same truncation
    if (codec_ && codec_->trained()) fresh.codec_ = codec_->clone();  // keeps its training; encodes as it fills
    if (codes_only()) fresh.storage_.drop_vector_values();             // and keeps only codes, like this one
    for (const std::string& field : metadata_.indexed_fields()) fresh.metadata_.index_field(field);
    fresh.planner_ = planner_;
    const IdMap& ids = storage_.ids();
    detail::OperationControl control(options, live_);  // a cancel throws before the commit: this index is untouched
    // The vector each node is inserted from: the original as given, or, where the stored
    // vector is the original (L2 and inner product, full width, floats kept), the stored
    // one, which preparing again copies exactly. Elsewhere (cosine without originals, whose
    // normalizing again could move a bit, packed bits, or codes only), the insertion is as before;
    // but where QuantizationParams::originals says what to keep, stored vectors are copied in batches.
    const bool copied = storage_.vectors().has_values() && keeps_as_stored(params_.quantization, metric_, dim());
    const bool batched = copied || storage_.exact_originals() || (!storage_.originals() && !codes_only() && metric_ != Metric::Cosine && metric_ != Metric::Hamming && indexed_dim() == dim());
    auto source = [&](NodeId n) {
        return storage_.exact_originals() ? storage_.original(n) : copied ? storage_.vectors().get(n) : storage_.vectors().get(n).first(dim());
    };
    if (batched) {
        // In batches: every node of a batch decides its links at once, in parallel, against
        // the graph as the batch began (its own nodes, stored but not yet linked, cannot be
        // reached), then they are linked in order. Levels and slots are assigned in order
        // first, so the graph depends on the batch sizes alone, which depend on the size
        // reached, never on threads: replaying a compact gives the same bytes. A node above
        // the graph's top when its batch began, rare, is inserted as usual; so are the first
        // 1,024 nodes, one at a time, where a batch would see too little of the graph.
        std::vector<NodeId> live;
        live.reserve(live_);
        for (NodeId n = 0; n < storage_.size(); ++n)
            if (!ids.is_deleted(n)) live.push_back(n);
        std::vector<InsertPlan> plans;
        for (std::size_t start = 0; start < live.size();) {
            const std::size_t batch = fresh.live_ < 1024 ? 1 : std::min<std::size_t>(256, fresh.live_ / 32);
            const std::size_t end = std::min(live.size(), start + batch);
            if (end - start == 1) {
                fresh.add_unlocked(ids.external(live[start]), source(live[start]), metadata_.read(live[start]), copied, nullptr, original_copy(live[start]));
                control.advance();
                start = end;
                continue;
            }
            plans.clear();
            SplitMix64 r = fresh.rng_;
            const NodeId first = static_cast<NodeId>(fresh.storage_.size());
            for (std::size_t j = start; j < end; ++j) {
                InsertPlan plan{fresh.lock_.writes(), kEmpty, static_cast<NodeId>(first + (j - start)), 0, r,
                                PreparedVector(fresh.indexed_dim()), {}, {}, {}};
                plan.level = fresh.random_level(r);
                plan.rng = r;
                plans.push_back(std::move(plan));
            }
            const int top = fresh.max_level_;
            const NodeId entry = fresh.entry_;
            pool_.get(options.threads)->parallel_for(end - start, [&](std::size_t j) {  // reading only: the graph as the batch began
                InsertPlan& plan = plans[j];
                if (copied) plan.vector.prepare(source(live[start + j]), Metric::L2);  // copied exactly
                else prepare_truncated(plan.vector, source(live[start + j]), dim(), metric_);
                if (plan.level <= top)
                    plan.chosen = fresh.decide_levels(plan.slot, plan.level, kEmpty, plan.vector.data(), entry, top, nullptr, plan.vector.data());
            });
            for (std::size_t j = start; j < end; ++j) {
                const InsertPlan& plan = plans[j - start];
                fresh.add_unlocked(ids.external(live[j]), source(live[j]), metadata_.read(live[j]), copied,
                                   plan.level <= top ? &plan : nullptr, original_copy(live[j]));
                control.advance();
            }
            start = end;
        }
    } else
    for (NodeId n = 0; n < storage_.size(); ++n)
        if (!ids.is_deleted(n)) {
            // Nobody else sees `fresh`. The stored vectors are copied exactly (normalizing an
            // already normalized vector again could change its last bits). With codes only, the
            // decoded vector places the node, and its code is kept as it is.
            fresh.code_given_ = codes_only() ? codes_.data() + std::size_t(n) * codec_->code_size() : nullptr;
            fresh.add_unlocked(ids.external(n), stored_copy(n), metadata_.read(n), true, nullptr, original_copy(n));
            fresh.code_given_ = nullptr;
            control.advance();
        }

    control.finish();  // before the commit: a throwing progress callback leaves this index untouched
    // Commit: moves only, nothing can throw.
    codec_ = std::move(fresh.codec_);
    codes_ = std::move(fresh.codes_);
    storage_ = std::move(fresh.storage_);
    metadata_ = std::move(fresh.metadata_);
    rng_ = fresh.rng_;
    entry_ = fresh.entry_;
    max_level_ = fresh.max_level_;
    live_ = fresh.live_;
    free_slots_ = std::move(fresh.free_slots_);
    removals_since_upkeep_ = 0;  // a rebuilt graph carries no churn
    updates_since_upkeep_ = 0;
    visited_pool_.clear();  // pooled lists were sized for the old, larger index
    filter_bits_.clear();
    return {live_, reclaimed};
}

}  // namespace vecdb