/**
 * @file helpers.h
 * @brief Test helpers used by more than one group: data, reference searches, fixtures.
 */
#pragma once
#include "harness.h"
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

constexpr float kInf = std::numeric_limits<float>::infinity();

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

constexpr std::size_t kHuge = std::numeric_limits<std::size_t>::max();

constexpr std::uint64_t kMaxId = std::numeric_limits<std::uint64_t>::max();

using Vectors = std::vector<std::vector<float>>;

using Results = std::vector<SearchResult>;

inline const Metric kMetrics[] = {Metric::L2, Metric::InnerProduct, Metric::Cosine};

/// True under QEMU's emulation of an x86 CPU (its CPUID leaf 0x40000000 says so), where
/// timings of single instructions mean nothing.
inline bool emulated_cpu() {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid(0x40000000, a, b, c, d);
    return b == 0x54474354u && c == 0x43544743u && d == 0x47435447u;  // "TCGTCGTCGTCG"
#else
    return false;
#endif
}

/// True if `p` is 64-byte aligned.
inline bool aligned(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % kAlign == 0; }

/// Uniform random vectors in [-1, 1].
inline Vectors random_vectors(std::size_t count, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Vectors out(count, std::vector<float>(dim));
    for (auto& v : out)
        for (float& x : v) x = dist(rng);
    return out;
}

/// Points scattered around random centers (behaves like real embeddings).
inline Vectors clustered(std::size_t count, std::size_t dim, std::size_t clusters, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center(-1.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.15f);
    Vectors centers(clusters, std::vector<float>(dim));
    for (auto& c : centers)
        for (float& x : c) x = center(rng);
    Vectors out(count, std::vector<float>(dim));
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t d = 0; d < dim; ++d) out[i][d] = centers[rng() % clusters][d] + noise(rng);
    return out;
}

/// True if two result lists have the same IDs and distances in the same order.
inline bool same_results(const Results& a, const Results& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || a[i].distance != b[i].distance) return false;
    return true;
}

/// Average recall@k of `hnsw` against the exact `flat` results.
inline double recall(const HnswIndex& hnsw, const FlatIndex& flat, const Vectors& queries,
              std::size_t k, std::size_t ef) {
    double total = 0.0;
    std::size_t counted = 0;
    for (const auto& q : queries) {
        std::set<std::uint64_t> truth;
        for (const auto& r : flat.search(q, k)) truth.insert(r.id);
        if (truth.empty()) continue;
        std::size_t hits = 0;
        for (const auto& r : hnsw.search(q, k, ef)) hits += truth.count(r.id);
        total += double(hits) / double(truth.size());
        ++counted;
    }
    return counted ? total / double(counted) : 1.0;
}

/// Checks that results are sorted, have unique IDs and only contain live IDs.
template <class Index>
void check_results(const Index& index, const Results& results) {
    std::set<std::uint64_t> seen;
    bool unique = true, live = true, sorted = true;
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (!seen.insert(results[i].id).second) unique = false;
        if (!index.contains(results[i].id)) live = false;
        if (i > 0 && results[i - 1].distance > results[i].distance) sorted = false;
    }
    CHECK(unique);
    CHECK(live);
    CHECK(sorted);
}

/// Checks every structural rule of an HNSW graph, and that at least
/// `min_reachable` of the live nodes can be reached from the entry point.
/// Removed nodes are skipped. Stale links (to a node whose level is now below
/// the link's level, left behind by slot reuse; searches skip them) are allowed
/// but must be rare: at most `max_stale` of all links (2% by default).
inline void check_graph(const HnswIndex& index, double min_reachable, double max_stale = 0.02) {
    const Storage& st = index.storage();
    const GraphStorage& g = st.graph();
    const IdMap& ids = st.ids();
    const std::size_t n = st.size();
    std::size_t live = 0;
    for (NodeId node = 0; node < n; ++node) live += !ids.is_deleted(node);
    CHECK(live == index.size());
    if (live == 0) {
        CHECK(index.entry_point() == kEmpty && index.max_level() == -1);
        return;
    }
    REQUIRE(index.entry_point() < n);
    CHECK(!ids.is_deleted(index.entry_point()));
    CHECK(g.level(index.entry_point()) == index.max_level());
    bool structure_ok = true;
    std::size_t links = 0, stale = 0;
    for (NodeId node = 0; node < n; ++node) {
        if (ids.is_deleted(node)) continue;
        if (g.level(node) > index.max_level()) structure_ok = false;
        for (int level = 0; level <= g.level(node); ++level) {
            auto slots = g.links(node, level);
            const std::size_t count = GraphStorage::count(slots);
            if (count > (level == 0 ? g.M0() : g.M())) structure_ok = false;
            std::set<NodeId> seen;
            for (std::size_t i = 0; i < count; ++i) {
                const NodeId nb = slots[i];
                ++links;
                if (nb >= n || nb == node || !seen.insert(nb).second) structure_ok = false;
                else if (g.level(nb) < level) ++stale;
            }
            for (std::size_t i = count; i < slots.size(); ++i)
                if (slots[i] != kEmpty) structure_ok = false;
        }
    }
    CHECK(structure_ok);
    CHECK(double(stale) <= max_stale * double(links));

    // Reachability of LIVE nodes on level 0 (the walk may pass removed nodes).
    std::vector<bool> reached(n, false);
    std::vector<NodeId> stack{index.entry_point()};
    reached[index.entry_point()] = true;
    while (!stack.empty()) {
        const NodeId node = stack.back();
        stack.pop_back();
        for (NodeId nb : g.links(node, 0)) {
            if (nb == kEmpty) break;
            if (!reached[nb]) {
                reached[nb] = true;
                stack.push_back(nb);
            }
        }
    }
    std::size_t live_reached = 0;
    for (NodeId node = 0; node < n; ++node)
        if (!ids.is_deleted(node)) live_reached += reached[node];
    CHECK(double(live_reached) / double(live) >= min_reachable);
}

/// Results sorted by distance, then user ID: lets two result lists be compared
/// when equal distances may come back in a different order.
inline Results tie_sorted(Results r) {
    std::sort(r.begin(), r.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    });
    return r;
}

/// Exact reference search: every distance (same kernel, reported as the indexes
/// report it: cosine clamped at 0), sorted, first k.
/// User IDs are `id_offset + position in data`.
inline Results reference_search(const Vectors& data, const std::vector<bool>& removed,
                         const std::vector<float>& query, Metric m, std::size_t k,
                         std::uint64_t id_offset) {
    const std::size_t dim = query.size();
    PreparedVector q(dim), row(dim);
    q.prepare(query, m);
    DistanceFn fn = get_distance(m);
    std::vector<Candidate> all;
    for (NodeId i = 0; i < data.size(); ++i) {
        if (removed[i]) continue;
        row.prepare(data[i], m);
        all.push_back({index_distance(fn(q.data(), row.data(), q.stride()), m == Metric::Cosine), i});  // as the index reports it
    }
    std::sort(all.begin(), all.end());
    Results out;
    for (std::size_t i = 0; i < std::min(k, all.size()); ++i)
        out.push_back({id_offset + all[i].id, all[i].distance});
    return out;
}

/// Adds the same data to both indexes; user IDs are `first_id + i`.
inline void fill(HnswIndex& h, FlatIndex& f, const Vectors& data, std::uint64_t first_id = 0) {
    for (std::size_t i = 0; i < data.size(); ++i) {
        h.add(first_id + i, data[i]);
        f.add(first_id + i, data[i]);
    }
}

/// A shared HNSW + Flat pair on clustered data (3000 x 32), one per metric.
/// Built the first time a test needs it, then reused, which keeps the suite fast.
struct Fixture {
    Vectors data, queries;
    std::unique_ptr<HnswIndex> hnsw;
    std::unique_ptr<FlatIndex> flat;
};

inline const Fixture& fixture(Metric m) {
    static std::unique_ptr<Fixture> cache[3];
    auto& f = cache[static_cast<int>(m)];
    if (!f) {
        f = std::make_unique<Fixture>();
        f->data = clustered(3000, 32, 20, 1);
        f->queries = clustered(100, 32, 20, 2);
        f->hnsw = std::make_unique<HnswIndex>(32, m);
        f->flat = std::make_unique<FlatIndex>(32, m);
        fill(*f->hnsw, *f->flat, f->data);
    }
    return *f;
}

/// Runs `op` with allocation n failing, for n = 0, 1, 2, ... After each injected
/// failure, `verify` checks the object is still sound. Stops when `op` completes
/// without any injected failure. Returns the number of allocation points tried,
/// or -1 on a problem (an exception other than bad_alloc, or a failure that the
/// operation swallowed instead of reporting).
template <class Op, class Verify>
long sweep_allocation_failures(Op op, Verify verify, long max_points = 5000) {
    for (long n = 0; n < max_points; ++n) {
        alloc_hook::fail_after(n);
        bool threw = false;
        try {
            op();
        } catch (const std::bad_alloc&) {
            threw = true;
        } catch (const std::exception& e) {
            // Any other exception means an earlier failure corrupted the object.
            alloc_hook::disarm();
            report(false, __FILE__, __LINE__, "operation threw something other than bad_alloc after an earlier failure");
            std::printf("        (at allocation point %ld: %s)\n", n, e.what());
            return -1;
        }
        alloc_hook::disarm();
        if (threw) {
            verify();
        } else if (alloc_hook::fired) {
            // The operation hid an allocation failure and still completed. Code
            // that silently swallows failures is a bug, and the object may have
            // changed, so later points could not be checked against it anyway.
            report(false, __FILE__, __LINE__, "an allocation failure was swallowed instead of reported");
            std::printf("        (at allocation point %ld)\n", n);
            return -1;
        } else {
            return n;  // completed with no failure injected: every point was tried
        }
    }
    return -1;
}

/// Points around `clusters` centers, also returning each point's cluster.
inline std::pair<Vectors, std::vector<std::size_t>> clustered_labeled(std::size_t count, std::size_t dim,
                                                               std::size_t clusters, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center(-1.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.15f);
    Vectors centers(clusters, std::vector<float>(dim));
    for (auto& c : centers)
        for (float& x : c) x = center(rng);
    Vectors out(count, std::vector<float>(dim));
    std::vector<std::size_t> label(count);
    for (std::size_t i = 0; i < count; ++i) {
        label[i] = i % clusters;
        for (std::size_t d = 0; d < dim; ++d) out[i][d] = centers[label[i]][d] + noise(rng);
    }
    return {out, label};
}

/// Churn: `cycles` rounds of removing 20% of live vectors and adding as many
/// new ones, checking recall, graph and memory after every round.
inline void churn(Metric m, std::size_t count, int cycles, double min_recall, double min_reach, unsigned seed) {
    const std::size_t dim = 16;
    auto pool = clustered(count * std::size_t(cycles), dim, 10, seed);
    auto queries = clustered(30, dim, 10, seed + 1);
    HnswIndex h(dim, m);
    FlatIndex f(dim, m);
    std::vector<std::uint64_t> live;
    std::size_t next = 0;
    for (; next < count; ++next) {
        h.add(next, pool[next]);
        f.add(next, pool[next]);
        live.push_back(next);
    }
    std::mt19937 rng(seed + 2);
    double worst = 1.0;
    bool memory_bounded = true;
    for (int c = 0; c < cycles; ++c) {
        std::shuffle(live.begin(), live.end(), rng);
        const std::size_t drop = count / 5;
        for (std::size_t i = 0; i < drop; ++i) {
            h.remove(live.back());
            f.remove(live.back());
            live.pop_back();
        }
        for (std::size_t i = 0; i < drop && next < pool.size(); ++i, ++next) {
            h.add(next, pool[next]);
            f.add(next, pool[next]);
            live.push_back(next);
        }
        memory_bounded = memory_bounded && h.capacity() <= count;
        worst = std::min(worst, recall(h, f, queries, 10, 100));
        check_graph(h, min_reach);
    }
    CHECK(memory_bounded);
    CHECK(worst >= min_recall);
}

// ---- Added by the coverage audit (beyond the test plan) -------------------

/// Portable uniform float in [-1, 1): built from the generator's raw bits,
/// because std::uniform_real_distribution differs between standard libraries.
inline float portable_uniform(std::mt19937& rng) {
    return float(rng() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

/// Runs `threads` threads that each search `index` for every query `rounds`
/// times; returns how many answers differed from `expected`.
template <class Search>
int parallel_mismatches(const Vectors& queries, const std::vector<Results>& expected,
                        int threads, int rounds, Search search) {
    std::atomic<int> mismatches{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            for (int r = 0; r < rounds; ++r)
                for (std::size_t i = 0; i < queries.size(); ++i) {
                    const std::size_t q = (i + std::size_t(t) * 13) % queries.size();
                    if (!same_results(search(queries[q]), expected[q])) ++mismatches;
                }
        });
    for (auto& th : pool) th.join();
    return mismatches.load();
}

inline const char* const kCategories[] = {"news", "sports", "tech", "music", "food"};

/// The five-field schema used by most search-feature tests.
inline std::vector<FieldSpec> search_fields() {
    return {{"category", FieldType::Keyword}, {"year", FieldType::Int}, {"price", FieldType::Float},
            {"in_stock", FieldType::Bool}, {"tags", FieldType::Tags}};
}

/// Deterministic metadata for vector `id`; every 11th vector has only a category.
inline Metadata meta_for(std::uint64_t id) {
    if (id % 11 == 0) return Metadata().set("category", kCategories[id % 5]);
    std::vector<std::string> tags;
    if (id % 2) tags.push_back("a");
    if (id % 3 == 0) tags.push_back("b");
    if (id % 7 == 0) tags.push_back("c");
    return Metadata()
        .set("category", kCategories[id % 5])
        .set("year", std::int64_t(2000 + id % 25))
        .set("price", double(id % 100) * 1.5)
        .set("in_stock", id % 3 == 0)
        .set_tags("tags", tags);
}

/// Independent reference for the filter rules (missing field: comparisons are
/// false; ! negates; has_all_tags with no tags is true when the field exists).
inline bool ref_eval(const Filter::Node& n, const Metadata& md) {
    using K = Filter::Node::Kind;
    switch (n.kind) {
        case K::All: return true;
        case K::And: return ref_eval(*n.children[0], md) && ref_eval(*n.children[1], md);
        case K::Or: return ref_eval(*n.children[0], md) || ref_eval(*n.children[1], md);
        case K::Not: return !ref_eval(*n.children[0], md);
        default: break;
    }
    const auto v = md.get(n.field);
    if (!v) return false;
    auto num = [](const Value& x) { return x.type == FieldType::Int ? double(x.i) : x.f; };
    auto equal = [&](const Value& x, const Value& lit) {
        if (x.type == FieldType::Int || x.type == FieldType::Float) return num(x) == num(lit);
        if (x.type == FieldType::Keyword) return x.s == lit.s;
        return x.b == lit.b;
    };
    auto has = [&](const std::string& t) { return std::find(v->tags.begin(), v->tags.end(), t) != v->tags.end(); };
    switch (n.kind) {
        case K::Exists: return true;
        case K::Compare:
            switch (n.op) {
                case CompareOp::Eq: return equal(*v, n.a);
                case CompareOp::Ne: return !equal(*v, n.a);
                case CompareOp::Lt: return num(*v) < num(n.a);
                case CompareOp::Le: return num(*v) <= num(n.a);
                case CompareOp::Gt: return num(*v) > num(n.a);
                default: return num(*v) >= num(n.a);
            }
        case K::Between: return num(*v) >= num(n.a) && num(*v) <= num(n.b);
        case K::In:
            for (const Value& x : n.values)
                if (equal(*v, x)) return true;
            return false;
        case K::HasTag: return has(n.tags[0]);
        case K::HasAnyTag:
            for (const auto& t : n.tags)
                if (has(t)) return true;
            return false;
        case K::HasAllTags:
            for (const auto& t : n.tags)
                if (!has(t)) return false;
            return true;
        default: return false;
    }
}

/// A random, valid filter over the five search fields, up to `depth` levels deep.
inline Filter random_filter(std::mt19937& rng, int depth) {
    const auto pick = static_cast<unsigned>(rng() % (depth > 0 ? 12 : 9));
    const int year = 2000 + int(rng() % 25);
    switch (pick) {
        case 0: return Filter::eq("category", kCategories[rng() % 5]);
        case 1: return Filter::ne("category", kCategories[rng() % 5]);
        case 2: return Filter::ge("year", year);
        case 3: return Filter::lt("price", double(rng() % 150));
        case 4: return Filter::between("year", year, year + int(rng() % 10));
        case 5: return Filter::eq("in_stock", rng() % 2 == 0);
        case 6: return Filter::has_tag("tags", rng() % 2 ? "a" : "c");
        case 7: return Filter::in("category", {kCategories[rng() % 5], kCategories[rng() % 5]});
        case 8: return Filter::exists("year");
        case 9: return random_filter(rng, depth - 1) && random_filter(rng, depth - 1);
        case 10: return random_filter(rng, depth - 1) || random_filter(rng, depth - 1);
        default: return !random_filter(rng, depth - 1);
    }
}

/// Search options with just a filter.
inline SearchOptions with_filter(Filter f, Strategy s = Strategy::Auto) {
    SearchOptions o;
    o.filter = std::move(f);
    o.strategy = s;
    return o;
}

/// Flattens queries into one buffer for batch search.
inline std::vector<float> flatten(const Vectors& queries) {
    std::vector<float> out;
    for (const auto& q : queries) out.insert(out.end(), q.begin(), q.end());
    return out;
}

/// Recall of filtered HNSW results against filtered Flat results.
inline double filtered_recall(const HnswIndex& h, const FlatIndex& f, const Vectors& queries, std::size_t k,
                       std::size_t ef, const SearchOptions& options) {
    double total = 0.0;
    std::size_t counted = 0;
    for (const auto& q : queries) {
        std::set<std::uint64_t> truth;
        for (const auto& r : f.search(q, k, options)) truth.insert(r.id);
        if (truth.empty()) continue;
        std::size_t hits = 0;
        for (const auto& r : h.search(q, k, ef, options)) hits += truth.count(r.id);
        total += double(hits) / double(truth.size());
        ++counted;
    }
    return counted ? total / double(counted) : 1.0;
}

/// A shared HNSW + Flat pair with metadata (3000 x 16), plus a "bucket" field
/// (id % 100) for filters of known selectivity. Built once, then reused.
struct MetaFixture {
    Vectors data, queries;
    std::unique_ptr<HnswIndex> hnsw;
    std::unique_ptr<FlatIndex> flat;
};

inline const MetaFixture& meta_fixture() {
    static std::unique_ptr<MetaFixture> fx;
    if (!fx) {
        fx = std::make_unique<MetaFixture>();
        fx->data = clustered(3000, 16, 12, 301);
        fx->queries = clustered(40, 16, 12, 302);
        auto fields = search_fields();
        fields.push_back({"bucket", FieldType::Int});
        fx->hnsw = std::make_unique<HnswIndex>(16, Metric::L2, HnswParams{}, Schema::strict(fields));
        fx->flat = std::make_unique<FlatIndex>(16, Metric::L2, Schema::strict(fields));
        for (std::size_t i = 0; i < fx->data.size(); ++i) {
            Metadata md = meta_for(i).set("bucket", std::int64_t(i % 100));
            fx->hnsw->add(i, fx->data[i], md);
            fx->flat->add(i, fx->data[i], md);
        }
    }
    return *fx;
}

/// IDs the filter matches, in increasing order (via an exhaustive Flat search).
inline std::vector<std::uint64_t> matching_ids(const FlatIndex& f, const Filter& filter) {
    std::vector<std::uint64_t> ids;
    for (const auto& r : f.search(std::vector<float>{0}, kHuge, with_filter(filter))) ids.push_back(r.id);
    std::sort(ids.begin(), ids.end());
    return ids;
}

/// IDs the reference evaluator says match.
inline std::vector<std::uint64_t> reference_ids(std::size_t n, const Filter& filter) {
    std::vector<std::uint64_t> ids;
    for (std::uint64_t i = 0; i < n; ++i)
        if (ref_eval(filter.root(), meta_for(i))) ids.push_back(i);
    return ids;
}

/// Checks the range invariants: sorted, unique, live, all inside the radius.
template <class Index>
void check_range(const Index& index, const Results& r, float radius) {
    check_results(index, r);
    bool inside = true;
    for (const auto& x : r) inside = inside && x.distance <= radius;
    CHECK(inside);
}

/// HNSW's exact search equals Flat's for every query: both store the same vectors.
inline bool same_contents(const HnswIndex& h, const FlatIndex& f, const Vectors& queries, std::size_t k = 10) {
    SearchOptions exact;
    exact.strategy = Strategy::ForceExact;
    for (const auto& q : queries)
        if (!same_results(tie_sorted(h.search(q, k, 64, exact)), tie_sorted(f.search(q, k)))) return false;
    return true;
}

inline std::string save_bytes(const FlatIndex& f) {
    std::ostringstream out(std::ios::binary);
    f.save(out);
    return out.str();
}

inline std::string save_bytes(const SparseIndex& x) {
    std::ostringstream out;
    x.save(out);
    return out.str();
}

inline std::string save_bytes(const HnswIndex& h) {
    std::ostringstream out(std::ios::binary);
    h.save(out);
    return out.str();
}

inline std::unique_ptr<FlatIndex> load_flat(const std::string& bytes) {
    std::istringstream in(bytes, std::ios::binary);
    return FlatIndex::load(in);
}

inline std::unique_ptr<HnswIndex> load_hnsw(const std::string& bytes) {
    std::istringstream in(bytes, std::ios::binary);
    return HnswIndex::load(in);
}

/// A unique temporary file path for one test.
inline std::string temp_path(const std::string& name) {
    // A token per process: test groups run in parallel (ctest -j), and two runs
    // on one machine must never share a file.
    static const std::string token = std::to_string(std::random_device{}());
    return (std::filesystem::temp_directory_path() / ("hnsw_lite_test_" + token + "_" + name + ".bin")).string();
}

/// Temporary files a save left next to `path` ("<path>.tmp-..."): must be none.
inline std::size_t temporaries_left(const std::string& path) {
    const std::filesystem::path p(path);
    const std::filesystem::path dir = p.parent_path();
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return 0;
    const std::string prefix = p.filename().string() + ".tmp";
    std::size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec))
        if (entry.path().filename().string().rfind(prefix, 0) == 0) ++n;
    return n;
}

inline std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline void write_file(const std::string& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), std::streamsize(bytes.size()));
}

/// Every link of every slot, for comparing two graphs exactly.
inline std::vector<std::vector<NodeId>> all_links(const HnswIndex& h) {
    std::vector<std::vector<NodeId>> out;
    const GraphStorage& g = h.storage().graph();
    for (NodeId n = 0; n < h.storage().size(); ++n)
        for (int l = 0; l <= g.level(n); ++l) {
            auto s = g.links(n, l);
            out.emplace_back(s.begin(), s.begin() + std::ptrdiff_t(GraphStorage::count(s)));
        }
    return out;
}

/// A file split into its header and sections, so tests can edit a section's
/// payload and recompute its checksum (to test validation, not the checksum).
struct ParsedFile {
    std::string header;
    std::vector<std::pair<std::uint32_t, std::string>> sections;  // (tag, payload)

    static ParsedFile parse(const std::string& bytes) {
        ParsedFile f;
        f.header = bytes.substr(0, 24);
        std::size_t at = 24;
        while (at < bytes.size()) {
            const auto t = persist::from_little_endian<std::uint32_t>(reinterpret_cast<const unsigned char*>(&bytes[at]));
            const auto len = persist::from_little_endian<std::uint64_t>(reinterpret_cast<const unsigned char*>(&bytes[at + 4]));
            f.sections.push_back({t, bytes.substr(at + 12, std::size_t(len))});
            at += 12 + std::size_t(len) + 4;
        }
        return f;
    }

    std::string& payload(const char (&name)[5]) {
        for (auto& [t, p] : sections)
            if (t == persist::tag(name)) return p;
        throw std::logic_error("no such section");
    }

    std::string assemble() const {
        std::string out = header;
        for (const auto& [t, p] : sections) {
            unsigned char head[12], crc[4];
            persist::to_little_endian(t, head);
            persist::to_little_endian(std::uint64_t(p.size()), head + 4);
            persist::to_little_endian(persist::crc32(0, p.data(), p.size()), crc);
            out.append(reinterpret_cast<const char*>(head), 12).append(p).append(reinterpret_cast<const char*>(crc), 4);
        }
        return out;
    }
};

template <class T>
void poke(std::string& s, std::size_t at, T value) {
    persist::to_little_endian(value, reinterpret_cast<unsigned char*>(&s[at]));
}

/// Vectors of small whole numbers: every distance kernel sums them exactly, so
/// the same index is built identically on every CPU and platform.
inline std::vector<float> integer_vector(std::mt19937& rng, std::size_t dim) {
    std::vector<float> v(dim);
    for (float& x : v) x = float((rng() >> 28) & 15u);
    return v;
}

/// The index stored in tests/data/golden_hnsw_v1.bin and _v2.bin (format versions 1 and 2).
inline std::unique_ptr<HnswIndex> golden_hnsw() {
    HnswParams p;
    p.M = 8;
    p.ef_construction = 40;
    p.seed = 7;
    auto h = std::make_unique<HnswIndex>(8, Metric::L2, p, Schema::dynamic({{"category", FieldType::Keyword}}));
    h->create_payload_index("category");
    std::mt19937 rng(2026);
    for (std::uint64_t i = 0; i < 300; ++i)
        h->add(i, integer_vector(rng, 8),
               Metadata().set("category", kCategories[i % 5]).set("n", std::int64_t(i)).set_tags("t", {i % 2 ? "odd" : "even"}));
    for (std::uint64_t i = 0; i < 300; i += 7) h->remove(i);
    for (std::uint64_t i = 1; i < 300; i += 11)
        if (h->contains(i)) h->update(i, integer_vector(rng, 8));
    h->set_planner_params(PlannerParams{500, 0.02, 128, 16.0});
    return h;
}

/// The index stored in tests/data/golden_flat_v1.bin and _v2.bin (format versions 1 and 2).
inline std::unique_ptr<FlatIndex> golden_flat() {
    auto f = std::make_unique<FlatIndex>(8, Metric::L2, Schema::strict({{"category", FieldType::Keyword}, {"n", FieldType::Int}}));
    std::mt19937 rng(2027);
    for (std::uint64_t i = 0; i < 100; ++i)
        f->add(1000 + i, integer_vector(rng, 8), Metadata().set("category", kCategories[i % 5]).set("n", std::int64_t(i)));
    for (std::uint64_t i = 0; i < 100; i += 9) f->remove(1000 + i);
    f->update(1001, integer_vector(rng, 8));
    return f;
}

inline std::string golden_path(const char* name) { return std::string(HNSW_TEST_DATA_DIR) + "/" + name; }

/// The index stored in tests/data/golden_flat_ivf_v3.bin: a Flat index with a
/// trained inverted file (8 lists), from whole numbers, so every distance is exact
/// and every CPU assigns the same lists.
inline std::unique_ptr<FlatIndex> golden_ivf() {
    IvfParams ivf;
    ivf.lists = 8;
    ivf.probes = 3;
    ivf.train_after = 200;
    auto f = std::make_unique<FlatIndex>(12, Metric::L2, Schema::dynamic(), QuantizationParams{}, ivf);
    std::mt19937 rng(2031);
    for (std::uint64_t i = 0; i < 260; ++i) f->add(i, integer_vector(rng, 12));
    for (std::uint64_t i = 0; i < 260; i += 23) f->remove(i);
    return f;
}

/// The index stored in tests/data/golden_hnsw_pq_v3.bin: PQ codes only (4 parts),
/// trained by k-means on whole numbers; identical on every CPU.
inline std::unique_ptr<HnswIndex> golden_pq() {
    HnswParams p;
    p.M = 8;
    p.ef_construction = 40;
    p.seed = 13;
    p.quantization.codec = CodecKind::PQ;
    p.quantization.train_after = 300;
    p.quantization.pq_subspaces = 4;
    p.quantization.keep_full_vectors = false;
    auto h = std::make_unique<HnswIndex>(16, Metric::L2, p);
    std::mt19937 rng(2030);
    for (std::uint64_t i = 0; i < 350; ++i) h->add(i, integer_vector(rng, 16));
    for (std::uint64_t i = 0; i < 350; i += 19) h->remove(i);
    return h;
}

/// The index stored in tests/data/golden_hnsw_binary_v3.bin: binary codes only,
/// from whole numbers (thresholds are means: exact here), identical on every CPU.
inline std::unique_ptr<HnswIndex> golden_binary() {
    HnswParams p;
    p.M = 8;
    p.ef_construction = 40;
    p.seed = 11;
    p.quantization.codec = CodecKind::Binary;
    p.quantization.train_after = 64;
    p.quantization.keep_full_vectors = false;
    auto h = std::make_unique<HnswIndex>(16, Metric::L2, p);
    std::mt19937 rng(2029);
    for (std::uint64_t i = 0; i < 200; ++i) h->add(i, integer_vector(rng, 16));
    for (std::uint64_t i = 0; i < 200; i += 17) h->remove(i);
    return h;
}

/// The index stored in tests/data/golden_hnsw_sq8_v3.bin: SQ8-trained, from whole
/// numbers, so its codes are identical on every CPU.
inline std::unique_ptr<HnswIndex> golden_sq8() {
    HnswParams p;
    p.M = 8;
    p.ef_construction = 40;
    p.seed = 9;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 100;
    auto h = std::make_unique<HnswIndex>(8, Metric::L2, p);
    std::mt19937 rng(2028);
    for (std::uint64_t i = 0; i < 250; ++i) h->add(i, integer_vector(rng, 8));
    for (std::uint64_t i = 0; i < 250; i += 13) h->remove(i);
    return h;
}

/// Runs `fn` on its own thread. If it has not finished within `seconds`, the test
/// program reports a deadlock and exits, so CI fails instead of hanging.
template <class Fn>
void with_watchdog(double seconds, const char* what, Fn&& fn) {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
    std::exception_ptr error;
    std::thread worker([&] {
        try {
            fn();
        } catch (...) {
            error = std::current_exception();
        }
        std::lock_guard<std::mutex> l(m);
        done = true;
        cv.notify_all();
    });
    {
        std::unique_lock<std::mutex> l(m);
        if (!cv.wait_for(l, std::chrono::duration<double>(seconds), [&] { return done; })) {
            std::fprintf(stderr, "\nDEADLOCK: %s did not finish within %.0f seconds\n", what, seconds);
            std::fflush(stderr);
            std::_Exit(3);
        }
    }
    worker.join();
    if (error) std::rethrow_exception(error);
}

/// Problems found by worker threads; checked by the main thread afterwards.
struct Problems {
    std::atomic<long> unsorted{0}, duplicate{0}, not_finite{0}, unknown_id{0}, unexpected_exception{0};
    long total() const {
        return unsorted.load() + duplicate.load() + not_finite.load() + unknown_id.load() + unexpected_exception.load();
    }
};

/// Checks one result list: sorted, no repeated ID, finite distances, IDs below `id_limit`.
inline void check_results(const std::vector<SearchResult>& r, std::uint64_t id_limit, Problems& p) {
    std::set<std::uint64_t> seen;
    for (std::size_t i = 0; i < r.size(); ++i) {
        if (i > 0 && r[i].distance < r[i - 1].distance) ++p.unsorted;
        if (!seen.insert(r[i].id).second) ++p.duplicate;
        if (!std::isfinite(r[i].distance)) ++p.not_finite;
        if (r[i].id >= id_limit) ++p.unknown_id;
    }
}

/// Starts `n` threads running fn(thread_index) and joins them.
template <class Fn>
void run_threads(std::size_t n, Fn&& fn) {
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < n; ++t) threads.emplace_back([&, t] { fn(t); });
    for (auto& th : threads) th.join();
}

inline std::vector<std::uint64_t> id_range(std::uint64_t first, std::uint64_t count) {
    std::vector<std::uint64_t> ids(count);
    std::iota(ids.begin(), ids.end(), first);
    return ids;
}

/// The fraction of live nodes reachable on level 0 from the entry point.
inline double level0_reachable(const HnswIndex& h) {
    const GraphStorage& g = h.storage().graph();
    const IdMap& ids = h.storage().ids();
    std::vector<char> seen(h.storage().size(), 0);
    std::vector<NodeId> stack{h.entry_point()};
    seen[h.entry_point()] = 1;
    while (!stack.empty()) {
        const NodeId n = stack.back();
        stack.pop_back();
        for (NodeId m : g.links(n, 0)) {
            if (m == kEmpty) break;
            if (!seen[m]) {
                seen[m] = 1;
                stack.push_back(m);
            }
        }
    }
    std::size_t live = 0, reached = 0;
    for (NodeId n = 0; n < h.storage().size(); ++n)
        if (!ids.is_deleted(n)) {
            ++live;
            reached += std::size_t(seen[n]);
        }
    return double(reached) / double(live);
}

/// Filters with their expected matches, computed from meta_for(i) directly
/// (IDs divisible by 11 have only a category).
struct FilterCase {
    const char* name;
    Filter filter;
    std::function<bool(std::uint64_t)> expected;
};

inline std::vector<FilterCase> filter_cases() {
    auto full = [](std::uint64_t i) { return i % 11 != 0; };
    return {
        {"eq", Filter::eq("category", "tech"), [](std::uint64_t i) { return i % 5 == 2; }},
        {"range", Filter::ge("year", 2005) && Filter::lt("year", 2010),
         [=](std::uint64_t i) { return full(i) && 2000 + i % 25 >= 2005 && 2000 + i % 25 < 2010; }},
        {"in", Filter::in("category", {"news", "food"}), [](std::uint64_t i) { return i % 5 == 0 || i % 5 == 4; }},
        {"tag", Filter::has_tag("tags", "a"), [=](std::uint64_t i) { return full(i) && i % 2 == 1; }},
        {"all_tags", Filter::has_all_tags("tags", {"a", "b"}), [=](std::uint64_t i) { return full(i) && i % 2 == 1 && i % 3 == 0; }},
        {"not_exists", !Filter::exists("year"), [](std::uint64_t i) { return i % 11 == 0; }},
        {"or", Filter::eq("category", "music") || Filter::has_tag("tags", "c"),
         [=](std::uint64_t i) { return i % 5 == 3 || (full(i) && i % 7 == 0); }},
        {"and", Filter::eq("in_stock", true) && Filter::gt("price", 100.0),
         [=](std::uint64_t i) { return full(i) && i % 3 == 0 && double(i % 100) * 1.5 > 100.0; }},
    };
}

/// Every page of a scan, concatenated; also checks each page's shape.
inline std::vector<Record> scan_all(const auto& index, ScanOptions o, bool& pages_ok) {
    std::vector<Record> all;
    for (int guard = 0; guard < 100000; ++guard) {
        const Page page = index.scan(o);
        pages_ok = pages_ok && page.records.size() <= o.limit;
        if (page.next) pages_ok = pages_ok && page.records.size() == o.limit && page.records.back().id == *page.next;
        all.insert(all.end(), page.records.begin(), page.records.end());
        if (!page.next) return all;
        o.after = page.next;
    }
    pages_ok = false;
    return all;
}

inline std::vector<std::uint64_t> ids_of(const std::vector<Record>& records) {
    std::vector<std::uint64_t> ids;
    for (const Record& r : records) ids.push_back(r.id);
    return ids;
}

inline bool sorted_and_unique(const std::vector<SearchResult>& r) {
    std::set<std::uint64_t> seen;
    for (std::size_t i = 0; i < r.size(); ++i)
        if ((i > 0 && r[i].distance < r[i - 1].distance) || !seen.insert(r[i].id).second) return false;
    return true;
}

inline QuantizationParams sq8(std::size_t train_after = 1000, bool rerank = true) {
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = train_after;
    q.rerank = rerank;
    return q;
}

/// Every live vector's code equals a fresh encoding of its stored vector (with
/// codes only, of its decoded vector: decoding then encoding must be lossless).
inline bool codes_match(const HnswIndex& h) {
    const VectorCodec* c = h.codec();
    if (!c || !c->trained()) return false;
    std::vector<std::uint8_t> expected(c->code_size());
    const bool codes_only = !h.storage().vectors().has_values();
    std::vector<float> decoded(c->dim());
    for (NodeId n = 0; n < h.storage().size(); ++n) {
        if (h.storage().ids().is_deleted(n)) continue;
        if (codes_only) {
            c->decode(h.get_code(h.storage().ids().external(n))->data(), decoded);
            c->encode(decoded, expected.data());
        } else {
            c->encode(h.storage().vectors().get(n), expected.data());
        }
        if (*h.get_code(h.storage().ids().external(n)) != expected) return false;
    }
    return true;
}

inline bool codes_match(const FlatIndex& f) {  // L2: the stored vector is the vector as given
    const VectorCodec* c = f.codec();
    if (!c || !c->trained()) return false;
    std::vector<std::uint8_t> expected(c->code_size());
    ScanOptions all;
    all.limit = 1000000;
    for (const Record& r : f.scan(all).records) {
        c->encode(r.vector, expected.data());
        if (*f.get_code(r.id) != expected) return false;
    }
    return true;
}

inline QuantizationParams truncate_to(std::size_t n) {
    QuantizationParams q;
    q.truncate_to = n;
    return q;
}

inline HnswParams hnsw_truncate(std::size_t n) {
    HnswParams p;
    p.quantization.truncate_to = n;
    return p;
}

inline QuantizationParams lean(std::size_t truncate = 0) {
    QuantizationParams q;
    q.truncate_to = truncate;
    q.keep_full_vectors = false;
    return q;
}

/// The same results up to the order of ties: identical distances, and the same
/// IDs in each group of equal distance (except the last group, which the k
/// cutoff may split differently: any of its members is a correct answer).
inline bool same_up_to_ties(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].distance != b[i].distance) return false;
    for (std::size_t i = 0; i < a.size();) {
        std::size_t j = i;
        while (j < a.size() && a[j].distance == a[i].distance) ++j;
        if (j < a.size()) {  // a complete group: the same members
            std::multiset<std::uint64_t> x, y;
            for (std::size_t t = i; t < j; ++t) { x.insert(a[t].id); y.insert(b[t].id); }
            if (x != y) return false;
        }
        i = j;
    }
    return true;
}

/// The lists hold every vector exactly once; and, when full vectors are kept,
/// every vector searched with a single probe finds itself (or an identical copy)
/// first: it sits in the list nearest to it. With codes only, a vector added after
/// training is placed by its true vector, whose nearest list can differ from its
/// decoded one's, so only the bookkeeping is checked.
inline bool lists_consistent(const FlatIndex& f) {
    if (!f.lists_trained()) return false;
    std::size_t total = 0;
    for (std::size_t s : f.list_sizes()) total += s;
    if (total != f.size()) return false;
    ScanOptions ids;
    ids.limit = 1000000;
    ids.with_vectors = false;
    ids.with_metadata = false;
    std::vector<std::size_t> counted(f.list_sizes().size(), 0);
    for (const Record& r : f.scan(ids).records) {
        const auto l = f.list_of(r.id);
        if (!l || *l >= counted.size()) return false;
        ++counted[*l];
    }
    if (counted != f.list_sizes()) return false;
    if (!f.has_vector_values()) return true;
    SearchOptions one;
    one.probes = 1;
    ScanOptions all;
    all.limit = 1000000;
    for (const Record& r : f.scan(all).records) {
        auto in = r.vector;
        in.resize(f.dim(), 0.0f);  // truncating indexes read back the indexed values only
        const auto top = f.search(in, 1, one);
        if (top.empty() || (top[0].id != r.id && top[0].distance > 1e-5f)) return false;
    }
    return true;
}

template <class T>
std::string le(T v) {
    unsigned char b[sizeof(T)];
    persist::to_little_endian(v, b);
    return std::string(reinterpret_cast<const char*>(b), sizeof(T));
}

inline std::size_t disk_reachable(const DiskIndex& d) {
    std::vector<bool> seen(d.size(), false);
    std::vector<NodeId> queue{d.medoid()};
    seen[d.medoid()] = true;
    for (std::size_t h = 0; h < queue.size(); ++h)
        for (NodeId nb : d.read_node(queue[h]).neighbors)
            if (!seen[nb]) {
                seen[nb] = true;
                queue.push_back(nb);
            }
    return queue.size();
}

/// Vectors around 10 cluster centres, shifted by `shift` in every dimension and
/// scaled by `scale`: the same kind of data, moved (drift).
inline Vectors drifted(std::size_t n, std::size_t dim, unsigned seed, float shift, float scale = 1.0f) {
    auto v = clustered(n, dim, 10, seed);
    for (auto& x : v)
        for (float& y : x) y = y * scale + shift;
    return v;
}

inline HealthReport quick_health(const HnswIndex& h) {
    HealthOptions o;
    o.recall_sample = 0;
    return h.health(o);
}

/// Every record of an index (ID, stored vector, metadata), for comparisons.
template <class Index>
std::map<std::uint64_t, std::pair<std::vector<float>, Metadata>> records_of(const Index& h) {
    std::map<std::uint64_t, std::pair<std::vector<float>, Metadata>> out;
    ScanOptions o;
    o.limit = 1000000;
    for (const Record& r : h.scan(o).records) out[r.id] = {r.vector, r.metadata};
    return out;
}

/// A fresh log for an index, and its path.
inline WalWriter new_log(const std::string& path, std::uint64_t first_lsn = 1) {
    std::filesystem::remove(path);
    return WalWriter::create(path, 4242, first_lsn);
}

/// A fresh, empty directory.
inline std::string durable_dir(const std::string& name) {
    const std::string d = temp_path(name) + ".dir";
    std::filesystem::remove_all(d);
    return d;
}

/// A crash, as far as the files go: copy the directory as it is now (everything
/// written so far, as a process crash leaves it), minus the lock.
inline std::string crash_copy(const std::string& dir, const std::string& name) {
    const std::string c = durable_dir(name);
    std::filesystem::create_directories(c);
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().filename() != "LOCK") std::filesystem::copy_file(e.path(), std::filesystem::path(c) / e.path().filename());
    return c;
}

inline std::vector<std::string> files_of(const std::string& dir, const std::string& prefix) {
    std::vector<std::string> out;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().filename().string().rfind(prefix, 0) == 0) out.push_back(e.path().filename().string());
    std::sort(out.begin(), out.end());
    return out;
}

inline const char* const kWords[] = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"};

inline std::string text_for(std::uint64_t id) {
    std::string t = "document " + std::to_string(id);
    for (std::uint64_t i = 0; i < 4; ++i) t += std::string(" ") + kWords[(id * 7 + i * 3) % 12];
    if (id % 50 == 7) t += " rareword";
    return t;
}

inline CollectionOptions co_options(std::size_t dim = 8, bool sparse = false) {
    CollectionOptions o;
    o.dim = dim;
    o.metric = Metric::L2;
    o.sparse = sparse;
    o.bm25.avg_doc_length = 6;
    return o;
}

inline Document co_doc(const Vectors& data, std::uint64_t id, bool sparse = false) {
    Document d;
    d.vector = data[id % data.size()];
    d.text = text_for(id);
    if (sparse) d.sparse = {{std::uint32_t(id % 30), std::uint32_t(30 + id % 7)}, {1.0f, 0.5f}};
    d.metadata = meta_for(id);
    return d;
}

inline std::string co_bytes(const Collection& c) {
    std::ostringstream out;
    c.save(out);
    return std::move(out).str();
}

inline std::string co_dir(const std::string& name) {
    const std::string d = temp_path(name) + ".dir";
    std::filesystem::remove_all(d);
    return d;
}

inline std::vector<std::uint64_t> scan_all(const Collection& c, CollectionScanOptions o, std::size_t* pages = nullptr) {
    std::vector<std::uint64_t> ids;
    std::size_t n = 0;
    for (;;) {
        const CollectionPage page = c.scan(o);
        ++n;
        CHECK(page.documents.size() <= o.limit);
        for (const auto& d : page.documents) ids.push_back(d.id);
        if (!page.next) break;
        CHECK(page.next == page.documents.back().id);
        o.after = page.next;
    }
    if (pages) *pages = n;
    return ids;
}
