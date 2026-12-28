/**
 * @file test_matrix.cpp
 * @brief Tests of the group "matrix": every option with every search, every codec with every
 *        way of rebuilding and storing it, every search with a predicate that misbehaves, bad and
 *        extreme arguments, saves that meet each other or a full disk
 *        (run: test_comprehensive --group matrix).
 *
 * A search must do what an option says or refuse it: one that is ignored without a word
 * gives wrong answers that look right.
 */
#include "helpers.h"

#include <iostream>

#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#endif

namespace {

constexpr std::size_t kDim = 16;
constexpr std::size_t kRows = 400;

using Ids = std::vector<std::uint64_t>;

std::vector<float> numbers(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

const std::vector<float>& data() {
    static const std::vector<float> v = numbers((kRows + 1) * kDim, 1);
    return v;
}
std::span<const float> row(std::size_t i) { return std::span<const float>(data()).subspan(i * kDim, kDim); }
const std::vector<float>& queries() {
    static const std::vector<float> v = numbers(3 * kDim, 9);
    return v;
}
std::span<const float> query() { return std::span<const float>(queries()).first(kDim); }

Ids first_ids(std::size_t n) {
    Ids ids(n);
    std::iota(ids.begin(), ids.end(), std::uint64_t(0));
    return ids;
}

/// Year: the last digit of the ID. Pop: 1 to 7. G: five groups.
Metadata about(std::uint64_t id) {
    Metadata m;
    m.set("year", std::int64_t(id % 10));
    m.set("pop", double(1 + id % 7));
    m.set("g", "g" + std::to_string(id % 5));
    return m;
}
std::vector<Metadata> about_all(std::size_t n) {
    std::vector<Metadata> all;
    for (std::size_t i = 0; i < n; ++i) all.push_back(about(i));
    return all;
}

QuantizationParams codec_params(CodecKind codec) {
    QuantizationParams q;
    q.codec = codec;
    q.train_after = 100;
    return q;
}

std::unique_ptr<HnswIndex> hnsw(std::size_t n, CodecKind codec = CodecKind::None) {
    HnswParams p;
    p.M = 8;
    p.ef_construction = 60;
    p.quantization = codec_params(codec);
    auto x = std::make_unique<HnswIndex>(kDim, Metric::L2, p);
    if (n > 0) x->add_batch(first_ids(n), std::span<const float>(data()).first(n * kDim), about_all(n), 1);
    return x;
}

std::unique_ptr<FlatIndex> flat(std::size_t n, CodecKind codec = CodecKind::None, bool lists = false) {
    IvfParams ivf;
    if (lists) {
        ivf.lists = 8;
        ivf.probes = 2;
        ivf.train_after = 100;
    }
    auto x = std::make_unique<FlatIndex>(kDim, Metric::L2, Schema::dynamic(), codec_params(codec), ivf);
    if (n > 0) x->add_batch(first_ids(n), std::span<const float>(data()).first(n * kDim), about_all(n));
    return x;
}

std::unique_ptr<SparseIndex> sparse(std::size_t n) {
    auto x = std::make_unique<SparseIndex>();
    for (std::size_t i = 0; i < n; ++i) x->add(i, SparseVector{{std::uint32_t(i % 7), 9}, {1.0f, 1.0f + float(i % 13)}}, about(i));
    return x;
}

std::unique_ptr<MultiVectorIndex> multi(std::size_t n) {
    auto x = std::make_unique<MultiVectorIndex>(kDim, Metric::Cosine);
    for (std::size_t i = 0; i < n; ++i) x->add(i, std::span<const float>(data()).subspan(i * kDim, 2 * kDim));
    return x;
}

CollectionOptions collection_options() {
    CollectionOptions o;
    o.dim = kDim;
    o.metric = Metric::L2;
    o.sparse = true;
    o.vectors = {{"img", 8, Metric::L2, false, {}}, {"tok", 8, Metric::Cosine, true, {}}};
    return o;
}

Document document(std::size_t i) {
    Document d;
    d.vector.assign(row(i).begin(), row(i).end());
    d.text = "word" + std::to_string(i % 9) + " common";
    d.sparse = SparseVector{{std::uint32_t(i % 7), 9}, {1.0f, 1.0f}};
    d.metadata = about(i);
    d.vectors["img"] = std::vector<float>(row(i).begin(), row(i).begin() + 8);
    d.vectors["tok"] = std::vector<float>(row(i).begin(), row(i).end());
    return d;
}

std::unique_ptr<Collection> collection(std::size_t n) {
    auto x = std::make_unique<Collection>(collection_options());
    for (std::size_t i = 0; i < n; ++i) x->add(i, document(i));
    return x;
}

/// A query of one part of the documents: 0 vector, 1 text, 2 sparse, 3 img, 4 tok.
CollectionQuery part_query(int part) {
    CollectionQuery q;
    if (part == 0) q.vector.assign(query().begin(), query().end());
    if (part == 1) q.text = "common";
    if (part == 2) q.sparse = SparseVector{{9}, {1.0f}};
    if (part == 3) q.vectors["img"] = std::vector<float>(8, 0.5f);
    if (part == 4) q.vectors["tok"] = std::vector<float>(16, 0.5f);
    return q;
}

struct DiskFile {
    std::string path;
    explicit DiskFile(const std::string& name, std::size_t n = kRows) : path(temp_path(name)) {
        DiskIndexParams p;
        p.graph.R = 16;
        p.graph.L = 32;
        DiskIndex::build(path, first_ids(n), std::span<const float>(data()).first(n * kDim), kDim, Metric::L2, p, about_all(n));
    }
    ~DiskFile() { std::remove(path.c_str()); }
};

// ---------------------------------------------------------------- options

/// One way to search: its results with the options given.
struct Method {
    std::string name;
    std::function<Results(const SearchOptions&)> search;
};

struct Subjects {
    std::vector<std::shared_ptr<HnswIndex>> graphs;
    std::vector<std::shared_ptr<FlatIndex>> flats;
    std::shared_ptr<SparseIndex> postings = sparse(kRows);
    std::shared_ptr<MultiVectorIndex> multis = multi(kRows);
    DiskFile file{"matrix_options"};
    std::shared_ptr<DiskIndex> disk = DiskIndex::open(file.path);
    std::vector<Method> methods;

    Subjects() {
        for (const CodecKind c : {CodecKind::None, CodecKind::SQ8}) {
            const std::shared_ptr<HnswIndex> x = hnsw(kRows, c);
            graphs.push_back(x);
            const std::string name = c == CodecKind::None ? "hnsw" : "hnsw sq8";
            methods.push_back({name + ".search", [x](const SearchOptions& o) { return x->search(query(), 10, 200, o); }});
            methods.push_back({name + ".search_batch", [x](const SearchOptions& o) { return x->search_batch(queries(), 10, 200, 2, o)[0]; }});
            methods.push_back({name + ".search_by_id", [x](const SearchOptions& o) { return *x->search_by_id(3, 10, 200, o); }});
            methods.push_back({name + ".search_range", [x](const SearchOptions& o) { return x->search_range(query(), 1e9f, 40, o); }});
        }
        for (int kind = 0; kind < 4; ++kind) {
            const std::shared_ptr<FlatIndex> x = flat(kRows, kind == 1 ? CodecKind::SQ8 : kind == 3 ? CodecKind::PQ4 : CodecKind::None, kind == 2);
            flats.push_back(x);
            const std::string name = std::vector<std::string>{"flat", "flat sq8", "flat ivf", "flat pq4"}[std::size_t(kind)];
            methods.push_back({name + ".search", [x](const SearchOptions& o) { return x->search(query(), 10, o); }});
            methods.push_back({name + ".search_batch", [x](const SearchOptions& o) { return x->search_batch(queries(), 10, 2, o)[0]; }});
            methods.push_back({name + ".search_by_id", [x](const SearchOptions& o) { return *x->search_by_id(3, 10, o); }});
            methods.push_back({name + ".search_range", [x](const SearchOptions& o) { return x->search_range(query(), 1e9f, 40, o); }});
        }
        methods.push_back({"disk.search", [x = disk](const SearchOptions& o) { return x->search(query(), 10, {}, o); }});
        methods.push_back({"disk.search_batch", [x = disk](const SearchOptions& o) { return x->search_batch(queries(), 10, {}, 2, o)[0]; }});
        methods.push_back({"disk.search_by_id", [x = disk](const SearchOptions& o) { return *x->search_by_id(3, 10, {}, o); }});
        methods.push_back({"sparse.search", [x = postings](const SearchOptions& o) { return x->search(SparseVector{{1, 2, 9}, {1, 1, 1}}, 10, o); }});
        methods.push_back({"multivector.search", [x = multis](const SearchOptions& o) { return x->search(std::span<const float>(queries()).first(2 * kDim), 10, o); }});
    }
};

bool only(const Results& r, const std::function<bool(std::uint64_t)>& allowed) {
    return std::all_of(r.begin(), r.end(), [&](const SearchResult& h) { return allowed(h.id); });
}
bool differ(const Results& a, const Results& b) {
    if (a.size() != b.size()) return true;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || a[i].score != b[i].score) return true;
    return false;
}

/// Tries `set` with every method: each must refuse it (std::invalid_argument) or satisfy
/// `obeyed`. Returns how many obeyed.
std::size_t obeyed_or_refused(const Subjects& s, const std::string& option, const std::function<void(SearchOptions&)>& set,
                              const std::function<bool(const Results&, const Results& without)>& obeyed) {
    std::size_t n = 0;
    for (const Method& m : s.methods) {
        SearchOptions o;
        set(o);
        const Results without = m.search({});
        CHECK(!without.empty());
        try {
            const bool ok = obeyed(m.search(o), without);
            if (!ok) std::cerr << "    " << m.name << " ignores " << option << "\n";
            CHECK(ok);
            ++n;
        } catch (const std::invalid_argument&) {
        }
    }
    return n;
}

}  // namespace

TEST(matrix, mx01_every_option_is_obeyed_or_refused) {
    const Subjects s;
    const std::size_t all = s.methods.size();
    ScoreModifiers popular;
    popular.multipliers.push_back({});
    popular.multipliers[0].field = "pop";
    // Which vectors may be returned: ignoring one of these would show what the caller must not see.
    const std::size_t among = obeyed_or_refused(s, "among", [](SearchOptions& o) { o.among = Ids{5, 6, 17}; },
                                                [](const Results& r, const Results&) { return only(r, [](std::uint64_t id) { return id == 5 || id == 6 || id == 17; }); });
    CHECK(among >= 7);  // HNSW but for its ranges, and sparse
    CHECK(obeyed_or_refused(s, "an empty among", [](SearchOptions& o) { o.among = Ids{}; }, [](const Results& r, const Results&) { return r.empty(); }) == among);
    CHECK(obeyed_or_refused(s, "filter", [](SearchOptions& o) { o.filter = Filter::eq("year", std::int64_t(4)); },
                            [](const Results& r, const Results&) { return only(r, [](std::uint64_t id) { return id % 10 == 4; }); }) >= all - 1);
    CHECK(obeyed_or_refused(s, "predicate", [](SearchOptions& o) { o.predicate = [](std::uint64_t id) { return id % 10 == 3; }; },
                            [](const Results& r, const Results&) { return !r.empty() && only(r, [](std::uint64_t id) { return id % 10 == 3; }); }) == all);
    // How results are ordered.
    (void)obeyed_or_refused(s, "modifiers", [&](SearchOptions& o) { o.modifiers = popular; }, differ);
    (void)obeyed_or_refused(s, "diversity", [](SearchOptions& o) { o.diversity = 0.05; }, differ);
    // Nonsense is refused by all that would use the option, and by all that would not.
    const auto never = [](const Results&, const Results&) { return false; };
    for (const double bad : {-0.5, 7.0, double(kNaN)}) CHECK(obeyed_or_refused(s, "an invalid diversity", [&](SearchOptions& o) { o.diversity = bad; }, never) == 0);
    ScoreModifiers unnamed;
    unnamed.multipliers.push_back({});
    CHECK(obeyed_or_refused(s, "an invalid modifier", [&](SearchOptions& o) { o.modifiers = unnamed; }, never) == 0);
}

TEST(matrix, mx02_every_search_stops_when_asked) {
    const Subjects s;
    const std::atomic<bool> stop{true};
    for (const Method& m : s.methods) {
        for (const bool cancel : {false, true}) {
            SearchStats stats;
            SearchOptions o;
            o.stats = &stats;
            if (m.name.rfind("flat ivf", 0) == 0) o.probes = 8;  // two lists end before anything looks at the clock
            if (cancel) o.cancel = &stop;
            else o.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
            const Results r = m.search(o);
            CHECK(only(r, [](std::uint64_t id) { return id < kRows; }));
            if (!stats.stopped_early) std::cerr << "    " << m.name << (cancel ? " (cancel)" : " (deadline)") << " did not report a stop\n";
            CHECK(stats.stopped_early);
        }
    }
}

TEST(matrix, mx03_an_acorn_search_stops_when_asked) {
    // Enough vectors that a search which does not look at the flag does much more work.
    const std::size_t n = 12000;
    const std::vector<float> v = numbers(n * kDim, 3);
    HnswIndex x(kDim, Metric::L2);
    x.add_batch(first_ids(n), v, about_all(n), 0);
    SearchOptions o;
    o.strategy = Strategy::ForceAcorn;
    o.filter = Filter::lt("year", std::int64_t(5));
    SearchStats full, cut;
    o.stats = &full;
    CHECK(x.search(query(), 10, 200, o).size() == 10);
    CHECK(full.strategy == Strategy::ForceAcorn && !full.stopped_early);
    o.stats = &cut;
    const std::atomic<bool> stop{true};
    o.cancel = &stop;
    const Results r = x.search(query(), 10, 200, o);
    CHECK(cut.stopped_early);
    CHECK(only(r, [](std::uint64_t id) { return id % 10 < 5; }));
    if (2 * cut.distance_computations >= full.distance_computations) std::cerr << "    " << cut.distance_computations << " distances of " << full.distance_computations << "\n";
    CHECK(2 * cut.distance_computations < full.distance_computations);
}

// ---------------------------------------------------------------- codecs

namespace {

/// Built, rebuilt, and rebuilt after removals: each time a saved and a mapped copy must
/// answer as the original does.
template <class Index, class Search>
void check_copies(Index& x, std::size_t n, std::span<const float> another, const std::string& name, Search search) {
    const std::string file = temp_path("matrix_codec");
    for (int stage = 0; stage < 3; ++stage) {
        if (stage == 2)
            for (std::size_t i = 1; i < n; i += 3) x.remove(i);
        if (stage > 0) x.rebuild();
        const Results want = search(x);
        for (const bool mapped : {false, true}) {
            std::string wrong;
            try {
                if (mapped) x.save_mapped(file);
                else x.save(file);
                const auto y = mapped ? Index::open_mmap(file) : Index::load(file);
                if (!same_results(search(*y), want)) wrong = "other results";
                if (y->get_vector(0) != x.get_vector(0)) wrong = "another vector";
                if (!mapped) {
                    (void)y->health();
                    y->add(n + 5, another);  // it goes on working, with the codec it has
                    if (!y->contains(n + 5)) wrong = "a vector added after loading is missing";
                }
            } catch (const std::invalid_argument&) {  // not every index can be mapped
                if (!mapped) wrong = "refused";
            } catch (const std::exception& e) {
                wrong = e.what();
            }
            if (!wrong.empty()) std::cerr << "    " << name << ", stage " << stage << (mapped ? ", mapped: " : ", saved: ") << wrong << "\n";
            CHECK(wrong.empty());
        }
    }
    std::remove(file.c_str());
}

}  // namespace

TEST(matrix, mx04_every_codec_rebuilt_and_stored) {
    const std::size_t n = 150, dim = 24;
    const std::vector<float> values = numbers(n * dim, 5);
    std::size_t built = 0;
    for (const CodecKind codec : {CodecKind::None, CodecKind::SQ8, CodecKind::Binary, CodecKind::PQ, CodecKind::F16, CodecKind::BF16, CodecKind::RaBitQ, CodecKind::RaBitQ2,
                                  CodecKind::RaBitQ4, CodecKind::PQ4})
        for (const Metric metric : {Metric::L2, Metric::Cosine, Metric::L1})
            for (const bool full : {true, false})
                for (const std::size_t truncate : {std::size_t(0), std::size_t(12)})
                    for (const std::size_t parts : {std::size_t(0), std::size_t(3)}) {
                        if (parts != 0 && codec != CodecKind::PQ && codec != CodecKind::PQ4) continue;
                        QuantizationParams q;
                        q.codec = codec;
                        q.train_after = 50;
                        q.keep_full_vectors = full;
                        q.truncate_to = truncate;
                        q.pq_subspaces = parts;
                        const std::string name = "codec " + std::to_string(int(codec)) + ", metric " + std::to_string(int(metric)) + (full ? "" : ", codes only") +
                                                 ", truncated to " + std::to_string(truncate) + ", " + std::to_string(parts) + " parts";
                        const std::span<const float> asked = std::span<const float>(values).first(dim);
                        for (int kind = 0; kind < 3; ++kind) {
                            try {
                                if (kind == 0) {
                                    HnswParams p;
                                    p.M = 6;
                                    p.ef_construction = 30;
                                    p.quantization = q;
                                    HnswIndex x(dim, metric, p);
                                    x.add_batch(first_ids(n), values, {}, 1);
                                    check_copies(x, n, asked, "hnsw, " + name, [&](const HnswIndex& y) { return y.search(asked, 10, 40); });
                                } else {
                                    IvfParams ivf;
                                    if (kind == 2) {
                                        ivf.lists = 4;
                                        ivf.probes = 2;
                                        ivf.train_after = 50;
                                    }
                                    FlatIndex x(dim, metric, Schema::dynamic(), q, ivf);
                                    x.add_batch(first_ids(n), values);
                                    check_copies(x, n, asked, (kind == 1 ? "flat, " : "flat ivf, ") + name, [&](const FlatIndex& y) { return y.search(asked, 10); });
                                }
                                ++built;
                            } catch (const std::invalid_argument&) {  // a combination the constructor refuses
                            }
                        }
                    }
    CHECK(built > 200);
}

// ---------------------------------------------------------------- predicates

namespace {

/// A search with a predicate of the caller's, on an object it may do things to.
struct Reentry {
    std::string name;
    /// change: what the predicate does. Returns what became of the search.
    std::function<std::string(bool another)> run;
};

template <class Make, class Search, class Change>
Reentry reentry(std::string name, Make make, Search search, Change change) {
    return {std::move(name), [=](bool another) -> std::string {
                auto x = make(), y = make();
                std::string r;
                try {
                    search(*x, [&](std::uint64_t) {
                        change(another ? *y : *x);
                        return true;
                    });
                    r = "completed";
                } catch (const std::logic_error&) {
                    r = "refused";
                }
                // Both still work.
                search(*x, [](std::uint64_t) { return true; });
                change(*x);
                change(*y);
                return r;
            }};
}

}  // namespace

TEST(matrix, mx05_a_predicate_that_changes_an_index_is_refused_everywhere) {
    // Refused with std::logic_error, on whatever thread the predicate runs. A search that
    // waits for itself instead would hang this test.
    std::vector<Reentry> all;
    const auto with = [](auto p) {
        SearchOptions o;
        o.predicate = p;
        return o;
    };
    const auto change = [](auto& x) { x.remove(17); };
    for (const CodecKind codec : {CodecKind::None, CodecKind::SQ8, CodecKind::PQ4, CodecKind::RaBitQ}) {
        const std::string c = " codec " + std::to_string(int(codec));
        const auto graph = [=] { return hnsw(200, codec); };
        for (const std::size_t threads : {std::size_t(1), std::size_t(3)})
            all.push_back(reentry("hnsw.search_batch" + c, graph, [=](auto& x, auto p) { x.search_batch(queries(), 5, 50, threads, with(p)); }, change));
        all.push_back(reentry("hnsw.search" + c, graph, [=](auto& x, auto p) { x.search(query(), 5, 50, with(p)); }, change));
        all.push_back(reentry("hnsw.search_range" + c, graph, [=](auto& x, auto p) { x.search_range(query(), 1e9f, 50, with(p)); }, change));
        for (const bool lists : {false, true}) {
            const auto scan = [=] { return flat(200, codec, lists); };
            const std::string f = c + (lists ? " ivf" : "");
            for (const std::size_t threads : {std::size_t(1), std::size_t(3)})
                all.push_back(reentry("flat.search_batch" + f, scan, [=](auto& x, auto p) { x.search_batch(queries(), 5, threads, with(p)); }, change));
            all.push_back(reentry("flat.search" + f, scan, [=](auto& x, auto p) { x.search(query(), 5, with(p)); }, change));
            all.push_back(reentry("flat.search_range" + f, scan, [=](auto& x, auto p) { x.search_range(query(), 1e9f, 50, with(p)); }, change));
        }
    }
    all.push_back(reentry("sparse.search", [] { return sparse(200); }, [=](auto& x, auto p) { x.search(SparseVector{{9, 1}, {1, 1}}, 5, with(p)); }, change));
    all.push_back(reentry("multivector.search", [] { return multi(200); }, [=](auto& x, auto p) { x.search(query(), 5, with(p)); }, change));
    for (int part = 0; part < 5; ++part)
        all.push_back(reentry("collection.search, part " + std::to_string(part), [] { return collection(60); },
                              [=](auto& x, auto p) {
                                  CollectionSearchOptions o;
                                  o.predicate = p;
                                  x.search(part_query(part), 5, o);
                                  x.search_groups(part_query(part), {"g"}, o);
                              },
                              change));
    for (const Reentry& r : all)
        for (const bool another : {false, true}) {  // another index: two such searches could wait for each other
            const std::string got = r.run(another);
            if (got != "refused") std::cerr << "    " << r.name << (another ? " (another one)" : "") << ": " << got << "\n";
            CHECK(got == "refused");
        }
}

// ---------------------------------------------------------------- arguments

TEST(matrix, mx06_bad_arguments_are_refused_empty_or_not) {
    const std::vector<float> small(3, 1.0f), nan(kDim, kNaN), inf(kDim, kInf);
    for (const std::size_t n : {std::size_t(0), std::size_t(60)}) {
        const auto h = hnsw(n);
        const auto f = flat(n);
        const auto s = sparse(n);
        const auto m = multi(n);
        const auto c = collection(n);
        for (const std::vector<float>* bad : {&small, &nan, &inf}) {
            for (const std::size_t k : {std::size_t(0), std::size_t(3)}) {
                CHECK_THROWS_AS(std::invalid_argument, (void)h->search(*bad, k));
                CHECK_THROWS_AS(std::invalid_argument, (void)h->search_batch(*bad, k));
                CHECK_THROWS_AS(std::invalid_argument, (void)f->search(*bad, k));
                CHECK_THROWS_AS(std::invalid_argument, (void)f->search_batch(*bad, k));
                CHECK_THROWS_AS(std::invalid_argument, (void)m->search(*bad, k));
                CollectionQuery q;
                q.vector = *bad;
                CHECK_THROWS_AS(std::invalid_argument, (void)c->search(q, k));
            }
            CHECK_THROWS_AS(std::invalid_argument, (void)h->search_range(*bad, 3));
            CHECK_THROWS_AS(std::invalid_argument, (void)f->search_range(*bad, 3));
            CollectionQuery q;
            q.vector = *bad;
            CHECK_THROWS_AS(std::invalid_argument, (void)c->search_groups(q, {"g"}));
            CHECK_THROWS_AS(std::invalid_argument, h->add(999, *bad));
            CHECK_THROWS_AS(std::invalid_argument, f->add(999, *bad));
            Document d = document(1);
            d.vector = *bad;
            CHECK_THROWS_AS(std::invalid_argument, c->add(999, d));
            for (const char* name : {"img", "tok"}) {
                CollectionQuery named;
                named.vectors[name] = std::vector<float>(bad->begin(), bad->begin() + std::ptrdiff_t(std::min<std::size_t>(8, bad->size())));
                CHECK_THROWS_AS(std::invalid_argument, (void)c->search(named, 3));
            }
        }
        for (const SparseVector& bad : {SparseVector{{1}, {kNaN}}, SparseVector{{1, 2}, {1.0f}}, SparseVector{{1, 1}, {1.0f, 1.0f}}}) {
            CHECK_THROWS_AS(std::invalid_argument, (void)s->search(bad, 3));
            CollectionQuery q;
            q.sparse = bad;
            CHECK_THROWS_AS(std::invalid_argument, (void)c->search(q, 3));
        }
        CHECK_THROWS_AS(std::invalid_argument, (void)c->search({}, 3));
        for (const double bad : {-1.0, double(kNaN), double(kInf)}) {
            const auto refused = [&](auto set) {
                CollectionSearchOptions o;
                set(o);
                CHECK_THROWS_AS(std::invalid_argument, (void)c->search(part_query(0), 3, o));
            };
            refused([&](CollectionSearchOptions& o) { o.vector_weight = bad; });
            refused([&](CollectionSearchOptions& o) { o.rrf_k = bad; });
            refused([&](CollectionSearchOptions& o) { o.diversity = bad; });
            refused([&](CollectionSearchOptions& o) { o.target_recall = bad; });
        }
        CHECK(c->size() == n);
    }
    // Diversity without vectors to compare.
    CollectionOptions words;
    words.text = true;
    Collection c(words);
    CollectionSearchOptions o;
    o.diversity = 0.5;
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search(part_query(1), 3, o));
    // A tenant nobody has heard of: the query is checked all the same.
    CollectionOptions shared = collection_options();
    shared.tenant_field = "g";
    Collection t(shared);
    t.add(1, document(1));
    CollectionSearchOptions stranger;
    stranger.tenant = "nobody";
    CollectionQuery bad;
    bad.vector = small;
    CHECK_THROWS_AS(std::invalid_argument, (void)t.search(bad, 3, stranger));
    CHECK(t.search(part_query(0), 3, stranger).empty());
}

TEST(matrix, mx07_extreme_numbers_of_results) {
    const std::size_t quarter = kHuge / 4 + 2;  // four times this wraps around to a small number
    for (const std::size_t n : {std::size_t(0), std::size_t(150)}) {
        for (const std::size_t k : {quarter, kHuge}) {
            for (const CodecKind codec : {CodecKind::None, CodecKind::SQ8, CodecKind::PQ4}) {
                CHECK(hnsw(n, codec)->search(query(), k, 10).size() == n);
                CHECK(flat(n, codec)->search(query(), k).size() == n);
                CHECK(flat(n, codec)->search_batch(query(), k)[0].size() == n);
                SearchOptions diverse;
                diverse.diversity = 0.9;
                CHECK(flat(n, codec)->search(query(), k, diverse).size() == n);
                CHECK(hnsw(n, codec)->search(query(), k, 10, diverse).size() == n);
            }
            CHECK(multi(n)->search(query(), k).size() == n);
            CHECK(sparse(n)->search(SparseVector{{9}, {1.0f}}, k).size() == n);
            CHECK(hybrid_search(*hnsw(n), query(), *sparse(n), SparseVector{{9}, {1.0f}}, k).size() == n);
            const auto c = collection(n);
            for (int part = 0; part < 5; ++part) CHECK(c->search(part_query(part), k).size() == n);
            ScoreModifiers popular;
            popular.multipliers.push_back({});
            popular.multipliers[0].field = "pop";
            CollectionSearchOptions o;
            o.modifiers = popular;
            CHECK(c->search(part_query(0), k, o).size() == n);
        }
        SearchOptions every_list;
        every_list.probes = kHuge;
        CHECK(flat(n, CodecKind::None, true)->search(query(), 5, every_list).size() == std::min<std::size_t>(n, 5));
        CHECK(hnsw(n)->search(query(), 5, kHuge).size() == std::min<std::size_t>(n, 5));
        CHECK(hnsw(n)->search_range(query(), kInf).size() == n);
        CHECK(flat(n)->search_range(query(), kInf).size() == n);
    }
}

// ---------------------------------------------------------------- files

namespace {

template <class Make, class Save, class Load>
void meet(const std::string& name, Make make, Save save, Load load) {
    const auto x = make();
    const std::string file = temp_path("matrix_meet");
    std::size_t lost = 0, failed = 0;
    for (int round = 0; round < 12; ++round) {
        std::filesystem::remove(file);
        std::atomic<std::size_t> threw{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
            threads.emplace_back([&] {
                try {
                    save(*x, file);
                } catch (const std::exception&) {
                    ++threw;
                }
            });
        for (std::thread& t : threads) t.join();
        failed += threw;
        try {
            load(file);
        } catch (const std::exception&) {
            ++lost;
        }
    }
    if (lost + failed > 0) std::cerr << "    " << name << ": no whole file in " << lost << " of 12 rounds, " << failed << " of 48 saves failed\n";
    CHECK(lost == 0);
#ifndef _WIN32  // there, replacing a file another thread replaces at that moment may be refused
    CHECK(failed == 0);
    CHECK(temporaries_left(file) == 0);
#endif
    std::filesystem::remove(file);
}

}  // namespace

TEST(matrix, mx08_saves_to_one_path_at_once) {
    const auto save = [](auto& x, const std::string& f) { x.save(f); };
    const auto save_mapped = [](auto& x, const std::string& f) { x.save_mapped(f); };
    meet("hnsw", [] { return hnsw(150); }, save, [](const std::string& f) { CHECK(HnswIndex::load(f)->size() == 150); });
    meet("hnsw mapped", [] { return hnsw(150); }, save_mapped, [](const std::string& f) { CHECK(HnswIndex::open_mmap(f)->size() == 150); });
    meet("flat", [] { return flat(150); }, save, [](const std::string& f) { CHECK(FlatIndex::load(f)->size() == 150); });
    meet("sparse", [] { return sparse(150); }, save, [](const std::string& f) { CHECK(SparseIndex::load(f)->size() == 150); });
    meet("multivector", [] { return multi(150); }, save, [](const std::string& f) { CHECK(MultiVectorIndex::load(f)->size() == 150); });
    meet("collection", [] { return collection(100); }, save, [](const std::string& f) { CHECK(Collection::load(f)->size() == 100); });
}

#ifndef _WIN32
namespace {

/// Files cannot grow past `bytes` while it lives, as on a disk that is full: a write past it
/// fails (EFBIG) after the signal that is ignored here.
class SmallDisk {
public:
    explicit SmallDisk(std::size_t bytes) {
        old_signal_ = std::signal(SIGXFSZ, SIG_IGN);
        ok_ = getrlimit(RLIMIT_FSIZE, &old_) == 0;
        rlimit now = old_;
        now.rlim_cur = bytes;
        ok_ = ok_ && setrlimit(RLIMIT_FSIZE, &now) == 0;
    }
    ~SmallDisk() {
        (void)setrlimit(RLIMIT_FSIZE, &old_);
        std::signal(SIGXFSZ, old_signal_);
    }
    bool ok() const { return ok_; }

private:
    rlimit old_{};
    void (*old_signal_)(int) = SIG_DFL;
    bool ok_ = false;
};

template <class Make, class Save, class Load>
void meet_full_disk(const std::string& name, Make make, Save save, Load load) {
    const std::string file = temp_path("matrix_full");
    const auto small = make(20), large = make(350);
    save(*small, file);
    const std::string before = read_file(file);
    std::string message;
    {
        const SmallDisk disk(before.size() + 4096);
        REQUIRE(disk.ok());
        try {
            save(*large, file);
        } catch (const std::exception& e) {
            message = e.what();
        }
    }
    if (message.empty() || message.find("iostream") != std::string::npos) std::cerr << "    " << name << ": \"" << message << "\"\n";
    CHECK(!message.empty());                                    // it says that it failed,
    CHECK(message.find("iostream") == std::string::npos);       // in words that help,
    CHECK(read_file(file) == before);                           // and leaves the old file alone
    CHECK(load(file) == 20);
    CHECK(temporaries_left(file) == 0);
    save(*large, file);  // once there is room
    CHECK(load(file) == 350);
    std::filesystem::remove(file);
}

}  // namespace

TEST(matrix, mx09_a_full_disk_leaves_the_old_file) {
    const auto save = [](auto& x, const std::string& f) { x.save(f); };
    const auto save_mapped = [](auto& x, const std::string& f) { x.save_mapped(f); };
    meet_full_disk("hnsw", [](std::size_t n) { return hnsw(n); }, save, [](const std::string& f) { return HnswIndex::load(f)->size(); });
    meet_full_disk("hnsw mapped", [](std::size_t n) { return hnsw(n); }, save_mapped, [](const std::string& f) { return HnswIndex::open_mmap(f)->size(); });
    meet_full_disk("flat", [](std::size_t n) { return flat(n); }, save, [](const std::string& f) { return FlatIndex::load(f)->size(); });
    meet_full_disk("sparse", [](std::size_t n) { return sparse(n); }, save, [](const std::string& f) { return SparseIndex::load(f)->size(); });
    meet_full_disk("multivector", [](std::size_t n) { return multi(n); }, save, [](const std::string& f) { return MultiVectorIndex::load(f)->size(); });
    meet_full_disk("collection", [](std::size_t n) { return collection(n); }, save, [](const std::string& f) { return Collection::load(f)->size(); });
}

TEST(matrix, mx10_a_durable_index_survives_a_full_disk) {
    struct Dir {
        std::string path = temp_path("matrix_full_dir");
        ~Dir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };
    for (const Durability durability : {Durability::Synced, Durability::Grouped}) {
        const Dir dir;
        DurableOptions o;
        o.durability = durability;
        const auto open = [&] { return FlatIndex::open_durable(dir.path, kDim, Metric::L2, Schema::dynamic(), {}, {}, o); };
        std::set<std::uint64_t> stored;
        {
            const auto x = open();
            bool full = false;
            {
                const SmallDisk disk(8000);
                REQUIRE(disk.ok());
                for (std::uint64_t id = 0; id < kRows && !full; ++id) {
                    try {
                        x->add(id, row(id));
                        stored.insert(id);
                    } catch (const std::runtime_error&) {
                        full = true;
                        CHECK(!x->contains(id));  // what was not acknowledged is not there either
                    }
                }
            }
            CHECK(full);
            CHECK(!stored.empty());
            CHECK(x->size() == stored.size());
            // There is room again: with a checkpoint at the latest, work goes on.
            try {
                x->add(1000, row(0));
            } catch (const std::runtime_error&) {
                x->checkpoint();
                x->add(1000, row(0));
            }
            stored.insert(1000);
        }
        const auto y = open();
        CHECK(y->size() == stored.size());
        for (const std::uint64_t id : stored) CHECK(y->contains(id));
    }
}
#endif

// ---------------------------------------------------------------- settings

TEST(matrix, mx11_settings_come_back) {
    const auto same = [](const PlannerParams& a, const PlannerParams& b) {
        return a.max_exact_matches == b.max_exact_matches && a.max_exact_fraction == b.max_exact_fraction && a.sample_size == b.sample_size &&
               a.max_ef_multiplier == b.max_ef_multiplier && acorn_defaults(a) == acorn_defaults(b) && a.acorn_below == b.acorn_below &&
               a.acorn_ef_multiplier == b.acorn_ef_multiplier && a.fallback_factor == b.fallback_factor && a.correlation_below == b.correlation_below && a.seeds == b.seeds;
    };
    const std::string file = temp_path("matrix_settings"), dir = file + ".dir";
    PlannerParams all;
    all.max_exact_matches = 11;
    all.max_exact_fraction = 0.07;
    all.sample_size = 77;
    all.max_ef_multiplier = 5;
    // One of the later settings at a time, then all.
    std::vector<PlannerParams> each(6, all);
    each[0].acorn_below = each[5].acorn_below = 0.11;
    each[1].acorn_ef_multiplier = each[5].acorn_ef_multiplier = 2.5;
    each[2].fallback_factor = each[5].fallback_factor = 3;
    each[3].correlation_below = each[5].correlation_below = 0.4;
    each[4].seeds = each[5].seeds = 13;
    each.push_back(all);
    for (const PlannerParams& p : each) {
        const auto x = hnsw(40);
        x->set_planner_params(p);
        x->save(file);
        CHECK(same(HnswIndex::load(file)->planner_params(), p));
        x->save_mapped(file);
        CHECK(same(HnswIndex::open_mmap(file)->planner_params(), p));
        for (const bool snapshot : {false, true}) {  // from the log, and from a snapshot
            std::filesystem::remove_all(dir);
            {
                const auto d = HnswIndex::open_durable(dir, kDim, Metric::L2);
                d->set_planner_params(p);
                d->add(1, row(1));
                if (snapshot) d->checkpoint();
            }
            CHECK(same(HnswIndex::open_durable(dir, kDim, Metric::L2)->planner_params(), p));
        }
    }
    std::filesystem::remove_all(dir);
    // With these five as they come, files are as they were before they were stored.
    const auto x = hnsw(40);
    x->set_planner_params(each.back());
    x->save(file);
    const std::size_t usual = ParsedFile::parse(read_file(file)).payload("CONF").size();
    x->set_planner_params(each[5]);
    x->save(file);
    ParsedFile parts = ParsedFile::parse(read_file(file));
    const std::string conf = parts.payload("CONF");
    CHECK(conf.size() == usual + 40);
    // Nonsense in them is refused, and so is a part of them.
    const auto with = [&](std::size_t from_end, double value) {
        std::string changed = conf;
        unsigned char b[8];
        persist::to_little_endian(value, b);
        std::copy(b, b + 8, changed.end() - std::ptrdiff_t(from_end));
        parts.payload("CONF") = changed;
        write_file(file, parts.assemble());
    };
    for (const std::size_t field : {std::size_t(40), std::size_t(32), std::size_t(24), std::size_t(16)}) {
        with(field, -1.0);
        CHECK_THROWS_AS(FormatError, (void)HnswIndex::load(file));
    }
    with(40, 0.5);
    CHECK(HnswIndex::load(file)->planner_params().acorn_below == 0.5);
    parts.payload("CONF") = conf.substr(0, conf.size() - 8);
    write_file(file, parts.assemble());
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::load(file));
    std::remove(file.c_str());
}
