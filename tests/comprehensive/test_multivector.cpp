/**
 * @file test_multivector.cpp
 * @brief Tests of the group "multivector": documents of many vectors, compared by MaxSim
 *        (run: test_comprehensive --group multivector).
 */
#include "helpers.h"

#include "multivector.h"

namespace {

using Rows = std::vector<float>;

/// Documents of 1 to `most` vectors around topics, as the tokens of a text are.
std::vector<Rows> texts(std::size_t count, std::size_t most, std::size_t dim, std::size_t topics, unsigned seed, Metric metric = Metric::Cosine) {
    std::mt19937 rng(seed), centers_rng(77);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::vector<Rows> centers(topics, Rows(dim));
    for (auto& c : centers)
        for (float& x : c) x = n(centers_rng);
    std::vector<Rows> out(count);
    for (auto& d : out) {
        const std::size_t len = 1 + rng() % most;
        const std::size_t topic = rng() % topics;
        for (std::size_t i = 0; i < len; ++i) {
            const Rows& c = centers[rng() % 3 ? topic : rng() % topics];
            for (std::size_t j = 0; j < dim; ++j) {
                const float x = c[j] + 0.6f * n(rng);
                d.push_back(metric == Metric::Hamming ? (x > 0 ? 1.0f : 0.0f) : x);
            }
        }
    }
    return out;
}

/// Every document compared, one by one, by the definition.
Results by_definition(const std::map<std::uint64_t, Rows>& docs, const Rows& q, std::size_t k, std::size_t dim, Metric m,
                      const std::function<bool(std::uint64_t)>& wanted = nullptr) {
    Results all;
    for (const auto& [id, d] : docs)
        if (!wanted || wanted(id)) all.push_back({id, float(maxsim_distance(q, d, dim, m))});
    std::sort(all.begin(), all.end(), [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance || (a.distance == b.distance && a.id < b.id); });
    all.resize(std::min(all.size(), k));
    return all;
}

double overlap(const Results& a, const Results& truth) {
    if (truth.empty()) return 1.0;
    std::size_t hit = 0;
    for (const auto& t : truth) hit += std::any_of(a.begin(), a.end(), [&](const SearchResult& r) { return r.id == t.id; });
    return double(hit) / double(truth.size());
}

std::string bytes_of(const MultiVectorIndex& x) {
    std::ostringstream out;
    x.save(out);
    return out.str();
}

}  // namespace

TEST(multivector, mv01_the_definition) {
    // Two query vectors, three document vectors: cos 1 and 0.6 are the best matches.
    const Rows q{1, 0, 0, 1}, d{2, 0, -1, 0, 0.8f, 0.6f};
    CHECK(std::abs(maxsim(q, d, 2) - 1.6) < 1e-6);
    CHECK(std::abs(maxsim_distance(q, d, 2, Metric::Cosine) - 0.4) < 1e-6);
    CHECK(std::abs(maxsim_distance(q, d, 2, Metric::InnerProduct) + 2.6) < 1e-6);
    CHECK(std::abs(maxsim_distance(q, d, 2, Metric::L2) - (0.4 + 0.8)) < 1e-6);  // (0.2^2 + 0.6^2) and (0.8^2 + 0.4^2)
    CHECK(maxsim_distance(Rows{1, 0, 1}, Rows{1, 1, 1, 0, 0, 1}, 3, Metric::Hamming) == 1.0);
    CHECK_THROWS_AS(std::invalid_argument, maxsim_distance(q, d, 0, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, maxsim_distance(q, d, 3, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, maxsim_distance({}, d, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, maxsim_distance(q, {}, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, maxsim_distance(Rows{kNaN, 0}, d, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, maxsim_distance(Rows{0.5f, 0}, Rows{1, 0}, 2, Metric::Hamming));
}

TEST(multivector, mv02_exact_search_is_the_definition) {
    for (const Metric m : {Metric::Cosine, Metric::L2, Metric::InnerProduct, Metric::L1, Metric::Hamming}) {
        const auto docs = texts(300, 12, 20, 10, 9801, m), queries = texts(20, 6, 20, 10, 9802, m);
        MultiVectorIndex x(20, m);
        std::map<std::uint64_t, Rows> kept;
        for (std::size_t i = 0; i < docs.size(); ++i) x.add(1000 - i, docs[i]), kept[1000 - i] = docs[i];
        bool close = true;
        for (const Rows& q : queries)
            for (const std::size_t k : {std::size_t(1), std::size_t(10), std::size_t(299), std::size_t(300), kHuge}) {
                SearchOptions o;
                o.strategy = Strategy::ForceExact;
                const Results got = x.search(q, k, o), want = by_definition(kept, q, k, 20, m);
                close = close && got.size() == want.size();
                for (std::size_t i = 0; close && i < got.size(); ++i)
                    close = std::abs(got[i].distance - want[i].distance) <= 1e-4f * (1.0f + std::abs(want[i].distance)) &&
                            std::abs(got[i].distance - float(maxsim_distance(q, kept.at(got[i].id), 20, m))) <= 1e-4f * (1.0f + std::abs(want[i].distance));
            }
        CHECK(close);
    }
}

TEST(multivector, mv03_search_finds_what_an_exact_one_does) {
    const std::size_t dim = 48;
    const auto docs = texts(3000, 40, dim, 200, 9811), queries = texts(40, 16, dim, 200, 9812);
    MultiVectorIndex x(dim, Metric::Cosine);
    std::vector<std::uint64_t> ids;
    std::vector<std::size_t> counts;
    Rows all;
    for (std::size_t i = 0; i < docs.size(); ++i) {
        ids.push_back(i);
        counts.push_back(docs[i].size() / dim);
        all.insert(all.end(), docs[i].begin(), docs[i].end());
    }
    x.add_batch(ids, counts, all);
    CHECK(x.size() == 3000 && x.vectors() == all.size() / dim && x.get(17) && x.get(17)->size() == docs[17].size());
    double found = 0;
    std::size_t work = 0, full = 0;
    for (const Rows& q : queries) {
        SearchStats st, ex;
        SearchOptions o;
        o.stats = &ex;
        o.strategy = Strategy::ForceExact;
        const Results truth = x.search(q, 10, o);
        o.stats = &st;
        o.strategy = Strategy::Auto;
        const Results got = x.search(q, 10, o);
        CHECK(st.strategy == Strategy::ForceGraph && got.size() == 10);
        found += overlap(got, truth);
        for (const SearchResult& r : got)  // distances are always full comparisons
            for (const SearchResult& t : truth) CHECK(r.id != t.id || r.distance == t.distance);
        work += st.distance_computations;
        full += ex.distance_computations;
    }
    std::printf("    recall@10 %.3f with %.1f%% of the distances\n", found / 40, 100.0 * double(work) / double(full));
    CHECK(found / 40 >= 0.95 && work < full / 2);
}

TEST(multivector, mv04_changes_at_random) {
    // Against a plain map, through additions, replacements, removals, batches and reloads.
    std::mt19937 rng(9821);
    const auto pool = texts(400, 9, 12, 12, 9822);
    auto x = std::make_unique<MultiVectorIndex>(12, Metric::L2);
    std::map<std::uint64_t, Rows> kept;
    std::size_t next = 0;
    for (int step = 0; step < 900; ++step) {
        const std::uint64_t id = rng() % 60;
        const Rows& d = pool[next++ % pool.size()];
        switch (rng() % 7) {
            case 0:
            case 1: CHECK(x->remove(id) == (kept.erase(id) == 1)); break;
            case 2:
                if (kept.count(id)) CHECK_THROWS_AS(std::invalid_argument, x->add(id, d));
                else x->add(id, d), kept[id] = d;
                break;
            case 3: {
                std::vector<std::uint64_t> ids;
                std::vector<std::size_t> counts;
                Rows all;
                bool clash = false;
                for (std::uint64_t j = 0; j < 4; ++j) {
                    const Rows& r = pool[(next + j) % pool.size()];
                    ids.push_back((id + j * 13) % 60);
                    counts.push_back(r.size() / 12);
                    all.insert(all.end(), r.begin(), r.end());
                    clash = clash || kept.count(ids.back());
                }
                if (clash) CHECK_THROWS_AS(std::invalid_argument, x->add_batch(ids, counts, all));
                else {
                    x->add_batch(ids, counts, all, 2);
                    for (std::uint64_t j = 0; j < 4; ++j) kept[ids[j]] = pool[(next + j) % pool.size()];
                }
                break;
            }
            default: CHECK(x->upsert(id, d) == !kept.count(id)); kept[id] = d;
        }
        if (step % 90 != 89) continue;
        std::size_t vectors = 0;
        std::vector<std::uint64_t> ids;
        for (const auto& [i, r] : kept) {
            vectors += r.size() / 12;
            ids.push_back(i);
            CHECK(x->contains(i) && x->get(i) == r);
        }
        CHECK(x->size() == kept.size() && x->vectors() == vectors && x->ids() == ids);
        const Results want = by_definition(kept, pool[step % 400], 8, 12, Metric::L2);
        const Results got = x->search(pool[step % 400], 8);
        CHECK(got.size() == want.size() && overlap(got, want) == 1.0);
        const std::string bytes = bytes_of(*x);
        std::istringstream in(bytes);
        auto copy = MultiVectorIndex::load(in);
        CHECK(bytes_of(*copy) == bytes && same_results(copy->search(pool[1], 8), x->search(pool[1], 8)));
        if (step % 180 == 179) x = std::move(copy);  // and goes on the same after a reload
    }
}

TEST(multivector, mv05_predicate_among_and_stopping) {
    const std::size_t dim = 16;
    const auto docs = texts(1500, 20, dim, 60, 9831), queries = texts(10, 8, dim, 60, 9832);
    MultiVectorIndex x(dim, Metric::Cosine);
    std::map<std::uint64_t, Rows> kept;
    for (std::size_t i = 0; i < docs.size(); ++i) x.add(i, docs[i]), kept[i] = docs[i];
    for (const std::uint64_t part : {2, 10, 300}) {
        double found = 0;
        for (const Rows& q : queries) {
            SearchOptions o;
            std::map<std::uint64_t, int> asked;
            o.predicate = [&](std::uint64_t id) { return ++asked[id], id % part == 1; };
            const Results got = x.search(q, 10, o);
            CHECK(std::all_of(got.begin(), got.end(), [&](const SearchResult& r) { return r.id % part == 1; }));
            CHECK(got.size() == std::min<std::size_t>(10, 1500 / part));
            found += overlap(got, by_definition(kept, q, 10, dim, Metric::Cosine, [&](std::uint64_t id) { return id % part == 1; }));
        }
        if (found / 10 < 0.95) std::printf("    1 in %d: recall %.3f\n", int(part), found / 10);
        CHECK(found / 10 >= 0.95);
    }
    SearchOptions none;
    none.predicate = [](std::uint64_t) { return false; };
    CHECK(x.search(queries[0], 5, none).empty());
    SearchOptions among;
    among.among = std::vector<std::uint64_t>{7, 7, 9, 99999, 11};
    CHECK(x.search(queries[0], 10, among).size() == 3);
    among.predicate = [](std::uint64_t id) { return id != 9; };
    CHECK(x.search(queries[0], 10, among).size() == 2);
    among.among->clear();
    CHECK(x.search(queries[0], 10, among).empty());
    // A deadline long past, or a flag already set: flagged, whatever way the search goes.
    for (const Strategy s : {Strategy::Auto, Strategy::ForceGraph, Strategy::ForceExact}) {
        SearchStats st;
        SearchOptions o;
        o.strategy = s;
        o.stats = &st;
        o.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
        CHECK(x.search(queries[0], 5, o).size() <= 5 && st.stopped_early);
        const std::atomic<bool> stop{true};
        o.deadline.reset();
        o.cancel = &stop;
        CHECK(x.search(queries[0], 5, o).size() <= 5 && st.stopped_early);
    }
    // What does not apply is refused, not ignored.
    SearchOptions bad;
    bad.filter = Filter::eq("a", 1);
    CHECK_THROWS_AS(std::invalid_argument, x.search(queries[0], 5, bad));
    bad = {};
    bad.target_recall = 0.9;
    CHECK_THROWS_AS(std::invalid_argument, x.search(queries[0], 5, bad));
    // From inside a search: reading is fine, changing is refused, and an exception passes through.
    SearchOptions nested;
    nested.predicate = [&](std::uint64_t id) {
        if (id == 3) {
            CHECK(x.search(queries[1], 2).size() == 2);
            CHECK_THROWS_AS(std::logic_error, x.remove(3));
        }
        return true;
    };
    nested.strategy = Strategy::ForceExact;
    CHECK(same_results(x.search(queries[0], 5, nested), x.search(queries[0], 5, [] { SearchOptions o; o.strategy = Strategy::ForceExact; return o; }())));
    nested.predicate = [](std::uint64_t) -> bool { throw std::runtime_error("no"); };
    CHECK_THROWS_AS(std::runtime_error, x.search(queries[0], 5, nested));
    nested.strategy = Strategy::ForceGraph;
    CHECK_THROWS_AS(std::runtime_error, x.search(queries[0], 5, nested));
    CHECK(x.search(queries[0], 5).size() == 5);
}

TEST(multivector, mv06_edges) {
    CHECK_THROWS_AS(std::invalid_argument, MultiVectorIndex(0, Metric::Cosine));
    MultiVectorIndex x(4, Metric::Cosine);
    const Rows one{1, 0, 0, 0};
    CHECK(x.search(one, 5).empty() && x.size() == 0 && x.vectors() == 0 && !x.get(1) && !x.remove(1) && x.ids().empty());
    CHECK_THROWS_AS(std::invalid_argument, x.search({}, 5));
    CHECK_THROWS_AS(std::invalid_argument, x.search(Rows{1, 0, 0}, 5));
    CHECK_THROWS_AS(std::invalid_argument, x.search(Rows{kNaN, 0, 0, 0}, 5));  // checked even though it is empty
    CHECK_THROWS_AS(std::invalid_argument, x.add(1, {}));
    CHECK_THROWS_AS(std::invalid_argument, x.add(1, Rows{1, 0, 0, 0, 1}));
    CHECK_THROWS_AS(std::invalid_argument, x.add(1, Rows{1, 0, 0, 0, 0, kInf, 0, 0}));
    CHECK_THROWS_AS(std::invalid_argument, x.add(1, Rows((MultiVectorIndex::kMaxVectors + 1) * 4, 1.0f)));
    const std::uint64_t two[] = {1, 2};
    const std::size_t counts[] = {1, 1}, wrong[] = {1, 2}, zero[] = {2, 0};
    CHECK_THROWS_AS(std::invalid_argument, x.add_batch(two, std::span(counts, 1), Rows(8, 1.0f)));
    CHECK_THROWS_AS(std::invalid_argument, x.add_batch(two, wrong, Rows(8, 1.0f)));
    CHECK_THROWS_AS(std::invalid_argument, x.add_batch(two, zero, Rows(8, 1.0f)));
    CHECK_THROWS_AS(std::invalid_argument, x.add_batch(two, counts, Rows(9, 1.0f)));
    const std::uint64_t same[] = {3, 3};
    CHECK_THROWS_AS(std::invalid_argument, x.add_batch(same, counts, Rows(8, 1.0f)));
    x.add_batch({}, {}, {});
    CHECK(x.size() == 0 && x.vectors() == 0);
    // The largest and smallest IDs, one document made of the same vector many times over.
    Rows repeated;
    for (int i = 0; i < 2000; ++i) repeated.insert(repeated.end(), one.begin(), one.end());
    x.add(kMaxId, repeated);
    x.add(0, one);
    x.add(5, Rows{0, 1, 0, 0});
    // Everything looked up belongs to one document: the search looks further.
    for (const Strategy s : {Strategy::Auto, Strategy::ForceGraph, Strategy::ForceExact}) {
        SearchOptions o;
        o.strategy = s;
        const Results r = x.search(one, 3, o);
        CHECK(r.size() == 3 && r[0].id == 0 && r[1].id == kMaxId && r[2].id == 5 && r[0].distance == 0.0f && r[1].distance == 0.0f);
    }
    CHECK(x.search(one, 0).empty());
    CHECK(!x.upsert(kMaxId, one) && x.vectors() == 3 && x.remove(kMaxId) && x.remove(0) && x.remove(5) && x.size() == 0);
    CHECK(x.search(one, 3).empty());
    x.add(9, one);
    CHECK(x.search(one, 3).size() == 1);
    // Sums beyond a float's range stay finite, and in order.
    MultiVectorIndex big(1, Metric::InnerProduct);
    big.add(1, Rows{1e19f});
    big.add(2, Rows{-1e19f});
    const Results r = big.search(Rows(100, 1e19f), 2);
    CHECK(r.size() == 2 && r[0].id == 1 && std::isfinite(r[0].distance) && std::isfinite(r[1].distance));
}

TEST(multivector, mv07_with_every_kind_of_codes) {
    const std::size_t dim = 32;
    const auto docs = texts(120, 12, dim, 20, 9841), queries = texts(15, 6, dim, 20, 9842);
    for (int c = 1; c <= int(kLastCodec); ++c) {
        const CodecKind kind = static_cast<CodecKind>(c);
        for (const bool keep : {true, false}) {
            HnswParams p;
            p.quantization.codec = kind;
            p.quantization.keep_full_vectors = keep;
            p.quantization.rerank = keep;
            p.quantization.train_after = 400;
            p.ef_construction = 60;
            std::unique_ptr<MultiVectorIndex> x;
            try {
                x = std::make_unique<MultiVectorIndex>(dim, Metric::Cosine, p);
            } catch (const std::invalid_argument&) {
                CHECK(!keep || kind == CodecKind::Binary);  // some codecs need the vectors
                continue;
            }
            std::map<std::uint64_t, Rows> kept;
            for (std::size_t i = 0; i < docs.size(); ++i) x->add(i, docs[i]), kept[i] = docs[i];
            double found = 0;
            for (const Rows& q : queries) found += overlap(x->search(q, 10), by_definition(kept, q, 10, dim, Metric::Cosine));
            CHECK(x->remove(5) && x->upsert(5, docs[5]) && x->rebuild().kept == x->vectors());
            const std::string bytes = bytes_of(*x);
            std::istringstream in(bytes);
            CHECK(bytes_of(*MultiVectorIndex::load(in)) == bytes);
            if (keep) CHECK(found / 15 >= 0.90);
            if (found / 15 < 0.95) std::printf("    codec %d%s: recall@10 %.2f\n", c, keep ? "" : ", codes only", found / 15);
        }
    }
}

TEST(multivector, mv08_damaged_files) {
    MultiVectorIndex x(3, Metric::L2);
    const auto docs = texts(12, 4, 3, 4, 9851);
    for (std::size_t i = 0; i < docs.size(); ++i) x.add(i, docs[i]);
    x.remove(4);
    x.remove(7);
    const std::string good = bytes_of(x);
    const auto load = [](const std::string& s) {
        std::istringstream in(s);
        return MultiVectorIndex::load(in);
    };
    CHECK(load(good)->size() == 10);
    for (std::size_t n = 0; n < good.size(); n += 7) CHECK_THROWS_AS(FormatError, load(good.substr(0, n)));
    for (std::size_t i = 0; i < good.size(); i += 3) {
        std::string bad = good;
        bad[i] = char(bad[i] ^ 0x41);
        CHECK_THROWS_AS(FormatError, load(bad));
    }
    CHECK_THROWS_AS(FormatError, load(good + "x"));
    // Well-formed files of contradictory contents.
    const auto made = [&](const std::vector<std::pair<std::uint64_t, std::uint32_t>>& rows, const std::vector<std::uint64_t>& free, const HnswIndex& tokens) {
        std::ostringstream out, inner;
        persist::write_header(out, persist::IndexKind::MultiVector);
        persist::write_section(out, persist::tag("MROW"), [&](persist::Writer& w) {
            w.put<std::uint64_t>(rows.size());
            for (const auto& [id, n] : rows) w.put<std::uint64_t>(id), w.put<std::uint32_t>(n);
            w.put<std::uint64_t>(free.size());
            for (const auto f : free) w.put<std::uint64_t>(f);
        });
        tokens.save(inner);
        persist::write_section(out, persist::tag("MTOK"), [&](persist::Writer& w) { w.put_blob(inner.str()); });
        return out.str();
    };
    HnswIndex tokens(2, Metric::L2);
    tokens.add(0, Rows{1, 2});
    tokens.add(1, Rows{3, 4});
    CHECK(load(made({{50, 2}}, {}, tokens))->get(50) == Rows({1, 2, 3, 4}));
    CHECK(load(made({{50, 2}, {0, 0}}, {1}, tokens))->size() == 1);
    CHECK_THROWS_AS(FormatError, load(made({{50, 3}}, {}, tokens)));                        // more vectors than there are
    CHECK_THROWS_AS(FormatError, load(made({{50, 1}, {51, 1}}, {}, tokens)));               // one of them another document's
    CHECK_THROWS_AS(FormatError, load(made({{50, 1}, {50, 1}}, {}, tokens)));               // an ID twice
    CHECK_THROWS_AS(FormatError, load(made({{50, 2}, {0, 0}}, {}, tokens)));                // a free row not listed
    CHECK_THROWS_AS(FormatError, load(made({{50, 2}, {0, 0}}, {0}, tokens)));               // a row in use, or unknown
    CHECK_THROWS_AS(FormatError, load(made({{50, 2}, {0, 0}}, {9}, tokens)));
    CHECK_THROWS_AS(FormatError, load(made({{50, 2}, {0, 0}, {0, 0}}, {1, 1}, tokens)));
    CHECK_THROWS_AS(FormatError, load(made({{50, 0x20000}}, {}, tokens)));
    // Other kinds of file, both ways; and paths.
    std::ostringstream hnsw;
    tokens.save(hnsw);
    CHECK_THROWS_AS(FormatError, load(hnsw.str()));
    std::istringstream mv(good);
    CHECK_THROWS_AS(FormatError, HnswIndex::load(mv));
    const std::string path = (std::filesystem::temp_directory_path() / ("hnsw_mv08_" + std::to_string(std::random_device{}()))).string();
    x.save(path);
    CHECK(bytes_of(*MultiVectorIndex::load(path)) == good);
    std::filesystem::remove(path);
    CHECK_THROWS_AS(std::runtime_error, MultiVectorIndex::load(path));
    CHECK_THROWS_AS(std::runtime_error, x.save((std::filesystem::path(path) / "none" / "x").string()));
}

TEST(multivector, mv09_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    MultiVectorIndex x(8, Metric::Cosine);
    const auto docs = texts(40, 6, 8, 5, 9861);
    for (std::size_t i = 0; i < 30; ++i) x.add(i, docs[i]);
    x.remove(3);
    const auto same_as = [&](std::size_t n, std::size_t vectors) { return x.size() == n && x.vectors() == vectors && x.index().size() == vectors; };
    // For changes that remove vectors: the graph's repair around them is best effort, and
    // stops quietly when memory runs out.
    const auto undone_or_done = [](auto&& change, auto&& unchanged) {
        for (long n = 0; n < 5000; ++n) {
            alloc_hook::fail_after(n);
            bool threw = false;
            try {
                change();
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            alloc_hook::disarm();
            if (!threw) return;
            CHECK(unchanged());
        }
        CHECK(false);
    };
    const std::size_t v0 = x.vectors();
    CHECK(sweep_allocation_failures([&] { x.add(100, docs[30]); }, [&] { CHECK(same_as(29, v0) && !x.contains(100)); }) > 0);
    CHECK(x.get(100).has_value());
    const std::size_t v1 = x.vectors();
    const auto old = x.get(100);
    undone_or_done([&] { (void)x.upsert(100, docs[31]); }, [&] { return same_as(30, v1) && x.get(100) == old; });
    CHECK(x.get(100) == docs[31]);
    const std::size_t v2 = x.vectors();
    const std::uint64_t ids[] = {200, 201};
    const std::size_t counts[] = {docs[32].size() / 8, docs[33].size() / 8};
    Rows both = docs[32];
    both.insert(both.end(), docs[33].begin(), docs[33].end());
    CHECK(sweep_allocation_failures([&] { x.add_batch(ids, counts, both, 1); }, [&] { CHECK(same_as(30, v2) && !x.contains(200) && !x.contains(201)); }) > 0);
    const std::size_t v3 = x.vectors();
    undone_or_done([&] { (void)x.remove(200); }, [&] { return same_as(32, v3) && x.contains(200); });
    CHECK(same_as(31, v3 - counts[0]) && !x.contains(200));
    SearchOptions o;
    for (const Strategy s : {Strategy::ForceExact, Strategy::ForceGraph}) {
        o.strategy = s;
        CHECK(sweep_allocation_failures([&] { (void)x.search(docs[0], 5, o); }, [] {}) > 0);
    }
    CHECK(x.search(docs[0], 5).size() == 5);
}

TEST(multivector, mv10_searches_while_it_changes) {
    MultiVectorIndex x(12, Metric::Cosine);
    const auto docs = texts(400, 8, 12, 20, 9871);
    for (std::size_t i = 0; i < 200; ++i) x.add(i, docs[i]);
    std::atomic<bool> done{false}, good{true};
    std::vector<std::thread> readers;
    for (unsigned t = 0; t < 2; ++t)
        readers.emplace_back([&, t] {
            std::mt19937 rng(t);
            while (!done) {
                const Results r = x.search(docs[rng() % 400], 5);
                if (r.size() != 5 || !std::is_sorted(r.begin(), r.end(), [](auto& a, auto& b) { return a.distance < b.distance; })) good = false;
                (void)x.get(rng() % 200);
            }
        });
    for (std::size_t i = 0; i < 400; ++i) {
        (void)x.upsert(i % 200, docs[(i * 7) % 400]);
        if (i % 50 == 20) (void)x.upkeep();
        if (i == 230) (void)x.rebuild();
    }
    done = true;
    for (auto& t : readers) t.join();
    CHECK(good && x.size() == 200);
}

TEST(multivector, mv11_distances_of_an_hnsw_index) {
    // HnswIndex::distances(), which the comparison in full is made of.
    for (const Metric m : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
        HnswIndex x(9, m);
        const auto v = random_vectors(50, 9, 9881);
        for (std::size_t i = 0; i < 50; ++i) x.add(i, v[i]);
        const std::uint64_t ids[] = {49, 0, 7, 7};
        Rows q = v[1], out(8);
        q.insert(q.end(), v[2].begin(), v[2].end());
        x.distances(q, ids, out);
        SearchOptions all;
        all.strategy = Strategy::ForceExact;
        for (std::size_t i = 0; i < 2; ++i)
            for (const SearchResult& r : x.search(v[1 + i], 50, 50, all))
                for (std::size_t j = 0; j < 4; ++j) CHECK(ids[j] != r.id || out[i * 4 + j] == r.distance);
        CHECK(out[2] == out[3]);
        CHECK_THROWS_AS(std::invalid_argument, x.distances(q, ids, std::span(out).first(7)));
        CHECK_THROWS_AS(std::invalid_argument, x.distances(std::span(q).first(10), ids, out));
        const std::uint64_t unknown[] = {1, 2, 3, 50};
        CHECK_THROWS_AS(std::invalid_argument, x.distances(q, unknown, out));
        x.distances({}, ids, {});
        x.distances(q, {}, {});
    }
}

TEST(multivector, mv12_blobs_of_any_length) {
    // A string past 32 bits of length takes a longer form; tried here with a lowered limit.
    for (const std::size_t n : {std::size_t(0), std::size_t(9), std::size_t(10), std::size_t(11)}) {
        const std::string s(n, 'x');
        std::ostringstream out;
        persist::write_header(out, persist::IndexKind::Collection);
        persist::write_section(out, persist::tag("TEST"), [&](persist::Writer& w) { w.put_blob(s, 10), w.put_blob(s); });
        std::istringstream in(out.str());
        persist::Reader r(in);
        r.read_header(persist::IndexKind::Collection);
        r.begin_section(persist::tag("TEST"), "test");
        CHECK(r.get_blob() == s && r.get_blob() == s);
        r.end_section();
        CHECK(out.str().size() == 24 + 12 + 4 + 2 * (4 + n) + (n >= 10 ? 8 : 0));
    }
    std::ostringstream out;
    persist::write_header(out, persist::IndexKind::Collection);
    persist::write_section(out, persist::tag("TEST"), [&](persist::Writer& w) { w.put<std::uint32_t>(persist::kLongBlob), w.put<std::uint64_t>(std::uint64_t(1) << 60); });
    std::istringstream in(out.str());
    persist::Reader r(in);
    r.read_header(persist::IndexKind::Collection);
    r.begin_section(persist::tag("TEST"), "test");
    CHECK_THROWS_AS(FormatError, r.get_blob());  // longer than the file: refused before allocating
}
