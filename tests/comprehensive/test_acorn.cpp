/**
 * @file test_acorn.cpp
 * @brief Tests of the group "acorn" (run: test_comprehensive --group acorn).
 */
#include "helpers.h"

// ===========================================================================
// ACORN filtered graph search (AC1-AC5)
// ===========================================================================

namespace {

/// 20,000 vectors around 50 centers; "spread" is uncorrelated with position,
/// "cluster" follows the clusters (ACORN's hard case).
struct AcornData {
    std::vector<std::vector<float>> data, queries;
    HnswIndex index{32, Metric::L2};
    AcornData(std::size_t n = 20000, std::uint64_t seed = 7) {
        std::mt19937 rng(static_cast<unsigned>(seed));
        std::normal_distribution<float> nd(0, 1);
        std::vector<std::vector<float>> centers(50, std::vector<float>(32));
        for (auto& c : centers)
            for (float& x : c) x = nd(rng) * 4;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t c = rng() % 50;
            std::vector<float> v(32);
            for (std::size_t d = 0; d < 32; ++d) v[d] = centers[c][d] + nd(rng);
            data.push_back(v);
            index.add(i, v, Metadata().set("spread", std::int64_t(i % 100)).set("cluster", std::int64_t(c * 2)));
        }
        for (int q = 0; q < 60; ++q) {
            std::vector<float> v(32);
            const auto& c = centers[rng() % 50];
            for (std::size_t d = 0; d < 32; ++d) v[d] = c[d] + nd(rng);
            queries.push_back(v);
        }
    }
};

/// Recall@10 against exact search, and mean distance computations, for one strategy.
std::pair<double, double> acorn_measure(const AcornData& a, const Filter& f, Strategy s) {
    double hits = 0, dist = 0;
    for (const auto& q : a.queries) {
        SearchOptions ex;
        ex.filter = f;
        ex.strategy = Strategy::ForceExact;
        const auto truth = a.index.search(q, 10, 64, ex);
        SearchStats st;
        SearchOptions o;
        o.filter = f;
        o.strategy = s;
        o.stats = &st;
        const auto got = a.index.search(q, 10, 64, o);
        for (const auto& t : truth)
            hits += std::any_of(got.begin(), got.end(), [&](const SearchResult& g) { return g.id == t.id; });
        dist += double(st.distance_computations);
    }
    return {hits / (10.0 * double(a.queries.size())), dist / double(a.queries.size())};
}

}  // namespace

TEST(acorn, ac01_the_planner_chooses_it_between_exact_and_graph) {
    AcornData a(5000);
    auto plan = [&](const Filter& f, std::optional<PlannerParams> p = std::nullopt, Strategy s = Strategy::Auto) {
        SearchStats st;
        SearchOptions o;
        o.filter = f;
        o.planner = p;
        o.strategy = s;
        o.stats = &st;
        (void)a.index.search(a.queries[0], 10, 64, o);
        return st;
    };
    // 10% of 5,000 is 500 matches: under the default exact limit (2,000), an exact scan.
    CHECK(plan(Filter::lt("spread", std::int64_t(10))).strategy == Strategy::ForceExact);
    PlannerParams few;  // the exact scan only by fraction (1%), so that ACORN's range shows at this size
    few.max_exact_matches = 0;
    few.fallback_factor = 0;  // the decision itself (the exact fallback has its own test, pl20)
    PlannerParams fraction = few;  // 1% matching, well inside an exact fraction of 5% (a sample may estimate 1% a little above 1%)
    fraction.max_exact_fraction = 0.05;
    CHECK(plan(Filter::lt("spread", std::int64_t(1)), fraction).strategy == Strategy::ForceExact);
    const SearchStats mid = plan(Filter::lt("spread", std::int64_t(10)), few);                  // 10%: ACORN, its beam widened 4x
    CHECK(mid.strategy == Strategy::ForceAcorn && mid.reason == PlanReason::Acorn && mid.ef == 256);
    CHECK(plan(Filter::lt("spread", std::int64_t(50)), few).strategy == Strategy::ForceGraph);  // 50%: the graph
    PlannerParams off = few;
    off.acorn_below = 0;  // off: the graph search, as before
    CHECK(plan(Filter::lt("spread", std::int64_t(10)), off).strategy == Strategy::ForceGraph);
    PlannerParams wide = few;
    wide.acorn_ef_multiplier = 1;
    CHECK(plan(Filter::lt("spread", std::int64_t(10)), wide).ef == 64);
    CHECK(plan(Filter::lt("spread", std::int64_t(60)), std::nullopt, Strategy::ForceAcorn).strategy == Strategy::ForceAcorn);
    SearchStats st;
    SearchOptions none;
    none.strategy = Strategy::ForceAcorn;  // no filter: nothing to filter, the plain graph
    none.stats = &st;
    CHECK(a.index.search(a.queries[0], 10, 64, none).size() == 10 && st.strategy == Strategy::ForceGraph);
    for (auto bad : std::vector<std::function<void(PlannerParams&)>>{[](PlannerParams& p) { p.acorn_below = 1.5; },
                                                                     [](PlannerParams& p) { p.acorn_below = -0.1; },
                                                                     [](PlannerParams& p) { p.acorn_ef_multiplier = 0.5; },
                                                                     [](PlannerParams& p) { p.acorn_ef_multiplier = kInf; }}) {
        PlannerParams p;
        bad(p);
        CHECK_THROWS_AS(std::invalid_argument, a.index.set_planner_params(p));
    }
}

TEST(acorn, ac02_recall_and_work_against_the_graph_search) {
    AcornData a;
    for (const char* field : {"spread", "cluster"}) {
        for (std::int64_t pct : {5, 10, 20}) {
            const Filter f = Filter::lt(field, pct);
            const auto [graph_recall, graph_dist] = acorn_measure(a, f, Strategy::ForceGraph);
            const auto [acorn_recall, acorn_dist] = acorn_measure(a, f, Strategy::ForceAcorn);  // with the planner's 4x beam
            std::printf("    %-7s %2lld%%: graph recall %.3f, %6.0f distances; acorn recall %.3f, %6.0f distances\n", field, (long long)pct,
                        graph_recall, graph_dist, acorn_recall, acorn_dist);
            const bool spread = std::string(field) == "spread";
            CHECK(acorn_recall >= (spread ? 0.99 : 0.97) && acorn_dist < graph_dist * (spread && pct <= 10 ? 0.5 : 1.2));
        }
    }
}

TEST(acorn, ac03_every_result_is_valid_and_few_matches_fall_back) {
    AcornData a(4000);
    std::set<std::uint64_t> removed;
    for (std::uint64_t i = 0; i < 4000; i += 9) {
        (void)a.index.remove(i);
        removed.insert(i);
    }
    SearchOptions o;
    o.filter = Filter::lt("spread", std::int64_t(15));
    o.predicate = [](std::uint64_t id) { return id % 3 != 0; };
    o.strategy = Strategy::ForceAcorn;
    bool ok = true;
    for (const auto& q : a.queries) {
        const auto r = a.index.search(q, 20, 64, o);
        ok = ok && r.size() == 20;
        for (std::size_t i = 0; i < r.size(); ++i) {
            ok = ok && r[i].id % 100 < 15 && r[i].id % 3 != 0 && !removed.count(r[i].id) && (i == 0 || r[i - 1].distance <= r[i].distance);
            for (std::size_t j = 0; j < i; ++j) ok = ok && r[j].id != r[i].id;
        }
    }
    CHECK(ok);
    // Three matches in all, scattered: ACORN finds fewer than k and falls back; all three come back.
    HnswIndex h(8, Metric::L2);
    auto data = random_vectors(3000, 8, 4300);
    for (std::uint64_t i = 0; i < 3000; ++i) h.add(i, data[i], Metadata().set("rare", i == 5 || i == 1500 || i == 2999));
    SearchStats st;
    SearchOptions few;
    few.filter = Filter::eq("rare", true);
    few.strategy = Strategy::ForceAcorn;
    few.stats = &st;
    const auto r = h.search(data[0], 10, 16, few);
    std::set<std::uint64_t> got;
    for (const auto& x : r) got.insert(x.id);
    CHECK(got == std::set<std::uint64_t>({5, 1500, 2999}) && st.strategy == Strategy::ForceGraph);
}

TEST(acorn, ac04_with_compression_deadlines_batches_and_search_by_id) {
    auto data = clustered(4000, 16, 8, 4301);
    for (bool keep : {true, false}) {
        HnswParams p;
        p.quantization.codec = CodecKind::SQ8;
        p.quantization.train_after = 500;
        p.quantization.keep_full_vectors = keep;
        p.quantization.rerank = keep;
        HnswIndex h(16, Metric::L2, p);
        for (std::uint64_t i = 0; i < 4000; ++i) h.add(i, data[i], Metadata().set("b", std::int64_t(i % 20)));
        SearchOptions o;
        o.filter = Filter::eq("b", std::int64_t(3));  // 5%: 200 matches, so the exact limit is lowered
        PlannerParams few;
        few.max_exact_matches = 0;
        o.planner = few;
        SearchStats st;
        o.stats = &st;
        const auto r = h.search(data[3], 10, 64, o);
        CHECK(r.size() == 10 && st.strategy == Strategy::ForceAcorn && std::all_of(r.begin(), r.end(), [](const SearchResult& x) { return x.id % 20 == 3; }));
    }
    HnswIndex h(16, Metric::L2);
    for (std::uint64_t i = 0; i < 4000; ++i) h.add(i, data[i], Metadata().set("b", std::int64_t(i % 20)));
    SearchOptions o;
    o.filter = Filter::eq("b", std::int64_t(3));
    SearchStats st;
    o.stats = &st;
    o.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    (void)h.search(data[0], 10, 64, o);
    CHECK(st.stopped_early);
    o.deadline.reset();
    o.stats = nullptr;
    const auto queries = flatten(Vectors(data.begin(), data.begin() + 30));
    const auto batch = h.search_batch(queries, 10, 64, 4, o);
    bool same = batch.size() == 30;
    for (std::size_t i = 0; i < 30 && same; ++i) same = same_results(batch[i], h.search(data[i], 10, 64, o));
    CHECK(same);
    const auto by_id = h.search_by_id(3, 10, 64, o);
    CHECK(by_id && by_id->size() == 10 && std::none_of(by_id->begin(), by_id->end(), [](const SearchResult& x) { return x.id == 3; }));
}

TEST(acorn, ac05_collections_use_it_through_their_filters) {
    // A collection's filter reaches its HNSW side as a predicate: planned the same way.
    auto data = clustered(5000, 16, 10, 4302);
    CollectionOptions opt = co_options(16);
    opt.text = false;
    Collection c(opt);
    for (std::uint64_t i = 0; i < 5000; ++i) {
        Document d;
        d.vector = data[i];
        d.metadata = Metadata().set("b", std::int64_t(i % 20));
        c.add(i, d);
    }
    FlatIndex exact(16, Metric::L2);
    for (std::uint64_t i = 0; i < 5000; ++i) exact.add(i, data[i], Metadata().set("b", std::int64_t(i % 20)));
    double hits = 0;
    for (std::size_t q = 0; q < 30; ++q) {
        CollectionQuery cq;
        cq.vector = data[q * 7];
        CollectionSearchOptions so;
        so.filter = Filter::eq("b", std::int64_t(4));
        const auto got = c.search(cq, 10, so);
        SearchOptions eo;
        eo.filter = Filter::eq("b", std::int64_t(4));
        for (const auto& t : exact.search(data[q * 7], 10, eo))
            hits += std::any_of(got.begin(), got.end(), [&](const CollectionHit& h) { return h.id == t.id; });
    }
    CHECK(hits / 300.0 >= 0.97);
}

TEST(acorn, ac06_indexed_bitset_and_batch_acorn_and_exact) {
    // Exercises pre-evaluated filter bitsets across indexed Bool (true & false),
    // Key, and Tag fields as well as batch ACORN (reused VisitedList) and batch exact scan.
    auto data = clustered(1200, 16, 8, 4306);
    HnswIndex h(16, Metric::L2);
    for (std::uint64_t i = 0; i < 1200; ++i) {
        Metadata m;
        m.set("flag", i % 10 == 0);
        m.set("grp", std::string("g") + std::to_string(i % 10));
        m.set("tags", std::vector<std::string>{std::string("t") + std::to_string(i % 10)});
        h.add(i, data[i], m);
    }
    h.remove(0);  // ensure deleted-slot checks run inside bitset scatter
    h.create_payload_index("flag");
    h.create_payload_index("grp");
    h.create_payload_index("tags");

    const auto queries = flatten(Vectors(data.begin(), data.begin() + 12));
    const std::vector<Filter> filters = {
        Filter::eq("flag", true),
        Filter::eq("flag", false),
        Filter::ne("flag", true),
        Filter::eq("grp", std::string("g1")),
        Filter::ne("grp", std::string("g1")),
        Filter::has_tag("tags", std::string("t2")),
    };
    for (const Filter& flt : filters) {
        SearchOptions ao;
        ao.filter = flt;
        ao.strategy = Strategy::ForceAcorn;
        const auto abatch = h.search_batch(queries, 10, 64, 2, ao);
        bool same_a = abatch.size() == 12;
        for (std::size_t i = 0; i < 12 && same_a; ++i) same_a = same_results(abatch[i], h.search(data[i], 10, 64, ao));
        CHECK(same_a);

        // search_by_id with exclude != kEmpty on indexed ACORN bitset
        const auto by_id = h.search_by_id(10, 10, 64, ao);
        CHECK(by_id && by_id->size() == 10 && std::none_of(by_id->begin(), by_id->end(), [](const SearchResult& x) { return x.id == 10; }));

        SearchOptions eo;
        eo.filter = flt;
        eo.strategy = Strategy::ForceExact;
        const auto ebatch = h.search_batch(queries, 10, 64, 2, eo);
        bool same_e = ebatch.size() == 12;
        for (std::size_t i = 0; i < 12 && same_e; ++i) same_e = same_results(ebatch[i], h.search(data[i], 10, 64, eo));
        CHECK(same_e);
    }
    // Expired deadline on exact_scan batch bitset path
    SearchOptions expired;
    expired.filter = Filter::eq("flag", true);
    expired.strategy = Strategy::ForceExact;
    expired.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    const auto stopped = h.search_batch(queries, 10, 64, 2, expired);
    CHECK(stopped.size() == 12);
}
