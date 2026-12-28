/**
 * @file test_planner.cpp
 * @brief Tests of the group "planner" (run: test_comprehensive --group planner).
 */
#include "helpers.h"

// ===========================================================================
// Query planner (PL1-PL16)
// ===========================================================================

TEST(planner, pl01_sampled_selectivity_is_accurate) {
    const MetaFixture& fx = meta_fixture();
    for (int pct : {50, 20, 5}) {
        SearchStats st;
        SearchOptions o = with_filter(Filter::lt("bucket", pct));
        o.stats = &st;
        o.strategy = Strategy::ForceGraph;  // nothing depends on it: the sample's estimate
        fx.hnsw->search(fx.queries[0], 10, 64, o);
        CHECK(!st.exact_count && std::fabs(st.selectivity - pct / 100.0) < 0.08);
        o.strategy = Strategy::Auto;  // few enough for an exact scan: counted
        fx.hnsw->search(fx.queries[0], 10, 64, o);
        CHECK(st.exact_count && st.estimated_matches == std::size_t(30 * pct));
    }
}

TEST(planner, pl02_payload_index_gives_exact_count) {
    auto data = clustered(1000, 8, 4, 320);
    HnswIndex h(8, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i], meta_for(i));
    h.create_payload_index("category");
    SearchStats st;
    SearchOptions o = with_filter(Filter::eq("category", "music"));
    o.stats = &st;
    h.search(data[0], 10, 64, o);
    CHECK(st.exact_count && st.estimated_matches == reference_ids(1000, Filter::eq("category", "music")).size());
}

TEST(planner, pl03_few_matches_use_exact_search) {
    const MetaFixture& fx = meta_fixture();
    SearchStats st;
    SearchOptions o = with_filter(Filter::lt("bucket", 5));  // ~150 matches
    o.stats = &st;
    fx.hnsw->search(fx.queries[0], 10, 64, o);
    CHECK(st.strategy == Strategy::ForceExact && st.reason == PlanReason::MatchCount);
}

TEST(planner, pl04_small_fraction_uses_exact_search) {
    const MetaFixture& fx = meta_fixture();
    SearchStats st;
    SearchOptions o = with_filter(Filter::lt("bucket", 5));
    o.planner = PlannerParams{10, 0.10, 256, 32.0};
    o.stats = &st;
    fx.hnsw->search(fx.queries[0], 10, 64, o);
    CHECK(st.strategy == Strategy::ForceExact && st.reason == PlanReason::MatchFraction);
}

TEST(planner, pl05_otherwise_graph_with_wider_beam) {
    const MetaFixture& fx = meta_fixture();
    SearchStats st;
    SearchOptions o = with_filter(Filter::lt("bucket", 25));
    o.planner = PlannerParams{10, 0.01, 256, 32.0};
    o.planner->fallback_factor = 0;  // the decision itself (the exact fallback has its own test, pl20)
    o.stats = &st;
    fx.hnsw->search(fx.queries[0], 10, 64, o);
    CHECK(st.strategy == Strategy::ForceGraph && st.reason == PlanReason::Graph);
    CHECK(st.ef >= 64 * 3 && st.ef <= 64 * 32);  // about 64 / 0.25
}

TEST(planner, pl06_limits_are_inclusive) {
    auto data = clustered(1000, 8, 4, 321);
    HnswIndex h(8, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i], meta_for(i));
    h.create_payload_index("category");
    const std::size_t n = reference_ids(1000, Filter::eq("category", "news")).size();
    SearchStats st;
    SearchOptions o = with_filter(Filter::eq("category", "news"));
    o.stats = &st;
    o.planner = PlannerParams{n, 0.0, 256, 32.0};
    h.search(data[0], 10, 64, o);
    CHECK(st.strategy == Strategy::ForceExact && st.reason == PlanReason::MatchCount);
    o.planner = PlannerParams{n - 1, 0.0, 256, 32.0};
    h.search(data[0], 10, 64, o);
    CHECK(st.strategy == Strategy::ForceGraph);
    o.planner = PlannerParams{0, double(n) / 1000.0, 256, 32.0};
    h.search(data[0], 10, 64, o);
    CHECK(st.strategy == Strategy::ForceExact && st.reason == PlanReason::MatchFraction);
}

TEST(planner, pl07_per_query_overrides_index_settings) {
    auto data = clustered(1000, 8, 4, 322);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i], Metadata().set("b", std::int64_t(i % 10)));
    h.set_planner_params(PlannerParams{0, 0.0, 256, 32.0});  // index: never exact
    SearchStats st;
    SearchOptions o = with_filter(Filter::eq("b", 1));
    o.stats = &st;
    h.search(data[0], 10, 64, o);
    CHECK(st.strategy == Strategy::ForceAcorn && st.reason == PlanReason::Acorn);  // a graph search: ACORN at 10% matching
    o.planner = PlannerParams{5000, 0.5, 256, 32.0};  // query: always exact here
    h.search(data[0], 10, 64, o);
    CHECK(st.strategy == Strategy::ForceExact);
}

TEST(planner, pl08_forced_strategies) {
    const MetaFixture& fx = meta_fixture();
    for (Strategy s : {Strategy::ForceExact, Strategy::ForceGraph}) {
        SearchStats st;
        SearchOptions o = with_filter(Filter::lt("bucket", 30), s);
        o.stats = &st;
        const auto r = fx.hnsw->search(fx.queries[0], 10, 64, o);
        CHECK(st.strategy == s && st.reason == PlanReason::Forced && r.size() == 10);
        check_results(*fx.hnsw, r);
    }
}

TEST(planner, pl09_exact_strategy_equals_flat) {
    auto data = random_vectors(500, 8, 323);
    for (Metric m : kMetrics) {
        HnswIndex h(8, m, HnswParams{}, Schema::strict(search_fields()));
        FlatIndex f(8, m, Schema::strict(search_fields()));
        for (std::size_t i = 0; i < data.size(); ++i) {
            h.add(i, data[i], meta_for(i));
            f.add(i, data[i], meta_for(i));
        }
        const SearchOptions o = with_filter(Filter::ge("year", 2010), Strategy::ForceExact);
        for (std::size_t i = 0; i < 10; ++i)
            CHECK(same_results(tie_sorted(h.search(data[i], 10, 64, o)), tie_sorted(f.search(data[i], 10, o))));
    }
}

TEST(planner, pl10_tiny_index_counts_every_vector) {
    HnswIndex h(2, Metric::L2);
    for (std::uint64_t i = 0; i < 100; ++i) h.add(i, std::vector<float>{float(i), 0}, Metadata().set("b", std::int64_t(i % 4)));
    SearchStats st;
    SearchOptions o = with_filter(Filter::eq("b", 1));
    o.stats = &st;
    h.search(std::vector<float>{0, 0}, 5, 64, o);
    CHECK(st.exact_count && st.estimated_matches == 25);
}

TEST(planner, pl11_empty_or_all_removed) {
    HnswIndex h(2, Metric::L2);
    SearchStats st;
    SearchOptions o = with_filter(Filter::eq("b", 1));
    o.stats = &st;
    CHECK(h.search(std::vector<float>{0, 0}, 5, 64, o).empty());
    for (std::uint64_t i = 0; i < 20; ++i) h.add(i, std::vector<float>{float(i), 0}, Metadata().set("b", 1));
    for (std::uint64_t i = 0; i < 20; ++i) h.remove(i);
    CHECK(h.search(std::vector<float>{0, 0}, 5, 64, o).empty());
}

TEST(planner, pl12_predicate_selectivity_sampled) {
    const MetaFixture& fx = meta_fixture();
    SearchStats st;
    SearchOptions o;
    o.predicate = [](std::uint64_t id) { return id % 4 == 0; };
    o.stats = &st;
    fx.hnsw->search(fx.queries[0], 10, 64, o);
    CHECK(!st.exact_count && std::fabs(st.selectivity - 0.25) < 0.08);
}

TEST(planner, pl13_planner_is_deterministic) {
    const MetaFixture& fx = meta_fixture();
    SearchStats a, b;
    SearchOptions o = with_filter(Filter::lt("bucket", 40));
    o.stats = &a;
    const auto ra = fx.hnsw->search(fx.queries[1], 10, 64, o);
    o.stats = &b;
    const auto rb = fx.hnsw->search(fx.queries[1], 10, 64, o);
    CHECK(same_results(ra, rb) && a.selectivity == b.selectivity && a.strategy == b.strategy && a.ef == b.ef);
}

TEST(planner, pl14_stats_are_consistent) {
    const MetaFixture& fx = meta_fixture();
    for (Strategy s : {Strategy::ForceExact, Strategy::ForceGraph}) {
        SearchStats st;
        SearchOptions o = with_filter(Filter::lt("bucket", 30), s);
        o.stats = &st;
        const auto r = fx.hnsw->search(fx.queries[2], 10, 64, o);
        CHECK(st.distance_computations >= r.size() && st.nodes_visited > 0);
    }
    SearchStats flat;
    SearchOptions o = with_filter(Filter::lt("bucket", 30));
    o.stats = &flat;
    fx.flat->search(fx.queries[2], 10, o);
    CHECK(flat.reason == PlanReason::FlatIndex && flat.estimated_matches == 900 && flat.distance_computations == 900);
}

TEST(planner, pl15_invalid_settings_rejected) {
    HnswIndex h(2, Metric::L2);
    h.add(1, std::vector<float>{0, 0});
    CHECK_THROWS_AS(std::invalid_argument, h.set_planner_params(PlannerParams{10, 1.5, 256, 32.0}));
    CHECK_THROWS_AS(std::invalid_argument, h.set_planner_params(PlannerParams{10, double(kNaN), 256, 32.0}));
    CHECK_THROWS_AS(std::invalid_argument, h.set_planner_params(PlannerParams{10, 0.1, 0, 32.0}));
    CHECK_THROWS_AS(std::invalid_argument, h.set_planner_params(PlannerParams{10, 0.1, 256, 0.5}));
    SearchOptions o;
    o.planner = PlannerParams{10, -0.1, 256, 32.0};
    CHECK_THROWS_AS(std::invalid_argument, h.search(std::vector<float>{0, 0}, 1, 64, o));
}

TEST(planner, pl16_auto_keeps_recall_across_selectivities) {
    const MetaFixture& fx = meta_fixture();
    for (int pct : {1, 2, 5, 10, 25, 50, 100}) {
        const SearchOptions o = with_filter(Filter::lt("bucket", pct));
        CHECK(filtered_recall(*fx.hnsw, *fx.flat, fx.queries, 10, 64, o) >= 0.90);
        for (const auto& q : fx.queries)
            for (const auto& r : fx.hnsw->search(q, 10, 64, o)) CHECK(int(r.id % 100) < pct);
    }
}

TEST(planner, pl20_exact_fallback_bounds_correlated_filters) {
    // A filter matching whole clusters: a graph search crosses much of the graph to find
    // them. Past fallback_factor times the estimated matches in distances, the planner
    // scans them exactly: the same results as exact search, reported as ExactFallback.
    const std::size_t n = 6000, d = 16, clusters = 30;
    std::mt19937 rng(2020);
    std::normal_distribution<float> nd(0, 1);
    std::vector<std::vector<float>> centers(clusters, std::vector<float>(d));
    for (auto& c : centers) for (float& x : c) x = nd(rng) * 6;
    HnswIndex h(d, Metric::L2);
    for (std::uint64_t i = 0; i < n; ++i) {
        const std::size_t c = i % clusters;
        std::vector<float> v(d);
        for (std::size_t j = 0; j < d; ++j) v[j] = centers[c][j] + nd(rng);
        h.add(i, v, Metadata().set("c", std::int64_t(c)));
    }
    const Filter f = Filter::lt("c", std::int64_t(3));  // 3 of 30 clusters: 10%, beyond exact search's limits
    PlannerParams tight = h.planner_params();
    tight.fallback_factor = 0.25;  // a budget of a quarter of the matches: the fallback happens reliably here
    tight.correlation_below = 0;  // not starting among the matches instead (pl22)
    tight.acorn_below = 0;  // a graph search (ACORN counts only matching neighbors, staying within budget here)
    tight.max_exact_matches = 0;  // 600 matches would otherwise be scanned exactly from the start
    h.set_planner_params(tight);
    std::size_t fell_back = 0, same = 0;
    for (int qi = 0; qi < 40; ++qi) {
        std::vector<float> q(d);
        const auto& c = centers[10 + std::size_t(qi) % 20];  // queries far from the matching clusters
        for (std::size_t j = 0; j < d; ++j) q[j] = c[j] + nd(rng);
        SearchStats st;
        SearchOptions o;
        o.filter = f;
        o.stats = &st;
        const auto got = h.search(q, 10, 16, o);
        SearchOptions e;
        e.filter = f;
        e.strategy = Strategy::ForceExact;
        const auto truth = h.search(q, 10, 16, e);
        if (st.reason == PlanReason::ExactFallback) {
            ++fell_back;
            bool equal = got.size() == truth.size() && st.strategy == Strategy::ForceExact;
            for (std::size_t i = 0; equal && i < got.size(); ++i) equal = got[i].id == truth[i].id && got[i].distance == truth[i].distance;
            same += equal;
        }
    }
    std::printf("    %zu of 40 searches fell back to an exact scan\n", fell_back);
    CHECK(fell_back > 0 && same == fell_back);
    // Off, and never for a forced strategy.
    PlannerParams off = h.planner_params();
    off.fallback_factor = 0;
    h.set_planner_params(off);
    std::vector<float> q(centers[15]);
    SearchStats st;
    SearchOptions o;
    o.filter = f;
    o.stats = &st;
    (void)h.search(q, 10, 64, o);
    CHECK(st.reason != PlanReason::ExactFallback);
    off.fallback_factor = 1.0;
    h.set_planner_params(off);
    o.strategy = Strategy::ForceGraph;
    (void)h.search(q, 10, 64, o);
    CHECK(st.reason == PlanReason::Forced && st.strategy == Strategy::ForceGraph);
    for (const double bad : {-1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        PlannerParams p;
        p.fallback_factor = bad;
        CHECK_THROWS_AS(std::invalid_argument, validate(p));
    }
}

TEST(planner, pl21_exact_fallback_from_acorn_and_with_codecs) {
    // The fallback from an ACORN search, and from a graph search over SQ8 codes with
    // re-ranking: both give exactly the exact search's results.
    const std::size_t n = 3000, d = 16, clusters = 30;
    std::mt19937 rng(2121);
    std::normal_distribution<float> nd(0, 1);
    std::vector<std::vector<float>> centers(clusters, std::vector<float>(d));
    for (auto& c : centers) for (float& x : c) x = nd(rng) * 6;
    std::vector<std::vector<float>> data(n, std::vector<float>(d));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < d; ++j) data[i][j] = centers[i % clusters][j] + nd(rng);
    HnswParams coded;
    coded.quantization.codec = CodecKind::SQ8;
    coded.quantization.train_after = 500;  // re-ranking on, full vectors kept
    for (const bool acorn : {true, false}) {
        HnswIndex h(d, Metric::L2, acorn ? HnswParams{} : coded);
        for (std::uint64_t i = 0; i < n; ++i) h.add(i, data[i], Metadata().set("c", std::int64_t(i % clusters)));
        PlannerParams p = h.planner_params();
        p.fallback_factor = 0.05;  // a tiny budget: the fallback happens
        p.correlation_below = 0;   // rather than starting among the matches (pl22)
        p.max_exact_matches = 0;
        p.max_exact_fraction = 0;
        p.acorn_below = acorn ? 1.0 : 0.0;  // ACORN for this filter, or the graph search
        h.set_planner_params(p);
        const Filter f = Filter::lt("c", std::int64_t(3));
        std::size_t fell_back = 0, same = 0;
        for (int qi = 0; qi < 20; ++qi) {
            const auto& q = data[std::size_t(rng() % n)];
            SearchStats st;
            SearchOptions o;
            o.filter = f;
            o.stats = &st;
            const auto got = h.search(q, 10, 16, o);
            SearchOptions e;
            e.filter = f;
            e.strategy = Strategy::ForceExact;
            const auto truth = h.search(q, 10, 16, e);
            if (st.reason != PlanReason::ExactFallback) continue;
            ++fell_back;
            bool equal = got.size() == truth.size();
            for (std::size_t i = 0; equal && i < got.size(); ++i) equal = got[i].id == truth[i].id;
            same += equal;
        }
        CHECK(fell_back > 0 && same == fell_back);
    }
}

TEST(planner, pl17_exact_counts_for_every_filter_kind) {
    auto data = clustered(600, 8, 4, 390);
    HnswIndex h(8, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i], meta_for(i));
    for (const char* field : {"category", "tags", "in_stock"}) h.create_payload_index(field);
    auto count = [&](const Filter& flt) {
        SearchStats st;
        SearchOptions o = with_filter(flt);
        o.stats = &st;
        h.search(data[0], 5, 64, o);
        return std::pair<bool, std::size_t>{st.exact_count && st.estimated_matches == reference_ids(600, flt).size(), st.exact_count};
    };
    for (const Filter& flt : {Filter::eq("category", "tech"), Filter::in("category", {"tech", "food"}),
                              Filter::eq("in_stock", true), Filter::eq("in_stock", false), Filter::ne("in_stock", true),
                              Filter::has_tag("tags", "c"), Filter::exists("year"), Filter::between("year", 2010, 2005)})
        CHECK(count(flt).first);
    HnswIndex plain(8, Metric::L2, HnswParams{}, Schema::strict(search_fields()));  // no payload index
    for (std::size_t i = 0; i < data.size(); ++i) plain.add(i, data[i], meta_for(i));
    SearchStats st;
    SearchOptions o = with_filter(Filter::in("category", {"tech"}));
    o.stats = &st;
    plain.search(data[0], 5, 64, o);
    CHECK(st.exact_count && st.estimated_matches == reference_ids(600, *o.filter).size());  // no payload index: few by a sample, so counted
    o.strategy = Strategy::ForceGraph;
    plain.search(data[0], 5, 64, o);
    CHECK(!st.exact_count && std::fabs(st.selectivity - 0.2) < 0.08);  // sampled only
    CHECK(h.metadata().value_count(*h.metadata().find_field("category"), 999999) == 0);  // unknown value ID
}

TEST(planner, pl19_huge_multipliers_stay_defined) {
    // Fuzzing found it: a multiplier can be finite yet huge (1e300 passes "finite and
    // at least 1"), and ef x multiplier then exceeds size_t, whose conversion is
    // undefined behavior. Beams are now clamped before converting. Every path: the
    // planner's graph beam, ACORN's beam, and ACORN's fallback to the graph search.
    auto data = clustered(1500, 8, 6, 4800);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 1500; ++i) h.add(i, data[i], Metadata().set("g", std::int64_t(i % 40)));
    PlannerParams p;
    p.max_ef_multiplier = 1e300;
    p.acorn_ef_multiplier = 1e300;
    h.set_planner_params(p);
    bool ok = true;
    for (const Strategy s : {Strategy::Auto, Strategy::ForceGraph, Strategy::ForceAcorn}) {
        SearchOptions o;
        o.filter = Filter::eq("g", std::int64_t(3));  // 2.5% of the vectors
        o.strategy = s;
        SearchStats st;
        o.stats = &st;
        const auto r = h.search(data[3], 10, 32, o);
        ok = ok && r.size() == 10 && st.ef <= h.size();
        for (const auto& x : r) ok = ok && x.id % 40 == 3;
    }
    CHECK(ok && clamped_count(1e300, 7) == 7 && clamped_count(-1, 7) == 0 && clamped_count(kNaN, 7) == 0 && clamped_count(3.9, 7) == 3);
}

TEST(planner, pl18_plan_search_directly) {
    IdMap ids;
    for (std::uint64_t i = 0; i < 1000; ++i) ids.add(i);
    for (NodeId i = 0; i < 1000; ++i)
        if (i % 50 != 0) ids.mark_deleted(i);  // 20 live slots out of 1,000
    const Eligibility everything{&ids};
    PlanDecision d = plan_search(1000, 0, everything, std::nullopt, 64, Strategy::Auto, PlannerParams{});
    CHECK(d.strategy == Strategy::ForceExact && d.estimated_matches == 0);  // no live vectors
    PlannerParams sparse{0, 0.0, 300, 32.0};  // sample size 300 > live: counted exactly
    d = plan_search(1000, 20, everything, std::nullopt, 64, Strategy::Auto, sparse);
    CHECK(d.exact_count && d.estimated_matches == 20);
    PlannerParams tiny_sample{0, 0.0, 4, 32.0};  // sampling a mostly removed index
    d = plan_search(1000, 20, everything, std::nullopt, 64, Strategy::Auto, tiny_sample);
    CHECK(!d.exact_count && d.selectivity == 1.0 && d.strategy == Strategy::ForceGraph);
    d = plan_search(1000, 20, everything, std::size_t(7), 64, Strategy::ForceGraph, PlannerParams{});
    CHECK(d.reason == PlanReason::Forced && d.exact_count && d.estimated_matches == 7);
}

TEST(planner, pl22_filters_that_follow_the_data) {
    // Matches in a few clusters, queries mostly elsewhere: the search starts among the matches
    // (PlanReason::Correlated), for a fraction of the distances and at least the recall.
    const std::size_t n = 6000, d = 16, clusters = 30;
    std::mt19937 rng(2022);
    std::normal_distribution<float> nd(0, 1);
    std::vector<std::vector<float>> centers(clusters, std::vector<float>(d));
    for (auto& c : centers) for (float& x : c) x = nd(rng) * 3;
    const auto near = [&](std::size_t c) {
        std::vector<float> v(d);
        for (std::size_t j = 0; j < d; ++j) v[j] = centers[c][j] + nd(rng);
        return v;
    };
    HnswIndex h(d, Metric::L2);
    for (std::uint64_t i = 0; i < n; ++i) {  // cluster by cluster
        const auto v = near(i / 200);  // drawn before the field: compilers order arguments differently
        h.add(i, v, Metadata().set("c", std::int64_t(i / 200)).set("u", std::int64_t(rng() % 10)));
    }
    for (std::uint64_t i = 0; i < n; i += 9) h.remove(i);
    PlannerParams on = h.planner_params(), off = on;
    on.max_exact_matches = off.max_exact_matches = 0;  // otherwise few enough to scan
    off.correlation_below = 0;
    const auto run = [&](const SearchOptions& what, const PlannerParams& p, const std::vector<std::vector<float>>& queries, std::size_t& correlated, double& distances) {
        double hits = 0;
        correlated = 0;
        distances = 0;
        for (const auto& q : queries) {
            SearchStats st;
            SearchOptions o = what;
            o.planner = p;
            o.stats = &st;
            const auto got = h.search(q, 10, 64, o);
            o.strategy = Strategy::ForceExact;
            o.stats = nullptr;
            const auto truth = h.search(q, 10, 64, o);
            CHECK(got.size() == 10);
            for (const auto& r : got) hits += r.distance <= truth.back().distance;
            correlated += st.reason == PlanReason::Correlated;
            if (st.reason == PlanReason::Correlated) CHECK(st.strategy == Strategy::ForceAcorn && st.ef >= 64);
            distances += double(st.distance_computations) / double(queries.size());
        }
        return hits / double(10 * queries.size());
    };
    std::vector<std::vector<float>> far, inside, all;
    // How many queries count as far or inside depends on where the clusters fall. Over 60 seeds: 26 to
    // 40 of the 40 far ones, 0 to 8 of those inside (at the edge of the matches), recall 1.000 always.
    for (std::size_t i = 0; i < 40; ++i) far.push_back(near(20 + i % 10)), inside.push_back(near(i % 6)), all.push_back(near(i % 30));
    std::size_t correlated = 0;
    double spent = 0, spent_off = 0;
    for (const bool by_predicate : {false, true}) {
        SearchOptions few;  // 6 of 30 clusters
        if (by_predicate) few.predicate = [](std::uint64_t id) { return id / 200 < 6; };
        else few.filter = Filter::lt("c", std::int64_t(6));
        const double off_recall = run(few, off, far, correlated, spent_off);
        CHECK(correlated == 0);
        const double on_recall = run(few, on, far, correlated, spent);
        std::printf("    %s, far away: %.0f distances instead of %.0f, recall %.3f instead of %.3f\n", by_predicate ? "predicate" : "filter", spent, spent_off, on_recall, off_recall);
        CHECK(correlated >= 20 && on_recall >= 0.97 && on_recall >= off_recall - 0.01 && spent < 0.6 * spent_off);
        CHECK(run(few, on, inside, correlated, spent) >= 0.97 && correlated <= 12);  // the matches are right here
    }
    SearchOptions spread;  // unrelated to the vectors: nothing changes
    spread.filter = Filter::lt("u", std::int64_t(3));
    CHECK(run(spread, on, all, correlated, spent) >= 0.97 && correlated == 0);
    // Few seeds, one seed, a forced strategy, a batch, and settings out of range.
    SearchOptions few;
    few.filter = Filter::lt("c", std::int64_t(6));
    PlannerParams one = on;
    one.seeds = 1;
    CHECK(run(few, one, far, correlated, spent) >= 0.8 && correlated >= 20);
    few.strategy = Strategy::ForceGraph;
    (void)run(few, on, far, correlated, spent);
    CHECK(correlated == 0);
    few.strategy = Strategy::Auto;
    few.planner = on;
    std::vector<float> flat;
    for (const auto& q : far) flat.insert(flat.end(), q.begin(), q.end());
    const auto batch = h.search_batch(flat, 10, 64, 2, few);
    bool same = true;
    for (std::size_t i = 0; i < far.size(); ++i) same = same && same_results(batch[i], h.search(far[i], 10, 64, few));
    CHECK(same);
    for (const double bad : {-0.1, 1.1, std::nan("")}) {
        PlannerParams p;
        p.correlation_below = bad;
        CHECK_THROWS_AS(std::invalid_argument, validate(p));
    }
    PlannerParams none;
    none.seeds = 0;
    CHECK_THROWS_AS(std::invalid_argument, validate(none));
}

TEST(planner, pl23_narrow_filters_are_counted_and_scanned) {
    // A sample of 256 cannot tell 1% of matches from 2%, and ACORN misses some of so few. A
    // filter on fields without an index is counted instead, and up to three times the exact
    // limits scanned: right answers, whichever side of the limit the matches fall.
    const std::size_t n = 6000;
    const auto data = clustered(n, 16, 20, 2301);
    HnswIndex h(16, Metric::L2);
    for (std::uint64_t i = 0; i < n; ++i)
        h.add(i, data[i], Metadata().set("u", std::int64_t(i % 200)).set("t", "t" + std::to_string(i % 200)));
    h.create_payload_index("t");
    PlannerParams p;
    p.max_exact_matches = 20;  // so that the fraction decides at this size: 1%, and 3% (or 500 matches) if counted
    p.fallback_factor = 0;     // the decision itself
    const auto run = [&](const Filter& f, const PlannerParams& params, Strategy s = Strategy::Auto) {
        SearchStats st;
        SearchOptions o = with_filter(f, s);
        o.planner = params;
        o.stats = &st;
        CHECK(h.search(data[7], 10, 64, o).size() == 10);
        return st;
    };
    const auto text = [](int k) {
        std::vector<Value> v;
        for (int i = 0; i < k; ++i) v.push_back(Value::of_keyword("t" + std::to_string(i)));
        return Filter::in("t", v);
    };
    for (const int k : {1, 2, 3, 5, 7, 20}) {  // 0.5% of the vectors each
        for (const Filter& f : {Filter::lt("u", std::int64_t(k)), text(k)}) {
            const SearchStats st = run(f, p);
            CHECK(st.exact_count && st.estimated_matches == std::size_t(k) * 30);
            CHECK(st.strategy == (k <= 5 ? Strategy::ForceExact : Strategy::ForceAcorn));
            CHECK(st.reason == (k <= 5 ? PlanReason::MatchFraction : PlanReason::Acorn));
        }
    }
    const Filter narrow = Filter::lt("u", std::int64_t(3));  // 90 matches, 1.5%
    PlannerParams few = p;
    few.max_exact_matches = 3;  // at most 75 matches beyond the 1%: the cost on a huge index stays bounded
    CHECK(run(narrow, few).strategy == Strategy::ForceAcorn);
    few.max_exact_matches = 4;
    CHECK(run(narrow, few).strategy == Strategy::ForceExact);
    few.max_exact_matches = 0;  // turned off
    CHECK(run(narrow, few).strategy == Strategy::ForceAcorn);
    PlannerParams off = p;
    off.max_exact_fraction = 0;
    CHECK(run(narrow, off).strategy == Strategy::ForceAcorn);
    off = p;
    off.acorn_below = 0;  // no ACORN to replace: the graph search, as asked
    CHECK(run(narrow, off).strategy == Strategy::ForceGraph);
    CHECK(run(narrow, p, Strategy::ForceAcorn).strategy == Strategy::ForceAcorn);
    CHECK(run(narrow, p, Strategy::ForceGraph).strategy == Strategy::ForceGraph);
    CHECK(!run(Filter::lt("u", std::int64_t(100)), p).exact_count);  // half of them: a sample will do

    // The answers: exactly the nearest matches at every width up to 2.5%, alone and in a batch.
    bool right = true, same = true;
    for (const int k : {1, 2, 3, 5}) {
        SearchOptions o = with_filter(Filter::lt("u", std::int64_t(k)));
        o.planner = p;
        std::vector<bool> out(n);
        for (std::size_t i = 0; i < n; ++i) out[i] = int(i % 200) >= k;
        std::vector<float> flat;
        Vectors queries(data.begin() + 100, data.begin() + 120);
        for (const auto& q : queries) flat.insert(flat.end(), q.begin(), q.end());
        const auto batch = h.search_batch(flat, 10, 16, 2, o);
        for (std::size_t q = 0; q < queries.size(); ++q) {
            const auto got = h.search(queries[q], 10, 16, o);
            right = right && same_up_to_ties(got, reference_search(data, out, queries[q], Metric::L2, 10, 0));
            same = same && same_results(got, batch[q]);
        }
    }
    CHECK(right && same);

    // What is planned does not depend on the searches before: a list kept meanwhile (by a
    // batch) changes neither the plan nor the results of a search that had sampled.
    SearchOptions half = with_filter(Filter::lt("u", std::int64_t(100)));
    half.planner = p;
    SearchStats before, after;
    half.stats = &before;
    const auto first = h.search(data[9], 10, 32, half);
    half.stats = nullptr;
    (void)h.search_batch(flatten({data[1], data[2]}), 10, 32, 1, half);
    half.stats = &after;
    CHECK(same_results(first, h.search(data[9], 10, 32, half)) && !after.exact_count && before.ef == after.ef &&
          before.estimated_matches == after.estimated_matches && before.distance_computations == after.distance_computations);
}

TEST(planner, pl24_match_lists_against_every_row) {
    // The packed list and its count against matches() a row at a time, for random filters over
    // indexed and other fields, with removed rows, at sizes around whole words; and filters
    // with one key must match the same rows.
    std::mt19937 rng(2401);
    bool lists = true, keys = true;
    std::size_t repeated = 0;
    for (const std::size_t n : {1u, 63u, 64u, 65u, 700u}) {
        const auto data = random_vectors(n, 4, 2402);
        HnswIndex h(4, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
        for (std::size_t i = 0; i < n; ++i) h.add(i, data[i], meta_for(i));
        for (std::uint64_t i = 0; i < n; i += 7)
            if (n > 1) h.remove(i);
        std::vector<Filter> filters{Filter()};
        for (const char* c : kCategories) filters.push_back(Filter::eq("category", c)), filters.push_back(Filter::ne("category", c));
        filters.push_back(Filter::in("category", {Value::of_keyword("news"), Value::of_keyword("tech"), Value::of_keyword("nowhere")}));
        filters.push_back(Filter::in("category", {Value::of_keyword("tech"), Value::of_keyword("news")}));  // the same rows
        for (int i = 0; i < 150; ++i) filters.push_back(random_filter(rng, 3));
        for (const bool indexed : {false, true}) {
            if (indexed)
                for (const FieldSpec& s : search_fields())
                    if (s.type == FieldType::Keyword || s.type == FieldType::Bool || s.type == FieldType::Tags) h.create_payload_index(s.name);
            std::map<std::string, std::vector<std::uint64_t>> by_key;
            for (const Filter& f : filters) {
                const CompiledFilter c(f, h.metadata());
                std::vector<std::uint64_t> bits, expected((n + 63) / 64, 0);
                const std::size_t count = c.fill_bitset(static_cast<NodeId>(n), h.storage().ids(), bits);
                std::size_t matching = 0;
                for (NodeId r = 0; r < n; ++r)
                    if (!h.storage().ids().is_deleted(r) && c.matches(r)) expected[r / 64] |= std::uint64_t{1} << (r % 64), ++matching;
                lists = lists && bits == expected && count == matching;
                const auto [at, fresh] = by_key.emplace(c.key(), bits);
                keys = keys && at->second == bits;
                repeated += !fresh;
            }
        }
    }
    CHECK(lists && keys && repeated > 0);
}

TEST(planner, pl25_kept_match_lists_follow_every_change) {
    // Searches repeating a filter reuse its list of matches. After every kind of change the
    // answers must be those of the index as it is now, never of the list as it was.
    const std::size_t n = 1500;
    auto data = clustered(n + 200, 8, 10, 2501);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::L2);
    const auto meta = [](std::uint64_t i) { return Metadata().set("u", std::int64_t(i % 50)).set("t", i % 50 == 3 ? "yes" : "no"); };
    for (std::uint64_t i = 0; i < n; ++i) h.add(i, data[i], meta(i)), f.add(i, data[i], meta(i));
    PlannerParams p;
    p.max_exact_matches = 10;  // 2% of matches: counted, and scanned from the list
    h.set_planner_params(p);
    const std::vector<Filter> asked{Filter::eq("u", std::int64_t(3)), Filter::eq("t", "yes"), !Filter::ne("u", std::int64_t(4))};
    const auto agree = [&] {
        bool ok = true;
        for (int again = 0; again < 2; ++again)  // the second time from the lists kept
            for (const Filter& one : asked)
                for (const std::size_t q : {0u, 77u, 1033u})
                    ok = ok && same_up_to_ties(h.search(data[q], 10, 32, with_filter(one)), f.search(data[q], 10, with_filter(one)));
        return ok;
    };
    CHECK(h.kept_filter_lists() == 0 && agree() && h.kept_filter_lists() == asked.size());
    const auto step = [&](const char* what, const auto& change) {
        change();
        const bool ok = agree();
        if (!ok) std::printf("    wrong after %s\n", what);
        CHECK(ok && h.kept_filter_lists() <= asked.size());  // the old lists are gone
    };
    const auto both = [&](const auto& change) { change(h), change(f); };
    const Metadata in = Metadata().set("u", std::int64_t(3)).set("t", "yes"), out = Metadata().set("u", std::int64_t(9)).set("t", "no");
    step("add", [&] { both([&](auto& x) { x.add(n, data[0], in); }); });
    step("set_metadata, out", [&] { both([&](auto& x) { x.set_metadata(n, out); }); });
    step("set_metadata, in", [&] { both([&](auto& x) { x.set_metadata(n, in); }); });
    step("remove", [&] { both([&](auto& x) { x.remove(n); }); });
    step("add into the slot", [&] { both([&](auto& x) { x.add(n + 1, data[0], out); }); });
    step("update", [&] { both([&](auto& x) { x.update(n + 1, data[77], in); }); });
    step("upsert", [&] { both([&](auto& x) { x.upsert(3, data[1033], out); }); });
    step("add_batch", [&] {
        std::vector<Metadata> many(100, in);
        Vectors v(data.begin() + n + 50, data.begin() + n + 150);
        both([&](auto& x) { x.add_batch(id_range(n + 50, 100), flatten(v), many); });
    });
    step("remove_batch", [&] { both([&](auto& x) { x.remove_batch(id_range(n + 50, 97)); }); });
    step("set_metadata_where", [&] { both([&](auto& x) { x.set_metadata_where(Filter::eq("u", std::int64_t(4)), out); }); });
    step("remove_where", [&] { both([&](auto& x) { x.remove_where(Filter::eq("u", std::int64_t(30))); }); });
    step("a payload index", [&] { both([&](auto& x) { x.create_payload_index("t"); }); });
    step("upkeep", [&] { h.upkeep(); });
    step("reorder", [&] { h.reorder(); });
    step("compact", [&] { h.compact(); });
    step("rebuild", [&] { h.rebuild(); });

    // More filters than are kept, in turns; the list of one search in use while others leave.
    bool ok = true;
    for (int turn = 0; turn < 3; ++turn)
        for (std::int64_t u = 0; u < 20; ++u)
            ok = ok && same_up_to_ties(h.search(data[5], 10, 32, with_filter(Filter::eq("u", u))), f.search(data[5], 10, with_filter(Filter::eq("u", u))));
    CHECK(ok && h.kept_filter_lists() == FilterBitsCache::kEntries);

    // One list serves searches leaving out different vectors (search_by_id).
    std::size_t itself = 0, found = 0;
    for (std::uint64_t id = 53; id < n; id += 50) {  // all of them match
        const auto without = h.search_by_id(id, 5, 32, with_filter(asked[0]));
        const auto with = h.search_by_id(id, 5, 32, with_filter(asked[0]), true);
        CHECK(without && with && without->size() == 5 && with->size() == 5);
        for (const auto& r : *without) itself += r.id == id;
        for (const auto& r : *with) found += r.id == id;
    }
    CHECK(itself == 0 && found == 29);
}

TEST(planner, pl26_the_list_cache_itself) {
    FilterBitsCache cache;
    const auto bits = [](std::size_t m) { return std::make_shared<const FilterBits>(FilterBits{{m}, m}); };
    CHECK(!cache.find("a", 0) && cache.size() == 0);
    cache.put("a", 1, bits(1));
    CHECK(cache.find("a", 1)->matches == 1 && !cache.find("a", 2) && !cache.find("b", 1));  // another state, another filter
    cache.put("a", 1, bits(5));  // made twice at once: one entry
    CHECK(cache.size() == 1 && cache.find("a", 1)->matches == 5);
    for (std::size_t i = 1; i < FilterBitsCache::kEntries; ++i) cache.put("x" + std::to_string(i), 1, bits(i));
    const auto held = cache.find("x1", 1);
    (void)cache.find("a", 1);
    for (std::size_t i = 2; i < FilterBitsCache::kEntries; ++i) (void)cache.find("x" + std::to_string(i), 1);
    cache.put("new", 1, bits(9));  // x1 was used least recently
    CHECK(!cache.find("x1", 1) && cache.find("a", 1) && cache.find("new", 1) && held->matches == 1 && cache.size() == FilterBitsCache::kEntries);
    cache.put("later", 2, bits(3));  // the index changed: the others are worthless
    CHECK(cache.size() == 1 && cache.find("later", 2) && !cache.find("a", 1));
    cache.put(std::string(FilterBitsCache::kMaxKey + 1, 'k'), 2, bits(4));  // too long to be worth keeping
    CHECK(cache.size() == 1);
    cache.clear();
    CHECK(cache.size() == 0 && !cache.find("later", 2));
}

TEST(planner, pl27_out_of_memory_while_making_a_match_list) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation failures need the test's own operator new");
    const std::size_t n = 1200;
    const auto data = clustered(n, 8, 6, 2701);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::L2);
    for (std::uint64_t i = 0; i < n; ++i) {
        const Metadata m = Metadata().set("u", std::int64_t(i % 50));
        h.add(i, data[i], m);
        f.add(i, data[i], m);
    }
    PlannerParams p;
    p.max_exact_matches = 10;
    h.set_planner_params(p);
    const SearchOptions o = with_filter(Filter::eq("u", std::int64_t(3)));
    const auto truth = f.search(data[5], 10, o);
    bool right = true;
    // The change drops the list, so every round makes it again, failing one allocation later.
    CHECK(sweep_allocation_failures([&] { h.set_metadata(4, Metadata().set("u", std::int64_t(4))); (void)h.search(data[5], 10, 32, o); },
                                    [&] { right = right && same_up_to_ties(h.search(data[5], 10, 32, o), truth); }) > 0);
    CHECK(right && h.kept_filter_lists() == 1);
}

TEST(planner, pl28_why_a_plain_search_went_as_it_did) {
    HnswIndex x(4, Metric::L2);
    x.add_batch(id_range(0, 200), flatten(random_vectors(200, 4, 3301)));
    for (const Strategy s : {Strategy::Auto, Strategy::ForceGraph, Strategy::ForceExact}) {
        SearchStats st;
        SearchOptions o;
        o.strategy = s;
        o.stats = &st;
        (void)x.search(std::vector<float>(4, 0.1f), 5, 50, o);
        CHECK(st.reason == (s == Strategy::Auto ? PlanReason::NoFilter : PlanReason::Forced));
        CHECK(st.strategy == (s == Strategy::ForceExact ? Strategy::ForceExact : Strategy::ForceGraph));
    }
}
