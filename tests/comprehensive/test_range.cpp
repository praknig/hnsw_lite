/**
 * @file test_range.cpp
 * @brief Tests of the group "range" (run: test_comprehensive --group range).
 */
#include "helpers.h"

// ===========================================================================
// Range search (RG1-RG15)
// ===========================================================================

namespace {

/// Every eligible vector within `radius`, by brute force, sorted by distance then ID.
Results range_reference(const FlatIndex& f, const std::vector<float>& q, float radius, const SearchOptions& o = {}) {
    Results all;
    for (const auto& r : f.search(q, kHuge, o))
        if (r.distance <= radius) all.push_back(r);
    return tie_sorted(all);
}

double range_recall(const HnswIndex& h, const FlatIndex& f, const Vectors& queries, float radius,
                    const SearchOptions& o = {}) {
    double total = 0.0;
    std::size_t counted = 0;
    for (const auto& q : queries) {
        std::set<std::uint64_t> truth;
        for (const auto& r : range_reference(f, q, radius, o)) truth.insert(r.id);
        if (truth.empty()) continue;
        std::size_t hits = 0;
        for (const auto& r : h.search_range(q, radius, kNoLimit, o)) hits += truth.count(r.id);
        total += double(hits) / double(truth.size());
        ++counted;
    }
    return counted ? total / double(counted) : 1.0;
}

}  // namespace

TEST(range, rg01_flat_equals_reference) {
    auto data = random_vectors(500, 8, 360);
    for (Metric m : kMetrics) {
        FlatIndex f(8, m);
        for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
        const float radius = m == Metric::L2 ? 2.0f : (m == Metric::Cosine ? 0.4f : -0.5f);
        for (std::size_t i = 0; i < 10; ++i) {
            const auto got = f.search_range(data[i], radius);
            CHECK(same_results(tie_sorted(got), range_reference(f, data[i], radius)));
            check_range(f, got, radius);
        }
    }
}

TEST(range, rg02_l2_uses_squared_radius) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{3, 0});  // distance 3, squared 9
    f.add(2, std::vector<float>{5, 0});  // distance 5, squared 25
    CHECK(f.search_range(std::vector<float>{0, 0}, 4.0f).empty());  // 4 is a squared radius: distance 2
    const auto r = f.search_range(std::vector<float>{0, 0}, l2_radius(4.0f));
    CHECK(r.size() == 1 && r[0].id == 1 && r[0].distance == 9.0f);
    CHECK(l2_radius(3.0f) == 9.0f);
}

TEST(range, rg03_radius_zero) {
    FlatIndex f(2, Metric::L2);
    HnswIndex h(2, Metric::L2);
    for (std::uint64_t i = 0; i < 50; ++i) {
        f.add(i, std::vector<float>{float(i % 10), 0});
        h.add(i, std::vector<float>{float(i % 10), 0});
    }
    const auto rf = f.search_range(std::vector<float>{3, 0}, 0.0f);
    const auto rh = h.search_range(std::vector<float>{3, 0}, 0.0f);
    CHECK(rf.size() == 5 && rh.size() == 5);  // the five exact copies
    for (const auto& x : rf) CHECK(x.id % 10 == 3 && x.distance == 0.0f);
}

TEST(range, rg04_negative_radius) {
    FlatIndex l2(2, Metric::L2), ip(2, Metric::InnerProduct);
    for (std::uint64_t i = 1; i <= 5; ++i) {
        l2.add(i, std::vector<float>{float(i), 0});
        ip.add(i, std::vector<float>{float(i), 0});
    }
    CHECK(l2.search_range(std::vector<float>{0, 0}, -1.0f).empty());
    const auto r = ip.search_range(std::vector<float>{1, 0}, -3.0f);  // dot product >= 3
    CHECK(r.size() == 3 && r[0].id == 5 && r[2].id == 3);
}

TEST(range, rg05_everything_without_cap) {
    const Fixture& fx = fixture(Metric::L2);
    CHECK(fx.flat->search_range(fx.queries[0], 1e30f).size() == 3000);
    CHECK(fx.hnsw->search_range(fx.queries[0], 1e30f).size() == 3000);
}

TEST(range, rg06_max_results_keeps_the_closest) {
    const Fixture& fx = fixture(Metric::L2);
    const auto all = fx.flat->search_range(fx.queries[0], 1e30f);
    const auto capped = fx.flat->search_range(fx.queries[0], 1e30f, 25);
    CHECK(same_results(capped, Results(all.begin(), all.begin() + 25)));
    const auto hcapped = fx.hnsw->search_range(fx.queries[0], 1e30f, 25);
    CHECK(hcapped.size() == 25);
    check_range(*fx.hnsw, hcapped, 1e30f);
}

TEST(range, rg07_max_results_zero) {
    const Fixture& fx = fixture(Metric::L2);
    CHECK(fx.flat->search_range(fx.queries[0], 1e30f, 0).empty());
    CHECK(fx.hnsw->search_range(fx.queries[0], 1e30f, 0).empty());
}

TEST(range, rg08_nan_and_infinite_radius) {
    const Fixture& fx = fixture(Metric::L2);
    CHECK_THROWS_AS(std::invalid_argument, fx.flat->search_range(fx.queries[0], kNaN));
    CHECK_THROWS_AS(std::invalid_argument, fx.hnsw->search_range(fx.queries[0], kNaN));
    CHECK(fx.flat->search_range(fx.queries[0], kInf).size() == 3000);
    CHECK(fx.hnsw->search_range(fx.queries[0], kInf).size() == 3000);
}

TEST(range, rg09_hnsw_recall_by_radius) {
    const Fixture& fx = fixture(Metric::L2);
    for (float radius : {1.0f, 2.0f, 4.0f}) {
        CHECK(range_recall(*fx.hnsw, *fx.flat, fx.queries, radius) >= 0.90);
        for (std::size_t i = 0; i < 10; ++i) check_range(*fx.hnsw, fx.hnsw->search_range(fx.queries[i], radius), radius);
    }
}

TEST(range, rg10_crossing_outside_vectors_helps) {
    const Fixture& fx = fixture(Metric::L2);
    SearchOptions none, two;
    none.range_expand_outside = 0;
    two.range_expand_outside = 2;
    const double r0 = range_recall(*fx.hnsw, *fx.flat, fx.queries, 3.0f, none);
    const double r2 = range_recall(*fx.hnsw, *fx.flat, fx.queries, 3.0f, two);
    CHECK(r2 >= r0 && r2 >= 0.95);
}

TEST(range, rg11_range_with_filter_and_predicate) {
    const MetaFixture& fx = meta_fixture();
    SearchOptions o = with_filter(Filter::lt("bucket", 50));
    o.predicate = [](std::uint64_t id) { return id % 2 == 0; };
    for (std::size_t i = 0; i < 5; ++i) {
        const auto got = fx.flat->search_range(fx.queries[i], 3.0f, kNoLimit, o);
        CHECK(same_results(tie_sorted(got), range_reference(*fx.flat, fx.queries[i], 3.0f, o)));
        for (const auto& r : fx.hnsw->search_range(fx.queries[i], 3.0f, kNoLimit, o)) CHECK(r.id % 100 < 50 && r.id % 2 == 0);
    }
    CHECK(range_recall(*fx.hnsw, *fx.flat, fx.queries, 3.0f, o) >= 0.90);
}

TEST(range, rg12_never_returns_removed) {
    auto data = clustered(600, 8, 4, 361);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    for (std::uint64_t i = 0; i < 600; i += 2) {
        h.remove(i);
        f.remove(i);
    }
    for (std::uint64_t i = 0; i < 600; i += 10) {  // reuse some slots
        h.add(9000 + i, data[i]);
        f.add(9000 + i, data[i]);
    }
    for (std::size_t i = 0; i < 20; ++i) {
        check_range(h, h.search_range(data[i], 1.0f), 1.0f);
        check_range(f, f.search_range(data[i], 1.0f), 1.0f);
    }
}

TEST(range, rg13_forced_exact_matches_flat) {
    const MetaFixture& fx = meta_fixture();
    SearchOptions o;
    o.strategy = Strategy::ForceExact;
    for (std::size_t i = 0; i < 10; ++i)
        CHECK(same_results(tie_sorted(fx.hnsw->search_range(fx.queries[i], 2.5f, kNoLimit, o)),
                           range_reference(*fx.flat, fx.queries[i], 2.5f)));
}

TEST(range, rg14_empty_or_all_removed) {
    HnswIndex h(2, Metric::L2);
    FlatIndex f(2, Metric::L2);
    CHECK(h.search_range(std::vector<float>{0, 0}, 10.0f).empty() && f.search_range(std::vector<float>{0, 0}, 10.0f).empty());
    for (std::uint64_t i = 0; i < 10; ++i) {
        h.add(i, std::vector<float>{float(i), 0});
        f.add(i, std::vector<float>{float(i), 0});
    }
    for (std::uint64_t i = 0; i < 10; ++i) {
        h.remove(i);
        f.remove(i);
    }
    CHECK(h.search_range(std::vector<float>{0, 0}, 1e30f).empty() && f.search_range(std::vector<float>{0, 0}, 1e30f).empty());
}

TEST(range, rg15_oom_range_search) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(300, 8, 4, 362);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const Results before = h.search_range(data[0], 1.0f);
    CHECK(sweep_allocation_failures([&] { h.search_range(data[0], 1.0f); },
                                    [&] { CHECK(same_results(h.search_range(data[0], 1.0f), before)); }) > 0);
}

TEST(range, rg16_range_search_next_to_removed_nodes) {
    // Sparse, mostly removed graphs (repair off, M 2-4): later inserts can prune
    // the only links to an earlier vector, making it unreachable for any search,
    // as the M = 2 tests measure. What range search must guarantee is that it
    // finds every live vector reachable from the entry point, which it does by
    // always starting from the entry point as well as from the greedy descent.
    bool complete = true;
    for (unsigned seed = 1; seed <= 150; ++seed) {
        std::mt19937 rng(seed);
        HnswParams p;
        p.M = 2 + seed % 3;
        p.ef_construction = 1 + seed % 4;
        p.repair_on_remove = false;
        p.seed = seed;
        HnswIndex h(2, Metric::L2, p);
        const int n = 20 + int(seed % 30);
        for (int i = 0; i < n; ++i) h.add(std::uint64_t(i), std::vector<float>{portable_uniform(rng), portable_uniform(rng)});
        const std::uint64_t entry = h.storage().ids().external(h.entry_point());
        for (int i = 0; i < n; ++i)
            if (std::uint64_t(i) != entry) h.remove(std::uint64_t(i));
        for (std::uint64_t i = 0; i < 5; ++i) h.add(1000 + i, std::vector<float>{portable_uniform(rng), portable_uniform(rng)});
        const std::vector<float> q{portable_uniform(rng), portable_uniform(rng)};

        // Live vectors reachable from the entry point on level 0 (through removed ones too).
        const Storage& st = h.storage();
        std::vector<bool> seen(st.size(), false);
        std::vector<NodeId> stack{h.entry_point()};
        seen[h.entry_point()] = true;
        while (!stack.empty()) {
            const NodeId a = stack.back();
            stack.pop_back();
            for (NodeId b : st.graph().links(a, 0)) {
                if (b == kEmpty) break;
                if (!seen[b]) {
                    seen[b] = true;
                    stack.push_back(b);
                }
            }
        }
        std::set<std::uint64_t> found;
        for (const auto& r : h.search_range(q, kInf)) found.insert(r.id);
        for (NodeId n2 = 0; n2 < st.size(); ++n2)
            if (seen[n2] && !st.ids().is_deleted(n2)) complete = complete && found.count(st.ids().external(n2)) == 1;
        for (std::uint64_t id : found) complete = complete && h.contains(id);
    }
    CHECK(complete);
}

TEST(range, rg17_no_steps_outside_still_crosses_the_region) {
    // With range_expand_outside 0, the search goes on from every vector inside the radius.
    const Fixture& fx = fixture(Metric::L2);
    SearchStats st;
    SearchOptions o;
    o.range_expand_outside = 0;
    o.stats = &st;
    const auto found = fx.hnsw->search_range(fx.queries[0], kInf, kNoLimit, o);
    CHECK(found.size() == 3000);
    CHECK(st.nodes_visited >= found.size());
}
