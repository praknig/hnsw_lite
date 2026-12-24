/**
 * @file test_filter.cpp
 * @brief Tests of the group "filter" (run: test_comprehensive --group filter).
 */
#include "helpers.h"

// ===========================================================================
// Filtered search (FL1-FL50)
// ===========================================================================

namespace {

/// A small Flat index holding meta_for(i) for i in [0, n), vector = {i}.
std::unique_ptr<FlatIndex> small_meta_flat(std::size_t n, bool strict = true) {
    auto f = std::make_unique<FlatIndex>(1, Metric::L2, strict ? Schema::strict(search_fields()) : Schema::dynamic(search_fields()));
    for (std::uint64_t i = 0; i < n; ++i) f->add(i, std::vector<float>{float(i)}, meta_for(i));
    return f;
}

}  // namespace

TEST(filter, fl01_comparisons_match_reference) {
    auto f = small_meta_flat(300);
    bool ok = true;
    for (int year : {1999, 2000, 2010, 2024, 2025})
        for (const Filter& flt : {Filter::eq("year", year), Filter::ne("year", year), Filter::lt("year", year),
                                  Filter::le("year", year), Filter::gt("year", year), Filter::ge("year", year),
                                  Filter::between("year", year, year + 5), Filter::lt("price", double(year - 1950)),
                                  Filter::eq("category", "tech"), Filter::ne("category", "tech"), Filter::eq("in_stock", true),
                                  Filter::ne("in_stock", true)})
            ok = ok && matching_ids(*f, flt) == reference_ids(300, flt);
    CHECK(ok);
}

TEST(filter, fl02_membership_and_tags_match_reference) {
    auto f = small_meta_flat(300);
    bool ok = true;
    for (const Filter& flt : {Filter::in("category", {"news", "food"}), Filter::in("year", {2001, 2003, 2024}),
                              Filter::in("in_stock", {false}), Filter::has_tag("tags", "a"),
                              Filter::has_any_tag("tags", {"b", "c"}), Filter::has_all_tags("tags", {"a", "b"}),
                              Filter::has_all_tags("tags", {"a", "b", "c"}), Filter::exists("price"),
                              Filter::exists("category")})
        ok = ok && matching_ids(*f, flt) == reference_ids(300, flt);
    CHECK(ok);
}

TEST(filter, fl03_random_nested_filters_match_reference) {
    auto f = small_meta_flat(400);
    std::mt19937 rng(310);
    bool ok = true;
    for (int i = 0; i < 1000; ++i) {
        const Filter flt = random_filter(rng, 4);
        ok = ok && matching_ids(*f, flt) == reference_ids(400, flt);
    }
    CHECK(ok);
}

TEST(filter, fl04_type_mismatch_rejected) {
    auto f = small_meta_flat(10);
    std::vector<float> q{0};
    CHECK_THROWS_AS(std::invalid_argument, f->search(q, 5, with_filter(Filter::eq("year", "2020"))));
    CHECK_THROWS_AS(std::invalid_argument, f->search(q, 5, with_filter(Filter::lt("category", "m"))));
    CHECK_THROWS_AS(std::invalid_argument, f->search(q, 5, with_filter(Filter::lt("tags", 3))));
    CHECK_THROWS_AS(std::invalid_argument, f->search(q, 5, with_filter(Filter::eq("in_stock", 1))));
    CHECK_THROWS_AS(std::invalid_argument, f->search(q, 5, with_filter(Filter::has_tag("category", "a"))));
    CHECK_THROWS_AS(std::invalid_argument, f->search(q, 5, with_filter(Filter::in("tags", {"a"}))));
    CHECK_THROWS_AS(std::invalid_argument, f->search(q, 5, with_filter(Filter::between("category", 1, 2))));
}

TEST(filter, fl05_unknown_field_strict_and_dynamic) {
    auto strict = small_meta_flat(20, true);
    auto dynamic = small_meta_flat(20, false);
    std::vector<float> q{0};
    CHECK_THROWS_AS(std::invalid_argument, strict->search(q, 5, with_filter(Filter::eq("colour", "red"))));
    CHECK(dynamic->search(q, 5, with_filter(Filter::eq("colour", "red"))).empty());
    CHECK(dynamic->search(q, 5, with_filter(!Filter::exists("colour"))).size() == 5);
}

TEST(filter, fl06_unknown_string_matches_nothing) {
    auto f = small_meta_flat(50);
    CHECK(matching_ids(*f, Filter::eq("category", "nonexistent")).empty());
    CHECK(matching_ids(*f, Filter::ne("category", "nonexistent")).size() == 50);  // every vector has a category
    CHECK(matching_ids(*f, Filter::has_tag("tags", "nonexistent")).empty());
}

TEST(filter, fl07_missing_field_semantics) {
    FlatIndex f(1, Metric::L2);
    f.add(1, std::vector<float>{0}, Metadata().set("category", "news"));
    f.add(2, std::vector<float>{1}, Metadata().set("category", "tech"));
    f.add(3, std::vector<float>{2});  // no category
    CHECK(matching_ids(f, Filter::ne("category", "news")) == std::vector<std::uint64_t>{2});   // ne skips missing
    CHECK(matching_ids(f, !Filter::eq("category", "news")) == std::vector<std::uint64_t>({2, 3}));  // ! includes it
    CHECK(matching_ids(f, !Filter::exists("category")) == std::vector<std::uint64_t>{3});
}

TEST(filter, fl08_empty_and_inverted_ranges) {
    auto f = small_meta_flat(50);
    CHECK(matching_ids(*f, Filter::in("category", std::vector<std::string>{})).empty());
    CHECK(matching_ids(*f, Filter::between("year", 2010, 2005)).empty());
    CHECK_THROWS_AS(std::invalid_argument, Filter::eq("price", double(kNaN)));
    CHECK_THROWS_AS(std::invalid_argument, Filter::between("price", 0.0, double(kNaN)));
    CHECK(matching_ids(*f, Filter::lt("price", double(kInf))) == reference_ids(50, Filter::exists("price")));
}

TEST(filter, fl09_exact_integer_float_comparison) {
    FlatIndex f(1, Metric::L2);
    const std::int64_t big = (std::int64_t(1) << 53) + 1;  // not representable as a double
    f.add(1, std::vector<float>{0}, Metadata().set("n", big));
    f.add(2, std::vector<float>{1}, Metadata().set("x", 2.5));
    CHECK(matching_ids(f, Filter::gt("n", double(std::int64_t(1) << 53))).size() == 1);  // exact, not rounded
    CHECK(matching_ids(f, Filter::eq("n", double(std::int64_t(1) << 53))).empty());
    CHECK(matching_ids(f, Filter::lt("x", 3)).size() == 1 && matching_ids(f, Filter::gt("x", 2)).size() == 1);
    CHECK(matching_ids(f, Filter::eq("x", 2)).empty());
    CHECK(matching_ids(f, Filter::lt("n", 1e300)).size() == 1);  // beyond the int64 range
}

TEST(filter, fl10_filter_reusable_across_queries_and_indexes) {
    const Filter flt = Filter::eq("category", "news") && Filter::ge("year", 2010);
    auto a = small_meta_flat(100, true);
    auto b = small_meta_flat(200, false);
    CHECK(matching_ids(*a, flt) == reference_ids(100, flt));
    CHECK(matching_ids(*b, flt) == reference_ids(200, flt));
    CHECK(matching_ids(*a, flt) == reference_ids(100, flt));  // reused again
    FlatIndex other(1, Metric::L2, Schema::strict({{"category", FieldType::Int}}));  // same name, other type
    other.add(1, std::vector<float>{0}, Metadata().set("category", 5));
    CHECK_THROWS_AS(std::invalid_argument, other.search(std::vector<float>{0}, 1, with_filter(flt)));
}

TEST(filter, fl20_flat_filtered_exact) {
    auto data = random_vectors(400, 8, 311);
    auto queries = random_vectors(10, 8, 312);
    std::mt19937 rng(313);
    for (Metric m : kMetrics) {
        FlatIndex f(8, m, Schema::strict(search_fields()));
        for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i], meta_for(i));
        for (int t = 0; t < 10; ++t) {
            const Filter flt = random_filter(rng, 2);
            std::vector<bool> excluded(data.size());
            for (std::size_t i = 0; i < data.size(); ++i) excluded[i] = !ref_eval(flt.root(), meta_for(i));
            for (const auto& q : queries)
                CHECK(same_results(tie_sorted(f.search(q, 15, with_filter(flt))), tie_sorted(reference_search(data, excluded, q, m, 15, 0))));
        }
    }
}

TEST(filter, fl21_fewer_matches_than_k) {
    auto f = small_meta_flat(100);
    const auto r = f->search(std::vector<float>{0}, 50, with_filter(Filter::has_all_tags("tags", {"a", "b", "c"})));
    CHECK(r.size() == reference_ids(100, Filter::has_all_tags("tags", {"a", "b", "c"})).size() && r.size() < 50);
}

TEST(filter, fl22_no_matches) {
    auto f = small_meta_flat(100);
    CHECK(f->search(std::vector<float>{0}, 10, with_filter(Filter::gt("year", 3000))).empty());
}

TEST(filter, fl23_match_everything_equals_unfiltered) {
    auto f = small_meta_flat(100);
    CHECK(same_results(f->search(std::vector<float>{3}, 20, with_filter(Filter::exists("category"))),
                       f->search(std::vector<float>{3}, 20)));
    CHECK(same_results(f->search(std::vector<float>{3}, 20, with_filter(Filter::all())), f->search(std::vector<float>{3}, 20)));
}

TEST(filter, fl24_filters_with_removals) {
    auto f = small_meta_flat(200);
    for (std::uint64_t i = 0; i < 200; i += 4) f->remove(i);
    const Filter flt = Filter::eq("category", "news");
    std::vector<std::uint64_t> expected;
    for (std::uint64_t i : reference_ids(200, flt))
        if (i % 4 != 0) expected.push_back(i);
    CHECK(matching_ids(*f, flt) == expected);
}

TEST(filter, fl30_hnsw_never_violates_filter) {
    const MetaFixture& fx = meta_fixture();
    std::mt19937 rng(314);
    bool ok = true;
    for (int t = 0; t < 1000; ++t) {
        const Filter flt = random_filter(rng, 3);
        for (const auto& r : fx.hnsw->search(fx.queries[std::size_t(t) % fx.queries.size()], 10, 64, with_filter(flt, Strategy::ForceGraph)))
            ok = ok && ref_eval(flt.root(), meta_for(r.id));
    }
    CHECK(ok);
}

TEST(filter, fl31_hnsw_recall_by_selectivity) {
    const MetaFixture& fx = meta_fixture();
    for (int pct : {50, 20, 10, 5}) {
        const double r = filtered_recall(*fx.hnsw, *fx.flat, fx.queries, 10, 64,
                                         with_filter(Filter::lt("bucket", pct), Strategy::ForceGraph));
        CHECK(r >= 0.90);
    }
}

TEST(filter, fl32_hnsw_match_everything_equals_unfiltered) {
    const MetaFixture& fx = meta_fixture();
    bool same = true;
    for (std::size_t i = 0; i < 10; ++i)
        same = same && same_results(fx.hnsw->search(fx.queries[i], 10, 64, with_filter(Filter::exists("category"), Strategy::ForceGraph)),
                                    fx.hnsw->search(fx.queries[i], 10, 64));
    CHECK(same);
}

TEST(filter, fl33_hnsw_match_nothing) {
    const MetaFixture& fx = meta_fixture();
    CHECK(fx.hnsw->search(fx.queries[0], 10, 64, with_filter(Filter::gt("year", 3000), Strategy::ForceGraph)).empty());
    CHECK(fx.hnsw->search(fx.queries[0], 10, 64, with_filter(Filter::gt("year", 3000))).empty());
}

TEST(filter, fl34_hnsw_fewer_matches_than_k) {
    const MetaFixture& fx = meta_fixture();
    const Filter flt = Filter::eq("bucket", 7) && Filter::eq("category", "food");  // a handful of vectors
    const auto expected = fx.flat->search(fx.queries[0], 100, with_filter(flt));
    const auto got = fx.hnsw->search(fx.queries[0], 100, 64, with_filter(flt, Strategy::ForceGraph));
    CHECK(got.size() == expected.size() && expected.size() < 100);
}

TEST(filter, fl35_clustered_versus_scattered_matches) {
    auto [data, label] = clustered_labeled(2000, 16, 8, 315);
    auto queries = clustered(30, 16, 8, 316);
    HnswIndex h(16, Metric::L2);
    FlatIndex f(16, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) {
        Metadata md = Metadata().set("cluster", std::int64_t(label[i])).set("scatter", std::int64_t(i % 8));
        h.add(i, data[i], md);
        f.add(i, data[i], md);
    }
    CHECK(filtered_recall(h, f, queries, 10, 64, with_filter(Filter::eq("cluster", 3), Strategy::ForceGraph)) >= 0.85);
    CHECK(filtered_recall(h, f, queries, 10, 64, with_filter(Filter::eq("scatter", 3), Strategy::ForceGraph)) >= 0.90);
}

TEST(filter, fl36_filters_with_removal_and_reuse) {
    auto data = clustered(1000, 8, 6, 317);
    auto queries = clustered(20, 8, 6, 318);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) {
        h.add(i, data[i], meta_for(i));
        f.add(i, data[i], meta_for(i));
    }
    for (std::uint64_t i = 0; i < 1000; i += 3) {
        h.remove(i);
        f.remove(i);
    }
    for (std::uint64_t i = 0; i < 1000; i += 6) {  // reuse slots with new metadata
        h.add(5000 + i, data[i], meta_for(i + 1));
        f.add(5000 + i, data[i], meta_for(i + 1));
    }
    const SearchOptions o = with_filter(Filter::eq("category", "tech") || Filter::has_tag("tags", "c"), Strategy::ForceGraph);
    CHECK(filtered_recall(h, f, queries, 10, 64, o) >= 0.90);
    for (const auto& q : queries)
        for (const auto& r : h.search(q, 10, 64, o)) CHECK(h.contains(r.id) && ref_eval(o.filter->root(), *h.get_metadata(r.id)));
}

TEST(filter, fl37_entry_point_fails_filter) {
    auto data = clustered(500, 8, 4, 319);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i], Metadata().set("ok", true));
    const std::uint64_t entry_id = h.storage().ids().external(h.entry_point());
    h.set_metadata(entry_id, Metadata().set("ok", false));
    const auto r = h.search(data[0], 10, 64, with_filter(Filter::eq("ok", true), Strategy::ForceGraph));
    CHECK(r.size() == 10);
    for (const auto& x : r) CHECK(x.id != entry_id);
}

TEST(filter, fl40_predicate_alone) {
    const MetaFixture& fx = meta_fixture();
    SearchOptions o;
    o.predicate = [](std::uint64_t id) { return id % 3 == 0; };
    for (const auto& q : fx.queries) {
        const auto got = fx.flat->search(q, 10, o);
        for (const auto& r : got) CHECK(r.id % 3 == 0);
        CHECK(got.size() == 10);
    }
    o.strategy = Strategy::ForceGraph;
    CHECK(filtered_recall(*fx.hnsw, *fx.flat, fx.queries, 10, 64, o) >= 0.90);
}

TEST(filter, fl41_predicate_and_filter_both_apply) {
    const MetaFixture& fx = meta_fixture();
    std::atomic<std::size_t> calls{0};
    SearchOptions o = with_filter(Filter::eq("category", "news"));
    o.predicate = [&](std::uint64_t id) {
        ++calls;
        return id % 2 == 0;
    };
    const auto got = fx.flat->search(fx.queries[0], 20, o);
    for (const auto& r : got) CHECK(r.id % 2 == 0 && r.id % 5 == 0);  // news = id % 5 == 0
    CHECK(calls.load() < fx.data.size());  // only called for vectors that passed the filter
}

TEST(filter, fl42_throwing_predicate) {
    const MetaFixture& fx = meta_fixture();
    SearchOptions o;
    o.predicate = [](std::uint64_t id) -> bool {
        if (id == 7) throw std::runtime_error("permission service down");
        return true;
    };
    CHECK_THROWS_AS(std::runtime_error, fx.flat->search(fx.queries[0], 10, o));
    o.strategy = Strategy::ForceExact;
    CHECK_THROWS_AS(std::runtime_error, fx.hnsw->search(fx.queries[0], 10, 64, o));
    CHECK(fx.hnsw->search(fx.queries[0], 10).size() == 10);  // still usable
}

TEST(filter, fl43_constant_predicates) {
    const MetaFixture& fx = meta_fixture();
    SearchOptions none, all;
    none.predicate = [](std::uint64_t) { return false; };
    all.predicate = [](std::uint64_t) { return true; };
    CHECK(fx.hnsw->search(fx.queries[0], 10, 64, none).empty() && fx.flat->search(fx.queries[0], 10, none).empty());
    CHECK(same_results(tie_sorted(fx.flat->search(fx.queries[0], 10, all)), tie_sorted(fx.flat->search(fx.queries[0], 10))));
}

TEST(filter, fl44_predicate_called_concurrently) {
    const MetaFixture& fx = meta_fixture();
    std::atomic<std::size_t> calls{0};
    SearchOptions o;
    o.predicate = [&](std::uint64_t id) {
        calls.fetch_add(1, std::memory_order_relaxed);
        return id % 4 != 0;
    };
    const auto buffer = flatten(fx.queries);
    const auto batch = fx.hnsw->search_batch(buffer, 10, 64, 8, o);
    bool ok = true;
    for (std::size_t i = 0; i < batch.size(); ++i) ok = ok && same_results(batch[i], fx.hnsw->search(fx.queries[i], 10, 64, o));
    CHECK(ok && calls.load() > 0);
}

TEST(filter, fl45_predicate_sees_live_user_ids) {
    HnswIndex h(2, Metric::L2);
    for (std::uint64_t i = 0; i < 300; ++i) h.add(1'000'000 + i, std::vector<float>{float(i), 0});
    for (std::uint64_t i = 0; i < 300; i += 2) h.remove(1'000'000 + i);
    bool only_live = true;
    SearchOptions o;
    o.predicate = [&](std::uint64_t id) {
        only_live = only_live && id >= 1'000'000 && h.contains(id);
        return true;
    };
    o.strategy = Strategy::ForceExact;
    h.search(std::vector<float>{5, 0}, 10, 64, o);
    o.strategy = Strategy::ForceGraph;
    h.search(std::vector<float>{5, 0}, 10, 64, o);
    CHECK(only_live);
}

TEST(filter, fl50_oom_filtered_search) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    const MetaFixture& fx = meta_fixture();
    const SearchOptions o = with_filter(Filter::in("category", {"news", "tech"}) && !Filter::has_tag("tags", "c"));
    const Results before = fx.hnsw->search(fx.queries[0], 10, 64, o);
    Results got;
    const long points = sweep_allocation_failures([&] { got = fx.hnsw->search(fx.queries[0], 10, 64, o); },
                                                  [&] { CHECK(same_results(fx.hnsw->search(fx.queries[0], 10, 64, o), before)); });
    CHECK(points > 0 && same_results(got, before));
}

// ===========================================================================
// Added by the second coverage audit (beyond the test plan)
// ===========================================================================

TEST(filter, fl70_geo_filters) {
    // geo_radius and geo_box against an independent brute-force reference: random points
    // plus the poles, the antimeridian, the equator; zero and planet-wide radii; boxes
    // across 180; integer fields, missing and out-of-range coordinates; refusals; and
    // filtered searches (exact search equal to the brute-force nearest matches).
    const double R = 6371008.8, rad = 3.14159265358979323846 / 180.0;
    auto haversine = [&](double la1, double lo1, double la2, double lo2) {  // written independently of the library's
        const double h = std::pow(std::sin((la2 - la1) * rad / 2), 2) + std::cos(la1 * rad) * std::cos(la2 * rad) * std::pow(std::sin((lo2 - lo1) * rad / 2), 2);
        return 2 * R * std::asin(std::min(1.0, std::sqrt(h)));
    };
    std::mt19937 rng(70);
    std::uniform_real_distribution<double> ulat(-90, 90), ulon(-180, 180);
    std::vector<std::pair<double, double>> pts;
    for (int i = 0; i < 3000; ++i) pts.push_back({ulat(rng), ulon(rng)});
    for (const auto& p : std::vector<std::pair<double, double>>{{90, 0}, {-90, 45}, {0, 180}, {0, -180}, {10, 179.999}, {10, -179.999}, {0, 0}, {51.4779, -0.0015}})
        pts.push_back(p);
    FlatIndex f(2, Metric::L2);
    for (std::uint64_t i = 0; i < pts.size(); ++i)
        f.add(i, std::vector<float>{float(pts[i].first), float(pts[i].second)}, Metadata().set("lat", pts[i].first).set("lon", pts[i].second));
    f.add(90000, std::vector<float>{0, 0}, Metadata().set("lat", 1.0));                       // no longitude: never matches
    f.add(90001, std::vector<float>{0, 0}, Metadata().set("lat", 95.0).set("lon", 0.0));      // not a place: never matches
    auto expect = [&](const std::function<bool(double, double)>& in) {
        std::size_t n = 0;
        for (const auto& [la, lo] : pts) n += in(la, lo);
        return n;
    };
    std::size_t checked = 0;
    for (const auto& t : std::vector<std::tuple<double, double, double>>{
             {0, 0, 1000e3}, {89.9, 10, 500e3}, {-60, 179.5, 2000e3}, {0, -180, 800e3}, {51.4779, -0.0015, 0}, {12, 34, 2.1e7}, {-33.9, 151.2, 5e6}}) {
        // Plain variables, not structured bindings: Clang before 16 cannot capture those.
        const double clat = std::get<0>(t), clon = std::get<1>(t), meters = std::get<2>(t);
        const auto in = [&](double la, double lo) { return haversine(clat, clon, la, lo) <= meters; };
        CHECK(f.count_where(Filter::geo_radius("lat", "lon", clat, clon, meters)) == expect(in));
        ++checked;
    }
    for (const auto& t : std::vector<std::tuple<double, double, double, double>>{
             {-10, -20, 10, 20}, {40, 170, 70, -170}, {-90, -180, 90, 180}, {0, 0, 0, 0}, {-30, 179.999, 30, -179.999}}) {
        const double s = std::get<0>(t), w = std::get<1>(t), n = std::get<2>(t), e = std::get<3>(t);
        const auto in = [&](double la, double lo) { return la >= s && la <= n && (w <= e ? (lo >= w && lo <= e) : (lo >= w || lo <= e)); };
        CHECK(f.count_where(Filter::geo_box("lat", "lon", s, w, n, e)) == expect(in));
        ++checked;
    }
    CHECK(checked == 12 && f.count_where(Filter::geo_radius("lat", "lon", 12, 34, 2.1e7)) == pts.size());  // planet-wide: all places
    // Exact filtered search: the nearest matches by vector, as brute force over the matching points.
    const Filter near_london = Filter::geo_radius("lat", "lon", 51.5, -0.1, 3000e3);
    SearchOptions o;
    o.filter = near_london;
    const std::vector<float> q{48.0f, 2.0f};
    std::vector<std::pair<float, std::uint64_t>> ref;
    for (std::uint64_t i = 0; i < pts.size(); ++i)
        if (haversine(51.5, -0.1, pts[i].first, pts[i].second) <= 3000e3) {
            const float dx = float(pts[i].first) - q[0], dy = float(pts[i].second) - q[1];
            ref.push_back({dx * dx + dy * dy, i});
        }
    std::sort(ref.begin(), ref.end());
    const auto got = f.search(q, 5, o);
    bool same = got.size() == 5;
    for (std::size_t i = 0; same && i < 5; ++i) same = got[i].id == ref[i].second;
    CHECK(same);
    HnswIndex h(2, Metric::L2);
    for (std::uint64_t i = 0; i < pts.size(); ++i)
        h.add(i, std::vector<float>{float(pts[i].first), float(pts[i].second)}, Metadata().set("lat", pts[i].first).set("lon", pts[i].second));
    bool inside = true;
    for (const auto& r : h.search(q, 10, 64, o)) inside = inside && haversine(51.5, -0.1, pts[r.id].first, pts[r.id].second) <= 3000e3;
    CHECK(inside);
    // Integer coordinate fields work; a dynamic schema's unknown field matches nothing.
    FlatIndex ints(1, Metric::L2);
    ints.add(1, std::vector<float>{0}, Metadata().set("la", std::int64_t(10)).set("lo", std::int64_t(20)));
    CHECK(ints.count_where(Filter::geo_box("la", "lo", 0, 0, 20, 30)) == 1 && ints.count_where(Filter::geo_radius("la", "nope", 10, 20, 1)) == 0);
    // Refusals: centers and boxes out of range, bad radii, empty names, non-numeric fields, strict unknown fields.
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_radius("a", "b", 91, 0, 1));
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_radius("a", "b", 0, -181, 1));
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_radius("a", "b", 0, 0, -1));
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_radius("a", "b", 0, 0, std::numeric_limits<double>::infinity()));
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_radius("a", "b", std::numeric_limits<double>::quiet_NaN(), 0, 1));
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_box("a", "b", 10, 0, 5, 1));  // south above north
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_box("", "b", 0, 0, 1, 1));
    FlatIndex words(1, Metric::L2);
    words.add(1, std::vector<float>{0}, Metadata().set("lat", "north").set("lon", 2.0));
    CHECK_THROWS_AS(std::invalid_argument, (void)words.count_where(Filter::geo_radius("lat", "lon", 0, 0, 1)));
    FlatIndex strict(1, Metric::L2, Schema::strict({FieldSpec{"lat", FieldType::Float}}));
    CHECK_THROWS_AS(std::invalid_argument, (void)strict.count_where(Filter::geo_radius("lat", "lon", 0, 0, 1)));
}

TEST(filter, fl71_columnar_evaluation_equals_row_by_row) {
    // matches_all (a node at a time over its column) against matches (a row at a time over
    // the tree), on every row, for every node kind: the column loops (integer, float,
    // keyword, boolean, exists), the row-by-row fallback (ranges, lists, tags, geo, mixed
    // number types), nested and/or/not, rows missing fields, and rows beyond the columns.
    MetadataStore m(Schema::dynamic());
    std::mt19937 rng(71);
    for (NodeId r = 0; r < 700; ++r) {
        Metadata md;
        if (rng() % 5) md.set("i", std::int64_t(rng() % 40) - 20);
        if (rng() % 4) md.set("f", double(rng() % 1000) / 10.0 - 50.0);
        if (rng() % 3) md.set("k", "k" + std::to_string(rng() % 6));
        if (rng() % 3) md.set("b", rng() % 2 == 0);
        if (rng() % 2) md.set_tags("t", {"t" + std::to_string(rng() % 4), "t" + std::to_string(rng() % 4)});
        if (rng() % 3) md.set("lat", double(rng() % 180) - 90.0).set("lon", double(rng() % 360) - 180.0);
        m.write(r, md);
    }
    m.index_field("k");
    const std::vector<Filter> filters{
        Filter::all(), !Filter::all(), Filter::exists("i"), Filter::exists("never"),
        Filter::eq("i", 3), Filter::ne("i", 3), Filter::lt("i", -5), Filter::le("i", 0), Filter::gt("i", 10), Filter::ge("i", 19),
        Filter::eq("f", 2.5), Filter::lt("f", 0.0), Filter::ge("f", 49.9), Filter::ne("f", -50.0),
        Filter::lt("i", 2.5), Filter::ge("f", std::int64_t(10)),                       // mixed number types: the fallback
        Filter::eq("k", "k2"), Filter::ne("k", "k2"), Filter::eq("k", "absent"),
        Filter::eq("b", true), Filter::ne("b", true),
        Filter::between("i", -3, 7), Filter::in("i", {Value::of_int(1), Value::of_int(5)}), Filter::in("k", {"k1", "k3", "absent"}),
        Filter::has_tag("t", "t1"), Filter::has_any_tag("t", {"t0", "t3"}), Filter::has_all_tags("t", {"t0", "t1"}),
        Filter::geo_radius("lat", "lon", 0, 0, 5e6), Filter::geo_box("lat", "lon", -30, 150, 30, -150),
        Filter::eq("i", 3) || (Filter::lt("f", 0.0) && !Filter::eq("k", "k1")),
        !(Filter::exists("b") && Filter::eq("b", false)) && (Filter::has_tag("t", "t2") || Filter::gt("i", 0)),
        (Filter::eq("k", "k0") || Filter::eq("k", "k5")) && (Filter::ge("f", 0.0) || !Filter::exists("f")) && !Filter::eq("i", 0)};
    std::size_t compared = 0, differing = 0;
    for (const Filter& f : filters) {
        const CompiledFilter c(f, m);
        for (const NodeId rows : {NodeId(0), NodeId(1), NodeId(700), NodeId(950)}) {  // 950: beyond the columns
            std::vector<std::uint8_t> all;
            c.matches_all(rows, all);
            if (all.size() != rows) ++differing;
            for (NodeId r = 0; r < rows && r < all.size(); ++r) {
                ++compared;
                differing += (all[r] != 0) != c.matches(r);
            }
        }
    }
    CHECK(differing == 0 && compared == filters.size() * (1 + 700 + 950));
}

TEST(filter, fl73_geo_limits_and_scans_under_deadlines) {
    // Stored coordinates below the limits never match; an exhaustive filtered scan (flat
    // index) under a deadline already passed stops cleanly with what it has.
    FlatIndex f(1, Metric::L2);
    f.add(1, std::vector<float>{0}, Metadata().set("lat", -95.0).set("lon", 0.0));
    f.add(2, std::vector<float>{0}, Metadata().set("lat", 0.0).set("lon", -200.0));
    f.add(3, std::vector<float>{0}, Metadata().set("lat", 0.0).set("lon", 0.0));
    CHECK(f.count_where(Filter::geo_box("lat", "lon", -90, -180, 90, 180)) == 1);
    FlatIndex big(2, Metric::L2);
    for (std::uint64_t i = 0; i < 5000; ++i) big.add(i, std::vector<float>{float(i), 1}, Metadata().set("g", std::int64_t(i % 50)));
    SearchStats stats;
    SearchOptions o;
    o.filter = Filter::eq("g", std::int64_t(7));
    o.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    o.stats = &stats;
    const auto hits = big.search(std::vector<float>{0, 1}, 5, o);
    bool inside = hits.size() <= 5;
    for (const auto& h : hits) inside = inside && h.id % 50 == 7;
    CHECK(inside && stats.stopped_early);
}

TEST(filter, fl60_compile_errors_for_every_type) {
    auto f = small_meta_flat(10);
    const std::vector<float> q{0};
    for (const Filter& bad : {Filter::eq("tags", "a"), Filter::in("in_stock", {"yes"}), Filter::in("year", {"x"}),
                              Filter::in("category", {1, 2}), Filter::has_all_tags("category", {"a"}),
                              Filter::between("year", "a", 3), Filter::between("year", 1, "b"), Filter::lt("in_stock", true),
                              Filter::ne("category", 3), Filter::exists("unknown_field"), Filter::in("price", {true})})
        CHECK_THROWS_AS(std::invalid_argument, f->search(q, 1, with_filter(bad)));
}

TEST(filter, fl61_constant_folding) {
    auto f = small_meta_flat(50, false);  // dynamic: unknown fields match nothing
    const Filter unknown = Filter::eq("missing", 1), news = Filter::eq("category", "news");
    CHECK(matching_ids(*f, !Filter::all()).empty());
    CHECK(matching_ids(*f, !!Filter::all()).size() == 50);
    CHECK(matching_ids(*f, !unknown).size() == 50);
    CHECK(matching_ids(*f, unknown && news).empty() && matching_ids(*f, news && unknown).empty());
    CHECK(matching_ids(*f, unknown || news) == reference_ids(50, news));
    CHECK(matching_ids(*f, news || unknown) == reference_ids(50, news));
    CHECK(matching_ids(*f, unknown || unknown).empty());
    CHECK(matching_ids(*f, !(unknown || unknown)).size() == 50);
}

TEST(filter, fl62_number_comparison_edges) {
    FlatIndex f(1, Metric::L2);
    const std::int64_t lo = std::numeric_limits<std::int64_t>::min();
    f.add(1, std::vector<float>{0}, Metadata().set("n", std::int64_t(5)));
    f.add(2, std::vector<float>{1}, Metadata().set("n", std::int64_t(-5)));
    f.add(3, std::vector<float>{2}, Metadata().set("n", lo));
    f.add(4, std::vector<float>{3}, Metadata().set("x", -2.5));
    using V = std::vector<std::uint64_t>;
    CHECK(matching_ids(f, Filter::lt("n", 9.3e18)) == V({1, 2, 3}));       // beyond 2^63: every int is below
    CHECK(matching_ids(f, Filter::gt("n", -9.3e18)) == V({1, 2, 3}));      // beyond -2^63: every int is above
    CHECK(matching_ids(f, Filter::lt("n", 5.5)) == V({1, 2, 3}));          // positive fraction
    CHECK(matching_ids(f, Filter::gt("n", 4.5)) == V({1}));
    CHECK(matching_ids(f, Filter::gt("n", -5.5)) == V({1, 2}));            // negative fraction
    CHECK(matching_ids(f, Filter::lt("n", -4.5)) == V({2, 3}));
    CHECK(matching_ids(f, Filter::eq("n", 5.0)) == V({1}));                // equal, no fraction
    CHECK(matching_ids(f, Filter::eq("n", -9223372036854775808.0)) == V({3}));
    CHECK(matching_ids(f, Filter::gt("x", -3)) == V({4}) && matching_ids(f, Filter::lt("x", -2)) == V({4}));
    CHECK(matching_ids(f, Filter::in("n", {5.0, 7.5})) == V({1}));         // floats against an int field
    CHECK(matching_ids(f, Filter::in("x", {-3, -2})).empty());             // ints against a float field
    CHECK(matching_ids(f, Filter::between("x", -3, -2.0)) == V({4}));     // mixed bounds
    CHECK(matching_ids(f, Filter::between("n", 6, 5.5)).empty());          // low above high (mixed types)
}

TEST(filter, fl63_membership_and_tag_variants) {
    auto f = small_meta_flat(60);
    CHECK(matching_ids(*f, Filter::in("in_stock", {true})) == reference_ids(60, Filter::eq("in_stock", true)));
    CHECK(matching_ids(*f, Filter::in("in_stock", {false})) == reference_ids(60, Filter::eq("in_stock", false)));
    CHECK(matching_ids(*f, Filter::in("in_stock", {true, false})) == reference_ids(60, Filter::exists("in_stock")));
    CHECK(matching_ids(*f, Filter::in("category", {"news", "news", "nope"})) == reference_ids(60, Filter::eq("category", "news")));
    CHECK(matching_ids(*f, Filter::in("category", {"nope"})).empty());
    CHECK(matching_ids(*f, Filter::has_all_tags("tags", {})) == reference_ids(60, Filter::exists("tags")));
    CHECK(matching_ids(*f, Filter::has_all_tags("tags", {"a", "zz"})).empty());
    CHECK(matching_ids(*f, Filter::has_any_tag("tags", {"zz", "yy"})).empty());
    CHECK(matching_ids(*f, Filter::has_any_tag("tags", {"a", "a"})) == reference_ids(60, Filter::has_tag("tags", "a")));
}

TEST(filter, fl64_options_variants) {
    // Filter::all() given explicitly, planner settings on Flat, statistics from range search.
    const MetaFixture& fx = meta_fixture();
    SearchOptions all = with_filter(Filter::all());
    all.planner = PlannerParams{};
    CHECK(same_results(fx.hnsw->search(fx.queries[0], 10, 64, all), fx.hnsw->search(fx.queries[0], 10, 64)));
    CHECK(same_results(fx.flat->search(fx.queries[0], 10, all), fx.flat->search(fx.queries[0], 10)));
    CHECK(fx.hnsw->search_batch(flatten(Vectors(fx.queries.begin(), fx.queries.begin() + 2)), 5, 64, 2, all).size() == 2);
    SearchStats hs, fs;
    SearchOptions o;
    o.stats = &hs;
    o.strategy = Strategy::ForceGraph;
    fx.hnsw->search_range(fx.queries[0], 2.0f, kNoLimit, o);
    CHECK(hs.strategy == Strategy::ForceGraph && hs.reason == PlanReason::Forced);
    o.stats = &fs;
    fx.flat->search_range(fx.queries[0], 2.0f, kNoLimit, o);
    CHECK(fs.reason == PlanReason::FlatIndex && fs.distance_computations == 3000);
    SearchOptions exact = with_filter(Filter::lt("bucket", 10), Strategy::ForceExact);
    const auto r = fx.hnsw->search_range(fx.queries[0], 4.0f, kNoLimit, exact);
    for (const auto& x : r) CHECK(x.id % 100 < 10);
    CHECK(!fx.flat->set_metadata(999999, Metadata().set("year", 1)));
}

TEST(filter, fl72_geo_edges_found_by_coverage) {
    // A longitude out of range alone, an empty longitude field name, a longitude field
    // that is not numeric, and a stored longitude out of range with a valid latitude.
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_radius("lat", "lon", 0, 181, 1));
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_box("lat", "lon", 0, 0, 1, -180.5));
    CHECK_THROWS_AS(std::invalid_argument, (void)Filter::geo_radius("lat", "", 0, 0, 1));
    FlatIndex f(1, Metric::L2);
    f.add(1, std::vector<float>{0}, Metadata().set("lat", 10.0).set("lon", 200.0));  // no such longitude: never a place
    f.add(2, std::vector<float>{0}, Metadata().set("lat", 10.0).set("lon", 20.0).set("name", "x"));
    CHECK(f.count_where(Filter::geo_box("lat", "lon", -90, -180, 90, 180)) == 1);
    CHECK_THROWS_AS(std::invalid_argument, (void)f.count_where(Filter::geo_radius("lat", "name", 0, 0, 1)));
}
