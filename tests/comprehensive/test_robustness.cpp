/**
 * @file test_robustness.cpp
 * @brief Tests of the group "robustness" (run: test_comprehensive --group robustness).
 */
#include "helpers.h"

// ===========================================================================
// Robustness: numeric extremes
// ===========================================================================

TEST(robustness, ip_overflow_flat_has_no_nan) {
    // Finite but huge values: an inner product can overflow to +inf and -inf,
    // whose sum is NaN. Such a pair must sort last instead of breaking the order.
    FlatIndex f(2, Metric::InnerProduct);
    f.add(1, std::vector<float>{1, 1});
    f.add(2, std::vector<float>{3e38f, -3e38f});  // with the query: +inf + -inf = NaN
    f.add(3, std::vector<float>{2, 2});
    auto r = f.search(std::vector<float>{3e38f, 3e38f}, 3);
    REQUIRE(r.size() == 3);
    for (const auto& x : r) CHECK(!std::isnan(x.distance));
    CHECK(r[2].id == 2 && std::isinf(r[2].distance) && r[2].distance > 0);
    check_results(f, r);
}

TEST(robustness, ip_overflow_hnsw_has_no_nan) {
    HnswIndex h(2, Metric::InnerProduct);
    auto data = random_vectors(200, 2, 81);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 20; ++i)
        h.add(1000 + i, std::vector<float>{3e38f, (i % 2 ? 1.0f : -1.0f) * 3e38f});
    for (float s : {1.0f, -1.0f}) {
        auto r = h.search(std::vector<float>{3e38f, s * 3e38f}, 30, 100);
        bool no_nan = true;
        for (const auto& x : r) no_nan = no_nan && !std::isnan(x.distance);
        CHECK(no_nan);
        check_results(h, r);
    }
    check_graph(h, 0.90);
}

TEST(robustness, l2_overflow_sorted_as_infinity) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{-3e38f, 0});
    f.add(2, std::vector<float>{3e38f, 1});  // close to the query: distance 1
    f.add(3, std::vector<float>{-3e38f, 1});
    auto r = f.search(std::vector<float>{3e38f, 0}, 3);
    REQUIRE(r.size() == 3);
    CHECK(r[0].id == 2 && r[0].distance == 1.0f);
    CHECK(r[1].id == 1 && std::isinf(r[1].distance));  // infinities tie: insertion order
    CHECK(r[2].id == 3 && std::isinf(r[2].distance));
}

TEST(robustness, cosine_huge_values) {
    FlatIndex f(3, Metric::Cosine);
    HnswIndex h(3, Metric::Cosine);
    f.add(1, std::vector<float>{1e30f, 1e30f, 0});
    f.add(2, std::vector<float>{0, 1e30f, 1e30f});
    h.add(1, std::vector<float>{1e30f, 1e30f, 0});
    h.add(2, std::vector<float>{0, 1e30f, 1e30f});
    for (const Results& r : {f.search(std::vector<float>{2, 2, 0}, 2), h.search(std::vector<float>{2, 2, 0}, 2)}) {
        REQUIRE(r.size() == 2);
        CHECK(r[0].id == 1 && std::fabs(r[0].distance) < 1e-6f);
        CHECK(std::fabs(r[1].distance - 0.5f) < 1e-6f);  // 60 degrees apart
    }
}

TEST(robustness, tiny_values_all_metrics) {
    const float t = std::numeric_limits<float>::denorm_min();
    for (Metric m : kMetrics) {
        FlatIndex f(2, m);
        HnswIndex h(2, m);
        for (std::uint64_t i = 0; i < 20; ++i) {
            std::vector<float> v{t * float(i), t};
            f.add(i, v);
            h.add(i, v);
        }
        for (const Results& r : {f.search(std::vector<float>{t, t}, 5), h.search(std::vector<float>{t, t}, 5)}) {
            CHECK(r.size() == 5);
            bool finite = true;
            for (const auto& x : r) finite = finite && std::isfinite(x.distance);
            CHECK(finite);
        }
    }
}

TEST(robustness, negative_zero_equals_zero) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0.0f, 0.0f});
    f.add(2, std::vector<float>{-0.0f, -0.0f});
    auto r = f.search(std::vector<float>{0.0f, -0.0f}, 2);
    REQUIRE(r.size() == 2);
    CHECK(r[0].distance == 0.0f && r[1].distance == 0.0f);
}

TEST(robustness, ordered_distance_helper) {
    CHECK(std::isinf(ordered_distance(kNaN)) && ordered_distance(kNaN) > 0);
    CHECK(ordered_distance(1.5f) == 1.5f);
    CHECK(ordered_distance(-kInf) == -kInf && ordered_distance(kInf) == kInf);
}

TEST(robustness, max_level_stays_reasonable) {
    HnswIndex h(8, Metric::L2, HnswParams{16, 16, 11, true, {}});
    auto data = random_vectors(5000, 8, 82);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    CHECK(h.max_level() >= 1 && h.max_level() <= 8);  // expected about log16(5000) = 3
}

// ===========================================================================
// Robustness: running out of memory
// ===========================================================================

TEST(robustness, oom_hook_works) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    // Direct calls: a compiler may remove a new-expression whose result is unused.
    auto allocate = [] { ::operator delete(::operator new(16)); };
    alloc_hook::fail_after(0);
    CHECK_THROWS_AS(std::bad_alloc, allocate());
    CHECK(alloc_hook::fired);
    CHECK_NOTHROW(allocate());  // fails only once
    alloc_hook::fail_after(2);
    allocate();
    allocate();
    CHECK_THROWS_AS(std::bad_alloc, allocate());
    alloc_hook::disarm();
}

TEST(robustness, oom_id_map_add_all_or_nothing) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    // Sweep every add from 0 to 300 entries, so failures also hit the moments
    // when the internal arrays and hash table grow.
    // Most adds allocate nothing (the compact table allocates only to grow): a sweep
    // then finds no point to fail (0). Some adds must allocate, or the growth moments
    // this test is for would go unexercised.
    IdMap m;
    bool all_completed = true;
    int allocating = 0;
    for (std::uint64_t i = 0; i < 300; ++i) {
        const long points = sweep_allocation_failures([&] { m.add(1000 + i); }, [&] {
            CHECK(m.size() == i && !m.find(1000 + i).has_value());
        });
        all_completed = all_completed && points >= 0;  // -1 is a problem; 0 is nothing to fail
        allocating += points > 0;
        if (m.size() != i + 1) break;
    }
    CHECK(all_completed && allocating > 5);
    REQUIRE(m.size() == 300);
    bool consistent = true;
    for (std::uint64_t i = 0; i < 300; ++i) consistent = consistent && *m.find(1000 + i) == i && m.external(NodeId(i)) == 1000 + i;
    CHECK(consistent);
}

TEST(robustness, oom_vector_store_add_all_or_nothing) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    VectorStore s(8, 2);  // 4 rows per shelf: the 5th add needs a new shelf
    for (int i = 0; i < 4; ++i) s.add(std::vector<float>(8, float(i)));
    const long points = sweep_allocation_failures([&] { s.add(std::vector<float>(8, 9.0f)); }, [&] {
        CHECK(s.size() == 4 && s.get(3)[0] == 3.0f);
    });
    CHECK(points > 0);
    CHECK(s.size() == 5 && s.get(4)[7] == 9.0f && aligned(s.get(4).data()));
}

TEST(robustness, oom_graph_add_node_all_or_nothing) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    GraphStorage g(16, 2);
    for (int i = 0; i < 4; ++i) g.add_node(0);
    const long points = sweep_allocation_failures([&] { g.add_node(3); }, [&] {
        CHECK(g.size() == 4);
    });
    CHECK(points > 0);
    CHECK(g.size() == 5 && g.level(4) == 3);
    bool empty = true;
    for (int l = 0; l <= 3; ++l) empty = empty && GraphStorage::count(g.links(4, l)) == 0;
    CHECK(empty);
}

TEST(robustness, oom_storage_insert_all_or_nothing) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    for (std::size_t existing : std::initializer_list<std::size_t>{0, 1, 64}) {  // first insert allocates the most
        Storage st(8, 4);
        for (std::size_t i = 0; i < existing; ++i) st.insert(i, std::vector<float>(8, 1.0f), int(i % 3));
        const long points = sweep_allocation_failures(
            [&] { st.insert(777, std::vector<float>(8, 2.0f), 2); },
            [&] {
                CHECK(st.size() == existing && st.ids().size() == existing && st.graph().size() == existing);
                CHECK(!st.ids().find(777).has_value());
            });
        CHECK(points > 0);
        REQUIRE(st.size() == existing + 1);
        const NodeId id = *st.ids().find(777);
        CHECK(st.vectors().get(id)[0] == 2.0f && st.graph().level(id) == 2);
        CHECK(st.ids().size() == st.graph().size());
    }
}

TEST(robustness, oom_flat_add_all_or_nothing) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = random_vectors(51, 8, 83);
    FlatIndex f(8, Metric::L2);
    for (std::size_t i = 0; i < 50; ++i) f.add(i, data[i]);
    const Results before = f.search(data[0], 10);
    const long points = sweep_allocation_failures([&] { f.add(999, data[50]); }, [&] {
        CHECK(f.size() == 50 && !f.contains(999));
        CHECK(same_results(f.search(data[0], 10), before));
    });
    CHECK(points >= 0);  // -1 is a problem; 0: nothing had to grow (the ID map allocates only to grow)
    CHECK(f.size() == 51 && f.contains(999));  // the same ID works after failures
    CHECK(f.search(data[50], 1)[0].id == 999);
}

TEST(robustness, oom_flat_search_harmless) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = random_vectors(100, 8, 84);
    FlatIndex f(8, Metric::Cosine);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
    const Results before = f.search(data[7], 10);
    Results got;
    const long points = sweep_allocation_failures([&] { got = f.search(data[7], 10); }, [&] {
        CHECK(same_results(f.search(data[7], 10), before));
    });
    CHECK(points > 0 && same_results(got, before));
}

TEST(robustness, oom_hnsw_first_insert) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    HnswIndex h(4, Metric::L2);
    const long points = sweep_allocation_failures([&] { h.add(1, std::vector<float>{1, 2, 3, 4}); }, [&] {
        CHECK(h.size() == 0 && h.entry_point() == kEmpty && h.storage().size() == 0);
    });
    CHECK(points > 0);
    CHECK(h.size() == 1 && h.contains(1) && h.entry_point() == 0);
}

TEST(robustness, oom_hnsw_add_keeps_index_consistent) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(400, 8, 4, 85);
    auto queries = clustered(5, 8, 4, 86);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < 300; ++i) h.add(i, data[i]);
    const std::uint64_t last_id = 10000;  // a failed insert frees its ID, so retry the same one
    const long points = sweep_allocation_failures(
        [&] { h.add(last_id, data[300]); },
        [&] {
            CHECK(h.size() == 300);          // the failed vector is not counted...
            CHECK(!h.contains(last_id));     // ...and never visible
            check_graph(h, 0.99);
            for (const auto& q : queries) check_results(h, h.search(q, 10, 64));
        });
    CHECK(points > 0);
    CHECK(h.size() == 301 && h.contains(last_id));
    CHECK(h.search(data[300], 1, 64)[0].id == last_id);
    for (std::size_t i = 301; i < 400; ++i) h.add(i, data[i]);  // keeps working afterwards
    check_graph(h, 0.99);
}

TEST(robustness, oom_hnsw_search_harmless) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(300, 8, 4, 87);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const Results before = h.search(data[5], 10, 64);
    Results got;
    const long points = sweep_allocation_failures([&] { got = h.search(data[5], 10, 64); }, [&] {
        CHECK(same_results(h.search(data[5], 10, 64), before));
    });
    CHECK(points > 0 && same_results(got, before));
}

TEST(robustness, oom_index_construction) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    long p1 = sweep_allocation_failures([] { HnswIndex h(16, Metric::L2); h.add(1, std::vector<float>(16, 1.0f)); }, [] {});
    long p2 = sweep_allocation_failures([] { FlatIndex f(16, Metric::L2); f.add(1, std::vector<float>(16, 1.0f)); }, [] {});
    CHECK(p1 > 0 && p2 > 0);
}

TEST(robustness, oom_visited_pool) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    VisitedListPool pool;
    const long points = sweep_allocation_failures([&] { auto h = pool.acquire(1000); h->visit(999); }, [&] {
        CHECK(pool.idle_count() <= 1);
    });
    CHECK(points > 0 && pool.idle_count() == 1);
}

TEST(robustness, oom_every_allocation_of_a_batch_and_a_rebuild) {
#if HNSW_ALLOC_HOOK
    // Each allocation fails in turn: the index must hold what it held, nothing more or less (to
    // the byte, but for a batch in a graph, whose undone vectors leave free slots). Cosine
    // indexes keep the vectors as given as well; the batch fills removed slots, then new ones.
    const auto data = clustered(60, 8, 4, 77);
    std::vector<std::uint64_t> ids;
    std::vector<float> flat;
    std::vector<Metadata> meta;
    for (std::uint64_t i = 40; i < 52; ++i) {
        ids.push_back(i);
        flat.insert(flat.end(), data[i].begin(), data[i].end());
        meta.push_back(meta_for(i));
    }
    const auto start = [&](auto& x) {
        for (std::uint64_t i = 0; i < 40; ++i) x.add(i, data[i], meta_for(i));
        for (std::uint64_t i = 0; i < 5; ++i) x.remove(i * 7);
    };
    const auto contents = [&](const auto& x) {
        std::string all = std::to_string(x.size());
        for (std::uint64_t i = 0; i < 60; ++i) {
            if (!x.contains(i)) continue;
            const auto v = x.get_vector(i);
            all += "/" + std::to_string(i) + (v && *v == data[i] && x.get_metadata(i) == meta_for(i) ? "" : " wrong");
        }
        return all;
    };
    const auto sweep = [&](auto make, auto op, auto state) {
        long failures = 0;
        for (long n = 0;; ++n) {
            auto x = make();
            start(*x);
            const std::string before = state(*x);
            alloc_hook::fail_after(n);
            bool threw = false;
            try {
                op(*x);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            alloc_hook::disarm();
            if (!threw) {
                CHECK(!alloc_hook::fired);
                break;
            }
            ++failures;
            if (state(*x) != before) {
                CHECK(false && "changed by an operation that failed");
                break;
            }
            op(*x);  // and it works once there is memory
            CHECK(x->search(data[41], 1).front().id == 41 || x->size() == 35);
        }
        return failures;
    };
    const auto batch = [&](auto& x) { x.add_batch(ids, flat, meta, 1); };
    const auto bytes = [](const auto& x) { return save_bytes(x); };
    const auto hnsw = [] { return std::make_unique<HnswIndex>(8, Metric::Cosine); };
    const auto flat_index = [] { return std::make_unique<FlatIndex>(8, Metric::Cosine); };
    const long a = sweep(hnsw, batch, contents), b = sweep(flat_index, batch, bytes), c = sweep(hnsw, [](HnswIndex& x) { (void)x.rebuild(); }, bytes);
    std::printf("    %ld, %ld and %ld failed allocations\n", a, b, c);
    CHECK(a > 30 && b > 20 && c > 30);
#endif
}
