/**
 * @file test_batch.cpp
 * @brief Tests of the group "batch" (run: test_comprehensive --group batch).
 */
#include "helpers.h"

// ===========================================================================
// Batch search (BT1-BT15)
// ===========================================================================

TEST(batch, bt01_hnsw_batch_equals_single_searches) {
    for (Metric m : kMetrics) {
        const Fixture& fx = fixture(m);
        const auto batch = fx.hnsw->search_batch(flatten(fx.queries), 10, 64, 4);
        bool same = batch.size() == fx.queries.size();
        for (std::size_t i = 0; same && i < batch.size(); ++i) same = same_results(batch[i], fx.hnsw->search(fx.queries[i], 10, 64));
        CHECK(same);
    }
}

TEST(batch, bt02_flat_tiled_batch_equals_single_searches) {
    for (Metric m : kMetrics) {
        const Fixture& fx = fixture(m);
        const auto batch = fx.flat->search_batch(flatten(fx.queries), 10, 4);
        bool same = batch.size() == fx.queries.size();
        for (std::size_t i = 0; same && i < batch.size(); ++i) same = same_results(batch[i], fx.flat->search(fx.queries[i], 10));
        CHECK(same);
    }
}

TEST(batch, bt03_thread_count_does_not_change_results) {
    const Fixture& fx = fixture(Metric::L2);
    const auto buffer = flatten(Vectors(fx.queries.begin(), fx.queries.begin() + 3));
    const auto h1 = fx.hnsw->search_batch(buffer, 10, 64, 1);
    const auto f1 = fx.flat->search_batch(buffer, 10, 1);
    for (std::size_t threads : std::initializer_list<std::size_t>{2, 4, 8, 64}) {  // 64: more threads than queries
        const auto h = fx.hnsw->search_batch(buffer, 10, 64, threads);
        const auto f = fx.flat->search_batch(buffer, 10, threads);
        for (std::size_t i = 0; i < 3; ++i) CHECK(same_results(h[i], h1[i]) && same_results(f[i], f1[i]));
    }
}

TEST(batch, bt04_zero_and_one_query) {
    const Fixture& fx = fixture(Metric::L2);
    CHECK(fx.hnsw->search_batch(std::vector<float>{}, 10).empty());
    CHECK(fx.flat->search_batch(std::vector<float>{}, 10).empty());
    const auto one = fx.hnsw->search_batch(fx.queries[0], 10);
    CHECK(one.size() == 1 && same_results(one[0], fx.hnsw->search(fx.queries[0], 10, 64)));
}

TEST(batch, bt05_buffer_not_multiple_of_dimension) {
    const Fixture& fx = fixture(Metric::L2);
    std::vector<float> bad(32 * 2 + 5, 0.1f);
    CHECK_THROWS_AS(std::invalid_argument, fx.hnsw->search_batch(bad, 10));
    CHECK_THROWS_AS(std::invalid_argument, fx.flat->search_batch(bad, 10));
}

TEST(batch, bt06_one_invalid_query_rejects_whole_batch) {
    const Fixture& fx = fixture(Metric::L2);
    auto buffer = flatten(Vectors(fx.queries.begin(), fx.queries.begin() + 5));
    buffer[3 * 32 + 7] = kNaN;
    std::atomic<int> calls{0};
    SearchOptions o;
    o.predicate = [&](std::uint64_t) { ++calls; return true; };
    CHECK_THROWS_AS(std::invalid_argument, fx.hnsw->search_batch(buffer, 10, 64, 4, o));
    CHECK_THROWS_AS(std::invalid_argument, fx.flat->search_batch(buffer, 10, 4, o));
    CHECK(calls.load() == 0);  // rejected before any work
}

TEST(batch, bt07_shared_filter_and_predicate) {
    const MetaFixture& fx = meta_fixture();
    SearchOptions o = with_filter(Filter::lt("bucket", 30));
    o.predicate = [](std::uint64_t id) { return id % 2 == 1; };
    const auto buffer = flatten(fx.queries);
    const auto hb = fx.hnsw->search_batch(buffer, 10, 64, 4, o);
    const auto fb = fx.flat->search_batch(buffer, 10, 4, o);
    bool same = true;
    for (std::size_t i = 0; i < fx.queries.size(); ++i)
        same = same && same_results(hb[i], fx.hnsw->search(fx.queries[i], 10, 64, o)) &&
               same_results(fb[i], fx.flat->search(fx.queries[i], 10, o));
    CHECK(same);
}

TEST(batch, bt08_k_and_ef_extremes) {
    const Fixture& fx = fixture(Metric::L2);
    const auto buffer = flatten(Vectors(fx.queries.begin(), fx.queries.begin() + 3));
    for (const auto& r : fx.hnsw->search_batch(buffer, 0, 64, 2)) CHECK(r.empty());
    for (const auto& r : fx.flat->search_batch(buffer, 0, 2)) CHECK(r.empty());
    for (const auto& r : fx.flat->search_batch(buffer, kHuge, 2)) CHECK(r.size() == 3000);
    for (const auto& r : fx.hnsw->search_batch(buffer, 5, 0, 2)) CHECK(r.size() == 5);
    const auto huge = fx.hnsw->search_batch(buffer, 20, kHuge, 2);
    for (std::size_t i = 0; i < 3; ++i) CHECK(same_results(huge[i], fx.hnsw->search(fx.queries[i], 20, kHuge)));
}

TEST(batch, bt09_empty_or_all_removed) {
    HnswIndex h(4, Metric::L2);
    FlatIndex f(4, Metric::L2);
    const std::vector<float> buffer(8, 0.5f);
    for (const auto& r : h.search_batch(buffer, 5)) CHECK(r.empty());
    for (const auto& r : f.search_batch(buffer, 5)) CHECK(r.empty());
    for (std::uint64_t i = 0; i < 10; ++i) {
        h.add(i, std::vector<float>(4, float(i)));
        f.add(i, std::vector<float>(4, float(i)));
    }
    for (std::uint64_t i = 0; i < 10; ++i) {
        h.remove(i);
        f.remove(i);
    }
    for (const auto& r : h.search_batch(buffer, 5, 64, 2)) CHECK(r.empty());
    for (const auto& r : f.search_batch(buffer, 5, 2)) CHECK(r.empty());
}

TEST(batch, bt10_tile_boundaries) {
    // Flat tiles 256 vectors by 16 queries; test counts around both sizes.
    for (std::size_t n : std::initializer_list<std::size_t>{1, 255, 256, 257, 600}) {
        auto data = random_vectors(n, 8, unsigned(330 + n));
        FlatIndex f(8, Metric::L2);
        for (std::size_t i = 0; i < n; ++i) f.add(i, data[i]);
        for (std::size_t nq : std::initializer_list<std::size_t>{1, 15, 16, 17, 40}) {
            const auto queries = random_vectors(nq, 8, unsigned(340 + nq));
            const auto batch = f.search_batch(flatten(queries), 7, 3);
            bool same = batch.size() == nq;
            for (std::size_t i = 0; same && i < nq; ++i) same = same_results(batch[i], f.search(queries[i], 7));
            CHECK(same);
        }
    }
}

TEST(batch, bt11_large_batch_and_pool_reuse) {
    const Fixture& fx = fixture(Metric::L2);
    const auto queries = clustered(10000, 32, 20, 350);
    const auto buffer = flatten(queries);
    const auto first = fx.hnsw->search_batch(buffer, 5, 32, 4);
    const auto second = fx.hnsw->search_batch(buffer, 5, 32, 4);  // reuses the same pool
    bool same = first.size() == 10000;
    for (std::size_t i = 0; same && i < first.size(); i += 97) same = same_results(first[i], second[i]) && same_results(first[i], fx.hnsw->search(queries[i], 5, 32));
    CHECK(same);
    SharedPool pool;
    auto a = pool.get(3), b = pool.get(3);
    CHECK(a == b && a->size() == 3);  // reused, not recreated
    CHECK(pool.get(2)->size() == 2);  // recreated for a different size
}

TEST(batch, bt12_failing_task_keeps_pool_usable) {
    ThreadPool pool(4);
    CHECK_THROWS_AS(std::runtime_error, pool.parallel_for(100, [](std::size_t i) {
        if (i == 42) throw std::runtime_error("task failed");
    }));
    std::atomic<std::size_t> sum{0};
    pool.parallel_for(1000, [&](std::size_t i) { sum += i; });
    CHECK(sum.load() == 1000 * 999 / 2);
}

TEST(batch, bt13_pool_stress_and_shutdown) {
    for (int round = 0; round < 50; ++round) {
        ThreadPool pool(1 + std::size_t(round % 6));
        std::atomic<std::size_t> count{0};
        for (int cycle = 0; cycle < 20; ++cycle) pool.parallel_for(37, [&](std::size_t) { ++count; });
        CHECK(count.load() == 20 * 37);
    }  // each pool is destroyed here, joining its workers
    ThreadPool shared(4);
    std::atomic<std::size_t> total{0};
    std::vector<std::thread> callers;
    for (int t = 0; t < 4; ++t)  // several threads use one pool at the same time
        callers.emplace_back([&] { shared.parallel_for(500, [&](std::size_t) { ++total; }); });
    for (auto& c : callers) c.join();
    CHECK(total.load() == 2000);
}

TEST(batch, bt14_batches_alongside_other_searches) {
    const Fixture& fx = fixture(Metric::Cosine);
    std::vector<Results> expected;
    for (const auto& q : fx.queries) expected.push_back(fx.hnsw->search(q, 10, 64));
    std::atomic<int> mismatches{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 3; ++t)
        threads.emplace_back([&] {
            const auto batch = fx.hnsw->search_batch(flatten(fx.queries), 10, 64, 3);
            for (std::size_t i = 0; i < batch.size(); ++i)
                if (!same_results(batch[i], expected[i])) ++mismatches;
        });
    for (int t = 0; t < 3; ++t)
        threads.emplace_back([&] {
            for (std::size_t i = 0; i < fx.queries.size(); ++i)
                if (!same_results(fx.hnsw->search(fx.queries[i], 10, 64), expected[i])) ++mismatches;
        });
    for (auto& t : threads) t.join();
    CHECK(mismatches.load() == 0);
}

TEST(batch, bt15_oom_batch) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(300, 8, 4, 351);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    const auto buffer = flatten(Vectors(data.begin(), data.begin() + 4));
    const auto hb = h.search_batch(buffer, 5, 64, 1), fb = f.search_batch(buffer, 5, 1);
    CHECK(sweep_allocation_failures([&] { h.search_batch(buffer, 5, 64, 1); },
                                    [&] { CHECK(same_results(h.search_batch(buffer, 5, 64, 1)[2], hb[2])); }) > 0);
    CHECK(sweep_allocation_failures([&] { f.search_batch(buffer, 5, 1); },
                                    [&] { CHECK(same_results(f.search_batch(buffer, 5, 1)[2], fb[2])); }) > 0);
}

TEST(batch, bt16_thread_pool_failures) {
    ThreadPool pool(3);
    pool.parallel_for(0, [](std::size_t) { CHECK(false); });  // nothing to do
    CHECK_THROWS_AS(std::runtime_error, pool.parallel_for(50, [](std::size_t) { throw std::runtime_error("every task fails"); }));
    if constexpr (!HNSW_ALLOC_HOOK) return;
    // Running out of memory while starting threads or queuing tasks: clean failure, pool still usable.
    CHECK(sweep_allocation_failures([] { ThreadPool p(4); }, [] {}) > 0);
    std::atomic<std::size_t> sum{0};
    CHECK(sweep_allocation_failures([&] { pool.parallel_for(8, [&](std::size_t i) { sum += i; }); }, [] {}) > 0);
    sum = 0;
    pool.parallel_for(100, [&](std::size_t i) { sum += i; });
    CHECK(sum.load() == 4950);
}
