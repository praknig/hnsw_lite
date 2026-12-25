/**
 * @file test_search_e2e.cpp
 * @brief Tests of the group "search_e2e" (run: test_comprehensive --group search_e2e).
 */
#include "helpers.h"

// ===========================================================================
// Search features together (IX1-IX6)
// ===========================================================================

TEST(search_e2e, ix01_lifecycle_with_filters) {
    auto pool = clustered(2500, 12, 8, 370);
    auto queries = clustered(20, 12, 8, 371);
    HnswIndex h(12, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    FlatIndex f(12, Metric::L2, Schema::strict(search_fields()));
    std::mt19937 rng(372);
    std::vector<std::uint64_t> live;
    std::size_t next = 0;
    const SearchOptions o = with_filter(Filter::eq("category", "tech") || Filter::ge("year", 2020));
    double worst = 1.0;
    for (int step = 0; step < 4000 && next < pool.size(); ++step) {
        const unsigned op = static_cast<unsigned>(rng() % 6);
        if (op < 3 || live.size() < 50) {
            h.add(next, pool[next], meta_for(next));
            f.add(next, pool[next], meta_for(next));
            live.push_back(next++);
        } else if (op == 3) {
            const std::size_t pos = rng() % live.size();
            h.remove(live[pos]);
            f.remove(live[pos]);
            live[pos] = live.back();
            live.pop_back();
        } else if (op == 4) {
            const std::uint64_t id = live[rng() % live.size()];
            const Metadata md = meta_for(rng() % 5000);
            h.set_metadata(id, md);
            f.set_metadata(id, md);
        } else if (step % 50 == 0) {
            worst = std::min(worst, filtered_recall(h, f, queries, 10, 64, o));
            for (const auto& q : queries)
                for (const auto& r : h.search(q, 10, 64, o)) CHECK(ref_eval(o.filter->root(), *h.get_metadata(r.id)));
        }
        if (step == 2000) h.compact();
    }
    CHECK(worst >= 0.85);
    check_graph(h, 0.99);
}

TEST(search_e2e, ix02_batches_with_filters_during_churn) {
    auto pool = clustered(1500, 8, 6, 373);
    auto queries = clustered(16, 8, 6, 374);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < 1000; ++i) h.add(i, pool[i], meta_for(i));
    const SearchOptions o = with_filter(Filter::has_tag("tags", "a"));
    bool same = true;
    for (std::size_t round = 0; round < 5; ++round) {
        for (std::size_t i = 0; i < 100; ++i) h.remove(round * 100 + i);
        for (std::size_t i = 0; i < 100; ++i) h.add(1000 + round * 100 + i, pool[1000 + round * 100 + i], meta_for(i));
        const auto batch = h.search_batch(flatten(queries), 10, 64, 4, o);
        for (std::size_t q = 0; q < queries.size(); ++q) same = same && same_results(batch[q], h.search(queries[q], 10, 64, o));
    }
    CHECK(same);
}

TEST(search_e2e, ix03_filtered_searches_from_many_threads) {
    const MetaFixture& fx = meta_fixture();
    const SearchOptions o = with_filter(Filter::lt("bucket", 30) && Filter::ne("category", "food"));
    std::vector<Results> expected;
    for (const auto& q : fx.queries) expected.push_back(fx.hnsw->search(q, 10, 64, o));
    CHECK(parallel_mismatches(fx.queries, expected, 8, 2, [&](const std::vector<float>& q) { return fx.hnsw->search(q, 10, 64, o); }) == 0);
}

TEST(search_e2e, ix04_every_metric_with_every_feature) {
    auto data = clustered(800, 8, 4, 375);
    for (Metric m : kMetrics) {
        HnswIndex h(8, m, HnswParams{}, Schema::strict(search_fields()));
        FlatIndex f(8, m, Schema::strict(search_fields()));
        for (std::size_t i = 0; i < data.size(); ++i) {
            h.add(i, data[i], meta_for(i));
            f.add(i, data[i], meta_for(i));
        }
        const SearchOptions o = with_filter(Filter::ge("year", 2005));
        const Vectors queries(data.begin(), data.begin() + 10);
        CHECK(filtered_recall(h, f, queries, 10, 64, o) >= (m == Metric::InnerProduct ? 0.80 : 0.90));
        const auto batch = h.search_batch(flatten(queries), 10, 64, 2, o);
        for (std::size_t i = 0; i < queries.size(); ++i) CHECK(same_results(batch[i], h.search(queries[i], 10, 64, o)));
        const float radius = m == Metric::L2 ? 0.5f : (m == Metric::Cosine ? 0.05f : -1.0f);
        for (std::size_t i = 0; i < 3; ++i) check_range(h, h.search_range(queries[i], radius, kNoLimit, o), radius);
    }
}

TEST(search_e2e, ix05_reproducible) {
    auto data = clustered(700, 8, 4, 376);
    HnswIndex a(8, Metric::L2), b(8, Metric::L2);
    for (HnswIndex* h : {&a, &b}) {
        for (std::size_t i = 0; i < data.size(); ++i) h->add(i, data[i], meta_for(i));
        for (std::uint64_t i = 0; i < 700; i += 5) h->remove(i);
    }
    const SearchOptions o = with_filter(Filter::has_any_tag("tags", {"b", "c"}));
    bool same = true;
    for (std::size_t i = 0; i < 20; ++i) {
        same = same && same_results(a.search(data[i], 10, 64, o), b.search(data[i], 10, 64, o));
        same = same && same_results(a.search_range(data[i], 0.5f, kNoLimit, o), b.search_range(data[i], 0.5f, kNoLimit, o));
    }
    const auto ba = a.search_batch(flatten(data), 5, 64, 3, o), bb = b.search_batch(flatten(data), 5, 64, 1, o);
    for (std::size_t i = 0; i < ba.size(); ++i) same = same && same_results(ba[i], bb[i]);
    CHECK(same);
}

TEST(search_e2e, ix06_large_scale_random_filters) {
    auto data = clustered(20000, 16, 25, 377);
    auto queries = clustered(30, 16, 25, 378);
    HnswIndex h(16, Metric::L2, HnswParams{16, 100, 9, true, {}}, Schema::strict(search_fields()));
    FlatIndex f(16, Metric::L2, Schema::strict(search_fields()));
    h.create_payload_index("category");
    for (std::size_t i = 0; i < data.size(); ++i) {
        h.add(i, data[i], meta_for(i));
        f.add(i, data[i], meta_for(i));
    }
    std::mt19937 rng(379);
    double total = 0.0;
    int tested = 0;
    for (int t = 0; t < 40; ++t) {
        const SearchOptions o = with_filter(random_filter(rng, 2));
        for (const auto& r : h.search(queries[std::size_t(t) % queries.size()], 10, 64, o))
            CHECK(ref_eval(o.filter->root(), meta_for(r.id)));
        total += filtered_recall(h, f, Vectors(queries.begin(), queries.begin() + 5), 10, 64, o);
        ++tested;
    }
    CHECK(total / tested >= 0.90);
}
