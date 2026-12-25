/**
 * @file test_e2e.cpp
 * @brief Tests of the group "e2e" (run: test_comprehensive --group e2e).
 */
#include "helpers.h"

// ===========================================================================
// End to end
// ===========================================================================

namespace {

/// Add 1000, remove 300, add 600 more, checking recall, results and graph
/// after every step. Inner product is harder for HNSW (not a true distance;
/// the reference hnswlib reaches 0.887 / 0.900 / 0.853 on this data, this
/// index 0.898 / 0.905 / 0.860), so it gets lower thresholds.
void lifecycle(Metric m) {
    const double min_recall = (m == Metric::InnerProduct) ? 0.80 : 0.95;
    const double min_reach = (m == Metric::InnerProduct) ? 0.97 : 0.99;
    const std::size_t dim = 24;
    auto data = clustered(1600, dim, 12, 90);
    auto queries = clustered(60, dim, 12, 91);
    HnswIndex h(dim, m);
    FlatIndex f(dim, m);

    for (std::size_t i = 0; i < 1000; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(h.size() == 1000 && f.size() == 1000);
    CHECK(recall(h, f, queries, 10, 100) >= min_recall);

    for (std::size_t i = 0; i < 1000; i += 3)
        if (h.size() > 700) {
            CHECK(h.remove(i));
            CHECK(f.remove(i));
        }
    CHECK(h.size() == 700 && f.size() == 700);
    CHECK(recall(h, f, queries, 10, 100) >= min_recall);
    for (const auto& q : queries) check_results(h, h.search(q, 10, 100));

    for (std::size_t i = 1000; i < 1600; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(h.size() == 1300 && f.size() == 1300);
    CHECK(recall(h, f, queries, 10, 100) >= min_recall);
    for (const auto& q : queries) {
        check_results(h, h.search(q, 10, 100));
        check_results(f, f.search(q, 10));
    }
    check_graph(h, min_reach);
}

}  // namespace

TEST(e2e, lifecycle_l2) { lifecycle(Metric::L2); }
TEST(e2e, lifecycle_inner_product) { lifecycle(Metric::InnerProduct); }
TEST(e2e, lifecycle_cosine) { lifecycle(Metric::Cosine); }

TEST(e2e, larger_index_recall) {
    auto data = clustered(6000, 48, 30, 92);
    auto queries = clustered(100, 48, 30, 93);
    HnswIndex h(48, Metric::L2, HnswParams{16, 100, 3, true, {}});
    FlatIndex f(48, Metric::L2);
    fill(h, f, data);
    CHECK(recall(h, f, queries, 10, 128) >= 0.95);
    check_graph(h, 0.99);
}

TEST(e2e, random_operations_against_flat) {
    // A long random mix of adds, removes and searches. FlatIndex is the oracle:
    // sizes must always agree, results must be valid, and recall must stay high.
    auto pool = clustered(4000, 16, 10, 94);
    std::mt19937 rng(95);
    HnswIndex h(16, Metric::L2);
    FlatIndex f(16, Metric::L2);
    std::vector<std::uint64_t> live;
    std::size_t next = 0, searches = 0;
    double recall_sum = 0.0;
    bool sizes_agree = true;
    for (int step = 0; step < 5000 && next < pool.size(); ++step) {
        const auto op = static_cast<unsigned>(rng() % 10);
        if (op < 5 || live.size() < 20) {  // add
            h.add(next, pool[next]);
            f.add(next, pool[next]);
            live.push_back(next++);
        } else if (op < 7) {  // remove a random live vector
            const std::size_t pos = rng() % live.size();
            const std::uint64_t id = live[pos];
            live[pos] = live.back();
            live.pop_back();
            if (!h.remove(id) || !f.remove(id)) sizes_agree = false;
        } else {  // search with a random stored vector as the query
            const auto& q = pool[rng() % next];
            auto hr = h.search(q, 10, 100);
            auto fr = f.search(q, 10);
            check_results(h, hr);
            std::set<std::uint64_t> truth;
            for (const auto& r : fr) truth.insert(r.id);
            std::size_t hits = 0;
            for (const auto& r : hr) hits += truth.count(r.id);
            recall_sum += truth.empty() ? 1.0 : double(hits) / double(truth.size());
            ++searches;
        }
        if (h.size() != live.size() || f.size() != live.size()) sizes_agree = false;
    }
    CHECK(sizes_agree);
    CHECK(searches > 500);
    CHECK(recall_sum / double(searches) >= 0.95);
    check_graph(h, 0.99);
}

TEST(e2e, all_metrics_same_data) {
    // The same data in three indexes: each metric gives its own valid ranking.
    auto data = clustered(800, 16, 8, 96);
    auto queries = clustered(30, 16, 8, 97);
    for (Metric m : kMetrics) {
        HnswIndex h(16, m);
        FlatIndex f(16, m);
        fill(h, f, data);
        CHECK(recall(h, f, queries, 10, 128) >= (m == Metric::InnerProduct ? 0.85 : 0.95));
        for (const auto& q : queries) check_results(h, h.search(q, 10, 64));
    }
}
