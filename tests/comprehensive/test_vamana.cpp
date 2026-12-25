/**
 * @file test_vamana.cpp
 * @brief Tests of the group "vamana" (run: test_comprehensive --group vamana).
 */
#include "helpers.h"

// ===========================================================================
// Phase Q6a: the Vamana graph (VA1-VA8)
// ===========================================================================

namespace {

/// Every node reachable from the medoid, by breadth-first search.
std::size_t reachable_from_medoid(const VamanaGraph& g) {
    std::vector<bool> seen(g.size(), false);
    std::vector<NodeId> queue{g.medoid()};
    seen[g.medoid()] = true;
    for (std::size_t head = 0; head < queue.size(); ++head)
        for (NodeId nb : g.neighbors(queue[head]))
            if (!seen[nb]) {
                seen[nb] = true;
                queue.push_back(nb);
            }
    return queue.size();
}

double vamana_recall(const VamanaGraph& g, const Vectors& data, const Vectors& queries, Metric m, std::size_t L) {
    FlatIndex exact(data[0].size(), m);
    for (std::uint64_t i = 0; i < data.size(); ++i) exact.add(i, data[i]);
    double hit = 0;
    for (const auto& q : queries) {
        std::set<std::uint64_t> truth;
        for (const auto& r : exact.search(q, 10)) truth.insert(r.id);
        for (const auto& r : g.search(q, 10, L)) hit += double(truth.count(r.id));
    }
    return hit / double(10 * queries.size());
}

}  // namespace

TEST(vamana, va01_recall) {
    auto data = clustered(4000, 32, 20, 1800);
    auto queries = clustered(50, 32, 20, 1801);
    for (Metric m : {Metric::L2, Metric::Cosine}) {
        const auto g = VamanaGraph::build(flatten(data), 32, m, VamanaParams{32, 64, 1.2f, 7});
        const double r64 = vamana_recall(g, data, queries, m, 64), r128 = vamana_recall(g, data, queries, m, 128);
        std::printf("    metric %d: recall@10 with L 64 %.3f, L 128 %.3f\n", int(m), r64, r128);
        CHECK(r64 >= 0.90 && r128 >= r64);
    }
}

TEST(vamana, va02_structure) {
    auto data = clustered(3000, 16, 10, 1802);
    const auto g = VamanaGraph::build(flatten(data), 16, Metric::L2, VamanaParams{24, 48, 1.2f, 3});
    bool ok = g.size() == 3000;
    std::size_t edges = 0;
    for (NodeId p = 0; p < g.size(); ++p) {
        const auto nbs = g.neighbors(p);
        std::set<NodeId> unique(nbs.begin(), nbs.end());
        ok = ok && nbs.size() <= 24 && unique.size() == nbs.size() && !unique.count(p) && !nbs.empty();
        for (NodeId q : nbs) ok = ok && q < g.size();
        edges += nbs.size();
    }
    std::printf("    average degree %.1f of at most 24; reachable from the medoid: %zu of 3000\n", double(edges) / 3000.0, reachable_from_medoid(g));
    CHECK(ok && reachable_from_medoid(g) == 3000);
}

TEST(vamana, va03_alpha) {
    // Both prune strengths give good graphs (alpha > 1 keeps long-range edges).
    auto data = clustered(4000, 24, 30, 1803);
    auto queries = clustered(40, 24, 30, 1804);
    const auto one = VamanaGraph::build(flatten(data), 24, Metric::L2, VamanaParams{16, 40, 1.0f, 5});
    const auto wide = VamanaGraph::build(flatten(data), 24, Metric::L2, VamanaParams{16, 40, 1.2f, 5});
    double e_one = 0, e_wide = 0;
    for (const auto& q : queries) {
        std::size_t a = 0, b = 0;
        (void)one.search(q, 10, 40, &a);
        (void)wide.search(q, 10, 40, &b);
        e_one += double(a);
        e_wide += double(b);
    }
    const double r_one = vamana_recall(one, data, queries, Metric::L2, 40), r_wide = vamana_recall(wide, data, queries, Metric::L2, 40);
    std::printf("    nodes expanded per search: alpha 1.0 %.1f (recall %.3f), alpha 1.2 %.1f (recall %.3f)\n",
                e_one / 40, r_one, e_wide / 40, r_wide);
    // Recorded, not asserted: with a fixed beam both expand about L nodes; alpha's
    // benefit (a shorter graph diameter) is measured as disk reads in Q6c.
    CHECK(r_one >= 0.85 && r_wide >= 0.85);
}

TEST(vamana, va04_deterministic) {
    auto data = clustered(800, 8, 6, 1805);
    const auto a = VamanaGraph::build(flatten(data), 8, Metric::Cosine, VamanaParams{12, 24, 1.2f, 9});
    const auto b = VamanaGraph::build(flatten(data), 8, Metric::Cosine, VamanaParams{12, 24, 1.2f, 9});
    const auto c = VamanaGraph::build(flatten(data), 8, Metric::Cosine, VamanaParams{12, 24, 1.2f, 10});
    bool same = a.medoid() == b.medoid(), differs = false;
    for (NodeId p = 0; p < 800; ++p) {
        same = same && std::ranges::equal(a.neighbors(p), b.neighbors(p));
        differs = differs || !std::ranges::equal(a.neighbors(p), c.neighbors(p));
    }
    CHECK(same && differs);
}

TEST(vamana, va05_small_and_degenerate) {
    const auto one = VamanaGraph::build(std::vector<float>{1, 2, 3}, 3, Metric::L2, VamanaParams{4, 8});
    CHECK(one.size() == 1 && one.neighbors(0).empty() && one.search(std::vector<float>{0, 0, 0}, 5, 8).size() == 1);
    const auto two = VamanaGraph::build(std::vector<float>{0, 0, 1, 1}, 2, Metric::L2, VamanaParams{4, 8});
    CHECK(two.neighbors(0).size() == 1 && two.neighbors(1).size() == 1 && two.search(std::vector<float>{1, 1}, 1, 8)[0].id == 1);
    auto few = random_vectors(10, 4, 1806);  // fewer vectors than R: a complete graph
    const auto complete = VamanaGraph::build(flatten(few), 4, Metric::L2, VamanaParams{32, 32});
    bool full = true;
    for (NodeId p = 0; p < 10; ++p) full = full && complete.neighbors(p).size() == 9;
    CHECK(full && complete.search(few[4], 10, 32).size() == 10 && complete.search(few[4], 1, 32)[0].id == 4);
    const auto same = VamanaGraph::build(std::vector<float>(200, 2.5f), 2, Metric::L2, VamanaParams{8, 16});  // 100 identical vectors
    CHECK(same.search(std::vector<float>{2.5f, 2.5f}, 10, 16).size() == 10 && reachable_from_medoid(same) == 100);
    std::vector<float> line;
    for (int i = 0; i < 300; ++i) line.push_back(float(i));
    const auto one_dim = VamanaGraph::build(line, 1, Metric::L2, VamanaParams{6, 12});
    CHECK(one_dim.search(std::vector<float>{150.2f}, 1, 12)[0].id == 150 && reachable_from_medoid(one_dim) == 300);
    CHECK(one_dim.search(std::vector<float>{3}, 0, 12).empty());
}

TEST(vamana, va06_rejects_invalid_input) {
    const std::vector<float> v = {1, 2, 3, 4};
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(v, 2, Metric::InnerProduct));
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build({}, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(v, 3, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(v, 0, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(std::vector<float>{1, kNaN}, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(v, 2, Metric::L2, VamanaParams{0, 8}));
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(v, 2, Metric::L2, VamanaParams{8, 4}));  // L below R
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(v, 2, Metric::L2, VamanaParams{8, 8, 0.9f}));
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(v, 2, Metric::L2, VamanaParams{8, 8, kNaN}));
    const auto g = VamanaGraph::build(v, 2, Metric::L2, VamanaParams{4, 4});
    CHECK_THROWS_AS(std::invalid_argument, (void)g.search(std::vector<float>{1, 2, 3}, 1, 4));
}

TEST(vamana, va07_search_parameters) {
    auto data = clustered(500, 8, 5, 1807);
    const auto g = VamanaGraph::build(flatten(data), 8, Metric::L2, VamanaParams{16, 32});
    CHECK(g.search(data[3], 600, 32).size() == 500 && g.search(data[3], 20, 5).size() == 20);  // k beyond n; L below k
    const auto r = g.search(data[3], 10, 32);
    bool sorted = true;
    for (std::size_t i = 1; i < r.size(); ++i) sorted = sorted && r[i - 1].distance <= r[i].distance;
    CHECK(sorted && r[0].id == 3 && r[0].distance == 0.0f);
}

TEST(vamana, va08_cosine_normalizes) {
    // Scaled copies of a vector are the same direction: distance 0 under cosine.
    auto data = random_vectors(300, 6, 1808);
    const auto g = VamanaGraph::build(flatten(data), 6, Metric::Cosine, VamanaParams{12, 24});
    std::vector<float> scaled = data[7];
    for (float& x : scaled) x *= 9.5f;
    const auto r = g.search(scaled, 1, 24);
    CHECK(r[0].id == 7 && r[0].distance < 1e-5f);
    const auto v = g.vector(7);
    double len = 0;
    for (float x : v) len += double(x) * x;
    CHECK(std::abs(len - 1.0) < 1e-5);
}

TEST(vamana, va09_duplicate_groups_among_distinct_vectors) {
    // 60 copies of one vector among 600 distinct ones, R = 8: a group larger than
    // R links mostly within itself. Every vector must still be reachable, and
    // the copies found.
    auto data = clustered(600, 8, 6, 1809);
    const auto copy = data[5];
    for (int i = 0; i < 60; ++i) data.push_back(copy);
    const auto g = VamanaGraph::build(flatten(data), 8, Metric::L2, VamanaParams{8, 24, 1.2f, 2});
    auto queries = clustered(30, 8, 6, 1810);
    const double r = vamana_recall(g, data, queries, Metric::L2, 48);
    const std::size_t reach = reachable_from_medoid(g);
    const auto at_copy = g.search(copy, 20, 48);
    std::size_t zeros = 0;
    for (const auto& x : at_copy) zeros += x.distance == 0.0f;
    std::printf("    reachable %zu of 660; recall@10 %.3f; a query at the copies finds %zu of them at distance 0 (top 20)\n", reach, r, zeros);
    CHECK(reach == 660 && r >= 0.85 && zeros == 20);  // every vector reachable (connectivity repair)
}

TEST(vamana, va10_remaining_settings_and_counts) {
    const std::vector<float> v = {1, 2, 3, 4, 5, 6};
    CHECK_THROWS_AS(std::invalid_argument, VamanaGraph::build(v, 2, Metric::L2, VamanaParams{4, 8, kInf}));  // infinite alpha
    const auto g = VamanaGraph::build(v, 2, Metric::L2, VamanaParams{4, 8});
    std::size_t expanded = 99;
    CHECK(g.search(std::vector<float>{1, 2}, 0, 8, &expanded).empty() && expanded == 0);  // k = 0 reports no reads
}
