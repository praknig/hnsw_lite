/**
 * @file test_tuning.cpp
 * @brief Tests of the group "tuning": choosing ef for a wanted recall
 *        (run: test_comprehensive --group tuning).
 */
#include <set>
#include <thread>

#include "helpers.h"

namespace {

SearchOptions wanting(double recall, SearchStats* stats = nullptr) {
    SearchOptions o;
    o.target_recall = recall;
    o.stats = stats;
    return o;
}

HnswParams weak() {  // a poor graph: small beams miss a good deal
    HnswParams p;
    p.M = 6;
    p.ef_construction = 40;
    return p;
}

/// The search did what the curve says suffices: stopped by a ratio, or by an ef.
bool as_measured(const SearchStats& st, const EfCurve& curve, double target) {
    const float ratio = curve.ratio_for(target);
    return st.stop_ratio == ratio && st.ef == (ratio > 0 ? curve.ceiling : curve.ef_for(target));
}

double measured(const HnswIndex& h, const Vectors& queries, std::size_t k, double target) {
    std::size_t hits = 0;
    SearchOptions exact;
    exact.strategy = Strategy::ForceExact;
    for (const auto& q : queries) {
        const auto truth = h.search(q, k, 1, exact);
        for (const auto& r : h.search(q, k, 1, wanting(target))) hits += r.distance <= truth.back().distance;
    }
    return double(hits) / double(queries.size() * k);
}

}  // namespace

TEST(tuning, tu01_reaches_the_target_on_queries_not_seen) {
    const std::size_t d = 24, n = 6000;
    const auto all = random_vectors(n + 400, d, 9601);
    const Vectors data(all.begin(), all.begin() + n), tune(all.begin() + n, all.begin() + n + 200), fresh(all.begin() + n + 200, all.end());
    HnswIndex h(d, Metric::L2, weak());
    h.add_batch(id_range(0, n), flatten(data));
    const EfCurve curve = h.tune_ef(10, flatten(tune));
    CHECK(curve.k == 10 && curve.vectors == n && curve.queries == 200 && curve.exact_truth && curve.points.size() > 5);
    for (std::size_t i = 1; i < curve.points.size(); ++i)
        CHECK(curve.points[i].ef > curve.points[i - 1].ef && curve.points[i].recall >= curve.points[i - 1].recall);
    CHECK(curve.points.front().ef == 10 && curve.points.front().recall < 0.8);
    std::size_t before = 0;
    for (std::size_t i = 1; i < curve.ratios.size(); ++i)
        CHECK(curve.ratios[i].ratio > curve.ratios[i - 1].ratio && curve.ratios[i].recall >= curve.ratios[i - 1].recall);
    for (const double target : {0.8, 0.9, 0.97}) {
        SearchStats st;
        (void)h.search(fresh[0], 10, 1, wanting(target, &st));
        CHECK(as_measured(st, curve, target) && curve.ef_for(target) > before);
        before = curve.ef_for(target);
        const double got = measured(h, fresh, 10, target);
        std::printf("    asked %.2f: ef %zu, recall %.3f on other queries\n", target, st.ef, got);
        CHECK(got >= target - 0.03);
    }
}

TEST(tuning, tu02_tunes_itself_and_again_after_growing) {
    const auto data = clustered(3000, 16, 8, 9602);
    HnswIndex h(16, Metric::Cosine, weak());
    h.add_batch(id_range(0, 500), flatten(Vectors(data.begin(), data.begin() + 500)));
    SearchStats st;
    CHECK(h.search(data[3], 5, 1, wanting(0.95, &st)).size() == 5);
    const EfCurve small = h.tune_ef(5);
    CHECK(as_measured(st, small, 0.95) && small.vectors == 500 && small.queries == 100);  // what it did by itself: the same, deterministic
    h.add_batch(id_range(500, 2500), flatten(Vectors(data.begin() + 500, data.end())));
    (void)h.search(data[3], 5, 1, wanting(0.999, &st));
    CHECK(as_measured(st, h.tune_ef(5), 0.999) && h.tune_ef(5).vectors == 3000);  // measured anew: 6 times the vectors
    for (std::uint64_t i = 100; i < 3000; ++i) h.remove(i);
    (void)h.search(data[3], 5, 1, wanting(0.999, &st));
    CHECK(as_measured(st, h.tune_ef(5), 0.999) && h.tune_ef(5).vectors == 100);
}

TEST(tuning, tu03_every_kind_of_index) {
    const auto data = clustered(700, 12, 6, 9603);
    for (const Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine, Metric::L1, Metric::Hamming})
        for (const CodecKind c : {CodecKind::None, CodecKind::SQ8, CodecKind::RaBitQ4, CodecKind::F16})
            for (const bool keep : {true, false}) {
                if (m == Metric::Hamming && c != CodecKind::None) continue;
                if (m == Metric::L1 && c == CodecKind::RaBitQ4) continue;
                if (c == CodecKind::None && !keep) continue;
                HnswParams p;
                p.quantization.codec = c;
                p.quantization.train_after = 200;
                p.quantization.keep_full_vectors = keep;
                HnswIndex h(12, m, p);
                for (std::uint64_t i = 0; i < 700; ++i) {
                    auto v = data[i];
                    if (m == Metric::Hamming)
                        for (float& x : v) x = x > 0;
                    h.add(i, v);
                }
                for (std::uint64_t i = 0; i < 700; i += 6) h.remove(i);
                const EfCurve curve = h.tune_ef(8);
                CHECK(!curve.points.empty() && curve.points.back().recall >= 0.9);
                auto q = data[1];
                if (m == Metric::Hamming)
                    for (float& x : q) x = x > 0;
                CHECK(h.search(q, 8, 1, wanting(0.9)).size() == 8);
            }
}

TEST(tuning, tu04_edges) {
    HnswIndex h(4, Metric::L2);
    CHECK(h.search(std::vector<float>(4, 0.0f), 3, 1, wanting(0.9)).empty());
    CHECK(h.tune_ef(3).points.empty() && h.tune_ef(3).ef_for(0.9) == 1);
    h.add(1, std::vector<float>(4, 1.0f));
    CHECK(h.search(std::vector<float>(4, 0.0f), 3, 1, wanting(0.9)).size() == 1);  // one vector, no neighbors to make a query with
    for (std::uint64_t i = 2; i < 40; ++i) h.add(i, std::vector<float>(4, 1.0f));  // all equal: any of them is right
    CHECK(h.tune_ef(3).points.front().recall == 1.0);
    CHECK(h.search(std::vector<float>(4, 0.0f), 100, 1, wanting(0.5)).size() == 39);  // k beyond the size
    for (const double bad : {0.0, -0.1, 1.0001, std::nan("")}) CHECK_THROWS_AS(std::invalid_argument, h.search(std::vector<float>(4, 0.0f), 3, 1, wanting(bad)));
    CHECK(h.search(std::vector<float>(4, 0.0f), 0, 1, wanting(0.9)).empty());
    CHECK_THROWS_AS(std::invalid_argument, h.tune_ef(0));
    CHECK_THROWS_AS(std::invalid_argument, h.tune_ef(3, std::vector<float>(5, 0.0f)));
    TuneOptions none;
    none.sample = 0;
    CHECK_THROWS_AS(std::invalid_argument, h.tune_ef(3, {}, none));
    SearchStats st;
    (void)h.search(std::vector<float>(4, 0.0f), 3, 1, wanting(1.0, &st));  // all of them: an exact scan
    CHECK(st.strategy == Strategy::ForceExact);
    SearchOptions graph = wanting(1.0, &st);
    graph.strategy = Strategy::ForceGraph;
    (void)h.search(std::vector<float>(4, 0.0f), 3, 1, graph);
    CHECK(st.strategy == Strategy::ForceGraph);
    SearchOptions among = wanting(0.9);
    among.among = std::vector<std::uint64_t>{5, 6};
    CHECK(h.search(std::vector<float>(4, 0.0f), 3, 1, among).size() == 2);
    for (std::size_t k = 1; k < 150; ++k) CHECK(h.search(std::vector<float>(4, 0.0f), k, 1, wanting(0.9)).size() == std::min<std::size_t>(k, 39));
}

TEST(tuning, tu05_a_wide_beam_as_the_truth) {
    const auto data = clustered(3000, 8, 5, 9605);
    HnswIndex h(8, Metric::L2);
    h.add_batch(id_range(0, 3000), flatten(data));
    TuneOptions o;
    o.max_exact_distances = 1000;
    o.sample = 30;
    const EfCurve wide = h.tune_ef(10, {}, o);
    CHECK(!wide.exact_truth && wide.queries == 30 && wide.points.back().recall > 0.98);
    o.max_exact_distances = 90000;
    CHECK(h.tune_ef(10, {}, o).exact_truth);
}

TEST(tuning, tu06_other_searches) {
    const auto data = clustered(2000, 10, 6, 9606);
    HnswIndex h(10, Metric::L2, weak());
    for (std::uint64_t i = 0; i < 2000; ++i) h.add(i, data[i], Metadata().set("n", std::int64_t(i % 4)));
    const EfCurve curve = h.tune_ef(6);
    const auto queries = flatten(Vectors(data.begin(), data.begin() + 50));
    const auto b = h.search_batch(queries, 6, 1, 2, wanting(0.98));
    bool same = true;
    for (std::size_t i = 0; i < 50; ++i) same = same && same_results(h.search(data[i], 6, 1, wanting(0.98)), b[i]);
    CHECK(same);
    SearchOptions f = wanting(0.98);
    f.filter = Filter::eq("n", std::int64_t(2));
    for (const auto& r : h.search(data[0], 6, 1, f)) CHECK(r.id % 4 == 2);
    SearchStats st;
    f.stats = &st;
    f.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);  // passed: ends this search, not the measuring
    HnswIndex copy(10, Metric::L2, weak());
    for (std::uint64_t i = 0; i < 2000; ++i) copy.add(i, data[i], Metadata().set("n", std::int64_t(i % 4)));
    (void)copy.search(data[0], 6, 1, f);
    SearchStats later;
    (void)copy.search(data[0], 6, 1, wanting(0.98, &later));
    CHECK(as_measured(later, curve, 0.98));
    f.deadline.reset();  // a filter is planned around an ef: no ratio, and what an ordinary search with that ef finds
    const auto filtered = h.search(data[0], 6, 1, f);
    CHECK(st.stop_ratio == 0);
    f.target_recall.reset();
    CHECK(same_results(filtered, h.search(data[0], 6, curve.ef_for(0.98), f)));
    SearchOptions inside = wanting(0.98);  // asked from within another search, of the same index
    std::size_t nested = 0;
    SearchOptions outer;
    outer.predicate = [&](std::uint64_t) {
        if (nested++ == 0) (void)copy.search(data[1], 7, 1, inside);
        return true;
    };
    CHECK(same_results(copy.search(data[0], 6, 64, outer), copy.search(data[0], 6, 64)));
    FlatIndex flat(10, Metric::L2);
    flat.add(1, data[0]);
    CHECK(flat.search(data[0], 1, wanting(0.9)).size() == 1);
    FlatIndex lists(10, Metric::L2, Schema::dynamic(), {}, IvfParams{4});
    lists.add(1, data[0]);
    CHECK_THROWS_AS(std::invalid_argument, lists.search(data[0], 1, wanting(0.9)));
}

TEST(tuning, tu07_many_threads_ask_at_once) {
    const auto data = clustered(1500, 8, 5, 9607);
    HnswIndex h(8, Metric::L2, weak());
    h.add_batch(id_range(0, 1000), flatten(Vectors(data.begin(), data.begin() + 1000)));
    std::vector<std::thread> threads;
    std::atomic<std::size_t> wrong{0};
    for (int t = 0; t < 4; ++t)
        threads.emplace_back([&, t] {
            for (std::size_t i = 0; i < 60; ++i) wrong += h.search(data[i], 1 + i % 5, 1, wanting(0.9)).size() != 1 + i % 5;
            if (t == 0) for (std::uint64_t i = 1000; i < 1500; ++i) h.add(i, data[i]);
        });
    for (auto& t : threads) t.join();
    CHECK(wrong == 0 && h.size() == 1500);
}

TEST(tuning, tu08_stopping_by_a_ratio_takes_fewer_distances) {
    // Queries of very different difficulty: dense groups, and points scattered between them.
    auto data = clustered(5000, 16, 10, 9608);
    const auto loose = random_vectors(3000, 16, 9609);
    data.insert(data.end(), loose.begin(), loose.end());
    const Vectors stored(data.begin(), data.begin() + 7600), tune(data.begin() + 7600, data.begin() + 7800), fresh(data.begin() + 7800, data.end());
    for (const Metric m : {Metric::L2, Metric::Cosine, Metric::L1}) {
        HnswIndex h(16, m, weak());
        h.add_batch(id_range(0, stored.size()), flatten(stored));
        CHECK(h.tune_ef(10).ratios.empty() && h.tune_ef(10).ratio_for(0.9) == 0);  // queries of its own: an ef only
        const EfCurve curve = h.tune_ef(10, flatten(tune));
        const float ratio = curve.ratio_for(0.95);
        std::size_t used = 0;  // where it is the cheaper way; elsewhere the ef is taken
        for (const double target : {0.85, 0.9, 0.95, 0.98}) used += curve.ratio_for(target) > 1;
        CHECK(!curve.ratios.empty() && (used > 0 || m != Metric::L2));
        const double got = measured(h, fresh, 10, 0.95);
        std::printf("    ratio %.2f, recall %.3f on other queries\n", double(ratio), got);
        CHECK(got >= 0.92);
        // Never more distances than the ef that finds as many, by its own measure.
        for (const auto& r : curve.ratios)
            if (r.ratio == ratio)
                for (const auto& p : curve.points)
                    if (ratio > 0 && p.ef == curve.ef_for(0.95)) CHECK(r.distances < p.distances);
        // Sorted, live, distinct, and k of them.
        for (std::size_t i = 0; i < 20; ++i) {
            const auto found = h.search(fresh[i], 10, 1, wanting(0.95));
            std::set<std::uint64_t> ids;
            for (const auto& r : found) ids.insert(r.id);
            CHECK(found.size() == 10 && ids.size() == 10 && std::is_sorted(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.distance < b.distance; }));
        }
    }
    HnswIndex dot(16, Metric::InnerProduct, weak());  // distances below 0: an ef
    dot.add_batch(id_range(0, 500), flatten(Vectors(data.begin(), data.begin() + 500)));
    SearchStats st;
    (void)dot.search(data[0], 5, 1, wanting(0.9, &st));
    CHECK(dot.tune_ef(5, flatten(tune)).ratios.empty() && st.stop_ratio == 0 && st.ef == dot.tune_ef(5).ef_for(0.9));
}

TEST(tuning, tu09_queries_of_its_own_are_as_hard_as_real_ones) {
    // Made up halfway between neighbors, they were too easy: real queries found far fewer
    // than asked for, above all with k = 1, whose nearest was the vector a query was made from.
    const auto data = random_vectors(6300, 24, 9610);
    HnswIndex h(24, Metric::L2, weak());
    h.add_batch(id_range(0, 6000), flatten(Vectors(data.begin(), data.begin() + 6000)));
    const Vectors real(data.begin() + 6000, data.end());
    for (const std::size_t k : {1, 3, 10})
        for (const double target : {0.8, 0.95}) {
            const double got = measured(h, real, k, target);
            std::printf("    k %zu, asked %.2f: recall %.3f\n", k, target, got);
            CHECK(got >= target - 0.05);
        }
}

TEST(tuning, tu10_vectors_no_query_can_be_made_from) {
    for (const Metric m : {Metric::L2, Metric::Cosine, Metric::L1, Metric::InnerProduct}) {
        for (const int kind : {0, 1, 2}) {  // huge ones (their sums overflow), tiny ones, and those whose steps cancel out
            HnswIndex h(2, m);
            for (std::uint64_t i = 0; i < 60; ++i) {
                std::vector<float> v{float(i % 5) - 2.0f, float(i % 3) + 1.0f};
                for (float& x : v) x *= kind == 0 ? 4e18f : kind == 1 ? 1e-18f : 1.0f;
                h.add(i, v);
            }
            const EfCurve curve = h.tune_ef(4);
            CHECK(curve.queries == 60 && !curve.points.empty() && std::isfinite(curve.points.back().distances));
            CHECK(h.search(std::vector<float>{1.0f, 1.0f}, 4, 1, wanting(0.95)).size() == 4);
        }
    }
    HnswIndex same(3, Metric::L2);  // all at distance 0 from each other
    for (std::uint64_t i = 0; i < 200; ++i) same.add(i, std::vector<float>{1, 2, 3});
    CHECK(same.search(std::vector<float>{1, 2, 3}, 20, 1, wanting(0.99)).size() == 20);
    CHECK(same.search(std::vector<float>{9, 9, 9}, 20, 1, wanting(0.99)).size() == 20);
}
