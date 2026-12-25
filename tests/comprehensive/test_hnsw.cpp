/**
 * @file test_hnsw.cpp
 * @brief Tests of the group "hnsw" (run: test_comprehensive --group hnsw).
 */
#include "helpers.h"

// ===========================================================================
// HnswIndex: construction and input validation
// ===========================================================================

TEST(hnsw, rejects_invalid_params) {
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex bad(0, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex bad(4, Metric::L2, HnswParams{0, 200, 1, true, {}}));
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex bad(4, Metric::L2, HnswParams{1, 200, 1, true, {}}));
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex bad(4, Metric::L2, HnswParams{16, 0, 1, true, {}}));
    CHECK_NOTHROW(HnswIndex ok(4, Metric::L2, HnswParams{2, 1, 1, true, {}}));
}

TEST(hnsw, accessors) {
    HnswIndex h(7, Metric::InnerProduct, HnswParams{12, 50, 9, true, {}});
    CHECK(h.dim() == 7 && h.metric() == Metric::InnerProduct && h.size() == 0);
    CHECK(h.params().M == 12 && h.params().ef_construction == 50 && h.params().seed == 9);
}

TEST(hnsw, empty_index) {
    HnswIndex h(4, Metric::L2);
    CHECK(h.search(std::vector<float>{1, 2, 3, 4}, 5).empty());
    CHECK(h.max_level() == -1 && h.entry_point() == kEmpty);
    CHECK(!h.contains(1) && !h.remove(1));
    check_graph(h, 1.0);
}

TEST(hnsw, single_vector) {
    HnswIndex h(4, Metric::L2);
    h.add(7, std::vector<float>{1, 2, 3, 4});
    auto r = h.search(std::vector<float>{0, 0, 0, 0}, 3);
    CHECK(r.size() == 1 && r[0].id == 7);
    CHECK(h.entry_point() == 0 && h.size() == 1);
    check_graph(h, 1.0);
}

TEST(hnsw, wrong_dim_rejected) {
    HnswIndex h(3, Metric::L2);
    CHECK_THROWS_AS(std::invalid_argument, h.search(std::vector<float>(2), 1));  // even when empty
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, std::vector<float>(2)));
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, std::vector<float>(4)));
    h.add(1, std::vector<float>(3, 0.0f));
    CHECK_THROWS_AS(std::invalid_argument, h.search(std::vector<float>(4), 1));
    CHECK(h.size() == 1 && h.storage().size() == 1);
}

TEST(hnsw, nan_inf_rejected_unchanged) {
    HnswIndex h(2, Metric::L2);
    h.add(1, std::vector<float>{0, 0});
    h.add(2, std::vector<float>{1, 1});
    const NodeId entry = h.entry_point();
    const int top = h.max_level();
    for (float bad : {kNaN, kInf, -kInf}) {
        CHECK_THROWS_AS(std::invalid_argument, h.add(3, std::vector<float>{bad, 0}));
        CHECK_THROWS_AS(std::invalid_argument, h.search(std::vector<float>{0, bad}, 1));
    }
    CHECK(h.size() == 2 && h.storage().size() == 2 && !h.contains(3));
    CHECK(h.entry_point() == entry && h.max_level() == top);
}

TEST(hnsw, duplicate_rejected) {
    HnswIndex h(2, Metric::L2);
    h.add(7, std::vector<float>{0, 0});
    CHECK_THROWS_AS(std::invalid_argument, h.add(7, std::vector<float>{5, 5}));
    CHECK(h.size() == 1 && h.storage().size() == 1);
    CHECK(h.search(std::vector<float>{0, 0}, 1)[0].distance == 0.0f);
}

TEST(hnsw, removed_id_reusable) {
    // Changed by real deletion: a removed ID can be added again.
    HnswIndex h(2, Metric::L2);
    h.add(7, std::vector<float>{0, 0});
    h.add(8, std::vector<float>{9, 9});
    h.remove(7);
    CHECK_NOTHROW(h.add(7, std::vector<float>{5, 5}));
    CHECK(h.size() == 2 && h.contains(7));
    auto r = h.search(std::vector<float>{5, 5}, 1);
    CHECK(r[0].id == 7 && r[0].distance == 0.0f);
}

TEST(hnsw, failed_inserts_keep_graph_identical) {
    // Rejected inserts must not consume random numbers, or later levels would differ.
    auto data = clustered(300, 8, 5, 21);
    HnswIndex clean(8, Metric::L2), noisy(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) {
        clean.add(i, data[i]);
        noisy.add(i, data[i]);
        if (i > 0 && i % 10 == 0) {
            try { noisy.add(0, data[i]); } catch (...) {}                         // duplicate
            try { noisy.add(9999, std::vector<float>(8, kNaN)); } catch (...) {}  // NaN
            try { noisy.add(9998, std::vector<float>(3)); } catch (...) {}        // bad dim
        }
    }
    CHECK(clean.entry_point() == noisy.entry_point() && clean.max_level() == noisy.max_level());
    bool same = true;
    for (std::size_t i = 0; i < 30; ++i) same = same && same_results(clean.search(data[i], 10), noisy.search(data[i], 10));
    CHECK(same);
}

// ===========================================================================
// HnswIndex: search behavior
// ===========================================================================

TEST(hnsw, tiny_indexes_match_flat) {
    for (std::size_t n = 1; n <= 10; ++n) {
        HnswIndex h(4, Metric::L2);
        FlatIndex f(4, Metric::L2);
        fill(h, f, random_vectors(n, 4, unsigned(30 + n)));
        auto q = random_vectors(1, 4, 99)[0];
        CHECK(same_results(h.search(q, 20, 20), f.search(q, 20)));
        check_graph(h, 1.0);
    }
}

TEST(hnsw, dim_one) {
    HnswIndex h(1, Metric::L2);
    for (std::uint64_t i = 0; i < 100; ++i) h.add(i, std::vector<float>{float(i)});
    auto r = h.search(std::vector<float>{50.2f}, 3, 50);
    REQUIRE(r.size() == 3);
    CHECK(r[0].id == 50 && r[1].id == 51 && r[2].id == 49);
}

TEST(hnsw, k_zero) {
    HnswIndex h(2, Metric::L2);
    h.add(1, std::vector<float>{0, 0});
    CHECK(h.search(std::vector<float>{0, 0}, 0).empty());
}

TEST(hnsw, k_larger_than_size) {
    HnswIndex h(4, Metric::L2);
    auto data = random_vectors(6, 4, 41);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    CHECK(h.search(data[0], 100, 1).size() == 6);  // ef < k is raised to k
}

TEST(hnsw, huge_k_and_ef) {
    HnswIndex h(4, Metric::L2);
    auto data = random_vectors(50, 4, 40);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    auto r = h.search(data[0], kHuge, kHuge);
    CHECK(r.size() == 50);
    check_results(h, r);
}

TEST(hnsw, ef_zero_raised_to_k) {
    HnswIndex h(4, Metric::L2);
    auto data = random_vectors(50, 4, 40);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    CHECK(h.search(data[0], 5, 0).size() == 5);
}

TEST(hnsw, results_sorted_unique_live) {
    for (Metric m : kMetrics) {
        const Fixture& fx = fixture(m);
        for (std::size_t i = 0; i < 30; ++i) check_results(*fx.hnsw, fx.hnsw->search(fx.queries[i], 10, 64));
    }
}

TEST(hnsw, self_query_found) {
    for (Metric m : {Metric::L2, Metric::Cosine}) {  // not inner product: self need not be closest
        const Fixture& fx = fixture(m);
        bool ok = true;
        for (std::size_t i = 0; i < 50; ++i) {
            auto r = fx.hnsw->search(fx.data[i], 1, 64);
            ok = ok && r.size() == 1 && r[0].id == i && std::fabs(r[0].distance) < 1e-5f;
        }
        CHECK(ok);
    }
}

TEST(hnsw, distances_equal_flat) {
    for (Metric m : kMetrics) {
        const Fixture& fx = fixture(m);
        bool ok = true;
        for (std::size_t i = 0; i < 10; ++i) {
            Results all = fx.flat->search(fx.queries[i], kHuge);
            for (const auto& x : fx.hnsw->search(fx.queries[i], 10, 64)) {
                auto it = std::find_if(all.begin(), all.end(), [&](const SearchResult& y) { return y.id == x.id; });
                ok = ok && it != all.end() && it->distance == x.distance;
            }
        }
        CHECK(ok);
    }
}

TEST(hnsw, inner_product_order) {
    HnswIndex h(2, Metric::InnerProduct);
    for (std::uint64_t i = 1; i <= 20; ++i) h.add(i, std::vector<float>{float(i), 0});
    auto r = h.search(std::vector<float>{1, 0}, 3, 50);
    REQUIRE(r.size() == 3);
    CHECK(r[0].id == 20 && r[1].id == 19 && r[2].id == 18);
    CHECK(r[0].distance == -20.0f);
}

TEST(hnsw, cosine_ignores_length) {
    HnswIndex h(4, Metric::Cosine);
    auto data = random_vectors(100, 4, 61);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    std::vector<float> scaled = data[7];
    for (float& x : scaled) x *= 1000.0f;
    auto r = h.search(scaled, 1, 50);
    CHECK(r[0].id == 7 && std::fabs(r[0].distance) < 1e-5f);
}

TEST(hnsw, deterministic_same_seed) {
    auto data = clustered(800, 16, 8, 6);
    HnswIndex a(16, Metric::L2), b(16, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) {
        a.add(i, data[i]);
        b.add(i, data[i]);
    }
    CHECK(a.entry_point() == b.entry_point() && a.max_level() == b.max_level());
    bool same = true;
    for (std::size_t i = 0; i < 20; ++i) same = same && same_results(a.search(data[i * 7], 10), b.search(data[i * 7], 10));
    CHECK(same);
}

TEST(hnsw, repeated_search_identical) {
    const Fixture& fx = fixture(Metric::L2);
    auto first = fx.hnsw->search(fx.queries[0], 10, 64);
    bool same = true;
    for (int i = 0; i < 20; ++i) same = same && same_results(first, fx.hnsw->search(fx.queries[0], 10, 64));
    CHECK(same);
}

// ===========================================================================
// HnswIndex: graph structure and accuracy
// ===========================================================================

TEST(hnsw, graph_valid_all_metrics) {
    for (Metric m : kMetrics) check_graph(*fixture(m).hnsw, 0.99);
}

TEST(hnsw, recall_l2) {
    const Fixture& fx = fixture(Metric::L2);
    CHECK(recall(*fx.hnsw, *fx.flat, fx.queries, 10, 100) >= 0.95);
}

TEST(hnsw, recall_cosine) {
    const Fixture& fx = fixture(Metric::Cosine);
    CHECK(recall(*fx.hnsw, *fx.flat, fx.queries, 10, 100) >= 0.95);
}

TEST(hnsw, recall_inner_product) {
    const Fixture& fx = fixture(Metric::InnerProduct);
    CHECK(recall(*fx.hnsw, *fx.flat, fx.queries, 10, 100) >= 0.95);
}

TEST(hnsw, inner_product_graph_stays_connected) {
    // Inner product with norms that vary widely (popular items far larger), as in
    // recommendations: the graph must stay connected. The usual diversity rule let one
    // large vector prune every other candidate, leaving about 2 links per node and filtered
    // graph searches finding half the right answers.
    const std::size_t n = 20000, dim = 32, L = 8, K = 60, nq = 200;
    std::mt19937 rng(101);
    std::normal_distribution<double> nd(0, 1);
    std::vector<double> W(dim * L), C(K * L);
    for (std::size_t j = 0; j < L; ++j)
        for (std::size_t d = 0; d < dim; ++d) W[d * L + j] = nd(rng) * std::pow(double(j + 1), -0.6);
    for (double& c : C) c = nd(rng) * 3;
    auto sample = [&](float* x) {
        const std::size_t k = std::min<std::size_t>(K - 1, std::size_t(std::pow(std::uniform_real_distribution<double>(0, 1)(rng), 2.0) * double(K)));
        double z[8];
        for (std::size_t j = 0; j < L; ++j) z[j] = C[k * L + j] + nd(rng);
        const double scale = std::exp(0.6 * nd(rng));
        for (std::size_t d = 0; d < dim; ++d) {
            double v = 0;
            for (std::size_t j = 0; j < L; ++j) v += W[d * L + j] * z[j];
            x[d] = float((v + 0.1 * nd(rng)) * scale);
        }
    };
    std::vector<float> data(n * dim), q(nq * dim);
    for (std::size_t i = 0; i < n; ++i) sample(&data[i * dim]);
    for (std::size_t i = 0; i < nq; ++i) sample(&q[i * dim]);
    for (std::size_t i = 0; i < 20; ++i) std::fill(data.begin() + std::ptrdiff_t(i * 997 * dim), data.begin() + std::ptrdiff_t((i * 997 + 1) * dim), 0.0f);  // zero vectors
    std::vector<std::uint64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<Metadata> md(n);
    for (std::size_t i = 0; i < n; ++i) md[i] = Metadata().set("r", std::int64_t(i % 20));
    FlatIndex flat(dim, Metric::InnerProduct);
    flat.add_batch(ids, data, std::span<const Metadata>(md));
    HnswIndex h(dim, Metric::InnerProduct);
    h.add_batch(ids, data, std::span<const Metadata>(md));
    auto recall = [](const std::vector<SearchResult>& got, const std::vector<SearchResult>& truth) {
        std::set<std::uint64_t> t;
        for (const auto& r : truth) t.insert(r.id);
        std::size_t hit = 0;
        for (const auto& r : got) hit += t.count(r.id);
        return truth.empty() ? 1.0 : double(hit) / double(truth.size());
    };
    SearchOptions filtered;
    filtered.filter = Filter::eq("r", std::int64_t(3));  // 5%, wherever the matches are
    SearchOptions forced = filtered;
    forced.strategy = Strategy::ForceGraph;
    double plain = 0, through_graph = 0;
    for (std::size_t i = 0; i < nq; ++i) {
        const std::span<const float> query(&q[i * dim], dim);
        plain += recall(h.search(query, 10, 64), flat.search(query, 10));
        through_graph += recall(h.search(query, 10, 128, forced), flat.search(query, 10, filtered));
    }
    HealthOptions ho;
    ho.recall_sample = 0;
    const HealthReport hr = h.health(ho);
    std::printf("    mean degree %.1f, recall@10 at ef 64 %.3f, filtered through the graph %.3f\n", hr.mean_degree, plain / double(nq), through_graph / double(nq));
    CHECK(hr.mean_degree >= 10.0);                  // was about 2
    CHECK(plain / double(nq) >= 0.98);              // recall@10 at ef 64
    CHECK(through_graph / double(nq) >= 0.95);      // filtered, through the graph: was about 0.5
}

TEST(hnsw, search_among_given_ids) {
    // SearchOptions::among: only the IDs given, scored exactly, whatever the beam: equal to
    // brute force over the same set, for every metric, with and without a filter. Unknown,
    // repeated and removed IDs in the list are ignored.
    const std::size_t n = 3000, dim = 16;
    std::mt19937 rng(2401);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> data(n * dim);
    for (float& x : data) x = nd(rng);
    for (const Metric m : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
        HnswIndex h(dim, m);
        FlatIndex f(dim, m);
        for (std::size_t i = 0; i < n; ++i) {
            const Metadata md = Metadata().set("g", std::int64_t(i % 4));
            h.add(i, std::span<const float>(&data[i * dim], dim), md);
            if (i % 37 != 0) f.add(i, std::span<const float>(&data[i * dim], dim), md);
        }
        for (std::size_t i = 0; i < n; i += 37) h.remove(i);
        bool same = true;
        for (int qn = 0; qn < 40; ++qn) {
            std::vector<float> query(dim);
            for (float& x : query) x = nd(rng);
            std::vector<std::uint64_t> among;
            for (int j = 0; j < 200; ++j) among.push_back(rng() % (n + 500));  // some unknown, some repeated, some removed
            const std::set<std::uint64_t> set(among.begin(), among.end());
            SearchOptions o;
            o.among = among;
            SearchOptions ref;
            ref.predicate = [&](std::uint64_t id) { return set.count(id) > 0; };
            same = same && same_results(h.search(query, 10, 16, o), f.search(query, 10, ref));
            o.filter = ref.filter = Filter::eq("g", std::int64_t(1));
            same = same && same_results(h.search(query, 10, 16, o), f.search(query, 10, ref));
        }
        CHECK(same);
    }
    HnswIndex h(dim, Metric::L2);
    for (std::size_t i = 0; i < 500; ++i) h.add(i, std::span<const float>(&data[i * dim], dim));
    SearchOptions o;
    o.among = std::vector<std::uint64_t>{3, 7, 7, 400, 9999};
    std::vector<float> two(data.begin(), data.begin() + std::ptrdiff_t(2 * dim));
    const auto batch = h.search_batch(two, 10, 16, 2, o);  // a batch honors it too
    CHECK(batch.size() == 2 && same_results(batch[0], h.search(std::span<const float>(two.data(), dim), 10, 16, o)) && batch[0].size() == 3);
    SearchStats st;
    o.stats = &st;
    (void)h.search(std::span<const float>(two.data(), dim), 10, 16, o);
    CHECK(st.reason == PlanReason::Forced && st.distance_computations == 3);  // three known IDs, nothing else touched
    o.stats = nullptr;
    o.among = std::vector<std::uint64_t>{};
    CHECK(h.search(std::span<const float>(two.data(), dim), 10, 16, o).empty());  // an empty list: nothing
    o.among = std::vector<std::uint64_t>{1, 2};
    CHECK_THROWS_AS(std::invalid_argument, (void)h.search_range(std::span<const float>(two.data(), dim), 1.0f, kNoLimit, o));
    FlatIndex f(dim, Metric::L2);
    f.add(1, std::span<const float>(two.data(), dim));
    CHECK_THROWS_AS(std::invalid_argument, (void)f.search(std::span<const float>(two.data(), dim), 10, o));
}

TEST(hnsw, planned_writes_equal_direct_writes) {
    // add, update and upsert decide their links under the shared lock and apply them under
    // the write lock; doing it all under the write lock must give the same index, byte for
    // byte, after every change: every metric, repair on and off, with and without codes,
    // with removals freeing slots for later changes (a removed node's slot taken by a new
    // version changed what a list entry meant: an update's repair, decided ahead, was then
    // applied wrongly, found by r12).
    auto bytes_of = [](const HnswIndex& h) {
        std::ostringstream out;
        h.save(out);
        return out.str();
    };
    std::mt19937 rng(2525);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> data(400, std::vector<float>(8));
    for (auto& v : data) for (float& x : v) x = nd(rng);
    for (const Metric m : {Metric::L2, Metric::Cosine, Metric::InnerProduct})
        for (const bool repair : {true, false})
            for (const bool codes : {false, true}) {
                HnswParams p;
                p.repair_on_remove = repair;
                if (codes) {
                    p.quantization.codec = CodecKind::SQ8;
                    p.quantization.train_after = 64;
                }
                HnswIndex direct(8, m, p), planned(8, m, p);
                auto both = [&](auto&& op) {
                    testing::set_insert_planning(false);
                    op(direct);
                    testing::set_insert_planning(true);
                    op(planned);
                };
                std::mt19937 r(7);
                bool same = true;
                int first = -1;
                for (int step = 0; step < 1200 && same; ++step) {
                    const std::uint64_t id = r() % 300;
                    const std::size_t row = r() % 400;
                    const Metadata md = Metadata().set("g", std::int64_t(r() % 5));
                    switch (r() % 6) {
                        case 0: both([&](HnswIndex& h) { if (!h.contains(id)) h.add(id, data[row], md); }); break;
                        case 1: case 2: both([&](HnswIndex& h) { (void)h.upsert(id, data[row], md); }); break;
                        case 3: both([&](HnswIndex& h) { (void)h.upsert(id, data[id % 400]); }); break;  // the same vector again
                        case 4: both([&](HnswIndex& h) { (void)h.update(id, data[row]); }); break;
                        default: both([&](HnswIndex& h) { (void)h.remove(id); }); break;
                    }
                    if ((step & 15) == 15 || step == 1199) {
                        same = bytes_of(direct) == bytes_of(planned);
                        if (!same) first = step;
                    }
                }
                if (!same) std::printf("    metric %d, repair %d, codes %d: first difference at step %d\n", int(m), int(repair), int(codes), first);
                CHECK(same);
            }
    testing::set_insert_planning(true);
}

TEST(hnsw, upsert_plan_used_only_where_it_holds) {
    // upsert(id, vector, plan) applies a plan made by plan_upsert only if it is this index's,
    // for this ID, with nothing changed in between; otherwise it inserts directly. Either way
    // the index must equal one built by direct insertions, byte for byte.
    auto bytes_of = [](const HnswIndex& h) {
        std::ostringstream out;
        h.save(out);
        return out.str();
    };
    std::mt19937 rng(2626);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> data(300, std::vector<float>(8));
    for (auto& v : data) for (float& x : v) x = nd(rng);
    for (const Metric m : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
        HnswIndex direct(8, m), planned(8, m), other(8, m);
        for (std::uint64_t i = 0; i < 200; ++i) {
            direct.add(i, data[i]);
            planned.add(i, data[i]);
            other.add(i, data[i]);
        }
        std::mt19937 r(9);
        for (int step = 0; step < 300; ++step) {
            const std::uint64_t id = r() % 260, other_id = r() % 260;
            const std::size_t row = r() % 300, other_row = r() % 300;
            const int kind = static_cast<int>(r() % 5);
            HnswIndex::UpsertPlan plan;
            if (kind == 4) {  // stale with the same slot: reorder() renumbers every node in place
                plan = planned.plan_upsert(id, data[row]);
                (void)direct.reorder();
                (void)planned.reorder();
            } else if (kind == 0) {  // stale: another change between planning and applying
                plan = planned.plan_upsert(id, data[row]);
                (void)direct.upsert(other_id, data[other_row]);
                (void)planned.upsert(other_id, data[other_row]);
            } else if (kind == 1) {
                plan = planned.plan_upsert(other_id, data[row]);  // another ID's plan
            } else if (kind == 2) {
                plan = other.plan_upsert(id, data[row]);  // another index's plan
            } else {
                plan = planned.plan_upsert(id, data[row]);  // a plan that holds
            }
            (void)direct.upsert(id, data[row]);
            (void)planned.upsert(id, data[row], plan);
            if (step % 25 == 0) CHECK(bytes_of(direct) == bytes_of(planned));
        }
        CHECK(bytes_of(direct) == bytes_of(planned));
        const HnswIndex::UpsertPlan empty;  // an empty plan: inserted directly
        (void)direct.upsert(999, data[0]);
        (void)planned.upsert(999, data[0], empty);
        CHECK(bytes_of(direct) == bytes_of(planned));
    }
}

TEST(hnsw, among_stops_at_a_deadline) {
    // An among search over many IDs checks the deadline every 256 rows: a passed deadline (or a
    // set cancel flag) stops it early, with valid results from the list only. Also: an update
    // with metadata and an invalid vector, which has no plan, is refused.
    auto data = random_vectors(700, 8, 4321);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 700; ++i) h.add(i, data[i], Metadata().set("g", std::int64_t(i % 4)));
    std::vector<std::uint64_t> among;
    for (std::uint64_t i = 0; i < 600; ++i) among.push_back(i);
    for (const bool by_cancel : {false, true}) {
        SearchOptions o;
        o.among = among;
        o.filter = Filter::ne("g", std::int64_t(3));
        std::atomic<bool> cancel{true};
        if (by_cancel) o.cancel = &cancel;
        else o.deadline = std::chrono::steady_clock::now();
        SearchStats stats;
        o.stats = &stats;
        const auto found = h.search(data[650], 10, 64, o);
        CHECK(stats.stopped_early);
        for (const auto& r : found) CHECK(r.id < 600 && r.id % 4 != 3);
    }
    std::vector<float> bad(8, 0.5f);
    bad[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(std::invalid_argument, h.update(1, bad, Metadata()));
    CHECK(h.get_vector(1).has_value());
}

TEST(hnsw, recall_grows_with_ef) {
    const Fixture& fx = fixture(Metric::L2);
    const double low = recall(*fx.hnsw, *fx.flat, fx.queries, 10, 10);
    const double high = recall(*fx.hnsw, *fx.flat, fx.queries, 10, 400);
    CHECK(high >= low);
    CHECK(high >= 0.99);
}

TEST(hnsw, recall_at_k1_and_k50) {
    const Fixture& fx = fixture(Metric::L2);
    CHECK(recall(*fx.hnsw, *fx.flat, fx.queries, 1, 64) >= 0.95);
    CHECK(recall(*fx.hnsw, *fx.flat, fx.queries, 50, 200) >= 0.95);
}

TEST(hnsw, level_distribution) {
    HnswIndex h(16, Metric::L2, HnswParams{16, 32, 7, true, {}});
    auto data = clustered(4000, 16, 4, 8);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    std::size_t upper = 0;
    for (NodeId n = 0; n < 4000; ++n) upper += h.storage().graph().level(n) > 0;
    const double fraction = double(upper) / 4000.0;  // expected 1/16 = 0.0625
    CHECK(fraction > 0.045 && fraction < 0.08);
    CHECK(h.max_level() >= 1);
}

TEST(hnsw, storage_in_sync) {
    const Fixture& fx = fixture(Metric::L2);
    const Storage& st = fx.hnsw->storage();
    CHECK(st.size() == 3000 && st.ids().size() == 3000 && st.graph().size() == 3000);
    CHECK(fx.hnsw->size() == 3000);
}

TEST(hnsw, param_minimal_M) {
    // M = 2 builds a valid but sparse graph (measured: ~90% reachable, recall ~0.74).
    auto data = clustered(600, 16, 6, 50);
    auto queries = clustered(40, 16, 6, 51);
    HnswIndex h(16, Metric::L2, HnswParams{2, 200, 1, true, {}});
    FlatIndex f(16, Metric::L2);
    fill(h, f, data);
    check_graph(h, 0.80);
    CHECK(recall(h, f, queries, 10, 100) >= 0.60);
}

TEST(hnsw, param_minimal_ef_construction) {
    // ef_construction = 1 builds greedily (measured recall ~0.66).
    auto data = clustered(600, 16, 6, 50);
    auto queries = clustered(40, 16, 6, 51);
    HnswIndex h(16, Metric::L2, HnswParams{16, 1, 1, true, {}});
    FlatIndex f(16, Metric::L2);
    fill(h, f, data);
    check_graph(h, 0.99);
    CHECK(recall(h, f, queries, 10, 100) >= 0.50);
}

TEST(hnsw, param_large_M) {
    auto data = clustered(600, 16, 6, 50);
    auto queries = clustered(40, 16, 6, 51);
    HnswIndex h(16, Metric::L2, HnswParams{64, 200, 1, true, {}});
    FlatIndex f(16, Metric::L2);
    fill(h, f, data);
    check_graph(h, 0.999);
    CHECK(recall(h, f, queries, 10, 100) >= 0.99);
}

TEST(hnsw, param_other_seeds) {
    auto data = clustered(600, 16, 6, 50);
    auto queries = clustered(40, 16, 6, 51);
    FlatIndex f(16, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
    for (std::uint64_t seed : {0ull, 777ull, 123456789ull}) {
        HnswIndex h(16, Metric::L2, HnswParams{16, 200, seed, true, {}});
        for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
        check_graph(h, 0.99);
        CHECK(recall(h, f, queries, 10, 100) >= 0.95);
    }
}

TEST(hnsw, identical_vectors_harmless) {
    // Not every copy can stay reachable (fixed link slots), but copies must not
    // damage the rest of the graph.
    HnswIndex h(8, Metric::L2);
    std::vector<float> same(8, 0.5f);
    auto noise = random_vectors(200, 8, 60);
    for (std::uint64_t i = 0; i < 200; ++i) {
        h.add(i, same);             // IDs 0..199: identical
        h.add(1000 + i, noise[i]);  // IDs 1000..1199: random
    }
    auto r = h.search(same, 10, 100);
    CHECK(r.size() == 10);
    bool copies = true;
    for (const auto& x : r) copies = copies && x.id < 200 && x.distance == 0.0f;
    CHECK(copies);
    check_graph(h, 0.70);
    bool found = true;
    for (std::uint64_t i = 0; i < 200; ++i) {
        auto self = h.search(noise[i], 1, 100);
        found = found && self.size() == 1 && self[0].id == 1000 + i && self[0].distance == 0.0f;
    }
    CHECK(found);
}

TEST(hnsw, all_identical_vectors) {
    HnswIndex h(4, Metric::L2);
    for (std::uint64_t i = 0; i < 100; ++i) h.add(i, std::vector<float>{1, 2, 3, 4});
    auto r = h.search(std::vector<float>{1, 2, 3, 4}, 5, 50);
    CHECK(!r.empty());
    for (const auto& x : r) CHECK(x.distance == 0.0f);
    check_results(h, r);
}

// ===========================================================================
// HnswIndex: removal
// ===========================================================================

TEST(hnsw, remove_semantics) {
    HnswIndex h(2, Metric::L2);
    h.add(1, std::vector<float>{0, 0});
    h.add(2, std::vector<float>{1, 1});
    CHECK(h.remove(1));
    CHECK(!h.contains(1) && h.contains(2) && h.size() == 1);
    CHECK(!h.remove(1) && !h.remove(999));
    CHECK(h.capacity() == 2 && h.deleted_count() == 1);  // slot kept for reuse
    h.add(3, std::vector<float>{2, 2});
    CHECK(h.capacity() == 2 && h.deleted_count() == 0);  // ...and reused
}

TEST(hnsw, removed_never_returned) {
    auto data = clustered(400, 8, 4, 70);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::size_t i = 0; i < 400; i += 5) h.remove(i);
    bool ok = true;
    for (std::size_t i = 0; i < 400; i += 5)
        for (const auto& x : h.search(data[i], 10, 100)) ok = ok && x.id % 5 != 0;
    CHECK(ok);
}

TEST(hnsw, remove_entry_point) {
    auto data = clustered(500, 8, 4, 71);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::L2);
    fill(h, f, data);
    const std::uint64_t entry_id = h.storage().ids().external(h.entry_point());
    CHECK(h.remove(entry_id));
    f.remove(entry_id);
    CHECK(!h.contains(entry_id));
    CHECK(recall(h, f, clustered(30, 8, 4, 72), 10, 100) >= 0.95);
}

TEST(hnsw, remove_quarter_recall) {
    auto data = clustered(2000, 32, 10, 4);
    auto queries = clustered(50, 32, 10, 5);
    HnswIndex h(32, Metric::L2);
    FlatIndex f(32, Metric::L2);
    fill(h, f, data);
    for (std::size_t i = 0; i < data.size(); i += 4) {
        h.remove(i);
        f.remove(i);
    }
    CHECK(h.size() == f.size() && h.size() == 1500);
    CHECK(recall(h, f, queries, 10, 100) >= 0.95);
    for (const auto& q : queries) check_results(h, h.search(q, 10, 100));
}

TEST(hnsw, remove_all_but_one) {
    auto data = clustered(400, 8, 4, 70);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 400; ++i)
        if (i != 123) h.remove(i);
    CHECK(h.size() == 1);
    auto r = h.search(data[0], 10, 400);
    CHECK(r.size() == 1 && r[0].id == 123);
}

TEST(hnsw, remove_all_then_add) {
    auto data = clustered(200, 8, 4, 73);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 200; ++i) h.remove(i);
    CHECK(h.size() == 0 && h.search(data[0], 5).empty());
    CHECK(h.entry_point() == kEmpty && h.max_level() == -1);  // as in a new index
    CHECK(h.capacity() == 200);                               // slots kept for reuse
    h.add(5000, data[0]);
    h.add(5001, data[1]);
    CHECK(h.capacity() == 200);  // reused, not appended
    auto r = h.search(data[0], 5, 100);
    CHECK(r.size() == 2 && r[0].id == 5000);
    check_graph(h, 1.0);
}

TEST(hnsw, new_nodes_do_not_link_to_removed) {
    // Rewritten for slot reuse: new vectors take freed slots, so they are found
    // through their user IDs. 100 removed, 50 slots reused, 50 stay removed.
    auto data = clustered(350, 16, 6, 74);
    HnswIndex h(16, Metric::L2);
    for (std::size_t i = 0; i < 300; ++i) h.add(i, data[i]);
    for (std::size_t i = 0; i < 300; i += 3) h.remove(i);
    for (std::size_t i = 300; i < 350; ++i) h.add(i, data[i]);
    CHECK(h.capacity() == 300 && h.deleted_count() == 50);
    const Storage& st = h.storage();
    bool ok = true;
    for (std::uint64_t id = 300; id < 350; ++id) {
        const NodeId node = *st.ids().find(id);
        for (int l = 0; l <= st.graph().level(node); ++l)
            for (NodeId nb : st.graph().links(node, l)) {
                if (nb == kEmpty) break;
                ok = ok && !st.ids().is_deleted(nb);
            }
    }
    CHECK(ok);
    check_graph(h, 0.99);
}

TEST(hnsw, remove_and_readd_recall) {
    auto data = clustered(1500, 16, 8, 75);
    auto queries = clustered(40, 16, 8, 76);
    HnswIndex h(16, Metric::L2);
    FlatIndex f(16, Metric::L2);
    for (std::size_t i = 0; i < 1000; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    for (std::size_t i = 0; i < 1000; i += 2) {
        h.remove(i);
        f.remove(i);
    }
    for (std::size_t i = 1000; i < 1500; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(h.size() == 1000);
    CHECK(recall(h, f, queries, 10, 100) >= 0.95);
    check_graph(h, 0.99);
}

TEST(hnsw, growing_past_the_visited_lists_other_form) {
    // Visited lists change form above kBitsetThreshold nodes. An insertion decided ahead marks its
    // own node, which lies beyond the stored ones: crossing the threshold, the list was prepared in
    // one form and reset to the other, too small for that mark (a write past its end, seen with
    // AddressSanitizer). Loaded anew each time: a list used before may have room to spare.
    constexpr std::size_t kLimit = VisitedList::kBitsetThreshold;
    HnswParams p;
    p.M = 2;
    p.ef_construction = 2;
    std::vector<float> values(kLimit + 300);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = float(i * 7919 % values.size());
    const auto add = [&](HnswIndex& h, std::size_t from, std::size_t to, std::size_t threads) {
        h.add_batch(id_range(from, to - from), std::span<const float>(values).subspan(from, to - from), threads);
    };
    HnswIndex first(1, Metric::L2, p);
    add(first, 0, kLimit - 40, 4);
    std::istringstream below(save_bytes(first));
    const auto batch = HnswIndex::load(below);
    add(*batch, kLimit - 40, values.size(), 1);  // one batch across
    CHECK(batch->size() == values.size());
    add(first, kLimit - 40, kLimit, 1);
    std::istringstream at(save_bytes(first));
    const auto single = HnswIndex::load(at);
    for (std::size_t i = kLimit; i < kLimit + 3; ++i) single->add(i, std::span(&values[i], 1));  // one by one
    CHECK(single->size() == kLimit + 3);
    for (const HnswIndex* h : {batch.get(), single.get()}) CHECK(h->search(std::span(&values[kLimit], 1), 5, 100).size() == 5);
}

TEST(hnsw, every_metric_and_codec_from_the_codes) {
    // The graph search has a loop of its own for each kind of code. With a beam as wide as the
    // index it must return what an exhaustive scan of the same codes does.
    const std::size_t n = 600, dim = 37;
    const auto data = clustered(n, dim, 8, 9201);
    const auto queries = clustered(12, dim, 8, 9202);
    for (const Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine, Metric::L1})
        for (const CodecKind c : {CodecKind::SQ8, CodecKind::Binary, CodecKind::PQ, CodecKind::PQ4, CodecKind::F16, CodecKind::BF16,
                                  CodecKind::RaBitQ, CodecKind::RaBitQ2, CodecKind::RaBitQ4}) {
            if (m == Metric::L1 && is_rabitq(c)) continue;
            QuantizationParams q;
            q.codec = c;
            q.train_after = 300;
            q.keep_full_vectors = false;
            HnswParams hp;
            hp.quantization = q;
            HnswIndex h(dim, m, hp);
            FlatIndex f(dim, m, Schema::dynamic(), q);
            for (std::size_t i = 0; i < n; ++i) {
                h.add(i, data[i]);
                f.add(i, data[i]);
            }
            std::size_t found = 0;
            bool distances = true;
            for (const auto& v : queries) {
                const auto a = h.search(v, 10, n);
                const auto b = f.search(v, 10);
                CHECK(a.size() == 10 && b.size() == 10);
                for (std::size_t i = 0; i < 10; ++i) {
                    distances = distances && std::fabs(a[i].distance - b[i].distance) <= 1e-3f * (1.0f + std::fabs(b[i].distance));
                    for (const auto& r : b) found += r.id == a[i].id;
                }
            }
            CHECK(distances);
            CHECK(found >= 117);  // of 120: equal distances may order differently
        }
}
