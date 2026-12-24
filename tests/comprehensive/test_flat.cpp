/**
 * @file test_flat.cpp
 * @brief Tests of the group "flat" (run: test_comprehensive --group flat).
 */
#include "helpers.h"

// ===========================================================================
// FlatIndex
// ===========================================================================

TEST(flat, rejects_zero_dim) {
    CHECK_THROWS_AS(std::invalid_argument, FlatIndex bad(0, Metric::L2));
}

TEST(flat, accessors) {
    FlatIndex f(7, Metric::Cosine);
    CHECK(f.dim() == 7 && f.metric() == Metric::Cosine && f.size() == 0);
}

TEST(flat, matches_reference_all_metrics) {
    const std::size_t dim = 37;  // not a multiple of 16, so padding is exercised
    auto data = random_vectors(500, dim, 1);
    auto queries = random_vectors(20, dim, 2);
    std::vector<bool> removed(data.size(), false);
    for (Metric m : kMetrics) {
        FlatIndex f(dim, m);
        for (std::size_t i = 0; i < data.size(); ++i) f.add(1000 + i, data[i]);
        for (const auto& q : queries)
            for (std::size_t k : std::initializer_list<std::size_t>{1, 10, 50, 500})
                CHECK(same_results(f.search(q, k), reference_search(data, removed, q, m, k, 1000)));
    }
}

TEST(flat, results_sorted_unique_live) {
    auto data = random_vectors(300, 16, 3);
    for (Metric m : kMetrics) {
        FlatIndex f(16, m);
        for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
        for (std::size_t i = 0; i < 10; ++i) check_results(f, f.search(data[i], 50));
    }
}

TEST(flat, self_query_is_first) {
    auto data = random_vectors(200, 24, 4);
    FlatIndex f(24, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
    bool ok = true;
    for (std::size_t i = 0; i < data.size(); ++i) {
        auto r = f.search(data[i], 1);
        ok = ok && r[0].id == i && r[0].distance == 0.0f;
    }
    CHECK(ok);
}

TEST(flat, dim_one_ties_by_insertion) {
    FlatIndex f(1, Metric::L2);
    f.add(5, std::vector<float>{5});
    f.add(1, std::vector<float>{1});
    f.add(3, std::vector<float>{3});
    auto r = f.search(std::vector<float>{2}, 3);
    REQUIRE(r.size() == 3);
    CHECK(r[0].id == 1 && r[1].id == 3 && r[2].id == 5);  // 1 and 3 tie at distance 1
    CHECK(r[0].distance == 1.0f && r[1].distance == 1.0f && r[2].distance == 9.0f);
}

TEST(flat, identical_vectors_in_insertion_order) {
    FlatIndex f(4, Metric::L2);
    for (std::uint64_t i = 0; i < 10; ++i) f.add(100 - i, std::vector<float>{1, 1, 1, 1});
    auto r = f.search(std::vector<float>{1, 1, 1, 1}, 10);
    bool ok = r.size() == 10;
    for (std::size_t i = 0; ok && i < 10; ++i) ok = r[i].id == 100 - i && r[i].distance == 0.0f;
    CHECK(ok);
}

TEST(flat, empty_index) {
    FlatIndex f(4, Metric::L2);
    CHECK(f.search(std::vector<float>{1, 2, 3, 4}, 5).empty());
    CHECK(!f.contains(0) && !f.remove(0));
}

TEST(flat, k_zero) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    CHECK(f.search(std::vector<float>{0, 0}, 0).empty());
}

TEST(flat, k_larger_than_size) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    f.add(2, std::vector<float>{1, 1});
    auto r = f.search(std::vector<float>{0, 0}, 100);
    CHECK(r.size() == 2 && r[0].id == 1 && r[1].id == 2);
}

TEST(flat, huge_k) {
    FlatIndex f(2, Metric::L2);
    for (std::uint64_t i = 0; i < 10; ++i) f.add(i, std::vector<float>{float(i), 0});
    CHECK(f.search(std::vector<float>{0, 0}, kHuge).size() == 10);
}

TEST(flat, wrong_dim_rejected) {
    FlatIndex f(3, Metric::L2);
    CHECK_THROWS_AS(std::invalid_argument, f.search(std::vector<float>(2), 1));  // even when empty
    CHECK_THROWS_AS(std::invalid_argument, f.add(1, std::vector<float>(2)));
    CHECK_THROWS_AS(std::invalid_argument, f.add(1, std::vector<float>(4)));
    f.add(1, std::vector<float>(3, 0.0f));
    CHECK_THROWS_AS(std::invalid_argument, f.search(std::vector<float>(4), 1));
    CHECK(f.size() == 1);
}

TEST(flat, nan_inf_rejected) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    for (float bad : {kNaN, kInf, -kInf}) {
        CHECK_THROWS_AS(std::invalid_argument, f.add(2, std::vector<float>{bad, 0}));
        CHECK_THROWS_AS(std::invalid_argument, f.search(std::vector<float>{0, bad}, 1));
    }
    CHECK(f.size() == 1 && !f.contains(2));
    CHECK(f.search(std::vector<float>{0, 0}, 1)[0].id == 1);
}

TEST(flat, duplicate_rejected) {
    FlatIndex f(2, Metric::L2);
    f.add(7, std::vector<float>{0, 0});
    CHECK_THROWS_AS(std::invalid_argument, f.add(7, std::vector<float>{5, 5}));
    CHECK(f.size() == 1);
    CHECK(f.search(std::vector<float>{0, 0}, 1)[0].distance == 0.0f);  // original kept
}

TEST(flat, removed_id_reusable) {
    // Changed by real deletion: a removed ID can be added again.
    FlatIndex f(2, Metric::L2);
    f.add(7, std::vector<float>{0, 0});
    f.remove(7);
    CHECK_NOTHROW(f.add(7, std::vector<float>{5, 5}));
    CHECK(f.size() == 1 && f.contains(7));
    auto r = f.search(std::vector<float>{5, 5}, 1);
    CHECK(r[0].id == 7 && r[0].distance == 0.0f);
}

TEST(flat, remove_semantics) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    f.add(2, std::vector<float>{1, 1});
    CHECK(f.contains(1) && f.size() == 2);
    CHECK(f.remove(1));
    CHECK(!f.contains(1) && f.contains(2) && f.size() == 1);
    CHECK(!f.remove(1));     // already removed
    CHECK(!f.remove(999));   // never existed
    CHECK(f.size() == 1);
}

TEST(flat, removed_never_returned) {
    auto data = random_vectors(200, 16, 3);
    auto queries = random_vectors(10, 16, 4);
    FlatIndex f(16, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(1000 + i, data[i]);
    std::vector<bool> removed(data.size(), false);
    for (std::size_t i = 0; i < data.size(); i += 3) {
        f.remove(1000 + i);
        removed[i] = true;
    }
    CHECK(f.size() == 200 - 67);
    for (const auto& q : queries) {
        auto got = f.search(q, 20);
        // Swap-with-last reorders internal positions, so compare tie-tolerantly.
        CHECK(same_results(tie_sorted(got), tie_sorted(reference_search(data, removed, q, Metric::L2, 20, 1000))));
        check_results(f, got);
    }
}

TEST(flat, remove_all_then_add) {
    FlatIndex f(2, Metric::L2);
    for (std::uint64_t i = 0; i < 5; ++i) f.add(i, std::vector<float>{float(i), 0});
    for (std::uint64_t i = 0; i < 5; ++i) CHECK(f.remove(i));
    CHECK(f.size() == 0 && f.search(std::vector<float>{0, 0}, 3).empty());
    f.add(100, std::vector<float>{9, 9});
    auto r = f.search(std::vector<float>{0, 0}, 3);
    CHECK(r.size() == 1 && r[0].id == 100);
}

TEST(flat, inner_product_order) {
    FlatIndex f(2, Metric::InnerProduct);
    for (std::uint64_t i = 1; i <= 3; ++i) f.add(i, std::vector<float>{float(i), 0});
    auto r = f.search(std::vector<float>{1, 0}, 3);
    REQUIRE(r.size() == 3);
    CHECK(r[0].id == 3 && r[0].distance == -3.0f);
    CHECK(r[1].id == 2 && r[1].distance == -2.0f);
    CHECK(r[2].id == 1 && r[2].distance == -1.0f);
}

TEST(flat, cosine_ignores_length) {
    FlatIndex f(3, Metric::Cosine);
    f.add(1, std::vector<float>{1, 0, 0});
    f.add(2, std::vector<float>{0, 5, 0});
    auto r = f.search(std::vector<float>{0, 0.1f, 0}, 2);
    CHECK(r[0].id == 2 && std::fabs(r[0].distance) < 1e-6f);
    CHECK(r[1].id == 1 && std::fabs(r[1].distance - 1.0f) < 1e-6f);
}

TEST(flat, cosine_zero_vectors) {
    FlatIndex f(2, Metric::Cosine);
    f.add(1, std::vector<float>{3, 4});
    f.add(2, std::vector<float>{0, 0});
    auto r = f.search(std::vector<float>{0, 0}, 2);
    CHECK(r[0].distance == 1.0f && r[1].distance == 1.0f);  // zero query: 1 to everything
    r = f.search(std::vector<float>{6, 8}, 2);
    CHECK(r[0].id == 1 && r[1].id == 2 && r[1].distance == 1.0f);  // zero stored: 1
}

TEST(flat, extreme_ids) {
    FlatIndex f(2, Metric::L2);
    f.add(0, std::vector<float>{0, 0});
    f.add(kMaxId, std::vector<float>{1, 1});
    CHECK(f.search(std::vector<float>{1, 1}, 1)[0].id == kMaxId);
    CHECK(f.search(std::vector<float>{0, 0}, 1)[0].id == 0);
    CHECK(f.remove(kMaxId) && !f.contains(kMaxId));
}

TEST(flat, high_dimension) {
    auto data = random_vectors(30, 1536, 5);
    std::vector<bool> removed(30, false);
    for (Metric m : kMetrics) {
        FlatIndex f(1536, m);
        for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
        CHECK(same_results(f.search(data[3], 10), reference_search(data, removed, data[3], m, 10, 0)));
    }
}

TEST(flat, many_vectors) {
    auto data = random_vectors(5000, 8, 6);
    FlatIndex f(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
    CHECK(f.size() == 5000);
    auto r = f.search(data[4321], 5);
    CHECK(r[0].id == 4321 && r.size() == 5);
    check_results(f, r);
}
