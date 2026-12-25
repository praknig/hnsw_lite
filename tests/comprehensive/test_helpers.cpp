/**
 * @file test_helpers.cpp
 * @brief Tests of the group "helpers" (run: test_comprehensive --group helpers).
 */
#include "helpers.h"

// ===========================================================================
// Layer 3 helpers: Candidate and TopK
// ===========================================================================

TEST(helpers, candidate_ordering) {
    CHECK((Candidate{1.0f, 5} < Candidate{2.0f, 1}));   // distance first
    CHECK((Candidate{1.0f, 1} < Candidate{1.0f, 2}));   // then id
    CHECK(!(Candidate{1.0f, 2} < Candidate{1.0f, 2}));  // not less than itself
    CHECK((Candidate{2.0f, 0} > Candidate{1.0f, 9}));
    CHECK((Candidate{-1.0f, 9} < Candidate{0.0f, 0}));  // negative distances (inner product)
    CHECK(!(Candidate{1.0f, 5} < Candidate{1.0f, 3}));  // equal distance, larger id
}

TEST(helpers, topk_keeps_best_sorted) {
    TopK top(3);
    const float distances[] = {5, 1, 4, 2, 3, 0.5f, 9};
    for (NodeId i = 0; i < 7; ++i) top.push({distances[i], i});
    auto best = top.take_sorted();
    REQUIRE(best.size() == 3);
    CHECK(best[0].id == 5 && best[1].id == 1 && best[2].id == 3);  // 0.5, 1, 2
}

TEST(helpers, topk_state) {
    TopK top(2);
    CHECK(top.size() == 0 && !top.full() && std::isinf(top.worst_distance()));
    top.push({3.0f, 1});
    CHECK(top.size() == 1 && !top.full() && top.worst_distance() == 3.0f);
    top.push({1.0f, 2});
    CHECK(top.full() && top.worst_distance() == 3.0f);
    top.push({2.0f, 3});
    CHECK(top.worst_distance() == 2.0f);
}

TEST(helpers, topk_rejects_worse) {
    TopK top(2);
    top.push({1.0f, 1});
    top.push({2.0f, 2});
    CHECK(!top.push({7.0f, 3}));
    CHECK(top.push({0.5f, 4}));
}

TEST(helpers, topk_ties_by_id) {
    TopK ties(2);
    ties.push({1.0f, 5});
    ties.push({1.0f, 7});
    CHECK(ties.push({1.0f, 6}));   // beats {1, 7}
    CHECK(!ties.push({1.0f, 9}));  // loses to both
    auto t = ties.take_sorted();
    CHECK(t[0].id == 5 && t[1].id == 6);
}

TEST(helpers, topk_k_zero) {
    TopK none(0);
    CHECK(!none.push({1.0f, 1}));
    CHECK(none.take_sorted().empty() && none.full());
}

TEST(helpers, topk_k_one) {
    TopK one(1);
    for (NodeId i = 0; i < 10; ++i) one.push({float(10 - i), i});
    auto best = one.take_sorted();
    CHECK(best.size() == 1 && best[0].id == 9);
}

TEST(helpers, topk_huge_k) {
    TopK huge(kHuge);
    for (NodeId i = 0; i < 3; ++i) huge.push({float(i), i});
    CHECK(huge.size() == 3 && !huge.full());
    CHECK(huge.take_sorted().size() == 3);
}

TEST(helpers, topk_infinity) {
    TopK top(1);
    top.push({kInf, 1});
    top.push({1.0f, 2});
    CHECK(top.take_sorted()[0].id == 2);
    TopK all_inf(1);
    all_inf.push({kInf, 8});
    all_inf.push({kInf, 3});
    CHECK(all_inf.take_sorted()[0].id == 3);  // tie: smaller id
}

TEST(helpers, topk_take_empties_and_reuse) {
    TopK top(2);
    top.push({1.0f, 1});
    CHECK(top.take_sorted().size() == 1);
    CHECK(top.take_sorted().empty() && top.size() == 0);
    top.push({5.0f, 9});
    CHECK(top.size() == 1 && top.take_sorted()[0].id == 9);
}

TEST(helpers, topk_matches_full_sort) {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    std::vector<Candidate> all;
    TopK top(37);
    for (NodeId i = 0; i < 10000; ++i) {
        Candidate c{dist(rng), i};
        all.push_back(c);
        top.push(c);
    }
    std::sort(all.begin(), all.end());
    auto got = top.take_sorted();
    REQUIRE(got.size() == 37);
    bool same = true;
    for (std::size_t i = 0; i < 37; ++i) same = same && got[i].id == all[i].id;
    CHECK(same);
}

// ===========================================================================
// Layer 3 helpers: PreparedVector
// ===========================================================================

TEST(helpers, prepared_alignment_and_stride) {
    PreparedVector p(5), one(1), big(100);
    CHECK(p.stride() == 16 && p.dim() == 5 && aligned(p.data()));
    CHECK(one.stride() == 16 && big.stride() == 112);
    CHECK(p.values().size() == 5 && p.padded().size() == 16);
}

TEST(helpers, prepared_l2_and_ip_copy_unchanged) {
    PreparedVector p(3);
    p.prepare(std::vector<float>{3, 4, 5}, Metric::L2);
    CHECK(p.values()[0] == 3.0f && p.values()[2] == 5.0f);
    p.prepare(std::vector<float>{3, 4, 5}, Metric::InnerProduct);
    CHECK(p.values()[0] == 3.0f && p.values()[2] == 5.0f);
}

TEST(helpers, prepared_cosine_normalized) {
    PreparedVector p(2);
    p.prepare(std::vector<float>{3, 4}, Metric::Cosine);
    CHECK(std::fabs(p.values()[0] - 0.6f) < 1e-6f && std::fabs(p.values()[1] - 0.8f) < 1e-6f);
}

TEST(helpers, prepared_padding_zero_after_reuse) {
    PreparedVector p(5);
    for (int i = 0; i < 10; ++i) p.prepare(std::vector<float>(5, float(i + 1)), Metric::L2);
    bool zero = true;
    for (std::size_t i = 5; i < p.padded().size(); ++i) zero = zero && p.padded()[i] == 0.0f;
    CHECK(zero);
}

TEST(helpers, prepared_rejects_wrong_dim_unchanged) {
    PreparedVector p(3);
    p.prepare(std::vector<float>{1, 2, 3}, Metric::L2);
    CHECK_THROWS_AS(std::invalid_argument, p.prepare(std::vector<float>{9, 9}, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, p.prepare(std::vector<float>{9, 9, 9, 9}, Metric::L2));
    CHECK(p.values()[0] == 1.0f && p.values()[2] == 3.0f);
}

TEST(helpers, prepared_rejects_nan_inf_unchanged) {
    PreparedVector p(3);
    p.prepare(std::vector<float>{1, 2, 3}, Metric::L2);
    for (float bad : {kNaN, kInf, -kInf})
        for (Metric m : kMetrics)
            CHECK_THROWS_AS(std::invalid_argument, p.prepare(std::vector<float>{1, bad, 3}, m));
    CHECK(p.values()[0] == 1.0f && p.values()[1] == 2.0f && p.values()[2] == 3.0f);
}

TEST(helpers, prepared_rejects_zero_dim) {
    CHECK_THROWS_AS(std::invalid_argument, PreparedVector bad(0));
}

TEST(helpers, prepared_zero_vector_cosine) {
    PreparedVector p(3);
    p.prepare(std::vector<float>{0, 0, 0}, Metric::Cosine);
    bool zero = true;
    for (float x : p.values()) zero = zero && x == 0.0f;
    CHECK(zero);
}

TEST(helpers, prepared_tiny_vector_cosine) {
    PreparedVector p(3);
    p.prepare(std::vector<float>{1e-40f, 0, 0}, Metric::Cosine);
    CHECK(std::fabs(p.values()[0] - 1.0f) < 1e-6f);
}

TEST(helpers, prepared_finite_extremes_accepted) {
    PreparedVector p(3);
    const float max = std::numeric_limits<float>::max();
    CHECK_NOTHROW(p.prepare(std::vector<float>{max, -max, -0.0f}, Metric::L2));
    CHECK(p.values()[0] == max && std::signbit(p.values()[2]));
    CHECK_NOTHROW(p.prepare(std::vector<float>{std::numeric_limits<float>::denorm_min(), 0, 0},
                            Metric::L2));
}

// ===========================================================================
// Layer 3 helpers: VisitedList and VisitedListPool
// ===========================================================================

TEST(helpers, visited_basic) {
    VisitedList v;
    v.reset(10);
    CHECK(v.visit(3));
    CHECK(!v.visit(3));
    CHECK(v.visited(3) && !v.visited(4));
}

TEST(helpers, visited_reset_clears) {
    VisitedList v;
    v.reset(10);
    v.visit(3);
    v.reset(10);
    CHECK(!v.visited(3) && v.visit(3));
}

TEST(helpers, visited_growth) {
    VisitedList v;
    v.reset(0);
    v.reset(5);
    CHECK(v.visit(4));
    v.reset(20);
    CHECK(v.visit(19) && !v.visited(4));
}

TEST(helpers, visited_epoch_wrap) {
    VisitedList v;
    v.reset(20);
    v.set_epoch_for_testing(0xFFFFFFFFu);
    v.visit(7);
    v.reset(20);  // wraps: array cleared, epoch restarts at 1
    CHECK(!v.visited(7) && !v.visited(19));
    CHECK(v.visit(7));
}

TEST(helpers, visited_many_resets) {
    VisitedList v;
    bool ok = true;
    for (int i = 0; i < 1000; ++i) {
        v.reset(5);
        ok = ok && !v.visited(4);
        v.visit(4);
    }
    CHECK(ok);
}

TEST(helpers, visited_bitset_mode) {
    constexpr std::size_t kBig = VisitedList::kBitsetThreshold + 1024;
    constexpr NodeId kFar = static_cast<NodeId>(kBig - 500);
    VisitedList v;
    v.reset(kBig);
    CHECK(v.visit(0) && v.visit(1) && !v.visit(1) && v.visit(kFar));
    CHECK(v.visited(0) && !v.visited(2) && v.visited(kFar));
    CHECK(v.mark_ptr(0) != nullptr);

    const NodeId raw_big[] = {0, 2, 2, 64, 65, kFar, kFar + 1};
    NodeId todo[8] = {};
    const std::size_t n_big = v.compact_unvisited(raw_big, 7, todo);
    CHECK(n_big == 4 && todo[0] == 2 && todo[1] == 64 && todo[2] == 65 && todo[3] == kFar + 1);

    v.reset(kBig);
    CHECK(!v.visited(0) && !v.visited(64) && !v.visited(kFar + 1));
    for (NodeId w = 0; w < 260; ++w) CHECK(v.visit(w * 64));
    v.reset(kBig);
    CHECK(!v.visited(0) && !v.visited(259 * 64));
    CHECK(v.visit(128));

    // Switch back from bitset mode to 1-byte epoch mode.
    v.reset(20);
    CHECK(!v.visited(0) && v.mark_ptr(0) != nullptr);
    const NodeId raw_small[] = {3, 3, 7, 12};
    const std::size_t n_small = v.compact_unvisited(raw_small, 4, todo);
    CHECK(n_small == 3 && todo[0] == 3 && todo[1] == 7 && todo[2] == 12);
    CHECK(v.visited(3) && v.visited(7) && v.visited(12) && !v.visited(4));
}

TEST(helpers, pool_independent_lists) {
    VisitedListPool pool;
    auto a = pool.acquire(10);
    auto b = pool.acquire(10);
    CHECK(&*a != &*b);
    CHECK(a->visit(1) && b->visit(1));
    CHECK(pool.idle_count() == 0);
}

TEST(helpers, pool_reuse_and_reset) {
    VisitedListPool pool;
    {
        auto a = pool.acquire(10);
        a->visit(1);
    }
    CHECK(pool.idle_count() == 1);
    auto b = pool.acquire(10);
    CHECK(pool.idle_count() == 0 && !b->visited(1));
}

TEST(helpers, pool_returns_on_exception) {
    VisitedListPool pool;
    try {
        auto h = pool.acquire(10);
        throw std::runtime_error("search failed");
    } catch (const std::runtime_error&) {
    }
    CHECK(pool.idle_count() == 1);
}

TEST(helpers, pool_reused_list_grows) {
    VisitedListPool pool;
    { auto h = pool.acquire(10); }
    auto h = pool.acquire(1000);
    CHECK(h->visit(999));
}

TEST(helpers, pool_concurrent_acquire) {
    VisitedListPool pool;
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&] {
            for (int i = 0; i < 2000; ++i) {
                auto h = pool.acquire(64);
                if (!h->visit(NodeId(i % 64))) ++errors;  // fresh search: first visit
                if (h->visit(NodeId(i % 64))) ++errors;   // second visit
            }
        });
    for (auto& t : threads) t.join();
    CHECK(errors.load() == 0);
    CHECK(pool.idle_count() >= 1 && pool.idle_count() <= 8);
}
