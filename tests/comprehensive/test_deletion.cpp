/**
 * @file test_deletion.cpp
 * @brief Tests of the group "deletion" (run: test_comprehensive --group deletion).
 */
#include "helpers.h"

// ===========================================================================
// Real deletion (docs/core-capabilities-test-plan.md, scenarios D1-D66).
// Test names start with the scenario ID.
// ===========================================================================

namespace {

/// Exact top-k over a map of live vectors, sorted by distance then user ID.
Results brute_force(const std::map<std::uint64_t, std::vector<float>>& live,
                    const std::vector<float>& query, Metric m, std::size_t k) {
    const std::size_t dim = query.size();
    PreparedVector q(dim), row(dim);
    q.prepare(query, m);
    DistanceFn fn = get_distance(m);
    Results all;
    for (const auto& [id, v] : live) {
        row.prepare(v, m);
        all.push_back({id, index_distance(fn(q.data(), row.data(), q.stride()), m == Metric::Cosine)});  // as the index reports it
    }
    all = tie_sorted(all);
    if (all.size() > k) all.resize(k);
    return all;
}

/// Removes and re-adds vectors one at a time (M = 4, so levels vary a lot) and
/// reports whether a reused slot ever got a higher, and a lower, level.
struct LevelChange { bool higher = false, lower = false, same_slot = true; };

LevelChange reuse_levels(HnswIndex& h, const Vectors& replacement) {
    LevelChange seen;
    std::uint64_t next = 100000;
    for (std::uint64_t i = 0; i < replacement.size() && !(seen.higher && seen.lower); ++i) {
        const NodeId slot = *h.storage().ids().find(i);
        const int old_level = h.storage().graph().level(slot);
        h.remove(i);
        h.add(next, replacement[i]);
        const NodeId reused = *h.storage().ids().find(next++);
        seen.same_slot = seen.same_slot && reused == slot;  // last in, first out
        const int new_level = h.storage().graph().level(reused);
        seen.higher = seen.higher || new_level > old_level;
        seen.lower = seen.lower || new_level < old_level;
    }
    return seen;
}

}  // namespace

// ---- Layer 1 building blocks ----------------------------------------------

TEST(deletion, d01_id_map_release_keeps_slot) {
    IdMap m;
    m.add(10);
    m.add(11);
    auto slot = m.release(10);
    CHECK(slot.has_value() && *slot == 0);
    CHECK(!m.find(10).has_value() && m.size() == 2);
    CHECK(m.is_deleted(0) && m.is_free(0));
    CHECK(*m.find(11) == 1 && !m.is_free(1));
}

TEST(deletion, d02_id_map_release_unknown) {
    IdMap m;
    m.add(1);
    CHECK(!m.release(99).has_value());
    CHECK(m.release(1).has_value());
    CHECK(!m.release(1).has_value());  // already released
    CHECK(m.size() == 1);
}

TEST(deletion, d03_id_map_bind_free_slot) {
    IdMap m;
    m.add(10);
    m.release(10);
    m.bind(0, 20);
    CHECK(*m.find(20) == 0 && m.external(0) == 20);
    CHECK(!m.is_deleted(0) && !m.is_free(0) && !m.find(10).has_value());
}

TEST(deletion, d04_id_map_bind_duplicate_rejected) {
    IdMap m;
    m.add(10);
    m.add(11);
    m.release(10);
    CHECK_THROWS_AS(std::invalid_argument, m.bind(0, 11));
    CHECK(m.is_free(0) && *m.find(11) == 1);
}

TEST(deletion, d05_id_map_bind_non_free_rejected) {
    IdMap m;
    m.add(10);
    CHECK_THROWS_AS(std::logic_error, m.bind(0, 20));   // live slot
    m.mark_deleted(0);                                   // tombstone: ID still mapped
    CHECK_THROWS_AS(std::logic_error, m.bind(0, 20));
    CHECK_THROWS_AS(std::logic_error, m.bind(5, 20));   // no such slot
    CHECK(!m.find(20).has_value() && *m.find(10) == 0);
}

TEST(deletion, d06_free_list_last_in_first_out) {
    HnswIndex h(2, Metric::L2);
    for (std::uint64_t i = 0; i < 5; ++i) h.add(i, std::vector<float>{float(i), 0});
    h.remove(1);
    h.remove(3);
    h.add(100, std::vector<float>{7, 7});
    h.add(101, std::vector<float>{8, 8});
    h.add(102, std::vector<float>{9, 9});
    const IdMap& ids = h.storage().ids();
    CHECK(*ids.find(100) == 3);  // freed last, reused first
    CHECK(*ids.find(101) == 1);
    CHECK(*ids.find(102) == 5);  // free list empty: appended
}

TEST(deletion, d07_vector_store_overwrite) {
    VectorStore s(5);
    s.add(std::vector<float>{1, 2, 3, 4, 5});
    const float* address = s.get(0).data();
    s.overwrite(0, std::vector<float>{9, 9, 9, 9, 9});
    CHECK(s.get(0).data() == address && s.get(0)[0] == 9.0f && s.get(0)[4] == 9.0f);
    bool zero = true;
    for (std::size_t i = 5; i < s.stride(); ++i) zero = zero && s.get_padded(0)[i] == 0.0f;
    CHECK(zero);
}

TEST(deletion, d08_vector_store_overwrite_rejected) {
    VectorStore s(3);
    s.add(std::vector<float>{1, 2, 3});
    CHECK_THROWS_AS(std::invalid_argument, s.overwrite(0, std::vector<float>{9, 9}));
    CHECK_THROWS_AS(std::out_of_range, s.overwrite(1, std::vector<float>{9, 9, 9}));
    CHECK(s.get(0)[0] == 1.0f && s.get(0)[2] == 3.0f);
}

TEST(deletion, d09_vector_store_move_row) {
    VectorStore s(5);
    s.add(std::vector<float>{1, 1, 1, 1, 1});
    s.add(std::vector<float>{2, 3, 4, 5, 6});
    s.move_row(1, 0);
    CHECK(s.get(0)[0] == 2.0f && s.get(0)[4] == 6.0f);
    bool zero = true;
    for (std::size_t i = 5; i < s.stride(); ++i) zero = zero && s.get_padded(0)[i] == 0.0f;
    CHECK(zero);
    CHECK_THROWS_AS(std::out_of_range, s.move_row(5, 0));
    CHECK(s.get(0)[0] == 2.0f);
}

TEST(deletion, d10_vector_store_pop_back_reuses_row) {
    VectorStore s(4, 2);  // 4 rows per shelf
    for (int i = 0; i < 4; ++i) s.add(std::vector<float>(4, float(i)));
    const float* last = s.get(3).data();
    s.pop_back();
    CHECK(s.size() == 3);
    s.add(std::vector<float>(4, 7.0f));
    CHECK(s.size() == 4 && s.get(3).data() == last && s.get(3)[0] == 7.0f);  // same row, no new shelf
}

TEST(deletion, d11_graph_reset_same_level) {
    GraphStorage g(16);
    NodeId n = g.add_node(2);
    for (int l = 0; l <= 2; ++l) g.set_links(n, l, std::vector<NodeId>{1, 2, 3});
    g.reset_node(n, 2);
    bool empty = true;
    for (int l = 0; l <= 2; ++l) empty = empty && GraphStorage::count(g.links(n, l)) == 0;
    CHECK(empty && g.level(n) == 2);
}

TEST(deletion, d12_graph_reset_higher_level) {
    GraphStorage g(16);
    NodeId n = g.add_node(1);
    g.set_links(n, 0, std::vector<NodeId>{4, 5});
    g.set_links(n, 1, std::vector<NodeId>{6});
    g.reset_node(n, 3);
    CHECK(g.level(n) == 3 && g.links(n, 3).size() == 16);
    bool empty = true;
    for (int l = 0; l <= 3; ++l) empty = empty && GraphStorage::count(g.links(n, l)) == 0;
    CHECK(empty);
}

TEST(deletion, d13_graph_reset_lower_level) {
    GraphStorage g(16);
    NodeId n = g.add_node(3);
    g.reset_node(n, 1);
    CHECK(g.level(n) == 1);
    CHECK_THROWS_AS(std::out_of_range, g.links(n, 2));
    CHECK(GraphStorage::count(g.links(n, 1)) == 0);
}

TEST(deletion, d14_graph_reset_invalid) {
    GraphStorage g(16);
    NodeId n = g.add_node(1);
    g.set_links(n, 0, std::vector<NodeId>{7});
    CHECK_THROWS_AS(std::invalid_argument, g.reset_node(n, -1));
    CHECK_THROWS_AS(std::invalid_argument, g.reset_node(n, 256));
    CHECK_THROWS_AS(std::out_of_range, g.reset_node(99, 0));
    CHECK(g.level(n) == 1 && g.links(n, 0)[0] == 7);  // unchanged
}

TEST(deletion, d15_oom_building_blocks) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    IdMap m;
    for (std::uint64_t i = 0; i < 50; ++i) m.add(i);
    m.release(7);
    CHECK(sweep_allocation_failures([&] { m.bind(7, 5000); },
                                    [&] { CHECK(m.is_free(7) && !m.find(5000).has_value()); }) >= 0);
    CHECK(*m.find(5000) == 7);

    GraphStorage g(16);
    NodeId n = g.add_node(0);  // level 0: the arena has no block yet, so reset must allocate
    g.set_links(n, 0, std::vector<NodeId>{9});
    CHECK(sweep_allocation_failures([&] { g.reset_node(n, 4); },
                                    [&] { CHECK(g.level(n) == 0 && g.links(n, 0)[0] == 9); }) > 0);
    CHECK(g.level(n) == 4);

    Storage st(4);
    for (std::uint64_t i = 0; i < 3; ++i) st.insert(i, std::vector<float>(4, float(i)), 0);
    st.ids().release(1);
    CHECK(sweep_allocation_failures([&] { st.insert_into(1, 99, std::vector<float>(4, 9.0f), 3); }, [&] {
        CHECK(st.ids().is_free(1) && !st.ids().find(99).has_value() && st.size() == 3);
    }) > 0);
    CHECK(*st.ids().find(99) == 1 && st.graph().level(1) == 3 && st.vectors().get(1)[0] == 9.0f);
}

// ---- FlatIndex: swap-with-last removal -------------------------------------

TEST(deletion, d20_flat_remove_middle) {
    auto data = random_vectors(100, 8, 201);
    FlatIndex f(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(1000 + i, data[i]);
    std::vector<bool> removed(100, false);
    CHECK(f.remove(1050));
    removed[50] = true;
    for (const auto& q : random_vectors(5, 8, 202))
        CHECK(same_results(tie_sorted(f.search(q, 100)), tie_sorted(reference_search(data, removed, q, Metric::L2, 100, 1000))));
}

TEST(deletion, d21_flat_remove_last_moves_nothing) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    f.add(2, std::vector<float>{1, 1});
    f.add(3, std::vector<float>{2, 2});
    CHECK(f.remove(3));
    auto r = f.search(std::vector<float>{0, 0}, 5);
    CHECK(r.size() == 2 && r[0].id == 1 && r[1].id == 2 && f.capacity() == 2);
}

TEST(deletion, d22_flat_remove_only_then_add) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    CHECK(f.remove(1) && f.size() == 0 && f.capacity() == 0);
    CHECK(f.search(std::vector<float>{0, 0}, 3).empty());
    f.add(2, std::vector<float>{1, 1});
    CHECK(f.search(std::vector<float>{0, 0}, 3)[0].id == 2);
}

TEST(deletion, d23_flat_remove_all_random_then_readd) {
    auto data = random_vectors(300, 8, 203);
    FlatIndex f(8, Metric::L2), fresh(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
    std::vector<std::uint64_t> order(300);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(204));
    for (auto id : order) CHECK(f.remove(id));
    CHECK(f.size() == 0 && f.capacity() == 0);
    for (std::size_t i = 0; i < data.size(); ++i) {
        f.add(i, data[i]);
        fresh.add(i, data[i]);
    }
    bool same = true;
    for (const auto& q : random_vectors(10, 8, 205)) same = same && same_results(tie_sorted(f.search(q, 20)), tie_sorted(fresh.search(q, 20)));
    CHECK(same);
}

TEST(deletion, d24_flat_remove_moved_vector) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});   // slot 0
    f.add(2, std::vector<float>{5, 5});   // slot 1
    f.add(3, std::vector<float>{9, 9});   // slot 2
    CHECK(f.remove(1));                   // 3 moves into slot 0
    CHECK(f.remove(3));                   // remove the moved vector
    auto r = f.search(std::vector<float>{5, 5}, 5);
    CHECK(r.size() == 1 && r[0].id == 2 && r[0].distance == 0.0f);
}

TEST(deletion, d25_flat_reuse_id_many_times) {
    FlatIndex f(2, Metric::L2);
    f.add(99, std::vector<float>{100, 100});
    bool ok = true;
    for (int i = 0; i < 10; ++i) {
        f.add(7, std::vector<float>{float(i), 0});
        auto r = f.search(std::vector<float>{float(i), 0}, 1);
        ok = ok && r[0].id == 7 && r[0].distance == 0.0f;
        ok = ok && f.remove(7);
    }
    CHECK(ok && f.size() == 1);
}

TEST(deletion, d26_flat_remove_return_values) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    CHECK(!f.remove(2));
    CHECK(f.remove(1) && !f.contains(1));
    CHECK(!f.remove(1));
}

TEST(deletion, d27_flat_has_no_tombstones) {
    auto data = random_vectors(200, 4, 206);
    FlatIndex f(4, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
    for (std::size_t i = 0; i < 200; i += 3) f.remove(i);
    CHECK(f.capacity() == f.size() && f.deleted_count() == 0);
}

TEST(deletion, d28_flat_churn_against_map) {
    auto pool = random_vectors(4000, 8, 207);
    std::mt19937 rng(208);
    FlatIndex f(8, Metric::L2);
    std::map<std::uint64_t, std::vector<float>> live;
    std::vector<std::uint64_t> ids;
    std::size_t next = 0;
    bool sizes = true, results = true;
    for (int step = 0; step < 10000; ++step) {
        if ((rng() % 2 == 0 || ids.empty()) && next < pool.size()) {
            f.add(next, pool[next]);
            live[next] = pool[next];
            ids.push_back(next++);
        } else if (!ids.empty()) {
            const std::size_t pos = rng() % ids.size();
            const std::uint64_t id = ids[pos];
            ids[pos] = ids.back();
            ids.pop_back();
            results = results && f.remove(id);
            live.erase(id);
        }
        sizes = sizes && f.size() == live.size() && f.capacity() == live.size();
        if (step % 50 == 0) {
            const auto& q = pool[rng() % pool.size()];
            results = results && same_results(tie_sorted(f.search(q, 10)), brute_force(live, q, Metric::L2, 10));
        }
    }
    CHECK(sizes);
    CHECK(results);
}

TEST(deletion, d29_flat_extreme_ids_reused) {
    FlatIndex f(2, Metric::L2);
    f.add(0, std::vector<float>{0, 0});
    f.add(kMaxId, std::vector<float>{1, 1});
    CHECK(f.remove(0) && f.remove(kMaxId));
    f.add(kMaxId, std::vector<float>{3, 3});
    f.add(0, std::vector<float>{4, 4});
    CHECK(f.search(std::vector<float>{3, 3}, 1)[0].id == kMaxId);
    CHECK(f.search(std::vector<float>{4, 4}, 1)[0].id == 0);
}

TEST(deletion, d30_flat_remove_never_allocates) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = random_vectors(50, 4, 209);
    FlatIndex f(4, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
    const long points = sweep_allocation_failures([&] { f.remove(20); }, [&] { CHECK(f.contains(20)); });
    CHECK(points == 0);  // completed on the first try: no allocation at all
    CHECK(!f.contains(20) && f.size() == 49);
}

// ---- HnswIndex: free list, repair, slot reuse ------------------------------

TEST(deletion, d40_hnsw_reused_id_gets_new_vector) {
    auto data = clustered(300, 8, 4, 210);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    h.remove(5);
    h.add(5, std::vector<float>(8, 10.0f));  // far from everything
    bool old_gone = true;
    for (const auto& x : h.search(data[5], 10, 100)) old_gone = old_gone && x.id != 5;
    CHECK(old_gone);
    auto r = h.search(std::vector<float>(8, 10.0f), 1, 100);
    CHECK(r[0].id == 5 && r[0].distance == 0.0f);
}

TEST(deletion, d41_hnsw_insert_reuses_slot) {
    auto data = clustered(200, 8, 4, 211);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 50; ++i) h.remove(i);
    for (std::uint64_t i = 0; i < 50; ++i) h.add(1000 + i, data[i]);
    CHECK(h.capacity() == 200 && h.deleted_count() == 0 && h.size() == 200);
}

TEST(deletion, d42_hnsw_reused_slot_higher_level) {
    auto data = clustered(300, 8, 4, 212);
    HnswIndex h(8, Metric::L2, HnswParams{4, 50, 3, true, {}});
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const LevelChange seen = reuse_levels(h, clustered(300, 8, 4, 213));
    CHECK(seen.higher && seen.same_slot);
    check_graph(h, 0.95);
    for (const auto& q : clustered(10, 8, 4, 214)) check_results(h, h.search(q, 10, 64));
}

TEST(deletion, d43_hnsw_reused_slot_lower_level) {
    auto data = clustered(300, 8, 4, 215);
    HnswIndex h(8, Metric::L2, HnswParams{4, 50, 5, true, {}});
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const LevelChange seen = reuse_levels(h, clustered(300, 8, 4, 216));
    CHECK(seen.lower && seen.same_slot);
    check_graph(h, 0.95);
    for (const auto& q : clustered(10, 8, 4, 217)) check_results(h, h.search(q, 10, 64));
}

TEST(deletion, d44_hnsw_repair_unlinks_removed) {
    auto data = clustered(500, 8, 4, 218);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const Storage& st = h.storage();
    const NodeId x = *st.ids().find(10);
    std::vector<std::pair<NodeId, int>> former;  // (neighbor, level)
    for (int l = 0; l <= st.graph().level(x); ++l)
        for (NodeId nb : st.graph().links(x, l)) {
            if (nb == kEmpty) break;
            former.push_back({nb, l});
        }
    REQUIRE(!former.empty());
    h.remove(10);
    bool unlinked = true;
    for (auto [nb, l] : former)
        for (NodeId c : st.graph().links(nb, l)) {
            if (c == kEmpty) break;
            unlinked = unlinked && c != x;
        }
    CHECK(unlinked);
    check_graph(h, 0.99);
}

TEST(deletion, d45_hnsw_reachable_after_removing_30_percent) {
    auto data = clustered(2000, 16, 10, 219);
    auto queries = clustered(40, 16, 10, 220);
    HnswIndex h(16, Metric::L2);
    FlatIndex f(16, Metric::L2);
    fill(h, f, data);
    std::vector<std::uint64_t> order(2000);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(221));
    for (std::size_t i = 0; i < 600; ++i) {
        h.remove(order[i]);
        f.remove(order[i]);
    }
    check_graph(h, 0.99);
    CHECK(recall(h, f, queries, 10, 100) >= 0.95);
}

TEST(deletion, d46_hnsw_repair_disabled) {
    auto data = clustered(2000, 16, 10, 219);
    auto queries = clustered(40, 16, 10, 220);
    HnswParams p;
    p.repair_on_remove = false;
    HnswIndex h(16, Metric::L2, p);
    FlatIndex f(16, Metric::L2);
    fill(h, f, data);
    for (std::uint64_t i = 0; i < 2000; i += 3) {
        h.remove(i);
        f.remove(i);
    }
    check_graph(h, 0.98);
    CHECK(recall(h, f, queries, 10, 100) >= 0.90);
}

TEST(deletion, d47_hnsw_remove_entry_point_repeatedly) {
    auto data = clustered(500, 8, 4, 222);
    auto queries = clustered(20, 8, 4, 223);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::L2);
    fill(h, f, data);
    bool valid = true;
    for (int i = 0; i < 20; ++i) {
        const std::uint64_t entry_id = h.storage().ids().external(h.entry_point());
        h.remove(entry_id);
        f.remove(entry_id);
        int highest = -1;
        for (NodeId n = 0; n < h.capacity(); ++n)
            if (!h.storage().ids().is_deleted(n)) highest = std::max(highest, h.storage().graph().level(n));
        valid = valid && !h.storage().ids().is_deleted(h.entry_point()) && h.max_level() == highest;
    }
    CHECK(valid);
    CHECK(recall(h, f, queries, 10, 100) >= 0.95);
}

TEST(deletion, d48_hnsw_remove_everything_state) {
    auto data = clustered(100, 8, 4, 224);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 100; ++i) h.remove(i);
    CHECK(h.entry_point() == kEmpty && h.max_level() == -1);
    CHECK(h.size() == 0 && h.capacity() == 100 && h.deleted_count() == 100);
    CHECK(h.search(data[0], 5).empty());
    h.add(777, data[3]);
    const NodeId slot = *h.storage().ids().find(777);
    CHECK(h.capacity() == 100);  // reused a slot
    CHECK(h.entry_point() == slot && h.max_level() == h.storage().graph().level(slot));
    check_graph(h, 1.0);
}

TEST(deletion, d49_hnsw_remove_all_readd_same_ids) {
    auto data = clustered(800, 16, 8, 225);
    auto queries = clustered(30, 16, 8, 226);
    HnswIndex h(16, Metric::L2);
    FlatIndex f(16, Metric::L2);
    fill(h, f, data);
    for (std::uint64_t i = 0; i < 800; ++i) h.remove(i);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    CHECK(h.capacity() == 800 && h.size() == 800);
    CHECK(recall(h, f, queries, 10, 100) >= 0.95);
    check_graph(h, 0.99);
}

TEST(deletion, d50_hnsw_churn_l2) { churn(Metric::L2, 1000, 20, 0.95, 0.99, 227); }

TEST(deletion, d51_hnsw_remove_whole_cluster) {
    auto [data, label] = clustered_labeled(1200, 16, 8, 228);
    HnswIndex h(16, Metric::L2);
    FlatIndex f(16, Metric::L2);
    fill(h, f, data);
    for (std::size_t i = 0; i < data.size(); ++i)
        if (label[i] == 3) {
            h.remove(i);
            f.remove(i);
        }
    Vectors queries;
    for (std::size_t i = 0; i < data.size() && queries.size() < 20; ++i)
        if (label[i] == 3) queries.push_back(data[i]);  // search where the cluster was
    for (const auto& q : queries)
        for (const auto& r : h.search(q, 10, 100)) CHECK(label[r.id] != 3);
    CHECK(recall(h, f, queries, 10, 200) >= 0.90);
    check_graph(h, 0.99);
}

TEST(deletion, d52_hnsw_churn_ip_and_cosine) {
    churn(Metric::Cosine, 800, 8, 0.95, 0.99, 229);
    churn(Metric::InnerProduct, 800, 8, 0.80, 0.95, 230);
}

TEST(deletion, d53_hnsw_remove_some_identical_copies) {
    HnswIndex h(8, Metric::L2);
    std::vector<float> same(8, 0.5f);
    auto noise = random_vectors(200, 8, 231);
    for (std::uint64_t i = 0; i < 100; ++i) h.add(i, same);
    for (std::uint64_t i = 0; i < 200; ++i) h.add(1000 + i, noise[i]);
    for (std::uint64_t i = 0; i < 100; i += 2) h.remove(i);  // remove half the copies
    // Not every copy stays reachable (fixed link slots), so check that copies are
    // found first, and that every result at distance 0 is a live (odd) copy.
    auto r = h.search(same, 10, 100);
    REQUIRE(!r.empty());
    CHECK(r[0].distance == 0.0f);
    bool live_copies = true;
    for (const auto& x : r)
        if (x.distance == 0.0f) live_copies = live_copies && x.id < 100 && x.id % 2 == 1;
    CHECK(live_copies);
    bool found = true;
    for (std::uint64_t i = 0; i < 200; ++i) found = found && h.search(noise[i], 1, 100)[0].id == 1000 + i;
    CHECK(found);
}

TEST(deletion, d54_hnsw_remove_with_minimal_M) {
    auto data = clustered(400, 8, 4, 232);
    HnswIndex h(8, Metric::L2, HnswParams{2, 100, 1, true, {}});
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 400; i += 4) h.remove(i);
    check_graph(h, 0.70);
    for (const auto& q : clustered(10, 8, 4, 233)) check_results(h, h.search(q, 10, 64));
}

TEST(deletion, d55_hnsw_deletion_deterministic) {
    auto data = clustered(700, 8, 4, 234);
    HnswIndex a(8, Metric::L2), b(8, Metric::L2);
    for (HnswIndex* h : {&a, &b}) {
        for (std::size_t i = 0; i < 500; ++i) h->add(i, data[i]);
        for (std::uint64_t i = 0; i < 500; i += 3) h->remove(i);
        for (std::size_t i = 500; i < 700; ++i) h->add(i, data[i]);
    }
    CHECK(a.entry_point() == b.entry_point() && a.max_level() == b.max_level());
    bool same = true;
    for (std::size_t i = 0; i < 30; ++i) same = same && same_results(a.search(data[i], 10), b.search(data[i], 10));
    CHECK(same);
}

TEST(deletion, d56_oom_hnsw_remove) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(300, 8, 4, 235);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const long points = sweep_allocation_failures([&] { h.remove(5); }, [&] {
        CHECK(h.contains(5) && h.size() == 300 && h.deleted_count() == 0);  // still stored...
        check_graph(h, 0.99);                                               // ...graph still valid
    });
    CHECK(points > 0);
    CHECK(!h.contains(5) && h.size() == 299 && h.deleted_count() == 1);
}

TEST(deletion, d57_oom_hnsw_insert_into_reused_slot) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(301, 8, 4, 236);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < 300; ++i) h.add(i, data[i]);
    h.remove(5);
    const long points = sweep_allocation_failures([&] { h.add(9999, data[300]); }, [&] {
        CHECK(!h.contains(9999) && h.size() == 299 && h.deleted_count() == 1);  // slot still free
        check_graph(h, 0.99);
    });
    CHECK(points > 0);
    CHECK(h.contains(9999) && h.deleted_count() == 0 && h.capacity() == 300);
}

// ---- compact() and statistics -----------------------------------------------

TEST(deletion, d60_hnsw_compact_keeps_live) {
    auto data = clustered(1000, 16, 8, 237);
    auto queries = clustered(30, 16, 8, 238);
    HnswIndex h(16, Metric::L2);
    FlatIndex f(16, Metric::L2);
    fill(h, f, data);
    for (std::uint64_t i = 0; i < 1000; i += 10) {
        for (std::uint64_t j = i; j < i + 3; ++j) {
            h.remove(j);
            f.remove(j);
        }
    }
    const CompactStats stats = h.compact();
    CHECK(stats.kept == 700 && stats.reclaimed == 300);
    bool ids_ok = true;
    for (std::uint64_t i = 0; i < 1000; ++i) ids_ok = ids_ok && h.contains(i) == (i % 10 >= 3);
    CHECK(ids_ok);
    CHECK(recall(h, f, queries, 10, 100) >= 0.95);
    check_graph(h, 0.99);
}

TEST(deletion, d61_hnsw_compact_is_dense) {
    auto data = clustered(400, 8, 4, 239);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 400; i += 2) h.remove(i);
    h.compact();
    CHECK(h.capacity() == 200 && h.size() == 200 && h.deleted_count() == 0);
    bool dense = true;
    for (std::uint64_t i = 1; i < 400; i += 2) dense = dense && *h.storage().ids().find(i) < 200;
    CHECK(dense);
}

TEST(deletion, d62_hnsw_compact_edge_cases) {
    HnswIndex empty(4, Metric::L2);
    CompactStats s = empty.compact();
    CHECK(s.kept == 0 && s.reclaimed == 0 && empty.entry_point() == kEmpty);

    // No deletions: same seed and insertion order rebuild exactly the same graph.
    auto data = clustered(300, 8, 4, 240);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    std::vector<Results> before;
    for (std::size_t i = 0; i < 20; ++i) before.push_back(h.search(data[i], 10));
    s = h.compact();
    CHECK(s.kept == 300 && s.reclaimed == 0);
    bool same = true;
    for (std::size_t i = 0; i < 20; ++i) same = same && same_results(before[i], h.search(data[i], 10));
    CHECK(same);

    // Everything deleted.
    for (std::uint64_t i = 0; i < 300; ++i) h.remove(i);
    s = h.compact();
    CHECK(s.kept == 0 && s.reclaimed == 300 && h.capacity() == 0);
    CHECK(h.entry_point() == kEmpty && h.max_level() == -1);
    h.add(1, data[0]);
    CHECK(h.search(data[0], 1)[0].id == 1);
}

TEST(deletion, d63_compact_statistics) {
    auto data = clustered(200, 8, 4, 241);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 50; ++i) h.remove(i);
    CompactStats first = h.compact();
    CompactStats second = h.compact();
    CHECK(first.kept == 150 && first.reclaimed == 50);
    CHECK(second.kept == 150 && second.reclaimed == 0);
}

TEST(deletion, d64_oom_hnsw_compact) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(200, 8, 4, 242);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 200; i += 4) h.remove(i);
    const Results before = h.search(data[1], 10);
    const long points = sweep_allocation_failures([&] { h.compact(); }, [&] {
        CHECK(h.size() == 150 && h.capacity() == 200);              // old index intact
        CHECK(same_results(h.search(data[1], 10), before));
    });
    CHECK(points > 0);
    CHECK(h.capacity() == 150 && h.deleted_count() == 0);
}

TEST(deletion, d70_id_map_against_a_model) {
    // The compact ID map (open addressing over slot numbers, backward-shift removal),
    // driven by every operation the indexes perform in random order, over a small key
    // space (so ids are re-added often and probe runs collide and wrap around), and
    // compared after every step with a plain model.
    IdMap m;
    std::map<std::uint64_t, NodeId> model;        // id -> slot find() must return
    std::vector<std::uint64_t> slot_key;          // slot -> id
    std::vector<bool> slot_dead;
    std::mt19937_64 rng(4242);
    auto free_slots = [&] {
        std::vector<NodeId> out;
        for (NodeId s = 0; s < slot_key.size(); ++s) {
            auto it = model.find(slot_key[s]);
            if (slot_dead[s] && (it == model.end() || it->second != s)) out.push_back(s);
        }
        return out;
    };
    bool consistent = true;
    for (int step = 0; step < 60000 && consistent; ++step) {
        const std::uint64_t id = rng() % 300;
        const auto it = model.find(id);
        switch (rng() % 8) {
            case 0:
            case 1:  // add (or refused as a duplicate)
                if (it == model.end()) {
                    const NodeId s = m.add(id);
                    consistent = consistent && s == slot_key.size();
                    model[id] = s;
                    slot_key.push_back(id);
                    slot_dead.push_back(false);
                } else {
                    bool refused = false;
                    try {
                        (void)m.add(id);
                    } catch (const std::invalid_argument&) {
                        refused = true;
                    }
                    consistent = consistent && refused;
                }
                break;
            case 2:  // add, then roll it back
                if (it == model.end()) {
                    (void)m.add(id);
                    m.undo_last_add(id);
                }
                break;
            case 3:  // release
                if (it != model.end()) {
                    const auto s = m.release(id);
                    consistent = consistent && s && *s == it->second;
                    slot_dead[it->second] = true;
                    model.erase(it);
                } else {
                    consistent = consistent && !m.release(id);
                }
                break;
            case 4: {  // reuse a free slot
                const auto f = free_slots();
                if (!f.empty() && it == model.end()) {
                    const NodeId s = f[rng() % f.size()];
                    m.bind(s, id);
                    model[id] = s;
                    slot_key[s] = id;
                    slot_dead[s] = false;
                }
                break;
            }
            case 5:  // update: a new version in a new slot, then switch, then retire the old
                if (it != model.end()) {
                    const NodeId old = it->second;
                    const NodeId fresh = m.add_unmapped(id);
                    slot_key.push_back(id);
                    slot_dead.push_back(false);
                    consistent = consistent && m.find(id) == old;  // still the old version meanwhile
                    m.repoint(id, fresh);
                    m.retire(old);
                    model[id] = fresh;
                    slot_dead[old] = true;
                }
                break;
            case 6: {  // swap-with-last removal: move the last slot into a released one, drop the last
                const auto f = free_slots();
                if (!f.empty() && slot_key.size() >= 2) {
                    const NodeId to = f[rng() % f.size()], last = static_cast<NodeId>(slot_key.size() - 1);
                    if (to != last) {
                        m.move_slot(last, to);
                        if (auto k = model.find(slot_key[last]); k != model.end() && k->second == last) k->second = to;
                        slot_key[to] = slot_key[last];
                        slot_dead[to] = slot_dead[last];
                    }
                    m.pop_back_slot();  // the last slot is now unreferenced (moved, or itself free)
                    slot_key.pop_back();
                    slot_dead.pop_back();
                }
                break;
            }
            default:  // mark deleted (a tombstone, still mapped)
                if (it != model.end() && rng() % 4 == 0) {
                    m.mark_deleted(it->second);  // the id stays mapped to its slot, now flagged
                    slot_dead[it->second] = true;
                }
                break;
        }
        // After every step: every id's lookup matches the model, and so does every slot.
        for (std::uint64_t k = 0; k < 300 && consistent; ++k) {
            const auto got = m.find(k);
            const auto want = model.find(k);
            consistent = (want == model.end()) ? !got : (got && *got == want->second);
        }
        consistent = consistent && m.size() == slot_key.size();
        for (NodeId s = 0; s < slot_key.size() && consistent; ++s) {
            const auto f = model.find(slot_key[s]);
            const bool free_in_model = slot_dead[s] && (f == model.end() || f->second != s);
            consistent = m.external(s) == slot_key[s] && m.is_deleted(s) == slot_dead[s] && m.is_free(s) == free_in_model;
        }
        if (!consistent) std::printf("    diverged from the model at step %d\n", step);
    }
    CHECK(consistent);
}

TEST(deletion, d67_compact_in_parallel_batches) {
    // compact() rebuilds in batches whose links are decided in parallel and applied in
    // order: the same bytes whatever the thread count (replaying a compact must give the
    // same index), every record kept, and search as good as a graph built one at a time.
    const std::size_t n = 6000, dim = 16;
    std::mt19937 rng(6767);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> centers(40 * dim);
    for (float& x : centers) x = nd(rng) * 3.0f;
    std::vector<std::vector<float>> data(n, std::vector<float>(dim));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t d = 0; d < dim; ++d) data[i][d] = centers[(i % 40) * dim + d] + nd(rng);
    auto bytes_of = [](const HnswIndex& h) {
        std::ostringstream out;
        h.save(out);
        return out.str();
    };
    for (const Metric m : {Metric::L2, Metric::Cosine, Metric::InnerProduct})
        for (const bool codes : {false, true}) {
            HnswParams p;
            if (codes) {
                p.quantization.codec = CodecKind::SQ8;
                p.quantization.train_after = 500;
            }
            HnswIndex h(dim, m, p);
            for (std::size_t i = 0; i < n; ++i) h.add(i, data[i], Metadata().set("i", std::int64_t(i)));
            for (std::size_t i = 0; i < n; ++i)
                if (i % 10 < 3) h.remove(i);
            const std::string before = bytes_of(h);
            std::istringstream a_in(before), b_in(before);
            auto one = HnswIndex::load(a_in), four = HnswIndex::load(b_in);
            OperationOptions o1, o4;
            o1.threads = 1;
            o4.threads = 4;
            const CompactStats st = one->compact(o1);
            (void)four->compact(o4);
            CHECK(bytes_of(*one) == bytes_of(*four));  // the thread count changes nothing
            CHECK(st.kept == n - n * 3 / 10 && st.reclaimed == n * 3 / 10 && one->size() == st.kept);
            bool kept = true;
            for (std::size_t i = 0; i < n; ++i) {
                const auto v = one->get_vector(i);
                kept = kept && (i % 10 < 3 ? !v : v && *v == data[i]);
                if (i % 10 >= 3) kept = kept && one->get_metadata(i) && one->get_metadata(i)->get("i") && one->get_metadata(i)->get("i")->i == std::int64_t(i);
            }
            CHECK(kept);
            FlatIndex f(dim, m);
            for (std::size_t i = 0; i < n; ++i)
                if (i % 10 >= 3) f.add(i, data[i]);
            double recall = 0;
            for (int q = 0; q < 100; ++q) {
                std::vector<float> query(dim);
                for (std::size_t d = 0; d < dim; ++d) query[d] = centers[std::size_t(q % 40) * dim + d] + nd(rng);
                std::set<std::uint64_t> truth;
                for (const auto& r : f.search(query, 10)) truth.insert(r.id);
                for (const auto& r : one->search(query, 10, 64)) recall += double(truth.count(r.id)) / 10.0;
            }
            CHECK(recall / 100.0 >= 0.95);
        }
}

TEST(deletion, d65_flat_compact_is_noop) {
    auto data = random_vectors(10, 4, 243);
    FlatIndex f(4, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
    for (std::uint64_t i = 0; i < 3; ++i) f.remove(i);
    const Results before = f.search(data[5], 7);
    const CompactStats s = f.compact();
    CHECK(s.kept == 7 && s.reclaimed == 0);
    CHECK(same_results(f.search(data[5], 7), before));
}

TEST(deletion, d66_statistics_consistent) {
    auto pool = clustered(1500, 8, 6, 244);
    std::mt19937 rng(245);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::L2);
    std::vector<std::uint64_t> live;
    std::size_t next = 0, peak = 0;
    bool ok = true;
    for (int step = 0; step < 3000 && next < pool.size(); ++step) {
        if (rng() % 3 != 0 || live.empty()) {
            h.add(next, pool[next]);
            f.add(next, pool[next]);
            live.push_back(next++);
        } else {
            const std::size_t pos = rng() % live.size();
            h.remove(live[pos]);
            f.remove(live[pos]);
            live[pos] = live.back();
            live.pop_back();
        }
        peak = std::max(peak, live.size());
        ok = ok && h.size() == live.size() && f.size() == live.size();
        ok = ok && h.capacity() == h.size() + h.deleted_count() && h.capacity() <= peak;
        ok = ok && f.capacity() == f.size() && f.deleted_count() == 0;
    }
    CHECK(ok);
}

TEST(deletion, insert_next_to_removed_nodes_stays_findable) {
    // Found by the coverage audit: in sparse graphs where nearly everything was
    // removed without repair, a search could start in a region that reaches no
    // live node and return nothing. Searches and inserts now retry from the
    // entry point. Sweeps small graphs (repair off, M 2-4) where this occurs.
    bool findable = true;
    for (unsigned seed = 1; seed <= 150; ++seed) {
        std::mt19937 rng(seed);
        HnswParams p;
        p.M = 2 + seed % 3;
        p.ef_construction = 1 + seed % 4;
        p.repair_on_remove = false;
        p.seed = seed;
        HnswIndex h(2, Metric::L2, p);
        const int n = 20 + int(seed % 30);
        for (int i = 0; i < n; ++i) h.add(std::uint64_t(i), std::vector<float>{portable_uniform(rng), portable_uniform(rng)});
        const std::uint64_t entry = h.storage().ids().external(h.entry_point());
        for (int i = 0; i < n; ++i)
            if (std::uint64_t(i) != entry) h.remove(std::uint64_t(i));
        for (std::uint64_t i = 0; i < 5; ++i) {
            std::vector<float> v{portable_uniform(rng), portable_uniform(rng)};
            h.add(1000 + i, v);
            auto r = h.search(v, 1, h.capacity());
            findable = findable && !r.empty() && r[0].id == 1000 + i && r[0].distance == 0.0f;
        }
        check_graph(h, 0.0, 1.0);  // structure only: tiny, mostly reused graphs have many stale links
    }
    CHECK(findable);
}

TEST(deletion, search_starting_from_removed_node) {
    // With repair off, the greedy descent can end on a removed node; the level-0
    // search must start there without ever returning it.
    auto data = clustered(600, 8, 4, 246);
    HnswParams p;
    p.repair_on_remove = false;
    HnswIndex h(8, Metric::L2, p);
    FlatIndex f(8, Metric::L2);
    fill(h, f, data);
    const Storage& st = h.storage();
    // Targets linked from the entry point on the top level: a search for one of
    // them moves there in its first greedy step, so it ends on a removed node.
    std::vector<std::uint64_t> targets;
    for (NodeId n : st.graph().links(h.entry_point(), h.max_level())) {
        if (n == kEmpty) break;
        targets.push_back(st.ids().external(n));
    }
    for (NodeId n = 0; n < st.size() && targets.size() < 10; ++n)  // plus other upper-level nodes
        if (st.graph().level(n) >= 1 && n != h.entry_point() &&
            std::find(targets.begin(), targets.end(), st.ids().external(n)) == targets.end())
            targets.push_back(st.ids().external(n));
    REQUIRE(!targets.empty());
    Vectors queries;
    for (std::uint64_t id : targets) {
        queries.push_back(data[id]);
        h.remove(id);
        f.remove(id);
    }
    bool never_returned = true;
    for (std::size_t i = 0; i < targets.size(); ++i)
        for (const auto& r : h.search(queries[i], 10, 100)) never_returned = never_returned && r.id != targets[i];
    CHECK(never_returned);
    CHECK(recall(h, f, queries, 10, 100) >= 0.90);
    h.add(9999, queries[0]);  // an insert that starts its search from removed nodes
    CHECK(h.search(queries[0], 1, 100)[0].id == 9999);
}

TEST(deletion, repair_skips_already_removed_links) {
    // Removing Y does not unlink X -> Y when Y does not link back to X. Removing
    // X afterwards must repair around it while ignoring the dead link to Y.
    auto data = clustered(1000, 8, 4, 247);
    HnswIndex h(8, Metric::L2, HnswParams{4, 100, 1, true, {}});  // small lists fill up and get pruned
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const Storage& st = h.storage();
    NodeId x = kEmpty, y = kEmpty;
    for (NodeId a = 0; a < st.size() && x == kEmpty; ++a)
        for (NodeId b : st.graph().links(a, 0)) {
            if (b == kEmpty) break;
            auto back = st.graph().links(b, 0);
            if (std::find(back.begin(), back.end(), a) == back.end()) {  // a -> b only
                x = a;
                y = b;
                break;
            }
        }
    REQUIRE(x != kEmpty);
    const std::uint64_t x_id = st.ids().external(x), y_id = st.ids().external(y);
    std::vector<NodeId> x_neighbors;
    for (NodeId nb : st.graph().links(x, 0)) {
        if (nb == kEmpty) break;
        if (nb != y) x_neighbors.push_back(nb);
    }
    CHECK(h.remove(y_id));
    auto still = st.graph().links(x, 0);
    CHECK(std::find(still.begin(), still.end(), y) != still.end());  // dead link remains
    CHECK(h.remove(x_id));
    bool clean = true;
    for (NodeId nb : x_neighbors)
        for (NodeId c : st.graph().links(nb, 0)) {
            if (c == kEmpty) break;
            clean = clean && c != x && c != y;  // neither removed node is linked
        }
    CHECK(clean);
    check_graph(h, 0.99);
}

TEST(deletion, id_map_move_released_slot) {
    // move_slot from a slot that was itself released keeps the destination free.
    IdMap m;
    m.add(1);
    m.add(2);
    m.add(3);
    m.release(1);  // slot 0
    m.release(3);  // slot 2, the last one
    m.move_slot(2, 0);
    m.pop_back_slot();
    CHECK(m.size() == 2 && m.is_free(0) && *m.find(2) == 1);
    CHECK(!m.find(1).has_value() && !m.find(3).has_value());

    // A released slot whose old user ID now belongs to another slot: moving it
    // must not touch that other slot's mapping.
    IdMap n;
    n.add(1);      // slot 0
    n.add(2);      // slot 1
    n.add(3);      // slot 2
    n.release(1);  // slot 0 free
    n.release(3);  // slot 2 free (its old ID is 3)
    n.bind(0, 3);  // ID 3 now lives in slot 0
    n.release(2);  // slot 1 free
    n.move_slot(2, 1);
    CHECK(*n.find(3) == 0 && n.is_free(1));
}

TEST(deletion, repair_skips_stale_links) {
    // A removed node's own list can hold a stale link: to a slot that was reused
    // at a lower level. Repair must ignore it. Built deliberately: find a one-way
    // upper-level link A -> S, reuse S until its level drops, then remove A.
    auto data = clustered(1000, 8, 4, 252);
    auto extra = clustered(200, 8, 4, 253);
    HnswIndex h(8, Metric::L2, HnswParams{4, 100, 1, true, {}});
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const Storage& st = h.storage();
    NodeId a = kEmpty, s = kEmpty;
    int level = 0;
    for (NodeId x = 0; x < st.size() && a == kEmpty; ++x)
        for (int l = 1; l <= st.graph().level(x) && a == kEmpty; ++l)
            for (NodeId y : st.graph().links(x, l)) {
                if (y == kEmpty) break;
                auto back = st.graph().links(y, l);
                if (std::find(back.begin(), back.end(), x) == back.end()) {  // x -> y only
                    a = x;
                    s = y;
                    level = l;
                    break;
                }
            }
    REQUIRE(a != kEmpty);
    std::uint64_t s_id = st.ids().external(s);
    for (std::size_t i = 0; i < extra.size() && st.graph().level(s) >= level; ++i) {
        h.remove(s_id);           // frees slot s (a still links to it: one-way)
        s_id = 50000 + i;
        h.add(s_id, extra[i]);    // last in, first out: reuses slot s with a new level
        REQUIRE(*st.ids().find(s_id) == s);
    }
    REQUIRE(st.graph().level(s) < level);  // a's level-`level` link to s is now stale
    CHECK(h.remove(st.ids().external(a)));
    check_graph(h, 0.95);
    for (const auto& q : clustered(10, 8, 4, 254)) check_results(h, h.search(q, 10, 64));
}

TEST(deletion, compact_cosine_index) {
    auto data = clustered(500, 16, 6, 248);
    auto queries = clustered(20, 16, 6, 249);
    HnswIndex h(16, Metric::Cosine);
    FlatIndex f(16, Metric::Cosine);
    fill(h, f, data);
    for (std::uint64_t i = 0; i < 500; i += 2) {
        h.remove(i);
        f.remove(i);
    }
    h.compact();  // stored vectors are already normalized; normalizing again is harmless
    CHECK(h.capacity() == 250 && h.size() == 250);
    CHECK(recall(h, f, queries, 10, 100) >= 0.95);
    bool self = true;
    for (std::size_t i = 1; i < 500; i += 50) self = self && h.search(data[i], 1, 64)[0].id == i;
    CHECK(self);
}

TEST(deletion, add_after_compact_appends) {
    auto data = clustered(110, 8, 4, 250);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < 100; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 20; ++i) h.remove(i);
    h.compact();
    CHECK(h.capacity() == 80 && h.deleted_count() == 0);
    for (std::size_t i = 100; i < 110; ++i) h.add(i, data[i]);  // no free slots: appended
    CHECK(h.capacity() == 90 && h.size() == 90);
    check_graph(h, 0.99);
}

TEST(deletion, remove_high_level_node_keeps_top_level) {
    // Removing an upper-level node that is not the entry point leaves the
    // entry point and the top level unchanged.
    auto data = clustered(800, 8, 4, 251);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    const NodeId entry = h.entry_point();
    const int top = h.max_level();
    const Storage& st = h.storage();
    std::uint64_t target = kMaxId;
    for (NodeId n = 0; n < st.size() && target == kMaxId; ++n)
        if (n != entry && st.graph().level(n) >= 1) target = st.ids().external(n);
    REQUIRE(target != kMaxId);
    CHECK(h.remove(target));
    CHECK(h.entry_point() == entry && h.max_level() == top);
    check_graph(h, 0.99);
}
