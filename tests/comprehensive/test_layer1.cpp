/**
 * @file test_layer1.cpp
 * @brief Tests of the group "layer1" (run: test_comprehensive --group layer1).
 */
#include "helpers.h"

// ===========================================================================
// Layer 1: common.h
// ===========================================================================

TEST(layer1, id_map_pending_slots) {
    // A batch's slot: invisible to readers (is_deleted) but not removed (is_retired), never
    // free for reuse, not findable until mapped; publishing makes it live; retiring frees it.
    IdMap m;
    const NodeId a = m.add_unmapped(7);
    m.mark_pending(a);
    CHECK(m.is_pending(a) && m.is_deleted(a) && !m.is_retired(a));
    CHECK(!m.is_free(a));
    CHECK(!m.find(7));
    m.reserve_entries(4);
    m.map_unmapped(a);
    m.publish(a);
    CHECK(!m.is_pending(a) && !m.is_deleted(a) && !m.is_retired(a));
    CHECK(m.find(7) && *m.find(7) == a);
    const NodeId b = m.add_unmapped(9);
    m.mark_pending(b);
    m.retire(b);
    CHECK(m.is_retired(b) && m.is_free(b) && !m.find(9));
}

TEST(layer1, round_up_boundaries) {
    CHECK(round_up(0, 16) == 0);
    CHECK(round_up(1, 16) == 16);
    CHECK(round_up(15, 16) == 16);
    CHECK(round_up(16, 16) == 16);
    CHECK(round_up(17, 16) == 32);
    CHECK(round_up(100, 16) == 112);
    CHECK(round_up(64, 64) == 64);
    CHECK(round_up(65, 64) == 128);
    CHECK(round_up(7, 1) == 7);
}

TEST(layer1, constants) {
    CHECK(kAlign == 64);
    CHECK(kFloatsPerLine == 16);
    CHECK(kEmpty == std::numeric_limits<std::uint32_t>::max());
    CHECK(sizeof(NodeId) == 4);
}

// ===========================================================================
// Layer 1: AlignedBlock
// ===========================================================================

TEST(layer1, aligned_block_alignment_and_zero_fill) {
    AlignedBlock b(100);
    CHECK(aligned(b.data()));
    CHECK(b.size() == 128);
    bool zero = true;
    for (std::size_t i = 0; i < b.size(); ++i) zero = zero && b.data()[i] == std::byte{0};
    CHECK(zero);
}

TEST(layer1, aligned_block_size_rounding) {
    CHECK(AlignedBlock(1).size() == 64);
    CHECK(AlignedBlock(64).size() == 64);
    CHECK(AlignedBlock(65).size() == 128);
    CHECK(AlignedBlock(1000).size() == 1024);
}

TEST(layer1, aligned_block_zero_size) {
    AlignedBlock empty(0);
    CHECK(empty.size() == 0);
}

TEST(layer1, aligned_block_custom_fill) {
    AlignedBlock ff(10, 0xFF);
    CHECK(ff.size() == 64 && aligned(ff.data()));
    bool filled = true;
    for (std::size_t i = 0; i < ff.size(); ++i) filled = filled && ff.data()[i] == std::byte{0xFF};
    CHECK(filled);
}

TEST(layer1, aligned_block_move_construct) {
    AlignedBlock a(128);
    std::byte* original = a.data();
    AlignedBlock b = std::move(a);
    CHECK(a.data() == nullptr && a.size() == 0);
    CHECK(b.data() == original && b.size() == 128);
}

TEST(layer1, aligned_block_move_assign) {
    AlignedBlock a(128);
    std::memset(a.data(), 7, 128);
    AlignedBlock b(64);
    b = std::move(a);
    CHECK(a.data() == nullptr && a.size() == 0);
    CHECK(b.size() == 128 && b.data()[127] == std::byte{7});
}

TEST(layer1, aligned_block_self_move) {
    AlignedBlock b(128);
    std::memset(b.data(), 7, 128);
    AlignedBlock& alias = b;
    b = std::move(alias);
    CHECK(b.size() == 128 && b.data()[0] == std::byte{7});
}

// ===========================================================================
// Layer 1: Arena
// ===========================================================================

TEST(layer1, arena_starts_empty) {
    Arena a;
    CHECK(a.block_count() == 0);
}

TEST(layer1, arena_no_overlap) {
    Arena a(1024);
    auto* x = a.allocate_array<std::uint64_t>(10);
    auto* y = a.allocate_array<std::uint64_t>(10);
    CHECK(y >= x + 10);
}

TEST(layer1, arena_all_alignments) {
    Arena a(256);
    for (std::size_t align : std::initializer_list<std::size_t>{1, 2, 4, 8, 16, 32, 64}) {
        void* p = a.allocate(3, align);
        CHECK(reinterpret_cast<std::uintptr_t>(p) % align == 0);
    }
}

TEST(layer1, arena_exact_block_fill) {
    Arena a(256);
    a.allocate(256, 64);
    CHECK(a.block_count() == 1);
    a.allocate(1);
    CHECK(a.block_count() == 2);
}

TEST(layer1, arena_zero_bytes) {
    Arena a(64);
    CHECK(a.allocate(0) != nullptr);
}

TEST(layer1, arena_oversized_request) {
    Arena a(1024);
    a.allocate(10);
    a.allocate(5000);  // bigger than a block: gets its own block
    CHECK(a.block_count() == 2);
    void* small = a.allocate(8);
    CHECK(small != nullptr);
}

TEST(layer1, arena_many_blocks_stable) {
    Arena a(1024);
    std::vector<int*> arrays;
    for (int i = 0; i < 100; ++i) {
        int* p = a.allocate_array<int>(50);
        std::fill_n(p, 50, i);
        arrays.push_back(p);
    }
    CHECK(a.block_count() > 1);
    bool intact = true;
    for (int i = 0; i < 100; ++i)
        for (std::size_t j = 0; j < 50; ++j) intact = intact && arrays[std::size_t(i)][j] == i;
    CHECK(intact);
}

TEST(layer1, arena_typed_alignment) {
    Arena a(512);
    a.allocate(1);  // misalign the bookmark first
    auto* d = a.allocate_array<double>(3);
    auto* u = a.allocate_array<std::uint64_t>(3);
    CHECK(reinterpret_cast<std::uintptr_t>(d) % alignof(double) == 0);
    CHECK(reinterpret_cast<std::uintptr_t>(u) % alignof(std::uint64_t) == 0);
}

// ===========================================================================
// Layer 1: VectorStore
// ===========================================================================

TEST(layer1, vector_store_strides) {
    const std::size_t dims[][2] = {{1, 16}, {16, 16}, {17, 32}, {31, 32}, {32, 32},
                                   {33, 48}, {100, 112}, {128, 128}, {768, 768}};
    for (const auto& d : dims) CHECK(VectorStore(d[0]).stride() == d[1]);
}

TEST(layer1, vector_store_rejects_zero_dim) {
    CHECK_THROWS_AS(std::invalid_argument, VectorStore bad(0));
}

TEST(layer1, vector_store_roundtrip) {
    VectorStore s(100);
    std::vector<float> v(100);
    std::iota(v.begin(), v.end(), 1.0f);
    NodeId id = s.add(v);
    auto got = s.get(id);
    CHECK(got.size() == 100);
    CHECK(std::equal(got.begin(), got.end(), v.begin()));
}

TEST(layer1, vector_store_rows_aligned_and_padded) {
    VectorStore s(100, 2);
    std::vector<float> v(100, 5.0f);
    for (int i = 0; i < 11; ++i) s.add(v);
    bool ok = true;
    for (NodeId id = 0; id < s.size(); ++id) {
        ok = ok && aligned(s.get(id).data());
        auto padded = s.get_padded(id);
        for (std::size_t i = 100; i < padded.size(); ++i) ok = ok && padded[i] == 0.0f;
    }
    CHECK(ok);
}

TEST(layer1, vector_store_addresses_stable) {
    VectorStore s(8, 2);  // 4 vectors per shelf
    std::vector<float> v(8, 1.0f);
    const float* first = s.get(s.add(v)).data();
    for (int i = 0; i < 100; ++i) s.add(v);
    CHECK(s.get(0).data() == first);
}

TEST(layer1, vector_store_one_row_per_shelf) {
    VectorStore s(3, 0);
    for (int i = 0; i < 5; ++i) s.add(std::vector<float>{float(i), 0, 0});
    bool ok = true;
    for (NodeId i = 0; i < 5; ++i) ok = ok && s.get(i)[0] == float(i) && aligned(s.get(i).data());
    CHECK(ok);
}

TEST(layer1, vector_store_unknown_id_throws) {
    VectorStore s(3);
    CHECK_THROWS_AS(std::out_of_range, s.get(0));
    s.add(std::vector<float>{1, 2, 3});
    CHECK_THROWS_AS(std::out_of_range, s.get(1));
    CHECK_THROWS_AS(std::out_of_range, s.get_padded(1));
}

TEST(layer1, vector_store_wrong_dim_unchanged) {
    VectorStore s(4);
    CHECK_THROWS_AS(std::invalid_argument, s.add(std::vector<float>(3)));
    CHECK_THROWS_AS(std::invalid_argument, s.add(std::vector<float>(5)));
    CHECK_THROWS_AS(std::invalid_argument, s.add(std::vector<float>{}));
    CHECK(s.size() == 0);
}

TEST(layer1, vector_store_special_values) {
    VectorStore s(4);
    const float max = std::numeric_limits<float>::max();
    const float denorm = std::numeric_limits<float>::denorm_min();
    NodeId id = s.add(std::vector<float>{-0.0f, max, denorm, kNaN});
    auto v = s.get(id);
    CHECK(std::signbit(v[0]) && v[0] == 0.0f);
    CHECK(v[1] == max && v[2] == denorm && std::isnan(v[3]));
}

TEST(layer1, vector_store_span_lengths) {
    VectorStore s(5);
    NodeId id = s.add(std::vector<float>(5, 1.0f));
    CHECK(s.get(id).size() == 5);
    CHECK(s.get_padded(id).size() == 16);
    CHECK(s.dim() == 5 && s.stride() == 16 && s.size() == 1);
}

TEST(layer1, vector_store_shelf_size_bounded) {
    CHECK(VectorStore(4).rows_per_shelf() == 65536);     // 64 B rows: 4 MiB blocks
    CHECK(VectorStore(128).rows_per_shelf() == 16384);   // 512 B rows: 8 MiB blocks
    CHECK(VectorStore(1536).rows_per_shelf() == 1024);   // 6 KiB rows: 6 MiB blocks
    CHECK(VectorStore(3, 0).rows_per_shelf() == 1);      // explicit size still works
    CHECK(VectorStore(3, 5).rows_per_shelf() == 32);
}

TEST(layer1, vector_store_many_vectors) {
    VectorStore s(7, 4);  // 16 vectors per shelf, so 10,000 vectors use 625 shelves
    for (int i = 0; i < 10000; ++i) s.add(std::vector<float>(7, float(i)));
    bool ok = s.size() == 10000;
    for (NodeId i = 0; i < 10000; i += 37) ok = ok && s.get(i)[6] == float(i);
    CHECK(ok);
}

// ===========================================================================
// Layer 1: IdMap
// ===========================================================================

TEST(layer1, id_map_sequential_numbers) {
    IdMap m;
    CHECK(m.add(5000) == 0);
    CHECK(m.add(42) == 1);
    CHECK(m.add(7) == 2);
    CHECK(m.size() == 3);
    CHECK(m.external(0) == 5000 && m.external(1) == 42);
}

TEST(layer1, id_map_duplicate_rejected) {
    IdMap m;
    m.add(42);
    CHECK_THROWS_AS(std::invalid_argument, m.add(42));
    CHECK(m.size() == 1);
}

TEST(layer1, id_map_find) {
    IdMap m;
    m.add(42);
    CHECK(m.find(42).has_value() && *m.find(42) == 0);
    CHECK(!m.find(7).has_value());
}

TEST(layer1, id_map_extreme_ids) {
    IdMap m;
    CHECK(m.add(0) == 0 && m.add(kMaxId) == 1);
    CHECK(*m.find(0) == 0 && *m.find(kMaxId) == 1);
    CHECK(m.external(1) == kMaxId);
}

TEST(layer1, id_map_unknown_internal_throws) {
    IdMap m;
    CHECK_THROWS_AS(std::out_of_range, m.external(0));
    CHECK_THROWS_AS(std::out_of_range, m.mark_deleted(0));
    CHECK_THROWS_AS(std::out_of_range, m.is_deleted(0));
}

TEST(layer1, id_map_delete_flags) {
    IdMap m;
    m.add(1);
    m.add(2);
    m.mark_deleted(1);
    CHECK(m.is_deleted(1) && !m.is_deleted(0));
    m.mark_deleted(1);  // twice is harmless
    CHECK(m.is_deleted(1) && m.size() == 2);
}

TEST(layer1, id_map_removed_id_stays_taken) {
    IdMap m;
    m.add(9);
    m.mark_deleted(0);
    CHECK_THROWS_AS(std::invalid_argument, m.add(9));
    CHECK(m.find(9).has_value());
}

// ===========================================================================
// Layer 1: GraphStorage
// ===========================================================================

TEST(layer1, graph_rejects_zero_M) {
    CHECK_THROWS_AS(std::invalid_argument, GraphStorage bad(0));
}

TEST(layer1, graph_capacities) {
    GraphStorage g(16);
    NodeId a = g.add_node(2);
    CHECK(g.M() == 16 && g.M0() == 32);
    CHECK(g.links(a, 0).size() == 32);
    CHECK(g.links(a, 1).size() == 16 && g.links(a, 2).size() == 16);
}

TEST(layer1, graph_new_lists_empty) {
    GraphStorage g(16);
    NodeId a = g.add_node(3);
    bool empty = true;
    for (int l = 0; l <= 3; ++l) empty = empty && GraphStorage::count(g.links(a, l)) == 0;
    CHECK(empty);
}

TEST(layer1, graph_level_limits) {
    GraphStorage g(1);
    NodeId top = g.add_node(255);
    CHECK(g.level(top) == 255 && g.links(top, 255).size() == 1);
    CHECK_THROWS_AS(std::invalid_argument, g.add_node(256));
    CHECK_THROWS_AS(std::invalid_argument, g.add_node(-1));
    CHECK(g.size() == 1);
}

TEST(layer1, graph_wrong_level_throws) {
    GraphStorage g(16);
    NodeId a = g.add_node(0);
    CHECK_THROWS_AS(std::out_of_range, g.links(a, 1));
    CHECK_THROWS_AS(std::out_of_range, g.links(a, -1));
}

TEST(layer1, graph_unknown_node_throws) {
    GraphStorage g(16);
    CHECK_THROWS_AS(std::out_of_range, g.links(0, 0));
    CHECK_THROWS_AS(std::out_of_range, g.level(0));
}

TEST(layer1, graph_write_read_links) {
    GraphStorage g(16);
    NodeId a = g.add_node(0), b = g.add_node(2);
    g.links(a, 0)[0] = b;
    g.links(a, 0)[1] = 7;
    g.links(b, 2)[0] = a;
    CHECK(GraphStorage::count(g.links(a, 0)) == 2);
    CHECK(g.links(b, 2)[0] == a);
    CHECK(GraphStorage::count(g.links(b, 1)) == 0);  // other levels untouched
}

TEST(layer1, graph_shelf_spill) {
    GraphStorage g(16, 2);  // 4 nodes per shelf
    for (int i = 0; i < 10; ++i) g.add_node(0);
    bool ok = true;
    for (NodeId i = 0; i < 10; ++i) {
        ok = ok && aligned(g.links(i, 0).data());
        g.links(i, 0)[0] = i + 100;
    }
    for (NodeId i = 0; i < 10; ++i) ok = ok && g.links(i, 0)[0] == i + 100;
    CHECK(ok);
}

TEST(layer1, graph_set_links_replaces) {
    GraphStorage g(16);
    NodeId a = g.add_node(0);
    g.set_links(a, 0, std::vector<NodeId>{2, 3, 4});
    CHECK(GraphStorage::count(g.links(a, 0)) == 3);
    g.set_links(a, 0, std::vector<NodeId>{5});
    CHECK(GraphStorage::count(g.links(a, 0)) == 1 && g.links(a, 0)[0] == 5);
    CHECK(g.links(a, 0)[1] == kEmpty);
}

TEST(layer1, graph_set_links_exact_capacity) {
    GraphStorage g(1);
    NodeId a = g.add_node(0);
    g.set_links(a, 0, std::vector<NodeId>{0, 5});
    CHECK(GraphStorage::count(g.links(a, 0)) == 2);
}

TEST(layer1, graph_set_links_too_long_unchanged) {
    GraphStorage g(1);
    NodeId a = g.add_node(0);
    g.set_links(a, 0, std::vector<NodeId>{0, 5});
    CHECK_THROWS_AS(std::length_error, g.set_links(a, 0, std::vector<NodeId>{1, 2, 3}));
    CHECK(g.links(a, 0)[0] == 0 && g.links(a, 0)[1] == 5);
}

TEST(layer1, graph_set_links_empty_clears) {
    GraphStorage g(16);
    NodeId a = g.add_node(0);
    g.set_links(a, 0, std::vector<NodeId>{1, 2});
    g.set_links(a, 0, std::vector<NodeId>{});
    CHECK(GraphStorage::count(g.links(a, 0)) == 0);
}

TEST(layer1, graph_count_on_custom_spans) {
    std::vector<NodeId> none{kEmpty, kEmpty}, full{1, 2, 3}, part{1, kEmpty, 3};
    CHECK(GraphStorage::count(none) == 0);
    CHECK(GraphStorage::count(full) == 3);
    CHECK(GraphStorage::count(part) == 1);  // stops at the first kEmpty
}

TEST(layer1, graph_const_access) {
    GraphStorage g(16);
    NodeId a = g.add_node(1);
    const GraphStorage& cg = g;
    CHECK(cg.links(a, 0).size() == 32 && cg.links(a, 1).size() == 16);
    CHECK(cg.level(a) == 1 && cg.size() == 1);
}

// ===========================================================================
// Layer 1: Storage
// ===========================================================================

TEST(layer1, storage_insert_and_lookup) {
    Storage st(3);
    NodeId id = st.insert(777, std::vector<float>{1, 2, 3}, 1);
    CHECK(st.vectors().get(id)[2] == 3.0f);
    CHECK(st.graph().level(id) == 1);
    CHECK(*st.ids().find(777) == id);
    CHECK(st.size() == 1);
}

TEST(layer1, storage_rejects_wrong_dim) {
    Storage st(3);
    CHECK_THROWS_AS(std::invalid_argument, st.insert(1, std::vector<float>(2), 0));
    CHECK(st.size() == 0 && st.ids().size() == 0 && st.graph().size() == 0);
}

TEST(layer1, storage_rejects_bad_level) {
    Storage st(3);
    std::vector<float> v{1, 2, 3};
    CHECK_THROWS_AS(std::invalid_argument, st.insert(1, v, -1));
    CHECK_THROWS_AS(std::invalid_argument, st.insert(1, v, 256));
    CHECK(st.size() == 0 && st.ids().size() == 0 && st.graph().size() == 0);
}

TEST(layer1, storage_rejects_duplicate) {
    Storage st(3);
    std::vector<float> v{1, 2, 3};
    st.insert(777, v, 0);
    CHECK_THROWS_AS(std::invalid_argument, st.insert(777, v, 0));
    CHECK(st.size() == 1 && st.ids().size() == 1 && st.graph().size() == 1);
}

TEST(layer1, storage_stays_in_sync) {
    Storage st(2);
    std::vector<float> v{1, 2};
    for (std::uint64_t i = 0; i < 200; ++i) {
        st.insert(i, v, int(i % 4));
        if (i % 7 == 0) {
            try { st.insert(i, v, 0); } catch (...) {}                     // duplicate
            try { st.insert(1000 + i, v, -1); } catch (...) {}             // bad level
            try { st.insert(2000 + i, std::vector<float>(3), 0); } catch (...) {}  // bad dim
        }
    }
    CHECK(st.size() == 200);
    CHECK(st.ids().size() == 200 && st.graph().size() == 200);
    CHECK(st.graph().level(5) == 1 && st.ids().external(199) == 199);
}

TEST(layer1, storage_level_lists_created) {
    Storage st(2);
    NodeId id = st.insert(1, std::vector<float>{1, 2}, 3);
    bool ok = true;
    for (int l = 0; l <= 3; ++l) ok = ok && GraphStorage::count(st.graph().links(id, l)) == 0;
    CHECK(ok);
    CHECK_THROWS_AS(std::out_of_range, st.graph().links(id, 4));
}

TEST(layer1, storage_insert_into_validation) {
    // Found by the coverage audit: insert_into's own checks had no test.
    Storage st(4);
    std::vector<float> v{1, 2, 3, 4};
    st.insert(10, v, 0);
    st.insert(11, v, 0);
    st.ids().release(11);  // slot 1 is free
    CHECK_THROWS_AS(std::invalid_argument, st.insert_into(1, 20, std::vector<float>(3), 0));
    CHECK_THROWS_AS(std::invalid_argument, st.insert_into(1, 20, v, -1));
    CHECK_THROWS_AS(std::invalid_argument, st.insert_into(1, 20, v, 256));
    CHECK_THROWS_AS(std::invalid_argument, st.insert_into(1, 10, v, 0));  // ID in use
    CHECK_THROWS_AS(std::logic_error, st.insert_into(0, 20, v, 0));       // live slot
    CHECK_THROWS_AS(std::logic_error, st.insert_into(9, 20, v, 0));       // no such slot
    CHECK(st.ids().is_free(1) && !st.ids().find(20).has_value() && st.size() == 2);
    CHECK(st.insert_into(1, 20, std::vector<float>{5, 6, 7, 8}, 2) == 1);
    CHECK(st.vectors().get(1)[3] == 8.0f && st.graph().level(1) == 2);
}

TEST(layer1, vector_store_huge_dimension) {
    // Rows over 8 MiB: each block holds a single row (found by the coverage audit).
    VectorStore s(3000000);
    CHECK(s.rows_per_shelf() == 1);
    s.add(std::vector<float>(3000000, 1.5f));
    s.add(std::vector<float>(3000000, 2.5f));
    CHECK(s.get(0)[2999999] == 1.5f && s.get(1)[0] == 2.5f);
    CHECK(aligned(s.get(0).data()) && aligned(s.get(1).data()));
}
