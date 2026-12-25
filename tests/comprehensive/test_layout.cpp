/**
 * @file test_layout.cpp
 * @brief Tests of the group "layout": level-0 links beside their vectors
 *        (run: test_comprehensive --group layout).
 */
#include "helpers.h"

namespace {

HnswParams beside(std::size_t M = 16) {
    HnswParams p;
    p.M = M;
    p.colocate_links = true;
    return p;
}
HnswParams apart(std::size_t M = 16) {
    HnswParams p;
    p.M = M;
    return p;
}

}  // namespace

TEST(layout, ly01_the_same_index_byte_for_byte) {
    for (const Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine, Metric::L1, Metric::Hamming})
        for (const std::size_t M : {std::size_t(2), std::size_t(7), std::size_t(16)}) {  // 16, 56 and 128 bytes of links
            auto data = clustered(500, 21, 5, 9401);
            if (m == Metric::Hamming)
                for (auto& v : data)
                    for (float& x : v) x = x > 0;
            HnswIndex a(21, m, apart(M)), b(21, m, beside(M));
            CHECK(!a.storage().colocated() && b.storage().colocated() && b.params().colocate_links);
            for (HnswIndex* x : {&a, &b}) {
                for (std::uint64_t i = 0; i < 300; ++i) x->add(i, data[i]);
                x->add_batch(id_range(300, 150), flatten(Vectors(data.begin() + 300, data.begin() + 450)), 2);
                for (std::uint64_t i = 0; i < 300; i += 4) x->remove(i);
                for (std::uint64_t i = 450; i < 500; ++i) x->add(i, data[i]);
                for (std::uint64_t i = 1; i < 100; i += 4) x->update(i, data[i + 1]);
            }
            CHECK(save_bytes(a) == save_bytes(b) && a.storage().vectors().stride() == b.storage().vectors().stride());
            bool same = true;
            SearchOptions o;
            o.predicate = [](std::uint64_t id) { return id % 5 == 1; };
            for (const Strategy s : {Strategy::Auto, Strategy::ForceGraph, Strategy::ForceAcorn, Strategy::ForceExact}) {
                o.strategy = s;
                for (std::size_t i = 0; i < 20; ++i)
                    same = same && same_results(a.search(data[i], 10), b.search(data[i], 10)) && same_results(a.search(data[i], 10, 64, o), b.search(data[i], 10, 64, o));
            }
            CHECK(same && same_results(a.search_range(data[0], 0.5f), b.search_range(data[0], 0.5f)));
            for (const auto step : {0, 1, 2}) {
                for (HnswIndex* x : {&a, &b}) {
                    if (step == 0) (void)x->compact();
                    if (step == 1) (void)x->reorder();
                    if (step == 2) (void)x->rebuild();
                }
                CHECK(save_bytes(a) == save_bytes(b) && b.storage().colocated());
            }
            check_graph(b, M == 16 && m == Metric::L2 ? 0.99 : 0.0);  // two links a node, or inner product, need not reach everything
            std::ostringstream ma, mb;
            a.save_mapped(ma);
            b.save_mapped(mb);
            CHECK(ma.str() == mb.str());
        }
}

TEST(layout, ly02_changed_while_in_use) {
    const auto data = clustered(700, 16, 5, 9402);
    HnswIndex h(16, Metric::Cosine, apart(3));
    for (std::uint64_t i = 0; i < 500; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 500; i += 3) h.remove(i);
    const std::string bytes = save_bytes(h);
    const auto want = h.search(data[1], 20);
    for (const bool on : {true, true, false, false, true}) {
        h.colocate_links(on);
        CHECK(h.storage().colocated() == on && h.params().colocate_links == on && save_bytes(h) == bytes && same_results(h.search(data[1], 20), want));
    }
    const auto other = load_hnsw(bytes);
    CHECK(!other->storage().colocated());  // not part of a file
    for (HnswIndex* x : {&h, other.get()}) {
        for (std::uint64_t i = 500; i < 700; ++i) x->add(i, data[i]);
        for (std::uint64_t i = 1; i < 500; i += 3) x->remove(i);
    }
    CHECK(save_bytes(h) == save_bytes(*other));
}

TEST(layout, ly03_more_than_one_block) {
    // 700 floats and 32 links a row: 2,900 rows to a block of 8 MiB, rounded down to 2,048.
    const auto data = random_vectors(4200, 700, 9403);
    HnswParams p = beside(4);
    p.ef_construction = 10;
    HnswIndex b(700, Metric::L2, p);
    p.colocate_links = false;
    HnswIndex a(700, Metric::L2, p);
    a.add_batch(id_range(0, 4200), flatten(data));
    b.add_batch(id_range(0, 4200), flatten(data));
    CHECK(save_bytes(a) == save_bytes(b) && b.storage().vectors().rows_per_shelf() == 2048);
    b.colocate_links(false);
    CHECK(save_bytes(a) == save_bytes(b));
}

TEST(layout, ly04_what_it_does_not_go_with) {
    HnswParams p = beside();
    for (const CodecKind k : {CodecKind::SQ8, CodecKind::F16}) {
        p.quantization.codec = k;
        CHECK_THROWS_AS(std::invalid_argument, HnswIndex(4, Metric::L2, p));
        HnswParams q;
        q.quantization.codec = k;
        HnswIndex h(4, Metric::L2, q);
        CHECK_THROWS_AS(std::logic_error, h.colocate_links(true));
        CHECK_NOTHROW(h.colocate_links(false));
    }
    HnswIndex h(4, Metric::L2, beside());
    CHECK_NOTHROW(h.colocate_links(false));  // empty: nothing to move
    h.colocate_links(true);
    h.add(1, std::vector<float>(4, 1.0f));
    const std::string path = temp_path("ly04");
    h.save_mapped(path);
    {
        const auto x = HnswIndex::open_mmap(path);
        CHECK_THROWS_AS(std::logic_error, x->colocate_links(true));
    }
    std::filesystem::remove(path);
}

TEST(layout, ly05_durable_and_collections) {
    const std::string dir = temp_path("ly05") + ".dir";
    const auto data = random_vectors(50, 8, 9405);
    std::filesystem::remove_all(dir);
    std::string bytes;
    for (const bool on : {true, false, true}) {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2, on ? beside() : apart());
        CHECK(h->storage().colocated() == on);
        if (h->size() == 0) {
            for (std::uint64_t i = 0; i < 50; ++i) h->add(i, data[i]);
            bytes = save_bytes(*h);
        }
        CHECK(save_bytes(*h) == bytes);
        (void)h->checkpoint();
    }
    std::filesystem::remove_all(dir);
    CollectionOptions o;
    o.dim = 8;
    o.hnsw = beside();
    for (int round = 0; round < 2; ++round) {
        auto c = Collection::open(dir, o);
        if (round == 0) {
            Document d;
            d.vector = data[0];
            c->add(1, d);
        }
        CollectionQuery q;
        q.vector = data[0];
        CHECK(c->search(q, 1).at(0).id == 1);
    }
    std::filesystem::remove_all(dir);
}

TEST(layout, ly06_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    const auto data = random_vectors(40, 9, 9406);
    HnswIndex h(9, Metric::Cosine, apart(2));
    for (std::uint64_t i = 0; i < 30; ++i) h.add(i, data[i]);
    const std::string bytes = save_bytes(h);
    const auto want = h.search(data[1], 30);
    CHECK(sweep_allocation_failures([&] { h.colocate_links(true); }, [&] { CHECK(!h.storage().colocated() && save_bytes(h) == bytes); }) > 0);
    CHECK(h.storage().colocated() && save_bytes(h) == bytes);
    CHECK(sweep_allocation_failures([&] { h.add(77, data[31]); }, [&] { CHECK(h.size() == 30 && same_results(h.search(data[1], 30), want)); }) > 0);  // (a slot may be left free)
    CHECK(sweep_allocation_failures([] {
              HnswIndex x(3, Metric::L2, beside());
              x.add(1, std::vector<float>(3, 1.0f));
          }, [] {}) > 0);
}
