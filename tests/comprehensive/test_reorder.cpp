/**
 * @file test_reorder.cpp
 * @brief Tests of the group "reorder" (run: test_comprehensive --group reorder).
 */
#include "helpers.h"

// ===========================================================================
// Reordering the graph for locality (RO1-RO6)
// ===========================================================================

namespace {

std::string ro_bytes(const HnswIndex& h) {
    std::ostringstream out;
    h.save(out);
    return std::move(out).str();
}

/// Every query's results (external ids and distances): unfiltered, filtered, by id, range.
std::vector<std::vector<SearchResult>> ro_results(const HnswIndex& h, const Vectors& queries) {
    std::vector<std::vector<SearchResult>> out;
    SearchOptions f;
    f.filter = Filter::lt("g", std::int64_t(3));
    for (const auto& q : queries) {
        out.push_back(h.search(q, 10, 64));
        out.push_back(h.search(q, 10, 64, f));
        out.push_back(h.search_range(q, 0.5f, 20));
    }
    for (std::uint64_t id = 0; id < 20; ++id)
        if (auto r = h.search_by_id(id * 7, 5)) out.push_back(*r);
    return out;
}

}  // namespace

TEST(reorder, ro01_searches_return_the_same_results) {
    auto data = clustered(3000, 16, 12, 4500);
    auto queries = clustered(40, 16, 12, 4501);
    HnswIndex h(16, Metric::L2);
    for (std::uint64_t i = 0; i < 3000; ++i) h.add(i, data[i], Metadata().set("g", std::int64_t(i % 10)));
    const auto before = ro_results(h, queries);
    const CompactStats st = h.reorder();
    CHECK(st.kept == 3000 && st.reclaimed == 0 && h.size() == 3000);
    const auto after = ro_results(h, queries);
    bool same = before.size() == after.size();
    for (std::size_t i = 0; i < before.size() && same; ++i) same = same_results(before[i], after[i]);
    CHECK(same);
    HealthOptions ho;
    ho.recall_sample = 50;
    const HealthReport health = h.health(ho);
    CHECK(health.unreachable == 0 && health.links_to_removed == 0 && *health.recall > 0.9);
    // Reordering again changes nothing (the order is already breadth-first).
    const std::string once = ro_bytes(h);
    (void)h.reorder();
    CHECK(ro_bytes(h) == once);
}

TEST(reorder, ro02_every_record_is_kept_and_removed_slots_go) {
    auto data = clustered(1500, 12, 8, 4502);
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 200;
    HnswIndex h(12, Metric::Cosine, p);
    for (std::uint64_t i = 0; i < 1500; ++i) h.add(i * 3, data[i], Metadata().set("n", std::int64_t(i)).set_tags("t", {"a"}));
    for (std::uint64_t i = 0; i < 1500; i += 4) (void)h.remove(i * 3);
    h.create_payload_index("t");
    std::map<std::uint64_t, std::tuple<std::vector<float>, Metadata, std::vector<std::uint8_t>>> kept;
    for (std::uint64_t i = 0; i < 1500; ++i)
        if (h.contains(i * 3)) kept[i * 3] = {*h.get_vector(i * 3), *h.get_metadata(i * 3), *h.get_code(i * 3)};
    const std::size_t removed = h.deleted_count();
    const CompactStats st = h.reorder();
    CHECK(st.kept == kept.size() && st.reclaimed == removed && h.deleted_count() == 0 && h.capacity() == kept.size());
    bool same = h.size() == kept.size();
    for (const auto& [id, rec] : kept)
        same = same && *h.get_vector(id) == std::get<0>(rec) && *h.get_metadata(id) == std::get<1>(rec) && *h.get_code(id) == std::get<2>(rec);
    CHECK(same && h.count_where(Filter::has_tag("t", "a")) == kept.size());
    HealthOptions ho;
    ho.recall_sample = 0;
    CHECK(h.health(ho).unreachable == 0);
    h.add(999999, data[0]);  // and it keeps working
    CHECK(h.contains(999999) && h.search(data[0], 1)[0].id == 999999);
}

TEST(reorder, ro03_codes_only) {
    auto data = clustered(1200, 16, 8, 4503);
    auto queries = clustered(20, 16, 8, 4504);
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 300;
    p.quantization.keep_full_vectors = false;
    p.quantization.rerank = false;
    HnswIndex h(16, Metric::L2, p);
    for (std::uint64_t i = 0; i < 1200; ++i) h.add(i, data[i]);
    CHECK(!h.has_vector_values());
    std::vector<std::vector<SearchResult>> before;
    for (const auto& q : queries) before.push_back(h.search(q, 10, 64));
    const auto v5 = *h.get_vector(5);
    (void)h.reorder();
    bool same = true;
    for (std::size_t i = 0; i < queries.size(); ++i) same = same && same_results(before[i], h.search(queries[i], 10, 64));
    CHECK(same && *h.get_vector(5) == v5 && !h.has_vector_values());
}

TEST(reorder, ro04_cancelled_or_out_of_memory_leaves_it_untouched) {
    auto data = clustered(800, 8, 6, 4505);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 800; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 800; i += 5) (void)h.remove(i);
    const std::string before = ro_bytes(h);
    std::atomic<bool> cancel{true};
    OperationOptions o;
    o.cancel = &cancel;
    CHECK_THROWS_AS(Cancelled, h.reorder(o));
    CHECK(ro_bytes(h) == before);
    if (HNSW_ALLOC_HOOK) {  // every allocation failing in turn: the index is untouched each time
        HnswIndex copy(8, Metric::L2);
        for (std::uint64_t i = 0; i < 100; ++i) copy.add(i, data[i]);
        const std::string b = ro_bytes(copy);
        bool clean = true;
        const long points = sweep_allocation_failures([&] { (void)copy.reorder(); }, [&] { clean = clean && ro_bytes(copy) == b; });
        CHECK(points > 0 && clean);
    }
    HnswIndex empty(8, Metric::L2);  // nothing to do
    const CompactStats st = empty.reorder();
    CHECK(st.kept == 0 && st.reclaimed == 0 && empty.entry_point() == kEmpty);
}

TEST(reorder, ro05_durable_indexes_replay_it) {
    auto data = clustered(600, 8, 6, 4506);
    const std::string dir = durable_dir("ro05");
    std::string expected;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        for (std::uint64_t i = 0; i < 600; ++i) h->add(i, data[i]);
        for (std::uint64_t i = 0; i < 600; i += 7) (void)h->remove(i);
        (void)h->reorder();
        h->add(5000, data[1]);  // a change after the reorder, replayed on the reordered graph
        expected = ro_bytes(*h);
    }
    RecoveryStats st;
    auto again = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), {}, &st);
    CHECK(ro_bytes(*again) == expected && st.replayed > 0);
    again.reset();
    std::filesystem::remove_all(dir);
}

TEST(reorder, ro07_unreachable_nodes_and_an_untrained_codec) {
    // Removals without repair leave live nodes that reorder's walk (which does not
    // pass through removed nodes) cannot reach: they follow the others, and are kept. A codec not yet trained has no
    // codes to copy.
    auto data = clustered(1500, 8, 6, 4508);
    HnswParams p;
    p.M = 4;
    p.repair_on_remove = false;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 1000000;  // never trained here
    HnswIndex h(8, Metric::L2, p);
    for (std::uint64_t i = 0; i < 1500; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 1500; i += 2) (void)h.remove(i);
    HealthOptions ho;
    ho.recall_sample = 0;
    const std::size_t unreachable = h.health(ho).unreachable;
    std::map<std::uint64_t, std::vector<float>> kept;
    for (std::uint64_t i = 1; i < 1500; i += 2) kept[i] = *h.get_vector(i);
    const CompactStats st = h.reorder();
    bool same = st.kept == 750 && h.size() == 750 && !h.codec_trained();
    for (const auto& [id, v] : kept) same = same && *h.get_vector(id) == v;
    std::printf("    %zu unreachable before reordering (by any path, removed nodes included); every live vector kept\n", unreachable);
    CHECK(same);
}

TEST(reorder, ro06_neighbors_are_stored_together) {
    // Locality, measured: the average distance between a node's number and its
    // level-0 neighbors' numbers falls (a breadth-first order keeps them close).
    auto data = clustered(4000, 16, 40, 4507);
    HnswIndex h(16, Metric::L2);
    std::vector<std::uint64_t> ids(4000);
    for (std::uint64_t i = 0; i < 4000; ++i) ids[i] = (i * 2654435761u) % 4000;  // inserted in a scrambled order
    for (std::uint64_t i = 0; i < 4000; ++i) h.add(ids[i], data[ids[i]]);
    // The share of level-0 links whose ends are stored within `w` positions of
    // each other: what decides whether a neighbor shares a cache line, a page or a
    // nearby block (an average gap is dominated by HNSW's deliberate long links).
    auto near = [&](double w) {
        const GraphStorage& g = h.storage().graph();
        std::size_t close = 0, links = 0;
        for (NodeId n = 0; n < g.size(); ++n)
            for (const NodeId nb : g.links(n, 0)) {
                if (nb == kEmpty) break;
                close += std::abs(double(nb) - double(n)) <= w;
                ++links;
            }
        return double(close) / double(links);
    };
    const double b16 = near(16), b128 = near(128), b1024 = near(1024);
    (void)h.reorder();
    const double a16 = near(16), a128 = near(128), a1024 = near(1024);
    std::printf("    neighbors stored within 16 / 128 / 1024 positions: %.0f%% / %.0f%% / %.0f%% before, %.0f%% / %.0f%% / %.0f%% after\n",
                100 * b16, 100 * b128, 100 * b1024, 100 * a16, 100 * a128, 100 * a1024);
    CHECK(a128 > 2 * b128);
}
