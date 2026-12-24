/**
 * @file test_stress.cpp
 * @brief Tests of the group "stress" (run: test_comprehensive --group stress).
 */
#include "helpers.h"

// ===========================================================================
// Stress: limits, memory growth under long churn, and fixes from the load audit
// ===========================================================================

TEST(stress, st01_deep_filter_rejected_not_crashing) {
    // Chaining && in a loop used to overflow the stack (found by the load audit).
    Filter flt = Filter::eq("n", 1);
    bool threw = false;
    try {
        for (int i = 0; i < 200000; ++i) flt = flt && Filter::eq("n", 1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw && flt.root().depth == Filter::kMaxDepth);
    FlatIndex f(1, Metric::L2);
    f.add(1, std::vector<float>{0}, Metadata().set("n", 1));
    CHECK(f.search(std::vector<float>{0}, 1, with_filter(flt)).size() == 1);  // the deepest allowed filter works
    CHECK_THROWS_AS(std::invalid_argument, !flt);  // one level too deep
}

TEST(stress, st02_wide_balanced_filter) {
    // 4,096 conditions as a balanced tree (depth 13) evaluate correctly.
    std::vector<Filter> level;
    for (int i = 0; i < 4096; ++i) level.push_back(Filter::eq("n", i));
    while (level.size() > 1) {
        std::vector<Filter> next;
        for (std::size_t i = 0; i < level.size(); i += 2) next.push_back(level[i] || level[i + 1]);
        level.swap(next);
    }
    FlatIndex f(1, Metric::L2);
    for (std::int64_t i = 0; i < 5000; ++i) f.add(std::uint64_t(i), std::vector<float>{float(i)}, Metadata().set("n", i));
    CHECK(f.search(std::vector<float>{0}, kHuge, with_filter(level[0])).size() == 4096);
}

TEST(stress, st03_dictionary_bounded_under_churn) {
    // Unique strings with few live vectors used to grow the dictionary forever.
    for (int which = 0; which < 2; ++which) {
        FlatIndex f(1, Metric::L2);
        HnswIndex h(1, Metric::L2);
        std::size_t peak = 0;
        for (std::uint64_t i = 0; i < 100000; ++i) {
            const Metadata md = Metadata().set("session", "s" + std::to_string(i)).set_tags("t", {"u" + std::to_string(i)});
            which == 0 ? f.add(i, std::vector<float>{float(i % 100)}, md) : h.add(i, std::vector<float>{float(i % 100)}, md);
            if (i >= 10) which == 0 ? f.remove(i - 10) : h.remove(i - 10);
            peak = std::max(peak, (which == 0 ? f.metadata() : h.metadata()).dictionary_size());
            if (which == 1 && i == 20000) break;  // HNSW is slower; 20,000 steps suffice
        }
        CHECK(peak <= 4200);  // 2 strings per live vector + at most ~2,048 unused before reclaiming
        const MetadataStore& m = which == 0 ? f.metadata() : h.metadata();
        const std::uint64_t last = which == 0 ? 99999 : 20000;
        const auto md = which == 0 ? f.get_metadata(last) : h.get_metadata(last);
        CHECK(md && md->get("session")->s == "s" + std::to_string(last));  // still correct after renumbering
        CHECK(m.find_string("s0") == std::nullopt);                           // long-gone strings reclaimed
    }
}

TEST(stress, st04_dictionary_compaction_keeps_filters_and_counts) {
    FlatIndex f(1, Metric::L2, Schema::strict(search_fields()));
    f.create_payload_index("category");
    f.create_payload_index("tags");
    for (std::uint64_t i = 0; i < 3000; ++i)
        f.add(i, std::vector<float>{float(i)}, Metadata().set("category", "c" + std::to_string(i)).set_tags("tags", {"t" + std::to_string(i % 7)}));
    for (std::uint64_t i = 0; i < 3000; ++i)
        if (i % 10 != 0) f.remove(i);  // 300 left; 2,700 category strings unused
    CHECK(f.metadata().unused_string_count() == 2700);
    f.compact();  // explicit compaction
    const MetadataStore& m = f.metadata();
    CHECK(m.unused_string_count() == 0 && m.dictionary_size() == 300 + 7);
    CHECK(matching_ids(f, Filter::eq("category", "c1230")) == std::vector<std::uint64_t>{1230});
    CHECK(matching_ids(f, Filter::eq("category", "c1231")).empty());
    CHECK(m.value_count(*m.find_field("category"), *m.find_string("c1230")) == 1);
    std::size_t t3 = 0;
    for (std::uint64_t i = 0; i < 3000; i += 10) t3 += i % 7 == 3;
    CHECK(m.value_count(*m.find_field("tags"), *m.find_string("t3")) == t3);
    CHECK(matching_ids(f, Filter::has_tag("tags", "t3")).size() == t3);
}

TEST(stress, st05_thread_count_is_capped) {
    const Fixture& fx = fixture(Metric::L2);
    const auto buffer = flatten(Vectors(fx.queries.begin(), fx.queries.begin() + 4));
    const auto h = fx.hnsw->search_batch(buffer, 5, 64, 100000);  // used to throw: too many threads
    const auto f = fx.flat->search_batch(buffer, 5, 100000);
    for (std::size_t i = 0; i < 4; ++i)
        CHECK(same_results(h[i], fx.hnsw->search(fx.queries[i], 5, 64)) && same_results(f[i], fx.flat->search(fx.queries[i], 5)));
    CHECK(effective_threads(100000) <= std::max<std::size_t>(64, 4 * std::max(1u, std::thread::hardware_concurrency())));
    CHECK(effective_threads(0) >= 1 && effective_threads(3) == 3);
}

TEST(stress, st06_upper_blocks_recycled_under_churn) {
    // Reusing a slot at a higher level used to abandon its old link block.
    auto data = clustered(500, 4, 4, 380);
    auto pool = clustered(30000, 4, 4, 381);
    HnswIndex h(4, Metric::L2, HnswParams{4, 32, 5, true, {}});  // M = 4: levels vary a lot
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    std::vector<std::uint64_t> live(500);
    std::iota(live.begin(), live.end(), 0);
    std::mt19937 rng(382);
    std::size_t next = 0, after_warmup = 0;
    for (int step = 0; step < 30000; ++step) {
        const std::size_t pos = rng() % live.size();
        h.remove(live[pos]);
        h.add(100000 + next, pool[next]);
        live[pos] = 100000 + next++;
        if (step == 10000) after_warmup = h.storage().graph().upper_slots_allocated();
    }
    const std::size_t final_slots = h.storage().graph().upper_slots_allocated();
    CHECK(final_slots <= after_warmup + after_warmup / 5);  // essentially flat, not growing with churn
    CHECK(h.storage().graph().recycled_upper_blocks() > 0);
    check_graph(h, 0.95);
}

TEST(stress, st07_compact_releases_visited_lists) {
    auto data = clustered(2000, 8, 4, 383);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
    h.search(data[0], 5);
    CHECK(h.pooled_visited_lists() >= 1);
    for (std::uint64_t i = 0; i < 2000; i += 2) h.remove(i);
    h.compact();
    CHECK(h.pooled_visited_lists() == 0);
    CHECK(h.search(data[1], 5)[0].id == 1);  // searches work and create a right-sized list
    CHECK(h.pooled_visited_lists() == 1);
}

TEST(stress, st08_unsigned_values_beyond_int64_rejected) {
    const std::uint64_t too_big = std::uint64_t(1) << 63;
    CHECK_THROWS_AS(std::invalid_argument, Metadata().set("n", too_big));
    CHECK_THROWS_AS(std::invalid_argument, Filter::eq("n", too_big));
    CHECK_NOTHROW(Metadata().set("n", too_big - 1));
    FlatIndex f(1, Metric::L2);
    f.add(1, std::vector<float>{0}, Metadata().set("n", too_big - 1));
    CHECK(f.get_metadata(1)->get("n")->i == std::numeric_limits<std::int64_t>::max());
}

TEST(stress, st09_large_in_list) {
    FlatIndex f(1, Metric::L2);
    for (std::uint64_t i = 0; i < 20000; ++i) f.add(i, std::vector<float>{float(i)}, Metadata().set("k", "v" + std::to_string(i)));
    std::vector<std::string> wanted;
    for (int i = 0; i < 10000; ++i) wanted.push_back("v" + std::to_string(i * 2));
    const auto ids = matching_ids(f, Filter::in("k", wanted));
    bool ok = ids.size() == 10000;
    for (std::size_t i = 0; ok && i < ids.size(); ++i) ok = ids[i] == i * 2;
    CHECK(ok);
}

TEST(stress, st10_long_churn_memory_bounded) {
    // 60,000 mixed operations on ~1,000 live vectors with metadata: slots,
    // dictionary and link blocks all stay bounded, and results stay correct.
    auto pool = clustered(40000, 8, 8, 384);
    auto queries = clustered(10, 8, 8, 385);
    HnswIndex h(8, Metric::L2, HnswParams{8, 64, 3, true, {}});
    FlatIndex f(8, Metric::L2);
    std::vector<std::uint64_t> live;
    std::mt19937 rng(386);
    std::size_t next = 0, peak_live = 0, max_dictionary = 0;
    for (int step = 0; step < 60000 && next < pool.size(); ++step) {
        if (live.size() < 1000 || rng() % 2 == 0) {
            const Metadata md = Metadata().set("user", "u" + std::to_string(next)).set("group", std::int64_t(next % 5));
            h.add(next, pool[next], md);
            f.add(next, pool[next], md);
            live.push_back(next++);
        } else {
            const std::size_t pos = rng() % live.size();
            h.remove(live[pos]);
            f.remove(live[pos]);
            live[pos] = live.back();
            live.pop_back();
        }
        peak_live = std::max(peak_live, live.size());
        max_dictionary = std::max(max_dictionary, h.metadata().dictionary_size());
    }
    CHECK(h.capacity() <= peak_live && f.capacity() == live.size());
    CHECK(max_dictionary <= peak_live + 2100);
    const SearchOptions o = with_filter(Filter::eq("group", 2));
    CHECK(filtered_recall(h, f, queries, 10, 64, o) >= 0.90);
    check_graph(h, 0.99);
}

TEST(stress, st11_oom_during_dictionary_compaction) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    FlatIndex f(1, Metric::L2);
    for (std::uint64_t i = 0; i < 3000; ++i) f.add(i, std::vector<float>{float(i)}, Metadata().set("k", "s" + std::to_string(i)));
    for (std::uint64_t i = 0; i < 2900; ++i) f.remove(i);  // 2,900 unused strings: the next write compacts
    const std::size_t before = f.metadata().dictionary_size();
    const long points = sweep_allocation_failures([&] { f.add(5000, std::vector<float>{0}, Metadata().set("k", "fresh")); }, [&] {
        CHECK(!f.contains(5000) && f.metadata().dictionary_size() <= before && f.size() == 100);
        CHECK(matching_ids(f, Filter::eq("k", "s2950")) == std::vector<std::uint64_t>{2950});
    });
    CHECK(points > 0);
    CHECK(f.metadata().unused_string_count() == 0 && f.metadata().dictionary_size() == 101);
    CHECK(matching_ids(f, Filter::eq("k", "fresh")) == std::vector<std::uint64_t>{5000});
}

TEST(stress, st12_oom_upper_block_recycling) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    GraphStorage g(4);
    std::vector<NodeId> nodes;
    for (int i = 0; i < 6; ++i) nodes.push_back(g.add_node(i % 3));
    CHECK(sweep_allocation_failures([&] { g.reset_node(nodes[1], 5); },
                                    [&] { CHECK(g.level(nodes[1]) == 1 && g.recycled_upper_blocks() == 0); }) > 0);
    CHECK(g.level(nodes[1]) == 5 && g.recycled_upper_blocks() == 1);  // its old 1-level block is recycled
    g.reset_node(nodes[0], 1);  // takes the recycled block: no new arena slots
    const std::size_t slots = g.upper_slots_allocated();
    CHECK(g.recycled_upper_blocks() == 0 && g.upper_slots_allocated() == slots);
}
