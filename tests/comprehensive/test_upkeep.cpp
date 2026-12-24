/**
 * @file test_upkeep.cpp
 * @brief Tests of the group "upkeep" (run: test_comprehensive --group upkeep).
 */
#include "helpers.h"

// ===========================================================================
// Upkeep step 2: repair under churn, incremental upkeep, automatic compact()
// (UK1-UK8)
// ===========================================================================

TEST(upkeep, uk01_update_churn_on_a_small_index) {
    // The documented churn finding: 320 updates per vector of a 20-vector index.
    // Measured before this step: unreachable vectors in 37 of 200 random orders
    // (worst 7 of 20 reachable); better repair: 7 of 200 (worst 17); after upkeep:
    // none.
    auto pool = clustered(200, 8, 4, 611);
    std::size_t damaged = 0, after = 0, worst = 20;
    for (unsigned order = 0; order < 200; ++order) {
        HnswIndex h(8, Metric::L2);
        for (std::uint64_t id = 0; id < 20; ++id) h.add(id, pool[id]);
        std::mt19937 rng(order);
        for (int u = 0; u < 6400; ++u) {
            const std::uint64_t id = rng() % 20;  // drawn in order: argument evaluation order is unspecified (GCC and Clang differ)
            h.upsert(id, pool[rng() % 200]);
        }
        damaged += quick_health(h).unreachable > 0;
        const UpkeepStats st = h.upkeep();
        const HealthReport r = quick_health(h);
        after += r.unreachable > 0;
        worst = std::min(worst, r.live - r.unreachable);
        if (!st.complete || st.unreachable != r.unreachable) ++after;
    }
    std::printf("    orders with unreachable vectors: %zu of 200 after the updates, %zu after upkeep (worst %zu of 20 reachable)\n", damaged, after, worst);
    CHECK(damaged < 20 && after == 0 && worst == 20);
}

TEST(upkeep, uk02_update_churn_on_a_larger_index) {
    auto data = clustered(6000, 16, 20, 7);
    HnswParams p;
    p.M = 8;
    HnswIndex h(16, Metric::L2, p);
    for (std::uint64_t id = 0; id < 2000; ++id) h.add(id, data[id]);
    std::mt19937 rng(3);
    for (int u = 0; u < 10000; ++u) {
            const std::uint64_t id = rng() % 2000;  // drawn in order: argument evaluation order is unspecified (GCC and Clang differ)
            h.upsert(id, data[rng() % 6000]);
        }
    const HealthReport before = h.health();
    const UpkeepStats st = h.upkeep();
    const HealthReport after = h.health();
    std::printf("    unreachable %zu -> %zu, recall@10 %.3f -> %.3f (%zu reconnected, %zu links replaced)\n", before.unreachable, after.unreachable,
                *before.recall, *after.recall, st.reconnected, st.links_replaced);
    CHECK(st.complete && st.unreachable == 0 && after.unreachable == 0 && after.no_incoming == 0 && *after.recall >= *before.recall);
    CHECK(before.updates == 10000 && after.updates == 0 && after.removals == 0);  // complete upkeep resets the counters
}

TEST(upkeep, uk03_consolidates_links_to_removed_vectors) {
    auto data = clustered(3000, 16, 12, 2003);
    HnswParams p;
    p.M = 8;
    p.repair_on_remove = false;  // removals leave their links behind
    HnswIndex h(16, Metric::L2, p);
    for (std::uint64_t i = 0; i < 3000; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 3000; ++i)
        if (i % 5 != 0) h.remove(i);
    const HealthReport before = h.health();
    const UpkeepStats st = h.upkeep();
    const HealthReport after = h.health();
    std::printf("    links to removed %zu -> %zu (%zu vectors repaired); recall@10 %.3f -> %.3f\n", before.links_to_removed, after.links_to_removed,
                st.nodes_repaired, *before.recall, *after.recall);
    CHECK(before.links_to_removed > 1000 && after.links_to_removed == 0 && st.links_replaced >= before.links_to_removed);
    CHECK(after.unreachable == 0 && *after.recall >= 0.95);
    check_graph(h, 1.0);
}

TEST(upkeep, uk04_a_budget_makes_it_incremental) {
    auto data = clustered(3000, 16, 12, 2004);
    HnswParams p;
    p.M = 8;
    p.repair_on_remove = false;
    HnswIndex h(16, Metric::L2, p);
    for (std::uint64_t i = 0; i < 3000; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 3000; i += 2) h.remove(i);
    UpkeepOptions small;
    small.max_nodes = 5;
    const UpkeepStats first = h.upkeep(small);
    CHECK(!first.complete && first.nodes_repaired + first.reconnected == 5 && quick_health(h).removals == 1500);  // counters kept until complete
    std::size_t calls = 1;
    for (UpkeepStats st = first; !st.complete; ++calls) st = h.upkeep(small);
    const HealthReport r = quick_health(h);
    std::printf("    %zu calls of at most 5 vectors each\n", calls);
    CHECK(calls > 10 && r.links_to_removed == 0 && r.unreachable == 0 && r.removals == 0);
    check_graph(h, 1.0);
}

TEST(upkeep, uk05_deadlines_and_cancellation_stop_it_cleanly) {
    auto data = clustered(2000, 8, 8, 2005);
    HnswParams p;
    p.repair_on_remove = false;
    HnswIndex h(8, Metric::L2, p);
    for (std::uint64_t i = 0; i < 2000; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 2000; i += 3) h.remove(i);
    OperationOptions late;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    const UpkeepStats a = h.upkeep({}, late);
    std::atomic<bool> cancel{true};
    OperationOptions cancelled;
    cancelled.cancel = &cancel;
    const UpkeepStats b = h.upkeep({}, cancelled);
    // An expired deadline still makes progress (one repair, so repeated calls finish); a cancel does nothing.
    CHECK(!a.complete && !b.complete && a.nodes_repaired + a.reconnected == 1 && b.nodes_repaired == 0 && quick_health(h).removals > 0);
    check_graph(h, 0.0);  // untouched and valid
    CHECK(h.upkeep().complete && quick_health(h).links_to_removed == 0);
}

TEST(upkeep, uk06_codes_only_and_empty_indexes) {
    HnswIndex empty(4, Metric::L2);
    const UpkeepStats e = empty.upkeep();
    CHECK(e.complete && e.nodes_repaired == 0 && e.unreachable == 0);
    auto pool = clustered(200, 16, 4, 2006);
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 20;
    p.quantization.keep_full_vectors = false;
    std::size_t damaged = 0, after = 0;
    for (unsigned order = 0; order < 40; ++order) {  // churn as in uk01, codes only: hosts found through decoded codes
        HnswIndex h(16, Metric::L2, p);
        for (std::uint64_t id = 0; id < 30; ++id) h.add(id, pool[id]);
        std::mt19937 rng(order);
        for (int u = 0; u < 6000; ++u) {
            const std::uint64_t id = rng() % 30;  // drawn in order: argument evaluation order is unspecified (GCC and Clang differ)
            h.upsert(id, pool[rng() % 200]);
        }
        damaged += quick_health(h).unreachable > 0;
        CHECK(!h.has_vector_values() && h.upkeep().complete);
        after += quick_health(h).unreachable > 0;
    }
    std::printf("    codes only: %zu of 40 orders with unreachable vectors, %zu after upkeep\n", damaged, after);
    CHECK(after == 0);
}

TEST(upkeep, uk07_automatic_compact) {
    auto data = random_vectors(1000, 8, 2007);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 1000; ++i) h.add(i, data[i]);
    CHECK(h.auto_compact() == 0.0);
    for (std::uint64_t i = 0; i < 400; ++i) h.remove(i);
    CHECK(quick_health(h).free_slots == 400);  // off by default: slots wait for reuse
    HnswIndex g(8, Metric::L2);
    for (std::uint64_t i = 0; i < 1000; ++i) g.add(i, data[i]);
    g.set_auto_compact(0.3);
    std::size_t compacted_at = 0;
    for (std::uint64_t i = 0; i < 400 && compacted_at == 0; ++i) {
        g.remove(i);
        if (quick_health(g).free_slots == 0) compacted_at = i + 1;
    }
    // Free slots pass 30% of all slots at the 301st removal (301 of 1000 > 0.3).
    const HealthReport r = quick_health(g);
    CHECK(compacted_at == 301 && r.live == 699 && r.slots == 699 && r.removals == 0 && r.unreachable == 0);
    g.update(500, data[0]);  // updates count too: a freed slot each
    CHECK(quick_health(g).free_slots == 1);
    CHECK_THROWS_AS(std::invalid_argument, g.set_auto_compact(-0.1));
    CHECK_THROWS_AS(std::invalid_argument, g.set_auto_compact(0.95));
    CHECK_THROWS_AS(std::invalid_argument, g.set_auto_compact(kNaN));
    CHECK(load_hnsw(save_bytes(g))->auto_compact() == 0.0);  // a runtime setting: not saved
    for (std::uint64_t i = 301; i < 1000; ++i) g.remove(i);  // to empty (compacting on the way): nothing left to compact
    CHECK(g.size() == 0 && quick_health(g).live == 0);
}

TEST(upkeep, uk08_searches_between_budgeted_calls) {
    auto data = clustered(3000, 16, 12, 2008);
    HnswParams p;
    p.repair_on_remove = false;
    HnswIndex h(16, Metric::L2, p);
    for (std::uint64_t i = 0; i < 3000; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 3000; i += 2) h.remove(i);
    std::atomic<bool> done{false};
    std::atomic<long> bad{0};
    with_watchdog(60, "uk08", [&] {
        std::thread vacuum([&] {
            UpkeepOptions o;
            o.max_nodes = 20;
            while (!h.upkeep(o).complete) {
            }
            done = true;
        });
        run_threads(3, [&](std::size_t t) {
            while (!done)
                for (const auto& x : h.search(data[1 + 2 * t], 5)) bad += long(x.id % 2 == 0);  // removed IDs never appear
        });
        vacuum.join();
    });
    CHECK(bad == 0 && quick_health(h).links_to_removed == 0);
}

TEST(upkeep, uk09_boundaries) {
    auto data = random_vectors(400, 8, 2201);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 50; ++i) h.add(i, data[i]);
    h.remove(3);
    UpkeepOptions nothing;
    nothing.consolidate = false;
    nothing.reconnect = false;
    CHECK(h.upkeep(nothing).complete && quick_health(h).removals == 0);  // nothing to do still resets the counters
    for (std::uint64_t i = 0; i < 50; ++i) h.remove(i);  // only removed vectors left
    CHECK(h.upkeep().complete && h.size() == 0);
    HnswParams p;
    p.quantization.truncate_to = 4;
    p.repair_on_remove = false;
    HnswIndex cut(8, Metric::Cosine, p);
    for (std::uint64_t i = 0; i < 400; ++i) cut.add(i, data[i]);
    for (std::uint64_t i = 0; i < 400; i += 2) cut.remove(i);
    UpkeepOptions one;
    one.max_nodes = 1;
    std::size_t calls = 1;
    while (!cut.upkeep(one).complete) ++calls;
    const HealthReport r = quick_health(cut);
    CHECK(calls > 10 && r.links_to_removed == 0 && r.unreachable == 0);
}

TEST(upkeep, uk10_every_path) {
    auto data = clustered(3000, 8, 10, 2211);
    // Reconnection alone: the walk meets removed vectors still linked.
    HnswParams p;
    p.M = 2;  // at most 4 links per vector: hosts fill up, so the fallbacks run
    HnswIndex h(8, Metric::L2, p);
    for (std::uint64_t i = 0; i < 1500; ++i) h.add(i, data[i]);
    std::mt19937 rng(11);
    for (int u = 0; u < 6000; ++u) {
            const std::uint64_t id = rng() % 1500;  // drawn in order: argument evaluation order is unspecified (GCC and Clang differ)
            h.upsert(id, data[rng() % 3000]);
        }
    for (std::uint64_t i = 0; i < 1500; i += 7) h.remove(i);
    UpkeepOptions only_reconnect;
    only_reconnect.consolidate = false;
    only_reconnect.max_nodes = 3;  // a budget that runs out while reconnecting
    const std::size_t before = quick_health(h).unreachable;
    const UpkeepStats partial = h.upkeep(only_reconnect);
    std::atomic<bool> no{false};
    OperationOptions untriggered;  // options present, not triggered
    untriggered.cancel = &no;
    untriggered.deadline = std::chrono::steady_clock::now() + std::chrono::hours(1);
    const UpkeepStats full = h.upkeep({}, untriggered);
    std::printf("    unreachable before %zu; budget of 3: %zu reconnected (complete %d); then %zu more, %zu left\n", before,
                partial.reconnected, int(partial.complete), full.reconnected, full.unreachable);
    CHECK(before > 3 && !partial.complete && partial.reconnected == 3 && full.complete && full.unreachable == 0);
    CHECK(quick_health(h).unreachable == 0);
    check_graph(h, 1.0);
}

TEST(upkeep, uk11_a_graph_almost_entirely_unreachable) {
    // Many identical vectors with at most 4 links each, then heavy churn: almost
    // nothing stays reachable. Found by the edge review: reconnection searched only
    // near each vector, the few hosts filled up, and 321 to 440 of 480 vectors stayed
    // unreachable. It now falls back to the nearest reachable vector with a free slot,
    // and continues while rounds make progress.
    std::mt19937 rng(1);
    for (int values : {1, 3}) {
        HnswParams p;
        p.M = 2;
        p.ef_construction = 4;
        HnswIndex h(4, Metric::L2, p);
        for (std::uint64_t i = 0; i < 600; ++i) h.add(i, std::vector<float>{float(int(i) % values), 0, 0, 0});
        for (int u = 0; u < 4000; ++u) {
            const std::uint64_t id = rng() % 600;  // drawn in order: argument evaluation order is unspecified (GCC and Clang differ)
            h.upsert(id, std::vector<float>{float(int(rng()) % values), 0, 0, 0});
        }
        for (std::uint64_t i = 0; i < 600; i += 5) h.remove(i);
        const std::size_t before = quick_health(h).unreachable;
        const UpkeepStats st = h.upkeep();
        std::printf("    %d distinct value(s): %zu of %zu unreachable before upkeep, %zu after\n", values, before, h.size(), st.unreachable);
        // A badly damaged graph, to exercise the fallback (more than half before
        // identical vectors were linked at the source; now 234 to 365 of 480).
        CHECK(before >= 100 && st.complete && st.unreachable == 0 && quick_health(h).unreachable == 0);
    }
}

TEST(upkeep, uk12_identical_vectors_are_linked_at_the_source) {
    // Neighbor selection kept one link per group of copies (every copy was a copy
    // of the first one kept) and broke ties by node number, so with M 8 a fresh
    // build left 396 of 600 vectors unreachable with 12 copies per value, and 591 of
    // 600 when all were identical. Copies of a vector are now kept, ties broken by a
    // hash of the pair.
    HealthOptions quick;
    quick.recall_sample = 0;
    for (int values : {50, 1}) {
        std::mt19937 rng(1);
        HnswParams p;
        p.M = 8;
        p.ef_construction = 32;
        HnswIndex h(4, Metric::L2, p);
        for (std::uint64_t i = 0; i < 600; ++i) h.add(i, std::vector<float>{float(int(i) % values), 0, 0, 0});
        const std::size_t fresh = h.health(quick).unreachable;
        for (int u = 0; u < 4000; ++u) {
            const std::uint64_t id = rng() % 600;  // drawn in order: argument evaluation order is unspecified (GCC and Clang differ)
            h.upsert(id, std::vector<float>{float(int(rng()) % values), 0, 0, 0});
        }
        const std::size_t churned = h.health(quick).unreachable;
        const UpkeepStats st = h.upkeep();
        std::printf("    %2d distinct value(s): unreachable %zu of 600 fresh, %zu after churn, %zu after upkeep\n", values, fresh, churned, st.unreachable);
        if (values == 50) CHECK(fresh == 0 && churned == 0);  // a dozen copies per value: nothing lost at all
        else CHECK(fresh <= 90 && churned <= 90);             // all identical: at most 15% (was 98.5%)
        CHECK(st.complete && st.unreachable == 0);
    }
}
