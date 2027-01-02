/**
 * @file test_rebuild.cpp
 * @brief Tests of the group "rebuild" (run: test_comprehensive --group rebuild).
 */
#include "helpers.h"

// ===========================================================================
// Upkeep step 3: rebuilding while in use, with an atomic swap (RB1-RB7)
// ===========================================================================

TEST(rebuild, rb01_a_quiet_rebuild_is_a_compact) {
    auto data = clustered(2000, 16, 10, 2100);
    HnswIndex h(16, Metric::Cosine);
    for (std::uint64_t i = 0; i < 2000; ++i) h.add(i, data[i], meta_for(i));
    for (std::uint64_t i = 0; i < 2000; i += 3) h.remove(i);
    for (std::uint64_t i = 1; i < 2000; i += 7) h.update(i, data[(i * 13) % 2000]);
    const auto before = records_of(h);
    const RebuildStats st = h.rebuild();
    const HealthReport r = h.health();
    CHECK(st.kept == before.size() && st.reclaimed > 600 && st.caught_up == 0 && !st.codec_retrained && records_of(h) == before);
    CHECK(r.free_slots == 0 && r.slots == r.live && r.unreachable == 0 && r.removals == 0 && r.updates == 0 && *r.recall >= 0.95);
    check_graph(h, 1.0);
}

TEST(rebuild, rb02_retrains_a_drifted_codec) {
    auto before = drifted(1000, 16, 2101, 0.0f), after = drifted(2000, 16, 2102, 0.0f, 3.0f);
    for (bool retrain : {true, false}) {
        HnswParams p;
        p.quantization.codec = CodecKind::SQ8;
        p.quantization.train_after = 1000;
        HnswIndex h(16, Metric::L2, p);
        for (std::uint64_t i = 0; i < 1000; ++i) h.add(i, before[i]);
        for (std::uint64_t i = 0; i < 2000; ++i) h.add(5000 + i, after[i]);
        HealthOptions o;
        o.recall_sample = 0;
        o.retrain_sample = 1000;
        const HealthReport drift = h.health(o);
        RebuildOptions ro;
        ro.retrain = retrain;
        const RebuildStats st = h.rebuild(ro);
        const HealthReport now = h.health(o);
        std::printf("    retrain %s: codec error %.2e -> %.2e (retrained sample %.2e), clipped %.3f -> %.3f\n", retrain ? "on " : "off",
                    *drift.codec_error, *now.codec_error, *now.codec_error_retrained, *drift.clipped, *now.clipped);
        if (retrain) CHECK(st.codec_retrained && *now.codec_error < 3.0 * *now.codec_error_retrained && *now.clipped < 0.01);
        else CHECK(!st.codec_retrained && *now.codec_error == *drift.codec_error && *now.clipped == *drift.clipped);
    }
}

TEST(rebuild, rb03_changes_made_during_a_rebuild_are_kept) {
    // The progress callback runs while the new index is built, without the lock:
    // changes made there are exactly those a rebuild must catch up on.
    auto data = clustered(1500, 8, 6, 2103);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 1000; ++i) h.add(i, data[i], Metadata().set("c", std::int64_t(i % 10)));
    std::size_t calls = 0;
    OperationOptions o;
    o.progress = [&](std::size_t, std::size_t) {
        if (++calls != 2) return;
        h.add(1000, data[1000], Metadata().set("c", std::int64_t(77)));           // new
        h.remove(3);                                                               // gone
        h.update(4, data[1004]);                                                   // moved
        h.upsert(5, data[1005], Metadata().set("c", std::int64_t(55)));            // moved, new metadata
        h.set_metadata(6, Metadata().set("c", std::int64_t(66)));                  // new metadata
        h.remove_where(Filter::eq("c", std::int64_t(9)));                          // 9, 19, ...: gone
        h.set_metadata_where(Filter::eq("c", std::int64_t(8)), Metadata().set("x", std::int64_t(1)));
        h.add_batch(id_range(1100, 50), flatten(Vectors(data.begin() + 1100, data.begin() + 1150)));
        h.remove(1000);                                                            // added, then gone again
    };
    const auto expected = [&] {  // the same changes on a copy, without any rebuild
        auto copy = load_hnsw(save_bytes(h));
        copy->add(1000, data[1000], Metadata().set("c", std::int64_t(77)));
        copy->remove(3);
        copy->update(4, data[1004]);
        copy->upsert(5, data[1005], Metadata().set("c", std::int64_t(55)));
        copy->set_metadata(6, Metadata().set("c", std::int64_t(66)));
        copy->remove_where(Filter::eq("c", std::int64_t(9)));
        copy->set_metadata_where(Filter::eq("c", std::int64_t(8)), Metadata().set("x", std::int64_t(1)));
        copy->add_batch(id_range(1100, 50), flatten(Vectors(data.begin() + 1100, data.begin() + 1150)));
        copy->remove(1000);
        return records_of(*copy);
    }();
    const RebuildStats st = h.rebuild({}, o);
    std::printf("    caught up %zu changed IDs\n", st.caught_up);
    CHECK(calls >= 2 && records_of(h) == expected && st.kept == expected.size() && st.caught_up >= 100 + 50 + 5);
    CHECK(h.search(data[1004], 1)[0].id == 4 && !h.contains(1000) && h.contains(1149));
    check_graph(h, 1.0);
    CHECK(h.health().free_slots <= st.caught_up);  // IDs removed while catching up leave slots for reuse
}

TEST(rebuild, rb04_searches_and_changes_continue_during_a_rebuild) {
    // Small enough for slow builds: under coverage on one core each rebuild of
    // 3,000 vectors took about 40 s, and the busy writer adds catch-up work the
    // longer a rebuild takes (three took 140 s, past the watchdog).
    auto data = clustered(2000, 16, 12, 2104);
    HnswIndex h(16, Metric::L2);
    for (std::uint64_t i = 0; i < 1200; ++i) h.add(i, data[i]);
    std::atomic<bool> done{false};
    std::atomic<long> bad{0};
    std::map<std::uint64_t, std::size_t> shadow;  // ID -> data row, as the writer leaves it
    for (std::uint64_t i = 0; i < 1200; ++i) shadow[i] = i;
    with_watchdog(120, "rb04", [&] {
        std::thread rebuilder([&] {
            for (int round = 0; round < 3; ++round) (void)h.rebuild();
            done = true;
        });
        std::thread writer([&] {
            std::mt19937 rng(7);
            while (!done) {
                const std::uint64_t id = rng() % 1400;
                const std::size_t row = rng() % 2000;
                if (rng() % 3 == 0) {
                    h.remove(id);
                    shadow.erase(id);
                } else {
                    h.upsert(id, data[row]);
                    shadow[id] = row;
                }
            }
        });
        run_threads(2, [&](std::size_t t) {
            while (!done)
                for (const auto& x : h.search(data[t * 11], 10)) bad += long(x.id >= 1400);
        });
        rebuilder.join();
        writer.join();
    });
    bool same = h.size() == shadow.size();
    for (const auto& [id, row] : shadow) same = same && h.get_vector(id) && *h.get_vector(id) == data[row];
    CHECK(bad == 0 && same);
    check_graph(h, 0.99);
}

TEST(rebuild, rb05_cancellation_leaves_the_index_as_it_was) {
    auto data = random_vectors(800, 8, 2105);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 800; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 800; i += 4) h.remove(i);
    const std::string bytes = save_bytes(h);
    OperationOptions late;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    CHECK_THROWS_AS(Cancelled, (void)h.rebuild({}, late));
    std::atomic<bool> cancel{true};
    OperationOptions cancelled;
    cancelled.cancel = &cancel;
    CHECK_THROWS_AS(Cancelled, (void)h.rebuild({}, cancelled));
    CHECK(save_bytes(h) == bytes);
    h.add(5000, data[1]);  // changes after a cancelled rebuild work normally
    CHECK(h.rebuild().kept == 601 && h.contains(5000));  // and a new rebuild runs
}

TEST(rebuild, rb06_one_at_a_time_and_codes_only) {
    auto data = random_vectors(600, 16, 2106);
    HnswIndex h(16, Metric::L2);
    for (std::uint64_t i = 0; i < 600; ++i) h.add(i, data[i]);
    bool refused = false;
    OperationOptions o;
    o.progress = [&](std::size_t, std::size_t) {
        if (refused) return;
        try {
            (void)h.rebuild();
        } catch (const std::logic_error&) {
            refused = true;
        }
    };
    (void)h.rebuild({}, o);
    CHECK(refused && h.size() == 600);
    HnswParams p;
    p.quantization.codec = CodecKind::PQ;
    p.quantization.train_after = 300;
    p.quantization.keep_full_vectors = false;
    HnswIndex lean(16, Metric::L2, p);
    for (std::uint64_t i = 0; i < 600; ++i) lean.add(i, data[i]);
    const auto before = records_of(lean);
    const RebuildStats st = lean.rebuild();  // codes only: nothing to retrain on
    CHECK(!st.codec_retrained && !lean.has_vector_values() && records_of(lean) == before);
    check_graph(lean, 1.0);
}

TEST(rebuild, rb07_out_of_memory_leaves_the_index_as_it_was) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = random_vectors(60, 8, 2107);
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 20;
    HnswIndex h(8, Metric::L2, p);
    for (std::uint64_t i = 0; i < 60; ++i) h.add(i, data[i]);
    for (std::uint64_t i = 0; i < 60; i += 5) h.remove(i);
    std::string bytes = save_bytes(h);
    bool intact = true;
    const long points = sweep_allocation_failures([&] { (void)h.rebuild(); },
                                                  [&] { intact = intact && save_bytes(h) == bytes; });
    std::printf("    %ld allocation points\n", points);
    CHECK(points > 100 && intact && h.health().free_slots == 0);
    CHECK(h.rebuild().kept == 48);  // tracking was reset after every failure
}

TEST(rebuild, rb08_flat_retrains_drifted_lists) {
    auto before = drifted(2000, 16, 2110, 0.0f), after = drifted(4000, 16, 2111, 6.0f);
    IvfParams ivf;
    ivf.lists = 16;
    ivf.probes = 2;
    ivf.train_after = 0;
    FlatIndex f(16, Metric::L2, Schema::dynamic(), {}, ivf);
    for (std::uint64_t i = 0; i < 2000; ++i) f.add(i, before[i]);
    f.train_lists();
    for (std::uint64_t i = 0; i < 4000; ++i) f.add(10000 + i, after[i]);
    HealthOptions o;
    o.retrain_sample = 1000;
    auto scanned = [&] {  // vectors scanned per query with the index's 2 probes
        std::size_t total = 0;
        for (std::size_t q = 0; q < 50; ++q) {
            SearchStats ss;
            SearchOptions so;
            so.stats = &ss;
            (void)f.search(after[q * 37], 10, so);
            total += ss.distance_computations;
        }
        return double(total) / 50.0;
    };
    const HealthReport drift = f.health(o);
    const double work_before = scanned();
    const RebuildStats st = f.rebuild();
    const HealthReport now = f.health(o);
    const double work_after = scanned();
    std::printf("    centroid distance %.1f -> %.1f (retrained sample %.1f), imbalance %.1f -> %.1f; with 2 probes: vectors scanned per query %.0f -> %.0f, recall@10 %.3f -> %.3f\n",
                *drift.centroid_distance, *now.centroid_distance, *now.centroid_distance_retrained, drift.list_imbalance, now.list_imbalance,
                work_before, work_after, *drift.recall, *now.recall);
    CHECK(st.lists_retrained && !st.codec_retrained && st.kept == 6000 && st.caught_up == 0);
    CHECK(*now.centroid_distance < 1.5 * *now.centroid_distance_retrained && now.list_imbalance < 0.3 * drift.list_imbalance);
    // Drifted lists cost speed: a probe scans an oversized list. At the same probes,
    // recall can dip slightly after retraining (fewer vectors scanned: measured
    // 0.881 -> 0.859 with one standard library's data, 0.873 -> 0.874 with another's).
    CHECK(work_after < 0.7 * work_before && *now.recall >= 0.8);
    CHECK(lists_consistent(f));
}

TEST(rebuild, rb09_flat_codec_and_codes_only) {
    auto before = drifted(1000, 16, 2112, 0.0f), after = drifted(2000, 16, 2113, 0.0f, 3.0f);
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = 1000;
    FlatIndex f(16, Metric::L2, Schema::dynamic(), q);
    for (std::uint64_t i = 0; i < 1000; ++i) f.add(i, before[i]);
    for (std::uint64_t i = 0; i < 2000; ++i) f.add(5000 + i, after[i]);
    HealthOptions o;
    o.recall_sample = 0;
    const double clipped = *f.health(o).clipped;
    const RebuildStats st = f.rebuild();
    CHECK(st.codec_retrained && !st.lists_retrained && clipped > 0.2 && *f.health(o).clipped < 0.01);
    QuantizationParams lean = q;
    lean.keep_full_vectors = false;
    IvfParams ivf;
    ivf.lists = 8;
    ivf.train_after = 0;
    FlatIndex c(16, Metric::L2, Schema::dynamic(), lean, ivf);
    for (std::uint64_t i = 0; i < 1000; ++i) c.add(i, before[i]);
    c.train_lists();
    for (std::uint64_t i = 0; i < 2000; ++i) c.add(5000 + i, after[i]);
    const RebuildStats sc = c.rebuild();  // the lists can still be retrained, from decoded codes
    CHECK(!c.has_vector_values() && !sc.codec_retrained && sc.lists_retrained && lists_consistent(c));  // codes kept: nothing to retrain them on
    FlatIndex plain(4, Metric::L2);
    plain.add(1, std::vector<float>{1, 2, 3, 4});
    const RebuildStats nothing = plain.rebuild();  // no codec, no lists: nothing to do
    CHECK(!nothing.codec_retrained && !nothing.lists_retrained && nothing.kept == 1);
}

TEST(rebuild, rb10_flat_changes_during_a_rebuild) {
    auto data = clustered(3000, 8, 8, 2114);
    IvfParams ivf;
    ivf.lists = 12;
    ivf.train_after = 0;
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = 500;
    FlatIndex f(8, Metric::L2, Schema::dynamic(), q, ivf);
    for (std::uint64_t i = 0; i < 2000; ++i) f.add(i, data[i], Metadata().set("c", std::int64_t(i % 10)));
    f.train_lists();
    std::size_t calls = 0;
    OperationOptions o;
    o.progress = [&](std::size_t, std::size_t) {
        if (++calls != 3) return;
        f.add(2000, data[2000]);
        f.remove(7);
        f.update(8, data[2008]);
        f.remove_where(Filter::eq("c", std::int64_t(9)));
        f.add_batch(id_range(2100, 40), flatten(Vectors(data.begin() + 2100, data.begin() + 2140)));
    };
    const RebuildStats st = f.rebuild({}, o);
    std::printf("    caught up %zu rows\n", st.caught_up);
    CHECK(calls >= 3 && st.codec_retrained && st.lists_retrained && st.caught_up >= 1 + 1 + 40 && lists_consistent(f));
    CHECK(f.size() == 2000 + 1 - 1 - 200 + 40 && !f.contains(7) && f.contains(2139) && *f.get_vector(8) == data[2008]);
    // Every list probed: exactly the exact results.
    FlatIndex exact(8, Metric::L2);
    ScanOptions all;
    all.limit = 100000;
    for (const Record& r : f.scan(all).records) exact.add(r.id, r.vector);
    SearchOptions every;
    every.probes = 12;
    bool same = true;
    for (std::size_t qi = 0; qi < 20; ++qi) same = same && same_up_to_ties(f.search(data[qi * 97], 10, every), exact.search(data[qi * 97], 10));
    CHECK(same);
}

TEST(rebuild, rb11_flat_cancellation_and_out_of_memory) {
    auto data = clustered(300, 8, 4, 2115);
    IvfParams ivf;
    ivf.lists = 4;
    ivf.train_after = 0;
    QuantizationParams q;
    q.codec = CodecKind::PQ;
    q.train_after = 100;
    q.pq_subspaces = 2;
    FlatIndex f(8, Metric::L2, Schema::dynamic(), q, ivf);
    for (std::uint64_t i = 0; i < 300; ++i) f.add(i, data[i]);
    f.train_lists();
    const std::string bytes = save_bytes(f);
    OperationOptions late;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    CHECK_THROWS_AS(Cancelled, (void)f.rebuild({}, late));
    CHECK(save_bytes(f) == bytes);
    if constexpr (HNSW_ALLOC_HOOK) {
        bool intact = true;
        std::string current = bytes;
        const long points = sweep_allocation_failures([&] { (void)f.rebuild(); },
                                                      [&] { intact = intact && save_bytes(f) == current; });
        std::printf("    %ld allocation points\n", points);
        CHECK(points > 50 && intact && lists_consistent(f));
    }
    CHECK(f.rebuild().lists_retrained);  // tracking was reset every time
}

TEST(rebuild, rb12_boundaries) {
    auto data = random_vectors(600, 8, 2202);
    HnswIndex empty(8, Metric::L2);
    CHECK(empty.rebuild().kept == 0 && empty.size() == 0);
    HnswIndex gone(8, Metric::L2);
    for (std::uint64_t i = 0; i < 10; ++i) gone.add(i, data[i]);
    for (std::uint64_t i = 0; i < 10; ++i) gone.remove(i);
    const RebuildStats g = gone.rebuild();
    gone.add(5, data[5]);
    CHECK(g.kept == 0 && g.reclaimed == 10 && gone.size() == 1 && gone.search(data[5], 1)[0].id == 5);
    HnswParams later;  // a codec not trained yet stays so
    later.quantization.codec = CodecKind::SQ8;
    later.quantization.train_after = 100;
    HnswIndex untrained(8, Metric::L2, later);
    for (std::uint64_t i = 0; i < 50; ++i) untrained.add(i, data[i]);
    CHECK(!untrained.rebuild().codec_retrained && !untrained.codec_trained());
    // Settings survive: a strict schema, payload indexes, automatic compaction.
    HnswIndex strict(8, Metric::L2, {}, Schema::strict({{"c", FieldType::Keyword}}));
    strict.create_payload_index("c");
    strict.set_auto_compact(0.25);
    for (std::uint64_t i = 0; i < 50; ++i) strict.add(i, data[i], Metadata().set("c", std::to_string(i % 3)));
    strict.rebuild();
    SearchOptions so = with_filter(Filter::eq("c", "1"));
    SearchStats st;
    so.stats = &st;
    (void)strict.search(data[0], 5, 64, so);
    CHECK_THROWS_AS(std::invalid_argument, strict.add(99, data[9], Metadata().set("zz", 1)));
    CHECK(st.exact_count && strict.auto_compact() == 0.25);
    // Automatic compaction renumbering the old index during a rebuild.
    HnswIndex busy(8, Metric::L2);
    for (std::uint64_t i = 0; i < 600; ++i) busy.add(i, data[i]);
    busy.set_auto_compact(0.1);
    std::size_t calls = 0;
    OperationOptions o;
    o.progress = [&](std::size_t, std::size_t) {
        if (++calls == 3)
            for (std::uint64_t i = 0; i < 200; ++i) busy.remove(i);
    };
    busy.rebuild({}, o);
    bool same = busy.size() == 400;
    for (std::uint64_t i = 200; i < 600; ++i) same = same && *busy.get_vector(i) == data[i];
    CHECK(same && quick_health(busy).unreachable == 0);
    // Truncated vectors are kept as given; saving afterwards round-trips.
    HnswParams cut;
    cut.quantization.truncate_to = 4;
    HnswIndex t(8, Metric::L2, cut);
    for (std::uint64_t i = 0; i < 100; ++i) t.add(i, data[i]);
    t.rebuild();
    CHECK(*t.get_vector(1) == data[1] && save_bytes(*load_hnsw(save_bytes(t))) == save_bytes(t));
    // Flat: lists trained, then emptied (found by the edge review: k-means had no points).
    IvfParams ivf;
    ivf.lists = 16;
    ivf.train_after = 0;
    FlatIndex f(8, Metric::L2, Schema::dynamic(), {}, ivf);
    for (std::uint64_t i = 0; i < 100; ++i) f.add(i, data[i]);
    f.train_lists();
    for (std::uint64_t i = 0; i < 95; ++i) f.remove(i);  // fewer vectors than lists
    CHECK(f.rebuild().lists_retrained && load_flat(save_bytes(f))->size() == 5 && lists_consistent(f));
    for (std::uint64_t i = 95; i < 100; ++i) f.remove(i);
    const RebuildStats fe = f.rebuild();
    f.add(1, data[1]);
    CHECK(fe.kept == 0 && !fe.lists_retrained && f.size() == 1 && lists_consistent(f));
}

TEST(rebuild, rb13_every_path) {
    auto data = clustered(800, 8, 6, 2212);
    // HNSW keeping vectors as given (cosine): changes during the rebuild come from those.
    HnswIndex h(8, Metric::Cosine);
    for (std::uint64_t i = 0; i < 400; ++i) h.add(i, data[i]);
    std::size_t calls = 0;
    OperationOptions o;
    o.progress = [&](std::size_t, std::size_t) {
        if (++calls == 2) h.update(5, data[500]);
    };
    const RebuildStats st = h.rebuild({}, o);
    CHECK(st.caught_up == 1 && *h.get_vector(5) == data[500]);
    // Flat: one rebuild at a time; retrain switched off; a binary codec.
    QuantizationParams q;
    q.codec = CodecKind::Binary;
    q.train_after = 100;
    IvfParams ivf;
    ivf.lists = 4;
    ivf.train_after = 0;
    FlatIndex f(8, Metric::L2, Schema::dynamic(), q, ivf);
    for (std::uint64_t i = 0; i < 800; ++i) f.add(i, data[i]);
    f.train_lists();
    bool refused = false;
    OperationOptions nested;
    nested.progress = [&](std::size_t, std::size_t) {
        if (refused) return;
        try {
            (void)f.rebuild();
        } catch (const std::logic_error&) {
            refused = true;
        }
    };
    const RebuildStats fb = f.rebuild({}, nested);
    RebuildOptions keep;
    keep.retrain = false;
    const RebuildStats fk = f.rebuild(keep);
    std::size_t listed = 0;
    bool every = true;
    for (std::size_t s : f.list_sizes()) listed += s;
    for (std::uint64_t i = 0; i < 800; ++i) every = every && f.list_of(i).has_value();
    // Bookkeeping checked directly: lists_consistent also expects a one-probe search
    // to find each vector first, which 1-bit codes rank too coarsely to promise.
    CHECK(refused && fb.codec_retrained && fb.lists_retrained && !fk.codec_retrained && !fk.lists_retrained && listed == 800 && every);
}

TEST(rebuild, rb14_a_codec_keeps_its_number_of_parts) {
    // PQ4 with pq_subspaces chosen: rebuild() trained a codec with the default number, and the
    // file then said one thing and held another.
    const std::vector<float> data = flatten(random_vectors(1200, 24, 2191));
    for (const CodecKind codec : {CodecKind::PQ, CodecKind::PQ4})
        for (const std::size_t parts : {std::size_t(0), std::size_t(3), std::size_t(8)}) {
            QuantizationParams q;
            q.codec = codec;
            q.train_after = 1200;  // on all of them
            q.pq_subspaces = parts;
            FlatIndex f(24, Metric::L2, Schema::dynamic(), q);
            f.add_batch(id_range(0, 1200), data);
            HnswParams p;
            p.quantization = q;
            HnswIndex h(24, Metric::L2, p);
            h.add_batch(id_range(0, 1200), data);
            const std::size_t flat_bytes = f.codec()->code_size(), hnsw_bytes = h.codec()->code_size();
            // Compared with a codec trained again on the same vectors: no drift to speak of.
            HealthOptions compared;
            compared.retrain_sample = 600;
            for (const HealthReport& r : {f.health(compared), h.health(compared)}) {
                REQUIRE(r.codec_error && r.codec_error_retrained);
                CHECK(*r.codec_error < 2.5 * *r.codec_error_retrained && *r.codec_error_retrained < 2.5 * *r.codec_error);
            }
            f.rebuild();
            h.rebuild();
            CHECK(f.codec()->code_size() == flat_bytes && h.codec()->code_size() == hnsw_bytes);
        }
}

TEST(rebuild, rb15_a_plain_flat_index_starts_its_count_again) {
    // Without a codec or lists there is nothing to build anew: the changes stayed counted for
    // ever (health().churn()), and a cancelled rebuild reported success.
    auto data = random_vectors(200, 8, 2115);
    for (const bool compact : {false, true}) {
        FlatIndex f(8, Metric::L2);
        for (std::uint64_t i = 0; i < 200; ++i) f.add(i, data[i]);
        for (std::uint64_t i = 0; i < 50; ++i) f.remove(i);
        f.update(60, data[1]);
        CHECK(f.health().removals == 50 && f.health().updates == 1 && f.health().churn() > 0);
        std::atomic<bool> cancel{true};
        OperationOptions o;
        o.cancel = &cancel;
        if (compact) CHECK_THROWS_AS(Cancelled, f.compact(o));
        else CHECK_THROWS_AS(Cancelled, f.rebuild({}, o));
        CHECK(f.health().removals == 50);
        cancel = false;
        std::vector<std::size_t> seen;
        o.progress = [&](std::size_t done, std::size_t) { seen.push_back(done); };
        if (compact) CHECK(f.compact(o).kept == 150);
        else CHECK(f.rebuild({}, o).kept == 150);
        CHECK(f.health().removals == 0 && f.health().updates == 0 && f.health().churn() == 0);
        CHECK(seen == (std::vector<std::size_t>{0, 1}) && f.size() == 150 && f.search(data[70], 1)[0].id == 70);
    }
}
