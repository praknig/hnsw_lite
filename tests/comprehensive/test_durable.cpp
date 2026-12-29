/**
 * @file test_durable.cpp
 * @brief Tests of the group "durable" (run: test_comprehensive --group durable).
 */
#include "helpers.h"

#if !defined(_WIN32)
#include <csignal>
#endif

// ===========================================================================
// Durability D3: durable directories, checkpoints and recovery (DU1-DU10)
// ===========================================================================

TEST(durable, du01_reopening_recovers_everything) {
    auto data = clustered(800, 8, 6, 2400);
    const std::string dir = durable_dir("du01");
    std::string expected;
    {
        RecoveryStats st;
        auto h = HnswIndex::open_durable(dir, 8, Metric::Cosine, {}, Schema::dynamic(), {}, &st);
        CHECK(st.created && h->durable() && h->size() == 0);
        for (std::uint64_t i = 0; i < 300; ++i) h->add(i, data[i], meta_for(i));
        CHECK(h->checkpoint() == 301);
        for (std::uint64_t i = 300; i < 400; ++i) h->add(i, data[i]);
        (void)h->remove(5);
        h->update(6, data[600]);
        expected = save_bytes(*h);
    }  // closed without a checkpoint: the last changes live only in the log
    RecoveryStats st;
    auto h = HnswIndex::open_durable(dir, 8, Metric::Cosine, {}, Schema::dynamic(), {}, &st);
    CHECK(!st.created && st.snapshot_lsn == 301 && st.replayed == 102 && st.fallbacks == 0 && st.torn_bytes == 0);
    CHECK(save_bytes(*h) == expected);
    h->add(1000, data[700]);  // and logging continues
    h.reset();
    CHECK(HnswIndex::open_durable(dir, 8, Metric::Cosine)->contains(1000));
    std::filesystem::remove_all(dir);
}

TEST(durable, du02_a_crash_after_any_operation) {
    // Copies of the directory taken after every operation (as a crash leaves the
    // files), with checkpoints along the way: each recovers that moment exactly.
    auto data = clustered(600, 8, 6, 2401);
    const std::string dir = durable_dir("du02");
    std::vector<std::pair<std::string, std::string>> moments;  // copy, expected bytes
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        std::mt19937 rng(9);
        for (int step = 0; step < 120; ++step) {
            const std::uint64_t id = rng() % 80;
            const std::size_t row = rng() % 600;
            switch (rng() % 4) {
                case 0: case 1: (void)h->upsert(id, data[row], meta_for(id)); break;
                case 2: (void)h->remove(id); break;
                default: (void)h->set_metadata(id, Metadata().set("s", std::int64_t(step))); break;
            }
            if (step % 37 == 36) (void)h->checkpoint();
            if (step % 6 == 0) moments.push_back({crash_copy(dir, "du02_" + std::to_string(step)), save_bytes(*h)});
        }
    }
    bool all = true;
    for (const auto& [copy, bytes] : moments) {
        all = all && save_bytes(*HnswIndex::open_durable(copy, 8, Metric::L2)) == bytes;
        std::filesystem::remove_all(copy);
    }
    CHECK(all && moments.size() == 20);
    std::filesystem::remove_all(dir);
}

TEST(durable, du03_a_torn_last_write_at_every_byte) {
    auto data = random_vectors(60, 8, 2402);
    const std::string dir = durable_dir("du03");
    std::string before_last;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        for (std::uint64_t i = 0; i < 40; ++i) h->add(i, data[i], meta_for(i));
        before_last = save_bytes(*h);
        h->add(40, data[40], meta_for(40));
    }
    const std::string seg = (std::filesystem::path(dir) / files_of(dir, "wal-").back()).string();
    const std::string bytes = read_file(seg);
    const std::uint64_t last_start = wal::read_segment(seg).valid_end - (wal::kRecordHeaderSize + walop::encode_add(40, data[40], meta_for(40)).size());
    bool ok = true;
    for (std::uint64_t cut = last_start; cut < bytes.size(); ++cut) {
        const std::string copy = crash_copy(dir, "du03c");
        write_file((std::filesystem::path(copy) / files_of(dir, "wal-").back()).string(), bytes.substr(0, cut));
        RecoveryStats st;
        auto h = HnswIndex::open_durable(copy, 8, Metric::L2, {}, Schema::dynamic(), {}, &st);
        ok = ok && save_bytes(*h) == before_last && st.torn_bytes == cut - last_start;
        h->add(50, data[50]);  // the torn tail was cut off: appending continues
        h.reset();
        ok = ok && HnswIndex::open_durable(copy, 8, Metric::L2)->contains(50);
        std::filesystem::remove_all(copy);
    }
    CHECK(ok);
    std::filesystem::remove_all(dir);
}

TEST(durable, du04_damage_that_is_not_a_crash_is_refused) {
    auto data = random_vectors(100, 8, 2403);
    const std::string dir = durable_dir("du04"), other = durable_dir("du04o");
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        for (std::uint64_t i = 0; i < 30; ++i) h->add(i, data[i]);
        (void)h->checkpoint();
        for (std::uint64_t i = 30; i < 60; ++i) h->add(i, data[i]);
        (void)h->checkpoint();
        for (std::uint64_t i = 60; i < 90; ++i) h->add(i, data[i]);
        auto o = HnswIndex::open_durable(other, 8, Metric::L2);
        o->add(1, data[1]);
    }
    const auto segs = files_of(dir, "wal-");
    auto refused = [&](auto damage) {
        const std::string c = crash_copy(dir, "du04c");
        damage(c);
        bool threw = false;
        try {
            (void)HnswIndex::open_durable(c, 8, Metric::L2);
        } catch (const FormatError&) {
            threw = true;
        }
        std::filesystem::remove_all(c);
        return threw;
    };
    auto at = [](const std::string& c, const std::string& f) { return (std::filesystem::path(c) / f).string(); };
    CHECK(segs.size() == 2);  // the first segment was pruned: no kept snapshot needs it
    CHECK(refused([&](const std::string& c) {  // a damaged middle record of the last segment
        std::string b = read_file(at(c, segs[1]));
        b[wal::kHeaderSize + 30] = char(b[wal::kHeaderSize + 30] ^ 1);
        write_file(at(c, segs[1]), b);
    }));
    CHECK(refused([&](const std::string& c) {  // the newest snapshot gone and the segment it relied on too
        std::filesystem::remove(at(c, files_of(c, "snapshot-").back()));
        std::filesystem::remove(at(c, segs[0]));
    }));
    CHECK(refused([&](const std::string& c) {  // a segment of another index
        std::filesystem::copy_file(at(other, files_of(other, "wal-").back()), at(c, segs[1]), std::filesystem::copy_options::overwrite_existing);
    }));
    CHECK(refused([&](const std::string& c) {  // DURABLE damaged
        std::string b = read_file(at(c, "DURABLE"));
        b[17] = char(b[17] ^ 1);
        write_file(at(c, "DURABLE"), b);
    }));
    // A torn record in a segment that is not the last: history lost. (Only with the
    // older snapshot, which needs segs[0]: damage the newest snapshot too.)
    CHECK(refused([&](const std::string& c) {
        const std::string s1 = at(c, segs[0]);
        write_file(s1, read_file(s1).substr(0, read_file(s1).size() - 3));
        std::string snap = read_file(at(c, files_of(c, "snapshot-").back()));
        snap[snap.size() / 2] = char(snap[snap.size() / 2] ^ 1);
        write_file(at(c, files_of(c, "snapshot-").back()), snap);
    }));
    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(other);
}

TEST(durable, du05_falling_back_to_an_older_snapshot) {
    auto data = random_vectors(100, 8, 2404);
    for (std::size_t keep : {std::size_t(2), std::size_t(1)}) {
        const std::string dir = durable_dir("du05");
        std::string expected;
        DurableOptions o;
        o.keep_snapshots = keep;
        {
            auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o);
            for (std::uint64_t i = 0; i < 40; ++i) h->add(i, data[i]);
            (void)h->checkpoint();
            for (std::uint64_t i = 40; i < 80; ++i) h->add(i, data[i]);
            (void)h->checkpoint();
            h->add(90, data[90]);
            expected = save_bytes(*h);
        }
        const std::string newest = (std::filesystem::path(dir) / files_of(dir, "snapshot-").back()).string();
        std::string b = read_file(newest);
        b[b.size() / 2] = char(b[b.size() / 2] ^ 0x40);
        write_file(newest, b);
        if (keep == 2) {
            RecoveryStats st;
            auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o, &st);
            CHECK(st.fallbacks == 1 && st.snapshot_lsn == 41 && save_bytes(*h) == expected);
        } else {
            CHECK_THROWS_AS(FormatError, (void)HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o));  // no fallback kept
        }
        std::filesystem::remove_all(dir);
    }
}

TEST(durable, du06_checkpoints_prune) {
    auto data = random_vectors(200, 8, 2405);
    const std::string dir = durable_dir("du06");
    auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
    for (int round = 0; round < 5; ++round) {
        for (std::uint64_t i = 0; i < 20; ++i) h->add(std::uint64_t(round) * 20 + i, data[std::size_t(round) * 20 + i]);
        (void)h->checkpoint();
    }
    const std::uint64_t again = h->checkpoint(), and_again = h->checkpoint();  // nothing logged since: the same snapshot
    const auto snaps = files_of(dir, "snapshot-"), segs = files_of(dir, "wal-");
    CHECK(again == and_again && again == 101 && snaps.size() == 2 && segs.size() == 2);
    CHECK(snaps[0] == "snapshot-00000000000000000081.idx" && segs[0] == "wal-00000000000000000081.log");
    h.reset();  // close it first: Windows cannot delete the locked LOCK file of an open index
    std::filesystem::remove_all(dir);
}

TEST(durable, du07_one_writer_and_matching_settings) {
    const std::string dir = durable_dir("du07");
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        CHECK_THROWS_AS(std::runtime_error, (void)HnswIndex::open_durable(dir, 8, Metric::L2));  // locked
        CHECK_THROWS_AS(std::logic_error, h->attach_log(new_log(temp_path("du07l"))));
        CHECK_THROWS_AS(std::logic_error, (void)h->detach_log());
    }
    CHECK_THROWS_AS(std::invalid_argument, (void)HnswIndex::open_durable(dir, 9, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, (void)HnswIndex::open_durable(dir, 8, Metric::Cosine));
    CHECK_THROWS_AS(std::invalid_argument, (void)FlatIndex::open_durable(dir, 8, Metric::L2));  // another kind
    DurableOptions none;
    none.keep_snapshots = 0;
    CHECK_THROWS_AS(std::invalid_argument, (void)HnswIndex::open_durable(durable_dir("du07b"), 8, Metric::L2, {}, Schema::dynamic(), none));
    HnswIndex plain(8, Metric::L2);
    CHECK_THROWS_AS(std::logic_error, (void)plain.checkpoint());
    CHECK(!plain.durable() && HnswIndex::open_durable(dir, 8, Metric::L2)->durable());  // unlocked once closed
    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(durable_dir("du07b"));
    std::filesystem::remove(temp_path("du07l"));
}

TEST(durable, du08_crashes_while_creating_or_checkpointing) {
    auto data = random_vectors(50, 8, 2406);
    const std::string dir = durable_dir("du08");
    // Creation cut short before DURABLE existed: created again.
    std::filesystem::create_directories(dir);
    write_file((std::filesystem::path(dir) / "snapshot-00000000000000000001.idx").string(), "partial");
    RecoveryStats st;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), {}, &st);
        CHECK(st.created);
        for (std::uint64_t i = 0; i < 20; ++i) h->add(i, data[i]);
    }
    // A checkpoint cut short after its new segment, before its snapshot; and a
    // snapshot cut short as a temporary file.
    std::string expected;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        expected = save_bytes(*h);
    }
    (void)WalWriter::create((std::filesystem::path(dir) / "wal-00000000000000000021.log").string(), [&] {
        return wal::read_segment((std::filesystem::path(dir) / "wal-00000000000000000001.log").string()).identity;
    }(), 21);
    write_file((std::filesystem::path(dir) / "snapshot-00000000000000000021.idx.tmp").string(), "cut short");
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), {}, &st);
        CHECK(save_bytes(*h) == expected && st.segments == 2 && files_of(dir, "snapshot-").size() == 1);  // the .tmp is gone
        h->add(30, data[30]);
    }
    CHECK(HnswIndex::open_durable(dir, 8, Metric::L2)->contains(30));
    std::filesystem::remove_all(dir);
}

TEST(durable, du09_a_checkpoint_heals_a_failed_log) {
    auto data = random_vectors(50, 8, 2407);
    const std::string dir = durable_dir("du09");
    std::string expected;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        for (std::uint64_t i = 0; i < 20; ++i) h->add(i, data[i]);
        wal_faults::fail_write_after_bytes = static_cast<long long>(wal::kRecordHeaderSize + walop::encode_add(1, data[1], {}).size()) + 3;
        CHECK_THROWS_AS(std::invalid_argument, h->add(1, data[1]));  // logged, fails, its abort cannot be written
        wal_faults::disarm();
        CHECK_THROWS_AS(std::runtime_error, h->add(25, data[25]));  // changes refused
        (void)h->checkpoint();                                       // the snapshot holds the true state
        h->add(25, data[25]);
        expected = save_bytes(*h);
    }
    CHECK(save_bytes(*HnswIndex::open_durable(dir, 8, Metric::L2)) == expected);
    std::filesystem::remove_all(dir);
}

TEST(durable, du10_flat_indexes_and_concurrent_checkpoints) {
    auto data = clustered(2000, 8, 8, 2408);
    const std::string dir = durable_dir("du10");
    IvfParams ivf;
    ivf.lists = 4;
    ivf.train_after = 100;
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = 100;
    std::map<std::uint64_t, std::pair<std::vector<float>, Metadata>> expected;
    {
        auto f = FlatIndex::open_durable(dir, 8, Metric::L2, Schema::dynamic(), q, ivf);
        std::atomic<bool> done{false};
        with_watchdog(60, "du10", [&] {
            std::thread checkpointer([&] {
                for (int c = 0; c < 6; ++c) (void)f->checkpoint();
                done = true;
            });
            run_threads(3, [&](std::size_t t) {
                for (std::uint64_t i = t; i < 1200; i += 3) {
                    f->add(i, data[i], meta_for(i));
                    if (i % 5 == 0) (void)f->remove(i / 2);
                    (void)f->search(data[i], 3);
                }
            });
            checkpointer.join();
        });
        expected = records_of(*f);
    }
    auto f = FlatIndex::open_durable(dir, 8, Metric::L2);
    CHECK(records_of(*f) == expected && lists_consistent(*f));
    f.reset();  // close it first: Windows cannot delete the locked LOCK file of an open index
    std::filesystem::remove_all(dir);
}

TEST(durable, du11_durability_modes) {
    auto data = random_vectors(200, 8, 2410);
    for (Durability mode : {Durability::Buffered, Durability::Grouped, Durability::Synced}) {
        const std::string dir = durable_dir("du11");
        DurableOptions o;
        o.durability = mode;
        o.group_interval = std::chrono::milliseconds(5);
        std::string expected;
        long during = 0, after_close = 0;
        {
            auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o);
            const long start = wal_faults::syncs.load();
            for (std::uint64_t i = 0; i < 50; ++i) h->add(i, data[i]);
            if (mode == Durability::Synced) CHECK(wal_faults::syncs.load() - start >= 50);  // one per change
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            during = wal_faults::syncs.load() - start;
            const long idle = wal_faults::syncs.load();
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            if (mode == Durability::Grouped) CHECK(wal_faults::syncs.load() == idle);  // nothing new: no flush
            expected = save_bytes(*h);
            after_close = wal_faults::syncs.load();
        }
        after_close = wal_faults::syncs.load() - after_close;
        std::printf("    %s: %ld flushes while writing and waiting, %ld on close\n",
                    mode == Durability::Buffered ? "buffered" : mode == Durability::Grouped ? "grouped " : "synced  ", during, after_close);
        if (mode == Durability::Buffered) CHECK(during == 0 && after_close == 1);   // only when closing
        if (mode == Durability::Grouped) CHECK(during >= 1 && during < 50);         // in the background, shared
        CHECK(save_bytes(*HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o)) == expected);
        std::filesystem::remove_all(dir);
    }
    DurableOptions bad;
    bad.group_interval = std::chrono::milliseconds(0);
    CHECK_THROWS_AS(std::invalid_argument, (void)HnswIndex::open_durable(durable_dir("du11b"), 8, Metric::L2, {}, Schema::dynamic(), bad));
    std::filesystem::remove_all(durable_dir("du11b"));
}

TEST(durable, du12_a_failing_sync_in_synced_mode) {
    auto data = random_vectors(50, 8, 2411);
    const std::string dir = durable_dir("du12");
    DurableOptions o;
    o.durability = Durability::Synced;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o);
        for (std::uint64_t i = 0; i < 10; ++i) h->add(i, data[i]);
        wal_faults::fail_sync_after = 0;
        CHECK_THROWS_AS(std::runtime_error, h->add(10, data[10]));  // not durable: reported as failed
        wal_faults::disarm();
        CHECK(!h->contains(10));
        CHECK_THROWS_AS(std::runtime_error, h->add(11, data[11]));  // the log is broken: changes refused
        (void)h->checkpoint();                                       // ... until a checkpoint
        h->add(11, data[11]);
    }
    auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o);
    CHECK(h->size() == 11 && h->contains(11) && !h->contains(10));
    h.reset();  // close it first: Windows cannot delete the locked LOCK file of an open index
    std::filesystem::remove_all(dir);
}

TEST(durable, du12b_a_change_reported_as_failed_does_not_come_back) {
    auto data = random_vectors(5, 8, 2413);
    const std::string dir = durable_dir("du12b");
    DurableOptions o;
    o.durability = Durability::Synced;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o);
        h->add(0, data[0]);
        wal_faults::fail_sync_after = 0;
        CHECK_THROWS_AS(std::runtime_error, h->add(1, data[1]));
        wal_faults::disarm();
    }  // closed without a checkpoint
    for (int round = 0; round < 2; ++round) {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o);
        CHECK(h->contains(0) && !h->contains(1));
        CHECK(h->size() == std::size_t(1 + round));
        h->add(2 + std::uint64_t(round), data[2]);  // and the log goes on after it
    }
    std::filesystem::remove_all(dir);
}

TEST(durable, du12c_a_read_error_is_not_the_end_of_the_log) {
    // Every read of the log fails once while the directory is opened: each time an error,
    // and never a record lost (a short read looked like a write cut short by a crash).
    auto data = random_vectors(5, 8, 2414);
    const std::string dir = durable_dir("du12c");
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        for (std::uint64_t i = 0; i < 5; ++i) h->add(i, data[i]);
    }
    int failures = 0;
    for (long at = 0;; ++at) {
        wal_faults::fail_read_after = at;
        std::unique_ptr<HnswIndex> h;
        try {
            h = HnswIndex::open_durable(dir, 8, Metric::L2);
        } catch (const FormatError&) {
            CHECK(false);  // the disk's fault, not the file's
        } catch (const std::runtime_error&) {
        }
        wal_faults::disarm();
        if (h) break;
        ++failures;
        h = HnswIndex::open_durable(dir, 8, Metric::L2);
        CHECK(h->size() == 5);
        h.reset();
    }
    CHECK(failures > 10);
    std::filesystem::remove_all(dir);
}

TEST(durable, du12e_replaying_without_enough_memory_drops_nothing) {
    // Each allocation of a replay fails once. Those of the last operation were taken for one
    // left unfinished by a crash: it was dropped, and the checkpoint after it kept it so.
#if HNSW_ALLOC_HOOK
    auto data = random_vectors(3, 8, 2416);
    const std::string file = durable_dir("du12e") + ".log";
    const auto log_of = [&](const auto& changes) {
        std::filesystem::remove(file);
        changes(WalWriter::create(file, 1, 1));
        return wal::read_segment(file).records;
    };
    const auto sweep = [](const std::vector<WalRecord>& records, const auto& make) {
        for (long n = 0;; ++n) {
            auto x = make();
            bool dropped = false, refused = false;
            alloc_hook::fail_after(n);
            try {
                dropped = x->replay(records);
            } catch (const std::bad_alloc&) {
                refused = true;
            }
            const bool fired = alloc_hook::fired;
            alloc_hook::disarm();
            CHECK(!dropped && refused == fired);
            if (!fired) {
                CHECK(x->size() == 3);
                return n;
            }
        }
    };
    CHECK(sweep(log_of([&](WalWriter w) {
                    for (std::uint64_t i = 0; i < 3; ++i) (void)w.append(walop::kAdd, walop::encode_add(i, data[i], {}));
                }),
                [] { return std::make_unique<HnswIndex>(8, Metric::L2); }) > 10);
    CollectionOptions o;
    o.dim = 8;
    const std::string dir = durable_dir("du12e");
    {
        const auto c = Collection::open(dir, o);
        for (std::uint64_t i = 0; i < 3; ++i) {
            Document d;
            d.vector = data[i];
            d.text = "word" + std::to_string(i);
            c->add(i, d);
        }
    }
    CHECK(sweep(wal::read_segment(dir + "/wal-00000000000000000001.log").records, [&] { return std::make_unique<Collection>(o); }) > 10);
    std::filesystem::remove_all(dir);
    std::filesystem::remove(file);
#endif
}

TEST(durable, du12f_a_removal_stopped_half_way_is_logged_as_far_as_it_went) {
    // The whole removal was marked as failed: the documents it had removed came back.
#if HNSW_ALLOC_HOOK
    CollectionOptions o;
    o.dim = 4;
    o.metric = Metric::L2;
    const auto data = random_vectors(12, 4, 2417);
    const std::string dir = durable_dir("du12f");
    int partial = 0;
    for (long n = 0; n < 400; n += 3) {
        std::set<std::uint64_t> left;
        {
            const auto c = Collection::open(dir, o);
            for (std::uint64_t i = 0; i < 12; ++i) {
                Document d;
                d.vector = data[i];
                d.text = "word";
                d.metadata.set("a", std::int64_t(i % 3));
                (void)c->upsert(i, d);
            }
            alloc_hook::fail_after(n);
            try {
                (void)c->remove_where(Filter::ge("a", std::int64_t(1)));
            } catch (const std::bad_alloc&) {
            }
            alloc_hook::disarm();
            for (std::uint64_t i = 0; i < 12; ++i)
                if (c->contains(i)) left.insert(i);
            partial += left.size() > 4 && left.size() < 12;
        }
        const auto c = Collection::open(dir, o);
        CHECK(c->size() == left.size());
        for (const std::uint64_t i : left) CHECK(c->contains(i));
    }
    CHECK(partial > 5);
    std::filesystem::remove_all(dir);
#endif
}

TEST(durable, du12d_a_lost_identity_file_deletes_nothing) {
    auto data = random_vectors(5, 8, 2415);
    const std::string dir = durable_dir("du12d");
    for (const bool checkpoint : {false, true}) {
        {
            auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
            for (std::uint64_t i = 0; i < 5; ++i) h->add(i, data[i]);
            if (checkpoint) (void)h->checkpoint();
        }
        std::filesystem::rename(dir + "/DURABLE", dir + "-kept");
        CHECK_THROWS_AS(FormatError, (void)HnswIndex::open_durable(dir, 8, Metric::L2));
        std::filesystem::rename(dir + "-kept", dir + "/DURABLE");
        CHECK(HnswIndex::open_durable(dir, 8, Metric::L2)->size() == 5);
        std::filesystem::remove_all(dir);
    }
}

TEST(durable, du12g_a_relative_directory_and_a_program_that_moves) {
    // Later segments and snapshots were written relative to the new working directory.
    namespace fs = std::filesystem;
    const fs::path before = fs::current_path();
    const std::string dir = durable_dir("du12g");
    fs::create_directories(dir + "/a");
    fs::create_directories(dir + "/b");
    const auto data = random_vectors(9, 4, 12);
    fs::current_path(dir + "/a");
    {
        const auto h = HnswIndex::open_durable("index", 4, Metric::L2);
        h->add(1, data[1]);
        fs::current_path(dir + "/b");
        CHECK(h->checkpoint() == 2);
        h->add(2, data[2]);
        CHECK(h->checkpoint() == 3);
    }
    CHECK(fs::is_empty(dir + "/b"));
    fs::current_path(before);
    CHECK(HnswIndex::open_durable(dir + "/a/index", 4, Metric::L2)->size() == 2);
    fs::remove_all(dir);
}

TEST(durable, du12h_a_directory_moved_or_replaced_while_open) {
#if !defined(_WIN32)  // (there, a directory with an open file cannot be moved)
    // A checkpoint wrote into the index that had taken its place, which then could not be opened.
    const std::string dir = durable_dir("du12h"), moved = durable_dir("du12h_moved");
    const auto data = random_vectors(9, 4, 13);
    const auto old = HnswIndex::open_durable(dir, 4, Metric::L2);
    old->add(1, data[1]);
    std::filesystem::rename(dir, moved);
    CHECK_THROWS_AS(std::runtime_error, (void)old->checkpoint());
    {
        const auto other = HnswIndex::open_durable(dir, 4, Metric::L2);
        other->add(7, data[7]);
        CHECK_THROWS_AS(std::runtime_error, (void)old->checkpoint());
    }
    const auto other = HnswIndex::open_durable(dir, 4, Metric::L2);
    CHECK(other->size() == 1 && other->contains(7));
    old->add(2, data[2]);  // logged in its own file, wherever that is
    std::filesystem::remove_all(dir);
    std::filesystem::rename(moved, dir);
    CHECK(old->checkpoint() == 3);  // back in place
    std::filesystem::remove_all(dir);
#endif
}

TEST(durable, du12i_files_that_are_not_ours) {
    // Names almost like ours (a number beyond 64 bits stopped the directory from opening).
    const std::string dir = durable_dir("du12i");
    const auto data = random_vectors(9, 4, 14);
    { HnswIndex::open_durable(dir, 4, Metric::L2)->add(1, data[1]); }
    for (const char* name : {"snapshot-99999999999999999999.idx", "wal-99999999999999999999.log", "snapshot-0000000000000000000x.idx", "wal-+0000000000000000005.log", "snapshot-.idx", "notes.txt"})
        std::ofstream(dir + "/" + name) << "x";
    std::filesystem::create_directory(dir + "/snapshot-00000000000000000009.idx");
    {
        const auto h = HnswIndex::open_durable(dir, 4, Metric::L2);
        CHECK(h->size() == 1);
        h->add(2, data[2]);
        CHECK(h->checkpoint() == 3);
    }
    CHECK(HnswIndex::open_durable(dir, 4, Metric::L2)->size() == 2 && std::filesystem::exists(dir + "/notes.txt"));
    std::filesystem::remove_all(dir);
}

TEST(durable, du12j_a_forked_process_leaves_the_directory_alone) {
#if defined(__linux__) && !defined(__SANITIZE_THREAD__)
    if (emulated_cpu()) return;
    // It kept a closed directory locked, and what it changed was written over the parent's log.
    const std::string dir = durable_dir("du12j"), other = durable_dir("du12j_c");
    const auto data = random_vectors(9, 4, 15);
    CollectionOptions o;
    o.dim = 4;
    o.maintenance.mode = Maintenance::Background;
    auto h = HnswIndex::open_durable(dir, 4, Metric::L2);
    auto c = Collection::open(other, o);
    Document d;
    d.vector = data[1];
    h->add(1, data[1]);
    c->add(std::uint64_t(1), d);
    const pid_t child = ::fork();
    if (child == 0) {
        ::alarm(20);
        const auto refused = [](auto&& f) {
            try {
                f();
            } catch (const std::runtime_error& e) {
                return std::string(e.what()).find("fork") != std::string::npos;
            }
            return false;
        };
        bool ok = h->search(data[1], 1).size() == 1 && c->size() == 1 && c->maintenance_status().rounds < 1000000;  // it can read
        ok = ok && refused([&] { h->add(2, data[2]); }) && refused([&] { (void)h->checkpoint(); });
        ok = ok && refused([&] { c->add(std::uint64_t(2), d); }) && refused([&] { (void)c->checkpoint(); });
        h.reset();  // without waiting for threads it does not have, or unlocking
        c.reset();
        bool locked = false;
        try {
            (void)HnswIndex::open_durable(dir, 4, Metric::L2);
        } catch (const std::runtime_error&) {
            locked = true;
        }
        ::_exit(ok && locked ? 0 : 1);
    }
    REQUIRE(child > 0);
    int status = -1;
    ::waitpid(child, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    h->add(3, data[3]);
    const pid_t idle = ::fork();
    if (idle == 0) {
        ::sleep(60);
        ::_exit(0);
    }
    REQUIRE(idle > 0);
    h.reset();
    c.reset();
    const auto again = HnswIndex::open_durable(dir, 4, Metric::L2);  // it said: in use
    CHECK(again->size() == 2 && again->contains(3) && Collection::open(other, o)->size() == 1);
    ::kill(idle, SIGKILL);
    ::waitpid(idle, &status, 0);
    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(other);
#endif
}

TEST(durable, du13_an_operation_unfinished_at_a_crash) {
    // A crash after an operation was logged and failed, before its abort record:
    // the final record fails on replay and is dropped; a checkpoint follows, so it is
    // never replayed again. The same failure earlier in the log is refused.
    auto data = random_vectors(50, 8, 2412);
    const std::string dir = durable_dir("du13");
    std::string expected;
    std::uint64_t identity = 0;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        for (std::uint64_t i = 0; i < 10; ++i) h->add(i, data[i]);
        expected = save_bytes(*h);
    }
    const std::string seg = (std::filesystem::path(dir) / files_of(dir, "wal-").back()).string();
    identity = wal::read_segment(seg).identity;
    {
        WalWriter w = WalWriter::open(seg, identity);
        (void)w.append(walop::kAdd, walop::encode_add(3, data[3], {}));  // a duplicate: fails on replay
    }
    const std::string copy = crash_copy(dir, "du13c");
    RecoveryStats st;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), {}, &st);
        CHECK(st.dropped_unfinished && save_bytes(*h) == expected);
        h->add(20, data[20]);
    }
    CHECK(HnswIndex::open_durable(dir, 8, Metric::L2)->contains(20));  // and stays recoverable afterwards
    {
        WalWriter w = WalWriter::open((std::filesystem::path(copy) / files_of(copy, "wal-").back()).string(), identity);
        (void)w.append(walop::kAdd, walop::encode_add(21, data[21], {}));  // the failure is now not the last
    }
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::open_durable(copy, 8, Metric::L2));
    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(copy);
}

#ifndef _WIN32
namespace {
/// What each thread of a process is waiting for, as Linux tells it (nothing elsewhere).
void print_threads_of(pid_t process) {
    const std::filesystem::path tasks = "/proc/" + std::to_string(process) + "/task";
    std::error_code none;
    for (const auto& task : std::filesystem::directory_iterator(tasks, none)) {
        std::printf("      thread %s:", task.path().filename().c_str());
        for (const char* what : {"stat", "wchan", "syscall"}) {
            std::ifstream in(task.path() / what);
            std::string line;
            if (std::getline(in, line)) std::printf(" %s=%.80s", what, line.c_str());
        }
        std::printf("\n");
    }
    std::fflush(stdout);
}
}  // namespace
#endif

TEST(durable, du14_real_process_kills) {
#ifdef _WIN32
    SKIP("needs fork (POSIX)");
#else
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("fork under sanitizers is unreliable");
    // QEMU 8.2 (user mode) copies locks of its own that a thread just joined may still hold: the
    // child then waits for ever before running a line of ours. A program of nothing but a joined
    // thread and a fork hangs the same way there, and never in 85,000 forks on a real CPU.
    if (emulated_cpu()) SKIP("fork after a thread hangs in QEMU itself");
    // A child writes a known sequence, telling the parent after each acknowledged
    // addition; the parent kills it (SIGKILL) at a random moment and recovers. Every
    // acknowledged addition must be there, and nothing but a prefix of the sequence.
    auto data = random_vectors(4000, 8, 2413);
    std::mt19937 rng(17);
    bool ok = true;
    int runs = 0;
    for (Durability mode : {Durability::Buffered, Durability::Grouped, Durability::Synced}) {
        for (int round = 0; round < 3; ++round) {
            const std::string dir = durable_dir("du14");
            int pipe_fd[2];
            if (::pipe(pipe_fd) != 0) SKIP("no pipe");
            const pid_t child = ::fork();
            if (child == 0) {
                ::close(pipe_fd[0]);
                DurableOptions o;
                o.durability = mode;
                auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), o);
                for (std::uint64_t i = 0; i < 4000; ++i) {
                    h->add(i, data[i]);
                    if (i % 25 == 24) (void)h->checkpoint();
                    const std::uint32_t acked = std::uint32_t(i + 1);
                    if (::write(pipe_fd[1], &acked, sizeof acked) != sizeof acked) ::_exit(3);
                }
                ::_exit(0);
            }
            ::close(pipe_fd[1]);
            const auto kill_after = static_cast<std::uint32_t>(20 + rng() % 400);
            std::uint32_t acked = 0, value = 0;
            // Each addition takes milliseconds: a child silent for a minute is stuck. Say where, and
            // fail, rather than wait for ever (a CI job once did, until it was cancelled: QEMU, above).
            pollfd ready{pipe_fd[0], POLLIN, 0};
            bool stuck = false;
            while (acked < kill_after && !stuck) {
                const int events = ::poll(&ready, 1, 60000);
                if (events < 0 && errno == EINTR) continue;
                if (events == 0) stuck = true;
                else if (::read(pipe_fd[0], &value, sizeof value) == sizeof value) acked = value;
                else break;
            }
            if (stuck) {
                std::printf("    the child is stuck: durability mode %d, round %d, %u additions acknowledged\n", int(mode), round, unsigned(acked));
                print_threads_of(child);
            }
            ::kill(child, SIGKILL);
            int status = 0;
            ::waitpid(child, &status, 0);
            while (::read(pipe_fd[0], &value, sizeof value) == sizeof value) acked = value;  // acknowledged before dying
            ::close(pipe_fd[0]);
            RecoveryStats st;
            auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), {}, &st);
            bool prefix = h->size() >= acked && h->size() <= acked + 1;  // an addition being made may be in the log
            for (std::uint64_t i = 0; i < h->size() && prefix; ++i) prefix = h->get_vector(i) && *h->get_vector(i) == data[i];
            ok = ok && prefix && !stuck;
            ++runs;
            h.reset();
            std::filesystem::remove_all(dir);
        }
    }
    if (ok) std::printf("    %d kills (3 modes x 3), every acknowledged addition recovered\n", runs);
    CHECK(ok && runs == 9);
#endif
}

TEST(durable, du16_a_crash_while_creating_a_log_segment) {
    // Found by du14 on CI: a writer killed after a new segment's file appeared but before
    // its header was complete left the directory unopenable ("log segment header
    // incomplete"). Such a newest segment cannot hold a record, so it is discarded.
    auto data = random_vectors(30, 4, 4900);
    for (const std::size_t size : {std::size_t(0), std::size_t(17), wal::kHeaderSize}) {  // empty, partial, all zeros
        const std::string dir = durable_dir("du16");
        {
            auto h = HnswIndex::open_durable(dir, 4, Metric::L2);
            for (std::uint64_t i = 0; i < 20; ++i) h->add(i, data[i]);
        }
        const std::string torn = dir + "/wal-" + std::string(19, '0') + "9.log";  // newer than any segment
        std::ofstream(torn, std::ios::binary).write(std::string(size, '\0').data(), static_cast<std::streamsize>(size));
        RecoveryStats st;
        {
            auto h = HnswIndex::open_durable(dir, 4, Metric::L2, {}, Schema::dynamic(), {}, &st);
            CHECK(h->size() == 20 && h->search(data[3], 1)[0].id == 3 && !std::filesystem::exists(torn));
            h->add(20, data[20]);  // and it keeps working
        }
        auto again = HnswIndex::open_durable(dir, 4, Metric::L2);
        CHECK(again->size() == 21);
        again.reset();
        std::filesystem::remove_all(dir);
    }
    // The same defect in an older segment, or with data after the header, is still refused.
    const std::string dir = durable_dir("du16b");
    {
        auto h = HnswIndex::open_durable(dir, 4, Metric::L2);
        h->add(1, data[1]);
    }
    std::string first;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().filename().string().rfind("wal-", 0) == 0) first = e.path().string();
    std::ofstream(first, std::ios::binary | std::ios::trunc).write("partial", 7);  // the only segment, but now a newer one follows
    const std::string newer = dir + "/wal-" + std::string(19, '0') + "9.log";
    std::ofstream(newer, std::ios::binary).write(std::string(10, 'x').data(), 10);
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::open_durable(dir, 4, Metric::L2));
    std::filesystem::remove_all(dir);
}

TEST(durable, du17_a_sparse_index_recovers_every_change) {
    // Every write a SparseIndex logs, with checkpoints along the way: copies of the
    // directory taken after operations (as a crash leaves the files) each recover that
    // moment exactly, aborted operations included.
    const std::string dir = durable_dir("du17");
    std::vector<std::pair<std::string, std::string>> moments;  // copy, expected bytes
    auto vec = [](std::mt19937& rng) {
        SparseVector v;
        for (std::uint32_t t = 0; t < 30; ++t)
            if (rng() % 6 == 0) {
                v.indices.push_back(t);
                v.values.push_back(float(rng() % 9 + 1) / 4.0f);
            }
        if (v.empty()) v = {{1}, {1.0f}};
        return v;
    };
    std::size_t aborted = 0;
    {
        auto s = SparseIndex::open_durable(dir);
        std::mt19937 rng(17);
        for (int step = 0; step < 160; ++step) {
            const std::uint64_t id = rng() % 60;
            const Metadata md = Metadata().set("g", std::int64_t(rng() % 4)).set("lang", rng() % 2 ? "en" : "fr");
            switch (rng() % 9) {
                case 0: if (!s->contains(id)) s->add(id, vec(rng), md); break;
                case 1: (void)s->upsert(id, vec(rng), md); break;
                case 2: (void)s->upsert(id, vec(rng)); break;       // metadata kept
                case 3: (void)s->update(id, vec(rng), md); break;
                case 4: (void)s->update(id, vec(rng)); break;
                case 5: (void)s->set_metadata(id, Metadata().set("s", std::int64_t(step))); break;
                case 6: (void)s->remove(id); break;
                case 7: {
                    const std::vector<std::uint64_t> ids{id, (id + 1) % 60, 999};
                    (void)s->remove_batch(ids);
                    break;
                }
                default:
                    if (rng() % 2) (void)s->remove_where(Filter::eq("g", std::int64_t(rng() % 4)) && Filter::eq("lang", "fr"));
                    else s->compact();
            }
            if (step % 23 == 11 && s->contains(id)) {  // logged, then refused: an abort record
                try {
                    (void)s->set_metadata(id, Metadata().set("g", "not an integer"));
                } catch (const std::invalid_argument&) {
                    ++aborted;
                }
            }
            if (step % 41 == 40) (void)s->checkpoint();
            if (step % 8 == 0) moments.push_back({crash_copy(dir, "du17_" + std::to_string(step)), save_bytes(*s)});
        }
        moments.push_back({std::string(), save_bytes(*s)});  // the final state, after a normal close
        CHECK_THROWS_AS(std::runtime_error, (void)SparseIndex::open_durable(dir));  // locked by this process
    }
    bool all = true;
    for (const auto& [copy, bytes] : moments) {
        if (copy.empty()) continue;
        all = all && save_bytes(*SparseIndex::open_durable(copy)) == bytes;
        std::filesystem::remove_all(copy);
    }
    RecoveryStats st;
    auto again = SparseIndex::open_durable(dir, Schema::dynamic(), {}, &st);
    CHECK(all && aborted > 0 && moments.size() == 21 && save_bytes(*again) == moments.back().second && st.replayed > 0);
    again.reset();
    // A directory of another kind is refused.
    const std::string other = durable_dir("du17_hnsw");
    (void)HnswIndex::open_durable(other, 4, Metric::L2);
    CHECK_THROWS_AS(std::invalid_argument, (void)SparseIndex::open_durable(other));  // another kind, as for the other types
    std::filesystem::remove_all(other);
    std::filesystem::remove_all(dir);
}

TEST(durable, du18_identify_without_loading) {
    // identify() reads headers only: every file kind, durable directories with their
    // snapshots and log segments, and refusals for anything else.
    const std::string d = durable_dir("du18");
    std::filesystem::create_directories(d);
    HnswIndex h(4, Metric::L2);
    h.add(1, std::vector<float>{1, 0, 0, 0});
    h.save(d + "/h.idx");
    FlatIndex f(4, Metric::L2);
    f.save(d + "/f.idx");
    SparseIndex s;
    s.save(d + "/s.idx");
    Collection c(CollectionOptions::preset(4));
    c.save(d + "/c.col");
    for (const auto& [file, kind] : std::vector<std::pair<std::string, StoredKind>>{
             {"h.idx", StoredKind::Hnsw}, {"f.idx", StoredKind::Flat}, {"s.idx", StoredKind::Sparse}, {"c.col", StoredKind::Collection}}) {
        const StoredInfo i = identify(d + "/" + file);
        CHECK(i.kind == kind && !i.durable && i.version == persist::kVersion && i.bytes == std::filesystem::file_size(d + "/" + file));
    }
    CHECK(std::string(stored_kind_name(StoredKind::Collection)) == "collection");
    {
        auto x = SparseIndex::open_durable(d + "/sd");
        x->add(1, SparseVector{{1}, {1.0f}});
        (void)x->checkpoint();
        x->add(2, SparseVector{{2}, {1.0f}});
    }
    const StoredInfo dir = identify(d + "/sd");
    CHECK(dir.durable && dir.kind == StoredKind::Sparse && dir.identity != 0 && !dir.snapshots.empty() && !dir.segments.empty() &&
          dir.version == persist::kVersion && dir.bytes > 0 && std::is_sorted(dir.snapshots.begin(), dir.snapshots.end()));
    std::ofstream(d + "/notes.txt") << "not an index";
    std::filesystem::create_directories(d + "/empty");
    CHECK_THROWS_AS(FormatError, (void)identify(d + "/notes.txt"));
    CHECK_THROWS_AS(FormatError, (void)identify(d + "/empty"));
    CHECK_THROWS_AS(std::runtime_error, (void)identify(d + "/missing.idx"));
    std::filesystem::remove_all(d);
}

TEST(durable, du19_sparse_index_crash_edges) {
    // A durable sparse index: an operation unfinished at a crash (dropped, then a
    // checkpoint), a torn last record at every byte, every durability mode, and refusals.
    const std::string dir = durable_dir("du19");
    std::string expected;
    {
        auto s = SparseIndex::open_durable(dir);
        for (std::uint64_t i = 0; i < 10; ++i) s->add(i, SparseVector{{std::uint32_t(i), 50}, {1.0f, 0.5f}}, Metadata().set("n", std::int64_t(i)));
        expected = save_bytes(*s);
        CHECK_THROWS_AS(std::logic_error, (void)s->replay({}));  // its log is attached: replayed changes would be logged again
    }
    const std::string seg = (std::filesystem::path(dir) / files_of(dir, "wal-").back()).string();
    const std::uint64_t identity = wal::read_segment(seg).identity;
    const SparseVector dup{{3}, {1.0f}};
    {
        WalWriter w = WalWriter::open(seg, identity);
        (void)w.append(walop::kSparseWrite, walop::encode_sparse_write(walop::kSparseAdd, 3, dup, nullptr));  // a duplicate: fails on replay
    }
    const std::string copy = crash_copy(dir, "du19c");
    {
        RecoveryStats st;
        auto s = SparseIndex::open_durable(dir, Schema::dynamic(), {}, &st);
        CHECK(st.dropped_unfinished && save_bytes(*s) == expected);
        s->add(20, SparseVector{{20}, {1.0f}});
    }
    CHECK(SparseIndex::open_durable(dir)->contains(20));  // the checkpoint after the drop: recoverable afterwards
    {
        WalWriter w = WalWriter::open((std::filesystem::path(copy) / files_of(copy, "wal-").back()).string(), identity);
        (void)w.append(walop::kSparseWrite, walop::encode_sparse_write(walop::kSparseAdd, 21, dup, nullptr));  // the failure is now not the last
    }
    CHECK_THROWS_AS(FormatError, (void)SparseIndex::open_durable(copy));
    std::filesystem::remove_all(copy);
    std::filesystem::remove_all(dir);
    // A torn last record, cut at every byte.
    const std::string tdir = durable_dir("du19t");
    std::string before_last;
    const SparseVector last{{7, 8, 9}, {1.0f, 2.0f, 3.0f}};
    const Metadata last_md = Metadata().set("n", std::int64_t(99));
    {
        auto s = SparseIndex::open_durable(tdir);
        for (std::uint64_t i = 0; i < 5; ++i) s->add(i, SparseVector{{std::uint32_t(i)}, {1.0f}});
        before_last = save_bytes(*s);
        s->add(5, last, last_md);
    }
    const std::string tseg = (std::filesystem::path(tdir) / files_of(tdir, "wal-").back()).string();
    const std::string bytes = read_file(tseg);
    const std::uint64_t last_start = wal::read_segment(tseg).valid_end -
                                     (wal::kRecordHeaderSize + walop::encode_sparse_write(walop::kSparseAdd, 5, last, &last_md).size());
    bool torn_ok = true;
    for (std::uint64_t cut = last_start; cut < bytes.size(); ++cut) {
        const std::string c = crash_copy(tdir, "du19tc");
        write_file((std::filesystem::path(c) / files_of(tdir, "wal-").back()).string(), bytes.substr(0, cut));
        RecoveryStats st;
        auto s = SparseIndex::open_durable(c, Schema::dynamic(), {}, &st);
        torn_ok = torn_ok && save_bytes(*s) == before_last && st.torn_bytes == cut - last_start;
        s->add(9, SparseVector{{1}, {1.0f}});  // appending continues after the cut
        s.reset();
        torn_ok = torn_ok && SparseIndex::open_durable(c)->contains(9);
        std::filesystem::remove_all(c);
    }
    CHECK(torn_ok);
    std::filesystem::remove_all(tdir);
    // Every durability mode, and refusals on an index that is not durable.
    for (const Durability mode : {Durability::Buffered, Durability::Grouped, Durability::Synced}) {
        const std::string mdir = durable_dir("du19m");
        DurableOptions o;
        o.durability = mode;
        {
            auto s = SparseIndex::open_durable(mdir, Schema::dynamic(), o);
            s->add(1, SparseVector{{1}, {1.0f}});
        }
        CHECK(SparseIndex::open_durable(mdir, Schema::dynamic(), o)->contains(1));
        std::filesystem::remove_all(mdir);
    }
    SparseIndex plain;
    CHECK_THROWS_AS(std::logic_error, (void)plain.checkpoint());
    CHECK(!plain.replay({}));  // nothing to replay, and no log attached: fine
}

TEST(durable, du20_identify_edges) {
    const std::string d = durable_dir("du20");
    std::filesystem::create_directories(d);
    {  // a disk index file
        std::vector<std::uint64_t> ids;
        std::vector<float> flat;
        for (std::uint64_t i = 0; i < 40; ++i) {
            ids.push_back(i);
            for (int j = 0; j < 4; ++j) flat.push_back(float(i * 4 + j));
        }
        DiskIndex::build(d + "/disk.idx", ids, flat, 4, Metric::L2);
    }
    CHECK(identify(d + "/disk.idx").kind == StoredKind::Disk && std::string(stored_kind_name(StoredKind::Disk)) == "disk");
    auto write = [&](const std::string& name, const std::string& bytes) { write_file(d + "/" + name, bytes); };
    write("short.idx", "HNSWLI");                                                  // shorter than a header
    write("magic-only.idx", std::string("HNSWLITE", 8));                           // the magic, nothing after
    std::string unknown(24, '\0');
    std::memcpy(unknown.data(), "HNSWLITE", 8);
    unknown[16] = 9;                                                               // a kind no version has
    write("unknown.idx", unknown);
    for (const char* f : {"short.idx", "magic-only.idx", "unknown.idx"}) CHECK_THROWS_AS(FormatError, (void)identify(d + "/" + f));
    // Durable directories: a damaged DURABLE file, an unknown kind, no snapshot.
    {
        auto x = SparseIndex::open_durable(d + "/ok");
        x->add(1, SparseVector{{1}, {1.0f}});
    }
    const std::string meta = read_file(d + "/ok/DURABLE");
    std::filesystem::create_directories(d + "/damaged");
    std::string bad = meta;
    bad[20] ^= 1;  // the identity changed: the checksum no longer matches
    write_file(d + "/damaged/DURABLE", bad);
    CHECK_THROWS_AS(FormatError, (void)identify(d + "/damaged"));
    std::filesystem::create_directories(d + "/kind");
    std::string kind = meta;
    kind[8] = 9;
    const std::uint32_t crc = persist::crc32(0, reinterpret_cast<const unsigned char*>(kind.data()), 28);
    for (int i = 0; i < 4; ++i) kind[28 + i] = char((crc >> (8 * i)) & 0xFF);
    write_file(d + "/kind/DURABLE", kind);
    CHECK_THROWS_AS(FormatError, (void)identify(d + "/kind"));
    std::filesystem::create_directories(d + "/short");
    write_file(d + "/short/DURABLE", meta.substr(0, 20));  // shorter than its 32 bytes
    CHECK_THROWS_AS(FormatError, (void)identify(d + "/short"));
    std::filesystem::create_directories(d + "/ok/a-folder");  // not a file: not counted in bytes
    const StoredInfo with_folder = identify(d + "/ok");
    std::uint64_t files = 0;
    for (const auto& e : std::filesystem::directory_iterator(d + "/ok"))
        if (e.is_regular_file()) files += e.file_size();
    CHECK(with_folder.bytes == files && files > 0);
    std::filesystem::create_directories(d + "/nosnap");
    write_file(d + "/nosnap/DURABLE", meta);
    const StoredInfo none = identify(d + "/nosnap");
    CHECK(none.durable && none.kind == StoredKind::Sparse && none.snapshots.empty() && none.segments.empty() && none.version == 0);
    std::filesystem::remove_all(d);
}

TEST(durable, du21_sparse_log_record_refusals) {
    // The sparse write record's own checks, and a sparse index replaying records of
    // another index type.
    const Metadata md = Metadata().set("n", std::int64_t(1));
    const std::vector<unsigned char> good = walop::encode_sparse_write(walop::kSparseUpsert, 7, SparseVector{{1, 2}, {1.0f, 2.0f}}, &md);
    const walop::Op op = walop::decode(walop::kSparseWrite, good);
    CHECK(op.mode == walop::kSparseUpsert && op.ids == std::vector<std::uint64_t>{7} && op.sparse.indices.size() == 2 && op.metadata.size() == 1);
    auto refused = [&](std::size_t at, unsigned char value) {
        std::vector<unsigned char> bad = good;
        bad[at] = value;
        try {
            (void)walop::decode(walop::kSparseWrite, bad);
        } catch (const FormatError&) {
            return true;
        }
        return false;
    };
    CHECK(refused(0, 3));                                // an unknown mode
    CHECK(refused(1 + 8 + 7, 0x7F));                     // more terms than the record has bytes
    CHECK(refused(1 + 8 + 8 + 2 * 4 + 2 * 4, 2));        // a metadata flag that is neither 0 nor 1
    const WalRecord foreign{1, walop::kAdd, walop::encode_add(1, std::vector<float>{1, 0}, {})};
    const WalRecord sparse_add{2, walop::kSparseWrite, walop::encode_sparse_write(walop::kSparseAdd, 1, SparseVector{{1}, {1.0f}}, nullptr)};
    // A record of another index type means the log is not this index's: refused anywhere,
    // even last (only a valid operation that failed can be an unfinished one).
    SparseIndex s;
    CHECK_THROWS_AS(FormatError, (void)s.replay(std::vector<WalRecord>{foreign, sparse_add}));
    SparseIndex t;
    CHECK_THROWS_AS(FormatError, (void)t.replay(std::vector<WalRecord>{sparse_add, foreign}));
    CHECK(t.size() == 1);  // what came before the refusal was applied; the caller discards the index
}

TEST(durable, du22_a_damaged_length_never_loses_later_changes) {
    auto data = random_vectors(40, 8, 2430);
    const std::string dir = durable_dir("du22");
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2);
        for (std::uint64_t i = 0; i < 40; ++i) h->add(i, data[i]);
    }
    const std::string seg = (std::filesystem::path(dir) / files_of(dir, "wal-").back()).string();
    const std::string bytes = read_file(seg);
    std::string f = bytes;
    f[wal::kHeaderSize + 2] = char(f[wal::kHeaderSize + 2] ^ 0x10);  // the first record: past the end of the file
    write_file(seg, f);
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::open_durable(dir, 8, Metric::L2));
    CHECK(read_file(seg) == f);  // refused without cutting anything off
    write_file(seg, bytes);
    CHECK(HnswIndex::open_durable(dir, 8, Metric::L2)->size() == 40);
    std::filesystem::remove_all(dir);
}

TEST(durable, du23_a_refused_creation_can_be_retried) {
    // DURABLE used to be written first: settings then refused (or a crash) left a directory
    // that looked complete but had no snapshot, and could never be opened.
    auto data = random_vectors(5, 8, 2431);
    const std::string dir = durable_dir("du23");
    HnswParams bad;
    bad.M = 1;
    CHECK_THROWS_AS(std::invalid_argument, (void)HnswIndex::open_durable(dir, 8, Metric::L2, bad));
    CHECK(files_of(dir, "DURABLE").empty());
    RecoveryStats st;
    HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), {}, &st)->add(1, data[1]);
    CHECK(st.created);
    CHECK(HnswIndex::open_durable(dir, 8, Metric::L2)->contains(1));
    // Everything written but DURABLE (a crash just before it): created again.
    std::filesystem::remove_all(dir);
    (void)HnswIndex::open_durable(dir, 8, Metric::L2);
    std::filesystem::remove(std::filesystem::path(dir) / "DURABLE");
    HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), {}, &st)->add(2, data[2]);
    CHECK(st.created && HnswIndex::open_durable(dir, 8, Metric::L2)->contains(2));
    std::filesystem::remove_all(dir);
}

TEST(durable, du24_a_checkpoint_heals_a_log_that_failed_while_empty) {
    // The snapshot for that point already exists: the checkpoint returned without healing.
    auto data = random_vectors(50, 8, 2432);
    const std::string dir = durable_dir("du24");
    DurableOptions buffered;  // no background flush to meet the simulated errors
    buffered.durability = Durability::Buffered;
    auto break_log = [&](auto& index, std::uint64_t id) {
        wal_faults::fail_write_after_bytes = 5;
        wal_faults::fail_truncate_after = 0;
        CHECK_THROWS_AS(std::runtime_error, index.add(id, data[id]));
        wal_faults::disarm();
        CHECK_THROWS_AS(std::runtime_error, index.add(id, data[id]));  // changes refused
    };
    std::string expected;
    {
        auto h = HnswIndex::open_durable(dir, 8, Metric::L2, {}, Schema::dynamic(), buffered);
        break_log(*h, 0);  // a new index
        CHECK(h->checkpoint() == 1);
        for (std::uint64_t i = 0; i < 20; ++i) h->add(i, data[i]);
        (void)h->checkpoint();
        break_log(*h, 20);  // just after a checkpoint
        wal_faults::fail_sync_after = 0;
        CHECK_THROWS_AS(std::runtime_error, (void)h->checkpoint());  // the disk still fails: said so
        wal_faults::disarm();
        (void)h->checkpoint();
        for (std::uint64_t i = 20; i < 40; ++i) h->add(i, data[i]);
        expected = save_bytes(*h);
    }
    CHECK(save_bytes(*HnswIndex::open_durable(dir, 8, Metric::L2)) == expected);
    std::filesystem::remove_all(dir);
    {
        auto f = FlatIndex::open_durable(dir, 8, Metric::L2, Schema::dynamic(), {}, {}, buffered);
        break_log(*f, 0);
        (void)f->checkpoint();
        f->add(0, data[0]);
    }
    CHECK(FlatIndex::open_durable(dir, 8, Metric::L2)->contains(0));
    std::filesystem::remove_all(dir);
}

TEST(durable, du15_every_path) {
    auto data = random_vectors(40, 4, 2420);
    const std::string dir = durable_dir("du15");
    {
        auto f = FlatIndex::open_durable(dir, 4, Metric::L2);
        CHECK_THROWS_AS(std::logic_error, f->attach_log(new_log(temp_path("du15l"))));
        CHECK_THROWS_AS(std::logic_error, (void)f->detach_log());
        for (std::uint64_t i = 0; i < 10; ++i) f->add(i, data[i]);
        // A checkpoint whose snapshot cannot be created (its temporary name is taken by a directory).
        std::filesystem::create_directories(std::filesystem::path(dir) / "snapshot-00000000000000000011.idx.tmp" / "x");
        CHECK_THROWS_AS(std::runtime_error, (void)f->checkpoint());
        std::filesystem::remove_all(std::filesystem::path(dir) / "snapshot-00000000000000000011.idx.tmp");
        f->add(10, data[10]);
    }
    FlatIndex plain(4, Metric::L2);
    CHECK_THROWS_AS(std::logic_error, (void)plain.checkpoint());
    CHECK_THROWS_AS(std::invalid_argument, (void)FlatIndex::open_durable(dir, 5, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, (void)FlatIndex::open_durable(dir, 4, Metric::Cosine));
    // Unrelated and misnamed files are ignored.
    for (const char* name : {"notes.txt", "wal-abc.log", "snapshot-0000000000000000000x.idx", "wal-000000000000000000001.log",
                             "xal-00000000000000000001.log", "wal-00000000000000000001.lgx", "wal-0000000000000000000x.log"})
        write_file((std::filesystem::path(dir) / name).string(), "x");
    CHECK(FlatIndex::open_durable(dir, 4, Metric::L2)->size() == 11);
    // A segment renamed to another LSN is refused.
    const std::string copy = crash_copy(dir, "du15c");
    const auto seg = files_of(copy, "wal-0").back();
    std::filesystem::rename(std::filesystem::path(copy) / seg, std::filesystem::path(copy) / "wal-00000000000000000002.log");
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::open_durable(copy, 4, Metric::L2));
    std::filesystem::remove_all(copy);
    // No segment at all: recovery starts one.
    const std::string bare = crash_copy(dir, "du15b");
    for (const auto& s : files_of(bare, "wal-0")) std::filesystem::remove(std::filesystem::path(bare) / s);
    {
        auto f = FlatIndex::open_durable(bare, 4, Metric::L2);
        CHECK(f->size() == 0);  // the only snapshot is the empty one: the changes were in the segments
        f->add(20, data[20]);
    }
    CHECK(FlatIndex::open_durable(bare, 4, Metric::L2)->contains(20));
    std::filesystem::remove_all(bare);
    // DURABLE cut short; a creation cut short that had left a segment too.
    const std::string shortmeta = crash_copy(dir, "du15m");
    write_file((std::filesystem::path(shortmeta) / "DURABLE").string(), "HNSWDUR1");
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::open_durable(shortmeta, 4, Metric::L2));
    write_file((std::filesystem::path(shortmeta) / "DURABLE").string(), std::string(32, 'z'));  // full length, wrong magic
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::open_durable(shortmeta, 4, Metric::L2));
    std::filesystem::remove(std::filesystem::path(shortmeta) / "DURABLE");
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::open_durable(shortmeta, 4, Metric::L2));  // an index is there: not a creation to begin again
    std::filesystem::remove_all(shortmeta);
    std::filesystem::create_directories(shortmeta);
    write_file((std::filesystem::path(shortmeta) / "snapshot-00000000000000000001.idx").string(), "cut sh");
    (void)WalWriter::create((std::filesystem::path(shortmeta) / "wal-00000000000000000001.log").string(), 7, 1);
    RecoveryStats st;
    CHECK(FlatIndex::open_durable(shortmeta, 4, Metric::L2, Schema::dynamic(), {}, {}, {}, &st)->size() == 0 && st.created && files_of(shortmeta, "wal-00000000000000000001.log").size() == 1);
    std::filesystem::remove_all(shortmeta);
    // Flat: an operation unfinished at a crash is dropped, and a checkpoint taken.
    {
        const std::string s = (std::filesystem::path(dir) / files_of(dir, "wal-0").back()).string();
        WalWriter w = WalWriter::open(s, wal::read_segment(s).identity);
        (void)w.append(walop::kAdd, walop::encode_add(3, data[3], {}));  // a duplicate
    }
    {
        auto f = FlatIndex::open_durable(dir, 4, Metric::L2, Schema::dynamic(), {}, {}, {}, &st);
        CHECK(st.dropped_unfinished && f->size() == 11);
    }
    // Grouped mode with a failing background flush: changes are refused until a checkpoint.
    DurableOptions g;
    g.group_interval = std::chrono::milliseconds(1);
    {
        auto h = HnswIndex::open_durable(durable_dir("du15g"), 4, Metric::L2, {}, Schema::dynamic(), g);
        wal_faults::fail_sync_after = 0;  // armed first: the next background flush has something new
        h->add(1, data[1]);
        for (int i = 0; i < 200 && wal_faults::fail_sync_after.load() == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        wal_faults::disarm();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));  // the broken writer is skipped from now on
        CHECK_THROWS_AS(std::runtime_error, h->add(2, data[2]));
        (void)h->checkpoint();
        h->add(2, data[2]);
    }
    {  // one durable index at a time: another index's flusher could take the one-shot fault
        auto f = FlatIndex::open_durable(durable_dir("du15f"), 4, Metric::L2, Schema::dynamic(), {}, {}, g);
        wal_faults::fail_sync_after = 0;
        f->add(1, data[1]);
        for (int i = 0; i < 200 && wal_faults::fail_sync_after.load() == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        wal_faults::disarm();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK_THROWS_AS(std::runtime_error, f->add(2, data[2]));
    }
    std::filesystem::remove_all(durable_dir("du15g"));
    std::filesystem::remove_all(durable_dir("du15f"));
    std::filesystem::remove_all(dir);
    std::filesystem::remove(temp_path("du15l"));
}
