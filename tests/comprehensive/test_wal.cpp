/**
 * @file test_wal.cpp
 * @brief Tests of the group "wal" (run: test_comprehensive --group wal).
 */
#include "helpers.h"

// ===========================================================================
// Durability D1: the write-ahead log (WL1-WL9)
// ===========================================================================

namespace {

std::vector<unsigned char> wal_payload(std::size_t n, unsigned seed) {
    std::vector<unsigned char> p(n);
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<unsigned char>((i * 131 + seed * 7) & 0xFF);
    return p;
}

/// A fresh segment path (removed first).
std::string wal_path(const std::string& name) {
    const std::string p = temp_path(name);
    std::filesystem::remove(p);
    return p;
}

}  // namespace

TEST(wal, wl01_round_trip) {
    const std::string path = wal_path("wl01");
    const std::vector<std::size_t> sizes = {0, 1, 7, 100, 4096, 70000, 3};
    {
        WalWriter w = WalWriter::create(path, 0xABCDEF, 1000);
        for (std::size_t i = 0; i < sizes.size(); ++i) CHECK(w.append(std::uint8_t(1 + i % 5), wal_payload(sizes[i], unsigned(i))) == 1000 + i);
        w.sync();
    }
    {
        WalWriter w = WalWriter::open(path, 0xABCDEF);  // reopen and continue
        CHECK(w.next_lsn() == 1007 && w.append(9, wal_payload(5, 99)) == 1007);
    }
    const WalScan s = wal::read_segment(path);
    bool same = s.identity == 0xABCDEF && s.first_lsn == 1000 && s.records.size() == 8 && !s.torn_tail();
    for (std::size_t i = 0; i < sizes.size() && same; ++i)
        same = s.records[i].lsn == 1000 + i && s.records[i].type == 1 + i % 5 && s.records[i].payload == wal_payload(sizes[i], unsigned(i));
    CHECK(same && s.records[7].payload == wal_payload(5, 99) && s.valid_end == s.file_size);
    std::filesystem::remove(path);
}

TEST(wal, wl02_a_torn_write_at_every_byte) {
    // A crash can cut the last writes anywhere: reading must return exactly the
    // complete records before the cut, and reopening must let appends follow.
    const std::string full = wal_path("wl02_full"), path = wal_path("wl02");
    {
        WalWriter w = WalWriter::create(full, 7, 1);
        for (unsigned i = 0; i < 5; ++i) w.append(2, wal_payload(20 + i * 13, i));
    }
    const std::string bytes = read_file(full);
    std::vector<std::uint64_t> ends;  // where each record ends
    for (std::uint64_t pos = wal::kHeaderSize; pos < bytes.size();) {
        pos += wal::kRecordHeaderSize + persist::from_little_endian<std::uint32_t>(reinterpret_cast<const unsigned char*>(bytes.data() + pos));
        ends.push_back(pos);
    }
    bool ok = ends.size() == 5 && ends.back() == bytes.size();
    for (std::size_t cut = wal::kHeaderSize; cut <= bytes.size(); ++cut) {
        write_file(path, bytes.substr(0, cut));
        const WalScan s = wal::read_segment(path);
        const std::size_t complete = std::size_t(std::count_if(ends.begin(), ends.end(), [&](std::uint64_t e) { return e <= cut; }));
        ok = ok && s.records.size() == complete && s.valid_end == (complete ? ends[complete - 1] : wal::kHeaderSize);
        {
            WalWriter w = WalWriter::open(path, 7);  // cuts the torn tail off
            ok = ok && w.append(3, wal_payload(4, 77)) == 1 + complete;
        }
        const WalScan t = wal::read_segment(path);
        ok = ok && t.records.size() == complete + 1 && !t.torn_tail() && t.records.back().payload == wal_payload(4, 77);
    }
    CHECK(ok);
    std::filesystem::remove(full);
    std::filesystem::remove(path);
}

TEST(wal, wl03_torn_last_record_versus_corruption) {
    const std::string path = wal_path("wl03");
    {
        WalWriter w = WalWriter::create(path, 7, 1);
        for (unsigned i = 0; i < 4; ++i) w.append(2, wal_payload(30, i));
    }
    const std::string bytes = read_file(path);
    const std::size_t rec = wal::kRecordHeaderSize + 30, last = bytes.size() - rec;
    // Garbage inside the last record (ending at the end of the file): a torn write.
    std::string f = bytes;
    f[last + 20] = char(f[last + 20] ^ 0x5A);
    write_file(path, f);
    const WalScan s = wal::read_segment(path);
    CHECK(s.records.size() == 3 && s.torn_tail() && s.valid_end == last);
    // Garbage in a middle record: corruption, never skipped silently.
    for (std::size_t at : {std::size_t(4), std::size_t(10), std::size_t(16), std::size_t(25)}) {  // checksum, LSN, type, payload
        f = bytes;
        f[wal::kHeaderSize + rec + at] = char(f[wal::kHeaderSize + rec + at] ^ 0x01);
        write_file(path, f);
        CHECK_THROWS_AS(FormatError, (void)wal::read_segment(path));
        CHECK_THROWS_AS(FormatError, (void)WalWriter::open(path, 7));
    }
    // A garbage length in a middle record: corruption too.
    f = bytes;
    f[wal::kHeaderSize + rec + 3] = char(0x7F);
    write_file(path, f);
    CHECK_THROWS_AS(FormatError, (void)wal::read_segment(path));
    // Zero-filled space after the last record (left by some file systems): a torn tail.
    write_file(path, bytes + std::string(5000, '\0'));
    const WalScan z = wal::read_segment(path);
    CHECK(z.records.size() == 4 && z.torn_tail() && z.valid_end == bytes.size());
    std::filesystem::remove(path);
}

TEST(wal, wl04_a_failing_disk_at_every_byte_of_an_append) {
    const std::string path = wal_path("wl04");
    const auto big = wal_payload(200, 5);
    bool ok = true;
    for (long long budget = 0; budget < static_cast<long long>(wal::kRecordHeaderSize + big.size()); ++budget) {
        std::filesystem::remove(path);
        WalWriter w = WalWriter::create(path, 7, 1);
        w.append(1, wal_payload(10, 1));
        wal_faults::fail_write_after_bytes = budget;
        bool threw = false;
        try {
            w.append(1, big);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        wal_faults::disarm();
        const WalScan s = wal::read_segment(path);  // cut back: no torn tail at all
        ok = ok && threw && !w.broken() && s.records.size() == 1 && !s.torn_tail() && w.append(2, wal_payload(3, 2)) == 2;
        ok = ok && wal::read_segment(path).records.size() == 2;
    }
    CHECK(ok);
    std::filesystem::remove(path);
}

TEST(wal, wl05_a_writer_that_cannot_recover_refuses_further_work) {
    const std::string path = wal_path("wl05");
    {
        WalWriter w = WalWriter::create(path, 7, 1);
        w.append(1, wal_payload(10, 1));
        wal_faults::fail_write_after_bytes = 5;
        wal_faults::fail_truncate_after = 0;  // and the cut-back fails too
        CHECK_THROWS_AS(std::runtime_error, w.append(1, wal_payload(50, 2)));
        wal_faults::disarm();
        CHECK(w.broken());
        CHECK_THROWS_AS(std::runtime_error, w.append(1, wal_payload(1, 3)));
        CHECK_THROWS_AS(std::runtime_error, w.sync());
    }
    {
        WalWriter w = WalWriter::open(path, 7);  // reopening discards the torn tail
        CHECK(!w.broken() && w.next_lsn() == 2 && wal::read_segment(path).records.size() == 1);
        wal_faults::fail_sync_after = 0;  // a failed sync breaks it as well
        CHECK_THROWS_AS(std::runtime_error, w.sync());
        wal_faults::disarm();
        CHECK(w.broken());
    }
    {
        WalWriter w = WalWriter::open(path, 7);
        w.append(1, wal_payload(1, 4));
        w.sync();
        CHECK(!w.broken() && wal::read_segment(path).records.size() == 2);
    }
    std::filesystem::remove(path);
}

TEST(wal, wl06_damaged_or_foreign_headers) {
    const std::string path = wal_path("wl06");
    { (void)WalWriter::create(path, 7, 1); }
    const std::string bytes = read_file(path);
    CHECK(wal::read_segment(path).records.empty() && !wal::read_segment(path).torn_tail());
    CHECK_THROWS_AS(FormatError, (void)WalWriter::open(path, 8));  // another index's log
    write_file(path, bytes.substr(0, 39));
    CHECK_THROWS_AS(FormatError, (void)wal::read_segment(path));
    for (std::size_t at : {std::size_t(0), std::size_t(8), std::size_t(20), std::size_t(37)}) {  // magic, version, identity, checksum
        std::string f = bytes;
        f[at] = char(f[at] ^ 0x10);
        write_file(path, f);
        CHECK_THROWS_AS(FormatError, (void)wal::read_segment(path));
    }
    std::string v2 = bytes;  // a valid checksum over a version this code does not know
    v2[8] = 2;
    const std::uint32_t crc = persist::crc32(0, v2.data(), 36);
    unsigned char b[4];
    persist::to_little_endian(crc, b);
    v2.replace(36, 4, reinterpret_cast<const char*>(b), 4);
    write_file(path, v2);
    CHECK_THROWS_AS(FormatError, (void)wal::read_segment(path));
    std::filesystem::remove(path);
    CHECK_THROWS_AS(std::runtime_error, (void)wal::read_segment(path));  // missing
    CHECK_THROWS_AS(std::runtime_error, (void)WalWriter::open(path, 7));
}

TEST(wal, wl07_invalid_input) {
    const std::string path = wal_path("wl07");
    WalWriter w = WalWriter::create(path, 7, 1);
    CHECK_THROWS_AS(std::invalid_argument, w.append(0, wal_payload(1, 1)));  // type 0 is reserved
    CHECK(w.next_lsn() == 1 && wal::read_segment(path).records.empty());
    CHECK_THROWS_AS(std::runtime_error, (void)WalWriter::create(path, 7, 1));  // exists already
    WalWriter moved = std::move(w);
    CHECK(moved.append(1, {}) == 1 && moved.path() == path && moved.size() == wal::kHeaderSize + wal::kRecordHeaderSize);
    WalWriter other = WalWriter::create(wal_path("wl07b"), 7, 1);
    other = std::move(moved);
    CHECK(other.append(1, {}) == 2 && wal::read_segment(path).records.size() == 2);
    std::filesystem::remove(path);
    std::filesystem::remove(temp_path("wl07b"));
}

TEST(wal, wl08_sequence_gaps_are_corruption) {
    // A record with a valid checksum but the wrong LSN (say, spliced from another
    // segment) followed by more data is corruption; at the very end, a torn tail.
    const std::string a = wal_path("wl08a"), b = wal_path("wl08b");
    {
        WalWriter w = WalWriter::create(a, 7, 1);
        for (unsigned i = 0; i < 3; ++i) w.append(1, wal_payload(8, i));
        WalWriter x = WalWriter::create(b, 7, 50);
        x.append(1, wal_payload(8, 9));
    }
    const std::string sa = read_file(a), sb = read_file(b);
    const std::string foreign = sb.substr(wal::kHeaderSize);  // a valid record with LSN 50
    const std::size_t rec = wal::kRecordHeaderSize + 8;
    write_file(a, sa.substr(0, wal::kHeaderSize + rec) + foreign + sa.substr(wal::kHeaderSize + rec));
    CHECK_THROWS_AS(FormatError, (void)wal::read_segment(a));
    write_file(a, sa + foreign);
    const WalScan s = wal::read_segment(a);
    CHECK(s.records.size() == 3 && s.torn_tail());
    std::filesystem::remove(a);
    std::filesystem::remove(b);
}

TEST(wal, wl09_many_records) {
    const std::string path = wal_path("wl09");
    {
        WalWriter w = WalWriter::create(path, 3, 1);
        for (unsigned i = 0; i < 20000; ++i) w.append(std::uint8_t(1 + i % 200), wal_payload(i % 300, i));
        w.sync();
    }
    const WalScan s = wal::read_segment(path);
    bool ok = s.records.size() == 20000;
    for (unsigned i = 0; i < 20000 && ok; i += 997) ok = s.records[i].lsn == 1 + i && s.records[i].payload == wal_payload(i % 300, i);
    CHECK(ok && !s.torn_tail());
    std::filesystem::remove(path);
}

// ===========================================================================
// Durability D2: logging every change, and replay (WL10-WL17)
// ===========================================================================

namespace {

std::size_t aborts_in(const std::string& path) {
    std::size_t n = 0;
    for (const WalRecord& r : wal::read_segment(path).records) n += r.type == walop::kAbort;
    return n;
}

}  // namespace

TEST(wal, wl10_every_operation_encodes_exactly) {
    Metadata m;
    m.set("i", std::int64_t(-5)).set("f", 2.5).set("b", true).set("k", "word").set_tags("t", {"a", "bc", ""}).unset("gone");
    const std::vector<float> v = {1.5f, -2.0f, 0.0f};
    const std::vector<std::uint64_t> ids = {1, 0xFFFFFFFFFFFFFFFFull, 7};
    UpkeepOptions u;
    u.consolidate = false;
    u.max_nodes = 77;
    PlannerParams pp;
    pp.max_exact_matches = 5;
    pp.max_exact_fraction = 0.25;
    pp.sample_size = 9;
    pp.max_ef_multiplier = 3.5;
    struct Case {
        walop::Type type;
        std::vector<unsigned char> bytes;
    };
    const std::vector<Case> cases = {
        {walop::kAdd, walop::encode_add(9, v, m)},
        {walop::kAddBatch, walop::encode_add_batch(std::span<const std::uint64_t>(ids.data(), 1), v, std::vector<Metadata>{m})},
        {walop::kRemoveBatch, walop::encode_ids(ids)},
        {walop::kUpdate, walop::encode_update(3, v, &m)},
        {walop::kUpdate, walop::encode_update(3, v, nullptr)},
        {walop::kSetMetadataIds, walop::encode_set_metadata(ids, m)},
        {walop::kAbort, walop::encode_abort(123)},
        {walop::kUpkeep, walop::encode_upkeep(u)},
        {walop::kCreatePayloadIndex, walop::encode_field("tags")},
        {walop::kSetPlanner, walop::encode_planner(pp)},
        {walop::kSetAutoCompact, walop::encode_fraction(0.3)},
    };
    const walop::Op add = walop::decode(walop::kAdd, cases[0].bytes);
    CHECK(add.ids == std::vector<std::uint64_t>{9} && add.vectors == v && add.metadata[0] == m);
    const walop::Op batch = walop::decode(walop::kAddBatch, cases[1].bytes);
    CHECK(batch.ids.size() == 1 && batch.metadata.size() == 1 && batch.metadata[0] == m);
    CHECK(walop::decode(walop::kRemoveBatch, cases[2].bytes).ids == ids && walop::decode(walop::kUpdate, cases[4].bytes).metadata.empty());
    CHECK(walop::decode(walop::kSetMetadataIds, cases[5].bytes).metadata[0] == m && walop::decode(walop::kAbort, cases[6].bytes).lsn == 123);
    const walop::Op up = walop::decode(walop::kUpkeep, cases[7].bytes);
    const walop::Op pl = walop::decode(walop::kSetPlanner, cases[9].bytes);
    CHECK(!up.upkeep.consolidate && up.upkeep.reconnect && up.upkeep.max_nodes == 77 && pl.planner.max_exact_matches == 5 &&
          pl.planner.max_ef_multiplier == 3.5 && walop::decode(walop::kCreatePayloadIndex, cases[8].bytes).field == "tags" &&
          walop::decode(walop::kSetAutoCompact, cases[10].bytes).fraction == 0.3);
    // Every truncation, and one byte too many, is rejected (the checksum guards bytes, this guards meaning).
    bool rejected = true;
    for (const Case& c : cases) {
        for (std::size_t n = 0; n < c.bytes.size(); ++n) {
            try {
                (void)walop::decode(c.type, std::span<const unsigned char>(c.bytes.data(), n));
                rejected = false;
            } catch (const FormatError&) {
            }
        }
        std::vector<unsigned char> longer = c.bytes;
        longer.push_back(0);
        try {
            (void)walop::decode(c.type, longer);
            rejected = false;
        } catch (const FormatError&) {
        }
    }
    CHECK(rejected);
    CHECK_THROWS_AS(FormatError, (void)walop::decode(99, std::vector<unsigned char>{}));
}

TEST(wal, wl11_every_write_path_replays_to_identical_bytes) {
    auto data = clustered(600, 8, 6, 2300);
    const std::string path = temp_path("wl11");
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 1000000;  // trained explicitly below
    HnswIndex h(8, Metric::L2, p);
    h.attach_log(new_log(path));
    for (std::uint64_t i = 0; i < 300; ++i) h.add(i, data[i], meta_for(i));
    h.add_batch(id_range(300, 50), flatten(Vectors(data.begin() + 300, data.begin() + 350)), 1);
    std::vector<Metadata> meta;
    for (std::uint64_t i = 350; i < 400; ++i) meta.push_back(meta_for(i));
    h.add_batch(id_range(350, 50), flatten(Vectors(data.begin() + 350, data.begin() + 400)), meta, 1);
    h.remove(5);
    h.remove_batch(std::vector<std::uint64_t>{6, 7, 9999});
    h.remove_where(Filter::eq("category", "music"));
    h.update(10, data[410]);
    h.update(11, data[411], Metadata().set("category", "x"));
    h.upsert(12, data[412]);                                  // exists: an update
    h.upsert(5000, data[413], Metadata().set("k", "new"));    // new: an add
    h.set_metadata(13, Metadata().set("year", std::int64_t(1999)));
    h.set_metadata_where(Filter::eq("category", "tech"), Metadata().set("flag", true));
    h.create_payload_index("category");
    PlannerParams pp;
    pp.max_exact_matches = 50;
    h.set_planner_params(pp);
    h.train_codec();
    h.set_auto_compact(0.5);
    for (std::uint64_t i = 100; i < 150; ++i) h.remove(i);
    (void)h.upkeep();
    (void)h.compact();
    (void)h.rebuild();
    h.add(6000, data[500]);
    auto log = h.detach_log();
    HnswIndex replayed(8, Metric::L2, p);
    replayed.replay(wal::read_segment(path).records);
    CHECK(save_bytes(replayed) == save_bytes(h) && replayed.auto_compact() == 0.5 && replayed.planner_params().max_exact_matches == 50);
    CHECK(aborts_in(path) == 0 && wal::read_segment(path).records.size() >= 300 + 22);
    std::filesystem::remove(path);
}

TEST(wal, wl12_random_operations_replay_to_identical_bytes) {
    auto data = clustered(2000, 8, 8, 2301);
    for (Metric m : {Metric::L2, Metric::Cosine}) {
        const std::string path = temp_path("wl12");
        HnswIndex h(8, m);
        h.attach_log(new_log(path));
        std::mt19937 rng(77);
        for (int step = 0; step < 1500; ++step) {
            const std::uint64_t id = rng() % 400;
            const std::size_t row = rng() % 2000;
            switch (rng() % 6) {
                case 0: case 1: (void)h.upsert(id, data[row], meta_for(id)); break;
                case 2: (void)h.remove(id); break;
                case 3: (void)h.update(id, data[row]); break;
                case 4: (void)h.set_metadata(id, Metadata().set("n", std::int64_t(step))); break;
                default: (void)h.remove_where(Filter::eq("n", std::int64_t(step - 50))); break;
            }
        }
        h.detach_log();
        HnswIndex replayed(8, m);
        replayed.replay(wal::read_segment(path).records);
        CHECK(save_bytes(replayed) == save_bytes(h));
        std::filesystem::remove(path);
    }
}

TEST(wal, wl13_failed_operations_are_aborted) {
    auto data = random_vectors(100, 4, 2302);
    const std::string path = temp_path("wl13");
    HnswIndex h(4, Metric::L2, {}, Schema::strict({{"c", FieldType::Keyword}}));
    h.attach_log(new_log(path));
    for (std::uint64_t i = 0; i < 50; ++i) h.add(i, data[i], Metadata().set("c", "a"));
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, data[1]));                                   // a duplicate ID
    CHECK_THROWS_AS(std::invalid_argument, h.add(70, std::vector<float>{1, 2}));                 // wrong dimension
    CHECK_THROWS_AS(std::invalid_argument, h.add(71, data[71], Metadata().set("zz", 1)));        // not in the schema
    CHECK_THROWS_AS(std::invalid_argument, h.update(2, std::vector<float>{1, kNaN, 3, 4}));      // not finite
    CHECK_THROWS_AS(std::invalid_argument, h.set_auto_compact(2.0));                             // rejected before logging
    if constexpr (HNSW_ALLOC_HOOK) {  // out of memory at every point of an add and of an update
        long failed = 0;
        for (long n = 0; n < 400; ++n) {
            alloc_hook::fail_after(n);
            try {
                h.add(80, data[80]);
                alloc_hook::disarm();
                break;
            } catch (const std::bad_alloc&) {
                alloc_hook::disarm();
                ++failed;
            }
        }
        CHECK(failed > 0 && h.contains(80));
    }
    h.add(90, data[90], Metadata().set("c", "b"));
    h.detach_log();
    HnswIndex replayed(4, Metric::L2, {}, Schema::strict({{"c", FieldType::Keyword}}));
    replayed.replay(wal::read_segment(path).records);
    std::printf("    %zu operations logged, then aborted\n", aborts_in(path));
    CHECK(save_bytes(replayed) == save_bytes(h) && aborts_in(path) >= 4);
    std::filesystem::remove(path);
}

TEST(wal, wl14_a_failing_log_refuses_the_change) {
    auto data = random_vectors(60, 4, 2303);
    const std::string path = temp_path("wl14");
    HnswIndex h(4, Metric::L2);
    h.attach_log(new_log(path));
    for (std::uint64_t i = 0; i < 40; ++i) h.add(i, data[i]);
    const std::string before = save_bytes(h);
    wal_faults::fail_write_after_bytes = 3;  // the log cannot take the record: the change is not made
    CHECK_THROWS_AS(std::runtime_error, h.add(50, data[50]));
    wal_faults::disarm();
    CHECK(save_bytes(h) == before && !h.contains(50));
    h.add(51, data[51]);  // the log was cut back: logging continues
    // The operation is logged, then fails, and the abort record cannot be written:
    // the index refuses further changes (its log would replay a change never made).
    wal_faults::fail_write_after_bytes = static_cast<long long>(wal::kRecordHeaderSize + 8 + 8 + 4 * 4 + 4) + 4;
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, data[1]));  // a duplicate: logged, then the abort fails
    wal_faults::disarm();
    CHECK_THROWS_AS(std::runtime_error, h.add(52, data[52]));
    CHECK_THROWS_AS(std::runtime_error, (void)h.remove(3));
    CHECK(h.search(data[3], 1)[0].id == 3);  // searches still work
    h.detach_log();
    h.attach_log(new_log(temp_path("wl14b")));  // a new log (after a snapshot, in D3)
    h.add(52, data[52]);
    CHECK(h.contains(52));
    h.detach_log();
    std::filesystem::remove(path);
    std::filesystem::remove(temp_path("wl14b"));
}

TEST(wal, wl15_concurrent_writers_replay_identically) {
    // The write lock orders the changes, and the log records them in that order:
    // even a history written by several threads replays to the same bytes.
    auto data = clustered(3000, 8, 8, 2304);
    const std::string path = temp_path("wl15");
    HnswIndex h(8, Metric::L2);
    h.attach_log(new_log(path));
    with_watchdog(60, "wl15", [&] {
        run_threads(4, [&](std::size_t t) {
            for (std::uint64_t i = t; i < 2000; i += 4) {
                h.add(i, data[i], meta_for(i));
                if (i % 7 == 0) (void)h.remove(i / 2);
                if (i % 11 == 0) (void)h.update(i / 3, data[2000 + i % 1000]);
            }
        });
    });
    h.detach_log();
    HnswIndex replayed(8, Metric::L2);
    replayed.replay(wal::read_segment(path).records);
    CHECK(save_bytes(replayed) == save_bytes(h));
    std::filesystem::remove(path);
}

TEST(wal, wl16_replay_preconditions_and_mismatches) {
    auto data = random_vectors(20, 4, 2305);
    const std::string path = temp_path("wl16");
    HnswIndex h(4, Metric::L2);
    h.attach_log(new_log(path));
    for (std::uint64_t i = 0; i < 10; ++i) h.add(i, data[i]);
    CHECK_THROWS_AS(std::logic_error, h.replay({}));  // a log is attached
    h.detach_log();
    const auto records = wal::read_segment(path).records;
    HnswIndex twice(4, Metric::L2);
    twice.replay(records);
    try {  // replayed onto an index that already has them: the log does not match
        twice.replay(records);
        CHECK(false);
    } catch (const FormatError& e) {
        CHECK(std::string(e.what()).find("replaying log record 1 failed") != std::string::npos);
    }
    std::vector<WalRecord> odd = {{1, 99, {}}};
    CHECK_THROWS_AS(FormatError, HnswIndex(4, Metric::L2).replay(odd));
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(4, Metric::L2).attach_log(new_log(temp_path("wl16b"), 0)));  // LSN 0 is reserved
    std::filesystem::remove(path);
    std::filesystem::remove(temp_path("wl16b"));
}

TEST(wal, wl17_flat_index_replays_to_identical_bytes) {
    auto data = clustered(1500, 8, 8, 2310);
    const std::string path = temp_path("wl17");
    IvfParams ivf;
    ivf.lists = 6;
    ivf.train_after = 0;
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = 1000000;
    FlatIndex f(8, Metric::L2, Schema::dynamic(), q, ivf);
    f.attach_log(new_log(path));
    for (std::uint64_t i = 0; i < 400; ++i) f.add(i, data[i], meta_for(i));
    f.train_lists();
    f.train_codec();
    f.add_batch(id_range(400, 50), flatten(Vectors(data.begin() + 400, data.begin() + 450)), 1);
    f.remove(3);
    f.remove_batch(std::vector<std::uint64_t>{4, 5, 99999});
    f.remove_where(Filter::eq("category", "music"));
    f.update(10, data[1010]);
    (void)f.upsert(11, data[1011], Metadata().set("k", "v"));
    (void)f.upsert(7000, data[1012]);
    f.set_metadata(12, Metadata().set("year", std::int64_t(1)));
    f.set_metadata_where(Filter::eq("category", "tech"), Metadata().set("flag", true));
    f.create_payload_index("category");
    (void)f.rebuild();
    std::mt19937 rng(5);
    for (int step = 0; step < 1000; ++step) {
        const std::uint64_t id = rng() % 600;
        const std::size_t row = rng() % 1500;
        if (rng() % 3 == 0) (void)f.remove(id);
        else (void)f.upsert(id, data[row], meta_for(id));
    }
    CHECK_THROWS_AS(std::invalid_argument, f.add(20, std::vector<float>{1, 2}));  // logged, then aborted
    if constexpr (HNSW_ALLOC_HOOK) {
        for (long n = 0; n < 300; ++n) {
            alloc_hook::fail_after(n);
            try {
                (void)f.upsert(8000, data[1100]);
                alloc_hook::disarm();
                break;
            } catch (const std::bad_alloc&) {
                alloc_hook::disarm();
            }
        }
    }
    f.detach_log();
    FlatIndex replayed(8, Metric::L2, Schema::dynamic(), q, ivf);
    replayed.replay(wal::read_segment(path).records);
    CHECK(save_bytes(replayed) == save_bytes(f) && aborts_in(path) >= 1 && lists_consistent(replayed));
    std::filesystem::remove(path);
}

TEST(wal, wl18_concurrent_writers_and_rebuilds) {
    // set_metadata recorded its change for a running rebuild before taking the
    // lock (a data race); writers, metadata changes and rebuilds run together here.
    auto data = clustered(2000, 8, 8, 2311);
    const std::string path = temp_path("wl18");
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = 200;
    FlatIndex f(8, Metric::L2, Schema::dynamic(), q);
    for (std::uint64_t i = 0; i < 500; ++i) f.add(i, data[i], meta_for(i));
    f.attach_log(new_log(path));
    std::atomic<bool> done{false};
    with_watchdog(60, "wl18", [&] {
        std::thread rebuilder([&] {
            for (int r = 0; r < 4; ++r) (void)f.rebuild();
            done = true;
        });
        run_threads(3, [&](std::size_t t) {
            for (std::uint64_t i = 500 + t; !done || i < 900; i += 3) {
                if (i < 1500) f.add(i, data[i], meta_for(i));
                (void)f.set_metadata(i % 500, Metadata().set("n", std::int64_t(i)));
                if (i >= 1500) break;
            }
        });
        rebuilder.join();
    });
    f.detach_log();
    FlatIndex from_log(8, Metric::L2, Schema::dynamic(), q);
    for (std::uint64_t i = 0; i < 500; ++i) from_log.add(i, data[i], meta_for(i));  // the state the log started from
    from_log.replay(wal::read_segment(path).records);
    // Records, not bytes: a rebuild running alongside writers samples its training
    // data when it starts, its replay when it was logged (the documented limit).
    CHECK(f.size() == from_log.size() && records_of(f) == records_of(from_log));
    std::filesystem::remove(path);
}

TEST(wal, wl19_every_path) {
    const std::string path = wal_path("wl19");
    // A failing header write removes the half-created segment.
    wal_faults::fail_write_after_bytes = 10;
    CHECK_THROWS_AS(std::runtime_error, (void)WalWriter::create(path, 7, 1));
    wal_faults::disarm();
    CHECK(!std::filesystem::exists(path));
    {
        WalWriter w = WalWriter::create(path, 7, 1);
        w.append(1, wal_payload(5, 1));
        WalWriter& same = w;
        w = std::move(same);  // self-assignment keeps the writer
        CHECK(w.append(1, {}) == 2);
    }
    // A record with a valid checksum but type 0 (reserved), at the end: a torn tail.
    std::string bytes = read_file(path);
    std::string rec(wal::kRecordHeaderSize, '\0');
    unsigned char lsn[8];
    persist::to_little_endian(std::uint64_t(3), lsn);
    rec.replace(8, 8, reinterpret_cast<const char*>(lsn), 8);
    unsigned char crc[4];
    persist::to_little_endian(persist::crc32(0, rec.data() + 8, 9), crc);
    rec.replace(4, 4, reinterpret_cast<const char*>(crc), 4);
    write_file(path, bytes + rec);
    CHECK(wal::read_segment(path).records.size() == 2 && wal::read_segment(path).torn_tail());
    // Reopening cannot cut that tail off: an error, and nothing appended.
    wal_faults::fail_truncate_after = 0;
    CHECK_THROWS_AS(std::runtime_error, (void)WalWriter::open(path, 7));
    wal_faults::disarm();
    // Syncing a file, a directory, and locking, where they cannot be opened.
    wal_faults::fail_sync_after = 0;
    CHECK_THROWS_AS(std::runtime_error, wal::sync_path(path));
    wal_faults::disarm();
#ifndef _WIN32  // on Windows syncing a directory does nothing (NTFS journals its entries)
    CHECK_THROWS_AS(std::runtime_error, wal::sync_directory(temp_path("wl19_no_such_dir") + "/x"));
#endif
    CHECK_THROWS_AS(std::runtime_error, FileLock(temp_path("wl19_no_such_dir") + "/x/LOCK"));
    // Encodings of the remaining settings; metadata of an unknown type.
    UpkeepOptions u;
    u.reconnect = false;
    RebuildOptions r;
    r.retrain = false;
    CHECK(!walop::decode(walop::kUpkeep, walop::encode_upkeep(u)).upkeep.reconnect && !walop::decode(walop::kRebuild, walop::encode_rebuild(r)).rebuild.retrain);
    std::vector<unsigned char> add = walop::encode_add(1, std::vector<float>{1}, Metadata().set("k", std::int64_t(1)));
    add[8 + 8 + 4 + 4 + 4 + 1 + 1 - 1 + 1] = 9;  // the value's type byte (after id, vector, count, name, present)
    CHECK_THROWS_AS(FormatError, (void)walop::decode(walop::kAdd, add));
    // Records a given index type cannot replay.
    const std::vector<WalRecord> lists = {{1, walop::kTrainLists, {}}}, upkeep = {{1, walop::kUpkeep, walop::encode_upkeep({})}};
    CHECK_THROWS_AS(FormatError, HnswIndex(4, Metric::L2).replay(lists));
    CHECK_THROWS_AS(FormatError, FlatIndex(4, Metric::L2).replay(upkeep));
    // Flat: attaching and detaching rules, replay with a log attached, a failed abort.
    FlatIndex f(4, Metric::L2);
    CHECK_THROWS_AS(std::invalid_argument, f.attach_log(new_log(temp_path("wl19b"), 0)));
    f.attach_log(new_log(temp_path("wl19b")));
    CHECK_THROWS_AS(std::logic_error, f.replay({}));
    f.add(1, std::vector<float>{1, 2, 3, 4});
    wal_faults::fail_write_after_bytes = static_cast<long long>(wal::kRecordHeaderSize + walop::encode_add(1, std::vector<float>{1, 2, 3, 4}, {}).size()) + 3;
    CHECK_THROWS_AS(std::invalid_argument, f.add(1, std::vector<float>{1, 2, 3, 4}));  // logged, fails, its abort cannot be written
    wal_faults::disarm();
    CHECK_THROWS_AS(std::runtime_error, f.add(2, std::vector<float>{1, 2, 3, 4}));
    (void)f.detach_log();
    std::filesystem::remove(path);
    std::filesystem::remove(temp_path("wl19b"));
}

TEST(wal, wl20_a_damaged_length_is_corruption) {
    // A record's length is not covered by its checksum. Damaged to point past the end of
    // the file, it looked like a torn write, and every record after it was cut off.
    const std::string path = wal_path("wl20");
    {
        WalWriter w = WalWriter::create(path, 7, 1);
        for (unsigned i = 0; i < 6; ++i) w.append(2, wal_payload(30, i));
    }
    const std::string bytes = read_file(path);
    const std::size_t rec = wal::kRecordHeaderSize + 30;
    auto flipped = [&](std::size_t record, int bit) {
        std::string f = bytes;
        char& c = f[wal::kHeaderSize + record * rec + std::size_t(bit / 8)];
        c = char(c ^ (1 << (bit % 8)));
        return f;
    };
    bool refused = true;
    for (std::size_t record = 0; record < 5; ++record)
        for (int bit = 0; bit < 32; ++bit) {
            write_file(path, flipped(record, bit));
            bool threw = false;
            try {
                (void)WalWriter::open(path, 7);
            } catch (const FormatError&) {
                threw = true;
            }
            refused = refused && threw && read_file(path).size() == bytes.size();  // and nothing cut off
        }
    CHECK(refused);
    // Damaged so that the record seems to end exactly at the end of the file.
    std::string f = bytes;
    f[wal::kHeaderSize + rec] = char(5 * rec - wal::kRecordHeaderSize);
    write_file(path, f);
    CHECK_THROWS_AS(FormatError, (void)wal::read_segment(path));
    // Several records damaged, and the last one torn as well: what is left still proves it.
    f = flipped(1, 20);
    for (std::size_t i = 0; i < rec; ++i) f[wal::kHeaderSize + 2 * rec + i] = char(0xAB);
    write_file(path, f.substr(0, f.size() - 3));
    CHECK_THROWS_AS(FormatError, (void)wal::read_segment(path));
    std::filesystem::remove(path);
}

TEST(wal, wl21_a_torn_record_of_many_ids_is_still_a_torn_tail) {
    // A payload of consecutive integers is full of plausible sequence numbers and lengths:
    // the search for a later record must neither take them for one nor slow down.
    const std::string path = wal_path("wl21");
    std::vector<unsigned char> ids(std::size_t(8) << 20);
    for (std::size_t i = 0; i < ids.size() / 8; ++i) persist::to_little_endian(std::uint64_t(i), ids.data() + 8 * i);
    {
        WalWriter w = WalWriter::create(path, 7, 1);
        w.append(2, wal_payload(30, 1));
        w.append(2, ids);
    }
    const std::string bytes = read_file(path);
    write_file(path, bytes.substr(0, bytes.size() - 5));
    with_watchdog(60, "wl21", [&] {
        const WalScan s = wal::read_segment(path);
        CHECK(s.records.size() == 1 && s.torn_tail());
    });
    std::filesystem::remove(path);
}

TEST(wal, wl22_restarting_an_empty_segment) {
    const std::string path = wal_path("wl22");
    {
        WalWriter w = WalWriter::create(path, 7, 5);
        wal_faults::fail_sync_after = 0;
        CHECK_THROWS_AS(std::runtime_error, w.sync());
        // The disk still fails, at each step: the writer stays broken.
        wal_faults::fail_truncate_after = 0;
        CHECK_THROWS_AS(std::runtime_error, w.restart(7));
        wal_faults::fail_write_after_bytes = 3;
        CHECK_THROWS_AS(std::runtime_error, w.restart(7));
        wal_faults::fail_sync_after = 0;
        CHECK_THROWS_AS(std::runtime_error, w.restart(7));
        wal_faults::disarm();
        CHECK(w.broken());
        w.restart(7);
        CHECK(!w.broken() && w.append(2, wal_payload(30, 1)) == 5);
        CHECK_THROWS_AS(std::logic_error, w.restart(7));  // it holds a record now: never cut off
    }
    const WalScan s = wal::read_segment(path);
    CHECK(s.identity == 7 && s.first_lsn == 5 && s.records.size() == 1 && !s.torn_tail());
    std::filesystem::remove(path);
}
