/**
 * @file test_sq8.cpp
 * @brief Tests of the group "sq8" (run: test_comprehensive --group sq8).
 */
#include "helpers.h"

namespace {

HnswParams hnsw_sq8(std::size_t train_after = 1000, bool rerank = true) {
    HnswParams p;
    p.quantization = sq8(train_after, rerank);
    return p;
}

}  // namespace

TEST(sq8, s8_01_untrained_means_full_precision) {
    auto data = clustered(500, 16, 6, 970);
    HnswIndex plain(16, Metric::L2), coded(16, Metric::L2, hnsw_sq8(1000));
    FlatIndex fplain(16, Metric::L2), fcoded(16, Metric::L2, Schema::dynamic(), sq8(1000));
    for (std::uint64_t i = 0; i < 500; ++i) {
        plain.add(i, data[i]);
        coded.add(i, data[i]);
        fplain.add(i, data[i]);
        fcoded.add(i, data[i]);
    }
    CHECK(!coded.codec_trained() && !fcoded.codec_trained() && !coded.get_code(1));
    bool same = true;
    for (std::size_t q = 0; q < 20; ++q)
        same = same && same_results(coded.search(data[q], 10, 64), plain.search(data[q], 10, 64)) &&
               same_results(fcoded.search(data[q], 10), fplain.search(data[q], 10));
    CHECK(same);
}

TEST(sq8, s8_02_automatic_training) {
    auto data = clustered(400, 8, 4, 971);
    HnswIndex h(8, Metric::L2, hnsw_sq8(300));
    FlatIndex f(8, Metric::L2, Schema::dynamic(), sq8(300));
    for (std::uint64_t i = 0; i < 299; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(!h.codec_trained() && !f.codec_trained());
    h.add(299, data[299]);  // the 300th vector: trains, and encodes everything stored
    f.add(299, data[299]);
    CHECK(h.codec_trained() && f.codec_trained() && codes_match(h) && codes_match(f));
    for (std::uint64_t i = 300; i < 400; ++i) {  // later vectors are encoded as they arrive
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(codes_match(h) && codes_match(f));
    HnswIndex batch(8, Metric::L2, hnsw_sq8(300));
    batch.add_batch(id_range(0, 400), flatten(data), 4);  // a batch crossing the threshold trains at its end
    CHECK(batch.codec_trained() && codes_match(batch));
}

TEST(sq8, s8_03_explicit_training) {
    auto data = clustered(200, 8, 4, 972);
    HnswIndex none(8, Metric::L2);
    FlatIndex fnone(8, Metric::L2);
    CHECK_THROWS_AS(std::logic_error, none.train_codec());
    CHECK_THROWS_AS(std::logic_error, fnone.train_codec());
    HnswIndex h(8, Metric::L2, hnsw_sq8(0));  // 0: only explicit training
    FlatIndex f(8, Metric::L2, Schema::dynamic(), sq8(0));
    CHECK_THROWS_AS(std::invalid_argument, h.train_codec());  // empty
    for (std::uint64_t i = 0; i < 200; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(!h.codec_trained());
    h.train_codec();
    f.train_codec();
    CHECK(codes_match(h) && codes_match(f));
    h.add(500, std::vector<float>(8, 100.0f));  // far outside the trained range: clamped
    h.train_codec();                             // training again includes it
    CHECK(codes_match(h) && h.codec()->state()[0] <= data[0][0]);
}

TEST(sq8, s8_04_recall_every_metric) {
    auto data = clustered(3000, 32, 12, 973);
    auto queries = clustered(60, 32, 12, 974);
    for (Metric m : kMetrics) {
        HnswIndex plain(32, m), reranked(32, m, hnsw_sq8(500)), codes_only(32, m, hnsw_sq8(500, false));
        FlatIndex exact(32, m), fcoded(32, m, Schema::dynamic(), sq8(500)), fcodes_only(32, m, Schema::dynamic(), sq8(500, false));
        for (std::uint64_t i = 0; i < 3000; ++i) {
            plain.add(i, data[i]);
            reranked.add(i, data[i]);
            codes_only.add(i, data[i]);
            exact.add(i, data[i]);
            fcoded.add(i, data[i]);
            fcodes_only.add(i, data[i]);
        }
        const double base = recall(plain, exact, queries, 10, 64);
        const double r = recall(reranked, exact, queries, 10, 64), c = recall(codes_only, exact, queries, 10, 64);
        double fr = 0, fc = 0;  // Flat against exact results
        for (const auto& q : queries) {
            std::set<std::uint64_t> truth;
            for (const auto& x : exact.search(q, 10)) truth.insert(x.id);
            for (const auto& x : fcoded.search(q, 10)) fr += double(truth.count(x.id));
            for (const auto& x : fcodes_only.search(q, 10)) fc += double(truth.count(x.id));
        }
        fr /= 600.0;
        fc /= 600.0;
        std::printf("    metric %d: hnsw %.3f, sq8+rerank %.3f, sq8 only %.3f | flat sq8+rerank %.3f, sq8 only %.3f\n", int(m), base, r, c, fr, fc);
        CHECK(r >= base - 0.02 && c >= 0.8 && fr >= 0.98 && fc >= 0.85);
    }
}

TEST(sq8, s8_05_codes_follow_every_path) {
    auto data = clustered(1500, 8, 6, 975);
    HnswIndex h(8, Metric::L2, hnsw_sq8(200));
    FlatIndex f(8, Metric::L2, Schema::dynamic(), sq8(200));
    for (std::uint64_t i = 0; i < 400; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    for (std::uint64_t i = 0; i < 400; i += 5) {  // HNSW: free slots; Flat: swap with last
        h.remove(i);
        f.remove(i);
    }
    for (std::uint64_t i = 1000; i < 1050; ++i) {  // HNSW: reused slots
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    for (std::uint64_t i = 1; i < 400; i += 7) {
        h.update(i, data[i + 1000]);
        f.update(i, data[i + 1000]);
    }
    for (std::uint64_t i = 3; i < 400; i += 11) {
        h.upsert(i, data[i + 1050]);
        f.upsert(i, data[i + 1050]);
    }
    CHECK(codes_match(h) && codes_match(f));
    for (std::uint64_t i = 2; i < 400; i += 13) h.remove(i);
    h.add_batch(id_range(2000, 40), flatten(Vectors(data.begin() + 1100, data.begin() + 1140)), 1);  // reuse, then append
    h.add_batch(id_range(3000, 60), flatten(Vectors(data.begin() + 1140, data.begin() + 1200)), 4);
    f.add_batch(id_range(2000, 100), flatten(Vectors(data.begin() + 1100, data.begin() + 1200)));
    CHECK(codes_match(h) && codes_match(f));
    std::atomic<bool> flag{false};  // a cancelled batch leaves codes consistent
    OperationOptions o;
    o.cancel = &flag;
    o.progress = [&](std::size_t done, std::size_t) { if (done > 20) flag = true; };
    CHECK_THROWS_AS(Cancelled, h.add_batch(id_range(4000, 100), flatten(Vectors(data.begin() + 1200, data.begin() + 1300)), 4, o));
    CHECK(codes_match(h));
    h.compact();  // the codec keeps its training; codes follow the new slots
    CHECK(h.codec_trained() && codes_match(h) && h.deleted_count() == 0);
}

TEST(sq8, s8_06_save_and_load) {
    auto data = clustered(600, 8, 4, 976);
    for (int trained = 0; trained < 2; ++trained) {
        HnswIndex h(8, Metric::Cosine, hnsw_sq8(trained ? 100 : 10000, false));
        FlatIndex f(8, Metric::InnerProduct, Schema::dynamic(), sq8(trained ? 100 : 10000));
        for (std::uint64_t i = 0; i < 600; ++i) {
            h.add(i, data[i], meta_for(i));
            f.add(i, data[i], meta_for(i));
        }
        h.remove(7);
        const std::string hb = save_bytes(h), fb = save_bytes(f);
        auto h2 = load_hnsw(hb);
        auto f2 = load_flat(fb);
        CHECK(save_bytes(*h2) == hb && save_bytes(*f2) == fb);  // byte for byte, codes included
        CHECK(h2->codec_trained() == bool(trained) && f2->codec_trained() == bool(trained));
        CHECK(h2->params().quantization.codec == CodecKind::SQ8 && !h2->params().quantization.rerank && f2->quantization().rerank);
        bool same = true;
        for (std::size_t q = 0; q < 10; ++q)
            same = same && same_results(h2->search(data[q], 10, 64), h.search(data[q], 10, 64)) &&
                   same_results(f2->search(data[q], 10), f.search(data[q], 10));
        CHECK(same);
    }
}

TEST(sq8, s8_07_damaged_codec_sections) {
    auto data = random_vectors(12, 3, 977);
    HnswIndex h(3, Metric::L2, hnsw_sq8(5));
    FlatIndex f(3, Metric::L2, Schema::dynamic(), sq8(5));
    for (std::uint64_t i = 0; i < 12; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    for (int kind = 0; kind < 2; ++kind) {  // every truncation and every flipped bit
        const std::string bytes = kind == 0 ? save_bytes(h) : save_bytes(f);
        auto load = [&](const std::string& b) { if (kind == 0) (void)load_hnsw(b); else (void)load_flat(b); };
        std::size_t rejected = 0, tried = 0;
        for (std::size_t len = 0; len < bytes.size(); ++len, ++tried) {
            try { load(bytes.substr(0, len)); } catch (const FormatError&) { ++rejected; }
        }
        for (std::size_t i = 0; i < bytes.size(); ++i, ++tried) {
            std::string damaged = bytes;
            damaged[i] = char(damaged[i] ^ (1 << (i % 8)));
            try { load(damaged); } catch (const FormatError&) { ++rejected; }
        }
        CHECK(rejected == tried);
    }
    // Invalid content behind valid checksums. CODC: codec (1), train_after (8),
    // rerank (1), factor (8), trained (1), state size (8), state (6 x 4), count (8), codes.
    const ParsedFile base = ParsedFile::parse(save_bytes(f));
    const std::vector<std::function<void(std::string&)>> edits = {
        [](std::string& p) { poke<std::uint8_t>(p, 0, 7); },               // unknown codec
        [](std::string& p) { poke<std::uint8_t>(p, 9, 2); },               // re-rank flag 2
        [](std::string& p) { poke<std::uint64_t>(p, 10, 0); },             // factor 0
        [](std::string& p) { poke<std::uint8_t>(p, 18, 2); },              // training flag 2
        [](std::string& p) { poke<float>(p, 27 + 12, -1.0f); },            // a negative step
        [](std::string& p) { poke<std::uint64_t>(p, 19, 5); },             // wrong state size
        [](std::string& p) { poke<std::uint64_t>(p, 51, 11); },            // codes for 11 vectors, 12 stored
    };
    for (const auto& edit : edits) {
        ParsedFile e = base;
        edit(e.payload("CODC"));
        CHECK_THROWS_AS(FormatError, load_flat(e.assemble()));
    }
    ParsedFile none = ParsedFile::parse(save_bytes(FlatIndex(3, Metric::L2)));  // no codec, but "trained"
    poke<std::uint8_t>(none.payload("CODC"), 18, 1);
    CHECK_THROWS_AS(FormatError, load_flat(none.assemble()));
    CHECK(load_flat(base.assemble())->codec_trained());
}

TEST(sq8, s8_08_every_kind_of_search) {
    auto data = clustered(2000, 16, 8, 978);
    HnswIndex h(16, Metric::L2, hnsw_sq8(500)), plain(16, Metric::L2);
    FlatIndex f(16, Metric::L2, Schema::dynamic(), sq8(500));
    for (std::uint64_t i = 0; i < 2000; ++i) {
        h.add(i, data[i], meta_for(i));
        plain.add(i, data[i], meta_for(i));
        f.add(i, data[i], meta_for(i));
    }
    const auto queries = flatten(Vectors(data.begin(), data.begin() + 12));
    const auto hb = h.search_batch(queries, 10, 64, 4), fb = f.search_batch(queries, 10, 4);
    bool same = true;
    for (std::size_t q = 0; q < 12; ++q) same = same && same_results(hb[q], h.search(data[q], 10, 64)) && same_results(fb[q], f.search(data[q], 10));
    CHECK(same);
    SearchOptions exact = with_filter(Filter::eq("category", "tech"));
    exact.strategy = Strategy::ForceExact;
    for (const auto& r : {h.search(data[0], 10, 64, exact), f.search(data[0], 10, with_filter(Filter::eq("category", "tech")))}) {
        bool ok = r.size() == 10;
        for (const auto& x : r) ok = ok && x.id % 5 == 2;
        CHECK(ok);
    }
    // Range searches use full precision: identical to an index without a codec.
    CHECK(same_results(h.search_range(data[3], 2.0f), plain.search_range(data[3], 2.0f)));
}

TEST(sq8, s8_09_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(400, 8, 4, 979);
    HnswIndex h(8, Metric::L2, hnsw_sq8(0));
    FlatIndex f(8, Metric::L2, Schema::dynamic(), sq8(0));
    for (std::uint64_t i = 0; i < 300; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    const std::string hb = save_bytes(h), fb = save_bytes(f);
    CHECK(sweep_allocation_failures([&] { h.train_codec(); }, [&] { CHECK(save_bytes(h) == hb && !h.codec_trained()); }) > 0);
    CHECK(sweep_allocation_failures([&] { f.train_codec(); }, [&] { CHECK(save_bytes(f) == fb && !f.codec_trained()); }) > 0);
    const std::string fb2 = save_bytes(f);
    std::uint64_t id = 900;  // adding to a trained Flat index: code room first, all or nothing
    CHECK(sweep_allocation_failures([&] { f.add(id, data[350]); }, [&] { CHECK(save_bytes(f) == fb2); }) > 0);
    CHECK(codes_match(h) && codes_match(f));
    // Automatic training that runs out of memory: the add completes, training waits.
    HnswIndex a(8, Metric::L2, hnsw_sq8(50));
    for (std::uint64_t i = 0; i < 49; ++i) a.add(i, data[i]);
    bool consistent = true, done = false;
    for (long n = 0; n < 5000 && !done; ++n) {
        alloc_hook::fail_after(n);
        bool failed = false;
        try {
            a.add(49, data[49]);
        } catch (const std::bad_alloc&) {
            failed = true;
        }
        alloc_hook::disarm();
        if (failed) consistent = consistent && !a.contains(49) && !a.codec_trained();
        else done = true;
    }
    CHECK(consistent && done && a.contains(49));
    if (!a.codec_trained()) a.add(50, data[50]);  // training was cut short: the next add retries
    CHECK(a.codec_trained() && codes_match(a));
}

TEST(sq8, s8_10_searching_while_training) {
    auto data = clustered(1500, 8, 6, 980);
    HnswIndex h(8, Metric::L2, hnsw_sq8(700));
    for (std::uint64_t i = 0; i < 500; ++i) h.add(i, data[i]);
    std::atomic<bool> stop{false};
    Problems p;
    with_watchdog(120, "s8_10", [&] {
        std::thread writer([&] {
            for (std::uint64_t i = 500; i < 1500; ++i) h.add(i, data[i]);  // trains at 700
            stop = true;
        });
        run_threads(3, [&](std::size_t t) {
            std::size_t q = t;
            while (!stop) check_results(h.search(data[q++ % 1500], 10, 32), 1500, p);
        });
        writer.join();
    });
    CHECK(p.total() == 0 && h.codec_trained() && codes_match(h));
}

TEST(sq8, s8_11_older_files_have_no_codec) {
    // Version 1 and 2 files load without a codec (see p40 for the golden files).
    auto h = HnswIndex::load(golden_path("golden_hnsw_v2.bin"));
    CHECK(!h->codec_trained() && h->codec() == nullptr && h->params().quantization.codec == CodecKind::None);
}

TEST(sq8, s8_12_invalid_settings) {
    QuantizationParams q = sq8();
    q.rerank_factor = 0;
    HnswParams p;
    p.quantization = q;
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(4, Metric::L2, p));
    CHECK_THROWS_AS(std::invalid_argument, FlatIndex(4, Metric::L2, Schema::dynamic(), q));
}
