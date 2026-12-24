/**
 * @file test_codes_only.cpp
 * @brief Tests of the group "codes_only" (run: test_comprehensive --group codes_only).
 */
#include "helpers.h"

// ===========================================================================
// SQ8 keeping only codes: keep_full_vectors off (C1-C8)
// ===========================================================================

namespace {

QuantizationParams codes_only_q(std::size_t train_after = 200, std::size_t truncate = 0) {
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = train_after;
    q.keep_full_vectors = false;
    q.truncate_to = truncate;
    return q;
}

HnswParams hnsw_codes_only(std::size_t train_after = 200, std::size_t truncate = 0) {
    HnswParams p;
    p.quantization = codes_only_q(train_after, truncate);
    return p;
}

}  // namespace

TEST(codes_only, c01_floats_dropped_recall_kept) {
    auto data = clustered(3000, 32, 12, 1300);
    auto queries = clustered(50, 32, 12, 1301);
    for (Metric m : kMetrics) {
        HnswIndex h(32, m, hnsw_codes_only(500)), plain(32, m);
        FlatIndex f(32, m, Schema::dynamic(), codes_only_q(500)), exact(32, m);
        for (std::uint64_t i = 0; i < 3000; ++i) {
            h.add(i, data[i]);
            plain.add(i, data[i]);
            f.add(i, data[i]);
            exact.add(i, data[i]);
            if (i == 498) CHECK(h.has_vector_values() && f.has_vector_values());  // floats until trained
        }
        CHECK(!h.has_vector_values() && !f.has_vector_values() && h.codec_trained());
        const double base = recall(plain, exact, queries, 10, 64), r = recall(h, exact, queries, 10, 64);
        double fr = 0;
        for (const auto& q : queries) {
            std::set<std::uint64_t> truth;
            for (const auto& x : exact.search(q, 10)) truth.insert(x.id);
            for (const auto& x : f.search(q, 10)) fr += double(truth.count(x.id));
        }
        fr /= 500.0;
        std::printf("    metric %d: hnsw floats %.3f, hnsw codes only %.3f | flat codes only %.3f\n", int(m), base, r, fr);
        CHECK(r >= base - 0.05 && fr >= 0.85);
        // Vectors read back decoded: within half a step of the stored vector.
        const auto state = h.codec()->state();
        bool close = true;
        for (std::uint64_t i = 0; i < 3000; i += 97) {
            const auto v = *h.get_vector(i);
            std::vector<float> stored = data[i];
            if (m == Metric::Cosine) {
                double len = 0;
                for (float x : stored) len += double(x) * x;
                for (float& x : stored) x = float(x / std::sqrt(len));
            }
            for (std::size_t d = 0; d < 32; ++d)
                close = close && std::abs(v[d] - std::clamp(stored[d], state[d], state[d] + 255 * state[32 + d])) <= state[32 + d] * 0.5f + 1e-5f;
        }
        CHECK(close);
    }
}

TEST(codes_only, c02_every_path) {
    auto data = clustered(1600, 16, 8, 1302);
    HnswIndex h(16, Metric::L2, hnsw_codes_only(200));
    FlatIndex f(16, Metric::L2, Schema::dynamic(), codes_only_q(200));
    for (std::uint64_t i = 0; i < 400; ++i) {
        h.add(i, data[i], meta_for(i));
        f.add(i, data[i], meta_for(i));
    }
    for (std::uint64_t i = 0; i < 400; i += 5) {  // HNSW: free slots; Flat: swap with last
        h.remove(i);
        f.remove(i);
    }
    for (std::uint64_t i = 1000; i < 1050; ++i) {  // reused slots
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    for (std::uint64_t i = 1; i < 400; i += 7) {
        h.update(i, data[i + 1000]);
        f.update(i, data[i + 1000]);
    }
    for (std::uint64_t i = 3; i < 400; i += 11) {
        h.upsert(i, data[i + 1100]);
        f.upsert(i, data[i + 1100]);
    }
    h.add_batch(id_range(5000, 50), flatten(Vectors(data.begin() + 1500, data.begin() + 1550)), 1);
    h.add_batch(id_range(6000, 50), flatten(Vectors(data.begin() + 1550, data.begin() + 1600)), 4);
    f.add_batch(id_range(5000, 50), flatten(Vectors(data.begin() + 1500, data.begin() + 1550)));
    std::atomic<bool> flag{false};
    OperationOptions o;
    o.cancel = &flag;
    o.progress = [&](std::size_t done, std::size_t) { if (done > 10) flag = true; };
    CHECK_THROWS_AS(Cancelled, h.add_batch(id_range(7000, 60), flatten(Vectors(data.begin() + 1300, data.begin() + 1360)), 4, o));
    CHECK(codes_match(h) && codes_match(f) && !h.has_vector_values() && !f.has_vector_values());
    // Every kind of search works from codes.
    CHECK(h.search_by_id(5001, 5, 64)->size() == 5 && f.search_by_id(5001, 5)->size() == 5);
    CHECK(!h.search_range(data[1501], 4.0f).empty() && !f.search_range(data[1501], 4.0f).empty());
    const auto batch = h.search_batch(flatten(Vectors(data.begin() + 1500, data.begin() + 1505)), 5, 64, 3);
    bool same = true;
    for (std::size_t q = 0; q < 5; ++q) same = same && same_results(batch[q], h.search(data[1500 + q], 5, 64));
    CHECK(same && h.search(data[1520], 1, 64)[0].id == 5020 && f.search(data[1520], 1)[0].id == 5020);
    const std::size_t live = h.size();
    h.compact();
    CHECK(h.size() == live && h.deleted_count() == 0 && !h.has_vector_values() && codes_match(h));
    check_graph(h, 0.95);
}

TEST(codes_only, c03_save_and_load) {
    auto data = clustered(800, 64, 6, 1303);
    HnswIndex h(64, Metric::Cosine, hnsw_codes_only(100)), floats(64, Metric::Cosine);
    FlatIndex f(64, Metric::L2, Schema::dynamic(), codes_only_q(100));
    for (std::uint64_t i = 0; i < 800; ++i) {
        h.add(i, data[i]);
        floats.add(i, data[i]);
        f.add(i, data[i]);
    }
    const std::string hb = save_bytes(h), fb = save_bytes(f);
    auto h2 = load_hnsw(hb);
    auto f2 = load_flat(fb);
    CHECK(save_bytes(*h2) == hb && save_bytes(*f2) == fb && !h2->has_vector_values() && !f2->has_vector_values());
    CHECK(same_results(h2->search(data[3], 10, 64), h.search(data[3], 10, 64)) && *h2->get_vector(9) == *h.get_vector(9));
    // No floats saved: 64 bytes of code per vector instead of 2 x 256 bytes (floats and originals).
    CHECK(hb.size() + 800 * 400 < save_bytes(floats).size());
    std::printf("    file sizes: codes only %zu bytes, full precision %zu bytes\n", hb.size(), save_bytes(floats).size());
}

TEST(codes_only, c04_training_is_final) {
    auto data = clustered(300, 8, 4, 1304);
    HnswIndex h(8, Metric::L2, hnsw_codes_only(0));  // explicit training only
    FlatIndex f(8, Metric::L2, Schema::dynamic(), codes_only_q(0));
    for (std::uint64_t i = 0; i < 300; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(h.has_vector_values() && !h.codec_trained());  // until trained: floats, full precision
    h.train_codec();
    f.train_codec();
    CHECK(!h.has_vector_values() && !f.has_vector_values());
    const std::string hb = save_bytes(h);
    CHECK_THROWS_AS(std::logic_error, h.train_codec());  // could only lose precision
    CHECK_THROWS_AS(std::logic_error, f.train_codec());
    CHECK(save_bytes(h) == hb);
}

TEST(codes_only, c05_damaged_and_inconsistent_files) {
    auto data = random_vectors(30, 4, 1305);
    HnswIndex h(4, Metric::L2, hnsw_codes_only(10));
    FlatIndex f(4, Metric::L2, Schema::dynamic(), codes_only_q(10));
    for (std::uint64_t i = 0; i < 30; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    for (int kind = 0; kind < 2; ++kind) {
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
        // Valid checksums, inconsistent content: a values flag of 2; "no values"
        // with keep_full_vectors on; "no values" without a trained codec.
        ParsedFile p2 = ParsedFile::parse(bytes);
        poke<std::uint8_t>(p2.payload("CONF"), p2.payload("CONF").size() - 1, 2);
        ParsedFile keep = ParsedFile::parse(bytes);
        poke<std::uint8_t>(keep.payload("CONF"), keep.payload("CONF").size() - 2, 1);
        ParsedFile untrained = ParsedFile::parse(bytes);
        std::string& codc = untrained.payload("CODC");
        codc.resize(18);  // up to the training flag
        codc.push_back('\0');  // "not trained"
        codc.append(8, '\0');  // then the number of PQ parts, which ends the section
        for (ParsedFile* e : {&p2, &keep, &untrained}) CHECK_THROWS_AS(FormatError, load(e->assemble()));
    }
}

TEST(codes_only, c06_searching_while_floats_are_dropped) {
    auto data = clustered(1500, 8, 6, 1306);
    HnswIndex h(8, Metric::L2, hnsw_codes_only(800));
    for (std::uint64_t i = 0; i < 500; ++i) h.add(i, data[i]);
    std::atomic<bool> stop{false};
    Problems p;
    with_watchdog(120, "c06", [&] {
        std::thread writer([&] {
            for (std::uint64_t i = 500; i < 1500; ++i) h.add(i, data[i]);  // trains and drops floats at 800
            stop = true;
        });
        run_threads(3, [&](std::size_t t) {
            std::size_t q = t;
            while (!stop) {
                check_results(h.search(data[q % 1500], 10, 32), 1500, p);
                (void)h.get_vector(q % 500);
                ++q;
            }
        });
        writer.join();
    });
    CHECK(p.total() == 0 && !h.has_vector_values() && codes_match(h));
}

TEST(codes_only, c07_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(400, 8, 4, 1307);
    HnswIndex h(8, Metric::L2, hnsw_codes_only(0));
    FlatIndex f(8, Metric::L2, Schema::dynamic(), codes_only_q(0));
    for (std::uint64_t i = 0; i < 300; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    const std::string hb = save_bytes(h), fb = save_bytes(f);
    // Training is all or nothing: on failure the floats are still there.
    CHECK(sweep_allocation_failures([&] { h.train_codec(); }, [&] { CHECK(save_bytes(h) == hb && h.has_vector_values()); }) > 0);
    CHECK(sweep_allocation_failures([&] { f.train_codec(); }, [&] { CHECK(save_bytes(f) == fb && f.has_vector_values()); }) > 0);
    CHECK(!h.has_vector_values() && !f.has_vector_values());
    const std::string fb2 = save_bytes(f);
    std::uint64_t id = 900;
    CHECK(sweep_allocation_failures([&] { f.add(id, data[350]); }, [&] { CHECK(save_bytes(f) == fb2); }) > 0);
    CHECK(sweep_allocation_failures([&] { h.add(id, data[350]); }, [&] { CHECK(!h.contains(id) && h.size() == 300); }) > 0);
    CHECK(codes_match(h) && codes_match(f));
}

TEST(codes_only, c08_with_truncation_and_cosine) {
    auto data = clustered(1200, 48, 8, 1308);
    HnswIndex h(48, Metric::Cosine, hnsw_codes_only(300, 16));
    FlatIndex f(48, Metric::Cosine, Schema::dynamic(), codes_only_q(300, 16));
    for (std::uint64_t i = 0; i < 1200; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(!h.has_vector_values() && h.codec()->dim() == 16 && h.get_vector(5)->size() == 16 && h.storage().originals() == nullptr);
    CHECK(h.search(data[5], 1, 64)[0].id == 5 && f.search(data[5], 1)[0].id == 5);
    auto h2 = load_hnsw(save_bytes(h));
    CHECK(save_bytes(*h2) == save_bytes(h) && h2->indexed_dim() == 16);
}
