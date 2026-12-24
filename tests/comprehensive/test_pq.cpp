/**
 * @file test_pq.cpp
 * @brief Tests of the group "pq" (run: test_comprehensive --group pq).
 */
#include "helpers.h"

// ===========================================================================
// Phase Q4: product quantization (PQ1-PQ12)
// ===========================================================================

namespace {

QuantizationParams pq_q(std::size_t train_after = 300, std::size_t parts = 0, bool keep_full = true, std::size_t factor = 4) {
    QuantizationParams q;
    q.codec = CodecKind::PQ;
    q.train_after = train_after;
    q.pq_subspaces = parts;
    q.keep_full_vectors = keep_full;
    q.rerank_factor = factor;
    return q;
}

HnswParams hnsw_pq(std::size_t train_after = 300, std::size_t parts = 0, bool keep_full = true) {
    HnswParams p;
    p.quantization = pq_q(train_after, parts, keep_full);
    return p;
}

}  // namespace

TEST(pq, pq01_parts_and_code_size) {
    CHECK(PQCodec(64, Metric::L2).parts() == 8 && PQCodec(64, Metric::L2).code_size() == 8);  // one per 8 dimensions
    CHECK(PQCodec(5, Metric::L2).parts() == 1 && PQCodec(24, Metric::L2, 5).code_size() == 5);  // uneven: 5, 5, 5, 5, 4
    CHECK_THROWS_AS(std::invalid_argument, PQCodec(4, Metric::L2, 5));
    CHECK(make_codec(CodecKind::PQ, 16, Metric::L2, 4)->code_size() == 4);
    HnswParams too_many = hnsw_pq(10, 9);
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(8, Metric::L2, too_many));
}

TEST(pq, pq02_few_vectors_are_stored_exactly) {
    // Fewer training vectors than 256: one centroid per vector, so each decodes exactly.
    std::vector<float> sample = {1, 2, 3, 4, 5, 6, -1, 0, 7, 7, 7, 7, 0, 0, 0, 0, 9, -9, 2, 3};  // 5 vectors of 4
    PQCodec c(4, Metric::L2, 2);
    c.train(sample);
    CHECK(c.centroids() == 5 && c.state().size() == 1 + 5 * 4);
    bool exact = true;
    for (std::size_t i = 0; i < 5; ++i) {
        std::uint8_t code[2];
        float back[4];
        c.encode(std::span<const float>(&sample[i * 4], 4), code);
        c.decode(code, back);
        exact = exact && std::equal(back, back + 4, &sample[i * 4]);
    }
    CHECK(exact);
}

TEST(pq, pq03_distances_match_decoded_vectors) {
    auto data = clustered(600, 24, 6, 1500);
    for (Metric m : kMetrics) {
        PQCodec c(24, m, 6);
        c.train(flatten(data));
        std::vector<float> table, back(24);
        std::uint8_t code[6];
        c.prepare(data[0], table);
        bool close = true;
        for (std::size_t i = 1; i < 600; i += 7) {
            c.encode(data[i], code);
            c.decode(code, back);
            double expected = 0;
            for (std::size_t j = 0; j < 24; ++j)
                expected += m == Metric::L2 ? double(data[0][j] - back[j]) * (data[0][j] - back[j]) : double(data[0][j]) * back[j];
            if (m == Metric::InnerProduct) expected = -expected;
            if (m == Metric::Cosine) expected = 1.0 - expected;
            close = close && std::abs(c.distance(table, code) - expected) < 1e-3 * (1 + std::abs(expected));
        }
        CHECK(close);
    }
}

TEST(pq, pq04_decode_then_encode_is_exact) {
    // Including duplicate centroids (many identical training vectors).
    std::vector<float> sample;
    for (int i = 0; i < 300; ++i)
        for (int j = 0; j < 8; ++j) sample.push_back(float((i % 3) * 10 + j % 2));  // 3 distinct vectors only
    PQCodec c(8, Metric::L2, 4);
    c.train(sample);
    bool exact = true;
    std::vector<float> back(8);
    for (std::size_t i = 0; i < 300; ++i) {
        std::uint8_t code[4], again[4];
        c.encode(std::span<const float>(&sample[i * 8], 8), code);
        c.decode(code, back);
        c.encode(back, again);
        exact = exact && std::equal(code, code + 4, again) && std::equal(back.begin(), back.end(), &sample[i * 8]);
    }
    CHECK(exact);
}

TEST(pq, pq05_rejects_misuse) {
    PQCodec c(8, Metric::L2, 2);
    std::uint8_t code[2] = {0, 0};
    std::vector<float> table, out(8);
    CHECK_THROWS_AS(std::logic_error, c.encode(std::vector<float>(8, 1.0f), code));
    CHECK_THROWS_AS(std::invalid_argument, c.train(std::vector<float>{}));
    CHECK_THROWS_AS(std::invalid_argument, c.train(std::vector<float>(7, 1.0f)));
    for (const std::vector<float>& bad : {std::vector<float>{0}, std::vector<float>{257}, std::vector<float>{1.5f},
                                          std::vector<float>{2, 1, 1, 1, 1, 1, 1, 1, 1}, std::vector<float>{1, 0, 0, 0, kNaN, 0, 0, 0, 0}})
        CHECK_THROWS_AS(std::invalid_argument, c.restore(bad));
    c.restore(std::vector<float>{1, 0, 0, 0, 0, 1, 1, 1, 1});  // one centroid per part
    code[1] = 3;  // no centroid 3
    CHECK_THROWS_AS(std::invalid_argument, c.decode(code, out));
}

TEST(pq, pq06_recall) {
    auto data = clustered(4000, 64, 16, 1501);
    auto queries = clustered(50, 64, 16, 1502);
    for (Metric m : kMetrics) {
        HnswIndex plain(64, m), reranked(64, m, hnsw_pq(1000)), lean(64, m, hnsw_pq(1000, 0, false));
        FlatIndex exact(64, m), f4(64, m, Schema::dynamic(), pq_q(1000)), f16(64, m, Schema::dynamic(), pq_q(1000, 0, true, 16));
        for (std::uint64_t i = 0; i < 4000; ++i) {
            plain.add(i, data[i]);
            reranked.add(i, data[i]);
            lean.add(i, data[i]);
            exact.add(i, data[i]);
            f4.add(i, data[i]);
            f16.add(i, data[i]);
        }
        const double base = recall(plain, exact, queries, 10, 64), r = recall(reranked, exact, queries, 10, 64);
        const double r_wide = recall(reranked, exact, queries, 10, 200), l = recall(lean, exact, queries, 10, 64);
        double a = 0, b = 0;
        for (const auto& q : queries) {
            std::set<std::uint64_t> truth;
            for (const auto& x : exact.search(q, 10)) truth.insert(x.id);
            for (const auto& x : f4.search(q, 10)) a += double(truth.count(x.id));
            for (const auto& x : f16.search(q, 10)) b += double(truth.count(x.id));
        }
        a /= 500.0;
        b /= 500.0;
        std::printf("    metric %d: hnsw %.3f | pq + re-rank: ef 64 %.3f, ef 200 %.3f; codes only %.3f | flat: re-rank x4 %.3f, x16 %.3f\n",
                    int(m), base, r, r_wide, l, a, b);
        CHECK(!lean.has_vector_values() && lean.get_code(1)->size() == 8);
        // Measured on this synthetic data (8 dimensions per part): like binary codes,
        // PQ needs a generous re-ranking budget; on its own it is coarse.
        CHECK(r_wide >= 0.88 && r_wide > r && r >= 0.60 && b >= 0.85 && a >= 0.55 && l >= 0.25);
    }
}

TEST(pq, pq07_every_path) {
    auto data = clustered(1500, 24, 6, 1503);
    for (bool keep_full : {true, false}) {
        HnswIndex h(24, Metric::L2, hnsw_pq(300, 6, keep_full));
        FlatIndex f(24, Metric::L2, Schema::dynamic(), pq_q(300, 6, keep_full));
        for (std::uint64_t i = 0; i < 500; ++i) {
            h.add(i, data[i]);
            f.add(i, data[i]);
        }
        for (std::uint64_t i = 0; i < 500; i += 5) {
            h.remove(i);
            f.remove(i);
        }
        for (std::uint64_t i = 1000; i < 1050; ++i) {
            h.add(i, data[i]);
            f.add(i, data[i]);
        }
        for (std::uint64_t i = 1; i < 500; i += 7) {
            h.update(i, data[i + 900]);
            f.update(i, data[i + 900]);
        }
        h.add_batch(id_range(5000, 60), flatten(Vectors(data.begin() + 1400, data.begin() + 1460)), 4);
        f.add_batch(id_range(5000, 60), flatten(Vectors(data.begin() + 1400, data.begin() + 1460)));
        CHECK(codes_match(h) && codes_match(f) && h.has_vector_values() == keep_full);
        h.compact();
        CHECK(codes_match(h) && h.deleted_count() == 0);
        if (keep_full) check_graph(h, 0.9);
        CHECK(h.search_by_id(5001, 5, 64)->size() == 5 && !f.search_range(data[1401], 50.0f).empty());
    }
}

TEST(pq, pq08_save_and_load) {
    auto data = clustered(600, 24, 6, 1504);
    for (bool keep_full : {true, false}) {
        HnswIndex h(24, Metric::Cosine, hnsw_pq(300, 5, keep_full));  // 5 uneven parts
        FlatIndex f(24, Metric::InnerProduct, Schema::dynamic(), pq_q(300, 5, keep_full));
        for (std::uint64_t i = 0; i < 600; ++i) {
            h.add(i, data[i]);
            f.add(i, data[i]);
        }
        const std::string hb = save_bytes(h), fb = save_bytes(f);
        auto h2 = load_hnsw(hb);
        auto f2 = load_flat(fb);
        CHECK(save_bytes(*h2) == hb && save_bytes(*f2) == fb && h2->params().quantization.pq_subspaces == 5 && h2->codec()->code_size() == 5);
        CHECK(same_results(h2->search(data[3], 10, 64), h.search(data[3], 10, 64)) && same_results(f2->search(data[3], 10), f.search(data[3], 10)));
    }
    HnswIndex untrained(24, Metric::L2, hnsw_pq(10000, 3));  // the number of parts is kept even before training
    untrained.add(1, data[1]);
    CHECK(load_hnsw(save_bytes(untrained))->params().quantization.pq_subspaces == 3);
}

TEST(pq, pq09_damaged_and_invalid_files) {
    auto data = random_vectors(30, 6, 1505);
    HnswIndex h(6, Metric::L2, hnsw_pq(10, 3, false));
    for (std::uint64_t i = 0; i < 30; ++i) h.add(i, data[i]);
    const std::string bytes = save_bytes(h);
    std::size_t rejected = 0, tried = 0;
    for (std::size_t len = 0; len < bytes.size(); ++len, ++tried) {
        try { (void)load_hnsw(bytes.substr(0, len)); } catch (const FormatError&) { ++rejected; }
    }
    for (std::size_t i = 0; i < bytes.size(); ++i, ++tried) {
        std::string damaged = bytes;
        damaged[i] = char(damaged[i] ^ (1 << (i % 8)));
        try { (void)load_hnsw(damaged); } catch (const FormatError&) { ++rejected; }
    }
    CHECK(rejected == tried);
    // Valid checksums, invalid content: more parts than dimensions (the last 8
    // bytes of CODC), and a code naming a centroid that does not exist (10 here).
    ParsedFile parts = ParsedFile::parse(bytes);
    poke<std::uint64_t>(parts.payload("CODC"), parts.payload("CODC").size() - 8, 7);
    ParsedFile code = ParsedFile::parse(bytes);
    std::string& codc = code.payload("CODC");
    codc[codc.size() - 9] = char(200);  // the last code byte, just before the number of parts
    for (ParsedFile* e : {&parts, &code}) CHECK_THROWS_AS(FormatError, load_hnsw(e->assemble()));
}

TEST(pq, pq10_with_truncation) {
    auto data = clustered(1000, 64, 8, 1506);
    HnswParams p = hnsw_pq(300, 4);
    p.quantization.truncate_to = 32;
    HnswIndex h(64, Metric::Cosine, p);
    for (std::uint64_t i = 0; i < 1000; ++i) h.add(i, data[i]);
    CHECK(h.codec()->dim() == 32 && h.get_code(1)->size() == 4 && h.search(data[9], 1, 64)[0].id == 9 && *h.get_vector(9) == data[9]);
}

TEST(pq, pq11_training_is_final_with_codes_only) {
    auto data = clustered(400, 16, 4, 1507);
    HnswIndex h(16, Metric::L2, hnsw_pq(0, 4, false));
    for (std::uint64_t i = 0; i < 400; ++i) h.add(i, data[i]);
    h.train_codec();
    CHECK(!h.has_vector_values());
    CHECK_THROWS_AS(std::logic_error, h.train_codec());
}

TEST(pq, pq12_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(300, 16, 4, 1508);
    FlatIndex f(16, Metric::L2, Schema::dynamic(), pq_q(0, 4, false));
    for (std::uint64_t i = 0; i < 300; ++i) f.add(i, data[i]);
    const std::string fb = save_bytes(f);
    CHECK(sweep_allocation_failures([&] { f.train_codec(); }, [&] { CHECK(save_bytes(f) == fb && f.has_vector_values()); }) > 0);
    CHECK(!f.has_vector_values() && codes_match(f));
}
