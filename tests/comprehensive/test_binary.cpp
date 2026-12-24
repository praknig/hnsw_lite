/**
 * @file test_binary.cpp
 * @brief Tests of the group "binary" (run: test_comprehensive --group binary).
 */
#include "helpers.h"

// ===========================================================================
// Phase Q3: binary quantization (B1-B12)
// ===========================================================================

namespace {

QuantizationParams binary_q(std::size_t train_after = 200, bool rerank = true, bool keep_full = true) {
    QuantizationParams q;
    q.codec = CodecKind::Binary;
    q.train_after = train_after;
    q.rerank = rerank;
    q.keep_full_vectors = keep_full;
    return q;
}

HnswParams hnsw_binary(std::size_t train_after = 200, bool rerank = true, bool keep_full = true) {
    HnswParams p;
    p.quantization = binary_q(train_after, rerank, keep_full);
    return p;
}

}  // namespace

TEST(binary, b01_code_size_and_bits) {
    for (std::size_t d : {std::size_t(1), std::size_t(7), std::size_t(8), std::size_t(9), std::size_t(64), std::size_t(100)})
        CHECK(BinaryCodec(d, Metric::L2).code_size() == (d + 7) / 8);
    BinaryCodec c(10, Metric::L2);
    std::vector<float> sample;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 10; ++j) sample.push_back(float((i % 2 ? 1 : -1) * (j + 1)));  // mean 0 in every dimension
    c.train(sample);
    std::uint8_t code[2];
    c.encode(std::vector<float>{1, -1, 1, -1, 1, -1, 1, -1, 1, 1}, code);
    CHECK(code[0] == 0x55 && code[1] == 0x03);  // bit j set when above the threshold (0)
}

TEST(binary, b02_fixed_answer) {
    // Every CPU must produce exactly these codes (comparisons only) and state.
    // Expected values computed independently with NumPy float32: thresholds
    // (2, 2, 4/3), spreads (4/3, 4/3, 20/9).
    const std::vector<float> sample = {0, 4, -2, 2, 0, 2, 4, 2, 4};  // three vectors of 3
    BinaryCodec c(3, Metric::L2);
    c.train(sample);
    CHECK(c.state() == (std::vector<float>{2, 2, 4.0f / 3.0f, 4.0f / 3.0f, 4.0f / 3.0f, 2.2222223281860352f}));
    std::uint8_t code[1];
    c.encode(std::vector<float>{2.5f, 1.0f, 1.5f}, code);
    CHECK(code[0] == 0x05);
    float back[3];
    c.decode(code, back);
    CHECK(back[0] == 3.3333334922790527f && back[1] == 0.6666666269302368f && back[2] == 3.555555820465088f);
}

TEST(binary, b03_distances_match_decoded_vectors) {
    std::mt19937 rng(40);
    std::normal_distribution<float> nd(0.5f, 1);
    for (Metric m : kMetrics) {
        std::vector<float> sample(300 * 20);
        for (float& x : sample) x = nd(rng);
        BinaryCodec c(20, m);
        c.train(sample);
        std::vector<float> table, back(20);
        std::vector<std::uint8_t> code(c.code_size());
        const std::span<const float> q(&sample[0], 20);
        c.prepare(q, table);
        bool close = true;
        for (std::size_t i = 1; i < 300; ++i) {
            c.encode(std::span<const float>(&sample[i * 20], 20), code.data());
            c.decode(code.data(), back);
            double expected = 0;
            for (std::size_t j = 0; j < 20; ++j)
                expected += m == Metric::L2 ? double(q[j] - back[j]) * (q[j] - back[j]) : double(q[j]) * back[j];
            if (m == Metric::InnerProduct) expected = -expected;
            if (m == Metric::Cosine) expected = 1.0 - expected;
            close = close && std::abs(c.distance(table, code.data()) - expected) < 1e-4 * (1 + std::abs(expected));
        }
        CHECK(close);
    }
}

TEST(binary, b04_decode_then_encode_is_exact) {
    // Including a dimension constant in training (spread 0) and a value above it.
    const std::vector<float> sample = {5, 1, -3, 5, 2, 3, 5, 0, 1};  // dimension 0 is always 5
    BinaryCodec c(3, Metric::L2);
    c.train(sample);
    bool exact = true;
    for (unsigned bits = 0; bits < 8; ++bits) {
        const std::uint8_t code = static_cast<std::uint8_t>(bits);
        std::uint8_t again;
        float v[3];
        c.decode(&code, v);
        c.encode(v, &again);
        exact = exact && again == code;
    }
    std::uint8_t code;
    c.encode(std::vector<float>{6, 0, 0}, &code);  // above a constant dimension: bit set
    CHECK(exact && (code & 1u) == 1u);
}

TEST(binary, b05_rejects_misuse) {
    BinaryCodec c(4, Metric::L2);
    std::uint8_t code[1];
    std::vector<float> table;
    CHECK_THROWS_AS(std::logic_error, c.encode(std::vector<float>(4, 1.0f), code));
    CHECK_THROWS_AS(std::logic_error, c.prepare(std::vector<float>(4, 1.0f), table));
    CHECK_THROWS_AS(std::invalid_argument, c.train(std::vector<float>{}));
    CHECK_THROWS_AS(std::invalid_argument, c.train(std::vector<float>{1, 2, kNaN, 4}));
    CHECK_THROWS_AS(std::invalid_argument, c.restore(std::vector<float>(7, 0.0f)));
    CHECK_THROWS_AS(std::invalid_argument, c.restore(std::vector<float>{0, 0, 0, 0, 1, 1, -1, 1}));  // a negative spread
    CHECK_THROWS_AS(std::invalid_argument, c.restore(std::vector<float>{3e38f, 0, 0, 0, 3e38f, 1, 1, 1}));  // overflows
    c.train(std::vector<float>(8, 1.0f));
    CHECK_THROWS_AS(std::invalid_argument, c.encode(std::vector<float>(3, 1.0f), code));
    CHECK(make_codec(CodecKind::Binary, 4, Metric::L2)->kind() == CodecKind::Binary);
}

TEST(binary, b06_recall) {
    auto data = clustered(3000, 64, 12, 1400);
    auto queries = clustered(50, 64, 12, 1401);
    for (Metric m : kMetrics) {
        // Binary codes are coarse: re-ranking needs many candidates. Flat re-ranks
        // k * rerank_factor (16 to 32 recommended for binary, default 4); HNSW
        // re-ranks its whole beam (ef).
        QuantizationParams wide = binary_q(500);
        wide.rerank_factor = 32;
        HnswIndex plain(64, m), reranked(64, m, hnsw_binary(500)), bits(64, m, hnsw_binary(500, false)), lean(64, m, hnsw_binary(500, true, false));
        FlatIndex exact(64, m), fr(64, m, Schema::dynamic(), binary_q(500)), fwide(64, m, Schema::dynamic(), wide);
        for (std::uint64_t i = 0; i < 3000; ++i) {
            plain.add(i, data[i]);
            reranked.add(i, data[i]);
            bits.add(i, data[i]);
            lean.add(i, data[i]);
            exact.add(i, data[i]);
            fr.add(i, data[i]);
            fwide.add(i, data[i]);
        }
        const double base = recall(plain, exact, queries, 10, 64), r = recall(reranked, exact, queries, 10, 64);
        const double r_wide = recall(reranked, exact, queries, 10, 400);
        const double b = recall(bits, exact, queries, 10, 64), l = recall(lean, exact, queries, 10, 64);
        double f = 0, fw = 0;
        for (const auto& q : queries) {
            std::set<std::uint64_t> truth;
            for (const auto& x : exact.search(q, 10)) truth.insert(x.id);
            for (const auto& x : fr.search(q, 10)) f += double(truth.count(x.id));
            for (const auto& x : fwide.search(q, 10)) fw += double(truth.count(x.id));
        }
        f /= 500.0;
        fw /= 500.0;
        std::printf("    metric %d: hnsw %.3f | binary + re-rank: ef 64 %.3f, ef 400 %.3f; bits only %.3f, codes only %.3f | flat: re-rank x4 %.3f, x32 %.3f\n",
                    int(m), base, r, r_wide, b, l, f, fw);
        CHECK(!lean.has_vector_values() && lean.get_code(1)->size() == 8);
        CHECK(fw >= 0.95 && r_wide > r && r >= 0.65 && f >= 0.35 && b >= 0.30 && l >= 0.30);
    }
}

TEST(binary, b07_every_path) {
    auto data = clustered(1500, 24, 6, 1402);
    for (bool keep_full : {true, false}) {
        HnswIndex h(24, Metric::L2, hnsw_binary(200, true, keep_full));
        FlatIndex f(24, Metric::L2, Schema::dynamic(), binary_q(200, true, keep_full));
        for (std::uint64_t i = 0; i < 400; ++i) {
            h.add(i, data[i]);
            f.add(i, data[i]);
        }
        for (std::uint64_t i = 0; i < 400; i += 5) {
            h.remove(i);
            f.remove(i);
        }
        for (std::uint64_t i = 1000; i < 1050; ++i) {
            h.add(i, data[i]);
            f.add(i, data[i]);
        }
        for (std::uint64_t i = 1; i < 400; i += 7) {
            h.update(i, data[i + 1000]);
            f.update(i, data[i + 1000]);
        }
        h.add_batch(id_range(5000, 60), flatten(Vectors(data.begin() + 1400, data.begin() + 1460)), 4);
        f.add_batch(id_range(5000, 60), flatten(Vectors(data.begin() + 1400, data.begin() + 1460)));
        CHECK(codes_match(h) && codes_match(f) && h.has_vector_values() == keep_full);
        h.compact();
        CHECK(codes_match(h) && h.deleted_count() == 0);
        check_graph(h, 0.9);
        CHECK(h.search_by_id(5001, 5, 64)->size() == 5 && !f.search_range(data[1401], 50.0f).empty());
    }
}

TEST(binary, b08_save_and_load) {
    auto data = clustered(500, 32, 6, 1403);
    for (bool keep_full : {true, false}) {
        HnswIndex h(32, Metric::Cosine, hnsw_binary(100, true, keep_full));
        FlatIndex f(32, Metric::InnerProduct, Schema::dynamic(), binary_q(100, true, keep_full));
        for (std::uint64_t i = 0; i < 500; ++i) {
            h.add(i, data[i]);
            f.add(i, data[i]);
        }
        const std::string hb = save_bytes(h), fb = save_bytes(f);
        auto h2 = load_hnsw(hb);
        auto f2 = load_flat(fb);
        CHECK(save_bytes(*h2) == hb && save_bytes(*f2) == fb && h2->codec()->kind() == CodecKind::Binary);
        CHECK(same_results(h2->search(data[3], 10, 64), h.search(data[3], 10, 64)) && same_results(f2->search(data[3], 10), f.search(data[3], 10)));
    }
}

TEST(binary, b09_damaged_files) {
    auto data = random_vectors(16, 5, 1404);
    HnswIndex h(5, Metric::L2, hnsw_binary(5, true, false));
    for (std::uint64_t i = 0; i < 16; ++i) h.add(i, data[i]);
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
    // A negative spread behind a valid checksum. CODC: codec (1), train_after (8),
    // rerank (1), factor (8), trained (1), state size (8), thresholds (5 x 4), spreads.
    ParsedFile p = ParsedFile::parse(bytes);
    poke<float>(p.payload("CODC"), 27 + 20, -1.0f);
    CHECK_THROWS_AS(FormatError, load_hnsw(p.assemble()));
}

TEST(binary, b10_with_truncation) {
    auto data = clustered(1000, 64, 8, 1405);
    HnswParams p = hnsw_binary(200);
    p.quantization.truncate_to = 32;
    HnswIndex h(64, Metric::Cosine, p);
    for (std::uint64_t i = 0; i < 1000; ++i) h.add(i, data[i]);
    CHECK(h.codec()->dim() == 32 && h.get_code(1)->size() == 4 && h.search(data[9], 1, 64)[0].id == 9 && *h.get_vector(9) == data[9]);
}

TEST(binary, b11_training_is_final_with_codes_only) {
    auto data = clustered(300, 16, 4, 1406);
    HnswIndex h(16, Metric::L2, hnsw_binary(0, true, false));
    for (std::uint64_t i = 0; i < 300; ++i) h.add(i, data[i]);
    h.train_codec();
    CHECK(!h.has_vector_values());
    CHECK_THROWS_AS(std::logic_error, h.train_codec());
}

TEST(binary, b12_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(300, 16, 4, 1407);
    FlatIndex f(16, Metric::L2, Schema::dynamic(), binary_q(0, true, false));
    for (std::uint64_t i = 0; i < 300; ++i) f.add(i, data[i]);
    const std::string fb = save_bytes(f);
    CHECK(sweep_allocation_failures([&] { f.train_codec(); }, [&] { CHECK(save_bytes(f) == fb && f.has_vector_values()); }) > 0);
    CHECK(!f.has_vector_values() && codes_match(f));
}
