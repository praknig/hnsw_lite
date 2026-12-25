/**
 * @file test_edges.cpp
 * @brief Tests of the group "edges" (run: test_comprehensive --group edges).
 */
#include "helpers.h"

// ===========================================================================
// Edge cases across SIMD kernels, PQ and IVF (E1-E8)
// ===========================================================================

namespace {

IvfParams ivf_e(std::size_t lists, std::size_t probes) {
    IvfParams p;
    p.lists = lists;
    p.probes = probes;
    p.train_after = 0;
    return p;
}

std::size_t total_listed(const FlatIndex& f) {
    std::size_t t = 0;
    for (std::size_t s : f.list_sizes()) t += s;
    return t;
}

}  // namespace

TEST(edges, e01_ivf_list_counts) {
    auto data = random_vectors(60, 4, 1700);
    FlatIndex one(4, Metric::L2, Schema::dynamic(), {}, ivf_e(1, 1)), exact(4, Metric::L2), many(4, Metric::L2, Schema::dynamic(), {}, ivf_e(4, 100));
    for (std::uint64_t i = 0; i < 60; ++i) {
        one.add(i, data[i]);
        exact.add(i, data[i]);
        many.add(i, data[i]);
    }
    one.train_lists();
    many.train_lists();
    CHECK(same_up_to_ties(one.search(data[7], 5), exact.search(data[7], 5)));  // one list: an exact scan
    CHECK(many.search(data[7], 5).size() == 5 && one.search(data[7], 0).empty());  // probes beyond lists; k = 0
}

TEST(edges, e02_ivf_emptied_and_refilled) {
    auto data = random_vectors(40, 4, 1701);
    FlatIndex f(4, Metric::L2, Schema::dynamic(), {}, ivf_e(4, 2));
    for (std::uint64_t i = 0; i < 20; ++i) f.add(i, data[i]);
    f.train_lists();
    for (std::uint64_t i = 0; i < 20; ++i) f.remove(i);
    CHECK(f.search(data[0], 5).empty() && total_listed(f) == 0 && f.lists_trained());
    for (std::uint64_t i = 20; i < 40; ++i) f.add(i, data[i]);
    CHECK(total_listed(f) == 20 && f.search(data[25], 30).size() == 20 && f.search(data[25], 1)[0].id == 25);
}

TEST(edges, e03_ivf_unmatched_filter_and_duplicates) {
    FlatIndex f(4, Metric::L2, Schema::dynamic(), {}, ivf_e(5, 1));
    for (std::uint64_t i = 0; i < 30; ++i) f.add(i, std::vector<float>(4, 2.0f), Metadata().set("c", "a"));  // identical vectors
    f.train_lists();
    CHECK(f.search(std::vector<float>(4, 2.0f), 30).size() == 30);
    CHECK(f.search(std::vector<float>(4, 2.0f), 5, with_filter(Filter::eq("c", "zzz"))).empty());  // every list probed, none match
}

TEST(edges, e04_ivf_with_other_features) {
    auto data = random_vectors(60, 6, 1702);
    QuantizationParams q;
    q.truncate_to = 2;
    FlatIndex f(6, Metric::Cosine, Schema::dynamic(), q, ivf_e(3, 1));
    for (std::uint64_t i = 0; i < 30; ++i) f.add(i, data[i], Metadata().set("c", i % 2 ? "a" : "b"));
    f.add(99, std::vector<float>(6, 0.0f));  // a zero vector, before and after training
    f.train_lists();
    f.add(98, std::vector<float>(6, 0.0f));
    CHECK(f.search(data[3], 40).size() == 32);
    CHECK(f.remove_batch(std::vector<std::uint64_t>{1, 2, 3, 4}) == 4 && f.set_metadata_where(Filter::eq("c", "a"), Metadata().set("x", 1)) > 0);
    CHECK(total_listed(f) == 28);
    auto g = load_flat(save_bytes(f));  // and keep adding after loading
    for (std::uint64_t i = 30; i < 60; ++i) g->add(i, data[i]);
    CHECK(total_listed(*g) == 58);
}

TEST(edges, e05_pq_extremes) {
    auto data = random_vectors(50, 6, 1703);
    PQCodec per_dim(6, Metric::L2, 6);  // one dimension per part
    per_dim.train(flatten(data));
    std::uint8_t code[6];
    per_dim.encode(data[0], code);
    PQCodec single(8, Metric::L2, 2);  // trained on one vector: one centroid per part
    single.train(random_vectors(1, 8, 1704)[0]);
    std::uint8_t c2[2];
    single.encode(data[1].size() == 6 ? std::vector<float>(8, 1.0f) : data[1], c2);
    CHECK(per_dim.code_size() == 6 && single.centroids() == 1 && c2[0] == 0 && c2[1] == 0 && PQCodec(3, Metric::L2).parts() == 1);
}

TEST(edges, e06_codecs_with_huge_ranges) {
    // Values spanning more than the float range: max - min overflows a float.
    const std::vector<float> sample = {-3e38f, 0, 3e38f, 1};
    SQ8Codec sq8(2, Metric::L2);
    sq8.train(sample);
    std::uint8_t code[2];
    sq8.encode(std::vector<float>{1e38f, 0.5f}, code);  // 1e38 - (-3e38) also overflows a float
    float back[2];
    sq8.decode(code, back);
    CHECK(std::isfinite(back[0]) && std::abs(back[0] - 1e38f) <= sq8.step()[0] * 0.5f + 1e33f && code[0] > 100 && code[0] < 255);
    BinaryCodec bin(2, Metric::L2);
    bin.train(sample);
    PQCodec pq(2, Metric::L2, 1);
    pq.train(std::vector<float>{-3e38f, 0, 3e38f, 1, 0, 0});
    CHECK(bin.trained() && pq.trained());
    // Automatic training must not fail silently on such data.
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 10;
    HnswIndex h(2, Metric::L2, p);
    for (std::uint64_t i = 0; i < 20; ++i) h.add(i, std::vector<float>{i % 2 ? 3e38f : -3e38f, float(i)});
    CHECK(h.codec_trained());
}

TEST(edges, e07_kernel_tails) {
    const auto k = get_code_kernels();
    std::vector<float> w(13, 1.0f), t(13, 1.0f), s(13, 0.0f);
    std::uint8_t bits[2] = {0xFF, 0x1F}, bytes[13] = {};
    CHECK(k.bits_sum(w.data(), bits, 13) == 13.0f && k.sq8_l2(t.data(), s.data(), bytes, 13) == 13.0f && k.sq8_dot(w.data(), bytes, 13) == 0.0f);
}

TEST(edges, e08_sq8_fixed_answers_unchanged) {
    // Computing SQ8 in double (for huge ranges) must not change ordinary codes:
    // the same values as q0_11, computed independently with NumPy float32.
    const std::vector<float> sample = {0, -1, 2.5f, 255, 1, 0.5f, 127.5f, 0, -0.25f};
    SQ8Codec c(3, Metric::L2);
    c.train(sample);
    std::uint8_t code[3];
    c.encode(std::vector<float>{63.75f, 0.3f, 1.0f}, code);
    CHECK(code[0] == 64 && code[1] == 166 && code[2] == 116);
}

TEST(edges, e09_codec_misuse_branches) {
    BinaryCodec b(4, Metric::L2);
    CHECK_THROWS_AS(std::invalid_argument, b.train(std::vector<float>(6, 1.0f)));  // not whole vectors
    CHECK_THROWS_AS(std::invalid_argument, b.restore(std::vector<float>{kNaN, 0, 0, 0, 1, 1, 1, 1}));  // a threshold that is not finite
    CHECK_THROWS_AS(std::invalid_argument, b.restore(std::vector<float>{-3e38f, 0, 0, 0, 3e38f, 1, 1, 1}));  // threshold - spread overflows
    PQCodec q(8, Metric::L2, 2);
    CHECK(q.state().empty() && !q.trained());  // untrained: no state
    CHECK_THROWS_AS(std::invalid_argument, q.train(std::vector<float>{1, 2, 3, 4, 5, 6, 7, kInf}));
    CHECK_THROWS_AS(std::invalid_argument, q.restore(std::vector<float>{}));
}

TEST(edges, e10_list_of_unknown_and_untrained) {
    IvfParams ivf;
    ivf.lists = 2;
    ivf.train_after = 0;
    FlatIndex f(4, Metric::L2, Schema::dynamic(), {}, ivf);
    for (std::uint64_t i = 0; i < 10; ++i) f.add(i, random_vectors(1, 4, unsigned(1710 + i))[0]);
    CHECK(!f.list_of(3));  // untrained
    f.train_lists();
    CHECK(f.list_of(3) && !f.list_of(999));  // unknown ID
}

TEST(edges, e11_inconsistent_codec_and_list_sections) {
    // A trained CODC section with fewer than 8 bytes left for its last field
    // (the number of PQ parts), and "trained" lists while no lists are configured.
    auto data = random_vectors(20, 4, 1711);
    HnswParams p;
    p.quantization.codec = CodecKind::PQ;
    p.quantization.train_after = 5;
    p.quantization.pq_subspaces = 2;
    HnswIndex h(4, Metric::L2, p);
    for (std::uint64_t i = 0; i < 20; ++i) h.add(i, data[i]);
    ParsedFile short_codc = ParsedFile::parse(save_bytes(h));
    std::string& codc = short_codc.payload("CODC");
    codc.resize(codc.size() - 8 - 40 + 4);  // drop the field and the codes, keep 4 stray bytes
    CHECK_THROWS_AS(FormatError, load_hnsw(short_codc.assemble()));
    IvfParams ivf;
    ivf.lists = 2;
    ivf.train_after = 0;
    FlatIndex f(4, Metric::L2, Schema::dynamic(), {}, ivf);
    for (std::uint64_t i = 0; i < 20; ++i) f.add(i, data[i]);
    f.train_lists();
    ParsedFile no_lists = ParsedFile::parse(save_bytes(f));
    poke<std::uint64_t>(no_lists.payload("IVFL"), 0, 0);  // lists = 0, yet trained
    try {
        (void)load_flat(no_lists.assemble());
        CHECK(false);
    } catch (const FormatError& e) {
        CHECK(std::string(e.what()).find("training flag") != std::string::npos);  // rejected by its own rule
    }
}

TEST(edges, e12_answers_at_the_limits) {
    // Bits are given back as they were given.
    FlatIndex bits(9, Metric::Hamming);
    const std::vector<float> b = {1, 0, 1, 1, 0, 0, 0, 1, 1};
    bits.add(4, b);
    CHECK(bits.get_vector(4) == b && bits.get(4)->vector == b && !bits.get(5));
    // Nothing to train on, no page of nothing, a query of another size.
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    FlatIndex empty(3, Metric::L2, Schema::dynamic(), q);
    CHECK_THROWS_AS(std::invalid_argument, empty.train_codec());
    ScanOptions none;
    none.limit = 0;
    CHECK_THROWS_AS(std::invalid_argument, empty.scan(none));
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(3, Metric::L2).scan(none));
    CHECK(!empty.get_code(1));
    // float16 and bfloat16 of what is not finite, and of what rounds up to infinity.
    CHECK(float_to_f16(kInf) == 0x7C00 && float_to_f16(-kInf) == 0xFC00 && (float_to_f16(kNaN) & 0x7FFF) == 0x7E00 && float_to_f16(65519.0f) == 0x7BFF && float_to_f16(1e30f) == 0x7BFF && float_to_f16(-65535.0f) == 0xFBFF);
    CHECK(float_to_bf16(kInf) == 0x7F80 && float_to_bf16(-kInf) == 0xFF80 && (float_to_bf16(kNaN) & 0x7F80) == 0x7F80 && (float_to_bf16(kNaN) & 0x7F) != 0 && float_to_bf16(std::numeric_limits<float>::max()) == 0x7F7F);
    CHECK(float_to_bf16(std::bit_cast<float>(0x7F800001u)) == 0x7FC0);  // a NaN whose upper bits are infinity's
    // A search of multivectors takes only the options that mean something there.
    MultiVectorIndex m(2, Metric::Cosine);
    m.add(1, std::vector<float>{1, 0, 0, 1});
    for (int i = 0; i < 6; ++i) {
        SearchOptions o;
        if (i == 0) o.filter = Filter::all();
        if (i == 1) o.planner = PlannerParams{};
        if (i == 2) o.probes = 3;
        if (i == 3) o.target_recall = 0.9;
        if (i == 4) o.modifiers = ScoreModifiers{};
        if (i == 5) o.diversity = 0.5;
        CHECK_THROWS_AS(std::invalid_argument, m.search(std::vector<float>{1, 0}, 1, o));
    }
    const std::vector<std::uint64_t> two = {5, 6};
    for (const std::vector<std::size_t>& counts : {std::vector<std::size_t>{1}, std::vector<std::size_t>{1, 0}, std::vector<std::size_t>{1, MultiVectorIndex::kMaxVectors + 1}})
        CHECK_THROWS_AS(std::invalid_argument, m.add_batch(two, counts, std::vector<float>(4)));
    CHECK(m.size() == 1);
    // Dates that are none.
    for (const char* bad : {"", "2024", "2024-13-01", "2024-00-10", "2024-02-30", "2023-02-29", "2024-01-00", "2024-01-01T", "2024-01-01T24:00", "2024-01-01T10:60", "2024-01-01T10:00:60", "2024-01-01T10:00:00.", "2024-01-01T10:00+24:00", "2024-01-01T10:00+01:60",
                            "2024-01-01T10:00+0100", "2024-01-01Z", "2024-01-01T10:00Zx", "2024/01/01", "24-01-01"})
        CHECK_THROWS_AS(std::invalid_argument, parse_date(bad));
    CHECK(parse_date("1970-01-01T01:00:00.0019+01:00") == 1 && parse_date("1969-12-31 23:00:00-01:00") == 0 && parse_date("2000-02-29") - parse_date("2000-02-28") == 86400000 && parse_date("1970-01-01T00:00:00.5Z") == 500);
}
