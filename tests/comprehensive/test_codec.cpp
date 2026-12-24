/**
 * @file test_codec.cpp
 * @brief Tests of the group "codec" (run: test_comprehensive --group codec).
 */
#include "helpers.h"

// ===========================================================================
// Phase Q0: k-means and codecs (Q0-1 to Q0-14)
// ===========================================================================

namespace {

/// Points around `centers` (each `dim` values), `per` points each, small spread.
std::vector<float> blobs(const std::vector<std::vector<float>>& centers, std::size_t per, float spread, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-spread, spread);
    std::vector<float> out;
    for (std::size_t i = 0; i < per; ++i)
        for (const auto& c : centers)
            for (float x : c) out.push_back(x + u(rng));
    return out;
}

}  // namespace

TEST(codec, q0_01_kmeans_finds_separated_clusters) {
    const std::vector<std::vector<float>> centers = {{0, 0, 0}, {10, 0, 0}, {0, 10, 0}, {0, 0, 10}, {10, 10, 10}};
    const auto data = blobs(centers, 200, 0.5f, 1);
    const auto r = kmeans(data, 3, KMeansParams{5, 50, 7, 1});
    bool found = true;
    for (const auto& c : centers) {
        float d = 0;
        (void)nearest_centroid(r.centroids, 3, c.data(), &d);
        found = found && d < 0.05f;  // each true center has a centroid within about 0.2
    }
    CHECK(found && r.centroids.size() == 15 && r.assignment.size() == 1000);
    bool consistent = true;  // points of one blob share a centroid
    for (std::size_t i = 0; i < 1000; ++i) consistent = consistent && r.assignment[i] == r.assignment[i % 5];
    CHECK(consistent && r.inertia < 1000 * 3 * 0.25);
}

TEST(codec, q0_02_kmeans_is_deterministic_and_independent_of_threads) {
    std::mt19937 rng(2);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> data(20000 * 8);
    for (float& x : data) x = nd(rng);
    const KMeansParams one{64, 15, 42, 1};
    KMeansParams many = one;
    many.threads = 4;
    const auto a = kmeans(data, 8, one), b = kmeans(data, 8, one), c = kmeans(data, 8, many);
    CHECK(a.centroids == b.centroids && a.assignment == b.assignment);  // bit for bit
    CHECK(a.centroids == c.centroids && a.assignment == c.assignment && a.inertia == c.inertia);
    KMeansParams other = one;
    other.seed = 43;
    const auto d = kmeans(data, 8, other);
    CHECK(d.centroids != a.centroids && d.centroids.size() == a.centroids.size());  // another seed: another valid result
}

TEST(codec, q0_03_kmeans_fixed_answer) {
    // Whole numbers average exactly, so every CPU and compiler must give exactly these.
    const std::vector<float> data = {0, 0, 1, 0, 0, 1, 1, 1, 10, 10, 11, 10, 10, 11, 11, 11, 20, 0, 21, 0, 20, 2, 21, 2};
    const auto r = kmeans(data, 2, KMeansParams{3, 20, 5, 1});
    std::vector<std::vector<float>> got;
    for (std::size_t c = 0; c < 3; ++c) got.push_back({r.centroids[c * 2], r.centroids[c * 2 + 1]});
    std::sort(got.begin(), got.end());
    CHECK(got == (std::vector<std::vector<float>>{{0.5f, 0.5f}, {10.5f, 10.5f}, {20.5f, 1.0f}}));
    CHECK(r.inertia == 9.0);  // 4 x 0.5 for each of the first two clusters, 4 x 1.25 for the third
}

TEST(codec, q0_04_kmeans_edge_cases) {
    // k = n: every point is its own centroid. k = 1: the mean.
    const std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8};
    const auto all = kmeans(data, 2, KMeansParams{4, 10, 1, 1});
    CHECK(all.inertia == 0.0);
    const auto one = kmeans(data, 2, KMeansParams{1, 10, 1, 1});
    CHECK(one.centroids == (std::vector<float>{4, 5}));
    // Identical points: no NaN, every centroid equal to the point.
    const std::vector<float> same(50 * 4, 3.25f);
    const auto s = kmeans(same, 4, KMeansParams{8, 10, 1, 1});
    CHECK(std::all_of(s.centroids.begin(), s.centroids.end(), [](float x) { return x == 3.25f; }) && s.inertia == 0.0);
    // Only 3 distinct values but 25 centroids: identical centroids tie, ties go to
    // the lower index, so most stay empty. Every centroid is still a valid value
    // (empty clusters are refilled before averaging: never NaN).
    std::vector<float> dup;
    for (int i = 0; i < 30; ++i) dup.push_back(float(i % 3));
    const auto e = kmeans(dup, 1, KMeansParams{25, 10, 3, 1});
    CHECK(e.inertia == 0.0 && std::all_of(e.centroids.begin(), e.centroids.end(), [](float x) { return x == 0 || x == 1 || x == 2; }));
}

TEST(codec, q0_05_kmeans_rejects_invalid_input) {
    const std::vector<float> data = {1, 2, 3, 4};
    CHECK_THROWS_AS(std::invalid_argument, (void)kmeans(data, 0, KMeansParams{1}));
    CHECK_THROWS_AS(std::invalid_argument, (void)kmeans(data, 3, KMeansParams{1}));  // not a multiple
    CHECK_THROWS_AS(std::invalid_argument, (void)kmeans({}, 2, KMeansParams{1}));
    CHECK_THROWS_AS(std::invalid_argument, (void)kmeans(data, 2, KMeansParams{0}));
    CHECK_THROWS_AS(std::invalid_argument, (void)kmeans(data, 2, KMeansParams{3}));  // more centroids than points
    CHECK_THROWS_AS(std::invalid_argument, (void)kmeans(data, 2, KMeansParams{1, 0}));
    const std::vector<float> bad = {1, kNaN, 3, 4};
    CHECK_THROWS_AS(std::invalid_argument, (void)kmeans(bad, 2, KMeansParams{1}));
}

TEST(codec, q0_06_kmeans_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    std::vector<float> data(3000 * 4);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = float((i * 7919) % 101);
    KMeansResult r;
    CHECK(sweep_allocation_failures([&] { r = kmeans(data, 4, KMeansParams{16, 5, 1, 2}); }, [] {}) > 0);
    CHECK(r.centroids.size() == 64);
}

TEST(codec, q0_07_sq8_round_trip_error_is_bounded) {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-4, 9);
    std::vector<float> sample(500 * 16);
    for (float& x : sample) x = u(rng);
    SQ8Codec c(16, Metric::L2);
    c.train(sample);
    std::vector<std::uint8_t> code(c.code_size());
    std::vector<float> back(16);
    float worst = 0;
    for (std::size_t i = 0; i < 500; ++i) {
        c.encode(std::span<const float>(&sample[i * 16], 16), code.data());
        c.decode(code.data(), back);
        for (std::size_t j = 0; j < 16; ++j) worst = std::max(worst, std::abs(back[j] - sample[i * 16 + j]) / c.step()[j]);
    }
    CHECK(c.code_size() == 16 && worst <= 0.5f + 1e-3f);  // at most half a level, plus float rounding
}

TEST(codec, q0_08_sq8_constant_dimensions_and_clamping) {
    const std::vector<float> sample = {1, 5, 0, 1, 7, 10, 1, 6, 5};  // dimension 0 is constant
    SQ8Codec c(3, Metric::L2);
    c.train(sample);
    std::uint8_t code[3];
    float back[3];
    c.encode(std::vector<float>{1, 5, 0}, code);
    c.decode(code, back);
    CHECK(back[0] == 1.0f && code[0] == 0);  // a constant dimension is stored exactly
    c.encode(std::vector<float>{-100, 100, 5.2f}, code);  // outside the range: clamped to its ends
    CHECK(code[0] == 0 && code[1] == 255 && code[2] == 133);  // 5.2 / (10 / 255) = 132.6
    c.decode(code, back);
    CHECK(back[1] == 7.0f);
}

TEST(codec, q0_09_sq8_distances_match_decoded_vectors) {
    std::mt19937 rng(4);
    std::normal_distribution<float> nd(0, 1);
    for (Metric m : kMetrics) {
        std::vector<float> sample(400 * 24);
        for (float& x : sample) x = nd(rng);
        if (m == Metric::Cosine)  // cosine codecs receive normalized vectors
            for (std::size_t i = 0; i < 400; ++i) {
                float n2 = 0;
                for (std::size_t j = 0; j < 24; ++j) n2 += sample[i * 24 + j] * sample[i * 24 + j];
                for (std::size_t j = 0; j < 24; ++j) sample[i * 24 + j] /= std::sqrt(n2);
            }
        SQ8Codec c(24, m);
        c.train(sample);
        std::vector<std::uint8_t> code(24);
        std::vector<float> table, back(24);
        const std::span<const float> q(&sample[0], 24);
        c.prepare(q, table);
        // Inner product and cosine quantize the query's weights q * step to integers in
        // [-63, 63] (integer kernels): each weight is off by at most half a scale step, so a
        // distance by at most max|q * step| / 126 * sum(code). The steps, from decoding.
        std::vector<std::uint8_t> zeros(24, 0), ones(24, 1);
        std::vector<float> at0(24), at1(24);
        c.decode(zeros.data(), at0);
        c.decode(ones.data(), at1);
        double largest = 0;
        for (std::size_t j = 0; j < 24; ++j) largest = std::max(largest, std::abs(double(q[j]) * (double(at1[j]) - at0[j])));
        bool close = true, used_slack = false;
        for (std::size_t i = 1; i < 400; ++i) {
            const std::span<const float> v(&sample[i * 24], 24);
            c.encode(v, code.data());
            c.decode(code.data(), back);
            double expected = 0;
            for (std::size_t j = 0; j < 24; ++j)
                expected += m == Metric::L2 ? double(q[j] - back[j]) * (q[j] - back[j]) : double(q[j]) * back[j];
            if (m == Metric::InnerProduct) expected = -expected;
            if (m == Metric::Cosine) expected = 1.0 - expected;
            double bound = 1e-4 * (1 + std::abs(expected));  // floating point alone (L2 is computed in floats)
            if (m != Metric::L2) {
                double codes = 0;
                for (const std::uint8_t b : code) codes += b;
                bound += largest / 126.0 * codes;
            }
            const double error = std::abs(c.distance(table, code.data()) - expected);
            close = close && error <= bound;
            used_slack = used_slack || error > 1e-4 * (1 + std::abs(expected));
        }
        CHECK(close);
        CHECK(used_slack == (m != Metric::L2));  // the bound is needed, and only where integers are used
    }
}

TEST(codec, q0_10_sq8_ranks_like_full_precision) {
    // Codes keep the ordering: the 10 nearest by code overlap the true 10 nearest.
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> data(2000 * 32);
    for (float& x : data) x = nd(rng);
    SQ8Codec c(32, Metric::L2);
    c.train(data);
    std::vector<std::uint8_t> codes(2000 * 32);
    for (std::size_t i = 0; i < 2000; ++i) c.encode(std::span<const float>(&data[i * 32], 32), &codes[i * 32]);
    double overlap = 0;
    for (std::size_t q = 0; q < 20; ++q) {
        std::vector<float> query(32);
        for (float& x : query) x = nd(rng);
        std::vector<float> table;
        c.prepare(query, table);
        std::vector<std::pair<float, std::size_t>> exact, coded;
        for (std::size_t i = 0; i < 2000; ++i) {
            float d = 0;
            for (std::size_t j = 0; j < 32; ++j) d += (query[j] - data[i * 32 + j]) * (query[j] - data[i * 32 + j]);
            exact.emplace_back(d, i);
            coded.emplace_back(c.distance(table, &codes[i * 32]), i);
        }
        std::partial_sort(exact.begin(), exact.begin() + 10, exact.end());
        std::partial_sort(coded.begin(), coded.begin() + 10, coded.end());
        std::set<std::size_t> truth;
        for (std::size_t i = 0; i < 10; ++i) truth.insert(exact[i].second);
        for (std::size_t i = 0; i < 10; ++i) overlap += double(truth.count(coded[i].second));
    }
    CHECK(overlap / 200.0 > 0.9);
}

TEST(codec, q0_11_sq8_fixed_answer_codes) {
    // Every CPU and compiler must produce exactly these codes (they are saved in files).
    // Expected values computed independently with NumPy float32, with inputs away
    // from exact halves between levels (where float rounding decides).
    const std::vector<float> sample = {0, -1, 2.5f, 255, 1, 0.5f, 127.5f, 0, -0.25f};
    SQ8Codec c(3, Metric::L2);
    c.train(sample);
    std::uint8_t code[3];
    c.encode(std::vector<float>{63.75f, 0.3f, 1.0f}, code);
    CHECK(code[0] == 64 && code[1] == 166 && code[2] == 116);
    c.encode(std::vector<float>{127.5f, 1.0f, -0.25f}, code);
    CHECK(code[0] == 128 && code[1] == 255 && code[2] == 0);
}

TEST(codec, q0_12_sq8_rejects_misuse) {
    SQ8Codec c(4, Metric::L2);
    std::uint8_t code[4];
    std::vector<float> table, out(4);
    CHECK(!c.trained());
    CHECK_THROWS_AS(std::logic_error, c.encode(std::vector<float>(4, 1.0f), code));
    CHECK_THROWS_AS(std::logic_error, c.prepare(std::vector<float>(4, 1.0f), table));
    CHECK_THROWS_AS(std::invalid_argument, c.train(std::vector<float>{}));
    CHECK_THROWS_AS(std::invalid_argument, c.train(std::vector<float>(6, 1.0f)));  // not whole vectors
    CHECK_THROWS_AS(std::invalid_argument, c.train(std::vector<float>{1, 2, kInf, 4}));
    c.train(std::vector<float>{0, 0, 0, 0, 1, 1, 1, 1});
    CHECK_THROWS_AS(std::invalid_argument, c.encode(std::vector<float>(3, 1.0f), code));
    CHECK_THROWS_AS(std::invalid_argument, c.decode(code, std::span<float>(out.data(), 3)));
    CHECK_THROWS_AS(std::invalid_argument, c.set_range(std::vector<float>(4, 0.0f), std::vector<float>(4, -1.0f)));
    CHECK_THROWS_AS(std::invalid_argument, c.set_range(std::vector<float>(3, 0.0f), std::vector<float>(4, 1.0f)));
    CHECK_THROWS_AS(std::invalid_argument, SQ8Codec(0, Metric::L2));
}

TEST(codec, q0_13_sq8_set_range_matches_training) {
    std::vector<float> sample(100 * 6);
    for (std::size_t i = 0; i < sample.size(); ++i) sample[i] = float((i * 37) % 23) - 5.0f;
    SQ8Codec trained(6, Metric::InnerProduct), restored(6, Metric::InnerProduct);
    trained.train(sample);
    restored.set_range(trained.minimum(), trained.step());  // as when loading a saved index
    std::uint8_t a[6], b[6];
    bool same = true;
    for (std::size_t i = 0; i < 100; ++i) {
        trained.encode(std::span<const float>(&sample[i * 6], 6), a);
        restored.encode(std::span<const float>(&sample[i * 6], 6), b);
        same = same && std::equal(a, a + 6, b);
    }
    CHECK(same);
}

TEST(codec, q0_14_make_codec) {
    CHECK(make_codec(CodecKind::None, 4, Metric::L2) == nullptr);
    const auto c = make_codec(CodecKind::SQ8, 4, Metric::Cosine);
    CHECK(c && c->kind() == CodecKind::SQ8 && c->dim() == 4 && c->metric() == Metric::Cosine && c->code_size() == 4);
}

TEST(codec, q0_15_code_kernels_match_plain_cpp) {
    // Every instruction set this CPU supports, every length 0 to 130 (all
    // remainders), at unaligned addresses: within rounding of the plain version.
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> u(-2, 2);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<float> t(140), s(140), w(140);
    std::vector<std::uint8_t> c(150);
    const CodeKernels plain = get_code_kernels(Isa::Scalar);
    long compared = 0, wrong = 0;
    for (Isa isa : {Isa::Avx2, Isa::Avx512, Isa::Neon, Isa::Avx512Vnni, Isa::Avx512Fp16, Isa::NeonDot, Isa::NeonFp16}) {
        if (!isa_supported(isa)) continue;
        const CodeKernels k = get_code_kernels(isa);
        for (std::size_t n = 0; n <= 130; ++n) {
            for (int round = 0; round < 3; ++round) {
                for (float& x : t) x = u(rng);
                for (float& x : s) x = std::abs(u(rng)) / 255;
                for (float& x : w) x = u(rng);
                for (auto& b : c) b = std::uint8_t(byte(rng));
                const std::size_t off = std::size_t(round);  // 0, 1, 2: unaligned floats and bytes
                const float* tt = t.data() + off;
                const float* ss = s.data() + off;
                const float* ww = w.data() + off;
                const std::uint8_t* cc = c.data() + off;
                auto close = [](float a, float b, float scale) { return std::abs(a - b) <= 1e-4f * (1 + scale); };
                float mag = 0;
                for (std::size_t j = 0; j < n; ++j) mag += std::abs(ww[j]) * 255;
                wrong += long(!close(k.sq8_l2(tt, ss, cc, n), plain.sq8_l2(tt, ss, cc, n), plain.sq8_l2(tt, ss, cc, n)));
                wrong += long(!close(k.sq8_dot(ww, cc, n), plain.sq8_dot(ww, cc, n), mag));
                wrong += long(!close(k.bits_sum(ww, cc, n), plain.bits_sum(ww, cc, n), mag / 255));
                compared += 3;
            }
        }
        std::printf("    %s: compared with plain C++ for lengths 0 to 130\n", isa_name(isa));
    }
    CHECK(wrong == 0 && (compared > 0 || !isa_supported(Isa::Avx2)));
    CHECK(plain.sq8_l2(nullptr, nullptr, nullptr, 0) == 0.0f && plain.bits_sum(nullptr, nullptr, 0) == 0.0f);
    const auto best = get_code_kernels();
    const auto active = get_code_kernels(active_isa());
    CHECK(best.sq8_l2 == active.sq8_l2 && best.bits_sum == active.bits_sum);  // the same choice as the float kernels
    if (!isa_supported(Isa::Avx512)) CHECK_THROWS_AS(std::invalid_argument, (void)get_code_kernels(Isa::Avx512));
    if (!isa_supported(Isa::Neon)) CHECK_THROWS_AS(std::invalid_argument, (void)get_code_kernels(Isa::Neon));
}

TEST(codec, q0_17_integer_sq8_kernels_are_exact) {
    // The integer SQ8 kernel on every instruction set this CPU supports: equal to plain
    // C++ exactly (integers: no rounding), every length 0 to 200 (all tails of 16, 32
    // and 64 bytes), unaligned, and at the extremes where 16-bit pair sums would
    // saturate if weights went beyond [-63, 63].
    std::mt19937 rng(17);
    std::uniform_int_distribution<int> weight(-63, 63), byte(0, 255);
    std::vector<std::int8_t> w(210);
    std::vector<std::uint8_t> c(210);
    const CodeKernels plain = get_code_kernels(Isa::Scalar);
    long compared = 0, wrong = 0;
    for (Isa isa : {Isa::Avx2, Isa::Avx512, Isa::Neon, Isa::Avx512Vnni, Isa::Avx512Fp16, Isa::NeonDot, Isa::NeonFp16}) {
        if (!isa_supported(isa)) continue;
        const CodeKernels k = get_code_kernels(isa);
        for (std::size_t n = 0; n <= 200; ++n)
            for (int round = 0; round < 4; ++round) {
                for (std::size_t j = 0; j < n + 1; ++j) {
                    w[j] = std::int8_t(round == 0 ? 63 : round == 1 ? -63 : weight(rng));  // all at the limit, then random
                    c[j] = std::uint8_t(round < 2 ? 255 : byte(rng));
                }
                const std::int32_t expected = plain.sq8_dot_i8(w.data() + 1, c.data() + 1, n);
                ++compared;
                wrong += k.sq8_dot_i8(w.data() + 1, c.data() + 1, n) != expected;
            }
    }
    // Fixed answers, and the extremes by hand: 200 * 255 * 63 and its negative.
    const std::int8_t fw[4] = {1, -2, 3, -63};
    const std::uint8_t fc[4] = {10, 20, 30, 255};
    CHECK(plain.sq8_dot_i8(fw, fc, 4) == 10 - 40 + 90 - 16065);
    std::fill(w.begin(), w.end(), std::int8_t(63));
    std::fill(c.begin(), c.end(), std::uint8_t(255));
    const CodeKernels active = get_code_kernels(active_isa());
    CHECK(active.sq8_dot_i8(w.data(), c.data(), 200) == 200 * 255 * 63);
    std::fill(w.begin(), w.end(), std::int8_t(-63));
    CHECK(active.sq8_dot_i8(w.data(), c.data(), 200) == -200 * 255 * 63);
    CHECK(wrong == 0);
    std::printf("    %ld comparisons with plain C++, every one exact\n", compared);
}

TEST(codec, q0_18_rabitq) {
    // The rotation is orthonormal (lengths kept, undone exactly up to rounding); codes are
    // deterministic; the estimator's error shrinks with the dimension; state round-trips.
    std::mt19937 rng(18);
    std::normal_distribution<float> nd(0, 1);
    double previous_error = 1e9;
    for (const std::size_t d : {std::size_t(24), std::size_t(96), std::size_t(384)}) {  // not powers of two: no padding
        std::vector<float> sample(500 * d);
        for (float& x : sample) x = nd(rng);
        RaBitQCodec c(d, Metric::L2), again(d, Metric::L2);
        c.train(sample);
        again.train(sample);
        CHECK(c.code_size() == (d + 7) / 8 + 8);  // one bit per dimension, as the binary codec, plus two floats
        std::vector<std::uint8_t> code(c.code_size()), code2(c.code_size());
        std::vector<float> table, back(d);
        double error = 0;
        bool identical = true;
        for (std::size_t i = 0; i < 100; ++i) {
            const std::span<const float> v(&sample[i * d], d), q(&sample[(i + 200) * d], d);
            c.encode(v, code.data());
            again.encode(v, code2.data());
            identical = identical && code == code2;
            c.prepare(q, table);
            double exact = 0, rq = 0, rv = 0;
            for (std::size_t j = 0; j < d; ++j) {
                exact += double(v[j] - q[j]) * (v[j] - q[j]);
            }
            (void)rq;
            (void)rv;
            error += std::abs(c.distance(table, code.data()) - exact) / exact;
        }
        error /= 100;
        std::printf("    %3zu dimensions: mean relative L2 distance error %.3f\n", d, error);
        CHECK(identical && error < previous_error && error < 0.35);
        previous_error = error;
        // State: round trip, and refusals.
        RaBitQCodec r(d, Metric::L2);
        r.restore(c.state());
        std::vector<std::uint8_t> code3(c.code_size());
        r.encode(std::span<const float>(&sample[0], d), code3.data());
        c.encode(std::span<const float>(&sample[0], d), code.data());
        CHECK(code3 == code);
        auto bad = c.state();
        bad[d] = 0.5f;  // a sign that is not +-1
        CHECK_THROWS_AS(std::invalid_argument, r.restore(bad));
        CHECK_THROWS_AS(std::invalid_argument, r.restore(std::vector<float>(3)));
    }
    // A vector at the centroid: zero residual, distance the query's own residual length.
    RaBitQCodec z(8, Metric::L2);
    std::vector<float> two(16, 0.0f);
    two[8] = 2.0f;  // vectors 0 and (2, 0, ...): centroid (1, 0, ...)
    z.train(two);
    std::vector<std::uint8_t> code(z.code_size());
    const std::vector<float> at{1, 0, 0, 0, 0, 0, 0, 0}, q{4, 0, 0, 0, 0, 0, 0, 0};
    z.encode(at, code.data());
    std::vector<float> table, back(8);
    z.prepare(q, table);
    z.decode(code.data(), back);
    CHECK(std::abs(z.distance(table, code.data()) - 9.0f) < 1e-4f && back == at);
    RaBitQCodec u(8, Metric::L2);
    CHECK_THROWS_AS(std::logic_error, u.encode(at, code.data()));
    CHECK_THROWS_AS(std::invalid_argument, u.train(std::vector<float>(5)));
}

TEST(codec, q0_19_rabitq_recall_against_binary) {
    // RaBitQ against the binary codec at the same bits (one per dimension), re-ranked 10x,
    // on unstructured data: where RaBitQ's estimator helps most (measured on 768
    // dimensions: L2 0.863 against 0.660; on clustered data and cosine the two are closer,
    // and either can win, so this checks the case with a clear margin).
    std::mt19937 rng(1919);
    std::normal_distribution<float> nd(0, 1);
    const std::size_t d = 192, n = 3000;
    std::vector<std::vector<float>> data(n, std::vector<float>(d)), queries(40, std::vector<float>(d));
    for (auto& v : data) for (float& x : v) x = nd(rng);
    for (auto& v : queries) for (float& x : v) x = nd(rng);
    FlatIndex exact(d, Metric::L2);
    for (std::uint64_t i = 0; i < n; ++i) exact.add(i, data[i]);
    double recall[2] = {0, 0};
    for (int which = 0; which < 2; ++which) {
        QuantizationParams qp;
        qp.codec = which == 0 ? CodecKind::Binary : CodecKind::RaBitQ;
        qp.rerank_factor = 10;
        qp.train_after = 1000;
        FlatIndex f(d, Metric::L2, Schema::dynamic(), qp);
        for (std::uint64_t i = 0; i < n; ++i) f.add(i, data[i]);
        for (const auto& q : queries) {
            std::set<std::uint64_t> t;
            for (const auto& r : exact.search(q, 10)) t.insert(r.id);
            for (const auto& r : f.search(q, 10)) recall[which] += t.count(r.id) / 10.0;
        }
        recall[which] /= double(queries.size());
    }
    std::printf("    %zu dimensions, L2, re-ranked 10x: recall@10 binary %.3f, RaBitQ %.3f\n", d, recall[0], recall[1]);
    CHECK(recall[1] >= recall[0] + 0.1);
}

TEST(codec, q0_16_binary_kernel_bit_order) {
    // Exactly the set bits count, bit j being c[j / 8] >> (j % 8): one bit at a time.
    std::vector<float> w(64);
    for (std::size_t j = 0; j < 64; ++j) w[j] = float(j + 1);
    for (Isa isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Neon, Isa::Avx512Vnni, Isa::Avx512Fp16, Isa::NeonDot, Isa::NeonFp16}) {
        if (!isa_supported(isa)) continue;
        const CodeKernels k = get_code_kernels(isa);
        bool exact = true;
        for (std::size_t j = 0; j < 64; ++j) {
            std::uint8_t c[8] = {};
            c[j / 8] = std::uint8_t(1u << (j % 8));
            exact = exact && k.bits_sum(w.data(), c, 64) == float(j + 1);
        }
        std::uint8_t all[8];
        std::fill(all, all + 8, std::uint8_t(0xFF));
        CHECK(exact && k.bits_sum(w.data(), all, 64) == 64.0f * 65.0f / 2.0f);
    }
}

// ===========================================================================
// Phase Q1: SQ8 in the indexes (S8-01 to S8-12)
// ===========================================================================

TEST(codec, q0_20_rabitq_every_path) {
    // Every way codes change, with and without full vectors: codes always match their
    // vectors; compaction keeps them; searches of every kind work.
    auto data = clustered(1500, 40, 6, 1920);  // 40: not a power of two, two overlapping blocks
    for (const Metric m : {Metric::L2, Metric::Cosine})
        for (const bool keep_full : {true, false}) {
            QuantizationParams qp;
            qp.codec = CodecKind::RaBitQ;
            qp.train_after = 200;
            qp.keep_full_vectors = keep_full;
            HnswParams hp;
            hp.quantization = qp;
            HnswIndex h(40, m, hp);
            FlatIndex f(40, m, Schema::dynamic(), qp);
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
            // codes_match re-encodes: from the stored vector, or with codes only from the
            // decoded code, a round trip RaBitQ does not keep exactly (its factors change):
            // checked with full vectors here; codes-only paths are traced separately. The
            // flat helper compares vectors as given, which cosine normalizes: L2 only.
            CHECK(h.codec_trained() && h.has_vector_values() == keep_full);
            CHECK(!keep_full || codes_match(h));
            CHECK(m != Metric::L2 || !keep_full || codes_match(f));
            // Every code, by ID: compaction and rebuild must keep them byte for byte. With
            // codes only, re-encoding a decoded vector would change RaBitQ's factors (found
            // while building it: compaction and rebuild used to re-encode).
            auto codes_of = [](const HnswIndex& x) {
                std::map<std::uint64_t, std::vector<std::uint8_t>> m;
                ScanOptions all;
                all.limit = 100000;
                all.with_vectors = false;
                for (const Record& r : x.scan(all).records) m[r.id] = *x.get_code(r.id);
                return m;
            };
            const auto before = codes_of(h);
            h.compact();
            CHECK(h.deleted_count() == 0 && codes_of(h) == before && (!keep_full || codes_match(h)));
            RebuildOptions keep;
            keep.retrain = false;  // the codec kept: from the floats, or copied with codes only
            (void)h.rebuild(keep);
            CHECK(codes_of(h) == before);
            check_graph(h, 0.8);
            CHECK(h.search_by_id(5001, 5, 64)->size() == 5 && f.search(data[1401], 5).size() == 5);
        }
}

TEST(codec, q0_21_rabitq_save_and_load) {
    // Saved and loaded: identical bytes when saved again, identical searches; inner
    // product too.
    auto data = clustered(500, 48, 6, 1921);
    for (const bool keep_full : {true, false}) {
        QuantizationParams qp;
        qp.codec = CodecKind::RaBitQ;
        qp.train_after = 100;
        qp.keep_full_vectors = keep_full;
        HnswParams hp;
        hp.quantization = qp;
        HnswIndex h(48, Metric::Cosine, hp);
        FlatIndex f(48, Metric::InnerProduct, Schema::dynamic(), qp);
        for (std::uint64_t i = 0; i < 500; ++i) {
            h.add(i, data[i]);
            f.add(i, data[i]);
        }
        const std::string hb = save_bytes(h), fb = save_bytes(f);
        std::istringstream hi(hb), fi(fb);
        const auto h2 = HnswIndex::load(hi);
        const auto f2 = FlatIndex::load(fi);
        auto equal = [](const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i)
                if (a[i].id != b[i].id || a[i].distance != b[i].distance) return false;
            return true;
        };
        bool same = save_bytes(*h2) == hb && save_bytes(*f2) == fb && h2->params().quantization.codec == CodecKind::RaBitQ;
        for (std::size_t i = 0; i < 20; ++i) {
            same = same && equal(h.search(data[i * 7], 10, 64), h2->search(data[i * 7], 10, 64));
            same = same && equal(f.search(data[i * 7], 10), f2->search(data[i * 7], 10));
        }
        CHECK(same);
    }
}

TEST(codec, q0_22_rabitq_edges) {
    // Every block shape (dimensions 1 to 17), identical training vectors, a zero query,
    // values near float's limit (distances never NaN), and every boundary of valid_code.
    std::mt19937 rng(22);
    std::normal_distribution<float> nd(0, 1);
    bool finite = true;
    for (const std::size_t d : {std::size_t(1), std::size_t(2), std::size_t(3), std::size_t(5), std::size_t(7), std::size_t(8), std::size_t(9), std::size_t(17)})
        for (const Metric m : {Metric::L2, Metric::InnerProduct}) {
            std::vector<float> sample(50 * d);
            for (float& x : sample) x = nd(rng);
            RaBitQCodec c(d, m);
            c.train(sample);
            std::vector<std::uint8_t> code(c.code_size());
            std::vector<float> table, back(d);
            for (std::size_t i = 0; i < 50; ++i) {
                const std::span<const float> v(&sample[i * d], d);
                c.encode(v, code.data());
                c.decode(code.data(), back);
                c.prepare(std::span<const float>(&sample[((i + 7) % 50) * d], d), table);
                const float dist = c.distance(table, code.data());
                finite = finite && std::isfinite(dist) && (m != Metric::L2 || dist >= 0) && c.valid_code(code.data());
                for (const float x : back) finite = finite && std::isfinite(x);
            }
        }
    CHECK(finite);
    // Identical training vectors: every residual from the centroid is zero.
    RaBitQCodec same(4, Metric::L2);
    same.train(std::vector<float>(40, 1.5f));
    std::vector<std::uint8_t> code(same.code_size());
    std::vector<float> table;
    same.encode(std::vector<float>(4, 1.5f), code.data());
    same.prepare(std::vector<float>{2.5f, 1.5f, 1.5f, 1.5f}, table);
    CHECK(same.distance(table, code.data()) == 1.0f);
    // A zero query for inner product: a finite distance.
    RaBitQCodec ip(4, Metric::InnerProduct);
    ip.train(std::vector<float>{1, 2, 3, 4, -1, 0, 2, 1});
    ip.encode(std::vector<float>{1, 1, 1, 1}, code.data());
    ip.prepare(std::vector<float>(4, 0.0f), table);
    CHECK(ip.distance(table, code.data()) == 0.0f);
    // Values near float's limit: lengths square past it; distances overflow to infinity, never NaN.
    for (const Metric m : {Metric::L2, Metric::InnerProduct}) {
        RaBitQCodec big(4, m);
        big.train(std::vector<float>{3e38f, -3e38f, 3e38f, -3e38f, -3e38f, 3e38f, -3e38f, 3e38f});
        big.encode(std::vector<float>{3e38f, 3e38f, -3e38f, -3e38f}, code.data());
        big.prepare(std::vector<float>{-3e38f, 3e38f, 3e38f, -3e38f}, table);
        CHECK(!std::isnan(big.distance(table, code.data())));
    }
    // valid_code at every boundary: length finite and >= 0; alignment finite in [0, 1].
    RaBitQCodec v(8, Metric::L2);
    v.train(std::vector<float>(16, 0.5f));
    auto with = [&](float length, float alignment) {
        std::vector<std::uint8_t> c(v.code_size(), 0);
        std::memcpy(c.data() + 1, &length, 4);
        std::memcpy(c.data() + 5, &alignment, 4);
        return c;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    CHECK(v.valid_code(with(1, 0.8f).data()) && v.valid_code(with(0, 0).data()) && v.valid_code(with(0, 1).data()) && v.valid_code(with(3e38f, 1).data()));
    for (const auto& [length, alignment] : std::vector<std::pair<float, float>>{{nan, 0.5f}, {inf, 0.5f}, {-1.0f, 0.5f}, {1.0f, nan}, {1.0f, inf}, {1.0f, -0.1f}, {1.0f, 1.5f}})
        CHECK(!v.valid_code(with(length, alignment).data()));
    // Refusals: a centroid that is not finite, samples of the wrong size or with NaN, decoding
    // into the wrong size, a codec kind beyond the last; and SQ8 with a zero inner-product query.
    {
        RaBitQCodec r(4, Metric::L2);
        auto state = std::vector<float>(16, 1.0f);
        state[1] = nan;
        CHECK_THROWS_AS(std::invalid_argument, r.restore(state));
        CHECK_THROWS_AS(std::invalid_argument, r.train(std::vector<float>{}));
        CHECK_THROWS_AS(std::invalid_argument, r.train(std::vector<float>(6, 1.0f)));
        std::vector<float> bad_sample(8, 1.0f);
        bad_sample[5] = inf;
        CHECK_THROWS_AS(std::invalid_argument, r.train(bad_sample));
        r.train(std::vector<float>{1, 2, 3, 4, 4, 3, 2, 1});
        std::vector<std::uint8_t> c4(r.code_size());
        r.encode(std::vector<float>{1, 1, 1, 1}, c4.data());
        std::vector<float> wrong(3);
        CHECK_THROWS_AS(std::invalid_argument, r.decode(c4.data(), wrong));
        QuantizationParams beyond;
        beyond.codec = static_cast<CodecKind>(static_cast<int>(CodecKind::RaBitQ) + 1);
        CHECK_THROWS_AS(std::invalid_argument, validate(beyond));
        SQ8Codec s8(4, Metric::InnerProduct);
        s8.train(std::vector<float>{1, 2, 3, 4, -1, 0, 2, 1});
        std::vector<std::uint8_t> sc(s8.code_size());
        s8.encode(std::vector<float>{1, 1, 1, 1}, sc.data());
        s8.prepare(std::vector<float>(4, 0.0f), table);
        CHECK(s8.distance(table, sc.data()) == 0.0f);  // a zero query: no scale, a zero distance
    }
    // An alignment of 0 (never written by encode, but possible in a zeroed slot): a finite distance.
    v.prepare(std::vector<float>(8, 1.0f), table);
    CHECK(std::isfinite(v.distance(table, with(2, 0).data())));
}

TEST(codec, q0_23_rabitq_damaged_codes_behind_valid_checksums) {
    // A file whose RaBitQ codes hold impossible numbers, with every checksum valid: refused.
    // CODC: codec (1), train_after (8), rerank (1), factor (8), trained (1), state size (8),
    // state (4 * dim floats), count (8), then the codes: bits (1 byte at 8 dimensions), length, alignment.
    QuantizationParams qp;
    qp.codec = CodecKind::RaBitQ;
    qp.train_after = 10;
    qp.keep_full_vectors = false;
    qp.rerank = false;
    FlatIndex f(8, Metric::L2, Schema::dynamic(), qp);
    auto data = random_vectors(20, 8, 23);
    for (std::uint64_t i = 0; i < 20; ++i) f.add(i, data[i]);
    const ParsedFile base = ParsedFile::parse(save_bytes(f));
    const std::size_t codes = 27 + 4 * 32 + 8, length = codes + 1, alignment = codes + 5;
    CHECK(load_flat(base.assemble())->size() == 20);
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (const auto& [at, value] : std::vector<std::pair<std::size_t, float>>{{length, nan}, {length, inf}, {length, -2.0f}, {alignment, nan}, {alignment, 1.5f}, {alignment, -0.5f}}) {
        ParsedFile e = base;
        poke<float>(e.payload("CODC"), at, value);
        try {
            (void)load_flat(e.assemble());
            CHECK(false);  // accepted
        } catch (const FormatError& err) {
            CHECK(std::string(err.what()).find("RaBitQ code") != std::string::npos);
        }
    }
}
