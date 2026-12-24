/**
 * @file test_metrics.cpp
 * @brief Tests of the group "metrics": L1 and Hamming, and the kernels that newer
 *        instruction sets add (run: test_comprehensive --group metrics).
 */
#include "helpers.h"

namespace {

const Isa kAllIsas[] = {Isa::Scalar,     Isa::Avx2,       Isa::Avx512,  Isa::Neon,
                        Isa::Avx512Vnni, Isa::Avx512Fp16, Isa::NeonDot, Isa::NeonFp16};

/// `count` binary vectors around `clusters` random centres: each bit of a centre flipped
/// with probability 0.1.
Vectors binary_vectors(std::size_t count, std::size_t dim, std::size_t clusters, unsigned seed) {
    std::mt19937 rng(seed);
    Vectors centres(clusters, std::vector<float>(dim));
    for (auto& c : centres)
        for (float& x : c) x = float(rng() & 1u);
    Vectors out(count, std::vector<float>(dim));
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j < dim; ++j) out[i][j] = rng() % 10 == 0 ? 1.0f - centres[i % clusters][j] : centres[i % clusters][j];
    return out;
}

double plain(Metric m, const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0;
    for (std::size_t j = 0; j < a.size(); ++j) sum += m == Metric::Hamming ? double(a[j] != b[j]) : std::fabs(double(a[j]) - double(b[j]));
    return sum;
}

/// The k smallest distances from `q`, computed one value at a time.
std::vector<double> plain_nearest(Metric m, const Vectors& data, const std::vector<float>& q, std::size_t k) {
    std::vector<double> d;
    for (const auto& v : data) d.push_back(plain(m, q, v));
    std::sort(d.begin(), d.end());
    d.resize(std::min(k, d.size()));
    return d;
}

}  // namespace

// --------------------------------------------------------------------------- kernels

TEST(metrics, mt01_l1_kernels_match_double_precision) {
    std::mt19937 rng(9101);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (const Isa isa : kAllIsas) {
        const DistanceFn fn = get_distance(Metric::L1, isa);
        CHECK((fn != nullptr) == isa_supported(isa));
        if (!fn) continue;
        bool close = true;
        for (const std::size_t n : {0, 16, 32, 48, 64, 80, 112, 128, 240, 768, 1536}) {
            std::vector<float> a(n), b(n);
            for (std::size_t j = 0; j < n; ++j) a[j] = dist(rng), b[j] = dist(rng);
            const double want = plain(Metric::L1, a, b);
            close = close && std::fabs(fn(a.data(), b.data(), n) - want) <= 1e-5 * want && fn(a.data(), a.data(), n) == 0.0f &&
                    fn(a.data(), b.data(), n) == fn(b.data(), a.data(), n);
        }
        CHECK(close);
        std::vector<float> big(16, 0.0f), small(16, 0.0f);
        big[3] = 3e38f;
        small[3] = -3e38f;
        CHECK(std::isinf(fn(big.data(), small.data(), 16)));
        big[3] = kNaN;
        CHECK(std::isnan(fn(big.data(), small.data(), 16)));
    }
}

TEST(metrics, mt02_hamming_kernels_count_every_bit) {
    std::mt19937 rng(9102);
    for (const Isa isa : kAllIsas) {
        const DistanceFn fn = get_distance(Metric::Hamming, isa);
        CHECK((fn != nullptr) == isa_supported(isa));
        if (!fn) continue;
        bool exact = true;
        for (const std::size_t n : {0, 16, 32, 48, 64, 80, 1024, 16384}) {
            std::vector<std::uint32_t> a(n), b(n);  // any bits at all: the kernel does not read them as numbers
            std::vector<float> fa(n), fb(n);
            std::uint64_t want = 0;
            for (std::size_t j = 0; j < n; ++j) {
                a[j] = std::uint32_t(rng());
                b[j] = j % 3 == 0 ? ~a[j] : std::uint32_t(rng());  // every third: all 32 differ
                for (std::uint32_t x = a[j] ^ b[j]; x; x &= x - 1) ++want;
            }
            if (n) {
                std::memcpy(fa.data(), a.data(), 4 * n);
                std::memcpy(fb.data(), b.data(), 4 * n);
            }
            exact = exact && fn(fa.data(), fb.data(), n) == float(want) && fn(fa.data(), fa.data(), n) == 0.0f;
        }
        CHECK(exact);
    }
}

TEST(metrics, mt03_sq8_integer_kernels_agree_exactly) {
    std::mt19937 rng(9103);
    const CodeKernels ref = get_code_kernels(Isa::Scalar);
    for (const Isa isa : kAllIsas) {
        if (!isa_supported(isa)) {
            CHECK_THROWS_AS(std::invalid_argument, (void)get_code_kernels(isa));
            continue;
        }
        const CodeKernels k = get_code_kernels(isa);
        bool same = true;
        for (std::size_t n = 0; n < 600; n += (n < 140 ? 1 : 37)) {
            // Exactly n bytes each: the sanitizers catch a read past the end.
            std::vector<std::int8_t> w(n);
            std::vector<std::uint8_t> c(n);
            for (int extreme = 0; extreme < 3; ++extreme) {
                for (std::size_t j = 0; j < n; ++j) {
                    w[j] = std::int8_t(extreme == 1 ? 63 : extreme == 2 ? -63 : int(rng() % 127) - 63);
                    c[j] = std::uint8_t(extreme ? 255 : rng());
                }
                same = same && k.sq8_dot_i8(w.data(), c.data(), n) == ref.sq8_dot_i8(w.data(), c.data(), n);
            }
        }
        CHECK(same);
    }
}

TEST(metrics, mt04_float16_pairs) {
    std::mt19937 rng(9104);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    int checked = 0;
    for (const Isa isa : kAllIsas) {
        if (!isa_supported(isa)) continue;
        const CodeKernels k = get_code_kernels(isa);
        CHECK((k.f16_pair_l2 != nullptr) == (isa == Isa::Avx512Fp16 || isa == Isa::NeonFp16));
        CHECK((k.f16_pair_dot != nullptr) == (k.f16_pair_l2 != nullptr));
        if (!k.f16_pair_l2) continue;
        ++checked;
        bool close = true;
        // Scales: embeddings; values whose squares underflow float16; values whose sums, and
        // differences, overflow it.
        for (const float scale : {0.04f, 1.0f, 1e-4f, 1e-6f, 300.0f, 20000.0f})
            for (std::size_t n = 1; n < 900; n += (n < 140 ? 1 : 97)) {
                std::vector<std::uint16_t> a(n), b(n);  // exactly n: no read past the end
                double l2 = 0, dot = 0, size = 0;
                for (std::size_t j = 0; j < n; ++j) {
                    a[j] = float_to_f16(dist(rng) * scale);
                    b[j] = float_to_f16(dist(rng) * scale);
                    const double x = f16_to_float(a[j]), y = f16_to_float(b[j]);
                    l2 += (x - y) * (x - y);
                    dot += x * y;
                    size += std::fabs(x * y);
                }
                close = close && std::fabs(k.f16_pair_l2(a.data(), b.data(), n) - l2) <= 4e-3 * l2 + 1e-30;
                close = close && std::fabs(k.f16_pair_dot(a.data(), b.data(), n) - dot) <= 1e-2 * size + 1e-30;
            }
        CHECK(close);
        const std::vector<std::uint16_t> lo(40, 0xFBFF), hi(40, 0x7BFF);  // -65504 and 65504: the difference overflows float16
        const double want = 40 * 131008.0 * 131008.0;
        CHECK(std::fabs(k.f16_pair_l2(lo.data(), hi.data(), 40) - want) <= 1e-3 * want);
        CHECK(k.f16_pair_l2(lo.data(), lo.data(), 40) == 0.0f);
        CHECK(k.f16_pair_l2(lo.data(), hi.data(), 0) == 0.0f && k.f16_pair_dot(lo.data(), hi.data(), 0) == 0.0f);
    }
    std::printf("    %d instruction sets compute in float16\n", checked);
}

TEST(metrics, mt05_float16_graph_searches_report_the_usual_distances) {
    // Whatever arithmetic chose the candidates, the distances and their order are those of
    // the ordinary kernel, and recall does not suffer.
    auto data = clustered(3000, 96, 30, 9105);
    auto queries = clustered(60, 96, 30, 9106);
    for (const Metric m : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
        HnswParams p;
        p.quantization.codec = CodecKind::F16;
        p.quantization.keep_full_vectors = false;
        HnswIndex h(96, m, p);
        FlatIndex f(96, m, Schema::dynamic(), p.quantization);
        fill(h, f, data);
        CHECK(recall(h, f, queries, 10, 120) >= 0.97);
        bool same = true, ordered = true;
        for (const auto& q : queries) {
            std::map<std::uint64_t, float> exact;
            for (const auto& r : f.search(q, 3000)) exact[r.id] = r.distance;
            const auto found = h.search(q, 10, 100);
            for (std::size_t i = 0; i < found.size(); ++i) {
                same = same && found[i].distance == exact[found[i].id];
                ordered = ordered && (i == 0 || found[i - 1].distance <= found[i].distance);
            }
        }
        CHECK(same && ordered);
        // A query float16 cannot hold is compared the usual way.
        std::vector<float> huge(96, 0.0f);
        huge[0] = 1e6f;
        CHECK(h.search(huge, 5).size() == 5);
        check_results(h, h.search(huge, 5));
        // With a filter, on the ACORN and graph paths, and past a search's budget.
        SearchOptions o;
        o.predicate = [](std::uint64_t id) { return id % 7 == 0; };
        for (const Strategy s : {Strategy::ForceGraph, Strategy::ForceAcorn, Strategy::ForceExact, Strategy::Auto}) {
            o.strategy = s;
            const auto found = h.search(queries[0], 10, 64, o);
            check_results(h, found);
            CHECK(found.size() == 10 && std::all_of(found.begin(), found.end(), [](const auto& r) { return r.id % 7 == 0; }));
        }
    }
}

// --------------------------------------------------------------------------- packing

TEST(metrics, mt06_packing_bits) {
    CHECK(packed_bits_dim(1) == 1 && packed_bits_dim(24) == 1 && packed_bits_dim(25) == 2 && packed_bits_dim(1024) == 43);
    std::mt19937 rng(9107);
    bool round = true, finite = true, valid = true;
    for (std::size_t dim = 1; dim <= 130; ++dim) {
        std::vector<float> v(dim), back(dim, 7.0f), packed(packed_bits_dim(dim));
        for (float& x : v) x = float(rng() & 1u);
        pack_bits(v, packed.data());
        unpack_bits(packed.data(), back);
        round = round && back == v;
        for (const float x : packed) finite = finite && std::isfinite(x) && std::fabs(x) >= 1.0f && std::fabs(x) < 2.0f;
        valid = valid && valid_packed_bits(packed.data(), dim);
    }
    CHECK(round && finite && valid);
    // Anything but 0 and 1 is refused, before anything is written. (-0 is 0.)
    float out[1] = {5.0f};
    for (const float bad : {0.5f, 2.0f, -1.0f, kNaN, kInf}) CHECK_THROWS_AS(std::invalid_argument, pack_bits(std::vector<float>{1, bad}, out));
    CHECK(out[0] == 5.0f);
    CHECK_NOTHROW(pack_bits(std::vector<float>{-0.0f, 1}, out));
    // Not a packed row: another exponent, or a bit beyond the last dimension.
    const float zero[1] = {0.0f}, beyond[1] = {-1.0f};
    CHECK(!valid_packed_bits(zero, 10) && !valid_packed_bits(beyond, 23) && valid_packed_bits(beyond, 24));
}

TEST(metrics, mt07_bits_from_bytes) {
    const std::vector<std::uint8_t> bytes = {0b10000001, 0b01000000};
    CHECK(bits_from_bytes(bytes, 10) == std::vector<float>({1, 0, 0, 0, 0, 0, 0, 1, 0, 1}));
    CHECK(bits_from_bytes(bytes, 16, true) == std::vector<float>({1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0}));
    CHECK_THROWS_AS(std::invalid_argument, (void)bits_from_bytes(bytes, 8));
    CHECK_THROWS_AS(std::invalid_argument, (void)bits_from_bytes(bytes, 17));
    CHECK(bits_from_bytes({}, 0).empty());
}

// --------------------------------------------------------------------------- indexes

TEST(metrics, mt08_flat_searches_are_exact) {
    for (const Metric m : {Metric::L1, Metric::Hamming})
        for (const std::size_t dim : {1, 5, 24, 25, 100, 256}) {
            const auto data = m == Metric::L1 ? random_vectors(400, dim, 9108) : binary_vectors(400, dim, 8, 9108);
            const auto queries = m == Metric::L1 ? random_vectors(20, dim, 9109) : binary_vectors(20, dim, 8, 9109);
            FlatIndex f(dim, m);
            for (std::size_t i = 0; i < data.size(); ++i) f.add(i, data[i]);
            CHECK(f.dim() == dim && f.metric() == m && f.indexed_dim() == (m == Metric::L1 ? dim : packed_bits_dim(dim)));
            bool exact = true, batch_same = true;
            std::vector<float> flat_queries;
            for (const auto& q : queries) flat_queries.insert(flat_queries.end(), q.begin(), q.end());
            const auto batch = f.search_batch(flat_queries, 10, 2);
            for (std::size_t q = 0; q < queries.size(); ++q) {
                const auto want = plain_nearest(m, data, queries[q], 10);
                const auto got = f.search(queries[q], 10);
                exact = exact && got.size() == want.size();
                for (std::size_t i = 0; i < got.size() && exact; ++i) {
                    exact = std::fabs(got[i].distance - want[i]) <= 1e-5 * (1 + want[i]);
                    exact = exact && std::fabs(plain(m, queries[q], data[got[i].id]) - got[i].distance) <= 1e-5 * (1 + want[i]);
                }
                batch_same = batch_same && same_results(batch[q], got);
            }
            CHECK(exact && batch_same);
        }
}

TEST(metrics, mt09_hnsw_recall) {
    for (const Metric m : {Metric::L1, Metric::Hamming}) {
        const std::size_t dim = m == Metric::L1 ? 32 : 256;
        const auto data = m == Metric::L1 ? clustered(3000, dim, 20, 9110) : binary_vectors(3000, dim, 20, 9110);
        const auto queries = m == Metric::L1 ? clustered(50, dim, 20, 9111) : binary_vectors(50, dim, 20, 9110);
        HnswIndex h(dim, m);
        FlatIndex f(dim, m);
        fill(h, f, data);
        check_graph(h, 0.99);
        // By distance: with Hamming many vectors are equally far, and any of them is right.
        std::size_t right = 0;
        for (const auto& q : queries) {
            const auto want = f.search(q, 10), got = h.search(q, 10, 100);
            check_results(h, got);
            for (std::size_t i = 0; i < got.size(); ++i) right += got[i].distance <= want.back().distance;
        }
        std::printf("    %s: recall@10 %.3f\n", metric_name(m), double(right) / 500.0);
        CHECK(right >= 485);
    }
}

TEST(metrics, mt10_every_operation_on_hamming_and_l1) {
    for (const Metric m : {Metric::L1, Metric::Hamming})
        for (const std::size_t dim : {1, 24, 60}) {  // 1: packed into as many floats as there are dimensions
            const auto data = m == Metric::L1 ? random_vectors(300, dim, 9112) : binary_vectors(300, dim, 6, 9112);
            HnswIndex h(dim, m);
            std::vector<std::uint64_t> ids(200);
            std::iota(ids.begin(), ids.end(), std::uint64_t(0));
            std::vector<float> all;
            for (std::size_t i = 0; i < 200; ++i) all.insert(all.end(), data[i].begin(), data[i].end());
            h.add_batch(ids, all, 2);
            auto intact = [&](const HnswIndex& x, std::size_t n) {
                bool same = x.size() == n;
                for (std::uint64_t i = 0; i < 300; ++i)
                    if (const auto v = x.get_vector(i)) same = same && *v == data[i == 5 ? 250 : i];
                return same;
            };
            CHECK(h.update(5, data[250]));
            for (std::uint64_t i = 0; i < 50; ++i) h.remove(100 + i);
            for (std::uint64_t i = 200; i < 230; ++i) h.add(i, data[i]);
            CHECK(intact(h, 180));
            (void)h.compact();
            CHECK(intact(h, 180));
            (void)h.reorder();
            CHECK(intact(h, 180));
            (void)h.rebuild();
            CHECK(intact(h, 180));
            check_graph(h, 0.9);
            (void)h.upkeep();
            CHECK(h.health().live == 180);
            // Range search: exactly the vectors within the radius, when scanned.
            SearchOptions o;
            o.strategy = Strategy::ForceExact;
            const float radius = m == Metric::L1 ? 0.3f * float(dim) : 0.2f * float(dim);
            std::size_t within = 0;
            for (std::uint64_t i = 0; i < 300; ++i)
                if (const auto v = h.get_vector(i)) within += plain(m, data[0], *v) <= radius;
            CHECK(h.search_range(data[0], radius, kNoLimit, o).size() == within);
            // By a stored vector, diversified, and re-scored by distance.
            CHECK(h.search_by_id(7, 5)->size() == 5);
            o.strategy = Strategy::Auto;
            o.diversity = 0.5;
            const auto varied = h.search(data[0], 5, 64, o);
            CHECK(varied.size() == 5 && varied[0].score > 0 && varied[0].score <= 1);
            // Saved and loaded: byte for byte.
            const std::string bytes = save_bytes(h);
            std::istringstream in(bytes);
            const auto loaded = HnswIndex::load(in);
            CHECK(loaded->metric() == m && loaded->dim() == dim && save_bytes(*loaded) == bytes && intact(*loaded, 180));
            CHECK(same_results(loaded->search(data[3], 10), h.search(data[3], 10)));
        }
}

TEST(metrics, mt11_hamming_refuses_what_it_cannot_store) {
    const std::vector<float> good = {1, 0, 1, 1};
    HnswIndex h(4, Metric::Hamming);
    FlatIndex f(4, Metric::Hamming);
    h.add(1, good);
    f.add(1, good);
    for (const std::vector<float>& bad : Vectors{{1, 0, 1, 0.5f}, {1, 0, 1, kNaN}, {1, 0, 1, -1}, {1, 0, 1}, {1, 0, 1, 1, 0}, {}}) {
        CHECK_THROWS_AS(std::invalid_argument, h.add(2, bad));
        CHECK_THROWS_AS(std::invalid_argument, f.add(2, bad));
        CHECK_THROWS_AS(std::invalid_argument, (void)h.update(1, bad));
        CHECK_THROWS_AS(std::invalid_argument, (void)h.search(bad, 1));
        CHECK_THROWS_AS(std::invalid_argument, (void)f.search(bad, 1));
        CHECK_THROWS_AS(std::invalid_argument, (void)h.search_range(bad, 1));
        if (bad.size() == 4) {
            CHECK_THROWS_AS(std::invalid_argument, (void)h.search_batch(bad, 1));
            CHECK_THROWS_AS(std::invalid_argument, (void)f.search_batch(bad, 1));
            const std::uint64_t ids[2] = {8, 9};
            std::vector<float> two(good);
            two.insert(two.end(), bad.begin(), bad.end());
            CHECK_THROWS_AS(std::invalid_argument, h.add_batch(ids, two));
        }
    }
    CHECK(h.size() == 1 && f.size() == 1 && *h.get_vector(1) == good);
    // Settings that make no sense for bits.
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(4, Metric::Hamming, p));
    p.quantization = {};
    p.quantization.truncate_to = 2;
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(4, Metric::Hamming, p));
    p.quantization.truncate_to = 4;  // the full dimension: off
    CHECK_NOTHROW(HnswIndex(4, Metric::Hamming, p));
    IvfParams ivf;
    ivf.lists = 2;
    CHECK_THROWS_AS(std::invalid_argument, FlatIndex(4, Metric::Hamming, Schema::dynamic(), {}, ivf));
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(0, Metric::Hamming));
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(kMaxDim + 1, Metric::Hamming));
    for (const CodecKind k : {CodecKind::SQ8, CodecKind::Binary, CodecKind::PQ, CodecKind::F16, CodecKind::BF16, CodecKind::RaBitQ})
        CHECK_THROWS_AS(std::invalid_argument, (void)make_codec(k, 8, Metric::Hamming));
    CHECK_THROWS_AS(std::invalid_argument, (void)VamanaGraph::build(good, 4, Metric::Hamming, {}));
    CHECK_THROWS_AS(std::invalid_argument, (void)VamanaGraph::build(good, 4, Metric::L1, {}));
}

TEST(metrics, mt12_a_damaged_hamming_file_is_refused) {
    // Values that are finite, but no packed bits: distances would count exponent bits.
    FlatIndex f(30, Metric::Hamming);
    const auto data = binary_vectors(5, 30, 2, 9113);
    for (std::size_t i = 0; i < 5; ++i) f.add(i, data[i]);
    HnswIndex h(30, Metric::Hamming);
    for (std::size_t i = 0; i < 5; ++i) h.add(i, data[i]);
    std::vector<float> packed(2);
    pack_bits(data[2], packed.data());
    auto damaged = [&](std::string bytes) {  // the stored row found and changed, its section's checksum made right again
        const std::string row(reinterpret_cast<const char*>(packed.data()), 8);
        const std::size_t at = bytes.find(row);
        REQUIRE(at != std::string::npos);
        const float other = 0.25f;
        std::memcpy(bytes.data() + at + 4, &other, 4);
        const std::size_t node = bytes.find("NODE");
        std::uint64_t length = 0;
        std::memcpy(&length, bytes.data() + node + 4, 8);
        const std::uint32_t crc = persist::crc32(0, bytes.data() + node + 12, std::size_t(length));
        std::memcpy(bytes.data() + node + 12 + length, &crc, 4);
        return bytes;
    };
    std::istringstream flat_in(damaged(save_bytes(f))), hnsw_in(damaged(save_bytes(h)));
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::load(flat_in));
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::load(hnsw_in));
}

TEST(metrics, mt13_codecs_with_l1) {
    const std::size_t dim = 70;  // more than one block's tail
    const auto data = clustered(1500, dim, 12, 9114);
    const auto queries = clustered(30, dim, 12, 9115);
    std::vector<float> sample;
    for (const auto& v : data) sample.insert(sample.end(), v.begin(), v.end());
    for (const std::size_t d : {std::size_t(70), std::size_t(128), std::size_t(200)}) {  // distances against the decoded vector
        std::vector<float> one = random_vectors(300 * d / d, d, 9116)[0];
        std::vector<float> train;
        for (const auto& v : random_vectors(300, d, 9117)) train.insert(train.end(), v.begin(), v.end());
        for (const CodecKind k : {CodecKind::SQ8, CodecKind::Binary, CodecKind::PQ, CodecKind::F16, CodecKind::BF16}) {
            const auto c = make_codec(k, d, Metric::L1);
            c->train(train);
            std::vector<std::uint8_t> code(c->code_size());
            std::vector<float> back(d), table;
            bool close = true;
            c->prepare(one, table);
            for (std::size_t i = 0; i < 20; ++i) {
                c->encode(std::span<const float>(train).subspan(i * d, d), code.data());
                c->decode(code.data(), back);
                const double want = plain(Metric::L1, one, back);
                close = close && std::fabs(c->distance(table, code.data()) - want) <= 1e-3 * want;
            }
            CHECK(close);
        }
    }
    CHECK_THROWS_AS(std::invalid_argument, (void)make_codec(CodecKind::RaBitQ, dim, Metric::L1));
    HnswParams bad;
    bad.quantization.codec = CodecKind::RaBitQ;
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(dim, Metric::L1, bad));
    FlatIndex exact(dim, Metric::L1);
    for (std::size_t i = 0; i < data.size(); ++i) exact.add(i, data[i]);
    for (const CodecKind k : {CodecKind::SQ8, CodecKind::F16, CodecKind::PQ})
        for (const bool keep : {true, false}) {
            HnswParams p;
            p.quantization.codec = k;
            p.quantization.train_after = 500;
            p.quantization.pq_subspaces = 35;
            p.quantization.keep_full_vectors = keep;
            HnswIndex h(dim, Metric::L1, p);
            for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i]);
            CHECK(h.codec_trained());
            const double r = recall(h, exact, queries, 10, 100);
            CHECK(r >= (keep ? 0.95 : k == CodecKind::PQ ? 0.4 : 0.9));
        }
    // An inverted file whose lists are chosen by L1.
    IvfParams ivf;
    ivf.lists = 10;
    ivf.train_after = 100;
    ivf.probes = 10;
    FlatIndex lists(dim, Metric::L1, Schema::dynamic(), {}, ivf);
    for (std::size_t i = 0; i < data.size(); ++i) lists.add(i, data[i]);
    CHECK(same_results(tie_sorted(lists.search(queries[0], 10)), tie_sorted(exact.search(queries[0], 10))));  // every list probed: exact
}

TEST(metrics, mt14_collections_with_binary_vectors) {
    CollectionOptions o;
    o.dim = 48;
    o.metric = Metric::Hamming;
    Collection c(o);
    const auto data = binary_vectors(60, 48, 3, 9118);
    for (std::uint64_t i = 0; i < 60; ++i) {
        Document d;
        d.vector = data[i];
        c.add(i, d);
    }
    Document bad;
    bad.vector.assign(48, 0.5f);
    CHECK_THROWS_AS(std::invalid_argument, c.add(99, bad));
    CHECK(c.size() == 60);
    CollectionQuery q;
    q.vector = data[4];
    CHECK(c.search(q, 1).at(0).id == 4);
    Recommend r;
    r.positive = {0, 3, 6};  // one cluster: their bits by majority are close to its centre
    r.negative = {1};
    const auto hits = c.recommend(r, 5);
    CHECK(hits.size() == 5 && std::all_of(hits.begin(), hits.end(), [](const auto& h) { return h.id % 3 == 0; }));
    std::ostringstream out;
    c.save(out);
    std::istringstream in(out.str());
    CHECK(Collection::load(in)->search(q, 1).at(0).id == 4);
}

TEST(metrics, mt15_durable_hamming_index_recovers) {
    const std::string dir = temp_path("mt15") + ".dir";
    std::filesystem::remove_all(dir);
    const auto data = binary_vectors(40, 33, 2, 9119);
    {
        auto h = HnswIndex::open_durable(dir, 33, Metric::Hamming);
        for (std::uint64_t i = 0; i < 40; ++i) h->add(i, data[i]);
        h->remove(3);
    }
    {
        auto h = HnswIndex::open_durable(dir, 33, Metric::Hamming);
        CHECK(h->size() == 39 && *h->get_vector(8) == data[8] && h->search(data[8], 1).at(0).distance == 0.0f);
    }
    CHECK_THROWS_AS(std::invalid_argument, (void)HnswIndex::open_durable(dir, 33, Metric::L1));
    std::filesystem::remove_all(dir);
}

TEST(metrics, mt16_names_and_relevance) {
    CHECK(std::string(metric_name(Metric::L2)) == "l2" && std::string(metric_name(Metric::InnerProduct)) == "inner_product");
    CHECK(std::string(metric_name(Metric::Cosine)) == "cosine" && std::string(metric_name(Metric::L1)) == "l1");
    CHECK(std::string(metric_name(Metric::Hamming)) == "hamming");
    CHECK(relevance_from_distance(0, Metric::Hamming) == 1.0 && relevance_from_distance(3, Metric::L1) == 0.25);
    // The next metric value is refused by every loader.
    FlatIndex f(2, Metric::L1);
    std::string bytes = save_bytes(f);
    const std::size_t conf = bytes.find("CONF") + 12;
    bytes[conf + 8] = 5;
    std::uint64_t length = 0;
    std::memcpy(&length, bytes.data() + conf - 8, 8);
    const std::uint32_t crc = persist::crc32(0, bytes.data() + conf, std::size_t(length));
    std::memcpy(bytes.data() + conf + length, &crc, 4);
    std::istringstream in(bytes);
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::load(in));
}
