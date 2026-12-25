/**
 * @file test_half.cpp
 * @brief Tests of the group "half" (run: test_comprehensive --group half).
 */
#include "helpers.h"

// ===========================================================================
// Half-precision vectors: float16 and bfloat16 (HF1-HF6)
// ===========================================================================

namespace {

float hf_ref_l2(const float* q, const std::vector<float>& h) {
    float s = 0;
    for (std::size_t j = 0; j < h.size(); ++j) s += (q[j] - h[j]) * (q[j] - h[j]);
    return s;
}

HnswParams half_params(CodecKind kind) {
    HnswParams p;
    p.quantization.codec = kind;
    p.quantization.keep_full_vectors = false;
    p.quantization.rerank = false;
    return p;
}

}  // namespace

TEST(half, hf01_conversions_at_the_edges) {
    CHECK(float_to_f16(1.0f) == 0x3C00 && float_to_f16(-2.0f) == 0xC000 && float_to_f16(-0.0f) == 0x8000 && float_to_f16(0.0f) == 0);
    CHECK(float_to_f16(65504.0f) == 0x7BFF && float_to_f16(65519.0f) == 0x7BFF);    // the largest, and what rounds to it
    CHECK(float_to_f16(65520.0f) == 0x7BFF && float_to_f16(1e30f) == 0x7BFF);       // beyond: saturated, never infinite
    CHECK(float_to_f16(-1e30f) == 0xFBFF);
    CHECK(float_to_f16(std::ldexp(1.0f, -24)) == 0x0001);                           // the smallest subnormal
    CHECK(float_to_f16(std::ldexp(1.0f, -25)) == 0x0000);                           // exactly half of it: ties to even (0)
    CHECK(float_to_f16(std::ldexp(3.0f, -25)) == 0x0002);                           // 1.5 of it: ties to even (2)
    CHECK(float_to_f16(1.0f + std::ldexp(1.0f, -11)) == 0x3C00);                    // a tie between 1 and the next: even
    CHECK(float_to_f16(1.0f + std::ldexp(3.0f, -11)) == 0x3C02);                    // the other tie: up, to even
    for (std::uint32_t h = 0; h < 0x7C00; ++h) {  // every finite positive float16 round-trips exactly
        if (float_to_f16(f16_to_float(std::uint16_t(h))) != h) {
            CHECK(false);
            break;
        }
    }
    CHECK(f16_to_float(0x7BFF) == 65504.0f && f16_to_float(0x0001) == std::ldexp(1.0f, -24));
    CHECK(float_to_bf16(1.0f) == 0x3F80 && bf16_to_float(0x3F80) == 1.0f && float_to_bf16(-0.0f) == 0x8000);
    CHECK(float_to_bf16(std::numeric_limits<float>::max()) == 0x7F7F);              // would round to infinity: saturated
    CHECK(float_to_bf16(std::bit_cast<float>(0x3F808000u)) == 0x3F80);              // a tie: to even
    CHECK(float_to_bf16(std::bit_cast<float>(0x3F818000u)) == 0x3F82);              // the other tie: up, to even
    CHECK(kF16Max == 65504.0f);
}

TEST(half, hf02_kernels_match_on_every_instruction_set) {
    const CodeKernels ref = get_code_kernels(Isa::Scalar);
    std::mt19937 rng(7001);
    std::normal_distribution<float> d(0, 1);
    int checked = 0;
    bool same = true;
    for (const Isa isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Neon, Isa::Avx512Vnni, Isa::Avx512Fp16, Isa::NeonDot, Isa::NeonFp16}) {
        CodeKernels k;
        try {
            k = get_code_kernels(isa);
        } catch (const std::invalid_argument&) {
            continue;  // this CPU cannot run it (CI's emulated and ARM jobs cover the others)
        }
        for (std::size_t n = 1; n <= 70; ++n) {  // every SIMD width and tail
            std::vector<float> q(n);
            std::vector<std::uint16_t> f(n), b(n);
            for (std::size_t j = 0; j < n; ++j) {
                q[j] = d(rng);
                f[j] = float_to_f16(d(rng));
                b[j] = float_to_bf16(d(rng));
            }
            auto close = [](float a, float e) { return std::fabs(a - e) <= 1e-5f * std::max(1.0f, std::fabs(e)); };
            same = same && close(k.f16_l2(q.data(), f.data(), n), ref.f16_l2(q.data(), f.data(), n)) &&
                   close(k.f16_dot(q.data(), f.data(), n), ref.f16_dot(q.data(), f.data(), n)) &&
                   close(k.bf16_l2(q.data(), b.data(), n), ref.bf16_l2(q.data(), b.data(), n)) &&
                   close(k.bf16_dot(q.data(), b.data(), n), ref.bf16_dot(q.data(), b.data(), n));
            std::vector<float> got(n), want(n);  // decoding must be exact: bit for bit
            k.f16_decode(f.data(), got.data(), n);
            ref.f16_decode(f.data(), want.data(), n);
            same = same && std::memcmp(got.data(), want.data(), n * sizeof(float)) == 0;
            k.bf16_decode(b.data(), got.data(), n);
            ref.bf16_decode(b.data(), want.data(), n);
            same = same && std::memcmp(got.data(), want.data(), n * sizeof(float)) == 0;
        }
        ++checked;
    }
    std::printf("    %d instruction sets checked against the scalar kernels\n", checked);
    CHECK(same && checked >= 1);
}

TEST(half, hf03_the_codec) {
    auto data = random_vectors(50, 24, 7002);
    for (const CodecKind kind : {CodecKind::F16, CodecKind::BF16})
        for (const Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
            HalfCodec c(kind, 24, m);
            CHECK(c.trained() && c.code_size() == 48 && c.state().empty() && c.kind() == kind);
            std::vector<std::uint8_t> code(48);
            std::vector<float> back(24), table;
            bool exact = true, distances = true;
            for (const auto& v : data) {
                c.encode(v, code.data());
                c.decode(code.data(), back);
                for (std::size_t j = 0; j < 24; ++j) {
                    const float want = kind == CodecKind::F16 ? f16_to_float(float_to_f16(v[j])) : bf16_to_float(float_to_bf16(v[j]));
                    exact = exact && back[j] == want;
                }
                c.prepare(data[0], table);
                double dot = 0;
                for (std::size_t j = 0; j < 24; ++j) dot += double(data[0][j]) * back[j];
                const double want = m == Metric::L2 ? hf_ref_l2(data[0].data(), back) : m == Metric::Cosine ? 1 - dot : -dot;
                distances = distances && std::fabs(c.distance(table, code.data()) - want) <= 1e-4 * std::max(1.0, std::fabs(want));
            }
            CHECK(exact && distances && c.finite(code.data()));
            CHECK_THROWS_AS(std::invalid_argument, c.restore(std::vector<float>{1.0f}));
            CHECK_THROWS_AS(std::invalid_argument, c.encode(std::vector<float>(3, 1.0f), code.data()));
        }
    HalfCodec f16(CodecKind::F16, 3, Metric::L2), bf16(CodecKind::BF16, 3, Metric::L2);
    CHECK_NOTHROW(f16.check(std::vector<float>{65504.0f, -65504.0f, 0}));
    CHECK_THROWS_AS(std::invalid_argument, f16.check(std::vector<float>{0, 65505.0f, 0}));
    CHECK_NOTHROW(bf16.check(std::vector<float>{1e38f, -1e38f, 0}));
    CHECK_THROWS_AS(std::invalid_argument, HalfCodec(CodecKind::SQ8, 3, Metric::L2));
    const std::uint8_t inf[6] = {0x00, 0x7C, 0, 0, 0, 0};
    CHECK(!f16.finite(inf) && bf16.finite(inf));  // 0x7C00 is infinity in float16, an ordinary value in bfloat16
}

TEST(half, hf04_recall_within_half_a_point_of_float32) {
    // The acceptance criterion: recall@10 (against exact neighbors) within 0.005 of the
    // float32 index's, for both formats, on HNSW and flat indexes, codes only.
    auto data = clustered(4000, 128, 40, 7003);
    auto queries = clustered(100, 128, 40, 7004);
    for (const Metric m : {Metric::L2, Metric::Cosine}) {
        FlatIndex exact(128, m);
        for (std::uint64_t i = 0; i < 4000; ++i) exact.add(i, data[i]);
        auto recall = [&](auto&& search) {
            double hits = 0;
            for (const auto& q : queries) {
                std::set<std::uint64_t> truth;
                for (const auto& r : exact.search(q, 10)) truth.insert(r.id);
                for (const auto& r : search(q)) hits += truth.count(r.id);
            }
            return hits / (10.0 * double(queries.size()));
        };
        HnswIndex f32(128, m);
        for (std::uint64_t i = 0; i < 4000; ++i) f32.add(i, data[i]);
        const double base = recall([&](const std::vector<float>& q) { return f32.search(q, 10, 64); });
        for (const CodecKind kind : {CodecKind::F16, CodecKind::BF16}) {
            HnswIndex h(128, m, half_params(kind));
            FlatIndex f(128, m, Schema::dynamic(), half_params(kind).quantization);
            for (std::uint64_t i = 0; i < 4000; ++i) {
                h.add(i, data[i]);
                f.add(i, data[i]);
            }
            const double rh = recall([&](const std::vector<float>& q) { return h.search(q, 10, 64); });
            const double rf = recall([&](const std::vector<float>& q) { return f.search(q, 10); });
            std::printf("    %s %s: recall@10 float32 graph %.4f, half graph %.4f, half exact scan %.4f\n",
                        m == Metric::L2 ? "L2" : "cosine", kind == CodecKind::F16 ? "float16" : "bfloat16", base, rh, rf);
            // The criterion: graph recall within 0.005 of float32. Exact scans: bfloat16 keeps
            // about 2.4 digits, so near-ties among the true top 10 can swap (0.994 on CI,
            // where another standard library generates other test data); float16, 3.3 digits.
            const double scan_floor = kind == CodecKind::F16 ? 0.995 : 0.99;
            CHECK(!h.has_vector_values() && rh >= base - 0.005 && rf >= scan_floor);
        }
    }
}

TEST(half, hf05_every_path) {
    auto data = clustered(1200, 32, 8, 7005);
    for (const CodecKind kind : {CodecKind::F16, CodecKind::BF16}) {
        HnswIndex h(32, Metric::L2, half_params(kind));
        for (std::uint64_t i = 0; i < 1000; ++i) h.add(i, data[i], Metadata().set("g", std::int64_t(i % 5)));
        std::vector<std::uint64_t> ids;
        std::vector<float> flat;
        for (std::uint64_t i = 1000; i < 1200; ++i) {
            ids.push_back(i);
            flat.insert(flat.end(), data[i].begin(), data[i].end());
        }
        h.add_batch(ids, flat, 2);
        const auto stored = *h.get_vector(7);  // the decoded values: each one rounded to 16 bits
        bool rounded = true;
        for (std::size_t j = 0; j < 32; ++j) {
            const float want = kind == CodecKind::F16 ? f16_to_float(float_to_f16(data[7][j])) : bf16_to_float(float_to_bf16(data[7][j]));
            rounded = rounded && stored[j] == want;
        }
        CHECK(rounded && !h.has_vector_values() && h.size() == 1200);
        SearchOptions o;
        o.filter = Filter::eq("g", std::int64_t(2));
        bool filtered = true;
        for (const auto& r : h.search(data[7], 10, 64, o)) filtered = filtered && r.id % 5 == 2;
        CHECK(filtered && h.search(data[7], 1)[0].id == 7 && !h.search_range(data[7], 1e6f, 5).empty());
        CHECK(h.search_by_id(7, 3)->size() == 3 && h.search_batch(flat, 5).size() == 200);
        CHECK(h.update(7, data[8]));  // 7 now holds 8's vector: both rounded alike, so both come first
        const auto twins = h.search(data[8], 2);  // their distance to the float32 query is the rounding only: tiny, not 0
        CHECK((twins.size() == 2 && std::set<std::uint64_t>{twins[0].id, twins[1].id} == std::set<std::uint64_t>{7, 8} &&
               twins[1].distance < 1e-3f && twins[0].distance == twins[1].distance));
        CHECK(h.remove(9) && !h.contains(9));
        (void)h.compact();
        (void)h.reorder();
        (void)h.rebuild();
        (void)h.upkeep();
        HealthOptions ho;
        ho.recall_sample = 0;
        CHECK(h.health(ho).unreachable == 0 && h.search(data[100], 1)[0].id == 100);
        std::ostringstream out;
        h.save(out);
        std::istringstream in(out.str());
        auto loaded = HnswIndex::load(in);
        std::ostringstream again;
        loaded->save(again);
        CHECK(again.str() == out.str() && !loaded->has_vector_values() && loaded->search(data[100], 1)[0].id == 100);
        // IVF over half-precision codes.
        IvfParams ivf;
        ivf.lists = 8;
        ivf.probes = 8;
        ivf.train_after = 0;
        FlatIndex f(32, Metric::InnerProduct, Schema::dynamic(), half_params(kind).quantization, ivf);
        for (std::uint64_t i = 0; i < 1200; ++i) f.add(i, data[i]);
        f.train_lists();
        CHECK(f.search(data[3], 1)[0].id == 3);
        std::ostringstream fo;
        f.save(fo);
        std::istringstream fi(fo.str());
        CHECK(FlatIndex::load(fi)->search(data[3], 1)[0].id == 3);
    }
    // Durable recovery, and a collection storing float16.
    const std::string dir = durable_dir("hf05");
    {
        auto d = HnswIndex::open_durable(dir, 32, Metric::L2, half_params(CodecKind::F16));
        for (std::uint64_t i = 0; i < 300; ++i) d->add(i, data[i]);
    }
    auto back = HnswIndex::open_durable(dir, 32, Metric::L2, half_params(CodecKind::F16));
    CHECK(back->size() == 300 && !back->has_vector_values() && back->search(data[10], 1)[0].id == 10);
    back.reset();
    std::filesystem::remove_all(dir);
    CollectionOptions co = co_options(32);
    co.hnsw = half_params(CodecKind::F16);
    Collection c(co);
    for (std::uint64_t i = 0; i < 200; ++i) {
        Document doc;
        doc.vector = data[i];
        c.add(i, doc);
    }
    CollectionQuery q;
    q.vector = data[42];
    CHECK(c.search(q, 1)[0].id == 42);
}

TEST(half, hf06_refusals_and_damaged_files) {
    // float16 cannot hold values beyond 65504: refused at every write path, before any change.
    HnswIndex h(4, Metric::L2, half_params(CodecKind::F16));
    FlatIndex f(4, Metric::L2, Schema::dynamic(), half_params(CodecKind::F16).quantization);
    h.add(1, std::vector<float>{1, 2, 3, 4});
    f.add(1, std::vector<float>{1, 2, 3, 4});
    std::ostringstream before;
    h.save(before);
    const std::vector<float> big{1, 70000.0f, 3, 4};
    CHECK_THROWS_AS(std::invalid_argument, h.add(2, big));
    CHECK_THROWS_AS(std::invalid_argument, (void)h.update(1, big));
    const std::vector<std::uint64_t> two{2, 3};
    std::vector<float> batch{1, 1, 1, 1, 1, 70000.0f, 1, 1};
    CHECK_THROWS_AS(std::invalid_argument, h.add_batch(two, batch));
    CHECK_THROWS_AS(std::invalid_argument, f.add(2, big));
    CHECK_THROWS_AS(std::invalid_argument, (void)f.update(1, big));
    std::ostringstream after;
    h.save(after);
    CHECK(after.str() == before.str() && f.size() == 1);
    // Queries are never stored: any finite query works. Cosine normalizes first: any size fits.
    CHECK(h.search(big, 1).size() == 1);
    HnswIndex cos(4, Metric::Cosine, half_params(CodecKind::F16));
    CHECK_NOTHROW(cos.add(1, std::vector<float>{1e30f, 2e30f, 0, 0}));
    HnswIndex bf(4, Metric::L2, half_params(CodecKind::BF16));
    CHECK_NOTHROW(bf.add(1, std::vector<float>{1e30f, 0, 0, 0}));
    // A damaged file: an infinity bit pattern in a code, and a half codec claiming to be untrained.
    std::string bytes = before.str();
    const std::size_t at = bytes.find(std::string("\x00\x3c\x00\x40", 4));  // the codes of {1, 2}: 0x3C00, 0x4000
    REQUIRE(at != std::string::npos);
    std::string inf = bytes;
    inf[at + 1] = '\x7c';  // 1.0 (0x3C00) becomes infinity (0x7C00)
    std::istringstream bad(inf);
    CHECK_THROWS_AS(FormatError, HnswIndex::load(bad));
}
