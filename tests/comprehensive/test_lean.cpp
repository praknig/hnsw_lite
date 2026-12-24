/**
 * @file test_lean.cpp
 * @brief Tests of the group "lean" (run: test_comprehensive --group lean).
 */
#include "helpers.h"

// ===========================================================================
// keep_full_vectors = false (L1-L8)
// ===========================================================================

namespace {

HnswParams hnsw_lean(std::size_t truncate = 0) {
    HnswParams p;
    p.quantization = lean(truncate);
    return p;
}

bool unit_and_same_direction(const std::vector<float>& stored, const std::vector<float>& given, std::size_t n) {
    double len = 0, dot = 0, g = 0;
    for (std::size_t d = 0; d < n; ++d) {
        len += double(stored[d]) * stored[d];
        dot += double(stored[d]) * given[d];
        g += double(given[d]) * given[d];
    }
    return stored.size() == n && std::abs(len - 1.0) < 1e-5 && std::abs(dot - std::sqrt(g)) < 1e-4 * (1 + std::sqrt(g));
}

}  // namespace

TEST(lean, l01_truncation_without_full_vectors) {
    auto data = clustered(1200, 48, 8, 1100);
    for (Metric m : kMetrics) {
        HnswIndex slim(48, m, hnsw_lean(16)), full(48, m, hnsw_truncate(16));
        FlatIndex fslim(48, m, Schema::dynamic(), lean(16)), ffull(48, m, Schema::dynamic(), truncate_to(16));
        for (std::uint64_t i = 0; i < 1200; ++i) {
            slim.add(i, data[i]);
            full.add(i, data[i]);
            fslim.add(i, data[i]);
            ffull.add(i, data[i]);
        }
        CHECK(slim.storage().originals() == nullptr && full.storage().originals() != nullptr);  // the saving
        bool same = true;  // the same stored vectors: identical results
        for (std::size_t q = 0; q < 20; ++q)
            same = same && same_results(slim.search(data[q], 10, 64), full.search(data[q], 10, 64)) &&
                   same_results(fslim.search(data[q], 10), ffull.search(data[q], 10));
        CHECK(same);
        bool prefix = true;  // get_vector: the stored first 16 values
        for (std::uint64_t i = 0; i < 1200; i += 101) {
            const auto v = *slim.get_vector(i), fv = *fslim.get_vector(i);
            if (m == Metric::Cosine) prefix = prefix && unit_and_same_direction(v, data[i], 16) && unit_and_same_direction(fv, data[i], 16);
            else prefix = prefix && v == std::vector<float>(data[i].begin(), data[i].begin() + 16) && fv == v;
        }
        CHECK(prefix);
    }
}

TEST(lean, l02_cosine_without_originals) {
    auto data = random_vectors(500, 24, 1101);
    HnswIndex slim(24, Metric::Cosine, hnsw_lean()), full(24, Metric::Cosine);
    FlatIndex fslim(24, Metric::Cosine, Schema::dynamic(), lean());
    for (std::uint64_t i = 0; i < 500; ++i) {
        slim.add(i, data[i]);
        full.add(i, data[i]);
        fslim.add(i, data[i]);
    }
    CHECK(slim.storage().originals() == nullptr);
    bool ok = true;
    for (std::uint64_t i = 0; i < 500; i += 37)
        ok = ok && unit_and_same_direction(*slim.get_vector(i), data[i], 24) && unit_and_same_direction(*fslim.get_vector(i), data[i], 24);
    for (std::size_t q = 0; q < 15; ++q) ok = ok && same_results(slim.search(data[q], 10, 64), full.search(data[q], 10, 64));
    CHECK(ok);
    // L2 and inner product change nothing: there is no copy to drop.
    HnswIndex l2(24, Metric::L2, hnsw_lean());
    l2.add(1, data[1]);
    CHECK(*l2.get_vector(1) == data[1]);
}

TEST(lean, l03_every_path) {
    auto data = clustered(1500, 20, 6, 1102);
    for (Metric m : {Metric::L2, Metric::Cosine}) {
        HnswIndex h(20, m, hnsw_lean(8));
        FlatIndex f(20, m, Schema::dynamic(), lean(8));
        for (std::uint64_t i = 0; i < 400; ++i) {
            h.add(i, data[i], meta_for(i));
            f.add(i, data[i], meta_for(i));
        }
        for (std::uint64_t i = 0; i < 400; i += 4) {
            h.remove(i);
            f.remove(i);
        }
        for (std::uint64_t i = 1000; i < 1050; ++i) {  // reused slots
            h.add(i, data[i]);
            f.add(i, data[i]);
        }
        for (std::uint64_t i = 1; i < 400; i += 6) {
            h.update(i, data[i + 1000]);
            f.update(i, data[i + 1000]);
        }
        h.add_batch(id_range(5000, 100), flatten(Vectors(data.begin() + 1400, data.begin() + 1500)), 4);
        f.add_batch(id_range(5000, 100), flatten(Vectors(data.begin() + 1400, data.begin() + 1500)));
        // search_by_id and compact rebuild inputs from the stored vectors.
        CHECK(h.search_by_id(5001, 5, 64)->size() == 5 && f.search_by_id(5001, 5)->size() == 5);
        const auto before = h.search(data[1450], 5, 128);
        h.compact();
        const auto after = h.search(data[1450], 5, 128);
        CHECK(h.deleted_count() == 0 && h.size() == 450 && after[0].id == before[0].id);  // 400 - 100 + 50 + 100
        CHECK(h.get_vector(5050)->size() == 8 && f.get_vector(5050)->size() == 8);
    }
}

TEST(lean, l04_save_and_load) {
    auto data = random_vectors(300, 32, 1103);
    HnswIndex slim(32, Metric::Cosine, hnsw_lean(8)), full(32, Metric::Cosine, hnsw_truncate(8));
    FlatIndex fslim(32, Metric::Cosine, Schema::dynamic(), lean());
    for (std::uint64_t i = 0; i < 300; ++i) {
        slim.add(i, data[i]);
        full.add(i, data[i]);
        fslim.add(i, data[i]);
    }
    const std::string sb = save_bytes(slim), fb = save_bytes(fslim);
    auto s2 = load_hnsw(sb);
    auto f2 = load_flat(fb);
    CHECK(save_bytes(*s2) == sb && save_bytes(*f2) == fb);
    CHECK(!s2->params().quantization.keep_full_vectors && s2->storage().originals() == nullptr && !f2->quantization().keep_full_vectors);
    CHECK(*s2->get_vector(3) == *slim.get_vector(3) && same_results(s2->search(data[4], 10, 64), slim.search(data[4], 10, 64)));
    CHECK(sb.size() + 300 * 32 * 4 <= save_bytes(full).size());  // the full vectors are not saved either
}

TEST(lean, l05_damaged_files) {
    auto data = random_vectors(10, 6, 1104);
    HnswIndex h(6, Metric::Cosine, hnsw_lean(2));
    FlatIndex f(6, Metric::Cosine, Schema::dynamic(), lean());
    for (std::uint64_t i = 0; i < 10; ++i) {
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
        ParsedFile p = ParsedFile::parse(bytes);  // the keep-full-vectors flag (next to last byte of CONF) set to an unknown value
        std::string& conf = p.payload("CONF");
        poke<std::uint8_t>(conf, conf.size() - 2, 4);
        try {
            load(p.assemble());
            CHECK(false);
        } catch (const FormatError& e) {
            CHECK(std::string(e.what()).find("keep-full-vectors") != std::string::npos);
        }
    }
}

TEST(lean, l06_flag_flip_is_detected) {
    // A file saved keeping full vectors, with the flag flipped to "not kept" (and
    // vice versa): the records no longer match their expected size, never misread.
    auto data = random_vectors(20, 6, 1105);
    HnswIndex full(6, Metric::Cosine), slim(6, Metric::Cosine, hnsw_lean());
    for (std::uint64_t i = 0; i < 20; ++i) {
        full.add(i, data[i]);
        slim.add(i, data[i]);
    }
    for (const auto* index : {&full, &slim}) {
        ParsedFile p = ParsedFile::parse(save_bytes(*index));
        std::string& conf = p.payload("CONF");
        poke<std::uint8_t>(conf, conf.size() - 2, std::uint8_t(conf[conf.size() - 2] == 1 ? 0 : 1));  // the keep-full-vectors flag
        CHECK_THROWS_AS(FormatError, load_hnsw(p.assemble()));
    }
}

TEST(lean, l07_with_sq8) {
    // With SQ8, keeping only codes: after training the floats are dropped.
    auto data = clustered(800, 16, 6, 1106);
    HnswParams p = hnsw_lean(8);
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 200;
    HnswIndex h(16, Metric::Cosine, p);
    for (std::uint64_t i = 0; i < 800; ++i) h.add(i, data[i]);
    CHECK(h.codec_trained() && h.storage().originals() == nullptr && h.codec()->dim() == 8);
    CHECK(!h.storage().vectors().has_values() && h.get_vector(7)->size() == 8);
    CHECK(h.search(data[7], 1, 64)[0].id == 7);
    auto h2 = load_hnsw(save_bytes(h));
    CHECK(save_bytes(*h2) == save_bytes(h) && h2->codec_trained());
}

TEST(lean, l09_unused_storage_is_not_resident) {
    // Found by benchmarking: storage blocks hold 65,536 rows and were filled when
    // allocated, so an index of 100 vectors held 17.5 MB resident (an 8 MiB vector
    // block and an 8.6 MiB link block). Rows are now written as they are used, and
    // pages never written cost no memory.
#ifndef __linux__
    SKIP("measures resident memory through /proc (Linux)");
#else
    if (!HNSW_ALLOC_HOOK) SKIP("sanitizers add their own memory");
    // Large blocks from fresh pages, returned on release: otherwise glibc raises its
    // threshold after big blocks are freed and recycles pages other tests left
    // resident, which would hide the waste this test exists to catch.
    mallopt(M_MMAP_THRESHOLD, 128 * 1024);
    malloc_trim(0);
    auto resident_mb = [] {
        std::ifstream f("/proc/self/statm");
        long pages_total = 0, pages_resident = 0;
        f >> pages_total >> pages_resident;
        return double(pages_resident) * double(sysconf(_SC_PAGESIZE)) / double(1 << 20);
    };
    // Transparent huge pages would count a whole 2 MB page for any byte written into a
    // block, varying with alignment from run to run (12.1 MB once on CI, past the
    // threshold). Off for this process while measuring, memory is counted in normal
    // pages, as this test means it; the setting is restored afterwards.
    const bool thp_off = prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) == 0;
    auto data = random_vectors(100, 32, 4400);
    const double before = resident_mb();
    HnswIndex h(32, Metric::L2);
    for (std::uint64_t i = 0; i < 100; ++i) h.add(i, data[i]);
    FlatIndex f(32, Metric::L2);
    for (std::uint64_t i = 0; i < 100; ++i) f.add(i, data[i]);
    const double grown = resident_mb() - before;
    if (thp_off) prctl(PR_SET_THP_DISABLE, 0, 0, 0, 0);
    std::string huge_pages = "unknown";
    {
        std::ifstream thp("/sys/kernel/mm/transparent_hugepage/enabled");
        std::string line;
        if (std::getline(thp, line)) {
            const auto a = line.find('['), b = line.find(']');
            if (a != std::string::npos && b != std::string::npos && b > a) huge_pages = line.substr(a + 1, b - a - 1);
        }
    }
    std::printf("    100 vectors in an HNSW and a flat index: %.1f MB resident (transparent huge pages: %s, %s for this test)\n", grown,
                huge_pages.c_str(), thp_off ? "off" : "could not be turned off");
    // In normal pages this takes about 1 MB; filled blocks took 25 MB. Where huge pages
    // could not be turned off (kernels before 3.15), each block's first write may bring
    // in a whole 2 MB page: a looser bound then.
    CHECK(grown < (thp_off ? 4.0 : 12.0));
    // The vectors and links written row by row read back exactly, padding included.
    bool same = true;
    for (std::uint64_t i = 0; i < 100; ++i) same = same && *h.get_vector(i) == data[i] && *f.get_vector(i) == data[i];
    CHECK(same && h.search(data[7], 1)[0].id == 7 && f.search(data[7], 1)[0].id == 7);
#endif
}

TEST(lean, l08_default_keeps_everything) {
    CHECK(QuantizationParams{}.keep_full_vectors);
    HnswIndex h(4, Metric::Cosine);
    h.add(1, std::vector<float>{3, 4, 0, 0});
    CHECK(*h.get_vector(1) == (std::vector<float>{3, 4, 0, 0}) && h.storage().originals() != nullptr);
}

// ===========================================================================
// QuantizationParams::originals: exact, float16, none
// ===========================================================================

namespace {

QuantizationParams keeping(OriginalsKind kind, std::size_t truncate = 0, CodecKind codec = CodecKind::None) {
    QuantizationParams q;
    q.originals = kind;
    q.truncate_to = truncate;
    q.codec = codec;
    q.train_after = 300;
    return q;
}

std::vector<float> through_f16(std::vector<float> v) {
    for (float& x : v) x = f16_to_float(float_to_f16(x));
    return v;
}

HnswParams with(const QuantizationParams& q) {
    HnswParams p;
    p.quantization = q;
    return p;
}

}  // namespace

TEST(lean, or01_searches_are_the_same_whatever_is_kept) {
    for (const std::size_t dim : {std::size_t(23), std::size_t(32)})  // odd: the last float16 stands alone in its float
        for (const std::size_t truncate : {std::size_t(0), std::size_t(10)})
            for (const CodecKind codec : {CodecKind::None, CodecKind::SQ8}) {
                const auto data = clustered(700, dim, 8, 9201);
                std::vector<std::unique_ptr<HnswIndex>> h;
                std::vector<std::unique_ptr<FlatIndex>> f;
                for (const OriginalsKind kind : {OriginalsKind::Exact, OriginalsKind::F16, OriginalsKind::None}) {
                    const auto q = keeping(kind, truncate, codec);
                    h.push_back(std::make_unique<HnswIndex>(dim, Metric::Cosine, with(q)));
                    f.push_back(std::make_unique<FlatIndex>(dim, Metric::Cosine, Schema::dynamic(), q));
                    fill(*h.back(), *f.back(), data);
                }
                CHECK(h[1]->storage().originals() && !h[1]->storage().exact_originals() && !h[2]->storage().originals());
                bool same = true, kept = true;
                for (std::size_t i = 0; i < 20; ++i)
                    for (const int k : {1, 2})
                        same = same && same_results(h[0]->search(data[i], 10), h[k]->search(data[i], 10)) && same_results(f[0]->search(data[i], 10), f[k]->search(data[i], 10));
                const std::size_t width = truncate ? truncate : dim;
                for (std::uint64_t i = 0; i < 700; i += 7) {
                    kept = kept && *h[0]->get_vector(i) == data[i] && *f[0]->get_vector(i) == data[i];
                    kept = kept && *h[1]->get_vector(i) == through_f16(data[i]) && *f[1]->get_vector(i) == through_f16(data[i]);
                    kept = kept && unit_and_same_direction(*h[2]->get_vector(i), data[i], width) && unit_and_same_direction(*f[2]->get_vector(i), data[i], width);
                }
                CHECK(same && kept);
                // The saving: 4 * dim bytes a vector, halved or gone.
                const std::size_t exact = save_bytes(*h[0]).size(), half = save_bytes(*h[1]).size(), none = save_bytes(*h[2]).size();
                CHECK(exact - none == 700 * 4 * dim && half - none == 700 * 4 * ((dim + 1) / 2));
            }
}

TEST(lean, or02_every_change_keeps_stored_vectors_and_originals) {
    const auto data = clustered(1600, 21, 6, 9202);
    for (const OriginalsKind kind : {OriginalsKind::F16, OriginalsKind::None})
        for (const std::size_t truncate : {std::size_t(0), std::size_t(9)}) {
            HnswIndex h(21, Metric::Cosine, with(keeping(kind, truncate)));
            FlatIndex f(21, Metric::Cosine, Schema::dynamic(), keeping(kind, truncate));
            h.add_batch(id_range(0, 1500), flatten(Vectors(data.begin(), data.begin() + 1500)), 2);
            f.add_batch(id_range(0, 1500), flatten(Vectors(data.begin(), data.begin() + 1500)));
            for (std::uint64_t i = 0; i < 300; i += 3) CHECK(h.remove(i) && f.remove(i));
            for (std::uint64_t i = 0; i < 30; i += 3) h.add(i, data[1500 + i]), f.add(i, data[1500 + i]);
            CHECK(h.update(1, data[1599]) && f.update(1, data[1599]));
            // Neither compaction, a rebuild nor reordering moves a bit of what is stored.
            std::map<std::uint64_t, std::vector<float>> before, before_flat;
            for (std::uint64_t i = 0; i < 1500; ++i)
                if (const auto v = h.get_vector(i)) before[i] = *v, before_flat[i] = *f.get_vector(i);
            CHECK(before.size() == 1410 && before == before_flat);
            const auto want = f.search(data[700], 1410);
            auto intact = [&] {
                bool same = h.size() == 1410 && h.deleted_count() == 0;
                for (const auto& [id, v] : before) same = same && *h.get_vector(id) == v;
                SearchOptions o;
                o.strategy = Strategy::ForceExact;
                return same && same_results(tie_sorted(h.search(data[700], 1410, 64, o)), tie_sorted(want));  // the very same distances
            };
            OperationOptions two;
            two.threads = 2;
            (void)h.compact(two);
            CHECK(intact());
            check_graph(h, 0.99);
            CHECK(recall(h, f, Vectors(data.begin(), data.begin() + 40), 10, 100) >= 0.95);
            (void)h.reorder();
            CHECK(intact());
            (void)h.rebuild();
            CHECK(intact());
            CHECK(h.search_by_id(700, 5)->size() == 5 && f.search_by_id(700, 5)->size() == 5);
        }
}

TEST(lean, or03_values_float16_cannot_hold) {
    const std::vector<float> fits = {65504.0f, -65504.0f, 1e-9f}, large = {65505.0f, 1, 1};
    HnswIndex h(3, Metric::Cosine, with(keeping(OriginalsKind::F16)));
    FlatIndex f(3, Metric::Cosine, Schema::dynamic(), keeping(OriginalsKind::F16));
    h.add(1, fits);
    f.add(1, fits);
    CHECK(*h.get_vector(1) == (std::vector<float>{65504.0f, -65504.0f, 0.0f}));
    CHECK_THROWS_AS(std::invalid_argument, h.add(2, large));
    CHECK_THROWS_AS(std::invalid_argument, f.add(2, large));
    CHECK_THROWS_AS(std::invalid_argument, (void)h.update(1, large));
    CHECK_THROWS_AS(std::invalid_argument, (void)f.update(1, large));
    std::vector<float> two(fits);
    two.insert(two.end(), large.begin(), large.end());
    CHECK_THROWS_AS(std::invalid_argument, h.add_batch(id_range(5, 2), two));
    CHECK_THROWS_AS(std::invalid_argument, f.add_batch(id_range(5, 2), two));
    CHECK(h.size() == 1 && f.size() == 1 && h.search(large, 1).size() == 1);  // as a query it is fine
    // Without originals, or where none are kept anyway, there is no such limit.
    HnswIndex none(3, Metric::Cosine, with(keeping(OriginalsKind::None))), l2(3, Metric::L2, with(keeping(OriginalsKind::F16)));
    none.add(1, large);
    l2.add(1, large);
    CHECK(*l2.get_vector(1) == large && !l2.storage().originals());
    QuantizationParams unknown;
    unknown.originals = static_cast<OriginalsKind>(3);
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(3, Metric::Cosine, with(unknown)));
    CHECK_THROWS_AS(std::invalid_argument, OriginalStore(0, OriginalsKind::F16));
}

TEST(lean, or04_files) {
    const auto data = random_vectors(12, 5, 9203);
    for (const OriginalsKind kind : {OriginalsKind::F16, OriginalsKind::None})
        for (const Metric m : {Metric::Cosine, Metric::L2}) {
            HnswIndex h(5, m, with(keeping(kind)));
            FlatIndex f(5, m, Schema::dynamic(), keeping(kind));
            for (std::uint64_t i = 0; i < 12; ++i) h.add(i, data[i]), f.add(i, data[i]);
            h.remove(4);
            const std::string hb = save_bytes(h), fb = save_bytes(f);
            const auto h2 = load_hnsw(hb);
            const auto f2 = load_flat(fb);
            CHECK(save_bytes(*h2) == hb && save_bytes(*f2) == fb);
            CHECK(h2->params().quantization.originals == kind && f2->quantization().originals == kind);
            CHECK(*h2->get_vector(3) == *h.get_vector(3) && *f2->get_vector(3) == *f.get_vector(3));
            h2->add(50, data[4]);  // and it goes on as before
            CHECK(h2->get_vector(50)->size() == 5);
            for (int which = 0; which < 2; ++which) {
                const std::string& bytes = which ? fb : hb;
                bool refused = true;
                for (std::size_t i = 0; i < bytes.size(); ++i) {
                    std::string damaged = bytes;
                    damaged[i] = char(damaged[i] ^ (1 << (i % 8)));
                    try {
                        if (which) (void)load_flat(damaged); else (void)load_hnsw(damaged);
                        refused = false;
                    } catch (const FormatError&) {
                    }
                }
                CHECK(refused);
            }
        }
    // A row that is not one: infinity, or something in the unused half of the last float.
    const OriginalStore half(3, OriginalsKind::F16);
    std::vector<float> out(3);
    CHECK(half.row_values() == 2 && half.from_file(std::vector<std::uint32_t>{0x3C003C00u, 0x3C00u}, out) && out == std::vector<float>(3, 1.0f));
    CHECK(!half.from_file(std::vector<std::uint32_t>{0x7C003C00u, 0x3C00u}, out) && !half.from_file(std::vector<std::uint32_t>{0, 0x10000u}, out));
    CHECK(OriginalStore(2, OriginalsKind::F16).from_file(std::vector<std::uint32_t>{0xFBFF0001u}, std::span<float>(out).first(2)));
}

TEST(lean, or05_an_index_that_keeps_less_recovers_from_its_log) {
    const std::string dir = temp_path("or05") + ".dir";
    std::filesystem::remove_all(dir);
    const auto data = random_vectors(60, 13, 9204);
    const HnswParams p = with(keeping(OriginalsKind::F16));
    std::string bytes;
    {
        auto h = HnswIndex::open_durable(dir, 13, Metric::Cosine, p);
        for (std::uint64_t i = 0; i < 40; ++i) h->add(i, data[i]);
        for (std::uint64_t i = 0; i < 10; ++i) h->remove(i);
        (void)h->compact();
        std::vector<float> large(13, 1e6f);
        CHECK_THROWS_AS(std::invalid_argument, h->add(99, large));  // refused: nothing to replay
        h->add(50, data[50]);
        bytes = save_bytes(*h);
    }
    CHECK(save_bytes(*HnswIndex::open_durable(dir, 13, Metric::Cosine, p)) == bytes);
    std::filesystem::remove_all(dir);
}

TEST(lean, or06_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    const auto data = random_vectors(40, 9, 9205);
    HnswIndex h(9, Metric::Cosine, with(keeping(OriginalsKind::F16)));
    FlatIndex f(9, Metric::Cosine, Schema::dynamic(), keeping(OriginalsKind::F16));
    for (std::uint64_t i = 0; i < 30; ++i) h.add(i, data[i]), f.add(i, data[i]);
    const auto h_was = h.search(data[0], 30), f_was = f.search(data[0], 30);
    auto intact = [&] { CHECK(same_results(h.search(data[0], 30), h_was) && same_results(f.search(data[0], 30), f_was) && *h.get_vector(3) == through_f16(data[3])); };
    CHECK(sweep_allocation_failures([&] { h.add(77, data[31]); }, intact) > 0);
    h.remove(77);
    CHECK(sweep_allocation_failures([&] { (void)h.compact(); }, intact) > 0);
    CHECK(sweep_allocation_failures([&] { (void)h.rebuild(); }, intact) > 0);
    CHECK(sweep_allocation_failures([&] { f.add(77, data[31]); }, intact) >= 0);
}
