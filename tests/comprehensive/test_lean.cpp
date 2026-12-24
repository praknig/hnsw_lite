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
        ParsedFile p = ParsedFile::parse(bytes);  // the keep-full-vectors flag (next to last byte of CONF) set to 2
        std::string& conf = p.payload("CONF");
        poke<std::uint8_t>(conf, conf.size() - 2, 2);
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
