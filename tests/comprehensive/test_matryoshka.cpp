/**
 * @file test_matryoshka.cpp
 * @brief Tests of the group "matryoshka" (run: test_comprehensive --group matryoshka).
 */
#include "helpers.h"

// ===========================================================================
// Phase Q2: Matryoshka truncation (M1-M11)
// ===========================================================================

namespace {

/// The first `n` values of each vector.
Vectors prefixes(const Vectors& data, std::size_t n) {
    Vectors out;
    for (const auto& v : data) out.emplace_back(v.begin(), v.begin() + std::ptrdiff_t(n));
    return out;
}

}  // namespace

TEST(matryoshka, m01_identical_to_an_index_of_the_prefixes) {
    auto data = clustered(1500, 64, 8, 990);
    auto queries = clustered(30, 64, 8, 991);
    const auto short_data = prefixes(data, 24), short_queries = prefixes(queries, 24);
    for (Metric m : kMetrics) {
        HnswIndex truncated(64, m, hnsw_truncate(24)), reference(24, m);
        FlatIndex ftruncated(64, m, Schema::dynamic(), truncate_to(24)), freference(24, m);
        for (std::uint64_t i = 0; i < 1500; ++i) {
            truncated.add(i, data[i]);
            reference.add(i, short_data[i]);
            ftruncated.add(i, data[i]);
            freference.add(i, short_data[i]);
        }
        bool same = true;  // same IDs and the same distances
        for (std::size_t q = 0; q < 30; ++q)
            same = same && same_results(truncated.search(queries[q], 10, 64), reference.search(short_queries[q], 10, 64)) &&
                   same_results(ftruncated.search(queries[q], 10), freference.search(short_queries[q], 10));
        CHECK(same && truncated.dim() == 64 && truncated.indexed_dim() == 24 && ftruncated.indexed_dim() == 24);
    }
}

TEST(matryoshka, m02_vectors_read_back_in_full) {
    auto data = random_vectors(200, 32, 992);
    for (Metric m : kMetrics) {
        HnswIndex h(32, m, hnsw_truncate(8));
        FlatIndex f(32, m, Schema::dynamic(), truncate_to(8));
        for (std::uint64_t i = 0; i < 200; ++i) {
            h.add(i, data[i], meta_for(i));
            f.add(i, data[i], meta_for(i));
        }
        bool full = true;
        for (std::uint64_t i = 0; i < 200; i += 7) full = full && *h.get_vector(i) == data[i] && *f.get_vector(i) == data[i] && h.get(i)->vector == data[i];
        ScanOptions o;
        o.limit = 50;
        for (const Record& r : h.scan(o).records) full = full && r.vector.size() == 32 && r.vector == data[r.id];
        CHECK(full);
        // search_by_id uses the vector as given, truncated like any query.
        auto expected = h.search(data[5], 6, 64);
        std::erase_if(expected, [](const SearchResult& r) { return r.id == 5; });
        expected.resize(std::min<std::size_t>(expected.size(), 5));
        CHECK(same_results(*h.search_by_id(5, 5, 64), expected));
    }
}

TEST(matryoshka, m03_inputs_are_checked_in_full) {
    HnswIndex h(16, Metric::Cosine, hnsw_truncate(4));
    FlatIndex f(16, Metric::L2, Schema::dynamic(), truncate_to(4));
    std::vector<float> v(16, 1.0f), short_v(4, 1.0f), nan_in_cut_part(16, 1.0f);
    nan_in_cut_part[10] = kNaN;  // in the part that is cut off: still rejected
    h.add(1, v);
    f.add(1, v);
    CHECK_THROWS_AS(std::invalid_argument, h.add(2, short_v));
    CHECK_THROWS_AS(std::invalid_argument, f.add(2, short_v));
    CHECK_THROWS_AS(std::invalid_argument, h.add(3, nan_in_cut_part));
    CHECK_THROWS_AS(std::invalid_argument, f.add(3, nan_in_cut_part));
    CHECK_THROWS_AS(std::invalid_argument, (void)h.search(short_v, 1));
    CHECK_THROWS_AS(std::invalid_argument, (void)f.search(nan_in_cut_part, 1));
    CHECK_THROWS_AS(std::invalid_argument, h.add_batch(id_range(10, 2), std::vector<float>(2 * 4, 1.0f)));  // short vectors
    CHECK_THROWS_AS(std::invalid_argument, (void)f.search_batch(std::vector<float>(8, 1.0f), 1));
    CHECK(h.size() == 1 && f.size() == 1);
}

TEST(matryoshka, m04_settings) {
    auto data = clustered(300, 12, 4, 993);
    HnswIndex whole(12, Metric::L2, hnsw_truncate(12)), plain(12, Metric::L2);  // the full dimension: off
    for (std::uint64_t i = 0; i < 300; ++i) {
        whole.add(i, data[i]);
        plain.add(i, data[i]);
    }
    CHECK(whole.indexed_dim() == 12 && same_results(whole.search(data[0], 10, 64), plain.search(data[0], 10, 64)));
    CHECK_THROWS_AS(std::invalid_argument, HnswIndex(12, Metric::L2, hnsw_truncate(13)));
    CHECK_THROWS_AS(std::invalid_argument, FlatIndex(12, Metric::L2, Schema::dynamic(), truncate_to(13)));
    HnswIndex one(12, Metric::Cosine, hnsw_truncate(1));  // a single dimension
    for (std::uint64_t i = 0; i < 50; ++i) one.add(i, data[i]);
    CHECK(one.indexed_dim() == 1 && one.search(data[0], 5, 64).size() == 5 && *one.get_vector(3) == data[3]);
}

TEST(matryoshka, m05_with_sq8) {
    auto data = clustered(2000, 48, 10, 994);
    auto queries = clustered(40, 48, 10, 995);
    HnswParams p = hnsw_truncate(16);
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 500;
    HnswIndex coded(48, Metric::Cosine, p), plain(48, Metric::Cosine, hnsw_truncate(16));
    for (std::uint64_t i = 0; i < 2000; ++i) {
        coded.add(i, data[i]);
        plain.add(i, data[i]);
    }
    CHECK(coded.codec_trained() && coded.codec()->dim() == 16 && coded.get_code(3)->size() == 16);
    double overlap = 0;  // against the same truncation at full precision
    for (const auto& q : queries) {
        std::set<std::uint64_t> truth;
        for (const auto& r : plain.search(q, 10, 128)) truth.insert(r.id);
        for (const auto& r : coded.search(q, 10, 128)) overlap += double(truth.count(r.id));
    }
    CHECK(overlap / 400.0 >= 0.95);
}

TEST(matryoshka, m06_save_and_load) {
    auto data = random_vectors(400, 24, 996);
    for (Metric m : {Metric::L2, Metric::Cosine}) {
        HnswParams p = hnsw_truncate(10);
        p.quantization.codec = CodecKind::SQ8;
        p.quantization.train_after = 100;
        HnswIndex h(24, m, p);
        FlatIndex f(24, m, Schema::dynamic(), truncate_to(10));
        for (std::uint64_t i = 0; i < 400; ++i) {
            h.add(i, data[i], meta_for(i));
            f.add(i, data[i], meta_for(i));
        }
        h.remove(4);
        const std::string hb = save_bytes(h), fb = save_bytes(f);
        auto h2 = load_hnsw(hb);
        auto f2 = load_flat(fb);
        CHECK(save_bytes(*h2) == hb && save_bytes(*f2) == fb);
        CHECK(h2->indexed_dim() == 10 && f2->indexed_dim() == 10 && h2->dim() == 24 && h2->params().quantization.truncate_to == 10);
        CHECK(*h2->get_vector(5) == data[5] && *f2->get_vector(5) == data[5] && h2->codec_trained());
        CHECK(same_results(h2->search(data[9], 10, 64), h.search(data[9], 10, 64)) && same_results(f2->search(data[9], 10), f.search(data[9], 10)));
    }
}

TEST(matryoshka, m07_every_path_keeps_vectors_in_full) {
    auto data = random_vectors(900, 20, 997);
    std::map<std::uint64_t, std::vector<float>> want;
    HnswIndex h(20, Metric::Cosine, hnsw_truncate(6));
    FlatIndex f(20, Metric::L2, Schema::dynamic(), truncate_to(6));
    auto add = [&](std::uint64_t id, const std::vector<float>& v) { h.add(id, v); f.add(id, v); want[id] = v; };
    for (std::uint64_t i = 0; i < 300; ++i) add(i, data[i]);
    for (std::uint64_t i = 0; i < 300; i += 4) { h.remove(i); f.remove(i); want.erase(i); }  // Flat: swap with last
    for (std::uint64_t i = 1000; i < 1040; ++i) add(i, data[i - 700]);                       // HNSW: reused slots
    for (std::uint64_t i = 1; i < 300; i += 5)
        if (want.contains(i)) { h.update(i, data[i + 340]); f.update(i, data[i + 340]); want[i] = data[i + 340]; }
    for (std::uint64_t i = 2; i < 300; i += 9) { h.upsert(i, data[i + 600]); f.upsert(i, data[i + 600]); want[i] = data[i + 600]; }
    for (std::uint64_t i = 3; i < 300; i += 11) { h.remove(i); f.remove(i); want.erase(i); }
    std::vector<float> batch;
    for (std::uint64_t i = 0; i < 100; ++i) {
        batch.insert(batch.end(), data[800 + i].begin(), data[800 + i].end());
        want[5000 + i] = data[800 + i];
    }
    h.add_batch(id_range(5000, 50), std::span<const float>(batch.data(), 50 * 20), 1);
    h.add_batch(id_range(5050, 50), std::span<const float>(batch.data() + 50 * 20, 50 * 20), 4);
    f.add_batch(id_range(5000, 100), batch);
    auto exact = [&] {
        bool ok = h.size() == want.size() && f.size() == want.size();
        for (const auto& [id, v] : want) ok = ok && h.get_vector(id) == v && f.get_vector(id) == v;
        return ok;
    };
    CHECK(exact());
    h.compact();
    CHECK(exact() && h.search(want.begin()->second, 1, 64)[0].id == want.begin()->first);
}

TEST(matryoshka, m08_damaged_files) {
    auto data = random_vectors(10, 6, 998);
    HnswIndex h(6, Metric::Cosine, hnsw_truncate(2));
    FlatIndex f(6, Metric::L2, Schema::dynamic(), truncate_to(2));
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
    }
    // A truncation larger than the dimension, behind a valid checksum (CONF ends with
    // the truncation, 8 bytes, then the keep-full-vectors and vector-values flags, 1 byte each).
    for (int kind = 0; kind < 2; ++kind) {
        ParsedFile p = ParsedFile::parse(kind == 0 ? save_bytes(h) : save_bytes(f));
        std::string& conf = p.payload("CONF");
        poke<std::uint64_t>(conf, conf.size() - 10, 7);
        if (kind == 0) CHECK_THROWS_AS(FormatError, load_hnsw(p.assemble()));
        else CHECK_THROWS_AS(FormatError, load_flat(p.assemble()));
    }
}

TEST(matryoshka, m09_batch_and_range_searches) {
    auto data = clustered(1200, 32, 8, 999);
    const auto short_data = prefixes(data, 12);
    HnswIndex h(32, Metric::L2, hnsw_truncate(12)), reference(12, Metric::L2);
    FlatIndex f(32, Metric::L2, Schema::dynamic(), truncate_to(12));
    for (std::uint64_t i = 0; i < 1200; ++i) {
        h.add(i, data[i]);
        reference.add(i, short_data[i]);
        f.add(i, data[i]);
    }
    const auto queries = flatten(Vectors(data.begin(), data.begin() + 10));
    const auto hb = h.search_batch(queries, 8, 64, 4), fb = f.search_batch(queries, 8, 4);
    bool same = true;
    for (std::size_t q = 0; q < 10; ++q) same = same && same_results(hb[q], h.search(data[q], 8, 64)) && same_results(fb[q], f.search(data[q], 8));
    CHECK(same);
    CHECK(same_results(h.search_range(data[2], 1.0f), reference.search_range(short_data[2], 1.0f)));
}

TEST(matryoshka, m10_truncating_alone_needs_no_codec) {
    // Truncation works without a codec, and leaves the codec settings untouched.
    HnswIndex h(8, Metric::InnerProduct, hnsw_truncate(3));
    CHECK(h.codec() == nullptr && !h.codec_trained() && h.params().quantization.codec == CodecKind::None);
    for (std::uint64_t i = 0; i < 20; ++i) h.add(i, std::vector<float>{float(i), 1, 2, 3, 4, 5, 6, 7});
    CHECK(h.search(std::vector<float>{19, 1, 2, 0, 0, 0, 0, 0}, 1)[0].id == 19);
}

TEST(matryoshka, m11_out_of_memory) {
    // Adding stores the truncated vector and the full original: all or nothing.
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = random_vectors(60, 10, 1000);
    HnswIndex h(10, Metric::Cosine, hnsw_truncate(4));
    FlatIndex f(10, Metric::Cosine, Schema::dynamic(), truncate_to(4));
    for (std::uint64_t i = 0; i < 50; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    const std::string fb = save_bytes(f);
    std::uint64_t id = 500;
    CHECK(sweep_allocation_failures([&] { f.add(id, data[55]); }, [&] { CHECK(save_bytes(f) == fb); }) >= 0);  // -1: a problem
    CHECK(sweep_allocation_failures([&] { h.add(id, data[55]); }, [&] { CHECK(!h.contains(id) && h.size() == 50); }) >= 0);
    CHECK(*h.get_vector(500) == data[55] && *f.get_vector(500) == data[55]);
}
