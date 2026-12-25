/**
 * @file test_ivf.cpp
 * @brief Tests of the group "ivf" (run: test_comprehensive --group ivf).
 */
#include "helpers.h"

// ===========================================================================
// Phase Q5: IVF, an inverted file for FlatIndex (I1-I12)
// ===========================================================================

namespace {

IvfParams ivf_p(std::size_t lists, std::size_t probes = 4, std::size_t train_after = 0) {
    IvfParams p;
    p.lists = lists;
    p.probes = probes;
    p.train_after = train_after;
    return p;
}

}  // namespace

TEST(ivf, i01_untrained_scans_everything) {
    auto data = clustered(800, 16, 8, 1600);
    FlatIndex plain(16, Metric::L2), f(16, Metric::L2, Schema::dynamic(), {}, ivf_p(16));
    for (std::uint64_t i = 0; i < 800; ++i) {
        plain.add(i, data[i]);
        f.add(i, data[i]);
    }
    CHECK(!f.lists_trained() && !f.list_of(1) && f.list_sizes().empty());
    bool same = true;
    for (std::size_t q = 0; q < 10; ++q) same = same && same_results(f.search(data[q], 10), plain.search(data[q], 10));
    CHECK(same);
}

TEST(ivf, i02_training) {
    auto data = clustered(600, 8, 6, 1601);
    FlatIndex none(8, Metric::L2), autof(8, Metric::L2, Schema::dynamic(), {}, ivf_p(10, 2, 300)), f(8, Metric::L2, Schema::dynamic(), {}, ivf_p(10, 2, 0));
    CHECK_THROWS_AS(std::logic_error, none.train_lists());
    for (std::uint64_t i = 0; i < 5; ++i) f.add(i, data[i]);
    CHECK_THROWS_AS(std::invalid_argument, f.train_lists());  // fewer vectors than lists
    for (std::uint64_t i = 0; i < 600; ++i) {
        autof.add(i, data[i]);
        if (i == 298) CHECK(!autof.lists_trained());
    }
    CHECK(autof.lists_trained() && autof.list_sizes().size() == 10 && lists_consistent(autof));  // trained at 300
    for (std::uint64_t i = 5; i < 600; ++i) f.add(i, data[i]);
    CHECK(!f.lists_trained());  // 0: only explicitly
    f.train_lists();
    CHECK(lists_consistent(f));
    f.train_lists();  // again: replaces the lists
    CHECK(lists_consistent(f));
    CHECK_THROWS_AS(std::invalid_argument, FlatIndex(8, Metric::L2, Schema::dynamic(), {}, ivf_p(10, 0)));
}

TEST(ivf, i03_probing_every_list_is_exact) {
    auto data = clustered(1500, 24, 10, 1602);
    for (Metric m : kMetrics) {
        FlatIndex exact(24, m), f(24, m, Schema::dynamic(), {}, ivf_p(20, 20, 0));
        for (std::uint64_t i = 0; i < 1500; ++i) {
            exact.add(i, data[i]);
            f.add(i, data[i]);
        }
        f.train_lists();
        bool same = true;
        for (std::size_t q = 0; q < 20; ++q) same = same && same_up_to_ties(f.search(data[q * 7], 10), exact.search(data[q * 7], 10));
        CHECK(same);
    }
}

TEST(ivf, i04_recall_rises_with_probes) {
    auto data = clustered(5000, 32, 40, 1603);
    auto queries = clustered(60, 32, 40, 1604);
    FlatIndex exact(32, Metric::L2), f(32, Metric::L2, Schema::dynamic(), {}, ivf_p(64, 1, 0));
    for (std::uint64_t i = 0; i < 5000; ++i) {
        exact.add(i, data[i]);
        f.add(i, data[i]);
    }
    f.train_lists();
    std::vector<double> r;
    for (std::size_t probes : {std::size_t(1), std::size_t(4), std::size_t(16), std::size_t(64)}) {
        SearchOptions o;
        o.probes = probes;
        SearchStats st;
        o.stats = &st;
        double hit = 0, visited = 0;
        for (const auto& q : queries) {
            std::set<std::uint64_t> truth;
            for (const auto& x : exact.search(q, 10)) truth.insert(x.id);
            for (const auto& x : f.search(q, 10, o)) hit += double(truth.count(x.id));
            visited += double(st.nodes_visited);
        }
        r.push_back(hit / 600.0);
        std::printf("    probes %2zu: recall %.3f, vectors scanned %.0f of 5000\n", probes, hit / 600.0, visited / 60.0);
    }
    // Measured on this noisy synthetic data: recall rises with probes, and probing
    // every list is exact.
    CHECK(r[0] < r[1] && r[1] < r[2] && r[2] < r[3] && r[3] == 1.0 && r[2] >= 0.75);
}

TEST(ivf, i05_every_path_keeps_the_lists) {
    auto data = clustered(1500, 12, 8, 1605);
    FlatIndex f(12, Metric::L2, Schema::dynamic(), {}, ivf_p(12, 2, 200));
    for (std::uint64_t i = 0; i < 500; ++i) f.add(i, data[i], meta_for(i));
    for (std::uint64_t i = 0; i < 500; i += 4) f.remove(i);  // swap with last
    for (std::uint64_t i = 1; i < 500; i += 5) f.update(i, data[1499 - i]);  // possibly another list
    for (std::uint64_t i = 2; i < 500; i += 9) f.upsert(i, data[1000 + i]);
    f.add_batch(id_range(5000, 100), flatten(Vectors(data.begin() + 1300, data.begin() + 1400)));
    CHECK(lists_consistent(f));
    std::vector<Metadata> meta(50);
    std::atomic<bool> flag{false};
    OperationOptions o;
    o.cancel = &flag;
    o.progress = [&](std::size_t done, std::size_t) { if (done > 20) flag = true; };
    CHECK_THROWS_AS(Cancelled, f.add_batch(id_range(7000, 50), flatten(Vectors(data.begin() + 1200, data.begin() + 1250)), meta, 0, o));
    CHECK(lists_consistent(f));
    CHECK(f.remove_where(Filter::eq("category", "tech")) > 0 && lists_consistent(f));
    f.compact();
    CHECK(lists_consistent(f));
}

TEST(ivf, i06_ivf_pq) {
    auto data = clustered(4000, 64, 32, 1606);
    auto queries = clustered(50, 64, 32, 1607);
    QuantizationParams pq;
    pq.codec = CodecKind::PQ;
    pq.train_after = 1000;
    pq.rerank_factor = 16;
    FlatIndex exact(64, Metric::L2), f(64, Metric::L2, Schema::dynamic(), pq, ivf_p(32, 8, 1000));
    QuantizationParams lean_q = pq;
    lean_q.keep_full_vectors = false;
    FlatIndex lean(64, Metric::L2, Schema::dynamic(), lean_q, ivf_p(32, 8, 1000));
    for (std::uint64_t i = 0; i < 4000; ++i) {
        exact.add(i, data[i]);
        f.add(i, data[i]);
        lean.add(i, data[i]);
    }
    CHECK(f.lists_trained() && f.codec_trained() && lean.lists_trained() && !lean.has_vector_values() && lists_consistent(lean));
    double a = 0, all = 0, b = 0;
    SearchOptions every;
    every.probes = 32;
    for (const auto& q : queries) {
        std::set<std::uint64_t> truth;
        for (const auto& x : exact.search(q, 10)) truth.insert(x.id);
        for (const auto& x : f.search(q, 10)) a += double(truth.count(x.id));
        for (const auto& x : f.search(q, 10, every)) all += double(truth.count(x.id));
        for (const auto& x : lean.search(q, 10)) b += double(truth.count(x.id));
    }
    std::printf("    IVF-PQ (32 lists): re-ranked, 8 probes %.3f, all 32 probes %.3f; codes only, 8 probes %.3f\n", a / 500.0, all / 500.0, b / 500.0);
    // Two approximations stack: the probed lists, then the codes (re-ranked).
    CHECK(all / 500.0 >= 0.85 && all >= a && a / 500.0 >= 0.45 && b / 500.0 >= 0.20);
}

TEST(ivf, i07_filters_predicates_and_k) {
    auto data = clustered(2000, 16, 20, 1608);
    FlatIndex f(16, Metric::L2, Schema::dynamic(), {}, ivf_p(32, 1, 0));
    for (std::uint64_t i = 0; i < 2000; ++i) f.add(i, data[i], meta_for(i));
    f.train_lists();
    // A selective filter: one probe holds too few matches, so more lists are probed: never fewer than k results.
    const auto r = f.search(data[0], 10, with_filter(Filter::eq("category", "tech")));
    bool ok = r.size() == 10;
    for (const auto& x : r) ok = ok && x.id % 5 == 2;
    SearchOptions odd;
    odd.predicate = [](std::uint64_t id) { return id % 97 == 3; };  // about 20 vectors in total
    const auto p = f.search(data[0], 15, odd);
    ok = ok && p.size() == 15;
    for (const auto& x : p) ok = ok && x.id % 97 == 3;
    CHECK(ok && f.search(data[0], 5000).size() == 2000);  // more than exists: everything
    SearchStats st;
    SearchOptions late;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    late.probes = 32;
    late.stats = &st;
    (void)f.search(data[0], 10, late);
    CHECK(st.stopped_early && st.nodes_visited < 2000);
}

TEST(ivf, i08_batch_and_range) {
    auto data = clustered(1000, 16, 10, 1609);
    FlatIndex f(16, Metric::Cosine, Schema::dynamic(), {}, ivf_p(10, 3, 0)), exact(16, Metric::Cosine);
    for (std::uint64_t i = 0; i < 1000; ++i) {
        f.add(i, data[i]);
        exact.add(i, data[i]);
    }
    f.train_lists();
    const auto queries = flatten(Vectors(data.begin(), data.begin() + 12));
    const auto batch = f.search_batch(queries, 8, 4);
    bool same = true;
    for (std::size_t q = 0; q < 12; ++q) same = same && same_results(batch[q], f.search(data[q], 8));
    CHECK(same && same_results(f.search_range(data[3], 0.05f), exact.search_range(data[3], 0.05f)));  // range: exact
}

TEST(ivf, i09_save_and_load) {
    auto data = clustered(700, 12, 8, 1610);
    for (bool trained : {false, true}) {
        FlatIndex f(12, Metric::InnerProduct, Schema::dynamic(), {}, ivf_p(9, 3, trained ? 100 : 0));
        for (std::uint64_t i = 0; i < 700; ++i) f.add(i, data[i]);
        f.remove(5);
        const std::string bytes = save_bytes(f);
        auto f2 = load_flat(bytes);
        CHECK(save_bytes(*f2) == bytes && f2->lists_trained() == trained && f2->ivf().lists == 9 && f2->ivf().probes == 3);
        CHECK(same_results(f2->search(data[1], 10), f.search(data[1], 10)));
        if (trained) CHECK(f2->list_sizes() == f.list_sizes() && lists_consistent(*f2));
    }
}

TEST(ivf, i10_damaged_and_invalid_files) {
    auto data = random_vectors(40, 4, 1611);
    FlatIndex f(4, Metric::L2, Schema::dynamic(), {}, ivf_p(3, 2, 0));
    for (std::uint64_t i = 0; i < 40; ++i) f.add(i, data[i]);
    f.train_lists();
    const std::string bytes = save_bytes(f);
    std::size_t rejected = 0, tried = 0;
    for (std::size_t len = 0; len < bytes.size(); ++len, ++tried) {
        try { (void)load_flat(bytes.substr(0, len)); } catch (const FormatError&) { ++rejected; }
    }
    for (std::size_t i = 0; i < bytes.size(); ++i, ++tried) {
        std::string damaged = bytes;
        damaged[i] = char(damaged[i] ^ (1 << (i % 8)));
        try { (void)load_flat(damaged); } catch (const FormatError&) { ++rejected; }
    }
    CHECK(rejected == tried);
    // IVFL: lists (8), probes (8), train_after (8), trained (1), trained lists (8), centroids (3 x 4 x 4), list numbers.
    const ParsedFile base = ParsedFile::parse(bytes);
    const std::vector<std::function<void(std::string&)>> edits = {
        [](std::string& p) { poke<std::uint64_t>(p, 8, 0); },                // probes 0
        [](std::string& p) { poke<std::uint8_t>(p, 24, 2); },                // training flag 2
        [](std::string& p) { poke<std::uint64_t>(p, 25, 0); },               // no trained lists
        [](std::string& p) { poke<std::uint64_t>(p, 25, 4); },               // more trained lists than configured
        [](std::string& p) { poke<float>(p, 33 + 4, kNaN); },                // a centroid that is not finite
        [](std::string& p) { poke<std::uint32_t>(p, p.size() - 4, 3); },     // a vector in list 3 of 3
        [](std::string& p) { p.resize(p.size() - 4); },                      // one list number missing
    };
    for (const auto& edit : edits) {
        ParsedFile e = base;
        edit(e.payload("IVFL"));
        CHECK_THROWS_AS(FormatError, load_flat(e.assemble()));
    }
}

TEST(ivf, i11_searching_while_lists_are_trained) {
    auto data = clustered(1500, 8, 10, 1612);
    FlatIndex f(8, Metric::L2, Schema::dynamic(), {}, ivf_p(16, 4, 800));
    for (std::uint64_t i = 0; i < 400; ++i) f.add(i, data[i]);
    std::atomic<bool> stop{false};
    Problems p;
    with_watchdog(120, "i11", [&] {
        std::thread writer([&] {
            for (std::uint64_t i = 400; i < 1500; ++i) f.add(i, data[i]);  // trains the lists at 800
            stop = true;
        });
        run_threads(3, [&](std::size_t t) {
            std::size_t q = t;
            while (!stop) check_results(f.search(data[q++ % 1500], 10), 1500, p);
        });
        writer.join();
    });
    CHECK(p.total() == 0 && lists_consistent(f));
}

TEST(ivf, i12_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(400, 8, 6, 1613);
    FlatIndex f(8, Metric::L2, Schema::dynamic(), {}, ivf_p(8, 2, 0));
    for (std::uint64_t i = 0; i < 300; ++i) f.add(i, data[i]);
    const std::string untrained = save_bytes(f);
    CHECK(sweep_allocation_failures([&] { f.train_lists(); }, [&] { CHECK(save_bytes(f) == untrained && !f.lists_trained()); }) > 0);
    const std::string trained = save_bytes(f);
    std::uint64_t id = 900;
    CHECK(sweep_allocation_failures([&] { f.add(id, data[350]); }, [&] { CHECK(save_bytes(f) == trained); }) > 0);
    CHECK(sweep_allocation_failures([&] { (void)f.update(3, data[360]); }, [&] { CHECK(lists_consistent(f)); }) >= 0);
    CHECK(lists_consistent(f) && f.contains(900));
}
