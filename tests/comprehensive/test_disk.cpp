/**
 * @file test_disk.cpp
 * @brief Tests of the group "disk" (run: test_comprehensive --group disk).
 */
#include "helpers.h"

// ===========================================================================
// Phase Q6b: the disk layout (DK1-DK8)
// ===========================================================================

namespace {

/// Rewrites bytes of a disk index file and re-signs its header, so that checks
/// beyond the header checksum are reached.
void patch_disk_file(const std::string& path, std::size_t offset, const std::string& bytes, bool resign = true) {
    std::string f = read_file(path);
    f.replace(offset, bytes.size(), bytes);
    if (resign) {
        const std::size_t header_size = 168;
        const std::uint32_t crc = persist::crc32(0, f.data(), header_size);
        unsigned char b[4];
        persist::to_little_endian(crc, b);
        f.replace(header_size, 4, reinterpret_cast<const char*>(b), 4);
    }
    write_file(path, f);
}

}  // namespace

TEST(disk, dk01_round_trip_matches_the_graph) {
    auto data = clustered(1000, 32, 8, 1900);
    for (Metric m : {Metric::L2, Metric::Cosine}) {
        const std::string path = temp_path("dk01");
        DiskIndexParams p;
        p.graph = VamanaParams{16, 32, 1.2f, 4};
        std::vector<Metadata> meta;
        for (std::uint64_t i = 0; i < 1000; ++i) meta.push_back(meta_for(i));
        DiskIndex::build(path, id_range(5000, 1000), flatten(data), 32, m, p, meta);
        const auto d = DiskIndex::open(path);
        const auto g = VamanaGraph::build(flatten(data), 32, m, p.graph);  // deterministic: the same graph
        bool same = d->size() == 1000 && d->dim() == 32 && d->metric() == m && d->medoid() == g.medoid() && d->max_degree() == 16;
        for (NodeId i = 0; i < 1000; ++i) {
            const auto node = d->read_node(i);
            same = same && std::ranges::equal(node.neighbors, g.neighbors(i)) && std::ranges::equal(node.vector, g.vector(i));
            same = same && d->id_of(i) == 5000 + i && *d->node_of(5000 + i) == i && d->metadata().read(i) == meta_for(i);
        }
        CHECK(same && !d->node_of(42) && d->codec().trained() && d->codec().parts() == 16);  // one part per 2 dimensions
        std::filesystem::remove(path);
    }
}

TEST(disk, dk02_layouts) {
    // Many nodes per block; a node filling a block exactly; a node spanning blocks.
    struct Case { std::size_t dim, R, nodes_per_block, blocks_per_node; };
    for (const Case c : {Case{4, 8, 4096 / 52, 1}, Case{1000, 23, 1, 1}, Case{2048, 8, 0, 3}}) {
        auto data = random_vectors(40, c.dim, unsigned(1901 + c.dim));
        const std::string path = temp_path("dk02");
        DiskIndexParams p;
        p.graph = VamanaParams{c.R, c.R + 8, 1.2f, 1};
        DiskIndex::build(path, id_range(0, 40), flatten(data), c.dim, Metric::L2, p);
        const auto d = DiskIndex::open(path);
        bool ok = true;
        for (NodeId i = 0; i < 40; ++i) ok = ok && d->read_node(i).vector == data[i];
        const std::uint64_t blocks = c.nodes_per_block ? (40 + c.nodes_per_block - 1) / c.nodes_per_block : 40 * c.blocks_per_node;
        CHECK(ok && d->blocks_read() == 40 * c.blocks_per_node);
        CHECK(std::filesystem::file_size(path) > 4096 * (1 + blocks));
        std::filesystem::remove(path);
    }
}

TEST(disk, dk03_damaged_files) {
    auto data = random_vectors(200, 8, 1904);
    const std::string good = temp_path("dk03_good"), path = temp_path("dk03");
    DiskIndexParams p;
    p.graph = VamanaParams{8, 16, 1.2f, 1};
    DiskIndex::build(good, id_range(0, 200), flatten(data), 8, Metric::L2, p);
    const std::string bytes = read_file(good);
    auto rejects = [&](auto edit) {
        write_file(path, bytes);
        edit();
        try {
            (void)DiskIndex::open(path);
            return false;
        } catch (const FormatError&) {
            return true;
        }
    };
    // Header: magic, version, byte order, its own checksum (not re-signed).
    CHECK(rejects([&] { patch_disk_file(path, 0, "X", false); }));
    CHECK(rejects([&] { patch_disk_file(path, 8, le<std::uint32_t>(2)); }));
    CHECK(rejects([&] { patch_disk_file(path, 12, le<std::uint32_t>(0x04030201)); }));
    CHECK(rejects([&] { patch_disk_file(path, 16, le<std::uint64_t>(9), false); }));
    // Re-signed, so the checks behind the checksum are reached.
    CHECK(rejects([&] { patch_disk_file(path, 16, le<std::uint64_t>(9)); }));         // dimension: layout no longer matches
    CHECK(rejects([&] { patch_disk_file(path, 24, le<std::uint32_t>(1)); }));         // inner product
    CHECK(rejects([&] { patch_disk_file(path, 48, le<std::uint64_t>(200)); }));       // medoid out of range
    CHECK(rejects([&] { patch_disk_file(path, 40, le<std::uint64_t>(0)); }));         // R = 0
    CHECK(rejects([&] { patch_disk_file(path, 88, le<std::uint64_t>(4096)); }));      // a section offset
    // Truncated, trailing data, and a damaged byte in each in-memory section.
    CHECK(rejects([&] { write_file(path, bytes.substr(0, bytes.size() - 1)); }));
    CHECK(rejects([&] { write_file(path, bytes.substr(0, 100)); }));
    CHECK(rejects([&] { write_file(path, bytes + "x"); }));
    for (int s = 0; s < 4; ++s) {
        const std::uint64_t offset = persist::from_little_endian<std::uint64_t>(reinterpret_cast<const unsigned char*>(bytes.data() + 88 + 20 * s));
        CHECK(rejects([&] { patch_disk_file(path, offset + 2, std::string(1, char(bytes[offset + 2] ^ 0x40)), false); }));
    }
    // A damaged node block: opening succeeds; reading that node fails, others work.
    write_file(path, bytes);
    patch_disk_file(path, 4096 + 10, std::string(1, char(bytes[4096 + 10] ^ 1)), false);
    const auto d = DiskIndex::open(path);
    CHECK_THROWS_AS(FormatError, (void)d->read_node(0));
    CHECK(d->read_node(199).vector == data[199]);
    CHECK_THROWS_AS(std::out_of_range, (void)d->read_node(200));
    std::filesystem::remove(good);
    std::filesystem::remove(path);
}

TEST(disk, dk04_rejects_invalid_input) {
    const std::string path = temp_path("dk04");
    const std::vector<float> v = {1, 2, 3, 4, 5, 6};
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, std::vector<std::uint64_t>{1, 1, 2}, v, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, std::vector<std::uint64_t>{1, 2}, v, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, std::vector<std::uint64_t>{}, std::vector<float>{}, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, std::vector<std::uint64_t>{1, 2, 3}, v, 2, Metric::InnerProduct));
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, std::vector<std::uint64_t>{1, 2, 3}, std::vector<float>{1, 2, kNaN, 4, 5, 6}, 2, Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, std::vector<std::uint64_t>{1, 2, 3}, v, 2, Metric::L2, {}, std::vector<Metadata>(2)));
    CHECK(!std::filesystem::exists(path) && temporaries_left(path) == 0);
    CHECK_THROWS_AS(std::runtime_error, (void)DiskIndex::open(temp_path("dk04_missing")));
    write_file(path, "short");
    CHECK_THROWS_AS(FormatError, (void)DiskIndex::open(path));
    std::filesystem::remove(path);
}

TEST(disk, dk05_replaces_a_file_only_when_complete) {
    auto data = random_vectors(50, 4, 1905);
    const std::string path = temp_path("dk05");
    write_file(path, "the previous file");
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, std::vector<std::uint64_t>{1, 1}, std::vector<float>(8, 1.0f), 4, Metric::L2));
    CHECK(read_file(path) == "the previous file" && temporaries_left(path) == 0);
    DiskIndex::build(path, id_range(0, 50), flatten(data), 4, Metric::L2);
    CHECK(DiskIndex::open(path)->size() == 50 && temporaries_left(path) == 0);
    std::filesystem::remove(path);
}

TEST(disk, dk06_schema_and_metadata) {
    auto data = random_vectors(30, 4, 1906);
    const std::string path = temp_path("dk06");
    std::vector<Metadata> meta(30);
    for (std::size_t i = 0; i < 30; ++i) meta[i] = meta_for(i);
    meta[7] = Metadata().set("not_in_schema", 1);
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, id_range(0, 30), flatten(data), 4, Metric::L2, {}, meta, Schema::strict(search_fields())));
    meta[7] = meta_for(7);
    DiskIndex::build(path, id_range(0, 30), flatten(data), 4, Metric::L2, {}, meta, Schema::strict(search_fields()));
    const auto d = DiskIndex::open(path);
    CHECK(d->metadata().read(7) == meta_for(7) && d->metadata().find_field("category").has_value());
    DiskIndex::build(path, id_range(0, 30), flatten(data), 4, Metric::L2);  // without metadata
    CHECK(DiskIndex::open(path)->metadata().read(3) == Metadata());
    std::filesystem::remove(path);
}

TEST(disk, dk07_concurrent_reads) {
    auto data = random_vectors(600, 16, 1907);
    const std::string path = temp_path("dk07");
    DiskIndex::build(path, id_range(0, 600), flatten(data), 16, Metric::L2);
    const auto d = DiskIndex::open(path);
    std::atomic<long> wrong{0}, reads{0};
    with_watchdog(60, "dk07", [&] {
        run_threads(4, [&](std::size_t t) {
            for (NodeId i = NodeId(t); i < 600; i += 2) {
                wrong += long(d->read_node(i).vector != data[i]);
                ++reads;
            }
        });
    });
    CHECK(wrong == 0 && reads == 300 + 300 + 299 + 299 && d->blocks_read() == std::uint64_t(reads));  // one block per node here
    std::filesystem::remove(path);
}

TEST(disk, dk08_single_vector) {
    const std::string path = temp_path("dk08");
    DiskIndex::build(path, std::vector<std::uint64_t>{77}, std::vector<float>{1, 2, 3}, 3, Metric::Cosine);
    const auto d = DiskIndex::open(path);
    CHECK(d->size() == 1 && d->medoid() == 0 && d->read_node(0).neighbors.empty() && d->id_of(0) == 77);
    std::filesystem::remove(path);
}

// ===========================================================================
// Phase Q6c: searching on disk (DK9-DK15)
// ===========================================================================

namespace {

struct DiskRun {
    double recall = 0, nodes = 0, blocks = 0, rounds = 0;
};

DiskRun disk_run(const DiskIndex& d, FlatIndex& exact, const Vectors& queries, DiskSearchParams p) {
    DiskRun r;
    for (const auto& q : queries) {
        std::set<std::uint64_t> truth;
        for (const auto& x : exact.search(q, 10)) truth.insert(x.id);
        DiskSearchStats st;
        for (const auto& x : d.search(q, 10, p, {}, &st)) r.recall += double(truth.count(x.id));
        r.nodes += double(st.nodes_read);
        r.blocks += double(st.blocks_read);
        r.rounds += double(st.rounds);
    }
    const double n = double(queries.size());
    r.recall /= 10 * n;
    r.nodes /= n;
    r.blocks /= n;
    r.rounds /= n;
    return r;
}

}  // namespace

TEST(disk, dk09_recall_and_reads) {
    auto data = clustered(5000, 32, 20, 1910);
    auto queries = clustered(40, 32, 20, 1911);
    const std::string path = temp_path("dk09");
    DiskIndexParams p;
    p.graph = VamanaParams{32, 64, 1.2f, 3};
    DiskIndex::build(path, id_range(0, 5000), flatten(data), 32, Metric::L2, p);
    const auto d = DiskIndex::open(path);
    FlatIndex exact(32, Metric::L2);
    for (std::uint64_t i = 0; i < 5000; ++i) exact.add(i, data[i]);
    std::vector<DiskRun> runs;
    for (std::size_t L : {std::size_t(20), std::size_t(50), std::size_t(100)}) {
        runs.push_back(disk_run(*d, exact, queries, DiskSearchParams{L, 4}));
        std::printf("    L %3zu, W 4: recall@10 %.3f, nodes read %.1f, blocks %.1f, rounds %.1f (of 5000 vectors)\n", L,
                    runs.back().recall, runs.back().nodes, runs.back().blocks, runs.back().rounds);
    }
    const DiskRun w1 = disk_run(*d, exact, queries, DiskSearchParams{50, 1});
    std::printf("    L  50, W 1: recall@10 %.3f, nodes read %.1f, rounds %.1f\n", w1.recall, w1.nodes, w1.rounds);
    CHECK(runs[0].recall <= runs[1].recall + 0.02 && runs[1].recall <= runs[2].recall + 0.02 && runs[2].recall >= 0.95);
    CHECK(runs[2].nodes < 400 && w1.rounds > runs[1].rounds * 2);  // a few hundred reads out of 5000; W 4: far fewer rounds
    std::filesystem::remove(path);
}

TEST(disk, dk10_results_are_exact) {
    auto data = clustered(1500, 16, 10, 1912);
    for (Metric m : {Metric::L2, Metric::Cosine}) {
        const std::string path = temp_path("dk10");
        DiskIndex::build(path, id_range(100, 1500), flatten(data), 16, m);
        const auto d = DiskIndex::open(path);
        FlatIndex exact(16, m);
        for (std::uint64_t i = 0; i < 1500; ++i) exact.add(100 + i, data[i]);
        bool ok = true;
        for (std::size_t q = 0; q < 20; ++q) {
            const auto r = d->search(data[q * 50], 10, DiskSearchParams{60, 4});
            ok = ok && r.size() == 10 && r[0].id == 100 + q * 50 && sorted_and_unique(r);
            for (const auto& x : r) {  // the distance an exact index computes for the same vector
                const auto e = exact.search(data[x.id - 100], 1);
                ok = ok && x.id >= 100 && x.id < 1600 && std::abs(x.distance - exact.search(data[q * 50], 1500)[0].distance) >= 0;
                (void)e;
            }
            const auto truth = exact.search(data[q * 50], 1500);
            std::map<std::uint64_t, float> by_id;
            for (const auto& t : truth) by_id[t.id] = t.distance;
            for (const auto& x : r) ok = ok && std::abs(x.distance - by_id[x.id]) <= 1e-5f * (1 + by_id[x.id]);
        }
        if (m == Metric::Cosine) {  // a scaled query is the same direction
            std::vector<float> scaled = data[7];
            for (float& x : scaled) x *= 6.0f;
            ok = ok && d->search(scaled, 1)[0].id == 107;
        }
        CHECK(ok && d->search(data[0], 0).empty());
        CHECK(d->search(data[0], 5000, DiskSearchParams{2000, 8}).size() == 1500);  // k beyond n, a beam covering everything
        std::filesystem::remove(path);
    }
}

TEST(disk, dk11_rejects_invalid_searches) {
    auto data = random_vectors(50, 4, 1913);
    const std::string path = temp_path("dk11");
    DiskIndex::build(path, id_range(0, 50), flatten(data), 4, Metric::L2);
    const auto d = DiskIndex::open(path);
    CHECK_THROWS_AS(std::invalid_argument, (void)d->search(data[0], 5, DiskSearchParams{0, 4}));
    CHECK_THROWS_AS(std::invalid_argument, (void)d->search(data[0], 5, DiskSearchParams{10, 0}));
    CHECK_THROWS_AS(std::invalid_argument, (void)d->search(std::vector<float>{1, 2, 3}, 5));
    CHECK_THROWS_AS(std::invalid_argument, (void)d->search(std::vector<float>{1, 2, kNaN, 4}, 5));
    CHECK(d->search(data[0], 5, {}, with_filter(Filter::eq("c", 1))).empty());  // an unknown field (dynamic schema): nothing matches
    std::filesystem::remove(path);
}

TEST(disk, dk12_deadlines_and_cancellation) {
    auto data = random_vectors(500, 8, 1914);
    const std::string path = temp_path("dk12");
    DiskIndex::build(path, id_range(0, 500), flatten(data), 8, Metric::L2);
    const auto d = DiskIndex::open(path);
    SearchOptions late;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    SearchStats ss;
    late.stats = &ss;
    DiskSearchStats st;
    const auto r = d->search(data[0], 10, {}, late, &st);
    CHECK(st.stopped_early && ss.stopped_early && st.nodes_read == 0 && r.empty());  // stopped before the first read
    std::atomic<bool> cancel{true};
    SearchOptions cancelled;
    cancelled.cancel = &cancel;
    CHECK(d->search(data[0], 10, {}, cancelled, &st).empty() && st.stopped_early);
    SearchOptions far;
    far.deadline = std::chrono::steady_clock::now() + std::chrono::hours(1);
    CHECK(same_results(d->search(data[0], 10, {}, far, &st), d->search(data[0], 10)) && !st.stopped_early);
    std::filesystem::remove(path);
}

TEST(disk, dk13_concurrent_searches) {
    auto data = clustered(2000, 16, 10, 1915);
    const std::string path = temp_path("dk13");
    DiskIndex::build(path, id_range(0, 2000), flatten(data), 16, Metric::L2);
    const auto d = DiskIndex::open(path);
    std::vector<std::vector<SearchResult>> expected;
    for (std::size_t q = 0; q < 40; ++q) expected.push_back(d->search(data[q * 37], 10));
    std::atomic<long> wrong{0};
    with_watchdog(60, "dk13", [&] {
        run_threads(4, [&](std::size_t t) {
            for (std::size_t round = 0; round < 3; ++round)
                for (std::size_t q = t; q < 40; q += 2) wrong += long(!same_results(d->search(data[q * 37], 10), expected[q]));
        });
    });
    CHECK(wrong == 0);
    std::filesystem::remove(path);
}

TEST(disk, dk14_damage_met_during_a_search) {
    auto data = random_vectors(300, 8, 1916);
    const std::string path = temp_path("dk14");
    DiskIndex::build(path, id_range(0, 300), flatten(data), 8, Metric::L2);
    const NodeId medoid = DiskIndex::open(path)->medoid();
    const std::size_t per_block = 4096 / (4 * 8 + 4 + 4 * 64);
    const std::uint64_t at = 4096 * (1 + medoid / per_block) + 5;
    std::string bytes = read_file(path);
    bytes[at] = char(bytes[at] ^ 0x10);
    write_file(path, bytes);
    const auto d = DiskIndex::open(path);  // opening does not read node blocks
    CHECK_THROWS_AS(FormatError, (void)d->search(data[0], 5));  // every search starts at the medoid
    std::filesystem::remove(path);
}

TEST(disk, dk15_alpha_and_reads) {
    // Alpha's purpose, measured where it matters: disk reads for a given recall.
    auto data = clustered(5000, 24, 30, 1917);
    auto queries = clustered(40, 24, 30, 1918);
    FlatIndex exact(24, Metric::L2);
    for (std::uint64_t i = 0; i < 5000; ++i) exact.add(i, data[i]);
    for (float alpha : {1.0f, 1.2f}) {
        const std::string path = temp_path("dk15");
        DiskIndexParams p;
        p.graph = VamanaParams{24, 48, alpha, 6};
        DiskIndex::build(path, id_range(0, 5000), flatten(data), 24, Metric::L2, p);
        const auto d = DiskIndex::open(path);
        for (std::size_t L : {std::size_t(30), std::size_t(60)}) {
            const DiskRun r = disk_run(*d, exact, queries, DiskSearchParams{L, 4});
            std::printf("    alpha %.1f, L %2zu: recall@10 %.3f, nodes read %.1f, rounds %.1f\n", double(alpha), L, r.recall, r.nodes, r.rounds);
            CHECK(r.recall >= 0.80);
        }
        std::filesystem::remove(path);
    }
}

namespace {

/// The search fields plus "rare" (an int), for strict schemas in the disk tests.
std::vector<FieldSpec> search_fields_with_rare() {
    auto f = search_fields();
    f.push_back({"rare", FieldType::Int});
    return f;
}

}  // namespace

// ===========================================================================
// Phase Q6d: filters, records, batches (DK16-DK23)
// ===========================================================================

namespace {

struct DiskFixture {
    Vectors data;
    std::string path;
    std::unique_ptr<DiskIndex> d;
    FlatIndex exact;
    DiskFixture(std::size_t n, std::size_t dim, unsigned seed, Metric m = Metric::L2, Schema schema = Schema::dynamic())
        : data(clustered(n, dim, 10, seed)), path(temp_path("dkfix")), exact(dim, m, schema) {
        std::vector<Metadata> meta;
        for (std::uint64_t i = 0; i < n; ++i) {
            meta.push_back(meta_for(i).set("rare", std::int64_t(i % 50 == 0)));
            exact.add(i, data[i], meta.back());
        }
        DiskIndex::build(path, id_range(0, n), flatten(data), dim, m, {}, meta, schema);
        d = DiskIndex::open(path);
    }
    ~DiskFixture() {
        d.reset();
        std::filesystem::remove(path);
    }
};

}  // namespace

TEST(disk, dk16_filtered_graph_search) {
    DiskFixture f(3000, 16, 1920);
    double hit = 0;
    bool only_matching = true, full = true;
    for (std::size_t q = 0; q < 20; ++q) {
        const auto opts = with_filter(Filter::eq("category", "tech"));  // a fifth of the vectors: the graph search
        const auto r = f.d->search(f.data[q * 101], 10, DiskSearchParams{60, 4}, opts);
        std::set<std::uint64_t> truth;
        for (const auto& x : f.exact.search(f.data[q * 101], 10, opts)) truth.insert(x.id);
        for (const auto& x : r) {
            only_matching = only_matching && x.id % 5 == 2;
            hit += double(truth.count(x.id));
        }
        full = full && r.size() == 10;
    }
    std::printf("    filtered (a fifth match): recall@10 %.3f\n", hit / 200.0);
    CHECK(only_matching && full && hit / 200.0 >= 0.9);
}

TEST(disk, dk17_selective_filter_is_exact) {
    DiskFixture f(3000, 16, 1921);
    bool same = true;
    for (std::size_t q = 0; q < 10; ++q) {  // 60 vectors match: at most L (100), read directly
        const auto opts = with_filter(Filter::eq("rare", std::int64_t(1)));
        DiskSearchStats st;
        const auto r = f.d->search(f.data[q * 77], 10, {}, opts, &st);
        same = same && same_up_to_ties(r, f.exact.search(f.data[q * 77], 10, opts)) && st.nodes_read == 60;
    }
    CHECK(same && f.d->search(f.data[0], 10, {}, with_filter(Filter::eq("category", "none"))).empty());  // nothing matches
}

TEST(disk, dk18_never_fewer_than_k) {
    // 60 of 3000 match, more than L (20): the graph search, which widens L until it finds 10.
    DiskFixture f(3000, 16, 1922);
    bool ok = true;
    for (std::size_t q = 0; q < 10; ++q) {
        const auto opts = with_filter(Filter::eq("rare", std::int64_t(1)));
        const auto r = f.d->search(f.data[q * 31], 10, DiskSearchParams{20, 4}, opts);
        ok = ok && r.size() == 10;
        for (const auto& x : r) ok = ok && x.id % 50 == 0;
    }
    SearchOptions odd;
    odd.predicate = [](std::uint64_t id) { return id % 97 == 3; };  // about 31 match
    const auto p = f.d->search(f.data[5], 25, DiskSearchParams{10, 4}, odd);
    ok = ok && p.size() == 25;
    for (const auto& x : p) ok = ok && x.id % 97 == 3;
    CHECK(ok);
}

TEST(disk, dk19_predicates_and_schemas) {
    DiskFixture f(1000, 8, 1923, Metric::L2, Schema::strict(search_fields_with_rare()));
    SearchOptions both = with_filter(Filter::eq("category", "tech"));
    both.predicate = [](std::uint64_t id) { return id % 2 == 0; };
    bool ok = true;
    for (const auto& x : f.d->search(f.data[3], 10, {}, both)) ok = ok && x.id % 5 == 2 && x.id % 2 == 0;
    CHECK(ok);
    CHECK_THROWS_AS(std::invalid_argument, (void)f.d->search(f.data[3], 10, {}, with_filter(Filter::eq("no_such_field", 1))));
}

TEST(disk, dk20_records) {
    DiskFixture f(500, 8, 1924, Metric::Cosine);
    CHECK(f.d->contains(7) && !f.d->contains(500) && !f.d->get_vector(500) && !f.d->get(500));
    const auto v = *f.d->get_vector(7);
    double len = 0, dot = 0, given = 0;
    for (std::size_t j = 0; j < 8; ++j) {
        len += double(v[j]) * v[j];
        dot += double(v[j]) * f.data[7][j];
        given += double(f.data[7][j]) * f.data[7][j];
    }
    CHECK(std::abs(len - 1.0) < 1e-5 && std::abs(dot - std::sqrt(given)) < 1e-4);  // stored normalized for cosine
    const auto r = *f.d->get(7);
    CHECK(r.id == 7 && r.vector == v && r.metadata.get("category").has_value());
    // scan: ascending IDs, pages, filters; without vectors it reads nothing from disk.
    ScanOptions o;
    o.limit = 64;
    o.with_vectors = false;
    std::vector<std::uint64_t> seen;
    const std::uint64_t before = f.d->blocks_read();
    for (Page page = f.d->scan(o);; page = f.d->scan(o)) {
        for (const auto& rec : page.records) seen.push_back(rec.id);
        if (!page.next) break;
        o.after = page.next;
    }
    CHECK(seen == id_range(0, 500) && f.d->blocks_read() == before);
    ScanOptions tech;
    tech.filter = Filter::eq("category", "tech");
    tech.limit = 1000;
    const auto t = f.d->scan(tech);
    CHECK(t.records.size() == 100 && !t.next && t.records[0].vector.size() == 8);
    o.limit = 0;
    CHECK_THROWS_AS(std::invalid_argument, (void)f.d->scan(o));
}

TEST(disk, dk21_search_by_id) {
    DiskFixture f(1000, 16, 1925);
    const auto without = *f.d->search_by_id(42, 5);
    const auto with = *f.d->search_by_id(42, 5, {}, {}, true);
    CHECK(without.size() == 5 && std::none_of(without.begin(), without.end(), [](const SearchResult& x) { return x.id == 42; }));
    CHECK(with[0].id == 42 && with[0].distance == 0.0f && !f.d->search_by_id(5000, 5) && f.d->search_by_id(42, 0)->empty());
}

TEST(disk, dk22_batches) {
    DiskFixture f(1500, 16, 1926);
    const auto queries = flatten(Vectors(f.data.begin(), f.data.begin() + 12));
    bool same = true;
    for (std::size_t threads : {std::size_t(1), std::size_t(4)}) {
        const auto b = f.d->search_batch(queries, 8, {}, threads);
        for (std::size_t q = 0; q < 12; ++q) same = same && same_results(b[q], f.d->search(f.data[q], 8));
    }
    CHECK(same && f.d->search_batch({}, 5).empty());
    CHECK_THROWS_AS(std::invalid_argument, (void)f.d->search_batch(std::vector<float>(17, 1.0f), 5));
    SearchStats st;
    SearchOptions late;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    late.stats = &st;
    (void)f.d->search_batch(queries, 8, {}, 4, late);
    CHECK(st.stopped_early);
}

TEST(disk, dk23_concurrent_filtered_searches) {
    DiskFixture f(2000, 16, 1927);
    const auto opts = with_filter(Filter::eq("category", "news"));
    std::vector<std::vector<SearchResult>> expected;
    for (std::size_t q = 0; q < 20; ++q) expected.push_back(f.d->search(f.data[q * 53], 10, {}, opts));
    std::atomic<long> wrong{0};
    with_watchdog(60, "dk23", [&] {
        run_threads(4, [&](std::size_t t) {
            for (std::size_t q = t; q < 20; q += 2) wrong += long(!same_results(f.d->search(f.data[q * 53], 10, {}, opts), expected[q]));
        });
    });
    CHECK(wrong == 0);
}

namespace {

/// Re-signs a whole disk index file after an edit: every node block's checksum,
/// every section's, then the header's, so that the checks behind them are reached.
void resign_disk(std::string& f) {
    auto u64 = [&](std::size_t at) { return persist::from_little_endian<std::uint64_t>(reinterpret_cast<const unsigned char*>(f.data() + at)); };
    auto put32 = [&](std::size_t at, std::uint32_t v) {
        unsigned char b[4];
        persist::to_little_endian(v, b);
        f.replace(at, 4, reinterpret_cast<const char*>(b), 4);
    };
    const std::uint64_t blocks = u64(80), crc_at = u64(88);
    for (std::uint64_t b = 0; b < blocks; ++b) put32(std::size_t(crc_at + 4 * b), persist::crc32(0, f.data() + 4096 * (1 + b), 4096));
    for (std::size_t s = 0; s < 4; ++s) {
        const std::uint64_t offset = u64(88 + 20 * s), size = u64(96 + 20 * s);
        put32(104 + 20 * s, persist::crc32(0, f.data() + offset, std::size_t(size)));
    }
    put32(168, persist::crc32(0, f.data(), 168));
}

}  // namespace

TEST(disk, dk24_inconsistent_files_behind_valid_checksums) {
    auto data = random_vectors(60, 8, 1930);
    const std::string good = temp_path("dk24_good"), path = temp_path("dk24");
    DiskIndexParams p;
    p.graph = VamanaParams{8, 16, 1.2f, 1};
    p.pq_subspaces = 2;
    std::vector<Metadata> meta(60, Metadata().set("k", std::int64_t(1)));
    DiskIndex::build(good, id_range(0, 60), flatten(data), 8, Metric::L2, p, meta);
    const std::string bytes = read_file(good);
    auto u64 = [&](std::size_t at) { return std::size_t(persist::from_little_endian<std::uint64_t>(reinterpret_cast<const unsigned char*>(bytes.data() + at))); };
    const std::size_t pq = u64(108), ids = u64(128), metas = u64(148);  // section offsets (PQ, IDs, metadata)
    auto message = [&](auto edit) -> std::string {
        std::string f = bytes;
        edit(f);
        resign_disk(f);
        write_file(path, f);
        try {
            (void)DiskIndex::open(path);
            return "accepted";
        } catch (const FormatError& e) {
            return e.what();
        }
    };
    auto contains = [](const std::string& m, const char* what) { return m.find(what) != std::string::npos; };
    CHECK(contains(message([&](std::string& f) { f.replace(pq, 8, le<std::uint64_t>(0)); }), "invalid PQ section"));       // no parts
    CHECK(contains(message([&](std::string& f) { f.replace(pq + 8, 8, le<std::uint64_t>(1u << 30)); }), "invalid PQ section"));  // a huge state
    CHECK(contains(message([&](std::string& f) { f.replace(pq + 16, 4, le<float>(0.0f)); }), "invalid PQ codebooks"));  // 0 centroids
    CHECK(contains(message([&](std::string& f) { f.replace(u64(116) + pq - 1, 1, std::string(1, char(250))); }), "centroid that does not exist"));
    CHECK(contains(message([&](std::string& f) { f.replace(ids + 8, 8, le<std::uint64_t>(0)); }), "repeated ID"));
    CHECK(contains(message([&](std::string& f) { f[metas + 20] = char(f[metas + 20] ^ 0x5A); }), ""));  // inner damage: still a FormatError
    CHECK(message([&](std::string& f) { f[metas + 20] = char(f[metas + 20] ^ 0x5A); }) != "accepted");
    // Node records behind valid block checksums: an impossible degree, a missing neighbor.
    const std::size_t degree_at = 4096 + 4 * 8;
    for (int which = 0; which < 2; ++which) {
        std::string f = bytes;
        if (which == 0) f.replace(degree_at, 4, le<std::uint32_t>(9));          // R is 8
        else f.replace(degree_at + 4, 4, le<std::uint32_t>(60));                // node 60 of 60
        resign_disk(f);
        write_file(path, f);
        const auto d = DiskIndex::open(path);
        try {
            (void)d->read_node(0);
            CHECK(false);
        } catch (const FormatError& e) {
            CHECK(contains(e.what(), which == 0 ? "invalid node degree" : "a neighbor does not exist"));
        }
    }
    // Building into a directory that does not exist; reads past the end.
    CHECK_THROWS_AS(std::runtime_error, DiskIndex::build(temp_path("no_such_dir") + "/x.idx", id_range(0, 60), flatten(data), 8, Metric::L2));
    BlockFile file(good);
    char buf[16];
    CHECK_THROWS_AS(FormatError, file.read(file.size() - 4, buf, 16));
    CHECK_THROWS_AS(FormatError, file.read(file.size() + 1, buf, 1));
    std::filesystem::remove(good);
    std::filesystem::remove(path);
}

// ===========================================================================
// Extension E1: asynchronous reads (DK25-DK28)
// ===========================================================================

TEST(disk, dk25_async_results_are_identical) {
    auto data = clustered(2000, 16, 10, 1940);
    const std::string path = temp_path("dk25");
    std::vector<Metadata> meta;
    for (std::uint64_t i = 0; i < 2000; ++i) meta.push_back(meta_for(i).set("rare", std::int64_t(i % 50 == 0)));
    DiskIndex::build(path, id_range(0, 2000), flatten(data), 16, Metric::Cosine, {}, meta);
    const auto sync = DiskIndex::open(path);
    bool same = true;
    for (std::size_t threads : {std::size_t(1), std::size_t(4), std::size_t(8)}) {
        DiskOpenOptions o;
        o.io_threads = threads;
        const auto async = DiskIndex::open(path, o);
        for (std::size_t w : {std::size_t(1), std::size_t(4), std::size_t(8)})
            for (std::size_t q = 0; q < 10; ++q) {
                const DiskSearchParams p{40, w};
                DiskSearchStats a, b;
                same = same && same_results(async->search(data[q * 91], 10, p, {}, &a), sync->search(data[q * 91], 10, p, {}, &b));
                same = same && a.nodes_read == b.nodes_read && a.rounds == b.rounds;  // the same reads, in the same rounds
                for (const auto& opts : {with_filter(Filter::eq("rare", std::int64_t(1))), with_filter(Filter::eq("category", "tech"))})
                    same = same && same_results(async->search(data[q * 91], 10, p, opts), sync->search(data[q * 91], 10, p, opts));
            }
    }
    CHECK(same);
    std::filesystem::remove(path);
}

TEST(disk, dk26_reads_overlap) {
    // With slow storage (simulated: 3 ms a read) the W reads of a round overlap:
    // a round takes about one latency instead of W. Sleeps need no CPU, so this
    // holds on a loaded machine too.
    auto data = clustered(1500, 16, 10, 1941);
    const std::string path = temp_path("dk26");
    DiskIndex::build(path, id_range(0, 1500), flatten(data), 16, Metric::L2);
    DiskOpenOptions slow;
    slow.simulated_latency = std::chrono::milliseconds(3);
    DiskOpenOptions slow_async = slow;
    slow_async.io_threads = 4;
    const auto sync = DiskIndex::open(path, slow);
    const auto async = DiskIndex::open(path, slow_async);
    auto time = [&](const DiskIndex& d, std::size_t& rounds) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < 5; ++q) {
            DiskSearchStats st;
            (void)d.search(data[q * 7], 10, DiskSearchParams{40, 4}, {}, &st);
            rounds += st.rounds;
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    std::size_t rs = 0, ra = 0;
    const double ts = time(*sync, rs), ta = time(*async, ra);
    std::printf("    5 searches, W 4, 3 ms a read: one after another %.0f ms, concurrent %.0f ms (%zu rounds each)\n", ts, ta, rs);
    CHECK(rs == ra && ta < 0.6 * ts && ta >= double(ra) * 3.0 * 0.9);  // about one latency per round, never less
    std::filesystem::remove(path);
}

TEST(disk, dk27_errors_during_concurrent_reads) {
    auto data = random_vectors(300, 8, 1942);
    const std::string path = temp_path("dk27");
    DiskIndex::build(path, id_range(0, 300), flatten(data), 8, Metric::L2);
    std::size_t damaged_node;
    {
        const auto d = DiskIndex::open(path);
        damaged_node = d->read_node(d->medoid()).neighbors.at(0);  // read in the first round, beside others
    }
    const std::size_t per_block = 4096 / (4 * 8 + 4 + 4 * 64), block = damaged_node / per_block;
    std::string bytes = read_file(path);
    bytes[4096 * (1 + block) + 7] = char(bytes[4096 * (1 + block) + 7] ^ 0x08);
    write_file(path, bytes);
    DiskOpenOptions o;
    o.io_threads = 4;
    o.simulated_latency = std::chrono::microseconds(500);  // the other reads still running when one fails
    bool threw = false;
    {
        auto d = DiskIndex::open(path, o);
        try {
            (void)d->search(data[0], 10, DiskSearchParams{40, 8});
        } catch (const FormatError&) {
            threw = true;
        }
        CHECK(d->read_node(NodeId(block == 0 ? 299 : 0)).vector.size() == 8);  // still usable
    }  // destroyed right after: no read may still be running (AddressSanitizer checks)
    CHECK(threw);
    std::filesystem::remove(path);
}

TEST(disk, dk28_searches_share_the_pool) {
    auto data = clustered(2000, 16, 10, 1943);
    const std::string path = temp_path("dk28");
    DiskIndex::build(path, id_range(0, 2000), flatten(data), 16, Metric::L2);
    DiskOpenOptions o;
    o.io_threads = 3;
    const auto d = DiskIndex::open(path, o);
    std::vector<std::vector<SearchResult>> expected;
    for (std::size_t q = 0; q < 24; ++q) expected.push_back(d->search(data[q * 41], 10));
    std::atomic<long> wrong{0};
    with_watchdog(60, "dk28", [&] {
        run_threads(6, [&](std::size_t t) {  // more searching threads than readers
            for (std::size_t round = 0; round < 3; ++round)
                for (std::size_t q = t; q < 24; q += 3) wrong += long(!same_results(d->search(data[q * 41], 10), expected[q]));
        });
    });
    CHECK(wrong == 0 && same_results(d->search_batch(flatten(Vectors(data.begin(), data.begin() + 6)), 5, {}, 4)[2], d->search(data[2], 5)));
    std::filesystem::remove(path);
}

// ===========================================================================
// Extension E2: building indexes larger than memory (DK29-DK34)
// ===========================================================================

namespace {

std::size_t build_dirs_left(const std::string& path) {
    std::size_t left = 0;
    const std::filesystem::path dir = std::filesystem::path(path).parent_path();
    const std::string name = std::filesystem::path(path).filename().string();
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().filename().string().rfind(name + ".build-", 0) == 0) ++left;
    return left;
}

}  // namespace

TEST(disk, dk29_fitting_in_the_budget_matches_build) {
    auto data = clustered(800, 16, 6, 1950);
    const std::string vec = temp_path("dk29_vectors"), a = temp_path("dk29_a"), b = temp_path("dk29_b");
    write_vectors_file(vec, flatten(data), 16);
    LargeBuildParams lp;
    lp.index.graph = VamanaParams{16, 32, 1.2f, 4};
    LargeBuildStats st;
    DiskIndex::build_from_file(a, vec, Metric::Cosine, lp, {}, {}, Schema::dynamic(), &st);
    DiskIndex::build(b, id_range(0, 800), flatten(data), 16, Metric::Cosine, lp.index);
    CHECK(st.partitions == 1 && read_file(a) == read_file(b));  // byte for byte
    for (const auto& f : {vec, a, b}) std::filesystem::remove(f);
}

TEST(disk, dk30_partitioned_build) {
    auto data = clustered(6000, 32, 30, 1951);
    auto queries = clustered(40, 32, 30, 1952);
    const std::string vec = temp_path("dk30_vectors"), path = temp_path("dk30");
    write_vectors_file(vec, flatten(data), 32);
    LargeBuildParams lp;
    lp.index.graph = VamanaParams{32, 64, 1.2f, 1};
    lp.memory_budget = std::size_t(400) << 10;
    const std::size_t cap = lp.memory_budget / (4 * PreparedVector(32).stride() + 8 * 32 + 96);
    LargeBuildStats st;
    DiskIndex::build_from_file(path, vec, Metric::L2, lp, {}, {}, Schema::dynamic(), &st);
    const auto d = DiskIndex::open(path);
    FlatIndex exact(32, Metric::L2);
    for (std::uint64_t i = 0; i < 6000; ++i) exact.add(i, data[i]);
    // Built in pieces, the graph is a little weaker at a tight beam and the same at a
    // normal one (measured: in memory 0.983 and 0.998, partitioned 0.950 and 0.998,
    // at L 50 and 100, for the same reads).
    const DiskRun tight = disk_run(*d, exact, queries, DiskSearchParams{50, 4});
    const DiskRun r = disk_run(*d, exact, queries, DiskSearchParams{100, 4});
    std::printf("    %zu partitions (largest %zu, cap %zu), %zu lists pruned at the merge; reachable %zu of 6000; recall@10 %.3f at L 50, %.3f at L 100\n",
                st.partitions, st.largest_partition, cap, st.merged_and_pruned, disk_reachable(*d), tight.recall, r.recall);
    CHECK(st.partitions > 1 && st.largest_partition <= cap && disk_reachable(*d) == 6000 && r.recall >= 0.97 && tight.recall >= 0.90);
    CHECK(build_dirs_left(path) == 0);  // temporary files removed
    for (const auto& f : {vec, path}) std::filesystem::remove(f);
}

TEST(disk, dk31_ids_metadata_and_cosine) {
    auto data = clustered(3000, 16, 12, 1953);
    const std::string vec = temp_path("dk31_vectors"), path = temp_path("dk31");
    write_vectors_file(vec, flatten(data), 16);
    std::vector<Metadata> meta;
    for (std::uint64_t i = 0; i < 3000; ++i) meta.push_back(meta_for(i));
    LargeBuildParams lp;
    lp.index.graph = VamanaParams{16, 32, 1.2f, 2};
    lp.memory_budget = std::size_t(300) << 10;
    LargeBuildStats st;
    DiskIndex::build_from_file(path, vec, Metric::Cosine, lp, id_range(9000, 3000), meta, Schema::dynamic(), &st);
    const auto d = DiskIndex::open(path);
    bool ok = st.partitions > 1 && d->contains(9000) && !d->contains(0) && d->get(9007)->metadata == meta_for(7);
    for (const auto& x : d->search(data[5], 10, {}, with_filter(Filter::eq("category", "tech")))) ok = ok && (x.id - 9000) % 5 == 2;
    const auto v = *d->get_vector(9003);
    double len = 0;
    for (float x : v) len += double(x) * x;
    CHECK(ok && std::abs(len - 1.0) < 1e-5 && d->search(data[11], 1)[0].id == 9011);
    for (const auto& f : {vec, path}) std::filesystem::remove(f);
}

TEST(disk, dk32_rejects_invalid_input) {
    auto data = random_vectors(2000, 8, 1954);
    const std::string vec = temp_path("dk32_vectors"), path = temp_path("dk32"), bad = temp_path("dk32_bad");
    write_vectors_file(vec, flatten(data), 8);
    write_file(path, "the previous index");
    LargeBuildParams small;
    small.memory_budget = std::size_t(64) << 10;
    LargeBuildParams one = small;
    one.replicas = 1;
    LargeBuildParams few = small;
    few.partitions = 3;
    CHECK_THROWS_AS(std::runtime_error, DiskIndex::build_from_file(path, temp_path("dk32_missing"), Metric::L2));
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, vec, Metric::InnerProduct));
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, vec, Metric::L2, one));   // partitions could not connect
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, vec, Metric::L2, few));   // too few for the budget
    LargeBuildParams tiny;
    tiny.memory_budget = 1000;
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, vec, Metric::L2, tiny));
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, vec, Metric::L2, {}, id_range(0, 5)));
    std::string f = read_file(vec);
    write_file(bad, f.substr(0, f.size() - 4));  // its size no longer matches
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, bad, Metric::L2));
    write_file(bad, "abc");
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, bad, Metric::L2));
    const float nan = kNaN;
    f.replace(8 + 4 * 100, 4, reinterpret_cast<const char*>(&nan), 4);
    write_file(bad, f);
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, bad, Metric::L2, small));  // found while partitioning
    CHECK(read_file(path) == "the previous index" && build_dirs_left(path) == 0 && temporaries_left(path) == 0);
    for (const auto& x : {vec, path, bad}) std::filesystem::remove(x);
}

TEST(disk, dk33_vectors_files) {
    const std::string vec = temp_path("dk33");
    write_vectors_file(vec, std::vector<float>{1, 2, 3, 4, 5, 6}, 3);
    const std::string f = read_file(vec);
    CHECK(f.size() == 8 + 24 && persist::from_little_endian<std::uint32_t>(reinterpret_cast<const unsigned char*>(f.data())) == 2);
    CHECK_THROWS_AS(std::invalid_argument, write_vectors_file(vec, std::vector<float>{1, 2, 3}, 0));
    CHECK_THROWS_AS(std::invalid_argument, write_vectors_file(vec, std::vector<float>{1, 2, 3}, 2));
    std::filesystem::remove(vec);
}

TEST(disk, dk34_the_budget_holds_with_more_replicas) {
    // Found while measuring: 3 replicas once overfilled partitions (1,347 vectors
    // against a cap of 853). The partition count now guarantees room.
    auto data = clustered(4000, 32, 20, 1955);
    const std::string vec = temp_path("dk34_vectors"), path = temp_path("dk34");
    write_vectors_file(vec, flatten(data), 32);
    LargeBuildParams lp;
    lp.index.graph = VamanaParams{32, 64, 1.2f, 1};
    lp.memory_budget = std::size_t(400) << 10;
    lp.replicas = 3;
    const std::size_t cap = lp.memory_budget / (4 * PreparedVector(32).stride() + 8 * 32 + 96);
    LargeBuildStats st;
    DiskIndex::build_from_file(path, vec, Metric::L2, lp, {}, {}, Schema::dynamic(), &st);
    CHECK(st.partitions > 1 && st.largest_partition <= cap && disk_reachable(*DiskIndex::open(path)) == 4000);
    for (const auto& f : {vec, path}) std::filesystem::remove(f);
}

TEST(disk, dk35_replaced_or_deleted_while_open) {
    // Found on Windows: an open index file could not be deleted or replaced
    // (rebuilt in place), while POSIX allows both. Now the same everywhere: the
    // open index keeps reading the file it opened.
    auto old_data = random_vectors(200, 8, 1960), new_data = random_vectors(300, 8, 1961);
    const std::string path = temp_path("dk35");
    DiskIndex::build(path, id_range(0, 200), flatten(old_data), 8, Metric::L2);
    const auto old_index = DiskIndex::open(path);
    DiskIndex::build(path, id_range(0, 300), flatten(new_data), 8, Metric::L2);  // replaced while open
    const auto new_index = DiskIndex::open(path);
    CHECK(old_index->size() == 200 && new_index->size() == 300);
    CHECK(old_index->search(old_data[7], 1)[0].id == 7 && *old_index->get_vector(9) == old_data[9]);  // still the old file
    CHECK(new_index->search(new_data[7], 1)[0].id == 7);
    // Deleted while two indexes have it open: the deletion succeeds and both keep
    // working. (Whether the name disappears at once differs: older Windows keeps a
    // file "delete pending" until its last reader closes.)
    std::filesystem::remove(path);
    CHECK(old_index->search(old_data[3], 1)[0].id == 3 && new_index->search(new_data[250], 1)[0].id == 250);
}

TEST(disk, dk36_build_settings_not_yet_covered) {
    const std::string vec = temp_path("dk36_vectors"), path = temp_path("dk36"), bad = temp_path("dk36_bad");
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, std::vector<std::uint64_t>{1}, std::vector<float>{}, 0, Metric::L2));
    auto data = clustered(1200, 8, 6, 1970);
    write_vectors_file(vec, flatten(data), 8);
    LargeBuildParams zero;
    zero.replicas = 0;
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, vec, Metric::L2, zero));
    auto header = [&](std::uint32_t n, std::uint32_t dim) { write_file(bad, le<std::uint32_t>(n) + le<std::uint32_t>(dim)); };
    header(0, 8);
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, bad, Metric::L2));  // no vectors
    header(1, 0);
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, bad, Metric::L2));  // dimension 0
    // Fits the budget, without statistics: one in-memory build.
    DiskIndex::build_from_file(path, vec, Metric::L2);
    CHECK(DiskIndex::open(path)->size() == 1200);
    // An explicit partition count, although everything would fit; without statistics.
    LargeBuildParams forced;
    forced.index.graph = VamanaParams{8, 16, 1.2f, 1};
    forced.partitions = 6;
    DiskIndex::build_from_file(path, vec, Metric::L2, forced);
    CHECK(disk_reachable(*DiskIndex::open(path)) == 1200);
    for (const auto& f : {vec, path, bad}) std::filesystem::remove(f);
}

TEST(disk, dk37_partitioned_cosine_and_identical_vectors) {
    // Cosine merges whose joined lists exceed R (a small R); and mostly identical
    // vectors, whose partitions share copies (k-means centroids coincide).
    auto data = clustered(1500, 8, 6, 1971);
    const std::string vec = temp_path("dk37_vectors"), path = temp_path("dk37");
    write_vectors_file(vec, flatten(data), 8);
    LargeBuildParams lp;
    lp.index.graph = VamanaParams{4, 8, 1.2f, 3};
    lp.memory_budget = std::size_t(96) << 10;
    LargeBuildStats st;
    DiskIndex::build_from_file(path, vec, Metric::Cosine, lp, {}, {}, Schema::dynamic(), &st);
    const auto d = DiskIndex::open(path);
    CHECK(st.partitions > 1 && st.merged_and_pruned > 0 && d->search(data[9], 1, DiskSearchParams{60, 4})[0].id == 9);
    Vectors same(1200, std::vector<float>(8, 0.5f));
    for (std::size_t i = 0; i < 1200; i += 100) same[i][0] = float(i);  // a few distinct among identical ones
    write_vectors_file(vec, flatten(same), 8);
    LargeBuildParams many = lp;
    many.index.graph = VamanaParams{8, 16, 1.2f, 3};
    many.partitions = 12;
    many.memory_budget = std::size_t(2) << 20;
    DiskIndex::build_from_file(path, vec, Metric::L2, many, {}, {}, Schema::dynamic(), &st);
    // Found here: merged graphs left 386 of 1,200 vectors unreachable (merge pruning
    // broke ties by node number), then 75 (no connectivity repair after merging),
    // then 4 (the repair counted incoming edges from unreachable vectors).
    const auto d2 = DiskIndex::open(path);
    CHECK(st.partitions == 12 && disk_reachable(*d2) == 1200 && d2->search(same[1], 1)[0].distance == 0.0f);
    CHECK(d2->search(same[300], 1, DiskSearchParams{1200, 8})[0].id == 300);  // a lone vector among copies, reachable
    for (const auto& f : {vec, path}) std::filesystem::remove(f);
}

TEST(disk, dk38_invalid_headers_behind_valid_checksums) {
    auto data = random_vectors(60, 8, 1972);
    const std::string good = temp_path("dk38_good"), path = temp_path("dk38");
    DiskIndexParams p;
    p.graph = VamanaParams{8, 16, 1.2f, 1};
    p.pq_subspaces = 2;
    DiskIndex::build(good, id_range(0, 60), flatten(data), 8, Metric::L2, p);
    const std::string bytes = read_file(good);
    // Header fields: only the header is re-signed (its checks come before any
    // section is read; resign_disk would follow the edited sizes past the file).
    // Inside a section: everything is re-signed, the header being intact.
    auto rejected = [&](std::size_t at, const std::string& value) {
        std::string f = bytes;
        f.replace(at, value.size(), value);
        if (at >= 168) {
            resign_disk(f);
        } else {
            unsigned char b[4];
            persist::to_little_endian(persist::crc32(0, f.data(), 168), b);
            f.replace(168, 4, reinterpret_cast<const char*>(b), 4);
        }
        write_file(path, f);
        try {
            (void)DiskIndex::open(path);
            return false;
        } catch (const FormatError&) {
            return true;
        }
    };
    CHECK(rejected(16, le<std::uint64_t>(0)) && rejected(16, le<std::uint64_t>(std::uint64_t(1) << 21)));  // dimension
    CHECK(rejected(40, le<std::uint64_t>(std::uint64_t(1) << 17)) && rejected(32, le<std::uint64_t>(0)));    // R, n
    CHECK(rejected(32, le<std::uint64_t>(0xFFFFFFFFull)));                                                 // n beyond node ids
    for (std::size_t at : {56, 64, 72, 80}) CHECK(rejected(at, le<std::uint64_t>(12345)));               // each layout field
    CHECK(rejected(96, le<std::uint64_t>(std::uint64_t(1) << 40)));  // a section larger than the file
    const std::size_t pq = std::size_t(persist::from_little_endian<std::uint64_t>(reinterpret_cast<const unsigned char*>(bytes.data() + 108)));
    CHECK(rejected(pq, le<std::uint64_t>(9)));                       // more PQ parts than dimensions
    for (const auto& f : {good, path}) std::filesystem::remove(f);
}

TEST(disk, dk39_search_paths_not_yet_covered) {
    auto data = random_vectors(400, 8, 1973);
    const std::string path = temp_path("dk39");
    std::vector<Metadata> meta;
    for (std::uint64_t i = 0; i < 400; ++i) meta.push_back(Metadata().set("rare", std::int64_t(i % 40 == 0)));
    DiskIndex::build(path, id_range(0, 400), flatten(data), 8, Metric::L2, {}, meta);
    const auto d = DiskIndex::open(path);
    SearchOptions late = with_filter(Filter::eq("rare", std::int64_t(1)));  // 10 match: read directly
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    DiskSearchStats st;
    CHECK(d->search(data[0], 5, {}, late, &st).empty() && st.stopped_early && st.nodes_read == 0);
    CHECK(d->search_by_id(7, SIZE_MAX, DiskSearchParams{500, 8})->size() == 399);  // every other record
    const auto other = *d->search_by_id(7, 3, {}, with_filter(Filter::eq("rare", std::int64_t(1))));  // 7 does not match
    CHECK(other.size() == 3 && std::none_of(other.begin(), other.end(), [](const SearchResult& r) { return r.id == 7; }));
    std::filesystem::remove(path);
}

// ===========================================================================
// Upkeep step 1a: health reports (HE1-HE8)
// ===========================================================================

TEST(disk, dk40_half_precision_vectors) {
    // Both half formats, both metrics, against float32: the same graph, every vector
    // rounded exactly once, smaller files, fewer blocks read, recall within a point.
    auto data = clustered(3000, 64, 12, 1940);
    auto queries = clustered(40, 64, 12, 1941);
    for (const Metric m : {Metric::L2, Metric::Cosine}) {
        DiskIndexParams p;
        p.graph = VamanaParams{32, 64, 1.2f, 5};
        const std::string full_path = temp_path("dk40f");
        DiskIndex::build(full_path, id_range(0, 3000), flatten(data), 64, m, p);
        const auto full = DiskIndex::open(full_path);
        FlatIndex exact(64, m);
        for (std::uint64_t i = 0; i < 3000; ++i) exact.add(i, data[i]);
        const DiskRun base = disk_run(*full, exact, queries, DiskSearchParams{60, 4});
        for (const DiskVectorFormat f : {DiskVectorFormat::Float16, DiskVectorFormat::BFloat16}) {
            const std::string path = temp_path("dk40h");
            p.vectors = f;
            DiskIndex::build(path, id_range(0, 3000), flatten(data), 64, m, p);
            const auto half = DiskIndex::open(path);
            bool same = half->vector_format() == f && full->vector_format() == DiskVectorFormat::Float32 && half->medoid() == full->medoid();
            for (NodeId i = 0; i < 3000; ++i) {
                const auto a = full->read_node(i), b = half->read_node(i);
                same = same && a.neighbors == b.neighbors;
                for (std::size_t j = 0; j < 64; ++j) {
                    const float rounded = f == DiskVectorFormat::Float16 ? f16_to_float(float_to_f16(a.vector[j])) : bf16_to_float(float_to_bf16(a.vector[j]));
                    same = same && b.vector[j] == rounded;
                }
            }
            const DiskRun run = disk_run(*half, exact, queries, DiskSearchParams{60, 4});
            const auto full_bytes = std::filesystem::file_size(full_path), half_bytes = std::filesystem::file_size(path);
            std::printf("    %s %s: file %.0f%% of float32; blocks read %.1f vs %.1f; recall@10 %.3f vs %.3f\n", m == Metric::L2 ? "L2    " : "cosine",
                        f == DiskVectorFormat::Float16 ? "float16 " : "bfloat16", 100.0 * double(half_bytes) / double(full_bytes), run.blocks,
                        base.blocks, run.recall, base.recall);
            CHECK(same);
            CHECK(half_bytes < full_bytes * 3 / 4 && run.blocks <= base.blocks && run.recall >= base.recall - 0.01);
            std::filesystem::remove(path);
        }
        p.vectors = DiskVectorFormat::Float32;
        std::filesystem::remove(full_path);
    }
}

TEST(disk, dk43_half_precision_halves_reads_for_wide_vectors) {
    // A search reads whole 4 KB blocks per node. At 1536 dimensions a float32 record
    // (6212 bytes) spans 2 blocks and a half-precision one (3140 bytes) fits in 1: half the reads.
    auto data = clustered(600, 1536, 6, 1945);
    auto queries = clustered(20, 1536, 6, 1946);
    DiskIndexParams p;
    p.graph = VamanaParams{16, 32, 1.2f, 6};
    FlatIndex exact(1536, Metric::Cosine);
    for (std::uint64_t i = 0; i < 600; ++i) exact.add(i, data[i]);
    DiskRun runs[2];
    for (const DiskVectorFormat f : {DiskVectorFormat::Float32, DiskVectorFormat::Float16}) {
        const std::string path = temp_path("dk43");
        p.vectors = f;
        DiskIndex::build(path, id_range(0, 600), flatten(data), 1536, Metric::Cosine, p);
        runs[f == DiskVectorFormat::Float16] = disk_run(*DiskIndex::open(path), exact, queries, DiskSearchParams{40, 4});
        std::filesystem::remove(path);
    }
    std::printf("    1536 dimensions: blocks read %.1f (float32) vs %.1f (float16); nodes read %.1f vs %.1f; recall@10 %.3f vs %.3f\n",
                runs[0].blocks, runs[1].blocks, runs[0].nodes, runs[1].nodes, runs[0].recall, runs[1].recall);
    CHECK(std::abs(runs[0].blocks - 2 * runs[1].blocks) <= 0.5 && runs[1].recall >= runs[0].recall - 0.01);
}

TEST(disk, dk44_half_precision_damage) {
    // NaN in a node, behind valid checksums: refused when read (never a NaN distance), for
    // both half formats; and float32 alike. Then byte flips and truncations: refused cleanly.
    auto data = random_vectors(60, 8, 1944);
    for (const DiskVectorFormat f : {DiskVectorFormat::Float32, DiskVectorFormat::Float16, DiskVectorFormat::BFloat16}) {
        const std::string good = temp_path("dk44_good"), path = temp_path("dk44");
        DiskIndexParams p;
        p.graph = VamanaParams{8, 16, 1.2f, 1};
        p.vectors = f;
        DiskIndex::build(good, id_range(0, 60), flatten(data), 8, Metric::L2, p);
        const std::string bytes = read_file(good);
        std::string bad = bytes;  // the first value of the first node, at block 1
        if (f == DiskVectorFormat::Float32) bad.replace(4096, 4, le<float>(std::numeric_limits<float>::quiet_NaN()));
        else bad.replace(4096, 2, le<std::uint16_t>(f == DiskVectorFormat::Float16 ? 0x7E00 : 0x7FC0));
        resign_disk(bad);
        write_file(path, bad);
        const auto d = DiskIndex::open(path);  // nodes are read when searched
        CHECK_THROWS_AS(FormatError, (void)d->read_node(0));
        bool refused = false;
        try {
            for (std::uint64_t i = 0; i < 60; ++i) (void)d->search(data[i], 5);
        } catch (const FormatError&) {
            refused = true;
        }
        CHECK(refused);  // some search reads node 0
        // Byte flips (with and without valid checksums) and truncations: a clean outcome every time.
        std::mt19937 rng(44);
        std::size_t outcomes = 0;
        for (int i = 0; i < 120; ++i) {
            std::string b = bytes;
            b[rng() % b.size()] ^= static_cast<char>(1 + rng() % 255);
            if (i % 2) resign_disk(b);
            if (i % 7 == 0) b.resize(rng() % b.size());
            write_file(path, b);
            try {
                const auto x = DiskIndex::open(path);
                for (std::uint64_t q = 0; q < 10; ++q) (void)x->search(data[q], 5);
            } catch (const std::exception&) {
            }
            ++outcomes;
        }
        CHECK(outcomes == 120);
        std::filesystem::remove(good);
        std::filesystem::remove(path);
    }
}

TEST(disk, dk41_half_precision_format_rules) {
    auto data = random_vectors(200, 8, 1942);
    DiskIndexParams p;
    p.graph = VamanaParams{8, 16, 1.2f, 1};
    // float16 holds values up to 65504: refused for L2, fine for cosine (normalized) and bfloat16.
    auto big = data;
    big[5][3] = 70000.0f;
    const std::string path = temp_path("dk41");
    p.vectors = DiskVectorFormat::Float16;
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, id_range(0, 200), flatten(big), 8, Metric::L2, p));
    CHECK(!std::filesystem::exists(path));  // nothing left behind
    DiskIndex::build(path, id_range(0, 200), flatten(big), 8, Metric::Cosine, p);
    CHECK(DiskIndex::open(path)->vector_format() == DiskVectorFormat::Float16);
    p.vectors = DiskVectorFormat::BFloat16;
    DiskIndex::build(path, id_range(0, 200), flatten(big), 8, Metric::L2, p);
    CHECK(std::abs(*DiskIndex::open(path)->get_vector(5).value().begin() - big[5][0]) <= std::abs(big[5][0]) / 128 + 1e-6f);
    // Version and format in the header: float32 is version 1 with the field 0; half, version 2.
    p.vectors = DiskVectorFormat::Float32;
    DiskIndex::build(path, id_range(0, 200), flatten(data), 8, Metric::L2, p);
    const std::string full = read_file(path);
    p.vectors = DiskVectorFormat::Float16;
    const std::string half_path = temp_path("dk41h");
    DiskIndex::build(half_path, id_range(0, 200), flatten(data), 8, Metric::L2, p);
    const std::string half = read_file(half_path);
    auto u32 = [](const std::string& b, std::size_t at) { return persist::from_little_endian<std::uint32_t>(reinterpret_cast<const unsigned char*>(b.data()) + at); };
    CHECK(u32(full, 8) == 1 && u32(full, 28) == 0 && u32(half, 8) == 2 && u32(half, 28) == 1);
    // Where the header's checksum sits: the offset whose value is the checksum of what precedes it.
    std::size_t crc_at = 0;
    for (std::size_t s = 32; s + 4 <= 4096 && !crc_at; ++s)
        if (u32(full, s) == persist::crc32(0, reinterpret_cast<const unsigned char*>(full.data()), s)) crc_at = s;
    CHECK(crc_at > 0);
    auto tampered = [&](std::string b, std::uint32_t version, std::uint32_t format) {
        for (int i = 0; i < 4; ++i) {
            b[8 + i] = char((version >> (8 * i)) & 0xFF);
            b[28 + i] = char((format >> (8 * i)) & 0xFF);
        }
        const std::uint32_t crc = persist::crc32(0, reinterpret_cast<const unsigned char*>(b.data()), crc_at);  // valid checksum: the rule itself must refuse
        for (int i = 0; i < 4; ++i) b[crc_at + std::size_t(i)] = char((crc >> (8 * i)) & 0xFF);
        write_file(path, b);
        try {
            (void)DiskIndex::open(path);
        } catch (const FormatError&) {
            return true;
        }
        return false;
    };
    CHECK(tampered(full, 1, 1));   // version 1 with a half format
    CHECK(tampered(full, 2, 0));   // version 2 saying float32
    CHECK(tampered(half, 1, 1));   // a half file claiming version 1
    CHECK(tampered(half, 2, 3));   // an unknown format
    CHECK(tampered(half, 3, 1));   // a version no library wrote
    CHECK(!tampered(half, 2, 1));  // untouched values: opens
    std::filesystem::remove(path);
    std::filesystem::remove(half_path);
}

TEST(disk, dk42_half_precision_large_builds_and_reads) {
    // The large-file build path, and every way vectors are read back.
    auto data = clustered(1500, 16, 6, 1943);
    const std::string vec = temp_path("dk42v"), path = temp_path("dk42");
    write_vectors_file(vec, flatten(data), 16);
    LargeBuildParams lp;
    lp.index.graph = VamanaParams{16, 32, 1.2f, 2};
    lp.index.vectors = DiskVectorFormat::BFloat16;
    lp.memory_budget = 200000;  // several partitions
    DiskIndex::build_from_file(path, vec, Metric::L2, lp);
    const auto d = DiskIndex::open(path);
    bool rounded = d->vector_format() == DiskVectorFormat::BFloat16 && d->size() == 1500;
    for (std::uint64_t i = 0; i < 1500; i += 37) {
        const auto v = *d->get_vector(i);
        for (std::size_t j = 0; j < 16; ++j) rounded = rounded && v[j] == bf16_to_float(float_to_bf16(data[i][j]));
    }
    FlatIndex exact(16, Metric::L2);
    for (std::uint64_t i = 0; i < 1500; ++i) exact.add(i, data[i]);
    const DiskRun run = disk_run(*d, exact, clustered(30, 16, 6, 1944), DiskSearchParams{60, 4});
    HealthOptions ho;
    ho.recall_sample = 20;
    const HealthReport h = d->health(ho);
    CHECK(rounded && run.recall >= 0.9 && h.live == 1500 && h.unreachable == 0);
    std::filesystem::remove(vec);
    std::filesystem::remove(path);
}

TEST(disk, dk45_verify_reads_every_node) {
    // open() checks all but the nodes; damage there was found only by a search that met it.
    const std::string path = temp_path("dk45");
    DiskIndex::build(path, id_range(0, 300), flatten(random_vectors(300, 8, 1970)), 8, Metric::L2);
    DiskIndex::open(path)->verify();
    const std::string whole = read_file(path);
    std::size_t damaged = 0;
    for (std::size_t block = 1; block < 1 + whole.size() / DiskIndex::kBlock && block < 4; ++block) {
        std::string bytes = whole;
        bytes[block * DiskIndex::kBlock + 100] ^= 1;
        write_file(path, bytes);
        const auto d = DiskIndex::open(path);
        CHECK_THROWS_AS(FormatError, d->verify());
        ++damaged;
    }
    CHECK(damaged > 0);
    std::filesystem::remove(path);
}

TEST(disk, dk46_what_open_would_refuse_is_not_built) {
    const std::string path = temp_path("dk46"), vectors = temp_path("dk46v");
    const std::size_t wide = (std::size_t(1) << 20) + 1;
    const std::vector<float> one(wide, 1.0f);
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, id_range(0, 1), one, wide, Metric::L2));
    write_vectors_file(vectors, one, wide);
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, vectors, Metric::L2));
    DiskIndexParams p;
    p.graph.R = p.graph.L = 65537;
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build(path, id_range(0, 1), std::vector<float>(8, 1.0f), 8, Metric::L2, p));
    write_vectors_file(vectors, std::vector<float>(8, 1.0f), 8);
    LargeBuildParams lp;
    lp.index = p;
    CHECK_THROWS_AS(std::invalid_argument, DiskIndex::build_from_file(path, vectors, Metric::L2, lp));
    CHECK(!std::filesystem::exists(path));
    std::filesystem::remove(vectors);
}

TEST(disk, dk47_ids_in_any_order) {
    // Found by binary search in the order of the IDs, whatever order they were given in.
    const std::string path = temp_path("dk47");
    const std::size_t n = 500;
    const auto data = random_vectors(n, 6, 4701);
    std::mt19937_64 rng(4702);
    std::vector<std::uint64_t> ids{std::numeric_limits<std::uint64_t>::max(), 0, std::uint64_t(1) << 63, 7};
    while (ids.size() < n) ids.push_back(rng());
    DiskIndex::build(path, ids, flatten(data), 6, Metric::L2);
    {
        const auto d = DiskIndex::open(path);
        std::size_t right = 0, absent = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto v = d->get_vector(ids[i]);
            right += d->contains(ids[i]) && v && *v == data[i];
        }
        for (const std::uint64_t id : {std::uint64_t(1), std::uint64_t(8), (std::uint64_t(1) << 63) + 1, std::numeric_limits<std::uint64_t>::max() - 1}) absent += !d->contains(id) && !d->get_vector(id);
        CHECK(right == n && absent == 4);
        auto sorted = ids;
        std::sort(sorted.begin(), sorted.end());
        std::vector<std::uint64_t> seen;
        ScanOptions o;
        o.limit = 7;
        for (;;) {
            const Page page = d->scan(o);
            for (const auto& r : page.records) seen.push_back(r.id);
            if (!page.next) break;
            o.after = page.next;
        }
        CHECK(seen == sorted);
        o.after = std::uint64_t(3);  // an ID that is not there: from the next one
        CHECK(d->scan(o).records.front().id == 7);
        o.after = std::numeric_limits<std::uint64_t>::max();
        CHECK(d->scan(o).records.empty());
    }
    std::filesystem::remove(path);
}
