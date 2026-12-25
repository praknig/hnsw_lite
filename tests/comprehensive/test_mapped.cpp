/**
 * @file test_mapped.cpp
 * @brief Tests of the group "mapped": index files used in place, and loading without
 *        checksums (run: test_comprehensive --group mapped).
 */
#include "helpers.h"

namespace {

std::string mapped_bytes(const auto& index) {
    std::ostringstream out;
    index.save_mapped(out);
    return std::move(out).str();
}

std::string write_file(const char* name, const std::string& bytes) {
    const std::string path = temp_path(name);
    std::ofstream(path, std::ios::binary) << bytes;
    return path;
}

template <class T>
T peek(const std::string& bytes, std::size_t at) {
    T v;
    std::memcpy(&v, bytes.data() + at, sizeof v);
    return v;
}

/// The directory of a mapped file: where part `name` is; `seal` makes every checksum right again.
struct MappedParts {
    std::string bytes;
    std::size_t entry(const char* name) const {
        for (std::uint32_t i = 0; i < peek<std::uint32_t>(bytes, 24); ++i)
            if (bytes.compare(32 + 24 * i, 4, name) == 0) return 32 + 24 * std::size_t(i);
        REQUIRE(false);
        return 0;
    }
    std::size_t at(const char* name) const { return std::size_t(peek<std::uint64_t>(bytes, entry(name) + 8)); }
    std::size_t length(const char* name) const { return std::size_t(peek<std::uint64_t>(bytes, entry(name) + 16)); }
    template <class T>
    void set(const char* name, std::size_t index, T value) { std::memcpy(bytes.data() + at(name) + index * sizeof(T), &value, sizeof(T)); }
    template <class T>
    T get(const char* name, std::size_t index) const { return peek<T>(bytes, at(name) + index * sizeof(T)); }
    MappedParts& seal() {
        const std::uint32_t n = peek<std::uint32_t>(bytes, 24);
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::size_t e = 32 + 24 * std::size_t(i);
            const auto offset = peek<std::uint64_t>(bytes, e + 8), size = peek<std::uint64_t>(bytes, e + 16);
            if (offset > bytes.size() || size > bytes.size() - offset) continue;
            const std::uint32_t crc = persist::crc32(0, bytes.data() + offset, std::size_t(size));
            std::memcpy(bytes.data() + e + 4, &crc, 4);
        }
        const std::uint32_t crc = persist::crc32(0, bytes.data() + 32, 24 * std::size_t(n));
        std::memcpy(bytes.data() + 28, &crc, 4);
        return *this;
    }
};

LoadOptions trusting() {
    LoadOptions o;
    o.verify_checksum = false;
    return o;
}

/// The same answers from `a` and `b`, whatever is asked.
template <class Index>
bool same_index(const Index& a, const Index& b, const Vectors& queries) {
    bool same = a.size() == b.size() && a.dim() == b.dim() && a.metric() == b.metric();
    for (const auto& q : queries) {
        same = same && same_results(a.search(q, 10), b.search(q, 10));
        SearchOptions o;
        o.filter = Filter::eq("category", 1);
        if constexpr (std::is_same_v<Index, HnswIndex>) same = same && same_results(a.search(q, 5, 64, o), b.search(q, 5, 64, o));
        else same = same && same_results(a.search(q, 5, o), b.search(q, 5, o));
    }
    for (std::uint64_t id = 0; id < 400; id += 7) same = same && a.get_vector(id) == b.get_vector(id) && a.get_metadata(id) == b.get_metadata(id);
    return same;
}

}  // namespace

TEST(mapped, mm01_the_same_index_in_place_or_in_memory) {
    struct Case {
        Metric metric;
        QuantizationParams q;
    };
    std::vector<Case> cases;
    for (const Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine, Metric::L1}) cases.push_back({m, {}});
    for (const CodecKind k : {CodecKind::SQ8, CodecKind::Binary, CodecKind::PQ, CodecKind::F16, CodecKind::BF16, CodecKind::RaBitQ})
        for (const bool keep : {true, false}) {
            QuantizationParams q;
            q.codec = k;
            q.train_after = 200;
            q.pq_subspaces = k == CodecKind::PQ ? 9 : 0;
            q.keep_full_vectors = keep;
            cases.push_back({Metric::Cosine, q});
        }
    QuantizationParams shorter;
    shorter.truncate_to = 10;
    cases.push_back({Metric::L2, shorter});
    shorter.originals = OriginalsKind::F16;
    cases.push_back({Metric::Cosine, shorter});
    shorter.originals = OriginalsKind::None;
    cases.push_back({Metric::Cosine, shorter});
    const auto data = clustered(420, 19, 6, 9301);
    const Vectors queries(data.begin() + 400, data.end());
    const std::string path = temp_path("mm01"), flat_path = temp_path("mm01f");
    for (const Case& c : cases) {
        HnswParams p;
        p.quantization = c.q;
        p.M = 6;
        HnswIndex h(19, c.metric, p);
        FlatIndex f(19, c.metric, Schema::dynamic(), c.q);
        for (std::uint64_t i = 0; i < 400; ++i) {
            const Metadata md = Metadata().set("category", std::int64_t(i % 3)).set("name", std::string("n") + std::to_string(i % 11));
            h.add(i, data[i], md);
            f.add(i, data[i], md);
        }
        for (std::uint64_t i = 3; i < 400; i += 9) h.remove(i), f.remove(i);
        h.save_mapped(path);
        f.save_mapped(flat_path);
        for (const LoadOptions& o : {LoadOptions{}, trusting()}) {
            const auto hm = HnswIndex::open_mmap(path, o);
            const auto fm = FlatIndex::open_mmap(flat_path, o);
            CHECK(hm->is_mapped() && fm->is_mapped() && !h.is_mapped() && !f.is_mapped());
            CHECK(same_index(h, *hm, queries) && same_index(f, *fm, queries));
            CHECK(save_bytes(*hm) == save_bytes(h) && save_bytes(*fm) == save_bytes(f));  // everything it holds, to the last bit
            CHECK(mapped_bytes(*hm) == mapped_bytes(h) && mapped_bytes(*fm) == mapped_bytes(f));
            CHECK(hm->health().live == h.size() && hm->deleted_count() == h.deleted_count());
            // Loaded into memory instead: an ordinary index, which goes on as the original does.
            const auto hl = HnswIndex::load(path, o);
            const auto fl = FlatIndex::load(flat_path, o);
            CHECK(!hl->is_mapped() && save_bytes(*hl) == save_bytes(h) && save_bytes(*fl) == save_bytes(f));
        }
        const auto hl = HnswIndex::load(path);
        const auto fl = FlatIndex::load(flat_path);
        for (HnswIndex* x : {&h, hl.get()}) {
            for (std::uint64_t i = 400; i < 420; ++i) x->add(1000 + i, data[i]);
            x->remove(1);
            x->update(2, data[410]);
            (void)x->compact();
        }
        for (FlatIndex* x : {&f, fl.get()}) {
            for (std::uint64_t i = 400; i < 420; ++i) x->add(1000 + i, data[i]);
            x->remove(1);
            x->update(2, data[410]);
        }
        CHECK(save_bytes(*hl) == save_bytes(h) && save_bytes(*fl) == save_bytes(f));
        check_graph(*hl, 0.9);
    }
    std::filesystem::remove(path);
    std::filesystem::remove(flat_path);
}

TEST(mapped, mm02_read_only) {
    const auto data = random_vectors(60, 8, 9302);
    HnswIndex h(8, Metric::Cosine);
    FlatIndex f(8, Metric::Cosine);
    fill(h, f, data);
    const std::string path = write_file("mm02", mapped_bytes(h)), flat_path = write_file("mm02f", mapped_bytes(f));
    auto x = HnswIndex::open_mmap(path);
    auto y = FlatIndex::open_mmap(flat_path);
    const std::vector<std::uint64_t> ids = {1, 2};
    const auto two = flatten(Vectors(data.begin(), data.begin() + 2));
    auto refuses = [&](auto& index) {
        CHECK_THROWS_AS(std::logic_error, index.add(99, data[0]));
        CHECK_THROWS_AS(std::logic_error, index.add_batch(id_range(100, 2), two));
        CHECK_THROWS_AS(std::logic_error, (void)index.update(1, data[0]));
        CHECK_THROWS_AS(std::logic_error, (void)index.upsert(1, data[0]));
        CHECK_THROWS_AS(std::logic_error, (void)index.remove(1));
        CHECK_THROWS_AS(std::logic_error, (void)index.remove_batch(ids));
        CHECK_THROWS_AS(std::logic_error, (void)index.remove_where(Filter::all()));
        CHECK_THROWS_AS(std::logic_error, (void)index.set_metadata(1, Metadata().set("a", std::int64_t(1))));
        CHECK_THROWS_AS(std::logic_error, (void)index.rebuild());
        CHECK_THROWS_AS(std::logic_error, index.create_payload_index("a"));
    };
    refuses(*x);
    refuses(*y);
    CHECK_THROWS_AS(std::logic_error, (void)x->compact());
    CHECK_THROWS_AS(std::logic_error, (void)x->reorder());
    CHECK_THROWS_AS(std::logic_error, (void)x->upkeep());
    CHECK_THROWS_AS(std::logic_error, x->set_auto_compact(0.2));
    try {
        x->add(99, data[0]);
    } catch (const std::logic_error& e) {
        CHECK(std::string(e.what()).find("open_mmap") != std::string::npos);
    }
    PlannerParams planner;
    planner.sample_size = 77;
    x->set_planner_params(planner);  // how it searches may change
    CHECK(x->planner_params().sample_size == 77 && x->size() == 60 && y->size() == 60);
    x->set_planner_params(h.planner_params());
    CHECK(save_bytes(*x) == save_bytes(h));
    x.reset();
    y.reset();
    std::filesystem::remove(path);
    std::filesystem::remove(flat_path);
}

TEST(mapped, mm03_empty_and_emptied) {
    for (const bool emptied : {false, true}) {
        HnswIndex h(5, Metric::L2);
        FlatIndex f(5, Metric::L2);
        if (emptied) {
            h.add(1, std::vector<float>(5, 1.0f));
            f.add(1, std::vector<float>(5, 1.0f));
            h.remove(1);
            f.remove(1);
        }
        const std::string path = write_file("mm03", mapped_bytes(h)), flat_path = write_file("mm03f", mapped_bytes(f));
        for (const LoadOptions& o : {LoadOptions{}, trusting()}) {
            const auto x = HnswIndex::open_mmap(path, o);
            const auto y = FlatIndex::open_mmap(flat_path, o);
            CHECK(x->size() == 0 && y->size() == 0 && x->search(std::vector<float>(5, 0.0f), 3).empty() && y->search(std::vector<float>(5, 0.0f), 3).empty());
            const auto l = HnswIndex::load(path, o);
            l->add(7, std::vector<float>(5, 2.0f));
            CHECK(l->search(std::vector<float>(5, 0.0f), 3).size() == 1);
        }
        std::filesystem::remove(path);
        std::filesystem::remove(flat_path);
    }
}

TEST(mapped, mm04_larger_than_one_block_of_every_table) {
    // Level-0 links come in blocks of 65,536 nodes, vectors in blocks of 8 MiB.
    HnswParams p;
    p.M = 2;
    p.ef_construction = 4;
    HnswIndex h(2, Metric::L2, p);
    const auto data = random_vectors(66000, 2, 9304);
    h.add_batch(id_range(0, 66000), flatten(data));
    FlatIndex f(700, Metric::Cosine);
    const auto wide = random_vectors(3100, 700, 9305);
    f.add_batch(id_range(0, 3100), flatten(wide));
    const std::string path = write_file("mm04", mapped_bytes(h)), flat_path = write_file("mm04f", mapped_bytes(f));
    auto x = HnswIndex::open_mmap(path);
    auto y = FlatIndex::open_mmap(flat_path);
    CHECK(save_bytes(*x) == save_bytes(h) && save_bytes(*y) == save_bytes(f));
    CHECK(same_results(x->search(data[65999], 10), h.search(data[65999], 10)) && same_results(y->search(wide[3099], 10), f.search(wide[3099], 10)));
    CHECK(save_bytes(*HnswIndex::load(path)) == save_bytes(h) && save_bytes(*FlatIndex::load(flat_path)) == save_bytes(f));
    x.reset();
    y.reset();
    std::filesystem::remove(path);
    std::filesystem::remove(flat_path);
}

TEST(mapped, mm05_opening_takes_no_longer_for_a_larger_file) {
    double ms[2] = {1e9, 1e9};
    for (const int large : {0, 1}) {
        HnswIndex h(256, Metric::L2);
        const std::size_t n = large ? 8000 : 500;
        h.add_batch(id_range(0, n), flatten(random_vectors(n, 256, 9306)));
        const std::string path = temp_path("mm05");
        h.save_mapped(path);
        for (int round = 0; round < 20; ++round) {
            const auto start = std::chrono::steady_clock::now();
            const auto x = HnswIndex::open_mmap(path, trusting());
            ms[large] = std::min(ms[large], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            REQUIRE(x->size() == n);
        }
        std::filesystem::remove(path);
    }
    std::printf("    opened in %.3f ms (500 vectors) and %.3f ms (8000 vectors, %.0f MB)\n", ms[0], ms[1], 8000 * 256 * 4 / 1e6);
    CHECK(ms[1] < 20);  // under 1 ms measured; a busy machine is slower, reading the file far slower still
}

TEST(mapped, mm06_every_damaged_byte_is_found) {
    HnswParams p;
    p.M = 2;
    HnswIndex h(3, Metric::Cosine, p);
    FlatIndex f(3, Metric::Cosine);
    const auto data = random_vectors(9, 3, 9307);
    for (std::uint64_t i = 0; i < 9; ++i) h.add(i, data[i], Metadata().set("a", std::int64_t(i))), f.add(i, data[i]);
    h.remove(4);
    for (const bool flat : {false, true}) {
        const std::string good = flat ? mapped_bytes(f) : mapped_bytes(h);
        auto load = [&](const std::string& bytes) {
            std::istringstream in(bytes);
            if (flat) (void)FlatIndex::load(in); else (void)HnswIndex::load(in);
        };
        load(good);
        std::size_t missed = 0;
        for (std::size_t i = 0; i < good.size(); i += (i % 4096 < 700 ? 1 : 97)) {  // padding is sampled
            std::string bad = good;
            bad[i] = char(bad[i] ^ (1 << (i % 8)));
            try {
                load(bad);
                ++missed;
                std::printf("        missed at byte %zu\n", i);
            } catch (const FormatError&) {
            }
        }
        CHECK(missed == 0);
        for (const std::size_t n : {std::size_t(0), std::size_t(11), std::size_t(12), std::size_t(40), std::size_t(4095), std::size_t(4096), good.size() - 1}) CHECK_THROWS_AS(FormatError, load(good.substr(0, n)));
        CHECK_THROWS_AS(FormatError, load(good + '\0'));
        CHECK_THROWS_AS(FormatError, load(std::string(4096, '\0') + good));
    }
}

TEST(mapped, mm07_hostile_content_with_right_checksums) {
    HnswParams p;
    p.M = 2;
    p.quantization.codec = CodecKind::F16;
    p.quantization.originals = OriginalsKind::F16;
    HnswIndex h(3, Metric::Cosine, p);
    const auto data = random_vectors(40, 3, 9308);
    for (std::uint64_t i = 0; i < 40; ++i) h.add(i, data[i]);
    h.remove(5);
    h.remove(6);
    const MappedParts good{mapped_bytes(h)};
    auto refused = [&](const char* what, const std::function<void(MappedParts&)>& change) {
        MappedParts bad = good;
        change(bad);
        std::istringstream in(bad.seal().bytes);
        try {
            (void)HnswIndex::load(in);
            std::printf("        accepted: %s\n", what);
            CHECK(false);
        } catch (const FormatError&) {
            CHECK(true);
        }
    };
    {
        MappedParts same = good;
        std::istringstream in(same.seal().bytes);
        CHECK(same.bytes == good.bytes && HnswIndex::load(in)->size() == 38);
    }
    const std::size_t buckets = good.length("BUCK") / 4, table = good.length("UPTB") / 16;
    std::size_t used_bucket = 0, used_entry = 0, above = 0;
    while (good.get<std::uint32_t>("BUCK", used_bucket) == kEmpty) ++used_bucket;
    while (good.get<std::uint32_t>("UPTB", used_entry * 4) == kEmpty) ++used_entry;
    while (good.get<std::uint8_t>("LEVL", above) == 0) ++above;
    refused("a link beyond the index", [](auto& b) { b.template set<std::uint32_t>("LNK0", 0, 40); });
    refused("a link to itself", [](auto& b) { b.template set<std::uint32_t>("LNK0", 0, 0); });
    refused("a repeated link", [](auto& b) { b.template set<std::uint32_t>("LNK0", 1, b.template get<std::uint32_t>("LNK0", 0)); });
    refused("a link after the end of a list", [](auto& b) { b.template set<std::uint32_t>("LNK0", 0, kEmpty); });
    refused("an ID table without a free bucket", [&](auto& b) { for (std::size_t i = 0; i < buckets; ++i) b.template set<std::uint32_t>("BUCK", i, 0); });
    refused("an ID table entry beyond the index", [&](auto& b) { b.template set<std::uint32_t>("BUCK", used_bucket, 40); });
    refused("an ID that is not found", [&](auto& b) { b.template set<std::uint32_t>("BUCK", used_bucket, kEmpty); });
    refused("two slots with one ID", [](auto& b) { b.template set<std::uint64_t>("EXTI", 1, 0); });
    refused("a removed flag of 2", [](auto& b) { b.template set<std::uint8_t>("DELE", 0, 2); });
    refused("a removed vector marked live", [](auto& b) { b.template set<std::uint8_t>("DELE", 5, 0); });
    refused("a level above the top", [](auto& b) { b.template set<std::uint8_t>("LEVL", 0, 200); });
    refused("an upper node without a block", [&](auto& b) { b.template set<std::uint32_t>("UPTB", used_entry * 4, kEmpty); });
    refused("an upper node beyond the index", [&](auto& b) { b.template set<std::uint32_t>("UPTB", used_entry * 4, 40); });
    refused("a block beyond the links", [&](auto& b) { b.template set<std::uint64_t>("UPTB", used_entry * 2 + 1, 1u << 20); });
    refused("a block whose end overflows", [&](auto& b) { b.template set<std::uint64_t>("UPTB", used_entry * 2 + 1, ~std::uint64_t(0)); });
    refused("a block of 256 levels", [&](auto& b) { b.template set<std::uint32_t>("UPTB", used_entry * 4 + 1, 256); });
    refused("a block of no levels", [&](auto& b) { b.template set<std::uint32_t>("UPTB", used_entry * 4 + 1, 0); });
    refused("a table without a free bucket", [&](auto& b) { for (std::size_t i = 0; i < table; ++i) b.template set<std::uint32_t>("UPTB", i * 4, 0); });
    refused("an upper node at level 0", [&](auto& b) { b.template set<std::uint8_t>("LEVL", above, 0); });
    refused("NaN in a vector", [](auto& b) { b.template set<float>("VECT", 1, kNaN); });
    refused("a value in a vector's padding", [](auto& b) { b.template set<float>("VECT", 3, 1.0f); });
    refused("infinity in an original", [](auto& b) { b.template set<std::uint16_t>("ORIG", 0, 0x7C00); });
    refused("a value beside an original", [](auto& b) { b.template set<std::uint16_t>("ORIG", 3, 1); });
    refused("a value in an original's padding", [](auto& b) { b.template set<float>("ORIG", 7, 1.0f); });
    refused("infinity in a code", [](auto& b) { b.template set<std::uint16_t>("CODE", 0, 0x7C00); });
    refused("a free slot that is not", [](auto& b) { b.template set<std::uint32_t>("FREE", 0, 1); });
    refused("a free slot beyond the index", [](auto& b) { b.template set<std::uint32_t>("FREE", 0, 40); });
    refused("a free slot twice", [](auto& b) { b.template set<std::uint32_t>("FREE", 0, b.template get<std::uint32_t>("FREE", 1)); });
    // Parts of the wrong size, missing, twice, unknown, out of order; too many, or none.
    auto entry = [](MappedParts& b, const char* name, std::size_t field, std::uint64_t v) { std::memcpy(b.bytes.data() + b.entry(name) + field, &v, 8); };
    refused("codes one byte short", [&](auto& b) { entry(b, "CODE", 16, b.length("CODE") - 1); });
    refused("a part beyond the file", [&](auto& b) { entry(b, "FREE", 8, 1u << 30); });
    refused("a part whose end overflows", [&](auto& b) { entry(b, "FREE", 16, ~std::uint64_t(0)); });
    for (const char* name : {"HEAD", "VECT", "ORIG", "CODE", "EXTI", "DELE", "BUCK", "LEVL", "LNK0", "UPTB", "UPPR", "FREE"}) {
        refused(name, [&](auto& b) { b.bytes[b.entry(name)] = '?'; });
        refused(name, [&](auto& b) { const std::string other = std::string(name) == "HEAD" ? "FREE" : "HEAD"; b.bytes.replace(b.entry(name), 4, other); });
    }
    refused("too many parts", [](auto& b) { b.bytes[24] = 17; });
    refused("no parts", [](auto& b) { b.bytes[24] = 0; });
    // Anything at all, sealed: refused, or an index that works.
    std::mt19937 rng(9309);
    int accepted = 0;
    for (int round = 0; round < 4000; ++round) {
        MappedParts b = good;
        for (std::uint32_t k = rng() % 3 + 1; k > 0; --k) {
            const std::size_t part = 32 + 24 * std::size_t(rng() % 12), at = std::size_t(peek<std::uint64_t>(b.bytes, part + 8)), size = std::size_t(peek<std::uint64_t>(b.bytes, part + 16));
            b.bytes[at + rng() % size] = char(rng() % 4 == 0 ? 0xFF : rng());
        }
        std::istringstream in(b.seal().bytes);
        try {
            const auto x = HnswIndex::load(in);
            ++accepted;
            CHECK(x->search(data[0], 5).size() == 5);
            x->add(777, data[1]);
            (void)x->compact();
        } catch (const FormatError&) {
        }
    }
    std::printf("    %d of 4000 changed files were sound\n", accepted);
}

TEST(mapped, mm08_what_cannot_be_opened) {
    HnswIndex h(4, Metric::L2);
    h.add(1, std::vector<float>(4, 1.0f));
    const std::string ordinary = write_file("mm08", save_bytes(h)), mapped = write_file("mm08m", mapped_bytes(h)), nothing = write_file("mm08e", "");
    try {
        (void)HnswIndex::open_mmap(ordinary);
        CHECK(false);
    } catch (const FormatError& e) {
        CHECK(std::string(e.what()).find("save_mapped") != std::string::npos);
    }
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::open_mmap(mapped));
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::load(mapped));
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::open_mmap(nothing));
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::open_mmap(nothing, trusting()));
    CHECK_THROWS_AS(std::runtime_error, (void)HnswIndex::open_mmap(temp_path("mm08-missing")));
    CHECK_THROWS_AS(std::runtime_error, (void)HnswIndex::open_mmap(std::filesystem::temp_directory_path().string()));
    CHECK_THROWS_AS(std::runtime_error, h.save_mapped(temp_path("mm08") + ".missing/x"));
    // Untrusted sizes are refused even without verification.
    MappedParts b{mapped_bytes(h)};
    b.bytes[b.entry("LNK0") + 16] = 4;
    const std::string wrong = write_file("mm08w", b.seal().bytes);
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::open_mmap(wrong, trusting()));
    const StoredInfo info = identify(mapped);
    CHECK(info.kind == StoredKind::Hnsw && info.version == 4);
    for (const auto& f : {ordinary, mapped, nothing, wrong}) std::filesystem::remove(f);
}

TEST(mapped, mm09_a_file_replaced_while_open) {
#ifndef _WIN32
    const auto data = random_vectors(300, 16, 9310);
    HnswIndex h(16, Metric::L2);
    for (std::uint64_t i = 0; i < 300; ++i) h.add(i, data[i]);
    const std::string path = temp_path("mm09");
    h.save_mapped(path);
    const auto old = HnswIndex::open_mmap(path, trusting());
    const auto want = h.search(data[0], 10);
    for (std::uint64_t i = 0; i < 200; ++i) h.remove(i);
    h.save_mapped(path);
    CHECK(old->size() == 300 && same_results(old->search(data[0], 10), want) && HnswIndex::open_mmap(path)->size() == 100);
    std::filesystem::remove(path);
    CHECK(same_results(old->search(data[0], 10), want));
#else
    SKIP("a mapped file cannot be replaced on Windows");
#endif
}

TEST(mapped, mm10_searched_from_many_threads) {
    const auto data = clustered(2000, 24, 10, 9311);
    HnswIndex h(24, Metric::Cosine);
    for (std::uint64_t i = 0; i < 2000; ++i) h.add(i, data[i]);
    const std::string path = temp_path("mm10");
    h.save_mapped(path);
    auto x = HnswIndex::open_mmap(path, trusting());
    const Vectors queries(data.begin(), data.begin() + 40);
    std::vector<Results> expected;
    for (const auto& q : queries) expected.push_back(h.search(q, 10));
    CHECK(parallel_mismatches(queries, expected, 4, 5, [&](const auto& q) { return x->search(q, 10); }) == 0);
    const auto batch = x->search_batch(flatten(queries), 10);
    bool same = true;
    for (std::size_t i = 0; i < queries.size(); ++i) same = same && same_results(batch[i], expected[i]);
    CHECK(same);
    x.reset();
    std::filesystem::remove(path);
}

TEST(mapped, mm11_cancelled_or_out_of_memory) {
    const auto data = random_vectors(50, 6, 9312);
    HnswParams p;
    p.quantization.codec = CodecKind::F16;
    HnswIndex h(6, Metric::Cosine, p);
    for (std::uint64_t i = 0; i < 50; ++i) h.add(i, data[i], Metadata().set("k", std::string("v") + std::to_string(i % 5)));
    const std::string path = temp_path("mm11"), bytes = mapped_bytes(h);
    std::atomic<bool> cancel{true};
    OperationOptions o;
    o.cancel = &cancel;
    CHECK_THROWS_AS(Cancelled, h.save_mapped(path, o));
    CHECK(!std::filesystem::exists(path) && temporaries_left(path) == 0);
    if constexpr (!HNSW_ALLOC_HOOK) return;  // (disabled under sanitizers)
    h.save_mapped(path);
    CHECK(sweep_allocation_failures([&] { (void)HnswIndex::open_mmap(path); }, [] {}) > 0);
    CHECK(sweep_allocation_failures([&] { (void)HnswIndex::open_mmap(path, trusting()); }, [] {}) > 0);
    CHECK(sweep_allocation_failures([&] { (void)HnswIndex::load(path); }, [] {}) > 0);
    std::string again;
    const auto save_again = [&] {
        try {
            again = mapped_bytes(h);
        } catch (const std::ios_base::failure&) {
            throw std::bad_alloc();  // how libc++'s string streams report running out of memory
        }
    };
    CHECK(sweep_allocation_failures(save_again, [] {}) > 0);
    CHECK(again == bytes);
    std::filesystem::remove(path);
}

TEST(mapped, mm12_loading_without_checksums) {
    const auto data = random_vectors(30, 7, 9313);
    HnswIndex h(7, Metric::L2);
    FlatIndex f(7, Metric::L2);
    fill(h, f, data);
    std::string hb = save_bytes(h), fb = save_bytes(f);
    auto last_byte_of_node = [](const std::string& b) {  // a vector value's low byte: still a number, only another one
        const std::size_t node = b.find("NODE");
        return node + 12 + 8 + 8 + (b.find("STAT") == std::string::npos ? 0 : 2);
    };
    hb[last_byte_of_node(hb)] ^= 1;
    fb[last_byte_of_node(fb)] ^= 1;
    std::istringstream h1(hb), h2(hb), f1(fb), f2(fb);
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::load(h1));
    CHECK_THROWS_AS(FormatError, (void)FlatIndex::load(f1));
    CHECK(HnswIndex::load(h2, trusting())->size() == 30 && FlatIndex::load(f2, trusting())->size() == 30);
    // Sizes and values are checked all the same.
    std::string bad = save_bytes(h);
    const float nan = kNaN;
    std::memcpy(bad.data() + last_byte_of_node(bad), &nan, 4);
    std::istringstream in(bad), cut(save_bytes(h).substr(0, 500));
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::load(in, trusting()));
    CHECK_THROWS_AS(FormatError, (void)HnswIndex::load(cut, trusting()));
}

TEST(mapped, mm13_flat_with_an_inverted_file) {
    const auto data = clustered(900, 12, 9, 9314);
    IvfParams ivf;
    ivf.lists = 9;
    ivf.train_after = 200;
    ivf.probes = 3;
    QuantizationParams q;
    q.codec = CodecKind::PQ;
    q.pq_subspaces = 6;
    q.train_after = 300;
    FlatIndex f(12, Metric::L2, Schema::dynamic(), q, ivf);
    for (std::uint64_t i = 0; i < 900; ++i) f.add(i, data[i]);
    const std::string path = temp_path("mm13");
    f.save_mapped(path);
    auto x = FlatIndex::open_mmap(path);
    bool same = true;
    for (std::size_t i = 0; i < 50; ++i) same = same && same_results(x->search(data[i], 10), f.search(data[i], 10));
    CHECK(same && save_bytes(*x) == save_bytes(f) && save_bytes(*FlatIndex::load(path)) == save_bytes(f));
    x.reset();
    std::filesystem::remove(path);
}

namespace {

/// The sections inside a mapped file's part HEAD, to be edited like an ordinary file's.
ParsedFile head_of(const MappedParts& m) { return ParsedFile::parse(std::string(24, '\0') + m.bytes.substr(m.at("HEAD"), m.length("HEAD"))); }
void put_head(MappedParts& m, const ParsedFile& f) {
    const std::string s = f.assemble().substr(24);
    REQUIRE(s.size() == m.length("HEAD"));
    m.bytes.replace(m.at("HEAD"), s.size(), s);
}

/// A stream that cannot seek, as a pipe.
struct OneWay : std::streambuf {
    int_type overflow(int_type c) override { return traits_type::not_eof(c); }
    std::streamsize xsputn(const char*, std::streamsize n) override { return n; }
};

template <class Index>
bool is_refused(MappedParts bad) {
    std::istringstream in(bad.seal().bytes);
    try {
        (void)Index::load(in);
        return false;
    } catch (const FormatError&) {
        return true;
    }
}

/// Files changed at random with every checksum made right: refused, or an index that works.
template <class Index>
void change_at_random(const MappedParts& good, const std::vector<float>& query, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::uint32_t parts = peek<std::uint32_t>(good.bytes, 24);
    int accepted = 0;
    for (int round = 0; round < 1500; ++round) {
        MappedParts b = good;
        if (rng() % 3 == 0) {
            ParsedFile h = head_of(b);
            std::string& p = h.sections[rng() % h.sections.size()].second;
            if (p.empty()) continue;
            p[rng() % p.size()] = char(rng() % 3 == 0 ? 0xFF : rng() % 3 == 0 ? 0 : rng());
            put_head(b, h);
        } else {
            const std::size_t part = 32 + 24 * std::size_t(rng() % parts), at = std::size_t(peek<std::uint64_t>(b.bytes, part + 8)), size = std::size_t(peek<std::uint64_t>(b.bytes, part + 16));
            if (size == 0) continue;
            b.bytes[at + rng() % size] = char(rng() % 4 == 0 ? 0xFF : rng());
        }
        std::istringstream in(b.seal().bytes);
        try {
            const auto x = Index::load(in);
            ++accepted;
            if (x->dim() == query.size()) CHECK(x->search(query, 3).size() <= 3);
        } catch (const FormatError&) {
        }
    }
    std::printf("    %d of 1500 changed files were sound\n", accepted);
}

}  // namespace

TEST(mapped, mm14_contradictions_between_the_parts) {
    HnswParams p;
    p.M = 4;
    HnswIndex h(4, Metric::L2, p);
    const auto data = random_vectors(60, 4, 9320);
    for (std::uint64_t i = 0; i < 60; ++i) h.add(i, data[i]);
    h.remove(7);
    const MappedParts good{mapped_bytes(h)};
    // SIZE: slots, live, entry point, top level, random state, vectors with upper levels.
    const auto sizes = [&](const std::function<void(std::string&)>& change) {
        MappedParts b = good;
        ParsedFile f = head_of(b);
        change(f.payload("SIZE"));
        put_head(b, f);
        return is_refused<HnswIndex>(b);
    };
    CHECK(!sizes([](std::string&) {}));
    for (const std::uint64_t n : {std::uint64_t(0), std::uint64_t(59), std::uint64_t(61), std::uint64_t(1) << 32, ~std::uint64_t(0)}) {
        CHECK(sizes([&](std::string& s) { poke(s, 0, n); }));
        CHECK(sizes([&](std::string& s) { poke(s, 8, n); }) || n == 59);
        CHECK(sizes([&](std::string& s) { poke(s, 32, n); }));
    }
    for (const std::uint32_t e : {60u, 7u, kEmpty}) CHECK(sizes([&](std::string& s) { poke(s, 16, e); }));
    for (const std::uint32_t top : {~0u, 200u}) CHECK(sizes([&](std::string& s) { poke(s, 20, top); }));
    CHECK(sizes([](std::string& s) { poke(s, 8, std::uint64_t(0)), poke(s, 16, kEmpty), poke(s, 20, ~0u); }));  // empty, with vectors
    // Bits that are not, and bits beyond the last.
    HnswIndex bits(40, Metric::Hamming, p);
    FlatIndex flat_bits(40, Metric::Hamming);
    std::mt19937 rng(9321);
    std::vector<float> v(40);
    for (std::uint64_t i = 0; i < 50; ++i) {
        for (float& x : v) x = float(rng() % 2);
        bits.add(i, v);
        flat_bits.add(i, v);
    }
    const MappedParts packed{mapped_bytes(bits)}, flat_packed{mapped_bytes(flat_bits)};
    {
        MappedParts b = packed, f = flat_packed;
        b.set<std::uint32_t>("VECT", 1, 0x00000100u);  // bit 40 of 40
        f.set<std::uint32_t>("VECT", 1, 0x80000000u);
        CHECK(!is_refused<HnswIndex>(packed) && !is_refused<FlatIndex>(flat_packed) && is_refused<HnswIndex>(b) && is_refused<FlatIndex>(f));
    }
    // An index without vectors, whose settings say there are some, or that nothing is trained.
    HnswParams c = p;
    c.quantization.codec = CodecKind::SQ8;
    c.quantization.train_after = 0;
    c.quantization.keep_full_vectors = false;
    HnswIndex codes(4, Metric::L2, c);
    std::vector<std::uint64_t> ids(60);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> all;
    for (const auto& row : data) all.insert(all.end(), row.begin(), row.end());
    codes.add_batch(ids, all);
    codes.train_codec();
    FlatIndex flat_codes(4, Metric::L2, Schema::dynamic(), c.quantization);
    flat_codes.add_batch(ids, all);
    flat_codes.train_codec();
    CHECK(codes.codec_trained() && flat_codes.codec_trained());
    const MappedParts only{mapped_bytes(codes)}, flat_only{mapped_bytes(flat_codes)};
    CHECK(!is_refused<HnswIndex>(only) && !is_refused<FlatIndex>(flat_only));
    // Every setting turned to its opposite: vectors that are not there, codes nobody trained, ...
    const auto turned = [&]<class Index>(const MappedParts& from, const Index*) {
        std::size_t refusals = 0;
        for (std::size_t section = 0; section < head_of(from).sections.size(); ++section)
            for (std::size_t i = 0; i < std::min<std::size_t>(head_of(from).sections[section].second.size(), 200); ++i) {
                MappedParts b = from;
                ParsedFile f = head_of(b);
                f.sections[section].second[i] ^= 1;
                put_head(b, f);
                refusals += is_refused<Index>(b);
            }
        return refusals;
    };
    CHECK(turned(good, &h) > 20 && turned(only, &codes) > 20 && turned(flat_only, &flat_codes) > 20 && turned(MappedParts{mapped_bytes(FlatIndex(4, Metric::L2))}, &flat_codes) > 20);
    change_at_random<HnswIndex>(packed, v, 9322);
    change_at_random<HnswIndex>(only, data[0], 9323);
    change_at_random<FlatIndex>(flat_packed, v, 9324);
    change_at_random<FlatIndex>(flat_only, data[0], 9325);
    // A flat index's table of IDs.
    FlatIndex flat(4, Metric::L2);
    flat.add_batch(ids, all);
    const MappedParts plain{mapped_bytes(flat)};
    const std::size_t buckets = plain.length("BUCK") / 4;
    MappedParts full = plain, nan = plain, repeated = plain;
    for (std::size_t i = 0; i < buckets; ++i) full.set<std::uint32_t>("BUCK", i, 0);
    nan.set<float>("VECT", 1, kNaN);
    repeated.set<std::uint64_t>("EXTI", 1, 0);
    CHECK(!is_refused<FlatIndex>(plain) && is_refused<FlatIndex>(full) && is_refused<FlatIndex>(nan) && is_refused<FlatIndex>(repeated));
    // Such a file needs a stream that can go back.
    OneWay pipe;
    std::ostream out(&pipe);
    CHECK_THROWS_AS(std::runtime_error, h.save_mapped(out));
}
