/**
 * @file test_corners.cpp
 * @brief Tests of the group "corners": what line and branch coverage showed no other test to
 *        reach (run: test_comprehensive --group corners).
 */
#include "helpers.h"

#include "multivector.h"
#include "observe.h"
#include "wal_ops.h"

namespace {

std::string mapped_of(const auto& index) {
    std::ostringstream out;
    index.save_mapped(out);
    return std::move(out).str();
}

template <class T>
T read_at(const std::string& bytes, std::size_t at) {
    return persist::from_little_endian<T>(reinterpret_cast<const unsigned char*>(bytes.data() + at));
}

/// What opening does with a file: "accepted", or the FormatError's text. Anything else thrown fails the test.
template <class Open>
std::string outcome(const Open& open) {
    try {
        open();
        return "accepted";
    } catch (const FormatError& e) {
        return e.what();
    } catch (const std::invalid_argument& e) {
        return std::string("invalid: ") + e.what();
    }
}

bool says(const std::string& message, const char* what) { return message.find(what) != std::string::npos; }

}  // namespace

TEST(corners, cr01_options_a_call_would_ignore) {
    // Calls that re-score nothing refuse the options they would otherwise ignore, each by
    // name, and take the same options when they are given but say nothing.
    const auto data = random_vectors(60, 4, 9601);
    HnswIndex h(4, Metric::L2);
    FlatIndex f(4, Metric::L2), lists(4, Metric::L2, Schema::dynamic(), {}, IvfParams{4, 2, 20});
    for (std::uint64_t i = 0; i < 60; ++i) h.add(i, data[i]), f.add(i, data[i]), lists.add(i, data[i]);
    const std::string path = temp_path("cr01");
    DiskIndex::build(path, id_range(0, 60), flatten(data), 4, Metric::L2);
    const auto d = DiskIndex::open(path);
    const std::vector<float> queries = flatten({data[0], data[1]});
    using Call = std::function<void(const SearchOptions&)>;
    struct Case {
        const char* name;
        Call call;
        bool among, target;  // refused
    };
    const Case cases[] = {
        {"HnswIndex::search_batch", [&](const SearchOptions& o) { (void)h.search_batch(queries, 3, 20, 1, o); }, false, false},
        {"HnswIndex::search_range", [&](const SearchOptions& o) { (void)h.search_range(data[0], 0.5f, 10, o); }, true, true},
        {"FlatIndex::search_batch", [&](const SearchOptions& o) { (void)f.search_batch(queries, 3, 1, o); }, true, false},
        {"FlatIndex::search_batch", [&](const SearchOptions& o) { (void)lists.search_batch(queries, 3, 1, o); }, true, true},
        {"FlatIndex::search_range", [&](const SearchOptions& o) { (void)f.search_range(data[0], 0.5f, 10, o); }, true, true},
        {"DiskIndex", [&](const SearchOptions& o) { (void)d->search(data[0], 3, {}, o); }, true, true},
    };
    const std::vector<std::uint64_t> only{1, 2, 3};
    for (const Case& c : cases) {
        const auto refused = [&](const char* option, const SearchOptions& o) {
            try {
                c.call(o);
                return false;
            } catch (const std::invalid_argument& e) {
                return says(e.what(), option) && says(e.what(), c.name);
            }
        };
        SearchOptions among, target, modifiers, empty, diversity;
        among.among = only;
        target.target_recall = 0.9;
        modifiers.modifiers.emplace();
        modifiers.modifiers->boosts.push_back({Filter::eq("x", 1), 2.0});
        empty.modifiers.emplace();
        diversity.diversity = 0.5;
        CHECK(refused("among", among) == c.among && refused("target_recall", target) == c.target);
        CHECK(refused("modifiers", modifiers) && refused("diversity", diversity) && !refused("modifiers", empty));
    }
    std::filesystem::remove(path);
}

TEST(corners, cr02_groups_filled_by_searches_of_their_own) {
    // One group is common and near the query, the other rare and far away: the nearby hits
    // never fill the second, so it is filled by a search among its members (up to 4,096 of
    // them) or by a filtered search. Compared with grouping the exact ranking by hand, for
    // boolean, integer and keyword fields, with a filter on top.
    std::mt19937 rng(9602);
    for (const std::size_t rare : {std::size_t(300), std::size_t(4500)}) {
        CollectionOptions o;
        o.dim = 4;
        o.metric = Metric::L2;
        o.text = false;
        o.maintenance.mode = Maintenance::Manual;
        Collection c(o);
        const std::size_t n = rare + 3000;
        std::vector<std::vector<float>> at(n);
        std::vector<Document> docs(n);
        for (std::size_t i = 0; i < n; ++i) {
            const bool far = i < rare;
            // The nearest of the far ones is found among the first hits, so both groups exist early.
            const float shift = far && i != 0 ? 1000.0f : 0.0f;
            at[i] = {shift + float(rng() % 1000) / 10.0f, float(rng() % 1000) / 10.0f, float(rng() % 1000) / 10.0f, float(rng() % 1000) / 10.0f};
            if (i == 0) at[i] = {50, 50, 50, 50};
            docs[i].vector = at[i];
            docs[i].metadata = Metadata().set("b", far).set("n", std::int64_t(far ? 7 : -7)).set("s", far ? "far" : "near").set("odd", std::int64_t(i % 2));
        }
        for (std::size_t i = 0; i < n; ++i) c.add(i, docs[i]);
        CollectionQuery q;
        q.vector = {50, 50, 50, 50};
        for (const bool filtered : {false, true}) {
            CollectionSearchOptions so;
            so.ef = 200;
            if (filtered) so.filter = Filter::eq("odd", std::int64_t(0));
            std::vector<std::pair<float, std::uint64_t>> by_hand[2];
            for (std::size_t i = 0; i < n; ++i) {
                if (filtered && i % 2) continue;
                float dist = 0;
                for (std::size_t j = 0; j < 4; ++j) dist += (at[i][j] - 50) * (at[i][j] - 50);
                by_hand[i < rare].push_back({dist, i});
            }
            for (auto& side : by_hand) std::sort(side.begin(), side.end());
            for (const char* field : {"b", "n", "s"}) {
                const auto groups = c.search_groups(q, GroupBy{field, 2, 5, 0}, so);
                REQUIRE(groups.size() == 2);
                for (const CollectionGroup& g : groups) {
                    const bool far = g.value.type == FieldType::Bool ? g.value.b : g.value.type == FieldType::Int ? g.value.i == 7 : g.value.s == "far";
                    REQUIRE(g.hits.size() == 5);
                    std::size_t right = 0;
                    for (const CollectionHit& h : g.hits) {
                        CHECK((h.id < rare) == far && (!filtered || h.id % 2 == 0));
                        for (std::size_t x = 0; x < 5; ++x) right += by_hand[far][x].second == h.id;
                    }
                    CHECK(far && rare <= 4096 ? right == 5 : right >= 4);  // among up to 4,096 members: exact
                }
            }
        }
    }
}

TEST(corners, cr03_every_day_of_400_years) {
    // The calendar repeats after 400 years: every day of one period, counted one by one.
    static const int days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    std::int64_t expected = parse_date("1900-01-01");
    CHECK(expected == -2208988800000);
    long wrong = 0, seen = 0;
    char text[32];
    for (int y = 1900; y < 2300; ++y)
        for (int m = 1; m <= 12; ++m) {
            const int last = days[m - 1] + (m == 2 && (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)));
            for (int d = 1; d <= last; ++d, expected += 86400000, ++seen) {
                std::snprintf(text, sizeof text, "%04d-%02d-%02d", y, m, d);
                wrong += parse_date(text) != expected || format_date(expected).substr(0, 10) != text;
            }
            std::snprintf(text, sizeof text, "%04d-%02d-%02d", y, m, last + 1);
            try {
                (void)parse_date(text);
                ++wrong;
            } catch (const std::invalid_argument&) {
            }
        }
    CHECK(wrong == 0 && seen == 146097);
    for (const char* bad : {"2024-01-00", "2024-01-01T", "2024-01-01T1:00", "2024-01-01T10:00:0", "2024-01-01T10:00+24:00", "2024-01-01T10:00+01:60",
                            "2024-01-01T10:00+01:00x", "2024-01-01T10:00Zx", "2024-01-01T10:00-", " 2024-01-01", "2024-01-01 ", "2024/01/01"})
        CHECK_THROWS_AS(std::invalid_argument, (void)parse_date(bad));
}

TEST(corners, cr04_collections_whose_parts_disagree) {
    // Every checksum is right and every part readable: what is wrong is how they fit together.
    CollectionOptions o;
    o.dim = 2;
    o.metric = Metric::L2;
    o.schema = Schema::strict({{"team", FieldType::Keyword}, {"_expires_at", FieldType::Int}});
    o.ttl.enabled = true;
    o.maintenance.mode = Maintenance::Manual;
    const auto file = [](const CollectionOptions& with, bool documents) {
        Collection c(with);
        for (std::uint64_t i = 0; documents && i < 4; ++i) {
            Document d;
            d.vector = std::vector<float>{float(i), 1};
            d.text = "word";
            d.metadata.set("team", i % 2 ? "red" : "blue");
            c.add(i, d);
        }
        return ParsedFile::parse(co_bytes(c));
    };
    const auto open = [](const ParsedFile& f) {
        return outcome([&] {
            std::istringstream in(f.assemble());
            (void)Collection::load(in);
        });
    };
    const ParsedFile good = file(o, true);
    CHECK(open(good) == "accepted");
    // The settings say that documents expire; the metadata is of a schema without that field.
    CollectionOptions plain = o;
    plain.ttl = {};
    plain.schema = Schema::strict({{"team", FieldType::Keyword}});
    {
        ParsedFile f = good;
        f.payload("CMET") = file(plain, true).payload("CMET");
        CHECK(says(open(f), "settings do not suit the schema"));
    }
    // Configurations no constructor takes.
    {
        ParsedFile f = file(plain, false);
        std::string& conf = f.payload("CCFG");
        const std::size_t bm25 = 8 + 4 + 3;
        for (const double k1 : {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            ParsedFile g = f;
            poke(g.payload("CCFG"), bm25, k1);
            CHECK(open(g) != "accepted");
        }
        for (const double length : {0.0, std::numeric_limits<double>::infinity()}) {  // the average length of a document
            poke(conf, bm25 + 16, length);
            CHECK(open(f) != "accepted");
        }
        // Nor do the constructors: an infinite k1 made every weight not a number.
        for (const auto& [k1, length] : std::vector<std::pair<double, double>>{{std::numeric_limits<double>::infinity(), 100}, {1.2, std::numeric_limits<double>::infinity()}, {std::numeric_limits<double>::quiet_NaN(), 100}}) {
            CollectionOptions wrong = plain;
            wrong.bm25.k1 = k1;
            wrong.bm25.avg_doc_length = length;
            CHECK_THROWS_AS(std::invalid_argument, Collection{wrong});
            CHECK_THROWS_AS(std::invalid_argument, Bm25(wrong.bm25));
        }
    }
    // Tenants: another number of them than the documents have, other names, a document without one.
    CollectionOptions tenants = plain;
    tenants.tenant_field = "team";
    const ParsedFile split = file(tenants, true);
    CHECK(open(split) == "accepted");
    CollectionOptions untold = plain;  // the same documents, in a dynamic schema, one without a team
    untold.schema = Schema::dynamic();
    {
        ParsedFile f = split;
        Collection c(untold);
        for (std::uint64_t i = 0; i < 4; ++i) {
            Document d;
            d.vector = std::vector<float>{float(i), 1};
            d.text = "word";
            if (i != 2) d.metadata.set("team", i % 2 ? "red" : "blue");
            c.add(i, d);
        }
        f.payload("CMET") = ParsedFile::parse(co_bytes(c)).payload("CMET");
        CHECK(says(open(f), "a document without a tenant"));
        // All of one team, then of teams with other names: the sides stored are for red and blue.
        for (const auto& names : std::vector<std::vector<std::string>>{{"blue", "blue"}, {"blue", "green"}, {"a", "b"}}) {
            Collection other(untold);
            for (std::uint64_t i = 0; i < 4; ++i) {
                Document d;
                d.vector = std::vector<float>{float(i), 1};
                d.text = "word";
                d.metadata.set("team", names[i % 2]);
                other.add(i, d);
            }
            ParsedFile g = split;
            g.payload("CMET") = ParsedFile::parse(co_bytes(other)).payload("CMET");
            CHECK(says(open(g), "tenants do not match the documents"));
        }
    }
}

TEST(corners, cr05_disk_sections_of_a_wrong_size) {
    // The file is put together again with sections of other sizes, every offset, size and
    // checksum right: only the number of entries is wrong.
    const auto data = random_vectors(40, 8, 9605);
    const std::string path = temp_path("cr05");
    DiskIndexParams p;
    p.graph = VamanaParams{8, 16, 1.2f, 1};
    p.pq_subspaces = 2;
    DiskIndex::build(path, id_range(0, 40), flatten(data), 8, Metric::L2, p, std::vector<Metadata>(40, Metadata().set("k", 1)));
    const std::string good = read_file(path);
    enum { Crc, Pq, Ids, Meta };
    const auto with = [&](const std::function<void(std::vector<std::string>&)>& change) {
        std::vector<std::string> sections;
        for (std::size_t s = 0; s < 4; ++s) sections.push_back(good.substr(std::size_t(read_at<std::uint64_t>(good, 88 + 20 * s)), std::size_t(read_at<std::uint64_t>(good, 96 + 20 * s))));
        std::string out = good.substr(0, std::size_t(read_at<std::uint64_t>(good, 88)));
        change(sections);
        for (std::size_t s = 0; s < 4; ++s) {
            poke(out, 88 + 20 * s, std::uint64_t(out.size()));
            poke(out, 96 + 20 * s, std::uint64_t(sections[s].size()));
            poke(out, 104 + 20 * s, persist::crc32(0, sections[s].data(), sections[s].size()));
            out += sections[s];
        }
        poke(out, 168, persist::crc32(0, out.data(), 168));
        write_file(path, out);
        return outcome([&] { (void)DiskIndex::open(path); });
    };
    CHECK(with([](auto&) {}) == "accepted");
    for (const int by : {-4, 4}) CHECK(says(with([&](auto& s) { s[Crc].resize(s[Crc].size() + std::size_t(by)); }), "block checksums"));
    for (const std::size_t size : {std::size_t(0), std::size_t(15)}) CHECK(says(with([&](auto& s) { s[Pq].resize(size); }), "PQ section too short"));
    CHECK(says(with([](auto& s) { s[Pq].resize(16); }), "PQ"));
    for (const int by : {-1, 1, -80}) CHECK(says(with([&](auto& s) { s[Pq].resize(s[Pq].size() + std::size_t(by)); }), "wrong number of PQ codes"));
    for (const int by : {-8, 8, -1}) CHECK(says(with([&](auto& s) { s[Ids].resize(s[Ids].size() + std::size_t(by)); }), "wrong number of IDs"));
    for (const std::size_t size : {std::size_t(0), std::size_t(11), std::size_t(20)}) CHECK(with([&](auto& s) { s[Meta].resize(size); }) != "accepted");
    std::filesystem::remove(path);
}

TEST(corners, cr06_mapped_parts_of_a_wrong_size) {
    // The directory of a mapped file, changed and signed again: each part one byte short or
    // empty, a part named twice as large as it is, and one that no index of this kind has.
    HnswParams p;
    p.M = 4;
    HnswIndex h(4, Metric::L2, p);
    const auto data = random_vectors(50, 4, 9606);
    for (std::uint64_t i = 0; i < 50; ++i) h.add(i, data[i]);
    h.remove(9);
    const std::string good = mapped_of(h), path = temp_path("cr06");
    const std::uint32_t parts = read_at<std::uint32_t>(good, 24);
    const auto open = [&](std::string bytes) {
        const std::uint32_t n = read_at<std::uint32_t>(bytes, 24);
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::size_t e = 32 + 24 * std::size_t(i);
            const auto offset = std::size_t(read_at<std::uint64_t>(bytes, e + 8)), size = std::size_t(read_at<std::uint64_t>(bytes, e + 16));
            if (offset <= bytes.size() && size <= bytes.size() - offset) poke(bytes, e + 4, persist::crc32(0, bytes.data() + offset, size));
        }
        poke(bytes, 28, persist::crc32(0, bytes.data() + 32, 24 * std::size_t(n)));
        write_file(path, bytes);
        return outcome([&] { (void)HnswIndex::open_mmap(path); });
    };
    CHECK(open(good) == "accepted" && parts > 5);
    std::size_t tried = 0;
    for (std::uint32_t i = 0; i < parts; ++i) {
        const std::size_t at = 32 + 24 * std::size_t(i) + 16;
        const auto size = read_at<std::uint64_t>(good, at);
        for (const std::uint64_t other : {size - 1, std::uint64_t(0), size + 1}) {
            if (size == 0) continue;
            std::string b = good;
            poke(b, at, other);
            CHECK(open(b) != "accepted");
            ++tried;
        }
    }
    CHECK(tried > 15);
    {  // one more part, in a page of its own
        std::string b = good;
        b.resize((b.size() + 4095) / 4096 * 4096, '\0');
        const std::size_t e = 32 + 24 * std::size_t(parts);
        b.replace(e, 4, "XTRA");
        poke(b, e + 8, std::uint64_t(b.size()));
        poke(b, e + 16, std::uint64_t(8));
        b.append(8, 'x');
        poke(b, 24, parts + 1);
        CHECK(says(open(b), "does not belong"));
    }
    std::filesystem::remove(path);
}

TEST(corners, cr07_maxsim_settings) {
    // However few vectors are looked up and documents compared, what comes back is k
    // documents, with their true distances, in order; with enough of both, the exact answer.
    const std::size_t dim = 8, docs = 400;
    std::mt19937 rng(9607);
    MultiVectorIndex x(dim, Metric::Cosine);
    for (std::uint64_t i = 0; i < docs; ++i) {
        std::vector<float> v((1 + rng() % 6) * dim);
        for (float& f : v) f = portable_uniform(rng) - 0.5f;
        x.add(i, v);
    }
    std::vector<float> q(3 * dim);
    for (float& f : q) f = portable_uniform(rng) - 0.5f;
    SearchOptions exact;
    exact.strategy = Strategy::ForceExact;
    const auto truth = x.search(q, docs, exact);
    REQUIRE(truth.size() == docs);
    std::map<std::uint64_t, float> distance;
    for (const auto& r : truth) distance[r.id] = r.distance;
    constexpr std::size_t kHuge = std::numeric_limits<std::size_t>::max();
    for (const std::size_t per_vector : {std::size_t(0), std::size_t(1), std::size_t(40), kHuge})
        for (const std::size_t ef : {std::size_t(0), std::size_t(1), std::size_t(500), kHuge})
            for (const std::size_t rescore : {std::size_t(0), std::size_t(1), std::size_t(30), kHuge}) {
                const auto r = x.search(q, 10, {}, MaxSimOptions{per_vector, ef, rescore});
                REQUIRE(r.size() == 10);
                bool right = sorted_and_unique(r);
                for (const auto& hit : r) right = right && distance.at(hit.id) == hit.distance;
                CHECK(right);
                if (per_vector == kHuge) CHECK(same_results(r, {truth.begin(), truth.begin() + 10}));
            }
    CHECK(x.search(q, 0, {}, MaxSimOptions{1, 1, 1}).empty() && x.search(q, kHuge, {}, MaxSimOptions{1, 1, 1}).size() == docs);
}

TEST(corners, cr08_beyond_what_a_half_holds) {
    // Half precision reaches 65,504: larger values are refused and leave nothing behind, also
    // in a batch; queries may be larger, and are compared as they are.
    for (const Metric metric : {Metric::L2, Metric::InnerProduct}) {
        QuantizationParams quant;
        quant.codec = CodecKind::F16;
        quant.keep_full_vectors = false;
        HnswParams p;
        p.quantization = quant;
        HnswIndex h(8, metric, p);
        FlatIndex f(8, metric, Schema::dynamic(), quant);
        const float held[] = {65504.0f, 65472.0f, -65504.0f, 0.5f, -1.0f, 2048.0f, 1.0f, 0.0f};
        for (std::uint64_t i = 0; i < 8; ++i) {
            std::vector<float> v(8, 1.0f);
            for (const float over : {65504.01f, -65520.0f, 1e9f}) {
                v[i] = over;
                CHECK(says(outcome([&] { h.add(i, v); }), "invalid: float16 holds values up to 65504") && says(outcome([&] { f.add(i, v); }), "invalid: float16 holds values up to 65504"));
                CHECK(says(outcome([&] { h.add_batch(std::vector<std::uint64_t>{100, 101}, flatten({std::vector<float>(8, 1.0f), v})); }), "invalid: float16 holds values up to 65504"));
            }
            v[i] = held[i];
            h.add(i, v), f.add(i, v);
            CHECK(h.size() == i + 1 && f.size() == i + 1 && !h.contains(100));
        }
        for (const float big : {1.0f, 65504.0f, 70000.0f, -3e6f}) {
            const std::vector<float> q{big, 1, 0, 2, 1, 0, 1, 1};
            const auto a = h.search(q, 8, 64), b = f.search(q, 8);
            REQUIRE(a.size() == 8 && b.size() == 8);
            for (const auto* found : {&a, &b})
                for (const SearchResult& r : *found) {
                    double want = 0;
                    for (std::size_t j = 0; j < 8; ++j) {
                        const double x = j == r.id ? held[j] : 1.0;
                        want += metric == Metric::L2 ? (x - q[j]) * (x - q[j]) : -x * q[j];
                    }
                    CHECK(std::isfinite(r.distance) && std::abs(double(r.distance) - want) <= 1e-5 * std::max(1.0, std::abs(want)));
                }
        }
        const auto back = h.get_vector(2);
        CHECK(back && (*back)[2] == -65504.0f);
    }
}

TEST(corners, cr09_log_records_with_impossible_settings) {
    const auto good = walop::encode_collection_settings(true, 5000, true);
    const walop::Op op = walop::decode(walop::kCollectionSettings, good);
    CHECK(op.ttl_enabled == 1 && op.ttl_default_ms == 5000 && op.string_ids == 1 && good.size() == 10);
    for (const auto& [at, value] : std::vector<std::pair<std::size_t, unsigned char>>{{0, 2}, {0, 255}, {8, 0x80}, {9, 2}}) {
        auto bad = good;
        bad[at] = value;
        CHECK_THROWS_AS(FormatError, (void)walop::decode(walop::kCollectionSettings, bad));
    }
    for (std::size_t n = 0; n < good.size(); ++n) CHECK_THROWS_AS(FormatError, (void)walop::decode(walop::kCollectionSettings, std::span(good).first(n)));
}

TEST(corners, cr10_observers_that_want_half_of_it) {
    // An observer overrides what it is interested in; the rest is reported to nobody.
    struct Searches final : Observer {
        std::atomic<int> n{0};
        void on_search(const SearchEvent&) override { ++n; }
    };
    struct Operations final : Observer {
        std::atomic<int> n{0};
        void on_operation(const OperationEvent&) override { ++n; }
    };
    const auto s = std::make_shared<Searches>();
    const auto o = std::make_shared<Operations>();
    HnswIndex a(2, Metric::L2), b(2, Metric::L2);
    a.observe(s), b.observe(o);
    for (HnswIndex* h : {&a, &b}) {
        h->add(1, std::vector<float>{1, 2});
        (void)h->search(std::vector<float>{1, 2}, 1);
        CHECK(h->remove(1));
    }
    CHECK(s->n == 1 && o->n == 2);
}

TEST(corners, cr11_a_side_of_no_weight) {
    // Weight 0 takes a side's ranking out of the score, not its candidates out of the
    // results: what only that side found comes back last, with score 0.
    CollectionOptions o;
    o.dim = 2;
    Collection c(o);
    Document near, words;
    near.vector = std::vector<float>{1, 0};
    words.text = "hello";
    c.add(1, near);
    c.add(2, words);
    CollectionQuery q;
    q.vector = {1, 0};
    q.text = "hello";
    for (const Fusion fusion : {Fusion::Rrf, Fusion::Weighted}) {
        CollectionSearchOptions so;
        so.fusion = fusion;
        so.text_weight = 0;
        const auto a = c.search(q, 5, so);
        REQUIRE(a.size() == 2);
        CHECK(a[0].id == 1 && a[0].score > 0 && a[1].id == 2 && a[1].score == 0 && a[1].text_rank == std::size_t(1));
        so.text_weight = 1;
        so.vector_weight = 0;
        const auto b = c.search(q, 5, so);
        REQUIRE(b.size() == 2);
        CHECK(b[0].id == 2 && b[0].score > 0 && b[1].id == 1 && b[1].score == 0);
    }
}

TEST(corners, cr12_what_a_disk_search_says_of_itself) {
    const auto data = random_vectors(300, 8, 9612);
    const std::string path = temp_path("cr12");
    DiskIndex::build(path, id_range(0, 300), flatten(data), 8, Metric::L2);
    const auto d = DiskIndex::open(path);
    std::atomic<bool> cancel{true};
    for (const bool stop : {false, true}) {
        SearchStats st;
        DiskSearchStats disk;
        SearchOptions o;
        o.stats = &st;
        if (stop) o.cancel = &cancel;
        const auto r = d->search(data[5], 5, {}, o, &disk);
        CHECK(st.stopped_early == stop && disk.stopped_early == stop && st.nodes_visited == disk.nodes_read);
        if (!stop) CHECK(r.size() == 5 && r[0].id == 5 && st.nodes_visited >= 5);
    }
    std::filesystem::remove(path);
}

TEST(corners, cr13_recommendations_by_bits) {
    // With Hamming distances an average becomes bits again: 1 above a half, 0 at a half.
    CollectionOptions o;
    o.dim = 4;
    o.metric = Metric::Hamming;
    o.text = false;
    Collection c(o);
    const std::vector<std::vector<float>> bits{{1, 1, 1, 0}, {1, 1, 0, 0}, {1, 0, 0, 0}, {1, 1, 0, 0}, {1, 0, 0, 1}, {0, 0, 1, 1}};
    for (std::uint64_t i = 0; i < bits.size(); ++i) {
        Document d;
        d.vector = bits[i];
        c.add(i, d);
    }
    const auto likes = [&](const std::vector<std::uint64_t>& positive) {
        return c.recommend(Recommend{positive, {}}, 3);
    };
    // 0, 1 and 2: two of three have the second bit, one the third: 1100, which is 3 exactly.
    const auto three = likes({0, 1, 2});
    REQUIRE(three.size() == 3);
    CHECK(three[0].id == 3 && three[0].vector_distance == 0.0f && three[1].id == 4 && three[1].vector_distance == 2.0f);
    // 1 and 2 disagree about the second bit, a half: 1000. 4 is one bit away, as 3 is; ties by ID.
    const auto two = likes({1, 2});
    REQUIRE(two.size() == 3);
    CHECK(two[0].vector_distance == 1.0f && two[1].vector_distance == 1.0f && two[0].id + two[1].id == 7);
}
