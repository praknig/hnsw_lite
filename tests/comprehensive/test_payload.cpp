/**
 * @file test_payload.cpp
 * @brief Tests of the group "payload" (run: test_comprehensive --group payload).
 */
#include "helpers.h"

// ===========================================================================
// Payload index (PI1-PI6)
// ===========================================================================

TEST(payload, pi01_counts_match_data_after_churn) {
    HnswIndex h(2, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    h.create_payload_index("category");
    h.create_payload_index("tags");
    h.create_payload_index("in_stock");
    std::mt19937 rng(324);
    std::vector<std::uint64_t> live;
    std::uint64_t next = 0;
    for (int step = 0; step < 2000; ++step) {
        const unsigned op = static_cast<unsigned>(rng() % 4);
        if (op < 2 || live.empty()) {
            h.add(next, std::vector<float>{float(next), 0}, meta_for(next));
            live.push_back(next++);
        } else if (op == 2) {
            const std::size_t pos = rng() % live.size();
            h.remove(live[pos]);
            live[pos] = live.back();
            live.pop_back();
        } else {
            {
                const std::uint64_t who = live[rng() % live.size()];  // drawn in order: argument evaluation order is unspecified (GCC and Clang differ)
                h.set_metadata(who, meta_for(rng() % 1000));
            }
        }
    }
    const MetadataStore& m = h.metadata();
    bool ok = true;
    for (const char* cat : kCategories) {
        std::size_t expected = 0;
        for (auto id : live) expected += h.get_metadata(id)->get("category")->s == cat;
        ok = ok && m.value_count(*m.find_field("category"), *m.find_string(cat)) == expected;
    }
    for (const char* tag : {"a", "b", "c"}) {
        std::size_t expected = 0;
        for (auto id : live) {
            auto t = h.get_metadata(id)->get("tags");
            expected += t && std::find(t->tags.begin(), t->tags.end(), tag) != t->tags.end();
        }
        ok = ok && m.value_count(*m.find_field("tags"), *m.find_string(tag)) == expected;
    }
    std::size_t in_stock = 0;
    for (auto id : live) {
        auto v = h.get_metadata(id)->get("in_stock");
        in_stock += v && v->b;
    }
    ok = ok && m.value_count(*m.find_field("in_stock"), 1) == in_stock;
    CHECK(ok);
}

TEST(payload, pi02_identical_results_with_and_without_index) {
    auto data = clustered(1500, 8, 6, 325);
    HnswIndex a(8, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    HnswIndex b(8, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    b.create_payload_index("category");
    for (std::size_t i = 0; i < data.size(); ++i) {
        a.add(i, data[i], meta_for(i));
        b.add(i, data[i], meta_for(i));
    }
    const SearchOptions o = with_filter(Filter::eq("category", "food"), Strategy::ForceExact);
    bool same = true;
    for (std::size_t i = 0; i < 20; ++i) same = same && same_results(a.search(data[i], 10, 64, o), b.search(data[i], 10, 64, o));
    CHECK(same);
}

TEST(payload, pi03_backfill_equals_incremental) {
    HnswIndex a(2, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    HnswIndex b(2, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    a.create_payload_index("category");
    for (std::uint64_t i = 0; i < 300; ++i) {
        a.add(i, std::vector<float>{float(i), 0}, meta_for(i));
        b.add(i, std::vector<float>{float(i), 0}, meta_for(i));
    }
    b.create_payload_index("category");  // built over existing data
    bool same = true;
    for (const char* cat : kCategories)
        same = same && a.metadata().value_count(0, *a.metadata().find_string(cat)) ==
                           b.metadata().value_count(0, *b.metadata().find_string(cat));
    CHECK(same);
}

TEST(payload, pi04_unsupported_fields_rejected) {
    FlatIndex f(2, Metric::L2, Schema::strict(search_fields()));
    CHECK_THROWS_AS(std::invalid_argument, f.create_payload_index("year"));
    CHECK_THROWS_AS(std::invalid_argument, f.create_payload_index("price"));
    CHECK_THROWS_AS(std::invalid_argument, f.create_payload_index("nope"));
    CHECK_NOTHROW(f.create_payload_index("category"));
    CHECK_NOTHROW(f.create_payload_index("category"));  // twice is harmless
}

TEST(payload, pi05_oom_index_updates) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    FlatIndex f(2, Metric::L2, Schema::strict(search_fields()));
    for (std::uint64_t i = 0; i < 50; ++i) f.add(i, std::vector<float>{float(i), 0}, meta_for(i));
    CHECK(sweep_allocation_failures([&] { f.create_payload_index("category"); },
                                    [&] { CHECK(!f.metadata().is_indexed(0)); }) > 0);
    const std::size_t field = *f.metadata().find_field("tags");
    f.create_payload_index("tags");
    CHECK(sweep_allocation_failures([&] { f.add(999, std::vector<float>{0, 0}, Metadata().set_tags("tags", {"zz_new"})); },
                                    [&] { CHECK(!f.metadata().find_string("zz_new").has_value()); }) > 0);
    CHECK(f.metadata().value_count(field, *f.metadata().find_string("zz_new")) == 1);
}

TEST(payload, pi07_bulk_removal_rebuilds_posting_lists) {
    // Bulk removals defer posting-list updates and rebuild the lists in one pass. After
    // every step (batches of 31, 32 and 33 rows around the threshold, remove_where, a
    // large batch, then additions that reuse freed rows and more bulk removals), filtered
    // scans through the posting lists must equal brute force over what remains, for
    // keyword, boolean and tag indexes, in flat and HNSW indexes and collections.
    struct Row { std::string k; bool b; std::vector<std::string> t; std::int64_t n; };
    auto row_of = [](std::uint64_t i) {
        Row r{"k" + std::to_string(i % 5), i % 3 == 0, {}, std::int64_t(i % 211)};
        for (int t = 0; t < 6; ++t)
            if ((i >> t) & 1) r.t.push_back("t" + std::to_string(t));
        return r;
    };
    auto md_of = [](const Row& r) { return Metadata().set("k", r.k).set("b", r.b).set("t", r.t).set("n", r.n); };
    const std::vector<std::pair<Filter, std::function<bool(const Row&)>>> filters{
        {Filter::eq("k", "k2"), [](const Row& r) { return r.k == "k2"; }},
        {Filter::in("k", {"k1", "k3"}), [](const Row& r) { return r.k == "k1" || r.k == "k3"; }},
        {Filter::eq("b", true), [](const Row& r) { return r.b; }},
        {Filter::has_tag("t", "t1"), [](const Row& r) { return std::count(r.t.begin(), r.t.end(), "t1") > 0; }},
        {Filter::has_any_tag("t", {"t2", "t5"}), [](const Row& r) { return std::count(r.t.begin(), r.t.end(), "t2") + std::count(r.t.begin(), r.t.end(), "t5") > 0; }},
        {Filter::has_all_tags("t", {"t1", "t3"}), [](const Row& r) { return std::count(r.t.begin(), r.t.end(), "t1") && std::count(r.t.begin(), r.t.end(), "t3"); }},
        {Filter::eq("k", "k0") && Filter::has_tag("t", "t4"), [](const Row& r) { return r.k == "k0" && std::count(r.t.begin(), r.t.end(), "t4"); }},
        {Filter::lt("n", std::int64_t(50)), [](const Row& r) { return r.n < 50; }}};
    std::size_t compared = 0, kinds = 0;
    auto run = [&](auto& index, auto add, auto scan_ids) {
        std::map<std::uint64_t, Row> live;
        for (std::uint64_t i = 0; i < 600; ++i) {
            live[i] = row_of(i);
            add(i, live[i]);
        }
        for (const char* f : {"k", "b", "t"}) index.create_payload_index(f);
        auto check = [&] {
            for (const auto& [filter, keep] : filters) {
                std::set<std::uint64_t> expect;
                for (const auto& [id, r] : live)
                    if (keep(r)) expect.insert(id);
                CHECK(scan_ids(filter) == expect);
                ++compared;
            }
        };
        std::mt19937 rng(7);
        auto remove_some = [&](std::size_t count) {
            std::vector<std::uint64_t> ids;
            for (std::size_t i = 0; i < count; ++i) ids.push_back(rng() % 900);  // some unknown, some repeated
            index.remove_batch(ids);
            for (const auto id : ids) live.erase(id);
            check();
        };
        check();
        for (const std::size_t count : {31, 32, 33}) remove_some(count);
        index.remove_where(Filter::eq("k", "k4"));
        std::erase_if(live, [](const auto& e) { return e.second.k == "k4"; });
        check();
        remove_some(200);
        for (std::uint64_t i = 1000; i < 1100; ++i) {  // reuses freed rows
            live[i] = row_of(i);
            add(i, live[i]);
        }
        check();
        remove_some(120);
        ++kinds;
    };
    auto ids_of = [](const auto& page_records) {
        std::set<std::uint64_t> out;
        for (const auto& r : page_records) out.insert(r.id);
        return out;
    };
    {
        FlatIndex f(2, Metric::L2);
        run(f, [&](std::uint64_t i, const Row& r) { f.add(i, std::vector<float>{float(i), 1}, md_of(r)); },
            [&](const Filter& flt) { ScanOptions o; o.filter = flt; o.limit = 100000; return ids_of(f.scan(o).records); });
    }
    {
        HnswIndex h(2, Metric::L2);
        run(h, [&](std::uint64_t i, const Row& r) { h.add(i, std::vector<float>{float(i), 1}, md_of(r)); },
            [&](const Filter& flt) { ScanOptions o; o.filter = flt; o.limit = 100000; return ids_of(h.scan(o).records); });
    }
    {
        CollectionOptions o;
        o.dim = 2;
        o.maintenance.mode = Maintenance::Manual;
        Collection c(o);
        run(c, [&](std::uint64_t i, const Row& r) { Document d; d.vector = std::vector<float>{float(i), 1}; d.metadata = md_of(r); c.upsert(i, d); },
            [&](const Filter& flt) { CollectionScanOptions so; so.filter = flt; so.limit = 100000; return ids_of(c.scan(so).documents); });
    }
    CHECK(kinds == 3 && compared == 3 * 8 * 8);
}

TEST(payload, pi06_compact_keeps_index) {
    HnswIndex h(2, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    h.create_payload_index("category");
    for (std::uint64_t i = 0; i < 200; ++i) h.add(i, std::vector<float>{float(i), 0}, meta_for(i));
    for (std::uint64_t i = 0; i < 200; i += 2) h.remove(i);
    h.compact();
    const MetadataStore& m = h.metadata();
    REQUIRE(m.is_indexed(*m.find_field("category")));
    std::size_t news = 0;
    for (std::uint64_t i = 1; i < 200; i += 2) news += i % 5 == 0;
    CHECK(m.value_count(*m.find_field("category"), *m.find_string("news")) == news);
}
