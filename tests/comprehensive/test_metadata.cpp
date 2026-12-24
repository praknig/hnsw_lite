/**
 * @file test_metadata.cpp
 * @brief Tests of the group "metadata" (run: test_comprehensive --group metadata).
 */
#include "helpers.h"

// ===========================================================================
// Metadata (MD1-MD52)
// ===========================================================================

TEST(metadata, md01_all_types_roundtrip) {
    FlatIndex f(2, Metric::L2, Schema::strict(search_fields()));
    Metadata md = Metadata().set("category", "news").set("year", 2024).set("price", 9.5)
                      .set("in_stock", true).set_tags("tags", {"ai", "chips"});
    f.add(1, std::vector<float>{0, 0}, md);
    auto got = f.get_metadata(1);
    REQUIRE(got.has_value());
    CHECK(*got == md);
}

TEST(metadata, md02_missing_fields_have_no_value) {
    HnswIndex h(2, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    h.add(1, std::vector<float>{0, 0}, Metadata().set("year", 1999));
    auto got = h.get_metadata(1);
    REQUIRE(got.has_value());
    CHECK(got->size() == 1 && got->get("year")->i == 1999 && !got->get("category").has_value());
}

TEST(metadata, md03_strict_unknown_field_rejected) {
    FlatIndex f(2, Metric::L2, Schema::strict(search_fields()));
    HnswIndex h(2, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    CHECK_THROWS_AS(std::invalid_argument, f.add(1, std::vector<float>{0, 0}, Metadata().set("colour", "red")));
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, std::vector<float>{0, 0}, Metadata().set("colour", "red")));
    CHECK(f.size() == 0 && h.size() == 0 && h.capacity() == 0 && !f.contains(1) && !h.contains(1));
}

TEST(metadata, md04_wrong_type_rejected) {
    HnswIndex h(2, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    std::vector<float> v{0, 0};
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, v, Metadata().set("year", "2024")));
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, v, Metadata().set("tags", 5)));
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, v, Metadata().set("in_stock", 1)));
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, v, Metadata().set("category", true)));
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, v, Metadata().set("year", 1.5)));
    CHECK(h.size() == 0);
    h.add(1, v, Metadata().set("price", 10));  // an integer is accepted for a float field
    auto p = h.get_metadata(1)->get("price");
    CHECK(p->type == FieldType::Float && p->f == 10.0);
}

TEST(metadata, md05_invalid_schemas_rejected) {
    CHECK_THROWS_AS(std::invalid_argument, Schema::strict({{"a", FieldType::Int}, {"a", FieldType::Float}}));
    CHECK_THROWS_AS(std::invalid_argument, Schema::strict({{"", FieldType::Int}}));
    CHECK_THROWS_AS(std::invalid_argument, Schema::dynamic({{"x", FieldType::Bool}, {"x", FieldType::Bool}}));
}

TEST(metadata, md06_empty_strict_schema) {
    FlatIndex f(2, Metric::L2, Schema::strict({}));
    CHECK_NOTHROW(f.add(1, std::vector<float>{0, 0}));
    CHECK_THROWS_AS(std::invalid_argument, f.add(2, std::vector<float>{0, 0}, Metadata().set("a", 1)));
    CHECK(f.size() == 1 && f.get_metadata(1)->empty());
}

TEST(metadata, md10_dynamic_field_created_on_first_use) {
    FlatIndex f(2, Metric::L2);
    CHECK(f.metadata().field_count() == 0);
    f.add(1, std::vector<float>{0, 0}, Metadata().set("colour", "red"));
    auto field = f.metadata().find_field("colour");
    REQUIRE(field.has_value());
    CHECK(f.metadata().field_type(*field) == FieldType::Keyword);
}

TEST(metadata, md11_dynamic_type_is_fixed) {
    HnswIndex h(2, Metric::L2);
    h.add(1, std::vector<float>{0, 0}, Metadata().set("colour", "red"));
    CHECK_THROWS_AS(std::invalid_argument, h.add(2, std::vector<float>{1, 1}, Metadata().set("colour", 5)));
    CHECK(h.size() == 1 && !h.contains(2));
}

TEST(metadata, md12_partial_schema_plus_dynamic) {
    FlatIndex f(2, Metric::L2, Schema::dynamic({{"year", FieldType::Int}}));
    CHECK_THROWS_AS(std::invalid_argument, f.add(1, std::vector<float>{0, 0}, Metadata().set("year", "x")));
    CHECK_NOTHROW(f.add(1, std::vector<float>{0, 0}, Metadata().set("year", 2020).set("note", "hi")));
    CHECK(f.metadata().field_count() == 2);
}

TEST(metadata, md13_failed_insert_creates_no_field) {
    HnswIndex h(2, Metric::L2);
    h.add(1, std::vector<float>{0, 0});
    CHECK_THROWS_AS(std::invalid_argument, h.add(1, std::vector<float>{1, 1}, Metadata().set("zzz", 1)));
    CHECK_THROWS_AS(std::invalid_argument, h.add(2, std::vector<float>{kNaN, 1}, Metadata().set("yyy", 1)));
    CHECK(!h.metadata().find_field("zzz").has_value() && !h.metadata().find_field("yyy").has_value());
    CHECK(h.metadata().field_count() == 0);
}

TEST(metadata, md14_unused_fields_cost_nothing) {
    FlatIndex f(2, Metric::L2);
    for (std::uint64_t i = 0; i < 1000; ++i) f.add(i, std::vector<float>{float(i), 0});
    CHECK(f.metadata().field_count() == 0 && f.metadata().dictionary_size() == 0);
    f.add(5000, std::vector<float>{0, 0}, Metadata().set("late", 1));
    CHECK(f.metadata().field_count() == 1);
}

TEST(metadata, md20_integer_extremes) {
    FlatIndex f(1, Metric::L2);
    const std::int64_t lo = std::numeric_limits<std::int64_t>::min(), hi = std::numeric_limits<std::int64_t>::max();
    f.add(1, std::vector<float>{0}, Metadata().set("n", lo));
    f.add(2, std::vector<float>{1}, Metadata().set("n", hi));
    f.add(3, std::vector<float>{2}, Metadata().set("n", std::int64_t(0)));
    f.add(4, std::vector<float>{3}, Metadata().set("n", std::int64_t(-7)));
    CHECK(f.get_metadata(1)->get("n")->i == lo && f.get_metadata(2)->get("n")->i == hi);
    CHECK(f.get_metadata(3)->get("n")->i == 0 && f.get_metadata(4)->get("n")->i == -7);
}

TEST(metadata, md21_float_nan_and_infinity_rejected) {
    HnswIndex h(1, Metric::L2);
    h.add(1, std::vector<float>{0}, Metadata().set("price", 1.0));
    for (double bad : {double(kNaN), double(kInf), -double(kInf)}) {
        CHECK_THROWS_AS(std::invalid_argument, h.add(2, std::vector<float>{1}, Metadata().set("price", bad)));
        CHECK_THROWS_AS(std::invalid_argument, h.set_metadata(1, Metadata().set("price", bad)));
    }
    CHECK(h.size() == 1 && h.get_metadata(1)->get("price")->f == 1.0);
}

TEST(metadata, md22_strings) {
    FlatIndex f(1, Metric::L2);
    const std::string big(1 << 20, 'x'), utf8 = "na\xc3\xafve \xe2\x98\x95";
    f.add(1, std::vector<float>{0}, Metadata().set("s", ""));
    f.add(2, std::vector<float>{1}, Metadata().set("s", big));
    f.add(3, std::vector<float>{2}, Metadata().set("s", utf8));
    f.add(4, std::vector<float>{3}, Metadata().set("s", "News"));
    f.add(5, std::vector<float>{4}, Metadata().set("s", "news"));
    CHECK(f.get_metadata(1)->get("s")->s.empty() && f.get_metadata(2)->get("s")->s == big);
    CHECK(f.get_metadata(3)->get("s")->s == utf8);
    auto r = f.search(std::vector<float>{3}, 5, with_filter(Filter::eq("s", "news")));
    CHECK(r.size() == 1 && r[0].id == 5);  // case-sensitive
}

TEST(metadata, md23_tag_sets) {
    FlatIndex f(1, Metric::L2);
    std::vector<std::string> many;
    for (int i = 0; i < 1000; ++i) many.push_back("t" + std::to_string(i));
    f.add(1, std::vector<float>{0}, Metadata().set_tags("tags", {}));
    f.add(2, std::vector<float>{1}, Metadata().set_tags("tags", {"x", "y", "x", "x"}));
    f.add(3, std::vector<float>{2}, Metadata().set_tags("tags", many));
    CHECK(f.get_metadata(1)->get("tags")->tags.empty());
    CHECK(f.get_metadata(2)->get("tags")->tags.size() == 2);  // repeats collapse
    CHECK(f.get_metadata(3)->get("tags")->tags.size() == 1000);
    CHECK(f.search(std::vector<float>{0}, 5, with_filter(Filter::exists("tags"))).size() == 3);
    CHECK(f.search(std::vector<float>{0}, 5, with_filter(Filter::has_any_tag("tags", {"x", "t999"}))).size() == 2);
}

TEST(metadata, md24_booleans) {
    FlatIndex f(1, Metric::L2);
    f.add(1, std::vector<float>{0}, Metadata().set("b", true));
    f.add(2, std::vector<float>{1}, Metadata().set("b", false));
    CHECK(f.get_metadata(1)->get("b")->b && !f.get_metadata(2)->get("b")->b);
    auto r = f.search(std::vector<float>{0}, 5, with_filter(Filter::eq("b", false)));
    CHECK(r.size() == 1 && r[0].id == 2);
}

TEST(metadata, md25_strings_stored_once) {
    FlatIndex f(1, Metric::L2);
    for (std::uint64_t i = 0; i < 1000; ++i) f.add(i, std::vector<float>{float(i)}, Metadata().set("category", kCategories[i % 5]));
    CHECK(f.metadata().dictionary_size() == 5);
}

TEST(metadata, md30_set_metadata_changes_only_given_fields) {
    auto data = clustered(300, 8, 4, 303);
    HnswIndex h(8, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i], meta_for(i));
    const Results before = h.search(data[3], 10);
    CHECK(h.set_metadata(1, Metadata().set("category", "food").set("year", 1990)));
    auto md = *h.get_metadata(1);
    CHECK(md.get("category")->s == "food" && md.get("year")->i == 1990);
    CHECK(md.get("tags") == meta_for(1).get("tags"));  // untouched
    CHECK(same_results(h.search(data[3], 10), before));  // vector and graph untouched
}

TEST(metadata, md31_unset_clears_a_field) {
    FlatIndex f(1, Metric::L2);
    f.add(1, std::vector<float>{0}, Metadata().set("a", 1).set("b", 2));
    CHECK(f.set_metadata(1, Metadata().unset("a")));
    auto md = *f.get_metadata(1);
    CHECK(!md.get("a").has_value() && md.get("b")->i == 2);
}

TEST(metadata, md32_set_metadata_unknown_or_removed) {
    HnswIndex h(1, Metric::L2);
    h.add(1, std::vector<float>{0});
    h.remove(1);
    CHECK(!h.set_metadata(1, Metadata().set("a", 1)));
    CHECK(!h.set_metadata(99, Metadata().set("a", 1)));
}

TEST(metadata, md33_set_metadata_invalid_unchanged) {
    FlatIndex f(1, Metric::L2, Schema::strict({{"a", FieldType::Int}}));
    f.add(1, std::vector<float>{0}, Metadata().set("a", 5));
    CHECK_THROWS_AS(std::invalid_argument, f.set_metadata(1, Metadata().set("a", "x")));
    CHECK_THROWS_AS(std::invalid_argument, f.set_metadata(1, Metadata().set("zz", 1)));
    CHECK(f.get_metadata(1)->get("a")->i == 5);
}

TEST(metadata, md34_get_metadata_unknown_or_removed) {
    FlatIndex f(1, Metric::L2);
    f.add(1, std::vector<float>{0}, Metadata().set("a", 1));
    f.remove(1);
    CHECK(!f.get_metadata(1).has_value() && !f.get_metadata(42).has_value());
}

TEST(metadata, md40_flat_swap_moves_metadata) {
    FlatIndex f(1, Metric::L2);
    for (std::uint64_t i = 0; i < 5; ++i) f.add(i, std::vector<float>{float(i)}, Metadata().set("n", std::int64_t(i * 10)));
    f.remove(1);  // vector 4 moves into slot 1
    for (std::uint64_t i : std::initializer_list<std::uint64_t>{0, 2, 3, 4}) CHECK(f.get_metadata(i)->get("n")->i == std::int64_t(i * 10));
    auto r = f.search(std::vector<float>{4}, 5, with_filter(Filter::eq("n", 40)));
    CHECK(r.size() == 1 && r[0].id == 4);
}

TEST(metadata, md41_reused_slot_does_not_inherit) {
    HnswIndex h(1, Metric::L2);
    h.add(1, std::vector<float>{0}, Metadata().set("secret", "yes"));
    h.add(2, std::vector<float>{5});
    h.remove(1);
    h.add(3, std::vector<float>{1});  // reuses slot 0
    CHECK(*h.storage().ids().find(3) == 0);
    CHECK(h.get_metadata(3)->empty());
    CHECK(h.search(std::vector<float>{0}, 5, 64, with_filter(Filter::exists("secret"))).empty());
}

TEST(metadata, md42_reuse_with_partial_metadata) {
    HnswIndex h(1, Metric::L2);
    h.add(1, std::vector<float>{0}, Metadata().set("a", 1).set("b", 2));
    h.add(2, std::vector<float>{5});
    h.remove(1);
    h.add(3, std::vector<float>{1}, Metadata().set("b", 9));
    auto md = *h.get_metadata(3);
    CHECK(md.size() == 1 && md.get("b")->i == 9);
}

TEST(metadata, md43_compact_keeps_metadata) {
    auto data = clustered(200, 8, 4, 304);
    HnswIndex h(8, Metric::L2, HnswParams{}, Schema::strict(search_fields()));
    for (std::size_t i = 0; i < data.size(); ++i) h.add(i, data[i], meta_for(i));
    for (std::uint64_t i = 0; i < 200; i += 3) h.remove(i);
    h.compact();
    bool same = true;
    for (std::uint64_t i = 0; i < 200; ++i)
        same = same && (i % 3 == 0 ? !h.get_metadata(i).has_value() : *h.get_metadata(i) == meta_for(i));
    CHECK(same);
    CHECK(h.metadata().mode() == SchemaMode::Strict);
}

TEST(metadata, md44_churn_against_reference) {
    for (int which = 0; which < 2; ++which) {
        std::unique_ptr<HnswIndex> h;
        std::unique_ptr<FlatIndex> f;
        if (which == 0) h = std::make_unique<HnswIndex>(4, Metric::L2);
        else f = std::make_unique<FlatIndex>(4, Metric::L2);
        auto pool = random_vectors(1500, 4, 305);
        std::map<std::uint64_t, Metadata> ref;
        std::vector<std::uint64_t> live;
        std::mt19937 rng(306);
        std::size_t next = 0;
        bool ok = true;
        for (int step = 0; step < 3000 && next < pool.size(); ++step) {
            const unsigned op = static_cast<unsigned>(rng() % 4);
            if (op < 2 || live.empty()) {
                Metadata md = meta_for(next);
                h ? h->add(next, pool[next], md) : f->add(next, pool[next], md);
                ref[next] = md;
                live.push_back(next++);
            } else if (op == 2) {
                const std::size_t pos = rng() % live.size();
                h ? h->remove(live[pos]) : f->remove(live[pos]);
                ref.erase(live[pos]);
                live[pos] = live.back();
                live.pop_back();
            } else {
                const std::uint64_t id = live[rng() % live.size()];
                Metadata change = Metadata().set("year", std::int64_t(rng() % 3000));
                h ? h->set_metadata(id, change) : f->set_metadata(id, change);
                ref[id].set("year", *change.get("year"));
            }
            if (step % 25 == 0)
                for (const auto& [id, md] : ref) ok = ok && *(h ? h->get_metadata(id) : f->get_metadata(id)) == md;
        }
        for (const auto& [id, md] : ref) ok = ok && *(h ? h->get_metadata(id) : f->get_metadata(id)) == md;
        CHECK(ok);
    }
}

TEST(metadata, md45_removed_vector_never_matches) {
    FlatIndex f(1, Metric::L2);
    HnswIndex h(1, Metric::L2);
    for (std::uint64_t i = 0; i < 20; ++i) {
        f.add(i, std::vector<float>{float(i)}, Metadata().set("k", i == 5 ? "only" : "other"));
        h.add(i, std::vector<float>{float(i)}, Metadata().set("k", i == 5 ? "only" : "other"));
    }
    f.remove(5);
    h.remove(5);
    CHECK(f.search(std::vector<float>{5}, 10, with_filter(Filter::eq("k", "only"))).empty());
    CHECK(h.search(std::vector<float>{5}, 10, 64, with_filter(Filter::eq("k", "only"))).empty());
    CHECK(!f.get_metadata(5).has_value() && !h.get_metadata(5).has_value());
}

TEST(metadata, md50_oom_add_with_metadata) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    for (int which = 0; which < 2; ++which) {
        HnswIndex h(4, Metric::L2);
        FlatIndex f(4, Metric::L2);
        for (std::uint64_t i = 0; i < 50; ++i) {
            h.add(i, std::vector<float>(4, float(i)), Metadata().set("old", 1));
            f.add(i, std::vector<float>(4, float(i)), Metadata().set("old", 1));
        }
        const Metadata md = Metadata().set("brand_new_field", "brand_new_string").set_tags("t", {"x", "y"});
        const long points = sweep_allocation_failures(
            [&] { which == 0 ? h.add(999, std::vector<float>(4, 0.5f), md) : f.add(999, std::vector<float>(4, 0.5f), md); },
            [&] {
                const MetadataStore& m = which == 0 ? h.metadata() : f.metadata();
                CHECK(!m.find_field("brand_new_field").has_value() && !m.find_string("brand_new_string").has_value());
                CHECK((which == 0 ? h.size() : f.size()) == 50);
            });
        CHECK(points > 0);
        CHECK(*(which == 0 ? h.get_metadata(999) : f.get_metadata(999)) == md);
    }
}

TEST(metadata, md51_oom_set_metadata) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0}, Metadata().set("a", "x"));
    const long points = sweep_allocation_failures([&] { f.set_metadata(1, Metadata().set("a", "new").set("b", 2)); }, [&] {
        CHECK(*f.get_metadata(1) == Metadata().set("a", "x") && f.metadata().field_count() == 1);
    });
    CHECK(points > 0);
    CHECK(f.get_metadata(1)->get("a")->s == "new");
}

TEST(metadata, md52_oom_reused_slot_with_metadata) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    auto data = clustered(101, 8, 4, 307);
    HnswIndex h(8, Metric::L2);
    for (std::size_t i = 0; i < 100; ++i) h.add(i, data[i], meta_for(i));
    h.remove(7);
    const long points = sweep_allocation_failures([&] { h.add(5000, data[100], Metadata().set("fresh", "value")); }, [&] {
        CHECK(!h.contains(5000) && h.deleted_count() == 1 && !h.metadata().find_field("fresh").has_value());
        check_graph(h, 0.99);
    });
    CHECK(points > 0);
    CHECK(h.get_metadata(5000)->get("fresh")->s == "value" && h.deleted_count() == 0);
}

TEST(metadata, md61_many_tags_and_repeats) {
    // unique_in_order and has_repeats, short lists (compared directly) and long ones
    // (through a sorted copy): the same answers. Then a document with 40 tags, repeats
    // among them: stored once each, in the order given, through saving and loading.
    using V = std::vector<std::uint32_t>;
    for (const std::size_t n : {0, 1, 5, 16, 17, 40, 300}) {
        std::mt19937 rng(static_cast<unsigned>(n));
        V v(n);
        for (auto& x : v) x = static_cast<std::uint32_t>(rng() % (n / 2 + 1));
        V expect;
        for (const auto x : v)
            if (std::find(expect.begin(), expect.end(), x) == expect.end()) expect.push_back(x);
        CHECK(has_repeats(v) == (expect.size() != v.size()));
        V u = v;
        unique_in_order(u);
        CHECK(u == expect);
        V distinct(n);
        std::iota(distinct.begin(), distinct.end(), 7u);
        CHECK(!has_repeats(distinct));
        unique_in_order(distinct);
        CHECK(distinct.size() == n);
    }
    std::vector<std::string> tags;
    for (int i = 0; i < 40; ++i) tags.push_back("t" + std::to_string((i * 7) % 25));  // 25 distinct, 15 repeats
    std::vector<std::string> once;
    for (const auto& t : tags)
        if (std::find(once.begin(), once.end(), t) == once.end()) once.push_back(t);
    HnswIndex h(2, Metric::L2);
    h.add(1, std::vector<float>{1, 2}, Metadata().set("t", tags));
    CHECK(h.get_metadata(1)->get("t")->tags == once && once.size() == 25);
    std::stringstream s;
    h.save(s);
    const auto back = HnswIndex::load(s);  // 25 tags: the long check for repeats on loading
    CHECK(back->get_metadata(1)->get("t")->tags == once && back->count_where(Filter::has_all_tags("t", {"t0", "t7", "t14"})) == 1);
}

TEST(metadata, md60_every_type_through_every_operation) {
    MetadataStore m(Schema::dynamic());
    const Metadata full = Metadata().set("i", 7).set("f", 2.5).set("b", true).set("k", "key").set_tags("t", {"x", "y"});
    m.write(0, full);
    m.write(1, Metadata().set("i", 8).set("f", 3).set("b", false).set("k", "other").set_tags("t", {"y"}));
    for (const char* field : {"b", "k", "t"}) m.index_field(field);
    CHECK(m.read(0) == full);
    m.update(1, Metadata().unset("i").unset("never_existed").set("k", "key"));
    CHECK(!m.read(1).get("i") && m.read(1).get("k")->s == "key" && m.read(1).get("f")->f == 3.0);
    m.write(5, full);
    m.move_row(5, 2);  // every type moves
    CHECK(m.read(2) == full && m.read(5).empty());
    m.clear(0);
    m.clear(1);
    CHECK(m.unused_string_count() == 1);  // "other"
    CHECK(m.compact_dictionary() && !m.compact_dictionary());
    CHECK(m.read(2) == full && *m.value_count(*m.find_field("k"), *m.find_string("key")) == 1);
    CHECK(*m.value_count(*m.find_field("b"), 1) == 1 && *m.value_count(*m.find_field("t"), *m.find_string("y")) == 1);
    CHECK(m.current_schema().mode() == SchemaMode::Dynamic && m.current_schema().fields().size() == 5);
    MetadataStore strict(Schema::strict({{"a", FieldType::Int}}));
    CHECK(strict.current_schema().mode() == SchemaMode::Strict);
    CHECK(!(Value::of_int(1) == Value::of_float(1.0)) && Value::of_tags({"a", "b"}) == Value::of_tags({"b", "a", "a"}));
    CHECK_THROWS_AS(std::invalid_argument, m.validate(Metadata().set("", 1)));
}
