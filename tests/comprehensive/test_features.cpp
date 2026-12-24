/**
 * @file test_features.cpp
 * @brief Tests of the group "features" (run: test_comprehensive --group features).
 */
#include "helpers.h"

// ===========================================================================
// Expiry, string keys and diversity (FE1-FE3)
// ===========================================================================

TEST(features, fe01_expiry) {
    auto data = random_vectors(20, 4, 4700);
    CollectionOptions o = co_options(4, true);
    o.ttl.enabled = true;
    Collection c(o);
    const std::int64_t now = now_ms();
    auto doc = [&](std::size_t i, std::optional<std::int64_t> expires) {
        Document d = co_doc(data, i, true);
        d.metadata = Metadata().set("n", std::int64_t(i));
        d.expires_at = expires;
        return d;
    };
    c.add(1, doc(1, now - 1000));        // already expired
    c.add(2, doc(2, now + 3600000));     // in an hour
    c.add(3, doc(3, std::nullopt));      // never (no default lifetime)
    CHECK(!c.get(1) && !c.contains(1) && c.get(2) && c.get(2)->expires_at == now + 3600000 && c.get(3) && !c.get(3)->expires_at);
    CHECK(c.get(2)->metadata == Metadata().set("n", std::int64_t(2)));  // the reserved field is reported apart, not as metadata
    CHECK(c.count_where(Filter::all()) == 2 && c.size() == 3);  // hidden at once, freed later
    CollectionQuery q;
    q.vector = data[1];
    q.text = "alpha";
    bool hidden = true;
    for (const auto& h : c.search(q, 10)) hidden = hidden && h.id != 1;
    CHECK(hidden);
    CHECK(c.remove_expired() == 1 && c.size() == 2 && c.remove_expired() == 0);
    c.add(4, doc(4, now - 1));
    const MaintenanceReport r = c.maintain();
    CHECK(c.size() == 2 && std::find(r.notes.begin(), r.notes.end(), "removed 1 expired documents") != r.notes.end());
    // A default lifetime.
    CollectionOptions d = o;
    d.ttl.default_ms = 40;
    Collection short_lived(d);
    short_lived.add(1, doc(1, std::nullopt));
    CHECK(short_lived.contains(1) && *short_lived.get(1)->expires_at <= now_ms() + 40);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    CHECK(!short_lived.contains(1) && short_lived.count_where(Filter::all()) == 0);
    // Rules: expiry needs the option; the reserved names are refused; negative defaults.
    Collection plain(co_options(4, true));
    CHECK_THROWS_AS(std::invalid_argument, plain.add(9, doc(9, now)));
    Document reserved = co_doc(data, 5, true);
    reserved.metadata = Metadata().set("_expires_at", std::int64_t(0));
    CHECK_THROWS_AS(std::invalid_argument, c.add(9, reserved));
    CHECK_THROWS_AS(std::invalid_argument, c.set_metadata(2, Metadata().set("_key", "x")));
    CollectionOptions neg = o;
    neg.ttl.default_ms = -1;
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection(neg));
    // A strict schema gains the field; durable collections keep expiry times.
    CollectionOptions strict = o;
    strict.schema = Schema::strict({{"n", FieldType::Int}});
    Collection s(strict);
    s.add(1, doc(1, now + 100000));
    CHECK(s.get(1)->expires_at == now + 100000);
    const std::string dir = co_dir("fe01");
    {
        auto dc = Collection::open(dir, o);
        dc->add(1, doc(1, now - 5));
        dc->add(2, doc(2, now + 3600000));
    }
    auto again = Collection::open(dir, o);
    CHECK(!again->contains(1) && again->get(2)->expires_at == now + 3600000);
    again.reset();
    std::filesystem::remove_all(dir);
}

TEST(features, fe02_string_keys) {
    auto data = random_vectors(10, 4, 4701);
    CollectionOptions o = co_options(4, true);
    o.string_ids = true;
    Collection c(o);
    const std::string uuid = "123e4567-e89b-12d3-a456-426614174000";
    c.add("alpha", co_doc(data, 0, true));
    CHECK(c.upsert(uuid, co_doc(data, 1, true)) && !c.upsert(uuid, co_doc(data, 2, true)));
    CHECK(c.contains("alpha") && c.get(uuid)->key == uuid && c.get(uuid)->id == Collection::id_of(uuid) && !c.contains("beta"));
    CHECK_THROWS_AS(std::invalid_argument, c.add("alpha", co_doc(data, 3, true)));  // a duplicate key
    CollectionQuery q;
    q.vector = data[0];
    const auto hits = c.search(q, 2);
    CHECK(hits[0].key == std::optional<std::string>("alpha") && !hits[0].metadata);
    // A document added by number under a key's id is never mistaken for the key's.
    c.add(Collection::id_of("gamma"), co_doc(data, 4, true));
    CHECK(!c.get("gamma") && !c.remove("gamma") && c.contains(Collection::id_of("gamma")));
    CHECK(c.remove("alpha") && !c.contains("alpha") && !c.remove("alpha"));
    CHECK(Collection::id_of("a") != Collection::id_of("b") && Collection::id_of("") == Collection::id_of(""));
    Collection off(co_options(4, true));
    CHECK_THROWS_AS(std::logic_error, off.add("x", co_doc(data, 0, true)));
    CHECK_THROWS_AS(std::logic_error, (void)off.get("x"));
    const std::string dir = co_dir("fe02");
    {
        auto dc = Collection::open(dir, o);
        dc->add("kept", co_doc(data, 5, true));
    }
    CHECK(Collection::open(dir, o)->get("kept")->key == std::optional<std::string>("kept"));
    std::filesystem::remove_all(dir);
}

TEST(features, fe04_edges) {
    auto data = random_vectors(20, 4, 4703);
    // Strict schemas: the reserved fields added for both features, or kept when declared already.
    CollectionOptions s = co_options(4, true);
    s.ttl.enabled = true;
    s.string_ids = true;
    s.schema = Schema::strict({{"n", FieldType::Int}, {"_expires_at", FieldType::Int}});
    Collection strict(s);
    Document d = co_doc(data, 0, true);
    d.metadata = Metadata().set("n", std::int64_t(1));
    d.expires_at = now_ms() + 100000;
    strict.add("k1", d);
    CHECK(strict.get("k1")->key == std::optional<std::string>("k1") && strict.get("k1")->expires_at);
    // Expiry with a filter; remove_expired and maintenance with nothing to remove; without expiry.
    CollectionOptions o = co_options(4, true);
    o.ttl.enabled = true;
    Collection c(o);
    for (std::uint64_t i = 0; i < 10; ++i) {
        Document doc = co_doc(data, i, true);
        doc.metadata = Metadata().set("g", std::int64_t(i % 2));
        if (i < 3) doc.expires_at = now_ms() - 10;
        c.add(i, doc);
    }
    CollectionQuery q;
    q.vector = data[0];
    CollectionSearchOptions filtered;
    filtered.filter = Filter::eq("g", std::int64_t(0));
    bool ok = true;
    for (const auto& h : c.search(q, 10, filtered)) ok = ok && h.id % 2 == 0 && h.id >= 3;
    CHECK(ok && c.count_where(Filter::eq("g", std::int64_t(0))) == 3);
    CHECK(c.remove_expired() == 3 && c.remove_expired() == 0);
    const MaintenanceReport r = c.maintain();
    CHECK(std::none_of(r.notes.begin(), r.notes.end(), [](const std::string& n) { return n.find("expired") != std::string::npos; }));
    Collection plain(co_options(4, true));
    CHECK(plain.remove_expired() == 0);
    CHECK_THROWS_AS(std::invalid_argument, (void)plain.set_metadata_where(Filter::all(), Metadata().set("_key", "x")));
    // Empty modifiers on a collection: the plain ranking.
    CollectionSearchOptions none;
    none.modifiers = ScoreModifiers{};
    const auto a = c.search(q, 5), b = c.search(q, 5, none);
    bool same = a.size() == b.size();
    for (std::size_t i = 0; i < a.size() && same; ++i) same = a[i].id == b[i].id && !b[i].base_score;
    CHECK(same);
    // A keyed upsert in a durable collection: logged, and recovered.
    CollectionOptions k = co_options(4, true);
    k.string_ids = true;
    const std::string dir = co_dir("fe04");
    {
        auto dc = Collection::open(dir, k);
        CHECK(dc->upsert("u1", co_doc(data, 1, true)) && !dc->upsert("u1", co_doc(data, 2, true)));
    }
    CHECK(Collection::open(dir, k)->get("u1")->text == co_doc(data, 2, true).text);
    std::filesystem::remove_all(dir);
}

TEST(features, fe05_runtime_settings_keys_and_snapshots) {
    auto data = random_vectors(20, 4, 4704);
    const std::int64_t now = now_ms();
    CollectionOptions o = co_options(4, true);
    o.ttl.enabled = true;
    o.string_ids = true;
    Collection c(o);
    Document gone = co_doc(data, 0, true), kept = co_doc(data, 1, true);
    gone.expires_at = now - 1000;
    c.add("gone", gone);
    c.add("kept", kept);
    c.add(Collection::id_of("numeric"), co_doc(data, 2, true));  // stored by number under a key's id
    // Keyed metadata: only the document stored under that exact key.
    CHECK(c.set_metadata("kept", Metadata().set("tag", "x")) && c.get("kept")->metadata.get("tag")->s == "x");
    CHECK(!c.set_metadata("gone", Metadata().set("tag", "x")) && !c.set_metadata("absent", Metadata()) && !c.set_metadata("numeric", Metadata()));
    CHECK_THROWS_AS(std::invalid_argument, (void)c.set_metadata("kept", Metadata().set("_key", "y")));
    CHECK(!c.get("gone") && c.remove_expired() == 1);  // expiry and keys together
    // A loaded collection restores its settings: expired documents stay hidden, keys work.
    c.add("late", [&] { Document d = co_doc(data, 3, true); d.expires_at = now - 1; return d; }());
    std::ostringstream out;
    c.save(out);
    std::istringstream in(out.str());
    auto loaded = Collection::load(in);
    CHECK(!loaded->contains(Collection::id_of("late")) && loaded->get("kept")->key == std::optional<std::string>("kept"));
    loaded->set_ttl(TtlOptions{});  // switched off explicitly: the expired document shows
    loaded->set_string_ids(false);
    CHECK(loaded->contains(Collection::id_of("late")));
    CHECK_THROWS_AS(std::logic_error, (void)loaded->get("kept"));
    CHECK_THROWS_AS(std::invalid_argument, loaded->set_ttl(TtlOptions{true, -5}));
    // A strict schema without the reserved fields: refused clearly, not by a failing search later.
    CollectionOptions strict = co_options(4, true);
    strict.schema = Schema::strict({{"n", FieldType::Int}});
    Collection s(strict);
    CHECK_THROWS_AS(std::invalid_argument, s.set_ttl(TtlOptions{true, 0}));
    CHECK_THROWS_AS(std::invalid_argument, s.set_string_ids(true));
    s.set_ttl(TtlOptions{});  // turning it off is always fine
    const std::string sdir = co_dir("fe05s");
    { auto made = Collection::open(sdir, strict); }
    // Reopened, the stored strict schema is reported as it is (options() reported it as dynamic before).
    CHECK(Collection::open(sdir, strict)->options().schema.mode() == SchemaMode::Strict);
    CollectionOptions strict_ttl = strict;
    strict_ttl.ttl.enabled = true;
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection::open(sdir, strict_ttl));  // the stored schema lacks _expires_at
    std::filesystem::remove_all(sdir);
    // Durable: expiry times and keys survive a snapshot, then a log replayed after it.
    const std::string dir = co_dir("fe05");
    {
        auto dc = Collection::open(dir, o);
        Document a = co_doc(data, 4, true);
        a.expires_at = now + 3600000;
        dc->add("before", a);
        (void)dc->checkpoint();
        dc->add("after", co_doc(data, 5, true));
    }
    auto again = Collection::open(dir, o);
    CHECK(again->get("before")->expires_at == now + 3600000 && again->contains("after"));
    again.reset();
    std::filesystem::remove_all(dir);
}

TEST(features, fe06_combinations) {
    auto data = clustered(400, 8, 4, 4705);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 400; ++i) h.add(i, data[i], Metadata().set("g", std::int64_t(i % 4)).set("gold", i == 101));
    // Modifiers with a filter: the boost works among the filtered only.
    SearchOptions mf;
    mf.filter = Filter::eq("g", std::int64_t(1));
    mf.modifiers = ScoreModifiers{};
    mf.modifiers->boosts.push_back({Filter::eq("gold", true), 10.0});
    mf.modifiers->pool = 400;
    const auto r1 = h.search(data[0], 5, 64, mf);
    CHECK(r1[0].id == 101 && std::all_of(r1.begin(), r1.end(), [](const SearchResult& r) { return r.id % 4 == 1; }));
    // Diversity with a filter, and with modifiers: still only matching records, the boosted one first.
    SearchOptions both = mf;
    both.diversity = 0.5;
    const auto r2 = h.search(data[0], 5, 64, both);
    CHECK(r2.size() == 5 && r2[0].id == 101 && std::all_of(r2.begin(), r2.end(), [](const SearchResult& r) { return r.id % 4 == 1; }));
    // Hybrid modifiers when an id is only in the sparse index: its metadata comes from there.
    HnswIndex dense(8, Metric::L2);
    SparseIndex sparse;
    for (std::uint64_t i = 0; i < 50; ++i) {
        dense.add(i, data[i]);
        sparse.add(i, {{1}, {1.0f}});
    }
    sparse.add(999, {{1}, {1.0f}}, Metadata().set("gold", true));  // sparse only
    HybridOptions ho;
    ho.modifiers = ScoreModifiers{};
    ho.modifiers->boosts.push_back({Filter::eq("gold", true), 10.0});
    ho.modifiers->pool = 100;
    const auto hr = hybrid_search(dense, data[0], sparse, {{1}, {1.0f}}, 3, ho);
    CHECK(hr[0].id == 999 && hr[0].score > 10.0);
    // reorder() followed by a snapshot: the reordered index is what reopens.
    const std::string dir = co_dir("fe06");
    std::string expected;
    {
        auto d = HnswIndex::open_durable(dir, 8, Metric::L2);
        for (std::uint64_t i = 0; i < 400; ++i) d->add(i, data[i]);
        (void)d->reorder();
        (void)d->checkpoint();
        d->add(500, data[1]);
        std::ostringstream out;
        d->save(out);
        expected = out.str();
    }
    auto reopened = HnswIndex::open_durable(dir, 8, Metric::L2);
    std::ostringstream out;
    reopened->save(out);
    CHECK(out.str() == expected);
    reopened.reset();
    std::filesystem::remove_all(dir);
}

TEST(features, fe07_expiry_under_concurrency) {
    // Background maintenance removes expiring documents while searches and writes run:
    // no errors, no expired document ever returned, and nothing expired left at the end.
    auto data = random_vectors(600, 8, 4706);
    CollectionOptions o = co_options(8, true);
    o.ttl.enabled = true;
    o.maintenance.mode = Maintenance::Background;
    o.maintenance.interval = std::chrono::milliseconds(2);
    Collection c(o);
    std::atomic<bool> stop{false};
    std::atomic<int> errors{0}, expired_seen{0};
    std::thread searcher([&] {
        CollectionQuery q;
        q.text = "alpha";
        std::size_t i = 0;
        while (!stop) {
            q.vector = data[i++ % 600];
            try {
                CollectionSearchOptions so;
                so.with_metadata = true;
                for (const auto& h : c.search(q, 10, so)) {
                    const auto r = c.get(h.id);  // a hit may expire just after the search: get() then hides it
                    if (r && r->expires_at && *r->expires_at < now_ms() - 50) ++expired_seen;
                }
            } catch (...) {
                ++errors;
            }
        }
    });
    run_threads(2, [&](std::size_t t) {
        for (std::uint64_t i = t; i < 600; i += 2) {
            Document d = co_doc(data, i, true);
            d.expires_at = now_ms() + std::int64_t(i % 20);  // expiring within 20 ms
            try {
                (void)c.upsert(i, d);
            } catch (...) {
                ++errors;
            }
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    stop = true;
    searcher.join();
    c.set_maintenance(MaintenancePolicy{});
    (void)c.remove_expired();
    CHECK(errors == 0 && expired_seen == 0 && c.count_where(Filter::all()) == 0 && c.size() == 0);
}

TEST(features, fe08_settings_are_saved) {
    auto data = random_vectors(10, 4, 4707);
    auto doc = [&](std::size_t i) { return co_doc(data, i, true); };
    // Unused settings change nothing: such a file is written exactly as before (the
    // settings block, 11 bytes, appears only with expiry or string keys).
    CollectionOptions plain_o = co_options(4, true), bare_o = plain_o, set_o = plain_o;
    bare_o.ttl = TtlOptions{true, 0};  // no default lifetime: its documents are identical to plain's
    bare_o.string_ids = true;
    set_o.ttl = TtlOptions{true, 60000};  // a default lifetime also stores an expiry time per document
    set_o.string_ids = true;
    Collection plain(plain_o), bare(bare_o), with(set_o);
    plain.add(1, doc(1));
    bare.add(1, doc(1));
    with.add(1, doc(1));
    std::ostringstream a, ab, b;
    plain.save(a);
    bare.save(ab);
    with.save(b);
    CHECK(ab.str().size() == a.str().size() + 11);
    std::istringstream ai(a.str()), bi(b.str());
    const auto pl = Collection::load(ai), wl = Collection::load(bi);
    CHECK(!pl->options().ttl.enabled && !pl->options().string_ids);
    CHECK(wl->options().ttl.enabled && wl->options().ttl.default_ms == 60000 && wl->options().string_ids);
    // Durable: a change after the last snapshot survives through the log.
    const std::string dir = co_dir("fe08");
    {
        auto d = Collection::open(dir, set_o);
        d->add("k", doc(2));
        d->set_ttl(TtlOptions{});  // logged, no checkpoint after it
    }
    {
        auto d = Collection::open(dir, plain_o);  // nothing passed: the stored settings
        CHECK(!d->options().ttl.enabled && d->options().string_ids && d->get("k"));
        CollectionOptions on = plain_o;
        on.ttl = TtlOptions{true, 0};
        d.reset();
        d = Collection::open(dir, on);  // passed at open: switched on, and logged
        CHECK(d->options().ttl.enabled && d->options().string_ids);
    }
    auto again = Collection::open(dir, plain_o);  // left out: never switched off by omission
    CHECK(again->options().ttl.enabled && again->options().string_ids);
    again.reset();
    std::filesystem::remove_all(dir);
}

TEST(features, fe03_diversity) {
    // Ten groups of six near-duplicates around different directions: a plain search
    // returns one group; diversity spreads the results over groups. (MMR reorders
    // the candidate pool only, max(4k, 20) by default: groups must fit in it.)
    std::mt19937 rng(4702);
    std::normal_distribution<float> tiny(0, 0.005f);
    Vectors data;
    for (std::size_t g = 0; g < 10; ++g)
        for (std::size_t i = 0; i < 6; ++i) {
            std::vector<float> v(16, 0.0f);
            v[0] = 1.0f;
            v[1 + g] = 0.6f;
            for (float& x : v) x += tiny(rng);
            data.push_back(v);
        }
    const std::vector<float> query = data[0];
    auto groups = [](const auto& ids) {
        std::set<std::uint64_t> g;
        for (const auto id : ids) g.insert(id / 6);
        return g.size();
    };
    HnswIndex h(16, Metric::Cosine);
    FlatIndex f(16, Metric::Cosine);
    for (std::uint64_t i = 0; i < 60; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    for (int which = 0; which < 2; ++which) {
        auto search = [&](const SearchOptions& so) { return which == 0 ? h.search(query, 5, 64, so) : f.search(query, 5, so); };
        auto ids = [](const std::vector<SearchResult>& r) { std::vector<std::uint64_t> v; for (const auto& x : r) v.push_back(x.id); return v; };
        const auto plain = search(SearchOptions{});
        SearchOptions one;
        one.diversity = 1.0;
        SearchOptions mixed;
        mixed.diversity = 0.3;
        CHECK(groups(ids(plain)) == 1 && ids(search(one)) == ids(plain) && groups(ids(search(mixed))) >= 3 && search(mixed)[0].id == plain[0].id);
        SearchOptions bad;
        bad.diversity = 1.5;
        CHECK_THROWS_AS(std::invalid_argument, (void)search(bad));
    }
    SparseIndex sp;
    sp.add(1, {{1}, {1.0f}});
    SearchOptions sd;
    sd.diversity = 0.5;
    CHECK_THROWS_AS(std::invalid_argument, (void)sp.search({{1}, {1.0f}}, 1, sd));
    CollectionOptions co = co_options(16);
    co.text = false;
    Collection c(co);
    for (std::uint64_t i = 0; i < 60; ++i) {
        Document d;
        d.vector = data[i];
        c.add(i, d);
    }
    CollectionQuery q;
    q.vector = query;
    CollectionSearchOptions mixed;
    mixed.diversity = 0.3;
    std::vector<std::uint64_t> got;
    for (const auto& hit : c.search(q, 5, mixed)) got.push_back(hit.id);
    CHECK(got.size() == 5 && groups(got) >= 3);
    mixed.diversity = -0.1;
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search(q, 5, mixed));
    CollectionOptions text_only;
    text_only.dim = 0;
    Collection t(text_only);
    Document td;
    td.text = "word";
    t.add(1, td);
    CollectionQuery tq;
    tq.text = "word";
    CollectionSearchOptions td_opts;
    td_opts.diversity = 0.5;
    CHECK_THROWS_AS(std::invalid_argument, (void)t.search(tq, 1, td_opts));
}
