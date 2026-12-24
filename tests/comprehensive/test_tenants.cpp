/**
 * @file test_tenants.cpp
 * @brief Tests of the group "tenants": collections whose documents belong to tenants
 *        (run: test_comprehensive --group tenants).
 */
#include "helpers.h"

namespace {

using Rows = std::vector<float>;

CollectionOptions options(bool tenants = true) {
    CollectionOptions o;
    o.dim = 8;
    o.sparse = true;
    o.vectors = {{"tokens", 4, Metric::Cosine, true, {}}};
    if (tenants) o.tenant_field = "org";
    return o;
}

Rows random_rows(std::mt19937& rng, std::size_t n) {
    std::normal_distribution<float> d;
    Rows out(n);
    for (float& x : out) x = d(rng);
    return out;
}

Document random_document(std::mt19937& rng, const std::string& tenant = "") {
    Document d;
    if (rng() % 5) d.vector = random_rows(rng, 8);
    if (rng() % 3) d.text = std::string("word") + char('a' + rng() % 5) + " common";
    if (rng() % 3) d.sparse = SparseVector{{std::uint32_t(rng() % 9)}, {1.0f + float(rng() % 5)}};
    if (rng() % 3) d.vectors["tokens"] = random_rows(rng, 4 * (1 + rng() % 4));
    d.metadata.set("n", std::int64_t(rng() % 10));
    if (!tenant.empty()) d.metadata.set("org", tenant);
    return d;
}

CollectionQuery random_query(std::mt19937& rng) {
    CollectionQuery q;
    q.vector = random_rows(rng, 8);
    q.text = "worda wordb common";
    q.sparse = SparseVector{{1, 2, 3}, {1.0f, 2.0f, 1.0f}};
    q.vectors["tokens"] = random_rows(rng, 8);
    return q;
}

std::string bytes_of(const Collection& c) {
    std::ostringstream out;
    c.save(out);
    return out.str();
}

std::unique_ptr<Collection> copy_of(const Collection& c) {
    std::istringstream in(bytes_of(c));
    return Collection::load(in);
}

bool same_hits(const std::vector<CollectionHit>& a, const std::vector<CollectionHit>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || a[i].score != b[i].score || a[i].vector_distance != b[i].vector_distance || a[i].text_score != b[i].text_score || a[i].vectors != b[i].vectors) return false;
    return true;
}

struct Dir {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("hnsw_tenants_" + std::to_string(std::random_device{}()));
    ~Dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string str() const { return path.string(); }
};

}  // namespace

TEST(tenants, tn01_a_tenant_is_a_collection_of_its_own) {
    // One collection of three tenants, against three collections: the same results, scores
    // and all, through changes, moves from tenant to tenant, and reloads.
    std::mt19937 rng(9921);
    auto c = std::make_unique<Collection>(options());
    const std::vector<std::string> names = {"acme", "initech", "umbrella \xE2\x98\x82"};
    std::map<std::string, std::unique_ptr<Collection>> own;
    for (const auto& n : names) own[n] = std::make_unique<Collection>(options(false));
    std::map<std::uint64_t, std::string> whose;
    for (int step = 0; step < 900; ++step) {
        const std::uint64_t id = rng() % 200;
        const std::string& name = names[rng() % 10 < 6 ? 0 : rng() % 10 < 8 ? 1 : 2];
        if (rng() % 5 == 0) {
            CHECK(c->remove(id) == (whose.count(id) == 1));
            if (whose.count(id)) CHECK(own[whose[id]]->remove(id));
            whose.erase(id);
        } else {
            const Document d = random_document(rng, name);
            CHECK(c->upsert(id, d) == !whose.count(id));
            if (whose.count(id) && whose[id] != name) CHECK(own[whose[id]]->remove(id));  // moved
            (void)own[name]->upsert(id, d);
            whose[id] = name;
        }
        if (step % 150 != 149) continue;
        if (step % 300 == 299) c = copy_of(*c);
        std::size_t total = 0;
        for (const TenantInfo& t : c->tenants()) {
            CHECK(t.documents == own[t.name]->size() && c->tenant(t.name).size() == t.documents);
            total += t.documents;
        }
        CHECK(total == c->size() && c->size() == whose.size());
        for (const auto& n : names)
            for (int i = 0; i < 5; ++i) {
                const CollectionQuery q = random_query(rng);
                CollectionSearchOptions o;
                if (i == 1) o.filter = Filter::lt("n", std::int64_t(4));
                if (i == 2) o.fusion = Fusion::Weighted;
                if (i == 3) o.predicate = [](std::uint64_t id2) { return id2 % 3 != 0; };
                if (i == 4) o.diversity = 0.5;
                const auto want = own[n]->search(q, 7, o);
                CHECK(same_hits(c->tenant(n).search(q, 7, o), want));
                o.tenant = n;
                CHECK(same_hits(c->search(q, 7, o), want));
            }
    }
}

TEST(tenants, tn02_nobody_sees_anothers_documents) {
    std::mt19937 rng(9922);
    CollectionOptions o = options();
    o.string_ids = true;
    Collection c(o);
    CollectionTenant a = c.tenant("a"), b = c.tenant("b");
    for (std::uint64_t i = 0; i < 40; ++i) (i % 2 ? a : b).add(i, random_document(rng));
    CHECK(a.name() == "a" && a.size() == 20 && b.size() == 20);
    CHECK(a.contains(1) && !a.contains(2) && a.get(1) && !a.get(2) && a.get(1)->metadata.get("org")->s == "a");
    CHECK(!a.remove(2) && c.contains(2) && !a.set_metadata(2, Metadata().set("n", std::int64_t(77))) && c.get(2)->metadata.get("n")->i != 77);
    CHECK(a.set_metadata(1, Metadata().set("n", std::int64_t(77))) && a.count_where(Filter::eq("n", std::int64_t(77))) == 1 && b.count_where(Filter::eq("n", std::int64_t(77))) == 0);
    CHECK_THROWS_AS(std::invalid_argument, a.upsert(2, random_document(rng)));  // b's ID
    CHECK_THROWS_AS(std::invalid_argument, a.add(2, random_document(rng)));
    CHECK_THROWS_AS(std::invalid_argument, a.add(100, random_document(rng, "b")));  // says it is b's
    CHECK(!c.contains(100) && b.contains(2));
    a.add(100, random_document(rng, "a"));
    CHECK(a.remove(100) && !a.remove(100));
    CHECK(a.count_where(Filter::all()) == 20 && a.remove_where(Filter::ge("n", std::int64_t(0)) && Filter::eq("org", "b")) == 0);
    CollectionScanOptions so;
    so.limit = 15;
    const CollectionPage first = a.scan(so);
    so.after = first.next;
    const CollectionPage second = a.scan(so);
    CHECK(first.documents.size() == 15 && second.documents.size() == 5 && !second.next);
    for (const auto& d : first.documents) CHECK(d.id % 2 == 1);
    so.filter = Filter::eq("org", "b");
    so.after.reset();
    CHECK(a.scan(so).documents.empty());
    const auto counted = a.facets({FacetRequest{"org", 10, {}, false}});
    CHECK(counted[0].values.size() == 1 && counted[0].values[0].count == 20);
    CHECK(a.facets({FacetRequest{"org", 10, {}, false}}, Filter::eq("org", "b"))[0].total == 0);
    // Searches: of one's own only, whatever the options say.
    CollectionQuery q;
    q.text = "common";
    for (const CollectionHit& h : a.search(q, 100)) CHECK(h.id % 2 == 1);
    CollectionSearchOptions other;
    other.tenant = "b";
    CHECK_THROWS_AS(std::invalid_argument, a.search(q, 5, other));
    other.tenant.reset();
    other.all_tenants = true;
    CHECK_THROWS_AS(std::invalid_argument, a.search(q, 5, other));
    other.all_tenants = false;
    other.filter = Filter::eq("org", "b");
    CHECK(a.search(q, 5, other).empty());
    GroupBy g;
    g.field = "org";
    CHECK(a.search_groups(q, g).size() == 1);
    // Recommending from another tenant's document is refused as if it did not exist.
    Document v = random_document(rng);
    v.vector = random_rows(rng, 8);
    (void)a.upsert(1, v);
    (void)b.upsert(2, v);
    CHECK(!a.recommend({{1}, {}}, 3).empty());
    CHECK_THROWS_AS(std::invalid_argument, a.recommend({{2}, {}}, 3));
    CHECK_THROWS_AS(std::invalid_argument, a.recommend({{1}, {2}}, 3));
    CHECK_THROWS_AS(std::invalid_argument, c.recommend({{1}, {}}, 3));  // says no tenant
    CHECK_THROWS_AS(std::invalid_argument, c.tenant("nobody").recommend({{1}, {}}, 3));
    // Keys are the tenant's own.
    a.add("report", random_document(rng));
    b.add("report", random_document(rng));
    CHECK(a.get("report")->id != b.get("report")->id && a.id_of("report") == a.get("report")->id && a.get("report")->key == "report");
    CHECK_THROWS_AS(std::invalid_argument, a.add("report", random_document(rng)));
    CHECK(!a.upsert("report", random_document(rng)) && a.upsert("new", random_document(rng)));
    CHECK(a.remove("report") && !a.remove("report") && !a.contains("report") && b.contains("report"));
    CHECK(c.tenant("a").id_of("bc") != c.tenant("ab").id_of("c"));
    Collection numbers(options());
    CHECK_THROWS_AS(std::logic_error, numbers.tenant("a").add("key", random_document(rng)));
    CHECK_THROWS_AS(std::logic_error, numbers.tenant("a").remove("key"));
    CHECK_THROWS_AS(std::logic_error, numbers.tenant("a").get("key"));
    CHECK_THROWS_AS(std::logic_error, numbers.tenant("a").upsert("key", random_document(rng)));
}

TEST(tenants, tn03_every_operation_says_whose) {
    std::mt19937 rng(9923);
    Collection c(options());
    CHECK_THROWS_AS(std::invalid_argument, c.add(1, random_document(rng)));  // whose?
    CHECK_THROWS_AS(std::invalid_argument, c.add(1, [&] { Document d = random_document(rng); d.metadata.set("org", ""); return d; }()));
    CHECK_THROWS_AS(std::invalid_argument, c.add(1, [&] { Document d = random_document(rng); d.metadata.set("org", std::int64_t(3)); return d; }()));
    CHECK(c.size() == 0 && c.tenants().empty() && !c.dense_index() && !c.dense_index("a") && !c.text_index());
    CHECK_THROWS_AS(std::invalid_argument, c.tenant(""));
    for (std::uint64_t i = 0; i < 60; ++i) c.add(i, random_document(rng, i < 40 ? "a" : "b"));
    CollectionQuery q;
    q.vector = random_rows(rng, 8);
    CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5));
    CollectionSearchOptions o;
    o.tenant = "a";
    o.all_tenants = true;
    CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, o));
    o.all_tenants = false;
    o.tenant = "nobody";
    CHECK(c.search(q, 5, o).empty() && c.tenant("nobody").size() == 0 && c.tenant("nobody").clear() == 0 && !c.tenant("nobody").contains(1));
    // All of them together: the nearest of every tenant, in order.
    o.tenant.reset();
    o.all_tenants = true;
    o.candidates = 200;
    const auto all = c.search(q, 60, o);
    std::vector<float> d;
    bool a = false, b = false;
    for (const auto& h : all) d.push_back(*h.vector_distance), (h.id < 40 ? a : b) = true;
    CHECK(a && b && std::is_sorted(d.begin(), d.end()) && all.size() == c.dense_index("a")->size() + c.dense_index("b")->size());
    // A document moves by an upsert, never by a change of the field.
    CHECK_THROWS_AS(std::invalid_argument, c.set_metadata(1, Metadata().set("org", "b")));
    CHECK_THROWS_AS(std::invalid_argument, c.set_metadata(1, Metadata().unset("org")));
    CHECK_THROWS_AS(std::invalid_argument, c.set_metadata_where(Filter::lt("n", std::int64_t(100)), Metadata().set("org", "b")));
    CHECK(c.set_metadata(1, Metadata().set("org", "a").set("n", std::int64_t(5))) && c.get(1)->metadata.get("n")->i == 5);
    CHECK(!c.upsert(1, random_document(rng, "b")) && c.tenant("b").contains(1) && !c.tenant("a").contains(1) && c.tenant("a").size() == 39);
    // The last document gone, the tenant is.
    for (std::uint64_t i = 40; i < 60; ++i) CHECK(c.remove(i));
    CHECK(c.tenants().size() == 2 && c.remove(1) && c.tenants().size() == 1 && !c.dense_index("b"));
    CHECK(!c.upsert(2, random_document(rng, "z")) && c.tenants().size() == 2);
    for (std::uint64_t i = 0; i < 40; ++i) (void)c.upsert(i, random_document(rng, "z"));  // a's all move
    CHECK(c.tenants().size() == 1 && c.tenants()[0].name == "z" && c.tenants()[0].documents == 40);
    // Schemas and names.
    CollectionOptions so = options();
    so.schema = Schema::strict({{"n", FieldType::Int}});
    Collection strict(so);  // the field is added
    strict.add(1, random_document(rng, "a"));
    CHECK(strict.tenants().size() == 1);
    so.schema = Schema::strict({{"n", FieldType::Int}, {"org", FieldType::Int}});
    CHECK_THROWS_AS(std::invalid_argument, Collection{so});
    so = options();
    so.tenant_field = "_key";
    CHECK_THROWS_AS(std::invalid_argument, Collection{so});
    so = options();
    so.hnsw.M = 1;
    CHECK_THROWS_AS(std::invalid_argument, Collection{so});  // now, not with the first tenant
}

TEST(tenants, tn04_forgetting_a_tenant) {
    std::mt19937 rng(9924);
    const Dir dir;
    auto c = Collection::open(dir.str(), options());
    Collection memory(options());
    for (std::uint64_t i = 0; i < 300; ++i) {
        const Document d = random_document(rng, i % 3 ? "big" : i % 2 ? "x" : "y");
        c->add(i, d);
        memory.add(i, d);
    }
    CHECK(c->tenant("big").clear() == 200 && c->size() == 100 && c->tenants().size() == 2 && c->tenant("big").size() == 0);
    CHECK(memory.tenant("big").clear() == 200);
    // Some of one tenant, all of another, IDs repeated or unknown.
    std::vector<std::uint64_t> ids = {0, 0, 6, 9999, 1};
    for (std::uint64_t i = 3; i < 300; i += 6) ids.push_back(i), ids.push_back(i);
    CHECK(c->remove_batch(ids) == memory.remove_batch(ids) && c->tenants().size() == 1 && c->tenant("y").size() == 48);
    for (std::uint64_t i = 1000; i < 1050; ++i) {  // the slots are used again
        const Document d = random_document(rng, i % 2 ? "big" : "new");
        c->add(i, d);
        memory.add(i, d);
    }
    const std::string want = bytes_of(memory);
    CHECK(bytes_of(*c) == want);
    c.reset();
    c = Collection::open(dir.str(), options());
    CHECK(bytes_of(*c) == want);  // from the log alone
    (void)c->checkpoint();
    c.reset();
    c = Collection::open(dir.str(), options());
    CHECK(bytes_of(*c) == want && c->tenants().size() == 3);
    c.reset();
    CHECK_THROWS_AS(std::invalid_argument, Collection::open(dir.str(), options(false)));
    CollectionOptions other = options();
    other.tenant_field = "team";
    CHECK_THROWS_AS(std::invalid_argument, Collection::open(dir.str(), other));
    // How long it takes: the tenant's indexes are dropped, not emptied.
    CollectionOptions vo;
    vo.dim = 32;
    vo.text = false;
    vo.tenant_field = "org";
    Collection v(vo);
    const auto data = clustered(4000, 32, 10, 9925);
    for (std::uint64_t i = 0; i < 4000; ++i) {
        Document d;
        d.vector = data[i];
        d.metadata.set("org", i % 2 ? "gone" : "stays");
        v.add(i, d);
    }
    const auto start = std::chrono::steady_clock::now();
    CHECK(v.tenant("gone").clear() == 2000);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("    2000 of 4000 documents forgotten in %.2f ms\n", ms);
    CHECK(v.size() == 2000 && v.dense_index("stays")->size() == 2000 && !v.dense_index("gone"));
}

TEST(tenants, tn05_many_small_ones) {
    // A tenant's search costs its own documents: with 2000 tenants, a tiny part of the whole.
    CollectionOptions o;
    o.dim = 16;
    o.text = false;
    o.tenant_field = "org";
    Collection c(o);
    const auto data = clustered(20000, 16, 20, 9926);
    for (std::uint64_t i = 0; i < 20000; ++i) {
        Document d;
        d.vector = data[i];
        d.metadata.set("org", "t" + std::to_string(i % 2000));
        c.add(i, d);
    }
    CHECK(c.tenants().size() == 2000);
    CollectionQuery q;
    q.vector = data[17];
    const auto hits = c.tenant("t17").search(q, 5);
    CHECK(hits.size() == 5 && hits[0].id == 17 && std::all_of(hits.begin(), hits.end(), [](const auto& h) { return h.id % 2000 == 17; }));
    CollectionSearchOptions all;
    all.all_tenants = true;
    CHECK(c.search(q, 5, all)[0].id == 17);
    const std::string bytes = bytes_of(c);
    std::istringstream in(bytes);
    const auto copy = Collection::load(in);
    CHECK(copy->tenants().size() == 2000 && bytes_of(*copy) == bytes);
    std::printf("    2000 tenants of 10 documents: %.1f MB saved\n", double(bytes.size()) / 1e6);
}

TEST(tenants, tn06_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    std::mt19937 rng(9927);
    Collection c(options());
    Document full = random_document(rng, "a");
    full.vector = random_rows(rng, 8);
    full.text = "worda";
    full.vectors["tokens"] = random_rows(rng, 8);
    for (std::uint64_t i = 0; i < 20; ++i) c.add(i, full);
    const auto state = [&] {
        std::string s = std::to_string(c.size());
        for (const auto& t : c.tenants()) s += " " + t.name + std::to_string(t.documents) + "/" + std::to_string(c.dense_index(t.name)->size()) + "/" + std::to_string(c.multivector_index("tokens", t.name)->size());
        return s;
    };
    const auto undone = [&](auto&& change) {
        const std::string before = state();
        for (long n = 0; n < 5000; ++n) {
            alloc_hook::fail_after(n);
            bool threw = false;
            try {
                change();
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            alloc_hook::disarm();
            if (!threw) return n > 5;
            CHECK(state() == before);
        }
        return false;
    };
    Document moved = full;
    moved.metadata.set("org", "b");
    CHECK(undone([&] { c.add(100, moved); }) && c.tenant("b").contains(100));   // a new tenant
    CHECK(undone([&] { (void)c.upsert(5, moved); }) && c.tenant("b").contains(5));  // from one to another
    CHECK(undone([&] { (void)c.remove(5); }) && !c.contains(5));
    CHECK(undone([&] { (void)c.upsert(100, full); }) && c.tenants().size() == 1);  // the last of b leaves
    CHECK(undone([&] { (void)c.tenant("a").clear(); }) && c.size() == 0 && c.tenants().empty());
    c.add(1, full);
    CHECK(c.tenant("a").size() == 1);
}

TEST(tenants, tn07_expiry_maintenance_and_codecs) {
    std::mt19937 rng(9928);
    CollectionOptions o = options();
    o.ttl.enabled = true;
    o.hnsw.quantization.codec = CodecKind::SQ8;
    o.hnsw.quantization.train_after = 100;
    o.hnsw.repair_on_remove = false;
    Collection c(o);
    for (std::uint64_t i = 0; i < 600; ++i) {
        Document d = random_document(rng, i % 3 ? "a" : "b");
        d.vector = random_rows(rng, 8);
        if (i % 3 == 0) d.expires_at = 1000;  // long ago: all of b's
        c.add(i, d);
    }
    CHECK(c.tenant("b").size() == 200 && c.tenant("b").count_where(Filter::all()) == 0 && !c.tenant("b").contains(0));
    for (std::uint64_t i = 1; i < 600; i += 3) {
        Document d = random_document(rng, "a");
        d.vector = random_rows(rng, 8);
        for (float& x : d.vector) x = x * 500 + 3000;
        (void)c.upsert(i, d);
    }
    const auto copy = copy_of(c);
    for (Collection* x : {&c, copy.get()}) {
        // New tenants get the graphs' settings, after a reload too.
        Document d = random_document(rng, "new");
        d.vector = random_rows(rng, 8);
        x->add(9999, d);
        CHECK(x->dense_index("new")->params().quantization.codec == CodecKind::SQ8 && !x->dense_index("new")->params().repair_on_remove);
    }
    const MaintenanceReport r = c.maintain();
    CHECK(r.upkept && c.size() == 401 && c.tenants().size() == 2);
    CHECK(std::any_of(r.notes.begin(), r.notes.end(), [](const std::string& n) { return n.rfind("tenant a: upkeep", 0) == 0; }));
    CHECK(c.remove_expired() == 0);
}

TEST(tenants, tn08_searches_while_tenants_come_and_go) {
    CollectionOptions o;
    o.dim = 8;
    o.tenant_field = "org";
    o.maintenance.mode = Maintenance::Background;
    o.maintenance.interval = std::chrono::milliseconds(2);
    o.maintenance.upkeep_churn = 0.01;
    Collection c(o);
    const auto data = random_vectors(500, 8, 9929);
    const auto doc = [&](std::size_t i, const std::string& t) {
        Document d;
        d.vector = data[i % 500];
        d.text = "word";
        d.metadata.set("org", t);
        return d;
    };
    for (std::uint64_t i = 0; i < 100; ++i) c.add(i, doc(i, "stays"));
    std::atomic<bool> done{false}, good{true};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < 2; ++t)
        threads.emplace_back([&, t] {
            std::mt19937 rng(t);
            CollectionQuery q;
            while (!done) {
                q.vector = data[rng() % 500];
                for (const auto& h : c.tenant("stays").search(q, 5)) good = good && h.id < 100;
                for (const auto& h : c.tenant("comes").search(q, 5)) good = good && h.id >= 100;
                (void)c.tenants();
                (void)c.maintenance_status();
            }
        });
    threads.emplace_back([&] {  // replaces, from another thread
        for (std::uint64_t i = 0; !done; ++i) (void)c.tenant("stays").upsert(i % 100, doc(i, "stays"));
    });
    for (std::uint64_t round = 0; round < 60; ++round) {
        for (std::uint64_t i = 0; i < 12; ++i) c.tenant("comes").add(100 + i, doc(round + i, "comes"));
        if (round % 2) CHECK(c.tenant("comes").clear() == 12);
        else for (std::uint64_t i = 0; i < 12; ++i) CHECK(c.remove(100 + i));
    }
    done = true;
    for (auto& t : threads) t.join();
    CHECK(good && c.size() == 100 && c.tenants().size() == 1);
}

TEST(tenants, tn09_damaged_files) {
    std::mt19937 rng(9930);
    Collection c(options());
    for (std::uint64_t i = 0; i < 6; ++i) c.add(i, random_document(rng, i % 2 ? "a" : "b"));
    const std::string good = bytes_of(c);
    const auto load = [](const std::string& s) {
        std::istringstream in(s);
        return Collection::load(in);
    };
    CHECK(load(good)->tenants().size() == 2);
    for (std::size_t n = 0; n < good.size(); n += 41) CHECK_THROWS_AS(FormatError, load(good.substr(0, n)));
    for (std::size_t i = 0; i < good.size(); i += 13) {
        std::string bad = good;
        bad[i] = char(bad[i] ^ 0x15);
        CHECK_THROWS_AS(FormatError, load(bad));
    }
}
