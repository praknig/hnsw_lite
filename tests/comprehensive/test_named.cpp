/**
 * @file test_named.cpp
 * @brief Tests of the group "named": collections with named vector fields, single and multi
 *        (run: test_comprehensive --group named).
 */
#include "helpers.h"

namespace {

using Rows = std::vector<float>;

CollectionOptions options() {
    CollectionOptions o;
    o.dim = 8;
    o.sparse = true;
    o.vectors = {{"title", 6, Metric::L2, false, {}}, {"tokens", 4, Metric::Cosine, true, {}}};
    return o;
}

Rows random_rows(std::mt19937& rng, std::size_t n) {
    std::normal_distribution<float> d;
    Rows out(n);
    for (float& x : out) x = d(rng);
    return out;
}

Document random_document(std::mt19937& rng) {
    Document d;
    if (rng() % 4) d.vector = random_rows(rng, 8);
    if (rng() % 4) d.vectors["title"] = random_rows(rng, 6);
    if (rng() % 4) d.vectors["tokens"] = random_rows(rng, 4 * (1 + rng() % 6));
    if (rng() % 3) d.text = std::string("word") + char('a' + rng() % 5) + " common";
    if (rng() % 3) d.sparse = SparseVector{{std::uint32_t(rng() % 9)}, {1.0f + float(rng() % 5)}};
    d.metadata.set("n", std::int64_t(rng() % 10));
    return d;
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

struct Dir {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("hnsw_named_" + std::to_string(std::random_device{}()));
    ~Dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string str() const { return path.string(); }
};

}  // namespace

TEST(named, nv01_each_field_is_an_index_of_its_own) {
    std::mt19937 rng(9901);
    Collection c(options());
    HnswIndex titles(6, Metric::L2);
    MultiVectorIndex tokens(4, Metric::Cosine);
    for (std::uint64_t i = 0; i < 500; ++i) {
        const Document d = random_document(rng);
        c.add(i, d);
        if (d.vectors.count("title")) titles.add(i, d.vectors.at("title"));
        if (d.vectors.count("tokens")) tokens.add(i, d.vectors.at("tokens"));
        const auto back = c.get(i);
        CHECK(back && back->vectors == d.vectors);
    }
    CHECK(c.vector_index("title")->size() == titles.size() && c.multivector_index("tokens")->size() == tokens.size());
    CHECK(!c.vector_index("tokens") && !c.multivector_index("title") && !c.vector_index("none") && !c.multivector_index("none"));
    for (int i = 0; i < 20; ++i) {
        CollectionQuery q;
        q.vectors["title"] = random_rows(rng, 6);
        const auto hits = c.search(q, 10);
        const Results want = titles.search(q.vectors["title"], 40, 64);
        bool same = hits.size() == 10;
        for (std::size_t j = 0; same && j < 10; ++j)
            same = hits[j].id == want[j].id && hits[j].vectors.at("title") == std::pair<std::size_t, float>(j + 1, want[j].distance) &&
                   hits[j].vectors.size() == 1 && !hits[j].vector_rank && !hits[j].text_rank;
        CHECK(same);
        CollectionQuery m;
        m.vectors["tokens"] = random_rows(rng, 12);
        const auto by_tokens = c.search(m, 10);
        const Results late = tokens.search(m.vectors["tokens"], 40);
        CHECK(by_tokens.size() == 10 && by_tokens[0].id == late[0].id && by_tokens[0].vectors.at("tokens").second == late[0].distance);
    }
}

TEST(named, nv02_fused_with_everything_else) {
    std::mt19937 rng(9902);
    Collection c(options());
    for (std::uint64_t i = 0; i < 300; ++i) c.add(i, random_document(rng));
    CollectionQuery q;
    q.vector = random_rows(rng, 8);
    q.text = "worda common";
    q.sparse = SparseVector{{1, 2}, {1.0f, 1.0f}};
    q.vectors["title"] = random_rows(rng, 6);
    q.vectors["tokens"] = random_rows(rng, 8);
    CollectionSearchOptions o;
    o.candidates = 300;
    o.ef = 300;
    o.vector_weight = 0.5;
    o.vector_weights = {{"title", 2.0}};  // tokens: 1
    const auto hits = c.search(q, 300, o);
    bool right = hits.size() > 250;
    for (const CollectionHit& h : hits) {  // the score is the ranks', as documented
        double s = 0;
        if (h.vector_rank) s += 0.5 / (60 + double(*h.vector_rank));
        if (h.text_rank) s += 1.0 / (60 + double(*h.text_rank));
        if (h.sparse_rank) s += 1.0 / (60 + double(*h.sparse_rank));
        if (h.vectors.count("title")) s += 2.0 / (60 + double(h.vectors.at("title").first));
        if (h.vectors.count("tokens")) s += 1.0 / (60 + double(h.vectors.at("tokens").first));
        right = right && std::abs(s - h.score) < 1e-12;
    }
    CHECK(right);
    o.vector_weights["title"] = 0.0;  // a weight of nothing: only the others decide
    o.fusion = Fusion::Weighted;
    CHECK(!c.search(q, 10, o).empty());
    o.filter = Filter::eq("n", std::int64_t(3));
    o.predicate = [](std::uint64_t id) { return id % 2 == 0; };
    for (const CollectionHit& h : c.search(q, 300, o)) CHECK(h.id % 2 == 0 && c.get(h.id)->metadata.get("n")->i == 3);
    bool stopped = false;
    CollectionSearchOptions late;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    late.stopped_early = &stopped;
    (void)c.search(q, 5, late);
    CHECK(stopped);
    CollectionSearchOptions recall;
    recall.target_recall = 0.95;
    CHECK(c.search(q, 5, recall).size() == 5);
    GroupBy g;
    g.field = "n";
    g.groups = 4;
    CHECK(c.search_groups(q, g).size() == 4);
}

TEST(named, nv03_refusals) {
    CollectionOptions o = options();
    o.vectors[1].name = "title";
    CHECK_THROWS_AS(std::invalid_argument, Collection{o});
    o.vectors[1].name = "";
    CHECK_THROWS_AS(std::invalid_argument, Collection{o});
    o = options();
    o.vectors[0].dim = 0;
    CHECK_THROWS_AS(std::invalid_argument, Collection{o});
    o.vectors[0].dim = 6;
    o.vectors[0].hnsw.M = 0;
    CHECK_THROWS_AS(std::invalid_argument, Collection{o});
    Collection c(options());
    const auto bad = [&](const char* name, Rows v) {
        Document d;
        d.vectors[name] = std::move(v);
        CHECK_THROWS_AS(std::invalid_argument, c.add(1, d));
        CHECK(c.size() == 0 && !c.get(1));
        CollectionQuery q;
        q.vectors = d.vectors;
        CHECK_THROWS_AS(std::invalid_argument, c.search(q, 3));
    };
    bad("body", Rows(6, 1.0f));
    bad("title", Rows(5, 1.0f));
    bad("title", Rows(12, 1.0f));
    bad("title", {});
    bad("tokens", {});
    bad("tokens", Rows(7, 1.0f));
    bad("title", {1, 2, 3, 4, 5, kNaN});
    bad("tokens", {1, 2, 3, kInf});
    Document many;
    many.vectors["tokens"] = Rows((MultiVectorIndex::kMaxVectors + 1) * 4, 1.0f);
    CHECK_THROWS_AS(std::invalid_argument, c.add(1, many));
    CollectionQuery q;
    q.vectors["title"] = Rows(6, 1.0f);
    CHECK(c.search(q, 5).empty());
    CollectionSearchOptions w;
    w.vector_weights["body"] = 1;
    CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, w));
    w.vector_weights = {{"title", -1.0}};
    CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, w));
    w.vector_weights = {{"title", double(kInf)}};
    CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, w));
    CollectionSearchOptions r;
    r.target_recall = 0.0;
    CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, r));
    r.target_recall = 1.1;
    CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, r));
    CollectionSearchOptions t;
    t.tenant = "a";
    CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, t));
    CHECK_THROWS_AS(std::logic_error, c.tenant("a"));
    // Bits, checked value by value.
    CollectionOptions h;
    h.text = false;
    h.vectors = {{"bits", 9, Metric::Hamming, false, {}}};
    Collection bits(h);  // named vectors alone are a side
    Document d;
    d.vectors["bits"] = {1, 0, 1, 0, 1, 0, 1, 0, 1};
    bits.add(1, d);
    d.vectors["bits"][3] = 0.5f;
    CHECK_THROWS_AS(std::invalid_argument, bits.add(2, d));
    CHECK(bits.get(1)->vectors.at("bits") == Rows({1, 0, 1, 0, 1, 0, 1, 0, 1}));
}

TEST(named, nv04_changes_reloads_and_recovery) {
    // A durable collection, one in memory and a plain map, changed alike.
    std::mt19937 rng(9904);
    const Dir dir;
    auto stored = Collection::open(dir.str(), options());
    Collection memory(options());
    std::map<std::uint64_t, Document> kept;
    for (int step = 0; step < 400; ++step) {
        const std::uint64_t id = rng() % 80;
        if (rng() % 4 == 0) {
            CHECK(stored->remove(id) == (kept.erase(id) == 1));
            (void)memory.remove(id);
        } else {
            const Document d = random_document(rng);
            CHECK(stored->upsert(id, d) == !kept.count(id));
            (void)memory.upsert(id, d);
            kept[id] = d;
        }
        if (step == 150) (void)stored->checkpoint();
        if (step % 100 != 99) continue;
        CHECK(bytes_of(*stored) == bytes_of(memory));
        stored.reset();
        RecoveryStats st;
        stored = Collection::open(dir.str(), options(), &st);
        CHECK(bytes_of(*stored) == bytes_of(memory));  // the log says everything
        CHECK(bytes_of(*copy_of(memory)) == bytes_of(memory));
        for (const auto& [i, d] : kept) CHECK(stored->get(i) && stored->get(i)->vectors == d.vectors);
        const CollectionPage page = stored->scan({});
        CHECK(page.documents.size() == kept.size() && page.documents[0].vectors == kept.begin()->second.vectors);
        CollectionScanOptions bare;
        bare.with_vectors = false;
        CHECK(stored->scan(bare).documents[0].vectors.empty());
    }
    stored.reset();
    CollectionOptions other = options();
    other.vectors.pop_back();
    CHECK_THROWS_AS(std::invalid_argument, Collection::open(dir.str(), other));
    other = options();
    other.vectors[0].metric = Metric::Cosine;
    CHECK_THROWS_AS(std::invalid_argument, Collection::open(dir.str(), other));
    other = options();
    std::swap(other.vectors[0], other.vectors[1]);
    CHECK_THROWS_AS(std::invalid_argument, Collection::open(dir.str(), other));
    CHECK(Collection::open(dir.str(), options())->size() == kept.size());
}

TEST(named, nv05_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    std::mt19937 rng(9905);
    Collection c(options());
    for (std::uint64_t i = 0; i < 30; ++i) c.add(i, random_document(rng));
    Document full;
    full.vector = random_rows(rng, 8);
    full.text = "worda wordb";
    full.sparse = SparseVector{{1}, {2.0f}};
    full.vectors = {{"title", random_rows(rng, 6)}, {"tokens", random_rows(rng, 12)}};
    // Undone, whichever allocation fails (repairs of graphs are best effort: not swept to the end).
    const auto undone = [&](auto&& change, auto&& unchanged) {
        for (long n = 0; n < 5000; ++n) {
            alloc_hook::fail_after(n);
            bool threw = false;
            try {
                change();
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            alloc_hook::disarm();
            if (!threw) return n;
            CHECK(unchanged());
        }
        return 0L;
    };
    const auto sizes = [&] {
        return std::vector<std::size_t>{c.size(), c.dense_index()->size(), c.text_index()->size(), c.sparse_index()->size(), c.vector_index("title")->size(), c.multivector_index("tokens")->size(), c.multivector_index("tokens")->vectors()};
    };
    auto before = sizes();
    CHECK(undone([&] { c.add(100, full); }, [&] { return sizes() == before && !c.contains(100); }) > 10);
    CHECK(c.get(100)->vectors == full.vectors);
    before = sizes();
    Document less;
    less.text = "wordc";
    less.vectors["tokens"] = random_rows(rng, 20);
    CHECK(undone([&] { (void)c.upsert(100, less); }, [&] { return sizes() == before && c.get(100)->vectors == full.vectors && c.get(100)->vector == full.vector && c.get(100)->text == full.text; }) > 10);
    CHECK(c.get(100)->vectors == less.vectors && !c.get(100)->vector);
    (void)c.upsert(100, full);
    before = sizes();
    CHECK(undone([&] { (void)c.remove(100); }, [&] { return sizes() == before && c.get(100)->vectors == full.vectors && c.get(100)->sparse == full.sparse; }) > 5);
    CHECK(!c.contains(100) && c.size() == 30);
}

TEST(named, nv06_maintenance_looks_after_every_graph) {
    std::mt19937 rng(9906);
    CollectionOptions o = options();
    for (VectorField& f : o.vectors) {
        f.hnsw.quantization.codec = CodecKind::SQ8;
        f.hnsw.quantization.train_after = 200;
        f.hnsw.repair_on_remove = false;
    }
    o.hnsw.quantization = o.vectors[0].hnsw.quantization;
    Collection c(o);
    for (std::uint64_t i = 0; i < 400; ++i) c.add(i, random_document(rng));
    CHECK(c.maintenance_status().churn_since_upkeep == 0);
    // Vectors 1000 times larger than the codes were trained for, in one field only.
    for (std::uint64_t i = 0; i < 400; ++i) {
        Document d;
        d.vectors["title"] = random_rows(rng, 6);
        for (float& x : d.vectors["title"]) x *= 1000;
        d.vectors["tokens"] = random_rows(rng, 8);
        (void)c.upsert(i, d);
    }
    CHECK(c.maintenance_status().churn_since_upkeep > 0.5);
    const MaintenanceReport r = c.maintain();
    const std::string all = [&] {
        std::string s;
        for (const auto& n : r.notes) s += n + "\n";
        return s;
    }();
    CHECK(r.upkept && r.upkeep.complete && r.rebuilt && all.find("title: upkeep") != std::string::npos && all.find("title: rebuild due") != std::string::npos && all.find("tokens: upkeep") != std::string::npos);
    CHECK(c.maintenance_status().churn_since_upkeep == 0 && c.maintenance_status().churn_since_rebuild == 0);
    // The settings of the graphs come back with a saved collection, and maintenance with them
    // (it used to forget the codec, and never check it for drift, once a collection was reloaded).
    const auto copy = copy_of(c);
    CHECK(copy->options().vectors[0].hnsw.quantization.codec == CodecKind::SQ8 && !copy->options().vectors[1].hnsw.repair_on_remove);
    CollectionOptions plain;
    plain.dim = 8;
    plain.hnsw.M = 9;
    plain.hnsw.quantization.codec = CodecKind::SQ8;
    CHECK(copy_of(Collection(plain))->options().hnsw.M == 9 && copy_of(Collection(plain))->options().hnsw.quantization.codec == CodecKind::SQ8);
}

TEST(named, nv07_files_without_named_vectors_are_as_before) {
    // Nothing new is written for a collection that uses nothing new.
    CollectionOptions o;
    o.dim = 3;
    Collection c(o);
    Document d;
    d.vector = {1, 2, 3};
    d.text = "hello";
    c.add(1, d);
    CHECK(bytes_of(c).find("title") == std::string::npos);
    const std::vector<unsigned char> old = walop::encode_document(1, 3, d.vector, d.text, {}, {});
    const walop::Op op = walop::decode(walop::kDocument, old);
    CHECK(op.named.empty() && op.parts == 3);
    const std::vector<walop::NamedVector> named = {{"a", {1, 2}}, {"b", {3}}};
    const auto bytes = walop::encode_document(7, 8, {}, "", {}, {}, named);
    const walop::Op back = walop::decode(walop::kDocument, bytes);
    CHECK(back.named.size() == 2 && back.named[1].name == "b" && back.named[1].values == Rows{3});
    for (std::size_t n = 0; n < bytes.size(); ++n) CHECK_THROWS_AS(FormatError, walop::decode(walop::kDocument, std::span(bytes).first(n)));
    CHECK_THROWS_AS(FormatError, walop::decode(walop::kDocument, walop::encode_document(7, 8, {}, "", {}, {})));   // says so, but has none
    CHECK_THROWS_AS(FormatError, walop::decode(walop::kDocument, walop::encode_document(7, 16, {}, "", {}, {})));  // an unknown part
}

TEST(named, nv08_damaged_files) {
    std::mt19937 rng(9908);
    Collection c(options());
    for (std::uint64_t i = 0; i < 6; ++i) c.add(i, random_document(rng));
    const std::string good = bytes_of(c);
    const auto load = [](const std::string& s) {
        std::istringstream in(s);
        return Collection::load(in);
    };
    CHECK(load(good)->size() == 6);
    for (std::size_t n = 0; n < good.size(); n += 37) CHECK_THROWS_AS(FormatError, load(good.substr(0, n)));
    for (std::size_t i = 0; i < good.size(); i += 11) {
        std::string bad = good;
        bad[i] = char(bad[i] ^ 0x15);
        CHECK_THROWS_AS(FormatError, load(bad));
    }
}

TEST(named, nv07_rebuild_every_graph) {
    CollectionOptions o;
    o.dim = 4;
    o.sparse = true;
    o.tenant_field = "org";
    o.maintenance.mode = Maintenance::Manual;
    o.vectors = {{"one", 4, Metric::L2, false, {}}, {"many", 4, Metric::Cosine, true, {}}};
    Collection c(o);
    std::mt19937 rng(8402);
    std::normal_distribution<float> g;
    const auto some = [&](std::size_t n) { std::vector<float> v(n); for (float& x : v) x = g(rng); return v; };
    for (std::uint64_t i = 0; i < 300; ++i) {
        Document d;
        d.vector = some(4);
        d.vectors["one"] = some(4);
        d.vectors["many"] = some(8);
        d.text = "word" + std::to_string(i % 7);
        d.sparse = SparseVector{{std::uint32_t(i % 5)}, {1.0f}};
        d.metadata.set("org", i % 2 ? "a" : "b");
        c.add(i, d);
    }
    for (std::uint64_t i = 0; i < 200; ++i) (void)c.remove(i);
    std::ostringstream before, after;
    c.save(before);
    const auto kept = c.get(std::uint64_t(250));
    CHECK(c.maintenance_status().churn_since_upkeep > 0);
    CollectionQuery q;
    q.vector = some(4);
    q.vectors["many"] = some(8);
    q.text = "word3";
    CollectionSearchOptions so;
    so.tenant = "a";
    so.ef = 400;
    const auto want = c.search(q, 5, so);
    // While others search and change it.
    std::atomic<bool> stop{false};
    std::thread busy([&] {
        while (!stop) (void)c.search(q, 5, so);
    });
    const RebuildStats r = c.rebuild();
    stop = true;
    busy.join();
    CHECK(r.kept == 100 * 4 && r.reclaimed >= 200 * 4);  // (one graph of two vectors a document)
    CHECK(c.maintenance_status().churn_since_upkeep == 0 && c.maintenance_status().churn_since_rebuild == 0);
    c.save(after);
    CHECK(after.str().size() < before.str().size() / 2 && c.size() == 100 && c.get(std::uint64_t(250))->vectors == kept->vectors);
    const auto got = c.search(q, 5, so);
    CHECK(got.size() == want.size());
    for (std::size_t i = 0; i < got.size(); ++i) CHECK(got[i].id == want[i].id);
    CollectionSearchOptions inside;
    inside.tenant = "a";
    CHECK(Collection(CollectionOptions{}).rebuild().kept == 0);
}
