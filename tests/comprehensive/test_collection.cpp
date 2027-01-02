/**
 * @file test_collection.cpp
 * @brief Tests of the group "collection" (run: test_comprehensive --group collection).
 */
#include "helpers.h"

// ===========================================================================
// Collections: dense, text and sparse sides under one ID space (CO1-CO12)
// ===========================================================================

namespace {

/// Every document, as get() returns it: what a rollback must restore.
std::string co_documents(const Collection& c, std::uint64_t max_id = 200) {
    std::ostringstream out;
    for (std::uint64_t id = 0; id < max_id; ++id) {
        const auto r = c.get(id);
        if (!r) continue;
        out << id << '|' << r->text << '|';
        if (r->vector) for (const float x : *r->vector) out << x << ',';
        out << '|';
        if (r->sparse) for (std::size_t i = 0; i < r->sparse->size(); ++i) out << r->sparse->indices[i] << ':' << r->sparse->values[i] << ',';
        out << '|' << (r->metadata == meta_for(id) ? "m" : "other") << '\n';
    }
    out << c.size();
    return std::move(out).str();
}

}  // namespace

TEST(collection, co01_each_side_and_hybrid_fusion) {
    auto data = clustered(600, 8, 6, 4000);
    Collection c(co_options());
    for (std::uint64_t i = 0; i < 600; ++i) c.add(i, co_doc(data, i));
    CHECK(c.size() == 600 && c.contains(5) && !c.contains(9999) && c.dense_index() && c.text_index() && !c.sparse_index());
    // One side: that side's own ranking.
    CollectionQuery v;
    v.vector = data[10];
    const auto vh = c.search(v, 10);
    const auto dense = c.dense_index()->search(data[10], 40, 64, SearchOptions{});
    bool same = vh.size() == 10;
    for (std::size_t i = 0; i < vh.size() && same; ++i) same = vh[i].id == dense[i].id && vh[i].vector_rank == i + 1 && *vh[i].vector_distance == dense[i].distance;
    CHECK(same);
    CollectionQuery t;
    t.text = "rareword gamma";
    Bm25Params bp;
    bp.avg_doc_length = 6;
    const auto th = c.search(t, 5);
    const auto text = c.text_index()->search(Bm25(bp).encode_query("rareword gamma", *c.text_index()), 20);
    CHECK(!th.empty() && th[0].id == text[0].id && th[0].id % 50 == 7 && *th[0].text_score == -text[0].distance);
    // Both: Reciprocal Rank Fusion of the two lists, exactly as fuse() computes it.
    CollectionQuery both;
    both.vector = data[10];
    both.text = "rareword gamma";
    const auto hh = c.search(both, 10);
    const auto ft = c.text_index()->search(Bm25(bp).encode_query("rareword gamma", *c.text_index()), 40);
    const auto fused = fuse(dense, ft, 10);
    bool fusion = hh.size() == fused.size();
    for (std::size_t i = 0; i < hh.size() && fusion; ++i) fusion = hh[i].id == fused[i].id && std::abs(hh[i].score - fused[i].score) < 1e-12;
    CHECK(fusion);
    CollectionSearchOptions w;
    w.fusion = Fusion::Weighted;
    w.text_weight = 0;
    const auto weighted = c.search(both, 3, w);  // text weighted 0: the dense order decides
    CHECK(weighted.size() == 3 && weighted[0].id == dense[0].id);
}

TEST(collection, co02_three_sides) {
    auto data = clustered(300, 8, 4, 4001);
    Collection c(co_options(8, true));
    for (std::uint64_t i = 0; i < 300; ++i) c.add(i, co_doc(data, i, true));
    CollectionQuery q;
    q.vector = data[3];
    q.text = "alpha";
    q.sparse = {{3, 33}, {1.0f, 1.0f}};
    const auto hits = c.search(q, 300);
    // RRF over three lists, by hand.
    const auto d = c.dense_index()->search(data[3], 1200, 1200, SearchOptions{});  // the default depth: max(4k, 20)
    Bm25Params bp;
    bp.avg_doc_length = 6;
    const auto t = c.text_index()->search(Bm25(bp).encode_query("alpha", *c.text_index()), 1200);
    const auto s = c.sparse_index()->search(q.sparse, 1200);
    std::map<std::uint64_t, double> score;
    for (const auto* l : {&d, &t, &s})
        for (std::size_t i = 0; i < l->size(); ++i) score[(*l)[i].id] += 1.0 / (60.0 + double(i + 1));
    bool ok = hits.size() == std::min<std::size_t>(300, score.size());
    for (const auto& h : hits) ok = ok && std::abs(h.score - score[h.id]) < 1e-12;
    CHECK(ok && !hits.empty());
    const auto r = c.get(3);
    CHECK(r && r->vector == data[3] && r->text == text_for(3) && r->sparse && r->metadata == meta_for(3));
}

TEST(collection, co03_documents_with_some_parts) {
    auto data = random_vectors(20, 4, 4002);
    Collection c(co_options(4, true));
    Document only_vector;
    only_vector.vector = data[0];
    Document only_text;
    only_text.text = "lonely words";
    Document nothing;
    nothing.metadata = Metadata().set("k", "v");
    c.add(1, only_vector);
    c.add(2, only_text);
    c.add(3, nothing);  // metadata only: stored, found by filters, never by search
    CHECK(c.size() == 3 && c.dense_index()->size() == 1 && c.text_index()->size() == 1 && c.sparse_index()->size() == 0);
    CHECK(c.get(3)->metadata == Metadata().set("k", "v") && !c.get(3)->vector && c.count_where(Filter::eq("k", "v")) == 1);
    // A new version without a part removes it from that side.
    Document both;
    both.vector = data[1];
    both.text = "now with words";
    CHECK(!c.upsert(2, both) && c.dense_index()->contains(2) && c.text_index()->contains(2));
    CHECK(!c.upsert(2, only_vector) && !c.text_index()->contains(2) && c.get(2)->text.empty());
    Document punctuation;
    punctuation.text = "!!! ???";  // text without tokens: kept, matches no query
    c.upsert(4, punctuation);
    CHECK(c.get(4)->text == "!!! ???" && c.text_index()->contains(4));
    CHECK(c.remove(1) && !c.remove(1) && !c.dense_index()->contains(1) && c.size() == 3);
    // Collections with one side only.
    CollectionOptions text_only;
    text_only.dim = 0;
    Collection t(text_only);
    t.add(1, only_text);
    CollectionQuery q;
    q.text = "lonely";
    CHECK(!t.dense_index() && t.search(q, 3).size() == 1);
    CollectionOptions sparse_only;
    sparse_only.dim = 0;
    sparse_only.text = false;
    sparse_only.sparse = true;
    Collection s(sparse_only);
    Document sp;
    sp.sparse = {{5}, {2.0f}};
    s.add(9, sp);
    CollectionQuery sq;
    sq.sparse = {{5}, {1.0f}};
    CHECK(s.search(sq, 3).size() == 1 && *s.search(sq, 3)[0].sparse_score == 2.0f);
    CollectionOptions dense_only = co_options(4);
    dense_only.text = false;
    Collection dn(dense_only);
    dn.add(1, only_vector);
    CHECK(!dn.text_index() && dn.size() == 1);
    CollectionOptions none;
    none.text = false;
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection(none));
}

TEST(collection, co04_invalid_input_changes_nothing) {
    auto data = random_vectors(10, 4, 4003);
    CollectionOptions o = co_options(4, true);
    o.schema = Schema::strict({{"category", FieldType::Keyword}});
    Collection c(o);
    Document good;
    good.vector = data[0];
    good.text = "words";
    good.metadata = Metadata().set("category", "a");
    c.add(1, good);
    const std::string before = co_bytes(c);
    auto bad = [&](auto change) {
        Document d = good;
        change(d);
        bool threw = false;
        try {
            (void)c.upsert(2, d);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        return threw && co_bytes(c) == before;
    };
    CHECK(bad([](Document& d) { d.vector = {1, 2}; }));
    CHECK(bad([](Document& d) { d.vector[1] = kNaN; }));
    CHECK(bad([](Document& d) { d.sparse = {{1, 1}, {1.0f, 2.0f}}; }));
    CHECK(bad([](Document& d) { d.sparse = {{1}, {1.0f, 2.0f}}; }));
    CHECK(bad([](Document& d) { d.sparse = {{1}, {kInf}}; }));
    CHECK(bad([](Document& d) { d.metadata = Metadata().set("other", 1); }));
    CHECK_THROWS_AS(std::invalid_argument, c.add(1, good));  // duplicate
    CHECK(co_bytes(c) == before);
    Collection no_sparse(co_options(4));
    Document with_sparse = good;
    with_sparse.sparse = {{1}, {1.0f}};
    CHECK_THROWS_AS(std::invalid_argument, no_sparse.add(1, with_sparse));
    CollectionOptions text_only;
    text_only.dim = 0;
    CHECK_THROWS_AS(std::invalid_argument, Collection(text_only).add(1, good));  // a vector, but no dense side
    CollectionOptions no_text = co_options(4);
    no_text.text = false;
    CHECK_THROWS_AS(std::invalid_argument, Collection(no_text).add(1, good));
    // Queries.
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search({}, 3));
    CollectionQuery wrong;
    wrong.vector = {1, 2};
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search(wrong, 3));
    CollectionQuery sq;
    sq.sparse = {{1}, {1.0f}};
    CHECK_THROWS_AS(std::invalid_argument, (void)no_sparse.search(sq, 3));
    CollectionQuery vq;
    vq.vector = data[0];
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection(text_only).search(vq, 3));
    CollectionQuery tq;
    tq.text = "x";
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection(no_text).search(tq, 3));
    CollectionSearchOptions badw;
    badw.text_weight = -1;
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search(vq, 3, badw));
    badw.text_weight = 1;
    badw.rrf_k = kNaN;
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search(vq, 3, badw));
    CHECK(c.search(vq, 0).empty() && Collection(co_options(4)).search(vq, 3).empty());
    CHECK_THROWS_AS(std::invalid_argument, (void)c.set_metadata(1, Metadata().set("other", 1)));
    CHECK_THROWS_AS(std::invalid_argument, (void)c.set_metadata_where(Filter::eq("category", "a"), Metadata().set("other", 1)));
}

TEST(collection, co05_filters_metadata_and_results) {
    auto data = clustered(400, 8, 5, 4004);
    CollectionOptions o = co_options();
    o.store_text = false;
    Collection c(o);
    for (std::uint64_t i = 0; i < 400; ++i) c.add(i, co_doc(data, i));
    CollectionQuery q;
    q.vector = data[0];
    q.text = "alpha beta";
    CollectionSearchOptions so;
    so.filter = Filter::eq("category", "tech");
    so.predicate = [](std::uint64_t id) { return id % 2 == 0; };
    so.with_metadata = true;
    so.with_text = true;
    const auto hits = c.search(q, 20, so);
    bool ok = !hits.empty();
    for (const auto& h : hits) ok = ok && h.metadata && h.metadata->get("category")->s == "tech" && h.id % 2 == 0 && h.text && h.text->empty();
    CHECK(ok);
    const std::size_t tech = c.count_where(Filter::eq("category", "tech"));
    CHECK(c.set_metadata_where(Filter::eq("category", "tech"), Metadata().set("flag", true)) == tech && c.count_where(Filter::eq("flag", true)) == tech);
    CHECK(c.set_metadata(1, Metadata().set("category", "zzz")) && !c.set_metadata(9999, Metadata()) && c.get(1)->metadata.get("category")->s == "zzz");
    CHECK(c.set_metadata_where(Filter::eq("category", "nothing"), Metadata().set("x", 1)) == 0);
    const std::size_t music = c.count_where(Filter::eq("category", "music"));
    CHECK(c.remove_where(Filter::eq("category", "music")) == music && c.size() == 400 - music && c.count_where(Filter::eq("category", "music")) == 0);
    CHECK(c.remove_batch(std::vector<std::uint64_t>{9999}) == 0);
    // Removed slots are reused, and a reused slot carries no old metadata.
    Document fresh;
    fresh.vector = data[1];
    c.add(5000, fresh);
    CHECK(c.get(5000)->metadata == Metadata() && c.size() == 401 - music);
}

TEST(collection, co06_save_and_load) {
    auto data = clustered(300, 8, 4, 4005);
    Collection c(co_options(8, true));
    for (std::uint64_t i = 0; i < 300; ++i) c.add(i, co_doc(data, i, true));
    for (std::uint64_t i = 0; i < 300; i += 7) (void)c.remove(i);
    const std::string path = temp_path("co06");
    c.save(path);
    auto d = Collection::load(path);
    CHECK(co_bytes(*d) == co_bytes(c) && d->size() == c.size() && d->get(10)->text == text_for(10));
    // The reused slot order survives too: the same change gives the same bytes.
    c.add(7777, co_doc(data, 3, true));
    d->add(7777, co_doc(data, 3, true));
    CHECK(co_bytes(*d) == co_bytes(c));
    const std::string bytes = read_file(path);
    bool rejected = true;
    for (std::size_t cut = 0; cut < bytes.size(); cut += 97) {
        std::istringstream in(bytes.substr(0, cut));
        try { (void)Collection::load(in); rejected = false; } catch (const FormatError&) {}
    }
    for (std::size_t at = 24; at < bytes.size(); at += 211) {
        std::string x = bytes;
        x[at] = char(x[at] ^ 0x41);
        std::istringstream in(x);
        try { (void)Collection::load(in); rejected = false; } catch (const FormatError&) {}
    }
    CHECK(rejected);
    HnswIndex h(4, Metric::L2);
    h.save(path);
    CHECK_THROWS_AS(FormatError, (void)Collection::load(path));
    c.save(path);
    try {
        (void)HnswIndex::load(path);
        CHECK(false);
    } catch (const FormatError& e) {
        CHECK(std::string(e.what()) == "the file holds a collection");
    }
    std::filesystem::remove(path);
}

TEST(collection, co07_durable_and_a_crash_after_any_change) {
    auto data = clustered(300, 8, 4, 4006);
    const std::string dir = co_dir("co07");
    std::vector<std::pair<std::string, std::string>> moments;
    {
        RecoveryStats st;
        auto c = Collection::open(dir, co_options(8, true), &st);
        CHECK(st.created && c->durable());
        std::mt19937 rng(11);
        for (int step = 0; step < 150; ++step) {
            const std::uint64_t id = rng() % 60;
            switch (rng() % 5) {
                case 0: case 1: (void)c->upsert(id, co_doc(data, id + std::uint64_t(step), true)); break;
                case 2: (void)c->remove(id); break;
                case 3: (void)c->set_metadata(id, Metadata().set("s", std::int64_t(step))); break;
                default: (void)c->set_metadata_where(Filter::eq("category", "tech"), Metadata().set("t", std::int64_t(step))); break;
            }
            if (step % 41 == 40) (void)c->checkpoint();
            if (step % 10 == 0) moments.push_back({crash_copy(dir, "co07_" + std::to_string(step)), co_bytes(*c)});
        }
    }
    bool all = true;
    for (const auto& [copy, bytes] : moments) {
        all = all && co_bytes(*Collection::open(copy, co_options(8, true))) == bytes;
        std::filesystem::remove_all(copy);
    }
    CHECK(all && moments.size() == 15);
    Collection plain(co_options());
    CHECK(!plain.durable());
    CHECK_THROWS_AS(std::logic_error, (void)plain.checkpoint());
    std::filesystem::remove_all(dir);
}

TEST(collection, co08_reopening_rules) {
    auto data = random_vectors(30, 8, 4007);
    const std::string dir = co_dir("co08");
    std::string expected;
    {
        auto c = Collection::open(dir, co_options());
        for (std::uint64_t i = 0; i < 10; ++i) c->add(i, co_doc(data, i));
        CHECK_THROWS_AS(std::runtime_error, (void)Collection::open(dir, co_options()));  // locked
        expected = co_bytes(*c);
    }
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection::open(dir, co_options(9)));
    CollectionOptions other = co_options();
    other.metric = Metric::Cosine;
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection::open(dir, other));
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection::open(dir, co_options(8, true)));
    CHECK_THROWS_AS(std::invalid_argument, (void)HnswIndex::open_durable(dir, 8, Metric::L2));  // another kind
    // An operation unfinished at a crash: dropped, and a checkpoint taken.
    const std::string seg = (std::filesystem::path(dir) / files_of(dir, "wal-0").back()).string();
    {
        WalWriter w = WalWriter::open(seg, wal::read_segment(seg).identity);
        Document d = co_doc(data, 3);
        d.vector = {1, 2};  // invalid: fails on replay
        (void)w.append(walop::kDocument, walop::encode_document(3, 1, d.vector, "", {}, {}));
    }
    RecoveryStats st;
    {
        auto c = Collection::open(dir, co_options(), &st);
        CHECK(st.dropped_unfinished && co_bytes(*c) == expected);
        c->add(20, co_doc(data, 20));
    }
    CHECK(Collection::open(dir, co_options())->contains(20));
    // A torn last record is discarded.
    {
        auto c = Collection::open(dir, co_options());
        c->add(21, co_doc(data, 21));
        expected = co_bytes(*c);
        c->add(22, co_doc(data, 22));
    }
    const std::string last = (std::filesystem::path(dir) / files_of(dir, "wal-0").back()).string();
    write_file(last, read_file(last).substr(0, read_file(last).size() - 5));
    CHECK(co_bytes(*Collection::open(dir, co_options())) == expected);
    // Records a collection cannot replay; replay with the log attached.
    const std::vector<WalRecord> foreign = {{1, walop::kTrainLists, {}}};
    CHECK_THROWS_AS(FormatError, Collection(co_options()).replay(foreign));
    CHECK_THROWS_AS(std::logic_error, (void)Collection::open(dir, co_options())->replay({}));
    std::filesystem::remove_all(dir);
}

TEST(collection, co09_calls_from_inside_a_search) {
    auto data = random_vectors(50, 4, 4008);
    Collection c(co_options(4)), other(co_options(4));
    for (std::uint64_t i = 0; i < 50; ++i) c.add(i, co_doc(data, i));
    CollectionQuery q;
    q.vector = data[0];
    q.text = "alpha";
    bool refused = false, read = true, nested = true, elsewhere = true;
    CollectionSearchOptions o;
    o.predicate = [&](std::uint64_t id) {
        if (id == 1) {
            try {
                (void)c.remove(2);
            } catch (const std::logic_error&) {
                refused = true;
            }
            read = read && c.get(1).has_value() && c.contains(1) && c.size() == 50;
            nested = nested && c.search(q, 3).size() == 3;
            Document d;
            d.vector = data[1];
            try {  // another collection: refused by its indexes (no index changes inside any search)
                other.upsert(id, d);
                elsewhere = false;
            } catch (const std::logic_error&) {
            }
            elsewhere = elsewhere && !other.contains(1) && other.size() == 0;
        }
        return true;
    };
    (void)c.search(q, 50, o);
    CHECK(refused && read && nested && elsewhere && c.contains(2));
}

TEST(collection, co10_out_of_memory_changes_nothing) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("needs the allocation hook");
    auto data = random_vectors(40, 4, 4009);
    Collection c(co_options(4, true));
    for (std::uint64_t i = 0; i < 30; ++i) c.add(i, co_doc(data, i, true));
    std::string before = co_documents(c);
    bool ok = true;
    long failed = 0;
    for (int which = 0; which < 3; ++which) {
        for (long n = 0; n < 3000; ++n) {
            alloc_hook::fail_after(n);
            try {
                if (which == 0) c.add(100, co_doc(data, 35, true));
                else if (which == 1) (void)c.upsert(5, co_doc(data, 36, true));  // replacing
                else {
                    Document fewer;
                    fewer.text = "fewer parts now";
                    (void)c.upsert(6, fewer);  // replacing, and dropping two parts
                }
                alloc_hook::disarm();
                break;
            } catch (const std::bad_alloc&) {
                alloc_hook::disarm();
                ++failed;
                ok = ok && co_documents(c) == before;
            }
        }
        before = co_documents(c);
    }
    CHECK(ok && failed > 30 && c.contains(100) && c.get(6)->text == "fewer parts now" && !c.get(6)->vector);
}

TEST(collection, co11_concurrent_changes_searches_and_checkpoints) {
    auto data = clustered(1200, 8, 6, 4010);
    const std::string dir = co_dir("co11");
    std::string expected;
    {
        auto c = Collection::open(dir, co_options(8, true));
        std::atomic<bool> stop{false};
        std::atomic<long> searches{0};
        with_watchdog(60, "co11", [&] {
            std::thread checkpointer([&] {
                while (!stop) {
                    (void)c->checkpoint();
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            });
            std::thread searcher([&] {
                CollectionQuery q;
                q.text = "alpha gamma";
                while (!stop) {
                    q.vector = data[std::size_t(searches.load()) % 1200];
                    (void)c->search(q, 5);
                    ++searches;
                }
            });
            run_threads(3, [&](std::size_t t) {
                while (searches.load() == 0) std::this_thread::yield();
                for (std::uint64_t i = t; i < 900; i += 3) {
                    c->add(i, co_doc(data, i, true));
                    if (i % 4 == 0) (void)c->remove(i / 2);
                    if (i % 9 == 0) (void)c->set_metadata(i / 3, Metadata().set("n", std::int64_t(i)));
                }
            });
            stop = true;
            checkpointer.join();
            searcher.join();
        });
        expected = co_bytes(*c);
    }
    CHECK(co_bytes(*Collection::open(dir, co_options(8, true))) == expected);
    std::filesystem::remove_all(dir);
}

TEST(collection, co12_text_storage_and_bm25_settings) {
    CollectionOptions o;
    o.dim = 0;
    o.bm25.avg_doc_length = 3;
    o.bm25.b = 0;
    Collection c(o);
    Document a, b;
    a.text = "apple apple banana";
    b.text = "apple";
    c.add(1, a);
    c.add(2, b);
    CollectionQuery q;
    q.text = "apple";
    const auto hits = c.search(q, 2);
    CHECK(hits.size() == 2 && hits[0].id == 1 && hits[0].text_rank == 1u);  // b = 0: frequency decides
    const std::string path = temp_path("co12");
    c.save(path);
    auto d = Collection::load(path);
    CHECK(d->options().bm25.b == 0 && d->options().bm25.avg_doc_length == 3 && d->search(q, 2)[0].id == 1);
    std::filesystem::remove(path);
    o.bm25.b = 2;
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection(o));
    CollectionOptions bad_hnsw = co_options();
    bad_hnsw.hnsw.M = 0;
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection(bad_hnsw));
}

TEST(collection, co13_every_side_combination) {
    auto data = random_vectors(30, 4, 4020);
    struct Combo {
        std::size_t dim;
        bool text, sparse;
    };
    bool ok = true;
    for (const Combo& cb : {Combo{4, false, false}, Combo{0, true, false}, Combo{0, false, true}, Combo{4, false, true}, Combo{0, true, true}, Combo{4, true, true}}) {
        CollectionOptions o;
        o.dim = cb.dim;
        o.metric = Metric::L2;
        o.text = cb.text;
        o.sparse = cb.sparse;
        o.store_text = cb.text && cb.dim == 0;  // with and without stored text
        Collection c(o);
        auto doc = [&](std::uint64_t id) {
            Document d;
            if (cb.dim) d.vector = data[id % 30];
            if (cb.text) d.text = text_for(id);
            if (cb.sparse) d.sparse = {{std::uint32_t(id % 5)}, {1.0f}};
            d.metadata = meta_for(id);
            return d;
        };
        for (std::uint64_t i = 0; i < 20; ++i) c.add(i, doc(i));
        ok = ok && !c.upsert(3, doc(4)) && c.remove(5) && !c.remove(5) && c.get(3).has_value() && !c.get(5);
        CollectionQuery q;
        if (cb.dim) q.vector = data[0];
        if (cb.text) q.text = "alpha";
        if (cb.sparse) q.sparse = {{0}, {1.0f}};
        CollectionSearchOptions so;
        so.filter = Filter::eq("category", "tech");  // a filter without a predicate
        so.candidates = 7;
        so.ef = 16;
        so.fusion = Fusion::Weighted;
        const auto hits = c.search(q, 5, so);
        for (const auto& h : hits) ok = ok && meta_for(h.id).get("category")->s == "tech";
        std::ostringstream out;
        c.save(out);
        std::istringstream in(out.str());
        auto d = Collection::load(in);
        ok = ok && co_bytes(*d) == out.str() && d->size() == 19 && d->get(3)->text == (o.store_text ? text_for(4) : std::string());
        if constexpr (HNSW_ALLOC_HOOK) {  // out of memory while replacing, for this combination of sides
            const std::string before = co_documents(c, 30);
            for (long n = 0; n < 800; ++n) {
                alloc_hook::fail_after(n);
                try {
                    (void)c.upsert(7, doc(8));
                    alloc_hook::disarm();
                    break;
                } catch (const std::bad_alloc&) {
                    alloc_hook::disarm();
                    ok = ok && co_documents(c, 30) == before;
                }
            }
        }
    }
    CHECK(ok);
    // Remaining input and option checks.
    Collection c(co_options(4, true));
    Document one;
    one.vector = data[0];
    c.add(1, one);  // not empty: searches reach the sides
    Document only_values;
    only_values.sparse.values = {1.0f};  // values without terms
    CHECK_THROWS_AS(std::invalid_argument, c.add(2, only_values));
    CollectionQuery bad_sparse;
    bad_sparse.sparse.values = {1.0f};
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search(bad_sparse, 3));
    CollectionQuery v;
    v.vector = data[0];
    for (double w : {std::numeric_limits<double>::infinity(), -1.0}) {
        CollectionSearchOptions so;
        so.sparse_weight = w;
        CHECK_THROWS_AS(std::invalid_argument, (void)c.search(v, 3, so));
        so.sparse_weight = 1;
        so.text_weight = w;
        CHECK_THROWS_AS(std::invalid_argument, (void)c.search(v, 3, so));
    }
    CollectionSearchOptions weighted;
    weighted.fusion = Fusion::Weighted;
    weighted.predicate = [](std::uint64_t) { return true; };  // a predicate without a filter
    CHECK(c.search(v, 3, weighted).size() == 1 && c.search(v, 3, weighted)[0].score == 1.0);  // one result scales to 1
    CHECK_THROWS_AS(std::runtime_error, c.save(temp_path("co13_no_dir") + "/x/y.col"));
    CHECK_THROWS_AS(std::runtime_error, (void)Collection::load(temp_path("co13_missing.col")));
    // Replay: aborted records are skipped; a failure before the end means the log does not match.
    Collection r(co_options(4));
    Document dv;
    dv.vector = data[1];
    const std::vector<WalRecord> aborted = {{1, walop::kDocument, walop::encode_document(1, 1, dv.vector, "", {}, {})},
                                            {2, walop::kAbort, walop::encode_abort(1)},
                                            {3, walop::kDocument, walop::encode_document(2, 1, dv.vector, "", {}, {})}};
    CHECK(!r.replay(aborted) && !r.contains(1) && r.contains(2));
    const std::vector<WalRecord> mismatch = {{4, walop::kDocument, walop::encode_document(5, 1, std::vector<float>{1, 2}, "", {}, {})},
                                             {5, walop::kDocument, walop::encode_document(6, 1, dv.vector, "", {}, {})}};
    CHECK_THROWS_AS(FormatError, (void)r.replay(mismatch));
    std::vector<unsigned char> parts = walop::encode_document(1, 9, {}, "", {}, {});
    CHECK_THROWS_AS(FormatError, (void)walop::decode(walop::kDocument, parts));  // unknown parts
    std::vector<unsigned char> terms = walop::encode_document(1, 4, {}, "", {}, {});
    for (int i = 0; i < 8; ++i) terms[8 + 1 + 8 + 4 + i] = 0xFF;  // a huge term count
    CHECK_THROWS_AS(FormatError, (void)walop::decode(walop::kDocument, terms));
    // Durable: a checkpoint from inside a search, Synced mode, reopening with other sides.
    const std::string dir = co_dir("co13");
    {
        CollectionOptions so = co_options(4);
        so.durability.durability = Durability::Synced;
        auto d = Collection::open(dir, so);
        d->add(1, one);
        CollectionSearchOptions inside;
        bool refused = false;
        inside.predicate = [&](std::uint64_t) {
            try {
                (void)d->checkpoint();
            } catch (const std::logic_error&) {
                refused = true;
            }
            return true;
        };
        (void)d->search(v, 1, inside);
        CHECK(refused);
    }
    CollectionOptions no_text = co_options(4);
    no_text.text = false;
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection::open(dir, no_text));
    std::filesystem::remove_all(dir);
}

TEST(collection, co14_invalid_content_behind_valid_checksums) {
    // Files written section by section with valid checksums, each wrong in one way.
    auto bytes_of = [](const auto& index) {
        std::ostringstream o;
        index.save(o);
        return o.str();
    };
    HnswIndex h4(4, Metric::L2), h8(8, Metric::L2), h_other(4, Metric::L2);
    h4.add(7, std::vector<float>{1, 2, 3, 4});
    h_other.add(99, std::vector<float>{1, 2, 3, 4});
    SparseIndex t, t_other;
    t.add(7, {{1}, {1.0f}});
    t_other.add(99, {{1}, {1.0f}});
    struct File {
        std::uint64_t dim = 4;
        std::uint32_t metric = 0;
        std::uint8_t text = 1, sparse = 0, store = 1;
        std::vector<std::pair<std::uint8_t, std::uint64_t>> slots = {{1, 7}, {0, 0}};
        std::vector<std::uint32_t> free = {1};
        std::string dense, text_side, sparse_side;
    };
    auto write = [&](const File& f) {
        std::ostringstream out;
        persist::write_header(out, persist::IndexKind::Collection);
        persist::write_section(out, persist::tag("CCFG"), [&](persist::Writer& w) {
            w.put<std::uint64_t>(f.dim);
            w.put<std::uint32_t>(f.metric);
            w.put<std::uint8_t>(f.text);
            w.put<std::uint8_t>(f.sparse);
            w.put<std::uint8_t>(f.store);
            w.put<double>(1.2);
            w.put<double>(0.75);
            w.put<double>(6);
        });
        persist::write_section(out, persist::tag("CDOC"), [&](persist::Writer& w) {
            w.put<std::uint64_t>(f.slots.size());
            for (const auto& [live, id] : f.slots) {
                w.put<std::uint8_t>(live);
                w.put<std::uint64_t>(id);
                w.put_string("");
            }
            w.put<std::uint64_t>(f.free.size());
            for (const std::uint32_t n : f.free) w.put<std::uint32_t>(n);
        });
        MetadataStore m;
        persist::write_section(out, persist::tag("CMET"), [&](persist::Writer& w) { m.save(w); });
        persist::write_section(out, persist::tag("CSID"), [&](persist::Writer& w) {
            w.put_string(f.dense);
            w.put_string(f.text_side);
            w.put_string(f.sparse_side);
        });
        return out.str();
    };
    auto loads = [&](const File& f) {
        std::istringstream in(write(f));
        try {
            (void)Collection::load(in);
            return true;
        } catch (const FormatError&) {
            return false;
        }
    };
    File good;
    good.dense = bytes_of(h4);
    good.text_side = bytes_of(t);
    CHECK(loads(good));  // the baseline is valid: each case below changes one thing
    auto with = [&](auto change) {
        File f = good;
        change(f);
        return loads(f);
    };
    CHECK(!with([](File& f) { f.metric = 7; }));
    CHECK(!with([](File& f) { f.text = 2; }));
    CHECK(!with([](File& f) { f.sparse = 2; }));
    CHECK(!with([](File& f) { f.store = 2; }));
    CHECK(!with([](File& f) { f.dim = 0; f.text = 0; f.dense.clear(); f.text_side.clear(); }));  // no side at all
    CHECK(!with([](File& f) { f.slots = {{1, 7}, {1, 7}}; f.free.clear(); }));                  // a duplicate ID
    CHECK(!with([](File& f) { f.slots.push_back({2, 0}); }));                                    // an invalid live flag
    CHECK(!with([](File& f) { f.free = {0}; }));                                                 // a live slot as free
    CHECK(!with([](File& f) { f.free = {5}; }));                                                 // out of range
    CHECK(!with([](File& f) { f.slots.push_back({0, 0}); f.free = {1, 1}; }));                   // a slot free twice
    CHECK(!with([](File& f) { f.free.clear(); }));                                               // a free slot missing
    CHECK(!with([&](File& f) { f.sparse_side = bytes_of(t); }));                                 // data for an absent side
    CHECK(!with([&](File& f) { f.dense = bytes_of(h8); }));                                      // another dimension
    CHECK(!with([&](File& f) { f.text_side = bytes_of(t_other); }));                             // unknown document (text)
    CHECK(!with([&](File& f) { f.dense = bytes_of(h_other); }));                                 // unknown document (dense)
    CHECK(!with([&](File& f) { f.metric = 2; }));                                                // the dense side's metric differs
    // Found by fuzzing: a claimed dimension near 2**63 made loading allocate exabytes.
    CHECK(!with([](File& f) { f.dim = (std::uint64_t(1) << 63) + 7; }));
    CHECK(!with([](File& f) { f.dim = kMaxDim + 1; }));
    // And in code: dimensions beyond the limit are rejected before anything is
    // allocated or computed from them (near 2**64, the row size would wrap around).
    for (std::size_t dim : {kMaxDim + 1, std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max() - 3}) {
        CHECK_THROWS_AS(std::invalid_argument, HnswIndex(dim, Metric::L2));
        CHECK_THROWS_AS(std::invalid_argument, FlatIndex(dim, Metric::L2));
        CollectionOptions big;
        big.dim = dim;
        CHECK_THROWS_AS(std::invalid_argument, (void)Collection(big));
    }
}

TEST(collection, co15_deadlines_and_cancellation) {
    // Found by the test audit: collection searches could not be bounded, though
    // every side supports it. Every side now stops, and the caller is told.
    auto data = clustered(2000, 8, 6, 4030);
    Collection c(co_options(8, true));
    for (std::uint64_t i = 0; i < 2000; ++i) c.add(i, co_doc(data, i, true));
    CollectionQuery q;
    q.vector = data[0];
    q.text = "alpha gamma";
    q.sparse = {{1, 31}, {1.0f, 1.0f}};
    bool stopped = true;
    CollectionSearchOptions o;
    o.stopped_early = &stopped;
    const auto full = c.search(q, 10, o);
    CHECK(!stopped && full.size() == 10);  // no deadline: not stopped
    o.deadline = std::chrono::steady_clock::now() + std::chrono::hours(1);
    CHECK(c.search(q, 10, o).size() == 10 && !stopped);  // a deadline in the future
    o.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    const auto late = c.search(q, 10, o);
    bool sorted = true;
    for (std::size_t i = 1; i < late.size(); ++i) sorted = sorted && late[i - 1].score >= late[i].score;
    CHECK(stopped && sorted && late.size() <= 10);  // stopped: the hits so far, still fused and sorted
    std::atomic<bool> cancel{true};
    CollectionSearchOptions co;
    co.cancel = &cancel;
    co.stopped_early = &stopped;
    stopped = false;
    (void)c.search(q, 10, co);
    CHECK(stopped);
    Collection empty(co_options(8));
    CollectionQuery vq;
    vq.vector = data[0];
    stopped = true;
    CHECK(empty.search(vq, 10, co).empty() && !stopped);  // nothing searched: nothing stopped
    // Two calls the audit found no test making directly.
    CHECK(Filter().is_all() && Filter::all().is_all() && !Filter::eq("a", 1).is_all() && !(Filter::eq("a", 1) || Filter::all()).is_all());
    const std::string path = temp_path("co15.bin");
    write_file(path, std::string(8192, 'x'));
    BlockFile file(path);
    file.set_simulated_latency(std::chrono::microseconds(2000));
    const auto t0 = std::chrono::steady_clock::now();
    char buf[16];
    file.read(4096, buf, sizeof buf);
    CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::microseconds(2000) && file.size() == 8192 && buf[0] == 'x');
    std::filesystem::remove(path);
}

TEST(collection, co18_options_report_the_current_schema) {
    // Found by the command-line tool: a collection recovered from its log reported the
    // snapshot's schema in options(), without the fields replay had added.
    const std::string dir = co_dir("co18");
    {
        auto c = Collection::open(dir, co_options(4));
        Document d;
        d.vector = std::vector<float>{1, 0, 0, 0};
        d.metadata = Metadata().set("lang", "en").set("year", std::int64_t(2024));
        c->add(1, d);  // logged only: no checkpoint after it
        c->create_payload_index("lang");
    }
    auto c = Collection::open(dir, co_options(4));
    const CollectionOptions options = c->options();  // copies: fields() refers into them
    const Schema schema = c->schema();
    std::vector<std::string> names, direct;
    for (const FieldSpec& f : options.schema.fields()) names.push_back(f.name);
    for (const FieldSpec& f : schema.fields()) direct.push_back(f.name);
    CHECK(names == direct && std::count(names.begin(), names.end(), "lang") == 1 && std::count(names.begin(), names.end(), "year") == 1);
    CHECK(c->payload_indexes() == std::vector<std::string>{"lang"});
    c.reset();
    std::filesystem::remove_all(dir);
}

TEST(collection, co24_group_fill_is_exact_per_group) {
    // Groups scattered through the ranking (a document's chunks on different topics): each
    // group not filled by the first search is filled by an exact search among its members.
    // With a beam covering every document the first search is exact too, so every group's
    // hits are exactly its best (with the default beam, groups the first search fills are
    // as approximate as any search); a filter applies within the fill too.
    CollectionOptions o;
    o.dim = 8;
    o.metric = Metric::L2;  // the brute force below uses squared L2 (the default is cosine)
    o.maintenance.mode = Maintenance::Manual;
    Collection c(o);
    std::mt19937 rng(2424);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> vec(3000, std::vector<float>(8));
    for (std::uint64_t i = 0; i < 3000; ++i) {
        for (float& x : vec[i]) x = nd(rng);
        Document d;
        d.vector = vec[i];
        d.metadata = Metadata().set("doc", "d" + std::to_string(i % 300)).set("keep", i % 3 != 0);
        c.add(i, d);
    }
    for (const bool indexed : {false, true}) {
        if (indexed) c.create_payload_index("doc");
        for (const bool filtered : {false, true}) {
            bool exact = true, held = true;
            std::size_t groups = 0;
            for (int qn = 0; qn < 30; ++qn) {
                CollectionQuery x;
                x.vector.resize(8);
                for (float& v : x.vector) v = nd(rng);
                CollectionSearchOptions so;
                so.ef = 3000;  // the first search exact: what remains to check is the fill
                if (filtered) so.filter = Filter::eq("keep", true);
                for (const CollectionGroup& g : c.search_groups(x, GroupBy{"doc", 6, 3, 0}, so)) {
                    ++groups;
                    std::vector<std::pair<double, std::uint64_t>> all;  // brute force over the group's members
                    for (std::uint64_t i = std::stoul(g.value.s.substr(1)); i < 3000; i += 300) {
                        if (filtered && i % 3 == 0) continue;
                        double d2 = 0;
                        for (std::size_t j = 0; j < 8; ++j) d2 += double(x.vector[j] - vec[i][j]) * double(x.vector[j] - vec[i][j]);
                        all.push_back({d2, i});
                    }
                    std::sort(all.begin(), all.end());
                    const std::size_t want = std::min<std::size_t>(3, all.size());
                    exact = exact && g.hits.size() == want;
                    for (std::size_t j = 0; j < std::min(want, g.hits.size()); ++j) exact = exact && g.hits[j].id == all[j].second;
                    for (const CollectionHit& h : g.hits) held = held && (!filtered || h.id % 3 != 0);
                }
            }
            CHECK(exact);
            CHECK(held);
            CHECK(groups == 30 * 6);
        }
    }
}

TEST(collection, co25_planned_writes_equal_direct_writes) {
    // A document's dense links are decided under the collection's shared lock (searches run
    // meanwhile) and applied under its write lock; doing it all under the write lock must give
    // the same collection, byte for byte: additions, replacements (also by the same vector),
    // removals freeing slots, by ID and by string key, with text beside the vectors.
    auto bytes_of = [](const Collection& c, const std::string& name) {
        const std::string path = temp_path(name);
        c.save(path);
        std::ostringstream all;
        {
            std::ifstream in(path, std::ios::binary);
            all << in.rdbuf();
        }  // closed before removing: Windows cannot remove an open file
        std::filesystem::remove(path);
        return all.str();
    };
    std::mt19937 rng(2525);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> data(300, std::vector<float>(8));
    for (auto& v : data) for (float& x : v) x = nd(rng);
    for (const Metric m : {Metric::L2, Metric::Cosine})
        for (const bool keys : {false, true}) {
            CollectionOptions o;
            o.dim = 8;
            o.metric = m;
            o.string_ids = keys;
            o.maintenance.mode = Maintenance::Manual;
            Collection direct(o), planned(o);
            auto both = [&](auto&& op) {
                testing::set_insert_planning(false);
                op(direct);
                testing::set_insert_planning(true);
                op(planned);
            };
            std::mt19937 r(11);
            bool same = true;
            int first = -1;
            for (int step = 0; step < 600 && same; ++step) {
                const std::uint64_t id = r() % 200;
                const std::size_t row = r() % 300;
                Document d;
                d.vector = data[(r() % 4 == 0) ? id % 300 : row];  // sometimes the same vector again
                d.text = "document " + std::to_string(row % 37) + " about topic " + std::to_string(row % 11);
                d.metadata = Metadata().set("g", std::int64_t(r() % 5));
                const std::string key = "doc-" + std::to_string(id);
                switch (r() % 4) {
                    case 0:
                        both([&](Collection& c) {
                            if (keys) { if (!c.get(key)) c.add(key, d); }
                            else if (!c.contains(id)) c.add(id, d);
                        });
                        break;
                    case 1: case 2: both([&](Collection& c) { if (keys) (void)c.upsert(key, d); else (void)c.upsert(id, d); }); break;
                    default: both([&](Collection& c) { if (keys) (void)c.remove(key); else (void)c.remove(id); }); break;
                }
                if (step % 50 == 49 && bytes_of(direct, "co25_direct") != bytes_of(planned, "co25_planned")) {
                    same = false;
                    first = step;
                }
            }
            testing::set_insert_planning(true);
            if (!same) std::printf("    metric %d, keys %d: first difference by step %d\n", static_cast<int>(m), keys ? 1 : 0, first);
            CHECK(same);
            CHECK(bytes_of(direct, "co25_direct") == bytes_of(planned, "co25_planned"));
        }
}

TEST(collection, co26_group_fill_by_int_and_bool_fields) {
    // Groups filled by an exact search among their members, keyed by an integer field and by a
    // boolean one (co24 groups by a string): every hit carries its group's value. A passed
    // deadline stops grouping early and says so.
    CollectionOptions o;
    o.dim = 8;
    o.metric = Metric::L2;
    o.maintenance.mode = Maintenance::Manual;
    Collection c(o);
    auto data = random_vectors(1500, 8, 2626);
    for (std::uint64_t i = 0; i < 1500; ++i) {
        Document d;
        d.vector = data[i];
        d.metadata = Metadata().set("num", std::int64_t(i % 40)).set("flag", i % 2 == 0);
        c.add(i, d);
    }
    CollectionSearchOptions so;
    CollectionQuery query;
    query.vector = data[7];
    for (const auto& field : {std::string("num"), std::string("flag")}) {
        const auto groups = c.search_groups(query, GroupBy{field, 6, 3, 0}, so);
        CHECK(!groups.empty());
        for (const CollectionGroup& g : groups) {
            CHECK(g.hits.size() <= 3);
            for (const CollectionHit& hit : g.hits) {
                const auto md = c.get(hit.id)->metadata.get(field);
                CHECK(md.has_value() && (field == "num" ? md->i == g.value.i : md->b == g.value.b));
            }
        }
    }
    bool stopped = false;
    CollectionSearchOptions late;
    late.deadline = std::chrono::steady_clock::now();
    late.stopped_early = &stopped;
    (void)c.search_groups(query, GroupBy{"num", 6, 3, 0}, late);
    CHECK(stopped);
}

TEST(collection, co19_search_groups) {
    // Group-by over an exact ranking (text, BM25): equal to grouping the full ranking by
    // hand, for every field type and size; then documents without the field, filters, the
    // candidate cap, refusals, and the vector side's invariants.
    CollectionOptions o;
    o.dim = 4;
    o.text = true;
    o.maintenance.mode = Maintenance::Manual;
    Collection c(o);
    std::mt19937 rng(1919);
    const char* words[] = {"alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "zeta"};
    for (std::uint64_t i = 0; i < 400; ++i) {
        Document d;
        d.vector = std::vector<float>{float(rng() % 100), float(rng() % 100), float(rng() % 100), float(rng() % 100)};
        for (int w = 0; w < 6; ++w) d.text += std::string(words[rng() % 8]) + " ";
        Metadata m;
        if (i % 17 != 0) m.set("doc", "d" + std::to_string(i % 37));  // some documents without it
        m.set("n", std::int64_t(i % 23)).set("b", i % 3 == 0).set("t", std::vector<std::string>{"x"}).set("x", 0.5);
        d.metadata = m;
        c.add(i, d);
    }
    CollectionQuery q;
    q.text = "alpha gamma omega";
    CollectionSearchOptions with_md;
    with_md.with_metadata = true;
    const auto full = c.search(q, 400, with_md);
    auto by_hand = [&](const std::vector<CollectionHit>& ranking, const std::string& field, std::size_t groups, std::size_t per) {
        std::vector<std::pair<std::string, std::vector<std::uint64_t>>> out;
        for (const auto& h : ranking) {
            const auto v = h.metadata->get(field);
            if (!v) continue;
            const std::string key = v->type == FieldType::Keyword ? v->s : v->type == FieldType::Int ? std::to_string(v->i) : (v->b ? "true" : "false");
            auto it = std::find_if(out.begin(), out.end(), [&](const auto& g) { return g.first == key; });
            if (it == out.end()) {
                if (out.size() == groups) continue;
                out.push_back({key, {}});
                it = out.end() - 1;
            }
            if (it->second.size() < per) it->second.push_back(h.id);
        }
        return out;
    };
    auto as_pairs = [](const std::vector<CollectionGroup>& gs) {
        std::vector<std::pair<std::string, std::vector<std::uint64_t>>> out;
        for (const auto& g : gs) {
            const std::string key = g.value.type == FieldType::Keyword ? g.value.s : g.value.type == FieldType::Int ? std::to_string(g.value.i) : (g.value.b ? "true" : "false");
            std::vector<std::uint64_t> ids;
            for (const auto& h : g.hits) ids.push_back(h.id);
            out.push_back({key, ids});
        }
        return out;
    };
    std::size_t compared = 0;
    for (const char* field : {"doc", "n", "b"})
        for (const auto& [groups, per] : std::vector<std::pair<std::size_t, std::size_t>>{{1, 1}, {3, 2}, {10, 3}, {50, 100}}) {
            GroupBy g;
            g.field = field;
            g.groups = groups;
            g.per_group = per;
            CHECK(as_pairs(c.search_groups(q, g)) == by_hand(full, field, groups, per));
            ++compared;
        }
    CHECK(compared == 12);
    // The boolean field has 2 values: asking for 10 groups gives 2.
    GroupBy two{"b", 10, 5, 0};
    CHECK(c.search_groups(q, two).size() == 2);
    // A filter: only matching documents are grouped.
    CollectionSearchOptions f = with_md;
    f.filter = Filter::lt("n", std::int64_t(5));
    GroupBy g{"doc", 8, 2, 0};
    CHECK(as_pairs(c.search_groups(q, g, f)) == by_hand(c.search(q, 400, f), "doc", 8, 2));
    // A cap on candidates: the groups come from the best max_candidates documents only.
    GroupBy capped{"doc", 30, 30, 20};
    std::size_t in_groups = 0;
    for (const auto& grp : c.search_groups(q, capped)) in_groups += grp.hits.size();
    CHECK(in_groups <= 20);
    // Zero groups or zero per group: nothing; refusals: tags, floats, no name.
    CHECK(c.search_groups(q, GroupBy{"doc", 0, 3, 0}).empty() && c.search_groups(q, GroupBy{"doc", 3, 0, 0}).empty());
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search_groups(q, GroupBy{"t", 3, 3, 0}));
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search_groups(q, GroupBy{"x", 3, 3, 0}));
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search_groups(q, GroupBy{"", 3, 3, 0}));
    CHECK(c.search_groups(q, GroupBy{"never_seen", 3, 3, 0}).empty());  // dynamic schema: no document holds it
    CollectionOptions so = o;
    so.schema = Schema::strict({FieldSpec{"doc", FieldType::Keyword}});
    Collection strict(so);
    Document sd;
    sd.vector = std::vector<float>{1, 2, 3, 4};
    sd.text = "alpha";
    sd.metadata = Metadata().set("doc", "d1");
    strict.add(1, sd);
    CHECK_THROWS_AS(std::invalid_argument, (void)strict.search_groups(q, GroupBy{"nope", 3, 3, 0}));
    CHECK(strict.search_groups(q, GroupBy{"doc", 3, 3, 0}).size() == 1);
    // The vector side (approximate): every hit holds its group's value; values distinct;
    // sizes bounded; groups ordered by their best hit.
    CollectionQuery vq;
    vq.vector = std::vector<float>{50, 50, 50, 50};
    const auto vg = c.search_groups(vq, GroupBy{"doc", 12, 4, 0}, with_md);
    bool sound = vg.size() == 12;
    std::set<std::string> seen;
    double previous = std::numeric_limits<double>::infinity();
    for (const auto& grp : vg) {
        sound = sound && seen.insert(grp.value.s).second && !grp.hits.empty() && grp.hits.size() <= 4 && grp.hits[0].score <= previous;
        previous = grp.hits[0].score;
        for (const auto& h : grp.hits) sound = sound && h.metadata->get("doc")->s == grp.value.s;
    }
    CHECK(sound);
}

TEST(collection, co20_recommend) {
    // recommend() equals a search from the computed query with the examples removed;
    // cosine normalizes each example; every refusal; vectors near float's limit.
    auto make = [](Metric m, bool ttl) {
        CollectionOptions o;
        o.dim = 8;
        o.metric = m;
        o.text = true;
        o.maintenance.mode = Maintenance::Manual;
        if (ttl) o.ttl = TtlOptions{true, 0};
        return o;
    };
    std::mt19937 rng(2020);
    std::normal_distribution<float> nd(0, 1);
    for (const Metric m : {Metric::L2, Metric::Cosine}) {
        Collection c(make(m, false));
        std::vector<std::vector<float>> v(300, std::vector<float>(8));
        for (std::uint64_t i = 0; i < 300; ++i) {
            for (float& x : v[i]) x = nd(rng) * (i % 5 + 1.0f);  // lengths differ: cosine must normalize
            Document d;
            d.vector = v[i];
            d.metadata = Metadata().set("g", std::int64_t(i % 4));
            c.add(i, d);
        }
        auto unit = [&](const std::vector<float>& x) {
            double n = 0;
            for (const float y : x) n += double(y) * y;
            std::vector<double> u(x.begin(), x.end());
            if (m == Metric::Cosine)
                for (double& y : u) y /= std::sqrt(n);
            return u;
        };
        auto expected = [&](const std::vector<std::uint64_t>& pos, const std::vector<std::uint64_t>& neg, std::size_t k, const CollectionSearchOptions& o) {
            std::vector<double> p(8, 0.0), q(8, 0.0);
            for (const auto id : pos) { const auto u = unit(v[id]); for (int j = 0; j < 8; ++j) p[j] += u[j] / double(pos.size()); }
            for (const auto id : neg) { const auto u = unit(v[id]); for (int j = 0; j < 8; ++j) q[j] += u[j] / double(neg.size()); }
            CollectionQuery query;
            for (int j = 0; j < 8; ++j) query.vector.push_back(float(neg.empty() ? p[j] : 2 * p[j] - q[j]));
            auto hits = c.search(query, k + pos.size() + neg.size(), o);
            std::erase_if(hits, [&](const CollectionHit& h) {
                return std::find(pos.begin(), pos.end(), h.id) != pos.end() || std::find(neg.begin(), neg.end(), h.id) != neg.end();
            });
            if (hits.size() > k) hits.resize(k);
            std::vector<std::uint64_t> ids;
            for (const auto& h : hits) ids.push_back(h.id);
            return ids;
        };
        auto ids_of = [](const std::vector<CollectionHit>& hits) {
            std::vector<std::uint64_t> ids;
            for (const auto& h : hits) ids.push_back(h.id);
            return ids;
        };
        CollectionSearchOptions none, filtered;
        filtered.filter = Filter::eq("g", std::int64_t(2));
        for (const auto& [pos, neg] : std::vector<std::pair<std::vector<std::uint64_t>, std::vector<std::uint64_t>>>{
                 {{3}, {}}, {{3, 7, 42}, {}}, {{3, 7}, {11}}, {{5, 6, 7, 8}, {100, 200}}})
            for (const auto* o : {&none, &filtered}) {
                const auto got = c.recommend(Recommend{pos, neg}, 10, *o);
                bool excluded = got.size() == 10;
                for (const auto& h : got)
                    excluded = excluded && std::find(pos.begin(), pos.end(), h.id) == pos.end() && std::find(neg.begin(), neg.end(), h.id) == neg.end();
                CHECK(excluded && ids_of(got) == expected(pos, neg, 10, *o));
            }
        CHECK(c.recommend(Recommend{{1}, {}}, 0).empty());
        // Refusals.
        CHECK_THROWS_AS(std::invalid_argument, (void)c.recommend(Recommend{{}, {3}}, 5));            // no positive example
        CHECK_THROWS_AS(std::invalid_argument, (void)c.recommend(Recommend{{99999}, {}}, 5));        // unknown
        CHECK_THROWS_AS(std::invalid_argument, (void)c.recommend(Recommend{{3}, {99999}}, 5));       // unknown negative
        CHECK_THROWS_AS(std::invalid_argument, (void)c.recommend(Recommend{{3, 4}, {4}}, 5));        // both
        Document text_only;
        text_only.text = "no vector here";
        c.add(5000, text_only);
        CHECK_THROWS_AS(std::invalid_argument, (void)c.recommend(Recommend{{5000}, {}}, 5));         // without a vector
    }
    // An expired document is unknown.
    Collection t(make(Metric::L2, true));
    for (std::uint64_t i = 0; i < 20; ++i) {
        Document d;
        d.vector = std::vector<float>(8, float(i));
        if (i == 3) d.expires_at = now_ms() - 1000;
        t.add(i, d);
    }
    CHECK_THROWS_AS(std::invalid_argument, (void)t.recommend(Recommend{{3}, {}}, 5));
    CHECK(t.recommend(Recommend{{4}, {}}, 5).size() == 5);
    // A collection without vectors.
    CollectionOptions text_only = make(Metric::L2, false);
    text_only.dim = 0;
    Collection words(text_only);
    Document wd;
    wd.text = "hello";
    words.add(1, wd);
    CHECK_THROWS_AS(std::invalid_argument, (void)words.recommend(Recommend{{1}, {}}, 5));
    // Near float's limit: 2 avg(positive) - avg(negative) is clamped, so the query stays finite.
    Collection big(make(Metric::L2, false));
    for (std::uint64_t i = 0; i < 10; ++i) {
        Document d;
        d.vector = std::vector<float>(8, i % 2 ? 3e38f : -3e38f);
        big.add(i, d);
    }
    CHECK(big.recommend(Recommend{{1, 3}, {0, 2}}, 3).size() == 3);
}

TEST(collection, co21_search_groups_deadlines_expiry_and_keys) {
    // Group-by under a deadline already passed (a valid partial answer, reported as
    // stopped early), with expired documents (never in a group), and with string keys
    // (each hit carries its key, the groups as with numeric IDs).
    CollectionOptions o;
    o.dim = 4;
    o.text = true;
    o.ttl = TtlOptions{true, 0};
    o.string_ids = true;
    o.maintenance.mode = Maintenance::Manual;
    Collection c(o);
    for (std::uint64_t i = 0; i < 300; ++i) {
        Document d;
        d.vector = std::vector<float>{float(i % 13), float(i % 7), 1, 2};
        d.text = "apple pie " + std::to_string(i % 9);
        d.metadata = Metadata().set("doc", "d" + std::to_string(i % 20));
        if (i % 10 == 3) d.expires_at = now_ms() - 1000;  // expired: never found
        c.add("key-" + std::to_string(i), d);
    }
    CollectionQuery q;
    q.text = "apple";
    CollectionSearchOptions so;
    so.with_metadata = true;
    const auto groups = c.search_groups(q, GroupBy{"doc", 20, 5, 0}, so);
    // Groups d3 and d13 hold only expired documents (i % 20 is 3 or 13 exactly when i % 10
    // is 3): they do not exist. The other 18 do.
    bool sound = groups.size() == 18;
    for (const auto& g : groups)
        sound = sound && g.value.s != "d3" && g.value.s != "d13";
    for (const auto& g : groups)
        for (const auto& h : g.hits) {
            const std::uint64_t i = std::stoull(h.key->substr(4));
            sound = sound && h.key && i % 10 != 3 && h.metadata->get("doc")->s == g.value.s && h.id == Collection::id_of(*h.key);
        }
    CHECK(sound);
    bool stopped = false;
    CollectionSearchOptions late = so;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    late.stopped_early = &stopped;
    const auto partial = c.search_groups(q, GroupBy{"doc", 20, 5, 0}, late);
    bool consistent = partial.size() <= 20;
    for (const auto& g : partial) consistent = consistent && !g.hits.empty() && g.hits.size() <= 5;
    CHECK(consistent);  // whatever was found before the deadline, well formed (stopped is set when a side stopped)
    CHECK(!stopped || partial.size() <= groups.size());
}

TEST(collection, co22_edges_found_by_coverage) {
    // Edges the coverage measurement showed untested: each analysis setting alone through
    // saving and loading; damaged runtime settings; reopening with each setting changed;
    // group-by on an empty collection; a zero vector as a cosine example.
    auto bytes = [](const Collection& c) {
        std::ostringstream out;
        c.save(out);
        return out.str();
    };
    for (int flag = 0; flag < 3; ++flag) {
        CollectionOptions o;
        o.text = true;
        o.maintenance.mode = Maintenance::Manual;
        o.bm25.unicode = flag == 0;
        o.bm25.stop_words = flag == 1;
        o.bm25.stem = flag == 2;
        Collection c(o);
        Document d;
        d.text = "Running dogs";
        c.add(1, d);
        std::istringstream in(bytes(c));
        const auto back = Collection::load(in);
        CHECK(back->options().bm25.unicode == o.bm25.unicode && back->options().bm25.stop_words == o.bm25.stop_words &&
              back->options().bm25.stem == o.bm25.stem);
        const std::string dir = durable_dir("co22_" + std::to_string(flag));
        Collection::open(dir, o)->add(1, d);
        CollectionOptions other = o;
        other.bm25.unicode = !o.bm25.unicode;  // one setting changed at a time
        if (flag == 1) other = o, other.bm25.stop_words = false;
        if (flag == 2) other = o, other.bm25.stem = false;
        CHECK_THROWS_AS(std::invalid_argument, (void)Collection::open(dir, other));
        std::filesystem::remove_all(dir);
    }
    {  // damaged runtime settings: an expiry flag, a key flag, a negative default
        CollectionOptions o;
        o.dim = 2;
        o.ttl = TtlOptions{true, 5};
        o.maintenance.mode = Maintenance::Manual;
        Collection c(o);
        Document d;
        d.vector = std::vector<float>{1, 2};
        c.add(1, d);
        const ParsedFile good = ParsedFile::parse(bytes(c));
        for (const auto& [at, value] : std::vector<std::pair<std::size_t, unsigned char>>{{40, 2}, {49, 2}, {48, 0x80}}) {
            ParsedFile e = good;
            e.payload("CCFG")[at] = static_cast<char>(value);
            std::istringstream in(e.assemble());
            CHECK_THROWS_AS(FormatError, (void)Collection::load(in));
        }
    }
    CollectionOptions o;
    o.dim = 3;
    o.metric = Metric::Cosine;
    o.maintenance.mode = Maintenance::Manual;
    Collection empty(o);
    CollectionQuery q;
    q.vector = std::vector<float>{1, 0, 0};
    CHECK(empty.search_groups(q, GroupBy{"g", 3, 3, 0}).empty());
    Collection c(o);
    for (std::uint64_t i = 0; i < 20; ++i) {
        Document d;
        d.vector = i == 0 ? std::vector<float>{0, 0, 0} : std::vector<float>{float(i), 1, 2};
        c.add(i, d);
    }
    const auto hits = c.recommend(Recommend{{0, 3}, {}}, 5);  // a zero vector among the examples: no normalizing it
    CHECK(hits.size() == 5 && std::none_of(hits.begin(), hits.end(), [](const CollectionHit& h) { return h.id == 0 || h.id == 3; }));
}

TEST(collection, co23_settings_order_and_group_deadlines) {
    // Settings blocks out of order are refused; group-by under a deadline already passed,
    // on a collection large enough for the deadline to be checked, stops with a
    // well-formed partial answer and says so.
    CollectionOptions o;
    o.dim = 2;
    o.text = true;
    o.ttl = TtlOptions{true, 0};
    o.bm25.stem = true;
    o.maintenance.mode = Maintenance::Manual;
    Collection c(o);
    for (std::uint64_t i = 0; i < 4000; ++i) {
        Document d;
        d.vector = std::vector<float>{float(i % 97), float(i % 89)};
        d.text = "running " + std::to_string(i % 13);
        d.metadata = Metadata().set("g", std::int64_t(i % 400));
        c.add(i, d);
    }
    std::ostringstream out;
    c.save(out);
    ParsedFile e = ParsedFile::parse(out.str());
    e.payload("CCFG")[50] = 1;  // the text block (at 50, after the runtime block at 39) renamed as a second runtime block
    std::istringstream in(e.assemble());
    CHECK_THROWS_AS(FormatError, (void)Collection::load(in));
    CollectionQuery q;
    q.vector = std::vector<float>{3, 4};
    bool stopped = false;
    CollectionSearchOptions late;
    late.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    late.stopped_early = &stopped;
    const auto groups = c.search_groups(q, GroupBy{"g", 50, 10, 0}, late);
    bool sound = groups.size() <= 50;
    for (const auto& g : groups) sound = sound && !g.hits.empty() && g.hits.size() <= 10;
    CHECK(sound && stopped);
}

TEST(collection, co16_scan_pages_filters_and_parts) {
    auto data = random_vectors(40, 8, 4801);
    CollectionOptions o = co_options(8, true);
    o.string_ids = true;
    o.ttl = TtlOptions{true, 0};
    Collection c(o);
    std::vector<std::uint64_t> live;
    for (std::uint64_t i = 0; i < 120; ++i) {
        Document d = co_doc(data, i * 3 + 5, true);  // IDs not contiguous, inserted in descending order below
        c.add("k" + std::to_string(i), d);
    }
    for (std::uint64_t i = 0; i < 120; ++i) live.push_back(Collection::id_of("k" + std::to_string(i)));
    for (std::uint64_t i = 0; i < 120; i += 9) {
        CHECK(c.remove("k" + std::to_string(i)));
        live.erase(std::find(live.begin(), live.end(), Collection::id_of("k" + std::to_string(i))));
    }
    Document gone = co_doc(data, 1, true);
    gone.expires_at = now_ms() - 1000;  // expired: never listed
    c.add("expired", gone);
    std::sort(live.begin(), live.end());
    // Every live document exactly once, ascending, a page at a time.
    CollectionScanOptions so;
    so.limit = 7;
    std::size_t pages = 0;
    CHECK(scan_all(c, so, &pages) == live);
    CHECK(pages == (live.size() + 6) / 7);  // a next cursor only while documents remain: exactly ceil(n / 7) pages
    so.limit = 100000;
    CHECK(scan_all(c, so) == live);
    // scan() and get() give the same document.
    so.limit = 50;
    bool same = true;
    for (const auto& d : c.scan(so).documents) {
        const auto g = c.get(d.id);
        same = same && g && g->vector == d.vector && g->text == d.text && g->metadata == d.metadata && g->key == d.key &&
               g->sparse.has_value() == d.sparse.has_value() && (!g->sparse || g->sparse->indices == d.sparse->indices);
    }
    CHECK(same);
    // A filter: only matching documents, still in order.
    so.filter = Filter::exists("category");
    std::vector<std::uint64_t> want;
    for (const std::uint64_t id : live)
        if (c.get(id)->metadata.get("category")) want.push_back(id);
    so.limit = 3;
    CHECK(!want.empty() && scan_all(c, so) == want);
    // Leaving parts out; the key comes back either way.
    CollectionScanOptions lean;
    lean.with_vectors = lean.with_text = lean.with_metadata = false;
    const auto page = c.scan(lean);
    bool bare = !page.documents.empty();
    for (const auto& d : page.documents)
        bare = bare && !d.vector && !d.sparse && d.text.empty() && d.metadata.empty() && d.key && Collection::id_of(*d.key) == d.id;
    CHECK(bare);
    // Edges.
    CollectionScanOptions zero;
    zero.limit = 0;
    CHECK_THROWS_AS(std::invalid_argument, (void)c.scan(zero));
    CollectionScanOptions past;
    past.after = live.back();
    CHECK(c.scan(past).documents.empty() && !c.scan(past).next);
    Collection empty(co_options());
    CHECK(empty.scan().documents.empty() && !empty.scan().next);
    CollectionOptions strict = co_options();
    strict.schema = Schema::strict({{"year", FieldType::Int}});
    Collection sc(strict);
    CollectionScanOptions unknown;
    unknown.filter = Filter::eq("nope", std::int64_t(1));
    CHECK_THROWS_AS(std::invalid_argument, (void)sc.scan(unknown));
}

TEST(collection, co17_scan_with_changes_between_pages) {
    // Changes between pages never repeat or skip a document that stays stored.
    auto data = random_vectors(20, 8, 4802);
    Collection c(co_options());
    for (std::uint64_t i = 0; i < 100; ++i) c.add(i * 2, co_doc(data, i));  // 0, 2, ..., 198
    CollectionScanOptions so;
    so.limit = 30;
    std::vector<std::uint64_t> seen;
    CollectionPage page = c.scan(so);
    for (const auto& d : page.documents) seen.push_back(d.id);
    const std::uint64_t cursor = *page.next;  // 58
    CHECK(c.remove(100));                    // ahead of the cursor: removed, so never listed
    CHECK(c.remove(10));                     // behind it: already listed
    c.add(5, co_doc(data, 5));               // added behind the cursor: not listed now
    c.add(199, co_doc(data, 6));             // added ahead of it: listed
    (void)c.upsert(80, co_doc(data, 7));     // updated ahead of it: listed once, as updated
    so.after = cursor;
    for (;;) {
        page = c.scan(so);
        for (const auto& d : page.documents) seen.push_back(d.id);
        if (!page.next) break;
        so.after = page.next;
    }
    std::set<std::uint64_t> unique(seen.begin(), seen.end());
    bool stayed_once = unique.size() == seen.size() && std::is_sorted(seen.begin(), seen.end());
    for (std::uint64_t id = 0; id < 200; id += 2)
        if (id != 100 && id != 10) stayed_once = stayed_once && unique.count(id) == 1;
    CHECK(stayed_once && unique.count(100) == 0 && unique.count(199) == 1 && unique.count(5) == 0);
}

TEST(collection, co27_maintenance_and_settings_at_their_edges) {
    auto data = random_vectors(300, 4, 4031);
    CollectionOptions o = co_options(4);
    o.hnsw.repair_on_remove = false;
    Collection c(o);
    for (std::uint64_t i = 0; i < 300; ++i) c.add(i, co_doc(data, i));
    // From inside a search, nothing that would wait for it to end.
    CollectionQuery q;
    q.vector = data[0];
    int refused = 0;
    CollectionSearchOptions inside;
    inside.predicate = [&](std::uint64_t) {
        if (refused) return true;
        for (const std::function<void()>& call : std::initializer_list<std::function<void()>>{[&] { (void)c.rebuild(); }, [&] { (void)c.maintain(); }, [&] { (void)c.set_metadata(1, Metadata()); }})
            try {
                call();
            } catch (const std::logic_error&) {
                ++refused;
            }
        return true;
    };
    CHECK(!c.search(q, 5, inside).empty() && refused == 3 && c.size() == 300);
    // Two graphs: a budget that the first one spends leaves the second for the next round.
    CollectionOptions both = co_options(4);
    both.hnsw.repair_on_remove = false;
    both.text = false;
    both.vectors = {{"other", 4, Metric::L2, false, both.hnsw}};
    Collection two(both);
    const auto many = random_vectors(3000, 4, 4032);
    for (std::uint64_t i = 0; i < 3000; ++i) {
        Document d;
        d.vector = many[i];
        d.vectors["other"] = many[i];
        two.add(i, d);
    }
    for (std::uint64_t i = 0; i < 2000; ++i) (void)two.remove(i);
    MaintenanceReport r = two.maintain(std::chrono::milliseconds(1));
    CHECK(r.budget_exhausted && std::any_of(r.notes.begin(), r.notes.end(), [](const std::string& n) { return n.find("other: upkeep due, but the budget is spent") != std::string::npos; }));
    for (int rounds = 0; rounds < 100000 && r.budget_exhausted; ++rounds) r = two.maintain(std::chrono::milliseconds(1));
    CHECK(!r.budget_exhausted && two.maintenance_status().churn_since_upkeep == 0);
    // Reserved and mismatched fields; a duplicate, by number and by key.
    CHECK_THROWS_AS(std::invalid_argument, c.add(200, co_doc(data, 200)));
    CollectionOptions keyed = co_options(4);
    keyed.string_ids = true;
    Collection k(keyed);
    k.add("a", co_doc(data, 1));
    try {
        k.add("a", co_doc(data, 2));
        CHECK(false);
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find("duplicate key \"a\"") != std::string::npos);
    }
    CHECK(k.contains("a") && !k.contains("b") && k.remove("a") && !k.remove("a"));
    TtlOptions never;
    never.default_ms = -1;
    CHECK_THROWS_AS(std::invalid_argument, k.set_ttl(never));
    CollectionOptions strict = co_options(4);
    strict.schema = Schema::strict({{"n", FieldType::Int}});
    Collection s(strict);
    CHECK_THROWS_AS(std::invalid_argument, s.set_ttl({true, 5}));
    CHECK_THROWS_AS(std::invalid_argument, s.set_string_ids(true));
    CHECK(!s.options().ttl.enabled && !s.options().string_ids);
    // A search without a part, and with one the collection does not have.
    CHECK_THROWS_AS(std::invalid_argument, c.search(CollectionQuery{}, 5));
    CollectionSearchOptions weights;
    for (double w : {-1.0, double(kInf), double(kNaN)}) {
        weights.text_weight = w;
        CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, weights));
        weights.text_weight = 1;
        weights.sparse_weight = w;
        CHECK_THROWS_AS(std::invalid_argument, c.search(q, 5, weights));
        weights.sparse_weight = 1;
    }
}

TEST(collection, co28_a_group_too_large_to_scan) {
    // Members of a group beyond 4,096 are searched through the graph, not one by one; the
    // groups it is compared with are filled as before.
    CollectionOptions o = co_options(2);
    o.text = false;
    Collection c(o);
    const auto data = random_vectors(5400, 2, 4033);
    for (std::uint64_t i = 0; i < 5400; ++i) {
        Document d;
        d.vector = data[i];
        d.metadata.set("size", i < 5000 ? "large" : i < 5395 ? "medium" : "small");
        c.add(i, d);
    }
    CollectionQuery q;
    q.vector = data[1];
    CollectionSearchOptions so;
    so.ef = 400;
    const auto groups = c.search_groups(q, GroupBy{"size", 3, 100, 0}, so);
    CHECK(groups.size() == 3);
    for (const CollectionGroup& g : groups) {
        CollectionSearchOptions only = so;
        only.filter = Filter::eq("size", g.value.s);
        const auto want = c.search(q, 100, only);
        CHECK(g.hits.size() == (g.value.s == "small" ? 5u : 100u) && want.size() == g.hits.size());
        std::set<std::uint64_t> expected;
        for (const CollectionHit& h : want) expected.insert(h.id);
        std::size_t same = 0;
        for (const CollectionHit& h : g.hits) same += expected.count(h.id);
        CHECK(same * 10 >= want.size() * 9);  // both are searches of a graph
    }
}

TEST(collection, co29_a_document_changed_while_it_is_being_removed_stays) {
    // remove_where finds the documents under one lock and removes them under another: one
    // changed in between so that it matches no longer was removed all the same.
    CollectionOptions o;
    o.dim = 2;
    Collection c(o);
    Document stale, kept;
    stale.vector = kept.vector = {1.0f, 0.0f};
    stale.metadata.set("state", "stale");
    kept.metadata.set("state", "kept");
    for (std::uint64_t id = 10; id < 3000; ++id) c.add(id, kept);  // the search for matches takes a while
    std::size_t lost = 0, strangers = 0;
    for (int round = 0; round < 150; ++round) {
        c.upsert(1, stale);
        c.upsert(2, stale);
        std::atomic<bool> go{false};
        std::thread remover([&] {
            while (!go) std::this_thread::yield();
            c.remove_where(Filter::eq("state", "stale"));
        });
        go = true;
        for (volatile int wait = 0; wait < round * 200; ++wait) {}
        c.upsert(1, kept);
        remover.join();
        lost += c.contains(1) ? 0 : 1;
        strangers += c.contains(2) ? 1 : 0;
    }
    CHECK(lost == 0 && strangers == 0);
    CHECK(c.size() == 2991);
}

TEST(collection, co30_a_wrong_filter_is_refused_even_if_nothing_is_searched) {
    // An empty collection, k = 0 and a tenant without documents answered before the filter
    // was looked at: a misspelt field was reported only once there was a document.
    for (const bool tenants : {false, true}) {
        CollectionOptions o;
        o.dim = 2;
        o.schema = Schema::strict({{"year", FieldType::Int}, {"org", FieldType::Keyword}, {"price", FieldType::Float}});
        if (tenants) o.tenant_field = "org";
        Collection c(o);
        CollectionQuery q;
        q.vector = {1.0f, 0.0f};
        for (int documents = 0; documents < 2; ++documents) {
            if (documents) {
                Document d;
                d.vector = {1.0f, 0.0f};
                d.metadata.set("year", 2024);
                d.metadata.set("org", "a");
                c.add(1, d);
            }
            for (const std::size_t k : {std::size_t(0), std::size_t(3)})
                for (const char* org : {"a", "nobody"}) {
                    CollectionSearchOptions s;
                    if (tenants) s.tenant = org;
                    s.filter = Filter::eq("yaer", 2024);
                    CHECK_THROWS_AS(std::invalid_argument, c.search(q, k, s));
                    GroupBy g;
                    g.field = "year";
                    g.groups = k;
                    CHECK_THROWS_AS(std::invalid_argument, c.search_groups(q, g, s));
                    s.filter = Filter::eq("year", "text");
                    CHECK_THROWS_AS(std::invalid_argument, c.search(q, k, s));
                    CHECK_THROWS_AS(std::invalid_argument, c.search_groups(q, g, s));
                    s.filter = Filter::eq("year", 2024);
                    const std::size_t expected = k > 0 && documents && (!tenants || org == std::string("a")) ? 1 : 0;
                    CHECK(c.search(q, k, s).size() == expected && c.search_groups(q, g, s).size() == expected);
                    g.field = "yaer";
                    CHECK_THROWS_AS(std::invalid_argument, c.search_groups(q, g, s));
                    g.field = "price";  // not a field to group by
                    CHECK_THROWS_AS(std::invalid_argument, c.search_groups(q, g, s));
                }
        }
    }
    CollectionOptions o;  // a dynamic schema: a field nothing holds yet is no error
    o.dim = 2;
    Collection c(o);
    CollectionQuery q;
    q.vector = {1.0f, 0.0f};
    CollectionSearchOptions s;
    s.filter = Filter::eq("yaer", 2024);
    GroupBy g;
    g.field = "yaer";
    CHECK(c.search(q, 3, s).empty() && c.search_groups(q, g, s).empty());
}
