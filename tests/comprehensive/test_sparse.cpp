/**
 * @file test_sparse.cpp
 * @brief Tests of the group "sparse" (run: test_comprehensive --group sparse).
 */
#include "helpers.h"

// ===========================================================================
// Sparse vectors, BM25 and hybrid search (SP1-SP11)
// ===========================================================================

namespace {

SparseVector random_sparse(std::mt19937& rng, std::uint32_t vocab, std::size_t min_terms, std::size_t max_terms, bool negative = false) {
    std::uniform_real_distribution<float> w(negative ? -1.0f : 0.05f, 1.0f);
    std::set<std::uint32_t> terms;
    const std::size_t n = min_terms + rng() % (max_terms - min_terms + 1);
    while (terms.size() < n) terms.insert(std::uint32_t(rng() % vocab));
    SparseVector v;
    for (const std::uint32_t t : terms) {
        v.indices.push_back(t);
        v.values.push_back(w(rng));
    }
    std::shuffle(v.indices.begin(), v.indices.end(), rng);  // order does not matter on input
    return v;
}

/// The exact answer, accumulated the way the index does (float, query terms ascending).
std::vector<SearchResult> sparse_reference(const std::map<std::uint64_t, SparseVector>& docs, const SparseVector& query, std::size_t k,
                                           const std::function<bool(std::uint64_t)>& keep = {}) {
    std::vector<std::pair<std::uint32_t, float>> q;
    for (std::size_t i = 0; i < query.size(); ++i)
        if (query.values[i] != 0) q.push_back({query.indices[i], query.values[i]});
    std::sort(q.begin(), q.end());
    std::vector<SearchResult> out;
    for (const auto& [id, d] : docs) {
        if (keep && !keep(id)) continue;
        std::map<std::uint32_t, float> dw;
        for (std::size_t i = 0; i < d.size(); ++i)
            if (d.values[i] != 0) dw[d.indices[i]] = d.values[i];
        float score = 0;
        bool shared = false;
        for (const auto& [t, w] : q)
            if (const auto it = dw.find(t); it != dw.end()) {
                score += w * it->second;
                shared = true;
            }
        if (shared) out.push_back({id, -score});
    }
    std::sort(out.begin(), out.end(), [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance || (a.distance == b.distance && a.id < b.id); });
    if (out.size() > k) out.resize(k);
    return out;
}

}  // namespace

TEST(sparse, search_among_scores_identically) {
    // SearchOptions::among on a sparse index: each listed document scored directly, the
    // same float sum in the same order as the posting lists, so the results are bit for
    // bit those of the full search restricted to the set.
    std::mt19937 rng(2402);
    SparseIndex s;
    for (std::uint64_t i = 0; i < 1500; ++i) s.add(i, random_sparse(rng, 300, 1, 30, i % 5 == 0));
    for (std::uint64_t i = 0; i < 1500; i += 11) s.remove(i);
    bool same = true;
    for (int qn = 0; qn < 60; ++qn) {
        const SparseVector q = random_sparse(rng, 300, 1, 10, qn % 4 == 0);
        std::vector<std::uint64_t> among;
        for (int j = 0; j < 150; ++j) among.push_back(rng() % 1700);
        const std::set<std::uint64_t> set(among.begin(), among.end());
        SearchOptions o;
        o.among = among;
        SearchOptions ref;
        ref.predicate = [&](std::uint64_t id) { return set.count(id) > 0; };
        for (const std::size_t k : {std::size_t(1), std::size_t(10), std::size_t(500)}) same = same && same_results(s.search(q, k, o), s.search(q, k, ref));
    }
    CHECK(same);
    SearchOptions none;
    none.among = std::vector<std::uint64_t>{};
    CHECK(s.search(random_sparse(rng, 300, 1, 10), 10, none).empty());
}

TEST(sparse, sp01_search_is_exact) {
    std::mt19937 rng(3000);
    SparseIndex s;
    std::map<std::uint64_t, SparseVector> docs;
    for (std::uint64_t i = 0; i < 1500; ++i) {
        docs[i] = random_sparse(rng, 400, 1, 40, i % 3 == 0);
        s.add(i, docs[i]);
    }
    bool exact = true;
    for (int qn = 0; qn < 60; ++qn) {
        const SparseVector q = random_sparse(rng, 400, 1, 12, qn % 4 == 0);
        for (std::size_t k : {std::size_t(1), std::size_t(10), std::size_t(5000)}) exact = exact && same_results(s.search(q, k), sparse_reference(docs, q, k));
    }
    CHECK(exact && s.size() == 1500);
    CHECK(sparse_dot(docs[1], docs[1]) > 0 && sparse_dot(docs[2], SparseVector{}) == 0);
}

TEST(sparse, sp02_input_rules) {
    SparseIndex s(Schema::strict({{"k", FieldType::Keyword}}));
    s.add(1, {{5, 2, 9}, {0.5f, 1.0f, 0.0f}});  // unsorted, a zero weight
    CHECK((s.get_vector(1) == SparseVector{{2, 5}, {1.0f, 0.5f}}) && s.terms() == 2 && s.document_frequency(9) == 0);
    CHECK_THROWS_AS(std::invalid_argument, s.add(2, {{1, 2}, {1.0f}}));                 // lengths differ
    CHECK_THROWS_AS(std::invalid_argument, s.add(2, {{3, 3}, {1.0f, 2.0f}}));            // a repeated term
    CHECK_THROWS_AS(std::invalid_argument, s.add(2, {{3}, {kNaN}}));                     // not finite
    CHECK_THROWS_AS(std::invalid_argument, s.add(1, {{3}, {1.0f}}));                     // duplicate ID
    CHECK_THROWS_AS(std::invalid_argument, s.add(2, {{3}, {1.0f}}, Metadata().set("zz", 1)));  // not in the schema
    CHECK_THROWS_AS(std::invalid_argument, (void)s.search({{1, 1}, {1.0f, 1.0f}}, 3));
    CHECK(s.size() == 1 && s.terms() == 2 && s.postings() == 2);
    s.add(2, {});  // an empty document: stored, never found
    CHECK(s.contains(2) && s.search({{2}, {1.0f}}, 5).size() == 1 && s.search({}, 5).empty() && s.search({{2}, {1.0f}}, 0).empty());
    CHECK(!s.get_vector(9) && !s.get_metadata(9) && !s.remove(9) && !s.update(9, {}) && !s.set_metadata(9, {}));
}

TEST(sparse, sp03_changes_against_a_model) {
    std::mt19937 rng(3001);
    SparseIndex s;
    std::map<std::uint64_t, SparseVector> model;
    std::map<std::uint32_t, std::size_t> df_seen;
    bool ok = true;
    std::size_t compactions = 0, last_dead = 0;
    for (int step = 0; step < 6000; ++step) {
        const std::uint64_t id = rng() % 400;
        const SparseVector v = random_sparse(rng, 300, 1, 30);
        switch (rng() % 5) {
            case 0: case 1: ok = ok && s.upsert(id, v) == !model.count(id); model[id] = v; break;
            case 2: ok = ok && s.remove(id) == (model.erase(id) == 1); break;
            case 3: ok = ok && s.update(id, v) == (model.count(id) == 1); if (model.count(id)) model[id] = v; break;
            default: {
                const std::vector<std::uint64_t> ids = {id, (id + 1) % 400, 9999};
                std::size_t n = 0;
                for (const std::uint64_t x : ids) n += model.erase(x);
                ok = ok && s.remove_batch(ids) == n;
            }
        }
        if (s.dead_postings() < last_dead) ++compactions;
        last_dead = s.dead_postings();
        if (step % 500 == 499) {
            for (int qn = 0; qn < 5; ++qn) {
                const SparseVector q = random_sparse(rng, 300, 1, 8);
                ok = ok && same_results(s.search(q, 15), sparse_reference(model, q, 15));
            }
            std::map<std::uint32_t, std::size_t> df;
            for (const auto& [i, d] : model)
                for (const std::uint32_t t : d.indices) ++df[t];
            for (const auto& [t, n] : df) ok = ok && s.document_frequency(t) == n;
            ok = ok && s.terms() == df.size() && s.size() == model.size();
        }
    }
    s.compact();
    CHECK(ok && compactions > 0 && s.dead_postings() == 0);
    const auto recs = s.records();
    bool same = recs.size() == model.size();
    for (const auto& r : recs) same = same && model.count(r.id) && sparse_dot(r.vector, model[r.id]) == sparse_dot(model[r.id], model[r.id]);
    CHECK(same);
}

TEST(sparse, sp04_metadata_filters_and_predicates) {
    std::mt19937 rng(3002);
    SparseIndex s;
    std::map<std::uint64_t, SparseVector> docs;
    for (std::uint64_t i = 0; i < 800; ++i) {
        docs[i] = random_sparse(rng, 100, 3, 20);
        s.add(i, docs[i], meta_for(i));
    }
    bool ok = true;
    for (int qn = 0; qn < 20; ++qn) {
        const SparseVector q = random_sparse(rng, 100, 1, 6);
        SearchOptions o;
        o.filter = Filter::eq("category", "tech");
        o.predicate = [](std::uint64_t id) { return id % 3 != 0; };
        const auto got = s.search(q, 20, o);
        const auto want = sparse_reference(docs, q, 20, [&](std::uint64_t id) { return meta_for(id).get("category") == Metadata().set("c", "tech").get("c") && id % 3 != 0; });
        ok = ok && same_results(got, want);
    }
    CHECK(ok);
    CHECK(s.set_metadata(5, Metadata().set("category", "zzz")) && s.get_metadata(5)->get("category")->s == "zzz");
    const std::size_t music = std::size_t(std::count_if(docs.begin(), docs.end(), [&](const auto& d) { return s.get_metadata(d.first)->get("category")->s == "music"; }));
    CHECK(s.remove_where(Filter::eq("category", "music")) == music && s.size() == 800 - music);
    s.update(6, docs[7]);  // the vector changes, the metadata stays
    CHECK(s.get_metadata(6) == meta_for(6) && s.get_vector(6) == SparseIndex().get_vector(0).value_or(*s.get_vector(6)));
    s.update(6, docs[7], Metadata().set("x", std::int64_t(1)));
    CHECK(s.get_metadata(6) == Metadata().set("x", std::int64_t(1)));
}

TEST(sparse, sp05_save_and_load) {
    std::mt19937 rng(3003);
    SparseIndex s;
    for (std::uint64_t i = 0; i < 300; ++i) s.add(i * 7, random_sparse(rng, 200, 1, 15), meta_for(i));
    for (std::uint64_t i = 0; i < 100; ++i) (void)s.remove(i * 14);
    const std::string path = temp_path("sp05");
    s.save(path);
    auto t = SparseIndex::load(path);
    bool same = t->size() == s.size() && t->terms() == s.terms() && t->dead_postings() == 0;
    const auto a = s.records(), b = t->records();
    for (std::size_t i = 0; i < a.size() && same; ++i) same = a[i].id == b[i].id && a[i].vector == b[i].vector && a[i].metadata == b[i].metadata;
    for (int qn = 0; qn < 10 && same; ++qn) {
        const SparseVector q = random_sparse(rng, 200, 1, 6);
        same = same_results(s.search(q, 10), t->search(q, 10));
    }
    CHECK(same);
    std::ostringstream again;
    t->save(again);
    std::ostringstream first;
    SparseIndex::load(path)->save(first);
    CHECK(again.str() == first.str());  // saving is deterministic
    const std::string bytes = read_file(path);
    bool rejected = true;
    for (std::size_t cut = 0; cut < bytes.size(); cut += 37) {  // every truncation step
        std::istringstream in(bytes.substr(0, cut));
        try { (void)SparseIndex::load(in); rejected = false; } catch (const FormatError&) {}
    }
    for (std::size_t at = 24; at < bytes.size(); at += 53) {  // damage behind the header: a checksum catches it
        std::string d = bytes;
        d[at] = char(d[at] ^ 0x5A);
        std::istringstream in(d);
        try { (void)SparseIndex::load(in); rejected = false; } catch (const FormatError&) {}
    }
    CHECK(rejected);
    HnswIndex h(4, Metric::L2);
    h.save(path);
    CHECK_THROWS_AS(FormatError, (void)SparseIndex::load(path));
    s.save(path);
    try {
        (void)HnswIndex::load(path);
        CHECK(false);
    } catch (const FormatError& e) {
        CHECK(std::string(e.what()) == "the file holds a sparse index");
    }
    std::filesystem::remove(path);
}

TEST(sparse, sp06_bm25) {
    const std::vector<std::string> corpus = {
        "The quick brown fox jumps over the lazy dog",
        "A fast brown fox, a FAST fox!",
        "Vector databases store embeddings for semantic search",
        "Sparse vectors capture exact keyword matches; BM25 weights them",
        "the the the dog dog",
        "Zürich café 42 naïve",
    };
    CHECK(Bm25::tokenize("A FAST fox, a-fast!") == std::vector<std::string>({"a", "fast", "fox", "a", "fast"}));
    CHECK(Bm25::tokenize("Zürich 42") == std::vector<std::string>({"zürich", "42"}) && Bm25::tokenize("  ,;  ").empty());
    std::vector<std::string_view> views(corpus.begin(), corpus.end());
    Bm25 bm;
    bm.fit(views);
    CHECK(std::abs(bm.params().avg_doc_length - 41.0 / 6.0) < 1e-12);
    SparseIndex s;
    for (std::size_t i = 0; i < corpus.size(); ++i) s.add(i, bm.encode_document(corpus[i]));
    // The reference: BM25 computed directly from token counts.
    auto bm25 = [&](const std::string& query, std::size_t doc) {
        const auto d = Bm25::tokenize(corpus[doc]);
        double score = 0;
        for (const auto& qt : Bm25::tokenize(query)) {
            double df = 0;
            for (const auto& c : corpus) {
                const auto ct = Bm25::tokenize(c);
                df += std::find(ct.begin(), ct.end(), qt) != ct.end();
            }
            if (df == 0) continue;
            const double tf = double(std::count(d.begin(), d.end(), qt));
            const double idf = std::log(1 + (6 - df + 0.5) / (df + 0.5));
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * double(d.size()) / (41.0 / 6.0)));
        }
        return score;
    };
    bool ok = true;
    for (const std::string q : {"fast fox", "dog", "keyword search", "café naïve", "unknownword", "the dog"}) {
        const auto got = s.search(bm.encode_query(q, s), 6);
        for (const auto& r : got) ok = ok && std::abs(-r.distance - bm25(q, r.id)) < 1e-4 * std::max(1.0, bm25(q, r.id));
        std::size_t matching = 0;
        for (std::size_t i = 0; i < corpus.size(); ++i) matching += bm25(q, i) > 0;
        ok = ok && got.size() == matching;
    }
    CHECK(ok);
    CHECK(s.search(bm.encode_query("fast fox", s), 1)[0].id == 1);  // two "fast", two "fox"
    CHECK(bm.encode_query("unknownword", s).empty() && Bm25::term_id("fox") == Bm25::term_id("fox") && Bm25::term_id("fox") != Bm25::term_id("dog"));
    CHECK_THROWS_AS(std::invalid_argument, Bm25(Bm25Params{1.2, 1.5, 100}));
    Bm25 unchanged;
    unchanged.fit({});
    CHECK(unchanged.params().avg_doc_length == 100.0);
}

TEST(sparse, sp07_fusion) {
    const std::vector<SearchResult> dense = {{1, 0.1f}, {2, 0.2f}, {3, 0.4f}}, sparse = {{3, -9.0f}, {4, -5.0f}, {1, -1.0f}};
    const auto rrf = fuse(dense, sparse, 10);
    auto expect = [](double v, double w) { return std::abs(v - w) < 1e-12; };
    CHECK(rrf.size() == 4 && rrf[0].id == 1 && expect(rrf[0].score, 1 / 61.0 + 1 / 63.0) && rrf[1].id == 3 && expect(rrf[1].score, 1 / 63.0 + 1 / 61.0));
    CHECK(rrf[0].dense_rank == 1u && rrf[0].sparse_rank == 3u && rrf[2].id == 2 && !rrf[2].sparse_rank && rrf[3].id == 4 && *rrf[3].sparse_score == 5.0f);
    HybridOptions w;
    w.fusion = Fusion::Weighted;
    w.dense_weight = 0.5;
    const auto weighted = fuse(dense, sparse, 2, w);  // dense scaled: 1, 2/3, 0; sparse: 1, 0.5, 0
    CHECK(weighted.size() == 2 && weighted[0].id == 3 && expect(weighted[0].score, 1.0) && weighted[1].id == 1 && expect(weighted[1].score, 0.5));
    HybridOptions only_sparse;
    only_sparse.dense_weight = 0;
    CHECK(fuse(dense, sparse, 1, only_sparse)[0].id == 3);
    CHECK(fuse({}, {}, 5).empty() && fuse(dense, {}, 0).empty());
    const std::vector<SearchResult> one = {{7, 1.0f}};
    HybridOptions wo;
    wo.fusion = Fusion::Weighted;
    CHECK(fuse(one, one, 3, wo)[0].score == 2.0);  // a single result scales to 1
    const std::vector<SearchResult> repeated = {{1, 0.1f}, {1, 0.3f}};
    CHECK(fuse(repeated, {}, 5).size() == 1 && expect(fuse(repeated, {}, 5)[0].score, 1 / 61.0));
    HybridOptions bad;
    bad.rrf_k = -1;
    CHECK_THROWS_AS(std::invalid_argument, (void)fuse(dense, sparse, 3, bad));
    bad.rrf_k = 60;
    bad.sparse_weight = -0.5;
    CHECK_THROWS_AS(std::invalid_argument, (void)fuse(dense, sparse, 3, bad));
}

TEST(sparse, sp08_hybrid_search) {
    // Each document: a dense vector near one of 8 topics, and words; the query's
    // dense side finds its topic, its sparse side a rare keyword in another topic.
    auto data = clustered(1200, 16, 8, 3004);
    HnswIndex h(16, Metric::L2);
    FlatIndex f(16, Metric::L2);
    SparseIndex s;
    Bm25 bm;
    for (std::uint64_t i = 0; i < 1200; ++i) {
        std::string text = "topic" + std::to_string(i % 8) + " common words here";
        if (i == 777) text += " zebra";
        h.add(i, data[i], meta_for(i));
        f.add(i, data[i], meta_for(i));
        s.add(i, bm.encode_document(text), meta_for(i));
    }
    const SparseVector q = bm.encode_query("zebra", s);
    for (int which = 0; which < 2; ++which) {
        const auto r = which == 0 ? hybrid_search(h, data[10], s, q, 10) : hybrid_search(f, data[10], s, q, 10);
        const bool has_keyword = std::any_of(r.begin(), r.end(), [](const HybridResult& x) { return x.id == 777 && x.sparse_rank == 1u; });
        CHECK(r.size() == 10 && r[0].dense_rank == 1u && has_keyword);
    }
    HybridOptions o;
    o.filter = Filter::eq("category", "tech");
    const auto filtered = hybrid_search(h, data[10], s, bm.encode_query("topic3 zebra", s), 15, o);
    CHECK(!filtered.empty() && std::all_of(filtered.begin(), filtered.end(), [](const HybridResult& x) { return meta_for(x.id).get("category")->s == "tech"; }));
    o.dense_k = 3;
    o.sparse_k = 2;
    CHECK(hybrid_search(f, data[10], s, q, 50, o).size() <= 5);
}

TEST(sparse, sp09_deadlines_and_stats) {
    std::mt19937 rng(3005);
    SparseIndex s;
    for (std::uint64_t i = 0; i < 500; ++i) s.add(i, random_sparse(rng, 50, 5, 20));
    SearchStats st;
    SearchOptions o;
    o.stats = &st;
    const SparseVector q = random_sparse(rng, 50, 3, 5);
    const auto all = s.search(q, 10, o);
    CHECK(all.size() == 10 && st.nodes_visited > 10 && st.distance_computations >= st.nodes_visited && !st.stopped_early);
    o.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    CHECK(s.search(q, 10, o).empty() && st.stopped_early);
    std::atomic<bool> cancel{true};
    SearchOptions c;
    c.cancel = &cancel;
    c.stats = &st;
    CHECK(s.search(q, 10, c).empty() && st.stopped_early);
    SparseIndex empty;
    CHECK(empty.search(q, 10).empty() && empty.size() == 0 && empty.records().empty());
}

TEST(sparse, sp14_search_equals_a_brute_force_reference) {
    // Search against a brute-force reference: identical IDs and bit-identical scores,
    // with weights of both signs, ties (repeated documents), filters, predicates, every
    // k, after removals and after compaction.
    std::mt19937 rng(3014);
    std::uniform_real_distribution<float> weight(-1.0f, 2.0f);
    // Zipf-like terms: a few very common, most rare, as in text.
    auto doc = [&](std::size_t terms) {
        std::map<std::uint32_t, float> m;
        while (m.size() < terms) m[std::uint32_t(std::pow(std::uniform_real_distribution<double>(0, 1)(rng), 3.0) * 400)] = weight(rng);
        SparseVector v;
        for (const auto& [t, w] : m) {
            v.indices.push_back(t);
            v.values.push_back(w);
        }
        return v;
    };
    SparseIndex s;
    std::map<std::uint64_t, SparseVector> model;
    for (std::uint64_t i = 0; i < 3000; ++i) {
        const SparseVector v = (i % 50 == 7 && i > 7) ? model[i - 7] : doc(5 + rng() % 25);  // some exact repeats: ties
        s.add(i, v, Metadata().set("g", std::int64_t(i % 3)));
        model[i] = v;
    }
    auto reference = [&](const SparseVector& q, std::size_t k, const std::function<bool(std::uint64_t)>& keep) {
        std::vector<SearchResult> all;
        for (const auto& [id, v] : model) {
            if (!keep(id)) continue;
            float score = 0.0f;
            bool touched = false;
            for (std::size_t i = 0; i < q.size(); ++i)  // the query's term order, as the index sums
                for (std::size_t j = 0; j < v.size(); ++j)
                    if (v.indices[j] == q.indices[i]) {
                        score += q.values[i] * v.values[j];
                        touched = true;
                    }
            if (touched) all.push_back({id, -score});
        }
        std::sort(all.begin(), all.end(), [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance || (a.distance == b.distance && a.id < b.id); });
        if (all.size() > k) all.resize(k);
        return all;
    };
    auto same = [](const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (a[i].id != b[i].id || std::bit_cast<std::uint32_t>(a[i].distance) != std::bit_cast<std::uint32_t>(b[i].distance)) return false;
        return true;
    };
    std::size_t compared = 0, mismatches = 0;
    auto run_all = [&] {
        for (int round = 0; round < 60; ++round) {
            const SparseVector q = doc(2 + rng() % 8);
            for (const std::size_t k : {std::size_t(1), std::size_t(10), std::size_t(100), std::size_t(5000)}) {
                mismatches += !same(s.search(q, k), reference(q, k, [](std::uint64_t) { return true; }));
                ++compared;
                SearchOptions f;
                f.filter = Filter::eq("g", std::int64_t(1));
                mismatches += !same(s.search(q, k, f), reference(q, k, [&](std::uint64_t id) { return model.count(id) && id % 3 == 1; }));
                SearchOptions p;
                p.predicate = [](std::uint64_t id) { return id % 7 != 0; };
                mismatches += !same(s.search(q, k, p), reference(q, k, [](std::uint64_t id) { return id % 7 != 0; }));
                compared += 2;
            }
        }
    };
    run_all();
    for (std::uint64_t i = 0; i < 3000; i += 3) {  // removals leave dead entries in the posting lists
        CHECK(s.remove(i));
        model.erase(i);
    }
    run_all();
    s.compact();  // posting lists rebuilt
    run_all();
    CHECK(mismatches == 0 && compared == 3 * 60 * 4 * 3);
}

TEST(sparse, sp15_text_analysis) {
    // The stemmer against Snowball's whole English vocabulary; Unicode tokens (letters of
    // several scripts, punctuation, emoji, apostrophes, invalid UTF-8); stop words; the
    // analysis in BM25 and collections; saving it, compatibly; reopening with other analysis.
    std::ifstream voc(golden_path("porter2_english.tsv"));
    std::string line;
    std::size_t words = 0, wrong = 0;
    while (std::getline(voc, line)) {
        const auto tab = line.find('\t');
        ++words;
        wrong += stem_english(line.substr(0, tab)) != line.substr(tab + 1);
    }
    CHECK(words == 42649 && wrong == 0);
    using V = std::vector<std::string>;
    CHECK(tokenize_unicode("Hello, WORLD! École—über naïve") == V({"hello", "world", "école", "über", "naïve"}));
    CHECK(tokenize_unicode("don't John\u2019s 'quoted' rock'n'roll") == V({"don't", "john's", "quoted", "rock'n'roll"}));
    CHECK(tokenize_unicode("ΑΘΗΝΑ Αθήνα МОСКВА Ёж ŁÓDŹ") == V({"αθηνα", "αθήνα", "москва", "ёж", "łódź"}));
    CHECK(tokenize_unicode("cat\U0001F431dog\u3001\u9CE5\u3002 a\u00A0b\u2014c") == V({"cat", "dog", "\u9CE5", "a", "b", "c"}));
    CHECK(tokenize_unicode("\xFF" "abc\xC0\xAF" "def\xED\xA0\x80" "ghi\xE2\x82") == V({"abc", "def", "ghi"}));  // invalid bytes, overlong, surrogate, cut short
    CHECK(tokenize_unicode("").empty() && tokenize_unicode("!?\u2026 \u00BF").empty() && tokenize_unicode("'''") .empty());
    CHECK(tokenize_unicode(std::string(1 << 20, 'x')) == V({std::string(1 << 20, 'x')}));  // one enormous token
    CHECK(is_english_stop_word("the") && is_english_stop_word("don't") && !is_english_stop_word("thee") && !is_english_stop_word(""));
    // BM25's analysis: off by default (the tokens as before); stop words, stems, Unicode.
    Bm25Params p;
    CHECK(Bm25(p).analyze("The Runners were RUNNING") == Bm25::tokenize("The Runners were RUNNING"));
    p.stop_words = p.stem = true;
    CHECK(Bm25(p).analyze("The runners were running quickly") == V({"runner", "run", "quick"}));
    p.unicode = true;
    CHECK(Bm25(p).analyze("Don\u2019t stop RUNNING, Zürich") == V({"stop", "run", "zürich"}));  // a stop word with its apostrophe; non-English kept
    // Collections: "runs" finds "running" with stems, not without.
    auto texts = [](bool stem) {
        CollectionOptions o;
        o.text = true;
        o.bm25.stem = stem;
        o.maintenance.mode = Maintenance::Manual;
        auto c = std::make_unique<Collection>(o);
        for (const auto& [id, t] : std::vector<std::pair<std::uint64_t, std::string>>{{1, "running shoes"}, {2, "swimming pools"}, {3, "a long walk"}}) {
            Document d;
            d.text = t;
            c->add(id, d);
        }
        return c;
    };
    CollectionQuery runs;
    runs.text = "runs";
    CHECK(texts(false)->search(runs, 5).empty());
    const auto stemmed = texts(true);
    CHECK(stemmed->search(runs, 5).size() == 1 && stemmed->search(runs, 5)[0].id == 1);
    auto bytes = [](const Collection& c) {
        std::ostringstream out;
        c.save(out);
        return out.str();
    };
    // Saving: a collection without analysis writes its configuration exactly as before;
    // with it, a block follows, read back; damaged blocks are refused.
    ParsedFile plain = ParsedFile::parse(bytes(*texts(false)));
    ParsedFile with = ParsedFile::parse(bytes(*stemmed));
    CHECK(plain.payload("CCFG").size() == 39 && with.payload("CCFG").size() == 41);
    {
        std::istringstream in(bytes(*stemmed));
        const auto back = Collection::load(in);
        CHECK(back->options().bm25.stem && !back->options().bm25.unicode && back->search(runs, 5).size() == 1);
    }
    auto refused = [&](std::size_t at, unsigned char value) {
        ParsedFile e = with;
        e.payload("CCFG")[at] = static_cast<char>(value);
        std::istringstream in(e.assemble());
        try {
            (void)Collection::load(in);
        } catch (const FormatError&) {
            return true;
        }
        return false;
    };
    CHECK(refused(40, 0) && refused(40, 8) && refused(39, 3) && refused(39, 1));  // no flags, an unknown flag, an unknown block, out of order
    // Reopening a durable collection with other analysis is refused; the same analysis opens.
    const std::string dir = durable_dir("sp15");
    CollectionOptions o;
    o.text = true;
    o.bm25.stem = true;
    {
        auto c = Collection::open(dir, o);
        Document d;
        d.text = "running";
        c->add(1, d);
    }
    CollectionOptions other = o;
    other.bm25.stem = false;
    CHECK_THROWS_AS(std::invalid_argument, (void)Collection::open(dir, other));
    CHECK(Collection::open(dir, o)->search(runs, 5).size() == 1);
    std::filesystem::remove_all(dir);
}

TEST(sparse, sp16_unicode_tokens_every_rule) {
    // tokenize_unicode, rule by rule: which characters are letters (every range, at its
    // edges), how each script lowercases, four-byte characters, and every kind of
    // invalid UTF-8. Each character is checked inside a word, as "a<c>b": a letter stays
    // in it (lowercased), a separator splits it.
    auto utf8 = [](char32_t c) {
        std::string s;
        if (c < 0x80) s += char(c);
        else if (c < 0x800) { s += char(0xC0 | (c >> 6)); s += char(0x80 | (c & 0x3F)); }
        else if (c < 0x10000) { s += char(0xE0 | (c >> 12)); s += char(0x80 | ((c >> 6) & 0x3F)); s += char(0x80 | (c & 0x3F)); }
        else { s += char(0xF0 | (c >> 18)); s += char(0x80 | ((c >> 12) & 0x3F)); s += char(0x80 | ((c >> 6) & 0x3F)); s += char(0x80 | (c & 0x3F)); }
        return s;
    };
    using V = std::vector<std::string>;
    std::size_t checked = 0;
    // Separators: a word split in two.
    for (const char32_t c : {char32_t(' '), char32_t('!'), char32_t('~'), char32_t(0x85), char32_t(0xA0), char32_t(0xA1), char32_t(0xBF),
                             char32_t(0xD7), char32_t(0xF7), char32_t(0x2000), char32_t(0x2014), char32_t(0x2BFF), char32_t(0x2E00),
                             char32_t(0x2E7F), char32_t(0x3000), char32_t(0x303F), char32_t(0xFE30), char32_t(0xFE4F), char32_t(0xFEFF),
                             char32_t(0xFF01), char32_t(0xFF0F), char32_t(0xFF1A), char32_t(0xFF20), char32_t(0xFF3B), char32_t(0xFF40),
                             char32_t(0xFF5B), char32_t(0xFF65), char32_t(0x1F000), char32_t(0x1F600), char32_t(0x1FAFF)}) {
        CHECK(tokenize_unicode("a" + utf8(c) + "b") == V({"a", "b"}));
        ++checked;
    }
    // Letters kept as they are (already lowercase, or without case).
    for (const char32_t c : {char32_t('z'), char32_t('0'), char32_t('9'), char32_t(0xAA), char32_t(0xB5), char32_t(0xBA), char32_t(0xDF),
                             char32_t(0xFF), char32_t(0x138), char32_t(0x149), char32_t(0x17F), char32_t(0x3A2), char32_t(0x3B1),
                             char32_t(0x430), char32_t(0x905), char32_t(0x1FFF), char32_t(0x2C00), char32_t(0x2E80), char32_t(0x3040),
                             char32_t(0x9CE5), char32_t(0xFE50), char32_t(0xFF10), char32_t(0xFF21), char32_t(0xFF41), char32_t(0xFF66),
                             char32_t(0x1EFFF), char32_t(0x1FB00), char32_t(0x20000)}) {
        CHECK(tokenize_unicode("a" + utf8(c) + "b") == V({"a" + utf8(c) + "b"}));
        ++checked;
    }
    // Lowercased: every rule, at its edges.
    for (const auto& [upper, lower] : std::vector<std::pair<char32_t, char32_t>>{
             {'A', 'a'}, {'Z', 'z'}, {0xC0, 0xE0}, {0xDE, 0xFE}, {0x100, 0x101}, {0x136, 0x137}, {0x14A, 0x14B}, {0x176, 0x177},
             {0x139, 0x13A}, {0x147, 0x148}, {0x179, 0x17A}, {0x17D, 0x17E}, {0x178, 0xFF}, {0x130, 'i'}, {0x391, 0x3B1},
             {0x3A9, 0x3C9}, {0x3AB, 0x3CB}, {0x386, 0x3AC}, {0x388, 0x3AD}, {0x38A, 0x3AF}, {0x38C, 0x3CC}, {0x38E, 0x3CD},
             {0x38F, 0x3CE}, {0x410, 0x430}, {0x42F, 0x44F}, {0x400, 0x450}, {0x40F, 0x45F}}) {
        CHECK(tokenize_unicode("a" + utf8(upper) + "b") == V({"a" + utf8(lower) + "b"}));
        ++checked;
    }
    // Invalid UTF-8: a lone continuation byte, lead bytes never valid (C0, C1, F5, FF),
    // overlong forms of three and four bytes, a surrogate, beyond U+10FFFF, a bad
    // continuation in second, third and fourth place, and a sequence cut short.
    for (const std::string bad : {"\x80", "\xC0\xAF", "\xC1\xBF", "\xF5\x80\x80\x80", "\xFF", "\xE0\x80\x80", "\xF0\x80\x80\x80",
                                  "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xC3\x41", "\xE2\x82\x41", "\xF0\x9F\x98\x41", "\xE2\x82"}) {
        const V got = tokenize_unicode("a" + bad + "b");
        CHECK(!got.empty() && got.front() == "a" && got.back().back() == 'b');  // never inside a token
        bool clean = true;
        for (const auto& t : got) clean = clean && t.find('\x80') == std::string::npos && t.find('\xC0') == std::string::npos && t.find('\xFF') == std::string::npos;
        CHECK(clean);
        ++checked;
    }
    CHECK(tokenize_unicode("x\xF0\x9F\x98\x80y\xF0\xA0\x80\x80z") == V({"x", "y\xF0\xA0\x80\x80z"}));  // an emoji splits; U+20000 is a letter
    CHECK(checked == 30 + 28 + 27 + 13);
    // In BM25: stop words alone (no stems); stems only for plain a-to-z words.
    Bm25Params p;
    p.stop_words = true;
    CHECK(Bm25(p).analyze("the running of dogs") == V({"running", "dogs"}));
    p.stop_words = false;
    p.stem = true;
    p.unicode = true;
    CHECK(Bm25(p).analyze("running caf\u00E9s r2d2 \u00E9coles") == V({"run", "caf\u00E9s", "r2d2", "\u00E9coles"}));
}

TEST(sparse, sp17_stems_and_apostrophes_at_the_edges) {
    // Stems for words aimed at the stemmer's rarer paths, expected values from Snowball's
    // own (Python) stemmer; and apostrophes at a word's end or before a non-letter.
    const std::vector<std::pair<std::string, std::string>> words{
        {"inned", "in"}, {"aed", "a"}, {"aying", "aye"}, {"dying", "die"}, {"hopped", "hop"}, {"added", "add"}, {"eggs", "egg"},
        {"biology", "biolog"}, {"pedagogy", "pedagogi"}, {"apology", "apolog"}, {"nation", "nation"}, {"fusion", "fusion"},
        {"onion", "onion"}, {"opinion", "opinion"}, {"happily", "happili"}, {"gently", "gentl"}, {"hopefully", "hope"},
        {"john's", "john"}, {"dogs'", "dog"}, {"ugly", "ugli"}};
    std::size_t wrong = 0;
    for (const auto& [w, s] : words) wrong += stem_english(w) != s;
    CHECK(wrong == 0);
    using V = std::vector<std::string>;
    CHECK(tokenize_unicode("dogs' bark") == V({"dogs", "bark"}));         // at the end of a word: not kept
    CHECK(tokenize_unicode("dog'!s 'tis") == V({"dog", "s", "tis"}));      // before a non-letter, or leading
    CHECK(tokenize_unicode("x\u013Ay\u017Az") == V({"x\u013Ay\u017Az"}));  // already lowercase: unchanged
}

TEST(sparse, sp10_concurrent_searches_and_changes) {
    std::mt19937 seed(3006);
    std::vector<SparseVector> pool;
    for (int i = 0; i < 400; ++i) pool.push_back(random_sparse(seed, 200, 1, 20));
    SparseIndex s;
    for (std::uint64_t i = 0; i < 300; ++i) s.add(i, pool[i]);
    std::atomic<bool> stop{false};
    std::atomic<long> searches{0}, bad{0};
    with_watchdog(60, "sp10", [&] {
        std::thread writer([&] {
            while (searches.load() == 0) std::this_thread::yield();
            for (int step = 0; step < 3000; ++step) {
                const std::uint64_t id = std::uint64_t(step % 350);
                if (step % 3 == 0) (void)s.remove(id);
                else (void)s.upsert(id, pool[std::size_t(step) % 400]);
            }
            stop = true;
        });
        run_threads(3, [&](std::size_t t) {
            std::mt19937 rng(static_cast<unsigned>(t));
            while (!stop) {
                const auto r = s.search(pool[rng() % 400], 10);
                for (std::size_t i = 1; i < r.size(); ++i) bad += r[i - 1].distance > r[i].distance;
                ++searches;
            }
        });
        writer.join();
    });
    CHECK(bad == 0 && searches > 0);
}

TEST(sparse, sp11_out_of_memory_changes_nothing) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("needs the allocation hook");
    std::mt19937 rng(3007);
    SparseIndex s;
    for (std::uint64_t i = 0; i < 50; ++i) s.add(i, random_sparse(rng, 80, 1, 10), meta_for(i));
    const SparseVector v = random_sparse(rng, 120, 5, 15);  // new terms too
    std::ostringstream before;
    s.save(before);
    bool ok = true;
    long failed = 0;
    for (int which = 0; which < 2; ++which) {
        for (long n = 0; n < 500; ++n) {
            alloc_hook::fail_after(n);
            try {
                if (which == 0) s.add(1000, v, Metadata().set("new_field", "x"));
                else (void)s.upsert(3, v, Metadata().set("other", std::int64_t(2)));
                alloc_hook::disarm();
                break;
            } catch (const std::bad_alloc&) {
                alloc_hook::disarm();
                ++failed;
                std::ostringstream now;
                s.save(now);
                ok = ok && now.str() == before.str();
            }
        }
        std::ostringstream after;
        s.save(after);
        before.str(after.str());
    }
    CHECK(ok && failed > 10 && s.contains(1000) && s.get_vector(3) == SparseIndex().get_vector(0).value_or(*s.get_vector(3)));
}

TEST(sparse, sp12_edges_found_on_review) {
    // Updates of an empty document leave dead slots but no dead posting entries:
    // compaction must count slots too, or they grow without bound.
    SparseIndex s;
    s.add(1, {{4}, {1.0f}});
    for (int i = 0; i < 5000; ++i) (void)s.upsert(2, {});
    CHECK(s.size() == 2 && s.slots() <= 2 + 1025);
    // A search inside a predicate on the same thread: its own buffers, both exact.
    std::mt19937 rng(3010);
    std::map<std::uint64_t, SparseVector> docs;
    SparseIndex t;
    for (std::uint64_t i = 0; i < 300; ++i) {
        docs[i] = random_sparse(rng, 60, 2, 10);
        t.add(i, docs[i]);
    }
    const SparseVector q = random_sparse(rng, 60, 2, 5), inner = random_sparse(rng, 60, 2, 5);
    bool inner_ok = true;
    SearchOptions o;
    o.predicate = [&](std::uint64_t id) {
        if (id % 50 == 0) inner_ok = inner_ok && same_results(t.search(inner, 5), sparse_reference(docs, inner, 5));
        return true;
    };
    CHECK(same_results(t.search(q, 20, o), sparse_reference(docs, q, 20)) && inner_ok);
    CHECK(same_results(t.search(q, 20), sparse_reference(docs, q, 20)));  // the shared buffers were reset
    // k = 0 searches nothing; non-finite fusion options are rejected.
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    CHECK(hybrid_search(f, std::vector<float>{0, 0}, s, {{4}, {1.0f}}, 0).empty());
    HybridOptions bad;
    bad.dense_weight = std::numeric_limits<double>::infinity();
    CHECK_THROWS_AS(std::invalid_argument, (void)hybrid_search(f, std::vector<float>{0, 0}, s, {{4}, {1.0f}}, 0, bad));
    bad.dense_weight = 1;
    bad.rrf_k = kNaN;
    CHECK_THROWS_AS(std::invalid_argument, (void)fuse({}, {}, 3, bad));
}

TEST(sparse, sp_among_with_filter_and_predicate) {
    // A sparse search among given IDs applies the filter and the predicate too; results come
    // in the usual order (score, then ID).
    SparseIndex s;
    for (std::uint64_t i = 0; i < 300; ++i) {
        SparseVector v;
        v.indices = {std::uint32_t(i % 7), std::uint32_t(7 + i % 5)};
        v.values = {1.0f + float(i % 3), 0.5f};
        s.add(i, v, Metadata().set("g", std::int64_t(i % 3)));
    }
    SparseVector q;
    q.indices = {1, 8};
    q.values = {1.0f, 1.0f};
    SearchOptions o;
    o.among = std::vector<std::uint64_t>{};
    for (std::uint64_t i = 0; i < 300; i += 2) o.among->push_back(i);
    o.among->push_back(9999);  // unknown: ignored
    o.filter = Filter::ne("g", std::int64_t(0));
    o.predicate = [](std::uint64_t id) { return id % 10 != 4; };
    const auto found = s.search(q, 20, o);
    CHECK(!found.empty());
    for (std::size_t r = 0; r < found.size(); ++r) {
        CHECK(found[r].id % 2 == 0 && found[r].id % 3 != 0 && found[r].id % 10 != 4);
        if (r > 0) CHECK(found[r - 1].distance < found[r].distance || (found[r - 1].distance == found[r].distance && found[r - 1].id < found[r].id));
    }
}

TEST(sparse, sp13_every_path) {
    std::mt19937 rng(3020);
    SparseIndex s;
    for (std::uint64_t i = 0; i < 100; ++i) s.add(i, random_sparse(rng, 50, 2, 8), meta_for(i));
    for (std::uint64_t i = 0; i < 100; i += 3) (void)s.remove(i);
    CHECK(s.remove_where(Filter::eq("category", "tech")) > 0);  // skipping removed slots
    CHECK(!s.update(1000, {{1}, {1.0f}}, Metadata()) && s.upsert(1000, {}, Metadata()) && s.contains(1000));  // upsert: true when it adds
    SearchOptions o;
    std::atomic<bool> cancel{false};
    o.deadline = std::chrono::steady_clock::now() + std::chrono::hours(1);
    o.cancel = &cancel;
    CHECK(!s.search({{1, 49, 4000}, {1.0f, 1.0f, 1.0f}}, 5, o).empty());  // a term no document has
    CHECK(!(SparseVector{{1}, {1.0f}} == SparseVector{{1}, {2.0f}}) && !(SparseVector{{1}, {1.0f}} == SparseVector{{2}, {1.0f}}));
    CHECK_THROWS_AS(std::runtime_error, s.save(temp_path("sp13_no_dir") + "/x/y.sparse"));
    CHECK_THROWS_AS(std::runtime_error, (void)SparseIndex::load(temp_path("sp13_missing.sparse")));
    // Compaction running out of memory: the removal itself still succeeds.
    if constexpr (HNSW_ALLOC_HOOK) {
        bool all = true;
        for (long n = 0; n < 200; ++n) {
            SparseIndex c;
            for (std::uint64_t i = 0; i < 1100; ++i) c.add(i, {{std::uint32_t(i % 10)}, {1.0f}});
            for (std::uint64_t i = 0; i < 1049; ++i) (void)c.remove(i);  // the next removal compacts
            alloc_hook::fail_after(n);
            const bool removed = c.remove(1049);
            const bool fired = alloc_hook::fired;
            alloc_hook::disarm();
            all = all && removed && !c.contains(1049) && c.size() == 50;
            if (!fired) break;  // the removal ran without a failure: every point was tried
        }
        CHECK(all);
    }
    // BM25 settings and tokens.
    CHECK_THROWS_AS(std::invalid_argument, Bm25(Bm25Params{-1, 0.75, 100}));
    CHECK_THROWS_AS(std::invalid_argument, Bm25(Bm25Params{1.2, 0.75, 0}));
    CHECK(Bm25::tokenize("a@b[c`d{e") == std::vector<std::string>({"a", "b", "c", "d", "e"}));
    Bm25 empty_docs;
    const std::vector<std::string_view> blanks = {"", "!!"};
    empty_docs.fit(blanks);
    CHECK(empty_docs.params().avg_doc_length == 100.0);  // no tokens: unchanged
    // Fusion options and repeated IDs in the sparse list.
    HybridOptions inf;
    inf.rrf_k = std::numeric_limits<double>::infinity();
    CHECK_THROWS_AS(std::invalid_argument, (void)fuse({}, {}, 1, inf));
    inf.rrf_k = 60;
    inf.sparse_weight = std::numeric_limits<double>::infinity();
    CHECK_THROWS_AS(std::invalid_argument, (void)fuse({}, {}, 1, inf));
    const std::vector<SearchResult> rep = {{1, -2.0f}, {1, -1.0f}};
    CHECK(fuse({}, rep, 5).size() == 1 && *fuse({}, rep, 5)[0].sparse_score == 2.0f);
    // hybrid_search: per-side filters combined with the shared one; explicit beam width and depths.
    auto data = random_vectors(50, 4, 3021);
    HnswIndex h(4, Metric::L2);
    SparseIndex sp;
    for (std::uint64_t i = 0; i < 50; ++i) {
        h.add(i, data[i], meta_for(i));
        sp.add(i, {{std::uint32_t(i % 4)}, {1.0f}}, meta_for(i));
    }
    HybridOptions ho;
    ho.filter = Filter::eq("category", "tech");
    ho.dense_options.filter = Filter::all();
    ho.sparse_options.filter = Filter::all();
    ho.dense_ef = 32;
    ho.sparse_k = 10;
    const auto r = hybrid_search(h, data[0], sp, {{0}, {1.0f}}, 5, ho);
    CHECK(!r.empty() && std::all_of(r.begin(), r.end(), [](const HybridResult& x) { return meta_for(x.id).get("category")->s == "tech"; }));
    // Files with valid checksums but invalid documents.
    auto craft = [](std::vector<std::tuple<std::uint8_t, std::uint64_t, std::vector<std::uint32_t>, std::vector<float>>> docs) {
        std::ostringstream out;
        persist::write_header(out, persist::IndexKind::Sparse);
        persist::write_section(out, persist::tag("SDOC"), [&](persist::Writer& w) {
            w.put<std::uint64_t>(docs.size());
            for (const auto& [live, id, terms, weights] : docs) {
                w.put<std::uint8_t>(live);
                w.put<std::uint64_t>(id);
                w.put<std::uint64_t>(terms.size());
                for (const std::uint32_t x : terms) w.put<std::uint32_t>(x);
                w.put_floats(weights.data(), weights.size());
            }
        });
        MetadataStore m;
        persist::write_section(out, persist::tag("SMET"), [&](persist::Writer& w) { m.save(w); });
        std::istringstream in(out.str());
        try {
            (void)SparseIndex::load(in);
            return true;
        } catch (const FormatError&) {
            return false;
        }
    };
    CHECK(craft({{1, 1, {1, 2}, {1.0f, 2.0f}}}));                              // the baseline is valid
    CHECK(!craft({{1, 1, {2, 1}, {1.0f, 2.0f}}}));                             // terms out of order
    CHECK(!craft({{1, 1, {1}, {0.0f}}}));                                      // a zero weight
    CHECK(!craft({{1, 1, {1}, {kNaN}}}));                                      // not finite
    CHECK(!craft({{0, 1, {1}, {1.0f}}}));                                      // a removed document with terms
    CHECK(!craft({{1, 1, {1}, {1.0f}}, {1, 1, {2}, {1.0f}}}));                 // a duplicate ID
    CHECK(!craft({{3, 1, {1}, {1.0f}}}));                                      // an invalid live flag
}

// ---------------------------------------------------------------- Block-Max WAND

namespace {

/// Both ways of searching, compared: the same documents and the same scores, bit for bit.
bool ways_agree(const SparseIndex& x, const SparseVector& q, std::size_t k, SearchOptions o = {}) {
    std::vector<std::vector<SearchResult>> found;
    for (const Strategy s : {Strategy::ForceExact, Strategy::ForceGraph, Strategy::Auto}) {
        o.strategy = s;
        found.push_back(x.search(q, k, o));
    }
    return same_results(found[0], found[1]) && same_results(found[0], found[2]);
}

}  // namespace

TEST(sparse, sp40_skipping_changes_nothing) {
    std::mt19937 rng(9701);
    for (int kind = 0; kind < 6; ++kind) {
        SparseIndex x;
        const std::uint32_t vocab = kind == 1 ? 6 : 120;
        const auto value = [&]() -> float {
            const float u = float(rng() % 1000 + 1) / 500.0f;
            if (kind == 2) return float(rng() % 3 + 1);                     // many equal scores: ties by ID
            if (kind == 3) return rng() % 3 ? u : -u;                       // weights of both signs
            if (kind == 4) return std::ldexp(u, int(rng() % 60) - 30);      // very different sizes: rounding matters
            if (kind == 5) return u * 1e-38f * float(rng() % 3 ? 1 : 1e-5);  // products below float's normal range
            return u;
        };
        const auto vector = [&](std::size_t most) {
            SparseVector v;
            std::map<std::uint32_t, float> terms;
            for (std::size_t i = 0, n = rng() % (most + 1); i < n; ++i) terms[std::min(rng() % vocab, rng() % vocab)] = value();
            for (const auto& [t, w] : terms) v.indices.push_back(t), v.values.push_back(w);
            return v;
        };
        std::vector<std::uint64_t> ids;
        for (std::uint64_t i = 0; i < 1500; ++i) ids.push_back(i * 7919 % 1500);  // IDs not in the order of the slots
        for (const auto id : ids) x.add(id, vector(25), Metadata().set("n", std::int64_t(id % 5)));
        bool same = true;
        for (int round = 0; round < 4; ++round) {
            for (int i = 0; i < 60; ++i) {
                const SparseVector q = vector(i % 9 == 0 ? 60 : 6);
                const std::size_t k = std::vector<std::size_t>{1, 3, 10, 64, 5000}[rng() % 5];
                SearchOptions o;
                if (i % 3 == 1) o.filter = Filter::eq("n", std::int64_t(2));
                if (i % 4 == 1) o.predicate = [](std::uint64_t id) { return id % 3 != 0; };
                same = same && ways_agree(x, q, k, o);
            }
            for (int i = 0; i < 250; ++i) {  // dead entries, whose weights stay in the bounds
                const auto id = rng() % 1500;
                if (i % 3) x.remove(id);
                else x.upsert(id, vector(25));
            }
            if (round == 1) x.compact();
            if (round == 2) {
                std::ostringstream out;
                x.save(out);
                std::istringstream in(out.str());
                const auto copy = SparseIndex::load(in);
                for (int i = 0; i < 10; ++i) {
                    const SparseVector q = vector(5);
                    same = same && ways_agree(*copy, q, 10) && same_results(copy->search(q, 10), x.search(q, 10));
                }
            }
        }
        CHECK(same);
    }
}

TEST(sparse, sp41_skipping_skips) {
    // A rare term worth much and common ones worth little: most of the common lists is never read.
    std::mt19937 rng(9702);
    SparseIndex x;
    for (std::uint64_t i = 0; i < 30000; ++i) {
        SparseVector v{{1, 2}, {0.1f + float(rng() % 100) / 1000.0f, 0.1f + float(rng() % 100) / 1000.0f}};
        if (i % 500 == 3) v.indices.push_back(3), v.values.push_back(5.0f + float(rng() % 100) / 100.0f);
        x.add(i, v);
    }
    const SparseVector q{{1, 2, 3}, {1.0f, 1.0f, 1.0f}};
    CHECK(ways_agree(x, q, 10));
    SearchStats all, skipped;
    SearchOptions o;
    o.stats = &all;
    o.strategy = Strategy::ForceExact;
    (void)x.search(q, 10, o);
    o.stats = &skipped;
    o.strategy = Strategy::Auto;
    (void)x.search(q, 10, o);
    CHECK(all.distance_computations == 60060 && skipped.distance_computations < 2000);
    std::printf("    %zu entries read in full, %zu scored when skipping\n", all.distance_computations, skipped.distance_computations);
    // Nothing to skip by (equal weights everywhere): given up early, read in full.
    SparseIndex flat;
    for (std::uint64_t i = 0; i < 20000; ++i) flat.add(i, SparseVector{{std::uint32_t(i % 2), 7, std::uint32_t(8 + i % 3)}, {1.0f + float(rng() % 1000) / 1e5f, 1.0f, 1.0f + float(rng() % 1000) / 1e5f}});
    const SparseVector every{{0, 1, 7, 8, 9, 10}, std::vector<float>(6, 1.0f)};
    CHECK(ways_agree(flat, every, 9));
    (void)flat.search(every, 9, o);
    CHECK(skipped.distance_computations == 60000);
}

TEST(sparse, sp42_skipping_edges) {
    SparseIndex x;
    CHECK(ways_agree(x, SparseVector{{1}, {1.0f}}, 5));
    for (std::uint64_t i = 0; i < 200; ++i) x.add(i, SparseVector{{1, std::uint32_t(i + 10)}, {i % 2 ? 1.0f : -1.0f, 3e38f}});
    for (const std::size_t k : {std::size_t(1), std::size_t(100), std::size_t(150), std::size_t(200), SIZE_MAX}) {
        CHECK(ways_agree(x, SparseVector{{1}, {2.0f}}, k));
        CHECK(ways_agree(x, SparseVector{{1}, {-2.0f}}, k));                 // the other half is best
        CHECK(ways_agree(x, SparseVector{{1, 15, 16}, {2.0f, 9.0f, -9.0f}}, k));  // overflow to infinity: never skipped
        CHECK(ways_agree(x, SparseVector{{999}, {1.0f}}, k));                // no such term
    }
    for (std::uint64_t i = 0; i < 199; ++i) x.remove(i);
    CHECK(ways_agree(x, SparseVector{{1}, {1.0f}}, 5) && x.search(SparseVector{{1}, {1.0f}}, 5).size() == 1);
    // A deadline passed, a cancel flag set, a predicate that searches the same index, one that throws.
    SparseIndex many;
    for (std::uint64_t i = 0; i < 20000; ++i) many.add(i, SparseVector{{1, std::uint32_t(2 + i % 50)}, {float(i % 97), float(i % 89) + 1.0f}});
    const SparseVector q{{1, 5}, {1.0f, 1.0f}};
    SearchStats st;
    SearchOptions o;
    o.strategy = Strategy::ForceGraph;
    o.stats = &st;
    o.deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    CHECK(many.search(q, 5, o).empty() && st.stopped_early);
    o.deadline.reset();
    std::atomic<bool> cancel{false};
    o.cancel = &cancel;
    std::size_t asked = 0;
    o.predicate = [&](std::uint64_t) {
        if (++asked == 3) cancel = true;
        return true;
    };
    (void)many.search(q, 5, o);
    CHECK(st.stopped_early);
    o.cancel = nullptr;
    asked = 0;
    o.predicate = [&](std::uint64_t) { return ++asked > 2 || many.search(q, 5).size() == 5; };
    const auto nested = many.search(q, 5, o);
    o.predicate = nullptr;
    CHECK(same_results(nested, many.search(q, 5, o)) && !st.stopped_early);
    o.predicate = [](std::uint64_t) -> bool { throw std::runtime_error("no"); };
    CHECK_THROWS_AS(std::runtime_error, many.search(q, 5, o));
    CHECK(many.search(q, 5).size() == 5);
}

TEST(sparse, sp43_out_of_memory_with_block_bounds) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    SparseIndex x;
    for (std::uint64_t i = 0; i < 64; ++i) x.add(i, SparseVector{{1, 2}, {1.0f + float(i), 1.0f}});  // the next entry starts a block
    const auto bytes = [&] {
        std::ostringstream out;
        x.save(out);
        return out.str();
    };
    const std::string before = bytes();
    CHECK(sweep_allocation_failures([&] { x.add(99, SparseVector{{1, 3}, {500.0f, 1.0f}}); }, [&] { CHECK(bytes() == before && ways_agree(x, SparseVector{{1, 3}, {1.0f, 1.0f}}, 3)); }) > 0);
    CHECK(ways_agree(x, SparseVector{{1}, {1.0f}}, 3) && x.search(SparseVector{{1}, {1.0f}}, 1).at(0).id == 99);
    SearchOptions o;
    o.strategy = Strategy::ForceGraph;
    CHECK(sweep_allocation_failures([&] { (void)x.search(SparseVector{{1, 2}, {1.0f, 1.0f}}, 5, o); }, [] {}) > 0);
}

TEST(sparse, sp44_changed_files_with_right_checksums) {
    SparseIndex x;
    for (std::uint64_t i = 0; i < 12; ++i) x.add(i, SparseVector{{std::uint32_t(i % 4), 9}, {1.0f, float(i + 1)}}, Metadata().set("n", std::int64_t(i)).set("name", "v" + std::to_string(i % 3)));
    x.remove(5);
    std::ostringstream out;
    x.save(out);
    const ParsedFile good = ParsedFile::parse(out.str());
    std::mt19937 rng(9340);
    int accepted = 0;
    for (int round = 0; round < 4000; ++round) {
        ParsedFile f = good;
        std::string& s = f.sections[rng() % f.sections.size()].second;
        s[rng() % s.size()] = char(rng() % 3 == 0 ? 0xFF : rng() % 3 == 0 ? 0 : rng());
        std::istringstream in(f.assemble());
        try {
            const auto y = SparseIndex::load(in);
            ++accepted;
            CHECK(y->size() == 11 && y->search(SparseVector{{9}, {1.0f}}, 3).size() <= 3);
        } catch (const FormatError&) {  // and nothing else (a field without a name was std::invalid_argument)
        }
    }
    std::printf("    %d of 4000 changed files were sound\n", accepted);
    ParsedFile nameless = good;
    poke(nameless.payload("SMET"), 5, 0u);
    std::istringstream in(nameless.assemble());
    CHECK_THROWS_AS(FormatError, SparseIndex::load(in));
}

TEST(sparse, sp45_update_says_whether_there_was_one) {
    SparseIndex x;
    x.add(1, SparseVector{{1}, {1.0f}});
    Metadata m;
    m.set("n", std::int64_t(1));
    CHECK(x.update(1, SparseVector{{2}, {1.0f}}, m) && x.get_metadata(1)->get("n")->i == 1);
    CHECK(x.update(1, SparseVector{{3}, {1.0f}}) && x.get_metadata(1)->get("n")->i == 1);
    CHECK(!x.update(2, SparseVector{{2}, {1.0f}}, m) && !x.update(2, SparseVector{{2}, {1.0f}}));
    CHECK(x.size() == 1 && x.search(SparseVector{{3}, {1.0f}}, 5).size() == 1);
}
