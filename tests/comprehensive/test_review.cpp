/**
 * @file test_review.cpp
 * @brief Tests of the group "review" (run: test_comprehensive --group review).
 */
#include "helpers.h"

// ===========================================================================
// Review of phases Q0-Q2 and keep_full_vectors (V1-V3)
// ===========================================================================

TEST(review, v01_range_search_inside_a_coded_search) {
    // A coded search marks its thread "distances from codes, with this query's
    // table". A range search started inside its predicate must use full
    // precision with its own query, not the outer search's codes.
    auto data = clustered(800, 16, 6, 1200);
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 100;
    HnswIndex h(16, Metric::L2, p);
    for (std::uint64_t i = 0; i < 800; ++i) h.add(i, data[i]);
    const auto expected = h.search_range(data[5], 3.0f);
    long calls = 0, wrong = 0;  // on every call: some come from the planner's sampling, before the search
    SearchOptions o;
    o.predicate = [&](std::uint64_t) {
        ++calls;
        wrong += long(!same_results(h.search_range(data[5], 3.0f), expected));
        return true;
    };
    (void)h.search(data[400], 5, 64, o);
    CHECK(!expected.empty() && calls > 0 && wrong == 0);
}

TEST(review, v02_huge_rerank_factor) {
    // k * rerank_factor must not wrap around (10 * 2^63 wraps to exactly 0).
    auto data = clustered(300, 8, 4, 1201);
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = 50;
    q.rerank_factor = std::size_t(1) << 63;
    HnswParams p;
    p.quantization = q;
    HnswIndex h(8, Metric::L2, p);
    FlatIndex f(8, Metric::L2, Schema::dynamic(), q);
    for (std::uint64_t i = 0; i < 300; ++i) {
        h.add(i, data[i]);
        f.add(i, data[i]);
    }
    SearchOptions exact;
    exact.strategy = Strategy::ForceExact;
    CHECK(h.search(data[3], 10, 64, exact).size() == 10 && f.search(data[3], 10).size() == 10);
    CHECK(same_results(h.search(data[3], 10, 64, exact), f.search(data[3], 10)));  // both exact, both re-ranked
}

namespace {

/// What get_vector should return for `given`: the vector itself when the index
/// keeps vectors as given (or never changes them), otherwise the stored form.
struct ReadModel {
    Metric metric;
    std::size_t n;  // indexed dimensions
    bool exact;
    double tolerance = 0;  // codes only: the bound on decoding errors so far
    bool matches(const std::vector<float>& got, const std::vector<float>& given) const {
        if (exact && tolerance == 0) return got == given;
        if (got.size() != n) return false;
        std::vector<double> want(given.begin(), given.begin() + std::ptrdiff_t(n));
        if (metric == Metric::Cosine) {
            double len = 0;
            for (double x : want) len += x * x;
            if (len > 0) for (double& x : want) x /= std::sqrt(len);
        }
        for (std::size_t d = 0; d < n; ++d)
            if (std::abs(got[d] - want[d]) > tolerance * 1.001 + 1e-5 * (1 + std::abs(want[d]))) return false;
        return true;
    }
};

/// Half the largest SQ8 step of an index's codec (its decoding error bound).
double half_step(const VectorCodec& c) {
    const auto state = c.state();  // minimums, then steps
    double largest = 0;
    for (std::size_t d = c.dim(); d < state.size(); ++d) largest = std::max(largest, double(state[d]));
    return largest / 2;
}

}  // namespace

TEST(review, v03_model_based_random_operations) {
    long configs = 0, ops = 0, checks_done = 0;
    for (unsigned seed = 1; seed <= 24; ++seed) {
        std::mt19937_64 rng(seed * 7919);
        auto pick = [&](std::size_t n) { return std::size_t(rng() % n); };
        const Metric metric = kMetrics[pick(3)];
        const std::size_t dim = pick(2) ? 12 : 6;
        QuantizationParams q;
        q.truncate_to = pick(3) == 0 ? dim / 2 : 0;
        q.codec = std::array{CodecKind::None, CodecKind::SQ8, CodecKind::Binary}[pick(3)];
        q.train_after = pick(2) ? 30 : 0;
        q.rerank = pick(4) != 0;
        q.keep_full_vectors = pick(2) == 0;
        HnswParams hp;
        hp.M = 6;
        hp.ef_construction = 40;
        hp.seed = seed;
        hp.quantization = q;
        auto h = std::make_unique<HnswIndex>(dim, metric, hp);
        IvfParams ivf;  // Flat sometimes has an inverted file (trained automatically or explicitly)
        if (pick(3) == 0) {
            ivf.lists = 2 + pick(6);
            ivf.probes = 1 + pick(3);
            ivf.train_after = pick(2) ? 40 : 0;
        }
        auto f = std::make_unique<FlatIndex>(dim, metric, Schema::dynamic(), q, ivf);
        const std::size_t n = vecdb::indexed_dim(q, dim);
        std::map<std::uint64_t, std::vector<float>> model;
        const ReadModel read{metric, n, q.keep_full_vectors || (metric != Metric::Cosine && n == dim)};
        // Codes only: each index's stored vectors are simulated with its own codec,
        // decode(encode(v)), clamping included: from the stored form when a vector is
        // added, and again from the previous simulation when the codec is retrained
        // (the library retrains from decoded vectors). One map per index: each trains
        // its own codec.
        struct CodesOnly {
            bool active = false;
            std::vector<float> state;  // the codec's state, to notice retraining
            std::map<std::uint64_t, std::vector<float>> expected;
        } sim_h, sim_f;
        auto stored_form = [&](const std::vector<float>& v) {
            std::vector<float> s2(v.begin(), v.begin() + std::ptrdiff_t(n));
            if (metric == Metric::Cosine) {
                double len = 0;
                for (float x : s2) len += double(x) * x;
                if (len > 0) for (float& x : s2) x = float(x / std::sqrt(len));
            }
            return s2;
        };
        auto simulate = [](const VectorCodec& c, const std::vector<float>& v) {
            std::vector<std::uint8_t> code(c.code_size());
            c.encode(v, code.data());
            std::vector<float> out(c.dim());
            c.decode(code.data(), out);
            return out;
        };
        std::vector<std::uint64_t> touched;  // IDs whose vector the last operation set
        auto follow = [&](CodesOnly& sim, bool codes_only, const VectorCodec* c) {
            if (!codes_only) return;
            if (!sim.active) {  // just dropped its floats: encoded from the stored floats
                for (const auto& [id, v] : model) sim.expected[id] = simulate(*c, stored_form(v));
                sim.active = true;
                sim.state = c->state();
            } else if (c->state() != sim.state) {  // retrained: re-encoded from decoded vectors
                for (auto& [id, e] : sim.expected) e = simulate(*c, e);
                sim.state = c->state();
            }
            for (auto id : touched) if (model.contains(id)) sim.expected[id] = simulate(*c, stored_form(model[id]));
        };
        std::normal_distribution<float> nd(0, 1);
        auto vec = [&] {
            std::vector<float> v(dim);
            for (float& x : v) x = nd(rng) * (pick(20) == 0 ? 1000.0f : 1.0f);  // now and then, large values
            if (!model.empty() && pick(15) == 0) v = std::next(model.begin(), std::ptrdiff_t(pick(model.size())))->second;  // a duplicate
            return v;
        };
        auto some_id = [&] { return pick(4) == 0 || model.empty() ? std::uint64_t(pick(400)) : std::next(model.begin(), std::ptrdiff_t(pick(model.size())))->first; };
        bool ok = true;
        std::string where;
        for (int step = 0; step < 300 && ok; ++step, ++ops) {
            const std::size_t op = pick(100);
            std::string name;
            if (op < 35) {
                name = "add";
                const std::uint64_t id = pick(400);
                const auto v = vec();
                if (model.contains(id)) {
                    bool threw = false;
                    try { h->add(id, v); } catch (const std::invalid_argument&) { threw = true; }
                    try { f->add(id, v); } catch (const std::invalid_argument&) { threw = threw && true; }
                    ok = ok && threw;
                } else {
                    h->add(id, v);
                    f->add(id, v);
                    model[id] = v;
                    touched.push_back(id);
                }
            } else if (op < 47) {
                name = "remove";
                const std::uint64_t id = some_id();
                const bool expected = model.erase(id) == 1;
                ok = ok && h->remove(id) == expected && f->remove(id) == expected;
            } else if (op < 57) {
                name = "update";
                const std::uint64_t id = some_id();
                const auto v = vec();
                const bool expected = model.contains(id);
                ok = ok && h->update(id, v) == expected && f->update(id, v) == expected;
                if (expected) {
                    model[id] = v;
                    touched.push_back(id);
                }
            } else if (op < 65) {
                name = "upsert";
                const std::uint64_t id = some_id();
                const auto v = vec();
                h->upsert(id, v);
                f->upsert(id, v);
                model[id] = v;
                touched.push_back(id);
            } else if (op < 73) {
                name = "add_batch";
                const std::size_t count = 2 + pick(15);
                std::vector<std::uint64_t> ids;
                std::vector<float> flat;
                std::set<std::uint64_t> fresh;
                while (ids.size() < count) {
                    const std::uint64_t id = 400 + pick(2000);
                    if (model.contains(id) || !fresh.insert(id).second) continue;
                    ids.push_back(id);
                    const auto v = vec();
                    flat.insert(flat.end(), v.begin(), v.end());
                }
                if (pick(5) == 0) ids.back() = ids.front();  // a repeated ID: the whole batch is refused
                const bool bad = ids.back() == ids.front();
                bool threw_h = false, threw_f = false;
                try { h->add_batch(ids, flat, 1 + pick(3)); } catch (const std::invalid_argument&) { threw_h = true; }
                try { f->add_batch(ids, flat); } catch (const std::invalid_argument&) { threw_f = true; }
                ok = ok && threw_h == bad && threw_f == bad;
                if (!bad)
                    for (std::size_t i = 0; i < ids.size(); ++i) {
                        model[ids[i]] = std::vector<float>(flat.begin() + std::ptrdiff_t(i * dim), flat.begin() + std::ptrdiff_t((i + 1) * dim));
                        touched.push_back(ids[i]);
                    }
            } else if (op < 78) {
                name = "remove_batch";
                std::vector<std::uint64_t> ids;
                for (int i = 0; i < 5; ++i) ids.push_back(some_id());
                std::set<std::uint64_t> removed;
                for (auto id : ids) if (model.contains(id)) removed.insert(id);
                for (auto id : removed) model.erase(id);
                ok = ok && h->remove_batch(ids) == removed.size() && f->remove_batch(ids) == removed.size();
            } else if (op < 82) {
                name = "compact";
                h->compact();
                f->compact();
            } else if (op < 86) {
                name = "train_codec";
                if (ivf.lists > 0 && model.size() >= ivf.lists && pick(2)) f->train_lists();
                if (q.codec != CodecKind::None && !model.empty()) {
                    // Codes only: training again is refused (it could only lose
                    // precision). Otherwise train on a sample of at least 20.
                    for (int which = 0; which < 2; ++which) {
                        const bool codes_only = which == 0 ? !h->has_vector_values() : !f->has_vector_values();
                        bool refused = false;
                        try {
                            if (codes_only || model.size() >= 20) {
                                if (which == 0) h->train_codec();
                                else f->train_codec();
                            }
                        } catch (const std::logic_error&) {
                            refused = true;
                        }
                        ok = ok && refused == codes_only;
                    }
                }
            } else if (op < 92) {
                name = "search_by_id";
                if (!model.empty()) {
                    const std::uint64_t id = some_id();
                    const auto r = h->search_by_id(id, 5, 32);
                    const auto fr = f->search_by_id(id, 5);
                    ok = ok && bool(r) == model.contains(id) && bool(fr) == model.contains(id);
                    if (r) for (const auto& x : *r) ok = ok && x.id != id && model.contains(x.id);
                    if (fr) for (const auto& x : *fr) ok = ok && x.id != id && model.contains(x.id);
                }
            } else {
                name = "save and load";
                h = load_hnsw(save_bytes(*h));
                f = load_flat(save_bytes(*f));
            }
            follow(sim_h, !h->has_vector_values(), h->codec());
            follow(sim_f, !f->has_vector_values(), f->codec());
            touched.clear();
            // Check against the model after every operation.
            std::string failed;
            if (!ok) failed = "the operation's own result";
            if (ok && !(h->size() == model.size() && f->size() == model.size())) { ok = false; failed = "size"; }
            // Codes only: within one step of the simulation (a rounding boundary may
            // fall differently by a float ulp); otherwise exact or the stored form.
            auto read_ok = [&](const std::optional<std::vector<float>>& got, const CodesOnly& sim, const VectorCodec* c,
                               std::uint64_t id, const std::vector<float>& v) {
                if (!got) return false;
                if (!sim.active) return read.matches(*got, v);
                const auto& e = sim.expected.at(id);
                const double tol = 4 * half_step(*c) * 1.01 + 1e-5;  // a value on a boundary may round either way (binary: two spreads)
                if (got->size() != e.size()) return false;
                for (std::size_t d = 0; d < e.size(); ++d)
                    if (std::abs(double((*got)[d]) - e[d]) > tol) return false;
                return true;
            };
            for (const auto& [id, v] : model) {
                if (ok && !(read_ok(h->get_vector(id), sim_h, h->codec(), id, v) && read_ok(f->get_vector(id), sim_f, f->codec(), id, v))) {
                    ok = false;
                    failed = "get_vector of " + std::to_string(id);
                }
            }
            if (ok && !(!h->contains(5000) && !f->get_vector(5000))) { ok = false; failed = "unknown ID"; }
            if (!model.empty()) {  // exact HNSW search equals Flat (no codec: the same distances)
                const auto qv = vec();
                SearchOptions exact;
                exact.strategy = Strategy::ForceExact;
                const auto hr = h->search(qv, 7, 32, exact), fr = f->search(qv, 7);
                if (ok && !(hr.size() == std::min<std::size_t>(7, model.size()) && fr.size() == hr.size())) { ok = false; failed = "result count"; }
                if (ok && q.codec == CodecKind::None && !f->lists_trained() && !same_up_to_ties(hr, fr)) {
                    ok = false;
                    failed = "exact HNSW vs Flat:";
                    for (std::size_t i = 0; i < hr.size(); ++i)
                        if (hr[i].id != fr[i].id || hr[i].distance != fr[i].distance) {
                            char buf[160];
                            std::snprintf(buf, sizeof buf, " [%llu %.9g | %llu %.9g]", (unsigned long long)hr[i].id, double(hr[i].distance), (unsigned long long)fr[i].id, double(fr[i].distance));
                            failed += buf;
                        }
                }
            }
            if (ok && h->codec_trained() && !codes_match(*h)) { ok = false; failed = "codes"; }
            if (ok && f->lists_trained()) {  // every vector in exactly one list
                std::size_t total = 0;
                for (std::size_t sz : f->list_sizes()) total += sz;
                bool listed = total == model.size();
                for (const auto& [id, v] : model) listed = listed && f->list_of(id).has_value();
                if (!listed) { ok = false; failed = "inverted lists"; }
            }
            if (ok && step % 40 == 39) {
                const std::string hb = save_bytes(*h), fb = save_bytes(*f);
                if (!(save_bytes(*load_hnsw(hb)) == hb && save_bytes(*load_flat(fb)) == fb)) { ok = false; failed = "save and load"; }
            }
            ++checks_done;
            if (!ok) where = "seed " + std::to_string(seed) + ", step " + std::to_string(step) + ", after " + name + ": " + failed;
        }
        if (!ok) std::printf("    first failure: %s (metric %d, dim %zu, truncate %zu, codec %d, train_after %zu, rerank %d, keep_full %d)\n",
                             where.c_str(), int(metric), dim, q.truncate_to, int(q.codec), q.train_after, int(q.rerank), int(q.keep_full_vectors));
        CHECK(ok);
        h->compact();
        // Inner product with vector lengths 1,000 times apart leaves some vectors hard
        // to reach (the long ones dominate every neighborhood): a known limitation of
        // HNSW with inner product, confirmed absent without such vectors.
        // Binary codes only, at 6 or 12 dimensions: at most 64 or 4,096 distinct codes,
        // so many vectors share one and a graph built from codes cannot separate
        // them (measured: about 200 vectors on 22 to 61 codes). Inherent, documented.
        const bool binary_codes_only = q.codec == CodecKind::Binary && !h->has_vector_values();
        if (metric != Metric::InnerProduct && !binary_codes_only) check_graph(*h, 0.9);
        ++configs;
    }
    std::printf("    %ld configurations, %ld random operations, each followed by a full check (%ld)\n", configs, ops, checks_done);
}

TEST(review, v04_compact_never_changes_stored_vectors) {
    // Without vectors as given, compact() rebuilds from the stored vectors: they
    // must come out bit for bit the same (not normalized a second time).
    auto data = random_vectors(300, 16, 1203);
    for (std::size_t truncate : {std::size_t(0), std::size_t(6)}) {
        for (Metric m : {Metric::Cosine, Metric::L2}) {
            HnswParams p;
            p.quantization.keep_full_vectors = false;
            p.quantization.truncate_to = truncate;
            HnswIndex h(16, m, p);
            for (std::uint64_t i = 0; i < 300; ++i) h.add(i, data[i]);
            for (std::uint64_t i = 0; i < 300; i += 3) h.remove(i);
            std::map<std::uint64_t, std::vector<float>> before;
            for (std::uint64_t i = 1; i < 300; i += 3) before[i] = *h.get_vector(i);
            h.compact();
            h.compact();  // twice: no drift either
            bool same = h.deleted_count() == 0;
            for (const auto& [id, v] : before) same = same && *h.get_vector(id) == v;
            CHECK(same);
        }
    }
}
