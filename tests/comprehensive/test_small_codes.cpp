/**
 * @file test_small_codes.cpp
 * @brief Tests of the group "small_codes": RaBitQ with 2 and 4 bits, and PQ4 with its fast scan
 *        (run: test_comprehensive --group small_codes).
 */
#include "helpers.h"

namespace {

constexpr CodecKind kKinds[] = {CodecKind::RaBitQ2, CodecKind::RaBitQ4, CodecKind::PQ4};

QuantizationParams small(CodecKind k, std::size_t train_after = 200, bool keep = true) {
    QuantizationParams q;
    q.codec = k;
    q.train_after = train_after;
    q.keep_full_vectors = keep;
    return q;
}

std::vector<Isa> isas() {
    std::vector<Isa> out;
    for (const Isa i : {Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Neon, Isa::Avx512Vnni, Isa::Avx512Fp16, Isa::NeonDot, Isa::NeonFp16})
        if (isa_supported(i)) out.push_back(i);
    return out;
}

std::vector<float> decoded(const VectorCodec& c, const std::uint8_t* code) {
    std::vector<float> v(c.dim());
    c.decode(code, v);
    return v;
}

double cosine_of(const std::vector<float>& a, const std::vector<float>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t j = 0; j < a.size(); ++j) ab += double(a[j]) * b[j], aa += double(a[j]) * a[j], bb += double(b[j]) * b[j];
    return ab / std::sqrt(aa * bb);
}

double recall_of(const std::vector<std::vector<SearchResult>>& found, const std::vector<std::vector<SearchResult>>& truth) {
    std::size_t hits = 0, all = 0;
    for (std::size_t q = 0; q < truth.size(); ++q)
        for (const SearchResult& t : truth[q]) {
            ++all;
            for (const SearchResult& f : found[q]) hits += f.id == t.id;
        }
    return double(hits) / double(all);
}

}  // namespace

TEST(small_codes, sc01_kernels_are_exact_on_every_instruction_set) {
    std::mt19937 rng(9501);
    std::vector<std::uint8_t> code(2100 * 32 + 1), lut(2100 * 32 + 1);
    std::vector<std::int8_t> w(4 * 2100 + 1);
    for (const bool extreme : {false, true}) {  // the largest values everywhere: nothing may saturate or wrap
        for (auto& c : code) c = extreme ? 255 : static_cast<std::uint8_t>(rng());
        for (auto& c : lut) c = extreme ? 255 : static_cast<std::uint8_t>(rng());
        for (auto& x : w) x = extreme ? -127 : static_cast<std::int8_t>(int(rng() % 255) - 127);
        for (std::size_t n = 0; n < 2100; n = n < 140 ? n + 1 : n * 5 / 4) {
            std::int64_t four = 0, two = 0;
            const std::size_t plane = n + 3;  // rows need not be exactly as long as the code
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t p = 0; p < 2 && 2 * plane <= w.size(); ++p) four += std::int64_t((code[1 + i] >> (4 * p)) & 15) * w[1 + p * plane + i];
                for (std::size_t p = 0; p < 4 && 4 * plane <= w.size(); ++p) two += std::int64_t((code[1 + i] >> (2 * p)) & 3) * w[1 + p * plane + i];
            }
            std::uint32_t want[32] = {};
            for (std::size_t b = 0; b < n; ++b)
                for (std::size_t i = 0; i < 32; ++i) {
                    const std::uint8_t c = code[1 + 32 * b + i];
                    want[i] += std::uint32_t(lut[1 + 32 * b + (c & 15)]) + lut[1 + 32 * b + 16 + (c >> 4)];
                }
            for (const Isa isa : isas()) {
                const CodeKernels k = get_code_kernels(isa);
                std::uint32_t sums[32];
                k.pq4_block(lut.data() + 1, code.data() + 1, n, sums);
                bool same = std::equal(sums, sums + 32, want);
                if (2 * plane < w.size()) same = same && k.bits4_dot_i8(w.data() + 1, plane, code.data() + 1, n) == four;
                if (4 * plane < w.size()) same = same && k.bits2_dot_i8(w.data() + 1, plane, code.data() + 1, n) == two;
                CHECK(same);
            }
        }
    }
}

TEST(small_codes, sc02_codes_get_closer_with_every_bit) {
    for (const std::size_t d : {std::size_t(1), std::size_t(2), std::size_t(3), std::size_t(7), std::size_t(64), std::size_t(100), std::size_t(257)}) {
        const auto data = random_vectors(300, d, 9502);
        double error[3] = {0, 0, 0};
        const CodecKind kinds[] = {CodecKind::RaBitQ, CodecKind::RaBitQ2, CodecKind::RaBitQ4};
        for (std::size_t i = 0; i < 3; ++i) {
            const auto c = make_codec(kinds[i], d, Metric::L2);
            CHECK(c->kind() == kinds[i] && !c->trained() && c->code_size() == (d * (std::size_t(1) << i) + 7) / 8 + 8);
            c->train(flatten(data));
            std::vector<std::uint8_t> code(c->code_size()), again(c->code_size());
            std::vector<float> table;
            double estimate_error = 0;
            c->prepare(data[299], table);
            bool ok = true;
            for (const auto& v : data) {
                c->encode(v, code.data());
                ok = ok && static_cast<const RaBitQCodec&>(*c).valid_code(code.data());
                const auto x = decoded(*c, code.data());
                double e = 0, t = 0;
                for (std::size_t j = 0; j < d; ++j) e += (double(v[j]) - x[j]) * (double(v[j]) - x[j]), t += (double(v[j]) - data[299][j]) * (double(v[j]) - data[299][j]);
                error[i] += std::sqrt(e);
                estimate_error += std::fabs(double(c->distance(table, code.data())) - t) / (1.0 + t);
            }
            CHECK(ok);
            if (kinds[i] == CodecKind::RaBitQ4 && d >= 64) CHECK(estimate_error / 300 < 0.03);
            const auto copy = c->clone();
            const auto other = make_codec(kinds[i], d, Metric::L2);
            other->restore(c->state());
            copy->encode(data[5], again.data());
            other->encode(data[5], code.data());
            CHECK(code == again && copy->kind() == kinds[i]);
        }
        if (d >= 3) CHECK(error[1] < error[0] && error[2] < 0.6 * error[1]);
    }
}

TEST(small_codes, sc03_grid_choice_close_to_the_best) {
    // In 3 dimensions every grid point of 2 bits can be tried: the chosen one must be nearly
    // as good as the best (the search tries 13 scales).
    std::mt19937 rng(9503);
    std::normal_distribution<float> g;
    const std::size_t d = 3;
    RaBitQCodec c(d, Metric::L2, CodecKind::RaBitQ2);
    auto state = std::vector<float>(d, 0.0f);          // no centroid
    state.resize(4 * d, 1.0f);
    c.restore(state);
    double lost = 0;
    for (int round = 0; round < 500; ++round) {
        std::vector<float> v{g(rng), g(rng), g(rng)};
        std::vector<std::uint8_t> code(c.code_size()), best(c.code_size());
        c.encode(v, code.data());
        double top = -1;
        for (int b = 0; b < 64; ++b) {
            best = code;
            best[0] = static_cast<std::uint8_t>(b);
            top = std::max(top, cosine_of(v, decoded(c, best.data())));
        }
        lost += top - cosine_of(v, decoded(c, code.data()));
    }
    CHECK(lost / 500 >= -1e-6 && lost / 500 < 0.01);
}

TEST(small_codes, sc04_extreme_and_equal_vectors) {
    const float big = std::numeric_limits<float>::max(), tiny = std::numeric_limits<float>::denorm_min();
    const Vectors hard{{big, -big, big, 0}, {-big, -big, -big, -big}, {0, 0, 0, 0}, {tiny, 0, -tiny, 0}, {1, 2, 3, 4}, {1e19f, -1e19f, 0, 1}};
    for (const Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine, Metric::L1})
        for (const CodecKind k : kKinds) {
            if (m == Metric::L1 && is_rabitq(k)) {
                CHECK_THROWS_AS(std::invalid_argument, make_codec(k, 4, m));
                continue;
            }
            for (const Vectors& sample : {hard, Vectors{{1, 2, 3, 4}}, Vectors(5, {0, 0, 0, 0})}) {
                const auto c = make_codec(k, 4, m);
                c->train(flatten(sample));
                std::vector<std::uint8_t> code(c->code_size());
                std::vector<float> table;
                for (const auto& v : hard) {
                    c->encode(v, code.data());
                    for (const float x : decoded(*c, code.data())) CHECK(std::isfinite(x));
                    for (const auto& q : hard) {
                        c->prepare(q, table);
                        CHECK(!std::isnan(c->distance(table, code.data())));
                    }
                }
            }
        }
}

TEST(small_codes, sc05_pq4_one_code_and_blocks_agree) {
    for (const std::size_t d : {std::size_t(1), std::size_t(2), std::size_t(5), std::size_t(33), std::size_t(600)})
        for (const std::size_t parts : {std::size_t(0), std::size_t(1), d})
            for (const Metric m : {Metric::L2, Metric::Cosine, Metric::L1}) {
                const auto data = random_vectors(80, d, 9505);
                PQ4Codec c(d, m, parts);
                CHECK(c.parts() == (parts == 0 ? (d + 1) / 2 : parts) && c.code_size() == (c.parts() + 1) / 2);
                c.train(flatten(data));
                CHECK(c.centroids() == 16);
                const std::size_t size = c.code_size();
                std::vector<std::uint8_t> codes(80 * size);
                Pq4Blocks grown, at_once;
                for (std::size_t i = 0; i < 80; ++i) {
                    c.encode(data[i], codes.data() + i * size);
                    CHECK(c.valid_code(codes.data() + i * size));
                    grown.reserve_row(size);
                    grown.set(i, codes.data() + i * size, size);
                }
                at_once.assign(codes.data(), 80, size);
                CHECK(grown.rows() == 80 && at_once.rows() == 80);
                std::vector<float> table;
                c.prepare(data[7], table);
                const float step = table[1];
                bool same = true;
                double worst = 0;
                float out[kPq4Block], out2[kPq4Block];
                for (std::size_t i = 0; i < 80; ++i) {
                    c.distances(table, grown.block(i / 32, size), out);
                    c.distances(table, at_once.block(i / 32, size), out2);
                    const float one = c.distance(table, codes.data() + i * size);
                    same = same && out[i % 32] == one && out2[i % 32] == one;
                    const auto x = decoded(c, codes.data() + i * size);
                    double exact = m == Metric::Cosine ? 1 : 0;
                    for (std::size_t j = 0; j < d; ++j) {
                        const double q = data[7][j], y = x[j];
                        exact += m == Metric::L2 ? (q - y) * (q - y) : m == Metric::L1 ? std::fabs(q - y) : -q * y;
                    }
                    worst = std::max(worst, std::fabs(exact - one));
                }
                CHECK(same && worst <= 0.5 * double(step) * double(c.parts()) + 1e-3);  // rounding: half a step per part
            }
    CHECK_THROWS_AS(std::invalid_argument, PQ4Codec(4, Metric::L2, 5));
}

TEST(small_codes, sc06_recall) {
    const std::size_t d = 96, n = 4000;
    const auto data = clustered(n, d, 40, 9506);
    const auto queries = clustered(40, d, 40, 9506);
    FlatIndex exact(d, Metric::Cosine);
    exact.add_batch(id_range(0, n), flatten(data));
    std::vector<std::vector<SearchResult>> truth;
    for (const auto& q : queries) truth.push_back(exact.search(q, 10));
    for (const CodecKind k : kKinds)
        for (const bool keep : {true, false}) {
            FlatIndex f(d, Metric::Cosine, Schema::dynamic(), small(k, 1000, keep));
            HnswParams p;
            p.quantization = small(k, 1000, keep);
            p.ef_construction = 100;
            HnswIndex h(d, Metric::Cosine, p);
            f.add_batch(id_range(0, n), flatten(data));
            h.add_batch(id_range(0, n), flatten(data), 4);
            std::vector<std::vector<SearchResult>> ff, hh;
            for (const auto& q : queries) ff.push_back(f.search(q, 10)), hh.push_back(h.search(q, 10, 100));
            const double rf = recall_of(ff, truth), rh = recall_of(hh, truth);
            std::printf("    codec %d, %s: recall@10 flat %.3f, graph %.3f\n", int(k), keep ? "re-ranked" : "codes only", rf, rh);
            // Hard data: noise in all 96 dimensions. Bounds a little below the lowest of 24 datasets
            // (codes alone: 0.845, 0.583, 0.650), as random numbers differ by standard library. Codes alone do better on
            // embeddings, whose vectors have far fewer real dimensions (docs/performance.md).
            if (k == CodecKind::RaBitQ4) CHECK(rf >= (keep ? 0.99 : 0.8) && rh >= (keep ? 0.96 : 0.8));
            if (k == CodecKind::RaBitQ2) CHECK(rf >= (keep ? 0.88 : 0.54) && rh >= (keep ? 0.95 : 0.54));
            if (k == CodecKind::PQ4) CHECK(rf >= (keep ? 0.9 : 0.5) && rh >= (keep ? 0.9 : 0.5));
        }
}

TEST(small_codes, sc07_flat_scan_stays_in_step_with_the_codes) {
    // Every kind of change, then the block scan against distances one code at a time.
    const std::size_t d = 13;
    std::mt19937 rng(9507);
    const auto data = random_vectors(900, d, 9507);
    for (const bool keep : {true, false})
        for (const Metric m : {Metric::L2, Metric::Cosine}) {
            QuantizationParams q = small(CodecKind::PQ4, 40, keep);
            q.rerank = false;
            auto f = std::make_unique<FlatIndex>(d, m, Schema::dynamic(), q);
            std::map<std::uint64_t, std::vector<float>> model;
            std::uint64_t next = 0;
            for (int round = 0; round < 600; ++round) {
                const int what = int(rng() % 10);
                if (what < 5 || model.empty()) {
                    f->add(next, data[next % 900]);
                    model[next] = data[next % 900];
                    ++next;
                } else {
                    auto it = std::next(model.begin(), std::ptrdiff_t(rng() % model.size()));
                    if (what < 8) {
                        f->remove(it->first);
                        model.erase(it);
                    } else {
                        const auto& v = data[rng() % 900];
                        f->update(it->first, v);
                        it->second = v;
                    }
                }
                if (round == 300) f = load_flat(save_bytes(*f));
                if (round == 400) {
                    std::ostringstream out;
                    f->save_mapped(out);
                    f = load_flat(out.str());
                }
                if (round == 450 && keep) f->train_codec();
                if (round == 500 && keep) CHECK(f->rebuild().codec_retrained);
                if (round % 20 != 19 || !f->codec()->trained()) continue;
                const auto& c = *f->codec();
                std::vector<float> table, query = data[rng() % 900];
                if (m == Metric::Cosine) {
                    double s = 0;
                    for (const float x : query) s += double(x) * x;
                    for (float& x : query) x = static_cast<float>(x / std::sqrt(s));
                }
                c.prepare(query, table);
                const auto found = f->search(query, model.size());
                CHECK(found.size() == model.size());
                double worst = 0;
                SearchOptions odd;
                odd.predicate = [](std::uint64_t id) { return id % 3 == 1; };
                SearchStats st;
                odd.stats = &st;
                const auto some = f->search(query, 5, odd);
                std::vector<SearchResult> want;
                std::size_t matching = 0;
                for (const SearchResult& r : found) {
                    std::vector<std::uint8_t> code(c.code_size());
                    c.encode(*f->get_vector(r.id), code.data());
                    if (!keep || m == Metric::L2) worst = std::max(worst, std::fabs(double(c.distance(table, code.data())) - r.distance));
                    matching += r.id % 3 == 1;
                    if (r.id % 3 == 1 && want.size() < 5) want.push_back(r);
                }
                CHECK(worst < 1e-3 && some.size() == want.size() && st.distance_computations == matching && st.nodes_visited == model.size());
                for (std::size_t i = 0; i < want.size(); ++i) CHECK(some[i].distance == want[i].distance);
            }
        }
}

TEST(small_codes, sc08_every_path_and_format) {
    const std::size_t d = 17;
    const auto data = clustered(500, d, 6, 9508);
    for (const CodecKind k : kKinds)
        for (const bool keep : {true, false}) {
            HnswParams p;
            p.quantization = small(k, 200, keep);
            HnswIndex h(d, Metric::L2, p);
            FlatIndex f(d, Metric::L2, Schema::dynamic(), small(k, 200, keep), IvfParams{8, 3, 300});
            for (std::uint64_t i = 0; i < 500; ++i) {
                Metadata meta;
                meta.set("n", std::int64_t(i % 7));
                h.add(i, data[i], meta);
                f.add(i, data[i], meta);
            }
            for (std::uint64_t i = 0; i < 500; i += 5) h.remove(i), f.remove(i);
            (void)h.compact();
            SearchOptions o;
            o.filter = Filter::eq("n", std::int64_t(3));
            for (const auto& r : h.search(data[1], 10, 64, o)) CHECK(r.id % 7 == 3);
            CHECK(f.search(data[1], 10, o).size() == 10 && !h.search_range(data[1], 1.0f).empty());
            const std::string hb = save_bytes(h), fb = save_bytes(f);
            const auto h2 = load_hnsw(hb);
            const auto f2 = load_flat(fb);
            CHECK(save_bytes(*h2) == hb && save_bytes(*f2) == fb && h2->codec()->kind() == k);
            const std::string path = temp_path("sc08");
            h.save_mapped(path);
            auto hm = HnswIndex::open_mmap(path);
            f.save_mapped(path + "f");
            auto fm = FlatIndex::open_mmap(path + "f");
            for (std::size_t i = 0; i < 20; ++i) {
                const auto want = h.search(data[i], 10);
                const auto fwant = f.search(data[i], 10);
                CHECK(same_results(h2->search(data[i], 10), want) && same_results(hm->search(data[i], 10), want));
                CHECK(same_results(f2->search(data[i], 10), fwant) && same_results(fm->search(data[i], 10), fwant));
            }
            hm.reset();
            fm.reset();
            std::filesystem::remove(path);
            std::filesystem::remove(path + "f");
        }
    // Mapped, PQ4 and no lists: scanned one code at a time, with the same results.
    FlatIndex f(d, Metric::L2, Schema::dynamic(), small(CodecKind::PQ4));
    f.add_batch(id_range(0, 500), flatten(data));
    const std::string path = temp_path("sc08g");
    f.save_mapped(path);
    CHECK(same_results(FlatIndex::open_mmap(path)->search(data[3], 25), f.search(data[3], 25)));
    std::filesystem::remove(path);
}

TEST(small_codes, sc09_impossible_codes_are_refused) {
    const auto data = random_vectors(30, 5, 9509);
    for (const CodecKind k : kKinds) {
        QuantizationParams q = small(k, 0);
        q.pq_subspaces = k == CodecKind::PQ4 ? 5 : 0;  // odd: the last half byte must be 0
        const auto c = make_codec(k, 5, Metric::L2, q.pq_subspaces);
        c->train(flatten(Vectors(data.begin(), data.begin() + 9)));  // 9 centroids: 9 to 15 do not exist
        std::vector<std::uint8_t> code(c->code_size());
        c->encode(data[0], code.data());
        if (k == CodecKind::PQ4) {
            const auto& pq = static_cast<const PQ4Codec&>(*c);
            CHECK(pq.valid_code(code.data()) && pq.centroids() == 9);
            for (const auto& [at, value] : std::vector<std::pair<std::size_t, int>>{{0, 0x09}, {0, 0x90}, {2, 0x10}}) {
                auto bad = code;
                bad[at] = static_cast<std::uint8_t>(value);
                CHECK(!pq.valid_code(bad.data()));
            }
            std::vector<float> out(5), state = c->state();
            auto bad = code;
            bad[0] = 0xFF;
            CHECK_THROWS_AS(std::invalid_argument, c->decode(bad.data(), out));
            state[0] = 17;
            CHECK_THROWS_AS(std::invalid_argument, c->restore(state));
        } else {
            const auto& r = static_cast<const RaBitQCodec&>(*c);
            for (const float alignment : {-1.0f, 1e9f, std::numeric_limits<float>::quiet_NaN()}) {
                auto bad = code;
                std::memcpy(bad.data() + bad.size() - 4, &alignment, 4);
                CHECK(!r.valid_code(bad.data()));
            }
        }
        // The same behind valid checksums, in a file.
        FlatIndex f(5, Metric::L2, Schema::dynamic(), q);
        f.add_batch(id_range(0, 9), flatten(Vectors(data.begin(), data.begin() + 9)));
        f.train_codec();
        ParsedFile file = ParsedFile::parse(save_bytes(f));
        CHECK(load_flat(file.assemble())->size() == 9);
        std::string& codc = file.payload("CODC");  // the codes end before the number of parts (8 bytes), its last field
        for (std::size_t i = 1; i <= 4; ++i) codc[codc.size() - 8 - i] = char(0xFF);
        CHECK_THROWS_AS(FormatError, load_flat(file.assemble()));
    }
    CHECK_THROWS_AS(std::invalid_argument, RaBitQCodec(4, Metric::L2, CodecKind::PQ));
}

TEST(small_codes, sc10_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    const auto data = random_vectors(60, 9, 9510);
    FlatIndex f(9, Metric::Cosine, Schema::dynamic(), small(CodecKind::PQ4, 0));
    for (std::uint64_t i = 0; i < 32; ++i) f.add(i, data[i]);
    CHECK(sweep_allocation_failures([&] { f.train_codec(); }, [&] { CHECK(!f.codec()->trained()); }) > 0);
    const std::string bytes = save_bytes(f);
    CHECK(sweep_allocation_failures([&] { f.add(77, data[40]); }, [&] { CHECK(f.size() == 32 && save_bytes(f) == bytes); }) > 0);  // a new block
    CHECK(f.search(data[40], 1).at(0).id == 77);
}

TEST(small_codes, sc11_block_scan_time) {
    // A guard against losing the fast path, not a benchmark: the same scan, 32 codes at once
    // and (from the mapped index) one at a time.
    const std::size_t d = 64, n = 12000;
    const auto data = random_vectors(n, d, 9511);
    QuantizationParams q = small(CodecKind::PQ4, 1000);
    q.rerank = false;
    FlatIndex f(d, Metric::L2, Schema::dynamic(), q);
    f.add_batch(id_range(0, n), flatten(data));
    const std::string path = temp_path("sc11");
    f.save_mapped(path);
    auto one = FlatIndex::open_mmap(path);
    double time[2] = {1e9, 1e9};
    for (int round = 0; round < 5; ++round)
        for (const FlatIndex* x : {static_cast<const FlatIndex*>(&f), static_cast<const FlatIndex*>(one.get())}) {
            const auto start = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < 20; ++i) CHECK(x->search(data[i], 10).size() == 10);
            double& best = time[x != &f];
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20);
        }
    std::printf("    %zu codes of 16 bytes: %.0f us in blocks, %.0f us one at a time\n", n, time[0], time[1]);
    // Not on an emulated CPU: there a shuffle instruction is a loop, and the blocks were 3.07
    // times slower in one nightly run (the results are checked above and in the other tests).
    if (!emulated_cpu()) CHECK(time[0] < 3 * time[1]);
    one.reset();
    std::filesystem::remove(path);
}
