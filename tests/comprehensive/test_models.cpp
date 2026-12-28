/**
 * @file test_models.cpp
 * @brief Tests of the group "models": random operations on a collection, compared after every
 *        few with a plain map that did the same, across saving, reopening, crashes, checkpoints
 *        and maintenance (run: test_comprehensive --group models).
 */
#include "helpers.h"

#include <iostream>

namespace {

constexpr std::size_t kDim = 8;

/// A document as the map keeps it.
struct Kept {
    std::vector<float> vector, img, tok;  // empty: none
    std::string text;
    SparseVector sparse;
    std::map<std::string, std::int64_t> numbers;
    std::map<std::string, std::string> words;
};

/// A filter, and what it means.
struct Condition {
    Filter filter;
    std::function<bool(const Kept&)> holds;
};

class Model {
public:
    explicit Model(unsigned seed) : rng_(seed), seed_(seed) {
        const std::string base = temp_path("models_" + std::to_string(seed));
        dir_ = base + ".dir";
        file_ = base + ".file";
        o_.dim = kDim;
        o_.metric = std::array{Metric::L2, Metric::Cosine, Metric::InnerProduct, Metric::L1}[below(4)];
        o_.text = below(3) > 0;
        o_.sparse = below(2) == 1;
        o_.hnsw.M = 4 + below(10);
        o_.hnsw.ef_construction = 20 + below(60);
        auto& q = o_.hnsw.quantization;
        q.codec = below(3) ? CodecKind::None : std::array{CodecKind::SQ8, CodecKind::Binary, CodecKind::PQ, CodecKind::F16, CodecKind::PQ4}[below(5)];
        q.train_after = 20 + below(60);
        named_ = below(2) == 1;
        if (named_) o_.vectors = {{"img", 4, Metric::L2, false, {}}, {"tok", 4, Metric::Cosine, true, {}}};
        tenants_ = below(3) == 0;
        if (tenants_) o_.tenant_field = "org";
        o_.maintenance.checkpoint_records = below(2) ? 40 : 1000000;
        o_.durability.keep_snapshots = 1 + below(3);
        durable_ = below(3) > 0;
        reopen();
    }
    ~Model() {
        c_.reset();
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
        std::filesystem::remove(file_, ec);
    }

    void run(int steps) {
        for (int i = 0; i < steps; ++i) {
            const std::string did = step();
            const bool ok = right_ && (below(6) != 0 || same());
            if (!ok) std::cerr << "    seed " << seed_ << ", step " << i << " (" << did << "): " << why_ << "\n";
            REQUIRE(ok);
        }
        REQUIRE(same());
    }

private:
    std::size_t below(std::size_t n) { return std::size_t(rng_() % n); }
    std::vector<float> values(std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = float(int(below(2001)) - 1000) / 250.0f + 0.001f;
        return v;
    }
    bool expect(bool ok, const std::string& what) {
        if (!ok && why_.empty()) why_ = what;
        right_ = right_ && ok;
        return ok;
    }

    void reopen() {
        c_.reset();
        c_ = durable_ ? Collection::open(dir_, o_) : std::make_unique<Collection>(o_);
    }

    Kept random_document() {
        Kept d;
        if (below(8)) d.vector = values(kDim);
        if (o_.text && below(5))
            for (std::size_t i = 0, n = 1 + below(4); i < n; ++i) d.text += (i ? " w" : "w") + std::to_string(below(12));
        if (o_.sparse && below(4))
            for (std::uint32_t t = std::uint32_t(below(4)); t < 14; t += std::uint32_t(1 + below(5))) {
                d.sparse.indices.push_back(t);
                d.sparse.values.push_back(0.5f + float(below(5)));
            }
        if (named_ && below(3)) d.img = values(4);
        if (named_ && below(3)) d.tok = values(4 * (1 + below(3)));
        if (below(4)) d.numbers["year"] = std::int64_t(below(6));
        if (below(3) == 0) d.numbers["n"] = std::int64_t(below(1000));
        if (below(3)) d.words["g"] = "g" + std::to_string(below(4));
        if (tenants_) d.words["org"] = "t" + std::to_string(below(3));
        return d;
    }
    static Document document(const Kept& k) {
        Document d;
        d.vector = k.vector;
        d.text = k.text;
        d.sparse = k.sparse;
        if (!k.img.empty()) d.vectors["img"] = k.img;
        if (!k.tok.empty()) d.vectors["tok"] = k.tok;
        for (const auto& [name, v] : k.numbers) d.metadata.set(name, v);
        for (const auto& [name, v] : k.words) d.metadata.set(name, v);
        return d;
    }

    Condition condition(int depth) {
        const std::int64_t year = std::int64_t(below(6));
        const std::string g = "g" + std::to_string(below(5));
        const auto year_is = [](const Kept& d, auto test) {
            const auto at = d.numbers.find("year");
            return at != d.numbers.end() && test(at->second);
        };
        switch (below(depth > 0 ? 7 : 4)) {
            case 0: return {Filter::eq("year", year), [=](const Kept& d) { return year_is(d, [&](std::int64_t y) { return y == year; }); }};
            case 1: return {Filter::ge("year", year), [=](const Kept& d) { return year_is(d, [&](std::int64_t y) { return y >= year; }); }};
            case 2: return {Filter::eq("g", g), [=](const Kept& d) { return d.words.count("g") && d.words.at("g") == g; }};
            case 3: return {Filter::exists("n"), [](const Kept& d) { return d.numbers.count("n") > 0; }};
            case 4: {
                const Condition a = condition(depth - 1);
                return {!a.filter, [=](const Kept& d) { return !a.holds(d); }};
            }
            case 5: {
                const Condition a = condition(depth - 1), b = condition(depth - 1);
                return {a.filter && b.filter, [=](const Kept& d) { return a.holds(d) && b.holds(d); }};
            }
            default: {
                const Condition a = condition(depth - 1), b = condition(depth - 1);
                return {a.filter || b.filter, [=](const Kept& d) { return a.holds(d) || b.holds(d); }};
            }
        }
    }

    /// One operation on both; what it was.
    std::string step() {
        const std::size_t op = below(100);
        const std::uint64_t id = below(120);
        if (op < 50) {
            const Kept d = random_document();
            const bool replace = op < 40, taken = all_.count(id) > 0;
            bool refused = false, added = true;
            std::string refusal = "nothing";
            try {
                if (replace) added = c_->upsert(id, document(d));
                else c_->add(id, document(d));
            } catch (const std::invalid_argument& e) {
                refused = true;
                refusal = e.what();
            }
            const bool should_refuse = !replace && taken;  // a document with no parts at all is stored, too
            if (expect(refused == should_refuse, "refused " + refusal + (should_refuse ? ", but should have been" : ", and should not have been")) && !refused) {
                expect(added == !taken, "wrong answer");
                all_[id] = d;
            }
            return replace ? "upsert" : "add";
        }
        if (op < 62) {
            expect(c_->remove(id) == (all_.erase(id) > 0), "wrong answer");
            return "remove";
        }
        if (op < 65) {
            const Condition x = condition(2);
            const std::size_t n = std::erase_if(all_, [&](const auto& d) { return x.holds(d.second); });
            expect(c_->remove_where(x.filter) == n, "wrong count");
            return "remove_where";
        }
        if (op < 73) {
            Metadata m;
            m.set("year", std::int64_t(3));
            if (op < 70) {
                expect(c_->set_metadata(id, m) == (all_.count(id) > 0), "wrong answer");
                if (all_.count(id)) all_[id].numbers["year"] = 3;
                return "set_metadata";
            }
            const Condition x = condition(2);
            std::size_t n = 0;
            for (auto& [i, d] : all_)
                if (x.holds(d)) {
                    d.numbers["year"] = 3;
                    ++n;
                }
            expect(c_->set_metadata_where(x.filter, m) == n, "wrong count");
            return "set_metadata_where";
        }
        if (op < 75) return c_->maintain(), "maintain";
        if (op < 77) return c_->rebuild(), "rebuild";
        if (op < 78) return c_->create_payload_index("g"), "create_payload_index";
        if (!durable_) {
            if (op >= 82) return "nothing";
            c_->save(file_);
            c_ = Collection::load(file_);
            return "save and load";
        }
        if (op < 80) return c_->checkpoint(), "checkpoint";
        if (op < 82) return reopen(), "reopen";
        if (op >= 84) return "nothing";
        // As after a crash: another process opens what is on disk now.
        const std::string copy = dir_ + ".copy";
        std::filesystem::remove_all(copy);
        for (int wait = 0; c_->unsynced_log_bytes() > 0 && wait < 10000; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::filesystem::create_directories(copy);
        for (const auto& e : std::filesystem::directory_iterator(dir_))
            if (e.path().filename() != "LOCK") std::filesystem::copy(e.path(), std::filesystem::path(copy) / e.path().filename(), std::filesystem::copy_options::recursive);
        expect(Collection::open(copy, o_)->size() == all_.size(), "a copy of the directory holds other documents");
        std::filesystem::remove_all(copy);
        return "crash";
    }

    bool same() {
        if (!expect(c_->size() == all_.size(), "wrong size")) return false;
        CollectionScanOptions page;
        page.limit = 7 + below(50);
        auto at = all_.begin();
        while (true) {
            const CollectionPage p = c_->scan(page);
            for (const DocumentRecord& d : p.documents) {
                if (!expect(at != all_.end() && at->first == d.id, "scan: another document")) return false;
                const Kept& k = at->second;
                expect(d.vector.has_value() == !k.vector.empty() && (k.vector.empty() || *d.vector == k.vector), "scan: vector");
                expect(!o_.text || d.text == k.text, "scan: text");
                expect(d.sparse.has_value() == !k.sparse.indices.empty() && (!d.sparse || d.sparse->indices == k.sparse.indices), "scan: sparse");
                expect(d.vectors.count("img") == (k.img.empty() ? 0u : 1u) && (k.img.empty() || d.vectors.at("img") == k.img), "scan: img");
                expect(d.vectors.count("tok") == (k.tok.empty() ? 0u : 1u), "scan: tok");
                expect(d.metadata.size() == k.numbers.size() + k.words.size(), "scan: number of fields");
                for (const auto& [name, v] : k.numbers) expect(d.metadata.get(name) && d.metadata.get(name)->i == v, "scan: " + name);
                for (const auto& [name, v] : k.words) expect(d.metadata.get(name) && d.metadata.get(name)->s == v, "scan: " + name);
                ++at;
            }
            if (!p.next) break;
            page.after = p.next;
        }
        expect(at == all_.end(), "scan: documents are missing");

        const Condition x = condition(3);
        std::map<std::string, std::size_t> groups;
        std::size_t matching = 0, without = 0;
        for (const auto& [id, d] : all_) {
            if (!x.holds(d)) continue;
            ++matching;
            if (d.words.count("g")) ++groups[d.words.at("g")];
            else ++without;
        }
        expect(c_->count_where(x.filter) == matching, "count_where");
        FacetRequest by_group;
        by_group.field = "g";
        const FacetResult f = c_->facets({by_group}, x.filter)[0];
        std::map<std::string, std::size_t> counted;
        for (const auto& v : f.values) counted[v.value.s] = v.count;
        expect(counted == groups && f.missing == without, "facets");
        for (int part = 0; part < 5; ++part) search(part, x);
        return right_;
    }

    /// Every document that has the part asked for, and only those. (The graphs are given a
    /// beam wide enough for all; a vector they cannot reach is what upkeep() repairs, so
    /// for them only strangers count, unless a filter makes the search exact.)
    void search(int part, const Condition& x) {
        CollectionQuery q;
        std::function<bool(const Kept&)> has;
        if (part == 0) {
            q.vector = values(kDim);
            has = [](const Kept& d) { return !d.vector.empty(); };
        } else if (part == 1 && o_.text) {
            q.text = "w" + std::to_string(below(12));
            has = [word = " " + q.text + " "](const Kept& d) { return (" " + d.text + " ").find(word) != std::string::npos; };
        } else if (part == 2 && o_.sparse) {
            const std::uint32_t term = std::uint32_t(below(14));
            q.sparse = SparseVector{{term}, {1.0f}};
            has = [term](const Kept& d) { return std::count(d.sparse.indices.begin(), d.sparse.indices.end(), term) > 0; };
        } else if (part == 3 && named_) {
            q.vectors["img"] = values(4);
            has = [](const Kept& d) { return !d.img.empty(); };
        } else if (part == 4 && named_) {
            q.vectors["tok"] = values(8);
            has = [](const Kept& d) { return !d.tok.empty(); };
        } else {
            return;
        }
        CollectionSearchOptions s;
        s.ef = 400;
        const bool filtered = below(2) == 1;
        if (filtered) s.filter = x.filter;
        std::string tenant;
        if (tenants_) {
            if (below(2)) s.all_tenants = true;
            else s.tenant = tenant = "t" + std::to_string(below(3));
        }
        std::set<std::uint64_t> want, got;
        for (const auto& [id, d] : all_)
            if (has(d) && (!filtered || x.holds(d)) && (tenant.empty() || d.words.at("org") == tenant)) want.insert(id);
        const std::string name = "search part " + std::to_string(part);
        for (const CollectionHit& h : c_->search(q, 200, s)) expect(got.insert(h.id).second, name + ": a document twice");
        expect(std::includes(want.begin(), want.end(), got.begin(), got.end()), name + ": a document that does not match");
        if (filtered || part == 1 || part == 2) expect(got == want, name + ": documents are missing");
    }

    std::mt19937 rng_;
    unsigned seed_;
    std::string dir_, file_, why_;
    CollectionOptions o_;
    bool named_ = false, tenants_ = false, durable_ = false, right_ = true;
    std::unique_ptr<Collection> c_;
    std::map<std::uint64_t, Kept> all_;
};

}  // namespace

TEST(models, md01_random_operations_on_a_collection) {
    for (unsigned seed = 0; seed < 40; ++seed) Model(seed).run(150);
}

TEST(models, md02_longer_ones) {
    for (unsigned seed = 1000; seed < 1006; ++seed) Model(seed).run(800);
}
