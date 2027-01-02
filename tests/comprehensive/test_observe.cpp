/**
 * @file test_observe.cpp
 * @brief Tests of the group "observe": events, metrics and their export formats, logs
 *        (run: test_comprehensive --group observe).
 */
#include <cctype>
#include <clocale>
#include <map>

#include "helpers.h"

#include <iostream>
#include "observe.h"

namespace {

using Rows = std::vector<float>;

Rows random_rows(std::mt19937& rng, std::size_t n) {
    std::normal_distribution<float> d;
    Rows out(n);
    for (float& x : out) x = d(rng);
    return out;
}

/// Keeps every event, with its texts copied (they are only borrowed).
struct Recorder : Observer {
    struct Op {
        std::string name, kind, operation;
        std::size_t items;
        std::uint64_t bytes;
        bool failed;
        std::chrono::nanoseconds elapsed;
    };
    struct Search {
        std::string name, kind, call;
        SearchEvent event;
    };
    std::mutex mutex;
    std::vector<Op> ops;
    std::vector<Search> searches;
    void on_search(const SearchEvent& e) override {
        const std::lock_guard<std::mutex> l(mutex);
        searches.push_back({std::string(e.name), std::string(e.kind), std::string(e.call), e});
    }
    void on_operation(const OperationEvent& e) override {
        const std::lock_guard<std::mutex> l(mutex);
        ops.push_back({std::string(e.name), std::string(e.kind), std::string(e.operation), e.items, e.bytes, e.failed, e.elapsed});
    }
    /// "add:1 remove:0! ..." (! failed), without log_sync; then forgets them.
    std::string line() {
        const std::lock_guard<std::mutex> l(mutex);
        std::string out;
        for (const Op& o : ops)
            if (o.operation != "log_sync") out += (out.empty() ? "" : " ") + o.operation + ":" + std::to_string(o.items) + (o.failed ? "!" : "");
        ops.clear();
        return out;
    }
    std::size_t count(const std::string& operation) {
        const std::lock_guard<std::mutex> l(mutex);
        return std::size_t(std::count_if(ops.begin(), ops.end(), [&](const Op& o) { return o.operation == operation; }));
    }
};

/// A strict JSON reader: whether `s` is one valid value, nothing left over.
class Json {
public:
    static bool valid(const std::string& s) {
        Json j(s);
        return j.value() && j.at_ == s.size();
    }

private:
    explicit Json(const std::string& s) : s_(s) {}
    bool eat(char c) { return at_ < s_.size() && s_[at_] == c && ++at_; }
    bool list(char end, bool keys) {
        if (eat(end)) return true;
        do {
            if (keys && !(string() && eat(':'))) return false;
            if (!value()) return false;
        } while (eat(','));
        return eat(end);
    }
    bool string() {
        if (!eat('"')) return false;
        while (at_ < s_.size() && s_[at_] != '"') {
            if (static_cast<unsigned char>(s_[at_]) < 0x20) return false;
            if (s_[at_++] == '\\') {
                if (at_ >= s_.size()) return false;
                if (s_[at_] == 'u') {
                    for (int i = 1; i <= 4; ++i)
                        if (at_ + std::size_t(i) >= s_.size() || !std::isxdigit(static_cast<unsigned char>(s_[at_ + std::size_t(i)]))) return false;
                    at_ += 4;
                } else if (!std::strchr("\"\\/bfnrt", s_[at_])) return false;
                ++at_;
            }
        }
        return eat('"');
    }
    bool value() {
        if (at_ >= s_.size()) return false;
        if (eat('{')) return list('}', true);
        if (eat('[')) return list(']', false);
        if (s_[at_] == '"') return string();
        for (const char* word : {"true", "false", "null"})
            if (s_.compare(at_, std::strlen(word), word) == 0) return at_ += std::strlen(word), true;
        const std::size_t from = at_;
        while (at_ < s_.size() && std::strchr("+-.0123456789eE", s_[at_])) ++at_;
        return at_ > from && s_[from] != '+' && s_[from] != '.';
    }
    const std::string& s_;
    std::size_t at_ = 0;
};

struct Dir {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("hnsw_observe_" + std::to_string(std::random_device{}()));
    ~Dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string str() const { return path.string(); }
};

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

}  // namespace

TEST(observe, ob01_metrics_count) {
    Metrics m;
    CHECK(m.value("none") == 0 && std::isnan(m.quantile("none", {}, 0.5)) && m.prometheus().empty());
    m.add("a_total");
    m.add("a_total", {}, 2.5);
    m.add("a_total", {{"x", "1"}, {"b", "2"}});
    m.add("a_total", {{"b", "2"}, {"x", "1"}});  // the same labels in another order
    CHECK(m.value("a_total") == 3.5 && m.value("a_total", {{"x", "1"}, {"b", "2"}}) == 2 && m.value("a_total", {{"x", "1"}}) == 0);
    for (const double bad : {-1.0, std::nan(""), std::numeric_limits<double>::infinity()}) CHECK_THROWS_AS(std::invalid_argument, m.add("a_total", {}, bad));
    m.set("g", {}, -4);
    m.set("g", {}, 7);
    CHECK(m.value("g") == 7);
    // Names, labels, kinds.
    for (const char* bad : {"", "1a", "a-b", "a b", "\xC3\xA9"}) {
        CHECK_THROWS_AS(std::invalid_argument, m.add(bad));
        CHECK_THROWS_AS(std::invalid_argument, m.describe(bad, ""));
        CHECK_THROWS_AS(std::invalid_argument, m.add("a_total", {{bad, "x"}}));
    }
    CHECK_THROWS_AS(std::invalid_argument, m.add("a_total", {{"a:b", "x"}}));  // a colon: names only
    m.add("ns:b_total");
    CHECK_THROWS_AS(std::invalid_argument, m.add("a_total", {{"x", "1"}, {"x", "2"}}));
    CHECK_THROWS_AS(std::invalid_argument, m.set("a_total", {}, 1));
    CHECK_THROWS_AS(std::invalid_argument, m.observe("a_total", {}, 1));
    CHECK_THROWS_AS(std::invalid_argument, m.add("g"));
    CHECK(m.value("a_total") == 3.5);
    // Histograms.
    m.describe("h", "sizes", "By", {1, 10, 100});
    CHECK_THROWS_AS(std::invalid_argument, m.describe("h2", "", "", {1, 1}));
    CHECK_THROWS_AS(std::invalid_argument, m.describe("h2", "", "", {2, 1}));
    CHECK_THROWS_AS(std::invalid_argument, m.describe("h2", "", "", {1, std::numeric_limits<double>::infinity()}));
    for (const double v : {0.5, 1.0, 5.0, 10.0, 50.0, 1000.0}) m.observe("h", {}, v);
    m.observe("h", {}, std::nan(""));  // left out
    CHECK(m.value("h") == 6);
    CHECK_THROWS_AS(std::invalid_argument, m.describe("h", "again"));
    CHECK(m.quantile("h", {}, 0) == 0 && m.quantile("h", {}, 1) == 100);  // beyond the last bound: the bound
    CHECK(std::abs(m.quantile("h", {}, 0.5) - 5.5) < 1e-9);               // half way through the second bucket
    CHECK(std::isnan(m.quantile("h", {}, -0.1)) && std::isnan(m.quantile("h", {}, 1.1)) && std::isnan(m.quantile("h", {}, std::nan(""))));
    CHECK(std::isnan(m.quantile("h", {{"x", "1"}}, 0.5)) && std::isnan(m.quantile("g", {}, 0.5)));
    const std::string text = m.prometheus();
    CHECK(has(text, "# HELP h sizes\n# TYPE h histogram\nh_bucket{le=\"1\"} 2\nh_bucket{le=\"10\"} 4\nh_bucket{le=\"100\"} 5\nh_bucket{le=\"+Inf\"} 6\nh_sum 1066.5\nh_count 6\n"));
    CHECK(has(text, "# TYPE a_total counter\na_total 3.5\na_total{b=\"2\",x=\"1\"} 2\n") && has(text, "# TYPE g gauge\ng 7\n"));
    m.clear();
    CHECK(m.prometheus().empty() && m.value("h") == 0);
    m.observe("h", {}, 5);  // still described
    CHECK(has(m.prometheus(), "h_bucket{le=\"10\"} 1\n"));
}

TEST(observe, ob02_export_formats) {
    Metrics m;
    m.describe("t_total", "back\\slash and\nnew line", "1");
    m.add("t_total", {{"v", "quote\" back\\ line\nend \xE2\x82\xAC"}}, 1e15);
    m.set("odd", {{"v", "\xFF\xC3(\xED\xA0\x80\xE0\x80\x80\xF0\x80\x80\x80\xF4\x90\x80\x80\xF0\x9F\x98\x80\xE2\x82\x01"}}, 0.1);
    m.set("inf", {{"s", "+"}}, std::numeric_limits<double>::infinity());
    m.set("inf", {{"s", "-"}}, -std::numeric_limits<double>::infinity());
    m.set("inf", {{"s", "n"}}, std::nan(""));
    m.set("tiny", {}, 5e-324);
    m.set("exact", {}, 0.1 + 0.2);
    m.observe("h_seconds", {{"q", "1"}}, 0.003);
    const std::string text = m.prometheus();
    CHECK(has(text, "# HELP t_total back\\\\slash and\\nnew line\n"));
    CHECK(has(text, "t_total{v=\"quote\\\" back\\\\ line\\nend \xE2\x82\xAC\"} 1000000000000000\n") || has(text, "\"} 1e+15\n"));
    CHECK(has(text, "inf{s=\"+\"} +Inf\n") && has(text, "inf{s=\"-\"} -Inf\n") && has(text, "inf{s=\"n\"} NaN\n"));
    CHECK(has(text, "exact 0.30000000000000004\n") && has(text, "h_seconds_bucket{q=\"1\",le=\"0.005\"} 1\n") && has(text, "h_seconds_bucket{q=\"1\",le=\"0.0025\"} 0\n"));
    const std::string otlp = m.otlp_json({{"service.name", "shop"}});
    CHECK(Json::valid(otlp));
    CHECK(has(otlp, "{\"key\":\"service.name\",\"value\":{\"stringValue\":\"shop\"}}") && has(otlp, "\"asDouble\":\"Infinity\"") && has(otlp, "\"asDouble\":\"-Infinity\"") && has(otlp, "\"asDouble\":\"NaN\""));
    CHECK(has(otlp, "\"sum\":{\"dataPoints\"") && has(otlp, "\"aggregationTemporality\":2,\"isMonotonic\":true") && has(otlp, "\"count\":\"1\",\"sum\":0.003"));
    CHECK(has(otlp, "\xF0\x9F\x98\x80") && !has(otlp, "\xFF") && !has(otlp, "\xED\xA0") && !has(otlp, "\xE0\x80") && !has(otlp, "\xF0\x80") && !has(otlp, "\xF4\x90") && has(otlp, "\\u0001"));
    CHECK(Json::valid(Metrics().otlp_json()));
}

TEST(observe, ob03_every_index_reports_its_searches) {
    std::mt19937 rng(8101);
    const std::size_t n = 600, d = 8;
    const Rows data = random_rows(rng, n * d);
    std::vector<std::uint64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    const Rows query = random_rows(rng, d);
    const auto log = std::make_shared<Recorder>();
    const auto last = [&](const std::string& kind, const std::string& call, std::size_t k, std::size_t results, bool stats) {
        CHECK(log->searches.size() == 1);
        if (log->searches.empty()) return;
        const auto& s = log->searches[0];
        CHECK(s.name == "it" && s.kind == kind && s.call == call && s.event.k == k && s.event.results == results && !s.event.failed);
        CHECK(s.event.elapsed.count() > 0 && s.event.stats.has_value() == stats && !s.event.recall);
        if (stats) CHECK(s.event.stats->distance_computations > 0 || s.event.stats->nodes_visited > 0);
        log->searches.clear();
    };
    const ObserveOptions as{"it", 0};
    SearchOptions filtered;
    filtered.predicate = [](std::uint64_t id) { return id < 3; };

    HnswIndex h(d, Metric::L2);
    h.add_batch(ids, data);
    const auto before = h.search(query, 10);
    h.observe(log, as);
    SearchStats mine;
    SearchOptions so;
    so.stats = &mine;
    CHECK(same_results(h.search(query, 10, 64, so), before));
    CHECK(mine.ef == 64 && log->searches.at(0).event.stats->distance_computations == mine.distance_computations);  // the caller still gets its own
    last("hnsw", "search", 10, 10, true);
    (void)h.search(query, 10);
    last("hnsw", "search", 10, 10, true);
    CHECK(h.search(query, 10, 64, filtered).size() == 3);
    last("hnsw", "search", 10, 3, true);
    SearchOptions scored;
    scored.diversity = 0.5;  // a search of its own inside: reported once
    (void)h.search(query, 10, 64, scored);
    CHECK(log->searches.size() == 1);
    log->searches.clear();
    (void)h.search_batch(std::span<const float>(data).first(5 * d), 4, 64, 2);
    CHECK(log->searches.size() == 1 && log->searches[0].event.queries == 5);
    last("hnsw", "search_batch", 4, 20, false);
    const std::size_t near = h.search_range(query, 6.0f).size();
    log->searches.clear();
    (void)h.search_range(query, 6.0f, 1000);
    last("hnsw", "search_range", 1000, near, false);
    CHECK(h.search(query, 0).empty());
    CHECK(log->searches.size() == 1);
    log->searches.clear();
    h.observe(nullptr);
    (void)h.search(query, 10);
    CHECK(log->searches.empty());

    FlatIndex f(d, Metric::L2);
    f.add_batch(ids, data);
    f.observe(log, as);
    log->ops.clear();
    (void)f.search(query, 10);
    last("flat", "search", 10, 10, true);
    (void)f.search_batch(std::span<const float>(data).first(3 * d), 4, 1);
    CHECK(log->searches.size() == 1 && log->searches[0].event.queries == 3);
    last("flat", "search_batch", 4, 12, false);
    (void)f.search_range(query, 6.0f, 1000);
    last("flat", "search_range", 1000, near, false);

    Dir dir;
    std::filesystem::create_directories(dir.path);
    DiskIndex::build(dir.str() + "/d.idx", ids, data, d, Metric::L2, {});
    const auto disk = DiskIndex::open(dir.str() + "/d.idx");
    disk->observe(log, as);
    DiskSearchStats ds;
    (void)disk->search(query, 10, {}, {}, &ds);
    CHECK(ds.blocks_read > 0);
    last("disk", "search", 10, 10, true);
    (void)disk->search_batch(std::span<const float>(data).first(3 * d), 4);
    CHECK(log->searches.size() == 1 && log->searches[0].event.queries == 3);
    last("disk", "search_batch", 4, 12, false);

    SparseIndex s;
    s.observe(log, as);
    for (std::uint64_t i = 0; i < 20; ++i) s.add(i, SparseVector{{std::uint32_t(i % 4)}, {1.0f}});
    (void)s.search(SparseVector{{1, 2}, {1.0f, 1.0f}}, 7);
    last("sparse", "search", 7, 7, true);

    MultiVectorIndex mv(4, Metric::Cosine);
    for (std::uint64_t i = 0; i < 30; ++i) mv.add(i, random_rows(rng, 12));
    mv.observe(log, as);
    (void)mv.search(random_rows(rng, 8), 5);
    last("multivector", "search", 5, 5, true);
}

TEST(observe, ob04_every_change_is_reported_once) {
    std::mt19937 rng(8102);
    const Rows v = random_rows(rng, 8), many = random_rows(rng, 8 * 40);
    std::vector<std::uint64_t> ids(40);
    std::iota(ids.begin(), ids.end(), 100);
    const auto log = std::make_shared<Recorder>();
    const auto dense = [&](auto& x) {
        x.observe(log);
        x.add(1, v);
        x.add(2, v, Metadata{}.set("t", std::int64_t(1)));
        CHECK_THROWS_AS(std::exception, x.add(1, v));
        CHECK_THROWS_AS(std::exception, x.add(3, Rows(7)));
        CHECK(log->line() == "add:1 add:1 add:0! add:0!");
        x.add_batch(ids, many);
        CHECK(!x.remove(999) && x.remove(1) && !x.update(1, v) && x.update(2, v) && x.upsert(2, v) != x.upsert(1, v));
        CHECK(log->line() == "add_batch:40 remove:0 remove:1 update:0 update:1 upsert:1 upsert:1");
        const std::vector<std::uint64_t> some = {100, 101, 5000};
        CHECK(x.remove_batch(some) == 2 && x.set_metadata(1, Metadata{}.set("t", std::int64_t(5))) && !x.set_metadata(5000, Metadata{}));
        CHECK(x.set_metadata_where(Filter::eq("t", 5), Metadata{}.set("t", std::int64_t(6))) == 1 && x.set_metadata_where(Filter::eq("t", 5), Metadata{}) == 0);
        CHECK(x.remove_where(Filter::eq("t", 6)) == 1 && x.remove_where(Filter::eq("t", 6)) == 0);
        CHECK(log->line() == "remove_batch:2 set_metadata:1 set_metadata:0 set_metadata_where:1 set_metadata_where:0 remove_where:1 remove_where:0");
    };
    HnswParams hp;
    hp.quantization.codec = CodecKind::SQ8;
    HnswIndex h(8, Metric::L2, hp);
    dense(h);
    const std::string live = std::to_string(h.size());
    h.train_codec();
    (void)h.compact();
    (void)h.reorder();
    (void)h.upkeep();
    (void)h.rebuild();
    const std::string upkept = log->line();
    CHECK(has(upkept, "train_codec:" + live + " compact:" + live + " reorder:" + live + " upkeep:") && has(upkept, " rebuild:" + live));
    h.set_auto_compact(0.05);
    for (std::uint64_t id = 102; id < 110; ++id) CHECK(h.remove(id));
    CHECK(has(log->line(), "compact:"));  // compactions made on the way are reported as well
    FlatIndex f(8, Metric::L2, Schema::dynamic(), {}, IvfParams{4});
    dense(f);
    f.train_lists();
    (void)f.rebuild();
    CHECK(log->line() == "train_lists:39 rebuild:39");
    SparseIndex s;
    s.observe(log);
    const SparseVector sv{{1, 5}, {1.0f, 2.0f}};
    s.add(1, sv);
    CHECK_THROWS_AS(std::exception, s.add(1, sv));
    CHECK(!s.remove(7) && !s.update(7, sv) && s.update(1, sv) && !s.set_metadata(7, Metadata{}) && s.set_metadata(1, Metadata{}));
    (void)s.upsert(2, sv);
    CHECK(s.remove_batch(std::vector<std::uint64_t>{2, 3}) == 1);
    s.compact();
    CHECK(s.remove_where(Filter::all()) == 1 && s.remove_where(Filter::all()) == 0);
    CHECK(log->line() == "add:1 add:0! remove:0 update:0 update:1 set_metadata:0 set_metadata:1 upsert:1 remove_batch:1 compact:1 remove_where:1 remove_where:0");
    MultiVectorIndex mv(4, Metric::L2);
    mv.observe(log);
    mv.add(1, random_rows(rng, 8));
    (void)mv.upsert(1, random_rows(rng, 12));
    CHECK(!mv.remove(2) && mv.remove(1));
    (void)mv.rebuild();
    CHECK(has(log->line(), "add:1 upsert:1 remove:0 remove:1 rebuild:0"));
}

TEST(observe, ob05_recall_is_sampled) {
    std::mt19937 rng(8103);
    const std::size_t n = 3000, d = 32;
    const Rows data = random_rows(rng, n * d);
    std::vector<std::uint64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    HnswIndex h(d, Metric::L2);
    h.add_batch(ids, data);
    const auto log = std::make_shared<Recorder>();
    h.observe(log, {"", 4});
    std::vector<Rows> queries;
    for (int i = 0; i < 40; ++i) queries.push_back(random_rows(rng, d));
    double said = 0, truth = 0;
    std::size_t sampled = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto found = h.search(queries[i], 10, 10);
        const auto& e = log->searches.back().event;
        CHECK(e.recall.has_value() == (i % 4 == 0));
        CHECK(e.stats->strategy == Strategy::ForceGraph && e.results == 10);  // of the search, not of the check
        if (!e.recall) continue;
        SearchOptions exact;
        exact.strategy = Strategy::ForceExact;
        h.observe(nullptr);
        const auto best = h.search(queries[i], 10, 10, exact);
        h.observe(log, {"", 4});
        std::size_t good = 0;
        for (const auto& r : found) good += std::any_of(best.begin(), best.end(), [&](const SearchResult& b) { return b.id == r.id; });
        said += *e.recall, truth += double(good) / 10, ++sampled;
    }
    CHECK(sampled == 10 && std::abs(said - truth) < 1e-9 && truth < 10);  // (ef 10: not perfect)
    // Ties with the k-th count, and nothing to find is found.
    CHECK(detail::recall_of({{5, 1.0f}}, {{6, 1.0f}}) == 1.0 && detail::recall_of({}, {}) == 1.0 && detail::recall_of({}, {{6, 1.0f}}) == 0.0);
    CHECK(detail::recall_of({{1, 0.5f}, {2, 3.0f}}, {{1, 0.5f}, {3, 1.0f}}) == 0.5);
    // Not for searches cut short, or re-scored.
    h.observe(log, {"", 1});
    std::atomic<bool> stop{true};
    SearchOptions cut;
    cut.cancel = &stop;
    (void)h.search(queries[0], 10, 500, cut);
    CHECK(!log->searches.back().event.recall && log->searches.back().event.stats->stopped_early);
    SearchOptions diverse;
    diverse.diversity = 0.5;
    (void)h.search(queries[0], 10, 10, diverse);
    CHECK(!log->searches.back().event.recall);
    SearchOptions target;
    target.target_recall = 0.9;
    (void)h.search(queries[0], 10, 10, target);
    CHECK(log->searches.back().event.recall.has_value());
    // An inverted file: every list is compared.
    FlatIndex f(d, Metric::L2, Schema::dynamic(), {}, IvfParams{32});
    f.add_batch(ids, data);
    f.train_lists();
    f.observe(log, {"", 1});
    SearchOptions one, all;
    one.probes = 1;
    all.probes = 32;
    (void)f.search(queries[0], 10, one);
    CHECK(log->searches.back().event.recall && *log->searches.back().event.recall < 1.0);
    (void)f.search(queries[0], 10, all);
    CHECK(log->searches.back().event.recall == 1.0);
    MultiVectorIndex mv(4, Metric::Cosine);
    for (std::uint64_t i = 0; i < 50; ++i) mv.add(i, random_rows(rng, 12));
    mv.observe(log, {"", 1});
    (void)mv.search(random_rows(rng, 8), 5);
    CHECK(log->searches.back().event.recall == 1.0);
    SparseIndex s;  // exact already
    s.add(1, SparseVector{{1}, {1.0f}});
    s.observe(log, {"", 1});
    (void)s.search(SparseVector{{1}, {1.0f}}, 5);
    CHECK(!log->searches.back().event.recall);
}

TEST(observe, ob06_failures_on_either_side) {
    std::mt19937 rng(8104);
    HnswIndex h(4, Metric::L2);
    const auto log = std::make_shared<Recorder>();
    h.observe(log);
    CHECK_THROWS_AS(std::invalid_argument, h.search(Rows(3), 5));
    CHECK(log->searches.size() == 1 && log->searches[0].event.failed && log->searches[0].event.results == 0);
    CHECK_THROWS_AS(std::invalid_argument, h.search_batch(Rows(7), 5));
    CHECK_THROWS_AS(std::invalid_argument, h.search_range(Rows(3), 1.0f));
    CHECK(log->searches.size() == 3 && log->searches[2].event.failed);
    // An observer that throws changes nothing for the caller.
    struct Bad : Observer {
        void on_search(const SearchEvent&) override { throw std::runtime_error("no"); }
        void on_operation(const OperationEvent&) override { throw 7; }
    };
    h.observe(std::make_shared<Bad>());
    h.add(1, Rows(4, 1.0f));
    CHECK(h.search(Rows(4, 1.0f), 5).size() == 1);
    CHECK_THROWS_AS(std::invalid_argument, h.search(Rows(3), 5));
    CHECK(h.remove(1));
    // Calls made while an exception is being handled are not failures.
    h.observe(log);
    log->ops.clear();
    struct Late {
        HnswIndex& h;
        ~Late() { h.add(9, Rows(4, 2.0f)); }
    };
    try {
        const Late late{h};
        throw std::runtime_error("elsewhere");
    } catch (const std::runtime_error&) {
    }
    CHECK(log->line() == "add:1");
    // Several observers, a null one among them.
    const auto other = std::make_shared<Recorder>();
    h.observe(std::make_shared<ObserverList>(std::vector<std::shared_ptr<Observer>>{log, nullptr, other}));
    log->searches.clear();
    (void)h.search(Rows(4, 1.0f), 5);
    (void)h.remove(9);
    CHECK(log->searches.size() == 1 && other->searches.size() == 1 && log->line() == "remove:1" && other->line() == "remove:1");
    CHECK_THROWS_AS(std::invalid_argument, MetricsObserver(nullptr));
    CHECK_THROWS_AS(std::invalid_argument, LogObserver(nullptr));
}

TEST(observe, ob07_the_log_and_checkpoints) {
    Dir dir;
    const auto log = std::make_shared<Recorder>();
    const auto flushed = [&] {
        const std::lock_guard<std::mutex> l(log->mutex);
        std::uint64_t n = 0;
        for (const auto& o : log->ops) n += o.operation == "log_sync" ? o.bytes : 0;
        return n;
    };
    {
        DurableOptions o;
        o.durability = Durability::Synced;
        const auto h = HnswIndex::open_durable(dir.str(), 4, Metric::L2, {}, Schema::dynamic(), o);
        h->observe(log, {"d"});
        CHECK(h->unsynced_log_bytes() == 0);
        h->add(1, Rows(4, 1.0f));
        CHECK(h->unsynced_log_bytes() == 0 && log->count("log_sync") == 1 && flushed() > 16);
        CHECK(log->ops[0].operation == "log_sync" && log->ops[1].operation == "add" && log->ops[0].kind == "hnsw" && log->ops[0].name == "d");
        (void)h->checkpoint();
        CHECK(log->count("checkpoint") == 1);
        wal_faults::fail_sync_after = 0;
        CHECK_THROWS_AS(std::exception, h->add(2, Rows(4, 2.0f)));
        wal_faults::disarm();
        CHECK(log->ops[log->ops.size() - 1].failed && log->ops[log->ops.size() - 2].failed);
    }
    DurableOptions o;
    o.durability = Durability::Buffered;
    CollectionOptions co;
    co.dim = 4;
    co.durability = o;
    Dir other;
    const auto c = Collection::open(other.str(), co);
    log->ops.clear();
    c->observe(log);
    CHECK(c->unsynced_log_bytes() == 0);
    Document d;
    d.vector = Rows(4, 1.0f);
    c->add(1, d);
    const std::uint64_t one = c->unsynced_log_bytes();
    c->add(2, d);
    CHECK(one > 0 && c->unsynced_log_bytes() > one);
    const std::uint64_t waiting = c->unsynced_log_bytes();
    (void)c->checkpoint();  // flushes the segment it closes
    CHECK(c->unsynced_log_bytes() == 0 && flushed() == waiting);
    CHECK(log->line() == "add:1 add:1 checkpoint:1");
    // Not durable: nothing waits.
    CHECK(Collection(CollectionOptions{}).unsynced_log_bytes() == 0 && HnswIndex(4, Metric::L2).unsynced_log_bytes() == 0);
    CHECK(FlatIndex(4, Metric::L2).unsynced_log_bytes() == 0 && SparseIndex().unsynced_log_bytes() == 0);
    // The background flusher reports as well.
    Dir third;
    o.durability = Durability::Grouped;
    o.group_interval = std::chrono::milliseconds(5);
    const auto s = SparseIndex::open_durable(third.str(), Schema::dynamic(), o);
    log->ops.clear();
    s->observe(log);
    s->add(1, SparseVector{{1}, {1.0f}});
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (s->unsynced_log_bytes() > 0 && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK(s->unsynced_log_bytes() == 0);
}

TEST(observe, ob08_collections) {
    std::mt19937 rng(8105);
    CollectionOptions o;
    o.dim = 8;
    o.sparse = true;
    o.string_ids = true;
    o.vectors = {{"title", 4, Metric::L2, false, {}}};
    Collection c(o);
    const auto log = std::make_shared<Recorder>();
    c.observe(log, {"docs"});
    for (std::uint64_t i = 0; i < 300; ++i) {
        Document d;
        d.vector = random_rows(rng, 8);
        d.vectors["title"] = random_rows(rng, 4);
        d.text = "common word" + std::to_string(i % 7);
        d.sparse = SparseVector{{std::uint32_t(i % 5)}, {1.0f}};
        d.metadata.set("g", std::int64_t(i % 6));
        const std::string key = "k" + std::to_string(i);
        if (i % 2) c.add(key, d);
        else (void)c.upsert(key, d);
    }
    CHECK(log->ops.size() == 300 && log->ops[0].operation == "upsert" && log->ops[1].operation == "add" && log->ops[0].kind == "collection" && log->ops[0].name == "docs");
    log->ops.clear();
    CollectionQuery q;
    q.vector = random_rows(rng, 8);
    (void)c.search(q, 5);
    CHECK(log->searches.size() == 1);
    const SearchStats dense = *log->searches[0].event.stats;
    CHECK(dense.strategy == Strategy::ForceGraph && dense.ef == 64 && dense.distance_computations > 0);
    q.vector.clear();
    q.text = "common";
    (void)c.search(q, 5);
    const SearchStats text = *log->searches[1].event.stats;
    CHECK(text.ef == 0);
    q.sparse = SparseVector{{2}, {1.0f}};
    q.vectors["title"] = random_rows(rng, 4);
    (void)c.search(q, 5);
    const SearchStats all = *log->searches[2].event.stats;  // the text is searched first, but the graph tells how
    CHECK(all.strategy == Strategy::ForceGraph && all.ef == 64 && all.distance_computations + all.nodes_visited > text.distance_computations + text.nodes_visited);
    log->searches.clear();
    (void)c.recommend({{Collection::id_of("k1")}, {}}, 4);
    (void)c.search_groups(q, {"g", 3, 2});
    CHECK(log->searches.size() == 2 && log->searches[0].call == "recommend" && log->searches[0].event.results == 4 && log->searches[1].call == "search_groups" && log->searches[1].event.results == 6);
    CHECK_THROWS_AS(std::exception, c.search(CollectionQuery{}, 5));
    CHECK(log->searches.back().event.failed);
    log->ops.clear();
    CHECK(c.remove("k3") && !c.remove("k3") && c.set_metadata("k4", Metadata{}.set("g", std::int64_t(9))) && c.remove_where(Filter::eq("g", 9)) == 1);
    CHECK(c.set_metadata_where(Filter::eq("g", 1), Metadata{}.set("g", std::int64_t(2))) > 0 && c.set_metadata_where(Filter::eq("g", 1), Metadata{}) == 0);
    CHECK(c.remove_batch(std::vector<std::uint64_t>{Collection::id_of("k5"), 1}) == 1 && !c.remove(77));
    CHECK(!c.set_metadata(77, Metadata{}));
    CHECK(has(log->line(), "remove:1 remove:0 set_metadata:1 remove_where:1 set_metadata_where:"));
    // Maintenance: the round, and what it did.
    CHECK(c.remove_where(Filter::lt("g", 4)) > 100);
    log->ops.clear();
    const MaintenanceReport r = c.maintain();
    CHECK(r.upkept && log->count("upkeep") == 2 && log->count("maintain") == 1 && log->ops.back().items == r.notes.size());
    // Tenants' calls are the collection's.
    CollectionOptions to;
    to.dim = 4;
    to.tenant_field = "org";
    to.string_ids = true;
    Collection t(to);
    t.observe(log);
    log->ops.clear();
    log->searches.clear();
    auto a = t.tenant("a");
    Document d;
    d.vector = Rows(4, 1.0f);
    a.add("x", d);
    (void)a.upsert("x", d);
    CollectionQuery tq;
    tq.vector = Rows(4, 1.0f);
    CHECK(a.search(tq, 3).size() == 1 && log->searches.size() == 1);
    CHECK(a.remove("x") && !a.remove("x") && a.clear() == 0);
    CHECK(log->line() == "add:1 upsert:1 remove:1 remove:0 remove_where:0");
}

TEST(observe, ob09_metrics_and_logs) {
    std::mt19937 rng(8106);
    const auto metrics = std::make_shared<Metrics>();
    std::vector<std::string> lines;
    const auto write = [&](const std::string& s) { lines.push_back(s); };
    // Nothing here counts as slow, even if a busy machine stops the test for a moment (a CI
    // run on Windows logged a call that took over 100 ms, rightly, and failed).
    CHECK(LogObserver::Options().slow_search == std::chrono::milliseconds(100) && LogObserver::Options().slow_change == std::chrono::milliseconds(100));
    const LogObserver::Options patient{std::chrono::hours(1), std::chrono::hours(1)};
    HnswIndex h(8, Metric::L2);
    h.observe(std::make_shared<ObserverList>(std::vector<std::shared_ptr<Observer>>{std::make_shared<MetricsObserver>(metrics), std::make_shared<MetricsObserver>(metrics),
                                                                                    std::make_shared<LogObserver>(write, patient)}),
              {"a \"b\"", 2});
    for (std::uint64_t i = 0; i < 50; ++i) h.add(i, random_rows(rng, 8));
    for (int i = 0; i < 6; ++i) (void)h.search(random_rows(rng, 8), 3);
    (void)h.search_batch(random_rows(rng, 32), 3);
    CHECK_THROWS_AS(std::exception, h.search(Rows(2), 3));
    CHECK_THROWS_AS(std::exception, h.add(1, Rows(8)));
    const Metrics::Labels me = {{"index", "a \"b\""}, {"kind", "hnsw"}};
    const auto with = [&](std::initializer_list<std::pair<std::string, std::string>> more) {
        Metrics::Labels l = me;
        l.insert(l.end(), more);
        return l;
    };
    // (Each counted twice: two observers.)
    CHECK(metrics->value("hnsw_lite_search_seconds", with({{"call", "search"}})) == 14);
    CHECK(metrics->value("hnsw_lite_searches_total", with({{"call", "search"}, {"strategy", "graph"}, {"outcome", "ok"}})) == 12);
    CHECK(metrics->value("hnsw_lite_searches_total", with({{"call", "search"}, {"strategy", "none"}, {"outcome", "failed"}})) == 2);
    CHECK(metrics->value("hnsw_lite_searches_total", with({{"call", "search_batch"}, {"strategy", "none"}, {"outcome", "ok"}})) == 8);
    CHECK(metrics->value("hnsw_lite_search_results_total", me) == 60 && metrics->value("hnsw_lite_search_ef", me) == 12);
    CHECK(metrics->value("hnsw_lite_search_recall", me) == 6 && metrics->quantile("hnsw_lite_search_recall", me, 0.5) > 0.99);
    CHECK(metrics->value("hnsw_lite_operations_total", with({{"operation", "add"}, {"outcome", "ok"}})) == 100);
    CHECK(metrics->value("hnsw_lite_operations_total", with({{"operation", "add"}, {"outcome", "failed"}})) == 2);
    CHECK(metrics->value("hnsw_lite_operation_items_total", with({{"operation", "add"}})) == 100);
    CHECK(has(metrics->prometheus(), "# HELP hnsw_lite_search_seconds How long searches took.\n") && Json::valid(metrics->otlp_json()));
    // Only what went wrong, was slow or is rare is logged.
    CHECK(lines.size() == 2 && has(lines[0], "\"event\":\"search\"") && has(lines[0], "\"outcome\":\"failed\"") && has(lines[1], "\"call\":\"add\""));
    lines.clear();
    h.observe(std::make_shared<LogObserver>(write, LogObserver::Options{std::chrono::nanoseconds(0), std::chrono::nanoseconds(0)}), {"x", 1});
    (void)h.search(random_rows(rng, 8), 3);
    CHECK(h.remove(3));
    (void)h.compact();
    CHECK(lines.size() == 3 && has(lines[0], "\"strategy\":\"graph\"") && has(lines[0], "\"recall\":1") && has(lines[1], "\"call\":\"remove\"") && has(lines[2], "\"call\":\"compact\",") && has(lines[2], "\"items\":49"));
    h.observe(std::make_shared<LogObserver>(write));
    lines.clear();
    std::atomic<bool> stop{true};
    SearchOptions cut;
    cut.cancel = &stop;
    (void)h.search(random_rows(rng, 8), 3, 64, cut);
    (void)h.compact();
    CHECK(lines.size() == 2 && has(lines[0], "\"outcome\":\"stopped\"") && has(lines[1], "compact"));
    for (const std::string& s : lines) CHECK(Json::valid(s) && !has(s, "\n"));
}

TEST(observe, ob10_from_many_threads) {
    std::mt19937 rng(8107);
    HnswIndex h(8, Metric::L2);
    for (std::uint64_t i = 0; i < 300; ++i) h.add(i, random_rows(rng, 8));
    const auto metrics = std::make_shared<Metrics>();
    h.observe(std::make_shared<MetricsObserver>(metrics), {"m", 10});
    std::vector<Rows> queries;
    for (int i = 0; i < 8; ++i) queries.push_back(random_rows(rng, 8));
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < 4; ++t)
        threads.emplace_back([&, t] {
            for (std::size_t i = 0; i < 100; ++i) (void)h.search(queries[(t + i) % 8], 5);
        });
    threads.emplace_back([&] {
        for (std::uint64_t i = 1000; i < 1100; ++i) h.add(i, queries[i % 8]);
    });
    threads.emplace_back([&] {
        for (int i = 0; i < 50; ++i) CHECK(Json::valid(metrics->otlp_json()));
    });
    for (std::thread& t : threads) t.join();
    CHECK(metrics->value("hnsw_lite_search_seconds", {{"index", "m"}, {"kind", "hnsw"}, {"call", "search"}}) == 400);
    CHECK(metrics->value("hnsw_lite_search_recall", {{"index", "m"}, {"kind", "hnsw"}}) == 40);
    // The observer changed again and again while it is in use: each event goes to one of them, whole.
    const auto a = std::make_shared<Recorder>(), b = std::make_shared<Recorder>();
    h.observe(a, {"a"});
    threads.clear();
    std::atomic<bool> done{false};
    for (std::size_t t = 0; t < 3; ++t)
        threads.emplace_back([&, t] {
            for (std::size_t i = 0; i < 200; ++i) (void)h.search(queries[(t + i) % 8], 5);
        });
    std::thread swapper([&] {
        for (int i = 0; !done; ++i) h.observe(i % 2 ? a : b, {i % 2 ? "a" : "b"});
    });
    for (std::thread& t : threads) t.join();
    done = true;
    swapper.join();
    CHECK(a->searches.size() + b->searches.size() == 600);
    for (const auto& s : a->searches) CHECK(s.name == "a");
    for (const auto& s : b->searches) CHECK(s.name == "b");
}

TEST(observe, ob11_out_of_memory) {
    if constexpr (!HNSW_ALLOC_HOOK) SKIP("allocation hook disabled under sanitizers");
    // Wherever memory runs out, the call either works or fails as it would unobserved,
    // and later calls and events are whole.
    std::mt19937 rng(8108);
    HnswIndex h(4, Metric::L2);
    for (std::uint64_t i = 0; i < 30; ++i) h.add(i, random_rows(rng, 4));
    const auto metrics = std::make_shared<Metrics>();
    h.observe(std::make_shared<MetricsObserver>(metrics), {"name long enough not to be stored in place", 1});
    const Rows q = random_rows(rng, 4);
    const auto want = h.search(q, 5);
    for (long n = 0; n < 200; ++n) {
        metrics->clear();
        std::vector<SearchResult> got;
        alloc_hook::fail_after(n);
        try {
            got = h.search(q, 5);
            alloc_hook::disarm();
            CHECK(same_results(got, want));
        } catch (const std::bad_alloc&) {
            alloc_hook::disarm();
        }
        (void)h.search(q, 5);
        CHECK(Json::valid(metrics->otlp_json()));
        const double seen = metrics->value("hnsw_lite_search_seconds", {{"index", "name long enough not to be stored in place"}, {"kind", "hnsw"}, {"call", "search"}});
        CHECK(seen == 1 || seen == 2);
    }
}

TEST(observe, ob12_names_sizes_and_what_is_not_finite) {
    Metrics m;
    // Names as Prometheus has them; labels have no colon.
    for (const char* good : {"a", "_a", "a:b", "Z9_"}) m.add(good, {{"l_9", "x"}}, 1);
    for (const char* bad : {"", "9a", "a-b", "a b", "\xC3\xA9", "a{"}) CHECK_THROWS_AS(std::invalid_argument, m.add(bad, {}, 1));
    for (const char* bad : {"", "9", "a:b", "a-b"}) CHECK_THROWS_AS(std::invalid_argument, m.add("ok", {{bad, "x"}}, 1));
    // One kind each, described before its first value.
    CHECK_THROWS_AS(std::invalid_argument, m.set("a", {{"l_9", "x"}}, 1));
    CHECK_THROWS_AS(std::invalid_argument, m.describe("a", "too late"));
    CHECK_THROWS_AS(std::invalid_argument, m.describe("9", "no name"));
    CHECK_THROWS_AS(std::invalid_argument, m.describe("h", "", "", {1, 1}));
    CHECK_THROWS_AS(std::invalid_argument, m.describe("h", "", "", {double(kInf)}));
    m.describe("h", "", "By", {1, 2.5});
    m.describe("h", "again, before a value", "By", {1, 2.5});
    m.describe("unused", "nothing yet");
    for (const double v : {0.5, 1.0, 2.0, 1e9}) m.observe("h", {}, v);
    const std::string text = m.prometheus();
    CHECK(has(text, "h_bucket{le=\"1\"} 2\nh_bucket{le=\"2.5\"} 3\nh_bucket{le=\"+Inf\"} 4\n") && has(text, "h_count 4\n") && !has(text, "unused"));
    m.set("g", {{"s", "+"}}, kInf);
    m.set("g", {{"s", "-"}}, -double(kInf));
    m.set("g", {{"s", "n"}}, kNaN);
    const std::string otlp = m.otlp_json({{"a", "1"}, {"b", "2"}});
    CHECK(Json::valid(otlp) && has(otlp, "\"Infinity\"") && has(otlp, "\"-Infinity\"") && has(otlp, "\"NaN\"") && has(otlp, "\"explicitBounds\":[1,2.5]") && has(otlp, "\"bucketCounts\":[\"2\",\"1\",\"1\"]"));
    CHECK_THROWS_AS(std::invalid_argument, MetricsObserver{nullptr});
    CHECK_THROWS_AS(std::invalid_argument, LogObserver{nullptr});
    // The bytes a log wrote, and searches of every outcome.
    std::vector<std::string> lines;
    LogObserver log([&](const std::string& s) { lines.push_back(s); }, {std::chrono::nanoseconds(0), std::chrono::nanoseconds(0)});
    OperationEvent sync;
    sync.operation = "log_sync";
    sync.bytes = 4096;
    log.on_operation(sync);
    sync.failed = true;
    sync.bytes = 0;
    log.on_operation(sync);
    CHECK(lines.size() == 2 && has(lines[0], "\"bytes\":4096") && has(lines[0], "\"outcome\":\"ok\"") && !has(lines[1], "bytes") && has(lines[1], "\"outcome\":\"failed\""));
    const auto metrics = std::make_shared<Metrics>();
    MetricsObserver counts(metrics);
    SearchEvent e;
    e.kind = "hnsw";
    e.call = "search";
    e.stats = SearchStats{};
    for (const Strategy s : {Strategy::Auto, Strategy::ForceExact, Strategy::ForceAcorn, Strategy::ForceGraph}) {
        e.stats->strategy = s;
        e.stats->stopped_early = s == Strategy::ForceAcorn;
        counts.on_search(e);
        log.on_search(e);
    }
    const std::string all = metrics->prometheus();
    CHECK(has(all, "outcome=\"ok\",strategy=\"none\"") && has(all, "outcome=\"ok\",strategy=\"exact\"") && has(all, "outcome=\"stopped\",strategy=\"acorn\"") && has(all, "outcome=\"ok\",strategy=\"graph\"") && lines.size() == 6);
    for (const std::string& s : lines) CHECK(Json::valid(s));
}

TEST(observe, ob13_every_metric_is_described_and_counts_work_of_all_kinds) {
    auto m = std::make_shared<Metrics>();
    MultiVectorIndex x(4, Metric::Cosine);
    for (std::uint64_t id = 0; id < 300; ++id) x.add(id, flatten(random_vectors(3, 4, unsigned(id) + 1)));
    x.observe(std::make_shared<MetricsObserver>(m), {"docs", 0});
    x.add(1000, std::vector<float>(4, 1.0f));
    SearchStats st;
    SearchOptions o;
    o.stats = &st;
    o.strategy = Strategy::ForceGraph;
    CHECK(x.search(std::vector<float>(8, 0.5f), 5, o).size() == 5);
    CHECK(st.nodes_visited > 0 && st.nodes_visited <= 2 * 901 && st.distance_computations > 0);  // of two vectors' searches
    const std::string page = m->prometheus();
    std::set<std::string> described;
    std::istringstream lines(page);
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("# HELP ", 0) == 0) described.insert(line.substr(7, line.find(' ', 7) - 7));
        if (line.empty() || line[0] == '#') continue;
        std::string name = line.substr(0, line.find_first_of("{ "));
        for (const char* end : {"_bucket", "_sum", "_count"})
            if (const std::string e = end; name.size() > e.size() && name.compare(name.size() - e.size(), e.size(), e) == 0 && described.count(name.substr(0, name.size() - e.size()))) name.resize(name.size() - e.size());
        if (!described.count(name)) std::cerr << "    not described: " << name << "\n";
        CHECK(described.count(name) == 1);
    }
    CHECK(described.count("hnsw_lite_operations_total") == 1);
}

TEST(observe, ob14_a_range_search_without_a_limit) {
    // k was the largest 64-bit number, which readers of JSON with double numbers change.
    struct K : Observer {
        std::vector<std::size_t> seen;
        void on_search(const SearchEvent& e) override { seen.push_back(e.k); }
    };
    const auto k = std::make_shared<K>();
    HnswIndex h(2, Metric::L2);
    FlatIndex f(2, Metric::L2);
    const std::vector<float> v{1.0f, 0.0f};
    h.add(1, v);
    f.add(1, v);
    h.observe(k);
    f.observe(k);
    CHECK(h.search_range(v, 1.0f).size() == 1 && f.search_range(v, 1.0f).size() == 1);
    CHECK(h.search_range(v, 1.0f, 5).size() == 1 && f.search_range(v, 1.0f, 5).size() == 1);
    CHECK(k->seen == (std::vector<std::size_t>{0, 0, 5, 5}));
}
