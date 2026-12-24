/**
 * @file observe.cpp
 * @brief Metrics, their export formats, and the observers that come with the library.
 */
#include "observe.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace vecdb {

namespace {

/// The shortest text that reads back as the same number, whatever the locale.
std::string number(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "+Inf" : "-Inf";
    char buf[40];
    if (std::abs(v) < 1e15 && v == std::floor(v)) {
        const auto r = std::to_chars(buf, buf + sizeof buf, static_cast<long long>(v));
        return std::string(buf, r.ptr);
    }
    for (int digits = 6; digits <= 17; ++digits) {  // (std::to_chars for doubles is missing from older libc++)
        std::snprintf(buf, sizeof buf, "%.*g", digits, v);
        for (char* c = buf; *c; ++c)
            if (*c == ',') *c = '.';
        double back = 0;
        std::string text(buf);
        try {
            std::size_t used = 0;
            back = std::stod(text, &used);
            if (used != text.size()) break;  // a locale with another decimal point: 17 digits, below
        } catch (const std::out_of_range&) {
            break;  // a subnormal
        }
        if (back == v) return text;
    }
    std::snprintf(buf, sizeof buf, "%.17g", v);
    for (char* c = buf; *c; ++c)
        if (*c == ',') *c = '.';
    return buf;
}

/// Quoted for JSON. Bytes that are not UTF-8 are replaced, as JSON must be UTF-8.
std::string json(std::string_view s) {
    std::string out = "\"";
    for (std::size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"' || c == '\\') (out += '\\') += char(c);
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", unsigned(c));
            out += buf;
        } else if (c < 0x80) out += char(c);
        else {
            const std::size_t n = c >= 0xF0 && c < 0xF5 ? 4 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xC2 && c < 0xE0 ? 2 : 0;
            bool good = n != 0 && i + n <= s.size();
            for (std::size_t j = 1; good && j < n; ++j) good = (static_cast<unsigned char>(s[i + j]) & 0xC0) == 0x80;
            if (good && n == 3) {  // neither overlong nor half of a surrogate pair
                const unsigned char d = static_cast<unsigned char>(s[i + 1]);
                good = !(c == 0xE0 && d < 0xA0) && !(c == 0xED && d >= 0xA0);
            } else if (good && n == 4) {
                const unsigned char d = static_cast<unsigned char>(s[i + 1]);
                good = !(c == 0xF0 && d < 0x90) && !(c == 0xF4 && d >= 0x90);
            }
            if (good) out.append(s.substr(i, n)), i += n - 1;
            else out += "\xEF\xBF\xBD";
        }
    }
    return out + "\"";
}

const std::vector<double>& seconds_bounds() {
    static const std::vector<double> b = {0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10};
    return b;
}

bool valid_name(std::string_view s, bool colon) {
    if (s.empty() || (s[0] >= '0' && s[0] <= '9')) return false;
    return std::all_of(s.begin(), s.end(), [&](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || (colon && c == ':');
    });
}

/// {a="x",b="y"}, with `extra` ready-made at the end.
std::string label_text(const Metrics::Labels& labels, const std::string& extra = "") {
    if (labels.empty() && extra.empty()) return "";
    std::string out = "{";
    for (const auto& [k, v] : labels) {
        if (out.size() > 1) out += ',';
        out += k + "=\"";
        for (const char c : v) {
            if (c == '\\' || c == '"') (out += '\\') += c;
            else if (c == '\n') out += "\\n";
            else out += c;
        }
        out += '"';
    }
    if (!extra.empty()) (out += out.size() > 1 ? "," : "") += extra;
    return out + "}";
}

std::string attributes(const Metrics::Labels& labels) {
    std::string out = "[";
    for (const auto& [k, v] : labels) {
        if (out.size() > 1) out += ',';
        out += "{\"key\":" + json(k) + ",\"value\":{\"stringValue\":" + json(v) + "}}";
    }
    return out + "]";
}

const char* strategy_name(Strategy s) {
    switch (s) {
        case Strategy::ForceExact: return "exact";
        case Strategy::ForceAcorn: return "acorn";
        case Strategy::ForceGraph: return "graph";
        default: return "none";  // an empty index: nothing ran
    }
}

double seconds(std::chrono::nanoseconds t) { return std::chrono::duration<double>(t).count(); }

}  // namespace

// ---------------------------------------------------------------- Metrics

Metrics::Labels Metrics::sorted(const Labels& labels) {
    Labels l = labels;
    std::sort(l.begin(), l.end());
    for (std::size_t i = 0; i < l.size(); ++i)
        if (!valid_name(l[i].first, false) || (i > 0 && l[i].first == l[i - 1].first))
            throw std::invalid_argument("Metrics: invalid or repeated label name: " + l[i].first);
    return l;
}

Metrics::Series& Metrics::series(std::string_view name, const Labels& labels, Kind kind) {
    auto it = families_.find(name);
    if (it == families_.end()) {
        if (!valid_name(name, true)) throw std::invalid_argument("Metrics: invalid name: " + std::string(name));
        it = families_.emplace(std::string(name), Family{}).first;
    }
    Family& f = it->second;
    if (f.kind != Kind::None && f.kind != kind) throw std::invalid_argument("Metrics: " + std::string(name) + " is another kind of metric");
    Labels key = sorted(labels);
    if (f.kind == Kind::None && kind == Kind::Histogram && f.bounds.empty()) f.bounds = seconds_bounds();
    const auto [s, fresh] = f.series.try_emplace(std::move(key));
    if (fresh && kind == Kind::Histogram) {
        try {
            s->second.buckets.resize(f.bounds.size() + 1);
        } catch (...) {
            f.series.erase(s);
            throw;
        }
    }
    f.kind = kind;
    return s->second;
}

void Metrics::add(std::string_view name, const Labels& labels, double amount) {
    if (!(amount >= 0) || !std::isfinite(amount)) throw std::invalid_argument("Metrics::add: a counter only grows");
    const std::lock_guard<std::mutex> l(mutex_);
    series(name, labels, Kind::Counter).value += amount;
}

void Metrics::set(std::string_view name, const Labels& labels, double value) {
    const std::lock_guard<std::mutex> l(mutex_);
    series(name, labels, Kind::Gauge).value = value;
}

void Metrics::observe(std::string_view name, const Labels& labels, double value) {
    if (std::isnan(value)) return;  // no bucket holds it, and it would spoil the sum for good
    const std::lock_guard<std::mutex> l(mutex_);
    Series& s = series(name, labels, Kind::Histogram);
    const std::vector<double>& bounds = families_.find(name)->second.bounds;
    ++s.buckets[std::size_t(std::lower_bound(bounds.begin(), bounds.end(), value) - bounds.begin())];
    ++s.count;
    s.value += value;
}

void Metrics::describe(std::string_view name, std::string help, std::string unit, std::vector<double> bounds) {
    if (!valid_name(name, true)) throw std::invalid_argument("Metrics: invalid name: " + std::string(name));
    for (std::size_t i = 0; i < bounds.size(); ++i)
        if (!std::isfinite(bounds[i]) || (i > 0 && bounds[i] <= bounds[i - 1])) throw std::invalid_argument("Metrics::describe: bucket bounds must be finite and ascending");
    const std::lock_guard<std::mutex> l(mutex_);
    const auto it = families_.find(name);
    if (it != families_.end() && it->second.kind != Kind::None) throw std::invalid_argument("Metrics::describe: " + std::string(name) + " has values already");
    Family& f = it != families_.end() ? it->second : families_[std::string(name)];
    f.help = std::move(help);
    f.unit = std::move(unit);
    f.bounds = std::move(bounds);
}

double Metrics::value(std::string_view name, const Labels& labels) const {
    const std::lock_guard<std::mutex> l(mutex_);
    const auto f = families_.find(name);
    if (f == families_.end()) return 0;
    const auto s = f->second.series.find(sorted(labels));
    if (s == f->second.series.end()) return 0;
    return f->second.kind == Kind::Histogram ? double(s->second.count) : s->second.value;
}

double Metrics::quantile(std::string_view name, const Labels& labels, double q) const {
    const std::lock_guard<std::mutex> l(mutex_);
    const auto f = families_.find(name);
    if (f == families_.end() || f->second.kind != Kind::Histogram || !(q >= 0 && q <= 1)) return std::numeric_limits<double>::quiet_NaN();
    const auto it = f->second.series.find(sorted(labels));
    if (it == f->second.series.end()) return std::numeric_limits<double>::quiet_NaN();
    const Series& s = it->second;
    const std::vector<double>& bounds = f->second.bounds;
    const double rank = q * double(s.count);
    double before = 0;
    for (std::size_t i = 0; i < bounds.size(); ++i) {  // as Prometheus' histogram_quantile(): evenly spread within a bucket
        const double here = double(s.buckets[i]);
        if (here > 0 && before + here >= rank) {
            const double low = i ? bounds[i - 1] : std::min(0.0, bounds[0]);
            return low + (bounds[i] - low) * std::max(0.0, rank - before) / here;
        }
        before += here;
    }
    return bounds.back();  // beyond the last bound: all that is known
}

std::string Metrics::prometheus() const {
    const std::lock_guard<std::mutex> l(mutex_);
    std::string out;
    for (const auto& [name, f] : families_) {
        if (f.kind == Kind::None) continue;
        if (!f.help.empty()) {
            out += "# HELP " + name + " ";
            for (const char c : f.help) out += c == '\\' ? std::string("\\\\") : c == '\n' ? std::string("\\n") : std::string(1, c);
            out += '\n';
        }
        out += "# TYPE " + name + (f.kind == Kind::Counter ? " counter\n" : f.kind == Kind::Gauge ? " gauge\n" : " histogram\n");
        for (const auto& [labels, s] : f.series) {
            if (f.kind != Kind::Histogram) {
                out += name + label_text(labels) + " " + number(s.value) + "\n";
                continue;
            }
            std::uint64_t below = 0;
            for (std::size_t i = 0; i < s.buckets.size(); ++i) {
                below += s.buckets[i];
                const std::string le = "le=\"" + (i < f.bounds.size() ? number(f.bounds[i]) : std::string("+Inf")) + "\"";
                out += name + "_bucket" + label_text(labels, le) + " " + std::to_string(below) + "\n";
            }
            out += name + "_sum" + label_text(labels) + " " + number(s.value) + "\n";
            out += name + "_count" + label_text(labels) + " " + std::to_string(s.count) + "\n";
        }
    }
    return out;
}

std::string Metrics::otlp_json(const Labels& resource) const {
    const std::lock_guard<std::mutex> l(mutex_);
    const auto nanos = [](std::chrono::system_clock::time_point t) {
        return "\"" + std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count()) + "\"";
    };
    const std::string start = nanos(since_), now = nanos(std::chrono::system_clock::now());
    const auto finite = [](double v) { return std::isfinite(v) ? number(v) : json(number(v) == "+Inf" ? "Infinity" : number(v) == "-Inf" ? "-Infinity" : "NaN"); };  // as protobuf's JSON has them
    std::string out = "{\"resourceMetrics\":[{\"resource\":{\"attributes\":" + attributes(resource) + "},\"scopeMetrics\":[{\"scope\":{\"name\":\"hnsw_lite\"},\"metrics\":[";
    bool first = true;
    for (const auto& [name, f] : families_) {
        if (f.kind == Kind::None) continue;
        if (!std::exchange(first, false)) out += ',';
        out += "{\"name\":" + json(name) + ",\"description\":" + json(f.help) + ",\"unit\":" + json(f.unit) + ",\"" +
               (f.kind == Kind::Counter ? "sum" : f.kind == Kind::Gauge ? "gauge" : "histogram") + "\":{\"dataPoints\":[";
        bool first_point = true;
        for (const auto& [labels, s] : f.series) {
            if (!std::exchange(first_point, false)) out += ',';
            out += "{\"attributes\":" + attributes(labels) + ",\"startTimeUnixNano\":" + start + ",\"timeUnixNano\":" + now;
            if (f.kind == Kind::Histogram) {
                out += ",\"count\":\"" + std::to_string(s.count) + "\",\"sum\":" + finite(s.value) + ",\"bucketCounts\":[";
                for (std::size_t i = 0; i < s.buckets.size(); ++i) out += (i ? ",\"" : "\"") + std::to_string(s.buckets[i]) + "\"";
                out += "],\"explicitBounds\":[";
                for (std::size_t i = 0; i < f.bounds.size(); ++i) out += (i ? "," : "") + number(f.bounds[i]);
                out += "]}";
            } else {
                out += ",\"asDouble\":" + finite(s.value) + "}";
            }
        }
        out += "]";
        if (f.kind != Kind::Gauge) out += ",\"aggregationTemporality\":2";  // cumulative
        if (f.kind == Kind::Counter) out += ",\"isMonotonic\":true";
        out += "}}";
    }
    return out + "]}]}]}";
}

void Metrics::clear() {
    const std::lock_guard<std::mutex> l(mutex_);
    for (auto& [name, f] : families_) f.series.clear(), f.kind = Kind::None;
    since_ = std::chrono::system_clock::now();
}

// ---------------------------------------------------------------- observers

MetricsObserver::MetricsObserver(std::shared_ptr<Metrics> metrics) : metrics_(std::move(metrics)) {
    if (!metrics_) throw std::invalid_argument("MetricsObserver: no metrics given");
    const auto describe = [&](const char* name, const char* help, const char* unit = "", std::vector<double> bounds = {}) {
        try {
            metrics_->describe(name, help, unit, std::move(bounds));
        } catch (const std::invalid_argument&) {  // another observer described it, and it has values
        }
    };
    describe("hnsw_lite_search_seconds", "How long searches took.", "s");
    describe("hnsw_lite_search_distances", "Distances computed per search.", "", {10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000, 10000000});
    describe("hnsw_lite_search_ef", "Beam width of graph searches.", "", {16, 32, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096});
    describe("hnsw_lite_search_recall", "Recall of the searches sampled, against an exact scan.", "", {0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1});
    describe("hnsw_lite_searches_total", "Searches, by strategy and outcome (ok, stopped, failed).");
    describe("hnsw_lite_search_results_total", "Results returned.");
    describe("hnsw_lite_operation_seconds", "How long changes and upkeep took.", "s");
    describe("hnsw_lite_operations_total", "Changes and upkeep, by operation and outcome.");
    describe("hnsw_lite_operation_items_total", "Vectors or documents changed, or gone through.");
    describe("hnsw_lite_log_synced_bytes_total", "Bytes of the write-ahead log flushed to disk.", "By");
}

void MetricsObserver::on_search(const SearchEvent& e) {
    const Metrics::Labels labels = {{"index", std::string(e.name)}, {"kind", std::string(e.kind)}};
    Metrics::Labels detailed = labels;
    detailed.emplace_back("call", std::string(e.call));
    metrics_->observe("hnsw_lite_search_seconds", detailed, seconds(e.elapsed));
    detailed.emplace_back("strategy", e.stats ? strategy_name(e.stats->strategy) : "none");
    detailed.emplace_back("outcome", e.failed ? "failed" : e.stats && e.stats->stopped_early ? "stopped" : "ok");
    metrics_->add("hnsw_lite_searches_total", detailed, double(e.queries));
    metrics_->add("hnsw_lite_search_results_total", labels, double(e.results));
    if (e.stats) {
        metrics_->observe("hnsw_lite_search_distances", labels, double(e.stats->distance_computations));
        if (e.stats->ef) metrics_->observe("hnsw_lite_search_ef", labels, double(e.stats->ef));
    }
    if (e.recall) metrics_->observe("hnsw_lite_search_recall", labels, *e.recall);
}

void MetricsObserver::on_operation(const OperationEvent& e) {
    Metrics::Labels labels = {{"index", std::string(e.name)}, {"kind", std::string(e.kind)}};
    if (e.operation == "log_sync") metrics_->add("hnsw_lite_log_synced_bytes_total", labels, double(e.bytes));
    labels.emplace_back("operation", std::string(e.operation));
    metrics_->observe("hnsw_lite_operation_seconds", labels, seconds(e.elapsed));
    metrics_->add("hnsw_lite_operation_items_total", labels, double(e.items));
    labels.emplace_back("outcome", e.failed ? "failed" : "ok");
    metrics_->add("hnsw_lite_operations_total", labels);
}

LogObserver::LogObserver(std::function<void(const std::string&)> line, Options options) : line_(std::move(line)), options_(options) {
    if (!line_) throw std::invalid_argument("LogObserver: no function given");
}

void LogObserver::write(const std::string& line) {
    const std::lock_guard<std::mutex> l(mutex_);
    line_(line);
}

namespace {
std::string line_start(const char* event, std::string_view name, std::string_view kind, std::string_view call, std::chrono::nanoseconds elapsed) {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    return "{\"time_ms\":" + std::to_string(ms) + ",\"event\":\"" + event + "\",\"index\":" + json(name) + ",\"kind\":" + json(kind) + ",\"call\":" + json(call) +
           ",\"elapsed_us\":" + std::to_string(elapsed.count() / 1000);
}
}  // namespace

void LogObserver::on_search(const SearchEvent& e) {
    const bool stopped = e.stats && e.stats->stopped_early;
    if (!e.failed && !stopped && e.elapsed < options_.slow_search) return;
    std::string out = line_start("search", e.name, e.kind, e.call, e.elapsed) + ",\"outcome\":\"" + (e.failed ? "failed" : stopped ? "stopped" : "ok") +
                      "\",\"k\":" + std::to_string(e.k) + ",\"queries\":" + std::to_string(e.queries) + ",\"results\":" + std::to_string(e.results);
    if (e.stats)
        out += std::string(",\"strategy\":\"") + strategy_name(e.stats->strategy) + "\",\"ef\":" + std::to_string(e.stats->ef) +
               ",\"distances\":" + std::to_string(e.stats->distance_computations) + ",\"visited\":" + std::to_string(e.stats->nodes_visited);
    if (e.recall) out += ",\"recall\":" + number(*e.recall);
    write(out + "}");
}

void LogObserver::on_operation(const OperationEvent& e) {
    static constexpr std::string_view small[] = {"add", "update", "upsert", "remove", "set_metadata", "log_sync"};
    const bool minor = std::find(std::begin(small), std::end(small), e.operation) != std::end(small);
    if (!e.failed && minor && e.elapsed < options_.slow_change) return;
    std::string out = line_start("operation", e.name, e.kind, e.operation, e.elapsed) + ",\"outcome\":\"" + (e.failed ? "failed" : "ok") + "\",\"items\":" + std::to_string(e.items);
    if (e.bytes) out += ",\"bytes\":" + std::to_string(e.bytes);
    write(out + "}");
}

void ObserverList::on_search(const SearchEvent& e) {
    for (const auto& o : observers_)
        if (o) o->on_search(e);
}

void ObserverList::on_operation(const OperationEvent& e) {
    for (const auto& o : observers_)
        if (o) o->on_operation(e);
}

double detail::recall_of(const std::vector<SearchResult>& found, const std::vector<SearchResult>& exact) {
    if (exact.empty()) return 1.0;
    std::size_t good = 0;
    for (const SearchResult& r : found) good += r.distance <= exact.back().distance;
    return double(std::min(good, exact.size())) / double(exact.size());
}

}  // namespace vecdb
