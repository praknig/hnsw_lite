/**
 * @file observe.h
 * @brief Seeing what indexes do while they run: a call for every search and change, metrics
 *        in Prometheus' and OpenTelemetry's formats, and structured logs.
 *
 * Give an index or a collection an Observer (observe()), and it reports each search (how
 * long, how many distances, how wide a beam, whether a deadline cut it short, and for a
 * sample of them the recall) and each change and piece of upkeep (additions, removals,
 * compactions, rebuilds, checkpoints, flushes of the write-ahead log):
 *
 *     auto metrics = std::make_shared<Metrics>();
 *     index.observe(std::make_shared<MetricsObserver>(metrics), {.name = "articles"});
 *     ...
 *     std::string page = metrics->prometheus();   // serve it under /metrics
 *
 * Without an observer all of this costs one relaxed atomic load per call.
 */
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "filter.h"
#include "search_result.h"

namespace vecdb {

/// One search, finished (or failed).
struct SearchEvent {
    std::string_view name;             ///< the index's (ObserveOptions::name)
    std::string_view kind;             ///< "hnsw", "flat", "disk", "sparse", "multivector" or "collection"
    std::string_view call;             ///< "search", "search_batch", "search_range", "search_groups" or "recommend"
    std::chrono::nanoseconds elapsed{0};
    std::size_t k = 0;
    std::size_t queries = 1;           ///< of a batch: how many
    std::size_t results = 0;           ///< of all of them together
    bool failed = false;               ///< it threw an exception
    /// What the search did. A collection's: the work of all its sides, the rest as the
    /// first graph searched has it. Empty for batches, range searches, failed
    /// searches and the calls made of several searches.
    std::optional<SearchStats> stats;
    std::optional<double> recall;      ///< if this one was sampled (ObserveOptions::recall_every)
};

/// One change, or piece of upkeep, finished (or failed).
struct OperationEvent {
    std::string_view name;       ///< the index's
    std::string_view kind;
    /// The function's name ("add", "remove_where", "compact", "checkpoint", ...), or
    /// "log_sync": the write-ahead log flushed to disk.
    std::string_view operation;
    std::chrono::nanoseconds elapsed{0};
    std::size_t items = 1;       ///< vectors or documents added, removed or gone through
    std::uint64_t bytes = 0;     ///< log_sync: how many were flushed
    bool failed = false;
};

/// Receives events. Calls come from whichever thread did the work, several at once: be
/// quick and thread-safe. The index may be locked during a call, so do not use it from
/// there. Exceptions are swallowed: watching a search never breaks it.
class Observer {
public:
    virtual ~Observer() = default;
    virtual void on_search(const SearchEvent&) {}
    virtual void on_operation(const OperationEvent&) {}
};

struct ObserveOptions {
    std::string name;               ///< tells this index from others in events and metrics
    /// Measure the recall of every Nth search (0: none): it is repeated as an exact scan, and
    /// the shares compared. That one search then takes as long as both. HnswIndex, FlatIndex and
    /// MultiVectorIndex only (not collections, sparse or disk indexes); not for searches
    /// re-scored by modifiers or diversity.
    std::size_t recall_every = 0;
};

/// Counters, gauges and histograms, each split by labels, and their two export formats.
/// Thread-safe.
class Metrics {
public:
    using Labels = std::vector<std::pair<std::string, std::string>>;

    /// Adds to a counter (which only grows: a negative or non-finite amount throws
    /// std::invalid_argument).
    void add(std::string_view name, const Labels& labels = {}, double amount = 1.0);
    /// Sets a gauge.
    void set(std::string_view name, const Labels& labels, double value);
    /// Counts a value into a histogram.
    void observe(std::string_view name, const Labels& labels, double value);
    /// A metric's help text and unit ("s", "By"; empty: none), and for a histogram the upper
    /// bounds of its buckets (ascending; the default suits durations in seconds: 100 µs to
    /// 10 s, two or three to a decade). Before its first value; std::invalid_argument
    /// afterwards, or for bounds not ascending. All of these throw std::invalid_argument for
    /// a name Prometheus does not allow, or one used for two kinds of metric.
    void describe(std::string_view name, std::string help, std::string unit = "", std::vector<double> bounds = {});

    /// A series' current value: a counter's or gauge's, or how many values a histogram
    /// counted. 0 if there is none.
    double value(std::string_view name, const Labels& labels = {}) const;
    /// The value below which `q` (0 to 1) of a histogram's values lie, estimated from its
    /// buckets. NaN if it has none.
    double quantile(std::string_view name, const Labels& labels, double q) const;

    /// Everything, in Prometheus' text format (also read by VictoriaMetrics, Grafana Agent,
    /// the OpenTelemetry collector): serve it as `text/plain; version=0.0.4`.
    std::string prometheus() const;
    /// Everything, as an OpenTelemetry export request (OTLP) in JSON: POST it to a
    /// collector's /v1/metrics. `resource` describes this process (service.name, ...).
    std::string otlp_json(const Labels& resource = {}) const;
    void clear();

private:
    enum class Kind { None, Counter, Gauge, Histogram };
    struct Series {
        double value = 0;                    // or, of a histogram, the sum
        std::vector<std::uint64_t> buckets;  // one more than the bounds
        std::uint64_t count = 0;
    };
    struct Family {
        Kind kind = Kind::None;
        std::string help, unit;
        std::vector<double> bounds;
        std::map<Labels, Series> series;
    };
    Series& series(std::string_view name, const Labels& labels, Kind kind);
    static Labels sorted(const Labels& labels);

    mutable std::mutex mutex_;
    std::map<std::string, Family, std::less<>> families_;
    std::chrono::system_clock::time_point since_ = std::chrono::system_clock::now();
};

/// Counts every event into Metrics (each labelled index and kind):
///  - hnsw_lite_search_seconds (by call), hnsw_lite_search_distances, hnsw_lite_search_ef,
///    hnsw_lite_search_recall (histograms); hnsw_lite_searches_total (also by call, strategy and
///    outcome: ok, stopped, failed), hnsw_lite_search_results_total;
///  - hnsw_lite_operation_seconds (by operation), hnsw_lite_operations_total (by operation
///    and outcome), hnsw_lite_operation_items_total (by operation), hnsw_lite_log_synced_bytes_total.
class MetricsObserver : public Observer {
public:
    /// Throws std::invalid_argument for a null pointer.
    explicit MetricsObserver(std::shared_ptr<Metrics> metrics);
    void on_search(const SearchEvent& event) override;
    void on_operation(const OperationEvent& event) override;

private:
    std::shared_ptr<Metrics> metrics_;
};

/// Writes events as lines of JSON to a function of yours (a file, a logging library).
class LogObserver : public Observer {
public:
    struct Options {
        /// Searches that took at least this long are logged; failed and cut short ones always.
        std::chrono::nanoseconds slow_search = std::chrono::milliseconds(100);
        /// Changes to single vectors and flushes of the log are logged when they took this
        /// long or failed; everything else (batches, compactions, checkpoints, ...) always.
        std::chrono::nanoseconds slow_change = std::chrono::milliseconds(100);
    };
    /// `line` is called with one line at a time, never from two threads at once, without a
    /// newline. Throws std::invalid_argument for an empty function.
    explicit LogObserver(std::function<void(const std::string& line)> line) : LogObserver(std::move(line), Options()) {}
    LogObserver(std::function<void(const std::string& line)> line, Options options);
    void on_search(const SearchEvent& event) override;
    void on_operation(const OperationEvent& event) override;

private:
    void write(const std::string& line);
    std::function<void(const std::string&)> line_;
    Options options_;
    std::mutex mutex_;
};

/// Passes every event on to several observers, in order.
class ObserverList : public Observer {
public:
    explicit ObserverList(std::vector<std::shared_ptr<Observer>> observers) : observers_(std::move(observers)) {}
    void on_search(const SearchEvent& event) override;
    void on_operation(const OperationEvent& event) override;

private:
    std::vector<std::shared_ptr<Observer>> observers_;
};

namespace detail {

/// The observer an index has, if any.
class Observed {
public:
    explicit Observed(const char* kind) : kind_(kind) {}
    void set(std::shared_ptr<Observer> observer, ObserveOptions options) {
        std::shared_ptr<const Target> t;
        if (observer) t = std::make_shared<const Target>(Target{std::move(observer), std::move(options)});  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        const std::lock_guard<std::mutex> l(mutex_);
        target_ = std::move(t);
        on_.store(target_ != nullptr, std::memory_order_release);
    }
    struct Target {
        std::shared_ptr<Observer> observer;
        ObserveOptions options;
    };
    std::shared_ptr<const Target> target() const {
        if (!on_.load(std::memory_order_relaxed)) return nullptr;
        const std::lock_guard<std::mutex> l(mutex_);
        return target_;
    }
    const char* kind() const { return kind_; }
    /// Whether the search about to run is one whose recall to measure.
    bool sample(std::size_t every) const { return every != 0 && searches_.fetch_add(1, std::memory_order_relaxed) % every == 0; }

private:
    const char* kind_;
    std::atomic<bool> on_{false};
    mutable std::mutex mutex_;
    std::shared_ptr<const Target> target_;
    mutable std::atomic<std::uint64_t> searches_{0};
};

/// Times one call from here to the end of the scope, then reports it. Declared before any
/// lock is taken, it reports after they are released. A call made by another one on the same
/// index is part of that one if it has the same name (an overload, a helper), is a change
/// larger ones are made of (an upsert's update), or a search in a search.
class Timed {
public:
    Timed(const Observed& observed, std::string_view call) noexcept : observed_(&observed), call_(call), outer_(innermost()) {
        target_ = observed.target();
        if (!target_) return;
        for (const Timed* t = outer_; t; t = t->outer_)
            if (t->observed_ == observed_ && (t->call_ == call_ || is_step(call_) || (t->search_ && is_search(call_)))) {
                target_.reset();
                return;
            }
        search_ = is_search(call_);
        exceptions_ = std::uncaught_exceptions();
        innermost() = this;
        linked_ = true;
        start_ = std::chrono::steady_clock::now();
    }
    ~Timed() {
        if (!target_) return;
        stop();
        if (linked_) innermost() = outer_;  // GCOVR_EXCL_BR_LINE: always, with a target
        const bool failed = std::uncaught_exceptions() > exceptions_;
        try {
            if (search_) {
                event.name = target_->options.name;
                event.kind = observed_->kind();
                event.call = call_;
                event.elapsed = *elapsed_;
                event.failed = failed;
                target_->observer->on_search(event);
            } else {
                OperationEvent e;
                e.name = target_->options.name;
                e.kind = observed_->kind();
                e.operation = call_;
                e.elapsed = *elapsed_;
                e.items = failed ? 0 : items;
                e.bytes = bytes;
                e.failed = failed;
                target_->observer->on_operation(e);
            }
        } catch (...) {  // an observer's failure is its own
        }
    }
    Timed(const Timed&) = delete;
    Timed& operator=(const Timed&) = delete;

    explicit operator bool() const { return target_ != nullptr; }
    /// Ends the time measured (what follows is not part of the call).
    void stop() {
        if (!elapsed_) elapsed_ = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start_);
    }
    const ObserveOptions& options() const { return target_->options; }
    /// A change that found nothing to do.
    bool none() {
        items = 0;
        return false;
    }

    std::size_t items = 1;
    std::uint64_t bytes = 0;
    SearchEvent event;  // a search's: what is not filled in at the end

private:
    static bool is_search(std::string_view call) { return call.substr(0, 6) == "search" || call == "recommend"; }
    static bool is_step(std::string_view call) { return call == "add" || call == "update" || call == "remove" || call == "remove_batch"; }
    static const Timed*& innermost() {
        thread_local const Timed* t = nullptr;
        return t;
    }
    const Observed* observed_;
    std::string_view call_;
    const Timed* outer_;
    std::shared_ptr<const Observed::Target> target_;
    std::chrono::steady_clock::time_point start_{};
    std::optional<std::chrono::nanoseconds> elapsed_;
    int exceptions_ = 0;
    bool search_ = false, linked_ = false;
};

/// The share of the exact results a search found, by distance: a tie with the k-th counts.
double recall_of(const std::vector<SearchResult>& found, const std::vector<SearchResult>& exact);

/// Runs `search(options)`, which returns results and fills options.stats, reporting it if
/// the index is observed, and measuring its recall if that is due (`sampled`: it can be).
template <class Search>
std::vector<SearchResult> observed_search(const Observed& observed, std::size_t k, const SearchOptions& options, Search&& search, bool sampled = true) {
    Timed timed(observed, "search");
    if (!timed) return search(options);
    SearchStats stats;
    SearchOptions with = options;
    with.stats = &stats;
    timed.event.k = k;
    auto results = search(with);
    timed.stop();
    if (options.stats) *options.stats = stats;
    timed.event.stats = stats;
    timed.event.results = results.size();
    if (sampled && observed.sample(timed.options().recall_every) && !stats.stopped_early && !options.modifiers && !options.diversity) {
        with.strategy = Strategy::ForceExact;
        with.target_recall.reset();
        if (std::string_view(observed.kind()) == "flat") with.probes = std::numeric_limits<std::size_t>::max();  // every list
        try {
            const auto exact = search(with);
            if (!stats.stopped_early) timed.event.recall = recall_of(results, exact);  // GCOVR_EXCL_BR_LINE: timing decides
        } catch (...) {  // the search itself went well: its results stand
        }
    }
    return results;
}

}  // namespace detail

}  // namespace vecdb
