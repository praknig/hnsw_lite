# Observability

What an index does while it runs: a call for every search and change, metrics for Prometheus and OpenTelemetry, structured logs. All of it is in `observe.h`, needs nothing else, and costs nothing measurable until you turn it on.

## Metrics in three lines

```cpp
auto metrics = std::make_shared<vecdb::Metrics>();
collection.observe(std::make_shared<vecdb::MetricsObserver>(metrics), {.name = "articles"});
...
std::string page = metrics->prometheus();  // serve it under /metrics
```

`observe()` exists on `HnswIndex`, `FlatIndex`, `SparseIndex`, `MultiVectorIndex`, `DiskIndex` and `Collection`. Several of them can share one `Metrics`; their `name` tells them apart. `observe(nullptr)` turns it off. It can be called at any time, while searches run. (The [embedded server](server.md) serves `/metrics` by itself.)

| Metric | Kind | Split by (besides `index`, `kind`) |
| --- | --- | --- |
| `hnsw_lite_search_seconds` | histogram | `call`: `search`, `search_batch`, `search_range`, `search_groups`, `recommend` |
| `hnsw_lite_searches_total` | counter | `call`, `strategy` (`graph`, `acorn`, `exact`; `none`: batches, range and group searches, sparse and disk indexes, collection searches without a dense vector, empty indexes, failed searches), `outcome` (`ok`, `stopped`: by a deadline or cancel flag, `failed`) |
| `hnsw_lite_search_results_total` | counter | |
| `hnsw_lite_search_distances` | histogram | (single searches) |
| `hnsw_lite_search_ef` | histogram | (single searches of a graph) |
| `hnsw_lite_search_recall` | histogram | (only with `recall_every`) |
| `hnsw_lite_operation_seconds` | histogram | `operation`: `add`, `add_batch`, `update`, `upsert`, `remove`, `remove_batch`, `remove_where`, `set_metadata`, `set_metadata_where`, `train_codec`, `train_lists`, `compact`, `reorder`, `upkeep`, `rebuild`, `checkpoint`, `maintain`, `log_sync` |
| `hnsw_lite_operations_total` | counter | `operation`, `outcome` |
| `hnsw_lite_operation_items_total` | counter | `operation` |
| `hnsw_lite_log_synced_bytes_total` | counter | |

A batch counts as one call, and as many searches as it has queries.

`Metrics` can hold your own numbers as well: `add()` for counters, `set()` for gauges, `observe()` for histograms, `describe()` for help texts, units and bucket bounds. `value()` and `quantile()` read them back. For example, sampled before each scrape:

```cpp
metrics->set("articles_documents", {}, double(collection.size()));
metrics->set("articles_log_lag_bytes", {}, double(collection.unsynced_log_bytes()));
```

`unsynced_log_bytes()`, on everything that can be durable, is how much of the write-ahead log a power failure now would lose.

## OpenTelemetry

`metrics->otlp_json({{"service.name", "shop"}})` is an export request in OTLP's JSON form: POST it to a collector's `/v1/metrics` with `Content-Type: application/json`. (A collector can also scrape the Prometheus page.)

## Recall of live searches

With `ObserveOptions::recall_every = 1000`, every thousandth search is repeated as an exact scan, and the share of the true nearest neighbors it had found goes into `hnsw_lite_search_recall`. This is for `search` on an `HnswIndex`, `FlatIndex` or `MultiVectorIndex`; searches of collections, sparse and disk indexes, batches and range searches are not measured. The caller of that one search waits for the scan as well (from a millisecond per 100,000 short vectors to some 30 at 768 dimensions), so choose the number accordingly. Searches cut short, and those re-scored by modifiers or diversity, are not measured.

## Logs

`LogObserver` writes one line of JSON per event worth a line: searches that were slow, stopped or failed; every batch, compaction, rebuild and checkpoint; small changes that were slow or failed.

```cpp
index.observe(std::make_shared<vecdb::LogObserver>([](const std::string& line) { std::clog << line << '\n'; }), {.name = "articles"});
```

```json
{"time_ms":1766563200000,"event":"search","index":"articles","kind":"hnsw","call":"search","elapsed_us":131072,"outcome":"stopped","k":10,"queries":1,"results":10,"strategy":"graph","ef":64,"distances":18211,"visited":1802}
```

`k` is 0 for a range search without `max_results`.

`LogObserver::Options` sets what is slow: `slow_search`, and `slow_change` for changes to one vector and flushes of the log (100 ms each by default). `ObserverList` passes events on to several observers, for metrics and logs together.

## Your own observer

Derive from `Observer` for anything else (traces, your metrics library):

```cpp
struct Spans : vecdb::Observer {
    void on_search(const vecdb::SearchEvent& e) override { /* e.elapsed, e.stats->distance_computations, ... */ }
    void on_operation(const vecdb::OperationEvent& e) override { /* e.operation, e.items, e.failed */ }
};
```

Calls come from the thread that did the work, several at once, right after it. The index may still be locked by a larger operation around it, so do not call the index from an observer, and be quick. What an observer throws is swallowed.
