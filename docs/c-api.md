# The C interface, and other languages

[`include/hnsw_lite_c.h`](../include/hnsw_lite_c.h) is a small, stable C interface to the
library: any language that can call a C function can use hnsw-lite. The bindings for
[Rust](../bindings/rust), [Go](../bindings/go) and [Node.js](../bindings/node) are built on
it. ([Python](python.md) has its own, which is more complete.) The C interface has HNSW and flat
indexes and collections; `DiskIndex`, and `SparseIndex` and `MultiVectorIndex` on their own, are not in it.

- [Building it](#building-it)
- [In C](#in-c)
- [Rust, Go and Node.js](#rust-go-and-nodejs)
- [Settings](#settings): of indexes and collections
- [Documents](#documents), [filters](#filters), [searches](#searches)
- [Collection operations](#collection-operations), [index operations](#index-operations)
- [What stays the same](#what-stays-the-same)

## Building it

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DHNSW_LITE_BUILD_C=ON -DHNSW_LITE_BUILD_TOOLS=OFF
cmake --build build --target hnsw_lite_c      # libhnsw_lite_c.so, .dylib or hnsw_lite_c.dll
cmake --install build --prefix /usr/local     # also the header and hnsw_lite_c.pc for pkg-config
cc program.c $(pkg-config --cflags --libs hnsw_lite_c)
```

The shared library needs nothing but the C++ runtime, and shows only its `hnsw_lite_…`
functions. The same functions are in the static library, `hnsw_lite`, as well.

## In C

```c
#include <hnsw_lite_c.h>

hnsw_lite_index* index = NULL;
if (hnsw_lite_index_create(HNSW_LITE_HNSW, 768, HNSW_LITE_COSINE, "{\"M\": 24}", &index) != HNSW_LITE_OK)
    fprintf(stderr, "%s\n", hnsw_lite_last_error());

hnsw_lite_index_add(index, 42, vector, 768, "{\"lang\": \"en\", \"year\": 2024}");

uint64_t ids[10];
float distances[10];
size_t count;
hnsw_lite_index_search(index, query, 768, 10, 0, "{\"filter\": {\"lang\": \"en\"}}", ids, distances, &count);
hnsw_lite_index_free(index);
```

There are two kinds of object. An **index** holds vectors with IDs and metadata; its most
used functions take arrays. A **collection** holds documents (vectors, text, metadata) and
does everything through one function, with JSON in and out:

```c
hnsw_lite_collection* docs = NULL;
hnsw_lite_collection_open("/data/docs", "{\"dim\": 2}", &docs);

char* result = NULL;
hnsw_lite_collection_call(docs, "search",
    "{\"vector\": [0.1, 0.2], \"text\": \"wireless headphones\", \"k\": 5}", &result);
/* {"hits":[{"id":7,"score":0.032,"vector_rank":1,...}],"stopped_early":false} */
hnsw_lite_string_free(result);
hnsw_lite_collection_free(docs);
```

- **More functions** are described in the header: `hnsw_lite_index_open()` (durable),
  `hnsw_lite_index_save()`, `hnsw_lite_index_save_mapped()` and `hnsw_lite_index_load()`,
  `hnsw_lite_index_add_batch()` and `hnsw_lite_index_search_batch()`; for one vector
  `hnsw_lite_index_upsert()`, `_remove()`, `_contains()`, `_get_vector()`, `_get_metadata()` and
  `_set_metadata()`; `hnsw_lite_index_size()` and `_dim()`; `hnsw_lite_collection_save()`
  and `hnsw_lite_collection_load()`; and for [metrics](observability.md)
  `hnsw_lite_index_observe()`, `hnsw_lite_collection_observe()` and `hnsw_lite_metrics()`.
- **Errors.** Every function that can fail returns a status, `HNSW_LITE_OK` being 0. The
  others are `INVALID_ARGUMENT`, `NOT_POSSIBLE` (not in this state), `BAD_FILE`, `FAILED`
  (files, disk space) and `OUT_OF_MEMORY`; `hnsw_lite_last_error()` says exactly what was
  wrong, per thread. A failed call changes nothing, unless said otherwise, and leaves its results as they were.
- **Memory.** Strings returned through a `char**` are freed with `hnsw_lite_string_free()`,
  objects with their own `…_free()`. Nothing else is to be freed.
- **Threads.** Everything may be called from several threads at once, also on one object;
  only `…_free()` must be the last call on it.
- **JSON** is read strictly: an unknown or misspelled member is an error that names it, not
  ignored. IDs are 64-bit integers; a language whose numbers are doubles (JavaScript) must
  read and write those above 2^53 as integers.

## Rust, Go and Node.js

```rust
// bindings/rust: builds the library itself with CMake; no other dependencies
let index = Index::hnsw(768, Metric::Cosine, r#"{"M": 24}"#)?;
index.add(42, &vector, r#"{"lang": "en"}"#)?;
for hit in index.search(&query, 10, 0, r#"{"filter": {"lang": "en"}}"#)? { println!("{} {}", hit.id, hit.distance); }
```

```go
// bindings/go: cgo, finds the installed library with pkg-config
index, err := hnswlite.NewIndex(hnswlite.HNSW, 768, hnswlite.Cosine, map[string]any{"M": 24})
err = index.Add(42, vector, map[string]any{"lang": "en"})
hits, err := index.Search(query, 10, &hnswlite.SearchOptions{Filter: map[string]any{"lang": "en"}})
```

```js
// bindings/node: a native addon; searches run off the main thread and return promises
const { Index, Collection } = require('hnsw-lite');
const index = new Index({ dim: 768, metric: 'cosine', M: 24 });
index.add(42, vector, { lang: 'en' });
const hits = await index.search(query, { k: 10, filter: { lang: 'en' } });
```

Each has a README of its own, with how to build and test it.

## Settings

Of an **index** (`options`; everything is optional):

| Member | Default | |
|---|---|---|
| `M`, `ef_construction`, `seed`, `repair_on_remove`, `colocate_links` | 16, 200, 42, true, false | HNSW: [the graph](user-guide.md) |
| `ivf` | | flat: `{"lists": 100, "probes": 8, "train_after": 10000}` |
| `quantization` | none | `{"codec": "sq8", "rerank": true, "rerank_factor": 4, "train_after": …, "truncate_to": …, "keep_full_vectors": …, "pq_subspaces": …, "originals": "exact"}`. Codecs: `none`, `sq8`, `float16`, `bfloat16`, `binary`, `rabitq`, `rabitq2`, `rabitq4`, `pq`, `pq4`. Originals: `exact`, `float16`, `none` |
| `schema` | dynamic | `{"strict": false, "fields": {"year": "int", "price": "float", "ok": "bool", "lang": "keyword", "labels": "tags"}}` |
| `durability` | `"grouped"` | durable ones: `"buffered"`, `"grouped"`, `"synced"`, or `{"mode": "grouped", "group_interval_ms": 10, "keep_snapshots": 2}` |

Of a **collection**:

| Member | Default | |
|---|---|---|
| `dim` | 0 | values per vector; 0: no vectors |
| `metric` | `"cosine"` | or `"l2"`, `"ip"` (`"inner_product"` in `info`), `"l1"`, `"hamming"` |
| `preset`, `expected_size` | `"balanced"`, 100000 | or `"high_recall"`, `"low_memory"`: what is not given below comes from it |
| `hnsw` | the preset's | `{"M": …, "ef_construction": …, "quantization": {…}, …}`, as for an index |
| `ef` | the preset's | the default beam width of searches |
| `text`, `sparse`, `store_text` | true, false, true | what else documents are searched by |
| `bm25` | | `{"k1": 1.2, "b": 0.75, "avg_doc_length": …, "unicode": false, "stop_words": …, "stem": …}` |
| `vectors` | none | named vectors: `[{"name": "title", "dim": 384, "metric": "cosine", "multi": false, "hnsw": {…}}]` |
| `string_ids` | false | documents are named by strings (keys) |
| `tenant_field` | none | the metadata field that says whose a document is |
| `ttl` | off | `{"default_ms": 86400000}`: documents expire after that time; `{}`: only those with an `expires_at` |
| `schema`, `durability` | | as for an index |
| `maintenance` | `"background"` | or `"manual"`: only when `maintain` is called |

A durable collection keeps its settings. When it is opened again, `dim`, `metric`, `text`,
`sparse`, `vectors`, `tenant_field` and the text analysis of `bm25` must be the same; `hnsw`,
`schema` and the rest come from the directory, whatever is given; `ef`, `maintenance`,
`durability` and `colocate_links` in `hnsw` are not stored: give them each time. `string_ids` and `ttl` can be switched on
this way, but not off.

## Documents

```json
{"id": 7,
 "vector": [0.1, 0.2],
 "text": "wireless headphones",
 "sparse": {"indices": [3, 17], "values": [0.5, 1.2]},
 "vectors": {"title": [0.3, 0.4], "passages": [[0.1, 0.2], [0.5, 0.6]]},
 "metadata": {"lang": "en", "price": 49.5, "in_stock": true, "labels": ["audio", "new"], "seen": {"$date": "2024-05-17"}},
 "expires_at": "2030-01-01"}
```

Only `id` (or `key`, below) is required. With `string_ids`, it is a string; a number is taken
too, as the number of a document (a new one then has no key); documents and results then have both, `"id"` and `"key"`, and a document may be
named by its `key`, so that what `get` and `scan` return can be stored again as it is. Metadata values are
numbers, booleans, strings, arrays of strings (tags) or dates; a whole number given for a
field of floats becomes one. `null` means the field has no value. `expires_at` is a date
(`"2030-01-01"`, or `{"$date": …}` as in metadata) or milliseconds since 1970, and needs the
setting `ttl`. Dates, `expires_at` too, are stored and returned as milliseconds since 1970.

## Filters

| | |
|---|---|
| `{"lang": "en", "year": 2024}` | both are equal |
| `{"lang": ["en", "de"]}` | one of these |
| `{"year": {"$gte": 2020, "$lt": 2025}}` | `$eq` `$ne` `$gt` `$gte` `$lt` `$lte` |
| `{"lang": {"$in": ["en", "de"]}}` | and `$nin`: has a value, but none of these |
| `{"lang": {"$exists": false}}` | has no value |
| `{"labels": {"$has": "new"}}` | tags; also `$has_any`, `$has_all` with an array |
| `{"seen": {"$gte": {"$date": "2024-05-17T12:00:00Z"}}}` | dates |
| `{"$or": [{…}, {…}]}` | also `$and`, and `{"$not": {…}}` |
| `{"$geo_radius": {"lat_field": "lat", "lon_field": "lon", "lat": 52.5, "lon": 13.4, "meters": 2000}}` | near a place |
| `{"$geo_box": {"lat_field": "lat", "lon_field": "lon", "south": 52, "west": 13, "north": 53, "east": 14}}` | inside a box |
| `{}` | everything |

## Searches

Index searches take the beam width `ef` as an argument of its own (0: 64; a flat index does
not use it). Their `options`: `filter`, `strategy` (`"auto"`, `"exact"`, `"graph"`,
`"acorn"`), `target_recall` (0 to 1: chooses `ef` itself), `probes`, `timeout_ms` (best
results so far when it runs out), and for single searches `diversity` (0 to 1) and
`modifiers`.

A collection's `search` takes one or more of `vector`, `text`, `sparse` and `vectors`
(named), and:

| Member | Default | |
|---|---|---|
| `k` | 10 | results |
| `filter`, `ef`, `target_recall`, `timeout_ms`, `diversity` | | as above |
| `fusion` | `"rrf"` | how several rankings become one; or `"weighted"` |
| `rrf_k`, `vector_weight`, `text_weight`, `sparse_weight`, `vector_weights` | 60, then 1 each | their parameters; `vector_weights` is `{"title": 2}` |
| `candidates` | 4 × `k`, at least 20 | results taken from each ranking before they are joined |
| `modifiers` | | `{"decay": {"field": "seen", "half_life_days": 30}, "multiply": "popularity", "boost": {"when": {"lang": "en"}, "bonus": 0.1}, "pool": 100}`; each also an array of several |
| `with_metadata`, `with_text` | false | in the results |
| `tenant`, `all_tenants` | | in a collection with a tenant field, one of them is required |

`decay` also takes `origin` (a date, in either form, or milliseconds; now), `shape` (`"exponential"` or
`"linear"`), `missing` and `floor`, and its half-life as `half_life` (milliseconds),
`half_life_seconds`, `half_life_minutes` or `half_life_hours`; `multiply` can be
`{"field": "popularity", "missing": 1, "min": 0, "max": 10}`.

It answers `{"hits": [{"id", "key", "score", "vector_rank", "vector_distance", "text_rank",
"text_score", "sparse_rank", "sparse_score", "vectors", "base_score", "metadata", "text"}],
"stopped_early": false}`, best first; members that do not apply are left out. `vectors` holds the
`rank` and `distance` by each named vector; `base_score` is the score before `modifiers`.

## Collection operations

Each may take `"tenant": "name"`, and then sees only that tenant's documents, unless marked
with ¹.

| Operation | Arguments | Result |
|---|---|---|
| `add`, `upsert` | `document` or `documents` | `added` (and `replaced`) |
| `remove` | `id`, `ids` or `filter` | `removed` |
| `set_metadata` | `id`, `ids` or `filter`; `metadata` | `changed` |
| `get` | `id` or `ids`; `with_vectors` (true) | `documents`, `null` for those there are not |
| `scan` | `filter`, `limit` (100), `after`; `with_vectors`, `with_text`, `with_metadata` (all true) | `documents` by ascending ID, and `next`: the `after` of the next page, or `null` |
| `count` | `filter` | `count` |
| `search` | above | `hits`, `stopped_early` |
| `search_groups` | as `search`, without `k`; also `group_by`, `groups` (10), `per_group` (3), `max_candidates` (all) | `groups` of `value` and `hits`, `stopped_early` |
| `recommend` | `positive`, `negative` (ids), `k`, `filter`, `ef`, `target_recall`, `timeout_ms`, `with_metadata`, `with_text` | `hits`, `stopped_early` |
| `facets` | `fields` (names, or `{"field", "limit", "ranges", "distinct"}`, `limit` being 10 unless given, 0 for all); `filter` or `ids` | per field: `total`, `missing`, and `values` with `other` (the count of the values beyond `limit`), or `buckets`; `distinct` if asked for |
| `info`¹, `tenants`¹ | | settings, sizes; tenants and their sizes |
| `clear_tenant` | `tenant` | `removed` |
| `create_payload_index`¹ | `field` | |
| `remove_expired`¹, `maintain`¹, `rebuild`¹, `checkpoint`¹ | `budget_ms` for `maintain`, `retrain` for `rebuild` | what was done |

Several documents are stored one after another: all are read first, so that a malformed one
stores nothing, but if one is refused later (its vector has the wrong length, say), those
before it are stored; the error says how many.

## Index operations

For `hnsw_lite_index_call()`: `info`, `count_where`, `remove_where`, `set_metadata_where`
(`filter`, `metadata`), `facets` and `scan` (as for a collection, but `facets` takes no `ids`,
and `scan` answers `records`), `create_payload_index`, `train_codec`, `rebuild`
(`retrain`), `health` (`recall_sample`, `retrain_sample`), `checkpoint`; HNSW: `compact`,
`reorder`, `upkeep` (`max_nodes`); flat: `train_lists`.

They answer `count`, `removed` or `changed`; `kept` and `reclaimed` (`compact`, `reorder`,
`rebuild`); `lsn` (`checkpoint`); `nodes_repaired`, `reconnected` and `complete` (`upkeep`);
`recall`, `unreachable`, `churn` and more (`health`); `create_payload_index`, `train_codec` and
`train_lists` answer `{}`.

## What stays the same

While `HNSW_LITE_C_ABI_VERSION` (now 1, also the shared library's version number,
`libhnsw_lite_c.so.1`) stays the same, functions are only added; none changes or goes away,
and statuses, operations, options and result members are only added too. So ignore result
members and treat statuses you do not know as failures. `hnsw_lite_abi_version()` gives the
number the library was built with.

`tests/test_c_abi.c` uses the interface from C99, through the shared library, in every CI
run; the `c_api` and `json` groups of the main tests cover the rest.
