# hnsw-lite

[![CI](https://github.com/praknig/hnsw_lite/actions/workflows/ci.yml/badge.svg)](https://github.com/praknig/hnsw_lite/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/hnsw-lite-lib.svg)](https://pypi.org/project/hnsw-lite-lib/)
[![Python](https://img.shields.io/pypi/pyversions/hnsw-lite-lib.svg)](https://pypi.org/project/hnsw-lite-lib/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A fast, crash-safe **C++20 vector search engine and embedded database** with runtime AVX-512 / AVX2 / ARM NEON dispatch, zero-copy `open_mmap()`, hybrid dense + BM25 + ColBERT search, WAL durability, and bindings for **Python, Rust, Go, and Node.js** — plus modules with the API of 7 popular Python libraries, for trying it on existing code.

### Install in one command

```bash
# Python (pre-built wheels for Linux x86_64/ARM64, macOS Apple Silicon, Windows; Python 3.9-3.13)
pip install hnsw-lite-lib

# Standalone HTTP server via Docker (zero external dependencies, Debian slim image).
# Reachable from this machine only, and without a key: set HNSW_LITE_API_KEY before opening it to others.
docker run -p 127.0.0.1:8080:8080 -v hnsw-lite-data:/data ghcr.io/praknig/hnsw-lite:latest
```

The image, `hnsw-lite-migrate` and the modules below other than `hnswlib` come with the release after 0.4.1. A host directory mounted at `/data` must be writable by user 10001.

### Trying it on existing code

Code that stays within the listed part of each library's API runs by changing its import, with the same distance conventions, shapes and filter semantics:

```python
from hnsw_lite_lib import hnswlib                      # replaces: import hnswlib
from hnsw_lite_lib import faiss                        # replaces: import faiss
from hnsw_lite_lib.annoy import AnnoyIndex             # replaces: from annoy import AnnoyIndex
from hnsw_lite_lib import voyager                      # replaces: import voyager
from hnsw_lite_lib.usearch import Index                # replaces: from usearch.index import Index
from hnsw_lite_lib import chromadb                     # replaces: import chromadb
from hnsw_lite_lib.qdrant import QdrantClient, models  # replaces: from qdrant_client import QdrantClient, models
```

| Module | Covers | Does not |
|---|---|---|
| `hnswlib` | `Index`, `BFIndex` | pickling |
| `faiss` | `IndexFlat*`, `IndexHNSWFlat`, `IndexHNSWSQ`, `IndexIDMap`, `IndexIDMap2`, `index_factory` for these, `write_index`, `read_index`, `serialize_index`, `clone_index`, pickling | IVF, PQ and GPU indexes, `SearchParameters`, clustering |
| `annoy` | `AnnoyIndex` | |
| `voyager` | `Index` | its 8-bit storage formats (both become hnsw-lite's SQ8) |
| `usearch` | `Index` | several vectors a key (`multi=True`), metrics other than cosine, L2, inner product, L1 and Hamming |
| `chromadb` | in memory and `PersistentClient`: collections, `add`, `update`, `upsert`, `get`, `query`, `delete`, `where`, `where_document`, `errors` | servers, tenants, a default embedding model (pass an `embedding_function`) |
| `qdrant` | `":memory:"` and `path=`: one unnamed vector a point, payloads, filters (values, text, ranges, dates, counts, empty and null fields, ids), `query_points`, `query_batch_points`, `scroll`, `count`, `upload_points` | servers (`url=`), named, sparse and multiple vectors, prefetch and fusion, geo and nested conditions, groups, recommendations |

What is not covered and would change the results raises an error rather than being ignored; some settings for storage and tuning (such as `qdrant`'s `hnsw_config`) are accepted and have no effect. No module reads the files of the library it stands in for: convert those with the commands below. More in [docs/python.md](docs/python.md#coming-from-other-libraries).

Convert existing on-disk indexes in one command:

```bash
hnsw-lite-migrate hnswlib old.bin out.hnswm --space cosine --mmap
hnsw-lite-migrate faiss   old.idx out.hnsw  --M 16 --ef-construction 200
hnsw-lite-migrate chroma  ./chroma_db my_collection ./out_durable_dir
```

### Benchmarks

hnsw-lite is compared with other libraries every week, by [scripts in this repository](docs/benchmarks.md) that you can run yourself. The charts below are loaded from the [`benchmarks` branch](https://github.com/praknig/hnsw_lite/tree/benchmarks/real-datasets), so they always show the newest run, and [its page](https://github.com/praknig/hnsw_lite/blob/benchmarks/real-datasets/README.md) has every number behind them. The table is a snapshot from January 2027; each row was measured on one machine with 4 threads, every library called from Python.

| Workload | `hnsw-lite` | Others |
|---|---|---|
| **SIFT1M**: 1,000,000 × 128, L2, searches/s on one thread at 95% recall ¹ | **9,573**, built in 91 s, 641 MB | hnswlib 7,317 (126 s, 732 MB) · FAISS HNSW 6,680 (136 s, 668 MB) · USearch 3,321 (227 s, 732 MB) |
| **GloVe**: 1,183,514 × 100, cosine, at 90% recall ¹ | **1,748**, built in 141 s, 1,188 MB (about 700 MB without the exact copies it keeps by default, [`originals`](docs/developer-reference.md#42-quantizationparams)) | hnswlib 1,477 (175 s, 735 MB) · FAISS HNSW 1,180 (176 s, 662 MB) · USearch 558 (398 s, 771 MB) |
| **Filtered search**: Fashion-MNIST, 60,000 × 784, a filter that 1% / 10% / 30% match, at 95% recall ² | 13,143 / 4,634 / 2,402 | hnswlib 342 / 1,571 / 3,439 · FAISS HNSW — / 3,942 / 6,410 · LanceDB 216 / 146 / 177 · Chroma 39 / 31 / 14 |
| **4 threads searching** 200,000 SIFT vectors ² | **26,947** | hnswlib 21,126 · FAISS HNSW 19,075 · Voyager 3,482 · USearch 2,787 |
| **6 threads searching while 2 add** one vector at a time ² | in memory **12,093** (p99 2.7 ms) · durable, `Grouped` 10,898 (3.1 ms) · durable, `Synced` 13,919 (2.4 ms) | with a lock around every call: hnswlib 2,170 (4.5 ms) · USearch 1,224 (7.7 ms) |
| The same, **adding 100 at a time** ² | in memory **14,111** (3.1 ms) · `Grouped` 13,736 (3.6 ms) · `Synced` 14,183 (3.3 ms) | hnswlib 56 (151.0 ms) · USearch 33 (261.7 ms) |

¹ The automatic run of 1 January 2027 (Xeon 6973P-C). ² The same scripts on another 4-thread Xeon (2.30 GHz), 2 January 2027; compare within a row, not between the two machines. —: it did not reach 95% recall.

**Where others are ahead:** with a filter that 30% of the vectors match, FAISS and hnswlib search Fashion-MNIST faster, and on SIFT1M hnswlib leads at 10% (2,277 against 1,933) and FAISS at 30% (3,813 against 3,507). At 90% recall on SIFT1M hnswlib is a little faster (12,973 against 12,171). While vectors are added in batches, hnswlib adds more of them a second (1,840 against 1,507): its searches wait meanwhile. LanceDB and Chroma are databases, and do more per query. In a separate run in December 2026, not part of the weekly one, Intel's SVS (Vamana) answered 10% more single queries on SIFT1M (8,561 against 7,769 per second; in batches hnsw-lite led, 27,287 to 23,406), and on GloVe ScaNN led clearly (888 against 616 single, 8,349 against 1,707 in batches).

![SIFT1M: recall against searches per second](https://raw.githubusercontent.com/praknig/hnsw_lite/benchmarks/real-datasets/sift-128-euclidean/sift-128-euclidean-recall-qps.png)
![Searches from several threads at once](https://raw.githubusercontent.com/praknig/hnsw_lite/benchmarks/real-datasets/concurrent-load/concurrent-load-read-scaling.png)
![Searches while other threads add vectors](https://raw.githubusercontent.com/praknig/hnsw_lite/benchmarks/real-datasets/concurrent-load/concurrent-load-mixed.png)

## Features

- **Index types:** `HnswIndex` (approximate graph search: about 14x faster than exact at 99.8% recall on 50,000 vectors), `FlatIndex` (exact, optionally an inverted file), `DiskIndex` (a DiskANN-style graph on disk, for indexes larger than memory) and `SparseIndex` (sparse vectors and BM25, for hybrid search). `DiskIndex` and `SparseIndex` are C++ only; collections search text and sparse vectors from every language.
- **Five distance metrics:** squared Euclidean (L2), inner product, cosine, Manhattan (L1) and Hamming (binary embeddings, a bit per value); inner-product graphs stay connected even when vector lengths vary widely, as in recommendations.
- **SIMD speed on any CPU:** AVX2, AVX-512 or ARM NEON versions are chosen automatically at runtime.
- **Updates and real deletion:** `update` and `upsert` replace a vector without ever losing the old one on failure; removed IDs can be reused immediately, and `compact()` rebuilds a heavily changed index in parallel, with the same result whatever the number of threads.
- **Metadata and filtered search:** integer, float, boolean, keyword and tag fields; filters like `Filter::eq("topic", "tech") && Filter::ge("year", 2020)`; a query planner that picks the fastest strategy.
- **Batch search** on a thread pool and **range search** (everything within a radius).
- **Parallel building:** `add_batch` links many vectors into the HNSW graph on several threads, all or nothing.
- **Bulk changes by filter:** `remove_where`, `set_metadata_where` and `count_where`, like SQL's DELETE and UPDATE with a WHERE clause.
- **Reading records back:** `get_vector` (exactly as given), `get`, and `scan` to page through records by ID, optionally filtered.
- **Opt-in result controls:** recency decay, confidence multipliers and boosts by metadata; MMR diversity; document expiry (TTL); string and UUID keys; dates.
- **Python bindings:** `pip install .`, with NumPy arrays in and out, pandas DataFrames for loading and results, and searches that release the GIL.
- **Collections:** one object for documents with any of a dense vector, text (BM25) and a learned sparse vector, plus metadata, searched together, durable as a whole, and maintained automatically (upkeep, rebuilds, checkpoints); presets choose the settings.
- **Named vectors and tenants:** several vectors per document, each with its own graph; and customers kept apart inside one collection, each with indexes of its own.
- **ColBERT (late interaction), `MultiVectorIndex`:** documents of a vector per token, found by MaxSim.
- **Hybrid search:** sparse vectors (BM25, SPLADE) in an exact inverted index, fused with dense results by Reciprocal Rank Fusion.
- **Ask for a recall:** `target_recall = 0.95` instead of a beam width: the index measures itself and chooses.
- **Files used in place:** `open_mmap()` uses a file written by `save_mapped()` where it is, shared between processes and larger than memory. By default it reads the file once to check it; without that check it opens in microseconds.
- **Observability:** Prometheus and OpenTelemetry metrics, a log of slow searches, recall measured on live queries.
- **An HTTP server** in one dependency-free program, `hnsw-lite serve`, described by OpenAPI.
- **From other languages:** a stable C interface, and bindings for Rust, Go and Node.js.
- **LangChain and LlamaIndex** vector stores, with hybrid search and filters.
- **Durability:** a write-ahead log with snapshots: `open_durable()` recovers every acknowledged change after a crash of your process. A power loss or a crash of the operating system is different: by default (`Grouped`) it can lose the changes since the last flush, which runs every 10 ms in the background; only `Synced`, which flushes before each change is applied, covers every acknowledged change (slower), and `Buffered` flushes only at checkpoints and on close. See [durability modes](docs/developer-reference.md#81-durableoptions-and-durability).
- **Health reports and upkeep:** reachability, degrees, estimated recall and drift on every index of dense vectors; incremental `upkeep()` (like a database's vacuum), `rebuild()` retraining compression and IVF lists while the index stays in use, and optional automatic compaction.
- **Disk-based index (DiskANN-style):** indexes larger than memory, built within a memory budget and searched with a few disk reads per query (concurrently), with filters.
- **Inverted file (IVF, and IVF-PQ):** scan only the lists nearest to a query, with filters and every codec.
- **Compression (SQ8, binary, PQ, half precision) and Matryoshka truncation:** one byte, four, two or one bits per dimension, one byte per part of the vector (PQ), or two bytes per dimension (float16 and bfloat16, which halve vector memory with almost no recall lost), searched with codes and re-ranked at full precision; or index only the first dimensions of embeddings trained for it; optionally keep only the codes (about a quarter of the memory) (more codecs and index types are [planned](docs/compression-and-index-types-plan.md)).
- **Faceted search:** counts by field ("120 in English, 40 in French") over everything, a filter's matches or a search's top hits: top values, numeric range buckets, distinct counts. Payload indexes keep posting lists, so selective filters and facets read only matching documents (measured on 300,000 documents with a filter matching 0.1%: searches 158× faster, facets 65×)
- **The `hnsw-lite` command-line tool:** `inspect`, `verify`, `health` and `export` (JSON Lines or CSV) for any file or durable directory, without changing it (`health` needs dense vectors, so not for a sparse index or a collection of text only; `export` not for a disk index); `compact`, `convert` (also from `.fvecs` and JSON Lines) and `serve`
- **The API of 7 Python libraries:** `from hnsw_lite_lib import hnswlib, faiss, annoy, voyager, usearch, chromadb, qdrant` has the core of hnswlib, Faiss, Annoy, Voyager, USearch, local ChromaDB and local Qdrant ([what is covered](#trying-it-on-existing-code)), tested against each library itself
- **Data in and out:** Arrow and Parquet (streamed), and importers from hnswlib files, FAISS indexes and Chroma collections
- **Reranking:** a cross-encoder (or any model) re-scores the best candidates
- **Group-by and recommendations:** the best documents rather than ten chunks of one, each group filled from its own members (fast even when a document's chunks are scattered); "more like these, less like those" from example documents
- **Search by stored ID, among chosen IDs, deadlines and cancellation:** "more like record 42"; exactly among a list of IDs (`SearchOptions::among`), at a cost in proportion to the list; searches that stop on time with the best results so far; long operations with progress reports that can be cancelled and are then undone.
- **Save and load:** one call writes the whole index to a file and one reads it back, checked against damage and portable between platforms.
- **Safe by design:** invalid input is rejected with clear exceptions, and every change is all-or-nothing, even when memory runs out.

## Quick start

### 1. Build and run the tests

You need a C++20 compiler (GCC 11, Clang 15 or Visual Studio 2022 or newer) and CMake 3.20 or newer.

```bash
git clone https://github.com/praknig/hnsw_lite.git
cd hnsw_lite
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

On Windows with MinGW or w64devkit, add `-G Ninja -DCMAKE_CXX_COMPILER=g++` to the first `cmake` command. See [Getting started](docs/getting-started.md) for every platform, including Visual Studio and CLion.

### 2. Add it to your project

With CMake's FetchContent, hnsw-lite is downloaded and built as part of your project:

```cmake
include(FetchContent)
FetchContent_Declare(hnsw_lite GIT_REPOSITORY https://github.com/praknig/hnsw_lite.git GIT_TAG master)
FetchContent_MakeAvailable(hnsw_lite)

target_link_libraries(your_app PRIVATE hnsw_lite::hnsw_lite)
```

Or copy the repository into your project and use `add_subdirectory(hnsw_lite)`. Either way, only the library is built, not the tests.

### 3. Your first search

```cpp
#include <cstdio>
#include <vector>

#include "hnsw_index.h"

int main() {
    // An approximate index for 4-dimensional vectors, compared by cosine distance.
    vecdb::HnswIndex index(4, vecdb::Metric::Cosine);

    // Add vectors under your own 64-bit IDs.
    index.add(100, std::vector<float>{0.9f, 0.1f, 0.0f, 0.0f});
    index.add(101, std::vector<float>{0.8f, 0.2f, 0.1f, 0.0f});
    index.add(102, std::vector<float>{0.0f, 0.1f, 0.9f, 0.2f});
    index.add(103, std::vector<float>{0.1f, 0.0f, 0.8f, 0.3f});

    // The 2 nearest neighbors of a query, closest first.
    const std::vector<float> query{1.0f, 0.15f, 0.05f, 0.0f};
    for (const vecdb::SearchResult& r : index.search(query, 2))
        std::printf("id %llu  distance %.4f\n", (unsigned long long)r.id, r.distance);
}
```

Output:

```
id 100  distance 0.0020
id 101  distance 0.0071
```

## Python

```bash
pip install hnsw-lite-lib   # or "pip install ." from the repository; import hnsw_lite_lib
```

```python
import numpy as np
import hnsw_lite_lib as hl

with hl.Collection(dim=384, path="docs.db") as docs:                 # durable; omit path for in memory
    docs.upsert(1, vector=embedding, text="The quick brown fox", metadata={"lang": "en"})
    hits = docs.search(vector=query, text="fox", k=10, filter={"lang": "en"})
    docs.upsert_dataframe(df, id_column="id", vector_column="embedding", text_column="body")   # pandas
    table = docs.search(text="fox", k=10, as_dataframe=True)

index = hl.HnswIndex(dim=128, metric=hl.Metric.L2)
index.add(np.arange(10_000), vectors)
ids, distances = index.search_batch(queries, k=10)                  # NumPy arrays of shape (n, 10)
```

NumPy arrays of any float type go in and come out; searches release the GIL, so Python threads search in parallel. See the [Python guide](docs/python.md).

## Examples

### Filter by metadata

```cpp
using namespace vecdb;
HnswIndex index(3, Metric::L2, HnswParams{},
                Schema::strict({{"topic", FieldType::Keyword}, {"year", FieldType::Int}}));

index.add(1, std::vector<float>{0.1f, 0.2f, 0.3f}, Metadata().set("topic", "tech").set("year", 2021));
index.add(2, std::vector<float>{0.1f, 0.2f, 0.4f}, Metadata().set("topic", "tech").set("year", 2015));
index.add(3, std::vector<float>{0.2f, 0.2f, 0.3f}, Metadata().set("topic", "sports").set("year", 2022));

SearchOptions options;
options.filter = Filter::eq("topic", "tech") && Filter::ge("year", 2020);
std::vector<float> query{0.1f, 0.2f, 0.3f};
auto results = index.search(query, /*k=*/10, /*ef=*/64, options);  // only vector 1 matches
```

### Batch and range search

```cpp
FlatIndex index(2, Metric::L2);
// ... add vectors ...

// Many queries in one call, stored back to back, on 4 threads.
std::vector<float> queries{0.2f, 0.0f,   8.9f, 0.0f};
auto per_query = index.search_batch(queries, /*k=*/2, /*threads=*/4);

// Everything within distance 2.5 of a point (L2 compares squared distances: use l2_radius).
std::vector<float> center{5.0f, 0.0f};
auto nearby = index.search_range(center, l2_radius(2.5f));
```

### Update, remove and compact

```cpp
index.update(101, new_vector);   // replace a vector (metadata is kept)
index.upsert(200, new_vector);   // add it if new, replace it otherwise
index.remove(100);               // the ID can be added again immediately
index.compact();                 // after many changes: rebuild for the best quality
```

### Save and load

```cpp
index.save("my.index");                          // everything: vectors, graph, metadata, settings
auto loaded = vecdb::HnswIndex::load("my.index");  // std::unique_ptr<HnswIndex>, ready to search
```

Complete, runnable versions of these are in [examples/](examples): `example_basics`, `example_filters` and `example_batch_range`. They are built with the project; run them from the `build` folder.

## Choosing an index and settings

| If you need... | Use |
|---|---|
| Exact results, or fewer than about 10,000 vectors | `FlatIndex` |
| Speed on larger collections, and can accept missing a few true neighbors | `HnswIndex` |
| Text embeddings from most models | `Metric::Cosine` |
| Raw coordinates or distances | `Metric::L2` |

For HNSW, the defaults (`M = 16`, `ef_construction = 200`) suit most data. At search time, `ef` (default 64) is the speed-versus-accuracy dial: raise it for better recall, lower it for speed. [Performance and tuning](docs/performance.md) has measured numbers and guidance.

## Things to know

- **Distances are "smaller is closer"** for every metric: L2 returns the *squared* distance, inner product returns the *negative* dot product, and cosine returns 1 minus the cosine similarity.
- **Thread safety:** every index can be used from any number of threads with no lock of your own. Searches and saves run in parallel. Changes run one at a time; on an HNSW index, an `add`, `update` or `upsert` finds its new neighbors alongside running searches and holds them up only while it links, so searches keep their speed while the index changes (so does a collection's `add` and `upsert`: its searches wait only while the document is applied to every side; and `add_batch` stores its vectors pending (invisible), links them in short exclusive steps with their links decided between them, and publishes them together, so searches see none of a batch or all of it and wait at most one step). Changes cannot be made from inside a search (for example from a filter predicate): that throws `std::logic_error`.
- **Errors:** invalid input (wrong dimension, NaN, a duplicate ID, a metadata type mismatch) throws `std::invalid_argument` and leaves the index unchanged.
- **Saving:** `index.save(path)` writes everything, and `HnswIndex::load(path)` returns the index exactly as it was; a damaged file throws `vecdb::FormatError`.

## Nightly benchmark

A workflow runs the stress and load test every night at the largest size the machine's memory allows (up to 50 million vectors) and publishes the results to the [`benchmarks` branch](https://github.com/praknig/hnsw_lite/tree/benchmarks). These charts update from there automatically:

![Nightly benchmark trends](https://raw.githubusercontent.com/praknig/hnsw_lite/benchmarks/history.png)

![Latest recall and speed](https://raw.githubusercontent.com/praknig/hnsw_lite/benchmarks/latest-recall.png)

See [Benchmarks](docs/benchmarks.md#nightly-benchmark) for running it yourself.

## Documentation

| Document | What's inside |
|---|---|
| [How it works](docs/how-it-works.md) | In plain terms: exact and approximate search, how the HNSW graph is built and searched, what each setting changes, filtering, deletion, memory, speed and durability |
| [Getting started](docs/getting-started.md) | Building on every platform, build options, using hnsw-lite in your project, troubleshooting |
| [User guide](docs/user-guide.md) | Everything the library does and how to use it: indexes, metrics, metadata, filters, batch and range search, threads, errors |
| [Developer reference](docs/developer-reference.md) | Every method and parameter in detail: what it does, what it expects, what can go wrong, and its limits |
| [Python](docs/python.md) | The Python package: installing, collections, indexes, filters, NumPy and pandas, threads and errors |
| [Observability](docs/observability.md) | Metrics for Prometheus and OpenTelemetry, a log of slow searches, measured recall |
| [Server](docs/server.md) | Collections over HTTP: `hnsw-lite serve`, or inside your program |
| [C interface](docs/c-api.md) | The stable C interface, and the [Rust](bindings/rust), [Go](bindings/go) and [Node.js](bindings/node) bindings on it |
| [Benchmarks](docs/benchmarks.md) | Comparing hnsw-lite with hnswlib, FAISS, USearch, Voyager, LanceDB and Chroma on your machine: running the script, fairness, reading results |
| [API reference](docs/api-reference.md) | Every public class and function |
| [Performance and tuning](docs/performance.md) | Benchmarks and how to choose settings |
| [Architecture and design](docs/architecture.md) | How it works inside: memory layout, SIMD kernels, the HNSW graph, filters and the query planner |
| [Testing](docs/testing.md) | The 1,206 tests, code coverage, continuous integration, and bugs found by testing |
| [Project notes](docs/project-notes.md) | Limitations, the roadmap, and references |
| [Core capabilities plan](docs/core-capabilities-plan.md) and [its test plan](docs/core-capabilities-test-plan.md) | The original designs and test scenarios for deletion, updates, saving and loading, and thread safety (all implemented) |
| [Hardening and performance plan](docs/hardening-and-performance-plan.md) | Edge cases, optimizations and their order, with the status of each phase |
| [Features](docs/feature-catalog.md) | Everything hnsw-lite has, a comparison with similar libraries and databases, and what could come next, in a suggested order |
| [Compression and index types plan](docs/compression-and-index-types-plan.md) | Quantization (SQ8, binary, PQ), Matryoshka truncation, an IVF index and a disk-based index: phases, decisions and testing |

## Project status

Done: flat, HNSW, IVF and disk-based indexes; SIMD kernels; updates, real deletion, health reports, upkeep and rebuilds; metadata, filtered search with a query planner and ACORN, batch, range and by-ID search; saving and loading, and durability (a write-ahead log with crash recovery); thread-safe indexes and parallel building; compression (half precision, SQ8, binary and PQ, Matryoshka truncation, codes only); sparse vectors, BM25 and hybrid search; collections with automatic maintenance, presets, expiry, string keys, saved settings, scanning and export to pandas; score modifiers, dates and diversity re-ranking; faceted search (top values, ranges, distinct counts) with payload posting lists; a durable sparse index; the `hnsw-lite` command-line tool; graph reordering; Python bindings and wheels; C++ packages (CMake, vcpkg, Conan); benchmark and stress tools with a nightly run; connected inner-product graphs, group-by filled from group members, insertions that leave searches running, parallel and deterministic compaction, and a leaner search loop. Next: see the [roadmap](docs/project-notes.md#roadmap).

## License

Released under the [MIT License](LICENSE).