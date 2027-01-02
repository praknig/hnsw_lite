# Features

Everything hnsw-lite does today, how it compares with similar libraries, and what could come next.

## Contents

- [What hnsw-lite has](#what-hnsw-lite-has)
- [Compared with similar libraries](#compared-with-similar-libraries)
- [Open features](#open-features)
- [Left out deliberately](#left-out-deliberately)
- [Suggested order](#suggested-order)

## What hnsw-lite has

A C++20 library with no dependencies, tested on Linux, Windows and macOS (x86 and ARM). The [user guide](user-guide.md) explains each feature; the [API reference](api-reference.md) lists every call.

| Area | Features |
|---|---|
| **Collections** | `Collection`: documents with any of a dense vector, text (BM25) and a learned sparse vector, plus metadata, under one ID space; hybrid search by default; durable as a whole; automatic maintenance (upkeep, rebuilds, checkpoints) on a background thread or on request; presets (balanced, high recall, low memory); **named vectors** (several per document, each with its own graph, or many compared by MaxSim); **tenants**, each with indexes of its own; opt-in document expiry (TTL) and string keys (any string, such as names or UUIDs) |
| **Index types** | `HnswIndex` (graph, approximate); `FlatIndex` (exact), optionally an **inverted file (IVF, IVF-PQ)**; `DiskIndex` (DiskANN-style Vamana graph on disk, read-only, built within a memory budget); `SparseIndex` (inverted index for sparse vectors, exact, skipping blocks that cannot matter); `MultiVectorIndex` (documents of many vectors, ColBERT's MaxSim) |
| **Metrics and speed** | Squared L2, inner product (graphs kept connected when vector lengths vary widely), cosine, L1 and Hamming (binary embeddings); SIMD kernels (AVX2, AVX-512 with VNNI and FP16, NEON with DotProd and FP16, scalar) chosen at run time, float distances may differ in the last digits between CPUs; opt-in graph reordering for memory locality |
| **Search** | k-nearest search with per-query beam width, or a target recall that chooses it; batch search on a thread pool; range search; search by stored ID; search exactly among given IDs (`SearchOptions::among`); deadlines, cancellation and progress reports; search statistics; opt-in re-ranking by metadata (recency decay, confidence multipliers, boosts) and MMR diversity |
| **Collection search** | Group-by (`search_groups`: the best documents rather than many chunks of one, each group filled from its own members); recommendations from positive and negative example documents (`recommend`); faceted search (top values, numeric range buckets, distinct counts, over everything, a filter's matches or the top hits) |
| **Hybrid and text search** | Sparse vectors (SPLADE, or BM25 from the built-in `Bm25` encoder); `hybrid_search()` fusing dense and sparse results by Reciprocal Rank Fusion or weighted scores; opt-in text analysis for BM25: the Snowball English stemmer, stop words, Unicode-aware tokens |
| **Metadata and filters** | Typed fields (integer, float, boolean, keyword, tags), strict or dynamic schemas; filters with comparisons, ranges, membership, tags, geographic radius and box (across the antimeridian) and boolean logic, plus custom predicates; a query planner choosing exact search, ACORN filtered graph search or plain graph search by selectivity, starting among the matches when they lie away from the query; payload indexes with exact counts and posting lists |
| **Records and changes** | Add, `add_batch` (parallel graph building), update, upsert, real deletion with graph repair and slot reuse, `remove_batch`, bulk changes by filter (`remove_where`, `set_metadata_where`, `count_where`); reading back (`get_vector`, `get`, paged `scan`) |
| **Compression** | SQ8, binary, product quantization (PQ, and PQ4 scanned 32 codes at a time) and RaBitQ of 1, 2 and 4 bits, each with optional re-ranking at full precision and SIMD code kernels; Matryoshka truncation; keeping only codes to save memory; cosine originals as float16 or not at all; half precision (float16, bfloat16): vectors halved, recall within 0.005, also in the disk index |
| **Storage** | Versioned, checksummed file format (older versions still load); files used in place (`open_mmap`), shared between processes; atomic saves; deterministic files, readable on every platform |
| **Durability** | `open_durable()`: a write-ahead log plus snapshots, recovery to the last acknowledged change after a process crash, and after a power loss too with `Synced` (the default, `Grouped`, can lose the last 10 ms; `Buffered`, everything since the last checkpoint), `checkpoint()`, one writer per directory |
| **Health and maintenance** | `health()` on every index of dense vectors (reachability, degrees, estimated recall, codec and IVF drift, churn); incremental `upkeep()` with budgets; `compact()` in parallel with the same result on any thread count, and automatically; `rebuild()` while searches and changes continue, retraining codecs and lists |
| **Concurrency** | Every index thread-safe; searches run in parallel; changes run one at a time under one lock per index, and writers are never starved. An `HnswIndex` insertion, and a collection's `add` and `upsert`, find their neighbors alongside searches, which wait only while the change is applied; `add_batch` is linked in short steps and published whole |
| **Tools and other languages** | The `hnsw-lite` command-line tool (`inspect`, `verify`, `health`, `export` to JSON Lines or CSV, `compact`, `convert`, `serve`); the `hnsw-lite-migrate` command for hnswlib, FAISS and Chroma data; an HTTP server with an OpenAPI description, and a Docker image of it; a stable C interface, and Rust, Go and Node.js bindings; LangChain and LlamaIndex vector stores; Python bindings with NumPy and pandas, and wheels for Linux, macOS and Windows; Python modules with the core of the APIs of hnswlib, Faiss, Annoy, Voyager, USearch, ChromaDB and Qdrant; Arrow and Parquet in and out; importers from hnswlib files, FAISS indexes and Chroma collections; reranking hooks (cross-encoders); benchmark tools (a comparison with hnswlib, FAISS, USearch, Voyager, LanceDB and Chroma, searches while others write, a stress test, nightly and weekly jobs) |
| **Observability** | Metrics for Prometheus and OpenTelemetry (latency, work, recall of sampled searches, log size, checkpoints), a log of slow and failed operations, observers of your own |
| **Robustness** | Invalid input rejected with clear exceptions; every change all-or-nothing, including under out-of-memory; 1,206 tests, sanitizers, coverage gates, fuzzing of every file and log loader, the JSON operations and the HTTP parser, emulated older CPUs, real process kills |

## Compared with similar libraries

Summarized from each project's public documentation as of October 2026; these projects move quickly, so check their current documentation before deciding.

### Embedded libraries

Libraries linked into your program, like hnsw-lite.

| | Index types | Compression | Filtering | Updates and deletes | Crash-safe log | Sparse and hybrid | Languages |
|---|---|---|---|---|---|---|---|
| **hnsw-lite** | HNSW, flat, IVF, disk graph (Vamana), sparse, multivector | SQ8, binary, PQ, RaBitQ, half precision, Matryoshka | Typed metadata, geo filters, query planner, ACORN, payload indexes, facets | Real deletion with graph repair; upkeep and rebuilds | **Yes** | **Yes** (BM25 with stemming, SPLADE, RRF) | C, C++, Python, Rust, Go, Node.js |
| [hnswlib](https://github.com/nmslib/hnswlib) | HNSW | None | Filter callback | Mark deleted; replace deleted slots | No | No | C++, Python |
| [USearch](https://github.com/unum-cloud/usearch) | HNSW | f16, bf16, i8, binary | Filter callback | Yes | No | No | C++ and 10+ bindings |
| [FAISS](https://github.com/facebookresearch/faiss) | Flat, IVF, HNSW, NSG and many more | SQ, PQ, OPQ, RaBitQ, and more | ID selectors | Depends on the index type | No | No | C++, Python; GPU |
| [Annoy](https://github.com/spotify/annoy) | Random projection forest | None | No | Build once, read only | No | No | C++, Python |
| [ScaNN](https://github.com/google-research/google-research/tree/master/scann) | Partitioning plus anisotropic quantization | Anisotropic quantization | Limited | Mostly built once | No | No | Python (C++ core) |
| [Voyager](https://github.com/spotify/voyager) | HNSW (based on hnswlib) | float8, e4m3 | No | Mark deleted | No | No | Python, Java |
| [DiskANN](https://github.com/microsoft/DiskANN) | Vamana in memory and on SSD | PQ | Label filters | Yes (in-memory index) | No | No | C++, Python, Rust |
| [sqlite-vec](https://github.com/asg017/sqlite-vec) | Exact scan | int8, binary | SQL | Yes (SQL) | Yes, through SQLite | Through SQLite full-text search | SQL in any language |

### Vector databases

Systems with their own storage engine or server, for context: hnsw-lite gives up their servers and clustering, and keeps much of their engine.

| | Kind | Index types | Durability | Hybrid search | Distribution |
|---|---|---|---|---|---|
| [LanceDB](https://github.com/lancedb/lancedb) | Embedded database | IVF-PQ, IVF with HNSW, RaBitQ | Versioned columnar files | Full-text (BM25), hybrid, multivector | No (embedded) |
| [Chroma](https://github.com/chroma-core/chroma) | Embedded or server | HNSW | Yes | Full-text matching | Server version |
| [Qdrant](https://github.com/qdrant/qdrant) | Server | HNSW with payload indexes; scalar, binary, PQ | Write-ahead log | Sparse, RRF and DBSF fusion, multivector | Yes |
| [Milvus](https://github.com/milvus-io/milvus) | Distributed server | HNSW, IVF, DiskANN, GPU indexes | Write-ahead log | Sparse, BM25 full-text, hybrid | Yes |

### Where hnsw-lite stands

**Strengths.** Among embedded libraries, hnsw-lite is the one that behaves like a database engine: crash-safe durability, real deletion that keeps the graph healthy, health reports, incremental upkeep and rebuilds while in use, typed metadata with a query planner, and hybrid search, in one library with no dependencies. It is also unusually well verified: repeatable results (the same operations on the same machine give the same bytes), all-or-nothing changes under allocation failure, and crash tests that kill real processes.

**Gaps.** Reach: the Rust, Go and Node.js bindings are built from this repository, not yet published to their registries. Scale: no GPU support, and one machine only. Retrieval: text analysis is English-first; tenants cost memory each, so very many tiny ones are better served by a filter. Benchmarks: results on SIFT1M and GloVe against hnswlib, FAISS and USearch are published on the `benchmarks` branch, on one cloud machine class; other hardware is still to be measured. The open features below address these.

## Open features

**Effort** is a rough estimate for one developer, including tests and documentation.

| # | Feature | Notes | Effort |
|---|---|---|---|
| 1 | **`Collection` API:** one object for dense vectors, text or sparse vectors, and metadata, under one ID space; hybrid search by default; durable sparse side | **done** | |
| 2 | **Automatic maintenance:** thresholds deciding when to run `upkeep()`, `rebuild()` and `checkpoint()`, from a background thread or a `maintain()` call | **done** for collections (`MaintenancePolicy`) | |
| 3 | **Presets:** balanced, low memory and high recall settings chosen from dimension and size | **done** (`CollectionOptions::preset`) | |
| 4 | **Python bindings,** with wheels for every platform | **done**: `pip install hnsw-lite-lib` (collections, indexes, filters, NumPy, pandas); wheels for Linux, macOS and Windows built and tested by CI, published on version tags | |
| 5 | **Packaging:** vcpkg, Conan, and a CMake package configuration | **done**: `cmake --install` and `find_package(hnsw_lite)`; a vcpkg port (`ports/hnsw-lite`); a Conan 2 recipe (`conanfile.py`, with `test_package`); checked in CI (vcpkg nightly) | |
| 6 | **C API:** a stable interface for Rust, Go, C# and others | **done** (`hnsw_lite_c.h`), with bindings for Rust, Go and Node.js; open: publishing them | 1 day |
| 7 | **Command-line tool:** inspect, verify, report health, compact, convert and export | **done**: `inspect`, `verify`, `health`, `export`, `compact`, `convert` | |
| 8 | **Import and export:** NumPy, `.fvecs` and `.ivecs`, Parquet, metadata as JSON | **done**: NumPy, Arrow and Parquet, importers from hnswlib, FAISS and Chroma, export to JSON Lines or CSV, `.fvecs`, `.bvecs`, `.ivecs` and `.fbin` | |
| 9 | **Observability:** a metrics callback (latency, log size, checkpoints) and a logging hook | **done** (`observe.h`) | |
| 10 | **Published benchmarks:** SIFT1M, GloVe and a modern embedding set, against hnswlib, USearch and FAISS | **done**: `bench/python/compare.py`, and results on SIFT1M and GloVe published on the `benchmarks` branch (`real-datasets/`) | |
| 11 | **RaBitQ quantization** | **done** (`CodecKind::RaBitQ`); with 1, 2 or 4 bits; open: re-ranking pools sized for it (one-bit codes need far more candidates) | 1 day |
| 12 | **Half-precision storage** (f16, bf16) | **done**, also in the disk index, and for cosine originals | |
| 13 | **Memory-mapped loading** of saved indexes | **done** (`open_mmap`) | |
| 14 | **Multivector records:** several vectors per record (named, or chunks), and late-interaction (ColBERT) scoring | **done** (named vectors, `MultiVectorIndex`) | |
| 15 | **Faster sparse search** for long posting lists (~~a write-ahead log for a standalone `SparseIndex`~~: **done**) | **done** (Block-Max WAND): 2.6 to 2.8 times faster for queries of 2 to 8 terms; queries of many terms are still read in full | |
| 16 | **Filtering:** ~~ACORN filtered graph search~~, ~~date fields~~, ~~payload posting lists~~, ~~facet counts~~, ~~geographic fields~~ (all **done**) | **done**: traversal aware of filters correlated with the data | |
| 17 | **Search extras:** ~~diversity re-ranking (MMR)~~, ~~recommendations from positive and negative examples~~ ; ~~automatic beam width for a target recall, Hamming and L1 metrics~~ | **done** | |
| 18 | **Records:** ~~string and UUID IDs~~; ~~expiry (TTL)~~ (**done**, for collections) | | |
| 19 | **Concurrency:** searches that do not wait for changes | **Partly done**: an `HnswIndex` insertion, a collection's `add` and `upsert`, and `add_batch` (linked in short steps, published whole) no longer hold searches up while they search; open: bulk removals and maintenance in short exclusive steps, and write throughput under heavy reading (finer-grained locks) | 1–1.5 weeks |
| 20 | **Quality:** ~~fuzzing the file and log loaders~~ ; ~~splitting the test program by group for faster builds~~ (**done**); Windows on ARM | | 1 day |
| 21 | **Optional HTTP server** around the library | **done** (`server.h`, `hnsw-lite serve`) | |
| 22 | **Memory layout and prefetching** for indexes larger than the cache (vectors next to their links, neighbors fetched ahead) | Links beside vectors: **done** (`colocate_links`), no faster on the machine measured. Measured: single-thread insert cost doubles from 100,000 to 2,000,000 vectors, a cache effect; open: fetching neighbors further ahead | 1 week |

## Left out deliberately

**Sharding, replication, encryption at rest and access control.** These belong to a database server such as Qdrant or Milvus, not to a library. The optional HTTP server (21) is as far as hnsw-lite should go in that direction.

## Suggested order

| Stage | Features | Why |
|---|---|---|
| **A. One object, no babysitting** | ~~1, 2, 3~~ (done) | Turns the toolkit into a product: one API, maintained automatically |
| **B. Reach** | ~~4, 5, 6~~ (done) | Python first, then C++ packaging and other languages |
| **C. Operating it** | ~~7, 8, 9~~ (done) | Looking inside indexes, moving data in and out, watching them in production |
| **D. Confidence** | ~~10~~ (done), 20 | Published numbers on standard datasets (done); faster builds |
| **E. Speed at scale** | 19, 22, ~~15~~ | Writers and readers both fast; memory locality; text search on large corpora |
| **F. Quality of results** | ~~11, 12, 13, 14, 16, 17~~ (done) | As real usage shows which matter most |

Done so far: stage A (collections, their automatic maintenance, presets); the core (deletion, updates, saving, thread safety, parallel building); records and bulk changes; search by ID, among given IDs, deadlines and cancellation; compression (SQ8, binary, PQ, RaBitQ, half precision, Matryoshka truncation, codes only); IVF and the disk-based index; health reports, upkeep and rebuilds; durability; hybrid search with BM25 text analysis; filtering with geo filters, payload posting lists and faceted search; group-by and recommendations; string keys and expiry; the command-line tool; Python bindings, wheels, modules with the APIs of seven other Python libraries, Arrow and Parquet, and importers; benchmark tools. Most recently: everything marked done above in items 6 to 9, 11 to 17, 20 and 21. Before that: connected inner-product graphs, group-by filled from group members, insertions that leave searches running, a parallel deterministic `compact()`, and a leaner search loop.