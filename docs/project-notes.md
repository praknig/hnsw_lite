# Project notes

Why hnsw-lite exists, its current limitations, the roadmap, how it compares with established libraries, and references.

## Why this project

Vector search is the backbone of modern AI infrastructure: retrieval-augmented generation (RAG), semantic search and multimodal retrieval all depend on it. Production vector databases get their speed from low-level C++ work: memory layout, cache efficiency and SIMD math.

hnsw-lite implements that core in a small, readable codebase, with every design decision documented.

## Limitations

These are deliberate for the current stage:

- **Changes run one at a time.** Indexes are thread-safe, and every change takes the lock alone to apply itself. An `add`, `update` or `upsert` on an HNSW index finds and chooses its neighbors while searches keep running and holds them up only to link (see the [architecture](architecture.md)); so does a collection's `add` and `upsert`, and `add_batch` (linked in short steps, published whole: searches wait at most one step, 3.3 ms on one thread for 5,000 vectors). Bulk removals and maintenance (`upkeep`, `compact`, `reorder`) still hold the lock for their whole run (measured on 50,000 vectors: from 0.3 s for 1,000 removals to seconds for `compact`).
- **Writes slow down under heavy concurrent reading.** Since searches are no longer held up by an insertion's search work, a writer competes with them for the cores: with 10 to 19 readers on 20 threads, upserts and adds ran 2.4 to 8 times slower than with readers kept out, while the readers ran 2 to 8 times faster. Finer-grained locking would serve both.
- **Heavy update churn weakens the graph until upkeep.** Each update links a new version and repairs around the old one; small losses add up. Measured on the current code with test `c14`'s 20 vectors and its 6,400 upserts (320 per vector) applied in 200 random orders: a vector became unreachable in 1 order (at worst 1 of the 20), and none after `upkeep()`, which reconnects them; removal repair keeps each former neighbor's incoming link (see the [user guide](user-guide.md#upkeep)). `compact()` still rebuilds the graph completely. (hnswlib has the same weakness with repeated updates.)
- **Inner product with vectors of very different lengths:** neighbors are chosen by angle, so the graph stays connected and searches find their answers (measured on 500,000 recommendation-like vectors: recall@10 0.993 at `ef` 64; filtered graph searches found every right answer). Vectors of very small length, though, are rarely any other vector's nearest by inner product, so many have no link pointing to them (a health report counts them unreachable); they are found as answers when a filter or `among` asks for them. If lengths carry no meaning in your data, normalize and use cosine.
- **Cosine indexes use twice the memory for vectors by default**, keeping each vector as given (for `get_vector`) besides the normalized copy used for searching. `QuantizationParams::originals` keeps it as float16, or not at all.
- **Graphs made almost entirely of identical vectors keep some of them unreachable until upkeep.** Neighbor selection now keeps copies of a vector (up to the room distinct neighbors do not need) and breaks distance ties by a hash of the pair: with a dozen copies per value nothing becomes unreachable; with 600 identical vectors and M 8 about 10% do (98.5% before), and `upkeep()` reconnects them. Run it after building heavily duplicated data.
- **HNSW build speed.** One-by-one adds are single-threaded (use `add_batch` to build on several threads).
- **A plain `save()` does not force data onto the physical disk:** it is atomic (temporary file, then rename), but a power cut right after it returns could lose it. Durable directories (`open_durable()`) flush their log and snapshots to the disk itself.
- **HNSW reclaims memory by reuse.** A removed vector's slot is reused by the next insert, so memory stays bounded by the peak number of live vectors, but it is not returned to the system until `compact()` is called.
- **Index IDs are 64-bit integers.** Collections can also take string keys (`string_ids`): each is hashed to a 64-bit ID, and two keys with the same hash are refused, never mixed up.
- **Text analysis is English-first:** stemming and stop words are English; other languages get Unicode-aware tokens (`unicode`) without stemming. No synonyms.
- **Sparse search reads queries of many terms in full.** Short queries over long lists skip blocks that cannot matter (Block-Max WAND); for long ones that was measured not to pay. A standalone `SparseIndex` can be durable (`open_durable`), as collections are.
- **Group-by with very large groups** (over 4,096 documents per value) fills short groups with the full filtered search rather than a search among the group's members; grouping by a field with few, large values (a category) stays slow.
- **One process per durable directory**, enforced with a lock file; a checkpoint holds changes (not searches) while its snapshot is written.
- **Filters are limited to 256 levels of nesting.** Combine many conditions with `in()`, `has_any_tag()` or a balanced tree instead.
- **Dynamic metadata fields are never removed**, even when no vector uses them: field names are the schema, and removing one automatically would silently forget its type. Unused strings, by contrast, are reclaimed.
- **Filter-aware graph construction is not implemented.** Very selective filters go to exact search; between roughly 3% and 10% selectivity (from 1% for custom predicates, which are sampled rather than counted, and for more than 50,000 matches) the planner's thresholds matter most, and may need tuning per dataset.
- **HNSW range search is approximate**, like k-nearest search; use `Strategy::ForceExact` when every vector in the radius must be found.
- **Custom predicates must be thread-safe** when used with batch search, and the planner can only estimate them by sampling.
- **Inner product costs more per search than L2 and cosine.** It is not a true distance: on data with very different lengths, a healthy graph needs more distance computations per query (measured on 500,000 recommendation-like vectors at `ef` 64: 1.35 times as many, and half the queries per second), and building took 2.3 times as long.
- **Very small `M` builds a sparse graph.** `M = 2` works but leaves about 10% of nodes unreachable in tests; use `M >= 8`.
- **Float kernels compare one pair of vectors at a time** (PQ4 codes are scanned 32 at a time). Batched query-vs-many kernels and matrix-multiplication-based flat search are possible future optimizations.
- **On some older Intel CPUs, heavy AVX-512 use lowers the clock speed.** If the AVX2 version benchmarks faster on your machine, that is why.

## Roadmap

Every feature that could come next, consolidated and in a suggested order, is in the [feature catalog](feature-catalog.md). Compression and new index types (quantization, Matryoshka truncation, IVF and a disk-based index) have their own [plan](compression-and-index-types-plan.md).

- [x] **Layer 1:** aligned vector store, arena allocator, graph storage, ID mapping, tests
- [x] **Layer 2:** SIMD distance kernels (scalar, AVX2, AVX-512, NEON), runtime dispatch, tests, benchmark
- [x] **Layer 3a:** Flat index with top-k heap, used as ground truth
- [x] **Layer 3b:** HNSW index: random levels, insertion, neighbor heuristic, beam search, visited lists
- [x] Search benchmark on synthetic data (recall@10 vs. queries per second)
- [x] Continuous integration: Linux (GCC, Clang, sanitizers), Windows (MSVC, MinGW) and macOS on ARM
- [x] Real deletion: reusable IDs, slot reuse, graph repair, `compact()`
- [x] Updating vectors: `update` and `upsert`
- [x] Saving and loading indexes
- [x] Thread-safe indexes: one lock per index (stage A)
- [x] Parallel building: `add_batch` links vectors on several threads (stage B)
- [x] Bulk changes by filter: `remove_where`, `set_metadata_where`, `count_where`
- [x] Reading records back: `get_vector`, `get`, `scan` (file format version 2)
- [x] `remove_batch`, `search_by_id`, and deadlines, cancellation and progress
- [x] Compression: k-means and the codec interface; SQ8 and binary codes with re-ranking; Matryoshka truncation; keeping only codes (file format version 3)
- [x] SIMD kernels for code distances (SQ8, binary)
- [x] Product quantization
- [x] An inverted file (IVF, and IVF-PQ) for `FlatIndex`
- [x] A disk-based index, read-only (see the [plan](compression-and-index-types-plan.md))
- [x] Health reports for every index of dense vectors (step 1 of index upkeep)
- [x] Index upkeep: better repair under churn, incremental `upkeep()`, automatic `compact()` (step 2)
- [x] Rebuilds while in use, with an atomic swap, retraining codecs and IVF lists (step 3)
- [x] Durability: a write-ahead log with snapshots and crash recovery (`open_durable()`)
- [x] Sparse vectors, BM25 and hybrid search with rank fusion (`SparseIndex`, `hybrid_search()`)
- [x] Write-ahead log for `SparseIndex`
- [x] MaxScore pruning for long posting lists. Tried: an exact document-at-a-time MaxScore read 29% fewer postings but searched 4× slower than the term-at-a-time loop (measured on 50,000 SPLADE-like documents, k = 10 and 100): finding the next document across the query's cursors costs more than the postings it saves. A faster version needs block-max indexes or skip structures: since done, as Block-Max WAND (below).
- [x] Fuzzing the file and log loaders
- [x] Collections: documents over dense, text and sparse sides, durable as a whole (`Collection`)
- [x] Automatic maintenance of collections (`MaintenancePolicy`, `maintain()`, a background thread)
- [x] Presets for collections (`CollectionOptions::preset`)
- [x] ACORN filtered graph search, chosen by the query planner
- [x] RaBitQ compression (one bit per dimension and two numbers; helps most for L2 and wide vectors)
- [x] Python bindings with NumPy and pandas integration (`hnsw_lite_lib`)
- [x] Python wheels for Linux, macOS and Windows (`pip install hnsw-lite-lib`)
- [x] C++ packaging: an installable CMake package (`find_package(hnsw_lite)`), a vcpkg port and a Conan recipe
- [x] A stable [C interface](c-api.md), and bindings for Rust, Go and Node.js
- [x] Search features: metadata, filtered search with a query planner, payload index (counts), batch search, range search
- [x] Payload index posting lists; faceted search (top values, numeric ranges, distinct counts)
- [ ] Filter-aware graph construction. Measured first (30,000 vectors, filters from 0.5% to 30%, correlated with the clusters or not, indexed or ranges): recall was already 0.995 or better everywhere; the gap was cost, for correlated filters past exact search's limits. Built instead: the planner's exact fallback (4.3 to 6.2× faster there). Construction changes stay open for data where recall does fall.
- [x] Graph reordering for memory locality (`reorder()`), score modifiers (recency decay, confidence, boosts), dates, MMR diversity, document expiry (TTL), string keys
- [x] Benchmark tools: a comparison with hnswlib, FAISS, USearch, Voyager, LanceDB and Chroma, searches while others write, a stress test at a million vectors and more, nightly and weekly jobs publishing charts
- [x] Half-precision vectors (float16, bfloat16), a compact ID map, and collection settings (expiry, string keys) saved with the collection
- [x] Benchmark results on SIFT1M and GloVe, published on the `benchmarks` branch (`real-datasets/`, from 2026-10-28)
- [x] Collections: scanning every document, and exporting to a DataFrame (`scan()`, `documents()`, `to_pandas()`)
- [x] Faceted search: counts by field over the top hits and the whole corpus, filtered counts, numeric ranges
- [x] A command-line tool: `inspect`, `verify`, `health` and `export` for any file (`health` not for a sparse index or a collection of text only, `export` not for a disk index)
- [x] A first release on PyPI (v0.4.0), with a [changelog](../CHANGELOG.md) (from v0.4.1)
- [x] LangChain and LlamaIndex vector stores
- [ ] An ann-benchmarks adapter
- [ ] Publishing the Rust, Go and Node.js bindings
- [x] Integer SIMD kernels for SQ8 distances (inner product and cosine)
- [x] Half precision for the disk index (float16, bfloat16)
- [x] Group-by (`search_groups`): the best documents rather than many chunks of one
- [x] Recommendations from example documents (`recommend`)
- [x] Geo filters (`geo_radius`, `geo_box`) over two numeric fields, across the antimeridian
- [x] Text analysis for BM25: the Snowball English stemmer, stop words, Unicode-aware tokens (opt-in, saved with a collection)
- [x] Python: reranking hooks (cross-encoders), Arrow and Parquet import and export, importers from hnswlib files, FAISS and Chroma, modules with the APIs of hnswlib, Faiss, Annoy, Voyager, USearch, ChromaDB and Qdrant
- [x] A profiling review: quadratic bulk removals, insertions and filter compilation made linear or O(n log n); filters evaluated a column at a time; lighter hybrid fusion; a faster checksum (see [Performance](performance.md#profiling-review-complexity-and-hot-paths))
- [x] Inner-product graphs that stay connected when lengths vary widely (neighbors chosen by angle, lists filled up)
- [x] Group-by filling short groups from their members; searching among given IDs (`SearchOptions::among`)
- [x] Insertions decided under the shared lock: `add`, `update` and `upsert` (and an update's repair) let searches run meanwhile
- [x] Parallel, deterministic `compact()` (`OperationOptions::threads`; the same index whatever the thread count)
- [x] A leaner search loop: 8.7% fewer instructions, 15 to 19% faster measured, the same results
- [ ] Write throughput under heavy concurrent reading: finer-grained locking (per node, as hnswlib does) or priority for a writer's final step
- [x] Collections: a document's `add` and `upsert` decide the dense side's links alongside searches, as an `HnswIndex` does for its insertions
- [x] `add_batch` in short exclusive steps: its vectors pending (invisible) until published together, its links decided between the steps
- [ ] Bulk removals and maintenance (`upkeep`, `compact`, `reorder`) in short exclusive steps, so searches do not wait for them as a whole
- [ ] A bulk-load mode for `add_batch` when nothing searches meanwhile
- [ ] Cheaper update planning: an update decided alongside searches costs 45% more in all than one done under the lock (its repair is simulated ahead), measured on collections
- [x] Memory layout: vectors next to their links (`colocate_links`, opt-in: no faster on the machine measured)
- [ ] Prefetching neighbors further ahead, for indexes larger than the cache
- [x] Block-Max WAND for long posting lists (BM25 text and hybrid search at scale)
- [x] Filter-aware traversal for filters correlated with the data (ACORN for clustered matches)
- [x] Float16 originals, or none, for cosine indexes
- [ ] Re-ranking pools sized per codec (RaBitQ and binary need far more candidates)
- [x] Multi-vector documents: named vectors, and late interaction (`MultiVectorIndex`)
- [x] Read-only, memory-mapped opening shared by several processes (`open_mmap`)
- [x] L1 and Hamming metrics; kernels for AVX-512 VNNI and FP16, ARM DotProd and FP16; RaBitQ of 2 and 4 bits; PQ4 scanned 32 codes at a time
- [x] A recall to reach instead of a beam width (`target_recall`)
- [x] Tenants with indexes of their own (`tenant_field`)
- [x] Observability: Prometheus, OpenTelemetry, a log of slow operations ([guide](observability.md))
- [x] An [HTTP server](server.md); `compact`, `convert` and `serve` in the command-line tool

The core capabilities (real deletion, updating vectors, saving and loading, thread safety and parallel building, all done) were planned in [docs/core-capabilities-plan.md](core-capabilities-plan.md), with 119 test scenarios in [docs/core-capabilities-test-plan.md](core-capabilities-test-plan.md). The [hardening and performance plan](hardening-and-performance-plan.md) schedules the remaining work together with edge-case fixes and optimizations.

## Comparison with existing implementations

The comparison with hnswlib, USearch, FAISS, Annoy, ScaNN, Voyager, DiskANN, sqlite-vec and the vector databases LanceDB, Chroma, Qdrant and Milvus is in the [feature catalog](feature-catalog.md#compared-with-similar-libraries).

## References

- Yu. A. Malkov and D. A. Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*, arXiv:1603.09320.
- [hnswlib](https://github.com/nmslib/hnswlib)
- [Faiss](https://github.com/facebookresearch/faiss)
- [Qdrant](https://github.com/qdrant/qdrant)
- [Milvus](https://github.com/milvus-io/milvus)
- [USearch](https://github.com/unum-cloud/usearch)
- S. Jayaram Subramanya et al., *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node*, NeurIPS 2019.
- L. Patel et al., *ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data*, SIGMOD 2024.
- J. Gao and C. Long, *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*, SIGMOD 2024.
- G. V. Cormack, C. L. A. Clarke and S. Buettcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR 2009.
- [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks)
