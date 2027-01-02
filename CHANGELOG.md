# Changelog

Notable changes in each release, newest first. While the version is 0.x, a new minor version may change the API; a patch version does not.

## Unreleased

### Added

- **Searches that stop by distance.** After `HnswIndex::tune_ef()` with queries of your own, searches with `target_recall` stop once everything left is more than a measured ratio times as far as the 10th best (the k-th, for a larger k) (`EfCurve::ratios`, `SearchStats::stop_ratio`), where that is cheaper than an `ef`: the same recall with up to 27% fewer distances and 38% less time on SIFT1M, GloVe and Fashion-MNIST.
- **`DiskIndex` takes 63 bytes less memory per vector** (measured without PQ codes: 20 instead of 83) and opens twice as fast: IDs are found by binary search in a sorted order of 4 bytes a vector instead of a hash map beside a sorted copy.
- Python: modules with the core of the APIs of Faiss, Annoy, Voyager, USearch, ChromaDB (in memory
  and on disk) and Qdrant's local client: `from hnsw_lite_lib import faiss, annoy, voyager,
  usearch, chromadb, qdrant`. What they lack raises an error. Several clients and processes may use
  one `chromadb` or `qdrant` directory at once, threads may share any index, and a save that fails
  leaves the old file. See
  [docs/python.md](docs/python.md#coming-from-other-libraries).
- Python: metrics by name (`HnswIndex(384, "cosine")`), and `add(vectors)` without IDs, which gives
  the vectors free ones and returns them.
- `hnsw-lite-migrate` converts hnswlib and Faiss files and Chroma collections, keeping a Chroma
  collection's metric wherever it was set. Metadata fields of mixed types are refused by name, or
  stored as text with `--mixed-as-text` (`mixed=` in `importers.from_chroma`).
- A `Dockerfile` for `hnsw-lite serve`, and an image for each release.
- **The complete comparison with other libraries runs every week** (it was monthly), and the README shows its newest charts. `bench/python/concurrent_load.py` measures searches from several threads, alone and while others write, for indexes in memory and durable; `compare.py` can also measure `open_mmap`, Voyager, LanceDB and Chroma.
- The README's benchmark table has only figures that scripts in the repository reproduce. The one for searching while writing did not say that the index was in memory, and had no script.
- The documentation says what each durability mode keeps: every acknowledged change survives a crash of the process, but a power loss only with `Synced`; the default, `Grouped`, can lose the last 10 ms.

### Fixed

- **`HnswIndex::add_batch` from the progress function of an `add_batch` on the same index waited for ever**, and other changes from there went through in the middle of the batch. Every change of an index from there now throws `std::logic_error`, as the documentation said; searching works.
- **CMake: programs using the library are compiled as C++20 without asking for it.** The README's `FetchContent` example failed with compilers whose default is older, such as GCC.
- Python: the `chromadb` module takes the space and the settings of a `spann` configuration, which it ignored (the space became `l2`), and refuses unknown settings of `hnsw` and `spann`, as ChromaDB does.
- A filter with a field the schema does not have, or of the wrong type, is refused by `Collection::search`, `search_groups` and `recommend` also while the collection is empty, with `k = 0`, and for a tenant without documents.
- `FlatIndex`: `compact()`, and `rebuild()` without a codec or lists, start the count of changes in `health()` again; such a `rebuild()` honors `cancel`, `deadline` and `progress`.
- Server: a refused request is counted in `/metrics` under its route, not under `other`, and `--log` has a line for those refused before they were read whole. `/openapi.json` describes every member of a hit.
- The JSON interface takes `expires_at` and a decay's `origin` as `{"$date": ...}` too, and `recommend` by key in a collection with tenants says that a tenant is needed, not that the document is unknown.
- Observers get `k` = 0 for a range search without a limit, not the largest 64-bit number. `format_date()` of the smallest 64-bit number overflowed. A change too large for the log of a durable index (1 GiB) is refused with advice to split it.
- Benchmarks: a dataset that cannot be downloaded no longer ends the whole weekly run; `compare.py` no longer uses a cached file made for another `--filtered-queries`; `concurrent_load.py` skips the durable measurements with another `--M` or `--ef-construction`, which could only fail.
- The documentation was compared with the code line by line, and about 130 statements corrected or added.
- **Command line: `hnsw-lite export` could write over the index it reads** (`export X --output X`, or into the durable directory `X`), and `convert ... --ids` over its input or output: the index was gone, and the command reported success. Both are refused, under any name of the file (links included). A text file is now written whole or not at all, as indexes are, so a failed export leaves the old one.
- An infinite `k1` or `avg_doc_length` in `Bm25Params` is refused; it was accepted, and then no text could be stored or scored.
- **Python: values of a wrong kind raise `TypeError` or `ValueError`,** not `RuntimeError` with a message about C++ types: an ID beyond 64 bits, lists of several kinds of values in a filter, a field type that does not exist (`KeyError` in `Collection`). `HnswIndex`, `FlatIndex` and `CollectionOptions.set_schema` take field types by name (`"int"`, `int`), as `Collection` does.
- **Python: `upsert_many` with expiry times and integer IDs** checks that every list has one entry per ID; one too short raised `IndexError` after some documents were stored, one too long was cut.
- Python: `upsert_dataframe` takes rows without a vector, so what `to_pandas()` gives can always be loaded back; `search(as_dataframe=True)` has columns for `rerank_score` and named `vectors`; `recommend` takes NumPy integers.
- **`target_recall` reaches what is asked for on real queries.** The trial queries an index makes up were far too easy: asked for 0.95, real queries of SIFT1M got 0.86 (0.65 with k = 1) and of GloVe 0.86; now 0.95, 0.97 and 0.96. Searches that fell short do more work than before.
- With more busy clients than `max_connections`, the server cut off connections just answered, whose next requests were lost. Answers now end the connection (`Connection: close`) while others wait, and only connections idle for a second are closed for them.
- `save()` and the other functions that write a file refuse a target that is not a regular file (a device or pipe was replaced), write through a symbolic link instead of replacing it, keep the permissions of the file they replace, take names of up to 255 bytes, and refuse a path with a NUL character.
- Durable directories and the server's data directory may be given relative to a working directory that changes later. A checkpoint of an index whose directory was moved or replaced while open is refused: it could write into another index.
- After `fork()` (Python's `multiprocessing` and data loaders, preloading web servers), batches in the new process waited for ever for worker threads it does not have, and so did closing an index: it now starts its own. A durable index opened before the fork can be read there; changes, which were written over the parent's log, are refused. Closing it in the parent releases the directory although the other process still runs.
- `HealthOptions` sample sizes that add up to more than 2^64 made `health()` read out of bounds. Lifetimes, intervals, budgets and timeouts of centuries overflowed: `ttl.default_ms` of 2^63 - 1 ("for ever") expired documents at once.
- Collections searched with a filter ask it about each document once per search (up to 40% faster when few match).
- **Filters matching about 1% to 3% of a large `HnswIndex` missed results** when the field had no payload index (and, at 2% to 3%, with one): SIFT1M at 1%, recall@10 0.75 at `ef` 16 and 0.95 at 256. The planner now counts a filter's matches when its sample finds few, and scans up to 3% of the vectors (50,000 at most) exactly: recall 1.00, in less time. Custom predicates are still sampled.
- **Searches repeating a filter listed its matches again each time.** An `HnswIndex` now keeps the lists of the last 8 filters until it changes: with 10% of a million vectors matching, a search takes 0.7 ms instead of 3.0 (`ef` 16), or instead of 5.6 with a payload index. Same results.
- **Several threads saving to one path could leave no file.** `Collection`, `SparseIndex` and `MultiVectorIndex` shared one temporary file name, so saves broke each other's files. Each now writes its own, as `HnswIndex` and `FlatIndex` did. A save to a full disk says so instead of "iostream error".
- **A `FlatIndex` with PQ4 and a chosen `pq_subspaces` could not be loaded after `rebuild()`** ("codes have the wrong size"), from a file or a snapshot, and `health()` compared its codes with ones of another size.
- **Search options are obeyed or refused, never ignored.** `FlatIndex::search_batch` and `search_range` ignored `SearchOptions::among`, and so could return IDs the caller had left out; batches, range searches and `DiskIndex` ignored `modifiers` and `diversity`; range searches, and batches over inverted lists, ignored `target_recall`. They now throw `std::invalid_argument`.
- **`remove_where()` and `remove_expired()` could remove a document that another thread had just changed** so that it no longer matched (or had just renewed).
- **`FlatIndex::search_batch` could hang** if a predicate changed the index, with a codec or inverted lists and several threads. It throws `std::logic_error`, as everywhere else. So does a predicate that changes another collection, with which two threads could have waited for each other for ever.
- **Planner settings are all saved.** `acorn_below`, `acorn_ef_multiplier`, `fallback_factor`, `correlation_below` and `seeds` came back as their defaults from files, snapshots and logs. Files without changes to them are byte for byte as before.
- **An empty collection checks queries:** a vector of the wrong length, a NaN or an invalid `diversity` was accepted until the first document was stored.
- `k` above a quarter of the largest `size_t` returned 20 results where candidates are re-scored or fused; it returns all.
- `hnsw-lite verify` reads every node of a disk index (`DiskIndex::verify()`), and no longer says OK when only a search would have found the damage. `DiskIndex::build` refuses sizes that `open` would refuse.
- Two servers can no longer start on one empty data directory.
- JSON `facets` with `ids` accepts `tenant`, as documented (`CollectionTenant::facets_for`), and the OpenAPI description of `recommend` lists only the options it takes.
- `Collection::options()` read the maintenance policy while `set_maintenance()` wrote it (a data race).
- **Python: `usearch.Index.view()` checks the file.** A damaged one gave wrong results or crashed Python.
- **Python: dates given to an index's `upsert`, `update` and `set_metadata`** as `datetime64[ns]` were stored as nanoseconds. Every index method now takes dates, missing values and dict filters as `add()` and `search()` do.
- **Python: Arrow and Parquet exports kept no metadata field named `key`, `expires_at` or `sparse`** if the collection had no column of that name.
- `bench_baseline --files` ignored the metric and every argument after it.
- **A durable index or collection could lose changes after an error, not only a crash:**
  - A disk error while reading the log at opening looked like its torn end, and what followed was cut off. It now throws, and nothing is changed.
  - Running out of memory while reopening dropped the last change for good.
  - A directory whose `DURABLE` file was gone was emptied and started anew. It is now refused with `FormatError`; only a creation cut short is started again.
  - With `Durability::Synced`, a change that failed because the disk could not sync could come back at the next opening.
  - A `Collection::remove_where` that ran out of memory half-way had removed documents that came back at the next opening.
- **Building a `DiskIndex` noticed no error when reading back its temporary files.**
- **Server: a request body could take 78 times its size in memory** (57 MB of `""` took 4.4 GB). Now about 20 times at worst, and parsing is no slower.
- **Server: a collection that could not be created left its directory behind,** so the name was taken, and served after a restart. With no file left to open, idle connections also kept new clients out; now the longest idle makes room.
- **Python: a method called on `None` through its class** (`HnswIndex.health(None)`) crashed Python, and so did a tenant's name that is no string (`collection.tenant(5)`, `search(..., tenant=5)`). Both are now a `TypeError`. So did a metadata name with a NUL character and a NumPy value.
- **Python: a document whose text was given as bytes that are not UTF-8** made `get()` and searches returning its text fail; a tenant's name, `tenants()`. They are refused (`UnicodeDecodeError`), and what a file holds already is shown with U+FFFD in place of the bad bytes. Text of another type is a `TypeError` that says so.
- **Command line: the temporary copy of a durable directory** (made unless `--in-place` is given) is now always a new directory that only its owner can read, deleted also if copying fails.

### Security

- The vcpkg port checks the SHA-512 digest of the release it downloads.

### Internal

- The Python module is 15% smaller (4.2 to 3.6 MB on Linux) and no slower: code that nothing calls is left out, and it exports none of the library's functions.
- Code that stood in several places is now in shared functions (`algorithms.h`, and helpers of the files concerned). Files, logs and results are byte for byte the same.

## 0.4.1 (2026-12-25)

### Added

- **L1 and Hamming metrics.** `Metric::L1` (Manhattan distance) works with every index in memory, with SQ8, PQ, binary, float16 and bfloat16 codes, and with inverted files. `Metric::Hamming` is for binary embeddings: vectors of 0s and 1s, stored packed (24 dimensions in 4 bytes, about 21 times smaller than floats) and compared with popcount instructions. `bits_from_bytes()` unpacks embeddings that arrive as bytes.
- **Kernels for newer CPUs, chosen at run time:** AVX-512 VNNI and ARM DotProd for SQ8 inner product and cosine (the same results), AVX-512 VPOPCNTDQ for Hamming, and AVX-512 FP16 and ARM FHM for graph searches over float16 codes (they choose candidates; the distances reported are computed as before). A compiler without these instructions (GCC 11 has no FP16) builds the library without them.
- **Cosine indexes can stop keeping two copies of every vector.** `QuantizationParams::originals`: `Exact` (default, as before), `F16` (the copy as given in float16: a quarter less vector memory) or `None` (half: `get_vector()` returns the normalized vector). Searches never read these copies, so results are identical. Applies to truncating (Matryoshka) indexes too, in memory and in files. Files of the default setting are unchanged; older versions refuse the others.
- **Indexes that stay on disk: `save_mapped()` and `open_mmap()`** (`HnswIndex`, `FlatIndex`). The file is used in place: opening takes microseconds whatever its size (with `LoadOptions::verify_checksum` off; by default the file is read once and every value a search relies on is checked), several processes share one copy, and the index may be larger than memory. An index opened this way is read-only; `load()` reads the same file into memory, as an index that can change. These files have format version 4; `save()` is unchanged.
- **`load()` without checksums:** `LoadOptions::verify_checksum = false` skips comparing them (sizes and values are still checked).
- **RaBitQ with 2 and 4 bits per dimension** (`CodecKind::RaBitQ2`, `RaBitQ4`): 16 and 8 times smaller than floats. Recall@10 of 4-bit codes, re-ranked: 0.98 to 1.00. From the codes alone: 0.93 to 0.95 on vectors like embeddings, 0.66 to 0.90 on synthetic ones with noise in every dimension. Their distances are sums of integers, the same on every CPU.
- **PQ4** (`CodecKind::PQ4`): product quantization with 16 centroids a part, 16 times smaller than floats by default. A `FlatIndex` without lists scans 32 codes at once with shuffle instructions (3 times faster than one at a time, same results), keeping its codes a second time in that order.
- **`HnswParams::colocate_links`** and `HnswIndex::colocate_links()`: keep each vector's level-0 links right after it in memory. Same results; no difference in speed was measured on our test machine, so it is off by default and there to be measured on yours.
- **`SearchOptions::target_recall`** (`HnswIndex`): ask for a share of the true nearest neighbors instead of an `ef`. The index measures what each `ef` finds, once per `k`, and again when it has doubled or halved. `HnswIndex::tune_ef()` does it ahead of time and with your own queries, and returns the curve. 1.0 is an exact scan.
- **Filters that follow the data:** when a filter's matches are scarce around the query (compared with the whole index), the search now starts among them (`PlanReason::Correlated`; `PlannerParams::correlation_below`, `seeds`). Measured on 30,000 clustered vectors, filters matching whole clusters away from the query: 1.2 to 5.3 times fewer distances, recall 0.979 to 0.999 where it was 0.907 to 0.997. Other searches are unchanged.
- **Sparse searches skip what cannot matter (Block-Max WAND).** `SparseIndex` keeps the largest and smallest weight of every 64 posting entries and skips blocks whose documents cannot reach the best `k` so far. Results are identical, score for score. Chosen by itself for short queries over long lists, and given up early if it does not pay. Measured on 200,000 synthetic documents (Zipf-distributed terms, BM25 weights, k = 10): 2.6 to 2.8 times faster for 2 to 8 terms; queries of many terms are read in full, as before. `Strategy::ForceExact` and `ForceGraph` choose by hand.
- **Multivectors and ColBERT's MaxSim** (`multivector.h`). `MultiVectorIndex` stores documents of many vectors each (one per token, as late-interaction models give) and finds the ones with the highest MaxSim: for each query vector the document's most similar vector, summed. Candidates come from an HNSW search per query vector; the scores returned are always computed in full. Any metric and codec, predicates, deadlines, all-or-nothing batches, saving and loading. Measured on 5,000 texts of 20 to 39 vectors: recall@10 0.99 in a tenth of the time of comparing everything. Also `maxsim()` and `maxsim_distance()`, and `HnswIndex::distances()` (several queries against given IDs).
- **Named vectors in a collection** (`CollectionOptions::vectors`). A document can carry any number of vectors under names of their own (a title's beside the body's, an image's beside the text's), each with its own dimension, metric, graph and codec; or many vectors in one field, compared by MaxSim. Queries can use any of them, fused with the main vector, text and sparse vectors (`CollectionQuery::vectors`, `vector_weights`). Saved, logged, recovered and maintained like the rest. Collections that use none are written exactly as before.
- **Tenants (namespaces)** (`CollectionOptions::tenant_field`). Each tenant of a collection gets indexes of its own, chosen by a metadata field: its searches cost what its own documents cost, return exactly what a separate collection would, and cannot meet another tenant's documents. A search must say whose documents it wants (`tenant`, or `all_tenants`). `Collection::tenant(name)` is a handle that only ever sees and changes one tenant's documents, with string keys of its own; clearing a tenant drops its indexes at once (2,000 documents in 0.4 ms). `Collection::tenants()` lists them.
- `CollectionSearchOptions::target_recall`, as for `HnswIndex`.
- **Observability** (`observe.h`, [guide](docs/observability.md)). `observe()` on every index and collection reports each search (time, distances, beam, strategy, whether a deadline stopped it, and the recall of every Nth) and each change, compaction, rebuild, checkpoint and flush of the write-ahead log. `MetricsObserver` counts them for Prometheus and OpenTelemetry (OTLP JSON), `LogObserver` writes slow and failed ones as JSON lines, and an `Observer` of your own gets the events themselves. `unsynced_log_bytes()` tells how far the log on disk is behind.
- A stable C interface, `hnsw_lite_c.h`, in the library and as a shared library of its own
  (`-DHNSW_LITE_BUILD_C=ON`, with a pkg-config file): indexes with arrays, collections with JSON
  in and out, statuses instead of exceptions, and a strict JSON reader that names what is wrong
  and where. The basis of the Rust, Go and Node.js bindings. See `docs/c-api.md`.
- Bindings for Rust (`bindings/rust`), Go (`bindings/go`) and Node.js (`bindings/node`, with
  TypeScript types), built on the C interface: indexes, collections, tenants, metrics; errors
  of each language's own kind; safe from several threads, and tested in CI on Linux and macOS.
- `hnsw-lite compact` rebuilds any index or collection without what was removed, into a new file
  or in place. `hnsw-lite convert` makes indexes and collections from `.fvecs`, `.bvecs`,
  `.ivecs`, `.fbin` and JSON Lines, from each other, and back to
  `.fvecs`, `.fbin`, JSON Lines and CSV. `inspect`, `verify`, `health` and `export` know multivector indexes, named vectors and tenants.
- `vector_files.h`: reading `.fvecs`, `.bvecs`, `.ivecs` and `.fbin` files, and writing `.fvecs`
  and `.ivecs` (`.fbin`: `write_vectors_file` in `disk_index.h`).
- `Collection::rebuild()`: builds every graph of a collection again, and compacts its text and
  sparse sides, while searches and changes continue.
- An HTTP server for collections, in the library (`server.h`) and as `hnsw-lite serve`: a single
  program without dependencies. Every collection operation as JSON, durable, with keys (and one
  that can only read), Prometheus metrics, a request log and a description of itself in
  OpenAPI 3.1. It listens on this machine only unless a key is set, refuses pages of other
  sites, and one slow client does not hold up another. See `docs/server.md`.
- Python: vector stores for LangChain (`hnsw_lite_lib.langchain`) and LlamaIndex
  (`hnsw_lite_lib.llama_index`), durable, with hybrid search, filters, tenants and variety.
- Python: everything above, too: `MultiVectorIndex`, `maxsim`, named vectors, tenants,
  `save_mapped`/`open_mmap`, `target_recall` and `tune_ef`, `colocate_links`, `Collection.rebuild`,
  `Metrics` and `EventLog`, `Server`, `bits_from_bytes`, files of vectors, and dict filters with
  operators (`{"year": {"$gte": 2020}}`, `$or`, `$not`, `$exists`, ...). Index searches take
  `timeout`, and those of `FlatIndex` `probes`.

### Performance

- **Faster searches, builds, loads and saves.** Vectors are fetched ahead during searches, visited marks take one bit per vector in large indexes, candidates sit in a heap written for them, filtered searches test lists of matches kept as bits, codes-only builds and loads are faster, files are written in one pass, and checksums use the CPU's carry-less multiplication where it has it.
- **`add_batch` applies links on several threads,** and gives the same graph for every thread count above one.

### Fixed

- **`Collection` could corrupt memory on Windows when built with MinGW.** With changes, reads and searches running at once from several threads, two writers could hold a collection's lock together, corrupting its bookkeeping and then the heap. The cause is MinGW's `std::shared_mutex`; collections now use a lock of their own (`SharedMutex`). If you build with MinGW and use a `Collection` from several threads, upgrade. The API and the file format are unchanged.
- **Adding vectors past 262,144 could write past the end of a visited list** (one byte, or up to 256 in a batch; most likely just after loading). Introduced with the smaller visited lists while this release was made, so in no release.
- **A collection's changes could wait forever behind searches.** Under searches overlapping without a pause, `add()`, `upsert()` and the like never got their turn. The collection's lock is now fair both ways: a waiting change goes before the searches that come after it, and the searches waiting for a change go before the next one.
- **A reloaded collection no longer forgets its codec's maintenance.** After `load()`, or `open()` of an existing directory, `options().hnsw` held default values, so `maintain()` never checked the codec for drift. The graph's settings now come back with it.
- **Python: lists of IDs on both sides of 2^63 were refused** as "not integers" (NumPy makes floats
  of them). The IDs of string keys are such numbers, so `facets(ids=...)` often failed with them.
- **Python: an integer beyond 64 bits in metadata or a filter** raised `RuntimeError` with a message
  about C++ types; it is now a `ValueError` that says so.
- **A damaged collection or sparse index is refused with `FormatError`, always.** Stored metadata fields without a name, or two of one name, threw `std::invalid_argument`.
- **Collections whose vectors take more than 4 GB can be saved.** `save()` and checkpoints threw `std::length_error`. Smaller collections are written exactly as before.
- **A damaged log could silently lose acknowledged changes.** If a log record's length was damaged so that it pointed past the end of the file, recovery took it for a write cut short by a crash and deleted it with every record after it. It is now refused with `FormatError`, and nothing is cut off. The file format is unchanged.
- **A durable directory whose creation was refused or interrupted could not be opened again** ("no snapshot in ... can be read"), for example after a first `open_durable()` with invalid settings. `DURABLE` is now written last, so the next attempt starts again. A directory left this way by an earlier version holds nothing but `DURABLE` and `LOCK`: delete it.
- **`checkpoint()` could return without healing a failed log,** if the log failed on its first change after a checkpoint or creation; every later change was still refused. New: `WalWriter::restart()`.

### Internal

- The nightly emulated Haswell suite runs in four shards, so a slow machine no longer exceeds its time limit.
- The stress benchmark checks recall at `ef` 256, and the race tests name each test before it runs, so a crash identifies it.

## 0.4.0 (2026-11-03)

The first release on PyPI, as [hnsw-lite-lib](https://pypi.org/project/hnsw-lite-lib/). Highlights of the latest work in it:

- Searches no longer wait for a whole `add_batch`, or for a collection's `add` and `upsert`: links are decided alongside searches, and a batch becomes visible all at once.
- An installable CMake package (`find_package(hnsw_lite)`), a vcpkg port and a Conan 2 recipe.
- Group-by, recommendations, geo filters and text analysis for BM25.
- Inner-product graphs stay connected when vector lengths vary widely.
- Fixed a data race between a collection's checkpoint and reading its maintenance status.

Everything the library does is described in the [README](README.md).
