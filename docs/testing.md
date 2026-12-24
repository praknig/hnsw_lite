# Testing and continuous integration

How hnsw-lite is tested: the test suite and its runner, code coverage, the CI pipeline, and the bugs testing has found.


The Python package has its own pytest suite in `python/tests` (51 tests: conversions of every NumPy dtype and layout, ID checks, metadata types, every filter, both indexes against brute force, saving, loading, durability, parallel searches from Python threads, collections, pandas loading and results, scans and facets, group-by, recommendations and reranking, Arrow and Parquet round trips, the importers (with hnswlib files damaged at every byte), and the hnswlib-compatible module, whose differential tests run the same code against hnswlib itself when it is installed). CI builds the package and runs it on Linux and Windows (the `python` job) and macOS (steps of the macOS build job), with Python 3.9 and 3.13: `pip install ".[test]"` and `python -m pytest`. The `Wheels` workflow builds all 25 wheels (Linux x86-64 and ARM64, macOS Intel and Apple Silicon, Windows; CPython 3.9 to 3.13) with cibuildwheel and runs the same suite against each one installed in a clean environment, on pull requests touching the library or the package.

## Fuzzing

`bash .github/scripts/fuzz.sh [seconds]` fuzzes every file loader, the JSON operations and the HTTP parser with libFuzzer, AddressSanitizer and UBSan (needs clang): HNSW and Flat indexes, sparse indexes, collections, log segments, disk indexes, multivector indexes, JSON and HTTP requests (`fuzz/fuzz_load.cpp`), starting from valid files of each kind (`fuzz/make_seeds.cpp`). A request must be read the same whole or byte by byte. A loaded input must also work: it is searched, saved, loaded again and saved again, and the two saves must be identical. Fuzzing builds skip checksum comparisons (`FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION`, so `persist::kVerifyChecksums` is false), letting mutated inputs reach the validation behind them; every other build verifies them. Crashing inputs are kept in `fuzz-out/artifacts/` (or under `FUZZ_OUT`); reproduce one with `fuzz-out/fuzz<N> <file>`. CI's `fuzz` job runs each loader for a minute on every code change; the audit that introduced it ran about 1.8 million inputs.
## Testing

### The comprehensive suite

`tests/comprehensive/` holds **every test scenario in one program, `test_comprehensive`: 1,125 individually named tests** in 64 groups, one source file per group (so they compile in parallel, and changing one rebuilds in seconds), with a built-in runner. It needs no external test framework.

| Group | Tests | What it covers |
|---|---|---|
| `layer1` | 59 | `round_up`; AlignedBlock (alignment, fill, size rounding, moves); Arena (every alignment, exact fill, oversized requests, 100 arrays staying intact); VectorStore (strides, padding, stable addresses, block size limit, 10,000 vectors, special float values); IdMap (extreme IDs, unknown IDs, removed IDs staying taken); GraphStorage (capacities, level limits, `set_links` at, below and above capacity); Storage (staying in sync after every kind of rejected insert); IdMap's pending slots (a batch's: invisible, never free, mapped on publication) |
| `layer2` | 31 | Dispatch consistency; every kernel on every supported CPU version: double-precision reference at 9 lengths, known values, length 0, zero vectors, overflow, NaN propagation, exact symmetry, unaligned input, padding, 8,192 dimensions, exact identities (`cos = 1 + ip`, L2 scaling by 4), versions agreeing; `normalize` on tiny, huge, zero, negative and empty vectors |
| `helpers` | 31 | Candidate ordering; TopK (ties, k = 0, 1 and 2⁶⁴−1, infinity, reuse, matching a full sort of 10,000 candidates); PreparedVector (NaN and ±∞ rejected while keeping old contents, padding after reuse, tiny and extreme values); VisitedList (growth, epoch wrap-around, 1,000 resets); VisitedListPool (reuse, return after exceptions, 8 threads) |
| `flat` | 24 | Exact match with a reference for all metrics and k up to 500; ties ordered by insertion; empty index, k = 0, k > size, huge k; wrong dimension, NaN, ∞ and duplicates rejected; removal; inner-product order; cosine with zero vectors; extreme IDs; 1,536 dimensions; 5,000 vectors |
| `hnsw` | 49 | inner-product graphs stay connected (degree, recall, filtered graph search); `SearchOptions::among` exact for every metric; insertions decided under the shared lock equal to those under the write lock, byte for byte after every change. Parameter and input validation; rejected inserts leaving the later graph bit-identical; 1 to 10 vectors matching Flat exactly; k and ef limits; results sorted, unique and live; distances equal to Flat's; determinism; graph validity and recall for every metric; recall at k = 1, 10 and 50; level distribution; `M = 2`, `ef_construction = 1`, `M = 64`, other seeds; identical vectors; removing the entry point, a quarter, all but one, and everything; new nodes never linking to removed ones; a two-step insertion's plan used only where it holds (stale, another ID's, another index's); among stopped by a deadline or cancel flag |
| `robustness` | 20 | **Numeric extremes:** inner-product overflow (+∞ plus −∞ = NaN) sorting last instead of breaking the order, L2 overflow, huge values with cosine, denormals, −0 versus 0. **Out of memory:** every allocation in an `IdMap`, `VectorStore`, `GraphStorage` and `Storage` insert, a Flat add and search, and an HNSW first insert, insert and search is made to fail in turn, checking after each failure that nothing is corrupted and the object still works |
| `deletion` | 61 | Compaction in parallel batches identical whatever the thread count (`d67`). Scenarios D1 to D66 from the [test plan](core-capabilities-test-plan.md), each test named after its scenario ID, plus 8 tests added by the coverage audit. Layer 1 building blocks (release, bind, overwrite, move, node reset); Flat swap-with-last removal checked against a `std::map` reference over 10,000 random operations; HNSW slot reuse at higher and lower levels, graph repair, entry-point reassignment, removing everything, 20-cycle churn for every metric, removing a whole cluster; `compact()`; statistics; out-of-memory sweeps for every new operation |
| `metadata` | 33 | MD scenarios: every type round-trips; strict and dynamic schemas; type errors; extreme values (64-bit limits, 1 MB strings, UTF-8, 1,000 tags); `set_metadata` and `unset`; metadata following slots through swap-with-last, reuse and `compact()`; 3,000 random operations against a reference; out-of-memory sweeps, including no field left behind by a failed insert; repeats removed in order and detected, short lists and long ones, and a document of 40 tags through writing, reading, saving and loading (`md61`) |
| `filter` | 39 | FL scenarios: every condition, and 1,000 random nested filters, checked against an independent reference evaluator; missing-field and exact integer/float rules; type errors; Flat exact against brute force; HNSW never violating a filter across 1,000 random filters, recall at 50% to 5% selectivity, matches clustered or scattered, entry point failing the filter; predicates alone, combined, throwing, and called from 8 threads; geo filters against an independently written haversine and box reference, with the poles, the antimeridian, zero and planet-wide radii, integer fields, missing and out-of-range coordinates, filtered searches and every refusal (`fl70`); columnar evaluation (a node at a time over its column) equal to row-by-row evaluation on every row for every node kind, nested and/or/not, missing fields and rows beyond the columns (`fl71`); geo edges (a longitude out of range alone, an empty or non-numeric longitude field, stored coordinates beyond each limit) and an exhaustive filtered scan under a passed deadline (`fl72`, `fl73`) |
| `planner` | 22 | Filters whose matches lie away from the query (`pl22`). PL scenarios: sampled selectivity accuracy; exact payload counts; each threshold and its inclusive boundary; per-query overrides; forced strategies; exact strategy equal to Flat; tiny, empty and all-removed indexes; determinism; consistent statistics; invalid settings; recall at 1% to 100% selectivity; the exact fallback: a filter correlated with the clusters falls back, with exactly the exact search's results; off at 0, never for a forced strategy, invalid factors refused (`pl20`) |
| `payload` | 7 | PI scenarios: counts exact after 2,000 random operations; identical results with or without the index; backfill equal to incremental; unsupported types rejected; out of memory; kept by `compact()`; bulk removals rebuild posting lists in one pass: after batches around the 32-row threshold, remove_where, a large batch and reuse of freed rows, scans through the lists equal brute force for keyword, boolean and tag indexes in flat and HNSW indexes and collections (`pi07`) |
| `batch` | 16 | BT scenarios: identical to single searches for every metric and thread count; tile boundaries; invalid input rejected before any work; filters and predicates; 10,000 queries; the thread pool under failures, stress and concurrent callers |
| `range` | 16 | RG scenarios: Flat exact for every metric; squared L2 radius; radius 0, negative, infinite and NaN; optional cap; HNSW recall by radius; crossing outside vectors; filters; removed vectors; forced exact equal to Flat |
| `search_e2e` | 6 | IX scenarios: a 4,000-step lifecycle with filters and `compact()`; batches during churn; 8 threads; every metric with every feature; reproducibility; 20,000 vectors with random filters |
| `update` | 32 | Scenarios U1 to U20 from the [test plan](core-capabilities-test-plan.md), each named after its ID: Flat and HNSW `update` and `upsert`, unknown IDs, invalid input, the entry point, every vector updated, one ID updated 1,000 times, small and large moves, copies of other vectors, a one-vector index, every metric, reproducibility, and an out-of-memory sweep proving the old vector survives every failure. Plus U21 to U27: metadata kept or replaced, invalid metadata, the new ID-map operations, updates without graph repair, 5,000 mixed operations against a reference, and five edge cases: a zero vector with cosine, `upsert` with an invalid vector for a new ID, `compact()` after many updates, the dictionary cleanup during an update, and an updated vector never left without links |
| `hardening` | 14 | Edge cases E1 to E13 of the [hardening and performance plan](hardening-and-performance-plan.md): random levels identical on every platform, nested batches from predicates, changes during a search refused, cosine distances never negative, the `M` limit, extreme IDs, vectors taken from the index itself, dimension 0, thousands of fields and filter tags, throwing predicates in threaded batches, subnormal values, the deepest filter on pool threads, and the change detection released on every path |
| `persistence` | 36 | Scenarios P1 to P42 from the [test plan](core-capabilities-test-plan.md), each named after its ID: round trips for every metric and index state (empty, one vector, removals, updates, compaction, extreme IDs, several dimensions), settings preserved, continuing after a load building the identical graph, deterministic bytes, safe overwriting, a file truncated at every byte and a bit flipped in every byte, wrong headers and kinds, extra bytes, inflated counts, invalid content behind valid checksums, unusable paths, out-of-memory sweeps of loading and saving, golden files reproduced byte for byte, and a 100,000-vector round trip. Plus P50 to P57: metadata, every search feature after loading, changes continuing identically, saving during a search, unseekable streams, metadata damage, failing streams and every validation rule; CRC-32 eight bytes at a time equal to one byte at a time for every length to 300 at every alignment, chained or not, and its standard check value (`p58`) |
| `add_batch` | 20 | Scenarios B1 to B19: 1 to 8 threads giving graphs as good as one-by-one adds; one thread byte-identical to one-by-one adds (every metric, with and without metadata, into removed slots, into an index with every vector removed); duplicate IDs, NaN, infinity, wrong sizes, invalid or inconsistently typed metadata changing nothing; empty batches; reused slots; entry point and top level with many high-level vectors racing; searches seeing all of a batch or none; refusal inside a search; out of memory at every point, on 1 and 4 threads, into a filled and an empty index, with and without graph repair (no batch vector remains, earlier vectors intact and searchable); payload counts; save and load; later changes; re-added IDs; Flat restored exactly; batches mixed with single adds; 8 threads with every metric; B20: linked alongside searches, the same index as the former all-exclusive path byte for byte (one thread), and whatever the number of threads |
| `bulk` | 16 | Scenarios W1 to W16 for `remove_where`, `set_metadata_where` and `count_where`, on HNSW and Flat: exactly the matching vectors removed or changed (checked against expected matches computed independently for eight kinds of filter); no match changing nothing; everything matching; unknown fields under strict and dynamic schemas; removing 30% (including the entry point, and with graph repair off) with the graph healthy and the IDs reusable; payload counts; only the given fields changed; invalid changes rejected even when nothing matches; changing the filtered field itself; out of memory at every point (removal completes, metadata changes all or nothing: confirmed to fail against an in-place version); refusal inside a search; searches seeing all of a change or none; save and load; later changes; Flat moving metadata with vectors |
| `records` | 17 | Scenarios R1 to R17 for `get_vector`, `get` and `scan`: vectors read back bit for bit for every metric (cosine originals included); paging through everything with several page sizes, each ID once and ascending; filtered paging for eight kinds of filter; edge cases (empty, exact fit, limit 0, cursors beyond the end or on removed IDs, extreme IDs); records without vectors or metadata; changes between pages; paging while another thread changes the index; unknown filter fields; out of memory; reads inside a search; save and load; version 1 cosine files; originals following every path (confirmed to catch a missing move and a compaction from normalized vectors); damaged cosine files |
| `control` | 25 | `remove_batch` (K1 to K6): exactly the listed IDs, unknown and repeated IDs, empty lists, everything, out of memory, refusal inside a search. `search_by_id` (S1 to S6): the same as searching with the stored vector (every metric), including or excluding the record, filters and predicates, unknown IDs, the largest k, duplicates of the record, atomic while another thread updates it. Deadlines, cancellation and progress (T1 to T13): searches of every kind stop early with valid results (checked by work done, not timing), a cancel from another thread, no change without a deadline, a nested search's own deadline; `add_batch`, `compact` and `save` cancelled at the start, middle and end, by flag, deadline or a throwing progress callback, always undone; progress in order; cancelling 8 linking threads |
| `codec` | 23 | Phase Q0: k-means finding separated clusters; bit-identical results across runs and thread counts; a fixed answer every platform must reproduce; k equal to the number of points, k of 1, identical points, duplicates with many centroids; invalid input; out of memory. SQ8: round-trip error at most half a level; constant dimensions stored exactly and values outside the range clamped; distances matching the decoded vectors for every metric; ranking close to full precision; fixed-answer codes (expected values computed independently with NumPy float32); misuse rejected; restoring a trained range; the codec factory. The SIMD code kernels: every instruction set the CPU supports against plain C++, at every length from 0 to 130 and unaligned addresses, and the binary bit order one bit at a time (a reversed order was shown to be caught); the integer SQ8 kernel exact against plain C++ on every instruction set and length, at the saturation extremes (`q0_17`); SQ8 inner-product and cosine distances within their proven error bound (`q0_09`); RaBitQ: the estimator's error falling with dimension, deterministic codes, state round trips and refusals, the zero residual, recall against the binary codec at equal bits, every index path with codes kept byte for byte through compaction and rebuild, saving and loading (`q0_18` to `q0_21`) |
| `sq8` | 12 | Phase Q1: untrained means full precision (identical results); automatic training at the threshold (single adds and batches) and explicit training (with its errors); recall for every metric with and without re-ranking, HNSW and Flat; codes following every path (removals, reuse, updates, upserts, batches, a cancelled batch, compaction); saving and loading byte for byte, trained or not; every truncation and flipped bit of SQ8 files, and seven invalid values behind valid checksums (each confirmed to be rejected by its own rule); batch, filtered and exact searches with codes, range searches at full precision; out of memory in training and adding; searching while another thread trains; older files without a codec; invalid settings |
| `matryoshka` | 11 | Phase Q2: identical results (IDs and distances) to an ordinary index of the first N values, for every metric, HNSW and Flat (confirmed to fail if the wrong dimensions are kept); vectors read back in full by `get_vector`, `get`, `scan` and `search_by_id`; inputs checked in full (wrong sizes, NaN in the part cut off); settings (the full dimension means off, a larger truncation is rejected, a single dimension works); with SQ8; saving and loading byte for byte; every slot path keeping full vectors; every truncation and flipped bit of a file, and a truncation larger than the dimension; batch and range searches; truncation without a codec; out of memory |
| `lean` | 15 | Cosine originals kept exactly, as float16 or not at all: identical searches, every change, files, logs, out of memory (`or01` to `or06`). Resident memory of unused storage (Linux: 100 vectors in an HNSW and a flat index take about 1 MB, or about 7 MB where transparent huge pages are set to `always`, as on GitHub's runners, since each block's first write then brings in a 2 MB page; filled blocks took 25 MB, and the test fails above 12 MB); `keep_full_vectors = false`: truncating indexes give identical results to keeping full vectors and return the stored first N values (every metric, HNSW and Flat); cosine indexes return normalized vectors; every slot path, with `search_by_id` and `compact` rebuilding inputs from stored vectors; saving and loading byte for byte, with smaller files; damaged files and an invalid flag; a flipped flag detected; with SQ8; the default keeps everything |
| `review` | 4 | A review of phases Q0 to Q2 and `keep_full_vectors`: a range search inside a coded search's predicate (checked on every call); a huge `rerank_factor`; a **model-based test**: 24 random configurations (metric, dimension, truncation, SQ8 trained automatically or explicitly, re-ranking, keeping full vectors), 300 random operations each (adds with duplicate and very large vectors, removals, updates, upserts, batches including refused ones, `remove_batch`, `compact`, training, `search_by_id`, saving and reloading), every one followed by a full check against a simple model (sizes, every vector read back, exact HNSW against Flat up to the order of ties, codes, byte-identical saving); and compaction never changing stored vectors |
| `codes_only` | 8 | SQ8 keeping only codes: floats kept until training and dropped after it, with recall for every metric (HNSW and Flat) and vectors read back within half a step; every slot path (removals, reuse, updates, upserts, batches, a cancelled batch, `compact`) and every kind of search from codes; saving and loading byte for byte, with a much smaller file; training again refused; every truncation and flipped bit of a file, and three inconsistent files behind valid checksums (each confirmed rejected by its own rule); searching while another thread trains and drops the floats; out of memory (training all or nothing, floats kept on failure); with truncation and cosine |
| `binary` | 12 | Phase Q3: code sizes and bit order; a fixed answer every CPU must reproduce (expected values computed independently with NumPy float32); distances matching decoded vectors for every metric; decode then encode exact (constant dimensions included); misuse rejected; recall with and without re-ranking, by `rerank_factor` and `ef`, and with codes only; every slot path, keeping full vectors or not; saving and loading byte for byte; every truncation and flipped bit of a file, and a negative spread; with truncation; training final with codes only; out of memory. A golden file with binary codes (`golden_hnsw_binary_v3.bin`) must be reproduced on every platform |
| `pq` | 12 | Phase Q4: parts and code sizes (uneven parts, too many parts refused); fewer training vectors than centroids stored exactly; distances matching decoded vectors for every metric; decode then encode exact with duplicate centroids; misuse rejected (invalid states, codes naming missing centroids); recall by re-ranking budget and with codes only; every slot path, keeping full vectors or not; saving and loading byte for byte (uneven parts, untrained); every truncation and flipped bit of a file, too many parts and a missing centroid behind valid checksums; with truncation; training final with codes only; out of memory. A golden file with PQ codes (`golden_hnsw_pq_v3.bin`) must be reproduced on every platform |
| `ivf` | 12 | Phase Q5: untrained scans everything (identical results); automatic and explicit training, its errors, and training again; probing every list exactly the exact results (every metric); recall rising with probes; every slot path keeping every vector in its nearest list (swap with last, updates moving lists, upserts, batches, a cancelled batch, `remove_where`, `compact`); IVF-PQ, re-ranked and codes only; selective filters and predicates still returning k results, deadlines; batch searches, and exact range searches; saving and loading byte for byte; every truncation and flipped bit of a file, and seven invalid `IVFL` contents; searching while another thread trains the lists; out of memory. A golden file with a trained inverted file (`golden_flat_ivf_v3.bin`); the model-based test also draws Flat indexes with an inverted file |
| `edges` | 12 | A review of edge cases across the SIMD kernels, PQ and IVF: one list (an exact scan), probes beyond the number of lists, k = 0; lists emptied and refilled; a filter nothing matches; identical vectors only; IVF with truncation, cosine zero vectors, `remove_batch`, `set_metadata_where`, and adding after loading; PQ with one dimension per part and trained on a single vector; all three codecs trained on values spanning more than the float range (automatic training included; shown to fail with the old float arithmetic); kernel remainders; SQ8 fixed answers unchanged; branches found untested by coverage (codec misuse, `list_of`, a trained codec section too short for its last field, trained lists with none configured) |
| `vamana` | 10 | Phase Q6a: recall of the graph searched in memory (L2, cosine); structure (degrees at most R, no self loops or repeated edges, every node reachable from the medoid); alpha 1.0 against 1.2 (recorded); determinism; one and two vectors, fewer vectors than R, identical vectors, one dimension; invalid input; search parameters; cosine normalization; a large group of identical vectors among distinct ones |
| `disk` | 44 | Phases Q6b to Q6d: every node read back equal to the graph built in memory; three block layouts; damaged files (header, sizes behind a valid checksum, truncation, trailing data, every section, a damaged node block met when read); invalid input; replacing a file only when complete; metadata and schemas; concurrent reads; recall against reads and rounds; exact distances; invalid searches; deadlines; concurrent searches; damage met during a search; alpha against reads; filtered searches (graph, direct, widening until k are found, shown to fail without widening), predicates, records, `search_by_id`, batches, concurrent filtered searches; files inconsistent behind valid checksums, each rejected by its own check; concurrent reads (identical results and statistics for every thread count and beam width; the overlap measured with simulated latency; an error during concurrent reads, then destroying the index; many searches sharing the readers); building from files (byte-identical to `build` when it fits; partitioned builds with every vector reachable and recall checked against an exact index; IDs, metadata and cosine; invalid files and settings, leaving an existing index and no temporary files; vectors files; the budget held with 3 replicas); an index file replaced and deleted while open; half-precision vectors (float16, bfloat16): the same graph, every vector rounded exactly once, smaller files, recall unchanged, half the blocks read at 1536 dimensions; the float16 range refused for L2 only; every inconsistent version and format refused behind a valid checksum; the large-file build path |
| `health` | 17 | Upkeep step 1: health reports. A fresh index (levels against their expected sizes, recall); reachability agreeing with an independent walk where nodes are unreachable; churn counted exactly on every change path (and not for unknown IDs, inserts or loading); degradation after removing 80% with and without neighbor repair; empty and codes-only indexes; recall following the search beam; reports during searches and changes; removing every upper-level node; Flat storage and churn; IVF balance and drift, SQ8 drift (clipping) and PQ drift against retrained samples; options and probes; the disk index (reachability agreeing with an independent walk, one pass of reads), and its identical-vector case staying reachable |
| `upkeep` | 12 | Upkeep step 2: update churn on a small index over 200 random orders (none left with unreachable vectors after upkeep) and on a larger one (recall restored, counters reset); consolidation of links to removed vectors; budgets making it incremental; deadlines and cancellation stopping it cleanly; codes-only and empty indexes; automatic compaction (threshold, updates, validation, not saved); searches between budgeted calls |
| `rebuild` | 13 | Upkeep step 3: a quiet rebuild equals a compact; retraining a drifted codec (and keeping it when asked); changes made during a rebuild (adds, removals, updates, metadata, filters, batches) kept exactly, against the same changes applied to a copy; searches and a writer running through three rebuilds; cancellation and running out of memory at every allocation leaving the index byte for byte as it was; one rebuild at a time; codes-only indexes; flat indexes retraining drifted IVF lists and codecs, catching up changed rows, and exact with every list probed |
| `wal` | 22 | Durability D1 and D2: log segments round trip; a torn write at every byte (recovered, then appended to); torn last records against corruption in every field; a failing disk at every byte of an append; writers that cannot recover; damaged and foreign headers; sequence gaps; every operation encoded exactly (every truncation rejected); every write path, random operations and concurrent writers replayed to identical bytes; failed operations aborted (out of memory at every point); a failing log refusing the change; replay mismatches; flat indexes; concurrent writers with rebuilds; every bit of every record's length damaged, refused with nothing cut off; a torn record full of plausible sequence numbers; restarting an empty segment on a failing disk |
| `durable` | 24 | Durability D3 and D4: reopening recovers everything; a crash after any operation (copies compared byte for byte); a torn last write at every byte; damage that is not a crash refused (each check shown necessary); falling back to an older snapshot; pruning; one writer and matching settings; crashes while creating or checkpointing; a checkpoint healing a failed log; flat indexes with concurrent checkpoints; the three modes (flushes counted); a failing sync; an operation unfinished at a crash; real process kills (SIGKILL) in every mode, every acknowledged change recovered; a durable sparse index: every logged write recovered from crash copies, an operation unfinished at a crash, a torn last record at every byte, every durability mode, its log record's refusals and foreign records; `identify()` on every kind of file and directory, and on damaged, short, unknown and snapshot-less ones; a damaged length refused, never losing later changes; a refused or interrupted creation retried; a log that failed while empty healed by a checkpoint |
| `sparse` | 24 | Block-Max WAND giving the same documents and scores bit for bit as reading everything, and reading less; its edges; out of memory (`sp40` to `sp43`); changed files behind right checksums (`sp44`). `SearchOptions::among` scoring bit for bit as the posting lists. Sparse search identical to a brute-force reference (same float order: IDs and scores); input rules; 6,000 random changes against a model (results, document frequencies, compaction); filters and predicates; save and load (every truncation and damage rejected, deterministic bytes, wrong index kinds); BM25 against the formula computed directly; RRF and weighted fusion by hand; hybrid search with HNSW and Flat (a keyword-only match found, filters on both sides); deadlines and statistics; concurrent searches and changes; out of memory at every allocation of an add or upsert changes nothing; dead slots from empty-document updates compacted; a search nested in a predicate; `k = 0` and non-finite fusion options; search against a brute-force reference, bit for bit, with weights of both signs, ties, filters, predicates, every k, after removals and compaction (`sp14`); text analysis: the stemmer equal to Snowball's output on its whole English vocabulary (42,649 words, `tests/data/porter2_english.tsv`), Unicode tokens across scripts, punctuation, emoji and invalid UTF-8, stop words, stems in collections, the settings saved compatibly and damaged settings refused, and reopening with other analysis refused (`sp15`); Unicode tokens rule by rule: every character range at its edges, every lowercasing rule, four-byte letters and thirteen kinds of invalid UTF-8 (`sp16`, which found U+0130 lowercased to the dotless i); stems for rare paths with expected values from Snowball's own stemmer, and apostrophes at word edges (`sp17`); among with a filter and a predicate |
| `collection` | 28 | group-by filling scattered groups exactly. Each side's own ranking, and RRF over two and three lists computed by hand; documents with some parts, parts removed by a new version, one-side collections; invalid input of every kind changes nothing; filters, predicates and metadata changes across sides; save and load (bytes identical, free slots reused alike, damage rejected); a crash after any change, recovered byte for byte; reopening rules, an unfinished operation, a torn record; calls from inside a search (reads allowed, changes refused); out of memory at every allocation of three kinds of change; concurrent changes, searches and checkpoints; BM25 settings; every combination of sides through every operation; files with valid checksums but invalid content; group-by equal to grouping the full ranking by hand for every field type and size, documents without the field, filters, the candidate cap, refusals, the vector side's invariants (`co19`); recommendations equal to a search from the independently computed query, both metrics, with and without filters; the examples excluded; every refusal, including expired documents; examples near float's limit (`co20`); group-by with a deadline already passed (a well-formed partial answer), with expired documents (two groups of only expired documents absent entirely) and with string keys (`co21`); edges found by measuring coverage: each analysis setting alone saved and reopened, damaged runtime settings, settings blocks out of order, group-by on an empty collection and under a passed deadline, a zero vector as a cosine example (`co22`, `co23`); documents' links decided alongside searches giving the same collection, byte for byte; groups filled by integer and boolean fields |
| `maintenance` | 8 | Manual rounds doing only what is due (nothing, a health check, upkeep), counters reset after; checkpoints by records, bytes and age, then recovery from the snapshot alone; a drifted codec rebuilt (its error from 0.975 to 5e-7), and one that did not drift left alone; budgets and node limits, continued round after round to the end; the background thread (rounds, an error recorded and recovered from, switched off and on, stopped on close; in memory, upkeep only); invalid policies and calls from inside a search; background maintenance during changes and searches; mt08: status and maintain() read the log while checkpoints replace its writer |
| `presets` | 3 | Each preset's settings below and above a million vectors; recall@10 and size measured against exact search (balanced 0.982, high recall 1.000, low memory 0.933 at a quarter of the size); the default search beam, identical to passing it, and taken from the caller when reopening |
| `acorn` | 6 | The planner choosing exact scans, ACORN and the plain graph by selectivity, and settings that turn it off or change its beam; recall and distance computations against the plain graph search for matches spread evenly and clustered (42 times fewer at 5% spread, recall 1.000; recall at least 0.98 clustered), which fails without looking through rejected neighbors (recall 0.935); every result matching filter and predicate, sorted, unique and live after removals; the fallback when fewer than k match; compression with and without full vectors; deadlines, batches and search by ID; collections, whose filters reach HNSW as predicates |
| `reorder` | 7 | Identical results after reordering (unfiltered, filtered, range, by id) and reordering twice changing nothing; every vector, metadata value and code kept and removed slots dropped; codes-only indexes; cancellation and every out-of-memory point leaving the index untouched; durable replay; locality measured (neighbors stored within 128 positions: 8% to 17%) |
| `scoring` | 8 | Dates: ISO 8601 forms, offsets, leap days, before 1970, round trips, 15 invalid inputs; each modifier's arithmetic exactly (exponential and linear decay at one and two half-lives, the future, floors, missing fields, keywords as missing, clamped multipliers, booleans, bonuses with and without a match, the combined formula, pool sizes); every invalid setting, at search time too; boosts promoting a result from outside the top k on HNSW, flat, sparse, hybrid and collection searches, empty modifiers changing nothing |
| `features` | 8 | Expiry: past, future and absent expiry times, hidden at once from searches, counts, get and contains, freed by remove_expired() and maintenance, default lifetimes, strict schemas, reserved names refused, durable recovery keeping expiry times; string keys: keyed add, upsert, get, contains and remove, keys on hits, duplicates refused, a numeric document never mistaken for a key's, durable reopen; MMR diversity on HNSW, flat and collection searches (one group plain, three or more diversified, 1.0 keeping the ranking), invalid values, sparse and text-only refusals |
| `half` | 6 | Half precision: float16 and bfloat16 conversions at every edge (ties, subnormals, the 65504 boundary, saturation, every finite float16 round trip); kernels and exact decoding on every instruction set the CPU has, against the scalar ones; the codec on three metrics; graph recall@10 within 0.005 of float32, and exact scans at least 0.995 (float16) or 0.99 (bfloat16, about 2.4 digits: near-ties can swap); every path (filters, batches, updates, compaction, reordering, rebuilds, IVF, save and load, durable recovery, collections); refusals before any change and damaged files |
| `facets` | 14 | Faceted search: values and counts on every field type (HNSW, flat, collections) against brute force; the indexed fast path equal to counting, through churn; filters and top hits; range buckets and distinct counts; refusals before counting; expired documents never counted; posting lists equal to scanning under heavy churn on all three types (inserts, metadata changes, `set_metadata_where`, removals, moved rows, dictionary compaction, save and load); out-of-memory sweeps on writes and updates; selective searches visiting only matching rows; edges (empty indexes, a tag field holding no tags, negative and extreme integers in ranges, an unknown field with ranges, a boolean holding one value, expiry with a filter, removed and repeated IDs) |
| `stress` | 12 | Limits and long-run memory: a filter chained 200,000 times stops cleanly at the depth limit; a balanced 4,096-condition filter; the string dictionary bounded under 100,000 inserts of unique strings; dictionary compaction keeping filters and payload counts correct; thread counts capped; upper-level link blocks recycled over 30,000 churn steps; `compact()` releasing visited lists; unsigned values beyond `int64` rejected; a 10,000-value `in()` list; 60,000 mixed operations with bounded slots, dictionary and link memory; out-of-memory sweeps of dictionary compaction and block recycling |
| `concurrency` | 27 | A collection's changes getting their turn under searches that overlap without a pause. Up to 8 threads searching HNSW and Flat at once, every answer matching the single-threaded one; plus scenarios C1 to C20 for the index lock: searches during adds, updates, saves and compaction (results always sorted, unique, finite, and every saved snapshot valid), several writers, the same ID added or removed by two threads (exactly one wins), atomic `upsert`, metadata and planner changes during filtered searches, predicates searching their own and other indexes while writers queue (no deadlock), changes from predicates refused on every thread, writers not starved, exceptions (including a predicate's own, on batch worker threads) and running out of memory releasing the lock, the nesting limit, accessors and saves during compaction, and simultaneous saves to one file (each complete, no temporary files left). Tests that could deadlock run under a watchdog that fails the run instead of hanging it; the lock's change of several steps (searches run, other changes wait without holding them back, settled reads wait); c21: searches during batches see none of a batch or all of it, a cancelled one never |
| `e2e` | 6 | Add, remove and re-add lifecycles for every metric; 6,000 vectors at 48 dimensions; 5,000 random adds, removes and searches checked against Flat after every step; all metrics on the same data |
| `metrics` | 16 | L1 and Hamming: every kernel against a double-precision reference, bits packed and unpacked, exact and graph searches, every operation, codecs with L1, refused values, damaged files, durable recovery, collections |
| `mapped` | 14 | Files used in place: the same results as in memory (HNSW, flat, IVF, codecs, metadata), read-only, opening time independent of size, **every damaged byte found**, hostile content behind right checksums, a file replaced while open, 8 threads, cancellation and out of memory, loading without checksums |
| `layout` | 6 | Links kept beside vectors: byte-identical files, changing over while in use, durability, out of memory |
| `small_codes` | 11 | RaBitQ of 2 and 4 bits and PQ4: kernels identical on every instruction set, codes against the best possible, extreme vectors, 32-code blocks in step with the codes through every change, recall, impossible codes refused, out of memory |
| `tuning` | 7 | `target_recall`: reached on queries not seen, measured again after growing, every kind of index and search, edges, many threads asking at once |
| `multivector` | 12 | MaxSim against its definition; search against comparing everything; random changes against a model; every codec; damaged files; out of memory; searches during changes |
| `named` | 9 | Named vectors: each field equal to an index of its own; fusion computed by hand; refusals changing nothing; crash recovery; maintenance and rebuilding of every graph; files without them unchanged byte for byte; damaged files; out of memory |
| `tenants` | 12 | Each tenant equal to a collection of its own under random operations; nothing of another's ever seen, through any operation; every call without a tenant refused; clearing; expiry, maintenance and codecs; tenants coming and going during searches; damaged files, and contradictory ones behind right checksums; reopening with other settings; out of memory |
| `observe` | 12 | Every search and change of every index reported exactly once; the Prometheus and OTLP formats; sampled recall; failures and observers that throw; many threads; out of memory |
| `json` | 10 | The JSON reader (each kind of malformed input, limits, UTF-8, numbers) and writer; filters, settings, documents, searches and tenants as JSON; every operation of an index |
| `c_api` | 5 | The C interface from C++: indexes, everything that can go wrong as a status, files, metrics (`test_c_abi.c` uses it from C, as a shared library) |
| `vector_files` | 4 | `.fvecs`, `.bvecs`, `.ivecs` and `.fbin`: exact bytes, parts of large files, damaged and wrong files |
| `server` | 13 | HTTP requests split at every byte; requests that must be refused; every route; keys and tenants; restarts; other sites' pages refused; slow, silent and very many clients; answers of megabytes; collections created and deleted under load; the OpenAPI description |

Tests share large indexes where possible: a 3,000-vector HNSW and Flat pair per metric is built the first time a test needs it, then reused, so the whole suite runs in about 4 to 7 minutes in Release as one process (measured: 252 s in a one-core sandbox, 249 to 445 s on a 20-thread laptop), and in about a minute through CTest on 20 threads.

**Running tests at will:**

```
test_comprehensive                      # run every test
test_comprehensive --list               # list all 1,125 test names
test_comprehensive --group hnsw         # run one group (repeatable)
test_comprehensive recall               # every test whose "group.name" contains "recall"
test_comprehensive flat.k_zero          # a single test
test_comprehensive --exclude e2e        # skip matching tests (repeatable)
test_comprehensive --fail-fast          # stop at the first failing test
test_comprehensive --shard 2/4          # every 4th selected test, from the 2nd (how CTest splits heavy groups)
test_comprehensive --write-golden       # rewrite the saved-format golden files (format changes only)
test_comprehensive --help               # show all options
```

On Windows the program is `.\build\test_comprehensive.exe`. In CLion, put the same options in the `test_comprehensive` run configuration's **Program arguments** field.

**Output.** Each test prints PASS, FAIL or SKIP with its time. A failing check prints its line number and expression, and the test continues (`CHECK`) unless the check was essential (`REQUIRE`). The run ends with a summary listing every failed test, and the exit code is non-zero if anything failed:

```
hnsw-lite comprehensive tests | kernel: avx512 | 971 of 971 tests selected

[layer1]
  PASS  round_up_boundaries                                0.0 ms
  PASS  constants                                          0.0 ms
  ...
971 passed, 0 failed, 0 skipped, 0 not run, 300090 checks, 196.81 s
All selected tests passed.
```

**Writing a new test** takes one block; it is registered automatically:

```cpp
TEST(flat, my_new_case) {
    FlatIndex f(2, Metric::L2);
    f.add(1, std::vector<float>{0, 0});
    CHECK(f.size() == 1);
    CHECK_THROWS_AS(std::invalid_argument, f.add(1, std::vector<float>{1, 1}));
}
```

**How the out-of-memory tests work.** The test program replaces the global `operator new` and `operator delete` with versions that behave normally until told to fail the Nth allocation. Each test runs an operation with N = 0, then 1, then 2, and so on, until it completes without hitting the failure, so *every* allocation point is tried. After each failure it checks that nothing changed (or, for HNSW inserts, that the index is still consistent and searchable). AddressSanitizer and ThreadSanitizer install their own allocators, so under them these 30 tests report SKIP; define `HNSW_TEST_NO_ALLOC_HOOK` to turn the hook off manually.

### Code coverage

Coverage is measured with gcov and gcovr. On the library code:

| Measure | Covered |
|---|---|
| Lines | **100%** (1,750 of 1,750) |
| Branches | **98%** (1,636 of 1,670) |

Excluded from measurement, each marked in the source with a `GCOVR_EXCL` comment that states the reason:

- **CPU-dependent branches** in `dispatch.cpp` (what happens on CPUs without AVX2 or AVX-512). They can only run on such CPUs; the emulated Nehalem and Haswell runs cover them.
- **Untestable code:** the arena's `assert`, the 4-billion-vector limit, the visited-list pool's safety-net `catch` (unreachable since room is reserved in advance), a gcov artifact on a closing brace, and three purely defensive branches (unique entry lists, a never-empty result, self-links that cannot exist).

The NEON kernel file is excluded on x86 because it compiles to nothing there. Likewise, the CI coverage job excludes any SIMD kernel its runner's CPU cannot execute (GitHub's Linux runners usually lack AVX-512); those kernels are still tested on any machine that supports them. When the concurrency tests run, plain gcov counters race between threads and can move a branch count by one, which is why the branch figure can read 99% locally; the CI coverage job uses `-fprofile-update=atomic` for exact counts.

**Running it locally (Linux):**

```bash
cmake -B build-cov -DCMAKE_BUILD_TYPE=Debug "-DCMAKE_CXX_FLAGS=--coverage -O0 -fno-inline -fprofile-update=atomic" -DCMAKE_EXE_LINKER_FLAGS=--coverage
cmake --build build-cov --target test_comprehensive
./build-cov/test_comprehensive
gcovr -r . build-cov --merge-lines --filter "$PWD/include/" --filter "$PWD/src/" --exclude "$PWD/src/distance_neon.cpp" --exclude-unreachable-branches --exclude-throw-branches --html-details coverage.html
```

**What the coverage audit found.** The first measurement showed 99% of lines and 94% of branches. Each gap was either tested, or excluded with a reason. Closing them added 10 tests and found one real bug (number 11 below): with graph repair turned off and nearly everything removed, a search could start in a region of the graph that reaches no live vector and return nothing at all.

**Second coverage audit (after the search features).** CI caught line coverage at 98.0%, and branch coverage turned out to be 92.9%. Three causes: template functions (gcov counts each instantiation separately, so executed lines were reported as missed; `--merge-lines` combines them), genuinely untested search-feature code (closed with 10 tests: every filter compilation error, number comparisons beyond 2^53 and 2^63, every field type through every metadata operation, exact counts for every filter kind, `plan_search` called directly, and out-of-memory failures in the thread pool), and two conditions that could never be true (simplified away). The remaining uncovered branches are compiler-generated (inside initializer lists and standard-library code), so the CI branch gate is 97%, one point below the measured value; the line gate stays at 99% with 100% measured. The coverage run takes several minutes, so it uses atomic counters (`-fprofile-update=atomic`) for exact counts with threads.

### CTest

CTest runs the comprehensive suite as one entry per group, the heaviest groups split into shards (`--shard K/N` runs every N-th test of a group; `disk` in 4, `pq`, `binary`, `codes_only`, `sq8`, `add_batch`, `deletion`, `control` and `upkeep` in 2), 80 entries in total. Each CTest entry runs one group, or one shard of a heavy group, so its log starts with a line such as `12 of 1,125 tests selected`: that entry's share, not tests left out. Together the 80 entries run all 1,125 tests; `test_comprehensive` on its own runs them all in one process. Shards start first, so a parallel run (`ctest -j 4`) is not held up by one long group. In CI every job runs four entries at a time (`CTEST_PARALLEL_LEVEL`), and the emulated-CPU jobs run the same entries, read from `ctest -N -V`, each under QEMU. Each group runs in its own process, so a crash in one group cannot stop the others:

The environment variable `HNSW_LITE_TEST_EXCLUDE` adds exclusions (space- or comma-separated, like `--exclude`) to every run, including runs through CTest, which cannot pass arguments: CI's sanitizer job uses it to skip the seven heavy measurement tests, which run natively on every platform.

```
 1/80 Test # 1: comprehensive.layer1 .............   Passed
 2/80 Test # 2: comprehensive.layer2 .............   Passed
 3/80 Test # 3: comprehensive.helpers ............   Passed
 4/80 Test # 4: comprehensive.flat ...............   Passed
 5/80 Test # 5: comprehensive.hnsw ...............   Passed
 6/80 Test # 6: comprehensive.robustness .........   Passed
 7/80 Test # 7: comprehensive.deletion.1of2 ......   Passed
 8/80 Test # 8: comprehensive.deletion.2of2 ......   Passed
 9/80 Test # 9: comprehensive.concurrency ........   Passed
10/80 Test #10: comprehensive.metadata ...........   Passed
11/80 Test #11: comprehensive.filter .............   Passed
12/80 Test #12: comprehensive.planner ............   Passed
13/80 Test #13: comprehensive.payload ............   Passed
14/80 Test #14: comprehensive.batch ..............   Passed
15/80 Test #15: comprehensive.range ..............   Passed
16/80 Test #16: comprehensive.search_e2e .........   Passed
17/80 Test #17: comprehensive.update .............   Passed
18/80 Test #18: comprehensive.hardening ..........   Passed
19/80 Test #19: comprehensive.persistence ........   Passed
20/80 Test #20: comprehensive.add_batch.1of2 .....   Passed
21/80 Test #21: comprehensive.add_batch.2of2 .....   Passed
22/80 Test #22: comprehensive.bulk ...............   Passed
23/80 Test #23: comprehensive.records ............   Passed
24/80 Test #24: comprehensive.control.1of2 .......   Passed
25/80 Test #25: comprehensive.control.2of2 .......   Passed
26/80 Test #26: comprehensive.codec ..............   Passed
27/80 Test #27: comprehensive.sq8.1of2 ...........   Passed
28/80 Test #28: comprehensive.sq8.2of2 ...........   Passed
29/80 Test #29: comprehensive.matryoshka .........   Passed
30/80 Test #30: comprehensive.lean ...............   Passed
31/80 Test #31: comprehensive.review .............   Passed
32/80 Test #32: comprehensive.codes_only.1of2 ....   Passed
33/80 Test #33: comprehensive.codes_only.2of2 ....   Passed
34/80 Test #34: comprehensive.binary.1of2 ........   Passed
35/80 Test #35: comprehensive.binary.2of2 ........   Passed
36/80 Test #36: comprehensive.pq.1of2 ............   Passed
37/80 Test #37: comprehensive.pq.2of2 ............   Passed
38/80 Test #38: comprehensive.ivf ................   Passed
39/80 Test #39: comprehensive.edges ..............   Passed
40/80 Test #40: comprehensive.vamana .............   Passed
41/80 Test #41: comprehensive.disk.1of4 ..........   Passed
42/80 Test #42: comprehensive.disk.2of4 ..........   Passed
43/80 Test #43: comprehensive.disk.3of4 ..........   Passed
44/80 Test #44: comprehensive.disk.4of4 ..........   Passed
45/80 Test #45: comprehensive.health .............   Passed
46/80 Test #46: comprehensive.upkeep.1of2 ........   Passed
47/80 Test #47: comprehensive.upkeep.2of2 ........   Passed
48/80 Test #48: comprehensive.rebuild ............   Passed
49/80 Test #49: comprehensive.wal ................   Passed
50/80 Test #50: comprehensive.durable ............   Passed
51/80 Test #51: comprehensive.sparse .............   Passed
52/80 Test #52: comprehensive.collection .........   Passed
53/80 Test #53: comprehensive.maintenance ........   Passed
54/80 Test #54: comprehensive.presets ............   Passed
55/80 Test #55: comprehensive.acorn ..............   Passed
56/80 Test #56: comprehensive.reorder ............   Passed
57/80 Test #57: comprehensive.scoring ............   Passed
58/80 Test #58: comprehensive.features ...........   Passed
59/80 Test #59: comprehensive.half ...............   Passed
60/80 Test #60: comprehensive.facets .............   Passed
61/80 Test #61: comprehensive.stress .............   Passed
62/80 Test #62: comprehensive.e2e ................   Passed
63/80 Test #63: adversarial ......................   Passed
64/80 Test #64: races ............................   Passed
65/80 Test #65: cli ..............................   Passed
```

Run one group through CTest with, for example, `ctest --test-dir build -R comprehensive.hnsw`.

A Debug build runs the comprehensive suite many times slower than Release, and slower still with sanitizers, because it builds many indexes with optimizations off.

### Verification

- **CPUs:** all tests pass on every CPU type below. Each kernel rounds slightly differently, so each CPU builds a slightly different graph; passing on all of them shows the HNSW tests do not depend on one exact graph.

  | CPU | Kernel versions tested | Version chosen |
  |---|---|---|
  | Modern x86-64 with AVX-512 | scalar, AVX2, AVX-512 | AVX-512 |
  | Emulated Intel Haswell (2013) | scalar, AVX2 | AVX2 |
  | Emulated Intel Nehalem (2008) | scalar | scalar |
  | 64-bit ARM (CI: Apple Silicon and Linux ARM64 machines) | scalar, NEON | NEON |

- **Compilers:** all tests pass with GCC 13, GCC 16 (MinGW, on Windows), Clang 15 and Clang 18. MSVC, MinGW on Windows and Apple Clang are covered by the [CI pipeline](#continuous-integration), which also runs the suite on real ARM hardware.
- **Sanitizers:** all tests pass with AddressSanitizer and UndefinedBehaviorSanitizer (the out-of-memory tests are skipped there), and the threaded groups pass under ThreadSanitizer with no data races reported.
- **Warnings:** none with `-Wall -Wextra -Wpedantic`, nor with `-Wconversion -Wshadow` (which approximate MSVC's `/W4` conversion warnings), under both GCC and Clang.
- **Comparison with hnswlib:** where results looked low, the same data and operations were run through the reference hnswlib library. Inner-product recall on the lifecycle data is 0.898 / 0.905 / 0.860 (add / remove / re-add) against hnswlib's 0.887 / 0.900 / 0.853, confirming that lower inner-product numbers come from the metric, not this implementation.

### Bugs found by testing, and fixed

1. `Storage::insert` with an invalid level stored the ID and vector but not the graph node, leaving the three parts out of sync. Levels are now validated first.
2. `normalize` on very small vectors produced infinity and NaN, because the scale factor overflowed a float. It now scales in double.
3. NaN and infinity were accepted into indexes, silently corrupting distances. They are now rejected.
4. A very large `k` crashed searches by reserving memory for `k` results. `k` and `ef` are now capped.
5. Many identical vectors made unrelated vectors unreachable. The neighbor heuristic now skips exact copies.
6. HNSW inserts chose removed nodes as neighbors, wasting link slots: after removals and re-adds, inner-product recall was 0.792 versus hnswlib's 0.853 on identical data. Removed nodes are now skipped when choosing neighbors, giving 0.860.
7. `VectorStore` always allocated blocks of 65,536 rows, so storing a single 1,536-dimension vector allocated and zeroed 400 MB (a test took 609 ms). Blocks are now capped at 8 MB, and the test takes 4.6 ms.
8. **Running out of memory corrupted indexes.** `IdMap::add` registered the user ID before growing its arrays, so a failure left a stale ID that broke every later insert; `Storage::insert` had no rollback if a later step failed; and a half-linked HNSW vector stayed visible after a failure. Inserts are now all-or-nothing in `IdMap`, `VectorStore`, `GraphStorage`, `Storage` and `FlatIndex`, and a failed HNSW insert hides its half-linked vector. Run against the old code, 4 of the out-of-memory tests fail.
9. Huge finite values could make an inner product overflow to NaN (+∞ plus −∞), which breaks the ordering every heap and sort relies on. NaN distances now count as +∞, so such pairs sort last.
10. **A visited list could be silently dropped.** Returning a borrowed list to the pool used `push_back`, which can allocate; a failure there was swallowed (as a destructor path must) and the list discarded. Room is now reserved when each list is created, so returning one never allocates. The out-of-memory harness also became strict: a failure that an operation swallows is now reported as a test failure.
11. **A search could return nothing while live vectors existed** (found by the coverage audit). Links are one-directional, so after many removals without graph repair, the greedy descent could end on a removed node whose links lead only to other removed nodes; the search then found no live vector. Searches that find fewer than k results, and inserts that find no live neighbor, now retry with the entry point (always live) as an extra starting point. The insert retry replaces the old fallback of linking new vectors to removed nodes.
12. **A failed HNSW insert could leave a new metadata field behind** (found by the search-feature tests). If memory ran out while linking a vector, after its metadata had been written, the failure handler cleared the row but kept any dynamic field or dictionary string that insert had created. It now undoes the metadata write completely.

**Found by the load audit** (probing behavior under deep inputs, long churn and extreme settings), all fixed and covered by the `stress` group:

13. **A deeply nested filter crashed the program.** Chaining `&&` 200,000 times overflowed the stack. Filters are now limited to 256 levels; going deeper throws `std::invalid_argument` with a clear message.
14. **The string dictionary never shrank.** With 10 live vectors after 100,000 inserts of unique strings, it held 100,000 strings. Strings now carry reference counts, and unused ones are reclaimed automatically (and by `compact()`, now also on Flat); the same run keeps 672.
15. **HNSW slot reuse leaked upper-level link memory.** Allocations kept growing under churn (13,264 slots after 200,000 steps, with about 700 in use). Blocks are now recycled whenever a node's level changes; allocations plateau at 1,068.
16. **A huge thread count failed.** Asking batch search for 100,000 threads threw. Thread counts are now capped at max(64, 4 x hardware threads).
17. **Unsigned values above the `int64` range wrapped negative** in metadata and filters. They are now rejected.
18. **`compact()` kept visited lists sized for the old index.** They are now released.
19. **`in()` on keywords checked its values one by one** per vector; they are now sorted and binary-searched.
20. **An HNSW update could leave the new version with no links at all** (found by the update edge-case review). An update leaves the old version out of the new one's neighbors; in sparse, mostly removed graphs without repair, the old version could be the only live vector the search reached, so the new version linked to nothing and could never be found. It now links through the old version as a last resort: once retired, the old version stays traversable and bridges to the new one.

**Found by the hardening review** (Phase 1 of the [hardening and performance plan](hardening-and-performance-plan.md)), all fixed and covered by the `hardening` group:

21. **A batch search started from a predicate, inside a batch on the same index, hung forever.** The pool's threads all waited for each other. Nested batches now run inline on the calling thread.
22. **Changing an index from inside a predicate went undetected**, with undefined results. Indexes now refuse changes during a search with `std::logic_error`.
23. **Cosine distances could be slightly negative**, so radius-0 range search missed exact copies. Indexes now clamp cosine distances at 0.
24. **A huge `M` attempted a huge allocation.** `M` is now limited to 2048.
25. **Filters listing thousands of tags were slow** (136 ms over 20,000 vectors). Tags are now sorted and binary-searched (4.7 ms).

**Found while building saving and loading:**

26. **A save could write a damaged file without reporting an error when memory ran out.** C++ streams catch an allocation failure inside their buffer and only set an error flag; the random generator's state, written through a string stream, could be silently cut short. Saving and loading now switch every stream they use to rethrow such errors (`StreamErrorsThrow`). Found by the out-of-memory sweep of saving.
27. **Saved HNSW indexes were not portable between standard libraries.** The random generator's state was written through C++ streams, whose text form of `std::mt19937_64` differs between libstdc++ (Linux, MinGW) and libc++ (macOS): a file saved on one could not be loaded on the other. The golden files caught it on the macOS CI job before release. Random levels now come from SplitMix64, whose whole state is one 64-bit number saved as plain bytes; the fix was verified by building and testing against libc++. The same CI run showed that libc++ reports running out of memory inside a file stream as `std::ios_base::failure` rather than `std::bad_alloc`; the save still left the old file intact, and the test now accepts either.

**Found while building thread safety:**

28. **A deadlock in the first design of the index lock.** Thread 1, inside a search of index A, had a predicate that changed index B; thread 2, inside a search of B, had a predicate that searched A; a writer was queued on A. With writers preferred, each waited for the next. Found by test `c18` under its watchdog. Fixed with two rules: no change from inside any index operation, and nested reads skip the writer queue (see [Thread safety](architecture.md#thread-safety)).
29. **Simultaneous saves to one file could corrupt it.** Once saves could run in parallel, two saves to the same path wrote into one shared temporary file (`<path>.tmp`), overwriting each other mid-write, and a rename failed once another save had moved the file away. Found by reviewing the edge cases of the new lock. Every save now writes its own uniquely named temporary file. Test `c20` was confirmed to fail against the old naming (3 runs out of 3) and to pass with the fix.

**Found while building parallel inserts:**

30. **Parallel linking let threads reach half-linked vectors.** Vectors were linked level by level, top-down; once linked on an upper level, other threads could reach a vector and descend to a level it had not linked yet, finding an empty list, and links they added to it could later be overwritten. Found under ThreadSanitizer, whose interleaving made it frequent (graph quality checks in `b07` and `b08` failed). Fixed by publishing a vector only when complete: all its levels are decided, then its own lists set, and only then the links that make it reachable.
31. **A failed batch left links to its removed vectors.** Rolling back removed the batch's vectors without repairing the graph, so after many failures more than 2% of links pointed to removed vectors. Found by the out-of-memory sweep in `b11`. Rollback now repairs around them, best effort, as `remove` does.

**Found on CI's multi-core machines:**

32. **Two concurrency tests had flawed checks; the library was right in both.** `c08` compared two accessor calls (`deleted_count()` and `capacity()`) that a compaction on another thread could separate; it now checks invariants on one consistent snapshot (a save). `c14` demanded 100% graph reachability after thousands of upserts and used vectors shared between IDs. Running its upserts single-threaded in 200 random orders showed the cause was not threads but **update churn**, which weakens the graph whatever the order (see the [project notes](project-notes.md#limitations)); the test now uses unique vectors, accepts the measured degradation, and requires full reachability after `compact()`. A single-core machine rarely switches threads between two calls, which is why both only showed on CI.

**Found while building record reading:**

33. **The user guide overstated what a failed HNSW `add` restores.** It promised the index "exactly as it was"; the contents are (every vector, its metadata, search results), but if memory runs out while a vector is linked, its slot is kept free for the next add and its random level is used up, so the saved bytes differ. Found when a new test compared bytes after failed adds; an experiment showed the same for L2 and cosine, so it predates this work. The guide now states the guarantee precisely.

**Found while building deadlines and cancellation:**

34. **A progress callback could report failure for completed work.** The final progress report of `compact` was first made after its commit, so a throwing callback would have signalled failure for a compaction that had happened; likewise after `add_batch`'s rollback scope. Found by reviewing the code before testing. The final report now comes while the work can still be undone (test `t11` throws from it).

**Found while building training and codecs:**

35. **Floating-point contraction would have made ARM builds differ.** GCC fuses `a * b + c` into one instruction by default on ARM, changing rounding: built for ARM64 without `-ffp-contract=off`, SQ8 distances differed in their last bits from x86. Found by fingerprinting exact results on x86, emulated ARM64 with the flag, and without it. `kmeans.cpp` and `codec.cpp` are built with the flag, and fixed-answer tests run on every CI platform.

**Found while building `keep_full_vectors`:**

36. **A saved setting was lost on loading.** `CONF` restores `keep_full_vectors`, but reading the later `CODC` section replaced all quantization settings with its own, resetting the flag to its default: a lean index would have reloaded keeping full vectors (the same had been handled for `truncate_to`, but not for the new flag). Found by tests `l04` and `l07` (save, load, compare) before release; loading now keeps both settings from `CONF`.

**Found by reviewing phases Q0 to Q2 and `keep_full_vectors`:**

37. **A range search nested in a coded search used the wrong query.** While a search compares codes, a per-thread marker tells `distance_to` which query table to use; range searches installed none, so one started from a coded search's predicate compared codes with the outer search's query. Found by reading the code; the first test missed it (it ran the nested search only on the predicate's first call, which comes from the planner's sampling, before the search), the corrected test (`v01`, every call) failed. Range searches now install a full-precision marker.
38. **`k * rerank_factor` could wrap around.** With `rerank_factor = 2^63`, an exact search for 10 results asked for 0 candidates and returned nothing. Found by reading the code, proven by `v02`; the product now saturates.
39. **`compact()` slightly changed stored vectors without originals.** It rebuilt from the stored vectors, normalizing already normalized cosine vectors again, which can change their last bits (a distance differed in its 7th digit). Found by the model-based test `v03` (exact HNSW against Flat); compaction now copies stored vectors exactly, and `v04` (shown to fail with the old code) checks they stay bit for bit the same over two compactions.

**Found while building SQ8 with codes only:**

40. **A float read hidden behind a local alias.** `same_vector` (duplicate detection during graph building) read floats through a local `VectorStore&`, which a search for `vectors().get` missed. Caught at once by the safety net (reading a dropped value throws), located with a debugger; it now compares codes.
41. **Retraining a codes-only index could collapse it for good.** The model-based test found indexes whose 210 and 249 vectors all shared a single code: retraining on a few live vectors gave a range of zero width, and every later training, learning only from decoded vectors, kept it. Training again is now refused once only codes are kept; the test expects the refusal.

**Found while building the SIMD kernels and PQ:**

42. **Binary distances were about 8 times slower than full-precision ones.** The plain version tested bits one at a time (4.2 microseconds per 768-dimension distance on a desktop PC, against 0.47 for floats), so binary codes saved memory at a real cost in speed. Found by the new `bench_codecs`; the SIMD kernels made them faster than float distances.
43. **A damaged-file test would have stopped testing its rule.** Adding the number of PQ parts at the end of `CODC` made `c05`'s deliberately inconsistent file too short, so it would have been rejected for that instead of the rule it exists for; the test now appends the field.

**Found while building IVF:**

44. **Training could have left a trained index half-updated.** The first version put the new centroids into the index and resized its live list table to reuse the search code, before assigning vectors: running out of memory there would have broken the all-or-nothing promise and could have truncated existing lists. Found on re-reading the code before any test ran; training now builds everything in local variables and swaps it in.
45. **`<cmath>` was included only by accident** in `persistence.cpp` (through another header), a likely build failure with other standard libraries such as MSVC's; it is now included explicitly.

**Found by the edge-case review after IVF:**

46. **SQ8 could not train on values spanning more than the float range.** Its step, `(max - min) / 255`, was computed in float, so `max - min` overflowed to infinity for values from -3e38 to 3e38: explicit training threw, and automatic training (which retries after running out of memory) failed silently, leaving the index untrained for good. Encoding had the same overflow (`value - min`), which gave such values the top code. Found by a probe of boundary conditions; training, encoding and decoding now compute in double (decoded values kept within the float range), with every ordinary code unchanged (the fixed answers and golden files are the same, on x86 and ARM64). Test `e06` fails with the old arithmetic.
47. **A check that can never fail.** Coverage showed that loading's check for a non-finite IVF centroid is never reached; printing the errors showed why: the file reader already rejects every non-finite float, so `i10`'s crafted NaN centroid is caught there. The check is kept as a second line of defense and marked as unreachable for coverage. Every other crafted edit in `i10` was confirmed to be rejected by its own rule.

**Found while building the disk-based index:**

48. **Vamana pruning removed edges from complete graphs.** With fewer vectors than R the starting graph is complete, but the passes still pruned it, leaving vectors unreachable. Found by `va05`; tiny inputs now keep the complete graph.
49. **Identical vectors collapsed the graph.** At distance 0 the pruning rule drops every other candidate, and ties broken by node number made the lowest-numbered copies hubs while the others became unreachable (607 of 660 reachable in `va09`). Identical candidates are no longer pruned, and ties are ordered by a hash of the node pair.
50. **Vamana does not guarantee every node an incoming edge.** Even after both fixes one of 100 identical vectors was never chosen as a neighbor; a first repair pass then ping-ponged inside a large group of copies (656 of 660). A connectivity repair now prefers free slots and neighbors keeping another incoming edge: every node is reachable in every test.
51. **Coarse navigation codes wasted reads.** Disk recall started well below the graph's own (0.735 against 0.99): with one PQ part per 8 dimensions the codes misjudged which nodes to read. Measured across resolutions, finer codes restored recall without adding reads; the disk index now defaults to one part per 2 dimensions.
52. **Checks behind checksums were unreached.** Coverage showed that `open`'s checks of section contents (PQ, IDs, metadata) and of node records were never run: damaged-file tests are caught by the checksums first. `dk24` re-signs every checksum after its edits and confirms each check by its message.

**Found while extending the disk-based index:**

53. **The memory budget was exceeded by 1.6 times.** k-means makes partitions of unequal size, so a dense region's partition held 2,692 vectors against a cap of 1,706. Full partitions are now skipped for the next nearest.
54. **With 3 replicas the budget broke again** (1,347 against 853): the automatic partition count assumed at most 2 replicas, and a fallback for "every partition full" overfilled one silently. The count is now provably sufficient (at least ceil(n * replicas / capacity) + replicas), explicit counts below it are rejected, and the fallback is gone. Test `dk34`.
55. **Skipping full partitions cost recall** (0.952 instead of 1.000): vectors pushed out of their nearest partition lose their natural neighbors. Measured across partition counts; the automatic count now allows two thirds of slack, which restored 1.000.
56. **`near` is a macro on Windows.** `<windows.h>` defines `near` and `far` (from 16-bit Windows), so a variable named `near` broke the MinGW build while GCC and Clang on Linux compiled it; found by the MinGW check before delivery and renamed.
57. **On Windows, an open index file could not be deleted or replaced.** Found by the first Windows run of the disk tests: 19 failed, exactly those that removed or rebuilt an index file while an index still had it open (every test that closed it first passed). POSIX allows both; Windows only for files opened with `FILE_SHARE_DELETE`, which `BlockFile` lacked, so rebuilding an index in place while a server had it open would also have failed on Windows only. `BlockFile` now opens with it. The second Windows run showed that this fixed deleting but not replacing (`dk06` and `dk35` rebuild an index in place while it is open): `std::filesystem::rename` uses `MoveFileEx`, which refuses to replace an open file even then. Building now replaces files with a rename with POSIX semantics (atomic; Windows 10 or later on NTFS), falling back to `MoveFileEx`, then to moving the open file aside. `dk35` replaces and deletes a file while two indexes have it open; it no longer asserts that a deleted file's name disappears at once, which older Windows delays until its last reader closes.
58. **The slowest CI jobs ran out of time.** The ASan job was cancelled at its 30-minute limit while running the `vamana` group: the suite had grown to 746 tests, and the newest groups (graph building, partitioned builds) are the most expensive in unoptimized sanitizer builds. The ASan, coverage and ThreadSanitizer jobs now run their groups four at a time through CTest (`-j 4`), the emulated-CPU jobs one emulated process per group, four at a time, and their limits are 60 minutes. Every test still runs in every job. Temporary file names now carry a per-process token, so parallel groups and parallel runs never share a file. The first parallel runs found two more problems: the emulated jobs took every line of `--list` as a group, including its closing summary line ("746 of 746 tests"), now filtered to `group.test` lines; and `t02` failed on Windows (MinGW), whose sub-millisecond sleeps round down to nothing, so the search it meant to slow down finished before the cancel arrived. `t02` now synchronizes instead of sleeping: its predicate waits, at the 100th call, until the other thread has set the cancel flag.
59. **Branch coverage fell below its gate (96.5% against 97%)**, first hidden by a report error: `gcovr` rejects hit counts above 2^32 as a sign of an old `gcov` bug, but the distance kernels genuinely run billions of times; its threshold is now 2^40. Measuring the new code's uncovered branches found the next three problems; tests now cover the rest (invalid settings, cosine merges, headers invalid behind valid checksums, rarely used search paths), and branches that cannot be reached in a test (write failures, 4 GB limits, a counter wrapping after 4 billion searches) are marked with their reasons. Vamana went from 94% to 98% of branches, the disk index from 91% to 96%.
60. **Partitioned builds of mostly identical vectors left 386 of 1,200 vectors unreachable** (`dk37`): the merge's pruning broke equal distances by node number, the problem Vamana's own pruning had in Q6a, here through a second path. It now orders them by a hash of the pair, which left 75 unreachable.
61. **Merged graphs had no connectivity repair**, unlike graphs built in memory: graphs built per partition need not join into one reachable whole. The merge now builds an adjacency table and repairs it before writing, as Vamana does.
62. **The connectivity repair could undo itself**, in Vamana too: to keep the graph connected it replaces only edges whose target has another incoming edge, but it counted incoming edges from unreachable vectors, which keep nothing reachable. 4 vectors stayed unreachable after 16 rounds; counting only edges from reachable vectors, every vector is reachable.
63. **The coverage job took 17.5 minutes, set by one group** (`disk`, 566 s, started late). The heaviest groups now run as shards that start first, and `gcovr` uses 4 workers.

**Found while building health reports:**

64. **The two removal settings fail differently.** After removing 80% of 3,000 vectors, neighbor repair (the default) left 450 of the 600 remaining vectors underfull and 1 unreachable (recall 0.987); without repair the graph stayed connected through removed nodes, but searches followed 5,386 links to them. Upkeep has to handle both.
65. **"Underfull" needs a baseline.** A freshly built index with M 12 already had 19% of its vectors below M neighbors (HNSW's pruning keeps fewer in dense clusters), so the figure is compared with a fresh build, not with zero.
66. **Drift is measured against retraining, not a baseline.** Training-time figures are not stored in index files, so a report retrains a codec or IVF centroids on a current sample in memory, on vectors disjoint from those it evaluates on (a codec flatters its training data). Healthy indexes gained nothing; moved data gained 100 to 5,000 times.

**Found while building upkeep:**

67. **Why update churn made vectors unreachable.** Removal repair chose new links for the removed vector's former neighbors, but each of them had lost an incoming link (the removed vector's), and the diversity rule could leave one with none. Measured again first: 37 of 200 random orders left vectors unreachable (worst 7 of 20 reachable), worse than the 27 recorded earlier. Repair now gives each a link back in a free slot (replacing a link instead gained nothing more): 7 of 200; `upkeep()` then reconnects the rest: none.
68. **The first version of that repair could fail at the worst moment.** It allocated after every neighbor had been re-linked without the old version, so running out of memory there abandoned an update whose old version no longer had any incoming link; `u20`, which fails every allocation of an update in turn, caught it. The link is now written into an empty slot, without allocating.
69. **Golden files are pinned to today's graphs.** The better repair changes the graphs that updates leave, so the four HNSW golden files (built with removals and updates) were written again; they are the same on x86 and ARM64, and older files still load (`p40`).
70. **Consolidation trades a little recall for less wasted work.** Removing all 5,386 links to removed vectors (after removals without repair) took recall from 1.000 to 0.994: removed vectors had served as stepping stones.

**Found while building rebuilds:**

71. **A rebuild could not use the public interface of its own new index.** Catching up meant removing IDs from the new index while holding the old one's lock, and the library refuses changes from inside an index operation (meant for predicates and callbacks), so the first version threw, aborting a thread in `rb04`. The catch-up now uses the new index's unlocked paths.
72. **Running out of memory at one point left a rebuild "running" for good.** The new index was constructed outside the code that stops change tracking on failure, so every later rebuild was refused; `rb07`'s sweep over 519 allocation points found it. Everything that can fail now runs inside it.
73. **A busy catch-up is churn.** With writers active, catching up removed and re-added many IDs in the new graph, and reachability fell below 99% (`rb04`); a rebuild now upkeeps the new graph when the catch-up removed anything.
74. **Drifted IVF lists cost speed, not recall.** Retraining took the centroid distance from 390 to 4.0 and the largest list from 8.5 to 1.5 times the mean; with 2 probes a query scanned 3,940 vectors before and 672 after. At the same probes recall moved from 0.873 to 0.874 here, but from 0.881 to 0.859 with the data another standard library generates (`std::normal_distribution` differs between implementations, so Windows tests other data): fewer vectors scanned can mean slightly lower recall. `rb08` therefore checks the work per query, which is what retraining restores.

**Found when CI began running four entries at once:**

75. **Five tests assumed threads would get to run.** In `c01`, `b09`, `w13`, `r10` and `he07`, worker threads loop until another thread finishes, and the test requires that they did something meanwhile. Under load the other thread could finish before any worker was scheduled (a Windows job failed `c01` and `bulk`). The finishing thread now waits until the workers have done at least one unit of work; 20 runs, four at a time on one core, all passed.
76. **Progress could be reported twice for the same percent.** With several threads, two could both pass the "already reported this percent?" check made before the lock; only "never backwards" was checked again under it, so `t10` (at most one report per percent) failed under emulation. The percent is now checked again under the lock.

**Found by the edge-case review of upkeep:**

77. **An emptied flat index with trained IVF lists could not be rebuilt:** retraining ran k-means on no vectors, which throws. An empty index now has nothing to retrain (`rb12`, shown to fail without the fix).
78. **Upkeep never repaired stale links.** When a removed vector's slot is reused by a vector with fewer levels, upper-level links to it become stale; `health()` counted them but consolidation only replaced links to removed vectors. It now replaces stale links too (`uk10`, with 4 links per vector and heavy churn).
79. **Upkeep could give up on reconnecting.** It looked for hosts near each unreachable vector by searching from the entry point; when the reachable part was tiny (many identical vectors, 4 links per vector: 478 of 480 unreachable) those few hosts filled up and 321 to 440 vectors stayed unreachable. It now falls back to the nearest reachable vector with a free slot and continues while rounds make progress: none stay unreachable (`uk11`, shown to fail without the fix).
80. **A requested retraining comparison could be skipped silently:** on a small index the evaluation sample took every vector. The two samples now share the vectors in proportion (`he17`).
81. **A false "deadlock" under coverage.** `rb04`'s watchdog fired in an unoptimized, instrumented build on one core: each rebuild took about 40 s, and the busy writer added catch-up work the longer it took. Timing each rebuild showed progress, not a deadlock; with half the data the test takes 44 s there.

**Found while linking identical vectors at the source:**

82. **Identical vectors were almost all unreachable from the start.** Measured before changing anything: a fresh build of 600 identical vectors with M 8 left 591 unreachable, and 50 values with 12 copies each left 396, without any churn. Neighbor selection skipped every candidate that copied a kept neighbor, so each vector kept one link per group of copies, and ties went to the lowest node numbers. Keeping copies of the vector itself (up to the room distinct neighbors do not need) and ordering ties by a hash of the pair: 0 unreachable with 12 copies per value, about 10% with all identical (`upkeep()` reconnects those), and ordinary data unchanged (`uk12`). The four HNSW golden files were written again; the same on x86 and ARM64; older files still load.
83. **`std::stable_sort` can hide an allocation failure.** It asks for its buffer with a non-throwing allocation and quietly falls back without one, so `md50`, which fails every allocation of an insert in turn, reported a failure swallowed instead of reported. The order used is total, so `std::sort` gives the same result without allocating.

**Found when CI disagreed with local runs:**

84. **Tests fed different data to different compilers.** `uk11` failed on macOS, Linux ARM and Linux Clang but passed locally: 234 of 480 vectors unreachable in CI, 242 here, around a "more than half" precondition. Building locally with Clang reproduced CI's 234 exactly, so the library was not at fault: eight statements passed two random draws as arguments of one call (`h.upsert(rng() % 600, ... rng() ...)`), and C++ leaves the order of argument evaluation unspecified (GCC goes right to left, Clang left to right). Each such draw now comes in its own statement; GCC and Clang builds print identical figures for every affected test. (A braced list, `{a(), b()}`, is evaluated left to right by the standard, so that form is safe.) Ruled out on the way: random levels (`std::log` could differ between math libraries in the last bit, but no draw of these sequences comes within rounding of a level boundary) and test order within a shard.
85. **`uk11`'s precondition outlived its purpose.** It required more than half the graph unreachable before upkeep, true before identical vectors were linked at the source; it now requires a badly damaged graph (at least 100 of 480), which still exercises the fallback.
86. **One more test assumed its threads would run.** `c07` (saves during searches and changes) required at least one snapshot, but under load the writer could finish first; the earlier search for this pattern looked for counters, not lists. The writer now waits for the first save.
87. **The emulated Haswell job ran out of time** (60 minutes) with every test passing: under emulation, seven measurement tests took 300 to 1,700 s each (`pq06` alone 28 minutes). They measure algorithms (recall, churn, partitioning) that run natively on every other platform, so the emulated jobs now leave them out (`HEAVY` in `ci.yml`), keeping every kernel test, and allow 90 minutes as headroom.

**Found while building durability:**

88. **A failed insert did not fully roll back.** It left the index's records and graph untouched, but its random level had already been drawn, so every later insert drew other levels than if it had never been tried; replay, which skips the failed operation, then built another graph (`wl13`). Inserting operations now restore the generator when they fail.
89. **A data race from the rebuild work.** `FlatIndex::set_metadata` recorded its change for a running rebuild before taking the lock; `wl18` runs metadata changes during rebuilds under ThreadSanitizer.
90. **Logging briefly broke a contract.** An existence check added before logging `update` made invalid input on an unknown ID return false instead of throwing (`u02`); the check is gone, and such updates are logged and replay as no-ops.
91. **An operation could be left unfinished in the log.** Logged, failed, and the process stopped before its abort record: recovery would have refused the directory. Only the final operation can be in that state, so a failing final record is dropped (and a checkpoint taken, so that later records never follow it); anywhere else a failure means the log does not match (`du13`).
92. **The checkpoint after such a drop first depended on whether statistics were asked for** (found on review before any test ran); it is now taken whenever recovery dropped a record.

**Found while building collections:**

93. **A sparse index's saved bytes depended on its history.** Loading compacts (removed documents are dropped), while the original keeps them until its own compaction, so a collection reloaded from a snapshot saved different bytes. `SparseIndex::save` now writes the compacted form, which is what loading produces.
94. **A removal could be reported as failed after it succeeded.** `SparseIndex::remove` compacted afterwards when due, and that compaction could run out of memory; compaction is optional, so the failure is now ignored and retried later.
95. **A change from inside a search's predicate would have deadlocked** on the collection's own lock, and a read from one could deadlock behind a waiting writer. A per-thread list of collections being searched refuses the first and lets the second use the lock already held.

**Found while building automatic maintenance:**

96. **A data race in collections.** A document's metadata was checked before the collection's lock was taken, while another thread's change could create a field (dynamic schemas create fields on first use); ThreadSanitizer found it in `co11`. The check now runs under the lock.
97. **A failed checkpoint blocked every later one.** A checkpoint starts a new log segment before writing its snapshot; when the snapshot failed, the retry tried to create that segment again and failed, until the directory was reopened (durable HNSW and Flat indexes too). The retry now writes the snapshot alone (`mt05`).
98. **A budget could stall upkeep for good.** Upkeep checked its deadline before each repair, but reaching the first repair could take longer than a small budget (1 ms in the coverage build), so repeated calls never finished (`mt04`). A deadline now stops it only after one repair in the call; `uk05` states the new contract.
99. **Additions counted as churn,** so a collection being built looked damaged; only replacements and removals count now (`mt01`).

**Found while building presets:**

100. **The library's default search beam was too narrow for a "balanced" promise.** With a beam of 64, the balanced settings measured 0.925 recall@10 on clustered 64-dimensional data, below the compressed low-memory preset (0.933, beam 128). The balanced preset now sets 128 (0.982); the library default is unchanged.

**Found by auditing the tests against the API:**

101. **Collection searches could not be bounded.** Every index supports deadlines and cancellation, but `CollectionSearchOptions` did not pass them on, so a long hybrid search could not be stopped; it now has `deadline`, `cancel` and `stopped_early` (`co15`). The audit checked every one of the 232 public methods and functions (from the compiler-generated signatures) for a call in the tests: all are called but two trivial ones, now called directly too. It also built a matrix of standard edge cases (empty index, `k = 0`, `k` beyond the size, wrong dimension, NaN, duplicate and unknown IDs, out of memory, concurrency, saving and loading, damaged files, deadlines, filters, removal) against every component: every applicable cell has tests.

**Found by fuzzing, static analysis and adversarial input (an audit of the whole library):**

102. **`Collection::load` trusted the stored dimension.** A file claiming a dimension near 2⁶³ made it allocate exabytes (`std::bad_alloc` instead of `FormatError`); a claim like 2³⁰ could allocate gigabytes first. It now checks the same limit as every other loader (`co14`).
103. **Index constructors checked the dimension after allocating.** `PreparedVector` allocated in its initializer list, before the check in its body, and for a dimension near 2⁶⁴ the rounded size wrapped around to a tiny buffer; `VectorStore` computed its stride the same way. `checked_dim()` now rejects 0 and anything above 2²⁴ before any size is computed (`co14`).
104. **Python: `Filter.in_` took NumPy booleans for numbers,** so `in_("flag", np.array([True]))` failed; NumPy scalars are now converted first.
105. **Python: negative sparse terms wrapped around.** In an `(indices, values)` pair, NumPy's cast turned −1 into term 4294967295; terms are now range-checked before any conversion, on both forms.

**Found by benchmarking against other libraries:**

106. **Storage blocks were filled when allocated.** Vectors and links are stored in blocks of up to 65,536 rows, and each block was filled at once (zeros for vectors, `0xFF` for empty links), making every page resident: an index of 100 vectors held 17.5 MB, and at 20,000 vectors hnsw-lite used about three times hnswlib's memory in the benchmark. Blocks are now left untouched and each row is written when used; the search path is unchanged. Resident memory: 1.6 MB at 100 vectors (was 17.5), 8.2 MB at 20,000 (was 19.2), 362 bytes per vector at 200,000 (was 420); in the benchmark, 12 MB against hnswlib's 10 MB (was 29). Valgrind confirmed no uninitialized memory is read (`l09`).

**Found by profiling search:**

107. **Every distance re-decided its path.** Each distance computation read two thread-local variables (the compressed search's code table, a decoding buffer), called two functions out of line and checked the row's bounds, though the answer never changes during a search; inside the Python module the thread-local reads were calls to `__tls_get_addr`, which made searches from Python about 15% slower than the same library linked into a program. The path is now decided once per searching function. On 20,000 vectors of 128 dimensions (`bench/native_compare.cpp`): native search 86.7–93.8 µs per query before, 78.5–84.3 after; from Python 100.6–108.5 before, 79.3–86.5 after, now as fast as native. A checksum of 120,000 searches' results is identical before and after, and AddressSanitizer is clean on every search path.
108. **Replacing the worst result took two heap passes.** `TopK::push` replaced the worst of the kept results with `pop_heap` then `push_heap`; it now writes the new result at the top and sifts it down once. About 2% faster on 20,000 vectors (66.7–67.2 µs per query against 67.4–69.8), with identical results (`Candidate`'s order is total, so results never depend on the heap's layout). **Prefetching was measured and not kept:** loading the next neighbor's vector (its first cache line, or every line) while comparing the current one gave no consistent gain at 20,000 or 200,000 vectors on the test machine (rounds varied by more than the differences), so it would only have added complexity to the hottest loop. `bench/native_compare.cpp` can repeat the experiment on other hardware.
109. **Graph reordering, measured before it was kept.** Breadth-first order alone moved neighbors only 17% closer on average and searches 0–7% faster on uniform data; grouping by nearest k-means centroid (breadth-first within a group) tripled the share of neighbors stored within 128 positions, and on 200,000 clustered vectors made searches about 24% faster (95.5–99.0 to 70.5–76.4 µs per query) with identical results (a checksum over 120,000 searches). Two lessons: an average gap was the wrong locality measure (HNSW's long links dominate it), and uniform random data understates what locality buys on real, clustered embeddings. Reordering stays opt-in (`reorder()`): it blocks while it runs (about 6 seconds for 200,000 vectors on one core).
110. **Recovery re-validated logged documents.** With expiry on, replaying the log rejected the reserved `_expires_at` field (replay went through the same checks as user input), so a durable collection could not reopen; and recomputing "now plus the default lifetime" during replay would have silently extended every document's life. Replay now applies documents exactly as logged (`fe01`). Reopening also dropped the `ttl` and `string_ids` settings, now taken from the caller like the other runtime settings (`fe02`).
111. **An argument evaluated in no fixed order.** Re-scoring was written `rescored(std::move(found), found.size(), ...)`. C++ leaves the order of function arguments unspecified: GCC evaluated `found.size()` first, so every local run passed, while Clang moved `found` first, read a size of 0, and returned no results (`sc04` on macOS, and the Python modifiers test, failed only there). The size is now read before the move. CI's Clang builds caught it; changes to search behavior are now also tested locally with Clang, not only compiled.

**Found by auditing the tests against the features (edge cases and combinations):**

112. **A loaded collection could not use expiry or string keys.** Both are runtime settings, `load()` takes no options, and nothing could switch them on afterwards: a loaded collection showed documents that had expired years ago and refused every key. `set_ttl()` and `set_string_ids()` now switch them at any time (`fe05`), and Python's `Collection.load` takes them as arguments.
113. **Metadata could not be changed by string key.** `set_metadata` now takes a key too, changing only that exact key's document (`fe05`).
114. **A reloaded collection reported its strict schema as dynamic.** The schema was still enforced (the metadata store keeps it), but `options().schema` was not restored on load, so code consulting it, the new strict-schema check included, saw an empty dynamic schema (`fe05`).
115. **Hybrid modifiers could not reach beyond each side's default depth.** The fused pool grew with `ScoreModifiers::pool`, but each side still retrieved max(4k, 20), so a boosted document outside it could never be promoted; each side now retrieves at least the pool (`fe06`).
116. **A huge but finite planner multiplier overflowed the beam width (found by fuzzing the HNSW loader).** `max_ef_multiplier` and `acorn_ef_multiplier` are checked to be finite and at least 1, so 1e300 passes; `ef` times it then exceeds `size_t`, and converting such a double is undefined behavior (the clamp to the index size came after the conversion). Three places did it: the planner's graph beam, ACORN's beam, and ACORN's fallback. `clamped_count()` (`common.h`) now clamps before converting. The planner code predates the fuzzing job, which found it at random (once in about 35,000 inputs); `pl19` reproduces it deterministically, failing under UBSan on the old code (`query_planner.cpp:369`) and passing on the fix.
117. **A simulated latency shorter than asked, on Windows.** `BlockFile`'s simulated storage latency slept with `std::this_thread::sleep_for`, and `co15` checks that a read takes at least that long by `steady_clock`. MinGW sleeps with the coarse Windows timer while `steady_clock` reads the precise performance counter, so the sleep could end slightly early by that clock, and `co15` failed now and then in the Windows job only. The wait now finishes against `steady_clock` itself, so it lasts at least the latency on every platform. No other test asserts a minimum elapsed time, and this is the library's only sleep.

**Found while building half precision and the compact ID map (by measuring, before delivering):**

118. **Half-precision builds were 9× slower than float32** (44 against 5 seconds at 20,000 vectors). Every distance between stored vectors decoded one value at a time in scalar code. A direct distance (float32 vector against a code, no decoding) and SIMD decode kernels brought it to parity at 128 dimensions.
119. **Codes-only indexes wasted about 70 bytes per vector.** Code buffers grew with `resize(1.5 × size)`, which zero-fills the new half, making it resident before use. They now reserve capacity and size exactly; SQ8, PQ and binary codes-only indexes gain too.
120. **Three out-of-memory tests assumed every add allocates.** True of `std::unordered_map` (a node per id), not of the compact table, which allocates only to grow: a sweep then has no point to fail. The tests accept 0 points, and the ID map's own test requires that growth moments still allocate, so the failure paths stay exercised. A model test (`d70`) checks the table after every one of 60,000 random operations.

**Found while building faceted search, the sparse index's log and the command-line tool:**

121. **A recovered collection reported a stale schema.** `options().schema` came from the snapshot, so fields added by log replay were missing from it (found when the command-line tool exported a recovered collection without its metadata columns). `options()` now reports the schema in force; `co18` covers it.
122. **A header cycle.** `sparse.h` needed the write-ahead log, whose records include sparse vectors; `SparseVector` moved to its own header, `sparse_vector.h`.
123. **Compaction and rebuild re-encoded decoded vectors in codes-only indexes.** Exact for SQ8, binary, PQ and half precision (decode then encode returns the same code), but not for RaBitQ, whose factors change: every compaction would have rewritten every code. They now copy codes byte for byte, as reorder always did; `q0_20` checks codes by ID before and after.
124. **SQ8 distances could be NaN with values near float's limit.** Inner product: q * step and sum(q * min) overflowed float, and infinity minus infinity followed (in every build). L2: q - min overflowed, and the plain kernel, which rounds c * step separately (no fused multiply-subtract), then subtracted infinity from infinity (builds and CPUs using it: ARM without NEON, older x86, CI's emulated CPUs). Now computed in double for inner product, and a NaN (possible only from infinity minus infinity) is infinity for L2. Found by `a4`.
125. **Disk indexes never checked node values.** A NaN behind valid block checksums reached distances; `read_node()` now refuses it (`dk44`).
126. **RaBitQ: codes unvalidated on load, and extreme values encoded to NaN.** Found by reviewing the new codec for adversarial input: the loader now refuses impossible lengths and alignments (`q0_23`), and encode and prepare work in double on unit vectors (`q0_22`).
127. **The fallback's budget conversion was undefined for huge factors** (`fallback_factor` 1e300, a valid finite setting): now saturated (`a4`).

**The command-line tool** has its own CTest entry, `cli` (`tests/test_cli.cpp`): it builds files and durable directories of every kind, runs the `hnsw-lite` program built with it on each, and checks every command's output and exit status (0, 1 for damaged or foreign input, 2 for usage errors), both export formats, that durable directories are byte for byte unchanged afterwards, and that no temporary copy remains.

The model-based test also showed two expected behaviors, now documented: results with equal distances may come in a different order in HNSW and Flat (and after `compact()`), and inner-product indexes whose vectors differ in length by orders of magnitude leave some vectors hard to reach.

A test also looped over `*f.search_by_id(...)` directly and read freed memory, failing at random (about 60% of runs): a range-based `for` destroys the temporary optional before the loop body. The test stores the result first now, and the [user guide](user-guide.md#searching-by-stored-id) warns about this trap.

Two test assumptions were also wrong and corrected: a zero vector is valid with cosine distance (as documented), and graphs with `M = 2` are poorly connected however they are built (about 89% of vectors reachable even one by one), so `b08` compares with one-by-one adds.

128. **Inner-product graphs fell apart.** The diversity rule compares a candidate's distance to a kept neighbor with its distance to the node; under inner product one large vector was "nearer" to almost everything, so nodes kept a link or two (mean degree 1.7, 88% unreachable on recommendation-like data, filtered graph searches finding half the right answers). Found by the profiling benchmark's graph health report. Fixed by comparing angles and filling short lists; `inner_product_graph_stays_connected` fails on the old code (degree 2.5, filtered recall 0.712).
129. **Group-by with several documents per group ranked the whole collection.** About one query a second at 300,000 documents. Found by profiling; fixed by filling groups from their members (`co24_group_fill_is_exact_per_group`).
130. **One writer stalled every reader** (reads fell 93-fold): an insertion held the write lock for its whole search. Found by profiling; fixed by deciding insertions under the shared lock.
131. **A decided update's repair could be applied wrongly** (found by `r12_snapshots_taken_during_writes`, failing on every run, during development of the above). A removed node's slot, taken by the new version, made a neighbor's list name a live node where the plan had seen a removed one; the list was unchanged, its meaning was not. Reused decisions now also require that no list read names the new slot. The differential test `planned_writes_equal_direct_writes` (every change, 12 configurations) catches it, fails with the check removed, and nothing before compared the two paths: replay uses the same public methods.

132. **A batch of decided insertions wrote past a visited list.** Deciding links reads a visited list sized by the nodes stored; a plan's node is one beyond them, a batch's up to 256 beyond, and the search marks the node it leaves out. Sized for the single plan, the batched compact corrupted the heap on its first run that reached it (found by the experiment that checked the batched path ran at all: the first version took the old path for L2 and inner product, which keep no separate originals, and its result matched the old one exactly). The list now covers the node's own slot.
133. **The coverage job ran out of time** (60 minutes) with every finished test passing: unoptimized, instrumented and with atomic counters for the threaded tests, the suite runs about 50 times slower than in Release, and the tests added with planned insertions and parallel compaction (about a tenth of the suite's time) took it past the limit. Its limit is now 120 minutes; CTest sets no limit per test (the project calls `enable_testing()` without `include(CTest)`), so no single slow group can fail on its own.
134. **A checkpoint raced a status read** (found by ThreadSanitizer in CI, in `mt05_the_background_thread`; present since collections gained background maintenance). `Collection::checkpoint()` replaces the log's writer while holding only the shared lock, which keeps changes out but not readers, and `maintenance_status()` and `maintain()` read the writer under the shared lock too. They now take the checkpoint mutex first, as `checkpoint()` does; `mt08_status_read_while_checkpointing` reproduces the race on the former code every run.
135. **A test removed a file it still had open** (`co25`, on Windows only: removing an open file fails there). The test now closes the file first.
136. **The former batch path went untested** (found by the coverage job: lines 98.7%, branches 96.5%). Once `add_batch` linked its batches alongside searches, the former all-exclusive path (still the reference the tests switch to, linking on several threads with per-node locks, and undoing a failed batch with `roll_back_batch`) was no longer run by any test. `b11` now runs on both paths, with the former's repeated-ID and cancellation cases, and `b20` builds with the former path on four threads, its exact searches compared with the new path's; two conditions that could never be false were removed from the new path, and tests cover `among` stopped by a deadline, groups by integer and boolean fields, and a sparse `among` with a filter and predicate.
137. **A damaged record length silently cut off the log.** A record's checksum does not cover its length, so a length damaged to point past the end of the file looked like a torn write, and opening deleted that record and every one after it. Found by flipping each bit of a middle record's length: 17 of 32 lost data. (`wl03` tried only a length above the 1 GiB limit.) Before taking a record for a torn one, reading now looks for a complete valid record after it, which a crash cannot leave. Tests `wl20`, `wl21`, `du22`.
138. **A refused creation left a durable directory that could never be opened.** `DURABLE`, which marks a directory as complete, was written before the index was even constructed. It is now written last. Test `du23`.
139. **A checkpoint did not heal a log that failed while its segment was empty:** the snapshot for that point already existed, so it returned at once. It now restarts the segment first. Tests `wl22`, `du24`.

**Found while building the features after 0.4.1:**

140. **A collection's changes could wait forever behind searches.** With searches overlapping without a pause, a waiting `add` or `upsert` never got the lock. The lock is now fair both ways. Found by a benchmark that never ended.
141. **Collections with more than 4 GB of vectors could not be saved.** One length was 32 bits, so `save()` and checkpoints threw. Larger parts are now written in a form with a 64-bit length; smaller ones are written as before.
142. **A reloaded collection forgot its codec's settings,** so `maintain()` never checked it for drift. Test `nv06`.
143. **Python: a list of IDs on both sides of 2^63 was refused,** as NumPy makes floats of it; IDs of string keys are such numbers. Test `test_ids_on_both_sides_of_two_to_the_63`.
144. **Mistakes in new code that only tests under load, sanitizers or another system showed:** the server could lose a wake-up between two threads and then never answer (`sv10`, one run in some twenty); it froze for good when the system refused a single datagram, and never started on Windows, as Winsock was started after its first socket was opened (both found by running the Windows build's tests under Wine); and the Python module returned a collection through the wrong kind of pointer, which corrupted memory without a compiler warning.
145. **A damaged collection or sparse index could fail to load with the wrong error.** Metadata fields without a name, or two of one name, behind right checksums threw `std::invalid_argument` instead of `FormatError`. Tests `tn10`, `sp44`.

## Adversarial tests

`tests/test_adversarial.cpp` is a separate program (CTest entry `adversarial`) that tries to break the library, as a careless caller or an attacker might. Every test asserts a precise outcome: a clean exception, a bounded result, unchanged state, or memory that does not grow.

```bash
./build/test_adversarial              # all 20 tests
./build/test_adversarial b4_          # the tests whose names contain "b4_"
```

| Category | Tests | What they attack |
|---|---|---|
| A. Absurd sizes | `a1`–`a7` | `k`, `ef` and limits near 2^64 (results bounded by what is stored, nothing reserved); dimensions of 0, above `kMaxDim` and near 2^64 (refused before allocating); a 1 MB keyword, 3,000 fields, 10,000 tags; absurd planner settings (`fallback_factor` 1e300, the largest double) and values near float's limit through RaBitQ and SQ8, never a NaN distance (`a4`); group-by with `groups` and `per_group` near 2^64, one candidate, a 100,000-character field name (`a5`); recommendations from 5,000 repeated examples with k of 2^64 - 1 (`a6`); geo filters with radii of 1e300 and the largest double, coordinates at the limits, the whole planet and a one-point box (`a7`) |
| B. Leaks and growth | `b1`–`b5` | Building and destroying every kind of index and collection; 300 rounds of rejected operations; 200 durable open/close cycles (open files counted); keyword churn with unique values (the dictionary must forget them); save and load cycles. Resident memory is measured on Linux and must stay flat; under AddressSanitizer, LeakSanitizer checks instead |
| C. Hostile numbers | `c1`–`c3` | NaN and infinity in every input; values near the float maximum on every metric (no NaN, infinities sorted last); zero vectors under cosine, denormals, 2,000 identical vectors |
| D. Structural abuse | `d1`–`d3` | Filters nested 100,000 deep (refused at 256, no stack overflow), 100,000-value lists and 50,000-tag conditions; every operation on empty and emptied indexes; writes from inside a search predicate (refused) |
| E. Corrupt files | `e1` | About 3,900 truncated or byte-flipped files across five formats (HNSW, flat, sparse, collection, and a codes-only RaBitQ index, which is also searched whenever a damaged file loads): each refused cleanly |
| F. Concurrency | `f1` | Eight threads mixing every operation at once; then a healthy graph and every remaining id findable |

CI runs it in every platform job, under AddressSanitizer, UBSan and LeakSanitizer (with leak detection), and its concurrency tests (`f1`, `d3`) under ThreadSanitizer.

**What it found:** the library withstood every attack. One consequence of a deliberate design was made explicit: any finite float is accepted and overflowing distances become infinity, so in an L2 or inner-product graph a vector with components near 3e38 ties all its distances at infinity and graph search may not reach it (exact search does; see the limits in the [developer reference](developer-reference.md#11-limits-at-a-glance)). `c2` checks the contract: no NaN anywhere, infinities sorted last, exact search finding the vector.

## Race-condition tests

`tests/test_races.cpp` (CTest entry `races`) makes threads collide deliberately on every kind of shared state. A race depends on timing, so a test can pass a thousand times and still hide one: these tests are meant to run under ThreadSanitizer, which reports any unsynchronized access even when the timing worked out. Without it they still check that results stay consistent. Each test runs for `RACE_MS` milliseconds (400 by default; CI uses 1,500).

```bash
cmake -B build-tsan -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS=-fsanitize=thread -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
cmake --build build-tsan --target test_races
RACE_MS=1500 ./build-tsan/test_races
```

| Test | Collision |
|---|---|
| `r01` | `set_ttl` and `set_string_ids` changing while keyed writes, reads, removals, `remove_expired` and searches run |
| `r02` | Background maintenance while its policy changes and writes and searches continue; the collection destroyed mid-maintenance |
| `r03` | A durable collection: concurrent writes, checkpoints, maintenance and searches |
| `r04` | `set_planner_params` and `set_auto_compact` while searches and writes read them |
| `r05` | The shared thread pool: parallel batch searches from several threads, parallel batch inserts, `reorder()` |
| `r06` | Hybrid search (with modifiers) while both the dense and the sparse index change |
| `r07` | IVF lists retrained and a codec trained automatically by inserts, while searches run |
| `r08` | A sparse index: adds, removes, searches and save/load at once |
| `r09` | Cancellation and deadlines fired from other threads during `compact`, `reorder` and `rebuild` |
| `r10` | One `DiskIndex` file, two open instances, many threads searching (with and without a filter): concurrent results must equal the sequential ones |
| `r11` | `remove_where` and `set_metadata_where` sweeping the collection while keyed writes, reads, filtered counts and filtered searches run |
| `r12` | Snapshots (`save`) of a collection and a flat index taken while writers run: each must load back internally consistent |
| `r13` | Full collection scans, a page at a time, while writers add, update and remove documents: always ascending, never a duplicate or a half-written document, and every document the writers never touch listed exactly once per scan |
| `r14` | Facets (over everything, a filter, and given IDs) on an HNSW index and a collection while writers change indexed metadata: every result consistent (the counts plus the documents without the field make the total) |
| `r15` | Filtered searches falling back to exact scans while writers change the filtered field and a thread compacts a codes-only RaBitQ index (codes copied, never re-encoded), with readers sharing a half-precision disk index: every result inside its filter (checked against a field no write changes), no NaN |
| `r16` | `search_groups` while writers change documents and the group field: every hit holds its group's value (a field no write changes, checked from the ID; and the changing one, read with the hit under the same lock) |
| `r17` | `recommend` while writers update, remove and re-add the example documents: a removed example is refused as unknown (correct); never an example in the results, never a NaN distance |
| `r18` | Geo-filtered searches while writers move documents: every result inside its box (a pair of coordinates no write changes, checked from the ID) |

**What they found:** three data races, all in the collection's runtime settings (`r01`). `set_ttl()` and `set_string_ids()` wrote the settings under the collection's lock, while keyed operations, the preparation of every document and `remove_expired()` read them without it; the setters also read each other's setting before locking. Every test passed on its results; only ThreadSanitizer saw them. Each operation now reads one snapshot of the settings under the lock, and `options()` returns a copy taken under the lock. Tests `r02` to `r18` found no race: maintenance, durability, setters, the thread pool, hybrid search, training, sparse indexes, cancellation, shared disk indexes, bulk changes and snapshots were clean under deliberate collision.

**Beyond threads in one process.** Two Python tests cover what ThreadSanitizer cannot see: `test_python_threads_run_in_parallel_safely` (eight Python threads in the C++ code at once, since the bindings release the GIL) and `test_durable_directory_is_locked_across_processes` (a second process is refused a durable directory another holds; killing the holder releases the lock, as `flock` and `LockFileEx` are released by the operating system, and its acknowledged write survives).

**Nightly.** The nightly workflow runs the adversarial tests three times under AddressSanitizer, UBSan and LeakSanitizer, and the race tests three times at 5 seconds per test under ThreadSanitizer, with the adversarial concurrency tests five times: races are probabilistic, and more runs see more interleavings.

**What these tests cannot show.** ThreadSanitizer finds data races, not logic races (a check and an action each properly locked, with the state changing between them): only the tests' consistency checks catch those. Each run sees only the interleavings that happen during it. ThreadSanitizer runs on x86 Linux; the ARM jobs run the tests without race detection.

## Continuous integration

Every change is built and tested automatically by GitHub Actions ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)).

**When it runs:**

- On every **pull request into `master`**, and again on every new push to that pull request, so changes are checked before they are merged.
- On every **push to `master`**, to confirm the merged result.
- **Manually**, from the Actions tab with "Run workflow".

It does not run on pushes to a branch without a pull request; that would run everything twice once a pull request exists. To get feedback early, open a **draft pull request** as soon as the branch is created. A newer run for the same branch cancels an older one that is still running.

**Documentation-only changes skip the builds.** A first job, *Detect changes*, lists the files a pull request (or push) changes, using [classify_changes.sh](../.github/scripts/classify_changes.sh). Documentation is `docs/`, any `.md` file and `LICENSE`; everything else is code, including the workflows themselves. The builds and tests below run only when code changed; the *Documentation links* job runs only when documentation changed, checking every relative link and anchor in every Markdown file with [check_links.py](../.github/scripts/check_links.py) (run it locally from the repository root the same way). Skipped jobs count as passed. Manual runs, the first push of a branch, and any case where the base commit is unknown run everything.

**The one check to require** in branch protection (Settings, Branches, the rule for `master`, "Require status checks to pass") is **CI passed**: it passes when every job that ran succeeded, and fails if any job failed or was cancelled, including the change detection itself.

**What it runs when code changed (22 jobs in parallel):**

| Job | Build | What it adds |
|---|---|---|
| Linux / GCC | Release | Full test suite, plus both benchmarks as a smoke test |
| Linux / Clang | Release | Full test suite with a second compiler |
| macOS ARM / Apple Clang | Release | Full test suite on **real ARM hardware** (Apple Silicon, the `macos-15` runner: GitHub retired macOS 14 images on 2026-11-02), using the NEON kernels; then the Python package, as in the Python row, on the same machine. "CI passed" tolerates this job if GitHub had no macOS machine for it (it is then abandoned without running, and a warning says so) |
| Windows / MSVC | Release | Full test suite with Microsoft's compiler, including the MSVC-specific CPU detection |
| Windows / MinGW GCC | Release | Full test suite with the MinGW toolchain, including the out-of-memory tests on Windows |
| Linux / ASan + UBSan | Debug | Memory errors, leaks and undefined behavior (out-of-memory tests report SKIP) |
| Linux ARM64 / GCC (NEON) | Release | Full suite on ARM with GCC and libstdc++ (macOS covers ARM only with Apple's compiler and libc++) |
| Linux / Clang + libc++ | Release | Full suite against libc++, macOS's standard library; catches library differences quickly, like the saved-file portability bug |
| Linux / GCC 11 and Linux / Clang 14 | Release | The oldest compilers supported (Ubuntu 22.04; see [Getting started](getting-started.md#requirements)) |
| Linux / emulated Nehalem and Haswell | Release | The plain C++ and AVX2 distance code on emulated CPUs (QEMU), which GitHub's machines (AVX2 or better) never exercise; skips the two exhaustive file-corruption sweeps, the stress group and seven heavy measurement tests, which are slow under emulation |
| Linux / ThreadSanitizer | RelWithDebInfo | Data races in the concurrency, helpers, deletion, add_batch, codec, sq8, matryoshka, lean, review, codes_only, binary, pq, ivf, disk, health, upkeep, rebuild, wal, durable, sparse, collection, maintenance, presets, features, scoring, reorder, server, observe, multivector, tenants, named, mapped and tuning groups (33), plus the race tests and the adversarial concurrency tests |
| Linux / Fuzzing | Clang, libFuzzer | Every file loader fuzzed for 60 seconds ([fuzz.sh](../.github/scripts/fuzz.sh)) |
| Python (Linux, Windows, macOS; Python 3.9 and 3.13) | Release | The package built from source and its 51 pytest tests; on macOS these are steps of the macOS job, so that one scarce macOS machine is enough |
| Packaging | Release | `cmake --install` into a prefix, then `test_package` built against it with `find_package` (the build tree deleted first); `conan create` with C++20, which builds and runs `test_package` |
| Linux / Coverage | Debug | Line and branch coverage; fails if it drops below 99% of lines or 97% of branches, and uploads an HTML report |

Each job fails on its own, so one broken platform never hides the results of the others.

**Protecting `master`.** To make passing CI a requirement for merging: on GitHub, open **Settings → Branches → Add branch protection rule** for `master`, enable **Require status checks to pass before merging**, and select the CI jobs. Together with **Require a pull request before merging**, nothing reaches `master` without passing every platform.

### Nightly run

A second workflow, [nightly.yml](../.github/workflows/nightly.yml), runs every night at 02:00 UTC on `master`, and on demand from the Actions tab (**Nightly**, then **Run workflow**). It runs what pull requests skip to stay fast:

| Job | What it adds to the pull-request checks |
|---|---|
| Emulated Nehalem and Haswell, full suite | The two exhaustive file-corruption sweeps and the stress group, which pull requests skip under emulation |
| ASan + UBSan, full suite | The same as on pull requests, but checking `master` itself every night |
| ThreadSanitizer, full suite | Every test group, where pull requests check only the threaded groups |
| vcpkg port | The port in `ports/` installed from the checkout (debug and release, with vcpkg's own checks), then `test_package` built through vcpkg's toolchain |

**The report:** each run's page shows a table of job results, and for each job the distance code used, the totals, any failed tests and the first lines of any sanitizer report (made by [summarize_tests.sh](../.github/scripts/summarize_tests.sh)). Each job's full test log is attached as an artifact for 14 days. If any job fails, an issue labelled `nightly-failure` is opened, or, if one is already open, commented on, so a recurring failure produces one issue rather than one per night. Watching the repository on GitHub turns these into email notifications.

GitHub pauses scheduled workflows on public repositories after 60 days without activity (and emails a warning first); any commit restarts them.