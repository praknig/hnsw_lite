# Performance and tuning

Measured speed and recall, and how to choose settings for your data.

## Benchmarks

### Distance kernels

`bench/bench_distance.cpp` measures nanoseconds per squared-L2 call for each supported version. The vectors fit in the CPU cache, so this measures the math itself rather than memory speed. Build in Release mode before running it.

Example results on an x86-64 machine with AVX-512 (your numbers will differ):

| Dimension | Scalar | AVX2 | AVX-512 |
|---|---|---|---|
| 128 | 54.8 ns | 8.0 ns (6.8x) | 6.9 ns (7.9x) |
| 768 | 446.6 ns | 48.5 ns (9.2x) | 36.3 ns (12.3x) |
| 1536 | 905.4 ns | 102.1 ns (8.9x) | 72.7 ns (12.5x) |

The speedups come from two sources: wider instructions, and the 4 independent running sums, which the scalar loop cannot use because the compiler is not allowed to reorder float additions on its own.

### Search: Flat vs. HNSW

`bench/bench_search.cpp` builds both indexes on clustered synthetic data, uses `FlatIndex` results as ground truth, and measures queries per second and recall@10 for several `ef` values.

Example results: 50,000 vectors, 128 dimensions, L2, `M = 16`, `ef_construction = 200`, one CPU core with AVX-512 (your numbers will differ):

| Index | ef | Queries/s | Recall@10 | Speedup vs. Flat |
|---|---|---|---|---|
| Flat | - | 672 | 1.000 | 1.0x |
| HNSW | 10 | 40,965 | 0.788 | 61.0x |
| HNSW | 20 | 29,619 | 0.921 | 44.1x |
| HNSW | 40 | 13,749 | 0.984 | 20.5x |
| HNSW | 80 | 9,156 | 0.998 | 13.6x |
| HNSW | 160 | 7,059 | 0.999 | 10.5x |
| HNSW | 320 | 5,057 | 1.000 | 7.5x |

Build time: 0.02 s for Flat, 8.6 s for HNSW.

`ef` is the speed–accuracy dial: small values are very fast but miss some neighbors; around `ef = 80` HNSW is over 13x faster than exact search while finding 99.8% of the true neighbors. The gap grows with the number of vectors, because Flat's cost grows linearly while HNSW's grows roughly logarithmically.

## Profiling review (complexity and hot paths)

Every workload was profiled with Callgrind (instruction counts: deterministic, unaffected by other load) and the source searched for patterns that scale badly. Each change below was kept only if it measured better, and checked to give the same results as before.

| Area | What was wrong | Change | Measured |
|---|---|---|---|
| Writes to collections and sparse indexes | `v.reserve(v.size() + 1)` before each insertion allocates exactly one more slot, so every insertion copied the whole array, including every posting list a document touches: quadratic | Geometric growth (`reserve_one_more`) | 1.28x fewer instructions at 3,000 documents, growing with size |
| Bulk removals with payload indexes (`remove_where`, `remove_batch`) | Each removed row shifted whole posting lists: quadratic | Posting lists left alone during the batch, then rebuilt in one pass (O(rows + entries)); nothing allocates, since lists only shrink; batches under 32 rows keep the per-row path | 61x at 200,000 rows; a million rows in 0.23 s (about 30 s before) |
| Filters in exact scans | The filter tree walked once per row (about 145 instructions for two conditions) | Evaluated a column at a time into a bitmap, with the column's arrays held in locals and the operator as a branch-free mask; ranges, lists, tags and geo filters keep the row evaluator | Filtered searches 2.65x fewer instructions; about 29 per row |
| Hybrid fusion | Every candidate built as a full hit (metadata, text, key) in a hash map, then sorted | Candidates ranked as small records; full hits built only for those returned | Group-by 1.23x faster; results bit-identical |
| Checksums (every file) | CRC-32 one byte at a time, with a guard checked per call | Slicing-by-8 over tables built at compile time: the same CRC | Reading 3.07x fewer instructions |
| `in(...)` and tag filters, `has_all_tags`, tags on writing and loading | Repeats found by linear search: quadratic in the number of values (and on loading, in what a damaged file claims) | Sorting, or a sorted copy for lists over 16 values (shorter lists unchanged, without allocating) | `in` with 40,000 values 5.7x faster |

Tried and not kept: comparing the first value before `memcmp` in the check for duplicate vectors during graph building (no measurable change). What remains in graph building is the algorithm itself (search and distances), and in loading, the validation that refuses damaged files.

## Baseline for performance work (Phase 0)

Measured with `bench_baseline` (in [bench/](../bench)), which reports build time, index memory, and for `ef` from 16 to 256: queries per second (the median of 5 passes), p50 and p99 latency, and recall@10. hnswlib (header-only C++) was measured with identical data, settings (`M = 16`, `ef_construction = 200`, k = 10) and method; the comparison programs in [bench/](../bench) (`native.cpp`, `native_compare.cpp`) fetch hnswlib v0.8.0.

**Data:** 200,000 vectors of 128 dimensions, L2, 1,000 queries. Points come from 100 clusters in a 16-dimensional space, mapped into 128 dimensions with a little noise, because real embeddings vary along far fewer directions than their dimension. (Plain random noise in all 128 dimensions makes nearest neighbors nearly meaningless: both libraries then reach only 15% to 57% recall, so such data says nothing about either.)

**Machine:** one shared virtual core (Intel Xeon, 2.1 GHz), AVX-512, GCC, Release build, single-threaded.

| | hnsw-lite | hnswlib |
|---|---|---|
| Build | 40.2 s (4,972 vectors/s) | 40.5 s (4,937 vectors/s) |
| Index memory | 151 MiB | 144 MiB |

| `ef` | hnsw-lite queries/s | hnsw-lite recall@10 | hnswlib queries/s | hnswlib recall@10 |
|---|---|---|---|---|
| 16 | 37,922 | 0.953 | 32,290 | 0.955 |
| 32 | 20,667 | 0.993 | 14,603 | 0.994 |
| 64 | 11,309 | 1.000 | 11,457 | 1.000 |
| 128 | 6,542 | 1.000 | 6,315 | 1.000 |
| 256 | 3,435 | 1.000 | 3,828 | 1.000 |

**Reading these numbers:** the two libraries are level. Build time and recall match; search speed is within the machine's noise (below) at every `ef` but 32, where hnsw-lite measured 41% faster in this run, more than the noise explains; hnsw-lite uses about 5% more memory.

**Measurement noise:** on this shared machine, running the same program three times gave 18,759 to 24,773 queries per second (`ef = 64`, 50,000 vectors) and builds of 5.7 to 6.6 seconds: differences of up to 32%. That is far above the 5% gain an optimization must show to be kept, so **optimizations are judged on a quiet machine with dedicated cores**, with the baseline and the candidate run alternately several times and their medians compared.

### Running the baseline on real data

`bench_baseline --files` reads the standard `.fvecs` and `.ivecs` formats. For SIFT1M (1 million vectors of 128 dimensions, about 160 MB to download), on Windows:

```powershell
curl.exe -O ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzf sift.tar.gz
.\build\bench_baseline.exe --files sift\sift_base.fvecs sift\sift_query.fvecs sift\sift_groundtruth.ivecs l2 1000
```

Add `--threads=N` to any of these commands to build with `add_batch` on N threads (`--threads=0`: all cores) instead of adding vectors one by one; the header line shows which was used. The ground-truth file holds the exact nearest neighbors, so recall is measured without a brute-force search over a million vectors. Building the index takes several minutes on one thread.

## Tuning guide

### Flat or HNSW?

`FlatIndex` costs one distance computation per stored vector per query, so its speed falls in proportion to the collection's size: about 670 queries per second at 50,000 vectors of 128 dimensions on one core (table above). `HnswIndex` visits only a few hundred vectors per query, so it stays fast as the collection grows, at the cost of occasionally missing a true neighbor.

Use Flat when results must be exact, when the collection is small (up to about 10,000 vectors, it is fast enough and needs no building), or as ground truth to measure HNSW's recall on your own data. Use HNSW otherwise.

### HNSW build settings

| Setting | Default | Raise it to... | Lower it to... | Typical range |
|---|---|---|---|---|
| `M` | 16 | Improve recall on hard data (high dimensions, clustered data) | Save memory: each level-0 node uses `2 * M * 4` bytes of links | 8 to 48 |
| `ef_construction` | 200 | Build a better graph | Build faster | 100 to 400 |
| `repair_on_remove` | true | Keep recall high under heavy removal | Remove faster, if removals are rare or `compact()` is run often | |

Values of `M` below 8 leave parts of the graph poorly connected (at `M = 2`, tests find about 10% of vectors unreachable).

### The search setting: `ef`

`ef` is the number of candidates a search keeps. It must be at least `k`, and is raised to `k` automatically. From the benchmark above: `ef = 40` finds 98.4% of true neighbors, `ef = 80` finds 99.8%, and each doubling beyond that costs about a quarter of the speed (77% and then 72% of it in the table). Measure on your own data by comparing HNSW results with `FlatIndex` results for a few hundred queries, and choose the smallest `ef` that meets your recall target.

### Metric

Cosine and L2 need the least work per search. Inner product is not a true distance: on vectors of very different lengths, the graph needs more distance computations per query for the same recall (below). If lengths carry no meaning in your data, normalize the vectors and use cosine.

**Inner product with lengths that vary widely** (recommendations): neighbors are chosen by angle (see the architecture notes). Measured on 500,000 vectors of 256 dimensions: mean degree 1.5 → 16.7, recall@10 at `ef` 64 0.960 → 0.993, at `ef` 128 0.975 → 0.997; searches do more work on the healthy graph (about half the queries per second at the same `ef`) and building takes 2.3 times longer.

### Filters

- Repeat filters where you can: an index keeps the match lists of the last 8 until it changes, so that only the first search with a filter reads its columns. Measured on a million vectors of 128 dimensions (SIFT1M, `ef` 16, one thread), before and with the lists: 10% matching, 3.0 → 0.7 ms a search; 1%, 3.0 → 0.5 ms (and recall@10 0.75 → 1.00, being counted and scanned). A filter used once costs what it did, about 6 ms there for a range on a field without a payload index.
- The planner's defaults (exact scan for at most 2,000 matches or 1% of vectors, or 3% and 50,000 once counted) suit most data. On very large indexes, lower `max_exact_fraction`: 1% of 100 million vectors is a million distance computations.
- Call `create_payload_index(field)` for keyword, boolean or tag fields you filter or facet on often: the planner counts matches exactly, and selective filters and facets read only the matching rows. **Posting lists** (with `create_payload_index`): for each value of an indexed keyword, boolean or tag field, the sorted rows holding it, kept with the counts. Filters of equality, `in` and tag conditions (and their `and`/`or`) read them instead of every row: measured on 300,000 documents with a filter matching 0.1%, counting matches 555× faster, a filtered search 158×, facets with the filter 65×, facets over everything 1,532×.
- Prefer `in` and `has_any_tag` over long chains of `||`: they are evaluated in one step.
- `SearchStats` shows what the planner chose and how much work the search did; use it to check a slow query.

### Removals and `compact()`

Removed HNSW slots are reused by later inserts, so memory stays bounded by the peak number of vectors. Graph repair keeps recall high, but after a large share of the index has been replaced (say a third), `compact()` restores the best graph quality and returns memory. It takes about as long as building the index.

### Batch search

`search_batch` with `threads = 0` uses one thread per CPU core. For `FlatIndex`, batches are also faster per query on one thread, because each stored vector loaded into the cache is compared with 16 queries at once.

### Compression

Measured recall@10 on synthetic clustered data (see the `sq8`, `binary`, `pq` and `codes_only` test groups). Code distances use SIMD kernels (AVX2, AVX-512, NEON). `bench_codecs [dimension]` times them against full-precision distances. Measured on a Windows desktop PC (AVX2, MinGW GCC, Release build), 768 dimensions, nanoseconds per distance:

| Kernels | Float L2 | SQ8 L2 | SQ8 dot | Binary |
|---|---|---|---|---|
| Plain C++ | 467 | 471 | 459 | 4,169 |
| AVX2 | 149 | 93 | 79 | 99 |

With AVX2, SQ8 distances were 1.6 to 1.9 times faster than full-precision ones and binary distances 1.5 times faster, while reading 4 and 32 times less memory.

**Integer kernels for SQ8 (inner product and cosine).** These distances run in integer SIMD: the query's weights are quantized to integers in [-63, 63] once per search, and the codes multiply them 32 at a time (AVX2's `vpmaddubsw`; 64 with AVX-512BW, 16 with NEON). The sums are exact, so results are identical on every CPU. Nanoseconds per distance with `bench_codecs` (Release build, a shared 2.1 GHz Xeon; 20,000 vectors visited in order):

| Dimensions | Kernels | Float L2 | SQ8 dot (floats) | SQ8 dot (integers) | Faster by |
|---|---|---|---|---|---|
| 128 | AVX2 | 23.4 | 19.9 | **10.3** | 1.9× |
| 128 | AVX-512 | 22.5 | 14.3 | **8.2** | 1.7× |
| 768 | AVX2 | 644.9 | 127.6 | **44.4** | 2.9× |
| 768 | AVX-512 | 473.2 | 55.5 | **28.7** | 1.9× |

A whole search gains less, as graph traversal and memory access take the rest of the time: on 8,000 vectors of 384 dimensions (cosine, SQ8, re-ranked), a search took 164 µs against 219 µs with float SQ8 kernels, **1.33× faster**. Re-ranked recall is unchanged; searches over codes alone moved by -0.005 to +0.002 (the quantized weights add at most max|weight| / 126 per code unit to a distance). L2 distances stay in floating point: an exact integer form needs a per-vector term the file format does not store.

| Setting | Recall@10 | Memory for vectors |
|---|---|---|
| Full precision (HNSW, `ef` 64) | 0.94 to 0.99 | 4 bytes per dimension |
| SQ8, re-ranked (default) | the same as full precision | 5 bytes per dimension (codes and floats) |
| SQ8, codes only (`keep_full_vectors = false`) | 0.967 to 0.978 (up to 1.7% lower) | 1 byte per dimension |
| Binary, re-ranked, Flat `rerank_factor` 32 or HNSW `ef` 400 | 0.96 to 0.99 | 4 bytes and 1 bit per dimension |
| Binary, re-ranked with the defaults (`rerank_factor` 4, `ef` 64) | 0.63 to 0.79 | the same |
| Binary, codes only | 0.34 to 0.39: not recommended | 1 bit per dimension |
| PQ (8 dimensions per part), re-ranked: Flat `rerank_factor` 16, HNSW `ef` 200 | 0.89 to 0.97 | 4 bytes per dimension plus 1 byte per part |
| PQ, codes only | 0.31 to 0.40 on this test data | 1 byte per part (32 times smaller by default) |

- **SQ8** is the safe choice: re-ranked, it matches full precision; with codes only it saves three quarters of the vector memory for up to 1.7% recall.
- **Binary codes** need a large re-ranking budget: a `rerank_factor` of 16 to 32 for Flat, a larger `ef` for HNSW. Keep the full vectors with them.
- **PQ** gives the smallest codes for a given recall once re-ranked with a generous budget; choose more parts (`pq_subspaces`) for better recall. Its training (k-means) is slower than SQ8's.
- **Matryoshka truncation** (`truncate_to`) cuts the cost of every distance in proportion, for embeddings trained for it; add `keep_full_vectors = false` to save the memory too.
- With codes only, training is final: train on a representative sample (`train_after`).

**Small codes.** Recall@10 of searches over codes alone (`keep_full_vectors = false`, cosine, 5,000 vectors). "Embedding-like" vectors have 20 to 40 real dimensions plus a little noise, as embeddings do; "unstructured" ones have noise in every dimension, the hardest case:

| Codec | Smaller than floats | Embedding-like, 96 / 384 / 768 dim. | Unstructured, 96 / 384 / 768 dim. |
|---|---|---|---|
| SQ8 | 4x | 0.97 / 0.98 / 0.98 | 0.96 / 0.93 / 0.92 |
| RaBitQ4 (4 bits) | 8x | 0.93 / 0.93 / 0.95 | 0.80 / 0.80 / 0.80 |
| PQ4, one part per dimension | 8x | 0.80 / 0.86 / 0.89 | 0.62 / 0.64 / 0.65 |
| RaBitQ2 (2 bits) | 16x | 0.71 / 0.81 / 0.83 | 0.49 / 0.47 / 0.48 |
| RaBitQ (1 bit) | 32x | 0.53 / 0.66 / 0.71 | 0.27 / 0.28 / 0.30 |

With re-ranking (the default, which keeps the float vectors), RaBitQ4 found 98% to 100% on every kind of data tried. The hardest for codes alone were tight clusters with noise in every dimension: there RaBitQ4 found 66% to 73% (12 datasets of 4,000 vectors, 96 dimensions).

### Inverted file (IVF)

Measured on noisy synthetic data (5,000 vectors of 32 dimensions in 40 clusters, 64 lists; test `i04`):

| Probes | Vectors scanned | Recall@10 |
|---|---|---|
| 1 | 1.5% | 0.16 |
| 4 | 6% | 0.40 |
| 16 | 25% | 0.81 |
| 64 (all) | 100% | 1.00 (exact) |

Scan time grows with the share scanned, so probes trade speed for recall; real embeddings cluster better than this data and usually need fewer. IVF-PQ (32 lists, PQ re-ranked with `rerank_factor` 16) reached 0.56 at 8 probes and 0.87 with all lists probed, the same as PQ alone. Measure on your data: start with `lists` near the square root of the number of vectors and raise `probes` until recall suffices.

### Disk-based index

Measured on 5,000 clustered vectors of 32 dimensions (R 32; tests `dk09` and `dk15`; reads counted, not timed):

| `L` (W 4) | Nodes read per query | Rounds | Recall@10 |
|---|---|---|---|
| 20 | 30 (0.6%) | 9 | 0.86 |
| 50 | 56 (1.1%) | 16 | 0.98 |
| 100 | 105 (2.1%) | 27 | 1.00 |

Each node read is one 4 KB block. `W` 1 needed 52 rounds at `L` 50 for the same reads: on storage with high latency, a larger `W` cuts waiting, and with `DiskOpenOptions::io_threads` the reads of a round also overlap. With a simulated 3 ms per read and W 4, five searches (60 rounds) took 679 ms with reads one after another and 194 ms with 4 reading threads (test `dk26`): about one latency per round, 3.5 times faster. Search time is roughly reads times the storage's latency (unless cached by the operating system), so measure on your storage. The navigation codes matter: with one PQ part per 8 dimensions instead of 2, recall at `L` 50 fell from 0.98 to 0.71 for the same reads.

### Durability

`bench_durability [count] [directory]` times additions without durability and in each mode. Measured on a virtual disk (2,000 additions of 64 dimensions): not durable 10,013 per second, `Buffered` 9,726, `Grouped` 8,863, `Synced` 4,222. The difference is the cost of a flush, which on real disks is 0.1 to several milliseconds: `Synced` can then be 10 to 50 times slower, while `Grouped` stays close to `Buffered`. Run it on the disk you will use.

### Writes alongside searches

A writer holds the exclusive lock only to link, not to find and choose neighbors (see the architecture notes). Measured with Callgrind (deterministic instruction counts), 1,000 changes on 10,000 vectors of 64 dimensions:

| Operation | Under the write lock, before | Under the write lock, now | Total work |
|---|---|---|---|
| add | 432M instructions | 12M | unchanged |
| upsert (an update) | 1,008M | 39M | unchanged (the plan's extra work is paid for by the copy check, which made updates 15% cheaper) |

Searches wait for a writer only that long. Measured on an Intel Core i9-13900H laptop (6 performance and 8 efficiency cores, 20 threads), Windows, GCC 16, 1,000,000 vectors of 128 dimensions, `ef` 64, with planning off (the former behavior: the insertion holds the write lock throughout) and on, in the same run:

| Readers | Writer | Reads/s, before → now | Read p99, before → now | Writes/s, before → now |
|---|---|---|---|---|
| 1 | upserting | 422 → 2,559 | 47.7 ms → 2.5 ms | 794 → 649 |
| 1 | adding | 489 → 1,925 | 35.4 ms → 3.8 ms | 971 → 718 |
| 10 | upserting | 2,779 → 5,694 | 29.9 ms → 6.8 ms | 465 → 192 |
| 10 | adding | 1,355 → 11,368 | 154.7 ms → 2.2 ms | 2,374 → 460 |
| 19 | upserting | 5,447 → 16,666 | 21.8 ms → 4.1 ms | 1,369 → 211 |
| 19 | adding | 5,363 → 15,746 | 71.6 ms → 4.8 ms | 2,506 → 317 |

Readers alone: 3,506 reads/s on one thread, 85,091 on 19. Readers gain 2 to 8 times, and their worst-case latency falls 4 to 70 times. Writes go slower with many readers: before, the writer was fast because it kept the readers out; now it competes with them for the cores. For read-heavy use that is the right trade; a write-heavy workload under heavy reading is the next thing to tune.


**Collections.** A collection's `add` and `upsert` decide the dense side's links under the collection's shared lock too, and hold it exclusively only to apply the document to every side. Measured on one shared virtual core, a collection of 20,000 documents of 128 dimensions (cosine) with text, 2,000 writes each, timing the exclusive section directly, planning off (the former behavior) and on:

| Write | Held exclusively, before → now | Total cost per write, before → now |
|---|---|---|
| A new document | 0.652 ms → 0.134 ms (4.9 times less) | 0.656 ms → 0.637 ms (the same) |
| An update of a document | 1.338 ms → 0.156 ms (8.6 times less) | 1.344 ms → 1.944 ms (45% more) |

Searches wait 5 to 9 times less during collection writes. Additions get it for nothing; an update pays 45% more in all, because its plan also simulates the repair of the old version's neighbors ahead of time (as `HnswIndex::upsert` has since its insertions were split): a single writer making updates as fast as it can is slower, and readers alongside it are much faster. Making that simulation cheaper is on the roadmap.

**Batches.** `add_batch` stores its vectors pending, decides their links between short exclusive steps and publishes them together. Measured on one shared virtual core, 5,000 vectors of 128 dimensions added to an index of 50,000, timing every exclusive hold of the lock:

| `add_batch` | Batch | Exclusive holds | Longest a search can wait | Exclusive in all |
|---|---|---|---|---|
| Former, 1 thread | 4,939 ms | 1 | 4,939 ms | 4,939 ms |
| Now, 1 thread | 4,941 ms | 5,003 | 3.3 ms | 1,021 ms |
| Former, 4 threads | 4,764 ms | 1 | 4,764 ms | 4,764 ms |
| Now, 4 threads | 5,833 ms | 23 | 71 ms (a chunk of up to 256) | 1,258 ms |

Searches wait 67 to 1,500 times less. When this was measured, links were applied on one thread (about a fifth of the work here); they are applied on the batch's threads since. A bulk-load mode for batches nobody searches alongside is on the roadmap.

### Group-by

Filling groups by searching among each group's members, instead of widening the whole search until every group is full (50,000 chunks in documents of 8, a payload index on the document field; one shared virtual core):

| | 2 per group | 3 per group | 5 per group |
|---|---|---|---|
| chunks of a document together, before / now | 2,054 / 2,088 q/s | 1,414 / 1,335 | 1,026 / 987 |
| chunks scattered (as real documents are), before / now | 11.4 / 1,315 q/s | 9.0 / 877 | 7.6 / 366 |

On the same laptop, a collection of 300,000 chunks (384 dimensions, documents of 8 chunks whose topics differ, a payload index on the document field), group-by queries per second, before → now: 10 groups of 1: 1,350 → 4,309; of 2: 0.8 → 675; of 3: 1.0 → 495; of 5: 0.7 → 323; 50 groups of 3: 0.7 → 119. Grouping by a field with very large groups (`category`, tens of thousands of documents each) falls back to the filtered search beyond 4,096 members: 6.1 → 4.3 queries per second, slow before and after.

### The search loop

Profiled with Callgrind (exact instruction counts), 2,000 searches of 20,000 vectors of 128 dimensions with low intrinsic dimension (`ef` 64, 408 distances and 64 nodes expanded per query): only 30% of a search was distance arithmetic; the rest was the loop's bookkeeping, about 200 instructions per distance. Three changes, each giving the same results (532,800 results across metrics, codecs, `k` and filters compared bit for bit before and after):

| Change | Instructions |
|---|---|
| No level check per neighbor on level 0 (a node's level is never below 0); also one random memory read fewer per neighbor examined, about 2,000 per query | -5.0% |
| The candidate heap's storage kept per thread between searches (no regrowing from nothing) | -1.6% |
| Only the order the caller needs: the best `k` sorted, or none when re-ranking (which sorts again) | -2.4% |
| **Together** | **-8.7%** |

Comparing candidates as single 64-bit keys (the same order) saved 0.5% here; it came later with a heap written for them, together with a search loop for each kind of code, smaller visited lists, SIMD tails and hardware CRC-32. Beyond this, the cost at scale is memory: links, visited marks and vectors read at random; prefetching and layout were the next levers, and both are done since (see [Links beside their vectors](#links-beside-their-vectors)).

**Batches and thread counts.** `search_batch` hands queries to the pool's threads through one atomic counter. Asking for another thread count than the last call rebuilds the pool, which costs milliseconds on Windows: in a benchmark that varies the count on every short run, that is what scaling looks like it stops at. Keep the count the same across calls (0, the default, is one per hardware thread).

On the Intel Core i9-13900H laptop (6 performance and 8 efficiency cores, 20 threads), Windows, GCC 16, single-thread search at `ef` 64 with identical recall and distances per query: 12% faster on 2,000,000 vectors of 96 dimensions and 18% faster on 1,000,000 of 384 (15 to 19% once the machine's own speed, measured by an unchanged exact search, is accounted for). The gain is larger than the instruction count's because the level check skipped on level 0 was also a random memory read.

### Asking for a recall

`target_recall` against real queries (SIFT1M, GloVe-100 with 1.18M vectors, Fashion-MNIST; `M` 16, `ef_construction` 200; 2,000 queries other than those measured with; one thread). First with no queries given, before and after its made-up ones became as hard as real ones (they were points halfway between neighbors, far too easy):

| Asked for 0.95 | Before | Now |
|---|---|---|
| SIFT1M, k = 1 / 10 | 0.65 / 0.86 | 0.97 / 0.95 |
| GloVe, k = 1 / 10 | 0.88 / 0.86 | 0.97 / 0.96 |
| Fashion-MNIST, k = 1 / 10 | 0.82 / 0.93 | 0.99 / 0.99 |

Searches that were falling short now do more work. On GloVe it is about twice what is needed: give `tune_ef` real queries. Then (300 of them) each search also stops by distance rather than when a beam is full, where that is measured to be cheaper; k = 10:

| | Best `ef` for the target | Stopping by distance |
|---|---|---|
| SIFT1M, 0.95 | recall 0.952, 1,157 distances, 142 us | 0.953, 1,054, 116 us |
| SIFT1M, 0.99 | 0.989, 2,429, 414 us | 0.993, 2,283, 324 us |
| GloVe, 0.95 | 0.928, 9,721, 1,016 us | 0.939, 7,106, 632 us |
| Fashion-MNIST, 0.99 | 0.995, 405, 154 us | 0.994, 313, 116 us |

(The times are from a shared cloud machine: compare the distances first.)

**Tried and not kept.** Abandoning a distance halfway once it exceeds the limit: in graph searches few can be (under 10% at half the dimensions), and SIFT1M got slower; exact scans gained 5% at 128 dimensions and 20% at 784, for more code in every kernel. A denser table than `std::unordered_map` for the IDs of collections, sparse and multivector indexes: 35 bytes less per document of a kilobyte or more.

### Links beside their vectors

`HnswParams::colocate_links` puts each vector's level-0 links right after it. The idea is that a search finds a node's links on the page its vector already brought in. Measured on one machine (k = 10, `ef` 64, one thread), alternating between the two arrangements of the same index: 77.2 against 77.2 us a query at 100,000 vectors of 128 dimensions, and 102 to 137 us either way at 20,000 of 768. The search already prefetches both the links and the vectors, so there is no wait left to save at these sizes. It stays off by default; try it (`HnswIndex::colocate_links(true)` on a loaded index) where an index is far larger than the processor's caches.

### Compaction

`compact()` decides links in parallel batches (see the architecture notes): 93 to 95% of its work is parallel, so expect about 6x on 8 threads and 9x on 20 against the former single thread (205 s for a million 128-dimensional vectors in the profiling report). `OperationOptions::threads` limits it; the result is the same whatever the number.

Measured on the same laptop (20 threads) after removing 39% of the vectors, before → now: 2,000,000 x 96: 414 s → 133 s; 1,000,000 x 384: 527 s → 108 s; 250,000 x 1536: 215 s → 62 s (3.1 to 4.9 times faster; the efficiency cores and memory bandwidth keep it below the ideal).

### Filtered search: the beam multiplier

Above ACORN's range (from 20% of matches up, `PlannerParams::acorn_below`), a filtered graph search widens its beam by `1 / selectivity`, capped by `max_ef_multiplier` (default 32). That is at most 5 times, so the cap matters only if set below 5, if `acorn_below` is lowered, or for the graph search that takes over when ACORN finds too few matches. The search already explores until it has enough *matching* results, so widening matters only where the graph is hard to navigate. Measured, recall@10 and time per query at 30% selectivity (50,000 vectors; 30,000 for 384 dimensions):

| Data | Multiplier 1 | 2 | default |
|---|---|---|---|
| clustered, low intrinsic dimension (like real embeddings), 128-d | 1.000, 0.16 ms | 1.000, 0.26 ms | 1.000, 0.38 ms |
| harder 384-d cosine, filter correlated with clusters | 0.996, 0.33 ms | 0.998, 0.40 ms | 0.999, 0.56 ms |
| uniform random 32-d (the hardest case) | 0.976, 0.21 ms | 0.997, 0.36 ms | 1.000, 0.59 ms |

At 1%, 3% and 10% the multiplier changed nothing measurable (there the planner scans exactly or searches with ACORN, whose beam is widened by `acorn_ef_multiplier` instead). The default favors recall; on data like real embeddings, `max_ef_multiplier = 2` (per search through `SearchOptions::planner`, or per index) is about 1.5 times faster for the same recall, and 1 (no widening) 2.4 times: measure on yours. Where a filter is correlated with the data and its matches lie away from the query, the search usually starts among the matches (`correlation_below`). One that still exhausts its budget scans the matches exactly (correct, and bounded at about twice the cost of scanning them directly), which can be slow on large indexes.

### Build type

Always measure Release builds. Debug builds are many times slower.
