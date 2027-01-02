# Real-dataset comparisons

hnsw-lite against other vector search libraries on standard ann-benchmarks datasets, whose files include the exact neighbors of every query. Published every week by `.github/workflows/real-benchmarks.yml` from `bench/python/compare.py` and `bench/python/concurrent_load.py` ([methodology](https://github.com/praknig/hnsw_lite/blob/master/docs/benchmarks.md)). Graph libraries share M and ef_construction; each library's search beam is swept, so curves compare at equal recall, never at equal settings (`concurrent-load` uses one beam, and shows the recall). Every run is kept in `history/`.

[Nightly benchmark](../README.md)

## concurrent-load

Published 2027-01-02 12:59 UTC from commit [`3a78679`](https://github.com/praknig/hnsw_lite/commit/3a78679eee3f4aee88a8a435b92021e305c23e39) ([run](https://github.com/praknig/hnsw_lite/actions/runs/53286964508)).

The first 200,000 vectors of sift-128-euclidean (128 dimensions, l2); M 16, ef_construction 200, ef 64; AMD EPYC 9V74 80-Core Processor, 4 threads; 5 s a measurement, median of 3 runs; 2027-01-02.

Searches per second from several threads at once, on an index that does not change:

| Library | recall@10 | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|---|
| hnsw-lite, in memory | 0.976 | 12,261 | 24,499 | 34,317 | 28,839 |
| hnsw-lite, open_mmap | 0.976 | 12,606 | 25,215 | 35,605 | 29,907 |
| hnswlib | 0.981 | 8,979 | 16,938 | 22,374 | 20,594 |
| FAISS HNSW | 0.983 | 7,624 | 15,026 | 22,409 | 18,472 |
| USearch | 0.981 | 4,391 | 4,995 | 6,074 | 5,761 |
| Voyager | 0.980 | 5,104 | 5,033 | 4,991 | 4,996 |

6 threads searching while 2 threads add vectors, one at a time:

| Library | recall@10 before | searches/s | range | p50 (ms) | p99 (ms) | vectors added/s |
|---|---|---|---|---|---|---|
| hnsw-lite, in memory | 0.976 | 14,234 | 14,181 to 14,322 | 0.16 | 2.55 | 752 |
| hnsw-lite, durable (Grouped) | 0.976 | 20,306 | 18,355 to 21,897 | 0.14 | 1.96 | 678 |
| hnsw-lite, durable (Synced) | 0.976 | 24,285 | 23,347 to 26,456 | 0.13 | 1.83 | 321 |
| hnswlib + lock | 0.980 | 4,834 | 4,324 to 5,027 | 0.12 | 0.17 | 1,168 |
| USearch + lock | 0.981 | 1,636 | 1,557 to 2,716 | 0.26 | 0.38 | 852 |
| USearch, no lock | 0.981 | 2,352 | 2,170 to 2,525 | 2.54 | 3.20 | 783 |

6 threads searching while 2 threads add vectors, 100 at a time:

| Library | recall@10 before | searches/s | range | p50 (ms) | p99 (ms) | vectors added/s |
|---|---|---|---|---|---|---|
| hnsw-lite, in memory | 0.976 | 20,140 | 20,077 to 20,461 | 0.14 | 1.98 | 1,808 |
| hnsw-lite, durable (Grouped) | 0.976 | 21,048 | 20,846 to 21,132 | 0.13 | 1.92 | 1,868 |
| hnsw-lite, durable (Synced) | 0.976 | 21,380 | 21,307 to 21,788 | 0.13 | 1.94 | 1,709 |
| hnswlib + lock | 0.980 | 2,743 | 2,335 to 2,788 | 0.12 | 0.17 | 2,001 |
| USearch + lock | 0.981 | 1,477 | 1,083 to 2,114 | 0.25 | 0.34 | 1,005 |
| USearch, no lock | 0.981 | 52 | 50 to 53 | 121.29 | 135.01 | 1,699 |

The threads share the processor, so a library that adds fewer vectors has more time left for searches: read the two together. "+ lock": every call goes through a lock of the caller's. "Grouped" and "Synced" are hnsw-lite writing every change to a log; only Synced keeps every acknowledged change after a power loss.

Versions: hnsw-lite 0.4.1, hnswlib 0.8.0, faiss 1.16.1, usearch 2.26.6, voyager 2.2.4, lancedb 0.42.1, chroma 1.5.9, numpy 2.6.0; Python 3.12.16.

![concurrent-load-mixed](concurrent-load/concurrent-load-mixed.png)

![concurrent-load-read-scaling](concurrent-load/concurrent-load-read-scaling.png)

## fashion-mnist-784-euclidean

Published 2027-01-02 12:59 UTC from commit [`3a78679`](https://github.com/praknig/hnsw_lite/commit/3a78679eee3f4aee88a8a435b92021e305c23e39) ([run](https://github.com/praknig/hnsw_lite/actions/runs/53286964508)).

60,000 vectors of 784 dimensions (l2), 1,000 queries; M 16, ef_construction 200; AMD EPYC 9V74 80-Core Processor, 4 threads; median of 3 runs; 2027-01-02.

Queries per second at a recall@10 of at least 0.90 / 0.95 / 0.99 (one query per call, one thread), and build cost:

| Library | q/s @ 0.90 | q/s @ 0.95 | q/s @ 0.99 | batch q/s @ 0.95 | build (s) | memory (MB) | index file (MB) |
|---|---|---|---|---|---|---|---|
| hnsw-lite | 19,767 | 14,804 | 9,640 | 35,109 | 7.1 | 193 | 184 |
| hnswlib | 16,357 | 12,587 | 8,117 | 33,367 | 8.5 | 197 | 188 |
| faiss-hnsw | 17,507 | 13,523 | 8,998 | 39,328 | 7.8 | 215 | 188 |
| lancedb | 483 | 483 | 483 | — | 8.7 | 1123 | — |
| chroma | 943 | 943 | 943 | — | 26.2 | 440 | — |

Filtered search: queries per second at a recall@10 of at least 0.95 (one thread). The filter keeps vectors whose bucket (id % 100) is below the percentage, so matches are spread evenly; hnsw-lite filters on metadata stored in the index, hnswlib with a Python callback, FAISS with an ID selector:

| Library | 1% matching | 10% matching | 30% matching |
|---|---|---|---|
| hnsw-lite | 23,071 | 4,401 | 2,782 |
| hnswlib | 388 | 2,140 | 4,377 |
| faiss-hnsw | — | 6,445 | 9,413 |
| lancedb | 395 | 287 | 315 |
| chroma | 45.29 | 37.18 | 18.81 |

— : the library did not reach that recall in the sweep, does not support it, or it was not measured.

LanceDB and Chroma are databases on disk, with more to do per query; LanceDB uses every core for one, and Chroma is measured at its default ef_search (100) only.

Versions: hnsw-lite 0.4.1, hnswlib 0.8.0, faiss 1.16.1, usearch 2.26.6, voyager 2.2.4, lancedb 0.42.1, chroma 1.5.9, numpy 2.6.0; Python 3.12.16.

![fashion-mnist-784-euclidean-filtered](fashion-mnist-784-euclidean/fashion-mnist-784-euclidean-filtered.png)

![fashion-mnist-784-euclidean-recall-qps](fashion-mnist-784-euclidean/fashion-mnist-784-euclidean-recall-qps.png)

## glove-100-angular

Published 2027-01-02 12:59 UTC from commit [`3a78679`](https://github.com/praknig/hnsw_lite/commit/3a78679eee3f4aee88a8a435b92021e305c23e39) ([run](https://github.com/praknig/hnsw_lite/actions/runs/53286964508)).

1,183,514 vectors of 100 dimensions (cosine), 10,000 queries; M 16, ef_construction 200; AMD EPYC 9V74 80-Core Processor, 4 threads; median of 3 runs; 2027-01-02.

Queries per second at a recall@10 of at least 0.90 / 0.95 / 0.99 (one query per call, one thread), and build cost:

| Library | q/s @ 0.90 | q/s @ 0.95 | q/s @ 0.99 | batch q/s @ 0.95 | build (s) | memory (MB) | index file (MB) |
|---|---|---|---|---|---|---|---|
| hnsw-lite | 1,796 | — | — | — | 155.0 | 1188 | 1027 |
| hnsw-lite-mmap | 1,833 | — | — | — | 156.3 | — | 1182 |
| hnsw-lite-lean | 1,749 | — | — | — | 160.5 | 682 | 576 |
| hnswlib | 1,345 | — | — | — | 207.9 | 735 | 619 |
| faiss-hnsw | 1,074 | — | — | — | 205.3 | 662 | 614 |
| usearch | 489 | — | — | — | 427.2 | 771 | 619 |
| voyager | 871 | — | — | — | 310.4 | 735 | 619 |
| faiss-ivfpq | — | — | — | — | 30.9 | 93 | 15 |

Filtered search: queries per second at a recall@10 of at least 0.95 (one thread). The filter keeps vectors whose bucket (id % 100) is below the percentage, so matches are spread evenly; hnsw-lite filters on metadata stored in the index, hnswlib with a Python callback, FAISS with an ID selector:

| Library | 1% matching | 10% matching | 30% matching |
|---|---|---|---|
| hnsw-lite | 4,439 | 325 | — |
| hnswlib | 62.82 | — | — |
| faiss-hnsw | — | — | — |
| faiss-ivfpq | — | — | — |

— : the library did not reach that recall in the sweep, does not support it, or it was not measured.

hnsw-lite-mmap: a saved index searched in place (`open_mmap`), read-only; its build time includes saving. hnsw-lite-lean: without the exact copies of the vectors that hnsw-lite keeps for cosine (`originals`).

Versions: hnsw-lite 0.4.1, hnswlib 0.8.0, faiss 1.16.1, usearch 2.26.6, voyager 2.2.4, lancedb 0.42.1, chroma 1.5.9, numpy 2.6.0; Python 3.12.16.

![glove-100-angular-filtered](glove-100-angular/glove-100-angular-filtered.png)

![glove-100-angular-recall-qps](glove-100-angular/glove-100-angular-recall-qps.png)

## sift-128-euclidean

Published 2027-01-02 12:59 UTC from commit [`3a78679`](https://github.com/praknig/hnsw_lite/commit/3a78679eee3f4aee88a8a435b92021e305c23e39) ([run](https://github.com/praknig/hnsw_lite/actions/runs/53286964508)).

1,000,000 vectors of 128 dimensions (l2), 10,000 queries; M 16, ef_construction 200; AMD EPYC 9V74 80-Core Processor, 4 threads; median of 3 runs; 2027-01-02.

Queries per second at a recall@10 of at least 0.90 / 0.95 / 0.99 (one query per call, one thread), and build cost:

| Library | q/s @ 0.90 | q/s @ 0.95 | q/s @ 0.99 | batch q/s @ 0.95 | build (s) | memory (MB) | index file (MB) |
|---|---|---|---|---|---|---|---|
| hnsw-lite | 12,208 | 9,780 | 3,939 | 25,532 | 97.0 | 641 | 586 |
| hnsw-lite-mmap | 12,592 | 9,888 | 3,932 | 25,711 | 94.2 | — | 634 |
| hnswlib | 12,363 | 7,128 | 2,840 | 17,308 | 139.3 | 732 | 630 |
| faiss-hnsw | 9,799 | 5,789 | 3,178 | 17,576 | 152.5 | 668 | 626 |
| usearch | 4,378 | 2,737 | 1,189 | 7,658 | 264.6 | 732 | 630 |
| voyager | 6,177 | 3,216 | 1,338 | 10,584 | 205.6 | 731 | 630 |
| faiss-ivfpq | — | — | — | — | 32.0 | 160 | 25 |

Filtered search: queries per second at a recall@10 of at least 0.95 (one thread). The filter keeps vectors whose bucket (id % 100) is below the percentage, so matches are spread evenly; hnsw-lite filters on metadata stored in the index, hnswlib with a Python callback, FAISS with an ID selector:

| Library | 1% matching | 10% matching | 30% matching |
|---|---|---|---|
| hnsw-lite | 3,819 | 2,209 | 3,426 |
| hnswlib | 301 | 2,167 | 3,818 |
| faiss-hnsw | — | — | 3,048 |
| faiss-ivfpq | — | — | — |

— : the library did not reach that recall in the sweep, does not support it, or it was not measured.

hnsw-lite-mmap: a saved index searched in place (`open_mmap`), read-only; its build time includes saving.

Versions: hnsw-lite 0.4.1, hnswlib 0.8.0, faiss 1.16.1, usearch 2.26.6, voyager 2.2.4, lancedb 0.42.1, chroma 1.5.9, numpy 2.6.0; Python 3.12.16.

![sift-128-euclidean-filtered](sift-128-euclidean/sift-128-euclidean-filtered.png)

![sift-128-euclidean-recall-qps](sift-128-euclidean/sift-128-euclidean-recall-qps.png)
