# concurrent-load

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
