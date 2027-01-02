# fashion-mnist-784-euclidean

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
