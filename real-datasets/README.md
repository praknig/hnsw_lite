# Real-dataset comparisons

hnsw-lite against hnswlib, FAISS (HNSW and IVF-PQ) and USearch on standard ann-benchmarks datasets, whose files include the exact neighbors of every query. Published by `.github/workflows/real-benchmarks.yml` from `bench/python/compare.py` ([methodology](https://github.com/praknig/hnsw_lite/blob/master/docs/benchmarks.md)). Graph libraries share M and ef_construction; each library's search beam is swept, so curves compare at equal recall, never at equal settings. Every run is kept in `history/`.

[Nightly benchmark](../README.md)

## glove-100-angular

Published 2026-12-01 23:09 UTC from commit [`a10eec9`](https://github.com/praknig/hnsw_lite/commit/a10eec96aa789f9c5c446efc1a56cefeb8f5c91b) ([run](https://github.com/praknig/hnsw_lite/actions/runs/46756412515)).

1,183,514 vectors of 100 dimensions (cosine), 10,000 queries; M 16, ef_construction 200; Intel(R) Xeon(R) 6975P-C, 4 threads; median of 3 runs; 2026-12-01.

Queries per second at a recall@10 of at least 0.90 / 0.95 / 0.99 (one query per call, one thread), and build cost:

| Library | q/s @ 0.90 | q/s @ 0.95 | q/s @ 0.99 | batch q/s @ 0.95 | build (s) | memory (MB) | index file (MB) |
|---|---|---|---|---|---|---|---|
| hnsw-lite | 1,484 | — | — | — | 223.0 | 1221 | 1027 |
| hnswlib | 1,657 | — | — | — | 158.8 | 735 | 619 |
| faiss-hnsw | 1,237 | — | — | — | 167.4 | 661 | 614 |
| usearch | 609 | — | — | — | 345.3 | 771 | 619 |
| faiss-ivfpq | — | — | — | — | 69.3 | 90 | 15 |

Filtered search: queries per second at a recall@10 of at least 0.95 (one thread). The filter keeps vectors whose bucket (id % 100) is below the percentage, so matches are spread evenly; hnsw-lite filters on metadata stored in the index, hnswlib with a Python callback, FAISS with an ID selector:

| Library | 1% matching | 10% matching | 30% matching |
|---|---|---|---|
| hnsw-lite | 299 | 172 | — |
| hnswlib | 73.95 | — | — |
| faiss-hnsw | — | — | — |
| faiss-ivfpq | — | — | — |

— : the library did not reach that recall in the sweep, or does not support it.

Versions: hnsw-lite 0.4.0, hnswlib 0.8.0, faiss 1.16.0, usearch 2.26.6, numpy 2.5.5; Python 3.12.16.

![glove-100-angular-filtered](glove-100-angular/glove-100-angular-filtered.png)

![glove-100-angular-recall-qps](glove-100-angular/glove-100-angular-recall-qps.png)

## sift-128-euclidean

Published 2026-12-01 23:09 UTC from commit [`a10eec9`](https://github.com/praknig/hnsw_lite/commit/a10eec96aa789f9c5c446efc1a56cefeb8f5c91b) ([run](https://github.com/praknig/hnsw_lite/actions/runs/46756412515)).

1,000,000 vectors of 128 dimensions (l2), 10,000 queries; M 16, ef_construction 200; Intel(R) Xeon(R) 6975P-C, 4 threads; median of 3 runs; 2026-12-01.

Queries per second at a recall@10 of at least 0.90 / 0.95 / 0.99 (one query per call, one thread), and build cost:

| Library | q/s @ 0.90 | q/s @ 0.95 | q/s @ 0.99 | batch q/s @ 0.95 | build (s) | memory (MB) | index file (MB) |
|---|---|---|---|---|---|---|---|
| hnsw-lite | 10,951 | 8,649 | 3,218 | 20,951 | 118.7 | 664 | 586 |
| hnswlib | 13,136 | 8,067 | 3,177 | 19,782 | 126.2 | 732 | 630 |
| faiss-hnsw | 13,123 | 7,406 | 4,033 | 20,073 | 124.3 | 668 | 626 |
| usearch | 6,918 | 4,103 | 1,623 | 10,715 | 192.5 | 732 | 630 |
| faiss-ivfpq | — | — | — | — | 66.7 | 159 | 25 |

Filtered search: queries per second at a recall@10 of at least 0.95 (one thread). The filter keeps vectors whose bucket (id % 100) is below the percentage, so matches are spread evenly; hnsw-lite filters on metadata stored in the index, hnswlib with a Python callback, FAISS with an ID selector:

| Library | 1% matching | 10% matching | 30% matching |
|---|---|---|---|
| hnsw-lite | — | 1,253 | 3,207 |
| hnswlib | 341 | 2,456 | 3,919 |
| faiss-hnsw | — | — | 4,807 |
| faiss-ivfpq | — | — | — |

— : the library did not reach that recall in the sweep, or does not support it.

Versions: hnsw-lite 0.4.0, hnswlib 0.8.0, faiss 1.16.0, usearch 2.26.6, numpy 2.5.5; Python 3.12.16.

![sift-128-euclidean-filtered](sift-128-euclidean/sift-128-euclidean-filtered.png)

![sift-128-euclidean-recall-qps](sift-128-euclidean/sift-128-euclidean-recall-qps.png)
