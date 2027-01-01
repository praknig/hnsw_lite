# Real-dataset comparisons

hnsw-lite against hnswlib, FAISS (HNSW and IVF-PQ) and USearch on standard ann-benchmarks datasets, whose files include the exact neighbors of every query. Published by `.github/workflows/real-benchmarks.yml` from `bench/python/compare.py` ([methodology](https://github.com/praknig/hnsw_lite/blob/master/docs/benchmarks.md)). Graph libraries share M and ef_construction; each library's search beam is swept, so curves compare at equal recall, never at equal settings. Every run is kept in `history/`.

[Nightly benchmark](../README.md)

## glove-100-angular

Published 2027-01-01 13:03 UTC from commit [`c121c63`](https://github.com/praknig/hnsw_lite/commit/c121c63f2e468300593134bc6e8f7bb7ba794911) ([run](https://github.com/praknig/hnsw_lite/actions/runs/53135562760)).

1,183,514 vectors of 100 dimensions (cosine), 10,000 queries; M 16, ef_construction 200; Intel(R) Xeon(R) 6973P-C, 4 threads; median of 3 runs; 2027-01-01.

Queries per second at a recall@10 of at least 0.90 / 0.95 / 0.99 (one query per call, one thread), and build cost:

| Library | q/s @ 0.90 | q/s @ 0.95 | q/s @ 0.99 | batch q/s @ 0.95 | build (s) | memory (MB) | index file (MB) |
|---|---|---|---|---|---|---|---|
| hnsw-lite | 1,748 | — | — | — | 140.5 | 1188 | 1027 |
| hnswlib | 1,477 | — | — | — | 174.6 | 735 | 619 |
| faiss-hnsw | 1,180 | — | — | — | 176.4 | 662 | 614 |
| usearch | 558 | — | — | — | 397.5 | 771 | 619 |
| faiss-ivfpq | — | — | — | — | 65.0 | 92 | 15 |

Filtered search: queries per second at a recall@10 of at least 0.95 (one thread). The filter keeps vectors whose bucket (id % 100) is below the percentage, so matches are spread evenly; hnsw-lite filters on metadata stored in the index, hnswlib with a Python callback, FAISS with an ID selector:

| Library | 1% matching | 10% matching | 30% matching |
|---|---|---|---|
| hnsw-lite | 2,690 | 318 | — |
| hnswlib | 66.91 | — | — |
| faiss-hnsw | — | — | — |
| faiss-ivfpq | — | — | — |

— : the library did not reach that recall in the sweep, or does not support it.

Versions: hnsw-lite 0.4.1, hnswlib 0.8.0, faiss 1.16.1, usearch 2.26.6, numpy 2.6.0; Python 3.12.16.

![glove-100-angular-filtered](glove-100-angular/glove-100-angular-filtered.png)

![glove-100-angular-recall-qps](glove-100-angular/glove-100-angular-recall-qps.png)

## sift-128-euclidean

Published 2027-01-01 13:03 UTC from commit [`c121c63`](https://github.com/praknig/hnsw_lite/commit/c121c63f2e468300593134bc6e8f7bb7ba794911) ([run](https://github.com/praknig/hnsw_lite/actions/runs/53135562760)).

1,000,000 vectors of 128 dimensions (l2), 10,000 queries; M 16, ef_construction 200; Intel(R) Xeon(R) 6973P-C, 4 threads; median of 3 runs; 2027-01-01.

Queries per second at a recall@10 of at least 0.90 / 0.95 / 0.99 (one query per call, one thread), and build cost:

| Library | q/s @ 0.90 | q/s @ 0.95 | q/s @ 0.99 | batch q/s @ 0.95 | build (s) | memory (MB) | index file (MB) |
|---|---|---|---|---|---|---|---|
| hnsw-lite | 12,171 | 9,573 | 3,765 | 24,064 | 90.8 | 641 | 586 |
| hnswlib | 12,973 | 7,317 | 2,887 | 17,766 | 126.0 | 732 | 630 |
| faiss-hnsw | 11,728 | 6,680 | 3,668 | 18,109 | 136.1 | 668 | 626 |
| usearch | 5,510 | 3,321 | 1,260 | 9,181 | 226.6 | 732 | 630 |
| faiss-ivfpq | — | — | — | — | 67.8 | 159 | 25 |

Filtered search: queries per second at a recall@10 of at least 0.95 (one thread). The filter keeps vectors whose bucket (id % 100) is below the percentage, so matches are spread evenly; hnsw-lite filters on metadata stored in the index, hnswlib with a Python callback, FAISS with an ID selector:

| Library | 1% matching | 10% matching | 30% matching |
|---|---|---|---|
| hnsw-lite | 3,237 | 1,933 | 3,507 |
| hnswlib | 305 | 2,277 | 3,155 |
| faiss-hnsw | — | — | 3,813 |
| faiss-ivfpq | — | — | — |

— : the library did not reach that recall in the sweep, or does not support it.

Versions: hnsw-lite 0.4.1, hnswlib 0.8.0, faiss 1.16.1, usearch 2.26.6, numpy 2.6.0; Python 3.12.16.

![sift-128-euclidean-filtered](sift-128-euclidean/sift-128-euclidean-filtered.png)

![sift-128-euclidean-recall-qps](sift-128-euclidean/sift-128-euclidean-recall-qps.png)
