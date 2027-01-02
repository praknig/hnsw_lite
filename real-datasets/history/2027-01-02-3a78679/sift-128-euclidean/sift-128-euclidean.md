# sift-128-euclidean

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
