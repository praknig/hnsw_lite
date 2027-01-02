# glove-100-angular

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
