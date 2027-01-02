# hnsw-lite for Python

```bash
pip install hnsw-lite-lib
```

Vector search with metadata filters, hybrid (dense + BM25 keyword) search, crash-safe durability and automatic maintenance: a C++ library with Python bindings and NumPy and pandas integration.

```python
import numpy as np
import hnsw_lite_lib as hl

docs = hl.Collection(dim=384, path="docs.db")          # durable; omit path for in memory
docs.upsert(1, vector=np.random.rand(384), text="the quick brown fox", metadata={"lang": "en", "year": 2024})
hits = docs.search(vector=np.random.rand(384), text="fox", k=5, filter={"lang": "en"})

# pandas
docs.upsert_dataframe(df, id_column="id", vector_column="embedding", text_column="body")
results = docs.search(text="fox", k=10, as_dataframe=True)

# A plain vector index
index = hl.HnswIndex(dim=128, metric=hl.Metric.L2)
index.add(np.arange(10_000), np.random.rand(10_000, 128))
ids, distances = index.search_batch(np.random.rand(5, 128), k=10)   # arrays of shape (5, 10)
docs.close()
```

## Trying it on existing code

Code that stays within the listed part of each library's API runs by changing its import, with the same distance conventions, shapes and filter semantics (the modules other than `hnswlib` come with the release after 0.4.1):

```python
from hnsw_lite_lib import hnswlib                    # replaces: import hnswlib
from hnsw_lite_lib import faiss                      # replaces: import faiss
from hnsw_lite_lib.annoy import AnnoyIndex           # replaces: from annoy import AnnoyIndex
from hnsw_lite_lib import voyager                    # replaces: import voyager
from hnsw_lite_lib.usearch import Index              # replaces: from usearch.index import Index
from hnsw_lite_lib import chromadb                   # replaces: import chromadb
from hnsw_lite_lib.qdrant import QdrantClient, models  # replaces: from qdrant_client import QdrantClient, models
```

| Module | Covers | Does not |
|---|---|---|
| `hnswlib` | `Index`, `BFIndex` | pickling |
| `faiss` | `IndexFlat*`, `IndexHNSWFlat`, `IndexHNSWSQ`, `IndexIDMap`, `IndexIDMap2`, `index_factory` for these, `write_index`, `read_index`, `serialize_index`, `clone_index`, pickling | IVF, PQ and GPU indexes, `SearchParameters`, clustering |
| `annoy` | `AnnoyIndex` | |
| `voyager` | `Index` | its 8-bit storage formats (both become hnsw-lite's SQ8) |
| `usearch` | `Index` | several vectors a key (`multi=True`), metrics other than cosine, L2, inner product, L1 and Hamming |
| `chromadb` | in memory and `PersistentClient`: collections, `add`, `update`, `upsert`, `get`, `query`, `delete`, `where`, `where_document`, `errors` | servers, tenants, a default embedding model (pass an `embedding_function`) |
| `qdrant` | `":memory:"` and `path=`: one unnamed vector a point, payloads, filters (values, text, ranges, dates, counts, empty and null fields, ids), `query_points`, `query_batch_points`, `scroll`, `count`, `upload_points` | servers (`url=`), named, sparse and multiple vectors, prefetch and fusion, geo and nested conditions, groups, recommendations |

What is not covered and would change the results raises an error rather than being ignored; some settings for storage and tuning (such as `qdrant`'s `hnsw_config`) are accepted and have no effect. No module reads the files of the library it stands in for: convert those with `hnsw-lite-migrate hnswlib`, `faiss` or `chroma`.

LangChain and LlamaIndex: `pip install "hnsw-lite-lib[langchain]"` or `"hnsw-lite-lib[llama-index]"`, then `HnswLiteVectorStore` from `hnsw_lite_lib.langchain` or `hnsw_lite_lib.llama_index`.

Wheels for Linux (x86-64, ARM64), macOS (Apple Silicon; Intel Macs build from source) and Windows, for CPython 3.9 to 3.13. See [docs/python.md](https://github.com/praknig/hnsw_lite/blob/master/docs/python.md) for the full guide.
