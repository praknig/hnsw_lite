# hnsw-lite for Rust

Vector search with [hnsw-lite](../../README.md): HNSW and exact indexes with metadata
filters, and collections of documents with text search, hybrid ranking and durability. No
other crates; the C++ library is built from source and linked statically.

```toml
[dependencies]
hnsw-lite = { git = "https://github.com/praknig/hnsw_lite" }
```

```rust
use hnsw_lite::{Collection, Index, Metric};

let index = Index::hnsw(768, Metric::Cosine, r#"{"M": 24}"#)?;
index.add(42, &vector, r#"{"lang": "en"}"#)?;
for hit in index.search(&query, 10, 0, r#"{"filter": {"lang": "en"}}"#)? {
    println!("{} at {}", hit.id, hit.distance);
}

let docs = Collection::open("/data/docs", r#"{"dim": 768}"#)?;
docs.call("upsert", &json)?;
let answer = docs.call("search", r#"{"text": "wireless headphones", "k": 5}"#)?;
```

- Building needs CMake 3.20 and a C++20 compiler (GCC 11, Clang 15, Visual Studio 2022 or
  later). `HNSW_LITE_SOURCE_DIR` names other sources than the repository's; with
  `HNSW_LITE_C_LIB_DIR`, an installed shared library (`hnsw_lite_c`) is used instead.
- Settings, metadata, filters and documents are JSON text (`""`: none), as described in
  [the guide](../../docs/c-api.md): use `serde_json` or any other crate, or write it by hand.
- Also: `Index::flat`, `open_hnsw` and `open_flat` (durable), `load` and `open_mapped`,
  `add_batch` and `search_batch`, and `call` for every other operation; `cargo doc --open`
  describes them.
- Every type is `Send + Sync`, and every function takes `&self`: share an `Arc<Index>`.
- `cargo test` runs the tests, `cargo run --example search` an example.
