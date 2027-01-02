# hnsw-lite for Go

Vector search with [hnsw-lite](../../README.md): HNSW and exact indexes with metadata
filters, and collections of documents with text search, hybrid ranking and durability,
through cgo.

The shared library is built and installed once (CMake 3.20 and a C++20 compiler), and found
with `pkg-config`. The binding needs Go 1.21 and a C compiler (cgo).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHNSW_LITE_BUILD_C=ON \
      -DHNSW_LITE_BUILD_TESTS=OFF -DHNSW_LITE_BUILD_BENCHMARKS=OFF -DHNSW_LITE_BUILD_EXAMPLES=OFF
cmake --build build --parallel && cmake --install build --prefix /usr/local   # as root there
go get github.com/praknig/hnsw_lite/bindings/go
```

Installed elsewhere, `PKG_CONFIG_PATH=<prefix>/lib/pkgconfig` finds it, and
`LD_LIBRARY_PATH=<prefix>/lib` (`DYLD_LIBRARY_PATH` on macOS) when the program runs.

```go
import hnswlite "github.com/praknig/hnsw_lite/bindings/go"

index, err := hnswlite.NewIndex(hnswlite.HNSW, 768, hnswlite.Cosine, hnswlite.M{"M": 24})
defer index.Close()
err = index.Add(42, vector, hnswlite.M{"lang": "en"})
hits, err := index.Search(query, 10, &hnswlite.SearchOptions{Filter: hnswlite.M{"lang": "en"}})

docs, err := hnswlite.OpenCollection("/data/docs", hnswlite.M{"dim": 768})
err = docs.Upsert(hnswlite.Document{ID: 7, Vector: vector, Text: "wireless headphones"})
found, err := docs.Search(hnswlite.M{"vector": query, "text": "headphones", "k": 5})
```

- Options, metadata, filters and queries are any values `encoding/json` can write, in the
  forms of [the guide](../../docs/c-api.md). Numbers in metadata come back as `json.Number`,
  so that large integers keep every digit.
- Errors are `*hnswlite.Error` (after `Close`, plain `ErrClosed`);
  `errors.Is(err, hnswlite.ErrBadFile)` and its siblings tell the kinds apart.
- Also: `OpenIndex` (durable), `LoadIndex` and `OpenMapped`, `AddBatch` and `SearchBatch`, a
  collection's `Get`, `Remove`, `RemoveWhere`, `Count` and `Tenant(name)`, and `Call` for
  every other operation; `go doc` describes them.
- Everything may be used from several goroutines. `Close` waits for the calls running; later
  ones return `ErrClosed`.
- `go test ./...` runs the tests.
