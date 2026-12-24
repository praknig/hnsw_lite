# Changelog

Notable changes in each release, newest first. While the version is 0.x, a new minor version may change the API; a patch version does not.

## Unreleased

### Added

- **L1 and Hamming metrics.** `Metric::L1` (Manhattan distance) works with every index in memory, with SQ8, PQ, binary, float16 and bfloat16 codes, and with inverted files. `Metric::Hamming` is for binary embeddings: vectors of 0s and 1s, stored packed (24 dimensions in 4 bytes, about 21 times smaller than floats) and compared with popcount instructions. `bits_from_bytes()` unpacks embeddings that arrive as bytes.
- **Kernels for newer CPUs, chosen at run time:** AVX-512 VNNI and ARM DotProd for SQ8 inner product and cosine (the same results), AVX-512 VPOPCNTDQ for Hamming, and AVX-512 FP16 and ARM FHM for graph searches over float16 codes (they choose candidates; the distances reported are computed as before). A compiler without these instructions (GCC 11 has no FP16) builds the library without them.
- **Cosine indexes can stop keeping two copies of every vector.** `QuantizationParams::originals`: `Exact` (default, as before), `F16` (the copy as given in float16: a quarter less vector memory) or `None` (half: `get_vector()` returns the normalized vector). Searches never read these copies, so results are identical. Applies to truncating (Matryoshka) indexes too, in memory and in files. Files of the default setting are unchanged; older versions refuse the others.
- **Indexes that stay on disk: `save_mapped()` and `open_mmap()`** (`HnswIndex`, `FlatIndex`). The file is used in place: opening takes microseconds whatever its size (with `LoadOptions::verify_checksum` off; by default the file is read once and every value a search relies on is checked), several processes share one copy, and the index may be larger than memory. An index opened this way is read-only; `load()` reads the same file into memory, as an index that can change. These files have format version 4; `save()` is unchanged.
- **`load()` without checksums:** `LoadOptions::verify_checksum = false` skips comparing them (sizes and values are still checked).

### Fixed

- **A damaged log could silently lose acknowledged changes.** If a log record's length was damaged so that it pointed past the end of the file, recovery took it for a write cut short by a crash and deleted it with every record after it. It is now refused with `FormatError`, and nothing is cut off. The file format is unchanged.
- **A durable directory whose creation was refused or interrupted could not be opened again** ("no snapshot in ... can be read"), for example after a first `open_durable()` with invalid settings. `DURABLE` is now written last, so the next attempt starts again. A directory left this way by an earlier version holds nothing but `DURABLE` and `LOCK`: delete it.
- **`checkpoint()` could return without healing a failed log,** if the log failed on its first change after a checkpoint or creation; every later change was still refused. New: `WalWriter::restart()`.

## 0.4.1 (2026-12-23)

### Fixed

- **`Collection` could corrupt memory on Windows when built with MinGW.** With changes, reads and searches running at once from several threads, two writers could hold a collection's lock together, corrupting its bookkeeping and then the heap. The cause is MinGW's `std::shared_mutex`; collections now use a lock of their own (`SharedMutex`). If you build with MinGW and use a `Collection` from several threads, upgrade. The API and the file format are unchanged.

### Internal

- The nightly emulated Haswell suite runs in four shards, so a slow machine no longer exceeds its time limit.
- The stress benchmark checks recall at `ef` 256, and the race tests name each test before it runs, so a crash identifies it.

## 0.4.0 (2026-11-03)

The first release on PyPI, as [hnsw-lite-lib](https://pypi.org/project/hnsw-lite-lib/). Highlights of the latest work in it:

- Searches no longer wait for a whole `add_batch`, or for a collection's `add` and `upsert`: links are decided alongside searches, and a batch becomes visible all at once.
- An installable CMake package (`find_package(hnsw_lite)`), a vcpkg port and a Conan 2 recipe.
- Group-by, recommendations, geo filters and text analysis for BM25.
- Inner-product graphs stay connected when vector lengths vary widely.
- Fixed a data race between a collection's checkpoint and reading its maintenance status.

Everything the library does is described in the [README](README.md).
