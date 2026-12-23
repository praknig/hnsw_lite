# Changelog

Notable changes in each release, newest first. While the version is 0.x, a new minor version may change the API; a patch version does not.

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
