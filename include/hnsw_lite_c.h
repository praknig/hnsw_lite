/**
 * @file hnsw_lite_c.h
 * @brief The C interface: hnsw-lite from C, Rust, Go, Node.js and anything else that can
 *        call a C function. Guide, with every operation and option: docs/c-api.md.
 *
 * Stable: functions are only ever added, never changed or removed, while
 * HNSW_LITE_C_ABI_VERSION stays the same. What may grow (options, documents, results) is
 * JSON text, UTF-8 and zero-terminated; vectors in the functions called most are arrays.
 *
 * Every function that can fail returns a status: HNSW_LITE_OK (0), or what went wrong, with
 * the details in hnsw_lite_last_error(). A failed call changes nothing, unless said
 * otherwise, and leaves its results as they were. No C++ exception ever comes out.
 *
 * Threads: everything may be called from several threads at once, on the same index too,
 * except that freeing one must be the last call on it.
 *
 * Every pointer must be valid, or null where that is said to be allowed; other null
 * pointers are refused (HNSW_LITE_INVALID_ARGUMENT).
 */
#ifndef HNSW_LITE_C_H
#define HNSW_LITE_C_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(HNSW_LITE_C_BUILD)
#define HNSW_LITE_C_API __declspec(dllexport)
#elif defined(_WIN32) && defined(HNSW_LITE_C_SHARED)
#define HNSW_LITE_C_API __declspec(dllimport)
#elif defined(__GNUC__) && defined(HNSW_LITE_C_BUILD)
#define HNSW_LITE_C_API __attribute__((visibility("default")))
#else
#define HNSW_LITE_C_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HNSW_LITE_C_ABI_VERSION 1

/* What a function returns. More may be added: treat an unknown one as a failure. */
typedef int32_t hnsw_lite_status;
#define HNSW_LITE_OK 0
#define HNSW_LITE_INVALID_ARGUMENT 1 /* a wrong dimension, a duplicate ID, malformed JSON, ... */
#define HNSW_LITE_NOT_POSSIBLE 2     /* not in this state: a checkpoint of an index in memory, a change to a read-only one */
#define HNSW_LITE_BAD_FILE 3         /* damaged, foreign, or of another version */
#define HNSW_LITE_FAILED 4           /* the system said no: files, disk space, a directory in use */
#define HNSW_LITE_OUT_OF_MEMORY 5

/* How distances are measured. */
typedef int32_t hnsw_lite_metric;
#define HNSW_LITE_COSINE 0
#define HNSW_LITE_L2 1
#define HNSW_LITE_INNER_PRODUCT 2
#define HNSW_LITE_L1 3
#define HNSW_LITE_HAMMING 4

/* Kinds of index. */
typedef int32_t hnsw_lite_kind;
#define HNSW_LITE_HNSW 0 /* approximate, a graph */
#define HNSW_LITE_FLAT 1 /* exact, or an inverted file */

typedef struct hnsw_lite_index hnsw_lite_index;           /* vectors with IDs and metadata */
typedef struct hnsw_lite_collection hnsw_lite_collection; /* documents: vectors, text and metadata */

/* HNSW_LITE_C_ABI_VERSION as the library was built with: compare it with the header's. */
HNSW_LITE_C_API uint32_t hnsw_lite_abi_version(void);
/* The library's version, such as "0.5.0". Not to be freed. */
HNSW_LITE_C_API const char* hnsw_lite_version(void);
/* What went wrong in this thread's last call that failed ("" if none did). Not to be freed;
 * valid until this thread's next call. */
HNSW_LITE_C_API const char* hnsw_lite_last_error(void);
/* Frees a string that a function returned through a char**. Null is allowed. */
HNSW_LITE_C_API void hnsw_lite_string_free(char* s);

/* ---------------------------------------------------------------- indexes
 *
 * options (may be null): {"M": 16, "ef_construction": 200, "quantization": {"codec": "sq8"}}
 * and so on. dim is given with every vector, and checked. */

/* An empty index in memory. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_create(hnsw_lite_kind kind, size_t dim, hnsw_lite_metric metric, const char* options, hnsw_lite_index** out);
/* A durable one in the directory `path`: created, or recovered (then dim and metric must be
 * the stored ones). Every change is logged before it is made. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_open(const char* path, hnsw_lite_kind kind, size_t dim, hnsw_lite_metric metric, const char* options, hnsw_lite_index** out);
/* From a file, of either kind. With `mapped` not 0, the file is used in place (it must be
 * one that hnsw_lite_index_save_mapped() wrote), and the index is read-only. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_load(const char* path, int32_t mapped, hnsw_lite_index** out);
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_save(const hnsw_lite_index* index, const char* path);
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_save_mapped(const hnsw_lite_index* index, const char* path);
/* Closes and frees it. Null is allowed. */
HNSW_LITE_C_API void hnsw_lite_index_free(hnsw_lite_index* index);

HNSW_LITE_C_API size_t hnsw_lite_index_size(const hnsw_lite_index* index); /* vectors stored; 0 for null */
HNSW_LITE_C_API size_t hnsw_lite_index_dim(const hnsw_lite_index* index);

/* metadata (may be null): {"lang": "en", "year": 2024}. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_add(hnsw_lite_index* index, uint64_t id, const float* vector, size_t dim, const char* metadata);
/* Adds it, or replaces the one stored under this ID. metadata null: keeps what it has. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_upsert(hnsw_lite_index* index, uint64_t id, const float* vector, size_t dim, const char* metadata);
/* `count` vectors, one after another: all of them or, if anything is wrong, none. metadata
 * (may be null): an array with an object for each. threads 0: one per CPU. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_add_batch(hnsw_lite_index* index, const uint64_t* ids, const float* vectors, size_t count, size_t dim, const char* metadata, size_t threads);
/* *removed (may be null): 1, or 0 if there was none. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_remove(hnsw_lite_index* index, uint64_t id, int32_t* removed);
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_contains(const hnsw_lite_index* index, uint64_t id, int32_t* found);
/* The vector stored under `id` into vector[dim]; *found: 1, or 0 if there is none. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_get_vector(const hnsw_lite_index* index, uint64_t id, float* vector, size_t dim, int32_t* found);
/* Its metadata, to be freed; null if there is no such vector. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_get_metadata(const hnsw_lite_index* index, uint64_t id, char** metadata);
/* Changes the fields given (null removes one); *changed (may be null): 0 if there is no such vector. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_set_metadata(hnsw_lite_index* index, uint64_t id, const char* metadata, int32_t* changed);

/* The k nearest vectors, nearest first, into ids[k] and distances[k]; *count says how many
 * there are. ef: the beam width, wider finds more and takes longer (0: 64); not used by a
 * flat index. options (may be null): {"filter": {"lang": "en"}, "target_recall": 0.95}. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_search(const hnsw_lite_index* index, const float* query, size_t dim, size_t k, size_t ef, const char* options, uint64_t* ids, float* distances, size_t* count);
/* Of `queries` queries, one after another: query i's results are at ids[i * k] and
 * distances[i * k], counts[i] of them. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_search_batch(const hnsw_lite_index* index, const float* query, size_t queries, size_t dim, size_t k, size_t ef, const char* options, size_t threads, uint64_t* ids, float* distances, size_t* counts);
/* Everything else ("info", "remove_where", "compact", "checkpoint", ...): arguments (may be
 * null) and *result (to be freed) are JSON objects. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_call(hnsw_lite_index* index, const char* operation, const char* arguments, char** result);

/* ---------------------------------------------------------------- collections
 *
 * options (null: text and metadata only): {"dim": 768, "metric": "cosine"} and so on. */

/* In memory if path is null; otherwise durable, in the directory `path`: created or recovered. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_collection_open(const char* path, const char* options, hnsw_lite_collection** out);
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_collection_load(const char* path, hnsw_lite_collection** out);
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_collection_save(const hnsw_lite_collection* collection, const char* path);
HNSW_LITE_C_API void hnsw_lite_collection_free(hnsw_lite_collection* collection); /* closes it; null is allowed */
HNSW_LITE_C_API size_t hnsw_lite_collection_size(const hnsw_lite_collection* collection);
/* "upsert", "search", "remove" and the rest, as for hnsw_lite_index_call(). A failed upsert
 * or add of several documents says how many of them were stored. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_collection_call(hnsw_lite_collection* collection, const char* operation, const char* arguments, char** result);

/* ---------------------------------------------------------------- metrics */

/* From now on, counts what it does under `name` (null: stops). recall_every: measures the
 * recall of every Nth search of an index (0: never); it has no effect on a collection. See
 * docs/observability.md. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_index_observe(hnsw_lite_index* index, const char* name, size_t recall_every);
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_collection_observe(hnsw_lite_collection* collection, const char* name, size_t recall_every);
/* What everything observed has counted, in Prometheus' text format; to be freed. */
HNSW_LITE_C_API hnsw_lite_status hnsw_lite_metrics(char** text);

#ifdef __cplusplus
}
#endif

#endif
