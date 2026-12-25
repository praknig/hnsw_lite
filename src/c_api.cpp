/**
 * @file c_api.cpp
 * @brief The C interface (hnsw_lite_c.h): checks pointers, turns exceptions into statuses.
 */
#include "hnsw_lite_c.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>

#include "inspect.h"
#include "json_api.h"
#include "serialize.h"

#ifndef HNSW_LITE_VERSION
#define HNSW_LITE_VERSION "unknown"
#endif

using namespace vecdb;

struct hnsw_lite_index {
    std::unique_ptr<HnswIndex> hnsw;  // one of the two
    std::unique_ptr<FlatIndex> flat;
};
struct hnsw_lite_collection {
    std::unique_ptr<Collection> c;
};

namespace {

/// This thread's last error. Copying one never throws: past the end it is cut.
thread_local char last_error[1024] = "";

hnsw_lite_status failed(hnsw_lite_status status, const char* why) noexcept {
    std::size_t n = std::strlen(why);
    if (n > sizeof last_error - 1) {
        n = sizeof last_error - 1;
        while (n > 0 && (static_cast<unsigned char>(why[n]) & 0xC0) == 0x80) --n;  // never half a character
    }
    std::memcpy(last_error, why, n);
    last_error[n] = '\0';
    return status;
}

template <class F>
hnsw_lite_status guarded(F&& f) noexcept {
    try {
        f();
        return HNSW_LITE_OK;
    } catch (const std::bad_alloc&) {
        return failed(HNSW_LITE_OUT_OF_MEMORY, "out of memory");
    } catch (const std::length_error&) {  // a size no memory could hold
        return failed(HNSW_LITE_OUT_OF_MEMORY, "out of memory: a size beyond any limit");
    } catch (const std::invalid_argument& e) {
        return failed(HNSW_LITE_INVALID_ARGUMENT, e.what());
    } catch (const FormatError& e) {
        return failed(HNSW_LITE_BAD_FILE, e.what());
    } catch (const std::logic_error& e) {
        return failed(HNSW_LITE_NOT_POSSIBLE, e.what());
    } catch (const std::exception& e) {
        return failed(HNSW_LITE_FAILED, e.what());
    } catch (...) {                                                   // GCOVR_EXCL_LINE: nothing here throws anything else
        return failed(HNSW_LITE_FAILED, "an unknown exception");  // GCOVR_EXCL_LINE: as above
    }
}

template <class T>
T& at(T* p, const char* name) {
    if (!p) throw std::invalid_argument(std::string(name) + " is null");
    return *p;
}

/// JSON arguments, null pointer or empty text for none.
json::Value parsed(const char* text) { return text && *text ? json::Value::parse(text) : json::Value(); }

char* copied(const std::string& s) {
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (!out) throw std::bad_alloc();  // GCOVR_EXCL_LINE: malloc failing cannot be arranged in a test
    std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

Metric metric_of(hnsw_lite_metric m) {
    switch (m) {
        case HNSW_LITE_COSINE: return Metric::Cosine;
        case HNSW_LITE_L2: return Metric::L2;
        case HNSW_LITE_INNER_PRODUCT: return Metric::InnerProduct;
        case HNSW_LITE_L1: return Metric::L1;
        case HNSW_LITE_HAMMING: return Metric::Hamming;
        default: throw std::invalid_argument("unknown metric " + std::to_string(m));
    }
}

bool is_flat(hnsw_lite_kind kind) {
    if (kind != HNSW_LITE_HNSW && kind != HNSW_LITE_FLAT) throw std::invalid_argument("unknown kind of index " + std::to_string(kind));
    return kind == HNSW_LITE_FLAT;
}

/// Runs `f` on whichever index it is.
template <class F>
decltype(auto) with(const hnsw_lite_index* index, F&& f) {
    const hnsw_lite_index& x = at(index, "index");
    if (x.hnsw) return f(*x.hnsw);
    return f(*x.flat);
}

/// `count` vectors of `dim` values.
std::span<const float> vectors(const float* v, std::size_t count, std::size_t dim, const char* name) {
    if (dim != 0 && count > std::numeric_limits<std::size_t>::max() / sizeof(float) / dim) throw std::invalid_argument(std::string(name) + ": count times dim is beyond any memory");
    if (count * dim != 0) (void)at(v, name);
    return {v, count * dim};
}

void check_dim(const hnsw_lite_index* index, std::size_t dim) {
    const std::size_t want = with(index, [](const auto& x) { return x.dim(); });
    if (dim != want) throw std::invalid_argument("dim is " + std::to_string(dim) + "; the index's vectors have " + std::to_string(want) + " values");
}

template <class Index>
Metadata metadata_for(const Index& x, const char* text) {
    return text && *text ? json::metadata(json::Value::parse(text), x.schema()) : Metadata{};
}

std::string path_of(const char* path) {
    const std::string s = &at(path, "path");
    if (s.empty()) throw std::invalid_argument("path is empty");
    return s;
}

std::shared_ptr<Metrics> metrics() {
    static const std::shared_ptr<Metrics> m = std::make_shared<Metrics>();  // GCOVR_EXCL_BR_LINE: initialization guard
    return m;
}

template <class T>
void observe(T& x, const char* name, std::size_t recall_every) {
    if (name) x.observe(std::make_shared<MetricsObserver>(metrics()), ObserveOptions{name, recall_every});
    else x.observe(nullptr);
}

void write_results(const std::vector<SearchResult>& found, uint64_t* ids, float* distances, size_t* count) {
    for (std::size_t i = 0; i < found.size(); ++i) ids[i] = found[i].id, distances[i] = found[i].distance;
    *count = found.size();
}

}  // namespace

extern "C" {

uint32_t hnsw_lite_abi_version(void) { return HNSW_LITE_C_ABI_VERSION; }
const char* hnsw_lite_version(void) { return HNSW_LITE_VERSION; }
const char* hnsw_lite_last_error(void) { return last_error; }
void hnsw_lite_string_free(char* s) { std::free(s); }

hnsw_lite_status hnsw_lite_index_create(hnsw_lite_kind kind, size_t dim, hnsw_lite_metric metric, const char* options, hnsw_lite_index** out) {
    return guarded([&] {
        (void)at(out, "out");
        const bool flat = is_flat(kind);
        json::IndexSettings s = json::index_settings(parsed(options), flat);
        auto x = std::make_unique<hnsw_lite_index>();
        if (flat) x->flat = std::make_unique<FlatIndex>(dim, metric_of(metric), std::move(s.schema), s.quantization, s.ivf);
        else x->hnsw = std::make_unique<HnswIndex>(dim, metric_of(metric), s.hnsw, std::move(s.schema));
        *out = x.release();
    });
}

hnsw_lite_status hnsw_lite_index_open(const char* path, hnsw_lite_kind kind, size_t dim, hnsw_lite_metric metric, const char* options, hnsw_lite_index** out) {
    return guarded([&] {
        (void)at(out, "out");
        const std::string dir = path_of(path);
        const bool flat = is_flat(kind);
        json::IndexSettings s = json::index_settings(parsed(options), flat);
        auto x = std::make_unique<hnsw_lite_index>();
        if (flat) x->flat = FlatIndex::open_durable(dir, dim, metric_of(metric), std::move(s.schema), s.quantization, s.ivf, s.durability);
        else x->hnsw = HnswIndex::open_durable(dir, dim, metric_of(metric), s.hnsw, std::move(s.schema), s.durability);
        *out = x.release();
    });
}

hnsw_lite_status hnsw_lite_index_load(const char* path, int32_t mapped, hnsw_lite_index** out) {
    return guarded([&] {
        (void)at(out, "out");
        const std::string file = path_of(path);
        const StoredInfo info = identify(file);
        if (info.durable) throw std::invalid_argument(file + " is a durable directory: open it with hnsw_lite_index_open()");
        auto x = std::make_unique<hnsw_lite_index>();
        if (info.kind == StoredKind::Hnsw) x->hnsw = mapped ? HnswIndex::open_mmap(file) : HnswIndex::load(file);
        else if (info.kind == StoredKind::Flat) x->flat = mapped ? FlatIndex::open_mmap(file) : FlatIndex::load(file);
        else throw std::invalid_argument(file + " holds a " + stored_kind_name(info.kind) + ", not an index of this kind");
        *out = x.release();
    });
}

hnsw_lite_status hnsw_lite_index_save(const hnsw_lite_index* index, const char* path) {
    return guarded([&] { with(index, [&](const auto& x) { x.save(path_of(path)); }); });  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
}

hnsw_lite_status hnsw_lite_index_save_mapped(const hnsw_lite_index* index, const char* path) {
    return guarded([&] { with(index, [&](const auto& x) { x.save_mapped(path_of(path)); }); });  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
}

void hnsw_lite_index_free(hnsw_lite_index* index) { delete index; }

size_t hnsw_lite_index_size(const hnsw_lite_index* index) {
    return index ? with(index, [](const auto& x) { return x.size(); }) : 0;
}

size_t hnsw_lite_index_dim(const hnsw_lite_index* index) {
    return index ? with(index, [](const auto& x) { return x.dim(); }) : 0;
}

hnsw_lite_status hnsw_lite_index_add(hnsw_lite_index* index, uint64_t id, const float* vector, size_t dim, const char* metadata) {
    return guarded([&] { with(index, [&](auto& x) { x.add(id, vectors(vector, 1, dim, "vector"), metadata_for(x, metadata)); }); });
}

hnsw_lite_status hnsw_lite_index_upsert(hnsw_lite_index* index, uint64_t id, const float* vector, size_t dim, const char* metadata) {
    return guarded([&] {
        with(index, [&](auto& x) {
            const auto v = vectors(vector, 1, dim, "vector");
            if (metadata) (void)x.upsert(id, v, metadata_for(x, metadata));
            else (void)x.upsert(id, v);
        });
    });
}

hnsw_lite_status hnsw_lite_index_add_batch(hnsw_lite_index* index, const uint64_t* ids, const float* v, size_t count, size_t dim, const char* metadata, size_t threads) {
    return guarded([&] {
        check_dim(index, dim);  // count * dim values could also be read as other vectors
        if (count) (void)at(ids, "ids");
        const std::span<const std::uint64_t> each(ids, count);
        const auto values = vectors(v, count, dim, "vectors");
        const json::Value given = parsed(metadata);
        with(index, [&](auto& x) {
            if (given.is_null()) return x.add_batch(each, values, threads);
            if (!given.is_array() || given.size() != count) throw std::invalid_argument("metadata: expected an array of " + std::to_string(count) + " objects");
            const Schema schema = x.schema();
            std::vector<Metadata> all;
            for (std::size_t i = 0; i < count; ++i) {
                const json::Value one = given[i];
                all.push_back(one.is_null() ? Metadata{} : json::metadata(one, schema));
            }
            x.add_batch(each, values, all, threads);
        });  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    });
}

hnsw_lite_status hnsw_lite_index_remove(hnsw_lite_index* index, uint64_t id, int32_t* removed) {
    return guarded([&] {
        const bool done = with(index, [&](auto& x) { return x.remove(id); });
        if (removed) *removed = done;
    });
}

hnsw_lite_status hnsw_lite_index_contains(const hnsw_lite_index* index, uint64_t id, int32_t* found) {
    return guarded([&] {
        (void)at(found, "found");
        *found = with(index, [&](const auto& x) { return x.contains(id); });
    });
}

hnsw_lite_status hnsw_lite_index_get_vector(const hnsw_lite_index* index, uint64_t id, float* vector, size_t dim, int32_t* found) {
    return guarded([&] {
        (void)at(found, "found");
        (void)at(vector, "vector");
        check_dim(index, dim);
        const auto v = with(index, [&](const auto& x) { return x.get_vector(id); });
        if (v) {
            std::fill_n(vector, dim, 0.0f);  // (an index that keeps only the first dimensions gives fewer)
            std::copy(v->begin(), v->end(), vector);
        }
        *found = v.has_value();
    });
}

hnsw_lite_status hnsw_lite_index_get_metadata(const hnsw_lite_index* index, uint64_t id, char** metadata) {
    return guarded([&] {
        (void)at(metadata, "metadata");
        const auto m = with(index, [&](const auto& x) { return x.get_metadata(id); });
        *metadata = nullptr;
        if (m) *metadata = copied(json::text_of(*m));
    });
}

hnsw_lite_status hnsw_lite_index_set_metadata(hnsw_lite_index* index, uint64_t id, const char* metadata, int32_t* changed) {
    return guarded([&] {
        const json::Value given = json::Value::parse(&at(metadata, "metadata"));
        const bool done = with(index, [&](auto& x) { return x.set_metadata(id, json::metadata(given, x.schema())); });
        if (changed) *changed = done;
    });
}

hnsw_lite_status hnsw_lite_index_search(const hnsw_lite_index* index, const float* query, size_t dim, size_t k, size_t ef, const char* options, uint64_t* ids, float* distances, size_t* count) {
    return guarded([&] {
        (void)at(count, "count");
        if (k) (void)at(ids, "ids"), (void)at(distances, "distances");
        check_dim(index, dim);
        const SearchOptions o = json::search_options(parsed(options));
        const auto q = vectors(query, 1, dim, "query");
        const hnsw_lite_index& x = *index;
        write_results(x.hnsw ? x.hnsw->search(q, k, ef ? ef : 64, o) : x.flat->search(q, k, o), ids, distances, count);  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    });
}

hnsw_lite_status hnsw_lite_index_search_batch(const hnsw_lite_index* index, const float* query, size_t queries, size_t dim, size_t k, size_t ef, const char* options, size_t threads, uint64_t* ids,
                                              float* distances, size_t* counts) {
    return guarded([&] {
        if (queries) (void)at(counts, "counts");
        if (queries && k) (void)at(ids, "ids"), (void)at(distances, "distances");
        check_dim(index, dim);
        const SearchOptions o = json::search_options(parsed(options));
        if (o.modifiers || o.diversity) throw std::invalid_argument("options: modifiers and diversity are for single searches, not batches");
        const auto q = vectors(query, queries, dim, "query");
        const hnsw_lite_index& x = *index;
        const auto found = x.hnsw ? x.hnsw->search_batch(q, k, ef ? ef : 64, threads, o) : x.flat->search_batch(q, k, threads, o);  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        for (std::size_t i = 0; i < queries; ++i) write_results(found[i], ids ? ids + i * k : nullptr, distances ? distances + i * k : nullptr, counts + i);
    });
}

hnsw_lite_status hnsw_lite_index_call(hnsw_lite_index* index, const char* operation, const char* arguments, char** result) {
    return guarded([&] {
        (void)at(result, "result");
        const std::string op = &at(operation, "operation");
        const json::Value a = parsed(arguments);
        *result = copied(with(index, [&](auto& x) { return json::call(x, op, a); }));
    });
}

hnsw_lite_status hnsw_lite_collection_open(const char* path, const char* options, hnsw_lite_collection** out) {
    return guarded([&] {
        (void)at(out, "out");
        CollectionOptions o = json::collection_options(parsed(options));
        auto x = std::make_unique<hnsw_lite_collection>();
        if (path) x->c = Collection::open(path_of(path), std::move(o));
        else x->c = std::make_unique<Collection>(std::move(o));
        *out = x.release();
    });
}

hnsw_lite_status hnsw_lite_collection_load(const char* path, hnsw_lite_collection** out) {
    return guarded([&] {
        (void)at(out, "out");
        auto x = std::make_unique<hnsw_lite_collection>();
        x->c = Collection::load(path_of(path));
        *out = x.release();
    });
}

hnsw_lite_status hnsw_lite_collection_save(const hnsw_lite_collection* collection, const char* path) {
    return guarded([&] { at(collection, "collection").c->save(path_of(path)); });
}

void hnsw_lite_collection_free(hnsw_lite_collection* collection) { delete collection; }
size_t hnsw_lite_collection_size(const hnsw_lite_collection* collection) { return collection ? collection->c->size() : 0; }

hnsw_lite_status hnsw_lite_collection_call(hnsw_lite_collection* collection, const char* operation, const char* arguments, char** result) {
    return guarded([&] {
        (void)at(result, "result");
        const std::string op = &at(operation, "operation");
        *result = copied(json::call(*at(collection, "collection").c, op, parsed(arguments)));
    });
}

hnsw_lite_status hnsw_lite_index_observe(hnsw_lite_index* index, const char* name, size_t recall_every) {
    return guarded([&] { with(index, [&](auto& x) { observe(x, name, recall_every); }); });
}

hnsw_lite_status hnsw_lite_collection_observe(hnsw_lite_collection* collection, const char* name, size_t recall_every) {
    return guarded([&] { observe(*at(collection, "collection").c, name, recall_every); });
}

hnsw_lite_status hnsw_lite_metrics(char** text) {
    return guarded([&] {
        (void)at(text, "text");
        *text = copied(metrics()->prometheus());
    });
}

}  // extern "C"
