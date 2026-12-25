/**
 * @file addon.cpp
 * @brief The Node.js addon: the C interface as functions of plain values, for index.js.
 *
 * Every function reads its arguments on the main thread into a Task, whose `work` calls the
 * library and whose `result` makes the answer. Called with "async" last, the work runs on a
 * thread of Node's pool and a promise is returned; otherwise everything happens at once.
 */
#include <node_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hnsw_lite_c.h"

namespace {

/// A JavaScript exception is already waiting: unwind to where C++ was called.
struct Pending {};

void check(napi_env env, napi_status status) {
    if (status == napi_ok) return;
    bool pending = false;
    napi_is_exception_pending(env, &pending);
    if (!pending) {
        const napi_extended_error_info* info = nullptr;
        napi_get_last_error_info(env, &info);
        napi_throw_error(env, nullptr, info && info->error_message ? info->error_message : "N-API call failed");
    }
    throw Pending();
}

const char* code_of(hnsw_lite_status s) {
    switch (s) {
        case HNSW_LITE_INVALID_ARGUMENT: return "ERR_HNSW_LITE_INVALID_ARGUMENT";
        case HNSW_LITE_NOT_POSSIBLE: return "ERR_HNSW_LITE_NOT_POSSIBLE";
        case HNSW_LITE_BAD_FILE: return "ERR_HNSW_LITE_BAD_FILE";
        case HNSW_LITE_OUT_OF_MEMORY: return "ERR_HNSW_LITE_OUT_OF_MEMORY";
        default: return "ERR_HNSW_LITE_FAILED";
    }
}

napi_value text(napi_env env, const std::string& s) {
    napi_value v;
    check(env, napi_create_string_utf8(env, s.data(), s.size(), &v));
    return v;
}
napi_value boolean(napi_env env, bool b) {
    napi_value v;
    check(env, napi_get_boolean(env, b, &v));
    return v;
}
napi_value undefined(napi_env env) {
    napi_value v;
    check(env, napi_get_undefined(env, &v));
    return v;
}
napi_value error(napi_env env, hnsw_lite_status status, const std::string& message) {
    napi_value e;
    check(env, napi_create_error(env, text(env, code_of(status)), text(env, message), &e));
    return e;
}

template <class T>
napi_value array(napi_env env, napi_typedarray_type type, const std::vector<T>& v) {
    void* data = nullptr;
    napi_value buffer, out;
    check(env, napi_create_arraybuffer(env, v.size() * sizeof(T), &data, &buffer));
    if (!v.empty()) std::copy(v.begin(), v.end(), static_cast<T*>(data));
    check(env, napi_create_typedarray(env, type, v.size(), buffer, 0, &out));
    return out;
}

/// An index or a collection. Every task holds a share, so that closing it (or losing it to
/// the garbage collector) waits for the work still running.
template <class T>
using Shared = std::shared_ptr<T>;
Shared<hnsw_lite_index> shared(hnsw_lite_index* p) { return {p, hnsw_lite_index_free}; }
Shared<hnsw_lite_collection> shared(hnsw_lite_collection* p) { return {p, hnsw_lite_collection_free}; }

constexpr napi_type_tag kIndexTag{0x8b1c6f0e5d3a4c21, 0x9f27e6b1a0c54d10};
constexpr napi_type_tag kCollectionTag{0x8b1c6f0e5d3a4c22, 0x9f27e6b1a0c54d11};
const napi_type_tag* tag(const hnsw_lite_index*) { return &kIndexTag; }
const napi_type_tag* tag(const hnsw_lite_collection*) { return &kCollectionTag; }

template <class T>
napi_value handle(napi_env env, Shared<T> p) {
    auto held = std::make_unique<Shared<T>>(std::move(p));
    napi_value out;
    check(env, napi_create_external(env, held.get(), [](napi_env, void* data, void*) { delete static_cast<Shared<T>*>(data); }, nullptr, &out));
    held.release();
    check(env, napi_type_tag_object(env, out, tag(static_cast<T*>(nullptr))));
    return out;
}

struct Task {
    std::function<hnsw_lite_status()> work;
    std::function<napi_value(napi_env)> result = undefined;
    std::vector<napi_ref> kept;  // arrays the work reads in place
    hnsw_lite_status status = HNSW_LITE_OK;
    std::string message;
    napi_deferred deferred = nullptr;
    napi_async_work job = nullptr;

    void run() noexcept {
        try {
            status = work();
            if (status != HNSW_LITE_OK) message = hnsw_lite_last_error();  // (of this thread)
        } catch (const std::exception& e) {
            status = HNSW_LITE_OUT_OF_MEMORY;
            try {
                message = e.what();
            } catch (...) {
            }
        }
    }
};

/// The arguments of one call.
class Arguments {
public:
    Arguments(napi_env env, napi_callback_info info) : env_(env) {
        std::size_t n = values_.size();
        check(env, napi_get_cb_info(env, info, &n, values_.data(), nullptr, nullptr));
        count_ = n;
    }
    napi_env env() const { return env_; }
    Task& task() { return *task_; }
    std::unique_ptr<Task> release() { return std::move(task_); }

    napi_valuetype type(std::size_t i) const {
        napi_valuetype t = napi_undefined;
        if (i < count_) check(env_, napi_typeof(env_, values_[i], &t));
        return t;
    }
    bool given(std::size_t i) const { return type(i) != napi_undefined && type(i) != napi_null; }

    std::string string(std::size_t i, const char* name) const {
        if (type(i) != napi_string) wrong(name, "a string");
        std::size_t n = 0;
        check(env_, napi_get_value_string_utf8(env_, values_[i], nullptr, 0, &n));
        std::string s(n, '\0');
        check(env_, napi_get_value_string_utf8(env_, values_[i], s.data(), n + 1, &n));
        if (s.find('\0') != std::string::npos) wrong(name, "a string without zero characters");
        return s;
    }
    std::size_t size(std::size_t i, const char* name) const {
        double d = -1;
        if (type(i) == napi_number) check(env_, napi_get_value_double(env_, values_[i], &d));
        if (!(d >= 0 && d <= 9007199254740991.0) || d != static_cast<double>(static_cast<std::uint64_t>(d))) wrong(name, "an integer of 0 or more");
        return static_cast<std::size_t>(d);
    }
    /// A safe integer or a BigInt of 0 to 2^64 - 1.
    std::uint64_t id(std::size_t i) const {
        if (type(i) != napi_bigint) return size(i, "id");
        std::uint64_t v = 0;
        bool exact = false;
        check(env_, napi_get_value_bigint_uint64(env_, values_[i], &v, &exact));
        if (!exact) wrong("id", "between 0 and 2^64 - 1");
        return v;
    }
    bool flag(std::size_t i) const {
        bool b = false;
        if (type(i) == napi_boolean) check(env_, napi_get_value_bool(env_, values_[i], &b));
        return b;
    }

    /// The values of a typed array, in place. With `keep`, the array stays alive until the
    /// task is done.
    template <class T>
    std::pair<const T*, std::size_t> view(std::size_t i, napi_typedarray_type want, const char* name, const char* kind, bool keep = false) {
        bool is = false;
        if (i < count_) check(env_, napi_is_typedarray(env_, values_[i], &is));
        napi_typedarray_type t = napi_int8_array;
        std::size_t n = 0;
        void* data = nullptr;
        if (is) check(env_, napi_get_typedarray_info(env_, values_[i], &t, &n, &data, nullptr, nullptr));
        if (!is || t != want) wrong(name, kind);
        if (keep) {
            napi_ref ref;
            check(env_, napi_create_reference(env_, values_[i], 1, &ref));
            task_->kept.push_back(ref);
        }
        return {static_cast<const T*>(data), n};
    }
    std::pair<const float*, std::size_t> floats(std::size_t i, const char* name, bool keep = false) { return view<float>(i, napi_float32_array, name, "a Float32Array", keep); }

    template <class T>
    Shared<T> object(std::size_t i) const {
        bool ours = false;
        if (type(i) == napi_external) check(env_, napi_check_object_type_tag(env_, values_[i], tag(static_cast<T*>(nullptr)), &ours));
        if (!ours) wrong("this", "open (it was closed)");
        void* p = nullptr;
        check(env_, napi_get_value_external(env_, values_[i], &p));
        const Shared<T>& held = *static_cast<Shared<T>*>(p);
        if (!held) wrong("this", "open (it was closed)");
        return held;
    }
    napi_value operator[](std::size_t i) const { return values_[i]; }
    std::size_t count() const { return count_; }

private:
    [[noreturn]] void wrong(const char* name, const char* expected) const {
        napi_throw_type_error(env_, code_of(HNSW_LITE_INVALID_ARGUMENT), (std::string(name) + " must be " + expected).c_str());
        throw Pending();
    }
    napi_env env_;
    std::array<napi_value, 12> values_{};
    std::size_t count_ = 0;
    std::unique_ptr<Task> task_ = std::make_unique<Task>();
};

void release(napi_env env, Task& t) {
    for (const napi_ref r : t.kept) napi_delete_reference(env, r);
    t.kept.clear();
}

/// Runs what the arguments made a task of: now, or on a thread if the last one says "async".
napi_value finish(Arguments& a) {
    const napi_env env = a.env();
    std::unique_ptr<Task> t = a.release();
    const std::size_t last = a.count() - 1;
    if (a.type(last) != napi_boolean || !a.flag(last)) {
        t->run();
        release(env, *t);
        if (t->status == HNSW_LITE_OK) return t->result(env);
        napi_throw(env, error(env, t->status, t->message));
        throw Pending();
    }
    napi_value promise;
    check(env, napi_create_promise(env, &t->deferred, &promise));
    check(env, napi_create_async_work(
                   env, nullptr, text(env, "hnsw-lite"), [](napi_env, void* p) { static_cast<Task*>(p)->run(); },
                   [](napi_env env, napi_status, void* p) {
                       const std::unique_ptr<Task> t(static_cast<Task*>(p));
                       release(env, *t);
                       napi_delete_async_work(env, t->job);
                       try {
                           if (t->status == HNSW_LITE_OK) napi_resolve_deferred(env, t->deferred, t->result(env));
                           else napi_reject_deferred(env, t->deferred, error(env, t->status, t->message));
                       } catch (const std::exception& e) {
                           napi_value why;
                           if (napi_create_string_utf8(env, e.what(), NAPI_AUTO_LENGTH, &why) == napi_ok) napi_reject_deferred(env, t->deferred, why);
                       } catch (const Pending&) {
                           napi_value why;
                           if (napi_get_and_clear_last_exception(env, &why) == napi_ok) napi_reject_deferred(env, t->deferred, why);
                       }
                   },
                   t.get(), &t->job));
    check(env, napi_queue_async_work(env, t->job));
    t.release();
    return promise;
}

/// A string of the library, freed when read.
std::string taken(char* s) {
    const std::unique_ptr<char, decltype(&hnsw_lite_string_free)> p(s, hnsw_lite_string_free);
    return s ? s : "";
}

/// `metadata` or `options` JSON: null for none.
struct Text {
    bool given = false;
    std::string s;
    const char* c() const { return given ? s.c_str() : nullptr; }
};
Text optional(const Arguments& a, std::size_t i, const char* name) { return a.given(i) ? Text{true, a.string(i, name)} : Text{}; }

using Body = void (*)(Arguments&);
template <Body body>
napi_value entry(napi_env env, napi_callback_info info) {
    try {
        Arguments a(env, info);
        try {
            body(a);
        } catch (...) {
            release(env, a.task());
            throw;
        }
        return finish(a);
    } catch (const Pending&) {
    } catch (const std::exception& e) {
        napi_throw_error(env, code_of(HNSW_LITE_OUT_OF_MEMORY), e.what());
    }
    return nullptr;
}

/// A task that makes an index or collection.
template <class T, class Make>
void makes(Arguments& a, Make make) {
    auto made = std::make_shared<Shared<T>>();
    a.task().work = [made, make = std::move(make)] {
        T* p = nullptr;
        const hnsw_lite_status s = make(&p);
        if (s == HNSW_LITE_OK) *made = shared(p);
        return s;
    };
    a.task().result = [made](napi_env env) { return handle(env, std::move(*made)); };
}
/// A task whose answer is a boolean, a string, ...
template <class T>
std::shared_ptr<T> answers(Arguments& a, napi_value (*make)(napi_env, const T&)) {
    auto out = std::make_shared<T>();
    a.task().result = [out, make](napi_env env) { return make(env, *out); };
    return out;
}
napi_value yes_no(napi_env env, const std::int32_t& v) { return boolean(env, v != 0); }

// create(kind, dim, metric, options)
void create(Arguments& a) {
    const auto kind = static_cast<hnsw_lite_kind>(a.size(0, "kind")), metric = static_cast<hnsw_lite_metric>(a.size(2, "metric"));
    const std::size_t dim = a.size(1, "dim");
    makes<hnsw_lite_index>(a, [=, o = optional(a, 3, "options")](hnsw_lite_index** out) { return hnsw_lite_index_create(kind, dim, metric, o.c(), out); });
}
// open(path, kind, dim, metric, options)
void open(Arguments& a) {
    const auto kind = static_cast<hnsw_lite_kind>(a.size(1, "kind")), metric = static_cast<hnsw_lite_metric>(a.size(3, "metric"));
    const std::size_t dim = a.size(2, "dim");
    makes<hnsw_lite_index>(a, [=, path = a.string(0, "path"), o = optional(a, 4, "options")](hnsw_lite_index** out) { return hnsw_lite_index_open(path.c_str(), kind, dim, metric, o.c(), out); });
}
// load(path, mapped)
void load(Arguments& a) {
    makes<hnsw_lite_index>(a, [path = a.string(0, "path"), mapped = a.flag(1)](hnsw_lite_index** out) { return hnsw_lite_index_load(path.c_str(), mapped, out); });
}
// save(index, path, mapped)
void save(Arguments& a) {
    a.task().work = [x = a.object<hnsw_lite_index>(0), path = a.string(1, "path"), mapped = a.flag(2)] {
        return mapped ? hnsw_lite_index_save_mapped(x.get(), path.c_str()) : hnsw_lite_index_save(x.get(), path.c_str());
    };
}
// close(handle)
template <class T>
void close(Arguments& a) {
    (void)a.object<T>(0);
    void* p = nullptr;
    check(a.env(), napi_get_value_external(a.env(), a[0], &p));
    a.task().work = [held = std::move(*static_cast<Shared<T>*>(p))]() mutable {
        held.reset();  // frees it here, unless other work still uses it: then that does, when done
        return HNSW_LITE_OK;
    };
}
// size(handle), dim(index)
template <class T, std::size_t (*read)(const T*)>
void number(Arguments& a) {
    a.task().work = [] { return HNSW_LITE_OK; };
    a.task().result = [x = a.object<T>(0)](napi_env env) {
        napi_value v;
        check(env, napi_create_double(env, static_cast<double>(read(x.get())), &v));
        return v;
    };
}
// add(index, id, vector, metadata, replace)
void add(Arguments& a) {
    const auto [v, n] = a.floats(2, "vector");
    a.task().work = [x = a.object<hnsw_lite_index>(0), id = a.id(1), v = std::vector<float>(v, v + n), m = optional(a, 3, "metadata"), replace = a.flag(4)] {
        return (replace ? hnsw_lite_index_upsert : hnsw_lite_index_add)(x.get(), id, v.data(), v.size(), m.c());
    };
}
// addBatch(index, ids, vectors, metadata, threads)
void add_batch(Arguments& a) {
    const auto x = a.object<hnsw_lite_index>(0);
    const auto ids = a.view<std::uint64_t>(1, napi_biguint64_array, "ids", "a BigUint64Array", true);
    const auto v = a.floats(2, "vectors", true);
    const std::size_t dim = hnsw_lite_index_dim(x.get());
    if (v.second / dim != ids.second || v.second % dim != 0) {
        napi_throw_range_error(a.env(), code_of(HNSW_LITE_INVALID_ARGUMENT), (std::to_string(v.second) + " values for " + std::to_string(ids.second) + " vectors of " + std::to_string(dim)).c_str());
        throw Pending();
    }
    a.task().work = [=, m = optional(a, 3, "metadata"), threads = a.size(4, "threads")] {
        return hnsw_lite_index_add_batch(x.get(), ids.first, v.first, ids.second, dim, m.c(), threads);
    };
}
// remove(index, id), contains(index, id)
template <class T, hnsw_lite_status (*call)(T*, std::uint64_t, std::int32_t*)>
void by_id(Arguments& a) {
    a.task().work = [x = a.object<hnsw_lite_index>(0), id = a.id(1), out = answers<std::int32_t>(a, yes_no)] { return call(x.get(), id, out.get()); };
}
// getVector(index, id)
void get_vector(Arguments& a) {
    struct Out {
        std::int32_t found = 0;
        std::vector<float> v;
    };
    a.task().work = [x = a.object<hnsw_lite_index>(0), id = a.id(1),
                     out = answers<Out>(a, [](napi_env env, const Out& o) { return o.found ? array(env, napi_float32_array, o.v) : undefined(env); })] {
        out->v.resize(hnsw_lite_index_dim(x.get()));
        return hnsw_lite_index_get_vector(x.get(), id, out->v.data(), out->v.size(), &out->found);
    };
}
// getMetadata(index, id): JSON
void get_metadata(Arguments& a) {
    a.task().work = [x = a.object<hnsw_lite_index>(0), id = a.id(1), out = answers<Text>(a, [](napi_env env, const Text& t) { return t.given ? text(env, t.s) : undefined(env); })] {
        char* s = nullptr;
        const hnsw_lite_status status = hnsw_lite_index_get_metadata(x.get(), id, &s);
        out->given = s != nullptr;
        out->s = taken(s);
        return status;
    };
}
// setMetadata(index, id, metadata)
void set_metadata(Arguments& a) {
    a.task().work = [x = a.object<hnsw_lite_index>(0), id = a.id(1), m = a.string(2, "metadata"), out = answers<std::int32_t>(a, yes_no)] {
        return hnsw_lite_index_set_metadata(x.get(), id, m.c_str(), out.get());
    };
}
// search(index, queries, k, ef, options, threads, batch): [ids, distances, counts]; without batch, [ids, distances]
void search(Arguments& a) {
    struct Out {
        bool batch = false;
        std::vector<std::uint64_t> ids;
        std::vector<float> distances;
        std::vector<std::size_t> counts;
    };
    const auto x = a.object<hnsw_lite_index>(0);
    const auto [q, n] = a.floats(1, "query");
    const bool batch = a.flag(6);
    const std::size_t dim = hnsw_lite_index_dim(x.get());
    if (batch && n % dim != 0) {
        napi_throw_range_error(a.env(), code_of(HNSW_LITE_INVALID_ARGUMENT), (std::to_string(n) + " values are not whole queries of " + std::to_string(dim)).c_str());
        throw Pending();
    }
    const auto out = answers<Out>(a, [](napi_env env, const Out& o) {
        napi_value list, counts;
        check(env, napi_create_array(env, &list));
        check(env, napi_set_element(env, list, 0, array(env, napi_biguint64_array, o.ids)));
        check(env, napi_set_element(env, list, 1, array(env, napi_float32_array, o.distances)));
        counts = array(env, napi_uint32_array, std::vector<std::uint32_t>(o.counts.begin(), o.counts.end()));
        if (o.batch) check(env, napi_set_element(env, list, 2, counts));
        return list;
    });
    out->batch = batch;
    a.task().work = [=, q = std::vector<float>(q, q + n), k = a.size(2, "k"), ef = a.size(3, "ef"), o = optional(a, 4, "options"), threads = a.size(5, "threads")] {
        const std::size_t queries = batch ? q.size() / dim : 1;
        const std::size_t most = std::min(k, hnsw_lite_index_size(x.get()));  // (no larger arrays than there can be results)
        if (most != 0 && queries > std::numeric_limits<std::size_t>::max() / 8 / most) throw std::length_error("too many results");
        out->ids.resize(queries * most);
        out->distances.resize(queries * most);
        out->counts.resize(queries);
        const hnsw_lite_status s = batch ? hnsw_lite_index_search_batch(x.get(), q.data(), queries, dim, most, ef, o.c(), threads, out->ids.data(), out->distances.data(), out->counts.data())
                                         : hnsw_lite_index_search(x.get(), q.data(), q.size(), most, ef, o.c(), out->ids.data(), out->distances.data(), out->counts.data());
        if (!batch && s == HNSW_LITE_OK) out->ids.resize(out->counts[0]), out->distances.resize(out->counts[0]);
        return s;
    };
}
// call(handle, operation, arguments): JSON
template <class T, hnsw_lite_status (*run)(T*, const char*, const char*, char**)>
void call(Arguments& a) {
    a.task().work = [x = a.object<T>(0), op = a.string(1, "operation"), args = optional(a, 2, "arguments"), out = answers<std::string>(a, text)] {
        char* s = nullptr;
        const hnsw_lite_status status = run(x.get(), op.c_str(), args.c(), &s);
        *out = taken(s);
        return status;
    };
}
// observe(handle, name, recallEvery)
template <class T, hnsw_lite_status (*run)(T*, const char*, std::size_t)>
void observe(Arguments& a) {
    a.task().work = [x = a.object<T>(0), name = optional(a, 1, "name"), every = a.size(2, "recallEvery")] { return run(x.get(), name.c(), every); };
}
// openCollection(path or null, options), loadCollection(path), saveCollection(collection, path)
void open_collection(Arguments& a) {
    makes<hnsw_lite_collection>(a, [path = optional(a, 0, "path"), o = optional(a, 1, "options")](hnsw_lite_collection** out) { return hnsw_lite_collection_open(path.c(), o.c(), out); });
}
void load_collection(Arguments& a) {
    makes<hnsw_lite_collection>(a, [path = a.string(0, "path")](hnsw_lite_collection** out) { return hnsw_lite_collection_load(path.c_str(), out); });
}
void save_collection(Arguments& a) {
    a.task().work = [x = a.object<hnsw_lite_collection>(0), path = a.string(1, "path")] { return hnsw_lite_collection_save(x.get(), path.c_str()); };
}
// metrics(), version()
void metrics(Arguments& a) {
    a.task().work = [out = answers<std::string>(a, text)] {
        char* s = nullptr;
        const hnsw_lite_status status = hnsw_lite_metrics(&s);
        *out = taken(s);
        return status;
    };
}
void version(Arguments& a) {
    a.task().work = [out = answers<std::string>(a, text)] {
        *out = hnsw_lite_version();
        return HNSW_LITE_OK;
    };
}

napi_value init(napi_env env, napi_value exports) {
    const auto method = [](const char* name, napi_callback f) { return napi_property_descriptor{name, nullptr, f, nullptr, nullptr, nullptr, napi_enumerable, nullptr}; };
    const napi_property_descriptor all[] = {
        method("create", entry<create>), method("open", entry<open>), method("load", entry<load>), method("save", entry<save>),
        method("close", entry<close<hnsw_lite_index>>), method("size", entry<number<hnsw_lite_index, hnsw_lite_index_size>>), method("dim", entry<number<hnsw_lite_index, hnsw_lite_index_dim>>),
        method("add", entry<add>), method("addBatch", entry<add_batch>), method("remove", entry<by_id<hnsw_lite_index, hnsw_lite_index_remove>>),
        method("contains", entry<by_id<const hnsw_lite_index, hnsw_lite_index_contains>>), method("getVector", entry<get_vector>), method("getMetadata", entry<get_metadata>),
        method("setMetadata", entry<set_metadata>), method("search", entry<search>), method("call", entry<call<hnsw_lite_index, hnsw_lite_index_call>>),
        method("observe", entry<observe<hnsw_lite_index, hnsw_lite_index_observe>>),
        method("openCollection", entry<open_collection>), method("loadCollection", entry<load_collection>), method("saveCollection", entry<save_collection>),
        method("closeCollection", entry<close<hnsw_lite_collection>>), method("collectionSize", entry<number<hnsw_lite_collection, hnsw_lite_collection_size>>),
        method("collectionCall", entry<call<hnsw_lite_collection, hnsw_lite_collection_call>>), method("collectionObserve", entry<observe<hnsw_lite_collection, hnsw_lite_collection_observe>>),
        method("metrics", entry<metrics>), method("version", entry<version>),
    };
    if (napi_define_properties(env, exports, sizeof all / sizeof all[0], all) != napi_ok) return nullptr;
    return exports;
}

}  // namespace

NAPI_MODULE(hnsw_lite, init)
