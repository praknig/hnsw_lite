/**
 * @file bindings.cpp
 * @brief The Python extension module hnsw_lite_lib._core (pybind11).
 *
 * Conventions:
 *  - Vectors are NumPy arrays (any float dtype and layout: converted to
 *    contiguous float32) or anything NumPy can convert, such as lists.
 *  - IDs are unsigned 64-bit integers; batch results come back as NumPy arrays
 *    of shape (n, k), padded with ID 2**64 - 1 and distance +inf where fewer
 *    than k results exist.
 *  - Metadata is a dict: int, float, bool, str, or a list/tuple/set of str
 *    (tags); None clears a field in set_metadata.
 *  - Sparse vectors are dicts {term: weight} or pairs (indices, values).
 *  - Several vectors of one document are a 2-D array (n, dim); one is a single row.
 *  - Python objects are converted first; the library then runs without the GIL,
 *    so other Python threads can search at the same time.
 */
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cctype>
#include <cmath>
#include <deque>
#include <limits>
#include <mutex>

#include "inspect.h"
#include "facets.h"
#include "collection.h"
#include "disk_index.h"
#include "flat_index.h"
#include "hnsw_index.h"
#include "multivector.h"
#include "observe.h"
#include "serialize.h"
#include "sparse.h"
#include "vector_files.h"
#if defined(HNSW_LITE_SERVER)
#include "server.h"
#endif

namespace py = pybind11;
using namespace vecdb;

namespace {

/// A method without arguments, called on a reference: pybind11 checks references, but hands a
/// method pointer the null pointer it makes of None (Collection.payload_indexes(None), say).
template <class R, class T>
auto on_object(R (T::*method)() const) {
    return [method](const T& self) -> R { return (self.*method)(); };
}
template <class R, class T>
auto on_object(R (T::*method)()) {
    return [method](T& self) -> R { return (self.*method)(); };
}


/// A Python integer, which may be larger than the library's.
std::int64_t to_int(const py::handle& v) {
    int over = 0;
    const long long x = PyLong_AsLongLongAndOverflow(v.ptr(), &over);
    if (over) throw py::value_error("integer out of range: 64 bits are the most");
    if (x == -1 && PyErr_Occurred()) throw py::error_already_set();
    return x;
}


using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
constexpr std::uint64_t kMissing = std::numeric_limits<std::uint64_t>::max();

// ---------------------------------------------------------------- conversions

/// A 1-D vector from any array-like.
std::vector<float> to_vector(const py::handle& obj, const char* what) {
    FloatArray a = FloatArray::ensure(obj);
    if (!a) throw py::type_error(std::string(what) + ": expected a sequence of numbers");
    if (a.ndim() != 1) throw py::value_error(std::string(what) + ": expected a 1-D array, got " + std::to_string(a.ndim()) + " dimensions");
    return std::vector<float>(a.data(), a.data() + a.size());
}

/// A 2-D matrix (n x dim) from any array-like; a 1-D one is one row.
FloatArray to_matrix(const py::handle& obj, const char* what) {
    FloatArray a = FloatArray::ensure(obj);
    if (!a) throw py::type_error(std::string(what) + ": expected a 2-D array of numbers");
    if (a.ndim() == 1) a = a.reshape({py::ssize_t(1), a.shape(0)});
    if (a.ndim() != 2) throw py::value_error(std::string(what) + ": expected a 2-D array (n, dim)");
    return a;
}

/// IDs: non-negative integers. Checked before any conversion: NumPy's cast to an
/// unsigned type would wrap -3 around to 2**64 - 3 without a word.
std::vector<std::uint64_t> to_ids(const py::handle& obj) {
    if (py::isinstance<py::bool_>(obj)) throw py::type_error("ids: expected integers, got a bool");
    if (py::isinstance<py::int_>(obj)) {
        if (obj.cast<py::int_>() < py::int_(0)) throw py::value_error("ids must be non-negative");
        const unsigned long long x = PyLong_AsUnsignedLongLong(obj.ptr());
        if (PyErr_Occurred()) {
            PyErr_Clear();
            throw py::value_error("ids must be from 0 to 2^64 - 1");
        }
        return {x};
    }
    py::array a = py::array::ensure(obj);
    if (!a) throw py::type_error("ids: expected integers");
    const char kind = a.dtype().kind();
    if ((kind == 'f' || kind == 'O') && a.ndim() == 1 && !py::isinstance<py::array>(obj)) {
        // NumPy has no type for a list with integers on both sides of 2^63, and makes them
        // floats or objects: each is taken as it is.
        std::vector<std::uint64_t> out;
        for (const auto v : obj) {
            if (py::isinstance<py::bool_>(v) || !PyIndex_Check(v.ptr())) throw py::type_error("ids: expected integers");
            const auto whole = py::reinterpret_steal<py::object>(PyNumber_Index(v.ptr()));
            if (!whole) throw py::error_already_set();
            const unsigned long long x = PyLong_AsUnsignedLongLong(whole.ptr());
            if (PyErr_Occurred()) {
                PyErr_Clear();
                throw py::value_error("ids must be from 0 to 2^64 - 1");
            }
            out.push_back(x);
        }
        return out;
    }
    if (a.size() > 0 && kind != 'i' && kind != 'u') throw py::type_error("ids: expected integers");
    if (a.ndim() != 1) throw py::value_error("ids: expected a 1-D sequence");
    if (kind == 'i') {
        const auto s = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(a);
        for (py::ssize_t i = 0; i < s.size(); ++i)
            if (s.data()[i] < 0) throw py::value_error("ids must be non-negative");
    }
    const auto u = py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>::ensure(a);
    return std::vector<std::uint64_t>(u.data(), u.data() + u.size());
}

/// Text for Python. What is not UTF-8 (a file written from C++ may hold any bytes) is replaced:
/// one such document must not make a search that returns it fail.
py::str text_out(const std::string& s) {
    PyObject* const text = PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), "replace");
    if (!text) throw py::error_already_set();
    return py::reinterpret_steal<py::str>(text);
}

/// Text to be stored: pybind11 takes `bytes` for it too, but they must be UTF-8 (UnicodeDecodeError).
const std::string& checked_text(const std::string& s) {
    (void)py::str(s);
    return s;
}

std::string text_in(const py::handle& v) {
    if (!py::isinstance<py::str>(v) && !py::isinstance<py::bytes>(v))
        throw py::type_error("text: expected a str, got " + std::string(py::str(py::type::of(v).attr("__name__"))));
    return checked_text(v.cast<std::string>());
}

bool is_tags(const py::handle& v) { return py::isinstance<py::list>(v) || py::isinstance<py::tuple>(v) || py::isinstance<py::set>(v) || py::isinstance<py::frozenset>(v); }

Metadata to_metadata(const py::handle& obj) {
    Metadata m;
    if (obj.is_none()) return m;
    if (!py::isinstance<py::dict>(obj)) throw py::type_error("metadata: expected a dict");
    for (auto item : py::reinterpret_borrow<py::dict>(obj)) {
        const std::string name = py::str(item.first);
        const py::handle v = item.second;
        if (v.is_none()) m.unset(name);
        else if (py::isinstance<py::bool_>(v)) m.set(name, v.cast<bool>());  // before int: bool is an int in Python
        else if (py::isinstance<py::int_>(v)) m.set(name, to_int(v));
        else if (py::isinstance<py::float_>(v)) m.set(name, v.cast<double>());
        else if (py::isinstance<py::str>(v)) m.set(name, v.cast<std::string>());
        else if (is_tags(v)) {
            std::vector<std::string> tags;
            for (auto t : v) {
                if (!py::isinstance<py::str>(t)) throw py::type_error("metadata '" + name + "': tags must be strings");
                tags.push_back(t.cast<std::string>());
            }
            m.set_tags(name, std::move(tags));
        } else if (py::hasattr(v, "item")) {  // NumPy scalars: their Python equivalent
            py::dict plain;
            plain[item.first] = v.attr("item")();
            const Metadata one = to_metadata(plain);
            m.set(name, *one.get(name));
        } else {
            throw py::type_error("metadata '" + name + "': expected int, float, bool, str or a list of str, got " +
                                 std::string(py::str(py::type::of(v).attr("__name__"))));
        }
    }
    return m;
}

py::object value_to_py(const Value& v) {
    switch (v.type) {
        case FieldType::Int: return py::int_(v.i);
        case FieldType::Float: return py::float_(v.f);
        case FieldType::Bool: return py::bool_(v.b);
        case FieldType::Keyword: return text_out(v.s);
        case FieldType::Tags: {
            py::list tags(v.tags.size());
            for (std::size_t i = 0; i < v.tags.size(); ++i) tags[i] = text_out(v.tags[i]);
            return tags;
        }
    }
    return py::none();  // GCOVR_EXCL_LINE
}

/// Facet requests from Python: each a field name (the defaults) or a dict with "field"
/// and optionally "limit", "ranges" (boundaries) and "distinct".
std::vector<FacetRequest> to_facet_requests(const py::handle& fields) {
    if (py::isinstance<py::str>(fields)) throw py::type_error("facets: give a list of fields (or dicts), not one string");
    std::vector<FacetRequest> out;
    for (const py::handle item : fields) {
        FacetRequest r;
        if (py::isinstance<py::str>(item)) {
            r.field = item.cast<std::string>();
        } else if (py::isinstance<py::dict>(item)) {
            const py::dict d = py::reinterpret_borrow<py::dict>(item);
            for (const auto& [k, v] : d) {
                const std::string key = py::str(k);
                if (key == "field") r.field = v.cast<std::string>();
                else if (key == "limit") {
                    if (v.cast<long long>() < 0) throw py::value_error("facets: limit must not be negative");
                    r.limit = v.cast<std::size_t>();
                } else if (key == "ranges") {
                    for (const py::handle b : v) r.boundaries.push_back(b.cast<double>());
                } else if (key == "distinct") r.distinct = v.cast<bool>();
                else throw py::value_error("facets: unknown option '" + key + "' (field, limit, ranges, distinct)");
            }
            if (r.field.empty()) throw py::value_error("facets: each dict needs a \"field\"");
        } else {
            throw py::type_error("facets: each request is a field name or a dict");
        }
        out.push_back(std::move(r));
    }
    return out;
}

py::object value_to_py(const Value& v);

/// The results as {field: {"total", "missing", "values": [(value, count), ...], "other",
/// "buckets": [{"from", "to", "count"}, ...], "distinct"}}, in request order.
py::dict from_facets(const std::vector<FacetResult>& results) {
    py::dict out;
    for (const FacetResult& r : results) {
        py::dict d;
        d["total"] = r.total;
        d["missing"] = r.missing;
        py::list values;
        for (const FacetValue& v : r.values) values.append(py::make_tuple(value_to_py(v.value), v.count));
        d["values"] = values;
        d["other"] = r.other;
        py::list buckets;
        for (const FacetBucket& b : r.buckets) {
            py::dict bucket;
            bucket["from"] = b.from ? py::object(py::float_(*b.from)) : py::none();
            bucket["to"] = b.to ? py::object(py::float_(*b.to)) : py::none();
            bucket["count"] = b.count;
            buckets.append(bucket);
        }
        d["buckets"] = buckets;
        d["distinct"] = r.distinct ? py::object(py::int_(*r.distinct)) : py::none();
        out[text_out(r.field)] = d;
    }
    return out;
}

/// A schema as {field: "int" | "float" | "bool" | "keyword" | "tags"}.
py::dict from_schema(const Schema& schema) {
    py::dict d;
    for (const FieldSpec& f : schema.fields()) {
        const char* t = f.type == FieldType::Int ? "int" : f.type == FieldType::Float ? "float" : f.type == FieldType::Bool ? "bool"
                      : f.type == FieldType::Keyword ? "keyword" : "tags";
        if (f.name != "_key" && f.name != "_expires_at") d[text_out(f.name)] = t;  // a collection's own fields stay hidden
    }
    return d;
}

py::dict from_metadata(const Metadata& m) {
    py::dict d;
    for (const auto& [name, value] : m.fields())
        if (value) d[text_out(name)] = value_to_py(*value);
    return d;
}

/// A sparse term: an integer in [0, 2**32), checked before conversion (a cast
/// would wrap -1 around to 4294967295 without a word).
std::uint32_t to_term(const py::handle& t) {
    py::object x = py::reinterpret_borrow<py::object>(t);
    if (!py::isinstance<py::int_>(x) && py::hasattr(x, "item")) x = x.attr("item")();  // NumPy integers
    if (!py::isinstance<py::int_>(x) || py::isinstance<py::bool_>(x)) throw py::type_error("sparse: terms must be integers");
    if (x.cast<py::int_>() < py::int_(0) || x.cast<py::int_>() > py::int_(0xFFFFFFFFull))
        throw py::value_error("sparse: terms must be in [0, 2**32)");
    return x.cast<std::uint32_t>();
}

SparseVector to_sparse(const py::handle& obj) {
    SparseVector v;
    if (obj.is_none()) return v;
    if (py::isinstance<py::dict>(obj)) {
        for (auto item : py::reinterpret_borrow<py::dict>(obj)) {
            v.indices.push_back(to_term(item.first));
            v.values.push_back(item.second.cast<float>());
        }
        return v;
    }
    if (py::isinstance<py::tuple>(obj) && py::len(obj) == 2) {
        const auto t = py::reinterpret_borrow<py::tuple>(obj);
        py::array idx = py::array::ensure(t[0]);
        if (!idx || idx.ndim() != 1) throw py::type_error("sparse: indices must be a 1-D sequence of integers");
        const char kind = idx.dtype().kind();
        if (idx.size() > 0 && kind != 'i' && kind != 'u') throw py::type_error("sparse: terms must be integers");
        auto add = [&](auto term, bool negative) {
            if (negative || term > 0xFFFFFFFFu) throw py::value_error("sparse: terms must be in [0, 2**32)");
            v.indices.push_back(static_cast<std::uint32_t>(term));
        };
        if (kind == 'u') {
            const auto u = py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>::ensure(idx);
            for (py::ssize_t i = 0; i < u.size(); ++i) add(u.data()[i], false);
        } else {
            const auto w = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(idx);
            for (py::ssize_t i = 0; i < w.size(); ++i) add(static_cast<std::uint64_t>(w.data()[i]), w.data()[i] < 0);
        }
        v.values = to_vector(t[1], "sparse values");
        return v;
    }
    throw py::type_error("sparse: expected a dict {term: weight} or a pair (indices, values)");
}

py::dict from_sparse(const SparseVector& v) {
    py::dict d;
    for (std::size_t i = 0; i < v.size(); ++i) d[py::int_(v.indices[i])] = py::float_(v.values[i]);
    return d;
}

/// Several vectors, one after another, as an array (n, dim).
py::object rows_to_py(const std::vector<float>& v, std::size_t dim) {
    py::array_t<float> a({static_cast<py::ssize_t>(dim ? v.size() / dim : 0), static_cast<py::ssize_t>(dim)});
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

/// Named vectors, {name: a vector, or several as rows}: one after another either way.
std::map<std::string, std::vector<float>> to_named(const py::handle& obj) {
    std::map<std::string, std::vector<float>> out;
    if (obj.is_none()) return out;
    if (!py::isinstance<py::dict>(obj)) throw py::type_error("vectors: expected a dict {name: vector}");
    for (auto item : py::reinterpret_borrow<py::dict>(obj)) {
        const std::string name = py::str(item.first);
        if (item.second.is_none()) continue;
        const FloatArray a = to_matrix(item.second, ("vectors[" + name + "]").c_str());
        out[name].assign(a.data(), a.data() + a.size());
    }
    return out;
}

/// A document as a dict, the same for get() and scan(): "id", "vector" (NumPy array or
/// None), "text", "sparse" (dict or None), "metadata", plus "key" and "expires_at" when set.
/// `fields`: the collection's named vectors, whose multi ones become 2-D arrays.
py::dict from_record(const DocumentRecord& r, const std::vector<VectorField>& fields) {
    py::dict d;
    d["id"] = r.id;
    d["vector"] = r.vector ? py::object(py::array_t<float>(static_cast<py::ssize_t>(r.vector->size()), r.vector->data())) : py::none();
    d["text"] = text_out(r.text);
    d["sparse"] = r.sparse ? py::object(from_sparse(*r.sparse)) : py::none();
    d["metadata"] = from_metadata(r.metadata);
    if (!fields.empty()) {
        py::dict named;
        for (const VectorField& f : fields)
            if (const auto v = r.vectors.find(f.name); v != r.vectors.end()) named[text_out(f.name)] = f.multi ? rows_to_py(v->second, f.dim) : py::object(py::array_t<float>(static_cast<py::ssize_t>(v->second.size()), v->second.data()));
        d["vectors"] = named;
    }
    if (r.key) d["key"] = text_out(*r.key);
    if (r.expires_at) d["expires_at"] = *r.expires_at;
    return d;
}

/// FieldType.INT, "int" or int, and so on: the names Collection takes.
FieldType to_field_type(const py::handle& t) {
    if (py::isinstance<FieldType>(t)) return t.cast<FieldType>();
    if (t.is(py::handle(reinterpret_cast<PyObject*>(&PyLong_Type)))) return FieldType::Int;
    if (t.is(py::handle(reinterpret_cast<PyObject*>(&PyFloat_Type)))) return FieldType::Float;
    if (t.is(py::handle(reinterpret_cast<PyObject*>(&PyBool_Type)))) return FieldType::Bool;
    if (t.is(py::handle(reinterpret_cast<PyObject*>(&PyUnicode_Type)))) return FieldType::Keyword;
    if (t.is(py::handle(reinterpret_cast<PyObject*>(&PyList_Type)))) return FieldType::Tags;
    if (!py::isinstance<py::str>(t)) throw py::type_error("schema: a field's type must be a FieldType, its name, or int, float, bool, str or list");
    std::string s = t.cast<std::string>();
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "int") return FieldType::Int;
    if (s == "float") return FieldType::Float;
    if (s == "bool") return FieldType::Bool;
    if (s == "keyword" || s == "str") return FieldType::Keyword;
    if (s == "tags") return FieldType::Tags;
    throw py::value_error("unknown field type '" + s + "'; expected int, float, bool, keyword, str or tags");
}

Schema to_schema(const py::handle& fields, bool strict) {
    std::vector<FieldSpec> specs;
    if (!fields.is_none())
        for (auto item : py::reinterpret_borrow<py::dict>(fields)) specs.push_back({py::str(item.first), to_field_type(item.second)});
    return strict ? Schema::strict(std::move(specs)) : Schema::dynamic(std::move(specs));
}

Metric to_metric(const py::handle& m) {
    if (py::isinstance<Metric>(m)) return m.cast<Metric>();
    if (py::isinstance<py::str>(m)) {
        std::string s = m.cast<std::string>();
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "l2" || s == "euclidean") return Metric::L2;
        if (s == "ip" || s == "inner_product" || s == "dot") return Metric::InnerProduct;
        if (s == "cosine") return Metric::Cosine;
        if (s == "l1" || s == "manhattan") return Metric::L1;
        if (s == "hamming") return Metric::Hamming;
        throw py::value_error("unknown metric '" + s + "'; expected l2, cosine, ip, l1 or hamming");
    }
    throw py::type_error("metric: expected Metric or str");
}

// A filter value of the right C++ type.
template <class Make>
Filter with_value(const py::handle& v, Make&& make) {
    if (py::isinstance<py::bool_>(v)) return make(v.cast<bool>());
    if (py::isinstance<py::int_>(v)) return make(to_int(v));
    if (py::isinstance<py::float_>(v)) return make(v.cast<double>());
    if (py::isinstance<py::str>(v)) return make(v.cast<std::string>());
    if (py::hasattr(v, "item")) return with_value(v.attr("item")(), make);  // NumPy scalars
    throw py::type_error("filter value: expected int, float, bool or str");
}

Filter filter_in(const std::string& field, const py::sequence& raw) {
    // NumPy scalars (np.bool_, np.int64, ...) as the Python values they stand for.
    py::list values;
    for (auto v : raw) {
        const bool plain = py::isinstance<py::bool_>(v) || py::isinstance<py::int_>(v) || py::isinstance<py::float_>(v) || py::isinstance<py::str>(v);
        values.append(!plain && py::hasattr(v, "item") ? v.attr("item")() : py::reinterpret_borrow<py::object>(v));
    }
    bool all_str = true, all_int = true, all_bool = true;
    for (auto v : values) {
        all_str = all_str && py::isinstance<py::str>(v);
        all_bool = all_bool && py::isinstance<py::bool_>(v);
        all_int = all_int && py::isinstance<py::int_>(v) && !py::isinstance<py::bool_>(v);
    }
    if (py::len(values) == 0) return Filter::in(field, std::vector<std::string>{});  // matches nothing
    if (all_str) return Filter::in(field, values.cast<std::vector<std::string>>());
    if (all_int) {
        std::vector<std::int64_t> ints;
        for (auto v : values) ints.push_back(to_int(v));
        return Filter::in(field, ints);
    }
    if (all_bool) {
        std::optional<Filter> f;
        for (auto v : values) f = f ? (*f || Filter::eq(field, v.cast<bool>())) : Filter::eq(field, v.cast<bool>());
        return *f;
    }
    std::vector<double> numbers;  // ints and floats mixed
    for (auto v : values) {
        if (!py::isinstance<py::int_>(v) && !py::isinstance<py::float_>(v)) throw py::type_error("filter values: expected all str, all bool, or all numbers");
        numbers.push_back(v.cast<double>());
    }
    return Filter::in(field, numbers);
}

/// (ids, distances) as NumPy arrays from one result list.
py::tuple results_1d(const std::vector<SearchResult>& r) {
    py::array_t<std::uint64_t> ids(static_cast<py::ssize_t>(r.size()));
    py::array_t<float> dist(static_cast<py::ssize_t>(r.size()));
    auto i = ids.mutable_unchecked<1>();
    auto d = dist.mutable_unchecked<1>();
    for (std::size_t j = 0; j < r.size(); ++j) {
        i(static_cast<py::ssize_t>(j)) = r[j].id;
        d(static_cast<py::ssize_t>(j)) = r[j].distance;
    }
    return py::make_tuple(ids, dist);
}

/// (ids, distances) of shape (n, k), padded with 2**64 - 1 and +inf.
py::tuple results_2d(const std::vector<std::vector<SearchResult>>& r, std::size_t k) {
    const auto n = static_cast<py::ssize_t>(r.size()), kk = static_cast<py::ssize_t>(k);
    py::array_t<std::uint64_t> ids({n, kk});
    py::array_t<float> dist({n, kk});
    auto i = ids.mutable_unchecked<2>();
    auto d = dist.mutable_unchecked<2>();
    for (py::ssize_t q = 0; q < n; ++q)
        for (py::ssize_t j = 0; j < kk; ++j) {
            const bool have = static_cast<std::size_t>(j) < r[static_cast<std::size_t>(q)].size();
            i(q, j) = have ? r[static_cast<std::size_t>(q)][static_cast<std::size_t>(j)].id : kMissing;
            d(q, j) = have ? r[static_cast<std::size_t>(q)][static_cast<std::size_t>(j)].distance : std::numeric_limits<float>::infinity();
        }
    return py::make_tuple(ids, dist);
}

using Seconds = std::optional<double>;
std::chrono::steady_clock::time_point deadline_in(double seconds) {
    if (std::isnan(seconds)) throw py::value_error("timeout: expected a number of seconds");
    // (A century is no limit, and stays in the clock's range.)
    return std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(std::clamp(seconds, 0.0, 3e9)));
}

SearchOptions search_options(const std::optional<Filter>& filter, Strategy strategy, std::optional<double> target_recall = std::nullopt) {
    SearchOptions o;
    o.target_recall = target_recall;
    o.filter = filter;
    o.strategy = strategy;
    return o;
}

/// ScoreModifiers from the canonical dict the Python layer builds (hnsw_lite_lib._modifiers).
std::optional<ScoreModifiers> to_modifiers(const py::handle& obj) {
    if (obj.is_none()) return std::nullopt;
    const auto d = py::reinterpret_borrow<py::dict>(obj);
    ScoreModifiers m;
    if (d.contains("decays"))
        for (auto x : d["decays"]) {
            const auto e = py::reinterpret_borrow<py::dict>(x);
            RecencyDecay r;
            r.field = e["field"].cast<std::string>();
            r.origin = e["origin"].cast<double>();
            r.half_life = e["half_life"].cast<double>();
            r.shape = e["shape"].cast<std::string>() == "linear" ? DecayShape::Linear : DecayShape::Exponential;
            r.missing = e["missing"].cast<double>();
            r.floor = e["floor"].cast<double>();
            m.decays.push_back(r);
        }
    if (d.contains("multipliers"))
        for (auto x : d["multipliers"]) {
            const auto e = py::reinterpret_borrow<py::dict>(x);
            m.multipliers.push_back({e["field"].cast<std::string>(), e["missing"].cast<double>(), e["min"].cast<double>(), e["max"].cast<double>()});
        }
    if (d.contains("boosts"))
        for (auto x : d["boosts"]) {
            const auto e = py::reinterpret_borrow<py::dict>(x);
            m.boosts.push_back({e["when"].cast<Filter>(), e["bonus"].cast<double>()});
        }
    if (d.contains("pool")) m.pool = d["pool"].cast<std::size_t>();
    return m;
}

/// (ids, distances, scores) as NumPy arrays: a search with modifiers.
py::tuple scored_1d(const std::vector<SearchResult>& r) {
    py::tuple t = results_1d(r);
    py::array_t<float> scores(static_cast<py::ssize_t>(r.size()));
    auto s = scores.mutable_unchecked<1>();
    for (std::size_t j = 0; j < r.size(); ++j) s(static_cast<py::ssize_t>(j)) = r[j].score;
    return py::make_tuple(t[0], t[1], scores);
}

py::dict health_dict(const HealthReport& h) {
    py::dict d;
    d["live"] = h.live;
    d["slots"] = h.slots;
    d["free_slots"] = h.free_slots;
    d["mean_degree"] = h.mean_degree;
    d["min_degree"] = h.min_degree;
    d["underfull"] = h.underfull;
    d["no_incoming"] = h.no_incoming;
    d["unreachable"] = h.unreachable;
    d["links_to_removed"] = h.links_to_removed;
    d["stale_links"] = h.stale_links;
    d["recall"] = h.recall ? py::object(py::float_(*h.recall)) : py::none();
    d["codec_error"] = h.codec_error ? py::object(py::float_(*h.codec_error)) : py::none();
    d["codec_error_retrained"] = h.codec_error_retrained ? py::object(py::float_(*h.codec_error_retrained)) : py::none();
    d["removals"] = h.removals;
    d["updates"] = h.updates;
    d["churn"] = h.churn();
    return d;
}

py::dict maintenance_dict(const MaintenanceReport& r) {
    py::dict d;
    d["elapsed_us"] = r.elapsed.count();
    d["health"] = r.health ? py::object(health_dict(*r.health)) : py::none();
    d["upkept"] = r.upkept;
    d["rebuilt"] = r.rebuilt;
    d["checkpointed"] = r.checkpointed;
    d["checkpoint_lsn"] = r.checkpoint_lsn;
    d["budget_exhausted"] = r.budget_exhausted;
    d["notes"] = r.notes;
    d["error"] = r.error;
    return d;
}

py::object opt(const std::optional<std::size_t>& v) { return v ? py::object(py::int_(*v)) : py::none(); }
py::object optf(const std::optional<float>& v) { return v ? py::object(py::float_(*v)) : py::none(); }

std::span<const float> queries_of(const FloatArray& a) { return {a.data(), static_cast<std::size_t>(a.size())}; }

/// The index methods HnswIndex and FlatIndex share.
template <class Index, class Class>
void bind_records(Class& c) {
    c.def("__len__", &Index::size)
        .def("__contains__", &Index::contains, py::arg("id"))
        .def_property_readonly("dim", on_object(&Index::dim))
        .def_property_readonly("metric", on_object(&Index::metric))
        .def("_add", [](Index& x, const py::handle& ids, const py::handle& vectors, const py::handle& metadata, std::size_t threads) {
            const std::vector<std::uint64_t> id = to_ids(ids);
            const FloatArray m = to_matrix(vectors, "vectors");
            if (static_cast<std::size_t>(m.shape(0)) != id.size())
                throw py::value_error("add: " + std::to_string(id.size()) + " ids for " + std::to_string(m.shape(0)) + " vectors");
            if (static_cast<std::size_t>(m.shape(1)) != x.dim())
                throw py::value_error("add: vectors have " + std::to_string(m.shape(1)) + " dimensions, the index " + std::to_string(x.dim()));
            const std::span<const float> flat(m.data(), static_cast<std::size_t>(m.size()));
            if (metadata.is_none()) {
                py::gil_scoped_release free;
                x.add_batch(id, flat, threads);
            } else {
                std::vector<Metadata> md;
                for (auto item : metadata) md.push_back(to_metadata(item));
                if (md.size() != id.size()) throw py::value_error("add: metadata must have one entry per id");
                py::gil_scoped_release free;
                x.add_batch(id, flat, md, threads);
            }
        }, py::arg("ids"), py::arg("vectors"), py::arg("metadata") = py::none(), py::arg("threads") = 0)
        .def("upsert", [](Index& x, std::uint64_t id, const py::handle& vector, const py::handle& metadata) {
            const std::vector<float> v = to_vector(vector, "vector");
            if (metadata.is_none()) {
                py::gil_scoped_release free;
                return x.upsert(id, v);
            }
            const Metadata m = to_metadata(metadata);
            py::gil_scoped_release free;
            return x.upsert(id, v, m);
        }, py::arg("id"), py::arg("vector"), py::arg("metadata") = py::none(), "Adds or replaces (keeping metadata unless given); True if added.")
        .def("update", [](Index& x, std::uint64_t id, const py::handle& vector, const py::handle& metadata) {
            const std::vector<float> v = to_vector(vector, "vector");
            if (metadata.is_none()) {
                py::gil_scoped_release free;
                return x.update(id, v);
            }
            const Metadata m = to_metadata(metadata);
            py::gil_scoped_release free;
            return x.update(id, v, m);
        }, py::arg("id"), py::arg("vector"), py::arg("metadata") = py::none())
        .def("remove", [](Index& x, const py::handle& ids) {
            const std::vector<std::uint64_t> id = to_ids(ids);
            py::gil_scoped_release free;
            return x.remove_batch(id);
        }, py::arg("ids"), "Removes one ID or many; returns how many were stored.")
        .def("remove_where", [](Index& x, const Filter& f) { py::gil_scoped_release free; return x.remove_where(f); }, py::arg("filter"))
        .def("count_where", [](const Index& x, const Filter& f) { py::gil_scoped_release free; return x.count_where(f); }, py::arg("filter"))
        .def("set_metadata", [](Index& x, std::uint64_t id, const py::handle& md) { const Metadata m = to_metadata(md); return x.set_metadata(id, m); },
             py::arg("id"), py::arg("metadata"))
        .def("set_metadata_where", [](Index& x, const Filter& f, const py::handle& md) { const Metadata m = to_metadata(md); return x.set_metadata_where(f, m); },
             py::arg("filter"), py::arg("changes"))
        .def("get_vector", [](const Index& x, std::uint64_t id) -> py::object {
            const auto v = x.get_vector(id);
            if (!v) return py::none();
            return py::array_t<float>(static_cast<py::ssize_t>(v->size()), v->data());
        }, py::arg("id"))
        .def("get_metadata", [](const Index& x, std::uint64_t id) -> py::object {
            const auto m = x.get_metadata(id);
            return m ? py::object(from_metadata(*m)) : py::none();
        }, py::arg("id"))
        .def("create_payload_index", &Index::create_payload_index, py::arg("field"))
        .def("_facets", [](const Index& x, const py::object& fields, const std::optional<Filter>& filter) {
            const std::vector<FacetRequest> requests = to_facet_requests(fields);
            std::vector<FacetResult> out;
            {
                py::gil_scoped_release free;
                out = x.facets(requests, filter);
            }
            return from_facets(out);
        })
        .def("_facets_for", [](const Index& x, const py::object& ids, const py::object& fields) {
            const std::vector<std::uint64_t> wanted = to_ids(ids);
            const std::vector<FacetRequest> requests = to_facet_requests(fields);
            std::vector<FacetResult> out;
            {
                py::gil_scoped_release free;
                out = x.facets_for(wanted, requests);
            }
            return from_facets(out);
        })
        .def("schema", [](const Index& x) { return from_schema(x.schema()); }, "The metadata fields and their types: {name: type}.")
        .def("payload_indexes", on_object(&Index::payload_indexes), "The metadata fields with a payload index.")
        .def("health", [](const Index& x, std::size_t recall_sample) {
            HealthOptions o;
            o.recall_sample = recall_sample;
            HealthReport h;
            {
                py::gil_scoped_release free;
                h = x.health(o);
            }
            return health_dict(h);
        }, py::arg("recall_sample") = 100)
        .def("train_codec", [](Index& x) { py::gil_scoped_release free; x.train_codec(); })
        .def("save", [](const Index& x, const std::string& path) { py::gil_scoped_release free; x.save(path); }, py::arg("path"))
        .def_static("load", [](const std::string& path, bool verify) { py::gil_scoped_release free; return Index::load(path, LoadOptions{verify}); }, py::arg("path"), py::arg("verify_checksum") = true)
        .def("save_mapped", [](const Index& x, const std::string& path) { py::gil_scoped_release free; x.save_mapped(path); }, py::arg("path"),
             "Saves a file that open_mmap() uses in place, without reading it into memory.")
        .def_static("open_mmap", [](const std::string& path, bool verify) { py::gil_scoped_release free; return Index::open_mmap(path, LoadOptions{verify}); }, py::arg("path"), py::arg("verify_checksum") = true,
                    "Opens a file written by save_mapped(), read-only. verify_checksum=False opens it at once, trusting it.")
        .def_property_readonly("is_mapped", on_object(&Index::is_mapped))
        .def("_observe", [](Index& x, std::shared_ptr<Observer> o, const std::string& name, std::size_t recall_every) { x.observe(std::move(o), {name, recall_every}); })
        .def_static("open_durable", [](const std::string& dir, std::size_t dim, Metric metric, const DurableOptions& options) {
            py::gil_scoped_release free;
            if constexpr (std::is_same_v<Index, HnswIndex>) return Index::open_durable(dir, dim, metric, {}, Schema::dynamic(), options);
            else return Index::open_durable(dir, dim, metric, Schema::dynamic(), {}, {}, options);
        }, py::arg("dir"), py::arg("dim"), py::arg("metric"), py::arg("options") = DurableOptions{})
        .def("checkpoint", [](Index& x) { py::gil_scoped_release free; return x.checkpoint(); })
        .def_property_readonly("durable", on_object(&Index::durable));
}

/// One document's vectors: rows of `dim` values.
FloatArray to_rows(const py::handle& obj, std::size_t dim) {
    FloatArray a = to_matrix(obj, "vectors");
    if (static_cast<std::size_t>(a.shape(1)) != dim) throw py::value_error("vectors of " + std::to_string(a.shape(1)) + " values, not " + std::to_string(dim));
    return a;
}

/// What LogObserver has to say, kept until Python asks: the newest `capacity` lines.
class EventLog : public Observer {
public:
    EventLog(double slow_search_ms, double slow_change_ms, std::size_t capacity) : capacity_(capacity), log_([this](const std::string& l) { keep(l); }, options(slow_search_ms, slow_change_ms)) {
        if (capacity == 0) throw std::invalid_argument("EventLog: capacity must be at least 1");
    }
    void on_search(const SearchEvent& e) override { log_.on_search(e); }
    void on_operation(const OperationEvent& e) override { log_.on_operation(e); }
    std::vector<std::string> drain() {
        const std::lock_guard<std::mutex> one(mutex_);
        std::vector<std::string> out(std::make_move_iterator(lines_.begin()), std::make_move_iterator(lines_.end()));
        lines_.clear();
        return out;
    }
    std::uint64_t dropped() const {
        const std::lock_guard<std::mutex> one(mutex_);
        return dropped_;
    }

private:
    static LogObserver::Options options(double search_ms, double change_ms) {
        LogObserver::Options o;
        if (!(search_ms >= 0) || !(change_ms >= 0)) throw std::invalid_argument("EventLog: times must not be negative");
        o.slow_search = std::chrono::nanoseconds(static_cast<std::int64_t>(std::min(search_ms, 1e12) * 1e6));
        o.slow_change = std::chrono::nanoseconds(static_cast<std::int64_t>(std::min(change_ms, 1e12) * 1e6));
        return o;
    }
    void keep(const std::string& line) {
        const std::lock_guard<std::mutex> one(mutex_);
        if (lines_.size() == capacity_) lines_.pop_front(), ++dropped_;
        lines_.push_back(line);
    }
    std::size_t capacity_;
    mutable std::mutex mutex_;
    std::deque<std::string> lines_;
    std::uint64_t dropped_ = 0;
    LogObserver log_;
};

/// Deletes without the GIL: what waits for other threads must not hold it.
template <class X>
struct WithoutGil {
    void operator()(X* x) const {
        py::gil_scoped_release free;
        delete x;
    }
};

Document document(const py::handle& vector, const py::handle& text, const py::handle& sparse, const py::handle& metadata,
                   const py::handle& expires_at, const py::handle& vectors) {
    Document d;
    d.vectors = to_named(vectors);
    if (!expires_at.is_none()) d.expires_at = to_int(expires_at);
    if (!vector.is_none()) d.vector = to_vector(vector, "vector");
    if (!text.is_none()) d.text = text_in(text);
    d.sparse = to_sparse(sparse);
    d.metadata = to_metadata(metadata);
    return d;
}

/// Collections are held by shared_ptr (a Server shares them): a function must return one, as
/// pybind11 would take a returned unique_ptr for a shared_ptr, without a word.
std::shared_ptr<Collection> shared(std::unique_ptr<Collection> c) { return c; }

/// The methods a Collection and one tenant's part of it share.
template <class T, class Class>
void bind_documents(Class& cls) {
    cls.def("__len__", &T::size)
        .def("__contains__", [](const T& c, const py::handle& id) {
            if (py::isinstance<py::str>(id)) return c.contains(std::string_view(id.cast<std::string>()));
            return c.contains(to_ids(id).at(0));
        }, py::arg("id"))
        .def("add", [](T& c, const py::handle& id, const py::handle& vector, const py::handle& text, const py::handle& sparse,
                                  const py::handle& metadata, const py::handle& expires_at, const py::handle& vectors) {
            const Document d = document(vector, text, sparse, metadata, expires_at, vectors);
            if (py::isinstance<py::str>(id)) {
                const std::string key = id.cast<std::string>();
                py::gil_scoped_release free;
                c.add(std::string_view(key), d);
            } else {
                const std::uint64_t n = to_ids(id).at(0);
                py::gil_scoped_release free;
                c.add(n, d);
            }
        }, py::arg("id"), py::arg("vector") = py::none(), py::arg("text") = py::none(), py::arg("sparse") = py::none(), py::arg("metadata") = py::none(),
           py::arg("expires_at") = py::none(), py::arg("vectors") = py::none())
        .def("upsert", [](T& c, const py::handle& id, const py::handle& vector, const py::handle& text, const py::handle& sparse,
                                  const py::handle& metadata, const py::handle& expires_at, const py::handle& vectors) {
            const Document d = document(vector, text, sparse, metadata, expires_at, vectors);
            if (py::isinstance<py::str>(id)) {
                const std::string key = id.cast<std::string>();
                py::gil_scoped_release free;
                return c.upsert(std::string_view(key), d);
            } else {
                const std::uint64_t n = to_ids(id).at(0);
                py::gil_scoped_release free;
                return c.upsert(n, d);
            }
        }, py::arg("id"), py::arg("vector") = py::none(), py::arg("text") = py::none(), py::arg("sparse") = py::none(), py::arg("metadata") = py::none(),
           py::arg("expires_at") = py::none(), py::arg("vectors") = py::none())
        .def("_upsert_many", [](T& c, const py::handle& ids, const py::handle& vectors, const py::handle& texts, const py::handle& sparse,
                                const py::handle& metadata, const py::handle& named) {
            // Converted first (under the GIL), then written without it.
            const std::vector<std::uint64_t> id = to_ids(ids);
            std::vector<Document> docs(id.size());
            if (!vectors.is_none()) {
                const FloatArray m = to_matrix(vectors, "vectors");
                if (static_cast<std::size_t>(m.shape(0)) != id.size()) throw py::value_error("upsert_many: one vector per id required");
                const std::size_t dim = static_cast<std::size_t>(m.shape(1));
                for (std::size_t i = 0; i < id.size(); ++i) docs[i].vector.assign(m.data() + i * dim, m.data() + (i + 1) * dim);
            }
            auto each = [&](const py::handle& seq, const char* what, auto&& set) {
                if (seq.is_none()) return;
                std::size_t i = 0;
                for (auto item : seq) {
                    if (i >= id.size()) throw py::value_error(std::string("upsert_many: more ") + what + " than ids");
                    set(docs[i++], item);
                }
                if (i != id.size()) throw py::value_error(std::string("upsert_many: one entry of ") + what + " per id required");
            };
            each(texts, "texts", [](Document& d, const py::handle& t) { if (!t.is_none()) d.text = py::str(t); });
            each(sparse, "sparse vectors", [](Document& d, const py::handle& s) { d.sparse = to_sparse(s); });
            each(metadata, "metadata", [](Document& d, const py::handle& md) { d.metadata = to_metadata(md); });
            each(named, "named vectors", [](Document& d, const py::handle& v) { d.vectors = to_named(v); });
            std::size_t added = 0;
            py::gil_scoped_release free;
            for (std::size_t i = 0; i < id.size(); ++i) added += c.upsert(id[i], docs[i]);
            return added;
        }, py::arg("ids"), py::arg("vectors") = py::none(), py::arg("texts") = py::none(), py::arg("sparse") = py::none(),
           py::arg("metadata") = py::none(), py::arg("named") = py::none())
        .def("_upsert_many_keyed", [](T& c, const std::vector<std::string>& keys, const py::handle& vectors, const py::handle& texts,
                                              const py::handle& sparse, const py::handle& metadata, const py::handle& expires, const py::handle& named) {
            for (const std::string& key : keys) (void)checked_text(key);
            // String keys and/or expiry times: one document at a time, converted first.
            std::vector<Document> docs(keys.size());
            const FloatArray m = vectors.is_none() ? FloatArray() : to_matrix(vectors, "vectors");
            for (std::size_t i = 0; i < keys.size(); ++i) {
                if (!vectors.is_none()) {
                    if (static_cast<std::size_t>(m.shape(0)) != keys.size()) throw py::value_error("upsert_many: one vector per id required");
                    const std::size_t dim = static_cast<std::size_t>(m.shape(1));
                    docs[i].vector.assign(m.data() + i * dim, m.data() + (i + 1) * dim);
                }
            }
            auto each = [&](const py::handle& seq, auto&& set) {
                if (seq.is_none()) return;
                std::size_t i = 0;
                for (auto item : seq) {
                    if (i >= keys.size()) throw py::value_error("upsert_many: more entries than ids");
                    set(docs[i++], item);
                }
                if (i != keys.size()) throw py::value_error("upsert_many: one entry per id required");
            };
            each(texts, [](Document& d, const py::handle& t) { if (!t.is_none()) d.text = py::str(t); });
            each(sparse, [](Document& d, const py::handle& s) { d.sparse = to_sparse(s); });
            each(metadata, [](Document& d, const py::handle& md) { d.metadata = to_metadata(md); });
            each(named, [](Document& d, const py::handle& v) { d.vectors = to_named(v); });
            each(expires, [](Document& d, const py::handle& e) { if (!e.is_none()) d.expires_at = to_int(e); });
            std::size_t added = 0;
            py::gil_scoped_release free;
            for (std::size_t i = 0; i < keys.size(); ++i) added += c.upsert(std::string_view(keys[i]), docs[i]);
            return added;
        }, py::arg("keys"), py::arg("vectors") = py::none(), py::arg("texts") = py::none(), py::arg("sparse") = py::none(),
           py::arg("metadata") = py::none(), py::arg("expires_at") = py::none(), py::arg("named") = py::none())
        .def("remove", [](T& c, const py::handle& ids) {
            const std::vector<std::uint64_t> id = to_ids(ids);
            py::gil_scoped_release free;
            if constexpr (std::is_same_v<T, Collection>) {
                return c.remove_batch(id);
            } else {
                std::size_t n = 0;
                for (const std::uint64_t i : id) n += c.remove(i);
                return n;
            }
        }, py::arg("ids"))
        .def("_remove_key", [](T& c, const std::string& key) { py::gil_scoped_release free; return c.remove(std::string_view(key)); })
        .def("_contains_key", [](const T& c, const std::string& key) { return c.contains(std::string_view(key)); })
        .def("remove_where", [](T& c, const Filter& f) { py::gil_scoped_release free; return c.remove_where(f); }, py::arg("filter"))
        .def("count_where", [](const T& c, const Filter& f) { py::gil_scoped_release free; return c.count_where(f); }, py::arg("filter"))
        .def("set_metadata", [](T& c, std::uint64_t id, const py::handle& md) { const Metadata m = to_metadata(md); return c.set_metadata(id, m); },
             py::arg("id"), py::arg("metadata"))
        .def("get", [](const T& c, const py::handle& id, const std::vector<VectorField>& fields) -> py::object {
            std::optional<DocumentRecord> r;
            if (py::isinstance<py::str>(id)) {
                const std::string key = id.cast<std::string>();
                py::gil_scoped_release free;
                r = c.get(std::string_view(key));
            } else {
                const std::uint64_t n = to_ids(id).at(0);
                py::gil_scoped_release free;
                r = c.get(n);
            }
            if (!r) return py::none();
            return py::object(from_record(*r, fields));
        }, py::arg("id"), py::arg("fields") = std::vector<VectorField>{})
        .def("facets", [](const T& c, const py::object& fields, const std::optional<Filter>& filter) {
            const std::vector<FacetRequest> requests = to_facet_requests(fields);
            std::vector<FacetResult> out;
            {
                py::gil_scoped_release free;
                out = c.facets(requests, filter);
            }
            return from_facets(out);
        })
        .def("scan", [](const T& c, const std::optional<Filter>& filter, std::size_t limit, const py::object& after,
                        bool with_vectors, bool with_text, bool with_metadata, const std::vector<VectorField>& fields) {
            CollectionScanOptions o;
            o.filter = filter;
            o.limit = limit;
            if (!after.is_none()) o.after = to_ids(after).at(0);
            o.with_vectors = with_vectors;
            o.with_text = with_text;
            o.with_metadata = with_metadata;
            CollectionPage page;
            {
                py::gil_scoped_release free;
                page = c.scan(o);
            }
            py::list docs;
            for (const DocumentRecord& r : page.documents) docs.append(from_record(r, fields));
            return py::make_tuple(docs, page.next ? py::object(py::int_(*page.next)) : py::none());
        }, py::arg("filter") = py::none(), py::arg("limit") = 100, py::arg("after") = py::none(), py::arg("with_vectors") = true,
           py::arg("with_text") = true, py::arg("with_metadata") = true, py::arg("fields") = std::vector<VectorField>{})
        .def("_search", [](const T& c, const py::handle& vector, const py::handle& text, const py::handle& sparse, std::size_t k,
                           std::optional<Filter> filter, Fusion fusion, double rrf_k, double vector_weight, double text_weight, double sparse_weight,
                           std::size_t candidates, std::size_t ef, bool with_metadata, bool with_text, std::optional<double> timeout_s,
                           const py::handle& modifiers, std::optional<double> diversity, const py::handle& group,
                           const py::handle& examples, const py::handle& vectors, const std::map<std::string, double>& vector_weights,
                           std::optional<double> target_recall, bool all_tenants) {
            CollectionQuery q;
            q.vectors = to_named(vectors);
            if (!vector.is_none()) q.vector = to_vector(vector, "vector");
            if (!text.is_none()) q.text = text_in(text);
            q.sparse = to_sparse(sparse);
            CollectionSearchOptions o;
            o.filter = filter;
            o.fusion = fusion;
            o.rrf_k = rrf_k;
            o.vector_weight = vector_weight;
            o.text_weight = text_weight;
            o.sparse_weight = sparse_weight;
            o.candidates = candidates;
            o.ef = ef;
            o.with_metadata = with_metadata;
            o.with_text = with_text;
            o.modifiers = to_modifiers(modifiers);
            o.diversity = diversity;
            if (timeout_s) o.deadline = deadline_in(*timeout_s);
            for (const auto& [name, w] : vector_weights) o.vector_weights[name] = w;
            o.target_recall = target_recall;
            o.all_tenants = all_tenants;
            bool stopped = false;
            o.stopped_early = &stopped;
            // One conversion for search() and search_groups(): their hits stay alike.
            auto to_dict = [&](const CollectionHit& h) {
                py::dict d;
                d["id"] = h.id;
                d["score"] = h.score;
                d["vector_rank"] = opt(h.vector_rank);
                d["text_rank"] = opt(h.text_rank);
                d["sparse_rank"] = opt(h.sparse_rank);
                d["vector_distance"] = optf(h.vector_distance);
                d["text_score"] = optf(h.text_score);
                d["sparse_score"] = optf(h.sparse_score);
                if (!q.vectors.empty()) {
                    py::dict named;
                    for (const auto& [name, found] : h.vectors) named[text_out(name)] = py::make_tuple(found.first, found.second);
                    d["vectors"] = named;
                }
                if (h.base_score) d["base_score"] = *h.base_score;
                if (h.key) d["key"] = text_out(*h.key);
                if (with_metadata) d["metadata"] = h.metadata ? py::object(from_metadata(*h.metadata)) : py::none();
                if (with_text) d["text"] = h.text ? py::object(text_out(*h.text)) : py::none();
                return d;
            };
            py::list out;
            if (!examples.is_none()) {  // recommend: (positive, negative), each item an ID or a string key
                auto ids = [&c](const py::handle& list) {
                    std::vector<std::uint64_t> v;
                    for (const py::handle x : list) v.push_back(py::isinstance<py::str>(x) ? c.id_of(x.cast<std::string>()) : x.cast<std::uint64_t>());
                    return v;
                };
                const auto pair = examples.cast<py::tuple>();
                const Recommend r{ids(pair[0]), ids(pair[1])};
                std::vector<CollectionHit> hits;
                {
                    py::gil_scoped_release free;
                    hits = c.recommend(r, k, o);
                }
                for (const CollectionHit& h : hits) out.append(to_dict(h));
                return py::make_tuple(out, stopped);
            }
            if (!group.is_none()) {  // search_groups: (field, groups, per_group, max_candidates)
                const auto t = group.cast<std::tuple<std::string, std::size_t, std::size_t, std::size_t>>();
                const GroupBy g{std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)};
                std::vector<CollectionGroup> groups;
                {
                    py::gil_scoped_release free;
                    groups = c.search_groups(q, g, o);
                }
                for (const CollectionGroup& grp : groups) {
                    py::dict d;
                    d["value"] = value_to_py(grp.value);
                    py::list hits;
                    for (const CollectionHit& h : grp.hits) hits.append(to_dict(h));
                    d["hits"] = hits;
                    out.append(d);
                }
                return py::make_tuple(out, stopped);
            }
            std::vector<CollectionHit> hits;
            {
                py::gil_scoped_release free;
                hits = c.search(q, k, o);
            }
            for (const CollectionHit& h : hits) out.append(to_dict(h));
            return py::make_tuple(out, stopped);
        }, py::arg("vector"), py::arg("text"), py::arg("sparse"), py::arg("k"), py::arg("filter"), py::arg("fusion"), py::arg("rrf_k"),
           py::arg("vector_weight"), py::arg("text_weight"), py::arg("sparse_weight"), py::arg("candidates"), py::arg("ef"), py::arg("with_metadata"),
           py::arg("with_text"), py::arg("timeout"), py::arg("modifiers") = py::none(), py::arg("diversity") = py::none(), py::arg("group") = py::none(),
           py::arg("examples") = py::none(), py::arg("vectors") = py::none(), py::arg("vector_weights") = std::map<std::string, double>{},
           py::arg("target_recall") = py::none(), py::arg("all_tenants") = false);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "hnsw-lite: vector search with metadata filters, hybrid search and durability (C++ core)";
    m.attr("MISSING_ID") = py::int_(kMissing);
    m.def("parse_date", [](const std::string& iso) { return parse_date(iso); }, py::arg("iso"), "Milliseconds since 1970 (UTC) of an ISO 8601 date.");
    m.def("format_date", &format_date, py::arg("ms"), "An ISO 8601 date (UTC) from milliseconds since 1970.");
    m.def("now_ms", &now_ms, "The current time in milliseconds since 1970 (UTC).");

    py::register_exception<FormatError>(m, "FormatError", PyExc_RuntimeError);
    py::register_exception<Cancelled>(m, "Cancelled", PyExc_RuntimeError);
    // An argument of a type nothing above names a reason for: pybind11 makes it a RuntimeError.
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const py::cast_error&) {
            PyErr_SetString(PyExc_TypeError, "a value of a type that does not fit here");
        }
    });

    py::enum_<Metric>(m, "Metric").value("L2", Metric::L2).value("INNER_PRODUCT", Metric::InnerProduct).value("COSINE", Metric::Cosine)
        .value("L1", Metric::L1).value("HAMMING", Metric::Hamming);
    py::enum_<FieldType>(m, "FieldType").value("INT", FieldType::Int).value("FLOAT", FieldType::Float).value("BOOL", FieldType::Bool)
        .value("KEYWORD", FieldType::Keyword).value("TAGS", FieldType::Tags);
    py::enum_<CodecKind>(m, "Codec").value("NONE", CodecKind::None).value("SQ8", CodecKind::SQ8).value("BINARY", CodecKind::Binary).value("PQ", CodecKind::PQ)
        .value("F16", CodecKind::F16)
        .value("BF16", CodecKind::BF16)
        .value("RABITQ", CodecKind::RaBitQ)
        .value("RABITQ2", CodecKind::RaBitQ2).value("RABITQ4", CodecKind::RaBitQ4).value("PQ4", CodecKind::PQ4);
    py::enum_<Strategy>(m, "Strategy").value("AUTO", Strategy::Auto).value("EXACT", Strategy::ForceExact).value("GRAPH", Strategy::ForceGraph)
        .value("ACORN", Strategy::ForceAcorn);
    py::enum_<Preset>(m, "Preset").value("BALANCED", Preset::Balanced).value("HIGH_RECALL", Preset::HighRecall).value("LOW_MEMORY", Preset::LowMemory);
    py::enum_<Fusion>(m, "Fusion").value("RRF", Fusion::Rrf).value("WEIGHTED", Fusion::Weighted);
    py::enum_<Durability>(m, "Durability").value("BUFFERED", Durability::Buffered).value("GROUPED", Durability::Grouped).value("SYNCED", Durability::Synced);
    py::enum_<Maintenance>(m, "Maintenance").value("MANUAL", Maintenance::Manual).value("BACKGROUND", Maintenance::Background);

    // ------------------------------------------------------------ filters
    py::class_<Filter>(m, "Filter", "A condition on metadata. Combine with &, | and ~.")
        .def_static("all", &Filter::all)
        .def_static("eq", [](const std::string& f, const py::handle& v) { return with_value(v, [&](auto x) { return Filter::eq(f, x); }); })
        .def_static("ne", [](const std::string& f, const py::handle& v) { return with_value(v, [&](auto x) { return Filter::ne(f, x); }); })
        .def_static("lt", [](const std::string& f, const py::handle& v) { return with_value(v, [&](auto x) { return Filter::lt(f, x); }); })
        .def_static("le", [](const std::string& f, const py::handle& v) { return with_value(v, [&](auto x) { return Filter::le(f, x); }); })
        .def_static("gt", [](const std::string& f, const py::handle& v) { return with_value(v, [&](auto x) { return Filter::gt(f, x); }); })
        .def_static("ge", [](const std::string& f, const py::handle& v) { return with_value(v, [&](auto x) { return Filter::ge(f, x); }); })
        .def_static("between", [](const std::string& f, const py::handle& lo, const py::handle& hi) {
            auto plain = [](const py::handle& v) -> py::object {  // NumPy scalars become Python numbers
                if (!py::isinstance<py::int_>(v) && !py::isinstance<py::float_>(v) && py::hasattr(v, "item")) return v.attr("item")();
                return py::reinterpret_borrow<py::object>(v);
            };
            const py::object a = plain(lo), b = plain(hi);
            auto number = [](const py::object& v) { return !py::isinstance<py::bool_>(v) && (py::isinstance<py::int_>(v) || py::isinstance<py::float_>(v)); };
            if (!number(a) || !number(b)) throw py::type_error("between: expected two numbers");
            if (py::isinstance<py::int_>(a) && py::isinstance<py::int_>(b)) return Filter::between(f, to_int(a), to_int(b));
            return Filter::between(f, a.cast<double>(), b.cast<double>());
        }, py::arg("field"), py::arg("low"), py::arg("high"))
        .def_static("in_", &filter_in, py::arg("field"), py::arg("values"))
        .def_static("has_tag", &Filter::has_tag)
        .def_static("has_any_tag", &Filter::has_any_tag)
        .def_static("has_all_tags", &Filter::has_all_tags)
        .def_static("exists", &Filter::exists)
        .def_static("geo_radius", &Filter::geo_radius, py::arg("lat_field"), py::arg("lon_field"), py::arg("lat"), py::arg("lon"),
                    py::arg("meters"),
                    "Documents within `meters` of (lat, lon), by great-circle distance; latitude and longitude in two numeric fields (degrees).")
        .def_static("geo_box", &Filter::geo_box, py::arg("lat_field"), py::arg("lon_field"), py::arg("south"), py::arg("west"),
                    py::arg("north"), py::arg("east"),
                    "Documents inside a box of latitudes [south, north] and longitudes [west, east]; west > east crosses the antimeridian.")
        .def("is_all", on_object(&Filter::is_all))
        .def("__and__", [](const Filter& a, const Filter& b) { return a && b; })
        .def("__or__", [](const Filter& a, const Filter& b) { return a || b; })
        .def("__invert__", [](const Filter& a) { return !a; })
        .def("__repr__", [](const Filter& f) { return f.is_all() ? std::string("Filter.all()") : std::string("<hnsw_lite_lib.Filter>"); });

    // ------------------------------------------------------------ parameters
    py::enum_<OriginalsKind>(m, "OriginalsKind", "What a cosine or truncating index keeps of each vector as given.")
        .value("EXACT", OriginalsKind::Exact).value("F16", OriginalsKind::F16).value("NONE", OriginalsKind::None);
    py::class_<QuantizationParams>(m, "QuantizationParams")
        .def(py::init<>())
        .def_readwrite("codec", &QuantizationParams::codec)
        .def_readwrite("train_after", &QuantizationParams::train_after)
        .def_readwrite("rerank", &QuantizationParams::rerank)
        .def_readwrite("rerank_factor", &QuantizationParams::rerank_factor)
        .def_readwrite("truncate_to", &QuantizationParams::truncate_to)
        .def_readwrite("keep_full_vectors", &QuantizationParams::keep_full_vectors)
        .def_readwrite("pq_subspaces", &QuantizationParams::pq_subspaces)
        .def_readwrite("originals", &QuantizationParams::originals);
    py::class_<HnswParams>(m, "HnswParams")
        .def(py::init<>())
        .def_readwrite("M", &HnswParams::M)
        .def_readwrite("ef_construction", &HnswParams::ef_construction)
        .def_readwrite("seed", &HnswParams::seed)
        .def_readwrite("repair_on_remove", &HnswParams::repair_on_remove)
        .def_readwrite("colocate_links", &HnswParams::colocate_links)
        .def_readwrite("quantization", &HnswParams::quantization);
    py::class_<IvfParams>(m, "IvfParams")
        .def(py::init<>())
        .def_readwrite("lists", &IvfParams::lists)
        .def_readwrite("probes", &IvfParams::probes)
        .def_readwrite("train_after", &IvfParams::train_after);
    py::class_<DurableOptions>(m, "DurableOptions")
        .def(py::init<>())
        .def_readwrite("keep_snapshots", &DurableOptions::keep_snapshots)
        .def_readwrite("durability", &DurableOptions::durability)
        .def_property("group_interval_ms", [](const DurableOptions& o) { return o.group_interval.count(); },
                      [](DurableOptions& o, long long ms) { o.group_interval = std::chrono::milliseconds(ms); });
    py::class_<Bm25Params>(m, "Bm25Params")
        .def(py::init<>())
        .def_readwrite("k1", &Bm25Params::k1)
        .def_readwrite("b", &Bm25Params::b)
        .def_readwrite("avg_doc_length", &Bm25Params::avg_doc_length)
        .def_readwrite("unicode", &Bm25Params::unicode)
        .def_readwrite("stop_words", &Bm25Params::stop_words)
        .def_readwrite("stem", &Bm25Params::stem);
    py::class_<MaintenancePolicy>(m, "MaintenancePolicy")
        .def(py::init<>())
        .def_readwrite("mode", &MaintenancePolicy::mode)
        .def_property("interval_ms", [](const MaintenancePolicy& p) { return p.interval.count(); },
                      [](MaintenancePolicy& p, long long ms) { p.interval = std::chrono::milliseconds(ms); })
        .def_property("budget_ms", [](const MaintenancePolicy& p) { return p.budget.count(); },
                      [](MaintenancePolicy& p, long long ms) { p.budget = std::chrono::milliseconds(ms); })
        .def_readwrite("checkpoint_bytes", &MaintenancePolicy::checkpoint_bytes)
        .def_readwrite("checkpoint_records", &MaintenancePolicy::checkpoint_records)
        .def_property("checkpoint_age_s", [](const MaintenancePolicy& p) { return p.checkpoint_age.count(); },
                      [](MaintenancePolicy& p, long long s) { p.checkpoint_age = std::chrono::seconds(s); })
        .def_readwrite("health_check_churn", &MaintenancePolicy::health_check_churn)
        .def_readwrite("upkeep_churn", &MaintenancePolicy::upkeep_churn)
        .def_readwrite("upkeep_nodes", &MaintenancePolicy::upkeep_nodes)
        .def_readwrite("rebuild_check_churn", &MaintenancePolicy::rebuild_check_churn)
        .def_readwrite("rebuild_drift", &MaintenancePolicy::rebuild_drift);

    // ------------------------------------------------------------ HnswIndex
    m.def("identify", [](const std::string& path) {
        const StoredInfo i = identify(path);
        py::dict d;
        d["kind"] = stored_kind_name(i.kind);
        d["durable"] = i.durable;
        d["version"] = i.version;
        d["bytes"] = i.bytes;
        if (i.durable) {
            d["identity"] = i.identity;
            d["snapshots"] = i.snapshots;
            d["segments"] = i.segments;
        }
        return d;
    }, py::arg("path"), "What a file or durable directory holds, from its headers: kind, durable, version, bytes (and for a directory its identity, snapshot and log LSNs).");

    py::class_<HnswIndex> hnsw(m, "HnswIndex", "Approximate nearest-neighbor index (HNSW graph) with metadata.");
    hnsw.def(py::init([](std::size_t dim, const py::object& metric, const HnswParams& params, const py::handle& fields, bool strict) {
             return std::make_unique<HnswIndex>(dim, to_metric(metric), params, to_schema(fields, strict));
         }), py::arg("dim"), py::arg("metric") = Metric::Cosine, py::arg("params") = HnswParams{}, py::arg("schema") = py::none(),
         py::arg("strict") = false)
        .def("_search", [](const HnswIndex& x, const py::handle& query, std::size_t k, std::size_t ef, std::optional<Filter> filter, Strategy strategy,
                           const py::handle& modifiers, std::optional<double> diversity, std::optional<double> target_recall, Seconds timeout) {
            const std::vector<float> q = to_vector(query, "query");
            SearchOptions o = search_options(filter, strategy, target_recall);
            if (timeout) o.deadline = deadline_in(*timeout);
            o.modifiers = to_modifiers(modifiers);
            o.diversity = diversity;
            std::vector<SearchResult> r;
            {
                py::gil_scoped_release free;
                r = x.search(q, k, ef, o);
            }
            return o.modifiers || o.diversity ? scored_1d(r) : results_1d(r);
        }, py::arg("query"), py::arg("k") = 10, py::arg("ef") = 64, py::arg("filter") = py::none(), py::arg("strategy") = Strategy::Auto,
           py::arg("modifiers") = py::none(), py::arg("diversity") = py::none(), py::arg("target_recall") = py::none(), py::arg("timeout") = py::none(),
           "Returns (ids, distances): NumPy arrays, closest first.")
        .def("search_batch", [](const HnswIndex& x, const py::handle& queries, std::size_t k, std::size_t ef, std::optional<Filter> filter,
                                std::size_t threads, std::optional<double> target_recall) {
            const FloatArray q = to_matrix(queries, "queries");
            std::vector<std::vector<SearchResult>> r;
            {
                py::gil_scoped_release free;
                r = x.search_batch(std::span<const float>(q.data(), static_cast<std::size_t>(q.size())), k, ef, threads, search_options(filter, Strategy::Auto, target_recall));
            }
            return results_2d(r, k);
        }, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64, py::arg("filter") = py::none(), py::arg("threads") = 0,
           py::arg("target_recall") = py::none(),
           "Returns (ids, distances) of shape (n, k), padded with MISSING_ID and inf.")
        .def("search_by_id", [](const HnswIndex& x, std::uint64_t id, std::size_t k, std::size_t ef, std::optional<Filter> filter) -> py::object {
            std::optional<std::vector<SearchResult>> r;
            {
                py::gil_scoped_release free;
                r = x.search_by_id(id, k, ef, search_options(filter, Strategy::Auto));
            }
            return r ? py::object(results_1d(*r)) : py::none();
        }, py::arg("id"), py::arg("k") = 10, py::arg("ef") = 64, py::arg("filter") = py::none())
        .def("upkeep", [](HnswIndex& x) {
            UpkeepStats st;
            {
                py::gil_scoped_release free;
                st = x.upkeep();
            }
            py::dict d;
            d["nodes_repaired"] = st.nodes_repaired;
            d["reconnected"] = st.reconnected;
            d["complete"] = st.complete;
            return d;
        })
        .def("compact", [](HnswIndex& x) { py::gil_scoped_release free; return x.compact().reclaimed; })
        .def("reorder", [](HnswIndex& x) { py::gil_scoped_release free; return x.reorder().kept; },
             "Opt-in: stores neighbors near each other for faster searches (same results). Returns the nodes kept.")
        .def("colocate_links", [](HnswIndex& x, bool on) { py::gil_scoped_release free; x.colocate_links(on); }, py::arg("on") = true,
             "Opt-in: keeps each vector's nearest links right after it in memory (same results). Not with a codec.")
        .def("tune_ef", [](const HnswIndex& x, std::size_t k, const py::handle& queries, std::size_t sample, std::uint64_t seed) {
            const FloatArray q = queries.is_none() ? FloatArray() : to_matrix(queries, "queries");
            TuneOptions o;
            o.sample = sample;
            o.seed = seed;
            EfCurve c;
            {
                py::gil_scoped_release free;
                c = x.tune_ef(k, queries_of(q), o);
            }
            py::list points;
            for (const EfCurve::Point& p : c.points) points.append(py::make_tuple(p.ef, p.recall));
            py::dict d;
            d["k"] = c.k;
            d["queries"] = c.queries;
            d["exact_truth"] = c.exact_truth;
            d["points"] = points;
            py::list ratios;
            for (const EfCurve::Ratio& r : c.ratios) ratios.append(py::make_tuple(r.ratio, r.recall));
            d["ratios"] = ratios;
            return d;
        }, py::arg("k") = 10, py::arg("queries") = py::none(), py::arg("sample") = 100, py::arg("seed") = 1,
           "Measures what each ef finds, for searches with target_recall: {'k', 'queries', 'exact_truth', 'points': [(ef, recall), ...], 'ratios': [(ratio, recall), ...]}.")
        .def("rebuild", [](HnswIndex& x) { py::gil_scoped_release free; return x.rebuild().kept; });
    bind_records<HnswIndex>(hnsw);

    // ------------------------------------------------------------ FlatIndex
    py::class_<FlatIndex> flat(m, "FlatIndex", "Exact search (optionally with an inverted file), with metadata.");
    flat.def(py::init([](std::size_t dim, const py::object& metric, const py::handle& fields, bool strict, const QuantizationParams& q, const IvfParams& ivf) {
             return std::make_unique<FlatIndex>(dim, to_metric(metric), to_schema(fields, strict), q, ivf);
         }), py::arg("dim"), py::arg("metric") = Metric::Cosine, py::arg("schema") = py::none(), py::arg("strict") = false,
         py::arg("quantization") = QuantizationParams{}, py::arg("ivf") = IvfParams{})
        .def("_search", [](const FlatIndex& x, const py::handle& query, std::size_t k, std::optional<Filter> filter, const py::handle& modifiers,
                           std::optional<double> diversity, std::size_t probes, Seconds timeout) {
            const std::vector<float> q = to_vector(query, "query");
            SearchOptions o = search_options(filter, Strategy::Auto);
            o.probes = probes;
            if (timeout) o.deadline = deadline_in(*timeout);
            o.modifiers = to_modifiers(modifiers);
            o.diversity = diversity;
            std::vector<SearchResult> r;
            {
                py::gil_scoped_release free;
                r = x.search(q, k, o);
            }
            return o.modifiers || o.diversity ? scored_1d(r) : results_1d(r);
        }, py::arg("query"), py::arg("k") = 10, py::arg("filter") = py::none(), py::arg("modifiers") = py::none(), py::arg("diversity") = py::none(),
           py::arg("probes") = 0, py::arg("timeout") = py::none())
        .def("search_batch", [](const FlatIndex& x, const py::handle& queries, std::size_t k, std::optional<Filter> filter, std::size_t threads) {
            const FloatArray q = to_matrix(queries, "queries");
            std::vector<std::vector<SearchResult>> r;
            {
                py::gil_scoped_release free;
                r = x.search_batch(std::span<const float>(q.data(), static_cast<std::size_t>(q.size())), k, threads, search_options(filter, Strategy::Auto));
            }
            return results_2d(r, k);
        }, py::arg("queries"), py::arg("k") = 10, py::arg("filter") = py::none(), py::arg("threads") = 0)
        .def("train_lists", [](FlatIndex& x) { py::gil_scoped_release free; x.train_lists(); });
    bind_records<FlatIndex>(flat);

    // ------------------------------------------------------------ Collection
    py::class_<VectorField>(m, "VectorField", "A named vector of a collection's documents (multi: any number per document, compared by MaxSim).")
        .def(py::init([](std::string name, std::size_t dim, Metric metric, bool multi, const HnswParams& hnsw_params) { return VectorField{std::move(name), dim, metric, multi, hnsw_params}; }),
             py::arg("name"), py::arg("dim"), py::arg("metric") = Metric::Cosine, py::arg("multi") = false, py::arg("hnsw") = HnswParams{})
        .def_readwrite("name", &VectorField::name)
        .def_readwrite("dim", &VectorField::dim)
        .def_readwrite("metric", &VectorField::metric)
        .def_readwrite("multi", &VectorField::multi)
        .def_readwrite("hnsw", &VectorField::hnsw);
    py::class_<CollectionOptions>(m, "CollectionOptions")
        .def(py::init<>())
        .def_static("preset", &CollectionOptions::preset, py::arg("dim"), py::arg("preset") = Preset::Balanced, py::arg("expected_size") = 100000)
        .def_readwrite("dim", &CollectionOptions::dim)
        .def_readwrite("metric", &CollectionOptions::metric)
        .def_readwrite("hnsw", &CollectionOptions::hnsw)
        .def_readwrite("text", &CollectionOptions::text)
        .def_readwrite("bm25", &CollectionOptions::bm25)
        .def_readwrite("sparse", &CollectionOptions::sparse)
        .def_readwrite("store_text", &CollectionOptions::store_text)
        .def_readwrite("durability", &CollectionOptions::durability)
        .def_readwrite("maintenance", &CollectionOptions::maintenance)
        .def_readwrite("ef", &CollectionOptions::ef)
        .def_property("ttl_enabled", [](const CollectionOptions& o) { return o.ttl.enabled; }, [](CollectionOptions& o, bool v) { o.ttl.enabled = v; })
        .def_property("ttl_default_ms", [](const CollectionOptions& o) { return o.ttl.default_ms; }, [](CollectionOptions& o, std::int64_t v) { o.ttl.default_ms = v; })
        .def_readwrite("string_ids", &CollectionOptions::string_ids)
        .def_readwrite("vectors", &CollectionOptions::vectors)
        .def_readwrite("tenant_field", &CollectionOptions::tenant_field)
        .def("set_schema", [](CollectionOptions& o, const py::handle& fields, bool strict) { o.schema = to_schema(fields, strict); },
             py::arg("fields"), py::arg("strict") = false);

    py::class_<Collection, std::shared_ptr<Collection>> collection(m, "Collection", "Documents (vector, text, sparse vector, metadata) under one ID space, with hybrid search.");
    collection.def(py::init<CollectionOptions>(), py::arg("options"))
        .def_static("open", [](const std::string& dir, const CollectionOptions& o) { py::gil_scoped_release free; return shared(Collection::open(dir, o)); },
                    py::arg("dir"), py::arg("options"))
        .def("remove_expired", [](Collection& c) { py::gil_scoped_release free; return c.remove_expired(); })
        .def_static("id_of", [](const std::string& key) { return Collection::id_of(key); }, py::arg("key"))
        .def("_set_metadata_key", [](Collection& c, const std::string& key, const py::handle& md) {
            const Metadata m = to_metadata(md);
            return c.set_metadata(std::string_view(key), m);
        }, py::arg("key"), py::arg("metadata"))
        .def("_set_runtime", [](Collection& c, bool ttl, std::int64_t default_ms, bool string_ids) {
            c.set_ttl(TtlOptions{ttl, default_ms});
            c.set_string_ids(string_ids);
        }, py::arg("ttl"), py::arg("default_ms"), py::arg("string_ids"))
        .def("set_metadata_where", [](Collection& c, const Filter& f, const py::handle& md) { const Metadata m = to_metadata(md); return c.set_metadata_where(f, m); },
             py::arg("filter"), py::arg("changes"))
        .def("facets_for", [](const Collection& c, const py::object& ids, const py::object& fields) {
            const std::vector<std::uint64_t> wanted = to_ids(ids);
            const std::vector<FacetRequest> requests = to_facet_requests(fields);
            std::vector<FacetResult> out;
            {
                py::gil_scoped_release free;
                out = c.facets_for(wanted, requests);
            }
            return from_facets(out);
        })
        .def("create_payload_index", [](Collection& c, const std::string& field) {
            py::gil_scoped_release free;
            c.create_payload_index(field);
        }, py::arg("field"))
        .def("schema", [](const Collection& c) { return from_schema(c.schema()); })
        .def("payload_indexes", on_object(&Collection::payload_indexes))
        .def("checkpoint", [](Collection& c) { py::gil_scoped_release free; return c.checkpoint(); })
        .def_property_readonly("durable", on_object(&Collection::durable))
        .def("maintain", [](Collection& c, long long budget_ms) {
            MaintenanceReport r;
            {
                py::gil_scoped_release free;
                r = c.maintain(std::chrono::milliseconds(budget_ms));
            }
            return maintenance_dict(r);
        }, py::arg("budget_ms") = 0)
        .def("set_maintenance", &Collection::set_maintenance, py::arg("policy"))
        .def("maintenance_status", [](const Collection& c) {
            const MaintenanceStatus st = c.maintenance_status();
            py::dict d;
            d["log_bytes"] = st.log_bytes;
            d["log_records"] = st.log_records;
            d["since_checkpoint_s"] = st.since_checkpoint.count();
            d["churn_since_upkeep"] = st.churn_since_upkeep;
            d["churn_since_rebuild"] = st.churn_since_rebuild;
            d["rounds"] = st.rounds;
            return d;
        })
        .def_property_readonly("options", on_object(&Collection::options))
        .def("save", [](const Collection& c, const std::string& path) { py::gil_scoped_release free; c.save(path); }, py::arg("path"))
        .def("rebuild", [](Collection& c, bool retrain) {
            RebuildOptions o;
            o.retrain = retrain;
            RebuildStats r;
            {
                py::gil_scoped_release free;
                r = c.rebuild(o);
            }
            return py::make_tuple(r.kept, r.reclaimed);
        }, py::arg("retrain") = true)
        .def("unsynced_log_bytes", on_object(&Collection::unsynced_log_bytes))
        .def("_observe", [](Collection& c, std::shared_ptr<Observer> o, const std::string& name, std::size_t recall_every) { c.observe(std::move(o), {name, recall_every}); })
        .def("_tenant", [](Collection& c, const std::string& name) {
            // Not the policy keep_alive<0, 1>: pybind11 3.1 applies it to refused arguments too, and crashes.
            py::object t = py::cast(c.tenant(checked_text(name)));
            py::detail::keep_alive_impl(t, py::cast(&c, py::return_value_policy::reference));
            return t;
        }, py::arg("name"))
        .def("tenants", [](const Collection& c) {
            std::vector<TenantInfo> all;
            {
                py::gil_scoped_release free;
                all = c.tenants();
            }
            py::dict d;
            for (const TenantInfo& i : all) d[text_out(i.name)] = i.documents;
            return d;
        })
        .def_static("load", [](const std::string& path) { py::gil_scoped_release free; return shared(Collection::load(path)); }, py::arg("path"));
    bind_documents<Collection>(collection);
    py::class_<CollectionTenant> tenant(m, "CollectionTenant", "One tenant's documents of a collection.");
    tenant.def_property_readonly("name", on_object(&CollectionTenant::name))
        .def("clear", [](CollectionTenant& c) { py::gil_scoped_release free; return c.clear(); })
        .def("id_of", [](const CollectionTenant& c, const std::string& key) { return c.id_of(key); }, py::arg("key"));
    bind_documents<CollectionTenant>(tenant);

    // ------------------------------------------------------------ MultiVectorIndex
    py::class_<MultiVectorIndex>(m, "MultiVectorIndex", "Documents of many vectors each (one per token, as ColBERT gives), found by MaxSim.")
        .def(py::init([](std::size_t dim, Metric metric, const HnswParams& params) { return std::make_unique<MultiVectorIndex>(dim, metric, params); }), py::arg("dim"), py::arg("metric") = Metric::Cosine,
             py::arg("params") = HnswParams{})
        .def("__len__", &MultiVectorIndex::size)
        .def("__contains__", &MultiVectorIndex::contains, py::arg("id"))
        .def_property_readonly("vectors", on_object(&MultiVectorIndex::vectors), "How many vectors all documents have together.")
        .def_property_readonly("dim", on_object(&MultiVectorIndex::dim))
        .def_property_readonly("metric", on_object(&MultiVectorIndex::metric))
        .def("_add", [](MultiVectorIndex& x, std::uint64_t id, const py::handle& vectors) {
            const FloatArray a = to_rows(vectors, x.dim());
            py::gil_scoped_release free;
            x.add(id, queries_of(a));
        }, py::arg("id"), py::arg("vectors"))
        .def("upsert", [](MultiVectorIndex& x, std::uint64_t id, const py::handle& vectors) {
            const FloatArray a = to_rows(vectors, x.dim());
            py::gil_scoped_release free;
            return x.upsert(id, queries_of(a));
        }, py::arg("id"), py::arg("vectors"), "Adds or replaces a document; True if added.")
        .def("_add_many", [](MultiVectorIndex& x, const py::handle& ids, const py::handle& documents, std::size_t threads) {
            const std::vector<std::uint64_t> id = to_ids(ids);
            std::vector<std::size_t> counts;
            std::vector<float> all;
            for (const py::handle d : documents) {
                const FloatArray a = to_rows(d, x.dim());
                counts.push_back(static_cast<std::size_t>(a.shape(0)));
                all.insert(all.end(), a.data(), a.data() + a.size());
            }
            if (counts.size() != id.size()) throw py::value_error("add: " + std::to_string(id.size()) + " ids for " + std::to_string(counts.size()) + " documents");
            py::gil_scoped_release free;
            x.add_batch(id, counts, all, threads);
        }, py::arg("ids"), py::arg("documents"), py::arg("threads") = 0)
        .def("remove", [](MultiVectorIndex& x, const py::handle& ids) {
            const std::vector<std::uint64_t> id = to_ids(ids);
            std::size_t n = 0;
            py::gil_scoped_release free;
            for (const std::uint64_t i : id) n += x.remove(i);
            return n;
        }, py::arg("ids"), "Removes one ID or many; returns how many were stored.")
        .def("get", [](const MultiVectorIndex& x, std::uint64_t id) -> py::object {
            const auto v = x.get(id);
            return v ? rows_to_py(*v, x.dim()) : py::none();
        }, py::arg("id"), "Its vectors, as an array (n, dim); None if there is no such document.")
        .def("ids", on_object(&MultiVectorIndex::ids))
        .def("search", [](const MultiVectorIndex& x, const py::handle& query, std::size_t k, std::size_t per_vector, std::size_t ef, std::size_t rescore, Seconds timeout) {
            const FloatArray q = to_rows(query, x.dim());
            SearchOptions o;
            if (timeout) o.deadline = deadline_in(*timeout);
            std::vector<SearchResult> r;
            {
                py::gil_scoped_release free;
                r = x.search(queries_of(q), k, o, MaxSimOptions{per_vector, ef, rescore});
            }
            return results_1d(r);
        }, py::arg("query"), py::arg("k") = 10, py::arg("per_vector") = 0, py::arg("ef") = 0, py::arg("rescore") = 0, py::arg("timeout") = py::none(),
           "The documents with the highest MaxSim: (ids, distances), closest first; see maxsim_distance().")
        .def("upkeep", [](MultiVectorIndex& x) { py::gil_scoped_release free; return x.upkeep().nodes_repaired; })
        .def("rebuild", [](MultiVectorIndex& x) { py::gil_scoped_release free; return x.rebuild().kept; })
        .def("health", [](const MultiVectorIndex& x, std::size_t recall_sample) {
            HealthOptions o;
            o.recall_sample = recall_sample;
            HealthReport h;
            {
                py::gil_scoped_release free;
                h = x.index().health(o);
            }
            return health_dict(h);
        }, py::arg("recall_sample") = 100)
        .def("save", [](const MultiVectorIndex& x, const std::string& path) { py::gil_scoped_release free; x.save(path); }, py::arg("path"))
        .def_static("load", [](const std::string& path) { py::gil_scoped_release free; return MultiVectorIndex::load(path); }, py::arg("path"))
        .def("_observe", [](MultiVectorIndex& x, std::shared_ptr<Observer> o, const std::string& name, std::size_t recall_every) { x.observe(std::move(o), {name, recall_every}); });
    m.def("maxsim", [](const py::handle& query, const py::handle& document) {
        const FloatArray q = to_matrix(query, "query"), d = to_rows(document, static_cast<std::size_t>(q.shape(1)));
        return maxsim(queries_of(q), queries_of(d), static_cast<std::size_t>(q.shape(1)));
    }, py::arg("query"), py::arg("document"), "ColBERT's score: for each query vector its highest cosine similarity to a vector of the document, summed.");
    m.def("maxsim_distance", [](const py::handle& query, const py::handle& document, Metric metric) {
        const FloatArray q = to_matrix(query, "query"), d = to_rows(document, static_cast<std::size_t>(q.shape(1)));
        return maxsim_distance(queries_of(q), queries_of(d), static_cast<std::size_t>(q.shape(1)), metric);
    }, py::arg("query"), py::arg("document"), py::arg("metric") = Metric::Cosine, "The distance MultiVectorIndex.search() returns: lower is better, for every metric.");

    // ------------------------------------------------------------ observability
    // No Python function is called from the library's threads: an index may be locked then,
    // and another thread may hold the GIL while it waits for that lock.
    py::class_<Observer, std::shared_ptr<Observer>>(m, "_Observer");
    py::class_<ObserverList, Observer, std::shared_ptr<ObserverList>>(m, "_ObserverList").def(py::init<std::vector<std::shared_ptr<Observer>>>());
    py::class_<Metrics, std::shared_ptr<Metrics>>(m, "_Metrics")
        .def(py::init<>())
        .def("prometheus", on_object(&Metrics::prometheus))
        .def("otlp_json", &Metrics::otlp_json, py::arg("resource"))
        .def("value", &Metrics::value, py::arg("name"), py::arg("labels"))
        .def("quantile", &Metrics::quantile, py::arg("name"), py::arg("labels"), py::arg("q"))
        .def("add", &Metrics::add, py::arg("name"), py::arg("labels"), py::arg("amount") = 1.0)
        .def("set", &Metrics::set, py::arg("name"), py::arg("labels"), py::arg("value"))
        .def("observe", &Metrics::observe, py::arg("name"), py::arg("labels"), py::arg("value"))
        .def("clear", on_object(&Metrics::clear));
    py::class_<MetricsObserver, Observer, std::shared_ptr<MetricsObserver>>(m, "_MetricsObserver").def(py::init<std::shared_ptr<Metrics>>());
    py::class_<EventLog, Observer, std::shared_ptr<EventLog>>(m, "_EventLog")
        .def(py::init<double, double, std::size_t>(), py::arg("slow_search_ms"), py::arg("slow_change_ms"), py::arg("capacity"))
        .def("drain", on_object(&EventLog::drain))
        .def_property_readonly("dropped", on_object(&EventLog::dropped));

    // ------------------------------------------------------------ files of vectors
    m.def("_read_vectors", [](const std::string& path, std::size_t limit, std::size_t first) {
        VectorRows<float> r;
        {
            py::gil_scoped_release free;
            r = read_vector_file(path, limit, first);
        }
        return rows_to_py(r.values, r.dim);  // (an empty file: shape (0, 0))
    });
    m.def("_read_ivecs", [](const std::string& path, std::size_t limit, std::size_t first) {
        VectorRows<std::int32_t> r;
        {
            py::gil_scoped_release free;
            r = read_ivecs(path, limit, first);
        }
        py::array_t<std::int32_t> a({static_cast<py::ssize_t>(r.size()), static_cast<py::ssize_t>(r.dim)});
        std::copy(r.values.begin(), r.values.end(), a.mutable_data());
        return a;
    });
    m.def("_write_fvecs", [](const std::string& path, const FloatArray& a) { write_fvecs(path, queries_of(a), static_cast<std::size_t>(a.shape(1))); });
    m.def("_write_fbin", [](const std::string& path, const FloatArray& a) { write_vectors_file(path, queries_of(a), static_cast<std::size_t>(a.shape(1))); });
    m.def("_write_ivecs", [](const std::string& path, const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& a) {
        write_ivecs(path, {a.data(), static_cast<std::size_t>(a.size())}, static_cast<std::size_t>(a.shape(1)));
    });

#if defined(HNSW_LITE_SERVER)
    // ------------------------------------------------------------ the server
    py::class_<ServerOptions>(m, "_ServerOptions")
        .def(py::init<>())
        .def_readwrite("data_dir", &ServerOptions::data_dir)
        .def_readwrite("host", &ServerOptions::host)
        .def_readwrite("port", &ServerOptions::port)
        .def_readwrite("api_key", &ServerOptions::api_key)
        .def_readwrite("read_only_api_key", &ServerOptions::read_only_api_key)
        .def_readwrite("read_only", &ServerOptions::read_only)
        .def_readwrite("allow_open_access", &ServerOptions::allow_open_access)
        .def_readwrite("cors_origin", &ServerOptions::cors_origin)
        .def_readwrite("threads", &ServerOptions::threads)
        .def_readwrite("max_connections", &ServerOptions::max_connections)
        .def_readwrite("max_body_bytes", &ServerOptions::max_body_bytes);
    py::class_<Server, std::unique_ptr<Server, WithoutGil<Server>>>(m, "_Server")
        .def(py::init([](const ServerOptions& o) { py::gil_scoped_release free; return new Server(o); }), py::arg("options"))
        .def("start", on_object(&Server::start))
        .def("stop", on_object(&Server::stop), py::call_guard<py::gil_scoped_release>())
        .def("add", &Server::add, py::arg("name"), py::arg("collection"), py::call_guard<py::gil_scoped_release>())
        .def("collections", on_object(&Server::collections))
        .def("metrics", on_object(&Server::metrics))
        .def_property_readonly("url", on_object(&Server::url))
        .def_property_readonly("port", on_object(&Server::port));
#endif
}