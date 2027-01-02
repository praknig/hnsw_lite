/**
 * @file json_api.cpp
 * @brief Settings, documents, filters, queries and results from and to JSON.
 */
#include "json_api.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

#include "thread_pool.h"

namespace vecdb::json {

namespace {

/// An object being read: each member is taken once by name; done() refuses the rest.
class Members {
public:
    Members(const Value& v, std::string what) : what_(std::move(what)), members_(v.is_null() ? none() : v.object(what_)), taken_(members_.size()) {}

    /// The member, or null if it is absent (or null itself: the default is meant).
    const Value* take(std::string_view name) {
        for (std::size_t i = 0; i < members_.size(); ++i)
            if (members_[i].first == name) {
                taken_[i] = 1;
                return members_[i].second.is_null() ? nullptr : &members_[i].second;
            }
        return nullptr;
    }
    const Value& need(std::string_view name) {
        const Value* v = take(name);
        if (!v) throw std::invalid_argument(at(name) + " is missing");
        return *v;
    }
    std::string at(std::string_view name) const { return what_ + "." + std::string(name); }

    void get(std::string_view name, bool& out) { if (const Value* v = take(name)) out = v->boolean(at(name)); }
    void get(std::string_view name, double& out) { if (const Value* v = take(name)) out = v->number(at(name)); }
    void get(std::string_view name, std::string& out) { if (const Value* v = take(name)) out = v->string(at(name)); }
    void get(std::string_view name, std::optional<double>& out) { if (const Value* v = take(name)) out = v->number(at(name)); }
    template <class T>
        requires(std::is_integral_v<T> && !std::is_same_v<T, bool>)
    void get(std::string_view name, T& out) {
        const Value* v = take(name);
        if (!v) return;
        if constexpr (std::is_signed_v<T>) out = v->integer(at(name));
        else {
            const std::uint64_t n = v->whole(at(name));
            if (n > std::numeric_limits<T>::max()) throw std::invalid_argument(at(name) + ": too large");  // GCOVR_EXCL_BR_LINE: only with a 32-bit size_t
            out = static_cast<T>(n);
        }
    }
    /// One of a few words.
    template <class E>
    void choose(std::string_view name, E& out, std::initializer_list<std::pair<const char*, E>> words) {
        const Value* v = take(name);
        if (!v) return;
        const std::string& s = v->string(at(name));
        std::string all;
        for (const auto& [word, e] : words) {
            if (s == word) {
                out = e;
                return;
            }
            all += (all.empty() ? "" : ", ") + std::string(word);
        }
        throw std::invalid_argument(at(name) + ": " + quote(s) + " is not one of " + all);
    }
    void done() const {
        for (std::size_t i = 0; i < members_.size(); ++i)
            if (!taken_[i]) throw std::invalid_argument(what_ + ": unknown member " + quote(members_[i].first));
    }

private:
    static const std::vector<std::pair<std::string, Value>>& none() {
        static const std::vector<std::pair<std::string, Value>> empty;  // GCOVR_EXCL_BR_LINE: initialization guard
        return empty;
    }
    std::string what_;
    const std::vector<std::pair<std::string, Value>>& members_;
    std::vector<std::uint8_t> taken_;
};

std::string or_null(const std::optional<double>& v) {
    if (!v) return "null";
    return number(*v);
}
std::string or_null(const std::optional<std::uint64_t>& v) {
    if (!v) return "null";
    return std::to_string(*v);
}

/// {"$date": "2024-05-17"}: a date as the integer it is stored as.
const Value* date_of(const Value& v) {
    if (!v.is_object() || v.size() != 0) return nullptr;
    const auto& m = v.object("");
    return m.size() == 1 && m[0].first == "$date" ? &m[0].second : nullptr;
}

/// A single value: a string, a boolean, a number or a date.
vecdb::Value scalar(const Value& v, const std::string& what) {
    if (const Value* d = date_of(v)) return vecdb::Value::of_int(parse_date(d->string(what + ".$date")));
    switch (v.type()) {
        case Value::Type::Bool: return vecdb::Value::of_bool(v.boolean(what));
        case Value::Type::String: return vecdb::Value::of_keyword(v.string(what));
        case Value::Type::Int:
        case Value::Type::UInt: return vecdb::Value::of_int(v.integer(what));
        case Value::Type::Double: return vecdb::Value::of_float(v.number(what));
        default: throw std::invalid_argument(what + ": expected a string, a number, true, false or {\"$date\": ...}");
    }
}

std::vector<std::string> strings(const Value& v, const std::string& what) {
    if (!v.is_array()) throw std::invalid_argument(what + ": expected an array of strings");
    std::vector<std::string> out;
    for (std::size_t i = 0; i < v.size(); ++i) out.push_back(v[i].string(what));
    return out;
}

/// All of them, nested as shallow as can be.
template <class Combine>
Filter joined(const std::vector<Filter>& parts, std::size_t from, std::size_t to, const Combine& combine) {
    if (to - from == 1) return parts[from];
    const std::size_t middle = from + (to - from) / 2;
    return combine(joined(parts, from, middle, combine), joined(parts, middle, to, combine));
}

std::vector<vecdb::Value> scalars(const Value& v, const std::string& what) {
    if (!v.is_array()) throw std::invalid_argument(what + ": expected an array");
    std::vector<vecdb::Value> out;
    for (std::size_t i = 0; i < v.size(); ++i) out.push_back(scalar(v[i], what));
    return out;
}

/// field in values. (Booleans have no list of their own.)
Filter one_of(const std::string& field, const Value& v, const std::string& what) {
    const std::vector<vecdb::Value> values = scalars(v, what);
    if (values.empty() || values[0].type != FieldType::Bool) return Filter::in(field, values);
    std::vector<Filter> each;
    for (const vecdb::Value& x : values) each.push_back(Filter::eq(field, x));
    return joined(each, 0, each.size(), [](const Filter& a, const Filter& b) { return a || b; });
}

Filter condition(const std::string& field, const std::string& op, const Value& v) {
    const std::string what = "filter." + field + "." + op;
    if (op == "$eq") return Filter::eq(field, scalar(v, what));
    if (op == "$ne") return Filter::ne(field, scalar(v, what));
    if (op == "$gt") return Filter::gt(field, scalar(v, what));
    if (op == "$gte") return Filter::ge(field, scalar(v, what));
    if (op == "$lt") return Filter::lt(field, scalar(v, what));
    if (op == "$lte") return Filter::le(field, scalar(v, what));
    if (op == "$in") return one_of(field, v, what);
    if (op == "$nin") return Filter::exists(field) && !one_of(field, v, what);
    if (op == "$has") return Filter::has_tag(field, v.string(what));
    if (op == "$has_any") return Filter::has_any_tag(field, strings(v, what));
    if (op == "$has_all") return Filter::has_all_tags(field, strings(v, what));
    if (op == "$exists") {
        Filter f = Filter::exists(field);
        if (v.boolean(what)) return f;
        return !f;
    }
    throw std::invalid_argument(what + ": unknown operator; expected $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $has, $has_any, $has_all or $exists");
}

Name name_of(const Value& v, const std::string& what) {
    if (v.is_string()) return {v.string(what), 0};
    if (!v.is_number()) throw std::invalid_argument(what + ": expected an integer of 0 or more, or a string key");
    return {std::nullopt, v.whole(what)};
}
std::vector<Name> names(const Value& v, const std::string& what) {
    if (!v.is_array()) throw std::invalid_argument(what + ": expected an array of ids");
    std::vector<Name> out;
    for (std::size_t i = 0; i < v.size(); ++i) out.push_back(name_of(v[i], what + "[" + std::to_string(i) + "]"));
    return out;
}

SparseVector sparse(const Value& v, const std::string& what) {
    Members m(v, what);
    SparseVector out;
    const Value& indices = m.need("indices");
    if (!indices.is_array()) throw std::invalid_argument(what + ".indices: expected an array");
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const std::uint64_t n = indices[i].whole(what + ".indices");
        if (n > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument(what + ".indices: above the 32-bit range");
        out.indices.push_back(static_cast<std::uint32_t>(n));
    }
    out.values = m.need("values").floats(what + ".values");
    m.done();
    return out;
}

/// One vector, or [[...], [...]]: several, back to back.
std::vector<float> rows(const Value& v, const std::string& what) {
    if (!v.is_array() || v.size() == 0 || !v[0].is_array()) return v.floats(what);
    std::vector<float> out;
    std::size_t width = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::vector<float> row = v[i].floats(what);
        if (i == 0) width = row.size();
        if (row.size() != width) throw std::invalid_argument(what + ": vectors of different lengths");
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

std::map<std::string, std::vector<float>> named_vectors(const Value& v, const std::string& what) {
    std::map<std::string, std::vector<float>> out;
    for (const auto& [name, x] : v.object(what))
        if (!x.is_null()) out[name] = rows(x, what + "." + name);
    return out;
}

std::int64_t date_or_ms(const Value& v, const std::string& what) {  // as text, {"$date": text} or milliseconds
    if (const Value* d = date_of(v)) return parse_date(d->string(what + ".$date"));
    return v.is_string() ? parse_date(v.string(what)) : v.integer(what);
}

Given read_document(const Value& v, const std::string& what, const Schema& schema) {
    Members m(v, what);
    // By "key" (as documents are returned: "id" is then the number that belongs to it) or "id".
    const Value* key = m.take("key");
    const Value* id = key ? m.take("id") : &m.need("id");
    Given g;
    if (key) g.name.key = key->string(m.at("key"));
    else g.name = name_of(*id, m.at("id"));
    if (const Value* x = m.take("vector")) g.document.vector = x->floats(m.at("vector"));
    m.get("text", g.document.text);
    if (const Value* x = m.take("sparse")) g.document.sparse = sparse(*x, m.at("sparse"));
    if (const Value* x = m.take("vectors")) g.document.vectors = named_vectors(*x, m.at("vectors"));
    if (const Value* x = m.take("metadata")) g.document.metadata = metadata(*x, schema);
    if (const Value* x = m.take("expires_at")) g.document.expires_at = date_or_ms(*x, m.at("expires_at"));
    m.done();
    return g;
}

ScoreModifiers modifiers(const Value& v) {
    ScoreModifiers out;
    Members m(v, "modifiers");
    const auto each = [&](const char* name, const auto& read) {  // one rule, or an array of them
        const Value* x = m.take(name);
        if (!x) return;
        if (!x->is_array()) return read(*x, m.at(name));
        for (std::size_t i = 0; i < x->size(); ++i) read((*x)[i], m.at(name) + "[" + std::to_string(i) + "]");
    };
    each("decay", [&](const Value& x, const std::string& what) {
        Members d(x, what);
        RecencyDecay r;
        r.field = d.need("field").string(d.at("field"));
        r.origin = double(now_ms());
        if (const Value* o = d.take("origin")) {
            const std::string at = d.at("origin");
            r.origin = o->is_string() || date_of(*o) ? double(date_or_ms(*o, at)) : o->number(at);
        }
        std::size_t units = 0;
        for (const auto& [unit, ms] : std::initializer_list<std::pair<const char*, double>>{
                 {"half_life", 1}, {"half_life_seconds", 1e3}, {"half_life_minutes", 6e4}, {"half_life_hours", 3.6e6}, {"half_life_days", 8.64e7}})
            if (const Value* h = d.take(unit)) r.half_life = h->number(d.at(unit)) * ms, ++units;
        if (units != 1) throw std::invalid_argument(what + ": needs exactly one of half_life, half_life_seconds, half_life_minutes, half_life_hours, half_life_days");
        d.choose("shape", r.shape, {{"exponential", DecayShape::Exponential}, {"linear", DecayShape::Linear}});
        d.get("missing", r.missing);
        d.get("floor", r.floor);
        d.done();
        out.decays.push_back(std::move(r));
    });
    each("multiply", [&](const Value& x, const std::string& what) {
        FieldMultiplier f;
        if (x.is_string()) f.field = x.string(what);
        else {
            Members d(x, what);
            f.field = d.need("field").string(d.at("field"));
            d.get("missing", f.missing);
            d.get("min", f.min);
            d.get("max", f.max);
            d.done();
        }
        out.multipliers.push_back(std::move(f));
    });
    each("boost", [&](const Value& x, const std::string& what) {
        Members d(x, what);
        out.boosts.push_back({filter(d.need("when")), d.need("bonus").number(d.at("bonus"))});
        d.done();
    });
    m.get("pool", out.pool);
    m.done();
    out.validate();
    return out;
}

std::optional<std::chrono::steady_clock::time_point> deadline(Members& m) {
    const Value* v = m.take("timeout_ms");
    if (!v) return std::nullopt;
    const double ms = v->number(m.at("timeout_ms"));
    if (!(ms >= 0)) throw std::invalid_argument(m.at("timeout_ms") + ": must not be negative");
    return std::chrono::steady_clock::now() + std::chrono::microseconds(static_cast<std::int64_t>(std::min(ms, 1e12) * 1e3));
}

QuantizationParams quantization(const Value& v, const std::string& what) {
    QuantizationParams q;
    const auto codec = [&](Members& m) {
        m.choose("codec", q.codec, {{"none", CodecKind::None}, {"sq8", CodecKind::SQ8}, {"binary", CodecKind::Binary}, {"pq", CodecKind::PQ},
                                    {"float16", CodecKind::F16}, {"bfloat16", CodecKind::BF16}, {"rabitq", CodecKind::RaBitQ},
                                    {"rabitq2", CodecKind::RaBitQ2}, {"rabitq4", CodecKind::RaBitQ4}, {"pq4", CodecKind::PQ4}});
    };
    Members m(v, what);
    codec(m);
    m.get("train_after", q.train_after);
    m.get("rerank", q.rerank);
    m.get("rerank_factor", q.rerank_factor);
    m.get("truncate_to", q.truncate_to);
    m.get("keep_full_vectors", q.keep_full_vectors);
    m.get("pq_subspaces", q.pq_subspaces);
    m.choose("originals", q.originals, {{"exact", OriginalsKind::Exact}, {"float16", OriginalsKind::F16}, {"none", OriginalsKind::None}});
    m.done();
    return q;
}

HnswParams graph(const Value& v, const std::string& what) {
    HnswParams p;
    Members m(v, what);
    m.get("M", p.M);
    m.get("ef_construction", p.ef_construction);
    m.get("seed", p.seed);
    m.get("repair_on_remove", p.repair_on_remove);
    m.get("colocate_links", p.colocate_links);
    if (const Value* q = m.take("quantization")) p.quantization = quantization(*q, m.at("quantization"));
    m.done();
    return p;
}

/// {"fields": {"year": "int", ...}, "strict": false}
Schema schema_of(const Value& v) {
    Members m(v, "schema");
    bool strict = false;
    m.get("strict", strict);
    std::vector<FieldSpec> fields;
    if (const Value* f = m.take("fields"))
        for (const auto& [name, type] : f->object("schema.fields")) {
            const std::string& t = type.string("schema.fields." + name);
            const auto known = {std::pair{"int", FieldType::Int}, {"float", FieldType::Float}, {"bool", FieldType::Bool}, {"keyword", FieldType::Keyword}, {"tags", FieldType::Tags}};
            const auto it = std::find_if(known.begin(), known.end(), [&](const auto& k) { return t == k.first; });
            if (it == known.end()) throw std::invalid_argument("schema.fields." + name + ": " + quote(t) + " is not one of int, float, bool, keyword, tags");
            fields.push_back({name, it->second});
        }
    m.done();
    if (strict) return Schema::strict(std::move(fields));
    return Schema::dynamic(std::move(fields));
}

const char* type_name(FieldType t) {
    switch (t) {
        case FieldType::Int: return "int";
        case FieldType::Float: return "float";
        case FieldType::Bool: return "bool";
        case FieldType::Keyword: return "keyword";
        default: return "tags";
    }
}

std::string text_of(const Schema& s) {
    std::string out = std::string("{\"strict\":") + (s.mode() == SchemaMode::Strict ? "true" : "false") + ",\"fields\":{";
    for (std::size_t i = 0; i < s.fields().size(); ++i) out += (i ? "," : "") + quote(s.fields()[i].name) + ":\"" + type_name(s.fields()[i].type) + "\"";
    return out + "}}";
}

/// "grouped", or {"mode": "grouped", "group_interval_ms": 10, "keep_snapshots": 2}
DurableOptions durability(const Value& v) {
    DurableOptions d;
    const auto mode = [&](Members& m) {
        m.choose("mode", d.durability, {{"buffered", Durability::Buffered}, {"grouped", Durability::Grouped}, {"synced", Durability::Synced}});
    };
    if (v.is_string()) {
        const Value wrapped = Value::parse("{\"mode\":" + quote(v.string("durability")) + "}");
        Members m(wrapped, "durability");
        mode(m);
        return d;
    }
    Members m(v, "durability");
    mode(m);
    m.get("keep_snapshots", d.keep_snapshots);
    std::int64_t interval = d.group_interval.count();
    m.get("group_interval_ms", interval);
    d.group_interval = std::chrono::milliseconds(interval);
    m.done();
    return d;
}

std::string text_of(const vecdb::Value& v) {
    switch (v.type) {
        case FieldType::Int: return std::to_string(v.i);
        case FieldType::Float: {
            std::string s = number(v.f);
            if (s.find_first_of(".en") == std::string::npos) s += ".0";  // a float still, read back
            return s;
        }
        case FieldType::Bool: return v.b ? "true" : "false";
        case FieldType::Keyword: return quote(v.s);
        default: {
            std::string out = "[";
            for (const std::string& t : v.tags) {
                if (out.size() > 1) out += ',';
                append_quoted(out, t);
            }
            return out + "]";
        }
    }
}

std::string text_of(const SparseVector& s) {
    std::string out = "{\"indices\":[";
    for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s.indices[i]);
    return out + "],\"values\":" + json::text_of(s.values) + "}";
}

/// Named vectors; of a multi field, as [[...], [...]].
std::string text_of(const std::map<std::string, std::vector<float>>& vectors, const std::vector<VectorField>& fields) {
    std::string out = "{";
    for (const auto& [name, v] : vectors) {
        const auto f = std::find_if(fields.begin(), fields.end(), [&, &name = name](const VectorField& x) { return x.name == name; });
        if (out.size() > 1) out += ',';
        out += quote(name) + ":";
        if (!f->multi) {
            out += json::text_of(v);
            continue;
        }
        out += '[';
        for (std::size_t i = 0; i < v.size(); i += f->dim) out += (i ? "," : "") + json::text_of(std::vector<float>(v.begin() + std::ptrdiff_t(i), v.begin() + std::ptrdiff_t(i + f->dim)));
        out += ']';
    }
    return out + "}";
}

std::string text_of(const DocumentRecord& d, const CollectionOptions& o, bool text, bool metadata) {
    std::string out = "{\"id\":" + std::to_string(d.id);
    if (d.key) out += ",\"key\":" + quote(*d.key);
    if (d.vector) out += ",\"vector\":" + json::text_of(*d.vector);
    if (d.sparse) out += ",\"sparse\":" + text_of(*d.sparse);
    if (!d.vectors.empty()) out += ",\"vectors\":" + text_of(d.vectors, o.vectors);
    if (text && o.text && o.store_text) out += ",\"text\":" + quote(d.text);
    if (metadata) out += ",\"metadata\":" + json::text_of(d.metadata);
    if (d.expires_at) out += ",\"expires_at\":" + std::to_string(*d.expires_at);
    return out + "}";
}

std::string text_of(const CollectionHit& h) {
    std::string out = "{\"id\":" + std::to_string(h.id);
    if (h.key) out += ",\"key\":" + quote(*h.key);
    out += ",\"score\":" + number(h.score);
    if (h.base_score) out += ",\"base_score\":" + number(*h.base_score);
    if (h.vector_rank) out += ",\"vector_rank\":" + std::to_string(*h.vector_rank) + ",\"vector_distance\":" + number(*h.vector_distance);
    if (h.text_rank) out += ",\"text_rank\":" + std::to_string(*h.text_rank) + ",\"text_score\":" + number(*h.text_score);
    if (h.sparse_rank) out += ",\"sparse_rank\":" + std::to_string(*h.sparse_rank) + ",\"sparse_score\":" + number(*h.sparse_score);
    if (!h.vectors.empty()) {
        out += ",\"vectors\":{";
        bool first = true;
        for (const auto& [name, place] : h.vectors) {
            if (!std::exchange(first, false)) out += ',';
            out += quote(name) + ":{\"rank\":" + std::to_string(place.first) + ",\"distance\":" + number(place.second) + "}";
        }
        out += '}';
    }
    if (h.metadata) out += ",\"metadata\":" + json::text_of(*h.metadata);
    if (h.text) out += ",\"text\":" + quote(*h.text);
    return out + "}";
}

std::string text_of(const std::vector<CollectionHit>& hits) {
    std::string out = "[";
    for (std::size_t i = 0; i < hits.size(); ++i) out += (i ? "," : "") + text_of(hits[i]);
    return out + "]";
}

std::string text_of(const std::vector<FacetResult>& facets) {
    std::string out = "{";
    for (std::size_t i = 0; i < facets.size(); ++i) {
        const FacetResult& f = facets[i];
        out += (i ? "," : "") + quote(f.field) + ":{\"total\":" + std::to_string(f.total) + ",\"missing\":" + std::to_string(f.missing);
        if (f.buckets.empty()) {
            out += ",\"values\":[";
            for (std::size_t j = 0; j < f.values.size(); ++j) out += (j ? ",{\"value\":" : "{\"value\":") + text_of(f.values[j].value) + ",\"count\":" + std::to_string(f.values[j].count) + "}";
            out += "],\"other\":" + std::to_string(f.other);
        } else {
            out += ",\"buckets\":[";
            for (std::size_t j = 0; j < f.buckets.size(); ++j) {
                const FacetBucket& b = f.buckets[j];
                out += (j ? ",{\"from\":" : "{\"from\":") + or_null(b.from) + ",\"to\":" + or_null(b.to) + ",\"count\":" + std::to_string(b.count) + "}";
            }
            out += "]";
        }
        if (f.distinct) out += ",\"distinct\":" + std::to_string(*f.distinct);
        out += "}";
    }
    return out + "}";
}

std::string text_of(const HealthReport& h) {
    const auto maybe = [](const char* name, const std::optional<double>& v) {
        std::string out;
        if (v) out = std::string(",\"") + name + "\":" + number(*v);
        return out;
    };
    return "{\"live\":" + std::to_string(h.live) + ",\"slots\":" + std::to_string(h.slots) + ",\"free_slots\":" + std::to_string(h.free_slots) +
           ",\"mean_degree\":" + number(h.mean_degree) + ",\"min_degree\":" + std::to_string(h.min_degree) + ",\"underfull\":" + std::to_string(h.underfull) +
           ",\"unreachable\":" + std::to_string(h.unreachable) + ",\"links_to_removed\":" + std::to_string(h.links_to_removed) + ",\"stale_links\":" + std::to_string(h.stale_links) +
           ",\"lists\":" + std::to_string(h.lists) + ",\"churn\":" + number(h.churn()) + maybe("codec_error", h.codec_error) + maybe("codec_error_retrained", h.codec_error_retrained) + maybe("recall", h.recall) + "}";
}

std::vector<FacetRequest> facet_requests(const Value& v) {
    if (!v.is_array()) throw std::invalid_argument("fields: expected an array of field names or objects");
    std::vector<FacetRequest> out;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const Value f = v[i];
        FacetRequest r;
        if (f.is_string()) r.field = f.string("fields");
        else {
            Members m(f, "fields[" + std::to_string(i) + "]");
            r.field = m.need("field").string(m.at("field"));
            m.get("limit", r.limit);
            if (const Value* b = m.take("ranges")) r.boundaries = b->numbers(m.at("ranges"));
            m.get("distinct", r.distinct);
            m.done();
        }
        for (const FacetRequest& other : out)
            if (other.field == r.field) throw std::invalid_argument("fields: " + quote(r.field) + " asked for twice (results are keyed by field)");
        out.push_back(std::move(r));
    }
    return out;
}

std::string quoted_list(const std::vector<std::string>& v) { return text_of(vecdb::Value::of_tags(v)); }

// ---------------------------------------------------------------- collections

/// What a call works on: the whole collection, or one tenant's part of it. Both have the
/// same functions, but for changing metadata by key.
bool set_metadata(Collection& c, const Name& n, const Metadata& m) { return n.key ? c.set_metadata(*n.key, m) : c.set_metadata(n.id, m); }
bool set_metadata(CollectionTenant& t, const Name& n, const Metadata& m) {
    if (n.key && !t.contains(*n.key)) return false;
    return t.set_metadata(n.key ? t.id_of(*n.key) : n.id, m);
}
std::size_t set_metadata_where(Collection& c, const Filter& f, const Metadata& m) { return c.set_metadata_where(f, m); }
std::size_t set_metadata_where(CollectionTenant& t, const Filter& f, const Metadata& m) {
    std::size_t n = 0;
    CollectionScanOptions o;
    o.filter = f;
    o.limit = std::numeric_limits<std::size_t>::max();
    o.with_vectors = o.with_text = o.with_metadata = false;
    for (const DocumentRecord& d : t.scan(o).documents) n += t.set_metadata(d.id, m);
    return n;
}

/// Runs `f` on the collection, or on the tenant's part of it if the arguments name one.
template <class F>
std::string scoped(Collection& c, Members& m, F&& f) {
    if (const Value* t = m.take("tenant")) {
        CollectionTenant tenant = c.tenant(t->string(m.at("tenant")));
        return f(tenant);
    }
    return f(c);
}

/// The query's parts and search()'s options.
struct Asked {
    CollectionQuery query;
    CollectionSearchOptions options;
    bool stopped = false;
};
void read_options(Members& m, Asked& a) {
    CollectionSearchOptions& o = a.options;
    if (const Value* v = m.take("filter")) o.filter = filter(*v);
    m.get("ef", o.ef);
    m.get("target_recall", o.target_recall);
    m.get("with_metadata", o.with_metadata);
    m.get("with_text", o.with_text);
    if (const Value* v = m.take("tenant")) o.tenant = v->string(m.at("tenant"));
    m.get("all_tenants", o.all_tenants);
    o.deadline = deadline(m);
    o.stopped_early = &a.stopped;
}
void read_query(Members& m, Asked& a) {
    CollectionSearchOptions& o = a.options;
    if (const Value* v = m.take("vector")) a.query.vector = v->floats(m.at("vector"));
    m.get("text", a.query.text);
    if (const Value* v = m.take("sparse")) a.query.sparse = sparse(*v, m.at("sparse"));
    if (const Value* v = m.take("vectors")) a.query.vectors = named_vectors(*v, m.at("vectors"));
    m.choose("fusion", o.fusion, {{"rrf", Fusion::Rrf}, {"weighted", Fusion::Weighted}});
    m.get("rrf_k", o.rrf_k);
    m.get("vector_weight", o.vector_weight);
    m.get("text_weight", o.text_weight);
    m.get("sparse_weight", o.sparse_weight);
    if (const Value* v = m.take("vector_weights"))
        for (const auto& [name, w] : v->object(m.at("vector_weights"))) o.vector_weights[name] = w.number(m.at("vector_weights"));
    m.get("candidates", o.candidates);
    if (const Value* v = m.take("modifiers")) o.modifiers = modifiers(*v);
    m.get("diversity", o.diversity);
    read_options(m, a);
}

std::string write_documents(Collection& c, Members& m, const char* what, bool replace) {
    const Value* one = m.take("document");
    const Value* many = m.take("documents");
    if (!one == !many) throw std::invalid_argument(std::string(what) + ": give either document or documents");
    if (many && !many->is_array()) throw std::invalid_argument(m.at("documents") + ": expected an array");
    // Everything is read before anything is stored.
    const Schema schema = c.schema();
    std::vector<Given> given;
    if (one) given.push_back(read_document(*one, m.at("document"), schema));
    else
        for (std::size_t i = 0; i < many->size(); ++i) given.push_back(read_document((*many)[i], m.at("documents") + "[" + std::to_string(i) + "]", schema));
    return scoped(c, m, [&](auto& t) {
        m.done();
        std::size_t added = 0, replaced = 0;
        for (std::size_t i = 0; i < given.size(); ++i) {
            const auto& [name, d] = given[i];
            try {
                if (replace) (name.key ? t.upsert(*name.key, d) : t.upsert(name.id, d)) ? ++added : ++replaced;
                else name.key ? t.add(*name.key, d) : t.add(name.id, d), ++added;
            } catch (const std::invalid_argument& e) {
                if (one) throw;
                std::string why = "documents[" + std::to_string(i) + "]: " + e.what();
                if (i == 0) why += " (nothing is stored)";
                else why += " (the " + std::to_string(i) + " before it are stored)";
                throw std::invalid_argument(why);
            }
        }
        std::string out = "{\"added\":" + std::to_string(added);
        if (replace) out += ",\"replaced\":" + std::to_string(replaced);
        return out + "}";
    });
}

std::vector<Name> given_ids(Members& m, const char* what) {
    const Value* one = m.take("id");
    const Value* many = m.take("ids");
    if (!one == !many) throw std::invalid_argument(std::string(what) + ": give either id or ids");
    if (many) return names(*many, m.at("ids"));
    return {name_of(*one, m.at("id"))};
}

std::string info(const Collection& c) {
    const CollectionOptions o = c.options();
    std::string out = "{\"documents\":" + std::to_string(c.size()) + ",\"durable\":" + (c.durable() ? "true" : "false") + ",\"dim\":" + std::to_string(o.dim) + ",\"metric\":\"" + metric_name(o.metric) +
                      "\",\"text\":" + (o.text ? "true" : "false") + ",\"sparse\":" + (o.sparse ? "true" : "false") + ",\"store_text\":" + (o.store_text ? "true" : "false") + ",\"string_ids\":" + (o.string_ids ? "true" : "false") +
                      ",\"ttl\":{\"enabled\":" + (o.ttl.enabled ? "true" : "false") + ",\"default_ms\":" + std::to_string(o.ttl.default_ms) + "}" +
                      ",\"hnsw\":{\"M\":" + std::to_string(o.hnsw.M) + ",\"ef_construction\":" + std::to_string(o.hnsw.ef_construction) + ",\"codec\":\"" + codec_name(o.hnsw.quantization.codec) + "\"}";
    out += ",\"vectors\":[";
    for (std::size_t i = 0; i < o.vectors.size(); ++i)
        out += (i ? ",{\"name\":" : "{\"name\":") + quote(o.vectors[i].name) + ",\"dim\":" + std::to_string(o.vectors[i].dim) + ",\"metric\":\"" + metric_name(o.vectors[i].metric) + "\",\"multi\":" + (o.vectors[i].multi ? "true" : "false") + "}";
    if (o.tenant_field.empty()) out += "],\"tenant_field\":null";
    else out += "],\"tenant_field\":" + quote(o.tenant_field) + ",\"tenants\":" + std::to_string(c.tenants().size());
    out += ",\"schema\":" + text_of(c.schema()) + ",\"payload_indexes\":" + quoted_list(c.payload_indexes());
    if (c.durable()) {
        const MaintenanceStatus s = c.maintenance_status();
        out += ",\"log\":{\"bytes\":" + std::to_string(s.log_bytes) + ",\"records\":" + std::to_string(s.log_records) + ",\"unsynced_bytes\":" + std::to_string(c.unsynced_log_bytes()) +
               ",\"seconds_since_checkpoint\":" + std::to_string(s.since_checkpoint.count()) + "}";
    }
    return out + "}";
}

using Operation = std::string (*)(Collection&, Members&);
struct Entry {
    const char* name;
    bool reads;
    Operation run;
};

const Entry kOperations[] = {
    {"add", false, [](Collection& c, Members& m) { return write_documents(c, m, "add", false); }},
    {"upsert", false, [](Collection& c, Members& m) { return write_documents(c, m, "upsert", true); }},
    {"remove", false,
     [](Collection& c, Members& m) {
         std::optional<Filter> where;
         std::vector<Name> ids;
         if (const Value* f = m.take("filter")) {
             where = filter(*f);
             if (m.take("id") || m.take("ids")) throw std::invalid_argument("remove: give either ids or a filter");
         } else ids = given_ids(m, "remove");
         return scoped(c, m, [&](auto& t) {
             m.done();
             std::size_t n = 0;
             if (where) n = t.remove_where(*where);
             else
                 for (const Name& i : ids) n += i.key ? t.remove(*i.key) : t.remove(i.id);
             return "{\"removed\":" + std::to_string(n) + "}";
         });
     }},
    {"set_metadata", false,
     [](Collection& c, Members& m) {
         const Metadata changes = metadata(m.need("metadata"), c.schema());
         std::optional<Filter> where;
         std::vector<Name> ids;
         if (const Value* f = m.take("filter")) {
             where = filter(*f);
             if (m.take("id") || m.take("ids")) throw std::invalid_argument("set_metadata: give either ids or a filter");
         } else ids = given_ids(m, "set_metadata");
         return scoped(c, m, [&](auto& t) {
             m.done();
             std::size_t n = 0;
             if (where) n = set_metadata_where(t, *where, changes);
             else
                 for (const Name& i : ids) n += set_metadata(t, i, changes);
             return "{\"changed\":" + std::to_string(n) + "}";
         });
     }},
    {"get", true,
     [](Collection& c, Members& m) {
         const std::vector<Name> ids = given_ids(m, "get");
         bool vectors = true;
         m.get("with_vectors", vectors);
         return scoped(c, m, [&](auto& t) {
             m.done();
             const CollectionOptions o = c.options();
             std::string out = "{\"documents\":[";
             for (std::size_t i = 0; i < ids.size(); ++i) {
                 std::optional<DocumentRecord> d = ids[i].key ? t.get(*ids[i].key) : t.get(ids[i].id);
                 if (d && !vectors) d->vector.reset(), d->sparse.reset(), d->vectors.clear();
                 if (i) out += ',';
                 if (d) out += text_of(*d, o, true, true);
                 else out += "null";
             }
             return out + "]}";
         });
     }},
    {"scan", true,
     [](Collection& c, Members& m) {
         CollectionScanOptions s;
         if (const Value* f = m.take("filter")) s.filter = filter(*f);
         m.get("limit", s.limit);
         if (const Value* a = m.take("after")) s.after = a->whole(m.at("after"));
         m.get("with_vectors", s.with_vectors);
         m.get("with_text", s.with_text);
         m.get("with_metadata", s.with_metadata);
         return scoped(c, m, [&](auto& t) {
             m.done();
             const CollectionOptions o = c.options();
             const CollectionPage p = t.scan(s);
             std::string out = "{\"documents\":[";
             for (std::size_t i = 0; i < p.documents.size(); ++i) out += (i ? "," : "") + text_of(p.documents[i], o, s.with_text, s.with_metadata);
             return out + "],\"next\":" + or_null(p.next) + "}";
         });
     }},
    {"count", true,
     [](Collection& c, Members& m) {
         Filter f;
         if (const Value* x = m.take("filter")) f = filter(*x);
         return scoped(c, m, [&](auto& t) {
             m.done();
             return "{\"count\":" + std::to_string(t.count_where(f)) + "}";
         });
     }},
    {"search", true,
     [](Collection& c, Members& m) {
         Asked a;
         std::size_t k = 10;
         m.get("k", k);
         read_query(m, a);
         m.done();
         const auto hits = c.search(a.query, k, a.options);
         return "{\"hits\":" + text_of(hits) + ",\"stopped_early\":" + (a.stopped ? "true" : "false") + "}";
     }},
    {"search_groups", true,
     [](Collection& c, Members& m) {
         Asked a;
         GroupBy g;
         g.field = m.need("group_by").string(m.at("group_by"));
         m.get("groups", g.groups);
         m.get("per_group", g.per_group);
         m.get("max_candidates", g.max_candidates);
         read_query(m, a);
         m.done();
         const auto groups = c.search_groups(a.query, g, a.options);
         std::string out = "{\"groups\":[";
         for (std::size_t i = 0; i < groups.size(); ++i) out += (i ? ",{\"value\":" : "{\"value\":") + text_of(groups[i].value) + ",\"hits\":" + text_of(groups[i].hits) + "}";
         return out + "],\"stopped_early\":" + (a.stopped ? "true" : "false") + "}";
     }},
    {"recommend", true,
     [](Collection& c, Members& m) {
         Asked a;
         std::size_t k = 10;
         m.get("k", k);
         read_options(m, a);
         // Before the keys below: each tenant has its own, so without one they would seem unknown.
         if (!c.options().tenant_field.empty() && a.options.tenant.has_value() == a.options.all_tenants)
             throw std::invalid_argument("CollectionSearchOptions: say whose documents to search: either tenant or all_tenants");
         Recommend r;
         const auto examples = [&](const char* name, std::vector<std::uint64_t>& out) {
             const Value* v = m.take(name);
             if (!v) return;
             for (const Name& n : names(*v, m.at(name))) {
                 if (!n.key) out.push_back(n.id);
                 else if (a.options.tenant) {
                     const CollectionTenant t = c.tenant(*a.options.tenant);
                     if (!t.contains(*n.key)) throw std::invalid_argument("recommend: unknown document " + quote(*n.key));
                     out.push_back(t.id_of(*n.key));
                 } else {
                     if (!c.contains(*n.key)) throw std::invalid_argument("recommend: unknown document " + quote(*n.key));
                     out.push_back(Collection::id_of(*n.key));
                 }
             }
         };
         examples("positive", r.positive);
         examples("negative", r.negative);
         m.done();
         const auto hits = c.recommend(r, k, a.options);
         return "{\"hits\":" + text_of(hits) + ",\"stopped_early\":" + (a.stopped ? "true" : "false") + "}";
     }},
    {"facets", true,
     [](Collection& c, Members& m) {
         const std::vector<FacetRequest> requests = facet_requests(m.need("fields"));
         std::optional<Filter> f;
         if (const Value* x = m.take("filter")) f = filter(*x);
         if (const Value* ids = m.take("ids")) {
             if (f) throw std::invalid_argument("facets: give a filter or ids, not both");
             const std::vector<Name> asked = names(*ids, m.at("ids"));
             return scoped(c, m, [&](auto& t) {
                 m.done();
                 std::vector<std::uint64_t> at;
                 for (const Name& n : asked) at.push_back(n.key ? t.id_of(*n.key) : n.id);  // a tenant's keys are its own
                 return text_of(t.facets_for(at, requests));
             });
         }
         return scoped(c, m, [&](auto& t) {
             m.done();
             return text_of(t.facets(requests, f));
         });
     }},
    {"info", true, [](Collection& c, Members& m) { return m.done(), info(c); }},
    {"tenants", true,
     [](Collection& c, Members& m) {
         m.done();
         std::string out = "{\"tenants\":[";
         for (const TenantInfo& t : c.tenants()) out += (out.back() == '[' ? "{\"name\":" : ",{\"name\":") + quote(t.name) + ",\"documents\":" + std::to_string(t.documents) + "}";
         return out + "]}";
     }},
    {"clear_tenant", false,
     [](Collection& c, Members& m) {
         CollectionTenant t = c.tenant(m.need("tenant").string(m.at("tenant")));
         m.done();
         return "{\"removed\":" + std::to_string(t.clear()) + "}";
     }},
    {"create_payload_index", false,
     [](Collection& c, Members& m) {
         const std::string field = m.need("field").string(m.at("field"));
         m.done();
         c.create_payload_index(field);
         return std::string("{}");
     }},
    {"remove_expired", false,
     [](Collection& c, Members& m) {
         m.done();
         return "{\"removed\":" + std::to_string(c.remove_expired()) + "}";
     }},
    {"maintain", false,
     [](Collection& c, Members& m) {
         std::int64_t budget = 0;
         m.get("budget_ms", budget);
         m.done();
         if (budget < 0) throw std::invalid_argument("maintain.budget_ms: must not be negative");
         const MaintenanceReport r = c.maintain(std::chrono::milliseconds(budget));
         return "{\"elapsed_us\":" + std::to_string(r.elapsed.count()) + ",\"upkept\":" + (r.upkept ? "true" : "false") + ",\"rebuilt\":" + (r.rebuilt ? "true" : "false") + ",\"checkpointed\":" + (r.checkpointed ? "true" : "false") +
                ",\"budget_exhausted\":" + (r.budget_exhausted ? "true" : "false") + ",\"notes\":" + quoted_list(r.notes) + "}";
     }},
    {"rebuild", false,
     [](Collection& c, Members& m) {
         RebuildOptions o;
         m.get("retrain", o.retrain);
         m.done();
         const RebuildStats s = c.rebuild(o);
         return "{\"kept\":" + std::to_string(s.kept) + ",\"reclaimed\":" + std::to_string(s.reclaimed) + "}";
     }},
    {"checkpoint", false,
     [](Collection& c, Members& m) {
         m.done();
         return "{\"lsn\":" + std::to_string(c.checkpoint()) + "}";
     }},
};

/// What HnswIndex and FlatIndex have in common.
template <class Index>
std::optional<std::string> common_call(Index& x, std::string_view op, Members& m) {
    const auto where = [&] { return filter(m.need("filter")); };
    if (op == "remove_where") {
        const Filter f = where();
        m.done();
        return "{\"removed\":" + std::to_string(x.remove_where(f)) + "}";
    }
    if (op == "count_where") {
        const Filter f = where();
        m.done();
        return "{\"count\":" + std::to_string(x.count_where(f)) + "}";
    }
    if (op == "set_metadata_where") {
        const Filter f = where();
        const Metadata changes = metadata(m.need("metadata"), x.schema());
        m.done();
        return "{\"changed\":" + std::to_string(x.set_metadata_where(f, changes)) + "}";
    }
    if (op == "facets") {
        const std::vector<FacetRequest> requests = facet_requests(m.need("fields"));
        std::optional<Filter> f;
        if (const Value* v = m.take("filter")) f = filter(*v);
        m.done();
        return text_of(x.facets(requests, f));
    }
    if (op == "scan") {
        ScanOptions s;
        if (const Value* f = m.take("filter")) s.filter = filter(*f);
        m.get("limit", s.limit);
        if (const Value* a = m.take("after")) s.after = a->whole(m.at("after"));
        m.get("with_vectors", s.with_vectors);
        m.get("with_metadata", s.with_metadata);
        m.done();
        const Page p = x.scan(s);
        std::string out = "{\"records\":[";
        for (std::size_t i = 0; i < p.records.size(); ++i) {
            out += (i ? ",{\"id\":" : "{\"id\":") + std::to_string(p.records[i].id);
            if (s.with_vectors) out += ",\"vector\":" + json::text_of(p.records[i].vector);
            if (s.with_metadata) out += ",\"metadata\":" + json::text_of(p.records[i].metadata);
            out += "}";
        }
        return out + "],\"next\":" + or_null(p.next) + "}";
    }
    if (op == "create_payload_index") {
        const std::string field = m.need("field").string(m.at("field"));
        m.done();
        x.create_payload_index(field);
        return "{}";
    }
    if (op == "train_codec") return m.done(), x.train_codec(), "{}";
    if (op == "rebuild") {
        RebuildOptions o;
        m.get("retrain", o.retrain);
        m.done();
        const RebuildStats s = x.rebuild(o);
        return "{\"kept\":" + std::to_string(s.kept) + ",\"reclaimed\":" + std::to_string(s.reclaimed) + "}";
    }
    if (op == "health") {
        HealthOptions o;
        m.get("recall_sample", o.recall_sample);
        m.get("retrain_sample", o.retrain_sample);
        m.done();
        return text_of(x.health(o));
    }
    if (op == "checkpoint") return m.done(), "{\"lsn\":" + std::to_string(x.checkpoint()) + "}";
    return std::nullopt;
}

template <class Index>
std::string common_info(const Index& x) {
    return "\"vectors\":" + std::to_string(x.size()) + ",\"dim\":" + std::to_string(x.dim()) + ",\"metric\":\"" + metric_name(x.metric()) + "\",\"durable\":" + (x.durable() ? "true" : "false") + ",\"codec_trained\":" + (x.codec_trained() ? "true" : "false") +
           ",\"schema\":" + text_of(x.schema()) + ",\"payload_indexes\":" + quoted_list(x.payload_indexes());
}

}  // namespace

Metric metric(const Value& v, std::string_view what) {
    const std::string& s = v.string(what);
    for (const auto& [name, m] : std::initializer_list<std::pair<const char*, Metric>>{
             {"cosine", Metric::Cosine}, {"l2", Metric::L2}, {"ip", Metric::InnerProduct}, {"inner_product", Metric::InnerProduct}, {"l1", Metric::L1}, {"hamming", Metric::Hamming}})
        if (s == name) return m;
    throw std::invalid_argument(std::string(what) + ": " + quote(s) + " is not one of cosine, l2, ip, l1, hamming");
}

const char* codec_name(CodecKind codec) {
    switch (codec) {
        case CodecKind::None: return "none";
        case CodecKind::SQ8: return "sq8";
        case CodecKind::Binary: return "binary";
        case CodecKind::PQ: return "pq";
        case CodecKind::F16: return "float16";
        case CodecKind::BF16: return "bfloat16";
        case CodecKind::RaBitQ2: return "rabitq2";
        case CodecKind::RaBitQ4: return "rabitq4";
        case CodecKind::PQ4: return "pq4";
        default: return "rabitq";
    }
}

HnswParams hnsw_params(const Value& v) { return graph(v, "hnsw"); }
Given document(const Value& v, const std::string& what, const Schema& schema) { return read_document(v, what, schema); }

IndexSettings index_settings(const Value& v, bool flat) {
    IndexSettings s;
    Members m(v, "options");
    if (const Value* x = m.take("schema")) s.schema = schema_of(*x);
    if (const Value* x = m.take("durability")) s.durability = durability(*x);
    if (const Value* x = m.take("quantization")) s.quantization = s.hnsw.quantization = quantization(*x, m.at("quantization"));
    if (flat) {
        if (const Value* x = m.take("ivf")) {
            Members i(*x, m.at("ivf"));
            i.get("lists", s.ivf.lists);
            i.get("probes", s.ivf.probes);
            i.get("train_after", s.ivf.train_after);
            i.done();
        }
    } else {
        m.get("M", s.hnsw.M);
        m.get("ef_construction", s.hnsw.ef_construction);
        m.get("seed", s.hnsw.seed);
        m.get("repair_on_remove", s.hnsw.repair_on_remove);
        m.get("colocate_links", s.hnsw.colocate_links);
    }
    m.done();
    return s;
}

CollectionOptions collection_options(const Value& v) {
    Members m(v, "options");
    std::size_t dim = 0, expected = 100000;
    m.get("dim", dim);
    m.get("expected_size", expected);
    Preset preset = Preset::Balanced;
    m.choose("preset", preset, {{"balanced", Preset::Balanced}, {"high_recall", Preset::HighRecall}, {"low_memory", Preset::LowMemory}});
    CollectionOptions o = CollectionOptions::preset(dim, preset, expected);
    if (const Value* x = m.take("metric")) o.metric = metric(*x, m.at("metric"));
    if (const Value* x = m.take("hnsw")) {  // on top of the preset
        const HnswParams p = graph(*x, m.at("hnsw"));
        if (x->find("M")) o.hnsw.M = p.M;
        if (x->find("ef_construction")) o.hnsw.ef_construction = p.ef_construction;
        if (x->find("quantization")) o.hnsw.quantization = p.quantization;
        o.hnsw.seed = p.seed;
        o.hnsw.repair_on_remove = p.repair_on_remove;
        o.hnsw.colocate_links = p.colocate_links;
    }
    if (const Value* x = m.take("schema")) o.schema = schema_of(*x);
    m.get("text", o.text);
    m.get("sparse", o.sparse);
    m.get("store_text", o.store_text);
    m.get("ef", o.ef);
    m.get("string_ids", o.string_ids);
    m.get("tenant_field", o.tenant_field);
    if (const Value* x = m.take("bm25")) {
        Members b(*x, m.at("bm25"));
        b.get("k1", o.bm25.k1);
        b.get("b", o.bm25.b);
        b.get("avg_doc_length", o.bm25.avg_doc_length);
        b.get("unicode", o.bm25.unicode);
        b.get("stop_words", o.bm25.stop_words);
        b.get("stem", o.bm25.stem);
        b.done();
    }
    if (const Value* x = m.take("ttl")) {
        Members t(*x, m.at("ttl"));
        o.ttl.enabled = true;
        t.get("enabled", o.ttl.enabled);
        t.get("default_ms", o.ttl.default_ms);
        t.done();
    }
    if (const Value* x = m.take("vectors")) {
        if (!x->is_array()) throw std::invalid_argument("options.vectors: expected an array");
        for (std::size_t i = 0; i < x->size(); ++i) {
            const Value field = (*x)[i];
            Members f(field, "options.vectors[" + std::to_string(i) + "]");
            VectorField w;
            w.name = f.need("name").string(f.at("name"));
            f.get("dim", w.dim);
            if (const Value* y = f.take("metric")) w.metric = metric(*y, f.at("metric"));
            f.get("multi", w.multi);
            if (const Value* y = f.take("hnsw")) w.hnsw = graph(*y, f.at("hnsw"));
            f.done();
            o.vectors.push_back(std::move(w));
        }
    }
    if (const Value* x = m.take("durability")) o.durability = durability(*x);
    m.choose("maintenance", o.maintenance.mode, {{"background", Maintenance::Background}, {"manual", Maintenance::Manual}});
    m.done();
    return o;
}

Filter filter(const Value& v) {
    std::vector<Filter> parts;
    const auto both = [](const Filter& a, const Filter& b) { return a && b; };
    const auto either = [](const Filter& a, const Filter& b) { return a || b; };
    for (const auto& [name, x] : v.object("filter")) {
        if (name == "$and" || name == "$or") {
            if (!x.is_array() || x.size() == 0) throw std::invalid_argument("filter." + name + ": expected an array of one or more filters");
            std::vector<Filter> each;
            for (std::size_t i = 0; i < x.size(); ++i) each.push_back(filter(x[i]));
            parts.push_back(name == "$and" ? joined(each, 0, each.size(), both) : joined(each, 0, each.size(), either));
        } else if (name == "$not") {
            parts.push_back(!filter(x));
        } else if (name == "$geo_radius") {
            Members g(x, "filter.$geo_radius");
            const std::string lat = g.need("lat_field").string(g.at("lat_field")), lon = g.need("lon_field").string(g.at("lon_field"));
            parts.push_back(Filter::geo_radius(lat, lon, g.need("lat").number(g.at("lat")), g.need("lon").number(g.at("lon")), g.need("meters").number(g.at("meters"))));
            g.done();
        } else if (name == "$geo_box") {
            Members g(x, "filter.$geo_box");
            const std::string lat = g.need("lat_field").string(g.at("lat_field")), lon = g.need("lon_field").string(g.at("lon_field"));
            parts.push_back(Filter::geo_box(lat, lon, g.need("south").number(g.at("south")), g.need("west").number(g.at("west")), g.need("north").number(g.at("north")), g.need("east").number(g.at("east"))));
            g.done();
        } else if (!name.empty() && name[0] == '$') {
            throw std::invalid_argument("filter: unknown operator " + quote(name) + "; expected $and, $or, $not, $geo_radius or $geo_box here");
        } else if (x.is_array()) {
            parts.push_back(one_of(name, x, "filter." + name));
        } else if (x.is_object() && !date_of(x)) {
            const auto& ops = x.object("filter");
            if (ops.empty()) throw std::invalid_argument("filter." + name + ": no condition given");
            for (const auto& [op, y] : ops) parts.push_back(condition(name, op, y));
        } else {
            parts.push_back(Filter::eq(name, scalar(x, "filter." + name)));
        }
    }
    return parts.empty() ? Filter::all() : joined(parts, 0, parts.size(), both);
}

Metadata metadata(const Value& v, const Schema& schema) {
    Metadata out;
    for (const auto& [name, x] : v.object("metadata")) {
        const std::string what = "metadata." + name;
        if (x.is_null()) {
            out.unset(name);
            continue;
        }
        if (x.is_array()) {
            out.set_tags(name, strings(x, what));
            continue;
        }
        vecdb::Value value = scalar(x, what);
        const auto f = std::find_if(schema.fields().begin(), schema.fields().end(), [&, &name = name](const FieldSpec& s) { return s.name == name; });
        if (f != schema.fields().end()) {
            if (f->type == FieldType::Float && value.type == FieldType::Int) value = vecdb::Value::of_float(double(value.i));
            else if (f->type == FieldType::Int && value.type == FieldType::Float && value.f == std::floor(value.f)) value = vecdb::Value::of_int(x.integer(what));
        }
        out.set(name, std::move(value));
    }
    return out;
}

std::string text_of(const Metadata& m) {
    std::string out = "{";
    for (const auto& [name, v] : m.fields()) {
        if (out.size() > 1) out += ',';
        append_quoted(out, name);
        out += ':';
        if (v) out += text_of(*v);
        else out += "null";
    }
    return out + "}";
}

std::string text_of(const std::vector<float>& v) {
    std::string out = "[";
    out.reserve(v.size() * 12);
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) out += ',';
        out += number(v[i]);
    }
    return out + "]";
}

SearchOptions search_options(const Value& v) {
    SearchOptions o;
    Members m(v, "options");
    if (const Value* f = m.take("filter")) o.filter = filter(*f);
    m.choose("strategy", o.strategy, {{"auto", Strategy::Auto}, {"exact", Strategy::ForceExact}, {"graph", Strategy::ForceGraph}, {"acorn", Strategy::ForceAcorn}});
    m.get("target_recall", o.target_recall);
    m.get("probes", o.probes);
    m.get("diversity", o.diversity);
    if (const Value* x = m.take("modifiers")) o.modifiers = modifiers(*x);
    o.deadline = deadline(m);
    m.done();
    return o;
}

std::string call(Collection& c, std::string_view operation, const Value& arguments) {
    for (const Entry& e : kOperations)
        if (operation == e.name) {
            Members m(arguments, e.name);
            return e.run(c, m);
        }
    throw std::invalid_argument("unknown operation " + quote(operation));
}

std::vector<std::string_view> operations() {
    std::vector<std::string_view> out;
    for (const Entry& e : kOperations) out.push_back(e.name);
    return out;
}

bool reads_only(std::string_view operation) {
    for (const Entry& e : kOperations)
        if (operation == e.name) return e.reads;
    return false;
}

std::string call(HnswIndex& x, std::string_view op, const Value& arguments) {
    Members m(arguments, std::string(op));
    if (auto done = common_call(x, op, m)) return *done;
    if (op == "info") {
        m.done();
        const HnswParams& p = x.params();
        return "{\"kind\":\"hnsw\"," + common_info(x) + ",\"M\":" + std::to_string(p.M) + ",\"ef_construction\":" + std::to_string(p.ef_construction) + ",\"codec\":\"" + codec_name(p.quantization.codec) + "\"}";
    }
    if (op == "compact" || op == "reorder") {
        m.done();
        CompactStats s;
        if (op == "compact") s = x.compact();
        else s = x.reorder();
        return "{\"kept\":" + std::to_string(s.kept) + ",\"reclaimed\":" + std::to_string(s.reclaimed) + "}";
    }
    if (op == "upkeep") {
        UpkeepOptions o;
        m.get("max_nodes", o.max_nodes);
        m.done();
        const UpkeepStats s = x.upkeep(o);
        return "{\"nodes_repaired\":" + std::to_string(s.nodes_repaired) + ",\"reconnected\":" + std::to_string(s.reconnected) + ",\"complete\":" + (s.complete ? "true" : "false") + "}";
    }
    throw std::invalid_argument("unknown operation " + quote(op));
}

std::string call(FlatIndex& x, std::string_view op, const Value& arguments) {
    Members m(arguments, std::string(op));
    if (auto done = common_call(x, op, m)) return *done;
    if (op == "info") {
        m.done();
        return "{\"kind\":\"flat\"," + common_info(x) + ",\"lists_trained\":" + (x.lists_trained() ? "true" : "false") + ",\"codec\":\"" + codec_name(x.quantization().codec) + "\"}";
    }
    if (op == "train_lists") return m.done(), x.train_lists(), "{}";
    throw std::invalid_argument("unknown operation " + quote(op));
}

}  // namespace vecdb::json
