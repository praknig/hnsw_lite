// hnsw-lite compact and hnsw-lite convert: rebuilding files, and making them from vectors
// files, JSON Lines and each other.

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <functional>
#include <numeric>
#include <optional>
#include <set>

#include "cli.h"
#include "index_format.h"
#include "json_api.h"
#include "serialize.h"
#include "vector_files.h"

namespace fs = std::filesystem;
using namespace vecdb;

namespace cli {

namespace {

std::uint64_t bytes_at(const std::string& path) {
    if (!fs::is_directory(path)) return fs::file_size(path);
    std::uint64_t n = 0;
    for (const auto& e : fs::directory_iterator(path))
        if (e.is_regular_file()) n += e.file_size();
    return n;
}

/// Writes it as it is; `mapped` for the format open_mmap() uses in place.
void save(const Loaded& l, const std::string& path, bool mapped) {
    if (mapped && !l.hnsw && !l.flat) throw Usage("--mapped is for hnsw and flat indexes");
    if (l.hnsw) mapped ? l.hnsw->save_mapped(path) : l.hnsw->save(path);
    if (l.flat) mapped ? l.flat->save_mapped(path) : l.flat->save(path);
    if (l.sparse) l.sparse->save(path);
    if (l.multi) l.multi->save(path);
    if (l.collection) l.collection->save(path);
}

// ---------------------------------------------------------------- convert

/// What is to be made, from the command line.
struct Target {
    std::string to;                      // --to, or decided from the input
    std::optional<std::string> metric;   // --metric
    std::string options;                 // --options
    std::string output;
    std::size_t threads = 0;
    bool mapped = false, durable = false;
};

/// Rows on their way into an index: vectors with their IDs and metadata.
struct Rows {
    std::size_t dim = 0;
    std::vector<std::uint64_t> ids;
    std::vector<float> values;
    std::vector<Metadata> metadata;  // empty: none has any
    std::optional<Metric> metric;    // of the index they come from
    Schema schema = Schema::dynamic();
    std::vector<std::string> indexed;  // fields with a payload index

    void add(std::uint64_t id, const std::vector<float>& v, Metadata m) {
        if (ids.empty()) dim = v.size();
        if (v.size() != dim) throw std::runtime_error("vector " + std::to_string(id) + " has " + std::to_string(v.size()) + " values, the first has " + std::to_string(dim));
        ids.push_back(id);
        values.insert(values.end(), v.begin(), v.end());
        if (!m.empty() && metadata.empty()) metadata.resize(ids.size() - 1);
        if (!m.empty() || !metadata.empty()) metadata.push_back(std::move(m));
    }
};

Metric metric_of(const Target& t, const Rows& rows) {
    if (t.metric) return json::metric(json::Value::parse(json::quote(*t.metric)), "--metric");
    if (!rows.metric) throw Usage("--metric is needed: vectors alone do not say how their distances are measured");
    return *rows.metric;
}

/// `options` with a member put first, unless it is there already.
std::string with_member(const std::string& options, const std::string& name, const std::string& value) {
    const json::Value v = options.empty() ? json::Value::parse("{}") : json::Value::parse(options);
    if (v.find(name)) return options;
    const std::string rest = v.object("--options").empty() ? "}" : "," + options.substr(options.find('{') + 1);
    return "{" + json::quote(name) + ":" + value + rest;
}

template <class Index>
void fill(Index& x, const Rows& rows, std::size_t threads) {
    if (rows.ids.empty()) return;
    if (rows.metadata.empty()) x.add_batch(rows.ids, rows.values, threads);
    else x.add_batch(rows.ids, rows.values, rows.metadata, threads);
    for (const std::string& f : rows.indexed) x.create_payload_index(f);
}

void write_index(const Rows& rows, const Target& t) {
    const Metric metric = metric_of(t, rows);
    if (rows.dim == 0) throw std::runtime_error("nothing to convert: no vectors, so no dimension");
    if (t.to == "disk") {
        if (!t.options.empty()) throw Usage("--options does not apply to disk indexes");
        DiskIndex::build(t.output, rows.ids, rows.values, rows.dim, metric, {}, rows.metadata, rows.schema);
        return;
    }
    json::IndexSettings s = json::index_settings(t.options.empty() ? json::Value() : json::Value::parse(t.options), t.to == "flat");
    if (s.schema.fields().empty()) s.schema = rows.schema;
    const auto write = [&](auto& x) {
        fill(x, rows, t.threads);
        if (t.durable) (void)x.checkpoint();
        else t.mapped ? x.save_mapped(t.output) : x.save(t.output);
    };
    if (t.to == "flat") {
        const auto x = t.durable ? FlatIndex::open_durable(t.output, rows.dim, metric, s.schema, s.quantization, s.ivf, s.durability) : std::make_unique<FlatIndex>(rows.dim, metric, s.schema, s.quantization, s.ivf);
        write(*x);
    } else {
        const auto x = t.durable ? HnswIndex::open_durable(t.output, rows.dim, metric, s.hnsw, s.schema, s.durability) : std::make_unique<HnswIndex>(rows.dim, metric, s.hnsw, s.schema);
        write(*x);
    }
}

/// Documents into a collection of the settings given; `each` hands them over one by one.
/// `dim`: of their vectors, if the settings do not say.
void write_collection(const Target& t, std::size_t dim, std::optional<Metric> metric, const std::function<void(Collection&)>& each) {
    std::string options = with_member(t.options, "dim", std::to_string(dim));
    if (t.metric) options = with_member(options, "metric", json::quote(*t.metric));
    else if (metric && dim) options = with_member(options, "metric", json::quote(*metric == Metric::InnerProduct ? "ip" : metric_name(*metric)));
    CollectionOptions o = json::collection_options(json::Value::parse(options));
    if (o.dim != 0 && !json::Value::parse(options).find("metric")) throw Usage("--metric is needed: vectors alone do not say how their distances are measured");
    o.maintenance.mode = Maintenance::Manual;
    const auto c = t.durable ? Collection::open(t.output, o) : std::make_unique<Collection>(o);
    each(*c);
    if (t.durable) (void)c->checkpoint();
    else c->save(t.output);
}

void put(Collection& c, const std::optional<std::string>& key, std::uint64_t id, const Document& d) { key ? c.add(*key, d) : c.add(id, d); }

/// Calls `f` with every line's value and its place, for messages.
void each_line(const std::string& path, std::size_t limit, const std::function<void(const json::Value&, const std::string&)>& f) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::string line;
    std::size_t n = 0, done = 0;
    while ((limit == 0 || done < limit) && std::getline(in, line)) {
        ++n;
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        const std::string where = "line " + std::to_string(n);
        json::Value v;
        try {
            v = json::Value::parse(line);
        } catch (const std::invalid_argument& e) {
            throw std::runtime_error(where + ": " + e.what());
        }
        try {
            f(v, where);
        } catch (const std::invalid_argument& e) {
            throw std::runtime_error(std::string(e.what()).rfind(where, 0) == 0 ? e.what() : where + ": " + e.what());
        }
        ++done;
    }
    if (in.bad()) throw std::runtime_error("reading " + path + " failed");
}

std::size_t from_json_lines(const std::string& input, const Target& t, std::size_t limit) {
    std::size_t n = 0;
    if (t.to == "collection") {
        // The first vector says of which length they are, unless the settings do.
        std::size_t dim = 0;
        each_line(input, limit, [&](const json::Value& v, const std::string&) {
            const json::Value* x = v.find("vector");
            if (dim == 0 && x && x->is_array()) dim = x->size();
        });
        write_collection(t, dim, std::nullopt, [&](Collection& c) {
            each_line(input, limit, [&](const json::Value& v, const std::string& where) {
                const json::Given g = json::document(v, where, c.schema());
                put(c, g.name.key, g.name.id, g.document);
                ++n;
            });
        });
        return n;
    }
    const Schema schema = t.to == "multivector" ? Schema::dynamic() : json::index_settings(t.options.empty() ? json::Value() : json::Value::parse(t.options), t.to == "flat").schema;
    if (t.to == "multivector") {
        // {"id": 1, "vectors": [[...], [...]]}
        std::unique_ptr<MultiVectorIndex> x;
        each_line(input, limit, [&](const json::Value& v, const std::string& where) {
            const json::Value *id = v.find("id"), *rows = v.find("vectors");
            if (!id || !rows || !rows->is_array() || rows->size() == 0) throw std::invalid_argument("expected an object with id and vectors, an array of one or more");
            for (const auto& [name, m] : v.object(where))
                if (name != "id" && name != "vectors" && !(name == "metadata" && m.is_object() && m.object("").empty())) throw std::invalid_argument("a multivector index holds only id and vectors, not " + json::quote(name));
            std::vector<float> all;
            std::size_t dim = 0;
            for (std::size_t i = 0; i < rows->size(); ++i) {
                const std::vector<float> one = (*rows)[i].floats("vectors");
                if (i == 0) dim = one.size();
                if (one.size() != dim) throw std::invalid_argument("vectors of different lengths");
                all.insert(all.end(), one.begin(), one.end());
            }
            if (!x) x = std::make_unique<MultiVectorIndex>(dim, metric_of(t, {}), json::hnsw_params(t.options.empty() ? json::Value() : json::Value::parse(t.options)));
            if (dim != x->dim()) throw std::invalid_argument("vectors of " + std::to_string(dim) + " values, the first has " + std::to_string(x->dim()));
            x->add(id->whole("id"), all);
            ++n;
        });
        if (!x) throw std::runtime_error("nothing to convert: no vectors, so no dimension");
        x->save(t.output);
        return n;
    }
    const auto sparse = t.to == "sparse" ? std::make_unique<SparseIndex>(schema) : nullptr;
    Rows rows;
    each_line(input, limit, [&](const json::Value& v, const std::string& where) {
        json::Given g = json::document(v, where, schema);
        const Document& d = g.document;
        if (g.name.key || !d.text.empty() || !d.vectors.empty() || d.expires_at || (sparse ? !d.vector.empty() || d.sparse.empty() : !d.sparse.empty() || d.vector.empty()))
            throw std::invalid_argument(std::string("an index holds only id, ") + (sparse ? "sparse" : "vector") + " and metadata: use --to collection for more");
        if (sparse) sparse->add(g.name.id, d.sparse, d.metadata);
        else rows.add(g.name.id, d.vector, std::move(g.document.metadata));
        ++n;
    });
    if (sparse) sparse->save(t.output);
    else write_index(rows, t);
    return n;
}

/// The IDs in a text file, one per line.
std::vector<std::uint64_t> read_ids(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::vector<std::uint64_t> out;
    for (std::string line; std::getline(in, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (line.size() > 20 || line.find_first_not_of("0123456789") != std::string::npos) throw std::runtime_error(path + ": not an ID: " + line.substr(0, 40));
        try {
            out.push_back(json::Value::parse(line).whole(path));
        } catch (const std::invalid_argument&) {
            throw std::runtime_error(path + ": not an ID: " + line);
        }
    }
    return out;
}

/// Every record of an index, or every document with a vector of a collection.
Rows rows_of(const Loaded& l, std::size_t limit, std::size_t& left_out) {
    Rows rows;
    const auto pages = [&](const auto& x) {
        rows.dim = x.dim();
        rows.metric = x.metric();
        rows.schema = x.schema();
        rows.indexed = x.payload_indexes();
        ScanOptions o;
        o.limit = limit ? limit : 10000;
        while (true) {
            Page page = x.scan(o);
            for (Record& r : page.records) rows.add(r.id, r.vector, std::move(r.metadata));
            if (!page.next || limit) return;
            o.after = page.next;
        }
    };
    if (l.hnsw) pages(*l.hnsw);
    else if (l.flat) pages(*l.flat);
    else if (l.collection && l.collection->options().dim != 0) {
        const CollectionOptions opts = l.collection->options();
        rows.dim = opts.dim;
        rows.metric = opts.metric;
        CollectionScanOptions o;
        o.limit = 10000;
        o.with_text = false;
        while (true) {
            const CollectionPage page = l.collection->scan(o);
            for (const DocumentRecord& d : page.documents) {
                if (limit && rows.ids.size() == limit) return rows;
                if (d.vector) rows.add(d.id, *d.vector, d.metadata);
                else ++left_out;
            }
            if (!page.next) break;
            o.after = page.next;
        }
    } else {
        throw std::runtime_error(std::string("a ") + stored_kind_name(l.info.kind) + (l.collection ? " without vectors" : "") + " cannot be converted to that: it has no vectors, one for each ID");
    }
    return rows;
}

}  // namespace

void refuse_over(const std::string& input, const std::string& output, const char* why) {
    std::error_code ignored;
    const fs::path in = fs::weakly_canonical(input, ignored), out = fs::weakly_canonical(output, ignored);
    bool over = in == out || fs::equivalent(input, output, ignored);  // (the second: other names of one file)
    if (fs::is_directory(input, ignored))
        for (fs::path p = out; !over && p != p.parent_path(); p = p.parent_path()) over = p == in;
    if (over) throw Usage(why);
}

void write_text(const std::string& path, const std::function<void(std::ostream&)>& write) {
    std::error_code ignored;
    const fs::file_status there = fs::status(path, ignored);
    if (!fs::exists(there) || fs::is_regular_file(there) || fs::is_directory(there)) return format::save_to_file(path, write);
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    write(out);
    out.flush();
    if (!out) throw std::runtime_error("writing " + path + " failed");
}

int cmd_convert(const std::vector<std::string>& args) {
    std::vector<std::string> paths;
    Target t;
    std::string ids_file;
    std::size_t limit = 0;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const auto next = [&]() -> const std::string& { return value_after(args, i); };
        if (a == "--to") t.to = next();
        else if (a == "--metric") t.metric = next();
        else if (a == "--options") t.options = next();
        else if (a == "--ids") ids_file = next();
        else if (a == "--limit") limit = count_arg(a, next());
        else if (a == "--threads") t.threads = count_arg(a, next());
        else if (a == "--mapped") t.mapped = true;
        else if (a == "--durable") t.durable = true;
        else if (a.rfind("--", 0) == 0) throw Usage("unknown option for convert: " + a);
        else paths.push_back(a);
    }
    if (paths.size() != 2) throw Usage("convert needs an INPUT and an OUTPUT");
    const std::string& input = paths[0];
    t.output = paths[1];
    static const std::set<std::string> kinds{"hnsw", "flat", "disk", "sparse", "multivector", "collection"};
    if (!t.to.empty() && !kinds.count(t.to)) throw Usage("--to must be hnsw, flat, disk, sparse, multivector or collection");
    if (!fs::exists(input)) throw std::runtime_error(input + ": no such file or directory");
    refuse_over(input, t.output, "INPUT and OUTPUT are the same, or OUTPUT is inside INPUT");
    if (!ids_file.empty()) {
        refuse_over(input, ids_file, "the file of --ids is INPUT, or inside it");
        refuse_over(ids_file, t.output, "the file of --ids is OUTPUT");
    }
    if (t.durable && fs::exists(t.output) && !(fs::is_directory(t.output) && fs::is_empty(t.output))) throw std::runtime_error(t.output + " exists already: --durable makes a new directory");
    try {
        if (t.metric) (void)metric_of(t, {});
        if (!t.options.empty()) (void)json::Value::parse(t.options).object("--options");
    } catch (const std::invalid_argument& e) {
        throw Usage(e.what());
    }

    const std::string from = format::extension(input), into = format::extension(t.output);
    const bool to_vectors = into == ".fvecs" || into == ".fbin", to_text = into == ".jsonl" || into == ".csv";
    if (into == ".bvecs" || into == ".ivecs") throw Usage("OUTPUT can be .fvecs or .fbin, not " + into);
    if ((to_vectors || to_text) && (!t.to.empty() || t.metric || !t.options.empty() || t.mapped || t.durable)) throw Usage("--to, --metric, --options, --mapped and --durable are for making an index, not " + into);
    const auto check_kind = [&](const std::string& fallback) {
        if (to_vectors || to_text) return;
        if (t.to.empty()) t.to = fallback;
        if (t.mapped && t.durable) throw Usage("--mapped and --durable exclude each other");
        if (t.mapped && t.to != "hnsw" && t.to != "flat") throw Usage("--mapped is for hnsw and flat indexes");
        if (t.durable && t.to != "hnsw" && t.to != "flat" && t.to != "collection") throw Usage("--durable is for hnsw and flat indexes and collections");
    };
    std::size_t n = 0;
    const auto finish = [&] {
        std::fprintf(stderr, "converted %s %s to %s\n", with_commas(n).c_str(), t.to == "collection" ? "documents" : "vectors", t.output.c_str());
        return 0;
    };

    if (is_vector_file(input)) {
        check_kind("hnsw");
        if (t.to == "sparse" || t.to == "multivector") throw Usage(t.to + " indexes are made from .jsonl files");
        if (from == ".fbin" && t.to == "disk" && limit == 0) {  // need not fit in memory
            const std::vector<std::uint64_t> ids = ids_file.empty() ? std::vector<std::uint64_t>() : read_ids(ids_file);
            if (!t.options.empty()) throw Usage("--options does not apply to disk indexes");
            DiskIndex::build_from_file(t.output, input, metric_of(t, {}), {}, ids);
            n = DiskIndex::open(t.output)->size();
            return finish();
        }
        VectorRows<float> v = read_vector_file(input, limit);
        Rows rows;
        rows.dim = v.dim;
        n = v.size();
        if (ids_file.empty()) {
            rows.ids.resize(n);
            std::iota(rows.ids.begin(), rows.ids.end(), std::uint64_t(0));
        } else {
            rows.ids = read_ids(ids_file);
            if (limit && rows.ids.size() > n) rows.ids.resize(n);
            if (rows.ids.size() != n) throw std::runtime_error(ids_file + " has " + std::to_string(rows.ids.size()) + " IDs for " + std::to_string(n) + " vectors");
        }
        rows.values = std::move(v.values);
        const auto row = [&](std::size_t i) { return std::vector<float>(rows.values.begin() + std::ptrdiff_t(i * rows.dim), rows.values.begin() + std::ptrdiff_t((i + 1) * rows.dim)); };
        if (to_vectors) into == ".fvecs" ? write_fvecs(t.output, rows.values, rows.dim) : write_vectors_file(t.output, rows.values, rows.dim);
        else if (into == ".csv") throw Usage("vectors files convert to .jsonl, not .csv");
        else if (to_text)
            write_text(t.output, [&](std::ostream& out) {
                for (std::size_t i = 0; i < n; ++i) out << "{\"id\":" << rows.ids[i] << ",\"vector\":" << json::text_of(row(i)) << "}\n";
            });
        else if (t.to == "collection")
            write_collection(t, rows.dim, std::nullopt, [&](Collection& c) {
                for (std::size_t i = 0; i < n; ++i) {
                    Document d;
                    d.vector = row(i);
                    c.add(rows.ids[i], d);
                }
            });
        else write_index(rows, t);
        return finish();
    }

    if (from == ".jsonl" || from == ".ndjson") {
        if (!ids_file.empty()) throw Usage("--ids is for vectors files: JSON Lines have an id of their own");
        if (to_text) throw Usage("INPUT is JSON Lines already");
        if (to_vectors) {
            Rows rows;
            each_line(input, limit, [&](const json::Value& v, const std::string& where) {
                const json::Given g = json::document(v, where, Schema::dynamic());
                if (!g.document.vector.empty()) rows.add(g.name.id, g.document.vector, {});
            });
            n = rows.ids.size();
            if (n == 0) throw std::runtime_error("nothing to convert: no vectors");
            into == ".fvecs" ? write_fvecs(t.output, rows.values, rows.dim) : write_vectors_file(t.output, rows.values, rows.dim);
            return finish();
        }
        check_kind("hnsw");
        n = from_json_lines(input, t, limit);
        return finish();
    }

    const Loaded l = load(input);
    const std::string kind = stored_kind_name(l.info.kind);
    if (l.disk) throw std::runtime_error("a disk index cannot be converted: convert what it was made from");
    if (to_text) {
        if (!ids_file.empty()) throw Usage("--ids is for vectors files");
        write_text(t.output, [&](std::ostream& out) { n = export_all(l, out, into == ".csv", true, limit); });
        return finish();
    }
    check_kind(kind);
    if (!to_vectors && !ids_file.empty()) throw Usage("--ids is for vectors files");
    if (!to_vectors && t.to == kind && !t.metric && t.options.empty() && limit == 0 && !t.durable) {
        save(l, t.output, t.mapped);  // the same thing in another format, or of a directory: nothing is built again
        n = l.size();
        return finish();
    }
    if (l.collection && t.to == "collection") {  // the settings it has, unless others are given
        CollectionOptions o = l.collection->options();
        if (!t.options.empty() || t.metric) throw Usage("a collection converted to a collection keeps its settings: export it to .jsonl and convert that for others");
        o.maintenance.mode = Maintenance::Manual;
        const auto c = t.durable ? Collection::open(t.output, o) : std::make_unique<Collection>(o);
        CollectionScanOptions so;
        so.limit = 10000;
        while (true) {
            const CollectionPage page = l.collection->scan(so);
            for (const DocumentRecord& r : page.documents) {
                if (limit && n == limit) break;
                Document d;
                if (r.vector) d.vector = *r.vector;
                if (r.sparse) d.sparse = *r.sparse;
                d.vectors = r.vectors;
                d.text = r.text;
                d.metadata = r.metadata;
                d.expires_at = r.expires_at;
                put(*c, r.key, r.id, d);
                ++n;
            }
            if (!page.next || (limit && n == limit)) break;
            so.after = page.next;
        }
        for (const std::string& f : l.collection->payload_indexes()) c->create_payload_index(f);
        if (t.durable) (void)c->checkpoint();
        else c->save(t.output);
        return finish();
    }
    std::size_t left_out = 0;
    Rows rows = rows_of(l, limit, left_out);
    n = rows.ids.size();
    if (left_out) std::fprintf(stderr, "hnsw-lite: %s documents without a vector are left out\n", with_commas(left_out).c_str());
    if (l.collection && !to_vectors) std::fprintf(stderr, "hnsw-lite: an index holds the vectors and metadata of a collection's documents, not their text\n");
    if (to_vectors) {
        if (n == 0) throw std::runtime_error("nothing to convert: no vectors");
        into == ".fvecs" ? write_fvecs(t.output, rows.values, rows.dim) : write_vectors_file(t.output, rows.values, rows.dim);
        if (!ids_file.empty())
            write_text(ids_file, [&](std::ostream& out) {
                for (const std::uint64_t id : rows.ids) out << id << '\n';
            });
        else if (rows.ids.back() != n - 1) std::fprintf(stderr, "hnsw-lite: %s holds no IDs, and these are not 0 to %zu: --ids FILE writes them\n", into.c_str(), n - 1);
        return finish();
    }
    if (t.to == "sparse" || t.to == "multivector") throw std::runtime_error("a " + kind + " index cannot be converted to a " + t.to + " one");
    if (t.to == "collection") {
        write_collection(t, rows.dim, rows.metric, [&](Collection& c) {
            for (std::size_t i = 0; i < n; ++i) {
                Document d;
                d.vector.assign(rows.values.begin() + std::ptrdiff_t(i * rows.dim), rows.values.begin() + std::ptrdiff_t((i + 1) * rows.dim));
                if (!rows.metadata.empty()) d.metadata = rows.metadata[i];
                c.add(rows.ids[i], d);
            }
            for (const std::string& f : rows.indexed) c.create_payload_index(f);
        });
        return finish();
    }
    write_index(rows, t);
    return finish();
}

int cmd_compact(const std::vector<std::string>& args) {
    std::vector<std::string> paths;
    bool in_place = false;
    for (const std::string& a : args) {
        if (a == "--in-place") in_place = true;
        else if (a.rfind("--", 0) == 0) throw Usage("unknown option for compact: " + a);
        else paths.push_back(a);
    }
    if (paths.size() != (in_place ? 1u : 2u)) throw Usage("compact needs a PATH, and an OUTPUT or --in-place");
    const std::string &path = paths[0], &output = paths.back();
    if (!fs::exists(path)) throw std::runtime_error(path + ": no such file or directory");
    if (!in_place) refuse_over(path, output, "OUTPUT is PATH, or inside it: use --in-place");
    if (!in_place && fs::is_directory(output)) throw std::runtime_error(output + " is a directory: OUTPUT is a file");
    const std::uint64_t before = bytes_at(path);
    std::size_t kept = 0;
    {
        const Loaded l = load(path, in_place);
        if (l.disk) throw std::runtime_error("a disk index holds nothing removed: there is nothing to compact");
        if (l.hnsw) (void)l.hnsw->rebuild();
        if (l.flat) (void)l.flat->rebuild();
        if (l.sparse) l.sparse->compact();
        if (l.multi) (void)l.multi->rebuild();
        if (l.collection) (void)l.collection->rebuild();
        kept = l.size();
        if (in_place && l.info.durable) {
            if (l.hnsw) (void)l.hnsw->checkpoint();
            if (l.flat) (void)l.flat->checkpoint();
            if (l.sparse) (void)l.sparse->checkpoint();
            if (l.collection) (void)l.collection->checkpoint();
        } else {
            save(l, output, (l.hnsw || l.flat) && l.info.version == persist::kMappedVersion && !l.info.durable);
        }
    }
    std::fprintf(stderr, "compacted %s: %s kept, %s bytes, before %s\n", path.c_str(), with_commas(kept).c_str(), with_commas(bytes_at(output)).c_str(), with_commas(before).c_str());
    return 0;
}

}  // namespace cli
