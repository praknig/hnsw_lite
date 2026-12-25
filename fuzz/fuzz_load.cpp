/**
 * @file fuzz_load.cpp
 * @brief libFuzzer harnesses for every loader and parser. Build one per FUZZ_TARGET:
 *   1 HnswIndex, 2 FlatIndex, 3 SparseIndex, 4 Collection, 5 WAL segment, 6 DiskIndex,
 *   7 MultiVectorIndex, 8 JSON operations on a collection, 9 HTTP requests.
 *
 * Each input is loaded; format errors are expected. A load that succeeds must give
 * an object that works: it is searched, saved, loaded again, and saved again, and
 * the two saves must be identical (a loader accepting inconsistent content fails
 * here, not only one that crashes). JSON (8) is an operation's name on the first line and
 * its arguments after it: whatever it does, its answer must be JSON. HTTP (9): the same
 * bytes in one piece and one at a time must give the same requests and the same refusal.
 */
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

#include "collection.h"
#include "disk_index.h"
#include "flat_index.h"
#include "hnsw_index.h"
#include "http.h"
#include "json.h"
#include "json_api.h"
#include "multivector.h"
#include "serialize.h"
#include "sparse.h"
#include "wal.h"

using namespace vecdb;

namespace {

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "FUZZ FINDING: %s\n", what);
    std::abort();
}

template <class Index>
std::string bytes_of(const Index& x) {
    std::ostringstream out;
    x.save(out);
    return std::move(out).str();
}

template <class Load>
void round_trip(const std::string& first, Load&& load) {
    std::istringstream in(first);
    auto again = load(in);
    if (bytes_of(*again) != first) fail("saving a loaded object, loading it, and saving again gave different bytes");
}

[[maybe_unused]] std::string temp_file(const char* ext) {
    return (std::filesystem::temp_directory_path() / ("fuzz_" + std::to_string(::getpid()) + ext)).string();
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const unsigned char* data, unsigned long size) {
    const std::string input(reinterpret_cast<const char*>(data), size);
    try {
#if FUZZ_TARGET == 1
        std::istringstream in(input);
        auto h = HnswIndex::load(in);
        if (h->size() > 0) {
            std::vector<float> q(h->dim(), 0.5f);
            (void)h->search(q, 5, 32);
            SearchOptions o;
            o.filter = Filter::exists("a");
            (void)h->search(q, 5, 32, o);
            HealthOptions ho;
            ho.recall_sample = 3;
            ho.codec_sample = 20;
            (void)h->health(ho);
        }
        round_trip(bytes_of(*h), [](std::istream& s) { return HnswIndex::load(s); });
#elif FUZZ_TARGET == 2
        std::istringstream in(input);
        auto f = FlatIndex::load(in);
        if (f->size() > 0) {
            std::vector<float> q(f->dim(), 0.5f);
            (void)f->search(q, 5);
            HealthOptions ho;
            ho.recall_sample = 3;
            ho.codec_sample = 20;
            (void)f->health(ho);
        }
        round_trip(bytes_of(*f), [](std::istream& s) { return FlatIndex::load(s); });
#elif FUZZ_TARGET == 3
        std::istringstream in(input);
        auto s = SparseIndex::load(in);
        (void)s->search({{1, 2, 3}, {1.0f, 1.0f, 1.0f}}, 5);
        (void)s->records();
        round_trip(bytes_of(*s), [](std::istream& x) { return SparseIndex::load(x); });
#elif FUZZ_TARGET == 4
        std::istringstream in(input);
        auto c = Collection::load(in);
        CollectionQuery q;
        if (c->options().dim > 0) q.vector.assign(c->options().dim, 0.5f);
        if (c->options().text) q.text = "a b c";
        if (c->options().sparse) q.sparse = {{1}, {1.0f}};
        for (const VectorField& f : c->options().vectors) q.vectors[f.name].assign(f.multi ? 2 * f.dim : f.dim, 0.5f);
        CollectionSearchOptions o;
        o.all_tenants = !c->options().tenant_field.empty();
        (void)c->search(q, 5, o);
        for (const TenantInfo& t : c->tenants()) (void)c->tenant(t.name).search(q, 5);
        (void)c->scan();
        round_trip(bytes_of(*c), [](std::istream& x) { return Collection::load(x); });
#elif FUZZ_TARGET == 5
        const std::string path = temp_file(".wal");
        { std::ofstream(path, std::ios::binary) << input; }
        try {
            const WalScan scan = wal::read_segment(path);
            if (scan.valid_end > scan.file_size) fail("valid_end beyond the file");
            // Every valid record must decode or be rejected cleanly, and replay must not crash.
            HnswIndex h(4, Metric::L2);
            try {
                (void)h.replay(scan.records);
            } catch (const FormatError&) {
            } catch (const std::invalid_argument&) {
            }
            SparseIndex sparse;  // the sparse index's own records (and every other kind, refused cleanly)
            try {
                (void)sparse.replay(scan.records);
            } catch (const FormatError&) {
            } catch (const std::invalid_argument&) {
            }
        } catch (...) {
            std::filesystem::remove(path);
            throw;
        }
        std::filesystem::remove(path);
#elif FUZZ_TARGET == 6
        const std::string path = temp_file(".disk");
        { std::ofstream(path, std::ios::binary) << input; }
        try {
            auto d = DiskIndex::open(path);
            if (d->size() > 0) {
                std::vector<float> q(d->dim(), 0.5f);
                (void)d->search(q, 5);
                (void)d->scan();
            }
        } catch (...) {
            std::filesystem::remove(path);
            throw;
        }
        std::filesystem::remove(path);
#elif FUZZ_TARGET == 7
        std::istringstream in(input);
        auto m = MultiVectorIndex::load(in);
        if (m->size() > 0) {
            const std::vector<float> q(2 * m->dim(), 0.5f);
            (void)m->search(q, 5);
            for (const std::uint64_t id : m->ids())
                if (!m->get(id)) fail("a listed document that is not there");
        }
        round_trip(bytes_of(*m), [](std::istream& s) { return MultiVectorIndex::load(s); });
#elif FUZZ_TARGET == 8
        const std::size_t line = input.find('\n');
        if (line == std::string::npos) return 0;
        const std::string name = input.substr(0, line);
        const json::Value arguments = json::Value::parse(std::string_view(input).substr(line + 1));
        if (name == "options") {
            const CollectionOptions o = json::collection_options(arguments);
            if (o.dim <= 64 && o.vectors.size() <= 4) (void)Collection(o);
            return 0;
        }
        static const json::Value start = json::Value::parse(
            R"({"documents": [{"key": "a", "vector": [1, 0], "text": "red shoes", "sparse": {"indices": [1], "values": [1]}, "vectors": {"t": [[1, 0], [0, 1]]}, "metadata": {"n": 1, "l": "en"}},
                              {"key": "b", "vector": [0, 1], "text": "blue hat", "metadata": {"n": 2, "tags": ["x"]}}]})");
        CollectionOptions o;
        o.dim = 2;
        o.sparse = o.string_ids = true;
        o.vectors = {{"t", 2, Metric::Cosine, true, {}}};
        o.ttl.enabled = true;
        Collection c(o);
        (void)json::call(c, "upsert", start);
        const std::string answer = json::call(c, name, arguments);
        try {
            (void)json::Value::parse(answer);
        } catch (const std::invalid_argument&) {
            fail("an answer that is not JSON");
        }
#elif FUZZ_TARGET == 9
        const auto read = [&](bool at_once) {
            http::Parser p(http::Parser::Limits{1024, 4096});
            std::string seen;
            const auto take = [&] {
                http::Parser::State s;
                while ((s = p.advance()) == http::Parser::State::Ready) {
                    const http::Request r = p.take();
                    seen += r.method + " " + r.target + (r.keep_alive ? " keep" : " close");
                    for (const std::string& part : r.path) seen += "/" + std::to_string(part.size()) + part;
                    for (const auto& [k, v] : r.query) seen += "?" + k + "=" + v;
                    for (const auto& [k, v] : r.headers) seen += "\n" + k + ": " + v;
                    seen += "\n\n" + r.body;
                    if (r.body.size() > 4096) fail("a body above the limit");
                }
                return s;
            };
            http::Parser::State s = http::Parser::State::More;
            if (at_once) {
                p.append(input.data(), input.size());
                s = take();
            } else {
                for (std::size_t i = 0; i < input.size() && s != http::Parser::State::Failed; ++i) {
                    p.append(input.data() + i, 1);
                    s = take();
                }
            }
            if (s == http::Parser::State::Failed) seen += " refused " + std::to_string(p.status());
            return seen;
        };
        if (read(true) != read(false)) fail("the same bytes read differently in pieces");
#else
#error "define FUZZ_TARGET"
#endif
    } catch (const FormatError&) {
    } catch (const std::logic_error&) {  // invalid arguments, and operations a collection does not have
    } catch (const std::runtime_error&) {
    }
    return 0;
}
