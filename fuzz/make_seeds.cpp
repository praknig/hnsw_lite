/// Writes one valid file of each kind into fuzz/seeds/<target>/, for the fuzzers to start from.
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

#include "collection.h"
#include "disk_index.h"
#include "flat_index.h"
#include "hnsw_index.h"
#include "multivector.h"
#include "sparse.h"
#include "wal.h"
#include "wal_ops.h"

using namespace vecdb;
namespace fs = std::filesystem;

template <class X>
void write(const std::string& dir, const std::string& name, const X& x) {
    fs::create_directories(dir);
    std::ofstream out(dir + "/" + name, std::ios::binary);
    x.save(out);
}

template <class X>
void write_mapped(const std::string& dir, const std::string& name, const X& x) {
    fs::create_directories(dir);
    x.save_mapped(dir + "/" + name);
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "fuzz/seeds";
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(-1, 1);
    auto vec = [&](std::size_t dim) { std::vector<float> v(dim); for (float& x : v) x = u(rng); return v; };
    HnswIndex h(4, Metric::L2);
    for (std::uint64_t i = 0; i < 30; ++i) h.add(i, vec(4), Metadata().set("a", std::int64_t(i % 3)).set("k", "w").set_tags("t", {"x"}));
    (void)h.remove(3);
    write(root + "/1", "hnsw.idx", h);
    HnswParams q;
    q.quantization.codec = CodecKind::SQ8;
    q.quantization.train_after = 10;
    HnswIndex hq(4, Metric::Cosine, q);
    for (std::uint64_t i = 0; i < 20; ++i) hq.add(i, vec(4));
    write(root + "/1", "hnsw_sq8.idx", hq);
    HnswParams half;  // half precision, codes only: the loader's checks on float16 codes
    half.quantization.codec = CodecKind::F16;
    half.quantization.keep_full_vectors = false;
    half.quantization.rerank = false;
    HnswIndex hh(4, Metric::L2, half);
    for (std::uint64_t i = 0; i < 20; ++i) hh.add(i, vec(4));
    write(root + "/1", "hnsw_f16.idx", hh);
    HnswParams rq;  // RaBitQ, codes only, 6 dimensions (not a power of two): its state and codes
    rq.quantization.codec = CodecKind::RaBitQ;
    rq.quantization.keep_full_vectors = false;
    rq.quantization.rerank = false;
    rq.quantization.train_after = 10;
    HnswIndex hr(6, Metric::L2, rq);
    for (std::uint64_t i = 0; i < 20; ++i) {
        auto v = vec(4);
        v.push_back(v[0] - v[1]);
        v.push_back(v[2] + v[3]);
        hr.add(i, v);
    }
    write(root + "/1", "hnsw_rabitq.idx", hr);
    IvfParams ivf;
    ivf.lists = 3;
    ivf.train_after = 10;
    FlatIndex f(4, Metric::InnerProduct, Schema::dynamic(), {}, ivf);
    for (std::uint64_t i = 0; i < 20; ++i) f.add(i, vec(4), Metadata().set("a", 1.5));
    write(root + "/2", "flat_ivf.idx", f);
    QuantizationParams bq;  // bfloat16 codes only, with IVF lists
    bq.codec = CodecKind::BF16;
    bq.keep_full_vectors = false;
    bq.rerank = false;
    FlatIndex fb(4, Metric::L2, Schema::dynamic(), bq, ivf);
    for (std::uint64_t i = 0; i < 20; ++i) fb.add(i, vec(4));
    write(root + "/2", "flat_bf16.idx", fb);
    QuantizationParams fr;  // RaBitQ with full vectors, cosine
    fr.codec = CodecKind::RaBitQ;
    fr.train_after = 10;
    FlatIndex frq(4, Metric::Cosine, Schema::dynamic(), fr);
    for (std::uint64_t i = 0; i < 20; ++i) frq.add(i, vec(4));
    write(root + "/2", "flat_rabitq.idx", frq);
    write_mapped(root + "/1", "hnsw_mapped.idx", h);  // format version 4: files used in place
    write_mapped(root + "/1", "hnsw_mapped_sq8.idx", hq);
    write_mapped(root + "/2", "flat_mapped_ivf.idx", f);
    for (const CodecKind k : {CodecKind::RaBitQ2, CodecKind::RaBitQ4, CodecKind::PQ4}) {  // codes of 2 and 4 bits
        QuantizationParams sq;
        sq.codec = k;
        sq.train_after = 10;
        sq.keep_full_vectors = false;
        FlatIndex small(5, Metric::L2, Schema::dynamic(), sq);
        for (std::uint64_t i = 0; i < 20; ++i) small.add(i, vec(5));
        write(root + "/2", "flat_codec" + std::to_string(int(k)) + ".idx", small);
        write_mapped(root + "/2", "flat_mapped_codec" + std::to_string(int(k)) + ".idx", small);
    }
    SparseIndex s;
    for (std::uint64_t i = 0; i < 20; ++i) s.add(i, {{std::uint32_t(i % 5), std::uint32_t(7 + i % 3)}, {1.0f, 0.5f}}, Metadata().set("b", true));
    (void)s.remove(4);
    write(root + "/3", "sparse.idx", s);
    CollectionOptions co;
    co.dim = 4;
    co.metric = Metric::L2;
    co.sparse = true;
    Collection c(co);
    for (std::uint64_t i = 0; i < 15; ++i) {
        Document d;
        d.vector = vec(4);
        d.text = "word " + std::to_string(i);
        d.sparse = {{std::uint32_t(i % 4)}, {1.0f}};
        d.metadata = Metadata().set("n", std::int64_t(i));
        c.add(i, d);
    }
    (void)c.remove(2);
    write(root + "/4", "collection.col", c);
    CollectionOptions ko = co;  // with saved settings (expiry, string keys): the settings block
    ko.ttl = TtlOptions{true, 3600000};
    ko.string_ids = true;
    Collection kc(ko);
    for (std::uint64_t i = 0; i < 8; ++i) {
        Document d;
        d.vector = vec(4);
        kc.add("key" + std::to_string(i), d);
    }
    write(root + "/4", "collection_settings.col", kc);
    CollectionOptions to = ko;  // both settings blocks: runtime settings, then text analysis
    to.text = true;
    to.bm25.unicode = to.bm25.stop_words = to.bm25.stem = true;
    Collection tc(to);
    for (std::uint64_t i = 0; i < 8; ++i) {
        Document d;
        d.vector = vec(4);
        d.text = "running \u00C9cole don\u2019t " + std::to_string(i);
        tc.add("text" + std::to_string(i), d);
    }
    write(root + "/4", "collection_analysis.col", tc);
    CollectionOptions no;  // named vectors, one of them multi, and tenants: the later blocks
    no.dim = 4;
    no.vectors = {{"title", 3, Metric::L2, false, {}}, {"tokens", 2, Metric::Cosine, true, {}}};
    Collection nc(no);
    no.tenant_field = "who";
    Collection oc(no);
    for (std::uint64_t i = 0; i < 10; ++i) {
        Document d;
        d.vector = vec(4);
        d.text = "word " + std::to_string(i);
        if (i % 3) d.vectors["title"] = vec(3);
        if (i % 2) d.vectors["tokens"] = vec(2 * (i % 4 + 1));
        nc.add(i, d);
        d.metadata.set("who", i % 2 ? "ann" : "bob");
        oc.add(i, d);
    }
    write(root + "/4", "collection_named.col", nc);
    write(root + "/4", "collection_tenants.col", oc);
    MultiVectorIndex mv(3, Metric::Cosine);
    for (std::uint64_t i = 0; i < 12; ++i) mv.add(i, vec(3 * (i % 5 + 1)));
    (void)mv.remove(4);
    write(root + "/7", "multivector.mv", mv);
    const auto text = [&](const std::string& dir, const std::string& name, const std::string& content) {
        fs::create_directories(root + "/" + dir);
        std::ofstream(root + "/" + dir + "/" + name, std::ios::binary) << content;
    };
    int n = 0;
    for (const char* call : {
             "search\n{\"vector\":[1,0],\"text\":\"red\",\"k\":3,\"filter\":{\"n\":{\"$gte\":1},\"$or\":[{\"l\":\"en\"},{\"tags\":{\"$has\":\"x\"}}]},\"with_metadata\":true}",
             "search\n{\"vectors\":{\"t\":[[1,0]]},\"vector_weights\":{\"t\":2},\"sparse\":{\"indices\":[1],\"values\":[1]},\"fusion\":\"weighted\",\"target_recall\":0.9}",
             "upsert\n{\"documents\":[{\"key\":\"c\",\"vector\":[1,1],\"text\":\"\\u00e9t\\u00e9\",\"metadata\":{\"n\":null,\"f\":1.5},\"expires_at\":\"2030-01-01\"}]}",
             "get\n{\"ids\":[\"a\",\"b\",\"nope\"]}", "scan\n{\"limit\":1,\"filter\":{\"l\":{\"$exists\":false}}}", "count\n{\"filter\":{\"$not\":{\"n\":[1,2]}}}",
             "remove\n{\"filter\":{\"n\":1}}", "set_metadata\n{\"ids\":[\"a\"],\"metadata\":{\"n\":5}}", "facets\n{\"fields\":[\"n\",{\"field\":\"l\",\"limit\":3}]}",
             "search_groups\n{\"vector\":[1,0],\"group_by\":\"l\",\"groups\":2}", "recommend\n{\"positive\":[\"a\"],\"k\":2}", "info\n{}", "rebuild\n{}", "maintain\n{}",
             "options\n{\"dim\":4,\"metric\":\"l2\",\"sparse\":true,\"schema\":{\"n\":\"int\"},\"hnsw\":{\"M\":8,\"quantization\":{\"codec\":\"sq8\"}}}"})
        text("8", "call" + std::to_string(n++), call);
    text("9", "get", "GET /collections/a%20b?limit=5&x=%2F+1 HTTP/1.1\r\nHost: localhost\r\n\r\nGET / HTTP/1.0\r\n\r\n");
    text("9", "post", "POST /collections/a/search HTTP/1.1\r\nHost: x\r\nContent-Length: 12\r\nExpect: 100-continue\r\n\r\n{\"text\":\"a\"}GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n");
    text("9", "chunked", "POST /a HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5;q=1\r\nhello\r\n0\r\nTrailer: 1\r\n\r\nPUT /b HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n");
    fs::create_directories(root + "/5");
    const std::string seg = root + "/5/segment.wal";
    fs::remove(seg);
    {
        HnswIndex logged(4, Metric::L2);
        logged.attach_log(WalWriter::create(seg, 7, 1));
        for (std::uint64_t i = 0; i < 10; ++i) logged.add(i, vec(4), Metadata().set("a", std::int64_t(i)));
        (void)logged.remove(2);
        logged.set_metadata(3, Metadata().set("a", std::int64_t(9)));
        (void)logged.detach_log();
    }
    {  // a sparse index's log: every record it writes
        const std::string dir = root + "/5/sparse-dir";
        fs::remove_all(dir);
        {
            auto sp = SparseIndex::open_durable(dir);
            for (std::uint64_t i = 0; i < 6; ++i) sp->add(i, SparseVector{{std::uint32_t(i), 7}, {1.0f, 0.5f}}, Metadata().set("a", std::int64_t(i)));
            (void)sp->update(1, SparseVector{{2}, {2.0f}});
            (void)sp->upsert(9, SparseVector{{3}, {1.0f}}, Metadata().set("a", std::int64_t(9)));
            (void)sp->set_metadata(2, Metadata().set("a", std::int64_t(5)));
            (void)sp->remove(3);
            (void)sp->remove_where(Filter::eq("a", std::int64_t(4)));
            sp->compact();
        }
        for (const auto& e : fs::directory_iterator(dir))
            if (e.path().filename().string().rfind("wal-", 0) == 0) fs::copy_file(e.path(), root + "/5/sparse.wal", fs::copy_options::overwrite_existing);
        fs::remove_all(dir);
    }
    fs::create_directories(root + "/6");
    std::vector<std::uint64_t> ids;
    std::vector<float> flat;
    for (std::uint64_t i = 0; i < 40; ++i) {
        ids.push_back(i);
        const auto v = vec(4);
        flat.insert(flat.end(), v.begin(), v.end());
    }
    DiskIndexParams dp;
    dp.graph.R = 8;
    dp.graph.L = 16;
    DiskIndex::build(root + "/6/disk.idx", ids, flat, 4, Metric::L2, dp);
    dp.vectors = DiskVectorFormat::Float16;  // format version 2: half-precision nodes
    DiskIndex::build(root + "/6/disk_f16.idx", ids, flat, 4, Metric::L2, dp);
    dp.vectors = DiskVectorFormat::BFloat16;
    DiskIndex::build(root + "/6/disk_bf16.idx", ids, flat, 4, Metric::Cosine, dp);
    return 0;
}