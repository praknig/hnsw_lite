// The hnsw-lite command-line tool, run as a program: every command on every kind of
// file and durable directory, its exit statuses, both export formats, and that it never
// changes what it reads. HNSW_LITE_CLI is the path of the program built with this test.

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/wait.h>
#endif

#include "collection.h"
#include "disk_index.h"
#include "flat_index.h"
#include "hnsw_index.h"
#include "multivector.h"
#include "sparse.h"
#include "vector_files.h"

using namespace vecdb;
namespace fs = std::filesystem;

namespace {
int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("  FAILED: %s\n", what.c_str());
    }
}

const fs::path work = fs::temp_directory_path() / "hnsw-lite-test-cli";

/// Runs the tool with `args`; its exit status, and its output (stdout and stderr) in `out`.
int run(const std::string& args, std::string& out) {
    // A fresh file per command: if a command fails to start (on Windows, a just-written
    // file can stay locked for a moment), its output reads as empty, never as another's.
    static int serial = 0;
    const fs::path path = work / ("out-" + std::to_string(serial++) + ".txt");
    std::error_code ignored;
    fs::remove(path, ignored);
    const std::string file = path.string();
    std::string cmd = "\"" HNSW_LITE_CLI "\" " + args + " > \"" + file + "\" 2>&1";
#if defined(_WIN32)
    cmd = "\"" + cmd + "\"";  // cmd.exe strips one pair of quotes around the whole line
#endif
    int status = std::system(cmd.c_str());
#if !defined(_WIN32)
    status = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    std::ifstream in(file, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    out = text.str();
    return status;
}
std::string at(const std::string& name) { return "\"" + (work / name).string() + "\""; }
bool has(const std::string& out, const std::string& text) { return out.find(text) != std::string::npos; }
std::size_t lines(const std::string& s) {
    std::size_t n = 0;
    for (const char c : s) n += c == '\n';
    return n;
}
/// Every byte of every file in a directory, in name order: to see that nothing changed.
std::string contents(const fs::path& dir) {
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file()) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    std::string all;
    for (const auto& f : files) {
        std::ifstream in(f, std::ios::binary);
        all += f.filename().string() + "\n" + std::string((std::istreambuf_iterator<char>(in)), {});
    }
    return all;
}
std::size_t leftover_copies() {
    std::size_t n = 0;
    for (const auto& e : fs::directory_iterator(fs::temp_directory_path()))
        n += e.path().filename().string().rfind("hnsw-lite-cli-", 0) == 0;
    return n;
}

void make_fixtures() {
    fs::remove_all(work);
    fs::create_directories(work);
    const std::string d = work.string() + "/";
    std::mt19937 rng(1); std::normal_distribution<float> nd(0, 1);
    auto vec = [&](std::size_t n) { std::vector<float> v(n); for (float& x : v) x = nd(rng); return v; };
    auto md = [](std::uint64_t i) { return Metadata().set("lang", i % 3 ? "en" : "fr").set("year", std::int64_t(2020 + i % 4)).set("note", "a, \"quoted\"\nline"); };
    HnswParams p; p.quantization.codec = CodecKind::SQ8; p.quantization.train_after = 50;
    HnswIndex h(8, Metric::Cosine, p);
    for (std::uint64_t i = 0; i < 120; ++i) h.add(i, vec(8), md(i));
    h.create_payload_index("lang"); (void)h.remove(7);
    h.save(d + "hnsw.idx");
    FlatIndex f(4, Metric::L2);
    for (std::uint64_t i = 0; i < 30; ++i) f.add(i, vec(4), md(i));
    f.save(d + "flat.idx");
    SparseIndex s;
    for (std::uint64_t i = 0; i < 20; ++i) s.add(i, SparseVector{{std::uint32_t(i % 5), 9}, {1.0f, 0.5f}}, md(i));
    s.save(d + "sparse.idx");
    CollectionOptions o = CollectionOptions::preset(4); o.sparse = true; o.string_ids = true; o.ttl = TtlOptions{true, 0}; o.maintenance.mode = Maintenance::Manual;
    Collection c(o);
    for (std::uint64_t i = 0; i < 10; ++i) { Document doc; doc.vector = vec(4); doc.text = "doc " + std::to_string(i); doc.sparse = SparseVector{{1}, {2.0f}}; doc.metadata = md(i); c.add("key" + std::to_string(i), doc); }
    c.save(d + "collection.col");
    // Durable directories, closed with log records after the last snapshot.
    { auto x = HnswIndex::open_durable(d + "hnsw.dir", 4, Metric::L2); for (std::uint64_t i = 0; i < 25; ++i) x->add(i, vec(4), md(i)); (void)x->checkpoint(); for (std::uint64_t i = 25; i < 40; ++i) x->add(i, vec(4), md(i)); }
    { auto x = FlatIndex::open_durable(d + "flat.dir", 4, Metric::L2); for (std::uint64_t i = 0; i < 12; ++i) x->add(i, vec(4), md(i)); }
    { auto x = SparseIndex::open_durable(d + "sparse.dir"); for (std::uint64_t i = 0; i < 9; ++i) x->add(i, SparseVector{{std::uint32_t(i)}, {1.0f}}, md(i)); (void)x->remove(3); }
    { auto x = Collection::open(d + "collection.dir", o); for (std::uint64_t i = 0; i < 6; ++i) { Document doc; doc.vector = vec(4); doc.text = "t"; doc.metadata = md(i); x->add("k" + std::to_string(i), doc); } }
    { std::vector<std::uint64_t> ids; std::vector<float> all; for (std::uint64_t i = 0; i < 300; ++i) { ids.push_back(i); auto v = vec(8); all.insert(all.end(), v.begin(), v.end()); }
      DiskIndex::build(d + "disk.idx", ids, all, 8, Metric::L2); }
    { std::ifstream in(d + "flat.idx", std::ios::binary); std::string b((std::istreambuf_iterator<char>(in)), {}); b[b.size() / 2] ^= 0x5A;
      std::ofstream(d + "damaged.idx", std::ios::binary) << b; }
    std::ofstream(d + "notes.txt") << "not an index";
    {  // several vectors a document, named vectors, tenants
        MultiVectorIndex m(3, Metric::Cosine);
        for (std::uint64_t i = 0; i < 15; ++i) m.add(i, vec(3 * (1 + i % 4)));
        (void)m.remove(4);
        m.save(d + "multi.idx");
        CollectionOptions n = CollectionOptions::preset(2);
        n.tenant_field = "org";
        n.maintenance.mode = Maintenance::Manual;
        n.vectors = {{"title", 2, Metric::Cosine, false, {}}, {"parts", 2, Metric::Cosine, true, {}}};
        Collection c2(n);
        for (std::uint64_t i = 0; i < 40; ++i) {
            Document doc;
            doc.vector = vec(2);
            doc.vectors["title"] = vec(2);
            if (i % 2) doc.vectors["parts"] = vec(2 * (1 + i % 3));
            doc.text = "doc " + std::to_string(i);
            doc.metadata = Metadata().set("org", i % 3 ? "acme" : "zeta").set("price", double(i));
            c2.add(i, doc);
        }
        c2.save(d + "named.col");
    }
    {  // edges: tags and control characters, an empty index, a space in a path, a damaged log, no snapshot
        FlatIndex t(2, Metric::L2);
        t.add(1, std::vector<float>{0.5f, -2.0f}, Metadata().set("tags", std::vector<std::string>{"a", "b"}).set("text", std::string("tab\there\x01")));
        t.save(d + "tags.idx");
        HnswIndex(4, Metric::L2).save(d + "empty.idx");
        fs::create_directories(d + "with space");
        fs::copy_file(d + "flat.idx", d + "with space/flat.idx");
        fs::create_directories(d + "broken.dir");
        for (const auto& e : fs::directory_iterator(d + "sparse.dir")) fs::copy_file(e.path(), d + "broken.dir/" + e.path().filename().string());
        for (const auto& e : fs::directory_iterator(d + "broken.dir"))
            if (e.path().filename().string().rfind("wal-", 0) == 0) {
                std::fstream log(e.path(), std::ios::in | std::ios::out | std::ios::binary);
                log.seekp(60);
                log.put('\x5A');  // inside the first record: damage, not a torn tail
            }
        fs::create_directories(d + "nosnap.dir");
        fs::copy_file(d + "sparse.dir/DURABLE", d + "nosnap.dir/DURABLE");
    }
}

/// A command never writes over what it reads, under whatever name, nor into a durable directory
/// it reads (export and --ids did, and the index was gone); a failed one leaves the old file.
void test_nothing_is_written_over_its_source() {
    std::string out;
    const fs::path here = work / "over";
    fs::create_directories(here);
    const std::string file = (here / "a.idx").string(), dir = (here / "a.dir").string();
    fs::copy_file(work / "flat.idx", file);
    fs::copy(work / "flat.dir", dir);
    const std::string before = contents(here) + contents(dir);
    const auto in = [&](const std::string& name) { return "\"" + (here / name).string() + "\""; };
    std::vector<std::string> commands = {
        "export " + in("a.idx") + " --output " + in("a.idx"),
        "export " + in("a.idx") + " --output " + in("a.dir/../a.idx"),
        "export " + in("a.dir") + " --output " + in("a.dir/DURABLE"),
        "export " + in("a.dir") + " --output " + in("a.dir/new.jsonl"),
        "convert " + in("a.idx") + " " + in("b.fvecs") + " --ids " + in("a.idx"),
        "convert " + in("a.idx") + " " + in("b.fvecs") + " --ids " + in("b.fvecs"),
        "convert " + in("a.dir") + " " + in("b.fvecs") + " --ids " + in("a.dir/DURABLE"),
        "convert " + in("a.dir") + " " + in("a.dir/b.idx"),
        "convert " + in("a.dir") + " " + in("a.dir/DURABLE"),
        "compact " + in("a.dir") + " " + in("a.dir/b.idx"),
    };
#if !defined(_WIN32)  // (there, links need a privilege)
    fs::create_symlink(file, here / "link");
    fs::create_hard_link(file, here / "other");
    commands.push_back("export " + in("a.idx") + " --output " + in("link"));
    commands.push_back("export " + in("link") + " --output " + in("a.idx"));
    commands.push_back("export " + in("a.idx") + " --output " + in("other"));
    commands.push_back("convert " + in("a.idx") + " " + in("b.fvecs") + " --ids " + in("other"));
#endif
    for (const std::string& c : commands) check(run(c, out) == 2 && has(out, "inside") + has(out, "is OUTPUT") > 0, "refused: " + c + ": " + out);
    check(run("export " + in("a.idx") + " --output " + in("a.dir"), out) == 1 && has(out, "not a file"), "nor over a directory: " + out);
#if !defined(_WIN32)
    fs::remove(here / "link");
    fs::remove(here / "other");
    check(run("export " + in("a.idx") + " --output /dev/null", out) == 0 && fs::is_character_file("/dev/null"), "a device is written to: " + out);
#endif
    check(contents(here) + contents(dir) == before, "and nothing changed");
    // A damaged source: the file that would be replaced stays.
    std::ofstream(here / "keep.jsonl") << "mine";
    std::ofstream(here / "bad.idx") << "not an index";
    check(run("export " + in("bad.idx") + " --output " + in("keep.jsonl"), out) == 1, "a damaged index: " + out);
    check(run("export " + at("disk.idx") + " --output " + in("keep.jsonl"), out) == 1, "one that has no export: " + out);
    std::ifstream kept(here / "keep.jsonl");
    check(std::string((std::istreambuf_iterator<char>(kept)), {}) == "mine", "leaves the old file");
}

/// convert and compact: every kind to every other, round trips, and what is refused.
void test_convert() {
    std::string out;
    const std::string d = work.string() + "/";
    const auto ok = [&](const std::string& args, const std::string& what) {
        const int status = run(args, out);  // (before the message is put together)
        check(status == 0, what + ": " + out);
    };
    const auto refused = [&](const std::string& args, int status, const std::string& why) {
        const int got = run(args, out);
        check(got == status && has(out, why), "refused, \"" + why + "\": " + args + ": " + out);
    };
    const auto exported = [&](const std::string& name) {
        check(run("export " + at(name), out) == 0, "export " + name + ": " + out);
        return out;
    };

    // From a vectors file, to every kind, and back.
    std::mt19937 rng(2);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> values(500 * 6);
    for (float& x : values) x = nd(rng);
    write_fvecs(d + "v.fvecs", values, 6);
    write_vectors_file(d + "v.fbin", values, 6);
    ok("convert " + at("v.fvecs") + " " + at("v.idx") + " --metric l2 --options \"{\\\"M\\\":8,\\\"quantization\\\":{\\\"codec\\\":\\\"sq8\\\",\\\"train_after\\\":100}}\" --threads 2", "fvecs to hnsw");
    check(has(out, "converted 500 vectors"), "says how many: " + out);
    const auto h = HnswIndex::load(d + "v.idx");
    check(h->size() == 500 && h->metric() == Metric::L2 && h->params().M == 8 && h->codec_trained() && h->search(std::vector<float>(values.begin() + 6 * 7, values.begin() + 6 * 8), 1)[0].id == 7, "a working index");
    ok("convert " + at("v.idx") + " " + at("back.fvecs"), "hnsw to fvecs");
    check(read_fvecs(d + "back.fvecs").values == values, "the same vectors come back");
    ok("convert " + at("v.idx") + " " + at("back.fbin") + " --limit 10", "hnsw to fbin");
    check(read_fbin(d + "back.fbin").values == std::vector<float>(values.begin(), values.begin() + 60), "the first ten");
    ok("convert " + at("v.fvecs") + " " + at("v.flat") + " --to flat --metric cosine --mapped", "fvecs to a mapped flat index");
    check(FlatIndex::open_mmap(d + "v.flat")->size() == 500, "opens in place");
    ok("compact " + at("v.flat") + " " + at("v2.flat"), "compact a mapped index");
    check(FlatIndex::open_mmap(d + "v2.flat")->size() == 500, "still one that opens in place");
    ok("convert " + at("v.fbin") + " " + at("v.disk") + " --to disk --metric l2", "fbin to disk");
    ok("convert " + at("v.fvecs") + " " + at("v2.disk") + " --to disk --metric l2 --limit 300", "fvecs to disk");
    check(DiskIndex::open(d + "v.disk")->size() == 500 && DiskIndex::open(d + "v2.disk")->size() == 300, "disk indexes");
    ok("convert " + at("v.fvecs") + " " + at("v.col") + " --to collection --metric l2", "fvecs to a collection");
    check(Collection::load(d + "v.col")->size() == 500, "a collection of 500");
    ok("convert " + at("v.fvecs") + " " + at("v.dir") + " --metric l2 --durable", "fvecs to a durable directory");
    check(HnswIndex::open_durable(d + "v.dir", 6, Metric::L2)->size() == 500, "it recovers");
    ok("convert " + at("v.fvecs") + " " + at("vf.dir") + " --to flat --metric l2 --durable --options \"{\\\"durability\\\":\\\"synced\\\"}\"", "to a durable flat index");
    ok("convert " + at("v.fvecs") + " " + at("v.jsonl") + " --limit 3", "fvecs to JSON Lines");
    ok("convert " + at("v.jsonl") + " " + at("three.fvecs"), "and back");
    check(read_fvecs(d + "three.fvecs").values == std::vector<float>(values.begin(), values.begin() + 18), "exactly");
    // IDs of their own.
    { std::ofstream ids(d + "ids.txt"); for (int i = 0; i < 500; ++i) ids << (i == 0 ? std::string("18446744073709551615") : std::to_string(1000 + i)) << (i % 2 ? "\r\n" : "\n"); }
    ok("convert " + at("v.fvecs") + " " + at("ids.idx") + " --metric l2 --ids " + at("ids.txt"), "with IDs");
    check(HnswIndex::load(d + "ids.idx")->contains(UINT64_MAX) && HnswIndex::load(d + "ids.idx")->contains(1499), "of a file");
    ok("convert " + at("v.fvecs") + " " + at("ids3.idx") + " --metric l2 --limit 3 --ids " + at("ids.txt"), "the first IDs");
    ok("convert " + at("ids.idx") + " " + at("ids.fvecs"), "an index with other IDs to fvecs");
    check(has(out, "--ids FILE writes them"), "says that IDs are lost: " + out);
    ok("convert " + at("ids.idx") + " " + at("ids.fvecs") + " --ids " + at("ids2.txt"), "writes them");
    check(contents(work).find("1001\n1002\n") != std::string::npos, "one per line");

    // Every kind through JSON Lines and back: the same export.
    for (const auto& [name, to, options] : std::vector<std::array<std::string, 3>>{
             {"flat.idx", "hnsw", "--metric l2"}, {"hnsw.idx", "flat", "--metric cosine"}, {"sparse.idx", "sparse", ""}, {"tags.idx", "flat", "--metric l2"}, {"multi.idx", "multivector", "--metric cosine"},
             {"collection.col", "collection", "--metric cosine --options \"{\\\"sparse\\\":true,\\\"string_ids\\\":true,\\\"ttl\\\":{}}\""},
             {"named.col", "collection", "--metric cosine --options \"{\\\"tenant_field\\\":\\\"org\\\",\\\"vectors\\\":[{\\\"name\\\":\\\"title\\\",\\\"dim\\\":2},{\\\"name\\\":\\\"parts\\\",\\\"dim\\\":2,\\\"multi\\\":true}]}\""}}) {
        const std::string before = exported(name);
        ok("convert " + at(name) + " " + at("x.jsonl"), name + " to JSON Lines");
        ok("convert " + at("x.jsonl") + " " + at("x.idx") + " --to " + to + " " + options, "and to " + to);
        check(exported("x.idx") == before, name + ": the same records come back");
    }
    // From one kind straight to another.
    const std::string flat = exported("flat.idx");
    ok("convert " + at("flat.idx") + " " + at("y.idx") + " --to hnsw", "flat to hnsw");
    check(exported("y.idx") == flat && HnswIndex::load(d + "y.idx")->metric() == Metric::L2, "same records, same metric");
    ok("convert " + at("hnsw.idx") + " " + at("y.idx") + " --options \"{\\\"M\\\":5}\"", "other settings");
    { const auto y = HnswIndex::load(d + "y.idx"); check(y->params().M == 5 && y->size() == 119 && y->payload_indexes() == std::vector<std::string>{"lang"}, "settings, records and payload indexes"); }
    ok("convert " + at("flat.dir") + " " + at("y.idx"), "a directory to a file");
    check(FlatIndex::load(d + "y.idx")->size() == 12, "recovered");
    ok("convert " + at("hnsw.idx") + " " + at("y.map") + " --mapped", "to the mapped format");
    check(HnswIndex::open_mmap(d + "y.map")->size() == 119, "it opens");
    ok("convert " + at("flat.idx") + " " + at("y.col") + " --to collection", "an index to a collection");
    check(Collection::load(d + "y.col")->options().metric == Metric::L2 && Collection::load(d + "y.col")->size() == 30, "of its metric");
    ok("convert " + at("collection.dir") + " " + at("y.idx") + " --to flat", "a collection to an index");
    check(has(out, "not their text") && FlatIndex::load(d + "y.idx")->size() == 6, "with a note: " + out);
    ok("convert " + at("collection.col") + " " + at("y.dir") + " --durable", "a collection to a durable directory");
    check(run("inspect " + at("y.dir"), out) == 0 && has(out, "documents      10") && has(out, "string keys"), "with its settings: " + out);
    ok("convert " + at("collection.col") + " " + at("y.col") + " --limit 4", "some documents");
    check(Collection::load(d + "y.col")->size() == 4, "four");
    ok("convert " + at("named.col") + " " + at("y.csv"), "to CSV");
    ok("convert " + at("flat.idx") + " " + at("y.disk") + " --to disk", "flat to disk");
    ok("convert " + at("multi.idx") + " " + at("y.multi"), "multivector to multivector");

    // What is refused, and says why; nothing is left behind.
    refused("convert " + at("v.fvecs") + " " + at("z.idx"), 2, "--metric is needed");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --to collection", 2, "--metric is needed");
    refused("convert " + at("v.fvecs"), 2, "INPUT and an OUTPUT");
    refused("convert " + at("v.fvecs") + " " + at("v.fvecs"), 2, "the same");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric manhattan", 2, "manhattan");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --to tree", 2, "--to must be");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --options \"{M:8}\"", 2, "JSON");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --options \"{\\\"m\\\":8}\"", 1, "\"m\"");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --speed 9", 2, "unknown option");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --mapped --durable", 2, "exclude");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --mapped --to disk", 2, "--mapped");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --durable --to disk", 2, "--durable");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric ip --to disk", 1, "cosine");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --to sparse", 2, ".jsonl");
    refused("convert " + at("v.fvecs") + " " + at("v.dir") + " --metric l2 --durable", 1, "exists already");
    refused("convert " + at("v.fvecs") + " " + at("z.fbin") + " --metric l2", 2, "making an index");
    refused("convert " + at("v.fvecs") + " " + at("z.ivecs"), 2, ".ivecs");
    refused("convert " + at("v.fvecs") + " " + at("z.csv"), 2, ".csv");
    refused("convert " + at("v.fvecs") + " " + at("z.idx") + " --metric l2 --limit 5 --ids " + at("notes.txt"), 1, "not an ID");
    refused("convert " + at("three.fvecs") + " " + at("z.idx") + " --metric l2 --ids " + at("ids.txt"), 1, "500 IDs for 3 vectors");
    refused("convert " + at("nothing.fvecs") + " " + at("z.idx") + " --metric l2", 1, "no such file");
    refused("convert " + at("notes.txt") + " " + at("z.idx"), 1, "not an hnsw-lite file");
    refused("convert " + at("disk.idx") + " " + at("z.idx") + " --to hnsw", 1, "disk index cannot");
    refused("convert " + at("sparse.idx") + " " + at("z.idx") + " --to hnsw", 1, "no vectors");
    refused("convert " + at("hnsw.idx") + " " + at("z.idx") + " --to sparse", 1, "cannot be converted");
    refused("convert " + at("collection.col") + " " + at("z.col") + " --metric l2", 2, "keeps its settings");
    refused("convert " + at("empty.idx") + " " + at("z.fvecs"), 1, "no vectors");
    refused("convert " + at("flat.idx") + " " + at("z.idx") + " --ids " + at("ids.txt"), 2, "--ids");
    for (const auto& [text, why] : std::vector<std::pair<std::string, std::string>>{
             {"{\"id\":1,\"vector\":[1,2]}\n\n{\"id\":1,\"vector\":[1,2]}\n", "appears twice"}, {"{\"id\":1,\"vector\":[1,2]}\n{\"id\":2,\"vector\":[1]}\n", "vector 2 has 1 values"},
             {"{\"id\":1,\"vector\":[1,2]}\nnope\n", "line 2"}, {"{\"id\":1,\"text\":\"a\"}\n", "--to collection"}, {"{\"id\":1,\"vector\":[1,2],\"colour\":3}\n", "colour"},
             {"{\"vector\":[1,2]}\n", "line 1.id"}, {"", "nothing to convert"}}) {
        std::ofstream(d + "bad.jsonl", std::ios::binary) << text;
        refused("convert " + at("bad.jsonl") + " " + at("z.idx") + " --metric l2", 1, why);
    }
    for (const auto& [text, why] : std::vector<std::pair<std::string, std::string>>{
             {"{\"id\":1,\"vectors\":[[1,2],[1]]}\n", "different lengths"}, {"{\"id\":1,\"vectors\":[]}\n", "one or more"}, {"{\"id\":1,\"vectors\":[[1,2]]}\n{\"id\":2,\"vectors\":[[1]]}\n", "line 2"},
             {"{\"id\":1,\"vectors\":[[1,2]],\"metadata\":{\"a\":1}}\n", "metadata"}, {"", "nothing to convert"}}) {
        std::ofstream(d + "bad.jsonl", std::ios::binary) << text;
        refused("convert " + at("bad.jsonl") + " " + at("z.idx") + " --metric l2 --to multivector", 1, why);
    }
    check(!fs::exists(work / "z.idx") && !fs::exists(work / "z.fvecs") && !fs::exists(work / "z.col"), "nothing half made is left");

    // compact: to a file, in place, every kind.
    { auto x = HnswIndex::load(d + "v.idx"); for (std::uint64_t i = 0; i < 400; ++i) (void)x->remove(i); x->save(d + "holes.idx"); }
    const auto size_of = [&](const std::string& name) { return fs::file_size(work / name); };
    const std::string holes = exported("holes.idx");
    ok("compact " + at("holes.idx") + " " + at("dense.idx"), "compact");
    check(has(out, "100 kept") && size_of("dense.idx") < size_of("holes.idx") / 2 && exported("dense.idx") == holes, "smaller, with the same records: " + out);
    ok("compact " + at("holes.idx") + " --in-place", "in place");
    check(size_of("holes.idx") == size_of("dense.idx") && exported("holes.idx") == holes, "replaced");
    for (const std::string name : {"sparse.idx", "collection.col", "named.col", "multi.idx", "flat.idx", "hnsw.dir", "collection.dir"}) {
        const std::string before = exported(name);
        ok("compact " + at(name) + " " + at("compacted"), "compact " + name);
        check(exported("compacted") == before, name + ": the same records");
    }
    fs::copy(work / "collection.dir", work / "live.dir", fs::copy_options::recursive);
    fs::copy(work / "sparse.dir", work / "live2.dir", fs::copy_options::recursive);
    fs::copy(work / "hnsw.dir", work / "live3.dir", fs::copy_options::recursive);
    fs::copy(work / "flat.dir", work / "live4.dir", fs::copy_options::recursive);
    for (const std::string name : {"live.dir", "live2.dir", "live3.dir", "live4.dir"}) {
        const std::string before = exported(name);
        ok("compact " + at(name) + " --in-place", "compact " + name + " in place");
        check(exported(name) == before && run("inspect " + at(name), out) == 0 && has(out, "0 log records replayed"), name + ": a fresh snapshot: " + out);
    }
    {
        const auto x = SparseIndex::open_durable(d + "live2.dir");
        refused("compact " + at("live2.dir") + " --in-place", 1, "in use");
    }
    refused("compact " + at("flat.idx"), 2, "OUTPUT or --in-place");
    refused("compact " + at("flat.idx") + " " + at("flat.idx"), 2, "--in-place");
    refused("compact " + at("flat.idx") + " " + at("a") + " " + at("b"), 2, "compact needs");
    refused("compact " + at("flat.idx") + " --fast", 2, "unknown option");
    refused("compact " + at("flat.idx") + " " + at("live.dir"), 1, "is a directory");
    refused("compact " + at("nowhere") + " " + at("a"), 1, "no such file");
    refused("compact " + at("damaged.idx") + " --in-place", 1, "");
    refused("compact " + at("disk.idx") + " " + at("a"), 1, "nothing to compact");
    check(!fs::exists(work / "a"), "nothing made of them");
}
}  // namespace

int main() {
    make_fixtures();
    const std::size_t copies_before = leftover_copies();
    std::vector<std::string> dirs{"hnsw.dir", "flat.dir", "sparse.dir", "collection.dir"};
    std::vector<std::string> before;
    for (const auto& d : dirs) before.push_back(contents(work / d));
    std::string out;

    // inspect: every kind, files and durable directories.
    for (const auto& [name, kind] : std::vector<std::pair<std::string, std::string>>{
             {"hnsw.idx", "hnsw (file)"}, {"flat.idx", "flat (file)"}, {"sparse.idx", "sparse (file)"}, {"collection.col", "collection (file)"},
             {"disk.idx", "disk (file)"}, {"hnsw.dir", "hnsw (durable directory)"}, {"flat.dir", "flat (durable directory)"},
             {"sparse.dir", "sparse (durable directory)"}, {"collection.dir", "collection (durable directory)"}}) {
        check(run("inspect " + at(name), out) == 0 && has(out, kind), "inspect " + name + ": " + out.substr(0, 200));
    }
    run("inspect " + at("hnsw.idx"), out);
    check(has(out, "119 (+1 removed") && has(out, "lang (keyword, indexed)") && has(out, "SQ8"), "inspect details: " + out);
    run("inspect " + at("hnsw.dir"), out);
    check(has(out, "15 log records replayed") && has(out, "vectors        40"), "inspect recovery: " + out);
    run("inspect " + at("collection.col"), out);
    check(has(out, "string keys") && !has(out, "_key"), "inspect hides reserved fields: " + out);

    // verify: good, damaged, foreign, missing.
    check(run("verify " + at("flat.idx"), out) == 0 && has(out, "OK: flat file, 30 vectors"), "verify ok: " + out);
    check(run("verify " + at("collection.dir"), out) == 0 && has(out, "recovered with"), "verify a directory: " + out);
    check(run("verify " + at("damaged.idx"), out) == 1 && has(out, "FAILED"), "verify damaged: " + out);
    check(run("verify " + at("notes.txt"), out) == 1 && has(out, "not an hnsw-lite file"), "verify foreign: " + out);
    check(run("verify " + at("missing.idx"), out) == 1 && has(out, "no such file"), "verify missing: " + out);
    check(run("verify " + at("disk.idx"), out) == 0 && has(out, "OK: disk file"), "verify a disk index: " + out);
    {   // damage in a node, which opening the file does not read
        std::filesystem::copy_file(work / "disk.idx", work / "disk_damaged.idx");
        std::fstream f(work / "disk_damaged.idx", std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(4096 + 100);
        f.put(char(0x5a));
        f.put(char(0xa5));
    }
    check(run("verify " + at("disk_damaged.idx"), out) == 1 && has(out, "FAILED"), "verify a disk index with a damaged node: " + out);

    // health.
    check(run("health " + at("hnsw.idx") + " --recall-sample 20", out) == 0 && has(out, "unreachable    0") && has(out, "recall"), "health: " + out);
    check(run("health " + at("flat.idx") + " --recall-sample 0", out) == 0 && has(out, "live           30"), "health flat: " + out);
    check(run("health " + at("sparse.idx"), out) == 1, "health refuses a sparse index: " + out);

    // export: JSON Lines and CSV, limits, without vectors, to a file.
    check(run("export " + at("hnsw.idx"), out) == 0 && lines(out) == 119 && out.rfind("{\"id\":", 0) == 0 && has(out, "\"vector\":["), "export jsonl");
    check(run("export " + at("collection.dir") + " --limit 3", out) == 0 && lines(out) == 3 && has(out, "\"key\":\"k"), "export a recovered collection: " + out);
    check(run("export " + at("sparse.idx") + " --no-vectors", out) == 0 && lines(out) == 20 && !has(out, "sparse"), "export without vectors");
    check(run("export " + at("flat.idx") + " --format csv --no-vectors --limit 2", out) == 0 && out.rfind("id,lang,note,year\n", 0) == 0 &&
              has(out, "\"a, \"\"quoted\"\"\nline\"") && lines(out) == 3 + 2,  // a header, two rows, each with a quoted newline
          "export csv: " + out);
    check(run("export " + at("flat.idx") + " --output " + at("flat.jsonl"), out) == 0 && fs::exists(work / "flat.jsonl") && has(out, "exported 30 rows"),
          "export to a file: " + out);
    check(run("export " + at("disk.idx"), out) == 1, "export refuses a disk index");
    test_nothing_is_written_over_its_source();

    // Edges.
    check(run("export " + at("hnsw.idx") + " --limit 0", out) == 0 && lines(out) == 119, "--limit 0 means all");
    check(run("export " + at("tags.idx"), out) == 0 && has(out, "\"tags\":[\"a\",\"b\"]") && has(out, "tab\\there\\u0001"), "export tags and control characters: " + out);
    check(run("export " + at("tags.idx") + " --format csv", out) == 0 && has(out, "\"[\"\"a\"\",\"\"b\"\"]\""), "csv tags: " + out);
    check(run("export " + at("empty.idx"), out) == 0 && out.empty(), "export of an empty index: " + out);
    check(run("inspect " + at("empty.idx"), out) == 0 && has(out, "vectors        0"), "inspect an empty index: " + out);
    check(run("inspect " + at("with space/flat.idx"), out) == 0 && has(out, "flat (file)"), "a path with a space: " + out);
    check(run("verify " + at("broken.dir"), out) == 1 && has(out, "FAILED"), "a damaged log: " + out);
    check(run("inspect " + at("nosnap.dir"), out) == 1 && has(out, "without a snapshot"), "a directory without a snapshot: " + out);
    check(run("health " + at("collection.col") + " --recall-sample 0", out) == 0 && has(out, "unreachable"), "health of a collection: " + out);
    check(run("health " + at("disk.idx") + " --recall-sample 0", out) == 0 && has(out, "live           300"), "health of a disk index: " + out);
    check(run("export " + at("flat.idx") + " --output", out) == 2, "an option without its value");
    check(run("health " + at("flat.idx") + " --recall-sample many", out) == 2, "a count that is not a number");

    check(run("inspect " + at("multi.idx"), out) == 0 && has(out, "multivector (file)") && has(out, "14 of 35 vectors"), "inspect multivector: " + out);
    check(run("verify " + at("multi.idx"), out) == 0 && has(out, "14 documents"), "verify multivector: " + out);
    check(run("health " + at("multi.idx"), out) == 0 && has(out, "live           35"), "health of multivector: " + out);
    check(run("inspect " + at("named.col"), out) == 0 && has(out, "title (2 dimensions, cosine)") && has(out, "parts (several of 2 dimensions") && has(out, "tenants        2, by org"), "inspect named vectors and tenants: " + out);
    check(run("health " + at("named.col"), out) == 0 && has(out, "acme           26, 0, 0, 1") && has(out, "zeta           14"), "health by tenant: " + out);

    test_convert();

    // The server: what it refuses, and that it starts, and stops when told to. (Its answers
    // are tested in tests/comprehensive/test_server.cpp.)
    check(run("serve", out) == 2, "serve without a directory");
    if (!has(out, "built without the server")) {
        for (const auto& [args, why] : std::vector<std::pair<std::string, std::string>>{
                 {"serve x --memory", "DATA_DIR"}, {"serve x y", "one DATA_DIR"}, {"serve --memory --port 70000", "65535"}, {"serve --memory --port x", "whole number"}, {"serve --memory --port", "needs a value"},
                 {"serve --memory --host 0.0.0.0", "without an API key"}, {"serve --memory --host nowhere", "nowhere"}, {"serve --memory --fly", "unknown option"}}) {
            const int status = run(args, out);
            check(status == 2 && has(out, why), args + ": " + out);
        }
#if !defined(_WIN32)
        const std::string script = "\"" HNSW_LITE_CLI "\" serve " + at("served") + " --port 0 --threads 2 --read-only --max-body-mb 1 --log > " + at("serve.txt") + " 2>&1 & p=$!; i=0; while [ $i -lt 100 ] && ! grep -q 'listening on http://127' " + at("serve.txt") + "; do sleep 0.1; i=$((i+1)); done; kill -TERM $p; wait $p";
        check(std::system(script.c_str()) == 0, "serve ends well when told to stop");
        std::ifstream in(work / "serve.txt");
        const std::string said((std::istreambuf_iterator<char>(in)), {});
        check(has(said, "0 collections, listening on http://127.0.0.1:") && has(said, "stopping") && fs::is_directory(work / "served"), "says where: " + said);
#endif
    }

    // Usage errors.
    for (const std::string& args : std::vector<std::string>{"", "frobnicate " + at("flat.idx"), "export " + at("flat.idx") + " --format xml",
                                                            "export " + at("flat.idx") + " --limit -3", "inspect"})
        check(run(args, out) == 2, "usage error for '" + args + "': " + out);
    check(run("--help", out) == 0 && has(out, "usage:"), "--help");

    // Nothing it read changed, and no temporary copy is left.
    for (std::size_t i = 0; i < dirs.size(); ++i) check(contents(work / dirs[i]) == before[i], dirs[i] + " unchanged");
    check(leftover_copies() == copies_before, "no temporary copies left");

    fs::remove_all(work);
    std::printf("hnsw-lite command-line tool: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}