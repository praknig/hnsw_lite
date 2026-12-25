/**
 * @file test_c_api.cpp
 * @brief Tests of the group "c_api": the C interface (run: test_comprehensive --group c_api).
 *        tests/test_c_abi.c uses it from C, through the shared library.
 */
#include "helpers.h"
#include "hnsw_lite_c.h"

namespace {

struct Dir {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("hnsw_capi_" + std::to_string(std::random_device{}()));
    Dir() { std::filesystem::create_directories(path); }
    ~Dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string operator/(const char* name) const { return (path / name).string(); }
};

struct Index {
    hnsw_lite_index* p = nullptr;
    ~Index() { hnsw_lite_index_free(p); }
};
struct Docs {
    hnsw_lite_collection* p = nullptr;
    ~Docs() { hnsw_lite_collection_free(p); }
};

std::string taken(char* s) {
    const std::string out = s ? s : "(null)";
    hnsw_lite_string_free(s);
    return out;
}
std::string call(hnsw_lite_index* x, const char* op, const char* args = nullptr) {
    char* out = nullptr;
    return hnsw_lite_index_call(x, op, args, &out) == HNSW_LITE_OK ? taken(out) : std::string("! ") + hnsw_lite_last_error();
}
std::string call(hnsw_lite_collection* x, const char* op, const char* args = nullptr) {
    char* out = nullptr;
    return hnsw_lite_collection_call(x, op, args, &out) == HNSW_LITE_OK ? taken(out) : std::string("! ") + hnsw_lite_last_error();
}
bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

}  // namespace

TEST(c_api, ca01_indexes) {
    CHECK(hnsw_lite_abi_version() == HNSW_LITE_C_ABI_VERSION && std::string(hnsw_lite_version()).size() >= 5);
    std::mt19937 rng(8301);
    std::normal_distribution<float> g;
    const std::size_t n = 500, d = 12;
    std::vector<float> data(n * d);
    for (float& x : data) x = g(rng);
    std::vector<std::uint64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 1);
    for (const hnsw_lite_kind kind : {HNSW_LITE_HNSW, HNSW_LITE_FLAT}) {
        Index x;
        CHECK(hnsw_lite_index_create(kind, d, HNSW_LITE_L2, nullptr, &x.p) == HNSW_LITE_OK && hnsw_lite_index_dim(x.p) == d && hnsw_lite_index_size(x.p) == 0);
        std::string md = "[";
        for (std::size_t i = 0; i < n; ++i) md += (i ? "," : "") + (i == 7 ? std::string("null") : "{\"m\":" + std::to_string(i % 3) + "}");
        CHECK(hnsw_lite_index_add_batch(x.p, ids.data(), data.data(), n, d, (md + "]").c_str(), 2) == HNSW_LITE_OK && hnsw_lite_index_size(x.p) == n);
        // The same answers as from C++.
        HnswIndex h(d, Metric::L2);
        FlatIndex f(d, Metric::L2);
        if (kind == HNSW_LITE_HNSW) h.add_batch(ids, data, 2);
        else f.add_batch(ids, data);
        const auto want = [&](std::span<const float> q) { return kind == HNSW_LITE_HNSW ? h.search(q, 5) : f.search(q, 5); };
        std::vector<std::uint64_t> found(20 * 5);
        std::vector<float> distances(20 * 5);
        std::vector<std::size_t> counts(20);
        CHECK(hnsw_lite_index_search_batch(x.p, data.data(), 20, d, 5, 0, nullptr, 2, found.data(), distances.data(), counts.data()) == HNSW_LITE_OK);
        for (std::size_t q = 0; q < 20; ++q) {
            const std::span<const float> query(data.data() + q * d, d);
            const auto w = want(query);
            std::uint64_t one[5];
            float dist[5];
            std::size_t count = 0;
            CHECK(hnsw_lite_index_search(x.p, query.data(), d, 5, 0, "", one, dist, &count) == HNSW_LITE_OK && count == 5 && counts[q] == 5);
            for (std::size_t i = 0; i < 5; ++i) CHECK(one[i] == w[i].id && dist[i] == w[i].distance && found[q * 5 + i] == w[i].id && distances[q * 5 + i] == w[i].distance);
        }
        std::uint64_t some[600];
        float dist[600];
        std::size_t count = 0;
        CHECK(hnsw_lite_index_search(x.p, data.data(), d, 600, 0, R"({"filter":{"m":1}})", some, dist, &count) == HNSW_LITE_OK && count == 166);
        CHECK(hnsw_lite_index_search(x.p, data.data(), d, 0, 0, nullptr, nullptr, nullptr, &count) == HNSW_LITE_OK && count == 0);
        // One vector at a time.
        const float v[12] = {1};
        std::int32_t yes = -1;
        CHECK(hnsw_lite_index_add(x.p, 9999, v, d, R"({"m":7})") == HNSW_LITE_OK && hnsw_lite_index_add(x.p, 9999, v, d, nullptr) == HNSW_LITE_INVALID_ARGUMENT);
        CHECK(hnsw_lite_index_contains(x.p, 9999, &yes) == HNSW_LITE_OK && yes == 1 && hnsw_lite_index_contains(x.p, 8888, &yes) == HNSW_LITE_OK && yes == 0);
        float back[12] = {};
        CHECK(hnsw_lite_index_get_vector(x.p, 9999, back, d, &yes) == HNSW_LITE_OK && yes == 1 && back[0] == 1 && hnsw_lite_index_get_vector(x.p, 8888, back, d, &yes) == HNSW_LITE_OK && yes == 0);
        char* text = nullptr;
        CHECK(hnsw_lite_index_get_metadata(x.p, 9999, &text) == HNSW_LITE_OK && taken(text) == R"({"m":7})");
        CHECK(hnsw_lite_index_get_metadata(x.p, 8888, &text) == HNSW_LITE_OK && text == nullptr);
        CHECK(hnsw_lite_index_set_metadata(x.p, 9999, R"({"m":null,"t":["a"]})", &yes) == HNSW_LITE_OK && yes == 1 && hnsw_lite_index_set_metadata(x.p, 8888, "{}", nullptr) == HNSW_LITE_OK);
        CHECK(hnsw_lite_index_upsert(x.p, 9999, v, d, nullptr) == HNSW_LITE_OK && hnsw_lite_index_get_metadata(x.p, 9999, &text) == HNSW_LITE_OK && taken(text) == R"({"t":["a"]})");  // without metadata: kept
        CHECK(hnsw_lite_index_upsert(x.p, 9999, v, d, "{}") == HNSW_LITE_OK && hnsw_lite_index_get_metadata(x.p, 9999, &text) == HNSW_LITE_OK && taken(text) == "{}");
        CHECK(hnsw_lite_index_remove(x.p, 9999, &yes) == HNSW_LITE_OK && yes == 1 && hnsw_lite_index_remove(x.p, 9999, &yes) == HNSW_LITE_OK && yes == 0 && hnsw_lite_index_remove(x.p, 9999, nullptr) == HNSW_LITE_OK);
        CHECK(hnsw_lite_index_add_batch(x.p, nullptr, nullptr, 0, d, nullptr, 0) == HNSW_LITE_OK && hnsw_lite_index_search_batch(x.p, nullptr, 0, d, 5, 0, nullptr, 0, nullptr, nullptr, nullptr) == HNSW_LITE_OK);
        // The rest, by name.
        CHECK(call(x.p, "count_where", R"({"filter":{"m":0}})") == R"({"count":167})" && call(x.p, "remove_where", R"({"filter":{"m":0}})") == R"({"removed":167})" && call(x.p, "set_metadata_where", R"({"filter":{"m":1},"metadata":{"m":5}})") == R"({"changed":166})");
        CHECK(has(call(x.p, "facets", R"({"fields":["m"]})"), R"({"value":5,"count":166})") && has(call(x.p, "scan", R"({"limit":1})"), R"({"records":[{"id":2,"vector":[)") && has(call(x.p, "rebuild", R"({"retrain":false})"), "\"kept\":333"));
        CHECK(has(call(x.p, "info"), kind == HNSW_LITE_HNSW ? "\"kind\":\"hnsw\"" : "\"kind\":\"flat\"") && has(call(x.p, "health", R"({"recall_sample":20})"), "\"recall\":"));
        CHECK(has(call(x.p, "train_codec"), "! ") && has(call(x.p, "checkpoint"), "! ") && has(call(x.p, "fly"), "! unknown operation \"fly\"") && has(call(x.p, "info", R"({"x":1})"), "! "));
        CHECK(has(call(x.p, "create_payload_index", R"({"field":"m"})"), "! "));  // an integer field
        if (kind == HNSW_LITE_HNSW) CHECK(has(call(x.p, "compact"), "\"kept\":333") && has(call(x.p, "reorder"), "\"kept\":333") && has(call(x.p, "upkeep", R"({"max_nodes":5})"), "\"complete\":"));
        else CHECK(has(call(x.p, "train_lists"), "! ") && has(call(x.p, "compact"), "! "));
    }
}

TEST(c_api, ca02_whatever_goes_wrong) {
    Index x;
    const float v[3] = {1, 2, 3};
    std::uint64_t ids[2] = {1, 2};
    float dist[2];
    std::size_t count = 77;
    std::int32_t yes = 5;
    char* text = nullptr;
    const auto bad = [](hnsw_lite_status s, hnsw_lite_status want, const char* why) {
        if (s == want && has(hnsw_lite_last_error(), why)) return true;
        std::printf("        status %d, \"%s\"\n", int(s), hnsw_lite_last_error());
        return false;
    };
    CHECK(bad(hnsw_lite_index_create(HNSW_LITE_HNSW, 3, HNSW_LITE_L2, nullptr, nullptr), HNSW_LITE_INVALID_ARGUMENT, "out is null"));
    CHECK(bad(hnsw_lite_index_create(7, 3, HNSW_LITE_L2, nullptr, &x.p), HNSW_LITE_INVALID_ARGUMENT, "kind"));
    CHECK(bad(hnsw_lite_index_create(HNSW_LITE_HNSW, 3, 9, nullptr, &x.p), HNSW_LITE_INVALID_ARGUMENT, "metric"));
    CHECK(bad(hnsw_lite_index_create(HNSW_LITE_HNSW, 0, HNSW_LITE_L2, nullptr, &x.p), HNSW_LITE_INVALID_ARGUMENT, ""));
    CHECK(bad(hnsw_lite_index_create(HNSW_LITE_HNSW, 3, HNSW_LITE_L2, "{\"M\":1}", &x.p), HNSW_LITE_INVALID_ARGUMENT, "M"));
    CHECK(bad(hnsw_lite_index_create(HNSW_LITE_HNSW, 3, HNSW_LITE_L2, "{\"M\":", &x.p), HNSW_LITE_INVALID_ARGUMENT, "JSON, at byte 5"));
    CHECK(x.p == nullptr);
    for (const hnsw_lite_metric m : {HNSW_LITE_COSINE, HNSW_LITE_INNER_PRODUCT, HNSW_LITE_L1, HNSW_LITE_HAMMING}) {
        Index y;
        CHECK(hnsw_lite_index_create(HNSW_LITE_FLAT, 3, m, nullptr, &y.p) == HNSW_LITE_OK);
    }
    CHECK(hnsw_lite_index_create(HNSW_LITE_HNSW, 3, HNSW_LITE_L2, nullptr, &x.p) == HNSW_LITE_OK);
    CHECK(bad(hnsw_lite_index_add(nullptr, 1, v, 3, nullptr), HNSW_LITE_INVALID_ARGUMENT, "index is null") && bad(hnsw_lite_index_add(x.p, 1, nullptr, 3, nullptr), HNSW_LITE_INVALID_ARGUMENT, "vector is null"));
    CHECK(bad(hnsw_lite_index_add(x.p, 1, v, 2, nullptr), HNSW_LITE_INVALID_ARGUMENT, "") && bad(hnsw_lite_index_add(x.p, 1, v, 3, "{\"a\":{}}"), HNSW_LITE_INVALID_ARGUMENT, "metadata.a"));
    CHECK(bad(hnsw_lite_index_add_batch(x.p, ids, v, 2, 2, nullptr, 0), HNSW_LITE_INVALID_ARGUMENT, "dim is 2") && bad(hnsw_lite_index_add_batch(x.p, nullptr, v, 1, 3, nullptr, 0), HNSW_LITE_INVALID_ARGUMENT, "ids is null"));
    CHECK(bad(hnsw_lite_index_add_batch(x.p, ids, v, SIZE_MAX / 2, 3, nullptr, 0), HNSW_LITE_INVALID_ARGUMENT, "beyond any memory"));
    CHECK(bad(hnsw_lite_index_add_batch(x.p, ids, v, 1, 3, "{}", 0), HNSW_LITE_INVALID_ARGUMENT, "array of 1") && bad(hnsw_lite_index_add_batch(x.p, ids, v, 1, 3, "[{},{}]", 0), HNSW_LITE_INVALID_ARGUMENT, "array of 1"));
    CHECK(hnsw_lite_index_size(x.p) == 0 && hnsw_lite_index_size(nullptr) == 0 && hnsw_lite_index_dim(nullptr) == 0 && hnsw_lite_collection_size(nullptr) == 0);
    CHECK(hnsw_lite_index_add(x.p, 1, v, 3, nullptr) == HNSW_LITE_OK);
    CHECK(bad(hnsw_lite_index_search(x.p, v, 3, 2, 0, nullptr, nullptr, dist, &count), HNSW_LITE_INVALID_ARGUMENT, "ids is null") && bad(hnsw_lite_index_search(x.p, v, 3, 2, 0, nullptr, ids, nullptr, &count), HNSW_LITE_INVALID_ARGUMENT, "distances is null"));
    CHECK(bad(hnsw_lite_index_search(x.p, v, 3, 2, 0, nullptr, ids, dist, nullptr), HNSW_LITE_INVALID_ARGUMENT, "count is null") && bad(hnsw_lite_index_search(x.p, nullptr, 3, 2, 0, nullptr, ids, dist, &count), HNSW_LITE_INVALID_ARGUMENT, "query is null"));
    CHECK(bad(hnsw_lite_index_search(x.p, v, 2, 2, 0, nullptr, ids, dist, &count), HNSW_LITE_INVALID_ARGUMENT, "dim is 2; the index's vectors have 3 values") && bad(hnsw_lite_index_search(x.p, v, 3, 2, 0, "{\"flter\":{}}", ids, dist, &count), HNSW_LITE_INVALID_ARGUMENT, "\"flter\""));
    CHECK(bad(hnsw_lite_index_search_batch(x.p, v, 1, 3, 2, 0, "{\"diversity\":0.5}", 0, ids, dist, &count), HNSW_LITE_INVALID_ARGUMENT, "single searches") && bad(hnsw_lite_index_search_batch(x.p, v, 1, 3, 2, 0, nullptr, 0, ids, dist, nullptr), HNSW_LITE_INVALID_ARGUMENT, "counts"));
    CHECK(count == 77 && ids[0] == 1);  // a call that fails leaves its results alone
    CHECK(bad(hnsw_lite_index_contains(x.p, 1, nullptr), HNSW_LITE_INVALID_ARGUMENT, "found") && bad(hnsw_lite_index_get_vector(x.p, 1, dist, 2, &yes), HNSW_LITE_INVALID_ARGUMENT, "dim") && bad(hnsw_lite_index_get_vector(x.p, 1, nullptr, 3, &yes), HNSW_LITE_INVALID_ARGUMENT, "vector"));
    CHECK(yes == 5 && bad(hnsw_lite_index_get_metadata(x.p, 1, nullptr), HNSW_LITE_INVALID_ARGUMENT, "metadata") && bad(hnsw_lite_index_set_metadata(x.p, 1, nullptr, nullptr), HNSW_LITE_INVALID_ARGUMENT, "metadata"));
    CHECK(bad(hnsw_lite_index_call(x.p, nullptr, nullptr, &text), HNSW_LITE_INVALID_ARGUMENT, "operation") && bad(hnsw_lite_index_call(x.p, "info", nullptr, nullptr), HNSW_LITE_INVALID_ARGUMENT, "result") && text == nullptr);
    CHECK(bad(hnsw_lite_index_call(x.p, "checkpoint", nullptr, &text), HNSW_LITE_NOT_POSSIBLE, "durable") && bad(hnsw_lite_metrics(nullptr), HNSW_LITE_INVALID_ARGUMENT, "text"));
    // Files.
    const Dir dir;
    CHECK(bad(hnsw_lite_index_load(nullptr, 0, &x.p), HNSW_LITE_INVALID_ARGUMENT, "path is null") && bad(hnsw_lite_index_load("", 0, &x.p), HNSW_LITE_INVALID_ARGUMENT, "path is empty"));
    CHECK(bad(hnsw_lite_index_load((dir / "none").c_str(), 0, &x.p), HNSW_LITE_FAILED, "none") && bad(hnsw_lite_index_save(x.p, (dir / "no/such/dir.idx").c_str()), HNSW_LITE_FAILED, ""));
    std::ofstream(dir / "junk", std::ios::binary) << std::string(100, 'x');
    CHECK(bad(hnsw_lite_index_load((dir / "junk").c_str(), 0, &x.p), HNSW_LITE_BAD_FILE, "junk") && bad(hnsw_lite_collection_load((dir / "junk").c_str(), nullptr), HNSW_LITE_INVALID_ARGUMENT, "out"));
    Docs c;
    CHECK(bad(hnsw_lite_collection_load((dir / "junk").c_str(), &c.p), HNSW_LITE_BAD_FILE, "") && bad(hnsw_lite_collection_open(nullptr, "{\"dim\":\"x\"}", &c.p), HNSW_LITE_INVALID_ARGUMENT, "options.dim"));
    CHECK(bad(hnsw_lite_collection_open("", nullptr, &c.p), HNSW_LITE_INVALID_ARGUMENT, "path") && c.p == nullptr && bad(hnsw_lite_collection_call(nullptr, "info", nullptr, &text), HNSW_LITE_INVALID_ARGUMENT, "collection is null"));
    CHECK(hnsw_lite_collection_open(nullptr, nullptr, &c.p) == HNSW_LITE_OK && hnsw_lite_collection_save(c.p, (dir / "c.col").c_str()) == HNSW_LITE_OK);
    CHECK(bad(hnsw_lite_index_load((dir / "c.col").c_str(), 0, &x.p), HNSW_LITE_INVALID_ARGUMENT, "collection"));
    // A long message is cut between characters; each thread has its own.
    std::string longest = "{\"";
    for (int i = 0; i < 1500; ++i) longest += "\xE2\x82\xAC";
    CHECK(hnsw_lite_index_call(x.p, "info", (longest + "\":1}").c_str(), &text) == HNSW_LITE_INVALID_ARGUMENT);
    const std::string cut = hnsw_lite_last_error();
    CHECK(cut.size() > 1000 && cut.size() < 1024 && cut.substr(cut.size() - 3) == "\xE2\x82\xAC");
    std::string other = "x";
    std::thread([&] { other = hnsw_lite_last_error(); }).join();
    CHECK(other.empty() && cut == hnsw_lite_last_error());
    hnsw_lite_string_free(nullptr);
    hnsw_lite_index_free(nullptr);
    hnsw_lite_collection_free(nullptr);
    // Out of memory is a status like any other.
    std::size_t failures = 0;
    for (long i = 0; i < 400; ++i) {
        alloc_hook::fail_after(i);
        const hnsw_lite_status s = hnsw_lite_index_upsert(x.p, 5, v, 3, "{\"name\":\"a string too long to be stored in place\"}");
        alloc_hook::disarm();
        CHECK(s == HNSW_LITE_OK || s == HNSW_LITE_OUT_OF_MEMORY);
        failures += s != HNSW_LITE_OK;
        if (s == HNSW_LITE_OK && failures) break;
    }
    CHECK(failures > 5 || !HNSW_ALLOC_HOOK);
}

TEST(c_api, ca03_files_and_directories) {
    const Dir dir;
    const float v[2] = {3, 4};
    std::int32_t yes = 0;
    for (const hnsw_lite_kind kind : {HNSW_LITE_HNSW, HNSW_LITE_FLAT}) {
        const std::string name = kind == HNSW_LITE_HNSW ? "h" : "f";
        {
            Index x;
            CHECK(hnsw_lite_index_open((dir / name.c_str()).c_str(), kind, 2, HNSW_LITE_L2, R"({"durability":"synced"})", &x.p) == HNSW_LITE_OK);
            CHECK(hnsw_lite_index_add(x.p, 1, v, 2, R"({"a":1})") == HNSW_LITE_OK && has(call(x.p, "checkpoint"), "\"lsn\":") && hnsw_lite_index_add(x.p, 2, v, 2, nullptr) == HNSW_LITE_OK);
            Index y;
            CHECK(hnsw_lite_index_open((dir / name.c_str()).c_str(), kind, 2, HNSW_LITE_L2, nullptr, &y.p) == HNSW_LITE_FAILED);  // in use
            CHECK(hnsw_lite_index_save(x.p, (dir / "plain.idx").c_str()) == HNSW_LITE_OK && hnsw_lite_index_save_mapped(x.p, (dir / "mapped.idx").c_str()) == HNSW_LITE_OK);
        }
        Index x, plain, mapped;
        CHECK(hnsw_lite_index_open((dir / name.c_str()).c_str(), kind, 3, HNSW_LITE_L2, nullptr, &x.p) == HNSW_LITE_INVALID_ARGUMENT && hnsw_lite_index_load((dir / name.c_str()).c_str(), 0, &x.p) == HNSW_LITE_INVALID_ARGUMENT);
        CHECK(hnsw_lite_index_open((dir / name.c_str()).c_str(), kind, 2, HNSW_LITE_L2, nullptr, &x.p) == HNSW_LITE_OK && hnsw_lite_index_size(x.p) == 2 && has(call(x.p, "info"), "\"durable\":true"));
        CHECK(hnsw_lite_index_load((dir / "plain.idx").c_str(), 0, &plain.p) == HNSW_LITE_OK && hnsw_lite_index_size(plain.p) == 2 && hnsw_lite_index_contains(plain.p, 2, &yes) == HNSW_LITE_OK && yes);
        CHECK(hnsw_lite_index_load((dir / "mapped.idx").c_str(), 1, &mapped.p) == HNSW_LITE_OK && hnsw_lite_index_size(mapped.p) == 2 && hnsw_lite_index_add(mapped.p, 3, v, 2, nullptr) == HNSW_LITE_NOT_POSSIBLE);
    }
    {
        Docs c;
        CHECK(hnsw_lite_collection_open((dir / "c").c_str(), R"({"dim":2,"maintenance":"manual"})", &c.p) == HNSW_LITE_OK);
        CHECK(call(c.p, "upsert", R"({"documents":[{"id":1,"vector":[1,0],"text":"caf\u00e9"},{"id":2,"text":"tea"}]})") == R"({"added":2,"replaced":0})" && hnsw_lite_collection_size(c.p) == 2);
        CHECK(hnsw_lite_collection_save(c.p, (dir / "c.col").c_str()) == HNSW_LITE_OK && hnsw_lite_collection_save(nullptr, "x") == HNSW_LITE_INVALID_ARGUMENT);
    }
    Docs again, file;
    CHECK(hnsw_lite_collection_open((dir / "c").c_str(), R"({"dim":2,"maintenance":"manual"})", &again.p) == HNSW_LITE_OK && has(call(again.p, "search", R"({"text":"café","with_text":true})"), "\"text\":\"café\""));
    CHECK(has(call(again.p, "info"), "\"log\":{\"bytes\":") && has(call(again.p, "checkpoint"), "\"lsn\":") && hnsw_lite_collection_load((dir / "c.col").c_str(), &file.p) == HNSW_LITE_OK && hnsw_lite_collection_size(file.p) == 2);
}

TEST(c_api, ca04_metrics) {
    Index x;
    const float v[2] = {3, 4};
    std::uint64_t id;
    float dist;
    std::size_t count;
    CHECK(hnsw_lite_index_create(HNSW_LITE_HNSW, 2, HNSW_LITE_L2, nullptr, &x.p) == HNSW_LITE_OK && hnsw_lite_index_observe(x.p, "c-index", 1) == HNSW_LITE_OK);
    CHECK(hnsw_lite_index_add(x.p, 1, v, 2, nullptr) == HNSW_LITE_OK && hnsw_lite_index_search(x.p, v, 2, 1, 0, nullptr, &id, &dist, &count) == HNSW_LITE_OK);
    CHECK(hnsw_lite_index_observe(x.p, nullptr, 0) == HNSW_LITE_OK && hnsw_lite_index_add(x.p, 2, v, 2, nullptr) == HNSW_LITE_OK && hnsw_lite_index_observe(nullptr, "x", 0) == HNSW_LITE_INVALID_ARGUMENT);
    Docs c;
    CHECK(hnsw_lite_collection_open(nullptr, nullptr, &c.p) == HNSW_LITE_OK && hnsw_lite_collection_observe(c.p, "c-docs", 0) == HNSW_LITE_OK && hnsw_lite_collection_observe(nullptr, "x", 0) == HNSW_LITE_INVALID_ARGUMENT);
    CHECK(has(call(c.p, "upsert", R"({"document":{"id":1,"text":"a"}})"), "added"));
    char* text = nullptr;
    CHECK(hnsw_lite_metrics(&text) == HNSW_LITE_OK);
    const std::string page = taken(text);
    CHECK(has(page, R"(hnsw_lite_operations_total{index="c-index",kind="hnsw",operation="add",outcome="ok"} 1)") && has(page, "hnsw_lite_search_recall_count{index=\"c-index\",kind=\"hnsw\"} 1") && has(page, "index=\"c-docs\""));
}

TEST(c_api, ca05_every_kind_and_every_operation) {
    const Dir dir;
    const float v[4] = {1, 2, 3, 4};
    const std::uint64_t ids[2] = {1, 2};
    for (const hnsw_lite_kind kind : {HNSW_LITE_HNSW, HNSW_LITE_FLAT}) {
        Index x, copy;
        CHECK(hnsw_lite_index_create(kind, 2, HNSW_LITE_L2, R"({"quantization":{"codec":"float16"}})", &x.p) == HNSW_LITE_OK);
        // Nothing at all: no arrays are needed.
        std::size_t count = 9;
        CHECK(hnsw_lite_index_add_batch(x.p, nullptr, nullptr, 0, 2, nullptr, 0) == HNSW_LITE_OK && hnsw_lite_index_search(x.p, v, 2, 0, 0, nullptr, nullptr, nullptr, &count) == HNSW_LITE_OK && count == 0);
        std::size_t counts[2] = {9, 9};
        CHECK(hnsw_lite_index_search_batch(x.p, nullptr, 0, 2, 5, 0, nullptr, 0, nullptr, nullptr, nullptr) == HNSW_LITE_OK);
        CHECK(hnsw_lite_index_search_batch(x.p, v, 2, 2, 0, 0, nullptr, 0, nullptr, nullptr, counts) == HNSW_LITE_OK && counts[0] == 0 && counts[1] == 0);
        CHECK(hnsw_lite_index_add_batch(x.p, ids, v, 2, 2, R"([null,{"g":"a"}])", 0) == HNSW_LITE_OK);
        std::uint64_t found[2];
        float distances[2];
        CHECK(hnsw_lite_index_search(x.p, v, 2, 2, 50, R"({"strategy":"exact"})", found, distances, &count) == HNSW_LITE_OK && count == 2 && found[0] == 1 && distances[1] == 8);
        CHECK(hnsw_lite_index_search_batch(x.p, v, 2, 2, 1, 50, nullptr, 0, found, distances, counts) == HNSW_LITE_OK && counts[1] == 1 && found[0] == 1 && found[1] == 2);
        char* text = nullptr;
        std::int32_t yes = 5;
        CHECK(hnsw_lite_index_get_metadata(x.p, 2, &text) == HNSW_LITE_OK && taken(text) == R"({"g":"a"})" && hnsw_lite_index_get_metadata(x.p, 3, &text) == HNSW_LITE_OK && text == nullptr);
        CHECK(hnsw_lite_index_set_metadata(x.p, 1, R"({"g":"b"})", nullptr) == HNSW_LITE_OK && hnsw_lite_index_set_metadata(x.p, 3, "{}", &yes) == HNSW_LITE_OK && yes == 0);
        CHECK(call(x.p, "create_payload_index", R"({"field":"g"})") == "{}" && call(x.p, "count_where", R"({"filter":{"g":"b"}})") == R"({"count":1})" && has(call(x.p, "scan", R"({"filter":{"g":{"$exists":true}},"after":1})"), R"("next":null)") && has(call(x.p, "nothing"), "unknown operation"));
        CHECK(hnsw_lite_index_save_mapped(x.p, (dir / "m.idx").c_str()) == HNSW_LITE_OK && hnsw_lite_index_save_mapped(x.p, "") == HNSW_LITE_INVALID_ARGUMENT && hnsw_lite_index_save_mapped(nullptr, "x") == HNSW_LITE_INVALID_ARGUMENT);
        CHECK(hnsw_lite_index_load((dir / "m.idx").c_str(), 1, &copy.p) == HNSW_LITE_OK && hnsw_lite_index_size(copy.p) == 2 && hnsw_lite_index_save(copy.p, (dir / "o.idx").c_str()) == HNSW_LITE_OK);
        CHECK(call(copy.p, "remove_where", R"({"filter":{}})").rfind("! ", 0) == 0);
    }
}
