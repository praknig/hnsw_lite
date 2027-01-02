/**
 * @file test_json.cpp
 * @brief Tests of the group "json": the JSON reader and writer, and settings, documents,
 *        filters and results as JSON (run: test_comprehensive --group json).
 */
#include "helpers.h"
#include "json.h"
#include "json_api.h"

namespace {

using J = json::Value;

bool refused(const std::string& text) {
    try {
        (void)J::parse(text);
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

/// What a call answers, or "! " and the reason it is refused.
std::string ask(Collection& c, const char* operation, const std::string& arguments = "") {
    try {
        return json::call(c, operation, arguments.empty() ? J() : J::parse(arguments));
    } catch (const std::exception& e) {
        return std::string("! ") + e.what();
    }
}
bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

Collection make(const std::string& options) { return Collection(json::collection_options(J::parse(options))); }

}  // namespace

TEST(json, js01_reading) {
    const J v = J::parse(" { \"a\" : [ 1 , -2.5e2, 0 ], \"b\":{\"c\":null,\"d\":true,\"e\":false}, \"s\":\"x\\n\\\"\\\\\\/\\b\\f\\r\\t\\u00e9\\ud83d\\ude00\xC3\xA9\" }\n");
    CHECK(v.find("a")->numbers("a") == (std::vector<double>{1, -250, 0}) && v.find("a")->floats("a") == (std::vector<float>{1, -250, 0}));
    CHECK((*v.find("a"))[0].integer("") == 1 && (*v.find("a"))[1].type() == J::Type::Int);
    CHECK(v.find("b")->find("c")->is_null() && v.find("b")->find("d")->boolean("") && !v.find("b")->find("e")->boolean("") && !v.find("z"));
    CHECK(v.find("s")->string("") == "x\n\"\\/\b\f\r\t\xC3\xA9\xF0\x9F\x98\x80\xC3\xA9");
    CHECK(J::parse("[]").size() == 0 && J::parse("{}").object("").empty() && J::parse("[[],{}]").size() == 2);
    // Numbers.
    CHECK(J::parse("9223372036854775807").integer("") == INT64_MAX && J::parse("-9223372036854775808").integer("") == INT64_MIN);
    CHECK(J::parse("18446744073709551615").whole("") == UINT64_MAX && J::parse("18446744073709551615").type() == J::Type::UInt && J::parse("9223372036854775808").whole("") == (1ull << 63));
    CHECK(J::parse("18446744073709551616").type() == J::Type::Double && J::parse("-9223372036854775809").number("") == -9223372036854775808.0);
    CHECK(J::parse("0.1").number("") == 0.1 && J::parse("1.7976931348623157e308").number("") == 1.7976931348623157e308 && J::parse("5e-324").number("") == 5e-324);
    CHECK(J::parse("1e-400").number("") == 0 && J::parse("-0").number("") == 0 && J::parse("0.0000001E+7").number("") == 1.0);
    CHECK(J::parse("5.0").integer("") == 5 && J::parse("5.0").whole("") == 5 && J::parse("1e3").integer("") == 1000);
    CHECK(refused("1e999") && refused("-1e999") && refused("1" + std::string(400, '0')));
    // Large integers keep every digit, also in arrays.
    const J big = J::parse("[1, 2.5, 18446744073709551615, 9007199254740993]");
    CHECK(big.size() == 4 && big[0].integer("") == 1 && big[1].number("") == 2.5 && big[2].whole("") == UINT64_MAX && big[3].integer("") == 9007199254740993);
    CHECK(big.numbers("").size() == 4 && J::parse("[1,\"a\"]")[1].string("") == "a");
    // Everything that is not JSON.
    for (const char* bad : {"", " ", "nul", "tru", "True", "nan", "NaN", "Infinity", "-", "+1", "01", "-01", "1.", ".5", "1e", "1e+", "0x10", "1 2", "[", "[1", "[1,", "[1,]", "[,1]", "[1 2]", "{", "{\"a\"", "{\"a\":",
                            "{\"a\":1", "{\"a\":1,}", "{a:1}", "{'a':1}", "{\"a\" 1}", "{1:2}", "\"", "\"a", "\"\\", "\"\\x\"", "\"\\u12\"", "\"\\u12g4\"", "\"\n\"", "\"\t\"", "'a'", "// x\n1", "[1]]", "}", "{\"a\":1}x",
                            "{\"a\":1,\"a\":2}", "\"\xFF\"", "\"\xC3\"", "\"\xED\xA0\x80\"", "\"\xC0\x80\"", "\"\xF5\x80\x80\x80\"", "\"\xE2\x82\"", "\xEF\xBB\xBF{}"})
        CHECK(refused(bad));
    CHECK(refused(std::string("[1]\0", 4)) && refused(std::string("\"a\0b\"", 5)));
    // A repeated key among many.
    std::string many = "{";
    for (int i = 0; i < 40; ++i) many += "\"k" + std::to_string(i) + "\":" + std::to_string(i) + ",";
    CHECK(J::parse(many + "\"z\":1}").object("").size() == 41 && refused(many + "\"k3\":1}") && refused(many + "\"k39\":1}"));
    // Half a surrogate pair (JavaScript can send one) is replaced.
    CHECK(J::parse("\"\\ud83d\"").string("") == "\xEF\xBF\xBD" && J::parse("\"\\ude00\"").string("") == "\xEF\xBF\xBD");
    CHECK(J::parse("\"\\ud83dx\"").string("") == "\xEF\xBF\xBDx" && J::parse("\"\\ud83d\\u0041\"").string("") == "\xEF\xBF\xBD" "A");
    // Depth: enough for the deepest filter, and no stack overflow.
    CHECK(!refused(std::string(500, '[') + std::string(500, ']')) && refused(std::string(100000, '[')) && refused(std::string(600, '[') + std::string(600, ']')));
    // The wrong kind, by name.
    try {
        (void)J::parse("\"x\"").number("options.ef");
        CHECK(false);
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()) == "options.ef: expected a number");
    }
    const J s = J::parse("\"x\""), n = J::parse("1.5");
    CHECK_THROWS_AS(std::invalid_argument, s.boolean(""));
    CHECK_THROWS_AS(std::invalid_argument, s.integer(""));
    CHECK_THROWS_AS(std::invalid_argument, s.whole(""));
    CHECK_THROWS_AS(std::invalid_argument, s.object(""));
    CHECK_THROWS_AS(std::invalid_argument, s.numbers(""));
    CHECK_THROWS_AS(std::invalid_argument, n.string(""));
    CHECK_THROWS_AS(std::invalid_argument, n.integer(""));
    CHECK_THROWS_AS(std::invalid_argument, n.whole(""));
    CHECK_THROWS_AS(std::invalid_argument, J::parse("-1").whole(""));
    CHECK_THROWS_AS(std::invalid_argument, J::parse("-1.0").whole(""));
    CHECK_THROWS_AS(std::invalid_argument, J::parse("1e30").integer(""));
    CHECK_THROWS_AS(std::invalid_argument, J::parse("[1,null]").numbers(""));
    CHECK_THROWS_AS(std::invalid_argument, J::parse("[1e39]").floats(""));
}

TEST(json, js02_writing) {
    CHECK(json::quote("a\"b\\c\n\t\x01\xFFz\xE2\x82\xAC") == "\"a\\\"b\\\\c\\n\\t\\u0001\xEF\xBF\xBDz\xE2\x82\xAC\"");
    CHECK(json::number(0.1) == "0.1" && json::number(0.1f) == "0.1" && json::number(std::nan("")) == "null" && json::number(std::numeric_limits<float>::infinity()) == "null");
    std::mt19937_64 rng(8201);
    for (int i = 0; i < 20000; ++i) {
        const std::uint64_t bits = rng();
        double d;
        std::memcpy(&d, &bits, 8);
        if (std::isfinite(d)) CHECK(J::parse(json::number(d)).number("") == d);
        const std::uint32_t half = static_cast<std::uint32_t>(bits);
        float f;
        std::memcpy(&f, &half, 4);
        if (std::isfinite(f)) CHECK(J::parse("[" + json::number(f) + "]").floats("")[0] == f);
    }
    // Any text survives, whatever its characters.
    for (int i = 0; i < 2000; ++i) {
        std::string s;
        for (std::size_t n = rng() % 20; n > 0; --n) {
            const unsigned c = unsigned(rng() % 0x110000);
            if (c >= 0xD800 && c < 0xE000) continue;
            if (c < 0x80) s += char(c);
            else if (c < 0x800) s += char(0xC0 | c >> 6), s += char(0x80 | (c & 63));
            else if (c < 0x10000) s += char(0xE0 | c >> 12), s += char(0x80 | (c >> 6 & 63)), s += char(0x80 | (c & 63));
            else s += char(0xF0 | c >> 18), s += char(0x80 | (c >> 12 & 63)), s += char(0x80 | (c >> 6 & 63)), s += char(0x80 | (c & 63));
        }
        CHECK(J::parse(json::quote(s)).string("") == s);
    }
    // Cut or changed anywhere, a document is read or refused, never more.
    const std::string good = "{\"a\":[1,2.5,\"x\\u00e9\",null,{\"b\":true}],\"c\":-1e-5}";
    for (std::size_t i = 0; i < good.size(); ++i) CHECK(refused(good.substr(0, i)));
    for (int i = 0; i < 20000; ++i) {
        std::string bad = good;
        for (int j = 0; j < 3; ++j) bad[rng() % bad.size()] = char(rng());
        (void)refused(bad);
    }
}

TEST(json, js03_filters) {
    Collection c = make(R"({"text":true,"schema":{"fields":{"price":"float","year":"int"}}})");
    std::mt19937 rng(8202);
    std::vector<Metadata> all;
    for (std::uint64_t i = 0; i < 400; ++i) {
        Document d;
        if (rng() % 5) d.metadata.set("lang", std::string(1, char('a' + rng() % 4)));
        if (rng() % 5) d.metadata.set("year", std::int64_t(2015 + rng() % 10));
        if (rng() % 5) d.metadata.set("price", double(rng() % 40) / 4);
        if (rng() % 5) d.metadata.set("ok", rng() % 2 == 0);
        if (rng() % 5) d.metadata.set_tags("tags", rng() % 2 ? std::vector<std::string>{"x", "y"} : std::vector<std::string>{"y", "z"});
        d.metadata.set("lat", double(rng() % 180) - 90).set("lon", double(rng() % 360) - 180);
        c.add(i, d);
        all.push_back(d.metadata);
    }
    const auto same = [&](const char* text, const Filter& f) {
        const std::size_t n = c.count_where(json::filter(J::parse(text)));
        if (n != c.count_where(f)) std::printf("        %s: %zu, not %zu\n", text, n, c.count_where(f));
        return n == c.count_where(f) && c.count_where(json::filter(J::parse(text)) && f) == n;
    };
    CHECK(same("{}", Filter::all()));
    CHECK(same(R"({"lang":"a"})", Filter::eq("lang", "a")));
    CHECK(same(R"({"lang":"a","year":2020})", Filter::eq("lang", "a") && Filter::eq("year", 2020)));
    CHECK(same(R"({"lang":["a","b"]})", Filter::in("lang", {std::string("a"), std::string("b")})));
    CHECK(same(R"({"year":[2016,2017.0]})", Filter::in("year", {2016, 2017})));
    CHECK(same(R"({"ok":[true]})", Filter::eq("ok", true)) && same(R"({"ok":[true,false]})", Filter::exists("ok")) && same(R"({"lang":[]})", !Filter::all()));
    CHECK(same(R"({"year":{"$gte":2018,"$lt":2022}})", Filter::ge("year", 2018) && Filter::lt("year", 2022)));
    CHECK(same(R"({"price":{"$gt":2.5,"$lte":7}})", Filter::gt("price", 2.5) && Filter::le("price", 7)));
    CHECK(same(R"({"lang":{"$eq":"a"}})", Filter::eq("lang", "a")) && same(R"({"lang":{"$ne":"a"}})", Filter::ne("lang", "a")));
    CHECK(same(R"({"lang":{"$in":["a","c"]}})", Filter::in("lang", {std::string("a"), std::string("c")})));
    CHECK(same(R"({"lang":{"$nin":["a","c"]}})", Filter::in("lang", {std::string("b"), std::string("d")})));
    CHECK(same(R"({"lang":{"$exists":true}})", Filter::exists("lang")) && same(R"({"lang":{"$exists":false}})", !Filter::exists("lang")));
    CHECK(same(R"({"tags":{"$has":"x"}})", Filter::has_tag("tags", "x")) && same(R"({"tags":{"$has_any":["x","z"]}})", Filter::has_any_tag("tags", {"x", "z"})) &&
          same(R"({"tags":{"$has_all":["x","y"]}})", Filter::has_all_tags("tags", {"x", "y"})));
    CHECK(same(R"({"$or":[{"lang":"a"},{"year":{"$gt":2022}},{"ok":true}]})", Filter::eq("lang", "a") || Filter::gt("year", 2022) || Filter::eq("ok", true)));
    CHECK(same(R"({"$and":[{"lang":"a"},{"$not":{"ok":true}}],"year":{"$gt":2016}})", Filter::eq("lang", "a") && !Filter::eq("ok", true) && Filter::gt("year", 2016)));
    CHECK(same(R"({"$geo_radius":{"lat_field":"lat","lon_field":"lon","lat":10,"lon":20,"meters":5000000}})", Filter::geo_radius("lat", "lon", 10, 20, 5e6)));
    CHECK(same(R"({"$geo_box":{"lat_field":"lat","lon_field":"lon","south":-10,"west":150,"north":40,"east":-150}})", Filter::geo_box("lat", "lon", -10, 150, 40, -150)));
    CHECK(json::filter(J::parse(R"({"d":{"$date":"2024-05-17"}})")).root().a.i == parse_date("2024-05-17") && json::filter(J::parse(R"({"d":{"$gte":{"$date":"2024-05-17"}}})")).root().a.i == parse_date("2024-05-17"));
    // A thousand conditions do not run into the depth limit.
    std::string wide = "{\"$or\":[";
    for (int i = 0; i < 1000; ++i) wide += (i ? "," : "") + std::string("{\"year\":") + std::to_string(i + 2016) + "}";
    CHECK(same((wide + "]}").c_str(), Filter::ge("year", 2016)));
    for (const char* bad : {"[]", "1", "null", R"({"a":null})", R"({"a":{}})", R"({"a":{"$near":1}})", R"({"$xor":[]})", R"({"$and":[]})", R"({"$or":{}})", R"({"a":{"$in":"x"}})", R"({"a":{"$eq":[1]}})", R"({"a":{"$has":1}})",
                            R"({"a":{"$has_any":"x"}})", R"({"a":{"$has_any":[1]}})", R"({"a":{"$exists":1}})", R"({"a":[1,[2]]})", R"({"a":{"b":1}})", R"({"$geo_radius":{"lat":1}})",
                            R"({"$geo_box":{"lat_field":"a","lon_field":"b","south":1,"west":1,"north":0,"east":1}})", R"({"$geo_radius":{"lat_field":"lat","lon_field":"lon","lat":10,"lon":20,"meters":5,"km":1}})",
                            R"({"d":{"$date":"yesterday"}})", R"({"d":{"$date":5}})", R"({"a":18446744073709551615})"})
        CHECK_THROWS_AS(std::invalid_argument, json::filter(J::parse(bad)));
}

TEST(json, js04_settings) {
    const CollectionOptions o = json::collection_options(J::parse(R"({"dim":32,"preset":"high_recall","metric":"l2","text":false,"sparse":true,"store_text":false,"ef":99,"string_ids":true,"tenant_field":"org",
        "hnsw":{"M":20,"quantization":{"codec":"sq8","rerank":false}},"schema":{"strict":true,"fields":{"org":"keyword","n":"int","_key":"keyword","_expires_at":"int"}},"bm25":{"stem":true,"avg_doc_length":50},"ttl":{"default_ms":1000},
        "vectors":[{"name":"t","dim":8,"metric":"ip","multi":true,"hnsw":{"M":8}}],"durability":{"mode":"synced","keep_snapshots":3,"group_interval_ms":7},"maintenance":"manual"})"));
    CHECK(o.dim == 32 && o.metric == Metric::L2 && !o.text && o.sparse && !o.store_text && o.ef == 99 && o.string_ids && o.tenant_field == "org");
    CHECK(o.hnsw.M == 20 && o.hnsw.ef_construction == 400 && o.hnsw.quantization.codec == CodecKind::SQ8 && !o.hnsw.quantization.rerank);  // (the preset's, where not given)
    CHECK(o.schema.mode() == SchemaMode::Strict && o.schema.fields().size() == 4 && o.bm25.stem && o.bm25.avg_doc_length == 50 && o.ttl.enabled && o.ttl.default_ms == 1000);
    CHECK(o.vectors.size() == 1 && o.vectors[0].name == "t" && o.vectors[0].multi && o.vectors[0].metric == Metric::InnerProduct && o.vectors[0].hnsw.M == 8);
    CHECK(o.durability.durability == Durability::Synced && o.durability.keep_snapshots == 3 && o.durability.group_interval.count() == 7 && o.maintenance.mode == Maintenance::Manual);
    CHECK(json::collection_options(J()).maintenance.mode == Maintenance::Background && json::collection_options(J::parse(R"({"durability":"buffered"})")).durability.durability == Durability::Buffered);
    CHECK(json::collection_options(J::parse(R"({"dim":8,"preset":"low_memory","hnsw":{"seed":7}})")).hnsw.quantization.codec == CodecKind::SQ8);
    CHECK(json::collection_options(J::parse(R"({"ttl":{"enabled":false}})")).ttl.enabled == false);
    for (const char* codec : {"none", "sq8", "binary", "pq", "float16", "bfloat16", "rabitq", "rabitq2", "rabitq4", "pq4"}) {
        const HnswParams p = json::hnsw_params(J::parse(std::string(R"({"quantization":{"codec":")") + codec + R"("}})"));
        CHECK(std::string(json::codec_name(p.quantization.codec)) == codec);
    }
    const auto s = json::index_settings(J::parse(R"({"M":9,"seed":3,"colocate_links":true,"repair_on_remove":false,"quantization":{"originals":"none"},"schema":{}})"), false);
    CHECK(s.hnsw.M == 9 && s.hnsw.seed == 3 && s.hnsw.colocate_links && !s.hnsw.repair_on_remove && s.hnsw.quantization.originals == OriginalsKind::None);
    const auto f = json::index_settings(J::parse(R"({"ivf":{"lists":5,"probes":2,"train_after":50},"quantization":{"codec":"pq4","pq_subspaces":4,"truncate_to":8,"rerank_factor":9,"train_after":1,"keep_full_vectors":true}})"), true);
    CHECK(f.ivf.lists == 5 && f.ivf.probes == 2 && f.quantization.pq_subspaces == 4 && f.quantization.rerank_factor == 9 && f.quantization.truncate_to == 8);
    for (const char* bad : {"[]", R"({"dimension":3})", R"({"dim":-1})", R"({"dim":1.5})", R"({"dim":"3"})", R"({"metric":"L2"})", R"({"metric":2})", R"({"preset":"fast"})", R"({"hnsw":{"m":4}})", R"({"hnsw":{"quantization":{"codec":"sq4"}}})",
                            R"({"text":1})", R"({"vectors":{}})", R"({"vectors":[{}]})", R"({"vectors":[{"name":"a","size":3}]})", R"({"schema":{"fields":{"a":"string"}}})", R"({"schema":{"fields":{"a":1}}})", R"({"schema":{"type":"x"}})",
                            R"({"durability":"always"})", R"({"durability":{"mode":1}})", R"({"maintenance":"never"})", R"({"bm25":{"language":"en"}})", R"({"ttl":{"ms":5}})", R"({"string_ids":"yes"})"})
        CHECK_THROWS_AS(std::invalid_argument, json::collection_options(J::parse(bad)));
    CHECK_THROWS_AS(std::invalid_argument, json::index_settings(J::parse(R"({"ivf":{}})"), false));
    CHECK_THROWS_AS(std::invalid_argument, json::index_settings(J::parse(R"({"M":4})"), true));
    try {
        (void)json::collection_options(J::parse(R"({"preset":"fast"})"));
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()) == "options.preset: \"fast\" is not one of balanced, high_recall, low_memory");
    }
    const SearchOptions so = json::search_options(J::parse(R"({"filter":{"a":1},"strategy":"acorn","target_recall":0.9,"probes":4,"diversity":0.5,"timeout_ms":1e300,"modifiers":{"multiply":"q"}})"));
    CHECK(so.filter && so.strategy == Strategy::ForceAcorn && so.target_recall == 0.9 && so.probes == 4 && so.diversity == 0.5 && so.deadline > std::chrono::steady_clock::now() + std::chrono::hours(1) && so.modifiers->multipliers[0].field == "q");
    CHECK_THROWS_AS(std::invalid_argument, json::search_options(J::parse(R"({"timeout_ms":-1})")));
    CHECK_THROWS_AS(std::invalid_argument, json::search_options(J::parse(R"({"ef":10})")));  // an argument of its own
}

TEST(json, js05_documents) {
    Collection c = make(R"({"dim":2,"metric":"l2","sparse":true,"maintenance":"manual","vectors":[{"name":"t","dim":2,"multi":true},{"name":"u","dim":1,"metric":"l2"}],"ttl":{},"schema":{"fields":{"p":"float","n":"int"}}})");
    CHECK(ask(c, "upsert", R"({"documents":[
        {"id":1,"vector":[1,2],"text":"hello world","sparse":{"indices":[3,9],"values":[0.5,1]},"vectors":{"t":[[1,0],[0,1]],"u":[7],"w":null},"metadata":{"p":5,"n":3.0,"k":"v","b":true,"tags":["x","y"],"gone":null,"when":{"$date":"1970-01-02"}},"expires_at":"2999-01-01"},
        {"id":2,"vector":[0.1,0.25],"vectors":{"t":[1,0]}},
        {"id":18446744073709551615,"text":"big"}]})") == R"({"added":3,"replaced":0})");
    // A whole number in a float field is a float, and the other way round.
    CHECK(c.get(std::uint64_t(1))->metadata.get("p")->type == FieldType::Float && c.get(std::uint64_t(1))->metadata.get("n")->type == FieldType::Int);
    CHECK(ask(c, "get", R"({"ids":[1,5,2]})") ==
          R"({"documents":[{"id":1,"vector":[1,2],"sparse":{"indices":[3,9],"values":[0.5,1]},"vectors":{"t":[[1,0],[0,1]],"u":[7]},"text":"hello world","metadata":{"b":true,"k":"v","n":3,"p":5.0,"tags":["x","y"],"when":86400000},"expires_at":)" +
              std::to_string(parse_date("2999-01-01")) + R"(},null,{"id":2,"vector":[0.1,0.25],"vectors":{"t":[[1,0]]},"text":"","metadata":{}}]})");
    CHECK(ask(c, "get", R"({"id":18446744073709551615,"with_vectors":false})") == R"({"documents":[{"id":18446744073709551615,"text":"big","metadata":{}}]})");
    CHECK(ask(c, "upsert", R"({"document":{"id":2,"text":"again"}})") == R"({"added":0,"replaced":1})");
    CHECK(has(ask(c, "add", R"({"document":{"id":2,"text":"again"}})"), "! ") && ask(c, "add", R"({"document":{"id":3,"text":"new"}})") == R"({"added":1})");
    // Nothing is stored if one document cannot be read; those before one that is refused are.
    CHECK(has(ask(c, "upsert", R"({"documents":[{"id":10,"text":"a"},{"id":11,"txt":"b"}]})"), "! documents[1]: unknown member \"txt\"") || has(ask(c, "upsert", R"({"documents":[{"id":10,"text":"a"},{"id":11,"txt":"b"}]})"), "documents[1]: unknown member \"txt\""));
    CHECK(!c.contains(std::uint64_t(10)));
    CHECK(has(ask(c, "upsert", R"({"documents":[{"id":10,"text":"a"},{"id":11,"vector":[1,2,3]}]})"), "(the 1 before it are stored)") && c.contains(std::uint64_t(10)));
    for (const char* bad : {"{}", R"({"documents":{}})", R"({"document":{"id":1},"documents":[]})", R"({"document":{"text":"x"}})", R"({"document":{"id":-1}})", R"({"document":{"id":1.5}})", R"({"document":{"id":true}})", R"({"document":{"id":"k"}})",
                            R"({"document":{"id":1,"vector":"x"}})", R"({"document":{"id":1,"vector":[1,"x"]}})", R"({"document":{"id":1,"sparse":{"indices":[1]}}})", R"({"document":{"id":1,"sparse":{"indices":[4294967296],"values":[1]}}})",
                            R"({"document":{"id":1,"sparse":{"indices":1,"values":[1]}}})", R"({"document":{"id":1,"vectors":{"t":[[1,0],[1]]}}})", R"({"document":{"id":1,"vectors":{"nope":[1]}}})", R"({"document":{"id":1,"metadata":{"a":{"b":1}}}})",
                            R"({"document":{"id":1,"metadata":{"a":[1]}}})", R"({"document":{"id":1,"metadata":[]}})", R"({"document":{"id":1,"expires_at":"soon"}})", R"({"document":{"id":1},"tenant":"a"})", R"({"document":{"id":1},"more":1})", "[]"})
        CHECK(has(ask(c, "upsert", bad), "! "));
    // Pages.
    CHECK(ask(c, "scan", R"({"limit":2,"with_vectors":false,"with_text":false,"with_metadata":false})") == R"({"documents":[{"id":1,"expires_at":)" + std::to_string(parse_date("2999-01-01")) + R"(},{"id":2}],"next":2})");
    CHECK(has(ask(c, "scan", R"({"after":10})"), R"("next":null)") && has(ask(c, "scan", R"({"filter":{"k":"v"}})"), "\"hello world\"") && has(ask(c, "scan", R"({"limit":0})"), "! "));
    CHECK(ask(c, "count") == R"({"count":5})" && ask(c, "count", R"({"filter":{"n":3}})") == R"({"count":1})");
    // Changing metadata, removing.
    CHECK(ask(c, "set_metadata", R"({"id":1,"metadata":{"p":6,"k":null}})") == R"({"changed":1})" && c.get(std::uint64_t(1))->metadata.get("p")->f == 6.0 && !c.get(std::uint64_t(1))->metadata.get("k"));
    CHECK(ask(c, "set_metadata", R"({"ids":[2,3,77],"metadata":{"g":1}})") == R"({"changed":2})" && ask(c, "set_metadata", R"({"filter":{"g":1},"metadata":{"g":2}})") == R"({"changed":2})");
    CHECK(has(ask(c, "set_metadata", R"({"id":1})"), "! ") && has(ask(c, "set_metadata", R"({"id":1,"filter":{},"metadata":{}})"), "! ") && has(ask(c, "set_metadata", R"({"metadata":{}})"), "! "));
    CHECK(ask(c, "remove", R"({"ids":[2,2,99]})") == R"({"removed":1})" && ask(c, "remove", R"({"id":3})") == R"({"removed":1})");
    // A filter that is null (a variable left unset) never means everything.
    CHECK(has(ask(c, "remove", R"({"filter":null})"), "! ") && has(ask(c, "remove"), "! ") && has(ask(c, "remove", R"({"ids":[1],"filter":{}})"), "! ") && c.size() == 3);
    CHECK(ask(c, "remove", R"({"filter":{"p":6}})") == R"({"removed":1})" && ask(c, "remove", R"({"filter":{}})") == R"({"removed":2})");
    CHECK(ask(c, "remove_expired") == R"({"removed":0})" && has(ask(c, "drop"), "! unknown operation") && json::reads_only("search") && !json::reads_only("upsert") && !json::reads_only("drop"));
}

TEST(json, js06_searches) {
    Collection c = make(R"({"dim":2,"metric":"l2","sparse":true,"maintenance":"manual","string_ids":true,"vectors":[{"name":"u","dim":1,"metric":"l2"}]})");
    std::string docs = "{\"documents\":[";
    for (int i = 0; i < 30; ++i)
        docs += (i ? "," : "") + std::string("{\"id\":\"k") + std::to_string(i) + "\",\"vector\":[" + std::to_string(i) + ",0],\"text\":\"word" + std::to_string(i % 3) + " common\",\"vectors\":{\"u\":[" + std::to_string(30 - i) + "]},\"sparse\":{\"indices\":[" + std::to_string(i % 4) +
                "],\"values\":[1]},\"metadata\":{\"g\":" + std::to_string(i % 5) + ",\"q\":" + std::to_string(i / 30.0) + "}}";
    CHECK(ask(c, "add", docs + "]}") == R"({"added":30})");
    const J hits = J::parse(ask(c, "search", R"({"vector":[4.2,0],"k":2,"with_metadata":true,"with_text":true})"));
    CHECK(!hits.find("stopped_early")->boolean("") && hits.find("hits")->size() == 2);
    const J first = (*hits.find("hits"))[0];
    CHECK(first.find("key")->string("") == "k4" && first.find("id")->whole("") == Collection::id_of("k4") && first.find("vector_rank")->integer("") == 1 && std::abs(first.find("vector_distance")->number("") - 0.04) < 1e-6);
    CHECK(first.find("metadata")->find("g")->integer("") == 4 && first.find("text")->string("") == "word1 common" && !first.find("base_score"));
    const std::string all = ask(c, "search", R"({"vector":[4,0],"text":"word1","sparse":{"indices":[1],"values":[2]},"vectors":{"u":[26]},"k":1,"fusion":"weighted","vector_weight":2,"text_weight":0.5,"sparse_weight":0.5,"vector_weights":{"u":3},"candidates":30,"ef":50,
        "filter":{"g":4},"diversity":0.9,"modifiers":{"multiply":[{"field":"q","min":0.1,"max":2,"missing":1}],"boost":{"when":{"g":4},"bonus":0.5},"decay":[{"field":"q","origin":0,"half_life":1,"shape":"linear","floor":0.5,"missing":1}],"pool":20},"timeout_ms":60000})");
    CHECK(has(all, R"("base_score":)") && has(all, R"("vectors":{"u":{"rank":)") && has(all, "\"text_rank\"") && !has(all, "\"sparse_rank\""));
    CHECK(has(ask(c, "search", R"({"sparse":{"indices":[1],"values":[2]},"k":1})"), R"("sparse_rank":1,"sparse_score":2})"));
    Collection large = make(R"({"dim":2,"metric":"l2","text":false,"maintenance":"manual"})");
    for (std::uint64_t i = 0; i < 1000; ++i) {
        Document d;
        d.vector = {float(i % 40), float(i / 40)};
        large.add(i, std::move(d));
    }
    CHECK(has(ask(large, "search", R"({"vector":[1,0],"k":200,"ef":400,"timeout_ms":0})"), R"("stopped_early":true)"));
    CHECK(has(ask(c, "search_groups", R"({"vector":[0,0],"group_by":"g","groups":2,"per_group":1})"), R"({"groups":[{"value":0,"hits":[{"id":)"));
    CHECK(has(ask(c, "recommend", R"({"positive":["k3"],"negative":["k20"],"k":1})"), R"("key":"k0")") && has(ask(c, "recommend", R"({"positive":["zz"]})"), "! recommend: unknown document \"zz\"") && has(ask(c, "recommend", "{}"), "! "));
    CHECK(ask(c, "facets", R"({"fields":["g",{"field":"q","ranges":[0.5],"distinct":true}],"filter":{"g":[1,2]}})") ==
          R"({"g":{"total":12,"missing":0,"values":[{"value":1,"count":6},{"value":2,"count":6}],"other":0},"q":{"total":12,"missing":0,"buckets":[{"from":null,"to":0.5,"count":6},{"from":0.5,"to":null,"count":6}],"distinct":12}})");
    CHECK(has(ask(c, "facets", R"({"fields":[{"field":"g","limit":1}],"ids":["k0","k1","k5","nope"]})"), R"("total":3)"));
    for (const char* bad : {R"({"fields":"g"})", R"({"fields":["g","g"]})", R"({"fields":["g"],"ids":[1],"filter":{}})", R"({"fields":[{}]})", R"({"fields":[{"field":"g","top":1}]})", "{}"}) CHECK(has(ask(c, "facets", bad), "! "));
    for (const char* bad : {"{}", R"({"vector":[1]})", R"({"vector":[1,0],"k":-1})", R"({"vector":[1,0],"K":1})", R"({"vector":[1,0],"fusion":"sum"})", R"({"vector":[1,0],"modifiers":{"decay":{"field":"q"}}})", R"({"vector":[1,0],"tenant":"a"})",
                            R"({"vector":[1,0],"modifiers":{"decay":{"field":"q","half_life":1,"half_life_days":1}}})", R"({"vector":[1,0],"modifiers":{"boost":{"when":{}}}})", R"({"vector":[1,0],"modifiers":{"sort":1}})", R"({"vector":[1,0],"diversity":2})"})
        CHECK(has(ask(c, "search", bad), "! "));
    CHECK(ask(c, "get", R"({"id":"k7","with_vectors":false})") == R"({"documents":[{"id":)" + std::to_string(Collection::id_of("k7")) + R"(,"key":"k7","text":"word1 common","metadata":{"g":2,"q":0.233333}}]})");
    CHECK(ask(c, "set_metadata", R"({"id":"k7","metadata":{"g":9}})") == R"({"changed":1})" && ask(c, "remove", R"({"ids":["k7","k8","none"]})") == R"({"removed":2})");
    CHECK(has(ask(c, "create_payload_index", R"({"field":"nope"})"), "! ") && ask(c, "set_metadata", R"({"filter":{},"metadata":{"kind":"a"}})") == R"({"changed":28})" && ask(c, "create_payload_index", R"({"field":"kind"})") == "{}");
    const J info = J::parse(ask(c, "info"));
    CHECK(info.find("documents")->whole("") == 28 && info.find("metric")->string("") == "l2" && !info.find("durable")->boolean("") && info.find("vectors")->size() == 1 && info.find("payload_indexes")->size() == 1 && !info.find("log") && info.find("tenant_field")->is_null());
    CHECK(has(ask(c, "rebuild"), "{\"kept\":") && has(ask(c, "rebuild", R"({"retrain":false})"), "\"reclaimed\":0}") && has(ask(c, "rebuild", R"({"x":1})"), "! "));
    CHECK(J::parse(ask(c, "maintain", R"({"budget_ms":1000})")).find("notes")->is_array() && has(ask(c, "maintain", R"({"budget_ms":-1})"), "! ") && has(ask(c, "checkpoint"), "! ") && has(ask(c, "tenants", R"({"x":1})"), "! "));
}

TEST(json, js07_tenants) {
    Collection c = make(R"({"dim":2,"metric":"l2","maintenance":"manual","string_ids":true,"tenant_field":"org"})");
    CHECK(ask(c, "upsert", R"({"tenant":"a","documents":[{"id":"x","vector":[1,0],"text":"one","metadata":{"n":1}},{"id":"y","vector":[2,0]}]})") == R"({"added":2,"replaced":0})");
    CHECK(ask(c, "upsert", R"({"tenant":"b","document":{"id":"x","vector":[5,0]}})") == R"({"added":1,"replaced":0})");
    CHECK(has(ask(c, "upsert", R"({"document":{"id":"x","vector":[5,0]}})"), "! ") && has(ask(c, "upsert", R"({"tenant":"","document":{"id":"x"}})"), "! "));
    CHECK(ask(c, "tenants") == R"({"tenants":[{"name":"a","documents":2},{"name":"b","documents":1}]})" && has(ask(c, "info"), R"("tenant_field":"org","tenants":2)"));
    CHECK(ask(c, "count", R"({"tenant":"a"})") == R"({"count":2})" && ask(c, "count") == R"({"count":3})");
    CHECK(has(ask(c, "search", R"({"tenant":"b","vector":[1,0]})"), "\"vector_distance\":16") && has(ask(c, "search", R"({"vector":[1,0]})"), "! ") && !has(ask(c, "search", R"({"all_tenants":true,"vector":[1,0]})"), "! "));
    CHECK(has(ask(c, "get", R"({"tenant":"a","ids":["x","z"]})"), "\"one\"") && ask(c, "set_metadata", R"({"tenant":"a","id":"x","metadata":{"n":2}})") == R"({"changed":1})");
    CHECK(ask(c, "set_metadata", R"({"tenant":"b","id":"y","metadata":{"n":2}})") == R"({"changed":0})" && ask(c, "set_metadata", R"({"tenant":"a","filter":{},"metadata":{"n":3}})") == R"({"changed":2})" && ask(c, "count", R"({"filter":{"n":3}})") == R"({"count":2})");
    CHECK(has(ask(c, "recommend", R"({"tenant":"a","positive":["x"]})"), "\"key\":\"y\"") && has(ask(c, "recommend", R"({"tenant":"b","positive":["y"]})"), "! ") && has(ask(c, "recommend", R"({"all_tenants":true,"positive":["x"]})"), "! "));
    CHECK(has(ask(c, "facets", R"({"tenant":"a","fields":["n"]})"), R"("total":2)") && has(ask(c, "scan", R"({"tenant":"b"})"), "\"key\":\"x\""));
    CHECK(ask(c, "remove", R"({"tenant":"b","ids":["x","y"]})") == R"({"removed":1})" && ask(c, "remove", R"({"tenant":"b","filter":{}})") == R"({"removed":0})" && ask(c, "clear_tenant", R"({"tenant":"a"})") == R"({"removed":2})" && c.size() == 0);
    Collection plain = make(R"({"dim":2})");
    CHECK(has(ask(plain, "count", R"({"tenant":"a"})"), "! ") && has(ask(plain, "clear_tenant", R"({"tenant":"a"})"), "! ") && ask(plain, "tenants") == R"({"tenants":[]})");
}

TEST(json, js08_the_less_usual_ways_to_say_it) {
    Collection c = make(R"({"dim":2,"metric":"l2","string_ids":true,"ttl":{},"maintenance":"manual","vectors":[{"name":"t","dim":2,"multi":true},{"name":"u","dim":1,"metric":"l2"}],
        "schema":{"strict":true,"fields":{"n":"int","p":"float","b":"bool","k":"keyword","l":"tags","at":"int"}}})");
    // A document by key and the id that belongs to it; an expiry as milliseconds; a multi field of no vectors.
    CHECK(ask(c, "upsert", R"({"document":{"key":"a","id":)" + std::to_string(Collection::id_of("a")) + R"(,"vector":[0,0],"metadata":{"n":1,"p":2,"b":true,"k":"x","l":["y"],"at":1000},"expires_at":32503680000000}})") == R"({"added":1,"replaced":0})");
    CHECK(c.get("a")->expires_at == 32503680000000 && c.get("a")->metadata.get("p")->f == 2.0);
    CHECK(ask(c, "upsert", R"({"documents":[{"id":"b","vector":[3,0],"vectors":{"t":[[1,0],[0,1]],"u":[4]},"metadata":{"n":2,"b":false,"at":5000}},{"id":"c","vector":[9,0],"vectors":{"u":[5]}}]})") == R"({"added":2,"replaced":0})");
    CHECK(has(ask(c, "upsert", R"({"document":{"key":7,"vector":[0,0]}})"), "document.key") && has(ask(c, "upsert", R"({"document":{"key":"z","vector":[0,0],"expires_at":true}})"), "document.expires_at"));
    // A whole number, however large, is not cut to fit; a fraction is not a whole number.
    CHECK(has(ask(c, "set_metadata", R"({"id":"a","metadata":{"n":1.5}})"), "! ") && has(ask(c, "set_metadata", R"({"id":"a","metadata":{"n":18446744073709551615}})"), "! ") && has(ask(c, "set_metadata", R"({"id":"a","metadata":{"new":1}})"), "! "));
    CHECK(has(ask(c, "upsert", R"({"document":{"id":"z","vectors":{"t":[]}}})"), "! ") && !c.contains("z"));
    // The settings, read back, with fields of every type.
    const std::string info = ask(c, "info");
    for (const char* part : {R"("strict":true)", R"("n":"int")", R"("p":"float")", R"("b":"bool")", R"("k":"keyword")", R"("l":"tags")", R"("ttl":{"enabled":true)", R"("string_ids":true)", R"("tenant_field":null)", R"("durable":false)", R"("multi":true)", R"("multi":false)"})
        CHECK(has(info, part));
    CHECK(has(ask(c, "search", R"({"vectors":{"u":[4],"t":[[1,0]]},"k":1})"), R"("vectors":{"t":{"rank":1,)") && has(ask(c, "search", R"({"vectors":{"u":[4],"t":[1,0]},"k":1})"), R"(},"u":{"rank":1,)"));
    // One rule or several; a date in a rule.
    const std::string near = ask(c, "search", R"({"vector":[0,0],"modifiers":{"decay":[{"field":"at","origin":"1970-01-01","half_life_seconds":1},{"field":"at","origin":0,"half_life":1000}],"multiply":["n",{"field":"p"}],"boost":[{"when":{"b":true},"bonus":1},{"when":{"b":false},"bonus":2}]}})");
    CHECK(!has(near, "! ") && has(near, R"("base_score":)"));
    const auto decayed = [&](const char* origin) { return ask(c, "search", std::string(R"({"vector":[0,0],"modifiers":{"decay":{"field":"at","half_life_seconds":1,"origin":)") + origin + "}}}"); };
    CHECK(!has(decayed("0"), "! ") && decayed("\"1970-01-01\"") == decayed("0") && decayed("\"1970-01-02\"") != decayed("0"));
    for (const char* bad : {R"({"decay":{"field":"at"}})", R"({"decay":{"field":"at","half_life":1,"half_life_days":1}})", R"({"decay":{"field":"at","origin":"yesterday","half_life":1}})", R"({"decay":[1]})", R"({"multiply":[1]})", R"({"multiply":{"min":1}})",
                            R"({"boost":[{"when":{}}]})", R"({"decay":{"field":"at","half_life":-1}})", R"({"boosts":[]})", "[]"})
        CHECK(has(ask(c, "search", std::string(R"({"vector":[0,0],"modifiers":)") + bad + "}"), "! "));
    // Filters of every operator, over every type.
    const auto count = [&](const char* f) { return ask(c, "count", std::string(R"({"filter":)") + f + "}"); };
    CHECK(count(R"({"b":{"$in":[true,false]}})") == R"({"count":2})" && count(R"({"b":{"$nin":[true]}})") == R"({"count":1})" && count(R"({"n":{"$nin":[1]}})") == R"({"count":1})" && count(R"({"n":{"$in":[]}})") == R"({"count":0})");
    CHECK(count(R"({"n":{"$exists":true}})") == R"({"count":2})" && count(R"({"n":{"$exists":false}})") == R"({"count":1})" && count(R"({"l":{"$has_any":["q","y"]}})") == R"({"count":1})" && count(R"({"l":{"$has_all":["q","y"]}})") == R"({"count":0})");
    CHECK(count(R"({"at":{"$lt":{"$date":"1970-01-01T00:00:02Z"}}})") == R"({"count":1})" && count(R"({"p":2})") == R"({"count":1})" && count(R"({"p":{"$gte":1.5}})") == R"({"count":1})");
    for (const char* bad : {R"({"n":{"$in":1}})", R"({"l":{"$has_any":"y"}})", R"({"l":{"$has_all":[1]}})", R"({"n":{"$exists":1}})", R"({"n":{"$near":1}})", R"({"n":{"$eq":null}})", R"({"n":{"$date":1}})", R"({"n":{"$in":[[1]]}})"}) CHECK(has(count(bad), "! "));
    // Ids that are not a list; a filter beside an id; a repeated facet; ids and a filter.
    for (const char* bad : {R"({"ids":1})", R"({"ids":[true]})", R"({"ids":["a"],"id":"a"})", "{}"})
        for (const char* op : {"get", "remove"}) CHECK(has(ask(c, op, bad), "! "));
    CHECK(has(ask(c, "remove", R"({"filter":{},"id":"a"})"), "either ids or a filter") && has(ask(c, "set_metadata", R"({"filter":{},"ids":["a"],"metadata":{}})"), "either ids or a filter"));
    CHECK(has(ask(c, "facets", R"({"fields":["n","n"]})"), "asked for twice") && has(ask(c, "facets", R"({"fields":["n"],"filter":{},"ids":["a"]})"), "not both") && has(ask(c, "facets", R"({"fields":"n"})"), "! "));
    CHECK(has(ask(c, "facets", R"({"fields":["b",{"field":"n","ranges":[2],"distinct":true}],"ids":["a","b"]})"), R"("buckets":[{"from":null,"to":2,"count":1},{"from":2,"to":null,"count":1}])"));
    CHECK(has(ask(c, "facets", R"({"fields":["b"],"filter":{"n":1}})"), R"("total":1)") && has(ask(c, "facets", "{\"fields\":[\"n\"],\"ids\":[" + std::to_string(Collection::id_of("a")) + "]}"), R"("total":1)"));
    // Recommending, by number and by key.
    CHECK(has(ask(c, "recommend", "{\"positive\":[" + std::to_string(Collection::id_of("a")) + "],\"negative\":[\"c\"],\"k\":1}"), "\"key\":\"b\"") && has(ask(c, "recommend", R"({"positive":["nobody"]})"), "unknown document"));
    // Maintenance as it is reported; what needs a directory without one.
    CHECK(has(ask(c, "maintain", R"({"budget_ms":1000})"), R"("rebuilt":false)") && has(ask(c, "maintain", R"({"budget_ms":-1})"), "must not be negative") && has(ask(c, "rebuild", R"({"retrain":false})"), R"("kept":)") && has(ask(c, "checkpoint"), "! "));
    CHECK(ask(c, "create_payload_index", R"({"field":"k"})") == "{}" && has(ask(c, "info"), R"("payload_indexes":["k"])") && has(ask(c, "create_payload_index", R"({"field":"n"})"), "! "));
    Collection forgetful = make(R"({"dim":0,"store_text":false,"maintenance":"manual","ttl":{"enabled":true,"default_ms":1}})");
    CHECK(ask(forgetful, "add", R"({"document":{"id":1,"text":"words"}})") == R"({"added":1})" && has(ask(forgetful, "info"), R"("store_text":false)"));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(ask(forgetful, "remove_expired") == R"({"removed":1})");
}

TEST(json, js08b_a_parsed_value_is_small) {
    // It took 136 bytes, so a 57 MB body of empty strings made the server use 4.4 GB.
    using V = json::Value;
    CHECK(sizeof(V) <= 32);
    const V v = V::parse(R"({"s":"","a":[],"o":{},"mixed":[1,2.5,"x",18446744073709551615]})");
    CHECK(v.find("s")->string("s").empty() && v.find("a")->size() == 0 && v.find("a")->numbers("a").empty() && v.find("o")->object("o").empty() && v.find("o")->find("x") == nullptr);
    CHECK_THROWS_AS(std::out_of_range, v.find("a")->operator[](0));
    const V copy = *v.find("mixed");
    CHECK(copy.size() == 4 && copy[0].integer("n") == 1 && copy[1].number("n") == 2.5 && copy[2].string("s") == "x" && copy[3].whole("n") == 18446744073709551615ull);
    CHECK_THROWS_AS(std::invalid_argument, copy.numbers("mixed"));
    CHECK_THROWS_AS(std::out_of_range, copy[4]);
}

TEST(json, js09_tenants_by_number_and_page) {
    Collection c = make(R"({"dim":1,"metric":"l2","tenant_field":"org","maintenance":"manual"})");
    CHECK(ask(c, "add", R"({"tenant":"a","documents":[{"id":1,"vector":[1]},{"id":2,"vector":[2],"metadata":{"n":5}}]})") == R"({"added":2})" && ask(c, "add", R"({"tenant":"b","document":{"id":3,"vector":[3]}})") == R"({"added":1})");
    CHECK(ask(c, "set_metadata", R"({"tenant":"a","ids":[1,3],"metadata":{"n":1}})") == R"({"changed":1})" && ask(c, "set_metadata", R"({"tenant":"a","filter":{"n":{"$exists":true}},"metadata":{"n":2}})") == R"({"changed":2})");
    CHECK(has(ask(c, "scan", R"({"tenant":"a","limit":1,"with_vectors":false})"), R"("next":1)") && has(ask(c, "scan", R"({"tenant":"a","after":1,"filter":{"n":2}})"), R"("id":2)") && !has(ask(c, "scan", R"({"tenant":"a"})"), R"("id":3)"));
    CHECK(has(ask(c, "facets", R"({"tenant":"a","fields":["n"],"filter":{"n":2}})"), R"("total":2)") && has(ask(c, "recommend", R"({"tenant":"a","positive":[1]})"), R"("id":2)"));
    CHECK(ask(c, "count", R"({"tenant":"b"})") == R"({"count":1})" && ask(c, "count", R"({"tenant":"nobody"})") == R"({"count":0})" && has(ask(c, "tenants"), R"([{"name":"a","documents":2},{"name":"b","documents":1}])"));
    CHECK(ask(c, "remove", R"({"tenant":"b","id":1})") == R"({"removed":0})" && has(ask(c, "get", R"({"tenant":"b","ids":[1,3]})"), R"({"documents":[null,{"id":3)") && has(ask(c, "info"), R"("tenant_field":"org","tenants":2)"));
    CHECK(has(ask(c, "count", R"({"tenant":7})"), "! ") && has(ask(c, "clear_tenant", R"({"tenant":7})"), "! ") && has(ask(c, "clear_tenant"), "! "));
}

TEST(json, js10_operations_of_an_index) {
    const auto data = random_vectors(300, 8, 8310);
    const auto run = [&](auto& x) {
        const auto done = [&](const char* op, const std::string& arguments = "") {
            try {
                return json::call(x, op, arguments.empty() ? J() : J::parse(arguments));
            } catch (const std::exception& e) {
                return std::string("! ") + e.what();
            }
        };
        for (std::uint64_t i = 0; i < 300; ++i) {
            Metadata m;
            m.set("n", std::int64_t(i % 10));
            if (i % 2) m.set("b", false);
            x.add(i, data[i], m);
        }
        CHECK(done("create_payload_index", R"({"field":"b"})") == "{}" && has(done("info"), R"("payload_indexes":["b"])") && has(done("create_payload_index", R"({"field":"n"})"), "! ") && has(done("info"), R"("vectors":300,"dim":8,"metric":"l2","durable":false)"));
        CHECK(done("count_where", R"({"filter":{"b":false}})") == R"({"count":150})" && done("set_metadata_where", R"({"filter":{"n":3},"metadata":{"b":true}})") == R"({"changed":30})" && done("count_where", R"({"filter":{"b":true}})") == R"({"count":30})");
        const std::string page = done("scan", R"({"filter":{"n":4},"after":4,"limit":2,"with_vectors":false})");
        CHECK(page == R"({"records":[{"id":14,"metadata":{"n":4}},{"id":24,"metadata":{"n":4}}],"next":24})");
        CHECK(done("scan", R"({"after":298,"with_metadata":false})").rfind(R"({"records":[{"id":299,"vector":[)", 0) == 0 && has(done("scan", R"({"after":298})"), R"("next":null)") && has(done("scan", R"({"after":299})"), R"("records":[])"));
        CHECK(has(done("facets", R"({"fields":["n"],"filter":{"b":true}})"), R"("values":[{"value":3,"count":30}])") && has(done("facets", R"({"fields":[{"field":"n","limit":1}]})"), R"("other":270)") && has(done("facets"), "! "));
        CHECK(done("remove_where", R"({"filter":{"n":{"$gte":8}}})") == R"({"removed":60})" && has(done("remove_where"), "! ") && has(done("count_where", R"({"filter":null})"), "! ") && x.size() == 240);
        CHECK(done("train_codec") == "{}" && has(done("info"), R"("codec":"sq8")") && has(done("health", R"({"recall_sample":20,"retrain_sample":50})"), R"("codec_error":)") && has(done("health", R"({"recall_sample":0})"), R"("live":240)"));
        CHECK(has(done("rebuild", R"({"retrain":true})"), R"("kept":240)") && has(done("checkpoint"), "! ") && has(done("fly"), "unknown operation") && has(done("info", R"({"x":1})"), "unknown member"));
    };
    HnswParams p;
    p.quantization.codec = CodecKind::SQ8;
    p.quantization.train_after = 0;
    HnswIndex h(8, Metric::L2, p);
    run(h);
    for (std::uint64_t i = 0; i < 40; ++i) h.remove(i * 10);
    CHECK(has(json::call(h, "upkeep", J::parse(R"({"max_nodes":100000})")), R"("complete":true)") && json::call(h, "compact", J()).rfind(R"({"kept":)", 0) == 0 && json::call(h, "reorder", J()).rfind(R"({"kept":)", 0) == 0);
    CHECK_THROWS_AS(std::invalid_argument, json::call(h, "train_lists", J()));
    IvfParams ivf;
    ivf.lists = 4;
    ivf.train_after = 0;
    QuantizationParams q;
    q.codec = CodecKind::SQ8;
    q.train_after = 0;
    FlatIndex f(8, Metric::L2, Schema::dynamic(), q, ivf);
    run(f);
    CHECK(has(json::call(f, "info", J()), R"("lists_trained":)") && json::call(f, "train_lists", J()) == "{}" && has(json::call(f, "info", J()), R"("lists_trained":true)"));
    CHECK_THROWS_AS(std::invalid_argument, json::call(f, "compact", J()));
}

TEST(json, js11_facets_of_given_documents_of_a_tenant) {
    Collection c = make(R"({"dim":2,"metric":"l2","maintenance":"manual","string_ids":true,"tenant_field":"org"})");
    (void)ask(c, "upsert", R"({"tenant":"a","documents":[{"id":"x","vector":[1,0],"metadata":{"n":1}},{"id":"y","vector":[2,0],"metadata":{"n":1}}]})");
    (void)ask(c, "upsert", R"({"tenant":"b","document":{"id":"x","vector":[5,0],"metadata":{"n":2}}})");
    // A key means this tenant's document of that name; other tenants' are not counted, not even by ID.
    CHECK(has(ask(c, "facets", R"({"tenant":"a","fields":["n"],"ids":["x","y","z"]})"), R"("values":[{"value":1,"count":2}])"));
    CHECK(has(ask(c, "facets", R"({"tenant":"b","fields":["n"],"ids":["x","y"]})"), R"("values":[{"value":2,"count":1}])"));
    const std::string theirs = std::to_string(c.tenant("b").id_of("x"));
    CHECK(has(ask(c, "facets", R"({"tenant":"b","fields":["n"],"ids":[)" + theirs + "]}"), R"("total":1)"));
    CHECK(has(ask(c, "facets", R"({"tenant":"a","fields":["n"],"ids":[)" + theirs + "]}"), R"("total":0)"));
    CHECK(has(ask(c, "facets", R"({"tenant":"nobody","fields":["n"],"ids":[)" + theirs + "]}"), R"("total":0)"));
    CHECK(has(ask(c, "facets", R"({"fields":["n"],"ids":[)" + theirs + "]}"), R"("total":1)"));
}

TEST(json, js12_dates_in_either_form_and_whose_examples) {
    CollectionOptions o;
    o.dim = 2;
    o.string_ids = true;
    o.tenant_field = "org";
    o.ttl.enabled = true;
    Collection c(o);
    const auto call = [&](const char* operation, const std::string& arguments) { return json::call(c, operation, J::parse(arguments)); };
    // expires_at and a decay's origin: a date as text, {"$date": ...} as in metadata, or milliseconds.
    for (const char* at : {R"("2099-01-01")", R"({"$date":"2099-01-01"})", "4070908800000"})
        call("upsert", std::string(R"({"tenant":"x","document":{"id":"a","vector":[1,0],"metadata":{"org":"x","seen":{"$date":"2024-05-17"}},"expires_at":)") + at + "}}");
    CHECK(has(call("get", R"({"id":"a","tenant":"x"})"), R"("expires_at":4070908800000)"));
    std::string first;
    for (const char* origin : {R"("2024-05-18")", R"({"$date":"2024-05-18"})", "1715990400000"}) {
        const std::string hits = call("search", std::string(R"({"vector":[1,0],"tenant":"x","modifiers":{"decay":{"field":"seen","half_life_days":1,"origin":)") + origin + "}}}");
        if (first.empty()) first = hits;
        CHECK(has(hits, "base_score") && hits == first);
    }
    for (const char* bad : {R"({"$date":5})", R"({"$date":"soon"})", R"({"$day":"2024-05-18"})", "true"})
        CHECK_THROWS_AS(std::invalid_argument, call("upsert", std::string(R"({"document":{"id":"b","vector":[1,0],"metadata":{"org":"x"},"expires_at":)") + bad + "}}"));
    // recommend by key, in a collection with tenants, and not said whose: it said "unknown document".
    try {
        call("recommend", R"({"positive":["a"]})");
        CHECK(false);
    } catch (const std::invalid_argument& e) {
        CHECK(has(e.what(), "tenant") && !has(e.what(), "unknown"));
    }
    CHECK(call("recommend", R"({"positive":["a"],"tenant":"x"})").rfind(R"({"hits":[])", 0) == 0);
    CHECK_THROWS_AS(std::invalid_argument, call("recommend", R"({"positive":["a"],"tenant":"y"})"));
}
