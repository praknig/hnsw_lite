/**
 * @file json_api.h
 * @brief The library's settings, documents, filters, queries and results as JSON. Internal:
 *        shared by the C interface (hnsw_lite_c.h, which documents the forms) and the server.
 *
 * Every function throws std::invalid_argument, saying where and why, for JSON of another
 * form: unknown members included, so that a misspelled option is never quietly ignored.
 */
#pragma once
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "collection.h"
#include "flat_index.h"
#include "json.h"

namespace vecdb::json {

/// "cosine", "l2", "ip" (or "inner_product"), "l1", "hamming".
Metric metric(const Value& v, std::string_view what);
const char* codec_name(CodecKind codec);
/// {"M": 16, "ef_construction": 200, ..., "quantization": {"codec": "sq8", ...}}
HnswParams hnsw_params(const Value& v);
/// {"schema": ..., "quantization": ..., "ivf": {"lists": 100, "probes": 8}, "durability": ...}, by index kind.
struct IndexSettings {
    HnswParams hnsw;
    QuantizationParams quantization;
    IvfParams ivf;
    Schema schema = Schema::dynamic();
    DurableOptions durability;
};
IndexSettings index_settings(const Value& v, bool flat);
CollectionOptions collection_options(const Value& v);

/// {"lang": "en", "year": {"$gte": 2020}, "$or": [...]}; see hnsw_lite_c.h.
Filter filter(const Value& v);
/// Values as the fields of `schema` hold them: 5 for a float field is 5.0 (JSON writers do
/// not tell them apart). null: unset.
Metadata metadata(const Value& v, const Schema& schema);
std::string text_of(const Metadata& m);
std::string text_of(const std::vector<float>& v);

/// {"filter": ..., "strategy": ..., "target_recall": ..., "timeout_ms": ..., "probes": ...}
SearchOptions search_options(const Value& v);

/// "a" or 7: a document by key or by ID.
struct Name {
    std::optional<std::string> key;
    std::uint64_t id = 0;
};
struct Given {
    Name name;
    Document document;
};
/// {"id": 7, "vector": [...], "text": ..., "sparse": ..., "vectors": ..., "metadata": ..., "expires_at": ...}
Given document(const Value& v, const std::string& what, const Schema& schema);

/// Runs `operation` ("upsert", "search", ...; see hnsw_lite_c.h) and returns its result.
/// Throws what the collection's own functions throw, and std::invalid_argument for an
/// unknown operation.
std::string call(Collection& c, std::string_view operation, const Value& arguments);
std::string call(HnswIndex& x, std::string_view operation, const Value& arguments);
std::string call(FlatIndex& x, std::string_view operation, const Value& arguments);
/// Every operation of a collection.
std::vector<std::string_view> operations();
/// Whether `operation` of a collection changes nothing.
bool reads_only(std::string_view operation);

}  // namespace vecdb::json
