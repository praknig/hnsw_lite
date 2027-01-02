/**
 * @file openapi.cpp
 * @brief What the server can do, as an OpenAPI 3.1 document. A test compares it with the
 *        operations there are (json::operations) and with what the server answers.
 */
#include "openapi.h"

#include <string_view>

#include "json.h"

namespace vecdb::http {

namespace {

struct Operation {
    const char* name;
    const char* summary;
    const char* arguments;  // JSON schema
    const char* result;     // JSON schema
};

// (Raw strings in pieces: compilers limit the length of one.)
constexpr Operation kOperations[] = {
    {"add", "Store documents; refused if one is stored already", R"({"$ref":"#/components/schemas/Documents"})", R"({"type":"object","properties":{"added":{"type":"integer"}}})"},
    {"upsert", "Store documents, replacing those stored already", R"({"$ref":"#/components/schemas/Documents"})", R"({"type":"object","properties":{"added":{"type":"integer"},"replaced":{"type":"integer"}}})"},
    {"remove", "Remove documents, by ID or by filter", R"({"type":"object","properties":{"id":{"$ref":"#/components/schemas/Id"},"ids":{"$ref":"#/components/schemas/Ids"},"filter":{"$ref":"#/components/schemas/Filter"},"tenant":{"type":"string"}}})", R"({"type":"object","properties":{"removed":{"type":"integer"}}})"},
    {"set_metadata", "Change metadata fields (null removes one), by ID or by filter", R"({"type":"object","required":["metadata"],"properties":{"id":{"$ref":"#/components/schemas/Id"},"ids":{"$ref":"#/components/schemas/Ids"},"filter":{"$ref":"#/components/schemas/Filter"},"metadata":{"$ref":"#/components/schemas/Metadata"},"tenant":{"type":"string"}}})", R"({"type":"object","properties":{"changed":{"type":"integer"}}})"},
    {"get", "Read documents by ID", R"({"type":"object","properties":{"id":{"$ref":"#/components/schemas/Id"},"ids":{"$ref":"#/components/schemas/Ids"},"with_vectors":{"type":"boolean","default":true},"tenant":{"type":"string"}}})", R"({"type":"object","properties":{"documents":{"type":"array","items":{"anyOf":[{"$ref":"#/components/schemas/StoredDocument"},{"type":"null"}]}}}})"},
    {"scan", "List documents, a page at a time", R"({"type":"object","properties":{"filter":{"$ref":"#/components/schemas/Filter"},"limit":{"type":"integer","minimum":1,"default":100},"after":{"type":"integer","description":"next of the page before"},"with_vectors":{"type":"boolean"},"with_text":{"type":"boolean"},"with_metadata":{"type":"boolean"},"tenant":{"type":"string"}}})", R"({"$ref":"#/components/schemas/Page"})"},
    {"count", "Count documents", R"({"type":"object","properties":{"filter":{"$ref":"#/components/schemas/Filter"},"tenant":{"type":"string"}}})", R"({"type":"object","properties":{"count":{"type":"integer"}}})"},
    {"search", "Find the best documents by vector, text, sparse vector, named vectors, or several of them together", R"({"allOf":[{"$ref":"#/components/schemas/Query"},{"$ref":"#/components/schemas/SearchOptions"}]})", R"({"$ref":"#/components/schemas/Hits"})"},
    {"search_groups", "Find the best groups of documents that share a metadata value", R"({"allOf":[{"$ref":"#/components/schemas/Query"},{"$ref":"#/components/schemas/SearchOptions"},{"type":"object","required":["group_by"],"properties":{"group_by":{"type":"string"},"groups":{"type":"integer"},"per_group":{"type":"integer"},"max_candidates":{"type":"integer"}}}]})", R"({"type":"object","properties":{"groups":{"type":"array","items":{"type":"object","properties":{"value":{},"hits":{"type":"array","items":{"$ref":"#/components/schemas/Hit"}}}}},"stopped_early":{"type":"boolean"}}})"},
    {"recommend", "Find documents like some and unlike others", R"({"allOf":[{"$ref":"#/components/schemas/ReadOptions"},{"type":"object","required":["positive"],"properties":{"positive":{"$ref":"#/components/schemas/Ids"},"negative":{"$ref":"#/components/schemas/Ids"},"k":{"type":"integer","default":10}}}]})", R"({"$ref":"#/components/schemas/Hits"})"},
    {"facets", "Count the values of metadata fields", R"({"type":"object","required":["fields"],"properties":{"fields":{"type":"array","items":{"anyOf":[{"type":"string"},{"type":"object","required":["field"],"properties":{"field":{"type":"string"},"limit":{"type":"integer"},"ranges":{"type":"array","items":{"type":"number"}},"distinct":{"type":"boolean"}}}]}},"filter":{"$ref":"#/components/schemas/Filter"},"ids":{"$ref":"#/components/schemas/Ids"},"tenant":{"type":"string"}}})", R"({"type":"object"})"},
    {"info", "Settings and sizes", R"({"type":"object"})", R"({"$ref":"#/components/schemas/Info"})"},
    {"tenants", "Tenants and how many documents each has", R"({"type":"object"})", R"({"type":"object","properties":{"tenants":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"documents":{"type":"integer"}}}}}})"},
    {"clear_tenant", "Remove a tenant's documents", R"({"type":"object","required":["tenant"],"properties":{"tenant":{"type":"string"}}})", R"({"type":"object","properties":{"removed":{"type":"integer"}}})"},
    {"create_payload_index", "Index a metadata field, for filters", R"({"type":"object","required":["field"],"properties":{"field":{"type":"string"}}})", R"({"type":"object"})"},
    {"remove_expired", "Remove the documents that have expired", R"({"type":"object"})", R"({"type":"object","properties":{"removed":{"type":"integer"}}})"},
    {"maintain", "Do the upkeep that is due", R"({"type":"object","properties":{"budget_ms":{"type":"integer","minimum":0}}})", R"({"type":"object"})"},
    {"rebuild", "Build every graph again, without what was removed", R"({"type":"object","properties":{"retrain":{"type":"boolean","default":true}}})", R"({"type":"object","properties":{"kept":{"type":"integer"},"reclaimed":{"type":"integer"}}})"},
    {"checkpoint", "Write a snapshot, and drop the log it covers", R"({"type":"object"})", R"({"type":"object","properties":{"lsn":{"type":"integer"}}})"},
};

constexpr const char* kSchemas1 =
    R"("Id":{"anyOf":[{"type":"integer","minimum":0},{"type":"string"}],"description":"A string in collections with string_ids, else a number, up to 2^64 - 1"},)"
    R"("Ids":{"type":"array","items":{"$ref":"#/components/schemas/Id"}},)"
    R"("Vector":{"type":"array","items":{"type":"number"}},)"
    R"("Sparse":{"type":"object","required":["indices","values"],"properties":{"indices":{"type":"array","items":{"type":"integer","minimum":0}},"values":{"type":"array","items":{"type":"number"}}}},)"
    R"("NamedVectors":{"type":"object","additionalProperties":{"anyOf":[{"$ref":"#/components/schemas/Vector"},{"type":"array","items":{"$ref":"#/components/schemas/Vector"}}]},"description":"By name; several vectors where the field is multi"},)"
    R"("Metadata":{"type":"object","description":"Numbers, booleans, strings, arrays of strings, {\"$date\": \"2024-05-17\"}; null: no value","examples":[{"lang":"en","year":2024,"labels":["new"]}]},)"
    R"("Filter":{"type":"object","description":"{\"lang\": \"en\", \"year\": {\"$gte\": 2020}, \"$or\": [...]}: $eq $ne $gt $gte $lt $lte $in $nin $exists $has $has_any $has_all, $and $or $not, $geo_radius $geo_box","examples":[{"lang":"en","year":{"$gte":2020}}]},)"
    R"("Document":{"type":"object","properties":{"id":{"$ref":"#/components/schemas/Id"},"vector":{"$ref":"#/components/schemas/Vector"},"text":{"type":"string"},"sparse":{"$ref":"#/components/schemas/Sparse"},"vectors":{"$ref":"#/components/schemas/NamedVectors"},"metadata":{"$ref":"#/components/schemas/Metadata"},"expires_at":{"anyOf":[{"type":"integer"},{"type":"string"}],"description":"A date, or milliseconds since 1970; needs the setting ttl"}}},)"
    R"("StoredDocument":{"allOf":[{"$ref":"#/components/schemas/Document"},{"type":"object","properties":{"key":{"type":"string"}}}]},)"
    R"("Documents":{"type":"object","description":"document or documents","properties":{"document":{"$ref":"#/components/schemas/Document"},"documents":{"type":"array","items":{"$ref":"#/components/schemas/Document"}},"tenant":{"type":"string"}}},)"
    R"("Page":{"type":"object","properties":{"documents":{"type":"array","items":{"$ref":"#/components/schemas/StoredDocument"}},"next":{"type":["integer","null"],"description":"after, for the next page; null after the last"}}},)";
constexpr const char* kSchemas2 =
    R"("Query":{"type":"object","description":"At least one of vector, text, sparse and vectors","properties":{"vector":{"$ref":"#/components/schemas/Vector"},"text":{"type":"string"},"sparse":{"$ref":"#/components/schemas/Sparse"},"vectors":{"$ref":"#/components/schemas/NamedVectors"},"k":{"type":"integer","default":10,"minimum":0}}},)"
    R"("ReadOptions":{"type":"object","properties":{"filter":{"$ref":"#/components/schemas/Filter"},"ef":{"type":"integer"},"target_recall":{"type":"number"},"timeout_ms":{"type":"number"},"with_metadata":{"type":"boolean","default":false},"with_text":{"type":"boolean","default":false},"tenant":{"type":"string"},"all_tenants":{"type":"boolean"}}},)"
    R"("SearchOptions":{"allOf":[{"$ref":"#/components/schemas/ReadOptions"},{"type":"object","properties":{"diversity":{"type":"number","minimum":0,"maximum":1},"fusion":{"enum":["rrf","weighted"]},"rrf_k":{"type":"number"},"vector_weight":{"type":"number"},"text_weight":{"type":"number"},"sparse_weight":{"type":"number"},"vector_weights":{"type":"object","additionalProperties":{"type":"number"}},"candidates":{"type":"integer"},"modifiers":{"type":"object"}}}]},)"
    R"("Hit":{"type":"object","properties":{"id":{"type":"integer"},"key":{"type":"string"},"score":{"type":"number"},"vector_rank":{"type":"integer"},"vector_distance":{"type":"number"},"text_rank":{"type":"integer"},"text_score":{"type":"number"},"sparse_rank":{"type":"integer"},"sparse_score":{"type":"number"},"vectors":{"type":"object","description":"By name of the vector, where it was found","additionalProperties":{"type":"object","properties":{"rank":{"type":"integer"},"distance":{"type":"number"}}}},"base_score":{"type":"number","description":"Before modifiers"},"metadata":{"$ref":"#/components/schemas/Metadata"},"text":{"type":"string"}}},)"
    R"("Hits":{"type":"object","properties":{"hits":{"type":"array","items":{"$ref":"#/components/schemas/Hit"},"description":"Best first"},"stopped_early":{"type":"boolean"}}},)"
    R"("Settings":{"type":"object","properties":{"dim":{"type":"integer","description":"Values per vector; 0: no vectors"},"metric":{"enum":["cosine","l2","ip","l1","hamming"]},"preset":{"enum":["balanced","high_recall","low_memory"]},"expected_size":{"type":"integer"},"hnsw":{"type":"object"},"ef":{"type":"integer"},"text":{"type":"boolean","default":true},"sparse":{"type":"boolean","default":false},"store_text":{"type":"boolean","default":true},"bm25":{"type":"object"},"vectors":{"type":"array","items":{"type":"object","required":["name","dim"],"properties":{"name":{"type":"string"},"dim":{"type":"integer"},"metric":{"type":"string"},"multi":{"type":"boolean"},"hnsw":{"type":"object"}}}},"string_ids":{"type":"boolean"},"tenant_field":{"type":"string"},"ttl":{"type":"object","properties":{"enabled":{"type":"boolean","default":true},"default_ms":{"type":"integer","minimum":0}}},"schema":{"type":"object"},"durability":{},"maintenance":{"enum":["background","manual"]}},"examples":[{"dim":384,"metric":"cosine","string_ids":true}]},)"
    R"("Info":{"type":"object","properties":{"documents":{"type":"integer"},"durable":{"type":"boolean"},"dim":{"type":"integer"},"metric":{"type":"string"}}},)"
    R"("Error":{"type":"object","required":["error"],"properties":{"error":{"type":"object","required":["status","message"],"properties":{"status":{"type":"integer"},"message":{"type":"string"}}}}})";

std::string body(const char* schema, bool needed) { return std::string("\"requestBody\":{\"required\":") + (needed ? "true" : "false") + ",\"content\":{\"application/json\":{\"schema\":" + schema + "}}},"; }

std::string responses(const char* status, const char* what, const char* schema) {
    return "\"responses\":{\"" + std::string(status) + "\":{\"description\":\"" + what + "\",\"content\":{\"application/json\":{\"schema\":" + schema +
           "}}},\"default\":{\"$ref\":\"#/components/responses/Error\"}}";
}

std::string parameter(const char* name, const char* schema) { return std::string("{\"name\":\"") + name + "\",\"in\":\"query\",\"schema\":{\"type\":\"" + schema + "\"}}"; }

std::string operation(const char* method, const char* id, const char* summary, const std::string& rest) { return std::string("\"") + method + "\":{\"operationId\":\"" + id + "\",\"summary\":\"" + summary + "\"," + rest + "}"; }

}  // namespace

std::string openapi(const std::string& version) {
    static constexpr const char* kObject = R"({"type":"object"})";
    static constexpr const char* kInfo = R"({"$ref":"#/components/schemas/Info"})";
    const std::string collection = R"({"$ref":"#/components/parameters/collection"})", id = R"({"$ref":"#/components/parameters/id"})", tenant = parameter("tenant", "string");
    const auto parameters = [](const std::string& list) { return "\"parameters\":[" + list + "]"; };
    std::string out = "{\"openapi\":\"3.1.0\",\"info\":{\"title\":\"hnsw-lite\",\"version\":" + json::quote(version) +
                      R"(,"description":"Vector, text and hybrid search over collections of documents."},"security":[{"bearer":[]},{"key":[]},{}],"paths":{)";
    out += "\"/\":{" + operation("get", "about", "Name and version", responses("200", "OK", kObject)) + "},";
    out += "\"/health\":{" + operation("get", "health", "Whether the server answers (needs no key)", "\"security\":[]," + responses("200", "It does", kObject)) + "},";
    out += "\"/openapi.json\":{" + operation("get", "openapi", "This document (needs no key)", "\"security\":[]," + responses("200", "OK", kObject)) + "},";
    out += "\"/metrics\":{" + operation("get", "metrics", "Metrics, in the format of Prometheus", R"("responses":{"200":{"description":"OK","content":{"text/plain":{"schema":{"type":"string"}}}},"default":{"$ref":"#/components/responses/Error"}})") + "},";
    out += "\"/collections\":{" + operation("get", "list_collections", "The collections, and how many documents each has", responses("200", "OK", R"({"type":"object","properties":{"collections":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"documents":{"type":"integer"}}}}}})")) + "},";
    out += "\"/collections/{collection}\":{" + parameters(collection) + "," + operation("get", "collection_info", "Settings and sizes", responses("200", "OK", kInfo)) + "," +
           operation("put", "create_collection", "Make a collection", parameters(parameter("if_not_exists", "boolean")) + "," + body(R"({"$ref":"#/components/schemas/Settings"})", false) + R"("responses":{"201":{"description":"Made","content":{"application/json":{"schema":)" + kInfo + R"(}}},"200":{"description":"It was there already, with if_not_exists","content":{"application/json":{"schema":)" + kInfo + R"(}}},"default":{"$ref":"#/components/responses/Error"}})") +
           "," + operation("delete", "delete_collection", "Delete a collection and its files", responses("200", "Deleted", kObject)) + "},";
    static constexpr const char* kDocuments = R"({"$ref":"#/components/schemas/Documents"})";
    out += "\"/collections/{collection}/documents\":{" + parameters(collection) + "," +
           operation("get", "list_documents", "Documents by ascending ID, a page at a time", parameters(parameter("limit", "integer") + "," + parameter("after", "integer") + "," + tenant + "," + parameter("with_vectors", "boolean") + "," + parameter("with_text", "boolean") + "," + parameter("with_metadata", "boolean")) + "," + responses("200", "OK", R"({"$ref":"#/components/schemas/Page"})")) +
           "," + operation("post", "add_documents", "The same as add", body(kDocuments, true) + responses("200", "OK", kObject)) + "," + operation("put", "upsert_documents", "The same as upsert", body(kDocuments, true) + responses("200", "OK", kObject)) + "},";
    out += "\"/collections/{collection}/documents/{id}\":{" + parameters(collection + "," + id + "," + tenant) + "," +
           operation("get", "get_document", "One document", parameters(parameter("with_vectors", "boolean")) + "," + responses("200", "OK", R"({"$ref":"#/components/schemas/StoredDocument"})")) + "," +
           operation("put", "put_document", "Store a document under this ID (its id is not repeated in the body)", body(R"({"$ref":"#/components/schemas/Document"})", true) + responses("200", "OK", kObject)) + "," +
           operation("patch", "patch_document", "Change metadata fields; null removes one", body(R"({"$ref":"#/components/schemas/Metadata"})", true) + responses("200", "OK", kObject)) + "," +
           operation("delete", "delete_document", "Remove a document", responses("200", "OK", kObject)) + "}";
    for (const Operation& op : kOperations) out += std::string(",\"/collections/{collection}/") + op.name + "\":{" + parameters(collection) + "," + operation("post", op.name, op.summary, body(op.arguments, false) + responses("200", "OK", op.result)) + "}";
    out += R"(},"components":{"securitySchemes":{"bearer":{"type":"http","scheme":"bearer"},"key":{"type":"apiKey","in":"header","name":"X-API-Key"}},)";
    out += R"("parameters":{"collection":{"name":"collection","in":"path","required":true,"schema":{"type":"string","pattern":"^[a-z0-9][a-z0-9_-]{0,63}$"}},"id":{"name":"id","in":"path","required":true,"schema":{"type":"string"}}},)";
    out += R"("responses":{"Error":{"description":"What was wrong","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Error"}}}}},)";
    return out + "\"schemas\":{" + kSchemas1 + kSchemas2 + "}}}";
}

}  // namespace vecdb::http
