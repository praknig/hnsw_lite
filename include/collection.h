/**
 * @file collection.h
 * @brief One object for documents: a dense vector, text and a sparse vector,
 *        each optional, with metadata, under one ID space; hybrid search by
 *        default; durable as a whole.
 *
 * A Collection keeps up to three sides, and a graph for each named vector, each
 * holding the documents that have that part:
 *  - dense:  an HnswIndex of the documents' vectors (options.dim > 0);
 *  - text:   a SparseIndex of BM25 weights of the documents' text (options.text);
 *  - sparse: a SparseIndex of learned sparse vectors such as SPLADE (options.sparse);
 *  - named vectors: an HnswIndex or a MultiVectorIndex each (options.vectors).
 * Text and learned sparse vectors are kept apart because their term numbers
 * mean different things. Metadata, text and the ID table live in the
 * collection itself, so filters reach every side.
 *
 * A change is checked in full before anything is touched, logged once (when
 * durable), and applied to every side; if a later side runs out of memory the
 * earlier ones are restored. If even that fails, the collection refuses further
 * changes (searches continue) until it is reopened.
 *
 * search() takes any combination of a vector, text, a sparse vector and named vectors: one
 * side gives that side's ranking, several are fused by Reciprocal Rank Fusion
 * (or weighted scores).
 */
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <thread>
#include <string>
#include <unordered_map>
#include <vector>

#include "facets.h"
#include "change_log.h"
#include "durable.h"
#include "hnsw_index.h"
#include "multivector.h"
#include "observe.h"
#include "sparse.h"

namespace vecdb {

/// How maintenance runs: only when maintain() is called, or also on a background thread.
enum class Maintenance { Manual, Background };

/// When maintenance work is due. Churn is dense vectors replaced or removed
/// since that work last ran, over the live ones (additions do not damage the graph).
struct MaintenancePolicy {
    Maintenance mode = Maintenance::Manual;
    std::chrono::milliseconds interval{1000};  ///< Background: how often to look for due work
    std::chrono::milliseconds budget{250};     ///< Background: time per round for health checks and upkeep
    // Checkpoints (durable collections): the log since the last snapshot.
    std::uint64_t checkpoint_bytes = 64ull << 20;
    std::uint64_t checkpoint_records = 100000;
    std::chrono::seconds checkpoint_age{600};  ///< and once this long has passed since the last one, if anything was logged
    // The dense side.
    double health_check_churn = 0.05;  ///< check reachability past this; upkeep if anything is wrong
    double upkeep_churn = 0.2;         ///< upkeep past this, whatever the health
    std::size_t upkeep_nodes = 0;      ///< nodes per upkeep call (0: no limit; the budget still applies)
    double rebuild_check_churn = 0.5;  ///< with a codec: check its drift past this
    double rebuild_drift = 4.0;        ///< rebuild when its error exceeds this many times a retrained one's
};

/// What a maintenance round did, and why.
struct MaintenanceReport {
    std::chrono::system_clock::time_point when{};
    std::chrono::microseconds elapsed{0};
    std::optional<HealthReport> health;  ///< if a health check ran
    bool upkept = false;
    UpkeepStats upkeep;
    bool rebuilt = false;
    RebuildStats rebuild;
    bool checkpointed = false;
    std::uint64_t checkpoint_lsn = 0;
    bool budget_exhausted = false;   ///< due work was left for the next round
    std::vector<std::string> notes;  ///< each decision, in words
    std::string error;               ///< background rounds: what stopped this one
};

/// The counters maintenance decides from.
struct MaintenanceStatus {
    std::uint64_t log_bytes = 0;       ///< log since the last snapshot (durable collections)
    std::uint64_t log_records = 0;
    std::chrono::seconds since_checkpoint{0};
    double churn_since_upkeep = 0;
    double churn_since_rebuild = 0;
    std::size_t rounds = 0;            ///< maintenance rounds run
};

/// Ready-made settings (CollectionOptions::preset).
enum class Preset {
    Balanced,    ///< M 16, ef_construction 200 (24 and 300 from a million vectors); full precision; search beam 128
    HighRecall,  ///< M 32, ef_construction 400 (48 and 500 from a million); full precision; search beam 256
    LowMemory,   ///< M 12, ef_construction 150; SQ8 codes only (vectors about 4x smaller); search beam 128
};

/// Opt-in expiry. Saved with the collection (see set_ttl); for an existing collection, opening it
/// with expiry enabled switches it on, and leaving it out never switches it off
/// (expiry times themselves are stored in metadata).
struct TtlOptions {
    bool enabled = false;
    /// The lifetime of a document added without Document::expires_at, in
    /// milliseconds (0: such documents never expire).
    std::int64_t default_ms = 0;
};

/// One more vector per document, under a name of its own and in a graph of its own: a
/// title's embedding beside the body's, an image's beside the text's, or (multi) the many
/// vectors of a late-interaction model such as ColBERT.
struct VectorField {
    std::string name;
    std::size_t dim = 0;
    Metric metric = Metric::Cosine;
    bool multi = false;  ///< any number of vectors per document, compared by MaxSim (see multivector.h)
    HnswParams hnsw;
};

struct CollectionOptions {
    std::size_t dim = 0;             ///< dense vector length; 0: no dense side
    Metric metric = Metric::Cosine;
    HnswParams hnsw;
    Schema schema = Schema::dynamic();
    bool text = true;                ///< a BM25 side for documents' text
    Bm25Params bm25;                 ///< avg_doc_length: set it near your corpus' mean token count
    bool sparse = false;             ///< a side for learned sparse vectors (SPLADE)
    bool store_text = true;          ///< keep the text, for get() and search results
    DurableOptions durability;       ///< for open()
    MaintenancePolicy maintenance;   ///< not stored: load() starts with Manual
    std::size_t ef = 0;              ///< default dense search beam (0: max(candidates, 64)); not stored
    /// Named vectors, beside or instead of the main one (`dim`). Names must be unique and not
    /// empty. Saved with the collection.
    std::vector<VectorField> vectors;
    /// Tenants (namespaces): the metadata field (a keyword) that says whose a document is.
    /// Each tenant then has indexes of its own inside the collection: a tenant's search costs
    /// what its own documents cost, finds them as well as in a collection of their own, and
    /// cannot meet another tenant's. Every document needs the field; every search names a
    /// tenant (CollectionSearchOptions::tenant), or says all_tenants. See also
    /// Collection::tenant(). Saved with the collection. Empty: no tenants.
    std::string tenant_field;

    /// Settings for `dim`-dimensional vectors (0: text or sparse only) and about
    /// `expected_size` documents: graph, compression and search beam as the preset
    /// says, cosine distance, BM25 text, and background maintenance. Adjust any
    /// field afterwards. Throws std::invalid_argument for an unknown preset.
    static CollectionOptions preset(std::size_t dim, Preset preset = Preset::Balanced, std::size_t expected_size = 100000);
    /// Opt-in: documents expire (see TtlOptions). Saved with the collection.
    TtlOptions ttl;
    /// Opt-in: string keys (any string: names, UUIDs). A key's id is
    /// Collection::id_of(key), a 64-bit hash; the key itself is kept in metadata
    /// and checked, so two keys with the same hash are refused, never mixed up.
    /// Saved with the collection: kept by load() and open() (see TtlOptions).
    bool string_ids = false;
};

/// A document. Every part is optional; a part the collection was not created
/// for is an error.
struct Document {
    std::vector<float> vector;
    std::string text;
    SparseVector sparse;
    Metadata metadata;
    /// Named vectors (CollectionOptions::vectors), by name. Of a multi field: any number of
    /// vectors, one after another.
    std::map<std::string, std::vector<float>> vectors;
    /// When the document expires, in milliseconds since 1970 (see parse_date, now_ms).
    /// Only with CollectionOptions::ttl enabled; otherwise the default lifetime applies.
    std::optional<std::int64_t> expires_at;
};

/// A document read back. text is empty unless store_text.
struct DocumentRecord {
    std::uint64_t id = 0;
    std::optional<std::vector<float>> vector;
    std::string text;
    std::optional<SparseVector> sparse;
    Metadata metadata;
    std::map<std::string, std::vector<float>> vectors;  ///< the named vectors it has
    std::optional<std::string> key;          ///< with string ids: the document's key
    std::optional<std::int64_t> expires_at;  ///< with expiry: when it expires
};

/// Options of Collection::scan().
struct CollectionScanOptions {
    std::optional<Filter> filter;        ///< only documents matching it (all if empty)
    std::size_t limit = 100;             ///< documents per page, at least 1
    std::optional<std::uint64_t> after;  ///< continue after this ID (CollectionPage::next of the previous page)
    bool with_vectors = true;            ///< the dense, sparse and named vectors
    bool with_text = true;
    bool with_metadata = true;           ///< keys and expiry times come back either way
};

/// One page of Collection::scan(): pass `next` as CollectionScanOptions::after to get
/// the following page; it is empty on the last page.
struct CollectionPage {
    std::vector<DocumentRecord> documents;
    std::optional<std::uint64_t> next;
};

struct CollectionQuery {
    std::vector<float> vector;  ///< dense query (empty: none)
    std::string text;           ///< BM25 query (empty: none)
    SparseVector sparse;        ///< learned sparse query (empty: none)
    /// Queries of named vectors, by name. Of a multi field: one or more vectors.
    std::map<std::string, std::vector<float>> vectors;
};

struct CollectionSearchOptions {
    std::optional<Filter> filter;                    ///< on the collection's metadata, for every side
    std::function<bool(std::uint64_t)> predicate;    ///< must be thread-safe if used concurrently
    Fusion fusion = Fusion::Rrf;
    double rrf_k = 60.0;
    double vector_weight = 1.0, text_weight = 1.0, sparse_weight = 1.0;
    std::size_t candidates = 0;  ///< per side; 0: max(4 * k, 20)
    std::size_t ef = 0;          ///< dense beam width; 0: CollectionOptions::ef, else 64; at least `candidates`
    std::map<std::string, double> vector_weights;  ///< of named vectors; 1 where not given
    /// Choose the dense beam (the main and the single named vectors) for this recall instead
    /// of `ef`: see SearchOptions::target_recall.
    std::optional<double> target_recall;
    /// With CollectionOptions::tenant_field: whose documents to search. A tenant without
    /// documents gives no results. Without tenants, setting either is an error, as is
    /// setting neither (or both) with them (std::invalid_argument).
    std::optional<std::string> tenant;
    bool all_tenants = false;  ///< search every tenant's documents (text scores: by each tenant's own term statistics)
    bool with_metadata = false;
    bool with_text = false;
    /// Stop every side when this moment passes, or when another thread sets the
    /// flag: the hits found so far are returned (fused and sorted), and
    /// *stopped_early, if given, is set to true.
    std::optional<std::chrono::steady_clock::time_point> deadline;
    const std::atomic<bool>* cancel = nullptr;
    bool* stopped_early = nullptr;
    /// Opt-in re-scoring of the fused hits by metadata: recency decay, confidence
    /// multipliers, boosts (see ScoreModifiers). Hits then carry base_score.
    std::optional<ScoreModifiers> modifiers;
    /// Opt-in diversity (maximal marginal relevance): 1 keeps the ranking, lower
    /// values trade relevance for variety, choosing each next hit by
    /// diversity x relevance (the score divided by the best hit's) - (1 - diversity) x
    /// its highest cosine similarity to the hits already chosen. In [0, 1]; needs a dense side.
    std::optional<double> diversity;
};

struct CollectionHit {
    std::uint64_t id = 0;
    double score = 0;  ///< fused, higher is better
    std::optional<std::size_t> vector_rank, text_rank, sparse_rank;  ///< 1-based
    std::optional<float> vector_distance;
    std::optional<float> text_score, sparse_score;  ///< dot products
    /// Named vectors: the 1-based rank and the distance in each list that found it (multi
    /// fields: the MaxSim distance, see multivector.h).
    std::map<std::string, std::pair<std::size_t, float>> vectors;
    std::optional<Metadata> metadata;
    std::optional<std::string> text;
    std::optional<double> base_score;                   ///< the fused score before modifiers (when they apply)
    std::optional<std::string> key;                     ///< with string ids: the document's key
};

/// Recommendation examples (Collection::recommend), by document ID.
struct Recommend {
    std::vector<std::uint64_t> positive;  ///< at least one: documents like these
    std::vector<std::uint64_t> negative;  ///< documents unlike these
};

/// Group-by settings (Collection::search_groups).
struct GroupBy {
    std::string field;               ///< a keyword, integer or boolean field
    std::size_t groups = 10;         ///< how many values (groups)
    std::size_t per_group = 3;       ///< the best documents kept per group
    std::size_t max_candidates = 0;  ///< widen the search up to this many documents (0: all of them)
};

/// One value of the field, and its best documents, best first.
struct CollectionGroup {
    Value value;
    std::vector<CollectionHit> hits;
};

/// A tenant, and how many documents it has (Collection::tenants).
struct TenantInfo {
    std::string name;
    std::size_t documents = 0;
};

class Collection;

/**
 * @brief One tenant's part of a collection (Collection::tenant): the same operations, on its
 *        own documents only.
 *
 * What it adds, it adds as the tenant's; what it reads, changes or removes is the tenant's or
 * nothing: another tenant's document is as good as absent. IDs are the collection's (adding
 * under an ID another tenant uses throws std::invalid_argument); string keys are the
 * tenant's own, so two tenants can use the same key. A light handle: copy it freely, but it
 * must not outlive the collection. The tenant exists while it has documents.
 */
class CollectionTenant {
public:
    const std::string& name() const { return name_; }

    /// As Collection's. The tenant field may be left out of the metadata; naming another
    /// tenant there throws std::invalid_argument.
    void add(std::uint64_t id, const Document& document);
    bool upsert(std::uint64_t id, const Document& document);
    bool remove(std::uint64_t id);
    std::size_t remove_where(const Filter& filter);
    /// Removes the tenant's every document: takes no longer than forgetting them.
    std::size_t clear();
    bool set_metadata(std::uint64_t id, const Metadata& metadata);

    bool contains(std::uint64_t id) const;
    std::optional<DocumentRecord> get(std::uint64_t id) const;
    std::size_t size() const;
    std::size_t count_where(const Filter& filter) const;
    CollectionPage scan(const CollectionScanOptions& options = {}) const;
    std::vector<FacetResult> facets(const std::vector<FacetRequest>& requests, const std::optional<Filter>& filter = std::nullopt) const;
    std::vector<FacetResult> facets_for(std::span<const std::uint64_t> ids, const std::vector<FacetRequest>& requests) const;
    std::vector<CollectionHit> search(const CollectionQuery& query, std::size_t k, const CollectionSearchOptions& options = {}) const;
    std::vector<CollectionGroup> search_groups(const CollectionQuery& query, const GroupBy& group_by, const CollectionSearchOptions& options = {}) const;
    std::vector<CollectionHit> recommend(const Recommend& examples, std::size_t k, const CollectionSearchOptions& options = {}) const;

    void add(std::string_view key, const Document& document);
    bool upsert(std::string_view key, const Document& document);
    bool remove(std::string_view key);
    bool contains(std::string_view key) const;
    std::optional<DocumentRecord> get(std::string_view key) const;
    /// The ID a key of this tenant has.
    std::uint64_t id_of(std::string_view key) const;

private:
    friend class Collection;
    CollectionTenant(Collection& c, std::string name) : c_(&c), name_(std::move(name)) {}
    Document owned(const Document& document) const;
    Filter mine() const;
    CollectionSearchOptions within(const CollectionSearchOptions& options) const;
    Collection* c_;
    std::string name_;
};

class Collection {
public:
    /// An in-memory collection. Throws std::invalid_argument for invalid options
    /// (no side at all, invalid HNSW or BM25 settings).
    explicit Collection(CollectionOptions options);
    Collection(const Collection&) = delete;
    Collection& operator=(const Collection&) = delete;
    ~Collection();

    /// A durable collection in `dir`: created, or recovered (see durable.h).
    /// When recovering, dim, metric, the sides, the named vectors, tenant_field and the text
    /// analysis (bm25.unicode, stop_words, stem) must match the stored ones
    /// (std::invalid_argument); durability, maintenance, ef and hnsw.colocate_links come from
    /// `options`, which can also switch ttl and string_ids on; the rest from the directory.
    static std::unique_ptr<Collection> open(const std::string& dir, CollectionOptions options, RecoveryStats* stats = nullptr);
    /// A snapshot and a new log segment (durable collections only: std::logic_error).
    std::uint64_t checkpoint();
    /// Of a durable one: bytes of the write-ahead log not flushed to disk yet, which a power
    /// failure now would lose. 0 with Durability::Synced.
    std::uint64_t unsynced_log_bytes() const { return log_.unsynced(); }

    /// Reports searches and changes to `observer` from now on (null: to nobody); see observe.h.
    void observe(std::shared_ptr<Observer> observer, ObserveOptions options = {}) { observed_.set(std::move(observer), std::move(options)); }
    bool durable() const { return durable_ != nullptr; }

    /// Adds a document (std::invalid_argument for a duplicate ID or invalid parts).
    void add(std::uint64_t id, const Document& document);
    /// Adds or replaces the whole document; returns true if added.
    bool upsert(std::uint64_t id, const Document& document);
    bool remove(std::uint64_t id);
    std::size_t remove_batch(std::span<const std::uint64_t> ids);
    std::size_t remove_where(const Filter& filter);
    /// Changes only the given fields (unset() clears one). False if unknown.
    bool set_metadata(std::uint64_t id, const Metadata& metadata);
    std::size_t set_metadata_where(const Filter& filter, const Metadata& changes);

    bool contains(std::uint64_t id) const;
    std::size_t size() const;
    std::size_t count_where(const Filter& filter) const;
    /// Keeps exact value counts for a keyword, boolean or tag-set metadata field: facets
    /// over every document then read the counts instead of the documents, and count_where,
    /// remove_where, set_metadata_where, scan and group-by read only the documents that can
    /// match (search() still estimates matches from a sample). Logged for durable collections, kept by save().
    /// Throws std::invalid_argument for an unknown field, or an integer or float one.
    void create_payload_index(std::string_view field);
    /// The metadata schema in force: its mode, and every field with its type (for a
    /// dynamic schema, the fields seen so far). Also in options().schema.
    Schema schema() const;
    /// The metadata fields with a payload index.
    std::vector<std::string> payload_indexes() const;
    /// Faceted counts (see facets.h): for each request, how many documents hold each value
    /// of a metadata field, over every document or those matching `filter`; expired
    /// documents are never counted. Throws std::invalid_argument for an invalid request,
    /// or an unknown field under a strict schema, before counting anything.
    std::vector<FacetResult> facets(const std::vector<FacetRequest>& requests, const std::optional<Filter>& filter = std::nullopt) const;
    /// Faceted counts over the documents with these IDs, such as a search's top hits. IDs
    /// not stored (or expired) are skipped; a repeated ID is counted once.
    std::vector<FacetResult> facets_for(std::span<const std::uint64_t> ids, const std::vector<FacetRequest>& requests) const;
    std::optional<DocumentRecord> get(std::uint64_t id) const;
    /// Lists documents a page at a time, in ascending ID order, optionally only those
    /// matching a filter; expired documents are left out, as everywhere. Pass the page's
    /// `next` as `after` for the following page. Each page is read under one lock, so it
    /// is consistent; changes between pages never repeat or skip a document that stays
    /// stored. Each page costs one pass over the collection: use large pages (thousands)
    /// to read a large collection. Throws std::invalid_argument if limit is 0.
    CollectionPage scan(const CollectionScanOptions& options = {}) const;
    /// A copy of the options, taken under the lock (set_ttl and set_string_ids may
    /// change them from another thread).
    CollectionOptions options() const;

    /// The k best documents for the query (at least one part; std::invalid_argument
    /// otherwise, or for a part the collection does not have).
    std::vector<CollectionHit> search(const CollectionQuery& query, std::size_t k, const CollectionSearchOptions& options = {}) const;
    /// Group-by: the `groups` best values of a field, each with its `per_group` best
    /// documents. Groups are ranked by their best document, as search() ranks them with the
    /// same query and options; the search widens (4x at a time) until the groups are found.
    /// A group with fewer than `per_group` documents among those ranked is then filled by a
    /// search restricted to its value (the options' filter and field = value), which a
    /// payload index on the field makes cheap. With an exact single-list search (text,
    /// sparse, or vectors through an exact plan) the result equals grouping the full ranking;
    /// with fusion, a group's documents are ranked within the group. With `max_candidates`,
    /// groups and documents come from the best `max_candidates` documents only. The field
    /// is a keyword, integer or boolean field (anything else throws std::invalid_argument);
    /// documents without it belong to no group. Runs under one read lock.
    std::vector<CollectionGroup> search_groups(const CollectionQuery& query, const GroupBy& group_by, const CollectionSearchOptions& options = {}) const;
    /// Recommendation: documents like the `positive` examples and unlike the `negative`
    /// ones, by their vectors: a vector search from avg(positive) (with negatives,
    /// 2 avg(positive) - avg(negative)), each example normalized first for cosine. The
    /// examples themselves are never returned; options apply as in search() (filters,
    /// ef, metadata and text in the hits). Throws std::invalid_argument without a positive
    /// example, for an unknown or expired document, one without a vector, one listed as
    /// both, or a collection without vectors. Under one read lock.
    std::vector<CollectionHit> recommend(const Recommend& examples, std::size_t k, const CollectionSearchOptions& options = {}) const;

    void save(const std::string& path) const;
    void save(std::ostream& out) const;
    static std::unique_ptr<Collection> load(const std::string& path);
    static std::unique_ptr<Collection> load(std::istream& in);

    /// Applies logged records, as recovery does; returns true if an unfinished
    /// final operation was dropped (see HnswIndex::replay).
    bool replay(std::span<const WalRecord> records);

    /// With expiry: removes every expired document; returns how many. Expired
    /// documents are already hidden from searches, counts and lookups; this frees
    /// them (maintain() calls it too). 0 without expiry.
    std::size_t remove_expired();

    /// String keys (CollectionOptions::string_ids; std::logic_error otherwise).
    /// add() also throws std::invalid_argument when another key has the same id.
    static std::uint64_t id_of(std::string_view key);
    /// Changes only the given fields of the document stored under `key`; false if
    /// there is none (a document stored under another key is never touched).
    bool set_metadata(std::string_view key, const Metadata& metadata);
    /// The runtime settings for expiry and string keys, at any time. Throws std::invalid_argument if a strict
    /// schema lacks the reserved field (_expires_at, an Int; _key, a Keyword):
    /// declare it when creating the collection.
    void set_ttl(const TtlOptions& ttl);
    void set_string_ids(bool on);
    void add(std::string_view key, const Document& document);
    bool upsert(std::string_view key, const Document& document);
    bool remove(std::string_view key);
    bool contains(std::string_view key) const;
    std::optional<DocumentRecord> get(std::string_view key) const;

    /// Runs the maintenance that is due (see MaintenancePolicy): a health check and
    /// upkeep of the dense side within `budget` (0: no limit), a rebuild if its
    /// codec drifted (once started, a rebuild runs to the end), then a checkpoint if
    /// the log has grown; expired documents are removed. Searches and changes continue
    /// meanwhile, except that upkeep holds the dense side alone. Maintenance is not
    /// logged: the next snapshot keeps its effect (none is written if no change was logged). Refused from inside a search
    /// (std::logic_error).
    MaintenanceReport maintain(std::chrono::milliseconds budget = std::chrono::milliseconds(0));
    /// Builds every graph again from its live vectors (retraining codecs, unless told not
    /// to), and drops removed documents from the text and sparse sides: as small, and as
    /// good, as if only what is stored now had ever been added. Searches and changes
    /// continue meanwhile. Not logged, like maintain(). Refused from inside a search.
    RebuildStats rebuild(const RebuildOptions& options = {});
    /// Changes the policy; starts or stops the background thread as needed.
    /// Throws std::invalid_argument for intervals under 1 ms or negative thresholds.
    void set_maintenance(const MaintenancePolicy& policy);
    std::optional<MaintenanceReport> last_maintenance() const;
    MaintenanceStatus maintenance_status() const;

    /// The part of the collection that is `name`'s. Throws std::logic_error without
    /// CollectionOptions::tenant_field, std::invalid_argument for an empty name.
    CollectionTenant tenant(std::string name);
    /// Every tenant that has documents, by name.
    std::vector<TenantInfo> tenants() const;

    /// Read-only access to the sides (null if absent), e.g. for health reports. With
    /// tenants, each has its own: see the second form (null for an unknown tenant too),
    /// whose result lasts only while the tenant has documents.
    const HnswIndex* dense_index() const { return shared_ ? shared_->dense.get() : nullptr; }
    const SparseIndex* text_index() const { return shared_ ? shared_->text.get() : nullptr; }
    const SparseIndex* sparse_index() const { return shared_ ? shared_->sparse.get() : nullptr; }
    const HnswIndex* dense_index(std::string_view tenant) const;
    /// A single named vector's index, or a multi one's (null if there is none so named).
    const HnswIndex* vector_index(std::string_view field, std::string_view tenant = {}) const;
    const MultiVectorIndex* multivector_index(std::string_view field, std::string_view tenant = {}) const;

private:
    friend class CollectionTenant;
    struct Prepared;  // a checked document (its metadata is checked under the lock)
    /// Vectors replaced or dropped since a graph was last looked after (maintain()).
    struct Churn {
        std::atomic<std::uint64_t> upkeep{0}, rebuild{0};
    };
    /// The indexes of a set of documents: all of them, or one tenant's.
    struct Sides {
        std::unique_ptr<HnswIndex> dense;
        std::unique_ptr<SparseIndex> text, sparse;
        struct Named {  // as CollectionOptions::vectors, in order; one of the two is set
            std::unique_ptr<HnswIndex> single;
            std::unique_ptr<MultiVectorIndex> multi;
            Churn churn;
        };
        std::vector<std::unique_ptr<Named>> named;
        Churn churn;                // of the dense side
        std::size_t documents = 0;  // under the collection's lock
    };
    /// What each side holds of a document.
    struct Parts {
        std::optional<std::vector<float>> vector;
        std::optional<SparseVector> text, sparse;
        std::vector<std::optional<std::vector<float>>> named;
    };
    std::shared_ptr<Sides> make_sides() const;
    std::size_t side_count() const { return 3 + options_.vectors.size(); }
    bool has_side(std::size_t side) const;
    void read_side(const Sides& s, std::size_t side, std::uint64_t id, Parts& out) const;
    void set_side(Sides& s, std::size_t side, std::uint64_t id, const Parts& parts, const HnswIndex::UpsertPlan* plan) const;
    Sides& home(NodeId slot) const { return options_.tenant_field.empty() ? *shared_ : *home_[slot]; }
    /// The tenant a (validated) document is of; empty without tenants.
    std::string tenant_of(const Metadata& metadata) const;
    std::shared_ptr<Sides> find_sides(std::string_view tenant) const;  // null: no such tenant
    std::vector<std::pair<std::string, std::shared_ptr<Sides>>> all_sides() const;
    std::size_t field_index(std::string_view name) const;  // throws for an unknown one
    void check_tenant_unchanged(const Metadata& changes, std::span<const NodeId> slots) const;
    /// add and upsert, by ID or by key; with `only`, refusing to touch another tenant's document.
    bool write(std::uint64_t id, Prepared& p, bool may_replace, const std::string_view* key, const std::string* only);
    std::vector<FacetResult> count_these(std::span<const std::uint64_t> ids, const std::vector<FacetRequest>& requests, const std::string* only) const;
    /// Removes those stored: with `only`, of that tenant's documents; with `key`, of those stored under it.
    std::size_t remove_some(std::span<const std::uint64_t> ids, const std::string* only, const std::string_view* key = nullptr,
                            const Filter* still = nullptr);  // still: only those that match it now
    std::size_t forget_tenants(std::vector<std::uint64_t>& known);
    void check_query(const CollectionQuery& query, const CollectionSearchOptions& options) const;  // search's validation
    void check_scope(const CollectionSearchOptions& options) const;  // tenant and all_tenants, as options_ needs them
    bool change_metadata(std::uint64_t id, const Metadata& metadata, const std::string* only);
    void count_churn(Sides& s, const Parts& old) const;  // the vectors of a document replaced or removed
    void release_slot(NodeId slot);  // of a removed document; free_ has room
    std::vector<CollectionHit> search_unlocked(const CollectionQuery& query, std::size_t k, const CollectionSearchOptions& options,
                                               const std::vector<std::uint64_t>* among = nullptr, SearchStats* work = nullptr) const;  // among: only these documents, exactly
    /// The runtime settings (expiry, string keys), read once under the lock: an operation
    /// uses one consistent snapshot, as if it ran entirely before or after a change.
    struct Runtime {
        TtlOptions ttl;
        bool string_ids = false;
    };
    Runtime runtime() const;
    /// Changes the runtime settings under the lock: checked (check_runtime), logged for
    /// durable collections (so they survive a crash), then applied.
    void change_settings(const Runtime& next);
    Prepared prepare_keyed(const Document& d, std::optional<std::string_view> key, const Runtime& rt) const;
    std::optional<Filter> alive_filter() const;  // expiry: not yet expired (none without expiry)
    bool expired(NodeId slot) const;
    void fill_reserved(Metadata& md, std::optional<std::string>& key, std::optional<std::int64_t>* expires) const;
    std::uint64_t keyed_id(std::string_view key, const Runtime& rt) const;
    void check_runtime(const TtlOptions& ttl, bool string_ids) const;  // a strict schema has the reserved fields
    bool replaying_ = false;  // replay(): documents applied exactly as logged (expiry and keys included)
    Prepared prepare(const Document& d) const;
    /// The dense side's new links, decided under the shared lock while searches run (none
    /// without a vector, or for a new tenant); apply_upsert uses them if nothing changed
    /// that side since.
    void plan_dense(std::uint64_t id, Prepared& p) const;
    bool apply_upsert(std::uint64_t id, const Prepared& p);
    bool apply_remove(std::uint64_t id);
    void check_changeable() const;
    bool searching_here() const;  // inside a search of this collection, on this thread
    std::vector<NodeId> matching(const Filter& filter) const;
    /// The document in `slot` (live), with the parts asked for. Under the lock.
    DocumentRecord record_unlocked(NodeId slot, bool vectors, bool text, bool metadata) const;
    void save_unlocked(std::ostream& out) const;

    CollectionOptions options_;
    Bm25 bm25_;
    std::shared_ptr<Sides> shared_;  // without tenants: every document's
    std::map<std::string, std::shared_ptr<Sides>, std::less<>> tenants_;  // with them: each tenant's (only those with documents)
    std::vector<Sides*> home_;       // with tenants: whose the document in each slot is
    MetadataStore metadata_;
    std::unordered_map<std::uint64_t, NodeId> slot_of_;
    std::vector<std::uint64_t> id_of_;
    std::vector<std::uint8_t> live_;
    std::vector<std::string> texts_;
    std::vector<NodeId> free_;
    bool failed_ = false;  // a rollback failed: changes refused
    mutable SharedMutex mutex_;  // not std::shared_mutex: see SharedMutex
    detail::Observed observed_{"collection"};
    ChangeLog log_{&observed_};
    std::shared_ptr<detail::DurableState> durable_;
    // Maintenance.
    void stop_maintenance();
    std::atomic<std::uint64_t> checkpoint_lsn_{1};      // the last snapshot's LSN
    std::atomic<std::int64_t> checkpoint_time_{0};      // and when it was taken (steady clock, ns)
    void start_maintenance(const MaintenancePolicy& policy);
    std::mutex maintenance_mutex_;                      // one round at a time
    mutable std::mutex report_mutex_;
    std::optional<MaintenanceReport> last_report_;
    std::size_t rounds_ = 0;
    struct Maintainer {
        std::thread thread;
        std::mutex m;
        std::condition_variable wake;
        bool stopping = false;
    };
    OfThisProcess<Maintainer> maintainer_;
};

}  // namespace vecdb
