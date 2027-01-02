/**
 * @file flat_index.h
 * @brief Exact brute-force search: compares the query with every stored vector.
 */
#pragma once
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <exception>
#include <optional>
#include <span>
#include <unordered_set>
#include <vector>

#include "distance.h"
#include "facets.h"
#include "filter.h"
#include "health.h"
#include "wal_ops.h"
#include "change_log.h"
#include "durable.h"
#include "wal.h"
#include "id_map.h"
#include "metadata.h"
#include "prepared_vector.h"
#include "search_result.h"
#include "codec.h"
#include "original_store.h"
#include "thread_pool.h"
#include "vector_store.h"

namespace vecdb {

/**
 * @brief Exact nearest-neighbor index ("flat" = no structure, just one list).
 *
 * How it works:
 *  - add() normalizes the vector if needed (PreparedVector), registers the
 *    user ID (IdMap), stores the values (VectorStore) and the metadata
 *    (MetadataStore), all-or-nothing.
 *  - search() computes the distance from the query to every eligible vector
 *    (passing the filter and predicate, if any) and keeps the k closest.
 *  - remove() deletes for real with swap-with-last: the last vector and its
 *    metadata move into the removed vector's slot. No tombstones, and the
 *    removed ID can be added again immediately.
 *  - search_batch() compares blocks of stored vectors with blocks of queries
 *    (tiling), so each vector loaded into the cache serves many queries.
 *  - search_range() returns every eligible vector within a radius.
 *
 * Results are exact, sorted closest first; equal distances are ordered by
 * internal position (insertion order until a removal moves a vector).
 *
 * Threading: safe from any number of threads; searches (also batch and range)
 * run in parallel, changes one at a time (see IndexLock in thread_pool.h).
 */
class FlatIndex {
public:
    /// Creates an empty index for vectors of `dim` floats. `schema` defines the
    /// metadata fields (dynamic by default: fields are created on first use).
    /// `quantization`: compact storage of vectors (see QuantizationParams); exact
    /// searches then compare codes and re-rank the best at full precision.
    /// `ivf`: an inverted file (see IvfParams), for example with a PQ codec (IVF-PQ).
    FlatIndex(std::size_t dim, Metric metric, Schema schema = Schema::dynamic(), QuantizationParams quantization = {},
              IvfParams ivf = {});

    /// Stores a vector, with optional metadata, under the user's `id`. Throws
    /// std::invalid_argument on a wrong dimension, NaN or infinity, an ID that is
    /// currently stored, or invalid metadata. All-or-nothing.
    void add(std::uint64_t id, std::span<const float> vector, const Metadata& metadata = {});

    /// Adds many vectors at once. `vectors` holds ids.size() vectors back to
    /// back; `metadata`, if given, has one entry per vector. The index's lock is
    /// held throughout, so searches wait and then see all of the batch or none of it.
    ///
    /// **All or nothing.** Every vector, ID (against the index and within the
    /// batch) and metadata entry is checked before anything changes; any problem
    /// throws std::invalid_argument and leaves the index unchanged.
    /// If memory runs out partway, every vector added so far is taken out
    /// again, and the index is exactly as before. Inserting into a Flat index
    /// is a copy, so it runs on the calling thread; `threads` is accepted for
    /// symmetry with HnswIndex.
    /// `options` adds a deadline, cancellation and progress reports (see
    /// OperationOptions); a cancelled batch is undone and throws Cancelled.
    void add_batch(std::span<const std::uint64_t> ids, std::span<const float> vectors, std::size_t threads = 0,
                   const OperationOptions& options = {});
    void add_batch(std::span<const std::uint64_t> ids, std::span<const float> vectors,
                   std::span<const Metadata> metadata, std::size_t threads = 0, const OperationOptions& options = {});

    /// A health report (see health.h): storage, IVF list balance and drift,
    /// compression drift, an estimate of recall, and the removals and updates
    /// since the last upkeep. Takes the shared lock; then runs sampled searches.
    HealthReport health(const HealthOptions& options = {}) const;

    /// Retrains the codec and the IVF lists on the current vectors while the index
    /// stays in use (see RebuildOptions): under the lock, a snapshot of the stored
    /// vectors; without it, training, and every snapshot vector's new code and
    /// list; under the lock again, rows changed meanwhile are encoded and assigned
    /// anew, and everything swapped in at once. Rows stay packed, so a flat index
    /// has nothing else to rebuild. Needs memory for a copy of the stored vectors.
    /// One rebuild at a time (std::logic_error); a deadline or cancellation throws
    /// Cancelled and leaves the index as it is; so does running out of memory.
    RebuildStats rebuild(const RebuildOptions& rebuild_options = {}, const OperationOptions& options = {});

    /// Write-ahead logging, as for HnswIndex (see there): every change is logged
    /// under the write lock before it is applied, a failed one followed by an
    /// abort record. compact() changes nothing in a flat index and is not logged.
    void attach_log(WalWriter log);
    std::optional<WalWriter> detach_log();
    /// Applies logged records in order (skipping aborted ones). No log may be
    /// attached (std::logic_error); FormatError for a record that cannot be applied.
    /// Returns true if the final operation failed on replay and was dropped: it was in
    /// progress when the process stopped (logged, failed, then stopped before its abort
    /// record). A failure anywhere else means the log does not match: FormatError.
    bool replay(std::span<const WalRecord> records);

    /// Opens a durable index directory (see durable.h): creates it with an empty
    /// index (dim, metric, schema, quantization, ivf as given), or recovers it, in which case the
    /// snapshot's settings apply and dim and metric must match it
    /// (std::invalid_argument otherwise). The log is attached; every change is
    /// logged until the index is destroyed. Throws std::runtime_error if another
    /// process has the directory open, FormatError if it cannot be recovered.
    static std::unique_ptr<FlatIndex> open_durable(const std::string& dir, std::size_t dim, Metric metric, Schema schema = Schema::dynamic(),
                                                   const QuantizationParams& quantization = {}, const IvfParams& ivf = {},
                                                   const DurableOptions& options = {},
                                                   RecoveryStats* stats = nullptr);
    /// Starts a new log segment and writes a snapshot as of that point (searches
    /// continue; changes wait while the snapshot is written), then deletes what the
    /// kept snapshots no longer need. Returns the snapshot's LSN. Also clears a
    /// failed log (the snapshot holds the true state). Only for durable indexes
    /// (std::logic_error).
    std::uint64_t checkpoint();
    /// Of a durable one: bytes of the write-ahead log not flushed to disk yet, which a power
    /// failure now would lose. 0 with Durability::Synced.
    std::uint64_t unsynced_log_bytes() const { return log_.unsynced(); }

    /// Reports searches and changes to `observer` from now on (null: to nobody); see observe.h.
    void observe(std::shared_ptr<Observer> observer, ObserveOptions options = {}) { observed_.set(std::move(observer), std::move(options)); }
    bool durable() const { return durable_ != nullptr; }

    /// "More like this": searches with the vector stored for `id`, under one lock
    /// (so it cannot change in between). Returns nothing if `id` is not stored.
    /// The record itself is left out unless `include_self` is true.
    std::optional<std::vector<SearchResult>> search_by_id(std::uint64_t id, std::size_t k, const SearchOptions& options = {},
                                                         bool include_self = false) const;

    /// The vector stored for `id`, exactly as it was given to add() or update()
    /// unless QuantizationParams (keep_full_vectors, originals) says to keep less;
    /// or nothing if `id` is not stored.
    std::optional<std::vector<float>> get_vector(std::uint64_t id) const;

    /// Codec functions: as on HnswIndex (train now, whether trained, a stored code).
    void train_codec();
    bool codec_trained() const;
    /// Whether full-precision vector values are stored: false once an index that
    /// keeps only codes (a codec, keep_full_vectors off) has been trained.
    bool has_vector_values() const {
        const auto guard = lock_.read();
        return vectors_.has_values();
    }
    const VectorCodec* codec() const { return codec_.get(); }  // for inspection, like HnswIndex::codec()
    std::optional<std::vector<std::uint8_t>> get_code(std::uint64_t id) const;
    const QuantizationParams& quantization() const { return quant_; }

    /// IVF: trains the lists on the stored vectors now (k-means) and assigns every
    /// vector to its nearest list; later vectors are assigned as they arrive.
    /// Training again replaces the lists. All or nothing. Throws std::logic_error
    /// without IvfParams::lists, std::invalid_argument with fewer vectors than lists.
    void train_lists();
    /// Whether searches use the lists (trained).
    bool lists_trained() const;
    /// The list holding `id`, or nothing if it is not stored or the lists are untrained.
    std::optional<std::uint32_t> list_of(std::uint64_t id) const;
    /// The number of vectors in each list (empty if untrained).
    std::vector<std::size_t> list_sizes() const;
    const IvfParams& ivf() const { return ivf_; }

    /// Removes every listed ID that is stored and returns how many it removed;
    /// unknown and repeated IDs are skipped. Always completes, like remove_where.
    std::size_t remove_batch(std::span<const std::uint64_t> ids);

    /// The vector and metadata of `id` together, or nothing if it is not stored.
    std::optional<Record> get(std::uint64_t id) const;

    /// Lists stored records a page at a time, in ascending ID order, optionally
    /// only those matching a filter (same rules as count_where). Each page
    /// continues after the last ID of the previous one (ScanOptions::after =
    /// Page::next), so changes between pages never repeat or skip a record that
    /// stays stored. Each page costs one pass over the index. Throws
    /// std::invalid_argument for a limit of 0.
    Page scan(const ScanOptions& options = {}) const;

    /// Removes every vector whose metadata matches `filter` (like SQL's DELETE
    /// WHERE) and returns how many it removed. The filter is evaluated once,
    /// before anything changes. A filter naming an unknown field throws
    /// std::invalid_argument under a strict schema (nothing changes) and matches
    /// nothing under a dynamic one. Searches see the index before or after, never
    /// in between.
    ///
    /// **Always complete:** once the filter is accepted, every match is removed
    /// (removal never allocates).
    std::size_t remove_where(const Filter& filter);

    /// Merges `changes` into the metadata of every vector matching `filter`, as
    /// set_metadata() does for one (Metadata::unset() removes a field), and
    /// returns how many it changed. The filter is evaluated once, before
    /// anything changes, so a change to the very field it tests applies to each
    /// matching vector exactly once.
    ///
    /// **All or nothing:** invalid changes throw std::invalid_argument, even if
    /// nothing matches; if memory runs out, no vector has changed. To achieve
    /// this the change is made on a copy of the metadata, swapped in when
    /// complete, so it needs extra memory about the size of the index's metadata
    /// while it runs.
    std::size_t set_metadata_where(const Filter& filter, const Metadata& changes);

    /// How many vectors match `filter`: a preview of remove_where or
    /// set_metadata_where. Same filter rules as those.
    std::size_t count_where(const Filter& filter) const;
    /// The metadata schema in force: its mode, and every field with its type (for a
    /// dynamic schema, the fields seen so far).
    Schema schema() const {
        const auto guard = lock_.read();
        return metadata_.current_schema();
    }
    /// The metadata fields with a payload index (create_payload_index).
    std::vector<std::string> payload_indexes() const {
        const auto guard = lock_.read();
        return metadata_.indexed_fields();
    }
    /// Faceted counts (see facets.h): for each request, how many vectors hold each value
    /// of a metadata field, over every vector or those matching `filter`. Throws
    /// std::invalid_argument for an invalid request, or an unknown field under a strict
    /// schema, before counting anything.
    std::vector<FacetResult> facets(const std::vector<FacetRequest>& requests, const std::optional<Filter>& filter = std::nullopt) const;
    /// Faceted counts over the vectors with these IDs, such as a search's top hits. IDs
    /// not stored are skipped; a repeated ID is counted once.
    std::vector<FacetResult> facets_for(std::span<const std::uint64_t> ids, const std::vector<FacetRequest>& requests) const;

    /// Deletes `id` for real (swap-with-last). Returns false if it is not stored.
    bool remove(std::uint64_t id);

    /// Replaces the vector stored under `id` in place, keeping its metadata.
    /// Returns false if `id` is not stored. Throws std::invalid_argument on a
    /// wrong dimension, NaN or infinity (checked first, even for an unknown ID).
    /// All-or-nothing.
    bool update(std::uint64_t id, std::span<const float> vector);

    /// Replaces the vector and its whole metadata (fields not given are cleared;
    /// to change some fields only, use set_metadata()). All-or-nothing.
    bool update(std::uint64_t id, std::span<const float> vector, const Metadata& metadata);

    /// Adds `id` if it is not stored, otherwise replaces its vector (keeping its
    /// metadata). Returns true if it was added, false if it was replaced.
    bool upsert(std::uint64_t id, std::span<const float> vector);

    /// Adds `id` with this metadata, or replaces its vector and whole metadata.
    /// Returns true if it was added, false if it was replaced.
    bool upsert(std::uint64_t id, std::span<const float> vector, const Metadata& metadata);

    /// True if `id` is stored.
    bool contains(std::uint64_t id) const;

    /// Replaces the given metadata fields of `id` (unset() clears one); other
    /// fields keep their values. Returns false if `id` is not stored. Throws
    /// std::invalid_argument on invalid metadata. All-or-nothing.
    bool set_metadata(std::uint64_t id, const Metadata& metadata);

    /// The metadata of `id`, or nothing if `id` is not stored.
    std::optional<Metadata> get_metadata(std::uint64_t id) const;

    /// Keeps exact value counts for a keyword, boolean or tag-set field (used by
    /// selective filters, facets and counts). Throws std::invalid_argument otherwise.
    void create_payload_index(std::string_view field) {
        const auto guard = lock_.write("create_payload_index");
        const ChangeLog::Scope logged(log_, log_.begin(walop::kCreatePayloadIndex, [&] { return walop::encode_field(field); }));
        metadata_.index_field(field);
    }

    /// Returns up to `k` closest vectors, closest first. A `k` larger than
    /// size() returns every vector. Throws std::invalid_argument if `query` has
    /// the wrong dimension or contains NaN or infinity.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k) const;

    /// Same, with a filter, predicate and statistics (see SearchOptions). A flat
    /// search is always exact, so the strategy setting has no effect.
    std::vector<SearchResult> search(std::span<const float> query, std::size_t k, const SearchOptions& options) const;

    /// Searches many queries at once (`dim` floats each, back to back), on
    /// `threads` threads (0 = one per hardware thread). Results are identical to
    /// separate search() calls. Every query is validated before any work.
    std::vector<std::vector<SearchResult>> search_batch(std::span<const float> queries, std::size_t k,
                                                        std::size_t threads = 0,
                                                        const SearchOptions& options = {}) const;

    /// Every eligible vector with distance <= `radius` (for L2, a squared
    /// distance: see l2_radius()), closest first, at most `max_results`.
    /// Throws std::invalid_argument for a NaN radius.
    std::vector<SearchResult> search_range(std::span<const float> query, float radius,
                                           std::size_t max_results = kNoLimit,
                                           const SearchOptions& options = {}) const;

    /// Swap-with-last never leaves holes in the vectors, so this only reclaims
    /// metadata strings no vector uses any more. Reports 0 vectors reclaimed.
    CompactStats compact(const OperationOptions& options = {}) {
        const auto guard = lock_.write("compact");
        detail::OperationControl control(options, 1);  // nothing to rebuild: one step
        metadata_.compact_dictionary();
        control.finish();
        removals_since_upkeep_ = updates_since_upkeep_ = 0;  // rows are packed: no change leaves a trace
        return {live_, 0};
    }

    /// Saves the whole index (vectors, graph, metadata, settings) to `path`. It is
    /// written to a temporary file next to it ("<path>.tmp-" and a unique
    /// suffix) and then renamed into place, so a failure never damages an
    /// existing file at `path`, and saves to one path at the same time each
    /// produce a complete file (the last one wins). Searches may run during a save;
    /// changes wait until it finishes. Throws std::runtime_error if the file
    /// cannot be written.
    void save(const std::string& path, const OperationOptions& options = {}) const;

    /// Saves to a stream (for example a std::ostringstream).
    /// With `options`: a deadline, cancellation and progress reports; a cancelled
    /// save throws Cancelled, leaving any existing file untouched and no temporary
    /// file (a stream may hold an incomplete index).
    void save(std::ostream& out, const OperationOptions& options = {}) const;

    /// Loads an index saved by save(). Throws FormatError if the file is damaged,
    /// truncated, from an unsupported version or of the other index kind (a
    /// failed load never produces a partly built index), and std::runtime_error
    /// if the file cannot be opened.
    /// Also loads a mapped file (save_mapped()), into memory: the index can then change.
    static std::unique_ptr<FlatIndex> load(const std::string& path, const LoadOptions& options = {});

    /// Loads from a stream, which must be seekable (files and string streams are).
    static std::unique_ptr<FlatIndex> load(std::istream& in, const LoadOptions& options = {});

    /// Saves a file that open_mmap() can use in place: see HnswIndex::save_mapped().
    void save_mapped(const std::string& path, const OperationOptions& options = {}) const;
    void save_mapped(std::ostream& out, const OperationOptions& options = {}) const;
    /// Opens such a file without reading it into memory, read-only: see HnswIndex::open_mmap().
    /// The members of an inverted file's lists are read into memory, like metadata.
    static std::unique_ptr<FlatIndex> open_mmap(const std::string& path, const LoadOptions& options = {});
    /// Whether this index was opened with open_mmap().
    bool is_mapped() const { return mapped_ != nullptr; }

    std::size_t size() const {
        const auto guard = lock_.read();
        return live_;
    }
    std::size_t deleted_count() const { return 0; }
    std::size_t capacity() const {
        const auto guard = lock_.read();
        return vectors_.size();
    }
    /// The dimension of vectors and queries as given.
    std::size_t dim() const { return input_dim_; }
    /// The dimensions stored and searched: dim(), or fewer with Matryoshka truncation.
    std::size_t indexed_dim() const { return vectors_.dim(); }
    Metric metric() const { return metric_; }
    const MetadataStore& metadata() const { return metadata_; }

private:
    /// search(), unobserved.
    std::vector<SearchResult> search_now(std::span<const float> query, std::size_t k, const SearchOptions& options) const;
    /// Prepares `vector` into scratch_ (validated, normalized for cosine) and checks the
    /// codec can encode it (float16's range): every write path calls it before changing anything.
    void prepare_checked(std::span<const float> vector);
    /// A stored vector as input again (for compact and search_by_id): the vector as
    /// given if kept, otherwise the stored one, padded with zeros to dim() when
    /// truncating (truncation ignores those values).
    std::vector<float> as_input(NodeId slot) const;

    /// update() and upsert(): `metadata` null keeps the old metadata.
    bool update_row(std::uint64_t id, std::span<const float> vector, const Metadata* metadata);
    bool upsert_row(std::uint64_t id, std::span<const float> vector, const Metadata* metadata);
    bool replace(std::uint64_t id, std::span<const float> vector, const Metadata* metadata);  // caller holds the write lock
    void add_unlocked(std::uint64_t id, std::span<const float> vector, const Metadata& metadata);  // caller holds the write lock
    bool remove_unlocked(std::uint64_t id);  // caller holds the write lock; never allocates
    void add_vector(std::span<const float> original);  // scratch_ (prepared) and its original; all-or-nothing
    void maybe_train() noexcept;
    void train_codec_unlocked();
    // IVF bookkeeping: every row is in one list, at a known position (O(1) moves).
    bool ivf_trained() const { return !lists_.empty(); }
    std::uint32_t nearest_list(const float* padded) const;  // a prepared vector, padded to the stride
    std::uint32_t nearest_of(const std::vector<float>& centroids, const float* padded) const;  // among given centroids
    void ivf_reserve(std::uint32_t list);                  // may throw: before any change
    void ivf_append(NodeId row, std::uint32_t list) noexcept;
    void ivf_detach(NodeId row) noexcept;                  // takes `row` out of its list
    void ivf_pop_row(NodeId row) noexcept;                 // the last row was removed
    void maybe_train_lists() noexcept;
    void train_lists_unlocked();
    /// Whether only codes are kept (see HnswIndex::codes_only).
    bool codes_only() const { return !vectors_.has_values(); }
    /// The stored vector of row `slot` (indexed_dim() values), as a copy: the
    /// floats, or decoded from its code.
    std::vector<float> stored_copy(NodeId slot) const;
    /// A vector to read back: the vector as given if kept, otherwise the stored one.
    std::vector<float> read_back(NodeId slot) const;
    std::vector<NodeId> matching_slots(const Filter& filter) const;  // caller holds a lock
    Record record(NodeId slot, bool with_vector, bool with_metadata) const;
    void add_batch_unlocked(std::span<const std::uint64_t> ids, std::span<const float> vectors,
                            const Metadata* metadata, const OperationOptions& options);  // caller holds the write lock

    /// Compiles the options' filter (if any) into `holder` and returns the eligibility test.
    Eligibility eligibility(const SearchOptions& options, std::optional<CompiledFilter>& holder) const;

    /// Exact top-k over eligible vectors for one prepared query.
    std::vector<SearchResult> scan(const float* query, std::size_t k, const Eligibility& eligible, std::size_t probes,
                                   SearchStats* stats) const;

    std::size_t input_dim_;  // as given; the stored vectors may be truncated (see indexed_dim)
    Metric metric_;
    DistanceFn distance_;     // fastest kernel for this CPU, chosen once
    VectorStore vectors_;
    std::optional<OriginalStore> originals_;  // cosine: the vectors as given, slot by slot
    QuantizationParams quant_;
    std::unique_ptr<VectorCodec> codec_;  // null without quantization
    Buffer<std::uint8_t> codes_;          // trained: code_size() bytes per row (at least as many rows as stored)
    Pq4Blocks blocks_;                    // PQ4, trained: the same codes 32 rows to a block (none after open_mmap())
    /// Encodes the prepared vector as row `node`, for which there is room (reserve_code()).
    void write_code(NodeId node, std::span<const float> v) {
        std::uint8_t* const c = codes_.data() + std::size_t(node) * codec_->code_size();
        codec_->encode(v, c);
        if (codec_->kind() == CodecKind::PQ4) blocks_.set(node, c, codec_->code_size());
    }
    void make_blocks() {  // after the codes were set some other way
        if (codec_ && codec_->kind() == CodecKind::PQ4 && codec_->trained()) blocks_.assign(codes_.data(), vectors_.size(), codec_->code_size());
    }
    IvfParams ivf_;
    std::vector<float> centroids_;               // trained: lists x stride, padded with zeros
    std::vector<std::vector<NodeId>> lists_;     // trained: the rows of each list
    std::vector<std::uint32_t> list_of_, pos_;   // per row: its list, and its position there
    IdMap ids_;
    MetadataStore metadata_;
    PreparedVector scratch_;  // reused by add(); searches use their own copy
    std::size_t live_ = 0;
    std::size_t removals_since_upkeep_ = 0;  // for health(): counted where each change is final
    std::size_t updates_since_upkeep_ = 0;
    std::optional<std::unordered_set<std::uint64_t>> changed_;  // while rebuild() runs: IDs changed since its snapshot
    detail::Observed observed_{"flat"};
    ChangeLog log_{&observed_};  // write-ahead log hook (change_log.h)
    std::shared_ptr<detail::DurableState> durable_;  // the directory, if opened with open_durable
    std::shared_ptr<const detail::MappedFile> mapped_;  // opened with open_mmap: what the parts above refer to
    void save_mapped_unlocked(std::ostream& out, const OperationOptions& options) const;
    static std::unique_ptr<FlatIndex> attach_mapped(std::shared_ptr<const detail::MappedFile> file, detail::MappedCheck check);
    static std::unique_ptr<FlatIndex> load_mapped_layout(std::istream& in, bool verify);  // into memory
    void write_conf(persist::Writer& w) const;  // the CONF section: settings; read_conf: an empty index with them, and whether vector values follow
    static std::pair<std::unique_ptr<FlatIndex>, bool> read_conf(persist::Reader& r);
    void write_ivf(persist::Writer& w) const;   // the IVFL section
    void read_ivf(persist::Reader& r);
    void save_unlocked(std::ostream& out, const OperationOptions& options) const;  // caller holds a lock
    void note_change(std::uint64_t id) {  // caller holds the write lock; call before changing anything
        if (changed_) changed_->insert(id);
    }
    mutable SharedPool pool_;
    IndexLock lock_;  // reads share it, changes take it alone (see IndexLock)
};

}  // namespace vecdb
