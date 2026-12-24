#pragma once
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include "graph_storage.h"
#include "id_map.h"
#include "original_store.h"
#include "vector_store.h"

namespace vecdb {

/**
 * @brief Single entry point to Layer 1; keeps IdMap, VectorStore and GraphStorage in sync.
 *
 * insert() does, in order:
 *  1. Checks the vector size and the level (0..255).
 *  2. Gets a new NodeId from IdMap (fails on a duplicate user ID).
 *  3. Stores the vector in VectorStore.
 *  4. Creates the node's neighbor slots in GraphStorage.
 *
 * Rules:
 *  - All input checks happen before any change, so invalid input changes nothing.
 *  - All-or-nothing: if any step runs out of memory, the earlier steps are
 *    undone, so a failed insert never leaves the three parts out of sync.
 *  - The same vector always has the same NodeId in all three parts.
 *  - The level is passed in for now; the HNSW layer will choose it later.
 *  - Not thread-safe.
 */
class Storage {
public:
    /// With `keep_originals` (cosine indexes), each slot also keeps the vector
    /// exactly as given, before normalization, so get_vector() can return it.
    /// `original_dim` (0: `dim`) is the size of the vectors as given, larger than
    /// `dim` when the index truncates them (Matryoshka). `kind`: exactly, or as float16.
    /// `colocate`: each node's level-0 links right after its vector (HnswParams::colocate_links).
    explicit Storage(std::size_t dim, std::size_t M = 16, bool keep_originals = false, std::size_t original_dim = 0,
                     OriginalsKind kind = OriginalsKind::Exact, bool colocate = false)
        : colocated_(colocate), vectors_(dim, VectorStore::kAutoShelfBits, colocate ? 2 * M * sizeof(NodeId) : 0),
          graph_(colocate ? GraphStorage(M, vectors_.shelf_bits(), vectors_.pitch_bytes()) : GraphStorage(M)) {
        if (keep_originals) originals_.emplace(original_dim == 0 ? dim : original_dim, kind);
    }

    // `level` will be chosen randomly by the HNSW layer later.
    /// `original` is the vector as given (kept only with keep_originals; empty
    /// means the same as `v`). Every insert is all-or-nothing.
    NodeId insert(std::uint64_t external, std::span<const float> v, int level, std::span<const float> original = {}) {
        check_insert(v, level, original);
        NodeId id = ids_.add(external);  // all-or-nothing (duplicate or out of memory)
        try {
            add_vector(v, original);
        } catch (...) {
            ids_.undo_last_add(external);
            throw;
        }
        try {
            graph_.add_node(level, links_shelf());
        } catch (...) {
            undo_last_vector();
            ids_.undo_last_add(external);
            throw;
        }
        return id;
    }

    /// Puts a new vector into a free (released) slot instead of appending.
    /// Same checks as insert(); also throws std::logic_error if `slot` is not free.
    /// All-or-nothing: if anything fails, the slot is still free and nothing changed.
    NodeId insert_into(NodeId slot, std::uint64_t external, std::span<const float> v, int level,
                       std::span<const float> original = {}) {
        check_insert(v, level, original);
        ids_.bind(slot, external);  // all-or-nothing (slot not free, duplicate, out of memory)
        try {
            graph_.reset_node(slot, level);  // all-or-nothing
        } catch (...) {
            ids_.release(external);  // the slot is free again
            throw;
        }
        overwrite_vector(slot, v, original);  // cannot fail: dimensions and slot already checked
        return slot;
    }

    /// Like insert(), but the slot holds `external` without being findable
    /// (see IdMap::add_unmapped). All-or-nothing.
    NodeId insert_unmapped(std::uint64_t external, std::span<const float> v, int level,
                           std::span<const float> original = {}) {
        check_insert(v, level, original);
        const NodeId id = ids_.add_unmapped(external);
        try {
            add_vector(v, original);
        } catch (...) {
            ids_.pop_back_slot();
            throw;
        }
        try {
            graph_.add_node(level, links_shelf());
        } catch (...) {
            undo_last_vector();
            ids_.pop_back_slot();
            throw;
        }
        return id;
    }

    /// Like insert_into(), but the slot holds `external` without being findable.
    /// All-or-nothing.
    NodeId insert_into_unmapped(NodeId slot, std::uint64_t external, std::span<const float> v, int level,
                                std::span<const float> original = {}) {
        check_insert(v, level, original);
        if (!ids_.is_free(slot)) throw std::logic_error("slot is not free");
        graph_.reset_node(slot, level);           // all-or-nothing
        ids_.occupy_unmapped(slot, external);     // cannot fail: checked above
        overwrite_vector(slot, v, original);      // cannot fail: dimensions and slot checked
        return slot;
    }

    /// Puts every node's level-0 links right after its vector, or back into a table of their
    /// own. The graph is the same. All-or-nothing; needs stored vector values.
    void colocate(bool on) {
        if (on == colocated_) return;
        if (!vectors_.has_values()) throw std::logic_error("an index that keeps only codes has no vectors to keep links beside");
        Storage fresh(vectors_.dim(), graph_.M(), false, 0, OriginalsKind::Exact, on);
        fresh.graph_.reserve(size());
        for (std::size_t n = 0; n < size(); ++n) {
            const auto id = static_cast<NodeId>(n);
            fresh.vectors_.add(vectors_.get(id));
            fresh.graph_.add_node(graph_.level(id), fresh.links_shelf());
            for (int l = 0; l <= graph_.level(id); ++l) {
                const auto from = std::as_const(graph_).links(id, l);
                std::copy(from.begin(), from.end(), fresh.graph_.links(id, l).begin());
            }
        }
        vectors_ = std::move(fresh.vectors_);
        graph_ = std::move(fresh.graph_);
        colocated_ = on;
    }
    bool colocated() const { return colocated_; }

    const VectorStore& vectors() const { return vectors_; }

    /// Keeps only slots, no vector values (see VectorStore::drop_values): for
    /// indexes that keep only codes. Cannot fail.
    void drop_vector_values() noexcept { vectors_.drop_values(); }

    /// The vectors as given, before normalization; null unless kept (cosine).
    const OriginalStore* originals() const { return originals_ ? &*originals_ : nullptr; }

    /// Whether every vector is kept exactly as given: preparing one again (compaction,
    /// rebuild) then gives the stored vector bit for bit.
    bool exact_originals() const { return originals_ && originals_->exact(); }

    /// The vector of `slot` as given, exactly: with exact_originals(), the original, else the stored one.
    std::span<const float> original(NodeId slot) const { return exact_originals() ? originals_->view(slot) : vectors_.get(slot); }
    GraphStorage& graph() { return graph_; }
    const GraphStorage& graph() const { return graph_; }
    IdMap& ids() { return ids_; }
    const IdMap& ids() const { return ids_; }
    std::size_t size() const { return vectors_.size(); }

    /// Refers to `count` rows in a mapped file (mapped.cpp): stored vectors (null: codes only,
    /// slots are only counted) and originals (null: none kept). own() copies everything the
    /// three parts refer to into memory.
    void refer(std::size_t count, const std::byte* vectors, const std::byte* originals) {
        if (!vectors) vectors_.drop_values();
        vectors_.refer(vectors, count);
        if (originals_) originals_->refer(originals, count);
    }
    void own() {
        vectors_.own();
        if (originals_) originals_->own();
        graph_.own();
        ids_.own();
    }

private:
    void check_insert(std::span<const float> v, int level, std::span<const float> original) const {
        if (v.size() != vectors_.dim()) throw std::invalid_argument("vector has wrong dimension");
        if (!original.empty() && originals_ && original.size() != originals_->dim())
            throw std::invalid_argument("original has wrong dimension");  // without originals, it is not stored
        if (original.empty() && originals_ && originals_->dim() != vectors_.dim())
            throw std::logic_error("a truncating index needs the vector as given");
        if (level < 0 || level > 255) throw std::invalid_argument("level must be in 0..255");
    }
    void add_vector(std::span<const float> v, std::span<const float> original) {
        vectors_.add(v);
        if (!originals_) return;
        try {
            originals_->add(original.empty() ? v : original);
        } catch (...) {
            vectors_.undo_last_add();
            throw;
        }
    }
    void undo_last_vector() noexcept {
        vectors_.undo_last_add();
        if (originals_) originals_->undo_last_add();
    }
    void overwrite_vector(NodeId slot, std::span<const float> v, std::span<const float> original) {
        vectors_.overwrite(slot, v);
        if (originals_) originals_->overwrite(slot, original.empty() ? v : original);
    }

    /// Where the links of the last vector's shelf begin (after its vector was added); null: GraphStorage has its own.
    std::byte* links_shelf() const { return colocated_ ? vectors_.tail(static_cast<NodeId>((vectors_.size() - 1) & ~(vectors_.rows_per_shelf() - 1))) : nullptr; }

    bool colocated_;
    VectorStore vectors_;
    std::optional<OriginalStore> originals_;  // cosine: the vectors as given
    GraphStorage graph_;
    IdMap ids_;
};

}  // namespace vecdb