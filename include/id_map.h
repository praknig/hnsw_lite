#pragma once
#include <optional>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <span>
#include <vector>

#include "algorithms.h"
#include "buffer.h"
#include "common.h"

namespace vecdb {

/**
 * @brief Translates between user IDs and internal NodeIds, and tracks deletions.
 *
 * Data:
 *  - to_external_: position N holds the user ID of vector N.
 *  - buckets_: open-addressing hash table from user ID to N (the IDs are in to_external_).
 *  - deleted_: one byte per vector: 0 live, 1 removed (free to use again), 2 pending (part of
 *    a batch not yet complete).
 *
 * Rules:
 *  - Internal numbers are given out in order: 0, 1, 2, ...
 *  - A user ID can be added only once.
 *  - Deleting an ID renumbers nothing. Its slot can be used again for another ID
 *    (HnswIndex), or be filled with the last row (FlatIndex).
 *  - Used on insert, delete and lookup only, never inside the search loop.
 */
class IdMap {
public:
    /// Registers a user ID and returns its internal number.
    /// All-or-nothing: if it throws (duplicate ID or out of memory), nothing changed.
    NodeId add(std::uint64_t external) {
        auto next = static_cast<NodeId>(to_external_.size());
        reserve_one_more(to_external_);  // may throw; nothing changed yet
        reserve_one_more(deleted_);
        reserve_entry();
        if (locate(external) != kNone) throw std::invalid_argument("external id already exists");
        to_external_.push_back(external);  // cannot throw: capacity reserved
        deleted_.push_back(0);
        insert(next);
        return next;
    }

    /// Undoes the most recent add(external). Used to roll back a failed insert.
    void undo_last_add(std::uint64_t external) noexcept {
        if (const std::size_t b = locate(external); b != kNone) erase_bucket(b);  // while its key is still stored
        to_external_.pop_back();
        deleted_.pop_back();
    }

    std::optional<NodeId> find(std::uint64_t external) const {
        const std::size_t b = locate(external);
        if (b == kNone) return std::nullopt;
        return buckets_[b];
    }

    std::uint64_t external(NodeId id) const { return to_external_.at(id); }
    std::uint64_t external_unchecked(NodeId id) const noexcept { return to_external_[id]; }

    // Deleting only sets a flag ("tombstone"); memory is not reclaimed.
    void mark_deleted(NodeId id) { deleted_.at(id) = 1; }
    bool is_deleted(NodeId id) const { return deleted_.at(id) != 0; }  // removed, or pending: not visible
    bool is_deleted_unchecked(NodeId id) const noexcept { return deleted_[id] != 0; }

    /// Removed from the graph (not merely pending): what linking and pruning skip.
    bool is_retired(NodeId id) const { return deleted_.at(id) == 1; }
    bool is_retired_unchecked(NodeId id) const noexcept { return deleted_[id] == 1; }
    /// A slot of a batch still being linked: live for the batch's own linking, invisible to
    /// readers (is_deleted) until publish(). Its ID stays unmapped meanwhile. Never throws.
    void mark_pending(NodeId slot) noexcept { deleted_[slot] = 2; }
    void publish(NodeId slot) noexcept { deleted_[slot] = 0; }
    bool is_pending(NodeId slot) const { return deleted_.at(slot) == 2; }

    /// Pre-allocates slot arrays for `total_slots` to avoid 2x vector overshoot in bulk loads.
    void reserve_slots(std::size_t total_slots) {
        if (total_slots > to_external_.capacity()) to_external_.reserve(total_slots);
        if (total_slots > deleted_.capacity()) deleted_.reserve(total_slots);
    }

    /// Real deletion: frees the user ID so it can be added again, and marks its
    /// slot as free (deleted) so the slot can be reused. Returns the freed slot,
    /// or nothing if the ID is unknown or already released. Never throws.
    std::optional<NodeId> release(std::uint64_t external) noexcept {
        const std::size_t b = locate(external);
        if (b == kNone) return std::nullopt;
        const NodeId slot = buckets_[b];
        erase_bucket(b);
        deleted_[slot] = 1;
        return slot;
    }

    /// True if `slot` exists, is deleted and no user ID maps to it (it was released).
    bool is_free(NodeId slot) const {
        if (slot >= to_external_.size() || deleted_[slot] != 1) return false;  // a pending slot is not free
        const std::size_t b = locate(to_external_[slot]);
        return b == kNone || buckets_[b] != slot;
    }

    /// Gives a free slot a new user ID (slot reuse). Throws std::logic_error if
    /// the slot is not free, std::invalid_argument if the ID is already in use.
    /// All-or-nothing: if it throws, nothing changed.
    void bind(NodeId slot, std::uint64_t external) {
        if (!is_free(slot)) throw std::logic_error("slot is not free");
        reserve_entry();  // may throw; nothing changed yet
        if (locate(external) != kNone) throw std::invalid_argument("external id already exists");
        to_external_[slot] = external;
        deleted_[slot] = 0;
        insert(slot);
    }

    /// Moves slot `from`'s entry into slot `to` (used by swap-with-last removal).
    /// `to` must have been released. Never throws.
    void move_slot(NodeId from, NodeId to) noexcept {
        const std::uint64_t external = to_external_[from];
        if (const std::size_t b = locate(external); b != kNone && buckets_[b] == from) buckets_[b] = to;
        to_external_[to] = external;
        deleted_[to] = deleted_[from];
    }

    /// Appends a live slot holding `external` without making it findable:
    /// find(external) keeps returning the slot it returned before. update()
    /// builds the new version of a vector this way, then switches with repoint().
    /// All-or-nothing.
    NodeId add_unmapped(std::uint64_t external) {
        reserve_one_more(to_external_);  // may throw; nothing changed yet
        reserve_one_more(deleted_);
        to_external_.push_back(external);  // cannot throw: capacity reserved
        deleted_.push_back(0);
        return static_cast<NodeId>(to_external_.size() - 1);
    }

    /// Makes free slot `slot` live and holding `external`, without making it
    /// findable. Throws std::logic_error if the slot is not free.
    void occupy_unmapped(NodeId slot, std::uint64_t external) {
        if (!is_free(slot)) throw std::logic_error("slot is not free");
        to_external_[slot] = external;
        deleted_[slot] = 0;
    }

    /// Room for `k` more mapped IDs, so that k map_unmapped() calls cannot fail. All-or-nothing.
    void reserve_entries(std::size_t k) {
        if ((count_ + k) * 10 <= buckets_.size() * 7) return;
        std::size_t size = std::max<std::size_t>(16, buckets_.size());
        while ((count_ + k) * 10 > size * 7) size *= 2;
        std::vector<NodeId> grown(size, kFree);
        for (const NodeId v : buckets_)
            if (v != kFree) place(grown, v);
        buckets_ = std::move(grown);
    }
    /// Makes an unmapped live slot findable by its ID (a batch's publication). The ID must not
    /// be mapped; room must have been reserved (reserve_entries). Never throws.
    void map_unmapped(NodeId slot) noexcept { insert(slot); }

    /// Makes `find(external)` return `slot`. `external` must be stored. Never throws.
    void repoint(std::uint64_t external, NodeId slot) noexcept { buckets_[locate(external)] = slot; }

    /// Frees a live slot that find() does not point to: the old version of an
    /// updated vector, or a new version being abandoned. Never throws.
    void retire(NodeId slot) noexcept { deleted_[slot] = 1; }

    /// Removes the last slot, which must already be released or moved. Never throws.
    void pop_back_slot() noexcept {
        to_external_.pop_back();
        deleted_.pop_back();
    }

    std::size_t size() const { return to_external_.size(); }

    /// The tables themselves, for saving them as they are (index_format.h), and for an index
    /// that refers to them in a mapped file. refer() trusts what it is given unless valid()
    /// says it is sound: `live` slots mapped, each found by its ID, and no other entry.
    std::span<const std::uint64_t> externals() const { return {to_external_.begin(), to_external_.size()}; }
    std::span<const NodeId> buckets() const { return {buckets_.begin(), buckets_.size()}; }
    std::span<const std::uint8_t> deleted_flags() const { return {deleted_.begin(), deleted_.size()}; }
    std::size_t mapped() const { return count_; }
    void refer(std::span<const std::uint64_t> externals, std::span<const std::uint8_t> deleted, std::span<const NodeId> buckets, std::size_t mapped) noexcept {
        to_external_.refer(externals);
        deleted_.refer(deleted);
        buckets_.refer(buckets);
        count_ = mapped;
    }
    void own() {
        to_external_.own();
        deleted_.own();
        buckets_.own();
    }
    bool valid() const {
        std::size_t used = 0, live = 0;
        for (const NodeId v : buckets_) {
            if (v == kFree) continue;
            if (v >= size()) return false;
            ++used;
        }
        if (used != count_ || (used > 0 && used == buckets_.size())) return false;  // no free bucket: a lookup would not end
        for (std::size_t s = 0; s < size(); ++s) {
            if (deleted_[s] > 1) return false;
            if (deleted_[s]) continue;
            ++live;
            if (const std::size_t b = locate(to_external_[s]); b == kNone || buckets_[b] != s) return false;
        }
        return live == used;
    }

private:
    // user id -> slot: an open-addressing table (linear probing) of slot numbers
    // only. A key is not stored twice: the key of the slot in a bucket is
    // to_external_[slot]. About 6 to 11 bytes per id, where a node-based
    // std::unordered_map takes about 40. Lookups are off the search path (searches
    // read to_external_ directly). Removal shifts entries back instead of leaving
    // tombstones, so it never allocates and never throws.
    static constexpr NodeId kFree = std::numeric_limits<NodeId>::max();
    static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

    std::size_t home(std::uint64_t key) const noexcept { return static_cast<std::size_t>(mix_bits(key)) & (buckets_.size() - 1); }  // mixed: spreads sequential ids

    /// The bucket holding `key`, or kNone.
    std::size_t locate(std::uint64_t key) const noexcept {
        if (buckets_.empty()) return kNone;
        const std::size_t mask = buckets_.size() - 1;
        for (std::size_t b = home(key);; b = (b + 1) & mask) {
            const NodeId v = buckets_[b];
            if (v == kFree) return kNone;
            if (to_external_[v] == key) return b;
        }
    }

    /// Room for one more entry under a load of 0.7. May throw (allocation); changes
    /// nothing the map's users can see.
    void reserve_entry() {
        if ((count_ + 1) * 10 <= buckets_.size() * 7) return;
        std::vector<NodeId> grown(std::max<std::size_t>(16, buckets_.size() * 2), kFree);
        for (const NodeId v : buckets_)
            if (v != kFree) place(grown, v);
        buckets_ = std::move(grown);
    }

    template <class Table>
    void place(Table& table, NodeId v) const noexcept {
        const std::size_t mask = table.size() - 1;
        std::size_t b = static_cast<std::size_t>(mix_bits(to_external_[v])) & mask;
        while (table[b] != kFree) b = (b + 1) & mask;
        table[b] = v;
    }

    void insert(NodeId v) noexcept {  // room reserved by reserve_entry()
        place(buckets_, v);
        ++count_;
    }

    /// Empties bucket `hole`, moving later entries of the same probe run back so every
    /// remaining key stays reachable from its home bucket.
    void erase_bucket(std::size_t hole) noexcept {
        const std::size_t mask = buckets_.size() - 1;
        for (std::size_t j = (hole + 1) & mask;; j = (j + 1) & mask) {
            const NodeId v = buckets_[j];
            if (v == kFree) break;
            const std::size_t h = home(to_external_[v]);
            if (((j - h) & mask) >= ((j - hole) & mask)) {  // v's home is not between hole and j
                buckets_[hole] = v;
                hole = j;
            }
        }
        buckets_[hole] = kFree;
        --count_;
    }

    Buffer<std::uint64_t> to_external_;  // position N -> user id
    Buffer<NodeId> buckets_;             // user id -> N (see above)
    std::size_t count_ = 0;                   // ids in buckets_
    Buffer<std::uint8_t> deleted_;       // bytes, not vector<bool> (simpler, faster)
};

}  // namespace vecdb