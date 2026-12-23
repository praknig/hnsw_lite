#pragma once
#include <algorithm>
#include <span>
#include <stdexcept>
#include <vector>

#include "arena.h"

namespace vecdb {

/**
 * @brief Stores the HNSW neighbor lists of every node on every level.
 *
 * Level 0 (every node):
 *  - A fixed list of M0 = 2*M slots per node, stored in blocks of
 *    2^shelf_bits nodes and found by arithmetic, like VectorStore.
 *  - With M = 16 a list is 32 * 4 = 128 bytes, exactly two cache lines.
 *
 * Levels 1 and above (only some nodes):
 *  - A node at level L gets one Arena allocation of L * M slots:
 *    one list of M slots for each level from 1 to L.
 *  - upper_[N] points to that allocation, or is nullptr for level-0 nodes.
 *
 * Empty slots:
 *  - Unused slots hold kEmpty; count() returns the slots before the first kEmpty.
 *  - Level-0 blocks are left untouched until used; each node's slots are set to kEmpty when it is added.
 *
 * Rules:
 *  - Nodes are added in order; node N here matches vector N in VectorStore.
 *  - links() throws if the node does not reach the requested level.
 *  - Levels are limited to 0..255.
 *  - Not thread-safe.
 */
class GraphStorage {
public:
    explicit GraphStorage(std::size_t M = 16, unsigned shelf_bits = 16)
        : M_(M), M0_(2 * M), shelf_bits_(shelf_bits),
          mask_((std::size_t{1} << shelf_bits) - 1) {
        if (M == 0) throw std::invalid_argument("M must be > 0");
        free_upper_.resize(256);
    }

    // Registers the next node (its id is size()) with the given top level.
    // All-or-nothing: if it throws, nothing visible changed.
    NodeId add_node(int level) {
        if (level < 0 || level > 255) throw std::invalid_argument("bad level");
        auto id = static_cast<NodeId>(levels_.size());
        // Everything that can throw happens first, so a failure changes nothing.
        if ((std::size_t(id) >> shelf_bits_) >= layer0_.size())  // new shelf: untouched until nodes are added
            layer0_.emplace_back((mask_ + 1) * M0_ * sizeof(NodeId), AlignedBlock::Uninitialized{});
        reserve_one_more(levels_);
        NodeId* upper = nullptr;
        std::uint8_t cap = 0;
        if (level > 0) {
            reserve_upper_slot();
            upper = take_upper(level, cap);
            std::fill_n(upper, std::size_t(level) * M_, kEmpty);
        }
        // This node's level-0 slots: all kEmpty (each node's, as it is added).
        std::fill_n(reinterpret_cast<NodeId*>(layer0_[std::size_t(id) >> shelf_bits_].data()) + (std::size_t(id) & mask_) * M0_, M0_, kEmpty);
        levels_.push_back(static_cast<std::uint8_t>(level));  // cannot throw: reserved
        if (level > 0) insert_upper(id, upper, cap);          // cannot throw: reserved
        return id;
    }

    /// Pre-allocates metadata capacity for `total_nodes` nodes to avoid geometric
    /// vector over-allocation during bulk inserts. All-or-nothing.
    void reserve(std::size_t total_nodes) {
        if (total_nodes > levels_.capacity()) levels_.reserve(total_nodes);
    }

    // Writable window onto node `id`'s slots at `level` (M0 or M slots).
    std::span<NodeId> links(NodeId id, int level) {
        if (id >= levels_.size() || level < 0 || level > levels_[id])
            throw std::out_of_range("node does not exist on this level");
        if (level == 0) {
            auto* base = reinterpret_cast<NodeId*>(layer0_[id >> shelf_bits_].data());
            return {base + (id & mask_) * M0_, M0_};
        }
        return {find_upper(id)->ptr + std::size_t(level - 1) * M_, M_};
    }
    std::span<const NodeId> links(NodeId id, int level) const {
        return const_cast<GraphStorage*>(this)->links(id, level);
    }

    /// Unchecked pointer to node `id`'s M0 level-0 slots for hot search loops
    /// (avoids bounds checks and the random levels_[id] cache miss on every hop).
    const NodeId* layer0_unchecked(NodeId id) const noexcept {
        const auto* base = reinterpret_cast<const NodeId*>(layer0_[std::size_t(id) >> shelf_bits_].data());
        return base + (std::size_t(id) & mask_) * M0_;
    }

    // Number of used slots = position of the first kEmpty.
    static std::size_t count(std::span<const NodeId> slots) {
        return std::size_t(std::find(slots.begin(), slots.end(), kEmpty) - slots.begin());
    }

    /// Replaces node `id`'s list on `level` with `neighbors`, then marks every
    /// remaining slot kEmpty. Throws if `neighbors` does not fit in the slots.
    /// `neighbors` must not point into the slots being replaced.
    void set_links(NodeId id, int level, std::span<const NodeId> neighbors) {
        std::span<NodeId> slots = links(id, level);
        if (neighbors.size() > slots.size()) throw std::length_error("too many neighbors");
        auto end = std::copy(neighbors.begin(), neighbors.end(), slots.begin());
        std::fill(end, slots.end(), kEmpty);
    }

    int level(NodeId id) const { return levels_.at(id); }

    /// Undoes the most recent add_node(), before any links were written. Used to
    /// roll back a failed insert; the node's level-0 slots are still all kEmpty.
    void undo_last_add() noexcept {
        const auto id = static_cast<NodeId>(levels_.size() - 1);
        if (levels_.back() > 0) erase_upper(id);  // its arena block (if any) is simply left unused
        levels_.pop_back();
    }
    std::size_t size() const { return levels_.size(); }
    std::size_t M() const { return M_; }
    std::size_t M0() const { return M0_; }

    /// Clears node `id` and gives it a new top level (slot reuse). Every list
    /// becomes empty. If the level changes, the node's old upper-level block is
    /// recycled and it takes the smallest recycled block that fits (a new one
    /// from the arena only if none fits; none at all for level 0). Throws on an invalid level or node,
    /// or if memory runs out; in every case nothing has changed.
    void reset_node(NodeId id, int level) {
        if (level < 0 || level > 255) throw std::invalid_argument("bad level");
        if (id >= levels_.size()) throw std::out_of_range("unknown node");
        // Unless the level is unchanged, the old block is recycled and the node
        // takes the smallest recycled block that fits (none for level 0), so
        // blocks circulate and churn does not grow memory.
        UpperEntry* existing = levels_[id] > 0 ? find_upper(id) : nullptr;
        NodeId* upper = existing ? existing->ptr : nullptr;
        std::uint8_t cap = existing ? existing->cap : 0;
        if (level != levels_[id]) {  // a node's block always fits its current level
            const std::uint8_t old_cap = cap;
            NodeId* const old_ptr = upper;
            if (old_cap > 0) reserve_one_more(free_upper_[old_cap]);  // may throw; nothing changed
            if (level > 0 && !existing) reserve_upper_slot();         // may throw; nothing changed
            upper = nullptr;
            cap = 0;
            if (level > 0) upper = take_upper(level, cap);            // may throw only before any change
            if (old_cap > 0) free_upper_[old_cap].push_back(old_ptr); // cannot throw: reserved
            if (level > 0) {
                if (existing) {
                    existing->ptr = upper;
                    existing->cap = cap;
                } else {
                    insert_upper(id, upper, cap);  // cannot throw: reserved
                }
            } else if (existing) {
                erase_upper(id);  // cannot throw
            }
        }
        auto* base = reinterpret_cast<NodeId*>(layer0_[std::size_t(id) >> shelf_bits_].data());
        std::fill_n(base + (std::size_t(id) & mask_) * M0_, M0_, kEmpty);
        if (level > 0) std::fill_n(upper, std::size_t(level) * M_, kEmpty);
        levels_[id] = static_cast<std::uint8_t>(level);
    }

    /// Upper-level link slots ever taken from the arena (grows only when no
    /// recycled block fits; used by tests to check memory stays bounded).
    std::size_t upper_slots_allocated() const { return upper_slots_allocated_; }
    /// Upper-level blocks waiting to be reused.
    std::size_t recycled_upper_blocks() const {
        std::size_t n = 0;
        for (const auto& list : free_upper_) n += list.size();
        return n;
    }

private:
    /// Sparse open-addressing table for upper-level nodes (only ~1/M nodes have
    /// level > 0, so this avoids storing an 8-byte null pointer per level-0 node).
    struct UpperEntry {
        NodeId id = kEmpty;
        std::uint8_t cap = 0;
        NodeId* ptr = nullptr;
    };

    static std::size_t hash_node(NodeId id) noexcept {
        std::uint32_t x = id;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        return static_cast<std::size_t>(x ^ (x >> 16));
    }

    void reserve_upper_slot() {
        if ((upper_count_ + 1) * 10 <= upper_table_.size() * 7) return;
        const std::size_t new_size = std::max<std::size_t>(16, upper_table_.size() * 2);
        std::vector<UpperEntry> grown(new_size);
        const std::size_t mask = new_size - 1;
        for (const UpperEntry& e : upper_table_) {
            if (e.id == kEmpty) continue;
            std::size_t b = hash_node(e.id) & mask;
            while (grown[b].id != kEmpty) b = (b + 1) & mask;
            grown[b] = e;
        }
        upper_table_.swap(grown);
    }

    void insert_upper(NodeId id, NodeId* ptr, std::uint8_t cap) noexcept {
        const std::size_t mask = upper_table_.size() - 1;
        std::size_t b = hash_node(id) & mask;
        while (upper_table_[b].id != kEmpty) b = (b + 1) & mask;
        upper_table_[b] = {id, cap, ptr};
        ++upper_count_;
    }

    UpperEntry* find_upper(NodeId id) noexcept {
        const std::size_t mask = upper_table_.size() - 1;
        for (std::size_t b = hash_node(id) & mask;; b = (b + 1) & mask)
            if (upper_table_[b].id == id) return &upper_table_[b];
    }

    void erase_upper(NodeId id) noexcept {
        const std::size_t mask = upper_table_.size() - 1;
        std::size_t hole = hash_node(id) & mask;
        while (upper_table_[hole].id != id) hole = (hole + 1) & mask;
        --upper_count_;
        for (std::size_t cur = (hole + 1) & mask; upper_table_[cur].id != kEmpty; cur = (cur + 1) & mask) {
            const std::size_t h = hash_node(upper_table_[cur].id) & mask;
            const bool wraps = hole <= cur ? (h <= hole || h > cur) : (h <= hole && h > cur);
            if (wraps) {
                upper_table_[hole] = upper_table_[cur];
                hole = cur;
            }
        }
        upper_table_[hole] = {};
    }

    /// An upper-level block for at least `level` levels: the smallest recycled
    /// block that fits, otherwise a new one from the arena. Sets `cap` to the
    /// block's size in levels. May throw only when allocating, before any change.
    NodeId* take_upper(int level, std::uint8_t& cap) {
        for (std::size_t c = std::size_t(level); c < free_upper_.size(); ++c) {
            if (free_upper_[c].empty()) continue;
            NodeId* block = free_upper_[c].back();
            free_upper_[c].pop_back();
            cap = static_cast<std::uint8_t>(c);
            return block;
        }
        NodeId* block = arena_.allocate_array<NodeId>(std::size_t(level) * M_);
        upper_slots_allocated_ += std::size_t(level) * M_;
        cap = static_cast<std::uint8_t>(level);
        return block;
    }

    std::size_t M_, M0_;
    unsigned shelf_bits_;
    std::size_t mask_;
    std::vector<AlignedBlock> layer0_;  // shelves of level-0 pages
    std::vector<std::uint8_t> levels_;  // top level of each node
    std::vector<UpperEntry> upper_table_;                 // sparse map: level>0 nodes -> upper block & cap
    std::size_t upper_count_ = 0;
    std::vector<std::vector<NodeId*>> free_upper_;        // recycled blocks, by capacity in levels
    std::size_t upper_slots_allocated_ = 0;
    Arena arena_;                       // memory for upper-level blocks
};

}  // namespace vecdb