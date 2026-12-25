/**
 * @file visited_list.h
 * @brief Fast "have I already checked this node?" tracking for HNSW searches.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "common.h"

namespace vecdb {

/**
 * @brief Remembers which nodes one search has already visited.
 *
 * How it works:
 *  - Up to kBitsetThreshold nodes: one byte per node, plus a current "search
 *    number" (epoch). visit(N) writes the epoch into mark N; a node is visited if
 *    its mark equals the current epoch. reset() starts a new search by adding 1 to
 *    the epoch; only when it would wrap to 0, every 255 searches, is the array cleared.
 *  - Beyond: one bit per node, and a list of the 64-bit words a search set, so
 *    reset() clears only those.
 * Only the nodes given to the last reset() may be marked or asked about.
 *
 * A hash set would also work, but costs a hash and a memory allocation per
 * insert; this costs one read and one write.
 */
class VisitedList {
public:
    /// Above this node count, switch from 1-byte epoch marks (<=256 KiB, O(1) reset) to a
    /// 1-bit bitset with dirty-word reset (125 KiB at 1M nodes, staying inside L2).
    static constexpr std::size_t kBitsetThreshold = 262144;

    /// Starts a new search over `node_count` nodes, growing the array if needed.
    void reset(std::size_t node_count) {
        if (node_count > kBitsetThreshold) {
            const std::size_t words = (node_count + 63) >> 6;
            if (bits_.size() < words) bits_.resize(words, 0);
            std::uint64_t* const b = bits_.data();
            const std::uint32_t* const d = dirty_.data();
            for (std::size_t i = 0; i < dirty_len_; ++i) b[d[i]] = 0;
            dirty_len_ = 0;
            use_bitset_ = true;
            return;
        }
        if (use_bitset_) {
            std::uint64_t* const b = bits_.data();
            const std::uint32_t* const d = dirty_.data();
            for (std::size_t i = 0; i < dirty_len_; ++i) b[d[i]] = 0;
            dirty_len_ = 0;
            use_bitset_ = false;
        }
        if (marks_.size() < node_count) marks_.resize(node_count, 0);
        if (++epoch_ == 0) {  // wrapped around: old marks could look current
            std::fill(marks_.begin(), marks_.end(), std::uint8_t{0});
            epoch_ = 1;
        }
    }

    /// Marks `id` as visited. Returns true on the first visit in this search.
    bool visit(NodeId id) {
        if (use_bitset_) {
            const std::uint32_t wi = id >> 6;
            const std::uint64_t mask = std::uint64_t{1} << (id & 63u);
            std::uint64_t& w = bits_[wi];
            if (w & mask) return false;
            if (w == 0) {
                if (dirty_len_ == dirty_.size()) dirty_.resize(dirty_.empty() ? 256 : dirty_.size() * 2);
                dirty_[dirty_len_++] = wi;
            }
            w |= mask;
            return true;
        }
        const bool fresh = (marks_[id] != epoch_);
        marks_[id] = epoch_;
        return fresh;
    }

    /// Compacts unvisited nodes from `raw[0..deg)` into `todo` and marks them visited.
    /// Both epoch and bitset modes are completely branchless to eliminate ~50/50 mispredictions.
    std::size_t compact_unvisited(const NodeId* raw, std::size_t deg, NodeId* todo) {
        if (use_bitset_) {
            if (dirty_len_ + deg > dirty_.size()) {
                dirty_.resize(std::max(dirty_.size() * 2, dirty_len_ + deg + 256));
            }
            std::uint64_t* const b = bits_.data();
            std::uint32_t* const d = dirty_.data();
            std::size_t dsz = dirty_len_;
            std::size_t n = 0;
            for (std::size_t i = 0; i < deg; ++i) {
                const NodeId nb = raw[i];
                const std::uint32_t wi = nb >> 6;
                const std::uint64_t mask = std::uint64_t{1} << (nb & 63u);
                const std::uint64_t old = b[wi];
                const bool fresh = (old & mask) == 0;
                b[wi] = old | mask;
                d[dsz] = wi;
                dsz += (old == 0);
                todo[n] = nb;
                n += fresh;
            }
            dirty_len_ = dsz;
            return n;
        }
        std::uint8_t* const m = marks_.data();
        const std::uint8_t ep = epoch_;
        std::size_t n = 0;
        for (std::size_t i = 0; i < deg; ++i) {
            const NodeId nb = raw[i];
            const bool fresh = (m[nb] != ep);
            m[nb] = ep;
            todo[n] = nb;
            n += fresh;
        }
        return n;
    }

    /// True if `id` was visited in this search.
    bool visited(NodeId id) const noexcept {
        if (use_bitset_) return (bits_[id >> 6] & (std::uint64_t{1} << (id & 63u))) != 0;
        return marks_[id] == epoch_;
    }

    /// Address of `id`'s mark slot, for software prefetching in hot search loops.
    const void* mark_ptr(NodeId id) const noexcept {
        return use_bitset_ ? static_cast<const void*>(&bits_[id >> 6])
                           : static_cast<const void*>(&marks_[id]);
    }

    /// Sets the epoch directly. Only for testing the wrap-around case.
    void set_epoch_for_testing(std::uint32_t epoch) { epoch_ = static_cast<std::uint8_t>(epoch); }

private:
    std::vector<std::uint8_t> marks_;
    std::vector<std::uint64_t> bits_;
    std::vector<std::uint32_t> dirty_;
    std::size_t dirty_len_ = 0;
    std::uint8_t epoch_ = 0;
    bool use_bitset_ = false;
};

/**
 * @brief A thread-safe stock of VisitedLists that searches borrow and return.
 *
 * Why it exists: with a million nodes one VisitedList is 125 KB and more. Creating one
 * per search would cost more than the search itself, so lists are reused.
 *
 * How it works:
 *  - acquire() takes an idle list (or creates one if none is idle), resets it,
 *    and returns it inside a Handle.
 *  - The Handle gives the list back automatically when it goes out of scope,
 *    even if the search throws an exception. Giving it back never allocates
 *    (room is reserved when a list is created), so it can never fail.
 *  - A mutex protects the idle stack, so several searches can run at once.
 */
class VisitedListPool {
public:
    /**
     * @brief Borrowed VisitedList; returns it to the pool when destroyed (RAII).
     * Not copyable or movable: it lives exactly as long as one search.
     */
    class Handle {
    public:
        ~Handle() { pool_.release(std::move(list_)); }
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;

        VisitedList& operator*() { return *list_; }
        VisitedList* operator->() { return list_.get(); }

    private:
        friend class VisitedListPool;
        Handle(VisitedListPool& pool, std::unique_ptr<VisitedList> list)
            : pool_(pool), list_(std::move(list)) {}

        VisitedListPool& pool_;
        std::unique_ptr<VisitedList> list_;
    };

    /// Borrows a list and resets it for a search over `node_count` nodes.
    Handle acquire(std::size_t node_count) {
        std::unique_ptr<VisitedList> list;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!idle_.empty()) {
                list = std::move(idle_.back());
                idle_.pop_back();
            }
        }
        if (!list) {
            list = std::make_unique<VisitedList>();
            // Make room in the stock for every list ever created, so returning a
            // list (in the Handle's destructor) never needs to allocate.
            std::lock_guard<std::mutex> lock(mutex_);
            idle_.reserve(created_ + 1);
            ++created_;
        }
        list->reset(node_count);
        return Handle(*this, std::move(list));
    }

    /// Frees every idle list (for example after compact() shrank the index, so
    /// pooled lists sized for the old index would only waste memory).
    void clear() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        idle_.clear();
        created_ = 0;
    }

    /// Number of lists currently waiting in the pool.
    std::size_t idle_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return idle_.size();
    }

private:
    /// Puts a list back. Never allocates, because acquire() reserved room for
    /// every list it created. The try/catch is only a safety net.
    void release(std::unique_ptr<VisitedList> list) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            idle_.push_back(std::move(list));
            // GCOVR_EXCL_START: unreachable, capacity was reserved in acquire()
        } catch (...) {
        }
        // GCOVR_EXCL_STOP
    }

    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<VisitedList>> idle_;
    std::size_t created_ = 0;  // lists ever created; idle_ has room for all of them
};

}  // namespace vecdb