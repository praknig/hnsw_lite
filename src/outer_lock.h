/**
 * @file outer_lock.h
 * @brief The lock of an object made of several indexes (Collection, MultiVectorIndex).
 *
 * Such an object calls its indexes while holding its own lock, so it cannot use IndexLock,
 * which refuses changes from a thread inside any index. The rules are the same, though: from
 * inside a search (a predicate), a change is refused rather than deadlocking, and reads of the
 * object being searched use the lock this thread holds instead of taking it again (a
 * recursive shared lock can deadlock once a writer waits).
 */
#pragma once
#include <algorithm>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "thread_pool.h"

namespace vecdb::detail {

/// The objects searching on this thread.
inline std::vector<const void*>& searching_here() {
    thread_local std::vector<const void*> objects;
    return objects;
}

inline bool inside(const void* c) {
    const auto& s = searching_here();
    return std::find(s.begin(), s.end(), c) != s.end();
}

/// Marks a search of `c`, for as long as it lives. Taken with the read lock held.
struct Searching {
    explicit Searching(const void* c) { searching_here().push_back(c); }
    ~Searching() { searching_here().pop_back(); }
    Searching(const Searching&) = delete;
    Searching& operator=(const Searching&) = delete;
};

/// A read lock, unless this thread already holds it in a search of this object.
inline std::shared_lock<SharedMutex> read_lock(SharedMutex& m, const void* c) {
    std::shared_lock<SharedMutex> l(m, std::defer_lock);
    if (!inside(c)) l.lock();
    return l;
}

/// A write lock; refused from inside a search of any object or index, as IndexLock does: two
/// searches whose predicates change each other's object would wait for each other for ever.
inline std::unique_lock<SharedMutex> write_lock(SharedMutex& m, const void* c, const char* name) {
    if (inside(c)) throw std::logic_error(std::string(name) + ": changes from inside its own search (a predicate) are refused");
    if (!searching_here().empty() || IndexLock::inside_any())
        throw std::logic_error(std::string(name) + ": changes from inside a search (a predicate) are refused");
    return std::unique_lock<SharedMutex>(m);
}

}  // namespace vecdb::detail
