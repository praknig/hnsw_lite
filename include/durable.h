/**
 * @file durable.h
 * @brief Durable index directories: snapshots plus a write-ahead log, so that
 *        acknowledged changes survive a process crash, and a power loss as far as the
 *        Durability mode flushed them (durability, phase D3).
 *
 * A directory holds:
 *   DURABLE                  magic, index kind and a random identity (created once)
 *   snapshot-<LSN>.idx       a saved index with every change before LSN
 *   wal-<LSN>.log            a log segment whose first record is LSN
 *   LOCK                     held while the index is open (one writer per directory)
 *
 * open_durable() creates a directory (writing a snapshot of the empty index, so
 * there is always one) or recovers it: the newest snapshot that loads, falling
 * back to an older one, then every logged change since, in order. A torn record
 * at the end of the last segment is discarded (a crash cut it); damage anywhere
 * else is refused (FormatError). checkpoint() starts a new segment, writes a
 * snapshot as of that point, and deletes what the kept snapshots no longer need.
 */
#pragma once
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <thread>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "common.h"
#include "thread_pool.h"
#include "wal.h"

namespace vecdb {

/// When logged changes reach the disk itself (they reach the operating system at
/// once in every mode, so a process crash loses nothing acknowledged).
enum class Durability {
    Buffered,  ///< flushed at checkpoints and when the index is closed: survives a process crash
    Grouped,   ///< and every group_interval by a background thread: survives power loss but the last interval
    Synced,    ///< flushed before each change is applied: survives power loss entirely (slowest)
};

struct DurableOptions {
    /// Snapshots kept (at least 1); the older ones are fallbacks if the newest
    /// cannot be read. Log segments are kept as long as a kept snapshot needs them.
    std::size_t keep_snapshots = 2;
    Durability durability = Durability::Grouped;
    std::chrono::milliseconds group_interval{10};  ///< Grouped: at least 1 ms
};

/// What open_durable() did.
struct RecoveryStats {
    bool created = false;            ///< a new directory (nothing recovered)
    std::uint64_t snapshot_lsn = 0;  ///< the snapshot recovery started from
    std::size_t fallbacks = 0;       ///< newer snapshots that could not be read
    std::size_t segments = 0;        ///< log segments read
    std::size_t replayed = 0;        ///< log records replayed (aborted ones included)
    std::uint64_t torn_bytes = 0;    ///< bytes of a torn last record discarded
    /// The last logged operation failed on replay: it was in progress when the
    /// process stopped (logged, failed, and stopped before its abort record), so
    /// it was dropped, and a checkpoint taken so that it is never replayed again.
    bool dropped_unfinished = false;
};

namespace detail {
/// A durable index's directory, its identity and lock.
struct DurableState {
    std::string dir;
    std::uint64_t identity = 0;
    FileLock lock;
    DurableOptions options;
    std::mutex checkpoint_mutex;  // one checkpoint (or background flush) at a time
    DurableState(std::string d, std::uint64_t id, FileLock l, DurableOptions o)
        : dir(std::move(d)), identity(id), lock(std::move(l)), options(o) {}
    /// Holds off checkpoints and flushes. Refused in a copy (fork()) of the process that opened
    /// the directory: the directory is not its own, and nobody there might ever unlock this.
    std::unique_lock<std::mutex> no_checkpoint() {
        if (!lock.held_here())
            throw std::runtime_error("this process is a copy (fork) of the one that opened the durable index: only that one can change it; open it here instead, once it is closed there");
        return std::unique_lock<std::mutex>(checkpoint_mutex);
    }
    DurableState(const DurableState&) = delete;
    DurableState& operator=(const DurableState&) = delete;

    /// `flush` makes the log durable (the index's; called under checkpoint_mutex).
    /// Grouped: started on a background thread, every group_interval.
    void start(std::function<void()> f) {
        flush = std::move(f);
        if (options.durability != Durability::Grouped) return;
        flusher.set(std::make_unique<Flusher>());
        Flusher* const own = flusher.get();
        own->thread = std::thread([this, own] {
            std::unique_lock<std::mutex> l(own->m);
            while (!own->stopping) {
                own->wake.wait_for(l, bounded_wait(options.group_interval), [own] { return own->stopping; });
                const std::lock_guard<std::mutex> one(checkpoint_mutex);
                flush();
            }
        });
    }
    /// Stops the flusher and flushes one last time (closing the index).
    ~DurableState() {
        if (Flusher* const own = flusher.get()) {
            {
                const std::lock_guard<std::mutex> l(own->m);
                own->stopping = true;
            }
            own->wake.notify_all();
            if (own->thread.joinable()) own->thread.join();  // GCOVR_EXCL_BR_LINE: not if the system had no thread left
        }
        if (flush && lock.held_here()) {
            const std::lock_guard<std::mutex> one(checkpoint_mutex);
            flush();
        }
    }

private:
    std::function<void()> flush;
    struct Flusher {
        std::thread thread;
        std::mutex m;
        std::condition_variable wake;
        bool stopping = false;
    };
    OfThisProcess<Flusher> flusher;
};
}  // namespace detail

}  // namespace vecdb
