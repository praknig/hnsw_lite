/**
 * @file wal_replay.cpp
 * @brief Attaching a write-ahead log to an index, and replaying one (durability, D2).
 */
#include <new>
#include <system_error>
#include <unordered_set>

#include "flat_index.h"
#include "sparse.h"
#include "hnsw_index.h"
#include "serialize.h"
#include "wal_ops.h"

namespace vecdb {

namespace {

void refuse_with_log(IndexLock& lock, const ChangeLog& log) {
    const auto guard = lock.read();
    if (log.attached()) throw std::logic_error("replay: detach the log first (replayed changes must not be logged again)");
}

/// Replays records: skips aborted operations, and calls apply(op) for the others,
/// which succeeded when they were made, so they must again. Only the final operation
/// may fail (a stop can have left it unfinished): then it is dropped and this returns
/// true. Any other failure means the log does not match: FormatError.
template <class Apply>
bool replay_loop(std::span<const WalRecord> records, Apply&& apply) {
    std::unordered_set<std::uint64_t> aborted;
    for (const WalRecord& r : records)
        if (r.type == walop::kAbort) aborted.insert(walop::decode(r.type, r.payload).lsn);
    // The last operation not aborted: the only one a stop can have left unfinished.
    std::uint64_t final_lsn = 0;
    for (const WalRecord& r : records)
        if (r.type != walop::kAbort && !aborted.count(r.lsn)) final_lsn = r.lsn;
    for (const WalRecord& r : records) {
        if (r.type == walop::kAbort || aborted.count(r.lsn)) continue;
        const walop::Op op = walop::decode(r.type, r.payload);
        // Logged and not aborted: it succeeded when it was made, so it must again.
        try {
            apply(op);
        } catch (const FormatError&) {  // GCOVR_EXCL_START: no index operation throws FormatError
            throw;
        }  // GCOVR_EXCL_STOP
        catch (const std::bad_alloc&) {  // of this machine now, not of the log: nothing may be dropped for it
            throw;
        } catch (const std::system_error&) {  // GCOVR_EXCL_LINE: no thread to be had
            throw;                            // GCOVR_EXCL_LINE
        } catch (const std::exception& e) {
            // The final operation may have been in progress when the process stopped:
            // logged, failed, and stopped before its abort record. Anywhere else, the
            // log does not match the index.
            if (r.lsn == final_lsn) return true;
            throw FormatError("replaying log record " + std::to_string(r.lsn) + " failed: " + e.what() +
                              " (the log does not match the index it is replayed onto)");
        }
    }
    return false;
}

/// Replays records onto an index: the operations both index types have, plus
/// `own(op)` for the others (false: a type this index cannot replay).
template <class Index, class Own>
bool replay_records(Index& index, std::span<const WalRecord> records, Own&& own) {
    return replay_loop(records, [&](const walop::Op& op) {
            switch (op.type) {
                case walop::kAdd: index.add(op.ids.at(0), op.vectors, op.metadata.at(0)); break;
                case walop::kAddBatch:
                    if (op.metadata.empty()) index.add_batch(op.ids, op.vectors, 1);
                    else index.add_batch(op.ids, op.vectors, op.metadata, 1);
                    break;
                case walop::kRemove: (void)index.remove(op.ids.at(0)); break;
                case walop::kRemoveBatch: (void)index.remove_batch(op.ids); break;
                case walop::kUpdate:
                    if (op.metadata.empty()) (void)index.update(op.ids.at(0), op.vectors);
                    else (void)index.update(op.ids.at(0), op.vectors, op.metadata[0]);
                    break;
                case walop::kSetMetadata:
                case walop::kSetMetadataIds:
                    for (std::uint64_t id : op.ids) (void)index.set_metadata(id, op.metadata.at(0));
                    break;
                case walop::kRebuild: (void)index.rebuild(op.rebuild); break;
                case walop::kTrainCodec: index.train_codec(); break;
                case walop::kCreatePayloadIndex: index.create_payload_index(op.field); break;
                default:
                    if (!own(op)) throw FormatError("log record of a type this index cannot replay");
            }
    });
}

}  // namespace

// ---------------------------------------------------------------- HnswIndex

void HnswIndex::attach_log(WalWriter log) {
    const auto guard = lock_.write("attach_log");
    if (durable_) throw std::logic_error("attach_log: a durable index keeps its own log");
    log_.attach(std::move(log));
}

std::optional<WalWriter> HnswIndex::detach_log() {
    const auto guard = lock_.write("detach_log");
    if (durable_) throw std::logic_error("detach_log: a durable index keeps its own log");
    return log_.detach();
}

bool HnswIndex::replay(std::span<const WalRecord> records) {
    refuse_with_log(lock_, log_);
    return replay_records(*this, records, [&](const walop::Op& op) {
        switch (op.type) {
            case walop::kCompact: (void)compact(); return true;
            case walop::kReorder: (void)reorder(); return true;
            case walop::kUpkeep: (void)upkeep(op.upkeep); return true;
            case walop::kSetPlanner: set_planner_params(op.planner); return true;
            case walop::kSetAutoCompact: set_auto_compact(op.fraction); return true;
            default: return false;
        }
    });
}

// ---------------------------------------------------------------- FlatIndex

void FlatIndex::attach_log(WalWriter log) {
    const auto guard = lock_.write("attach_log");
    if (durable_) throw std::logic_error("attach_log: a durable index keeps its own log");
    log_.attach(std::move(log));
}

std::optional<WalWriter> FlatIndex::detach_log() {
    const auto guard = lock_.write("detach_log");
    if (durable_) throw std::logic_error("detach_log: a durable index keeps its own log");
    return log_.detach();
}

bool FlatIndex::replay(std::span<const WalRecord> records) {
    refuse_with_log(lock_, log_);
    return replay_records(*this, records, [&](const walop::Op& op) {
        if (op.type != walop::kTrainLists) return false;
        train_lists();
        return true;
    });
}

// ---------------------------------------------------------------- SparseIndex

bool SparseIndex::replay(std::span<const WalRecord> records) {
    refuse_with_log(lock_, log_);
    return replay_loop(records, [&](const walop::Op& op) {
        switch (op.type) {
            case walop::kSparseWrite: {
                const std::uint64_t id = op.ids.at(0);
                const Metadata* md = op.metadata.empty() ? nullptr : &op.metadata[0];
                if (op.mode == walop::kSparseAdd) add(id, op.sparse, md ? *md : Metadata());
                else if (op.mode == walop::kSparseUpdate) (void)(md ? update(id, op.sparse, *md) : update(id, op.sparse));
                else (void)(md ? upsert(id, op.sparse, *md) : upsert(id, op.sparse));
                break;
            }
            case walop::kRemove: (void)remove(op.ids.at(0)); break;
            case walop::kRemoveBatch: (void)remove_batch(op.ids); break;
            case walop::kSetMetadata: (void)set_metadata(op.ids.at(0), op.metadata.at(0)); break;
            case walop::kCompact: compact(); break;
            default: throw FormatError("log record of a type a sparse index cannot replay");
        }
    });
}

}  // namespace vecdb
