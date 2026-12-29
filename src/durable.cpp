/**
 * @file durable.cpp
 * @brief Durable index directories: creating, recovering, checkpointing; see durable.h.
 *
 * The order of steps keeps a directory recoverable whatever moment a crash hits:
 *  - creating: DURABLE (the identity) is written first, atomically; without it a
 *    directory is an unfinished creation and is created again;
 *  - checkpoint: the new log segment exists before the snapshot is written, so a
 *    crash in between leaves the older snapshot and both segments;
 *  - snapshots are written to a temporary file, synced, renamed, and the
 *    directory synced: a partial snapshot never appears under its real name;
 *  - pruning comes last, once the new snapshot is safely in place.
 */
#include <algorithm>
#include <charconv>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

#include "collection.h"
#include "files.h"
#include "inspect.h"
#include "sparse.h"
#include "flat_index.h"
#include "hnsw_index.h"
#include "serialize.h"

namespace vecdb {

namespace fs = std::filesystem;

namespace {

constexpr char kMetaMagic[8] = {'H', 'N', 'S', 'W', 'D', 'U', 'R', '1'};
enum Kind : std::uint32_t { kHnsw = 1, kFlat = 2, kCollection = 3, kSparse = 4 };

std::string join(const std::string& dir, const std::string& name) { return (fs::path(dir) / name).string(); }

std::string numbered(const char* prefix, std::uint64_t lsn, const char* suffix) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s%020" PRIu64 "%s", prefix, lsn, suffix);
    return buf;
}
std::string snapshot_name(std::uint64_t lsn) { return numbered("snapshot-", lsn, ".idx"); }
std::string segment_name(std::uint64_t lsn) { return numbered("wal-", lsn, ".log"); }

/// LSNs of the files named prefix<20 digits>suffix, ascending.
std::vector<std::uint64_t> numbered_files(const std::string& dir, const std::string& prefix, const std::string& suffix) {
    std::vector<std::uint64_t> out;
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.size() != prefix.size() + 20 + suffix.size() || n.rfind(prefix, 0) != 0 || n.substr(n.size() - suffix.size()) != suffix) continue;
        const std::string digits = n.substr(prefix.size(), 20);
        std::uint64_t number = 0;  // (20 digits may be too many)
        const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), number);
        if (error != std::errc() || end != digits.data() + digits.size() || !e.is_regular_file()) continue;
        out.push_back(number);
    }
    std::sort(out.begin(), out.end());
    return out;
}

/// Writes a file through `write`, then syncs, renames into place and syncs the
/// directory: it appears complete under `path`, or not at all.
template <class Write>
void write_durably(const std::string& dir, const std::string& path, Write&& write) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot create " + tmp);
        write(out);
        out.flush();
        if (!out) throw std::runtime_error("cannot write " + tmp);  // GCOVR_EXCL_LINE: a full or failing disk
    }
    wal::sync_path(tmp);
    fs::rename(tmp, path);
    wal::sync_directory(dir);
}

void write_meta(const std::string& dir, Kind kind, std::uint64_t identity) {
    unsigned char m[32] = {};
    std::memcpy(m, kMetaMagic, 8);
    persist::to_little_endian(std::uint32_t(kind), m + 8);
    persist::to_little_endian(identity, m + 16);
    persist::to_little_endian(persist::crc32(0, m, 28), m + 28);
    write_durably(dir, join(dir, "DURABLE"), [&](std::ostream& out) { out.write(reinterpret_cast<const char*>(m), sizeof m); });
}

/// Reads the file DURABLE of `dir` into `m`; false if it is missing or damaged.
bool read_meta_bytes(const std::string& dir, unsigned char (&m)[32]) {
    std::ifstream in(join(dir, "DURABLE"), std::ios::binary);
    return in.read(reinterpret_cast<char*>(m), sizeof m) && std::memcmp(m, kMetaMagic, 8) == 0 &&
           persist::from_little_endian<std::uint32_t>(m + 28) == persist::crc32(0, m, 28);
}

std::uint64_t read_meta(const std::string& dir, Kind kind) {
    unsigned char m[32];
    if (!read_meta_bytes(dir, m)) throw FormatError("not a durable index directory (DURABLE damaged): " + dir);
    if (persist::from_little_endian<std::uint32_t>(m + 8) != kind)
        throw std::invalid_argument("durable directory holds another kind of index: " + dir);
    return persist::from_little_endian<std::uint64_t>(m + 16);
}

std::uint64_t random_identity() {
    std::random_device rd;
    return (std::uint64_t(rd()) << 32 | rd()) | 1;  // never 0
}

/// What opening found or created, before the index takes it over.
template <class Index>
struct Opened {
    std::unique_ptr<Index> index;
    std::optional<WalWriter> log;
    std::shared_ptr<detail::DurableState> state;
    bool dropped = false;  // an unfinished final operation was dropped: checkpoint at once
};

/// Creates or recovers a durable directory. `create` makes the empty index for a
/// new directory; `load` reads a snapshot.
template <class Index, class Create, class Load>
Opened<Index> open_dir(const std::string& given, Kind kind, Create&& create, Load&& load, const DurableOptions& options,
                       RecoveryStats* stats) {
    if (options.keep_snapshots < 1) throw std::invalid_argument("DurableOptions::keep_snapshots must be at least 1");
    if (options.group_interval.count() < 1) throw std::invalid_argument("DurableOptions::group_interval must be at least 1 ms");
    const std::string dir = fs::absolute(checked_path(given)).string();  // the program may change its working directory
    fs::create_directories(dir);
    FileLock lock(join(dir, "LOCK"));
    for (const auto& e : fs::directory_iterator(dir))  // a snapshot cut short by a crash
        if (e.path().extension() == ".tmp") fs::remove(e.path());
    RecoveryStats st;
    Opened<Index> o;
    std::uint64_t identity = 0;
    if (!fs::exists(join(dir, "DURABLE"))) {  // new, or a creation cut short: (re)create
        const std::vector<std::uint64_t> snaps = numbered_files(dir, "snapshot-", ".idx"), segs = numbered_files(dir, "wal-", ".log");
        // A creation leaves at most its first snapshot, of an empty index, and a segment without records.
        // Anything more is an index whose DURABLE was lost: not ours to delete.
        auto beyond_first = [](const std::vector<std::uint64_t>& numbers) { return !numbers.empty() && numbers.back() > 1; };
        if (beyond_first(snaps) || beyond_first(segs) || (!segs.empty() && fs::file_size(join(dir, segment_name(1))) > wal::kHeaderSize))
            throw FormatError("the file DURABLE is missing, but the directory holds an index's snapshots or log (restore the file from a backup): " + dir);
        for (const std::uint64_t l : snaps) fs::remove(join(dir, snapshot_name(l)));
        for (const std::uint64_t l : segs) fs::remove(join(dir, segment_name(l)));
        identity = random_identity();
        o.index = create();  // may refuse the settings: before anything is written
        write_durably(dir, join(dir, snapshot_name(1)), [&](std::ostream& out) { o.index->save(out); });
        o.log = WalWriter::create(join(dir, segment_name(1)), identity, 1);
        write_meta(dir, kind, identity);  // last (it syncs the directory): with DURABLE, the directory is complete
        st.created = true;
        st.snapshot_lsn = 1;
    } else {
        identity = read_meta(dir, kind);
        // The newest snapshot that loads; older ones are fallbacks.
        const std::vector<std::uint64_t> snaps = numbered_files(dir, "snapshot-", ".idx");
        for (auto it = snaps.rbegin(); it != snaps.rend() && !o.index; ++it) {
            try {
                o.index = load(join(dir, snapshot_name(*it)));
                st.snapshot_lsn = *it;
            } catch (const FormatError&) {  // GCOVR_EXCL_BR_LINE: other errors (a snapshot that cannot be opened) propagate
                ++st.fallbacks;
            }
        }
        if (!o.index) throw FormatError("no snapshot in " + dir + " can be read");
        // Every record from the snapshot on, across segments, without gaps.
        const std::vector<std::uint64_t> segs = numbered_files(dir, "wal-", ".log");
        std::vector<WalRecord> records;
        std::uint64_t expected = st.snapshot_lsn;
        std::string last;
        for (std::size_t i = 0; i < segs.size(); ++i) {
            const std::string path = join(dir, segment_name(segs[i]));
            // A crash while creating a segment (after the file appears, before its header is
            // complete) leaves a newest segment no longer than a header and unreadable. It
            // cannot hold a record (records follow the header): discard it; a new one is
            // started below. Anywhere else, or with data after it, this is damage.
            if (i + 1 == segs.size() && std::filesystem::file_size(path) <= wal::kHeaderSize) {
                bool interrupted = false;
                try {
                    (void)wal::read_segment(path);
                } catch (const FormatError&) {
                    interrupted = true;
                }
                if (interrupted) {
                    st.torn_bytes = std::filesystem::file_size(path);
                    std::filesystem::remove(path);
                    continue;
                }
            }
            WalScan s = wal::read_segment(path);
            if (s.identity != identity) throw FormatError("log segment from another index in " + dir);
            if (s.first_lsn != segs[i]) throw FormatError("log segment named for another LSN in " + dir);
            const std::uint64_t end = s.first_lsn + s.records.size();
            if (end <= expected && !(end == expected && i + 1 == segs.size())) continue;  // before the snapshot  // GCOVR_EXCL_BR_LINE: checkpoints leave no empty segment before another
            if (s.first_lsn > expected) throw FormatError("log records missing before LSN " + std::to_string(s.first_lsn) + " in " + dir);
            if (s.torn_tail() && i + 1 != segs.size())
                throw FormatError("a torn record in an earlier log segment (history lost) in " + dir);
            st.torn_bytes = s.file_size - s.valid_end;
            ++st.segments;
            for (WalRecord& r : s.records)
                if (r.lsn >= expected) records.push_back(std::move(r));  // GCOVR_EXCL_BR_LINE: checkpoints start segments at snapshots, so no segment straddles one
            expected = end;
            last = join(dir, segment_name(segs[i]));
        }
        st.replayed = records.size();
        st.dropped_unfinished = o.dropped = o.index->replay(records);
        // Continue the last segment (cutting off a torn tail), or start one.
        if (!last.empty()) o.log = WalWriter::open(last, identity);
        else o.log = WalWriter::create(join(dir, segment_name(expected)), identity, expected);
        if (o.log->next_lsn() != expected) throw FormatError("log segments do not continue the snapshot in " + dir);  // GCOVR_EXCL_LINE: checked above
    }
    o.state = std::make_shared<detail::DurableState>(dir, identity, std::move(lock), options);
    if (stats) *stats = st;
    return o;
}

/// A checkpoint, given the index's log and a way to save it (the caller holds a
/// lock that excludes changes). Returns the snapshot's LSN.
template <class Save>
std::uint64_t checkpoint_dir(detail::DurableState& d, ChangeLog& log, Save&& save) {
    if (!d.lock.is_at(join(d.dir, "LOCK")))
        throw std::runtime_error("checkpoint: the index's directory was moved, replaced or deleted while open, nothing is written there: " + d.dir);
    const std::uint64_t lsn = log.writer().next_lsn();
    const std::string snap = join(d.dir, snapshot_name(lsn));
    const std::string segment = join(d.dir, segment_name(lsn));
    // A log that failed with nothing in its segment has no new segment to move to (it
    // would have the same name): this one is started again.
    if (log.writer().broken() && log.writer().path() == segment) log.writer().restart(d.identity);
    if (fs::exists(snap)) return lsn;  // nothing logged since the last one
    // 1. A new segment, so that the snapshot covers exactly what precedes it. If an
    //    earlier attempt rotated already and then failed to write its snapshot, the
    //    log is still that segment, with nothing in it: retry the snapshot alone.
    if (log.writer().path() != segment) {
        if (!log.writer().broken()) log.sync();
        log.rotate(WalWriter::create(segment, d.identity, lsn));  // heals a failed log: the snapshot holds the true state
        wal::sync_directory(d.dir);
    }
    // 2. The snapshot.
    write_durably(d.dir, snap, save);
    // 3. Prune: keep the newest snapshots, and the segments the oldest kept one needs.
    const std::vector<std::uint64_t> snaps = numbered_files(d.dir, "snapshot-", ".idx");
    if (snaps.size() > d.options.keep_snapshots) {
        const std::size_t drop = snaps.size() - d.options.keep_snapshots;
        for (std::size_t i = 0; i < drop; ++i) fs::remove(join(d.dir, snapshot_name(snaps[i])));
        const std::uint64_t oldest_kept = snaps[drop];
        for (const std::uint64_t l : numbered_files(d.dir, "wal-", ".log"))
            if (l < oldest_kept) fs::remove(join(d.dir, segment_name(l)));
        wal::sync_directory(d.dir);
    }
    return lsn;
}

/// Hands the directory to the opened index, whose members `log` and `durable` are: its log
/// is flushed in the background from now on.
template <class Index>
void start_flushing(Opened<Index>& o, ChangeLog& log, std::shared_ptr<detail::DurableState>& durable) {
    durable = std::move(o.state);
    durable->start([&log] { log.flush(); });
}

/// The last steps of open_durable(): the index opened, ready for use.
template <class Index>
std::unique_ptr<Index> started(Opened<Index>& o, IndexLock& lock, ChangeLog& log, std::shared_ptr<detail::DurableState>& durable,
                               const DurableOptions& options) {
    {
        const auto guard = lock.write("open_durable");
        log.set_sync_each(options.durability == Durability::Synced);
        log.attach(std::move(*o.log));
    }
    start_flushing(o, log, durable);
    if (o.dropped) (void)o.index->checkpoint();  // never replay the dropped record again
    return std::move(o.index);
}

/// checkpoint() of an index. `no_changes` returns the lock that excludes changes (and a
/// batch midway) until the snapshot is written.
template <class Guard, class Save>
std::uint64_t checkpoint_index(const std::shared_ptr<detail::DurableState>& durable, detail::Observed& observed, ChangeLog& log,
                               Guard&& no_changes, Save&& save) {
    if (!durable) throw std::logic_error("checkpoint: not a durable index (open it with open_durable)");
    detail::Timed timed(observed, "checkpoint");
    const auto one = durable->no_checkpoint();
    const auto guard = no_changes();
    return checkpoint_dir(*durable, log, save);
}

}  // namespace

// ---------------------------------------------------------------- HnswIndex

std::unique_ptr<HnswIndex> HnswIndex::open_durable(const std::string& dir, std::size_t dim, Metric metric, const HnswParams& params,
                                                   Schema schema, const DurableOptions& options, RecoveryStats* stats) {
    Opened<HnswIndex> o = open_dir<HnswIndex>(
        dir, kHnsw, [&] { return std::make_unique<HnswIndex>(dim, metric, params, std::move(schema)); },
        [](const std::string& path) { return HnswIndex::load(path); }, options, stats);
    if (o.index->dim() != dim || o.index->metric() != metric)
        throw std::invalid_argument("open_durable: the directory holds an index of another dimension or metric");
    if (params.colocate_links) o.index->colocate_links(true);  // memory layout: not stored, the caller's choice
    return started(o, o.index->lock_, o.index->log_, o.index->durable_, options);
}

std::uint64_t HnswIndex::checkpoint() {
    return checkpoint_index(durable_, observed_, log_, [&] { return lock_.settled_read(); }, [&](std::ostream& out) { save_unlocked(out, {}); });  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
}

// ---------------------------------------------------------------- FlatIndex

std::unique_ptr<FlatIndex> FlatIndex::open_durable(const std::string& dir, std::size_t dim, Metric metric, Schema schema,
                                                   const QuantizationParams& quantization, const IvfParams& ivf,
                                                   const DurableOptions& options, RecoveryStats* stats) {
    Opened<FlatIndex> o = open_dir<FlatIndex>(
        dir, kFlat, [&] { return std::make_unique<FlatIndex>(dim, metric, std::move(schema), quantization, ivf); },
        [](const std::string& path) { return FlatIndex::load(path); }, options, stats);
    if (o.index->dim() != dim || o.index->metric() != metric)
        throw std::invalid_argument("open_durable: the directory holds an index of another dimension or metric");
    return started(o, o.index->lock_, o.index->log_, o.index->durable_, options);
}

std::uint64_t FlatIndex::checkpoint() {
    return checkpoint_index(durable_, observed_, log_, [&] { return lock_.read(); }, [&](std::ostream& out) { save_unlocked(out, {}); });  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
}

// ---------------------------------------------------------------- SparseIndex

std::unique_ptr<SparseIndex> SparseIndex::open_durable(const std::string& dir, Schema schema, const DurableOptions& options,
                                                       RecoveryStats* stats) {
    Opened<SparseIndex> o = open_dir<SparseIndex>(
        dir, kSparse, [&] { return std::make_unique<SparseIndex>(std::move(schema)); },
        [](const std::string& path) { return SparseIndex::load(path); }, options, stats);
    return started(o, o.index->lock_, o.index->log_, o.index->durable_, options);
}

std::uint64_t SparseIndex::checkpoint() {
    return checkpoint_index(durable_, observed_, log_, [&] { return lock_.read(); }, [&](std::ostream& out) { save_unlocked(out); });
}

// ---------------------------------------------------------------- Collection

std::unique_ptr<Collection> Collection::open(const std::string& dir, CollectionOptions options, RecoveryStats* stats) {
    const DurableOptions durability = options.durability;
    const MaintenancePolicy maintenance = options.maintenance;
    options.maintenance.mode = Maintenance::Manual;  // no background work until the collection is set up
    RecoveryStats local;
    RecoveryStats* st = stats ? stats : &local;
    Opened<Collection> o = open_dir<Collection>(
        dir, kCollection, [&] { return std::make_unique<Collection>(options); },
        [](const std::string& path) { return Collection::load(path); }, durability, st);
    const CollectionOptions& got = o.index->options_;
    if (got.dim != options.dim || got.metric != options.metric || got.text != options.text || got.sparse != options.sparse)
        throw std::invalid_argument("Collection::open: the directory holds a collection with another dimension, metric or sides");
    const auto same_field = [](const VectorField& a, const VectorField& b) { return a.name == b.name && a.dim == b.dim && a.metric == b.metric && a.multi == b.multi; };
    if (!std::equal(got.vectors.begin(), got.vectors.end(), options.vectors.begin(), options.vectors.end(), same_field))
        throw std::invalid_argument("Collection::open: the directory holds a collection with other named vectors");
    if (got.tenant_field != options.tenant_field)
        throw std::invalid_argument("Collection::open: the directory holds a collection with other tenants (tenant_field \"" + got.tenant_field + "\")");
    if (got.bm25.unicode != options.bm25.unicode || got.bm25.stop_words != options.bm25.stop_words || got.bm25.stem != options.bm25.stem)
        throw std::invalid_argument("Collection::open: the directory holds a collection with other text analysis (queries would not match its documents)");
    o.index->options_.durability = durability;
    o.index->options_.ef = options.ef;  // runtime settings come from the caller
    // Likewise, how memory is laid out: of what is there, and (options_) of tenants to come.
    if (options.hnsw.colocate_links) o.index->options_.hnsw.colocate_links = true;
    for (std::size_t f = 0; f < options.vectors.size(); ++f)
        if (options.vectors[f].hnsw.colocate_links) o.index->options_.vectors[f].hnsw.colocate_links = true;
    for (const auto& [tenant, sides] : o.index->all_sides()) {
        if (options.hnsw.colocate_links && sides->dense) sides->dense->colocate_links(true);
        for (std::size_t f = 0; f < options.vectors.size(); ++f)
            if (options.vectors[f].hnsw.colocate_links) (sides->named[f]->multi ? *sides->named[f]->multi->tokens_ : *sides->named[f]->single).colocate_links(true);
    }
    // The settings stored with the collection are kept. The caller can switch a feature
    // on (and set a default lifetime), never off by leaving it out: set_ttl() and
    // set_string_ids() switch them off. Checked before anything is attached.
    const Runtime stored = o.index->runtime();
    Runtime wanted = stored;
    if (options.ttl.enabled) {
        wanted.ttl.enabled = true;
        if (options.ttl.default_ms > 0) wanted.ttl.default_ms = options.ttl.default_ms;
    }
    if (options.string_ids) wanted.string_ids = true;
    if (options.ttl.default_ms < 0) throw std::invalid_argument("TtlOptions::default_ms must not be negative");
    o.index->check_runtime(wanted.ttl, wanted.string_ids);  // a stored strict schema must have the reserved fields
    o.index->log_.set_sync_each(durability.durability == Durability::Synced);
    o.index->log_.attach(std::move(*o.log));
    start_flushing(o, o.index->log_, o.index->durable_);
    o.index->checkpoint_lsn_ = st->snapshot_lsn;
    if (o.dropped) (void)o.index->checkpoint();  // never replay the dropped record again
    if (wanted.ttl.enabled != stored.ttl.enabled || wanted.ttl.default_ms != stored.ttl.default_ms || wanted.string_ids != stored.string_ids)
        o.index->change_settings(wanted);  // logged: a crash before the next checkpoint keeps it
    o.index->set_maintenance(maintenance);
    return std::move(o.index);
}

std::uint64_t Collection::checkpoint() {
    if (!durable_) throw std::logic_error("checkpoint: not a durable collection (open it with Collection::open)");
    if (searching_here()) throw std::logic_error("checkpoint: refused from inside a search of this collection");
    detail::Timed timed(observed_, "checkpoint");
    const auto one = durable_->no_checkpoint();
    const std::shared_lock<SharedMutex> lock(mutex_);  // no change can run until the snapshot is written
    const std::uint64_t lsn = checkpoint_dir(*durable_, log_, [&](std::ostream& out) { save_unlocked(out); });
    checkpoint_lsn_ = lsn;
    checkpoint_time_ = std::chrono::steady_clock::now().time_since_epoch().count();
    return lsn;
}

// ---------------------------------------------------------------- identify (inspect.h)

const char* stored_kind_name(StoredKind kind) {
    switch (kind) {
        case StoredKind::Flat: return "flat";
        case StoredKind::Hnsw: return "hnsw";
        case StoredKind::Sparse: return "sparse";
        case StoredKind::Collection: return "collection";
        case StoredKind::MultiVector: return "multivector";
        default: return "disk";
    }
}

namespace {
/// A file's kind and format version, from its first 24 bytes.
StoredInfo identify_file(const std::string& path) {
    std::ifstream in = open_for_reading(path);
    unsigned char h[24] = {};
    in.read(reinterpret_cast<char*>(h), sizeof h);
    StoredInfo info;
    info.bytes = fs::file_size(path);
    if (in.gcount() >= 24 && std::memcmp(h, persist::kMagic, 8) == 0) {
        info.version = persist::from_little_endian<std::uint32_t>(h + 8);
        switch (persist::from_little_endian<std::uint32_t>(h + 16)) {
            case 1: info.kind = StoredKind::Flat; return info;
            case 2: info.kind = StoredKind::Hnsw; return info;
            case 3: info.kind = StoredKind::Sparse; return info;
            case 4: info.kind = StoredKind::Collection; return info;
            case 5: info.kind = StoredKind::MultiVector; return info;
            default: throw FormatError("an hnsw-lite file of an unknown kind: " + path);
        }
    }
    if (in.gcount() >= 8 && std::memcmp(h, "HNSWDISK", 8) == 0) {
        info.kind = StoredKind::Disk;
        return info;
    }
    throw FormatError("not an hnsw-lite file or durable directory: " + path);
}
}  // namespace

StoredInfo identify(const std::string& path) {
    if (!fs::is_directory(checked_path(path))) return identify_file(path);
    unsigned char m[32];
    if (!read_meta_bytes(path, m)) throw FormatError("not an hnsw-lite durable directory (no valid DURABLE file): " + path);
    StoredInfo info;
    info.durable = true;
    switch (persist::from_little_endian<std::uint32_t>(m + 8)) {
        case kHnsw: info.kind = StoredKind::Hnsw; break;
        case kFlat: info.kind = StoredKind::Flat; break;
        case kCollection: info.kind = StoredKind::Collection; break;
        case kSparse: info.kind = StoredKind::Sparse; break;
        default: throw FormatError("a durable directory of an unknown kind: " + path);
    }
    info.identity = persist::from_little_endian<std::uint64_t>(m + 16);
    info.snapshots = numbered_files(path, "snapshot-", ".idx");
    info.segments = numbered_files(path, "wal-", ".log");
    for (const auto& e : fs::directory_iterator(path))
        if (e.is_regular_file()) info.bytes += e.file_size();
    if (!info.snapshots.empty()) info.version = identify_file(join(path, snapshot_name(info.snapshots.back()))).version;
    return info;
}

}  // namespace vecdb
