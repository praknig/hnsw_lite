/**
 * @file mapped.cpp
 * @brief Index files used in place: save_mapped(), open_mmap() (format version 4).
 *
 * An ordinary index file (persistence.cpp) is read into memory and its structures are built
 * from it: independent of the memory layout, but as slow as the index is large. A mapped
 * file holds the structures themselves, aligned, so that an index can point into it: opening
 * takes well under a millisecond whatever its size, pages are read from the disk when first
 * touched, the operating system may drop them again (an index can be larger than memory),
 * and processes that open the same file share them.
 *
 * Layout (little-endian):
 *   header:     as every index file (24 bytes), with version 4
 *   directory:  number of parts (u32), CRC-32 of the entries (u32), then an entry per part:
 *               tag (u32), CRC-32 of the part (u32), offset (u64), length (u64)
 *   parts:      each at a multiple of 4096, zeros between them, in this order:
 *     HEAD  sections in the ordinary format, read when opening: CONF, SIZE (slots, entry
 *           point, ... ), CODC (without codes), IVFL (Flat), META
 *     VECT  stored vectors, padded rows (absent with codes only)
 *     ORIG  vectors as given (where the index keeps them), padded rows
 *     CODE  codes (trained codec)
 *     EXTI, DELE, BUCK   the ID map: user ID and removed flag of each slot, hash table
 *     LEVL, LNK0, UPTB, UPPR   HNSW: levels, level-0 links, the table of upper-level nodes
 *           and their links
 *     FREE  HNSW: free slots, in the order they will be reused
 *
 * Opening checks the directory, HEAD and that every part has the size the settings imply.
 * With verification (the default) the whole file is then read once: checksums, and every
 * value a search relies on (links, table entries, finite numbers), so that a damaged or
 * hostile file cannot make it read outside the file. Without, the file must be trusted.
 */
#include <bit>
#include <functional>
#include <map>
#include <sstream>

#include "flat_index.h"
#include "hnsw_index.h"
#include "index_format.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace vecdb {

namespace detail {

#ifdef _WIN32
std::byte* vm_reserve(std::size_t bytes) noexcept {
    return static_cast<std::byte*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE));
}
bool vm_commit(std::byte* base, std::size_t bytes) noexcept {
    return VirtualAlloc(base, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
}
void vm_release(std::byte* base) noexcept { VirtualFree(base, 0, MEM_RELEASE); }
#endif

/// What to check of a mapped-layout file: only sizes and settings (it is trusted), every
/// value as well, or checksums too.
enum class MappedCheck { Sizes, Values, Everything };

/// The bytes of a mapped-layout file: a read-only shared mapping, or a copy in memory.
class MappedFile {
public:
    explicit MappedFile(const std::string& path) {
        (void)checked_path(path);
#ifdef _WIN32
        HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path + " for reading");
        LARGE_INTEGER size{};
        const bool sized = GetFileSizeEx(file, &size) != 0;
        size_ = sized ? static_cast<std::size_t>(size.QuadPart) : 0;
        if (size_ > 0) {
            HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (mapping) {
                data_ = static_cast<const std::byte*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
                CloseHandle(mapping);  // the view keeps it
            }
        }
        CloseHandle(file);
        if (!sized || (size_ > 0 && !data_)) throw std::runtime_error("cannot map " + path);
#else
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open " + path + " for reading");
        struct stat st {};
        const bool sized = ::fstat(fd, &st) == 0;
        size_ = sized ? static_cast<std::size_t>(st.st_size) : 0;  // GCOVR_EXCL_BR_LINE: needs a failing system call
        void* p = size_ > 0 ? ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0) : nullptr;
        ::close(fd);  // the mapping keeps the file
        if (!sized || p == MAP_FAILED) throw std::runtime_error("cannot map " + path);  // GCOVR_EXCL_BR_LINE: needs a failing system call
        data_ = static_cast<const std::byte*>(p);
#endif
        mapped_ = true;
    }
    /// Reads the rest of `in` into memory.
    explicit MappedFile(std::istream& in) {
        const persist::StreamErrorsThrow errors(in);
        const auto start = in.tellg();
        in.seekg(0, std::ios::end);
        size_ = static_cast<std::size_t>(in.tellg() - start);
        in.seekg(start);
        copy_.emplace(std::max<std::size_t>(size_, 1), AlignedBlock::Uninitialized{});
        in.read(reinterpret_cast<char*>(copy_->data()), static_cast<std::streamsize>(size_));
        if (static_cast<std::size_t>(in.gcount()) != size_) throw FormatError("the file ends early");  // GCOVR_EXCL_BR_LINE: the size was just asked for
        data_ = copy_->data();
    }
    ~MappedFile() {
        if (!mapped_ || !data_) return;
#ifdef _WIN32
        UnmapViewOfFile(data_);
#else
        ::munmap(const_cast<std::byte*>(data_), size_);
#endif
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const std::byte* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
    bool mapped_ = false;
    std::optional<AlignedBlock> copy_;
};

}  // namespace detail

using namespace format;
using Check = detail::MappedCheck;

namespace {

constexpr std::size_t kPage = 4096;
constexpr std::uint32_t kMaxParts = 16;
constexpr std::uint32_t kSize = persist::tag("SIZE");
constexpr std::size_t kEntryBytes = 24, kDirectoryAt = 24;

/// Writes the parts one after another, then the directory in front of them.
class PartWriter {
public:
    PartWriter(std::ostream& out, IndexKind kind) : out_(out), start_(out.tellp()) {
        if (start_ == std::ostream::pos_type(-1)) throw std::runtime_error("save_mapped needs a file or another stream that can seek");
        persist::write_header(out, kind, persist::kMappedVersion);
        at_ = kDirectoryAt;
        pad(kPage);  // room for the directory
    }
    void part(const char (&name)[5], const std::function<void(Writer&)>& body) {
        pad(round_up(at_, kPage));
        Writer w(&out_);
        body(w);
        w.flush();
        entries_.push_back({persist::tag(name), w.crc(), at_, w.count()});
        at_ += w.count();
    }
    void finish() {
        std::ostringstream entries;
        const persist::StreamErrorsThrow errors(entries);
        Writer w(&entries);
        for (const Entry& e : entries_) {
            w.put(e.tag);
            w.put(e.crc);
            w.put(e.offset);
            w.put(e.length);
        }
        w.flush();
        const auto end = out_.tellp();
        out_.seekp(start_ + std::ostream::off_type(kDirectoryAt));
        Writer d(&out_);
        d.put(static_cast<std::uint32_t>(entries_.size()));
        d.put(w.crc());
        d.bytes(entries.str().data(), entries.str().size());
        d.flush();
        out_.seekp(end);
        out_.flush();
        if (!out_) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
    }

private:
    struct Entry {
        std::uint32_t tag, crc;
        std::uint64_t offset, length;
    };
    void pad(std::uint64_t to) {
        static constexpr char zeros[kPage] = {};
        out_.write(zeros, static_cast<std::streamsize>(to - at_));
        at_ = to;
    }
    std::ostream& out_;
    std::ostream::pos_type start_;
    std::uint64_t at_ = 0;
    std::vector<Entry> entries_;
};

/// The parts of a file, found and bounds-checked.
class PartReader {
public:
    PartReader(const detail::MappedFile& file, IndexKind kind) : data_(file.data()), size_(file.size()) {
        if (size_ < kDirectoryAt) throw FormatError("the file is too short for a mapped index");
        const auto* bytes = reinterpret_cast<const unsigned char*>(data_);
        std::istringstream header(std::string(reinterpret_cast<const char*>(data_), kDirectoryAt));
        Reader(header).read_header(kind, persist::kMappedVersion);
        if (size_ < kPage) throw FormatError("the file is too short for a mapped index");
        const auto count = persist::from_little_endian<std::uint32_t>(bytes + kDirectoryAt);
        const auto crc = persist::from_little_endian<std::uint32_t>(bytes + kDirectoryAt + 4);
        if (count == 0 || count > kMaxParts) throw FormatError("invalid number of parts");
        const unsigned char* e = bytes + kDirectoryAt + 8;
        if (persist::kVerifyChecksums && persist::crc32(0, e, count * kEntryBytes) != crc) throw FormatError("checksum mismatch in the directory (the file is damaged)");
        std::uint64_t end = kPage;
        for (std::uint32_t i = 0; i < count; ++i, e += kEntryBytes) {
            const Part p{persist::from_little_endian<std::uint32_t>(e + 4), persist::from_little_endian<std::uint64_t>(e + 8),
                         persist::from_little_endian<std::uint64_t>(e + 16)};
            if (p.offset != round_up(end, kPage) || p.offset > size_ || p.length > size_ - p.offset) throw FormatError("a part lies outside the file or out of order");
            end = p.offset + p.length;
            if (!parts_.emplace(persist::from_little_endian<std::uint32_t>(e), p).second) throw FormatError("a repeated part");
        }
        if (end != size_) throw FormatError("unexpected bytes after the end of the index");
        directory_end_ = kDirectoryAt + 8 + count * kEntryBytes;
    }
    /// Reads the whole file: checksums, and nothing but zeros between parts.
    void verify() const {
        std::map<std::uint64_t, Part> in_order;
        for (const auto& [tag, p] : parts_) in_order.emplace(p.offset, p);
        std::uint64_t at = directory_end_;
        for (const auto& [offset, p] : in_order) {
            for (; at < offset; ++at)
                if (data_[at] != std::byte{0}) throw FormatError("unexpected bytes between parts");
            if (persist::kVerifyChecksums && persist::crc32(0, data_ + offset, static_cast<std::size_t>(p.length)) != p.crc)
                throw FormatError("checksum mismatch (the file is damaged)");
            at = offset + p.length;
        }
    }
    /// The part `name` as an array of exactly `count` values.
    template <class T>
    std::span<const T> part(const char (&name)[5], std::uint64_t count) {
        const std::span<const T> all = part<T>(name);
        if (all.size() != count) throw FormatError(std::string("part ") + name + " has the wrong size");
        return all;
    }
    template <class T>
    std::span<const T> part(const char (&name)[5]) {
        const auto p = parts_.find(persist::tag(name));
        if (p == parts_.end()) throw FormatError(std::string("part ") + name + " is missing");
        if (p->second.length % sizeof(T) != 0) throw FormatError(std::string("part ") + name + " has the wrong size");
        ++used_;
        return {reinterpret_cast<const T*>(data_ + p->second.offset), static_cast<std::size_t>(p->second.length / sizeof(T))};
    }
    void expect_all_used() const {
        if (used_ != parts_.size()) throw FormatError("the file holds a part that does not belong to this index");
    }

private:
    struct Part {
        std::uint32_t crc;
        std::uint64_t offset, length;
    };
    const std::byte* data_;
    std::size_t size_;
    std::uint64_t directory_end_ = 0;
    std::map<std::uint32_t, Part> parts_;
    std::size_t used_ = 0;
};

void need_little_endian() {
    if constexpr (std::endian::native != std::endian::little)
        throw std::runtime_error("mapped index files need a little-endian machine");  // GCOVR_EXCL_LINE
}

/// Writes `store`'s rows, padding included.
void put_rows(Writer& w, const VectorStore& store) {
    for (std::size_t n = 0; n < store.size(); ++n) w.bytes(store.row_unchecked(static_cast<NodeId>(n)), store.row_bytes());
}

/// `count` * `each`, refusing a count no file could hold.
std::uint64_t times(std::uint64_t count, std::uint64_t each) {
    if (count >= kEmpty) throw FormatError("too many vectors");
    return count * each;
}

/// Every value of `rows` finite (`floats`; otherwise checked by the caller), and zeros after them.
void check_rows(const VectorStore& rows, bool floats) {
    for (std::size_t n = 0; n < rows.size(); ++n) {
        const float* r = rows.row_unchecked(static_cast<NodeId>(n));
        bool good = true;
        for (std::size_t j = 0; floats && j < rows.dim(); ++j) good = good && std::isfinite(r[j]);
        for (std::size_t j = rows.dim(); j < rows.stride(); ++j) good = good && std::bit_cast<std::uint32_t>(r[j]) == 0;
        if (!good) throw FormatError("a stored vector holds NaN, infinity or a value beside it");
    }
}
void check_originals(const OriginalStore& originals) {
    check_rows(originals.rows(), originals.exact());
    std::vector<std::uint32_t> row(originals.row_values());
    std::vector<float> out(originals.dim());
    for (std::size_t n = 0; !originals.exact() && n < originals.size(); ++n) {
        std::memcpy(row.data(), originals.view(static_cast<NodeId>(n)).data(), row.size() * 4);
        if (!originals.from_file(row, out)) throw FormatError("a vector value is NaN or infinite");
    }
}
void check_packed(const VectorStore& rows, Metric metric, std::size_t dim) {
    if (metric != Metric::Hamming) return;
    for (std::size_t n = 0; n < rows.size(); ++n)
        if (!valid_packed_bits(rows.row_unchecked(static_cast<NodeId>(n)), dim)) throw FormatError("a stored vector does not hold packed bits");
}

/// Every value of the tables: those that are there (null: not) hold only what an index can.
void check_values(const VectorStore* vectors, Metric metric, std::size_t dim, const OriginalStore* originals, const VectorCodec* codec,
                  const std::uint8_t* codes, std::size_t slots) {
    if (vectors) check_rows(*vectors, metric != Metric::Hamming), check_packed(*vectors, metric, dim);
    if (originals) check_originals(*originals);
    if (codec) check_codes(*codec, codes, slots);
}

/// The tables both kinds of index have, written and read in the same order. Vectors and
/// originals only if given; codes only of a trained codec.
void put_tables(PartWriter& parts, std::size_t slots, const VectorStore* vectors, const OriginalStore* originals, const VectorCodec* codec,
                const std::uint8_t* codes, const IdMap& ids) {
    if (vectors) parts.part("VECT", [&](Writer& w) { put_rows(w, *vectors); });
    if (originals) parts.part("ORIG", [&](Writer& w) { put_rows(w, originals->rows()); });
    if (codec && codec->trained()) parts.part("CODE", [&](Writer& w) { w.bytes(codes, slots * codec->code_size()); });
    parts.part("EXTI", [&](Writer& w) { w.bytes(ids.externals().data(), ids.externals().size_bytes()); });
    parts.part("DELE", [&](Writer& w) { w.bytes(ids.deleted_flags().data(), ids.deleted_flags().size_bytes()); });
    parts.part("BUCK", [&](Writer& w) { w.bytes(ids.buckets().data(), ids.buckets().size_bytes()); });
}
struct Tables {
    const std::byte* vectors = nullptr;
    const std::byte* originals = nullptr;
    std::span<const std::uint8_t> codes;
    std::span<const std::uint64_t> externals;
    std::span<const std::uint8_t> deleted;
    std::span<const NodeId> buckets;
};
/// `vectors` and `originals`: the empty stores they will belong to, for the size of a row.
Tables read_tables(PartReader& parts, std::uint64_t n, bool values, const VectorStore& vectors, const OriginalStore* originals, const VectorCodec* codec) {
    Tables t;
    if (values) t.vectors = parts.part<std::byte>("VECT", times(n, vectors.row_bytes())).data();
    if (originals) t.originals = parts.part<std::byte>("ORIG", times(n, originals->rows().row_bytes())).data();
    if (codec) t.codes = parts.part<std::uint8_t>("CODE", times(n, codec->code_size()));
    t.externals = parts.part<std::uint64_t>("EXTI", n);
    t.deleted = parts.part<std::uint8_t>("DELE", n);
    t.buckets = parts.part<NodeId>("BUCK");
    return t;
}

/// Writes HEAD: the sections that `sections` writes to a stream, as an ordinary file has them.
template <class Sections>
void put_head(PartWriter& parts, Sections&& sections) {
    parts.part("HEAD", [&](Writer& w) {
        std::ostringstream head;
        const persist::StreamErrorsThrow head_errors(head);
        sections(head);
        w.bytes(head.str().data(), head.str().size());
    });
}

/// HEAD as a stream, without copying it.
struct ViewBuffer : std::streambuf {
    explicit ViewBuffer(std::span<const char> s) {
        char* p = const_cast<char*>(s.data());  // read only
        setg(p, p, p + s.size());
    }
    pos_type seekoff(off_type off, std::ios::seekdir dir, std::ios::openmode) override {
        char* const from = dir == std::ios::beg ? eback() : dir == std::ios::end ? egptr() : gptr();
        setg(eback(), from + off, egptr());
        return pos_type(gptr() - eback());
    }
    pos_type seekpos(pos_type p, std::ios::openmode which) override { return seekoff(off_type(p), std::ios::beg, which); }
};
struct HeadReader {
    ViewBuffer view;
    std::istream in;
    Reader r;
    explicit HeadReader(PartReader& parts) : view(parts.part<char>("HEAD")), in(&view), r(in) {
        r.assume_version(persist::kVersion);  // HEAD holds sections as an ordinary file does
    }
};

}  // namespace

// ---------------------------------------------------------------- HnswIndex

void HnswIndex::save_mapped(const std::string& path, const OperationOptions& options) const {
    need_little_endian();
    const auto guard = lock_.settled_read();
    save_to_file(path, [&](std::ostream& out) { save_mapped_unlocked(out, options); });
}

void HnswIndex::save_mapped(std::ostream& out, const OperationOptions& options) const {
    need_little_endian();
    const auto guard = lock_.settled_read();
    save_mapped_unlocked(out, options);
}

void HnswIndex::save_mapped_unlocked(std::ostream& out, const OperationOptions& options) const {
    detail::OperationControl control(options, storage_.size());
    const persist::StreamErrorsThrow errors(out);
    const GraphStorage& graph = storage_.graph();
    const IdMap& ids = storage_.ids();
    const std::vector<GraphStorage::UpperEntry> upper = graph.upper_table_for_file();
    PartWriter parts(out, IndexKind::Hnsw);
    put_head(parts, [&](std::ostream& head) {
        persist::write_section(head, kConf, [&](Writer& c) { write_conf(c); });
        persist::write_section(head, kSize, [&](Writer& c) {
            c.put<std::uint64_t>(storage_.size());
            c.put<std::uint64_t>(live_);
            c.put<std::uint32_t>(entry_);
            c.put<std::int32_t>(max_level_);
            c.put<std::uint64_t>(rng_.state);
            c.put<std::uint64_t>(graph.upper_nodes());
        });
        persist::write_section(head, kCodec, [&](Writer& c) { write_codec(c, params_.quantization, codec_.get(), nullptr, 0); });
        persist::write_section(head, kMeta, [&](Writer& c) { metadata_.save(c); });
    });
    put_tables(parts, storage_.size(), codes_only() ? nullptr : &storage_.vectors(), storage_.originals(), codec_.get(), codes_.data(), ids);
    parts.part("LEVL", [&](Writer& w) { w.bytes(graph.levels().data(), graph.levels().size_bytes()); });
    parts.part("LNK0", [&](Writer& w) {
        for (std::size_t n = 0; n < graph.size();) {
            const auto run = graph.layer0_run(static_cast<NodeId>(n));
            w.bytes(run.data(), run.size_bytes());
            n += run.size() / graph.M0();
        }
    });
    parts.part("UPTB", [&](Writer& w) { w.bytes(upper.data(), upper.size() * sizeof upper[0]); });
    parts.part("UPPR", [&](Writer& w) {
        for (std::size_t n = 0; n < graph.size(); ++n)
            for (int l = 1; l <= graph.level(static_cast<NodeId>(n)); ++l) {
                const auto links = graph.links(static_cast<NodeId>(n), l);
                w.bytes(links.data(), links.size_bytes());
            }
    });
    parts.part("FREE", [&](Writer& w) { w.bytes(free_slots_.data(), free_slots_.size() * sizeof(NodeId)); });
    control.advance(storage_.size());  // may throw Cancelled: the temporary file goes
    parts.finish();
    control.finish();
}

std::unique_ptr<HnswIndex> HnswIndex::attach_mapped(std::shared_ptr<const detail::MappedFile> file, detail::MappedCheck check) {
    PartReader parts(*file, IndexKind::Hnsw);
    if (check == Check::Everything) parts.verify();
    const bool verify = check != Check::Sizes;
    HeadReader head(parts);
    Reader& r = head.r;
    r.begin_section(kConf, "CONF");
    auto conf = read_conf(r);
    r.end_section();
    std::unique_ptr<HnswIndex>& index = conf.first;
    const bool values = conf.second;
    HnswIndex& x = *index;
    r.begin_section(kSize, "SIZE");
    const auto n = r.get<std::uint64_t>();
    const auto live = r.get<std::uint64_t>();
    const auto entry = r.get<std::uint32_t>();
    const auto top = r.get<std::int32_t>();
    x.rng_.state = r.get<std::uint64_t>();
    const auto upper_nodes = r.get<std::uint64_t>();
    r.end_section();
    LoadedCodec c = read_codec_section(r, x.indexed_dim(), x.metric_, 0, x.params_.quantization);
    x.params_.quantization = c.params;
    x.codec_ = std::move(c.codec);
    const bool trained = x.codec_ && x.codec_->trained();
    check_codes_only(values, x.codec_.get(), x.params_.quantization);

    // Every table, exactly as long as the settings imply.
    const std::size_t M0 = 2 * x.params_.M;
    const auto slots = static_cast<std::size_t>(times(n, 1));
    const VectorStore& vs = x.storage_.vectors();
    const Tables t = read_tables(parts, n, values, vs, x.storage_.originals(), trained ? x.codec_.get() : nullptr);
    if (trained) x.codes_.refer(t.codes);
    const auto deleted = t.deleted;
    const auto levels = parts.part<std::uint8_t>("LEVL", n);
    const auto layer0 = parts.part<NodeId>("LNK0", times(n, M0));
    const auto table = parts.part<GraphStorage::UpperEntry>("UPTB");
    const auto upper = parts.part<NodeId>("UPPR");
    const auto free_slots = parts.part<NodeId>("FREE");
    parts.expect_all_used();
    auto power_of_two = [](std::size_t s) { return s == 0 || std::has_single_bit(s); };
    if (!power_of_two(t.buckets.size()) || !power_of_two(table.size()) || live > n || (live > 0 && live >= t.buckets.size()) || upper_nodes > n ||
        (upper_nodes > 0 && upper_nodes >= table.size()))
        throw FormatError("a lookup table has an impossible size");
    if (live == 0 ? entry != kEmpty || top != -1 : entry >= n || deleted[entry] || levels[entry] != top) throw FormatError("invalid entry point or top level");
    if (free_slots.size() != n - live) throw FormatError("the free list does not match the removed vectors");
    x.storage_.refer(slots, t.vectors, t.originals);
    x.storage_.ids().refer(t.externals, deleted, t.buckets, static_cast<std::size_t>(live));
    x.storage_.graph().refer(levels, layer0.data(), table, static_cast<std::size_t>(upper_nodes), upper);
    x.free_slots_.assign(free_slots.begin(), free_slots.end());
    x.entry_ = entry;
    x.max_level_ = top;
    x.live_ = static_cast<std::size_t>(live);
    if (verify) {
        const IdMap& ids = x.storage_.ids();
        if (!ids.valid()) throw FormatError("the table of IDs is not consistent");
        if (!x.storage_.graph().valid(upper.size())) throw FormatError("a link points outside the index or to itself, or the table of upper levels is not consistent");
        for (std::size_t s = 0; s < slots; ++s)
            if (!deleted[s] && levels[s] > top) throw FormatError("invalid entry point or top level");
        std::vector<bool> seen(slots, false);
        for (const NodeId s : x.free_slots_) {
            if (s >= n || !deleted[s] || seen[s]) throw FormatError("invalid free list");
            seen[s] = true;
        }
        check_values(values ? &vs : nullptr, x.metric_, x.dim(), x.storage_.originals(), trained ? x.codec_.get() : nullptr, t.codes.data(), slots);
    }
    r.begin_section(kMeta, "META");
    x.metadata_ = MetadataStore::load(r, slots, [&](NodeId s) { return !deleted[s]; });
    r.end_section();
    r.expect_end_of_file();
    x.mapped_ = std::move(file);
    x.lock_.set_read_only(true);
    return std::move(index);
}

std::unique_ptr<HnswIndex> HnswIndex::open_mmap(const std::string& path, const LoadOptions& options) {
    need_little_endian();
    auto file = std::make_shared<const detail::MappedFile>(path);
    return guarded_load([&] { return attach_mapped(std::move(file), options.verify_checksum ? Check::Everything : Check::Sizes); });
}

std::unique_ptr<HnswIndex> HnswIndex::load_mapped_layout(std::istream& in, bool checksums) {
    need_little_endian();
    auto index = attach_mapped(std::make_shared<const detail::MappedFile>(in), checksums ? Check::Everything : Check::Values);
    index->storage_.own();
    index->codes_.own();
    index->mapped_.reset();
    index->lock_.set_read_only(false);
    return index;
}

// ---------------------------------------------------------------- FlatIndex

void FlatIndex::save_mapped(const std::string& path, const OperationOptions& options) const {
    need_little_endian();
    const auto guard = lock_.settled_read();
    save_to_file(path, [&](std::ostream& out) { save_mapped_unlocked(out, options); });
}

void FlatIndex::save_mapped(std::ostream& out, const OperationOptions& options) const {
    need_little_endian();
    const auto guard = lock_.settled_read();
    save_mapped_unlocked(out, options);
}

void FlatIndex::save_mapped_unlocked(std::ostream& out, const OperationOptions& options) const {
    detail::OperationControl control(options, vectors_.size());
    const persist::StreamErrorsThrow errors(out);
    PartWriter parts(out, IndexKind::Flat);
    put_head(parts, [&](std::ostream& head) {
        persist::write_section(head, kConf, [&](Writer& c) { write_conf(c); });
        persist::write_section(head, kSize, [&](Writer& c) { c.put<std::uint64_t>(vectors_.size()); });
        persist::write_section(head, kCodec, [&](Writer& c) { write_codec(c, quant_, codec_.get(), nullptr, 0); });
        persist::write_section(head, kIvf, [&](Writer& c) { write_ivf(c); });
        persist::write_section(head, kMeta, [&](Writer& c) { metadata_.save(c); });
    });
    put_tables(parts, vectors_.size(), codes_only() ? nullptr : &vectors_, originals_ ? &*originals_ : nullptr, codec_.get(), codes_.data(), ids_);
    control.advance(vectors_.size());  // may throw Cancelled: the temporary file goes
    parts.finish();
    control.finish();
}

std::unique_ptr<FlatIndex> FlatIndex::attach_mapped(std::shared_ptr<const detail::MappedFile> file, detail::MappedCheck check) {
    PartReader parts(*file, IndexKind::Flat);
    if (check == Check::Everything) parts.verify();
    const bool verify = check != Check::Sizes;
    HeadReader head(parts);
    Reader& r = head.r;
    r.begin_section(kConf, "CONF");
    auto conf = read_conf(r);
    r.end_section();
    std::unique_ptr<FlatIndex>& index = conf.first;
    const bool values = conf.second;
    FlatIndex& x = *index;
    if (!values) x.vectors_.drop_values();
    r.begin_section(kSize, "SIZE");
    const auto n = r.get<std::uint64_t>();
    r.end_section();
    LoadedCodec c = read_codec_section(r, x.indexed_dim(), x.metric_, 0, x.quant_);
    x.quant_ = c.params;
    x.codec_ = std::move(c.codec);
    const bool trained = x.codec_ && x.codec_->trained();
    check_codes_only(values, x.codec_.get(), x.quant_);
    const auto slots = static_cast<std::size_t>(times(n, 1));
    const Tables t = read_tables(parts, n, values, x.vectors_, x.originals_ ? &*x.originals_ : nullptr, trained ? x.codec_.get() : nullptr);
    if (trained) x.codes_.refer(t.codes);
    parts.expect_all_used();
    if ((!t.buckets.empty() && !std::has_single_bit(t.buckets.size())) || (n > 0 && n >= t.buckets.size())) throw FormatError("a lookup table has an impossible size");
    x.vectors_.refer(t.vectors, slots);
    if (x.originals_) x.originals_->refer(t.originals, slots);
    x.ids_.refer(t.externals, t.deleted, t.buckets, slots);
    x.live_ = slots;
    if (verify) {
        if (!x.ids_.valid()) throw FormatError("the table of IDs is not consistent");
        check_values(values ? &x.vectors_ : nullptr, x.metric_, x.dim(), x.originals_ ? &*x.originals_ : nullptr, trained ? x.codec_.get() : nullptr, t.codes.data(), slots);
    }
    r.begin_section(kIvf, "IVFL");
    x.read_ivf(r);
    r.end_section();
    r.begin_section(kMeta, "META");
    x.metadata_ = MetadataStore::load(r, slots, [](NodeId) { return true; });
    r.end_section();
    r.expect_end_of_file();
    x.mapped_ = std::move(file);
    x.lock_.set_read_only(true);
    return std::move(index);
}

std::unique_ptr<FlatIndex> FlatIndex::open_mmap(const std::string& path, const LoadOptions& options) {
    need_little_endian();
    auto file = std::make_shared<const detail::MappedFile>(path);
    return guarded_load([&] { return attach_mapped(std::move(file), options.verify_checksum ? Check::Everything : Check::Sizes); });
}

std::unique_ptr<FlatIndex> FlatIndex::load_mapped_layout(std::istream& in, bool checksums) {
    need_little_endian();
    auto index = attach_mapped(std::make_shared<const detail::MappedFile>(in), checksums ? Check::Everything : Check::Values);
    index->vectors_.own();
    if (index->originals_) index->originals_->own();
    index->ids_.own();
    index->codes_.own();
    index->make_blocks();
    index->mapped_.reset();
    index->lock_.set_read_only(false);
    return index;
}

}  // namespace vecdb
