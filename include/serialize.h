/**
 * @file serialize.h
 * @brief The saved-file format: checksums, a writer and a reader for untrusted files.
 *
 * File layout (all numbers little-endian):
 *
 *   header:   magic "HNSWLITE" (8 bytes), format version (u32: this library writes
 *             3 and reads 1 to 3), byte-order mark
 *             (u32 0x01020304), index kind (u32: 1 Flat, 2 HNSW), reserved (u32, 0)
 *   sections: tag (4 ASCII bytes), payload length (u64), payload, CRC-32 of the payload (u32)
 *   last:     an "END " section with an empty payload; nothing may follow it
 *
 * Sections appear in a fixed order per index kind; see persistence.cpp.
 *
 * The reader treats the file as untrusted: every read is checked against the
 * bytes left in the section and in the file, and every count is checked
 * against those bytes before anything is allocated, so a damaged count cannot
 * trigger a huge allocation. Any problem throws FormatError.
 */
#pragma once
#include <array>
#include "common.h"
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ios>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace vecdb {

/// A saved file is damaged, truncated, from an unsupported version, or of the
/// wrong index kind. A failed load never produces a partly built index.
class FormatError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace persist {

/// Checksums are verified in every normal build. Fuzzing builds (the standard
/// macro libFuzzer and OSS-Fuzz define) skip the comparison, so that mutated
/// inputs reach the validation behind it instead of stopping at a checksum.
#ifdef FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION
inline constexpr bool kVerifyChecksums = false;
#else
inline constexpr bool kVerifyChecksums = true;
#endif

/// The largest dimension a file may claim (16.7 million): checked before anything
/// is allocated from it, by every loader.
inline constexpr std::uint64_t kMaxDim = vecdb::kMaxDim;

inline constexpr char kMagic[8] = {'H', 'N', 'S', 'W', 'L', 'I', 'T', 'E'};
/// The version this library writes. Version 2 added, for cosine indexes, each
/// vector as given (before normalization) right after the stored vector;
/// version 3 added the CODC section (quantization settings, codec, codes).
inline constexpr std::uint32_t kVersion = 3;
/// Files used in place, with a layout of their own (save_mapped(), mapped.cpp).
inline constexpr std::uint32_t kMappedVersion = 4;
/// The oldest version this library still reads.
inline constexpr std::uint32_t kOldestVersion = 1;
inline constexpr std::uint32_t kByteOrderMark = 0x01020304u;

enum class IndexKind : std::uint32_t { Flat = 1, Hnsw = 2, Sparse = 3, Collection = 4, MultiVector = 5 };

/// In place of a 32-bit length: a 64-bit one follows (Writer::put_blob).
constexpr std::uint32_t kLongBlob = 0xFFFFFFFFu;

/// Section tag from 4 ASCII characters.
constexpr std::uint32_t tag(const char (&s)[5]) {
    return std::uint32_t(std::uint8_t(s[0])) | std::uint32_t(std::uint8_t(s[1])) << 8 |
           std::uint32_t(std::uint8_t(s[2])) << 16 | std::uint32_t(std::uint8_t(s[3])) << 24;
}

namespace detail {
/// Tables for CRC-32 slicing-by-8: t[0] is the classic byte table, t[k] advances t[k-1]
/// by one more byte, so eight bytes are folded in one step. Built at compile time.
constexpr std::array<std::array<std::uint32_t, 256>, 8> make_crc_tables() {
    std::array<std::array<std::uint32_t, 256>, 8> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        t[0][i] = c;
    }
    for (std::size_t k = 1; k < 8; ++k)
        for (std::uint32_t i = 0; i < 256; ++i) t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFFu];
    return t;
}
inline constexpr auto kCrcTables = make_crc_tables();
}  // namespace detail

/// Updates a CRC-32 (the IEEE polynomial, as in zlib, PNG and Ethernet) with `n` bytes:
/// eight bytes per step (slicing-by-8), the same result as one byte at a time. Bytes are
/// read in little-endian order explicitly, so the result is the same on any machine.
inline std::uint32_t crc32(std::uint32_t crc, const void* data, std::size_t n) {
    const auto& t = detail::kCrcTables;
    const auto* p = static_cast<const unsigned char*>(data);
    crc = ~crc;
    for (; n >= 8; p += 8, n -= 8) {
        const std::uint32_t lo = crc ^ (std::uint32_t(p[0]) | std::uint32_t(p[1]) << 8 | std::uint32_t(p[2]) << 16 | std::uint32_t(p[3]) << 24);
        const std::uint32_t hi = std::uint32_t(p[4]) | std::uint32_t(p[5]) << 8 | std::uint32_t(p[6]) << 16 | std::uint32_t(p[7]) << 24;
        crc = t[7][lo & 0xFFu] ^ t[6][(lo >> 8) & 0xFFu] ^ t[5][(lo >> 16) & 0xFFu] ^ t[4][lo >> 24] ^
              t[3][hi & 0xFFu] ^ t[2][(hi >> 8) & 0xFFu] ^ t[1][(hi >> 16) & 0xFFu] ^ t[0][hi >> 24];
    }
    for (; n > 0; --n, ++p) crc = t[0][(crc ^ *p) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

/// An integer or floating-point value in little-endian byte order.
template <class T>
void to_little_endian(T value, unsigned char* out) {
    static_assert(std::is_arithmetic_v<T>);
    using U = std::conditional_t<sizeof(T) == 1, std::uint8_t,
              std::conditional_t<sizeof(T) == 2, std::uint16_t,
              std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>>;
    U bits;
    std::memcpy(&bits, &value, sizeof(T));
    for (std::size_t i = 0; i < sizeof(T); ++i) out[i] = static_cast<unsigned char>(bits >> (8 * i));
}

template <class T>
T from_little_endian(const unsigned char* in) {
    static_assert(std::is_arithmetic_v<T>);
    using U = std::conditional_t<sizeof(T) == 1, std::uint8_t,
              std::conditional_t<sizeof(T) == 2, std::uint16_t,
              std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>>;
    U bits = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) bits = U(bits | U(U(in[i]) << (8 * i)));
    T value;
    std::memcpy(&value, &bits, sizeof(T));
    return value;
}

/**
 * @brief Writes one section's payload. With no stream it only counts bytes,
 *        which is how a section's length is found before it is written.
 */
class Writer {
public:
    explicit Writer(std::ostream* out) : out_(out) {}

    void bytes(const void* p, std::size_t n) {
        if (out_) {
            if (n <= kBufSize - buf_pos_) {
                if (n > 0) std::memcpy(buf_ + buf_pos_, p, n);
                buf_pos_ += n;
            } else {
                flush();
                if (n >= kBufSize) {
                    write_raw(p, n);
                } else {
                    std::memcpy(buf_, p, n);
                    buf_pos_ = n;
                }
            }
        }
        count_ += n;
    }

    void flush() {
        if (buf_pos_ > 0) {
            write_raw(buf_, buf_pos_);
            buf_pos_ = 0;
        }
    }

    template <class T>
    void put(T value) {
        unsigned char buf[sizeof(T)];
        to_little_endian(value, buf);
        bytes(buf, sizeof(T));
    }

    void put_string(std::string_view s) {
        if (s.size() > std::numeric_limits<std::uint32_t>::max())  // GCOVR_EXCL_BR_LINE: needs a string over 4 GB
            throw std::length_error("string too long to save");  // GCOVR_EXCL_LINE: needs a string over 4 GB
        put<std::uint32_t>(static_cast<std::uint32_t>(s.size()));
        bytes(s.data(), s.size());
    }

    /// A string of any length, such as a whole index. Written as put_string() writes it while
    /// its length fits below `limit` (32 bits); otherwise the largest 32-bit value, then the
    /// length in 64 bits. (`limit` is lowered by tests only.)
    void put_blob(std::string_view s, std::uint64_t limit = kLongBlob) {
        if (s.size() < limit) {
            put<std::uint32_t>(static_cast<std::uint32_t>(s.size()));
        } else {
            put<std::uint32_t>(kLongBlob);
            put<std::uint64_t>(s.size());
        }
        bytes(s.data(), s.size());
    }

    void put_floats(const float* p, std::size_t n) {
        if constexpr (std::endian::native == std::endian::little) {
            bytes(p, n * sizeof(float));
            // GCOVR_EXCL_START: big-endian machines only; CI machines are little-endian
        } else {
            for (std::size_t i = 0; i < n; ++i) put(p[i]);
        }
        // GCOVR_EXCL_STOP
    }

    void put_u32s(const std::uint32_t* p, std::size_t n) {
        if constexpr (std::endian::native == std::endian::little) {
            bytes(p, n * sizeof(std::uint32_t));
            // GCOVR_EXCL_START: big-endian machines only; CI machines are little-endian
        } else {
            for (std::size_t i = 0; i < n; ++i) put(p[i]);
        }
        // GCOVR_EXCL_STOP
    }

    std::uint64_t count() const { return count_; }
    /// True in the counting pass, which only measures a section's length.
    bool counting() const { return out_ == nullptr; }
    std::uint32_t crc() const { return crc_; }

private:
    static constexpr std::size_t kBufSize = 16384;

    void write_raw(const void* p, std::size_t n) {
        out_->write(static_cast<const char*>(p), static_cast<std::streamsize>(n));
        if (!*out_) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
        crc_ = crc32(crc_, p, n);
    }

    std::ostream* out_;
    std::uint64_t count_ = 0;
    std::uint32_t crc_ = 0;
    std::size_t buf_pos_ = 0;
    unsigned char buf_[kBufSize];
};

/**
 * @brief Makes a stream rethrow errors from inside its buffer (such as running
 *        out of memory) instead of only setting badbit, for the lifetime of this
 *        object; the stream's previous setting is restored afterwards.
 *
 * Without it, a stream that runs out of memory while growing quietly stops
 * writing, and a save would produce a damaged file without reporting an error.
 * A stream already in a failed state throws std::ios_base::failure at once.
 */
class StreamErrorsThrow {
public:
    explicit StreamErrorsThrow(std::ios& s) : s_(s), previous_(s.exceptions()) { s_.exceptions(previous_ | std::ios::badbit); }
    ~StreamErrorsThrow() {
        try {
            s_.exceptions(previous_);
            // GCOVR_EXCL_START: unreachable, restoring a less strict setting cannot throw
        } catch (...) {
        }
        // GCOVR_EXCL_STOP
    }
    StreamErrorsThrow(const StreamErrorsThrow&) = delete;
    StreamErrorsThrow& operator=(const StreamErrorsThrow&) = delete;

private:
    std::ios& s_;
    std::ios::iostate previous_;
};

/// Writes the file header.
inline void write_header(std::ostream& out, IndexKind kind, std::uint32_t version = kVersion) {
    unsigned char buf[24];
    std::memcpy(buf, kMagic, 8);
    to_little_endian(version, buf + 8);
    to_little_endian(kByteOrderMark, buf + 12);
    to_little_endian(static_cast<std::uint32_t>(kind), buf + 16);
    to_little_endian(std::uint32_t(0), buf + 20);
    out.write(reinterpret_cast<const char*>(buf), sizeof buf);
    if (!out) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
}

/// Writes a section: on seekable streams (files and stringstreams), writes the
/// payload in a single pass and patches the 8-byte length header via seekp();
/// falls back to a two-pass count-then-write on non-seekable streams.
template <class Body>
void write_section(std::ostream& out, std::uint32_t section_tag, Body&& body) {
    const std::ostream::pos_type start = out.tellp();
    if (start != std::ostream::pos_type(-1)) {
        unsigned char head[12];
        to_little_endian(section_tag, head);
        to_little_endian(std::uint64_t{0}, head + 4);
        out.write(reinterpret_cast<const char*>(head), sizeof head);
        if (!out) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
        Writer w(&out);
        body(w);
        w.flush();
        unsigned char crc[4];
        to_little_endian(w.crc(), crc);
        out.write(reinterpret_cast<const char*>(crc), sizeof crc);
        if (!out) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
        const std::ostream::pos_type end = out.tellp();
        unsigned char len[8];
        to_little_endian(w.count(), len);
        out.seekp(start + std::ostream::off_type(4));
        out.write(reinterpret_cast<const char*>(len), sizeof len);
        out.seekp(end);
        if (!out) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
        return;
    }
    Writer counter(nullptr);
    body(counter);
    unsigned char head[12];
    to_little_endian(section_tag, head);
    to_little_endian(counter.count(), head + 4);
    out.write(reinterpret_cast<const char*>(head), sizeof head);
    if (!out) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
    Writer w(&out);
    body(w);
    w.flush();
    if (w.count() != counter.count()) throw std::logic_error("section length changed while writing");  // GCOVR_EXCL_BR_LINE: defensive
    unsigned char crc[4];
    to_little_endian(w.crc(), crc);
    out.write(reinterpret_cast<const char*>(crc), sizeof crc);
    if (!out) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
}

/**
 * @brief Reads a saved file, treating it as untrusted.
 *
 * The stream must be seekable (files and string streams are), so the file's
 * size is known before reading: no count may claim more data than remains.
 */
class Reader {
public:
    /// Without `checksums` they are not compared (the reader still checks every size and value).
    explicit Reader(std::istream& in, bool checksums = true) : checksums_(checksums && kVerifyChecksums), in_(in), errors_(in) {
        const auto start = in_.tellg();
        in_.seekg(0, std::ios::end);
        const auto end = in_.tellg();
        in_.seekg(start);
        if (start < 0 || end < start || !in_) throw FormatError("the stream must be seekable");  // GCOVR_EXCL_BR_LINE: only the first condition can fail in practice (tested)
        file_left_ = static_cast<std::uint64_t>(end - start);
    }

    /// Reads and checks the header; throws FormatError for anything unexpected.
    /// `mapped`: kMappedVersion is expected, and no other.
    void read_header(IndexKind expected, std::uint32_t mapped = 0) {
        unsigned char buf[24];
        raw(buf, sizeof buf, "header");
        if (std::memcmp(buf, kMagic, 8) != 0) throw FormatError("not an hnsw-lite index file");
        const auto version = from_little_endian<std::uint32_t>(buf + 8);
        if (mapped != 0 && version != mapped)
            throw FormatError("not a mapped index file (format version " + std::to_string(version) + "): open_mmap() needs one written by save_mapped()");
        if (mapped == 0 && (version < kOldestVersion || version > kVersion))
            throw FormatError("unsupported format version " + std::to_string(version) + " (this library reads versions " +
                              std::to_string(kOldestVersion) + " to " + std::to_string(kVersion) + ")");
        version_ = version;
        if (from_little_endian<std::uint32_t>(buf + 12) != kByteOrderMark) throw FormatError("unsupported byte order");
        const auto kind = from_little_endian<std::uint32_t>(buf + 16);
        if (kind != static_cast<std::uint32_t>(expected))
            throw FormatError(kind == 1 ? "the file holds a Flat index, not " + std::string(expected == IndexKind::Hnsw ? "an HNSW" : "a sparse") + " index"
                              : kind == 2 ? "the file holds an HNSW index, not " + std::string(expected == IndexKind::Flat ? "a Flat" : "a sparse") + " index"
                              : kind == 3 ? std::string("the file holds a sparse index")
                              : kind == 4 ? std::string("the file holds a collection")
                              : kind == 5 ? std::string("the file holds a multivector index")
                                          : std::string("unknown index kind"));
        if (from_little_endian<std::uint32_t>(buf + 20) != 0) throw FormatError("reserved header field is not zero");
    }

    /// For sections without a header of their own (inside a mapped file): written as in `version`.
    void assume_version(std::uint32_t version) { version_ = version; }

    /// Starts the next section, which must have tag `expected`.
    void begin_section(std::uint32_t expected, const char* name) {
        unsigned char head[12];
        raw(head, sizeof head, name);
        if (from_little_endian<std::uint32_t>(head) != expected) throw FormatError(std::string("expected section ") + name);
        const auto length = from_little_endian<std::uint64_t>(head + 4);
        if (length > file_left_) throw FormatError(std::string("section ") + name + " is longer than the file");
        section_left_ = length;
        stream_section_left_ = length;
        buf_pos_ = 0;
        buf_len_ = 0;
        crc_ = 0;
        name_ = name;
    }

    /// Ends the section: every byte must have been read, and the checksum must match.
    void end_section() {
        if (section_left_ != 0) throw FormatError(std::string("unexpected data at the end of section ") + name_);
        unsigned char buf[4];
        raw(buf, sizeof buf, name_);
        if (checksums_ && from_little_endian<std::uint32_t>(buf) != crc_)
            throw FormatError(std::string("checksum mismatch in section ") + name_ + " (the file is damaged)");
    }

    /// After the final section: the file must end here.
    void expect_end_of_file() {
        if (file_left_ != 0) throw FormatError("unexpected bytes after the end of the index");
    }

    void bytes(void* p, std::size_t n) {
        if (n > section_left_) throw FormatError(std::string("section ") + name_ + " ends early");
        section_left_ -= n;
        auto* dst = static_cast<unsigned char*>(p);
        const std::size_t avail = buf_len_ - buf_pos_;
        if (n <= avail) {
            if (n > 0) std::memcpy(dst, buf_ + buf_pos_, n);
            buf_pos_ += n;
            return;
        }
        if (avail > 0) {
            std::memcpy(dst, buf_ + buf_pos_, avail);
            dst += avail;
            n -= avail;
            buf_pos_ = buf_len_ = 0;
        }
        if (n >= kBufSize) {
            raw(dst, n, name_);
            stream_section_left_ -= n;
            if (checksums_) crc_ = crc32(crc_, dst, n);
            return;
        }
        const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(kBufSize, stream_section_left_));
        raw(buf_, chunk, name_);
        stream_section_left_ -= chunk;
        if (checksums_) crc_ = crc32(crc_, buf_, chunk);
        std::memcpy(dst, buf_, n);
        buf_pos_ = n;
        buf_len_ = chunk;
    }

    template <class T>
    T get() {
        unsigned char buf[sizeof(T)];
        bytes(buf, sizeof(T));
        return from_little_endian<T>(buf);
    }

    /// Reads a count of items that each take at least `min_bytes` (at least 1), rejecting it
    /// unless that many bytes remain in the section (checked before allocating).
    std::uint64_t get_count(std::uint64_t min_bytes, const char* what) {
        const auto n = get<std::uint64_t>();
        if (n > section_left_ / min_bytes)
            throw FormatError(std::string("count of ") + what + " exceeds the data in the file");
        return n;
    }

    std::string get_string() {
        const auto n = get<std::uint32_t>();
        if (n > section_left_) throw FormatError(std::string("string in section ") + name_ + " is longer than the section");
        std::string s(n, '\0');
        bytes(s.data(), n);
        return s;
    }  // GCOVR_EXCL_LINE: gcov counts this brace separately (return value optimization)

    /// A string written by put_blob().
    std::string get_blob() {
        std::uint64_t n = get<std::uint32_t>();
        if (n == kLongBlob) n = get<std::uint64_t>();
        if (n > section_left_) throw FormatError(std::string("string in section ") + name_ + " is longer than the section");
        std::string s(static_cast<std::size_t>(n), '\0');
        bytes(s.data(), s.size());
        return s;
    }  // GCOVR_EXCL_LINE: gcov counts this brace separately (return value optimization)

    /// Reads `n` floats; every value must be finite.
    void get_floats(float* out, std::size_t n) {
        if constexpr (std::endian::native == std::endian::little) {
            if (n > section_left_ / sizeof(float)) throw FormatError(std::string("section ") + name_ + " ends early");
            bytes(out, n * sizeof(float));
            // GCOVR_EXCL_START: big-endian machines only; CI machines are little-endian
        } else {
            for (std::size_t i = 0; i < n; ++i) out[i] = get<float>();
        }
        // GCOVR_EXCL_STOP
        for (std::size_t i = 0; i < n; ++i)
            if (!std::isfinite(out[i])) throw FormatError("a stored vector contains NaN or infinity");
    }

    void get_u32s(std::uint32_t* out, std::size_t n) {
        if constexpr (std::endian::native == std::endian::little) {
            if (n > section_left_ / sizeof(std::uint32_t)) throw FormatError(std::string("section ") + name_ + " ends early");  // GCOVR_EXCL_BR_LINE: checked by caller
            bytes(out, n * sizeof(std::uint32_t));
            // GCOVR_EXCL_START: big-endian machines only; CI machines are little-endian
        } else {
            for (std::size_t i = 0; i < n; ++i) out[i] = get<std::uint32_t>();
        }
        // GCOVR_EXCL_STOP
    }

    std::uint64_t section_left() const { return section_left_; }

    /// The file's format version (after read_header).
    std::uint32_t version() const { return version_; }

private:
    static constexpr std::size_t kBufSize = 16384;

    void raw(void* p, std::size_t n, const char* where) {
        if (n > file_left_) throw FormatError(std::string("the file ends early (in ") + where + ")");
        in_.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
        if (static_cast<std::size_t>(in_.gcount()) != n) throw FormatError(std::string("the file ends early (in ") + where + ")");  // GCOVR_EXCL_BR_LINE: defensive, the size was checked above
        file_left_ -= n;
    }

    bool checksums_;
    std::istream& in_;
    StreamErrorsThrow errors_;  // running out of memory while reading is reported as such
    std::uint64_t file_left_ = 0;
    std::uint64_t section_left_ = 0;
    std::uint64_t stream_section_left_ = 0;
    std::uint32_t crc_ = 0;
    const char* name_ = "header";
    std::uint32_t version_ = 0;
    std::size_t buf_pos_ = 0;
    std::size_t buf_len_ = 0;
    unsigned char buf_[kBufSize];
};

}  // namespace persist
}  // namespace vecdb