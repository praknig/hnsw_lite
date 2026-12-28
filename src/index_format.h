/**
 * @file index_format.h
 * @brief Pieces of the index file format shared by persistence.cpp (files that are read
 *        into memory) and mapped.cpp (files used in place). Internal.
 */
#pragma once
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "codec.h"
#include "original_store.h"
#include "serialize.h"

namespace vecdb::format {

using persist::IndexKind;
using persist::Reader;
using persist::Writer;

inline constexpr std::uint32_t kConf = persist::tag("CONF");
inline constexpr std::uint32_t kNode = persist::tag("NODE");
inline constexpr std::uint32_t kStat = persist::tag("STAT");
inline constexpr std::uint32_t kMeta = persist::tag("META");
inline constexpr std::uint32_t kCodec = persist::tag("CODC");  // version 3
inline constexpr std::uint32_t kIvf = persist::tag("IVFL");    // version 3, Flat: inverted file

/// CODC: quantization settings, then (if trained) the codec's state and every
/// slot's code. Written for every index in version 3, even without a codec.
inline void write_codec(Writer& w, const QuantizationParams& q, const VectorCodec* codec, const std::uint8_t* codes,
                        std::size_t slots) {
    w.put<std::uint8_t>(static_cast<std::uint8_t>(q.codec));
    w.put<std::uint64_t>(q.train_after);
    w.put<std::uint8_t>(q.rerank ? 1 : 0);
    w.put<std::uint64_t>(q.rerank_factor);
    const bool trained = codec && codec->trained();
    w.put<std::uint8_t>(trained ? 1 : 0);
    if (trained) {
        const std::vector<float> state = codec->state();
        w.put<std::uint64_t>(state.size());
        w.put_floats(state.data(), state.size());
        w.put<std::uint64_t>(slots);
        w.bytes(codes, slots * codec->code_size());
    }
    w.put<std::uint64_t>(q.pq_subspaces);  // last: added for PQ, keeping earlier offsets
}

/// A 0 or 1 byte; anything else is damage.
inline bool read_flag(Reader& r, const char* what) {
    const auto b = r.get<std::uint8_t>();
    if (b > 1) throw FormatError(std::string("invalid ") + what);
    return b == 1;
}

/// What an index keeps besides codes, one byte: 0 nothing (keep_full_vectors off), 1 every
/// vector exactly as given (the only two before originals could be chosen: a file that uses
/// the default reads the same in older versions, which refuse the others), 2 no originals,
/// 3 float16 originals.
inline void write_kept(Writer& w, const QuantizationParams& q) {
    static constexpr std::uint8_t kKept[] = {1, 3, 2};  // by OriginalsKind
    w.put<std::uint8_t>(q.keep_full_vectors ? kKept[static_cast<int>(q.originals)] : 0);
}
inline void read_kept(Reader& r, QuantizationParams& q) {
    const auto b = r.get<std::uint8_t>();
    if (b > 3) throw FormatError("invalid keep-full-vectors flag");
    q.keep_full_vectors = b != 0;
    q.originals = b == 2 ? OriginalsKind::None : b == 3 ? OriginalsKind::F16 : OriginalsKind::Exact;
}

/// One vector as given, read into `out`.
inline void read_original(Reader& r, const OriginalStore& store, std::vector<std::uint32_t>& row, std::vector<float>& out) {
    row.resize(store.row_values());
    r.get_u32s(row.data(), row.size());
    if (!store.from_file(row, out)) throw FormatError("a vector value is NaN or infinite");
}

/// Throws FormatError if one of `slots` codes holds something its codec never writes.
inline void check_codes(const VectorCodec& codec, const std::uint8_t* codes, std::size_t slots) {
    const std::size_t size = codec.code_size();
    if (codec.kind() == CodecKind::PQ) {  // every code must name an existing centroid
        const std::size_t k = static_cast<const PQCodec&>(codec).centroids();
        for (std::size_t i = 0; i < slots * size; ++i)
            if (codes[i] >= k) throw FormatError("a code refers to a centroid that does not exist");
    }
    if (codec.kind() == CodecKind::PQ4) {
        const auto& q = static_cast<const PQ4Codec&>(codec);
        for (std::size_t s = 0; s < slots; ++s)
            if (!q.valid_code(codes + s * size)) throw FormatError("a code refers to a centroid that does not exist");
    }
    if (is_rabitq(codec.kind())) {  // its two numbers: NaN, infinity or impossible values would break distances
        const auto& q = static_cast<const RaBitQCodec&>(codec);
        for (std::size_t s = 0; s < slots; ++s)
            if (!q.valid_code(codes + s * size)) throw FormatError("a RaBitQ code holds an impossible length or alignment");
    }
    if (codec.kind() == CodecKind::F16 || codec.kind() == CodecKind::BF16) {  // infinity and NaN bit patterns would break the no-NaN guarantee
        const auto& h = static_cast<const HalfCodec&>(codec);
        for (std::size_t s = 0; s < slots; ++s)
            if (!h.finite(codes + s * size)) throw FormatError("a half-precision code is infinite or NaN");
    }
}

/// Reads what write_codec wrote; every value is checked.
struct LoadedCodec {
    QuantizationParams params;
    std::unique_ptr<VectorCodec> codec;
    std::vector<std::uint8_t> codes;
};
inline LoadedCodec read_codec(Reader& r, std::size_t dim, Metric metric, std::size_t slots) {
    LoadedCodec c;
    const auto kind = r.get<std::uint8_t>();
    if (kind > static_cast<std::uint8_t>(kLastCodec)) throw FormatError("unknown codec");
    c.params.codec = static_cast<CodecKind>(kind);
    c.params.train_after = static_cast<std::size_t>(r.get<std::uint64_t>());
    const auto rerank = r.get<std::uint8_t>();
    if (rerank > 1) throw FormatError("invalid re-rank flag");
    c.params.rerank = rerank == 1;
    c.params.rerank_factor = static_cast<std::size_t>(r.get<std::uint64_t>());
    validate(c.params);  // invalid settings become a FormatError (see guarded_load)
    const auto trained = r.get<std::uint8_t>();
    if (trained > 1 || (trained == 1 && c.params.codec == CodecKind::None)) throw FormatError("invalid codec training flag");
    const bool half = c.params.codec == CodecKind::F16 || c.params.codec == CodecKind::BF16;
    if (half && trained != 1) throw FormatError("a half-precision codec is always trained");
    std::vector<float> state;
    std::uint64_t count = 0;
    std::size_t code_bytes = 0;
    if (trained == 1) {
        const auto state_size = r.get_count(4, "codec state values");
        state.resize(static_cast<std::size_t>(state_size));
        r.get_floats(state.data(), state.size());
        count = r.get_count(1, "codes");
        if (count != slots) throw FormatError("the number of codes does not match the vectors");
        code_bytes = r.section_left() >= 8 ? static_cast<std::size_t>(r.section_left() - 8) : 0;  // before the last field
        c.codes.resize(code_bytes);
        r.bytes(c.codes.data(), c.codes.size());
    }
    c.params.pq_subspaces = static_cast<std::size_t>(r.get<std::uint64_t>());
    c.codec = make_codec(c.params.codec, dim, metric, c.params.pq_subspaces);  // checks the number of parts
    if (trained == 1) {
        c.codec->restore(state);  // checks the state
        if (code_bytes != slots * c.codec->code_size()) throw FormatError("codes have the wrong size");
        check_codes(*c.codec, c.codes.data(), slots);
    }
    return c;
}
/// The section CODC, its settings completed by those that CONF holds (`conf`).
inline LoadedCodec read_codec_section(Reader& r, std::size_t dim, Metric metric, std::size_t slots, const QuantizationParams& conf) {
    r.begin_section(kCodec, "CODC");
    LoadedCodec c = read_codec(r, dim, metric, slots);
    c.params.truncate_to = conf.truncate_to;
    c.params.keep_full_vectors = conf.keep_full_vectors;
    c.params.originals = conf.originals;
    r.end_section();
    return c;
}

/// Without vector values there must be codes, and full vectors must not be claimed to be kept.
inline void check_codes_only(bool values, const VectorCodec* codec, const QuantizationParams& q) {
    if (!values && (!codec || !codec->trained() || q.keep_full_vectors))
        throw FormatError("an index without vector values needs a trained codec and keep_full_vectors off");
}

inline constexpr std::uint32_t kEnd = persist::tag("END ");

/// Largest dimension accepted from a file (16 million floats per vector).

/// A temporary file name next to `path`, unique to this save, so several saves
/// to the same path at once (from threads or processes) never write into one
/// temporary file: "<path>.tmp-<counter>-<mix>". The counter makes names unique
/// within this program; the mix of thread, time and a memory address separates
/// programs.
inline std::string temporary_path(const std::string& path) {
    static std::atomic<std::uint64_t> counter{0};
    const std::uint64_t n = counter.fetch_add(1);
    std::uint64_t mix = std::uint64_t(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    mix ^= std::uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) * 0x9E3779B97F4A7C15ull;
    mix ^= std::uint64_t(reinterpret_cast<std::uintptr_t>(&counter)) << 7;
    char suffix[48];
    std::snprintf(suffix, sizeof suffix, ".tmp-%llx-%016llx", static_cast<unsigned long long>(n),
                  static_cast<unsigned long long>(mix));
    return path + suffix;
}

/// Writes to a temporary file, then renames it over `path`; removes the
/// temporary file if anything fails, so an existing file at `path` is never
/// damaged. Saves to the same path at the same time each write their own
/// temporary file, and the last rename wins: the result is always one complete file.
template <class Write>
inline void save_to_file(const std::string& path, Write&& write) {
    const std::string tmp = temporary_path(path);
    try {
        {
            std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
            if (!file) throw std::runtime_error("cannot open " + tmp + " for writing");
            const persist::StreamErrorsThrow errors(file);
            write(file);
            file.close();
            if (!file) throw std::runtime_error("writing " + tmp + " failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
        }
        std::filesystem::rename(tmp, path);
    } catch (const std::ios_base::failure&) {  // its message says only "iostream error"
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        throw std::runtime_error("cannot write " + path + ": the disk may be full (an existing file there is unchanged)");
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        throw;
    }
}

/// The extension of `path`, in lower case: ".fvecs".
inline std::string extension(const std::string& path) {
    std::string e = std::filesystem::path(path).extension().string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return e;
}

inline std::ifstream open_for_reading(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path + " for reading");
    return file;
}

/// Whether the stream, where it stands, holds a file written by save_mapped(). Reads nothing
/// for good; a stream too short for a header is not one.
inline bool is_mapped_layout(std::istream& in) {
    const auto at = in.tellg();
    unsigned char head[12] = {};
    if (at < 0) return false;
    in.read(reinterpret_cast<char*>(head), sizeof head);
    const bool whole = in.gcount() == sizeof head;
    in.clear();
    in.seekg(at);
    return whole && std::memcmp(head, persist::kMagic, 8) == 0 && persist::from_little_endian<std::uint32_t>(head + 8) == persist::kMappedVersion;
}

/// Runs a load. Problems with the content become FormatError; running out of
/// memory passes through unchanged.
template <class Load>
auto guarded_load(Load&& load) {
    try {
        return load();
    } catch (const FormatError&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        throw FormatError(std::string("invalid index content: ") + e.what());
    }
}

inline Metric read_metric(Reader& r) {
    const auto m = r.get<std::uint32_t>();
    if (m > static_cast<std::uint32_t>(kLastMetric)) throw FormatError("unknown metric");
    return static_cast<Metric>(m);
}

inline std::size_t read_dim(Reader& r) {
    const auto dim = r.get<std::uint64_t>();
    if (dim == 0 || dim > persist::kMaxDim) throw FormatError("invalid dimension");
    return static_cast<std::size_t>(dim);
}

inline void write_end(std::ostream& out) {
    persist::write_section(out, kEnd, [](Writer&) {});
    out.flush();
    if (!out) throw std::runtime_error("writing the index failed");  // GCOVR_EXCL_BR_LINE: defensive, StreamErrorsThrow throws first
}

inline void read_end(Reader& r) {
    r.begin_section(kEnd, "END");
    r.end_section();
    r.expect_end_of_file();
}


}  // namespace vecdb::format
