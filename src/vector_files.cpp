/**
 * @file vector_files.cpp
 * @brief Reading and writing .fvecs, .bvecs, .ivecs and .fbin files (vector_files.h).
 */
#include "vector_files.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "index_format.h"
#include "serialize.h"

namespace vecdb {

namespace {

/// A read file whose size is known.
struct Input {
    std::ifstream in;
    std::string path;
    std::uint64_t bytes = 0;

    explicit Input(const std::string& p) : path(p) {
        std::error_code ec;
        bytes = std::filesystem::file_size(p, ec);
        if (!ec) in.open(p, std::ios::binary);
        if (!in.is_open()) throw std::runtime_error("cannot read " + p);
    }
    void read(std::uint64_t at, unsigned char* out, std::size_t n) {
        in.seekg(static_cast<std::streamoff>(at));
        if (!in.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(n))) throw std::runtime_error("reading " + path + " failed");
    }
};

/// Rows of `width` bytes, `head` of them a length to check, starting at `start`.
template <class T, class Stored>
VectorRows<T> read_rows(Input& f, std::uint64_t start, std::size_t head, std::size_t dim, std::uint64_t rows, std::size_t limit, std::size_t first) {
    const std::size_t width = head + dim * sizeof(Stored);
    const std::uint64_t from = std::min<std::uint64_t>(first, rows);
    const std::size_t n = static_cast<std::size_t>(limit == 0 ? rows - from : std::min<std::uint64_t>(limit, rows - from));
    VectorRows<T> out;
    out.dim = dim;
    out.values.reserve(n * dim);
    // A few megabytes at a time, whole rows.
    const std::size_t block = std::max<std::size_t>(1, (std::size_t(4) << 20) / width);
    std::vector<unsigned char> buf;
    for (std::size_t done = 0; done < n;) {
        const std::size_t now = std::min(block, n - done);
        buf.resize(now * width);
        f.read(start + (from + done) * width, buf.data(), buf.size());
        for (std::size_t r = 0; r < now; ++r) {
            const unsigned char* row = buf.data() + r * width;
            if (head && persist::from_little_endian<std::uint32_t>(row) != dim)
                throw FormatError(f.path + ": row " + std::to_string(from + done + r) + " has " + std::to_string(persist::from_little_endian<std::uint32_t>(row)) + " values, not " + std::to_string(dim) + " as the first");
            for (std::size_t i = 0; i < dim; ++i) out.values.push_back(static_cast<T>(persist::from_little_endian<Stored>(row + head + i * sizeof(Stored))));
        }
        done += now;
    }
    return out;
}

template <class T, class Stored>
VectorRows<T> read_vecs(const std::string& path, std::size_t limit, std::size_t first) {
    Input f(path);
    if (f.bytes == 0) return {};
    unsigned char head[4];
    if (f.bytes < 4) throw FormatError(path + ": shorter than one row");
    f.read(0, head, 4);
    const std::uint32_t dim = persist::from_little_endian<std::uint32_t>(head);
    const std::uint64_t width = 4 + std::uint64_t(dim) * sizeof(Stored);
    if (dim == 0 || f.bytes % width != 0) throw FormatError(path + ": not whole rows of " + std::to_string(dim) + " values (another kind of file, or cut short)");
    return read_rows<T, Stored>(f, 0, 4, dim, f.bytes / width, limit, first);
}

template <class T>
void write_vecs(const char* what, const std::string& path, std::span<const T> values, std::size_t dim) {
    if (dim == 0 || values.size() % dim != 0 || dim > std::size_t(std::numeric_limits<std::int32_t>::max())) throw std::invalid_argument(std::string(what) + ": whole rows of dim values, at least 1");
    format::save_to_file(path, [&](std::ostream& out) {
        std::vector<unsigned char> row(4 + dim * sizeof(T));
        persist::to_little_endian(static_cast<std::uint32_t>(dim), row.data());
        for (std::size_t r = 0; r < values.size(); r += dim) {
            for (std::size_t i = 0; i < dim; ++i) persist::to_little_endian(values[r + i], row.data() + 4 + i * sizeof(T));
            out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
        }
    });
}

std::string extension(const std::string& path) {
    std::string e = std::filesystem::path(path).extension().string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return e;
}

}  // namespace

VectorRows<float> read_fvecs(const std::string& path, std::size_t limit, std::size_t first) { return read_vecs<float, float>(path, limit, first); }
VectorRows<std::int32_t> read_ivecs(const std::string& path, std::size_t limit, std::size_t first) { return read_vecs<std::int32_t, std::int32_t>(path, limit, first); }
VectorRows<float> read_bvecs(const std::string& path, std::size_t limit, std::size_t first) { return read_vecs<float, std::uint8_t>(path, limit, first); }

VectorRows<float> read_fbin(const std::string& path, std::size_t limit, std::size_t first) {
    Input f(path);
    unsigned char head[8];
    if (f.bytes < 8) throw FormatError(path + ": shorter than its header");
    f.read(0, head, 8);
    const std::uint64_t n = persist::from_little_endian<std::uint32_t>(head), dim = persist::from_little_endian<std::uint32_t>(head + 4);
    // (n * dim stays below 2^64; times 4 it might not)
    if ((f.bytes - 8) % 4 != 0 || (f.bytes - 8) / 4 != n * dim || (n != 0 && dim == 0)) throw FormatError(path + ": its size does not match its header (another kind of file, or cut short)");
    if (n == 0) return {static_cast<std::size_t>(dim), {}};
    return read_rows<float, float>(f, 8, 0, static_cast<std::size_t>(dim), n, limit, first);
}

bool is_vector_file(const std::string& path) {
    const std::string e = extension(path);
    return e == ".fvecs" || e == ".bvecs" || e == ".ivecs" || e == ".fbin";
}

VectorRows<float> read_vector_file(const std::string& path, std::size_t limit, std::size_t first) {
    const std::string e = extension(path);
    if (e == ".fvecs") return read_fvecs(path, limit, first);
    if (e == ".bvecs") return read_bvecs(path, limit, first);
    if (e == ".ivecs") return read_vecs<float, std::int32_t>(path, limit, first);
    if (e == ".fbin") return read_fbin(path, limit, first);
    throw std::invalid_argument(path + ": not an .fvecs, .bvecs, .ivecs or .fbin file");
}

void write_fvecs(const std::string& path, std::span<const float> values, std::size_t dim) { write_vecs("write_fvecs", path, values, dim); }
void write_ivecs(const std::string& path, std::span<const std::int32_t> values, std::size_t dim) { write_vecs("write_ivecs", path, values, dim); }

}  // namespace vecdb
