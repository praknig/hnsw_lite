/**
 * @file vector_files.h
 * @brief The files benchmark vectors come in: .fvecs, .bvecs and .ivecs (SIFT, GIST, Deep, ...;
 *        http://corpus-texmex.irisa.fr) and .fbin (DiskANN, big-ANN). Little-endian on every
 *        system.
 *
 * In the first three every row has its length before its values: floats, bytes, or 32-bit
 * integers (the row numbers of each query's true neighbors, usually). An .fbin file says
 * once how many rows of what length it has.
 *
 * Reading checks everything against the file's size before allocating, and throws
 * FormatError for a damaged or foreign file and std::runtime_error if it cannot be read.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vecdb {

/// Rows of the same length, one after another.
template <class T>
struct VectorRows {
    std::size_t dim = 0;    ///< values per row (0 in an empty file of a kind that does not say)
    std::vector<T> values;  ///< size() * dim of them

    std::size_t size() const { return dim == 0 ? 0 : values.size() / dim; }
    std::span<const T> operator[](std::size_t row) const { return std::span<const T>(values).subspan(row * dim, dim); }
};

/// The rows from `first` on, at most `limit` of them (0: all).
VectorRows<float> read_fvecs(const std::string& path, std::size_t limit = 0, std::size_t first = 0);
VectorRows<std::int32_t> read_ivecs(const std::string& path, std::size_t limit = 0, std::size_t first = 0);
VectorRows<float> read_bvecs(const std::string& path, std::size_t limit = 0, std::size_t first = 0);  ///< bytes 0 to 255, as floats
VectorRows<float> read_fbin(const std::string& path, std::size_t limit = 0, std::size_t first = 0);
/// By the file's extension: any of the four (.ivecs as floats: exact up to 2^24).
VectorRows<float> read_vector_file(const std::string& path, std::size_t limit = 0, std::size_t first = 0);
/// Whether the extension is one of the four.
bool is_vector_file(const std::string& path);

/// Each replaces the file only once complete. Throws std::invalid_argument unless `values`
/// is whole rows of `dim` values. (write_vectors_file() in disk_index.h writes .fbin.)
void write_fvecs(const std::string& path, std::span<const float> values, std::size_t dim);
void write_ivecs(const std::string& path, std::span<const std::int32_t> values, std::size_t dim);

}  // namespace vecdb
