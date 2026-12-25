/**
 * @file original_store.h
 * @brief The vectors as given, kept by indexes that store a changed copy of them.
 */
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "codec.h"
#include "half.h"
#include "vector_store.h"

namespace vecdb {

/**
 * @brief Slot by slot, the vectors as given: exactly (float32) or as float16
 *        (QuantizationParams::originals), which takes half the memory.
 *
 * float16 rows are kept packed, two values per float, in an ordinary VectorStore: the bits
 * are only ever copied, never computed with. A value float16 cannot hold is refused by
 * check(), which callers run before they change anything, so adding cannot fail on one.
 */
class OriginalStore {
public:
    OriginalStore(std::size_t dim, OriginalsKind kind)
        : dim_(dim), half_(kind == OriginalsKind::F16), rows_(half_ ? (checked_dim(dim) + 1) / 2 : dim), packed_(half_ ? rows_.dim() : 0) {}

    /// Whether rows are kept bit for bit (float32).
    bool exact() const { return !half_; }
    std::size_t dim() const { return dim_; }
    std::size_t size() const { return rows_.size(); }

    /// Throws std::invalid_argument if a value cannot be kept: beyond float16's range.
    void check(std::span<const float> v) const {
        if (!half_) return;
        for (const float x : v)
            if (!(std::fabs(x) <= kF16Max))
                throw std::invalid_argument("vector holds a value float16 originals cannot store (above 65504): keep OriginalsKind::Exact");
    }

    /// Appends / replaces a row. add() is all-or-nothing; overwrite() does not allocate.
    void add(std::span<const float> v) { (void)rows_.add(row_of(v)); }
    void overwrite(NodeId slot, std::span<const float> v) { rows_.overwrite(slot, row_of(v)); }
    void undo_last_add() noexcept { rows_.undo_last_add(); }
    void pop_back() noexcept { rows_.pop_back(); }
    void move_row(NodeId from, NodeId to) { rows_.move_row(from, to); }

    /// The row as floats. With exact(), view() gives it without a copy.
    std::vector<float> read(NodeId slot) const {
        const auto row = rows_.get(slot);
        if (!half_) return std::vector<float>(row.begin(), row.end());
        std::vector<float> out(dim_);
        for (std::size_t j = 0; j < dim_; ++j) out[j] = half_value(std::bit_cast<std::uint32_t>(row[j / 2]), j);
        return out;
    }
    std::span<const float> view(NodeId slot) const { return rows_.get(slot); }

    /// The rows as stored (packed for float16), for saving them as they are; and referring to
    /// such rows in a mapped file instead (see VectorStore::refer).
    const VectorStore& rows() const { return rows_; }
    void refer(const std::byte* rows, std::size_t count) { rows_.refer(rows, count); }
    void own() { rows_.own(); }

    /// For files: a row is row_values() values of 4 bytes, view()'s bits. `out` (dim()
    /// floats) receives them as floats, ready for add(). False: a value that is not finite,
    /// or something beside the last one, which this class never writes.
    std::size_t row_values() const { return rows_.dim(); }
    bool from_file(std::span<const std::uint32_t> row, std::span<float> out) const {
        bool good = !half_ || dim_ % 2 == 0 || row[dim_ / 2] >> 16 == 0;
        for (std::size_t j = 0; j < dim_; ++j) {
            out[j] = half_ ? half_value(row[j / 2], j) : std::bit_cast<float>(row[j]);
            good = good && std::isfinite(out[j]);
        }
        return good;
    }

private:
    static float half_value(std::uint32_t two, std::size_t j) noexcept { return f16_to_float(static_cast<std::uint16_t>(j % 2 == 0 ? two : two >> 16)); }

    std::span<const float> row_of(std::span<const float> v) {
        if (v.size() != dim_) throw std::invalid_argument("original has wrong dimension");
        if (!half_) return v;
        for (std::size_t j = 0; j < packed_.size(); ++j) {
            const std::uint32_t low = float_to_f16(v[2 * j]), high = 2 * j + 1 < dim_ ? float_to_f16(v[2 * j + 1]) : 0u;
            packed_[j] = std::bit_cast<float>(low | high << 16);
        }
        return packed_;
    }

    std::size_t dim_;
    bool half_;
    VectorStore rows_;
    std::vector<float> packed_;  // one row being packed: writers only, so overwrite() never allocates
};

}  // namespace vecdb
