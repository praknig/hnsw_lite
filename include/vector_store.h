#pragma once
#include <algorithm>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "aligned_block.h"

namespace vecdb {

/**
 * @brief Stores all vectors in 64-byte-aligned, zero-padded rows.
 *
 * Layout:
 *  - Each vector gets the next number (0, 1, 2, ...).
 *  - Each row holds `dim` values followed by zeros, up to `stride` values,
 *    where stride = dim rounded up to a multiple of 16. Every row therefore
 *    starts on a 64-byte boundary. The padding is always zero.
 *  - Rows live in fixed-size blocks of 2^shelf_bits rows. Blocks are added
 *    when needed and never moved, so returned spans stay valid.
 *  - By default a block holds up to 65,536 rows but at most 8 MiB, so a small
 *    index of long vectors does not allocate hundreds of megabytes up front.
 *
 * Finding vector N (arithmetic only):
 *  - block = N >> shelf_bits, row = N & mask
 *  - address = block start + row * stride
 *
 * Rules:
 *  - add() only accepts vectors of exactly `dim` values.
 *  - get() returns a read-only std::span of `dim` values; get_padded() includes the padding.
 *  - Not thread-safe.
 */
class VectorStore {
public:
    /// Pass as shelf_bits to choose the block size automatically.
    static constexpr unsigned kAutoShelfBits = ~0u;

    /// Creates a store for vectors of `dim` floats. `shelf_bits` sets the rows
    /// per block (2^shelf_bits); by default it is chosen from the vector size.
    /// `tail_bytes` after each row (rounded up to 64) are left for someone else to use: see tail().
    explicit VectorStore(std::size_t dim, unsigned shelf_bits = kAutoShelfBits, std::size_t tail_bytes = 0)
        : dim_(checked_dim(dim)), stride_(round_up(checked_dim(dim), kFloatsPerLine)),
          pitch_(stride_ + round_up(tail_bytes, kAlign) / sizeof(float)),
          shelf_bits_(shelf_bits == kAutoShelfBits ? auto_shelf_bits(pitch_) : shelf_bits),
          mask_((std::size_t{1} << shelf_bits_) - 1) {}  // checked before the stride is computed

    /// Rows per block: up to 65,536, but at most 8 MiB per block.
    static unsigned auto_shelf_bits(std::size_t stride) {
        unsigned bits = 16;
        while (bits > 0 && (std::size_t{1} << bits) * stride * sizeof(float) > (std::size_t{8} << 20)) --bits;
        return bits;
    }

    // Copies a vector in and returns its number (0, 1, 2, ...).
    // All-or-nothing: if it throws, nothing changed.
    NodeId add(std::span<const float> v) {
        if (v.size() != dim_) throw std::invalid_argument("vector has wrong dimension");
        if (count_ >= kEmpty) throw std::length_error("too many vectors");  // GCOVR_EXCL_BR_LINE: needs 4 billion vectors
        if (!values_) return static_cast<NodeId>(count_++);  // slots only: counted, not stored
        if ((count_ >> shelf_bits_) >= shelves_.size())  // row lies past the last shelf: untouched until rows are written
            shelves_.emplace_back((mask_ + 1) * pitch_ * sizeof(float), AlignedBlock::Lazy{});
        shelves_[count_ >> shelf_bits_].commit(((count_ & mask_) + 1) * pitch_bytes());
        float* r = row(count_);
        std::copy(v.begin(), v.end(), r);
        std::fill(r + dim_, r + stride_, 0.0f);  // the padding the SIMD kernels read: zero
        return static_cast<NodeId>(count_++);
    }

    // A read-only window onto vector `id` (no copy). Length = dim.
    // Throws std::logic_error once values were dropped (see drop_values).
    std::span<const float> get(NodeId id) const { return {row(check_values(id)), dim_}; }

    // Same, but including the zero padding. Length = stride.
    std::span<const float> get_padded(NodeId id) const { return {row(check_values(id)), stride_}; }

    /// The padded row of `id`, unchecked: for the hot loops of a search, whose ids
    /// come from the graph (always stored) and which decide once, before the loop,
    /// that values are stored (has_values()).
    const float* row_unchecked(NodeId id) const { return row(id); }

    /// Frees every stored value but keeps counting rows ("slots only"), so row
    /// numbers, removal and reuse work unchanged; for indexes that keep only
    /// codes. Afterwards add, overwrite and move_row still check their arguments
    /// but store nothing, and reading a value throws std::logic_error. Final.
    void drop_values() noexcept {
        std::vector<AlignedBlock>().swap(shelves_);  // frees the memory
        values_ = false;
    }
    bool has_values() const { return values_; }

    /// Refers to `count` rows stored one after another at `rows` (64-byte aligned, padding
    /// included), instead of holding any: a mapped file (index_format.h). The store must be
    /// empty, and is read only until own() copies the rows into memory of its own (which may
    /// throw, changing nothing).
    /// After drop_values() the rows are only counted.
    void refer(const std::byte* rows, std::size_t count) {
        if (!values_) {
            count_ = count;
            return;
        }
        const std::size_t shelf = (mask_ + 1) * row_bytes();
        std::vector<AlignedBlock> shelves;
        for (std::size_t at = 0; at < count * row_bytes(); at += shelf) shelves.emplace_back(rows + at, shelf, AlignedBlock::Borrowed{});
        shelves_.swap(shelves);
        count_ = count;
    }
    void own() {
        std::vector<AlignedBlock> shelves;
        shelves.reserve(shelves_.size());
        for (std::size_t s = 0; s < shelves_.size(); ++s) {
            const std::size_t used = std::min(mask_ + 1, count_ - (s << shelf_bits_)) * row_bytes();
            shelves.emplace_back((mask_ + 1) * row_bytes(), AlignedBlock::Lazy{});
            shelves.back().commit(used);
            std::memcpy(shelves.back().data(), shelves_[s].data(), used);
        }
        shelves_.swap(shelves);
    }
    /// The first byte after row `id` (its tail), and the distance from one row's to the next's:
    /// GraphStorage keeps a node's level-0 links there (HnswParams::colocate_links). A tail
    /// holds whatever was written there last; it does not move with the row.
    std::byte* tail(NodeId id) const { return reinterpret_cast<std::byte*>(row(id) + stride_); }
    std::size_t pitch_bytes() const { return pitch_ * sizeof(float); }
    unsigned shelf_bits() const { return shelf_bits_; }

    /// Bytes of one row, padding included.
    std::size_t row_bytes() const { return stride_ * sizeof(float); }

    std::size_t size() const { return count_; }

    /// Undoes the most recent add(). Used to roll back a failed insert. The row
    /// is simply reused by the next add(); its padding is still zero.
    void undo_last_add() noexcept { --count_; }

    /// Removes the last row (used by swap-with-last removal). Its memory is
    /// reused by the next add(), without allocating; its padding stays zero.
    void pop_back() noexcept { --count_; }

    /// Replaces the values of row `id` (slot reuse). Padding stays zero and the
    /// address does not change. Throws on a wrong dimension or unknown id,
    /// before changing anything.
    void overwrite(NodeId id, std::span<const float> v) {
        if (v.size() != dim_) throw std::invalid_argument("vector has wrong dimension");
        const std::size_t r = check(id);
        if (values_) std::copy(v.begin(), v.end(), row(r));
    }

    /// Copies row `from` over row `to`, padding included (used by swap-with-last
    /// removal). Throws std::out_of_range for an unknown row, before changing anything.
    void move_row(NodeId from, NodeId to) {
        const std::size_t f = check(from), t = check(to);
        if (values_) std::copy_n(row(f), stride_, row(t));
    }
    std::size_t rows_per_shelf() const { return mask_ + 1; }
    std::size_t dim() const { return dim_; }
    std::size_t stride() const { return stride_; }

private:
    // Address math is done in size_t (64-bit) to avoid overflow.
    float* row(std::size_t id) const {
        auto* base = reinterpret_cast<float*>(shelves_[id >> shelf_bits_].data());
        return base + (id & mask_) * pitch_;
    }
    std::size_t check(NodeId id) const {
        if (id >= count_) throw std::out_of_range("unknown vector id");
        return id;
    }
    std::size_t check_values(NodeId id) const {
        if (!values_) throw std::logic_error("vector values are not stored (codes only)");
        return check(id);
    }

    bool values_ = true;  // false: slots only (see drop_values)
    std::size_t dim_, stride_, pitch_;  // values per row; with padding; from one row to the next
    unsigned shelf_bits_;
    std::size_t mask_;
    std::size_t count_ = 0;
    std::vector<AlignedBlock> shelves_;
};

}  // namespace vecdb