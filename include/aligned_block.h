#pragma once
#include <algorithm>
#include <cstring>
#include <new>
#include <utility>

#include "common.h"

namespace vecdb {

#ifdef _WIN32
namespace detail {
std::byte* vm_reserve(std::size_t bytes) noexcept;
bool vm_commit(std::byte* base, std::size_t bytes) noexcept;
void vm_release(std::byte* base) noexcept;
}  // namespace detail
#endif

/**
 * @brief Owns one block of memory that starts on a 64-byte boundary.
 *
 * Responsibilities:
 *  - Requests `bytes` of memory (rounded up to a multiple of 64) from the system.
 *  - Fills every byte with `fill` (0 by default).
 *  - Frees the memory automatically in the destructor (RAII).
 *
 * Rules:
 *  - Not copyable: two copies would free the same memory twice.
 *  - Movable: ownership passes to the new object; the old one becomes empty.
 *  - The memory address never changes while the block is alive.
 *
 * Used by: VectorStore, GraphStorage and Arena. No other file calls new/delete.
 */
class AlignedBlock {
public:
    explicit AlignedBlock(std::size_t bytes, unsigned char fill = 0)
        : size_(round_up(bytes, kAlign)) {
        owned_ = static_cast<std::byte*>(::operator new(size_, std::align_val_t{kAlign}));
        data_ = owned_;
        std::memset(data_, fill, size_);
    }

    /// Left uninitialized: the caller writes each part before reading it. Large
    /// blocks come from the operating system as pages that become resident only
    /// when first written, so a block that is mostly unused costs little memory
    /// (a filled 8 MiB block cost 8 MiB at once, even for 100 vectors).
    struct Uninitialized {};
    AlignedBlock(std::size_t bytes, Uninitialized) : size_(round_up(bytes, kAlign)) {
        owned_ = static_cast<std::byte*>(::operator new(size_, std::align_val_t{kAlign}));
        data_ = owned_;
    }

    /// Like Uninitialized, but callers call commit(used_bytes) before writing past
    /// previously used bytes. On Windows, large blocks reserve virtual address space
    /// without committing the full size upfront against the OS commit limit.
    struct Lazy {};
    AlignedBlock(std::size_t bytes, Lazy) : size_(round_up(bytes, kAlign)) {
#ifdef _WIN32
        constexpr std::size_t kLazyThreshold = std::size_t{256} << 10;
        if (size_ >= kLazyThreshold) {
            reserved_ = detail::vm_reserve(size_);
            if (!reserved_) throw std::bad_alloc();
            data_ = reserved_;
            return;
        }
#endif
        owned_ = static_cast<std::byte*>(::operator new(size_, std::align_val_t{kAlign}));
        data_ = owned_;
    }

    /// Memory that belongs to someone else (a file mapped into memory), aligned to 64 bytes:
    /// read only, and not freed here.
    struct Borrowed {};
    AlignedBlock(const std::byte* data, std::size_t bytes, Borrowed) noexcept
        : data_(const_cast<std::byte*>(data)), size_(bytes) {}
    ~AlignedBlock() { release(); }

    // Copying is forbidden: two owners would both free the same memory.
    AlignedBlock(const AlignedBlock&) = delete;
    AlignedBlock& operator=(const AlignedBlock&) = delete;

    // Moving is allowed: ownership is handed over, the old object becomes empty.
    AlignedBlock(AlignedBlock&& o) noexcept
        : data_(std::exchange(o.data_, nullptr)),
          owned_(std::exchange(o.owned_, nullptr)),
#ifdef _WIN32
          reserved_(std::exchange(o.reserved_, nullptr)),
          committed_(std::exchange(o.committed_, 0)),
#endif
          size_(std::exchange(o.size_, 0)) {}
    AlignedBlock& operator=(AlignedBlock&& o) noexcept {
        if (this != &o) {
            release();
            data_ = std::exchange(o.data_, nullptr);
            owned_ = std::exchange(o.owned_, nullptr);
#ifdef _WIN32
            reserved_ = std::exchange(o.reserved_, nullptr);
            committed_ = std::exchange(o.committed_, 0);
#endif
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }

    void commit(std::size_t bytes) {
#ifdef _WIN32
        if (!reserved_ || bytes <= committed_) return;
        constexpr std::size_t kPage = 4096;
        const std::size_t cap = round_up(size_, kPage);
        const std::size_t target = std::min(std::max(committed_ ? committed_ * 2 : kPage, round_up(bytes, kPage)), cap);
        if (!detail::vm_commit(reserved_ + committed_, target - committed_)) throw std::bad_alloc();
        committed_ = target;
#else
        (void)bytes;
#endif
    }

    std::byte* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    void release() {
        if (owned_) ::operator delete(owned_, std::align_val_t{kAlign});
#ifdef _WIN32
        if (reserved_) detail::vm_release(reserved_);
#endif
    }
    std::byte* data_ = nullptr;
    std::byte* owned_ = nullptr;
#ifdef _WIN32
    std::byte* reserved_ = nullptr;
    std::size_t committed_ = 0;
#endif
    std::size_t size_ = 0;
};

}  // namespace vecdb