/**
 * @file buffer.h
 * @brief An array that owns its values, or reads them where they already are (a file mapped into memory).
 */
#pragma once
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vecdb {

/**
 * @brief A std::vector that can instead refer to values stored elsewhere.
 *
 * Indexes keep their per-slot arrays in it. Normally it is a vector, with the vector's
 * guarantees. An index opened with open_mmap() has them refer to the mapped file: reading is
 * the same (the pointer is held either way, so there is nothing to decide per access), and
 * own() copies the values into memory. Changing a referring Buffer is a bug: index
 * operations are refused before they get here (IndexLock::set_read_only).
 */
template <class T>
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& o) noexcept { swap(o); }
    Buffer& operator=(Buffer&& o) noexcept {
        Buffer taken(std::move(o));
        swap(taken);
        return *this;
    }
    Buffer& operator=(std::vector<T>&& v) noexcept {
        own_ = std::move(v);
        sync();
        return *this;
    }

    /// Refers to `values`, which must stay valid and unchanged for as long as this does.
    void refer(std::span<const T> values) noexcept {
        std::vector<T>().swap(own_);
        data_ = const_cast<T*>(values.data());  // never written through: see the class comment
        size_ = values.size();
    }
    /// Copies the values referred to into memory of its own. May throw; then nothing changed.
    void own() { *this = std::vector<T>(begin(), end()); }

    // Reading
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }
    const T& at(std::size_t i) const {
        if (i >= size_) throw std::out_of_range("Buffer: position out of range");
        return data_[i];
    }
    const T& back() const noexcept { return data_[size_ - 1]; }
    const T* begin() const noexcept { return data_; }
    const T* end() const noexcept { return data_ + size_; }

    // Changing (owned values only)
    T* data() noexcept { return data_; }
    T& operator[](std::size_t i) noexcept { return data_[i]; }
    T& at(std::size_t i) { return const_cast<T&>(std::as_const(*this).at(i)); }
    T* begin() noexcept { return data_; }
    T* end() noexcept { return data_ + size_; }
    std::size_t capacity() const noexcept { return own_.capacity(); }
    void reserve(std::size_t n) { own_.reserve(n), sync(); }
    void resize(std::size_t n) { own_.resize(n), sync(); }
    void assign(std::size_t n, const T& value) { own_.assign(n, value), sync(); }
    void push_back(const T& value) { own_.push_back(value), sync(); }
    void pop_back() noexcept { own_.pop_back(), sync(); }

private:
    void sync() noexcept {
        data_ = own_.data();
        size_ = own_.size();
    }
    void swap(Buffer& o) noexcept {
        own_.swap(o.own_);  // keeps the values where they are
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
    }

    std::vector<T> own_;
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace vecdb
