/**
 * @file files.h
 * @brief What every function that opens or replaces a file does first (internal).
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>

namespace vecdb {

/// `path`, unless it is empty or has a NUL character: the system would cut it there, and
/// read or write another file.
inline const std::string& checked_path(const std::string& path) {
    if (path.empty()) throw std::invalid_argument("the path is empty");
    if (path.find('\0') != std::string::npos) throw std::invalid_argument("the path has a NUL character");
    return path;
}

inline std::ifstream open_for_reading(const std::string& path) {
    std::ifstream file(checked_path(path), std::ios::binary);
    std::error_code ignored;
    if (!file || std::filesystem::is_directory(path, ignored)) throw std::runtime_error("cannot open " + path + " for reading");
    return file;
}

/// The file a save to `path` replaces: what a symbolic link points to, not the link. Refuses
/// what is there but no file: renaming over a device or a pipe would remove it.
inline std::string file_to_replace(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ignored;
    const std::string target = fs::is_symlink(checked_path(path), ignored) ? fs::weakly_canonical(path).string() : path;
    const fs::file_status there = fs::status(target, ignored);
    if (fs::exists(there) && !fs::is_regular_file(there)) throw std::runtime_error("cannot write " + path + ": it is not a file");
    return target;
}

/// A temporary file name next to `path`, unique to this save, so several saves
/// to the same path at once (from threads or processes) never write into one
/// temporary file: "<path>.tmp-<counter>-<mix>". The counter makes names unique
/// within this program; the mix of thread, time and a memory address separates
/// programs. A name too long to add to is left out: "<directory>/.tmp-...".
inline std::string temporary_path(const std::string& path) {
    static std::atomic<std::uint64_t> counter{0};
    const std::uint64_t n = counter.fetch_add(1);
    std::uint64_t mix = std::uint64_t(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    mix ^= std::uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) * 0x9E3779B97F4A7C15ull;
    mix ^= std::uint64_t(reinterpret_cast<std::uintptr_t>(&counter)) << 7;
    char suffix[48];
    std::snprintf(suffix, sizeof suffix, ".tmp-%llx-%016llx", static_cast<unsigned long long>(n),
                  static_cast<unsigned long long>(mix));
    const std::filesystem::path p(path);
    if (p.filename().string().size() > 200) return (p.parent_path() / suffix).string();
    return path + suffix;
}

/// Creates the temporary file `tmp`, which will replace `target`: whoever may not read the
/// old file may not read the new one either.
inline std::ofstream create_replacement(const std::string& tmp, [[maybe_unused]] const std::string& target) {
    std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("cannot open " + tmp + " for writing");
#if !defined(_WIN32)  // (there, files take their permissions from the directory)
    std::error_code ignored;
    const auto old = std::filesystem::status(target, ignored);
    if (std::filesystem::exists(old)) std::filesystem::permissions(tmp, old.permissions(), ignored);
#endif
    return file;
}

}  // namespace vecdb
