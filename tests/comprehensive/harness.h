/**
 * @file harness.h
 * @brief The test runner's macros (TEST, CHECK, ...), shared by every file of
 *        test_comprehensive, and the switch that makes allocations fail.
 *
 * test_main.cpp holds main() and the replaced operator new; each group's tests are in
 * test_<group>.cpp, and helpers used by more than one group in helpers.h.
 */
#pragma once
#include "health.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#ifndef _WIN32
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <sys/prctl.h>
#include <malloc.h>  // mallopt, malloc_trim (l09)
#endif
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <condition_variable>
#include <streambuf>
#include <sstream>
#include <iterator>
#include <functional>
#include <fstream>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "text_analysis.h"
#include "inspect.h"
#include "facets.h"
#include "half.h"
#include "scoring.h"
#include "arena.h"
#include "flat_index.h"
#include "hnsw_index.h"
#include "storage.h"
#include "serialize.h"
#include "disk_index.h"
#include "kmeans.h"
#include "vamana.h"
#include "collection.h"
#include "sparse.h"
#include "wal.h"
#include "wal_ops.h"
#include "codec.h"
#include "thread_pool.h"

using namespace vecdb;

// ===========================================================================
// Allocation-failure injection (for the out-of-memory tests)
// ===========================================================================
//
// This program replaces the global operator new/delete. Normally they behave
// like the standard ones. After alloc_hook::fail_after(n), the allocation that
// comes after n more successful ones throws std::bad_alloc, exactly once.
// Sanitizers install their own allocator, so the hook is disabled under them.
// Define HNSW_TEST_NO_ALLOC_HOOK to disable it manually.

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || defined(HNSW_TEST_NO_ALLOC_HOOK)
#define HNSW_ALLOC_HOOK 0
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define HNSW_ALLOC_HOOK 0
#endif
#endif
#ifndef HNSW_ALLOC_HOOK
#define HNSW_ALLOC_HOOK 1
#endif

namespace alloc_hook {

inline std::atomic<long> countdown{-1};  ///< -1: never fail; n >= 0: fail after n more allocations
inline std::atomic<bool> fired{false};   ///< set when an injected failure was thrown

/// Arms the hook: the allocation after `n` more successful ones will fail.
inline void fail_after(long n) {
    fired = false;
    countdown = n;
}

/// Disarms the hook.
inline void disarm() { countdown = -1; }

/// Called by every allocation; throws std::bad_alloc when the countdown hits 0.
inline void maybe_fail() {
    const long c = countdown.load(std::memory_order_relaxed);
    if (c < 0) return;
    if (c == 0) {
        countdown = -1;  // fail exactly once, so cleanup code can still allocate
        fired = true;
        throw std::bad_alloc();
    }
    countdown = c - 1;
}

}  // namespace alloc_hook

// ===========================================================================
// Test runner
// ===========================================================================

/// One registered test.
struct TestCase {
    std::string group;
    std::string name;
    void (*fn)();
    std::string full_name() const { return group + "." + name; }
};

/// All registered tests: file by file in link order, and in order within each file.
inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

/// Adds a test to the registry. Called by TEST() before main() runs.
inline bool register_test(const char* group, const char* name, void (*fn)()) {
    registry().push_back({group, name, fn});
    return true;
}

inline std::atomic<long> g_checks{0};   ///< checks executed in the whole run
inline std::atomic<int> g_failures{0};  ///< failed checks in the current test

/// Thrown by REQUIRE to stop the current test.
struct RequireFailed {};

/// Thrown by SKIP to end the current test as skipped.
struct TestSkipped {
    std::string reason;
};

/// Records one check result; prints the first few failures of a test.
inline void report(bool ok, const char* file, int line, const char* expr) {
    ++g_checks;
    if (ok) return;
    const int n = ++g_failures;
    const std::string path = file;  // its name alone
    if (n <= 5) std::printf("        FAILED %s line %d: %s\n", path.substr(path.find_last_of("/\\") + 1).c_str(), line, expr);
    if (n == 6) std::printf("        (more failures in this test not shown)\n");
}

/// Defines and registers a test function.
#define TEST(group, name)                                                    \
    static void test_##group##_##name();                                     \
    [[maybe_unused]] static const bool registered_##group##_##name =         \
        register_test(#group, #name, &test_##group##_##name);                \
    static void test_##group##_##name()

/// Ends the current test as skipped, with a reason.
#define SKIP(reason) throw TestSkipped{reason}

/// Records a failure if `cond` is false and continues the test.
#define CHECK(cond) report(static_cast<bool>(cond), __FILE__, __LINE__, #cond)

/// Records a failure if `cond` is false and stops the test.
#define REQUIRE(cond)                                                        \
    do {                                                                     \
        const bool ok_ = static_cast<bool>(cond);                            \
        report(ok_, __FILE__, __LINE__, #cond);                                        \
        if (!ok_) throw RequireFailed{};                                     \
    } while (0)

/// Checks that the statement throws exception type E (or a derived type).
#define CHECK_THROWS_AS(E, ...)                                              \
    do {                                                                     \
        bool ok_ = false;                                                    \
        try {                                                                \
            __VA_ARGS__;                                                     \
        } catch (const E&) {                                                 \
            ok_ = true;                                                      \
        } catch (...) {                                                      \
        }                                                                    \
        report(ok_, __FILE__, __LINE__, "throws " #E ": " #__VA_ARGS__);               \
    } while (0)

/// Checks that the statement does not throw.
#define CHECK_NOTHROW(...)                                                   \
    do {                                                                     \
        bool ok_ = true;                                                     \
        try {                                                                \
            __VA_ARGS__;                                                     \
        } catch (...) {                                                      \
            ok_ = false;                                                     \
        }                                                                    \
        report(ok_, __FILE__, __LINE__, "no throw: " #__VA_ARGS__);                    \
    } while (0)
