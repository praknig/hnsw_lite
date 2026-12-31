/**
 * @file test_main.cpp
 * @brief Every test scenario for hnsw-lite in one program, with a built-in runner.
 *
 * Contains all scenarios from the per-layer test files plus many more edge
 * cases, negative scenarios, stress and end-to-end tests. Each test has a
 * group and a name, and can be run on its own.
 *
 * Usage:
 *   test_comprehensive                      run every test
 *   test_comprehensive --list               list all tests
 *   test_comprehensive --group hnsw         run one group (repeatable)
 *   test_comprehensive recall               run tests whose "group.name" contains "recall"
 *   test_comprehensive flat.k_zero          run a single test
 *   test_comprehensive --exclude e2e        skip matching tests (repeatable)
 *   test_comprehensive --fail-fast          stop at the first failing test
 *   test_comprehensive --help               show this help
 *
 * Groups: layer1, layer2, helpers, flat, hnsw, robustness, deletion, concurrency,
 *         metadata, filter, planner, payload, batch, range, search_e2e, update, hardening, persistence, add_batch, bulk, records, control, codec, sq8, matryoshka, lean, review, codes_only, binary, pq, ivf, edges, vamana, disk, health, upkeep, rebuild, wal, durable, sparse, collection, maintenance, presets, acorn, reorder, scoring, features, half, facets, stress, e2e, metrics, mapped, layout, small_codes, tuning, multivector, named, tenants, observe, json, c_api, vector_files, matrix, models, corners, server
 *
 * How it works:
 *  - TEST(group, name) defines a test and registers it before main() runs.
 *  - CHECK(cond) records a failure and continues; REQUIRE(cond) records a
 *    failure and stops the current test. Both work from any thread.
 *  - CHECK_THROWS_AS(Type, statement) checks that the statement throws
 *    exactly that exception type (or a type derived from it).
 *  - SKIP(reason) ends a test early as skipped (for example, out-of-memory
 *    tests under AddressSanitizer, which installs its own allocator).
 *  - Out-of-memory tests replace the global allocator with one that can be
 *    told to fail the Nth allocation, then try every N through an operation.
 *  - Each test reports PASS or FAIL with its time; a summary lists failures.
 *  - The exit code is 0 only if every selected test passed.
 */
#include "helpers.h"

#if HNSW_ALLOC_HOOK
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

static void* hook_alloc(std::size_t n) {
    alloc_hook::maybe_fail();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

static void* hook_alloc_aligned(std::size_t n, std::size_t align) {
    alloc_hook::maybe_fail();
    if (n == 0) n = 1;
#ifdef _WIN32
    void* p = _aligned_malloc(n, align);
#else
    void* p = std::aligned_alloc(align, (n + align - 1) / align * align);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

static void hook_free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// GCC 11+ (-Wmismatched-new-delete) pairs the library's nothrow new, inlined into std::stable_sort's
// temporary buffer, with the free() below. At run time that new forwards to the replacement
// operator new (malloc), so the pairing is consistent, as the standard allows for replacements.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void* operator new(std::size_t n) { return hook_alloc(n); }
void* operator new[](std::size_t n) { return hook_alloc(n); }
void* operator new(std::size_t n, std::align_val_t a) { return hook_alloc_aligned(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return hook_alloc_aligned(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { hook_free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { hook_free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { hook_free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { hook_free_aligned(p); }
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
#pragma GCC diagnostic pop
#endif
#endif

// ===========================================================================
// Runner
// ===========================================================================

namespace {

void print_usage() {
    std::printf(
        "Usage: test_comprehensive [options] [patterns...]\n"
        "\n"
        "  (no arguments)      run every test\n"
        "  patterns            run tests whose \"group.name\" contains any pattern\n"
        "  --group <name>      run only this group (repeatable)\n"
        "  --exclude <text>    skip tests whose \"group.name\" contains text (repeatable)\n"
        "  --shard K/N         run every N-th selected test, from the K-th (CTest splits heavy groups)\n"
        "  --list              list the selected tests without running them\n"
        "  --fail-fast         stop after the first failing test\n"
        "  --write-golden      rewrite the saved-format golden files (format changes only)\n"
        "  --help              show this help\n"
        "\n"
        "Groups: layer1, layer2, helpers, flat, hnsw, robustness, deletion, concurrency,\n"
        "        metadata, filter, planner, payload, batch, range, search_e2e, update, hardening, persistence, add_batch, bulk, records, control, codec, sq8, matryoshka, lean, review, codes_only, binary, pq, ivf, edges, vamana, disk, health, upkeep, rebuild, wal, durable, sparse, collection, maintenance, presets, acorn, reorder, scoring, features, half, facets, stress, e2e, metrics, mapped, layout, small_codes, tuning, multivector, named, tenants, observe, json, c_api, vector_files, matrix, models, corners, server\n"
        "Examples:\n"
        "  test_comprehensive --group hnsw\n"
        "  test_comprehensive recall\n"
        "  test_comprehensive flat.k_zero\n"
        "  test_comprehensive --exclude e2e --exclude concurrency\n");
}

bool contains_text(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> patterns, groups, excludes;
    bool list_only = false, fail_fast = false;
    std::size_t shard = 0, shards = 1;  // --shard K/N: every N-th selected test, from the K-th (1-based)

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--list") {
            list_only = true;
        } else if (arg == "--fail-fast") {
            fail_fast = true;
        } else if (arg == "--write-golden") {
            // Rewrites golden files in tests/data. Only for a deliberate format
            // change: the files guard compatibility.
            // Writes the current format version's files; older versions' files are
            // frozen and must never be rewritten.
            golden_hnsw()->save(golden_path("golden_hnsw_v3.bin"));
            golden_flat()->save(golden_path("golden_flat_v3.bin"));
            golden_sq8()->save(golden_path("golden_hnsw_sq8_v3.bin"));
            golden_binary()->save(golden_path("golden_hnsw_binary_v3.bin"));
            golden_pq()->save(golden_path("golden_hnsw_pq_v3.bin"));
            golden_ivf()->save(golden_path("golden_flat_ivf_v3.bin"));
            std::printf("wrote golden files to %s\n", HNSW_TEST_DATA_DIR);
            return 0;
        } else if (arg == "--shard") {
            unsigned k = 0, n = 0;
            if (i + 1 >= argc || std::sscanf(argv[i + 1], "%u/%u", &k, &n) != 2 || n == 0 || k == 0 || k > n) {
                std::printf("--shard needs K/N with 1 <= K <= N, for example 2/4\n\n");
                print_usage();
                return 2;
            }
            ++i;
            shard = k - 1;
            shards = n;
        } else if (arg == "--group" || arg == "--exclude") {
            if (i + 1 >= argc) {
                std::printf("Missing value after %s\n\n", arg.c_str());
                print_usage();
                return 2;
            }
            (arg == "--group" ? groups : excludes).push_back(argv[++i]);
        } else if (!arg.empty() && arg[0] == '-') {
            std::printf("Unknown option: %s\n\n", arg.c_str());
            print_usage();
            return 2;
        } else {
            patterns.push_back(arg);
        }
    }

    // Exclusions from the environment too (space- or comma-separated), for runs
    // through CTest, which cannot pass arguments: CI's sanitizer job uses it.
    {
        std::string env;
#ifdef _MSC_VER
        char* value = nullptr;
        std::size_t length = 0;
        if (_dupenv_s(&value, &length, "HNSW_LITE_TEST_EXCLUDE") == 0 && value) {
            env = value;
            std::free(value);
        }
#else
        if (const char* value = std::getenv("HNSW_LITE_TEST_EXCLUDE")) env = value;
#endif
        std::string word;
        for (const char ch : env + " ") {
            if (ch == ' ' || ch == ',') {
                if (!word.empty()) excludes.push_back(word);
                word.clear();
            } else {
                word += ch;
            }
        }
    }

    // Select tests.
    std::vector<const TestCase*> selected;
    for (const TestCase& t : registry()) {
        const std::string full = t.full_name();
        if (!groups.empty() && std::find(groups.begin(), groups.end(), t.group) == groups.end()) continue;
        if (!patterns.empty() && std::none_of(patterns.begin(), patterns.end(),
                                              [&](const std::string& p) { return contains_text(full, p); }))
            continue;
        if (std::any_of(excludes.begin(), excludes.end(),
                        [&](const std::string& e) { return contains_text(full, e); }))
            continue;
        selected.push_back(&t);
    }
    if (shards > 1) {  // round-robin, so a group's heavy tests spread over its shards
        std::vector<const TestCase*> mine;
        for (std::size_t i = shard; i < selected.size(); i += shards) mine.push_back(selected[i]);
        selected.swap(mine);
    }

    if (list_only) {
        for (const TestCase* t : selected) std::printf("%s\n", t->full_name().c_str());
        std::printf("%zu of %zu tests\n", selected.size(), registry().size());
        return 0;
    }
    if (selected.empty()) {
        std::printf("No tests match. Use --list to see all test names.\n");
        return 1;
    }

    std::printf("hnsw-lite comprehensive tests | kernel: %s | %zu of %zu tests selected\n\n",
                isa_name(active_isa()), selected.size(), registry().size());

    using Clock = std::chrono::steady_clock;
    const auto run_start = Clock::now();
    std::vector<std::string> failed;
    std::string current_group;
    std::size_t run = 0, skipped = 0;

    for (const TestCase* t : selected) {
        ++run;
        if (t->group != current_group) {
            current_group = t->group;
            std::printf("[%s]\n", current_group.c_str());
        }
        std::fflush(stdout);  // into a file or pipe too: if this test hangs, the log shows how far the run got
        g_failures = 0;
        alloc_hook::disarm();
        std::string error, skip_reason;
        bool was_skipped = false;
        const auto start = Clock::now();
        try {
            t->fn();
        } catch (const RequireFailed&) {
            // already reported
        } catch (const TestSkipped& s) {
            was_skipped = true;
            skip_reason = s.reason;
        } catch (const std::exception& e) {
            error = std::string("unexpected exception: ") + e.what();
        } catch (...) {
            error = "unexpected non-standard exception";
        }
        alloc_hook::disarm();  // a test that exits early must not leave the hook armed
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const bool ok = g_failures == 0 && error.empty();
        if (was_skipped && ok) {
            ++skipped;
            std::printf("  SKIP  %-45s %8.1f ms  (%s)\n", t->name.c_str(), ms, skip_reason.c_str());
            continue;
        }
        std::printf("  %s  %-45s %8.1f ms\n", ok ? "PASS" : "FAIL", t->name.c_str(), ms);
        if (!error.empty()) std::printf("        %s\n", error.c_str());
        if (!ok) {
            failed.push_back(t->full_name());
            if (fail_fast) break;
        }
    }

    const double total = std::chrono::duration<double>(Clock::now() - run_start).count();
    std::printf("\n%zu passed, %zu failed, %zu skipped, %zu not run, %ld checks, %.2f s\n",
                run - failed.size() - skipped, failed.size(), skipped, selected.size() - run,
                g_checks.load(), total);
    if (!failed.empty()) {
        std::printf("Failed tests:\n");
        for (const auto& name : failed) std::printf("  %s\n", name.c_str());
        return 1;
    }
    std::printf("All selected tests passed.\n");
    return 0;
}
