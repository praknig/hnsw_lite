/**
 * @file test_vector_files.cpp
 * @brief Tests of the group "vector_files": .fvecs, .bvecs, .ivecs and .fbin
 *        (run: test_comprehensive --group vector_files).
 */
#include "disk_index.h"
#include "helpers.h"
#include "vector_files.h"

namespace {

struct Dir {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("hnsw_vecs_" + std::to_string(std::random_device{}()));
    Dir() { std::filesystem::create_directories(path); }
    ~Dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string operator/(const std::string& name) const { return (path / name).string(); }
};
void write(const std::string& path, const std::string& bytes) { std::ofstream(path, std::ios::binary) << bytes; }
std::string read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

}  // namespace

TEST(vector_files, vf01_bytes) {
    const Dir d;
    write_fvecs(d / "a.fvecs", std::vector<float>{1, -2, 0.5f, 0}, 2);
    CHECK(read(d / "a.fvecs") == std::string("\2\0\0\0\0\0\x80\x3f\0\0\0\xc0\2\0\0\0\0\0\0\x3f\0\0\0\0", 24));
    write_ivecs(d / "a.ivecs", std::vector<std::int32_t>{1, -2, 65536}, 1);
    CHECK(read(d / "a.ivecs") == std::string("\1\0\0\0\1\0\0\0\1\0\0\0\xfe\xff\xff\xff\1\0\0\0\0\0\1\0", 24));
    CHECK(read_ivecs(d / "a.ivecs").values == (std::vector<std::int32_t>{1, -2, 65536}) && read_vector_file(d / "a.ivecs").values == (std::vector<float>{1, -2, 65536}));
    write(d / "a.bvecs", std::string("\3\0\0\0\0\x7f\xff\3\0\0\0\1\2\3", 14));
    const auto b = read_bvecs(d / "a.bvecs");
    CHECK(b.dim == 3 && b.size() == 2 && b.values == (std::vector<float>{0, 127, 255, 1, 2, 3}) && b[1][0] == 1);
    write(d / "A.FVECS", read(d / "a.fvecs"));
    CHECK(read_vector_file(d / "A.FVECS").size() == 2 && is_vector_file("x/y.FBIN") && is_vector_file("a.bvecs") && !is_vector_file("a.idx") && !is_vector_file("fvecs"));
    CHECK_THROWS_AS(std::invalid_argument, read_vector_file(d / "a.txt"));
}

TEST(vector_files, vf02_large_and_parts) {
    const Dir d;
    std::mt19937 rng(8401);
    std::normal_distribution<float> g;
    const std::size_t n = 30000, dim = 100;  // 12 MB: several blocks
    std::vector<float> all(n * dim);
    for (float& x : all) x = g(rng);
    write_fvecs(d / "a.fvecs", all, dim);
    write_vectors_file(d / "a.fbin", all, dim);
    for (const std::string name : {"a.fvecs", "a.fbin"}) {
        CHECK(read_vector_file(d / name).values == all);
        for (const auto& [first, limit] : std::vector<std::pair<std::size_t, std::size_t>>{{0, 1}, {29999, 0}, {29999, 5}, {10480, 11000}, {30000, 0}, {SIZE_MAX, SIZE_MAX}, {7, SIZE_MAX}}) {
            const std::size_t from = std::min(first, n), to = from + std::min(limit ? limit : n, n - from);
            const auto part = read_vector_file(d / name, limit, first);
            CHECK(part.dim == dim && part.size() == to - from && std::equal(part.values.begin(), part.values.end(), all.begin() + std::ptrdiff_t(from * dim), all.begin() + std::ptrdiff_t(to * dim)));
        }
    }
}

TEST(vector_files, vf03_damaged_or_wrong) {
    const Dir d;
    write(d / "empty.fvecs", "");
    CHECK(read_fvecs(d / "empty.fvecs").size() == 0);
    CHECK_THROWS_AS(FormatError, read_fbin(d / "empty.fvecs"));
    CHECK_THROWS_AS(std::runtime_error, read_fvecs(d / "none.fvecs"));
    CHECK_THROWS_AS(std::runtime_error, read_fvecs(d.path.string()));
    write_fvecs(d / "good.fvecs", std::vector<float>(12, 1.0f), 4);
    const std::string good = read(d / "good.fvecs");
    for (std::size_t n = 1; n < good.size(); ++n) {
        write(d / "cut.fvecs", good.substr(0, n));
        if (n % 20 != 0) CHECK_THROWS_AS(FormatError, read_fvecs(d / "cut.fvecs"));
        else CHECK(read_fvecs(d / "cut.fvecs").size() == n / 20);
    }
    std::string bad = good;
    bad[20] = 5;  // the second row's length
    write(d / "bad.fvecs", bad);
    CHECK_THROWS_AS(FormatError, read_fvecs(d / "bad.fvecs"));
    CHECK(read_fvecs(d / "bad.fvecs", 1).size() == 1);
    for (const std::string& head : {std::string(4, '\0'), std::string("\xff\xff\xff\xff"), std::string("\xff\xff\xff\x7f")}) {  // lengths of 0, and beyond any memory
        write(d / "bad.fvecs", head + good.substr(4));
        CHECK_THROWS_AS(FormatError, read_fvecs(d / "bad.fvecs"));
        CHECK_THROWS_AS(FormatError, read_bvecs(d / "bad.fvecs"));
    }
    write(d / "bad.fbin", std::string(8, '\xff') + good);
    CHECK_THROWS_AS(FormatError, read_fbin(d / "bad.fbin"));
    write(d / "bad.fbin", std::string("\2\0\0\0\0\0\0\0", 8));
    CHECK_THROWS_AS(FormatError, read_fbin(d / "bad.fbin"));
    write(d / "bad.fbin", std::string("\1\0\0\0\1\0\0\0\0\0\0\0\0", 13));
    CHECK_THROWS_AS(FormatError, read_fbin(d / "bad.fbin"));
    write(d / "none.fbin", std::string("\0\0\0\0\7\0\0\0", 8));
    CHECK(read_fbin(d / "none.fbin").size() == 0 && read_fbin(d / "none.fbin").dim == 7);
    CHECK_THROWS_AS(std::invalid_argument, write_fvecs(d / "x", std::vector<float>(5), 2));
    CHECK_THROWS_AS(std::invalid_argument, write_fvecs(d / "x", std::vector<float>(5), 0));
    CHECK_THROWS_AS(std::runtime_error, write_ivecs(d / "no/such/x", std::vector<std::int32_t>(4), 2));
    CHECK(!std::filesystem::exists(d / "x"));
    write_fvecs(d / "none.fvecs", {}, 3);
    CHECK(read_fvecs(d / "none.fvecs").size() == 0);
}

TEST(vector_files, vf04_every_kind_by_its_name) {
    const Dir d;
    write(d / "a.bvecs", std::string("\2\0\0\0\7\xff\2\0\0\0\0\1", 12));
    const auto bytes = read_vector_file(d / "a.bvecs");
    CHECK(bytes.dim == 2 && bytes.values == (std::vector<float>{7, 255, 0, 1}) && read_vector_file(d / "a.bvecs", 1, 1).values == (std::vector<float>{0, 1}));
    write(d / "a.ivecs", std::string("\1\0\0\0\xff\xff\xff\xff", 8));
    CHECK(read_vector_file(d / "a.ivecs").values == std::vector<float>{-1});
    const std::vector<float> v = {1, 2, 3, 4};
    write_fvecs(d / "a.fvecs", v, 2);
    write_vectors_file(d / "a.fbin", v, 2);
    CHECK(read_vector_file(d / "a.fvecs").values == v && read_vector_file(d / "a.fbin").values == v);
    CHECK_THROWS_AS(std::invalid_argument, read_vector_file(d / "a.csv"));
    CHECK_THROWS_AS(std::runtime_error, read_vector_file(d / "none.fvecs"));
}
