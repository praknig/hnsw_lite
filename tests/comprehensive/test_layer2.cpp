/**
 * @file test_layer2.cpp
 * @brief Tests of the group "layer2" (run: test_comprehensive --group layer2).
 */
#include "helpers.h"

namespace {

const Isa kIsas[] = {Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Neon, Isa::Avx512Vnni, Isa::Avx512Fp16, Isa::NeonDot, Isa::NeonFp16};

/// Double-precision reference distance, plus the size of the summed terms
/// (which sets the acceptable float rounding error).
double reference_distance(Metric m, const float* a, const float* b, std::size_t n,
                          double& magnitude) {
    double sum = 0.0;
    magnitude = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double term = (m == Metric::L2) ? (double(a[i]) - b[i]) * (double(a[i]) - b[i])
                                              : double(a[i]) * b[i];
        sum += term;
        magnitude += std::fabs(term);
    }
    if (m == Metric::InnerProduct) return -sum;
    if (m == Metric::Cosine) return 1.0 - sum;
    return sum;
}

}  // namespace

// ===========================================================================
// Layer 2: dispatch
// ===========================================================================

TEST(layer2, dispatch_scalar_always_supported) {
    CHECK(isa_supported(Isa::Scalar));
    for (Metric m : kMetrics) CHECK(get_distance(m, Isa::Scalar) != nullptr);
}

TEST(layer2, dispatch_active_is_stable_and_supported) {
    const Isa first = active_isa();
    CHECK(isa_supported(first));
    for (int i = 0; i < 10; ++i) CHECK(active_isa() == first);
}

TEST(layer2, dispatch_default_matches_active) {
    for (Metric m : kMetrics) CHECK(get_distance(m) == get_distance(m, active_isa()));
    for (Metric m : kMetrics) CHECK(get_distance(m) != nullptr);
}

TEST(layer2, dispatch_nullptr_iff_unsupported) {
    for (Isa isa : kIsas)
        for (Metric m : kMetrics) CHECK((get_distance(m, isa) != nullptr) == isa_supported(isa));
}

TEST(layer2, dispatch_never_neon_and_x86) {
    CHECK(!(isa_supported(Isa::Neon) && isa_supported(Isa::Avx2)));
    CHECK(!(isa_supported(Isa::Neon) && isa_supported(Isa::Avx512)));
}

TEST(layer2, dispatch_isa_names) {
    CHECK(std::strcmp(isa_name(Isa::Scalar), "scalar") == 0);
    CHECK(std::strcmp(isa_name(Isa::Avx2), "avx2") == 0);
    CHECK(std::strcmp(isa_name(Isa::Avx512), "avx512") == 0);
    CHECK(std::strcmp(isa_name(Isa::Neon), "neon") == 0);
    CHECK(std::strcmp(isa_name(Isa::Avx512Vnni), "avx512_vnni") == 0);
    CHECK(std::strcmp(isa_name(Isa::Avx512Fp16), "avx512_fp16") == 0);
    CHECK(std::strcmp(isa_name(Isa::NeonDot), "neon_dotprod") == 0);
    CHECK(std::strcmp(isa_name(Isa::NeonFp16), "neon_fp16") == 0);
}

TEST(layer2, dispatch_metrics_differ) {
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        CHECK(get_distance(Metric::L2, isa) != get_distance(Metric::InnerProduct, isa));
        CHECK(get_distance(Metric::L2, isa) != get_distance(Metric::Cosine, isa));
        CHECK(get_distance(Metric::InnerProduct, isa) != get_distance(Metric::Cosine, isa));
    }
}

// ===========================================================================
// Layer 2: kernels
// ===========================================================================

TEST(layer2, kernels_match_reference) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        for (std::size_t n : std::initializer_list<std::size_t>{16, 32, 48, 64, 80, 112, 128, 768, 1536}) {
            std::vector<float> a(n), b(n);
            for (std::size_t i = 0; i < n; ++i) a[i] = dist(rng), b[i] = dist(rng);
            for (Metric m : kMetrics) {
                double magnitude = 0.0;
                const double expected = reference_distance(m, a.data(), b.data(), n, magnitude);
                const float got = get_distance(m, isa)(a.data(), b.data(), n);
                CHECK(std::fabs(got - expected) <= 1e-5 * magnitude + 1e-6);
            }
        }
    }
}

TEST(layer2, kernels_known_values) {
    std::vector<float> a(16, 0.0f), b(16, 0.0f);
    a[0] = 1, a[1] = 2;  // [1, 2, 0, ...]
    b[0] = 4, b[1] = 6;  // [4, 6, 0, ...]
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        CHECK(get_distance(Metric::L2, isa)(a.data(), b.data(), 16) == 25.0f);
        CHECK(get_distance(Metric::InnerProduct, isa)(a.data(), b.data(), 16) == -16.0f);
        CHECK(get_distance(Metric::Cosine, isa)(a.data(), b.data(), 16) == -15.0f);  // 1 - 16
    }
}

TEST(layer2, kernels_identical_and_orthogonal) {
    std::vector<float> x(16, 0.0f), y(16, 0.0f);
    x[0] = 1;
    y[1] = 1;
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        CHECK(get_distance(Metric::L2, isa)(x.data(), x.data(), 16) == 0.0f);
        CHECK(get_distance(Metric::L2, isa)(x.data(), y.data(), 16) == 2.0f);
        CHECK(get_distance(Metric::Cosine, isa)(x.data(), x.data(), 16) == 0.0f);
        CHECK(get_distance(Metric::Cosine, isa)(x.data(), y.data(), 16) == 1.0f);
        CHECK(get_distance(Metric::InnerProduct, isa)(x.data(), y.data(), 16) == 0.0f);
    }
}

TEST(layer2, kernels_length_zero) {
    std::vector<float> z(16, 0.0f);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        CHECK(get_distance(Metric::L2, isa)(z.data(), z.data(), 0) == 0.0f);
        CHECK(get_distance(Metric::InnerProduct, isa)(z.data(), z.data(), 0) == 0.0f);
        CHECK(get_distance(Metric::Cosine, isa)(z.data(), z.data(), 0) == 1.0f);
    }
}

TEST(layer2, kernels_zero_vectors) {
    std::vector<float> z(64, 0.0f);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        CHECK(get_distance(Metric::L2, isa)(z.data(), z.data(), 64) == 0.0f);
        CHECK(get_distance(Metric::InnerProduct, isa)(z.data(), z.data(), 64) == 0.0f);
        CHECK(get_distance(Metric::Cosine, isa)(z.data(), z.data(), 64) == 1.0f);
    }
}

TEST(layer2, kernels_overflow_to_infinity) {
    std::vector<float> a(16, 0.0f), b(16, 0.0f);
    a[0] = 3e38f;
    b[0] = -3e38f;
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        CHECK(std::isinf(get_distance(Metric::L2, isa)(a.data(), b.data(), 16)));
    }
}

TEST(layer2, kernels_nan_and_inf_propagate) {
    std::vector<float> a(32, 0.5f), b(32, 0.5f);
    a[17] = kNaN;
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        for (Metric m : kMetrics) CHECK(std::isnan(get_distance(m, isa)(a.data(), b.data(), 32)));
    }
    a[17] = kInf;
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        CHECK(std::isinf(get_distance(Metric::L2, isa)(a.data(), b.data(), 32)));
    }
}

TEST(layer2, kernels_symmetric) {
    auto r = random_vectors(2, 4096, 11);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        for (std::size_t n : std::initializer_list<std::size_t>{16, 48, 80, 4096})
            for (Metric m : kMetrics) {
                auto fn = get_distance(m, isa);
                CHECK(fn(r[0].data(), r[1].data(), n) == fn(r[1].data(), r[0].data(), n));
            }
    }
}

TEST(layer2, kernels_l2_non_negative_and_self_zero) {
    auto r = random_vectors(20, 128, 12);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        auto l2 = get_distance(Metric::L2, isa);
        for (std::size_t i = 0; i + 1 < r.size(); ++i) {
            CHECK(l2(r[i].data(), r[i + 1].data(), 128) >= 0.0f);
            CHECK(l2(r[i].data(), r[i].data(), 128) == 0.0f);
        }
    }
}

TEST(layer2, kernels_unaligned_input) {
    auto src = random_vectors(2, 64, 13);
    std::vector<float> shifted(65), copy(src[0]);
    std::copy(src[0].begin(), src[0].end(), shifted.begin() + 1);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        for (Metric m : kMetrics) {
            auto fn = get_distance(m, isa);
            CHECK(fn(shifted.data() + 1, src[1].data(), 64) == fn(copy.data(), src[1].data(), 64));
        }
    }
}

TEST(layer2, kernels_padding_harmless) {
    auto r = random_vectors(2, 100, 7);
    VectorStore store(100);
    NodeId ia = store.add(r[0]), ib = store.add(r[1]);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        for (Metric m : kMetrics) {
            double magnitude = 0.0;
            const double expected = reference_distance(m, r[0].data(), r[1].data(), 100, magnitude);
            const float got = get_distance(m, isa)(store.get_padded(ia).data(),
                                                   store.get_padded(ib).data(), store.stride());
            CHECK(std::fabs(got - expected) <= 1e-5 * magnitude + 1e-6);
        }
    }
}

TEST(layer2, kernels_long_vectors) {
    auto r = random_vectors(2, 8192, 14);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        for (Metric m : kMetrics) {
            double magnitude = 0.0;
            const double expected = reference_distance(m, r[0].data(), r[1].data(), 8192, magnitude);
            const float got = get_distance(m, isa)(r[0].data(), r[1].data(), 8192);
            CHECK(std::fabs(got - expected) <= 1e-5 * magnitude + 1e-6);
        }
    }
}

TEST(layer2, kernels_cosine_is_one_plus_ip) {
    // Both come from the same dot product: cos = 1 - dot, ip = -dot.
    auto r = random_vectors(2, 96, 15);
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        const float ip = get_distance(Metric::InnerProduct, isa)(r[0].data(), r[1].data(), 96);
        const float cos = get_distance(Metric::Cosine, isa)(r[0].data(), r[1].data(), 96);
        CHECK(cos == 1.0f + ip);
    }
}

TEST(layer2, kernels_l2_scales_by_four) {
    // Doubling both vectors is exact in floating point, so L2 is exactly 4x.
    auto r = random_vectors(2, 80, 16);
    std::vector<float> a2(r[0]), b2(r[1]);
    for (float& x : a2) x *= 2.0f;
    for (float& x : b2) x *= 2.0f;
    for (Isa isa : kIsas) {
        if (!isa_supported(isa)) continue;
        auto l2 = get_distance(Metric::L2, isa);
        CHECK(l2(a2.data(), b2.data(), 80) == 4.0f * l2(r[0].data(), r[1].data(), 80));
    }
}

TEST(layer2, kernels_versions_agree) {
    auto r = random_vectors(2, 1024, 17);
    for (Metric m : kMetrics) {
        const float base = get_distance(m, Isa::Scalar)(r[0].data(), r[1].data(), 1024);
        double magnitude = 0.0;
        reference_distance(m, r[0].data(), r[1].data(), 1024, magnitude);
        for (Isa isa : kIsas) {
            if (!isa_supported(isa)) continue;
            const float other = get_distance(m, isa)(r[0].data(), r[1].data(), 1024);
            CHECK(std::fabs(other - base) <= 2e-5 * magnitude + 1e-6);
        }
    }
}

// ===========================================================================
// Layer 2: normalize
// ===========================================================================

TEST(layer2, normalize_known_values) {
    std::vector<float> v{3.0f, 4.0f};
    normalize(v);
    CHECK(std::fabs(v[0] - 0.6f) < 1e-6f && std::fabs(v[1] - 0.8f) < 1e-6f);
}

TEST(layer2, normalize_unit_length_many_dims) {
    bool ok = true;
    for (std::size_t dim = 1; dim <= 1536; dim = dim * 2 + 1) {
        auto v = random_vectors(1, dim, unsigned(dim))[0];
        normalize(v);
        double len2 = 0.0;
        for (float x : v) len2 += double(x) * x;
        ok = ok && std::fabs(len2 - 1.0) < 1e-5;
    }
    CHECK(ok);
}

TEST(layer2, normalize_zero_unchanged) {
    std::vector<float> z(16, 0.0f);
    normalize(z);
    bool ok = true;
    for (float x : z) ok = ok && x == 0.0f;
    CHECK(ok);
}

TEST(layer2, normalize_empty) {
    std::vector<float> empty;
    CHECK_NOTHROW(normalize(empty));
}

TEST(layer2, normalize_negative) {
    std::vector<float> v{-5.0f};
    normalize(v);
    CHECK(v[0] == -1.0f);
}

TEST(layer2, normalize_tiny) {
    std::vector<float> v{1e-40f, 0.0f, 0.0f};
    normalize(v);
    CHECK(std::fabs(v[0] - 1.0f) < 1e-6f && v[1] == 0.0f && v[2] == 0.0f);
}

TEST(layer2, normalize_huge) {
    std::vector<float> v{1e30f, 1e30f};
    normalize(v);
    CHECK(std::fabs(v[0] - 0.70710678f) < 1e-6f && std::fabs(v[1] - 0.70710678f) < 1e-6f);
}

TEST(layer2, normalize_idempotent) {
    auto v = random_vectors(1, 50, 18)[0];
    normalize(v);
    auto once = v;
    normalize(v);
    bool ok = true;
    for (std::size_t i = 0; i < v.size(); ++i) ok = ok && std::fabs(v[i] - once[i]) < 1e-6f;
    CHECK(ok);
}

TEST(layer2, normalize_keeps_direction) {
    std::vector<float> v{2.0f, -4.0f, 8.0f};
    normalize(v);
    CHECK(v[0] > 0 && v[1] < 0 && v[2] > 0);
    CHECK(std::fabs(v[1] / v[0] + 2.0f) < 1e-5f && std::fabs(v[2] / v[0] - 4.0f) < 1e-5f);
}
