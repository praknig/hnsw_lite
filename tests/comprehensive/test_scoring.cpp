/**
 * @file test_scoring.cpp
 * @brief Tests of the group "scoring" (run: test_comprehensive --group scoring).
 */
#include "helpers.h"

// ===========================================================================
// Score modifiers and dates (SC1-SC6)
// ===========================================================================

namespace {

bool close_to(double a, double b, double tol = 1e-9) { return std::abs(a - b) <= tol * std::max(1.0, std::abs(b)); }

}  // namespace

TEST(scoring, sc01_dates) {
    CHECK(parse_date("1970-01-01") == 0 && parse_date("1970-01-02") == 86400000);
    CHECK(parse_date("2024-02-29T12:30") == parse_date("2024-02-29") + (12 * 60 + 30) * 60000);  // a leap day
    CHECK(parse_date("2024-05-17T09:30:15.250Z") == parse_date("2024-05-17T09:30:15") + 250);
    CHECK(parse_date("2024-05-17T11:30:00+02:00") == parse_date("2024-05-17T09:30:00Z"));  // the same moment
    CHECK(parse_date("2024-05-17T04:00:00-05:30") == parse_date("2024-05-17T09:30:00"));
    CHECK(parse_date("1969-12-31T23:59:59.999") == -1);  // before 1970
    CHECK(parse_date("2024-05-17T09:30:15.1") == parse_date("2024-05-17T09:30:15") + 100);
    for (std::int64_t ms : {std::int64_t(0), std::int64_t(-1), std::int64_t(1715938215250), std::int64_t(-86400000 * 400LL), parse_date("2000-02-29T23:59:59.999")})
        CHECK(parse_date(format_date(ms)) == ms);
    CHECK(format_date(parse_date("2024-05-17T09:30:15.250Z")) == "2024-05-17T09:30:15.250Z");
    for (const char* bad : {"", "2024", "2024-5-17", "2023-02-29", "2024-13-01", "2024-00-10", "2024-04-31", "2024-05-17T24:00",
                            "2024-05-17T09:60", "2024-05-17T09:30:61", "2024-05-17T09:30:00.", "2024-05-17T09:30+2:00",
                            "2024-05-17Z", "2024-05-17T09:30:00X", "abcd-ef-gh"})
        CHECK_THROWS_AS(std::invalid_argument, (void)parse_date(bad));
    const std::int64_t now = now_ms();
    CHECK(now > parse_date("2024-01-01") && now < parse_date("2200-01-01"));
    CHECK(Metadata().set_date("d", "2024-05-17").get("d")->i == parse_date("2024-05-17"));
}

TEST(scoring, sc02_each_rule_exactly) {
    const double day = 86400000.0, now = double(parse_date("2024-06-01"));
    ScoreModifiers m;
    m.decays.push_back({"t", now, 30 * day});
    auto at = [&](double days_old) { return m.apply(1.0, Metadata().set("t", std::int64_t(now - days_old * day))); };
    CHECK(close_to(at(0), 1.0) && close_to(at(30), 0.5) && close_to(at(60), 0.25) && close_to(at(-10), 1.0));  // the future is not decayed
    m.decays[0].shape = DecayShape::Linear;
    CHECK(close_to(at(30), 0.5) && close_to(at(60), 0.0) && close_to(at(90), 0.0) && close_to(at(15), 0.75));
    m.decays[0].floor = 0.2;
    CHECK(close_to(at(90), 0.2));
    m.decays[0].missing = 0.7;
    CHECK(close_to(m.apply(2.0, Metadata()), 1.4) && close_to(m.apply(2.0, Metadata().set("t", "a keyword")), 1.4));  // not a number: missing
    CHECK(close_to(m.apply(1.0, Metadata().set("t", now - 30 * day)), 0.5));  // a float field works too
    ScoreModifiers c;
    c.multipliers.push_back({"conf"});
    CHECK(close_to(c.apply(2.0, Metadata().set("conf", 0.25)), 0.5) && close_to(c.apply(2.0, Metadata()), 2.0));
    CHECK(close_to(c.apply(2.0, Metadata().set("conf", true)), 2.0) && close_to(c.apply(2.0, Metadata().set("conf", false)), 0.0));
    c.multipliers[0].min = 0.5;
    c.multipliers[0].max = 0.8;
    CHECK(close_to(c.apply(1.0, Metadata().set("conf", 0.1)), 0.5) && close_to(c.apply(1.0, Metadata().set("conf", 3.0)), 0.8));
    ScoreModifiers b;
    b.boosts.push_back({Filter::eq("edge_type", "verified_decision"), 0.5});
    b.boosts.push_back({Filter::has_tag("tags", "stale"), -0.3});
    CHECK(close_to(b.apply(1.0, Metadata().set("edge_type", "verified_decision")), 1.5));
    CHECK(close_to(b.apply(1.0, Metadata().set("edge_type", "guess").set_tags("tags", {"stale"})), 0.7));
    CHECK(close_to(b.apply(1.0, Metadata()), 1.0));  // no match: unchanged, not filtered out
    ScoreModifiers all;  // (base x decay x multiplier) + bonus
    all.decays.push_back({"t", now, 30 * day});
    all.multipliers.push_back({"conf"});
    all.boosts.push_back({Filter::eq("edge_type", "verified_decision"), 0.25});
    CHECK(close_to(all.apply(2.0, Metadata().set("t", std::int64_t(now - 30 * day)).set("conf", 0.5).set("edge_type", "verified_decision")), 0.75));
    CHECK(ScoreModifiers{}.empty() && !all.empty() && all.pool_for(10) == 40 && all.pool_for(2) == 20);
    all.pool = 7;
    CHECK(all.pool_for(10) == 10 && all.pool_for(3) == 7);
}

TEST(scoring, sc03_invalid_settings) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<ScoreModifiers> bad(12);
    bad[0].decays.push_back({"", 0, 1});
    bad[1].decays.push_back({"t", 0, 0});
    bad[2].decays.push_back({"t", 0, -1});
    bad[3].decays.push_back({"t", kNaN, 1});
    bad[4].decays.push_back({"t", 0, inf});
    bad[5].decays.push_back({"t", 0, 1, DecayShape::Exponential, -1});
    bad[6].decays.push_back({"t", 0, 1, DecayShape::Exponential, 1, 1.5});
    bad[7].multipliers.push_back({""});
    bad[8].multipliers.push_back({"c", 1, -0.1});
    bad[9].multipliers.push_back({"c", 1, 0.5, 0.2});
    bad[10].boosts.push_back({Filter::all(), inf});
    bad[11].multipliers.push_back({"c", kNaN});
    auto data = random_vectors(30, 4, 4600);
    HnswIndex h(4, Metric::L2);
    for (std::uint64_t i = 0; i < 30; ++i) h.add(i, data[i]);
    for (const ScoreModifiers& m : bad) {
        CHECK_THROWS_AS(std::invalid_argument, m.validate());
        SearchOptions o;
        o.modifiers = m;
        CHECK_THROWS_AS(std::invalid_argument, (void)h.search(data[0], 3, 32, o));
    }
}

TEST(scoring, sc04_indexes_promote_without_filtering) {
    auto data = clustered(600, 8, 6, 4601);
    HnswIndex h(8, Metric::L2);
    FlatIndex f(8, Metric::Cosine);
    for (std::uint64_t i = 0; i < 600; ++i) {
        const Metadata md = Metadata().set("kind", i == 77 ? "verified_decision" : "other").set("conf", double(i % 10) / 10);
        h.add(i, data[i], md);
        f.add(i, data[i], md);
    }
    const auto query = data[5];
    auto check_index = [&](auto& index, auto&& search) {
        const auto plain = search(SearchOptions{});
        SearchOptions none;
        none.modifiers = ScoreModifiers{};  // empty: exactly the plain search
        CHECK(same_results(plain, search(none)));
        bool in_plain = false;
        for (const auto& r : plain) in_plain = in_plain || r.id == 77;
        SearchOptions o;
        o.modifiers = ScoreModifiers{};
        o.modifiers->boosts.push_back({Filter::eq("kind", "verified_decision"), 10.0});
        o.modifiers->pool = 600;  // the whole index: 77 is surely in the pool
        const auto boosted = search(o);
        CHECK(!in_plain && boosted.size() == 10 && boosted[0].id == 77 && boosted[0].score > 10.0);
        bool sorted = true;
        for (std::size_t i = 1; i < boosted.size(); ++i) sorted = sorted && boosted[i - 1].score >= boosted[i].score;
        CHECK(sorted);
        SearchOptions conf;  // a multiplier: every result's score is its relevance times its confidence
        conf.modifiers = ScoreModifiers{};
        conf.modifiers->multipliers.push_back({"conf"});
        bool exact = true;
        for (const auto& r : search(conf)) exact = exact && std::abs(r.score - float(relevance_from_distance(r.distance, index.metric()) * double(r.id % 10) / 10)) < 1e-5f;
        CHECK(exact);
    };
    check_index(h, [&](const SearchOptions& o) { return h.search(query, 10, 64, o); });
    check_index(f, [&](const SearchOptions& o) { return f.search(query, 10, o); });
    CHECK(close_to(relevance_from_distance(0, Metric::L2), 1.0) && close_to(relevance_from_distance(3, Metric::L2), 0.25));
    CHECK(close_to(relevance_from_distance(0, Metric::Cosine), 1.0) && close_to(relevance_from_distance(2, Metric::Cosine), 0.0));
    CHECK(close_to(relevance_from_distance(0, Metric::InnerProduct), 0.5) && relevance_from_distance(-5, Metric::InnerProduct) > 0.99);
}

TEST(scoring, sc05_sparse_and_hybrid) {
    auto data = clustered(300, 8, 4, 4602);
    HnswIndex dense(8, Metric::L2);
    SparseIndex sparse;
    const double day = 86400000.0, now = double(parse_date("2024-06-01"));
    for (std::uint64_t i = 0; i < 300; ++i) {
        const Metadata md = Metadata().set("t", std::int64_t(now - double(i) * day));  // id i is i days old
        dense.add(i, data[i], md);
        sparse.add(i, {{1, std::uint32_t(2 + i % 5)}, {1.0f, 0.5f}}, md);
    }
    SearchOptions so;
    so.modifiers = ScoreModifiers{};
    so.modifiers->decays.push_back({"t", now, 1 * day});  // halves daily: the newest wins among equal dot products
    const auto sr = sparse.search({{1}, {1.0f}}, 5, so);
    CHECK(sr.size() == 5 && sr[0].id == 0 && sr[1].id == 1 && close_to(sr[1].score, 0.5, 1e-6));
    HybridOptions ho;
    const auto plain = hybrid_search(dense, data[150], sparse, {{1}, {1.0f}}, 5, ho);
    ho.modifiers = ScoreModifiers{};
    ho.modifiers->boosts.push_back({Filter::between("t", std::int64_t(now - 3 * day), std::int64_t(now)), 1.0});  // the four newest
    ho.modifiers->pool = 300;
    const auto hr = hybrid_search(dense, data[150], sparse, {{1}, {1.0f}}, 5, ho);
    CHECK(!plain[0].base_score && hr.size() == 5 && hr[0].base_score && hr[0].id <= 3 && hr[0].score > 1.0);
}

TEST(scoring, sc07_edges) {
    // Validation: every rule's remaining invalid values.
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<ScoreModifiers> bad(9);
    bad[0].decays.push_back({"t", 0, 1, DecayShape::Exponential, kNaN});
    bad[1].decays.push_back({"t", 0, 1, DecayShape::Exponential, inf});
    bad[2].decays.push_back({"t", 0, 1, DecayShape::Exponential, 1, -0.1});
    bad[3].decays.push_back({"t", 0, 1, static_cast<DecayShape>(9)});
    bad[4].multipliers.push_back({"c", inf});
    bad[5].multipliers.push_back({"c", 1, inf});
    bad[6].multipliers.push_back({"c", 1, kNaN});
    bad[7].multipliers.push_back({"c", 1, 0, kNaN});
    bad[8].decays.push_back({"t", 0, 1, DecayShape::Linear, 1, kNaN});
    for (const ScoreModifiers& m : bad) CHECK_THROWS_AS(std::invalid_argument, m.validate());
    // Dates: the other separators, long fractions, and what is refused.
    CHECK(parse_date("2024-05-17 09:30") == parse_date("2024-05-17T09:30"));
    CHECK(parse_date("2024-05-17T09:30:00.1234567") == parse_date("2024-05-17T09:30:00") + 123);  // beyond milliseconds: cut
    for (const char* bad_date : {"2024-05-17T09", "2024-05-17T09:30:00+24:00", "2024-05-17T09:30:00+05:60", "2024-05-17T09:30:00+05:00x",
                                 "2024-05-17T25:00", "2024-05-17T09:30:00.12x", "2024-05-17T09:30:00Zx", "2024-05-32", "2024-05-17x"})
        CHECK_THROWS_AS(std::invalid_argument, (void)parse_date(bad_date));
    const std::int64_t year0 = parse_date("0000-01-01");  // before the eras' zero: the negative branches
    CHECK(parse_date(format_date(year0)) == year0 && format_date(year0 - 86400000).find("12-31T00:00:00.000Z") != std::string::npos);
    // rescored(): a record whose metadata is gone (removed meanwhile) keeps its base score.
    ScoreModifiers m;
    m.boosts.push_back({Filter::exists("x"), 1.0});
    const auto r = rescored({SearchResult{1, 0.0f}, SearchResult{2, 1.0f}}, 5, m, [](std::uint64_t) { return std::optional<Metadata>{}; },
                            [](float d) { return 1.0 / (1.0 + d); });
    CHECK(r.size() == 2 && r[0].id == 1 && close_to(r[0].score, 1.0, 1e-6) && close_to(r[1].score, 0.5, 1e-6));
    // mmr_order(): candidates without vectors, zero vectors, and no relevance at all.
    const std::vector<std::optional<std::vector<float>>> vectors = {std::vector<float>{1, 0}, std::nullopt, std::vector<float>{0, 0},
                                                                     std::vector<float>{1, 0.01f}};
    const auto order = mmr_order({1.0, 0.9, 0.8, 0.7}, vectors, 4, 0.5);
    CHECK(order.size() == 4 && std::set<std::size_t>(order.begin(), order.end()).size() == 4 && order[0] == 0);
    const auto flat_order = mmr_order({0.0, 0.0, 0.0}, {std::nullopt, std::nullopt, std::nullopt}, 2, 0.7);
    CHECK(flat_order == std::vector<std::size_t>({0, 1}));  // nothing to choose by: the ranking's order
    // The index wrappers: a negative diversity, and fewer results than k.
    auto data = random_vectors(6, 4, 4604);
    HnswIndex h(4, Metric::L2);
    FlatIndex f(4, Metric::L2);
    for (std::uint64_t i = 0; i < 6; ++i) {
        h.add(i, data[i], Metadata().set("c", 0.5));
        f.add(i, data[i], Metadata().set("c", 0.5));
    }
    SearchOptions neg;
    neg.diversity = -0.1;
    CHECK_THROWS_AS(std::invalid_argument, (void)h.search(data[0], 3, 32, neg));
    CHECK_THROWS_AS(std::invalid_argument, (void)f.search(data[0], 3, neg));
    SearchOptions few;
    few.modifiers = ScoreModifiers{};
    few.modifiers->multipliers.push_back({"c"});
    CHECK(h.search(data[0], 50, 64, few).size() == 6 && f.search(data[0], 50, few).size() == 6);
    SearchOptions div_only;
    div_only.diversity = 1.0;
    CHECK(h.search(data[0], 50, 64, div_only).size() == 6);
}

TEST(scoring, sc08_values_directly) {
    // Value's factories: the forms Metadata::set builds, made directly.
    const Value b = Value::of_bool(true), k = Value::of_keyword("w");
    CHECK(b.type == FieldType::Bool && b.b && k.type == FieldType::Keyword && k.s == "w");
}

TEST(scoring, sc06_collections) {
    auto data = clustered(400, 8, 5, 4603);
    Collection c(co_options(8, true));
    const double day = 86400000.0, now = double(parse_date("2024-06-01"));
    for (std::uint64_t i = 0; i < 400; ++i) {
        Document d = co_doc(data, i, true);
        d.metadata = Metadata().set("t", std::int64_t(now - double(i % 50) * day)).set("conf", i == 300 ? 1.0 : 0.1);
        c.add(i, d);
    }
    CollectionQuery q;
    q.vector = data[3];
    q.text = "alpha";
    const auto plain = c.search(q, 10);
    CHECK(!plain[0].base_score);
    CollectionSearchOptions o;
    o.modifiers = ScoreModifiers{};
    o.modifiers->multipliers.push_back({"conf"});
    o.modifiers->pool = 400;
    const auto hits = c.search(q, 10, o);
    bool consistent = hits.size() == 10;
    for (const auto& h : hits) consistent = consistent && h.base_score && close_to(h.score, *h.base_score * (h.id == 300 ? 1.0 : 0.1), 1e-9);
    CHECK(consistent && hits[0].id == 300);  // confidence 1.0 beats every 0.1 (its base score is within 10x of the best)
    o.modifiers->multipliers[0].min = -1;
    CHECK_THROWS_AS(std::invalid_argument, (void)c.search(q, 10, o));
}

TEST(scoring, sc07_dates_at_the_ends_of_the_range) {
    // Any 64-bit number of milliseconds is a date: the smallest was negated, which overflows.
    constexpr std::int64_t least = std::numeric_limits<std::int64_t>::min(), most = std::numeric_limits<std::int64_t>::max();
    CHECK(format_date(least) == "-292275055-05-16T16:47:04.192Z" && format_date(most) == "292278994-08-17T07:12:55.807Z");
    CHECK(format_date(-1) == "1969-12-31T23:59:59.999Z" && format_date(0) == "1970-01-01T00:00:00.000Z");
    CHECK(format_date(-86400000) == "1969-12-31T00:00:00.000Z" && format_date(-86400001) == "1969-12-30T23:59:59.999Z");
}
