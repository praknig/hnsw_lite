/**
 * @file filter.h
 * @brief Metadata filters, their compiled form, search options and the query
 *        planner's interface.
 */
#pragma once
#include <algorithm>
#include <array>
#include <mutex>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "distance.h"
#include "id_map.h"
#include "metadata.h"

namespace vecdb {

enum class CompareOp { Eq, Ne, Lt, Le, Gt, Ge };

/**
 * @brief A condition on metadata, such as
 *        Filter::eq("category", "news") && Filter::ge("year", 2020).
 *
 * Semantics:
 *  - Comparisons never match a vector that lacks the field, including `ne`
 *    (as in SQL). `!` negates the whole condition, so !Filter::eq(...) does
 *    match vectors without the field. Filter::exists(field) tests presence.
 *  - Integers and floats compare exactly with each other.
 *  - Keywords support eq, ne and in; booleans eq, ne and in; tag sets
 *    has_tag, has_any_tag and has_all_tags (has_all_tags with no tags matches
 *    every vector that has the field).
 *  - between(lo, hi) is inclusive; lo > hi matches nothing; an empty `in` list
 *    matches nothing.
 *
 * Filters may be nested at most kMaxDepth (256) levels deep.
 *
 * A Filter is a cheap, shareable value. It is checked against an index's
 * schema each time it is used. NaN values throw std::invalid_argument here.
 */
class Filter {
public:
    /// One node of the expression tree.
    struct Node {
        enum class Kind { All, Compare, Between, In, HasTag, HasAnyTag, HasAllTags, Exists, And, Or, Not, GeoRadius, GeoBox };
        Kind kind = Kind::All;
        std::string field;
        CompareOp op = CompareOp::Eq;
        Value a, b;
        std::vector<Value> values;
        std::vector<std::string> tags;
        std::vector<std::shared_ptr<const Node>> children;
        int depth = 1;  // levels in this subtree
        std::string field2;     // geo: the longitude field (`field` holds the latitude)
        double geo[4] = {};     // GeoRadius: lat, lon, meters; GeoBox: south, west, north, east
    };

    /// Deepest filter allowed. Filters are evaluated recursively, so an
    /// unlimited depth (for example, chaining && in a loop 100,000 times) would
    /// overflow the stack. Combine many conditions with in() or has_any_tag(),
    /// or as a balanced tree, instead.
    static constexpr int kMaxDepth = 256;

    /// Matches every live vector (the same as no filter).
    Filter() : node_(std::make_shared<Node>()) {}
    static Filter all() { return Filter(); }

    template <class T> static Filter eq(std::string field, T&& v) { return compare(std::move(field), CompareOp::Eq, Value::from(std::forward<T>(v))); }
    template <class T> static Filter ne(std::string field, T&& v) { return compare(std::move(field), CompareOp::Ne, Value::from(std::forward<T>(v))); }
    template <class T> static Filter lt(std::string field, T&& v) { return compare(std::move(field), CompareOp::Lt, Value::from(std::forward<T>(v))); }
    template <class T> static Filter le(std::string field, T&& v) { return compare(std::move(field), CompareOp::Le, Value::from(std::forward<T>(v))); }
    template <class T> static Filter gt(std::string field, T&& v) { return compare(std::move(field), CompareOp::Gt, Value::from(std::forward<T>(v))); }
    template <class T> static Filter ge(std::string field, T&& v) { return compare(std::move(field), CompareOp::Ge, Value::from(std::forward<T>(v))); }

    /// lo <= field <= hi.
    template <class T, class U>
    static Filter between(std::string field, T&& lo, U&& hi) {
        auto n = std::make_shared<Node>();
        n->kind = Node::Kind::Between;
        n->field = std::move(field);
        n->a = checked(Value::from(std::forward<T>(lo)));
        n->b = checked(Value::from(std::forward<U>(hi)));
        return Filter(std::move(n));
    }

    /// field equals any of the values.
    template <class T>
    static Filter in(std::string field, const std::vector<T>& values) {
        auto n = std::make_shared<Node>();
        n->kind = Node::Kind::In;
        n->field = std::move(field);
        for (const T& v : values) n->values.push_back(checked(Value::from(v)));
        return Filter(std::move(n));
    }
    template <class T>
    static Filter in(std::string field, std::initializer_list<T> values) {
        return in(std::move(field), std::vector<T>(values));
    }

    static Filter has_tag(std::string field, std::string tag) { return tags_node(Node::Kind::HasTag, std::move(field), {std::move(tag)}); }
    static Filter has_any_tag(std::string field, std::vector<std::string> tags) { return tags_node(Node::Kind::HasAnyTag, std::move(field), std::move(tags)); }
    static Filter has_all_tags(std::string field, std::vector<std::string> tags) { return tags_node(Node::Kind::HasAllTags, std::move(field), std::move(tags)); }

    /// Documents within `meters` of (lat, lon) by great-circle distance (haversine on a
    /// sphere of the mean Earth radius, 6,371,008.8 m), their latitude and longitude in
    /// two numeric fields, in degrees. Documents missing either field, or holding a
    /// latitude outside [-90, 90] or a longitude outside [-180, 180], do not match.
    /// Throws std::invalid_argument for a center outside those ranges, or a negative or
    /// non-finite radius.
    static Filter geo_radius(std::string lat_field, std::string lon_field, double lat, double lon, double meters) {
        check_point(lat, lon, "geo_radius");
        if (!(meters >= 0.0) || !std::isfinite(meters)) throw std::invalid_argument("geo_radius: the radius must be finite and >= 0 meters");
        return geo_node(Node::Kind::GeoRadius, std::move(lat_field), std::move(lon_field), lat, lon, meters, 0.0);
    }
    /// Documents inside a box: latitudes in [south, north], longitudes in [west, east],
    /// edges included. A box crossing the antimeridian has west > east (for example,
    /// west 170, east -170). Throws std::invalid_argument for coordinates out of range
    /// or south > north.
    static Filter geo_box(std::string lat_field, std::string lon_field, double south, double west, double north, double east) {
        check_point(south, west, "geo_box");
        check_point(north, east, "geo_box");
        if (south > north) throw std::invalid_argument("geo_box: south is above north");
        return geo_node(Node::Kind::GeoBox, std::move(lat_field), std::move(lon_field), south, west, north, east);
    }

    /// The vector has a value for `field`.
    static Filter exists(std::string field) {
        auto n = std::make_shared<Node>();
        n->kind = Node::Kind::Exists;
        n->field = std::move(field);
        return Filter(std::move(n));
    }

    friend Filter operator&&(const Filter& x, const Filter& y) { return combine(Node::Kind::And, x, y); }
    friend Filter operator||(const Filter& x, const Filter& y) { return combine(Node::Kind::Or, x, y); }
    friend Filter operator!(const Filter& x) {
        auto n = std::make_shared<Node>();
        n->kind = Node::Kind::Not;
        n->depth = checked_depth(1 + x.node_->depth);
        n->children.push_back(x.node_);
        return Filter(std::move(n));
    }

    const Node& root() const { return *node_; }
    /// True for the default "match everything" filter.
    bool is_all() const { return node_->kind == Node::Kind::All; }

private:
    explicit Filter(std::shared_ptr<const Node> n) : node_(std::move(n)) {}

    static int checked_depth(int depth) {
        if (depth > kMaxDepth)
            throw std::invalid_argument("filter is nested more than " + std::to_string(kMaxDepth) + " levels deep");
        return depth;
    }
    static Value checked(Value v) {
        if (v.type == FieldType::Float && std::isnan(v.f)) throw std::invalid_argument("filter value is NaN");
        return v;
    }
    static Filter compare(std::string field, CompareOp op, Value v) {
        auto n = std::make_shared<Node>();
        n->kind = Node::Kind::Compare;
        n->field = std::move(field);
        n->op = op;
        n->a = checked(std::move(v));
        return Filter(std::move(n));
    }
    static void check_point(double lat, double lon, const char* what) {
        if (!(lat >= -90.0 && lat <= 90.0)) throw std::invalid_argument(std::string(what) + ": latitudes are within [-90, 90]");
        if (!(lon >= -180.0 && lon <= 180.0)) throw std::invalid_argument(std::string(what) + ": longitudes are within [-180, 180]");
    }
    static Filter geo_node(Node::Kind kind, std::string lat_field, std::string lon_field, double a, double b, double c, double d) {
        if (lat_field.empty() || lon_field.empty()) throw std::invalid_argument("geo filters need a latitude and a longitude field");
        auto n = std::make_shared<Node>();
        n->kind = kind;
        n->field = std::move(lat_field);
        n->field2 = std::move(lon_field);
        n->geo[0] = a;
        n->geo[1] = b;
        n->geo[2] = c;
        n->geo[3] = d;
        return Filter(std::move(n));
    }
    static Filter tags_node(Node::Kind kind, std::string field, std::vector<std::string> tags) {
        auto n = std::make_shared<Node>();
        n->kind = kind;
        n->field = std::move(field);
        n->tags = std::move(tags);
        return Filter(std::move(n));
    }
    static Filter combine(Node::Kind kind, const Filter& x, const Filter& y) {
        auto n = std::make_shared<Node>();
        n->kind = kind;
        n->depth = checked_depth(1 + std::max(x.node_->depth, y.node_->depth));
        n->children = {x.node_, y.node_};
        return Filter(std::move(n));
    }

    std::shared_ptr<const Node> node_;
};

/**
 * @brief A Filter checked against one index's schema and turned into a flat,
 *        fast form: field names become column numbers, strings become
 *        dictionary IDs. matches() reads a few columns and never allocates.
 *
 * Throws std::invalid_argument for a type mismatch, or for an unknown field in
 * strict mode (in dynamic mode an unknown field simply matches nothing).
 */
class CompiledFilter {
public:
    CompiledFilter(const Filter& filter, const MetadataStore& store);

    /// True if slot `slot` satisfies the filter.
    bool matches(NodeId slot) const { return eval(root_, slot); }
    /// matches() for every row in [0, rows) at once: out[r] is 1 where row r matches.
    /// Evaluated a node at a time over its column rather than a row at a time over the
    /// tree, so several times cheaper when every row is examined (exact scans).
    void matches_all(NodeId rows, std::vector<std::uint8_t>& out) const;

    /// Exact number of live matching vectors, when it can be read from the
    /// payload index or presence counts; otherwise nothing.
    std::optional<std::size_t> exact_count() const;

    /// Rows that include every match, in ascending order, read from posting lists
    /// (indexed fields): for equality, `in` and tag conditions on indexed fields, their
    /// intersection under `and`, and their union under `or` when every branch has one.
    /// Nothing when the filter has no such part. Callers still check each row with
    /// matches() (and liveness): an `and` with unindexed parts returns a superset.
    std::optional<std::vector<NodeId>> candidates() const { return candidates_of(root_); }

    /// Packs live matching slots in [0, rows) into a 1-bit-per-slot bitset (1 = eligible);
    /// returns how many there are. Reads the posting lists of an equality, `in` or tag
    /// condition on an indexed field, otherwise vectorized matches_all().
    std::size_t fill_bitset(NodeId rows, const IdMap& ids, std::vector<std::uint64_t>& bits) const;

    /// The compiled filter as bytes: equal for two filters of one unchanged index only if
    /// they match the same rows (field and string numbers are the index's own).
    std::string key() const;

private:
    enum class K { True, False, Num, NumBetween, NumIn, Key, KeyIn, Bool, Tag, AnyTag, AllTags, Exists, And, Or, Not, GeoRadius, GeoBox, IntCmp, FloatCmp };
    struct CNode {
        K kind = K::True;
        std::size_t field = 0;
        bool field_is_int = false;
        CompareOp op = CompareOp::Eq;
        bool lit_is_int = false, lit2_is_int = false;
        std::int64_t i = 0, i2 = 0;
        double f = 0.0, f2 = 0.0;
        bool b = false;
        std::uint32_t id = 0;
        std::vector<Value> nums;
        std::vector<std::uint32_t> ids;
        std::vector<int> children;
        std::size_t field2 = 0;  // geo: the longitude field
        bool field2_is_int = false;
        double g[4] = {};        // geo: as in Filter::Node
    };

    int build(const Filter::Node& n);
    int add(CNode c) {
        nodes_.push_back(std::move(c));
        return static_cast<int>(nodes_.size()) - 1;
    }
    bool eval(int n, NodeId slot) const;
    void eval_all(int n, NodeId rows, std::uint8_t* out) const;
    std::optional<std::vector<NodeId>> candidates_of(int n) const;

    const MetadataStore* store_;
    std::vector<CNode> nodes_;
    int root_ = 0;
};

/// How a filtered search is carried out.
enum class Strategy { Auto, ForceExact, ForceGraph, ForceAcorn };

/// Why the planner chose what it chose (reported in SearchStats).
enum class PlanReason { NoFilter, Forced, MatchCount, MatchFraction, Graph, FlatIndex, Acorn, ExactFallback, Correlated };

/**
 * @brief Settings of the query planner.
 *
 * A filtered HNSW search uses exact search over matching vectors when the
 * expected number of matches is at most `max_exact_matches`, OR their fraction
 * is at most `max_exact_fraction`; or, when the matches were counted rather than
 * estimated, up to 3 times that fraction and 25 times that number. Below
 * `acorn_below` it searches the graph the ACORN way. Otherwise it searches the
 * graph, with `ef` raised by 1 / selectivity, up to `max_ef_multiplier` times.
 * On very large indexes, lower `max_exact_fraction`: 1% of 100 million vectors
 * is a million exact distance computations.
 */
struct PlannerParams {
    std::size_t max_exact_matches = 2000;
    double max_exact_fraction = 0.01;
    std::size_t sample_size = 256;
    double max_ef_multiplier = 32.0;
    /// HnswIndex: below this selectivity (and above the exact-scan limits), search
    /// the graph the ACORN way: only matching vectors are scored, and the search
    /// looks through non-matching neighbors to theirs (two hops) to stay connected.
    /// Measured on 20,000 clustered vectors: 1.4 to 42 times fewer distances than the
    /// widened graph search below 20% of matches, with recall 0.980 to 1.000. 0: not for
    /// this reason; set correlation_below to 0 as well for never. See Strategy::ForceAcorn.
    double acorn_below = 0.2;
    /// ACORN's beam: the requested ef times this (at least 1). Matches clustered
    /// away from the query need it (4: recall at least 0.980).
    double acorn_ef_multiplier = 4.0;
    /// A graph or ACORN search the planner chose stops once its distance computations
    /// exceed this many times the estimated matches (at least 4 * ef), and the matches
    /// are scanned exactly instead (PlanReason::ExactFallback). It bounds the cost of a
    /// filter correlated with the vectors, whose matches a graph search finds only
    /// after crossing much of the graph (measured: 24,040 distances for about 3,000 matches).
    /// 0: never. Forced strategies are never changed.
    double fallback_factor = 1.0;
    /// HnswIndex: a filter whose matches lie away from the query (few or none around the
    /// place the search arrives at, compared with the whole index) makes a graph search cross
    /// everything in between. Below this share of the matches to be expected there, a search
    /// the planner chose starts among the matches instead: `seeds` of them, spread over the
    /// index, are scored, and an ACORN search goes on from them
    /// (PlanReason::Correlated). In [0, 1]; 0: never. See docs/performance.md.
    double correlation_below = 0.25;
    std::size_t seeds = 64;  ///< at least 1
};

/// Throws std::invalid_argument for settings outside their valid range.
void validate(const PlannerParams& p);

/// Whether the settings added after the first four are as they come: files and logs hold
/// them only if not.
inline bool acorn_defaults(const PlannerParams& p) {
    const PlannerParams d;
    return p.acorn_below == d.acorn_below && p.acorn_ef_multiplier == d.acorn_ef_multiplier && p.fallback_factor == d.fallback_factor &&
           p.correlation_below == d.correlation_below && p.seeds == d.seeds;
}

/// What a search did, for tests, benchmarks and tuning.
struct SearchStats {
    Strategy strategy = Strategy::Auto;  // ForceExact, ForceGraph or ForceAcorn: what actually ran
    PlanReason reason = PlanReason::NoFilter;
    double selectivity = 1.0;            // estimated fraction of live vectors matching
    std::size_t estimated_matches = 0;
    bool exact_count = false;            // the matches were counted, not estimated
    std::size_t ef = 0;                  // beam width used by a graph search (the widest allowed, with stop_ratio)
    float stop_ratio = 0;                // SearchOptions::target_recall: where the search stopped (see EfCurve::Ratio); 0: when the beam was full
    std::size_t nodes_visited = 0;
    std::size_t distance_computations = 0;
    bool stopped_early = false;          // a deadline or cancel flag stopped the search: results may be incomplete
};

/// How metadata adjusts relevance after a search, evaluated in C++ on the final
/// candidates (no callback per node). final = (base x every decay x every
/// multiplier) + every matching bonus. Opt-in: an empty or absent set changes nothing.
enum class DecayShape : std::uint8_t {
    Exponential,  ///< halves every half_life: 2^(-dt / half_life)
    Linear,       ///< 1 - dt / (2 half_life): half at half_life, zero at twice that
};

/// Recency: older records (a smaller `field` value than `origin`) score lower.
/// `field` holds a time, as an integer or float in any unit (dates: milliseconds
/// since 1970, see parse_date); `origin` ("now") and `half_life` use the same unit.
/// Values at or after `origin` are not decayed.
struct RecencyDecay {
    std::string field;
    double origin = 0;
    double half_life = 0;  ///< > 0
    DecayShape shape = DecayShape::Exponential;
    double missing = 1.0;  ///< the factor for a record without the field (>= 0)
    double floor = 0.0;    ///< the smallest factor (0 to 1): old records never fall below it
};

/// Confidence or provenance: the score times a numeric field (booleans count as
/// 0 or 1), clamped to [min, max].
struct FieldMultiplier {
    std::string field;
    double missing = 1.0;  ///< the factor for a record without the field (>= 0)
    double min = 0.0;      ///< >= 0
    double max = std::numeric_limits<double>::infinity();
};

/// A bonus added when the record matches `when` (any filter: a tag, a keyword, a
/// range): boosts without filtering anything out. Negative bonuses demote.
struct MatchBoost {
    Filter when;
    double bonus = 0.0;
};

/// Candidates retrieved for `k` results that are re-scored, diversified or fused: max(4 * k, 20),
/// and everything for a k so large that 4 * k would overflow.
inline std::size_t default_pool(std::size_t k) {
    constexpr std::size_t all = std::numeric_limits<std::size_t>::max();
    return k > all / 4 ? all : std::max<std::size_t>(4 * k, 20);
}

struct ScoreModifiers {
    std::vector<RecencyDecay> decays;
    std::vector<FieldMultiplier> multipliers;
    std::vector<MatchBoost> boosts;
    /// Candidates re-scored before the best k are kept (a boost can promote a
    /// result that ranked below k): 0 means max(4k, 20).
    std::size_t pool = 0;

    bool empty() const { return decays.empty() && multipliers.empty() && boosts.empty(); }
    std::size_t pool_for(std::size_t k) const { return pool ? std::max(pool, k) : default_pool(k); }
    /// Throws std::invalid_argument for an empty field name, a half-life that is not
    /// positive and finite, a non-finite origin, bonus or factor, a negative missing
    /// factor or minimum, a floor outside [0, 1], or min above max.
    void validate() const;
    /// The modified score of a record with metadata `md` and base score `base`.
    double apply(double base, const Metadata& md) const;
};

/**
 * @brief Optional settings for one search call.
 *
 *  - filter: a metadata condition; only matching vectors are returned.
 *  - predicate: any condition on the user ID, for data outside the index
 *    (permissions, for example). Combined with `filter`, both must pass; the
 *    filter is checked first. It may be called from several threads at once in
 *    batch search, so it must be safe to call concurrently.
 *  - strategy: Auto lets the planner choose; the others override it.
 *  - planner: settings for this query only (otherwise the index's settings).
 *  - stats: if set, filled with what the search did (a batch search sets only stopped_early).
 *  - range_expand_outside: range search only; how many hops a search may take
 *    through vectors outside the radius to reach more of the region.
 */
struct SearchOptions {
    /// IVF (FlatIndex with IvfParams): lists to probe; 0: the index's default.
    std::size_t probes = 0;
    /// HnswIndex, SparseIndex and MultiVectorIndex: search only among these IDs, scored exactly (unknown or
    /// removed IDs are ignored; a filter and predicate still apply). Costs work in
    /// proportion to the list, not the index: for a known, small set of candidates.
    /// FlatIndex and DiskIndex refuse it (std::invalid_argument).
    std::optional<std::vector<std::uint64_t>> among;
    std::optional<Filter> filter;
    std::function<bool(std::uint64_t)> predicate;
    Strategy strategy = Strategy::Auto;
    std::optional<PlannerParams> planner;
    SearchStats* stats = nullptr;
    std::size_t range_expand_outside = 1;
    /// Stop when this moment passes: the search returns the best results found
    /// so far (sorted and valid, possibly incomplete) and sets
    /// SearchStats::stopped_early. Checked every few dozen steps.
    std::optional<std::chrono::steady_clock::time_point> deadline;
    /// Stop when another thread sets this to true; same behavior as a deadline.
    const std::atomic<bool>* cancel = nullptr;
    /// HnswIndex: choose `ef` so that searches find this share of the true nearest k on
    /// average, more than 0 and at most 1 (0.95, say); the `ef` given is then ignored. How
    /// much each ef finds is measured on the index itself, once per k, by the first search
    /// that asks (100 trial queries, each at up to about 20 beam widths; HnswIndex::tune_ef()
    /// does it ahead, and with your own queries) and again when the index has doubled or halved. 1: an exact scan.
    /// FlatIndex is exact without this, and refuses it with an inverted file, as DiskIndex
    /// does (std::invalid_argument).
    std::optional<double> target_recall;
    /// Opt-in re-scoring by metadata (recency decay, confidence, boosts); results
    /// then carry SearchResult::score and are ordered by it. See ScoreModifiers.
    std::optional<ScoreModifiers> modifiers;
    /// Opt-in diversity (maximal marginal relevance), dense indexes: 1 keeps the
    /// ranking; lower values trade relevance for variety (see mmr_order). In [0, 1].
    std::optional<double> diversity;
};

/// For a search that re-scores nothing (batches, ranges, disk): throws std::invalid_argument for
/// the options it would otherwise ignore, naming `call`. A list of permitted IDs that is
/// ignored, above all, would return what the caller must not see.
inline void refuse_unused(const SearchOptions& options, const char* call, bool among, bool target_recall) {
    const auto refuse = [&](const char* option) {
        throw std::invalid_argument(std::string("SearchOptions::") + option + " does not apply to " + call);
    };
    if (among && options.among) refuse("among");
    if (target_recall && options.target_recall) refuse("target_recall");
    if (options.modifiers && !options.modifiers->empty()) refuse("modifiers");
    if (options.diversity) refuse("diversity");
}

/// What each beam width finds, measured by HnswIndex::tune_ef().
struct EfCurve {
    struct Point {
        std::size_t ef;
        double recall;         ///< the share of the true nearest k found, on average
        double distances = 0;  ///< computed per query, on average
    };
    /// Another way to stop: once every vector left to visit is more than `ratio` times as
    /// far (as distances are reported) as the best max(k, 10)-th found. It adapts to each
    /// query, going on where many vectors are about as near and stopping early where few
    /// are, and so usually finds the same share with fewer distances than one ef for all.
    struct Ratio {
        float ratio;
        double recall;
        double distances;
    };
    std::size_t k = 0;
    std::size_t vectors = 0;    ///< live vectors when it was measured
    std::size_t queries = 0;    ///< how many it is an average of
    bool exact_truth = true;    ///< false (large indexes): compared with a very wide search, not an exact scan
    std::vector<Point> points;  ///< ef increasing, recall never decreasing; empty for an empty index
    std::vector<Ratio> ratios;  ///< likewise, ratio increasing. Measured with queries of your own only (made-up ones tell
                                ///< an ef well but a ratio badly), and not for inner products (distances can be below 0)
    std::size_t ceiling = 0;    ///< the beam width a search stopped by a ratio never exceeds
    /// The smallest ef measured to reach `target`; the largest one measured if none did.
    std::size_t ef_for(double target) const {
        for (const Point& p : points)
            if (p.recall >= target) return p.ef;
        return points.empty() ? 1 : points.back().ef;
    }
    /// The smallest ratio measured to reach `target`, if it takes fewer distances than
    /// ef_for(target); 0: use that ef.
    float ratio_for(double target) const {
        for (const Ratio& r : ratios) {
            if (r.recall < target) continue;
            for (const Point& p : points)
                if (p.recall >= target) return r.distances < p.distances ? r.ratio : 0.0f;
            return r.ratio;
        }
        return 0.0f;
    }
};

/// Settings of HnswIndex::tune_ef().
struct TuneOptions {
    /// Trial queries made up from the index when none are given (at least 1): stored vectors,
    /// each moved by the difference between two others that are neighbors in the graph. How
    /// many of the nearest max(k, 10) are found is then what counts.
    std::size_t sample = 100;
    std::uint64_t seed = 1;
    /// Compare with an exact scan when it takes at most this many distances in all; beyond,
    /// with a search of a very wide beam (at least 2000).
    std::size_t max_exact_distances = 20'000'000;
};

/// Thrown when a long operation (add_batch, compact, reorder, rebuild, save, save_mapped) is cancelled or
/// passes its deadline. The operation is undone first: the index is as before,
/// and a save leaves no temporary file.
class Cancelled : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// How a saved index is loaded (load()) or opened (open_mmap()).
struct LoadOptions {
    /// Compare checksums, so that a damaged file is refused. Off, load() saves the time this
    /// takes and still checks every size and value it reads; open_mmap() then reads almost
    /// nothing of the file (it opens in well under a millisecond, whatever its size) and
    /// trusts the rest: only for files known to be intact, as a damaged one could give wrong
    /// results or crash the program.
    bool verify_checksum = true;
};

/// Control of a long operation: add_batch, compact, reorder, rebuild, save. (upkeep()
/// takes one too, but stops without an exception and keeps what it repaired.)
struct OperationOptions {
    /// Give up when this moment passes: the operation is undone and throws Cancelled.
    std::optional<std::chrono::steady_clock::time_point> deadline;
    /// Give up when another thread sets this to true; same as a deadline.
    const std::atomic<bool>* cancel = nullptr;
    /// Called with (done, total) as work proceeds: starting at (0, total),
    /// never decreasing, at most about 100 times, ending at (total, total) when
    /// the operation succeeds. Calls never overlap, but may come from worker
    /// threads. It may search, but not change an index: that throws std::logic_error
    /// (except during rebuild(), whose result then has the change).
    /// If it throws, the operation is undone and the exception passed on.
    std::function<void(std::size_t done, std::size_t total)> progress;
    /// compact(): threads deciding links in parallel (0: one per hardware thread). The
    /// result is the same, byte for byte, whatever the number.
    std::size_t threads = 0;
};

namespace detail {

class MappedFile;        // mapped.cpp
enum class MappedCheck;  // mapped.cpp

/// The deadline and cancel flag of the search running on this thread. Inner
/// search loops call search_should_stop() every few dozen steps.
struct SearchStop {
    std::optional<std::chrono::steady_clock::time_point> deadline;
    const std::atomic<bool>* cancel = nullptr;
    bool stopped = false;
};

inline SearchStop*& current_search_stop() {
    thread_local SearchStop* stop = nullptr;
    return stop;
}

/// Whether the search running on this thread should stop. Cheap when no
/// deadline or cancel flag is set (one thread-local read).
inline bool search_should_stop() {
    SearchStop* s = current_search_stop();
    if (!s) return false;
    if (!s->stopped && ((s->cancel && s->cancel->load(std::memory_order_relaxed)) ||
                        (s->deadline && std::chrono::steady_clock::now() >= *s->deadline)))
        s->stopped = true;
    return s->stopped;
}

/// Installs a search's deadline and cancel flag on this thread for its
/// lifetime, restoring the previous ones afterwards (a search inside a
/// predicate has its own). On destruction, records in `stats` whether the
/// search stopped early, after the search has written its other statistics.
class SearchStopScope {
public:
    SearchStopScope(const SearchOptions& o, SearchStats* stats) : prev_(current_search_stop()), stats_(stats) {
        stop_.deadline = o.deadline;
        stop_.cancel = o.cancel;
        current_search_stop() = (o.deadline || o.cancel) ? &stop_ : nullptr;
    }
    ~SearchStopScope() {
        current_search_stop() = prev_;
        if (stats_) stats_->stopped_early = stop_.stopped;
    }
    bool stopped() const { return stop_.stopped; }
    SearchStopScope(const SearchStopScope&) = delete;
    SearchStopScope& operator=(const SearchStopScope&) = delete;

private:
    SearchStop stop_;
    SearchStop* prev_;
    SearchStats* stats_;
};

/// Progress, cancellation and deadline of one long operation. Thread-safe.
class OperationControl {
public:
    OperationControl(const OperationOptions& o, std::size_t total) : o_(o), total_(total > 0 ? total : 1) {
        check();
        report(0);
    }
    /// Throws Cancelled if the operation was cancelled or passed its deadline.
    void check() const {
        if (o_.cancel && o_.cancel->load(std::memory_order_relaxed)) throw Cancelled("vecdb: operation cancelled");
        if (o_.deadline && std::chrono::steady_clock::now() >= *o_.deadline)
            throw Cancelled("vecdb: operation passed its deadline");
    }
    /// Records `n` more units of work done, reports progress, and checks.
    void advance(std::size_t n = 1) {
        const std::size_t done = std::min(done_.fetch_add(n, std::memory_order_relaxed) + n, total_);
        report(done);
        check();
    }
    /// The operation succeeded: reports (total, total).
    void finish() { report(total_); }

private:
    void report(std::size_t done) {
        if (!o_.progress) return;
        const std::size_t percent = done * 100 / total_;
        if (done != 0 && done != total_ && percent <= last_percent_.load(std::memory_order_relaxed)) return;
        const std::lock_guard<std::mutex> lock(m_);
        if (reported_any_ && done <= last_done_) return;  // never backwards, never twice
        // Checked again under the lock: two threads can both pass the check above
        // for the same percent (found under load: more than one report per percent).
        if (reported_any_ && done != total_ && percent <= last_percent_.load(std::memory_order_relaxed)) return;
        last_percent_.store(percent, std::memory_order_relaxed);
        last_done_ = done;
        reported_any_ = true;
        o_.progress(done, total_);
    }

    const OperationOptions& o_;
    const std::size_t total_;
    std::atomic<std::size_t> done_{0};
    std::atomic<std::size_t> last_percent_{0};
    std::mutex m_;
    std::size_t last_done_ = 0;
    bool reported_any_ = false;
};

}  // namespace detail

/// One stored vector with its user ID and metadata, as returned by get() and scan().
struct Record {
    std::uint64_t id = 0;
    std::vector<float> vector;  ///< as given when added (empty if not requested)
    Metadata metadata;          ///< empty if not requested
};

/// What scan() returns and how: records in ascending ID order, a page at a time.
struct ScanOptions {
    std::optional<Filter> filter;          ///< only records matching it (all if empty)
    std::size_t limit = 100;               ///< records per page, at least 1
    std::optional<std::uint64_t> after;    ///< continue after this ID (Page::next of the previous page)
    bool with_vectors = true;
    bool with_metadata = true;
};

/// One page of scan(): pass `next` as ScanOptions::after to get the following
/// page; it is empty on the last page.
struct Page {
    std::vector<Record> records;
    std::optional<std::uint64_t> next;
};

/// The live rows matching a filter, one bit each, and how many there are.
struct FilterBits {
    std::vector<std::uint64_t> words;
    std::size_t matches = 0;
};

/**
 * @brief The match lists of the filters an index was searched with last, so that searches
 *        repeating a filter do not go over every row again each time.
 *
 * Each list is good for one state of the index, given as IndexLock::writes(), which every
 * change raises: any change drops them all. Bounded: kEntries lists of one bit per row, the
 * least recently used leaving first. Thread-safe; a list in use outlives its entry.
 */
class FilterBitsCache {
public:
    static constexpr std::size_t kEntries = 8;
    static constexpr std::size_t kMaxKey = std::size_t(1) << 16;  ///< longer filters (long `in` lists) are not kept

    /// The list kept for `key`, or null.
    std::shared_ptr<const FilterBits> find(const std::string& key, std::uint64_t writes) {
        const std::lock_guard<std::mutex> guard(mutex_);
        if (writes != writes_) return nullptr;
        for (Entry& e : entries_)
            if (e.bits && e.key == key) {
                e.used = ++clock_;
                return e.bits;
            }
        return nullptr;
    }
    void put(std::string key, std::uint64_t writes, std::shared_ptr<const FilterBits> bits) {
        if (key.size() > kMaxKey) return;
        const std::lock_guard<std::mutex> guard(mutex_);
        if (writes != writes_) {
            for (Entry& e : entries_) e = Entry{};
            writes_ = writes;
        }
        Entry* slot = &entries_[0];
        for (Entry& e : entries_) {
            if (e.bits && e.key == key) {  // another search made it meanwhile
                slot = &e;
                break;
            }
            if (e.used < slot->used) slot = &e;
        }
        *slot = Entry{std::move(key), std::move(bits), ++clock_};
    }
    void clear() noexcept {
        const std::lock_guard<std::mutex> guard(mutex_);
        for (Entry& e : entries_) e = Entry{};
    }
    /// Lists held now (tests).
    std::size_t size() const {
        const std::lock_guard<std::mutex> guard(mutex_);
        std::size_t n = 0;
        for (const Entry& e : entries_) n += e.bits != nullptr;
        return n;
    }

private:
    struct Entry {
        std::string key;
        std::shared_ptr<const FilterBits> bits;
        std::uint64_t used = 0;
    };
    mutable std::mutex mutex_;
    std::array<Entry, kEntries> entries_;
    std::uint64_t writes_ = 0, clock_ = 0;
};

/**
 * @brief "May this slot appear in results?": live, passes the compiled filter
 *        and passes the predicate (checked in that order, cheapest first).
 */
struct Eligibility {
    const IdMap* ids = nullptr;
    const CompiledFilter* filter = nullptr;
    const std::function<bool(std::uint64_t)>* predicate = nullptr;
    NodeId exclude = kEmpty;  // a node to leave out (the old version during an update)

    const std::vector<NodeId>* rows = nullptr;  ///< SearchOptions::among, as rows: an exact search of these only
    /// Optional 1-bit/slot pre-evaluated filter bitset (already incorporates liveness, not
    /// `exclude`), and how many bits are set.
    const std::uint64_t* filter_bits = nullptr;
    std::size_t filter_matches = 0;
    void use(const FilterBits& bits) {
        filter_bits = bits.words.data();
        filter_matches = bits.matches;
    }
    /// Linking only: a batch's pending nodes are candidates (for readers they do not exist).
    bool include_pending = false;
    bool operator()(NodeId n) const {
        if (filter_bits) return n != exclude && ((filter_bits[n >> 6] >> (n & 63)) & 1u);
        if (n == exclude || (include_pending ? ids->is_retired_unchecked(n) : ids->is_deleted_unchecked(n))) return false;
        if (filter && !filter->matches(n)) return false;
        if (predicate && !(*predicate)(ids->external_unchecked(n))) return false;
        return true;
    }
    bool filtered() const { return filter != nullptr || predicate != nullptr; }
};

/// The planner's decision for one filtered search.
struct PlanDecision {
    Strategy strategy = Strategy::ForceGraph;
    PlanReason reason = PlanReason::Graph;
    double selectivity = 1.0;
    std::size_t estimated_matches = 0;
    bool exact_count = false;
    std::size_t ef = 0;
};

/**
 * @brief Chooses exact or graph search for a filtered query.
 *
 * Estimates selectivity exactly from the payload index when possible (no
 * predicate and a supported filter), otherwise by testing a deterministic
 * sample of live slots (every live slot if there are fewer than sample_size).
 *
 * @param capacity  number of slots, live or removed
 * @param live      number of live vectors
 */
PlanDecision plan_search(std::size_t capacity, std::size_t live, const Eligibility& eligible,
                         std::optional<std::size_t> exact_matches, std::size_t ef, Strategy forced,
                         const PlannerParams& params);

/// Checks a batch of queries stored back to back (`dim` floats each) before any
/// work: throws std::invalid_argument if the size is not a multiple of `dim`
/// or any value is NaN or infinite. Returns the number of queries.
inline std::size_t validate_batch(std::span<const float> queries, std::size_t dim, Metric metric = Metric::L2) {
    if (queries.size() % dim != 0) throw std::invalid_argument("query buffer size is not a multiple of the dimension");
    for (std::size_t i = 0; i < queries.size(); ++i)
        if (!std::isfinite(queries[i]))
            throw std::invalid_argument("query " + std::to_string(i / dim) + " contains NaN or infinity");
        else if (metric == Metric::Hamming && queries[i] != 0.0f && queries[i] != 1.0f)
            throw std::invalid_argument("query " + std::to_string(i / dim) + ": Hamming vectors must hold only 0 and 1");
    return queries.size() / dim;
}

}  // namespace vecdb