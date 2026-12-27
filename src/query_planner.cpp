/**
 * @file query_planner.cpp
 * @brief Compiled filters and the query planner (see filter.h for the design).
 */
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <random>

#include <iterator>
#include <span>
#include "filter.h"

namespace vecdb {
namespace {

constexpr std::uint32_t kNoString = std::numeric_limits<std::uint32_t>::max();

/// Exact three-way comparison of an integer with a double (no precision loss,
/// even beyond 2^53): -1 if a < b, 0 if equal, 1 if a > b.
int compare_int_double(std::int64_t a, double b) {
    if (b >= 9223372036854775808.0) return -1;   // b >= 2^63, beyond every int64
    if (b < -9223372036854775808.0) return 1;    // b < -2^63
    const double t = std::trunc(b);
    const auto bi = static_cast<std::int64_t>(t);
    if (a < bi) return -1;
    if (a > bi) return 1;
    const double frac = b - t;
    return frac > 0 ? -1 : (frac < 0 ? 1 : 0);
}

/// Three-way comparison of two numbers, each an integer or a double.
int compare_num(bool a_int, std::int64_t ai, double ad, bool b_int, std::int64_t bi, double bd) {
    if (a_int && b_int) return (ai > bi) - (ai < bi);
    if (!a_int && !b_int) return (ad > bd) - (ad < bd);
    if (a_int) return compare_int_double(ai, bd);
    return -compare_int_double(bi, ad);
}

bool apply_op(CompareOp op, int c) {
    switch (op) {
        case CompareOp::Eq: return c == 0;
        case CompareOp::Ne: return c != 0;
        case CompareOp::Lt: return c < 0;
        case CompareOp::Le: return c <= 0;
        case CompareOp::Gt: return c > 0;
        default: return c >= 0;
    }
}

bool is_numeric(FieldType t) { return t == FieldType::Int || t == FieldType::Float; }

[[noreturn]] void type_error(const std::string& field, const std::string& what) {
    throw std::invalid_argument("filter on field '" + field + "': " + what);
}

}  // namespace

CompiledFilter::CompiledFilter(const Filter& filter, const MetadataStore& store) : store_(&store) {
    root_ = build(filter.root());
}

namespace {
/// Great-circle distance in meters (haversine, mean Earth radius). The intermediate is
/// clamped to [0, 1]: rounding near antipodal points must not give asin a value above 1.
double geo_distance_m(double lat1, double lon1, double lat2, double lon2) {
    constexpr double kEarthRadius = 6371008.8;  // meters: the mean radius (IUGG)
    constexpr double kRad = 3.14159265358979323846 / 180.0;
    const double dlat = (lat2 - lat1) * kRad, dlon = (lon2 - lon1) * kRad;
    const double a = std::sin(dlat / 2) * std::sin(dlat / 2) + std::cos(lat1 * kRad) * std::cos(lat2 * kRad) * std::sin(dlon / 2) * std::sin(dlon / 2);
    return 2.0 * kEarthRadius * std::asin(std::sqrt(std::clamp(a, 0.0, 1.0)));
}
}  // namespace

int CompiledFilter::build(const Filter::Node& n) {
    using NK = Filter::Node::Kind;
    CNode c;
    if (n.kind == NK::All) return add(c);  // True

    if (n.kind == NK::And || n.kind == NK::Or || n.kind == NK::Not) {
        std::vector<int> kids;
        for (const auto& child : n.children) kids.push_back(build(*child));
        auto kind_of = [&](int k) { return nodes_[static_cast<std::size_t>(k)].kind; };
        if (n.kind == NK::Not) {  // fold constants
            if (kind_of(kids[0]) == K::True) { c.kind = K::False; return add(c); }
            if (kind_of(kids[0]) == K::False) { c.kind = K::True; return add(c); }
            c.kind = K::Not;
        } else if (n.kind == NK::And) {
            if (kind_of(kids[0]) == K::False || kind_of(kids[1]) == K::False) { c.kind = K::False; return add(c); }
            c.kind = K::And;
        } else {
            if (kind_of(kids[0]) == K::False && kind_of(kids[1]) == K::False) { c.kind = K::False; return add(c); }
            c.kind = K::Or;
        }
        c.children = std::move(kids);
        return add(std::move(c));
    }

    // A condition on one field.
    const auto f = store_->find_field(n.field);
    if (!f) {
        if (store_->mode() == SchemaMode::Strict) type_error(n.field, "unknown field");
        c.kind = K::False;  // dynamic schema: the field may not exist yet
        return add(c);
    }
    const FieldType ft = store_->field_type(*f);
    c.field = *f;
    c.field_is_int = ft == FieldType::Int;

    switch (n.kind) {
        case NK::Exists:
            c.kind = K::Exists;
            return add(c);
        case NK::GeoRadius:
        case NK::GeoBox: {
            if (ft != FieldType::Int && ft != FieldType::Float) type_error(n.field, "a geo filter needs numeric latitude and longitude fields");
            const auto f2 = store_->find_field(n.field2);
            if (!f2) {
                if (store_->mode() == SchemaMode::Strict) type_error(n.field2, "unknown field");
                c.kind = K::False;  // dynamic schema: the field may not exist yet
                return add(c);
            }
            const FieldType ft2 = store_->field_type(*f2);
            if (ft2 != FieldType::Int && ft2 != FieldType::Float) type_error(n.field2, "a geo filter needs numeric latitude and longitude fields");
            c.kind = n.kind == NK::GeoRadius ? K::GeoRadius : K::GeoBox;
            c.field2 = *f2;
            c.field2_is_int = ft2 == FieldType::Int;
            for (int i = 0; i < 4; ++i) c.g[i] = n.geo[i];
            return add(c);
        }

        case NK::Compare: {
            const Value& v = n.a;
            if (is_numeric(ft)) {
                if (!is_numeric(v.type)) type_error(n.field, "numeric field compared with a non-number");
                c.kind = K::Num;
                c.op = n.op;
                c.lit_is_int = v.type == FieldType::Int;
                c.i = v.i;
                c.f = v.f;
                // Field and literal of one type: compared inline, as compare_num would.
                if (c.field_is_int == c.lit_is_int) c.kind = c.field_is_int ? K::IntCmp : K::FloatCmp;
                return add(c);
            }
            if (n.op != CompareOp::Eq && n.op != CompareOp::Ne)
                type_error(n.field, std::string(field_type_name(ft)) + " fields support only eq and ne");
            if (ft == FieldType::Keyword) {
                if (v.type != FieldType::Keyword) type_error(n.field, "keyword field compared with a non-string");
                c.kind = K::Key;
                c.op = n.op;
                c.id = store_->find_string(v.s).value_or(kNoString);  // unknown: never equal
                return add(c);
            }
            if (ft == FieldType::Bool) {
                if (v.type != FieldType::Bool) type_error(n.field, "boolean field compared with a non-boolean");
                c.kind = K::Bool;
                c.op = n.op;
                c.b = v.b;
                return add(c);
            }
            type_error(n.field, "tag sets support has_tag, has_any_tag and has_all_tags");
        }

        case NK::Between: {
            if (!is_numeric(ft) || !is_numeric(n.a.type) || !is_numeric(n.b.type))
                type_error(n.field, "between needs a numeric field and numeric bounds");
            const bool lo_int = n.a.type == FieldType::Int, hi_int = n.b.type == FieldType::Int;
            if (compare_num(lo_int, n.a.i, n.a.f, hi_int, n.b.i, n.b.f) > 0) {
                c.kind = K::False;  // lo > hi: empty range
                return add(c);
            }
            c.kind = K::NumBetween;
            c.lit_is_int = lo_int;
            c.i = n.a.i;
            c.f = n.a.f;
            c.lit2_is_int = hi_int;
            c.i2 = n.b.i;
            c.f2 = n.b.f;
            return add(c);
        }

        case NK::In: {
            if (n.values.empty()) {
                c.kind = K::False;
                return add(c);
            }
            if (is_numeric(ft)) {
                for (const Value& v : n.values)
                    if (!is_numeric(v.type)) type_error(n.field, "numeric field compared with a non-number");
                c.kind = K::NumIn;
                c.nums = n.values;
                return add(std::move(c));
            }
            if (ft == FieldType::Keyword) {
                for (const Value& v : n.values) {
                    if (v.type != FieldType::Keyword) type_error(n.field, "keyword field compared with a non-string");
                    if (auto id = store_->find_string(v.s)) c.ids.push_back(*id);
                }
                std::sort(c.ids.begin(), c.ids.end());  // binary search per vector; repeats once
                c.ids.erase(std::unique(c.ids.begin(), c.ids.end()), c.ids.end());
                c.kind = c.ids.empty() ? K::False : K::KeyIn;
                return add(std::move(c));
            }
            if (ft == FieldType::Bool) {
                bool has_true = false, has_false = false;
                for (const Value& v : n.values) {
                    if (v.type != FieldType::Bool) type_error(n.field, "boolean field compared with a non-boolean");
                    (v.b ? has_true : has_false) = true;
                }
                if (has_true && has_false) {
                    c.kind = K::Exists;
                } else {
                    c.kind = K::Bool;
                    c.op = CompareOp::Eq;
                    c.b = has_true;
                }
                return add(c);
            }
            type_error(n.field, "use has_any_tag for tag sets");
        }

        case NK::HasTag:
        case NK::HasAnyTag:
        case NK::HasAllTags: {
            if (ft != FieldType::Tags) type_error(n.field, "tag conditions need a tag-set field");
            if (n.kind == NK::HasAllTags && n.tags.empty()) {
                c.kind = K::Exists;  // vacuously true for every vector that has the field
                return add(c);
            }
            bool unknown = false;
            for (const std::string& t : n.tags) {
                if (auto id = store_->find_string(t)) c.ids.push_back(*id);
                else unknown = true;
            }
            std::sort(c.ids.begin(), c.ids.end());  // binary search per vector; repeats once
            c.ids.erase(std::unique(c.ids.begin(), c.ids.end()), c.ids.end());
            if (n.kind == NK::HasAnyTag) c.kind = c.ids.empty() ? K::False : K::AnyTag;
            else if (unknown || c.ids.empty()) c.kind = K::False;  // a needed tag no vector has
            else c.kind = n.kind == NK::HasTag ? K::Tag : K::AllTags;
            return add(std::move(c));
        }

        // GCOVR_EXCL_START: unreachable, every node kind is handled above
        default:
            c.kind = K::True;
            return add(c);
            // GCOVR_EXCL_STOP
    }
}

void CompiledFilter::matches_all(NodeId rows, std::vector<std::uint8_t>& out) const {
    out.assign(rows, 0);
    if (rows > 0) eval_all(root_, rows, out.data());
}

std::string CompiledFilter::key() const {
    std::string out;
    const auto put = [&out](const auto& x) { out.append(reinterpret_cast<const char*>(&x), sizeof x); };
    for (const CNode& c : nodes_) {  // every field that eval() reads, lists after their length
        put(c.kind), put(c.field), put(c.field2), put(c.op);
        out.push_back(static_cast<char>(c.field_is_int | c.field2_is_int << 1 | c.lit_is_int << 2 | c.lit2_is_int << 3 | c.b << 4));
        put(c.i), put(c.i2), put(c.f), put(c.f2), put(c.id);
        for (const double g : c.g) put(g);
        put(c.nums.size());
        for (const Value& v : c.nums) put(v.type), put(v.i), put(v.f);
        put(c.ids.size());
        for (const std::uint32_t id : c.ids) put(id);
        put(c.children.size());
        for (const int child : c.children) put(child);
    }
    put(root_);
    return out;
}

std::size_t CompiledFilter::fill_bitset(NodeId rows, const IdMap& ids, std::vector<std::uint64_t>& bits) const {
    const std::size_t words = (std::size_t(rows) + 63) / 64;
    bits.assign(words, 0);
    // The posting lists of one condition on an indexed field, scattered: O(matches).
    const CNode& root = nodes_[static_cast<std::size_t>(root_)];
    const MetadataStore& s = *store_;
    const std::uint32_t one = root.kind == K::Bool ? (root.b ? 1u : 0u) : root.id;
    std::span<const std::uint32_t> values;
    if ((root.kind == K::Bool || root.kind == K::Key) && root.op == CompareOp::Eq) values = {&one, 1};
    else if (root.kind == K::KeyIn || root.kind == K::Tag || root.kind == K::AnyTag) values = root.ids;
    std::size_t matches = 0;
    if (!values.empty() && s.is_indexed(root.field)) {
        for (const std::uint32_t value : values)
            for (const NodeId slot : s.posting(root.field, value))
                if (slot < rows && !ids.is_deleted_unchecked(slot))  // GCOVR_EXCL_BR_LINE: posting slots are always < rows
                    bits[slot >> 6] |= std::uint64_t{1} << (slot & 63);
        for (const std::uint64_t w : bits) matches += static_cast<std::size_t>(std::popcount(w));  // (a row with two of the tags once)
        return matches;
    }
    // General path: vectorized column evaluation packed into 1 bit per slot.
    thread_local std::vector<std::uint8_t> tl_bytes;
    matches_all(rows, tl_bytes);
    const std::uint8_t* m = tl_bytes.data();
    for (std::size_t w = 0; w < words; ++w) {
        const std::size_t base = w << 6, end = std::min<std::size_t>(base + 64, rows);
        std::uint64_t word = 0;
        if (std::endian::native == std::endian::little && end - base == 64) {
            for (std::size_t b = 0; b < 8; ++b) {  // eight bytes of 0 or 1 at once: their low bits gathered in the top byte
                std::uint64_t eight;
                std::memcpy(&eight, m + base + 8 * b, sizeof eight);
                word |= ((eight * 0x0102040810204080ull) >> 56) << (8 * b);
            }
        } else {
            for (std::size_t r = base; r < end; ++r) word |= std::uint64_t{m[r]} << (r - base);
        }
        for (std::uint64_t left = word; left != 0; left &= left - 1) {  // the matches that are live
            const int bit = std::countr_zero(left);
            if (ids.is_deleted_unchecked(static_cast<NodeId>(base + static_cast<std::size_t>(bit)))) word &= ~(std::uint64_t{1} << bit);
        }
        matches += static_cast<std::size_t>(std::popcount(word));
        bits[w] = word;
    }
    return matches;
}

void CompiledFilter::eval_all(int index, NodeId rows, std::uint8_t* out) const {
    const CNode& c = nodes_[static_cast<std::size_t>(index)];
    const MetadataStore& s = *store_;
    switch (c.kind) {
        case K::True: std::fill(out, out + rows, std::uint8_t(1)); return;
        case K::False: std::fill(out, out + rows, std::uint8_t(0)); return;
        case K::Not:
            eval_all(c.children[0], rows, out);
            for (NodeId r = 0; r < rows; ++r) out[r] ^= 1;
            return;
        case K::And:
        case K::Or: {
            eval_all(c.children[0], rows, out);
            std::vector<std::uint8_t> other(rows);
            eval_all(c.children[1], rows, other.data());
            if (c.kind == K::And)
                for (NodeId r = 0; r < rows; ++r) out[r] &= other[r];
            else
                for (NodeId r = 0; r < rows; ++r) out[r] |= other[r];
            return;
        }
        default: break;
    }
    // The common leaves: one loop over the column's arrays, everything it reads held in
    // locals (out may alias anything), and the operator as a mask of accepted outcomes of
    // the three-way comparison (bit 0: less, 1: equal, 2: greater): branch-free, so the
    // compiler can vectorize. Rows without the field, or beyond the column, never match.
    const MetadataStore::ColumnView v = s.view(c.field);
    const NodeId have = static_cast<NodeId>(std::min<std::size_t>(rows, v.rows));
    const std::uint8_t* present = v.present;
    std::fill(out + have, out + rows, std::uint8_t(0));
    static constexpr unsigned kMask[] = {0b010, 0b101, 0b001, 0b011, 0b100, 0b110};  // eq ne lt le gt ge
    const unsigned mask = kMask[static_cast<int>(c.op)];
    switch (c.kind) {
        case K::Exists:
            for (NodeId r = 0; r < have; ++r) out[r] = present[r];
            return;
        case K::IntCmp: {
            const std::int64_t* x = v.ints;
            const std::int64_t lit = c.i;
            for (NodeId r = 0; r < have; ++r) out[r] = static_cast<std::uint8_t>(present[r] & (mask >> ((x[r] > lit) - (x[r] < lit) + 1)) & 1u);
            return;
        }
        case K::FloatCmp: {
            const double* x = v.floats;
            const double lit = c.f;
            for (NodeId r = 0; r < have; ++r) out[r] = static_cast<std::uint8_t>(present[r] & (mask >> ((x[r] > lit) - (x[r] < lit) + 1)) & 1u);
            return;
        }
        case K::Key: {
            const std::uint32_t* x = v.keywords;
            const std::uint32_t id = c.id;
            const bool eq = c.op == CompareOp::Eq;
            for (NodeId r = 0; r < have; ++r) out[r] = static_cast<std::uint8_t>(present[r] & ((x[r] == id) == eq));
            return;
        }
        case K::Bool: {
            const std::uint8_t* x = v.bools;
            const std::uint8_t b = c.b ? 1 : 0;
            const bool eq = c.op == CompareOp::Eq;
            for (NodeId r = 0; r < have; ++r) out[r] = static_cast<std::uint8_t>(present[r] & ((x[r] == b) == eq));
            return;
        }
        default:  // the other leaves (ranges, lists, tags, geo, mixed numbers): row by row
            for (NodeId r = 0; r < rows; ++r) out[r] = eval(index, r);
            return;
    }
}

bool CompiledFilter::eval(int index, NodeId slot) const {
    const CNode& c = nodes_[static_cast<std::size_t>(index)];
    const MetadataStore& s = *store_;
    switch (c.kind) {
        case K::True: return true;
        case K::False: return false;
        case K::And: return eval(c.children[0], slot) && eval(c.children[1], slot);
        case K::Or: return eval(c.children[0], slot) || eval(c.children[1], slot);
        case K::Not: return !eval(c.children[0], slot);
        default: break;
    }
    if (!s.has(c.field, slot)) return false;  // comparisons never match a missing field
    switch (c.kind) {
        case K::Exists: return true;
        case K::GeoRadius:
        case K::GeoBox: {
            if (!s.has(c.field2, slot)) return false;
            const double lat = c.field_is_int ? double(s.int_at(c.field, slot)) : s.float_at(c.field, slot);
            const double lon = c.field2_is_int ? double(s.int_at(c.field2, slot)) : s.float_at(c.field2, slot);
            if (!(lat >= -90.0 && lat <= 90.0 && lon >= -180.0 && lon <= 180.0)) return false;  // not a place
            if (c.kind == K::GeoBox) {
                if (lat < c.g[0] || lat > c.g[2]) return false;
                return c.g[1] <= c.g[3] ? (lon >= c.g[1] && lon <= c.g[3]) : (lon >= c.g[1] || lon <= c.g[3]);  // west > east: across 180
            }
            return geo_distance_m(c.g[0], c.g[1], lat, lon) <= c.g[2];
        }
        case K::IntCmp: {
            const std::int64_t v = s.int_at(c.field, slot);
            return apply_op(c.op, (v > c.i) - (v < c.i));
        }
        case K::FloatCmp: {
            const double v = s.float_at(c.field, slot);
            return apply_op(c.op, (v > c.f) - (v < c.f));
        }
        case K::Num: {
            const std::int64_t fi = c.field_is_int ? s.int_at(c.field, slot) : 0;
            const double fd = c.field_is_int ? 0.0 : s.float_at(c.field, slot);
            return apply_op(c.op, compare_num(c.field_is_int, fi, fd, c.lit_is_int, c.i, c.f));
        }
        case K::NumBetween: {
            const std::int64_t fi = c.field_is_int ? s.int_at(c.field, slot) : 0;
            const double fd = c.field_is_int ? 0.0 : s.float_at(c.field, slot);
            return compare_num(c.field_is_int, fi, fd, c.lit_is_int, c.i, c.f) >= 0 &&
                   compare_num(c.field_is_int, fi, fd, c.lit2_is_int, c.i2, c.f2) <= 0;
        }
        case K::NumIn: {
            const std::int64_t fi = c.field_is_int ? s.int_at(c.field, slot) : 0;
            const double fd = c.field_is_int ? 0.0 : s.float_at(c.field, slot);
            for (const Value& v : c.nums)
                if (compare_num(c.field_is_int, fi, fd, v.type == FieldType::Int, v.i, v.f) == 0) return true;
            return false;
        }
        case K::Key: {
            const bool equal = s.keyword_at(c.field, slot) == c.id;
            return c.op == CompareOp::Eq ? equal : !equal;
        }
        case K::KeyIn: return std::binary_search(c.ids.begin(), c.ids.end(), s.keyword_at(c.field, slot));
        case K::Bool: {
            const bool equal = s.bool_at(c.field, slot) == c.b;
            return c.op == CompareOp::Eq ? equal : !equal;
        }
        case K::Tag:
        case K::AnyTag: {
            // A vector has few tags; the filter may list thousands (sorted).
            for (std::uint32_t id : s.tags_at(c.field, slot))
                if (std::binary_search(c.ids.begin(), c.ids.end(), id)) return true;
            return false;
        }
        case K::AllTags: {
            const auto& tags = s.tags_at(c.field, slot);
            if (c.ids.size() > tags.size()) return false;  // cannot hold them all
            // Both are free of repeats: all are held when as many of the row's tags are wanted.
            std::size_t held = 0;
            for (const std::uint32_t id : tags) held += std::binary_search(c.ids.begin(), c.ids.end(), id);
            return held == c.ids.size();
        }
        default: return false;  // GCOVR_EXCL_LINE: unreachable, every kind is handled above
    }
}

std::optional<std::vector<NodeId>> CompiledFilter::candidates_of(int n) const {
    const CNode& c = nodes_[static_cast<std::size_t>(n)];
    const MetadataStore& s = *store_;
    auto unite = [](std::vector<NodeId>& out, std::span<const NodeId> more) {
        std::vector<NodeId> merged;
        merged.reserve(out.size() + more.size());
        std::set_union(out.begin(), out.end(), more.begin(), more.end(), std::back_inserter(merged));
        out.swap(merged);
    };
    auto postings_of = [&](std::span<const std::uint32_t> ids) {  // the union of these values' lists
        std::vector<NodeId> out;
        for (const std::uint32_t id : ids) unite(out, s.posting(c.field, id));
        return out;
    };
    switch (c.kind) {
        case K::False: return std::vector<NodeId>{};
        case K::Key:
            if (c.op != CompareOp::Eq || !s.is_indexed(c.field)) return std::nullopt;  // "not equal": a complement
            return postings_of(std::span<const std::uint32_t>(&c.id, 1));
        case K::Bool: {
            if (c.op != CompareOp::Eq || !s.is_indexed(c.field)) return std::nullopt;
            const std::uint32_t id = c.b ? 1 : 0;
            return postings_of(std::span<const std::uint32_t>(&id, 1));
        }
        case K::KeyIn:
        case K::Tag:
        case K::AnyTag:
            if (!s.is_indexed(c.field)) return std::nullopt;
            return postings_of(c.ids);
        case K::AllTags: {
            if (!s.is_indexed(c.field) || c.ids.empty()) return std::nullopt;
            std::vector<NodeId> out(s.posting(c.field, c.ids[0]).begin(), s.posting(c.field, c.ids[0]).end());
            for (std::size_t i = 1; i < c.ids.size() && !out.empty(); ++i) {
                const auto more = s.posting(c.field, c.ids[i]);
                std::vector<NodeId> both;
                std::set_intersection(out.begin(), out.end(), more.begin(), more.end(), std::back_inserter(both));
                out.swap(both);
            }
            return out;
        }
        case K::And: {  // the children that have lists, smallest first; the rest are checked by matches()
            std::vector<std::vector<NodeId>> parts;
            for (const int child : c.children)
                if (auto p = candidates_of(child)) parts.push_back(std::move(*p));
            if (parts.empty()) return std::nullopt;
            std::sort(parts.begin(), parts.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
            std::vector<NodeId> out = std::move(parts[0]);
            for (std::size_t i = 1; i < parts.size() && !out.empty(); ++i) {
                std::vector<NodeId> both;
                std::set_intersection(out.begin(), out.end(), parts[i].begin(), parts[i].end(), std::back_inserter(both));
                out.swap(both);
            }
            return out;
        }
        case K::Or: {  // only when every branch has a list
            std::vector<NodeId> out;
            for (const int child : c.children) {
                auto p = candidates_of(child);
                if (!p) return std::nullopt;
                unite(out, *p);
            }
            return out;
        }
        default: return std::nullopt;  // numeric conditions, exists, not, everything
    }
}

std::optional<std::size_t> CompiledFilter::exact_count() const {
    const CNode& c = nodes_[static_cast<std::size_t>(root_)];
    const MetadataStore& s = *store_;
    switch (c.kind) {
        case K::False: return 0;
        case K::Exists: return s.present_count(c.field);
        case K::Key:
            if (c.op != CompareOp::Eq) return std::nullopt;
            return s.value_count(c.field, c.id);
        case K::KeyIn: {
            std::size_t total = 0;
            for (std::uint32_t id : c.ids) {
                auto n = s.value_count(c.field, id);
                if (!n) return std::nullopt;
                total += *n;
            }
            return total;
        }
        case K::Bool: return s.value_count(c.field, (c.op == CompareOp::Eq) == c.b ? 1u : 0u);
        case K::Tag: return s.value_count(c.field, c.ids[0]);
        default: return std::nullopt;
    }
}

void validate(const PlannerParams& p) {
    if (!(p.max_exact_fraction >= 0.0 && p.max_exact_fraction <= 1.0))
        throw std::invalid_argument("PlannerParams::max_exact_fraction must be in [0, 1]");
    if (p.sample_size < 1) throw std::invalid_argument("PlannerParams::sample_size must be at least 1");
    if (!(p.max_ef_multiplier >= 1.0) || !std::isfinite(p.max_ef_multiplier))
        throw std::invalid_argument("PlannerParams::max_ef_multiplier must be a finite number >= 1");
    if (!(p.acorn_below >= 0.0 && p.acorn_below <= 1.0)) throw std::invalid_argument("PlannerParams::acorn_below must be in [0, 1]");
    if (!(p.acorn_ef_multiplier >= 1.0) || !std::isfinite(p.acorn_ef_multiplier))
        throw std::invalid_argument("PlannerParams::acorn_ef_multiplier must be a finite number >= 1");
    if (!(p.fallback_factor >= 0.0) || !std::isfinite(p.fallback_factor))
        throw std::invalid_argument("PlannerParams::fallback_factor must be a finite number >= 0");
    if (!(p.correlation_below >= 0.0 && p.correlation_below <= 1.0)) throw std::invalid_argument("PlannerParams::correlation_below must be in [0, 1]");
    if (p.seeds < 1) throw std::invalid_argument("PlannerParams::seeds must be at least 1");
}

namespace {
// A filter known (counted, not estimated) to match this many times the planner's exact
// limits, both of them, is still scanned exactly rather than searched the ACORN way: by
// default up to 3% of the vectors and 50,000 matches.
constexpr double kNarrowFraction = 3.0, kNarrowMatches = 25.0;
}  // namespace

PlanDecision plan_search(std::size_t capacity, std::size_t live, const Eligibility& eligible,
                         std::optional<std::size_t> exact_matches, std::size_t ef, Strategy forced,
                         const PlannerParams& params) {
    PlanDecision d;
    if (live == 0) {
        d.strategy = Strategy::ForceExact;
        d.reason = PlanReason::MatchCount;
        d.selectivity = 0.0;
        d.exact_count = true;
        return d;
    }

    // 1. Estimate how many live vectors match.
    if (exact_matches) {
        d.estimated_matches = *exact_matches;
        d.exact_count = true;
    } else if (live <= params.sample_size) {  // small: test every live slot
        std::size_t hits = 0;
        for (NodeId n = 0; n < capacity; ++n) hits += eligible(n);
        d.estimated_matches = hits;
        d.exact_count = true;
    } else {  // deterministic sample, so the same query always plans the same way
        std::mt19937_64 rng(0x5EEDu);
        std::size_t samples = 0, hits = 0;
        for (std::size_t attempts = 0; samples < params.sample_size && attempts < params.sample_size * 64; ++attempts) {
            const auto n = static_cast<NodeId>(rng() % capacity);
            if (eligible.ids->is_deleted(n)) continue;
            ++samples;
            hits += eligible(n);
        }
        const double fraction = samples ? double(hits) / double(samples) : 0.0;
        d.estimated_matches = static_cast<std::size_t>(std::llround(fraction * double(live)));
    }
    d.selectivity = std::min(1.0, double(d.estimated_matches) / double(live));

    // 2. Choose a strategy.
    if (forced != Strategy::Auto) {
        d.strategy = forced;
        d.reason = PlanReason::Forced;
    } else if (d.estimated_matches <= params.max_exact_matches) {
        d.strategy = Strategy::ForceExact;
        d.reason = PlanReason::MatchCount;
    } else if (d.selectivity <= params.max_exact_fraction) {
        d.strategy = Strategy::ForceExact;
        d.reason = PlanReason::MatchFraction;
    } else if (d.exact_count && d.selectivity < params.acorn_below && d.selectivity <= kNarrowFraction * params.max_exact_fraction &&
               double(d.estimated_matches) <= kNarrowMatches * double(params.max_exact_matches)) {
        // Few enough that too few matches lie within ACORN's two hops of each other: it
        // misses some whatever its beam (measured on SIFT1M at 1% of matches: recall 0.95 at
        // ef 256, at 2% 0.88 to 0.99), and takes as long as reading them all.
        d.strategy = Strategy::ForceExact;
        d.reason = PlanReason::MatchFraction;
    } else if (d.selectivity < params.acorn_below) {
        d.strategy = Strategy::ForceAcorn;
        d.reason = PlanReason::Acorn;
    } else {
        d.strategy = Strategy::ForceGraph;
        d.reason = PlanReason::Graph;
    }

    // 3. A graph search visits about 1 / selectivity nodes per useful one: widen the beam.
    //    ACORN scores matching nodes only: its beam widens by a fixed factor instead.
    if (d.strategy == Strategy::ForceAcorn) {
        d.ef = std::min(capacity, std::max(ef, clamped_count(double(ef) * params.acorn_ef_multiplier, capacity)));
        return d;
    }
    const double cap = double(ef) * params.max_ef_multiplier;
    const double wanted = d.selectivity > 0.0 ? std::ceil(double(ef) / d.selectivity) : cap;
    d.ef = std::min(capacity, std::max(ef, clamped_count(std::min(wanted, cap), capacity)));
    return d;
}

}  // namespace vecdb