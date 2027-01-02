/**
 * @file collection.cpp
 * @brief Collections of documents over dense, text and sparse sides; see collection.h.
 */
#include "common.h"
#include "scoring.h"
#include "collection.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <unordered_set>

#include "index_format.h"
#include "outer_lock.h"
#include "prepared_vector.h"
#include "serialize.h"
#include "wal_ops.h"

namespace vecdb {

namespace {

constexpr std::uint32_t kConf = persist::tag("CCFG");
constexpr std::uint32_t kDocs = persist::tag("CDOC");
constexpr std::uint32_t kMeta = persist::tag("CMET");
constexpr std::uint32_t kSide = persist::tag("CSID");

constexpr std::uint8_t kPartVector = 1, kPartText = 2, kPartSparse = 4, kPartNamed = 8;

using detail::inside;
using detail::read_lock;
using detail::Searching;

std::unique_lock<SharedMutex> write_lock(SharedMutex& m, const void* c) { return detail::write_lock(m, c, "Collection"); }

std::string to_bytes(const auto& index) {
    std::ostringstream out;
    index.save(out);
    return std::move(out).str();
}

}  // namespace

struct Collection::Prepared {
    std::uint8_t parts = 0;
    std::string text;
    Parts sides;  // what each side will hold
    Metadata metadata;
    std::string tenant;
    HnswIndex::UpsertPlan dense_plan;  // empty: the dense side inserts directly
    std::shared_ptr<Sides> planned;    // whose dense side the plan is for: kept alive, so that no other index can take its address

    std::vector<unsigned char> logged(std::uint64_t id, const std::vector<VectorField>& fields) const {
        std::vector<walop::NamedVector> named;
        for (std::size_t i = 0; i < sides.named.size(); ++i)
            if (sides.named[i]) named.push_back({fields[i].name, *sides.named[i]});
        return walop::encode_document(id, parts, sides.vector ? std::span<const float>(*sides.vector) : std::span<const float>(), text,
                                      sides.sparse ? *sides.sparse : SparseVector(), metadata, named);
    }
};

// ---------------------------------------------------------------- presets

CollectionOptions CollectionOptions::preset(std::size_t dim, Preset preset, std::size_t expected_size) {
    CollectionOptions o;
    o.dim = dim;
    o.metric = Metric::Cosine;
    o.maintenance.mode = Maintenance::Background;
    const bool large = expected_size >= 1000000;  // more links keep recall up in big graphs
    switch (preset) {
        case Preset::Balanced:
            o.hnsw.M = large ? 24 : 16;
            o.hnsw.ef_construction = large ? 300 : 200;
            o.ef = 128;  // the library default (64) measured 0.92 recall@10 on clustered data; 128 reaches 0.95+
            break;
        case Preset::HighRecall:
            o.hnsw.M = large ? 48 : 32;
            o.hnsw.ef_construction = large ? 500 : 400;
            o.ef = 256;
            break;
        case Preset::LowMemory:
            // SQ8 codes only: no full vectors kept, one byte per dimension. (PQ codes
            // alone recall too little without full vectors to re-rank against.)
            o.hnsw.M = 12;
            o.hnsw.ef_construction = 150;
            o.hnsw.quantization.codec = CodecKind::SQ8;
            o.hnsw.quantization.keep_full_vectors = false;
            o.hnsw.quantization.rerank = false;
            o.ef = 128;
            break;
        default: throw std::invalid_argument("CollectionOptions::preset: unknown preset");
    }
    return o;
}

// ---------------------------------------------------------------- construction

namespace {

constexpr const char* kExpiresField = "_expires_at";
constexpr const char* kKeyField = "_key";

/// The schema gains the fields that features turned on need: reserved ones and the tenant's.
CollectionOptions with_reserved_fields(CollectionOptions o) {
    std::vector<FieldSpec> fields = o.schema.fields();
    auto add = [&](const std::string& name, FieldType type) {
        for (const FieldSpec& f : fields)
            if (f.name == name) return;
        fields.push_back({name, type});
    };  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    const bool strict = o.schema.mode() == SchemaMode::Strict;
    if (strict && o.ttl.enabled) add(kExpiresField, FieldType::Int);
    if (strict && o.string_ids) add(kKeyField, FieldType::Keyword);
    if (!o.tenant_field.empty()) {
        if (o.tenant_field == kExpiresField || o.tenant_field == kKeyField) throw std::invalid_argument("CollectionOptions::tenant_field: " + o.tenant_field + " is reserved");
        for (const FieldSpec& f : fields)
            if (f.name == o.tenant_field && f.type != FieldType::Keyword) throw std::invalid_argument("CollectionOptions::tenant_field must be a keyword field");
        add(o.tenant_field, FieldType::Keyword);  // in a dynamic schema too, so that its first value cannot be of another type
    }
    if (strict) o.schema = Schema::strict(std::move(fields));
    else o.schema = Schema::dynamic(std::move(fields));
    return o;
}

void check_unreserved(const Metadata& md) {
    for (const auto& [name, value] : md.fields())
        if (name == kExpiresField || name == kKeyField)
            throw std::invalid_argument("Collection: the metadata field " + name + " is reserved (expiry and string ids)");
}

}  // namespace

Collection::Collection(CollectionOptions options)
    : options_(with_reserved_fields(std::move(options))), bm25_(options_.bm25), metadata_(options_.schema) {
    if (options_.ttl.default_ms < 0) throw std::invalid_argument("TtlOptions::default_ms must not be negative");
    if (options_.dim == 0 && !options_.text && !options_.sparse && options_.vectors.empty())
        throw std::invalid_argument("Collection: no side at all (set dim, text, sparse or vectors)");
    for (std::size_t i = 0; i < options_.vectors.size(); ++i) {
        if (options_.vectors[i].name.empty()) throw std::invalid_argument("CollectionOptions::vectors: a name is empty");
        for (std::size_t j = 0; j < i; ++j)
            if (options_.vectors[i].name == options_.vectors[j].name) throw std::invalid_argument("CollectionOptions::vectors: the name " + options_.vectors[i].name + " appears twice");
    }
    shared_ = make_sides();  // with tenants too, so that settings no tenant could be created with are refused now
    if (!options_.tenant_field.empty()) {
        shared_.reset();
        metadata_.index_field(options_.tenant_field);  // counting and listing a tenant's documents: at once
    }
    checkpoint_time_ = std::chrono::steady_clock::now().time_since_epoch().count();
    const MaintenancePolicy policy = options_.maintenance;
    options_.maintenance = MaintenancePolicy{};
    start_maintenance(policy);  // validates it, and starts the background thread if asked
}

Collection::~Collection() { stop_maintenance(); }  // before any member goes

bool Collection::searching_here() const { return inside(this); }

// ---------------------------------------------------------------- sides

std::shared_ptr<Collection::Sides> Collection::make_sides() const {
    auto s = std::make_shared<Sides>();
    if (options_.dim > 0) s->dense = std::make_unique<HnswIndex>(options_.dim, options_.metric, options_.hnsw);
    if (options_.text) s->text = std::make_unique<SparseIndex>();
    if (options_.sparse) s->sparse = std::make_unique<SparseIndex>();
    for (const VectorField& f : options_.vectors) {
        auto n = std::make_unique<Sides::Named>();
        if (f.multi) n->multi = std::make_unique<MultiVectorIndex>(f.dim, f.metric, f.hnsw);
        else n->single = std::make_unique<HnswIndex>(f.dim, f.metric, f.hnsw);
        s->named.push_back(std::move(n));
    }
    return s;
}

bool Collection::has_side(std::size_t side) const {
    return side == 0 ? options_.dim > 0 : side == 1 ? options_.text : side == 2 ? options_.sparse : side < side_count();
}

/// Reads what a side holds of a document (nothing, if it does not know it).
void Collection::read_side(const Sides& s, std::size_t side, std::uint64_t id, Parts& out) const {
    out.named.resize(options_.vectors.size());
    if (side == 0) out.vector = s.dense->get_vector(id);
    else if (side == 1) out.text = s.text->get_vector(id);
    else if (side == 2) out.sparse = s.sparse->get_vector(id);
    else if (const Sides::Named& n = *s.named[side - 3]; n.multi) out.named[side - 3] = n.multi->get(id);
    else out.named[side - 3] = n.single->get_vector(id);
}

/// Makes a side hold of a document what `parts` says: replaced, or removed. All or nothing.
void Collection::set_side(Sides& s, std::size_t side, std::uint64_t id, const Parts& parts, const HnswIndex::UpsertPlan* plan) const {
    const auto put = [&](auto& index, const auto& part) {
        if (part) (void)index.upsert(id, *part);
        else (void)index.remove(id);
    };
    if (side == 0 && parts.vector && plan) (void)s.dense->upsert(id, *parts.vector, *plan);
    else if (side == 0) put(*s.dense, parts.vector);
    else if (side == 1) put(*s.text, parts.text);
    else if (side == 2) put(*s.sparse, parts.sparse);
    else if (Sides::Named& n = *s.named[side - 3]; n.multi) put(*n.multi, parts.named[side - 3]);
    else put(*n.single, parts.named[side - 3]);
}

std::string Collection::tenant_of(const Metadata& metadata) const {
    if (options_.tenant_field.empty()) return {};
    const auto v = metadata.get(options_.tenant_field);
    if (!v || v->type != FieldType::Keyword || v->s.empty())
        throw std::invalid_argument("Collection: every document needs a tenant: the metadata field " + options_.tenant_field + ", a non-empty string");
    return v->s;
}

std::shared_ptr<Collection::Sides> Collection::find_sides(std::string_view tenant) const {
    if (shared_) return shared_;
    const auto it = tenants_.find(tenant);
    return it == tenants_.end() ? nullptr : it->second;
}

std::vector<std::pair<std::string, std::shared_ptr<Collection::Sides>>> Collection::all_sides() const {
    if (shared_) return {{std::string(), shared_}};  // GCOVR_EXCL_BR_LINE: cleanup of an initializer list
    return {tenants_.begin(), tenants_.end()};
}

std::size_t Collection::field_index(std::string_view name) const {
    for (std::size_t i = 0; i < options_.vectors.size(); ++i)
        if (options_.vectors[i].name == name) return i;
    throw std::invalid_argument("Collection: no vector field named " + std::string(name));
}

const HnswIndex* Collection::dense_index(std::string_view tenant) const {
    const auto lock = read_lock(mutex_, this);
    const auto s = find_sides(tenant);
    return s ? s->dense.get() : nullptr;
}

const HnswIndex* Collection::vector_index(std::string_view field, std::string_view tenant) const {
    const auto lock = read_lock(mutex_, this);
    const auto s = find_sides(tenant);
    for (std::size_t i = 0; s && i < options_.vectors.size(); ++i)
        if (options_.vectors[i].name == field) return s->named[i]->single.get();
    return nullptr;
}

const MultiVectorIndex* Collection::multivector_index(std::string_view field, std::string_view tenant) const {
    const auto lock = read_lock(mutex_, this);
    const auto s = find_sides(tenant);
    for (std::size_t i = 0; s && i < options_.vectors.size(); ++i)
        if (options_.vectors[i].name == field) return s->named[i]->multi.get();
    return nullptr;
}

void Collection::check_changeable() const {
    if (failed_) throw std::runtime_error("Collection: a failed change could not be rolled back; changes are refused until it is reopened");  // GCOVR_EXCL_BR_LINE: needs a second failure while restoring (see apply_upsert)
}

CollectionOptions Collection::options() const {
    const auto lock = read_lock(mutex_, this);
    CollectionOptions o = options_;
    o.schema = metadata_.current_schema();  // as stored now: a dynamic schema gains fields with every new one
    return o;
}

Schema Collection::schema() const {
    const auto lock = read_lock(mutex_, this);
    return metadata_.current_schema();
}

Collection::Runtime Collection::runtime() const {
    const auto lock = read_lock(mutex_, this);
    return {options_.ttl, options_.string_ids};
}

Collection::Prepared Collection::prepare(const Document& d) const { return prepare_keyed(d, std::nullopt, runtime()); }

Collection::Prepared Collection::prepare_keyed(const Document& d, std::optional<std::string_view> key, const Runtime& rt) const {
    if (!replaying_) check_unreserved(d.metadata);  // a logged document carries its reserved fields
    if (d.expires_at && !rt.ttl.enabled) throw std::invalid_argument("Collection: expires_at needs CollectionOptions::ttl.enabled");
    Prepared p;
    p.sides.named.resize(options_.vectors.size());
    if (!d.vector.empty()) {
        if (options_.dim == 0) throw std::invalid_argument("Collection: a vector given, but the collection has no dense side (dim 0)");
        if (d.vector.size() != options_.dim) throw std::invalid_argument("Collection: vector has the wrong dimension");
        for (const float x : d.vector)
            if (!std::isfinite(x)) throw std::invalid_argument("Collection: vector contains NaN or infinity");
            else if (options_.metric == Metric::Hamming && x != 0.0f && x != 1.0f) throw std::invalid_argument("Collection: Hamming vectors must hold only 0 and 1");
        p.parts |= kPartVector;
        p.sides.vector = d.vector;
    }
    if (!d.text.empty()) {
        if (!options_.text) throw std::invalid_argument("Collection: text given, but the collection has no text side");
        p.parts |= kPartText;
        p.text = d.text;
        p.sides.text = bm25_.encode_document(d.text);
    }
    if (!d.sparse.empty() || !d.sparse.values.empty()) {
        if (!options_.sparse) throw std::invalid_argument("Collection: a sparse vector given, but the collection has no sparse side");
        if (d.sparse.indices.size() != d.sparse.values.size()) throw std::invalid_argument("Collection: sparse vector indices and values differ in length");
        std::vector<std::uint32_t> sorted = d.sparse.indices;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) throw std::invalid_argument("Collection: sparse vector repeats a term");
        for (const float w : d.sparse.values)
            if (!std::isfinite(w)) throw std::invalid_argument("Collection: sparse weight is NaN or infinite");
        p.parts |= kPartSparse;
        p.sides.sparse = d.sparse;
    }
    for (const auto& [name, values] : d.vectors) {
        const std::size_t i = field_index(name);
        const VectorField& f = options_.vectors[i];
        if (values.empty() || (f.multi ? values.size() % f.dim != 0 : values.size() != f.dim))
            throw std::invalid_argument("Collection: the vector " + name + " has the wrong dimension");
        if (f.multi && values.size() / f.dim > MultiVectorIndex::kMaxVectors)
            throw std::invalid_argument("Collection: the field " + name + " has more than " + std::to_string(MultiVectorIndex::kMaxVectors) + " vectors");
        for (const float x : values)
            if (!std::isfinite(x)) throw std::invalid_argument("Collection: the vector " + name + " contains NaN or infinity");
            else if (f.metric == Metric::Hamming && x != 0.0f && x != 1.0f) throw std::invalid_argument("Collection: Hamming vectors must hold only 0 and 1");
        p.parts |= kPartNamed;
        p.sides.named[i] = values;
    }
    p.tenant = tenant_of(d.metadata);
    p.metadata = d.metadata;  // checked under the lock: the field table changes with dynamic schemas
    if (rt.ttl.enabled && !replaying_) {  // the expiry time, fixed now, is logged with the document
        if (d.expires_at) p.metadata.set(kExpiresField, *d.expires_at);
        else if (rt.ttl.default_ms > 0) {
            const std::int64_t now = now_ms();
            p.metadata.set(kExpiresField, now + std::min(rt.ttl.default_ms, std::numeric_limits<std::int64_t>::max() - now));  // (a sum going round would be in the past)
        }
    }
    if (key) p.metadata.set(kKeyField, std::string(*key));
    return p;
}

// ---------------------------------------------------------------- changes

void Collection::plan_dense(std::uint64_t id, Prepared& p) const {
    // The dense side's insertion is most of a document's cost: its links are decided here,
    // under the shared lock, so searches run meanwhile; the write lock then only applies them
    // (or, if another change came first, does it all, with the same result).
    if (!p.sides.vector) return;
    const auto lock = read_lock(mutex_, this);
    p.planned = find_sides(p.tenant);
    if (p.planned) p.dense_plan = p.planned->dense->plan_upsert(id, *p.sides.vector);
}

bool Collection::apply_upsert(std::uint64_t id, const Prepared& p) {
    const auto it = slot_of_.find(id);
    const bool existed = it != slot_of_.end();
    // The old parts, to restore the sides if a later step fails.
    Parts old;
    old.named.resize(options_.vectors.size());
    Metadata old_metadata;
    std::shared_ptr<Sides> from;  // where the document is now
    std::string old_tenant;
    if (existed) {
        old_metadata = metadata_.read(it->second);
        old_tenant = tenant_of(old_metadata);
        from = find_sides(old_tenant);
        for (std::size_t s = 0; s < side_count(); ++s)
            if (has_side(s)) read_side(*from, s, id, old);
    }
    const auto holds = [](const Parts& parts, std::size_t s) {
        return s == 0 ? parts.vector.has_value() : s == 1 ? parts.text.has_value() : s == 2 ? parts.sparse.has_value() : parts.named[s - 3].has_value();
    };
    Parts nothing;
    nothing.named.resize(options_.vectors.size());
    NodeId slot = 0;
    if (existed) {
        slot = it->second;
    } else {
        reserve_one_more(id_of_);
        reserve_one_more(live_);
        reserve_one_more(texts_);
        if (!shared_) reserve_one_more(home_);
        slot = free_.empty() ? static_cast<NodeId>(id_of_.size()) : free_.back();
        slot_of_.emplace(id, slot);  // may throw: nothing changed yet
    }
    std::shared_ptr<Sides> to = find_sides(p.tenant);  // where it will be
    bool new_tenant = false;
    std::optional<MetadataStore::WriteUndo> undo;
    std::size_t entered = 0, left = 0;  // sides done where it goes, and where it leaves
    try {
        if (!to) {  // the tenant's first document
            to = make_sides();
            tenants_.emplace(p.tenant, to);
            new_tenant = true;
        }
        const bool moves = from && from != to;
        std::string text = options_.store_text ? p.text : std::string();
        undo = metadata_.write(slot, p.metadata);
        for (; entered < side_count(); ++entered)
            if (holds(p.sides, entered) || (!moves && holds(old, entered)))
                set_side(*to, entered, id, p.sides, p.planned == to ? &p.dense_plan : nullptr);
        for (; moves && left < side_count(); ++left)
            if (holds(old, left)) set_side(*from, left, id, nothing, nullptr);
        // Nothing below throws (reserved above, or swaps).
        if (!existed) {
            if (slot == id_of_.size()) {
                id_of_.push_back(id);
                live_.push_back(1);
                texts_.emplace_back();
                if (!shared_) home_.push_back(nullptr);
            } else {
                free_.pop_back();
                id_of_[slot] = id;
                live_[slot] = 1;
            }
        }
        texts_[slot].swap(text);
        if (!shared_) home_[slot] = to.get();
        ++to->documents;
        if (existed) {  // churn: a vector replaced or dropped (additions do not damage a graph)
            --from->documents;
            count_churn(*from, old);
            if (from->documents == 0 && !shared_) tenants_.erase(tenants_.find(old_tenant));  // its last document moved away  GCOVR_EXCL_BR_LINE: only documents with tenants move
        }
    } catch (...) {
        try {  // restore the sides already changed, newest first
            const bool moves = from && from != to;
            while (left > 0)
                if (--left; holds(old, left)) set_side(*from, left, id, old, nullptr);  // GCOVR_EXCL_BR_LINE: which side runs out of memory
            while (entered > 0)
                if (--entered; holds(p.sides, entered) || (!moves && holds(old, entered))) set_side(*to, entered, id, moves ? nothing : old, nullptr);  // GCOVR_EXCL_BR_LINE: which side runs out of memory
            if (undo) {
                metadata_.undo_write(slot, *undo);
                if (existed) (void)metadata_.write(slot, old_metadata);
            }
        } catch (...) {
            failed_ = true;  // GCOVR_EXCL_LINE: needs a second failure while restoring; the sides may disagree, so changes are refused until reopened
        }
        if (new_tenant) tenants_.erase(tenants_.find(p.tenant));
        if (!existed) slot_of_.erase(id);
        throw;
    }
    return !existed;
}

void Collection::count_churn(Sides& s, const Parts& old) const {
    const auto add = [](Churn& c, std::size_t vectors) { c.upkeep += vectors, c.rebuild += vectors; };
    if (old.vector) add(s.churn, 1);
    for (std::size_t i = 0; i < old.named.size(); ++i)
        if (old.named[i]) add(s.named[i]->churn, old.named[i]->size() / options_.vectors[i].dim);
}

void Collection::release_slot(NodeId slot) {
    metadata_.clear(slot);
    std::string().swap(texts_[slot]);
    live_[slot] = 0;
    if (!shared_) home_[slot] = nullptr;
    free_.push_back(slot);
}

bool Collection::apply_remove(std::uint64_t id) {
    const auto it = slot_of_.find(id);
    if (it == slot_of_.end()) return false;  // an ID given twice
    const NodeId slot = it->second;
    reserve_one_more(free_);
    Sides& s = home(slot);
    const std::string tenant = shared_ ? std::string() : tenant_of(metadata_.read(slot));  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    // Memory can run out while a side forgets the document: those before it get it back.
    Parts old, nothing;
    nothing.named.resize(options_.vectors.size());
    old.named.resize(options_.vectors.size());
    std::size_t side = 0;
    try {
        for (; side < side_count(); ++side)
            if (has_side(side)) {
                read_side(s, side, id, old);
                set_side(s, side, id, nothing, nullptr);
            }
    } catch (...) {
        try {
            while (side > 0)
                if (--side; has_side(side)) set_side(s, side, id, old, nullptr);  // GCOVR_EXCL_BR_LINE: which side runs out of memory
        } catch (...) {
            failed_ = true;  // GCOVR_EXCL_LINE: needs a second failure while restoring (see apply_upsert)
        }
        throw;
    }
    count_churn(s, old);
    release_slot(slot);
    slot_of_.erase(it);
    if (--s.documents == 0 && !shared_) tenants_.erase(tenants_.find(tenant));  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    return true;
}

bool Collection::write(std::uint64_t id, Prepared& p, bool may_replace, const std::string_view* key, const std::string* only) {
    plan_dense(id, p);
    const auto lock = write_lock(mutex_, this);
    check_changeable();
    if (const auto it = slot_of_.find(id); it != slot_of_.end()) {
        const Metadata stored = metadata_.read(it->second);
        if (only && tenant_of(stored) != *only) throw std::invalid_argument("Collection: id " + std::to_string(id) + " is another tenant's document");  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        if (key) {
            const auto v = stored.get(kKeyField);
            if (v && v->s != *key) throw std::invalid_argument("Collection: key \"" + std::string(*key) + "\" has the same id as key \"" + v->s + "\"");  // GCOVR_EXCL_BR_LINE: needs a 64-bit hash collision between two keys
        }
        if (!may_replace && key) throw std::invalid_argument("Collection: duplicate key \"" + std::string(*key) + "\"");
        if (!may_replace) throw std::invalid_argument("Collection: duplicate id " + std::to_string(id));
    }
    metadata_.validate(p.metadata);
    const ChangeLog::Scope logged(log_, log_.begin(walop::kDocument, [&] { return p.logged(id, options_.vectors); }));
    return apply_upsert(id, p);
}

void Collection::add(std::uint64_t id, const Document& document) {
    detail::Timed timed(observed_, "add");
    Prepared p = prepare(document);
    (void)write(id, p, false, nullptr, nullptr);
}

bool Collection::upsert(std::uint64_t id, const Document& document) {
    detail::Timed timed(observed_, "upsert");
    Prepared p = prepare(document);
    return write(id, p, true, nullptr, nullptr);
}

bool Collection::remove(std::uint64_t id) {
    detail::Timed timed(observed_, "remove");
    const std::uint64_t one[1] = {id};
    return (timed.items = remove_some(one, nullptr)) == 1;
}

std::size_t Collection::remove_batch(std::span<const std::uint64_t> ids) {
    detail::Timed timed(observed_, "remove_batch");
    return timed.items = remove_some(ids, nullptr);
}

/// Tenants whose every document is in `known` are forgotten whole: their indexes dropped,
/// not emptied one document at a time. Takes those documents out of `known`; returns how many.
/// Fails, if at all, before changing anything.
std::size_t Collection::forget_tenants(std::vector<std::uint64_t>& known) {
    std::unordered_map<const Sides*, std::size_t> leaving;
    std::unordered_set<std::uint64_t> seen;
    for (const std::uint64_t id : known)
        if (seen.insert(id).second) ++leaving[home_[slot_of_.at(id)]];
    std::vector<decltype(tenants_)::iterator> gone;
    std::unordered_set<const Sides*> whole;
    for (auto it = tenants_.begin(); it != tenants_.end(); ++it)
        if (const auto n = leaving.find(it->second.get()); n != leaving.end() && n->second == it->second->documents) {
            gone.push_back(it);
            whole.insert(it->second.get());
        }
    if (gone.empty()) return 0;
    free_.reserve(free_.size() + known.size());
    std::size_t n = 0;
    std::erase_if(known, [&](std::uint64_t id) {  // nothing from here on can fail
        const auto it = slot_of_.find(id);
        if (it == slot_of_.end()) return true;  // listed twice
        if (!whole.count(home_[it->second])) return false;
        release_slot(it->second);
        slot_of_.erase(it);
        ++n;
        return true;
    });
    for (const auto& it : gone) tenants_.erase(it);
    return n;
}

std::size_t Collection::remove_some(std::span<const std::uint64_t> ids, const std::string* only, const std::string_view* key, const Filter* still) {
    const auto lock = write_lock(mutex_, this);
    check_changeable();
    const std::shared_ptr<Sides> mine = only ? find_sides(*only) : nullptr;
    if (only && !mine) return 0;
    std::vector<std::uint64_t> known;
    std::optional<CompiledFilter> compiled;
    if (still && !ids.empty()) compiled.emplace(*still, metadata_);
    for (const std::uint64_t id : ids) {
        const auto it = slot_of_.find(id);
        if (it == slot_of_.end() || (mine && &home(it->second) != mine.get())) continue;
        if (compiled && !compiled->matches(it->second)) continue;  // GCOVR_EXCL_BR_LINE: changed meanwhile (a race between the two locks)
        if (key) {
            const auto v = metadata_.read(it->second).get(kKeyField);
            if (!v || v->s != *key) continue;  // another key's document: never removed by mistake
        }
        known.push_back(id);
    }
    if (known.empty()) return 0;
    const ChangeLog::Scope logged(log_, log_.begin(walop::kDocumentRemove, [&] { return walop::encode_ids(known); }));
    const MetadataStore::BulkRemoval bulk(metadata_, known.size());
    const std::vector<std::uint64_t> asked = known;
    try {
        std::size_t n = shared_ ? 0 : forget_tenants(known);
        for (const std::uint64_t id : known) n += apply_remove(id);
        return n;
    } catch (...) {
        // Out of memory at one document: it stays whole, those before it are gone. The log says so
        // too, or opening the directory again would bring them back.
        if (std::any_of(asked.begin(), asked.end(), [&](std::uint64_t id) { return !slot_of_.count(id); }))
            log_.record_part(walop::kDocumentRemove, [&] {
                std::vector<std::uint64_t> gone;
                for (const std::uint64_t id : asked)
                    if (!slot_of_.count(id)) gone.push_back(id);
                return walop::encode_ids(gone);
            });
        throw;
    }
}

std::vector<NodeId> Collection::matching(const Filter& filter) const {
    const CompiledFilter compiled(filter, metadata_);
    std::vector<NodeId> out;
    if (const auto rows = compiled.candidates()) {  // posting lists: only rows that can match
        for (const NodeId n : *rows)
            if (n < id_of_.size() && live_[n] && compiled.matches(n)) out.push_back(n);  // GCOVR_EXCL_BR_LINE: posting lists hold live rows only
        return out;
    }
    std::vector<std::uint8_t> match;  // every row: the filter a column at a time
    compiled.matches_all(static_cast<NodeId>(id_of_.size()), match);
    for (NodeId n = 0; n < id_of_.size(); ++n)
        if (live_[n] && match[n]) out.push_back(n);
    return out;
}

std::size_t Collection::remove_where(const Filter& filter) {
    detail::Timed timed(observed_, "remove_where");
    std::vector<std::uint64_t> ids;
    {
        const auto lock = read_lock(mutex_, this);
        for (const NodeId n : matching(filter)) ids.push_back(id_of_[n]);
    }
    // Resolved under a shared lock, removed under a later exclusive one: a document added meanwhile
    // that matches stays (as if it came after), one removed meanwhile is skipped, and so is one
    // changed meanwhile that matches no longer (checked again: an upsert or a renewed expiry wins).
    return timed.items = remove_some(ids, nullptr, nullptr, &filter);
}

/// A document stays its tenant's: changing the field would leave it in the wrong indexes.
void Collection::check_tenant_unchanged(const Metadata& changes, std::span<const NodeId> slots) const {
    if (options_.tenant_field.empty()) return;
    for (const auto& [name, value] : changes.fields()) {
        if (name != options_.tenant_field) continue;
        for (const NodeId n : slots)
            if (!value || value->type != FieldType::Keyword || tenant_of(metadata_.read(n)) != value->s)  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
                throw std::invalid_argument("Collection: the tenant field " + options_.tenant_field + " cannot be changed on its own; upsert the document to move it");
    }
}

bool Collection::set_metadata(std::uint64_t id, const Metadata& metadata) { return change_metadata(id, metadata, nullptr); }

bool Collection::change_metadata(std::uint64_t id, const Metadata& metadata, const std::string* only) {
    detail::Timed timed(observed_, "set_metadata");
    if (!replaying_) check_unreserved(metadata);
    const auto lock = write_lock(mutex_, this);
    check_changeable();
    const auto it = slot_of_.find(id);
    if (it == slot_of_.end()) return timed.none();
    if (only && tenant_of(metadata_.read(it->second)) != *only) return timed.none();  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    metadata_.validate(metadata);
    check_tenant_unchanged(metadata, std::span<const NodeId>(&it->second, 1));
    const ChangeLog::Scope logged(log_, log_.begin(walop::kDocumentMetadata, [&] {
        return walop::encode_set_metadata(std::span<const std::uint64_t>(&id, 1), metadata);
    }));
    metadata_.update(it->second, metadata);
    return true;
}

std::size_t Collection::set_metadata_where(const Filter& filter, const Metadata& changes) {
    detail::Timed timed(observed_, "set_metadata_where");
    if (!replaying_) check_unreserved(changes);
    const auto lock = write_lock(mutex_, this);
    check_changeable();
    metadata_.validate(changes);
    const std::vector<NodeId> slots = matching(filter);
    if (slots.empty()) return timed.items = 0;
    check_tenant_unchanged(changes, slots);
    std::vector<std::uint64_t> ids;
    for (const NodeId n : slots) ids.push_back(id_of_[n]);
    const ChangeLog::Scope logged(log_, log_.begin(walop::kDocumentMetadata, [&] { return walop::encode_set_metadata(ids, changes); }));
    MetadataStore staged = metadata_;  // all or nothing
    for (const NodeId n : slots) staged.update(n, changes);
    metadata_ = std::move(staged);
    return timed.items = slots.size();
}

// ---------------------------------------------------------------- reading

bool Collection::contains(std::uint64_t id) const {
    const auto lock = read_lock(mutex_, this);
    const auto it = slot_of_.find(id);
    return it != slot_of_.end() && !expired(it->second);
}

std::size_t Collection::size() const {
    const auto lock = read_lock(mutex_, this);
    return slot_of_.size();
}

std::vector<std::string> Collection::payload_indexes() const {
    const auto lock = read_lock(mutex_, this);
    return metadata_.indexed_fields();
}

void Collection::create_payload_index(std::string_view field) {
    const auto lock = write_lock(mutex_, this);
    const ChangeLog::Scope logged(log_, log_.begin(walop::kCreatePayloadIndex, [&] { return walop::encode_field(field); }));
    metadata_.index_field(field);
}

std::vector<FacetResult> Collection::facets(const std::vector<FacetRequest>& requests, const std::optional<Filter>& filter) const {
    const auto lock = read_lock(mutex_, this);
    const std::optional<Filter> alive = alive_filter();  // expiry: expired documents are never counted
    if (filter && alive) return count_facets(metadata_, requests, matching(*filter && *alive));
    if (filter || alive) return count_facets(metadata_, requests, matching(filter ? *filter : *alive));  // counts include expired rows: read them
    const std::function<std::vector<NodeId>()> all_live = [&] {
        std::vector<NodeId> slots;
        for (NodeId n = 0; n < id_of_.size(); ++n)
            if (live_[n]) slots.push_back(n);
        return slots;
    };
    std::size_t live = 0;
    for (NodeId n = 0; n < id_of_.size(); ++n) live += live_[n] ? 1 : 0;
    return count_facets(metadata_, requests, live, all_live);
}

std::vector<FacetResult> Collection::facets_for(std::span<const std::uint64_t> ids, const std::vector<FacetRequest>& requests) const { return count_these(ids, requests, nullptr); }

std::vector<FacetResult> Collection::count_these(std::span<const std::uint64_t> ids, const std::vector<FacetRequest>& requests, const std::string* only) const {
    const auto lock = read_lock(mutex_, this);
    std::vector<NodeId> slots;
    std::unordered_set<std::uint64_t> seen;
    const std::shared_ptr<Sides> mine = only ? find_sides(*only) : nullptr;
    for (const std::uint64_t id : ids)
        if (seen.insert(id).second)
            if (const auto it = slot_of_.find(id); it != slot_of_.end() && !expired(it->second) && (!only || &home(it->second) == mine.get())) slots.push_back(it->second);
    return count_facets(metadata_, requests, slots);
}

std::size_t Collection::count_where(const Filter& filter) const {
    const auto lock = read_lock(mutex_, this);
    const std::optional<Filter> alive = alive_filter();
    return matching(alive ? filter && *alive : filter).size();
}

std::optional<DocumentRecord> Collection::get(std::uint64_t id) const {
    const auto lock = read_lock(mutex_, this);
    const auto it = slot_of_.find(id);
    if (it == slot_of_.end() || expired(it->second)) return std::nullopt;
    return record_unlocked(it->second, true, true, true);
}

DocumentRecord Collection::record_unlocked(NodeId slot, bool vectors, bool text, bool metadata) const {
    DocumentRecord r;
    r.id = id_of_[slot];
    if (vectors) {
        const Sides& s = home(slot);
        Parts parts;
        for (std::size_t side = 0; side < side_count(); ++side)
            if (side != 1 && has_side(side)) read_side(s, side, r.id, parts);  // (the text side holds terms, not the text)
        r.vector = std::move(parts.vector);
        r.sparse = std::move(parts.sparse);
        for (std::size_t i = 0; i < parts.named.size(); ++i)
            if (parts.named[i]) r.vectors.emplace(options_.vectors[i].name, std::move(*parts.named[i]));
    }
    if (text) r.text = texts_[slot];
    r.metadata = metadata_.read(slot);
    fill_reserved(r.metadata, r.key, &r.expires_at);  // the key and expiry time come back either way
    if (!metadata) r.metadata = Metadata();
    return r;
}

CollectionPage Collection::scan(const CollectionScanOptions& options) const {
    const auto lock = read_lock(mutex_, this);
    if (options.limit == 0) throw std::invalid_argument("scan: limit must be at least 1");
    const std::optional<Filter> alive = alive_filter();  // expiry: expired documents are never listed
    std::optional<Filter> filter = options.filter;
    if (alive) filter = filter ? *filter && *alive : *alive;
    // Every candidate after the cursor; then the `limit` smallest IDs, in order.
    std::vector<std::pair<std::uint64_t, NodeId>> candidates;
    auto consider = [&](NodeId n) {
        if (!options.after || id_of_[n] > *options.after) candidates.emplace_back(id_of_[n], n);
    };
    if (filter) {
        for (const NodeId n : matching(*filter)) consider(n);  // throws for an unknown field under a strict schema
    } else {
        for (NodeId n = 0; n < id_of_.size(); ++n)
            if (live_[n]) consider(n);
    }
    const bool more = candidates.size() > options.limit;
    if (more) {
        std::nth_element(candidates.begin(), candidates.begin() + std::ptrdiff_t(options.limit), candidates.end());
        candidates.resize(options.limit);
    }
    std::sort(candidates.begin(), candidates.end());
    CollectionPage page;
    page.documents.reserve(candidates.size());
    for (const auto& [id, n] : candidates)
        page.documents.push_back(record_unlocked(n, options.with_vectors, options.with_text, options.with_metadata));
    if (more) page.next = page.documents.back().id;
    return page;
}

void Collection::check_scope(const CollectionSearchOptions& o) const {
    if (options_.tenant_field.empty() && (o.tenant || o.all_tenants))
        throw std::invalid_argument("CollectionSearchOptions: the collection has no tenants (CollectionOptions::tenant_field)");
    if (!options_.tenant_field.empty() && o.tenant.has_value() == o.all_tenants)
        throw std::invalid_argument("CollectionSearchOptions: say whose documents to search: either tenant or all_tenants");
}

void Collection::check_query(const CollectionQuery& q, const CollectionSearchOptions& o) const {
    check_scope(o);
    const bool use_vector = !q.vector.empty(), use_text = !q.text.empty(), use_sparse = !q.sparse.empty() || !q.sparse.values.empty();
    if (!use_vector && !use_text && !use_sparse && q.vectors.empty()) throw std::invalid_argument("Collection::search: the query has no vector, text, sparse vector or named vector");
    if (use_vector && options_.dim == 0) throw std::invalid_argument("Collection::search: a vector query, but the collection has no dense side");
    if (use_text && !options_.text) throw std::invalid_argument("Collection::search: a text query, but the collection has no text side");
    if (use_sparse && !options_.sparse) throw std::invalid_argument("Collection::search: a sparse query, but the collection has no sparse side");
    HybridOptions check;
    check.fusion = o.fusion;
    check.rrf_k = o.rrf_k;
    check.dense_weight = o.vector_weight;
    check.sparse_weight = std::max(o.text_weight, o.sparse_weight);
    (void)fuse({}, {}, 0, check);  // validates rrf_k and weights
    if (!(o.text_weight >= 0) || !(o.sparse_weight >= 0) || !std::isfinite(o.text_weight) || !std::isfinite(o.sparse_weight))
        throw std::invalid_argument("CollectionSearchOptions: weights must be finite and non-negative");
    for (const auto& [name, values] : q.vectors) {
        const VectorField& f = options_.vectors[field_index(name)];
        if (values.empty() || (f.multi ? values.size() % f.dim != 0 : values.size() != f.dim))
            throw std::invalid_argument("Collection::search: the query of " + name + " has the wrong dimension");
        for (const float x : values)
            if (!std::isfinite(x)) throw std::invalid_argument("Collection::search: the query of " + name + " contains NaN or infinity");
    }
    for (const auto& [name, weight] : o.vector_weights) {
        (void)field_index(name);
        if (!(weight >= 0) || !std::isfinite(weight)) throw std::invalid_argument("CollectionSearchOptions: weights must be finite and non-negative");
    }
    // What the sides would refuse, refused before any is asked: an empty collection (or one
    // without documents of that tenant) asks none.
    if (use_vector) {
        PreparedVector checked(stored_dim(options_.hnsw.quantization, options_.metric, options_.dim));
        prepare_truncated(checked, q.vector, options_.dim, options_.metric);
    }
    if (use_sparse) (void)SparseIndex::normalized(q.sparse);
    if (o.modifiers && !o.modifiers->empty()) o.modifiers->validate();
    if (o.diversity && !(*o.diversity >= 0.0 && *o.diversity <= 1.0)) throw std::invalid_argument("CollectionSearchOptions::diversity must be in [0, 1]");
    if (o.diversity && options_.dim == 0) throw std::invalid_argument("CollectionSearchOptions::diversity needs a dense side (the documents' vectors)");
    if (o.target_recall && !(*o.target_recall > 0 && *o.target_recall <= 1)) throw std::invalid_argument("CollectionSearchOptions::target_recall must be above 0 and at most 1");
}

std::vector<CollectionHit> Collection::search(const CollectionQuery& q, std::size_t k, const CollectionSearchOptions& o) const {
    detail::Timed timed(observed_, "search");
    timed.event.k = k;
    check_query(q, o);
    const auto lock = read_lock(mutex_, this);
    const Searching guard(this);
    auto hits = search_unlocked(q, k, o, nullptr, timed ? &timed.event.stats.emplace() : nullptr);
    timed.event.results = hits.size();
    return hits;
}

std::vector<CollectionHit> Collection::search_unlocked(const CollectionQuery& q, std::size_t k, const CollectionSearchOptions& o,
                                                       const std::vector<std::uint64_t>* among, SearchStats* work) const {
    const bool use_vector = !q.vector.empty(), use_text = !q.text.empty(), use_sparse = !q.sparse.empty() || !q.sparse.values.empty();
    if (o.stopped_early) *o.stopped_early = false;
    // The filter runs on the collection's metadata, for every side, as a predicate. Compiled even if there
    // is nothing to search: a field or type the schema does not have is refused all the same.
    std::optional<CompiledFilter> compiled;
    const std::optional<Filter> alive = alive_filter();  // expiry: expired documents are never found
    if (o.filter && alive) compiled.emplace(*o.filter && *alive, metadata_);
    else if (o.filter) compiled.emplace(*o.filter, metadata_);
    else if (alive) compiled.emplace(*alive, metadata_);
    if (k == 0 || slot_of_.empty()) return {};
    std::vector<std::pair<std::string, std::shared_ptr<Sides>>> scope;  // whose indexes to search
    if (!o.tenant) scope = all_sides();
    else if (const auto s = find_sides(*o.tenant)) scope.push_back({*o.tenant, s});
    else return {};  // no documents
    SearchOptions side;
    if (compiled || o.predicate) {
        side.predicate = [&](std::uint64_t id) {
            if (compiled) {
                const auto it = slot_of_.find(id);
                if (it == slot_of_.end() || !compiled->matches(it->second)) return false;  // GCOVR_EXCL_BR_LINE: the sides hold collection documents only
            }
            return !o.predicate || o.predicate(id);
        };
    }
    side.deadline = o.deadline;
    side.cancel = o.cancel;
    if (among) side.among = *among;  // every side scores only these documents, exactly
    const std::size_t depth = std::max<std::size_t>(o.candidates ? o.candidates : default_pool(k), o.modifiers && !o.modifiers->empty() ? o.modifiers->pool_for(k) : 0);
    struct List {
        std::vector<SearchResult> results;
        double weight;
        std::size_t which;  // the side: 0 vector, 1 text, 2 sparse, then the named vectors
    };
    std::vector<List> lists;
    const std::size_t ef = o.ef ? o.ef : options_.ef ? std::max(options_.ef, depth) : std::max<std::size_t>(depth, 64);
    bool stopped = false, graphs = false;
    // One list per side the query uses: each tenant's best, merged, where several are searched.
    const auto run = [&](std::size_t which, double weight, auto&& search_side) {
        List l{{}, weight, which};
        for (const auto& [name, sides] : scope) {
            SearchStats st;  // each side reports whether a deadline or cancel stopped it
            SearchOptions with_stats = side;
            with_stats.stats = &st;
            auto results = search_side(*sides, with_stats);
            stopped = stopped || st.stopped_early;
            if (work) {  // observed: what all sides did together; how, as the first graph did it
                const std::size_t visited = work->nodes_visited + st.nodes_visited, distances = work->distance_computations + st.distance_computations;
                if (!std::exchange(graphs, graphs || st.ef != 0) && (st.ef != 0 || work->strategy == Strategy::Auto)) *work = st;
                work->nodes_visited = visited;
                work->distance_computations = distances;
                work->stopped_early = stopped;
            }
            if (scope.size() == 1) l.results = std::move(results);
            else l.results.insert(l.results.end(), results.begin(), results.end());
        }
        if (scope.size() > 1) keep_first(l.results, depth, NearestFirst());
        lists.push_back(std::move(l));
    };
    const auto graph = [&](const HnswIndex& index, const std::vector<float>& query, SearchOptions& so) {
        so.target_recall = o.target_recall;
        return index.search(query, depth, ef, so);
    };
    if (use_vector) run(0, o.vector_weight, [&](const Sides& s, SearchOptions& so) { return graph(*s.dense, q.vector, so); });
    if (use_text) run(1, o.text_weight, [&](const Sides& s, SearchOptions& so) { return s.text->search(bm25_.encode_query(q.text, *s.text), depth, so); });
    if (use_sparse) run(2, o.sparse_weight, [&](const Sides& s, SearchOptions& so) { return s.sparse->search(q.sparse, depth, so); });
    for (std::size_t i = 0; i < options_.vectors.size(); ++i) {  // in the fields' order, whatever the query's
        const auto it = q.vectors.find(options_.vectors[i].name);
        if (it == q.vectors.end()) continue;
        const auto w = o.vector_weights.find(it->first);
        run(3 + i, w == o.vector_weights.end() ? 1.0 : w->second, [&](const Sides& s, SearchOptions& so) {
            return s.named[i]->multi ? s.named[i]->multi->search(it->second, depth, so) : graph(*s.named[i]->single, it->second, so);
        });
    }
    if (o.stopped_early) *o.stopped_early = stopped;
    // Fusion over any number of lists, as fuse() does for two: candidates as light records
    // (ranked, re-scored and ordered as such); full hits only for those returned.
    struct Fused {
        std::uint64_t id;
        double score = 0;
        double base = 0;                       // before modifiers
        std::size_t row = 0;                   // its places in the lists, in `places`
    };
    struct Place {
        std::uint32_t rank = 0;  // 1-based; 0: not in that list
        float distance = 0;      // as the list has it
    };
    std::vector<Place> places;  // of each candidate, one per list
    std::vector<Fused> fused;
    std::unordered_map<std::uint64_t, std::uint32_t> at;  // ID -> its record
    std::size_t total = 0;
    for (const List& l : lists) total += l.results.size();
    fused.reserve(total);
    at.reserve(total);
    for (const List& l : lists) {
        for (std::size_t i = 0; i < l.results.size(); ++i) {
            const auto [it, fresh] = at.try_emplace(l.results[i].id, static_cast<std::uint32_t>(fused.size()));
            if (fresh) {
                fused.push_back(Fused{l.results[i].id, 0, 0, places.size()});
                places.resize(places.size() + lists.size());
            }
            Fused& h = fused[it->second];
            double part = 0;
            if (o.fusion == Fusion::Rrf) part = l.weight / (o.rrf_k + double(i + 1));
            else {
                const double hi = -double(l.results.front().distance), lo = -double(l.results.back().distance);
                part = l.weight * (hi == lo ? 1.0 : (-double(l.results[i].distance) - lo) / (hi - lo));
            }
            h.score += part;
            places[h.row + std::size_t(&l - lists.data())] = {static_cast<std::uint32_t>(i + 1), l.results[i].distance};
        }
    }
    const bool modified = o.modifiers && !o.modifiers->empty();
    if (modified) {  // opt-in: every fused candidate re-scored by its metadata
        for (Fused& h : fused) {
            h.base = h.score;
            h.score = o.modifiers->apply(h.score, metadata_.read(slot_of_.at(h.id)));
        }
    }
    const std::size_t n = std::min(k, fused.size());
    if (o.diversity) {  // opt-in: maximal marginal relevance over every fused candidate
        std::sort(fused.begin(), fused.end(), BestScoreFirst());
        std::vector<double> relevance(fused.size());
        std::vector<std::optional<std::vector<float>>> vectors(fused.size());
        for (std::size_t i = 0; i < fused.size(); ++i) {
            relevance[i] = fused[i].score;
            vectors[i] = home(slot_of_.at(fused[i].id)).dense->get_vector(fused[i].id);
        }
        const std::vector<std::size_t> order = mmr_order(relevance, vectors, n, *o.diversity);
        std::vector<Fused> chosen;
        chosen.reserve(order.size());
        for (const std::size_t i : order) chosen.push_back(fused[i]);
        fused.swap(chosen);
    } else {
        keep_first(fused, k, BestScoreFirst());
    }
    std::vector<CollectionHit> out(fused.size());
    for (std::size_t i = 0; i < fused.size(); ++i) {
        const Fused& f = fused[i];
        CollectionHit& h = out[i];
        h.id = f.id;
        h.score = f.score;
        if (modified) h.base_score = f.base;
        for (std::size_t j = 0; j < lists.size(); ++j) {
            const Place& p = places[f.row + j];
            if (p.rank == 0) continue;
            switch (lists[j].which) {
                case 0: h.vector_rank = p.rank, h.vector_distance = p.distance; break;
                case 1: h.text_rank = p.rank, h.text_score = -p.distance; break;
                case 2: h.sparse_rank = p.rank, h.sparse_score = -p.distance; break;
                default: h.vectors.emplace(options_.vectors[lists[j].which - 3].name, std::pair<std::size_t, float>(p.rank, p.distance));
            }
        }
    }
    for (CollectionHit& h : out) {
        const NodeId slot = slot_of_.at(h.id);
        if (o.with_metadata || options_.string_ids) {
            Metadata md = metadata_.read(slot);
            fill_reserved(md, h.key, nullptr);
            if (o.with_metadata) h.metadata = std::move(md);
        }
        if (o.with_text) h.text = texts_[slot];
    }
    return out;
}

std::vector<CollectionHit> Collection::recommend(const Recommend& r, std::size_t k, const CollectionSearchOptions& o) const {
    detail::Timed timed(observed_, "recommend");
    timed.event.k = k;
    if (r.positive.empty()) throw std::invalid_argument("recommend: give at least one positive example");
    if (options_.dim == 0) throw std::invalid_argument("recommend: the collection has no vectors");
    check_scope(o);
    std::unordered_set<std::uint64_t> examples(r.positive.begin(), r.positive.end());
    for (const std::uint64_t id : r.negative)  // the set holds the positives so far
        if (examples.count(id))
            throw std::invalid_argument("recommend: document " + std::to_string(id) + " is both a positive and a negative example");
    examples.insert(r.negative.begin(), r.negative.end());
    const auto lock = read_lock(mutex_, this);
    const Searching guard(this);
    const auto mine = o.tenant ? find_sides(*o.tenant) : nullptr;  // examples from the documents searched only
    // The examples' vectors, read with the search under one lock; averaged in double.
    const std::size_t d = options_.dim;
    auto average = [&](const std::vector<std::uint64_t>& ids) {
        std::vector<double> sum(d, 0.0);
        for (const std::uint64_t id : ids) {
            const auto it = slot_of_.find(id);
            if (it == slot_of_.end() || expired(it->second) || (o.tenant && &home(it->second) != mine.get())) throw std::invalid_argument("recommend: unknown document " + std::to_string(id));
            const DocumentRecord rec = record_unlocked(it->second, true, false, false);
            if (!rec.vector) throw std::invalid_argument("recommend: document " + std::to_string(id) + " has no vector");
            double norm = 0;
            for (const float x : *rec.vector) norm += double(x) * x;
            norm = std::sqrt(norm);
            const double scale = options_.metric == Metric::Cosine && norm > 0 ? 1.0 / norm : 1.0;  // cosine: each example counts alike
            for (std::size_t j = 0; j < d; ++j) sum[j] += double((*rec.vector)[j]) * scale;
        }
        for (double& x : sum) x /= double(ids.size());
        return sum;
    };
    const std::vector<double> pos = average(r.positive);
    const std::vector<double> neg = r.negative.empty() ? std::vector<double>{} : average(r.negative);
    CollectionQuery q;
    q.vector.resize(d);
    for (std::size_t j = 0; j < d; ++j) {
        const double v = neg.empty() ? pos[j] : 2.0 * pos[j] - neg[j];  // away from the negatives
        constexpr double kMax = double(std::numeric_limits<float>::max());
        q.vector[j] = static_cast<float>(std::clamp(v, -kMax, kMax));  // finite: 2 max - (-max) would overflow a float
        if (options_.metric == Metric::Hamming) q.vector[j] = v > 0.5 ? 1.0f : 0.0f;  // each bit by majority
    }
    check_query(q, o);
    // The examples take places in the ranking: ask for that many more, then drop them.
    const std::size_t wanted = k > std::numeric_limits<std::size_t>::max() - examples.size() ? std::numeric_limits<std::size_t>::max() : k + examples.size();
    std::vector<CollectionHit> hits = search_unlocked(q, wanted, o, nullptr, timed ? &timed.event.stats.emplace() : nullptr);
    std::erase_if(hits, [&](const CollectionHit& h) { return examples.count(h.id) != 0; });
    if (hits.size() > k) hits.resize(k);
    timed.event.results = hits.size();
    return hits;
}

std::vector<CollectionGroup> Collection::search_groups(const CollectionQuery& q, const GroupBy& g, const CollectionSearchOptions& o) const {
    detail::Timed timed(observed_, "search_groups");
    timed.event.k = g.groups;
    if (g.field.empty()) throw std::invalid_argument("search_groups: the field name is empty");
    check_query(q, o);
    const auto lock = read_lock(mutex_, this);
    const Searching guard(this);
    if (o.filter) (void)CompiledFilter(*o.filter, metadata_);  // refused even if nothing is searched below
    const auto f = metadata_.find_field(g.field);
    if (!f) {
        if (metadata_.current_schema().mode() == SchemaMode::Strict) throw std::invalid_argument("search_groups: unknown field " + g.field);
        return {};  // a dynamic schema: no document holds it yet
    }
    const FieldType type = metadata_.field_type(*f);
    if (type != FieldType::Keyword && type != FieldType::Int && type != FieldType::Bool)
        throw std::invalid_argument("search_groups: group by a keyword, integer or boolean field (" + g.field + " is not)");
    if (g.groups == 0 || g.per_group == 0 || slot_of_.empty()) return {};
    const std::size_t cap = g.max_candidates ? std::min(g.max_candidates, slot_of_.size()) : slot_of_.size();
    std::size_t fetch = std::min(cap, std::max<std::size_t>(16, saturating_mul(saturating_mul(g.groups, g.per_group), 2)));
    // Without a cap, the search widens only until the groups are found; each group not yet
    // full then gets its hits from a search restricted to its value. Widening until every
    // group was full could mean ranking the whole collection, again and again (about one
    // group-by a second at 300,000 documents). With a cap, groups and hits come from the best
    // `cap` documents only, as documented.
    const bool fill = g.max_candidates == 0 && g.per_group > 1;
    bool exhausted = false;
    std::vector<CollectionGroup> out;
    while (true) {
        const std::vector<CollectionHit> hits = search_unlocked(q, fetch, o);
        out.clear();
        std::unordered_map<std::uint64_t, std::size_t> where;  // a value's group, by position
        for (const CollectionHit& h : hits) {
            const NodeId slot = slot_of_.at(h.id);
            if (!metadata_.has(*f, slot)) continue;  // without the field: in no group
            const std::uint64_t key = type == FieldType::Int    ? static_cast<std::uint64_t>(metadata_.int_at(*f, slot))
                                      : type == FieldType::Bool ? std::uint64_t(metadata_.bool_at(*f, slot))
                                                                : std::uint64_t(metadata_.keyword_at(*f, slot));
            auto it = where.find(key);
            if (it == where.end()) {
                if (out.size() == g.groups) continue;  // a value beyond the groups wanted
                it = where.emplace(key, out.size()).first;
                out.push_back({type == FieldType::Int    ? Value::of_int(metadata_.int_at(*f, slot))
                               : type == FieldType::Bool ? Value::of_bool(metadata_.bool_at(*f, slot))
                                                         : Value::of_keyword(metadata_.string_at(metadata_.keyword_at(*f, slot))),
                               {}});
            }
            std::vector<CollectionHit>& group = out[it->second].hits;
            if (group.size() < g.per_group) group.push_back(h);
        }
        bool full = out.size() == g.groups;
        for (const CollectionGroup& group : out) full = full && group.hits.size() == g.per_group;
        exhausted = hits.size() < fetch || fetch >= slot_of_.size();  // every match was ranked
        const bool stopped = o.stopped_early && *o.stopped_early;
        // With filling, widening continues while it stays cheap (nearby hits fill groups for
        // free); beyond that, the groups still short are filled by searches of their own.
        const bool cheap = fetch < std::max<std::size_t>(64, saturating_mul(saturating_mul(g.groups, g.per_group), 4));
        if (full || (fill && out.size() == g.groups && !cheap) || exhausted || stopped || fetch >= cap) break;
        fetch = std::min(cap, saturating_mul(fetch, 4));
    }
    if (fill && !exhausted)
        for (CollectionGroup& group : out) {
            if (group.hits.size() >= g.per_group || (o.stopped_early && *o.stopped_early)) continue;
            const Value& v = group.value;
            const Filter mine = [&] {
                if (v.type == FieldType::Int) return Filter::eq(g.field, v.i);
                if (v.type == FieldType::Bool) return Filter::eq(g.field, v.b);
                return Filter::eq(g.field, v.s);
            }();
            CollectionSearchOptions within = o;
            within.filter = o.filter ? *o.filter && mine : mine;
            // A group of modest size (as most are: a document's chunks, a user's items) is
            // searched among its members only, exactly, at a cost in proportion to the group;
            // a large one, by the filtered search.
            const std::vector<NodeId> members = matching(mine);
            std::vector<std::uint64_t> ids;
            if (members.size() <= 4096) {
                ids.reserve(members.size());
                for (const NodeId m : members) ids.push_back(id_of_[m]);
            }
            std::vector<CollectionHit> hits = search_unlocked(q, g.per_group, within, members.size() <= 4096 ? &ids : nullptr);
            if (hits.size() > group.hits.size()) group.hits = std::move(hits);  // the group's best, by a search of it alone
        }
    for (const CollectionGroup& group : out) timed.event.results += group.hits.size();
    return out;
}

// ---------------------------------------------------------------- replay

bool Collection::replay(std::span<const WalRecord> records) {
    {
        const auto lock = read_lock(mutex_, this);
        if (log_.attached()) throw std::logic_error("replay: the collection's log is attached (replayed changes must not be logged again)");
    }
    struct Replaying {  // documents are applied exactly as they were logged
        bool& flag;
        explicit Replaying(bool& f) : flag(f) { flag = true; }
        ~Replaying() { flag = false; }
    } replaying(replaying_);
    std::unordered_set<std::uint64_t> aborted;
    for (const WalRecord& r : records)
        if (r.type == walop::kAbort) aborted.insert(walop::decode(r.type, r.payload).lsn);
    std::uint64_t final_lsn = 0;
    for (const WalRecord& r : records)
        if (r.type != walop::kAbort && !aborted.count(r.lsn)) final_lsn = r.lsn;
    for (const WalRecord& r : records) {
        if (r.type == walop::kAbort || aborted.count(r.lsn)) continue;
        const walop::Op op = walop::decode(r.type, r.payload);
        try {
            switch (op.type) {
                case walop::kDocument: {
                    Document d;
                    d.vector = op.vectors;
                    for (const walop::NamedVector& v : op.named) d.vectors.emplace(v.name, v.values);
                    d.text = op.text;
                    d.sparse = op.sparse;
                    d.metadata = op.metadata.at(0);
                    (void)upsert(op.ids.at(0), d);
                    break;
                }
                case walop::kDocumentRemove: (void)remove_batch(op.ids); break;
                case walop::kCreatePayloadIndex: metadata_.index_field(op.field); break;
                case walop::kCollectionSettings: {  // applied as logged (the log is not attached while replaying)
                    const TtlOptions ttl{op.ttl_enabled == 1, op.ttl_default_ms};
                    check_runtime(ttl, op.string_ids == 1);
                    options_.ttl = ttl;
                    options_.string_ids = op.string_ids == 1;
                    break;
                }
                case walop::kDocumentMetadata:
                    for (const std::uint64_t id : op.ids) (void)set_metadata(id, op.metadata.at(0));
                    break;
                default: throw FormatError("log record of a type a collection cannot replay");
            }
        } catch (const FormatError&) {  // GCOVR_EXCL_START: no collection change throws FormatError
            throw;
        }  // GCOVR_EXCL_STOP
        catch (const std::bad_alloc&) {  // of this machine now, not of the log: nothing may be dropped for it
            throw;
        } catch (const std::system_error&) {  // GCOVR_EXCL_LINE: no thread to be had
            throw;                            // GCOVR_EXCL_LINE
        } catch (const std::exception& e) {
            if (r.lsn == final_lsn) return true;  // in progress when the process stopped
            throw FormatError("replaying log record " + std::to_string(r.lsn) + " failed: " + e.what() +
                              " (the log does not match the collection it is replayed onto)");
        }
    }
    return false;
}

// ---------------------------------------------------------------- persistence

void Collection::save(std::ostream& out) const {
    const auto lock = read_lock(mutex_, this);
    save_unlocked(out);
}

void Collection::save_unlocked(std::ostream& out) const {
    persist::StreamErrorsThrow errors(out);
    persist::write_header(out, persist::IndexKind::Collection);
    persist::write_section(out, kConf, [&](persist::Writer& w) {
        w.put<std::uint64_t>(options_.dim);
        w.put<std::uint32_t>(static_cast<std::uint32_t>(options_.metric));
        w.put<std::uint8_t>(options_.text ? 1 : 0);
        w.put<std::uint8_t>(options_.sparse ? 1 : 0);
        w.put<std::uint8_t>(options_.store_text ? 1 : 0);
        w.put<double>(options_.bm25.k1);
        w.put<double>(options_.bm25.b);
        w.put<double>(options_.bm25.avg_doc_length);
        // The runtime settings, only when they differ from the defaults: a collection
        // that uses neither expiry nor string keys is written exactly as before, so
        // older versions still read it (they refuse a file with the settings, cleanly).
        if (options_.ttl.enabled || options_.ttl.default_ms != 0 || options_.string_ids) {
            w.put<std::uint8_t>(1);  // the settings block's own version
            w.put<std::uint8_t>(options_.ttl.enabled ? 1 : 0);
            w.put<std::int64_t>(options_.ttl.default_ms);
            w.put<std::uint8_t>(options_.string_ids ? 1 : 0);
        }
        // Text analysis likewise: only when used, so other collections are written as before.
        const Bm25Params& t = options_.bm25;
        if (t.unicode || t.stop_words || t.stem) {
            w.put<std::uint8_t>(2);  // the text-analysis block
            w.put<std::uint8_t>(static_cast<std::uint8_t>((t.unicode ? 1 : 0) | (t.stop_words ? 2 : 0) | (t.stem ? 4 : 0)));
        }
        if (!options_.vectors.empty()) {
            w.put<std::uint8_t>(3);  // the named vectors
            w.put<std::uint64_t>(options_.vectors.size());
            for (const VectorField& f : options_.vectors) {
                w.put_string(f.name);
                w.put<std::uint64_t>(f.dim);
                w.put<std::uint32_t>(static_cast<std::uint32_t>(f.metric));
                w.put<std::uint8_t>(f.multi ? 1 : 0);
            }
        }
        if (!options_.tenant_field.empty()) {
            w.put<std::uint8_t>(4);  // tenants
            w.put_string(options_.tenant_field);
        }
    });
    persist::write_section(out, kDocs, [&](persist::Writer& w) {
        w.put<std::uint64_t>(id_of_.size());
        for (NodeId n = 0; n < id_of_.size(); ++n) {
            w.put<std::uint8_t>(live_[n]);
            w.put<std::uint64_t>(id_of_[n]);
            w.put_string(texts_[n]);
        }
        w.put<std::uint64_t>(free_.size());  // in order: recovery reuses slots exactly as before
        for (const NodeId n : free_) w.put<std::uint32_t>(n);
    });
    persist::write_section(out, kMeta, [&](persist::Writer& w) { metadata_.save(w); });
    persist::write_section(out, kSide, [&](persist::Writer& w) {
        const auto put = [&](const Sides& s) {
            w.put_blob(s.dense ? to_bytes(*s.dense) : std::string());
            w.put_blob(s.text ? to_bytes(*s.text) : std::string());
            w.put_blob(s.sparse ? to_bytes(*s.sparse) : std::string());
            for (const auto& n : s.named) w.put_blob(n->multi ? to_bytes(*n->multi) : to_bytes(*n->single));
        };
        if (shared_) {
            put(*shared_);
        } else {
            put(*make_sides());  // empty ones, for their settings: new tenants get the same
            w.put<std::uint64_t>(tenants_.size());
            for (const auto& [name, s] : tenants_) {
                w.put_string(name);
                put(*s);
            }
        }
    });
}

void Collection::save(const std::string& path) const {
    format::save_to_file(path, [&](std::ostream& out) { save(out); });  // several saves to one path at once: each is whole, the last one stays
}

std::unique_ptr<Collection> Collection::load(std::istream& in) {
    persist::Reader r(in);
    r.read_header(persist::IndexKind::Collection);
    CollectionOptions o;
    r.begin_section(kConf, "configuration");
    const std::uint64_t dim = r.get<std::uint64_t>();
    // Checked before the dense side allocates from it (found by fuzzing: a claimed
    // dimension near 2**63 made the constructor allocate exabytes).
    if (dim > persist::kMaxDim) throw FormatError("collection: invalid dimension");
    o.dim = static_cast<std::size_t>(dim);
    const std::uint32_t metric = r.get<std::uint32_t>();
    if (metric > static_cast<std::uint32_t>(kLastMetric)) throw FormatError("collection: unknown metric");
    o.metric = static_cast<Metric>(metric);
    const std::uint8_t text = r.get<std::uint8_t>(), sparse = r.get<std::uint8_t>(), store = r.get<std::uint8_t>();
    if (text > 1 || sparse > 1 || store > 1) throw FormatError("collection: invalid flags");
    o.text = text == 1;
    o.sparse = sparse == 1;
    o.store_text = store == 1;
    o.bm25.k1 = r.get<double>();
    o.bm25.b = r.get<double>();
    o.bm25.avg_doc_length = r.get<double>();
    std::uint8_t last_block = 0;
    while (r.section_left() > 0) {  // optional blocks, each written only when not the defaults, in order
        const std::uint8_t block = r.get<std::uint8_t>();
        if (block <= last_block || block > 4) throw FormatError("collection: unknown settings block");
        last_block = block;
        if (block == 1) {  // runtime settings
            const std::uint8_t ttl = r.get<std::uint8_t>();
            const std::int64_t default_ms = r.get<std::int64_t>();
            const std::uint8_t keys = r.get<std::uint8_t>();
            if (ttl > 1 || keys > 1 || default_ms < 0) throw FormatError("collection: invalid settings");
            o.ttl = TtlOptions{ttl == 1, default_ms};
            o.string_ids = keys == 1;
        } else if (block == 3) {  // named vectors
            const std::uint64_t n = r.get_count(17, "vector fields");
            if (n == 0) throw FormatError("collection: no vector fields");
            for (std::uint64_t i = 0; i < n; ++i) {
                VectorField f;
                f.name = r.get_string();
                const std::uint64_t d = r.get<std::uint64_t>();
                const std::uint32_t m = r.get<std::uint32_t>();
                const std::uint8_t multi = r.get<std::uint8_t>();
                if (d == 0 || d > persist::kMaxDim || m > static_cast<std::uint32_t>(kLastMetric) || multi > 1) throw FormatError("collection: invalid vector field");
                f.dim = static_cast<std::size_t>(d);
                f.metric = static_cast<Metric>(m);
                f.multi = multi == 1;
                o.vectors.push_back(std::move(f));
            }
        } else if (block == 4) {
            o.tenant_field = r.get_string();
            if (o.tenant_field.empty()) throw FormatError("collection: an empty tenant field");
        } else {  // text analysis
            const std::uint8_t flags = r.get<std::uint8_t>();
            if (flags == 0 || flags > 7) throw FormatError("collection: invalid text analysis");
            o.bm25.unicode = flags & 1;
            o.bm25.stop_words = flags & 2;
            o.bm25.stem = flags & 4;
        }
    }
    r.end_section();
    std::unique_ptr<Collection> c;
    try {
        c = std::make_unique<Collection>(o);
    } catch (const std::invalid_argument& e) {
        throw FormatError(std::string("collection: invalid configuration: ") + e.what());
    }
    r.begin_section(kDocs, "documents");
    const std::uint64_t slots = r.get_count(13, "documents");
    c->id_of_.reserve(slots);
    for (std::uint64_t n = 0; n < slots; ++n) {
        const std::uint8_t live = r.get<std::uint8_t>();
        if (live > 1) throw FormatError("collection: invalid live flag");
        const std::uint64_t id = r.get<std::uint64_t>();
        std::string t = r.get_string();
        if (live && !c->slot_of_.emplace(id, static_cast<NodeId>(n)).second) throw FormatError("collection: duplicate id");
        c->id_of_.push_back(id);
        c->live_.push_back(live);
        c->texts_.push_back(std::move(t));
    }
    const std::uint64_t free = r.get_count(4, "free slots");
    std::vector<std::uint8_t> seen(c->id_of_.size(), 0);
    for (std::uint64_t i = 0; i < free; ++i) {
        const std::uint32_t n = r.get<std::uint32_t>();
        if (n >= c->id_of_.size() || c->live_[n] || seen[n]) throw FormatError("collection: invalid free slot");
        seen[n] = 1;
        c->free_.push_back(n);
    }
    if (c->free_.size() + c->slot_of_.size() != c->id_of_.size()) throw FormatError("collection: free slots do not match");
    r.end_section();
    r.begin_section(kMeta, "metadata");
    c->metadata_ = MetadataStore::load(r, static_cast<std::size_t>(slots), [&](NodeId n) { return c->live_[n] != 0; });
    c->options_.schema = c->metadata_.current_schema();  // the schema in force, as stored (options() reported it as dynamic before)
    try {  // stored settings must suit the stored schema (a strict one needs the reserved fields)
        c->check_runtime(c->options_.ttl, c->options_.string_ids);
    } catch (const std::invalid_argument& e) {
        throw FormatError(std::string("collection: settings do not suit the schema: ") + e.what());
    }
    r.end_section();
    r.begin_section(kSide, "sides");
    const auto read_part = [&](bool present, auto load) {  // a side: null if the collection has none
        const std::string bytes = r.get_blob();
        if (!present) {
            if (!bytes.empty()) throw FormatError("collection: data for a side it does not have");
            return decltype(load(std::declval<std::istream&>()))();
        }
        std::istringstream s(bytes);
        return load(s);
    };
    const auto graph = [](std::istream& s) { return HnswIndex::load(s); };
    const auto postings = [](std::istream& s) { return SparseIndex::load(s); };
    const auto read_sides = [&] {
        auto s = std::make_shared<Sides>();
        s->dense = read_part(o.dim > 0, graph);
        s->text = read_part(o.text, postings);
        s->sparse = read_part(o.sparse, postings);
        if (s->dense && (s->dense->dim() != o.dim || s->dense->metric() != o.metric)) throw FormatError("collection: dense side does not match");
        for (const VectorField& f : o.vectors) {
            auto n = std::make_unique<Sides::Named>();
            if (f.multi) n->multi = read_part(true, [](std::istream& in) { return MultiVectorIndex::load(in); });
            else n->single = read_part(true, graph);
            const HnswIndex& index = f.multi ? n->multi->index() : *n->single;
            if (index.dim() != f.dim || index.metric() != f.metric) throw FormatError("collection: the vectors of " + f.name + " do not match");
            s->named.push_back(std::move(n));
        }
        return s;
    };
    // Every document of a side must be one of the documents given.
    const auto check = [&](const Sides& s, const std::vector<std::uint64_t>& documents) {
        const auto all_known = [&](const auto& index, const char* what) {
            std::size_t found = 0;
            for (const std::uint64_t id : documents) found += index.contains(id);
            if (found != index.size()) throw FormatError(std::string("collection: ") + what + " holds an unknown document");
        };
        if (s.dense) all_known(*s.dense, "the dense side");
        if (s.text) all_known(*s.text, "the text side");
        if (s.sparse) all_known(*s.sparse, "the sparse side");
        for (const auto& n : s.named)
            if (n->multi) all_known(*n->multi, "a vector field");
            else all_known(*n->single, "a vector field");
    };
    const std::shared_ptr<Sides> first = read_sides();  // all there is; or, with tenants, empty ones for their settings
    if (o.tenant_field.empty()) {
        std::vector<std::uint64_t> documents;
        for (const auto& [id, slot] : c->slot_of_) documents.push_back(id);
        check(*first, documents);
        first->documents = documents.size();
        c->shared_ = first;
    } else {
        check(*first, {});
        std::map<std::string, std::vector<std::uint64_t>> of;  // each tenant's documents
        for (NodeId n = 0; n < c->id_of_.size(); ++n)
            if (c->live_[n]) try {
                    of[c->tenant_of(c->metadata_.read(n))].push_back(c->id_of_[n]);
                } catch (const std::invalid_argument&) {
                    throw FormatError("collection: a document without a tenant");
                }
        if (r.get_count(16, "tenants") != of.size()) throw FormatError("collection: tenants do not match the documents");
        for (const auto& [name, documents] : of) {  // written in the same order
            if (r.get_string() != name) throw FormatError("collection: tenants do not match the documents");
            const auto s = read_sides();
            check(*s, documents);
            s->documents = documents.size();
            c->tenants_.emplace(name, s);
        }
        c->home_.assign(c->id_of_.size(), nullptr);
        for (const auto& [name, documents] : of)
            for (const std::uint64_t id : documents) c->home_[c->slot_of_.at(id)] = c->tenants_.find(name)->second.get();
    }
    r.end_section();
    r.expect_end_of_file();
    // The settings of the graphs, as stored with them: for new tenants, and for maintenance.
    if (first->dense) c->options_.hnsw = first->dense->params();
    for (std::size_t i = 0; i < first->named.size(); ++i)
        c->options_.vectors[i].hnsw = (first->named[i]->multi ? first->named[i]->multi->index() : *first->named[i]->single).params();
    return c;
}

std::unique_ptr<Collection> Collection::load(const std::string& path) {
    std::ifstream in = open_for_reading(path);
    return load(in);
}

// ---------------------------------------------------------------- expiry and string keys

std::optional<Filter> Collection::alive_filter() const {
    if (!options_.ttl.enabled) return std::nullopt;
    return !Filter::lt(kExpiresField, now_ms());  // documents without an expiry time match too
}

bool Collection::expired(NodeId slot) const {
    if (!options_.ttl.enabled) return false;
    const std::optional<Value> v = metadata_.read(slot).get(kExpiresField);
    return v && v->type == FieldType::Int && v->i < now_ms();  // GCOVR_EXCL_BR_LINE: the field has one type
}

void Collection::fill_reserved(Metadata& m, std::optional<std::string>& key, std::optional<std::int64_t>* expires) const {
    // Reserved fields are reported as fields of their own, not as metadata.
    if (const auto v = m.get(kKeyField); v && v->type == FieldType::Keyword) key = v->s;  // GCOVR_EXCL_BR_LINE: the field has one type
    if (const auto v = m.get(kExpiresField); v && v->type == FieldType::Int && expires) *expires = v->i;  // GCOVR_EXCL_BR_LINE: the field has one type
    Metadata clean;
    for (const auto& [name, value] : m.fields())
        if (value && name != kKeyField && name != kExpiresField) clean.set(name, *value);
    m = std::move(clean);
}

std::size_t Collection::remove_expired() {
    if (!runtime().ttl.enabled) return 0;
    return remove_where(Filter::lt(kExpiresField, now_ms()));
}

std::uint64_t Collection::id_of(std::string_view key) {
    std::uint64_t h = 0xcbf29ce484222325ull;  // FNV-1a, then a SplitMix64 finish to spread the bits
    for (const char c : key) h = (h ^ static_cast<unsigned char>(c)) * 0x100000001b3ull;
    return mix_bits(h);
}

std::uint64_t Collection::keyed_id(std::string_view key, const Runtime& rt) const {
    if (!rt.string_ids) throw std::logic_error("Collection: string keys need CollectionOptions::string_ids");
    return id_of(key);
}

void Collection::add(std::string_view key, const Document& document) {
    detail::Timed timed(observed_, "add");
    const Runtime rt = runtime();
    const std::uint64_t id = keyed_id(key, rt);
    Prepared p = prepare_keyed(document, key, rt);
    (void)write(id, p, false, &key, nullptr);
}

bool Collection::upsert(std::string_view key, const Document& document) {
    detail::Timed timed(observed_, "upsert");
    const Runtime rt = runtime();
    const std::uint64_t id = keyed_id(key, rt);
    Prepared p = prepare_keyed(document, key, rt);
    return write(id, p, true, &key, nullptr);
}

void Collection::check_runtime(const TtlOptions& ttl, bool string_ids) const {
    if (ttl.default_ms < 0) throw std::invalid_argument("TtlOptions::default_ms must not be negative");
    if (options_.schema.mode() != SchemaMode::Strict) return;
    auto declared = [&](const char* name) {
        for (const FieldSpec& f : options_.schema.fields())
            if (f.name == name) return true;
        return false;
    };
    if (ttl.enabled && !declared(kExpiresField))
        throw std::invalid_argument("Collection: expiry needs the field _expires_at (Int) in this strict schema; declare it when creating the collection");
    if (string_ids && !declared(kKeyField))
        throw std::invalid_argument("Collection: string keys need the field _key (Keyword) in this strict schema; declare it when creating the collection");
}

void Collection::change_settings(const Runtime& next) {
    const auto lock = write_lock(mutex_, this);
    check_runtime(next.ttl, next.string_ids);
    const ChangeLog::Scope logged(log_, log_.begin(walop::kCollectionSettings, [&] {
        return walop::encode_collection_settings(next.ttl.enabled, next.ttl.default_ms, next.string_ids);
    }));
    options_.ttl = next.ttl;
    options_.string_ids = next.string_ids;
}

void Collection::set_ttl(const TtlOptions& ttl) {
    const auto lock = write_lock(mutex_, this);  // the check reads the other setting: under the lock too
    check_runtime(ttl, options_.string_ids);
    const ChangeLog::Scope logged(log_, log_.begin(walop::kCollectionSettings, [&] {
        return walop::encode_collection_settings(ttl.enabled, ttl.default_ms, options_.string_ids);
    }));
    options_.ttl = ttl;
}

void Collection::set_string_ids(bool on) {
    const auto lock = write_lock(mutex_, this);
    check_runtime(options_.ttl, on);
    const ChangeLog::Scope logged(log_, log_.begin(walop::kCollectionSettings, [&] {
        return walop::encode_collection_settings(options_.ttl.enabled, options_.ttl.default_ms, on);
    }));
    options_.string_ids = on;
}

bool Collection::set_metadata(std::string_view key, const Metadata& metadata) {
    const std::uint64_t id = keyed_id(key, runtime());
    if (!get(key)) return false;  // absent, expired, or another key's document
    return set_metadata(id, metadata);
}

bool Collection::remove(std::string_view key) {
    detail::Timed timed(observed_, "remove");
    const std::uint64_t id[1] = {keyed_id(key, runtime())};
    return (timed.items = remove_some(id, nullptr, &key)) == 1;
}

bool Collection::contains(std::string_view key) const { return get(key).has_value(); }

std::optional<DocumentRecord> Collection::get(std::string_view key) const {
    std::optional<DocumentRecord> r = get(keyed_id(key, runtime()));
    if (r && r->key != std::optional<std::string>(std::string(key))) return std::nullopt;  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    return r;
}

// ---------------------------------------------------------------- maintenance

namespace {

std::string fmt(const char* f, double a, double b) {
    char buf[160];
    std::snprintf(buf, sizeof buf, f, a, b);
    return buf;
}

}  // namespace

void Collection::set_maintenance(const MaintenancePolicy& policy) {
    if (searching_here()) throw std::logic_error("set_maintenance: refused from inside a search of this collection");
    (void)write_lock(mutex_, this);  // refused from inside any other search too, before anything stops
    start_maintenance(policy);
}

void Collection::start_maintenance(const MaintenancePolicy& policy) {
    const auto non_negative = [](double x) { return std::isfinite(x) && x >= 0; };
    if (policy.interval.count() < 1 || policy.budget.count() < 0 || policy.checkpoint_age.count() < 0 || !non_negative(policy.health_check_churn) ||
        !non_negative(policy.upkeep_churn) || !non_negative(policy.rebuild_check_churn) || !non_negative(policy.rebuild_drift))
        throw std::invalid_argument("MaintenancePolicy: interval of at least 1 ms, and non-negative budget, age and thresholds required");
    stop_maintenance();
    {
        const std::lock_guard<std::mutex> one(maintenance_mutex_);
        const std::unique_lock<SharedMutex> lock(mutex_);  // options() reads it under this one
        options_.maintenance = policy;
    }
    if (policy.mode != Maintenance::Background) return;
    maintainer_.set(std::make_unique<Maintainer>());
    Maintainer* const own = maintainer_.get();
    own->thread = std::thread([this, own, interval = bounded_wait(policy.interval), budget = policy.budget] {
        std::unique_lock<std::mutex> l(own->m);
        while (!own->stopping) {
            own->wake.wait_for(l, interval, [own] { return own->stopping; });
            if (own->stopping) break;
            l.unlock();
            try {
                (void)maintain(budget);
            } catch (const std::exception& e) {  // recorded; the next round tries again  GCOVR_EXCL_BR_LINE: cleanup of temporaries
                MaintenanceReport r;
                r.when = std::chrono::system_clock::now();
                r.error = e.what();
                const std::lock_guard<std::mutex> rl(report_mutex_);
                last_report_ = std::move(r);
                ++rounds_;
            }
            l.lock();
        }
    });
}

void Collection::stop_maintenance() {
    if (Maintainer* const own = maintainer_.get()) {
        {
            const std::lock_guard<std::mutex> l(own->m);
            own->stopping = true;
        }
        own->wake.notify_all();
        if (own->thread.joinable()) own->thread.join();  // GCOVR_EXCL_BR_LINE: not if the system had no thread left
    }
    maintainer_.set(nullptr);
}

std::optional<MaintenanceReport> Collection::last_maintenance() const {
    const std::lock_guard<std::mutex> l(report_mutex_);
    return last_report_;
}

MaintenanceStatus Collection::maintenance_status() const {
    MaintenanceStatus st;
    // A checkpoint replaces the log's writer while holding only the shared lock (changes wait;
    // readers do not): the log is read under the checkpoint mutex too, taken first, as
    // checkpoint() takes it.
    std::unique_lock<std::mutex> no_checkpoint;
    if (durable_ && durable_->lock.held_here()) no_checkpoint = durable_->no_checkpoint();  // GCOVR_EXCL_BR_LINE: a forked process shows no coverage
    const auto lock = read_lock(mutex_, this);
    if (durable_) {
        st.log_bytes = log_.writer().size() - wal::kHeaderSize;
        st.log_records = log_.writer().next_lsn() - checkpoint_lsn_.load();
    }
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    st.since_checkpoint = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::nanoseconds(now - checkpoint_time_.load()));
    std::uint64_t upkeep = 0, rebuild = 0;  // over every graph
    std::size_t live = 0;
    for (const auto& [name, s] : all_sides()) {
        const auto count = [&](const HnswIndex& index, const Churn& c) {
            live += index.size();
            upkeep += c.upkeep.load();
            rebuild += c.rebuild.load();
        };
        if (s->dense) count(*s->dense, s->churn);
        for (const auto& n : s->named) count(n->multi ? n->multi->index() : *n->single, n->churn);
    }
    st.churn_since_upkeep = double(upkeep) / double(std::max<std::size_t>(live, 1));
    st.churn_since_rebuild = double(rebuild) / double(std::max<std::size_t>(live, 1));
    {
        const std::lock_guard<std::mutex> l(report_mutex_);
        st.rounds = rounds_;
    }
    return st;
}

MaintenanceReport Collection::maintain(std::chrono::milliseconds budget) {
    if (searching_here()) throw std::logic_error("maintain: refused from inside a search of this collection");
    detail::Timed timed(observed_, "maintain");
    timed.items = 0;
    const std::lock_guard<std::mutex> one(maintenance_mutex_);
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    std::optional<clock::time_point> deadline;
    if (budget.count() > 0) deadline = start + bounded_wait(budget);
    const auto out_of_time = [&] { return deadline && clock::now() >= *deadline; };
    const MaintenancePolicy p = options_.maintenance;
    MaintenanceReport r;
    r.when = std::chrono::system_clock::now();
    // One graph: the main vectors', or a named field's; every tenant has its own.
    const auto look_after = [&](const std::string& where, HnswIndex& index, Churn& changed) {
        const auto note = [&](std::string text) { r.notes.push_back(where + std::move(text)); };
        const double live = double(std::max<std::size_t>(index.size(), 1));
        // Upkeep: past one threshold always; past a lower one if a health check finds damage.
        const std::uint64_t seen = changed.upkeep.load();
        const double churn = double(seen) / live;
        bool upkeep = false;
        if (seen > 0 && churn >= p.upkeep_churn) {
            upkeep = true;
            note(fmt("upkeep due: churn %.3f reached %.3f", churn, p.upkeep_churn));
        } else if (seen > 0 && churn >= p.health_check_churn) {
            if (out_of_time()) {  // GCOVR_EXCL_BR_LINE: nothing runs before it; only with a budget of microseconds
                r.budget_exhausted = true;  // GCOVR_EXCL_LINE: as above
                note("health check due, but the budget is spent");  // GCOVR_EXCL_LINE: as above
            } else {
                HealthOptions ho;
                ho.recall_sample = 0;
                ho.codec_sample = 0;
                r.health = index.health(ho);
                const std::size_t damage = r.health->unreachable + r.health->links_to_removed + r.health->stale_links;
                if (damage > 0) {
                    upkeep = true;
                    note("upkeep due: health check found " + std::to_string(r.health->unreachable) + " unreachable vectors, " +
                                      std::to_string(r.health->links_to_removed) + " links to removed vectors, " +
                                      std::to_string(r.health->stale_links) + " stale links");
                } else {
                    changed.upkeep -= seen;
                    note(fmt("health check at churn %.3f: nothing to repair", churn, 0));
                }
            }
        } else if (seen > 0) {
            note(fmt("no upkeep: churn %.3f below %.3f", churn, p.health_check_churn));
        }
        if (upkeep) {
            if (out_of_time()) {
                r.budget_exhausted = true;
                note("upkeep due, but the budget is spent");
            } else {
                UpkeepOptions uo;
                uo.max_nodes = p.upkeep_nodes;
                OperationOptions oo;
                oo.deadline = deadline;
                const UpkeepStats done = [&] {
                    detail::Timed repairing(observed_, "upkeep");
                    const UpkeepStats u = index.upkeep(uo, oo);
                    repairing.items = u.nodes_repaired;
                    return u;
                }();
                r.upkeep.complete = done.complete && (!r.upkept || r.upkeep.complete);  // all of them
                r.upkeep.nodes_repaired += done.nodes_repaired;
                r.upkeep.links_replaced += done.links_replaced;
                r.upkeep.reconnected += done.reconnected;
                r.upkeep.unreachable += done.unreachable;
                r.upkept = true;
                if (done.complete) {
                    changed.upkeep -= seen;
                    note("upkeep: " + std::to_string(done.nodes_repaired) + " vectors repaired, " +
                                      std::to_string(done.reconnected) + " reconnected");
                } else {
                    r.budget_exhausted = true;
                    note("upkeep stopped by the budget or node limit; the next round continues");
                }
            }
        }
        // Rebuild: only with a codec, once enough changed for it to drift.
        if (index.params().quantization.codec != CodecKind::None) {
            const std::uint64_t seen_r = changed.rebuild.load();
            const double churn_r = double(seen_r) / live;
            if (seen_r > 0 && churn_r >= p.rebuild_check_churn) {
                if (out_of_time()) {  // GCOVR_EXCL_BR_LINE: timing (only when upkeep just used the whole budget)
                    r.budget_exhausted = true;  // GCOVR_EXCL_LINE: as above
                    note("codec drift check due, but the budget is spent");  // GCOVR_EXCL_LINE: as above
                } else {
                    HealthOptions ho;
                    ho.recall_sample = 0;
                    ho.codec_sample = 500;
                    ho.retrain_sample = 500;
                    const HealthReport h = index.health(ho);
                    r.health = h;
                    const bool drifted = h.codec_error && h.codec_error_retrained && *h.codec_error_retrained > 0 &&
                                         *h.codec_error > p.rebuild_drift * *h.codec_error_retrained;
                    if (drifted) {
                        note(fmt("rebuild due: codec error %.3g is over the drift limit (retrained: %.3g)", *h.codec_error,
                                              *h.codec_error_retrained));
                        const RebuildStats done = [&] {
                            detail::Timed rebuilding(observed_, "rebuild");
                            const RebuildStats b = index.rebuild();
                            rebuilding.items = b.kept;
                            return b;
                        }();  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
                        r.rebuild.kept += done.kept;
                        r.rebuild.reclaimed += done.reclaimed;
                        r.rebuild.caught_up += done.caught_up;
                        r.rebuild.codec_retrained = r.rebuild.codec_retrained || done.codec_retrained;
                        r.rebuilt = true;
                    } else {
                        note(h.codec_error && h.codec_error_retrained ? "codec drift check: within the limit" : "codec drift check: nothing to measure");
                    }
                    changed.rebuild -= seen_r;
                }
            }
        }
    };
    std::vector<std::pair<std::string, std::shared_ptr<Sides>>> all;
    {
        const auto lock = read_lock(mutex_, this);
        all = all_sides();  // held on to: a tenant may lose its last document meanwhile
    }
    for (const auto& [tenant, s] : all) {
        const std::string whose = tenant.empty() ? std::string() : "tenant " + tenant + ": ";  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        if (s->dense) look_after(whose, *s->dense, s->churn);
        for (std::size_t f = 0; f < s->named.size(); ++f)
            look_after(whose + options_.vectors[f].name + ": ", s->named[f]->multi ? *s->named[f]->multi->tokens_ : *s->named[f]->single, s->named[f]->churn);
    }
    if (runtime().ttl.enabled) {
        const std::size_t gone = remove_expired();
        if (gone) r.notes.push_back("removed " + std::to_string(gone) + " expired documents");
    }
    if (durable_) {
        std::uint64_t bytes = 0, records = 0;
        {
            const auto no_checkpoint = durable_->no_checkpoint();  // see maintenance_status
            const auto lock = read_lock(mutex_, this);
            bytes = log_.writer().size() - wal::kHeaderSize;
            records = log_.writer().next_lsn() - checkpoint_lsn_.load();
        }
        const auto age = std::chrono::nanoseconds(clock::now().time_since_epoch().count() - checkpoint_time_.load());
        std::string why;
        if (bytes >= p.checkpoint_bytes && bytes > 0) why = "the log reached " + std::to_string(bytes) + " bytes";
        else if (records >= p.checkpoint_records && records > 0) why = "the log reached " + std::to_string(records) + " records";
        else if (records > 0 && std::chrono::duration_cast<std::chrono::seconds>(age) >= p.checkpoint_age) why = "records have waited " + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(age).count()) + " s";
        if (!why.empty()) {
            r.checkpoint_lsn = checkpoint();
            r.checkpointed = true;
            r.notes.push_back("checkpoint: " + why);
        }
    }
    r.elapsed = std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - start);
    const std::lock_guard<std::mutex> l(report_mutex_);
    last_report_ = r;
    ++rounds_;
    timed.items = r.notes.size();
    return r;
}

RebuildStats Collection::rebuild(const RebuildOptions& options) {
    if (searching_here()) throw std::logic_error("rebuild: refused from inside a search of this collection");
    detail::Timed timed(observed_, "rebuild");
    const std::lock_guard<std::mutex> one(maintenance_mutex_);
    std::vector<std::pair<std::string, std::shared_ptr<Sides>>> all;
    {
        const auto lock = read_lock(mutex_, this);
        all = all_sides();
    }
    RebuildStats r;
    const auto graph = [&](HnswIndex& index, Churn& changed) {
        const std::uint64_t upkeep = changed.upkeep.load(), rebuild = changed.rebuild.load();
        const RebuildStats done = index.rebuild(options);
        r.kept += done.kept;
        r.reclaimed += done.reclaimed;
        r.caught_up += done.caught_up;
        r.codec_retrained = r.codec_retrained || done.codec_retrained;
        changed.upkeep -= upkeep;
        changed.rebuild -= rebuild;
    };  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    const auto postings = [&](SparseIndex* index) {
        if (!index) return;
        const std::size_t slots = index->slots();
        index->compact();
        r.reclaimed += slots - std::min(slots, index->slots());
    };
    for (const auto& [tenant, s] : all) {
        if (s->dense) graph(*s->dense, s->churn);
        for (const auto& n : s->named) graph(n->multi ? *n->multi->tokens_ : *n->single, n->churn);
        postings(s->text.get());
        postings(s->sparse.get());
    }
    timed.items = r.kept;
    return r;
}

// ---------------------------------------------------------------- one tenant

CollectionTenant Collection::tenant(std::string name) {
    if (options_.tenant_field.empty()) throw std::logic_error("Collection::tenant: the collection has no tenants (CollectionOptions::tenant_field)");
    if (name.empty()) throw std::invalid_argument("Collection::tenant: the name is empty");
    return CollectionTenant(*this, std::move(name));
}

std::vector<TenantInfo> Collection::tenants() const {
    const auto lock = read_lock(mutex_, this);
    std::vector<TenantInfo> out;
    out.reserve(tenants_.size());
    for (const auto& [name, s] : tenants_) out.push_back({name, s->documents});
    return out;
}

Document CollectionTenant::owned(const Document& document) const {
    Document d = document;
    const std::string& field = c_->options_.tenant_field;
    if (const auto v = d.metadata.get(field); v && (v->type != FieldType::Keyword || v->s != name_))
        throw std::invalid_argument("CollectionTenant: the document's " + field + " names another tenant than " + name_);
    d.metadata.set(field, name_);
    return d;
}

Filter CollectionTenant::mine() const { return Filter::eq(c_->options_.tenant_field, name_); }

CollectionSearchOptions CollectionTenant::within(const CollectionSearchOptions& options) const {
    if (options.all_tenants || (options.tenant && *options.tenant != name_))
        throw std::invalid_argument("CollectionTenant: a search of " + name_ + "'s documents cannot look at others'");
    CollectionSearchOptions o = options;
    o.tenant = name_;
    return o;
}

void CollectionTenant::add(std::uint64_t id, const Document& document) {
    detail::Timed timed(c_->observed_, "add");
    Collection::Prepared p = c_->prepare(owned(document));
    (void)c_->write(id, p, false, nullptr, &name_);
}

bool CollectionTenant::upsert(std::uint64_t id, const Document& document) {
    detail::Timed timed(c_->observed_, "upsert");
    Collection::Prepared p = c_->prepare(owned(document));
    return c_->write(id, p, true, nullptr, &name_);
}

bool CollectionTenant::remove(std::uint64_t id) {
    detail::Timed timed(c_->observed_, "remove");
    const std::uint64_t one[1] = {id};
    return (timed.items = c_->remove_some(one, &name_)) == 1;
}

std::size_t CollectionTenant::remove_where(const Filter& filter) { return c_->remove_where(filter && mine()); }
std::size_t CollectionTenant::clear() { return c_->remove_where(mine()); }
bool CollectionTenant::set_metadata(std::uint64_t id, const Metadata& metadata) { return c_->change_metadata(id, metadata, &name_); }

std::optional<DocumentRecord> CollectionTenant::get(std::uint64_t id) const {
    const auto lock = read_lock(c_->mutex_, c_);
    const auto it = c_->slot_of_.find(id);
    if (it == c_->slot_of_.end() || c_->expired(it->second) || &c_->home(it->second) != c_->find_sides(name_).get()) return std::nullopt;  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    return c_->record_unlocked(it->second, true, true, true);
}

bool CollectionTenant::contains(std::uint64_t id) const {
    const auto lock = read_lock(c_->mutex_, c_);
    const auto it = c_->slot_of_.find(id);
    return it != c_->slot_of_.end() && !c_->expired(it->second) && &c_->home(it->second) == c_->find_sides(name_).get();  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
}

std::size_t CollectionTenant::size() const {
    const auto lock = read_lock(c_->mutex_, c_);
    const auto s = c_->find_sides(name_);
    return s ? s->documents : 0;
}

std::size_t CollectionTenant::count_where(const Filter& filter) const { return c_->count_where(filter && mine()); }

CollectionPage CollectionTenant::scan(const CollectionScanOptions& options) const {
    CollectionScanOptions o = options;
    o.filter = mine();
    if (options.filter) o.filter = *options.filter && *o.filter;
    return c_->scan(o);
}

std::vector<FacetResult> CollectionTenant::facets(const std::vector<FacetRequest>& requests, const std::optional<Filter>& filter) const {
    if (filter) return c_->facets(requests, *filter && mine());
    return c_->facets(requests, mine());
}

std::vector<FacetResult> CollectionTenant::facets_for(std::span<const std::uint64_t> ids, const std::vector<FacetRequest>& requests) const { return c_->count_these(ids, requests, &name_); }

std::vector<CollectionHit> CollectionTenant::search(const CollectionQuery& query, std::size_t k, const CollectionSearchOptions& options) const {
    return c_->search(query, k, within(options));
}

std::vector<CollectionGroup> CollectionTenant::search_groups(const CollectionQuery& query, const GroupBy& group_by, const CollectionSearchOptions& options) const {
    return c_->search_groups(query, group_by, within(options));
}

std::vector<CollectionHit> CollectionTenant::recommend(const Recommend& examples, std::size_t k, const CollectionSearchOptions& options) const {
    return c_->recommend(examples, k, within(options));
}

std::uint64_t CollectionTenant::id_of(std::string_view key) const {
    std::string both = name_;  // a zero byte between them: no other name and key join to the same text
    both.push_back('\0');
    return Collection::id_of(both.append(key));
}

void CollectionTenant::add(std::string_view key, const Document& document) {
    detail::Timed timed(c_->observed_, "add");
    const Collection::Runtime rt = c_->runtime();
    (void)c_->keyed_id(key, rt);  // refused without string ids
    Collection::Prepared p = c_->prepare_keyed(owned(document), key, rt);
    (void)c_->write(id_of(key), p, false, &key, &name_);
}

bool CollectionTenant::upsert(std::string_view key, const Document& document) {
    detail::Timed timed(c_->observed_, "upsert");
    const Collection::Runtime rt = c_->runtime();
    (void)c_->keyed_id(key, rt);
    Collection::Prepared p = c_->prepare_keyed(owned(document), key, rt);
    return c_->write(id_of(key), p, true, &key, &name_);
}

bool CollectionTenant::remove(std::string_view key) {
    detail::Timed timed(c_->observed_, "remove");
    (void)c_->keyed_id(key, c_->runtime());
    const std::uint64_t id[1] = {id_of(key)};
    return (timed.items = c_->remove_some(id, &name_, &key)) == 1;
}

bool CollectionTenant::contains(std::string_view key) const { return get(key).has_value(); }

std::optional<DocumentRecord> CollectionTenant::get(std::string_view key) const {
    (void)c_->keyed_id(key, c_->runtime());
    std::optional<DocumentRecord> r = get(id_of(key));
    if (r && r->key != std::optional<std::string>(std::string(key))) return std::nullopt;  // GCOVR_EXCL_BR_LINE: needs a 64-bit hash collision between two keys
    return r;
}

}  // namespace vecdb
