/**
 * @file persistence.cpp
 * @brief Saving and loading indexes (file format version 1; see serialize.h).
 *
 * Sections, in order:
 *   Flat: CONF (dimension, metric; version 3: truncation, keep-full-vectors and
 *         vector-values flags), NODE ... and in version 3, after CODC, IVFL (inverted
 *         file: settings, centroids, each row's list); then (each vector with its user ID, and for
 *         cosine in version 2 the vector as given), META, END
 *   (Version 3 adds CODC after NODE for both kinds: quantization settings, and
 *   when trained the codec state and every slot's code.)
 *   HNSW: CONF (dimension, metric, HNSW settings, planner settings; version 3:
 *         truncation, keep-full-vectors and vector-values flags; with codes only,
 *         NODE records hold no vector values),
 *         NODE (each slot: user ID, removed flag, level, vector, for cosine in
 *         version 2 the vector as given, links per level),
 *         STAT (entry point, top level, free slots in order, random generator state as one u64),
 *         META, END
 *   META: schema mode, fields (name, type, indexed), string dictionary, then each
 *         field's rows (slot and value), in slot order.
 *
 * The graph is saved logically (levels and link lists) and rebuilt on load, so
 * the file does not depend on memory layout. Removed slots are saved too: other
 * nodes may still link through them, and the next inserts reuse them in the
 * saved order, so an index continues after loading exactly as if it had never
 * been saved. Payload-index counts and string reference counts are recomputed
 * on load rather than trusted from the file.
 */
#include <atomic>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#include "flat_index.h"
#include "hnsw_index.h"
#include "index_format.h"
#include "serialize.h"

namespace vecdb {

using persist::IndexKind;
using persist::Reader;
using persist::Writer;

using namespace format;  // index_format.h

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

void MetadataStore::save(Writer& w) const {
    w.put<std::uint8_t>(mode_ == SchemaMode::Strict ? 1 : 0);
    w.put<std::uint32_t>(static_cast<std::uint32_t>(specs_.size()));
    for (std::size_t f = 0; f < specs_.size(); ++f) {
        w.put_string(specs_[f].name);
        w.put<std::uint8_t>(static_cast<std::uint8_t>(specs_[f].type));
        w.put<std::uint8_t>(cols_[f].indexed ? 1 : 0);
    }
    w.put<std::uint32_t>(static_cast<std::uint32_t>(strings_.size()));
    for (const std::string& s : strings_) w.put_string(s);
    for (const Column& c : cols_) {
        w.put<std::uint64_t>(c.present_count);
        for (NodeId s = 0; s < c.rows(); ++s) {
            if (!c.present[s]) continue;
            w.put<std::uint32_t>(s);
            switch (c.type) {
                case FieldType::Int: w.put<std::int64_t>(c.ints[s]); break;
                case FieldType::Float: w.put<double>(c.floats[s]); break;
                case FieldType::Bool: w.put<std::uint8_t>(c.bools[s]); break;
                case FieldType::Keyword: w.put<std::uint32_t>(c.keywords[s]); break;
                case FieldType::Tags:
                    w.put<std::uint32_t>(static_cast<std::uint32_t>(c.tags[s].size()));
                    for (std::uint32_t id : c.tags[s]) w.put<std::uint32_t>(id);
                    break;
            }
        }
    }
}

MetadataStore MetadataStore::load(Reader& r, std::size_t slots, const std::function<bool(NodeId)>& live) {
    const auto mode = r.get<std::uint8_t>();
    if (mode > 1) throw FormatError("invalid schema mode");
    const auto field_count = r.get<std::uint32_t>();
    if (field_count > r.section_left() / 6) throw FormatError("count of metadata fields exceeds the data in the file");
    std::vector<FieldSpec> specs;
    std::vector<bool> indexed;
    for (std::uint32_t f = 0; f < field_count; ++f) {
        std::string name = r.get_string();
        const auto type = r.get<std::uint8_t>();
        const auto is_indexed = r.get<std::uint8_t>();
        if (type > static_cast<std::uint8_t>(FieldType::Tags)) throw FormatError("invalid field type");
        if (is_indexed > 1) throw FormatError("invalid payload-index flag");
        specs.push_back({std::move(name), static_cast<FieldType>(type)});
        indexed.push_back(is_indexed == 1);
    }
    for (std::size_t f = 0; f < specs.size(); ++f)  // (as Schema does, which would throw std::invalid_argument)
        if (specs[f].name.empty() || std::any_of(specs.begin(), specs.begin() + std::ptrdiff_t(f), [&](const FieldSpec& other) { return other.name == specs[f].name; }))
            throw FormatError("metadata field names are empty or repeated");
    MetadataStore m(mode == 1 ? Schema::strict(specs) : Schema::dynamic(specs));

    const auto string_count = r.get<std::uint32_t>();
    if (string_count > r.section_left() / 4) throw FormatError("count of strings exceeds the data in the file");
    m.strings_.reserve(string_count);
    for (std::uint32_t id = 0; id < string_count; ++id) {
        std::string s = r.get_string();
        if (!m.string_ids_.emplace(s, id).second) throw FormatError("duplicate string in the metadata dictionary");
        m.strings_.push_back(std::move(s));
    }
    m.refs_.assign(string_count, 0);
    m.dead_strings_ = string_count;  // each becomes used as rows reference it

    for (std::size_t f = 0; f < m.cols_.size(); ++f) {
        Column& c = m.cols_[f];
        const auto rows = r.get_count(5, "metadata rows");
        if (rows > slots) throw FormatError("more metadata rows than vectors");
        std::int64_t previous = -1;
        for (std::uint64_t i = 0; i < rows; ++i) {
            const auto slot = r.get<std::uint32_t>();
            if (slot >= slots || std::int64_t(slot) <= previous) throw FormatError("metadata rows out of range or out of order");
            if (!live(slot)) throw FormatError("metadata on a removed vector");
            previous = slot;
            c.ensure(std::size_t(slot) + 1);
            switch (c.type) {
                case FieldType::Int: c.ints[slot] = r.get<std::int64_t>(); break;
                case FieldType::Float: {
                    const double v = r.get<double>();
                    if (!std::isfinite(v)) throw FormatError("a metadata float is NaN or infinite");
                    c.floats[slot] = v;
                    break;
                }
                case FieldType::Bool: {
                    const auto v = r.get<std::uint8_t>();
                    if (v > 1) throw FormatError("invalid boolean value");
                    c.bools[slot] = v;
                    break;
                }
                case FieldType::Keyword: {
                    const auto id = r.get<std::uint32_t>();
                    if (id >= string_count) throw FormatError("string reference out of range");
                    c.keywords[slot] = id;
                    break;
                }
                case FieldType::Tags: {
                    const auto count = r.get<std::uint32_t>();
                    if (count > r.section_left() / 4) throw FormatError("count of tags exceeds the data in the file");
                    std::vector<std::uint32_t> ids;
                    ids.reserve(count);
                    for (std::uint32_t t = 0; t < count; ++t) {
                        const auto id = r.get<std::uint32_t>();
                        if (id >= string_count) throw FormatError("string reference out of range");
                        ids.push_back(id);
                    }
                    if (has_repeats(ids)) throw FormatError("repeated tag");
                    c.tags[slot] = std::move(ids);
                    break;
                }
            }
            c.present[slot] = 1;
            ++c.present_count;
            m.ref_row(c, slot);
        }
    }
    for (std::size_t f = 0; f < specs.size(); ++f)
        if (indexed[f]) m.index_field(specs[f].name);  // recounts from the rows (rejects numeric fields)
    return m;
}

// ---------------------------------------------------------------------------
// FlatIndex
// ---------------------------------------------------------------------------

void FlatIndex::save(const std::string& path, const OperationOptions& options) const {
    save_to_file(path, [&](std::ostream& out) { save(out, options); });  // a Cancelled save removes the temporary file
}

void FlatIndex::save(std::ostream& out, const OperationOptions& options) const {
    const auto guard = lock_.settled_read();  // a save reads: searches continue; changes, and a batch midway, wait
    save_unlocked(out, options);
}

void FlatIndex::write_conf(Writer& w) const {
    w.put<std::uint64_t>(dim());
    w.put<std::uint32_t>(static_cast<std::uint32_t>(metric_));
    w.put<std::uint64_t>(quant_.truncate_to);  // version 3: Matryoshka truncation
    write_kept(w, quant_);
    w.put<std::uint8_t>(codes_only() ? 0 : 1);  // vector values follow in NODE (0: codes only)
}

void FlatIndex::write_ivf(Writer& w) const {
    // Settings; when trained, the centroids (unpadded) and each row's list.
    w.put<std::uint64_t>(ivf_.lists);
    w.put<std::uint64_t>(ivf_.probes);
    w.put<std::uint64_t>(ivf_.train_after);
    w.put<std::uint8_t>(ivf_trained() ? 1 : 0);
    if (!ivf_trained()) return;
    const std::size_t stride = vectors_.stride();
    w.put<std::uint64_t>(lists_.size());
    for (std::size_t l = 0; l < lists_.size(); ++l) w.put_floats(centroids_.data() + l * stride, indexed_dim());
    for (std::uint32_t l : list_of_) w.put<std::uint32_t>(l);
}

void FlatIndex::save_unlocked(std::ostream& out, const OperationOptions& options) const {
    const persist::StreamErrorsThrow errors(out);
    detail::OperationControl control(options, vectors_.size());  // progress counts records written
    persist::write_header(out, IndexKind::Flat);
    persist::write_section(out, kConf, [&](Writer& w) {
        write_conf(w);
    });
    persist::write_section(out, kNode, [&](Writer& w) {
        w.put<std::uint64_t>(vectors_.size());
        for (NodeId n = 0; n < vectors_.size(); ++n) {
            w.put<std::uint64_t>(ids_.external(n));
            if (!codes_only()) w.put_floats(vectors_.get(n).data(), indexed_dim());
            if (originals_) w.put_floats(originals_->view(n).data(), originals_->row_values());  // version 2: cosine originals (3: and truncation)
            if (!w.counting()) control.advance();
        }
    });
    persist::write_section(out, kCodec, [&](Writer& w) { write_codec(w, quant_, codec_.get(), codes_.data(), vectors_.size()); });
    persist::write_section(out, kIvf, [&](Writer& w) {
        write_ivf(w);
    });
    persist::write_section(out, kMeta, [&](Writer& w) { metadata_.save(w); });
    write_end(out);
    control.finish();
}

std::pair<std::unique_ptr<FlatIndex>, bool> FlatIndex::read_conf(Reader& r) {
    const std::size_t dim = read_dim(r);
    const Metric metric = read_metric(r);
    QuantizationParams truncation;
    bool values = true;  // versions 1 and 2 always hold vector values
    if (r.version() >= 3) {
        truncation.truncate_to = static_cast<std::size_t>(r.get<std::uint64_t>());
        read_kept(r, truncation);
        values = read_flag(r, "vector-values flag");
    }
    auto index = std::make_unique<FlatIndex>(dim, metric, Schema::dynamic(), truncation);  // checks the truncation
    return {std::move(index), values};
}

void FlatIndex::read_ivf(Reader& r) {
    const std::size_t stored = indexed_dim();
    IvfParams ivf;
    ivf.lists = static_cast<std::size_t>(r.get<std::uint64_t>());
    ivf.probes = static_cast<std::size_t>(r.get<std::uint64_t>());
    ivf.train_after = static_cast<std::size_t>(r.get<std::uint64_t>());
    validate(ivf);  // invalid settings become a FormatError (see guarded_load)
    if (metric_ == Metric::Hamming && ivf.lists > 0) throw FormatError("a Hamming index cannot have an inverted file");
    ivf_ = ivf;
    const auto trained = r.get<std::uint8_t>();
    if (trained > 1 || (trained == 1 && ivf.lists == 0)) throw FormatError("invalid inverted-file training flag");
    if (trained == 1) {
        const std::size_t stride = vectors_.stride(), rows = vectors_.size();
        const auto lists = r.get_count(4 * std::uint64_t(stored), "lists");
        if (lists == 0 || lists > ivf.lists) throw FormatError("invalid number of trained lists");
        std::vector<float> centroids(static_cast<std::size_t>(lists) * stride, 0.0f);
        for (std::size_t l = 0; l < lists; ++l) {
            r.get_floats(centroids.data() + l * stride, stored);
            for (std::size_t j = 0; j < stored; ++j)
                // GCOVR_EXCL_BR_LINE: unreachable today, the reader rejects every non-finite float;
                // kept in case that ever changes (a centroid must be finite)
                if (!std::isfinite(centroids[l * stride + j])) throw FormatError("a list centroid is not finite");  // GCOVR_EXCL_BR_LINE
        }
        if (r.section_left() != 4 * std::uint64_t(rows)) throw FormatError("list numbers do not match the vectors");
        std::vector<std::vector<NodeId>> members(static_cast<std::size_t>(lists));
        std::vector<std::uint32_t> list_of(rows), pos(rows);
        for (std::size_t row = 0; row < rows; ++row) {
            const auto l = r.get<std::uint32_t>();
            if (l >= lists) throw FormatError("a vector is in a list that does not exist");
            list_of[row] = l;
            pos[row] = static_cast<std::uint32_t>(members[l].size());
            members[l].push_back(static_cast<NodeId>(row));
        }
        centroids_ = std::move(centroids);  // derived data (members, positions) rebuilt, not read
        lists_ = std::move(members);
        list_of_ = std::move(list_of);
        pos_ = std::move(pos);
    }
}

std::unique_ptr<FlatIndex> FlatIndex::load(const std::string& path, const LoadOptions& options) {
    std::ifstream file = open_for_reading(path);
    return load(file, options);
}

std::unique_ptr<FlatIndex> FlatIndex::load(std::istream& in, const LoadOptions& options) {
    return guarded_load([&] {
        if (is_mapped_layout(in)) return load_mapped_layout(in, options.verify_checksum);
        Reader r(in, options.verify_checksum);
        r.read_header(IndexKind::Flat);

        r.begin_section(kConf, "CONF");
        auto [index, values] = read_conf(r);
        r.end_section();
        const std::size_t dim = index->dim();
        const Metric metric = index->metric();
        const std::size_t stored = index->indexed_dim();
        if (!values) index->vectors_.drop_values();  // codes only: checked against CODC below

        // Vectors are stored as saved (already normalized for cosine), bypassing add().
        r.begin_section(kNode, "NODE");
        // Version 2 cosine files hold each original after the stored vector; for
        // version 1 files the stored (normalized) vector stands in for it.
        // Version 2 and later hold each vector as given exactly when the index keeps
        // them (version 1 never did: the stored vector stands in, for cosine).
        const bool has_original = r.version() >= 2 && index->originals_.has_value();
        const auto n = r.get_count(8 + (values ? 4 * std::uint64_t(stored) : 0) + (has_original ? 4 * std::uint64_t(index->originals_->row_values()) : 0), "vectors");
        std::vector<float> v(stored), original(dim);
        std::vector<std::uint32_t> row;
        for (std::uint64_t i = 0; i < n; ++i) {
            const auto id = r.get<std::uint64_t>();
            if (values) r.get_floats(v.data(), stored);  // codes only: v stays zero, and is not stored
            if (metric == Metric::Hamming && !valid_packed_bits(v.data(), dim)) throw FormatError("a stored vector does not hold packed bits");
            if (has_original) read_original(r, *index->originals_, row, original);
            index->ids_.add(id);  // a repeated user ID throws (and becomes a FormatError)
            index->vectors_.add(v);
            if (index->originals_) index->originals_->add(has_original ? original : v);
        }
        r.end_section();
        index->live_ = static_cast<std::size_t>(n);

        if (r.version() >= 3) {
            r.begin_section(kCodec, "CODC");
            LoadedCodec c = read_codec(r, stored, metric, index->vectors_.size());
            c.params.truncate_to = index->quant_.truncate_to;  // set by CONF, like the next one
            c.params.keep_full_vectors = index->quant_.keep_full_vectors;
            c.params.originals = index->quant_.originals;
            r.end_section();
            index->quant_ = c.params;
            index->codec_ = std::move(c.codec);
            index->codes_ = std::move(c.codes);
            index->make_blocks();
        }
        // Codes only: there must be codes, and only when full vectors are not kept.
        if (!values && (!index->codec_ || !index->codec_->trained() || index->quant_.keep_full_vectors))
            throw FormatError("an index without vector values needs a trained codec and keep_full_vectors off");
        if (r.version() >= 3) {
            r.begin_section(kIvf, "IVFL");
            index->read_ivf(r);
            r.end_section();
        }
        r.begin_section(kMeta, "META");
        index->metadata_ = MetadataStore::load(r, index->vectors_.size(), [](NodeId) { return true; });
        r.end_section();
        read_end(r);
        return std::move(index);  // a structured binding is not moved by itself
    });
}

// ---------------------------------------------------------------------------
// HnswIndex
// ---------------------------------------------------------------------------

void HnswIndex::save(const std::string& path, const OperationOptions& options) const {
    save_to_file(path, [&](std::ostream& out) { save(out, options); });  // a Cancelled save removes the temporary file
}

void HnswIndex::save(std::ostream& out, const OperationOptions& options) const {
    const auto guard = lock_.settled_read();  // a save reads: searches continue; changes, and a batch midway, wait
    save_unlocked(out, options);
}

void HnswIndex::write_conf(Writer& w) const {
    w.put<std::uint64_t>(dim());
    w.put<std::uint32_t>(static_cast<std::uint32_t>(metric_));
    w.put<std::uint64_t>(params_.M);
    w.put<std::uint64_t>(params_.ef_construction);
    w.put<std::uint64_t>(params_.seed);
    w.put<std::uint8_t>(params_.repair_on_remove ? 1 : 0);
    w.put<std::uint64_t>(planner_.max_exact_matches);
    w.put<double>(planner_.max_exact_fraction);
    w.put<std::uint64_t>(planner_.sample_size);
    w.put<double>(planner_.max_ef_multiplier);
    w.put<std::uint64_t>(params_.quantization.truncate_to);  // version 3: Matryoshka truncation
    write_kept(w, params_.quantization);
    w.put<std::uint8_t>(codes_only() ? 0 : 1);  // vector values follow in NODE (0: codes only)
    // Only where one differs from its default: other files stay as before, and older versions read them.
    if (!acorn_defaults(planner_)) {
        w.put<double>(planner_.acorn_below);
        w.put<double>(planner_.acorn_ef_multiplier);
        w.put<double>(planner_.fallback_factor);
        w.put<double>(planner_.correlation_below);
        w.put<std::uint64_t>(planner_.seeds);
    }
}

void HnswIndex::save_unlocked(std::ostream& out, const OperationOptions& options) const {
    const persist::StreamErrorsThrow errors(out);
    detail::OperationControl control(options, storage_.size());  // progress counts records written
    const IdMap& ids = storage_.ids();
    const GraphStorage& graph = storage_.graph();
    persist::write_header(out, IndexKind::Hnsw);
    persist::write_section(out, kConf, [&](Writer& w) {
        write_conf(w);
    });
    persist::write_section(out, kNode, [&](Writer& w) {
        w.put<std::uint64_t>(storage_.size());
        for (NodeId n = 0; n < storage_.size(); ++n) {
            const int level = graph.level(n);
            w.put<std::uint64_t>(ids.external(n));
            w.put<std::uint8_t>(ids.is_deleted(n) ? 1 : 0);
            w.put<std::uint8_t>(static_cast<std::uint8_t>(level));
            if (!codes_only()) w.put_floats(storage_.vectors().get(n).data(), indexed_dim());
            if (storage_.originals()) w.put_floats(storage_.originals()->view(n).data(), storage_.originals()->row_values());  // version 2: cosine originals (3: and truncation)
            if (!w.counting()) control.advance();
            for (int l = 0; l <= level; ++l) {
                const auto links = graph.links(n, l);
                const std::size_t count = GraphStorage::count(links);
                w.put<std::uint32_t>(static_cast<std::uint32_t>(count));
                w.put_u32s(links.data(), count);
            }
        }
    });
    persist::write_section(out, kCodec, [&](Writer& w) {
        write_codec(w, params_.quantization, codec_.get(), codes_.data(), storage_.size());
    });
    persist::write_section(out, kStat, [&](Writer& w) {
        w.put<std::uint32_t>(entry_);
        w.put<std::int32_t>(max_level_);
        w.put<std::uint64_t>(free_slots_.size());
        w.put_u32s(free_slots_.data(), free_slots_.size());
        w.put<std::uint64_t>(rng_.state);  // the whole generator state: portable by construction
    });
    persist::write_section(out, kMeta, [&](Writer& w) { metadata_.save(w); });
    write_end(out);
    control.finish();
}

std::pair<std::unique_ptr<HnswIndex>, bool> HnswIndex::read_conf(Reader& r) {
    const std::size_t dim = read_dim(r);
    const Metric metric = read_metric(r);
    HnswParams params;
    params.M = static_cast<std::size_t>(r.get<std::uint64_t>());
    params.ef_construction = static_cast<std::size_t>(r.get<std::uint64_t>());
    params.seed = r.get<std::uint64_t>();
    const auto repair = r.get<std::uint8_t>();
    if (repair > 1) throw FormatError("invalid repair flag");
    params.repair_on_remove = repair == 1;
    PlannerParams planner;
    planner.max_exact_matches = static_cast<std::size_t>(r.get<std::uint64_t>());
    planner.max_exact_fraction = r.get<double>();
    planner.sample_size = static_cast<std::size_t>(r.get<std::uint64_t>());
    planner.max_ef_multiplier = r.get<double>();
    bool values = true;  // versions 1 and 2 always hold vector values
    if (r.version() >= 3) {
        params.quantization.truncate_to = static_cast<std::size_t>(r.get<std::uint64_t>());
        read_kept(r, params.quantization);
        values = read_flag(r, "vector-values flag");
    }
    if (r.section_left() > 0) {  // see write_conf
        planner.acorn_below = r.get<double>();
        planner.acorn_ef_multiplier = r.get<double>();
        planner.fallback_factor = r.get<double>();
        planner.correlation_below = r.get<double>();
        planner.seeds = static_cast<std::size_t>(r.get<std::uint64_t>());
    }
    validate(planner);
    auto index = std::make_unique<HnswIndex>(dim, metric, params);  // checks the settings, including the truncation
    index->planner_ = planner;
    return {std::move(index), values};
}

std::unique_ptr<HnswIndex> HnswIndex::load(const std::string& path, const LoadOptions& options) {
    std::ifstream file = open_for_reading(path);
    return load(file, options);
}

std::unique_ptr<HnswIndex> HnswIndex::load(std::istream& in, const LoadOptions& options) {
    return guarded_load([&] {
        if (is_mapped_layout(in)) return load_mapped_layout(in, options.verify_checksum);
        Reader r(in, options.verify_checksum);
        r.read_header(IndexKind::Hnsw);

        r.begin_section(kConf, "CONF");
        auto [index, values] = read_conf(r);
        r.end_section();
        const std::size_t dim = index->dim();
        const Metric metric = index->metric();
        const HnswParams params = index->params();
        const std::size_t stored = index->indexed_dim();
        if (!values) index->storage_.drop_vector_values();  // codes only: checked against CODC below

        // Every slot, live or removed, with its level, vector and links.
        r.begin_section(kNode, "NODE");
        const bool has_original = r.version() >= 2 && index->storage_.originals() != nullptr;  // see FlatIndex::load
        const auto n = r.get_count(8 + 1 + 1 + (values ? 4 * std::uint64_t(stored) : 0) + (has_original ? 4 * std::uint64_t(index->storage_.originals()->row_values()) : 0) + 4, "vectors");
        if (n >= kEmpty) throw FormatError("too many vectors");  // GCOVR_EXCL_BR_LINE: needs a file over 100 GB
        const std::size_t M0 = 2 * params.M;
        std::vector<float> v(stored), original(dim);
        std::vector<std::uint32_t> row;
        std::vector<NodeId> links;
        std::vector<std::uint8_t> removed(static_cast<std::size_t>(n));
        std::vector<int> levels(static_cast<std::size_t>(n));
        Storage& st = index->storage_;
        st.ids().reserve_slots(static_cast<std::size_t>(n));
        st.ids().reserve_entries(static_cast<std::size_t>(n));
        st.graph().reserve(static_cast<std::size_t>(n));
        for (NodeId slot = 0; slot < n; ++slot) {
            const auto id = r.get<std::uint64_t>();
            const auto is_removed = r.get<std::uint8_t>();
            if (is_removed > 1) throw FormatError("invalid removed flag");
            const int level = r.get<std::uint8_t>();
            if (values) r.get_floats(v.data(), stored);  // codes only: v stays zero, and is not stored
            if (metric == Metric::Hamming && !valid_packed_bits(v.data(), dim)) throw FormatError("a stored vector does not hold packed bits");
            if (has_original) read_original(r, *index->storage_.originals(), row, original);
            const std::span<const float> as_given = has_original ? std::span<const float>(original) : std::span<const float>(v);
            if (is_removed) {
                st.insert_unmapped(id, v, level, as_given);  // holds its old user ID, not findable
                st.ids().retire(slot);
            } else {
                st.insert(id, v, level, as_given);  // a repeated live user ID throws
            }
            removed[slot] = is_removed;
            levels[slot] = level;
            for (int l = 0; l <= level; ++l) {
                const auto count = r.get<std::uint32_t>();
                if (count > (l == 0 ? M0 : params.M)) throw FormatError("a link list is longer than its capacity");
                links.resize(count);
                r.get_u32s(links.data(), count);
                for (std::uint32_t i = 0; i < count; ++i) {
                    const NodeId nb = links[i];
                    if (nb >= n || nb == slot) throw FormatError("a link points outside the index or to itself");
                    for (std::uint32_t j = 0; j < i; ++j)
                        if (links[j] == nb) throw FormatError("a repeated link");
                }
                st.graph().set_links(slot, l, links);
            }
        }
        r.end_section();

        // Entry point, top level, free slots, random generator.
        if (r.version() >= 3) {
            r.begin_section(kCodec, "CODC");
            LoadedCodec c = read_codec(r, stored, metric, static_cast<std::size_t>(n));
            c.params.truncate_to = index->params_.quantization.truncate_to;  // set by CONF, like the next one
            c.params.keep_full_vectors = index->params_.quantization.keep_full_vectors;
            c.params.originals = index->params_.quantization.originals;
            r.end_section();
            index->params_.quantization = c.params;
            index->codec_ = std::move(c.codec);
            index->codes_ = std::move(c.codes);
        }
        // Codes only: there must be codes, and only when full vectors are not kept.
        if (!values && (!index->codec_ || !index->codec_->trained() || index->params_.quantization.keep_full_vectors))
            throw FormatError("an index without vector values needs a trained codec and keep_full_vectors off");

        r.begin_section(kStat, "STAT");
        const auto entry = r.get<std::uint32_t>();
        const auto max_level = r.get<std::int32_t>();
        const auto free_count = r.get_count(4, "free slots");
        std::size_t live = 0, removed_count = 0;
        int top = -1;
        for (NodeId s = 0; s < n; ++s) {
            if (removed[s]) {
                ++removed_count;
            } else {
                ++live;
                top = std::max(top, levels[s]);
            }
        }
        if (live == 0) {
            if (entry != kEmpty || max_level != -1) throw FormatError("an empty index must have no entry point");
        } else if (entry >= n || removed[entry] || levels[entry] != max_level || max_level != top) {
            throw FormatError("invalid entry point or top level");
        }
        if (free_count != removed_count) throw FormatError("the free list does not match the removed vectors");
        std::vector<NodeId> free_slots;
        free_slots.reserve(static_cast<std::size_t>(free_count));
        std::vector<bool> seen(static_cast<std::size_t>(n), false);
        for (std::uint64_t i = 0; i < free_count; ++i) {
            const auto s = r.get<std::uint32_t>();
            if (s >= n || !removed[s] || seen[s]) throw FormatError("invalid free list");
            seen[s] = true;
            free_slots.push_back(s);
        }
        index->rng_.state = r.get<std::uint64_t>();  // any value is a valid state
        r.end_section();
        index->entry_ = entry;
        index->max_level_ = max_level;
        index->live_ = live;
        index->free_slots_ = std::move(free_slots);

        r.begin_section(kMeta, "META");
        index->metadata_ = MetadataStore::load(r, static_cast<std::size_t>(n), [&](NodeId s) { return !removed[s]; });
        r.end_section();
        read_end(r);
        return std::move(index);  // a structured binding is not moved by itself
    });
}

}  // namespace vecdb