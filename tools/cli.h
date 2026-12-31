/**
 * @file cli.h
 * @brief What the parts of the command-line tool share: opening any file or durable
 *        directory, exporting it, and the commands of other source files.
 */
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "collection.h"
#include "disk_index.h"
#include "flat_index.h"
#include "hnsw_index.h"
#include "inspect.h"
#include "multivector.h"
#include "sparse.h"

namespace cli {

/// Wrong arguments: the message, then the usage text, and exit status 2.
struct Usage : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// A copy of a durable directory in the system's temporary folder, removed on exit.
struct TempCopy {
    std::filesystem::path dir;
    explicit TempCopy(const std::string& source);
    ~TempCopy();
    TempCopy(const TempCopy&) = delete;
    TempCopy& operator=(const TempCopy&) = delete;

private:
    void remove() noexcept;
};

/// What a path holds, loaded.
struct Loaded {
    vecdb::StoredInfo info;
    vecdb::RecoveryStats recovery;
    std::unique_ptr<TempCopy> copy;  // declared first: destroyed after the index closes
    std::unique_ptr<vecdb::HnswIndex> hnsw;
    std::unique_ptr<vecdb::FlatIndex> flat;
    std::unique_ptr<vecdb::SparseIndex> sparse;
    std::unique_ptr<vecdb::MultiVectorIndex> multi;
    std::unique_ptr<vecdb::Collection> collection;
    std::unique_ptr<vecdb::DiskIndex> disk;

    /// Vectors, or documents.
    std::size_t size() const;
};

/// A durable directory is recovered from a temporary copy, unless `in_place`: then the
/// directory itself is opened, and changes to what is returned change it.
Loaded load(const std::string& path, bool in_place = false);

/// Writes every record or document (`limit` of them, 0: all); returns how many.
std::size_t export_all(const Loaded& l, std::ostream& out, bool csv, bool vectors, std::size_t limit);

/// Throws Usage if writing the file `output` would destroy `input`: they are the same, or
/// `output` lies in the directory `input`. `why` is the message.
void refuse_over(const std::string& input, const std::string& output, const char* why);

/// Writes a text file as save() writes an index: whole, or an existing one stays as it was.
/// What is there and no file (a pipe, /dev/stdout) is written to directly.
void write_text(const std::string& path, const std::function<void(std::ostream&)>& write);

std::string with_commas(std::uint64_t n);
/// The value after the option args[i], which moves on to it; Usage if there is none.
inline const std::string& value_after(const std::vector<std::string>& args, std::size_t& i) {
    if (i + 1 >= args.size()) throw Usage(args[i] + " needs a value");
    return args[++i];
}
/// A whole number given to the option `name`; Usage if it is not one.
std::size_t count_arg(const std::string& name, const std::string& value);

/// The commands, each with the arguments after its name; they return the exit status.
int cmd_compact(const std::vector<std::string>& args);
int cmd_convert(const std::vector<std::string>& args);
int cmd_serve(const std::vector<std::string>& args);

}  // namespace cli
