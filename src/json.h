/**
 * @file json.h
 * @brief A small JSON reader and the pieces to write JSON with. Internal: used by the C
 *        interface, the server and the metrics' export.
 */
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vecdb::json {

/// A parsed value. An array of nothing but numbers (each exact as a double) is kept as
/// doubles: a batch of embeddings takes 8 bytes a value, not a Value each.
class Value {
public:
    enum class Type { Null, Bool, Int, UInt, Double, String, Array, Object };  // UInt: above the int64 range

    /// Reads exactly one value. Throws std::invalid_argument, naming the place, for anything
    /// that is not JSON (RFC 8259: no comments, no trailing commas), a repeated object key,
    /// bytes that are not UTF-8, a number beyond a double's range, or nesting deeper than 512.
    static Value parse(std::string_view text);

    Value() = default;
    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_number() const { return type_ == Type::Int || type_ == Type::UInt || type_ == Type::Double; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    // Each throws std::invalid_argument, naming `what`, if the value is of another kind.
    bool boolean(std::string_view what) const;
    double number(std::string_view what) const;
    std::int64_t integer(std::string_view what) const;    // 5.0 is one, 5.5 is not
    std::uint64_t whole(std::string_view what) const;     // an integer of 0 or more
    const std::string& string(std::string_view what) const;
    std::vector<float> floats(std::string_view what) const;  // of an array of numbers
    std::vector<double> numbers(std::string_view what) const;
    const std::vector<std::pair<std::string, Value>>& object(std::string_view what) const;
    /// An array's elements.
    std::size_t size() const { return numbers_.empty() ? items_.size() : numbers_.size(); }
    Value operator[](std::size_t i) const;
    /// An object's member, or null (the pointer) if it has none.
    const Value* find(std::string_view key) const;

private:
    friend class Parser;
    Type type_ = Type::Null;
    bool b_ = false;
    std::int64_t i_ = 0;
    std::uint64_t u_ = 0;
    double d_ = 0;
    std::string s_;
    std::vector<double> numbers_;
    std::vector<Value> items_;
    std::vector<std::pair<std::string, Value>> members_;
};

/// The shortest text that reads back as the same number, in any locale; "null" for NaN and
/// infinity, which JSON does not have.
std::string number(double v);
std::string number(float v);
/// In quotes and escaped. Bytes that are not UTF-8 become U+FFFD.
std::string quote(std::string_view s);
void append_quoted(std::string& out, std::string_view s);
/// How many bytes the UTF-8 character starting `s` takes; 0 if it is not one.
std::size_t utf8_length(std::string_view s);

}  // namespace vecdb::json
