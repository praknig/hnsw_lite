/**
 * @file json.cpp
 * @brief The JSON reader, and writing numbers and strings.
 */
#include "json.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <version>

namespace vecdb::json {

namespace {

constexpr int kMaxDepth = 512;

[[noreturn]] void wrong(std::string_view what, const char* wanted) {
    throw std::invalid_argument(std::string(what) + ": expected " + wanted);
}

/// The digits of a finite `v`, enough to tell it from its neighbors.
template <class T>
std::string shortest(T v) {
#if defined(__cpp_lib_to_chars)
    char buf[48];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, r.ptr);
#else  // a standard library without to_chars for doubles
    const auto text = [&](int digits) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out.precision(digits);
        out << v;
        return out.str();
    };
    for (int digits = std::numeric_limits<T>::digits10; digits < std::numeric_limits<T>::max_digits10; ++digits) {
        const std::string s = text(digits);
        std::istringstream in(s);
        in.imbue(std::locale::classic());
        T back = 0;
        if (in >> back && back == v) return s;
    }
    return text(std::numeric_limits<T>::max_digits10);
#endif
}

}  // namespace

std::size_t utf8_length(std::string_view s) {
    const auto at = [&](std::size_t i) { return static_cast<unsigned char>(s[i]); };
    if (s.empty()) return 0;
    const unsigned c = at(0);
    if (c < 0x80) return 1;
    const std::size_t n = c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
    if (n == 0 || s.size() < n) return 0;
    for (std::size_t j = 1; j < n; ++j)
        if ((at(j) & 0xC0) != 0x80) return 0;
    if ((c == 0xE0 && at(1) < 0xA0) || (c == 0xF0 && at(1) < 0x90)) return 0;    // longer than needed
    if ((c == 0xED && at(1) >= 0xA0) || (c == 0xF4 && at(1) >= 0x90)) return 0;  // a surrogate; above U+10FFFF
    return n;
}

std::string number(double v) {
    if (!std::isfinite(v)) return "null";
    return shortest(v);
}
std::string number(float v) {
    if (!std::isfinite(v)) return "null";
    return shortest(v);
}

void append_quoted(std::string& out, std::string_view s) {
    out += '"';
    for (std::size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"' || c == '\\') (out += '\\') += char(c), ++i;
        else if (c == '\n') out += "\\n", ++i;
        else if (c == '\t') out += "\\t", ++i;
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", unsigned(c));
            out += buf;
            ++i;
        } else if (const std::size_t n = utf8_length(s.substr(i))) {
            out.append(s.substr(i, n));
            i += n;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    out += '"';
}

std::string quote(std::string_view s) {
    std::string out;
    append_quoted(out, s);
    return out;
}

// ---------------------------------------------------------------- reading

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    Value document() {
        Value v = value(0);
        space();
        if (at_ != s_.size()) fail("something follows the value");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& why) const { throw std::invalid_argument("JSON, at byte " + std::to_string(at_) + ": " + why); }
    void space() {
        while (at_ < s_.size() && (s_[at_] == ' ' || s_[at_] == '\n' || s_[at_] == '\t' || s_[at_] == '\r')) ++at_;
    }
    char peek() const { return at_ < s_.size() ? s_[at_] : '\0'; }
    void expect(char c) {
        if (at_ >= s_.size()) fail(std::string("ends where '") + c + "' is expected");
        if (s_[at_] != c) fail(std::string("expected '") + c + "'");
        ++at_;
    }
    void word(std::string_view w) {
        if (s_.substr(at_, w.size()) != w) fail("not a JSON value");
        at_ += w.size();
    }

    Value value(int depth) {
        if (depth > kMaxDepth) fail("nested too deep");
        space();
        if (at_ >= s_.size()) fail("ends where a value is expected");
        Value v;
        switch (s_[at_]) {
            case '{': object(v, depth); break;
            case '[': array(v, depth); break;
            case '"':
                v.type_ = Value::Type::String;
                v.s_ = string();
                break;
            case 't': word("true"); v.type_ = Value::Type::Bool; v.b_ = true; break;
            case 'f': word("false"); v.type_ = Value::Type::Bool; break;
            case 'n': word("null"); break;
            default: number(v);
        }
        return v;
    }

    void object(Value& v, int depth) {
        v.type_ = Value::Type::Object;
        ++at_;
        space();
        if (peek() == '}') {
            ++at_;
            return;
        }
        std::unordered_set<std::string> seen;  // of larger objects
        while (true) {
            space();
            if (peek() != '"') fail("expected a key in quotes");
            std::string key = string();
            const bool repeated = v.members_.size() < 16 ? std::any_of(v.members_.begin(), v.members_.end(), [&](const auto& m) { return m.first == key; }) : seen.count(key) != 0;
            if (repeated) fail("the key " + quote(key) + " is repeated");
            space();
            expect(':');
            v.members_.emplace_back(std::move(key), value(depth + 1));
            if (v.members_.size() == 16)
                for (const auto& m : v.members_) seen.insert(m.first);
            else if (v.members_.size() > 16) seen.insert(v.members_.back().first);
            space();
            if (peek() == ',') {
                ++at_;
                continue;
            }
            expect('}');
            return;
        }
    }

    void array(Value& v, int depth) {
        v.type_ = Value::Type::Array;
        ++at_;
        space();
        if (peek() == ']') {
            ++at_;
            return;
        }
        while (true) {
            Value item = value(depth + 1);
            constexpr std::int64_t kExact = std::int64_t(1) << 53;
            const bool plain = item.type_ == Value::Type::Double || (item.type_ == Value::Type::Int && item.i_ >= -kExact && item.i_ <= kExact);
            if (plain && v.items_.empty()) {
                v.numbers_.push_back(item.type_ == Value::Type::Double ? item.d_ : double(item.i_));
            } else {
                for (std::size_t i = 0; i < v.numbers_.size(); ++i) v.items_.push_back(v[i]);  // not only numbers after all
                v.numbers_.clear();
                v.items_.push_back(std::move(item));
            }
            space();
            if (peek() == ',') {
                ++at_;
                continue;
            }
            expect(']');
            return;
        }
    }

    unsigned hex4() {
        unsigned out = 0;
        for (int i = 0; i < 4; ++i, ++at_) {
            const char c = peek();
            if (c >= '0' && c <= '9') out = out * 16 + unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') out = out * 16 + unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out = out * 16 + unsigned(c - 'A' + 10);
            else fail("\\u needs four hexadecimal digits");
        }
        return out;
    }

    static void put(std::string& out, unsigned c) {
        if (c < 0x80) out += char(c);
        else if (c < 0x800) (out += char(0xC0 | c >> 6)) += char(0x80 | (c & 63));
        else if (c < 0x10000) ((out += char(0xE0 | c >> 12)) += char(0x80 | (c >> 6 & 63))) += char(0x80 | (c & 63));
        else (((out += char(0xF0 | c >> 18)) += char(0x80 | (c >> 12 & 63))) += char(0x80 | (c >> 6 & 63))) += char(0x80 | (c & 63));
    }

    std::string string() {
        ++at_;
        std::string out;
        while (true) {
            if (at_ >= s_.size()) fail("a string without an end");
            const unsigned char c = static_cast<unsigned char>(s_[at_]);
            if (c == '"') {
                ++at_;
                return out;
            }
            if (c < 0x20) fail("a control character in a string must be escaped");
            if (c != '\\') {
                const std::size_t n = utf8_length(s_.substr(at_));
                if (n == 0) fail("not UTF-8");
                out.append(s_.substr(at_, n));
                at_ += n;
                continue;
            }
            ++at_;
            const char e = peek();
            ++at_;
            switch (e) {
                case '"': case '\\': case '/': out += e; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned c1 = hex4();
                    if (c1 >= 0xD800 && c1 < 0xDC00 && s_.substr(at_, 2) == "\\u") {
                        const std::size_t back = at_;
                        at_ += 2;
                        const unsigned c2 = hex4();
                        if (c2 >= 0xDC00 && c2 < 0xE000) c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                        else at_ = back;
                    }
                    put(out, c1 >= 0xD800 && c1 < 0xE000 ? 0xFFFD : c1);  // half a pair (as JavaScript may send): replaced
                    break;
                }
                default: --at_; fail("unknown escape");
            }
        }
    }

    void digits() {
        if (!(peek() >= '0' && peek() <= '9')) fail("not a JSON value");
        while (peek() >= '0' && peek() <= '9') ++at_;
    }

    void number(Value& v) {
        const std::size_t from = at_;
        const bool minus = peek() == '-';
        if (minus) ++at_;
        if (peek() == '0') ++at_;  // and nothing after it: 01 is no number
        else digits();
        bool whole = true;
        if (peek() == '.') whole = false, ++at_, digits();
        if (peek() == 'e' || peek() == 'E') {
            whole = false;
            ++at_;
            if (peek() == '+' || peek() == '-') ++at_;
            digits();
        }
        const std::string_view text = s_.substr(from, at_ - from);
        if (whole) {
            if (std::from_chars(text.data(), text.data() + text.size(), v.i_).ec == std::errc()) {
                v.type_ = Value::Type::Int;
                return;
            }
            if (!minus && std::from_chars(text.data(), text.data() + text.size(), v.u_).ec == std::errc()) {
                v.type_ = Value::Type::UInt;
                return;
            }
        }
        v.type_ = Value::Type::Double;
        v.d_ = real(text);
        if (!std::isfinite(v.d_)) {
            at_ = from;
            fail("a number beyond the range of a double");
        }
    }

    static double real(std::string_view text) {
#if defined(__cpp_lib_to_chars)
        double d = 0;
        if (std::from_chars(text.data(), text.data() + text.size(), d).ec == std::errc()) return d;
#endif
        // Out of range: strtod tells too large (infinity) from too small (0, or nearly). Its
        // decimal point is the locale's; exponents are not, so the point is written away.
        std::string s;
        long exponent = 0;
        std::size_t i = 0;
        for (bool after = false; i < text.size() && text[i] != 'e' && text[i] != 'E'; ++i)
            if (text[i] == '.') after = true;
            else s += text[i], exponent -= after;
        if (i < text.size()) {
            const bool down = text[i + 1] == '-';
            long given = 0;
            for (++i; i < text.size(); ++i)
                if (text[i] >= '0' && text[i] <= '9' && given < 100000000) given = given * 10 + (text[i] - '0');
            exponent += down ? -given : given;
        }
        return std::strtod((s + "e" + std::to_string(exponent)).c_str(), nullptr);
    }

    std::string_view s_;
    std::size_t at_ = 0;
};

Value Value::parse(std::string_view text) { return Parser(text).document(); }

bool Value::boolean(std::string_view what) const {
    if (type_ != Type::Bool) wrong(what, "true or false");
    return b_;
}

double Value::number(std::string_view what) const {
    if (!is_number()) wrong(what, "a number");
    return type_ == Type::Int ? double(i_) : type_ == Type::UInt ? double(u_) : d_;
}

std::int64_t Value::integer(std::string_view what) const {
    if (type_ == Type::Int) return i_;
    if (type_ == Type::Double && d_ == std::floor(d_) && d_ >= -9223372036854775808.0 && d_ < 9223372036854775808.0) return static_cast<std::int64_t>(d_);
    wrong(what, "an integer");
}

std::uint64_t Value::whole(std::string_view what) const {
    if (type_ == Type::UInt) return u_;
    if (type_ == Type::Int && i_ >= 0) return static_cast<std::uint64_t>(i_);
    if (type_ == Type::Double && d_ == std::floor(d_) && d_ >= 0 && d_ < 18446744073709551616.0) return static_cast<std::uint64_t>(d_);
    wrong(what, "an integer of 0 or more");
}

const std::string& Value::string(std::string_view what) const {
    if (type_ != Type::String) wrong(what, "a string");
    return s_;
}

std::vector<double> Value::numbers(std::string_view what) const {
    if (type_ != Type::Array) wrong(what, "an array of numbers");
    if (items_.empty()) return numbers_;
    std::vector<double> out;
    out.reserve(items_.size());
    for (const Value& v : items_) {  // very large integers among them, or something else
        if (!v.is_number()) wrong(what, "an array of numbers");
        out.push_back(v.number(what));
    }
    return out;
}

std::vector<float> Value::floats(std::string_view what) const {
    const std::vector<double> n = numbers(what);
    std::vector<float> out;
    out.reserve(n.size());
    for (const double d : n) {
        if (std::abs(d) > double(std::numeric_limits<float>::max())) throw std::invalid_argument(std::string(what) + ": a value beyond the range of a float");
        out.push_back(static_cast<float>(d));
    }
    return out;
}

const std::vector<std::pair<std::string, Value>>& Value::object(std::string_view what) const {
    if (type_ != Type::Object) wrong(what, "an object");
    return members_;
}

Value Value::operator[](std::size_t i) const {
    if (numbers_.empty()) return items_.at(i);
    Value v;
    const double d = numbers_.at(i);
    if (d == std::floor(d) && std::abs(d) <= 9007199254740992.0) v.type_ = Type::Int, v.i_ = static_cast<std::int64_t>(d);
    else v.type_ = Type::Double, v.d_ = d;
    return v;
}

const Value* Value::find(std::string_view key) const {
    for (const auto& [k, v] : members_)
        if (k == key) return &v;
    return nullptr;
}

}  // namespace vecdb::json
