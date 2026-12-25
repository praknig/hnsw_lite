/**
 * @file http.h
 * @brief Reading HTTP/1.1 requests as they arrive. Internal: used by the server (server.h).
 *
 * Strict where being lenient has let requests slip past proxies (both lengths given, line
 * feeds without carriage returns, spaces before a colon, folded headers): those are refused.
 */
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vecdb::http {

struct Request {
    std::string method;
    std::vector<std::string> path;                           // its parts, decoded: /a/b%2Fc is "a", "b/c"
    std::string target;                                      // as it came
    std::vector<std::pair<std::string, std::string>> query;  // decoded
    std::vector<std::pair<std::string, std::string>> headers;  // names in lower case
    std::string body;
    bool keep_alive = true;

    /// A header's value, or null. (One given twice: the first.)
    const std::string* header(std::string_view name) const;
};

class Parser {
public:
    struct Limits {
        std::size_t head = 16 << 10;  // request line and headers
        std::size_t body = 64 << 20;
    };
    enum class State { More, Ready, Failed };

    explicit Parser(Limits limits) : limits_(limits) {}

    /// Takes bytes as they come.
    void append(const char* data, std::size_t n) { in_.append(data, n); }
    /// Whether a request is complete (take() it), needs more bytes, or can never be.
    State advance();
    /// The request that is Ready. What came after it stays, for the next.
    Request take();

    // When Failed: the status to answer with, and why. The connection cannot go on.
    int status() const { return status_; }
    const std::string& why() const { return why_; }

    /// Once after the headers of a request that waits to be told to send its body.
    bool wants_continue();
    /// Nothing of a request has come yet.
    bool idle() const { return stage_ == Stage::Head && in_.empty(); }
    std::size_t buffered() const { return in_.size() + now_.body.size(); }

private:
    enum class Stage { Head, Body, ChunkSize, Chunk, ChunkEnd, Trailers, Done, Failed };
    State fail(int status, std::string why);
    bool read_head(std::string_view head);
    bool read_target();
    /// The line at the start of what is left (without its end), if all of it is there.
    bool line(std::string_view& out);

    Limits limits_;
    Stage stage_ = Stage::Head;
    std::string in_;
    std::size_t at_ = 0;       // of in_: what has been used
    std::size_t scanned_ = 0;  // of in_: no end of the headers before this
    std::size_t need_ = 0;     // bytes of the body or chunk to come
    std::size_t trailers_ = 0;
    bool continue_ = false;
    Request now_;
    int status_ = 0;
    std::string why_;
};

/// "a%20b" to "a b"; false if an escape is broken. `plus`: + is a space (in queries).
bool decode(std::string_view s, std::string& out, bool plus);
const char* reason(int status);

}  // namespace vecdb::http
