/**
 * @file http.cpp
 * @brief Reading HTTP/1.1 requests (http.h).
 */
#include "http.h"

#include <algorithm>
#include <utility>

namespace vecdb::http {

namespace {

bool is_token(std::string_view s) {
    static constexpr std::string_view others = "!#$%&'*+-.^_`|~";
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || others.find(c) != std::string_view::npos; });
}
std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    return out;
}
std::string_view trimmed(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}
int hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
/// Whether a list ("keep-alive, Upgrade") names `what`.
bool lists(std::string_view list, std::string_view what) {
    while (true) {
        const std::size_t comma = list.find(',');
        if (lower(trimmed(list.substr(0, comma))) == what) return true;
        if (comma == std::string_view::npos) return false;
        list.remove_prefix(comma + 1);
    }
}

}  // namespace

bool decode(std::string_view s, std::string& out, bool plus) {
    out.clear();
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%') {
            const int a = i + 2 < s.size() ? hex(s[i + 1]) : -1, b = i + 2 < s.size() ? hex(s[i + 2]) : -1;
            if (a < 0 || b < 0) return false;
            out += static_cast<char>(a * 16 + b);
            i += 2;
        } else {
            out += plus && s[i] == '+' ? ' ' : s[i];
        }
    }
    return true;
}

const char* reason(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 413: return "Content Too Large";
        case 421: return "Misdirected Request";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 505: return "HTTP Version Not Supported";
        default: return "Error";
    }
}

const std::string* Request::header(std::string_view name) const {
    for (const auto& [n, v] : headers)
        if (n == name) return &v;
    return nullptr;
}

Parser::State Parser::fail(int status, std::string why) {
    stage_ = Stage::Failed;
    status_ = status;
    why_ = std::move(why);
    return State::Failed;
}

bool Parser::line(std::string_view& out) {
    const std::size_t end = in_.find("\r\n", at_);
    if (end == std::string::npos) return false;
    out = std::string_view(in_).substr(at_, end - at_);
    at_ = end + 2;
    return true;
}

bool Parser::read_target() {
    std::string_view t = now_.target;
    if (t.rfind("http://", 0) == 0) {  // the absolute form, which proxies are sent
        const std::size_t slash = t.find('/', 7);
        t = slash == std::string_view::npos ? std::string_view("/") : t.substr(slash);
    }
    if (t.empty() || t[0] != '/') return fail(400, "the target is not a path"), false;
    const std::size_t q = t.find('?');
    std::string_view path = t.substr(1, q == std::string_view::npos ? q : q - 1);
    while (!path.empty()) {
        const std::size_t slash = path.find('/');
        std::string part;
        if (!decode(path.substr(0, slash), part, false)) return fail(400, "a broken %-escape in the path"), false;
        now_.path.push_back(std::move(part));
        if (slash == std::string_view::npos) break;
        path.remove_prefix(slash + 1);  // (a slash at the end adds nothing)
    }
    std::string_view query = q == std::string_view::npos ? std::string_view() : t.substr(q + 1);
    while (!query.empty()) {
        const std::size_t amp = query.find('&');
        const std::string_view pair = query.substr(0, amp);
        const std::size_t eq = pair.find('=');
        std::string name, value;
        if (!decode(pair.substr(0, eq), name, true) || !decode(eq == std::string_view::npos ? std::string_view() : pair.substr(eq + 1), value, true)) return fail(400, "a broken %-escape in the query"), false;
        if (!pair.empty()) now_.query.emplace_back(std::move(name), std::move(value));
        if (amp == std::string_view::npos) break;
        query.remove_prefix(amp + 1);
    }
    return true;
}

bool Parser::read_head(std::string_view head) {
    now_ = Request();
    std::size_t end = head.find("\r\n");
    const std::string_view first = head.substr(0, end);
    const std::size_t a = first.find(' '), b = a == std::string_view::npos ? a : first.find(' ', a + 1);
    if (b == std::string_view::npos || !is_token(first.substr(0, a))) return fail(400, "not an HTTP request"), false;
    const std::string_view version = first.substr(b + 1), target = first.substr(a + 1, b - a - 1);
    if (version != "HTTP/1.1" && version != "HTTP/1.0") return fail(version.rfind("HTTP/", 0) == 0 ? 505 : 400, "HTTP/1.1 only"), false;
    if (std::any_of(target.begin(), target.end(), [](char c) { return static_cast<unsigned char>(c) <= 32 || c == 127; })) return fail(400, "a control character in the target"), false;
    now_.method = std::string(first.substr(0, a));
    now_.target = std::string(target);
    if (!read_target()) return false;

    while (end != std::string_view::npos) {
        head.remove_prefix(end + 2);
        end = head.find("\r\n");
        const std::string_view l = head.substr(0, end);
        const std::size_t colon = l.find(':');
        if (colon == std::string_view::npos || !is_token(l.substr(0, colon))) return fail(400, "a malformed header"), false;
        const std::string_view value = trimmed(l.substr(colon + 1));
        if (std::any_of(value.begin(), value.end(), [](char c) { return (static_cast<unsigned char>(c) < 32 && c != '\t') || c == 127; })) return fail(400, "a control character in a header"), false;
        now_.headers.emplace_back(lower(l.substr(0, colon)), std::string(value));
    }
    const auto count = [&](std::string_view name) { return std::count_if(now_.headers.begin(), now_.headers.end(), [&](const auto& h) { return h.first == name; }); };
    const bool old = version == "HTTP/1.0";
    if (count("host") > 1 || (count("host") == 0 && !old)) return fail(400, "exactly one Host header is needed"), false;
    now_.keep_alive = !old;
    if (const std::string* c = now_.header("connection")) now_.keep_alive = old ? lists(*c, "keep-alive") : !lists(*c, "close");

    const std::string *length = now_.header("content-length"), *coding = now_.header("transfer-encoding");
    if (count("content-length") > 1 || count("transfer-encoding") > 1 || (length && coding) || (coding && old)) return fail(400, "the length of the body is given twice"), false;
    need_ = 0;
    stage_ = Stage::Done;
    if (coding) {
        if (lower(*coding) != "chunked") return fail(501, "transfer encodings other than chunked are not supported"), false;
        stage_ = Stage::ChunkSize;
    } else if (length) {
        if (length->empty() || length->find_first_not_of("0123456789") != std::string::npos) return fail(400, "Content-Length is not a number"), false;
        for (const char c : *length) {
            need_ = need_ * 10 + static_cast<std::size_t>(c - '0');
            if (need_ > limits_.body) return fail(413, "the body is larger than " + std::to_string(limits_.body) + " bytes"), false;
        }
        if (need_ != 0) stage_ = Stage::Body;
    }
    const std::string* expect = now_.header("expect");
    if (expect && lower(*expect) == "100-continue" && !old && stage_ != Stage::Done) continue_ = true;
    return true;
}

Parser::State Parser::advance() {
    std::string_view l;
    const auto more = [&] {  // what has been used goes, once for all of it
        in_.erase(0, std::exchange(at_, 0));
        return State::More;
    };
    while (true) {
        switch (stage_) {
            case Stage::Failed: return State::Failed;
            case Stage::Done: return State::Ready;
            case Stage::Head: {
                while (in_.compare(at_, 2, "\r\n") == 0) at_ += 2;  // blank lines before a request are allowed
                if (at_ > 0) {
                    in_.erase(0, std::exchange(at_, 0));
                    scanned_ = 0;
                }
                const std::size_t end = in_.find("\r\n\r\n", scanned_ > 3 ? scanned_ - 3 : 0);
                if (end == std::string::npos ? in_.size() > limits_.head + 3 : end > limits_.head)
                    return fail(431, "the headers are larger than " + std::to_string(limits_.head) + " bytes");
                if (end == std::string::npos) {
                    scanned_ = in_.size();
                    return State::More;
                }
                scanned_ = 0;
                const std::string head = in_.substr(0, end);
                at_ = end + 4;
                if (!read_head(head)) return State::Failed;
                break;
            }
            case Stage::Body:
                if (in_.size() - at_ < need_) return more();
                if (at_ == 0 && in_.size() == need_) {
                    now_.body = std::exchange(in_, std::string());
                } else {
                    now_.body.assign(in_, at_, need_);
                    at_ += need_;
                }
                stage_ = Stage::Done;
                break;
            case Stage::ChunkSize: {
                if (!line(l)) {
                    if (in_.size() - at_ > 257) return fail(400, "a malformed chunk");
                    return more();
                }
                if (l.size() > 256) return fail(400, "a malformed chunk");
                l = trimmed(l.substr(0, l.find(';')));  // (extensions are for nobody here)
                if (l.empty() || l.size() > 15) return fail(400, "a malformed chunk");
                need_ = 0;
                for (const char c : l) {
                    if (hex(c) < 0) return fail(400, "a malformed chunk");
                    need_ = need_ * 16 + static_cast<std::size_t>(hex(c));
                }
                if (need_ > limits_.body - now_.body.size()) return fail(413, "the body is larger than " + std::to_string(limits_.body) + " bytes");
                trailers_ = 0;
                stage_ = need_ == 0 ? Stage::Trailers : Stage::Chunk;
                break;
            }
            case Stage::Chunk: {
                const std::size_t n = std::min(need_, in_.size() - at_);
                now_.body.append(in_, at_, n);
                at_ += n;
                need_ -= n;
                if (need_ != 0) return more();
                stage_ = Stage::ChunkEnd;
                break;
            }
            case Stage::ChunkEnd:
                if (in_.size() - at_ < 2) return more();
                if (in_.compare(at_, 2, "\r\n") != 0) return fail(400, "a malformed chunk");
                at_ += 2;
                stage_ = Stage::ChunkSize;
                break;
            case Stage::Trailers:
                if (!line(l)) {
                    if (trailers_ + (in_.size() - at_) > limits_.head + 1) return fail(431, "trailers too large");
                    return more();
                }
                if ((trailers_ += l.size()) > limits_.head) return fail(431, "trailers too large");
                if (l.empty()) stage_ = Stage::Done;
                break;
        }
    }
}

Request Parser::take() {
    in_.erase(0, std::exchange(at_, 0));
    stage_ = Stage::Head;
    scanned_ = 0;
    continue_ = false;
    return std::exchange(now_, Request());
}

bool Parser::wants_continue() { return std::exchange(continue_, false) && stage_ != Stage::Done && stage_ != Stage::Failed && in_.size() == at_; }

}  // namespace vecdb::http
