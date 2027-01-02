/**
 * @file test_server.cpp
 * @brief Tests of the group "server": reading HTTP, and the HTTP server through real sockets
 *        (run: test_comprehensive --group server).
 */
#include "helpers.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include <regex>
#include <set>
#include <tuple>

#include "http.h"
#include "json_api.h"
#include "server.h"

namespace {

using J = json::Value;
using Parser = http::Parser;

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

struct Dir {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("hnsw_server_" + std::to_string(std::random_device{}()));
    ~Dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

/// A blocking connection to a server on this machine; gives up after 2 minutes: an emulated
/// CPU on a busy machine needs more than 20 seconds to add 2000 large vectors.
class Client {
public:
    explicit Client(std::uint16_t port) {
        s_ = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(port);
        (void)inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
#if defined(_WIN32)
        const DWORD wait = 120000;
        (void)setsockopt(s_, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&wait), sizeof wait);
#else
        const timeval wait{120, 0};
        (void)setsockopt(s_, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof wait);
#endif
        connected = ::connect(s_, reinterpret_cast<const sockaddr*>(&a), sizeof a) == 0;
    }
    ~Client() { close(); }
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    void close() {
        if (open_)
#if defined(_WIN32)
            closesocket(s_);
#else
            ::close(s_);
#endif
        open_ = false;
    }
    void half_close() {
#if defined(_WIN32)
        ::shutdown(s_, SD_SEND);
#else
        ::shutdown(s_, SHUT_WR);
#endif
    }
    bool send(const std::string& bytes) {
        std::size_t at = 0;
        while (at < bytes.size()) {
#if defined(MSG_NOSIGNAL)
            const auto n = ::send(s_, bytes.data() + at, bytes.size() - at, MSG_NOSIGNAL);
#else
            const auto n = ::send(s_, bytes.data() + at, static_cast<int>(bytes.size() - at), 0);
#endif
            if (n <= 0) return false;
            at += static_cast<std::size_t>(n);
        }
        return true;
    }
    /// One answer: its status (0: the connection ended first), headers and body.
    int receive(bool head = false) {
        while (!has(in_, "\r\n\r\n"))
            if (!more()) return 0;
        const std::size_t end = in_.find("\r\n\r\n") + 4;
        headers = in_.substr(0, end);
        in_.erase(0, end);
        body.clear();
        const std::size_t at = headers.find("Content-Length: ");
        const std::size_t length = at == std::string::npos || head ? 0 : std::stoul(headers.substr(at + 16));
        while (in_.size() < length)
            if (!more()) return 0;
        body = in_.substr(0, length);
        in_.erase(0, length);
        return std::stoi(headers.substr(9, 3));
    }
    /// Whether the server closed the connection, having sent nothing more.
    bool ended() { return in_.empty() && !more(); }

    int ask(const std::string& method, const std::string& target, const std::string& content = "", const std::string& more_headers = "") {
        if (!send(method + " " + target + " HTTP/1.1\r\nHost: localhost\r\n" + more_headers + (content.empty() ? "" : "Content-Length: " + std::to_string(content.size()) + "\r\n") + "\r\n" + content)) return 0;
        return receive(method == "HEAD");
    }

    bool connected = false;
    std::string headers, body;

private:
    bool more() {
        char buf[16384];
        const auto n = ::recv(s_, buf, sizeof buf, 0);
        if (n <= 0) return false;
        in_.append(buf, static_cast<std::size_t>(n));
        return true;
    }
#if defined(_WIN32)
    SOCKET s_;
#else
    int s_;
#endif
    bool open_ = true;
    std::string in_;
};

ServerOptions quiet(const std::string& dir = "") {
    ServerOptions o;
    o.data_dir = dir;
    o.port = 0;
    o.threads = 3;
    return o;
}

/// One request on a connection of its own: "200 {...}".
std::string once(const Server& s, const std::string& method, const std::string& target, const std::string& content = "", const std::string& headers = "") {
    Client c(s.port());
    const int status = c.ask(method, target, content, headers);
    return std::to_string(status) + " " + c.body;
}

}  // namespace

TEST(server, sv01_requests_are_read_however_they_arrive) {
    const std::string two =
        "\r\nPOST /collections/a%20b/x%2Fy/?q=1+2&empty&=v&a%26=%3D HTTP/1.1\r\nHost: h\r\nX-One:  spaced \t\r\nContent-Length: 5\r\n\r\nhello"
        "GET http://h:80/z?k HTTP/1.1\r\nhost: h\r\nTransfer-Encoding: Chunked\r\nConnection: Keep-Alive, close\r\n\r\n3;x=y\r\nabc\r\n0A\r\n0123456789\r\n0\r\nTrailer: t\r\n\r\nrest";
    for (std::size_t step : {std::size_t(1), std::size_t(2), std::size_t(7), std::size_t(64), two.size()}) {
        Parser p({4096, 100});
        std::vector<http::Request> got;
        for (std::size_t i = 0; i < two.size(); i += step) {
            p.append(two.data() + i, std::min(step, two.size() - i));
            while (p.advance() == Parser::State::Ready) got.push_back(p.take());
        }
        CHECK(got.size() == 2 && p.buffered() == 4 && !p.idle());
        const auto& [a, b] = std::tie(got[0], got[1]);
        CHECK(a.method == "POST" && a.path == (std::vector<std::string>{"collections", "a b", "x/y"}) && a.body == "hello" && a.keep_alive && *a.header("x-one") == "spaced" && !a.header("x-two"));
        CHECK(a.query == (std::vector<std::pair<std::string, std::string>>{{"q", "1 2"}, {"empty", ""}, {"", "v"}, {"a&", "="}}));
        CHECK(b.method == "GET" && b.path == std::vector<std::string>{"z"} && b.body == "abc0123456789" && !b.keep_alive);
    }
    // Connections of HTTP/1.0 end unless asked not to.
    const auto keeps = [](const std::string& text) {
        Parser p({4096, 100});
        p.append(text.data(), text.size());
        CHECK(p.advance() == Parser::State::Ready);
        return p.take().keep_alive;
    };
    CHECK(!keeps("GET / HTTP/1.0\r\n\r\n") && keeps("GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n") && keeps("GET http://a HTTP/1.1\r\nHost:\r\n\r\n"));
}

TEST(server, sv02_requests_that_are_refused) {
    const auto status = [](const std::string& text) {
        int whole = -1;
        for (const std::size_t step : {text.size(), std::size_t(1)}) {
            Parser p({200, 10});
            Parser::State s = Parser::State::More;
            for (std::size_t i = 0; i < text.size() && s == Parser::State::More; i += step) {
                p.append(text.data() + i, std::min(step, text.size() - i));
                s = p.advance();
            }
            const int now = s == Parser::State::Failed ? p.status() : s == Parser::State::Ready ? 200 : 0;
            CHECK(s != Parser::State::Failed || (!p.why().empty() && p.advance() == Parser::State::Failed && !p.wants_continue()));
            CHECK(whole == -1 || whole == now);  // the same in one piece and byte by byte
            whole = now;
        }
        return whole;
    };
    const std::string get = "GET / HTTP/1.1\r\n", host = "Host: h\r\n", end = "\r\n";
    CHECK(status(get + host + end) == 200 && status(get + host) == 0 && status("") == 0);
    CHECK(status("GET / HTTP/2.0\r\n\r\n") == 505 && status("GET / HTTP/1.2\r\n\r\n") == 505 && status("GET / HTTX/1.1\r\n\r\n") == 400);
    for (const std::string bad : {"GET\r\n\r\n", "GET /\r\n\r\n", " / HTTP/1.1\r\n\r\n", "G:T / HTTP/1.1\r\n\r\n", "GET x HTTP/1.1\r\n\r\n", "GET  HTTP/1.1\r\n\r\n", "GET /a b HTTP/1.1\r\n\r\n", "GET /\x01 HTTP/1.1\r\n\r\n", "GET /%2 HTTP/1.1\r\n\r\n", "GET /%zz HTTP/1.1\r\n\r\n", "GET /?a=% HTTP/1.1\r\n\r\n", "GET /?%=a HTTP/1.1\r\n\r\n", "* / *\r\n\r\n", "\x16\x03\x01\r\n\r\n"})
        CHECK(status(bad) == 400);
    CHECK(status(get + end) == 400 && status(get + host + host + end) == 400);  // no Host, or two
    for (const std::string bad : {"X\r\n", ": x\r\n", "X : y\r\n", " X: y\r\n", "X: a\r\n b\r\n", "X: a\x01\r\n", "X: a\nY: b\r\n", "Content-Length: x\r\n", "Content-Length: -1\r\n", "Content-Length:\r\n", "Content-Length: 1, 1\r\n",
                                  "Content-Length: 1\r\nContent-Length: 1\r\n", "Content-Length: 3\r\nTransfer-Encoding: chunked\r\n", "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n"})
        CHECK(status(get + host + bad + end) == 400);
    CHECK(status("GET / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n") == 400);
    CHECK(status(get + host + "Transfer-Encoding: gzip, chunked\r\n\r\n") == 501);
    CHECK(status(get + host + "Content-Length: 11\r\n\r\n") == 413 && status(get + host + "Content-Length: 99999999999999999999999\r\n\r\n") == 413 && status(get + host + "Content-Length: 0010\r\n\r\n0123456789") == 200);
    CHECK(status(get + host + "X: " + std::string(300, 'x') + end + end) == 431 && status(std::string(300, 'x')) == 431);
    const std::string exact_head = get + host + "X: " + std::string(200 - get.size() - host.size() - 3, 'x');
    CHECK(status("\r\n" + exact_head + end + end) == 200 && status(exact_head + "x" + end + end) == 431);
    const std::string chunked = get + host + "Transfer-Encoding: chunked\r\n\r\n";
    CHECK(status(chunked + "a\r\n0123456789\r\n0\r\n\r\n") == 200 && status(chunked + "a\r\n0123456789\r\n1\r\nx\r\n0\r\n\r\n") == 413 && status(chunked + "fffffffffffffff\r\n") == 413);
    for (const std::string bad : {"\r\n", "x\r\n", "-1\r\n", "1\r\nab\r\n", "1\r\naXY", "0000000000000001\r\n", ";\r\n"}) CHECK(status(chunked + bad) == 400);
    CHECK(status(chunked + "0;" + std::string(254, 'x') + "\r\n\r\n") == 200 && status(chunked + "0;" + std::string(255, 'x') + "\r\n\r\n") == 400);
    CHECK(status(chunked + std::string(300, '0')) == 400 && status(chunked + "0\r\n" + std::string(300, 'x')) == 431 && status(chunked + "0\r\nA: " + std::string(150, 'x') + "\r\nB: " + std::string(150, 'x') + "\r\n\r\n") == 431);
    CHECK(status(chunked + "0\r\nA: " + std::string(197, 'x') + "\r\n\r\n") == 200);
    // Anything at all: never a crash, and never more kept than arrived.
    std::mt19937 rng(8501);
    const std::string pieces[] = {"GET ", "/", " HTTP/1.1\r\n", "Host: h\r\n", "\r\n", "Content-Length: 4\r\n", "Transfer-Encoding: chunked\r\n", "4\r\n", "abcd", "0\r\n", "%", "?", "\n", ":", std::string(1, '\0'), "\xff"};
    for (int round = 0; round < 3000; ++round) {
        Parser p({200, 10});
        std::size_t sent = 0;
        for (int i = 0; i < 20; ++i) {
            const std::string& piece = pieces[rng() % std::size(pieces)];
            p.append(piece.data(), piece.size());
            sent += piece.size();
            const auto s = p.advance();
            if (s == Parser::State::Failed) break;
            if (s == Parser::State::Ready) (void)p.take();
            CHECK(p.buffered() <= sent);
        }
    }
    for (int s : {100, 200, 201, 204, 400, 401, 403, 404, 405, 408, 409, 413, 421, 431, 500, 501, 503, 505}) CHECK(std::string(http::reason(s)) != "Error");
    CHECK(std::string(http::reason(599)) == "Error");
}

TEST(server, sv03_collections_and_documents) {
    Server s(quiet());
    s.start();
    CHECK(once(s, "GET", "/health") == "200 {\"status\":\"ok\"}" && has(once(s, "GET", "/"), "\"name\":\"hnsw-lite\""));
    CHECK(once(s, "GET", "/collections") == "200 {\"collections\":[]}");
    CHECK(has(once(s, "PUT", "/collections/docs", R"({"dim":2,"metric":"l2","sparse":true})"), "201 {\"documents\":0,"));
    CHECK(has(once(s, "PUT", "/collections/docs", R"({"dim":3})"), "409 ") && has(once(s, "PUT", "/collections/docs?if_not_exists=true", R"({"dim":3})"), "200 {\"documents\":0,\"durable\":false,\"dim\":2"));
    CHECK(has(once(s, "PUT", "/collections/text"), "201 "));  // no settings: text only
    Client c(s.port());  // everything else on one connection
    CHECK(c.ask("PUT", "/collections/docs/documents", R"({"documents":[{"id":1,"vector":[0,1],"text":"red apple","metadata":{"lang":"en"}},{"id":2,"vector":[1,0],"text":"green pear","metadata":{"lang":"de"}},{"id":3,"vector":[1,1]}]})") == 200 && c.body == R"({"added":3,"replaced":0})");
    CHECK(c.ask("POST", "/collections/docs/documents", R"({"document":{"id":3}})") == 400 && has(c.body, "\"status\":400"));
    CHECK(c.ask("POST", "/collections/docs/search", R"({"vector":[0,1],"k":2,"filter":{"lang":"en"},"with_metadata":true})") == 200);
    const J hits = J::parse(c.body);
    CHECK(hits.find("hits")->size() == 1 && (*hits.find("hits"))[0].find("id")->whole("") == 1);
    CHECK(c.ask("GET", "/collections/docs/documents/2") == 200 && J::parse(c.body).find("text")->string("") == "green pear" && has(c.headers, "Content-Type: application/json\r\n"));
    CHECK(c.ask("GET", "/collections/docs/documents/0002?with_vectors=false") == 200 && !has(c.body, "vector"));
    CHECK(c.ask("GET", "/collections/docs/documents/9") == 404 && c.ask("GET", "/collections/docs/documents/x") == 400 && c.ask("GET", "/collections/docs/documents/99999999999999999999") == 400);
    CHECK(c.ask("PUT", "/collections/docs/documents/9", " { } ") == 200 && c.body == R"({"added":1,"replaced":0})");
    CHECK(c.ask("PUT", "/collections/docs/documents/9", R"({"text":"nine","vector":[5,5]})") == 200 && c.body == R"({"added":0,"replaced":1})");
    CHECK(c.ask("PUT", "/collections/docs/documents/9", R"({"id":9})") == 400 && c.ask("PUT", "/collections/docs/documents/9", R"([])") == 400 && c.ask("PUT", "/collections/docs/documents/9") == 400);
    CHECK(c.ask("PATCH", "/collections/docs/documents/9", R"({"lang":"fr"})") == 200 && c.ask("GET", "/collections/docs/documents/9") == 200 && has(c.body, R"("metadata":{"lang":"fr"})") && has(c.body, "nine"));
    CHECK(c.ask("PATCH", "/collections/docs/documents/77", R"({"lang":"fr"})") == 404 && c.ask("PATCH", "/collections/docs/documents/9", "3") == 400);
    CHECK(c.ask("GET", "/collections/docs/documents?limit=2&with_vectors=false") == 200);
    const J page = J::parse(c.body);
    CHECK(page.find("documents")->size() == 2 && page.find("next")->whole("") == 2);
    CHECK(c.ask("GET", "/collections/docs/documents?limit=2&after=2") == 200 && J::parse(c.body).find("documents")->size() == 2 && J::parse(c.body).find("next")->is_null());
    CHECK(c.ask("GET", "/collections/docs/documents?limit=x") == 400 && c.ask("GET", "/collections/docs/documents?with_text=1") == 400 && c.ask("GET", "/collections/docs/documents?colour=1") == 400 && c.ask("GET", "/collections/docs/documents?limit=") == 400);
    CHECK(c.ask("DELETE", "/collections/docs/documents/9") == 200 && c.body == R"({"removed":1})" && c.ask("DELETE", "/collections/docs/documents/9") == 200 && c.body == R"({"removed":0})");
    CHECK(c.ask("POST", "/collections/docs/count") == 200 && c.body == R"({"count":3})" && c.ask("POST", "/collections/docs/info") == 200 && c.ask("GET", "/collections/docs") == 200 && has(c.body, "\"documents\":3"));
    CHECK(c.ask("GET", "/collections") == 200 && c.body == R"({"collections":[{"name":"docs","documents":3},{"name":"text","documents":0}]})");
    CHECK(c.ask("POST", "/collections/docs/checkpoint") == 409);  // nothing durable about it
    CHECK(c.ask("POST", "/collections/docs/search", R"({"vector":[0,1],"kk":2})") == 400 && has(c.body, "kk") && c.ask("POST", "/collections/docs/search", "{") == 400);
    // What there is not.
    CHECK(c.ask("POST", "/collections/none/search", "{}") == 404 && has(c.body, "none") && c.ask("GET", "/collections/none") == 404 && c.ask("DELETE", "/collections/none") == 404);
    CHECK(c.ask("POST", "/collections/docs/fly", "{}") == 404 && c.ask("GET", "/nothing") == 404 && c.ask("GET", "/nothing/at/all") == 404 && c.ask("GET", "/collections/docs/documents/1/x") == 404 && c.ask("POST", "/collections/docs/count/x") == 404);
    CHECK(c.ask("DELETE", "/collections") == 405 && has(c.headers, "Allow: GET, HEAD\r\n") && c.ask("GET", "/collections/docs/search") == 405 && has(c.headers, "Allow: POST\r\n") && c.ask("POST", "/health") == 405);
    CHECK(c.ask("POST", "/collections/docs") == 405 && c.ask("DELETE", "/collections/docs/documents") == 405 && c.ask("POST", "/collections/docs/documents/1") == 405);
    CHECK(c.ask("GET", "/collections/docs?x=1") == 400 && c.ask("PUT", "/collections/new?x=1") == 400 && c.ask("PUT", "/collections/new?if_not_exists=1") == 400);
    // HEAD: as GET, without the body.
    CHECK(c.ask("HEAD", "/collections") == 200 && has(c.headers, "Content-Length: 77\r\n") && c.ask("GET", "/health") == 200);
    CHECK(c.ask("DELETE", "/collections/docs") == 200 && c.ask("GET", "/collections/docs") == 404 && c.ask("PUT", "/collections/docs", R"({"dim":5})") == 201);
    for (const std::string& bad : std::vector<std::string>{"A", "-a", "_a", "a.b", "a%2Fb", "..", "%2E%2E", "con", "nul", "com1", "lpt9", "a%20", "%C3%A9", std::string(65, 'a')}) CHECK(c.ask("PUT", "/collections/" + bad, "{}") == 400);
    CHECK(c.ask("PUT", "/collections/" + std::string(64, 'a'), "{}") == 201 && c.ask("PUT", "/collections/com", "{}") == 201 && c.ask("PUT", "/collections/bad", R"({"dim":-1})") == 400 && c.ask("PUT", "/collections/bad", R"({"dims":1})") == 400);
    CHECK(s.collections().size() == 4 && s.collection("com") && !s.collection("bad"));
    s.stop();
}

TEST(server, sv04_keys_and_tenants) {
    Server s(quiet());
    s.start();
    Client c(s.port());
    CHECK(c.ask("PUT", "/collections/t", R"({"dim":2,"string_ids":true,"tenant_field":"org","ttl":{}})") == 201);
    CHECK(c.ask("PUT", "/collections/t/documents/a%2Fb%20%C3%A9?tenant=acme", R"({"vector":[1,0]})") == 200);
    CHECK(c.ask("PUT", "/collections/t/documents/a%2Fb%20%C3%A9?tenant=zeta", R"({"vector":[0,1],"metadata":{"n":1}})") == 200);
    CHECK(c.ask("GET", "/collections/t/documents/a%2Fb%20%C3%A9?tenant=acme") == 200 && has(c.body, "\"key\":\"a/b \xC3\xA9\"") && has(c.body, "acme"));
    CHECK(c.ask("GET", "/collections/t/documents/a?tenant=acme") == 404 && c.ask("GET", "/collections/t/documents/%FF?tenant=acme") == 400);
    CHECK(c.ask("PATCH", "/collections/t/documents/a%2Fb%20%C3%A9?tenant=zeta", R"({"n":2})") == 200 && c.ask("GET", "/collections/t/documents?tenant=zeta") == 200 && has(c.body, "\"n\":2") && !has(c.body, "acme"));
    CHECK(c.ask("POST", "/collections/t/search", R"({"vector":[1,0]})") == 400 && c.ask("POST", "/collections/t/search", R"({"vector":[1,0],"tenant":"zeta"})") == 200 && J::parse(c.body).find("hits")->size() == 1);
    CHECK(c.ask("DELETE", "/collections/t/documents/a%2Fb%20%C3%A9?tenant=acme") == 200 && has(c.body, ":1") && c.ask("POST", "/collections/t/tenants") == 200 && c.body == R"({"tenants":[{"name":"zeta","documents":1}]})");
    CHECK(c.ask("POST", "/collections/t/clear_tenant", R"({"tenant":"zeta"})") == 200 && c.ask("POST", "/collections/t/count", R"({})") == 200 && has(c.body, ":0"));
}

TEST(server, sv05_collections_are_kept) {
    Dir d;
    {
        Server s(quiet(d.path.string()));
        s.start();
        CHECK(has(once(s, "PUT", "/collections/kept", R"({"dim":2,"metric":"ip","durability":"synced","maintenance":"manual"})"), "201 ") && has(once(s, "PUT", "/collections/gone", "{}"), "201 "));
        CHECK(has(once(s, "POST", "/collections/kept/add", R"({"documents":[{"id":1,"vector":[1,2]},{"id":2,"vector":[2,1]}]})"), "200 ") && has(once(s, "POST", "/collections/kept/checkpoint"), "200 {\"lsn\":"));
        CHECK(has(once(s, "DELETE", "/collections/kept/documents/1"), "200 ") && has(once(s, "DELETE", "/collections/gone"), "200 "));
        CHECK(!std::filesystem::exists(d.path / "gone"));
        CHECK_THROWS_AS(std::runtime_error, Server(quiet(d.path.string())));  // one server at a time
        // A name whose directory is taken by something else is left alone.
        std::filesystem::create_directories(d.path / "other");
        std::ofstream(d.path / "other" / "file") << "x";
        CHECK(has(once(s, "PUT", "/collections/other", "{}"), "409 ") && std::filesystem::exists(d.path / "other" / "file"));
        // Settings that cannot be: nothing left behind.
        CHECK(has(once(s, "PUT", "/collections/bad", R"({"text":false})"), "400 ") && !std::filesystem::exists(d.path / "bad"));
    }
    // What a server that was killed leaves behind is cleared away; other files are not touched.
    std::filesystem::create_directories(d.path / ".removed-x-1" / "data");
    std::filesystem::create_directories(d.path / ".new-y");
    std::ofstream(d.path / "notes.txt") << "x";
    {
        Server s(quiet(d.path.string()));
        CHECK(s.collections() == std::vector<std::string>{"kept"} && s.collection("kept")->size() == 1);
        CHECK(!std::filesystem::exists(d.path / ".removed-x-1") && !std::filesystem::exists(d.path / ".new-y") && std::filesystem::exists(d.path / "notes.txt") && std::filesystem::exists(d.path / "other"));
        s.start();
        CHECK(has(once(s, "GET", "/collections/kept"), "\"metric\":\"inner_product\"") && has(once(s, "PUT", "/collections/gone", R"({"dim":7})"), "\"documents\":0,\"durable\":true,\"dim\":7"));
    }
    std::ofstream(d.path / "gone" / "settings.json") << R"({"dim":8})";  // not what it was made with
    CHECK_THROWS_AS(std::runtime_error, Server(quiet(d.path.string())));
    std::ofstream(d.path / "gone" / "settings.json") << "{";
    try {
        Server s(quiet(d.path.string()));
        CHECK(false);
    } catch (const std::runtime_error& e) {
        CHECK(has(e.what(), "gone"));
    }
}

TEST(server, sv06_who_may) {
    const std::string key = "Authorization: Bearer sesame\r\n", reader = "X-API-Key: look\r\n";
    {
        ServerOptions o = quiet();
        o.api_key = "sesame";
        o.read_only_api_key = "look";
        Server s(o);
        s.start();
        CHECK(has(once(s, "GET", "/health"), "200 ") && has(once(s, "GET", "/openapi.json"), "200 "));  // these need none
        for (const std::string t : {"/", "/metrics", "/collections", "/collections/a", "/nothing", "/a/b", "/collections/a/fly"}) CHECK(has(once(s, "GET", t), "401 "));
        for (const std::string h : {"Authorization: Bearer sesam\r\n", "Authorization: Bearer sesames\r\n", "Authorization: Bearer \r\n", "Authorization: Basic sesame\r\n", "X-API-Key: \r\n", "Authorization: sesame\r\n", "X-API-Key: Look\r\n"}) CHECK(has(once(s, "PUT", "/collections/a", "{}", h), "401 "));
        Client c(s.port());
        CHECK(c.ask("GET", "/metrics") == 401 && has(c.headers, "WWW-Authenticate: Bearer\r\n") && has(c.body, "message"));
        CHECK(c.ask("PUT", "/collections/a", "{}", reader) == 403 && c.ask("PUT", "/collections/a", "{}", "authorization: BEARER sesame\r\n") == 201 && c.ask("PUT", "/collections/b", "{}", "X-Api-Key: sesame\r\n") == 201);
        CHECK(c.ask("POST", "/collections/a/add", R"({"document":{"id":1,"text":"x"}})", reader) == 403 && c.ask("POST", "/collections/a/add", R"({"document":{"id":1,"text":"x"}})", key) == 200);
        CHECK(c.ask("POST", "/collections/a/search", R"({"text":"x"})", reader) == 200 && has(c.body, "\"id\":1") && c.ask("GET", "/collections/a/documents/1", "", reader) == 200 && c.ask("GET", "/metrics", "", reader) == 200);
        CHECK(c.ask("DELETE", "/collections/a/documents/1", "", reader) == 403 && c.ask("DELETE", "/collections/a", "", reader) == 403 && c.ask("POST", "/collections/a/remove", R"({"id":1})", reader) == 403);
        // With a key, any name of the server is fine.
        CHECK(c.send("GET /collections HTTP/1.1\r\nHost: search.example\r\n" + key + "\r\n") && c.receive() == 200);
    }
    {
        ServerOptions o = quiet();
        o.read_only = true;
        Server s(o);
        s.add("mine", std::make_shared<Collection>(CollectionOptions{}));
        s.start();
        CHECK(has(once(s, "PUT", "/collections/a", "{}"), "403 ") && has(once(s, "POST", "/collections/mine/count"), "200 ") && has(once(s, "POST", "/collections/mine/add", "{}"), "403 "));
    }
    // Without one: this machine only, under a name that can only be this machine's, and no
    // pages of other sites.
    Server s(quiet());
    s.start();
    const auto from = [&](const std::string& h, const std::string& method = "GET") {
        Client c(s.port());
        CHECK(c.send(method + " /collections HTTP/1.1\r\n" + h + "\r\n"));
        return c.receive();
    };
    for (const std::string good : {"localhost", "LOCALHOST:8080", "127.0.0.1", "127.0.0.1:1", "[::1]:80", "[::1]", "app.localhost:3", "192.168.1.2"}) CHECK(from("Host: " + good + "\r\n") == 200);
    for (const std::string bad : {"evil.example", "evil.example:80", "localhost.evil.example", "127.0.0.1.evil.example", "[::1", "", ".localhost", "1.2.3"}) CHECK(from("Host: " + bad + "\r\n") == 421);
    CHECK(from("Host: localhost:80\r\nOrigin: http://localhost:80\r\n") == 200 && from("Host: localhost\r\nOrigin: https://localhost\r\n") == 200);
    for (const std::string bad : {"https://evil.example", "http://localhost:81", "null"}) CHECK(from("Host: localhost:80\r\nOrigin: " + bad + "\r\n") == 403 && from("Host: localhost:80\r\nOrigin: " + bad + "\r\n", "OPTIONS") == 403);

    ServerOptions o = quiet();
    o.cors_origin = "https://app.example";
    Server b(o);
    b.start();
    Client c(b.port());
    CHECK(c.ask("OPTIONS", "/collections/x", "", "Origin: https://app.example\r\nAccess-Control-Request-Method: PUT\r\n") == 204 && has(c.headers, "Access-Control-Allow-Origin: https://app.example\r\n") && has(c.headers, "PUT") && has(c.headers, "x-api-key") && !has(c.headers, "Content-Length"));
    CHECK(c.ask("GET", "/collections", "", "Origin: https://app.example\r\n") == 200 && has(c.headers, "Access-Control-Allow-Origin") && has(c.headers, "Vary: Origin"));
    CHECK(c.ask("GET", "/collections/x", "", "Origin: https://app.example\r\n") == 404 && has(c.headers, "Access-Control-Allow-Origin"));
    CHECK(c.ask("GET", "/collections", "", "Origin: https://evil.example\r\n") == 403 && !has(c.headers, "Access-Control-Allow-Origin") && c.ask("GET", "/collections") == 200 && !has(c.headers, "Access-Control"));
    o.cors_origin = "*";
    Server any(o);
    any.start();
    Client e(any.port());
    CHECK(e.ask("GET", "/collections", "", "Origin: https://whoever.example\r\n") == 200 && has(e.headers, "Access-Control-Allow-Origin: *\r\n"));
}

TEST(server, sv07_impossible_options) {
    const auto refused = [](const std::function<void(ServerOptions&)>& change) {
        ServerOptions o = quiet();
        change(o);
        try {
            Server s(o);
            return false;
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).size() > 10;
        }
    };
    CHECK(refused([](auto& o) { o.host = "0.0.0.0"; }) && refused([](auto& o) { o.host = "::"; }) && refused([](auto& o) { o.host = "example.com"; }) && refused([](auto& o) { o.host = ""; }));
    CHECK(refused([](auto& o) { o.read_only_api_key = "x"; }) && refused([](auto& o) { o.api_key = o.read_only_api_key = "x"; }) && refused([](auto& o) { o.api_key = "a b"; }) && refused([](auto& o) { o.api_key = "a\n"; }) && refused([](auto& o) { o.api_key = "\xC3\xA9"; }));
    CHECK(refused([](auto& o) { o.max_connections = 0; }) && refused([](auto& o) { o.max_body_bytes = 0; }) && refused([](auto& o) { o.max_buffered_bytes = 0; }) && refused([](auto& o) { o.idle_timeout = std::chrono::milliseconds(0); }) && refused([](auto& o) { o.request_timeout = std::chrono::milliseconds(-1); }) && refused([](auto& o) { o.cors_origin = "a\r\nb"; }));
    ServerOptions o = quiet();
    o.host = "0.0.0.0";
    o.allow_open_access = true;
    Server open(o);
    CHECK(open.port() != 0 && open.url() == "http://0.0.0.0:" + std::to_string(open.port()));
    o.allow_open_access = false;
    o.api_key = "k";
    Server keyed(o);
    Server taken(quiet());
    o = quiet();
    o.port = taken.port();
    CHECK_THROWS_AS(std::runtime_error, Server{o});  // taken
    // Collections of the program's own.
    Server s(quiet());
    const auto mine = std::make_shared<Collection>(CollectionOptions{});
    s.add("mine", mine);
    CHECK_THROWS_AS(std::invalid_argument, s.add("mine", mine));
    CHECK_THROWS_AS(std::invalid_argument, s.add("Mine", mine));
    CHECK_THROWS_AS(std::invalid_argument, s.add("null", nullptr));
    s.start();
    CHECK_THROWS_AS(std::logic_error, s.start());
    CHECK_THROWS_AS(std::logic_error, s.run());
    CHECK(has(once(s, "POST", "/collections/mine/add", R"({"document":{"id":5}})"), "200 ") && mine->size() == 1 && has(once(s, "DELETE", "/collections/mine"), "409 ") && s.collection("mine") == mine && !s.collection("other"));
    s.stop();
    s.stop();
    CHECK_THROWS_AS(std::logic_error, s.start());
    CHECK_THROWS_AS(std::logic_error, s.run());
    CHECK(!Client(s.port()).connected);
    // IPv6, where there is one.
    o = quiet();
    o.host = "::1";
    try {
        Server six(o);
        CHECK(has(six.url(), "http://[::1]:"));
    } catch (const std::runtime_error&) {
    }
}

TEST(server, sv07b_no_file_left_for_one_more_client) {
    // With every file the process may open in use, idle connections kept new clients out until
    // they timed out. Now the one idle for longest makes room.
#if defined(__linux__)
    Server s(quiet());
    s.start();  // (no request yet: a connection closing late would free a file more)
    rlimit old{};
    REQUIRE(getrlimit(RLIMIT_NOFILE, &old) == 0);
    rlimit low = old;
    low.rlim_cur = std::min<rlim_t>(old.rlim_cur, 256);
    std::vector<int> taken;
    taken.reserve(256);
    REQUIRE(setrlimit(RLIMIT_NOFILE, &low) == 0);
    for (int f; (f = ::dup(0)) >= 0;) taken.push_back(f);
    REQUIRE(taken.size() > 7);
    for (int i = 0; i < 7; ++i) ::close(taken.back()), taken.pop_back();
    {
        std::vector<std::unique_ptr<Client>> all;  // two files each: this end, and the server's
        for (int i = 0; i < 4; ++i) {
            all.push_back(std::make_unique<Client>(s.port()));
            CHECK(all.back()->ask("GET", "/health") == 200);
        }
        CHECK(all[0]->ended());
        CHECK(all[2]->ask("GET", "/health") == 200);
    }
    for (const int f : taken) ::close(f);
    REQUIRE(setrlimit(RLIMIT_NOFILE, &old) == 0);
#endif
}

TEST(server, sv05b_a_collection_that_cannot_be_made_leaves_nothing) {
#if defined(__linux__)
    const std::string dir = temp_path("sv05b.dir");
    std::filesystem::remove_all(dir);
    ServerOptions o = quiet();
    o.data_dir = dir;
    {
        Server s(o);
        s.start();
        Client c(s.port());
        CHECK(c.ask("PUT", "/collections/first", R"({"dim":4})") == 201);
        rlimit old{};
        REQUIRE(getrlimit(RLIMIT_NOFILE, &old) == 0);
        rlimit low = old;
        low.rlim_cur = std::min<rlim_t>(old.rlim_cur, 256);
        std::vector<int> taken;
        taken.reserve(256);
        REQUIRE(setrlimit(RLIMIT_NOFILE, &low) == 0);
        for (int f; (f = ::dup(0)) >= 0;) taken.push_back(f);
        for (int free = 0; free < 8 && !taken.empty(); ++free) {  // each file it opens is once the one too many
            if (c.ask("PUT", "/collections/c" + std::to_string(free), R"({"dim":4})") == 201) break;
            CHECK(!std::filesystem::exists(dir + "/c" + std::to_string(free)));
            ::close(taken.back());
            taken.pop_back();
        }
        for (const int f : taken) ::close(f);
        REQUIRE(setrlimit(RLIMIT_NOFILE, &old) == 0);
        CHECK(c.ask("PUT", "/collections/c0", R"({"dim":4})") == 201);  // the name is free
    }
    std::filesystem::remove_all(dir);
#endif
}

TEST(server, sv08_slow_silent_and_many_clients) {
    ServerOptions o = quiet();
    o.threads = 1;
    o.max_connections = 4;
    o.max_body_bytes = 3 << 20;
    o.max_buffered_bytes = 4 << 20;
    o.request_timeout = std::chrono::milliseconds(700);
    o.idle_timeout = std::chrono::milliseconds(2500);
    Server s(o);
    s.start();
    {  // half a request never blocks another client, and is given up
        Client slow(s.port()), idle(s.port());
        CHECK(slow.send("POST /collections/x/search HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\n12") && has(once(s, "GET", "/health"), "200 "));
        CHECK(slow.receive() == 408 && has(slow.headers, "Connection: close") && slow.ended());
        CHECK(idle.ask("GET", "/health") == 200);  // (idle for longer than a request may take)
        CHECK(idle.ended());                       // ... but not for ever
    }
    {  // more clients than may be connected: the one idle for longest makes room
        std::vector<std::unique_ptr<Client>> all;
        for (int i = 0; i < 12; ++i) {
            all.push_back(std::make_unique<Client>(s.port()));
            CHECK(all.back()->ask("GET", "/health") == 200);
        }
        CHECK(all[0]->ended() && all[11]->ask("GET", "/health") == 200);
    }
    {  // too large, said before it is sent; and too much at once
        Client c(s.port());
        CHECK(c.send("PUT /collections/x HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4000000\r\n\r\n") && c.receive() == 413);
        Client a(s.port()), b(s.port());
        const std::string head = "PUT /collections/x HTTP/1.1\r\nHost: localhost\r\nContent-Length: 3000000\r\n\r\n", part(2500000, ' ');
        CHECK(a.send(head + part));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        (void)b.send(head + part);
        const int first = b.receive(), second = a.receive();
        CHECK((first == 503 && second == 408) || (first == 408 && second == 503));
        CHECK(has(once(s, "GET", "/health"), "200 "));
    }
    {  // a client that waits to be told, one that sends its requests ahead, one that hangs up
        Client c(s.port());
        CHECK(c.send("PUT /collections/w HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n") && c.receive() == 100 && c.send("{}") && c.receive() == 201);
        std::string many;
        for (int i = 0; i < 50; ++i) many += "GET /collections/w HTTP/1.1\r\nHost: localhost\r\n\r\n";
        CHECK(c.send(many + "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\nGET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        for (int i = 0; i < 50; ++i) CHECK(c.receive() == 200 && has(c.body, "documents"));
        CHECK(c.receive() == 200 && has(c.body, "ok") && c.ended());
        Client h(s.port());
        CHECK(h.send("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        h.half_close();
        CHECK(h.receive() == 200 && h.ended());
        for (int i = 0; i < 20; ++i) {
            Client g(s.port());
            (void)g.send(i % 2 ? "GET /collections/w HTTP/1.1\r\nHost: localhost\r\n\r\n" : "GET /coll");
        }
        CHECK(has(once(s, "GET", "/health"), "200 "));
    }
    Client bad(s.port());
    CHECK(bad.send("nonsense\r\n\r\n") && bad.receive() == 400 && bad.ended());
}

TEST(server, sv09_answers_of_many_megabytes) {
    Server s(quiet());
    s.start();
    CollectionOptions o;
    o.dim = 256;
    o.maintenance.mode = Maintenance::Manual;
    o.hnsw.M = 4;
    o.hnsw.ef_construction = 8;
    const auto big = std::make_shared<Collection>(o);
    std::mt19937 rng(8502);
    std::normal_distribution<float> g;
    for (std::uint64_t i = 0; i < 2000; ++i) {
        Document d;
        for (int j = 0; j < 256; ++j) d.vector.push_back(g(rng));
        big->add(i, d);
    }
    s.add("big", big);
    Client c(s.port());
    CHECK(c.send("GET /collections/big/documents?limit=2000 HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    CHECK(has(once(s, "GET", "/health"), "200 "));  // others are answered while it is not being read
    CHECK(c.receive() == 200 && c.body.size() > 3000000);
    const J page = J::parse(c.body);
    CHECK(page.find("documents")->size() == 2000 && (*page.find("documents"))[1999].find("vector")->floats("") == *big->get(std::uint64_t(1999))->vector);
    // And sent: in one piece and in chunks.
    const std::string documents = c.body.substr(0, c.body.rfind(",\"next\"")) + "}";
    CHECK(c.ask("PUT", "/collections/copy", R"({"dim":256,"text":false,"maintenance":"manual","hnsw":{"M":4,"ef_construction":8}})") == 201 && c.ask("PUT", "/collections/copy/documents", documents) == 200 && c.body == R"({"added":2000,"replaced":0})");
    std::ostringstream chunks;
    for (std::size_t i = 0; i < documents.size(); i += 77777) chunks << std::hex << std::min<std::size_t>(77777, documents.size() - i) << "\r\n" << documents.substr(i, 77777) << "\r\n";
    CHECK(c.send("PUT /collections/copy/documents HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n" + chunks.str() + "0\r\n\r\n") && c.receive() == 200 && c.body == R"({"added":0,"replaced":2000})");
}

TEST(server, sv10_many_clients_while_collections_come_and_go) {
    Dir d;
    ServerOptions o = quiet(d.path.string());
    std::atomic<int> logged{0};
    std::string line;
    o.log = [&](const std::string& l) {
        if (++logged == 1) line = l;
        if (logged % 7 == 0) throw std::runtime_error("no room for the log");  // ignored
    };
    Server s(o);
    std::thread runner([&] { s.run(); });
    CHECK(has(once(s, "PUT", "/collections/shared", R"({"dim":2,"durability":"buffered"})"), "201 "));
    std::atomic<int> wrong{0}, asked{1};
    std::vector<std::thread> clients;
    for (int t = 0; t < 4; ++t)
        clients.emplace_back([&, t] {
            Client c(s.port());
            const auto expect = [&](std::set<int> allowed, const std::string& method, const std::string& target, const std::string& content = "") {
                ++asked;
                if (!allowed.count(c.ask(method, target, content))) ++wrong;
            };
            for (int i = 0; i < 40; ++i) {
                const std::string id = std::to_string(t * 1000 + i);
                expect({200}, "PUT", "/collections/shared/documents/" + id, R"({"vector":[1,2],"text":"some words"})");
                expect({200}, "POST", "/collections/shared/search", R"({"vector":[1,2],"text":"words"})");
                expect({200}, "GET", "/collections/shared/documents/" + id);
                if (i % 4 == 0) {
                    expect({200, 201}, "PUT", "/collections/brief?if_not_exists=true", R"({"dim":2})");
                    expect({200, 404}, "PUT", "/collections/brief/documents/" + id, R"({"vector":[1,2]})");
                    expect({200, 404}, "POST", "/collections/brief/search", R"({"vector":[1,2]})");
                    expect({200, 404}, "DELETE", "/collections/brief");
                    expect({200}, "GET", "/collections");
                    expect({200}, "GET", "/metrics");
                }
            }
        });
    for (std::thread& t : clients) t.join();
    CHECK(wrong == 0 && s.collection("shared")->size() == 160);
    CHECK(logged == asked && has(line, "\"method\":\"PUT\"") && has(line, "\"path\":\"/collections/shared\"") && has(line, "\"status\":201") && J::parse(line).find("ms")->number("") >= 0);
    const std::string metrics = once(s, "GET", "/metrics");
    CHECK(has(metrics, R"(hnsw_lite_http_requests_total{method="POST",route="/collections/{collection}/search",status="200"} )") && has(metrics, "hnsw_lite_documents{index=\"shared\"} 160") && has(metrics, "hnsw_lite_documents{index=\"brief\"} 0") && has(metrics, "hnsw_lite_searches_total{") && has(metrics, "hnsw_lite_http_request_seconds_bucket{"));
    CHECK(s.metrics()->value("hnsw_lite_http_requests_total", {{"method", "PUT"}, {"route", "/collections/{collection}/documents/{id}"}, {"status", "200"}}) >= 160);
    // Stopped in the middle of requests: those are answered, or never were taken.
    std::vector<std::thread> last;
    std::atomic<int> cut{0};
    for (int t = 0; t < 4; ++t)
        last.emplace_back([&] {
            Client c(s.port());
            while (true) {
                const int status = c.ask("POST", "/collections/shared/search", R"({"vector":[1,2]})");
                if (status == 200) continue;
                if (status != 0) ++cut;
                return;
            }
        });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    s.stop();
    for (std::thread& t : last) t.join();
    runner.join();
    CHECK(cut == 0);
}

TEST(server, sv11_describes_itself) {
    const J doc = J::parse(Server::openapi());
    CHECK(doc.find("openapi")->string("") == "3.1.0");
    const J& paths = *doc.find("paths");
    Server s(quiet());
    s.start();
    Client c(s.port());
    CHECK(c.ask("PUT", "/collections/a", R"({"dim":2})") == 201 && c.ask("GET", "/openapi.json") == 200 && c.body == Server::openapi());
    // Every operation is described, and everything described is there, with exactly its methods.
    for (const std::string_view op : json::operations()) CHECK(paths.find("/collections/{collection}/" + std::string(op)));
    std::set<std::string> ids;
    for (const auto& [path, item] : paths.object("")) {
        std::string target = path;
        for (const auto& [from, to] : {std::pair<std::string, std::string>{"{collection}", "a"}, {"{id}", "1"}})
            if (const std::size_t at = target.find(from); at != std::string::npos) target.replace(at, from.size(), to);
        for (const std::string method : {"get", "put", "post", "patch", "delete"}) {
            if (target == "/collections/a" && method == "delete") continue;
            std::string upper = method;
            for (char& ch : upper) ch = static_cast<char>(std::toupper(ch));
            const int status = c.ask(upper, target, "[]");
            CHECK((status == 405) == (item.find(method) == nullptr));
            if (const J* op = item.find(method)) CHECK(ids.insert(op->find("operationId")->string("")).second && op->find("responses") && op->find("summary"));
        }
    }
    CHECK(ids.size() >= json::operations().size() + 12);
    // Every reference leads somewhere.
    const std::string text = Server::openapi();
    const std::regex reference("\"\\$ref\":\"#/components/([a-z]+)/([A-Za-z]+)\"");
    int references = 0;
    for (std::sregex_iterator i(text.begin(), text.end(), reference), end; i != end; ++i, ++references) {
        const J* group = doc.find("components")->find((*i)[1].str());
        CHECK(group && group->find((*i)[2].str()));
    }
    CHECK(references > 40);
}

TEST(server, sv12_the_edges_of_every_route) {
    const Dir dir;
    ServerOptions o = quiet(dir.path.string());
    o.threads = 0;  // as many as there are processors
    std::filesystem::create_directories(dir.path);
    std::optional<Server> s(std::in_place, o);
    s->start();
    Client c(s->port());
    // Names that some system keeps for devices, and names that are none.
    for (const std::string bad : {"con", "nul", "com1", "lpt9", "com0", "-a", "_a", "A", "a.b", "a%2Fb", "%C3%A9"}) CHECK(c.ask("PUT", "/collections/" + bad, "{}") == 400 && has(c.body, "possible name"));
    CHECK(c.ask("PUT", "/collections/" + std::string(65, 'a'), "{}") == 400);
    for (const std::string& good : std::vector<std::string>{"com", "com10", "comx", "lpt", "lptx", "1", std::string(64, 'a')}) CHECK(c.ask("PUT", "/collections/" + good, "{\"dim\":2,\"metric\":\"l2\"}") == 201);
    // Settings left out; settings that are refused leave no directory behind.
    CHECK(c.ask("PUT", "/collections/plain") == 201 && c.ask("PUT", "/collections/plain?if_not_exists=true") == 200 && c.ask("PUT", "/collections/plain?if_not_exists=false") == 409);
    CHECK(c.ask("PUT", "/collections/x?if_not_exists=1") == 400 && c.ask("PUT", "/collections/x?force=true") == 400 && c.ask("PUT", "/collections/x", "{\"dim\":2,\"hnsw\":{\"M\":1}}") == 400 && c.ask("PUT", "/collections/x", "{") == 400);
    CHECK(c.ask("GET", "/collections/x") == 404 && c.ask("DELETE", "/collections/x") == 404 && c.ask("DELETE", "/collections/plain?now=1") == 400);
    std::filesystem::create_directories(dir.path / "there");
    CHECK(c.ask("PUT", "/collections/there", "{}") == 409 && std::filesystem::exists(dir.path / "there"));
    // Methods.
    for (const std::string t : {"/", "/health", "/metrics", "/collections"}) CHECK(c.ask("POST", t, "{}") == 405 && has(c.headers, "Allow: GET, HEAD\r\n") && c.ask("HEAD", t) == 200);
    CHECK(c.ask("PATCH", "/collections/com", "{}") == 405 && has(c.headers, "Allow: GET, HEAD, PUT, DELETE\r\n") && c.ask("DELETE", "/collections/com/documents") == 405 && has(c.headers, "Allow: GET, HEAD, POST, PUT\r\n"));
    CHECK(c.ask("POST", "/collections/com/documents/1", "{}") == 405 && c.ask("GET", "/collections/com/search") == 405 && has(c.headers, "Allow: POST\r\n") && c.ask("BREW", "/collections") == 405);
    CHECK(c.ask("GET", "/nothing") == 404 && c.ask("GET", "/collections/com/documents/1/more") == 404 && c.ask("GET", "/collections/com/documents/1/2/3") == 404 && c.ask("POST", "/collections/com/search/x", "{}") == 404 && c.ask("GET", "/other/com") == 404);
    // Documents by number: leading zeros, numbers that are too large, and parameters.
    CHECK(c.ask("PUT", "/collections/com/documents/007", "{\"vector\":[1,2],\"text\":\"seven\"}") == 200 && c.ask("GET", "/collections/com/documents/7") == 200 && has(c.body, "\"id\":7,") && c.ask("PUT", "/collections/com/documents/000", "{}") == 200 && c.ask("GET", "/collections/com/documents/0") == 200);
    for (const std::string bad : {"x", "-1", "1.5", "99999999999999999999", "000000000000000000001", "%20"}) CHECK(c.ask("GET", "/collections/com/documents/" + bad) == 400);
    CHECK(c.ask("GET", "/collections/com/documents/7?with_vectors=false") == 200 && !has(c.body, "vector") && c.ask("GET", "/collections/com/documents/7?with_vectors=true") == 200 && has(c.body, "\"vector\":[1,2]"));
    CHECK(c.ask("GET", "/collections/com/documents?limit=1&with_vectors=false&with_text=false&with_metadata=false&after=0") == 200 && has(c.body, "{\"documents\":[{\"id\":7}]"));
    for (const std::string bad : {"with_vectors=1", "with_text=", "limit=", "limit=x", "limit=-1", "limit=999999999999999999999", "limt=1", "limit=1&limit=2"}) CHECK(c.ask("GET", "/collections/com/documents?" + bad) == 400);
    CHECK(c.ask("GET", "/collections/com/documents?tenant=a") == 409);  // it has none
    CHECK(c.ask("PATCH", "/collections/com/documents/7", "{\"a\":1}") == 200 && c.ask("PATCH", "/collections/com/documents/8", "{\"a\":1}") == 404 && c.ask("PATCH", "/collections/com/documents/7", "[]") == 400 && c.ask("PUT", "/collections/com/documents/7", "7") == 400 && c.ask("GET", "/collections/com/documents/8") == 404);
    CHECK(c.ask("DELETE", "/collections/com/documents/7") == 200 && has(c.body, "{\"removed\":1}") && c.ask("DELETE", "/collections/com/documents/7") == 200 && has(c.body, "{\"removed\":0}") && c.ask("DELETE", "/collections/com/documents/7?limit=1") == 400);
    // By key and tenant.
    CHECK(c.ask("PUT", "/collections/keyed", "{\"dim\":1,\"string_ids\":true,\"tenant_field\":\"org\"}") == 201 && c.ask("PUT", "/collections/keyed/documents/a%2Fb%20c?tenant=t%26u", "{\"vector\":[1]}") == 200);
    CHECK(c.ask("GET", "/collections/keyed/documents/a%2Fb%20c?tenant=t%26u&with_vectors=true") == 200 && has(c.body, "\"key\":\"a/b c\"") && has(c.body, "\"org\":\"t&u\"") && c.ask("GET", "/collections/keyed/documents/a%2Fb%20c?tenant=other") == 404 && c.ask("GET", "/collections/keyed/documents/%FF") == 400);
    CHECK(c.ask("GET", "/collections/keyed/documents?tenant=t%26u") == 200 && has(c.body, "a/b c") && c.ask("PATCH", "/collections/keyed/documents/a%2Fb%20c?tenant=t%26u", "{\"n\":1}") == 200 && c.ask("DELETE", "/collections/keyed/documents/a%2Fb%20c?tenant=t%26u") == 200);
    // An operation without a body, and one that is not possible.
    CHECK(c.ask("POST", "/collections/com/count") == 200 && c.ask("POST", "/collections/com/count?x=1") == 400 && c.ask("POST", "/collections/com/tenants") == 200 && c.ask("POST", "/collections/com/clear_tenant", "{\"tenant\":\"a\"}") == 409);
    CHECK(c.ask("GET", "/metrics") == 200 && has(c.body, "method=\"other\"") && has(c.body, "hnsw_lite_documents{index=\"com\"} 1\n"));
    s.reset();
    // Everything is there again, but for what was never made.
    std::filesystem::remove_all(dir.path / "there");
    Server again(quiet(dir.path.string()));
    CHECK(again.collection("com") && again.collection("keyed") && again.collection("plain") && !again.collection("x"));
    again.stop();
}

TEST(server, sv13_what_a_request_says_of_itself) {
    const auto read = [](const std::string& text) {
        Parser p({4096, 1000});
        p.append(text.data(), text.size());
        return std::pair{p.advance(), std::move(p)};
    };
    const std::string host = "Host: h\r\n";
    // A client that waits to be asked for the body is asked once; one that already sent it, or sends none, never.
    const std::string expect = "Expect: 100-Continue\r\n";
    auto [a, waits] = read("POST / HTTP/1.1\r\n" + host + expect + "Content-Length: 2\r\n\r\n");
    CHECK(a == Parser::State::More && waits.wants_continue() && !waits.wants_continue());
    auto [b, sent] = read("POST / HTTP/1.1\r\n" + host + expect + "Content-Length: 2\r\n\r\nx");
    CHECK(b == Parser::State::More && !sent.wants_continue());
    auto [d, chunks] = read("POST / HTTP/1.1\r\n" + host + expect + "Transfer-Encoding: chunked\r\n\r\n");
    CHECK(d == Parser::State::More && chunks.wants_continue());
    for (const std::string& none : {"GET / HTTP/1.1\r\n" + host + expect + "\r\n", "POST / HTTP/1.1\r\n" + host + "Expect: magic\r\nContent-Length: 2\r\n\r\n", "POST / HTTP/1.0\r\n" + expect + "Content-Length: 2\r\n\r\n", "POST / HTTP/1.1\r\n" + host + expect + "Content-Length: 0\r\n\r\n"}) {
        auto [state, p] = read(none);
        CHECK(!p.wants_continue());
    }
    // Tabs around and inside a value; escapes at the very end; parts of a query left empty.
    auto [e, tabs] = read("GET /a%41/%7e%7E?%61=%2B&&x=%&y HTTP/1.1\r\nHost: h\r\n\r\n");
    CHECK(e == Parser::State::Failed && tabs.status() == 400);
    auto [f, good] = read("GET /a%41/%7e%7E//b/?%61=%2B+&&x==&y HTTP/1.1\r\nHost:\th\t\r\nX:\t a\tb \r\n\r\n");
    CHECK(f == Parser::State::Ready);
    const http::Request r = good.take();
    CHECK(r.path == (std::vector<std::string>{"aA", "~~", "", "b"}) && *r.header("host") == "h" && *r.header("x") == "a\tb");
    CHECK(r.query == (std::vector<std::pair<std::string, std::string>>{{"a", "+ "}, {"x", "="}, {"y", ""}}));
    for (const std::string bad : {"/%", "/%4", "/%4g", "/%g4", "/?a=%", "/?%=a", "/?a=%4"}) CHECK(read("GET " + bad + " HTTP/1.1\r\nHost: h\r\n\r\n").first == Parser::State::Failed);
    for (const std::string c : {"\x7f", "\x1f", "\x01"}) CHECK(read("GET /" + c + " HTTP/1.1\r\nHost: h\r\n\r\n").first == Parser::State::Failed && read("GET / HTTP/1.1\r\nHost: h\r\nX: a" + c + "b\r\n\r\n").first == Parser::State::Failed);
}

TEST(server, sv14_one_server_for_a_data_directory) {
    const Dir dir;
    {
        const Server first(quiet(dir.path.string()));  // the directory is empty: no collection's lock says it is in use
        CHECK_THROWS_AS(std::runtime_error, Server(quiet(dir.path.string())));
    }
    Server next(quiet(dir.path.string()));  // free again
    next.start();
    CHECK(has(once(next, "PUT", "/collections/a", R"({"dim":2})"), "201 "));
}

TEST(server, sv15_recommend_accepts_what_it_describes) {
    Server s(quiet());
    s.start();
    CHECK(has(once(s, "PUT", "/collections/a", R"({"dim":2,"text":true})"), "201 "));
    CHECK(has(once(s, "POST", "/collections/a/upsert", R"({"documents":[{"id":1,"vector":[1,0]},{"id":2,"vector":[2,0]}]})"), "200 "));
    // Each option described for recommend and search, sent to both.
    const J doc = J::parse(Server::openapi());
    const J& schemas = *doc.find("components")->find("schemas");
    const std::map<std::string, std::string> values{{"filter", "{}"}, {"ef", "50"}, {"target_recall", "0.9"}, {"timeout_ms", "10000"}, {"with_metadata", "true"}, {"with_text", "true"}};
    std::size_t tried = 0;
    REQUIRE(schemas.find("ReadOptions"));
    for (const auto& [name, schema] : schemas.find("ReadOptions")->find("properties")->object("")) {
        const auto v = values.find(name);
        if (v == values.end()) {
            CHECK(name == "tenant" || name == "all_tenants");  // for a collection with tenants
            continue;
        }
        ++tried;
        const std::string option = "\"" + name + "\":" + v->second + "}";  // outside CHECK: MSVC cannot mix raw strings and \" in a macro
        CHECK(has(once(s, "POST", "/collections/a/recommend", R"({"positive":[1],)" + option), "200 "));
        CHECK(has(once(s, "POST", "/collections/a/search", R"({"vector":[1,0],)" + option), "200 "));
    }
    CHECK(tried == values.size());
    const std::string text = Server::openapi();
    const std::size_t at = text.find("/collections/{collection}/recommend");
    REQUIRE(at != std::string::npos);
    const std::size_t end = text.find("\"/collections/{collection}/", at + 10);
    CHECK(text.substr(at, end - at).find("SearchOptions") == std::string::npos);
}

TEST(server, sv16_more_busy_clients_than_connections) {
    // Whoever waited took the place of one just answered, whose next request was lost. Now each
    // answer says that the connection ends after it, and nothing is lost.
    ServerOptions o = quiet();
    o.threads = 2;
    o.max_connections = 3;
    Server s(o);
    s.start();
    CHECK(has(once(s, "PUT", "/collections/a", R"({"dim":2})"), "201 "));
    std::atomic<int> connected{0}, answered{0}, lost{0}, told{0};
    std::vector<std::thread> clients;
    for (int k = 0; k < 8; ++k)
        clients.emplace_back([&] {
            auto c = std::make_unique<Client>(s.port());
            ++connected;
            while (connected < 8) std::this_thread::yield();  // so that some wait from the start
            for (int i = 0; i < 60; ++i) {
                if (!c) c = std::make_unique<Client>(s.port());
                if (c->ask("GET", "/collections/a") != 200) {
                    ++lost;
                    c.reset();
                    continue;
                }
                ++answered;
                if (has(c->headers, "Connection: close")) {
                    ++told;
                    c.reset();
                }
            }
        });
    for (std::thread& t : clients) t.join();
    CHECK(answered == 480 && lost == 0 && told > 0);
    CHECK(!has(once(s, "GET", "/health"), "503"));
}

TEST(server, sv17_a_relative_data_directory_and_timeouts_of_centuries) {
    const Dir dir;
    const std::filesystem::path before = std::filesystem::current_path();
    std::filesystem::create_directories(dir.path / "a");
    std::filesystem::create_directories(dir.path / "b");
    std::filesystem::current_path(dir.path / "a");
    {
        ServerOptions o = quiet("data");
        o.request_timeout = o.idle_timeout = std::chrono::milliseconds::max();  // went round: every client was too late
        Server s(o);
        s.start();
        std::filesystem::current_path(dir.path / "b");
        Client c(s.port());
        CHECK(c.ask("PUT", "/collections/x", R"({"dim":2})") == 201 && c.ask("POST", "/collections/x/checkpoint", "{}") == 200);
    }
    const bool elsewhere = !std::filesystem::is_empty(dir.path / "b");
    std::filesystem::current_path(before);
    CHECK(!elsewhere && std::filesystem::exists(dir.path / "a" / "data" / "x"));
}

TEST(server, sv18_refused_requests_are_counted_and_logged) {
    // A refused request was counted under the route "other", so nobody could see which one
    // fails, and one refused before it was read whole left no line in the log.
    ServerOptions o;
    o.api_key = "secret";
    o.max_body_bytes = 1000;
    o.port = 0;
    std::mutex m;
    std::vector<std::string> lines;
    o.log = [&](const std::string& l) {
        const std::lock_guard lock(m);
        lines.push_back(l);
    };
    Server s(o);
    s.start();
    const auto metrics = s.metrics();
    const auto count = [&](const char* method, const char* route, const char* status) {
        return metrics->value("hnsw_lite_http_requests_total", {{"method", method}, {"route", route}, {"status", status}});
    };
    const auto ask = [&](const std::string& method, const std::string& path, const std::string& body = "", const std::string& key = "secret") {
        Client c(s.port());
        CHECK(c.send(method + " " + path + " HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer " + key + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body));
        return c.receive();
    };
    CHECK(ask("PUT", "/collections/x", R"({"dim":2})") == 201);
    CHECK(ask("GET", "/collections/nope") == 404 && count("GET", "/collections/{collection}", "404") == 1);
    CHECK(ask("POST", "/collections/x/search", "{bad") == 400 && count("POST", "/collections/{collection}/search", "400") == 1);
    CHECK(ask("GET", "/collections/x/documents/7") == 404 && count("GET", "/collections/{collection}/documents/{id}", "404") == 1);
    CHECK(ask("PATCH", "/collections/x/documents") == 405 && count("PATCH", "/collections/{collection}/documents", "405") == 1);
    CHECK(ask("POST", "/collections") == 405 && count("POST", "/collections", "405") == 1);
    CHECK(ask("GET", "/metrics", "", "wrong") == 401 && count("GET", "/metrics", "401") == 1);
    CHECK(ask("GET", "/nothing") == 404 && ask("GET", "/collections/x/nothing/at/all") == 404 && count("GET", "other", "404") == 2);
    {
        const std::lock_guard lock(m);
        CHECK(lines.size() == 9);
        lines.clear();
    }
    CHECK(ask("PUT", "/collections/x", std::string(2000, ' ')) == 413 && count("other", "other", "413") == 1);
    const std::lock_guard lock(m);
    CHECK(lines.size() == 1 && has(lines[0], "\"status\":413") && has(lines[0], "\"method\":\"\"") && has(lines[0], "\"path\":\"\""));
}

TEST(server, sv20_stopped_from_its_log_function) {
    // The line of a refused request is written by the thread that reads the connections: the
    // others are ended by it, so a stop() from there that waited would never return.
    for (const bool refused : {false, true})
        for (const bool own_thread : {false, true}) {
            ServerOptions o = quiet();
            o.max_body_bytes = 1000;
            Server* server = nullptr;
            std::atomic<int> lines{0};
            o.log = [&](const std::string&) {
                ++lines;
                server->stop();
            };
            Server s(o);
            server = &s;
            std::thread runner;
            if (own_thread) s.start();
            else runner = std::thread([&] { s.run(); s.stop(); });  // and after it, from the thread that ran it
            Client c(s.port());
            CHECK(c.send("PUT /collections/x HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(refused ? 2000 : 2) + "\r\n\r\n{}"));
            CHECK(c.receive() == (refused ? 413 : 201));
            if (runner.joinable()) runner.join();
            s.stop();
            CHECK(lines == 1);
        }
}

TEST(server, sv19_the_description_of_a_hit_is_complete) {
    CollectionOptions o;
    o.dim = 2;
    o.sparse = true;
    o.string_ids = true;
    o.vectors = {VectorField{"title", 2}};
    Collection c(o);
    json::call(c, "add", J::parse(R"({"document":{"id":"a","vector":[1,0],"text":"blue shoes","sparse":{"indices":[3],"values":[1]},"vectors":{"title":[1,0]},"metadata":{"n":1}}})"));
    const J found = J::parse(json::call(c, "search", J::parse(R"({"vector":[1,0],"text":"blue","sparse":{"indices":[3],"values":[1]},"vectors":{"title":[1,0]},"with_metadata":true,"with_text":true,"modifiers":{"multiply":{"field":"n"}}})")));
    ServerOptions any_port;
    any_port.port = 0;
    Server s(any_port);
    s.start();
    const std::string answer = once(s, "GET", "/openapi.json");
    const J described = J::parse(answer.substr(answer.find("\r\n\r\n") + 4));
    const J& properties = *described.find("components")->find("schemas")->find("Hit")->find("properties");
    std::size_t members = 0;
    for (const auto& [name, value] : (*found.find("hits"))[0].object("a hit")) {
        ++members;
        if (!properties.find(name)) std::printf("    not described: %s\n", name.c_str());
        CHECK(properties.find(name) != nullptr);
    }
    CHECK(members >= 13);
}
