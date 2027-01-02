/**
 * @file server.cpp
 * @brief The HTTP server (server.h).
 *
 * One thread does all reading and writing, with poll(): idle, slow and stuck clients cost a
 * socket, never a thread. Complete requests go to a pool of threads, one at a time per
 * connection, and their answers come back to be written.
 */
#include "server.h"
#include "files.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>

#include "http.h"
#include "index_format.h"
#include "json_api.h"
#include "openapi.h"
#include "serialize.h"
#include "wal.h"

#ifndef HNSW_LITE_VERSION
#define HNSW_LITE_VERSION "unknown"
#endif

namespace vecdb {

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------- sockets

#if defined(_WIN32)
using Handle = SOCKET;
constexpr Handle kNone = INVALID_SOCKET;
int last_error() { return WSAGetLastError(); }
bool would_block(int e) { return e == WSAEWOULDBLOCK; }
bool interrupted(int) { return false; }
void close_handle(Handle s) { closesocket(s); }
bool set_nonblocking(Handle s) {
    u_long on = 1;
    return ioctlsocket(s, FIONBIO, &on) == 0;
}
int poll_all(std::vector<pollfd>& fds, int ms) { return WSAPoll(fds.data(), static_cast<ULONG>(fds.size()), ms); }
using Length = int;
constexpr int kSendFlags = 0;
constexpr int kShutWrite = SD_SEND;
/// Winsock wants to be started; once is enough for the program.
void start_sockets() {
    static const int failed = [] {
        WSADATA d;
        return WSAStartup(MAKEWORD(2, 2), &d);
    }();
    if (failed) throw std::runtime_error("Server: cannot start Winsock");
}
#else
using Handle = int;
using Length = std::size_t;
constexpr Handle kNone = -1;
int last_error() { return errno; }
bool would_block(int e) { return e == EAGAIN || e == EWOULDBLOCK; }  // GCOVR_EXCL_BR_LINE: one number for both on this system
bool interrupted(int e) { return e == EINTR; }
void close_handle(Handle s) { ::close(s); }
bool set_nonblocking(Handle s) {
    const int flags = fcntl(s, F_GETFL, 0);
    return flags >= 0 && fcntl(s, F_SETFL, flags | O_NONBLOCK) == 0 && fcntl(s, F_SETFD, FD_CLOEXEC) == 0;  // GCOVR_EXCL_BR_LINE: needs a failing system call
}
int poll_all(std::vector<pollfd>& fds, int ms) { return ::poll(fds.data(), static_cast<nfds_t>(fds.size()), ms); }
#if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;  // macOS: SO_NOSIGPIPE on the socket instead
#endif
constexpr int kShutWrite = SHUT_WR;
void start_sockets() {}
#endif

/// Closed when it goes.
class Socket {
public:
    Socket() = default;
    explicit Socket(Handle h) : h_(h) {}
    ~Socket() { reset(); }
    Socket(Socket&& o) noexcept : h_(std::exchange(o.h_, kNone)) {}
    Socket& operator=(Socket&& o) noexcept {
        if (this != &o) {  // GCOVR_EXCL_BR_LINE: never moved onto itself
            reset();
            h_ = std::exchange(o.h_, kNone);
        }
        return *this;
    }
    void reset() {
        if (h_ != kNone) close_handle(std::exchange(h_, kNone));
    }
    Handle get() const { return h_; }
    explicit operator bool() const { return h_ != kNone; }

private:
    Handle h_ = kNone;
};

void prepare(const Socket& s) {
    const int on = 1;
    (void)setsockopt(s.get(), IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof on);
#if defined(SO_NOSIGPIPE)
    (void)setsockopt(s.get(), SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
}

struct Address {
    sockaddr_storage at{};
    socklen_t size = 0;
    bool v6 = false, local = false;  // local: only this machine reaches it
};

Address address_of(const std::string& host, std::uint16_t port) {
    Address a;
    const std::string h = host == "localhost" ? "127.0.0.1" : host;  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    if (in_addr v4{}; inet_pton(AF_INET, h.c_str(), &v4) == 1) {
        sockaddr_in s{};
        s.sin_family = AF_INET;
        s.sin_addr = v4;
        s.sin_port = htons(port);
        std::memcpy(&a.at, &s, sizeof s);
        a.size = sizeof s;
        a.local = (ntohl(v4.s_addr) >> 24) == 127;
        return a;
    }
    if (in6_addr v6{}; inet_pton(AF_INET6, h.c_str(), &v6) == 1) {
        sockaddr_in6 s{};
        s.sin6_family = AF_INET6;
        s.sin6_addr = v6;
        s.sin6_port = htons(port);
        std::memcpy(&a.at, &s, sizeof s);
        a.size = sizeof s;
        a.v6 = true;
        a.local = IN6_IS_ADDR_LOOPBACK(&v6);  // GCOVR_EXCL_BR_LINE: needs IPv6
        return a;
    }
    throw std::invalid_argument("ServerOptions::host must be an IP address or localhost, not " + json::quote(host));
}

[[noreturn]] void socket_failed(const std::string& what) { throw std::runtime_error("Server: " + what + ": " + std::system_category().message(last_error())); }

Socket listen_on(const Address& a, const std::string& where) {
    Socket s(::socket(a.at.ss_family, SOCK_STREAM, 0));
    if (!s) socket_failed("cannot open a socket");  // GCOVR_EXCL_BR_LINE: needs a system without sockets left
    const int on = 1;
#if defined(_WIN32)
    // (there SO_REUSEADDR would let another program take the port over)
    (void)setsockopt(s.get(), SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&on), sizeof on);
#else
    (void)setsockopt(s.get(), SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
#endif
    if (a.v6) (void)setsockopt(s.get(), IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&on), sizeof on);  // GCOVR_EXCL_BR_LINE: needs IPv6
    if (::bind(s.get(), reinterpret_cast<const sockaddr*>(&a.at), a.size) != 0) socket_failed("cannot use " + where);
    if (::listen(s.get(), 512) != 0 || !set_nonblocking(s.get())) socket_failed("cannot listen on " + where);  // GCOVR_EXCL_BR_LINE: a bound socket listens
    return s;
}

std::uint16_t port_of(const Socket& s) {
    sockaddr_storage at{};
    socklen_t size = sizeof at;
    if (::getsockname(s.get(), reinterpret_cast<sockaddr*>(&at), &size) != 0) socket_failed("getsockname");  // GCOVR_EXCL_BR_LINE: a bound socket has a name
    if (at.ss_family == AF_INET6) {  // GCOVR_EXCL_BR_LINE: needs IPv6
        sockaddr_in6 v6;
        std::memcpy(&v6, &at, sizeof v6);
        return ntohs(v6.sin6_port);
    }
    sockaddr_in v4;
    std::memcpy(&v4, &at, sizeof v4);
    return ntohs(v4.sin_port);
}

/// Wakes the polling thread: a datagram socket connected to itself, which every system has.
class Waker {
public:
    Waker() {
        start_sockets();  // here, as this is the server's first socket: a member, opened before Impl's constructor runs
        s_ = Socket(::socket(AF_INET, SOCK_DGRAM, 0));
        Address a = address_of("127.0.0.1", 0);
        if (!s_ || ::bind(s_.get(), reinterpret_cast<const sockaddr*>(&a.at), a.size) != 0) socket_failed("cannot open a socket");  // GCOVR_EXCL_BR_LINE: needs a system without sockets left
        a = address_of("127.0.0.1", port_of(s_));
        if (::connect(s_.get(), reinterpret_cast<const sockaddr*>(&a.at), a.size) != 0 || !set_nonblocking(s_.get())) socket_failed("cannot open a socket");  // GCOVR_EXCL_BR_LINE: as above
    }
    Handle get() const { return s_.get(); }
    void wake() const {
        if (pending_.exchange(true)) return;
        // A send can fail for a moment (no buffer free; seen on Windows). Left at that, the flag
        // would stay on with nothing sent, and nobody would be woken ever after.
        for (int tries = 0; ::send(s_.get(), "w", 1, kSendFlags) != 1; ++tries) {  // GCOVR_EXCL_BR_LINE: needs a system short of buffers
            // GCOVR_EXCL_START: as above
            if (tries == 100) {
                pending_ = false;  // the next one tries again; the polling thread looks every second anyway
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            // GCOVR_EXCL_STOP
        }
    }
    void clear() const {
        char buf[16];
        while (::recv(s_.get(), buf, sizeof buf, 0) > 0) {
        }
        // Only now: the other way round, a wake between the two would be read here with
        // the flag left on, and none would be sent ever after. (What a wake now skipped
        // was for is seen, as the queue is read after this.)
        pending_ = false;
    }

private:
    Socket s_;
    mutable std::atomic<bool> pending_{false};
};

// ---------------------------------------------------------------- answers

struct Response {
    int status = 200;
    std::string body;
    std::string type = "application/json";
    std::vector<std::pair<std::string, std::string>> headers;
    std::string route = "other";  // for metrics: a pattern, never what a client chose
};

/// Answered as an error with this status.
struct Refused : std::runtime_error {
    int status;
    std::vector<std::pair<std::string, std::string>> headers;
    Refused(int s, const std::string& why, std::vector<std::pair<std::string, std::string>> h = {}) : std::runtime_error(why), status(s), headers(std::move(h)) {}
};

Response error(int status, std::string_view why) {
    Response r;
    r.status = status;
    r.body = "{\"error\":{\"status\":" + std::to_string(status) + ",\"message\":" + json::quote(why) + "}}";
    return r;
}

/// Takes the same time wherever the two differ.
bool same_secret(std::string_view given, std::string_view secret) {
    unsigned char differ = given.size() == secret.size() ? 0 : 1;
    for (std::size_t i = 0; i < given.size(); ++i) differ = static_cast<unsigned char>(differ | (given[i] ^ secret[i % secret.size()]));
    return differ == 0;
}

/// The name in "name:port", "[::1]:port".
std::string_view host_of(std::string_view h) {
    if (!h.empty() && h[0] == '[') return h.substr(0, h.find(']') + 1);
    return h.substr(0, h.find(':'));
}

bool is_ip(std::string_view h) {
    if (h.size() > 2 && h.front() == '[' && h.back() == ']') {
        in6_addr a{};
        return inet_pton(AF_INET6, std::string(h.substr(1, h.size() - 2)).c_str(), &a) == 1;
    }
    in_addr a{};
    return inet_pton(AF_INET, std::string(h).c_str(), &a) == 1;
}

std::string lowered(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    return out;
}

/// A name for a collection, which is also a directory's on every system.
void check_name(const std::string& name) {
    static const std::set<std::string> taken{"con", "prn", "aux", "nul"};  // devices, on Windows  GCOVR_EXCL_BR_LINE: initialization guard
    const bool device = taken.count(name) || (name.size() == 4 && (name.rfind("com", 0) == 0 || name.rfind("lpt", 0) == 0) && name[3] >= '0' && name[3] <= '9');
    if (name.empty() || name.size() > 64 || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos || name[0] == '-' || name[0] == '_' || device)
        throw std::invalid_argument("not a possible name for a collection: " + json::quote(name.substr(0, 100)) + " (1 to 64 of a-z 0-9 _ -, beginning with a letter or digit)");
}

std::string read_whole(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    if (!in || !out) throw std::runtime_error("Server: cannot read " + path.string());  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
    return out.str();
}

/// Digits as JSON writes the number: without zeros before it.
std::string whole(std::string_view digits) {
    const std::size_t first = digits.find_first_not_of('0');
    if (first == std::string_view::npos) return "0";
    return std::string(digits.substr(first));
}

/// `object` (JSON text of an object) with members before its own.
std::string with_members(const std::string& members, const std::string& object) {
    const std::size_t brace = object.find('{');
    const std::size_t next = object.find_first_not_of(" \t\r\n", brace + 1);
    return "{" + members + (object[next] == '}' ? "" : ",") + object.substr(brace + 1);
}

}  // namespace

// ---------------------------------------------------------------- the server

struct Server::Impl {
    /// A collection being served. Requests hold `use` shared; deleting it waits for them.
    struct Entry {
        std::shared_mutex use;
        std::shared_ptr<Collection> c;  // null: deleted meanwhile
        bool own = true;                // made over HTTP
    };
    struct Connection {
        Socket socket;
        http::Parser parser;
        std::string out;       // to be written
        std::size_t sent = 0;
        bool busy = false;     // a request of it is being answered
        bool last = false;     // to be closed once `out` is written
        bool draining = false; // written: what still comes is thrown away, so that the answer is not lost with it
        bool gone = false;
        bool eof = false;      // the client sends no more
        std::size_t answering = 0;  // bytes of the request being answered
        std::size_t counted = 0;    // of buffered_
        Clock::time_point since = Clock::now();  // of the last progress that matters for the timeout
        Connection(Socket s, http::Parser::Limits limits) : socket(std::move(s)), parser(limits) {}
    };
    struct Job {
        Connection* connection;
        http::Request request;
    };
    struct Done {
        Connection* connection;
        std::string out;
        bool keep;
    };

    ServerOptions o;
    Address address;
    std::size_t workers = 1;
    std::shared_ptr<Metrics> metrics = std::make_shared<Metrics>();
    std::string docs = Server::openapi();

    std::optional<FileLock> data_lock;  // one server per data directory; released after the collections
    mutable std::shared_mutex mutex;  // over `entries`
    std::map<std::string, std::shared_ptr<Entry>> entries;
    std::mutex changing;              // one collection is made or deleted at a time
    std::uint64_t removed = 0;        // numbers for the directories of deleted ones

    Waker waker;
    Socket listener;
    std::uint16_t port = 0;

    std::mutex queue_mutex;
    std::condition_variable queue_ready;
    std::deque<Job> jobs;
    std::vector<Done> done;
    bool closing = false;  // the pool ends once `jobs` is empty

    std::atomic<bool> stopping{false};
    std::atomic<bool> crowded{false};  // others wait for a connection: answers end theirs
    std::mutex run_mutex;  // over the two below
    std::condition_variable run_ended;
    bool running = false, ran = false;
    std::thread own_thread;
    std::mutex log_mutex;
    std::size_t buffered_ = 0;

    static inline thread_local const Impl* inside = nullptr;  // the server a thread answers for

    explicit Impl(ServerOptions options) : o(std::move(options)) {
        address = address_of(o.host, o.port);
        if (!address.local && o.api_key.empty() && !o.allow_open_access)
            throw std::invalid_argument("Server: listening on " + o.host + " without an API key would let anyone who reaches it read and delete everything: set one, or allow_open_access");
        if (!o.read_only_api_key.empty() && (o.api_key.empty() || o.read_only_api_key == o.api_key)) throw std::invalid_argument("ServerOptions::read_only_api_key needs an api_key, and another one");
        for (const std::string* k : {&o.api_key, &o.read_only_api_key})
            if (std::any_of(k->begin(), k->end(), [](char c) { return static_cast<unsigned char>(c) <= 32 || static_cast<unsigned char>(c) >= 127; })) throw std::invalid_argument("Server: API keys must be printable ASCII without spaces");
        if (o.max_connections == 0 || o.max_body_bytes == 0 || o.max_buffered_bytes == 0) throw std::invalid_argument("ServerOptions: limits must be at least 1");
        if (o.request_timeout.count() <= 0 || o.idle_timeout.count() <= 0) throw std::invalid_argument("ServerOptions: timeouts must be positive");
        if (o.cors_origin.find_first_of("\r\n") != std::string::npos) throw std::invalid_argument("ServerOptions::cors_origin is not an origin");
        o.request_timeout = bounded_wait(o.request_timeout);
        o.idle_timeout = bounded_wait(o.idle_timeout);
        workers = o.threads ? o.threads : std::max(1u, std::thread::hardware_concurrency());
        metrics->describe("hnsw_lite_http_requests_total", "HTTP requests answered, by route and status");
        metrics->describe("hnsw_lite_http_request_seconds", "Time to answer an HTTP request", "s");
        metrics->describe("hnsw_lite_documents", "Documents stored");
        // First the address, so that a second server fails before it touches any file.
        listener = listen_on(address, o.host + ":" + std::to_string(o.port));
        port = port_of(listener);
        if (!o.data_dir.empty()) open_all();
    }

    // ------------------------------------------------------------ collections

    fs::path dir_of(const std::string& name) const { return fs::path(o.data_dir) / name; }

    void open_all() {
        o.data_dir = fs::absolute(checked_path(o.data_dir)).string();  // the program may change its working directory
        fs::create_directories(o.data_dir);
        try {  // each collection has a lock of its own, but an empty directory has none, and new ones are not seen by the other
            data_lock.emplace((fs::path(o.data_dir) / ".lock").string());
        } catch (const std::exception&) {
            throw std::runtime_error("Server: " + o.data_dir + " is in use by another server (or cannot be written)");
        }
        std::vector<fs::path> dirs;
        for (const auto& e : fs::directory_iterator(o.data_dir))
            if (e.is_directory()) dirs.push_back(e.path());
        std::sort(dirs.begin(), dirs.end());
        for (const fs::path& d : dirs) {
            const std::string name = d.filename().string();
            if (name.rfind(".removed-", 0) == 0 || name.rfind(".new-", 0) == 0) {  // left by a server that ended meanwhile
                std::error_code ignored;
                fs::remove_all(d, ignored);
                continue;
            }
            if (!fs::exists(d / "settings.json")) continue;  // not ours
            try {
                check_name(name);
                const CollectionOptions options = json::collection_options(json::Value::parse(read_whole(d / "settings.json")));
                publish(name, Collection::open((d / "data").string(), options), true);
            } catch (const std::exception& e) {  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
                throw std::runtime_error("Server: cannot open the collection in " + d.string() + ": " + e.what());
            }
        }
    }

    void publish(const std::string& name, std::shared_ptr<Collection> c, bool own) {
        if (own) c->observe(std::make_shared<MetricsObserver>(metrics), {name, 0});
        auto e = std::make_shared<Entry>();
        e->c = std::move(c);
        e->own = own;
        const std::unique_lock lock(mutex);
        if (!entries.emplace(name, std::move(e)).second) throw std::invalid_argument("a collection named " + json::quote(name) + " is there already");
    }

    std::shared_ptr<Entry> find(const std::string& name) const {
        const std::shared_lock lock(mutex);
        const auto e = entries.find(name);
        return e == entries.end() ? nullptr : e->second;
    }

    void create(const std::string& name, const std::string& settings) {
        const CollectionOptions options = json::collection_options(settings.empty() ? json::Value() : json::Value::parse(settings));
        if (o.data_dir.empty()) return publish(name, std::make_shared<Collection>(options), true);
        (void)Collection(options);  // refuses what is not possible, before anything is written
        // Complete before it has its name: a server that ends here leaves nothing behind.
        const fs::path fresh = dir_of(".new-" + name), dir = dir_of(name);
        if (fs::exists(dir)) throw Refused(409, "there is a directory of that name already in the data directory");
        fs::remove_all(fresh);
        fs::create_directories(fresh);
        try {
            format::save_to_file((fresh / "settings.json").string(), [&](std::ostream& out) { out << (settings.empty() ? "{}" : settings.c_str()); });
            wal::sync_path((fresh / "settings.json").string());
            wal::sync_directory(fresh.string());
            fs::rename(fresh, dir);
            wal::sync_directory(o.data_dir);
            publish(name, Collection::open((dir / "data").string(), options), true);
        } catch (...) {
            // Renamed back first: that needs no open file (there may be none to be had), and what
            // cannot be deleted under this name is, by the next attempt or the next start.
            std::error_code ignored;
            fs::rename(dir, fresh, ignored);
            fs::remove_all(fresh, ignored);  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
            throw;
        }
    }

    void remove(const std::string& name) {
        const std::shared_ptr<Entry> e = find(name);
        if (!e) throw Refused(404, "no collection " + json::quote(name));
        if (!e->own) throw Refused(409, "this collection belongs to the program that serves it, and cannot be deleted from here");
        {
            const std::unique_lock lock(mutex);
            entries.erase(name);
        }
        const std::unique_lock last(e->use);  // the requests that use it finish first
        e->c.reset();
        metrics->set("hnsw_lite_documents", {{"index", name}}, 0);  // GCOVR_EXCL_BR_LINE: cleanup of an initializer list
        if (o.data_dir.empty()) return;
        // Gone at once, whatever happens while its files are being deleted.
        const fs::path away = dir_of(".removed-" + name + "-" + std::to_string(++removed));
        fs::remove_all(away);
        fs::rename(dir_of(name), away);
        wal::sync_directory(o.data_dir);
        std::error_code ignored;
        fs::remove_all(away, ignored);
    }

    // ------------------------------------------------------------ requests

    /// Who asks: whether they may read, and change. Throws Refused.
    void authorize(const http::Request& r, bool changes, bool open) const {
        if (o.api_key.empty()) {
            // A page of another site, in a browser on this machine, can send requests here,
            // or give its own name this machine's address: neither may use the server.
            if (address.local) {
                const std::string* h = r.header("host");
                const std::string host = lowered(h ? host_of(*h) : std::string_view());  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
                if (h && !is_ip(host) && host != "localhost" && !(host.size() > 10 && host.compare(host.size() - 10, 10, ".localhost") == 0)) throw Refused(421, "this server answers to localhost and IP addresses only, unless it has an API key");  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
            }
        } else if (!open) {
            std::string_view given;
            if (const std::string* a = r.header("authorization"); a && lowered(std::string_view(*a).substr(0, 7)) == "bearer ") given = std::string_view(*a).substr(7);  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
            else if (const std::string* k = r.header("x-api-key")) given = *k;
            const bool full = same_secret(given, o.api_key), reader = !o.read_only_api_key.empty() && same_secret(given, o.read_only_api_key);
            if (!full && !reader) throw Refused(401, given.empty() ? "an API key is needed: Authorization: Bearer KEY" : "the API key is not right", {{"WWW-Authenticate", "Bearer"}});  // GCOVR_EXCL_BR_LINE: cleanup of an initializer list
            if (!full && changes) throw Refused(403, "this API key can only read");
        }
        if (changes && o.read_only) throw Refused(403, "this server is read-only");
    }

    /// Refuses pages of other sites; says what a browser needs to know for the one allowed.
    void check_origin(const http::Request& r, Response& out) const {
        const std::string* origin = r.header("origin");
        if (!origin) return;
        if (const std::string* host = r.header("host")) {
            const std::string page = lowered(*origin), here = "://" + lowered(*host);
            if (page == "http" + here || page == "https" + here) return;  // (https: a proxy before this server)  GCOVR_EXCL_BR_LINE: cleanup of temporaries
        }
        if (o.cors_origin.empty() || (o.cors_origin != "*" && *origin != o.cors_origin)) throw Refused(403, "pages of " + *origin + " may not use this server");
        out.headers.emplace_back("Access-Control-Allow-Origin", o.cors_origin);
        out.headers.emplace_back("Vary", "Origin");
    }

    template <class F>
    auto with(const std::string& name, F&& f) const {
        const std::shared_ptr<Entry> e = find(name);
        if (!e) throw Refused(404, "no collection " + json::quote(name.substr(0, 100)));
        const std::shared_lock use(e->use);
        if (!e->c) throw Refused(404, "no collection " + json::quote(name));  // GCOVR_EXCL_LINE: deleted between the two lines above
        return f(*e->c);
    }

    /// Arguments in the query of a request without a body, as JSON members.
    static std::string arguments(const http::Request& r, std::initializer_list<std::string_view> allowed) {
        std::string out;
        for (const auto& [name, value] : r.query) {
            if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) throw std::invalid_argument("unknown parameter " + json::quote(name.substr(0, 100)));
            const bool text = name == "tenant", truth = value == "true" || value == "false", number = !value.empty() && value.size() <= 20 && value.find_first_not_of("0123456789") == std::string::npos;
            if (!text && !(name.rfind("with_", 0) == 0 ? truth : number)) throw std::invalid_argument(name + ": expected " + (name.rfind("with_", 0) == 0 ? "true or false" : "a whole number"));
            out += (out.empty() ? "" : ",") + json::quote(name) + ":" + (text ? json::quote(value) : number ? whole(value) : value);
        }
        return out;
    }

    /// The document a path names: by key where documents have them, else by ID.
    static std::string id_member(const Collection& c, const std::string& part) {
        if (c.options().string_ids) {
            for (std::size_t i = 0, n = 0; i < part.size(); i += n)
                if ((n = json::utf8_length(std::string_view(part).substr(i))) == 0) throw std::invalid_argument("the key in the path is not UTF-8");
            return "\"id\":" + json::quote(part);
        }
        if (part.empty() || part.size() > 20 || part.find_first_not_of("0123456789") != std::string::npos) throw std::invalid_argument("the ID in the path is not a whole number");
        return "\"id\":" + whole(part);
    }

    [[noreturn]] static void method_not_allowed(const std::string& allowed) { throw Refused(405, "allowed here: " + allowed, {{"Allow", allowed}}); }  // GCOVR_EXCL_BR_LINE: cleanup of an initializer list

    /// Fills `out`, its route first: a request refused (thrown) is counted under it too.
    void answer(const http::Request& r, Response& out) {
        const std::vector<std::string>& p = r.path;
        const std::string method = r.method == "HEAD" ? "GET" : r.method;  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        check_origin(r, out);
        if (method == "OPTIONS") {
            out.status = 204;
            out.route = "OPTIONS";
            out.headers.emplace_back("Access-Control-Allow-Methods", "GET, HEAD, POST, PUT, PATCH, DELETE");
            out.headers.emplace_back("Access-Control-Allow-Headers", "authorization, content-type, x-api-key");
            out.headers.emplace_back("Access-Control-Max-Age", "600");
            return;
        }
        const auto only = [&](const char* m) {
            if (method != m) method_not_allowed(std::string(m) == "GET" ? "GET, HEAD" : m);
        };
        if (p.empty() || (p.size() == 1 && p[0] != "collections")) {
            const std::string at = p.empty() ? "" : p[0];  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
            const bool open = at == "health" || at == "openapi.json";
            const bool known = at.empty() || open || at == "metrics";
            if (known) out.route = "/" + at;
            authorize(r, false, open);
            if (known) {
                only("GET");
                (void)arguments(r, {});
            }
            if (at.empty()) out.body = "{\"name\":\"hnsw-lite\",\"version\":" + json::quote(HNSW_LITE_VERSION) + ",\"openapi\":\"/openapi.json\"}";
            else if (at == "health") out.body = "{\"status\":\"ok\"}";
            else if (at == "openapi.json") out.body = docs;
            else if (at == "metrics") {
                for (const std::string& name : names())
                    if (const auto e = find(name)) {  // GCOVR_EXCL_BR_LINE: only if it is deleted meanwhile
                        const std::shared_lock use(e->use);
                        if (e->c) metrics->set("hnsw_lite_documents", {{"index", name}}, static_cast<double>(e->c->size()));  // GCOVR_EXCL_BR_LINE: only if it is deleted meanwhile
                    }
                out.type = "text/plain; version=0.0.4; charset=utf-8";
                out.body = metrics->prometheus();
            } else {
                throw Refused(404, "nothing here: /openapi.json lists what there is");
            }
            return;
        }
        if (p[0] != "collections" || p.size() > 4) {
            authorize(r, false, false);
            throw Refused(404, "nothing here: /openapi.json lists what there is");
        }
        if (p.size() == 1) {
            out.route = "/collections";
            authorize(r, false, false);
            only("GET");
            (void)arguments(r, {});
            out.body = "{\"collections\":[";
            for (const std::string& name : names())
                if (const auto e = find(name)) {  // GCOVR_EXCL_BR_LINE: only if it is deleted meanwhile
                    const std::shared_lock use(e->use);
                    if (e->c) out.body += (out.body.back() == '[' ? "" : ",") + ("{\"name\":" + json::quote(name) + ",\"documents\":" + std::to_string(e->c->size()) + "}");  // GCOVR_EXCL_BR_LINE: only if it is deleted meanwhile
                }
            out.body += "]}";
            return;
        }
        const std::string& name = p[1];
        if (p.size() == 2) {
            out.route = "/collections/{collection}";
            authorize(r, method != "GET", false);
            if (method == "GET") {
                (void)arguments(r, {});
                out.body = with(name, [](Collection& c) { return json::call(c, "info", json::Value()); });
            } else if (method == "PUT") {
                bool if_missing = false;
                for (const auto& [n, v] : r.query) {
                    if (n != "if_not_exists" || (v != "true" && v != "false")) throw std::invalid_argument("unknown parameter " + json::quote(n) + ": expected if_not_exists=true");
                    if_missing = v == "true";
                }
                check_name(name);
                const std::lock_guard one(changing);
                out.status = 201;
                if (find(name)) {
                    if (!if_missing) throw Refused(409, "a collection named " + json::quote(name) + " is there already");
                    out.status = 200;
                } else {
                    create(name, r.body);
                }
                out.body = with(name, [](Collection& c) { return json::call(c, "info", json::Value()); });
            } else if (method == "DELETE") {
                (void)arguments(r, {});
                const std::lock_guard one(changing);
                remove(name);
                out.body = "{\"deleted\":true}";
            } else {
                method_not_allowed("GET, HEAD, PUT, DELETE");
            }
            return;
        }
        if (p[2] == "documents") {
            if (p.size() == 3) {
                out.route = "/collections/{collection}/documents";
                authorize(r, method != "GET", false);
                if (method == "GET") {
                    out.body = with(name, [&](Collection& c) { return json::call(c, "scan", json::Value::parse("{" + arguments(r, {"limit", "after", "tenant", "with_vectors", "with_text", "with_metadata"}) + "}")); });
                } else if (method == "POST" || method == "PUT") {
                    (void)arguments(r, {});
                    const json::Value body = json::Value::parse(r.body);
                    out.body = with(name, [&](Collection& c) { return json::call(c, method == "POST" ? "add" : "upsert", body); });
                } else {
                    method_not_allowed("GET, HEAD, POST, PUT");
                }
                return;
            }
            out.route = "/collections/{collection}/documents/{id}";
            authorize(r, method != "GET", false);
            if (method == "PUT" || method == "PATCH") (void)json::Value::parse(r.body).object("the body");
            const std::string args = method == "GET" ? arguments(r, {"tenant", "with_vectors"}) : arguments(r, {"tenant"});
            out.body = with(name, [&](Collection& c) {
                const std::string id = id_member(c, p[3]), more = args.empty() ? "" : "," + args;  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
                const auto call = [&](std::string_view op, const std::string& a) { return json::call(c, op, json::Value::parse(a)); };
                if (method == "GET") {
                    const std::string found = call("get", "{" + id + more + "}");
                    static constexpr std::string_view before = "{\"documents\":[", after = "]}";
                    const std::string one = found.substr(before.size(), found.size() - before.size() - after.size());
                    if (one == "null") throw Refused(404, "no document " + json::quote(p[3].substr(0, 100)));
                    return one;
                }
                if (method == "PUT") return call("upsert", "{\"document\":" + with_members(id, r.body) + more + "}");
                if (method == "PATCH") {
                    const std::string changed = call("set_metadata", "{" + id + ",\"metadata\":" + r.body + more + "}");
                    if (changed == "{\"changed\":0}") throw Refused(404, "no document " + json::quote(p[3].substr(0, 100)));
                    return changed;
                }
                if (method == "DELETE") return call("remove", "{" + id + more + "}");
                method_not_allowed("GET, HEAD, PUT, PATCH, DELETE");
            });
            return;
        }
        // Everything else a collection can do: POST /collections/{collection}/{operation}.
        const std::string& operation = p[2];
        const std::vector<std::string_view> known = json::operations();
        if (p.size() != 3 || std::find(known.begin(), known.end(), operation) == known.end()) {
            authorize(r, false, false);
            throw Refused(404, "nothing here: /openapi.json lists what there is");
        }
        out.route = "/collections/{collection}/" + operation;
        authorize(r, !json::reads_only(operation), false);
        only("POST");
        (void)arguments(r, {});
        const json::Value body = r.body.empty() ? json::Value() : json::Value::parse(r.body);
        out.body = with(name, [&](Collection& c) { return json::call(c, operation, body); });
    }

    std::vector<std::string> names() const {
        const std::shared_lock lock(mutex);
        std::vector<std::string> out;
        for (const auto& [name, e] : entries) out.push_back(name);
        return out;
    }

    /// The bytes that answer a request, whatever happens.
    std::string respond(const http::Request& r, bool keep) {
        const auto start = Clock::now();
        Response out;
        const auto failed = [&](int status, const std::string& why) {
            Response e = error(status, why);
            e.route = std::move(out.route);
            out = std::move(e);
        };
        try {
            answer(r, out);
        } catch (const Refused& e) {  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
            failed(e.status, e.what());
            out.headers = e.headers;
        } catch (const std::invalid_argument& e) {
            failed(400, e.what());
        } catch (const std::out_of_range& e) {
            failed(400, e.what());  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        } catch (const std::bad_alloc&) {
            failed(503, "out of memory");  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        } catch (const std::length_error&) {
            failed(503, "out of memory");  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        } catch (const std::logic_error& e) {
            failed(409, e.what());
        } catch (const std::exception& e) {
            failed(500, e.what());  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
        }
        if (o.cors_origin.size() && out.status >= 400 && out.status != 403)  // a page may read why
            if (const std::string* origin = r.header("origin"); origin && (o.cors_origin == "*" || *origin == o.cors_origin)) out.headers.emplace_back("Access-Control-Allow-Origin", o.cors_origin);
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        try {
            static const std::set<std::string> methods{"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"};  // GCOVR_EXCL_BR_LINE: initialization guard
            const std::string method = methods.count(r.method) ? r.method : "other";  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
            metrics->add("hnsw_lite_http_requests_total", {{"method", method}, {"route", out.route}, {"status", std::to_string(out.status)}});  // GCOVR_EXCL_BR_LINE: cleanup of an initializer list
            metrics->observe("hnsw_lite_http_request_seconds", {{"method", method}, {"route", out.route}}, seconds);  // GCOVR_EXCL_BR_LINE: cleanup of an initializer list
            write_log(r.method, r.target, out.status, seconds);
        } catch (...) {  // GCOVR_EXCL_LINE: counting must not cost the answer; only memory running out gets here
        }
        return bytes_of(out, r.method == "HEAD", keep);
    }

    void write_log(const std::string& method, const std::string& target, int status, double seconds) {
        if (!o.log) return;
        const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string line = "{\"time_ms\":" + std::to_string(now) + ",\"method\":" + json::quote(method.substr(0, 32)) + ",\"path\":" + json::quote(target.substr(0, 512)) + ",\"status\":" + std::to_string(status) + ",\"ms\":" + json::number(std::round(seconds * 1e6) / 1e3) + "}";
        const std::lock_guard one(log_mutex);
        try {
            o.log(line);
        } catch (...) {
        }
    }

    static std::string bytes_of(const Response& r, bool head, bool keep) {
        std::string out = "HTTP/1.1 " + std::to_string(r.status) + " " + http::reason(r.status) + "\r\n";
        if (r.status != 204) out += "Content-Type: " + r.type + "\r\nContent-Length: " + std::to_string(r.body.size()) + "\r\n";
        out += "X-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\n";
        for (const auto& [n, v] : r.headers) out += n + ": " + v + "\r\n";
        if (!keep) out += "Connection: close\r\n";
        out += "\r\n";
        if (!head && r.status != 204) out += r.body;
        return out;
    }

    // ------------------------------------------------------------ the pool

    void work() {
        inside = this;
        while (true) {
            Job job;
            {
                std::unique_lock lock(queue_mutex);
                queue_ready.wait(lock, [&] { return closing || !jobs.empty(); });
                if (jobs.empty()) return;
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            Done d{job.connection, {}, job.request.keep_alive && !stopping && !crowded};
            try {
                d.out = respond(job.request, d.keep);
            } catch (...) {  // not even the error could be put together: close the connection
                d.keep = false;
            }
            job.request = {};
            {
                const std::lock_guard lock(queue_mutex);
                done.push_back(std::move(d));  // (room was made when the request was queued)
            }
            waker.wake();
        }
    }

    // ------------------------------------------------------------ the polling thread

    void count_buffer(Connection& c) {
        const std::size_t now = c.gone ? 0 : c.parser.buffered() + c.answering;
        buffered_ += now - c.counted;
        c.counted = now;
    }

    /// Answers without the pool (a request that cannot be read), and closes.
    void refuse(Connection& c, int status, const std::string& why) {
        c.out = bytes_of(error(status, why), false, false);
        c.sent = 0;
        c.last = true;
        c.since = Clock::now();
        metrics->add("hnsw_lite_http_requests_total", {{"method", "other"}, {"route", "other"}, {"status", std::to_string(status)}});  // GCOVR_EXCL_BR_LINE: cleanup of an initializer list
        write_log("", "", status, 0);  // what was asked is not known
    }

    /// What the bytes so far amount to.
    void parse(Connection& c) {
        if (c.busy || c.last || !c.out.empty()) return;  // GCOVR_EXCL_BR_LINE: asked only of a connection that can take a request
        switch (c.parser.advance()) {  // GCOVR_EXCL_BR_LINE: every state is listed
            case http::Parser::State::Failed: refuse(c, c.parser.status(), c.parser.why()); break;
            case http::Parser::State::Ready: {
                http::Request r = c.parser.take();
                const std::size_t bytes = r.body.size();
                const std::lock_guard lock(queue_mutex);
                done.reserve(o.max_connections);  // (so that a worker never needs memory to say it is done)
                jobs.push_back({&c, std::move(r)});
                c.busy = true;
                c.answering = bytes;
                queue_ready.notify_one();
                break;
            }
            case http::Parser::State::More:
                if (c.eof) c.gone = true;
                else if (c.parser.wants_continue()) c.out = "HTTP/1.1 100 Continue\r\n\r\n";
                break;
        }
        count_buffer(c);
    }

    void read(Connection& c) {
        for (int blocks = 0; blocks < 16; ++blocks) {  // then the others get their turn
            const auto n = ::recv(c.socket.get(), block_.data(), static_cast<Length>(block_.size()), 0);
            if (n < 0) {
                const int e = last_error();
                if (interrupted(e)) continue;  // GCOVR_EXCL_BR_LINE: needs a signal
                if (!would_block(e)) c.gone = true;  // GCOVR_EXCL_BR_LINE: timing decides
                break;
            }
            if (n == 0) {
                c.eof = true;
                if (c.draining || (!c.busy && c.out.empty() && c.parser.idle())) c.gone = true;  // GCOVR_EXCL_BR_LINE: timing decides
                break;
            }
            if (c.draining || c.last) continue;  // thrown away  GCOVR_EXCL_BR_LINE: timing decides
            if (c.parser.idle()) c.since = Clock::now();
            c.parser.append(block_.data(), static_cast<std::size_t>(n));
            count_buffer(c);
            if (static_cast<std::size_t>(n) < block_.size()) break;
        }
        if (c.gone) return;
        parse(c);
        if (buffered_ > o.max_buffered_bytes && !c.busy && !c.last && c.out.empty() && c.counted) {  // GCOVR_EXCL_BR_LINE: timing decides
            refuse(c, 503, "the server is reading too many large requests at once");
            c.parser = http::Parser(limits());
            count_buffer(c);
        }
    }

    void write(Connection& c) {
        while (c.sent < c.out.size()) {
            const std::size_t n = std::min<std::size_t>(c.out.size() - c.sent, std::size_t(1) << 20);
            const auto w = ::send(c.socket.get(), c.out.data() + c.sent, static_cast<Length>(n), kSendFlags);
            if (w < 0) {
                const int e = last_error();
                if (interrupted(e)) continue;  // GCOVR_EXCL_BR_LINE: needs a signal
                if (!would_block(e)) c.gone = true;  // GCOVR_EXCL_BR_LINE: timing decides
                return;
            }
            c.sent += static_cast<std::size_t>(w);
            c.since = Clock::now();
        }
        c.out = {};
        c.sent = 0;
        if (c.last) {
            (void)::shutdown(c.socket.get(), kShutWrite);
            c.draining = true;
            if (c.eof) c.gone = true;  // GCOVR_EXCL_BR_LINE: timing decides
        } else {
            parse(c);  // the next request may be there already
        }
    }

    http::Parser::Limits limits() const { return {std::size_t(16) << 10, o.max_body_bytes}; }

    void accept_all() {
        while (all.size() < o.max_connections) {
            Socket s(::accept(listener.get(), nullptr, nullptr));
            if (!s) {  // none waits; or no more files can be open
                if (const int e = last_error(); !would_block(e) && !interrupted(e)) no_files_ = true;
                return;
            }
            if (!set_nonblocking(s.get())) continue;  // GCOVR_EXCL_BR_LINE: needs a failing system call
            prepare(s);
            all.emplace_back(std::move(s), limits());
        }
    }

    std::vector<char> block_ = std::vector<char>(std::size_t(64) << 10);
    Clock::time_point accept_after_{};
    bool no_files_ = false;  // a client could not be accepted

    std::list<Connection> all;
    std::vector<pollfd> fds;
    std::vector<Connection*> whose;
    std::vector<Done> finished;
    std::optional<Clock::time_point> give_up;  // when stopping: for answers that are not taken

    void loop() {
        while (true) {
            try {
                if (!turn()) return;
            } catch (const std::bad_alloc&) {  // GCOVR_EXCL_LINE: nothing is lost: the same again when there is some
                std::this_thread::sleep_for(std::chrono::milliseconds(10));  // GCOVR_EXCL_LINE: as above
            }
        }
    }

    /// Waits for something to happen, and does what there is to do. False once stopped.
    bool turn() {
        const bool ending = stopping;
        if (ending) {
            listener.reset();
            if (!give_up) give_up = Clock::now() + std::min<std::chrono::milliseconds>(o.request_timeout, std::chrono::seconds(10));
        }
        const auto now = Clock::now();
        auto next = now + std::chrono::hours(1);
        for (auto c = all.begin(); c != all.end();) {
            if (!c->busy && !c->gone) {
                const bool idle = c->out.empty() && !c->draining && c->parser.idle();
                const auto until = c->since + (c->draining ? std::min<std::chrono::milliseconds>(o.request_timeout, std::chrono::seconds(2)) : idle ? o.idle_timeout : o.request_timeout);
                if (now >= until) {
                    if (!idle && !c->draining && c->out.empty()) refuse(*c, 408, "the request did not arrive in time");  // GCOVR_EXCL_BR_LINE: timing decides
                    else c->gone = true;
                } else {
                    next = std::min(next, until);
                }
                if (ending && (c->out.empty() || now >= *give_up)) c->gone = true;  // GCOVR_EXCL_BR_LINE: timing decides
            }
            if (c->gone && !c->busy) {  // GCOVR_EXCL_BR_LINE: timing decides
                count_buffer(*c);
                c = all.erase(c);
            } else {
                ++c;
            }
        }
        if (ending) {
            if (all.empty()) return false;
            if (*give_up > now) next = std::min(next, *give_up);  // GCOVR_EXCL_BR_LINE: timing decides
        }

        fds.clear();
        whose.clear();
        fds.push_back({waker.get(), POLLIN, 0});
        if (listener && now < accept_after_) {  // GCOVR_EXCL_BR_LINE: needs a failing system call
            next = std::min(next, accept_after_);  // GCOVR_EXCL_BR_LINE: needs a failing system call
        } else if (listener) {
            // Full, or no file left for one more: the connection idle for longest makes room, if
            // it is idle indeed: one just answered, or whose next request is arriving, is not.
            // Without any, connections end after their next answer (which says so), and new ones wait
            // for that: busy clients take turns, and none loses a request.
            const bool no_files = std::exchange(no_files_, false);
            bool full = false;
            if (all.size() >= o.max_connections || no_files) {
                fds.push_back({listener.get(), POLLIN, 0});
                const bool waiting = poll_one(listener.get());
                fds.pop_back();
                auto oldest = all.end();
                for (auto c = all.begin(); waiting && c != all.end(); ++c)
                    if (!c->busy && c->out.empty() && (c->draining || c->parser.idle()) && (oldest == all.end() || c->since < oldest->since)) oldest = c;  // GCOVR_EXCL_BR_LINE: timing decides
                const bool rested = oldest != all.end() && (oldest->draining || no_files || (now - oldest->since >= std::chrono::seconds(1) && !poll_one(oldest->socket.get())));  // GCOVR_EXCL_BR_LINE: timing decides
                full = waiting && !rested;
                if (rested) all.erase(oldest);
                else if (no_files) accept_after_ = now + std::chrono::milliseconds(100);  // GCOVR_EXCL_LINE: others of this program have them all
                next = std::min(next, now + std::chrono::milliseconds(100));
            }
            crowded = full;
            if (all.size() < o.max_connections && now >= accept_after_) fds.push_back({listener.get(), POLLIN, 0});
        }
        const std::size_t first = fds.size();
        for (Connection& c : all) {
            // A busy one is not read: its client waits, however much it sends.
            const short events = static_cast<short>(c.busy ? 0 : !c.out.empty() ? POLLOUT : c.eof ? 0 : POLLIN);  // GCOVR_EXCL_BR_LINE: timing decides
            if (events == 0) continue;
            fds.push_back({c.socket.get(), events, 0});
            whose.push_back(&c);
        }
        const auto wait = std::chrono::duration_cast<std::chrono::milliseconds>(next - Clock::now()).count() + 1;
        const int n = poll_all(fds, static_cast<int>(std::clamp<long long>(wait, 0, 1000)));  // a second at most: see Waker::wake
        if (n < 0) {  // GCOVR_EXCL_BR_LINE: needs a failing system call
            if (interrupted(last_error())) return true;  // GCOVR_EXCL_BR_LINE: needs a signal
            throw std::bad_alloc();  // GCOVR_EXCL_LINE: what else can fail
        }
        if (fds[0].revents) waker.clear();
        for (std::size_t i = 0; i < whose.size(); ++i) {
            if (!fds[first + i].revents) continue;
            Connection& c = *whose[i];
            try {
                if (!c.out.empty()) write(c);
                else read(c);
            } catch (const std::exception&) {  // GCOVR_EXCL_LINE: out of memory
                c.gone = true;                 // GCOVR_EXCL_LINE: this one goes, the server stays
            }
        }
        {
            const std::lock_guard lock(queue_mutex);
            finished.reserve(done.size());
            for (Done& d : done) finished.push_back(std::move(d));
            done.clear();
        }
        for (Done& d : finished) {
            Connection& c = *d.connection;
            c.busy = false;
            c.answering = 0;
            c.since = Clock::now();
            count_buffer(c);
            if (d.out.empty()) {  // GCOVR_EXCL_BR_LINE: needs memory to run out
                c.gone = true;
                continue;
            }
            c.out = std::move(d.out);
            c.last = !d.keep;
            try {
                write(c);
            } catch (const std::exception&) {  // GCOVR_EXCL_LINE: as above
                c.gone = true;                 // GCOVR_EXCL_LINE: as above
            }
        }
        finished.clear();
        if (first == 2 && fds[1].revents) accept_all();
        return true;
    }

    static bool poll_one(Handle h) {
        std::vector<pollfd> one{{h, POLLIN, 0}};
        return poll_all(one, 0) > 0;
    }

    /// Call with run_mutex held.
    void begin() {
        if (ran) throw std::logic_error("Server: it has been started, or stopped, already");
        running = ran = true;
    }

    void run() {
        std::vector<std::thread> pool;
        const auto end = [&] {
            {
                const std::lock_guard lock(queue_mutex);
                closing = true;
            }
            queue_ready.notify_all();
            for (std::thread& t : pool) t.join();
            const std::lock_guard lock(run_mutex);
            running = false;
            run_ended.notify_all();
        };
        try {
            pool.reserve(workers);
            for (std::size_t i = 0; i < workers; ++i) pool.emplace_back([this] { work(); });
            // This thread answers too (requests it refuses): stop() from the log function returns at once.
            struct Answering {
                const Impl* before;
                ~Answering() { inside = before; }
            } const answering{std::exchange(inside, this)};
            loop();
        } catch (...) {
            end();  // GCOVR_EXCL_BR_LINE: cleanup of temporaries
            throw;
        }
        end();
    }

    void stop() {
        stopping = true;
        waker.wake();
        if (inside == this) return;
        std::unique_lock lock(run_mutex);
        run_ended.wait(lock, [&] { return !running; });
        ran = true;  // one stopped before it ran does not run
        std::thread t = std::exchange(own_thread, std::thread());
        lock.unlock();
        if (t.joinable()) t.join();
    }
};

Server::Server(ServerOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}
Server::~Server() { impl_->stop(); }
void Server::run() {
    {
        const std::lock_guard lock(impl_->run_mutex);
        impl_->begin();
    }
    impl_->run();
}
void Server::start() {
    Impl* i = impl_.get();
    const std::lock_guard lock(i->run_mutex);
    i->begin();
    try {
        i->own_thread = std::thread([i] {
            try {
                i->run();
            } catch (const std::exception&) {  // GCOVR_EXCL_LINE: no thread for the pool: stopped, as stop() finds
            }
        });
    } catch (...) {           // GCOVR_EXCL_LINE: no thread to be had
        i->running = false;   // GCOVR_EXCL_LINE: as above
        throw;                // GCOVR_EXCL_LINE: as above
    }
}
void Server::stop() { impl_->stop(); }
std::uint16_t Server::port() const { return impl_->port; }
std::string Server::url() const {
    const std::string port = ":" + std::to_string(impl_->port);
    if (impl_->address.v6) return "http://[" + impl_->o.host + "]" + port;  // GCOVR_EXCL_BR_LINE: needs IPv6
    return "http://" + impl_->o.host + port;
}
void Server::add(const std::string& name, std::shared_ptr<Collection> collection) {
    if (!collection) throw std::invalid_argument("Server::add: the collection is null");
    check_name(name);
    const std::lock_guard one(impl_->changing);
    impl_->publish(name, std::move(collection), false);
}
std::shared_ptr<Collection> Server::collection(const std::string& name) const {
    const auto e = impl_->find(name);
    if (!e) return nullptr;
    const std::shared_lock use(e->use);
    return e->c;
}
std::vector<std::string> Server::collections() const { return impl_->names(); }
std::shared_ptr<Metrics> Server::metrics() const { return impl_->metrics; }
std::string Server::openapi() { return http::openapi(HNSW_LITE_VERSION); }

}  // namespace vecdb
