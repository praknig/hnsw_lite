/**
 * @file server.h
 * @brief An HTTP server for collections: JSON in and out, an OpenAPI description of itself,
 *        Prometheus metrics. Runs inside a program, or as `hnsw-lite serve`. No dependencies.
 *
 *     ServerOptions o;
 *     o.data_dir = "/var/lib/vectors";  // collections made over HTTP live here
 *     o.api_key = std::getenv("API_KEY");
 *     Server server(o);                 // opens what is there, listens
 *     server.run();                     // until stop(), from another thread
 *
 * Its requests are described in docs/server.md and, by the server itself, at /openapi.json.
 *
 * Safe defaults: it listens on this machine only; it refuses to listen anywhere else without
 * a key; without one it answers neither web pages of other sites nor names that are not this
 * machine's. It speaks HTTP/1.1 without encryption: put a proxy with TLS before it to use it
 * across a network that is not yours.
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "collection.h"
#include "observe.h"

namespace vecdb {

struct ServerOptions {
    /// Where collections made over HTTP are kept: made if missing, used by one server at a
    /// time. Empty: they are held in memory, and gone when the server is.
    std::string data_dir;
    /// The address to listen on: an IPv4 or IPv6 address, or "localhost".
    std::string host = "127.0.0.1";
    std::uint16_t port = 8080;  ///< 0: any free one (see Server::port())
    /// If set, needed in every request but /health and /openapi.json, as
    /// "Authorization: Bearer KEY" or "X-API-Key: KEY".
    std::string api_key;
    /// If set, a second key, which can only read. Needs api_key too.
    std::string read_only_api_key;
    /// Changes are refused, whoever asks.
    bool read_only = false;
    /// Listen on an address others can reach although there is no key. Whoever reaches it
    /// can then read and delete everything.
    bool allow_open_access = false;
    /// The one site whose pages may use the server from a browser ("https://app.example"),
    /// or "*" for any. Empty: none.
    std::string cors_origin;

    std::size_t threads = 0;                        ///< that answer requests; 0: one per hardware thread
    std::size_t max_connections = 1024;             ///< beyond them the longest idle one is closed, or a new one waits
    std::size_t max_body_bytes = std::size_t(64) << 20;    ///< of a request
    std::size_t max_buffered_bytes = std::size_t(512) << 20;  ///< of all requests being read: beyond them, 503
    std::chrono::milliseconds request_timeout{30000};  ///< for a request to arrive, or an answer to be taken
    std::chrono::milliseconds idle_timeout{75000};     ///< of a connection between requests

    /// Called with a line of JSON for each request answered (time, method, path, status,
    /// milliseconds), from several threads, one at a time. What it throws is ignored.
    std::function<void(const std::string&)> log;
};

class Server {
public:
    /// Opens the collections in data_dir and listens: connections wait until run() or
    /// start(). Throws std::invalid_argument for impossible or unsafe options,
    /// std::runtime_error if the address cannot be used, and what Collection::open throws.
    explicit Server(ServerOptions options);
    /// stop(), then closes the collections.
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    /// Answers requests until stop() is called.
    void run();
    /// The same on a thread of its own.
    void start();
    /// Accepts nothing more, lets the requests being answered finish, and returns when they
    /// have (called from inside one: returns at once). May be called at any time, from any
    /// thread, more than once. A stopped server does not start again.
    void stop();

    std::uint16_t port() const;
    /// "http://127.0.0.1:8080"
    std::string url() const;

    /// Serves a collection of the program's own, which stays usable beside it. It cannot be
    /// deleted over HTTP. Throws std::invalid_argument for a name that is taken or not
    /// possible (1 to 64 of a-z 0-9 _ -, beginning with a letter or digit), or null.
    void add(const std::string& name, std::shared_ptr<Collection> collection);
    /// One of the collections, or null. Do not keep it: while it is held, its files stay in use.
    std::shared_ptr<Collection> collection(const std::string& name) const;
    std::vector<std::string> collections() const;

    /// What /metrics reports. Observe collections of your own with it to have them there too.
    std::shared_ptr<Metrics> metrics() const;
    /// What /openapi.json reports.
    static std::string openapi();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vecdb
