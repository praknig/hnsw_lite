// hnsw-lite serve: the HTTP server (server.h) as a program of its own.

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "cli.h"
#include "server.h"

using namespace vecdb;

namespace cli {

namespace {
volatile std::sig_atomic_t stop_asked = 0;
extern "C" void ask_to_stop(int) { stop_asked = 1; }

std::string from_environment(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "";
}
}  // namespace

int cmd_serve(const std::vector<std::string>& args) {
    ServerOptions o;
    // Keys come from the environment: arguments are seen by everyone on the machine.
    o.api_key = from_environment("HNSW_LITE_API_KEY");
    o.read_only_api_key = from_environment("HNSW_LITE_READ_API_KEY");
    bool memory = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const auto next = [&]() -> const std::string& {
            if (i + 1 >= args.size()) throw Usage(a + " needs a value");
            return args[++i];
        };
        if (a == "--host") o.host = next();
        else if (a == "--port") {
            const std::size_t p = count_arg(a, next());
            if (p > 65535) throw Usage("--port: 0 to 65535");
            o.port = static_cast<std::uint16_t>(p);
        } else if (a == "--threads") o.threads = count_arg(a, next());
        else if (a == "--max-body-mb") o.max_body_bytes = count_arg(a, next()) << 20;
        else if (a == "--cors-origin") o.cors_origin = next();
        else if (a == "--read-only") o.read_only = true;
        else if (a == "--open-access") o.allow_open_access = true;
        else if (a == "--memory") memory = true;
        else if (a == "--log") o.log = [](const std::string& line) { std::printf("%s\n", line.c_str()), std::fflush(stdout); };
        else if (a.rfind("--", 0) == 0) throw Usage("unknown option for serve: " + a);
        else if (o.data_dir.empty()) o.data_dir = a;
        else throw Usage("serve takes one DATA_DIR");
    }
    if (o.data_dir.empty() != memory) throw Usage("serve needs a DATA_DIR to keep collections in, or --memory");
    std::unique_ptr<Server> server;
    try {
        server = std::make_unique<Server>(std::move(o));
    } catch (const std::invalid_argument& e) {
        throw Usage(e.what());
    }
    std::signal(SIGINT, ask_to_stop);
    std::signal(SIGTERM, ask_to_stop);
    server->start();
    std::fprintf(stderr, "hnsw-lite: %zu collections, listening on %s\n", server->collections().size(), server->url().c_str());
    while (!stop_asked) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::fprintf(stderr, "hnsw-lite: stopping\n");
    server->stop();
    return 0;
}

}  // namespace cli
