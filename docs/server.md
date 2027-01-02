# The HTTP server

An HTTP server for collections, for programs in any language or as a sidecar beside one: JSON in and out, durable, with metrics and a description of itself in OpenAPI. It is part of the library and of the `hnsw-lite` command, with no dependencies: one file to copy.

```bash
hnsw-lite serve ./data                       # http://127.0.0.1:8080, collections kept in ./data

curl -X PUT localhost:8080/collections/articles -d '{"dim": 3, "string_ids": true}'
curl -X PUT localhost:8080/collections/articles/documents/a1 \
     -d '{"vector": [0.1, 0.2, 0.3], "text": "wireless headphones", "metadata": {"lang": "en"}}'
curl localhost:8080/collections/articles/search \
     -d '{"vector": [0.1, 0.2, 0.3], "text": "headphones", "k": 5, "filter": {"lang": "en"}, "with_text": true}'
```

## Requests

| | |
|---|---|
| `GET /collections` | their names and sizes |
| `PUT /collections/{name}` | make one; the body has its [settings](c-api.md#settings) (none: text search only). 409 if it is there already, unless `?if_not_exists=true`: then it stays as it is |
| `GET /collections/{name}` | its settings and sizes |
| `DELETE /collections/{name}` | delete it, and its files |
| `PUT /collections/{name}/documents` | store [documents](c-api.md#documents): `{"documents": [...]}`, replacing those stored already |
| `POST /collections/{name}/documents` | the same, refused (400) if one is stored already; those before it are stored, and the error says how many |
| `GET /collections/{name}/documents` | a page of them: `?limit=100&after=…&with_vectors=false` (also `with_text`, `with_metadata`); `next` is the `after` of the next page |
| `GET`, `PUT`, `DELETE /collections/{name}/documents/{id}` | one document; the ID is not repeated in the body. A key with a slash or a space in it is escaped (`a%2Fb`). `DELETE` of one that is not there answers `{"removed": 0}`, not 404 |
| `PATCH /collections/{name}/documents/{id}` | change metadata: `{"lang": "de", "old": null}` |
| `POST /collections/{name}/{operation}` | every [collection operation](c-api.md#collection-operations): `search`, `search_groups`, `recommend`, `count`, `facets`, `remove` (by filter), `set_metadata`, `maintain`, `rebuild`, `checkpoint`, ... |
| `GET /metrics` | for Prometheus: requests, documents, and everything under [observability](observability.md) |
| `GET /health`, `GET /openapi.json` | whether it answers; what it answers. Neither needs a key |
| `GET /` | the name, the version, and where the description is |

- **Tenants**: `"tenant": "acme"` in a body, or `?tenant=acme` in requests for one document (`/documents/{id}`) and in `GET /collections/{name}/documents`.
- **Names** of collections are 1 to 64 of `a-z 0-9 _ -`, beginning with a letter or digit, except `con`, `nul` and the other device names of Windows.
- **Errors** have a status and say what was wrong: `{"error": {"status": 400, "message": "search: unknown member \"kk\""}}`. 400: the request; 401, 403: the key, a read-only server, or a page of another site; 404: no such thing; 405: another method is meant; 409: not in this state; 413: too large (64 MB unless set otherwise with `--max-body-mb`); 503: too much at once; 408, 421, 431, 501, 505: the request as HTTP; 500: the server failed. A collection made answers 201, a browser's preflight `OPTIONS` 204, everything else that works 200. `HEAD` works wherever `GET` does.
- **IDs** are 64-bit numbers. JavaScript rounds those above 2^53: use `string_ids` there.
- **`/metrics`** adds `hnsw_lite_http_requests_total` (by `method`, `route`, `status`), `hnsw_lite_http_request_seconds` (by `method`, `route`) and `hnsw_lite_documents` (by `index`). Refused requests count under the route they were for; under `other` are unknown paths, requests that could not be read, and pages of other sites.
- Clients can be generated from `/openapi.json` (OpenAPI 3.1).

## Who may use it

- It listens on this machine only (`127.0.0.1`) unless told otherwise (`--host 0.0.0.0`; `--port`, 8080 by default), and then refuses to start without a key (or `--open-access`, for a network where everyone may read and delete everything).
- **Keys** come from the environment: `HNSW_LITE_API_KEY`, and `HNSW_LITE_READ_API_KEY` for one that can only read (it needs the first as well). Requests carry them as `Authorization: Bearer KEY` or `X-API-Key: KEY`.
- `--read-only` refuses changes whoever asks.
- **Browsers**: pages of other sites are refused, unless `--cors-origin https://app.example` names theirs (`'*'`: any). Without a key, a server that listens on this machine only also answers just to `localhost` (or a name ending in `.localhost`) and IP addresses as its name (421 otherwise), so that no site can point a name of its own at it. With `--open-access` on another address, it answers to any name.
- It speaks plain HTTP. Across a network that is not yours, put a proxy with TLS before it.

## As it runs

Every collection is a [durable](user-guide.md) one, in a directory of its own under the data directory: what was answered with 200 or 201 survives the end of the process, and, 10 ms later (at once with `"durability": "synced"`), of the machine. SIGTERM and Ctrl-C finish the requests being answered, then close the files. One server uses a data directory at a time: a second one is refused. `--memory` keeps nothing.

Clients that are slow, idle or stuck cost a socket, not a thread: one thread reads and writes for all of them, and a pool (`--threads`, one per hardware thread unless given) answers complete requests. A request has 30 seconds to arrive, an idle connection 75 until it is closed; of more than 1024 connections, or more than the process may have open files, the longest idle makes room, once it has been idle for a second (at once when files run out). If all are busy, answers carry `Connection: close` and new clients wait for the places that frees: they take turns, and none loses a request. Reading a request takes up to about 20 times its size in memory, for one made to (many empty values), and far less for vectors.

`--log` prints a line of JSON per request: `time_ms`, `method`, `path`, `status` and `ms` (`method` and `path` are empty for one refused before it was read whole). In a container it must listen on `0.0.0.0`; the repository's image does so, with `--open-access`: without a key, anyone who reaches it may read and delete everything. Give it one (`docker run -e HNSW_LITE_API_KEY=...`) wherever others can reach it.

## Inside a program

```cpp
#include "server.h"

vecdb::ServerOptions o;
o.data_dir = "data";
o.api_key = key;
vecdb::Server server(o);          // opens the collections and listens
server.add("articles", articles); // a std::shared_ptr<Collection> of the program's own, too
server.start();                   // on threads of its own; or run(), which returns after stop()
```

A collection added this way is used by the program and over HTTP at once; it cannot be deleted over HTTP. `server.metrics()` is what `/metrics` reports: [observe](observability.md) with it to add to it. Building with `-DHNSW_LITE_BUILD_SERVER=OFF` leaves the server out of the library.

`ServerOptions` has what the command's options set, and the limits above:

| Option | Default | |
|---|---|---|
| `data_dir`, `host`, `port` | none, `"127.0.0.1"`, 8080 | no `data_dir`: in memory. Port 0 takes a free one: see `server.port()` and `server.url()` |
| `api_key`, `read_only_api_key` | none | the keys |
| `read_only`, `allow_open_access`, `cors_origin` | false, false, none | as `--read-only`, `--open-access` and `--cors-origin` |
| `threads` | 0 | that answer requests; 0: one per hardware thread |
| `max_connections` | 1024 | |
| `max_body_bytes`, `max_buffered_bytes` | 64 MiB, 512 MiB | of one request, and of all being read at once (beyond it, 503) |
| `request_timeout`, `idle_timeout` | 30 s, 75 s | |
| `log` | none | called with each line that `--log` prints |

The command has no option for `max_connections`; neither it nor [Python](python.md#metrics-and-the-server) has one for `max_buffered_bytes` and the timeouts, and Python has no `log`.
