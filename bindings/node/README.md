# hnsw-lite for Node.js

Vector search with [hnsw-lite](../../README.md): HNSW and exact indexes with metadata
filters, and collections of documents with text search, hybrid ranking and durability. A
native addon (N-API) with no other packages; TypeScript types included.

It is built from the repository, on Linux or macOS, with CMake 3.20 and a C++20 compiler, for
Node.js 22 or later:

```bash
cd bindings/node && npm install     # or: node build.js
```

It needs `node_api.h`, which some distributions have in a package of its own (`libnode-dev`);
`NODE_INCLUDE_DIR` names its directory if it is not found, and `HNSW_LITE_SOURCE_DIR` other
sources than the repository's.

```js
const { Index, Collection } = require('hnsw-lite');

const index = new Index({ dim: 768, metric: 'cosine', M: 24 });
index.add(42, vector, { lang: 'en' });
const hits = await index.search(query, { k: 10, filter: { lang: 'en' } });   // [{ id, distance }]

const docs = await Collection.open('/data/docs', { dim: 768 });
await docs.upsert([{ id: 7, vector, text: 'wireless headphones', metadata: { price: 49.5, seen: new Date() } }]);
const found = await docs.search({ vector: query, text: 'headphones', filter: { price: { $lt: 100 } }, with_text: true });
```

- What returns a promise runs on Node's thread pool (`UV_THREADPOOL_SIZE`, 4 by default) and
  does not block the event loop. `searchBatch` and `addBatch` use threads of their own as well.
- Vectors are `Float32Array`s or arrays of numbers. IDs are numbers, or BigInts above
  `Number.MAX_SAFE_INTEGER`; large integers in metadata likewise. A `Date` is
  stored as a date, and comes back as milliseconds since 1970.
- Options, filters and documents have the forms of [the guide](../../docs/c-api.md);
  `index.d.ts` lists them all.
- Errors have a `code`, such as `ERR_HNSW_LITE_BAD_FILE`.
- `npm test` runs the tests.
