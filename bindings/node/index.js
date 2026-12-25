// Vector search with hnsw-lite (https://github.com/praknig/hnsw_lite). The types, with what
// everything means, are in index.d.ts; the forms of filters, documents and options in
// docs/c-api.md.
'use strict';
const native = require('./build/out/hnsw_lite.node');

const METRICS = { cosine: 0, l2: 1, ip: 2, l1: 3, hamming: 4 };
const KINDS = { hnsw: 0, flat: 1 };

// ---------------------------------------------------------------- JSON
// IDs are 64-bit integers. Those a number can hold exactly are numbers here, others BigInts.

function write(value, what) {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== 'object') throw invalid(`${what} must be an object`);
  return JSON.stringify(value, function (key, v) {
    const original = this[key]; // (a Date is already a string in v)
    if (original instanceof Date) return key === 'expires_at' || key === 'origin' ? original.getTime() : { $date: original.toISOString() };
    if (typeof v === 'bigint') return JSON.rawJSON(v.toString());
    if (typeof v === 'number' && !Number.isFinite(v)) throw invalid(`${what}: ${key} is not a finite number`);
    if (ArrayBuffer.isView(v)) return Array.from(v);
    if (v instanceof Set) return [...v];
    return v;
  });
}

function read(text) {
  if (!/\d{16}/.test(text)) return JSON.parse(text);
  return JSON.parse(text, (key, v, { source }) => (typeof v === 'number' && !Number.isSafeInteger(v) && /^-?\d+$/.test(source) ? BigInt(source) : v));
}

function invalid(message) {
  const e = new TypeError(message);
  e.code = 'ERR_HNSW_LITE_INVALID_ARGUMENT';
  return e;
}

const plain = (id) => (id <= Number.MAX_SAFE_INTEGER ? Number(id) : id);

function float32(v, what) {
  if (v instanceof Float32Array) return v;
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    const out = Float32Array.from(v, (x) => (typeof x === 'number' ? x : NaN));
    if (out.every(Number.isFinite)) return out;
  }
  throw invalid(`${what} must be a Float32Array or an array of finite numbers`);
}

function choose(value, from, what) {
  if (!Object.hasOwn(from, value)) throw invalid(`${what}: ${JSON.stringify(value)} is not one of ${Object.keys(from).join(', ')}`);
  return from[value];
}

/** Splits what an Index is made of from its settings. */
function split(options) {
  if (typeof options !== 'object' || options === null) throw invalid('options must be an object');
  const { dim, metric = 'cosine', kind = 'hnsw', ...rest } = options;
  if (!Number.isSafeInteger(dim) || dim < 1) throw invalid('dim must be an integer of 1 or more');
  return [choose(kind, KINDS, 'kind'), dim, choose(metric, METRICS, 'metric'), write(rest, 'options')];
}

const PRIVATE = Symbol('handle');

// ---------------------------------------------------------------- Index

class Index {
  #x;
  #dim;
  constructor(options, handle) {
    this.#x = options === PRIVATE ? handle : native.create(...split(options));
    this.#dim = native.dim(this.#x);
  }
  static async open(path, options) {
    return new Index(PRIVATE, await native.open(path, ...split(options), true));
  }
  static async load(path, { mapped = false } = {}) {
    return new Index(PRIVATE, await native.load(path, !!mapped, true));
  }
  get dim() {
    return this.#dim;
  }
  get size() {
    return native.size(this.#x);
  }
  add(id, vector, metadata) {
    native.add(this.#x, id, float32(vector, 'vector'), write(metadata, 'metadata'), false, false);
  }
  upsert(id, vector, metadata) {
    native.add(this.#x, id, float32(vector, 'vector'), write(metadata, 'metadata'), true, false);
  }
  async addBatch(ids, vectors, { metadata, threads = 0 } = {}) {
    const list = ids instanceof BigUint64Array ? ids : BigUint64Array.from(ids, (id) => {
      if (typeof id === 'bigint' ? id < 0n || id > 0xffffffffffffffffn : !Number.isSafeInteger(id) || id < 0) throw invalid('ids must be integers of 0 to 2^64 - 1');
      return BigInt(id);
    });
    const flat = Array.isArray(vectors) && (Array.isArray(vectors[0]) || ArrayBuffer.isView(vectors[0])) ? this.#rows(vectors) : float32(vectors, 'vectors');
    await native.addBatch(this.#x, list, flat, write(metadata, 'metadata'), threads, true);
  }
  #rows(vectors) {
    const out = new Float32Array(vectors.length * this.#dim);
    vectors.forEach((v, i) => {
      if (v.length !== this.#dim) throw invalid(`vectors[${i}] has ${v.length} values, not ${this.#dim}`);
      out.set(float32(v, `vectors[${i}]`), i * this.#dim);
    });
    return out;
  }
  remove(id) {
    return native.remove(this.#x, id, false);
  }
  has(id) {
    return native.contains(this.#x, id, false);
  }
  getVector(id) {
    return native.getVector(this.#x, id, false);
  }
  getMetadata(id) {
    const text = native.getMetadata(this.#x, id, false);
    return text === undefined ? undefined : read(text);
  }
  setMetadata(id, metadata) {
    return native.setMetadata(this.#x, id, write(metadata, 'metadata') ?? '{}', false);
  }
  async search(query, { k = 10, ef = 0, ...options } = {}) {
    return hits(await native.search(this.#x, float32(query, 'query'), k, ef, write(options, 'options'), 0, false, true));
  }
  searchSync(query, { k = 10, ef = 0, ...options } = {}) {
    return hits(native.search(this.#x, float32(query, 'query'), k, ef, write(options, 'options'), 0, false, false));
  }
  async searchBatch(queries, { k = 10, ef = 0, threads = 0, ...options } = {}) {
    const flat = Array.isArray(queries) && (Array.isArray(queries[0]) || ArrayBuffer.isView(queries[0])) ? this.#rows(queries) : float32(queries, 'queries');
    const [ids, distances, counts] = await native.search(this.#x, flat, k, ef, write(options, 'options'), threads, true, true);
    const most = counts.length === 0 ? 0 : ids.length / counts.length;
    return Array.from(counts, (n, q) => hits([ids.subarray(q * most, q * most + n), distances.subarray(q * most, q * most + n)]));
  }
  async call(operation, args) {
    return read(await native.call(this.#x, operation, write(args, 'arguments'), true));
  }
  async save(path) {
    await native.save(this.#x, path, false, true);
  }
  async saveMapped(path) {
    await native.save(this.#x, path, true, true);
  }
  async checkpoint() {
    return (await this.call('checkpoint')).lsn;
  }
  observe(name, { recallEvery = 0 } = {}) {
    native.observe(this.#x, name, recallEvery, false);
  }
  async close() {
    await native.close(this.#x, true);
  }
}

function hits([ids, distances]) {
  return Array.from(ids, (id, i) => ({ id: plain(id), distance: distances[i] }));
}

// ---------------------------------------------------------------- Collection

/** What a collection and one tenant's part of it have in common. */
class Documents {
  async add(documents) {
    return this.call('add', { documents: [documents].flat() });
  }
  async upsert(documents) {
    return this.call('upsert', { documents: [documents].flat() });
  }
  async get(id, options) {
    if (Array.isArray(id)) return (await this.call('get', { ids: id, ...options })).documents;
    return (await this.call('get', { id, ...options })).documents[0] ?? undefined;
  }
  async remove(ids) {
    return (await this.call('remove', { ids: [ids].flat() })).removed;
  }
  async removeWhere(filter) {
    return (await this.call('remove', { filter })).removed;
  }
  async setMetadata(ids, metadata) {
    return (await this.call('set_metadata', { ids: [ids].flat(), metadata })).changed;
  }
  async setMetadataWhere(filter, metadata) {
    return (await this.call('set_metadata', { filter, metadata })).changed;
  }
  async count(filter) {
    return (await this.call('count', { filter })).count;
  }
  async search(query) {
    return (await this.call('search', query)).hits;
  }
  async searchGroups(query) {
    return (await this.call('search_groups', query)).groups;
  }
  async recommend(query) {
    return (await this.call('recommend', query)).hits;
  }
  async facets(fields, options) {
    return this.call('facets', { fields: [fields].flat(), ...options });
  }
  /** Every document that matches, by ascending ID, read a page at a time. */
  async *scan({ limit = 1000, ...options } = {}) {
    for (let after; ; ) {
      const page = await this.call('scan', { limit, after, ...options });
      yield* page.documents;
      if (page.next === null) return;
      after = page.next;
    }
  }
}

class Collection extends Documents {
  #x;
  constructor(options, handle) {
    super();
    this.#x = options === PRIVATE ? handle : native.openCollection(undefined, write(options, 'options'), false);
  }
  static async open(path, options) {
    if (typeof path !== 'string') throw invalid('path must be a string');
    return new Collection(PRIVATE, await native.openCollection(path, write(options, 'options'), true));
  }
  static async load(path) {
    return new Collection(PRIVATE, await native.loadCollection(path, true));
  }
  get size() {
    return native.collectionSize(this.#x);
  }
  async call(operation, args) {
    return read(await native.collectionCall(this.#x, operation, write(args, 'arguments'), true));
  }
  callSync(operation, args) {
    return read(native.collectionCall(this.#x, operation, write(args, 'arguments'), false));
  }
  tenant(name) {
    if (typeof name !== 'string' || name === '') throw invalid('a tenant is named by a string');
    return new Tenant(this, name);
  }
  async tenants() {
    return (await this.call('tenants')).tenants;
  }
  async save(path) {
    await native.saveCollection(this.#x, path, true);
  }
  async checkpoint() {
    return (await this.call('checkpoint')).lsn;
  }
  observe(name, { recallEvery = 0 } = {}) {
    native.collectionObserve(this.#x, name, recallEvery, false);
  }
  async close() {
    await native.closeCollection(this.#x, true);
  }
}

class Tenant extends Documents {
  #collection;
  #name;
  constructor(collection, name) {
    super();
    this.#collection = collection;
    this.#name = name;
  }
  get name() {
    return this.#name;
  }
  async call(operation, args) {
    return this.#collection.call(operation, { ...args, tenant: this.#name });
  }
  async clear() {
    return (await this.call('clear_tenant')).removed;
  }
}

module.exports = { Index, Collection, metrics: () => native.metrics(false), version: native.version(false) };
