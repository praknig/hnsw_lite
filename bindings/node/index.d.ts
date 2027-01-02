/** Vector search with hnsw-lite: https://github.com/praknig/hnsw_lite, guide: docs/c-api.md. */

/** 0 to 2^64 - 1. Those above Number.MAX_SAFE_INTEGER are BigInts, given and returned. */
export type Id = number | bigint;
export type Vector = Float32Array | readonly number[];
export type Metric = 'cosine' | 'l2' | 'ip' | 'l1' | 'hamming';
export type MetadataValue = number | bigint | boolean | string | readonly string[] | Date | null;
export type Metadata = Record<string, MetadataValue>;
/** `{lang: 'en', year: {$gte: 2020}, $or: [...]}`; a Date is a date. */
export type Filter = Record<string, unknown>;

export interface Quantization {
  codec?: 'none' | 'sq8' | 'float16' | 'bfloat16' | 'binary' | 'rabitq' | 'rabitq2' | 'rabitq4' | 'pq' | 'pq4';
  rerank?: boolean;
  rerank_factor?: number;
  train_after?: number;
  truncate_to?: number;
  keep_full_vectors?: boolean;
  pq_subspaces?: number;
  originals?: 'exact' | 'float16' | 'none';
}
export interface HnswOptions {
  M?: number;
  ef_construction?: number;
  seed?: number;
  repair_on_remove?: boolean;
  colocate_links?: boolean;
  quantization?: Quantization;
}
export interface Schema {
  strict?: boolean;
  fields?: Record<string, 'int' | 'float' | 'bool' | 'keyword' | 'tags'>;
}
export type Durability = 'buffered' | 'grouped' | 'synced' | { mode?: 'buffered' | 'grouped' | 'synced'; group_interval_ms?: number; keep_snapshots?: number };

export interface IndexOptions extends HnswOptions {
  dim: number;
  /** Default 'cosine'. */
  metric?: Metric;
  /** 'hnsw' (default): approximate, fast at any size. 'flat': exact, or an inverted file with `ivf`. */
  kind?: 'hnsw' | 'flat';
  ivf?: { lists?: number; probes?: number; train_after?: number };
  schema?: Schema;
  /** Of Index.open(). */
  durability?: Durability;
}
export interface SearchOptions {
  /** Default 10. */
  k?: number;
  /** Beam width: wider finds more, and takes longer. */
  ef?: number;
  filter?: Filter;
  /** 0 to 1: chooses `ef` itself. */
  target_recall?: number;
  strategy?: 'auto' | 'exact' | 'graph' | 'acorn';
  probes?: number;
  /** The best results so far when it runs out. */
  timeout_ms?: number;
}
export interface Modifiers {
  decay?: unknown;
  multiply?: unknown;
  boost?: unknown;
  pool?: number;
}
export interface Hit {
  id: Id;
  /** From the query: smaller is nearer. */
  distance: number;
}

/**
 * Vectors with IDs and metadata. Functions that return promises work off the main thread.
 * Errors have a `code`: ERR_HNSW_LITE_INVALID_ARGUMENT, _NOT_POSSIBLE, _BAD_FILE, _FAILED
 * or _OUT_OF_MEMORY.
 */
export class Index {
  /** An empty one in memory. */
  constructor(options: IndexOptions);
  /** A durable one in a directory: created, or recovered. */
  static open(path: string, options: IndexOptions): Promise<Index>;
  /** From a file of save(), or, mapped, one of saveMapped() used in place, read-only. */
  static load(path: string, options?: { mapped?: boolean }): Promise<Index>;
  readonly dim: number;
  readonly size: number;
  add(id: Id, vector: Vector, metadata?: Metadata): void;
  /** Adds or replaces; without metadata, keeps what it has. */
  upsert(id: Id, vector: Vector, metadata?: Metadata): void;
  /** All of them or, if anything is wrong, none. Do not change the arrays until it is done. */
  addBatch(ids: BigUint64Array | readonly Id[], vectors: Vector | readonly Vector[], options?: { metadata?: readonly (Metadata | null)[]; threads?: number }): Promise<void>;
  /** False if there was none. */
  remove(id: Id): boolean;
  has(id: Id): boolean;
  getVector(id: Id): Float32Array | undefined;
  getMetadata(id: Id): Record<string, any> | undefined;
  /** Changes the fields given (null removes one); false if there is no such vector. */
  setMetadata(id: Id, metadata: Metadata): boolean;
  search(query: Vector, options?: SearchOptions & { diversity?: number; modifiers?: Modifiers }): Promise<Hit[]>;
  searchSync(query: Vector, options?: SearchOptions & { diversity?: number; modifiers?: Modifiers }): Hit[];
  /** The results of each query, on several threads. */
  searchBatch(queries: Vector | readonly Vector[], options?: SearchOptions & { threads?: number }): Promise<Hit[][]>;
  /** Everything else: 'info', 'remove_where', 'compact', 'health', ... */
  call(operation: string, args?: Record<string, unknown>): Promise<any>;
  save(path: string): Promise<void>;
  saveMapped(path: string): Promise<void>;
  checkpoint(): Promise<Id>;
  /** Counts what it does under `name` from now on, for metrics(); null: stops. */
  observe(name: string | null, options?: { recallEvery?: number }): void;
  /** Frees it, once the calls running are done. Later ones throw. */
  close(): Promise<void>;
}

export interface Sparse {
  indices: readonly number[] | Uint32Array;
  values: Vector;
}
/** A document's name: a string with `string_ids`, an Id without. */
export type Key = Id | string;
export interface Document {
  id: Key;
  vector?: Vector;
  text?: string;
  sparse?: Sparse;
  vectors?: Record<string, Vector | readonly Vector[] | null>;
  metadata?: Metadata;
  /** Needs the setting `ttl`. */
  expires_at?: Date | string | number;
}
export interface StoredDocument {
  id: Id;
  key?: string;
  vector?: number[];
  text?: string;
  sparse?: { indices: number[]; values: number[] };
  vectors?: Record<string, number[] | number[][]>;
  metadata?: Record<string, any>;
  expires_at?: number;
}
export interface CollectionOptions {
  /** Values per vector; 0 (default): no vectors. */
  dim?: number;
  metric?: Metric;
  preset?: 'balanced' | 'high_recall' | 'low_memory';
  expected_size?: number;
  hnsw?: HnswOptions;
  ef?: number;
  text?: boolean;
  sparse?: boolean;
  store_text?: boolean;
  bm25?: { k1?: number; b?: number; avg_doc_length?: number; unicode?: boolean; stop_words?: boolean; stem?: boolean };
  vectors?: { name: string; dim: number; metric?: Metric; multi?: boolean; hnsw?: HnswOptions }[];
  string_ids?: boolean;
  tenant_field?: string;
  ttl?: { enabled?: boolean; default_ms?: number };
  schema?: Schema;
  durability?: Durability;
  maintenance?: 'background' | 'manual';
}
export interface QueryOptions {
  k?: number;
  filter?: Filter;
  ef?: number;
  target_recall?: number;
  timeout_ms?: number;
  with_metadata?: boolean;
  with_text?: boolean;
  tenant?: string;
  all_tenants?: boolean;
}
export interface Query extends QueryOptions {
  vector?: Vector;
  text?: string;
  sparse?: Sparse;
  vectors?: Record<string, Vector | readonly Vector[]>;
  fusion?: 'rrf' | 'weighted';
  rrf_k?: number;
  vector_weight?: number;
  text_weight?: number;
  sparse_weight?: number;
  vector_weights?: Record<string, number>;
  candidates?: number;
  modifiers?: Modifiers;
  diversity?: number;
}
export interface DocumentHit {
  id: Id;
  key?: string;
  /** Larger is better. */
  score: number;
  base_score?: number;
  vector_rank?: number;
  vector_distance?: number;
  text_rank?: number;
  text_score?: number;
  sparse_rank?: number;
  sparse_score?: number;
  vectors?: Record<string, { rank: number; distance: number }>;
  metadata?: Record<string, any>;
  text?: string;
}
export interface Facet {
  total: number;
  missing: number;
  values?: { value: any; count: number }[];
  other?: number;
  buckets?: { from: number | null; to: number | null; count: number }[];
  distinct?: number;
}

interface Documents {
  /** Refuses IDs already stored. If one of several is refused, those before it are stored. */
  add(documents: Document | readonly Document[]): Promise<{ added: number }>;
  upsert(documents: Document | readonly Document[]): Promise<{ added: number; replaced: number }>;
  get(id: Key, options?: { with_vectors?: boolean }): Promise<StoredDocument | undefined>;
  get(ids: readonly Key[], options?: { with_vectors?: boolean }): Promise<(StoredDocument | null)[]>;
  /** How many there were. */
  remove(ids: Key | readonly Key[]): Promise<number>;
  /** `{}`: all of them. */
  removeWhere(filter: Filter): Promise<number>;
  setMetadata(ids: Key | readonly Key[], metadata: Metadata): Promise<number>;
  setMetadataWhere(filter: Filter, metadata: Metadata): Promise<number>;
  count(filter?: Filter): Promise<number>;
  search(query: Query): Promise<DocumentHit[]>;
  searchGroups(query: Omit<Query, 'k'> & { group_by: string; groups?: number; per_group?: number; max_candidates?: number }): Promise<{ value: any; hits: DocumentHit[] }[]>;
  recommend(query: QueryOptions & { positive: readonly Key[]; negative?: readonly Key[] }): Promise<DocumentHit[]>;
  facets(fields: string | readonly (string | { field: string; limit?: number; ranges?: number[]; distinct?: boolean })[], options?: { filter?: Filter; ids?: readonly Key[] }): Promise<Record<string, Facet>>;
  /** Every document that matches, by ascending ID, read a page (`limit`) at a time. */
  scan(options?: { filter?: Filter; limit?: number; with_vectors?: boolean; with_text?: boolean; with_metadata?: boolean }): AsyncIterable<StoredDocument>;
  /** Everything else, by name. */
  call(operation: string, args?: Record<string, unknown>): Promise<any>;
}

/** Documents: vectors, text and metadata, searched together. */
export class Collection {
  /** An empty one in memory. */
  constructor(options?: CollectionOptions);
  /** A durable one in a directory: created, or recovered. */
  static open(path: string, options?: CollectionOptions): Promise<Collection>;
  static load(path: string): Promise<Collection>;
  readonly size: number;
  callSync(operation: string, args?: Record<string, unknown>): any;
  /** One tenant's part of a collection with a `tenant_field`: sees and changes nothing else. */
  tenant(name: string): Tenant;
  tenants(): Promise<{ name: string; documents: number }[]>;
  save(path: string): Promise<void>;
  checkpoint(): Promise<Id>;
  /** As Index.observe(), but recall is not measured on collections: `recallEvery` has no effect. */
  observe(name: string | null, options?: { recallEvery?: number }): void;
  close(): Promise<void>;
}
export interface Collection extends Documents {}

export interface Tenant extends Documents {
  readonly name: string;
  /** Removes all of its documents. */
  clear(): Promise<number>;
}

/** What everything observed in this process has counted, in Prometheus' text format. */
export function metrics(): string;
export const version: string;
