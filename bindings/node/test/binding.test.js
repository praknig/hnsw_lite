'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Index, Collection, metrics, version } = require('..');

const temporary = (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hnsw-lite-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return (name) => path.join(dir, name);
};
/** Points on a line: vector i is (i, 1, 1, 1). */
const line = (n) => [Array.from({ length: n }, (_, i) => i), Float32Array.from({ length: 4 * n }, (_, i) => (i % 4 ? 1 : i / 4))];
const code = (name) => ({ code: `ERR_HNSW_LITE_${name}` });
const ids = (hits) => hits.map((h) => h.id);

test('version', () => assert.equal(version, require('../package.json').version));

for (const kind of ['hnsw', 'flat']) {
  test(`an index: ${kind}`, async () => {
    const [list, vectors] = line(300);
    const x = new Index({ dim: 4, metric: 'l2', kind });
    await x.addBatch(list, vectors, { metadata: list.map((i) => (i === 5 ? null : { even: i % 2 === 0 })), threads: 2 });
    assert.equal(x.size, 300);
    assert.equal(x.dim, 4);
    const q = [41.2, 1, 1, 1];
    assert.deepEqual(ids(await x.search(q, { k: 3, ef: 100 })), [41, 42, 40]);
    assert.deepEqual(ids(x.searchSync(Float32Array.from(q), { k: 2, filter: { even: true } })), [42, 40]);
    assert.equal((await x.search(q)).length, 10);
    assert.deepEqual(await x.search(q, { k: 0 }), []);
    assert.equal((await x.search(q, { k: 1e9, strategy: 'exact' })).length, 300);
    const batch = await x.searchBatch(vectors.subarray(0, 40), { k: 2, threads: 2 });
    assert.equal(batch.length, 10);
    batch.forEach((hits, i) => assert.deepEqual([hits.length, hits[0]], [2, { id: i, distance: 0 }]));
    assert.deepEqual((await x.searchBatch([q, [7, 1, 1, 1]], { k: 1 })).map(ids), [[41], [7]]);
    assert.deepEqual(await x.searchBatch([], { k: 1 }), []);
    // A filter that leaves fewer than k.
    assert.deepEqual((await x.searchBatch([q, q], { k: 500, filter: { even: true } })).map((h) => h.length), [150, 150]);

    // IDs beyond what a number can hold.
    const big = 2n ** 64n - 1n;
    x.add(big, [0.5, 0.5, 0.5, 0.5], { name: 'café', large: 2n ** 62n + 1n, when: new Date('2024-05-17'), tags: ['a', 'b'] });
    assert.deepEqual(x.getMetadata(big), { large: 2n ** 62n + 1n, name: 'café', tags: ['a', 'b'], when: Date.parse('2024-05-17') });
    assert.deepEqual(ids(await x.search([0.5, 0.5, 0.5, 0.5], { k: 1 })), [big]);
    assert.equal(await x.call('count_where', { filter: { when: { $gte: new Date('2024-05-17') } } }).then((r) => r.count), 1);
    assert.deepEqual(x.getVector(big), new Float32Array(4).fill(0.5));
    assert.equal(x.has(big), true);
    assert.equal(x.has(2 ** 40), false);
    assert.equal(x.getVector(2 ** 40), undefined);
    assert.equal(x.getMetadata(2 ** 40), undefined);
    assert.equal(x.setMetadata(big, { name: null, large: undefined, when: null }), true);
    assert.equal(x.setMetadata(2 ** 40, {}), false);
    x.upsert(big, [1, 1, 1, 1]);
    assert.deepEqual(x.getMetadata(big), { large: 2n ** 62n + 1n, tags: ['a', 'b'] });
    x.upsert(big, [1, 1, 1, 1], {});
    assert.deepEqual(x.getMetadata(big), {});
    assert.equal(x.remove(big), true);
    assert.equal(x.remove(big), false);
    const info = await x.call('info');
    assert.deepEqual([info.vectors, info.kind], [300, kind]);
    await x.close();
  });
}

test('whatever goes wrong', async (t) => {
  const at = temporary(t);
  const x = new Index({ dim: 4, M: 8 });
  const v = [1, 2, 3, 4];
  x.add(1, v);
  assert.throws(() => x.add(1, v), code('INVALID_ARGUMENT'));
  for (const bad of [[1, 2, 3], [], [1, 2, 3, NaN], [1, 2, 3, '4'], 'x', null, undefined, new Float32Array(3)]) assert.throws(() => x.add(2, bad), code('INVALID_ARGUMENT'));
  for (const bad of [-1, 1.5, NaN, Infinity, 2 ** 53, -1n, 2n ** 64n, '1', null, undefined, {}]) {
    assert.throws(() => x.add(bad, v), code('INVALID_ARGUMENT'));
    assert.throws(() => x.has(bad), code('INVALID_ARGUMENT'));
    await assert.rejects(x.addBatch([bad], v), code('INVALID_ARGUMENT'));
  }
  assert.throws(() => x.add(2, v, { a: {} }), code('INVALID_ARGUMENT'));
  assert.throws(() => x.add(2, v, { a: NaN }), code('INVALID_ARGUMENT'));
  assert.throws(() => x.add(2, v, 'text'), code('INVALID_ARGUMENT'));
  await assert.rejects(x.addBatch([5, 6], new Float32Array(7)), code('INVALID_ARGUMENT'));
  await assert.rejects(x.addBatch([5, 6], [v, [1]]), code('INVALID_ARGUMENT'));
  await assert.rejects(x.addBatch([5, 5], [v, v]), code('INVALID_ARGUMENT'));
  await assert.rejects(x.search([1]), code('INVALID_ARGUMENT'));
  await assert.rejects(x.searchBatch([1, 2, 3]), code('INVALID_ARGUMENT'));
  await assert.rejects(x.search(v, { k: -1 }), code('INVALID_ARGUMENT'));
  await assert.rejects(x.search(v, { filter: { a: { $near: 1 } } }), /\$near/);
  await assert.rejects(x.search(v, { fliter: {} }), /fliter/);
  assert.throws(() => x.searchSync(v, { fliter: {} }), /fliter/);
  await assert.rejects(x.call('nonsense'), /nonsense/);
  await assert.rejects(x.call('info\0'), code('INVALID_ARGUMENT'));
  await assert.rejects(x.checkpoint(), code('NOT_POSSIBLE'));
  for (const bad of [undefined, {}, { dim: 0 }, { dim: -4 }, { dim: '4' }, { dim: 4, metric: 'L2' }, { dim: 4, kind: 'tree' }, { dim: 4, metric: 'toString' }, { dim: 4, m: 8 }]) assert.throws(() => new Index(bad), code('INVALID_ARGUMENT'));
  fs.writeFileSync(at('junk'), Buffer.alloc(100));
  await assert.rejects(Index.load(at('junk')), code('BAD_FILE'));
  await assert.rejects(Index.load(at('none')), code('FAILED'));
  await assert.rejects(Collection.load(at('junk')), code('BAD_FILE'));
  await assert.rejects(Collection.open(undefined), code('INVALID_ARGUMENT'));
  assert.throws(() => new Collection({ dimension: 3 }), code('INVALID_ARGUMENT'));
  assert.equal(x.size, 1);
  await x.close();
  assert.throws(() => x.size, code('INVALID_ARGUMENT'));
  await assert.rejects(x.search(v), /closed/);
  await assert.rejects(x.close(), /closed/);
  assert.throws(() => Object.getOwnPropertyDescriptor(Index.prototype, 'size').get.call({}), TypeError);
});

test('files and directories', async (t) => {
  const at = temporary(t);
  const [list, vectors] = line(50);
  const options = { dim: 4, metric: 'l2', durability: 'synced' };
  const x = await Index.open(at('h'), options);
  await x.addBatch(BigUint64Array.from(list, BigInt), vectors);
  await assert.rejects(Index.open(at('h'), options), code('FAILED')); // in use
  assert.ok((await x.checkpoint()) > 0);
  await x.save(at('plain'));
  await x.saveMapped(at('mapped'));
  await x.close();
  const mapped = await Index.load(at('mapped'), { mapped: true });
  for (const y of [await Index.open(at('h'), options), await Index.load(at('plain')), mapped]) assert.deepEqual([y.size, ids(await y.search([7, 1, 1, 1], { k: 1 }))], [50, [7]]);
  assert.throws(() => mapped.remove(7), code('NOT_POSSIBLE'));
});

test('a collection', async (t) => {
  const at = temporary(t);
  const options = { dim: 2, string_ids: true, sparse: true, ttl: {}, maintenance: 'manual', vectors: [{ name: 'p', dim: 2, multi: true }] };
  const c = await Collection.open(at('c'), options);
  assert.deepEqual(
    await c.upsert([
      { id: 'a', vector: [1, 0], text: 'red apple', sparse: { indices: [3], values: [1] }, vectors: { p: [new Float32Array([1, 0]), [0, 1]] }, metadata: { n: 1, tags: ['x'] }, expires_at: new Date('2999-01-01') },
      { id: 'b', text: 'grüner Tee 🍵' },
    ]),
    { added: 2, replaced: 0 },
  );
  await assert.rejects(c.add({ id: 'b', text: 'again' }), code('INVALID_ARGUMENT'));
  const a = await c.get('a');
  assert.deepEqual([a.key, a.vector, a.vectors, a.sparse, a.metadata, a.expires_at], ['a', [1, 0], { p: [[1, 0], [0, 1]] }, { indices: [3], values: [1] }, { n: 1, tags: ['x'] }, Date.parse('2999-01-01')]);
  assert.equal(typeof a.id, 'bigint'); // a hash of the key
  assert.equal(await c.get('none'), undefined);
  assert.deepEqual((await c.get(['b', 'none'], { with_vectors: false })).map((d) => d && d.text), ['grüner Tee 🍵', null]);
  const hits = await c.search({ vector: [1, 0], text: 'tee', k: 5, with_text: true, with_metadata: true });
  assert.deepEqual(hits.map((h) => h.key).sort(), ['a', 'b']);
  assert.ok(hits[0].score >= hits[1].score && hits.find((h) => h.key === 'b').text_rank === 1);
  assert.deepEqual(ids(await c.recommend({ positive: ['a'] })), []);
  assert.equal((await c.searchGroups({ text: 'apple', group_by: 'n' }))[0].value, 1);
  assert.deepEqual((await c.facets('n')).n.values, [{ value: 1, count: 1 }]);
  assert.equal(await c.setMetadata('b', { n: 2 }), 1);
  assert.equal(await c.setMetadataWhere({ n: 2 }, { n: 3 }), 1);
  assert.deepEqual([await c.count(), await c.count({ n: { $gte: 2 } })], [2, 1]);
  const all = [];
  for await (const d of c.scan({ limit: 1 })) all.push(d.key);
  assert.deepEqual(all.sort(), ['a', 'b']);
  await assert.rejects(c.removeWhere(undefined), code('INVALID_ARGUMENT')); // never everything
  assert.equal(await c.remove(['b', 'none']), 1);
  assert.equal(c.callSync('count').count, 1);
  assert.ok((await c.checkpoint()) > 0);
  await c.save(at('file'));
  await c.close();
  const again = await Collection.open(at('c'), options);
  assert.deepEqual([again.size, (await Collection.load(at('file'))).size, await again.removeWhere({}), again.size], [1, 1, 1, 0]);
  await again.close();
});

test('tenants', async () => {
  const c = new Collection({ dim: 2, tenant_field: 'org' });
  const [a, b] = [c.tenant('a'), c.tenant('b')];
  await a.upsert([{ id: 1, vector: [1, 0] }, { id: 2, vector: [0, 1] }]);
  await b.upsert({ id: 3, vector: [1, 0] });
  await assert.rejects(c.upsert({ id: 4, vector: [1, 0] }), code('INVALID_ARGUMENT'));
  assert.deepEqual(ids(await b.search({ vector: [1, 0], tenant: 'a' })), [3]); // (cannot be talked into another's)
  assert.deepEqual([b.name, await a.count(), await c.count(), await a.get(3), await a.remove(3)], ['b', 2, 3, undefined, 0]);
  assert.deepEqual(await c.tenants(), [{ name: 'a', documents: 2 }, { name: 'b', documents: 1 }]);
  assert.deepEqual([await a.clear(), c.size], [2, 1]);
  assert.throws(() => c.tenant(''), code('INVALID_ARGUMENT'));
});

test('many calls at once, and the garbage collector', async () => {
  const x = new Index({ dim: 16, metric: 'l2' });
  x.observe('node', { recallEvery: 0 });
  const vector = (i) => Float32Array.from({ length: 16 }, (_, j) => Math.sin(i * 7 + j * 3) * 10);
  await Promise.all(Array.from({ length: 20 }, (_, b) => x.addBatch(Array.from({ length: 50 }, (_, i) => b * 50 + i), Array.from({ length: 50 }, (_, i) => vector(b * 50 + i)))));
  assert.equal(x.size, 1000);
  const found = Promise.all(Array.from({ length: 500 }, (_, i) => x.search(vector(i), { k: 1, ef: 100 })));
  global.gc?.();
  const closed = x.close(); // the searches already asked for still finish
  (await found).forEach((hits, i) => assert.deepEqual(hits, [{ id: i, distance: 0 }]));
  await closed;
  assert.match(metrics(), /index="node"/);
  for (let i = 0; i < 200; ++i) {
    new Index({ dim: 64 }).add(1, new Float32Array(64).fill(1));
    if (i % 50 === 0) global.gc?.();
  }
  // An index nobody holds any more, with work still running.
  const late = (() => new Index({ dim: 4 }).addBatch([1, 2], new Float32Array(8).fill(1)))();
  global.gc?.();
  await late;
});
