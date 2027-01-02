"""Unusual input, side by side: each case is one function run on hnsw_lite_lib's module and on
the real library, which must give the same values, or both refuse. Where hnsw-lite differs on
purpose, the case is in test_dropin_robust.py with what it does instead."""
import importlib
import math
import random
import shutil
import tempfile
import types
import uuid

import numpy as np
import pytest

X = np.random.default_rng(1).normal(size=(50, 8)).astype("f4")


def values(v):
    """Comparable: plain Python, floats apart from their last digits."""
    if isinstance(v, np.ndarray):
        return values(v.tolist())
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return "nan" if math.isnan(v) else pytest.approx(float(v), abs=2e-2, rel=5e-3)
    if isinstance(v, dict):
        return {k: values(x) for k, x in v.items()}
    if isinstance(v, (set, frozenset)):
        return sorted(v)
    if isinstance(v, (list, tuple)):
        return [values(x) for x in v]
    return v


def outcome(case, module):
    try:
        return "ok", values(case(module))
    except Exception as e:
        return "refused", e


def names(cases):
    return [pytest.param(case, id=name) for name, case in cases.items()]


def compare(case, ours, theirs):
    a, b = outcome(case, importlib.import_module("hnsw_lite_lib." + ours)), outcome(case, theirs)
    assert a[0] == b[0], f"hnsw-lite: {a}\n{ours}: {b}"
    if a[0] == "ok":
        assert a[1] == b[1]


def saved(module, index, save, load, change=lambda i: None):
    with tempfile.TemporaryDirectory() as d:
        save(index, d + "/index")
        out = load(d + "/index")
        change(out)
        return out


def refused(do):
    try:
        do()
    except Exception:
        return True
    return False


# ---------------------------------------------------------------- Voyager

def voy(m, n=5, space="Euclidean", **options):
    index = m.Index(getattr(m.Space, space), 8, **options)
    if n:
        index.add_items(X[:n])
    return index


def voy_state(i):
    return len(i), i.num_elements, sorted(i.ids)


def after(index, *steps):
    return [step(index) for step in steps]


VOYAGER = {
    "a negative id in an array": lambda m: voy(m).add_items(X[5:7], np.array([-1, 7])),
    "a negative id in a list": lambda m: voy(m).add_items(X[5:6], [-1]),
    "a negative id": lambda m: voy(m).add_item(X[0], -3),
    "fractional ids": lambda m: voy(m).add_items(X[5:7], [5.7, 7.2]),
    "an id twice": lambda m: after(voy(m), lambda i: i.add_items(X[5:8], [9, 9, 10]), voy_state, lambda i: i.get_vector(9)),
    "an id of 41 bits": lambda m: after(voy(m), lambda i: i.add_item(X[7], 2**40), voy_state),
    "ids after a refused batch": lambda m: after(voy(m), lambda i: refused(lambda: i.add_items(X[:3, :4])), lambda i: i.add_items(X[5:7])),
    "ids after ids chosen": lambda m: after(voy(m), lambda i: i.add_item(X[7], 20), lambda i: i.add_item(X[8])),
    "k=0": lambda m: voy(m).query(X[0], k=0),
    "k above the size": lambda m: voy(m).query(X[0], k=6),
    "an empty index": lambda m: voy(m, 0).query(X[0], k=1),
    "no queries": lambda m: [a.shape for a in voy(m).query(np.zeros((0, 8), "f4"), k=2)],
    "one query in a batch": lambda m: [a.shape for a in voy(m).query(X[:1], k=2)],
    "no vectors": lambda m: voy(m).add_items(np.zeros((0, 8), "f4")),
    "deleted: counted, not found": lambda m: after(voy(m), lambda i: i.mark_deleted(2), voy_state, lambda i: 2 in i, lambda i: i.query(X[2], k=4)[0]),
    "deleted: k of all": lambda m: after(voy(m), lambda i: i.mark_deleted(2), lambda i: i.query(X[2], k=5)),
    "deleted: its vector": lambda m: after(voy(m), lambda i: i.mark_deleted(2), lambda i: i.get_vector(2)),
    "deleted: twice": lambda m: after(voy(m), lambda i: i.mark_deleted(2), lambda i: i.mark_deleted(2)),
    "deleted: back": lambda m: after(voy(m), lambda i: i.mark_deleted(2), lambda i: i.unmark_deleted(2), voy_state, lambda i: i.query(X[2], k=1)[0]),
    "deleted: added again": lambda m: after(voy(m), lambda i: i.mark_deleted(2), lambda i: i.add_item(X[9], 2), voy_state, lambda i: i.query(X[9], k=1)[0]),
    "deleted: saved": lambda m: voy_state(saved(m, voy_deleted(m), lambda i, p: i.save(p), m.Index.load)),
    "deleted: saved, then added": lambda m: saved(m, voy_deleted(m), lambda i, p: i.save(p), m.Index.load).add_item(X[8]),
    "undelete a live one": lambda m: voy(m).unmark_deleted(2),
    "delete a missing one": lambda m: voy(m).mark_deleted(99),
    "a cosine vector": lambda m: voy(m, space="Cosine").get_vector(1),
    "a cosine zero vector": lambda m: after(voy(m, space="Cosine"), lambda i: i.add_item([0.0] * 8), lambda i: i.get_vector(5)),
    "several vectors": lambda m: voy(m).get_vectors([1, 3]),
    "several vectors, one missing": lambda m: voy(m).get_vectors([1, 77]),
    "inner product distances": lambda m: voy(m, space="InnerProduct").query(X[0], k=5),
    "distances": lambda m: [voy(m, 0, s).get_distance(X[0], X[1]) for s in ("Euclidean", "InnerProduct", "Cosine")],
    "a short vector": lambda m: voy(m).add_item(X[0][:4]),
    "a short query": lambda m: voy(m).query(X[0][:4]),
    "resized too small": lambda m: voy(m).resize(1),
    "resized": lambda m: after(voy(m), lambda i: i.resize(100), lambda i: i.max_elements),
    "settings": lambda m: (lambda i: (i.M, i.ef_construction, i.num_dimensions))(voy(m)),
    "8-bit storage": lambda m: after(voy(m, 0, storage_data_type=m.StorageDataType.Float8), lambda i: i.add_items(X[:5] / 5), lambda i: i.query(X[0] / 5, k=3)[0]),
}


def voy_deleted(m):
    index = voy(m)
    index.mark_deleted(2)
    return index


@pytest.mark.parametrize("case", names(VOYAGER))
def test_voyager(case):
    compare(case, "voyager", pytest.importorskip("voyager"))


# ---------------------------------------------------------------- USearch

def use(m, n=5, metric="l2sq", **options):
    index = m.Index(ndim=8, metric=metric, **options)
    if n:
        index.add(np.arange(n), X[:n])
    return index


def batch(r):
    return r.keys.shape, r.counts, len(r), r.to_list(), [[int(x.key) for x in row] for row in r], r.keys, r.distances


USEARCH = {
    "a key twice in one call": lambda m: use(m).add(np.array([8, 8]), X[8:10]),
    "negative keys": lambda m: after(use(m), lambda i: i.add(np.array([-1, -2]), X[8:10]), lambda i: i.get(np.array([-1]))[0], lambda i: i.remove(np.array([-2])), len),
    "a batch short of results": lambda m: batch(use(m).search(X[:2], 9)),
    "a batch on an empty index": lambda m: batch(use(m, 0).search(X[:2], 3)),
    "one query in a batch": lambda m: type(use(m).search(X[:1], 2)).__name__,
    "matches expected": lambda m: (lambda r: (r.count_matches(np.array([0, 4])), r.mean_recall(np.array([0, 4]))))(use(m).search(X[:2], 1)),
    "count above the size": lambda m: len(use(m).search(X[0], 9)),
    "count 0": lambda m: use(m).search(X[0], 0),
    "an empty index": lambda m: len(use(m, 0).search(X[0], 3)),
    "a missing key": lambda m: use(m).get(77),
    "several keys, one missing": lambda m: use(m)[np.array([1, 77])],
    "one key": lambda m: use(m)[1],
    "how many": lambda m: (use(m).count(1), use(m).count(77)),
    "contains several": lambda m: use(m).contains(np.array([1, 77])),
    "remove": lambda m: after(use(m), lambda i: int(np.sum(i.remove(1))), len, lambda i: 1 in i),
    "remove a missing one": lambda m: after(use(m), lambda i: int(np.sum(i.remove(99))), len),
    "remove several, one missing": lambda m: after(use(m), lambda i: int(np.sum(i.remove(np.array([1, 99])))), len),
    "remove, and add again": lambda m: after(use(m), lambda i: int(np.sum(i.remove(1))), lambda i: i.add(1, X[9]), lambda i: i.get(1), len),
    "del": lambda m: after(use(m), lambda i: i.__delitem__(1) and None, len),
    "keys given": lambda m: use(m).add(None, X[5:8]),
    "the key returned": lambda m: use(m).add(9, X[9]),
    "all keys": lambda m: sorted(int(k) for k in np.asarray(use(m).keys)),
    "all vectors": lambda m: np.sort(np.asarray(use(m).vectors), axis=0),
    "exact": lambda m: use(m).search(X[0], 3, exact=True).keys,
    "cosine distances": lambda m: use(m, metric="cos").search(X[0], 4).distances,
    "inner product distances": lambda m: use(m, metric="ip").search(X[0], 4).distances,
    "distance of two keys": lambda m: [use(m, metric=k).pairwise_distance(1, 3) for k in ("l2sq", "ip", "cos")],
    "16-bit": lambda m: use(m, dtype="f16").get(1),
    "a short vector": lambda m: use(m).add(9, X[0][:4]),
    "a short query": lambda m: use(m).search(X[0][:4], 2),
    "too few keys": lambda m: use(m).add(np.array([8]), X[8:10]),
    "renamed": lambda m: after(use(m), lambda i: i.rename(0, 100), lambda i: i.get(100), lambda i: 0 in i, len),
    "copy": lambda m: (lambda i: after(i.copy(), lambda j: j.add(9, X[9]), len, lambda _: len(i)))(use(m)),
    "clear": lambda m: after(use(m), lambda i: i.clear(), len, lambda i: i.add(1, X[1]), len),
    "reset": lambda m: after(use(m), lambda i: i.reset(), len),
    "saved": lambda m: (lambda i: (len(i), i.search(X[1], 1).keys, i.add(None, X[7:8])))(saved(m, use(m), lambda i, p: i.save(p), m.Index.restore)),
    "saved empty": lambda m: len(saved(m, use(m, 0), lambda i, p: i.save(p), m.Index.restore)),
}


@pytest.mark.parametrize("case", names(USEARCH))
def test_usearch(case):
    compare(case, "usearch", pytest.importorskip("usearch.index"))


# ---------------------------------------------------------------- Annoy

def ann(m, ids=range(5), metric="euclidean", build=True):
    index = m.AnnoyIndex(8, metric)
    for k in ids:
        index.add_item(k, X[k].tolist())
    if build:
        index.build(10)
    return index


def ann_load(m):
    def load(path):
        index = m.AnnoyIndex(8, "euclidean")
        index.load(path)
        return index
    return load


Q = X[0].tolist()
ANNOY = {
    "ids with gaps": lambda m: sorted(ann(m, (0, 2, 4)).get_nns_by_vector(Q, 10)),
    "a vector in a gap": lambda m: ann(m, (0, 2, 4)).get_item_vector(1),
    "build twice": lambda m: ann(m).build(3),
    "unbuild and add": lambda m: after(ann(m), lambda i: i.unbuild(), lambda i: i.add_item(5, X[5].tolist()), lambda i: i.build(5),
                                       lambda i: i.get_nns_by_vector(X[5].tolist(), 1), lambda i: i.get_n_items()),
    "unbuild and change": lambda m: after(ann(m), lambda i: i.unbuild(), lambda i: i.add_item(1, X[7].tolist()), lambda i: i.build(5), lambda i: i.get_item_vector(1)),
    "n=0": lambda m: ann(m).get_nns_by_vector(Q, 0),
    "n=-1": lambda m: sorted(ann(m).get_nns_by_vector(Q, -1)),
    "n above the size": lambda m: len(ann(m).get_nns_by_vector(Q, 50)),
    "built empty": lambda m: after(m.AnnoyIndex(8, "euclidean"), lambda i: i.build(3), lambda i: i.get_nns_by_vector(Q, 2), lambda i: i.get_n_items()),
    "an item out of range": lambda m: ann(m).get_nns_by_item(9, 2),
    "a short vector": lambda m: m.AnnoyIndex(8, "euclidean").add_item(0, Q[:4]),
    "a short query": lambda m: ann(m).get_nns_by_vector(Q[:4], 2),
    "a negative item": lambda m: m.AnnoyIndex(8, "euclidean").add_item(-1, Q),
    "an unknown metric": lambda m: m.AnnoyIndex(8, "zz"),
    "load a missing file": lambda m: m.AnnoyIndex(8, "euclidean").load("/nonexistent"),
    "verbose": lambda m: ann(m).verbose(False),
    "saved with gaps": lambda m: (lambda i: (i.get_n_items(), i.get_item_vector(1), i.get_nns_by_vector(X[4].tolist(), 1)))(
        saved(m, ann(m, (0, 2, 4)), lambda i, p: i.save(p), ann_load(m))),
    "add to a loaded one": lambda m: saved(m, ann(m), lambda i, p: i.save(p), ann_load(m)).add_item(9, X[9].tolist()),
    "a zero vector, angular": lambda m: after(m.AnnoyIndex(8, "angular"), lambda i: i.add_item(0, [0] * 8), lambda i: i.add_item(1, X[1].tolist()), lambda i: i.build(5),
                                              lambda i: i.get_distance(0, 1), lambda i: i.get_nns_by_item(1, 2, include_distances=True)),
    **{f"distances, {k}": lambda m, k=k: [ann(m, metric=k).get_distance(a, b) for a, b in ((0, 1), (2, 2))] for k in ("angular", "euclidean", "manhattan", "dot")},
    **{f"neighbors, {k}": lambda m, k=k: ann(m, metric=k).get_nns_by_item(0, 5, include_distances=True) for k in ("angular", "euclidean", "manhattan", "dot")},
}


@pytest.mark.parametrize("case", names(ANNOY))
def test_annoy(case):
    compare(case, "annoy", pytest.importorskip("annoy"))


# ---------------------------------------------------------------- FAISS

def flat(m, n=5):
    index = m.IndexFlatL2(8)
    if n:
        index.add(X[:n])
    return index


def idmap(m, ids, kind="IndexIDMap2"):
    index = getattr(m, kind)(m.IndexFlatL2(8))
    index.add_with_ids(X[:len(ids)], np.array(ids, dtype="i8"))
    return index


def written(m, index):
    return saved(m, index, m.write_index, m.read_index)


def pickled(i):
    import pickle
    return pickle.loads(pickle.dumps(i))


FAISS = {
    "id map: negative ids": lambda m: idmap(m, [-5, 7]).search(X[:2], 2)[1],
    "id map: id -1": lambda m: idmap(m, [-1, 7]).search(X[:2], 2),
    "id map: the largest id": lambda m: idmap(m, [2**63 - 1, 7]).search(X[:2], 2)[1],
    "id map: an id twice": lambda m: after(idmap(m, [4, 4, 5]), lambda i: i.search(X[:2], 3)[1], lambda i: i.remove_ids(np.array([4])), lambda i: i.ntotal),
    "id map: of a filled index": lambda m: m.IndexIDMap(flat(m)),
    "id map: without ids": lambda m: idmap(m, [1, 2]).add(X[:1]),
    "id map: too few ids": lambda m: idmap(m, [1, 2]).add_with_ids(X[:2], np.array([7])),
    "id map: a vector": lambda m: idmap(m, [1, 2]).reconstruct(2),
    "id map: a missing vector": lambda m: idmap(m, [1, 2]).reconstruct(3),
    "id map: over HNSW": lambda m: after(m.IndexIDMap(m.IndexHNSWFlat(8, 16)), lambda i: i.add_with_ids(X[:5], np.arange(10, 15)), lambda i: i.search(X[:5], 1)[1]),
    "id map: reset": lambda m: after(idmap(m, [1, 2]), lambda i: i.reset(), lambda i: (i.ntotal, i.index.ntotal), lambda i: i.add_with_ids(X[:1], np.array([1])), lambda i: i.ntotal),
    "id map: range": lambda m: [np.sort(a) for a in idmap(m, [11, 12, 13]).range_search(X[:1], 1e9)],
    "id map: written": lambda m: after(written(m, idmap(m, [5, -6, 7])), lambda j: j.add_with_ids(X[8:9], np.array([8])), lambda j: (j.ntotal, type(j).__name__), lambda j: j.search(X[1:2], 2)),
    "id map: selector": lambda m: after(idmap(m, [5, 6, 7]), lambda i: i.remove_ids(m.IDSelectorRange(5, 7)), lambda i: i.ntotal),
    "range": lambda m: [np.sort(a) for a in flat(m).range_search(X[:2], 12.0)],
    "range on an empty index": lambda m: [a.shape for a in flat(m, 0).range_search(X[:2], 12.0)],
    "range, inner product": lambda m: after(m.IndexFlatIP(8), lambda i: i.add(X[:5]), lambda i: [np.sort(a) for a in i.range_search(X[:1], 0.0)]),
    "an empty index": lambda m: flat(m, 0).search(X[:1], 2),
    "k above the size": lambda m: flat(m).search(X[:1], 8),
    "k above the size, inner product": lambda m: after(m.IndexFlatIP(8), lambda i: i.add(X[:2]), lambda i: i.search(X[:1], 4)),
    "no queries": lambda m: flat(m).search(X[:0], 2)[0].shape,
    "one query, not in a batch": lambda m: flat(m).search(X[0], 2),
    "a short query": lambda m: flat(m).search(X[:1, :4], 2),
    "remove a range": lambda m: after(flat(m), lambda i: i.remove_ids(m.IDSelectorRange(1, 3)), lambda i: i.ntotal, lambda i: i.reconstruct_n(0, 3), lambda i: i.add(X[7:8]), lambda i: i.search(X[7:8], 1)[1]),
    "remove a batch, one missing": lambda m: after(flat(m), lambda i: i.remove_ids(m.IDSelectorBatch([0, 4, 9])), lambda i: i.ntotal),
    "remove one twice": lambda m: after(flat(m), lambda i: i.remove_ids(np.array([1, 1])), lambda i: i.ntotal),
    "a missing vector": lambda m: flat(m).reconstruct(9),
    "all vectors": lambda m: flat(m).reconstruct_n(),
    "some vectors": lambda m: flat(m).reconstruct_n(2, 2),
    "too many vectors": lambda m: flat(m).reconstruct_n(2, 9),
    "chosen vectors": lambda m: flat(m).reconstruct_batch([1, 2]),
    "search and vectors": lambda m: flat(m, 2).search_and_reconstruct(X[:1], 3),
    "assign": lambda m: flat(m).assign(X[:2], 1),
    "HNSW, inner product": lambda m: after(m.IndexHNSWFlat(8, 16, m.METRIC_INNER_PRODUCT), lambda i: i.add(X[:30]), lambda i: i.search(X[:3], 5)),
    "HNSW, efSearch below k": lambda m: after(m.IndexHNSWFlat(8, 16), lambda i: i.add(X), lambda i: i.search(X[:3], 20)[1].shape),
    "HNSW, not trained": lambda m: m.IndexHNSWSQ(8, m.ScalarQuantizer.QT_8bit, 16).add(X),
    "HNSW, trained": lambda m: after(m.IndexHNSWSQ(8, m.ScalarQuantizer.QT_8bit, 16), lambda i: i.train(X), lambda i: i.add(X), lambda i: i.search(X[:3], 1)[1]),
    "a zero vector normalized": lambda m: (lambda a: (m.normalize_L2(a), a)[1])(np.zeros((1, 8), "f4")),
    "serialized": lambda m: m.deserialize_index(m.serialize_index(flat(m))).search(X[:2], 2),
    "cloned": lambda m: (lambda i: after(m.clone_index(i), lambda j: j.add(X[:1]), lambda j: (i.ntotal, j.ntotal)))(flat(m)),
    "pickled": lambda m: pickled(flat(m)).search(X[:2], 2),
    **{f"factory {d}": lambda m, d=d: after(m.index_factory(8, d), lambda i: i.train(X), lambda i: (i.is_trained, i.d, i.ntotal))
       for d in ("Flat", "HNSW32", "HNSW32,Flat", "HNSW32_SQ8", "HNSW16_SQfp16", "IDMap,Flat", "IDMap2,HNSW16", "Flat,IDMap", "HNSW16,IDMap2", "nonsense", "")},
    "factory, inner product": lambda m: after(m.index_factory(8, "Flat", m.METRIC_INNER_PRODUCT), lambda i: i.add(X[:3]), lambda i: i.search(X[:1], 3)),
}


@pytest.mark.parametrize("case", names(FAISS))
def test_faiss(case):
    compare(case, "faiss", pytest.importorskip("faiss"))


# ---------------------------------------------------------------- Chroma

def chr_(m, n=3, **options):
    col = m.EphemeralClient().create_collection("c" + uuid.uuid4().hex, **options)
    if n:
        col.add(ids=[f"i{j}" for j in range(n)], embeddings=X[:n].tolist(), documents=[f"doc {j}" for j in range(n)],
                metadatas=[{"n": j, "s": f"v{j}"} for j in range(n)])
    return col


def cid(r):
    return sorted(r["ids"])


def persisted(m, use_):
    d = tempfile.mkdtemp()
    try:
        return use_(lambda: m.PersistentClient(d))
    finally:
        shutil.rmtree(d, ignore_errors=True)  # (the real library may still have files open)


def two_clients(new):
    a, b = new(), new()
    a.create_collection("ccc").add(ids=["a"], embeddings=[[1, 2]])
    mine, theirs = a.get_collection("ccc"), b.get_collection("ccc")
    theirs.add(ids=["b"], embeddings=[[1, 2]])
    mine.add(ids=["c"], embeddings=[[1, 2]])
    theirs.delete(ids=["a"])
    return [cid(c.get()) for c in (mine, theirs, new().get_collection("ccc"))]


def deleted_elsewhere(new):
    a, b = new(), new()
    col = a.create_collection("ccc")
    col.add(ids=["a"], embeddings=[[1, 2]])
    b.delete_collection("ccc")
    return refused(lambda: col.add(ids=["b"], embeddings=[[1, 2]])), refused(col.count), [c.name for c in a.list_collections()], [c.name for c in new().list_collections()]


def error_name(do, base):
    try:
        do()
    except base as e:
        return type(e).__name__
    return None


CHROMA = {
    "get: a missing id": lambda m: chr_(m).get(ids=["zz"])["ids"],
    "get: an id twice": lambda m: chr_(m).get(ids=["i2", "i2"]),
    "get: limit 0": lambda m: chr_(m).get(limit=0)["ids"],
    "get: a negative limit": lambda m: chr_(m).get(limit=-1),
    "get: a negative offset": lambda m: chr_(m).get(offset=-1),
    "get: beyond the end": lambda m: chr_(m).get(offset=9)["ids"],
    "get: everything it returns": lambda m: chr_(m).get(include=["uris", "documents"]),
    "get: include unknown": lambda m: chr_(m).get(include=["zz"]),
    "query: more than there are": lambda m: len(chr_(m).query(query_embeddings=X[:1].tolist(), n_results=50)["ids"][0]),
    "query: an empty collection": lambda m: chr_(m, 0).query(query_embeddings=X[:1].tolist()),
    "query: one, not in a list": lambda m: chr_(m).query(query_embeddings=X[0].tolist(), n_results=1)["ids"],
    "query: nothing": lambda m: chr_(m).query(),
    "query: 0 results": lambda m: chr_(m).query(query_embeddings=X[:1].tolist(), n_results=0),
    "query: some ids": lambda m: chr_(m).query(query_embeddings=X[:1].tolist(), ids=["i1", "i2"], n_results=5)["ids"],
    "query: some ids and where": lambda m: chr_(m).query(query_embeddings=X[:1].tolist(), ids=["i1", "i2"], where={"n": {"$gt": 1}}, n_results=5)["ids"],
    "query: include nothing": lambda m: chr_(m).query(query_embeddings=X[:1].tolist(), include=[], n_results=1),
    "query: the wrong length": lambda m: error_name(lambda: chr_(m).query(query_embeddings=[[1.0, 2.0]]), m.errors.ChromaError),
    "where: null": lambda m: chr_(m).get(where={"n": None}),
    "where: text above text": lambda m: chr_(m).get(where={"s": {"$gt": "v0"}}),
    "where: unknown operator": lambda m: chr_(m).get(where={"n": {"$zz": 1}}),
    "where_document: a pattern": lambda m: chr_(m).get(where_document={"$regex": "doc [01]"})["ids"],
    "add: an integer id": lambda m: chr_(m).add(ids=[5], embeddings=X[:1].tolist()),
    "add: an id twice": lambda m: error_name(lambda: chr_(m).add(ids=["q", "q"], embeddings=X[:2].tolist()), m.errors.ChromaError),
    "add: the wrong length": lambda m: error_name(lambda: chr_(m).add(ids=["q"], embeddings=[[1.0, 2.0]]), m.errors.ChromaError),
    "add: an empty embedding": lambda m: chr_(m, 0).add(ids=["a"], embeddings=[[]]),
    "add: whole numbers": lambda m: after(chr_(m), lambda c: c.add(ids=["q"], embeddings=[[1] * 8]), lambda c: c.count()),
    "add: an empty document": lambda m: after(chr_(m), lambda c: c.add(ids=["q"], embeddings=X[:1].tolist(), documents=[""]), lambda c: c.get(ids=["q"])["documents"]),
    "add: any characters": lambda m: after(chr_(m), lambda c: c.add(ids=["ü/💡"], embeddings=X[:1].tolist(), metadatas=[{"é": "ß\0x"}]), lambda c: c.get(where={"é": "ß\0x"})["ids"]),
    "add: some without metadata": lambda m: after(chr_(m), lambda c: c.add(ids=["q", "r"], embeddings=X[:2].tolist(), metadatas=[None, {"a": 1}]), lambda c: c.get(ids=["q", "r"])["metadatas"]),
    "delete: how many": lambda m: after(chr_(m), lambda c: c.delete(where={"n": {"$gte": 1}}), lambda c: c.get()["ids"]),
    "delete: nothing said": lambda m: chr_(m).delete(),
    "update: only the embedding": lambda m: after(chr_(m), lambda c: c.update(ids=["i1"], embeddings=X[9:10].tolist()), lambda c: c.get(ids=["i1"])["documents"]),
    "a missing collection": lambda m: error_name(lambda: m.EphemeralClient().get_collection("nope"), m.errors.ChromaError),
    "delete a missing collection": lambda m: error_name(lambda: m.EphemeralClient().delete_collection("nope"), m.errors.ChromaError),
    "a collection twice": lambda m: error_name(lambda: m.EphemeralClient().create_collection(chr_(m).name), m.errors.ChromaError),
    "an unknown space": lambda m: chr_(m, metadata={"hnsw:space": "zz"}),
    "the space in the configuration": lambda m: (lambda c: (c.metadata, c.configuration["hnsw"]["space"]))(chr_(m, configuration={"hnsw": {"space": "cosine"}})),
    "a configuration for spann": lambda m: chr_(m, configuration={"spann": {"space": "ip", "ef_search": 50, "search_nprobe": 8}}).query(query_embeddings=[Q], n_results=3)["ids"],
    "an unknown setting for hnsw": lambda m: error_name(lambda: chr_(m, configuration={"hnsw": {"spaec": "ip"}}), m.errors.InvalidArgumentError),
    "an unknown setting for spann": lambda m: error_name(lambda: chr_(m, configuration={"spann": {"spaec": "ip"}}), m.errors.InvalidArgumentError),
    "both kinds of settings": lambda m: error_name(lambda: chr_(m, configuration={"spann": {}, "hnsw": {}}), ValueError),
    "other configurations": lambda m: chr_(m, configuration={"other": 1}).count(),
    "the space in the metadata": lambda m: chr_(m, metadata={"hnsw:space": "ip"}).configuration["hnsw"]["space"],
    "in-memory clients share": lambda m: m.EphemeralClient().get_collection(chr_(m).name).count(),
    "deleted meanwhile": lambda m: (lambda cl, c: (cl.delete_collection(c.name), error_name(lambda: c.add(ids=["a"], embeddings=[[1, 2]]), m.errors.ChromaError)))(m.EphemeralClient(), chr_(m, 0)),
    "two clients of one directory": lambda m: persisted(m, two_clients),
    "deleted by another client": lambda m: persisted(m, deleted_elsewhere),
}


@pytest.mark.parametrize("case", names(CHROMA))
def test_chroma(case, monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    compare(case, "chromadb", pytest.importorskip("chromadb"))


# ---------------------------------------------------------------- Qdrant

def qdr(m):
    M = m.models
    client = m.QdrantClient(":memory:")
    client.create_collection("t", vectors_config=M.VectorParams(size=8, distance=M.Distance.COSINE))
    client.upsert("t", [M.PointStruct(id=j, vector=X[j].tolist(), payload=p) for j, p in enumerate(PAYLOADS)])
    return client, M


PAYLOADS = [
    {"n": 0, "d": "2026-01-01T00:00:00Z", "l": [0, 1], "t": "The Quick, brown fox", "o": [{"p": 1}, {"p": 5}]},
    {"n": 1, "d": "2026-01-02T00:00:00+02:00", "l": [1, 2], "t": "a slow_fox", "z": None},
    {"n": 1.0, "d": "2026-01-03", "l": [], "t": ["brown", "quick bird"], "z": [None, 1]},
    {"n": True, "d": "never", "l": 7, "t": 5, "o": []},
    {"n": [1, 2], "d": "2026-01-03 12:30:00.250", "z": [], "u": {"name": "Ann", "tags": ["x", "y"]}},
    {},
]
U = "6F9619FF-8B86-D011-B42D-00CF4FC964FF"


def ids(points):
    return sorted(p.id for p in points)


def where(condition, part="must"):
    """The ids matching one condition, made from the library's models."""
    def case(m):
        client, M = qdr(m)
        return ids(client.scroll("t", scroll_filter=M.Filter(**{part: [condition(M)]}), limit=99)[0])
    return case


def field(key, **conditions):
    return lambda M: M.FieldCondition(key=key, **{k: v(M) if callable(v) else v for k, v in conditions.items()})


def text(words):
    return lambda M: M.MatchText(text=words)


def other(*listed):
    return lambda M: M.MatchExcept(**{"except": list(listed)})


def dates(value):
    """Which bounds a stored date is above: whether it is read, and as which moment."""
    def case(m):
        client, M = qdr(m)
        client.set_payload("t", {"x": value}, points=[1])
        return [client.count("t", count_filter=M.Filter(must=[M.FieldCondition(key="x", range=M.DatetimeRange(gte=bound))])).count
                for bound in ("2020-01-01", "2026-01-05", "2026-01-05T02:30:00Z", "2026-01-05T03:00:00Z", "2026-01-05T08:00:00Z", "2026-01-05T08:00:00.123456Z", "2026-01-05T09:00:00.500Z", "2026-01-06")]
    return case


def put(m, points):
    client, M = qdr(m)
    client.upsert("t", [M.PointStruct(id=i, vector=X[j].tolist()) for j, i in enumerate(points)])
    return client, client.count("t").count


def changed(change, show=None):
    def case(m):
        client, M = qdr(m)
        change(client, M)
        return show(client) if show else (client.count("t").count, client.retrieve("t", [1])[0].payload)
    return case


QDRANT = {
    "id: one UUID, two cases": lambda m: put(m, [U, U.lower()])[1],
    "id: a UUID without hyphens": lambda m: (lambda c: [p.id for p in c.retrieve("t", [U])])(put(m, [U.replace("-", "")])[0]),
    "id: a UUID as a URN": lambda m: (lambda c: [p.id for p in c.retrieve("t", [U])])(put(m, ["urn:uuid:" + U])[0]),
    "id: a UUID object": lambda m: (lambda c: [p.id for p in c.retrieve("t", [U])])(put(m, [uuid.UUID(U)])[0]),
    "id: 2^64": lambda m: put(m, [2**64])[1],
    "id: 2^64 - 1": lambda m: put(m, [2**64 - 1])[1],
    "id: negative": lambda m: put(m, [-1])[1],
    "id: a fraction": lambda m: put(m, [1.5])[1],
    "query: limit 0": lambda m: qdr(m)[0].query_points("t", query=X[0].tolist(), limit=0),
    "query: offset": lambda m: [p.id for p in qdr(m)[0].query_points("t", query=X[0].tolist(), limit=2, offset=2).points],
    "query: beyond the end": lambda m: qdr(m)[0].query_points("t", query=X[0].tolist(), limit=2, offset=20).points,
    "query: by a point's id": lambda m: [p.id for p in qdr(m)[0].query_points("t", query=1, limit=9).points],
    "query: by a missing id": lambda m: qdr(m)[0].query_points("t", query=99),
    "query: nothing": lambda m: [p.id for p in qdr(m)[0].query_points("t", limit=4).points],
    "query: nothing, filtered": lambda m: (lambda c, M: [p.id for p in c.query_points("t", query_filter=M.Filter(must=[M.HasIdCondition(has_id=[1, 4])])).points])(*qdr(m)),
    "query: a zero vector": lambda m: len(qdr(m)[0].query_points("t", query=[0.0] * 8, limit=5).points),
    "query: an array": lambda m: qdr(m)[0].query_points("t", query=X[0], limit=2).points[0].id,
    "query: the wrong length": lambda m: qdr(m)[0].query_points("t", query=[1.0, 2.0]),
    "query: a threshold": lambda m: ids(qdr(m)[0].query_points("t", query=X[0].tolist(), limit=9, score_threshold=0.0).points),
    "query: several": lambda m: (lambda c, M: [[p.id for p in r.points] for r in c.query_batch_points("t", requests=[
        M.QueryRequest(query=X[0].tolist(), limit=2), M.QueryRequest(query=3, limit=1, offset=1, filter=M.Filter(must_not=[M.HasIdCondition(has_id=[0])]))])])(*qdr(m)),
    "scroll: limit 0": lambda m: qdr(m)[0].scroll("t", limit=0),
    "scroll: from a point deleted": changed(lambda c, M: c.delete("t", points_selector=[1]), lambda c: ids(c.scroll("t", offset=1)[0])),
    "retrieve: order and repeats": lambda m: [p.id for p in qdr(m)[0].retrieve("t", [3, 1, 3, 99])],
    "retrieve: a cosine vector": lambda m: qdr(m)[0].retrieve("t", [1], with_vectors=True)[0].vector,
    "delete: a missing point": changed(lambda c, M: c.delete("t", points_selector=M.PointIdsList(points=[99]))),
    "payload: replaced": changed(lambda c, M: c.overwrite_payload("t", {"a": 1}, points=[1])),
    "payload: cleared": changed(lambda c, M: c.clear_payload("t", points_selector=[1])),
    "payload: replaced, a missing point": changed(lambda c, M: c.overwrite_payload("t", {"a": 1}, points=[99])),
    "payload: a key deleted": changed(lambda c, M: c.delete_payload("t", keys=["n", "zz"], points=[1])),
    "vectors: updated": changed(lambda c, M: c.update_vectors("t", [M.PointVectors(id=1, vector=X[9].tolist())]), lambda c: (c.retrieve("t", [1])[0].payload, c.query_points("t", query=X[9].tolist(), limit=1).points[0].id)),
    "vectors: updated, a missing point": changed(lambda c, M: c.update_vectors("t", [M.PointVectors(id=99, vector=X[9].tolist())])),
    "a batch object": changed(lambda c, M: c.upsert("t", points=M.Batch(ids=[7, 8], vectors=X[7:9].tolist(), payloads=[{"a": 1}, {}]))),
    "upload_points": changed(lambda c, M: c.upload_points("t", (M.PointStruct(id=j, vector=X[j].tolist()) for j in range(20, 25)), batch_size=2, wait=True)),
    "upload_collection": changed(lambda c, M: c.upload_collection("t", vectors=X[20:25], ids=range(20, 25), payload=[{"a": j} for j in range(5)], wait=True)),
    "upload_collection without ids": changed(lambda c, M: c.upload_collection("t", vectors=X[20:25], wait=True)),
    "an index of a field": changed(lambda c, M: (c.create_payload_index("t", "n", M.PayloadSchemaType.INTEGER), c.delete_payload_index("t", "n"))),
    "the status of a change": lambda m: qdr(m)[0].delete("t", points_selector=[1]).status.value,
    "about a collection": lambda m: (lambda i: (i.points_count, i.status.value, i.config.params.vectors.size, i.config.params.vectors.distance.value))(qdr(m)[0].get_collection("t")),
    "about a missing collection": lambda m: qdr(m)[0].get_collection("nope"),
    "delete a missing collection": lambda m: bool(qdr(m)[0].delete_collection("nope")),
    "a collection twice": lambda m: (lambda c, M: c.create_collection("t", vectors_config=M.VectorParams(size=2, distance=M.Distance.DOT)))(*qdr(m)),
    "an empty filter": lambda m: (lambda c, M: ids(c.scroll("t", scroll_filter=M.Filter())[0]))(*qdr(m)),
    "one condition, not in a list": lambda m: (lambda c, M: ids(c.scroll("t", scroll_filter=M.Filter(must=M.HasIdCondition(has_id=[2])))[0]))(*qdr(m)),
    "has_id": where(lambda M: M.HasIdCondition(has_id=[1, 2, 99])),
    "has_id, not": where(lambda M: M.HasIdCondition(has_id=[1, 2, 99]), "must_not"),
    "has_id, none": where(lambda M: M.HasIdCondition(has_id=[])),
    "match any of none": where(field("n", match=lambda M: M.MatchAny(any=[]))),
    "a value of another type": where(field("n", match=lambda M: M.MatchValue(value=1))),
    "a bool": where(field("n", match=lambda M: M.MatchValue(value=True))),
    "is empty, not": where(lambda M: M.IsEmptyCondition(is_empty=M.PayloadField(key="l")), "must_not"),
    "values_count": where(field("l", values_count=lambda M: M.ValuesCount(gte=1, lt=2))),
    "values_count of nothing": where(field("z", values_count=lambda M: M.ValuesCount(lt=1))),
    "an element by position": where(field("l[1]", match=lambda M: M.MatchValue(value=2))),
    "a range of an element": where(field("o[0].p", range=lambda M: M.Range(gte=1))),
    "elements of a list": where(field("o[].p", range=lambda M: M.Range(gt=4))),
    "text below a key": where(field("u.name", match=text("ann"))),
    **{f"a path {path!r}": where(field(path, match=lambda M: M.MatchValue(value=1))) for path in ("", "[0]", "l[", "l[x]", "u..name", "u.", '"l"', '"l', "l[]", "l[0][0]")},
    **{f"a path {path!r}, is null": where(lambda M, path=path: M.IsNullCondition(is_null=M.PayloadField(key=path))) for path in ("", "[0]", "l[", "u..name")},
    **{f"dates like {d!r}": dates(d) for d in (
        "2026-01-05", "20260105", "2026-1-5", " 2026-01-05", "2026-01-05 ", "2026-01-05T08", "2026-01-05T08:00", "2026-01-05T08:00Z", "2026-01-05 8:0:0", "2026-01-05T08:00:00", "2026-01-05t08:00:00z",
        "2026-01-05T08:00:00+0530", "2026-01-05T08:00:00+05", "2026-01-05T08:00:00 +05:30", "2026-01-05 08:00:00 UTC", "2026-01-05T08:00:00.123456789Z", "2026-01-05T08:00:00.5-01:00", "2026-01-05T08:00:00.Z",
        "2026-02-30", "2026-13-01", "2026-01-05T25:00:00", "2026-W01-1", "2026-005", "26-01-05", "1767571200", "")},
    "a date range": where(field("d", range=lambda M: M.DatetimeRange(gte="2026-01-01T22:00:00Z", lt="2026-01-03T12:30:00.250Z"))),
    "a date range of another zone": where(field("d", range=lambda M: M.DatetimeRange(gt="2026-01-02T01:00:00+05:30"))),
    **{f"{kind} {key}": where(lambda M, kind=kind, key=key: getattr(M, kind + "Condition")(**{{"IsEmpty": "is_empty", "IsNull": "is_null"}[kind]: M.PayloadField(key=key)}))
       for kind in ("IsEmpty", "IsNull") for key in ("n", "z", "l", "o", "missing", "u.tags", "o[].p")},
    **{f"text {words!r}": where(field("t", match=text(words))) for words in ("quick", "FOX the", "slow", "bro", "", ",", "bird brown", "5")},
    **{f"except {listed}": where(field(key, match=other(*listed))) for key, listed in (("n", (1,)), ("n", (0, 1, 2)), ("z", (5,)), ("t", ("brown",)), ("l", (1,)))},
    **{f"field is_empty={flag}": where(field("z", is_empty=flag)) for flag in (True, False)},
    **{f"field is_null={flag}": where(field("z", is_null=flag)) for flag in (True, False)},
}


@pytest.mark.parametrize("case", names(QDRANT))
@pytest.mark.filterwarnings("ignore")
def test_qdrant(case):
    compare(case, "qdrant", pytest.importorskip("qdrant_client"))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("seed", range(4))
def test_qdrant_random_filters(seed):
    real = pytest.importorskip("qdrant_client")
    ours = importlib.import_module("hnsw_lite_lib.qdrant")
    r = random.Random(seed)
    scalars = [None, True, False, 0, 1, 2, -1, 1.0, 2.5, "", "red fox", "Red", "fox_2", "2026-01-05", "2026-01-05T10:00:00+02:00", "20260105", "2026-1-5", {"b": 1}, {"b": None}, {"b": [1, "red"]}, {}]
    keys = ["a", "c", "a.b", "a[]", "a[0]", "a[].b", "a[1].b", "zz"]

    def value(depth=0):
        return [value(1) for _ in range(r.randrange(4))] if r.random() < 0.3 and depth == 0 else r.choice(scalars)

    def leaf():
        key, kind = r.choice(keys), r.randrange(9)
        bound, op = r.choice([0, 1, 2.5]), r.choice(["gt", "gte", "lt", "lte"])
        listed = r.sample([0, 1, 2], 2) if r.random() < 0.5 else r.sample(["Red", "", "red fox"], 2)
        day, words, some = r.choice(["2026-01-05", "2026-01-05T08:00:00Z"]), r.choice(["red", "fox", "2", "fox red"]), r.sample(range(80), 30)
        one = r.choice([True, 0, 1, "Red", ""])
        return [lambda M: M.FieldCondition(key=key, match=M.MatchValue(value=one)),
                lambda M: M.FieldCondition(key=key, match=M.MatchAny(any=listed)),
                lambda M: M.FieldCondition(key=key, match=M.MatchExcept(**{"except": listed})),
                lambda M: M.FieldCondition(key=key, match=M.MatchText(text=words)),
                lambda M: M.FieldCondition(key=key, range=M.Range(**{op: bound})),
                lambda M: M.FieldCondition(key=key, range=M.DatetimeRange(**{op: day})),
                lambda M: M.FieldCondition(key=key, values_count=M.ValuesCount(**{op: int(bound)})),
                lambda M: r_empty(M, key),
                lambda M: M.HasIdCondition(has_id=some)][kind]

    def r_empty(M, key):
        return M.IsEmptyCondition(is_empty=M.PayloadField(key=key)) if len(key) % 2 else M.IsNullCondition(is_null=M.PayloadField(key=key))

    def tree(depth):
        parts = {name: [tree(depth - 1) if depth and r.random() < 0.3 else leaf() for _ in range(r.randrange(1, 3))]
                 for name in r.sample(["must", "should", "must_not"], r.randrange(1, 3))}
        return lambda M: M.Filter(**{name: [make(M) for make in made] for name, made in parts.items()})

    payloads = [{k: value() for k in ("a", "c") if r.random() < 0.8} for _ in range(80)]
    clients = []
    for module in (ours, real):
        client, M = module.QdrantClient(":memory:"), module.models
        client.create_collection("t", vectors_config=M.VectorParams(size=2, distance=M.Distance.DOT))
        client.upsert("t", [M.PointStruct(id=i, vector=[1.0, i], payload=p) for i, p in enumerate(payloads)])
        clients.append((client, M))
    found = 0
    for _ in range(250):
        make = tree(2)
        got, want = (ids(client.scroll("t", scroll_filter=make(M), limit=99)[0]) for client, M in clients)
        assert got == want, make(clients[1][1])
        found += 0 < len(want) < 80
    assert found > 100


# ---------------------------------------------------------------- hnswlib

def hns(m, n=5, space="l2", **options):
    index = m.Index(space, 8)
    index.init_index(20, **options)
    if n:
        index.add_items(X[:n], np.arange(n))
    return index


HNSWLIB = {
    "too many": lambda m: hns(m).add_items(X[:30], np.arange(30)),
    "too few labels": lambda m: hns(m).add_items(X[:2], np.array([1])),
    "deleted twice": lambda m: after(hns(m), lambda i: i.mark_deleted(1), lambda i: i.mark_deleted(1)),
    "undelete a live one": lambda m: hns(m).unmark_deleted(1),
    "deleted, and back": lambda m: after(hns(m), lambda i: i.mark_deleted(1), lambda i: i.knn_query(X[1], 1)[0][0][0] != 1, lambda i: i.unmark_deleted(1), lambda i: i.knn_query(X[1], 1)),
    "deleted, added again": lambda m: after(hns(m), lambda i: i.mark_deleted(1), lambda i: i.add_items(X[9:10], [1]), lambda i: i.knn_query(X[9], 1), lambda i: i.get_current_count()),
    "places taken again": lambda m: after(hns(m, allow_replace_deleted=True), lambda i: i.mark_deleted(1), lambda i: i.add_items(X[9:10], [30], replace_deleted=True), lambda i: sorted(i.get_ids_list())),
    "load a missing file": lambda m: m.Index("l2", 8).load_index("/nonexistent"),
}


@pytest.mark.parametrize("case", names(HNSWLIB))
def test_hnswlib(case):
    compare(case, "hnswlib", pytest.importorskip("hnswlib"))


def test_the_tables_are_not_empty():
    assert min(map(len, (VOYAGER, USEARCH, ANNOY, FAISS, CHROMA, QDRANT, HNSWLIB))) >= 8
    assert all(isinstance(c, types.FunctionType) for c in {**VOYAGER, **QDRANT}.values())
