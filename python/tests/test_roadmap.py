"""Mapped files, automatic ef, multivectors, named vectors, tenants, metrics, the server, files
of vectors and dict filters."""
import datetime
import gc
import json
import threading
import urllib.error
import urllib.request
import warnings

import numpy as np
import pytest

import hnsw_lite_lib as h
from hnsw_lite_lib import importers


def random_vectors(n, dim, seed=0):
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


# ---------------------------------------------------------------- mapped files

@pytest.mark.parametrize("kind", [h.HnswIndex, h.FlatIndex])
def test_open_mmap(tmp_path, kind):
    x = random_vectors(500, 12)
    index = kind(12, h.Metric.COSINE)
    index.add(np.arange(500), x, [{"even": bool(i % 2 == 0)} for i in range(500)])
    path = str(tmp_path / "m.idx")
    index.save_mapped(path)
    for verify in (True, False):
        mapped = kind.open_mmap(path, verify_checksum=verify)
        assert mapped.is_mapped and not index.is_mapped and len(mapped) == 500
        for q in x[:20]:
            for f in (None, {"even": True}):
                a, b = index.search(q, 5, filter=f), mapped.search(q, 5, filter=f)
                assert a[0].tolist() == b[0].tolist() and a[1].tolist() == b[1].tolist()
        with pytest.raises(RuntimeError, match="read-only"):
            mapped.add(1000, x[0])
        with pytest.raises(RuntimeError, match="read-only"):
            mapped.remove(1)
        del mapped
    changed = kind.load(path)  # into memory: can change
    assert not changed.is_mapped
    changed.add(1000, x[0])
    assert len(changed) == 501
    # A file of save() is refused, with what to do; a damaged one too, unless told not to look.
    index.save(str(tmp_path / "plain.idx"))
    with pytest.raises(h.FormatError, match="save_mapped"):
        kind.open_mmap(str(tmp_path / "plain.idx"))
    data = bytearray((tmp_path / "m.idx").read_bytes())
    data[-3] ^= 1
    (tmp_path / "bad.idx").write_bytes(data)
    with pytest.raises(h.FormatError):
        kind.open_mmap(str(tmp_path / "bad.idx"))
    with pytest.raises(h.FormatError):
        kind.load(str(tmp_path / "bad.idx"))
    with pytest.raises(RuntimeError):
        kind.open_mmap(str(tmp_path / "none.idx"))


def test_colocate_links_and_lean_originals():
    x = random_vectors(400, 16)
    plain = h.HnswIndex(16, h.Metric.L2)
    params = h.HnswParams()
    params.colocate_links = True
    together = h.HnswIndex(16, h.Metric.L2, params=params)
    plain.add(range(400), x, threads=1)
    together.add(range(400), x, threads=1)
    for q in x[:20]:
        assert plain.search(q, 5)[0].tolist() == together.search(q, 5)[0].tolist()
    before = [plain.search(q, 5)[0].tolist() for q in x[:20]]
    for on in (True, True, False):
        plain.colocate_links(on)
        assert [plain.search(q, 5)[0].tolist() for q in x[:20]] == before
    params = h.HnswParams()
    q = params.quantization
    q.codec = h.Codec.SQ8
    params.quantization = q
    with pytest.raises((ValueError, RuntimeError)):
        h.HnswIndex(16, h.Metric.L2, params=params).colocate_links()
    # Without originals kept, a cosine index gives back unit vectors.
    params = h.HnswParams()
    q = params.quantization
    q.originals = h.OriginalsKind.NONE
    params.quantization = q
    lean = h.HnswIndex(16, h.Metric.COSINE, params=params)
    lean.add(1, x[0])
    np.testing.assert_allclose(np.linalg.norm(lean.get_vector(1)), 1, rtol=1e-5)


def test_target_recall():
    x = random_vectors(2000, 24)
    index = h.HnswIndex(24, h.Metric.L2)
    index.add(range(2000), x)
    curve = index.tune_ef(10, sample=50)
    assert curve["k"] == 10 and curve["queries"] == 50 and curve["exact_truth"] is True
    efs, recalls = zip(*curve["points"])
    assert curve["ratios"] == []  # measured with real queries only
    ratios = [r for r, _ in index.tune_ef(10, queries=random_vectors(200, 24, seed=2))["ratios"]]
    assert ratios == sorted(ratios) and ratios[0] > 1
    assert list(efs) == sorted(efs) and list(recalls) == sorted(recalls)
    # Random queries are unlike stored vectors, so it is told what they are like.
    assert index.tune_ef(10, queries=random_vectors(200, 24, seed=2))["queries"] == 200
    exact = h.FlatIndex(24, h.Metric.L2)
    exact.add(range(2000), x)
    queries = random_vectors(50, 24, seed=1)
    truth = [set(exact.search(q, 10)[0].tolist()) for q in queries]
    found = [set(index.search(q, 10, target_recall=0.95)[0].tolist()) for q in queries]
    assert np.mean([len(a & b) / 10 for a, b in zip(truth, found)]) > 0.92
    assert [set(index.search(q, 10, target_recall=1.0)[0].tolist()) for q in queries] == truth
    ids, _ = index.search_batch(queries, 10, target_recall=1.0)
    assert [set(row.tolist()) for row in ids] == truth
    for bad in (0, -1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            index.search(queries[0], 10, target_recall=bad)
    with pytest.raises(ValueError):
        index.tune_ef(10, queries=x[:3, :5])
    assert h.HnswIndex(3, h.Metric.L2).tune_ef(5)["points"] == []


def test_timeouts():
    x = random_vectors(300, 8)
    for index in (h.HnswIndex(8, h.Metric.L2), h.FlatIndex(8, h.Metric.L2)):
        index.add(range(300), x)
        assert index.search(x[0], 5, timeout=60)[0][0] == 0
        assert index.search(x[0], 5, timeout=float("inf"))[0][0] == 0
        assert len(index.search(x[0], 5, timeout=0)[0]) <= 5
        assert len(index.search(x[0], 5, timeout=-1)[0]) <= 5
        with pytest.raises(ValueError):
            index.search(x[0], 5, timeout=float("nan"))


def test_probes():
    x = random_vectors(2000, 8)
    params = h.IvfParams()
    params.lists = 32
    index = h.FlatIndex(8, h.Metric.L2, ivf=params)
    index.add(range(2000), x)
    index.train_lists()
    exact = h.FlatIndex(8, h.Metric.L2)
    exact.add(range(2000), x)
    q = random_vectors(1, 8, seed=2)[0]
    assert index.search(q, 10, probes=32)[0].tolist() == exact.search(q, 10)[0].tolist()
    assert index.search(q, 10, probes=1)[1][-1] >= index.search(q, 10, probes=32)[1][-1]


# ---------------------------------------------------------------- Hamming

def test_bits_from_bytes():
    packed = np.array([[0b10000001, 0xFF], [0, 0b01000000]], dtype=np.uint8)
    bits = h.bits_from_bytes(packed)
    assert bits.shape == (2, 16) and bits.dtype == np.float32
    assert bits[0].tolist() == [1, 0, 0, 0, 0, 0, 0, 1] + [1] * 8 and bits[1].sum() == 1
    assert h.bits_from_bytes(packed[0]).shape == (16,)
    index = h.HnswIndex(16, h.Metric.HAMMING)
    index.add([1, 2], bits)
    assert index.search(bits[0], 2)[1].tolist() == [0, 9]
    for bad in (packed.astype(np.int8), packed.astype(np.float32)):
        with pytest.raises(TypeError):
            h.bits_from_bytes(bad)


# ---------------------------------------------------------------- MultiVectorIndex

def test_multivector(tmp_path):
    rng = np.random.default_rng(3)
    docs = [rng.standard_normal((int(n), 8)).astype(np.float32) for n in rng.integers(1, 9, 200)]
    index = h.MultiVectorIndex(8)
    index.add(np.arange(200), docs)
    assert len(index) == 200 and index.vectors == sum(len(d) for d in docs) and 5 in index and 200 not in index
    assert index.dim == 8 and index.metric == h.Metric.COSINE and index.ids() == list(range(200))
    for i in (0, 17, 199):
        ids, distances = index.search(docs[i], 5)
        assert ids[0] == i and list(distances) == sorted(distances)
        for j, d in zip(ids, distances):
            assert d == pytest.approx(h.maxsim_distance(docs[i], docs[int(j)]), abs=1e-4)
        assert h.maxsim(docs[i], docs[i]) == pytest.approx(len(docs[i]), rel=1e-5)
        np.testing.assert_allclose(index.get(i), docs[i], rtol=1e-6)
    query = rng.standard_normal((3, 8)).astype(np.float32)
    brute = sorted(range(200), key=lambda i: h.maxsim_distance(query, docs[i]))
    assert index.search(query, 5, per_vector=2000, rescore=200)[0].tolist() == brute[:5]
    assert index.search(query[0], 1)[0].shape == (1,)  # one vector is a query, too

    index.add(500, docs[0][0])  # a document of one vector
    assert index.get(500).shape == (1, 8) and index.get(501) is None
    assert index.upsert(500, docs[1]) is False and index.upsert(501, docs[1]) is True
    assert index.remove([500, 501, 502]) == 2 and index.remove(500) == 0
    for bad_ids, bad in ((0, docs[0]), ([300, 0], docs[:2]), ([300, 300], docs[:2]), ([300], docs[:2]), ([300, 301], [docs[0], docs[0][:, :4]]),
                         (300, np.empty((0, 8))), (300, np.full((1, 8), np.nan))):
        with pytest.raises(ValueError):
            index.add(bad_ids, bad)
        assert len(index) == 200 and 300 not in index
    with pytest.raises(ValueError):
        index.search(docs[0][:, :4], 5)
    with pytest.raises(ValueError):
        h.maxsim(docs[0], docs[0][:, :4])

    path = str(tmp_path / "docs.mv")
    index.remove(range(100))
    index.upkeep()
    index.rebuild()
    index.save(path)
    again = h.MultiVectorIndex.load(path)
    assert again.search(docs[150], 3)[0].tolist() == index.search(docs[150], 3)[0].tolist() and len(again) == 100
    assert again.health(recall_sample=20)["recall"] > 0.8


# ---------------------------------------------------------------- named vectors

def test_named_vectors(tmp_path):
    fields = {"title": 4, "image": {"dim": 3, "metric": "l2"}, "tokens": {"dim": 2, "multi": True}}
    c = h.Collection(2, vectors=fields)
    assert [(f.name, f.dim, f.metric, f.multi) for f in c.options.vectors] == [
        ("title", 4, h.Metric.COSINE, False), ("image", 3, h.Metric.L2, False), ("tokens", 2, h.Metric.COSINE, True)]
    c.add(1, [1, 0], "red shoes", vectors={"title": [1, 0, 0, 0], "tokens": [[1, 0], [0, 1]]})
    c.add(2, [0, 1], "blue hat", vectors={"title": [0, 1, 0, 0], "image": [5, 5, 5]})
    assert c.upsert(3, text="only words", vectors={"title": None}) is True
    d = c.get(1)
    assert set(d["vectors"]) == {"title", "tokens"} and d["vectors"]["tokens"].shape == (2, 2) and d["vectors"]["title"].shape == (4,)
    assert c.get(3)["vectors"] == {}
    hits = c.search(vectors={"title": [1, 0.1, 0, 0]}, k=5)
    assert [x["id"] for x in hits] == [1, 2] and hits[0]["vectors"]["title"][0] == 1
    assert c.search(vectors={"tokens": [[0, 1], [1, 0]]})[0]["id"] == 1
    assert c.search(vectors={"image": [5, 5, 4]})[0]["vectors"]["image"] == (1, 1.0)
    both = c.search([1, 0], vectors={"title": [0, 1, 0, 0]}, vector_weights={"title": 50}, k=2)
    assert both[0]["id"] == 2
    assert "vectors" not in c.search([1, 0])[0]
    groups = c.search_groups(vectors={"title": [1, 0, 0, 0]}, group_by="nothing")
    assert groups == [] or isinstance(groups, list)
    for bad in ({"nope": [1]}, {"title": [1, 2]}, {"tokens": [[1, 2, 3]]}, {"title": [[1, 0, 0, 0], [0, 1, 0, 0]]}):
        with pytest.raises(ValueError):
            c.add(9, [1, 0], vectors=bad)
        with pytest.raises(ValueError):
            c.search(vectors=bad)
    assert 9 not in c
    with pytest.raises(TypeError):
        c._core.add(9, vectors=[1, 2])

    # Many at once: a column per name, with None where a document has none.
    n = 50
    titles = random_vectors(n, 4)
    added = c.upsert_many(range(100, 100 + n), vectors=random_vectors(n, 2), named={"title": titles, "tokens": [None if i % 2 else [[1, i]] for i in range(n)]})
    assert added == n and np.allclose(c.get(110)["vectors"]["title"], titles[10]) and "tokens" not in c.get(111)["vectors"]
    with pytest.raises(ValueError, match="entries for"):
        c.upsert_many([1, 2], named={"title": titles[:1]})
    assert next(iter(c.scan(limit=1)[0]))["vectors"]["title"].shape == (4,)
    assert "vectors" not in c.scan(limit=1, with_vectors=False)[0][0]

    c.save(str(tmp_path / "c.col"))
    again = h.Collection.load(str(tmp_path / "c.col"))
    assert again.options.vectors[2].multi and again.search(vectors={"title": titles[7]})[0]["id"] == 107
    for bad in ({"a": {"dim": 2, "metric": "nope"}}, {"a": {"dims": 2}}, {"a": 0}, [{"name": "a", "dim": 2}, {"name": "a", "dim": 2}]):
        with pytest.raises((ValueError, KeyError)):
            h.Collection(2, vectors=bad)
    assert h.Collection(vectors=[h.VectorField("only", 3)], text=False).options.vectors[0].name == "only"


def test_named_vectors_through_arrow_and_pandas(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    fields = {"title": 4, "tokens": {"dim": 2, "multi": True}}
    c = h.Collection(2, vectors=fields, string_ids=True)
    c.upsert("a", [1, 0], "x", metadata={"n": 1}, vectors={"title": [1, 2, 3, 4], "tokens": [[1, 0], [0, 1]]})
    c.upsert("b", [0, 1], "y", metadata={"n": 2}, vectors={"title": [4, 3, 2, 1]})
    c.upsert("c", [0, 1], "z", metadata={"n": 3})
    c.write_parquet(str(tmp_path / "p.parquet"))
    p = h.Collection(2, vectors=fields, string_ids=True)
    assert p.upsert_parquet(str(tmp_path / "p.parquet")) == 3
    f = h.Collection(2, vectors=fields, string_ids=True)
    df = c.to_pandas()
    assert f.upsert_dataframe(df, id_column="key" if "key" in df else None, vector_column="vector", vectors_column="vectors", text_column="text", metadata_columns=["n"]) == 3
    for other in (p, f):
        for key in "abc":
            x, y = c.get(key), other.get(key)
            assert x["text"] == y["text"] and x["metadata"] == y["metadata"] and set(x["vectors"]) == set(y["vectors"])
            for name in x["vectors"]:
                np.testing.assert_allclose(x["vectors"][name], y["vectors"][name])


# ---------------------------------------------------------------- tenants

def test_tenants(tmp_path):
    c = h.Collection(2, path=str(tmp_path / "t"), tenant_field="who", string_ids=True)
    ann, bob = c.tenant("ann"), c.tenant("bob")
    ann.upsert("1", [1, 0], "ann's red shoes", metadata={"n": 1})
    bob.upsert("1", [1, 0], "bob's red hat", metadata={"n": 1})
    bob.upsert_many(["2", "3"], [[0, 1], [1, 1]], ["blue", "green"], metadata=[{"n": 2}, {"n": 3}])
    assert c.tenants() == {"ann": 1, "bob": 3} and len(c) == 4 and len(ann) == 1 and "3" not in ann and "3" in bob
    assert ann.get("1")["text"] == "ann's red shoes" and bob.get("1")["metadata"] == {"n": 1, "who": "bob"} and ann.get("2") is None
    assert [x["key"] for x in ann.search([1, 0], "red", k=5)] == ["1"]
    assert [x["key"] for x in c.search([0, 1], tenant="bob", k=1)] == ["2"] and [x["key"] for x in bob.search([0, 1], k=1, tenant="bob")] == ["2"]
    assert len(c.search([1, 0], all_tenants=True, k=10)) == 4 and c.search([1, 0], tenant="nobody") == []
    assert len(c.search_groups([1, 0], group_by="n", all_tenants=True)) == 3 and len(bob.search_groups([1, 0], group_by="n")) == 3
    assert {x["key"] for x in bob.recommend(["1"], k=5)} == {"2", "3"}
    for wrong in (lambda: c.search([1, 0]), lambda: ann.search([1, 0], tenant="bob"), lambda: ann.search([1, 0], all_tenants=True),
                  lambda: c.search([1, 0], tenant="ann", all_tenants=True), lambda: c.tenant(""), lambda: c.upsert("9", [1, 0]),
                  lambda: ann.upsert("9", [1, 0], metadata={"who": "bob"}), lambda: ann.facets(["n"], filter={"n": 1}, ids=[1])):
        with pytest.raises(ValueError):
            wrong()
    assert "ann" in repr(ann) and ann.schema() == c.schema()
    assert bob.count_where({"n": {"$gte": 2}}) == 2 and ann.count_where({"n": {"$gte": 2}}) == 0
    assert bob.set_metadata("2", {"n": 7}) is True and ann.set_metadata("2", {"n": 7}) is False and bob.get("2")["metadata"]["n"] == 7
    assert ann.set_metadata_where(None, {"n": 9}) == 1 and bob.count_where({"n": 9}) == 0
    assert set(bob.facets(["n"])) == {"n"} and bob.facets(["n"]) != ann.facets(["n"])
    assert bob.facets(["n"], ids=[bob.id_of("2"), ann.id_of("1")]) == c.facets(["n"], ids=[bob.id_of("2")])
    assert [d["key"] for d in ann.documents()] == ["1"]
    assert ann.remove("2") == 0 and bob.remove("3") == 1 and bob.remove_where({"n": 1}) == 1
    assert bob.clear() == 1 and c.tenants() == {"ann": 1}
    c.close()
    with pytest.raises(ValueError, match="closed"):
        ann.search([1, 0])
    with h.Collection(2, path=str(tmp_path / "t"), tenant_field="who", string_ids=True) as c:
        assert c.tenants() == {"ann": 1}
    with pytest.raises((ValueError, RuntimeError)):
        h.Collection(2).tenant("a")


def test_tenant_handle_keeps_its_collection_alive():
    def make():
        c = h.Collection(2, tenant_field="who")
        c.tenant("a").add(1, [1, 0])
        return c.tenant("a"), c._core._tenant("a")
    handle, raw = make()
    gc.collect()
    assert len(handle) == 1 and handle.search([1, 0])[0]["id"] == 1 and len(raw) == 1


def test_rebuild():
    c = h.Collection(8)
    x = random_vectors(300, 8)
    c.upsert_many(range(300), x, [f"text {i}" for i in range(300)])
    c.remove(range(100))
    r = c.rebuild()
    assert r["kept"] == 200 and c.search(x[150])[0]["id"] == 150 and c.search(text="text 150")[0]["id"] == 150
    assert c.rebuild(retrain=False)["kept"] == 200


# ---------------------------------------------------------------- filters

def test_dict_filters():
    c = h.Collection(1, text=False)
    rows = [{"n": 1, "lang": "en", "tags": ["a", "b"], "ok": True}, {"n": 2, "lang": "de", "tags": ["b"], "ok": False}, {"n": 3, "f": 0.5}, {}]
    for i, md in enumerate(rows):
        c.add(i, [1], metadata=md)

    def ids(f):
        return sorted(x["id"] for x in c.search([1], k=10, filter=f))
    for f, expected in [
        ({}, [0, 1, 2, 3]), (None, [0, 1, 2, 3]), ({"n": 1}, [0]), ({"n": [1, 3]}, [0, 2]), ({"n": (1, 3)}, [0, 2]), ({"n": {1, 3}}, [0, 2]), ({"n": []}, []),
        ({"n": {"$eq": 2}}, [1]), ({"n": {"$ne": 2}}, [0, 2]), ({"n": {"$gt": 1}}, [1, 2]), ({"n": {"$gte": 1, "$lt": 3}}, [0, 1]), ({"n": {"$lte": 1}}, [0]),
        ({"n": {"$in": [2, 9]}}, [1]), ({"n": {"$nin": [2]}}, [0, 2]), ({"lang": {"$in": ["en"]}}, [0]), ({"lang": {"$exists": True}}, [0, 1]),
        ({"lang": {"$exists": False}}, [2, 3]), ({"tags": {"$has": "b"}}, [0, 1]), ({"tags": {"$has": ["a", "b"]}}, [0]), ({"tags": {"$has_any": ["a", "z"]}}, [0]),
        ({"tags": {"$has_all": ["a", "b"]}}, [0]), ({"$or": [{"n": 1}, {"lang": "de"}]}, [0, 1]), ({"$and": [{"n": {"$gt": 1}}, {"lang": "de"}]}, [1]),
        ({"$not": {"n": 1}}, [1, 2, 3]), ({"$or": [{"n": 1}, {"n": 2}], "ok": True}, [0]), ({"n": np.int64(1)}, [0]), ({"n": {"$in": np.array([1, 2])}}, [0, 1]),
        ({"ok": {"$ne": True}}, [1]), ({"f": {"$lt": 1}}, [2]), ({"$or": [h.Filter.eq("n", 1), {"n": 3}]}, [0, 2]),
    ]:
        assert ids(f) == expected, f
    for bad in ({"n": {}}, {"n": {"$near": 1}}, {"$nor": [{"n": 1}]}, {"$or": []}, {"$or": [None]}, {"$not": None}):
        with pytest.raises(ValueError):
            h.as_filter(bad)
    for bad in ({"n": None}, {"n": {"$in": "abc"}}, {"n": {"$in": 5}}, {"n": {"$exists": 1}}, {"$or": {"n": 1}}, {"tags": {"$has": 3}}, {"n": object()}, "n = 1", [1]):
        with pytest.raises(TypeError):
            h.as_filter(bad)
    with pytest.raises(ValueError, match="64 bits"):
        h.as_filter({"n": 1 << 70})
    with pytest.raises(ValueError, match="64 bits"):
        h.as_filter({"n": [1, 1 << 70]})
    with pytest.raises(ValueError, match="64 bits"):
        c.add(9, [1], metadata={"n": -(1 << 70)})


def test_dict_filters_with_dates():
    c = h.Collection(1, text=False)
    day = datetime.datetime(2024, 5, 1, tzinfo=datetime.timezone.utc)
    for i in range(3):
        c.add(i, [1], metadata={"at": h.to_ms(day + datetime.timedelta(days=i))})
    assert c.count_where({"at": {"$gt": day}}) == 2 and c.count_where({"at": day}) == 1 and c.count_where({"at": {"$in": [day]}}) == 1


def test_set_metadata_clears_with_none():
    c = h.Collection(1, text=False)
    c.add(1, [1], metadata={"a": 1, "b": "x"})
    assert c.set_metadata(1, {"a": None, "b": np.str_("y")}) and c.get(1)["metadata"] == {"b": "y"}


# ---------------------------------------------------------------- observability

def test_metrics_and_event_log():
    m, log = h.Metrics(), h.EventLog(slow_search_ms=0, slow_change_ms=0, capacity=5)
    c = h.Collection(4)
    c.observe(m, log, name="docs", recall_every=1)
    x = random_vectors(50, 4)
    c.upsert_many(range(50), x, ["words"] * 50)
    for q in x[:3]:
        c.search(q, "words")
    text = m.prometheus()
    assert 'index="docs"' in text and "hnsw_lite_searches_total" in text
    assert json.loads(m.otlp_json({"service.name": "test"}))["resourceMetrics"]
    lines = log.drain()
    assert 1 <= len(lines) <= 5 and all(isinstance(x, dict) for x in lines) and log.drain() == []
    for _ in range(9):
        c.search(x[0])
    assert log.dropped >= 4 and len(log.drain()) == 5
    c.observe()  # nobody any more
    c.search(x[0])
    assert log.drain() == []
    m.add("mine_total", 2, kind="a")
    m.set("level", 1.5)
    assert m.value("mine_total", kind="a") == 2 and m.value("level") == 1.5 and m.value("nothing") == 0
    m.clear()
    assert m.value("level") == 0
    for index in (h.HnswIndex(4, h.Metric.L2), h.FlatIndex(4, h.Metric.L2), h.MultiVectorIndex(4)):
        index.observe(m, name="i", recall_every=0)
        index.add(1, x[0])
        index.search(x[0], 1)
        index.observe(None)
    assert m.prometheus().count("hnsw_lite_searches_total{") >= 3
    for bad in ((lambda: c.observe(print)), (lambda: c.observe("x"))):
        with pytest.raises(TypeError):
            bad()
    with pytest.raises(ValueError):
        c.observe(m, recall_every=-1)
    for kw in ({"capacity": 0}, {"slow_search_ms": -1}, {"slow_change_ms": float("nan")}):
        with pytest.raises(ValueError):
            h.EventLog(**kw)


def test_observing_from_many_threads():
    m, log = h.Metrics(), h.EventLog(slow_search_ms=0, capacity=100)
    c = h.Collection(4, text=False)
    c.observe(m, log, name="t")
    x = random_vectors(400, 4)
    errors = []

    def work(t):
        try:
            for i in range(100):
                c.upsert(t * 100 + i, x[t * 100 + i])
                c.search(x[i])
                if i % 10 == 0:
                    log.drain(), m.prometheus()
        except Exception as e:  # pragma: no cover
            errors.append(e)
    threads = [threading.Thread(target=work, args=(t,)) for t in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(c) == 400


# ---------------------------------------------------------------- the server

def ask(url, method="GET", body=None, key=None):
    request = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    if key:
        request.add_header("Authorization", "Bearer " + key)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server(tmp_path):
    c = h.Collection(2, string_ids=True)
    c.upsert("a", [1, 0], "red shoes")
    with h.Server(str(tmp_path / "data"), port=0, api_key="k") as server:
        server.add("mine", c)
        assert server.port > 0 and server.url.endswith(str(server.port)) and server.collections() == ["mine"]
        assert ask(server.url + "/collections")[0] == 401
        status, body = ask(server.url + "/collections/mine/search", "POST", {"vector": [1, 0], "k": 1}, "k")
        assert status == 200 and json.loads(body)["hits"][0]["key"] == "a"
        c.upsert("b", [0, 1])  # still usable here, while it is served
        assert ask(server.url + "/collections/mine/documents/b", key="k")[0] == 200
        assert ask(server.url + "/collections/new", "PUT", {"dim": 2}, "k")[0] == 201 and sorted(server.collections()) == ["mine", "new"]
        assert "hnsw_lite" in server.metrics.prometheus()
        with pytest.raises(ValueError):
            server.add("mine", c)
        with pytest.raises(ValueError):
            server.add("Bad Name", c)
        c.close()  # served until the server goes
        assert ask(server.url + "/collections/mine/documents/a", key="k")[0] == 200
    server.stop()
    with pytest.raises(ValueError, match="stopped"):
        server.collections()
    with h.Server(str(tmp_path / "data"), port=0, api_key="k") as server:
        assert server.collections() == ["new"]
    with pytest.raises(ValueError):
        h.Server(host="0.0.0.0", port=0)
    server = h.Server(port=0)  # never started
    del server
    gc.collect()


# ---------------------------------------------------------------- files of vectors

def test_files_of_vectors(tmp_path):
    x = random_vectors(20, 5)
    for name in ("a.fvecs", "a.fbin"):
        path = tmp_path / name
        importers.write_vectors(path, x)
        np.testing.assert_array_equal(importers.read_vectors(path), x)
        np.testing.assert_array_equal(importers.read_vectors(str(path), limit=3, first=4), x[4:7])
        assert importers.read_vectors(path, first=20).shape[0] == 0
    rows = np.arange(12).reshape(3, 4)
    importers.write_ivecs(tmp_path / "t.ivecs", rows)
    np.testing.assert_array_equal(importers.read_ivecs(tmp_path / "t.ivecs"), rows)
    for bad in (lambda: importers.write_vectors(tmp_path / "a.txt", x), lambda: importers.write_vectors(tmp_path / "b.fvecs", x[0]),
                lambda: importers.write_ivecs(tmp_path / "b.ivecs", rows * 1.5), lambda: importers.write_ivecs(tmp_path / "b.ivecs", rows + (1 << 40)),
                lambda: importers.read_vectors(tmp_path / "a.txt")):
        with pytest.raises(ValueError):
            bad()
    (tmp_path / "cut.fvecs").write_bytes((tmp_path / "a.fvecs").read_bytes()[:-3])
    with pytest.raises(RuntimeError):
        importers.read_vectors(tmp_path / "cut.fvecs")
    with pytest.raises(RuntimeError):
        importers.read_vectors(tmp_path / "none.fvecs")


def test_everything_exported_exists():
    for name in h.__all__:
        assert hasattr(h, name), name


def test_ids_on_both_sides_of_two_to_the_63():
    c = h.Collection(1, text=False)
    ids = [5, (1 << 63) + 5, (1 << 64) - 2]
    assert c.upsert_many(ids, [[1], [2], [3]]) == 3 and all(i in c for i in ids)
    assert len(c.recommend(ids[:2], k=5)) == 1 and c.remove(ids[:2]) == 2 and len(c) == 1
    index = h.HnswIndex(1, h.Metric.L2)
    index.add(tuple(ids), [[1], [2], [3]])
    assert sorted(index.search([1], 3)[0].tolist()) == ids and index.remove(ids) == 3
    for bad, error in (([1, 1 << 64], ValueError), ([1 << 63, -1], ValueError), ([1.0, 2.0], TypeError), ([1, None], TypeError), (["a"], TypeError)):
        with pytest.raises(error):
            index.add(bad, [[1]] * len(bad))
