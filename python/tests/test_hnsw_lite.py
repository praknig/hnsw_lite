"""Tests of the Python bindings: conversions, indexes, filters, collections, pandas."""
import datetime
import gc
import os
import signal
import sys
import threading

import numpy as np
import pytest

import hnsw_lite_lib as hl

pd = pytest.importorskip("pandas")
rng = np.random.default_rng(1)


def brute_force(data, query, k):
    d = ((data - query) ** 2).sum(axis=1)
    return np.argsort(d, kind="stable")[:k]


# ---------------------------------------------------------------- conversions

def test_any_float_dtype_and_layout_is_accepted():
    idx = hl.HnswIndex(8, hl.Metric.L2)
    data = rng.random((40, 8))
    idx.add(np.arange(0, 10), data[:10])                           # float64
    idx.add(np.arange(10, 20), data[10:20].astype(np.float16))     # float16
    idx.add(np.arange(20, 30), np.asfortranarray(data[20:30]))     # Fortran order
    idx.add(np.arange(30, 40), data[30:40][:, ::-1][:, ::-1])      # a non-contiguous view
    idx.add(np.uint64(40), list(data[0]))                          # one vector as a list, a NumPy id
    assert len(idx) == 41
    np.testing.assert_allclose(idx.get_vector(25), data[25].astype(np.float32))


def test_shapes_and_values_are_checked():
    idx = hl.HnswIndex(4, hl.Metric.L2)
    with pytest.raises(ValueError, match="dimensions"):
        idx.add([1, 2], np.zeros((2, 5)))
    with pytest.raises(ValueError):
        idx.add([1, 2, 3], np.zeros((2, 4)))                        # ids and vectors differ
    with pytest.raises(ValueError):
        idx.add([1], np.zeros((1, 2, 4)))                           # 3-D
    with pytest.raises(ValueError):
        idx.add([1], np.array([[1, np.nan, 0, 0]]))
    with pytest.raises(ValueError):
        idx.search(np.zeros((2, 4)), k=1)                           # a 2-D query to search()
    with pytest.raises(ValueError):                                 # as NumPy reports it
        idx.add([1], [["a", "b", "c", "d"]])
    assert len(idx) == 0                                            # nothing added by failed calls


def test_ids_are_checked_never_wrapped():
    # Found while documenting: NumPy's cast to uint64 turned -3 into 2**64 - 3.
    idx = hl.HnswIndex(2, hl.Metric.L2)
    for bad in (-1, [-1, 2], np.array([-3]), np.array([5, -1], dtype=np.int32)):
        with pytest.raises(ValueError, match="non-negative"):
            idx.add(bad, np.zeros((np.atleast_1d(bad).size, 2)))
    for bad in (1.5, np.array([1.0, 2.0]), ["a"], True):
        with pytest.raises(TypeError):
            idx.add(bad, np.zeros((np.atleast_1d(np.asarray(bad, dtype=object)).size, 2)))
    with pytest.raises(ValueError):
        idx.remove(np.array([-1]))
    assert len(idx) == 0
    big = np.array([2**63 + 5], dtype=np.uint64)                  # the full unsigned range works
    idx.add(big, np.zeros((1, 2)))
    assert int(big[0]) in idx and idx.search([0, 0], k=1)[0][0] == big[0]
    c = hl.Collection(dim=2, metric="l2", maintenance="manual")
    for call in (lambda: c.add(-1, vector=[0, 0]), lambda: c.upsert_many(np.array([-2]), np.zeros((1, 2))),
                 lambda: c.get(-1), lambda: c.remove([-4])):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(TypeError):
        c.add(1.0, vector=[0, 0])


def test_metadata_types_round_trip():
    idx = hl.FlatIndex(2, hl.Metric.L2)
    md = {"i": 7, "f": 2.5, "b": True, "s": "word", "t": ["a", "b"], "n": np.int32(3), "g": np.float64(1.5), "bb": np.bool_(False)}
    idx.add(1, [0, 0], metadata=md)
    got = idx.get_metadata(1)
    assert got == {"i": 7, "f": 2.5, "b": True, "s": "word", "t": ["a", "b"], "n": 3, "g": 1.5, "bb": False}
    assert type(got["b"]) is bool and type(got["i"]) is int
    assert idx.set_metadata(1, {"i": None, "s": "new"}) and idx.get_metadata(1).get("i") is None and idx.get_metadata(1)["s"] == "new"
    with pytest.raises(TypeError):
        idx.set_metadata(1, {"bad": object()})
    with pytest.raises(TypeError):
        idx.set_metadata(1, {"tags": ["ok", 3]})
    with pytest.raises(ValueError):
        idx.set_metadata(1, {"f": "now a string"})                  # a field keeps its type


# ---------------------------------------------------------------- filters

def test_filters():
    idx = hl.FlatIndex(2, hl.Metric.L2)
    for i in range(100):
        idx.add(i, [i, 0], metadata={"n": i, "x": i / 10, "even": i % 2 == 0, "c": "abc"[i % 3], "t": ["t%d" % (i % 4)]})
    F = hl.Filter
    count = idx.count_where
    assert count(F.eq("n", 5)) == 1 and count(F.ne("c", "a")) == 66 and count(F.lt("n", 10)) == 10 and count(F.le("n", 10)) == 11
    assert count(F.gt("x", 9.5)) == 4 and count(F.ge("n", np.int64(95))) == 5 and count(F.between("n", 10, 19)) == 10
    assert count(F.between("x", 1.0, 1.95)) == 10 and count(F.in_("c", ["a", "b"])) == 67 and count(F.in_("n", [1, 2, 300])) == 2
    assert count(F.in_("x", [0.5, 1])) == 2 and count(F.in_("even", [True])) == 50 and count(F.in_("n", [])) == 0
    assert count(F.has_tag("t", "t1")) == 25 and count(F.has_any_tag("t", ["t1", "t2"])) == 50 and count(F.has_all_tags("t", ["t1"])) == 25
    assert count(F.exists("n")) == 100 and count(F.all()) == 100 and F.all().is_all()
    assert count(F.eq("even", True) & F.lt("n", 10)) == 5 and count(F.eq("n", 1) | F.eq("n", 2)) == 2 and count(~F.lt("n", 90)) == 10
    assert count(hl.as_filter({"c": "a", "n": [0, 3, 4]})) == 2 and hl.as_filter(None) is None
    # NumPy arrays as value lists, NumPy booleans included (a NumPy bool_ was taken for a number)
    assert count(F.in_("even", np.array([True]))) == 50 and count(F.in_("n", np.array([1, 2], dtype=np.int32))) == 2
    assert count(F.in_("c", np.array(["a"]))) == 34 and count(F.in_("x", np.array([0.5]))) == 1
    with pytest.raises(TypeError):
        F.eq("n", [1, 2])
    with pytest.raises(TypeError):
        F.between("n", True, 3)
    with pytest.raises(TypeError):
        hl.as_filter(42)


# ---------------------------------------------------------------- indexes

def test_hnsw_search_matches_brute_force():
    data = rng.random((2000, 16)).astype(np.float32)
    idx = hl.HnswIndex(16, hl.Metric.L2)
    idx.add(np.arange(2000), data, threads=2)
    recall = 0
    for q in data[:50]:
        ids, dist = idx.search(q, k=10, ef=128)
        recall += len(set(ids) & set(brute_force(data, q, 10)))
        assert np.all(np.diff(dist) >= 0) and ids.dtype == np.uint64 and dist.dtype == np.float32
    assert recall / 500 >= 0.98
    I, D = idx.search_batch(data[:20], k=10, ef=128, threads=2)
    for row, q in enumerate(data[:20]):
        np.testing.assert_array_equal(I[row], idx.search(q, k=10, ef=128)[0])


def test_flat_is_exact_and_pads_missing_results():
    data = rng.random((300, 8)).astype(np.float32)
    idx = hl.FlatIndex(8, hl.Metric.L2)
    idx.add(np.arange(300), data, metadata=[{"g": i % 3} for i in range(300)])
    for q in data[:10]:
        np.testing.assert_array_equal(idx.search(q, k=7)[0], brute_force(data, q, 7))
    I, D = idx.search_batch(data[:2], k=150, filter=hl.Filter.eq("g", 0))    # 100 match: 50 padded
    assert I.shape == (2, 150) and np.all(I[:, 100:] == hl.MISSING_ID) and np.all(np.isinf(D[:, 100:])) and np.all(I[:, :100] % 3 == 0)


def test_changes_save_load_and_durability(tmp_path):
    data = rng.random((200, 8)).astype(np.float32)
    idx = hl.HnswIndex(8, hl.Metric.COSINE)
    idx.add(np.arange(200), data, metadata=[{"g": i % 4} for i in range(200)])
    assert idx.remove(5) == 1 and idx.remove([6, 7, 9999]) == 2 and 5 not in idx and len(idx) == 197
    assert idx.update(8, data[0]) and not idx.update(9999, data[0]) and idx.upsert(500, data[1]) and not idx.upsert(500, data[2])
    threes = idx.count_where(hl.Filter.eq("g", 3))
    assert threes > 0 and idx.remove_where(hl.Filter.eq("g", 3)) == threes and idx.count_where(hl.Filter.eq("g", 3)) == 0
    ids, _ = idx.search_by_id(10, k=5)
    assert 10 not in ids and idx.search_by_id(99999) is None
    h = idx.health(recall_sample=20)
    assert h["live"] == len(idx) and 0 <= h["recall"] <= 1
    # Removals can leave a vector unreachable (found on a CI runner whose SIMD kernel
    # built a slightly different graph): upkeep's guarantee is that none stays so.
    up = idx.upkeep()
    assert set(up) == {"nodes_repaired", "reconnected", "complete"} and up["complete"]
    assert idx.health(recall_sample=0)["unreachable"] == 0
    path = str(tmp_path / "i.idx")
    idx.save(path)
    loaded = hl.HnswIndex.load(path)
    assert len(loaded) == len(idx) and np.array_equal(loaded.search(data[3], k=5)[0], idx.search(data[3], k=5)[0])
    with open(path, "r+b") as f:
        f.seek(100)
        f.write(b"\xff\xff\xff")
    with pytest.raises(hl.FormatError):
        hl.HnswIndex.load(path)
    with pytest.raises(RuntimeError):
        hl.HnswIndex.load(str(tmp_path / "missing.idx"))
    d = hl.HnswIndex.open_durable(str(tmp_path / "d"), 8, hl.Metric.L2)
    d.add(np.arange(10), data[:10])
    assert d.durable and d.checkpoint() > 0
    del d
    assert len(hl.HnswIndex.open_durable(str(tmp_path / "d"), 8, hl.Metric.L2)) == 10


def test_searches_run_in_parallel_threads():
    data = rng.random((3000, 32)).astype(np.float32)
    idx = hl.HnswIndex(32, hl.Metric.L2)
    idx.add(np.arange(3000), data)
    expected = [idx.search(q, k=5)[0] for q in data[:40]]
    errors = []

    def worker():
        for q, want in zip(data[:40], expected):
            if not np.array_equal(idx.search(q, k=5)[0], want):
                errors.append(1)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# ---------------------------------------------------------------- collections

def make_collection(**kw):
    kw.setdefault("maintenance", "manual")
    return hl.Collection(dim=8, metric="l2", **kw)


def test_collection_parts_search_and_fusion():
    data = rng.random((300, 8)).astype(np.float32)
    c = make_collection(sparse=True)
    c.upsert_many(np.arange(300), data, texts=[f"doc {i} {'rare' if i == 42 else 'common'}" for i in range(300)],
                  sparse=[{i % 10: 1.0} for i in range(300)], metadata=[{"g": i % 3} for i in range(300)])
    assert len(c) == 300 and 42 in c
    by_text = c.search(text="rare", k=3)
    assert by_text[0]["id"] == 42 and by_text[0]["text_rank"] == 1 and by_text[0]["vector_rank"] is None
    by_vector = c.search(vector=data[5], k=3)
    assert by_vector[0]["id"] == 5 and by_vector[0]["vector_distance"] == pytest.approx(0.0, abs=1e-5)
    by_sparse = c.search(sparse=([4], [1.0]), k=50)
    assert all(h["id"] % 10 == 4 for h in by_sparse)
    hybrid = c.search(vector=data[42], text="rare", k=5, filter={"g": 0}, with_metadata=True, with_text=True)
    assert hybrid[0]["id"] == 42 and hybrid[0]["metadata"] == {"g": 0} and "rare" in hybrid[0]["text"]
    # Sparse terms are checked, never wrapped around (a NumPy cast turned -1 into 4294967295).
    for bad in ({-1: 1.0}, {2**32: 1.0}, (np.array([-1]), [1.0]), (np.array([2**32], dtype=np.uint64), [1.0])):
        with pytest.raises(ValueError, match=r"\[0, 2\*\*32\)"):
            c.upsert(900, sparse=bad)
    for bad in ({1.5: 1.0}, (np.array([1.0]), [1.0])):
        with pytest.raises(TypeError):
            c.upsert(900, sparse=bad)
    assert 900 not in c and c.upsert(900, sparse=(np.array([2**32 - 1], dtype=np.uint64), [1.0])) and c.upsert(901, sparse={np.int64(3): 0.5})
    weighted = c.search(vector=data[1], text="rare", k=3, fusion="weighted", text_weight=0)
    assert weighted[0]["id"] == 1
    with pytest.raises(ValueError):
        c.search(k=3)                                     # no query part
    with pytest.raises(ValueError):
        c.search(vector=data[0], fusion="nope")
    with pytest.raises(ValueError):
        c.add(1, vector=data[1])                          # duplicate


def test_collection_dataframes():
    n = 120
    df = pd.DataFrame({
        "emb": list(rng.random((n, 8)).astype(np.float32)),
        "body": [f"text {i}" if i % 10 else None for i in range(n)],
        "lang": ["en" if i % 2 else "de" for i in range(n)],
        "year": [2020 + i % 5 for i in range(n)],
        "rating": [i / 10 if i % 4 else np.nan for i in range(n)],
        "tags": [["a", "b"] if i % 3 == 0 else ["c"] for i in range(n)],
        "flag": pd.array([True if i % 5 else pd.NA for i in range(n)], dtype="boolean"),
        "score": np.arange(n, dtype=np.float64),        # collides with the hit's score column
    }, index=pd.Index(np.arange(1000, 1000 + n), name="doc_id"))
    c = make_collection()
    assert c.upsert_dataframe(df, vector_column="emb", text_column="body") == n
    r = c.get(1004)                                       # rating NaN and flag NA left out
    assert r["metadata"] == {"lang": "de", "year": 2024, "tags": ["c"], "flag": True, "score": 4.0} and r["text"] == "text 4"
    assert "flag" not in c.get(1005)["metadata"] and "rating" not in c.get(1004)["metadata"]  # pd.NA and NaN left out
    assert c.get(1000)["text"] == "" and c.get(1003)["metadata"]["tags"] == ["a", "b"] and c.get(1001)["metadata"]["flag"] is True
    out = c.search(vector=df["emb"].iloc[7], text="text", k=5, filter={"lang": "en"}, as_dataframe=True)
    assert list(out.columns[:8]) == ["id", "score", "vector_rank", "text_rank", "sparse_rank", "vector_distance", "text_score", "sparse_score"]
    assert "metadata_score" in out.columns and "lang" in out.columns and (out["lang"] == "en").all()
    assert out["vector_rank"].dtype == "Int64" and out["id"].iloc[0] == 1007
    empty = c.search(vector=df["emb"].iloc[0], k=5, filter={"lang": "fr"}, as_dataframe=True)
    assert len(empty) == 0 and "id" in empty.columns
    assert c.upsert_dataframe(df.iloc[:0], vector_column="emb") == 0


def test_collection_lifetime_durability_and_maintenance(tmp_path):
    path = str(tmp_path / "c.db")
    data = rng.random((50, 8)).astype(np.float32)
    with make_collection(path=path) as c:
        c.upsert_many(np.arange(50), data)
        with pytest.raises(RuntimeError):
            make_collection(path=path)                      # locked while open
        assert c.durable and c.remove_where({"x": 1}) == 0 and c.set_metadata_where({"x": 1}, {"y": 2}) == 0
        assert c.set_metadata(3, {"note": "hi"}) and c.get(3)["metadata"] == {"note": "hi"}
        st = c.maintenance_status()
        assert st["log_records"] > 0
        report = c.maintain()
        assert isinstance(report["notes"], list) and report["error"] == ""
        c.set_maintenance("manual", checkpoint_records=10)
        assert c.maintain()["checkpointed"]
        c.set_maintenance("background", interval_ms=5)
        with pytest.raises(ValueError):
            c.set_maintenance("manual", nonsense=1)
    with pytest.raises(ValueError):
        len(c)                                              # closed
    assert repr(c) == "<hnsw_lite_lib.Collection (closed)>"
    with make_collection(path=path) as again:              # the lock was released on close
        assert len(again) == 50 and again.get(3)["metadata"] == {"note": "hi"}
        again.save(str(tmp_path / "copy.col"))
    copy = hl.Collection.load(str(tmp_path / "copy.col"))
    assert len(copy) == 50 and not copy.durable
    with pytest.raises(ValueError):
        hl.Collection(dim=8, metric="nope")


def test_collection_timeout_and_presets():
    c = hl.Collection(dim=8, preset="low_memory", maintenance="manual")
    assert c.options.hnsw.quantization.codec == hl.Codec.SQ8 and c.options.ef == 128
    data = rng.random((500, 8)).astype(np.float32)
    c.upsert_many(np.arange(500), data, texts=["word"] * 500)
    c.search(vector=data[0], text="word", k=5, timeout=-1.0)  # already expired
    assert c.last_search_stopped_early
    c.search(vector=data[0], k=5)
    assert not c.last_search_stopped_early
    text_only = hl.Collection(dim=0, maintenance="manual", schema={"lang": "keyword"}, strict=True)
    text_only.add(1, text="hello world", metadata={"lang": "en"})
    with pytest.raises(ValueError):
        text_only.add(2, text="x", metadata={"other": 1})     # strict schema
    with pytest.raises(ValueError):
        text_only.add(3, vector=[1.0])                         # no dense side
    assert text_only.search(text="hello")[0]["id"] == 1


# ---------------------------------------------------------------- scoring and dates

def test_dates_in_metadata_and_filters():
    import datetime as dt
    assert hl.to_ms("2024-05-17T09:30:00+02:00") == hl.to_ms(datetime.datetime(2024, 5, 17, 7, 30, tzinfo=datetime.timezone.utc))
    assert hl.to_ms(datetime.date(2024, 5, 17)) == hl.parse_date("2024-05-17") == hl.to_ms(datetime.datetime(2024, 5, 17))  # naive: UTC
    assert hl.to_ms(np.datetime64("2024-05-17T00:00:00")) == hl.parse_date("2024-05-17") == hl.to_ms(pd.Timestamp("2024-05-17"))
    assert hl.format_date(hl.parse_date("2024-05-17T09:30:15.250Z")) == "2024-05-17T09:30:15.250Z" and hl.now_ms() > hl.parse_date("2024-01-01")
    with pytest.raises(ValueError):
        hl.parse_date("2024-02-30")
    with pytest.raises(TypeError):
        hl.to_ms(True)
    c = hl.Collection(dim=2, metric="l2", maintenance="manual")
    for i in range(10):
        c.add(i, vector=[i, 0], metadata={"published": datetime.date(2024, 1, 1 + i)})
    assert c.get(3)["metadata"]["published"] == hl.parse_date("2024-01-04")
    assert c.count_where({"published": datetime.date(2024, 1, 5)}) == 1
    assert c.count_where(hl.Filter.between("published", hl.to_ms("2024-01-03"), hl.to_ms(datetime.date(2024, 1, 6)))) == 4


def test_score_modifiers():
    day = 86_400_000
    now = hl.parse_date("2024-06-01")
    rng2 = np.random.default_rng(5)
    data = rng2.random((300, 8)).astype(np.float32)
    idx = hl.HnswIndex(8, hl.Metric.L2)
    idx.add(np.arange(300), data, metadata=[{"t": now - i * day, "conf": (i % 10) / 10, "kind": "gold" if i == 250 else "x"} for i in range(300)])
    ids, dist = idx.search(data[0], k=5)
    assert 250 not in ids
    ids, dist, scores = idx.search(data[0], k=5, modifiers={"boost": ({"kind": "gold"}, 10.0), "pool": 300})
    assert ids[0] == 250 and scores[0] > 10 and np.all(np.diff(scores) <= 0)
    ids, dist, scores = idx.search(data[0], k=5, modifiers={"decay": {"field": "t", "half_life_days": 1, "origin": now}, "pool": 300})
    assert ids[0] in (0, 1, 2)  # one day halves the score: the newest win
    ids, dist, scores = idx.search(data[0], k=10, modifiers={"multiply": "conf"})
    assert np.allclose(scores, (1 / (1 + dist)) * (ids % 10) / 10, atol=1e-5)
    flat = hl.FlatIndex(8, hl.Metric.L2)
    flat.add(np.arange(300), data, metadata=[{"kind": "gold" if i == 250 else "x"} for i in range(300)])
    assert flat.search(data[0], k=3, modifiers={"boost": [{"when": {"kind": "gold"}, "bonus": 5}], "pool": 300})[0][0] == 250
    c = hl.Collection(dim=8, metric="l2", maintenance="manual")
    c.upsert_many(np.arange(300), data, texts=["word"] * 300, metadata=[{"conf": 1.0 if i == 200 else 0.1} for i in range(300)])
    hits = c.search(vector=data[0], text="word", k=5, modifiers={"multiply": {"field": "conf"}, "pool": 300})
    assert hits[0]["id"] == 200 and all(abs(h["score"] - h["base_score"] * (1.0 if h["id"] == 200 else 0.1)) < 1e-9 for h in hits)
    assert "base_score" not in c.search(vector=data[0], k=3)[0]
    table = c.search(vector=data[0], k=3, as_dataframe=True, modifiers={"multiply": "conf", "pool": 300})
    assert table["id"].iloc[0] == 200
    for bad in ({"decay": {"field": "t"}}, {"decay": {"field": "t", "half_life": 1, "half_life_days": 1}}, {"nonsense": 1},
                {"decay": {"field": "t", "half_life": 1, "shape": "cubic"}}, {"multiply": {"field": "c", "weight": 2}},
                {"decay": {"field": "t", "half_life": -1}}):
        with pytest.raises(ValueError):
            idx.search(data[0], k=3, modifiers=bad)


# ---------------------------------------------------------------- expiry, string keys, diversity

def test_expiry_keys_and_diversity(tmp_path):
    import datetime as dt
    import time
    data = rng.random((40, 8)).astype(np.float32)
    c = hl.Collection(dim=8, metric="l2", maintenance="manual", ttl=True)
    c.add(1, vector=data[1], expires_at=dt.datetime.now(datetime.timezone.utc) - dt.timedelta(seconds=5))
    c.add(2, vector=data[2], expires_at="2999-01-01")
    c.add(3, vector=data[3])
    assert 1 not in c and c.get(1) is None and c.get(2)["expires_at"] == hl.parse_date("2999-01-01") and "expires_at" not in c.get(3)
    assert c.count_where(hl.Filter.all()) == 2 and len(c) == 3 and c.remove_expired() == 1 and len(c) == 2
    assert all(h["id"] != 1 for h in c.search(vector=data[1], k=5))
    short = hl.Collection(dim=8, metric="l2", maintenance="manual", default_ttl=dt.timedelta(milliseconds=40))
    short.add(1, vector=data[0])
    assert 1 in short
    time.sleep(0.08)
    assert 1 not in short
    with pytest.raises(ValueError):
        hl.Collection(dim=8, metric="l2", maintenance="manual").add(9, vector=data[0], expires_at="2999-01-01")
    with pytest.raises(ValueError):
        c.add(9, vector=data[0], metadata={"_key": "x"})
    keys = hl.Collection(dim=8, metric="l2", maintenance="manual", string_ids=True, path=str(tmp_path / "k.db"))
    keys.add("doc-a", vector=data[0], metadata={"n": 1})
    assert keys.upsert_many(["doc-b", "123e4567-e89b-12d3-a456-426614174000"], data[1:3]) == 2
    assert "doc-a" in keys and keys.get("doc-b")["key"] == "doc-b" and keys.get("doc-a")["metadata"] == {"n": 1}
    hits = keys.search(vector=data[0], k=3)
    assert hits[0]["key"] == "doc-a" and hits[0]["id"] == hl.Collection.id_of("doc-a")
    assert keys.search(vector=data[0], k=3, as_dataframe=True)["key"].iloc[0] == "doc-a"
    with pytest.raises(ValueError):
        keys.add("doc-a", vector=data[0])
    assert keys.remove("doc-b") == 1 and "doc-b" not in keys and keys.remove(["doc-a", "nope"]) == 1
    keys.close()
    again = hl.Collection(dim=8, metric="l2", maintenance="manual", string_ids=True, path=str(tmp_path / "k.db"))
    assert "123e4567-e89b-12d3-a456-426614174000" in again
    again.close()
    with pytest.raises(RuntimeError):
        hl.Collection(dim=8, metric="l2", maintenance="manual").add("x", vector=data[0])
    # Diversity: near-duplicate groups; a plain search returns one group.
    groups = []
    for g in range(10):
        for i in range(6):
            v = np.zeros(16, dtype=np.float32)
            v[0], v[1 + g] = 1.0, 0.6
            groups.append(v + rng.normal(0, 0.005, 16).astype(np.float32))
    groups = np.array(groups)
    idx = hl.HnswIndex(16, hl.Metric.COSINE)
    idx.add(np.arange(60), groups)
    plain, _ = idx.search(groups[0], k=5)
    mixed, _, _ = idx.search(groups[0], k=5, diversity=0.3)
    assert len({int(i) // 6 for i in plain}) == 1 and len({int(i) // 6 for i in mixed}) >= 3
    col = hl.Collection(dim=16, metric="cosine", maintenance="manual", text=False)
    col.upsert_many(np.arange(60), groups)
    assert len({h["id"] // 6 for h in col.search(vector=groups[0], k=5, diversity=0.3)}) >= 3
    with pytest.raises(ValueError):
        idx.search(groups[0], k=5, diversity=2)


# ---------------------------------------------------------------- every binding, and loading with runtime settings

def test_index_maintenance_bindings_and_option_classes():
    data = rng.random((1200, 8)).astype(np.float32)
    p = hl.HnswParams()
    p.M, p.ef_construction = 12, 100
    p.quantization.codec = hl.Codec.SQ8
    p.quantization.train_after = 0  # trained by hand below
    idx = hl.HnswIndex(8, hl.Metric.L2, p)
    assert idx.dim == 8 and idx.metric == hl.Metric.L2
    idx.add(np.arange(1200), data, metadata=[{"tag": ["a"] if i % 3 == 0 else ["b"], "k": "x"} for i in range(1200)])
    idx.create_payload_index("tag")
    idx.train_codec()
    before = idx.search(data[7], k=5)[0]
    assert idx.reorder() == 1200 and np.array_equal(idx.search(data[7], k=5)[0], before)  # same results after reordering
    assert idx.remove(np.arange(0, 300)) == 300
    assert idx.compact() == 300 and len(idx) == 900
    assert idx.rebuild() == 900 and idx.search(data[700], k=1)[0][0] == 700
    assert idx.search(data[7], k=5, strategy=hl.Strategy.EXACT)[0][0] == 7 if 7 in idx else True
    ivf = hl.IvfParams()
    ivf.lists, ivf.probes, ivf.train_after = 8, 8, 0
    q = hl.QuantizationParams()
    flat = hl.FlatIndex(8, hl.Metric.COSINE, quantization=q, ivf=ivf)
    assert flat.dim == 8 and flat.metric == hl.Metric.COSINE
    flat.add(np.arange(1200), data, metadata=[{"k": "x"}] * 1200)
    flat.create_payload_index("k")
    flat.train_lists()
    assert flat.search(data[3], k=1)[0][0] == 3
    with pytest.raises(RuntimeError):
        flat.train_codec()  # no codec configured
    opts = hl.CollectionOptions.preset(8, hl.Preset.HIGH_RECALL)
    pol = hl.MaintenancePolicy()
    pol.mode, pol.interval_ms = hl.Maintenance.MANUAL, 50
    opts.maintenance = pol
    dur = hl.DurableOptions()
    dur.durability = hl.Durability.SYNCED
    opts.durability = dur
    c = hl.Collection(options=opts)
    c.add(1, vector=data[1], text="hello world")
    hits = c.search(vector=data[1], text="hello", k=1, fusion=hl.Fusion.WEIGHTED)
    assert hits[0]["id"] == 1 and c.options.maintenance.mode == hl.Maintenance.MANUAL
    strict = hl.Collection(dim=8, metric="l2", maintenance="manual", schema={"n": hl.FieldType.INT}, strict=True)
    with pytest.raises(ValueError):
        strict.add(2, vector=data[2], metadata={"other": 1})
    assert issubclass(hl.Cancelled, RuntimeError) and issubclass(hl.FormatError, RuntimeError)


def test_load_with_runtime_settings_and_keyed_metadata(tmp_path):
    data = rng.random((5, 4)).astype(np.float32)
    c = hl.Collection(dim=4, metric="l2", maintenance="manual", ttl=True, string_ids=True)
    c.add("old", vector=data[0], expires_at="2000-01-01")
    c.add("kept", vector=data[1])
    assert c.set_metadata("kept", {"n": 1}) and c.get("kept")["metadata"] == {"n": 1}
    assert not c.set_metadata("old", {"n": 2}) and not c.set_metadata("absent", {"n": 3})
    path = str(tmp_path / "c.col")
    c.save(path)
    loaded = hl.Collection.load(path)  # the saved settings come back: expired stays hidden, keys work
    assert "old" not in loaded and loaded.get("kept")["key"] == "kept"
    assert hl.Collection.load(path, ttl=True).get("kept")["key"] == "kept"  # passing one never switches another off
    with pytest.raises(ValueError):
        hl.Collection.load(path, default_ttl=-1)


# ---------------------------------------------------------------- threads and processes

def test_python_threads_run_in_parallel_safely():
    """The bindings release the GIL in searches and writes, so these Python threads
    really run at once in the C++ code: results must stay consistent."""
    import concurrent.futures
    import time
    data = rng.random((600, 8)).astype(np.float32)
    idx = hl.HnswIndex(8, hl.Metric.L2)
    idx.add(np.arange(300), data[:300])
    col = hl.Collection(dim=8, metric="l2", maintenance="manual")
    col.upsert_many(np.arange(300), data[:300], texts=["word"] * 300)
    stop = time.monotonic() + 1.0
    def worker(w):
        r = np.random.default_rng(w)
        n = 0
        while time.monotonic() < stop:
            i = int(r.integers(600))
            op = w % 4
            if op == 0:
                idx.upsert(i, data[i])
            elif op == 1:
                idx.remove(i)
            elif op == 2:
                ids, dist = idx.search(data[i], k=5)
                assert len(ids) == len(dist) and np.all(np.diff(dist) >= 0)
            else:
                col.upsert(i, vector=data[i], text="word")
                hits = col.search(vector=data[i], text="word", k=3)
                assert all(h["id"] < 600 for h in hits)
            n += 1
        return n
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        done = sum(ex.map(worker, range(8)))
    assert done > 0
    idx.upkeep()  # heavy concurrent churn: repair the graph before judging it, as the C++ test does
    stored = [i for i in range(600) if i in idx]
    found = sum(idx.search(data[i], k=1, ef=128)[0][0] == i for i in stored)
    assert found >= 0.99 * len(stored)  # approximate search: nearly all, not necessarily every one
    assert col.count_where(hl.Filter.all()) == len(col)


def test_durable_directory_is_locked_across_processes(tmp_path):
    """A second process cannot open a durable collection another process holds, and
    the lock dies with its holder (the OS releases flock and LockFileEx), so a
    crashed writer never leaves the directory locked."""
    import subprocess
    import sys
    path = str(tmp_path / "locked.db")
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, numpy as np, hnsw_lite_lib as hl\n"
         f"c = hl.Collection(dim=4, metric='l2', maintenance='manual', path={path!r})\n"
         "c.upsert(42, vector=np.ones(4, dtype=np.float32))\n"
         "print('ready', flush=True)\n"
         "sys.stdin.read()\n"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        with pytest.raises(Exception, match="in use"):
            hl.Collection(dim=4, metric="l2", maintenance="manual", path=path)
    finally:
        child.kill()  # a crash: SIGKILL on POSIX, TerminateProcess on Windows
        child.wait()
    # The lock died with the child. Windows releases a killed process's LockFileEx lock
    # "depending on available system resources", not always at once: retry briefly.
    import time
    deadline = time.monotonic() + 10
    while True:
        try:
            c = hl.Collection(dim=4, metric="l2", maintenance="manual", path=path)
            break
        except Exception as e:
            if "in use" not in str(e) or time.monotonic() > deadline:
                raise
            time.sleep(0.1)
    assert 42 in c  # and its acknowledged write survived
    c.close()


# ---------------------------------------------------------------- half precision

def test_half_precision_vectors(tmp_path):
    data = rng.random((500, 32)).astype(np.float32)
    for codec in (hl.Codec.F16, hl.Codec.BF16):
        p = hl.HnswParams()
        p.quantization.codec = codec
        p.quantization.keep_full_vectors = False
        p.quantization.rerank = False
        idx = hl.HnswIndex(32, hl.Metric.L2, p)
        idx.add(np.arange(500), data)
        assert idx.search(data[7], k=1)[0][0] == 7
        dtype = np.float16 if codec == hl.Codec.F16 else None
        stored = idx.get_vector(7)
        if dtype is not None:  # float16: exactly NumPy's rounding (nearest, ties to even)
            assert np.array_equal(stored, data[7].astype(np.float16).astype(np.float32))
        assert np.max(np.abs(stored - data[7])) < 0.01
        path = str(tmp_path / f"half{int(codec)}.idx")
        idx.save(path)
        again = hl.HnswIndex.load(path)
        assert np.array_equal(again.get_vector(7), stored)
    big = np.full(32, 70000.0, dtype=np.float32)
    p = hl.HnswParams()
    p.quantization.codec = hl.Codec.F16
    p.quantization.keep_full_vectors = False
    p.quantization.rerank = False
    f16 = hl.HnswIndex(32, hl.Metric.L2, p)
    with pytest.raises(ValueError, match="65504"):
        f16.add(1, big)
    assert len(f16) == 0


# ---------------------------------------------------------------- scan and export

def test_scan_documents_and_dataframe_round_trip():
    pd = pytest.importorskip("pandas")
    data = rng.random((50, 8)).astype(np.float32)
    col = hl.Collection(dim=8, metric="l2", maintenance="manual", schema={"year": int, "lang": "keyword"})
    for i in range(50):
        col.upsert(i * 2, vector=data[i], text=f"doc {i}", metadata={"year": 2000 + i % 3, "lang": "en" if i % 2 else "fr"})
    col.remove(10)
    ids = [i * 2 for i in range(50) if i * 2 != 10]
    docs, nxt = col.scan(limit=7)
    assert [d["id"] for d in docs] == ids[:7] and nxt == ids[6]
    assert [d["id"] for d in col.documents(batch=6)] == ids
    assert [d["id"] for d in col.documents(filter={"lang": "fr"})] == [i * 2 for i in range(0, 50, 2) if i * 2 != 10]
    assert col.documents(with_vectors=False).__next__()["vector"] is None
    df = col.to_pandas()
    assert list(df["id"]) == ids and {"vector", "text", "year", "lang"} <= set(df.columns)
    assert np.allclose(df.loc[df["id"] == 4, "vector"].iloc[0], data[2])
    again = hl.Collection(dim=8, metric="l2", maintenance="manual", schema={"year": int, "lang": "keyword"})
    again.upsert_dataframe(df, id_column="id", vector_column="vector", text_column="text", metadata_columns=["year", "lang"])
    for d in col.documents():
        e = again.get(d["id"])
        assert e is not None and np.array_equal(e["vector"], d["vector"]) and e["text"] == d["text"] and e["metadata"] == d["metadata"]
    assert len(again) == len(col)
    assert "sparse" not in df.columns and "key" not in df.columns  # no sparse side, no string keys
    keyed = hl.Collection(dim=4, metric="l2", maintenance="manual", sparse=True, string_ids=True)
    keyed.upsert("alpha", vector=np.ones(4, dtype=np.float32), sparse={3: 1.0, 9: 0.5})
    keyed.upsert("beta", vector=np.zeros(4, dtype=np.float32), text="b")
    kf = keyed.to_pandas()
    assert {"id", "key", "vector", "sparse", "text"} <= set(kf.columns)
    assert sorted(kf["key"]) == ["alpha", "beta"]
    row = kf[kf["key"] == "alpha"].iloc[0]
    assert row["sparse"] == {3: 1.0, 9: 0.5} and row["id"] == hl.Collection.id_of("alpha")
    lean = keyed.to_pandas(with_vectors=False, with_text=False, with_metadata=False)
    assert list(lean.columns) == ["id", "key"]


# ---------------------------------------------------------------- facets, payload indexes, identify

def test_facets_on_indexes_and_collections(tmp_path):
    data = rng.random((60, 8)).astype(np.float32)
    langs = ["en", "en", "fr", "de"]
    idx = hl.HnswIndex(8, hl.Metric.L2)
    col = hl.Collection(dim=8, metric="l2", maintenance="manual")
    for i in range(60):
        md = {"lang": langs[i % 4], "price": float(i), "tags": ["a"] if i % 2 else ["a", "b"]}
        idx.add(i, data[i], md)
        col.upsert(i, vector=data[i], metadata=md)
    for x in (idx, col):
        r = x.facets(["lang", {"field": "price", "ranges": [10, 50], "distinct": True}, {"field": "tags", "limit": 1}])
        assert r["lang"]["values"] == [("en", 30), ("de", 15), ("fr", 15)] and r["lang"]["total"] == 60
        assert [b["count"] for b in r["price"]["buckets"]] == [10, 40, 10] and r["price"]["distinct"] == 60
        assert r["price"]["buckets"][0]["from"] is None and r["price"]["buckets"][2]["to"] is None
        assert r["tags"]["values"] == [("a", 60)] and r["tags"]["other"] == 30
        assert x.facets(["lang"], filter={"lang": "fr"})["lang"]["values"] == [("fr", 15)]
        assert x.facets(["lang"], ids=[0, 1, 2, 2, 999])["lang"]["total"] == 3
        with pytest.raises(ValueError):
            x.facets(["lang"], filter={"lang": "fr"}, ids=[1])
        with pytest.raises(ValueError):
            x.facets([{"field": "lang", "bogus": 1}])
        with pytest.raises(TypeError):
            x.facets("lang")
        with pytest.raises(ValueError, match="twice"):
            x.facets(["lang", {"field": "lang", "limit": 2}])
        assert x.facets([]) == {}
    idx.create_payload_index("lang")
    col.create_payload_index("lang")
    assert idx.payload_indexes() == ["lang"] and col.payload_indexes() == ["lang"]
    assert idx.facets(["lang"]) == hl.HnswIndex.facets(idx, ["lang"])
    assert col.schema() == {"lang": "keyword", "price": "float", "tags": "tags"} == idx.schema()
    path = str(tmp_path / "i.idx")
    idx.save(path)
    info = hl.identify(path)
    assert info["kind"] == "hnsw" and not info["durable"] and info["bytes"] > 0
    durable = hl.Collection(dim=8, metric="l2", maintenance="manual", path=str(tmp_path / "c.db"))
    durable.upsert(1, vector=data[0])
    durable.close()
    d = hl.identify(str(tmp_path / "c.db"))
    assert d["kind"] == "collection" and d["durable"] and d["snapshots"] and d["segments"]


def test_search_groups(tmp_path):
    col = hl.Collection(dim=4, metric="l2", text=True, maintenance="manual")
    words = ["alpha", "beta", "gamma", "delta"]
    for i in range(120):
        md = {"doc": f"d{i % 9}", "n": i % 4} if i % 13 else {"n": i % 4}  # some without "doc"
        col.upsert(i, vector=[float(i % 7), 1.0, 2.0, 3.0], text=" ".join(words[(i + j) % 4] for j in range(3)), metadata=md)
    full = col.search(text="alpha gamma", k=120, with_metadata=True)
    expected = {}
    for h in full:  # grouping the full ranking by hand
        v = h["metadata"].get("doc")
        if v is None or (v not in expected and len(expected) == 3):
            continue
        expected.setdefault(v, [])
        if len(expected[v]) < 2:
            expected[v].append(h["id"])
    groups = col.search_groups(text="alpha gamma", group_by="doc", groups=3, per_group=2)
    assert [(g["value"], [h["id"] for h in g["hits"]]) for g in groups] == list(expected.items())
    # an integer field with 4 values; each text leaves out one word of four, so any two words reach every document
    assert len(col.search_groups(text="alpha beta", group_by="n", groups=10, per_group=1)) == 4
    assert col.search_groups(text="alpha", group_by="never", groups=3) == []               # no document holds it
    hits = col.search_groups(vector=[3, 1, 2, 3], group_by="doc", groups=2, per_group=3, with_metadata=True)
    assert all(h["metadata"]["doc"] == g["value"] for g in hits for h in g["hits"])
    for bad in ({"group_by": ""}, {"group_by": "doc", "groups": -1}, {"group_by": "doc", "per_group": 1.5}):
        with pytest.raises(ValueError):
            col.search_groups(text="alpha", **bad)


def test_recommend():
    rng = np.random.default_rng(5)
    col = hl.Collection(dim=6, metric="l2", maintenance="manual")
    vecs = rng.normal(size=(200, 6)).astype(np.float32)
    for i in range(200):
        col.upsert(i, vector=vecs[i], metadata={"g": i % 3})
    query = 2 * (vecs[3] + vecs[7]) / 2 - vecs[11]   # 2 avg(positive) - avg(negative), as computed in double
    expected = [h["id"] for h in col.search(vector=query.astype(np.float32), k=13) if h["id"] not in (3, 7, 11)][:10]
    got = col.recommend([3, 7], [11], k=10)
    assert [h["id"] for h in got] == expected and all(h["id"] not in (3, 7, 11) for h in got)
    assert all(h["metadata"]["g"] == 1 for h in col.recommend([3], k=5, filter={"g": 1}, with_metadata=True))
    keyed = hl.Collection(dim=6, metric="cosine", string_ids=True, maintenance="manual")
    for i in range(50):
        keyed.upsert(f"doc-{i}", vector=vecs[i])
    by_key = keyed.recommend(["doc-1", "doc-2"], ["doc-3"], k=5)
    assert len(by_key) == 5 and not {"doc-1", "doc-2", "doc-3"} & {h["key"] for h in by_key}
    for bad in (([],), ([-1],), ([1.5],), ("doc-1",), ([True],)):
        with pytest.raises(ValueError):
            col.recommend(*bad)
    with pytest.raises(ValueError):
        col.recommend([9999])            # unknown
    with pytest.raises(ValueError):
        col.recommend([3, 4], [4])       # both


def test_rerank():
    col = hl.Collection(dim=4, metric="l2", text=True, maintenance="manual")
    for i in range(60):
        col.upsert(i, vector=[float(i), 1.0, 0.0, 0.0], text="apple " + "z" * (i % 7))
    zs = lambda query, texts: [t.count("z") for t in texts]  # a stand-in model: more z, more relevant
    first = col.search(text="apple", k=20)
    got = col.search(text="apple", k=5, rerank=zs, rerank_candidates=20)
    assert [h["rerank_score"] for h in got] == sorted((h_text.count("z") for h_text in
                                                       [h["text"] for h in col.search(text="apple", k=20, with_text=True)]), reverse=True)[:5]
    assert all("score" in h and "text" not in h for h in got)          # first-stage score kept; text only if asked
    by_id = {h["id"]: h["score"] for h in first}
    assert all(h["score"] == by_id[h["id"]] for h in got)
    class CrossEncoderLike:                                            # sentence-transformers' interface
        def predict(self, pairs):
            assert all(q == "apple" for q, _ in pairs)
            return np.array([t.count("z") for _, t in pairs], dtype=np.float32)
    assert [h["id"] for h in col.search(text="apple", k=5, rerank=CrossEncoderLike(), rerank_candidates=20)] == [h["id"] for h in got]
    same = col.search(text="apple", k=10, rerank=lambda q, texts: [1.0] * len(texts), with_text=True)
    assert [h["id"] for h in same] == [h["id"] for h in col.search(text="apple", k=10)]  # ties: first-stage order
    assert all("text" in h for h in same)
    v = col.search(vector=[3, 1, 0, 0], k=3, rerank=zs, rerank_query="apple")  # vector-only: an explicit query text
    assert len(v) == 3 and v[0]["rerank_score"] >= v[-1]["rerank_score"]
    for bad in (dict(rerank=lambda q, t: [1.0]),                       # wrong number of scores
                dict(rerank=lambda q, t: [float("nan")] * len(t)),     # not finite
                dict(rerank=42),                                       # not a reranker
                dict(rerank=zs, rerank_candidates=2),                  # fewer candidates than k
                dict(rerank=zs, rerank_candidates=-1)):
        with pytest.raises(ValueError):
            col.search(text="apple", k=5, **bad)
    with pytest.raises(ValueError):
        col.search(vector=[3, 1, 0, 0], k=3, rerank=zs)                # vector-only without rerank_query
    with pytest.raises(ZeroDivisionError):
        col.search(text="apple", k=3, rerank=lambda q, t: [1 / 0])    # the model's own errors propagate


def _docs(col):
    return {(d.get("key") or d["id"]): (None if d.get("vector") is None else np.asarray(d["vector"]).tolist(), d.get("text"),
                                        d.get("sparse"), d.get("metadata"), d.get("expires_at"))
            for d in col.documents()}


@pytest.mark.parametrize("keys", [False, True])
def test_arrow_and_parquet_round_trip(tmp_path, keys):
    pa = pytest.importorskip("pyarrow")
    future = hl.now_ms() + 3_600_000
    col = hl.Collection(dim=3, metric="l2", text=True, sparse=True, string_ids=keys, ttl=True, maintenance="manual")
    for i in range(40):
        md = {"n": i, "tags": ["a", "b"][: i % 3], "flag": i % 2 == 0, "x": i / 4, "text": f"field {i}"}  # "text" clashes
        if i % 5 == 0:
            del md["n"]                                       # an integer field with missing values
        doc_id = f"doc-{i}" if keys else i
        col.upsert(doc_id, vector=None if i % 9 == 4 else [float(i), 1.0, -2.0],  # some without a vector
                   text=f"words {i}", sparse=([i % 7, 30], [1.5, 0.25]), metadata=md, expires_at=future + i)
    table = col.to_arrow()
    assert table.schema.field("vector").type == pa.list_(pa.float32(), 3) and table.num_rows == 40
    assert "metadata_text" in table.column_names and table.schema.field("n").type == pa.int64()
    copy = hl.Collection(dim=3, metric="l2", text=True, sparse=True, string_ids=keys, ttl=True, maintenance="manual")
    assert copy.upsert_arrow(table) == 40
    assert _docs(copy) == _docs(col)                          # every side, metadata types and expiry, exactly
    path = tmp_path / "docs.parquet"
    assert col.write_parquet(path, batch=7) == 40             # many batches
    again = hl.Collection(dim=3, metric="l2", text=True, sparse=True, string_ids=keys, ttl=True, maintenance="manual")
    assert again.upsert_parquet(path, batch=7) == 40 and _docs(again) == _docs(col)
    assert col.to_arrow(with_vectors=False, with_text=False).column_names[:1] == ["id"]


def test_arrow_import_from_other_tools():
    pa = pytest.importorskip("pyarrow")
    table = pa.table({"doc_id": pa.array([10, 11, 12], pa.int64()),
                      "embedding": pa.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], pa.list_(pa.float64())),  # variable lists
                      "lang": ["en", None, "fr"], "year": pa.array([2020, None, 2022], pa.int64())})
    col = hl.Collection(dim=2, metric="l2", maintenance="manual")
    assert col.upsert_arrow(table, id_column="doc_id", vector_column="embedding") == 3
    assert col.get(11)["metadata"] == {} and col.get(12)["metadata"] == {"lang": "fr", "year": 2022}
    assert col.search(vector=[1, 1], k=1)[0]["id"] == 12
    with pytest.raises(ValueError):
        col.upsert_arrow(pa.table({"v": [[1.0, 2.0]]}), vector_column="v")       # no id column
    with pytest.raises(ValueError):
        col.upsert_arrow(pa.table({"id": pa.array([None], pa.int64()), "vector": [[1.0, 2.0]]}))  # a missing id
    assert hl.Collection(dim=2, metric="l2").to_arrow().num_rows == 0           # empty: the schema, no rows


def test_geo_filters():
    col = hl.Collection(dim=2, metric="l2", maintenance="manual")
    places = {"london": (51.5074, -0.1278), "paris": (48.8566, 2.3522), "nyc": (40.7128, -74.006),
              "suva": (-18.1248, 178.4501), "apia": (-13.8333, -171.7667)}
    for i, (name, (lat, lon)) in enumerate(places.items()):
        col.upsert(i, vector=[lat, lon], metadata={"name": name, "lat": lat, "lon": lon})
    near_london = hl.Filter.geo_radius("lat", "lon", 51.5074, -0.1278, 400_000)   # Paris is about 344 km away
    assert {h["metadata"]["name"] for h in col.search(vector=[50, 0], k=5, filter=near_london, with_metadata=True)} == {"london", "paris"}
    pacific = hl.Filter.geo_box("lat", "lon", -20, 175, -10, -170)               # across the antimeridian
    assert {h["metadata"]["name"] for h in col.search(vector=[-15, 179], k=5, filter=pacific, with_metadata=True)} == {"suva", "apia"}
    both = hl.Filter.geo_radius("lat", "lon", 51.5074, -0.1278, 400_000) & ~hl.Filter.eq("name", "london")
    assert [h["metadata"]["name"] for h in col.search(vector=[50, 0], k=5, filter=both, with_metadata=True)] == ["paris"]
    for bad in (lambda: hl.Filter.geo_radius("lat", "lon", 95, 0, 10), lambda: hl.Filter.geo_radius("lat", "lon", 0, 0, -1),
                lambda: hl.Filter.geo_box("lat", "lon", 10, 0, 0, 5)):
        with pytest.raises(ValueError):
            bad()


def test_text_analysis(tmp_path):
    def collection(**analysis):
        col = hl.Collection(text=True, maintenance="manual", **analysis)
        for i, t in enumerate(["running shoes", "École de Paris", "the swimming pool", "don\u2019t stop"]):
            col.upsert(i, text=t)
        return col
    plain, stemmed, uni = collection(), collection(stem=True, stop_words=True), collection(unicode=True)
    assert plain.search(text="runs", k=3) == [] and [h["id"] for h in stemmed.search(text="runs", k=3)] == [0]
    assert plain.search(text="école", k=3) == [] and [h["id"] for h in uni.search(text="école", k=3)] == [1]
    assert stemmed.search(text="the", k=3) == []                      # a stop word: nothing to match
    path = tmp_path / "c.col"
    stemmed.save(str(path))
    back = hl.Collection.load(str(path))
    assert back._core.options.bm25.stem and back._core.options.bm25.stop_words and not back._core.options.bm25.unicode
    assert [h["id"] for h in back.search(text="running", k=3)] == [0]
    durable = str(tmp_path / "d.db")
    d = hl.Collection(text=True, stem=True, path=durable, maintenance="manual")
    d.upsert(1, text="running")
    d.close()
    with pytest.raises(ValueError):
        hl.Collection(text=True, path=durable, maintenance="manual")   # other analysis than stored: refused
    again = hl.Collection(text=True, stem=True, path=durable, maintenance="manual")
    assert [h["id"] for h in again.search(text="runs", k=3)] == [1]


def test_empty_and_zero_size_inputs(tmp_path):
    # This release's features on empty collections, zero rows and zero sizes: empty
    # answers where nothing matches, clear errors where nothing can be done.
    empty = hl.Collection(dim=2, metric="l2", text=True, maintenance="manual")
    assert empty.search_groups(text="a", group_by="g") == []
    assert empty.search(text="a", k=3, rerank=lambda q, t: [1.0] * len(t)) == []
    with pytest.raises(ValueError):
        empty.recommend([1])                                   # no such document
    try:
        import pyarrow as pa
    except ImportError:
        pa = None
    if pa is not None:  # Arrow and Parquet need pyarrow; everything else here runs without it
        assert empty.to_arrow().num_rows == 0
        path = str(tmp_path / "empty.parquet")
        assert empty.write_parquet(path) == 0
        assert hl.Collection(dim=2, metric="l2", text=True).upsert_parquet(path) == 0
        zero = pa.table({"id": pa.array([], pa.uint64()), "vector": pa.array([], pa.list_(pa.float32(), 2))})
        assert empty.upsert_arrow(zero) == 0
    c = hl.Collection(dim=2, metric="l2", maintenance="manual")
    c.upsert(1, vector=[0, 1])
    assert c.recommend([1], k=0) == [] and c.search_groups(vector=[0, 1], group_by="g", groups=0) == []
    assert c.search(vector=[0, 1], k=3, filter={"g": "none"}, rerank=lambda q, t: [], rerank_query="x") == []
    from hnsw_lite_lib import hnswlib as compat
    i = compat.Index("l2", 2)
    with pytest.raises(RuntimeError):
        i.knn_query(np.zeros(2, np.float32))                   # before init_index
    i.init_index(10)
    i.add_items(np.zeros((0, 2), np.float32))
    assert i.get_ids_list() == []
    with pytest.raises(RuntimeError):
        i.knn_query(np.zeros(2, np.float32), k=1)              # nothing stored: as hnswlib

# ---------------------------------------------------------------- index methods take what add() and search() take

@pytest.mark.parametrize("cls", [hl.HnswIndex, hl.FlatIndex])
def test_index_methods_convert_dates_and_missing_values(cls):
    day = datetime.datetime(2024, 5, 17, 12, tzinfo=datetime.timezone.utc)
    ms = hl.to_ms(day)
    dates = [np.datetime64("2024-05-17T12:00", "ns"), np.datetime64("2024-05-17T12:00", "s"), day]
    x = cls(2, hl.Metric.L2)
    for i, d in enumerate(dates):  # nanoseconds were stored as they are, a million times too large
        assert x.upsert(i, [i, 0], {"at": d, "none": float("nan"), "n": np.int32(4)})
        assert x.get_metadata(i) == {"at": ms, "n": 4}
        assert x.update(i, [i, 1], {"at": d})
        assert x.get_metadata(i) == {"at": ms}
        assert x.set_metadata(i, {"seen": d})
        assert x.get_metadata(i) == {"at": ms, "seen": ms}
    assert x.set_metadata_where(hl.Filter.all(), {"seen": None, "again": dates[0]}) == 3  # None clears
    assert x.get_metadata(0) == {"at": ms, "again": ms}
    assert not x.upsert(0, [5, 5]) and x.get_metadata(0) == {"at": ms, "again": ms}  # kept unless given
    assert not x.upsert(0, [5, 5], {}) and x.get_metadata(0) == {}
    assert not x.update(99, [0, 0]) and not x.set_metadata(99, {"a": 1})
    with pytest.raises(TypeError):
        x.set_metadata(1, {"tags": [1, 2]})


@pytest.mark.parametrize("cls", [hl.HnswIndex, hl.FlatIndex])
def test_index_methods_take_dict_filters(cls):
    x = cls(2, hl.Metric.L2)
    x.add(np.arange(10), np.arange(20, dtype=np.float32).reshape(10, 2),
          [{"n": i, "at": datetime.date(2024, 1, 1 + i)} for i in range(10)])
    late = {"at": {"$gte": np.datetime64("2024-01-08", "ns")}}
    assert x.count_where(late) == x.count_where(hl.as_filter(late)) == 3
    ids, _ = x.search_batch(np.zeros((2, 2), dtype=np.float32), k=3, filter=late)
    assert ids.tolist() == [[7, 8, 9]] * 2
    assert x.set_metadata_where({"n": [1, 2]}, {"few": True}) == 2 and x.count_where({"few": True}) == 2
    if cls is hl.HnswIndex:
        assert sorted(x.search_by_id(0, k=5, filter=late)[0].tolist()) == [7, 8, 9]
        assert x.search_by_id(77) is None
        assert x.search_batch(np.zeros((1, 2), dtype=np.float32), 2, 50, None, 1, 0.9)[0].tolist() == [[0, 1]]
    for method in (x.count_where, x.remove_where, lambda f: x.set_metadata_where(f, {"a": 1})):
        with pytest.raises(TypeError):  # never everything, by accident
            method(None)
        with pytest.raises((TypeError, ValueError)):
            method({"n": {"$near": 1}})
    assert x.remove_where({"n": {"$lt": 4}}) == 4 and len(x) == 6
    for name in ("upsert", "update", "remove_where", "count_where", "set_metadata", "set_metadata_where", "search_batch"):
        assert getattr(cls, name).__name__ == name and getattr(cls, name).__doc__


def test_arrow_keeps_fields_named_as_its_columns(tmp_path):
    pytest.importorskip("pyarrow")
    c = hl.Collection(dim=2, metric="l2")
    fields = {name: f"my {name}" for name in ("key", "expires_at", "sparse", "vectors", "text", "vector", "id")}
    c.add(1, vector=[1, 0], text="words", metadata=fields)
    c.add(2, vector=[2, 0], metadata={"plain": 3})
    table = c.to_arrow()
    assert table.column("metadata_key").to_pylist() == ["my key", None]
    d = hl.Collection(dim=2, metric="l2")
    assert d.upsert_arrow(table) == 2
    assert d.get(1)["metadata"] == fields and d.get(1)["text"] == "words" and d.get(2)["metadata"] == {"plain": 3}
    c.write_parquet(tmp_path / "x.parquet")
    e = hl.Collection(dim=2, metric="l2")
    assert e.upsert_parquet(tmp_path / "x.parquet") == 2 and e.get(1)["metadata"] == fields


def test_batches_refuse_a_filter_of_another_form():
    x = hl.HnswIndex(2, hl.Metric.L2)
    x.add(1, [0, 0])
    with pytest.raises(TypeError):
        x.search_batch([[0, 0]], filter="n = 1")


def test_a_tenant_whose_name_is_no_string_is_refused():
    # pybind11's keep_alive crashed Python for refused arguments.
    c = hl.Collection(dim=2, tenant_field="org")
    for bad in (5, None, 1.5, [], b"a\xff", object()):
        with pytest.raises((TypeError, ValueError)):
            c.tenant(bad)
    with pytest.raises((TypeError, ValueError)):
        c.search(np.zeros(2, np.float32), 1, tenant=5)
    # A tenant keeps its collection alive.
    core = hl.Collection(dim=2, tenant_field="org")._core._tenant("a")
    gc.collect()
    assert core.name == "a" and core.clear() == 0


def test_text_that_is_not_utf8():
    # Taken as bytes, it made get(), a search returning the text, and tenants() fail.
    z = np.zeros(2, np.float32)
    c = hl.Collection(dim=2)
    with pytest.raises(UnicodeDecodeError):
        c.add(1, vector=z, text=b"a\xff")
    assert len(c) == 0
    c.add(1, vector=z, text=b"caf\xc3\xa9", metadata={"t": ["\u00e9"], "s": "\u00e9"})
    hit = c.search(z, k=1, with_text=True, with_metadata=True)[0]
    with pytest.raises(TypeError, match="text: expected a str, got int"):
        c.search(z, 1)  # (k is not the second argument)
    assert hit["text"] == "caf\u00e9" and hit["metadata"] == {"t": ["\u00e9"], "s": "\u00e9"}
    with pytest.raises(UnicodeDecodeError):
        c._core._upsert_many_keyed([b"\xff"], np.zeros((1, 2), np.float32), None, None, None, None, None)
    with pytest.raises(UnicodeDecodeError):
        hl.Collection(dim=2, tenant_field="org").tenant(b"a\xff")


def test_names_with_a_nul_character():
    # With a NumPy value, the name was cut at the NUL, and Python crashed.
    i = hl.FlatIndex(2, "l2")
    i.add([1], np.zeros((1, 2), np.float32), [{"x\0y": np.int64(5), "z\0": "a\0b"}])
    assert i.get_metadata(1) == {"x\0y": 5, "z\0": "a\0b"}


def test_methods_called_on_none_are_refused():
    # pybind11 turns None into a null pointer for method pointers: these ended the interpreter.
    from hnsw_lite_lib import _core

    refused = 0
    for name in dir(_core):
        cls = getattr(_core, name)
        if not isinstance(cls, type):
            continue
        for member, value in list(vars(cls).items()):
            call = getattr(value, "fget", None) or getattr(cls, member)
            if member.startswith("__") or not callable(call) or isinstance(value, staticmethod):
                continue
            with pytest.raises((TypeError, ValueError, AttributeError)):
                call(None)
            refused += 1
    assert refused > 100


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads an ELF file")
def test_the_module_exports_none_of_the_library():
    from hnsw_lite_lib import _core

    with open(_core.__file__, "rb") as f:
        assert b"\0_ZN5vecdb" not in f.read()  # the name of an exported function of namespace vecdb


@pytest.mark.skipif(not hasattr(os, "fork") or sys.platform == "darwin", reason="needs a system where forking is usual")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_forked_process_uses_its_copy(tmp_path):
    # Batches waited for ever for worker threads that a fork does not copy.
    vectors = np.random.default_rng(1).normal(size=(400, 8)).astype(np.float32)
    index = hl.HnswIndex(8, "l2")
    index.add(np.arange(200), vectors[:200], threads=2)
    index.search_batch(vectors[:50], 3, threads=2)
    durable = hl.HnswIndex.open_durable(str(tmp_path / "index"), 8, hl.Metric.L2)
    durable.add(1, vectors[1])
    child = os.fork()
    if child == 0:
        signal.alarm(20)
        code = 1
        try:
            index.add(np.arange(200, 400), vectors[200:], threads=2)
            ids, _ = index.search_batch(vectors, 1, threads=2)
            try:
                durable.add(2, vectors[2])
            except RuntimeError as e:
                code = 0 if "fork" in str(e) and len(index) == 400 and (ids[:, 0] == np.arange(400)).mean() > 0.95 else 2
        finally:
            os._exit(code)
    assert os.waitpid(child, 0)[1] == 0
    durable.add(2, vectors[2])
    assert len(index) == 200 and len(durable) == 2


# ---------------------------------------------------------------- what is given is of a wrong kind

def test_ids_beyond_64_bits():
    col = hl.Collection(dim=2, maintenance="manual")
    idx = hl.HnswIndex(2)
    for call in (lambda: col.get(2**64), lambda: col.add(2**64, [1, 0]), lambda: col.upsert(2**64, [1, 0]), lambda: col.remove(2**64),
                 lambda: col.remove([1, 2**64]), lambda: idx.add([2**64], [[1, 0]]), lambda: idx.remove([2**64])):
        with pytest.raises(ValueError, match="2.64"):
            call()
    col.add(2**64 - 1, [1, 0])
    assert col.get(2**64 - 1)["id"] == 2**64 - 1 and len(col) == 1 and len(idx) == 0


def test_schemas_take_the_same_types_everywhere():
    given = {"i": "int", "f": float, "b": hl.FieldType.BOOL, "k": "str", "K": "Keyword", "s": str, "t": list, "T": "tags", "I": int, "B": bool}
    want = {"i": "int", "f": "float", "b": "bool", "k": "keyword", "K": "keyword", "s": "keyword", "t": "tags", "T": "tags", "I": "int", "B": "bool"}
    options = hl.CollectionOptions()
    options.dim = 2
    options.set_schema(given, strict=True)
    made = [hl.HnswIndex(2, schema=given, strict=True), hl.FlatIndex(2, schema=given, strict=True), hl.Collection(dim=2, schema=given, strict=True),
            hl.Collection(options=options)]
    for x in made:
        assert x.schema() == want
    for make in (lambda s: hl.HnswIndex(2, schema=s), lambda s: hl.FlatIndex(2, schema=s), lambda s: hl.Collection(dim=2, schema=s), options.set_schema):
        with pytest.raises(ValueError, match="integer"):
            make({"year": "integer"})
        for bad in (5, None, dict, [int]):
            with pytest.raises(TypeError):
                make({"year": bad})


def test_lists_in_filters_hold_one_kind_of_value():
    idx = hl.HnswIndex(2, "l2")
    idx.add([1, 2, 3], [[0, 0], [1, 0], [2, 0]], metadata=[{"a": 1.0}, {"a": 2.5}, {"a": 4.0}])
    for bad in (["x", 1], [1, "x"], [1, None], [[1], [2]], [{}]):
        with pytest.raises(TypeError):
            hl.Filter.in_("a", bad)
        with pytest.raises(TypeError):
            idx.search([0, 0], 3, filter={"a": bad})
    assert sorted(idx.search([0, 0], 3, filter=hl.Filter.in_("a", [1, 2.5]))[0].tolist()) == [1, 2]


@pytest.mark.parametrize("keys", [False, True])
def test_upsert_many_wants_one_of_everything_for_each_id(keys):
    # With expiry times and integer ids, a list too short was an IndexError after some
    # documents were stored, and one too long was cut.
    col = hl.Collection(dim=2, metric="l2", maintenance="manual", ttl=True, string_ids=keys)
    ids = ["a", "b"] if keys else [1, 2]
    whole = dict(vectors=[[1, 0], [2, 0]], texts=["x", "y"], sparse=None, metadata=[{"n": 1}, {"n": 2}], expires_at=[4e12, None])
    for name in ("vectors", "texts", "metadata", "expires_at"):
        for wrong in (whole[name][:1], whole[name] * 2, []):
            with pytest.raises(ValueError):
                col.upsert_many(ids, **{**whole, name: wrong})
            assert len(col) == 0
    assert col.upsert_many(ids, **whole) == 2
    assert col.get(ids[0])["expires_at"] == 4 * 10**12 and "expires_at" not in col.get(ids[1])
    assert col.upsert_many(ids[:1], vectors=[5, 0], expires_at=[4e12]) == 0  # one vector, as a list


def test_a_dataframe_with_rows_without_a_vector():
    col = hl.Collection(dim=2, metric="l2", maintenance="manual", vectors={"title": 2})
    col.add(1, [1, 0], text="one", metadata={"n": 1})
    col.add(2, text="two", metadata={"n": 2}, vectors={"title": [0, 1]})
    col.add(3, [3, 0], metadata={"n": 3})
    df = col.to_pandas()
    again = hl.Collection(dim=2, metric="l2", maintenance="manual", vectors={"title": 2})
    assert again.upsert_dataframe(df, id_column="id", vector_column="vector", vectors_column="vectors", text_column="text") == 3
    for i in (1, 2, 3):
        a, b = col.get(i), again.get(i)
        assert (a["vector"] is None) == (b["vector"] is None) == (i == 2)
        assert (a["text"] or "", a["metadata"], sorted(a["vectors"])) == (b["text"] or "", b["metadata"], sorted(b["vectors"]))
    df["vector"] = [None, float("nan"), None]  # none at all
    assert again.upsert_dataframe(df, id_column="id", vector_column="vector", metadata_columns=["n"]) == 0
    assert all(again.get(i)["vector"] is None for i in (1, 2, 3))
    assert again.upsert_dataframe(df[:0], id_column="id", vector_column="vector") == 0


def test_a_dataframe_of_hits_has_every_column():
    col = hl.Collection(dim=2, metric="l2", maintenance="manual", vectors={"title": 2})
    for i in range(6):
        col.add(i, [i, 0], text=f"word{i} common", vectors={"title": [0, i]})
    kwargs = dict(text="common", rerank=lambda query, texts: [float(t[4]) for t in texts], k=3)
    df = col.search(vectors={"title": [0, 0]}, as_dataframe=True, **kwargs)
    hits = col.search(vectors={"title": [0, 0]}, **kwargs)
    assert df["rerank_score"].tolist() == [5, 4, 3] == [h["rerank_score"] for h in hits]
    assert df["vectors"].tolist() == [h["vectors"] for h in hits] and df["id"].tolist() == [5, 4, 3]
    assert "rerank_score" not in col.search(text="common", as_dataframe=True).columns


def test_recommend_takes_numpy_numbers():
    col = hl.Collection(dim=2, metric="l2", maintenance="manual")
    for i in range(6):
        col.add(i, [i, 0])
    want = [h["id"] for h in col.recommend([2], k=2)]
    for examples in ([np.uint64(2)], np.array([2]), np.array([2], dtype=np.uint32), (np.int8(2),)):
        assert [h["id"] for h in col.recommend(examples, k=np.int64(2))] == want
    for bad in ([np.int64(-1)], [np.bool_(True)], [2.0], [None]):
        with pytest.raises(ValueError):
            col.recommend(bad)


def test_wrong_kinds_are_named():
    col = hl.Collection(dim=2, metric="l2", maintenance="manual")
    col.add(1, [1, 0], metadata={"n": 1, "t": ["a"]})
    for bad in ("decay", ["decay"], 3):
        with pytest.raises(TypeError, match="modifiers: expected a dict"):
            col.search([1, 0], modifiers=bad)
    for bad in ({"decay": {"half_life_days": 1}}, {"decay": {"field": "n", "half_life_days": 1, "speed": 2}}):
        with pytest.raises(ValueError, match="a decay takes field"):
            col.search([1, 0], modifiers=bad)
    for bad in ({"$has": 1}, {"$has_any": [1]}, {"$has_all": ["a", 1]}):
        with pytest.raises(TypeError):
            col.search([1, 0], filter={"t": bad})
    for bad in ("n", 5, [("n", 1)]):
        with pytest.raises(TypeError, match="metadata: expected a dict"):
            col.set_metadata(1, bad)
    for bad in (-1, 1.5, True, "3", None):
        with pytest.raises(ValueError, match="k must be a whole number"):
            col.recommend([1], k=bad)
    assert col.recommend([1], k=0) == [] and col.get(1)["metadata"] == {"n": 1, "t": ["a"]}


def test_settings_and_state_of_a_collection(tmp_path):
    col = hl.Collection(path=str(tmp_path / "c"), dim=2, metric="l2", maintenance="manual", ttl=True, ef=77, bm25_avg_doc_length=12.5, durability="buffered")
    assert (col.options.ef, col.options.bm25.avg_doc_length, col.durable) == (77, 12.5, True)
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="avg_doc_length"):
            hl.Collection(dim=2, bm25_avg_doc_length=bad)
    seen = hl.Metrics()
    col.observe(seen, name="c")
    before = col.unsynced_log_bytes()
    col.add(1, [1, 0], text="one", metadata={"a": np.array(["x", "y"])}, expires_at=4e12)
    col.add(2, [2, 0])
    assert col.unsynced_log_bytes() > before
    df = col.to_pandas()
    assert str(df["expires_at"].dtype) == "Int64" and df["expires_at"][0] == 4 * 10**12 and pd.isna(df["expires_at"][1])
    assert list(df["a"][0]) == ["x", "y"]
    assert "2 documents, dim 2, text True" in repr(col)
    col.checkpoint()
    assert col.unsynced_log_bytes() == 0
    col.search([1, 0], k=1)
    name = next(line.split("_bucket")[0] for line in seen.prometheus().splitlines() if "search" in line and "seconds_bucket" in line)
    labels = {"index": "c"}
    assert np.isnan(seen.quantile(name, 0.5, index="nobody")) and seen.value(name, index="nobody") == 0
    assert isinstance(seen.quantile(name, 0.5, **labels), float)
    col.close()
    assert "closed" in repr(col)


def test_adapters_keep_metadata_of_any_kind():
    """What the LangChain and LlamaIndex stores do with metadata (needs neither of them)."""
    from hnsw_lite_lib import _rag

    when = datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc)
    given = {"i": np.int64(3), "f": np.float32(0.5), "b": np.bool_(True), "s": "x", "tags": ["a", "b"], "when": when, "day": datetime.date(2026, 1, 2),
             "n64": np.datetime64("2026-01-02"), "none": None, "nested": {"a": [1, np.int64(2)], "at": when}, "array": np.array([1.5, 2]), "set": {"b", "a"},
             "twice": ["a", "a"], "empty": [], "big": 1 << 70, "inf": float("inf"), "": "no name"}
    schema = {}
    stored = _rag.split_metadata(given, schema)
    assert schema == {"i": "int", "f": "float", "b": "bool", "s": "keyword", "tags": "tags", "when": "int", "day": "int", "n64": "int"}
    assert stored["when"] == stored["day"] == stored["n64"] == 1767312000000
    back = _rag.join_metadata(stored)
    assert back == {"i": 3, "f": 0.5, "b": True, "s": "x", "tags": ["a", "b"], "when": "2026-01-02T00:00:00+00:00", "day": "2026-01-02", "n64": "2026-01-02",
                    "none": None, "nested": {"a": [1, 2], "at": "2026-01-02T00:00:00+00:00"}, "array": [1.5, 2.0], "set": ["a", "b"], "twice": ["a", "a"],
                    "empty": [], "big": 1 << 70, "inf": float("inf"), "": "no name"}
    with pytest.warns(UserWarning, match="filters will not see it"):  # another type than the field has: kept, not searched
        assert _rag.join_metadata(_rag.split_metadata({"i": "three"}, schema)) == {"i": "three"}
    assert _rag.split_metadata({"f": 2}, schema) == {"f": 2} and _rag.split_metadata(None, schema) == {}
    for bad, error in (({"x": object()}, TypeError), ({"x": {"y": b"z"}}, TypeError), ({5: 1}, TypeError), ({_rag.EXTRA: 1}, ValueError)):
        with pytest.raises(error, match="metadata"):
            _rag.split_metadata(bad, {})
    assert [_rag.similarity(m, 0.5, 4) for m in (hl.Metric.COSINE, hl.Metric.INNER_PRODUCT, hl.Metric.HAMMING, hl.Metric.L2, hl.Metric.L1)] == [0.5, -0.5, 0.875, 1 / 1.5, 1 / 1.5]
