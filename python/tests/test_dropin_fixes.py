"""The compatible modules where replacing a library goes wrong quietly: data that must not be
lost, mixed up or left half-written, arguments that must not be ignored, and answers that
must be the real library's.

The tests named *_like_real_* run the same operations against the real package, and are
skipped where it is not installed.
"""
import os
import random
import subprocess
import sys
import textwrap
import time
import uuid

import numpy as np
import pytest

import hnsw_lite_lib as hl
from hnsw_lite_lib import annoy as hl_annoy
from hnsw_lite_lib import chromadb as C
from hnsw_lite_lib import faiss as F
from hnsw_lite_lib import qdrant as Q
from hnsw_lite_lib import usearch as hl_usearch
from hnsw_lite_lib import voyager as hl_voyager

M = Q.models
RNG = np.random.default_rng(7)
X = RNG.normal(size=(60, 8)).astype(np.float32)


def chroma(path, **kw):
    return C.PersistentClient(str(path), **kw)


def chroma_state(col):
    """Everything a collection holds, whatever the order."""
    got = col.get(include=["embeddings", "metadatas", "documents"])
    return {i: (np.round(np.asarray(e), 5).tolist(), m, d) for i, e, m, d in zip(got["ids"], got["embeddings"], got["metadatas"], got["documents"])}


def qdrant(client, name="t", size=2, distance="DOT", models=M):
    client.create_collection(name, vectors_config=models.VectorParams(size=size, distance=getattr(models.Distance, distance)))
    return client


def match(key, value, models=M):
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


# ---------------------------------------------------------------- ids given by the index


@pytest.mark.parametrize("make", [hl.HnswIndex, hl.FlatIndex])
def test_automatic_ids_never_collide(make, tmp_path):
    index = make(8, "l2")
    assert index.add(X[:5]).tolist() == [0, 1, 2, 3, 4]
    index.remove(1)
    assert index.add(X[5:8]).tolist() == [5, 6, 7]
    index.add([8, 40], X[8:10])
    given = index.add(X[10]).tolist()
    assert len(given) == 1 and len(index) == 10
    index.save(str(tmp_path / "i"))
    index = make.load(str(tmp_path / "i"))
    index.add(X[11:50])
    assert len(index) == 49
    assert index.add([100], X[:1]) is None


def test_automatic_ids_take_one_metadata_dict():
    index = hl.HnswIndex(8, "l2")
    i = int(index.add(X[0], metadata={"a": 1})[0])
    assert index.get_metadata(i) == {"a": 1}
    index.add(X[1:3], metadata=[{"a": 2}, {"a": 3}])
    assert index.count_where(hl.Filter.ge("a", 2)) == 2


# ---------------------------------------------------------------- Chroma: files


def test_chroma_names_cannot_leave_the_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("mine")
    client = chroma(tmp_path / "db")
    for name in ("../outside", "..", "a/b", "/etc", "ab", "a b", ".abc", "abc.", "x" * 513, "", 5, "a\\b", "abc\n"):
        with pytest.raises(ValueError):
            client.create_collection(name)
        with pytest.raises(ValueError):
            client.delete_collection(name)
    col = client.create_collection("good")
    for name in ("../outside", "ab"):
        with pytest.raises(ValueError):
            col.modify(name=name)
    assert (outside / "keep.txt").read_text() == "mine"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["db", "outside"]


def test_chroma_reset_is_off_by_default_and_deletes_only_collections(tmp_path):
    root = tmp_path / "db"
    root.mkdir()
    (root / "notes.txt").write_text("mine")
    (root / "folder").mkdir()
    (root / "folder" / "a.txt").write_text("mine")
    client = chroma(root)
    client.create_collection("docs").add(ids="a", embeddings=[[1.0, 2.0]])
    with pytest.raises(C.AuthorizationError):
        client.reset()
    assert client.get_collection("docs").count() == 1
    client = chroma(root, settings=C.Settings(allow_reset=True))
    assert client.reset() and client.list_collections() == []
    assert sorted(p.name for p in root.iterdir()) == [".lock", "folder", "notes.txt"]
    assert (root / "folder" / "a.txt").read_text() == "mine"


def test_chroma_and_qdrant_share_a_directory_without_seeing_each_other(tmp_path):
    chroma(tmp_path).create_collection("docs").add(ids="a", embeddings=[[1.0, 2.0]])
    q = qdrant(Q.QdrantClient(path=tmp_path), "points")
    assert [c.name for c in q.get_collections().collections] == ["points"]
    assert [c.name for c in chroma(tmp_path).list_collections()] == ["docs"]


def test_a_directory_of_the_real_library_is_refused_untouched(tmp_path):
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "chroma.sqlite3").write_bytes(b"real")
    with pytest.raises(ValueError, match="hnsw-lite-migrate chroma"):
        chroma(tmp_path / "c")
    (tmp_path / "q" / "collection").mkdir(parents=True)
    (tmp_path / "q" / "meta.json").write_text("{}")
    with pytest.raises(ValueError, match="qdrant-client"):
        Q.QdrantClient(path=str(tmp_path / "q"))
    assert (tmp_path / "c" / "chroma.sqlite3").read_bytes() == b"real"


def test_chroma_rename_lasts(tmp_path):
    client = chroma(tmp_path)
    col = client.create_collection("first", metadata={"hnsw:space": "cosine"})
    col.add(ids=["a"], embeddings=[[1.0, 2.0]], documents=["d"])
    client.create_collection("other")
    with pytest.raises(ValueError):
        col.modify(name="other")
    col.modify(name="second", metadata={"owner": "me"})
    assert client.get_collection("second").count() == 1
    with pytest.raises(ValueError):
        client.get_collection("first")
    client = chroma(tmp_path)
    assert sorted(c.name for c in client.list_collections()) == ["other", "second"]
    col = client.get_collection("second")
    assert col.metadata == {"owner": "me"}
    assert col.query(query_embeddings=[[1.0, 2.0]], n_results=1)["distances"][0][0] == pytest.approx(0, abs=1e-6)  # still cosine
    with pytest.raises(ValueError):
        col.modify(metadata={"hnsw:space": "l2"})
    client.delete_collection("second")
    assert [c.name for c in chroma(tmp_path).list_collections()] == ["other"]


# ---------------------------------------------------------------- Chroma: changes


BAD_BATCHES = {
    "nan": dict(ids=["b", "c"], embeddings=[[1.0, 1.0], [float("nan"), 1.0]]),
    "dimension": dict(ids=["b", "c"], embeddings=[[1.0, 1.0], [1.0, 1.0, 1.0]]),
    "nested": dict(ids=["b", "c"], embeddings=[[1.0, 1.0], [1.0, 1.0]], metadatas=[{"x": 1}, {"x": {"y": 1}}]),
    "object": dict(ids=["b", "c"], embeddings=[[1.0, 1.0], [1.0, 1.0]], metadatas=[{"x": 1}, {"x": object()}]),
    "lengths": dict(ids=["b", "c"], embeddings=[[1.0, 1.0]]),
    "metadata length": dict(ids=["b", "c"], embeddings=[[1.0, 1.0]] * 2, metadatas=[{"x": 1}]),
    "repeated": dict(ids=["b", "b"], embeddings=[[1.0, 1.0]] * 2),
    "empty id": dict(ids=["b", ""], embeddings=[[1.0, 1.0]] * 2),
}


@pytest.mark.parametrize("bad", list(BAD_BATCHES))
@pytest.mark.parametrize("persistent", [False, True])
def test_chroma_a_failed_change_changes_nothing(bad, persistent, tmp_path):
    client = chroma(tmp_path) if persistent else C.EphemeralClient()
    col = client.create_collection("docs")
    col.add(ids=["a"], embeddings=[[1.0, 2.0]], metadatas=[{"x": 1}], documents=["old"])
    before = chroma_state(col)
    batch = dict(BAD_BATCHES[bad])
    for change in (col.add, col.upsert):
        with pytest.raises((ValueError, TypeError)):
            change(**batch)
        assert chroma_state(col) == before
    batch["ids"] = ["a" if i == "b" else i for i in batch["ids"]]  # a stored one first, then the bad one
    with pytest.raises((ValueError, TypeError)):
        col.upsert(**batch)
    assert chroma_state(col) == before
    if persistent:
        assert chroma_state(chroma(tmp_path).get_collection("docs")) == before
    col.add(ids=["b", "c"], embeddings=[[1.0, 1.0], [2.0, 2.0]])
    assert col.count() == 3


def test_chroma_metadata_is_merged_and_none_removes(tmp_path):
    col = chroma(tmp_path).create_collection("docs")
    col.add(ids=["a"], embeddings=[[1.0, 2.0]], metadatas=[{"x": 1, "y": "k"}], documents=["old"])
    col.update(ids=["a", "unknown"], metadatas=[{"x": 2}, {"x": 9}])
    assert col.count() == 1
    assert chroma_state(col)["a"] == ([1.0, 2.0], {"x": 2, "y": "k"}, "old")
    col.update(ids="a", metadatas={"y": None})
    assert col.get(where={"y": "k"})["ids"] == []
    col.upsert(ids=["a"], embeddings=[[3.0, 4.0]], metadatas=[{"z": True}])
    assert chroma_state(col)["a"] == ([3.0, 4.0], {"x": 2, "z": True}, "old")
    assert chroma_state(chroma(tmp_path).get_collection("docs")) == chroma_state(col)


def test_chroma_returned_metadata_is_a_copy():
    col = C.EphemeralClient().create_collection("docs", metadata={"k": 1})
    given = {"tags": ["p"]}
    col.add(ids=["a"], embeddings=[[1.0, 2.0]], metadatas=[given])
    given["tags"].append("q")
    col.get()["metadatas"][0]["tags"].append("r")
    col.metadata["k"] = 2
    assert col.get()["metadatas"] == [{"tags": ["p"]}] and col.metadata == {"k": 1}


def test_chroma_numpy_values_are_saved(tmp_path):
    col = chroma(tmp_path).create_collection("docs")
    col.add(ids=["a"], embeddings=X[:1], metadatas=[{"n": np.int64(3), "f": np.float32(0.5), "b": np.bool_(True), "s": np.str_("t")}])
    got = chroma(tmp_path).get_collection("docs").get(where={"n": np.int64(3)})
    assert got["metadatas"] == [{"n": 3, "f": 0.5, "b": True, "s": "t"}]


def test_chroma_an_empty_filter_does_not_delete_everything():
    col = C.EphemeralClient().create_collection("docs")
    col.add(ids=["a"], embeddings=[[1.0, 2.0]])
    for kw in ({}, {"where": {}}, {"where_document": {}}):
        with pytest.raises(ValueError):
            col.delete(**kw)
    col.delete(ids=[])
    assert col.count() == 1


def test_chroma_text_needs_an_embedding_function():
    client = C.EphemeralClient()
    col = client.create_collection("docs")
    with pytest.raises(ValueError, match="embedding_function"):
        col.add(ids=["a"], documents=["text"])
    with pytest.raises(ValueError, match="embedding_function"):
        col.query(query_texts=["text"])
    col = client.get_collection("docs", embedding_function=lambda texts: [[len(t), 1.0] for t in texts])
    col.add(ids=["a", "b"], documents=["text", "longer text"])
    assert col.query(query_texts="abcd", n_results=1)["ids"] == [["a"]]
    col.update(ids=["a"], documents=["a much longer text"])  # embedded again
    assert col.query(query_texts="abcd", n_results=1)["ids"] == [["b"]]


def test_chroma_clients(tmp_path):
    for make in (C.HttpClient, C.CloudClient):
        with pytest.raises(NotImplementedError):
            make(host="localhost", port=8000)
    with pytest.raises(NotImplementedError):
        C.EphemeralClient(tenant="acme")
    C.Client(C.Settings(is_persistent=True, persist_directory=str(tmp_path / "p"))).create_collection("docs")
    assert chroma(tmp_path / "p", tenant="default_tenant", database="default_database").count_collections() == 1


# ---------------------------------------------------------------- interrupted writes


def test_a_full_disk_leaves_memory_and_files_as_they_were(tmp_path, monkeypatch):
    col = chroma(tmp_path).create_collection("docs")
    col.add(ids=["a", "b"], embeddings=X[:2], metadatas=[{"x": 1}, {"x": 2}])
    before = chroma_state(col)

    def full(*args):
        raise OSError(28, "No space left on device")

    for name in ("fsync", "replace"):
        with monkeypatch.context() as patch:
            patch.setattr(os, name, full)
            for change in (lambda: col.add(ids=["c"], embeddings=X[2:3]), lambda: col.upsert(ids=["a"], embeddings=X[3:4], metadatas=[{"new": 1}]),
                           lambda: col.delete(ids=["b"]), lambda: col.modify(name="changed")):
                with pytest.raises(OSError):
                    change()
        assert col.name == "docs" and chroma_state(col) == before
        assert chroma_state(chroma(tmp_path).get_collection("docs")) == before
    col.add(ids=["c"], embeddings=X[2:3])
    assert chroma(tmp_path).get_collection("docs").count() == 3


@pytest.mark.skipif(os.name == "nt", reason="kills a process with a POSIX signal")
def test_a_killed_process_leaves_a_whole_collection(tmp_path):
    """Killed at any moment, a collection reopens with vectors and metadata of the same change."""
    program = textwrap.dedent("""
        import sys
        from hnsw_lite_lib import chromadb
        col = chromadb.PersistentClient(sys.argv[1]).get_or_create_collection("docs")
        n = int(sys.argv[2])
        while True:
            n += 1
            ids = [f"d{i}" for i in range(20)] + [f"n{n}"]
            col.upsert(ids=ids, embeddings=[[float(n), float(i)] for i in range(21)], metadatas=[{"n": n}] * 21)
            print(n, flush=True)
    """)
    last = 0
    for attempt in range(8):
        run = subprocess.Popen([sys.executable, "-c", program, str(tmp_path), str(last)], stdout=subprocess.PIPE, text=True)
        for _ in range(1 + attempt % 3):
            last = int(run.stdout.readline())
        if attempt % 2:
            time.sleep(random.Random(attempt).random() * 0.02)
        run.kill()
        rest = run.communicate()[0].split()
        last = int(rest[-1]) if rest else last
        got = chroma(tmp_path).get_collection("docs").get(include=["embeddings", "metadatas"])
        seen = {i: (e[0], m["n"]) for i, e, m in zip(got["ids"], got["embeddings"], got["metadatas"])}
        whole = {seen[f"d{i}"] for i in range(20)}
        assert len(whole) == 1, whole
        (vector, n), = whole
        assert vector == n and n in (last, last + 1)  # what was reported done is there
        assert all(v == m for v, m in seen.values())
        last = int(n)


def test_only_the_files_in_use_are_kept(tmp_path):
    client = chroma(tmp_path)
    col = client.create_collection("docs")
    for i in range(5):
        col.add(ids=[str(i)], embeddings=X[i:i + 1])
    folder, = (p for p in tmp_path.iterdir() if p.is_dir())
    assert len(list(folder.iterdir())) == 2
    (folder / "index-left-by-a-crash.hnsw").write_bytes(b"half")
    col = chroma(tmp_path).get_collection("docs")
    assert col.count() == 5
    col.add(ids=["5"], embeddings=X[5:6])
    assert len(list(folder.iterdir())) == 2


def test_a_damaged_state_is_reported(tmp_path):
    chroma(tmp_path).create_collection("docs")
    folder, = (p for p in tmp_path.iterdir() if p.is_dir())
    (folder / "state.json").write_text("{")
    with pytest.raises(ValueError, match="damaged"):
        chroma(tmp_path)


# ---------------------------------------------------------------- Qdrant


def test_qdrant_never_pretends_to_be_connected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for args, kw in (((), {}), (("http://localhost:6333",), {}), (("localhost",), {}), ((), {"url": "http://localhost:6333"}),
                     ((), {"host": "localhost", "port": 6333}), ((), {"url": "https://x.cloud", "api_key": "k"})):
        with pytest.raises(NotImplementedError, match="server"):
            Q.QdrantClient(*args, **kw)
    with pytest.raises(ValueError):
        Q.QdrantClient(":memory:", path=str(tmp_path / "q"))
    assert list(tmp_path.iterdir()) == []


def test_qdrant_names_cannot_leave_the_directory(tmp_path):
    (tmp_path / "outside").mkdir()
    client = Q.QdrantClient(path=str(tmp_path / "db"))
    for name in ("../outside", "..", ".", "a/b", "a\\b", "", "a:b"):
        with pytest.raises(ValueError):
            qdrant(client, name)
        assert client.delete_collection(name) is False
    assert sorted(p.name for p in tmp_path.iterdir()) == ["db", "outside"]


def test_qdrant_options_that_would_change_the_answer_are_refused():
    client = qdrant(Q.QdrantClient(":memory:"))
    client.upsert("t", [M.PointStruct(id=1, vector=[1.0, 2.0])], wait=True, ordering="weak")
    client.query_points("t", query=[1.0, 0.0], timeout=3, consistency="all", using=None)
    for kw in ({"prefetch": []}, {"using": "title"}, {"lookup_from": "other"}):
        with pytest.raises(NotImplementedError, match=list(kw)[0]):
            client.query_points("t", query=[1.0, 0.0], **kw)
    with pytest.raises(NotImplementedError, match="sparse_vectors_config"):
        client.create_collection("s", vectors_config=M.VectorParams(size=2, distance=M.Distance.DOT), sparse_vectors_config={"a": 1})
    with pytest.raises(NotImplementedError):
        client.create_collection("s", vectors_config={"title": M.VectorParams(size=2, distance=M.Distance.DOT)})
    with pytest.raises(NotImplementedError):
        client.scroll("t", with_payload=object())
    with pytest.raises(ValueError):
        client.scroll("t", scroll_filter=M.Filter(must=[M.FieldCondition(key="x")]))
    assert not client.collection_exists("s")


@pytest.mark.parametrize("bad", [
    dict(id=3, vector=[1.0, 2.0, 3.0]), dict(id=3, vector=[1.0, float("nan")]), dict(id=3, vector=None), dict(id=-1, vector=[1.0, 2.0]),
    dict(id=1.5, vector=[1.0, 2.0]), dict(id=3, vector=[1.0, 2.0], payload={"x": object()})])
def test_qdrant_a_failed_upsert_changes_nothing(bad, tmp_path):
    client = qdrant(Q.QdrantClient(path=str(tmp_path)))
    client.upsert("t", [M.PointStruct(id=1, vector=[1.0, 2.0], payload={"x": 1})])
    before = client.scroll("t", with_vectors=True)
    with pytest.raises((ValueError, TypeError)):
        client.upsert("t", [M.PointStruct(id=1, vector=[9.0, 9.0], payload={"x": 2}), M.PointStruct(id=2, vector=[1.0, 1.0]), M.PointStruct(**bad)])
    assert client.scroll("t", with_vectors=True) == before
    assert Q.QdrantClient(path=str(tmp_path)).scroll("t", with_vectors=True) == before
    client.upsert("t", [M.PointStruct(id=2, vector=[1.0, 1.0])])
    assert client.count("t").count == 2


def test_qdrant_payloads_keep_their_shape(tmp_path):
    payload = {"user": {"name": "a", "tags": ["x", {"deep": 1}]}, "n": [1, 2.5, None], "none": None, "big": 2**70, "u": "é"}
    client = qdrant(Q.QdrantClient(path=str(tmp_path)))
    client.upsert("t", [M.PointStruct(id=1, vector=[1.0, 2.0], payload=payload), M.PointStruct(id="1", vector=[1.0, 2.0], payload={"n": "text"})])
    client = Q.QdrantClient(path=str(tmp_path))
    assert client.retrieve("t", [1])[0].payload == payload
    assert client.retrieve("t", ["1"])[0].payload == {"n": "text"}  # another point than 1
    client.set_payload("t", {"n": {"a": 1}}, points=[1])
    assert client.count("t", M.Filter(must=[match("n.a", 1)])).count == 1
    client.delete_payload("t", ["user"], points=M.Filter(must=[match("big", 2**70)]))
    assert "user" not in client.retrieve("t", [1])[0].payload
    assert client.query_points("t", query=[1.0, 0.0], limit=1, with_payload=["u"], query_filter=M.Filter(must=[match("u", "é")])).points[0].payload == {"u": "é"}


def test_qdrant_payload_changes_report_points_that_are_missing():
    client = qdrant(Q.QdrantClient(":memory:"))
    client.upsert("t", [M.PointStruct(id=1, vector=[1.0, 2.0], payload={"x": 1})])
    for change in (lambda: client.set_payload("t", {"y": 2}, points=[1, 5]), lambda: client.delete_payload("t", ["y"], points=M.PointIdsList(points=[5]))):
        with pytest.raises(KeyError, match="5"):
            change()
    assert client.retrieve("t", [1])[0].payload == {"x": 1}
    client.set_payload("t", {"y": 2}, points=M.Filter(must=[match("x", 9)]))  # matching none is no error
    client.delete("t", points_selector=[5])


# ---------------------------------------------------------------- the other modules


def test_faiss_flat_renumbers_after_a_removal(tmp_path):
    index = F.IndexFlatL2(8)
    index.add(X[:5])
    assert index.remove_ids(np.array([0, 2])) == 2
    assert index.ntotal == 3
    assert index.search(X[[1, 3, 4]], 1)[1].ravel().tolist() == [0, 1, 2]
    index.add(X[5:6])
    assert index.search(X[5:6], 1)[1].tolist() == [[3]]
    F.write_index(index, str(tmp_path / "i"))
    index = F.read_index(str(tmp_path / "i"))
    index.add(X[6:7])
    assert index.search(X[6:7], 1)[1].tolist() == [[4]]


def test_faiss_idmap_survives_a_failed_add():
    index = F.IndexIDMap2(F.IndexFlatL2(8))
    index.add_with_ids(X[:2], np.array([10, 20]))
    bad = X[2:4].copy()
    bad[1, 0] = np.nan
    with pytest.raises(Exception):
        index.add_with_ids(bad, np.array([30, 40]))
    assert index.ntotal == 2 and index.search(X[2:3], 4)[1].tolist()[0][2:] == [-1, -1]
    index.add_with_ids(X[2:4], np.array([30, 40]))
    assert index.search(X[:4], 1)[1].ravel().tolist() == [10, 20, 30, 40]


def test_faiss_says_what_to_do_with_what_it_lacks(tmp_path):
    (tmp_path / "real").write_bytes(b"IxF2" + bytes(64))
    with pytest.raises(RuntimeError, match="hnsw-lite-migrate faiss"):
        F.read_index(str(tmp_path / "real"))
    with pytest.raises(ValueError, match="hnsw-lite has"):
        F.index_factory(8, "IVF100,Flat")
    with pytest.raises(RuntimeError):
        F.IndexFlatL2(8).reconstruct(0)


@pytest.mark.parametrize("module", ["voyager", "usearch"])
def test_voyager_and_usearch_store_nothing_of_a_bad_batch(module):
    index = hl_voyager.Index(hl_voyager.Space.Euclidean, 8) if module == "voyager" else hl_usearch.Index(ndim=8, metric="l2sq")
    add = (lambda v, k: index.add_items(v, k)) if module == "voyager" else (lambda v, k: index.add(k, v))
    add(X[:3], np.array([0, 1, 2]))
    bad = X[3:6].copy()
    bad[2, 0] = np.inf
    for keys in ([3, 4, 5], [0, 1, 5]):  # new ones; stored ones among them
        with pytest.raises(Exception):
            add(bad, np.array(keys))
        assert len(index) == 3
        found = index.query(X[0], k=1)[0] if module == "voyager" else index.search(X[0], 1).keys
        assert int(found[0]) == 0


def test_usearch_multi_is_refused():
    with pytest.raises(NotImplementedError):
        hl_usearch.Index(ndim=8, multi=True)


def test_annoy_items_out_of_range_and_gaps():
    index = hl_annoy.AnnoyIndex(8, "euclidean")
    index.add_item(0, X[0])
    index.add_item(2, X[2])
    index.build(5)
    assert index.get_item_vector(1) == [0.0] * 8
    for i in (3, -1):
        with pytest.raises(IndexError):
            index.get_item_vector(i)


# ---------------------------------------------------------------- against the real libraries


KEYS = ("a", "b", "c")
VALUES = (0, 1, 2, 3, -1, 1.0, 2.5, True, False, "1", "x", "y", "")


def test_chroma_like_real_chroma():
    """1,200 random operations and filters, mixed types under one key included."""
    real = pytest.importorskip("chromadb")
    rng = random.Random(3)
    for space in ("l2", "cosine", "ip"):
        name = f"fixes-{uuid.uuid4().hex}"
        ours, theirs = (c.create_collection(name, metadata={"hnsw:space": space}) for c in (C.EphemeralClient(), real.EphemeralClient()))

        def metadata(none):
            kinds = VALUES + ((None,) if none else ()) + ([1, 2], ["x", "y"], [True])
            return {k: rng.choice(kinds) for k in rng.sample(KEYS, rng.randint(1, 3))}

        def where(depth=0):
            if depth < 2 and rng.random() < 0.3:
                return {rng.choice(("$and", "$or")): [where(depth + 1) for _ in range(rng.randint(2, 3))]}
            op = rng.choice(("$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$contains", "$not_contains", None))
            if op in ("$gt", "$gte", "$lt", "$lte"):
                value = rng.choice((-1, 0, 1, 2, 3, 1.0))
            elif op in ("$in", "$nin"):
                kind = rng.choice((int, str, bool))
                value = rng.sample([v for v in VALUES if type(v) is kind], 2)
            else:
                value = rng.choice([v for v in VALUES if v != 2.5])  # (which the real one takes for 2 where integers are stored)
            return {rng.choice(KEYS): value if op is None else {op: value}}

        same = asked = 0
        for step in range(400):
            what = rng.random()
            ids = rng.sample([f"id{i}" for i in range(40)], rng.randint(1, 6))
            if what < 0.35:
                change = rng.choice(("add", "upsert", "update"))
                if change == "update":  # (the real one sometimes keeps the vector of an update it ignored)
                    ids = [i for i in ids if i in ours._store]
                    if not ids:
                        continue
                kw = dict(ids=ids, embeddings=[[rng.gauss(0, 1) for _ in range(4)] for _ in ids], metadatas=[metadata(change == "update") for _ in ids])
                if rng.random() < 0.5:
                    kw["documents"] = [rng.choice(("red fox", "blue fox", "red car")) for _ in ids]
                for c in (ours, theirs):
                    getattr(c, change)(**kw)
            elif what < 0.4:
                for c in (ours, theirs):
                    c.delete(ids=ids[:2])
            elif what < 0.75:
                w = where()
                a, b = (set(c.get(where=w)["ids"]) for c in (ours, theirs))
                assert a == b, (space, step, w, [(i, c.get(ids=[i])["metadatas"]) for i in a ^ b for c in (ours, theirs)])
            elif what < 0.85:
                d = rng.choice(({"$contains": "red"}, {"$not_contains": "fox"}, {"$or": [{"$contains": "blue"}, {"$contains": "car"}]}))
                assert sorted(ours.get(where_document=d)["ids"]) == sorted(theirs.get(where_document=d)["ids"]), (step, d)
            else:
                w = where() if rng.random() < 0.5 else None
                q = np.array([0.3, -0.2, 0.5, 0.1])
                b = theirs.query(query_embeddings=[q.tolist()], n_results=5, where=w)
                a = ours.query(query_embeddings=[q.tolist()], n_results=5, where=w)
                # The real one searches a graph too and now and then misses a neighbor, so the order is checked against every distance.
                stored = ours.get(where=w, include=["embeddings", "metadatas", "documents"])
                v = np.array(stored["embeddings"]).reshape(-1, 4)
                dots, norms = v @ q, np.linalg.norm(v, axis=1) * np.linalg.norm(q)
                exact = ((v - q) ** 2).sum(1) if space == "l2" else 1 - dots if space == "ip" else 1 - dots / norms
                best = np.argsort(exact)[:5]
                assert a["ids"][0] == [stored["ids"][i] for i in best], (space, step, w)
                np.testing.assert_allclose(a["distances"][0], exact[best], atol=1e-4)
                assert a["metadatas"][0] == [stored["metadatas"][i] for i in best] and a["documents"][0] == [stored["documents"][i] for i in best]
                theirs_by_id = dict(zip(b["ids"][0], b["distances"][0]))
                for i, d in zip(a["ids"][0], a["distances"][0]):
                    assert d == pytest.approx(theirs_by_id.get(i, d), abs=1e-3), (space, step, i)
                same += a["ids"] == b["ids"]
                asked += 1
        assert same > 0.8 * asked > 0
        a, b = chroma_state(ours), chroma_state(theirs)
        assert a.keys() == b.keys() and len(a) > 10
        for i in a:
            np.testing.assert_allclose(a[i][0], b[i][0], atol=1e-4)
            assert a[i][1:] == b[i][1:], i


def test_chroma_refuses_what_real_chroma_refuses():
    real = pytest.importorskip("chromadb")
    cases = [lambda c, n: c.create_collection("a/b"), lambda c, n: c.create_collection(".."), lambda c, n: c.create_collection("ab"),
             lambda c, n: c.get_collection("missing"), lambda c, n: c.delete_collection("missing"), lambda c, n: c.reset(),
             lambda c, n: c.get_collection(n).add(ids=["b"], embeddings=[[1, float("nan")]]), lambda c, n: c.get_collection(n).add(ids=["b"], embeddings=[[1, 1, 1]]),
             lambda c, n: c.get_collection(n).add(ids=["b", "b"], embeddings=[[1, 1]] * 2), lambda c, n: c.get_collection(n).add(ids=["b"], embeddings=[[1, 1]], metadatas=[{"x": {"y": 1}}]),
             lambda c, n: c.get_collection(n).delete(), lambda c, n: c.get_collection(n).modify(metadata={"hnsw:space": "ip"}),
             lambda c, n: c.get_collection(n).query(query_embeddings=[[1, 1, 1]]), lambda c, n: c.get_collection(n).query(query_embeddings=[[1, 1]], n_results=0)]
    for client in (C.EphemeralClient(), real.EphemeralClient()):
        name = f"refuse-{uuid.uuid4().hex}"
        client.create_collection(name).add(ids=["a"], embeddings=[[1, 2]])
        for number, case in enumerate(cases):
            with pytest.raises(Exception):
                case(client, name)
                pytest.fail(f"case {number} was accepted by {type(client).__module__}", pytrace=False)
            assert client.get_collection(name).count() == 1, number


def test_qdrant_like_real_qdrant():
    """Random payloads (nested, lists, mixed types) and filters: the same points and scores."""
    real = pytest.importorskip("qdrant_client")
    rng = random.Random(5)

    def payload(depth=0):
        out = {}
        for k in rng.sample(KEYS, rng.randint(0, 3)):
            kind = rng.random()
            out[k] = (payload(1) if kind < 0.2 else [payload(1), payload(1)] if kind < 0.3 else None if kind < 0.35 else
                      rng.sample(VALUES, 2) if kind < 0.5 else rng.choice(VALUES)) if depth == 0 else rng.choice(VALUES)
        return out

    def condition(depth=0):
        """For either library: a function of its models."""
        kind = rng.random()
        if depth == 0 and kind < 0.15:
            return flt(1)
        key = rng.choice(KEYS)
        if rng.random() < 0.4:
            key += rng.choice((".", "[].")) + rng.choice(KEYS)
        if kind < 0.55:
            value = rng.choice([v for v in VALUES if type(v) is not float])
            return lambda m: match(key, value, m)
        if kind < 0.75:
            values = rng.choice(([1, 2], ["x", "y"], [3], ["1"]))
            return lambda m: m.FieldCondition(key=key, match=m.MatchAny(any=values))
        bounds = {rng.choice(("gt", "gte")): rng.choice((-1, 0, 1, 2.5)), **({rng.choice(("lt", "lte")): rng.choice((1, 2, 3))} if rng.random() < 0.5 else {})}
        return lambda m: m.FieldCondition(key=key, range=m.Range(**bounds))

    def flt(depth=0):
        parts = {name: [condition(depth) for _ in range(rng.randint(1, 2))] for name in ("must", "should", "must_not") if rng.random() < 0.5}
        return lambda m: m.Filter(**{name: [c(m) for c in cs] for name, cs in parts.items()})

    for distance in ("COSINE", "DOT", "EUCLID", "MANHATTAN"):
        sides = [(qdrant(lib.QdrantClient(":memory:"), size=4, distance=distance, models=lib.models), lib.models) for lib in (Q, real)]
        for _ in range(12):
            points = [(rng.randrange(60), [rng.gauss(0, 1) for _ in range(4)], payload()) for _ in range(10)]
            gone = [rng.randrange(60)]
            for client, m in sides:
                client.upsert("t", [m.PointStruct(id=i, vector=v, payload=p) for i, v, p in points])
                client.delete("t", points_selector=m.PointIdsList(points=gone))
                if points[0][0] not in gone:
                    client.set_payload("t", {"b": 1}, points=[points[0][0]])
            for _ in range(25):
                f, limit = flt(), rng.randint(1, 12)
                shown = f(M)
                pages = [client.scroll("t", scroll_filter=f(m), limit=limit) for client, m in sides]
                assert [[(p.id, p.payload) for p in page] for page, _ in pages][0] == [(p.id, p.payload) for p in pages[1][0]], shown
                assert pages[0][1] == pages[1][1], shown
                counts = [client.count("t", count_filter=f(m)).count for client, m in sides]
                assert counts[0] == counts[1], (shown, [sorted(p.id for p in c.scroll("t", scroll_filter=f(m), limit=99)[0]) for c, m in sides], sides[0][0].scroll("t", limit=99)[0])
                a, b = (client.query_points("t", query=[0.3, -0.2, 0.5, 0.1], query_filter=f(m), limit=limit).points for client, m in sides)
                assert [p.id for p in a] == [p.id for p in b], shown
                np.testing.assert_allclose([p.score for p in a], [p.score for p in b], rtol=1e-3, atol=1e-4)
        f = flt()
        for client, m in sides:
            client.delete("t", points_selector=m.FilterSelector(filter=f(m)))
        assert [p.id for p in sides[0][0].scroll("t", limit=99)[0]] == [p.id for p in sides[1][0].scroll("t", limit=99)[0]]


def test_faiss_like_real_faiss():
    """Adds and removals mixed: the same row numbers, ids and distances."""
    real = pytest.importorskip("faiss")
    rng = np.random.default_rng(11)
    for build in (lambda f: f.IndexFlatL2(8), lambda f: f.IndexFlatIP(8), lambda f: f.IndexIDMap(f.IndexFlatL2(8)), lambda f: f.IndexIDMap2(f.IndexFlatIP(8))):
        ours, theirs = build(F), build(real)
        for _ in range(25):
            x = rng.normal(size=(rng.integers(1, 9), 8)).astype(np.float32)
            if "IDMap" in type(ours).__name__:
                ids = rng.integers(0, 80, len(x))  # some more than once
                ours.add_with_ids(x, ids), theirs.add_with_ids(x, ids)
                gone = rng.integers(0, 80, 5)
            else:
                ours.add(x), theirs.add(x)
                gone = rng.integers(0, ours.ntotal + 3, 3)
            assert ours.remove_ids(gone) == theirs.remove_ids(gone)
            assert ours.ntotal == theirs.ntotal
            a, b = (i.search(x[:3], 6) for i in (ours, theirs))
            np.testing.assert_array_equal(a[1], b[1])
            np.testing.assert_allclose(a[0], b[0], rtol=1e-3, atol=1e-3)


def test_annoy_like_real_annoy():
    real = pytest.importorskip("annoy")
    a, b = hl_annoy.AnnoyIndex(8, "euclidean"), real.AnnoyIndex(8, "euclidean")
    for index in (a, b):
        for i in (0, 1, 4):
            index.add_item(i, X[i].tolist())
        index.build(5)
    assert a.get_n_items() == b.get_n_items() == 5
    for i in range(5):
        np.testing.assert_allclose(a.get_item_vector(i), b.get_item_vector(i), rtol=1e-6)
