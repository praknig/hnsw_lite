"""The compatible modules when things go wrong: damaged files, full disks, killed processes,
threads and several clients at once; what they do otherwise than the library on purpose; and
hnsw-lite-migrate. Needs no other library, except where a test says so."""
import errno
import io
import multiprocessing
import os
import pickle
import signal
import stat
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import hnsw_lite_lib as hl
from hnsw_lite_lib import _compat, _docstore, importers, migrate
from hnsw_lite_lib import annoy as A
from hnsw_lite_lib import chromadb as C
from hnsw_lite_lib import faiss as F
from hnsw_lite_lib import hnswlib as H
from hnsw_lite_lib import qdrant as Q
from hnsw_lite_lib import usearch as U
from hnsw_lite_lib import voyager as V

X = np.random.default_rng(3).normal(size=(60, 8)).astype("f4")
NAN = np.full((1, 8), np.nan, "f4")
M = Q.models
POSIX = pytest.mark.skipif(os.name == "nt", reason="POSIX only")


# ---------------------------------------------------------------- one index of each module

def voyager_(n):
    index = V.Index(V.Space.Euclidean, 8)
    index.add_items(X[:n])
    return index


def usearch_(n):
    index = U.Index(ndim=8)
    index.add(np.arange(n), X[:n])
    return index


def annoy_(n):
    index = A.AnnoyIndex(8, "euclidean")
    for i in range(n):
        index.add_item(i, X[i])
    index.build(5)
    return index


def flat(n):
    index = F.IndexFlatL2(8)
    index.add(X[:n])
    return index


def hnswlib_(n):
    index = H.Index("l2", 8)
    index.init_index(100)
    index.add_items(X[:n], np.arange(n))
    return index


def load_into(index, method, size):
    """Loads into an existing index."""
    def load(path):
        getattr(index, method)(path)
        return size(index)
    return load


FILES = {
    "voyager": (voyager_, lambda i, p: i.save(p), lambda p: len(V.Index.load(p)), RuntimeError),
    "usearch": (usearch_, lambda i, p: i.save(p), lambda p: len(U.Index.restore(p)), RuntimeError),
    "usearch view": (usearch_, lambda i, p: i.save(p), lambda p: len(U.Index.restore(p, view=True)), RuntimeError),
    "annoy": (annoy_, lambda i, p: i.save(p), lambda p: load_into(A.AnnoyIndex(8, "euclidean"), "load", lambda i: i.get_n_items())(p), OSError),
    "faiss": (flat, F.write_index, lambda p: F.read_index(p).ntotal, RuntimeError),
    "hnswlib": (hnswlib_, lambda i, p: i.save_index(p), lambda p: load_into(H.Index("l2", 8), "load_index", lambda i: i.get_current_count())(p), RuntimeError),
}


@pytest.mark.parametrize("kind", FILES)
def test_a_save_that_fails_leaves_the_old_file(tmp_path, monkeypatch, kind):
    make, save, load, _ = FILES[kind]
    path = str(tmp_path / "index")
    save(make(20), path)

    def full(fd):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(OSError, match="No space"):
        save(make(30), path)
    monkeypatch.undo()
    assert load(path) == 20
    assert os.listdir(tmp_path) == ["index"]  # nothing half-written left
    save(make(30), path)
    assert load(path) == 30


@pytest.mark.parametrize("kind", FILES)
def test_a_file_cut_short_or_damaged_is_one_clear_error(tmp_path, kind):
    make, save, load, error = FILES[kind]
    path = str(tmp_path / "index")
    save(make(20), path)
    with open(path, "rb") as f:
        whole = f.read()
    for size in sorted({0, 5, 15, 16, 20, 24, 60, *range(100, len(whole), max(1, len(whole) // 25)), len(whole) - 1}):
        with open(path, "wb") as f:
            f.write(whole[:size])
        with pytest.raises(error):
            load(path)
    with open(path, "wb") as f:  # a header claiming more than there is
        f.write(whole[:16] + b"\xff" * 8 + whole[24:])
    with pytest.raises(error):
        load(path)


def test_a_load_that_fails_leaves_the_index(tmp_path):
    bad = tmp_path / "bad"
    for kind, index, load, size in (("usearch", usearch_(5), "load", len), ("usearch", usearch_(5), "view", len),
                                    ("annoy", annoy_(5), "load", lambda i: i.get_n_items()),
                                    ("hnswlib", hnswlib_(5), "load_index", lambda i: i.get_current_count())):
        good = str(tmp_path / kind)
        FILES[kind][1](index, good)
        with open(good, "rb") as f:
            bad.write_bytes(f.read()[:-40])
        for path in (str(tmp_path / "missing"), str(bad)):
            with pytest.raises((OSError, RuntimeError)):
                getattr(index, load)(path)
            assert size(index) == 5
    index = usearch_(5)
    with pytest.raises(OSError):
        index.load(str(tmp_path / "missing"))
    assert 3 in index and index.search(X[3], 1).keys.tolist() == [3]


@POSIX
def test_saving_keeps_links_and_permissions(tmp_path):
    real, link = tmp_path / "real", tmp_path / "link"
    voyager_(5).save(str(real))
    os.chmod(real, 0o640)
    link.symlink_to(real)
    voyager_(6).save(link)
    assert link.is_symlink() and len(V.Index.load(real)) == 6
    assert stat.S_IMODE(real.stat().st_mode) == 0o640
    voyager_(5).save(os.devnull)  # not a file: written to, never replaced
    assert not os.path.isfile(os.devnull)


# ---------------------------------------------------------------- wrong input changes nothing

def test_a_refused_batch_changes_nothing_and_uses_no_ids():
    bad = np.concatenate([X[5:7], NAN])
    v = voyager_(5)
    for ids in (None, [7, 8, 9], [1, 2, 3], [1, 8, 9]):  # new, stored, and mixed ids
        with pytest.raises(ValueError):
            v.add_items(bad, ids)
    assert v.ids == set(range(5)) and np.array_equal(v[1], X[1])
    assert v.add_items(X[5:7]) == [5, 6]

    u = usearch_(5)
    for keys in (None, [7, 8, 9], [1, 2, 3], [1, 8, 9]):
        with pytest.raises(ValueError):
            u.add(keys, bad)
    assert u.keys.tolist() == list(range(5)) and np.array_equal(u[1], X[1])
    assert u.add(None, X[5:7]).tolist() == [5, 6]

    h = hnswlib_(5)
    h.init_index(10, allow_replace_deleted=True)
    h.add_items(X[:5], np.arange(5))
    h.mark_deleted(2)
    with pytest.raises(ValueError):
        h.add_items(bad, [1, 20, 21], replace_deleted=True)
    h.unmark_deleted(2)  # still there to be brought back
    assert h.get_ids_list() == list(range(5)) and np.array_equal(h.get_items([1])[0], X[1])

    b = H.BFIndex("l2", 8)
    b.init_index(10)
    with pytest.raises(ValueError):
        b.add_items(bad, [1, 2, 3])
    assert b.get_current_count() == 0

    f = F.IndexIDMap(F.IndexFlatL2(8))
    with pytest.raises(ValueError):
        f.add_with_ids(bad, np.arange(3))
    assert f.ntotal == 0 and f.search(X[:1], 1)[1].tolist() == [[-1]]


def test_usearch_learns_its_dimension_only_from_vectors_it_stores():
    u = U.Index(metric="l2sq")
    assert len(u) == 0 and u.get(1) is None and len(u.search(X[0], 3)) == 0 and u.keys.tolist() == [] and u.remove(1) == 0
    with pytest.raises(ValueError):
        u.add(None, np.full(3, np.nan))
    u.add(None, X[:2])
    assert u.ndim == 8 and u.search(X[1], 1).keys.tolist() == [1]
    assert u.vectors.shape == (2, 8)


def test_annoy_refuses_nan_when_it_is_added_and_keeps_its_items():
    index = A.AnnoyIndex(8, "euclidean")
    index.add_item(0, X[0])
    with pytest.raises(ValueError, match="NaN"):
        index.add_item(1, NAN[0])
    index.build(3)
    assert index.get_n_items() == 1 and index.get_item_vector(0) == X[0].tolist()


def test_ids_that_are_not_ids():
    v, u = voyager_(3), usearch_(3)
    for ids in ([-1], np.array([-1]), [1.5], np.array([1.0]), ["1"], [True], [2**64], np.array([True])):
        with pytest.raises((ValueError, TypeError)):
            v.add_items(X[3:4], ids)
    for keys in ([1.5], np.array([1.0]), ["1"], [True], 2**64, "a", None):
        for do in (u.contains, u.get, u.remove) + (() if keys is None else (lambda k: u.add(k, X[3:4]),)):
            with pytest.raises((ValueError, TypeError)):
                do(keys)
    assert len(v) == len(u) == 3
    u.add(-1, X[3])  # by its bits, whichever way it is written
    assert -1 in u and 2**64 - 1 in u and u.contains(np.array([-1])).tolist() == [True]
    v.add_item(X[4], 2**64 - 1)
    assert v.add_item(X[5]) == 3


# ---------------------------------------------------------------- otherwise than the library, on purpose

def test_nan_queries_are_refused():
    for search in (lambda: voyager_(3).query(NAN[0], k=1), lambda: usearch_(3).search(NAN[0], 1), lambda: flat(3).search(NAN, 1), lambda: flat(3).add(NAN)):
        with pytest.raises(ValueError, match="NaN"):
            search()


def test_usearch_replaces_a_stored_key_and_never_repeats_a_free_one():
    u = usearch_(5)
    assert u.add(2, X[9]).tolist() == [2] and len(u) == 5 and np.array_equal(u[2], X[9])
    u.remove(1)
    assert u.add(None, X[5:7]).tolist() == [5, 6]
    assert u.rename(5, 6) is False and u.rename(77, 1) is False and u.rename(5, 1) is True
    with pytest.raises(KeyError):
        u.pairwise_distance(1, 77)


def test_usearch_view_and_other_settings(tmp_path):
    for metric in ("cos", "l2sq", "ip", "l1", "hamming"):
        u = U.Index(ndim=8, metric=metric)
        data = (X > 0).astype("f4") if metric == "hamming" else X
        u.add(np.arange(20), data[:20])
        path = str(tmp_path / metric)
        u.save(path)
        view = U.Index(ndim=8, path=path, view=True)
        a, b, exact = u.search(data[:3], 20), view.search(data[:3], 20), u.search(data[:3], 20, exact=True)
        np.testing.assert_allclose(a.distances, b.distances, rtol=1e-5)
        np.testing.assert_allclose(a.distances, exact.distances, rtol=1e-4, atol=1e-5)
        one = u.search(u[0], 20)
        distances = {m.key: m.distance for m in one}
        assert u.pairwise_distance(0, 7) == pytest.approx(distances[7], abs=1e-4)
        assert view.metric == u.metric == U.MetricKind(metric) and view.multi is False
        with pytest.raises(Exception):
            view.add(99, data[0])
        view.load(path)  # a copy in memory: may change
        view.add(99, data[0])
        assert len(view) == 21 and len(u) == 20
    for dtype in ("f32", "f16", "bf16", "i8", "b1"):
        u = U.Index(ndim=8, metric="cos", dtype=dtype)
        u.add(None, X[:20])
        u.save(str(tmp_path / dtype))
        assert U.Index.restore(str(tmp_path / dtype)).dtype == U.ScalarKind(dtype)
        assert len(u.search(X[0], 5)) == 5 and len(u.search(X[0], 5)[1:3]) == 2
    with pytest.raises(NotImplementedError):
        U.Index(ndim=8, multi=True)
    for wrong in ({"metric": "zz"}, {"dtype": "zz"}):
        with pytest.raises(ValueError):
            U.Index(ndim=8, **wrong)
    with pytest.raises(RuntimeError):
        U.Index().save(str(tmp_path / "none"))
    for do in (lambda: usearch_(3).add(9, X[:2, :, None]), lambda: usearch_(3).search(X[:2, :, None], 1)):
        with pytest.raises(ValueError):
            do()


def test_voyager_files_and_8_bit_storage():
    for storage in V.StorageDataType:
        v = V.Index(V.Space.Cosine, 8, storage_data_type=storage)
        v.add_items(X[:30], np.arange(100, 130))
        v.mark_deleted(105)
        f = io.BytesIO()
        v.save(f)
        w = V.Index.load(io.BytesIO(f.getvalue()))
        assert w.storage_data_type == storage and w.ids == v.ids and v.as_bytes()[:16] == f.getvalue()[:16]
        w.unmark_deleted(105)
        assert w.query(X[5], k=1, query_ef=50)[0].tolist() == [105]
        assert w.get_vectors([]).shape == (0, 8)
    for wrong in (lambda: V.Index(V.Space.Cosine, 0), lambda: voyager_(3).add_items(X[:2], [1]), lambda: voyager_(3).add_item(X[:1]),
                  lambda: voyager_(3).unmark_deleted(1), lambda: V.Index.load(io.BytesIO(b"nonsense"))):
        with pytest.raises((ValueError, KeyError, RuntimeError)):
            wrong()


def test_faiss_removing_from_a_graph_keeps_ids_and_an_id_map_guards_its_index():
    index = F.IndexHNSWFlat(8, 16)
    index.add(X[:5])
    assert index.remove_ids(F.IDSelectorBatch([1, 9])) == 1 and index.search(X[2:3], 1)[1].tolist() == [[2]]
    index = F.IndexIDMap(F.IndexFlatL2(8))
    index.index.add(X[2:3])
    with pytest.raises(RuntimeError, match="wrapped index itself"):
        index.add_with_ids(X[3:4], np.array([9]))
    index.reset()
    index.add_with_ids(X[:2], np.array([7, 8]))
    for copy in (pickle.loads(pickle.dumps(index)), F.deserialize_index(F.serialize_index(index))):
        assert type(copy) is F.IndexIDMap and copy.search(X[1:2], 1)[1].tolist() == [[8]]


def test_faiss_settings_and_refusals():
    index = F.IndexHNSWFlat(8, 16)
    index.hnsw.efConstruction, index.hnsw.efSearch = 100, 50
    index.add(X)
    copy = F.clone_index(index)
    assert (copy.hnsw.efConstruction, copy.hnsw.efSearch, copy.M) == (100, 50, 16)
    with pytest.raises(ValueError):
        index.hnsw.efConstruction = 0
    threads = F.omp_get_max_threads()
    F.omp_set_num_threads(2)
    assert F.omp_get_max_threads() == 2
    F.omp_set_num_threads(0)
    assert F.omp_get_max_threads() == threads
    for do in (lambda: F.omp_set_num_threads(-1), lambda: F.IndexFlatL2(0), lambda: F.IndexFlat(8, 99), lambda: flat(3).search(X[:1], -1), lambda: flat(3).add_with_ids(X[:1], [1]),
               lambda: F.IndexHNSWSQ(8, 99), lambda: flat(3).reconstruct_n(-1, 1), lambda: F.deserialize_index(np.zeros(9, "u1")), lambda: F.index_factory(8, "IVF4,Flat")):
        with pytest.raises((ValueError, RuntimeError)):
            do()
    for name in ("SQ8", "SQ4", "SQfp16", "SQbf16"):
        index = F.index_factory(8, f"IDMap,HNSW16_{name}")
        with pytest.raises(RuntimeError):
            index.add_with_ids(X, np.arange(60))
        index.train(X)
        index.add_with_ids(X, np.arange(60))
        assert F.clone_index(index).search(X[4:5], 1)[1].tolist() == [[4]]
        index.add_with_ids(X[:0], np.arange(0))


def test_annoy_builds_on_disk_and_forgets_what_it_unloads(tmp_path):
    index = A.AnnoyIndex(8, "hamming")
    index.on_disk_build(str(tmp_path / "built"))
    for i in range(10):
        index.add_item(i, X[i] > 0)
    index.set_seed(7)
    index.build(5, n_jobs=2)
    loaded = A.AnnoyIndex(8, "hamming")
    loaded.load(str(tmp_path / "built"))
    ids, distances = loaded.get_nns_by_item(3, 10, search_k=1000, include_distances=True)
    assert sorted(ids) == list(range(10)) and distances == sorted(distances)
    assert distances == [loaded.get_distance(3, i) for i in ids]
    with pytest.raises(OSError, match="mismatch"):
        A.AnnoyIndex(8, "euclidean").load(str(tmp_path / "built"))
    loaded.unbuild()  # what a file held can be changed too
    loaded.add_item(12, X[12] > 0)
    loaded.build(5)
    assert loaded.get_n_items() == 13
    loaded.unload()
    assert loaded.get_n_items() == 0 and loaded.unbuild()
    for do in (lambda: loaded.save(str(tmp_path / "x")), lambda: loaded.get_nns_by_vector(X[0], 1), lambda: A.AnnoyIndex(0, "dot")):
        with pytest.raises(Exception):
            do()


# ---------------------------------------------------------------- threads

def together(n, work):
    errors, start = [], threading.Barrier(n)

    def run(t):
        try:
            start.wait()
            work(t)
        except Exception as e:
            errors.append(repr(e))
    threads = [threading.Thread(target=run, args=(t,)) for t in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


@pytest.mark.parametrize("make", [lambda: hl.HnswIndex(8, "l2"), lambda: hl.FlatIndex(8, "l2")], ids=["HnswIndex", "FlatIndex"])
def test_threads_adding_without_ids_get_different_ones(make):
    index, given = make(), []

    def work(t):
        for i in range(60):
            if t == 0:
                try:
                    index.add(i * 7, X[i])  # by number, into the others' way
                except ValueError:
                    pass
            else:
                given.extend(index.add(X[:3] if i % 5 == 0 else X[i]).tolist())
    together(5, work)
    assert len(given) == len(set(given)) == 4 * (12 * 3 + 48) and all(i in index for i in given)
    with pytest.raises(ValueError):  # refused for what it is, not tried for ever
        index.add(NAN[0])


def test_threads_changing_the_compatible_indexes():
    v, u, f, m, h = voyager_(5), usearch_(5), flat(5), F.IndexIDMap(F.IndexFlatL2(8)), hnswlib_(5)
    h.init_index(10_000)

    def work(t):
        for i in range(40):
            a, b = v.add_item(X[i]), int(u.add(None, X[i])[0])
            f.add(X[i:i + 1])
            m.add_with_ids(X[i:i + 1], np.array([t * 100 + i]))
            h.add_items(X[i:i + 1], [t * 100 + i])
            if i % 3 == 0:
                v.mark_deleted(a)
                u.remove(b)
                h.mark_deleted(t * 100 + i)
            v.query(X[0], k=2), u.search(X[0], 2), f.search(X[:1], 2), m.search(X[:1], 2)
    together(4, work)
    assert len(v) == 165 and len(v._index) == len(v._live) == 165 - 56
    assert len(u) == len(u._live) == 165 - 56 and f.ntotal == len(f._index) == 165
    assert m.ntotal == len(m.index._index) == 160 and h.get_current_count() == 160


# ---------------------------------------------------------------- several clients of one directory

def clients(kind, root):
    return C.PersistentClient(root) if kind == "chroma" else Q.QdrantClient(path=root)


def create(kind, client, name="docs"):
    if kind == "chroma":
        client.create_collection(name)
    else:
        client.create_collection(name, vectors_config=M.VectorParams(size=8, distance=M.Distance.DOT))


def add(kind, client, i, name="docs"):
    if kind == "chroma":
        client.get_collection(name).add(ids=[str(i)], embeddings=X[i % 60][None])
    else:
        client.upsert(name, [M.PointStruct(id=i, vector=X[i % 60].tolist())])


def there(kind, client, name="docs"):
    if kind == "chroma":
        return sorted(int(i) for i in client.get_collection(name).get()["ids"])
    return [p.id for p in client.scroll(name, limit=10_000)[0]]


def listed(kind, client):
    return sorted(c.name for c in (client.list_collections() if kind == "chroma" else client.get_collections().collections))


KINDS = pytest.mark.parametrize("kind", ["chroma", "qdrant"])


@KINDS
def test_clients_see_each_others_changes(tmp_path, kind):
    a, b = clients(kind, tmp_path), clients(kind, tmp_path)
    create(kind, a)
    for i in range(6):
        add(kind, (a, b)[i % 2], i)
        assert there(kind, a) == there(kind, b) == list(range(i + 1))
    create(kind, b, "more")
    assert listed(kind, a) == listed(kind, b) == ["docs", "more"]
    with pytest.raises(ValueError):
        create(kind, a, "more")
    (a.delete_collection)("docs")
    with pytest.raises(ValueError):
        there(kind, b)
    assert listed(kind, b) == ["more"]
    create(kind, b)  # another one of the same name
    assert there(kind, a) == []


def test_chroma_and_qdrant_may_share_a_directory(tmp_path):
    c, q = clients("chroma", tmp_path), clients("qdrant", tmp_path)
    for kind, client in (("chroma", c), ("qdrant", q)):
        create(kind, client)
        add(kind, client, 1)
    assert listed("chroma", c) == listed("qdrant", q) == ["docs"]
    c.delete_collection("docs")
    assert there("qdrant", clients("qdrant", tmp_path)) == [1] and listed("chroma", clients("chroma", tmp_path)) == []


def test_a_renamed_collection_is_found_by_its_new_name_everywhere(tmp_path):
    a, b = clients("chroma", tmp_path), clients("chroma", tmp_path)
    col = a.create_collection("old", metadata={"x": 1})
    handle = b.get_collection("old")
    col.modify(name="new", metadata={"x": 2})
    assert b.get_collection("new").metadata == {"x": 2} and handle.count() == 0 and handle.name == "new"
    for client in (a, b):
        with pytest.raises(C.errors.NotFoundError):
            client.get_collection("old")
    b.create_collection("old")
    with pytest.raises(C.errors.ChromaError):
        a.get_collection("new").modify(name="old")
    with pytest.raises(ValueError):
        a.get_collection("new").modify(metadata={"hnsw:space": "ip"})
    assert listed("chroma", a) == ["new", "old"]


@KINDS
def test_one_of_many_creates_a_collection(tmp_path, kind):
    everyone, won = [clients(kind, tmp_path) for _ in range(6)], []

    def work(t):
        try:
            create(kind, everyone[t])
            won.append(t)
        except ValueError:
            pass
        add(kind, everyone[t], t)
    together(6, work)
    assert len(won) == 1 and there(kind, everyone[0]) == list(range(6))


def _add_many(kind, root, first, count):
    client = clients(kind, root)
    for i in range(first, first + count):
        add(kind, client, i)
        assert i in there(kind, client)


@KINDS
def test_processes_adding_at_once_lose_nothing(tmp_path, kind):
    create(kind, clients(kind, tmp_path))
    spawn = multiprocessing.get_context("spawn")
    workers = [spawn.Process(target=_add_many, args=(kind, tmp_path, n * 100, 15)) for n in range(3)]
    for p in workers:
        p.start()
    reader, seen = clients(kind, tmp_path), 0
    while any(p.is_alive() for p in workers):  # reads meanwhile are always of some whole state
        now = len(there(kind, reader))
        assert now >= seen
        seen = now
    for p in workers:
        p.join()
        assert p.exitcode == 0
    want = sorted(n * 100 + i for n in range(3) for i in range(15))
    assert there(kind, reader) == there(kind, clients(kind, tmp_path)) == want


@POSIX
def test_a_killed_process_does_not_keep_the_lock(tmp_path):
    a = clients("chroma", tmp_path)
    create("chroma", a)
    code = ("import sys, time; from pathlib import Path; from hnsw_lite_lib._docstore import DirectoryLock\n"
            "with DirectoryLock(Path(sys.argv[1])):\n    print('held', flush=True); time.sleep(60)")
    holder = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE)
    assert holder.stdout.readline().strip() == b"held"
    done = threading.Event()
    adding = threading.Thread(target=lambda: (add("chroma", a, 1), done.set()))
    adding.start()
    assert not done.wait(0.3)  # waits for its turn
    assert there("chroma", a) == []  # and reads do not wait
    holder.send_signal(signal.SIGKILL)
    holder.communicate()
    assert done.wait(20)
    adding.join()
    assert there("chroma", a) == [1]


@POSIX
def test_a_file_system_without_locks_and_one_that_refuses(tmp_path, monkeypatch):
    fail = [errno.ENOLCK]

    def flock(file, how):
        raise OSError(fail[0], "flock")
    monkeypatch.setattr(_docstore.fcntl, "flock", flock)
    a = clients("chroma", tmp_path)
    create("chroma", a)  # as before there were locks: one process at a time
    fail[0] = errno.EIO
    with pytest.raises(OSError):
        add("chroma", a, 1)
    fail[0] = errno.ENOLCK
    add("chroma", a, 1)  # (nothing is left locked)
    assert there("chroma", a) == [1]


def test_every_save_looks_different_even_with_a_stopped_clock(tmp_path, monkeypatch):
    a, b = clients("chroma", tmp_path), clients("chroma", tmp_path)
    create("chroma", a)
    monkeypatch.setattr(_docstore.time, "time_ns", lambda: 1_000_000_000)
    for i in range(20):
        add("chroma", a, i)
        assert len(there("chroma", b)) == i + 1


# ---------------------------------------------------------------- the store

def test_a_change_failing_halfway_is_undone(monkeypatch):
    col = C.EphemeralClient().create_collection("docs")
    col.add(ids=["a", "b", "c"], embeddings=X[:3], metadatas=[{"n": 1, "gone": "x"}] * 3)
    replace, calls = _docstore.DocStore._replace, []

    def failing(index, row, fields):
        calls.append(row)
        if len(calls) == 2:
            raise MemoryError("in the middle")
        replace(index, row, fields)
    monkeypatch.setattr(_docstore.DocStore, "_replace", staticmethod(failing))
    with pytest.raises(MemoryError):
        col.upsert(ids=["a", "new", "b", "c"], embeddings=X[10:14], metadatas=[{"n": 2, "more": "y"}] * 4)
    monkeypatch.undo()
    assert col.count() == 3 and col.get(where={"n": 1})["ids"] == ["a", "b", "c"] and col.get(where={"n": 2})["ids"] == []
    assert col.get(where={"gone": "x"})["ids"] == ["a", "b", "c"]
    np.testing.assert_allclose(col.get(ids=["a", "b"], include=["embeddings"])["embeddings"], X[:2])
    assert col.query(query_embeddings=X[:1], n_results=5)["ids"] == [["a"] + col.query(query_embeddings=X[:1], n_results=5)["ids"][0][1:]]
    col.upsert(ids=["new"], embeddings=X[11:12])
    assert col.query(query_embeddings=X[11:12], n_results=1)["ids"] == [["new"]]


def test_an_index_file_lost_or_damaged_is_reported(tmp_path):
    a = clients("chroma", tmp_path)
    create("chroma", a)
    add("chroma", a, 1)
    folder, = (p for p in tmp_path.iterdir() if p.is_dir())
    index, = folder.glob("index-*")
    whole = index.read_bytes()
    index.write_bytes(whole[:-30])
    with pytest.raises(ValueError, match="damaged or missing"):
        clients("chroma", tmp_path)
    index.unlink()
    with pytest.raises(ValueError, match="damaged or missing"):
        clients("chroma", tmp_path)
    index.write_bytes(whole)
    state = (folder / "state.json").read_text()
    (folder / "state.json").write_text(state.replace('"version": 1', '"version": 2'))
    with pytest.raises(RuntimeError, match="newer version"):
        clients("chroma", tmp_path)


def test_unusual_payload_values():
    import datetime
    import uuid
    q = Q.QdrantClient(":memory:")
    create("qdrant", q)
    day, some = datetime.datetime(2026, 1, 2, 3, 4), uuid.uuid4()
    q.upsert("docs", [M.PointStruct(id=1, vector=X[0].tolist(), payload={
        "d": day, "u": some, "a": np.arange(3), "f": np.float32(0.5), "t": (1, 2), "big": 2**60, "e": {}, "": 1, 'a.b"[': {"x": True}})])
    p = q.retrieve("docs", [1])[0].payload
    assert p["d"] == day.isoformat() and p["u"] == str(some) and p["a"] == [0, 1, 2] and p["f"] == 0.5 and p["big"] == 2**60

    def hits(**kw):
        return len(q.scroll("docs", scroll_filter=M.Filter(must=[M.FieldCondition(**kw)]))[0])
    assert hits(key="d", range=M.DatetimeRange(gte=day, lte=day)) == 1
    assert hits(key="d", range=M.DatetimeRange(gt=datetime.date(2026, 1, 3))) == 0
    assert hits(key="big", range=M.Range(gt=2**60 - 1, lte=2**60)) == 1 and hits(key="big", range=M.Range(gt=2**60)) == 0
    assert hits(key="big", match=M.MatchValue(value=2**60)) == 1 and hits(key="big", match=M.MatchValue(value=2**60 + 1)) == 0
    for wrong in (dict(key="d"), dict(key="d", range=M.Range()), dict(key="d", range=M.DatetimeRange()), dict(key="d", range=M.DatetimeRange(gt="soon")),
                  dict(key="d", match=M.MatchValue(value=1.5)), dict(key="d", match=5), dict(key="d..x", is_empty=True), dict(key="d", range=M.Range(gt="a"))):
        with pytest.raises((ValueError, TypeError)):
            hits(**wrong)
    with pytest.raises(TypeError):
        q.upsert("docs", [M.PointStruct(id=2, vector=X[0].tolist(), payload={"x": object()})])
    with pytest.raises(TypeError):
        M.MatchExcept(zz=[1])
    with pytest.raises(ValueError):
        q.upload_collection("docs", vectors=X[:2], ids=[1])
    with pytest.raises(NotImplementedError):
        q.upload_points("docs", [], update_filter=M.Filter())
    assert q.count("docs").count == 1


# ---------------------------------------------------------------- moving from Chroma

class Chroma:
    """What from_chroma() uses of a collection of the real library."""

    def __init__(self, metadatas, documents=None, configuration=None, metadata=None, bad_row=None):
        self.n, self.metadatas, self.documents, self.metadata, self.bad_row = len(metadatas), metadatas, documents, metadata, bad_row
        if configuration is not None:
            self.configuration_json = configuration

    def get(self, include, limit, offset):
        rows = range(offset, min(self.n, offset + limit))
        vectors = np.array([X[i % 60] for i in rows])
        if self.bad_row in rows:
            vectors[self.bad_row - offset] = np.nan
        return {"ids": [f"k{i}" for i in rows], "embeddings": vectors if "embeddings" in include else None,
                "documents": [self.documents[i] for i in rows] if self.documents and "documents" in include else None,
                "metadatas": [self.metadatas[i] for i in rows] if "metadatas" in include else None}


@pytest.mark.parametrize("configuration,metadata,metric", [
    ({"hnsw": {"space": "cosine"}, "spann": None}, None, hl.Metric.COSINE),
    ({"hnsw": None, "spann": {"space": "ip"}}, None, hl.Metric.INNER_PRODUCT),
    ({"hnsw": {"space": "ip"}}, {"hnsw:space": "l2"}, hl.Metric.INNER_PRODUCT),
    (None, {"hnsw:space": "cosine"}, hl.Metric.COSINE),
    ({"hnsw_configuration": {"space": "l2"}}, {"hnsw:space": "cosine"}, hl.Metric.COSINE),  # Chroma 0.6
    (None, None, hl.Metric.L2),
])
def test_from_chroma_keeps_the_distance(configuration, metadata, metric):
    assert importers.from_chroma(Chroma([{}], configuration=configuration, metadata=metadata))._core.options.metric == metric


def test_from_chroma_looks_at_everything_first(tmp_path):
    n = 50
    late = [None] * 40 + [f"text {i}" for i in range(40, n)]
    values = [{"v": i if i % 2 else i + 0.5, "nan": float("nan") if i else 3, "tags": ["a", "b"], "none": None} for i in range(n)]
    out = importers.from_chroma(Chroma(values, late), batch=7, path=str(tmp_path / "out"))
    assert len(out) == n and [h["id"] for h in out.search(text="45", k=1)] and out.get("k0")["metadata"]["v"] == 0.5 and out.get("k3")["metadata"]["v"] == 3.0
    out.close()

    mixed = Chroma([{"m": 1, "t": "x", "ok": 1}] * 30 + [{"m": "one", "t": ["y", 2], "ok": 2}] * 19 + [{"m": True, "t": None}])
    with pytest.raises(ValueError, match=r"'m' \(bool, int, text\), 't' \(list, text\)"):
        importers.from_chroma(mixed, path=str(tmp_path / "refused"))
    assert not (tmp_path / "refused").exists()
    out = importers.from_chroma(mixed, batch=10, mixed="text", path=str(tmp_path / "text"))
    assert [out.get(k)["metadata"].get("m") for k in ("k0", "k30", "k49")] == ["1", "one", "true"]
    assert out.get("k0")["metadata"]["t"] == ["x"] and out.get("k30")["metadata"]["t"] == ["y", "2"] and out.get("k0")["metadata"]["ok"] == 1
    out.close()
    for wrong in (lambda: importers.from_chroma(mixed, mixed="zz"), lambda: importers.from_chroma(mixed, batch=0), lambda: importers.from_chroma(Chroma([])),
                  lambda: importers.from_chroma(Chroma([{}], metadata={"hnsw:space": "zz"}))):
        with pytest.raises(ValueError):
            wrong()


def test_from_chroma_removes_only_what_it_made(tmp_path):
    broken = Chroma([{}] * 50, bad_row=45)
    (tmp_path / "empty").mkdir()
    for place in ("new", "empty"):
        with pytest.raises(ValueError):
            importers.from_chroma(broken, batch=10, path=str(tmp_path / place))
        assert not (tmp_path / place).exists()
    importers.from_chroma(Chroma([{}] * 5), path=str(tmp_path / "mine")).close()
    with pytest.raises(ValueError):
        importers.from_chroma(broken, batch=10, path=str(tmp_path / "mine"))
    with hl.Collection(dim=8, path=str(tmp_path / "mine"), metric="l2", string_ids=True, text=False) as mine:
        assert len(mine) >= 5


def test_migrate_says_what_is_wrong_in_one_line(tmp_path, capsys):
    (tmp_path / "file").write_bytes(b"nonsense" * 50)
    (tmp_path / "dir").mkdir()
    out = str(tmp_path / "out")
    for args in (["hnswlib", str(tmp_path / "missing"), out, "--space", "l2"], ["hnswlib", str(tmp_path / "file"), out, "--space", "l2"],
                 ["chroma", str(tmp_path / "missing"), "docs", out], ["chroma", str(tmp_path / "dir"), "docs", out],
                 ["faiss", str(tmp_path / "missing"), out], ["faiss", str(tmp_path / "file"), out, "--metric", "zz"]):
        assert migrate.main(args) == 1
        error = capsys.readouterr().err
        assert error.startswith("hnsw-lite-migrate: ") and error.count("\n") == 1 and len(error) > 30
    assert sorted(os.listdir(tmp_path)) == ["dir", "file"] and os.listdir(tmp_path / "dir") == []


def test_migrate_faiss(tmp_path, capsys):
    faiss = pytest.importorskip("faiss")
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(8))
    index.add_with_ids(X, np.arange(100, 160))
    source, out = str(tmp_path / "f"), str(tmp_path / "out")
    faiss.write_index(index, source)
    want = index.search(X[:5], 3)[1].tolist()
    assert migrate.main(["faiss", source, out, "--M", "8", "--ef-construction", "50"]) == 0 and "60 vectors" in capsys.readouterr().out
    assert hl.HnswIndex.load(out).search_batch(X[:5], 3)[0].tolist() == want
    assert migrate.main(["faiss", source, out, "--mmap"]) == 0
    assert hl.HnswIndex.open_mmap(out).search_batch(X[:5], 3)[0].tolist() == want
    assert migrate.main(["faiss", source, out, "--metric", "cosine"]) == 0
    index = faiss.IndexIDMap2(faiss.IndexFlatL2(8))
    index.add_with_ids(X[:2], np.array([-1, 2]))
    faiss.write_index(index, source)
    assert migrate.main(["faiss", source, str(tmp_path / "negative")]) == 1 and "negative" in capsys.readouterr().err
    assert not (tmp_path / "negative").exists()


def test_migrate_chroma(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    chromadb = pytest.importorskip("chromadb")
    client = chromadb.PersistentClient(str(tmp_path / "db"))
    col = client.create_collection("docs", configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=[f"k{i}" for i in range(60)], embeddings=X, metadatas=[{"n": i if i % 2 else i + 0.5, "m": i if i < 50 else "x"} for i in range(60)])
    args = ["chroma", str(tmp_path / "db"), "docs", str(tmp_path / "out"), "--batch", "25"]
    assert migrate.main(args) == 1 and "'m' (int, text)" in capsys.readouterr().err and not (tmp_path / "out").exists()
    assert migrate.main([*args, "--mixed-as-text"]) == 0 and "60 documents" in capsys.readouterr().out
    with hl.Collection(dim=8, path=str(tmp_path / "out"), metric="cosine", string_ids=True, text=False) as out:
        assert [h["key"] for h in out.search(X[7], k=3)] == col.query(query_embeddings=X[7:8], n_results=3)["ids"][0]
    assert migrate.main(["chroma", str(tmp_path / "db"), "nope", str(tmp_path / "other")]) == 1
    assert not (tmp_path / "other").exists()


def test_the_helpers_themselves(tmp_path):
    assert _compat.free_ids(2**64 - 1, {2**64 - 1, 0}, 2) == [1, 2] and _compat.free_ids(2**64, set(), 1) == [0]
    with pytest.raises(MemoryError):  # not hidden as a damaged file
        with _compat.damaged("x"):
            raise MemoryError
    assert _compat.distance("cos", [0, 0], [1, 0]) == 1.0
    started = time.monotonic()
    with pytest.raises(PermissionError):
        _docstore._patiently(lambda: (_ for _ in ()).throw(PermissionError("no")))
    assert os.name == "nt" or time.monotonic() - started < 1


# ---------------------------------------------------------------- every refusal

def refuses(error, *calls):
    for i, call in enumerate(calls):
        with pytest.raises(error):
            call()
            pytest.fail(f"call {i} was accepted")


def test_chroma_refusals_and_small_things(tmp_path):
    client = C.Client()
    col = client.create_collection("docs", metadata={"hnsw:space": "l2"})
    col.add(ids=["a", "b"], embeddings=X[:2], documents=["one", "two"], metadatas=[{"n": 1}, {"n": 2}])
    refuses((ValueError, TypeError),
            lambda: col.add(ids=["c"], embeddings=X[:1], metadatas=["x"]), lambda: col.add(ids=["c"], embeddings=X[:1], metadatas=[{"x": None}]),
            lambda: col.add(ids=["c"], embeddings=X[:1], metadatas=[{"x": {"y": 1}}]), lambda: col.add(ids=[""], embeddings=X[:1]),
            lambda: col.add(ids=["c"], embeddings=X[:1], documents=["x", "y"]), lambda: col.add(ids=["c"]),
            *(lambda w=w: col.get(where=w) for w in ("x", {"$and": []}, {"$or": "x"}, {"$zz": []}, {"n": {}}, {"n": {"$in": 1}}, {"n": {"$gt": "x"}}, {"n": {"$eq": [1]}})),
            *(lambda w=w: col.get(where_document=w) for w in ("x", {"$and": []}, {"$zz": "x"}, {"$contains": 1}, {"$contains": "x", "$regex": "x"})),
            lambda: col.delete(where={}), lambda: col.delete(where_document={}), lambda: client.create_collection("x"), lambda: client.create_collection("a b c"))
    assert col.count() == 2 and col.peek(1)["ids"] == ["a"] and "docs" in repr(col) and str(col.id).count("-") == 4
    assert col.get(where={"$or": [{"n": 1}, {"n": {"$gte": 2}}]}, where_document={"$or": [{"$contains": "one"}, {"$not_regex": "o"}]})["ids"] == ["a"]
    assert client.get_or_create_collection("docs") is client.get_collection("docs") and client.heartbeat() > 0 and client.count_collections() == 1
    assert [c.name for c in client.list_collections(limit=1, offset=1)] == []
    embedded = client.get_collection("docs", embedding_function=lambda texts: [X[len(t)] for t in texts])
    embedded.add(ids="e", documents="12345")
    assert embedded.query(query_texts="12345", n_results=1)["ids"] == [["e"]] and embedded.configuration["hnsw"]["max_neighbors"] == 16
    col.modify(metadata={"only": "metadata"})
    assert col.metadata == {"only": "metadata"} and col.name == "docs"
    kept = C.Client(C.Settings(is_persistent=True, persist_directory=str(tmp_path / "p")))
    assert kept.list_collections() == [] and (tmp_path / "p").is_dir()
    refuses(NotImplementedError, lambda: C.Client(C.Settings(chroma_server_host="x")), lambda: C.HttpClient(), lambda: C.EphemeralClient(tenant="x"))
    refuses(NotImplementedError, lambda: C.PersistentClient(str(tmp_path / "p"), database="x"))


def test_qdrant_refusals_and_distances():
    refuses(ValueError, lambda: M.VectorParams(size=8, distance="zz"))
    with Q.QdrantClient(":memory:") as q:
        for distance, best_first in (("euclid", 1), ("MANHATTAN", 1), ("Dot", -1), ("Cosine", -1)):
            q.recreate_collection("docs", vectors_config=M.VectorParams(size=8, distance=distance))
            q.upsert("docs", [{"id": i, "vector": X[i].tolist()} for i in range(10)])
            points = q.query_points("docs", query=X[0].tolist(), limit=10).points
            scores = [p.score for p in points]
            assert [s * best_first for s in scores] == sorted(s * best_first for s in scores)
            some = q.search("docs", X[0].tolist(), limit=10, score_threshold=scores[4])
            assert [p.id for p in some] == [p.id for p in points[:5]]
        assert q.scroll("docs", scroll_filter=M.Filter(must=[M.Filter()]))[0] and q.query_points("docs", with_vectors=True).points[0].vector

        def only(condition):
            return q.scroll("docs", scroll_filter=M.Filter(must=[condition]))
        refuses((TypeError, ValueError), lambda: only(5), lambda: q.scroll("docs", scroll_filter={"must": []}), lambda: q.query_points("docs", query=[0.0] * 8, offset=-1),
                lambda: q.create_collection("a/b", vectors_config=M.VectorParams(size=8)), lambda: q.upsert("docs", [{"id": 1, "vector": None}]),
                lambda: q.get_collection("nope"), lambda: q.upsert("nope", []))
        refuses(NotImplementedError, lambda: q.retrieve("docs", [1], with_vectors=["x"]), lambda: q.retrieve("docs", [1], with_payload={"x": 1}),
                lambda: q.create_collection("x", vectors_config={"a": M.VectorParams(size=8)}), lambda: q.query_points("docs", prefetch=[1]))
        assert q.set_payload("docs", {"a": 1}, points=3).status == "completed" and q.retrieve("docs", [3], with_payload=["b"])[0].payload == {}
        q.delete("docs", points_selector=M.FilterSelector(filter=M.Filter(must=[M.FieldCondition(key="a", match=M.MatchValue(value=1))])))
        assert q.count("docs", count_filter=M.Filter(must=[M.HasIdCondition(has_id=[3, 4])])).count == 1
        assert q.delete_collection("docs") is True and q.delete_collection("docs") is False


def test_faiss_and_hnswlib_refusals():
    index = F.IndexHNSWFlat(8, 16)
    index.add(X[:0])
    index.add(X[:5])
    index.hnsw.efConstruction = 77  # kept for the next empty graph
    assert index.remove_ids(np.array([1, 1, 9])) == 1 and index.remove_ids([9]) == 0
    index.reset()
    assert index.ntotal == 0 and flat(2).remove_ids(np.array([0, 1])) == 2 and flat(2).remove_ids([7]) == 0
    empty = _compat.pack(F._MAGIC, {"kind": "IndexZZ"}, b"")
    refuses((ValueError, RuntimeError), lambda: F.normalize_L2(X[0]), lambda: F.deserialize_index(np.frombuffer(b"".join(empty), "u1")))
    index = hnswlib_(3)
    index.set_num_threads(2)
    b = H.BFIndex("l2", 8)
    b.init_index(1)
    refuses(RuntimeError, lambda: H.Index("l2", 0), lambda: H.Index("zz", 8), lambda: index.knn_query(X[0], -1), lambda: index.add_items(X[:2], [9, 9]),
            lambda: index.get_items([0], return_type="zz"), lambda: b.add_items(X[:2]), lambda: H.Index("l2", 8).add_items(X[:1]), lambda: b.delete_vector(4))


def test_usearch_small_things():
    u = usearch_(3)
    assert u.add(np.arange(3, 5, dtype=np.uint64), X[3:5]).tolist() == [3, 4] and u.size == 5
    assert u.add(np.zeros(0, np.uint64), X[:0]).tolist() == [] and U.BatchMatches(np.zeros((2, 3)), np.zeros((2, 3))).counts.tolist() == [3, 3]
    assert U.BatchMatches(np.zeros((0, 3)), np.zeros((0, 3))).mean_recall([]) == 0.0
    v = U.Index()
    v.clear()
    assert len(v) == 0 and v.ndim == 0


def test_an_index_with_vectors_only_refuses_changes_that_need_one():
    store = _docstore.DocStore({"name": "x"}, hl.Metric.L2, 8)
    refuses(ValueError, lambda: store.apply({"a": (None, {}, None)}), lambda: store.apply({"a": ([], {}, None)}), lambda: store.apply({"a": (X[0][:3], {}, None)}))
    store.apply({"a": (X[0], {"x": 1}, None), "b": (X[1], {"x": 1}, None)})
    replace, calls = _docstore.DocStore._replace, []

    def failing(index, row, fields):
        calls.append(row)
        if len(calls) == 2:
            raise MemoryError
        replace(index, row, fields)
    _docstore.DocStore._replace = staticmethod(failing)
    try:
        refuses(MemoryError, lambda: store.apply({"a": (None, {"x": 2}, None), "b": (None, {"x": 2}, None)}))  # payloads alone
    finally:
        _docstore.DocStore._replace = staticmethod(replace)
    assert store.where(store.equals("x", 1, lists=False)) == ["a", "b"]


def test_a_store_that_cannot_be_created_leaves_nothing(tmp_path, monkeypatch):
    def full(fd):
        raise OSError(errno.ENOSPC, "No space left on device")
    a = clients("qdrant", tmp_path)
    monkeypatch.setattr(os, "fsync", full)
    refuses(OSError, lambda: create("qdrant", a))
    monkeypatch.undo()
    assert [p.name for p in tmp_path.iterdir() if p.is_dir()] == [] and listed("qdrant", a) == []
    create("qdrant", a)


def test_a_collection_deleted_while_another_client_looks(tmp_path, monkeypatch):
    """Between finding its directory and reading it."""
    a = clients("chroma", tmp_path)
    create("chroma", a, "going")
    create("chroma", a, "staying")
    load = _docstore.DocStore.load.__func__

    def slow(cls, directory, kind=None):
        if a._catalog._stores.get("going") is not None and a._catalog._stores["going"].directory == directory:
            a.delete_collection("going")
        return load(cls, directory, kind)
    monkeypatch.setattr(_docstore.DocStore, "load", classmethod(slow))
    assert listed("chroma", clients("chroma", tmp_path)) == ["staying"]


def test_an_index_replaced_while_it_is_read(tmp_path, monkeypatch):
    """The state is read, then another process saves and deletes the old index: read again."""
    a, b = clients("chroma", tmp_path), clients("chroma", tmp_path)
    create("chroma", a)
    add("chroma", a, 1)
    load, once = hl.HnswIndex.load, []

    class Late:
        def __getattr__(self, name):
            return getattr(hl.HnswIndex, name)

        def __call__(self, *args):
            return hl.HnswIndex(*args)

        def load(self, path):
            if not once:
                once.append(1)
                add("chroma", a, 2)
            return load(path)
    monkeypatch.setattr(_docstore, "HnswIndex", Late())
    assert there("chroma", b) == [1, 2]


def test_importers_and_the_core_refuse(monkeypatch):
    refuses(ValueError, lambda: importers.from_chroma(type("NoVectors", (Chroma,), {"get": lambda self, **k: {**Chroma.get(self, **k), "embeddings": None}})([{}])))
    monkeypatch.setitem(sys.modules, "chromadb", None)
    index = hl.HnswIndex(8, "l2")
    refuses((ValueError, TypeError), lambda: index.add(X[:2, :, None]), lambda: index.add([1.5], X[:1]), lambda: index.add([-1], X[:1]), lambda: index.add([True], X[:1]),
            lambda: index.add([0], X[:1], metadata=[{}, {}]), lambda: hl.to_ms(object()))
    assert len(index) == 0 and index.add(X[0], metadata={"a": 1}).tolist() == [0] and index.get_metadata(0) == {"a": 1}


def test_migrate_as_a_program(tmp_path):
    run = subprocess.run([sys.executable, "-m", "hnsw_lite_lib.migrate", "faiss", str(tmp_path / "missing"), str(tmp_path / "out")], capture_output=True, text=True)
    assert run.returncode == 1 and "no such file" in run.stderr and "Traceback" not in run.stderr
    (tmp_path / "chroma.sqlite3").write_bytes(b"")
    code = "import sys; sys.modules['chromadb'] = None; from hnsw_lite_lib.migrate import main; sys.exit(main(sys.argv[1:]))"
    run = subprocess.run([sys.executable, "-c", code, "chroma", str(tmp_path), "docs", str(tmp_path / "out")], capture_output=True, text=True)
    assert run.returncode == 1 and "pip install chromadb" in run.stderr


def test_usearch_view_refuses_a_damaged_file(tmp_path):
    """view() read the file in place without checking it: one changed byte gave wrong answers or ended Python."""
    x = U.Index(ndim=8, metric="l2sq")
    x.add(np.arange(200), np.random.default_rng(5).random((200, 8), dtype=np.float32))
    path = tmp_path / "x.usearch"
    x.save(str(path))
    whole = path.read_bytes()
    assert len(U.Index.restore(str(path), view=True)) == 200
    for at in np.linspace(len(whole) // 2, len(whole) - 1, 40).astype(int):  # the part that view() uses
        damaged = bytearray(whole)
        damaged[at] ^= 0x10
        path.write_bytes(bytes(damaged))
        try:
            y = U.Index.restore(str(path), view=True)
        except RuntimeError:
            continue
        a, b = x.search(np.zeros(8, dtype=np.float32), 10), y.search(np.zeros(8, dtype=np.float32), 10)
        assert a.keys.tolist() == b.keys.tolist()  # padding, which nothing reads
