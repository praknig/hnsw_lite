"""Tests for hnsw_lite_lib drop-in compatibility shims:
faiss, annoy, voyager, usearch, chromadb, and qdrant.

Standalone tests always run (no third-party libraries required).
Differential parity tests at the bottom compare directly against the real upstream
packages when installed (and skip cleanly otherwise).
"""

import io
import math

import numpy as np
import pytest

import hnsw_lite_lib as hl
from hnsw_lite_lib import annoy as hl_annoy
from hnsw_lite_lib import chromadb as hl_chromadb
from hnsw_lite_lib import faiss as hl_faiss
from hnsw_lite_lib import qdrant as hl_qdrant
from hnsw_lite_lib import usearch as hl_usearch
from hnsw_lite_lib import voyager as hl_voyager

RNG = np.random.default_rng(42)
DATA = RNG.normal(size=(400, 16)).astype(np.float32)
QUERIES = RNG.normal(size=(10, 16)).astype(np.float32)

V0 = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)
V1 = np.array([0.0, 5.0, 0.0, 0.0], dtype=np.float32)
Q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
SMALL_X = np.stack([V0, V1])
SMALL_Q = Q0.reshape(1, -1)


# ---------------------------------------------------------------- Python ergonomics


def test_optional_ids_in_index_add():
    h = hl.HnswIndex(4, hl.Metric.L2)
    h.add(SMALL_X)
    assert len(h) == 2
    h.add(Q0)
    assert len(h) == 3
    ids, _ = h.search(Q0, k=1)
    assert int(ids[0]) == 2

    f = hl.FlatIndex(4, hl.Metric.L2)
    f.add(SMALL_X)
    assert len(f) == 2
    ids, _ = f.search(V0, k=1)
    assert int(ids[0]) == 0


@pytest.mark.parametrize(
    "name,expected",
    [
        ("l2", hl.Metric.L2),
        ("EUCLIDEAN", hl.Metric.L2),
        ("cosine", hl.Metric.COSINE),
        ("ip", hl.Metric.INNER_PRODUCT),
        ("dot", hl.Metric.INNER_PRODUCT),
        ("l1", hl.Metric.L1),
        ("manhattan", hl.Metric.L1),
        ("hamming", hl.Metric.HAMMING),
    ],
)
def test_string_metrics_on_indexes(name, expected):
    h = hl.HnswIndex(4, name)
    assert h.metric == expected
    f = hl.FlatIndex(4, name)
    assert f.metric == expected


def test_string_metrics_reject_invalid():
    with pytest.raises(ValueError):
        hl.HnswIndex(4, "chebyshev")
    with pytest.raises(TypeError):
        hl.FlatIndex(4, 12345)


def test_migrate_cli_hnswlib_and_mmap(tmp_path):
    from hnsw_lite_lib import migrate
    from hnsw_lite_lib.importers import read_hnswlib  # noqa: F401

    real_hnswlib = pytest.importorskip("hnswlib")
    src = real_hnswlib.Index(space="l2", dim=4)
    src.init_index(max_elements=10, ef_construction=50, M=8)
    src.add_items(SMALL_X, np.array([10, 20]))
    src_path = str(tmp_path / "src.bin")
    src.save_index(src_path)

    dst_hnsw = str(tmp_path / "out.hnsw")
    assert migrate.main(["hnswlib", src_path, dst_hnsw, "--space", "l2"]) == 0
    loaded = hl.HnswIndex.load(dst_hnsw)
    assert len(loaded) == 2 and int(loaded.search(V0, k=1)[0][0]) == 10

    dst_mmap = str(tmp_path / "out.hnswm")
    assert migrate.main(["hnswlib", src_path, dst_mmap, "--space", "l2", "--mmap"]) == 0
    mapped = hl.HnswIndex.open_mmap(dst_mmap)
    assert len(mapped) == 2 and int(mapped.search(V1, k=1)[0][0]) == 20


# ---------------------------------------------------------------- faiss compat


def test_faiss_flat_and_distances():
    idx_l2 = hl_faiss.IndexFlatL2(4)
    idx_l2.add(SMALL_X)
    D, I = idx_l2.search(SMALL_Q, 3)
    assert D.dtype == np.float32 and I.dtype == np.int64
    assert D.shape == (1, 3) and I.shape == (1, 3)
    assert I[0].tolist() == [0, 1, -1]
    np.testing.assert_allclose(D[0, :2], [20.0, 26.0], rtol=1e-5)
    assert D[0, 2] == np.finfo(np.float32).max

    idx_ip = hl_faiss.IndexFlatIP(4)
    idx_ip.add(SMALL_X)
    D_ip, I_ip = idx_ip.search(SMALL_Q, 3)
    assert I_ip[0].tolist() == [0, 1, -1]
    np.testing.assert_allclose(D_ip[0, :2], [3.0, 0.0], rtol=1e-5)
    assert D_ip[0, 2] == -np.finfo(np.float32).max

    lims, Dr, Ir = idx_l2.range_search(SMALL_Q, 21.0)
    assert lims.tolist() == [0, 1] and Ir.tolist() == [0]
    np.testing.assert_allclose(Dr, [20.0], rtol=1e-5)

    x_copy = SMALL_X.copy()
    hl_faiss.normalize_L2(x_copy)
    np.testing.assert_allclose(np.linalg.norm(x_copy, axis=1), [1.0, 1.0], rtol=1e-5)


def test_faiss_hnsw_sq_idmap_factory_and_io(tmp_path):
    idx = hl_faiss.index_factory(16, "IDMap2,HNSW16", hl_faiss.METRIC_L2)
    idx.index.hnsw.efConstruction = 120
    idx.index.hnsw.efSearch = 80
    ext_ids = np.arange(1000, 1400, dtype=np.int64)
    idx.add_with_ids(DATA, ext_ids)
    assert idx.ntotal == 400
    np.testing.assert_allclose(idx.reconstruct(1010), DATA[10])

    D, I = idx.search(DATA[:5], 1)
    assert I[:, 0].tolist() == [1000, 1001, 1002, 1003, 1004]
    np.testing.assert_allclose(D[:, 0], 0.0, atol=1e-5)

    removed = idx.remove_ids(hl_faiss.IDSelectorRange(1000, 1005))
    assert removed == 5 and idx.ntotal == 395

    path = str(tmp_path / "faiss_hnsw.index")
    hl_faiss.write_index(idx, path)
    loaded = hl_faiss.read_index(path)
    assert loaded.ntotal == 395
    _, Il = loaded.search(DATA[10:12], 1)
    assert Il[:, 0].tolist() == [1010, 1011]

    sq = hl_faiss.index_factory(16, "HNSW16_SQ8")
    assert not sq.is_trained
    with pytest.raises(RuntimeError):
        sq.add(DATA)
    sq.train(DATA)
    assert sq.is_trained
    sq.add(DATA)
    sq.hnsw.efSearch = 64
    _, Isq = sq.search(DATA[:3], 1)
    assert Isq[:, 0].tolist() == [0, 1, 2]

    sq.reset()
    assert sq.ntotal == 0


# ---------------------------------------------------------------- annoy compat


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("angular", [math.sqrt(2 * 0.4), math.sqrt(2.0)]),
        ("euclidean", [math.sqrt(20.0), math.sqrt(26.0)]),
        ("manhattan", [6.0, 6.0]),
        ("dot", [3.0, 0.0]),
    ],
)
def test_annoy_metrics_lifecycle_and_io(tmp_path, metric, expected):
    a = hl_annoy.AnnoyIndex(4, metric)
    a.set_seed(7)
    a.add_item(0, V0.tolist())
    a.add_item(1, V1.tolist())
    assert a.get_n_items() == 2
    a.build(10)
    assert a.get_n_trees() == 10

    ids, dists = a.get_nns_by_vector(Q0.tolist(), 2, include_distances=True)
    assert set(ids) == {0, 1}
    if metric != "manhattan":
        assert ids == [0, 1]
        np.testing.assert_allclose(dists, expected, rtol=1e-4)
    else:
        np.testing.assert_allclose(dists, expected, rtol=1e-4)

    np.testing.assert_allclose(a.get_item_vector(0), V0, rtol=1e-5)
    assert a.get_nns_by_item(0, 1) == [0]
    assert a.get_distance(0, 0) == pytest.approx(0.0 if metric != "dot" else 25.0, abs=1e-4)

    fn = str(tmp_path / f"annoy_{metric}.ann")
    a.save(fn)
    b = hl_annoy.AnnoyIndex(4, metric)
    b.load(fn)
    assert b.get_n_items() == 2 and b.get_n_trees() == 10
    assert b.get_nns_by_item(1, 1) == [1]

    b.unbuild()
    q_big = (Q0 * 10.0).tolist()
    b.add_item(2, q_big)
    b.build(10)
    assert b.get_n_items() == 3 and b.get_nns_by_vector(q_big, 1) == [2]
    b.unload()
    assert b.get_n_items() == 0


# ---------------------------------------------------------------- voyager compat


@pytest.mark.parametrize(
    "space,expected",
    [
        (hl_voyager.Space.Euclidean, [20.0, 26.0]),
        (hl_voyager.Space.Cosine, [0.4, 1.0]),
        (hl_voyager.Space.InnerProduct, [-2.0, 1.0]),
    ],
)
def test_voyager_spaces_delete_and_io(tmp_path, space, expected):
    idx = hl_voyager.Index(space, num_dimensions=4, M=12, ef_construction=64)
    assigned = idx.add_items(SMALL_X, np.array([10, 20]))
    assert assigned == [10, 20] and len(idx) == 2 and 10 in idx
    kept = V0 / np.linalg.norm(V0) if space == hl_voyager.Space.Cosine else V0  # Voyager keeps unit vectors there
    np.testing.assert_allclose(idx[10], kept, rtol=1e-6)

    ids1, d1 = idx.query(Q0, k=2)
    assert ids1.shape == (2,) and ids1.dtype == np.uint64 and d1.dtype == np.float32
    assert ids1.tolist() == [10, 20]
    np.testing.assert_allclose(d1, expected, rtol=1e-4)

    ids2, d2 = idx.query(SMALL_Q, k=2)
    assert ids2.shape == (1, 2) and d2.shape == (1, 2)

    idx.mark_deleted(10)
    assert 10 in idx and len(idx) == 2  # as Voyager counts; only query() and get_vector() leave it out
    with pytest.raises(KeyError):
        idx.get_vector(10)
    assert idx.query(Q0, k=1)[0].tolist() == [20]
    idx.unmark_deleted(10)
    assert 10 in idx and len(idx) == 2

    path = str(tmp_path / "voyager.voy")
    idx.save(path)
    loaded = hl_voyager.Index.load(path)
    assert loaded.ids == {10, 20}
    loaded_buf = hl_voyager.Index.load(io.BytesIO(idx.as_bytes()))
    assert loaded_buf.query(Q0, k=1)[0].tolist() == [10]


# ---------------------------------------------------------------- usearch compat


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("l2sq", [20.0, 26.0]),
        ("cos", [0.4, 1.0]),
        ("ip", [-2.0, 1.0]),
    ],
)
def test_usearch_metrics_view_and_batch(tmp_path, metric, expected):
    idx = hl_usearch.Index(ndim=4, metric=metric, connectivity=16, expansion_add=64, expansion_search=64)
    idx.add(np.array([100, 200]), SMALL_X)
    assert len(idx) == 2 and 100 in idx and not idx.contains(999)
    np.testing.assert_allclose(idx.get(100), V0)

    m1 = idx.search(Q0, 2)
    assert isinstance(m1, hl_usearch.Matches)
    assert m1.keys.dtype == np.uint64 and m1.distances.dtype == np.float32
    assert m1.keys.tolist() == [100, 200]
    np.testing.assert_allclose(m1.distances, expected, rtol=1e-4)
    assert m1[0].key == 100

    # BatchMatches for multi-row query
    mb = idx.search(np.stack([Q0, V1]), 2)
    assert isinstance(mb, hl_usearch.BatchMatches)
    assert len(mb) == 2 and mb.keys.shape == (2, 2)
    assert mb[0][0].key == 100 and mb[1][0].key == 200

    # Exact search path
    me = idx.search(Q0, 2, exact=True)
    assert me.keys.tolist() == [100, 200]

    # Save, load, and zero-copy open_mmap view()
    p = str(tmp_path / f"idx_{metric}.usearch")
    idx.save(p)
    reloaded = hl_usearch.Index.restore(p, view=False)
    assert reloaded.search(Q0, 1)[0].key == 100
    viewed = hl_usearch.Index.restore(p, view=True)
    assert viewed.search(Q0, 1)[0].key == 100

    assert idx.remove(100) == 1 and len(idx) == 1
    idx.clear()
    assert len(idx) == 0


# ---------------------------------------------------------------- chromadb compat


def test_chromadb_spaces_filters_and_persistence(tmp_path):
    client = hl_chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    for sp, expected in [("l2", [20.0, 26.0]), ("cosine", [0.4, 1.0]), ("ip", [-2.0, 1.0])]:
        col = client.create_collection(f"col_{sp}", metadata={"hnsw:space": sp})
        col.add(
            ids=["doc_a", "doc_b"],
            embeddings=SMALL_X.tolist(),
            metadatas=[{"tag": "alpha", "year": 2024}, {"tag": "beta", "year": 2021}],
            documents=["hello vector world", "goodbye legacy db"],
        )
        res = col.query(query_embeddings=SMALL_Q.tolist(), n_results=2)
        assert res["ids"] == [["doc_a", "doc_b"]]
        np.testing.assert_allclose(res["distances"][0], expected, rtol=1e-4)
        assert res["documents"] == [["hello vector world", "goodbye legacy db"]]

        # Metadata where filter
        filt = col.query(query_embeddings=SMALL_Q.tolist(), n_results=2, where={"year": {"$gte": 2023}})
        assert filt["ids"] == [["doc_a"]]

        # Document filter
        docf = col.query(
            query_embeddings=SMALL_Q.tolist(),
            n_results=2,
            where_document={"$contains": "legacy"},
        )
        assert docf["ids"] == [["doc_b"]]

    # Reopen PersistentClient from disk and verify full state survived
    client2 = hl_chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    assert len(client2.list_collections()) == 3
    col_l2 = client2.get_collection("col_l2")
    assert col_l2.count() == 2
    col_l2.upsert(
        ids=["doc_a", "doc_c"],
        embeddings=[V1.tolist(), Q0.tolist()],
        metadatas=[{"tag": "alpha", "year": 2025}, {"tag": "gamma", "year": 2026}],
        documents=["updated a", "brand new c"],
    )
    assert col_l2.count() == 3
    got = col_l2.get(where={"tag": {"$in": ["gamma"]}})
    assert got["ids"] == ["doc_c"]
    col_l2.delete(ids=["doc_b"])
    assert col_l2.count() == 2


# ---------------------------------------------------------------- qdrant compat


def test_qdrant_metrics_filters_scroll_and_persistence(tmp_path):
    m = hl_qdrant.models
    qc = hl_qdrant.QdrantClient(path=str(tmp_path / "qdrant"))
    cases = [
        (m.Distance.EUCLID, [math.sqrt(20.0), math.sqrt(26.0)]),
        (m.Distance.COSINE, [0.6, 0.0]),
        (m.Distance.DOT, [3.0, 0.0]),
        (m.Distance.MANHATTAN, [6.0, 6.0]),
    ]
    for dist, expected in cases:
        cname = f"c_{dist.value}"
        qc.create_collection(cname, vectors_config=m.VectorParams(size=4, distance=dist))
        qc.upsert(
            cname,
            points=[
                m.PointStruct(id=10, vector=V0.tolist(), payload={"city": "delhi", "score": 90}),
                m.PointStruct(id="pt-20", vector=V1.tolist(), payload={"city": "mumbai", "score": 40}),
            ],
        )
        resp = qc.query_points(cname, query=Q0.tolist(), limit=2, with_vectors=True)
        assert len(resp.points) == 2
        if dist != m.Distance.MANHATTAN:
            assert [p.id for p in resp.points] == [10, "pt-20"]
            np.testing.assert_allclose([p.score for p in resp.points], expected, rtol=1e-4)
        else:
            np.testing.assert_allclose([p.score for p in resp.points], expected, rtol=1e-4)

    # Filter (must + should + must_not + Range + MatchAny), threshold, scroll, payload, delete
    f = m.Filter(
        must=[
            m.FieldCondition(key="city", match=m.MatchAny(any=["delhi", "pune"])),
            m.FieldCondition(key="score", range=m.Range(gte=50, lt=100)),
        ],
        must_not=[m.FieldCondition(key="city", match=m.MatchValue(value="mumbai"))],
    )
    hits = qc.search("c_Cosine", query_vector=Q0.tolist(), query_filter=f, limit=5, score_threshold=0.5)
    assert [h.id for h in hits] == [10]
    assert qc.count("c_Cosine", count_filter=f).count == 1

    qc.set_payload("c_Cosine", payload={"verified": True}, points=[10])
    recs = qc.retrieve("c_Cosine", ids=[10], with_payload=True)
    assert recs[0].payload["verified"] is True

    page1, next_off = qc.scroll("c_Cosine", limit=1)
    assert len(page1) == 1 and next_off is not None
    page2, next_off2 = qc.scroll("c_Cosine", limit=1, offset=next_off)
    assert len(page2) == 1 and next_off2 is None

    # Reopen from disk and verify persistence
    qc2 = hl_qdrant.QdrantClient(path=str(tmp_path / "qdrant"))
    assert qc2.collection_exists("c_Cosine")
    assert qc2.count("c_Cosine").count == 2
    qc2.delete("c_Cosine", points_selector=m.PointIdsList(points=["pt-20"]))
    assert qc2.count("c_Cosine").count == 1


# ---------------------------------------------------------------- differential parity tests (optional upstream pkgs)


def test_differential_against_real_faiss():
    real_faiss = pytest.importorskip("faiss")
    for cls_name in ("IndexFlatL2", "IndexFlatIP"):
        a = getattr(hl_faiss, cls_name)(16)
        b = getattr(real_faiss, cls_name)(16)
        a.add(DATA)
        b.add(DATA)
        Da, Ia = a.search(QUERIES, 5)
        Db, Ib = b.search(QUERIES, 5)
        np.testing.assert_array_equal(Ia, Ib)
        np.testing.assert_allclose(Da, Db, rtol=1e-4, atol=1e-4)


def test_differential_against_real_annoy():
    real_annoy = pytest.importorskip("annoy")
    for metric in ("angular", "euclidean", "manhattan", "dot"):
        a = hl_annoy.AnnoyIndex(4, metric)
        b = real_annoy.AnnoyIndex(4, metric)
        for i, v in enumerate(SMALL_X):
            a.add_item(i, v.tolist())
            b.add_item(i, v.tolist())
        a.build(10)
        b.build(10)
        ia, da = a.get_nns_by_vector(Q0.tolist(), 2, include_distances=True)
        ib, db = b.get_nns_by_vector(Q0.tolist(), 2, include_distances=True)
        if metric != "manhattan":
            assert ia == ib
        np.testing.assert_allclose(da, db, rtol=1e-4, atol=1e-4)


def test_differential_against_real_voyager():
    real_voyager = pytest.importorskip("voyager")
    for name in ("Euclidean", "InnerProduct", "Cosine"):
        a = hl_voyager.Index(getattr(hl_voyager.Space, name), num_dimensions=4, M=12, ef_construction=64)
        b = real_voyager.Index(getattr(real_voyager.Space, name), num_dimensions=4, M=12, ef_construction=64)
        a.add_items(SMALL_X, np.array([0, 1]))
        b.add_items(SMALL_X, np.array([0, 1]))
        ia, da = a.query(Q0, k=2)
        ib, db = b.query(Q0, k=2)
        assert ia.dtype == ib.dtype and da.dtype == db.dtype
        np.testing.assert_array_equal(ia, ib)
        np.testing.assert_allclose(da, db, rtol=1e-4, atol=1e-4)


def test_differential_against_real_usearch():
    real_usearch = pytest.importorskip("usearch.index")
    for metric in ("l2sq", "ip", "cos"):
        a = hl_usearch.Index(ndim=4, metric=metric)
        b = real_usearch.Index(ndim=4, metric=metric)
        a.add(np.array([0, 1]), SMALL_X)
        b.add(np.array([0, 1]), SMALL_X)
        ma = a.search(Q0, 2)
        mb = b.search(Q0, 2)
        np.testing.assert_array_equal(ma.keys, mb.keys)
        np.testing.assert_allclose(ma.distances, mb.distances, rtol=1e-4, atol=1e-4)


def test_differential_against_real_chromadb():
    real_chroma = pytest.importorskip("chromadb")
    ca = hl_chromadb.Client()
    cb = real_chroma.Client()
    for sp in ("l2", "cosine", "ip"):
        name = f"diff_{sp}"
        col_a = ca.create_collection(name, metadata={"hnsw:space": sp})
        col_b = cb.create_collection(name, metadata={"hnsw:space": sp})
        col_a.add(ids=["a", "b"], embeddings=SMALL_X.tolist())
        col_b.add(ids=["a", "b"], embeddings=SMALL_X.tolist())
        ra = col_a.query(query_embeddings=SMALL_Q.tolist(), n_results=2)
        rb = col_b.query(query_embeddings=SMALL_Q.tolist(), n_results=2)
        assert ra["ids"] == rb["ids"]
        np.testing.assert_allclose(ra["distances"], rb["distances"], rtol=1e-4, atol=1e-4)


def test_differential_against_real_qdrant():
    real_qc_mod = pytest.importorskip("qdrant_client")
    real_models = real_qc_mod.models
    qa = hl_qdrant.QdrantClient(":memory:")
    qb = real_qc_mod.QdrantClient(":memory:")
    for name in ("EUCLID", "COSINE", "DOT", "MANHATTAN"):
        cname = f"diff_{name}"
        qa.create_collection(cname, vectors_config=hl_qdrant.models.VectorParams(size=4, distance=getattr(hl_qdrant.models.Distance, name)))
        qb.create_collection(cname, vectors_config=real_models.VectorParams(size=4, distance=getattr(real_models.Distance, name)))
        qa.upsert(cname, [hl_qdrant.models.PointStruct(id=1, vector=V0.tolist()), hl_qdrant.models.PointStruct(id=2, vector=V1.tolist())])
        qb.upsert(cname, [real_models.PointStruct(id=1, vector=V0.tolist()), real_models.PointStruct(id=2, vector=V1.tolist())])
        ra = qa.query_points(cname, query=Q0.tolist(), limit=2).points
        rb = qb.query_points(cname, query=Q0.tolist(), limit=2).points
        if name != "MANHATTAN":
            assert [p.id for p in ra] == [p.id for p in rb]
        np.testing.assert_allclose([p.score for p in ra], [p.score for p in rb], rtol=1e-4, atol=1e-4)
