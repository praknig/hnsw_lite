"""Moving existing data into hnsw_lite.

* ``from_hnswlib(path, space)``: an hnswlib index file, read directly (no hnswlib needed).
* ``from_faiss(index_or_path)``: a FAISS index (needs the faiss package).
* ``from_chroma(collection)``: a Chroma collection, with its ids, documents and metadata.
* ``read_vectors(path)``: the vectors of an .fvecs, .bvecs, .ivecs or .fbin file, the formats
  of public test data (SIFT, GIST, DEEP, ...); ``read_ivecs`` for their answers, and
  ``write_vectors`` and ``write_ivecs``.

The first three copy the stored vectors into a new hnsw_lite index or collection, which builds its
own graph: results match the source closely (exactly, for exact indexes), not bit for bit.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from typing import Optional

import numpy as np

from . import Collection, HnswIndex, HnswParams, Metric, _core

__all__ = ["from_hnswlib", "from_faiss", "from_chroma", "read_vectors", "read_ivecs", "write_vectors", "write_ivecs"]

_SPACES = {"l2": Metric.L2, "ip": Metric.INNER_PRODUCT, "cosine": Metric.COSINE}


# ---------------------------------------------------------------- hnswlib

# hnswlib's saveIndex (hnswalg.h): offsetLevel0, max_elements, cur_element_count,
# size_data_per_element, label_offset, offsetData (size_t each), maxlevel (int),
# enterpoint_node (uint32), maxM, maxM0, M (size_t), mult (double), ef_construction
# (size_t); then cur_element_count records of size_data_per_element bytes: a link-list
# header (uint32: the count, and the deleted mark 0x01 in its third byte), the links,
# the vector (float32) at offsetData, the label (size_t) at label_offset.
_HEADER = struct.Struct("<QQQQQQiIQQQdQ")


def read_hnswlib(path: str):
    """The labels, vectors and settings of an hnswlib index file: (labels uint64,
    vectors float32 of shape (n, dim), {"M", "ef_construction", "max_elements",
    "deleted"}). Elements marked deleted are left out (counted in "deleted")."""
    with open(path, "rb") as f:
        head = f.read(_HEADER.size)
        if len(head) != _HEADER.size:
            raise ValueError("not an hnswlib index file: shorter than its header")
        (offset_level0, max_elements, count, size_per, label_offset, offset_data, _maxlevel, _entry,
         _max_m, _max_m0, m, _mult, ef_construction) = _HEADER.unpack(head)
        dim_bytes = label_offset - offset_data
        if (offset_level0 != 0 or count > max_elements or size_per < label_offset + 8 or offset_data < 4
                or dim_bytes <= 0 or dim_bytes % 4 or size_per > (1 << 32)):
            raise ValueError("not an hnswlib index file (or one of an unsupported version)")
        # Checked against the file before reading: a damaged header must not make it
        # allocate what the file does not hold.
        if count * size_per > os.path.getsize(path) - _HEADER.size:
            raise ValueError("hnswlib index file truncated (or its header damaged)")
        data = f.read(count * size_per)
        if len(data) != count * size_per:
            raise ValueError("hnswlib index file truncated")
    records = np.frombuffer(data, dtype=np.uint8).reshape(count, size_per)
    deleted = (records[:, 2] & 0x01).astype(bool)
    dim = dim_bytes // 4
    vectors = records[:, offset_data:label_offset].copy().view(np.float32).reshape(count, dim)
    labels = records[:, label_offset:label_offset + 8].copy().view(np.uint64).reshape(count)
    keep = ~deleted
    return labels[keep], np.ascontiguousarray(vectors[keep]), {
        "M": int(m), "ef_construction": int(ef_construction), "max_elements": int(max_elements), "deleted": int(deleted.sum())}


def from_hnswlib(path: str, space: str, *, M: Optional[int] = None, ef_construction: Optional[int] = None) -> HnswIndex:
    """An HnswIndex with the vectors and labels of an hnswlib index file. `space` is the
    one the file was built with ("l2", "ip" or "cosine"; hnswlib does not store it). M
    and ef_construction default to the file's. hnswlib stores cosine vectors normalized,
    which cosine search is unaffected by."""
    if space not in _SPACES:
        raise ValueError("space must be 'l2', 'ip' or 'cosine'")
    labels, vectors, info = read_hnswlib(path)
    params = HnswParams()
    params.M = int(M or info["M"])
    params.ef_construction = int(ef_construction or info["ef_construction"])
    index = HnswIndex(vectors.shape[1], _SPACES[space], params)
    if len(labels):
        index.add(labels, vectors)
    return index


# ---------------------------------------------------------------- FAISS


def from_faiss(index_or_path, *, metric: Optional[Metric] = None, M: int = 16, ef_construction: int = 200) -> HnswIndex:
    """An HnswIndex with the vectors and IDs of a FAISS index (an object, or a file to
    read with faiss). The metric follows the index (L2, or inner product); pass
    metric=Metric.COSINE for vectors normalized for cosine. Indexes that store
    compressed codes (PQ, SQ) give their reconstructions, not the original vectors."""
    try:
        import faiss
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("from_faiss needs faiss: pip install faiss-cpu") from e
    index = faiss.read_index(str(index_or_path)) if isinstance(index_or_path, (str, bytes)) or hasattr(index_or_path, "__fspath__") \
        else index_or_path
    ids = None
    inner = index
    if hasattr(index, "id_map"):  # IndexIDMap / IndexIDMap2: custom IDs over an inner index
        ids = faiss.vector_to_array(index.id_map).astype(np.int64)
        inner = faiss.downcast_index(index.index)
    n, d = int(index.ntotal), int(index.d)
    if hasattr(inner, "make_direct_map"):  # IVF indexes reconstruct only with a direct map
        inner.make_direct_map()
    vectors = inner.reconstruct_n(0, n) if n else np.zeros((0, d), dtype=np.float32)
    if ids is None:
        ids = np.arange(n, dtype=np.int64)
    if (ids < 0).any():
        raise ValueError("from_faiss: negative IDs cannot be stored")
    if metric is None:
        metric = Metric.INNER_PRODUCT if index.metric_type == faiss.METRIC_INNER_PRODUCT else Metric.L2
        if index.metric_type not in (faiss.METRIC_INNER_PRODUCT, faiss.METRIC_L2):
            raise ValueError("from_faiss: only L2 and inner-product indexes are supported")
    params = HnswParams()
    params.M, params.ef_construction = int(M), int(ef_construction)
    out = HnswIndex(d, metric, params)
    if n:
        out.add(ids.astype(np.uint64), np.ascontiguousarray(vectors, dtype=np.float32))
    return out


# ---------------------------------------------------------------- Chroma

_CHROMA_SPACES = {"l2": "l2", "ip": "ip", "cosine": "cosine"}


def _chroma_space(collection) -> str:
    """The distance a Chroma collection uses. Chroma 1 says so in the configuration, wherever
    it was set; before that it was the metadata that counted."""
    configuration = getattr(collection, "configuration_json", None)
    if isinstance(configuration, dict):
        for index in ("hnsw", "spann"):
            space = (configuration.get(index) or {}).get("space")
            if space:
                return str(space).lower()
    return str((getattr(collection, "metadata", None) or {}).get("hnsw:space", "l2")).lower()


def _kind(value) -> Optional[str]:
    if value is None or (isinstance(value, float) and value != value):
        return None  # (stored as missing)
    for kind, name in ((bool, "bool"), (int, "int"), (float, "float"), (str, "text")):
        if isinstance(value, kind):
            return name
    return "list"


def _as_text(value):
    if isinstance(value, (list, tuple)):
        return [_as_text(v) for v in value]
    return value if isinstance(value, str) else json.dumps(value)


def from_chroma(collection, *, batch: int = 1000, mixed: str = "error", **options) -> Collection:
    """A Collection with a Chroma collection's IDs (as string keys), embeddings, documents
    (as text) and metadata, read `batch` at a time, with the same distance. Other Collection
    options may be passed.

    Documents and metadata are read once before anything is written. A field with integers and
    floats becomes a float field. Chroma also lets one field hold, say, numbers in some
    documents and text in others, which a Collection does not: `mixed="error"` refuses such
    fields by name, `mixed="text"` stores their values as text. If anything goes wrong, a new
    `path` is removed again."""
    if batch <= 0:
        raise ValueError("from_chroma: batch must be positive")
    if mixed not in ("error", "text"):
        raise ValueError("from_chroma: mixed must be 'error' or 'text'")
    space = _chroma_space(collection)
    if space not in _CHROMA_SPACES:
        raise ValueError(f"from_chroma: unsupported space {space!r}")

    def pages(*include):
        offset = 0
        while True:
            page = collection.get(include=list(include), limit=batch, offset=offset)
            ids = [str(i) for i in page.get("ids") or []]
            if not ids:
                return
            none = [None] * len(ids)
            yield ids, page.get("embeddings"), page.get("documents") or none, page.get("metadatas") or none
            offset += len(ids)

    text, kinds = False, {}
    for ids, _, documents, metadatas in pages("documents", "metadatas"):
        text = text or any(d is not None for d in documents)
        for metadata in metadatas:
            for name, value in (metadata or {}).items():
                kinds.setdefault(name, set()).add(_kind(value))
    for found in kinds.values():
        found.discard(None)
    floats = {name: float for name, found in kinds.items() if found == {"int", "float"}}
    texts = {name: "list" in found for name, found in kinds.items() if len(found) > 1 and name not in floats}  # with lists?
    if texts and mixed == "error":
        raise ValueError("from_chroma: these metadata fields hold different types in different documents: "
                         + ", ".join(f"{name!r} ({', '.join(sorted(kinds[name]))})" for name in sorted(texts))
                         + "; mixed='text' (hnsw-lite-migrate: --mixed-as-text) stores their values as text")

    def fit(metadata):
        out = {}
        for name, value in (metadata or {}).items():
            if name in texts and _kind(value) is not None:
                value = _as_text(value)
                if texts[name] and not isinstance(value, list):
                    value = [value]
            out[name] = value
        return out

    path = options.get("path")
    new = path is not None and (not os.path.exists(path) or (os.path.isdir(path) and not os.listdir(path)))
    out = None
    try:
        for ids, embeddings, documents, metadatas in pages("embeddings", "documents", "metadatas"):
            if embeddings is None or len(embeddings) != len(ids):
                raise ValueError("from_chroma: the collection returned no embeddings")
            vectors = np.asarray(embeddings, dtype=np.float32)
            if out is None:
                settings = dict(dim=vectors.shape[1], metric=_CHROMA_SPACES[space], string_ids=True, text=text)
                settings.update(options)
                if floats:
                    settings["schema"] = {**floats, **(settings.get("schema") or {})}
                out = Collection(**settings)
            out.upsert_many(ids, vectors, documents if out._core.options.text else None, None, [fit(m) for m in metadatas])
        if out is None:
            raise ValueError("from_chroma: the collection is empty (its dimension is unknown)")
    except BaseException:
        if out is not None:
            out.close()
        if new and os.path.isdir(path):
            shutil.rmtree(path)
        raise
    return out


# ---------------------------------------------------------------- files of vectors

def read_vectors(path, limit: int = 0, first: int = 0) -> np.ndarray:
    """The vectors of a file (by its extension: .fvecs, .bvecs, .ivecs or .fbin) as float32 of
    shape (n, dim): at most `limit` of them (0: all), from number `first` on."""
    return _core._read_vectors(os.fspath(path), limit, first)


def read_ivecs(path, limit: int = 0, first: int = 0) -> np.ndarray:
    """Rows of an .ivecs file as int32: the true nearest neighbors that come with test data."""
    return _core._read_ivecs(os.fspath(path), limit, first)


def write_vectors(path, vectors) -> None:
    """Writes an array (n, dim) to an .fvecs or .fbin file, replacing it once complete."""
    path = os.fspath(path)
    a = np.asarray(vectors, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"write_vectors: expected an array of shape (n, dim), got {a.shape}")
    writer = {".fvecs": _core._write_fvecs, ".fbin": _core._write_fbin}.get(os.path.splitext(path)[1].lower())
    if writer is None:
        raise ValueError("write_vectors: the file name must end in .fvecs or .fbin")
    writer(path, a)


def write_ivecs(path, rows) -> None:
    """Writes an array of whole numbers (n, dim), each within 32 bits, to an .ivecs file."""
    a = np.asarray(rows)
    if a.ndim != 2 or a.dtype.kind not in "iu":
        raise ValueError("write_ivecs: expected whole numbers of shape (n, dim)")
    if a.size and (a.min() < -(1 << 31) or a.max() >= 1 << 31):
        raise ValueError("write_ivecs: a value does not fit in 32 bits")
    _core._write_ivecs(os.fspath(path), a.astype(np.int32))
