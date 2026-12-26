"""Part of Faiss's CPU index API on top of hnsw_lite.

``from hnsw_lite_lib import faiss`` in place of ``import faiss`` runs code that uses only the
names here (``IndexFlatL2``, ``IndexFlatIP``, ``IndexFlat``, ``IndexHNSWFlat``,
``IndexHNSWSQ``, ``IndexIDMap``, ``IndexIDMap2``, ``index_factory``, ``normalize_L2``,
``write_index``, ``read_index``, ``serialize_index``, ``deserialize_index``,
``clone_index``) on top of hnsw_lite's C++20 SIMD engine.

Distance & return conventions match Faiss:
* ``search(x, k)`` returns ``(D, I)`` with ``D.dtype == float32`` and ``I.dtype == int64``.
* ``METRIC_L2`` returns squared L2 distances; ``METRIC_INNER_PRODUCT`` returns positive
  dot products (``+dot``); ``METRIC_L1`` returns Manhattan distances.
* Missing slots when ``ntotal < k`` are padded with ``-1`` and the largest
  float (L2/L1) or its negative (inner product).

What differs:

* There are no IVF, PQ or GPU indexes, and no ``SearchParameters``.
* ``write_index`` writes a format of its own. ``read_index`` reads only that: convert Faiss's
  files with ``hnsw-lite-migrate faiss``.
* ``remove_ids`` works on HNSW indexes too, which keep the other ids. (``IndexFlat``
  renumbers the vectors after a removed one, as in Faiss.)
"""

from __future__ import annotations

import os
import re
import threading
from typing import Optional, Sequence

import numpy as np

from . import Codec, FlatIndex, HnswIndex, HnswParams, Metric
from ._compat import damaged, index_bytes, index_from, locked, pack, replace_file, unpack

__all__ = [
    "METRIC_INNER_PRODUCT",
    "METRIC_L2",
    "METRIC_L1",
    "IO_FLAG_MMAP",
    "ScalarQuantizer",
    "IDSelector",
    "IDSelectorBatch",
    "IDSelectorArray",
    "IDSelectorRange",
    "IndexFlat",
    "IndexFlatL2",
    "IndexFlatIP",
    "IndexHNSWFlat",
    "IndexHNSWSQ",
    "IndexIDMap",
    "IndexIDMap2",
    "index_factory",
    "normalize_L2",
    "write_index",
    "serialize_index",
    "deserialize_index",
    "clone_index",
    "read_index",
    "omp_set_num_threads",
    "omp_get_max_threads",
]

METRIC_INNER_PRODUCT = 0
METRIC_L2 = 1
METRIC_L1 = 2

IO_FLAG_MMAP = 1

_MAGIC = b"FAISS-COMPAT-1\x00\x00"
_NUM_THREADS = 0


def omp_set_num_threads(num_threads: int) -> None:
    global _NUM_THREADS
    if int(num_threads) < 0:
        raise ValueError("num_threads must be >= 0")
    _NUM_THREADS = int(num_threads)


def omp_get_max_threads() -> int:
    return _NUM_THREADS if _NUM_THREADS > 0 else (os.cpu_count() or 1)


def normalize_L2(x: np.ndarray) -> None:
    """In-place L2 row normalization matching ``faiss.normalize_L2``."""
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"normalize_L2 expects a 2-D array, got {arr.ndim}-D")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    arr[nonzero] /= norms[nonzero]


class ScalarQuantizer:
    QT_8bit = 0
    QT_4bit = 1
    QT_8bit_uniform = 2
    QT_4bit_uniform = 3
    QT_fp16 = 4
    QT_8bit_direct = 5
    QT_6bit = 6
    QT_bf16 = 7


_METRIC_MAP = {
    METRIC_L2: Metric.L2,
    METRIC_INNER_PRODUCT: Metric.INNER_PRODUCT,
    METRIC_L1: Metric.L1,
}

_SQ_CODEC_MAP = {
    ScalarQuantizer.QT_8bit: Codec.SQ8,
    ScalarQuantizer.QT_8bit_uniform: Codec.SQ8,
    ScalarQuantizer.QT_8bit_direct: Codec.SQ8,
    ScalarQuantizer.QT_fp16: Codec.F16,
    ScalarQuantizer.QT_bf16: Codec.BF16,
    ScalarQuantizer.QT_4bit: Codec.RABITQ4,
    ScalarQuantizer.QT_4bit_uniform: Codec.RABITQ4,
}


def _to_hl_metric(metric_type: int):
    if metric_type not in _METRIC_MAP:
        raise ValueError(f"Unsupported Faiss metric_type: {metric_type}")
    return _METRIC_MAP[metric_type]


def _as_2d(x, d: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != d:
        raise ValueError(f"Expected 2-D float32 array with shape (n, {d}), got {a.shape}")
    return np.ascontiguousarray(a)


def _to_faiss_dist(metric_type: int, dists: np.ndarray) -> np.ndarray:
    d = np.asarray(dists, dtype=np.float32)
    # hnsw_lite stores inner product as -dot; Faiss reports +dot (larger is closer).
    return (-d).astype(np.float32) if metric_type == METRIC_INNER_PRODUCT else d


def _pad_val(metric_type: int) -> np.float32:
    largest = np.finfo(np.float32).max
    return -largest if metric_type == METRIC_INNER_PRODUCT else largest


class IDSelector:
    def is_member(self, id_: int) -> bool:
        raise NotImplementedError


class IDSelectorBatch(IDSelector):
    def __init__(self, ids: Sequence[int]):
        arr = np.asarray(ids, dtype=np.int64).ravel()
        self._ids = set(int(x) for x in arr)

    def is_member(self, id_: int) -> bool:
        return int(id_) in self._ids


class IDSelectorArray(IDSelectorBatch):
    pass


class IDSelectorRange(IDSelector):
    def __init__(self, imin: int, imax: int):
        self.imin = int(imin)
        self.imax = int(imax)

    def is_member(self, id_: int) -> bool:
        return self.imin <= int(id_) < self.imax


class _HnswConfigView:
    """Exposes Faiss's ``index.hnsw.efConstruction`` and ``index.hnsw.efSearch``."""

    def __init__(self, owner: "_BaseHnsw"):
        self._owner = owner
        self.efSearch: int = 16
        self._ef_construction: int = 40

    @property
    def efConstruction(self) -> int:
        return self._ef_construction

    @efConstruction.setter
    def efConstruction(self, value: int) -> None:
        val = int(value)
        if val <= 0:
            raise ValueError("efConstruction must be positive")
        self._ef_construction = val
        # Rebuild empty backing index if no vectors have been added yet so the new
        # ef_construction takes effect, matching Faiss usage (`idx.hnsw.efConstruction = 200`).
        if self._owner.ntotal == 0:
            self._owner._rebuild_empty()


class _BaseIndex:
    def __init__(self, d: int, metric_type: int = METRIC_L2):
        if int(d) <= 0:
            raise ValueError("dimension d must be positive")
        self.d: int = int(d)
        self.metric_type: int = int(metric_type)
        self._hl_metric = _to_hl_metric(self.metric_type)
        self.is_trained: bool = True
        self._next_id: int = 0
        self._live_ids: set[int] = set()
        self._index = None
        self._lock = threading.RLock()

    def __reduce__(self):  # pickling and copy.deepcopy()
        return deserialize_index, (serialize_index(self),)

    @property
    def ntotal(self) -> int:
        return len(self._live_ids)

    @locked
    def train(self, x) -> None:
        _as_2d(x, self.d)
        self.is_trained = True

    @locked
    def add(self, x) -> None:
        arr = _as_2d(x, self.d)
        n = arr.shape[0]
        if n == 0:
            return
        ids = np.arange(self._next_id, self._next_id + n, dtype=np.uint64)
        self._index.add(ids, arr, threads=_NUM_THREADS)
        self._live_ids.update(int(i) for i in ids)
        self._next_id += n

    @locked
    def add_with_ids(self, x, xids) -> None:
        raise RuntimeError(f"{type(self).__name__} does not support add_with_ids; wrap it with IndexIDMap")

    def _search_core(self, q_2d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def search(self, x, k: int) -> tuple[np.ndarray, np.ndarray]:
        arr = _as_2d(x, self.d)
        k = int(k)
        if k < 0:
            raise ValueError("k must be non-negative")
        nq = arr.shape[0]
        D = np.full((nq, k), _pad_val(self.metric_type), dtype=np.float32)
        I = np.full((nq, k), -1, dtype=np.int64)
        if nq == 0 or k == 0 or self.ntotal == 0:
            return D, I
        k_eff = min(k, self.ntotal)
        ids, dists = self._search_core(arr, k_eff)
        w = ids.shape[1]
        I[:, :w] = ids.astype(np.int64)
        D[:, :w] = _to_faiss_dist(self.metric_type, dists)
        return D, I

    def range_search(self, x, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = _as_2d(x, self.d)
        nq = arr.shape[0]
        lims = np.zeros(nq + 1, dtype=np.uint64)
        if nq == 0 or self.ntotal == 0:
            return lims, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
        all_d = []
        all_i = []
        # Exact range filter over returned candidates (exact for Flat, widened for HNSW).
        k_fetch = self.ntotal
        D, I = self.search(arr, k_fetch)
        rad = float(radius)
        for row in range(nq):
            valid = I[row] >= 0
            if self.metric_type == METRIC_INNER_PRODUCT:
                mask = valid & (D[row] > rad)
            else:
                mask = valid & (D[row] < rad)
            d_row = D[row][mask]
            i_row = I[row][mask]
            all_d.append(d_row)
            all_i.append(i_row)
            lims[row + 1] = lims[row] + len(i_row)
        return (
            lims,
            np.concatenate(all_d).astype(np.float32) if all_d else np.empty(0, dtype=np.float32),
            np.concatenate(all_i).astype(np.int64) if all_i else np.empty(0, dtype=np.int64),
        )

    def reconstruct(self, key: int) -> np.ndarray:
        vector = self._index.get_vector(int(key)) if int(key) >= 0 else None
        if vector is None:
            raise RuntimeError(f"no vector with id {int(key)}")
        return np.asarray(vector, dtype=np.float32)

    def reconstruct_n(self, n0: int = 0, ni: int = -1) -> np.ndarray:
        """The vectors n0 to n0 + ni - 1 (ni=-1: to the last)."""
        ni = self.ntotal - int(n0) if int(ni) == -1 else int(ni)
        if int(n0) < 0 or ni < 0:
            raise RuntimeError(f"reconstruct_n: no vectors {n0} to {int(n0) + ni - 1}")
        return self.reconstruct_batch(range(int(n0), int(n0) + ni))

    def reconstruct_batch(self, keys) -> np.ndarray:
        rows = [self.reconstruct(int(k)) for k in keys]
        return np.stack(rows) if rows else np.empty((0, self.d), dtype=np.float32)

    def search_and_reconstruct(self, x, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """search(), and the vectors found: (n, k, d), NaN where nothing was."""
        D, I = self.search(x, k)
        R = np.full((*I.shape, self.d), np.nan, dtype=np.float32)
        for place in zip(*np.nonzero(I != -1)):
            R[place] = self.reconstruct(int(I[place]))
        return D, I, R

    def assign(self, x, k: int = 1) -> np.ndarray:
        return self.search(x, k)[1]

    @locked
    def remove_ids(self, sel) -> int:
        if isinstance(sel, IDSelector):
            targets = [i for i in list(self._live_ids) if sel.is_member(i)]
        else:
            arr = np.asarray(sel, dtype=np.int64).ravel()
            targets = [int(i) for i in arr if int(i) in self._live_ids]
        removed = 0
        for i in targets:
            if self._index.remove(int(i)):
                self._live_ids.discard(i)
                removed += 1
        return removed

    @locked
    def reset(self) -> None:
        self._live_ids.clear()
        self._next_id = 0
        self._rebuild_empty()

    def _rebuild_empty(self) -> None:
        raise NotImplementedError

    def _meta_dict(self) -> dict:
        raise NotImplementedError


class IndexFlat(_BaseIndex):
    def __init__(self, d: int, metric_type: int = METRIC_L2):
        super().__init__(d, metric_type)
        self._rebuild_empty()

    def _rebuild_empty(self) -> None:
        self._index = FlatIndex(self.d, self._hl_metric)

    @locked
    def remove_ids(self, sel) -> int:
        """The vectors after a removed one move up, so that ids stay 0 to ntotal - 1."""
        targets = [i for i in self._live_ids if sel.is_member(i)] if isinstance(sel, IDSelector) else np.asarray(sel, dtype=np.int64).ravel().tolist()
        left = sorted(self._live_ids.difference(targets))
        removed = self.ntotal - len(left)
        if removed:
            index = FlatIndex(self.d, self._hl_metric)
            if left:
                index.add(np.arange(len(left), dtype=np.uint64), self.reconstruct_batch(left), threads=_NUM_THREADS)
            self._index, self._live_ids, self._next_id = index, set(range(len(left))), len(left)
        return removed

    def _search_core(self, q_2d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self._index.search_batch(q_2d, k=k, threads=_NUM_THREADS)

    def _meta_dict(self) -> dict:
        return {
            "kind": "IndexFlat",
            "d": self.d,
            "metric_type": self.metric_type,
            "next_id": self._next_id,
            "live_ids": sorted(self._live_ids),
        }


class IndexFlatL2(IndexFlat):
    def __init__(self, d: int):
        super().__init__(d, METRIC_L2)


class IndexFlatIP(IndexFlat):
    def __init__(self, d: int):
        super().__init__(d, METRIC_INNER_PRODUCT)


class _BaseHnsw(_BaseIndex):
    def __init__(self, d: int, M: int = 32, metric_type: int = METRIC_L2, qtype: Optional[int] = None):
        super().__init__(d, metric_type)
        self.M: int = int(M)
        self._qtype: Optional[int] = qtype
        self.hnsw = _HnswConfigView(self)
        self.is_trained = qtype is None
        self._rebuild_empty()

    def _rebuild_empty(self) -> None:
        params = HnswParams()
        params.M = self.M
        params.ef_construction = self.hnsw._ef_construction
        if self._qtype is not None:
            if self._qtype not in _SQ_CODEC_MAP:
                raise ValueError(f"Unsupported ScalarQuantizer type: {self._qtype}")
            params.quantization.codec = _SQ_CODEC_MAP[self._qtype]
            params.quantization.rerank = True
            params.quantization.train_after = 1024
        self._index = HnswIndex(self.d, self._hl_metric, params)

    @locked
    def train(self, x) -> None:
        arr = _as_2d(x, self.d)
        self.is_trained = True
        if self._qtype is not None and self.ntotal == 0:
            params = HnswParams()
            params.M = self.M
            params.ef_construction = self.hnsw._ef_construction
            params.quantization.codec = _SQ_CODEC_MAP[self._qtype]
            params.quantization.rerank = True
            params.quantization.train_after = min(50000, max(16, arr.shape[0]))
            self._index = HnswIndex(self.d, self._hl_metric, params)

    @locked
    def add(self, x) -> None:
        if not self.is_trained:
            raise RuntimeError("IndexHNSWSQ must be trained before calling add()")
        super().add(x)

    def _search_core(self, q_2d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        ef = max(int(self.hnsw.efSearch), k)
        return self._index.search_batch(q_2d, k=k, ef=ef, threads=_NUM_THREADS)

    def _meta_dict(self) -> dict:
        return {
            "kind": "IndexHNSWSQ" if self._qtype is not None else "IndexHNSWFlat",
            "d": self.d,
            "M": self.M,
            "qtype": self._qtype,
            "metric_type": self.metric_type,
            "ef_construction": self.hnsw._ef_construction,
            "ef_search": self.hnsw.efSearch,
            "is_trained": self.is_trained,
            "next_id": self._next_id,
            "live_ids": sorted(self._live_ids),
        }


class IndexHNSWFlat(_BaseHnsw):
    def __init__(self, d: int, M: int = 32, metric: int = METRIC_L2):
        super().__init__(d, M=M, metric_type=metric, qtype=None)


class IndexHNSWSQ(_BaseHnsw):
    def __init__(self, d: int, qtype: int, M: int = 32, metric: int = METRIC_L2):
        super().__init__(d, M=M, metric_type=metric, qtype=int(qtype))


class IndexIDMap(_BaseIndex):
    """Wraps any Faiss index to support arbitrary 64-bit integer IDs via ``add_with_ids``."""

    def __init__(self, index: _BaseIndex):
        if index.ntotal:  # its vectors would have no ids
            raise RuntimeError("index must be empty on input: wrap it first, then add_with_ids()")
        super().__init__(index.d, index.metric_type)
        self.index = index
        self.is_trained = index.is_trained
        # The wrapped index numbers its vectors itself. An id given twice names two vectors, as in Faiss.
        self._ext_to_int: dict[int, list[int]] = {}
        self._int_to_ext: dict[int, int] = {}
        self._next_internal: int = 0

    @property
    def ntotal(self) -> int:
        return len(self._int_to_ext)

    @locked
    def train(self, x) -> None:
        self.index.train(x)
        self.is_trained = self.index.is_trained

    @locked
    def add(self, x) -> None:
        raise RuntimeError("IndexIDMap requires add_with_ids(x, xids)")

    @locked
    def add_with_ids(self, x, xids) -> None:
        arr = _as_2d(x, self.d)
        ids_ext = np.asarray(xids, dtype=np.int64).ravel()
        if ids_ext.shape[0] != arr.shape[0]:
            raise ValueError("Number of IDs must match number of vectors")
        if self.index.ntotal != self.ntotal:
            raise RuntimeError("vectors were added to the wrapped index itself, without ids")
        if not self.index.is_trained:
            raise RuntimeError("Underlying index is not trained")
        if not len(arr):
            return
        internal_ids = np.arange(self._next_internal, self._next_internal + len(arr), dtype=np.uint64)
        self.index._index.add(internal_ids, arr, threads=_NUM_THREADS)  # all or nothing, so before anything else changes
        self._next_internal += len(arr)
        for int_id, ext in zip(internal_ids.tolist(), ids_ext.tolist()):
            self._ext_to_int.setdefault(ext, []).append(int_id)
            self._int_to_ext[int_id] = ext
            self.index._live_ids.add(int_id)

    def _search_core(self, q_2d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        int_ids, dists = self.index._search_core(q_2d, k)
        ext_ids = np.vectorize(lambda i: self._int_to_ext.get(int(i), -1), otypes=[np.int64])(int_ids)
        return ext_ids, dists

    @locked
    def remove_ids(self, sel) -> int:
        if isinstance(sel, IDSelector):
            targets = [ext for ext in list(self._ext_to_int) if sel.is_member(ext)]
        else:
            arr = np.asarray(sel, dtype=np.int64).ravel()
            targets = [x for x in dict.fromkeys(arr.tolist()) if x in self._ext_to_int]
        removed = 0
        for ext in targets:
            for int_id in self._ext_to_int.pop(ext):
                del self._int_to_ext[int_id]
                self.index._index.remove(int_id)
                self.index._live_ids.discard(int_id)
                removed += 1
        return removed

    def reconstruct(self, key: int) -> np.ndarray:
        ext = int(key)
        if ext not in self._ext_to_int:
            raise RuntimeError(f"no vector with id {ext}")
        return self.index.reconstruct(self._ext_to_int[ext][-1])

    @locked
    def reset(self) -> None:
        self._ext_to_int.clear()
        self._int_to_ext.clear()
        self._next_internal = 0
        self.index.reset()

    def _rebuild_empty(self) -> None:
        self.index._rebuild_empty()

    def _meta_dict(self) -> dict:
        return {
            "kind": type(self).__name__,
            "inner": self.index._meta_dict(),
            "next_internal": self._next_internal,
            "mapping": [[ext, i] for i, ext in self._int_to_ext.items()],
        }


class IndexIDMap2(IndexIDMap):
    pass


def index_factory(d: int, description: str, metric: int = METRIC_L2) -> _BaseIndex:
    """Create a Faiss-compatible index from a factory string such as ``Flat``,
    ``HNSW32``, ``HNSW16_SQ8``, ``IDMap,HNSW32``, or ``Flat,IDMap2``."""
    desc = description.replace(" ", "")
    wrap_cls = None
    for name, cls in (("IDMap2", IndexIDMap2), ("IDMap", IndexIDMap)):
        if wrap_cls is None and (desc.startswith(name + ",") or desc.endswith("," + name)):
            wrap_cls = cls
            desc = desc[len(name) + 1:] if desc.startswith(name + ",") else desc[:-len(name) - 1]

    if desc == "Flat":
        idx: _BaseIndex = IndexFlat(d, metric)
    else:
        m_hnsw = re.fullmatch(r"HNSW(\d+)(?:[_,](Flat|SQ8|SQfp16|SQbf16|SQ4))?", desc)
        if not m_hnsw:
            raise ValueError(f"Unsupported index_factory description: {description!r}; hnsw-lite has Flat, HNSWn, HNSWn_SQ8, _SQ4, _SQfp16 and "
                             "_SQbf16, with IDMap, or IDMap2, before or after them")
        M = int(m_hnsw.group(1))
        suffix = m_hnsw.group(2)
        if suffix in (None, "Flat"):
            idx = IndexHNSWFlat(d, M=M, metric=metric)
        elif suffix == "SQ8":
            idx = IndexHNSWSQ(d, ScalarQuantizer.QT_8bit, M=M, metric=metric)
        elif suffix == "SQfp16":
            idx = IndexHNSWSQ(d, ScalarQuantizer.QT_fp16, M=M, metric=metric)
        elif suffix == "SQbf16":
            idx = IndexHNSWSQ(d, ScalarQuantizer.QT_bf16, M=M, metric=metric)
        else:
            idx = IndexHNSWSQ(d, ScalarQuantizer.QT_4bit, M=M, metric=metric)

    return wrap_cls(idx) if wrap_cls is not None else idx


def _parts(index: _BaseIndex) -> list:
    with index._lock:
        inner = index.index if isinstance(index, IndexIDMap) else index
        return pack(_MAGIC, index._meta_dict(), index_bytes(inner._index))


def _read(raw: bytes, what: str) -> _BaseIndex:
    if not raw.startswith(_MAGIC):
        raise RuntimeError(f"{what} was not written by hnsw_lite_lib.faiss.write_index. A file of Faiss itself can be converted: "
                           "hnsw-lite-migrate faiss INPUT OUTPUT, or hnsw_lite_lib.importers.from_faiss")
    with damaged(what):
        return _reconstruct_from_meta(*unpack(_MAGIC, raw))


def write_index(index: _BaseIndex, fname: str) -> None:
    """Writes an index to one file; a file already there stays until the new one is complete."""
    replace_file(fname, _parts(index))


def read_index(fname: str, io_flags: int = 0) -> _BaseIndex:
    """Load an index written by ``write_index``."""
    with open(fname, "rb") as fh:
        return _read(fh.read(), repr(os.fspath(fname)))


def serialize_index(index: _BaseIndex) -> np.ndarray:
    """An index as an array of bytes (uint8), for ``deserialize_index``."""
    return np.frombuffer(b"".join(_parts(index)), dtype=np.uint8).copy()


def deserialize_index(data: np.ndarray) -> _BaseIndex:
    return _read(np.asarray(data, dtype=np.uint8).tobytes(), "The data")


def clone_index(index: _BaseIndex) -> _BaseIndex:
    return deserialize_index(serialize_index(index))


def _reconstruct_from_meta(meta: dict, payload: bytes) -> _BaseIndex:
    kind = meta["kind"]
    if kind in ("IndexIDMap", "IndexIDMap2"):
        inner = _reconstruct_from_meta(meta["inner"], payload)
        cls = IndexIDMap2 if kind == "IndexIDMap2" else IndexIDMap
        stored, inner._live_ids = inner._live_ids, set()  # (it takes an empty index)
        wrapped = cls(inner)
        inner._live_ids = stored
        wrapped._next_internal = int(meta["next_internal"])
        for ext_k, int_v in meta["mapping"]:
            wrapped._ext_to_int.setdefault(int(ext_k), []).append(int(int_v))
            wrapped._int_to_ext[int(int_v)] = int(ext_k)
        return wrapped

    if kind == "IndexFlat":
        idx = IndexFlat(meta["d"], meta["metric_type"])
        idx._index = index_from(FlatIndex, payload)
        idx._next_id = int(meta["next_id"])
        idx._live_ids = set(int(x) for x in meta["live_ids"])
        return idx

    if kind in ("IndexHNSWFlat", "IndexHNSWSQ"):
        if kind == "IndexHNSWSQ":
            idx = IndexHNSWSQ(meta["d"], meta["qtype"], M=meta["M"], metric=meta["metric_type"])
        else:
            idx = IndexHNSWFlat(meta["d"], M=meta["M"], metric=meta["metric_type"])
        idx.hnsw._ef_construction = int(meta["ef_construction"])
        idx.hnsw.efSearch = int(meta["ef_search"])
        idx.is_trained = bool(meta["is_trained"])
        idx._index = index_from(HnswIndex, payload)
        idx._next_id = int(meta["next_id"])
        idx._live_ids = set(int(x) for x in meta["live_ids"])
        return idx

    raise RuntimeError(f"Unknown index kind in file: {kind!r}")
