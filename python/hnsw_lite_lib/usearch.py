"""USearch's Python API on top of hnsw_lite.

``from hnsw_lite_lib.usearch import Index`` in place of ``from usearch.index import Index``.
Files have a format of their own: USearch's cannot be loaded, nor these by USearch.
``view()`` copies the index to a temporary file and maps that; to map a file in place use
``HnswIndex.save_mapped()`` and ``HnswIndex.open_mmap()``. Adding a stored key replaces its
vector, and ``multi=True`` is not supported.

Distance & return conventions match USearch 2.x:
* ``cos`` / ``MetricKind.Cos``: ``1 - cos``.
* ``l2sq`` / ``MetricKind.L2sq``: squared L2.
* ``ip`` / ``MetricKind.IP``: ``1 - dot``.
* ``l1`` / ``MetricKind.L1``: Manhattan distance.
* ``search()`` returns ``Matches`` for a single vector (or 1-row 2-D array) and
  ``BatchMatches`` for multi-row 2-D query batches, with ``uint64`` keys and ``float32``
  distances.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import os
import struct
import tempfile
from typing import Optional

import numpy as np

from . import Codec, FlatIndex, HnswIndex, HnswParams, Metric, OriginalsKind

__all__ = [
    "MetricKind",
    "ScalarKind",
    "Match",
    "Matches",
    "BatchMatches",
    "Index",
]

_MAGIC = b"USEARCH-COMPAT-1"


class MetricKind(str, enum.Enum):
    Cos = "cos"
    L2sq = "l2sq"
    IP = "ip"
    L1 = "l1"
    Hamming = "hamming"


class ScalarKind(str, enum.Enum):
    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    I8 = "i8"
    B1 = "b1"


_METRIC_ALIASES = {
    "cos": (MetricKind.Cos, Metric.COSINE),
    "cosine": (MetricKind.Cos, Metric.COSINE),
    "l2sq": (MetricKind.L2sq, Metric.L2),
    "l2": (MetricKind.L2sq, Metric.L2),
    "euclidean": (MetricKind.L2sq, Metric.L2),
    "ip": (MetricKind.IP, Metric.INNER_PRODUCT),
    "dot": (MetricKind.IP, Metric.INNER_PRODUCT),
    "l1": (MetricKind.L1, Metric.L1),
    "manhattan": (MetricKind.L1, Metric.L1),
    "hamming": (MetricKind.Hamming, Metric.HAMMING),
}

_DTYPE_ALIASES = {
    "f32": (ScalarKind.F32, Codec.NONE),
    "float32": (ScalarKind.F32, Codec.NONE),
    "f16": (ScalarKind.F16, Codec.F16),
    "float16": (ScalarKind.F16, Codec.F16),
    "bf16": (ScalarKind.BF16, Codec.BF16),
    "i8": (ScalarKind.I8, Codec.SQ8),
    "int8": (ScalarKind.I8, Codec.SQ8),
    "b1": (ScalarKind.B1, Codec.BINARY),
}


def _to_usearch_dist(metric_kind: MetricKind, dists: np.ndarray) -> np.ndarray:
    d = np.asarray(dists, dtype=np.float32)
    return (d + np.float32(1.0)).astype(np.float32) if metric_kind == MetricKind.IP else d


@dataclasses.dataclass(frozen=True)
class Match:
    key: int
    distance: float


class Matches:
    def __init__(self, keys: np.ndarray, distances: np.ndarray):
        self.keys = np.asarray(keys, dtype=np.uint64)
        self.distances = np.asarray(distances, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.keys.shape[0])

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return Matches(self.keys[idx], self.distances[idx])
        return Match(int(self.keys[idx]), float(self.distances[idx]))

    def __iter__(self):
        for k, d in zip(self.keys, self.distances):
            yield Match(int(k), float(d))

    def to_list(self) -> list[tuple[int, float]]:
        return [(int(k), float(d)) for k, d in zip(self.keys, self.distances)]


class BatchMatches:
    def __init__(self, keys: np.ndarray, distances: np.ndarray, counts: Optional[np.ndarray] = None):
        self.keys = np.asarray(keys, dtype=np.uint64)
        self.distances = np.asarray(distances, dtype=np.float32)
        if counts is None:
            self.counts = np.full(self.keys.shape[0], self.keys.shape[1], dtype=np.uint64)
        else:
            self.counts = np.asarray(counts, dtype=np.uint64)

    def __len__(self) -> int:
        return int(self.keys.shape[0])

    def __getitem__(self, idx: int) -> Matches:
        c = int(self.counts[idx])
        return Matches(self.keys[idx, :c], self.distances[idx, :c])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class Index:
    def __init__(
        self,
        ndim: int = 0,
        metric: str | MetricKind = MetricKind.Cos,
        dtype: str | ScalarKind = ScalarKind.F32,
        connectivity: int = 16,
        expansion_add: int = 128,
        expansion_search: int = 64,
        multi: bool = False,
        path: Optional[str] = None,
        view: bool = False,
    ):
        m_key = metric.value if isinstance(metric, MetricKind) else str(metric).lower()
        if m_key not in _METRIC_ALIASES:
            raise ValueError(f"Unsupported metric {metric!r}; expected one of {sorted(_METRIC_ALIASES)}")
        d_key = dtype.value if isinstance(dtype, ScalarKind) else str(dtype).lower()
        if d_key not in _DTYPE_ALIASES:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(_DTYPE_ALIASES)}")

        self.ndim: int = int(ndim)
        self.metric_kind, self._hl_metric = _METRIC_ALIASES[m_key]
        self.dtype, self._codec = _DTYPE_ALIASES[d_key]
        self.connectivity: int = max(2, int(connectivity))
        self.expansion_add: int = max(8, int(expansion_add))
        self.expansion_search: int = max(1, int(expansion_search))
        if multi:
            raise NotImplementedError("hnsw_lite_lib.usearch keeps one vector a key (multi=False)")
        self.multi: bool = False

        self._index: Optional[HnswIndex] = None
        self._live: set[int] = set()
        self._next_key: int = 0
        self._mmap_tmp: Optional[str] = None

        if path is not None:
            if view:
                self.view(path)
            else:
                self.load(path)
        elif self.ndim > 0:
            self._init_index(self.ndim)

    def _init_index(self, ndim: int) -> None:
        self.ndim = int(ndim)
        params = HnswParams()
        params.M = self.connectivity
        params.ef_construction = self.expansion_add
        if self._hl_metric == Metric.COSINE:
            params.quantization.originals = OriginalsKind.EXACT
        if self._codec != Codec.NONE:
            params.quantization.codec = self._codec
            params.quantization.train_after = 1024
            params.quantization.rerank = False
        self._index = HnswIndex(self.ndim, self._hl_metric, params)

    def __len__(self) -> int:
        return len(self._index) if self._index is not None else 0

    @property
    def size(self) -> int:
        return len(self)

    def __contains__(self, key: int) -> bool:
        return bool(self.contains(key))

    def contains(self, keys):
        if np.isscalar(keys) or isinstance(keys, (int, np.integer)):
            return int(keys) in self._live
        arr = np.asarray(keys, dtype=np.uint64).ravel()
        return np.array([int(k) in self._live for k in arr], dtype=bool)

    def add(self, keys, vectors, threads: int = 0):
        arr = np.asarray(vectors, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"Expected 1-D or 2-D vectors, got {arr.ndim}-D")
        if self._index is None:
            self._init_index(arr.shape[1])
        if arr.shape[1] != self.ndim:
            raise ValueError(f"Expected vectors of dim {self.ndim}, got {arr.shape[1]}")

        n = arr.shape[0]
        if keys is None:
            assigned = []
            for _ in range(n):
                while self._next_key in self._live:
                    self._next_key += 1
                assigned.append(self._next_key)
                self._next_key += 1
            key_arr = np.asarray(assigned, dtype=np.uint64)
        elif np.isscalar(keys) or isinstance(keys, (int, np.integer)):
            key_arr = np.asarray([int(keys)], dtype=np.uint64)
        else:
            key_arr = np.asarray(keys, dtype=np.uint64).ravel()

        if key_arr.shape[0] != n:
            raise ValueError("Number of keys must match number of vectors")

        fresh = [int(k) not in self._live for k in key_arr]
        if all(fresh):
            self._index.add(key_arr, np.ascontiguousarray(arr), threads=int(threads))
            self._live.update(int(k) for k in key_arr)
        else:
            if not np.isfinite(arr).all():  # checked for all of them before the first is stored
                raise ValueError("vectors must not contain NaN or infinity")
            for row, k in enumerate(key_arr):
                ki = int(k)
                if ki in self._live:
                    self._index.update(ki, np.ascontiguousarray(arr[row]))
                else:
                    self._index.add(ki, np.ascontiguousarray(arr[row]))
                    self._live.add(ki)
        if n > 0:
            self._next_key = max(self._next_key, int(key_arr.max()) + 1)
        return int(key_arr[0]) if single else key_arr

    def get(self, keys):
        if self._index is None:
            return None
        if np.isscalar(keys) or isinstance(keys, (int, np.integer)):
            ki = int(keys)
            if ki not in self._live:
                return None
            return np.asarray(self._index.get_vector(ki), dtype=np.float32)
        arr = np.asarray(keys, dtype=np.uint64).ravel()
        out = []
        for k in arr:
            ki = int(k)
            out.append(np.asarray(self._index.get_vector(ki), dtype=np.float32) if ki in self._live else None)
        return out

    def remove(self, keys) -> int:
        if self._index is None:
            return 0
        if np.isscalar(keys) or isinstance(keys, (int, np.integer)):
            ki = int(keys)
            if ki in self._live and self._index.remove(ki):
                self._live.discard(ki)
                return 1
            return 0
        arr = np.asarray(keys, dtype=np.uint64).ravel()
        removed = 0
        for k in arr:
            ki = int(k)
            if ki in self._live and self._index.remove(ki):
                self._live.discard(ki)
                removed += 1
        return removed

    def search(self, vectors, count: int = 10, threads: int = 0, exact: bool = False):
        arr = np.asarray(vectors, dtype=np.float32)
        single = arr.ndim == 1 or (arr.ndim == 2 and arr.shape[0] == 1)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self._index is None or len(self) == 0 or int(count) <= 0:
            if single:
                return Matches(np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.float32))
            return BatchMatches(
                np.empty((arr.shape[0], 0), dtype=np.uint64),
                np.empty((arr.shape[0], 0), dtype=np.float32),
            )
        if arr.shape[1] != self.ndim:
            raise ValueError(f"Expected query dim {self.ndim}, got {arr.shape[1]}")
        k = min(int(count), len(self))
        ef = max(int(self.expansion_search), k)

        if exact:
            flat = FlatIndex(self.ndim, self._hl_metric)
            live_sorted = np.asarray(sorted(self._live), dtype=np.uint64)
            vecs = np.stack([np.asarray(self._index.get_vector(int(i)), dtype=np.float32) for i in live_sorted])
            flat.add(live_sorted, vecs, threads=int(threads))
            ids, dists = flat.search_batch(np.ascontiguousarray(arr), k=k, threads=int(threads))
            dists = _to_usearch_dist(self.metric_kind, dists)
            return Matches(ids[0], dists[0]) if single else BatchMatches(ids, dists)

        if single:
            ids, dists = self._index.search(np.ascontiguousarray(arr[0]), k=k, ef=ef)
            return Matches(ids, _to_usearch_dist(self.metric_kind, dists))

        ids, dists = self._index.search_batch(np.ascontiguousarray(arr), k=k, ef=ef, threads=int(threads))
        return BatchMatches(ids, _to_usearch_dist(self.metric_kind, dists))

    def clear(self) -> None:
        self._cleanup_mmap()
        self._live.clear()
        self._next_key = 0
        if self.ndim > 0:
            self._init_index(self.ndim)

    def copy(self) -> "Index":
        fd, tmp = tempfile.mkstemp(prefix="hl_usearch_copy_", suffix=".usearch")
        os.close(fd)
        try:
            self.save(tmp)
            return Index.restore(tmp)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _cleanup_mmap(self) -> None:
        self._index = None
        if getattr(self, "_mmap_tmp", None) and os.path.exists(self._mmap_tmp):  # (__init__ may have raised)
            try:
                os.unlink(self._mmap_tmp)
            except OSError:
                pass
            self._mmap_tmp = None

    def save(self, path: str) -> None:
        if self._index is None:
            raise RuntimeError("Cannot save an uninitialized Index")
        fd, tmp_v3 = tempfile.mkstemp(prefix="hl_us_v3_", suffix=".hnsw")
        os.close(fd)
        tmp_v4 = None
        try:
            self._index.save(tmp_v3)
            with open(tmp_v3, "rb") as fh:
                v3_bytes = fh.read()
            v4_bytes = b""
            if self._codec == Codec.NONE and hasattr(self._index, "save_mapped"):
                fd4, tmp_v4 = tempfile.mkstemp(prefix="hl_us_v4_", suffix=".hnswm")
                os.close(fd4)
                self._index.save_mapped(tmp_v4)
                with open(tmp_v4, "rb") as fh:
                    v4_bytes = fh.read()
        finally:
            if os.path.exists(tmp_v3):
                os.unlink(tmp_v3)
            if tmp_v4 and os.path.exists(tmp_v4):
                os.unlink(tmp_v4)

        meta = {
            "ndim": self.ndim,
            "metric": self.metric_kind.value,
            "dtype": self.dtype.value,
            "connectivity": self.connectivity,
            "expansion_add": self.expansion_add,
            "expansion_search": self.expansion_search,
            "next_key": self._next_key,
            "live": sorted(self._live),
            "v3_len": len(v3_bytes),
            "v4_len": len(v4_bytes),
        }
        header = json.dumps(meta).encode("utf-8")
        with open(path, "wb") as out:
            out.write(_MAGIC)
            out.write(struct.pack("<Q", len(header)))
            out.write(header)
            out.write(v3_bytes)
            out.write(v4_bytes)

    def _load_common(self, path: str, *, mmap_view: bool) -> None:
        self._cleanup_mmap()
        with open(path, "rb") as fh:
            if fh.read(len(_MAGIC)) != _MAGIC:
                raise RuntimeError(f"{path!r} is not an hnsw_lite usearch-compat file")
            (hlen,) = struct.unpack("<Q", fh.read(8))
            meta = json.loads(fh.read(hlen).decode("utf-8"))
            v3_bytes = fh.read(int(meta["v3_len"]))
            v4_bytes = fh.read(int(meta["v4_len"]))

        self.ndim = int(meta["ndim"])
        self.metric_kind, self._hl_metric = _METRIC_ALIASES[meta["metric"]]
        self.dtype, self._codec = _DTYPE_ALIASES[meta["dtype"]]
        self.connectivity = int(meta["connectivity"])
        self.expansion_add = int(meta["expansion_add"])
        self.expansion_search = int(meta["expansion_search"])
        self._next_key = int(meta["next_key"])
        self._live = set(int(x) for x in meta["live"])

        if mmap_view and v4_bytes and hasattr(HnswIndex, "open_mmap"):
            fd, tmp_v4 = tempfile.mkstemp(prefix="hl_us_view_", suffix=".hnswm")
            os.close(fd)
            with open(tmp_v4, "wb") as tf:
                tf.write(v4_bytes)
            self._mmap_tmp = tmp_v4
            self._index = HnswIndex.open_mmap(tmp_v4, verify_checksum=False)
        else:
            fd, tmp_v3 = tempfile.mkstemp(prefix="hl_us_load_", suffix=".hnsw")
            os.close(fd)
            try:
                with open(tmp_v3, "wb") as tf:
                    tf.write(v3_bytes)
                self._index = HnswIndex.load(tmp_v3)
            finally:
                if os.path.exists(tmp_v3):
                    os.unlink(tmp_v3)

    def load(self, path: str) -> None:
        self._load_common(path, mmap_view=False)

    def view(self, path: str) -> None:
        self._load_common(path, mmap_view=True)

    @classmethod
    def restore(cls, path: str, view: bool = False) -> "Index":
        inst = cls(ndim=0)
        if view:
            inst.view(path)
        else:
            inst.load(path)
        return inst

    def __del__(self):
        self._cleanup_mmap()
