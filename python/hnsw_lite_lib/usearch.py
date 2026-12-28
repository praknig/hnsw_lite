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
  distances. Rows of a batch with fewer results than asked for end with key 0 and distance
  NaN; ``counts`` says how many are results.
* A negative NumPy key means its unsigned counterpart (-1: 2^64 - 1), in every method.
"""

from __future__ import annotations

import dataclasses
import enum
import os
import tempfile
import threading
from typing import Optional

import numpy as np

from . import Codec, FlatIndex, HnswIndex, HnswParams, Metric, OriginalsKind
from ._compat import damaged, distance, finite_rows, free_ids, index_bytes, index_from, locked, pack, put_rows, replace_file, unpack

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


def _is_one(keys) -> bool:
    return np.isscalar(keys) or isinstance(keys, (int, np.integer)) or (isinstance(keys, np.ndarray) and keys.ndim == 0)


def _keys(keys) -> list:
    """Keys as integers from 0 to 2^64 - 1. USearch takes signed ones (hashes often are) by
    their bits; what is not a whole number is refused."""
    if isinstance(keys, np.ndarray) and keys.dtype.kind == "u":
        return keys.ravel().tolist()
    out = []
    for k in (keys.ravel().tolist() if isinstance(keys, np.ndarray) else [keys] if _is_one(keys) else list(keys)):
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
            raise TypeError(f"keys must be integers, got {type(k).__name__}")
        if not -(1 << 63) <= k < 1 << 64:
            raise ValueError(f"key {k} does not fit in 64 bits")
        out.append(int(k) % (1 << 64))
    return out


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

    def to_list(self) -> list[tuple[int, float]]:
        return [pair for row in self for pair in row.to_list()]

    def count_matches(self, expected, count: Optional[int] = None) -> int:
        """In how many rows the key expected is among the first `count` results."""
        return sum(int(key) in row.keys[:count].tolist() for key, row in zip(np.asarray(expected).ravel().tolist(), self))

    def mean_recall(self, expected, count: Optional[int] = None) -> float:
        return self.count_matches(expected, count) / len(self) if len(self) else 0.0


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
        self._lock = threading.RLock()

        if path is not None:
            if view:
                self.view(path)
            else:
                self.load(path)
        elif self.ndim > 0:
            self._init_index(self.ndim)

    def _init_index(self, ndim: int) -> None:
        self._index = self._made(ndim)
        self.ndim = int(ndim)

    def _made(self, ndim: int) -> HnswIndex:
        params = HnswParams()
        params.M = self.connectivity
        params.ef_construction = self.expansion_add
        if self._hl_metric == Metric.COSINE:
            params.quantization.originals = OriginalsKind.EXACT
        if self._codec != Codec.NONE:
            params.quantization.codec = self._codec
            params.quantization.train_after = 1024
            params.quantization.rerank = False
        return HnswIndex(int(ndim), self._hl_metric, params)

    @property
    def metric(self) -> MetricKind:
        return self.metric_kind

    @property
    def keys(self) -> np.ndarray:
        """Every key, ascending."""
        return np.array(sorted(self._live.copy()), dtype=np.uint64)

    @property
    def vectors(self) -> np.ndarray:
        """Every vector, in the order of `keys`."""
        with self._lock:
            return np.array([self._index.get_vector(int(k)) for k in self.keys] if self._live else [], dtype=np.float32).reshape(-1, self.ndim)

    def __getitem__(self, keys):
        return self.get(keys)

    def __delitem__(self, keys) -> None:
        self.remove(keys)

    def __len__(self) -> int:
        return len(self._index) if self._index is not None else 0

    @property
    def size(self) -> int:
        return len(self)

    def __contains__(self, key: int) -> bool:
        return bool(self.contains(key))

    def contains(self, keys):
        if _is_one(keys):
            return _keys(keys)[0] in self._live
        return np.array([k in self._live for k in _keys(keys)], dtype=bool)

    def count(self, keys):
        """How many vectors a key has: 1 or 0."""
        found = self.contains(keys)
        return int(found) if _is_one(keys) else found.astype(np.uint64)

    @locked
    def add(self, keys, vectors, threads: int = 0) -> np.ndarray:
        """Adds vectors, all or (if one is wrong) none, and returns their keys. A stored key is
        replaced. `keys=None` takes free ones."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"Expected 1-D or 2-D vectors, got {arr.ndim}-D")
        arr = finite_rows(arr, self.ndim if self._index is not None else arr.shape[1])
        chosen = free_ids(self._next_key, self._live, len(arr)) if keys is None else _keys(keys)
        if len(chosen) != len(arr):
            raise ValueError("Number of keys must match number of vectors")
        if len(set(chosen)) != len(chosen):
            raise ValueError("Duplicate keys in one call")
        if chosen:
            index = self._index if self._index is not None else self._made(arr.shape[1])
            put_rows(index, self._live, chosen, arr, threads)
            self._index, self.ndim = index, arr.shape[1]
            self._next_key = max(self._next_key, max(chosen) + 1)
        return np.array(chosen, dtype=np.uint64)

    def _vector(self, key: int) -> Optional[np.ndarray]:
        vector = self._index.get_vector(key) if key in self._live else None
        return None if vector is None else np.asarray(vector, dtype=np.float32)

    def get(self, keys):
        """The vector of a key (None: not there), or a tuple of them for several."""
        if _is_one(keys):
            return self._vector(_keys(keys)[0])
        return tuple(self._vector(k) for k in _keys(keys))

    @locked
    def remove(self, keys) -> int:
        removed = 0
        for k in _keys(keys):
            if k in self._live and self._index.remove(k):
                self._live.discard(k)
                removed += 1
        return removed

    @locked
    def rename(self, from_: int, to: int) -> bool:
        """Gives a vector another key: False if there is none, or the new key is taken."""
        (old,), (new,) = _keys(from_), _keys(to)
        if old not in self._live or new in self._live:
            return False
        put_rows(self._index, self._live, [new], self._vector(old)[None])
        self.remove(old)
        return True

    def pairwise_distance(self, left: int, right: int) -> float:
        a, b = self.get(left), self.get(right)
        if a is None or b is None:
            raise KeyError(f"no vector with key {left if a is None else right}")
        return distance({MetricKind.Cos: "cos", MetricKind.L2sq: "l2", MetricKind.IP: "ip", MetricKind.L1: "l1",
                         MetricKind.Hamming: "hamming"}[self.metric_kind], a, b)

    def search(self, vectors, count: int = 10, threads: int = 0, exact: bool = False):
        arr = np.asarray(vectors, dtype=np.float32)
        single = arr.ndim == 1 or (arr.ndim == 2 and arr.shape[0] == 1)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if int(count) <= 0:
            raise ValueError("`count` must be a positive integer")
        if arr.ndim != 2:
            raise ValueError(f"Expected 1-D or 2-D vectors, got {arr.ndim}-D")

        def batch(ids: np.ndarray, dists: np.ndarray) -> BatchMatches:
            """Padded to `count` columns, as USearch's are."""
            keys, distances = np.zeros((len(arr), int(count)), np.uint64), np.full((len(arr), int(count)), np.nan, np.float32)
            keys[:, :ids.shape[1]], distances[:, :ids.shape[1]] = ids, dists
            return BatchMatches(keys, distances, np.full(len(arr), ids.shape[1]))

        if self._index is None or len(self) == 0:
            none = np.empty((len(arr), 0), dtype=np.uint64), np.empty((len(arr), 0), dtype=np.float32)
            return Matches(none[0][0], none[1][0]) if single else batch(*none)
        if arr.shape[1] != self.ndim:
            raise ValueError(f"Expected query dim {self.ndim}, got {arr.shape[1]}")
        k = min(int(count), len(self))
        ef = max(int(self.expansion_search), k)

        if exact:
            flat = FlatIndex(self.ndim, self._hl_metric)
            with self._lock:
                stored, vecs = self.keys, self.vectors
            k = min(int(count), len(stored))
            flat.add(stored, vecs, threads=int(threads))
            ids, dists = flat.search_batch(np.ascontiguousarray(arr), k=k, threads=int(threads))
            dists = _to_usearch_dist(self.metric_kind, dists)
            return Matches(ids[0], dists[0]) if single else batch(ids, dists)

        if single:
            ids, dists = self._index.search(np.ascontiguousarray(arr[0]), k=k, ef=ef)
            return Matches(ids, _to_usearch_dist(self.metric_kind, dists))

        ids, dists = self._index.search_batch(np.ascontiguousarray(arr), k=k, ef=ef, threads=int(threads))
        return batch(ids, _to_usearch_dist(self.metric_kind, dists))

    @locked
    def clear(self) -> None:
        self._cleanup_mmap()
        self._live.clear()
        self._next_key = 0
        if self.ndim > 0:
            self._init_index(self.ndim)

    def reset(self) -> None:
        self.clear()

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

    @locked
    def save(self, path) -> None:
        """Writes the index; a file already there stays until the new one is complete."""
        if self._index is None:
            raise RuntimeError("Cannot save an uninitialized Index")
        plain = index_bytes(self._index)
        mapped = index_bytes(self._index, "save_mapped") if self._codec == Codec.NONE else b""
        meta = {
            "ndim": self.ndim,
            "metric": self.metric_kind.value,
            "dtype": self.dtype.value,
            "connectivity": self.connectivity,
            "expansion_add": self.expansion_add,
            "expansion_search": self.expansion_search,
            "next_key": self._next_key,
            "live": sorted(self._live),
            "v3_len": len(plain),
            "v4_len": len(mapped),
        }
        replace_file(path, pack(_MAGIC, meta, plain, mapped))

    @locked
    def _load_common(self, path, *, mmap_view: bool) -> None:
        """The file is read whole first: if it is not good, the index stays as it was."""
        with open(path, "rb") as fh:
            raw = fh.read()
        if not raw.startswith(_MAGIC):
            raise RuntimeError(f"{path!r} is not an hnsw_lite usearch-compat file")
        mapping = None
        with damaged(repr(os.fspath(path))):
            meta, rest = unpack(_MAGIC, raw)
            plain, mapped = rest[:int(meta["v3_len"])], rest[int(meta["v3_len"]):]
            if len(mapped) != int(meta["v4_len"]):
                raise ValueError("cut short")
            values = {k: int(meta[k]) for k in ("ndim", "connectivity", "expansion_add", "expansion_search")}
            metric, dtype = _METRIC_ALIASES[meta["metric"]], _DTYPE_ALIASES[meta["dtype"]]
            next_key, live = int(meta["next_key"]), set(int(x) for x in meta["live"])
            if mmap_view and mapped:
                fd, mapping = tempfile.mkstemp(prefix="hl_us_view_", suffix=".hnswm")
                try:
                    with os.fdopen(fd, "wb") as tf:
                        tf.write(mapped)
                    index = HnswIndex.open_mmap(mapping)  # checked: the file came from outside
                except BaseException:
                    os.unlink(mapping)
                    raise
            else:
                index = index_from(HnswIndex, plain)
        self._cleanup_mmap()
        self._index, self._mmap_tmp, self._live, self._next_key = index, mapping, live, next_key
        (self.metric_kind, self._hl_metric), (self.dtype, self._codec) = metric, dtype
        for name, value in values.items():
            setattr(self, name, value)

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
