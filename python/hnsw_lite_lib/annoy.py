"""Annoy's Python API on top of hnsw_lite.

``from hnsw_lite_lib.annoy import AnnoyIndex`` in place of ``from annoy import AnnoyIndex``.
Files have a format of their own: Annoy's cannot be loaded, nor these by Annoy.

Distance conventions match Annoy 1.17:
* ``"angular"``: Euclidean distance between unit-normalized vectors, ``sqrt(2 * (1 - cos))``.
* ``"euclidean"``: true Euclidean distance ``sqrt(sum((a - b)^2))``.
* ``"manhattan"``: L1 distance ``sum(|a - b|)``.
* ``"dot"``: positive inner product ``a @ b`` (larger is closer).
* ``"hamming"``: bit Hamming distance.
"""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
from typing import Optional, Sequence

import numpy as np

from . import HnswIndex, HnswParams, Metric, OriginalsKind

__all__ = ["AnnoyIndex"]

_MAGIC = b"ANNOY-COMPAT-1\x00\x00"
_METRICS = {
    "angular": Metric.COSINE,
    "euclidean": Metric.L2,
    "manhattan": Metric.L1,
    "dot": Metric.INNER_PRODUCT,
    "hamming": Metric.HAMMING,
}


def _to_annoy_dist(metric: str, d: float) -> float:
    if metric == "angular":
        return math.sqrt(max(0.0, 2.0 * float(d)))
    if metric == "euclidean":
        return math.sqrt(max(0.0, float(d)))
    if metric == "dot":
        return -float(d)
    return float(d)


class AnnoyIndex:
    def __init__(self, f: int, metric: str = "angular"):
        if int(f) <= 0:
            raise ValueError("Dimension f must be positive")
        if metric not in _METRICS:
            raise ValueError(f"Unknown metric {metric!r}; expected one of {sorted(_METRICS)}")
        self.f: int = int(f)
        self._metric_name: str = metric
        self._metric = _METRICS[metric]
        self._seed: int = 42
        self._n_trees: int = 0
        self._built: bool = False
        self._pending: dict[int, np.ndarray] = {}
        self._index: Optional[HnswIndex] = None
        self._n_items: int = 0
        self._disk_path: Optional[str] = None

    def set_seed(self, seed: int) -> None:
        self._seed = int(seed)

    def on_disk_build(self, fn: str) -> bool:
        self._disk_path = str(fn)
        return True

    def add_item(self, i: int, vector: Sequence[float]) -> None:
        if self._built:
            raise Exception("You can't add an item to a built index")
        idx = int(i)
        if idx < 0:
            raise IndexError("Item index must be non-negative")
        vec = np.asarray(vector, dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != self.f:
            raise ValueError(f"Vector length {vec.shape} does not match dimension {self.f}")
        self._pending[idx] = vec.copy()
        self._n_items = max(self._n_items, idx + 1)

    def build(self, n_trees: int, n_jobs: int = -1) -> bool:
        if self._built:
            raise Exception("You can't build a built index")
        self._n_trees = max(1, int(n_trees))
        params = HnswParams()
        # Scale M mildly with n_trees so higher tree budgets yield denser, higher-recall graphs.
        params.M = min(48, max(16, int(n_trees)))
        params.ef_construction = min(400, max(128, int(n_trees) * 8))
        params.seed = self._seed
        if self._metric == Metric.COSINE:
            params.quantization.originals = OriginalsKind.EXACT
        self._index = HnswIndex(self.f, self._metric, params)
        if self._pending:
            ids = np.array(sorted(self._pending.keys()), dtype=np.uint64)
            vecs = np.stack([self._pending[int(k)] for k in ids], axis=0)
            threads = 0 if int(n_jobs) <= 0 else int(n_jobs)
            self._index.add(ids, vecs, threads=threads)
        self._built = True
        if self._disk_path:
            self.save(self._disk_path)
        return True

    def unbuild(self) -> bool:
        if not self._built:
            return True
        # Re-populate pending map from live index so more items can be added.
        if self._index is not None and not self._pending:
            for idx in range(self._n_items):
                vector = self._index.get_vector(idx)
                if vector is not None:  # (ids may have gaps)
                    self._pending[idx] = np.asarray(vector, dtype=np.float32)
        self._index = None
        self._built = False
        self._n_trees = 0
        return True

    def _ef_for(self, n: int, search_k: int) -> int:
        if search_k is None or int(search_k) <= 0:
            return max(64, int(n) * 4)
        # Annoy's search_k defaults to n_trees * n; map sensibly to HNSW ef.
        return max(int(n), min(2048, max(32, int(search_k) // 4)))

    def get_nns_by_vector(
        self,
        vector: Sequence[float],
        n: int,
        search_k: int = -1,
        include_distances: bool = False,
    ):
        if not self._built or self._index is None:
            raise Exception("Index is not built")
        q = np.asarray(vector, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.f:
            raise ValueError(f"Vector length {q.shape} does not match dimension {self.f}")
        k = min(int(n), len(self._index))
        if k <= 0:
            return ([], []) if include_distances else []
        ids, dists = self._index.search(q, k=k, ef=self._ef_for(k, search_k))
        id_list = [int(x) for x in ids]
        if include_distances:
            return id_list, [_to_annoy_dist(self._metric_name, float(d)) for d in dists]
        return id_list

    def get_nns_by_item(
        self,
        i: int,
        n: int,
        search_k: int = -1,
        include_distances: bool = False,
    ):
        vec = self.get_item_vector(i)
        return self.get_nns_by_vector(vec, n, search_k=search_k, include_distances=include_distances)

    def get_item_vector(self, i: int) -> list[float]:
        idx = int(i)
        if not 0 <= idx < self._n_items:
            raise IndexError(f"Item {idx} out of range")
        vector = self._pending.get(idx) if self._index is None else self._index.get_vector(idx)
        if vector is None:  # never added, though a later one was: Annoy has zeros there
            return [0.0] * self.f
        return np.asarray(vector, dtype=np.float32).tolist()

    def get_distance(self, i: int, j: int) -> float:
        a = np.asarray(self.get_item_vector(i), dtype=np.float64)
        b = np.asarray(self.get_item_vector(j), dtype=np.float64)
        if self._metric_name == "euclidean":
            return float(np.linalg.norm(a - b))
        if self._metric_name == "manhattan":
            return float(np.abs(a - b).sum())
        if self._metric_name == "dot":
            return float(np.dot(a, b))
        if self._metric_name == "angular":
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b)
            if na == 0.0 or nb == 0.0:
                return math.sqrt(2.0)
            cos = max(-1.0, min(1.0, float(np.dot(a, b) / (na * nb))))
            return math.sqrt(max(0.0, 2.0 * (1.0 - cos)))
        # hamming
        return float(np.count_nonzero((a > 0) != (b > 0)))

    def get_n_items(self) -> int:
        return self._n_items

    def get_n_trees(self) -> int:
        return self._n_trees

    def save(self, fn: str, prefault: bool = False) -> bool:
        if not self._built or self._index is None:
            raise Exception("Index must be built before saving")
        fd, tmp_path = tempfile.mkstemp(prefix="hl_annoy_", suffix=".idx")
        os.close(fd)
        try:
            self._index.save(tmp_path)
            with open(tmp_path, "rb") as fh:
                payload = fh.read()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        meta = {
            "f": self.f,
            "metric": self._metric_name,
            "n_items": self._n_items,
            "n_trees": self._n_trees,
            "seed": self._seed,
        }
        header = json.dumps(meta).encode("utf-8")
        with open(fn, "wb") as out:
            out.write(_MAGIC)
            out.write(struct.pack("<Q", len(header)))
            out.write(header)
            out.write(payload)
        return True

    def load(self, fn: str, prefault: bool = False) -> bool:
        with open(fn, "rb") as fh:
            magic = fh.read(len(_MAGIC))
            if magic != _MAGIC:
                raise IOError(f"{fn!r} is not an hnsw_lite annoy-compat index file")
            (hlen,) = struct.unpack("<Q", fh.read(8))
            meta = json.loads(fh.read(hlen).decode("utf-8"))
            if int(meta["f"]) != self.f or meta["metric"] != self._metric_name:
                raise IOError(
                    f"Index mismatch: file has (f={meta['f']}, metric={meta['metric']!r}), "
                    f"expected (f={self.f}, metric={self._metric_name!r})"
                )
            payload = fh.read()

        fd, tmp_path = tempfile.mkstemp(prefix="hl_annoy_", suffix=".idx")
        os.close(fd)
        try:
            with open(tmp_path, "wb") as tf:
                tf.write(payload)
            self._index = HnswIndex.load(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        self._n_items = int(meta["n_items"])
        self._n_trees = int(meta["n_trees"])
        self._seed = int(meta["seed"])
        self._pending.clear()
        self._built = True
        return True

    def unload(self) -> bool:
        self._index = None
        self._pending.clear()
        self._built = False
        self._n_items = 0
        self._n_trees = 0
        return True
