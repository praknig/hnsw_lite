"""Voyager's Python API on top of hnsw_lite.

``from hnsw_lite_lib import voyager`` in place of ``import voyager``. Files have a format of
their own: Voyager's cannot be loaded, nor these by Voyager.

Distance & dtype conventions match Voyager 2.2:
* ``Space.Euclidean``: squared L2 distance.
* ``Space.Cosine``: ``1 - cos``.
* ``Space.InnerProduct``: ``1 - dot``.
* ``query()`` returns ``(neighbors, distances)`` with ``uint64`` IDs and ``float32``
  distances, 1-D for a single 1-D query and 2-D for a 2-D query batch.
"""

from __future__ import annotations

import enum
import json
import os
import struct
import tempfile
from typing import Optional

import numpy as np

from . import Codec, HnswIndex, HnswParams, Metric

__all__ = ["Space", "StorageDataType", "Index"]

_MAGIC = b"VOYAGER-COMPAT-1"


class Space(enum.IntEnum):
    Euclidean = 0
    InnerProduct = 1
    Cosine = 2


class StorageDataType(enum.IntEnum):
    Float32 = 0
    Float8 = 1
    E4M3 = 2


_SPACE_TO_METRIC = {
    Space.Euclidean: Metric.L2,
    Space.InnerProduct: Metric.INNER_PRODUCT,
    Space.Cosine: Metric.COSINE,
}


def _to_voyager_dist(space: Space, dists: np.ndarray) -> np.ndarray:
    d = np.asarray(dists, dtype=np.float32)
    return (d + np.float32(1.0)).astype(np.float32) if space == Space.InnerProduct else d


class Index:
    def __init__(
        self,
        space: Space,
        num_dimensions: int,
        M: int = 12,
        ef_construction: int = 200,
        random_seed: int = 1,
        max_elements: int = 1,
        storage_data_type: StorageDataType = StorageDataType.Float32,
    ):
        self.space = Space(space)
        if int(num_dimensions) <= 0:
            raise ValueError("num_dimensions must be positive")
        self.num_dimensions: int = int(num_dimensions)
        self.M: int = int(M)
        self.ef_construction: int = int(ef_construction)
        self.ef: int = 10
        self.max_elements: int = max(1, int(max_elements))
        self.storage_data_type = StorageDataType(storage_data_type)
        self._seed: int = int(random_seed)

        params = HnswParams()
        params.M = self.M
        params.ef_construction = self.ef_construction
        params.seed = self._seed
        if self.storage_data_type in (StorageDataType.Float8, StorageDataType.E4M3):
            params.quantization.codec = Codec.SQ8
            params.quantization.train_after = 1024
            params.quantization.rerank = True

        self._index = HnswIndex(self.num_dimensions, _SPACE_TO_METRIC[self.space], params)
        self._live: set[int] = set()
        self._deleted: dict[int, np.ndarray] = {}
        self._next_id: int = 0

    def __len__(self) -> int:
        return len(self._live)

    @property
    def num_elements(self) -> int:
        return len(self._live)

    @property
    def ids(self) -> set[int]:
        return set(self._live)

    def __contains__(self, item_id: int) -> bool:
        return int(item_id) in self._live

    def __getitem__(self, item_id: int) -> np.ndarray:
        return self.get_vector(item_id)

    def resize(self, new_size: int) -> None:
        self.max_elements = max(int(new_size), len(self._live))

    def add_item(self, vector, id: Optional[int] = None) -> int:
        vec = np.asarray(vector, dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != self.num_dimensions:
            raise ValueError(f"Expected 1-D vector of length {self.num_dimensions}, got {vec.shape}")
        if id is None:
            while self._next_id in self._live or self._next_id in self._deleted:
                self._next_id += 1
            item_id = self._next_id
            self._next_id += 1
        else:
            item_id = int(id)
            if item_id < 0:
                raise ValueError("Item ID must be non-negative")
            self._next_id = max(self._next_id, item_id + 1)

        if item_id in self._live:
            self._index.update(item_id, vec)
        else:
            self._index.add(item_id, vec)
            self._deleted.pop(item_id, None)
            self._live.add(item_id)
        self.max_elements = max(self.max_elements, len(self._live))
        return item_id

    def add_items(self, vectors, ids=None, num_threads: int = -1) -> list[int]:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.num_dimensions:
            raise ValueError(f"Expected 2-D array of shape (n, {self.num_dimensions}), got {arr.shape}")
        n = arr.shape[0]
        if n == 0:
            return []
        if ids is None:
            assigned = []
            for _ in range(n):
                while self._next_id in self._live or self._next_id in self._deleted:
                    self._next_id += 1
                assigned.append(self._next_id)
                self._next_id += 1
            id_arr = np.asarray(assigned, dtype=np.uint64)
        else:
            id_arr = np.asarray(ids, dtype=np.uint64).ravel()
            if id_arr.shape[0] != n:
                raise ValueError("Number of IDs must match number of vectors")
            self._next_id = max(self._next_id, int(id_arr.max()) + 1)

        threads = 0 if int(num_threads) <= 0 else int(num_threads)
        # Separate brand-new IDs (fast parallel batch add) from updates.
        fresh_mask = np.array([int(i) not in self._live for i in id_arr], dtype=bool)
        if np.all(fresh_mask):
            self._index.add(id_arr, np.ascontiguousarray(arr), threads=threads)
            for i in id_arr:
                self._deleted.pop(int(i), None)
            self._live.update(int(i) for i in id_arr)
        else:
            if not np.isfinite(arr).all():  # checked for all of them before the first is stored
                raise ValueError("vectors must not contain NaN or infinity")
            for row, i in enumerate(id_arr):
                self.add_item(arr[row], id=int(i))
        self.max_elements = max(self.max_elements, len(self._live))
        return [int(i) for i in id_arr]

    def get_vector(self, id: int) -> np.ndarray:
        item_id = int(id)
        if item_id not in self._live:
            raise KeyError(f"ID {item_id} not in index")
        return np.asarray(self._index.get_vector(item_id), dtype=np.float32)

    def get_vectors(self, ids) -> np.ndarray:
        id_list = [int(i) for i in ids]
        if not id_list:
            return np.empty((0, self.num_dimensions), dtype=np.float32)
        return np.stack([self.get_vector(i) for i in id_list], axis=0)

    def mark_deleted(self, id: int) -> None:
        item_id = int(id)
        if item_id not in self._live:
            raise KeyError(f"ID {item_id} not in index")
        vec = np.asarray(self._index.get_vector(item_id), dtype=np.float32)
        self._index.remove(item_id)
        self._live.remove(item_id)
        self._deleted[item_id] = vec

    def unmark_deleted(self, id: int) -> None:
        item_id = int(id)
        if item_id not in self._deleted:
            raise KeyError(f"ID {item_id} is not deleted")
        vec = self._deleted.pop(item_id)
        self._index.add(item_id, vec)
        self._live.add(item_id)

    def query(
        self,
        vectors,
        k: int = 1,
        num_threads: int = -1,
        query_ef: int = -1,
    ) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(vectors, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.num_dimensions:
            raise ValueError(f"Expected query vectors of dimension {self.num_dimensions}, got {arr.shape}")
        k_req = int(k)
        if k_req > len(self._live):
            raise RuntimeError(f"Requested k={k_req} exceeds live elements ({len(self._live)})")
        ef = int(query_ef) if int(query_ef) > 0 else max(int(self.ef), k_req)
        threads = 0 if int(num_threads) <= 0 else int(num_threads)
        if single:
            ids, dists = self._index.search(np.ascontiguousarray(arr[0]), k=k_req, ef=ef)
            return np.asarray(ids, dtype=np.uint64), _to_voyager_dist(self.space, dists)
        ids, dists = self._index.search_batch(np.ascontiguousarray(arr), k=k_req, ef=ef, threads=threads)
        return np.asarray(ids, dtype=np.uint64), _to_voyager_dist(self.space, dists)

    def as_bytes(self) -> bytes:
        fd, tmp_path = tempfile.mkstemp(prefix="hl_voyager_", suffix=".idx")
        os.close(fd)
        try:
            self._index.save(tmp_path)
            with open(tmp_path, "rb") as fh:
                payload = fh.read()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        meta = {
            "space": int(self.space),
            "num_dimensions": self.num_dimensions,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef": self.ef,
            "max_elements": self.max_elements,
            "storage_data_type": int(self.storage_data_type),
            "seed": self._seed,
            "next_id": self._next_id,
            "live": sorted(self._live),
            "deleted": {str(k): v.tolist() for k, v in self._deleted.items()},
        }
        header = json.dumps(meta).encode("utf-8")
        return _MAGIC + struct.pack("<Q", len(header)) + header + payload

    def save(self, output_path: str) -> None:
        with open(output_path, "wb") as out:
            out.write(self.as_bytes())

    @classmethod
    def load(cls, filename_or_filelike) -> "Index":
        if hasattr(filename_or_filelike, "read"):
            raw = filename_or_filelike.read()
        else:
            with open(filename_or_filelike, "rb") as fh:
                raw = fh.read()
        if not raw.startswith(_MAGIC):
            raise RuntimeError("Input is not an hnsw_lite voyager-compat index")
        off = len(_MAGIC)
        (hlen,) = struct.unpack("<Q", raw[off : off + 8])
        off += 8
        meta = json.loads(raw[off : off + hlen].decode("utf-8"))
        payload = raw[off + hlen :]

        inst = cls(
            space=Space(meta["space"]),
            num_dimensions=meta["num_dimensions"],
            M=meta["M"],
            ef_construction=meta["ef_construction"],
            random_seed=meta["seed"],
            max_elements=meta["max_elements"],
            storage_data_type=StorageDataType(meta["storage_data_type"]),
        )
        inst.ef = int(meta["ef"])
        inst._next_id = int(meta["next_id"])
        inst._live = set(int(x) for x in meta["live"])
        inst._deleted = {int(k): np.asarray(v, dtype=np.float32) for k, v in meta["deleted"].items()}

        fd, tmp_path = tempfile.mkstemp(prefix="hl_voyager_", suffix=".idx")
        os.close(fd)
        try:
            with open(tmp_path, "wb") as tf:
                tf.write(payload)
            inst._index = HnswIndex.load(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        return inst
