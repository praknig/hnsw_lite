"""Voyager's Python API on top of hnsw_lite.

``from hnsw_lite_lib import voyager`` in place of ``import voyager``. Files have a format of
their own: Voyager's cannot be loaded, nor these by Voyager.

Distance & dtype conventions match Voyager 2.2:
* ``Space.Euclidean``: squared L2 distance.
* ``Space.Cosine``: ``1 - cos``.
* ``Space.InnerProduct``: ``1 - dot``.
* ``query()`` returns ``(neighbors, distances)`` with ``uint64`` IDs and ``float32``
  distances, 1-D for a single 1-D query and 2-D for a 2-D query batch.
* ``len()``, ``ids`` and ``in`` count items marked deleted; ``query()`` does not find them.

What differs: ids must be integers from 0 to 2^64 - 1 (a negative one is refused, never wrapped
around), and vectors and queries with NaN or infinity are refused.
"""

from __future__ import annotations

import enum
import os
import threading
from typing import Optional

import numpy as np

from . import Codec, HnswIndex, HnswParams, Metric, _id, _ids
from ._compat import damaged, distance, finite_rows, free_ids, index_bytes, index_from, locked, pack, put_rows, replace_file, unpack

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
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._live) + len(self._deleted)

    @property
    def num_elements(self) -> int:
        return len(self)

    @property
    def ids(self) -> set[int]:
        return self._live | set(self._deleted)

    def __contains__(self, item_id: int) -> bool:
        return int(item_id) in self._live or int(item_id) in self._deleted

    def __getitem__(self, item_id: int) -> np.ndarray:
        return self.get_vector(item_id)

    def resize(self, new_size: int) -> None:
        if int(new_size) < len(self):
            raise RuntimeError(f"Cannot resize to {int(new_size)} elements, as this index already contains {len(self)} elements.")
        self.max_elements = int(new_size)

    def add_item(self, vector, id: Optional[int] = None) -> int:
        vec = np.asarray(vector, dtype=np.float32)
        if vec.ndim != 1:
            raise ValueError(f"Expected 1-D vector of length {self.num_dimensions}, got {vec.shape}")
        return self.add_items(vec[None], None if id is None else [_id(id)])[0]

    @locked
    def add_items(self, vectors, ids=None, num_threads: int = -1) -> list[int]:
        """Adds vectors, all or (if one is wrong) none. A stored id is replaced, and no longer
        deleted; of an id given twice the last vector counts. Without `ids` they get free ones."""
        arr = finite_rows(vectors, self.num_dimensions)
        if ids is None:
            chosen = free_ids(self._next_id, self, len(arr))
        else:
            chosen = _ids(ids).tolist()
            if len(chosen) != len(arr):
                raise ValueError("Number of IDs must match number of vectors")
        if not chosen:
            return []
        put_rows(self._index, self._live, chosen, arr, num_threads)
        for i in chosen:
            self._deleted.pop(i, None)
        if ids is None:  # (as in Voyager, ids given do not move the numbering; free_ids() skips them)
            self._next_id = chosen[-1] + 1
        self.max_elements = max(self.max_elements, len(self))
        return chosen

    def get_distance(self, a, b) -> float:
        a, b = finite_rows([a, b], self.num_dimensions)
        return distance({Space.Euclidean: "l2", Space.InnerProduct: "ip", Space.Cosine: "cos"}[self.space], a, b)

    def get_vector(self, id: int) -> np.ndarray:
        item_id = int(id)
        if item_id not in self._live:
            raise KeyError(f"ID {item_id} not in index")
        vector = np.asarray(self._index.get_vector(item_id), dtype=np.float32)
        if self.space == Space.Cosine:  # as Voyager keeps them
            norm = float(np.linalg.norm(vector))
            return vector / np.float32(norm) if norm else vector
        return vector

    def get_vectors(self, ids) -> np.ndarray:
        id_list = [int(i) for i in ids]
        if not id_list:
            return np.empty((0, self.num_dimensions), dtype=np.float32)
        return np.stack([self.get_vector(i) for i in id_list], axis=0)

    @locked
    def mark_deleted(self, id: int) -> None:
        item_id = int(id)
        if item_id not in self._live:
            raise KeyError(f"ID {item_id} not in index")
        vec = np.asarray(self._index.get_vector(item_id), dtype=np.float32)
        self._index.remove(item_id)
        self._live.remove(item_id)
        self._deleted[item_id] = vec

    @locked
    def unmark_deleted(self, id: int) -> None:
        item_id = int(id)
        if item_id not in self._deleted:
            raise KeyError(f"ID {item_id} is not deleted")
        self._index.add(item_id, self._deleted[item_id])
        self._live.add(item_id)
        del self._deleted[item_id]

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

    @locked
    def _parts(self) -> list:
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
        return pack(_MAGIC, meta, index_bytes(self._index))

    def as_bytes(self) -> bytes:
        return b"".join(self._parts())

    def save(self, output_path) -> None:
        """To a path (whose old file stays until the new one is complete) or an open file."""
        if hasattr(output_path, "write"):
            for part in self._parts():
                output_path.write(part)
        else:
            replace_file(output_path, self._parts())

    @classmethod
    def load(cls, filename_or_filelike) -> "Index":
        if hasattr(filename_or_filelike, "read"):
            raw = filename_or_filelike.read()
        else:
            with open(os.fspath(filename_or_filelike), "rb") as fh:
                raw = fh.read()
        if not raw.startswith(_MAGIC):
            raise RuntimeError("Input is not an hnsw_lite voyager-compat index")
        with damaged("The voyager-compat index"):
            meta, payload = unpack(_MAGIC, raw)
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
            inst._index = index_from(HnswIndex, payload)
        return inst
