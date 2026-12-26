"""What the modules compatible with other libraries share: checked ids, files that are
replaced whole, and an index inside another file."""
from __future__ import annotations

import functools
import json
import os
import shutil
import struct
import tempfile
import uuid
from typing import Any, Callable, Container, Iterable

import numpy as np

_ID_LIMIT = 1 << 64


def locked(method: Callable) -> Callable:
    """Methods that change an object, one at a time (searches need no lock)."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return run


def free_ids(start: int, taken: Container[int], n: int) -> list:
    """`n` ids not taken, from `start` on (from 0 again after the last there is)."""
    out: list = []
    i = start if start < _ID_LIMIT else 0
    while len(out) < n:
        if i not in taken:
            out.append(i)
        i += 1
        if i == _ID_LIMIT:
            i = 0
    return out


def finite_rows(vectors: Any, dim: int) -> np.ndarray:
    """Vectors as a float32 array (n, dim). Everything is checked before the first is stored."""
    a = np.asarray(vectors, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != dim:
        raise ValueError(f"expected vectors of shape (n, {dim}), got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("vectors must not contain NaN or infinity")
    return np.ascontiguousarray(a)


def put_rows(index: Any, live: set, ids: Iterable[int], rows: np.ndarray, threads: int = 0) -> None:
    """Stores checked rows: new ids are added together, stored ones replaced. Of an id given
    twice the last row counts."""
    last = {i: row for row, i in enumerate(ids)}
    new = [i for i in last if i not in live]
    old = [i for i in last if i in live]
    if new:
        index.add(np.array(new, dtype=np.uint64), np.ascontiguousarray(rows[[last[i] for i in new]]), threads=max(0, int(threads)))
        live.update(new)
    for i in old:
        index.update(i, rows[last[i]])


# ---------------------------------------------------------------- files

def replace_file(path: Any, parts: Iterable[bytes]) -> None:
    """Writes a file beside `path` and puts it there once it is complete and on the disk: a
    full disk or a killed process leaves the file that was there."""
    path = os.path.realpath(os.fspath(path))
    if os.path.exists(path) and not os.path.isfile(path):  # a pipe or device: nothing to keep
        with open(path, "wb") as f:
            f.writelines(parts)
        return
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "wb") as f:
            for part in parts:
                f.write(part)
            f.flush()
            os.fsync(f.fileno())
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def index_bytes(index: Any, method: str = "save") -> bytes:
    with tempfile.TemporaryDirectory(prefix="hnsw_lite_") as folder:
        inner = os.path.join(folder, "index")
        getattr(index, method)(inner)
        with open(inner, "rb") as f:
            return f.read()


def index_from(kind: Any, data: bytes) -> Any:
    with tempfile.TemporaryDirectory(prefix="hnsw_lite_") as folder:
        inner = os.path.join(folder, "index")
        with open(inner, "wb") as f:
            f.write(data)
        return kind.load(inner)


def pack(magic: bytes, meta: dict, *payloads: bytes) -> list:
    """The parts of a module's file: its mark, what the module keeps, the index."""
    header = json.dumps(meta).encode("utf-8")
    return [magic, struct.pack("<Q", len(header)), header, *payloads]


def unpack(magic: bytes, data: bytes) -> tuple:
    """(meta, the rest) of a file beginning with `magic` (which the caller has checked)."""
    start = len(magic) + 8
    (size,) = struct.unpack("<Q", data[len(magic):start])
    if size > len(data) - start:
        raise ValueError("cut short")
    return json.loads(data[start:start + size].decode("utf-8")), data[start + size:]


class damaged:
    """with damaged(what, error): whatever goes wrong in reading a file becomes one clear `error`."""

    def __init__(self, what: str, error: type = RuntimeError):
        self.what, self.error = what, error

    def __enter__(self) -> None:
        pass

    def __exit__(self, kind, value, trace) -> bool:
        if kind is not None and issubclass(kind, Exception) and not issubclass(kind, MemoryError):
            raise self.error(f"{self.what} is damaged or cut short ({value})") from value
        return False


def distance(metric: str, a: Any, b: Any) -> float:
    """Between two vectors, as Voyager and USearch report it."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if metric == "l2":
        return float(((a - b) ** 2).sum())
    if metric == "l1":
        return float(np.abs(a - b).sum())
    if metric == "hamming":
        return float(((a > 0) != (b > 0)).sum())
    if metric == "ip":
        return float(1.0 - a @ b)
    norms = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(1.0 - a @ b / norms) if norms else 1.0
