"""What the Chroma and Qdrant compatible modules keep their documents in: vectors in an
HnswIndex, and each document's key, payload and text beside it.

A change is applied whole or not at all, in memory and on disk. On disk a store is a
directory of its own, named by the store and never by the caller; every save writes a new
index file and then replaces ``state.json``, which names it, so that a process stopped at any
moment leaves the state before or after the change, never a mixture.

Payloads may hold any JSON. For filtering, every value goes to a field of the index named
after its kind ("n:" a number, "s:" a string, "b:" a bool; "N:", "S:", "B:" the elements of a
list; "i:" an integer where it must be told from a float, "x:" one a double cannot hold), so
one key may hold different types in different documents, as both libraries allow.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional

import numpy as np

from . import Filter, HnswIndex, HnswParams, Metric, OriginalsKind, Strategy

STATE = "state.json"
_ROW = "#"  # the field holding a document's row, to filter by documents chosen here
_EXACT_INT = 1 << 53


def plain(value: Any, where: str = "payload") -> Any:
    """`value` as plain JSON types, copied; TypeError for what JSON cannot hold."""
    if value is None or isinstance(value, (bool, str)):
        return value if not isinstance(value, str) else str(value)
    if isinstance(value, np.generic):
        return plain(value.item(), where)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, np.ndarray):
        return plain(value.tolist(), where)
    if isinstance(value, Mapping):
        return {str(k): plain(v, f"{where}[{k!r}]") for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v, where) for v in value]
    raise TypeError(f"{where}: {type(value).__name__} is not supported")


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _fits(v) -> bool:
    return isinstance(v, float) or -_EXACT_INT <= v <= _EXACT_INT


def flatten(payload: Mapping[str, Any], nested: bool) -> dict:
    """{path: value or list of values}. With `nested`, a dict's members are at "a.b" and
    those of a list of dicts at "a[].b", as Qdrant writes them."""
    out: dict = {}

    def put(path: str, v: Any, many: bool) -> None:
        if v is None:
            return
        if isinstance(v, Mapping):
            if nested:
                for k, x in v.items():
                    k = f'"{k}"' if any(c in k for c in '.["') else k
                    put(f"{path}.{k}" if path else k, x, many)
        elif isinstance(v, list):
            for x in v:
                put(path + "[]" if isinstance(x, (Mapping, list)) else path, x, True)
        elif many:
            if not isinstance(out.get(path), list):
                out[path] = []
            out[path].append(v)
        else:
            out[path] = v

    if nested:
        put("", payload, False)
    else:
        for k, v in payload.items():
            put(k, v, False)
    return out


def _fields(flat: Mapping[str, Any], integers: bool) -> dict:
    """The index's fields for a flattened payload; `integers`: with an "i:" for each."""
    out: dict = {}
    for path, v in flat.items():
        if isinstance(v, list):
            for prefix, tags in (("S:", [x for x in v if isinstance(x, str)]),
                                 ("B:", [repr(x) for x in v if isinstance(x, bool)]),
                                 ("N:", [repr(x) for x in v if is_number(x)])):
                if tags:
                    out[prefix + path] = tags
        elif isinstance(v, bool):
            out["b:" + path] = v
        elif isinstance(v, str):
            out["s:" + path] = v
        else:
            if _fits(v):
                out["n:" + path] = float(v)
            else:
                out["x:" + path] = True
            if isinstance(v, int) and (integers or not _fits(v)):
                out["i:" + path] = str(v)
    return out


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_directory(path: Path) -> None:
    if os.name == "nt":  # (directories cannot be opened there)
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


NOTHING = ~Filter.all()


class DocStore:
    """Documents by key (a string). `settings` belongs to the module using the store: a dict
    saved with it. Its "kind" tells the modules' directories apart. `nested`: payloads are
    filtered as Qdrant does, by paths into them and with 1 and 1.0 different."""

    def __init__(self, settings: dict, metric: Metric, dim: Optional[int] = None, *, M: int = 16, ef_construction: int = 200,
                 nested: bool = False, directory: Optional[Path] = None):
        self.settings = settings
        self.metric = metric
        self.dim = dim
        self.nested = nested
        self.directory = directory
        self._build = {"M": int(M), "ef_construction": int(ef_construction)}
        self.index: Optional[HnswIndex] = None
        self.rows: dict[str, int] = {}
        self.keys: dict[int, str] = {}
        self.records: dict[str, dict] = {}  # {"payload": dict or None, "text": str or None}
        self.fields: set[str] = set()
        self._next = 0
        self._indexed: set[str] = set()
        self._lock = threading.RLock()
        if dim is not None:
            self.index = self._make(dim)
        if directory is not None:
            directory.mkdir(parents=True)
            try:
                self.save()
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise

    def _make(self, dim: int) -> HnswIndex:
        params = HnswParams()
        params.M = self._build["M"]
        params.ef_construction = self._build["ef_construction"]
        if self.metric == Metric.COSINE:
            params.quantization.originals = OriginalsKind.EXACT
        return HnswIndex(int(dim), self.metric, params)

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, key: str) -> bool:
        return key in self.rows

    # ------------------------------------------------------------ changes

    def apply(self, changes: Mapping[str, tuple]) -> None:
        """Adds or changes documents: {key: (vector or None, payload, text)}. A new document
        needs a vector; None keeps a stored one's. If anything is wrong, nothing changes."""
        with self._lock:
            self._apply(changes)

    def _apply(self, changes: Mapping[str, tuple]) -> None:
        if not changes:
            return
        dim, vectors, records, fields = self.dim, {}, {}, {}
        for key, (vector, payload, text) in changes.items():
            if vector is not None:
                v = np.asarray(vector, dtype=np.float32)
                if v.ndim != 1 or v.shape[0] == 0:
                    raise ValueError(f"expected a vector of numbers for {key!r}, got shape {v.shape}")
                if dim is None:
                    dim = v.shape[0]
                if v.shape[0] != dim:
                    raise ValueError(f"expected vectors of dimension {dim}, got {v.shape[0]}")
                if not np.isfinite(v).all():
                    raise ValueError("vectors must not contain NaN or infinity")
                vectors[key] = v
            elif key not in self.rows:
                raise ValueError(f"a new document needs a vector: {key!r}")
            payload = plain(payload)
            records[key] = {"payload": payload, "text": text}
            fields[key] = _fields(flatten(payload or {}, self.nested), self.nested)
        json.dumps(records)  # (whatever cannot be saved is refused now)

        new = [k for k in changes if k not in self.rows]
        index = self.index if self.index is not None else self._make(dim)
        rows = {k: self._next + i for i, k in enumerate(new)}
        if new:
            index.add(np.fromiter(rows.values(), dtype=np.uint64, count=len(new)), np.stack([vectors[k] for k in new]),
                      [{**fields[k], _ROW: rows[k]} for k in new])  # all or nothing
        undo = []
        try:
            for key in changes:
                if key in rows:
                    continue
                row = self.rows[key]
                undo.append((row, index.get_vector(row) if key in vectors else None, index.get_metadata(row)))
                if key in vectors:
                    index.update(row, vectors[key])
                self._replace(index, row, fields[key])
        except BaseException:
            for row, vector, metadata in undo:
                if vector is not None:
                    index.update(row, vector)
                self._replace(index, row, metadata)
            for row in rows.values():
                index.remove(row)
            raise

        self.index, self.dim = index, dim
        self._next += len(new)
        self.rows.update(rows)
        self.keys.update({row: k for k, row in rows.items()})
        self.records.update(records)
        for f in fields.values():
            self.fields.update(f)
        for name in sorted(self.fields - self._indexed):
            if name[0] != "n":  # numbers cannot be indexed
                index.create_payload_index(name)
            self._indexed.add(name)
        self._save_or_undo()

    @staticmethod
    def _replace(index: HnswIndex, row: int, fields: Mapping[str, Any]) -> None:
        """set_metadata() merges; what is no longer there has to be cleared."""
        gone = {k: None for k in index.get_metadata(row) if k != _ROW and k not in fields}
        index.set_metadata(row, {**gone, **fields})

    def remove(self, keys: Iterable[str]) -> int:
        with self._lock:
            there = [k for k in dict.fromkeys(keys) if k in self.rows]
            for key in there:
                row = self.rows.pop(key)
                self.keys.pop(row)
                self.records.pop(key)
                self.index.remove(row)
            if there:
                self._save_or_undo()
            return len(there)

    # ------------------------------------------------------------ filters

    def equals(self, path: str, value: Any, lists: bool) -> Filter:
        """The value at `path` is `value`; with `lists`, or a list there holds it."""
        if isinstance(value, bool):
            scalar, tag, want = "b:", "B:", value
        elif isinstance(value, str):
            scalar, tag, want = "s:", "S:", value
        elif is_number(value) and not (isinstance(value, float) and math.isnan(value)):
            scalar, tag = "i:" if isinstance(value, int) and (self.nested or not _fits(value)) else "n:", "N:"
            want = str(value) if scalar == "i:" else float(value)
        else:
            raise TypeError(f"filter on {path!r}: cannot compare with {type(value).__name__}")
        out = Filter.eq(scalar + path, want) if scalar + path in self.fields else NOTHING
        if lists and tag + path in self.fields:
            has = self.has(path, value)
            out = has if out is NOTHING else out | has
        return out

    def has(self, path: str, value: Any) -> Filter:
        """The list at `path` holds `value`."""
        tag = "B:" if isinstance(value, bool) else "S:" if isinstance(value, str) else "N:"
        if tag + path not in self.fields:
            return NOTHING
        return Filter.has_tag(tag + path, value if tag == "S:" else repr(value))

    def one_of(self, path: str, values: Iterable[Any], lists: bool) -> Filter:
        values = list(values)
        texts = [v for v in values if isinstance(v, str)]
        parts = [self.equals(path, v, lists) for v in values if not isinstance(v, str)]
        if texts and "s:" + path in self.fields:
            parts.append(Filter.in_("s:" + path, texts))
        if texts and lists and "S:" + path in self.fields:
            parts.append(Filter.has_any_tag("S:" + path, texts))
        return any_of(parts)

    def between(self, path: str, lists: bool, gt=None, gte=None, lt=None, lte=None) -> Filter:
        """A number at `path` (with `lists`, or one in a list there) within the bounds."""
        name, parts = "n:" + path, []
        for bound, make in ((gt, Filter.gt), (gte, Filter.ge), (lt, Filter.lt), (lte, Filter.le)):
            if bound is None:
                continue
            if not is_number(bound):
                raise TypeError(f"filter on {path!r}: expected a number, got {type(bound).__name__}")
            parts.append(make(name, float(bound)))
        if not parts:
            raise ValueError(f"filter on {path!r}: a range needs a bound")
        out = [all_of(parts)] if name in self.fields else []
        if "x:" + path in self.fields or (lists and "N:" + path in self.fields):  # not for the index: looked up here
            def inside(v) -> bool:
                return is_number(v) and (gt is None or v > gt) and (gte is None or v >= gte) and (lt is None or v < lt) and (lte is None or v <= lte)

            hits = []
            for key, record in list(self.records.items()):
                v = flatten(record["payload"] or {}, self.nested).get(path)
                if (any(map(inside, v)) if lists else False) if isinstance(v, list) else inside(v):
                    hits.append(key)
            out.append(self.among(hits))
        return any_of(out)

    def among(self, keys: Iterable[str]) -> Filter:
        rows = [self.rows[k] for k in keys if k in self.rows]
        return Filter.in_(_ROW, rows) if rows else NOTHING

    # ------------------------------------------------------------ reading

    def search(self, vector, k: int, ef: int, filter: Optional[Filter] = None, exact: bool = False) -> list:
        """[(key, distance)], closest first."""
        if not self.rows or k <= 0:
            return []
        rows, distances = self.index.search(vector, k=min(int(k), len(self.rows)), ef=int(ef), filter=filter,
                                            strategy=Strategy.EXACT if exact else Strategy.AUTO)
        found = ((self.keys.get(int(r)), float(d)) for r, d in zip(rows, distances))
        return [(key, d) for key, d in found if key is not None]

    def where(self, filter: Optional[Filter]) -> list:
        """Every key matching, in the order the documents were added."""
        if filter is None or not self.rows:
            return list(self.rows)
        hits = self.search(np.zeros(self.dim, dtype=np.float32), len(self.rows), 1, filter, exact=True)
        return sorted((k for k, _ in hits), key=self.rows.__getitem__)

    def vector(self, key: str) -> list:
        return np.asarray(self.index.get_vector(self.rows[key]), dtype=np.float32).tolist()

    # ------------------------------------------------------------ files

    def _save_or_undo(self) -> None:
        """If the change cannot be written (a full disk), it is not kept in memory either."""
        try:
            self.save()
        except BaseException:
            before = DocStore.load(self.directory)
            for name in ("settings", "index", "dim", "rows", "keys", "records", "fields", "_indexed", "_next"):
                setattr(self, name, getattr(before, name))
            raise

    def save(self) -> None:
        if self.directory is None:
            return
        with self._lock:
            name = None
            if self.index is not None:
                name = f"index-{uuid.uuid4().hex}.hnsw"
                try:
                    self.index.save(str(self.directory / name))
                    _sync(self.directory / name)
                except BaseException:
                    (self.directory / name).unlink(missing_ok=True)
                    raise
            state = {"version": 1, "index": name, "dim": self.dim, "metric": self.metric.name, "build": self._build, "nested": self.nested,
                     "next": self._next, "settings": self.settings, "fields": sorted(self.fields), "indexed": sorted(self._indexed),
                     "documents": [[k, row, self.records[k]] for k, row in self.rows.items()]}
            tmp = self.directory / (STATE + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.directory / STATE)
            _sync_directory(self.directory)
            for old in self.directory.glob("index-*.hnsw"):
                if old.name != name:
                    try:
                        old.unlink()
                    except OSError:  # in use (Windows): the next save removes it
                        pass

    @classmethod
    def load(cls, directory: Path) -> "DocStore":
        for attempt in range(5):
            state = json.loads((directory / STATE).read_text(encoding="utf-8"))
            try:
                index = HnswIndex.load(str(directory / state["index"])) if state["index"] else None
                break
            except Exception:  # replaced by another process between the two reads?
                if attempt == 4 or (directory / state["index"]).exists():
                    raise
        if state.get("version") != 1:
            raise ValueError(f"{directory}: written by a newer version of hnsw-lite")
        self = cls(state["settings"], getattr(Metric, state["metric"]), nested=state["nested"], **state["build"])
        self.directory, self.index, self.dim, self._next = directory, index, state["dim"], int(state["next"])
        for key, row, record in state["documents"]:
            self.rows[key] = int(row)
            self.keys[int(row)] = key
            self.records[key] = record
        self.fields, self._indexed = set(state["fields"]), set(state["indexed"])
        return self

    def destroy(self) -> None:
        """Deletes the store's own directory: the state first, so that being stopped halfway
        cannot leave something that opens."""
        if self.directory is not None and (self.directory / STATE).is_file():
            (self.directory / STATE).unlink()
            shutil.rmtree(self.directory)


def all_of(parts: list) -> Filter:
    out = parts[0]
    for p in parts[1:]:
        out = out & p
    return out


def any_of(parts: Iterable[Filter]) -> Filter:
    parts = [p for p in parts if p is not NOTHING]
    if not parts:
        return NOTHING
    out = parts[0]
    for p in parts[1:]:
        out = out | p
    return out


def stores(root: Path, kind: str) -> Iterator[DocStore]:
    """The stores of one kind in a data directory."""
    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.is_symlink() and (child / STATE).is_file():
            try:
                mine = json.loads((child / STATE).read_text(encoding="utf-8"))["settings"]["kind"] == kind
            except (ValueError, KeyError, TypeError):
                raise ValueError(f"{child / STATE} is damaged, or not hnsw-lite's") from None
            if mine:
                yield DocStore.load(child)


def new_directory(root: Optional[Path]) -> Optional[Path]:
    return None if root is None else root / uuid.uuid4().hex
