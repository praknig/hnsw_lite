"""Qdrant's local Python client API on top of hnsw_lite.

``from hnsw_lite_lib.qdrant import QdrantClient, models`` in place of
``from qdrant_client import QdrantClient, models`` runs code that uses
``QdrantClient(":memory:")`` or ``QdrantClient(path=...)`` with one unnamed vector a point.
Qdrant's own local mode is written in Python and compares every vector; this one searches a graph.

Scores are Qdrant's: cosine similarity and dot product (higher is better), Euclidean and
Manhattan distance (lower is better).

What differs:

* There is no server: ``url=``, ``host=`` and an address raise ``NotImplementedError``. Data is
  never kept in memory unless ``":memory:"`` was asked for.
* A directory written by qdrant-client itself is refused, not opened.
* Named, sparse and multiple vectors, prefetch and fusion raise ``NotImplementedError``.
* Every change to a collection on disk writes the whole collection, so upsert in large
  batches. For steady small writes use ``hnsw_lite_lib.Collection``, which has a log.
* Several clients and processes may use a directory at once, as long as its file system has
  locks (a network drive may not). Each sees the others' changes. (qdrant-client allows one.)
* Any string may be a point's id. One that spells a UUID is that UUID, however it is written.
* Every payload field can be filtered by at any speed the index allows: ``create_payload_index()``
  has nothing left to do. The conditions that look documents up one by one are ``MatchText``,
  ``MatchExcept``, ``IsEmptyCondition``, ``IsNullCondition``, ``DatetimeRange``,
  ``ValuesCount`` and paths with a position in a list (``"a[0]"``).
"""

from __future__ import annotations

import copy
import dataclasses
import datetime as _dt
import enum
import functools
import math
import os
import re
import types
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence, Union

import numpy as np

from . import Filter as _HlFilter
from . import Metric
from ._docstore import Catalog, Deleted, DocStore, all_of, any_of, plain

_MODELS = (
    "Distance",
    "VectorParams",
    "PointStruct",
    "ScoredPoint",
    "Record",
    "QueryResponse",
    "CountResult",
    "CollectionDescription",
    "CollectionsResponse",
    "MatchValue",
    "MatchAny",
    "MatchText",
    "MatchExcept",
    "Range",
    "DatetimeRange",
    "ValuesCount",
    "FieldCondition",
    "HasIdCondition",
    "PayloadField",
    "IsEmptyCondition",
    "IsNullCondition",
    "Filter",
    "PointIdsList",
    "FilterSelector",
    "SearchParams",
    "Batch",
    "PointVectors",
    "QueryRequest",
    "CollectionStatus",
    "UpdateStatus",
    "UpdateResult",
    "CollectionParams",
    "CollectionConfig",
    "CollectionInfo",
    "PayloadSchemaType",
)
__all__ = [*_MODELS, "models", "QdrantClient"]


class Distance(str, enum.Enum):
    COSINE = "Cosine"
    EUCLID = "Euclid"
    DOT = "Dot"
    MANHATTAN = "Manhattan"


_DIST_TO_METRIC = {
    Distance.COSINE: Metric.COSINE,
    Distance.EUCLID: Metric.L2,
    Distance.DOT: Metric.INNER_PRODUCT,
    Distance.MANHATTAN: Metric.L1,
}


def _to_qdrant_score(distance: Distance, d: float) -> float:
    if distance == Distance.COSINE:
        return 1.0 - float(d)
    if distance == Distance.DOT:
        return -float(d)
    if distance == Distance.EUCLID:
        return math.sqrt(max(0.0, float(d)))
    return float(d)


def _passes_threshold(distance: Distance, score: float, threshold: float) -> bool:
    if distance in (Distance.COSINE, Distance.DOT):
        return score >= threshold
    return score <= threshold


@dataclasses.dataclass
class VectorParams:
    size: int
    distance: Distance = Distance.COSINE

    def __post_init__(self):
        self.size = int(self.size)
        if isinstance(self.distance, str):
            for member in Distance:
                if self.distance.lower() == member.value.lower() or self.distance.lower() == member.name.lower():
                    self.distance = member
                    break
            else:
                raise ValueError(f"Unknown Distance: {self.distance!r}")


@dataclasses.dataclass
class PointStruct:
    id: Union[int, str]
    vector: Sequence[float]
    payload: Optional[dict[str, Any]] = None


@dataclasses.dataclass
class ScoredPoint:
    id: Union[int, str]
    score: float
    payload: Optional[dict[str, Any]] = None
    vector: Optional[list[float]] = None
    version: int = 0


@dataclasses.dataclass
class Record:
    id: Union[int, str]
    payload: Optional[dict[str, Any]] = None
    vector: Optional[list[float]] = None


@dataclasses.dataclass
class QueryResponse:
    points: list[ScoredPoint]


@dataclasses.dataclass
class CountResult:
    count: int


@dataclasses.dataclass
class CollectionDescription:
    name: str


@dataclasses.dataclass
class CollectionsResponse:
    collections: list[CollectionDescription]


@dataclasses.dataclass
class MatchValue:
    value: Any


@dataclasses.dataclass
class MatchAny:
    any: Sequence[Any]


@dataclasses.dataclass
class Range:
    gt: Optional[float] = None
    gte: Optional[float] = None
    lt: Optional[float] = None
    lte: Optional[float] = None


@dataclasses.dataclass
class MatchText:
    """The words of `text` are all in the value, in any order and case."""
    text: str


class MatchExcept:
    """MatchExcept(**{"except": [...]}): a value that is none of these."""

    def __init__(self, except_: Optional[Sequence[Any]] = None, **kwargs: Any):
        values = kwargs.pop("except", except_)
        if kwargs or values is None:
            raise TypeError("MatchExcept takes `except`: a list")
        self.except_ = values


@dataclasses.dataclass
class DatetimeRange:
    """Dates and times as Python's or ISO 8601 text; without a time zone they are UTC."""
    gt: Any = None
    gte: Any = None
    lt: Any = None
    lte: Any = None


@dataclasses.dataclass
class ValuesCount:
    gt: Optional[int] = None
    gte: Optional[int] = None
    lt: Optional[int] = None
    lte: Optional[int] = None


@dataclasses.dataclass
class FieldCondition:
    key: str
    match: Optional[Union[MatchValue, MatchAny, MatchText, MatchExcept]] = None
    range: Optional[Union[Range, DatetimeRange]] = None
    values_count: Optional[ValuesCount] = None
    is_empty: Optional[bool] = None
    is_null: Optional[bool] = None


@dataclasses.dataclass
class HasIdCondition:
    has_id: Sequence[Union[int, str]]


@dataclasses.dataclass
class PayloadField:
    key: str


@dataclasses.dataclass
class IsEmptyCondition:
    """The field is missing, null or an empty list."""
    is_empty: PayloadField


@dataclasses.dataclass
class IsNullCondition:
    """The field is there and null (or a list with a null in it)."""
    is_null: PayloadField


@dataclasses.dataclass
class Filter:
    must: Optional[Sequence[Any]] = None
    should: Optional[Sequence[Any]] = None
    must_not: Optional[Sequence[Any]] = None


@dataclasses.dataclass
class PointIdsList:
    points: Sequence[Union[int, str]]


@dataclasses.dataclass
class FilterSelector:
    filter: Filter


@dataclasses.dataclass
class SearchParams:
    hnsw_ef: Optional[int] = None
    exact: bool = False


@dataclasses.dataclass
class Batch:
    ids: Sequence[Union[int, str]]
    vectors: Sequence[Sequence[float]]
    payloads: Optional[Sequence[Optional[dict[str, Any]]]] = None


@dataclasses.dataclass
class PointVectors:
    id: Union[int, str]
    vector: Sequence[float]


@dataclasses.dataclass
class QueryRequest:
    query: Any = None
    filter: Optional[Filter] = None
    limit: int = 10
    offset: Optional[int] = 0
    with_payload: Any = False
    with_vector: Any = False
    score_threshold: Optional[float] = None
    params: Optional[SearchParams] = None


class CollectionStatus(str, enum.Enum):
    GREEN = "green"


class UpdateStatus(str, enum.Enum):
    COMPLETED = "completed"


@dataclasses.dataclass
class UpdateResult:
    """Every change is complete, and on the disk, when its call returns."""
    status: UpdateStatus = UpdateStatus.COMPLETED
    operation_id: int = 0


@dataclasses.dataclass
class CollectionParams:
    vectors: VectorParams


@dataclasses.dataclass
class CollectionConfig:
    params: CollectionParams


@dataclasses.dataclass
class CollectionInfo:
    config: CollectionConfig
    points_count: int
    indexed_vectors_count: int
    status: CollectionStatus = CollectionStatus.GREEN
    optimizer_status: str = "ok"
    segments_count: int = 1
    payload_schema: dict[str, Any] = dataclasses.field(default_factory=dict)


class PayloadSchemaType(str, enum.Enum):
    KEYWORD = "keyword"
    INTEGER = "integer"
    FLOAT = "float"
    BOOL = "bool"
    DATETIME = "datetime"
    TEXT = "text"
    UUID = "uuid"
    GEO = "geo"


models = types.SimpleNamespace(**{name: globals()[name] for name in _MODELS})


# ---------------------------------------------------------------- conditions no index answers

_STEP = re.compile(r'(?:^|\.)(?:"([^"]*)"|([^."\[\]]+))|\[(\d*)\]')


@functools.lru_cache(maxsize=256)
def _steps(path: str) -> tuple:
    """A path's keys (str), positions (int) and "every element" (None)."""
    steps, end = [], 0
    for m in _STEP.finditer(path):
        if m.start() != end:
            break
        end = m.end()
        steps.append(m.group(1) if m.group(1) is not None else m.group(2) if m.group(2) is not None else int(m.group(3)) if m.group(3) else None)
    if not steps or end != len(path) or not isinstance(steps[0], str):
        raise ValueError(f"Invalid path: {path!r}")
    return tuple(steps)


def _found(payload: Mapping[str, Any], path: str) -> list:
    """The values a path leads to; lists as they are."""
    values: list = [payload]
    for step in _steps(path):
        if isinstance(step, str):
            values = [v[step] for v in values if isinstance(v, Mapping) and step in v]
        elif step is None:
            values = [x for v in values if isinstance(v, list) for x in v]
        else:
            values = [v[step] for v in values if isinstance(v, list) and step < len(v)]
    return values


def _same(a: Any, b: Any) -> bool:
    """1, 1.0 and True are three different values."""
    return a == b and isinstance(a, bool) == isinstance(b, bool) and isinstance(a, float) == isinstance(b, float)


def _words(text: str) -> list:
    return [w.lower() for w in re.findall(r"[^\W_]+", text)]


_DATE = re.compile(r"\s*(\d{4})-(\d\d?)-(\d\d?)(?:[T ](\d\d?):(\d\d?)(?::(\d\d?)(?:\.(\d+))?(?:\s*(UTC|Z|[+-]\d\d(?::?\d\d)?))?)?)?", re.IGNORECASE | re.ASCII)


def _moment(value: Any) -> Optional[_dt.datetime]:
    """A date in one of the forms Qdrant reads, the same in every version of Python; UTC if it names no zone."""
    if isinstance(value, _dt.datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=_dt.timezone.utc)
    if isinstance(value, _dt.date):
        return _dt.datetime(value.year, value.month, value.day, tzinfo=_dt.timezone.utc)
    m = _DATE.fullmatch(value) if isinstance(value, str) else None
    if m is None:
        return None
    zone, offset = m.group(8) or "Z", 0
    if zone[0] in "+-":
        offset = (int(zone[1:3]) * 60 + int(zone[3:].lstrip(":") or 0)) * (-1 if zone[0] == "-" else 1)
    try:
        return _dt.datetime(*(int(m.group(i) or 0) for i in range(1, 7)), int((m.group(7) or "0")[:6].ljust(6, "0")),
                            _dt.timezone(_dt.timedelta(minutes=offset)))
    except ValueError:  # the 31st of February
        return None


def _bound(value: Any) -> Optional[_dt.datetime]:
    """As _moment(), and any other ISO 8601 form: 2026-01-05T12:30+01:00."""
    if isinstance(value, str) and _moment(value) is None:
        try:
            value = _dt.datetime.fromisoformat(value)
        except ValueError:
            return None
    return _moment(value)


def _within(bounds: Any, v: Any) -> bool:
    return ((bounds.gt is None or v > bounds.gt) and (bounds.gte is None or v >= bounds.gte)
            and (bounds.lt is None or v < bounds.lt) and (bounds.lte is None or v <= bounds.lte))


def _test(cond: FieldCondition, key: str):
    """For DocStore.matching(): whether a payload has a value at `key` meeting match and range."""
    match, limits = cond.match, cond.range
    if isinstance(limits, DatetimeRange):
        bounds = {f.name: getattr(limits, f.name) for f in dataclasses.fields(limits)}
        limits = DatetimeRange(**{k: _bound(v) for k, v in bounds.items()})
        wrong = [v for k, v in bounds.items() if v is not None and getattr(limits, k) is None]
        if wrong or all(v is None for v in bounds.values()):
            raise ValueError(f"filter on {key!r}: not a date: {wrong[0]!r}" if wrong else f"filter on {key!r}: a range needs a bound")
    words = _words(match.text) if isinstance(match, MatchText) else []
    listed = [match.value] if isinstance(match, MatchValue) else plain(list(getattr(match, "any", getattr(match, "except_", []))), "match")

    def matches(v: Any) -> bool:
        if isinstance(match, MatchText):
            return isinstance(v, str) and bool(words) and set(words) <= set(_words(v))
        if isinstance(match, MatchExcept):
            return v is not None and not any(_same(v, x) for x in listed)
        return any(_same(v, x) for x in listed)

    def inside(v: Any) -> bool:
        if isinstance(limits, DatetimeRange):
            moment = _moment(v) if isinstance(v, str) else None
            return moment is not None and _within(limits, moment)
        return isinstance(v, (int, float)) and not isinstance(v, bool) and _within(limits, v)

    def test(_: str, payload: Mapping[str, Any]) -> bool:
        values = [x for v in _found(payload, key) for x in (v if isinstance(v, list) else [v])]
        return (match is None or any(map(matches, values))) and (limits is None or any(map(inside, values)))

    return test


def _empty(payload: Mapping[str, Any], key: str) -> bool:
    return all(v is None or v == [] for v in _found(payload, key))


def _null(payload: Mapping[str, Any], key: str) -> bool:
    return any(v is None or (isinstance(v, list) and None in v) for v in _found(payload, key))


def _counted(payload: Mapping[str, Any], key: str, bounds: ValuesCount) -> bool:
    values = _found(payload, key)
    return any(_within(bounds, 0 if v is None else len(v) if isinstance(v, list) else 1) for v in (values or [None]))


def _compile_condition(store: DocStore, cond: Any) -> _HlFilter:
    if isinstance(cond, Filter):
        return _compile(store, cond)
    if isinstance(cond, HasIdCondition):
        return store.among(map(_tag, cond.has_id))
    if isinstance(cond, (FieldCondition, IsEmptyCondition, IsNullCondition)):
        _steps(str(cond.key if isinstance(cond, FieldCondition) else (cond.is_empty if isinstance(cond, IsEmptyCondition) else cond.is_null).key))  # valid, even where no point is looked at
    if isinstance(cond, IsEmptyCondition):
        return store.matching(lambda _, payload: _empty(payload, cond.is_empty.key))
    if isinstance(cond, IsNullCondition):
        return store.matching(lambda _, payload: _null(payload, cond.is_null.key))
    if not isinstance(cond, FieldCondition):
        raise TypeError(f"Unsupported condition type: {type(cond).__name__}")
    key, match, limits, parts = str(cond.key), cond.match, cond.range, []
    if match is not None and not isinstance(match, (MatchValue, MatchAny, MatchText, MatchExcept)):
        raise TypeError(f"Unsupported match type: {type(match).__name__}")
    wanted = [match.value] if isinstance(match, MatchValue) else getattr(match, "any", getattr(match, "except_", []))
    if any(isinstance(v, (float, np.floating)) for v in wanted):
        raise TypeError(f"filter on {key!r}: a match takes integers, strings and booleans; use models.Range for floats")
    if match is not None or limits is not None:
        if re.search(r'\[\d+\]|\[\]$|"', key) or isinstance(match, (MatchText, MatchExcept)) or isinstance(limits, DatetimeRange):
            parts.append(store.matching(_test(cond, key)))
        else:
            if isinstance(match, MatchValue):
                parts.append(store.equals(key, plain(match.value, "match"), lists=True))
            elif match is not None:
                parts.append(store.one_of(key, plain(list(match.any), "match"), lists=True))
            if limits is not None:
                parts.append(store.between(key, True, gt=limits.gt, gte=limits.gte, lt=limits.lt, lte=limits.lte))
    if cond.values_count is not None:
        parts.append(store.matching(lambda _, payload: _counted(payload, key, cond.values_count)))
    if cond.is_empty is not None:
        parts.append(store.matching(lambda _, payload: _empty(payload, key) == cond.is_empty))
    if cond.is_null is not None:
        parts.append(store.matching(lambda _, payload: _null(payload, key) == cond.is_null))
    if not parts:
        raise ValueError(f"filter on {key!r}: a condition needs match or range")
    return all_of(parts)


def _compile(store: DocStore, flt: Optional[Filter]) -> _HlFilter:
    """An hnsw_lite filter; one without conditions matches everything, as in Qdrant."""
    if flt is None:
        return _HlFilter.all()
    if not isinstance(flt, Filter):
        raise TypeError(f"Expected models.Filter or None, got {type(flt).__name__}")

    def each(conditions) -> list:
        if not conditions:
            return []
        return [_compile_condition(store, c) for c in (conditions if isinstance(conditions, (list, tuple)) else [conditions])]

    parts = each(flt.must) + [~f for f in each(flt.must_not)]
    if flt.should:
        parts.append(any_of(each(flt.should)))
    return all_of(parts) if parts else _HlFilter.all()


_UUID = re.compile(r"(?:urn:uuid:)?[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}", re.IGNORECASE)


def _is_id(value: Any) -> bool:
    return isinstance(value, (int, np.integer, str, uuid.UUID))


def _tag(pid: Union[int, str, uuid.UUID]) -> str:
    """A point's key in the store: 1 and "1" are different points, the spellings of a UUID one."""
    if isinstance(pid, (int, np.integer)) and not isinstance(pid, bool) and 0 <= pid < 1 << 64:
        return f"i:{int(pid)}"
    if isinstance(pid, (str, uuid.UUID)):
        return f"s:{uuid.UUID(pid) if isinstance(pid, str) and _UUID.fullmatch(pid) else pid}"
    raise ValueError(f"a point's id is an unsigned 64-bit integer or a string, not {pid!r}")


def _untag(tag: str) -> Union[int, str]:
    return int(tag[2:]) if tag.startswith("i:") else tag[2:]


def _refuse(what: str, options: Mapping[str, Any], harmless: Sequence[str] = ()) -> None:
    """Options that would change the result must not be ignored silently."""
    unknown = sorted(k for k, v in options.items() if v is not None and k not in harmless)
    if unknown:
        raise NotImplementedError(f"{what}: hnsw-lite does not support {', '.join(unknown)}")


_IGNORED = ("timeout", "consistency", "shard_key_selector", "ordering")
_UPLOADING = ("batch_size", "parallel", "max_retries", "method", "wait")
_TUNING = ("hnsw_config", "optimizers_config", "wal_config", "on_disk_payload", "shard_number", "replication_factor",
           "write_consistency_factor", "timeout", "quantization_config")


class QdrantClient:
    def __init__(self, location: Optional[str] = None, url: Optional[str] = None, port: Optional[int] = None, *, host: Optional[str] = None,
                 path: Optional[Any] = None, **options: Any):
        if path is None and location != ":memory:":
            raise NotImplementedError("hnsw_lite_lib.qdrant runs inside your process and cannot connect to a Qdrant server: use "
                                      "QdrantClient(path=...) or QdrantClient(':memory:'), or the qdrant-client package for a server")
        if sum(x is not None for x in (location, url, host, path)) > 1:
            raise ValueError("Only one of <location>, <url>, <host> or <path> should be specified.")
        root = None if path is None else Path(os.fspath(path))
        if root is not None and (root / "meta.json").exists() and (root / "collection").exists():
            raise ValueError(f"{root} was written by qdrant-client, whose files hnsw-lite does not read; give another path")
        self._catalog = Catalog(root, "qdrant")

    def close(self, **kwargs: Any) -> None:
        pass  # every change is on disk when it returns

    def __enter__(self) -> "QdrantClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @contextmanager
    def _use(self, collection_name: str, changing: bool = False) -> Iterator[DocStore]:
        """The collection as it is now, for reading or for a change."""
        store = self._catalog.get(collection_name)
        try:
            if store is None:
                raise Deleted(collection_name)
            with store.writing() if changing else store.reading():
                yield store
        except Deleted:
            raise ValueError(f"Collection {collection_name} not found") from None

    @staticmethod
    def _distance(store: DocStore) -> Distance:
        return Distance(store.settings["distance"])

    # ------------------------------------------------------------ collections

    def collection_exists(self, collection_name: str) -> bool:
        return self._catalog.get(collection_name) is not None

    def get_collections(self) -> CollectionsResponse:
        return CollectionsResponse(collections=[CollectionDescription(name=n) for n in sorted(self._catalog.names())])

    def get_collection(self, collection_name: str) -> CollectionInfo:
        with self._use(collection_name) as store:
            params = CollectionParams(vectors=VectorParams(size=store.dim, distance=self._distance(store)))
            return CollectionInfo(config=CollectionConfig(params=params), points_count=len(store), indexed_vectors_count=len(store))

    def create_collection(self, collection_name: str, vectors_config: VectorParams, **options: Any) -> bool:
        if not isinstance(collection_name, str) or collection_name in ("", ".", "..") or re.search(r'[<>:"/\\|?*\x00-\x1f]', collection_name):
            raise ValueError(f"Not a collection name: {collection_name!r}")
        if not isinstance(vectors_config, VectorParams):
            raise NotImplementedError("hnsw_lite_lib.qdrant keeps one unnamed vector a point: pass models.VectorParams")
        _refuse("create_collection", options, _TUNING)
        settings = {"kind": "qdrant", "name": collection_name, "distance": vectors_config.distance.value}
        with self._catalog.lock:
            if self._catalog.get(collection_name) is not None:
                raise ValueError(f"Collection {collection_name} already exists")
            self._catalog.create(settings, _DIST_TO_METRIC[vectors_config.distance], vectors_config.size, nested=True)
        return True

    def recreate_collection(self, collection_name: str, vectors_config: VectorParams, **options: Any) -> bool:
        with self._catalog.lock:
            self.delete_collection(collection_name)
            return self.create_collection(collection_name, vectors_config, **options)

    def delete_collection(self, collection_name: str, **options: Any) -> bool:
        return self._catalog.delete(collection_name)

    def create_payload_index(self, collection_name: str, field_name: str, field_schema: Any = None, wait: bool = True, **options: Any) -> UpdateResult:
        """Nothing to do: every field is indexed as it is stored."""
        with self._use(collection_name):
            return UpdateResult()

    def delete_payload_index(self, collection_name: str, field_name: str, wait: bool = True, **options: Any) -> UpdateResult:
        with self._use(collection_name):
            return UpdateResult()

    # ------------------------------------------------------------ changes

    def upsert(self, collection_name: str, points: Sequence[Union[PointStruct, Mapping[str, Any]]], wait: bool = True, **options: Any):
        """Adds or replaces points; of points with the same id the last counts. If one is
        wrong, none is stored."""
        _refuse("upsert", options, _IGNORED)
        if isinstance(points, Batch):
            points = self._points(points.vectors, points.payloads, points.ids)
        changes = {}
        for p in points:
            pid, vector, payload = (p["id"], p["vector"], p.get("payload")) if isinstance(p, Mapping) else (p.id, p.vector, p.payload)
            if vector is None or isinstance(vector, Mapping):
                raise ValueError(f"point {pid!r} needs one unnamed vector")
            changes[_tag(pid)] = (vector, dict(payload or {}), None)
        with self._use(collection_name, changing=True) as store:
            store.apply(changes)
        return UpdateResult()

    @staticmethod
    def _points(vectors: Iterable, payloads: Optional[Iterable], ids: Optional[Iterable]) -> list[PointStruct]:
        vectors = list(vectors)
        ids = [str(uuid.uuid4()) for _ in vectors] if ids is None else list(ids)
        payloads = [None] * len(vectors) if payloads is None else list(payloads)
        if not len(vectors) == len(ids) == len(payloads):
            raise ValueError(f"{len(ids)} ids and {len(payloads)} payloads for {len(vectors)} vectors")
        return [PointStruct(id=i, vector=v, payload=p) for i, v, p in zip(ids, vectors, payloads)]

    def upload_points(self, collection_name: str, points: Iterable[PointStruct], **options: Any) -> None:
        """upsert(), all at once: that writes the collection once."""
        _refuse("upload_points", options, _IGNORED + _UPLOADING)
        self.upsert(collection_name, list(points))

    def upload_collection(self, collection_name: str, vectors: Iterable, payload: Optional[Iterable] = None, ids: Optional[Iterable] = None,
                          **options: Any) -> None:
        """Vectors with ids of their own, or new UUIDs."""
        _refuse("upload_collection", options, _IGNORED + _UPLOADING)
        self.upsert(collection_name, self._points(vectors, payload, ids))

    def update_vectors(self, collection_name: str, points: Sequence[PointVectors], **options: Any) -> UpdateResult:
        """Other vectors for stored points, whose payloads stay."""
        _refuse("update_vectors", options, _IGNORED)
        with self._use(collection_name, changing=True) as store:
            self._there(store, collection_name, [p.id for p in points])
            store.apply({_tag(p.id): (p.vector, store.records[_tag(p.id)]["payload"], None) for p in points})
        return UpdateResult()

    @staticmethod
    def _there(store: DocStore, collection_name: str, ids: Iterable) -> None:
        for i in ids:
            if _tag(i) not in store:
                raise KeyError(f"no point {i!r} in collection {collection_name!r}")

    @staticmethod
    def _selected(store: DocStore, selector: Any) -> list:
        """The keys of the stored points a selector means."""
        if isinstance(selector, FilterSelector):
            selector = selector.filter
        if isinstance(selector, Filter):
            return store.where(_compile(store, selector))
        ids = selector.points if isinstance(selector, PointIdsList) else [selector] if _is_id(selector) else selector
        return [t for t in dict.fromkeys(_tag(i) for i in ids) if t in store]

    def delete(self, collection_name: str, points_selector: Any, wait: bool = True, **options: Any):
        _refuse("delete", options, _IGNORED)
        with self._use(collection_name, changing=True) as store:
            store.remove(self._selected(store, points_selector))
        return UpdateResult()

    def _change_payloads(self, collection_name: str, points: Any, change) -> UpdateResult:
        if isinstance(points, PointIdsList):
            points = points.points
        with self._use(collection_name, changing=True) as store:
            if not isinstance(points, (Filter, FilterSelector)):  # chosen by id: each must be there
                points = [points] if _is_id(points) else list(points)
                self._there(store, collection_name, points)
            store.apply({t: (None, change(store.records[t]["payload"]), None) for t in self._selected(store, points)})
        return UpdateResult()

    def overwrite_payload(self, collection_name: str, payload: Mapping[str, Any], points: Any, wait: bool = True, **options: Any):
        _refuse("overwrite_payload", options, _IGNORED)
        return self._change_payloads(collection_name, points, lambda old: dict(payload))

    def clear_payload(self, collection_name: str, points_selector: Any, wait: bool = True, **options: Any):
        _refuse("clear_payload", options, _IGNORED)
        return self._change_payloads(collection_name, points_selector, lambda old: {})

    def set_payload(self, collection_name: str, payload: Mapping[str, Any], points: Any, wait: bool = True, **options: Any):
        _refuse("set_payload", options, _IGNORED)
        return self._change_payloads(collection_name, points, lambda old: {**old, **payload})

    def delete_payload(self, collection_name: str, keys: Sequence[str], points: Any, wait: bool = True, **options: Any):
        _refuse("delete_payload", options, _IGNORED)
        return self._change_payloads(collection_name, points, lambda old: {k: v for k, v in old.items() if k not in keys})

    # ------------------------------------------------------------ reading

    @staticmethod
    def _shown(store: DocStore, tag: str, with_payload: Any, with_vectors: Any) -> dict:
        payload = None
        if with_payload is None or isinstance(with_payload, (bool, list, tuple)):
            if with_payload:
                payload = copy.deepcopy(store.records[tag]["payload"])
                if with_payload is not True:
                    payload = {k: v for k, v in payload.items() if k in with_payload}
        else:
            raise NotImplementedError("with_payload takes True, False or a list of keys")
        if not isinstance(with_vectors, (bool, type(None))):
            raise NotImplementedError("with_vectors takes True or False: vectors have no names here")
        vector = store.vector(tag) if with_vectors else None
        if vector and store.metric == Metric.COSINE:  # Qdrant keeps, and returns, unit vectors
            norm = math.sqrt(sum(x * x for x in vector))
            vector = np.asarray([x / norm for x in vector] if norm else vector, dtype=np.float32).tolist()
        return {"id": _untag(tag), "payload": payload, "vector": vector}

    @staticmethod
    def _limits(limit: Any, offset: Any = 0) -> tuple[int, int]:
        if int(limit) < 1:
            raise ValueError(f"limit value {limit} is invalid. Must be 1 or larger.")
        if int(offset or 0) < 0:
            raise ValueError(f"offset value {offset} is invalid. Must not be negative.")
        return int(limit), int(offset or 0)

    def query_points(self, collection_name: str, query: Any = None, query_filter: Optional[Filter] = None, limit: int = 10, offset: Optional[int] = 0,
                     with_payload: Any = True, with_vectors: Any = False, score_threshold: Optional[float] = None,
                     search_params: Optional[Any] = None, **options: Any) -> QueryResponse:
        """The points closest to a vector, or to a stored point given by its id (which is not
        among them); without a query, points in the order of their ids."""
        _refuse("query_points", options, _IGNORED)
        limit, start = self._limits(limit, offset)
        need = limit + start
        with self._use(collection_name) as store:
            if query is None:
                tags = self._ordered(store, query_filter)[start:need]
                return QueryResponse(points=[ScoredPoint(score=0.0, **self._shown(store, t, with_payload, with_vectors)) for t in tags])
            flt = None if query_filter is None else _compile(store, query_filter)
            if _is_id(query):
                self._there(store, collection_name, [query])
                itself = ~store.among([_tag(query)])
                query, flt = store.vector(_tag(query)), itself if flt is None else flt & itself
            q = np.asarray(query, dtype=np.float32)
            if q.shape != (store.dim,):
                raise ValueError(f"expected a query vector of dimension {store.dim}, got shape {q.shape}")
            distance = self._distance(store)
            ef = getattr(search_params, "hnsw_ef", None) or max(128, need * 2)
            hits = store.search(q, need, ef, flt, exact=bool(getattr(search_params, "exact", False)))
            scored = [(tag, _to_qdrant_score(distance, d)) for tag, d in hits]
            if score_threshold is not None:
                scored = [(tag, s) for tag, s in scored if _passes_threshold(distance, s, float(score_threshold))]
            return QueryResponse(points=[ScoredPoint(score=s, **self._shown(store, tag, with_payload, with_vectors)) for tag, s in scored[start:need]])

    def query_batch_points(self, collection_name: str, requests: Sequence[QueryRequest], **options: Any) -> list[QueryResponse]:
        _refuse("query_batch_points", options, _IGNORED)
        return [self.query_points(collection_name, r.query, r.filter, r.limit, r.offset, r.with_payload, r.with_vector, r.score_threshold, r.params)
                for r in requests]

    def search(self, collection_name: str, query_vector: Sequence[float], query_filter: Optional[Filter] = None, limit: int = 10, **options: Any) -> list[ScoredPoint]:
        return self.query_points(collection_name, query_vector, query_filter, limit, **options).points

    def retrieve(self, collection_name: str, ids: Sequence[Union[int, str]], with_payload: Any = True, with_vectors: Any = False, **options: Any) -> list[Record]:
        """The points with these ids that are there, each once."""
        _refuse("retrieve", options, _IGNORED)
        with self._use(collection_name) as store:
            return [Record(**self._shown(store, t, with_payload, with_vectors)) for t in dict.fromkeys(map(_tag, ids)) if t in store]

    def count(self, collection_name: str, count_filter: Optional[Filter] = None, exact: bool = True, **options: Any) -> CountResult:
        _refuse("count", options, _IGNORED)
        with self._use(collection_name) as store:
            return CountResult(count=len(store) if count_filter is None else int(store.index.count_where(_compile(store, count_filter))))

    @staticmethod
    def _ordered(store: DocStore, flt: Optional[Filter], first: Any = None) -> list:
        """The matching points' keys in the order of their ids, integers first, from `first` on."""
        def order(tag: str):
            pid = _untag(tag)
            return (0, pid, "") if isinstance(pid, int) else (1, 0, pid)

        tags = sorted(store.where(None if flt is None else _compile(store, flt)), key=order)
        return tags if first is None else [t for t in tags if order(t) >= order(_tag(first))]

    def scroll(self, collection_name: str, scroll_filter: Optional[Filter] = None, limit: int = 10, offset: Optional[Union[int, str]] = None,
               with_payload: Any = True, with_vectors: Any = False, **options: Any) -> tuple[list[Record], Optional[Union[int, str]]]:
        """Points in the order of their ids (integers first), from the id `offset` on."""
        _refuse("scroll", options, _IGNORED)
        limit, _ = self._limits(limit)
        with self._use(collection_name) as store:
            tags = self._ordered(store, scroll_filter, offset)
            return ([Record(**self._shown(store, t, with_payload, with_vectors)) for t in tags[:limit]],
                    _untag(tags[limit]) if len(tags) > limit else None)
