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
* One process at a time may write to a directory.
"""

from __future__ import annotations

import copy
import dataclasses
import enum
import math
import os
import re
import types
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from . import Filter as _HlFilter
from . import Metric
from ._docstore import DocStore, all_of, any_of, new_directory, plain, stores

__all__ = [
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
    "Range",
    "FieldCondition",
    "Filter",
    "PointIdsList",
    "FilterSelector",
    "SearchParams",
    "models",
    "QdrantClient",
]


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
class FieldCondition:
    key: str
    match: Optional[Union[MatchValue, MatchAny]] = None
    range: Optional[Range] = None


@dataclasses.dataclass
class Filter:
    must: Optional[Sequence[Union[FieldCondition, "Filter"]]] = None
    should: Optional[Sequence[Union[FieldCondition, "Filter"]]] = None
    must_not: Optional[Sequence[Union[FieldCondition, "Filter"]]] = None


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


models = types.SimpleNamespace(
    Distance=Distance,
    VectorParams=VectorParams,
    PointStruct=PointStruct,
    ScoredPoint=ScoredPoint,
    Record=Record,
    QueryResponse=QueryResponse,
    CountResult=CountResult,
    CollectionDescription=CollectionDescription,
    CollectionsResponse=CollectionsResponse,
    MatchValue=MatchValue,
    MatchAny=MatchAny,
    Range=Range,
    FieldCondition=FieldCondition,
    Filter=Filter,
    PointIdsList=PointIdsList,
    FilterSelector=FilterSelector,
    SearchParams=SearchParams,
)


def _key(path: Any) -> str:
    path = str(path)
    if re.search(r"\[\d+\]", path):
        raise NotImplementedError(f"filter on {path!r}: elements of a list by position are not supported")
    return path


def _compile_condition(store: DocStore, cond: Any) -> _HlFilter:
    if isinstance(cond, Filter):
        return _compile(store, cond)
    if not isinstance(cond, FieldCondition):
        raise TypeError(f"Unsupported condition type: {type(cond).__name__}")
    key, parts = _key(cond.key), []
    wanted = [cond.match.value] if isinstance(cond.match, MatchValue) else list(cond.match.any) if isinstance(cond.match, MatchAny) else []
    if any(isinstance(v, (float, np.floating)) for v in wanted):
        raise TypeError(f"filter on {key!r}: a match takes integers, strings and booleans; use models.Range for floats")
    if isinstance(cond.match, MatchValue):
        parts.append(store.equals(key, plain(cond.match.value, "match"), lists=True))
    elif isinstance(cond.match, MatchAny):
        parts.append(store.one_of(key, plain(list(cond.match.any), "match"), lists=True))
    elif cond.match is not None:
        raise TypeError(f"Unsupported match type: {type(cond.match).__name__}")
    if cond.range is not None:
        r = cond.range
        parts.append(store.between(key, True, gt=r.gt, gte=r.gte, lt=r.lt, lte=r.lte))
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


def _tag(pid: Union[int, str, uuid.UUID]) -> str:
    """A point's key in the store: 1 and "1" are different points."""
    if isinstance(pid, (int, np.integer)) and not isinstance(pid, bool) and pid >= 0:
        return f"i:{int(pid)}"
    if isinstance(pid, (str, uuid.UUID)):
        return f"s:{pid}"
    raise ValueError(f"a point's id is an unsigned integer or a string, not {pid!r}")


def _untag(tag: str) -> Union[int, str]:
    return int(tag[2:]) if tag.startswith("i:") else tag[2:]


def _refuse(what: str, options: Mapping[str, Any], harmless: Sequence[str] = ()) -> None:
    """Options that would change the result must not be ignored silently."""
    unknown = sorted(k for k, v in options.items() if v is not None and k not in harmless)
    if unknown:
        raise NotImplementedError(f"{what}: hnsw-lite does not support {', '.join(unknown)}")


_IGNORED = ("timeout", "consistency", "shard_key_selector", "ordering")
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
        self._root: Optional[Path] = None if path is None else Path(os.fspath(path))
        self._collections: dict[str, DocStore] = {}
        if self._root is not None:
            if (self._root / "meta.json").exists() and (self._root / "collection").exists():
                raise ValueError(f"{self._root} was written by qdrant-client, whose files hnsw-lite does not read; give another path")
            self._root.mkdir(parents=True, exist_ok=True)
            for store in stores(self._root, "qdrant"):
                self._collections[store.settings["name"]] = store

    def close(self, **kwargs: Any) -> None:
        pass  # every change is on disk when it returns

    def __enter__(self) -> "QdrantClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _get(self, collection_name: str) -> DocStore:
        if collection_name not in self._collections:
            raise ValueError(f"Collection {collection_name!r} not found")
        return self._collections[collection_name]

    @staticmethod
    def _distance(store: DocStore) -> Distance:
        return Distance(store.settings["distance"])

    # ------------------------------------------------------------ collections

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self._collections

    def get_collections(self) -> CollectionsResponse:
        return CollectionsResponse(collections=[CollectionDescription(name=n) for n in sorted(self._collections)])

    def create_collection(self, collection_name: str, vectors_config: VectorParams, **options: Any) -> bool:
        if not isinstance(collection_name, str) or collection_name in ("", ".", "..") or re.search(r'[<>:"/\\|?*\x00-\x1f]', collection_name):
            raise ValueError(f"Not a collection name: {collection_name!r}")
        if collection_name in self._collections:
            raise ValueError(f"Collection {collection_name!r} already exists")
        if not isinstance(vectors_config, VectorParams):
            raise NotImplementedError("hnsw_lite_lib.qdrant keeps one unnamed vector a point: pass models.VectorParams")
        _refuse("create_collection", options, _TUNING)
        settings = {"kind": "qdrant", "name": collection_name, "distance": vectors_config.distance.value}
        self._collections[collection_name] = DocStore(settings, _DIST_TO_METRIC[vectors_config.distance], vectors_config.size, nested=True,
                                                      directory=new_directory(self._root))
        return True

    def recreate_collection(self, collection_name: str, vectors_config: VectorParams, **options: Any) -> bool:
        self.delete_collection(collection_name)
        return self.create_collection(collection_name, vectors_config, **options)

    def delete_collection(self, collection_name: str, **options: Any) -> bool:
        if collection_name not in self._collections:
            return False
        self._collections[collection_name].destroy()
        del self._collections[collection_name]
        return True

    # ------------------------------------------------------------ changes

    def upsert(self, collection_name: str, points: Sequence[Union[PointStruct, Mapping[str, Any]]], wait: bool = True, **options: Any):
        """Adds or replaces points; of points with the same id the last counts. If one is
        wrong, none is stored."""
        _refuse("upsert", options, _IGNORED)
        changes = {}
        for p in points:
            pid, vector, payload = (p["id"], p["vector"], p.get("payload")) if isinstance(p, Mapping) else (p.id, p.vector, p.payload)
            if vector is None or isinstance(vector, Mapping):
                raise ValueError(f"point {pid!r} needs one unnamed vector")
            changes[_tag(pid)] = (vector, dict(payload or {}), None)
        self._get(collection_name).apply(changes)
        return {"status": "completed"}

    @staticmethod
    def _selected(store: DocStore, selector: Any) -> list:
        """The keys of the stored points a selector means."""
        if isinstance(selector, FilterSelector):
            selector = selector.filter
        if isinstance(selector, Filter):
            return store.where(_compile(store, selector))
        ids = selector.points if isinstance(selector, PointIdsList) else [selector] if isinstance(selector, (int, str)) else selector
        return [t for t in dict.fromkeys(_tag(i) for i in ids) if t in store]

    def delete(self, collection_name: str, points_selector: Any, wait: bool = True, **options: Any):
        _refuse("delete", options, _IGNORED)
        store = self._get(collection_name)
        with store._lock:
            store.remove(self._selected(store, points_selector))
        return {"status": "completed"}

    def _change_payloads(self, collection_name: str, points: Any, change) -> dict:
        store = self._get(collection_name)
        if isinstance(points, PointIdsList):
            points = points.points
        with store._lock:
            if not isinstance(points, (Filter, FilterSelector)):  # chosen by id: each must be there
                points = [points] if isinstance(points, (int, str)) else list(points)
                missing = [i for i in points if _tag(i) not in store]
                if missing:
                    raise KeyError(f"no point {missing[0]!r} in collection {collection_name!r}")
            store.apply({t: (None, change(store.records[t]["payload"]), None) for t in self._selected(store, points)})
        return {"status": "completed"}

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
        return {"id": _untag(tag), "payload": payload, "vector": store.vector(tag) if with_vectors else None}

    def query_points(self, collection_name: str, query: Sequence[float], query_filter: Optional[Filter] = None, limit: int = 10, offset: Optional[int] = 0,
                     with_payload: Any = True, with_vectors: Any = False, score_threshold: Optional[float] = None,
                     search_params: Optional[Any] = None, **options: Any) -> QueryResponse:
        _refuse("query_points", options, _IGNORED)
        store = self._get(collection_name)
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (store.dim,):
            raise ValueError(f"expected a query vector of dimension {store.dim}, got shape {q.shape}")
        start, need = int(offset or 0), int(limit) + int(offset or 0)
        distance = self._distance(store)
        with store._lock:
            flt = None if query_filter is None else _compile(store, query_filter)
            ef = getattr(search_params, "hnsw_ef", None) or max(128, need * 2)
            hits = store.search(q, need, ef, flt, exact=bool(getattr(search_params, "exact", False)))
            scored = [(tag, _to_qdrant_score(distance, d)) for tag, d in hits]
            if score_threshold is not None:
                scored = [(tag, s) for tag, s in scored if _passes_threshold(distance, s, float(score_threshold))]
            return QueryResponse(points=[ScoredPoint(score=s, **self._shown(store, tag, with_payload, with_vectors)) for tag, s in scored[start:need]])

    def search(self, collection_name: str, query_vector: Sequence[float], query_filter: Optional[Filter] = None, limit: int = 10, **options: Any) -> list[ScoredPoint]:
        return self.query_points(collection_name, query_vector, query_filter, limit, **options).points

    def retrieve(self, collection_name: str, ids: Sequence[Union[int, str]], with_payload: Any = True, with_vectors: Any = False, **options: Any) -> list[Record]:
        _refuse("retrieve", options, _IGNORED)
        store = self._get(collection_name)
        with store._lock:
            return [Record(**self._shown(store, t, with_payload, with_vectors)) for t in map(_tag, ids) if t in store]

    def count(self, collection_name: str, count_filter: Optional[Filter] = None, exact: bool = True, **options: Any) -> CountResult:
        _refuse("count", options, _IGNORED)
        store = self._get(collection_name)
        with store._lock:
            return CountResult(count=len(store) if count_filter is None else int(store.index.count_where(_compile(store, count_filter))))

    def scroll(self, collection_name: str, scroll_filter: Optional[Filter] = None, limit: int = 10, offset: Optional[Union[int, str]] = None,
               with_payload: Any = True, with_vectors: Any = False, **options: Any) -> tuple[list[Record], Optional[Union[int, str]]]:
        """Points in the order of their ids (integers first), from the id `offset` on."""
        _refuse("scroll", options, _IGNORED)
        store = self._get(collection_name)

        def order(tag: str):
            pid = _untag(tag)
            return (0, pid, "") if isinstance(pid, int) else (1, 0, pid)

        with store._lock:
            tags = sorted(store.where(None if scroll_filter is None else _compile(store, scroll_filter)), key=order)
            if offset is not None:
                tags = [t for t in tags if order(t) >= order(_tag(offset))]
            page = tags[:int(limit)]
            return ([Record(**self._shown(store, t, with_payload, with_vectors)) for t in page],
                    _untag(tags[int(limit)]) if len(tags) > int(limit) else None)
