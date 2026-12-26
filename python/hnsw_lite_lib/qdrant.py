"""A drop-in for Qdrant's local Python client API, backed by hnsw_lite.

Change ``from qdrant_client import QdrantClient, models`` to
``from hnsw_lite_lib.qdrant import QdrantClient, models`` to run local ``:memory:`` or
on-disk ``QdrantClient(path=...)`` code on top of hnsw_lite's C++20 SIMD HNSW graph
instead of Qdrant's Python brute-force local mode (up to 2,000x faster unfiltered and
10,000x faster filtered search).

Score conventions match Qdrant 1.x:
* ``Distance.COSINE``: cosine similarity ``cos`` (higher is better, ``1 - dist``).
* ``Distance.DOT``: positive dot product ``+dot`` (higher is better, ``-dist``).
* ``Distance.EUCLID``: Euclidean distance ``sqrt(sq_l2)`` (lower is better).
* ``Distance.MANHATTAN``: L1 distance (lower is better).
"""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import os
import shutil
import types
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from . import Filter as _HlFilter
from . import HnswIndex, HnswParams, Metric, OriginalsKind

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
)


def _compile_condition(cond) -> _HlFilter:
    if isinstance(cond, Filter):
        f = _compile_filter(cond)
        return f if f is not None else _HlFilter.all()
    if not isinstance(cond, FieldCondition):
        raise TypeError(f"Unsupported condition type: {type(cond).__name__}")
    key = str(cond.key)
    parts: list[_HlFilter] = []
    if cond.match is not None:
        if isinstance(cond.match, MatchValue):
            parts.append(_HlFilter.eq(key, cond.match.value))
        elif isinstance(cond.match, MatchAny):
            parts.append(_HlFilter.in_(key, list(cond.match.any)))
        else:
            raise TypeError(f"Unsupported match type: {type(cond.match).__name__}")
    if cond.range is not None:
        r = cond.range
        if r.gt is not None:
            parts.append(_HlFilter.gt(key, r.gt))
        if r.gte is not None:
            parts.append(_HlFilter.ge(key, r.gte))
        if r.lt is not None:
            parts.append(_HlFilter.lt(key, r.lt))
        if r.lte is not None:
            parts.append(_HlFilter.le(key, r.lte))
    if not parts:
        return _HlFilter.exists(key)
    out = parts[0]
    for p in parts[1:]:
        out = out & p
    return out


def _compile_filter(flt: Optional[Filter]) -> Optional[_HlFilter]:
    if flt is None:
        return None
    if not isinstance(flt, Filter):
        raise TypeError(f"Expected models.Filter or None, got {type(flt).__name__}")
    parts: list[_HlFilter] = []
    if flt.must:
        must_list = flt.must if isinstance(flt.must, (list, tuple)) else [flt.must]
        for c in must_list:
            parts.append(_compile_condition(c))
    if flt.should:
        should_list = flt.should if isinstance(flt.should, (list, tuple)) else [flt.should]
        s_parts = [_compile_condition(c) for c in should_list]
        if s_parts:
            cur = s_parts[0]
            for sp in s_parts[1:]:
                cur = cur | sp
            parts.append(cur)
    if flt.must_not:
        mn_list = flt.must_not if isinstance(flt.must_not, (list, tuple)) else [flt.must_not]
        for c in mn_list:
            parts.append(~_compile_condition(c))
    if not parts:
        return None
    out = parts[0]
    for p in parts[1:]:
        out = out & p
    return out


def _key_tag(pid: Union[int, str]) -> str:
    return f"i:{pid}" if isinstance(pid, int) and not isinstance(pid, bool) else f"s:{pid}"


def _untag_key(tag: str) -> Union[int, str]:
    return int(tag[2:]) if tag.startswith("i:") else tag[2:]


class _QdrantCollection:
    def __init__(self, name: str, params: VectorParams, persist_dir: Optional[Path] = None):
        self.name = name
        self.params = params
        self._persist_dir = persist_dir
        self._metric = _DIST_TO_METRIC[params.distance]
        self._next_internal: int = 0
        self._tag_to_int: dict[str, int] = {}
        self._int_to_tag: dict[int, str] = {}
        self._payloads: dict[str, dict[str, Any]] = {}
        self._indexed_fields: set[str] = set()

        hparams = HnswParams()
        hparams.M = 16
        hparams.ef_construction = 200
        if self._metric == Metric.COSINE:
            hparams.quantization.originals = OriginalsKind.EXACT
        self._index = HnswIndex(params.size, self._metric, hparams)

        if self._persist_dir is not None:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._save()

    def _save(self) -> None:
        if self._persist_dir is None:
            return
        tmp_idx = self._persist_dir / "index.hnsw.tmp"
        self._index.save(str(tmp_idx))
        tmp_idx.replace(self._persist_dir / "index.hnsw")
        meta = {
            "name": self.name,
            "size": self.params.size,
            "distance": self.params.distance.value,
            "next_internal": self._next_internal,
            "tag_to_int": self._tag_to_int,
            "payloads": self._payloads,
            "indexed_fields": sorted(self._indexed_fields),
        }
        tmp_meta = self._persist_dir / "qdrant_state.json.tmp"
        tmp_meta.write_text(json.dumps(meta))
        tmp_meta.replace(self._persist_dir / "qdrant_state.json")

    @classmethod
    def load(cls, persist_dir: Path) -> "_QdrantCollection":
        meta = json.loads((persist_dir / "qdrant_state.json").read_text())
        inst = cls.__new__(cls)
        inst.name = meta["name"]
        inst.params = VectorParams(size=meta["size"], distance=meta["distance"])
        inst._persist_dir = persist_dir
        inst._metric = _DIST_TO_METRIC[inst.params.distance]
        inst._next_internal = int(meta["next_internal"])
        inst._tag_to_int = {str(k): int(v) for k, v in meta["tag_to_int"].items()}
        inst._int_to_tag = {int(v): str(k) for k, v in inst._tag_to_int.items()}
        inst._payloads = dict(meta["payloads"])
        inst._indexed_fields = set(meta.get("indexed_fields", []))
        inst._index = HnswIndex.load(str(persist_dir / "index.hnsw"))
        return inst

    def _maybe_index_fields(self, payloads: list[dict[str, Any]]) -> None:
        for p in payloads:
            for k, v in p.items():
                if k in self._indexed_fields:
                    continue
                if isinstance(v, (str, bool)):
                    try:
                        self._index.create_payload_index(k)
                        self._indexed_fields.add(k)
                    except Exception:
                        pass


class QdrantClient:
    def __init__(self, location: Optional[str] = ":memory:", path: Optional[str] = None, **kwargs):
        if path is not None:
            self._root: Optional[Path] = Path(os.fspath(path))
        elif location is not None and location != ":memory:":
            self._root = Path(os.fspath(location))
        else:
            self._root = None

        self._collections: dict[str, _QdrantCollection] = {}
        if self._root is not None:
            self._root.mkdir(parents=True, exist_ok=True)
            for child in sorted(self._root.iterdir()):
                if child.is_dir() and (child / "qdrant_state.json").is_file():
                    col = _QdrantCollection.load(child)
                    self._collections[col.name] = col

    def close(self) -> None:
        pass

    def __enter__(self) -> "QdrantClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _get(self, collection_name: str) -> _QdrantCollection:
        if collection_name not in self._collections:
            raise ValueError(f"Collection {collection_name!r} not found")
        return self._collections[collection_name]

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self._collections

    def get_collections(self) -> CollectionsResponse:
        return CollectionsResponse(collections=[CollectionDescription(name=n) for n in sorted(self._collections)])

    def create_collection(self, collection_name: str, vectors_config: VectorParams, **kwargs) -> bool:
        if collection_name in self._collections:
            raise ValueError(f"Collection {collection_name!r} already exists")
        if isinstance(vectors_config, Mapping):
            raise ValueError("Named multi-vector configs are not supported in QdrantClient compat; pass VectorParams")
        pdir = (self._root / collection_name) if self._root is not None else None
        self._collections[collection_name] = _QdrantCollection(collection_name, vectors_config, persist_dir=pdir)
        return True

    def recreate_collection(self, collection_name: str, vectors_config: VectorParams, **kwargs) -> bool:
        if collection_name in self._collections:
            self.delete_collection(collection_name)
        return self.create_collection(collection_name, vectors_config, **kwargs)

    def delete_collection(self, collection_name: str, **kwargs) -> bool:
        if collection_name not in self._collections:
            return False
        self._collections.pop(collection_name)
        if self._root is not None and (self._root / collection_name).exists():
            shutil.rmtree(self._root / collection_name)
        return True

    def upsert(self, collection_name: str, points: Sequence[Union[PointStruct, Mapping[str, Any]]], wait: bool = True):
        col = self._get(collection_name)
        new_ids = []
        new_vecs = []
        new_payloads = []
        for pt in points:
            if isinstance(pt, Mapping):
                pid = pt["id"]
                vec = np.asarray(pt["vector"], dtype=np.float32)
                payload = dict(pt["payload"]) if pt.get("payload") else {}
            else:
                pid = pt.id
                vec = np.asarray(pt.vector, dtype=np.float32)
                payload = dict(pt.payload) if pt.payload else {}
            if vec.ndim != 1 or vec.shape[0] != col.params.size:
                raise ValueError(f"Vector dim {vec.shape} does not match collection size {col.params.size}")
            tag = _key_tag(pid)
            if tag in col._tag_to_int:
                iid = col._tag_to_int[tag]
                col._index.update(iid, vec)
                col._index.set_metadata(iid, payload)
                col._payloads[tag] = payload
            else:
                iid = col._next_internal
                col._next_internal += 1
                col._tag_to_int[tag] = iid
                col._int_to_tag[iid] = tag
                col._payloads[tag] = payload
                new_ids.append(iid)
                new_vecs.append(vec)
                new_payloads.append(payload)
        if new_ids:
            col._index.add(
                np.asarray(new_ids, dtype=np.uint64),
                np.ascontiguousarray(np.stack(new_vecs, axis=0)),
                new_payloads,
            )
            col._maybe_index_fields(new_payloads)
        col._save()
        return {"status": "completed"}

    def query_points(
        self,
        collection_name: str,
        query: Sequence[float],
        query_filter: Optional[Filter] = None,
        limit: int = 10,
        offset: int = 0,
        with_payload: bool = True,
        with_vectors: bool = False,
        score_threshold: Optional[float] = None,
        **kwargs,
    ) -> QueryResponse:
        col = self._get(collection_name)
        n_total = len(col._index)
        k_need = int(limit) + int(offset)
        if n_total == 0 or int(limit) <= 0:
            return QueryResponse(points=[])
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != col.params.size:
            raise ValueError(f"Query dim {q.shape} does not match collection size {col.params.size}")
        hl_f = _compile_filter(query_filter)
        ef = max(128, k_need * 2)
        ids, dists = col._index.search(q, k=min(k_need, n_total), ef=ef, filter=hl_f)

        out: list[ScoredPoint] = []
        for iid, d in zip(ids, dists):
            score = _to_qdrant_score(col.params.distance, float(d))
            if score_threshold is not None and not _passes_threshold(col.params.distance, score, float(score_threshold)):
                continue
            tag = col._int_to_tag[int(iid)]
            pid = _untag_key(tag)
            payload = dict(col._payloads.get(tag, {})) if with_payload else None
            vec = np.asarray(col._index.get_vector(int(iid)), dtype=np.float32).tolist() if with_vectors else None
            out.append(ScoredPoint(id=pid, score=score, payload=payload, vector=vec))

        start = int(offset)
        return QueryResponse(points=out[start : start + int(limit)])

    def search(
        self,
        collection_name: str,
        query_vector: Sequence[float],
        query_filter: Optional[Filter] = None,
        limit: int = 10,
        offset: int = 0,
        with_payload: bool = True,
        with_vectors: bool = False,
        score_threshold: Optional[float] = None,
        **kwargs,
    ) -> list[ScoredPoint]:
        return self.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            **kwargs,
        ).points

    def retrieve(
        self,
        collection_name: str,
        ids: Sequence[Union[int, str]],
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> list[Record]:
        col = self._get(collection_name)
        out: list[Record] = []
        for pid in ids:
            tag = _key_tag(pid)
            if tag not in col._tag_to_int:
                continue
            iid = col._tag_to_int[tag]
            payload = dict(col._payloads.get(tag, {})) if with_payload else None
            vec = np.asarray(col._index.get_vector(iid), dtype=np.float32).tolist() if with_vectors else None
            out.append(Record(id=pid, payload=payload, vector=vec))
        return out

    def count(self, collection_name: str, count_filter: Optional[Filter] = None, exact: bool = True) -> CountResult:
        col = self._get(collection_name)
        hl_f = _compile_filter(count_filter)
        if hl_f is None:
            return CountResult(count=len(col._index))
        return CountResult(count=int(col._index.count_where(hl_f)))

    def scroll(
        self,
        collection_name: str,
        scroll_filter: Optional[Filter] = None,
        limit: int = 10,
        offset: Optional[Union[int, str]] = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> tuple[list[Record], Optional[Union[int, str]]]:
        col = self._get(collection_name)
        n_total = len(col._index)
        if n_total == 0:
            return [], None
        hl_f = _compile_filter(scroll_filter)
        if hl_f is not None:
            matched_iids, _ = col._index.search(np.zeros(col.params.size, dtype=np.float32), k=n_total, ef=max(n_total, 64), filter=hl_f)
            tags = [col._int_to_tag[int(i)] for i in sorted(int(x) for x in matched_iids)]
        else:
            tags = [col._int_to_tag[i] for i in sorted(col._int_to_tag.keys())]

        start_idx = 0
        if offset is not None:
            off_tag = _key_tag(offset)
            for idx, t in enumerate(tags):
                if t == off_tag:
                    start_idx = idx
                    break

        page = tags[start_idx : start_idx + int(limit)]
        next_off = _untag_key(tags[start_idx + int(limit)]) if (start_idx + int(limit)) < len(tags) else None
        records = []
        for tag in page:
            iid = col._tag_to_int[tag]
            payload = dict(col._payloads.get(tag, {})) if with_payload else None
            vec = np.asarray(col._index.get_vector(iid), dtype=np.float32).tolist() if with_vectors else None
            records.append(Record(id=_untag_key(tag), payload=payload, vector=vec))
        return records, next_off

    def delete(self, collection_name: str, points_selector, wait: bool = True):
        col = self._get(collection_name)
        if isinstance(points_selector, PointIdsList):
            targets = [_key_tag(pid) for pid in points_selector.points]
        elif isinstance(points_selector, FilterSelector):
            hl_f = _compile_filter(points_selector.filter)
            if hl_f is None or len(col._index) == 0:
                targets = []
            else:
                n = len(col._index)
                matched, _ = col._index.search(np.zeros(col.params.size, dtype=np.float32), k=n, ef=max(n, 64), filter=hl_f)
                targets = [col._int_to_tag[int(i)] for i in matched if int(i) in col._int_to_tag]
        elif isinstance(points_selector, Filter):
            return self.delete(collection_name, FilterSelector(filter=points_selector), wait=wait)
        else:
            targets = [_key_tag(pid) for pid in points_selector]

        for tag in targets:
            iid = col._tag_to_int.pop(tag, None)
            if iid is not None:
                col._int_to_tag.pop(iid, None)
                col._index.remove(iid)
            col._payloads.pop(tag, None)
        col._save()
        return {"status": "completed"}

    def set_payload(self, collection_name: str, payload: Mapping[str, Any], points: Sequence[Union[int, str]], wait: bool = True):
        col = self._get(collection_name)
        updated = []
        for pid in points:
            tag = _key_tag(pid)
            if tag not in col._tag_to_int:
                continue
            iid = col._tag_to_int[tag]
            merged = dict(col._payloads.get(tag, {}))
            merged.update(payload)
            col._payloads[tag] = merged
            col._index.set_metadata(iid, merged)
            updated.append(merged)
        col._maybe_index_fields(updated)
        col._save()
        return {"status": "completed"}

    def delete_payload(self, collection_name: str, keys: Sequence[str], points: Sequence[Union[int, str]], wait: bool = True):
        col = self._get(collection_name)
        for pid in points:
            tag = _key_tag(pid)
            if tag not in col._tag_to_int:
                continue
            iid = col._tag_to_int[tag]
            merged = dict(col._payloads.get(tag, {}))
            for k in keys:
                merged.pop(k, None)
            col._payloads[tag] = merged
            col._index.set_metadata(iid, merged)
        col._save()
        return {"status": "completed"}
