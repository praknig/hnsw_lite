"""hnsw_lite_lib: the Python package of hnsw-lite, vector search with metadata filters, hybrid (dense + BM25) search,
durability and automatic maintenance.

    import hnsw_lite_lib as hl

    docs = hl.Collection(dim=384, path="docs.db")           # durable; omit path for in memory
    docs.upsert(1, vector=embedding, text="the text", metadata={"lang": "en"})
    hits = docs.search(vector=query_embedding, text="what the user typed", k=10, filter={"lang": "en"})

Vectors are NumPy arrays (any float dtype; converted to float32) or anything
NumPy accepts. Metadata values are int, float, bool, str, or lists of str (tags).
pandas is optional: upsert_dataframe() and search(..., as_dataframe=True) use it.
"""
from __future__ import annotations

import json
import math
import threading
import weakref
from typing import Iterator, Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np

from . import _core
from ._core import format_date, identify, now_ms, parse_date  # noqa: F401  (re-exported)
from ._core import (  # noqa: F401  (re-exported)
    Cancelled,
    Codec,
    CollectionOptions,
    Durability,
    DurableOptions,
    FieldType,
    Filter,
    FlatIndex,
    Fusion,
    HnswIndex,
    HnswParams,
    IvfParams,
    Maintenance,
    MaintenancePolicy,
    Metric,
    MISSING_ID,
    MultiVectorIndex,
    OriginalsKind,
    Preset,
    QuantizationParams,
    Strategy,
    VectorField,
    FormatError,
    maxsim,
    maxsim_distance,
)

__all__ = ["identify",
           "to_ms", "parse_date", "format_date", "now_ms",
           "Collection", "HnswIndex", "FlatIndex", "Filter", "Metric", "Preset", "Fusion", "Durability", "Maintenance", "Strategy",
           "FieldType", "Codec", "HnswParams", "QuantizationParams", "IvfParams", "DurableOptions", "MaintenancePolicy",
           "CollectionOptions", "FormatError", "Cancelled", "MISSING_ID", "MultiVectorIndex", "OriginalsKind", "VectorField", "maxsim",
           "maxsim_distance", "Metrics", "EventLog", "Tenant", "Server", "bits_from_bytes", "as_filter",
           ]
__version__ = "0.4.1"

# ---------------------------------------------------------------- names

_METRICS = {"l2": Metric.L2, "euclidean": Metric.L2, "ip": Metric.INNER_PRODUCT, "inner_product": Metric.INNER_PRODUCT,
            "dot": Metric.INNER_PRODUCT, "cosine": Metric.COSINE, "l1": Metric.L1, "manhattan": Metric.L1, "hamming": Metric.HAMMING}
_PRESETS = {"balanced": Preset.BALANCED, "high_recall": Preset.HIGH_RECALL, "low_memory": Preset.LOW_MEMORY}
_DURABILITY = {"buffered": Durability.BUFFERED, "grouped": Durability.GROUPED, "synced": Durability.SYNCED}
_MAINTENANCE = {"manual": Maintenance.MANUAL, "background": Maintenance.BACKGROUND}
_FUSION = {"rrf": Fusion.RRF, "weighted": Fusion.WEIGHTED}
_FIELD_TYPES = {"int": FieldType.INT, int: FieldType.INT, "float": FieldType.FLOAT, float: FieldType.FLOAT, "bool": FieldType.BOOL,
                bool: FieldType.BOOL, "keyword": FieldType.KEYWORD, "str": FieldType.KEYWORD, str: FieldType.KEYWORD, "tags": FieldType.TAGS,
                list: FieldType.TAGS}


def _choose(value, table: Mapping, what: str):
    if isinstance(value, str):
        try:
            return table[value.lower()]
        except KeyError:
            raise ValueError(f"unknown {what} {value!r}; expected one of {sorted(k for k in table if isinstance(k, str))}") from None
    return value


def _schema(schema: Optional[Mapping[str, Any]]):
    if schema is None:
        return None
    out = {name: _choose(t, _FIELD_TYPES, "field type") if isinstance(t, str) else _FIELD_TYPES.get(t, t) for name, t in schema.items()}
    for name, t in out.items():
        if not isinstance(t, FieldType):
            raise TypeError(f"schema[{name!r}]: expected a FieldType, its name, or int, float, bool, str or list")
    return out


def to_ms(value) -> int:
    """A date as milliseconds since 1970 (UTC), the form dates are stored and
    compared in: from a datetime (naive ones are taken as UTC), a date (midnight
    UTC), an ISO 8601 string, a pandas Timestamp, a NumPy datetime64, or a number
    (returned as an int)."""
    import datetime as _dt
    if isinstance(value, bool):
        raise TypeError("to_ms: expected a date, not a bool")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(round(float(value)))
    if isinstance(value, str):
        return parse_date(value)
    if isinstance(value, np.datetime64):
        return int(value.astype("datetime64[ms]").astype(np.int64))
    if hasattr(value, "to_pydatetime"):  # pandas Timestamp
        value = value.to_pydatetime()
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_dt.timezone.utc)
        return int(round(value.timestamp() * 1000))
    if isinstance(value, _dt.date):
        return int(_dt.datetime(value.year, value.month, value.day, tzinfo=_dt.timezone.utc).timestamp() * 1000)
    raise TypeError(f"to_ms: expected a date, got {type(value).__name__}")


def _is_date(value) -> bool:
    import datetime as _dt
    return isinstance(value, (_dt.date, np.datetime64)) or hasattr(value, "to_pydatetime")


_HALF_LIFE_UNITS = {"half_life": 1, "half_life_seconds": 1000, "half_life_minutes": 60000, "half_life_hours": 3600000, "half_life_days": 86400000}


def _modifiers(spec):
    """The canonical form of a modifiers specification (see Collection.search)."""
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise TypeError("modifiers: expected a dict")
    unknown = set(spec) - {"decay", "multiply", "boost", "pool"}
    if unknown:
        raise ValueError(f"modifiers: unknown keys {sorted(unknown)}; expected decay, multiply, boost, pool")
    def many(x, one):  # one rule, or a list of them
        return [] if x is None else [x] if one(x) else list(x)
    def one_boost(b):
        return isinstance(b, Mapping) or (isinstance(b, tuple) and len(b) == 2 and isinstance(b[1], (int, float)))
    out = {"decays": [], "multipliers": [], "boosts": []}
    for d in many(spec.get("decay"), lambda x: isinstance(x, Mapping)):
        units = [k for k in _HALF_LIFE_UNITS if k in d]
        if len(units) != 1:
            raise ValueError("modifiers: a decay needs exactly one of " + ", ".join(_HALF_LIFE_UNITS))
        unknown = set(d) - {"field", "origin", "shape", "missing", "floor"} - set(_HALF_LIFE_UNITS)
        if unknown or "field" not in d:
            raise ValueError(f"modifiers: a decay takes field, origin, shape, missing, floor and a half-life (unknown: {sorted(unknown)})")
        shape = d.get("shape", "exponential")
        if shape not in ("exponential", "linear"):
            raise ValueError("modifiers: a decay's shape is 'exponential' or 'linear'")
        out["decays"].append({"field": d["field"], "origin": float(to_ms(d["origin"])) if "origin" in d else float(now_ms()),
                              "half_life": float(d[units[0]]) * _HALF_LIFE_UNITS[units[0]], "shape": shape,
                              "missing": float(d.get("missing", 1.0)), "floor": float(d.get("floor", 0.0))})
    for m in many(spec.get("multiply"), lambda x: isinstance(x, (str, Mapping))):
        m = {"field": m} if isinstance(m, str) else dict(m)
        unknown = set(m) - {"field", "missing", "min", "max"}
        if unknown or "field" not in m:
            raise ValueError(f"modifiers: a multiplier takes field, missing, min, max (unknown: {sorted(unknown)})")
        out["multipliers"].append({"field": m["field"], "missing": float(m.get("missing", 1.0)), "min": float(m.get("min", 0.0)),
                                   "max": float(m.get("max", float("inf")))})
    for b in many(spec.get("boost"), one_boost):
        if isinstance(b, Mapping):
            when, bonus = b.get("when"), b.get("bonus")
        else:
            when, bonus = b
        out["boosts"].append({"when": as_filter(when), "bonus": float(bonus)})
    if "pool" in spec:
        out["pool"] = int(spec["pool"])
    return out


def _filter_value(v):
    return to_ms(v) if _is_date(v) else v


def _filter_values(v, op: str) -> list:
    if isinstance(v, (str, bytes, Mapping)) or not hasattr(v, "__iter__"):
        raise TypeError(f"filter: {op} takes a list")
    return [_filter_value(x) for x in v]


def _tags(v, op: str) -> list:
    out = [v] if isinstance(v, str) and op == "$has" else _filter_values(v, op)
    if not all(isinstance(x, str) for x in out):
        raise TypeError(f"filter: {op} takes strings (tags)")
    return out


_FIELD_OPERATORS = {
    "$eq": lambda f, v: Filter.eq(f, _filter_value(v)),
    "$ne": lambda f, v: Filter.ne(f, _filter_value(v)),
    "$gt": lambda f, v: Filter.gt(f, _filter_value(v)),
    "$gte": lambda f, v: Filter.ge(f, _filter_value(v)),
    "$lt": lambda f, v: Filter.lt(f, _filter_value(v)),
    "$lte": lambda f, v: Filter.le(f, _filter_value(v)),
    "$in": lambda f, v: Filter.in_(f, _filter_values(v, "$in")),
    "$nin": lambda f, v: Filter.exists(f) & ~Filter.in_(f, _filter_values(v, "$nin")),
    "$has": lambda f, v: Filter.has_all_tags(f, _tags(v, "$has")),
    "$has_any": lambda f, v: Filter.has_any_tag(f, _tags(v, "$has_any")),
    "$has_all": lambda f, v: Filter.has_all_tags(f, _tags(v, "$has_all")),
}


def _field_filter(field: str, value) -> Filter:
    if isinstance(value, Mapping):
        if not value:
            raise ValueError(f"filter: {field!r} has no condition")
        out = None
        for op, v in value.items():
            if op == "$exists":
                if not isinstance(v, (bool, np.bool_)):
                    raise TypeError("filter: $exists takes True or False")
                part = Filter.exists(field) if v else ~Filter.exists(field)
            elif op in _FIELD_OPERATORS:
                part = _FIELD_OPERATORS[op](field, v)
            else:
                raise ValueError(f"filter: unknown operator {op!r} for {field!r}; expected $exists or one of {sorted(_FIELD_OPERATORS)}")
            out = part if out is None else out & part
        return out
    if value is None:
        raise TypeError(f"filter: {field!r} is None; {{'$exists': False}} finds documents without a value")
    if isinstance(value, (list, tuple, set, frozenset)):
        return Filter.in_(field, [_filter_value(v) for v in value])
    return Filter.eq(field, _filter_value(value))


def as_filter(f: Union[None, Filter, Mapping[str, Any]]) -> Optional[Filter]:
    """A Filter from a Filter, None, or a dict, all of whose entries must hold:

        {"lang": "en", "year": [2023, 2024]}               equal; one of these
        {"year": {"$gte": 2020, "$lt": 2025}}              $eq $ne $gt $gte $lt $lte $in $nin
        {"lang": {"$exists": False}}                       has no value
        {"labels": {"$has": "new"}}                        tags; also $has_any, $has_all
        {"$or": [{...}, {...}]}                            also $and, and {"$not": {...}}

    Dates (datetime, date, NumPy datetime64, pandas Timestamp) are compared as to_ms() stores them."""
    if f is None or isinstance(f, Filter):
        return f
    if isinstance(f, Mapping):
        out = None
        for field, value in f.items():
            if field in ("$and", "$or"):
                if isinstance(value, (str, Mapping)) or not hasattr(value, "__iter__"):
                    raise TypeError(f"filter: {field} takes a list of filters")
                parts = [as_filter(v) for v in value]
                if not parts or any(p is None for p in parts):
                    raise ValueError(f"filter: {field} needs at least one filter, and none may be None")
                part = parts[0]
                for p in parts[1:]:
                    part = part & p if field == "$and" else part | p
            elif field == "$not":
                inner = as_filter(value)
                if inner is None:
                    raise ValueError("filter: $not needs a filter")
                part = ~inner
            elif isinstance(field, str) and field.startswith("$"):
                raise ValueError(f"filter: unknown operator {field!r}; expected $and, $or or $not")
            else:
                part = _field_filter(field, value)
            out = part if out is None else out & part
        return out if out is not None else Filter.all()
    raise TypeError("filter: expected a Filter, a dict or None")


def _missing(value) -> bool:
    """None, NaN, pd.NA and NaT: no value (dropped from metadata)."""
    if value is None:
        return True
    try:
        import pandas as pd  # noqa: F401
        if value is pd.NA or value is pd.NaT:
            return True
    except ImportError:
        pass
    return isinstance(value, float) and math.isnan(value) or (isinstance(value, np.floating) and np.isnan(value))


def _ids(ids) -> np.ndarray:
    """IDs as uint64, checked first: casting a negative NumPy integer to an unsigned
    type would wrap it around silently."""
    a = np.asarray(ids)
    if a.size == 0:
        return np.zeros(0, dtype=np.uint64)
    if a.dtype.kind in "fO" and not hasattr(ids, "dtype"):
        # NumPy has no type for a list with integers on both sides of 2^63 (ids of string
        # keys are) and makes them floats, or objects.
        whole = [_id(i) for i in ids]
        if max(whole) >= 1 << 64:
            raise ValueError("ids must be below 2^64")
        return np.array(whole, dtype=np.uint64)
    if a.dtype.kind not in "iu" or a.dtype == np.bool_:
        raise TypeError(f"ids: expected integers, got {a.dtype}")
    if a.dtype.kind == "i" and (a < 0).any():
        raise ValueError("ids must be non-negative")
    return a.astype(np.uint64).reshape(-1)


def _id(id) -> int:
    if isinstance(id, (bool, np.bool_)) or not isinstance(id, (int, np.integer)):
        raise TypeError(f"id: expected an integer, got {type(id).__name__}")
    if id < 0:
        raise ValueError("ids must be non-negative")
    return int(id)


def _clean(md: Optional[Mapping[str, Any]]) -> Optional[dict]:
    """Metadata from a pandas row: NumPy scalars as Python values, missing values dropped."""
    if md is None:
        return None
    out = {}
    for k, v in md.items():
        if isinstance(v, np.ndarray):
            v = v.tolist()
        if _is_date(v) and not _missing(v):
            out[str(k)] = to_ms(v)
            continue
        if isinstance(v, (list, tuple, set)):
            out[str(k)] = [str(x) for x in v]
        elif not _missing(v):
            out[str(k)] = v.item() if isinstance(v, np.generic) else v
    return out


def _changes(md: Mapping[str, Any]) -> dict:
    """Changes to metadata: as _clean(), but None stays: it clears the field."""
    if not isinstance(md, Mapping):
        raise TypeError("metadata: expected a dict")
    out = _clean(md)
    out.update({str(k): None for k, v in md.items() if v is None})
    return out


# ---------------------------------------------------------------- indexes

def _free_ids(index, n: int) -> np.ndarray:
    """`n` consecutive IDs the index does not hold, from its size on: after removals, or with
    IDs chosen by the caller, the size itself may be taken."""
    start = i = len(index)
    while i < start + n:
        if i in index:
            start = i + 1
        i += 1
    return np.arange(start, start + n, dtype=np.uint64)


_choosing = threading.Lock()
_choosers: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()  # index -> its lock for choosing IDs


def _add_choosing(self, vectors, metadata, threads: int) -> np.ndarray:
    """Adds vectors under free IDs. Of several threads doing so one chooses at a time; an ID
    that another one adds by number meanwhile is chosen again."""
    with _choosing:
        lock = _choosers.setdefault(self, threading.Lock())
    with lock:
        while True:
            ids = _free_ids(self, 1 if vectors.ndim == 1 else vectors.shape[0])
            try:
                self._add(ids, vectors, metadata, threads)
                return ids
            except ValueError:
                if not any(int(i) in self for i in ids):
                    raise


def _index_add(self, ids, vectors=None, metadata=None, threads: int = 0) -> Optional[np.ndarray]:
    """Adds one vector (an int id and a 1-D vector) or many (ids and a 2-D array).
    When ``vectors`` is omitted, ``ids`` is taken as the vectors, which get consecutive free
    IDs (0, 1, 2, ... in an index filled this way); these are returned.
    Everything is checked first: on any error nothing is added."""
    choose = vectors is None
    if choose:
        vectors = np.asarray(ids, dtype=np.float32)
        if vectors.ndim not in (1, 2):
            raise ValueError(f"vectors: expected a 1-D or 2-D array, got {vectors.ndim}-D")
        if vectors.ndim == 1 and isinstance(metadata, Mapping):
            metadata = [metadata]
    else:
        vectors = np.asarray(vectors, dtype=np.float32)
        if np.isscalar(ids) or isinstance(ids, (np.integer,)):
            ids = [_id(ids)]
            if metadata is not None and isinstance(metadata, Mapping):
                metadata = [metadata]
    if metadata is not None:
        metadata = [_clean(m) for m in metadata]
    if choose:
        return _add_choosing(self, vectors, metadata, threads)
    self._add(_ids(ids), vectors, metadata, threads)
    return None


HnswIndex.add = _index_add
FlatIndex.add = _index_add


def _hnsw_search(self, query, k: int = 10, ef: int = 64, filter=None, strategy=Strategy.AUTO, modifiers=None, diversity=None,
                 target_recall: Optional[float] = None, timeout: Optional[float] = None):
    """(ids, distances), closest first; with `modifiers` or `diversity` (see
    Collection.search), (ids, distances, scores), in the re-ranked order. `target_recall`
    (above 0, up to 1) chooses ef: enough to find that share of the true nearest on average
    (see tune_ef). `timeout` (seconds) ends the search with the best found so far."""
    return self._search(query, k, ef, as_filter(filter), strategy, _modifiers(modifiers), diversity, target_recall, timeout)


def _flat_search(self, query, k: int = 10, filter=None, modifiers=None, diversity=None, probes: int = 0,
                 timeout: Optional[float] = None):
    """(ids, distances), closest first; with `modifiers` or `diversity`, (ids, distances, scores).
    `probes`: inverted lists searched (IvfParams; 0: the index's setting)."""
    return self._search(query, k, as_filter(filter), _modifiers(modifiers), diversity, probes, timeout)


HnswIndex.search = _hnsw_search
FlatIndex.search = _flat_search


def _dated(md):
    """Metadata with its dates as to_ms() gives them and without missing values (None stays:
    set_metadata() clears the field). The rest is the C++ core's to check."""
    if not isinstance(md, Mapping):
        return md
    return {k: to_ms(v) if _is_date(v) and not _missing(v) else v for k, v in md.items() if v is None or not _missing(v)}


def _wrapped(cls) -> None:
    """The methods that take metadata or a filter, given the forms the rest of the module
    takes: dates and missing values in metadata, and dicts as filters."""
    upsert, update, remove_where, count_where = cls.upsert, cls.update, cls.remove_where, cls.count_where
    set_metadata, set_metadata_where, search_batch = cls.set_metadata, cls.set_metadata_where, cls.search_batch

    def _upsert(self, id, vector, metadata=None) -> bool:
        """Adds or replaces (keeping metadata unless given); True if added."""
        return upsert(self, id, vector, _dated(metadata))

    def _update(self, id, vector, metadata=None) -> bool:
        """Replaces a stored vector (keeping metadata unless given); False if not stored."""
        return update(self, id, vector, _dated(metadata))

    def _remove_where(self, filter) -> int:
        """Removes every vector matching filter; returns how many."""
        return remove_where(self, _needed(filter))

    def _count_where(self, filter) -> int:
        """How many vectors match filter."""
        return count_where(self, _needed(filter))

    def _set_metadata(self, id, metadata) -> bool:
        """Changes only the given fields; a value of None clears one. False if not stored."""
        return set_metadata(self, id, _dated(metadata))

    def _set_metadata_where(self, filter, changes) -> int:
        """As set_metadata(), for every vector matching filter; returns how many."""
        return set_metadata_where(self, _needed(filter), _dated(changes))

    if cls is HnswIndex:
        search_by_id = cls.search_by_id

        def _search_batch(self, queries, k: int = 10, ef: int = 64, filter=None, threads: int = 0, target_recall: Optional[float] = None):
            """(ids, distances) of every query, each of shape (queries, k)."""
            return search_batch(self, queries, k, ef, as_filter(filter), threads, target_recall)

        def _search_by_id(self, id, k: int = 10, ef: int = 64, filter=None):
            """The nearest to a stored vector, itself left out; None if it is not stored."""
            return search_by_id(self, id, k, ef, as_filter(filter))
        cls.search_by_id = _search_by_id
        _search_by_id.__name__ = "search_by_id"
    else:
        def _search_batch(self, queries, k: int = 10, filter=None, threads: int = 0):
            """(ids, distances) of every query, each of shape (queries, k)."""
            return search_batch(self, queries, k, as_filter(filter), threads)
    for method in (_upsert, _update, _remove_where, _count_where, _set_metadata, _set_metadata_where, _search_batch):
        method.__name__ = method.__name__[1:]
        setattr(cls, method.__name__, method)


def _needed(filter) -> Filter:
    if filter is None:  # never "everything" by accident
        raise TypeError("filter: expected a Filter or a dict (Filter.all() for everything)")
    return as_filter(filter)


_wrapped(HnswIndex)
_wrapped(FlatIndex)


def _facet_fields(fields):
    """The requests, refusing a field asked for twice (results are keyed by field)."""
    if isinstance(fields, (str, bytes)):
        raise TypeError("facets: give a list of fields (or dicts), not one string")
    fields = list(fields)
    names = [f if isinstance(f, str) else f.get("field") if isinstance(f, dict) else None for f in fields]
    seen = set()
    for n in names:
        if n is not None and n in seen:
            raise ValueError(f"facets: field {n!r} asked for twice (results are keyed by field)")
        seen.add(n)
    return fields


def _index_facets(self, fields, *, filter=None, ids=None) -> dict:
    """How many vectors hold each value of metadata fields: over every vector, those
    matching filter, or those with the given ids (such as search hits). Each field is a
    name, or a dict {"field", "limit" (10; 0: all), "ranges" (numeric boundaries),
    "distinct" (bool)}. Returns {field: {"total", "missing", "values": [(value, count)],
    "other", "buckets": [{"from", "to", "count"}], "distinct"}}."""
    fields = _facet_fields(fields)
    if ids is not None:
        if filter is not None:
            raise ValueError("facets: give filter or ids, not both")
        return self._facets_for(ids, fields)
    return self._facets(fields, as_filter(filter))


HnswIndex.facets = _index_facets
FlatIndex.facets = _index_facets


def bits_from_bytes(packed) -> np.ndarray:
    """Vectors of 0s and 1s for Metric.HAMMING from embeddings packed eight to a byte (uint8
    arrays, as binary embedding models give): shape (n, bytes) becomes (n, 8 * bytes)."""
    a = np.asarray(packed)
    if a.dtype == np.int8:  # some models give signed bytes, offset by 128
        raise TypeError("bits_from_bytes: expected uint8; for signed bytes, (a.astype(np.int16) + 128).astype(np.uint8)")
    if a.dtype != np.uint8:
        raise TypeError(f"bits_from_bytes: expected uint8, got {a.dtype}")
    return np.unpackbits(a, axis=-1).astype(np.float32)


def _multi_add(self, ids, vectors, threads: int = 0) -> None:
    """Adds a document (an int id and its vectors, an array (n, dim)) or many (ids and a list
    of such arrays), on several threads. On any error nothing is added."""
    if np.isscalar(ids):
        self._add(_id(ids), vectors)
    else:
        self._add_many(_ids(ids), vectors, threads)


MultiVectorIndex.add = _multi_add


# ---------------------------------------------------------------- observability

class Metrics:
    """Counters and histograms of what indexes and collections do (observe(metrics)), in the
    formats of Prometheus and OpenTelemetry. One can serve several; names tell them apart."""

    def __init__(self) -> None:
        self._m = _core._Metrics()

    def _observer(self):
        return _core._MetricsObserver(self._m)

    def prometheus(self) -> str:
        """Everything, as text/plain; version=0.0.4, for a /metrics page."""
        return self._m.prometheus()

    def otlp_json(self, resource: Optional[Mapping[str, str]] = None) -> str:
        """Everything, as an OpenTelemetry export request in JSON (POST it to /v1/metrics)."""
        return self._m.otlp_json(list((resource or {}).items()))

    def value(self, name: str, **labels: str) -> float:
        """A counter or gauge, or how many values a histogram counted: 0 if there is none."""
        return self._m.value(name, list(labels.items()))

    def quantile(self, name: str, q: float, **labels: str) -> float:
        """The value below which the share q of a histogram's values lie (an estimate); NaN if it has none."""
        return self._m.quantile(name, list(labels.items()), q)

    def add(self, name: str, amount: float = 1.0, **labels: str) -> None:
        """Adds to a counter of your own."""
        self._m.add(name, list(labels.items()), amount)

    def set(self, name: str, value: float, **labels: str) -> None:
        """Sets a gauge of your own."""
        self._m.set(name, list(labels.items()), value)

    def clear(self) -> None:
        self._m.clear()


class EventLog:
    """Searches that were slow, stopped or failed, and what else is worth a line (batches,
    rebuilds, checkpoints), kept until drain() takes them: the newest `capacity`."""

    def __init__(self, *, slow_search_ms: float = 100, slow_change_ms: float = 100, capacity: int = 1000) -> None:
        self._log = _core._EventLog(slow_search_ms, slow_change_ms, capacity)

    def _observer(self):
        return self._log

    def drain(self) -> list:
        """What there is since the last call, oldest first, as dicts."""
        return [json.loads(line) for line in self._log.drain()]

    @property
    def dropped(self) -> int:
        """How many were lost because nobody took them in time."""
        return self._log.dropped


def _observe(core, observers, name: str, recall_every: int) -> None:
    if len(observers) == 1 and observers[0] is None:
        observers = ()
    if not all(isinstance(o, (Metrics, EventLog)) for o in observers):
        raise TypeError("observe: expected Metrics and EventLog objects")
    if isinstance(recall_every, bool) or not isinstance(recall_every, int) or recall_every < 0:
        raise ValueError("observe: recall_every must be a whole number >= 0")
    each = [o._observer() for o in observers]
    core._observe(None if not each else each[0] if len(each) == 1 else _core._ObserverList(each), name, recall_every)


def _index_observe(self, *observers, name: str = "", recall_every: int = 0) -> None:
    """As Collection.observe(); every recall_every-th search also has its recall measured,
    against an exact scan (0: none)."""
    _observe(self, observers, name, recall_every)


HnswIndex.observe = _index_observe
FlatIndex.observe = _index_observe
MultiVectorIndex.observe = _index_observe


# ---------------------------------------------------------------- Collection

def _vector_fields(spec) -> list:
    if isinstance(spec, Mapping):
        spec = [v if isinstance(v, VectorField) else {"name": k, **({"dim": v} if isinstance(v, (int, np.integer)) else v)} for k, v in spec.items()]
    out = []
    for v in spec:
        if not isinstance(v, VectorField):
            unknown = set(v) - {"name", "dim", "metric", "multi", "hnsw"}
            if unknown or "name" not in v or "dim" not in v:
                raise ValueError(f"vectors: each takes name, dim, metric, multi and hnsw (unknown: {sorted(unknown)})")
            v = VectorField(v["name"], int(v["dim"]), _choose(v.get("metric", "cosine"), _METRICS, "metric"), bool(v.get("multi", False)), v.get("hnsw") or HnswParams())
        out.append(v)
    return out


def _ttl_ms(default_ttl) -> int:
    """A default lifetime (seconds, or a timedelta) in milliseconds; 0 for none."""
    if default_ttl is None:
        return 0
    seconds = default_ttl.total_seconds() if hasattr(default_ttl, "total_seconds") else float(default_ttl)
    if seconds <= 0:
        raise ValueError("default_ttl must be positive")
    return int(round(seconds * 1000))


class _Documents:
    """What a Collection and one tenant's part of it (Collection.tenant) have in common."""

    _core: Any  # the C++ object the calls go to
    _settings: CollectionOptions

    def _fields(self) -> list:
        return self._settings.vectors

    def __len__(self) -> int:
        return len(self._core)

    def __contains__(self, id) -> bool:
        return id in self._core

    # -- changes
    @staticmethod
    def _key(id):
        return id if isinstance(id, str) else _id(id)

    def add(self, id, vector=None, text: Optional[str] = None, sparse=None, metadata: Optional[Mapping[str, Any]] = None,
            expires_at=None, vectors: Optional[Mapping[str, Any]] = None) -> None:
        """Adds a document; ValueError if the id (or string key) exists or a part is
        invalid. expires_at (with ttl): a date, ISO string or milliseconds since 1970.
        vectors: named ones, {name: vector}, or an array (n, dim) for a multi one."""
        self._core.add(self._key(id), vector, text, sparse, _clean(metadata), None if expires_at is None else to_ms(expires_at),
                               None if vectors is None else dict(vectors))

    def upsert(self, id, vector=None, text: Optional[str] = None, sparse=None, metadata: Optional[Mapping[str, Any]] = None,
               expires_at=None, vectors: Optional[Mapping[str, Any]] = None) -> bool:
        """Adds or replaces the whole document (parts left out are removed); True if added."""
        return self._core.upsert(self._key(id), vector, text, sparse, _clean(metadata), None if expires_at is None else to_ms(expires_at),
                               None if vectors is None else dict(vectors))

    def upsert_many(self, ids: Sequence, vectors=None, texts: Optional[Iterable[Optional[str]]] = None,
                    sparse: Optional[Iterable] = None, metadata: Optional[Iterable[Mapping[str, Any]]] = None, expires_at=None,
                    named: Optional[Mapping[str, Iterable]] = None) -> int:
        """Upserts many documents: ids, a 2-D array of vectors, and lists of texts,
        sparse vectors and metadata dicts (each optional, one entry per id). `named`: the
        named vectors, {name: an array (n, dim), or a list with one entry (or None) per id}.
        Returns how many were added."""
        if metadata is not None:
            metadata = [_clean(m) for m in metadata]
        if vectors is not None:
            vectors = np.asarray(vectors, dtype=np.float32)
        ids = list(ids) if not isinstance(ids, np.ndarray) else ids
        if named is not None:
            columns = {n: v if isinstance(v, np.ndarray) else list(v) for n, v in named.items()}
            for n, v in columns.items():
                if len(v) != len(ids):
                    raise ValueError(f"upsert_many: named[{n!r}] has {len(v)} entries for {len(ids)} ids")
            named = [{n: v[i] for n, v in columns.items() if v[i] is not None} for i in range(len(ids))]
        expires = None if expires_at is None else [None if _missing(e) else to_ms(e) for e in expires_at]
        if len(ids) and isinstance(ids[0], str):  # string keys
            return self._core._upsert_many_keyed([str(i) for i in ids], vectors, texts, sparse, metadata, expires, named)
        if expires is not None:  # expiry times with numeric ids: one document at a time
            texts = list(texts) if texts is not None else None
            sparse = list(sparse) if sparse is not None else None
            if vectors is not None and vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            for what, given in (("vectors", vectors), ("texts", texts), ("sparse vectors", sparse), ("metadata", metadata), ("expiry times", expires)):
                if given is not None and len(given) != len(ids):
                    raise ValueError(f"upsert_many: {len(given)} {what} for {len(ids)} ids")
            added = 0
            for i, id in enumerate(_ids(ids)):
                added += self._core.upsert(int(id), None if vectors is None else vectors[i], None if texts is None else texts[i],
                                           None if sparse is None else sparse[i], None if metadata is None else metadata[i], expires[i],
                                           None if named is None else named[i])
            return added
        return self._core._upsert_many(_ids(ids), vectors, texts, sparse, metadata, named)

    def upsert_dataframe(self, df, *, id_column: Optional[str] = None, vector_column: Optional[str] = None,
                         text_column: Optional[str] = None, sparse_column: Optional[str] = None,
                         metadata_columns: Optional[Sequence[str]] = None, expires_column: Optional[str] = None,
                         vectors_column: Optional[str] = None) -> int:
        """Upserts the rows of a pandas DataFrame. IDs come from id_column, or the
        index; vector_column holds arrays or lists (one vector per row), vectors_column dicts
        of named ones, as to_pandas() writes them; every other
        column becomes metadata unless metadata_columns says which. Missing values
        (NaN, None, pd.NA) are left out of a row's metadata. Returns how many were added."""
        ids = df[id_column].to_numpy() if id_column is not None else df.index.to_numpy()
        used = {c for c in (id_column, vector_column, vectors_column, text_column, sparse_column, expires_column) if c is not None}
        cols = list(metadata_columns) if metadata_columns is not None else [c for c in df.columns if c not in used]
        vectors = [None if _missing(v) else np.asarray(v, dtype=np.float32) for v in df[vector_column]] if vector_column is not None else None
        texts = [None if _missing(t) else str(t) for t in df[text_column]] if text_column is not None else None
        sparse = list(df[sparse_column]) if sparse_column is not None else None
        metadata = df[cols].to_dict("records") if cols else None
        expires = list(df[expires_column]) if expires_column is not None else None
        if ids.dtype == object:
            ids = [str(i) for i in ids]
        named = None
        if vectors_column is not None:
            rows = [v if isinstance(v, Mapping) else {} for v in df[vectors_column]]
            named = {f.name: [r.get(f.name) for r in rows] for f in self._fields()}
        return self._upsert_rows(ids, vectors, texts, sparse, metadata, expires, named)

    def _upsert_rows(self, ids, vectors, texts, sparse, metadata, expires, named) -> int:
        """upsert_many() with None for the vector of a row that has none: those with one
        together, then the others."""
        if vectors is None or not len(ids):
            return self.upsert_many(ids, None, texts, sparse, metadata, expires, named)
        added = 0
        for want in (True, False):
            rows = [i for i, v in enumerate(vectors) if (v is not None) == want]
            if rows:
                sub = lambda xs: None if xs is None else [xs[i] for i in rows]
                added += self.upsert_many(sub(ids), np.stack(sub(vectors)) if want else None, sub(texts), sub(sparse), sub(metadata),
                                          sub(expires), None if named is None else {n: sub(v) for n, v in named.items()})
        return added

    def remove(self, ids) -> int:
        """Removes one id (or string key) or many; returns how many were stored."""
        if isinstance(ids, str):
            return int(self._core._remove_key(ids))
        if not np.isscalar(ids) and len(ids) and isinstance(next(iter(ids)), str):
            return sum(int(self._core._remove_key(k)) for k in ids)
        return self._core.remove(_ids(ids) if not np.isscalar(ids) else _id(ids))

    def remove_where(self, filter) -> int:
        return self._core.remove_where(as_filter(filter))

    # -- facets and payload indexes
    def facets(self, fields, *, filter=None, ids=None) -> dict:
        """How many documents hold each value of metadata fields, over every document,
        those matching filter, or those with the given ids (such as search hits); expired
        documents are never counted. See HnswIndex.facets for the requests and results."""
        fields = _facet_fields(fields)
        if ids is not None:
            if filter is not None:
                raise ValueError("facets: give filter or ids, not both")
            return self._core.facets_for(ids, fields)
        return self._core.facets(fields, as_filter(filter))

    # -- reading everything
    def scan(self, *, filter=None, limit: int = 100, after: Optional[int] = None, with_vectors: bool = True,
             with_text: bool = True, with_metadata: bool = True) -> tuple:
        """One page of documents in ascending ID order: (documents, next). Each document is
        a dict as from get(). Pass next as after for the following page; it is None on the
        last one. Expired documents are left out; changes between pages never repeat or
        skip a document that stays stored."""
        return self._core.scan(as_filter(filter), limit, after, with_vectors, with_text, with_metadata, self._fields() if with_vectors else [])

    def documents(self, *, filter=None, batch: int = 1000, with_vectors: bool = True, with_text: bool = True,
                  with_metadata: bool = True) -> Iterator[dict]:
        """Every document (or those matching filter), in ascending ID order, read batch
        documents at a time: a page per call to the collection, so memory stays bounded."""
        after = None
        while True:
            docs, after = self.scan(filter=filter, limit=batch, after=after, with_vectors=with_vectors,
                                    with_text=with_text, with_metadata=with_metadata)
            yield from docs
            if after is None:
                return

    # -- Arrow and Parquet
    def _arrow_schema(self, with_vectors: bool, with_text: bool, with_metadata: bool):
        pa = _pyarrow()
        options = self._settings
        fields = [pa.field("id", pa.uint64(), nullable=False)]
        if options.string_ids:
            fields.append(pa.field("key", pa.string()))
        if options.ttl_enabled:
            fields.append(pa.field("expires_at", pa.int64()))  # ms since 1970 UTC, as to_pandas()
        if with_vectors and options.dim:
            fields.append(pa.field("vector", pa.list_(pa.float32(), options.dim)))
        if with_vectors and options.sparse:
            fields.append(pa.field("sparse", pa.struct([("indices", pa.list_(pa.uint32())), ("values", pa.list_(pa.float32()))])))
        if with_vectors and options.vectors:
            one = lambda f: pa.list_(pa.float32(), f.dim)
            fields.append(pa.field("vectors", pa.struct([(f.name, pa.list_(one(f)) if f.multi else one(f)) for f in options.vectors])))
        if with_text and options.text:
            fields.append(pa.field("text", pa.string()))
        meta = []
        if with_metadata:
            kinds = {"int": pa.int64(), "float": pa.float64(), "bool": pa.bool_(), "keyword": pa.string(), "tags": pa.list_(pa.string())}
            taken = {f.name for f in fields} | {"id", "key", "expires_at", "vector", "sparse", "vectors", "text"}  # upsert_arrow() reads these as its own
            for name, kind in self.schema().items():
                column = name if name not in taken else f"metadata_{name}"  # upsert_arrow() renames them back
                fields.append(pa.field(column, kinds[kind]))
                meta.append((name, column))
        return pa.schema(fields), meta

    def arrow_batches(self, *, filter=None, with_vectors: bool = True, with_text: bool = True, with_metadata: bool = True,
                      batch: int = 10000):
        """The documents as pyarrow RecordBatches of up to `batch` rows, one schema for all:
        "id", "key" and "expires_at" when used, "vector" (fixed-size list of float32) and
        "sparse" (struct of indices and values) for the sides the collection has, "text",
        then one column per metadata field (metadata_<name> for one named as any of these). Memory
        stays bounded by `batch`."""
        pa = _pyarrow()
        schema, meta = self._arrow_schema(with_vectors, with_text, with_metadata)
        dim = self._settings.dim
        rows = []

        def emit(rows):
            cols = []
            for field in schema:
                n = field.name
                if n == "vector":
                    missing = np.array([r.get("vector") is None for r in rows])
                    flat = np.zeros((len(rows), dim), dtype=np.float32)
                    for i, r in enumerate(rows):
                        if not missing[i]:
                            flat[i] = r["vector"]
                    cols.append(pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel()), dim, mask=pa.array(missing)))
                elif n == "sparse":  # documents() gives {index: weight}: the struct holds them as two lists
                    cols.append(pa.array([None if r.get("sparse") is None else {"indices": list(r["sparse"].keys()), "values": list(r["sparse"].values())}
                                          for r in rows], type=field.type))
                elif n == "vectors":
                    cols.append(pa.array([{k: v.tolist() for k, v in r["vectors"].items()} for r in rows], type=field.type))
                elif n in ("id", "key", "expires_at", "text"):
                    cols.append(pa.array([r.get(n) for r in rows], type=field.type))
                else:
                    source = next(s for s, c in meta if c == n)
                    cols.append(pa.array([(r.get("metadata") or {}).get(source) for r in rows], type=field.type))
            return pa.RecordBatch.from_arrays(cols, schema=schema)

        for doc in self.documents(filter=filter, batch=batch, with_vectors=with_vectors, with_text=with_text, with_metadata=with_metadata):
            rows.append(doc)
            if len(rows) == batch:
                yield emit(rows)
                rows = []
        if rows:
            yield emit(rows)

    def to_arrow(self, **options):
        """The documents as one pyarrow Table (see arrow_batches for the columns)."""
        pa = _pyarrow()
        schema, _ = self._arrow_schema(options.get("with_vectors", True), options.get("with_text", True), options.get("with_metadata", True))
        return pa.Table.from_batches(list(self.arrow_batches(**options)), schema=schema)

    def write_parquet(self, path, *, compression: str = "zstd", **options) -> int:
        """Writes the documents to a Parquet file, batch by batch (bounded memory); returns
        how many were written. Read it back with upsert_parquet()."""
        pa = _pyarrow()
        import pyarrow.parquet as pq
        schema, _ = self._arrow_schema(options.get("with_vectors", True), options.get("with_text", True), options.get("with_metadata", True))
        written = 0
        with pq.ParquetWriter(str(path), schema, compression=compression) as w:
            for b in self.arrow_batches(**options):
                w.write_batch(b)
                written += b.num_rows
        return written

    def upsert_arrow(self, data, *, id_column: Optional[str] = None, vector_column: Optional[str] = None,
                     text_column: Optional[str] = None, sparse_column: Optional[str] = None,
                     metadata_columns: Optional[Sequence[str]] = None, expires_column: Optional[str] = None,
                     vectors_column: Optional[str] = None) -> int:
        """Upserts the rows of a pyarrow Table or RecordBatch; returns how many were added.
        Columns default to the names arrow_batches() writes ("key" with string keys, else
        "id"; "vector", "vectors", "text", "sparse", "expires_at" when present); every other column is
        metadata, with a metadata_ prefix from export removed. Vectors are fixed-size or
        variable lists; nulls are missing values (a row without a vector is stored without
        one). Values convert directly, not through pandas, so integers stay integers."""
        pa = _pyarrow()
        if isinstance(data, pa.RecordBatch):
            data = pa.Table.from_batches([data])
        names = data.column_names
        options = self._settings
        pick = lambda given, default: given if given is not None else (default if default in names else None)
        id_column = pick(id_column, "key" if options.string_ids and "key" in names else "id")
        if id_column is None:
            raise ValueError("upsert_arrow: no id column (name it with id_column=)")
        vector_column, text_column = pick(vector_column, "vector"), pick(text_column, "text")
        sparse_column, expires_column = pick(sparse_column, "sparse"), pick(expires_column, "expires_at")
        vectors_column = pick(vectors_column, "vectors" if options.vectors else None)
        reserved = {"id", "key", "vector", "vectors", "text", "sparse", "expires_at"}
        used = {c for c in (id_column, vector_column, vectors_column, text_column, sparse_column, expires_column, "id", "key") if c}
        if metadata_columns is None:
            metadata_columns = [c for c in names if c not in used]
        rename = {c: (c[len("metadata_"):] if c.startswith("metadata_") and c[len("metadata_"):] in reserved else c) for c in metadata_columns}
        n = data.num_rows
        ids = data.column(id_column).to_pylist()
        if any(i is None for i in ids):
            raise ValueError("upsert_arrow: the id column has missing values")
        texts = data.column(text_column).to_pylist() if text_column else None
        sparse = data.column(sparse_column).to_pylist() if sparse_column else None
        expires = data.column(expires_column).to_pylist() if expires_column else None
        named = [v or {} for v in data.column(vectors_column).to_pylist()] if vectors_column else None
        columns = {c: data.column(c).to_pylist() for c in metadata_columns}
        metadata = [{rename[c]: columns[c][i] for c in metadata_columns if columns[c][i] is not None} for i in range(n)] if metadata_columns else None
        if sparse is not None:
            sparse = [None if s is None else dict(zip(s["indices"], s["values"])) for s in sparse]  # {index: weight}, as documents() gives
        vectors = None
        if vector_column:
            col = data.column(vector_column).combine_chunks()
            vectors = [np.asarray(v.values, dtype=np.float32) if v.is_valid else None for v in col]
        if named is not None:
            named = {f.name: [v.get(f.name) for v in named] for f in options.vectors}
        return self._upsert_rows(ids, vectors, texts, sparse, metadata, expires, named)

    def upsert_parquet(self, path, *, batch: int = 10000, **columns) -> int:
        """Upserts a Parquet file batch by batch (bounded memory); columns as upsert_arrow."""
        _pyarrow()
        import pyarrow.parquet as pq
        added = 0
        for b in pq.ParquetFile(str(path)).iter_batches(batch_size=batch):
            added += self.upsert_arrow(b, **columns)
        return added

    def to_pandas(self, *, filter=None, with_vectors: bool = True, with_text: bool = True, with_metadata: bool = True,
                  batch: int = 10000):
        """The documents as a DataFrame, in the shape upsert_dataframe() reads: an "id"
        column, "key" and "expires_at" when the collection uses them, "vector" (one array
        per cell) and "sparse" (a dict per cell) for the sides the collection has, "text",
        as asked, then one column per metadata field
        (missing values as NaN or None). Read batch documents per call to the collection."""
        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("to_pandas() needs pandas: pip install pandas") from e
        docs = list(self.documents(filter=filter, batch=batch, with_vectors=with_vectors, with_text=with_text,
                                   with_metadata=with_metadata))
        columns = ["id"] + [c for c in ("key", "expires_at") if any(c in d for d in docs)]
        if with_vectors:  # a column per side the collection has
            options = self._settings
            columns += (["vector"] if options.dim else []) + (["sparse"] if options.sparse else []) + (["vectors"] if options.vectors else [])
        if with_text:
            columns.append("text")
        df = pd.DataFrame([{c: d.get(c) for c in columns} for d in docs], columns=columns)
        if "expires_at" in df.columns:
            df["expires_at"] = df["expires_at"].astype("Int64")  # ms since 1970 UTC; missing for documents without one
        if with_metadata:
            meta = pd.DataFrame([d["metadata"] for d in docs], index=df.index)
            meta.columns = [c if c not in df.columns else f"metadata_{c}" for c in meta.columns]
            df = pd.concat([df, meta], axis=1)
        return df

    def count_where(self, filter) -> int:
        return self._core.count_where(as_filter(filter))

    def set_metadata(self, id, metadata: Mapping[str, Any]) -> bool:
        """Changes only the given fields of the document with this id (or string key);
        a value of None clears a field."""
        if isinstance(id, str):
            return self._core._set_metadata_key(id, _changes(metadata))
        return self._core.set_metadata(_id(id), _changes(metadata))

    def set_metadata_where(self, filter, changes: Mapping[str, Any]) -> int:
        return self._core.set_metadata_where(as_filter(filter), _changes(changes))

    def get(self, id) -> Optional[dict]:
        """{"id", "vector" (NumPy array or None), "text", "sparse" (dict or None), "metadata"},
        plus "vectors" ({name: array}) with named vectors,
        plus "key" (string ids) and "expires_at" (ttl) when set; None if absent or expired."""
        return self._core.get(self._key(id), self._fields())

    # -- search
    def search(self, vector=None, text: Optional[str] = None, sparse=None, *, k: int = 10, filter=None,
               fusion: Union[str, Fusion] = "rrf", rrf_k: float = 60.0, vector_weight: float = 1.0, text_weight: float = 1.0,
               sparse_weight: float = 1.0, candidates: int = 0, ef: int = 0, with_metadata: bool = False, with_text: bool = False,
               timeout: Optional[float] = None, as_dataframe: bool = False, modifiers=None, diversity: Optional[float] = None,
               rerank=None, rerank_candidates: int = 0, rerank_query: Optional[str] = None,
               vectors: Optional[Mapping[str, Any]] = None, vector_weights: Optional[Mapping[str, float]] = None,
               target_recall: Optional[float] = None, tenant: Optional[str] = None, all_tenants: bool = False):
        """The k best documents for any combination of a vector, text and a sparse
        vector, fused by Reciprocal Rank Fusion (or weighted scores). filter is a
        Filter or a dict. timeout (seconds) stops the search early: the hits so far are
        returned and last_search_stopped_early is set. Returns a list of dicts, or a
        DataFrame with metadata expanded into columns (as_dataframe=True).

        vectors: queries of named vectors, {name: vector} (an array (n, dim) for a multi one),
        fused with the rest; vector_weights {name: weight}. Hits then have "vectors":
        {name: (rank, distance)}. target_recall chooses ef, as HnswIndex.search().
        In a collection with tenants, tenant= says whose documents to search (or use
        collection.tenant(name)), all_tenants=True everyone's.

        modifiers (opt-in) re-score the fused hits by metadata, in C++:
            {"decay": {"field": "published", "half_life_days": 30},      # recency; origin: now
             "multiply": "provenance_confidence",                         # times a field
             "boost": [({"edge_type": "verified_decision"}, 0.5)],        # + bonus on a match
             "pool": 100}                                                 # candidates re-scored
        Each of decay, multiply and boost may be one item or a list. Hits then
        carry base_score (before the modifiers) and score (after).

        diversity (opt-in, 0 to 1): maximal marginal relevance over the candidates;
        1 keeps the ranking, lower values favor variety (needs vectors).

        rerank (opt-in): a second, slower model re-scores the best rerank_candidates
        hits (default 4k) by their text, and the k best of its scores are returned:
        either f(query, texts) -> scores, or an object with predict(pairs) taking
        (query, text) pairs (sentence-transformers' CrossEncoder). The query is `text`,
        or rerank_query (needed for a vector-only search). Hits keep `score` and gain
        `rerank_score`, and are ordered by it; documents without text are scored as "".
        Raises ValueError if the reranker returns the wrong number of scores, or one
        that is not a finite number."""
        if tenant is not None:
            here = self.tenant(tenant) if isinstance(self, Collection) else self
            if all_tenants or (here is self and tenant != self.name):
                raise ValueError("search: give one tenant, or all_tenants")
            if here is not self:
                out = here.search(vector, text, sparse, k=k, filter=filter, fusion=fusion, rrf_k=rrf_k, vector_weight=vector_weight,
                                  text_weight=text_weight, sparse_weight=sparse_weight, candidates=candidates, ef=ef,
                                  with_metadata=with_metadata, with_text=with_text, timeout=timeout, as_dataframe=as_dataframe,
                                  modifiers=modifiers, diversity=diversity, rerank=rerank, rerank_candidates=rerank_candidates,
                                  rerank_query=rerank_query, vectors=vectors, vector_weights=vector_weights, target_recall=target_recall)
                self.last_search_stopped_early = here.last_search_stopped_early
                return out
        rerank_text = None
        fetch = k
        if rerank is not None:
            rerank_text = rerank_query if rerank_query is not None else text
            if not isinstance(rerank_text, str) or not rerank_text:
                raise ValueError("search: rerank needs the query as text: pass text=, or rerank_query= for a vector-only search")
            if not (callable(rerank) or callable(getattr(rerank, "predict", None))):
                raise ValueError("search: rerank must be f(query, texts) -> scores, or have predict(pairs)")
            if not isinstance(rerank_candidates, (int, np.integer)) or isinstance(rerank_candidates, bool) or rerank_candidates < 0:
                raise ValueError("search: rerank_candidates must be a whole number >= 0")
            fetch = rerank_candidates or 4 * k
            if fetch < k:
                raise ValueError("search: rerank_candidates must be at least k")
        hits, stopped = self._core._search(vector, text, sparse, fetch, as_filter(filter), _choose(fusion, _FUSION, "fusion"), rrf_k,
                                           vector_weight, text_weight, sparse_weight, candidates, ef, with_metadata or as_dataframe,
                                           with_text or rerank is not None, timeout, _modifiers(modifiers), diversity, None, None,
                                           None if vectors is None else dict(vectors), dict(vector_weights or {}), target_recall, all_tenants)
        if rerank is not None:
            hits = _rerank(rerank, rerank_text, hits, k)
            if not with_text:
                for h in hits:
                    h.pop("text", None)
        self.last_search_stopped_early = stopped
        if not as_dataframe:
            return hits
        return _hits_dataframe(hits)

    def search_groups(self, vector=None, text: Optional[str] = None, sparse=None, *, group_by: str, groups: int = 10,
                      per_group: int = 3, max_candidates: int = 0, filter=None, fusion: Union[str, Fusion] = "rrf",
                      rrf_k: float = 60.0, vector_weight: float = 1.0, text_weight: float = 1.0, sparse_weight: float = 1.0,
                      candidates: int = 0, ef: int = 0, with_metadata: bool = False, with_text: bool = False,
                      timeout: Optional[float] = None, modifiers=None, diversity: Optional[float] = None,
                      vectors: Optional[Mapping[str, Any]] = None, vector_weights: Optional[Mapping[str, float]] = None,
                      target_recall: Optional[float] = None, all_tenants: bool = False) -> list:
        """Group-by: the `groups` best values of the metadata field `group_by`, each with
        its `per_group` best documents, ranked as search() ranks them (the same query and
        options). Typical in retrieval over chunks: the best documents, not ten chunks of
        one. The field is a keyword, integer or boolean field; documents without it are in
        no group. The search widens until the groups are found and filled, or up to
        max_candidates documents (0: all). Returns [{"value": ..., "hits": [hit, ...]}, ...],
        best group first, hits as search() returns them."""
        if not isinstance(group_by, str) or not group_by:
            raise ValueError("search_groups: group_by must name a field")
        for name, n in (("groups", groups), ("per_group", per_group), ("max_candidates", max_candidates)):
            if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                raise ValueError(f"search_groups: {name} must be a whole number >= 0")
        out, stopped = self._core._search(vector, text, sparse, 0, as_filter(filter), _choose(fusion, _FUSION, "fusion"), rrf_k,
                                          vector_weight, text_weight, sparse_weight, candidates, ef, with_metadata, with_text,
                                          timeout, _modifiers(modifiers), diversity, (group_by, groups, per_group, max_candidates), None,
                                          None if vectors is None else dict(vectors), dict(vector_weights or {}), target_recall, all_tenants)
        self.last_search_stopped_early = stopped
        return out

    def recommend(self, positive, negative=(), *, k: int = 10, filter=None, ef: int = 0, with_metadata: bool = False,
                  with_text: bool = False, timeout: Optional[float] = None, all_tenants: bool = False) -> list:
        """Documents like the `positive` examples and unlike the `negative` ones, by their
        vectors: a search from the positives' average (with negatives, pushed away from
        theirs; each example normalized first for cosine). Examples are IDs or, with string
        keys, keys. They are never returned; filter, ef and the with_ options apply as in
        search(). Raises ValueError without a positive example, for an unknown or expired
        document, one without a vector, one given as both, or a collection without vectors."""
        def examples(items, name):
            if isinstance(items, (str, bytes, int)):
                raise ValueError(f"recommend: {name} must be a list of IDs or keys")
            items = list(items)
            for x in items:
                if isinstance(x, bool) or not (isinstance(x, str) or (isinstance(x, (int, np.integer)) and x >= 0)):
                    raise ValueError(f"recommend: each {name} example must be an ID (int >= 0) or a key (str)")
            return [x if isinstance(x, str) else int(x) for x in items]
        pos, neg = examples(positive, "positive"), examples(negative, "negative")
        if not pos:
            raise ValueError("recommend: give at least one positive example")
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 0:
            raise ValueError("recommend: k must be a whole number >= 0")
        hits, stopped = self._core._search(None, None, None, k, as_filter(filter), _choose("rrf", _FUSION, "fusion"), 60.0,
                                           1.0, 1.0, 1.0, 0, ef, with_metadata, with_text, timeout, None, None, None, (pos, neg),
                                           None, {}, None, all_tenants)
        self.last_search_stopped_early = stopped
        return hits



class Collection(_Documents):
    """Documents with any of a dense vector, text (BM25) and a sparse vector, plus
    metadata, under one ID space; hybrid search by default.

    Collection(dim)                     in memory
    Collection(dim, path="docs.db")     durable: created, or recovered after a crash
    Collection.load("docs.col")         from a file written by save()

    vectors gives documents vectors of their own names besides, each with its own graph:
    {"title": 384, "image": {"dim": 512, "metric": "l2"}, "tokens": {"dim": 128, "multi": True}}
    (multi: any number per document, compared by MaxSim; VectorField objects work too).
    tenant_field names the metadata field that says whose a document is: each tenant then has
    indexes of its own, and searches say whose documents they want (see tenant()).

    Close a durable collection with close() or a with-statement: it flushes its log
    and releases the directory's lock.
    """

    def __init__(self, dim: int = 0, *, path: Optional[str] = None, metric: Union[str, Metric] = "cosine",
                 preset: Union[str, Preset] = "balanced", expected_size: int = 100_000, text: bool = True, sparse: bool = False,
                 store_text: bool = True, schema: Optional[Mapping[str, Any]] = None, strict: bool = False,
                 durability: Union[str, Durability] = "grouped", maintenance: Union[str, Maintenance, None] = None,
                 ef: Optional[int] = None, bm25_avg_doc_length: Optional[float] = None, ttl: bool = False, default_ttl=None,
                 string_ids: bool = False, stem: bool = False, stop_words: bool = False, unicode: bool = False,
                 vectors=None, tenant_field: Optional[str] = None,
                 options: Optional[CollectionOptions] = None) -> None:
        if options is None:
            options = CollectionOptions.preset(dim, _choose(preset, _PRESETS, "preset"), expected_size)
            options.metric = _choose(metric, _METRICS, "metric")
            options.text = text
            options.sparse = sparse
            options.store_text = store_text
            if schema is not None or strict:
                options.set_schema(_schema(schema), strict)
            durable = options.durability
            durable.durability = _choose(durability, _DURABILITY, "durability")
            options.durability = durable
            if maintenance is not None:
                policy = options.maintenance
                policy.mode = _choose(maintenance, _MAINTENANCE, "maintenance")
                options.maintenance = policy
            if ef is not None:
                options.ef = ef
            bm25 = options.bm25
            if bm25_avg_doc_length is not None:
                bm25.avg_doc_length = bm25_avg_doc_length
            bm25.stem, bm25.stop_words, bm25.unicode = bool(stem), bool(stop_words), bool(unicode)  # text analysis: fixed at creation
            options.bm25 = bm25
            options.ttl_enabled = bool(ttl or default_ttl is not None)
            options.ttl_default_ms = _ttl_ms(default_ttl)
            options.string_ids = bool(string_ids)
            if vectors is not None:
                options.vectors = _vector_fields(vectors)
            if tenant_field is not None:
                options.tenant_field = tenant_field
        self._c = _core.Collection.open(str(path), options) if path is not None else _core.Collection(options)
        self.last_search_stopped_early = False

    @classmethod
    def load(cls, path: str, *, ttl: bool = False, default_ttl=None, string_ids: bool = False) -> "Collection":
        """A collection from a file written by save(), with its saved settings (expiry,
        string keys). Maintenance starts manual. ttl, default_ttl and string_ids switch a
        feature on; switching one off takes set_ttl/set_string_ids in C++ (or saving without it)."""
        self = cls.__new__(cls)
        self._c = _core.Collection.load(str(path))
        self.last_search_stopped_early = False
        # The saved settings are kept; arguments switch a feature on, never off by omission.
        if ttl or default_ttl is not None or string_ids:
            stored = self._c.options
            self._c._set_runtime(bool(stored.ttl_enabled or ttl or default_ttl is not None),
                                 _ttl_ms(default_ttl) if default_ttl is not None else stored.ttl_default_ms,
                                 bool(stored.string_ids or string_ids))
        return self

    # -- lifetime
    def close(self) -> None:
        """Closes the collection: stops background maintenance, flushes the log and
        releases the directory's lock (durable collections). Further use raises."""
        self._c = None

    def __enter__(self) -> "Collection":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def _core(self):
        if self._c is None:
            raise ValueError("the collection is closed")
        return self._c

    @property
    def _settings(self) -> CollectionOptions:
        return self._core.options

    def __repr__(self) -> str:
        if self._c is None:
            return "<hnsw_lite_lib.Collection (closed)>"
        o = self._c.options
        return f"<hnsw_lite_lib.Collection: {len(self._c)} documents, dim {o.dim}, text {o.text}, sparse {o.sparse}, durable {self._c.durable}>"

    @property
    def options(self) -> CollectionOptions:
        return self._core.options

    @property
    def durable(self) -> bool:
        return self._core.durable

    def remove_expired(self) -> int:
        """With ttl: removes expired documents (already hidden from searches); returns how many."""
        return self._core.remove_expired()

    @staticmethod
    def id_of(key: str) -> int:
        """The numeric id of a string key (a 64-bit hash)."""
        return _core.Collection.id_of(key)

    def create_payload_index(self, field: str) -> None:
        """Keeps exact value counts and posting lists for a keyword, bool or tag field:
        facets over everything and selective filters then read them instead of every
        document. Durable collections log it."""
        self._core.create_payload_index(field)

    def schema(self) -> dict:
        """The metadata fields and their types: {name: "int" | "float" | "bool" | "keyword" | "tags"}."""
        return self._core.schema()

    def payload_indexes(self) -> list:
        """The metadata fields with a payload index."""
        return self._core.payload_indexes()

    # -- durability and maintenance
    def checkpoint(self) -> int:
        return self._core.checkpoint()

    def maintain(self, budget_ms: int = 0) -> dict:
        """Runs the maintenance that is due; returns what it did and why ("notes")."""
        return self._core.maintain(budget_ms)

    def maintenance_status(self) -> dict:
        return self._core.maintenance_status()

    def set_maintenance(self, mode: Union[str, Maintenance] = "background", **settings) -> None:
        """Changes the maintenance policy: mode, and any MaintenancePolicy field
        (interval_ms, budget_ms, checkpoint_records, upkeep_churn, ...)."""
        policy = self._core.options.maintenance
        policy.mode = _choose(mode, _MAINTENANCE, "maintenance")
        for name, value in settings.items():
            if not hasattr(policy, name):
                raise ValueError(f"unknown maintenance setting {name!r}")
            setattr(policy, name, value)
        self._core.set_maintenance(policy)

    def save(self, path: str) -> None:
        self._core.save(str(path))

    # -- tenants
    def tenant(self, name: str) -> "Tenant":
        """One tenant's part of the collection (made with tenant_field=): the same methods,
        on its documents only. String keys are the tenant's own."""
        self._core._tenant(name)  # checks the name, and that there are tenants
        return Tenant(self, name)

    def tenants(self) -> dict:
        """{tenant: how many documents it has}."""
        return self._core.tenants()

    def rebuild(self, *, retrain: bool = True) -> dict:
        """Builds every graph again without what was removed, retraining codecs unless told
        not to, while searches and changes continue. Returns {"kept", "reclaimed"} (vectors)."""
        kept, reclaimed = self._core.rebuild(retrain)
        return {"kept": kept, "reclaimed": reclaimed}

    # -- observability
    def observe(self, *observers, name: str = "", recall_every: int = 0) -> None:
        """Reports searches, changes and maintenance to Metrics and EventLog objects from now
        on (none: to nobody). `name` tells this collection from others in them. recall_every
        has no effect here: recall is measured on the index classes only."""
        _observe(self._core, observers, name, recall_every)

    def unsynced_log_bytes(self) -> int:
        """How much of what was written is not yet on disk (durable collections)."""
        return self._core.unsynced_log_bytes()


class Tenant(_Documents):
    """One tenant's documents of a Collection (Collection.tenant): what it adds is the
    tenant's; what it finds, reads, changes or removes is the tenant's or nothing."""

    def __init__(self, collection: Collection, name: str) -> None:
        self._collection = collection
        self.name = name
        self.last_search_stopped_early = False

    @property
    def _core(self):
        return self._collection._core._tenant(self.name)

    @property
    def _settings(self) -> CollectionOptions:
        return self._collection.options

    def __repr__(self) -> str:
        return f"<hnsw_lite_lib.Tenant {self.name!r}: {len(self)} documents>"

    def _mine(self, filter):
        f = Filter.eq(self._settings.tenant_field, self.name)
        return f if filter is None else f & as_filter(filter)

    def id_of(self, key: str) -> int:
        """The numeric id of a string key of this tenant."""
        return self._core.id_of(key)

    def schema(self) -> dict:
        return self._collection.schema()

    def clear(self) -> int:
        """Removes the tenant's every document; returns how many there were."""
        return self._core.clear()

    def set_metadata(self, id, metadata: Mapping[str, Any]) -> bool:
        core = self._core
        id = core.id_of(id) if isinstance(id, str) else _id(id)
        return core.set_metadata(id, _changes(metadata))

    def set_metadata_where(self, filter, changes: Mapping[str, Any]) -> int:
        return self._collection._core.set_metadata_where(self._mine(filter), _changes(changes))

    def facets(self, fields, *, filter=None, ids=None) -> dict:
        if ids is None:
            return super().facets(fields, filter=filter)
        if filter is not None:
            raise ValueError("facets: give filter or ids, not both")
        core = self._core
        return self._collection.facets(fields, ids=[i for i in _ids(ids).tolist() if i in core])


def _rerank(model, query: str, hits: list, k: int) -> list:
    """Re-scores hits with a reranker, best first; stable for equal scores."""
    if not hits:
        return hits
    texts = [h.get("text") or "" for h in hits]
    if callable(getattr(model, "predict", None)):
        scores = model.predict([(query, t) for t in texts])
    else:
        scores = model(query, texts)
    scores = [float(s) for s in (scores.tolist() if hasattr(scores, "tolist") else list(scores))]
    if len(scores) != len(hits):
        raise ValueError(f"rerank: the reranker returned {len(scores)} scores for {len(hits)} hits")
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("rerank: the reranker returned a score that is not a finite number")
    for h, s in zip(hits, scores):
        h["rerank_score"] = s
    order = sorted(range(len(hits)), key=lambda i: -scores[i])  # sorted() is stable: ties keep the first-stage order
    return [hits[i] for i in order[:k]]


def _pyarrow():
    try:
        import pyarrow
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Arrow and Parquet support needs pyarrow: pip install pyarrow") from e
    return pyarrow


def _hits_dataframe(hits: list):
    try:
        import pandas as pd
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("as_dataframe=True needs pandas: pip install pandas") from e
    base = [{k: v for k, v in h.items() if k != "metadata"} for h in hits]
    extra = [c for c in ("key", "base_score", "rerank_score", "vectors", "text") if any(c in h for h in hits)]
    df = pd.DataFrame(base, columns=["id", "score", "vector_rank", "text_rank", "sparse_rank", "vector_distance", "text_score",
                                     "sparse_score"] + extra)
    for col in ("vector_rank", "text_rank", "sparse_rank"):  # integers with missing values
        df[col] = df[col].astype("Int64")
    if hits and "metadata" in hits[0]:
        meta = pd.DataFrame([h.get("metadata") or {} for h in hits])
        meta.columns = [c if c not in df.columns else f"metadata_{c}" for c in meta.columns]
        df = pd.concat([df, meta], axis=1)
    return df


# ---------------------------------------------------------------- the server

class Server:
    """An HTTP server for collections (docs/server.md), on threads of the library's own.

        with Server("data", port=8080) as server:   # collections made over HTTP live in data/
            server.add("articles", articles)        # this program's Collections, too
            ...

    data_dir=None keeps those made over HTTP in memory. Without api_key it listens on this
    machine only (allow_open_access=True to insist). The options are those of ServerOptions
    in server.h; its max_buffered_bytes, timeouts and log are for C++ programs only."""

    def __init__(self, data_dir: Optional[str] = None, *, host: str = "127.0.0.1", port: int = 8080, api_key: str = "",
                 read_only_api_key: str = "", read_only: bool = False, allow_open_access: bool = False, cors_origin: str = "",
                 threads: int = 0, max_connections: int = 1024, max_body_bytes: int = 64 << 20) -> None:
        if not hasattr(_core, "_Server"):
            raise RuntimeError("this hnsw_lite_lib was built without the server")
        o = _core._ServerOptions()
        o.data_dir = "" if data_dir is None else str(data_dir)
        o.host, o.port, o.api_key, o.read_only_api_key = host, port, api_key, read_only_api_key
        o.read_only, o.allow_open_access, o.cors_origin = read_only, allow_open_access, cors_origin
        o.threads, o.max_connections, o.max_body_bytes = threads, max_connections, max_body_bytes
        self._server = _core._Server(o)

    @property
    def _s(self):
        if self._server is None:
            raise ValueError("the server is stopped")
        return self._server

    def start(self) -> "Server":
        self._s.start()
        return self

    def stop(self) -> None:
        """Lets the requests being answered finish, and closes the collections in data_dir. A
        stopped server does not start again."""
        server, self._server = self._server, None
        if server is not None:
            server.stop()

    def __enter__(self) -> "Server":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def add(self, name: str, collection: Collection) -> None:
        """Serves one of this program's collections, which stays usable here (and open, even
        after its close(), until the server stops)."""
        self._s.add(name, collection._core)

    def collections(self) -> list:
        return self._s.collections()

    @property
    def metrics(self) -> Metrics:
        """What /metrics reports."""
        m = Metrics.__new__(Metrics)
        m._m = self._s.metrics()
        return m

    @property
    def url(self) -> str:
        return self._s.url

    @property
    def port(self) -> int:
        return self._s.port
