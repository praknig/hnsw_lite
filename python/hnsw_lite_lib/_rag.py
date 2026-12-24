"""What the LangChain and LlamaIndex adapters share: metadata of any shape, and scores."""

from __future__ import annotations

import json
import math
import warnings
from typing import Any, Mapping, Optional

import numpy as np

from . import Collection, Metric, Tenant, _is_date, to_ms

# Where values a metadata field cannot hold (nested ones, None, lists of numbers, ...) are
# kept, as JSON: they come back with the document, but filters do not see them.
EXTRA = "_hnsw_lite_extra"
_INT64 = 1 << 63


def _type_of(v) -> Optional[str]:
    """The type (Collection.schema()) of a value a field can hold as it is; None: it cannot."""
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int" if -_INT64 <= v < _INT64 else None
    if isinstance(v, float):
        return "float" if math.isfinite(v) else None
    if isinstance(v, str):
        return "keyword"
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v) and len(set(v)) == len(v):
        return "tags"
    return None


def _to_json(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (set, frozenset)):
        return sorted(v, key=repr)
    if hasattr(v, "isoformat"):
        return v.isoformat()
    raise TypeError(f"metadata: cannot store a value of type {type(v).__name__}")


def split_metadata(metadata: Optional[Mapping[str, Any]], schema: dict) -> dict:
    """The fields a document is stored with. `schema`: the types of the collection's fields,
    to which those of new ones are added."""
    out: dict = {}
    extra: dict = {}
    for key, v in (metadata or {}).items():
        if not isinstance(key, str):
            raise TypeError(f"metadata: field names must be strings, got {key!r}")
        if key == EXTRA:
            raise ValueError(f"metadata: the field name {EXTRA!r} is reserved")
        if isinstance(v, np.generic) and not isinstance(v, (np.datetime64, np.timedelta64)):
            v = v.item()
        if _is_date(v):  # filters compare milliseconds; the document gets the date back, in ISO format
            extra[key] = v.isoformat() if hasattr(v, "isoformat") else str(v)
            v, kind = to_ms(v), "int"
        else:
            kind = _type_of(v)
        if key and kind is not None:
            known = schema.setdefault(key, kind)
            if known == kind or (known == "float" and kind == "int"):
                out[key] = v
                continue
            warnings.warn(f"metadata field {key!r} holds {known} values in this collection, got {kind}: kept with the document, "
                          "but filters will not see it", stacklevel=4)
        extra.setdefault(key, v)
    if extra:
        out[EXTRA] = json.dumps(extra, default=_to_json, ensure_ascii=False)
    return out


def join_metadata(stored: Mapping[str, Any]) -> dict:
    """The metadata split_metadata() was given."""
    out = {k: v for k, v in stored.items() if k != EXTRA}
    if EXTRA in stored:
        out.update(json.loads(stored[EXTRA]))
    return out


def similarity(metric: Metric, distance: float, dim: int) -> float:
    """A distance as a similarity, higher is better: the cosine or dot product, the share of
    equal bits (Hamming), or 1 / (1 + distance) (L2, L1)."""
    if metric == Metric.COSINE:
        return 1.0 - distance
    if metric == Metric.INNER_PRODUCT:
        return -distance
    if metric == Metric.HAMMING:
        return 1.0 - distance / dim
    return 1.0 / (1.0 + distance)


def check_collection(collection) -> None:
    """Whether documents of these frameworks fit: string ids, a vector, and the text."""
    if not isinstance(collection, (Collection, Tenant)):
        raise TypeError("collection: expected a Collection or a Tenant")
    o = collection._settings
    if not (o.string_ids and o.dim and o.text and o.store_text):
        raise ValueError("collection: needs string_ids=True, a vector (dim) and stored text: "
                         "Collection(dim, string_ids=True)")


def new_collection(dim: int, options: Mapping[str, Any]) -> Collection:
    for name in ("string_ids", "text", "store_text"):
        if not options.get(name, True):
            raise ValueError(f"{name} cannot be turned off here")
    return Collection(dim, **{**options, "string_ids": True})
