"""ChromaDB's local Python API on top of hnsw_lite.

``from hnsw_lite_lib import chromadb`` in place of ``import chromadb`` runs code that uses
``Client()``, ``EphemeralClient()`` or ``PersistentClient(path)`` with embeddings of its own
or an ``embedding_function``.

Distances are ChromaDB's: squared L2 (``"l2"``, the default), ``1 - cos`` (``"cosine"``) and
``1 - dot`` (``"ip"``).

What differs:

* There is no default embedding model: ``add(documents=...)`` and ``query(query_texts=...)``
  need ``embedding_function=``.
* A directory written by ChromaDB itself is refused, not opened: convert it with
  ``hnsw-lite-migrate chroma``.
* There is no server: ``HttpClient`` and ``CloudClient`` raise ``NotImplementedError``.
* A fraction is compared as it is: ``{"$lt": 2.5}`` matches 2. (ChromaDB cuts the bound to 2
  when the stored number is an integer, and does not.)
* Every change to a persistent collection writes the whole collection, so add documents in
  large batches. For steady small writes use ``hnsw_lite_lib.Collection``, which has a log.
* One process at a time may write to a directory.
"""

from __future__ import annotations

import copy
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from . import Filter, Metric
from ._docstore import DocStore, all_of, any_of, new_directory, plain, stores

__all__ = ["AuthorizationError", "Client", "CloudClient", "Collection", "EphemeralClient", "HttpClient", "PersistentClient", "Settings"]

_SPACES = {"l2": Metric.L2, "cosine": Metric.COSINE, "ip": Metric.INNER_PRODUCT}
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]")


class AuthorizationError(Exception):
    """reset() without Settings(allow_reset=True)."""


class Settings:
    """``chromadb.Settings``. Of its fields ``allow_reset``, ``is_persistent`` and
    ``persist_directory`` have a meaning here."""

    def __init__(self, allow_reset: bool = False, is_persistent: bool = False, persist_directory: str = "./chroma", **others: Any):
        self.allow_reset = allow_reset
        self.is_persistent = is_persistent
        self.persist_directory = persist_directory
        self.__dict__.update(others)


def _check_name(name: Any) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Expected a name containing 3-512 characters from [a-zA-Z0-9._-], starting and ending with a character in "
                         f"[a-zA-Z0-9]. Got: {name!r}")
    return name


def _list(values: Any, single: type) -> Optional[list]:
    return None if values is None else [values] if isinstance(values, single) else list(values)


def _matrix(embeddings: Any) -> list:
    """One array per embedding; their lengths are checked when they are stored."""
    if isinstance(embeddings, np.ndarray):
        return [embeddings] if embeddings.ndim == 1 else list(embeddings)
    embeddings = list(embeddings)
    if embeddings and np.isscalar(embeddings[0]):
        return [np.asarray(embeddings, dtype=np.float32)]
    return [np.asarray(e, dtype=np.float32) for e in embeddings]


def _metadata(md: Any) -> Optional[dict]:
    if md is None:
        return None
    if not isinstance(md, Mapping):
        raise ValueError(f"Expected metadata to be a dict, got {type(md).__name__}")
    out = plain(md, "metadata")
    for k, v in out.items():
        if isinstance(v, dict) or (isinstance(v, list) and any(x is None or isinstance(x, (dict, list)) for x in v)):
            raise ValueError(f"Expected metadata value to be a str, int, float, bool, list or None, got {v!r} for {k!r}")
    return out


def _match_document(text: Optional[str], clause: Any) -> bool:
    if not isinstance(clause, Mapping) or len(clause) != 1:
        raise ValueError(f"Expected where_document to be a dict with exactly one operator, got {clause!r}")
    (op, arg), = clause.items()
    if op in ("$and", "$or"):
        if not isinstance(arg, (list, tuple)) or not arg:
            raise ValueError(f"where_document: {op} takes a list")
        hits = [_match_document(text, c) for c in arg]
        return all(hits) if op == "$and" else any(hits)
    if op not in ("$contains", "$not_contains", "$regex", "$not_regex"):
        raise ValueError(f"where_document: unknown operator {op!r}")
    if not isinstance(arg, str):
        raise ValueError(f"where_document: {op} takes a string")
    found = text is not None and (re.search(arg, text) is not None if op.endswith("regex") else arg in text)
    return found != op.startswith("$not")


def _where(store: DocStore, clause: Mapping[str, Any]) -> Filter:
    """A `where` clause with ChromaDB's meaning: the negations also match documents without
    the key, and lists are only searched by $contains and $not_contains."""
    if not isinstance(clause, Mapping):
        raise ValueError("where must be a dict")
    parts = []
    for key, want in clause.items():
        if key in ("$and", "$or"):
            if not isinstance(want, (list, tuple)) or not want or not all(want):
                raise ValueError(f"where: {key} takes a list of conditions")
            inner = [_where(store, c) for c in want]
            parts.append(all_of(inner) if key == "$and" else any_of(inner))
            continue
        if key.startswith("$"):
            raise ValueError(f"where: unknown operator {key!r}")
        conditions = want if isinstance(want, Mapping) else {"$eq": want}
        if not conditions:
            raise ValueError(f"where: {key!r} has no condition")
        for op, v in conditions.items():
            v = plain(v, f"where[{key!r}]")
            if op in ("$in", "$nin") and not isinstance(v, list):
                raise ValueError(f"where: {op} takes a list")
            if op in ("$eq", "$ne"):
                f = store.equals(key, v, lists=False)
            elif op in ("$in", "$nin"):
                f = store.one_of(key, v, lists=False)
            elif op in ("$contains", "$not_contains"):
                f = store.has(key, v)
            elif op in ("$gt", "$gte", "$lt", "$lte"):
                f = store.between(key, False, **{op[1:]: v})
            else:
                raise ValueError(f"where: unknown operator {op!r} for {key!r}")
            parts.append(~f if op in ("$ne", "$nin", "$not_contains") else f)
    return all_of(parts)


class Collection:
    """Made by a client, not directly."""

    def __init__(self, client: "_BaseClient", store: DocStore, embedding_function: Optional[Callable] = None):
        self._client = client
        self._store = store
        self._embed = embedding_function

    @property
    def name(self) -> str:
        return self._store.settings["name"]

    @property
    def id(self) -> uuid.UUID:
        return uuid.UUID(self._store.settings["id"])

    @property
    def metadata(self) -> Optional[dict]:
        return copy.deepcopy(self._store.settings["metadata"])

    def __repr__(self) -> str:
        return f"Collection(name={self.name})"

    def count(self) -> int:
        return len(self._store)

    def modify(self, name: Optional[str] = None, metadata: Optional[Mapping[str, Any]] = None) -> None:
        settings = dict(self._store.settings)
        if metadata is not None:
            metadata = plain(metadata, "metadata")
            if str(metadata.get("hnsw:space", settings["space"])).lower() != settings["space"]:
                raise ValueError("Changing the distance function of a collection once it is created is not supported")
            settings["metadata"] = metadata
        if name is not None and name != self.name:
            if _check_name(name) in self._client._collections:
                raise ValueError(f"Collection {name!r} already exists")
            settings["name"] = name
        before, self._store.settings = self._store.settings, settings
        try:
            self._store.save()
        except BaseException:
            self._store.settings = before
            raise
        if settings["name"] != before["name"]:
            self._client._collections[settings["name"]] = self._client._collections.pop(before["name"])

    # ------------------------------------------------------------ changes

    def _embeddings(self, embeddings: Any, texts: Optional[list], what: str = "documents") -> list:
        if embeddings is not None:
            return _matrix(embeddings)
        if texts is None:
            raise ValueError(f"give embeddings, or {what} and an embedding_function")
        if self._embed is None:
            raise ValueError(f"{what} without embeddings need an embedding_function: hnsw-lite has no default model. Pass embedding_function= "
                             "to create_collection() or get_collection(), or give embeddings")
        return _matrix(self._embed(texts))

    def _batch(self, ids, embeddings, metadatas, documents, need_vectors: bool):
        ids = [ids] if isinstance(ids, str) else list(ids)
        for i in ids:
            if not isinstance(i, str) or not i:
                raise ValueError(f"Expected IDs to be non-empty strings, got {i!r}")
        if len(set(ids)) != len(ids):
            raise ValueError("Expected IDs to be unique, found duplicates")
        documents = _list(documents, str)
        metadatas = _list(metadatas, Mapping)
        vectors = None
        if ids and (embeddings is not None or need_vectors or (documents is not None and self._embed is not None)):
            vectors = self._embeddings(embeddings, documents)
        for what, values in (("embeddings", vectors), ("metadatas", metadatas), ("documents", documents)):
            if values is not None and len(values) != len(ids):
                raise ValueError(f"{len(ids)} ids but {len(values)} {what}")
        metadatas = [None] * len(ids) if metadatas is None else [_metadata(m) for m in metadatas]
        return ids, vectors or [None] * len(ids), metadatas, documents or [None] * len(ids)

    def add(self, ids, embeddings=None, metadatas=None, documents=None) -> None:
        """Adds documents. As in ChromaDB, ids already stored are left as they are."""
        with self._store._lock:
            batch = self._batch(ids, embeddings, metadatas, documents, True)
            if any(m and None in m.values() for m in batch[2]):
                raise TypeError("metadata values may be None only in update() and upsert(), where None removes the key")
            self._store.apply({i: (v, m or None, d) for i, v, m, d in zip(*batch) if i not in self._store})

    def _change(self, batch, adding: bool) -> None:
        changes = {}
        for i, vector, metadata, document in zip(*batch):
            old = self._store.records.get(i)
            if old is None and not adding:
                continue
            old = old or {"payload": None, "text": None}
            merged = {**(old["payload"] or {}), **(metadata or {})}
            changes[i] = (vector, {k: v for k, v in merged.items() if v is not None} or None, old["text"] if document is None else document)
        self._store.apply(changes)

    def upsert(self, ids, embeddings=None, metadatas=None, documents=None) -> None:
        with self._store._lock:
            self._change(self._batch(ids, embeddings, metadatas, documents, True), adding=True)

    def update(self, ids, embeddings=None, metadatas=None, documents=None) -> None:
        """Changes stored documents: metadata is merged (None removes a key), what is not
        given stays, and ids not stored are ignored."""
        with self._store._lock:
            self._change(self._batch(ids, embeddings, metadatas, documents, False), adding=False)

    def delete(self, ids=None, where=None, where_document=None) -> None:
        if ids is None and where is None and where_document is None:
            raise ValueError("At least one of ids, where, or where_document must be provided in delete.")
        if (where is not None and not where) or (where_document is not None and not where_document):
            raise ValueError("delete: an empty filter would delete everything")
        with self._store._lock:
            self._store.remove(self._matching(ids, where, where_document))

    # ------------------------------------------------------------ reading

    def _matching(self, ids, where, where_document) -> list:
        keys = self._store.where(_where(self._store, where) if where else None)
        if ids is not None:
            wanted = {ids} if isinstance(ids, str) else set(ids)
            keys = [k for k in keys if k in wanted]
        if where_document:
            keys = [k for k in keys if _match_document(self._store.records[k]["text"], where_document)]
        return keys

    def _columns(self, keys: list, include: set) -> dict:
        records = self._store.records
        return {
            "embeddings": [self._store.vector(k) for k in keys] if "embeddings" in include else None,
            "documents": [records[k]["text"] for k in keys] if "documents" in include else None,
            "metadatas": [copy.deepcopy(records[k]["payload"]) for k in keys] if "metadatas" in include else None,
        }

    @staticmethod
    def _include(include: Sequence[str], allowed: Sequence[str]) -> set:
        unknown = set(include) - set(allowed)
        if unknown:
            raise ValueError(f"include: expected some of {sorted(allowed)}, got {sorted(unknown)}")
        return set(include)

    def get(self, ids=None, where=None, limit: Optional[int] = None, offset: Optional[int] = None, where_document=None,
            include: Sequence[str] = ("metadatas", "documents")) -> dict[str, Any]:
        include = self._include(include, ("metadatas", "documents", "embeddings"))
        with self._store._lock:
            keys = self._matching(ids, where, where_document)
            start = int(offset or 0)
            keys = keys[start:None if limit is None else start + int(limit)]
            return {"ids": keys, **self._columns(keys, include)}

    def peek(self, limit: int = 10) -> dict[str, Any]:
        return self.get(limit=limit, include=("embeddings", "metadatas", "documents"))

    def query(self, query_embeddings=None, query_texts=None, n_results: int = 10, where=None, where_document=None,
              include: Sequence[str] = ("metadatas", "documents", "distances")) -> dict[str, Any]:
        include = self._include(include, ("metadatas", "documents", "embeddings", "distances"))
        if int(n_results) <= 0:
            raise ValueError(f"Number of requested results {n_results} cannot be negative, or zero.")
        queries = self._embeddings(query_embeddings, _list(query_texts, str), "query_texts")
        store = self._store
        with store._lock:
            filter = _where(store, where) if where else None
            if where_document:
                texts = store.among(k for k, r in store.records.items() if _match_document(r["text"], where_document))
                filter = texts if filter is None else filter & texts
            ef = max(int(store.settings["search_ef"]), int(n_results) * 2)
            shift = 1.0 if store.settings["space"] == "ip" else 0.0  # Chroma's "ip" is 1 - dot, hnsw_lite's -dot
            out: dict[str, Any] = {"ids": [], "distances": [], "metadatas": [], "documents": [], "embeddings": []}
            for q in queries:
                if store.dim is not None and len(q) != store.dim:
                    raise ValueError(f"Collection expecting embedding with dimension of {store.dim}, got {len(q)}")
                hits = store.search(q, int(n_results), ef, filter)
                keys = [k for k, _ in hits]
                out["ids"].append(keys)
                out["distances"].append([d + shift for _, d in hits])
                for name, column in self._columns(keys, include).items():
                    out[name].append(column)
        return {k: v if k == "ids" or k in include else None for k, v in out.items()}


class _BaseClient:
    def __init__(self, path: Optional[str] = None, settings: Any = None):
        self._allow_reset = bool(getattr(settings, "allow_reset", False))
        self._root: Optional[Path] = None if path is None else Path(path)
        self._collections: dict[str, Collection] = {}
        if self._root is not None:
            if (self._root / "chroma.sqlite3").exists():
                raise ValueError(f"{self._root} was written by ChromaDB, whose files hnsw-lite does not read. Convert its collections with "
                                 "`hnsw-lite-migrate chroma DIRECTORY COLLECTION OUTPUT`, or give another path")
            self._root.mkdir(parents=True, exist_ok=True)
            for store in stores(self._root, "chroma"):
                self._collections[store.settings["name"]] = Collection(self, store)

    def heartbeat(self) -> int:
        return time.time_ns()

    def create_collection(self, name: str, configuration: Optional[Mapping[str, Any]] = None, metadata: Optional[Mapping[str, Any]] = None,
                          embedding_function: Optional[Callable] = None, get_or_create: bool = False) -> Collection:
        _check_name(name)
        if name in self._collections:
            if get_or_create:
                return self.get_collection(name, embedding_function)
            raise ValueError(f"Collection {name!r} already exists")
        md = None if metadata is None else plain(metadata, "metadata")
        old, new = md or {}, dict((configuration or {}).get("hnsw") or {})  # settings in either of ChromaDB's two places
        space = str(new.get("space", old.get("hnsw:space", "l2"))).lower()
        if space not in _SPACES:
            raise ValueError(f"Unknown space {space!r}; expected one of {sorted(_SPACES)}")
        settings = {"kind": "chroma", "name": name, "id": str(uuid.uuid4()), "metadata": md, "space": space,
                    "search_ef": int(new.get("ef_search", old.get("hnsw:search_ef", 100)))}
        store = DocStore(settings, _SPACES[space], M=int(new.get("max_neighbors", old.get("hnsw:M", 16))),
                         ef_construction=int(new.get("ef_construction", old.get("hnsw:construction_ef", 200))), directory=new_directory(self._root))
        self._collections[name] = Collection(self, store, embedding_function)
        return self._collections[name]

    def get_collection(self, name: str, embedding_function: Optional[Callable] = None) -> Collection:
        if name not in self._collections:
            raise ValueError(f"Collection {name!r} does not exist")
        collection = self._collections[name]
        if embedding_function is not None:
            collection._embed = embedding_function
        return collection

    def get_or_create_collection(self, name: str, configuration: Optional[Mapping[str, Any]] = None, metadata: Optional[Mapping[str, Any]] = None,
                                 embedding_function: Optional[Callable] = None) -> Collection:
        return self.create_collection(name, configuration, metadata, embedding_function, get_or_create=True)

    def delete_collection(self, name: str) -> None:
        self.get_collection(name)._store.destroy()
        del self._collections[name]

    def list_collections(self) -> list[Collection]:
        return list(self._collections.values())

    def count_collections(self) -> int:
        return len(self._collections)

    def reset(self) -> bool:
        """Deletes every collection, and nothing else in the directory."""
        if not self._allow_reset:
            raise AuthorizationError("Reset is disabled by config: pass settings=Settings(allow_reset=True)")
        for name in list(self._collections):
            self.delete_collection(name)
        return True


def Client(settings: Any = None, tenant: Optional[str] = None, database: Optional[str] = None) -> _BaseClient:
    if getattr(settings, "chroma_server_host", None):
        _server()
    if getattr(settings, "is_persistent", False):
        return PersistentClient(settings.persist_directory, settings, tenant, database)
    return EphemeralClient(settings, tenant, database)


def _one_database(tenant: Optional[str], database: Optional[str]) -> None:
    if tenant not in (None, "default_tenant") or database not in (None, "default_database"):
        raise NotImplementedError("hnsw-lite has no tenants or databases here: use a directory for each")


def EphemeralClient(settings: Any = None, tenant: Optional[str] = None, database: Optional[str] = None) -> _BaseClient:
    _one_database(tenant, database)
    return _BaseClient(None, settings)


def PersistentClient(path="./chroma", settings: Any = None, tenant: Optional[str] = None, database: Optional[str] = None) -> _BaseClient:
    _one_database(tenant, database)
    return _BaseClient(os.fspath(path), settings)


def _server(*args: Any, **kwargs: Any):
    raise NotImplementedError("hnsw_lite_lib.chromadb runs inside your process and cannot connect to a Chroma server; use the chromadb package for that")


HttpClient = CloudClient = _server
