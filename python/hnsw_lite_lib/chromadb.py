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
* In-memory clients of one process share their collections, as ChromaDB's do.
* Several clients and processes may use a directory at once, as long as its file system has
  locks (a network drive may not). Each sees the others' changes, and reads a collection
  again after one.
* Empty lists of ids, two operators in one condition and a ``$in`` of mixed types are accepted.
"""

from __future__ import annotations

import copy
import os
import re
import time
import types
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import numpy as np

from . import Filter, Metric
from ._docstore import Catalog, Deleted, DocStore, all_of, any_of, plain

__all__ = ["AuthorizationError", "Client", "CloudClient", "Collection", "EphemeralClient", "HttpClient", "PersistentClient", "Settings", "errors"]

_SPACES = {"l2": Metric.L2, "cosine": Metric.COSINE, "ip": Metric.INNER_PRODUCT}
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]")


class ChromaError(Exception):
    """What ChromaDB's own errors derive from. Those here are ValueErrors as well."""


class NotFoundError(ChromaError, ValueError):
    """There is no such collection (any more)."""


class InternalError(ChromaError, ValueError):
    """The collection exists already."""


class DuplicateIDError(ChromaError, ValueError):
    """An id given twice in one call."""


class InvalidArgumentError(ChromaError, ValueError):
    """An embedding of another length than the collection's."""


class AuthorizationError(ChromaError):
    """reset() without Settings(allow_reset=True)."""


errors = types.SimpleNamespace(ChromaError=ChromaError, NotFoundError=NotFoundError, InternalError=InternalError, DuplicateIDError=DuplicateIDError,
                               InvalidArgumentError=InvalidArgumentError, AuthorizationError=AuthorizationError)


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


def _twice(ids: list) -> str:
    seen: set = set()
    return ", ".join(sorted({i for i in ids if i in seen or seen.add(i)}))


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

    @contextmanager
    def _reading(self) -> Iterator[DocStore]:
        """The collection as it is now; NotFoundError if it was deleted, here or elsewhere."""
        try:
            with self._store.reading():
                yield self._store
        except Deleted:
            raise NotFoundError(f"Collection [{self._store.settings['name']}] does not exist") from None

    @contextmanager
    def _writing(self) -> Iterator[DocStore]:
        try:
            with self._store.writing():
                yield self._store
        except Deleted:
            raise NotFoundError(f"Collection [{self._store.settings['name']}] does not exist") from None

    @property
    def name(self) -> str:
        return self._store.settings["name"]

    @property
    def id(self) -> uuid.UUID:
        return uuid.UUID(self._store.settings["id"])

    @property
    def metadata(self) -> Optional[dict]:
        return copy.deepcopy(self._store.settings["metadata"])

    @property
    def configuration(self) -> dict:
        settings, build = self._store.settings, self._store.build
        return {"hnsw": {"space": settings["space"], "ef_search": settings["search_ef"], "ef_construction": build["ef_construction"],
                         "max_neighbors": build["M"]}}

    configuration_json = configuration

    def __repr__(self) -> str:
        return f"Collection(name={self.name})"

    def count(self) -> int:
        with self._reading() as store:
            return len(store)

    def modify(self, name: Optional[str] = None, metadata: Optional[Mapping[str, Any]] = None) -> None:
        catalog = self._client._catalog
        with catalog.lock:
            with self._reading() as store:
                settings = dict(store.settings)
            if metadata is not None:
                metadata = plain(metadata, "metadata")
                if str(metadata.get("hnsw:space", settings["space"])).lower() != settings["space"]:
                    raise ValueError("Changing the distance function of a collection once it is created is not supported")
                settings["metadata"] = metadata
            if name is not None and name != settings["name"]:
                if catalog.get(_check_name(name)) is not None:
                    raise InternalError(f"Collection [{name}] already exists")
                settings["name"] = name
            catalog.rename(store, settings)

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
            raise DuplicateIDError(f"Expected IDs to be unique, found duplicates of: {_twice(ids)}")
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
        batch = self._batch(ids, embeddings, metadatas, documents, True)  # (before the lock: embedding may take long)
        if any(m and None in m.values() for m in batch[2]):
            raise TypeError("metadata values may be None only in update() and upsert(), where None removes the key")
        with self._writing() as store:
            self._apply(store, {i: (v, m or None, d) for i, v, m, d in zip(*batch) if i not in store})

    @staticmethod
    def _apply(store: DocStore, changes: dict) -> None:
        for vector, *_ in changes.values():
            if vector is not None and store.dim is not None and len(vector) != store.dim:
                raise InvalidArgumentError(f"Collection expecting embedding with dimension of {store.dim}, got {len(vector)}")
        store.apply(changes)

    def _change(self, batch, adding: bool) -> None:
        with self._writing() as store:
            changes = {}
            for i, vector, metadata, document in zip(*batch):
                old = store.records.get(i)
                if old is None and not adding:
                    continue
                old = old or {"payload": None, "text": None}
                merged = {**(old["payload"] or {}), **(metadata or {})}
                changes[i] = (vector, {k: v for k, v in merged.items() if v is not None} or None, old["text"] if document is None else document)
            self._apply(store, changes)

    def upsert(self, ids, embeddings=None, metadatas=None, documents=None) -> None:
        self._change(self._batch(ids, embeddings, metadatas, documents, True), adding=True)

    def update(self, ids, embeddings=None, metadatas=None, documents=None) -> None:
        """Changes stored documents: metadata is merged (None removes a key), what is not
        given stays, and ids not stored are ignored."""
        self._change(self._batch(ids, embeddings, metadatas, documents, False), adding=False)

    def delete(self, ids=None, where=None, where_document=None) -> dict[str, int]:
        """{"deleted": how many}."""
        if ids is None and where is None and where_document is None:
            raise ValueError("At least one of ids, where, or where_document must be provided in delete.")
        if (where is not None and not where) or (where_document is not None and not where_document):
            raise ValueError("delete: an empty filter would delete everything")
        with self._writing() as store:
            return {"deleted": store.remove(self._matching(ids, where, where_document))}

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
            "uris": [None] * len(keys) if "uris" in include else None,  # (nothing here has a URI or an image)
            "data": [None] * len(keys) if "data" in include else None,
        }

    @staticmethod
    def _include(include: Sequence[str], allowed: Sequence[str]) -> set:
        unknown = set(include) - set(allowed)
        if unknown:
            raise ValueError(f"include: expected some of {sorted(allowed)}, got {sorted(unknown)}")
        return set(include)

    def get(self, ids=None, where=None, limit: Optional[int] = None, offset: Optional[int] = None, where_document=None,
            include: Sequence[str] = ("metadatas", "documents")) -> dict[str, Any]:
        chosen = self._include(include, ("metadatas", "documents", "embeddings", "uris", "data"))
        if ids is not None and not isinstance(ids, str) and len(set(ids)) != len(ids):
            raise DuplicateIDError(f"Expected IDs to be unique, found duplicates of: {_twice(ids)}")
        for what, number in (("limit", limit), ("offset", offset)):
            if number is not None and int(number) < 0:
                raise ValueError(f"get: {what} cannot be negative, got {number}")
        with self._reading():
            keys = self._matching(ids, where, where_document)
            start = int(offset or 0)
            keys = keys[start:None if limit is None else start + int(limit)]
            return {"ids": keys, **self._columns(keys, chosen), "included": list(include)}

    def peek(self, limit: int = 10) -> dict[str, Any]:
        return self.get(limit=limit, include=("embeddings", "metadatas", "documents"))

    def query(self, query_embeddings=None, query_texts=None, n_results: int = 10, where=None, where_document=None,
              include: Sequence[str] = ("metadatas", "documents", "distances"), ids=None) -> dict[str, Any]:
        """The n_results closest documents to each query; with `ids`, of those documents only."""
        chosen = self._include(include, ("metadatas", "documents", "embeddings", "distances", "uris", "data"))
        if int(n_results) <= 0:
            raise ValueError(f"Number of requested results {n_results} cannot be negative, or zero.")
        queries = self._embeddings(query_embeddings, _list(query_texts, str), "query_texts")
        with self._reading() as store:
            filter = _where(store, where) if where else None
            if ids is not None:
                named = store.among([ids] if isinstance(ids, str) else set(ids))
                filter = named if filter is None else filter & named
            if where_document:
                texts = store.among(k for k, r in store.records.items() if _match_document(r["text"], where_document))
                filter = texts if filter is None else filter & texts
            ef = max(int(store.settings["search_ef"]), int(n_results) * 2)
            shift = 1.0 if store.settings["space"] == "ip" else 0.0  # Chroma's "ip" is 1 - dot, hnsw_lite's -dot
            out: dict[str, Any] = {"ids": [], "distances": [], "metadatas": [], "documents": [], "embeddings": [], "uris": [], "data": []}
            for q in queries:
                if store.dim is not None and len(q) != store.dim:
                    raise InvalidArgumentError(f"Collection expecting embedding with dimension of {store.dim}, got {len(q)}")
                hits = store.search(q, int(n_results), ef, filter)
                keys = [k for k, _ in hits]
                out["ids"].append(keys)
                out["distances"].append([d + shift for _, d in hits])
                for name, column in self._columns(keys, chosen).items():
                    out[name].append(column)
        return {**{k: v if k == "ids" or k in chosen else None for k, v in out.items()}, "included": list(include)}


# What a configuration may hold (ChromaDB 1.5). Of these, the space, ef_search, ef_construction and
# max_neighbors are used; the others tune ChromaDB's own storage and threads, which are not here.
_SETTINGS = {
    "hnsw": {"space", "ef_construction", "max_neighbors", "ef_search", "num_threads", "batch_size", "sync_threshold", "resize_factor"},
    "spann": {"space", "ef_construction", "max_neighbors", "ef_search", "search_nprobe", "write_nprobe", "reassign_neighbor_count",
              "split_threshold", "merge_threshold"},
}


def _index_settings(configuration: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The settings of the index, whichever kind they were written for: every collection is an HNSW graph here."""
    given = {k: v for k, v in (configuration or {}).items() if v is not None}
    if "hnsw" in given and "spann" in given:
        raise ValueError("hnsw and spann cannot both be provided")
    for kind, known in _SETTINGS.items():
        if kind in given:
            settings = {k: v for k, v in dict(given[kind]).items() if v is not None}
            unknown = sorted(set(settings) - known)
            if unknown:
                raise InvalidArgumentError(f"Unknown {kind} configuration: {', '.join(unknown)}")
            return settings
    return {}


_MEMORY = Catalog(None, "chroma")  # as in ChromaDB, the in-memory clients of a process share their collections


class _BaseClient:
    def __init__(self, path: Optional[str] = None, settings: Any = None):
        self._allow_reset = bool(getattr(settings, "allow_reset", False))
        root = None if path is None else Path(path)
        if root is not None and (root / "chroma.sqlite3").exists():
            raise ValueError(f"{root} was written by ChromaDB, whose files hnsw-lite does not read. Convert its collections with "
                             "`hnsw-lite-migrate chroma DIRECTORY COLLECTION OUTPUT`, or give another path")
        self._catalog = _MEMORY if root is None else Catalog(root, "chroma")

    def _collection(self, store: DocStore, embedding_function: Optional[Callable] = None) -> Collection:
        if store.view is None:
            store.view = Collection(self, store)
        if embedding_function is not None:
            store.view._embed = embedding_function
        return store.view

    def heartbeat(self) -> int:
        return time.time_ns()

    def create_collection(self, name: str, configuration: Optional[Mapping[str, Any]] = None, metadata: Optional[Mapping[str, Any]] = None,
                          embedding_function: Optional[Callable] = None, get_or_create: bool = False) -> Collection:
        _check_name(name)
        with self._catalog.lock:
            store = self._catalog.get(name)
            if store is not None:
                if get_or_create:
                    return self._collection(store, embedding_function)
                raise InternalError(f"Collection [{name}] already exists")
            md = None if metadata is None else plain(metadata, "metadata")
            old, new = md or {}, _index_settings(configuration)  # settings in either of ChromaDB's two places
            space = str(new.get("space", old.get("hnsw:space", "l2"))).lower()
            if space not in _SPACES:
                raise ValueError(f"Unknown space {space!r}; expected one of {sorted(_SPACES)}")
            settings = {"kind": "chroma", "name": name, "id": str(uuid.uuid4()), "metadata": md, "space": space,
                        "search_ef": int(new.get("ef_search", old.get("hnsw:search_ef", 100)))}
            store = self._catalog.create(settings, _SPACES[space], M=int(new.get("max_neighbors", old.get("hnsw:M", 16))),
                                         ef_construction=int(new.get("ef_construction", old.get("hnsw:construction_ef", 200))))
            return self._collection(store, embedding_function)

    def get_collection(self, name: str, embedding_function: Optional[Callable] = None) -> Collection:
        store = self._catalog.get(name)
        if store is None:
            raise NotFoundError(f"Collection [{name}] does not exist")
        return self._collection(store, embedding_function)

    def get_or_create_collection(self, name: str, configuration: Optional[Mapping[str, Any]] = None, metadata: Optional[Mapping[str, Any]] = None,
                                 embedding_function: Optional[Callable] = None) -> Collection:
        return self.create_collection(name, configuration, metadata, embedding_function, get_or_create=True)

    def delete_collection(self, name: str) -> None:
        if not self._catalog.delete(name):
            raise NotFoundError(f"Collection [{name}] does not exist")

    def list_collections(self, limit: Optional[int] = None, offset: Optional[int] = None) -> list[Collection]:
        start = int(offset or 0)
        names = self._catalog.names()[start:None if limit is None else start + int(limit)]
        return [self._collection(s) for s in map(self._catalog.get, names) if s is not None]

    def count_collections(self) -> int:
        return len(self._catalog.names())

    def reset(self) -> bool:
        """Deletes every collection, and nothing else in the directory."""
        if not self._allow_reset:
            raise AuthorizationError("Reset is disabled by config: pass settings=Settings(allow_reset=True)")
        for name in self._catalog.names():
            self._catalog.delete(name)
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
