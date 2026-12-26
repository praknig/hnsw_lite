"""A drop-in for ChromaDB's local Python API, backed by hnsw_lite.

Change ``import chromadb`` to ``from hnsw_lite_lib import chromadb`` to run local
``Client()``, ``EphemeralClient()``, and ``PersistentClient(path)`` code on top of
hnsw_lite's C++20 SIMD HNSW engine with native ACORN/bitset metadata filtering and
durable WAL persistence.

Distance conventions match ChromaDB 1.x:
* ``"l2"`` (default): squared L2 distance.
* ``"cosine"``: ``1 - cos``.
* ``"ip"``: ``1 - dot``.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from . import Filter, HnswIndex, HnswParams, Metric, OriginalsKind, as_filter

__all__ = [
    "Client",
    "EphemeralClient",
    "PersistentClient",
    "Collection",
]

_SPACES = {
    "l2": Metric.L2,
    "cosine": Metric.COSINE,
    "ip": Metric.INNER_PRODUCT,
}


def _to_chroma_dist(space: str, d: float) -> float:
    return float(d) + 1.0 if space == "ip" else float(d)


def _match_doc_filter(doc: Optional[str], clause: Optional[Mapping[str, Any]]) -> bool:
    if clause is None:
        return True
    if not isinstance(clause, Mapping):
        raise ValueError("where_document must be a dict")
    if "$and" in clause:
        return all(_match_doc_filter(doc, sub) for sub in clause["$and"])
    if "$or" in clause:
        return any(_match_doc_filter(doc, sub) for sub in clause["$or"])
    if "$contains" in clause:
        return doc is not None and str(clause["$contains"]) in doc
    if "$not_contains" in clause:
        return doc is None or str(clause["$not_contains"]) not in doc
    raise ValueError(f"Unsupported where_document operator: {list(clause.keys())}")


def _to_hl_filter(where: Optional[Mapping[str, Any]]) -> Optional[Filter]:
    if where is None:
        return None
    if not isinstance(where, Mapping):
        raise ValueError("where must be a dict")
    if not where:
        return None
    return as_filter(where)


class Collection:
    def __init__(
        self,
        name: str,
        *,
        metadata: Optional[dict[str, Any]] = None,
        embedding_function: Optional[Callable[[list[str]], list[list[float]]]] = None,
        persist_dir: Optional[Path] = None,
    ):
        self.name: str = str(name)
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self._ef_fn = embedding_function
        self._persist_dir: Optional[Path] = persist_dir

        space = str(self.metadata.get("hnsw:space", "l2")).lower()
        if space not in _SPACES:
            raise ValueError(f"Unsupported hnsw:space {space!r}; expected one of {sorted(_SPACES)}")
        self._space: str = space
        self._metric = _SPACES[space]

        self._dim: int = 0
        self._index: Optional[HnswIndex] = None
        self._next_int_id: int = 0
        self._str_to_int: dict[str, int] = {}
        self._int_to_str: dict[int, str] = {}
        self._docs: dict[str, Optional[str]] = {}
        self._metas: dict[str, Optional[dict[str, Any]]] = {}
        self._indexed_fields: set[str] = set()

        if self._persist_dir is not None:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._load_state()

    def _state_path(self) -> Path:
        assert self._persist_dir is not None
        return self._persist_dir / "chroma_state.json"

    def _index_path(self) -> Path:
        assert self._persist_dir is not None
        return self._persist_dir / "index.hnsw"

    def _save_state(self) -> None:
        if self._persist_dir is None:
            return
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        if self._index is not None:
            tmp_idx = self._persist_dir / "index.hnsw.tmp"
            self._index.save(str(tmp_idx))
            tmp_idx.replace(self._index_path())
        state = {
            "name": self.name,
            "metadata": self.metadata,
            "space": self._space,
            "dim": self._dim,
            "next_int_id": self._next_int_id,
            "str_to_int": self._str_to_int,
            "docs": self._docs,
            "metas": self._metas,
            "indexed_fields": sorted(self._indexed_fields),
        }
        tmp_state = self._persist_dir / "chroma_state.json.tmp"
        tmp_state.write_text(json.dumps(state))
        tmp_state.replace(self._state_path())

    def _load_state(self) -> None:
        sp = self._state_path()
        if not sp.is_file():
            self._save_state()
            return
        state = json.loads(sp.read_text())
        self.name = state["name"]
        self.metadata = state.get("metadata", {})
        self._space = state.get("space", "l2")
        self._metric = _SPACES[self._space]
        self._dim = int(state.get("dim", 0))
        self._next_int_id = int(state.get("next_int_id", 0))
        self._str_to_int = {str(k): int(v) for k, v in state.get("str_to_int", {}).items()}
        self._int_to_str = {int(v): str(k) for k, v in self._str_to_int.items()}
        self._docs = dict(state.get("docs", {}))
        self._metas = dict(state.get("metas", {}))
        self._indexed_fields = set(state.get("indexed_fields", []))
        if self._index_path().is_file():
            self._index = HnswIndex.load(str(self._index_path()))

    def _ensure_index(self, dim: int) -> None:
        if self._index is not None:
            if int(dim) != self._dim:
                raise ValueError(f"Embedding dimension {dim} does not match collection dimension {self._dim}")
            return
        self._dim = int(dim)
        params = HnswParams()
        params.M = int(self.metadata.get("hnsw:M", 16))
        params.ef_construction = int(self.metadata.get("hnsw:construction_ef", 200))
        if self._metric == Metric.COSINE:
            params.quantization.originals = OriginalsKind.EXACT
        self._index = HnswIndex(self._dim, self._metric, params)

    def _maybe_index_fields(self, metas: list[Optional[dict[str, Any]]]) -> None:
        if self._index is None:
            return
        for m in metas:
            if not m:
                continue
            for k, v in m.items():
                if k in self._indexed_fields:
                    continue
                if isinstance(v, (str, bool)):
                    try:
                        self._index.create_payload_index(k)
                        self._indexed_fields.add(k)
                    except Exception:
                        pass

    def _resolve_embeddings(self, embeddings, documents) -> np.ndarray:
        if embeddings is not None:
            arr = np.asarray(embeddings, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return np.ascontiguousarray(arr)
        if documents is not None and self._ef_fn is not None:
            emb = self._ef_fn(list(documents))
            arr = np.asarray(emb, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return np.ascontiguousarray(arr)
        raise ValueError("Either embeddings or documents with an embedding_function must be provided")

    def count(self) -> int:
        return len(self._str_to_int)

    def modify(self, name: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> None:
        if name is not None:
            self.name = str(name)
        if metadata is not None:
            self.metadata.update(metadata)
        self._save_state()

    def _normalize_batch(self, ids, embeddings, metadatas, documents):
        id_list = [str(ids)] if isinstance(ids, str) else [str(i) for i in ids]
        n = len(id_list)
        if len(set(id_list)) != n:
            raise ValueError("Duplicate IDs in batch")
        doc_list = None
        if documents is not None:
            doc_list = [documents] if isinstance(documents, str) else list(documents)
            if len(doc_list) != n:
                raise ValueError("documents length must match ids length")
        meta_list = None
        if metadatas is not None:
            meta_list = [metadatas] if isinstance(metadatas, Mapping) else list(metadatas)
            if len(meta_list) != n:
                raise ValueError("metadatas length must match ids length")
        return id_list, doc_list, meta_list

    def add(
        self,
        ids: Sequence[str] | str,
        embeddings=None,
        metadatas=None,
        documents=None,
    ) -> None:
        id_list, doc_list, meta_list = self._normalize_batch(ids, embeddings, metadatas, documents)
        if not id_list:
            return
        for sid in id_list:
            if sid in self._str_to_int:
                raise ValueError(f"ID {sid!r} already exists; use upsert() or update()")
        vecs = self._resolve_embeddings(embeddings, doc_list)
        if vecs.shape[0] != len(id_list):
            raise ValueError("embeddings length must match ids length")
        self._ensure_index(vecs.shape[1])

        int_ids = np.empty(len(id_list), dtype=np.uint64)
        clean_metas: list[Optional[dict[str, Any]]] = []
        for i, sid in enumerate(id_list):
            iid = self._next_int_id
            self._next_int_id += 1
            int_ids[i] = iid
            self._str_to_int[sid] = iid
            self._int_to_str[iid] = sid
            self._docs[sid] = doc_list[i] if doc_list is not None else None
            m = dict(meta_list[i]) if (meta_list is not None and meta_list[i] is not None) else None
            self._metas[sid] = m
            clean_metas.append(m if m else {})

        assert self._index is not None
        self._index.add(int_ids, vecs, clean_metas)
        self._maybe_index_fields(clean_metas)
        self._save_state()

    def upsert(
        self,
        ids: Sequence[str] | str,
        embeddings=None,
        metadatas=None,
        documents=None,
    ) -> None:
        id_list, doc_list, meta_list = self._normalize_batch(ids, embeddings, metadatas, documents)
        if not id_list:
            return
        vecs = self._resolve_embeddings(embeddings, doc_list)
        if vecs.shape[0] != len(id_list):
            raise ValueError("embeddings length must match ids length")
        self._ensure_index(vecs.shape[1])
        assert self._index is not None

        new_rows = []
        new_int_ids = []
        new_metas = []
        for i, sid in enumerate(id_list):
            m = dict(meta_list[i]) if (meta_list is not None and meta_list[i] is not None) else None
            doc = doc_list[i] if doc_list is not None else None
            if sid in self._str_to_int:
                iid = self._str_to_int[sid]
                self._index.update(iid, vecs[i])
                if m is not None:
                    self._index.set_metadata(iid, m)
                    self._metas[sid] = m
                if doc_list is not None:
                    self._docs[sid] = doc
            else:
                iid = self._next_int_id
                self._next_int_id += 1
                self._str_to_int[sid] = iid
                self._int_to_str[iid] = sid
                self._docs[sid] = doc
                self._metas[sid] = m
                new_rows.append(i)
                new_int_ids.append(iid)
                new_metas.append(m if m else {})

        if new_rows:
            self._index.add(
                np.asarray(new_int_ids, dtype=np.uint64),
                np.ascontiguousarray(vecs[new_rows]),
                new_metas,
            )
            self._maybe_index_fields(new_metas)
        self._save_state()

    def update(
        self,
        ids: Sequence[str] | str,
        embeddings=None,
        metadatas=None,
        documents=None,
    ) -> None:
        id_list, doc_list, meta_list = self._normalize_batch(ids, embeddings, metadatas, documents)
        vecs = self._resolve_embeddings(embeddings, doc_list) if (embeddings is not None or (doc_list is not None and self._ef_fn is not None)) else None
        for i, sid in enumerate(id_list):
            if sid not in self._str_to_int:
                continue
            iid = self._str_to_int[sid]
            if vecs is not None and self._index is not None:
                self._index.update(iid, vecs[i])
            if meta_list is not None and meta_list[i] is not None and self._index is not None:
                m = dict(meta_list[i])
                self._index.set_metadata(iid, m)
                self._metas[sid] = m
            if doc_list is not None:
                self._docs[sid] = doc_list[i]
        self._save_state()

    def _matching_str_ids(
        self,
        ids: Optional[Sequence[str]] = None,
        where: Optional[Mapping[str, Any]] = None,
        where_document: Optional[Mapping[str, Any]] = None,
    ) -> list[str]:
        if ids is not None:
            candidates = [str(i) for i in ([ids] if isinstance(ids, str) else ids) if str(i) in self._str_to_int]
        else:
            candidates = list(self._str_to_int.keys())

        if where is not None and self._index is not None and len(self._index) > 0:
            hl_f = _to_hl_filter(where)
            if hl_f is not None:
                # Use hnsw_lite's native filter evaluation via search/count_where.
                k_all = len(self._index)
                matched_int, _ = self._index.search(np.zeros(self._dim, dtype=np.float32), k=k_all, ef=max(k_all, 64), filter=hl_f)
                allowed = {self._int_to_str[int(i)] for i in matched_int if int(i) in self._int_to_str}
                candidates = [sid for sid in candidates if sid in allowed]

        if where_document is not None:
            candidates = [sid for sid in candidates if _match_doc_filter(self._docs.get(sid), where_document)]
        return candidates

    def get(
        self,
        ids=None,
        where: Optional[Mapping[str, Any]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        where_document: Optional[Mapping[str, Any]] = None,
        include: Sequence[str] = ("metadatas", "documents"),
    ) -> dict[str, Any]:
        inc = set(include)
        matched = self._matching_str_ids(ids=ids, where=where, where_document=where_document)
        start = int(offset) if offset else 0
        matched = matched[start : (start + int(limit)) if limit is not None else None]

        out: dict[str, Any] = {
            "ids": matched,
            "embeddings": None,
            "documents": None,
            "metadatas": None,
        }
        if "documents" in inc:
            out["documents"] = [self._docs.get(sid) for sid in matched]
        if "metadatas" in inc:
            out["metadatas"] = [self._metas.get(sid) for sid in matched]
        if "embeddings" in inc:
            out["embeddings"] = [
                np.asarray(self._index.get_vector(self._str_to_int[sid]), dtype=np.float32).tolist()
                for sid in matched
            ] if self._index is not None else []
        return out

    def peek(self, limit: int = 10) -> dict[str, Any]:
        return self.get(limit=limit, include=("embeddings", "metadatas", "documents"))

    def delete(
        self,
        ids=None,
        where: Optional[Mapping[str, Any]] = None,
        where_document: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if ids is None and where is None and where_document is None:
            raise ValueError("Must provide at least one of ids, where, or where_document")
        targets = self._matching_str_ids(ids=ids, where=where, where_document=where_document)
        for sid in targets:
            iid = self._str_to_int.pop(sid, None)
            if iid is not None:
                self._int_to_str.pop(iid, None)
                if self._index is not None:
                    self._index.remove(iid)
            self._docs.pop(sid, None)
            self._metas.pop(sid, None)
        self._save_state()

    def query(
        self,
        query_embeddings=None,
        query_texts=None,
        n_results: int = 10,
        where: Optional[Mapping[str, Any]] = None,
        where_document: Optional[Mapping[str, Any]] = None,
        include: Sequence[str] = ("metadatas", "documents", "distances"),
    ) -> dict[str, Any]:
        q_texts = [query_texts] if isinstance(query_texts, str) else query_texts
        queries = self._resolve_embeddings(query_embeddings, q_texts)
        inc = set(include)
        n_q = queries.shape[0]
        k = int(n_results)

        res_ids: list[list[str]] = []
        res_dists: list[list[float]] = []
        res_metas: list[list[Optional[dict[str, Any]]]] = []
        res_docs: list[list[Optional[str]]] = []
        res_embs: list[list[list[float]]] = []

        if self._index is None or len(self._index) == 0 or k <= 0:
            for _ in range(n_q):
                res_ids.append([])
                res_dists.append([])
                res_metas.append([])
                res_docs.append([])
                res_embs.append([])
        else:
            hl_filter = _to_hl_filter(where)
            ef_search = max(int(self.metadata.get("hnsw:search_ef", 100)), k * 2)
            for row in range(n_q):
                q = queries[row]
                if where_document is None:
                    ids_arr, dists_arr = self._index.search(q, k=min(k, len(self._index)), ef=ef_search, filter=hl_filter)
                    pairs = [(self._int_to_str[int(i)], _to_chroma_dist(self._space, float(d))) for i, d in zip(ids_arr, dists_arr)]
                else:
                    # Over-fetch until k results satisfy where_document.
                    fetch = min(len(self._index), max(k * 4, 32))
                    while True:
                        ids_arr, dists_arr = self._index.search(q, k=fetch, ef=max(ef_search, fetch), filter=hl_filter)
                        pairs = [
                            (self._int_to_str[int(i)], _to_chroma_dist(self._space, float(d)))
                            for i, d in zip(ids_arr, dists_arr)
                            if _match_doc_filter(self._docs.get(self._int_to_str[int(i)]), where_document)
                        ]
                        if len(pairs) >= k or fetch >= len(self._index):
                            pairs = pairs[:k]
                            break
                        fetch = min(len(self._index), fetch * 2)

                sids = [p[0] for p in pairs]
                res_ids.append(sids)
                if "distances" in inc:
                    res_dists.append([p[1] for p in pairs])
                if "metadatas" in inc:
                    res_metas.append([self._metas.get(s) for s in sids])
                if "documents" in inc:
                    res_docs.append([self._docs.get(s) for s in sids])
                if "embeddings" in inc:
                    res_embs.append(
                        [np.asarray(self._index.get_vector(self._str_to_int[s]), dtype=np.float32).tolist() for s in sids]
                    )

        return {
            "ids": res_ids,
            "distances": res_dists if "distances" in inc else None,
            "metadatas": res_metas if "metadatas" in inc else None,
            "documents": res_docs if "documents" in inc else None,
            "embeddings": res_embs if "embeddings" in inc else None,
        }


class _BaseClient:
    def __init__(self, path: Optional[str] = None):
        self._root: Optional[Path] = Path(path) if path is not None else None
        self._collections: dict[str, Collection] = {}
        if self._root is not None:
            self._root.mkdir(parents=True, exist_ok=True)
            for child in sorted(self._root.iterdir()):
                if child.is_dir() and (child / "chroma_state.json").is_file():
                    col = Collection(child.name, persist_dir=child)
                    self._collections[col.name] = col

    def heartbeat(self) -> int:
        return time.time_ns()

    def create_collection(
        self,
        name: str,
        metadata: Optional[dict[str, Any]] = None,
        embedding_function=None,
        get_or_create: bool = False,
    ) -> Collection:
        if name in self._collections:
            if get_or_create:
                return self._collections[name]
            raise ValueError(f"Collection {name!r} already exists")
        pdir = (self._root / name) if self._root is not None else None
        col = Collection(name, metadata=metadata, embedding_function=embedding_function, persist_dir=pdir)
        self._collections[name] = col
        return col

    def get_collection(self, name: str, embedding_function=None) -> Collection:
        if name not in self._collections:
            raise ValueError(f"Collection {name!r} does not exist")
        col = self._collections[name]
        if embedding_function is not None:
            col._ef_fn = embedding_function
        return col

    def get_or_create_collection(
        self,
        name: str,
        metadata: Optional[dict[str, Any]] = None,
        embedding_function=None,
    ) -> Collection:
        return self.create_collection(
            name=name,
            metadata=metadata,
            embedding_function=embedding_function,
            get_or_create=True,
        )

    def delete_collection(self, name: str) -> None:
        if name not in self._collections:
            raise ValueError(f"Collection {name!r} does not exist")
        self._collections.pop(name)
        if self._root is not None and (self._root / name).exists():
            shutil.rmtree(self._root / name)

    def list_collections(self) -> list[Collection]:
        return list(self._collections.values())

    def reset(self) -> bool:
        self._collections.clear()
        if self._root is not None and self._root.exists():
            for child in self._root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        return True


def Client() -> _BaseClient:
    return _BaseClient(path=None)


def EphemeralClient() -> _BaseClient:
    return _BaseClient(path=None)


def PersistentClient(path: str = "./chroma") -> _BaseClient:
    return _BaseClient(path=os.fspath(path))
