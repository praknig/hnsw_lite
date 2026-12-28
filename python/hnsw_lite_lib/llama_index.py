"""A LlamaIndex vector store (pip install "hnsw-lite-lib[llama-index]").

    from hnsw_lite_lib.llama_index import HnswLiteVectorStore

    store = HnswLiteVectorStore(dim=1536, path="nodes.db")        # or HnswLiteVectorStore(): in memory
    index = VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=store))
    index = VectorStoreIndex.from_vector_store(store)             # later: opened again
    index.as_retriever(vector_store_query_mode="hybrid", alpha=0.7)

Query modes: default, mmr, text_search and sparse (both BM25) and hybrid (both together;
alpha 1: vectors only, 0: text only).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, List, Optional, Sequence

try:
    from llama_index.core.bridge.pydantic import PrivateAttr
    from llama_index.core.schema import BaseNode, MetadataMode
    from llama_index.core.vector_stores.types import (
        BasePydanticVectorStore,
        FilterCondition,
        FilterOperator,
        MetadataFilters,
        VectorStoreQuery,
        VectorStoreQueryMode,
        VectorStoreQueryResult,
    )
    from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict
except ImportError as e:  # pragma: no cover
    raise ImportError('hnsw_lite_lib.llama_index needs llama-index-core: pip install "hnsw-lite-lib[llama-index]"') from e

from . import Collection, Filter, as_filter
from ._rag import EXTRA, check_collection, new_collection, similarity, split_metadata

__all__ = ["HnswLiteVectorStore", "to_filter"]

_NODE_ID = "_node_id"  # a field with the node's id, to filter by


def _one(f) -> Filter:
    key, op, v = f.key, FilterOperator(f.operator), f.value
    if op == FilterOperator.IS_EMPTY:
        return ~Filter.exists(key)
    if v is None:
        raise ValueError(f"filter: {key!r} {op.value} needs a value")
    simple = {FilterOperator.EQ: "$eq", FilterOperator.GT: "$gt", FilterOperator.GTE: "$gte", FilterOperator.LT: "$lt", FilterOperator.LTE: "$lte",
              FilterOperator.IN: "$in", FilterOperator.ANY: "$has_any", FilterOperator.ALL: "$has_all"}
    if op in simple:
        return as_filter({key: {simple[op]: v}})
    if op == FilterOperator.NE:  # as elsewhere in LlamaIndex, true of a node without the field
        return ~as_filter({key: {"$eq": v}})
    if op == FilterOperator.NIN:
        return ~as_filter({key: {"$in": v}})
    if op == FilterOperator.CONTAINS:
        return as_filter({key: {"$has": v}})
    raise ValueError(f"filter: the operator {op.value!r} is not supported")


def to_filter(filters: Optional[MetadataFilters]) -> Optional[Filter]:
    """LlamaIndex's filters as a hnsw_lite one (None: everything)."""
    if filters is None or not filters.filters:
        return None
    parts = [to_filter(f) if isinstance(f, MetadataFilters) else _one(f) for f in filters.filters]
    parts = [Filter.all() if p is None else p for p in parts]
    condition = filters.condition or FilterCondition.AND
    out = parts[0]
    for p in parts[1:]:
        out = out & p if condition == FilterCondition.AND else out | p
    return ~out if condition == FilterCondition.NOT else out


def _both(*filters: Optional[Filter]) -> Optional[Filter]:
    out = None
    for f in filters:
        if f is not None:
            out = f if out is None else out & f
    return out


class HnswLiteVectorStore(BasePydanticVectorStore):
    """Nodes and their embeddings in a hnsw_lite Collection.

    collection: an existing one made with string_ids=True, or a Tenant of one; else one is
    made: with `path` (and then dim), durable; without, in memory. Other keywords are
    Collection's (metric, preset, schema, durability, stem, ...)."""

    stores_text: bool = True
    flat_metadata: bool = False
    _collection: Any = PrivateAttr(default=None)
    _options: dict = PrivateAttr(default_factory=dict)

    def __init__(self, collection=None, *, path: Optional[str] = None, dim: Optional[int] = None, **options: Any) -> None:
        super().__init__(stores_text=True)
        if collection is not None:
            if path is not None or dim is not None or options:
                raise ValueError("give either a collection or the settings of a new one")
            check_collection(collection)
        elif path is not None:
            if not dim:
                raise ValueError("a store with a path needs dim, the length of its embeddings")
            collection = new_collection(dim, {**options, "path": path})
        elif dim is not None:
            collection = new_collection(dim, options)
        self._collection = collection
        self._options = dict(options)

    @classmethod
    def class_name(cls) -> str:
        return "HnswLiteVectorStore"

    @property
    def client(self) -> Any:
        """The Collection (or Tenant); None before the first nodes, if dim is not known yet."""
        return self._collection

    # -- changes
    def add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> List[str]:
        """Adds nodes with embeddings, replacing those with the same ids. An error leaves the
        ones before it stored."""
        nodes = list(nodes)
        if not nodes:
            return []
        vectors = [n.get_embedding() for n in nodes]
        if self._collection is None:
            self._collection = new_collection(len(vectors[0]), self._options)
        schema = self._collection.schema()
        fields = []
        for n in nodes:
            stored = split_metadata(node_to_metadata_dict(n, remove_text=True, flat_metadata=self.flat_metadata), schema)
            stored.pop(EXTRA, None)  # (the node's JSON has everything)
            stored[_NODE_ID] = n.node_id
            fields.append(stored)
        self._collection.upsert_many([n.node_id for n in nodes], vectors, [n.get_content(metadata_mode=MetadataMode.NONE) or "" for n in nodes],
                                     metadata=fields)
        return [n.node_id for n in nodes]

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        """Deletes the nodes of a document."""
        if self._collection is not None:
            self._collection.remove_where(Filter.eq("ref_doc_id", ref_doc_id))

    def delete_nodes(self, node_ids: Optional[List[str]] = None, filters: Optional[MetadataFilters] = None, **delete_kwargs: Any) -> None:
        """Deletes the nodes with these ids, those the filters match, or with both given,
        those that meet both."""
        which = self._which(node_ids, filters)
        if which is None:
            raise ValueError("delete_nodes: give node_ids or filters (clear() deletes everything)")
        if self._collection is not None:
            self._collection.remove_where(which)

    def clear(self) -> None:
        if self._collection is not None:
            self._collection.remove_where(Filter.all())

    # -- reads
    @staticmethod
    def _which(node_ids: Optional[List[str]], filters: Optional[MetadataFilters], doc_ids: Optional[List[str]] = None) -> Optional[Filter]:
        return _both(None if node_ids is None else Filter.in_(_NODE_ID, list(node_ids)),
                     None if doc_ids is None else Filter.in_("ref_doc_id", list(doc_ids)), to_filter(filters))

    @staticmethod
    def _node(found: dict) -> BaseNode:
        return metadata_dict_to_node(found["metadata"], text=found["text"])

    def get_nodes(self, node_ids: Optional[List[str]] = None, filters: Optional[MetadataFilters] = None) -> List[BaseNode]:
        """The nodes with these ids (in this order; unknown ones left out) that the filters
        match; without either, every node."""
        if self._collection is None:
            return []
        found = [self._node(d) for d in self._collection.documents(filter=self._which(node_ids, filters), with_vectors=False)]
        if node_ids is not None:
            by_id = {n.node_id: n for n in found}
            found = [by_id[i] for i in dict.fromkeys(node_ids) if i in by_id]
        return found

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        """`kwargs`: Collection.search()'s (ef, target_recall, timeout, modifiers, rerank, ...).
        Similarities: the cosine or dot product (see also _rag.similarity); the fused score of
        hybrid and mmr queries; the BM25 score of text ones."""
        mode = VectorStoreQueryMode(query.mode)
        text_modes = (VectorStoreQueryMode.TEXT_SEARCH, VectorStoreQueryMode.SPARSE)
        if mode not in (VectorStoreQueryMode.DEFAULT, VectorStoreQueryMode.MMR, VectorStoreQueryMode.HYBRID, *text_modes):
            raise NotImplementedError(f"query mode {mode.value!r} is not supported")
        vector = None if mode in text_modes else query.query_embedding
        text = query.query_str if mode in text_modes or mode == VectorStoreQueryMode.HYBRID else None
        if mode not in text_modes and vector is None:
            raise ValueError(f"a {mode.value} query needs query_embedding")
        if text is None and mode != VectorStoreQueryMode.DEFAULT and mode != VectorStoreQueryMode.MMR:
            raise ValueError(f"a {mode.value} query needs query_str")
        k = query.similarity_top_k
        options = dict(kwargs)
        if mode in text_modes:
            k = query.sparse_top_k or k
        elif mode == VectorStoreQueryMode.HYBRID:
            k = query.hybrid_top_k or k
            if query.alpha is not None:
                if not 0 <= query.alpha <= 1:
                    raise ValueError("alpha must be from 0 to 1")
                options.setdefault("fusion", "weighted")
                options.setdefault("vector_weight", query.alpha)
                options.setdefault("text_weight", 1 - query.alpha)
        elif mode == VectorStoreQueryMode.MMR:
            options.setdefault("diversity", 0.5 if query.mmr_threshold is None else query.mmr_threshold)
        if self._collection is None or k <= 0:
            return VectorStoreQueryResult(nodes=[], similarities=[], ids=[])
        # (LlamaIndex's retriever gives an empty list where it means no restriction.)
        which = self._which(query.node_ids or None, query.filters, query.doc_ids or None)
        hits = self._collection.search(vector, text, k=k, filter=which, with_metadata=True, with_text=True, **options)
        o = self._collection._settings
        plain = mode == VectorStoreQueryMode.DEFAULT and not any(options.get(n) is not None for n in ("modifiers", "diversity", "rerank"))

        def score(h) -> float:
            if plain:
                return similarity(o.metric, h["vector_distance"], o.dim)
            return h["text_score"] if mode in text_modes and h.get("text_score") is not None else h["score"]

        return VectorStoreQueryResult(nodes=[self._node(h) for h in hits], similarities=[score(h) for h in hits], ids=[h["key"] for h in hits])

    # -- the same, without blocking an event loop
    async def async_add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> List[str]:
        return await asyncio.to_thread(self.add, nodes, **kwargs)

    async def adelete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        await asyncio.to_thread(self.delete, ref_doc_id, **delete_kwargs)

    async def adelete_nodes(self, node_ids: Optional[List[str]] = None, filters: Optional[MetadataFilters] = None, **delete_kwargs: Any) -> None:
        await asyncio.to_thread(self.delete_nodes, node_ids, filters, **delete_kwargs)

    async def aclear(self) -> None:
        await asyncio.to_thread(self.clear)

    async def aget_nodes(self, node_ids: Optional[List[str]] = None, filters: Optional[MetadataFilters] = None) -> List[BaseNode]:
        return await asyncio.to_thread(self.get_nodes, node_ids, filters)

    async def aquery(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        return await asyncio.to_thread(self.query, query, **kwargs)

    # -- keeping
    def persist(self, persist_path: str, fs: Any = None) -> None:
        """Writes everything to one file, for from_persist_path(). A store made with path= is
        kept without this; it only makes its log shorter."""
        if self._collection is None:
            return
        if getattr(self._collection, "durable", False):
            self._collection.checkpoint()
            return
        if fs is not None and type(fs).__name__ != "LocalFileSystem":
            raise NotImplementedError("persist: only to the local file system")
        folder = os.path.dirname(os.path.abspath(persist_path))
        os.makedirs(folder, exist_ok=True)
        self._collection.save(persist_path)

    @classmethod
    def from_persist_path(cls, persist_path: str, fs: Any = None) -> "HnswLiteVectorStore":
        if fs is not None and type(fs).__name__ != "LocalFileSystem":
            raise NotImplementedError("from_persist_path: only from the local file system")
        return cls(Collection.load(persist_path))

    def close(self) -> None:
        """Flushes a durable store and lets its directory go."""
        if isinstance(self._collection, Collection):
            self._collection.close()
