"""A LangChain vector store (pip install "hnsw-lite-lib[langchain]").

    from hnsw_lite_lib.langchain import HnswLiteVectorStore

    store = HnswLiteVectorStore(embeddings, path="docs.db")       # or without path: in memory
    store.add_documents(documents)
    store.similarity_search("query", k=5, filter={"year": {"$gte": 2020}})
    store.as_retriever(search_kwargs={"k": 5, "hybrid": True})    # vectors and BM25 together

Metadata may hold anything JSON can: strings, numbers, booleans and lists of distinct strings
are fields filters can use; the rest just comes back with the document. Dates can be filtered
by, and come back as ISO strings.
"""

from __future__ import annotations

import uuid
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import VectorStore
except ImportError as e:  # pragma: no cover
    raise ImportError('hnsw_lite_lib.langchain needs langchain-core: pip install "hnsw-lite-lib[langchain]"') from e

from . import Collection, Filter
from ._rag import check_collection, join_metadata, new_collection, similarity, split_metadata

__all__ = ["HnswLiteVectorStore"]


class HnswLiteVectorStore(VectorStore):
    """Documents and their embeddings in a hnsw_lite Collection.

    embedding: what turns texts into vectors.
    collection: an existing Collection made with string_ids=True, or a Tenant of one; else one
    is made: with `path`, durable (created, or opened again); without, in memory.
    dim: the embeddings' length; found out by embedding a word if left out.
    hybrid: searches by query text also use BM25, unless they say otherwise.
    Other keywords are Collection's (metric, preset, schema, durability, stem, ...).

    Searches take, besides k: filter (a dict or Filter, see hnsw_lite_lib.as_filter), hybrid,
    and Collection.search()'s ef, target_recall, timeout, modifiers, diversity, vector_weight,
    text_weight, fusion, rerank, ...
    """

    def __init__(self, embedding: Embeddings, *, collection=None, path: Optional[str] = None, dim: Optional[int] = None,
                 hybrid: bool = False, **options: Any) -> None:
        self._embedding = embedding
        self._hybrid = hybrid
        self._options = dict(options)
        if collection is not None:
            if path is not None or dim is not None or options:
                raise ValueError("give either a collection or the settings of a new one")
            check_collection(collection)
        elif path is not None:
            collection = new_collection(dim or len(embedding.embed_query("dimension")), {**options, "path": path})
        elif dim is not None:
            collection = new_collection(dim, options)
        self._collection = collection  # None: made when the first documents tell the dimension

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    @property
    def collection(self):
        """The Collection (or Tenant) behind this; None before the first documents, if its
        dimension is not known yet."""
        return self._collection

    # -- changes
    def add_texts(self, texts: Iterable[str], metadatas: Optional[List[dict]] = None, *, ids: Optional[Sequence[Optional[str]]] = None,
                  **kwargs: Any) -> List[str]:
        """Adds texts, replacing those stored under the same ids. An error leaves the
        ones before it stored."""
        texts = list(texts)
        return self.add_embeddings(texts, self._embedding.embed_documents(texts) if texts else [], metadatas, ids=ids)

    def add_embeddings(self, texts: Sequence[str], embeddings, metadatas: Optional[Sequence[Optional[dict]]] = None, *,
                       ids: Optional[Sequence[Optional[str]]] = None) -> List[str]:
        """As add_texts(), for embeddings you have already."""
        texts = list(texts)
        metadatas = [None] * len(texts) if metadatas is None else list(metadatas)
        ids = [None] * len(texts) if ids is None else list(ids)
        if not len(texts) == len(embeddings) == len(metadatas) == len(ids):
            raise ValueError(f"add: {len(texts)} texts, {len(embeddings)} embeddings, {len(metadatas)} metadatas and {len(ids)} ids")
        if not texts:
            return []
        ids = [str(uuid.uuid4()) if i is None else i for i in ids]
        if not all(isinstance(i, str) for i in ids):
            raise TypeError("add: ids must be strings")
        if self._collection is None:
            self._collection = new_collection(len(embeddings[0]), self._options)
        schema = self._collection.schema()
        self._collection.upsert_many(ids, embeddings, texts, metadata=[split_metadata(m, schema) for m in metadatas])
        return ids

    def delete(self, ids: Optional[List[str]] = None, *, filter=None, **kwargs: Any) -> Optional[bool]:
        """Deletes these ids (unknown ones are no error), or what matches the filter; without
        either, every document."""
        if ids is not None and filter is not None:
            raise ValueError("delete: give ids or a filter, not both")
        if self._collection is None:
            return True
        if ids is not None:
            for i in [ids] if isinstance(ids, str) else ids:
                self._collection.remove(i)
        else:
            self._collection.remove_where(Filter.all() if filter is None else filter)
        return True

    # -- reads
    def get_by_ids(self, ids: Sequence[str], /) -> List[Document]:
        """The documents with these ids; unknown ones are left out."""
        found = [] if self._collection is None else [self._collection.get(i) for i in ids]
        return [self._document(d["key"], d["text"], d["metadata"]) for d in found if d is not None]

    @staticmethod
    def _document(key: str, text: str, metadata: dict) -> Document:
        return Document(id=key, page_content=text, metadata=join_metadata(metadata))

    def _hits(self, vector, text: Optional[str], k: int, options: dict) -> list:
        if self._collection is None or k <= 0:
            return []
        hybrid = options.pop("hybrid", self._hybrid)
        return self._collection.search(vector, text if hybrid else None, k=k, with_metadata=True, with_text=True, **options)

    def _documents(self, hits: list) -> List[Document]:
        return [self._document(h["key"], h["text"], h["metadata"]) for h in hits]

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> List[Document]:
        return self._documents(self._hits(self._embedding.embed_query(query), query, k, kwargs))

    def similarity_search_by_vector(self, embedding: List[float], k: int = 4, **kwargs: Any) -> List[Document]:
        return self._documents(self._hits(embedding, None, k, kwargs))

    def _scored(self, query: str, k: int, kwargs: dict, scale: Callable[[float], float]) -> List[Tuple[Document, float]]:
        fused = kwargs.get("hybrid", self._hybrid) or any(kwargs.get(n) is not None for n in ("modifiers", "diversity", "rerank"))
        hits = self._hits(self._embedding.embed_query(query), query, k, kwargs)
        return list(zip(self._documents(hits), [h["score"] if fused else scale(h["vector_distance"]) for h in hits]))

    def similarity_search_with_score(self, query: str, k: int = 4, **kwargs: Any) -> List[Tuple[Document, float]]:
        """Documents with their distances, lower is closer; of a hybrid or re-scored search,
        with its scores, higher is better."""
        return self._scored(query, k, kwargs, float)

    def _similarity_search_with_relevance_scores(self, query: str, k: int = 4, **kwargs: Any) -> List[Tuple[Document, float]]:
        return self._scored(query, k, kwargs, self._select_relevance_score_fn())

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        def scale(distance: float) -> float:
            o = self._collection._settings
            return similarity(o.metric, distance, o.dim)
        return scale

    def max_marginal_relevance_search(self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5, **kwargs: Any) -> List[Document]:
        return self.max_marginal_relevance_search_by_vector(self._embedding.embed_query(query), k, fetch_k, lambda_mult, **kwargs)

    def max_marginal_relevance_search_by_vector(self, embedding: List[float], k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5,
                                                **kwargs: Any) -> List[Document]:
        """The fetch_k closest, of which k are chosen that differ from each other: lambda_mult
        1 looks at closeness only, 0 at variety only."""
        return self._documents(self._hits(embedding, None, k, {**kwargs, "hybrid": False, "candidates": max(fetch_k, k), "diversity": lambda_mult}))

    # -- making and keeping
    @classmethod
    def from_texts(cls, texts: List[str], embedding: Embeddings, metadatas: Optional[List[dict]] = None, *,
                   ids: Optional[List[str]] = None, **kwargs: Any) -> "HnswLiteVectorStore":
        store = cls(embedding, **kwargs)
        store.add_texts(texts, metadatas, ids=ids)
        return store

    def save(self, path: str) -> None:
        """Writes everything to one file, for load(). (A store made with path= is kept
        without this.)"""
        if self._collection is None:
            raise ValueError("save: nothing was added yet")
        self._collection.save(path)

    @classmethod
    def load(cls, path: str, embedding: Embeddings, *, hybrid: bool = False) -> "HnswLiteVectorStore":
        return cls(embedding, collection=Collection.load(path), hybrid=hybrid)

    def close(self) -> None:
        """Flushes a durable store and lets its directory go."""
        if isinstance(self._collection, Collection):
            self._collection.close()

    def __enter__(self) -> "HnswLiteVectorStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
