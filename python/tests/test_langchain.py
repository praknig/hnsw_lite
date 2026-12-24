import datetime
import warnings

import pytest

pytest.importorskip("langchain_core")
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

import hnsw_lite_lib as h
from hnsw_lite_lib.langchain import HnswLiteVectorStore

try:
    from langchain_tests.integration_tests import VectorStoreIntegrationTests
except ImportError:
    VectorStoreIntegrationTests = None

if VectorStoreIntegrationTests is not None:
    class TestStandard(VectorStoreIntegrationTests):
        """LangChain's own tests of a vector store."""

        @pytest.fixture(params=["memory", "durable", "tenant", "l2"])
        def vectorstore(self, request, tmp_path):
            embedding = self.get_embeddings()
            if request.param == "memory":
                yield HnswLiteVectorStore(embedding)
            elif request.param == "l2":
                yield HnswLiteVectorStore(embedding, metric="l2", dim=6)
            elif request.param == "durable":
                with HnswLiteVectorStore(embedding, path=str(tmp_path / "db")) as store:
                    yield store
            else:
                yield HnswLiteVectorStore(embedding, collection=h.Collection(6, string_ids=True, tenant_field="who").tenant("me"))

        # A tenant's documents have the tenant's name in their metadata, so the comparisons of
        # whole documents would not hold; what is stored is compared without it.
        @pytest.fixture(autouse=True)
        def without_tenant_field(self, monkeypatch):
            original = HnswLiteVectorStore._document

            def document(key, text, metadata):
                return original(key, text, {k: v for k, v in metadata.items() if k != "who"})
            monkeypatch.setattr(HnswLiteVectorStore, "_document", staticmethod(document))


class Words(Embeddings):
    """Counts words: predictable distances."""
    words = ["cat", "dog", "fish", "car", "boat", "sky"]

    def embed_query(self, text):
        return [0.01 + text.lower().split().count(w) for w in self.words]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


TEXTS = ["cat dog", "dog dog", "fish boat", "car boat", "sky"]


@pytest.fixture
def store():
    return HnswLiteVectorStore.from_texts(TEXTS, Words(), [{"n": i, "pet": i < 3} for i in range(5)], ids=list("abcde"))


def test_searches(store):
    assert store.embeddings.words and len(store.collection) == 5
    assert [d.id for d in store.similarity_search("dog", k=2)] == ["b", "a"]
    assert [d.id for d in store.similarity_search("dog", k=2, filter={"n": {"$gte": 2}, "pet": True})] == ["c"]
    assert store.similarity_search_by_vector(Words().embed_query("sky"), k=1)[0].page_content == "sky"
    assert store.similarity_search("dog", k=0) == []
    scored = store.similarity_search_with_score("dog", k=5)
    assert [s for _, s in scored] == sorted(s for _, s in scored) and scored[0][1] < 0.01
    relevant = store.similarity_search_with_relevance_scores("dog", k=5, score_threshold=0.5)
    assert [d.id for d, _ in relevant] == ["b", "a"] and relevant[0][1] > 0.99
    # Hybrid: "e" is found by its word, whatever the vectors say.
    hybrid = store.similarity_search_with_score("sky", k=5, hybrid=True, text_weight=5)
    assert hybrid[0][0].id == "e" and hybrid[0][1] == max(s for _, s in hybrid)
    assert len(store.similarity_search("dog", k=3, ef=50, target_recall=0.9, timeout=5)) == 3
    varied = store.max_marginal_relevance_search("cat dog", k=2, fetch_k=5, lambda_mult=0.0)
    assert varied[0].id == "a" and varied[1].id != "b"
    assert [d.id for d in store.max_marginal_relevance_search("dog", k=2, fetch_k=5, lambda_mult=1.0)] == ["b", "a"]


def test_retrievers(store):
    assert [d.id for d in store.as_retriever(search_kwargs={"k": 1}).invoke("dog")] == ["b"]
    assert len(store.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 4}).invoke("dog")) == 2
    got = store.as_retriever(search_type="similarity_score_threshold", search_kwargs={"score_threshold": 0.9}).invoke("dog")
    assert [d.id for d in got] == ["b"]


@pytest.mark.parametrize("metric,low,high", [("cosine", 0.9, 1.01), ("ip", 1.5, 10), ("l2", 0, 1), ("l1", 0, 1)])
def test_relevance_by_metric(metric, low, high):
    store = HnswLiteVectorStore.from_texts(TEXTS, Words(), metric=metric)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # LangChain warns about scores beyond 0 to 1
        scores = [s for _, s in store.similarity_search_with_relevance_scores("dog dog", k=5)]
    assert scores == sorted(scores, reverse=True) and low <= scores[0] <= high


def test_any_metadata():
    day = datetime.datetime(2024, 5, 1, tzinfo=datetime.timezone.utc)
    given = {"s": "x", "i": 3, "f": 1.5, "b": True, "tags": ["b", "a"], "none": None, "nested": {"a": [1, {"b": None}]}, "numbers": [1, 2], "twice": ["a", "a"],
             "empty": [], "huge": 1 << 80, "when": day, "": "no name", "inf": float("inf")}
    store = HnswLiteVectorStore(Words())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store.add_documents([Document(id="1", page_content="cat", metadata=given)])
    assert store.get_by_ids(["1"])[0].metadata == {**given, "when": day.isoformat()}
    for f in ({"s": "x"}, {"i": 3}, {"tags": {"$has": "a"}}, {"when": {"$gte": day}}):
        assert len(store.similarity_search("cat", filter=f)) == 1
    assert store.similarity_search("cat", filter={"when": {"$gt": day}}) == []
    # A field whose values changed type: a warning, and nothing is lost.
    with pytest.warns(UserWarning, match="filters will not see it"):
        store.add_documents([Document(id="2", page_content="dog", metadata={"i": "three", "f": 2})])
    assert store.get_by_ids(["2"])[0].metadata == {"i": "three", "f": 2}
    with pytest.warns(UserWarning):  # within one batch, too
        store.add_texts(["a", "b"], [{"new": 1}, {"new": "one"}], ids=["3", "4"])
    assert [d.metadata["new"] for d in store.get_by_ids(["3", "4"])] == [1, "one"]
    for bad, error in (({"x": object()}, TypeError), ({1: 2}, TypeError), ({"_hnsw_lite_extra": "x"}, ValueError)):
        with pytest.raises(error):
            store.add_embeddings(["cat"], [Words().embed_query("cat")], [bad], ids=["9"])
    assert store.get_by_ids(["9", "1"])[0].id == "1"


def test_adding_and_deleting(store):
    assert store.add_texts([]) == []
    made = store.add_texts(["cat", "dog"], ids=["x", None])
    assert made[0] == "x" and len(made[1]) == 36
    store.add_texts(["fish"], ids=["x"])  # replaced
    assert store.get_by_ids(["x"])[0].page_content == "fish"
    for bad in (dict(ids=["1"]), dict(metadatas=[{}])):
        with pytest.raises(ValueError):
            store.add_texts(["a", "b"], **bad)
    with pytest.raises(TypeError):
        store.add_texts(["a"], ids=[1])
    assert store.delete(["x", "unknown"]) and store.get_by_ids(["x"]) == []
    assert store.delete(filter={"pet": False}) and {d["key"] for d in store.collection.documents()} == {"a", "b", "c", made[1]}
    with pytest.raises(ValueError):
        store.delete(["a"], filter={"n": 1})
    assert store.delete() and len(store.collection) == 0
    empty = HnswLiteVectorStore(Words())
    assert empty.collection is None and empty.delete(["a"]) and empty.get_by_ids(["a"]) == [] and empty.similarity_search("cat") == []


def test_keeping(tmp_path, store):
    store.save(str(tmp_path / "s.col"))
    again = HnswLiteVectorStore.load(str(tmp_path / "s.col"), Words(), hybrid=True)
    assert [d.id for d in again.similarity_search("dog", k=1)] == ["b"]
    with pytest.raises(ValueError):
        HnswLiteVectorStore(Words()).save(str(tmp_path / "none"))
    with HnswLiteVectorStore(Words(), path=str(tmp_path / "db"), stem=True) as d:
        d.add_texts(["cats"], ids=["1"])
    with HnswLiteVectorStore(Words(), path=str(tmp_path / "db"), stem=True) as d:
        assert d.similarity_search("cat", hybrid=True)[0].id == "1"
    HnswLiteVectorStore(Words()).close()


def test_what_is_refused():
    good = h.Collection(6, string_ids=True)
    assert HnswLiteVectorStore(Words(), collection=good).collection is good
    for c in (h.Collection(6), h.Collection(0, string_ids=True), h.Collection(6, string_ids=True, text=False), h.Collection(6, string_ids=True, store_text=False)):
        with pytest.raises(ValueError):
            HnswLiteVectorStore(Words(), collection=c)
    with pytest.raises(TypeError):
        HnswLiteVectorStore(Words(), collection=h.HnswIndex(6, h.Metric.L2))
    for kw in (dict(collection=good, dim=6), dict(collection=good, metric="l2"), dict(collection=good, path="x"), dict(dim=6, text=False), dict(dim=6, string_ids=False)):
        with pytest.raises(ValueError):
            HnswLiteVectorStore(Words(), **kw)


def test_deterministic_embedding_of_the_framework():
    e = DeterministicFakeEmbedding(size=32)
    store = HnswLiteVectorStore.from_documents([Document(page_content=str(i)) for i in range(300)], e)
    assert all(store.similarity_search(str(i), k=1)[0].page_content == str(i) for i in range(0, 300, 17))
