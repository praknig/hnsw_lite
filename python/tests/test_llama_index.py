import asyncio

import pytest

pytest.importorskip("llama_index.core")
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import ImageNode, NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator as Op,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode as Mode,
)

import hnsw_lite_lib as h
from hnsw_lite_lib.llama_index import HnswLiteVectorStore, to_filter

WORDS = ["cat", "dog", "fish", "car", "boat", "sky"]


def embed(text):
    return [0.01 + text.lower().split().count(w) for w in WORDS]


class Words(BaseEmbedding):
    def _get_query_embedding(self, query):
        return embed(query)

    def _get_text_embedding(self, text):
        return embed(text)

    async def _aget_query_embedding(self, query):
        return embed(query)


def node(id, text, doc, **metadata):
    return TextNode(id_=id, text=text, embedding=embed(text), metadata=metadata, relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc)})


def nodes():
    return [node("a", "cat dog", "d1", n=1, tags=["x", "y"]), node("b", "dog dog", "d1", n=2, lang="en"), node("c", "fish boat", "d2", n=3, tags=["y"]),
            node("d", "car boat", "d2", n=4, lang="de", nested={"k": [1, None]}), node("e", "sky", "d3")]


@pytest.fixture(params=["memory", "durable", "tenant"])
def store(request, tmp_path):
    if request.param == "memory":
        s = HnswLiteVectorStore()
    elif request.param == "durable":
        s = HnswLiteVectorStore(dim=6, path=str(tmp_path / "db"))
    else:
        s = HnswLiteVectorStore(h.Collection(6, string_ids=True, tenant_field="who").tenant("me"))
    assert s.query(VectorStoreQuery(query_embedding=embed("cat"))).ids == [] and s.get_nodes() == []
    assert s.add([]) == [] and s.add(nodes()) == list("abcde")
    yield s
    s.close()


def ask(store, text="dog", k=5, **query):
    kwargs = query.pop("kwargs", {})
    return store.query(VectorStoreQuery(query_embedding=embed(text), query_str=text, similarity_top_k=k, **query), **kwargs)


def test_queries(store):
    r = ask(store, k=2)
    assert r.ids == ["b", "a"] and r.similarities[0] > 0.99 and r.similarities == sorted(r.similarities, reverse=True)
    assert r.nodes[0].text == "dog dog" and r.nodes[0].metadata["n"] == 2 and r.nodes[0].ref_doc_id == "d1"
    assert ask(store, k=0).ids == []
    assert set(ask(store, doc_ids=["d2"]).ids) == {"c", "d"} and ask(store, node_ids=["e", "a"]).ids == ["a", "e"]
    assert ask(store, doc_ids=["d2"], node_ids=["d", "a"]).ids == ["d"]
    for mode in (Mode.TEXT_SEARCH, Mode.SPARSE):
        t = ask(store, "boat", mode=mode)
        assert set(t.ids) == {"c", "d"} and all(s > 0 for s in t.similarities)
        assert len(ask(store, "boat", mode=mode, sparse_top_k=1).ids) == 1
    assert ask(store, "sky", mode=Mode.HYBRID, alpha=0.0).ids[0] == "e" and ask(store, "dog", mode=Mode.HYBRID, alpha=1.0).ids[0] == "b"
    assert len(ask(store, "dog boat", mode=Mode.HYBRID, hybrid_top_k=3).ids) == 3
    assert ask(store, "dog", k=2, mode=Mode.MMR, mmr_threshold=1.0).ids == ["b", "a"] and len(ask(store, k=3, mode=Mode.MMR).ids) == 3
    assert ask(store, k=2, kwargs={"ef": 100, "target_recall": 0.9}).ids == ["b", "a"]
    for bad in (dict(mode=Mode.SVM), dict(mode=Mode.SEMANTIC_HYBRID)):
        with pytest.raises(NotImplementedError):
            ask(store, **bad)
    with pytest.raises(ValueError):
        ask(store, mode=Mode.HYBRID, alpha=2)
    with pytest.raises(ValueError):
        store.query(VectorStoreQuery(query_str="cat"))
    with pytest.raises(ValueError):
        store.query(VectorStoreQuery(query_embedding=embed("cat"), mode=Mode.HYBRID))


def one(key, op, value=None):
    return MetadataFilters(filters=[MetadataFilter(key=key, value=value, operator=op)])


@pytest.mark.parametrize("f,expected", [
    (one("n", Op.EQ, 2), "b"), (one("n", Op.GT, 2), "cd"), (one("n", Op.GTE, 2), "bcd"), (one("n", Op.LT, 2), "a"), (one("n", Op.LTE, 2), "ab"),
    (one("n", Op.NE, 2), "acde"), (one("lang", Op.IN, ["en", "fr"]), "b"), (one("lang", Op.NIN, ["en"]), "acde"), (one("tags", Op.ANY, ["x", "z"]), "a"),
    (one("tags", Op.ALL, ["x", "y"]), "a"), (one("tags", Op.CONTAINS, "y"), "ac"), (one("lang", Op.IS_EMPTY), "ace"),
    (MetadataFilters(filters=[]), "abcde"),
    (MetadataFilters(filters=[MetadataFilter(key="n", value=1), MetadataFilter(key="n", value=4)], condition=FilterCondition.OR), "ad"),
    (MetadataFilters(filters=[MetadataFilter(key="n", value=1), MetadataFilter(key="n", value=4)], condition=FilterCondition.NOT), "bce"),
    (MetadataFilters(filters=[MetadataFilter(key="n", value=1, operator=Op.GT), MetadataFilters(filters=[MetadataFilter(key="lang", value="en"), MetadataFilter(key="lang", value="de")], condition=FilterCondition.OR)]), "bd"),
])
def test_filters(store, f, expected):
    assert "".join(sorted(ask(store, filters=f).ids)) == expected
    assert "".join(sorted(n.node_id for n in store.get_nodes(filters=f))) == expected


def test_unsupported_filters():
    for f in (one("a", Op.TEXT_MATCH, "x"), one("a", Op.EQ, None)):
        with pytest.raises(ValueError):
            to_filter(f)
    assert to_filter(None) is None


def test_nodes_come_back_whole(store):
    given = {n.node_id: n for n in nodes()}
    for n in store.get_nodes():
        g = given[n.node_id]
        assert n.text == g.text and {k: v for k, v in n.metadata.items() if k != "who"} == g.metadata and n.relationships == g.relationships
    assert [n.node_id for n in store.get_nodes(["c", "nope", "a", "c"])] == ["c", "a"]
    store.add([ImageNode(id_="img", text="cat", image_url="http://localhost/x.png", embedding=embed("cat"))])
    assert store.get_nodes(["img"])[0].image_url == "http://localhost/x.png"
    with pytest.raises(ValueError):
        store.add([TextNode(text="no embedding")])


def test_deleting(store):
    store.delete("d1")
    assert {n.node_id for n in store.get_nodes()} == {"c", "d", "e"}
    store.delete("unknown")
    store.delete_nodes(["c", "zz"])
    store.delete_nodes([])  # none, not all
    assert store.get_nodes([]) == [] and len(store.get_nodes()) == 2
    store.delete_nodes(["d", "e"], filters=one("n", Op.EQ, 4))
    assert {n.node_id for n in store.get_nodes()} == {"e"}
    with pytest.raises(ValueError):
        store.delete_nodes()
    store.clear()
    assert store.get_nodes() == [] and store.add(nodes()[:1]) == ["a"]


def test_async(store):
    async def run():
        r = await store.aquery(VectorStoreQuery(query_embedding=embed("dog"), similarity_top_k=1))
        await store.async_add([node("f", "car car", "d9")])
        await store.adelete("d3")
        await store.adelete_nodes(["a"])
        left = {n.node_id for n in await store.aget_nodes()}
        await store.aclear()
        return r.ids, left, len(await store.aget_nodes())
    assert asyncio.run(run()) == (["b"], {"b", "c", "d", "f"}, 0)


def test_with_an_index(tmp_path):
    store = HnswLiteVectorStore()
    plain = nodes()
    for n in plain:
        n.embedding = None
    index = VectorStoreIndex(plain, storage_context=StorageContext.from_defaults(vector_store=store), embed_model=Words())
    assert [x.node.node_id for x in index.as_retriever(similarity_top_k=2).retrieve("dog")] == ["b", "a"]
    assert index.as_retriever(vector_store_query_mode="hybrid", alpha=0.5, similarity_top_k=1).retrieve("sky")[0].node.node_id == "e"
    index.delete_ref_doc("d1")
    assert len(store.get_nodes()) == 3
    index.storage_context.persist(str(tmp_path / "all"))
    file = tmp_path / "all" / "default__vector_store.json"  # (as LlamaIndex names it)
    again = VectorStoreIndex.from_vector_store(HnswLiteVectorStore.from_persist_path(str(file)), embed_model=Words())
    assert again.as_retriever(similarity_top_k=1).retrieve("boat fish")[0].node.node_id == "c"


def test_keeping(tmp_path):
    HnswLiteVectorStore().persist(str(tmp_path / "nothing"))
    assert not (tmp_path / "nothing").exists()
    s = HnswLiteVectorStore(dim=6, path=str(tmp_path / "db"))
    s.add(nodes())
    s.persist(str(tmp_path / "other"))  # its own directory is where it is kept
    s.close()
    assert not (tmp_path / "other").exists()
    s = HnswLiteVectorStore(dim=6, path=str(tmp_path / "db"))
    assert ask(s, k=1).ids == ["b"] and s.client.durable
    s.close()
    HnswLiteVectorStore().close()
    with pytest.raises(NotImplementedError):
        HnswLiteVectorStore.from_persist_path("x", fs=object())


def test_what_is_refused():
    c = h.Collection(6, string_ids=True)
    assert HnswLiteVectorStore(c).client is c and HnswLiteVectorStore.class_name() == "HnswLiteVectorStore"
    for make in (lambda: HnswLiteVectorStore(c, dim=6), lambda: HnswLiteVectorStore(path="x"), lambda: HnswLiteVectorStore(h.Collection(6)), lambda: HnswLiteVectorStore(dim=6, text=False)):
        with pytest.raises(ValueError):
            make()
