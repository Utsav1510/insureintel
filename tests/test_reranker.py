import pytest
from langchain_core.documents import Document

from backend.app.rag import reranker, retriever


class FakeStore:
    """Returns numbered documents and remembers how many were asked for."""

    def __init__(self):
        self.requested_k = None

    def similarity_search(self, question, k):
        self.requested_k = k
        return [
            Document(
                page_content=f"text {i}",
                metadata={"source_file": "a.pdf", "page_number": i, "chunk_index": 1},
            )
            for i in range(1, k + 1)
        ]


class FakeCrossEncoder:
    """Prefers the chunks that the vector search ranked last."""

    def predict(self, pairs):
        return [float(text.split()[1]) for _, text in pairs]


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(reranker, "get_reranker", FakeCrossEncoder)
    monkeypatch.delenv("RERANKER_ENABLED", raising=False)


def pages(chunks):
    return [chunk["page_number"] for chunk in chunks]


@pytest.mark.parametrize("value", [None, "", "false", "0"])
def test_reranker_is_off_by_default(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("RERANKER_ENABLED", value)

    monkeypatch.setattr(
        retriever, "rerank_chunks", lambda *args: pytest.fail("reranker was used")
    )
    store = FakeStore()

    chunks = retriever.retrieve_relevant_chunks("q", vector_store=store)

    assert store.requested_k == 3
    assert pages(chunks) == [1, 2, 3]


def test_reranker_picks_top_3_of_20(monkeypatch):
    monkeypatch.setenv("RERANKER_ENABLED", "true")
    store = FakeStore()

    chunks = retriever.retrieve_relevant_chunks("q", vector_store=store)

    assert store.requested_k == 20
    assert pages(chunks) == [20, 19, 18]
    assert set(chunks[0]) == {"text", "source_file", "page_number", "chunk_index"}


def test_rerank_with_no_chunks():
    assert reranker.rerank_chunks("q", [], k=3) == []
