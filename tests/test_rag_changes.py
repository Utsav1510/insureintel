"""The database location and answer step can be swapped without changing defaults."""

from types import SimpleNamespace

from backend.app.rag import rag_pipeline, retriever, vector_store


def test_default_store_location_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    used = {}
    monkeypatch.setattr(vector_store, "HuggingFaceEmbeddings", lambda **kwargs: None)
    monkeypatch.setattr(vector_store.Chroma, "from_documents", lambda **kw: used.update(kw))

    vector_store.build_vector_store([])
    assert used["persist_directory"] == "vectorstore"

    vector_store.build_vector_store([], persist_directory=str(tmp_path / "other"))
    assert used["persist_directory"] == str(tmp_path / "other")


def test_retriever_uses_app_store_by_default(monkeypatch):
    app_store = SimpleNamespace(similarity_search=lambda question, k: [])
    calls = []
    monkeypatch.setattr(
        retriever, "get_vector_store", lambda: calls.append(1) or app_store
    )

    retriever.retrieve_relevant_chunks("q")
    assert len(calls) == 1

    retriever.retrieve_relevant_chunks("q", vector_store=app_store)
    assert len(calls) == 1


def test_answer_question_answers_from_retrieved_chunks(monkeypatch):
    chunk = {"text": "21 days", "source_file": "a.pdf", "page_number": 6, "chunk_index": 1}
    prompts = []
    llm = SimpleNamespace(
        invoke=lambda prompt: prompts.append(prompt) or SimpleNamespace(content="21 days.")
    )
    monkeypatch.setattr(rag_pipeline, "retrieve_relevant_chunks", lambda question: [chunk])
    monkeypatch.setattr(rag_pipeline, "get_local_llm", lambda: llm)

    result = rag_pipeline.answer_question("How long?", simple_mode=True)

    assert result == {
        "answer": "21 days.",
        "sources": [{"source_file": "a.pdf", "page_number": 6, "chunk_index": 1}],
    }
    assert "simple customer-friendly" in prompts[0]


def test_answer_question_with_no_chunks(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "retrieve_relevant_chunks", lambda question: [])

    assert rag_pipeline.answer_question("How long?")["sources"] == []
