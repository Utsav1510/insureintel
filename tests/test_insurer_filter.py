from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from backend.app import main
from backend.app.rag import rag_pipeline, retriever
from backend.app.rag.vector_store import create_documents_from_chunks

FLAGS = ("RERANKER_ENABLED", "INSURER_FILTER_ENABLED", "EXAMPLE_LABELS_ENABLED")


@pytest.fixture(autouse=True)
def flags_off(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)


class FakeStore:
    def __init__(self):
        self.options = None

    def similarity_search(self, question, k, **options):
        self.options = options
        return [
            Document(
                page_content="text",
                metadata={
                    "source_file": "a.pdf",
                    "page_number": 1,
                    "chunk_index": 1,
                    "insurer": "AAMI",
                    "is_example": True,
                },
            )
        ]


def test_insurer_and_example_are_stored_as_metadata():
    chunk = {
        "text": "t",
        "source_file": "a.pdf",
        "page_number": 1,
        "chunk_index": 1,
        "insurer": "AAMI",
        "is_example": True,
    }
    metadata = create_documents_from_chunks([chunk])[0].metadata

    assert metadata["insurer"] == "AAMI"
    assert metadata["is_example"] is True


def test_filter_is_passed_only_when_switched_on(monkeypatch):
    store = FakeStore()

    retriever.retrieve_relevant_chunks("q", vector_store=store, insurer="AAMI")
    assert store.options == {}

    monkeypatch.setenv("INSURER_FILTER_ENABLED", "true")
    retriever.retrieve_relevant_chunks("q", vector_store=store, insurer="AAMI")
    assert store.options == {"filter": {"insurer": "AAMI"}}

    retriever.retrieve_relevant_chunks("q", vector_store=store)
    assert store.options == {}


def ask(monkeypatch):
    """Answer a question with a fake LLM and return the prompt it was sent."""
    prompts = []
    llm = SimpleNamespace(
        invoke=lambda prompt: prompts.append(prompt) or SimpleNamespace(content="ok")
    )
    chunks = retriever.retrieve_relevant_chunks("q", vector_store=FakeStore())
    monkeypatch.setattr(rag_pipeline, "get_local_llm", lambda: llm)
    rag_pipeline.generate_answer("q", chunks)
    return prompts[0]


def test_example_label_and_rule_only_when_switched_on(monkeypatch):
    prompt = ask(monkeypatch)
    assert "example" not in prompt.lower()
    assert "- Keep the answer helpful and grounded.\n\nAnswer style:" in prompt

    monkeypatch.setenv("EXAMPLE_LABELS_ENABLED", "true")
    prompt = ask(monkeypatch)
    assert "not policy terms" in prompt
    assert "Chunk: 1\n[Contains a worked example]\ntext" in prompt


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "answer_question", lambda **kwargs: kwargs)
    monkeypatch.setattr(main, "list_insurers", lambda: ["AAMI", "NRMA"])
    return TestClient(main.app)


def test_api_with_filter_off(client):
    assert client.get("/insurers").json() == {"enabled": False, "insurers": []}
    assert client.post("/ask", json={"question": "q"}).json()["insurer"] is None

    response = client.post("/ask", json={"question": "q", "insurer": "AAMI"})
    assert response.status_code == 400


def test_api_with_filter_on(client, monkeypatch):
    monkeypatch.setenv("INSURER_FILTER_ENABLED", "true")

    assert client.get("/insurers").json()["insurers"] == ["AAMI", "NRMA"]
    response = client.post("/ask", json={"question": "q", "insurer": "AAMI"})
    assert response.json()["insurer"] == "AAMI"


@pytest.fixture
def frontend(monkeypatch):
    """Run the Streamlit app against a fake backend and record what it asks."""
    import requests

    state = SimpleNamespace(enabled=True, asked=[])

    def fake_get(url, timeout):
        if url.endswith("/insurers"):
            data = {"enabled": state.enabled, "insurers": ["AAMI", "NRMA"]}
        else:
            data = {"message": "running"}
        return SimpleNamespace(
            status_code=200, json=lambda: data, raise_for_status=lambda: None
        )

    def fake_post(url, json, timeout):
        state.asked.append(json)
        return SimpleNamespace(
            status_code=200, json=lambda: {"answer": "ok", "sources": []}
        )

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    state.app = AppTest.from_file("../frontend/app.py", default_timeout=60)
    return state


def test_dropdown_sends_the_chosen_insurer(frontend):
    app = frontend.app.run()
    assert not app.exception
    assert app.selectbox[0].options == ["All", "AAMI", "NRMA"]

    app.text_input[0].set_value("q")
    app.button[0].click().run()
    assert "insurer" not in frontend.asked[-1]

    app.selectbox[0].set_value("NRMA")
    app.button[0].click().run()
    assert frontend.asked[-1]["insurer"] == "NRMA"


def test_no_dropdown_when_filter_is_off(frontend):
    frontend.enabled = False
    app = frontend.app.run()

    assert not app.exception
    assert len(app.selectbox) == 0
