"""The public demo: model choice, upload limits and the Streamlit app itself."""

import tomllib
from io import BytesIO
from types import SimpleNamespace

import groq
import httpx
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from pypdf import PdfWriter
from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

from backend.app import config
from backend.app.rag import embeddings, llm, rag_pipeline, reranker, session_index


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    for name in ("LLM_PROVIDER", "GROQ_API_KEY", "GROQ_MODEL", "RERANKER_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        session_index, "get_embeddings", lambda: DeterministicFakeEmbedding(size=8)
    )


def make_pdf(*page_texts: str) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in page_texts:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def rate_limit_error(headers=None) -> groq.RateLimitError:
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(429, headers=headers, request=request)
    return groq.RateLimitError("limit", response=response, body=None)


def test_ollama_is_the_default():
    assert llm.get_llm().model == "llama3.2:3b"


def test_groq_is_used_when_chosen(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-value")
    assert llm.get_llm().model_name == llm.DEFAULT_GROQ_MODEL

    monkeypatch.setenv("GROQ_MODEL", "another-model")
    assert llm.get_llm().model_name == "another-model"


def test_groq_without_a_key_says_what_is_missing(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        llm.get_llm()


def test_unknown_provider_is_refused(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        llm.get_llm()


@pytest.mark.parametrize(
    "headers, expected",
    [
        ({"retry-after": "12"}, "in a minute"),
        ({"retry-after": "600"}, "in about 10 minutes"),
        ({"retry-after": "7300"}, "in about 3 hours"),
        ({}, "later"),
    ],
)
def test_rate_limit_message(headers, expected):
    message = llm.explain_llm_error(rate_limit_error(headers))
    assert "limit" in message
    assert expected in message


def test_other_errors_are_not_explained():
    assert llm.explain_llm_error(KeyError("x")) is None


def test_both_models_run_on_cpu(monkeypatch):
    devices = []
    monkeypatch.setattr(
        embeddings,
        "HuggingFaceEmbeddings",
        lambda **kwargs: devices.append(kwargs["model_kwargs"]["device"]),
    )
    monkeypatch.setattr(
        reranker, "CrossEncoder", lambda name, device: devices.append(device)
    )
    embeddings.get_embeddings.__wrapped__()
    reranker.get_reranker.__wrapped__()
    assert devices == ["cpu", "cpu"]


def test_upload_is_indexed_with_page_numbers():
    store, page_count = session_index.index_upload(make_pdf("first", "second"), "a.pdf")
    found = store.similarity_search("anything", k=5)
    assert page_count == 2
    assert {(doc.page_content, doc.metadata["page_number"]) for doc in found} == {
        ("first", 1),
        ("second", 2),
    }


def password_protected_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.encrypt("secret")
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "data, message",
    [
        (lambda: b"x" * (config.MAX_UPLOAD_MB * 1024 * 1024 + 1), "larger than"),
        (lambda: make_pdf(*["page"] * (config.MAX_PDF_PAGES + 1)), "The limit is"),
        (password_protected_pdf, "password-protected"),
        (lambda: make_pdf(""), "No text was found"),
        (lambda: b"not a pdf", "could not be read"),
    ],
)
def test_unusable_uploads_are_refused(data, message):
    with pytest.raises(session_index.UploadRejected, match=message):
        session_index.index_upload(data(), "a.pdf")


def test_streamlit_upload_limit_matches():
    with open(".streamlit/config.toml", "rb") as file:
        assert tomllib.load(file)["server"]["maxUploadSize"] == config.MAX_UPLOAD_MB


@pytest.fixture
def app(monkeypatch):
    """The app with one PDF uploaded and a stand-in for the model."""
    fake_llm = SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(content="It is $500, not $700.")
    )
    monkeypatch.setattr(embeddings, "get_embeddings", lambda: None)
    monkeypatch.setattr(rag_pipeline, "get_llm", lambda: fake_llm)

    running = AppTest.from_file("../demo/app.py", default_timeout=30).run()
    running.file_uploader[0].upload("policy.pdf", make_pdf("The excess is 500"), "application/pdf")
    return running.run()


def ask(app, question="What is the excess?"):
    app.text_input[0].input(question)
    app.button[0].click()
    return app.run()


def test_answer_is_shown_with_its_page(app):
    ask(app)
    assert not app.exception
    assert any(m.value == "It is \\$500, not \\$700." for m in app.markdown)
    assert [e.label for e in app.expander] == ["Page 1"]


def test_questions_stop_at_the_session_limit(app):
    for _ in range(config.MAX_QUESTIONS_PER_SESSION):
        ask(app)
    assert app.button[0].disabled
    assert "used all" in app.warning[0].value


def test_api_limit_shows_a_message_and_costs_no_question(app, monkeypatch):
    def refuse(prompt):
        raise rate_limit_error({"retry-after": "600"})

    monkeypatch.setattr(rag_pipeline, "get_llm", lambda: SimpleNamespace(invoke=refuse))
    ask(app)
    assert "free API limit" in app.error[0].value
    assert app.session_state.questions_used == 0


def test_removing_the_pdf_forgets_it(app):
    ask(app)
    app.file_uploader[0].set_value(None).run()
    assert "store" not in app.session_state
    assert app.session_state.answers == []
