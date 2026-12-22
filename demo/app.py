"""Public demo: upload a PDF and ask questions about it, in one Streamlit process."""

import logging
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))

from backend.app.config import (
    MAX_PDF_PAGES,
    MAX_QUESTION_CHARS,
    MAX_QUESTIONS_PER_SESSION,
    MAX_UPLOAD_MB,
    llm_provider,
    reranker_enabled,
)
from backend.app.rag.embeddings import get_embeddings
from backend.app.rag.llm import explain_llm_error, get_llm
from backend.app.rag.rag_pipeline import generate_answer
from backend.app.rag.reranker import get_reranker
from backend.app.rag.retriever import retrieve_relevant_chunks
from backend.app.rag.session_index import UploadRejected, index_upload

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Loading the search models...")
def load_models() -> None:
    get_embeddings()

    if reranker_enabled():
        get_reranker()


def forget_document() -> None:
    for key in ("file_id", "store", "page_count", "upload_error"):
        st.session_state.pop(key, None)

    st.session_state.answers = []


def show_answer(entry: dict) -> None:
    with st.container(border=True):
        st.markdown("**Question**")
        st.text(entry["question"])

        answer_col, source_col = st.columns([3, 2])

        with answer_col:
            st.markdown("**Answer**")
            # Streamlit would otherwise show text between two $ signs as maths.
            st.markdown(entry["answer"].replace("$", "\\$"))

        with source_col:
            st.markdown("**Source pages**")
            for chunk in entry["chunks"]:
                with st.expander(f"Page {chunk['page_number']}"):
                    st.text(chunk["text"])


st.set_page_config(page_title="InsureIntel AI", page_icon="🛡️", layout="wide")
st.title("🛡️ InsureIntel AI")
st.write("Upload an insurance or finance PDF and ask questions about it.")

try:
    get_llm()
except ValueError as error:
    st.error(f"The app is not set up yet. {error}")
    st.stop()

load_models()

st.session_state.setdefault("answers", [])
st.session_state.setdefault("questions_used", 0)

privacy = (
    "Your PDF is kept in memory for this session only and is not saved. "
    "Please don't upload anything confidential."
)
if llm_provider() == "groq":
    privacy += (
        " Your question and the matching passages from the PDF are sent to Groq, "
        "which runs the language model."
    )
st.info(privacy)

uploaded_file = st.file_uploader(
    f"PDF, up to {MAX_UPLOAD_MB} MB and {MAX_PDF_PAGES} pages",
    type=["pdf"],
)

if uploaded_file is None:
    forget_document()
    st.stop()

if st.session_state.get("file_id") != uploaded_file.file_id:
    forget_document()

    try:
        with st.spinner("Reading the PDF..."):
            store, page_count = index_upload(uploaded_file.getvalue(), uploaded_file.name)
        st.session_state.store = store
        st.session_state.page_count = page_count
    except UploadRejected as error:
        st.session_state.upload_error = str(error)

    st.session_state.file_id = uploaded_file.file_id

if "upload_error" in st.session_state:
    st.error(st.session_state.upload_error)
    st.stop()

st.success(f"Ready. {st.session_state.page_count} pages read.")

questions_left = MAX_QUESTIONS_PER_SESSION - st.session_state.questions_used

with st.form("ask", clear_on_submit=False):
    question = st.text_input(
        "Ask a question",
        placeholder="Example: What is the excess for a windscreen claim?",
        max_chars=MAX_QUESTION_CHARS,
    )
    simple_mode = st.checkbox("Explain in simple language", value=True)
    submitted = st.form_submit_button("Ask", disabled=questions_left <= 0)

if submitted and questions_left > 0:
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        try:
            with st.spinner("Finding the answer..."):
                chunks = retrieve_relevant_chunks(
                    question, vector_store=st.session_state.store
                )
                result = generate_answer(question, chunks, simple_mode)
        except Exception as error:
            message = explain_llm_error(error)
            # Log the type only: the message can contain the visitor's text.
            logger.error("Question failed: %s", type(error).__name__)
            st.error(message or "Something went wrong while answering. Please try again.")
        else:
            st.session_state.questions_used += 1
            st.session_state.answers.insert(
                0,
                {"question": question, "answer": result["answer"], "chunks": chunks},
            )
            # Redraw, so that the Ask button is turned off after the last question.
            st.rerun()

if questions_left > 0:
    st.caption(f"{questions_left} of {MAX_QUESTIONS_PER_SESSION} questions left in this session.")
else:
    st.warning(f"You have used all {MAX_QUESTIONS_PER_SESSION} questions for this session.")

for entry in st.session_state.answers:
    show_answer(entry)

if st.session_state.answers:
    st.caption(
        "Answers can be wrong. Check them against the source pages. "
        "This is not legal, financial or claim approval advice."
    )
