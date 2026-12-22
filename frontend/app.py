import requests
import streamlit as st
from pathlib import Path

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
from backend.app.rag.index_documents import index_pdf_document

BACKEND_URL = "http://127.0.0.1:8000"
ALL_POLICIES = "All"


def get_insurer_filter() -> dict:
    """Ask the backend whether the insurer filter is on, and what it can filter by."""
    try:
        response = requests.get(f"{BACKEND_URL}/insurers", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return {"enabled": False, "insurers": []}


st.set_page_config(
    page_title="InsureIntel AI",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ InsureIntel AI")
st.subheader("Insurance and finance document intelligence assistant")

st.write(
    """
    InsureIntel AI helps users understand insurance and finance documents
    through source-grounded answers, claims analytics, and risk insights.
    """
)

st.divider()

st.header("System Status")

try:
    response = requests.get(f"{BACKEND_URL}/", timeout=3)

    if response.status_code == 200:
        backend_data = response.json()
        st.success(f"Backend connected: {backend_data['message']}")
    else:
        st.warning("Backend responded, but returned an unexpected status.")

except requests.exceptions.RequestException:
    st.error("Backend is not connected. Start FastAPI on port 8000.")

st.divider()

left_col, right_col = st.columns(2)

with left_col:
    st.header("Document Q&A")
    st.info("Ask questions over insurance policies and finance documents.")

    insurer_filter = get_insurer_filter()
    selected_insurer = ALL_POLICIES

    if insurer_filter["enabled"]:
        selected_insurer = st.selectbox(
            "Policy",
            [ALL_POLICIES, *insurer_filter["insurers"]],
            help="Documents indexed before this filter was added need indexing again.",
        )

    user_question = st.text_input(
        "Ask a question",
        placeholder="Example: What is this document about?",
    )
    simple_mode = st.checkbox(
        "Explain in simple customer-friendly language",
        value=True,
    )

    ask_button = st.button("Ask InsureIntel AI")

    if ask_button:
        if not user_question.strip():
            st.warning("Please enter a question first.")
        else:
            try:
                payload = {
                    "question": user_question,
                    "simple_mode": simple_mode,
                }

                if selected_insurer != ALL_POLICIES:
                    payload["insurer"] = selected_insurer

                with st.spinner("Thinking..."):
                    response = requests.post(
                        f"{BACKEND_URL}/ask",
                        json=payload,
                        timeout=120,
                    )

                if response.status_code == 200:
                    result = response.json()

                    with st.container(border=True):
                        st.markdown("### InsureIntel AI Response")
                        st.write(result.get("answer", "No answer returned."))

                    with st.container(border=True):
                        st.markdown("### Important note")
                        st.info(
                            "This response is based only on the indexed document. "
                            "It is not legal, financial, or claim approval advice."
                        )

                    with st.container(border=True):
                        st.markdown("### Suggested next steps")
                        st.write(
                            """
                            - Review the cited source sections.
                            - Check the original policy wording before making a decision.
                            - Escalate unclear or high-risk cases to a human reviewer.
                            """
                        )

                    st.subheader("Sources")

                    sources = result.get("sources", [])

                    if sources:
                        for index, source in enumerate(sources, start=1):
                            source_file = source.get("source_file", "Unknown file")
                            page_number = source.get("page_number", "Unknown page")
                            chunk_index = source.get("chunk_index", "Unknown chunk")

                            with st.expander(f"Source {index}: {source_file}"):
                                st.markdown(f"**File:** `{source_file}`")
                                st.markdown(f"**Page:** `{page_number}`")
                                st.markdown(f"**Chunk:** `{chunk_index}`")
                    else:
                        st.info("No sources returned.")

                else:
                    st.error("The backend returned an error while answering.")

            except requests.exceptions.RequestException:
                st.error(
                    "Could not connect to the backend. Make sure FastAPI is running."
                )

with right_col:
    st.header("Document Upload")
    st.info("Upload an insurance or finance PDF and index it for RAG question answering.")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
    )

    if uploaded_file is not None:
        documents_dir = Path("data/raw/documents")
        documents_dir.mkdir(parents=True, exist_ok=True)

        file_path = documents_dir / uploaded_file.name

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        st.success(f"Uploaded `{uploaded_file.name}` successfully.")

        if st.button("Index uploaded document"):
            try:
                with st.spinner("Indexing document..."):
                    result = index_pdf_document(str(file_path))

                st.success("Document indexed successfully.")
                st.metric("Pages loaded", result["pages_loaded"])
                st.metric("Chunks created", result["chunks_created"])

            except Exception as error:
                st.error(f"Failed to index document: {error}")