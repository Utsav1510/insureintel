import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000"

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

    user_question = st.text_input(
        "Ask a question",
        placeholder="Example: What is this document about?",
    )

    if st.button("Ask InsureIntel AI"):
        if not user_question.strip():
            st.warning("Please enter a question first.")
        else:
            try:
                with st.spinner("Thinking..."):
                    response = requests.post(
                        f"{BACKEND_URL}/ask",
                        json={"question": user_question},
                        timeout=120,
                    )

                if response.status_code == 200:
                    result = response.json()

                    st.subheader("Answer")
                    st.write(result["answer"])

                    st.subheader("Sources")

                    for index, source in enumerate(result["sources"], start=1):
                        with st.expander(f"Source {index}: {source['source_file']}"):
                            st.markdown(f"**File:** `{source['source_file']}`")
                            st.markdown(f"**Page:** `{source['page_number']}`")
                            st.markdown(f"**Chunk:** `{source['chunk_index']}`")
                else:
                    st.error("The backend returned an error while answering.")

            except requests.exceptions.RequestException:
                st.error("Could not connect to the backend. Make sure FastAPI is running.")

with right_col:
    st.header("Claims Analytics")
    st.info("Explore Kaggle insurance claims data and risk indicators.")

    st.metric("Documents indexed", "Coming soon")
    st.metric("Claims analysed", "Coming soon")

st.divider()

st.header("Future creative features")
st.write(
    """
    Planned features:
    - Voice input
    - Text-to-speech answers
    - Accessibility mode
    - Policy answer cards
    - CopilotKit agentic UI
    """
)