import streamlit as st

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

left_col, right_col = st.columns(2)

with left_col:
    st.header("Document Q&A")
    st.info("Ask questions over insurance policies and finance documents.")

    user_question = st.text_input(
        "Ask a question",
        placeholder="Example: What exclusions apply to accidental damage?",
    )

    if user_question:
        st.warning("RAG pipeline will be connected in a later version.")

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