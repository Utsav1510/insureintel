from backend.app.config import example_labels_enabled
from backend.app.rag.llm import get_local_llm
from backend.app.rag.retriever import retrieve_relevant_chunks


EXAMPLE_LABEL = "[Contains a worked example]"

EXAMPLE_RULE = (
    f"- Parts marked {EXAMPLE_LABEL} include made-up examples. Examples are "
    "illustrations, not policy terms. Never give an amount from an example as the "
    "policy's own limit, excess or benefit.\n"
)


def build_context(chunks: list[dict]) -> str:
    context_parts = []

    for chunk in chunks:
        label = f"{EXAMPLE_LABEL}\n" if chunk.get("is_example") else ""
        context_parts.append(
            f"Source: {chunk['source_file']}, "
            f"Page: {chunk['page_number']}, "
            f"Chunk: {chunk['chunk_index']}\n"
            f"{label}"
            f"{chunk['text']}"
        )

    return "\n\n---\n\n".join(context_parts)


def build_prompt(
    question: str,
    context: str,
    simple_mode: bool = False,
    example_rule: str = "",
) -> str:
    if simple_mode:
        style_instruction = """
Explain the answer in simple customer-friendly language.
Avoid technical terms where possible.
Use short sentences.
Make the answer easy for someone without insurance knowledge to understand.
"""
    else:
        style_instruction = """
Give a clear and professional answer.
Use insurance or finance terminology only when useful.
"""

    return f"""
You are InsureIntel AI, an insurance and finance document assistant.

Answer the user's question using only the context below.

Rules:
- Use only the provided context.
- Do not invent facts.
- If the answer is unclear, say the document does not provide enough information.
- Mention that the answer is based on the indexed document.
- Do not provide legal, financial, or claim approval advice.
- Keep the answer helpful and grounded.
{example_rule}
Answer style:
{style_instruction}

Context:
{context}

Question:
{question}

Answer:
"""


def answer_question(
    question: str,
    simple_mode: bool = False,
    insurer: str | None = None,
) -> dict:
    options = {"insurer": insurer} if insurer else {}
    chunks = retrieve_relevant_chunks(question, **options)

    return generate_answer(question, chunks, simple_mode)


def generate_answer(
    question: str,
    chunks: list[dict],
    simple_mode: bool = False,
) -> dict:
    """
    Answer a question from chunks that have already been retrieved.
    """
    if not chunks:
        return {
            "answer": "I could not find relevant information in the indexed documents.",
            "sources": [],
        }

    context = build_context(chunks)
    example_rule = EXAMPLE_RULE if example_labels_enabled() else ""
    prompt = build_prompt(question, context, simple_mode, example_rule)

    llm = get_local_llm()
    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": [
            {
                "source_file": chunk["source_file"],
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
            }
            for chunk in chunks
        ],
    }