from backend.app.rag.llm import get_local_llm
from backend.app.rag.retriever import retrieve_relevant_chunks


def build_context(chunks: list[dict]) -> str:
    context_parts = []

    for chunk in chunks:
        context_parts.append(
            f"Source: {chunk['source_file']}, "
            f"Page: {chunk['page_number']}, "
            f"Chunk: {chunk['chunk_index']}\n"
            f"{chunk['text']}"
        )

    return "\n\n---\n\n".join(context_parts)


def answer_question(question: str) -> dict:
    chunks = retrieve_relevant_chunks(question)

    if not chunks:
        return {
            "answer": "I could not find relevant information in the indexed documents.",
            "sources": [],
        }

    context = build_context(chunks)

    prompt = f"""
You are InsureIntel AI, an insurance and finance document assistant.

Answer the user's question using only the context below.

Rules:
- Use only the provided context.
- Do not invent facts.
- If the answer is unclear, say the document does not provide enough information.
- Keep the answer simple and helpful.
- Mention that the answer is based on the indexed document.
- Do not provide legal, financial, or claim approval advice.

Context:
{context}

Question:
{question}

Answer:
"""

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