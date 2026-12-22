from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from backend.app.config import (
    example_labels_enabled,
    insurer_filter_enabled,
    reranker_enabled,
)
from backend.app.rag.reranker import RERANK_CANDIDATES, rerank_chunks

VECTORSTORE_DIR = "vectorstore"


def get_vector_store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings,
    )


def list_insurers() -> list[str]:
    """Insurers of the indexed documents. Reads metadata only, so no model loads."""
    stored = Chroma(persist_directory=VECTORSTORE_DIR).get(include=["metadatas"])

    return sorted({m["insurer"] for m in stored["metadatas"] if m and m.get("insurer")})


def retrieve_relevant_chunks(
    question: str,
    k: int = 3,
    vector_store: Chroma | None = None,
    insurer: str | None = None,
) -> list[dict]:
    """
    Find the k chunks closest to the question.

    insurer limits the search to one insurer when INSURER_FILTER_ENABLED is on.
    """
    if vector_store is None:
        vector_store = get_vector_store()

    use_reranker = reranker_enabled()
    search_k = max(k, RERANK_CANDIDATES) if use_reranker else k

    search_options = {}

    if insurer and insurer_filter_enabled():
        search_options["filter"] = {"insurer": insurer}

    results = vector_store.similarity_search(question, k=search_k, **search_options)

    chunks = []

    for doc in results:
        chunks.append(
            {
                "text": doc.page_content,
                "source_file": doc.metadata.get("source_file"),
                "page_number": doc.metadata.get("page_number"),
                "chunk_index": doc.metadata.get("chunk_index"),
            }
        )

    if example_labels_enabled():
        for chunk, doc in zip(chunks, results, strict=True):
            chunk["is_example"] = doc.metadata.get("is_example", False)

    if use_reranker:
        return rerank_chunks(question, chunks, k)

    return chunks