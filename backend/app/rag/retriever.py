from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from backend.app.config import reranker_enabled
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


def retrieve_relevant_chunks(
    question: str,
    k: int = 3,
    vector_store: Chroma | None = None,
) -> list[dict]:
    if vector_store is None:
        vector_store = get_vector_store()

    use_reranker = reranker_enabled()
    search_k = max(k, RERANK_CANDIDATES) if use_reranker else k

    results = vector_store.similarity_search(question, k=search_k)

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

    if use_reranker:
        return rerank_chunks(question, chunks, k)

    return chunks