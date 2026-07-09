from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

VECTORSTORE_DIR = "vectorstore"


def get_vector_store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings,
    )


def retrieve_relevant_chunks(question: str, k: int = 3) -> list[dict]:
    vector_store = get_vector_store()

    results = vector_store.similarity_search(question, k=k)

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

    return chunks