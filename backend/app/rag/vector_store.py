from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

VECTORSTORE_DIR = "vectorstore"


def create_documents_from_chunks(chunks: list[dict]) -> list[Document]:
    documents = []

    for chunk in chunks:
        documents.append(
            Document(
                page_content=chunk["text"],
                metadata={
                    "source_file": chunk["source_file"],
                    "page_number": chunk["page_number"],
                    "chunk_index": chunk["chunk_index"],
                    "insurer": chunk["insurer"],
                    "is_example": chunk["is_example"],
                },
            )
        )

    return documents


def build_vector_store(
    chunks: list[dict],
    persist_directory: str = VECTORSTORE_DIR,
) -> Chroma:
    Path(persist_directory).mkdir(parents=True, exist_ok=True)

    documents = create_documents_from_chunks(chunks)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
    )

    return vector_store