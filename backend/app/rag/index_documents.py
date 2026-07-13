from backend.app.ingestion.pdf_loader import load_pdf_text
from backend.app.ingestion.text_chunker import chunk_pdf_pages
from backend.app.rag.vector_store import build_vector_store


def index_pdf_document(file_path: str) -> dict:
    pages = load_pdf_text(file_path)
    chunks = chunk_pdf_pages(pages)
    build_vector_store(chunks)

    return {
        "pages_loaded": len(pages),
        "chunks_created": len(chunks),
        "file_path": file_path,
    }