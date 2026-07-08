from backend.app.ingestion.pdf_loader import load_pdf_text
from backend.app.ingestion.text_chunker import chunk_pdf_pages
from backend.app.rag.vector_store import build_vector_store


PDF_PATH = "data/raw/documents/sample.pdf"


if __name__ == "__main__":
    pages = load_pdf_text(PDF_PATH)
    chunks = chunk_pdf_pages(pages)

    vector_store = build_vector_store(chunks)

    print(f"Indexed chunks: {len(chunks)}")

    results = vector_store.similarity_search(
        "What is this document about?",
        k=3,
    )

    print(f"Retrieved results: {len(results)}")

    for index, doc in enumerate(results, start=1):
        print(f"\nResult {index}")
        print(doc.metadata)
        print(doc.page_content[:300])