from pdf_loader import load_pdf_text
from text_chunker import chunk_pdf_pages


PDF_PATH = "data/raw/documents/sample.pdf"


if __name__ == "__main__":
    pages = load_pdf_text(PDF_PATH)
    chunks = chunk_pdf_pages(pages)

    print(f"Loaded pages: {len(pages)}")
    print(f"Created chunks: {len(chunks)}")
    print("First chunk metadata:")
    print(
        {
            "source_file": chunks[0]["source_file"],
            "page_number": chunks[0]["page_number"],
            "chunk_index": chunks[0]["chunk_index"],
        }
    )
    print("First chunk preview:")
    print(chunks[0]["text"][:500])