from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from backend.app.ingestion.chunk_labels import (
        detect_insurer,
        is_example_page,
        is_worked_example,
    )
except ModuleNotFoundError:  # test_text_chunker.py runs from this folder
    from chunk_labels import detect_insurer, is_example_page, is_worked_example


def chunk_pdf_pages(
    pages: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict]:
    """
    Split PDF page text into smaller chunks while preserving metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    insurer = detect_insurer(pages)
    chunks = []

    for page in pages:
        page_chunks = splitter.split_text(page["text"])
        example_page = is_example_page(page["text"])

        for chunk_index, chunk_text in enumerate(page_chunks, start=1):
            chunks.append(
                {
                    "text": chunk_text,
                    "source_file": page["source_file"],
                    "page_number": page["page_number"],
                    "chunk_index": chunk_index,
                    "insurer": insurer,
                    "is_example": example_page or is_worked_example(chunk_text),
                }
            )

    return chunks