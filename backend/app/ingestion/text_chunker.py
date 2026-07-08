from langchain_text_splitters import RecursiveCharacterTextSplitter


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

    chunks = []

    for page in pages:
        page_chunks = splitter.split_text(page["text"])

        for chunk_index, chunk_text in enumerate(page_chunks, start=1):
            chunks.append(
                {
                    "text": chunk_text,
                    "source_file": page["source_file"],
                    "page_number": page["page_number"],
                    "chunk_index": chunk_index,
                }
            )

    return chunks