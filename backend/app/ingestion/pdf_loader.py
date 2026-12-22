from pathlib import Path
from pypdf import PdfReader


def load_pdf_text(file_path: str) -> list[dict]:
    """
    Load text from a PDF file and return page-level records.

    Each record contains:
    - page_number
    - text
    - source_file
    """
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    return extract_pages(PdfReader(str(pdf_path)), pdf_path.name)


def extract_pages(reader: PdfReader, source_file: str) -> list[dict]:
    pages = []

    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        pages.append(
            {
                "page_number": index,
                "text": text.strip(),
                "source_file": source_file,
            }
        )

    return pages
