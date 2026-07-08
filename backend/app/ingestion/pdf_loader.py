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

    reader = PdfReader(str(pdf_path))
    pages = []

    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        pages.append(
            {
                "page_number": index,
                "text": text.strip(),
                "source_file": pdf_path.name,
            }
        )

    return pages