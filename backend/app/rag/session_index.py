"""Index an uploaded PDF in memory, so that nothing is written to disk."""

from io import BytesIO

from langchain_core.vectorstores import InMemoryVectorStore
from pypdf import PdfReader

from backend.app.config import MAX_PDF_PAGES, MAX_UPLOAD_MB
from backend.app.ingestion.pdf_loader import extract_pages
from backend.app.ingestion.text_chunker import chunk_pdf_pages
from backend.app.rag.embeddings import get_embeddings
from backend.app.rag.vector_store import create_documents_from_chunks


class UploadRejected(Exception):
    """The PDF can't be used. The message is written for the user."""


def index_upload(data: bytes, file_name: str) -> tuple[InMemoryVectorStore, int]:
    """
    Check and index one PDF. Returns the index and the number of pages.
    """
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadRejected(f"This PDF is larger than {MAX_UPLOAD_MB} MB.")

    try:
        reader = PdfReader(BytesIO(data))

        if reader.is_encrypted and not reader.decrypt(""):
            raise UploadRejected("This PDF is password-protected.")

        page_count = len(reader.pages)

        if page_count > MAX_PDF_PAGES:
            raise UploadRejected(
                f"This PDF has {page_count} pages. The limit is {MAX_PDF_PAGES}."
            )

        chunks = chunk_pdf_pages(extract_pages(reader, file_name))
    except UploadRejected:
        raise
    except Exception as error:  # pypdf raises many types on damaged files
        raise UploadRejected("This file could not be read as a PDF.") from error

    if not chunks:
        raise UploadRejected(
            "No text was found in this PDF. Scanned pages without a text layer don't work."
        )

    store = InMemoryVectorStore(get_embeddings())
    store.add_documents(create_documents_from_chunks(chunks))

    return store, page_count
