import pytest

from backend.app.ingestion.chunk_labels import detect_insurer, is_example_page
from backend.app.ingestion.text_chunker import chunk_pdf_pages


def page(text, source="policy_2025.pdf", number=1):
    return {"text": text, "source_file": source, "page_number": number}


@pytest.mark.parametrize(
    ("text", "insurer"),
    [
        ("AAMI pays. AAMI covers. AAMI excludes. NRMA is mentioned once.", "AAMI"),
        ("Visit nrma.com.au. NRMA pays. NRMA covers.", "NRMA"),
        ("Cover-More pays. covermore.com.au. COVER-MORE", "Cover-More"),
        ("Another insurer. AAMI is mentioned once.", "policy_2025"),
    ],
)
def test_detect_insurer(text, insurer):
    assert detect_insurer([page(text)]) == insurer


def test_detect_insurer_with_no_pages():
    assert detect_insurer([]) == ""


@pytest.mark.parametrize(
    "text",
    [
        "Claim example: Sam picked a $400 excess.",
        "Limits apply.\nExample: Sam bought cover.",
        "So, for example, a person who picks a $400 excess pays it one time.",
    ],
)
def test_worked_examples_are_marked(text):
    assert chunk_pdf_pages([page(text)])[0]["is_example"] is True


@pytest.mark.parametrize(
    "text",
    [
        "The benefit adds 30%. For example, prices may rise after a storm.",
        "Tools are covered (for example a drill). The most we pay is $900.",
        "Our website has more claims examples.",
    ],
)
def test_policy_terms_that_say_for_example_are_not_marked(text):
    assert chunk_pdf_pages([page(text)])[0]["is_example"] is False


def test_whole_page_of_numbered_examples_is_marked():
    text = "Claim example 1 –\nA pipe bursts.\n" + "The builder gets paid. " * 100
    chunks = chunk_pdf_pages([page(text)])

    assert len(chunks) > 1
    assert all(chunk["is_example"] for chunk in chunks)


def test_contents_page_is_not_an_example_page():
    assert not is_example_page("Claim example 1 – a burst pipe  ........34")
    assert not is_example_page("Claim example 3 – a lost ring  34")


def test_chunks_carry_the_insurer_and_keep_their_page():
    chunks = chunk_pdf_pages([page("AAMI AAMI AAMI", number=7)])

    assert chunks == [
        {
            "text": "AAMI AAMI AAMI",
            "source_file": "policy_2025.pdf",
            "page_number": 7,
            "chunk_index": 1,
            "insurer": "AAMI",
            "is_example": False,
        }
    ]
