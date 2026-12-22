import re
from pathlib import Path

# How each known insurer's name is written in its documents.
INSURER_NAMES = {
    "AAMI": re.compile(r"\bAAMI\b"),
    "NRMA": re.compile(r"\bNRMA\b|\bnrma\.com\.au\b"),
    "Cover-More": re.compile(r"\bcover-?more\b", re.IGNORECASE),
}
MIN_INSURER_MENTIONS = 3

# "Claim example 3 – ..." as a heading. Contents pages list the same headings
# followed by a row of dots or a page number.
NUMBERED_EXAMPLE = re.compile(r"^\s*Claim example \d+\b(?!.*(?:\.{4}|\s\d+\s*$))", re.MULTILINE)

WORKED_EXAMPLE = re.compile(
    r"^\s*(?:(?:Claim|Payment|Worked) example\b|Examples?\s*(?::|$))"
    r"|\bis an example to show how\b"
    # "for example" that goes on to use a dollar amount in the same sentence
    r"|\bfor example\b[^.]{0,200}\$\d",
    re.IGNORECASE | re.MULTILINE,
)


def detect_insurer(pages: list[dict]) -> str:
    """
    Name the insurer mentioned most in a document, or use its file name.
    """
    text = "\n".join(page["text"] for page in pages)
    mentions = {name: len(pattern.findall(text)) for name, pattern in INSURER_NAMES.items()}
    insurer = max(mentions, key=mentions.get)

    if mentions[insurer] >= MIN_INSURER_MENTIONS:
        return insurer

    return Path(pages[0]["source_file"]).stem if pages else ""


def is_example_page(page_text: str) -> bool:
    """True for a page made up of numbered claim examples."""
    return NUMBERED_EXAMPLE.search(page_text) is not None


def is_worked_example(chunk_text: str) -> bool:
    return WORKED_EXAMPLE.search(chunk_text) is not None
