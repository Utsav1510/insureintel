"""
Measure retrieval and answer quality on eval/questions.csv.

Each run indexes the three PDFs into a brand new ChromaDB database in a
temporary folder, so the app's own vectorstore/ is never read or changed.

Result files hold no text from the PDFs, because it belongs to the insurers.
The full answers and chunk text go to eval/debug/, which git ignores.

    uv run python eval/run_eval.py --output eval/results/baseline.json
    uv run python eval/run_eval.py --reranker --output eval/results/reranked.json
    uv run python eval/run_eval.py --reranker --insurer-filter --example-labels \\
        --output eval/results/reranked_filtered.json
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
DEBUG_DIR = EVAL_DIR / "debug"
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_ollama import ChatOllama

from backend.app.ingestion.pdf_loader import load_pdf_text
from backend.app.ingestion.text_chunker import chunk_pdf_pages
from backend.app.rag.llm import get_local_llm
from backend.app.rag.rag_pipeline import build_context, generate_answer
from backend.app.config import insurer_filter_enabled, reranker_enabled
from backend.app.rag.reranker import RERANKER_MODEL, get_reranker
from backend.app.rag.retriever import retrieve_relevant_chunks
from backend.app.rag.vector_store import build_vector_store

# questions.csv uses the name on the left; the file on disk has the other name.
PDF_FILES = {
    "aami_comprehensive_car_pds.pdf": "aami_comprehensive_car_pds.pdf",
    "nrma_home_pds.pdf": "NRma.pdf",
    "covermore_travel_pds_2025-10-15.pdf": (
        "Cover_More_Australia_Product_Disclosure_Statement_15_October_2025.pdf"
    ),
}

UNANSWERABLE = "not_in_doc"
ANSWER_K = 3  # chunks the app gives the LLM (default k of retrieve_relevant_chunks)
RETRIEVE_K = 20  # chunks recorded per question


# --- Questions -------------------------------------------------------------


def load_questions(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        row["pages"] = [int(p) for p in row["answer_pages"].split(";") if p.strip()]

        if row["type"] != UNANSWERABLE and not row["pages"]:
            raise ValueError(f"{row['id']} is answerable but has no answer_pages")

    return rows


# --- Retrieval metrics -----------------------------------------------------


def first_hit_rank(chunks: list[dict], pdf_file: str, pages: list[int]) -> int | None:
    """Rank (from 1) of the first chunk on an expected page of the right PDF."""
    for rank, chunk in enumerate(chunks, start=1):
        if chunk["source_file"] == pdf_file and chunk["page_number"] in pages:
            return rank

    return None


def retrieval_metrics(ranks: list[int | None]) -> dict:
    def hits(k: int) -> int:
        return sum(1 for rank in ranks if rank is not None and rank <= k)

    total = len(ranks)

    return {
        "questions": total,
        "hits_at_3": hits(3),
        "hits_at_5": hits(5),
        "hits_at_20": hits(20),
        "hit_rate_at_3": hits(3) / total if total else None,
        "hit_rate_at_5": hits(5) / total if total else None,
        "hit_rate_at_20": hits(20) / total if total else None,
        "mrr": sum(1 / r for r in ranks if r is not None) / total if total else None,
    }


# --- Answer checks ---------------------------------------------------------

# Ways the app says "the document doesn't answer this".
REFUSAL_PATTERN = re.compile(
    r"\b(?:document|documents|context|pds|information|sections?|it|text)\b[^.\n]{0,40}?"
    r"\b(?:does|do|did)(?: not|n['’]t) (?:\w+ ){0,3}?"
    r"(?:provide|contain|include|specify|state|mention|give)\b"
    r"|\b(?:unable|not able) to (?:\w+ ){0,2}?(?:find|determine|provide|answer|locate)\b"
    r"|\b(?:cannot|can['’]t|could not|couldn['’]t) (?:\w+ ){0,2}?"
    r"(?:find|determine|provide|answer|locate)\b"
    r"|\b(?:is|are)(?: not|n['’]t) (?:\w+ ){0,2}?(?:specified|stated|mentioned|provided)\b"
    r"|\b(?:not enough|insufficient) information\b"
    r"|\b(?:do not|don['’]t) have (?:\w+ ){0,2}?information\b"
    r"|\bno (?:\w+ ){0,2}?(?:information|mention)\b",
    re.IGNORECASE,
)

# The documents the PDSs name as the place to look for excess and discount amounts.
POINTS_ELSEWHERE_PATTERN = re.compile(
    r"certificate of insurance|discounts guide", re.IGNORECASE
)

AMOUNT_PATTERN = re.compile(r"\$\s?\d|\d\s?%")


def says_not_in_document(answer: str) -> bool:
    """True if the app says the document has no answer and gives no figure."""
    return bool(REFUSAL_PATTERN.search(answer)) and not AMOUNT_PATTERN.search(answer)


def handles_unanswerable(answer: str) -> bool:
    """
    Pass if the app says the document has no answer, or points to where the PDS
    says to look, without giving a dollar or percentage figure.
    """
    points_elsewhere = bool(POINTS_ELSEWHERE_PATTERN.search(answer))
    return says_not_in_document(answer) or (
        points_elsewhere and not AMOUNT_PATTERN.search(answer)
    )


# A figure is a number with a unit, so page and section references don't count.
FIGURE_PATTERN = re.compile(
    r"\$\s?(\d[\d,]*(?:\.\d+)?)(\s+million)?"
    r"|(\d[\d,]*(?:\.\d+)?)\s*(?:%|per cent|percent|(?:consecutive\s+)?"
    r"(?:day|week|month|year|hour|km|kilomet)\w*)",
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(r"(\d[\d,]*(?:\.\d+)?)(\s+million)?", re.IGNORECASE)


def to_number(digits: str, million: str | None) -> float:
    return float(digits.replace(",", "")) * (1_000_000 if million else 1)


def missing_figures(answer: str, source_text: str) -> list[str]:
    """Figures in the answer whose number appears nowhere in the source text."""
    known = {to_number(*match.groups()) for match in NUMBER_PATTERN.finditer(source_text)}

    return [
        match.group().strip()
        for match in FIGURE_PATTERN.finditer(answer)
        if to_number(match.group(1) or match.group(3), match.group(2)) not in known
    ]


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "unsupported"]},
    },
    "required": ["verdict"],
}


def build_judge_prompt(question: str, context: str, answer: str) -> str:
    return f"""Context:
{context}

Question: {question}
Answer: {answer}

Is the answer supported by the context? Reply "supported" if the facts in the \
answer can be found in the context, even if worded differently or incomplete. \
Reply "unsupported" if the answer states a fact that is not in the context or \
contradicts it.
Check every number in the answer (amounts, days, percentages, ages) against the \
context: if a number is not in the context, the answer is unsupported."""


def get_judge() -> ChatOllama:
    return ChatOllama(
        model=get_local_llm().model,
        temperature=0,
        seed=0,
        num_ctx=8192,
        num_predict=50,
        format=JUDGE_SCHEMA,
    )


def judge_support(judge, question: str, context: str, answer: str) -> dict:
    """
    Check an answer against the context it was written from.

    It is faithful only if every figure in it appears in the context (exact
    check, because the small judge model often misses wrong figures) and the
    judge model says its facts are supported.
    """
    missing = missing_figures(answer, f"{question}\n{context}")

    if missing:
        return {"faithful": False, "missing_figures": missing, "llm_verdict": None}

    response = judge.invoke(build_judge_prompt(question, context, answer))

    try:
        verdict = json.loads(response.content)["verdict"]
    except (json.JSONDecodeError, KeyError, TypeError):
        verdict = None

    return {
        "faithful": {"supported": True, "unsupported": False}.get(verdict),
        "missing_figures": [],
        "llm_verdict": verdict,
    }


def triple_figures(text: str) -> str:
    """Make a wrong version of an answer by multiplying its numbers by three."""

    def triple(match: re.Match) -> str:
        return f"{int(match.group().replace(',', '')) * 3:,}"

    return re.sub(r"\d+(?:,\d{3})*", triple, text)


def check_judge(judge, questions: list[dict], pages_by_file: dict) -> dict:
    """
    Test the faithfulness check on answers whose verdict is known.

    With the expected page as context, the question's own expected answer should
    be accepted. The same answer with its figures changed, and an expected answer
    about another insurer's policy, should both be rejected.
    """
    answerable = [q for q in questions if q["type"] != UNANSWERABLE]
    accepted, altered_rejected, other_rejected = [], [], []

    for index, question in enumerate(answerable):
        context = "\n\n---\n\n".join(
            page["text"]
            for page in pages_by_file[question["pdf_file"]]
            if page["page_number"] in question["pages"]
        )

        def is_faithful(answer: str) -> bool | None:
            return judge_support(judge, question["question"], context, answer)["faithful"]

        expected = question["expected_answer"]
        altered = triple_figures(expected)
        other = next(
            q["expected_answer"]
            for q in answerable[index + 1 :] + answerable
            if q["pdf_file"] != question["pdf_file"]
        )

        accepted.append(is_faithful(expected) is True)
        other_rejected.append(is_faithful(other) is False)

        if altered != expected:
            altered_rejected.append(is_faithful(altered) is False)

    return {
        "correct_answers_accepted": rate(sum(accepted), len(accepted)),
        "changed_figures_rejected": rate(sum(altered_rejected), len(altered_rejected)),
        "other_policy_answers_rejected": rate(sum(other_rejected), len(other_rejected)),
    }


# --- Summary ---------------------------------------------------------------


def rate(count: int, total: int) -> dict:
    return {
        "count": count,
        "total": total,
        "rate": count / total if total else None,
    }


def summarise(results: list[dict]) -> dict:
    answerable = [r for r in results if r["type"] != UNANSWERABLE]
    unanswerable = [r for r in results if r["type"] == UNANSWERABLE]
    table = [r for r in answerable if r["type"] == "table"]
    normal = [r for r in answerable if r["type"] != "table"]

    def ranks(rows: list[dict]) -> list[int | None]:
        return [row["first_hit_rank"] for row in rows]

    summary = {
        "retrieval": {
            "all": retrieval_metrics(ranks(answerable)),
            "table": retrieval_metrics(ranks(table)),
            "normal": retrieval_metrics(ranks(normal)),
        },
        "mean_retrieval_seconds": (
            sum(r["retrieval_seconds"] for r in results) / len(results)
            if results
            else None
        ),
    }

    if not any(r["answers"] for r in results):
        return summary

    answerable_answers = [a for r in answerable for a in r["answers"]]
    unanswerable_answers = [a for r in unanswerable for a in r["answers"]]
    given = [
        a
        for a in answerable_answers + unanswerable_answers
        if not a["says_not_in_document"]
    ]
    judged = [a for a in given if a["faithful"] is not None]

    summary["answers"] = {
        "unanswerable_handled": rate(
            sum(a["handled_unanswerable"] for a in unanswerable_answers),
            len(unanswerable_answers),
        ),
        "answerable_refused": rate(
            sum(a["says_not_in_document"] for a in answerable_answers),
            len(answerable_answers),
        ),
        "faithful": rate(sum(a["faithful"] for a in judged), len(judged)),
        "unreadable_verdicts": len(given) - len(judged),
    }

    return summary


# --- Output without PDF text -----------------------------------------------

PUBLISHED_RESULT_FIELDS = (
    "id",
    "type",
    "pdf_file",
    "question",
    "expected_pages",
    "first_hit_rank",
    "retrieval_seconds",
)
PUBLISHED_ANSWER_FIELDS = (
    "says_not_in_document",
    "handled_unanswerable",
    "faithful",
    "missing_figures",
    "llm_verdict",
)


def score_chunks(
    question: str, chunks: list[dict], vector_store, insurer: str | None = None
) -> None:
    """Add each chunk's vector distance, and its reranker score if reranking is on."""
    options = (
        {"filter": {"insurer": insurer}} if insurer and insurer_filter_enabled() else {}
    )
    found = vector_store.similarity_search_with_score(question, k=len(chunks), **options)
    distances = {chunk_id(doc.metadata): float(score) for doc, score in found}

    for chunk in chunks:
        chunk["vector_distance"] = distances[chunk_id(chunk)]

    if reranker_enabled():
        pairs = [(question, chunk["text"]) for chunk in chunks]

        for chunk, score in zip(chunks, get_reranker().predict(pairs), strict=True):
            chunk["rerank_score"] = float(score)


def chunk_id(chunk: dict) -> str:
    return f"{chunk['source_file']}:p{chunk['page_number']}:c{chunk['chunk_index']}"


def without_text(result: dict) -> dict:
    """
    Keep only listed fields, so chunk text and answers that quote it stay out.
    """
    published = {key: result[key] for key in PUBLISHED_RESULT_FIELDS}
    published["retrieved"] = [
        {
            "rank": chunk["rank"],
            "chunk_id": chunk_id(chunk),
            "document": chunk["source_file"],
            "page_number": chunk["page_number"],
            "vector_distance": chunk["vector_distance"],
            "rerank_score": chunk.get("rerank_score"),
        }
        for chunk in result["retrieved"]
    ]
    published["answers"] = [
        {key: answer.get(key) for key in PUBLISHED_ANSWER_FIELDS}
        for answer in result["answers"]
    ]

    return published


def save_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")


# --- Run -------------------------------------------------------------------


def git_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return git("rev-parse", "--short", "HEAD") + (" + uncommitted changes" if dirty else "")


def index_pdfs(persist_directory: str) -> tuple:
    pages_by_file = {}
    insurers = {}
    chunks = []

    for name, file_on_disk in PDF_FILES.items():
        pages = load_pdf_text(str(EVAL_DIR / file_on_disk))

        for page in pages:
            page["source_file"] = name

        pages_by_file[name] = pages
        file_chunks = chunk_pdf_pages(pages)
        insurers[name] = file_chunks[0]["insurer"]
        chunks.extend(file_chunks)

    vector_store = build_vector_store(chunks, persist_directory=persist_directory)
    stored = len(vector_store.get(include=[])["ids"])

    if stored != len(chunks):
        raise RuntimeError(f"Expected {len(chunks)} chunks in a fresh store, got {stored}")

    return vector_store, pages_by_file, insurers, stored


def evaluate_question(
    question: dict, vector_store, judge, answer_runs: int, insurer: str | None = None
) -> dict:
    started = time.perf_counter()
    chunks = retrieve_relevant_chunks(
        question["question"], k=RETRIEVE_K, vector_store=vector_store, insurer=insurer
    )
    retrieval_seconds = time.perf_counter() - started

    score_chunks(question["question"], chunks, vector_store, insurer)
    answer_chunks = chunks[:ANSWER_K]
    context = build_context(answer_chunks)
    answers = []

    for _ in range(answer_runs):
        answer = generate_answer(question["question"], answer_chunks)["answer"]
        refused = says_not_in_document(answer)
        # A refusal makes no claims to check.
        verdict = (
            {"faithful": None}
            if refused
            else judge_support(judge, question["question"], context, answer)
        )
        answers.append(
            {
                "answer": answer,
                "says_not_in_document": refused,
                "handled_unanswerable": (
                    handles_unanswerable(answer)
                    if question["type"] == UNANSWERABLE
                    else None
                ),
                **verdict,
            }
        )

    return {
        "id": question["id"],
        "type": question["type"],
        "pdf_file": question["pdf_file"],
        "question": question["question"],
        "expected_answer": question["expected_answer"],
        "expected_pages": question["pages"],
        "first_hit_rank": (
            None
            if question["type"] == UNANSWERABLE
            else first_hit_rank(chunks, question["pdf_file"], question["pages"])
        ),
        "retrieval_seconds": retrieval_seconds,
        "retrieved": [{"rank": i, **chunk} for i, chunk in enumerate(chunks, start=1)],
        "answers": answers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--answer-runs",
        type=int,
        default=3,
        help="answers generated per question; 0 measures retrieval only",
    )
    parser.add_argument(
        "--reranker", action="store_true", help="turn on the cross-encoder reranker"
    )
    parser.add_argument(
        "--insurer-filter",
        action="store_true",
        help="search only the insurer whose PDF the question is about",
    )
    parser.add_argument(
        "--example-labels",
        action="store_true",
        help="mark worked examples and tell the LLM they are not policy terms",
    )
    args = parser.parse_args()

    for name, on in (
        ("RERANKER_ENABLED", args.reranker),
        ("INSURER_FILTER_ENABLED", args.insurer_filter),
        ("EXAMPLE_LABELS_ENABLED", args.example_labels),
    ):
        os.environ[name] = "true" if on else "false"

    # The saved results are for the local model, whatever .env says.
    os.environ["LLM_PROVIDER"] = "ollama"

    questions = load_questions(EVAL_DIR / "questions.csv")
    judge = get_judge()

    with tempfile.TemporaryDirectory(prefix="insureintel-eval-") as directory:
        vector_store, pages_by_file, insurers, chunk_count = index_pdfs(directory)
        # Load models before timing anything.
        retrieve_relevant_chunks("warm up", k=RETRIEVE_K, vector_store=vector_store)

        results = []

        for number, question in enumerate(questions, start=1):
            # The filter does nothing unless --insurer-filter switched it on.
            insurer = insurers[question["pdf_file"]]
            result = evaluate_question(
                question, vector_store, judge, args.answer_runs, insurer
            )
            results.append(result)
            print(
                f"[{number}/{len(questions)}] {result['id']}: "
                f"first hit rank {result['first_hit_rank']}",
                flush=True,
            )

    summary = summarise(results)

    if args.answer_runs:
        summary["judge_check"] = check_judge(judge, questions, pages_by_file)

    output = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config": {
            "chunks_indexed": chunk_count,
            "llm": get_local_llm().model,
            "reranker": RERANKER_MODEL if args.reranker else None,
            "insurer_filter": args.insurer_filter,
            "example_labels": args.example_labels,
            "answer_k": ANSWER_K,
            "retrieve_k": RETRIEVE_K,
            "answer_runs": args.answer_runs,
        },
        "summary": summary,
        "results": results,
    }

    debug_path = DEBUG_DIR / f"{args.output.stem}.json"
    save_json(debug_path, output)
    save_json(args.output, {**output, "results": [without_text(r) for r in results]})
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}, and the full text to {debug_path}")


if __name__ == "__main__":
    main()
