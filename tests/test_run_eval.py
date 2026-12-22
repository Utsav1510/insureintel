import json
from types import SimpleNamespace

import pytest

from eval import run_eval


def chunk(page, source="a.pdf"):
    return {"source_file": source, "page_number": page, "chunk_index": 1, "text": "x"}


class FakeJudge:
    def __init__(self, content):
        self.content = content

    def invoke(self, prompt):
        return SimpleNamespace(content=self.content)


def test_load_questions_parses_pages(tmp_path):
    path = tmp_path / "questions.csv"
    path.write_text(
        "id,pdf_file,type,question,expected_answer,answer_pages\n"
        "q1,a.pdf,multi_page,Q?,A,23;24\n"
        "q2,a.pdf,not_in_doc,Q?,Not in the document,\n"
    )

    questions = run_eval.load_questions(path)

    assert [q["pages"] for q in questions] == [[23, 24], []]


def test_load_questions_rejects_answerable_question_without_pages(tmp_path):
    path = tmp_path / "questions.csv"
    path.write_text(
        "id,pdf_file,type,question,expected_answer,answer_pages\n"
        "q1,a.pdf,table,Q?,A,\n"
    )

    with pytest.raises(ValueError, match="q1"):
        run_eval.load_questions(path)


def test_real_questions_match_the_known_pdfs():
    questions = run_eval.load_questions(run_eval.EVAL_DIR / "questions.csv")

    assert {q["pdf_file"] for q in questions} == set(run_eval.PDF_FILES)


def test_first_hit_rank_needs_right_page_and_right_pdf():
    chunks = [chunk(5, "b.pdf"), chunk(4), chunk(5), chunk(5)]

    assert run_eval.first_hit_rank(chunks, "a.pdf", [5]) == 3
    assert run_eval.first_hit_rank(chunks, "a.pdf", [4, 5]) == 2
    assert run_eval.first_hit_rank(chunks, "a.pdf", [9]) is None


def test_retrieval_metrics():
    metrics = run_eval.retrieval_metrics([1, 4, None, 10])

    assert metrics["hit_rate_at_3"] == 0.25
    assert metrics["hit_rate_at_5"] == 0.5
    assert metrics["hit_rate_at_20"] == 0.75
    assert metrics["mrr"] == pytest.approx((1 + 1 / 4 + 1 / 10) / 4)


@pytest.mark.parametrize(
    "answer",
    [
        "The document does not provide enough information.",
        "The document doesn’t specify the price.",
        "The price is not explicitly stated in the context.",
        "I cannot determine the cost from the context.",
        "I was unable to find any information about the Business Pack.",
        "The document only discusses home cover and does not mention car discounts.",
        "There is no information about discounts.",
        "I don't have information on AAMI from the provided documents.",
    ],
)
def test_refusals_are_detected(answer):
    assert run_eval.says_not_in_document(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "The cooling-off period is 21 days.",
        "No, flood damage in the first 72 hours is not covered.",
        "The Basic Plan does not cover rental vehicle excess.",
        "A car that isn’t recovered in two weeks is written off.",
        "The limit for vans is not specified. The car limit is $20 million.",
    ],
)
def test_real_answers_are_not_refusals(answer):
    assert not run_eval.says_not_in_document(answer)


def test_unanswerable_fails_when_a_figure_is_invented():
    assert run_eval.handles_unanswerable("The document does not provide the price.")
    assert not run_eval.handles_unanswerable("The price is $500 a year.")
    assert not run_eval.handles_unanswerable(
        "The document does not specify it, but the discount is about 10%."
    )


def test_unanswerable_passes_when_app_points_to_the_right_document():
    assert run_eval.handles_unanswerable(
        "Your excess is listed on your Certificate of Insurance."
    )
    assert not run_eval.handles_unanswerable(
        "Your Certificate of Insurance shows a $250 excess."
    )


def test_missing_figures():
    context = "We pay up to $20 million. Cover lasts 12 months, or 25% of 1,500."

    assert run_eval.missing_figures("$20,000,000 for 12 months (Page: 99)", context) == []
    assert run_eval.missing_figures("$1,500 or 25 per cent", context) == []
    assert run_eval.missing_figures("$2,000 for 14 days", context) == ["$2,000", "14 days"]


@pytest.mark.parametrize(
    ("verdict", "faithful"), [("supported", True), ("unsupported", False)]
)
def test_judge_support_reads_verdict(verdict, faithful):
    judge = FakeJudge(json.dumps({"verdict": verdict}))

    assert run_eval.judge_support(judge, "q", "c", "a")["faithful"] is faithful


def test_wrong_figure_is_unfaithful_whatever_the_judge_says():
    judge = FakeJudge('{"verdict": "supported"}')
    result = run_eval.judge_support(judge, "q", "The limit is $500.", "It is $900.")

    assert result["faithful"] is False
    assert result["missing_figures"] == ["$900"]


@pytest.mark.parametrize("content", ["not json", "{}", '{"verdict": "maybe"}'])
def test_unreadable_verdict_is_not_counted_as_pass_or_fail(content):
    assert run_eval.judge_support(FakeJudge(content), "q", "c", "a")["faithful"] is None


def test_triple_figures():
    assert run_eval.triple_figures("$2,500, or 10 days") == "$7,500, or 30 days"


def answer(refused=False, faithful=True, handled=None):
    return {
        "says_not_in_document": refused,
        "faithful": faithful,
        "handled_unanswerable": handled,
    }


def test_summarise_splits_types_and_excludes_unanswerable_from_retrieval():
    results = [
        {"type": "table", "first_hit_rank": 5, "retrieval_seconds": 1, "answers": [answer()]},
        {
            "type": "lookup",
            "first_hit_rank": 1,
            "retrieval_seconds": 1,
            "answers": [answer(refused=True)],
        },
        {
            "type": "not_in_doc",
            "first_hit_rank": None,
            "retrieval_seconds": 1,
            "answers": [answer(faithful=False, handled=False)],
        },
    ]

    summary = run_eval.summarise(results)

    assert summary["retrieval"]["all"]["questions"] == 2
    assert summary["retrieval"]["table"]["hit_rate_at_3"] == 0
    assert summary["retrieval"]["normal"]["hit_rate_at_3"] == 1
    assert summary["answers"]["unanswerable_handled"]["rate"] == 0
    assert summary["answers"]["answerable_refused"]["rate"] == 0.5
    # The refusal is left out: one supported answer, one unsupported.
    assert summary["answers"]["faithful"] == {"count": 1, "total": 2, "rate": 0.5}


def test_published_results_hold_no_chunk_or_answer_text():
    result = {
        "id": "q1",
        "type": "table",
        "pdf_file": "a.pdf",
        "question": "Q?",
        "expected_answer": "SECRET",
        "expected_pages": [4],
        "first_hit_rank": 1,
        "retrieval_seconds": 0.1,
        "retrieved": [
            {**chunk(4), "text": "SECRET", "rank": 1, "vector_distance": 0.5}
        ],
        "answers": [{**answer(), "answer": "SECRET", "missing_figures": []}],
    }

    published = run_eval.without_text(result)

    assert "SECRET" not in json.dumps(published)
    assert published["retrieved"] == [
        {
            "rank": 1,
            "chunk_id": "a.pdf:p4:c1",
            "document": "a.pdf",
            "page_number": 4,
            "vector_distance": 0.5,
            "rerank_score": None,
        }
    ]
