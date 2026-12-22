from eval.make_report import correct_answers, reviewed_faithful, to_markdown


def test_manual_review_lowers_only_its_own_run():
    summary = {"answers": {"faithful": {"count": 9, "total": 10}}}
    review = [{"run": "baseline"}, {"run": "baseline"}, {"run": "reranked"}]

    assert reviewed_faithful("baseline", summary, review) == "70.0% (7/10)"
    assert reviewed_faithful("reranked", summary, review) == "80.0% (8/10)"


def test_markdown_has_the_same_text_as_the_report_blocks():
    blocks = [
        ("title", "Report"),
        ("text", "<b>Small.</b> A &amp; B"),
        ("page break",),
        ("table", ["Id", "Value"], [["a|b", 1]], [10, 10]),
    ]

    assert to_markdown(blocks) == (
        "# Report\n\n**Small.** A & B\n\n| Id | Value |\n|---|---|\n| a\\|b | 1 |\n"
    )


def test_repeat_runs_are_counted_per_setting_and_question():
    repeats = [
        {"setting": "a", "id": "q1", "correct": "yes"},
        {"setting": "a", "id": "q1", "correct": "no"},
        {"setting": "b", "id": "q1", "correct": "yes"},
        {"setting": "a", "id": "q2", "correct": "yes"},
    ]

    assert correct_answers(repeats, "a", "q1") == "1 of 2"
