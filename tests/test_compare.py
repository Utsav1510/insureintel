from eval.compare import compare
from eval.run_eval import retrieval_metrics


def result(ranks):
    counts = {"count": 1, "total": 2, "rate": 0.5}
    metrics = retrieval_metrics(ranks)

    return {
        "summary": {
            "retrieval": {"all": metrics, "table": metrics, "normal": metrics},
            "mean_retrieval_seconds": 0.02,
            "answers": {
                "unanswerable_handled": counts,
                "answerable_refused": counts,
                "faithful": counts,
            },
        }
    }


def test_compare_puts_before_and_after_side_by_side():
    table = compare(result([4, None]), result([1, None]))

    assert "| Hit rate @3, all | 0.0% (0/2) | 50.0% (1/2) |" in table
    assert "| MRR, all | 0.125 | 0.500 |" in table
    assert "| Mean retrieval time | 20 ms | 20 ms |" in table


def test_compare_three_runs():
    table = compare(result([4]), result([2]), result([1]), names=("a", "b", "c"))

    assert table.startswith("| Metric | a | b | c |\n|---|---|---|---|\n")
    assert "| MRR, all | 0.250 | 0.500 | 1.000 |" in table
