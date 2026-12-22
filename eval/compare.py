"""
Print a markdown table comparing two or more result files.

    uv run python eval/compare.py eval/results/baseline.json eval/results/reranked.json
"""

import json
import sys
from pathlib import Path


def percent(count: int, total: int) -> str:
    # The tiny offset rounds exact halves up, so 26/32 shows as 81.3%.
    return f"{100 * count / total + 1e-9:.1f}% ({count}/{total})" if total else "n/a"


def rows(summary: dict) -> dict[str, str]:
    table = {}

    for name, label in (("all", "all"), ("table", "table"), ("normal", "normal")):
        part = summary["retrieval"][name]
        total = part["questions"]
        table[f"Hit rate @3, {label}"] = percent(part["hits_at_3"], total)
        table[f"Hit rate @5, {label}"] = percent(part["hits_at_5"], total)
        table[f"MRR, {label}"] = f"{part['mrr']:.3f}"

    answers = summary["answers"]

    for key, label in (
        ("unanswerable_handled", "Unanswerable: says it doesn't know"),
        ("answerable_refused", "Answerable: wrongly says it doesn't know"),
        ("faithful", "Faithful answers"),
    ):
        table[label] = percent(answers[key]["count"], answers[key]["total"])

    table["Mean retrieval time"] = f"{1000 * summary['mean_retrieval_seconds']:.0f} ms"

    return table


def compare(*results: dict, names: tuple[str, ...] = ("Before", "After")) -> str:
    columns = [rows(result["summary"]) for result in results]
    lines = [f"| Metric | {' | '.join(names)} |", "|---" * (len(names) + 1) + "|"]
    lines += [
        f"| {metric} | {' | '.join(column[metric] for column in columns)} |"
        for metric in columns[0]
    ]

    return "\n".join(lines)


if __name__ == "__main__":
    paths = [Path(path) for path in sys.argv[1:]]
    results = [json.loads(path.read_text()) for path in paths]
    print(compare(*results, names=tuple(path.stem for path in paths)))
